#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Run MLX-LM LoRA with a bounded-autograd gated-delta recurrence for Qwen3.5."""

from __future__ import annotations

import json
import sys

import mlx.core as mx
import mlx.nn as nn
import mlx_lm.models.gated_delta as gd
from mlx_lm import lora as mlx_lora
from mlx_lm.tuner.trainer import default_loss

_ORIG_GATED_DELTA_OPS = gd.gated_delta_ops
_ORIG_LOAD = mlx_lora.load
_ORIG_TRAIN = mlx_lora.train
_ACTION_LOSS = None
_ACTION_CONFIG = None


@mx.custom_function
def lower_tri_inv(A):
    return mx.linalg.tri_inv(A, upper=False, stream=mx.cpu)


@lower_tri_inv.vjp
def lower_tri_inv_vjp(primals, cotangents, outputs):
    Y = outputs[0] if isinstance(outputs, tuple) else outputs
    G = cotangents[0] if isinstance(cotangents, tuple) else cotangents
    YT = mx.swapaxes(Y, -1, -2)
    return (-(YT @ G @ YT),)


def chunked_gated_delta_ops(q, k, v, g, beta, state=None, mask=None, chunk_size=64):
    if mask is not None or g.ndim != 3:
        return _ORIG_GATED_DELTA_OPS(q, k, v, g, beta, state, mask)
    orig_dtype = q.dtype
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2:]
    if (repeat_factor := Hv // Hk) > 1:
        q = mx.repeat(q, repeat_factor, axis=-2)
        k = mx.repeat(k, repeat_factor, axis=-2)
    q_f = mx.transpose(q, (0, 2, 1, 3)).astype(mx.float32)
    k_f = mx.transpose(k, (0, 2, 1, 3)).astype(mx.float32)
    v_f = mx.transpose(v, (0, 2, 1, 3)).astype(mx.float32)
    beta_f = mx.transpose(beta, (0, 2, 1)).astype(mx.float32)
    log_g = mx.log(mx.maximum(mx.transpose(g, (0, 2, 1)).astype(mx.float32), 1e-30))
    pad = (chunk_size - T % chunk_size) % chunk_size
    if pad > 0:
        q_f = mx.pad(q_f, [(0, 0), (0, 0), (0, pad), (0, 0)])
        k_f = mx.pad(k_f, [(0, 0), (0, 0), (0, pad), (0, 0)])
        v_f = mx.pad(v_f, [(0, 0), (0, 0), (0, pad), (0, 0)])
        beta_f = mx.pad(beta_f, [(0, 0), (0, 0), (0, pad)])
        log_g = mx.pad(log_g, [(0, 0), (0, 0), (0, pad)])
    T_pad = T + pad
    num_chunks = T_pad // chunk_size
    v_beta = v_f * beta_f[..., None]
    k_beta = k_f * beta_f[..., None]
    q_c = q_f.reshape(B, Hv, num_chunks, chunk_size, Dk)
    k_c = k_f.reshape(B, Hv, num_chunks, chunk_size, Dk)
    kb_c = k_beta.reshape(B, Hv, num_chunks, chunk_size, Dk)
    vb_c = v_beta.reshape(B, Hv, num_chunks, chunk_size, Dv)
    lg_c = log_g.reshape(B, Hv, num_chunks, chunk_size)
    cum_lg = mx.cumsum(lg_c, axis=-1)
    idx = mx.arange(chunk_size)
    causal_mask = idx[:, None] >= idx[None, :]
    strict_lower = idx[:, None] > idx[None, :]
    diff = cum_lg[..., :, None] - cum_lg[..., None, :]
    diff_causal = mx.where(causal_mask, diff, -1e9)
    pw_decay = mx.where(causal_mask, mx.exp(diff_causal), 0.0)
    L = (kb_c @ mx.swapaxes(k_c, -1, -2)) * mx.where(strict_lower, pw_decay, 0.0)
    inv_ut = lower_tri_inv(mx.eye(chunk_size, dtype=mx.float32) + L)
    exp_cum = mx.exp(cum_lg)[..., None]
    new_v = inv_ut @ vb_c
    k_cum = inv_ut @ (kb_c * exp_cum)
    intra_attn = (q_c @ mx.swapaxes(k_c, -1, -2)) * pw_decay
    q_dec = q_c * exp_cum
    k_dec = k_c * mx.exp(cum_lg[..., -1:] - cum_lg)[..., None]
    chunk_decay = mx.exp(cum_lg[..., -1])[..., None, None]
    S = mx.zeros((B, Hv, Dk, Dv), dtype=mx.float32) if state is None else mx.swapaxes(state.astype(mx.float32), -1, -2)
    outs = []
    for i in range(num_chunks):
        v_new = new_v[:, :, i] - k_cum[:, :, i] @ S
        y_i = q_dec[:, :, i] @ S + intra_attn[:, :, i] @ v_new
        outs.append(y_i)
        S = S * chunk_decay[:, :, i] + mx.swapaxes(k_dec[:, :, i], -1, -2) @ v_new
    y = mx.concatenate(outs, axis=2)[:, :, :T, :]
    y = mx.transpose(y, (0, 2, 1, 3)).astype(orig_dtype)
    return y, mx.swapaxes(S, -1, -2)


def _mark_spans(weights, targets, token_ids, value):
    width = len(token_ids)
    if width == 0 or targets.shape[1] < width:
        return
    matches = mx.ones((targets.shape[0], targets.shape[1] - width + 1), dtype=mx.bool_)
    for index, token_id in enumerate(token_ids):
        matches = mx.logical_and(matches, targets[:, index:index + targets.shape[1] - width + 1] == token_id)
    for index in range(width):
        current = weights[:, index:index + targets.shape[1] - width + 1]
        weights[:, index:index + targets.shape[1] - width + 1] = mx.where(matches, value, current)


def _encode_needle(tokenizer, text):
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    special_ids = set(getattr(tokenizer, "all_special_ids", []))
    while token_ids and token_ids[0] in special_ids:
        token_ids = token_ids[1:]
    while token_ids and token_ids[-1] in special_ids:
        token_ids = token_ids[:-1]
    return token_ids


def make_action_loss(tokenizer, action_weights, reason_weight):
    needles = [(_encode_needle(tokenizer, f'action":"{action}'), float(weight)) for action, weight in action_weights.items()]
    if reason_weight != 1.0:
        needles.extend(
            (_encode_needle(tokenizer, f'reasonTag":"{tag}'), float(reason_weight))
            for tag in (
                "active_diagnostic", "needed_for_edit", "task_constraint", "stale_read",
                "duplicate_read", "broad_dump", "superseded_by_edit", "routine_read",
            )
        )

    def loss(model, batch, lengths):
        inputs = batch[:, :-1]
        targets = batch[:, 1:]
        logits = model(inputs)
        steps = mx.arange(1, targets.shape[1] + 1)
        mask = mx.logical_and(steps >= lengths[:, 0:1], steps <= lengths[:, 1:])
        token_weights = mx.ones(targets.shape, dtype=mx.float32)
        for token_ids, weight in needles:
            _mark_spans(token_weights, targets, token_ids, weight)
        ce = nn.losses.cross_entropy(logits, targets) * mask
        ntoks = mask.sum()
        weighted = ce * token_weights
        total_weight = (token_weights * mask).sum()
        return weighted.astype(mx.float32).sum() / total_weight, ntoks

    return loss


def _parse_weight(raw):
    weight = float(raw)
    # Keep weights nonzero in float32 and leave room for the reduction over all target tokens.
    if not 2 ** -126 <= weight <= 1_000:
        raise ValueError("weights must be positive normal float32 values no greater than 1000")
    return weight


def _parse_action_weights(raw):
    weights = {}
    for item in raw.split(","):
        name, separator, value = item.partition("=")
        if name not in ("keep", "drop", "fold") or not separator or name in weights:
            raise ValueError("--action-weights requires keep=N,drop=N,fold=N")
        weights[name] = _parse_weight(value)
    if set(weights) != {"keep", "drop", "fold"}:
        raise ValueError("--action-weights requires keep=N,drop=N,fold=N")
    return weights


def _load_with_action_loss(*args, **kwargs):
    global _ACTION_LOSS
    model, tokenizer = _ORIG_LOAD(*args, **kwargs)
    action_weights, reason_weight = _ACTION_CONFIG
    _ACTION_LOSS = make_action_loss(tokenizer, action_weights, reason_weight)
    return model, tokenizer


def _train_with_action_loss(*args, **kwargs):
    if _ACTION_LOSS is not None:
        kwargs["loss"] = _ACTION_LOSS
    return _ORIG_TRAIN(*args, **kwargs)


def _self_check() -> None:
    mx.random.seed(7)
    shape = (1, 70, 2, 4)
    q = mx.random.normal(shape) * 0.1
    k = mx.random.normal(shape) * 0.1
    v = mx.random.normal((1, 70, 4, 8)) * 0.2
    a = mx.random.normal((1, 70, 4)) * 0.2
    b = mx.random.normal((1, 70, 4)) * 0.2
    initial = mx.random.normal((1, 4, 8, 4)) * 0.1
    mask = mx.concatenate([mx.ones((1, 67), dtype=mx.bool_), mx.zeros((1, 3), dtype=mx.bool_)], axis=1)

    def run(fn, q, k, v, a, b, initial, masked):
        if masked is not None:
            visible = masked[..., None, None]
            q, k, v = (mx.where(visible, x, 0) for x in (q, k, v))
        decay = mx.exp(-nn.softplus(a) * 0.1)
        beta = mx.sigmoid(b)
        out, final = fn(q, k, v, decay, beta, initial, masked)
        loss = (out * out).sum() + final.sum() * 0.01
        return loss, out, final

    results = {}
    for masked in (None, mask):
        reference = mx.value_and_grad(run, argnums=(1, 2, 3, 4, 5, 6))
        (ref_loss, ref_out, ref_final), ref_grads = reference(
            _ORIG_GATED_DELTA_OPS, q, k, v, a, b, initial, masked
        )
        (got_loss, got_out, got_final), got_grads = reference(
            chunked_gated_delta_ops, q, k, v, a, b, initial, masked
        )
        mx.eval(ref_loss, got_loss, ref_out, got_out, ref_final, got_final, ref_grads, got_grads)
        errors = [
            float(mx.max(mx.abs(ref_out - got_out))),
            float(mx.max(mx.abs(ref_final - got_final))),
            *[float(mx.max(mx.abs(r - c))) for r, c in zip(ref_grads, got_grads)],
        ]
        if not all(0.0 <= error < 5e-4 for error in errors):
            raise AssertionError(f"chunked parity failed: masked={masked is not None}, errors={errors}")
        results["masked_fallback" if masked is not None else "unmasked"] = {"max_abs_error": max(errors)}

    stress = mx.eye(64, dtype=mx.float32) + mx.tril(mx.full((64, 64), 0.9), -1)
    inverse, gradient = mx.value_and_grad(lambda x: lower_tri_inv(x).sum())(stress)
    mx.eval(inverse, gradient)
    bad = int(mx.sum(~mx.isfinite(inverse)) + mx.sum(~mx.isfinite(gradient)))
    if bad:
        raise AssertionError(f"triangular inverse produced {bad} non-finite values")

    class AsciiTokenizer:
        @staticmethod
        def encode(text, **_kwargs):
            return [ord(char) for char in text]

    class ZeroModel:
        def __call__(self, inputs):
            logits = mx.zeros((inputs.shape[0], inputs.shape[1], 512))
            logits[:, :, 0] = -mx.arange(inputs.shape[1]) * 0.01
            return logits

    texts = [
        '{"decisions":[{"handle":"keep","action":"keep","reasonTag":"needed_for_edit"}]}',
        '{"decisions":[{"handle":"h9","action":"drop","reasonTag":"broad_dump"}]}',
    ]
    batch = mx.array([[ord(char) for char in text] + [0] * (max(map(len, texts)) + 1 - len(text)) for text in texts])
    lengths = mx.array([[0, len(text)] for text in texts])
    tokenizer = AsciiTokenizer()
    unity = make_action_loss(tokenizer, {"keep": 1.0, "drop": 1.0, "fold": 1.0}, 1.0)
    (unity_value, _), (default_value, _) = unity(ZeroModel(), batch, lengths), default_loss(ZeroModel(), batch, lengths)
    mx.eval(unity_value, default_value)
    unity_error = abs(float(unity_value - default_value))
    if not unity_error < 1e-7:
        raise AssertionError(f"all-weight-1 action loss differs from default: {unity_error}")

    configured = {"keep": 6.0, "drop": 3.0, "fold": 1.0}
    reason_weight = 2.0
    reference_ce = nn.losses.cross_entropy(ZeroModel()(batch[:, :-1]), batch[:, 1:])
    mx.eval(reference_ce)
    ce_values = reference_ce.tolist()
    expected_numerator = 0.0
    expected_weight = 0.0
    for row, text in enumerate(texts):
        target = text[1:]
        weights = [1.0] * len(target)
        for action, weight in configured.items():
            needle = f'action":"{action}'
            start = target.find(needle)
            if start >= 0:
                for index in range(start, start + len(needle)):
                    weights[index] = weight
        for tag in (
            "active_diagnostic", "needed_for_edit", "task_constraint", "stale_read",
            "duplicate_read", "broad_dump", "superseded_by_edit", "routine_read",
        ):
            needle = f'reasonTag":"{tag}'
            start = target.find(needle)
            if start >= 0:
                for index in range(start, start + len(needle)):
                    weights[index] = reason_weight
        for index, weight in enumerate(weights):
            expected_numerator += ce_values[row][index] * weight
            expected_weight += weight
        expected_numerator += ce_values[row][len(text) - 1]
        expected_weight += 1
    expected = expected_numerator / expected_weight
    weighted_loss = make_action_loss(tokenizer, configured, reason_weight)
    actual, _ = weighted_loss(ZeroModel(), batch, lengths)
    mx.eval(actual)
    weighted_error = abs(float(actual) - expected)
    if not weighted_error < 1e-5:
        raise AssertionError(f"weighted action loss expected {expected}, got {float(actual)}")
    results["action_weights"] = {
        "default_max_abs_error": unity_error,
        "weighted_expected": expected,
        "weighted_actual": float(actual),
        "handle_action_text_excluded": True,
    }
    print(json.dumps({"self_check": "PASS", "parity": results, "tri_inverse_non_finite": bad}, indent=2))


def main() -> None:
    global _ACTION_CONFIG
    if sys.argv[1:] == ["--self-check"]:
        _self_check()
        return
    args = sys.argv[1:]
    action_raw = None
    reason_raw = None
    for flag in ("--action-weights", "--reason-weight"):
        if flag in args:
            index = args.index(flag)
            if index + 1 >= len(args):
                raise SystemExit(f"{flag} requires a value")
            if flag == "--action-weights":
                action_raw = args[index + 1]
            else:
                reason_raw = args[index + 1]
            del args[index:index + 2]
    if action_raw is None:
        if reason_raw is not None:
            raise SystemExit("--reason-weight requires --action-weights")
    else:
        try:
            action_weights = _parse_action_weights(action_raw)
            reason_weight = _parse_weight(reason_raw) if reason_raw is not None else 1.0
        except ValueError as error:
            raise SystemExit(str(error)) from error
        _ACTION_CONFIG = (action_weights, reason_weight)
        mlx_lora.load = _load_with_action_loss
        mlx_lora.train = _train_with_action_loss
    gd.gated_delta_ops = chunked_gated_delta_ops
    sys.argv = [sys.argv[0], *args]
    mlx_lora.main()


if __name__ == "__main__":
    main()
