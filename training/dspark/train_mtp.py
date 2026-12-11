#!/usr/bin/env python3
"""Train a small parallel MTP head on captured frozen target features with native MLX.

This head is an experiment interface, not an implementation of Inkling's bundled DSpark.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
from importlib.metadata import version

import mlx.core as mx
import mlx.optimizers as optim


def predict(params, features, horizons, vocab):
    x = (features - params['mean']) * params['inv_std']
    hidden = mx.tanh(x @ params['w1'] + params['b1'])
    return (hidden @ params['w2'] + params['b2']).reshape(-1, horizons, vocab)


def train(args):
    if args.steps < 1 or args.width < 1 or args.vocab_size < 2 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError('steps/width/lr must be positive and vocab-size >=2')
    if args.device == 'gpu' and not mx.metal.is_available():
        raise ValueError('Metal GPU unavailable; choose --device cpu explicitly for CPU runs')
    mx.set_default_device(mx.gpu if args.device == 'gpu' else mx.cpu)
    mx.random.seed(args.seed)
    data = mx.load(str(args.data))
    tx, ty, vx, vy = (data[k] for k in ('train_features', 'train_labels', 'eval_features', 'eval_labels'))
    if tx.ndim != 2 or vx.ndim != 2 or tx.shape[0] == 0 or vx.shape[0] == 0 or tx.shape[1] != vx.shape[1] or tx.shape[1] == 0:
        raise ValueError('Train/eval features need matching nonempty [rows, features] shapes')
    for x, y in ((tx, ty), (vx, vy)):
        if x.dtype not in (mx.float32, mx.float16, mx.bfloat16):
            raise ValueError('Features must be float32, float16 or bfloat16')
        if y.shape != (x.shape[0], 8) or y.dtype not in (mx.int32, mx.uint32, mx.int64, mx.uint64):
            raise ValueError('Labels must be integer [rows,8] future-token IDs')
        if not bool(mx.all(mx.isfinite(x)).item()) or not bool(mx.all((y >= 0) & (y < args.vocab_size)).item()):
            raise ValueError('Features must be finite and labels within vocabulary')
    tx, vx = tx.astype(mx.float32), vx.astype(mx.float32)
    mean = mx.mean(tx, axis=0)
    inv_std = mx.rsqrt(mx.var(tx, axis=0) + 1e-5)
    dims = tx.shape[1]
    params = {'w1': mx.random.normal((dims, args.width)) / math.sqrt(dims), 'b1': mx.zeros(args.width),
              'w2': mx.random.normal((args.width, 8 * args.vocab_size)) / math.sqrt(args.width),
              'b2': mx.zeros(8 * args.vocab_size)}

    def loss(weights, x, y):
        p = {**weights, 'mean': mean, 'inv_std': inv_std}
        logits = predict(p, x, 8, args.vocab_size)
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        return -mx.mean(mx.take_along_axis(log_probs, y[..., None], axis=-1))

    initial = loss(params, vx, vy).item()
    loss_grad = mx.value_and_grad(loss)
    optimizer = optim.Adam(learning_rate=args.lr)
    start = time.perf_counter()
    for _ in range(args.steps):
        value, grads = loss_grad(params, tx, ty)
        optimizer.update(params, grads)
        mx.eval(params, optimizer.state, value)
    elapsed = (time.perf_counter() - start) * 1000
    final_loss = loss(params, vx, vy).item()
    if not math.isfinite(final_loss):
        raise ValueError('Training produced non-finite loss')
    saved = {**params, 'mean': mean, 'inv_std': inv_std}
    logits = predict(saved, vx, 8, args.vocab_size)
    predicted = mx.argmax(logits, axis=-1)
    accuracy = mx.mean((predicted == vy).astype(mx.float32), axis=0)
    mx.eval(predicted, accuracy, saved)
    times = []
    for rep in range(15):
        start = time.perf_counter()
        draft = predict(saved, vx[:1], 8, args.vocab_size)
        ids = mx.argmax(draft, axis=-1)
        mx.eval(ids)
        ids.tolist()
        if rep >= 3:
            times.append((time.perf_counter() - start) * 1000)
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / 'drafter.safetensors'
    mx.save_safetensors(str(checkpoint), saved)
    receipt = {'version': 1, 'mlx_version': version('mlx'), 'device': args.device, 'seed': args.seed,
               'steps': args.steps, 'width': args.width, 'vocab_size': args.vocab_size, 'horizons': 8,
               'feature_dim': dims, 'train_rows': tx.shape[0], 'eval_rows': vx.shape[0],
               'initial_eval_loss': initial, 'eval_loss': final_loss, 'eval_horizon_accuracy': accuracy.tolist(),
               'training_ms': elapsed, 'draft_head_median_ms': statistics.median(times),
               'draft_latency_scope': 'One native8-horizon head plus argmax and host readback; excludes target feature extraction/verification.12samples after3warmups.',
               'data_sha256': hashlib.sha256(args.data.read_bytes()).hexdigest(),
               'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
               'scope': 'Captured-feature MTP head; no Inkling checkpoint download, bundled DSpark compatibility, browser execution, or full-model quality claim.'}
    (args.out / 'receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
    (args.out / 'eval_predictions.json').write_text(json.dumps(predicted.tolist()) + '\n')
    print(json.dumps(receipt, allow_nan=False))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--vocab-size', required=True, type=int)
    parser.add_argument('--width', default=128, type=int)
    parser.add_argument('--steps', default=200, type=int)
    parser.add_argument('--lr', default=.01, type=float)
    parser.add_argument('--seed', default=20261204, type=int)
    parser.add_argument('--device', choices=('gpu', 'cpu'), default='gpu')
    args = parser.parse_args()
    try:
        train(args)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(2, f'Invalid training input: {exc}\n')


if __name__ == '__main__':
    main()
