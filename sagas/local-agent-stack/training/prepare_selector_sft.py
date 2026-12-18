#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Track 3b Runtime #2 Keep/Fold/Drop Selector — MLX LoRA SFT & On-Policy Distillation (OPD)
Dataset Preparation, Class Balancing, Contamination Guard, and Config Generator.

Consumes one or more leak-free JSONL files exported by:
  bun sagas/local-agent-stack/eval/bench-selector.ts --export-sft <path>

Targets the D5-locked Runtime #2 base models:
  - qwen35-2b    (Primary:      Qwen/Qwen3.5-2B, 1.28 GB Q4, Apache-2.0)
  - qwen35-0.8b  (Challenger 1: Qwen/Qwen3.5-0.8B, 532 MB Q4, Apache-2.0)
  - olmicro-810m (Challenger 2: allenai/olmicro-810m-base, 810M, Apache-2.0)

Zero external Python dependencies required to prepare, validate, balance, mine OPD
hard negatives, and generate mlx_lm.lora configs (pure Python 3 stdlib).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shlex
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SELECTOR_SCHEMA_VERSION = "runtime2-selector-v1"
SELECTOR_ACTIONS = ("keep", "fold", "drop")
SELECTOR_REASON_TAGS = (
    "active_diagnostic",
    "needed_for_edit",
    "task_constraint",
    "stale_read",
    "duplicate_read",
    "broad_dump",
    "superseded_by_edit",
    "routine_read",
)

# Exact bench-selector.ts SFT_LEAK_RE tokens plus frozen Eval v1 rubric JSON keys (both raw and JSON-escaped).
LEAK_RE = re.compile(
    r"\b(?:steward_handle|judge_verdict|ground_truth|oracle_label|model_family|"
    r"gavrielcohen89|harness-reliability)\b|"
    r'"must_preserve\\*"\s*:|"id\\*"\s*:\s*\\*"scoring-rule\\*"|"evidence\\*"\s*:\s*\{\s*\\*"facts\\*"',
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ModelPreset:
    key: str
    model_id: str
    role: str
    architecture: str
    lora_rank: int
    lora_scale: float
    lora_dropout: float
    num_layers: int
    batch_size: int
    grad_accumulation_steps: int
    learning_rate: float
    max_seq_length: int
    iters: int
    save_every: int
    steps_per_eval: int
    val_batches: int
    disable_thinking: bool


MODEL_PRESETS: dict[str, ModelPreset] = {
    "qwen35-2b": ModelPreset(
        key="qwen35-2b",
        model_id="Qwen/Qwen3.5-2B",
        role="primary (D5 locked)",
        architecture="Qwen3.5 Gated DeltaNet + Attention hybrid (1.28 GB Q4, Apache-2.0)",
        lora_rank=16,
        lora_scale=20.0,
        lora_dropout=0.05,
        num_layers=16,
        batch_size=1,
        grad_accumulation_steps=4,
        learning_rate=5e-5,
        max_seq_length=5120,
        iters=300,
        save_every=50,
        steps_per_eval=25,
        val_batches=-1,
        disable_thinking=True,
    ),
    "qwen35-0.8b": ModelPreset(
        key="qwen35-0.8b",
        model_id="Qwen/Qwen3.5-0.8B",
        role="challenger 1 (D5 locked)",
        architecture="Qwen3.5 Gated DeltaNet + Attention hybrid (532 MB Q4, Apache-2.0)",
        lora_rank=16,
        lora_scale=20.0,
        lora_dropout=0.05,
        num_layers=16,
        batch_size=1,
        grad_accumulation_steps=4,
        learning_rate=8e-5,
        max_seq_length=5120,
        iters=300,
        save_every=50,
        steps_per_eval=25,
        val_batches=-1,
        disable_thinking=True,
    ),
    "olmicro-810m": ModelPreset(
        key="olmicro-810m",
        model_id="allenai/olmicro-810m-base",
        role="challenger 2 (D5 locked)",
        architecture="Olmicro 810M dense base (Apache-2.0, requires SFT for strict JSON)",
        lora_rank=32,
        lora_scale=32.0,
        lora_dropout=0.05,
        num_layers=-1,
        batch_size=4,
        grad_accumulation_steps=2,
        learning_rate=1e-4,
        max_seq_length=4096,
        iters=400,
        save_every=50,
        steps_per_eval=25,
        val_batches=-1,
        disable_thinking=False,
    ),
}


@dataclass
class ValidatedRow:
    episode_id: str
    task_id: str
    split: str  # "train" | "val"
    source: str
    checkpoint_turn: int
    messages: list[dict[str, str]]
    actions: list[str]
    has_keep: bool
    has_drop: bool
    has_diagnostics: bool
    has_retractions: bool


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def deterministic_split_for_task(task_id: str) -> str:
    digest = hashlib.sha256(task_id.encode("utf-8")).digest()
    return "val" if (digest[0] % 5 == 0) else "train"


def strict_json(text: str, label: str) -> Any:
    """Reject ambiguous objects and the non-JSON numbers Python accepts by default."""
    def number(token: str) -> float:
        value = float(token)
        if not math.isfinite(value):
            raise ValueError(f"{label}: non-finite number")
        return value

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError(f"{label}: duplicate JSON key")
        return obj

    return json.loads(text, parse_constant=number, parse_float=number, object_pairs_hook=unique)


def validate_selector_target_row(raw: dict[str, Any], row_label: str) -> ValidatedRow:
    """Validate one exported SFT row against runtime2-selector-v1 strict JSON & safety contracts."""
    if any(
        isinstance(info, dict) and info.get("answerVisibleCurrentTree") is True
        for info in (raw, raw.get("meta"), raw.get("metrics"))
    ):
        raise ValueError(f"{row_label}: answerVisibleCurrentTree=true trace refused for training")

    if raw.get("schemaVersion") != SELECTOR_SCHEMA_VERSION:
        raise ValueError(
            f"{row_label}: unsupported schemaVersion={raw.get('schemaVersion')!r} "
            f"(expected {SELECTOR_SCHEMA_VERSION!r})"
        )

    episode_id = str(raw.get("id") or "").strip()
    task_id = str(raw.get("taskId") or "").strip()
    if not episode_id or not task_id:
        raise ValueError(f"{row_label}: missing non-empty id or taskId")

    split = raw.get("split")
    if split is not None and split not in ("train", "val"):
        raise ValueError(f"{row_label}: invalid split={split!r} (expected 'train' or 'val')")

    msgs = raw.get("messages")
    if not isinstance(msgs, list) or len(msgs) != 3:
        raise ValueError(f"{row_label}: expected 3 chat messages [system, user, assistant]")

    expected_roles = ("system", "user", "assistant")
    clean_msgs: list[dict[str, str]] = []
    for idx, exp_role in enumerate(expected_roles):
        m = msgs[idx]
        if not isinstance(m, dict) or m.get("role") != exp_role or not isinstance(m.get("content"), str):
            raise ValueError(f"{row_label}: message[{idx}] must have role={exp_role!r} and string content")
        clean_msgs.append({"role": exp_role, "content": m["content"]})

    # Parse user SelectorInputView JSON
    try:
        view = strict_json(clean_msgs[1]["content"], row_label)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{row_label}: user content is not valid JSON ({exc})") from exc

    if not isinstance(view, dict) or not isinstance(view.get("candidates"), list) or len(view["candidates"]) == 0:
        raise ValueError(f"{row_label}: user SelectorInputView missing non-empty candidates list")

    if view.get("schemaVersion") != SELECTOR_SCHEMA_VERSION:
        raise ValueError(f"{row_label}: unsupported user SelectorInputView schemaVersion")

    cand_by_handle: dict[str, dict[str, Any]] = {}
    for c in view["candidates"]:
        if not isinstance(c, dict) or not isinstance(c.get("handle"), str) or not c["handle"].strip():
            raise ValueError(f"{row_label}: invalid candidate entry in user view")
        h = c["handle"]
        if h != h.strip().strip("\ufeff"):
            raise ValueError(f"{row_label}: invalid candidate handle {h!r}")
        if h in cand_by_handle:
            raise ValueError(f"{row_label}: duplicate candidate handle {h!r} in user view")
        # selector.ts reads diagnosticExcerpts[0] for every decision without its own signalExcerpt.
        excerpts = c.get("diagnosticExcerpts")
        if not isinstance(excerpts, list) or not all(isinstance(e, str) for e in excerpts):
            raise ValueError(f"{row_label}: candidate {h!r} needs a diagnosticExcerpts list of strings")
        cand_by_handle[h] = c

    # Parse assistant content strictly (no markdown fences or leading prose)
    assistant_text = clean_msgs[2]["content"]
    if assistant_text != assistant_text.strip() or not assistant_text.startswith("{"):
        raise ValueError(f"{row_label}: assistant content must be strict bare JSON object")
    try:
        parsed = strict_json(assistant_text, row_label)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{row_label}: assistant content invalid JSON ({exc})") from exc

    if not isinstance(parsed, dict) or set(parsed.keys()) != {"decisions"} or not isinstance(parsed["decisions"], list):
        raise ValueError(f"{row_label}: assistant JSON must have sole top-level key 'decisions' (list)")

    seen_handles: set[str] = set()
    actions: list[str] = []
    for dec in parsed["decisions"]:
        if not isinstance(dec, dict):
            raise ValueError(f"{row_label}: decision entry must be an object")
        if dec.keys() - {"handle", "action", "reasonTag", "signalExcerpt"} or not isinstance(
            dec.get("signalExcerpt", ""), str
        ):
            raise ValueError(f"{row_label}: unexpected decision field or non-string signalExcerpt")
        h = dec.get("handle")
        action = dec.get("action")
        reason = dec.get("reasonTag")
        if not isinstance(h, str) or h not in cand_by_handle:
            raise ValueError(f"{row_label}: unknown decision handle {h!r}")
        if h in seen_handles:
            raise ValueError(f"{row_label}: duplicate decision for handle {h!r}")
        seen_handles.add(h)
        if action not in SELECTOR_ACTIONS:
            raise ValueError(f"{row_label}: invalid action {action!r} for {h}")
        if reason not in SELECTOR_REASON_TAGS:
            raise ValueError(f"{row_label}: invalid reasonTag {reason!r} for {h}")

        cand = cand_by_handle[h]
        # Deterministic safety invariant (mirrors selector.ts): never train on unsafe drops.
        if action == "drop" and (
            bool(cand.get("hasDiagnosticSignal"))
            or bool(cand.get("hasRetractionOrDecision"))
            or cand.get("toolName") == "search_history"
        ):
            raise ValueError(
                f"{row_label}: unsafe 'drop' target on protected handle {h} "
                f"(diag={cand.get('hasDiagnosticSignal')}, retract={cand.get('hasRetractionOrDecision')}, "
                f"tool={cand.get('toolName')})"
            )
        actions.append(action)

    missing = set(cand_by_handle.keys()) - seen_handles
    if missing:
        raise ValueError(f"{row_label}: assistant target missing candidate handles {sorted(missing)}")

    # Canonicalize assistant JSON compactly without changing semantics.
    clean_msgs[2]["content"] = json.dumps(parsed, separators=(",", ":"), ensure_ascii=False)

    meta = raw.get("meta") if isinstance(raw.get("meta"), dict) else {}
    return ValidatedRow(
        episode_id=episode_id,
        task_id=task_id,
        split=split or deterministic_split_for_task(task_id),
        source=str(raw.get("source") or "unknown"),
        checkpoint_turn=int(raw.get("checkpointTurn") or 0),
        messages=clean_msgs,
        actions=actions,
        has_keep=("keep" in actions),
        has_drop=("drop" in actions),
        has_diagnostics=bool(meta.get("hasDiagnostics")) or any(
            bool(c.get("hasDiagnosticSignal")) for c in cand_by_handle.values()
        ),
        has_retractions=bool(meta.get("hasRetractions")) or any(
            bool(c.get("hasRetractionOrDecision")) for c in cand_by_handle.values()
        ),
    )


def recorded_export_digests(sidecar: Path) -> set[str]:
    digests: set[str] = set()
    for raw in sidecar.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        token = line.split()[0].lower()
        if len(token) != 64 or any(c not in "0123456789abcdef" for c in token):
            raise ValueError(f"{sidecar}: expected a sha256sum digest")
        digests.add(token)
    if not digests:
        raise ValueError(f"{sidecar}: expected a sha256sum digest")
    return digests


def require_recorded_export_hash(failure_path: Path, input_digests: dict[str, str]) -> None:
    """Reject a failure log whose sibling student-input.sha256 does not match an input export."""
    sidecar = failure_path.parent / "student-input.sha256"
    if not sidecar.is_file():
        return
    wanted = recorded_export_digests(sidecar)
    have = {digest.lower() for digest in input_digests.values()}
    if not wanted <= have:
        raise ValueError(
            f"{sidecar}: recorded export digest does not match the current selector export"
        )


def load_opd_failure_ids(
    paths: list[Path],
    oracle_by_episode: dict[str, ValidatedRow | None],
    input_digests: dict[str, str],
) -> tuple[set[str], set[str], int]:
    """
    Return hard-negative IDs, unmatched receipt IDs, and failure logs with no export hash.

    Accepts either:
      - JSONL rows or a JSON list/object with key 'episodes' / 'failures' / 'rows', where each item has
        'episodeId' or 'id', plus any of:
          * strictJsonValid == False
          * usedFallback == True
          * safetyOverrides > 0 (int or non-empty list)
          * missedCriticalKeeps > 0 (int or non-empty list)
          * oracleAgreementPct < 90.0
          * studentDecisions / decisions: list compared directly against the Oracle target
    """
    hard_ids: set[str] = set()
    unmatched_ids: set[str] = set()
    missing_export_hash = 0
    for path in paths:
        if not (path.parent / "student-input.sha256").is_file():
            missing_export_hash += 1
        require_recorded_export_hash(path, input_digests)
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        records: list[dict[str, Any]] = []
        if text.startswith("{") or text.startswith("["):
            try:
                obj = json.loads(text)
            except json.JSONDecodeError:
                obj = None
            if isinstance(obj, list):
                records = [r for r in obj if isinstance(r, dict)]
            elif isinstance(obj, dict):
                for key in ("episodes", "failures", "rows", "results"):
                    if isinstance(obj.get(key), list):
                        records = [r for r in obj[key] if isinstance(r, dict)]
                        break
                else:
                    records = [obj]
        if not records:
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if isinstance(item, dict):
                    records.append(item)

        for rec in records:
            ep_id = str(rec.get("episodeId") or rec.get("id") or "").strip()
            if not ep_id:
                continue
            if ep_id not in oracle_by_episode:
                unmatched_ids.add(ep_id)
            oracle = oracle_by_episode.get(ep_id)
            if oracle is None and ep_id in oracle_by_episode:
                raise ValueError(f"{path}: failure receipt names ambiguous selector episode {ep_id!r}")
            is_hard = False
            if rec.get("strictJsonValid") is False or rec.get("usedFallback") is True:
                is_hard = True
            ov = rec.get("safetyOverrides")
            if (isinstance(ov, int) and ov > 0) or (isinstance(ov, list) and len(ov) > 0):
                is_hard = True
            mk = rec.get("missedCriticalKeeps")
            if (isinstance(mk, int) and mk > 0) or (isinstance(mk, list) and len(mk) > 0):
                is_hard = True
            agr = rec.get("oracleAgreementPct")
            if isinstance(agr, (int, float)) and agr < 90.0:
                is_hard = True

            # Optional direct comparison of studentDecisions against Oracle decisions
            stud_decs = rec.get("studentDecisions")
            if not isinstance(stud_decs, list):
                stud_decs = rec.get("decisions")
            if not is_hard and isinstance(stud_decs, list) and oracle is not None:
                oracle_parsed = json.loads(oracle.messages[2]["content"])["decisions"]
                oracle_map = {d["handle"]: d["action"] for d in oracle_parsed}
                stud_map = {
                    d.get("handle"): d.get("action")
                    for d in stud_decs
                    if isinstance(d, dict) and isinstance(d.get("handle"), str)
                }
                if len(stud_decs) != len(stud_map) or stud_map.keys() != oracle_map.keys():
                    is_hard = True
                else:
                    matches = sum(1 for h, a in oracle_map.items() if stud_map.get(h) == a)
                    missed_keep = any(a == "keep" and stud_map.get(h) != "keep" for h, a in oracle_map.items())
                    if missed_keep or (oracle_map and (matches / len(oracle_map)) < 0.90):
                        is_hard = True

            if is_hard:
                hard_ids.add(ep_id)
    return hard_ids, unmatched_ids, missing_export_hash


def render_mlx_lora_yaml(
    preset: ModelPreset,
    model_id: str,
    data_dir: Path,
    adapter_dir: Path,
    iters: int,
    learning_rate: float,
    batch_size: int,
    max_seq_length: int,
    seed: int,
    lora_keys: list[str] | None,
) -> str:
    lines = [
        f"# Runtime #2 Keep/Fold/Drop Selector — mlx_lm.lora config ({preset.key}: {preset.role})",
        f"# Architecture: {preset.architecture}",
        "# Generated by sagas/local-agent-stack/training/prepare_selector_sft.py",
        "#",
        "# IMPORTANT for Qwen3.5 (2B / 0.8B):",
        "#   - mask_prompt: true computes loss ONLY on the strict JSON assistant response.",
        "#   - Serve with thinking disabled (--reasoning-budget 0 in llama-server, or enable_thinking=False",
        "#     in chat template) so Runtime #2 emits strict JSON with zero <think> overhead.",
        "",
        f"model: {json.dumps(model_id)}",
        "train: true",
        "fine_tune_type: lora",
        f"data: {json.dumps(str(data_dir))}",
        "mask_prompt: true",
        "grad_checkpoint: true",
        f"seed: {seed}",
        f"num_layers: {preset.num_layers}",
        f"batch_size: {batch_size}",
        f"grad_accumulation_steps: {preset.grad_accumulation_steps}",
        f"iters: {iters}",
        f"learning_rate: {learning_rate}",
        f"max_seq_length: {max_seq_length}",
        "steps_per_report: 10",
        f"steps_per_eval: {preset.steps_per_eval}",
        f"val_batches: {preset.val_batches}",
        f"save_every: {preset.save_every}",
        f"adapter_path: {json.dumps(str(adapter_dir))}",
        "",
        "lora_parameters:",
        f"  rank: {preset.lora_rank}",
        f"  scale: {preset.lora_scale}",
        f"  dropout: {preset.lora_dropout}",
    ]
    if preset.key.startswith("qwen35-"):
        lines.insert(lines.index("lora_parameters:"), "clear_cache_threshold: 2048")
    if preset.key == "olmicro-810m":
        lines.insert(3, "# Olmicro needs an MLX model implementation and a tokenizer with a chat template.")
    if lora_keys:
        lines.append("  keys:")
        for k in lora_keys:
            lines.append(f"    - {json.dumps(k)}")
    else:
        lines.append("  # keys omitted by default so mlx_lm targets all supported linear layers")
        lines.append("  # (including both linear_attn Gated DeltaNet and self_attn + mlp blocks on Qwen3.5).")
    return "\n".join(lines) + "\n"


def count_actions(rows: list[ValidatedRow]) -> dict[str, int]:
    c: Counter[str] = Counter()
    for r in rows:
        c.update(r.actions)
    return {a: int(c.get(a, 0)) for a in SELECTOR_ACTIONS}


def prepare_dataset(
    input_paths: list[Path],
    out_dir: Path,
    preset_key: str,
    *,
    model_override: str | None = None,
    holdout_tasks: set[str] | None = None,
    opd_paths: list[Path] | None = None,
    keep_weight: int = 3,
    drop_weight: int = 2,
    opd_weight: int = 2,
    max_row_repeat: int = 6,
    seed: int = 42,
    iters_override: int | None = None,
    lr_override: float | None = None,
    batch_size_override: int | None = None,
    max_seq_length_override: int | None = None,
    lora_keys: list[str] | None = None,
    strict_leak_fail: bool = False,
) -> dict[str, Any]:
    if preset_key not in MODEL_PRESETS:
        raise ValueError(f"Unknown --preset {preset_key!r}; expected one of {sorted(MODEL_PRESETS)}")
    for name, val in [
        ("keep_weight", keep_weight),
        ("drop_weight", drop_weight),
        ("opd_weight", opd_weight),
        ("max_row_repeat", max_row_repeat),
    ]:
        if val < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be >= 1 (got {val})")

    preset = MODEL_PRESETS[preset_key]
    model_id = model_override or preset.model_id
    holdout_set = holdout_tasks or set()

    episodes_seen: dict[tuple[str, str, int], tuple[ValidatedRow, str]] = {}
    rows: list[ValidatedRow] = []
    task_split_seen: dict[str, str] = {}
    prompt_split_seen: dict[tuple[str, str], str] = {}
    leak_hits = 0
    duplicates_skipped = 0
    input_digests: dict[str, str] = {}

    for path in input_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Input SFT JSONL not found: {path}")
        # Bind the receipt to the exact bytes parsed, even if an export is regenerated.
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if input_digests.setdefault(str(path), digest) != digest:
            raise ValueError(f"{path}: selector export changed between reads")
        text = data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        for lineno, line in enumerate(text.split("\n"), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            if LEAK_RE.search(stripped):
                leak_hits += 1
                if strict_leak_fail:
                    raise ValueError(f"{path}:{lineno}: contamination/leak pattern detected")
                continue
            try:
                raw = strict_json(stripped, f"{path.name}:{lineno}")
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON line ({exc})") from exc
            if not isinstance(raw, dict):
                raise ValueError(f"{path}:{lineno}: expected JSON object")

            row = validate_selector_target_row(raw, f"{path.name}:{lineno}")
            effective_split = "val" if row.task_id in holdout_set else row.split
            prev_split = task_split_seen.get(row.task_id)
            if prev_split is not None and prev_split != effective_split:
                raise ValueError(
                    f"Task-disjoint split violation: taskId={row.task_id!r} appeared in both "
                    f"{prev_split!r} and {effective_split!r} (seen at {path.name}:{lineno})"
                )
            task_split_seen[row.task_id] = effective_split
            row.split = effective_split

            dkey = (row.episode_id, row.task_id, row.checkpoint_turn)
            seen = episodes_seen.get(dkey)
            if seen is not None:
                previous, location = seen
                if previous.messages != row.messages:
                    raise ValueError(
                        f"Conflicting selector episode {row.episode_id!r}: "
                        f"{location} and {path}:{lineno} have different messages"
                    )
                duplicates_skipped += 1
                continue
            prompt = (row.messages[0]["content"], row.messages[1]["content"])
            prompt_split = prompt_split_seen.get(prompt)
            if prompt_split is not None and prompt_split != effective_split:
                raise ValueError(f"Prompt-disjoint split violation: identical selector prompt in both "
                                 f"{prompt_split!r} and {effective_split!r} (seen at {path.name}:{lineno})")
            prompt_split_seen[prompt] = effective_split
            episodes_seen[dkey] = (row, f"{path}:{lineno}")
            rows.append(row)

    train_raw = [r for r in rows if r.split == "train"]
    val_raw = [r for r in rows if r.split == "val"]

    train_tasks = {r.task_id for r in train_raw}
    val_tasks = {r.task_id for r in val_raw}
    overlap = train_tasks & val_tasks
    if overlap:
        raise ValueError(f"FATAL: train/val task overlap detected: {sorted(overlap)}")
    if not train_raw or not val_raw:
        raise ValueError(
            f"Both train and val splits must be non-empty (got train={len(train_raw)}, val={len(val_raw)})"
        )

    # Exact repeats have already been removed. A bare receipt ID cannot
    # distinguish any remaining rows that share it.
    oracle_by_ep: dict[str, ValidatedRow | None] = {}
    for r in rows:
        oracle_by_ep[r.episode_id] = None if r.episode_id in oracle_by_ep else r
    opd_hard_all, opd_unmatched, missing_export_hash = load_opd_failure_ids(
        opd_paths or [], oracle_by_ep, input_digests
    )
    val_ep_ids = {r.episode_id for r in val_raw}
    opd_skipped_val = sorted(opd_hard_all & val_ep_ids)
    opd_train_ids = opd_hard_all - val_ep_ids - opd_unmatched

    # Train-only stratified upsampling + OPD hard-negative weighting (valid is NEVER upsampled).
    train_expanded: list[ValidatedRow] = []
    opd_mined_train_episodes = 0
    for r in train_raw:
        mult = 1
        if r.has_keep or r.has_diagnostics or r.has_retractions:
            mult = max(mult, keep_weight)
        elif r.has_drop:
            mult = max(mult, drop_weight)
        if r.episode_id in opd_train_ids:
            opd_mined_train_episodes += 1
            mult += opd_weight
        mult = min(mult, max_row_repeat)
        for _ in range(mult):
            train_expanded.append(r)

    rng = random.Random(seed)
    rng.shuffle(train_expanded)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "valid.jsonl"
    cfg_path = out_dir / "lora_config.yaml"
    manifest_path = out_dir / "manifest.json"
    adapter_dir = out_dir / f"adapters-{preset.key}"

    with train_path.open("w", encoding="utf-8") as f:
        for r in train_expanded:
            f.write(json.dumps({"messages": r.messages}, ensure_ascii=False) + "\n")

    with val_path.open("w", encoding="utf-8") as f:
        for r in val_raw:
            f.write(json.dumps({"messages": r.messages}, ensure_ascii=False) + "\n")

    iters = iters_override if iters_override is not None else preset.iters
    lr = lr_override if lr_override is not None else preset.learning_rate
    bs = batch_size_override if batch_size_override is not None else preset.batch_size
    seq_len = max_seq_length_override if max_seq_length_override is not None else preset.max_seq_length

    yaml_text = render_mlx_lora_yaml(
        preset=preset,
        model_id=model_id,
        data_dir=out_dir.resolve(),
        adapter_dir=adapter_dir.resolve(),
        iters=iters,
        learning_rate=lr,
        batch_size=bs,
        max_seq_length=seq_len,
        seed=seed,
        lora_keys=lora_keys,
    )
    cfg_path.write_text(yaml_text, encoding="utf-8")

    raw_train_actions = count_actions(train_raw)
    bal_train_actions = count_actions(train_expanded)
    val_actions = count_actions(val_raw)

    def keep_share(counts: dict[str, int]) -> float:
        tot = sum(counts.values())
        return round((100.0 * counts["keep"]) / tot, 2) if tot > 0 else 0.0

    fused_dir = shlex.quote(str(out_dir.resolve() / f"fused-{preset.key}"))
    thinking_args = " --chat-template-args " + shlex.quote('{"enable_thinking":false}') if preset.disable_thinking else ""
    train_entrypoint = (
        "python3 sagas/local-agent-stack/training/mlx_lora_chunked.py"
        if preset.key.startswith("qwen35-")
        else "python3 -m mlx_lm.lora"
    )
    commands = {
        "train_mlx_lora": f"{train_entrypoint} --config {shlex.quote(str(cfg_path.resolve()))}",
        "fuse_adapter": (
            f"python3 -m mlx_lm.fuse --model {shlex.quote(model_id)} --adapter-path {shlex.quote(str(adapter_dir.resolve()))} "
            f"--save-path {fused_dir}"
        ),
        "serve_runtime2_mlx": f"python3 -m mlx_lm.server --model {fused_dir} --host 127.0.0.1 --port 8082{thinking_args}",
        "eval_offline_selector": (
            f"bun sagas/local-agent-stack/eval/bench-selector.ts --base-url http://127.0.0.1:8082/v1 "
            f"--model {fused_dir} --json-mode --out {shlex.quote(str(out_dir.resolve() / 'bench-receipt.json'))}"
        ),
        "eval_live_wave1_ab": (
            "bun sagas/local-agent-stack/eval/run-wave1.ts "
            "--base-url http://127.0.0.1:8081/v1 --model inkling-2-mini "
            "--nav-aids --context-history "
            f"--selector-endpoint http://127.0.0.1:8082/v1 --selector-model {fused_dir} --selector-json-mode"
        ),
    }

    manifest: dict[str, Any] = {
        "schemaVersion": SELECTOR_SCHEMA_VERSION,
        "preset": preset.key,
        "model": model_id,
        "role": preset.role,
        "disableThinkingRecommended": preset.disable_thinking,
        "inputs": input_digests,
        "outputs": {
            "train": {"path": str(train_path.resolve()), "sha256": sha256_file(train_path), "rows": len(train_expanded)},
            "valid": {"path": str(val_path.resolve()), "sha256": sha256_file(val_path), "rows": len(val_raw)},
            "loraConfig": str(cfg_path.resolve()),
        },
        "splits": {
            "disjointTaskSplit": True,
            "trainRawRows": len(train_raw),
            "trainBalancedRows": len(train_expanded),
            "valRows": len(val_raw),
            "trainTasks": sorted(train_tasks),
            "valTasks": sorted(val_tasks),
            "duplicatesSkipped": duplicates_skipped,
            "leakHitsFiltered": leak_hits,
        },
        "classBalance": {
            "trainRawActions": raw_train_actions,
            "trainRawKeepPct": keep_share(raw_train_actions),
            "trainBalancedActions": bal_train_actions,
            "trainBalancedKeepPct": keep_share(bal_train_actions),
            "valActions": val_actions,
            "valKeepPct": keep_share(val_actions),
            "weights": {
                "keepWeight": keep_weight,
                "dropWeight": drop_weight,
                "opdWeight": opd_weight,
                "maxRowRepeat": max_row_repeat,
                "seed": seed,
            },
        },
        "opd": {
            "hardNegativeTrainEpisodes": opd_mined_train_episodes,
            "valEpisodesStrictlySkipped": len(opd_skipped_val),
            "unmatchedHardNegativeIds": len(opd_hard_all & opd_unmatched),
            "unmatchedReceiptIds": len(opd_unmatched),
            "failureLogsMissingExportHash": missing_export_hash,
        },
        "commands": commands,
    }
    if preset.key == "olmicro-810m":
        manifest["trainingPrerequisite"] = (
            "The Olmicro base requires an MLX model implementation and a tokenizer with a chat template. "
            "Supply a compatible checkpoint via --model before running the MLX commands."
        )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _make_synthetic_row(
    ep_id: str,
    task_id: str,
    split: str,
    candidates: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
) -> dict[str, Any]:
    view = {
        "schemaVersion": SELECTOR_SCHEMA_VERSION,
        "taskSummary": f"Synthetic check task {task_id}",
        "recentContextSummary": "assistant->read_file(a.ts)",
        "visibleChars": 12000,
        "highWatermarkChars": 10000,
        "lowWatermarkChars": 5000,
        "charsToReclaim": 7000,
        "candidates": candidates,
    }
    return {
        "id": ep_id,
        "schemaVersion": SELECTOR_SCHEMA_VERSION,
        "split": split,
        "source": "self_check",
        "taskId": task_id,
        "checkpointTurn": 6,
        "messages": [
            {"role": "system", "content": "Return strict JSON decisions."},
            {"role": "user", "content": json.dumps(view)},
            {"role": "assistant", "content": json.dumps({"decisions": decisions}, separators=(",", ":"))},
        ],
        "meta": {
            "candidateCount": len(candidates),
            "hasDiagnostics": any(c.get("hasDiagnosticSignal") for c in candidates),
            "hasRetractions": any(c.get("hasRetractionOrDecision") for c in candidates),
        },
    }


def run_self_check() -> None:
    with tempfile.TemporaryDirectory(prefix="runtime2-train-selfcheck-") as tmp:
        root = Path(tmp)
        sft_in = root / "exported.jsonl"

        c_diag = {
            "handle": "h4",
            "index": 3,
            "toolName": "grep_search",
            "chars": 1500,
            "header": "WARNING: overflow",
            "filePath": "a.ts",
            "lineRange": None,
            "hasDiagnosticSignal": True,
            "diagnosticExcerpts": ["WARNING: overflow"],
            "hasRetractionOrDecision": False,
            "isDuplicateOfHandle": None,
            "isSupersededByEditHandle": None,
            "preview": "WARNING: overflow",
        }
        c_routine = {
            "handle": "h6",
            "index": 5,
            "toolName": "read_file",
            "chars": 2400,
            "header": "File: b.ts",
            "filePath": "b.ts",
            "lineRange": [1, 80],
            "hasDiagnosticSignal": False,
            "diagnosticExcerpts": [],
            "hasRetractionOrDecision": False,
            "isDuplicateOfHandle": None,
            "isSupersededByEditHandle": None,
            "preview": "export const x = 1;",
        }
        c_dup = {
            "handle": "h8",
            "index": 7,
            "toolName": "read_file",
            "chars": 2400,
            "header": "File: b.ts",
            "filePath": "b.ts",
            "lineRange": [1, 80],
            "hasDiagnosticSignal": False,
            "diagnosticExcerpts": [],
            "hasRetractionOrDecision": False,
            "isDuplicateOfHandle": "h6",
            "isSupersededByEditHandle": None,
            "preview": "export const x = 1;",
        }

        good_rows = [
            _make_synthetic_row(
                "ep-train-keep",
                "task-1",
                "train",
                [c_diag, c_routine],
                [
                    {"handle": "h4", "action": "keep", "reasonTag": "active_diagnostic"},
                    {"handle": "h6", "action": "fold", "reasonTag": "routine_read"},
                ],
            ),
            _make_synthetic_row(
                "ep-train-fold-1",
                "task-2",
                "train",
                [c_routine],
                [{"handle": "h6", "action": "fold", "reasonTag": "routine_read"}],
            ),
            _make_synthetic_row(
                "ep-train-fold-2",
                "task-3",
                "train",
                [c_routine],
                [{"handle": "h6", "action": "fold", "reasonTag": "routine_read"}],
            ),
            _make_synthetic_row(
                "ep-train-drop",
                "task-4",
                "train",
                [c_routine, c_dup],
                [
                    {"handle": "h6", "action": "fold", "reasonTag": "routine_read"},
                    {"handle": "h8", "action": "drop", "reasonTag": "duplicate_read"},
                ],
            ),
            _make_synthetic_row(
                "ep-val-1",
                "task-val-1",
                "val",
                [c_diag, c_routine],
                [
                    {"handle": "h4", "action": "keep", "reasonTag": "active_diagnostic"},
                    {"handle": "h6", "action": "fold", "reasonTag": "routine_read"},
                ],
            ),
        ]
        # Add one leaked row that must be filtered out cleanly
        leaked_row = _make_synthetic_row(
            "ep-leaked",
            "task-leak",
            "train",
            [c_routine],
            [{"handle": "h6", "action": "fold", "reasonTag": "routine_read"}],
        )
        leaked_row["messages"][1]["content"] = leaked_row["messages"][1]["content"].replace(
            "Synthetic check", 'leaked "must_preserve": true rubric'
        )

        sft_in.write_text(
            "\n".join(json.dumps(r) for r in [*good_rows, leaked_row]) + "\n",
            encoding="utf-8",
        )

        # OPD rollout log containing 1 train failure + 1 val failure (val failure MUST be skipped!)
        opd_in = root / "student-rollout.jsonl"
        opd_in.write_text(
            "\n".join(
                [
                    json.dumps({"episodeId": "ep-train-keep", "missedCriticalKeeps": 1, "strictJsonValid": True}),
                    json.dumps({"episodeId": "ep-val-1", "missedCriticalKeeps": 1, "strictJsonValid": False}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        # 1. Verify all 3 D5 presets emit valid datasets, balanced train, unmodified valid, and YAML configs
        preset_manifests: dict[str, Any] = {}
        for key in MODEL_PRESETS:
            out_dir = root / f"out-{key}"
            m = prepare_dataset(
                [sft_in],
                out_dir,
                key,
                opd_paths=[opd_in],
                keep_weight=3,
                drop_weight=2,
                opd_weight=2,
                max_row_repeat=6,
                seed=42,
            )
            preset_manifests[key] = m
            assert m["splits"]["disjointTaskSplit"] is True
            assert m["splits"]["leakHitsFiltered"] == 1
            assert m["splits"]["valRows"] == 1, "valid split must never be upsampled"
            # ep-train-keep gets keep_weight(3) + opd_weight(2) = 5; ep-train-drop gets 2; two fold rows get 1 each -> 9
            assert m["splits"]["trainBalancedRows"] == 9, f"Unexpected balanced rows: {m['splits']}"
            assert m["classBalance"]["trainBalancedKeepPct"] > m["classBalance"]["trainRawKeepPct"]
            assert m["opd"]["hardNegativeTrainEpisodes"] == 1
            assert m["opd"]["valEpisodesStrictlySkipped"] == 1
            assert m["opd"]["unmatchedHardNegativeIds"] == m["opd"]["unmatchedReceiptIds"] == 0
            yaml_cfg = (out_dir / "lora_config.yaml").read_text(encoding="utf-8")
            assert "mask_prompt: true" in yaml_cfg
            assert MODEL_PRESETS[key].model_id in yaml_cfg
            if key.startswith("qwen35-"):
                assert "batch_size: 1" in yaml_cfg
                assert "grad_accumulation_steps: 4" in yaml_cfg
                assert "clear_cache_threshold: 2048" in yaml_cfg
                assert m["commands"]["train_mlx_lora"].startswith(
                    "python3 sagas/local-agent-stack/training/mlx_lora_chunked.py --config "
                )
            else:
                assert m["commands"]["train_mlx_lora"].startswith("python3 -m mlx_lm.lora --config ")

        weights = dict(keep_weight=3, drop_weight=2, opd_weight=2, max_row_repeat=6, seed=42)
        baseline_train = (root / "out-qwen35-2b" / "train.jsonl").read_bytes()
        baseline_valid = (root / "out-qwen35-2b" / "valid.jsonl").read_bytes()
        none_m = prepare_dataset([sft_in], root / "out-no-opd", "qwen35-2b", **weights)
        assert (
            none_m["opd"]["hardNegativeTrainEpisodes"],
            none_m["opd"]["valEpisodesStrictlySkipped"],
            none_m["opd"]["unmatchedHardNegativeIds"],
        ) == (0, 0, 0)
        assert none_m["opd"]["unmatchedReceiptIds"] == 0
        none_train = (root / "out-no-opd" / "train.jsonl").read_bytes()
        none_valid = (root / "out-no-opd" / "valid.jsonl").read_bytes()

        # One repeated stale id must count once and must not change either split.
        stale_ids = ["missing-a", "missing-b", "missing-c", "missing-d", "missing-a"]
        stale_in = root / "stale-rollout.jsonl"
        decision_only = json.dumps({"episodeId": "missing-decisions", "studentDecisions": []})
        stale_in.write_text(
            "".join(json.dumps({"episodeId": ep, "usedFallback": True}) + "\n" for ep in stale_ids)
            + decision_only + "\n",
            encoding="utf-8",
        )
        stale_m = prepare_dataset(
            [sft_in], root / "out-stale", "qwen35-2b", opd_paths=[stale_in], **weights
        )
        assert (
            stale_m["opd"]["hardNegativeTrainEpisodes"],
            stale_m["opd"]["valEpisodesStrictlySkipped"],
            stale_m["opd"]["unmatchedHardNegativeIds"],
        ) == (0, 0, 4)
        assert stale_m["opd"]["unmatchedReceiptIds"] == 5
        assert (root / "out-stale" / "train.jsonl").read_bytes() == none_train
        assert (root / "out-stale" / "valid.jsonl").read_bytes() == none_valid

        mixed_in = root / "mixed-rollout.jsonl"
        mixed_in.write_text(
            "\n".join(
                [
                    json.dumps({"episodeId": "ep-train-keep", "missedCriticalKeeps": 1, "strictJsonValid": True}),
                    json.dumps({"episodeId": "ep-val-1", "missedCriticalKeeps": 1, "strictJsonValid": False}),
                    *[json.dumps({"episodeId": ep, "usedFallback": True}) for ep in stale_ids],
                    decision_only,
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        mixed_m = prepare_dataset(
            [sft_in], root / "out-mixed", "qwen35-2b", opd_paths=[mixed_in], **weights
        )
        assert (
            mixed_m["opd"]["hardNegativeTrainEpisodes"],
            mixed_m["opd"]["valEpisodesStrictlySkipped"],
            mixed_m["opd"]["unmatchedHardNegativeIds"],
        ) == (1, 1, 4)
        assert mixed_m["opd"]["unmatchedReceiptIds"] == 5
        assert (root / "out-mixed" / "train.jsonl").read_bytes() == baseline_train
        assert (root / "out-mixed" / "valid.jsonl").read_bytes() == baseline_valid

        # 2. Verify fail-closed rejection on unsafe drop, missing handle, and conflicting taskId splits
        bad_unsafe_drop = _make_synthetic_row(
            "ep-bad-drop",
            "task-bad",
            "train",
            [c_diag],
            [{"handle": "h4", "action": "drop", "reasonTag": "broad_dump"}],
        )
        try:
            validate_selector_target_row(bad_unsafe_drop, "bad_drop")
            raise AssertionError("Expected unsafe drop rejection")
        except ValueError as exc:
            assert "unsafe 'drop'" in str(exc)

        bad_missing_handle = _make_synthetic_row(
            "ep-bad-miss",
            "task-bad",
            "train",
            [c_diag, c_routine],
            [{"handle": "h4", "action": "keep", "reasonTag": "active_diagnostic"}],
        )
        try:
            validate_selector_target_row(bad_missing_handle, "bad_miss")
            raise AssertionError("Expected missing handle rejection")
        except ValueError as exc:
            assert "missing candidate handles" in str(exc)

        bad_answer_visible = _make_synthetic_row(
            "ep-bad-av",
            "task-bad-av",
            "train",
            [c_routine],
            [{"handle": "h6", "action": "fold", "reasonTag": "routine_read"}],
        )
        bad_answer_visible["answerVisibleCurrentTree"] = True
        try:
            validate_selector_target_row(bad_answer_visible, "bad_av")
            raise AssertionError("Expected answerVisibleCurrentTree rejection")
        except ValueError as exc:
            assert "answerVisibleCurrentTree" in str(exc)

        conflict_in = root / "conflict.jsonl"
        conflict_in.write_text(
            "\n".join(
                [
                    json.dumps(good_rows[0]),
                    json.dumps(
                        _make_synthetic_row(
                            "ep-conflict-val",
                            "task-1",
                            "val",
                            [c_routine],
                            [{"handle": "h6", "action": "fold", "reasonTag": "routine_read"}],
                        )
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        try:
            prepare_dataset([conflict_in], root / "out-conflict", "qwen35-2b")
            raise AssertionError("Expected task-disjoint split conflict error")
        except ValueError as exc:
            assert "Task-disjoint split violation" in str(exc)

        sha_dir = root / "sha-guard"
        sha_dir.mkdir()
        sha_export = sha_dir / "export.jsonl"
        sha_export.write_bytes(sft_in.read_bytes())
        sha_log = sha_dir / "student-failures.jsonl"
        sha_log.write_bytes(opd_in.read_bytes())
        sidecar = sha_dir / "student-input.sha256"
        sidecar.write_text(("0" * 64) + "  export.jsonl\n", encoding="utf-8")
        try:
            prepare_dataset(
                [sha_export], root / "out-bad-sha", "qwen35-2b", opd_paths=[sha_log], **weights
            )
            raise AssertionError("Expected stale export hash rejection")
        except ValueError as exc:
            assert "does not match" in str(exc)
        assert not (root / "out-bad-sha" / "train.jsonl").exists()
        sidecar.write_text("not-a-digest\n", encoding="utf-8")
        try:
            prepare_dataset(
                [sha_export], root / "out-bad-sha-text", "qwen35-2b", opd_paths=[sha_log], **weights
            )
            raise AssertionError("Expected unreadable export hash rejection")
        except ValueError as exc:
            assert "sha256sum" in str(exc)
        assert not (root / "out-bad-sha-text" / "train.jsonl").exists()
        sidecar.write_text(sha256_file(sha_export).upper() + "  export.jsonl\n", encoding="utf-8")
        matched_sha = prepare_dataset(
            [sha_export], root / "out-good-sha", "qwen35-2b", opd_paths=[sha_log], **weights
        )
        plain_dir = root / "sha-plain"
        plain_dir.mkdir()
        plain_export = plain_dir / "export.jsonl"
        plain_export.write_bytes(sft_in.read_bytes())
        plain_log = plain_dir / "student-failures.jsonl"
        plain_log.write_bytes(opd_in.read_bytes())
        plain_sha = prepare_dataset(
            [plain_export], root / "out-plain-sha", "qwen35-2b", opd_paths=[plain_log], **weights
        )
        assert (root / "out-good-sha" / "train.jsonl").read_bytes() == (
            root / "out-plain-sha" / "train.jsonl"
        ).read_bytes()
        assert (root / "out-good-sha" / "valid.jsonl").read_bytes() == (
            root / "out-plain-sha" / "valid.jsonl"
        ).read_bytes()
        assert matched_sha["opd"]["failureLogsMissingExportHash"] == 0
        assert plain_sha["opd"]["failureLogsMissingExportHash"] == 1
        matched_opd = dict(matched_sha["opd"])
        plain_opd = dict(plain_sha["opd"])
        matched_opd.pop("failureLogsMissingExportHash")
        plain_opd.pop("failureLogsMissingExportHash")
        assert matched_opd == plain_opd

        q2b = preset_manifests["qwen35-2b"]
        print(
            json.dumps(
                {
                    "self_check": "PASS",
                    "presets_verified": sorted(MODEL_PRESETS.keys()),
                    "leak_filtered": q2b["splits"]["leakHitsFiltered"],
                    "train_raw_vs_balanced_rows": [
                        q2b["splits"]["trainRawRows"],
                        q2b["splits"]["trainBalancedRows"],
                    ],
                    "val_rows_untouched": q2b["splits"]["valRows"],
                    "keep_share_pct_raw_vs_balanced": [
                        q2b["classBalance"]["trainRawKeepPct"],
                        q2b["classBalance"]["trainBalancedKeepPct"],
                    ],
                    "opd_train_mined": q2b["opd"]["hardNegativeTrainEpisodes"],
                    "opd_val_skipped": q2b["opd"]["valEpisodesStrictlySkipped"],
                    "opd_unmatched_ids": {
                        "none": none_m["opd"]["unmatchedHardNegativeIds"],
                        "stale": stale_m["opd"]["unmatchedHardNegativeIds"],
                        "matched": q2b["opd"]["unmatchedHardNegativeIds"],
                        "mixed": mixed_m["opd"]["unmatchedHardNegativeIds"],
                    },
                    "fail_closed_guards": [
                        "unsafe_drop_rejected",
                        "missing_handle_rejected",
                        "answer_visible_rejected",
                        "split_overlap_rejected",
                    ],
                },
                indent=2,
            )
        )


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Prepare leak-free, class-balanced mlx_lm.lora SFT & OPD datasets for Runtime #2."
    )
    p.add_argument("--self-check", action="store_true", help="Run zero-GPU end-to-end verification checks.")
    p.add_argument(
        "--input",
        action="append",
        default=[],
        help="Input SFT JSONL file from bench-selector.ts --export-sft (repeatable).",
    )
    p.add_argument("--out-dir", type=str, help="Output directory for train.jsonl, valid.jsonl, lora_config.yaml, manifest.json.")
    p.add_argument(
        "--preset",
        choices=sorted(MODEL_PRESETS.keys()),
        default="qwen35-2b",
        help="D5-locked model preset (default: qwen35-2b).",
    )
    p.add_argument("--model", type=str, default=None, help="Optional HF repo or local checkpoint override.")
    p.add_argument(
        "--holdout-tasks",
        type=str,
        default="",
        help="Comma-separated taskIds forced into valid.jsonl (strictly excluded from train).",
    )
    p.add_argument(
        "--opd-failures",
        action="append",
        default=[],
        help="Optional student rollout failure JSON/JSONL file(s) for train-only OPD hard-negative upweighting.",
    )
    p.add_argument("--keep-weight", type=int, default=3, help="Train-only repeat factor for keep/diagnostic/retraction rows.")
    p.add_argument("--drop-weight", type=int, default=2, help="Train-only repeat factor for drop-containing rows.")
    p.add_argument("--opd-weight", type=int, default=2, help="Additive train-only repeat bonus for OPD student failures.")
    p.add_argument("--max-row-repeat", type=int, default=6, help="Hard cap on per-episode train repeats.")
    p.add_argument("--seed", type=int, default=42, help="Deterministic shuffle seed.")
    p.add_argument("--iters", type=int, default=None, help="Override mlx_lm.lora iters.")
    p.add_argument("--learning-rate", type=float, default=None, help="Override mlx_lm.lora learning rate.")
    p.add_argument("--batch-size", type=int, default=None, help="Override mlx_lm.lora batch size.")
    p.add_argument("--max-seq-length", type=int, default=None, help="Override mlx_lm.lora max_seq_length.")
    p.add_argument(
        "--lora-keys",
        type=str,
        default="",
        help="Optional comma-separated mlx_lm lora_parameters.keys override (default: let mlx_lm auto-target).",
    )
    p.add_argument("--strict-leak-fail", action="store_true", help="Abort instead of filtering if any leak token appears.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.self_check:
        run_self_check()
        return 0
    if not args.input or not args.out_dir:
        print("Error: --input <sft.jsonl> and --out-dir <dir> are required (or pass --self-check).", file=sys.stderr)
        return 2

    holdout = {t.strip() for t in args.holdout_tasks.split(",") if t.strip()}
    lora_keys = [k.strip() for k in args.lora_keys.split(",") if k.strip()] or None
    try:
        manifest = prepare_dataset(
            [Path(p) for p in args.input],
            Path(args.out_dir),
            args.preset,
            model_override=args.model,
            holdout_tasks=holdout,
            opd_paths=[Path(p) for p in args.opd_failures],
            keep_weight=args.keep_weight,
            drop_weight=args.drop_weight,
            opd_weight=args.opd_weight,
            max_row_repeat=args.max_row_repeat,
            seed=args.seed,
            iters_override=args.iters,
            lr_override=args.learning_rate,
            batch_size_override=args.batch_size,
            max_seq_length_override=args.max_seq_length,
            lora_keys=lora_keys,
            strict_leak_fail=args.strict_leak_fail,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
