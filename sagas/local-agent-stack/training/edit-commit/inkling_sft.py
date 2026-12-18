# SPDX-License-Identifier: MIT
"""Render one emit-rows.ts record for Inkling 2 Mini causal language modeling."""

import json
from copy import deepcopy


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def encode_row(row, tokenizer, max_length=32768, mask_think=False):
    """Return unshifted input_ids and labels, or None for a row to skip.

    Skipped rows are over budget, or their text contains a literal Inkling
    control token, which HF would encode as the real token.
    mask_think keeps the inserted empty think block in input_ids but drops it
    from the loss, so rows do not teach closing the think block at once.
    """
    messages = deepcopy(row["messages"])
    turns = 0
    for message in messages:
        if message["role"] != "assistant":
            continue
        if message.get("content") or message.get("reasoning_content") or not message.get("tool_calls"):
            raise ValueError("expected an action-only assistant turn")
        turns += 1
        for call in message["tool_calls"]:
            fn = call["function"]
            if isinstance(fn["arguments"], str):
                fn["arguments"] = json.loads(fn["arguments"])
            if not isinstance(fn["arguments"], dict):
                raise ValueError("expected a tool argument object")
    if not turns or turns != row["commit_round"]:
        raise ValueError("assistant count differs from commit_round")
    markers = [token.content for token in tokenizer.added_tokens_decoder.values()]
    if any(marker in text for text in _strings([messages, row["tools"]]) for marker in markers):
        return None

    encoded = tokenizer.apply_chat_template(
        messages, tools=row["tools"], tokenize=True, add_generation_prompt=False,
        return_dict=True, return_assistant_tokens_mask=True,
    )
    # The stock template omits empty reasoning. Insert it once per generation
    # span, even when the assistant emits several calls in a single turn.
    empty = tokenizer.encode(
        "<|message_model|><|content_thinking|><|end_message|>", add_special_tokens=False
    )
    if len(empty) != 3:
        raise ValueError("expected the Inkling thinking delimiters")
    stop = tokenizer.convert_tokens_to_ids("<|content_model_end_sampling|>")
    ids, labels = [], []
    active = False
    spans = 0
    for token, supervised in zip(encoded["input_ids"], encoded["assistant_masks"], strict=True):
        if supervised and not active:
            if token != empty[0]:
                raise ValueError("missing assistant start")
            ids.extend(empty)
            labels.extend([-100] * len(empty) if mask_think else empty)
            spans += 1
        if active and not supervised and ids[-1] != stop:
            raise ValueError("incomplete assistant span")
        ids.append(token)
        labels.append(token if supervised else -100)
        active = supervised
    if spans != turns or (active and ids[-1] != stop):
        raise ValueError("incomplete assistant mask")
    if len(ids) > max_length:
        return None
    return {"input_ids": ids, "labels": labels}
