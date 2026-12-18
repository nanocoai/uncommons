# SPDX-License-Identifier: MIT
# Copyright (C) 2026 Uncommons contributors
"""Prepare the two caller features used by codec/caller-moments.ts."""
import torch


@torch.no_grad()
def caller_moments(frames: torch.Tensor) -> torch.Tensor:
    """Compute training inputs from frozen Mimi frames, one complete call per batch element.

    Supply [batch, steps, 1024] pre-projection frames. Concatenate the result
    after the 2304 Inkling features for the depth head only. Compute this before
    splitting a continuous call into training chunks so earlier frames carry over.
    """
    if frames.ndim != 3 or frames.size(-1) != 1024 or not frames.size(1):
        raise ValueError("Expected [batch, steps, 1024] caller frames")
    current = frames[..., :512].double()
    window = torch.nn.functional.pad(current, (0, 0, 12, 0)).unfold(1, 13, 1)
    mean = window.mean(-1, keepdim=True)
    deviation = (window - mean).square().mean(-1).sqrt()
    return torch.cat((mean.squeeze(-1), deviation), dim=-1).float()
