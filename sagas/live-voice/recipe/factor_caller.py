# SPDX-License-Identifier: MIT
"""Compress a fitted caller projection whose linear map has at most three directions."""
import numpy as np


def factor_caller_projection(packed: np.ndarray) -> np.ndarray:
    """Keep scale, mean and bias. Store three 1024-vectors and three 2304-vectors.

    For four distinct target embeddings, centering leaves at most three
    directions. Use full pivoting on the weights alone. The final residual
    check excludes higher-rank fits. Rounding can still change float32 output.
    """
    f, h, rank = 1024, 2304, 3
    start = 1 + f + h
    if not isinstance(packed, np.ndarray) or packed.dtype != np.dtype("<f8"):
        raise TypeError("Expected little-endian float64 parameters")
    if packed.shape != (start + f*h,) or not np.isfinite(packed).all() or not packed[0] > 0:
        raise ValueError("Invalid dense caller parameters")
    weight = packed[start:].reshape(f, h).copy()
    left = np.zeros((rank, f))
    right = np.zeros((rank, h))
    magnitude = np.max(np.abs(weight))
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        tolerance = magnitude * (max(f, h) * np.finfo(weight.dtype).eps)
        for k in range(rank):
            i, j = np.unravel_index(np.argmax(np.abs(weight)), weight.shape)
            if abs(weight[i, j]) <= tolerance:
                break
            left[k] = weight[:, j] / weight[i, j]
            right[k] = weight[i]
            weight -= left[k, :, None] * right[k]
        if np.max(np.abs(weight)) > tolerance:
            raise ValueError("Caller projection needs more than three directions")
    return np.concatenate((packed[:start], left.ravel(), right.ravel())).astype("<f8")
