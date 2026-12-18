# SPDX-License-Identifier: MIT
# Copyright (C) 2026 Uncommons contributors
"""Fit one continuous caller input for the frozen Inkling 2 Mini embedding space."""

import numpy as np


def fit_caller_projection(moments: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Return packed float64 parameters for codec/direct-caller.ts.

    Use paired training rows only. For each command take the observed
    [mean, population deviation] at the chosen position in caller_moments.
    Pair it with the model's input embedding of the spoken word, not the
    desired answer. Hold out speakers before computing either mean.

    Layout in float64 elements, in order -- scale, feature mean (1024),
    target mean (2304), then weights (1024 by 2304) in row-major order.
    Write with .tobytes() and load the raw buffer as a Float64Array on a
    little-endian target. No audio or vocabulary lookup is required to
    apply the fitted projection to a new summary.
    """
    for matrix in (moments, targets):
        if not isinstance(matrix, np.ndarray) or matrix.dtype.kind != "f":
            raise TypeError("Expected floating-point arrays")
    if moments.ndim != 2 or moments.shape[1] != 1024 or targets.shape != (len(moments), 2304):
        raise ValueError("Expected paired rows of width 1024 and 2304")
    if len(moments) < 2 or not np.isfinite(moments).all() or not np.isfinite(targets).all():
        raise ValueError("Expected at least two finite training pairs")

    x = moments.astype(np.float64)
    y = targets.astype(np.float64)
    center = x.mean(axis=0)
    bias = y.mean(axis=0)
    x -= center

    # Normalize the mean squared row norm to one before unit ridge.
    # The two solves are equivalent. Keep the system on the smaller axis.
    scale = np.sqrt((x * x).sum() / len(x))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Caller inputs must have positive finite variance")
    x /= scale
    y -= bias
    if len(x) <= x.shape[1]:
        weights = x.T @ np.linalg.solve(x @ x.T + np.eye(len(x)), y)
    else:
        weights = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y)
    packed = np.concatenate(([scale], center, bias, weights.ravel())).astype("<f8", copy=False)
    if not np.isfinite(packed).all():
        raise ValueError("Caller projection overflow")
    return packed
