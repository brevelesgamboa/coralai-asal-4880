"""Small NumPy-only statistics shared by saved-result analyses."""

import numpy as np


def average_ranks(values):
    """One-based ranks, assigning the mean rank to each group of ties."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Ranks require a finite one-dimensional array")
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    return ranks


def pearson_r(xs, ys):
    """Return None for unusable or constant inputs, rather than a NaN."""
    x, y = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
    if x.ndim != 1 or y.shape != x.shape or len(x) < 2:
        return None
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        return None
    x, y = x - x.mean(), y - y.mean()
    denominator = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / denominator) if denominator > 0 else None


def spearman_rho(xs, ys):
    """Pearson correlation of average ranks; constant correlations are undefined."""
    x, y = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
    if x.ndim != 1 or y.shape != x.shape or len(x) < 2:
        return None
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        return None
    return pearson_r(average_ranks(x), average_ranks(y))
