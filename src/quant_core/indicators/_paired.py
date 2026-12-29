"""Bounded two-pass reference for paired rolling moments. No public dispatch."""

from __future__ import annotations

import numpy as np

from quant_core._validate import require_non_negative_integer, require_positive_integer
from quant_core.exceptions import NumericalError


def paired_moments(
    x: np.ndarray, y: np.ndarray, *, window: int, min_periods: int, ddof: int, workspace_bytes: int
) -> tuple[np.ndarray, np.ndarray]:
    """Stable centered rolling covariance and Pearson correlation, date x asset.

    Require equally shaped float64 inputs. Missing values are pairwise.
    The budget is for algorithm scratch arrays only. Slice from global row
    offsets to retain full history at each boundary. Chunk both axes.
    """
    for n in (window, min_periods, workspace_bytes):
        require_positive_integer(n, "window, observations and budget")
    require_non_negative_integer(ddof, "ddof")
    if x.shape != y.shape or x.ndim != 2 or x.dtype != np.float64 or y.dtype != np.float64:
        raise ValueError("aligned float64 panels required")
    window = int(window)
    cov = np.full(x.shape, np.nan)
    corr = np.full(x.shape, np.nan)
    if not x.size:
        return cov, corr
    rows, cols = x.shape
    # Allow 2 centered arrays, pair mask, temporaries and scalar reductions.
    width = min(cols, int(workspace_bytes) // (48 * min(window, rows) + 192))
    if width < 1:
        raise MemoryError("insufficient workspace for one rolling column")
    for j in range(0, cols, width):
        block = slice(j, j + width)
        for i in range(rows):
            history = slice(max(0, i + 1 - window), i + 1)
            a = x[history, block].copy()
            b = y[history, block].copy()
            if np.isinf(a).any() or np.isinf(b).any():
                raise ValueError("infinite observation")
            valid = np.isfinite(a) & np.isfinite(b)
            count = valid.sum(axis=0)
            ok = (count >= min_periods) & (count > ddof)
            if not ok.any():
                continue
            power = np.zeros(len(count), dtype=np.int64)
            for z in (a, b):
                # Binary rescaling preserves representable offsets without
                # overflowing the product of the two centered norms.
                z[~valid] = 0.0
                shift = np.frexp(np.abs(z).max(axis=0))[1]
                np.ldexp(z, -shift, out=z)
                power += shift
                # Subtract an observed origin before averaging high-offset data.
                origin = z[valid.argmax(axis=0), np.arange(z.shape[1])]
                z -= origin
                z[~valid] = 0
                z -= z.sum(axis=0) / np.maximum(count, 1)
                z[~valid] = 0
            xy = np.einsum("ij,ij->j", a, b)
            norm = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
            target = cov[i, block]
            np.divide(xy, count - int(ddof), where=ok, out=target)
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                try:
                    np.ldexp(target, power, out=target, where=ok)
                except FloatingPointError as exc:
                    raise NumericalError("covariance outside float64 range") from exc
            np.divide(xy, norm, where=ok & (norm > 0), out=corr[i, block])
    np.clip(corr, -1, 1, out=corr)
    return cov, corr
