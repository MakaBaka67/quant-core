"""Spectral risk concentration."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._validate import (
    axes_equal,
    require_finite,
    require_real_numeric,
    require_unique_axis,
)
from quant_core.exceptions import AlignmentError


def leading_eigenvalue_share(covariance: np.ndarray) -> float:
    """Fraction of total variance in the largest principal component.

    Input is a finite symmetric asset covariance or correlation matrix.
    Require positive trace. On scaling by the largest absolute entry,
    eigenvalues in [-1e-10,0) are treated as roundoff and clipped to zero.
    """
    if isinstance(covariance, pd.DataFrame):
        require_unique_axis(covariance.index)
        if not axes_equal(covariance.index, covariance.columns):
            raise AlignmentError("covariance asset axes differ")
    require_real_numeric(covariance, "covariance")
    x = np.asarray(covariance, dtype=float)
    if x.ndim != 2 or not x.size or x.shape[0] != x.shape[1]:
        raise ValueError("require a nonempty square matrix")
    require_finite(x, "covariance")
    scale = float(np.abs(x).max())
    if scale == 0:
        raise ValueError("require positive total variance")
    x = x / scale
    if not np.allclose(x, x.T, rtol=1e-10, atol=1e-12):
        raise ValueError("covariance must be symmetric")
    eigenvalues = np.linalg.eigvalsh((x + x.T) / 2)
    if eigenvalues[0] < -1e-10 or x.trace() <= 0:
        raise ValueError("require positive semidefinite covariance with positive trace")
    return float(eigenvalues[-1] / np.maximum(eigenvalues, 0).sum())
