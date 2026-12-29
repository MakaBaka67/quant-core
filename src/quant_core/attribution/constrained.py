"""Equality-constrained cross-sectional regression, without hidden preprocessing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant_core._validate import (
    require_dataframe,
    require_finite,
    require_non_negative,
    require_positive,
    require_same_index,
    require_series,
    require_unique_axis,
)
from quant_core.exceptions import AlignmentError, InfeasibleError, NumericalError


@dataclass(frozen=True)
class FactorFit:
    """Single-period fit. A data_rank below free_dim means penalty-dependent identification."""

    coefficients: pd.Series
    fitted: pd.Series
    residuals: pd.Series
    free_dim: int
    data_rank: int
    solve_rank: int
    constraint_error: pd.Series


def _svd(a: np.ndarray, rtol: float, projection_noise: float = 0.0):
    # Need all right singular vectors of a wide constraint matrix, never an n x n
    # left factor for a tall asset design.
    u, s, vh = np.linalg.svd(a, full_matrices=a.shape[0] < a.shape[1])
    rank = int(np.count_nonzero(s > max(s[0] * rtol, projection_noise))) if s.size else 0
    return u[:, :rank], s[:rank], vh[:rank].T, vh[rank:].T


def constrained_factor_returns(
    y: pd.Series,
    X: pd.DataFrame,
    weights: pd.Series,
    *,
    equality_matrix: pd.DataFrame | None = None,
    equality_target: pd.Series | None = None,
    ridge: float = 0.0,
    penalty_mask: pd.Series | None = None,
    rank_rtol: float = 1e-12,
    feasibility_atol: float = 1e-10,
) -> FactorFit:
    """Fit positive-weight asset returns y to finite asset x factor X under C beta = d.

    Minimize sum(w * residual**2) + ridge * sum(mask * beta**2).
    No intercept, scaling, weight normalization or row filtering is implicit.
    Default mask penalizes every column. Constraint rows may be redundant.
    Reject inconsistent equations and non-unique coefficients separately.
    """
    require_dataframe(X)
    require_unique_axis(X.index)
    require_unique_axis(X.columns)
    if X.empty:
        raise ValueError("empty design")
    for v in (y, weights):
        require_series(v)
        require_same_index(X, v)
    require_finite(y)
    require_positive(weights)
    require_finite(X)
    require_non_negative([ridge, rank_rtol, feasibility_atol])
    if rank_rtol >= 1:
        raise ValueError("rank_rtol must be below 1")
    p = X.shape[1]
    if (equality_matrix is None) != (equality_target is None):
        raise ValueError("both constraint arguments are required")
    if equality_matrix is None:
        equality_matrix = pd.DataFrame(columns=X.columns, dtype=float)
        equality_target = pd.Series(dtype=float)
    assert equality_target is not None
    require_dataframe(equality_matrix)
    require_series(equality_target)
    require_unique_axis(equality_matrix.index)
    require_same_index(equality_matrix, equality_target)
    if not X.columns.equals(equality_matrix.columns):
        raise AlignmentError("constraint factors differ")
    mask = np.ones(p)
    if penalty_mask is not None:
        require_series(penalty_mask)
        if not X.columns.equals(penalty_mask.index):
            raise AlignmentError("penalty factors differ")
        mask = penalty_mask.to_numpy(dtype=float)
        if not np.isin(mask, [0, 1]).all():
            raise ValueError("penalty mask must be binary")
    C = equality_matrix.to_numpy(dtype=float)
    d = equality_target.to_numpy(dtype=float)
    require_finite(C)
    require_finite(d)
    x = X.to_numpy(dtype=float)
    target = y.to_numpy(dtype=float)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            u, s, v, z = _svd(C, rank_rtol)
            base = v @ ((u.T @ d) / s)
            if np.any(np.abs(C @ base - d) > feasibility_atol):
                # A discarded small singular direction may still admit an exact solution.
                check = np.linalg.lstsq(C, d, rcond=None)[0]
                if np.all(np.abs(C @ check - d) <= feasibility_atol):
                    raise NumericalError("constraint rank tolerance excludes a feasible solution")
                raise InfeasibleError("inconsistent equality constraints")
            free = z.shape[1]
            beta = base
            data_rank = solve_rank = 0
            if free:
                root = np.sqrt(weights.to_numpy(dtype=float))
                a = root[:, None] * (x @ z)
                # When constraints span every exposure, X @ Z can be pure
                # roundoff. A relative threshold on that product alone would
                # identify a nonexistent factor and return huge coefficients.
                noise = 0.0
                if len(C):
                    noise = np.finfo(float).eps * p * np.linalg.norm(root[:, None] * x)

                b = root * (target - x @ base)
                if ridge:
                    data_rank = len(_svd(a, rank_rtol, noise)[1])
                    scale = np.sqrt(ridge) * mask
                    a = np.vstack((a, scale[:, None] * z))
                    b = np.concatenate((b, -scale * base))
                u, s, v, _ = _svd(a, rank_rtol, noise)
                solve_rank = len(s)
                if not ridge:
                    data_rank = solve_rank
                if solve_rank < free:
                    raise NumericalError("non-unique coefficients")
                beta = base + z @ (v @ ((u.T @ b) / s))
            err = C @ beta - d
            fitted = x @ beta
            residuals = target - fitted
    except (np.linalg.LinAlgError, FloatingPointError) as exc:
        raise NumericalError("unstable constrained regression") from exc
    if not all(np.isfinite(a).all() for a in (beta, err, fitted, residuals)) or np.any(
        np.abs(err) > feasibility_atol
    ):
        raise NumericalError("failed final regression residual checks")
    return FactorFit(
        pd.Series(beta, index=X.columns, name="factor_return"),
        pd.Series(fitted, index=X.index),
        pd.Series(residuals, index=X.index),
        free,
        data_rank,
        solve_rank,
        pd.Series(err, index=equality_matrix.index),
    )
