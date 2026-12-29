"""Equality-constrained cross-sectional regression, without hidden preprocessing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant_core._validate import (
    axes_equal,
    require_dataframe,
    require_finite,
    require_non_negative,
    require_positive,
    require_real_numeric,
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


def _svd(a: np.ndarray, rtol: float):
    # Need all right singular vectors of a wide constraint matrix, never an n x n
    # left factor for a tall asset design.
    u, s, vh = np.linalg.svd(a, full_matrices=a.shape[0] < a.shape[1])
    if not np.isfinite(s).all():
        raise NumericalError("singular values overflowed")
    rank = int(np.count_nonzero(s > s[0] * rtol)) if s.size else 0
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
    require_real_numeric(y, "returns")
    require_real_numeric(weights, "weights")
    require_real_numeric(X, "exposures")
    require_finite(y)
    require_positive(weights)
    require_finite(X)
    for scalar in (ridge, rank_rtol, feasibility_atol):
        if not isinstance(scalar, (int, float, np.integer, np.floating)) or isinstance(
            scalar, bool
        ):
            raise TypeError("ridge and tolerances must be real scalars")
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
    if not axes_equal(X.columns, equality_matrix.columns):
        raise AlignmentError("constraint factors differ")
    mask = np.ones(p)
    if penalty_mask is not None:
        require_series(penalty_mask)
        if not axes_equal(X.columns, penalty_mask.index):
            raise AlignmentError("penalty factors differ")
        if not pd.api.types.is_bool_dtype(penalty_mask.dtype):
            require_real_numeric(penalty_mask, "penalty_mask")
        mask = penalty_mask.to_numpy(dtype=float)
        if not np.isin(mask, [0, 1]).all():
            raise ValueError("penalty mask must be binary")
    require_real_numeric(equality_matrix, "equality_matrix")
    require_real_numeric(equality_target, "equality_target")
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
                check, _, check_rank, _ = np.linalg.lstsq(C, d, rcond=None)
                # A full row rank matrix admits every right-hand side.
                # A residual at rounding scale also cannot prove infeasibility.
                rounding = (
                    np.finfo(float).eps * max(C.shape) * (np.abs(C) @ np.abs(check) + np.abs(d))
                )
                if check_rank == len(C) or np.all(
                    np.abs(C @ check - d) <= feasibility_atol + rounding
                ):
                    raise NumericalError("constraint residual exceeds numerical tolerance")
                raise InfeasibleError("inconsistent equality constraints")
            free = z.shape[1]
            beta = base
            data_rank = solve_rank = 0
            if free:
                root = np.sqrt(weights.to_numpy(dtype=float))
                projected = x @ z
                if len(C):
                    # Suppress cancellation noise in X @ Z entry by entry.
                    # A huge column fixed by C must not mask a well-resolved
                    # free column or a genuine contribution from ridge.
                    noise = (np.finfo(float).eps * p * np.abs(x)) @ np.abs(z)
                    projected[np.abs(projected) <= noise] = 0.0
                a = root[:, None] * projected
                b = root * (target - x @ base)
                if ridge:
                    data_rank = len(_svd(a, rank_rtol)[1])
                    scale = np.sqrt(ridge) * mask
                    a = np.vstack((a, scale[:, None] * z))
                    b = np.concatenate((b, -scale * base))
                u, s, v, _ = _svd(a, rank_rtol)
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
