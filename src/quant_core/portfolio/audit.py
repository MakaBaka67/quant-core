"""Weight conservation and pointwise constraint diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum
from typing import Literal

import numpy as np
import pandas as pd

from quant_core._validate import (
    axes_equal,
    require_dataframe,
    require_finite,
    require_no_inf,
    require_non_negative,
    require_real_numeric,
    require_same_index,
    require_series,
    require_unique_axis,
)
from quant_core.exceptions import AlignmentError, NumericalError


@dataclass(frozen=True)
class Lookthrough:
    exposure: pd.Series
    contributions: pd.DataFrame
    unallocated: float
    missing_mask: pd.DataFrame


def lookthrough_weights(
    budgets: pd.Series, constituents: pd.DataFrame, *, missing: Literal["raise", "unallocated"]
) -> Lookthrough:
    """Multiply finite nonnegative sleeve budgets by sleeve x asset weights.

    Cash is an explicit asset. Unknown constituents either raise or contribute
    zero with their positions flagged. Neither budget slack nor missing
    allocation is redistributed. Allow roundoff up to 1e-12 at unit sums.
    """
    require_series(budgets)
    require_dataframe(constituents)
    require_unique_axis(budgets.index)
    require_unique_axis(constituents.columns)
    require_same_index(budgets, constituents)
    require_real_numeric(budgets, "budgets")
    require_real_numeric(constituents, "constituents")
    require_non_negative(budgets)
    require_no_inf(constituents)
    unknown = constituents.isna()
    if missing not in ("raise", "unallocated") or (missing == "raise" and unknown.to_numpy().any()):
        raise ValueError("unknown constituent or unsupported missing policy")
    c = constituents.to_numpy(dtype=float, na_value=np.nan, copy=True)
    c[np.isnan(c)] = 0
    b = budgets.to_numpy(dtype=float)
    if np.any(c < 0) or fsum(b) > 1 + 1e-12 or np.any(c.sum(axis=1) > 1 + 1e-12):
        raise ValueError("negative or overallocated weights")
    contrib = pd.DataFrame(b[:, None] * c, index=budgets.index, columns=constituents.columns)
    exposure = contrib.sum(axis=0)
    return Lookthrough(exposure, contrib, max(0.0, 1 - fsum(exposure)), unknown)


@dataclass(frozen=True)
class ConstraintReport:
    """Positive parts of violations, signed equality errors and unchecked fields (None)."""

    budget_error: float
    lower_violation: pd.Series | None
    upper_violation: pd.Series | None
    exposure_violation: pd.DataFrame | None
    turnover: float | None
    turnover_violation: float | None
    absolute_violation: pd.Series | None
    frozen_error: pd.Series | None


def _require_scalar(value: float) -> None:
    if not isinstance(value, (int, float, np.integer, np.floating)) or isinstance(value, bool):
        raise TypeError("finite real scalar required")
    require_finite(value)


def _bound(value: float | pd.Series, axis: pd.Index) -> np.ndarray:
    if isinstance(value, pd.Series):
        if not axes_equal(value.index, axis):
            raise AlignmentError("bound axis mismatch")
        require_real_numeric(value, "bound")
        require_finite(value)
    else:
        _require_scalar(value)
    return np.asarray(value, dtype=float)


def constraint_residuals(
    weights: pd.Series,
    *,
    budget: float,
    lower: float | pd.Series | None = None,
    upper: float | pd.Series | None = None,
    exposure_matrix: pd.DataFrame | None = None,
    exposure_bounds: pd.DataFrame | None = None,
    previous_weights: pd.Series | None = None,
    turnover_limit: float | None = None,
    max_abs_weights: float | pd.Series | None = None,
    frozen_weights: pd.Series | None = None,
) -> ConstraintReport:
    """Check one finite weight vector. A violation does not prove infeasibility.

    All units are fractions of the same capital. Exposure matrix rows match
    asset order. Bounds indexed by exposure have columns lower and upper.
    Use marked pre-trade weights for half-L1 turnover. Frozen targets are
    a labeled subset at the same prices and equity, never share quantities.
    """
    require_series(weights)
    require_unique_axis(weights.index)
    require_real_numeric(weights, "weights")
    require_finite(weights)
    _require_scalar(budget)
    w = weights.astype(float)
    index = w.index

    def positive(values: np.ndarray) -> pd.Series:
        return pd.Series(np.maximum(values, 0.0), index=index)

    x = w.to_numpy()
    low = None if lower is None else positive(_bound(lower, index) - x)
    high = None if upper is None else positive(x - _bound(upper, index))
    absolute = None
    if max_abs_weights is not None:
        cap = _bound(max_abs_weights, index)
        require_non_negative(cap)
        absolute = positive(np.abs(x) - cap)
    exposure = None
    if (exposure_matrix is None) != (exposure_bounds is None):
        raise ValueError("both exposure matrix and bounds required")
    if exposure_matrix is not None and exposure_bounds is not None:
        require_dataframe(exposure_matrix)
        require_dataframe(exposure_bounds)
        require_same_index(weights, exposure_matrix)
        require_unique_axis(exposure_matrix.columns)
        if not axes_equal(exposure_bounds.index, exposure_matrix.columns) or list(
            exposure_bounds.columns
        ) != ["lower", "upper"]:
            raise AlignmentError("expected lower and upper for each exposure in column order")
        for _, column in exposure_matrix.items():
            if not pd.api.types.is_bool_dtype(column):
                require_real_numeric(column, "exposure_matrix")
        require_finite(exposure_matrix)
        require_real_numeric(exposure_bounds, "exposure_bounds")
        require_finite(exposure_bounds)
        amounts = x @ exposure_matrix.to_numpy(dtype=float)
        bounds = exposure_bounds.to_numpy(dtype=float)
        v = np.column_stack([bounds[:, 0] - amounts, amounts - bounds[:, 1]])
        exposure = pd.DataFrame(
            np.maximum(v, 0), index=exposure_bounds.index, columns=exposure_bounds.columns
        )
    turnover = excess = None
    if (previous_weights is None) != (turnover_limit is None):
        raise ValueError("turnover requires both arguments")
    if previous_weights is not None and turnover_limit is not None:
        require_series(previous_weights)
        require_same_index(weights, previous_weights)
        require_real_numeric(previous_weights, "previous_weights")
        require_finite(previous_weights)
        _require_scalar(turnover_limit)
        require_non_negative(turnover_limit)
        prev = previous_weights.to_numpy(dtype=float)
        if abs(fsum(prev) - budget) > 1e-12:
            raise ValueError("previous budget mismatch")
        turnover = fsum(np.abs(x - prev)) / 2
        excess = max(turnover - turnover_limit, 0.0)
    frozen = None
    if frozen_weights is not None:
        require_series(frozen_weights)
        require_unique_axis(frozen_weights.index)
        require_real_numeric(frozen_weights, "frozen_weights")
        require_finite(frozen_weights)
        positions = (
            index.to_flat_index()
            .astype(object)
            .get_indexer(frozen_weights.index.to_flat_index().astype(object))
        )
        if (positions < 0).any():
            raise AlignmentError("unknown frozen asset")
        frozen = w.take(positions).set_axis(frozen_weights.index) - frozen_weights.astype(float)
    error = fsum(x) - budget
    for part in (error, low, high, exposure, turnover, absolute, frozen):
        if part is not None and not np.isfinite(np.asarray(part)).all():
            raise NumericalError("non-finite constraint residual")
    return ConstraintReport(error, low, high, exposure, turnover, excess, absolute, frozen)
