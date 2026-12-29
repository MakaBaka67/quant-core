"""Formation-aligned return summaries and training-sample IC diagnostics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from quant_core._validate import (
    require_aligned,
    require_no_inf,
    require_non_negative,
    require_non_negative_integer,
    require_positive,
    require_positive_integer,
    require_real_numeric,
    require_series,
)
from quant_core.evaluation.diagnostics import _labels, _panel
from quant_core.exceptions import NumericalError


@dataclass(frozen=True)
class GroupReturns:
    value: pd.DataFrame
    n_formed: pd.DataFrame
    n_observed: pd.DataFrame
    observed_weight_fraction: pd.DataFrame
    reason: pd.DataFrame


def weighted_group_returns(
    groups: pd.DataFrame,
    returns: pd.DataFrame,
    formation_weights: pd.DataFrame,
    *,
    n_groups: int,
    missing: Literal["omit", "propagate"],
    min_observations: int,
    min_weight_coverage: float,
) -> GroupReturns:
    """Return formation-date x group panels for aligned date x asset simple returns.

    Group 0 is excluded. Count positive finite formation weights only. NaN
    means unavailable return. Omission renormalizes observed positive weights.
    Coverage uses an inclusive 1e-12 tolerance. No grouping on future data.
    """
    labels = _labels(groups, n_groups)
    r = _panel(returns)
    w = _panel(formation_weights)
    require_aligned(groups, returns, formation_weights)
    require_non_negative(w)
    require_positive_integer(min_observations, "min_observations")
    if not np.isscalar(min_weight_coverage) or isinstance(min_weight_coverage, (bool, np.bool_)):
        raise TypeError("coverage must be a scalar")
    if missing not in ("omit", "propagate") or not 0 <= min_weight_coverage <= 1:
        raise ValueError("invalid missing policy or coverage")
    shape = (len(groups), int(n_groups))
    value = np.full(shape, np.nan)
    coverage = np.full(shape, np.nan)
    formed = np.zeros(shape, dtype=int)
    observed = np.zeros_like(formed)
    reason = np.full(shape, "ok", dtype=object)
    for j in range(int(n_groups)):
        included = (labels == j + 1) & (w > 0)
        present = included & np.isfinite(r)
        n = formed[:, j] = included.sum(axis=1)
        m = observed[:, j] = present.sum(axis=1)
        full = np.sum(w, where=included, axis=1)
        seen = np.sum(w, where=present, axis=1)
        if not np.isfinite(full).all():
            raise NumericalError("weight sum overflow")
        np.divide(seen, full, out=coverage[:, j], where=n > 0)
        why = reason[:, j]
        why[coverage[:, j] + 1e-12 < min_weight_coverage] = "coverage"
        why[m < min_observations] = "insufficient"
        if missing == "propagate":
            why[m < n] = "missing"
        why[m == 0] = "unobserved"
        why[n == 0] = "empty"
        ok = why == "ok"
        normalized = np.divide(w, seen[:, None], out=np.zeros_like(w), where=present)
        value[ok, j] = np.sum(normalized[ok] * np.where(present[ok], r[ok], 0.0), axis=1)
        if not np.isfinite(value[ok, j]).all():
            raise NumericalError("weighted return overflow")

    def panel(a: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(a, index=groups.index, columns=range(1, int(n_groups) + 1))

    return GroupReturns(
        panel(value), panel(formed), panel(observed), panel(coverage), panel(reason)
    )


@dataclass(frozen=True)
class DecayResult:
    origin_lag: int | None
    crossing_lag: float | None
    elapsed: float | None
    status: str


def ic_half_life(
    ic_by_lag: pd.Series,
    *,
    direction: Literal[-1, 1],
    start: Literal["first", "peak"],
    interpolate: bool,
) -> DecayResult:
    """First half-height crossing in consecutive single-period ICs indexed from 1.

    Use only training data for model selection. Peak is retrospective. Never
    fill missing lags. Interpolation is linear between adjacent observations.
    """
    require_series(ic_by_lag)
    require_real_numeric(ic_by_lag)
    if (
        isinstance(direction, (bool, np.bool_))
        or direction not in (-1, 1)
        or not isinstance(interpolate, bool)
        or start not in ("first", "peak")
    ):
        raise ValueError("invalid decay options")
    if ic_by_lag.empty:
        return DecayResult(None, None, None, "empty")
    if not pd.api.types.is_integer_dtype(ic_by_lag.index.dtype) or not ic_by_lag.index.equals(
        pd.RangeIndex(1, len(ic_by_lag) + 1)
    ):
        return DecayResult(None, None, None, "gap")
    a = direction * ic_by_lag.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(a).all():
        return DecayResult(None, None, None, "nonfinite")
    if np.any(np.abs(a) > 1):
        raise ValueError("IC must be in [-1,1]")
    i = int(np.argmax(a)) if start == "peak" else 0
    if a[i] <= 0:
        return DecayResult(None, None, None, "nonpositive")
    level = a[i] / 2
    for k in range(i + 1, len(a)):
        if a[k] <= level:
            crossing = float(k + 1)
            if interpolate:
                crossing -= float((level - a[k]) / (a[k - 1] - a[k]))
            return DecayResult(i + 1, crossing, crossing - (i + 1), "ok")
    return DecayResult(i + 1, None, None, "not_reached")


def annualized_ic_ir(
    ic: pd.Series,
    *,
    periods_per_year: float,
    ddof: int,
    min_observations: int,
    zero_tolerance: float,
) -> float:
    """Mean IC / standard deviation times square root of annual frequency.

    Drop NaN but reject infinity. Return NaN for insufficient observations
    or standard deviation at or below the caller's absolute tolerance.
    """
    require_series(ic)
    require_real_numeric(ic)
    require_no_inf(ic)
    if any(
        not np.isscalar(z) or isinstance(z, (bool, str, np.bool_))
        for z in (periods_per_year, zero_tolerance)
    ):
        raise TypeError("frequency and tolerance must be scalars")
    require_positive(periods_per_year)
    require_non_negative_integer(ddof, "ddof")
    require_positive_integer(min_observations, "min_observations")
    require_non_negative(zero_tolerance)
    if min_observations < 2:
        raise ValueError("need at least two observations")
    x = ic.dropna().to_numpy(dtype=float)
    if len(x) < min_observations or len(x) <= ddof or np.all(x == x[0]):
        return math.nan
    # Center before scaling to retain adjacent floating-point differences
    # and avoid squaring tiny values directly in the variance.
    with np.errstate(over="raise", invalid="raise"):
        try:
            shifted = x - x[0]
            scale = float(np.max(np.abs(shifted)))
            relative = float((shifted / scale).std(ddof=int(ddof)))
            if scale * relative <= zero_tolerance:
                return math.nan
            mean = math.fsum(x) / len(x)
            answer = mean / scale / relative * math.sqrt(periods_per_year)
        except (FloatingPointError, OverflowError) as exc:
            raise NumericalError("unstable ICIR") from exc
    if not math.isfinite(answer):
        raise NumericalError("non-finite ICIR")
    return answer
