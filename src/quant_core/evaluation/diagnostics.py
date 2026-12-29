"""Cross-sectional diagnostics with formation-time membership held fixed."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from quant_core._validate import (
    require_aligned,
    require_dataframe,
    require_no_inf,
    require_positive_integer,
    require_real_numeric,
    require_unique_axis,
)


def _panel(x: pd.DataFrame) -> np.ndarray:
    require_dataframe(x)
    require_unique_axis(x.index)
    require_unique_axis(x.columns)
    if not x.index.is_monotonic_increasing:
        raise ValueError("require unique assets and strictly increasing dates")
    require_real_numeric(x)
    require_no_inf(x)
    return x.to_numpy(dtype=float, na_value=np.nan)


def _labels(groups: pd.DataFrame, n_groups: int) -> np.ndarray:
    require_positive_integer(n_groups, "n_groups")
    x = _panel(groups)
    if n_groups < 2 or not ((x >= 0) & (x <= n_groups) & (x == np.floor(x))).all():
        raise ValueError("require n_groups >= 2 and labels 1..n_groups or zero for excluded assets")
    return x


def group_forward_returns(
    groups: pd.DataFrame,
    forward_returns: pd.DataFrame,
    *,
    n_groups: int,
    missing: Literal["omit", "propagate"],
    min_observations: int = 1,
) -> pd.DataFrame:
    """Equal-weight forward simple returns for preassigned groups, by formation date.

    Supply identical increasing date x asset panels, with integer labels from
    cross_sectional_quantile_groups (0 excluded). Never rerank on realized data.
    Omit renormalizes over observed members; propagate invalidates a group
    with any missing return. Groups below min_observations receive NaN.
    """
    labels = _labels(groups, n_groups)
    values = _panel(forward_returns)
    require_aligned(groups, forward_returns)
    require_positive_integer(min_observations, "min_observations")
    if missing not in ("omit", "propagate"):
        raise ValueError("missing must be 'omit' or 'propagate'")
    result = {}
    for group in range(1, int(n_groups) + 1):
        member = labels == group
        observed = member & ~np.isnan(values)
        count = observed.sum(axis=1)
        valid = count >= min_observations
        if missing == "propagate":
            valid &= count == member.sum(axis=1)
        with np.errstate(over="ignore", invalid="ignore"):
            total = np.sum(values, axis=1, where=observed)
        average = np.divide(total, count, out=np.full(len(groups), np.nan), where=valid)
        # Recompute only overflowed sums. A finite sample's average is bounded
        # by the largest absolute observation even when the sum is not.
        for i in np.flatnonzero(valid & ~np.isfinite(total)):
            row = values[i, observed[i]]
            scale = np.max(np.abs(row))
            average[i] = (row / scale).mean() * scale
        result[group] = average
    return pd.DataFrame(result, index=groups.index)


def quantile_turnover(groups: pd.DataFrame, *, n_groups: int, lag: int = 1) -> pd.DataFrame:
    """Fraction of current members absent lag rows ago, by date and group.

    Integer group labels 1..n_groups, 0 excluded; increasing date x asset
    panel. Empty current groups and warm-up yield NaN. A previously empty
    group with current members has turnover one. No weight or cost model.
    """
    labels = _labels(groups, n_groups)
    require_positive_integer(lag, "lag")
    lag = int(lag)
    result = {}
    for group in range(1, int(n_groups) + 1):
        member = labels == group
        count = member[lag:].sum(axis=1)
        entrants = (member[lag:] & ~member[:-lag]).sum(axis=1)
        out = np.full(len(groups), np.nan)
        np.divide(entrants, count, out=out[lag:], where=count > 0)
        result[group] = out
    return pd.DataFrame(result, index=groups.index)


def factor_rank_autocorrelation(
    factor: pd.DataFrame, *, lag: int = 1, min_observations: int = 2
) -> pd.Series:
    """Pearson correlation of within-date average ranks lag rows apart.

    Rank each date over its own nonmissing assets before matching pairs.
    Increasing date x asset panel. Return NaN for insufficient pairs or
    constant ranks, including warm-up. Infinity is invalid.
    """
    values = _panel(factor)
    require_positive_integer(lag, "lag")
    require_positive_integer(min_observations, "min_observations")
    if min_observations < 2:
        raise ValueError("min_observations must be >= 2")
    lag = int(lag)
    ranks = pd.DataFrame(values).rank(axis=1, method="average").to_numpy()
    a, b = ranks[lag:], ranks[:-lag]
    pairs = np.isfinite(a) & np.isfinite(b)
    count = pairs.sum(axis=1)

    def centered(x: np.ndarray) -> np.ndarray:
        mean = np.sum(x, axis=1, where=pairs) / np.maximum(count, 1)
        return np.where(pairs, x - mean[:, None], 0.0)

    x, y = centered(a), centered(b)
    denom = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    out = np.full(len(factor), np.nan)
    np.divide(
        (x * y).sum(axis=1), denom, out=out[lag:], where=(count >= min_observations) & (denom > 0)
    )
    return pd.Series(np.clip(out, -1, 1), index=factor.index, name="factor_rank_autocorrelation")


def familywise_adjust(
    p_values: np.ndarray, *, method: Literal["holm", "bonferroni"], total_trials: int | None = None
) -> np.ndarray:
    """Family-wise adjusted p-values in input order, not FDR q-values.

    Supply one finite vector in [0,1]. If given, total_trials counts the
    full family, treating additional unreported tests as p=1.
    """
    require_real_numeric(p_values, "p_values")
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("expected a finite vector of probabilities")
    m = len(p)
    if total_trials is not None:
        require_positive_integer(total_trials, "total_trials")
        if total_trials < len(p):
            raise ValueError("total_trials cannot be less than the sample size")
        m = int(total_trials)
    if method == "bonferroni":
        return np.minimum(p * m, 1.0)
    if method != "holm":
        raise ValueError("method must be 'holm' or 'bonferroni'")
    order = np.argsort(p, kind="stable")
    result = np.empty_like(p)
    result[order] = np.maximum.accumulate(p[order] * (m - np.arange(len(p))))
    return np.minimum(result, 1.0)
