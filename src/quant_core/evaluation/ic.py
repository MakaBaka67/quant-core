"""Cross-sectional information coefficient (IC) and its summary statistics.

Consolidates four independent source implementations
(core/ic_core.py::cross_sectional_ic, core/_ic_kernels.py::
cross_sectional_ic_fast, core/fast_ic.py::_vectorized_rank_ic,
ml/platform/components/backtest/rolling_backtest.py::compute_cross_sectional_ic)
-- see docs/migration/inventory.md section 3, B3. The two disagreed on the
default minimum-observations threshold (5 vs 10); here it has no default.

Rank IC (Spearman) is computed via exact row-wise ranking + Pearson correlation
on the ranks, which is mathematically identical to scipy.stats.spearmanr for
non-degenerate input and avoids scipy as a runtime dependency
(docs/migration/technical-spec.md section 2).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._results import ICSummary
from quant_core._validate import (
    require_dataframe,
    require_no_inf,
    require_positive_integer,
    require_unique_axis,
)


def _fast_row_rank(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fast row-wise average rank matching ``pd.DataFrame.rank(axis=1)``.

    Uses a pure-NumPy ``argsort`` fast path for rows without ties (the common
    case for continuous floating-point factor/return panels) and falls back to
    exact tie-averaged ranking only for rows that contain ties.
    """
    n_rows, n_cols = arr.shape
    work = np.where(valid, arr, np.inf)
    order = np.argsort(work, axis=1, kind="quicksort")
    sorted_vals = np.take_along_axis(work, order, axis=1)

    has_ties = np.any(
        (sorted_vals[:, 1:] == sorted_vals[:, :-1]) & np.isfinite(sorted_vals[:, 1:]),
        axis=1,
    )
    has_valid_inf = np.any(valid & ~np.isfinite(arr), axis=1)
    needs_fallback = has_ties | has_valid_inf

    ranks = np.empty((n_rows, n_cols), dtype=float)
    row_idx = np.arange(n_rows)[:, None]
    ranks[row_idx, order] = np.arange(1, n_cols + 1, dtype=float)
    ranks = np.where(valid, ranks, np.nan)

    if np.any(needs_fallback):
        for i in np.flatnonzero(needs_fallback):
            row_masked = np.where(valid[i], arr[i], np.nan)
            ranks[i] = pd.Series(row_masked).rank().to_numpy(dtype=float, copy=False)

    return ranks


def _center_rows(
    x: np.ndarray,
    valid: np.ndarray,
    counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return centered values, mean, norm and unit multiplier for each row.

    Extreme rows are divided by a power of two before squaring. Center
    around a valid observation first so a constant always has zero spread,
    even in a wide strided array. Keep thresholds in the original units.
    """
    clean = np.where(valid, x, 0.0)
    magnitude = np.maximum(clean.max(axis=1, initial=0.0), -clean.min(axis=1, initial=0.0))
    extreme = ((magnitude > 1e120) | (magnitude < 1e-120)) & (magnitude > 0)
    scale = np.ones(len(x))
    if extreme.any():
        exponent = np.frexp(magnitude[extreme])[1] - 1
        scale[extreme] = np.ldexp(1.0, exponent)
        clean[extreme] /= scale[extreme, None]
    safe_n = np.maximum(counts, 1)
    # Shift only where offset dominates. Avoid losing tiny central values
    # to subtraction of an extreme outlier on well-conditioned rows.
    mean = clean.sum(axis=1) / safe_n
    shifted = np.where(valid, clean - mean[:, None], 0.0)
    norm = np.sqrt(np.einsum("ij,ij->i", shifted, shifted))
    sensitive = (norm <= 1e-6 * np.abs(mean) * np.sqrt(safe_n)) & (mean != 0)
    if sensitive.any():
        mask = valid[sensitive]
        delta = clean[sensitive]
        origin = delta[np.arange(len(delta)), mask.argmax(axis=1)]
        delta -= origin[:, None]
        delta[~mask] = 0.0
        offset = delta.sum(axis=1) / safe_n[sensitive]
        mean[sensitive] = origin + offset
        delta -= offset[:, None]
        delta[~mask] = 0.0
        shifted[sensitive] = delta
        norm[sensitive] = np.sqrt(np.einsum("ij,ij->i", delta, delta))
    return shifted, mean, norm, scale


def _vectorized_row_corr(
    a: np.ndarray,
    b: np.ndarray,
    valid: np.ndarray,
    min_observations: int,
    *,
    relative_tol: float | None = None,
) -> np.ndarray:
    """Use an absolute floor for the original DataFrame API, relative for masked Pearson."""
    counts = valid.sum(axis=1)
    ok = counts >= max(2, min_observations)
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        da, ma, na, sa = _center_rows(a, valid, counts)
        db, mb, nb, sb = _center_rows(b, valid, counts)
        root = np.sqrt(np.maximum(counts, 1))
        if relative_tol is None:
            ok &= (na / root * sa >= 1e-15) & (nb / root * sb >= 1e-15)
        else:
            ok &= na / root * sa > relative_tol * np.maximum(1.0, np.abs(ma) * sa)
            ok &= nb / root * sb > relative_tol * np.maximum(1.0, np.abs(mb) * sb)
        cov = np.einsum("ij,ij->i", da, db)
        corr = np.divide(cov, na * nb, out=np.full(len(a), np.nan), where=ok)
    return np.where(np.isfinite(corr), np.clip(corr, -1.0, 1.0), np.nan)


def _common_positions(left: pd.Index, right: pd.Index) -> tuple[np.ndarray, np.ndarray]:
    """Match full labels without converting distinct integer IDs to float."""
    require_unique_axis(left)
    require_unique_axis(right)
    if (
        left.dtype != right.dtype
        or isinstance(left, pd.MultiIndex)
        or isinstance(right, pd.MultiIndex)
    ):
        left = left.to_flat_index().astype(object)
        right = right.to_flat_index().astype(object)
    positions = right.get_indexer(left)
    keep = np.flatnonzero(positions >= 0)
    return keep, positions[keep]


def cross_sectional_ic(
    factor: pd.DataFrame,
    forward_returns: pd.DataFrame,
    *,
    method: str = "rank",
    min_observations: int,
) -> pd.Series:
    """Daily cross-sectional IC between a factor panel and forward returns.

    Parameters
    ----------
    factor, forward_returns : pd.DataFrame
        Wide panels (date x symbol). Aligned on their common dates and
        symbols. Labels must be unique and nonmissing. Symbols/dates present
        in only one panel are dropped.
    method : {"rank", "pearson"}
        "rank" (default) computes Spearman rank correlation per date.
        "pearson" computes raw Pearson correlation.
    min_observations : int
        Minimum jointly-valid (factor, return) pairs required on a date
        for it to receive a non-NaN IC. No default -- the source
        disagreed (5 in core/ic_core.py, 10 in core/_ic_kernels.py); see
        CHANGELOG.md.

    Returns
    -------
    pd.Series
        Indexed by the common dates. NaN on dates with too few
        observations or zero variance in either side.
    """
    require_dataframe(factor, "factor")
    require_dataframe(forward_returns, "forward_returns")
    if method not in ("rank", "pearson"):
        raise ValueError(
            f"cross_sectional_ic: unknown method {method!r}, expected 'rank' or 'pearson'"
        )

    dates, return_dates = _common_positions(factor.index, forward_returns.index)
    symbols, return_symbols = _common_positions(factor.columns, forward_returns.columns)
    if len(dates) == 0 or len(symbols) == 0:
        return pd.Series(dtype=float)

    common_dates = factor.index.take(dates)
    f_arr = factor.iloc[dates, symbols].to_numpy(dtype=float, copy=False)
    r_arr = forward_returns.iloc[return_dates, return_symbols].to_numpy(dtype=float, copy=False)
    valid = (~np.isnan(f_arr)) & (~np.isnan(r_arr))

    if method == "rank":
        f_work = _fast_row_rank(f_arr, valid)
        r_work = _fast_row_rank(r_arr, valid)
    else:
        f_work = f_arr
        r_work = r_arr

    values = _vectorized_row_corr(f_work, r_work, valid, min_observations)
    return pd.Series(values, index=common_dates, dtype=float)


def ic_mean(ic_series: pd.Series) -> float:
    """Mean of the non-NaN IC values."""
    valid = ic_series.dropna()
    require_no_inf(valid.to_numpy(), "ic_mean: ic_series")
    return float(valid.mean()) if len(valid) > 0 else 0.0


def ic_std(ic_series: pd.Series, *, ddof: int = 1) -> float:
    """Standard deviation of the non-NaN IC values."""
    valid = ic_series.dropna()
    require_no_inf(valid.to_numpy(), "ic_std: ic_series")
    if isinstance(ddof, bool) or not isinstance(ddof, (int, np.integer)) or ddof < 0:
        raise ValueError(f"ic_std: ddof must be a non-negative integer, got {ddof!r}")
    return float(valid.std(ddof=ddof)) if len(valid) > 0 else 0.0


def ic_ir(ic_series: pd.Series) -> float:
    """IC Information Ratio = mean(IC) / std(IC).

    Returns 0.0 for an all-zero-mean degenerate series, +/-inf if the mean
    is nonzero but std is ~0 (a perfectly consistent nonzero IC).
    """
    valid = ic_series.dropna()
    require_no_inf(valid.to_numpy(), "ic_ir: ic_series")
    if len(valid) == 0:
        return 0.0
    m = float(valid.mean())
    s = float(valid.std())
    if s < 1e-15:
        return 0.0 if m == 0 else (np.inf if m > 0 else -np.inf)
    return m / s


def ic_positive_ratio(ic_series: pd.Series) -> float:
    """Fraction of non-NaN IC values that are strictly positive."""
    valid = ic_series.dropna()
    require_no_inf(valid.to_numpy(), "ic_positive_ratio: ic_series")
    return float((valid > 0).mean()) if len(valid) > 0 else 0.0


def ic_decay(ic_series: pd.Series, *, max_lag: int = 5) -> float:
    """Mean of the IC series' own lag-1..max_lag autocorrelation.

    A quick proxy for how persistent the IC signal is. Returns 0.0 if
    fewer than 11 valid observations are available.
    """
    valid = ic_series.dropna()
    require_no_inf(valid.to_numpy(), "ic_decay: ic_series")
    require_positive_integer(max_lag, "ic_decay: max_lag")
    if len(valid) <= 10:
        return 0.0
    lags = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for lag in range(1, min(max_lag, len(valid) // 2)):
            shifted = valid.shift(lag)
            pair = valid.iloc[lag:]
            pair_s = shifted.iloc[lag:]
            if float(pair.std()) < 1e-15 or float(pair_s.std()) < 1e-15:
                lags.append(0.0)
                continue
            c = valid.corr(shifted)
            lags.append(0.0 if np.isnan(c) else c)
    return float(np.mean(lags)) if lags else 0.0


def ic_summary(ic_series: pd.Series) -> ICSummary:
    """Bundle the common IC summary statistics into one result object."""
    valid = ic_series.dropna()
    return ICSummary(
        ic_series=ic_series,
        mean=ic_mean(ic_series),
        std=ic_std(ic_series),
        ir=ic_ir(ic_series),
        positive_ratio=ic_positive_ratio(ic_series),
        n_periods=len(valid),
    )


def _is_constant_rows(arr: np.ndarray, valid: np.ndarray, *, tol: float = 1e-15) -> np.ndarray:
    """Scale-invariant constant-row check: ``std <= tol * max(1, |mean|)``."""
    counts = valid.sum(axis=1)
    _, mean, norm, scale = _center_rows(arr, valid, counts)
    with np.errstate(over="ignore", under="ignore"):
        std = norm / np.sqrt(np.maximum(counts, 1)) * scale
        return (counts < 2) | (std <= tol * np.maximum(1.0, np.abs(mean) * scale))


def _exact_rank_times_two_2d(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fully vectorized 2D exact integer ``2 * average_rank`` with zero Python loop.

    For each row, valid entries receive exact integer ranks in ``[2, 2*n_valid]``
    matching ``2 * average_rank`` (ties averaged with exact integer arithmetic,
    no floating-point rounding drift and strictly permutation-invariant).
    Invalid entries receive ``0``.
    """
    n_rows, n_cols = arr.shape
    out = np.zeros((n_rows, n_cols), dtype=np.int64)
    if n_rows == 0 or n_cols == 0:
        return out

    work = np.where(valid, arr, np.inf)
    order = np.argsort(work, axis=1, kind="mergesort")
    sorted_vals = np.take_along_axis(work, order, axis=1)
    sorted_valid = np.take_along_axis(valid, order, axis=1)

    is_start = np.ones((n_rows, n_cols), dtype=bool)
    is_start[:, 1:] = (sorted_vals[:, 1:] != sorted_vals[:, :-1]) | (
        sorted_valid[:, 1:] != sorted_valid[:, :-1]
    )
    is_end = np.ones((n_rows, n_cols), dtype=bool)
    is_end[:, :-1] = is_start[:, 1:]

    pos = np.arange(1, n_cols + 1, dtype=np.int64)[None, :]
    run_start_pos = np.maximum.accumulate(np.where(is_start, pos, 0), axis=1)
    rev_end_pos = np.minimum.accumulate(np.where(is_end, pos, n_cols + 1)[:, ::-1], axis=1)[:, ::-1]
    ranks2_sorted = np.where(sorted_valid, run_start_pos + rev_end_pos, 0)

    row_idx = np.arange(n_rows, dtype=np.int64)[:, None]
    out[row_idx, order] = ranks2_sorted
    return out


def masked_cross_sectional_ic(
    factor: np.ndarray,
    forward_returns: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    method: str = "rank",
    min_observations: int = 2,
    constant_tol: float = 1e-15,
) -> np.ndarray:
    """Pure 2D NumPy cross-sectional IC kernel with explicit mask and
    scale-invariant constant-input guard.

    Parameters
    ----------
    factor, forward_returns : np.ndarray
        2D arrays of identical shape ``(n_periods, n_assets)``.
    mask : np.ndarray | None
        Optional boolean eligibility mask of shape ``(n_periods, n_assets)``.
    method : {"rank", "pearson"}
        ``"rank"`` uses exact integer ``2 * average_rank`` tie handling with
        no Python fallback loop.
    min_observations : int
        Minimum jointly-valid finite pairs required per row.
    constant_tol : float
        Scale-invariant tolerance checked on raw values **before** ranking:
        rows where ``std <= constant_tol * max(1.0, |mean|)`` return ``NaN``.
    """
    if method not in {"rank", "pearson"}:
        raise ValueError(
            f"masked_cross_sectional_ic: unknown method {method!r}, expected 'rank' or 'pearson'"
        )
    require_positive_integer(min_observations, "min_observations")
    if min_observations < 2:
        raise ValueError(
            f"masked_cross_sectional_ic: min_observations must be >= 2, got {min_observations}"
        )
    if (
        not isinstance(constant_tol, (int, float, np.integer, np.floating))
        or not np.isfinite(constant_tol)
        or constant_tol < 0
        or isinstance(constant_tol, bool)
    ):
        raise ValueError("constant_tol must be nonnegative and finite")
    f_arr = np.asarray(factor, dtype=np.float64)
    r_arr = np.asarray(forward_returns, dtype=np.float64)
    if f_arr.ndim != 2 or f_arr.shape != r_arr.shape:
        raise ValueError(
            "masked_cross_sectional_ic: factor and forward_returns must be 2D with identical shape"
        )
    valid = np.isfinite(f_arr) & np.isfinite(r_arr)
    if mask is not None:
        m_arr = np.asarray(mask, dtype=bool)
        if m_arr.shape != f_arr.shape:
            raise ValueError(
                f"masked_cross_sectional_ic: mask shape {m_arr.shape} != {f_arr.shape}"
            )
        valid &= m_arr

    n_rows = f_arr.shape[0]
    if n_rows == 0:
        return np.array([], dtype=np.float64)

    if method == "pearson":
        return _vectorized_row_corr(
            f_arr, r_arr, valid, min_observations, relative_tol=constant_tol
        )
    counts = valid.sum(axis=1)
    const_f = _is_constant_rows(f_arr, valid, tol=constant_tol)
    const_r = _is_constant_rows(r_arr, valid, tol=constant_tol)
    active = (counts >= min_observations) & (~const_f) & (~const_r)

    f_work = _exact_rank_times_two_2d(f_arr, valid).astype(np.float64)
    r_work = _exact_rank_times_two_2d(r_arr, valid).astype(np.float64)

    safe_n = np.where(active, counts, 1)
    fa = np.where(valid, f_work, 0.0)
    rb = np.where(valid, r_work, 0.0)
    ma = fa.sum(axis=1) / safe_n
    mb = rb.sum(axis=1) / safe_n
    da = np.where(valid, fa - ma[:, None], 0.0)
    db = np.where(valid, rb - mb[:, None], 0.0)
    va = np.einsum("ij,ij->i", da, da)
    vb = np.einsum("ij,ij->i", db, db)
    cov = np.einsum("ij,ij->i", da, db)
    denom = np.sqrt(np.maximum(va, 0.0) * np.maximum(vb, 0.0))
    ok = active & (denom > 0.0)
    out = np.where(ok, cov / np.where(ok, denom, 1.0), np.nan)
    return np.clip(out, -1.0, 1.0)


def cross_sectional_quantile_groups(
    values: np.ndarray,
    *,
    n_groups: int,
    mask: np.ndarray | None = None,
    constant_tol: float = 1e-15,
) -> np.ndarray:
    """Assign 2D cross-sectional observations into exact tie-invariant quantile
    groups ``1..n_groups`` (``0`` for invalid, masked, insufficient, or
    constant rows).

    Uses exact integer ``2 * average_rank`` and maps each valid asset via
    ``1 + ((r2 - 1) * n_groups) // (2 * n_valid)``.
    """
    if isinstance(n_groups, bool) or not isinstance(n_groups, int) or n_groups < 2:
        raise ValueError(
            f"cross_sectional_quantile_groups: n_groups must be an int >= 2, got {n_groups!r}"
        )
    if (
        not isinstance(constant_tol, (int, float, np.integer, np.floating))
        or not np.isfinite(constant_tol)
        or constant_tol < 0
        or isinstance(constant_tol, bool)
    ):
        raise ValueError("constant_tol must be nonnegative and finite")
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"cross_sectional_quantile_groups: values must be 2D, got shape {arr.shape}"
        )
    valid = np.isfinite(arr)
    if mask is not None:
        m_arr = np.asarray(mask, dtype=bool)
        if m_arr.shape != arr.shape:
            raise ValueError(
                f"cross_sectional_quantile_groups: mask shape {m_arr.shape} != {arr.shape}"
            )
        valid &= m_arr

    out = np.zeros(arr.shape, dtype=np.int64)
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        return out

    counts = valid.sum(axis=1)
    const_row = _is_constant_rows(arr, valid, tol=constant_tol)
    active_rows = (counts >= n_groups) & (~const_row)
    if not np.any(active_rows):
        return out

    r2 = _exact_rank_times_two_2d(arr[active_rows], valid[active_rows])
    denom = (2 * counts[active_rows])[:, None]
    raw_groups = 1 + ((r2 - 1) * n_groups) // denom
    raw_groups = np.clip(raw_groups, 1, n_groups)
    out[active_rows] = np.where(valid[active_rows], raw_groups, 0)
    return out
