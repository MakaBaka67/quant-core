"""Return and performance statistics.

Consolidates analysis_v2/core/metrics.py and
analysis_v2/evaluation/robustness/metrics_daily.py, which disagreed on the
compounding convention for annualized return (arithmetic mean*N vs.
geometric compounding) and on max-drawdown's growth basis (arithmetic
cumsum vs. geometric cumprod). Both are real, materially different answers
on the same return series -- see docs/migration/inventory.md section 3, B2
and the ``method`` parameters below.

``periods_per_year`` never has a default: the source hardcoded 252 across
nine call sites in indicators.py alone. See docs/versioning.md section 7.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._results import DrawdownResult
from quant_core._validate import (
    require_finite,
    require_no_inf,
    require_positive,
    require_positive_integer,
    require_series,
)
from quant_core.evaluation._rates import annual_risk_free_to_period_rate


def simple_returns(prices: pd.Series, *, periods: int = 1) -> pd.Series:
    """Simple (arithmetic) percent returns.

    Missing prices are not forward-filled: a gap produces a missing return
    until two actual observations are available.
    """
    require_series(prices, "prices")
    require_no_inf(prices.to_numpy(), "simple_returns: prices")
    require_positive_integer(periods, "simple_returns: periods")
    return prices.pct_change(periods=periods, fill_method=None)


def log_returns(prices: pd.Series, *, periods: int = 1) -> pd.Series:
    """Log returns: log(prices / prices.shift(periods))."""
    require_series(prices, "prices")
    require_no_inf(prices.to_numpy(), "log_returns: prices")
    require_positive_integer(periods, "log_returns: periods")
    shifted = prices.shift(periods).replace(0, np.nan)
    ratio = prices / shifted
    return np.log(ratio.where(ratio > 0))


def cumulative_nav(returns: pd.Series, *, initial: float = 1.0) -> pd.Series:
    """Cumulative net asset value from a simple-return series.

    Compounds with ``(1 + r)`` for each finite return. A missing return marks
    that day and every later day as missing NAV (no compounding across the
    gap). Leading missing returns before the first finite observation are
    ignored for poisoning but still yield missing NAV on those days.
    """
    require_series(returns, "returns")
    require_no_inf(returns.to_numpy(), "cumulative_nav: returns")
    require_finite(initial, "cumulative_nav: initial")
    out = np.empty(len(returns), dtype=float)
    acc = float(initial)
    started = False
    poisoned = False
    for i, r in enumerate(returns.to_numpy(dtype=float, copy=False)):
        if poisoned:
            out[i] = np.nan
            continue
        if np.isnan(r):
            if started:
                poisoned = True
            out[i] = np.nan
            continue
        started = True
        acc *= 1.0 + float(r)
        out[i] = acc
    return pd.Series(out, index=returns.index, dtype=float)


def annualized_return(returns: pd.Series, *, periods_per_year: float, method: str) -> float:
    """Annualized return.

    Parameters
    ----------
    method : {"arithmetic", "geometric"}
        No default. "arithmetic" is ``mean(returns) * periods_per_year``
        (analysis_v2 core/metrics.py). "geometric" is
        ``(1+returns).prod() ** (periods_per_year / n) - 1``
        (analysis_v2 evaluation/robustness/metrics_daily.py). These give
        different answers on the same series whenever returns are not
        tiny and constant -- geometric correctly compounds, arithmetic
        does not. Both are kept because both exist as historical
        baselines in the source and callers may need to reproduce either.
    """
    valid = returns.dropna()
    require_no_inf(valid.to_numpy(), "annualized_return: returns")
    require_positive(periods_per_year, "annualized_return: periods_per_year")
    if len(valid) < 2:
        return 0.0
    if method == "arithmetic":
        return float(valid.mean() * periods_per_year)
    if method == "geometric":
        n = len(valid)
        with np.errstate(over="ignore"):
            cum = float((1.0 + valid).prod())
        if cum == 0.0:
            return -1.0
        if cum < 0.0:
            return float("nan")
        if not np.isfinite(cum):
            return float("inf")
        exp = periods_per_year / n
        if np.log(cum) * exp >= 709.0:
            return float("inf")
        return float(cum**exp - 1.0)
    raise ValueError(
        f"annualized_return: unknown method {method!r}, expected 'arithmetic' or 'geometric'"
    )


def annualized_volatility(returns: pd.Series, *, periods_per_year: float, ddof: int = 0) -> float:
    """Annualized volatility: std(returns, ddof=ddof) * sqrt(periods_per_year).

    Default ddof=0 (population std, numpy's default) matches
    core/metrics.py::annualized_vol. evaluation/robustness/metrics_daily.py
    ::compute_annualized_vol instead used pandas' ``Series.std()`` default
    of ddof=1 -- pass ``ddof=1`` explicitly to reproduce that source's
    numbers (this is what :func:`sortino_ratio` and ``sharpe_ratio``'s
    "geometric" method do internally, since they port metrics_daily.py's
    formulas).
    """
    valid = returns.dropna()
    require_no_inf(valid.to_numpy(), "annualized_volatility: returns")
    require_positive(periods_per_year, "annualized_volatility: periods_per_year")
    if isinstance(ddof, bool) or not isinstance(ddof, (int, np.integer)) or ddof < 0:
        raise ValueError(
            f"annualized_volatility: ddof must be a non-negative integer, got {ddof!r}"
        )
    if len(valid) < 2:
        return 0.0
    return float(valid.std(ddof=ddof) * np.sqrt(periods_per_year))


def sharpe_ratio(
    returns: pd.Series,
    *,
    periods_per_year: float,
    risk_free: float = 0.0,
    method: str = "arithmetic",
    ddof: int = 0,
) -> float:
    """Sharpe ratio.

    Parameters
    ----------
    risk_free : float
        Annual risk-free rate, converted to a per-period rate via compounded
        ``annual_risk_free_to_period_rate(risk_free, periods_per_year=...)``.
    method : {"arithmetic", "geometric"}
        "arithmetic" computes mean/std of per-period excess returns then
        annualizes the ratio by sqrt(periods_per_year) (matches
        core/metrics.py exactly). "geometric" divides the geometric
        annualized_return by annualized_volatility (matches
        metrics_daily.py's compute_sharpe). These are close but not
        identical -- see annualized_return's method parameter.
    ddof : {0, 1}
        Degrees of freedom for ``method="arithmetic"`` standard deviation.
        Defaults to ``0`` (matching v1.0.x); pass ``ddof=1`` for sample std.
    """
    if ddof not in (0, 1):
        raise ValueError(f"sharpe_ratio: ddof must be 0 or 1, got {ddof!r}")
    valid = returns.dropna()
    require_no_inf(valid.to_numpy(), "sharpe_ratio: returns")
    require_positive(periods_per_year, "sharpe_ratio: periods_per_year")
    require_finite(risk_free, "sharpe_ratio: risk_free")
    if len(valid) < 2:
        return 0.0
    if method == "arithmetic":
        period_rf = annual_risk_free_to_period_rate(risk_free, periods_per_year=periods_per_year)
        excess = valid.to_numpy() - period_rf
        std_r = float(np.std(excess, ddof=ddof))
        if std_r < 1e-15:
            return 0.0
        return float(np.mean(excess) / std_r * np.sqrt(periods_per_year))
    if method == "geometric":
        ann_ret = annualized_return(valid, periods_per_year=periods_per_year, method="geometric")
        # ddof=1: metrics_daily.py's compute_annualized_vol used pandas'
        # Series.std() default, not numpy's ddof=0 -- see
        # annualized_volatility's docstring.
        ann_vol = annualized_volatility(valid, periods_per_year=periods_per_year, ddof=1)
        if ann_vol == 0:
            return 0.0
        return float((ann_ret - risk_free) / ann_vol)
    raise ValueError(
        f"sharpe_ratio: unknown method {method!r}, expected 'arithmetic' or 'geometric'"
    )


def sortino_ratio(
    returns: pd.Series,
    *,
    periods_per_year: float,
    risk_free: float = 0.0,
    method: str = "downside_std",
) -> float:
    """Sortino ratio: excess annualized return over downside deviation.

    Parameters
    ----------
    method : {"downside_std", "target_semideviation"}
        ``"downside_std"`` (default, matching v1.0.x) computes sample std
        (``ddof=1``) over periods strictly below ``period_rf``.
        ``"target_semideviation"`` computes the Sortino & Price (1994) RMS
        downside deviation over **all** periods:
        ``sqrt(mean(min(r - period_rf, 0)^2)) * sqrt(periods_per_year)``.
    """
    if method not in {"downside_std", "target_semideviation"}:
        raise ValueError(
            f"sortino_ratio: unknown method {method!r}, "
            "expected 'downside_std' or 'target_semideviation'"
        )
    valid = returns.dropna()
    require_no_inf(valid.to_numpy(), "sortino_ratio: returns")
    require_positive(periods_per_year, "sortino_ratio: periods_per_year")
    require_finite(risk_free, "sortino_ratio: risk_free")
    if len(valid) < 2:
        return 0.0
    ann_ret = annualized_return(valid, periods_per_year=periods_per_year, method="geometric")
    period_rf = annual_risk_free_to_period_rate(risk_free, periods_per_year=periods_per_year)
    if method == "target_semideviation":
        shortfall = np.minimum(valid.to_numpy(dtype=float) - period_rf, 0.0)
        downside_vol = float(np.sqrt(np.mean(shortfall * shortfall)) * np.sqrt(periods_per_year))
    else:
        downside = valid[valid < period_rf]
        if len(downside) < 2:
            return 0.0
        # ddof=1: matches metrics_daily.py::compute_sortino's downside.std()
        # (pandas default), not numpy's ddof=0.
        downside_vol = float(downside.std(ddof=1) * np.sqrt(periods_per_year))
    if downside_vol == 0:
        return 0.0
    return float((ann_ret - risk_free) / downside_vol)


def drawdown_series(nav: pd.Series, *, anchor_initial: bool = False) -> DrawdownResult:
    """Drawdown at every point of a NAV/wealth series, plus summary stats.

    Parameters
    ----------
    nav : pd.Series
        A cumulative wealth series (e.g. from :func:`cumulative_nav`), not
        a return series.
    anchor_initial : bool
        When ``False`` (default, matching v1.0.x), the running peak starts at
        ``nav.iloc[0]``. When ``True``, the running peak is anchored at least
        at ``1.0`` (``max(1.0, nav.cummax())``) so first-period losses below
        initial unit wealth are captured without altering the index length.
    """
    require_series(nav, "nav")
    require_no_inf(nav.to_numpy(), "drawdown_series: nav")
    running_max = nav.cummax()
    if anchor_initial:
        running_max = running_max.clip(lower=1.0)
    dd = (nav - running_max) / running_max.replace(0, np.nan)
    dd_arr = dd.to_numpy(dtype=float, copy=False)
    if not np.isfinite(dd_arr).any():
        return DrawdownResult(series=dd, max_drawdown=0.0, trough_index=None, recovery_periods=None)
    trough_pos = int(np.nanargmin(dd_arr))
    trough_idx = nav.index[trough_pos]
    mdd = float(dd_arr[trough_pos])

    peak_before_trough = float(running_max.iloc[trough_pos])
    after_trough_arr = nav.to_numpy(dtype=float, copy=False)[trough_pos:]
    recovered_rel = np.flatnonzero(after_trough_arr >= peak_before_trough)
    recovery_periods: int | None = None
    if len(recovered_rel) >= 1:
        recovery_periods = int(recovered_rel[0])

    return DrawdownResult(
        series=dd, max_drawdown=mdd, trough_index=trough_idx, recovery_periods=recovery_periods
    )


def max_drawdown(
    returns: pd.Series, *, method: str = "geometric", anchor_initial: bool = True
) -> float:
    """Maximum drawdown from a *return* series (negative value).

    Parameters
    ----------
    method : {"geometric", "arithmetic"}
        "geometric" (default) computes drawdown on compounded wealth
        ``(1+returns).cumprod()`` -- the standard convention, matching
        both source implementations' default path. "arithmetic" computes
        it on cumulative summed returns instead, matching
        core/metrics.py's alternate path (used by some legacy callers per
        its docstring).
    anchor_initial : bool
        When ``True`` (default, incorporating initial wealth baseline 1.0 /
        arithmetic baseline 0.0), a loss on the first observation followed
        by recovery is reflected in max drawdown and single-observation
        negative returns are included. Pass ``False`` for unanchored legacy
        behavior (``len < 2 -> 0.0``).
    """
    valid = returns.dropna()
    require_no_inf(valid.to_numpy(), "max_drawdown: returns")
    if len(valid) < (1 if anchor_initial else 2):
        return 0.0
    if method == "arithmetic":
        cum = valid.cumsum()
        peak = cum.cummax().clip(lower=0.0) if anchor_initial else cum.cummax()
        return float((cum - peak).min())
    if method == "geometric":
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            nav = (1.0 + valid).cumprod()
            peak = nav.cummax().clip(lower=1.0) if anchor_initial else nav.cummax()
            dd = nav / peak - 1.0
        return float(dd.min())
    raise ValueError(
        f"max_drawdown: unknown method {method!r}, expected 'geometric' or 'arithmetic'"
    )


def calmar_ratio(
    returns: pd.Series, *, periods_per_year: float, anchor_initial: bool = True
) -> float:
    """Calmar ratio: geometric annualized return / |geometric max drawdown|."""
    valid = returns.dropna()
    require_no_inf(valid.to_numpy(), "calmar_ratio: returns")
    require_positive(periods_per_year, "calmar_ratio: periods_per_year")
    if len(valid) < 2:
        return 0.0
    ann_ret = annualized_return(valid, periods_per_year=periods_per_year, method="geometric")
    mdd = max_drawdown(valid, method="geometric", anchor_initial=anchor_initial)
    if abs(mdd) < 1e-15:
        return 0.0
    return float(ann_ret / abs(mdd))


def win_rate(returns: pd.Series) -> float:
    """Fraction of periods with a strictly positive return."""
    valid = returns.dropna()
    if len(valid) == 0:
        return 0.0
    return float((valid > 0).mean())


def max_consecutive_losses(returns: pd.Series) -> int:
    """Longest run of consecutive strictly-negative-return periods."""
    valid = returns.dropna()
    max_consec = 0
    current = 0
    for r in valid:
        if r < 0:
            current += 1
            max_consec = max(max_consec, current)
        else:
            current = 0
    return max_consec


def turnover(weights_history: pd.DataFrame) -> float:
    """Average one-way turnover across rebalances:
    mean over time of sum(|delta weight|) / 2.
    """
    if weights_history.empty or len(weights_history) < 2:
        return 0.0
    aligned = weights_history.fillna(0.0)
    diffs = aligned.diff().abs().iloc[1:]
    turnovers = diffs.sum(axis=1) / 2.0
    return float(turnovers.mean()) if not turnovers.empty else 0.0


def lo_sharpe_inference(
    returns: np.ndarray | pd.Series,
    *,
    periods_per_year: float,
    maxlags: int | None = None,
) -> dict[str, float]:
    """Lo (2002) autocorrelation-adjusted Sharpe ratio inference.

    Computes the arithmetic annualized Sharpe ratio (``ddof=1``) along with
    its Bartlett-weighted asymptotic standard error, z/t statistic, and
    two-sided normal p-value. Returns ``NaN`` inference scalars when fewer
    than 3 finite observations remain or volatility is degenerate.
    """
    from quant_core.evaluation.stats import normal_cdf

    require_positive(periods_per_year, "lo_sharpe_inference: periods_per_year")
    raw = np.asarray(returns, dtype=float)
    require_no_inf(raw, "lo_sharpe_inference: returns")
    valid = raw[~np.isnan(raw)]
    n = valid.size
    if n < 3:
        return {
            "sharpe_annualized": float("nan"),
            "se_annualized": float("nan"),
            "t_stat": float("nan"),
            "p_value": float("nan"),
            "n_obs": float(n),
        }
    mean_r = float(np.mean(valid))
    std_r = float(np.std(valid, ddof=1))
    if std_r <= 1e-15 or not np.isfinite(std_r):
        return {
            "sharpe_annualized": 0.0,
            "se_annualized": float("nan"),
            "t_stat": float("nan"),
            "p_value": float("nan"),
            "n_obs": float(n),
        }
    sr_daily = mean_r / std_r
    sqrt_ppy = float(np.sqrt(periods_per_year))
    sr_ann = sr_daily * sqrt_ppy

    q = int(np.ceil(n**0.25)) if maxlags is None else int(maxlags)
    if q < 0:
        raise ValueError(f"lo_sharpe_inference: maxlags must be >= 0, got {maxlags!r}")
    q = min(q, n - 1)

    centered = valid - mean_r
    denom = float(np.sum(centered * centered))
    eta = 1.0
    if denom > 0.0:
        for lag in range(1, q + 1):
            rho_lag = float(np.sum(centered[lag:] * centered[:-lag]) / denom)
            weight = 1.0 - lag / (q + 1.0)
            eta += 2.0 * weight * rho_lag
    eta = max(eta, 1e-12)
    var_sr_daily = ((1.0 + 0.5 * sr_daily * sr_daily) / n) * eta
    se_daily = float(np.sqrt(max(var_sr_daily, 1e-18)))
    se_ann = se_daily * sqrt_ppy
    t_stat = sr_daily / se_daily
    p_value = float(2.0 * (1.0 - float(normal_cdf(abs(t_stat)))))
    return {
        "sharpe_annualized": float(sr_ann),
        "se_annualized": float(se_ann),
        "t_stat": float(t_stat),
        "p_value": float(min(1.0, max(0.0, p_value))),
        "n_obs": float(n),
    }
