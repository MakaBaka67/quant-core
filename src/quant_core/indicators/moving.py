"""Moving averages.

Copied from analysis_v2/analysis_v2/indicators/indicators.py (zero internal
dependencies in the source) with signatures made keyword-only past the
primary series argument, per docs/api-design.md.
"""

from __future__ import annotations

import numpy as np

from quant_core._panel import full_like, wrap_like
from quant_core._typing import Panel
from quant_core._validate import require_positive_integer, require_series_or_dataframe


def ma(series: Panel, *, window: int) -> Panel:
    """Simple moving average.

    Parameters
    ----------
    series : pd.Series | pd.DataFrame
        A single price series, or a wide (date x symbol) panel of them --
        computed independently per column.
    window : int
        Rolling window size, >= 1.

    Returns
    -------
    pd.Series | pd.DataFrame
        Same shape as ``series``. First ``window - 1`` values are NaN.
    """
    require_series_or_dataframe(series)
    if window < 1:
        raise ValueError(f"ma: window must be >= 1, got {window}")
    return series.rolling(window=window).mean()


def sma(series: Panel, *, window: int) -> Panel:
    """Alias for :func:`ma`."""
    return ma(series, window=window)


def ema(series: Panel, *, span: int) -> Panel:
    """Exponential moving average (``adjust=False``, i.e. the recursive form).

    Parameters
    ----------
    series : pd.Series | pd.DataFrame
    span : int
        EMA span, >= 1. alpha = 2 / (span + 1).
    """
    require_series_or_dataframe(series)
    if span < 1:
        raise ValueError(f"ema: span must be >= 1, got {span}")
    return series.ewm(span=span, adjust=False).mean()


def wma(series: Panel, *, window: int) -> Panel:
    """Linearly weighted moving average (most recent value weighted highest)."""
    require_series_or_dataframe(series)
    if window < 1:
        raise ValueError(f"wma: window must be >= 1, got {window}")
    clean = series.replace([np.inf, -np.inf], np.nan)
    weights = np.arange(1, window + 1)
    return clean.rolling(window=window).apply(
        lambda x: np.dot(x, weights) / weights.sum(), raw=True
    )


def kama(close: Panel, *, window: int = 20) -> Panel:
    """Kaufman's Adaptive Moving Average.

    Parameters
    ----------
    close : pd.Series | pd.DataFrame
    window : int
        Efficiency-ratio lookback window, default 20.
    """
    require_series_or_dataframe(close, "close")
    require_positive_integer(window, "kama: window")
    c = close.to_numpy(dtype=float)
    n = c.shape[0]
    if n < window:
        return full_like(close, np.nan)
    # c[:1] is the row-0 slice: shape (1,) for a Series, (1, n_symbols) for a
    # panel -- either way the shape np.diff's `prepend` needs to match c on
    # every axis but 0.
    prepend = c[:1]
    with np.errstate(invalid="ignore", over="ignore"):
        change = np.abs(c[window:] - c[: n - window])
        abs_diff = np.abs(np.diff(c, axis=0, prepend=prepend))
        volatility = np.cumsum(abs_diff, axis=0)
        vol_diff = volatility[window:] - volatility[: n - window]
        er = change / (vol_diff + 1e-12)
        fast_sc = 2.0 / 3.0
        slow_sc = 2.0 / 31.0
        smoothing = er * (fast_sc - slow_sc) + slow_sc
        smoothing_sq = smoothing * smoothing
        kama_arr = np.full_like(c, np.nan, dtype=float)
        kama_arr[window - 1] = c[window - 1]
        # Recursion is row-by-row but, for a panel, each column's recursion is
        # independent of the others -- the loop below updates every column of
        # row i from row i-1 in one vectorized step, not one Python call per
        # symbol.
        for i in range(window, n):
            kama_arr[i] = kama_arr[i - 1] + smoothing_sq[i - window] * (c[i] - kama_arr[i - 1])
    return wrap_like(kama_arr, close)


def causal_ema(series: Panel, *, span: int | None = None, alpha: float | None = None) -> Panel:
    """Strictly causal recursive EMA preserving ``NaN`` gaps without leakage.

    Exactly one of ``span`` (``>= 1``, ``alpha = 2 / (span + 1)``) or
    ``alpha`` (``0 < alpha <= 1``) must be provided. Initializes each
    column's state at its first finite value, updates
    ``state = alpha * x_t + (1 - alpha) * state`` on finite observations,
    carries ``state`` across ``NaN``/``inf`` gaps, and outputs ``NaN`` on
    non-finite rows (never filling missing bars with stale state).
    """
    require_series_or_dataframe(series, "series")
    if (span is None) == (alpha is None):
        raise ValueError("causal_ema: specify exactly one of 'span' or 'alpha'")
    if span is not None:
        if isinstance(span, bool) or not isinstance(span, int) or span < 1:
            raise ValueError(f"causal_ema: span must be an int >= 1, got {span!r}")
        a = 2.0 / (float(span) + 1.0)
    else:
        assert alpha is not None
        a = float(alpha)
        if not np.isfinite(a) or not (0.0 < a <= 1.0):
            raise ValueError(f"causal_ema: alpha must be in (0, 1], got {alpha!r}")

    arr = series.to_numpy(dtype=np.float64, copy=False)
    is_1d = arr.ndim == 1
    work = arr[:, None] if is_1d else arr
    n_rows, n_cols = work.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    one_m = 1.0 - a
    state = np.full(n_cols, np.nan, dtype=np.float64)
    for t in range(n_rows):
        row = work[t]
        valid = np.isfinite(row)
        init = valid & ~np.isfinite(state)
        upd = valid & np.isfinite(state)
        state = np.where(init, row, np.where(upd, a * row + one_m * state, state))
        out[t] = np.where(valid, state, np.nan)
    return wrap_like(out[:, 0] if is_1d else out, series)


def exp_wma(series: Panel, *, window: int, decay: float = 0.9) -> Panel:
    """NaN-tolerant exponentially decaying moving average (GTJA Alpha191 WMA).

    Weights the newest bar by ``1.0`` and the oldest bar by
    ``decay ** (window - 1)``, renormalizing over finite entries in each
    window. OOM-chunked across rows for wide panels.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    require_series_or_dataframe(series, "series")
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError(f"exp_wma: window must be an int >= 1, got {window!r}")
    decay_f = float(decay)
    if not np.isfinite(decay_f) or not (0.0 < decay_f <= 1.0):
        raise ValueError(f"exp_wma: decay must be in (0, 1], got {decay!r}")

    arr = series.to_numpy(dtype=np.float64, copy=False)
    is_1d = arr.ndim == 1
    work = arr[:, None] if is_1d else arr
    n_rows, n_cols = work.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < window or n_cols == 0:
        return wrap_like(out[:, 0] if is_1d else out, series)

    weights = decay_f ** np.arange(window - 1, -1, -1, dtype=np.float64)
    n_win = n_rows - window + 1
    # Cap temporary 3D window slice at ~64 MiB.
    bytes_per_row = max(1, n_cols * window * 8)
    step = max(1, (64 * 1024 * 1024) // bytes_per_row)
    with np.errstate(invalid="ignore", divide="ignore"):
        for s0 in range(0, n_win, step):
            s1 = min(s0 + step, n_win)
            win = sliding_window_view(work[s0 : s1 + window - 1], window, axis=0)
            valid = np.isfinite(win)
            w_eff = np.where(valid, weights[None, None, :], 0.0)
            w_sum = np.sum(w_eff, axis=2)
            num = np.sum(np.where(valid, win, 0.0) * w_eff, axis=2)
            out[s0 + window - 1 : s1 + window - 1] = np.where(w_sum > 0.0, num / w_sum, np.nan)
    return wrap_like(out[:, 0] if is_1d else out, series)
