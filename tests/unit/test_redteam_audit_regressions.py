"""Red-team audit regression tests covering numerical stability, PIT alignment,
3D chunking consistency, NAV/performance boundaries, determinism, and zero warnings.
"""

from __future__ import annotations

import importlib
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

from quant_core import (
    attribution,
    evaluation,
    execution,
    factors,
    indicators,
    portfolio,
    risk,
    signals,
    timeseries,
)


# ---------------------------------------------------------------------------
# 1. Empty-input (N=0) IndexError crashes
# ---------------------------------------------------------------------------
def test_days_from_last_change_empty_series_and_frame() -> None:
    empty_s = pd.Series([], dtype=float)
    out_s = factors.days_from_last_change(empty_s)
    assert isinstance(out_s, pd.Series)
    assert len(out_s) == 0

    empty_df = pd.DataFrame(columns=["A", "B"], dtype=float)
    out_df = factors.days_from_last_change(empty_df)
    assert isinstance(out_df, pd.DataFrame)
    assert out_df.shape == (0, 2)


def test_humpdecay_empty_series_and_frame() -> None:
    empty_s = pd.Series([], dtype=float)
    out_s = factors.humpdecay(empty_s)
    assert isinstance(out_s, pd.Series)
    assert len(out_s) == 0

    empty_df = pd.DataFrame(columns=["A", "B"], dtype=float)
    out_df = factors.humpdecay(empty_df)
    assert isinstance(out_df, pd.DataFrame)
    assert out_df.shape == (0, 2)


def test_obv_empty_series_and_frame() -> None:
    empty_s = pd.Series([], dtype=float)
    out_s = indicators.obv(empty_s, empty_s)
    assert isinstance(out_s, pd.Series)
    assert len(out_s) == 0

    empty_df = pd.DataFrame(columns=["A", "B"], dtype=float)
    out_df = indicators.obv(empty_df, empty_df)
    assert isinstance(out_df, pd.DataFrame)
    assert out_df.shape == (0, 2)


# ---------------------------------------------------------------------------
# 2. All-NaN / constant-series RuntimeWarnings & pandas FutureWarnings
# ---------------------------------------------------------------------------
def test_ts_skewness_and_kurtosis_all_nan_no_warning() -> None:
    nan_s = pd.Series([np.nan] * 10, dtype=float)
    nan_df = pd.DataFrame({"A": [np.nan] * 10, "B": np.arange(10, dtype=float)})
    assert factors.ts_skewness(nan_s, window=5).isna().all()
    assert factors.ts_kurtosis(nan_s, window=5).isna().all()
    assert factors.ts_skewness(nan_df, window=5)["A"].isna().all()
    assert factors.ts_kurtosis(nan_df, window=5)["A"].isna().all()


def test_bars_since_and_hold_signal_all_nan_no_future_warning() -> None:
    nan_s = pd.Series([np.nan] * 10, dtype=float)
    nan_df = pd.DataFrame({"A": [np.nan] * 10, "B": [0.0, 1.0] * 5})
    assert (indicators.bars_since(nan_s) == 10.0).all()
    assert (indicators.bars_since_count(nan_s) == 0.0).all()
    assert (indicators.bars_since(nan_df)["A"] == 10.0).all()
    assert (indicators.bars_since_count(nan_df)["A"] == 0.0).all()
    held = signals.hold_signal(nan_s, nan_s)
    assert not held.any()


def test_ic_decay_constant_series_no_warning() -> None:
    const_s = pd.Series([0.05] * 20, dtype=float)
    assert evaluation.ic_decay(const_s) == 0.0


def test_log_returns_nonpositive_prices_no_warning() -> None:
    prices = pd.Series([10.0, -5.0, 0.0, 12.0, 15.0])
    out = evaluation.log_returns(prices)
    assert np.isnan(out.iloc[1])
    assert np.isnan(out.iloc[2])
    assert np.isnan(out.iloc[3])
    assert np.isclose(out.iloc[4], np.log(15.0 / 12.0))


# ---------------------------------------------------------------------------
# 3. Performance / Benchmark / NAV extreme boundaries & duplicate index
# ---------------------------------------------------------------------------
def test_annualized_return_extreme_magnitude_and_wipeout_no_crash() -> None:
    huge = pd.Series([1e12] * 10, dtype=float)
    assert np.isinf(evaluation.annualized_return(huge, periods_per_year=252, method="geometric"))
    assert np.isfinite(evaluation.calmar_ratio(huge, periods_per_year=252)) or np.isinf(
        evaluation.calmar_ratio(huge, periods_per_year=252)
    )
    assert evaluation.sortino_ratio(huge, periods_per_year=252) == 0.0

    wipeout = pd.Series([-1.5, 0.1, 0.2], dtype=float)
    assert np.isnan(evaluation.annualized_return(wipeout, periods_per_year=252, method="geometric"))

    zero_cum = pd.Series([-1.0, 0.1, 0.2], dtype=float)
    assert evaluation.annualized_return(zero_cum, periods_per_year=252, method="geometric") == -1.0


def test_treynor_ratio_wipeout_no_warning() -> None:
    strat = pd.Series([-1.5, 0.1, 0.2, 0.05, 0.01])
    bench = pd.Series([-0.5, 0.05, 0.1, 0.02, 0.01])
    val = evaluation.treynor_ratio(
        strat, bench, periods_per_year=252, min_observations=3, risk_free=0.0
    )
    assert np.isnan(val)


def test_drawdown_series_duplicate_index_and_inf_rejection() -> None:
    idx_dup = pd.Index([0, 1, 1, 2, 3])
    nav = pd.Series([1.0, 0.8, 0.9, 1.0, 1.1], index=idx_dup)
    res = evaluation.drawdown_series(nav)
    assert np.isclose(res.max_drawdown, -0.2)
    assert res.recovery_periods == 2

    with pytest.raises(ValueError, match="inf"):
        evaluation.drawdown_series(pd.Series([1.0, np.inf, 0.9]))


def test_downside_deviation_single_downside_obs_returns_zero() -> None:
    s_one_down = pd.Series([0.01, 0.02, -0.01, 0.03, 0.02])
    assert evaluation.downside_deviation(s_one_down, periods_per_year=252) == 0.0

    with pytest.raises(ValueError, match="inf"):
        evaluation.downside_deviation(pd.Series([0.01, -np.inf, -0.02]), periods_per_year=252)


# ---------------------------------------------------------------------------
# 4. Inf rejection in evaluation & resampling & validation of bootstrap params
# ---------------------------------------------------------------------------
def test_ic_and_benchmark_and_significance_reject_inf() -> None:
    inf_s = pd.Series([0.05] * 20 + [np.inf])
    with pytest.raises(ValueError, match="inf"):
        evaluation.ic_mean(inf_s)
    with pytest.raises(ValueError, match="inf"):
        evaluation.ic_std(inf_s)
    with pytest.raises(ValueError, match="inf"):
        evaluation.ic_ir(inf_s)
    with pytest.raises(ValueError, match="inf"):
        evaluation.ic_decay(inf_s)
    with pytest.raises(ValueError, match="inf"):
        evaluation.ic_significance(inf_s)
    with pytest.raises(ValueError, match="inf"):
        evaluation.newey_west_tstat(inf_s)
    with pytest.raises(ValueError, match="inf"):
        evaluation.capture_ratios(inf_s, pd.Series([0.01] * 21))
    with pytest.raises(ValueError, match="inf"):
        evaluation.tail_ratio(inf_s)


def test_resampling_param_validation_and_inf_rejection() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="block_size"):
        evaluation.block_bootstrap_mean(np.ones(10), block_size=0, n_bootstrap=10, rng=rng)
    with pytest.raises(ValueError, match="n_bootstrap"):
        evaluation.block_bootstrap_mean(np.ones(10), block_size=2, n_bootstrap=0, rng=rng)
    with pytest.raises(ValueError, match="inf"):
        evaluation.block_bootstrap_mean(
            np.array([0.1, np.inf]), block_size=2, n_bootstrap=5, rng=rng
        )
    with pytest.raises(ValueError, match="inf"):
        evaluation.block_bootstrap_ic_test(pd.Series([0.05] * 15 + [np.inf]), rng=rng)
    with pytest.raises(ValueError, match="inf"):
        evaluation.permutation_test_mean(
            np.array([0.05] * 10 + [np.inf]), n_permutations=10, rng=rng
        )
    with pytest.raises(ValueError, match="n_permutations"):
        evaluation.permutation_test_mean(np.ones(10), n_permutations=0, rng=rng)


# ---------------------------------------------------------------------------
# 5. Portfolio / Risk / Execution / Attribution / Factors / Indicators / PIT
# ---------------------------------------------------------------------------
def test_historical_mean_return_rejects_empty_rows() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        portfolio.historical_mean_return(np.empty((0, 3)), periods_per_year=252)


def test_project_psd_rejects_non_finite() -> None:
    cov_nan = np.full((3, 3), np.nan)
    with pytest.raises(ValueError, match="finite"):
        risk.project_psd(cov_nan)
    cov_inf = np.array([[1.0, np.inf], [np.inf, 1.0]])
    with pytest.raises(ValueError, match="finite"):
        risk.project_psd(cov_inf)


def test_constant_correlation_shrinkage_boundaries_and_partial_zero_var() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        risk.constant_correlation_shrinkage(pd.DataFrame(columns=["A", "B"], dtype=float))
    with pytest.raises(ValueError, match="at least 2"):
        risk.constant_correlation_shrinkage(pd.DataFrame([[0.01, 0.02]], columns=["A", "B"]))
    with pytest.raises(ValueError, match="finite"):
        risk.constant_correlation_shrinkage(
            pd.DataFrame({"A": [0.01, np.inf, 0.02], "B": [0.01, 0.02, 0.03]})
        )
    # One zero-variance column alongside a non-zero variance column must not NaN-poison matrix
    df_one_zero = pd.DataFrame({"A": [0.0] * 10, "B": np.linspace(0.01, 0.1, 10)})
    shrunk, shrink = risk.constant_correlation_shrinkage(df_one_zero)
    assert np.isfinite(shrunk).all()
    assert 0.0 <= shrink <= 1.0


def test_trading_days_since_first_seen_empty_and_missing_rejected() -> None:
    empty = timeseries.trading_days_since_first_seen(
        pd.Series([], dtype="datetime64[ns]"), pd.Series([], dtype=object)
    )
    assert len(empty) == 0
    with pytest.raises(ValueError, match="missing"):
        timeseries.trading_days_since_first_seen(
            pd.Series([pd.Timestamp("2024-01-01"), pd.NaT]), pd.Series(["A", "A"])
        )
    with pytest.raises(ValueError, match="missing"):
        timeseries.trading_days_since_first_seen(pd.Series([1.0, np.nan]), pd.Series(["A", "A"]))


def test_vector_neut_inf_does_not_poison_series() -> None:
    y = pd.Series([1.0, 2.0, 3.0, 4.0, np.inf, 6.0])
    x = pd.Series([1.0, 2.0, 1.5, 3.0, 2.0, 5.0])
    res = factors.vector_neut(y, x)
    assert np.isfinite(res.drop(index=4)).all()


def test_cci_and_sar_and_zscore_and_pasteurize_inf_no_warning() -> None:
    vals = np.linspace(1.0, 20.0, 20)
    vals[5] = np.inf
    vals[12] = -np.inf
    s = pd.Series(vals)
    indicators.cci(s + 1.0, s - 1.0, s, window=5)
    indicators.sar(s + 1.0, s - 1.0)
    factors.pasteurize(s)
    df = pd.DataFrame({"A": vals, "B": np.linspace(1.0, 20.0, 20)})
    factors.cross_zscore(df)
    factors.group_zscore(s, group=pd.Series(["G1"] * 10 + ["G2"] * 10))


def test_estimate_capacity_accepts_series_without_future_warning() -> None:
    aums = pd.Series([1e6, 5e6, 1e7], index=["s1", "s2", "s3"])
    sharpes = pd.Series([2.0, 1.6, 1.0], index=["s1", "s2", "s3"])
    cap = execution.estimate_capacity(2.0, aums, sharpes, max_decay_pct=0.30)
    assert cap is not None
    assert np.isclose(cap, 8_333_333.333333332)


def test_brinson_attribution_rejects_inf() -> None:
    pw = np.array([[0.5, np.inf]])
    bw = np.array([[0.5, 0.5]])
    pr = np.array([[0.01, 0.02]])
    br = np.array([[0.01, 0.01]])
    with pytest.raises(ValueError, match="inf"):
        attribution.brinson_attribution(pw, bw, pr, br)


# ---------------------------------------------------------------------------
# 6. 3D Chunking parity & Statelessness / Lazy optional dependency smoke
# ---------------------------------------------------------------------------
def test_3d_chunking_boundary_parity_with_nan_blocks() -> None:
    rng = np.random.default_rng(2026)
    # n_cols=2000, window=50 => chunk step=40; test <step, ==step, step+1, 2*step
    for n_rows in (39, 40, 41, 80):
        arr = rng.normal(size=(n_rows, 2000))
        arr[10:20, :500] = np.nan
        df = pd.DataFrame(arr)
        r_full = indicators.ts_rank(df, window=50)
        l_full = factors.last_diff_value(df, window=50)
        c_full = indicators.cci(df + 1.0, df - 1.0, df, window=50)
        for col in (0, 250, 1999):
            np.testing.assert_allclose(
                r_full[col].to_numpy(),
                indicators.ts_rank(df[col], window=50).to_numpy(),
                equal_nan=True,
            )
            np.testing.assert_allclose(
                l_full[col].to_numpy(),
                factors.last_diff_value(df[col], window=50).to_numpy(),
                equal_nan=True,
            )
            np.testing.assert_allclose(
                c_full[col].to_numpy(),
                indicators.cci(df[col] + 1.0, df[col] - 1.0, df[col], window=50).to_numpy(),
                equal_nan=True,
            )


def test_no_global_np_random_pollution_and_lazy_cvxpy() -> None:
    np.random.seed(999)  # noqa: NPY002
    state_before = np.random.get_state()  # noqa: NPY002
    ic = pd.Series(np.linspace(0.01, 0.1, 25))
    r1 = evaluation.block_bootstrap_ic_test(
        ic, block_size=4, n_bootstrap=100, rng=np.random.default_rng(42)
    )
    r2 = evaluation.block_bootstrap_ic_test(
        ic, block_size=4, n_bootstrap=100, rng=np.random.default_rng(42)
    )
    assert r1 == r2
    state_after = np.random.get_state()  # noqa: NPY002
    assert state_before[0] == state_after[0]
    assert np.array_equal(state_before[1], state_after[1])
    assert state_before[2:] == state_after[2:]

    class _BlockCvxpy:
        def find_spec(self, fullname: str, path: object, target: object = None) -> None:
            if fullname == "cvxpy" or fullname.startswith("cvxpy."):
                raise ImportError("cvxpy blocked")
            return None

    blocker = _BlockCvxpy()
    sys.meta_path.insert(0, blocker)
    try:
        for sub in (
            "attribution",
            "backtest",
            "evaluation",
            "execution",
            "factors",
            "indicators",
            "market_rules",
            "portfolio",
            "risk",
            "signals",
            "timeseries",
        ):
            importlib.import_module(f"quant_core.{sub}")
    finally:
        sys.meta_path.remove(blocker)


def test_bars_since_and_hold_signal_handle_nullable_pd_na_and_all_nan_no_warning() -> None:
    bool_na = pd.Series([True, pd.NA, False, pd.NA, True], dtype="boolean")
    int_na = pd.Series([1, pd.NA, 0, 1, 1], dtype="Int64")
    all_nan = pd.Series([np.nan, np.nan, np.nan], dtype=float)
    df_na = pd.DataFrame({"a": bool_na, "b": int_na})

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        assert indicators.bars_since(bool_na).tolist() == [0.0, 1.0, 2.0, 3.0, 0.0]
        assert indicators.bars_since_count(bool_na).tolist() == [1.0, 0.0, 0.0, 0.0, 1.0]
        assert indicators.bars_since(int_na).tolist() == [0.0, 1.0, 2.0, 0.0, 0.0]
        assert indicators.bars_since_count(int_na).tolist() == [1.0, 0.0, 0.0, 1.0, 2.0]
        assert indicators.bars_since(all_nan).tolist() == [3.0, 3.0, 3.0]
        assert indicators.bars_since_count(all_nan).tolist() == [0.0, 0.0, 0.0]
        assert indicators.bars_since(df_na)["a"].tolist() == [0.0, 1.0, 2.0, 3.0, 0.0]
        assert signals.hold_signal(
            bool_na, exits=pd.Series([False, False, True, pd.NA, False], dtype="boolean")
        ).tolist() == [
            True,
            True,
            False,
            False,
            True,
        ]
        assert signals.hold_signal(all_nan).tolist() == [False, False, False]


def test_vector_neut_requires_same_index_and_uses_finite_mean_on_zero_norm() -> None:
    y = pd.Series([1.0, 3.0, np.inf], index=["a", "b", "c"])
    x_zero = pd.Series([0.0, 0.0, 0.0], index=["a", "b", "c"])
    res = factors.vector_neut(y, x_zero)
    assert np.isclose(res.loc["a"], -1.0)
    assert np.isclose(res.loc["b"], 1.0)
    assert np.isinf(res.loc["c"])

    from quant_core.exceptions import AlignmentError

    x_misaligned = pd.Series([1.0, 2.0, 3.0], index=["b", "a", "c"])
    with pytest.raises(AlignmentError, match="different indices"):
        factors.vector_neut(y, x_misaligned)


# ---------------------------------------------------------------------------
# Round 2 Red-Team Audit Regressions
# ---------------------------------------------------------------------------


def test_ts_argmax_argmin_return_nan_on_all_nan_windows() -> None:
    all_nan = pd.Series([np.nan] * 8)
    assert indicators.ts_argmax(all_nan, window=4).isna().all()
    assert indicators.ts_argmin(all_nan, window=4).isna().all()

    df_mixed = pd.DataFrame(
        {
            "nan_col": [np.nan] * 6,
            "gap_col": [1.0, np.nan, np.nan, np.nan, np.nan, 5.0],
        }
    )
    res_max = indicators.ts_argmax(df_mixed, window=3)
    res_min = indicators.ts_argmin(df_mixed, window=3)
    assert res_max["nan_col"].isna().all()
    assert res_min["nan_col"].isna().all()
    # Window [2:5] = [nan, nan, nan] -> index 4 must be NaN; index 5 has [nan, nan, 5.0] -> valid
    assert np.isnan(res_max["gap_col"].iloc[3])
    assert np.isnan(res_max["gap_col"].iloc[4])
    assert np.isnan(res_min["gap_col"].iloc[3])
    assert np.isnan(res_min["gap_col"].iloc[4])


def test_kama_obv_dma_handle_inf_without_runtime_warning() -> None:
    idx = pd.date_range("2024-01-01", periods=10, freq="B")
    s_inf = pd.Series([1.0, np.inf, 2.0, -np.inf, 3.0, 4.0, np.inf, 5.0, 6.0, 7.0], index=idx)
    vol_inf = pd.Series(
        [100.0, np.inf, 200.0, 50.0, np.inf, 10.0, 20.0, 30.0, 40.0, 50.0], index=idx
    )
    alpha_s = pd.Series([0.2, 0.5, 0.3, 0.4, 0.5, 0.2, 0.1, 0.5, 0.5, 0.5], index=idx)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _ = indicators.kama(s_inf, window=3)
        _ = indicators.obv(s_inf, vol_inf)
        _ = indicators.dma(s_inf, alpha=alpha_s)


def test_ts_regression_large_offset_no_rank_warning_and_accurate() -> None:
    rng = np.random.default_rng(7)
    dx = rng.normal(0.0, 1.0, 25)
    x = pd.Series(1e12 + dx)
    y = pd.Series(1e12 + 2.5 * dx + 0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        if hasattr(np, "exceptions") and hasattr(np.exceptions, "RankWarning"):
            warnings.simplefilter("error", np.exceptions.RankWarning)
        slope = factors.ts_regression(y, x, window=10, rettype=1)
        r2 = factors.ts_regression(y, x, window=10, rettype=3)
    assert np.isclose(slope.iloc[-1], 2.5, rtol=1e-4)
    assert np.isclose(r2.iloc[-1], 1.0, atol=1e-6)


def test_alpha_beta_and_treynor_no_overflow_and_no_complex() -> None:
    idx = pd.date_range("2024-01-01", periods=20, freq="B")
    huge = pd.Series(1e12 + np.linspace(0, 1.0, 20), index=idx)
    bench = pd.Series(np.linspace(-0.01, 0.01, 20), index=idx)
    a, b = evaluation.alpha_beta(
        huge, bench, periods_per_year=252.0, min_observations=5, risk_free=0.0
    )
    assert isinstance(a, float) and np.isinf(a) and a > 0
    assert isinstance(b, float)
    tr = evaluation.treynor_ratio(
        huge, bench, periods_per_year=252.0, min_observations=5, risk_free=0.0
    )
    assert isinstance(tr, float)

    # alpha_daily <= -1.0 with fractional periods_per_year must never return complex
    s_neg = pd.Series([-1.5] * 10, index=idx[:10])
    b_zero = pd.Series([0.0] * 10, index=idx[:10])
    a_neg, _ = evaluation.alpha_beta(
        s_neg, b_zero, periods_per_year=252.5, min_observations=5, risk_free=0.0
    )
    assert isinstance(a_neg, float) and np.isnan(a_neg)


def test_cumulative_nav_and_backtest_weights_large_returns_no_overflow_warning() -> None:
    from quant_core import backtest

    idx = pd.date_range("2024-01-01", periods=20, freq="B")
    huge_s = pd.Series(1e20, index=idx)
    w = pd.DataFrame(0.5, index=idx, columns=["A", "B"])
    r = pd.DataFrame(1e20, index=idx, columns=["A", "B"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        nav = evaluation.cumulative_nav(huge_s)
        res = backtest.backtest_weights(w, r)
    assert np.isinf(nav.iloc[-1])
    assert np.isinf(res.nav.iloc[-1])


def test_cross_sectional_ic_pearson_inf_no_runtime_warning() -> None:
    idx = pd.date_range("2024-01-01", periods=5, freq="B")
    f = pd.DataFrame(
        [
            [1.0, 2.0, np.inf, 4.0],
            [1.0, 2.0, 3.0, 4.0],
            [np.inf, -np.inf, 1.0, 2.0],
            [1, 2, 3, 4],
            [4, 3, 2, 1],
        ],
        index=idx,
        columns=["A", "B", "C", "D"],
        dtype=float,
    )
    r = pd.DataFrame(
        [[1.0, 2.0, 3.0, 4.0]] * 5,
        index=idx,
        columns=["A", "B", "C", "D"],
        dtype=float,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        ic = evaluation.cross_sectional_ic(f, r, method="pearson", min_observations=3)
    assert np.isnan(ic.iloc[0])
    assert np.isclose(ic.iloc[1], 1.0)
    assert np.isnan(ic.iloc[2])


def test_stats_t_sf_nan_and_extreme_values() -> None:
    from quant_core.evaluation import _stats

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert np.isnan(_stats.t_sf(np.nan, df=10.0))
        assert _stats.t_sf(1e300, df=10.0) == 0.0
        assert _stats.t_sf(-1e300, df=10.0) == 1.0
        assert _stats.t_sf(np.inf, df=10.0) == 0.0
        assert _stats.t_sf(-np.inf, df=10.0) == 1.0


def test_risk_tracking_error_rejects_inf() -> None:
    w = np.array([0.5, 0.5])
    b = np.array([0.4, 0.6])
    cov_inf = np.array([[0.01, np.inf], [0.0, 0.01]])
    with pytest.raises(ValueError, match="must not contain inf"):
        risk.tracking_error(w, b, cov_inf)
    with pytest.raises(ValueError, match="must not contain inf"):
        risk.tracking_error(np.array([np.inf, 0.5]), b, np.eye(2) * 0.01)


def test_nullable_float64_dataframe_pd_na_panel_and_backtest() -> None:
    from quant_core import backtest

    idx = pd.date_range("2024-01-01", periods=12, freq="B")
    df = pd.DataFrame(
        {
            "A": [10.0, pd.NA, 12.0, 11.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0],
            "B": [20.0] * 12,
        },
        index=idx,
        dtype="Float64",
    )
    vol = pd.DataFrame(
        {"A": [100.0, pd.NA] + [100.0] * 10, "B": [200.0] * 12}, index=idx, dtype="Float64"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        tr = indicators.atr(df + 1.0, df - 1.0, df, window=3)
        adx_val, _, _ = indicators.adx(df + 1.0, df - 1.0, df, window=3)
        obv_val = indicators.obv(df, vol)
        fi_val = indicators.force_index(df, vol)
    assert tr.shape == df.shape
    assert adx_val.shape == df.shape
    assert obv_val.shape == df.shape
    assert fi_val.shape == df.shape

    w = pd.DataFrame({"A": [0.5] * 5, "B": [0.5] * 5}, index=idx[:5], dtype="Float64")
    r = pd.DataFrame({"A": [0.01] * 5, "B": [0.02] * 5}, index=idx[:5], dtype="Float64")
    bt = backtest.backtest_weights(w, r)
    assert len(bt.net_returns) == 5


def test_mask_before_disclosure_rejects_misaligned_indices() -> None:
    from quant_core import timeseries
    from quant_core.exceptions import AlignmentError

    idx = pd.date_range("2024-01-01", periods=4, freq="B")
    frame = pd.DataFrame({"factor": [1.0, 2.0, 3.0, 4.0]}, index=idx)
    as_of = pd.Series(idx, index=idx)
    disc_misaligned = pd.Series(idx, index=idx[::-1])
    with pytest.raises(AlignmentError):
        timeseries.mask_before_disclosure(
            frame, ["factor"], as_of=as_of, disclosure_date=disc_misaligned
        )
    with pytest.raises(AlignmentError):
        timeseries.mask_before_disclosure(
            frame,
            ["factor"],
            as_of=as_of.reset_index(drop=True),
            disclosure_date=as_of.reset_index(drop=True),
        )


def test_benchmark_as_returns_handles_leading_pd_na() -> None:
    idx = pd.date_range("2024-01-01", periods=10, freq="B")
    s = pd.Series(
        [pd.NA, 0.01, -0.02, 0.03, 0.01, -0.01, 0.02, 0.01, -0.01, 0.02], index=idx, dtype="Float64"
    )
    b = pd.Series(
        [pd.NA, 0.005, -0.01, 0.02, 0.005, -0.005, 0.01, 0.005, -0.005, 0.01],
        index=idx,
        dtype="Float64",
    )
    a, beta = evaluation.alpha_beta(s, b, periods_per_year=252.0, min_observations=5, risk_free=0.0)
    assert np.isfinite(a) and np.isfinite(beta)
    tr = evaluation.treynor_ratio(s, b, periods_per_year=252.0, min_observations=5, risk_free=0.0)
    assert np.isfinite(tr)


# ---------------------------------------------------------------------------
# Round 3 Red-Team Audit Regressions
# ---------------------------------------------------------------------------


def test_risk_free_at_or_below_minus_one_raises_value_error() -> None:
    from quant_core.evaluation import _rates

    idx = pd.date_range("2024-01-01", periods=10, freq="B")
    r = pd.Series(np.linspace(-0.01, 0.02, 10), index=idx)
    with pytest.raises(ValueError, match="risk_free"):
        _rates.annual_risk_free_to_period_rate(-1.0, periods_per_year=252.5)
    with pytest.raises(ValueError, match="risk_free"):
        _rates.annual_risk_free_to_period_rate(-1.5, periods_per_year=252.5)
    with pytest.raises(ValueError, match="risk_free"):
        evaluation.sharpe_ratio(r, periods_per_year=252.5, risk_free=-1.5)
    with pytest.raises(ValueError, match="risk_free"):
        evaluation.sortino_ratio(r, periods_per_year=252.5, risk_free=-1.5)
    with pytest.raises(ValueError, match="risk_free"):
        evaluation.alpha_beta(r, r, periods_per_year=252.5, min_observations=5, risk_free=-1.5)
    with pytest.raises(ValueError, match="risk_free"):
        evaluation.treynor_ratio(r, r, periods_per_year=252.5, min_observations=5, risk_free=-1.5)


def test_ts_backfill_window_one_is_noop_and_nonpositive_raises() -> None:
    s = pd.Series([1.0, np.nan, 3.0, np.nan])
    res = factors.ts_backfill(s, window=1)
    pd.testing.assert_series_equal(res, s)
    assert res is not s
    with pytest.raises(ValueError):
        factors.ts_backfill(s, window=0)
    with pytest.raises(ValueError):
        factors.ts_backfill(s, window=-2)


def test_indicators_and_factors_reject_nonpositive_window() -> None:
    s = pd.Series(np.linspace(10.0, 20.0, 10))
    for fn in [
        indicators.roc,
        indicators.momentum,
        indicators.kama,
        indicators.rsi,
        indicators.ts_rank,
        indicators.ts_slope,
        indicators.ts_std,
        indicators.ts_sum,
        indicators.qlib_ols_slope,
        indicators.qlib_ols_rsquare,
        indicators.qlib_ols_resi,
        factors.ts_ir,
        factors.last_diff_value,
    ]:
        with pytest.raises(ValueError):
            fn(s, window=0)
        with pytest.raises(ValueError):
            fn(s, window=-3)


def test_ddof_rejects_negative_in_volatility_and_ic_std() -> None:
    r = pd.Series([0.01, -0.02, 0.03, 0.01, -0.01])
    with pytest.raises(ValueError, match="ddof"):
        evaluation.annualized_volatility(r, periods_per_year=252.0, ddof=-1)
    with pytest.raises(ValueError, match="ddof"):
        evaluation.ic_std(r, ddof=-1)


def test_shrinkage_estimators_huge_returns_no_runtime_warning() -> None:
    idx = pd.date_range("2024-01-01", periods=15, freq="B")
    rng = np.random.default_rng(1)
    huge = pd.DataFrame(
        np.ones((15, 3)) * 1e100 + rng.normal(0.0, 1e90, (15, 3)),
        index=idx,
        columns=["A", "B", "C"],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        cov_lw, alpha_lw = risk.ledoit_wolf_shrinkage(huge)
        cov_cc, alpha_cc = risk.constant_correlation_shrinkage(huge)
    assert cov_lw.shape == (3, 3) and 0.0 <= alpha_lw <= 1.0
    assert cov_cc.shape == (3, 3) and 0.0 <= alpha_cc <= 1.0


def test_portfolio_optimization_wraps_cvxpy_solver_error_as_numerical_error() -> None:
    pytest.importorskip("cvxpy")
    from quant_core import portfolio
    from quant_core.exceptions import InfeasibleError, NumericalError

    cov_huge = np.eye(3) * 1e150
    mu = np.array([0.05, 0.03, 0.04])
    w_bench = np.array([1 / 3, 1 / 3, 1 / 3])
    for call in [
        lambda: portfolio.minimum_variance_weights(cov_huge),
        lambda: portfolio.mean_variance_weights(mu, cov_huge, risk_aversion=1.0),
        lambda: portfolio.maximum_sharpe_weights(mu, cov_huge),
        lambda: portfolio.tracking_error_weights(mu, cov_huge, w_bench, risk_aversion=1.0),
    ]:
        with pytest.raises((NumericalError, InfeasibleError)):
            call()


def test_rolling_indicators_factors_and_benchmark_reject_nonpositive_window() -> None:
    idx = pd.date_range("2024-01-01", periods=12, freq="B")
    o = pd.Series(np.linspace(10.0, 20.0, 12), index=idx)
    h = o + 2.0
    low = o - 1.0
    c = o + 0.5
    v = pd.Series(np.linspace(100.0, 200.0, 12), index=idx)
    r = pd.Series(
        [0.01, -0.02, 0.03, 0.01, -0.01, 0.02, -0.01, 0.01, 0.02, -0.02, 0.01, 0.01], index=idx
    )

    for bad_w in (0, -2):
        for call in [
            lambda w=bad_w: indicators.kdj(h, low, c, n=w),
            lambda w=bad_w: indicators.wr(h, low, c, window=w),
            lambda w=bad_w: indicators.cci(h, low, c, window=w),
            lambda w=bad_w: indicators.parkinson_volatility(
                h, low, window=w, periods_per_year=252.0
            ),
            lambda w=bad_w: indicators.garman_klass_volatility(
                o, h, low, c, window=w, periods_per_year=252.0
            ),
            lambda w=bad_w: indicators.rogers_satchell_volatility(
                o, h, low, c, window=w, periods_per_year=252.0
            ),
            lambda w=bad_w: indicators.vwma(c, v, window=w),
            lambda w=bad_w: indicators.mfi(h, low, c, v, window=w),
            lambda w=bad_w: indicators.cmf(h, low, c, v, window=w),
            lambda w=bad_w: factors.ts_regression(c, o, window=w, rettype=0),
            lambda w=bad_w: evaluation.rolling_beta(r, r, window=w),
            lambda w=bad_w: evaluation.ulcer_index(c, window=w),
        ]:
            with pytest.raises(ValueError):
                call()


# ---------------------------------------------------------------------------
# Round 4 Red-Team Audit Regressions
# ---------------------------------------------------------------------------


def test_backtest_weights_rejects_non_dataframe_with_type_error() -> None:
    from quant_core import backtest

    idx = pd.date_range("2024-01-01", periods=5, freq="B")
    w = pd.DataFrame({"A": 0.5, "B": 0.5}, index=idx)
    r_series = pd.Series([0.01, -0.01, 0.02, 0.0, 0.01], index=idx)
    with pytest.raises(TypeError):
        backtest.backtest_weights(w, r_series)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        backtest.backtest_weights(r_series, w)  # type: ignore[arg-type]


def test_drawdown_metrics_huge_returns_no_runtime_warning() -> None:
    idx = pd.date_range("2024-01-01", periods=10, freq="B")
    huge = pd.Series(np.full(10, 1e100), index=idx)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _ = evaluation.max_drawdown(huge)
        _ = evaluation.calmar_ratio(huge, periods_per_year=252.0)
        _ = evaluation.relative_drawdown(huge, huge)


def test_evaluation_scalar_parameter_guards() -> None:
    idx = pd.date_range("2024-01-01", periods=35, freq="B")
    rng = np.random.default_rng(7)
    r = pd.Series(rng.normal(0.001, 0.01, 35), index=idx)

    with pytest.raises(ValueError, match="percentile"):
        evaluation.tail_ratio(r, lower_percentile=95.0, upper_percentile=5.0)
    with pytest.raises(ValueError, match="max_lag"):
        evaluation.ic_decay(r, max_lag=0)
    with pytest.raises(ValueError, match="max_lag"):
        evaluation.ic_decay(r, max_lag=-2)
    with pytest.raises(ValueError, match="maxlags"):
        evaluation.newey_west_tstat(r, maxlags=-1)
    with pytest.raises(ValueError, match="oos_ratio"):
        evaluation.split_bootstrap_overfit_probability(r, oos_ratio=0.0, n_bootstrap=10, rng=rng)
    with pytest.raises(ValueError, match="oos_ratio"):
        evaluation.split_bootstrap_overfit_probability(r, oos_ratio=1.0, n_bootstrap=10, rng=rng)
    with pytest.raises(ValueError, match="n_bootstrap"):
        evaluation.split_bootstrap_overfit_probability(r, oos_ratio=0.3, n_bootstrap=0, rng=rng)


def test_factors_lookahead_and_scalar_parameter_guards() -> None:
    idx = pd.date_range("2024-01-01", periods=12, freq="B")
    s = pd.Series(np.linspace(10.0, 22.0, 12), index=idx)
    df = pd.DataFrame({"A": s, "B": s * 1.1, "C": s * 0.9}, index=idx)
    g = pd.Series(["G1", "G1", "G2"], index=["A", "B", "C"])

    with pytest.raises(ValueError, match="lag"):
        factors.ts_regression(s, s, window=5, lag=-2, rettype=0)
    with pytest.raises(ValueError, match="periods_per_year"):
        factors.year_over_year(s, periods_per_year=0)
    with pytest.raises(ValueError, match="periods_per_year"):
        factors.year_over_year(s, periods_per_year=-4)
    with pytest.raises(ValueError, match="n_buckets"):
        factors.bucket(s, n_buckets=0)
    with pytest.raises(ValueError, match="n_buckets"):
        factors.bucket(s, n_buckets=-2)
    with pytest.raises(ValueError, match="hump"):
        factors.humpdecay(s, hump=-0.1)
    with pytest.raises(ValueError, match="hump"):
        factors.humpdecay(s, hump=np.nan)
    with pytest.raises(ValueError, match="lower_q|upper_q"):
        factors.pasteurize(s, lower_q=0.9, upper_q=0.1)
    with pytest.raises(ValueError, match="ddof"):
        factors.cross_zscore(df, ddof=-1)
    with pytest.raises(ValueError, match="ddof"):
        factors.group_zscore(df.iloc[0], group=g, ddof=-1)
    with pytest.raises(ValueError, match="limits"):
        factors.winsorize(df, method="quantile", limits=(0.6, 0.6))
    with pytest.raises(ValueError, match="mad_n"):
        factors.winsorize(df, method="mad", mad_n=-1.0)


def test_indicators_and_risk_scalar_parameter_guards() -> None:
    idx = pd.date_range("2024-01-01", periods=12, freq="B")
    o = pd.Series(np.linspace(10.0, 20.0, 12), index=idx)
    h, low, c = o + 2.0, o - 1.0, o + 0.5

    with pytest.raises(ValueError):
        indicators.macd(c, fast=0, slow=26, signal=9)
    with pytest.raises(ValueError):
        indicators.macd(c, fast=12, slow=26, signal=0)
    with pytest.raises(ValueError):
        indicators.kdj(h, low, c, n=9, m1=0, m2=3)
    with pytest.raises(ValueError):
        indicators.kdj(h, low, c, n=9, m1=3, m2=0)
    with pytest.raises(ValueError):
        indicators.adx(h, low, c, window=0)
    with pytest.raises(ValueError):
        indicators.dmi(h, low, c, window=0)
    with pytest.raises(ValueError):
        indicators.sar(h, low, af_start=0.0)
    with pytest.raises(ValueError):
        indicators.sar(h, low, af_increment=-0.01)
    with pytest.raises(ValueError):
        indicators.sar(h, low, af_max=0.0)
    with pytest.raises(ValueError):
        indicators.ma_multi_align(c, windows=())
    with pytest.raises(ValueError):
        indicators.boll(c, window=5, num_std=-1.0)
    with pytest.raises(ValueError, match="ddof"):
        indicators.ts_std(c, window=5, ddof=-1)
    with pytest.raises(ValueError, match="skip"):
        indicators.ema_seeded(c, window=5, skip=-1)
    with pytest.raises(ValueError, match="skip"):
        indicators.wilder_mean_smooth(c, window=5, skip=-1)
    with pytest.raises(ValueError, match="skip"):
        indicators.wilder_sum_smooth(c, window=5, skip=-1)
    with pytest.raises(ValueError):
        risk.effective_sample_size(0, halflife=5.0)
    with pytest.raises(ValueError, match="floor"):
        risk.project_psd(np.eye(3), floor=-1.0)
