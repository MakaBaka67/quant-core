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
