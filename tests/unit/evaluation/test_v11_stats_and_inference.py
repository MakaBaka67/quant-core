"""Unit tests for quant-core v1.1.0 evaluation/stats/inference/performance/IC extensions."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quant_core.attribution.brinson import brinson_attribution
from quant_core.evaluation.benchmark import alpha_beta, downside_beta, tail_correlation
from quant_core.evaluation.ic import cross_sectional_quantile_groups, masked_cross_sectional_ic
from quant_core.evaluation.performance import (
    calmar_ratio,
    drawdown_series,
    lo_sharpe_inference,
    max_drawdown,
    sharpe_ratio,
    sortino_ratio,
)
from quant_core.evaluation.resampling import block_bootstrap_path_metrics, block_sign_flip_test
from quant_core.evaluation.significance import (
    benjamini_hochberg,
    benjamini_yekutieli,
    deflated_sharpe_ratio,
    newey_west_effective_sample_size,
    newey_west_ols,
    newey_west_tstat,
    newey_west_variance,
    single_series_cscv_pbo,
)
from quant_core.evaluation.stats import (
    normal_cdf,
    normal_ppf,
    student_t_two_sided_pvalue,
    t_cdf,
    t_sf,
)
from quant_core.exceptions import InsufficientData


def test_stats_nan_and_tail_precision() -> None:
    assert math.isnan(normal_cdf(float("nan")))
    assert math.isnan(normal_ppf(float("nan")))
    assert math.isnan(t_sf(float("nan"), df=10))
    assert math.isnan(t_cdf(float("nan"), df=10))
    assert math.isnan(student_t_two_sided_pvalue(float("nan"), df=10))
    assert student_t_two_sided_pvalue(float("inf"), df=10) == 0.0
    assert student_t_two_sided_pvalue(0.0, df=10) == pytest.approx(1.0)
    assert normal_cdf(-8.0) > 0.0  # erfc retains far-left-tail precision
    assert normal_cdf(0.0) == pytest.approx(0.5)
    assert normal_ppf(normal_cdf(1.5)) == pytest.approx(1.5, abs=1e-12)
    assert t_sf(2.5, df=1000) == pytest.approx(1.0 - float(t_cdf(2.5, df=1000)), abs=1e-12)
    with pytest.raises(ValueError):
        t_sf(1.0, df=0.0)
    with pytest.raises(ValueError):
        student_t_two_sided_pvalue(1.0, df=-2.0)


def test_newey_west_variance_and_ols_calendar_grid() -> None:
    rng = np.random.default_rng(42)
    y = rng.normal(0.02, 0.05, size=100)
    v = newey_west_variance(y, maxlags=4)
    t_stat_ref, p_ref = newey_west_tstat(pd.Series(y), maxlags=4)
    se = math.sqrt(v / len(y))
    assert np.mean(y) / se == pytest.approx(t_stat_ref, rel=1e-12)

    res0 = newey_west_ols(y, None, maxlags=4)
    assert res0.params[0] == pytest.approx(np.mean(y), rel=1e-12)
    assert res0.t_stats[0] == pytest.approx(t_stat_ref, rel=1e-12)
    assert res0.p_values[0] == pytest.approx(p_ref, rel=1e-12)

    # Calendar-grid valid_mask must keep gaps uncompressed.
    x = rng.normal(size=100)
    y2 = 0.01 + 1.5 * x + rng.normal(0.0, 0.02, size=100)
    mask = np.ones(100, dtype=bool)
    mask[40:55] = False
    res_cal = newey_west_ols(y2, x, maxlags=4, valid_mask=mask)
    assert res_cal.n_obs == 85
    assert np.isnan(res_cal.residuals[45])
    assert res_cal.params[1] == pytest.approx(1.5, abs=0.05)

    # Positive autocorrelation shrinks effective sample size.
    ar = np.zeros(200)
    eps = rng.normal(size=200)
    for t in range(1, 200):
        ar[t] = 0.7 * ar[t - 1] + eps[t]
    n_eff = newey_west_effective_sample_size(ar, maxlags=5)
    assert 5.0 <= n_eff < 200.0

    with pytest.raises(InsufficientData):
        newey_west_variance(np.array([1.0]))


def test_dsr_by_and_single_series_cscv_pbo() -> None:
    rng = np.random.default_rng(7)
    r = rng.normal(0.005, 0.02, size=120)
    z_raw, p_raw = deflated_sharpe_ratio(r, n_trials=20)
    z_nw, p_nw = deflated_sharpe_ratio(
        r, n_trials=20, effective_n_method="newey_west", moment_floor=0.50
    )
    assert np.isfinite(z_raw) and 0.0 <= p_raw <= 1.0
    assert np.isfinite(z_nw) and 0.0 <= p_nw <= 1.0

    pvals = np.array([0.001, 0.01, 0.04, 0.2, 0.8])
    bh = benjamini_hochberg(pvals, alpha=0.05)
    bh_more = benjamini_hochberg(pvals, alpha=0.05, total_trials=20)
    by = benjamini_yekutieli(pvals, alpha=0.05)
    assert np.all(bh_more["adjusted_p_values"] >= bh["adjusted_p_values"])
    assert np.all(by["adjusted_p_values"] >= bh["adjusted_p_values"])
    with pytest.raises(ValueError):
        benjamini_hochberg(pvals, total_trials=2)

    pos = rng.normal(0.01, 0.01, size=80)
    neg = rng.normal(-0.01, 0.01, size=80)
    assert single_series_cscv_pbo(pos, n_blocks=8) == 0.0
    assert single_series_cscv_pbo(neg, n_blocks=8) == 1.0


def test_resampling_block_sign_flip_and_path_bootstrap() -> None:
    rng = np.random.default_rng(10)
    r = rng.normal(0.003, 0.01, size=100)
    res_sf = block_sign_flip_test(
        r, block_size=10, n_permutations=200, rng=np.random.default_rng(1)
    )
    assert 1.0 / 201.0 <= res_sf["p_value"] <= 1.0  # type: ignore[operator]
    assert len(res_sf["null_distribution"]) == 200  # type: ignore[arg-type]

    for circular in (False, True):
        paths = block_bootstrap_path_metrics(
            r,
            block_size=10,
            n_bootstrap=100,
            periods_per_year=252,
            rng=np.random.default_rng(2),
            circular=circular,
            horizon=60,
        )
        assert paths["cagr"].shape == (100,)
        assert paths["sharpe"].shape == (100,)
        assert np.all(paths["max_drawdown"] <= 0.0)
        assert np.all(paths["max_drawdown"] >= -1.0)


def test_performance_and_benchmark_extensions() -> None:
    s = pd.Series([-0.10, 0.12, 0.01, 0.02, -0.03, 0.04, 0.01, -0.01])
    assert sharpe_ratio(s, periods_per_year=252, method="arithmetic", ddof=1) != pytest.approx(
        sharpe_ratio(s, periods_per_year=252, method="arithmetic", ddof=0)
    )
    assert max_drawdown(s) == pytest.approx(-0.10)  # default anchor_initial=True (c0bf96c)
    assert max_drawdown(s, anchor_initial=True) == pytest.approx(-0.10)
    assert max_drawdown(s, anchor_initial=False) != pytest.approx(-0.10)
    nav = (1.0 + s).cumprod()
    dd_anc = drawdown_series(nav, anchor_initial=True)
    assert dd_anc.max_drawdown == pytest.approx(-0.10)
    assert calmar_ratio(s, periods_per_year=252, anchor_initial=True) != 0.0
    srt_rms = sortino_ratio(s, periods_per_year=252, method="target_semideviation")
    assert np.isfinite(srt_rms)

    lo = lo_sharpe_inference(s, periods_per_year=252)
    assert lo["sharpe_annualized"] == pytest.approx(
        sharpe_ratio(s, periods_per_year=252, method="arithmetic", ddof=1), rel=1e-12
    )
    assert 0.0 <= lo["p_value"] <= 1.0

    rng = np.random.default_rng(99)
    b = pd.Series(rng.normal(0.0, 0.02, size=200))
    st = pd.Series(0.001 + 1.2 * b + rng.normal(0.0, 0.005, size=200))
    a_geo, beta_geo = alpha_beta(st, b, periods_per_year=252, min_observations=10, risk_free=0.0)
    a_ari, beta_ari = alpha_beta(
        st,
        b,
        periods_per_year=252,
        min_observations=10,
        risk_free=0.0,
        annualize_method="arithmetic",
    )
    assert beta_geo == pytest.approx(beta_ari)
    assert a_geo != pytest.approx(a_ari)
    assert downside_beta(st, b, threshold=0.0) == pytest.approx(1.2, abs=0.15)
    assert tail_correlation(st, b, quantile=0.15) > 0.5


def test_masked_ic_constant_guard_and_quantile_groups() -> None:
    # Constant + floating-point dust around 1e10 must return NaN (not fake ranks!).
    f = np.array(
        [
            [1e10, 1e10 + 1e-6, 1e10 - 1e-6, 1e10, 1e10 + 1e-6],
            [1.0, 2.0, 2.0, 4.0, 5.0],
        ]
    )
    r = np.array(
        [
            [0.01, 0.02, 0.03, 0.04, 0.05],
            [1.0, 2.0, 3.0, 4.0, 5.0],
        ]
    )
    ic = masked_cross_sectional_ic(f, r, method="rank", min_observations=3)
    assert np.isnan(ic[0])
    assert ic[1] > 0.9

    groups = cross_sectional_quantile_groups(f, n_groups=3)
    assert np.all(groups[0] == 0)
    assert set(groups[1].tolist()) == {1, 2, 3}
    # Tied elements (indices 1 and 2) must land in identical quantile group.
    assert groups[1, 1] == groups[1, 2]


def test_brinson_fachler_2d() -> None:
    pw = np.array([[0.6, 0.4]])
    bw = np.array([[0.5, 0.5]])
    pr = np.array([[0.04, 0.01]])
    br = np.array([[0.03, 0.01]])
    res_bf = brinson_attribution(pw, bw, pr, br, method="bf")
    assert (
        res_bf.allocation_return + res_bf.selection_return + res_bf.interaction_return
        == pytest.approx(res_bf.total_return, abs=1e-12)
    )
    rb = float(np.sum(bw * br))
    assert np.allclose(res_bf.allocation_by_group, ((pw - bw) * (br - rb)).mean(axis=0))


def test_t_cdf_left_tail_symmetry_precision() -> None:
    """t_cdf must avoid catastrophic cancellation in the far left tail."""
    # Reference values verified against scipy.stats.t.cdf(x, df).
    cases = [
        (-10.0, 120.0, 8.569720587680498e-18),
        (-8.0, 120.0, 4.416712831415013e-13),
        (-10.0, 30.0, 2.2876257041148048e-11),
        (-10.0, 12.0, 1.7906618438361874e-07),
    ]
    for x, df, expected in cases:
        got_scalar = float(t_cdf(x, df=df))
        assert got_scalar == pytest.approx(expected, rel=1e-12, abs=0.0)
        assert got_scalar == pytest.approx(float(t_sf(-x, df=df)), rel=1e-15, abs=0.0)

    xs = np.array([c[0] for c in cases] + [0.0, 10.0, np.nan, -np.inf, np.inf])
    got_arr = np.asarray(t_cdf(xs, df=120.0), dtype=float)
    assert got_arr[0] == pytest.approx(8.569720587680498e-18, rel=1e-12, abs=0.0)
    assert got_arr[4] == pytest.approx(0.5, abs=1e-15)
    assert got_arr[5] == pytest.approx(1.0, rel=1e-15)
    assert np.isnan(got_arr[6])
    assert got_arr[7] == 0.0
    assert got_arr[8] == 1.0
