"""Golden anchors for all new public functions introduced in quant-core v1.1.0."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core.evaluation.benchmark import downside_beta, tail_correlation
from quant_core.evaluation.ic import cross_sectional_quantile_groups, masked_cross_sectional_ic
from quant_core.evaluation.performance import lo_sharpe_inference
from quant_core.evaluation.resampling import block_bootstrap_path_metrics, block_sign_flip_test
from quant_core.evaluation.significance import (
    benjamini_yekutieli,
    newey_west_effective_sample_size,
    newey_west_ols,
    newey_west_variance,
    single_series_cscv_pbo,
)
from quant_core.evaluation.stats import student_t_two_sided_pvalue, t_sf
from quant_core.execution.cost import trade_fee
from quant_core.execution.sizing import round_tiered_lots
from quant_core.factors.cross_section import rank_gaussian, scale_l1
from quant_core.factors.neutralize import fwl_neutralize
from quant_core.indicators.moving import causal_ema, exp_wma
from quant_core.options.black_scholes import (
    black_scholes_greeks,
    black_scholes_price,
    implied_volatility,
)
from quant_core.portfolio.projection import project_capped_weights
from quant_core.risk.covariance import ledoit_wolf_correlation_shrinkage
from quant_core.signals.ranking import rank_buffer_selection
from tests.golden._harness import assert_golden

RTOL = 1e-9
ATOL = 1e-12


def test_golden_t_sf() -> None:
    xs = [-2.5, -1.0, 0.0, 1.0, 2.5]
    vals = [float(t_sf(x, df=12.0)) for x in xs]
    assert_golden("evaluation.t_sf_df12", {"xs": xs, "df": 12.0}, vals, rtol=RTOL, atol=ATOL)


def test_golden_student_t_two_sided_pvalue() -> None:
    xs = [0.5, 1.5, 2.2, 3.5]
    vals = [student_t_two_sided_pvalue(x, df=15.0) for x in xs]
    assert_golden(
        "evaluation.student_t_two_sided_pvalue", {"xs": xs, "df": 15.0}, vals, rtol=RTOL, atol=ATOL
    )


def test_golden_newey_west_variance() -> None:
    arr = np.random.default_rng(1101).normal(0.01, 0.04, size=80)
    val = newey_west_variance(arr, maxlags=4)
    assert_golden(
        "evaluation.newey_west_variance", {"seed": 1101, "maxlags": 4}, val, rtol=RTOL, atol=ATOL
    )


def test_golden_newey_west_effective_sample_size() -> None:
    rng = np.random.default_rng(1102)
    eps = rng.normal(size=100)
    arr = np.zeros(100)
    for t in range(1, 100):
        arr[t] = 0.5 * arr[t - 1] + eps[t]
    val = newey_west_effective_sample_size(arr, maxlags=5)
    assert_golden(
        "evaluation.newey_west_effective_sample_size",
        {"seed": 1102, "maxlags": 5},
        val,
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_newey_west_ols() -> None:
    rng = np.random.default_rng(1103)
    x = rng.normal(size=(80, 2))
    y = 0.01 + 0.8 * x[:, 0] - 0.3 * x[:, 1] + rng.normal(0.0, 0.1, size=80)
    res = newey_west_ols(y, x, maxlags=3)
    assert_golden(
        "evaluation.newey_west_ols",
        {"seed": 1103, "maxlags": 3},
        [
            *[float(v) for v in res.params],  # type: ignore[attr-defined]
            *[float(v) for v in res.std_errors],  # type: ignore[attr-defined]
            *[float(v) for v in res.p_values],  # type: ignore[attr-defined]
            float(res.r_squared),
        ],
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_single_series_cscv_pbo() -> None:
    arr = np.random.default_rng(1104).normal(0.002, 0.02, size=80)
    val = single_series_cscv_pbo(arr, n_blocks=8)
    assert_golden(
        "evaluation.single_series_cscv_pbo",
        {"seed": 1104, "n_blocks": 8},
        val,
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_benjamini_yekutieli() -> None:
    p = np.random.default_rng(1105).uniform(0.0, 1.0, size=15)
    res = benjamini_yekutieli(p, alpha=0.1)
    assert_golden(
        "evaluation.benjamini_yekutieli",
        {"seed": 1105, "alpha": 0.1},
        res["adjusted_p_values"].tolist(),  # type: ignore[union-attr]
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_block_sign_flip_test() -> None:
    arr = np.random.default_rng(1106).normal(0.003, 0.02, size=80)
    res = block_sign_flip_test(
        arr, block_size=10, n_permutations=100, rng=np.random.default_rng(21)
    )
    assert_golden(
        "evaluation.block_sign_flip_test",
        {"seed": 1106, "rng": 21},
        [float(res["observed"]), float(res["p_value"])],  # type: ignore[arg-type]
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_block_bootstrap_path_metrics() -> None:
    arr = np.random.default_rng(1107).normal(0.001, 0.015, size=100)
    res = block_bootstrap_path_metrics(
        arr,
        block_size=10,
        n_bootstrap=80,
        periods_per_year=252,
        rng=np.random.default_rng(22),
        circular=True,
    )
    assert_golden(
        "evaluation.block_bootstrap_path_metrics",
        {"seed": 1107, "rng": 22},
        [
            float(np.median(res["cagr"])),
            float(np.median(res["sharpe"])),
            float(np.quantile(res["max_drawdown"], 0.05)),
        ],
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_lo_sharpe_inference() -> None:
    arr = np.random.default_rng(1108).normal(0.001, 0.015, size=120)
    res = lo_sharpe_inference(arr, periods_per_year=252, maxlags=4)
    assert_golden(
        "evaluation.lo_sharpe_inference",
        {"seed": 1108, "maxlags": 4},
        [res["sharpe_annualized"], res["se_annualized"], res["t_stat"], res["p_value"]],
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_downside_beta() -> None:
    rng = np.random.default_rng(1109)
    b = pd.Series(rng.normal(0.0, 0.02, size=150))
    s = pd.Series(0.001 + 1.15 * b + rng.normal(0.0, 0.01, size=150))
    val = downside_beta(s, b, threshold=0.0, min_observations=5)
    assert_golden("evaluation.downside_beta", {"seed": 1109}, val, rtol=RTOL, atol=ATOL)


def test_golden_tail_correlation() -> None:
    rng = np.random.default_rng(1110)
    b = pd.Series(rng.normal(0.0, 0.02, size=150))
    s = pd.Series(0.8 * b + rng.normal(0.0, 0.01, size=150))
    val = tail_correlation(s, b, quantile=0.15, min_observations=5)
    assert_golden("evaluation.tail_correlation", {"seed": 1110}, val, rtol=RTOL, atol=ATOL)


def test_golden_masked_cross_sectional_ic() -> None:
    rng = np.random.default_rng(1111)
    f = rng.normal(size=(5, 20))
    r = rng.normal(size=(5, 20))
    f[0, 1] = f[0, 0]
    res = masked_cross_sectional_ic(f, r, method="rank", min_observations=5)
    assert_golden(
        "evaluation.masked_cross_sectional_ic", {"seed": 1111}, res.tolist(), rtol=RTOL, atol=ATOL
    )


def test_golden_cross_sectional_quantile_groups() -> None:
    rng = np.random.default_rng(1112)
    f = rng.normal(size=(3, 12))
    res = cross_sectional_quantile_groups(f, n_groups=4)
    assert_golden(
        "evaluation.cross_sectional_quantile_groups",
        {"seed": 1112},
        [int(v) for v in res.ravel()],
        rtol=0.0,
        atol=0.0,
    )


def test_golden_project_capped_weights() -> None:
    w = np.array([0.45, 0.25, 0.15, 0.10, 0.05])
    ind = np.array(["A", "A", "B", "B", "C"])
    out = project_capped_weights(
        w, upper_bounds=0.30, group_caps=[(ind, 0.50)], target_sum=1.0, redistribute=True
    )
    assert_golden(
        "portfolio.project_capped_weights",
        {"w": w.tolist(), "ub": 0.30, "ind_cap": 0.50},
        out.tolist(),
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_rank_buffer_selection() -> None:
    scores = pd.Series({"A": 5.0, "B": 4.2, "C": 3.8, "D": 3.1, "E": 2.4})
    groups = pd.Series({"A": "G1", "B": "G1", "C": "G2", "D": "G2", "E": "G3"})
    sel = rank_buffer_selection(
        scores, incumbents=["D"], top_k=3, buffer_rank=4, group_labels=groups, max_per_group=1
    )
    # Freeze as integer indices into sorted symbol universe.
    univ = ["A", "B", "C", "D", "E"]
    assert_golden(
        "signals.rank_buffer_selection",
        {"scores": scores.to_dict(), "inc": ["D"]},
        [univ.index(str(s)) for s in sel],
        rtol=0.0,
        atol=0.0,
    )


def test_golden_ledoit_wolf_correlation_shrinkage() -> None:
    x = np.random.default_rng(1113).normal(size=(20, 6))
    mat, delta = ledoit_wolf_correlation_shrinkage(x)
    assert_golden(
        "risk.ledoit_wolf_correlation_shrinkage",
        {"seed": 1113},
        [delta, float(mat[0, 1]), float(mat[1, 2]), float(mat[2, 5])],
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_fwl_neutralize() -> None:
    rng = np.random.default_rng(1114)
    dates = pd.date_range("2025-01-01", periods=3, freq="D")
    syms = [f"S{i:02d}" for i in range(15)]
    panel = pd.DataFrame(rng.normal(size=(3, 15)), index=dates, columns=syms)
    style = pd.DataFrame(rng.normal(size=(3, 15)), index=dates, columns=syms)
    ind = pd.Series(["I0"] * 5 + ["I1"] * 5 + ["I2"] * 5, index=syms)
    out = fwl_neutralize(panel, industry=ind, style_controls=[style], min_cross_section=8)
    assert_golden("factors.fwl_neutralize", {"seed": 1114}, out, rtol=RTOL, atol=ATOL)


def test_golden_rank_gaussian() -> None:
    rng = np.random.default_rng(1115)
    df = pd.DataFrame(rng.normal(size=(4, 8)))
    out = rank_gaussian(df)
    assert_golden("factors.rank_gaussian", {"seed": 1115}, out, rtol=RTOL, atol=ATOL)


def test_golden_scale_l1() -> None:
    df = pd.DataFrame([[1.0, -3.0, 2.0, -2.0], [0.5, 1.5, -1.0, 1.0]])
    out = scale_l1(df, target=1.0)
    assert_golden("factors.scale_l1", {"shape": [2, 4]}, out, rtol=RTOL, atol=ATOL)


def test_golden_causal_ema() -> None:
    s = pd.Series([np.nan, 10.0, 12.0, np.nan, 15.0, 14.0, 18.0])
    out = causal_ema(s, span=4)
    assert_golden("indicators.causal_ema", {"span": 4}, out, rtol=RTOL, atol=ATOL)


def test_golden_exp_wma() -> None:
    s = pd.Series([1.0, 3.0, 2.0, np.nan, 5.0, 7.0, 6.0])
    out = exp_wma(s, window=4, decay=0.9)
    assert_golden("indicators.exp_wma", {"window": 4, "decay": 0.9}, out, rtol=RTOL, atol=ATOL)


def test_golden_round_tiered_lots() -> None:
    q = np.array([150.0, 255.7, -301.2, 99.0])
    out = round_tiered_lots(
        q, min_lots=[200.0, 200.0, 100.0, 100.0], step_lots=[1.0, 1.0, 100.0, 100.0]
    )
    assert_golden(
        "execution.round_tiered_lots", {"q": q.tolist()}, out.tolist(), rtol=RTOL, atol=ATOL
    )


def test_golden_trade_fee() -> None:
    vals = [
        trade_fee(1000.0, commission_rate=0.00025, min_commission=5.0, is_sell=False),
        trade_fee(
            100000.0,
            commission_rate=0.00025,
            min_commission=5.0,
            sell_tax_rate=0.0005,
            transfer_fee_rate=0.00001,
            is_sell=True,
        ),
    ]
    assert_golden(
        "execution.trade_fee", {"notionals": [1000.0, 100000.0]}, vals, rtol=RTOL, atol=ATOL
    )


def test_golden_black_scholes_price() -> None:
    vals = [
        black_scholes_price(100.0, 105.0, 0.5, 0.03, 0.25, option_type="call", dividend_yield=0.01),
        black_scholes_price(100.0, 105.0, 0.5, 0.03, 0.25, option_type="put", dividend_yield=0.01),
    ]
    assert_golden(
        "options.black_scholes_price",
        {"params": [100, 105, 0.5, 0.03, 0.25, 0.01]},
        vals,
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_black_scholes_greeks() -> None:
    g = black_scholes_greeks(100.0, 105.0, 0.5, 0.03, 0.25, option_type="call", dividend_yield=0.01)
    assert_golden(
        "options.black_scholes_greeks",
        {"params": [100, 105, 0.5, 0.03, 0.25, 0.01]},
        [g.price, g.delta, g.gamma, g.vega, g.theta, g.rho, g.d1, g.d2],
        rtol=RTOL,
        atol=ATOL,
    )


def test_golden_implied_volatility() -> None:
    iv = implied_volatility(
        5.5529, 100.0, 105.0, 0.5, 0.03, option_type="call", dividend_yield=0.01
    )
    assert_golden(
        "options.implied_volatility",
        {"price": 5.5529, "params": [100, 105, 0.5, 0.03, 0.01]},
        iv,
        rtol=RTOL,
        atol=ATOL,
    )
