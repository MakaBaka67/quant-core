"""Freeze numerical results, including the separate components of the fit."""

import numpy as np
import pandas as pd

from quant_core import attribution, execution
from quant_core import evaluation as ev
from quant_core import portfolio as pf
from tests.golden._harness import assert_golden


def test_estimation():
    x = pd.DataFrame([[1, 1, 0], [1, 1, 0], [1, 0, 1]])
    y = pd.Series([0.01, 0.03, 0.06])
    fit = attribution.constrained_factor_returns(
        y,
        x,
        pd.Series([1] * 3),
        equality_matrix=pd.DataFrame([[0, 1, 1]]),
        equality_target=pd.Series([0]),
    )
    assert_golden(
        "attribution.constrained_factor_returns",
        [x.to_dict(), y.tolist(), [0, 1, 1]],
        pd.concat([fit.coefficients, fit.residuals], ignore_index=True),
        rtol=1e-10,
        atol=1e-13,
    )
    ic = pd.Series([0.08, 0.06, 0.03, 0.02], index=[1, 2, 3, 4])
    life = ev.ic_half_life(ic, direction=1, start="first", interpolate=True)
    assert_golden(
        "evaluation.ic_half_life",
        ic,
        pd.Series([life.origin_lag, life.crossing_lag, life.elapsed]),
        rtol=1e-12,
        atol=1e-14,
    )
    ir = ev.annualized_ic_ir(
        ic, periods_per_year=252, ddof=1, min_observations=3, zero_tolerance=1e-12
    )
    assert_golden("evaluation.annualized_ic_ir", ic, ir, rtol=1e-12, atol=1e-14)
    weights = pd.DataFrame([[0.6, 0.3, 0.1, 0.5]])
    r = pd.DataFrame([[0.1, np.nan, -0.2, -0.1]])
    g = pd.DataFrame([[1, 1, 1, 2]])
    grouped = ev.weighted_group_returns(
        g, r, weights, n_groups=2, missing="omit", min_observations=1, min_weight_coverage=0.7
    )
    assert_golden(
        "evaluation.weighted_group_returns",
        [g.to_dict(), r.to_dict(), weights.to_dict()],
        grouped.value,
        rtol=1e-12,
        atol=1e-14,
    )


def test_positions():
    c = pd.DataFrame([[0.5, 0.5, 0], [0, 0.75, 0.25]])
    position = pf.lookthrough_weights(pd.Series([0.6, 0.4]), c, missing="raise")
    assert_golden(
        "portfolio.lookthrough_weights",
        [c.to_dict(), [0.6, 0.4]],
        position.exposure,
        rtol=1e-12,
        atol=1e-14,
    )
    w = pd.Series([0.8, 0.2])
    report = pf.constraint_residuals(
        w, budget=1, upper=0.6, previous_weights=pd.Series([0.5, 0.5]), turnover_limit=0.2
    )
    assert_golden(
        "portfolio.constraint_residuals",
        w,
        pd.Series([*report.upper_violation, report.turnover, report.turnover_violation]),
        rtol=1e-12,
        atol=1e-14,
    )
    orders = [100, -60, -50, 50, -80]
    trades = execution.net_trade_quantities(orders, asset_keys=list("aabbc"))
    assert_golden(
        "execution.net_trade_quantities",
        orders,
        pd.concat([trades.net, trades.gross, trades.internally_matched], axis=1),
        rtol=0,
        atol=0,
    )
