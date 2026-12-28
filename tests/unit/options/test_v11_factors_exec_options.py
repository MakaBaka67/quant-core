"""Unit tests for v1.1 factors, indicators, execution sizing/fees, and Black-Scholes options."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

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


def test_fwl_neutralize_matches_full_dummy_ols() -> None:
    rng = np.random.default_rng(77)
    dates = pd.date_range("2025-01-01", periods=3, freq="D")
    syms = [f"S{i:02d}" for i in range(20)]
    y = pd.DataFrame(rng.normal(size=(3, 20)), index=dates, columns=syms)
    # Multi-scale style controls (1e12 vs 1e-6).
    s1 = pd.DataFrame(rng.normal(0.0, 1e12, size=(3, 20)), index=dates, columns=syms)
    s2 = pd.DataFrame(rng.normal(0.0, 1e-6, size=(3, 20)), index=dates, columns=syms)
    ind = pd.Series(["I0"] * 7 + ["I1"] * 7 + ["I2"] * 6, index=syms)

    resid_fwl = fwl_neutralize(y, industry=ind, style_controls=[s1, s2], min_cross_section=10)
    # Compare row 0 against full dummy+style OLS.
    dummies = pd.get_dummies(ind, dtype=float).to_numpy()
    x_full = np.column_stack([dummies, s1.iloc[0].to_numpy() / 1e12, s2.iloc[0].to_numpy() / 1e-6])
    beta, *_ = np.linalg.lstsq(x_full, y.iloc[0].to_numpy(), rcond=None)
    resid_ref = y.iloc[0].to_numpy() - x_full @ beta
    assert np.allclose(resid_fwl.iloc[0].to_numpy(), resid_ref, atol=1e-9)


def test_rank_gaussian_and_scale_l1() -> None:
    s = pd.Series([1.0, 2.0, 3.0, 4.0, np.nan])
    rg = rank_gaussian(s)
    assert math.isnan(rg.iloc[4])
    assert rg.iloc[0] == pytest.approx(-rg.iloc[3], abs=1e-12)
    assert rg.iloc[1] == pytest.approx(-rg.iloc[2], abs=1e-12)

    df = pd.DataFrame([[1.0, -3.0, np.nan], [0.0, 0.0, 0.0]])
    sc = scale_l1(df, target=2.0)
    assert np.nansum(np.abs(sc.iloc[0].to_numpy())) == pytest.approx(2.0)
    assert np.all(np.isnan(sc.iloc[1].to_numpy()))


def test_causal_ema_and_exp_wma() -> None:
    s = pd.Series([np.nan, 10.0, np.nan, 20.0, 30.0])
    out = causal_ema(s, alpha=0.5)
    assert math.isnan(out.iloc[0])
    assert out.iloc[1] == pytest.approx(10.0)
    assert math.isnan(out.iloc[2])
    assert out.iloc[3] == pytest.approx(15.0)  # state carried from 10.0 across NaN
    assert out.iloc[4] == pytest.approx(22.5)

    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [10.0, np.nan, 20.0, 30.0]})
    ew = exp_wma(df, window=3, decay=0.9)
    w = np.array([0.81, 0.9, 1.0])
    assert ew["a"].iloc[2] == pytest.approx(np.dot([1.0, 2.0, 3.0], w) / w.sum())
    assert ew["b"].iloc[2] == pytest.approx((10.0 * 0.81 + 20.0 * 1.0) / (0.81 + 1.0))


def test_round_tiered_lots_and_trade_fee() -> None:
    q = np.array([150.0, 255.7, -255.7, 99.0])
    mins = np.array([200.0, 200.0, 200.0, 100.0])
    steps = np.array([1.0, 1.0, 1.0, 100.0])
    assert np.allclose(
        round_tiered_lots(q, min_lots=mins, step_lots=steps), [0.0, 255.0, -255.0, 0.0]
    )

    assert trade_fee(0.0, commission_rate=0.0003, min_commission=5.0) == 0.0
    assert trade_fee(
        1000.0, commission_rate=0.00025, min_commission=5.0, is_sell=False
    ) == pytest.approx(5.0)
    assert trade_fee(
        100000.0,
        commission_rate=0.00025,
        min_commission=5.0,
        sell_tax_rate=0.0005,
        transfer_fee_rate=0.00001,
        is_sell=True,
    ) == pytest.approx(76.0)


def test_black_scholes_parity_greeks_and_iv() -> None:
    s, k, t, r, q, sigma = 100.0, 105.0, 0.5, 0.03, 0.01, 0.25
    c = black_scholes_price(s, k, t, r, sigma, option_type="call", dividend_yield=q)
    p = black_scholes_price(s, k, t, r, sigma, option_type="put", dividend_yield=q)
    # Put-call parity.
    assert c - p == pytest.approx(s * math.exp(-q * t) - k * math.exp(-r * t), abs=1e-10)

    g = black_scholes_greeks(s, k, t, r, sigma, option_type="call", dividend_yield=q)
    eps = 1e-4
    fd_delta = (
        black_scholes_price(s + eps, k, t, r, sigma, option_type="call", dividend_yield=q)
        - black_scholes_price(s - eps, k, t, r, sigma, option_type="call", dividend_yield=q)
    ) / (2.0 * eps)
    fd_vega = (
        black_scholes_price(s, k, t, r, sigma + eps, option_type="call", dividend_yield=q)
        - black_scholes_price(s, k, t, r, sigma - eps, option_type="call", dividend_yield=q)
    ) / (2.0 * eps)
    assert g.delta == pytest.approx(fd_delta, abs=1e-6)
    assert g.vega == pytest.approx(fd_vega, abs=1e-4)

    iv_c = implied_volatility(c, s, k, t, r, option_type="call", dividend_yield=q)
    iv_p = implied_volatility(p, s, k, t, r, option_type="put", dividend_yield=q)
    assert iv_c == pytest.approx(sigma, abs=1e-6)
    assert iv_p == pytest.approx(sigma, abs=1e-6)
    assert math.isnan(implied_volatility(0.01, s, k, t, r, option_type="put", dividend_yield=q))
