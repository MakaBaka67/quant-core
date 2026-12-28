"""Black-Scholes-Merton European option pricing, Greeks, and implied volatility.

Stateless pure-Python/NumPy implementation consolidating duplicated option
pricing helpers scattered across data providers and research scripts.
"""

from __future__ import annotations

import math

from quant_core._results import OptionGreeks
from quant_core.evaluation.stats import normal_cdf

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) * _INV_SQRT_2PI


def _validate_option_type(option_type: str, caller: str) -> str:
    opt = option_type.lower()
    if opt not in ("call", "put"):
        raise ValueError(f"{caller}: option_type must be 'call' or 'put', got {option_type!r}")
    return opt


def black_scholes_price(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    volatility: float,
    *,
    option_type: str = "call",
    dividend_yield: float = 0.0,
) -> float:
    """Theoretical European option price under Black-Scholes-Merton.

    Parameters
    ----------
    spot, strike : float
        Positive finite underlying spot and strike prices.
    time_to_expiry : float
        Time to expiration in years (``>= 0``). At ``0.0``, returns
        discounted/immediate intrinsic value.
    rate, dividend_yield : float
        Annualized continuously compounded risk-free rate and dividend yield.
    volatility : float
        Annualized volatility (``>= 0``). At ``0.0``, returns the discounted
        intrinsic value of the forward price.
    option_type : {"call", "put"}
    """
    opt = _validate_option_type(option_type, "black_scholes_price")
    s = float(spot)
    k = float(strike)
    t = float(time_to_expiry)
    r = float(rate)
    q = float(dividend_yield)
    sigma = float(volatility)
    if not all(math.isfinite(v) for v in (s, k, t, r, q, sigma)):
        raise ValueError("black_scholes_price: all numeric arguments must be finite")
    if s <= 0.0 or k <= 0.0:
        raise ValueError("black_scholes_price: spot and strike must be positive")
    if t < 0.0 or sigma < 0.0:
        raise ValueError("black_scholes_price: time_to_expiry and volatility must be >= 0")

    disc_q = math.exp(-q * t)
    disc_r = math.exp(-r * t)
    if t == 0.0 or sigma == 0.0:
        if opt == "call":
            return float(max(s * disc_q - k * disc_r, 0.0))
        return float(max(k * disc_r - s * disc_q, 0.0))

    sqrt_t = math.sqrt(t)
    d1 = (math.log(s / k) + (r - q + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    if opt == "call":
        return float(s * disc_q * float(normal_cdf(d1)) - k * disc_r * float(normal_cdf(d2)))
    return float(k * disc_r * float(normal_cdf(-d2)) - s * disc_q * float(normal_cdf(-d1)))


def black_scholes_greeks(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    volatility: float,
    *,
    option_type: str = "call",
    dividend_yield: float = 0.0,
    theta_days: float = 365.0,
) -> OptionGreeks:
    """Black-Scholes-Merton price and analytical first/second-order Greeks.

    Requires strictly positive finite ``spot``, ``strike``, ``time_to_expiry``,
    ``volatility``, and ``theta_days``. ``vega`` is per 1.0 unit of volatility,
    ``rho`` is per 1.0 unit of rate, and ``theta`` is per ``1 / theta_days``
    calendar day.
    """
    opt = _validate_option_type(option_type, "black_scholes_greeks")
    s = float(spot)
    k = float(strike)
    t = float(time_to_expiry)
    r = float(rate)
    q = float(dividend_yield)
    sigma = float(volatility)
    days = float(theta_days)
    if not all(math.isfinite(v) for v in (s, k, t, r, q, sigma, days)):
        raise ValueError("black_scholes_greeks: all numeric arguments must be finite")
    if s <= 0.0 or k <= 0.0 or t <= 0.0 or sigma <= 0.0 or days <= 0.0:
        raise ValueError(
            "black_scholes_greeks: spot, strike, time_to_expiry, volatility, and "
            "theta_days must be positive"
        )

    sqrt_t = math.sqrt(t)
    disc_q = math.exp(-q * t)
    disc_r = math.exp(-r * t)
    d1 = (math.log(s / k) + (r - q + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t

    pdf_d1 = _norm_pdf(d1)
    cdf_d1 = float(normal_cdf(d1))
    cdf_d2 = float(normal_cdf(d2))
    cdf_nd1 = float(normal_cdf(-d1))
    cdf_nd2 = float(normal_cdf(-d2))

    gamma = disc_q * pdf_d1 / (s * sigma * sqrt_t)
    vega = s * disc_q * pdf_d1 * sqrt_t

    if opt == "call":
        price = s * disc_q * cdf_d1 - k * disc_r * cdf_d2
        delta = disc_q * cdf_d1
        theta_annual = (
            -s * disc_q * pdf_d1 * sigma / (2.0 * sqrt_t)
            - r * k * disc_r * cdf_d2
            + q * s * disc_q * cdf_d1
        )
        rho = k * t * disc_r * cdf_d2
    else:
        price = k * disc_r * cdf_nd2 - s * disc_q * cdf_nd1
        delta = disc_q * (cdf_d1 - 1.0)
        theta_annual = (
            -s * disc_q * pdf_d1 * sigma / (2.0 * sqrt_t)
            + r * k * disc_r * cdf_nd2
            - q * s * disc_q * cdf_nd1
        )
        rho = -k * t * disc_r * cdf_nd2

    return OptionGreeks(
        price=float(price),
        delta=float(delta),
        gamma=float(gamma),
        vega=float(vega),
        theta=float(theta_annual / days),
        rho=float(rho),
        d1=float(d1),
        d2=float(d2),
    )


def implied_volatility(
    option_price: float,
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    *,
    option_type: str = "call",
    dividend_yield: float = 0.0,
    low: float = 1e-4,
    high: float = 5.0,
    max_iterations: int = 100,
    tolerance: float = 1e-7,
) -> float:
    """Solve Black-Scholes-Merton implied volatility via deterministic bisection.

    Returns ``NaN`` when ``option_price`` is non-finite, at or below the
    discounted intrinsic value, or outside ``[price(low), price(high)]``.
    """
    opt = _validate_option_type(option_type, "implied_volatility")
    p_obs = float(option_price)
    s = float(spot)
    k = float(strike)
    t = float(time_to_expiry)
    r = float(rate)
    q = float(dividend_yield)
    lo = float(low)
    hi = float(high)
    tol = float(tolerance)
    if not all(math.isfinite(v) for v in (s, k, t, r, q, lo, hi, tol)):
        raise ValueError("implied_volatility: model and bracket parameters must be finite")
    if s <= 0.0 or k <= 0.0 or t <= 0.0:
        raise ValueError("implied_volatility: spot, strike, and time_to_expiry must be positive")
    if not (0.0 < lo < hi):
        raise ValueError(f"implied_volatility: require 0 < low < high, got ({lo}, {hi})")
    if max_iterations < 1 or tol <= 0.0:
        raise ValueError("implied_volatility: max_iterations >= 1 and tolerance > 0 required")

    if not math.isfinite(p_obs) or p_obs <= 0.0:
        return float("nan")
    intrinsic = black_scholes_price(s, k, t, r, 0.0, option_type=opt, dividend_yield=q)
    if p_obs <= intrinsic:
        return float("nan")

    p_lo = black_scholes_price(s, k, t, r, lo, option_type=opt, dividend_yield=q)
    p_hi = black_scholes_price(s, k, t, r, hi, option_type=opt, dividend_yield=q)
    if p_obs < p_lo or p_obs > p_hi:
        return float("nan")

    a, b = lo, hi
    mid = 0.5 * (a + b)
    for _ in range(max_iterations):
        mid = 0.5 * (a + b)
        val = black_scholes_price(s, k, t, r, mid, option_type=opt, dividend_yield=q)
        if abs(val - p_obs) <= tol or (b - a) <= tol:
            return float(mid)
        if val < p_obs:
            a = mid
        else:
            b = mid
    return float(mid)


__all__ = [
    "black_scholes_greeks",
    "black_scholes_price",
    "implied_volatility",
]
