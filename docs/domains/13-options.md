# 13. Options

`quant_core.options` provides stateless European option pricing, analytical
Black-Scholes-Merton Greeks, and deterministic bisection implied-volatility
inversion without external scientific dependencies.

## Public API

- `black_scholes_price(spot, strike, time_to_expiry, rate, volatility, *, option_type="call", dividend_yield=0.0)`
- `black_scholes_greeks(spot, strike, time_to_expiry, rate, volatility, *, option_type="call", dividend_yield=0.0, theta_days=365.0) -> OptionGreeks`
- `implied_volatility(option_price, spot, strike, time_to_expiry, rate, *, option_type="call", dividend_yield=0.0, low=1e-4, high=5.0, max_iterations=100, tolerance=1e-7)`

## Design Notes

- All rates, dividend yields, and volatilities are annualized decimals.
- `vega` is sensitivity per 1.0 unit of volatility; `rho` is per 1.0 unit of
  rate; `theta` is annual theta divided by `theta_days` (default `365.0`).
- `implied_volatility` returns `NaN` for non-finite prices, prices at or below
  discounted intrinsic value, or prices outside `[price(low), price(high)]`.
