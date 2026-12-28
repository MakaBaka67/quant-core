"""quant_core.options: stateless European option pricing, Greeks, and
implied-volatility solvers.
"""

from __future__ import annotations

from quant_core._results import OptionGreeks
from quant_core.options.black_scholes import (
    black_scholes_greeks,
    black_scholes_price,
    implied_volatility,
)

__all__ = [
    "OptionGreeks",
    "black_scholes_greeks",
    "black_scholes_price",
    "implied_volatility",
]
