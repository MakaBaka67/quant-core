"""quant_core.execution: trading cost, market-impact, sizing, and reference
fill formulas.
See docs/migration/inventory.md section 3, B14 and B17.
"""

from __future__ import annotations

from quant_core.execution.cost import (
    almgren_chriss_impact,
    estimate_capacity,
    participation_impact,
    participation_impact_series,
    tiered_slippage,
    trade_fee,
    turnover_cost,
)
from quant_core.execution.fills import fill_at_price, participation_fill
from quant_core.execution.liquidity import max_participation_weights
from quant_core.execution.netting import net_trade_quantities
from quant_core.execution.sizing import (
    filter_minimum_notional,
    round_lots,
    round_tiered_lots,
    target_quantities,
    trade_deltas,
)

__all__ = [
    "net_trade_quantities",
    "almgren_chriss_impact",
    "estimate_capacity",
    "fill_at_price",
    "filter_minimum_notional",
    "max_participation_weights",
    "participation_fill",
    "participation_impact",
    "participation_impact_series",
    "round_lots",
    "round_tiered_lots",
    "target_quantities",
    "tiered_slippage",
    "trade_deltas",
    "trade_fee",
    "turnover_cost",
]
