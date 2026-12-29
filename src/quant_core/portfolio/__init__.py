"""quant_core.portfolio: portfolio weight allocation.
See docs/migration/inventory.md section 3, B6 (heuristics) and B17
(solver-based optimizers and diagnostics).
"""

from __future__ import annotations

from quant_core.portfolio.audit import constraint_residuals, lookthrough_weights
from quant_core.portfolio.diagnostics import WeightValidationResult, validate_weights
from quant_core.portfolio.expected_returns import (
    black_litterman_posterior,
    ewma_expected_return,
    historical_mean_return,
)
from quant_core.portfolio.holdings import (
    active_share,
    drift_weights,
    effective_holdings,
    weight_hhi,
    weight_overlap,
)
from quant_core.portfolio.hrp import hierarchical_risk_parity_weights
from quant_core.portfolio.optimization import (
    maximum_sharpe_weights,
    mean_variance_weights,
    minimum_cvar_weights,
    minimum_variance_weights,
    risk_budget_weights,
    tracking_error_weights,
)
from quant_core.portfolio.projection import project_capped_weights
from quant_core.portfolio.scaling import volatility_target_weights
from quant_core.portfolio.scoring import rank_weights, softmax_weights, zscore_weights
from quant_core.portfolio.weights import equal_weight, inverse_volatility_weights

__all__ = [
    "lookthrough_weights",
    "constraint_residuals",
    "minimum_cvar_weights",
    "weight_hhi",
    "effective_holdings",
    "weight_overlap",
    "active_share",
    "drift_weights",
    "WeightValidationResult",
    "black_litterman_posterior",
    "ewma_expected_return",
    "equal_weight",
    "inverse_volatility_weights",
    "historical_mean_return",
    "hierarchical_risk_parity_weights",
    "maximum_sharpe_weights",
    "mean_variance_weights",
    "minimum_variance_weights",
    "project_capped_weights",
    "risk_budget_weights",
    "tracking_error_weights",
    "validate_weights",
    "rank_weights",
    "softmax_weights",
    "volatility_target_weights",
    "zscore_weights",
]
