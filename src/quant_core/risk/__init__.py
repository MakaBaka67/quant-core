"""quant_core.risk: covariance estimation, risk decomposition, and exposure.
See docs/migration/inventory.md section 3, B6 and B17.
"""

from __future__ import annotations

from quant_core.risk.contribution import risk_contribution
from quant_core.risk.covariance import (
    constant_correlation_shrinkage,
    effective_sample_size,
    eigenfactor_adjust,
    estimate_factor_cov,
    ewma_covariance,
    ledoit_wolf_correlation_shrinkage,
    ledoit_wolf_shrinkage,
    newey_west_adjust,
    project_psd,
)
from quant_core.risk.exposure import (
    factor_exposure,
    historical_cvar,
    historical_var,
    scenario_returns,
    stress_pnl,
    tracking_error,
)
from quant_core.risk.structure import leading_eigenvalue_share
from quant_core.risk.tail import scenario_expected_shortfall

__all__ = [
    "scenario_expected_shortfall",
    "leading_eigenvalue_share",
    "constant_correlation_shrinkage",
    "effective_sample_size",
    "eigenfactor_adjust",
    "estimate_factor_cov",
    "ewma_covariance",
    "factor_exposure",
    "historical_cvar",
    "historical_var",
    "ledoit_wolf_correlation_shrinkage",
    "ledoit_wolf_shrinkage",
    "newey_west_adjust",
    "project_psd",
    "risk_contribution",
    "scenario_returns",
    "stress_pnl",
    "tracking_error",
]
