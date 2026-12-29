"""Attribution via Brinson decomposition, time-series OLS and cross-sectional WLS."""

from __future__ import annotations

from quant_core.attribution.brinson import brinson_attribution
from quant_core.attribution.cross_section import cross_sectional_wls
from quant_core.attribution.factor import factor_return_attribution

__all__ = [
    "cross_sectional_wls",
    "brinson_attribution",
    "factor_return_attribution",
]
