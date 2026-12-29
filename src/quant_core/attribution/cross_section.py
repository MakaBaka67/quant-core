"""Cross-sectional estimation of factor returns."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._validate import (
    require_dataframe,
    require_finite,
    require_positive,
    require_real_numeric,
    require_same_index,
    require_series,
    require_unique_axis,
)


def cross_sectional_wls(
    returns: pd.Series, exposures: pd.DataFrame, weights: pd.Series
) -> pd.Series:
    """Estimate one period's coefficients minimizing sum(w * residual**2).

    Inputs are finite asset returns, an asset x factor design matrix and
    strictly positive observation weights in identical asset order. Supply
    the constant column explicitly if needed. No hidden normalization of
    exposures, sample dropping or ridge. Reject deficient rank. Output units
    are return per unit of each exposure.
    """
    require_series(returns, "returns")
    require_series(weights, "weights")
    require_dataframe(exposures, "exposures")
    require_same_index(returns, exposures, a_name="returns", b_name="exposures")
    require_same_index(returns, weights, a_name="returns", b_name="weights")
    require_unique_axis(exposures.index)
    require_unique_axis(exposures.columns)
    if exposures.empty:
        raise ValueError("require a nonempty design with unique assets and factors")
    require_real_numeric(exposures, "exposures")
    require_real_numeric(returns, "returns")
    require_real_numeric(weights, "weights")
    require_finite(exposures, "exposures")
    require_finite(returns, "returns")
    require_positive(weights, "weights")
    root = np.sqrt(weights.to_numpy(dtype=float))
    root /= root.max()
    x = exposures.to_numpy(dtype=float) * root[:, None]
    y = returns.to_numpy(dtype=float) * root
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != x.shape[1]:
        raise ValueError("weighted exposures must have full column rank")
    require_finite(beta, "coefficients")
    return pd.Series(beta, index=exposures.columns, name="factor_return")
