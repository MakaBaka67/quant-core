"""Concentration and comparisons of labeled long-only holdings."""

from __future__ import annotations

from math import fsum

import numpy as np
import pandas as pd

from quant_core._validate import (
    require_finite,
    require_non_negative,
    require_real_numeric,
    require_same_index,
    require_series,
)


def _weights(x: pd.Series) -> pd.Series:
    require_series(x, "weights")
    if not x.index.is_unique or any(
        x.index.get_level_values(i).hasnans for i in range(x.index.nlevels)
    ):
        raise ValueError("weights require unique, nonmissing asset labels")
    require_real_numeric(x, "weights")
    require_non_negative(x, "weights")
    w = x.astype(float)
    # Compare full asset keys; pandas otherwise joins MultiIndex on shared level names.
    if isinstance(w.index, pd.MultiIndex):
        w = w.set_axis(w.index.to_flat_index())
    if not np.isclose(w.sum(), 1.0, rtol=0, atol=1e-12):
        raise ValueError("weights must sum to one (include cash explicitly)")
    return w


def weight_hhi(weights: pd.Series) -> float:
    """Sum squared finite nonnegative asset shares; require unit sum within 1e-12."""
    w = _weights(weights)
    return float(w @ w)


def effective_holdings(weights: pd.Series) -> float:
    """Inverse HHI of fully invested long-only weights, ignoring correlations."""
    return 1.0 / weight_hhi(weights)


def weight_overlap(left: pd.Series, right: pd.Series) -> float:
    """Sum minimum weights over assets in two long-only unit portfolios.

    Missing labels mean zero; explicit missing weights are invalid.
    """
    # pandas outer joins can coerce mixed integer and floating identifiers
    # to float64, spuriously merging distinct security IDs above 2**53.
    a, b = _weights(left).to_dict(), _weights(right).to_dict()
    return fsum(min(amount, b.get(key, 0.0)) for key, amount in a.items())


def active_share(weights: pd.Series, benchmark: pd.Series) -> float:
    """Half the L1 distance of two long-only unit portfolios by asset label.

    Missing labels mean zero; explicit missing weights are invalid.
    """
    a, b = _weights(weights).to_dict(), _weights(benchmark).to_dict()
    return fsum(abs(a.get(key, 0.0) - b.get(key, 0.0)) for key in a.keys() | b.keys()) / 2


def drift_weights(weights: pd.Series, returns: pd.Series) -> pd.Series:
    """Mark long-only unit weights through one period of finite simple returns.

    Identical asset order required. Include cash and its return explicitly.
    No flows, trades or costs. Raises if all invested capital is lost.
    """
    w = _weights(weights).set_axis(weights.index)
    require_series(returns, "returns")
    require_same_index(w, returns, a_name="weights", b_name="returns")
    require_real_numeric(returns, "returns")
    require_finite(returns, "returns")
    if (returns < -1).any():
        raise ValueError("simple returns cannot be below -1")
    end = w * (1.0 + returns.astype(float))
    total = float(end.sum())
    if not 0 < total < np.inf:
        raise ValueError("ending portfolio value must be finite and positive")
    return (end / total).rename(weights.name)
