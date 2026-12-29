"""Scenario tail risk with fractional boundary mass."""

from __future__ import annotations

from math import fsum

import numpy as np

from quant_core._validate import require_finite, require_real_numeric


def _tail_mass(n: int, level: float) -> float:
    if not isinstance(level, (float, np.floating)) or not 0 < level < 1:
        raise ValueError("level must be a confidence level in (0,1)")
    # Less than one scenario in the tail gives exactly the worst loss.
    return max(1.0, (1.0 - float(level)) * n)


def scenario_expected_shortfall(returns: np.ndarray, *, level: float) -> float:
    """Mean loss in the worst (1-level) probability mass of equal scenarios.

    Supply one finite, nonempty vector of simple portfolio returns. Include
    only the fraction of the boundary loss needed to fill the tail. Unlike
    historical_cvar, ties do not enlarge the tail. All gains give negative
    risk. Uses the same convention as minimum_cvar_weights.
    """
    require_real_numeric(returns, "returns")
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or not r.size:
        raise ValueError("returns must be a nonempty vector")
    require_finite(r, "returns")
    mass = _tail_mass(r.size, level)
    k = int(mass)
    losses = -np.partition(r, min(k, len(r) - 1))
    # Normalizing before summation avoids overflow for finite, large losses
    # and prevents tiny losses from underflowing upon division by tail mass.
    fraction = mass - k
    selected = losses[: k + int(fraction > 0)]
    scale = float(np.max(np.abs(selected)))
    if not scale:
        return 0.0
    normalized = selected / scale
    if fraction:
        normalized[-1] *= fraction
    mean = fsum(normalized) / mass
    return min(1.0, max(-1.0, mean)) * scale
