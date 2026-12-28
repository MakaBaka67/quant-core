"""Compare feasible exposure against a general-purpose LP solver."""

import numpy as np
import pytest

from quant_core.portfolio import project_capped_weights
from tests.differential._oracles import require


@pytest.mark.parametrize("seed", range(24))
def test_overlapping_caps_match_independent_linear_program(seed):
    linprog = require("scipy.optimize").linprog
    rng = np.random.default_rng(seed)
    n = rng.integers(3, 18)
    lower = rng.uniform(0, 0.02, n)
    upper = lower + rng.uniform(0.02, 0.5, n)
    masks = rng.random((rng.integers(2, 9), n)) < 0.48
    caps = masks @ lower + rng.uniform(0.05, 0.85, len(masks))
    specs = [(mask, {True: cap}) for mask, cap in zip(masks, caps, strict=True)]
    ref = linprog(
        -np.ones(n),
        A_ub=np.vstack((masks, np.ones(n))),
        b_ub=np.r_[caps, 1.0],
        bounds=np.column_stack((lower, upper)),
    )
    assert ref.success
    weights = rng.random(n)
    got = project_capped_weights(
        weights / weights.sum(),
        lower_bounds=lower,
        upper_bounds=upper,
        group_caps=specs,
        max_iterations=1 if seed % 2 else 100,
    )
    assert got.sum() == pytest.approx(-ref.fun, abs=1e-9)
    assert np.all(got >= lower - 1e-12)
    assert np.all(got <= upper + 1e-12)
    assert np.all(masks @ got <= caps + 1e-12)
