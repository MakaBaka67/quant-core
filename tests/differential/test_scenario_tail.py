"""Piecewise linear checks independent of both the solver and partition."""

from itertools import combinations

import numpy as np
import pytest

from quant_core.portfolio import minimum_cvar_weights
from quant_core.risk import scenario_expected_shortfall
from tests.differential._oracles import require


def reference(r, level):
    # Optimum in threshold space occurs at an observed loss.
    return min(t + np.maximum(-r - t, 0).mean() / (1 - level) for t in -r)


@pytest.mark.parametrize("level", [0.1, 0.5, 0.77, 0.95, 0.9999])
def test_scenario_breakpoints(level):
    require("cvxpy", "solver")
    for seed in range(5):
        r = np.random.default_rng(seed).normal(size=(11, 2)).round(1) / 100
        # With two assets the ordering of losses changes only where two
        # lines intersect. Between intersections tail loss is linear.
        candidates = [0.0, 1.0]
        for a, b in combinations(r, 2):
            d = a - b
            if d[0] != d[1]:
                x = d[1] / (d[1] - d[0])
                if 0 < x < 1:
                    candidates.append(x)
        best = min(reference(r @ [x, 1 - x], level) for x in candidates)
        solved = minimum_cvar_weights(r, level=level)
        assert solved.objective_value == pytest.approx(best, abs=1e-8)
        assert reference(r @ solved.weights, level) == pytest.approx(best, abs=1e-8)
        assert scenario_expected_shortfall(r[:, 0], level=level) == pytest.approx(
            reference(r[:, 0], level)
        )
