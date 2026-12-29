import numpy as np
import pytest

from quant_core.portfolio import minimum_cvar_weights
from quant_core.risk import scenario_expected_shortfall


def test_tail_invariances():
    x = np.random.default_rng(77).normal(size=17)
    for level in (0.11, 0.8, 0.97):
        loss = scenario_expected_shortfall(x, level=level)
        assert loss == pytest.approx(scenario_expected_shortfall(np.tile(x[::-1], 3), level=level))
        assert 3 * loss - 0.1 == pytest.approx(
            scenario_expected_shortfall(3 * x + 0.1, level=level)
        )


def test_positive_scaling():
    pytest.importorskip("cvxpy")
    x = np.random.default_rng(32).normal(size=(30, 4))
    obj = minimum_cvar_weights(x, level=0.87).objective_value
    for scale in (1e-9, 1e4):
        assert minimum_cvar_weights(x * scale, level=0.87).objective_value / scale == pytest.approx(
            obj, abs=1e-7
        )
