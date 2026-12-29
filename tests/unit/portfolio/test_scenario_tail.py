import numpy as np
import pytest

from quant_core.exceptions import InfeasibleError
from quant_core.portfolio import minimum_cvar_weights
from quant_core.risk import historical_cvar, scenario_expected_shortfall


def test_fractional_boundary():
    r = np.array([-0.1, -0.04, -0.04, 0.5])
    assert scenario_expected_shortfall(r, level=0.625) == pytest.approx(0.08)
    assert historical_cvar(r, level=0.625) == pytest.approx(0.06)
    assert scenario_expected_shortfall(r, level=0.999) == 0.1
    assert scenario_expected_shortfall(np.array([0.2, 0.3]), level=0.8) == -0.2


@pytest.mark.parametrize("level", [0.0, -1.0, np.nan, 1.0, 1.1, True])
def test_limits(level):
    with pytest.raises(ValueError):
        scenario_expected_shortfall(np.zeros(2), level=level)
    with pytest.raises(ValueError):
        minimum_cvar_weights(np.ones((2, 3)), level=level)


@pytest.mark.parametrize("r", [[], [[1, np.nan]], [[np.inf, 2]], [[], []]])
def test_invalid_scenarios(r):
    with pytest.raises(ValueError):
        minimum_cvar_weights(np.asarray(r), level=0.5)


def test_constraints():
    pytest.importorskip("cvxpy")
    r = np.array([[-0.1, 0], [0, -0.2], [0.1, 0.2]])
    with pytest.raises(InfeasibleError):
        minimum_cvar_weights(r, level=0.9, weight_bounds=(0, 0.3))
    for kwargs in [
        {"weight_bounds": (0, 0.6)},
        {"max_weights": np.array([0.6, 1])},
        {"exposure_matrix": np.array([[2], [0]]), "exposure_bounds": {0: (0, 1.2)}},
        {"group_membership": np.array(["a", "b"]), "group_bounds": {"b": (0.4, 1)}},
        {"previous_weights": np.array([0.5, 0.5]), "turnover_limit": 0.1},
    ]:
        result = minimum_cvar_weights(r, level=0.9, **kwargs)
        assert result.converged
        np.testing.assert_allclose(result.weights, [0.6, 0.4], atol=1e-6)
        assert result.objective_value == pytest.approx(0.08, abs=1e-7)
