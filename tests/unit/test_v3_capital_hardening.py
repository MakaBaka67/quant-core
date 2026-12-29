"""Capital safety checks for the 3.x additions."""

import numpy as np
import pandas as pd
import pytest

from quant_core import execution, portfolio, risk
from quant_core.exceptions import AlignmentError


def test_mixed_lot_sizes_preserve_exact_asset():
    large = 2**54 + 1
    trades = execution.net_trade_quantities([large, -1, 0.25], asset_keys=["a", "a", "b"])
    assert trades.gross["a"] == large + 1
    assert trades.net["b"] == 0.25
    trades = execution.net_trade_quantities([large, 0.25], asset_keys=["a", "b"])
    assert int(trades.net["a"]) == large


def test_netting_rejects_dataframe_column_iteration():
    with pytest.raises(TypeError):
        execution.net_trade_quantities(pd.DataFrame([[5]], columns=[2]), asset_keys=["a"])
    with pytest.raises(TypeError):
        execution.net_trade_quantities([5], asset_keys=pd.DataFrame([["a"]], columns=["b"]))


@pytest.mark.parametrize("value", ["nan", "0.2", True, 0.5 + 2j])
def test_no_implicit_zero_or_nonreal_allocations(value):
    b = pd.Series([1.0])
    with pytest.raises(TypeError):
        portfolio.lookthrough_weights(b, pd.DataFrame([[value]]), missing="raise")
    with pytest.raises(TypeError):
        portfolio.constraint_residuals(b, budget=1, lower=pd.Series([value]))
    with pytest.raises(TypeError):
        portfolio.weight_hhi(pd.Series([value]))


def test_boolean_indicator_exposures():
    e = pd.DataFrame({"flag": [True, False], "style": [1.0, 2.0]})
    bounds = pd.DataFrame({"lower": [0.0, 0.0], "upper": [0.1, 2.0]}, index=e.columns)
    report = portfolio.constraint_residuals(
        pd.Series([0.3, 0.7]), budget=1, exposure_matrix=e, exposure_bounds=bounds
    )
    assert report.exposure_violation.loc["flag", "upper"] == pytest.approx(0.2)


def test_distinct_large_security_keys_stay_separate():
    a = pd.Series([1.0], index=[2**55 + 1])
    b = pd.Series([1.0], index=[float(2**55)])
    assert portfolio.weight_overlap(a, b) == 0.0
    assert portfolio.active_share(a, b) == 1.0


@pytest.mark.parametrize(
    "loss", [np.finfo(float).max, np.nextafter(0.0, 1.0), -np.finfo(float).max]
)
def test_finite_tail_mean_at_float_extremes(loss):
    with np.errstate(over="raise"):
        assert risk.scenario_expected_shortfall(np.full(6, -loss), level=0.5) == loss


def test_real_tail_data_required():
    with pytest.raises(TypeError):
        risk.scenario_expected_shortfall(np.array([1 + 1j]), level=0.7)
    with pytest.raises(TypeError):
        risk.leading_eigenvalue_share(np.eye(2, dtype=complex))
    with pytest.raises(TypeError):
        portfolio.minimum_cvar_weights(np.array([[0.1 + 0.1j]]), level=0.95)


def test_constraint_labels_consistent_before_solver():
    scenarios = pd.DataFrame([[0.1, 0.3]], columns=["a", "b"])
    with pytest.raises(AlignmentError):
        portfolio.minimum_cvar_weights(
            scenarios, level=0.95, max_weights=pd.Series([1.0, 0.1], index=["b", "a"])
        )
    with pytest.raises(AlignmentError):
        risk.leading_eigenvalue_share(pd.DataFrame(np.eye(2), index=["b", "a"], columns=["a", "b"]))
    with pytest.raises(TypeError):
        portfolio.minimum_cvar_weights(
            scenarios, level=0.95, exposure_matrix=np.eye(2), exposure_bounds={True: (0, 1)}
        )


def test_missing_group_cannot_bypass_cap():
    with pytest.raises(ValueError, match="missing group"):
        portfolio.minimum_cvar_weights(
            np.eye(2), level=0.95, group_membership=["a", None], group_bounds={"a": (0.0, 0.6)}
        )


def test_mixed_indicators_and_factor_exposures():
    pytest.importorskip("cvxpy")
    data = pd.DataFrame([[0.0, -0.1], [-0.1, 0.0]], columns=["a", "b"])
    exposures = pd.DataFrame({"flag": [True, False], "style": [1.0, 2.0]}, index=data.columns)
    solved = portfolio.minimum_cvar_weights(
        data,
        level=0.9,
        exposure_matrix=exposures,
        exposure_bounds={0: (0.0, 0.3), 1: (1.0, 2.0)},
        group_membership=[1, "1"],
        group_bounds={1: (0.0, 0.2)},
    )
    np.testing.assert_allclose(solved.weights, [0.2, 0.8], atol=1e-6)


@pytest.mark.parametrize("multi", [False, True])
def test_alignment_never_rounds_mixed_identifiers(multi):
    def axis(key):
        return pd.MultiIndex.from_tuples([("market", key)]) if multi else pd.Index([key])

    a = pd.Series([1.0], index=axis(2**55 + 1))
    b = pd.Series([1.0], index=axis(float(2**55)))
    with pytest.raises(AlignmentError):
        portfolio.drift_weights(a, b)
    with pytest.raises(AlignmentError):
        portfolio.constraint_residuals(a, budget=1, frozen_weights=b)
    with pytest.raises(AlignmentError):
        portfolio.minimum_cvar_weights(a.to_frame().T, level=0.95, max_weights=b)
    report = portfolio.constraint_residuals(a, budget=1, frozen_weights=a)
    np.testing.assert_array_equal(report.frozen_error, [0])
