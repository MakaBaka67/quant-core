"""Regression coverage for ill-scaled and ambiguous 3.x numerical inputs."""

import numpy as np
import pandas as pd
import pytest

from quant_core import attribution, evaluation
from quant_core.exceptions import NumericalError


def test_fixed_large_exposure_does_not_swallow_small_identified_factor():
    # beta_0 = 0 eliminates the first column completely. Only the scale of
    # the second column matters when checking the rank of the reduced fit.
    fit = attribution.constrained_factor_returns(
        pd.Series([1.0, 2.0]),
        pd.DataFrame([[1e20, 1], [1e20, 2]]),
        pd.Series([1, 1]),
        equality_matrix=pd.DataFrame([[1, 0]]),
        equality_target=pd.Series([0]),
    )
    np.testing.assert_allclose(fit.coefficients, [0.0, 1.0], atol=1e-15)
    assert fit.free_dim == fit.data_rank == fit.solve_rank == 1


def test_roundoff_cannot_prove_infeasibility():
    # Some LAPACK implementations can solve this exactly, others leave
    # a residual larger than the absolute tolerance despite full row rank.
    try:
        result = attribution.constrained_factor_returns(
            pd.Series([1.0, 2.0]),
            pd.DataFrame(np.eye(2)),
            pd.Series([1, 1]),
            equality_matrix=pd.DataFrame([[1, 1], [1, -1]]),
            equality_target=pd.Series([1e12, 1e12]),
        )
    except NumericalError:
        return
    assert result.free_dim == 0
    np.testing.assert_allclose(result.constraint_error, 0.0, atol=1e-10)


def test_large_group_mean_cannot_overflow():
    result = evaluation.group_forward_returns(
        pd.DataFrame([[1, 1, 2]]), pd.DataFrame([[1e308, 1e308, 0.0]]), n_groups=2, missing="omit"
    )
    np.testing.assert_array_equal(result, [[1e308, 0.0]])


@pytest.mark.parametrize("x,y", [(1e-190, 2e-190), (0.1, np.nextafter(0.1, 1))])
def test_icir_with_small_dispersion(x, y):
    result = evaluation.annualized_ic_ir(
        pd.Series([x, y]), periods_per_year=1, ddof=0, min_observations=2, zero_tolerance=0
    )
    assert result == pytest.approx((x + y) / (y - x), rel=1e-14)


@pytest.mark.parametrize("bad", [1j, "0.1", True, pd.Timestamp("2024-01-01")])
def test_non_numeric_observations_rejected_before_conversion(bad):
    s = pd.Series([bad, bad])
    valid = pd.Series([1.0, 2.0])
    with pytest.raises(TypeError):
        attribution.cross_sectional_wls(s, valid.to_frame(), valid)
    with pytest.raises(TypeError):
        attribution.constrained_factor_returns(valid, s.to_frame(), valid)
    with pytest.raises(TypeError):
        evaluation.factor_rank_autocorrelation(s.to_frame())
    with pytest.raises(TypeError):
        evaluation.familywise_adjust(s.to_numpy(), method="holm")
    with pytest.raises(TypeError):
        evaluation.market_breadth(s.to_frame())
    with pytest.raises(TypeError):
        evaluation.annualized_ic_ir(
            s, periods_per_year=12, ddof=1, min_observations=2, zero_tolerance=0.0
        )


def test_missing_asset_and_factor_labels_rejected():
    panel = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], columns=["valid", None])
    with pytest.raises(ValueError):
        evaluation.market_breadth(panel)
    with pytest.raises(ValueError):
        evaluation.factor_rank_autocorrelation(panel)
    with pytest.raises(ValueError):
        attribution.cross_sectional_wls(panel.iloc[:, 0], panel, panel.iloc[:, 1])
