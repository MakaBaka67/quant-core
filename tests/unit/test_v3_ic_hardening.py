"""Check scale, stride and mask invariance of centered moments."""

import numpy as np
import pandas as pd
import pytest

from quant_core.evaluation.ic import (
    cross_sectional_ic,
    cross_sectional_quantile_groups,
    masked_cross_sectional_ic,
)
from quant_core.exceptions import NumericalError
from quant_core.indicators._paired import paired_moments


@pytest.mark.parametrize("order", ["F", "C"])
def test_exact_constant_is_undefined_for_every_layout(order):
    x = np.full((4, 467), 1e13 + 0.1, order=order)
    frame = pd.DataFrame(x)
    assert cross_sectional_ic(frame, frame, method="pearson", min_observations=2).isna().all()
    for method in ("rank", "pearson"):
        assert np.isnan(masked_cross_sectional_ic(x, x, method=method, constant_tol=0)).all()
    assert not cross_sectional_quantile_groups(x, n_groups=3, constant_tol=0).any()


@pytest.mark.parametrize("scale", [1e120, 1e300, 1e-200])
def test_linear_pearson_is_scale_stable_with_explicit_zero_tolerance(scale):
    x = np.array([[1.0, 2.0, 3.0, np.nan]]) * scale
    with np.errstate(over="raise", invalid="raise"):
        for sign in (-1, 1):
            r = masked_cross_sectional_ic(x, x * sign, method="pearson", constant_tol=0)
            np.testing.assert_allclose(r, [sign], atol=1e-15)
        groups = cross_sectional_quantile_groups(x, n_groups=3, constant_tol=0)
        np.testing.assert_array_equal(groups, [[1, 2, 3, 0]])
        frame = pd.DataFrame(x)
        raw = cross_sectional_ic(frame, frame, method="pearson", min_observations=2)
        if scale < 1e-15:
            assert np.isnan(masked_cross_sectional_ic(x, x, method="pearson")).all()
            assert raw.isna().all()
        else:
            np.testing.assert_allclose(raw, [1.0], atol=1e-15)


def test_spread_of_a_few_ulps_is_retained_after_masking():
    x = np.array([[0.0, 1.0, 3.0, 4.0]]) + 2.0**52
    y = np.array([[99.0, 1.0, 3.0, 4.0]])
    actual = masked_cross_sectional_ic(x, y, mask=y < 99, method="pearson", constant_tol=0)
    np.testing.assert_allclose(actual, [1.0], atol=1e-15)


@pytest.mark.parametrize("tol", [-1, np.nan, np.inf, True])
def test_invalid_tolerances(tol):
    x = np.ones((1, 3))
    with pytest.raises(ValueError, match="constant_tol"):
        masked_cross_sectional_ic(x, x, constant_tol=tol)
    with pytest.raises(ValueError, match="constant_tol"):
        cross_sectional_quantile_groups(x, n_groups=3, constant_tol=tol)


def test_rolling_covariance_rescales_and_checks_output_range():
    values = np.arange(1.0, 4.0)[:, None]
    high, low = values * 1e200, values * 1e-200
    kwargs = {"window": 3, "min_periods": 2, "ddof": 1, "workspace_bytes": 4096}
    with np.errstate(over="raise", invalid="raise"):
        cov, corr = paired_moments(high, low, **kwargs)
        np.testing.assert_allclose(cov[:, 0], [np.nan, 0.5, 1.0])
        np.testing.assert_allclose(corr[:, 0], [np.nan, 1.0, 1.0])
        with pytest.raises(NumericalError, match="float64"):
            paired_moments(high, high, **kwargs)


def test_pearson_intersects_only_exact_common_keys():
    left = pd.DataFrame([[1.0, 2.0, 3.0]], columns=[1, 2, 2**55 + 1])
    right = pd.DataFrame([[2.0, 1.0, -3.0]], columns=[2.0, 1.0, float(2**55)])
    result = cross_sectional_ic(left, right, method="pearson", min_observations=2)
    np.testing.assert_allclose(result, [1.0])
    with pytest.raises(ValueError, match="unique"):
        cross_sectional_ic(left, right.set_axis([1, 1, 2], axis=1), min_observations=2)
