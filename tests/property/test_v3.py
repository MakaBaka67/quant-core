"""Invariant checks for axis order, non-contiguous input, collinearity and calendar overlap."""

import numpy as np
import pandas as pd
import pytest

from quant_core import attribution, execution
from quant_core import evaluation as ev
from quant_core import portfolio as pf
from quant_core.evaluation._intervals import label_intervals, purge_overlapping_labels
from quant_core.exceptions import NumericalError
from quant_core.indicators._paired import paired_moments


@pytest.mark.parametrize("order", ["F", "C"])
def test_exact_constant_panel(order):
    # The summation order of strided 497-column panels can create a false signal.
    x = np.full((5, 497), 0.5010706638115632, order=order)
    x[:, :30] = np.nan
    y = np.broadcast_to(np.arange(497), x.shape)
    assert not ev.cross_sectional_quantile_groups(x, n_groups=5).any()
    for method in ("pearson", "rank"):
        assert np.isnan(ev.masked_cross_sectional_ic(x, y, method=method)).all()


def test_fully_confounded_factor():
    x = pd.DataFrame([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    with pytest.raises(NumericalError):
        attribution.constrained_factor_returns(
            pd.Series([0.1, 0.2, 0.3]),
            x,
            pd.Series([1, 1, 1]),
            equality_matrix=pd.DataFrame([[1.0, 1.0]]),
            equality_target=pd.Series([0.0]),
        )


@pytest.mark.parametrize("seed", range(5))
def test_panel_chunking(seed):
    rng = np.random.default_rng(seed)
    x, y = rng.normal(size=(2, 60, 20))[:, :, ::2]
    x[rng.random(x.shape) < 0.25] = np.nan
    y[rng.random(x.shape) < 0.15] = np.nan
    kwargs = {"window": 9, "min_periods": 4, "ddof": 1}
    small = paired_moments(x, y, workspace_bytes=700, **kwargs)
    large = paired_moments(x, y, workspace_bytes=100000, **kwargs)
    rolling = pd.DataFrame(x).rolling(9, min_periods=4)
    for a, b, ref in zip(
        small, large, [rolling.cov(pd.DataFrame(y)), rolling.corr(pd.DataFrame(y))], strict=True
    ):
        np.testing.assert_allclose(a, b, atol=1e-12)
        np.testing.assert_allclose(a, ref, atol=1e-12)


@pytest.mark.parametrize("seed", range(4))
def test_session_union(seed):
    rng = np.random.default_rng(seed)
    s = pd.bdate_range("2024-05-01", periods=200)
    start = rng.integers(12, 180, size=100)
    end = start + rng.integers(1, 7, size=100)
    labels = label_intervals(
        pd.RangeIndex(100),
        pd.Series(s[np.arange(100) % 10]),
        pd.Series(s[start]),
        pd.Series(s[end]),
        label_known_at=pd.Series(s[end]),
        allow_same_time_entry=False,
    )
    train = pd.Index([i for i in range(100) if i % 10])
    test = pd.Index(range(0, 100, 10))
    r = purge_overlapping_labels(
        train,
        test,
        labels,
        mode="retrospective",
        sessions=s,
        post_embargo_sessions=2,
        fit_as_of=None,
    )
    expected = [i for i in train if all(end[i] < start[j] or start[i] > end[j] + 2 for j in test)]
    assert r.kept.tolist() == expected


@pytest.mark.parametrize("seed", range(4))
def test_lookthrough_invariants(seed):
    rng = np.random.default_rng(seed)
    b = pd.Series(rng.dirichlet(np.ones(6)))
    c = pd.DataFrame(rng.dirichlet(np.ones(20), 6))
    c = c.mask(c < 0.02)
    a = pf.lookthrough_weights(b, c, missing="unallocated")
    rev = pf.lookthrough_weights(b[::-1], c.iloc[::-1, ::-1], missing="unallocated")
    assert a.unallocated + a.exposure.sum() == pytest.approx(1)
    np.testing.assert_allclose(a.exposure, rev.exposure[::-1])
    assert not np.shares_memory(c.to_numpy(), a.contributions.to_numpy())


def test_fractional_cancellation():
    assert execution.net_trade_quantities([1e16, 1.0, -1e16], asset_keys=["x"] * 3).net["x"] == 1.0
