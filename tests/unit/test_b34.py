"""Contracts that must fail closed or have explicit missing semantics."""

import numpy as np
import pandas as pd
import pytest

from quant_core import attribution, evaluation, portfolio, risk, timeseries
from quant_core.exceptions import AlignmentError


def match(e, q, age=None):
    return timeseries.pit_asof_indexer(
        e, q, by="key", known_at="known", as_of="at", allow_exact_matches=False, max_age=age
    )


def test_pit_boundaries():
    e = pd.DataFrame({"key": ["a", "a"], "known": pd.to_datetime(["1700", "2200"])})
    q = e.rename(columns={"known": "at"})
    assert match(e, q, pd.Timedelta.max).isna().all()
    assert match(e.iloc[:0], q).isna().all()
    assert match(e, q.iloc[:0]).empty
    with pytest.raises(ValueError, match="ambiguous"):
        match(pd.concat([e, e]), q)
    with pytest.raises(ValueError, match="missing"):
        match(e.assign(known=pd.NaT), q)
    with pytest.raises(TypeError, match="match"):
        match(e, q.assign(at=q["at"].dt.tz_localize("UTC")))
    with pytest.raises(ValueError, match="max_age"):
        match(e, q, pd.Timedelta(-1))


def test_native_datetime_unit():
    e = pd.DataFrame({"key": ["a"], "known": np.array(["2400-01-01"], dtype="datetime64[s]")})
    q = pd.DataFrame(
        {
            "key": ["a", "a"],
            "at": np.array(["2400-01-01T00:00:02", "2400-01-01T00:00:03"], dtype="datetime64[s]"),
        }
    )
    actual = match(e, q, pd.Timedelta(milliseconds=2999))
    assert actual.iloc[0] == 0 and pd.isna(actual.iloc[1])


@pytest.mark.parametrize("weights", [[0.2, 0.2], [1.1, -0.1], [1, np.nan], [np.inf, 1], []])
def test_holdings_validation(weights):
    with pytest.raises(ValueError):
        portfolio.weight_hhi(pd.Series(weights, dtype=float))


def test_complete_labels_and_bankruptcy():
    idx = pd.MultiIndex.from_tuples([("eu", 1), ("eu", 2)], names=["region", "asset"])
    a = pd.Series([0.1, 0.9], index=idx)
    b = pd.Series([0.2, 0.8], index=idx.set_names(["market", "asset"]))
    assert portfolio.weight_overlap(a, b) == pytest.approx(0.9)
    assert portfolio.active_share(a, b) == pytest.approx(0.1)
    pd.testing.assert_series_equal(portfolio.drift_weights(a, a * 0), a)
    with pytest.raises(ValueError):
        portfolio.weight_overlap(a, a.set_axis([1, 1]))
    with pytest.raises(ValueError):
        portfolio.drift_weights(a, pd.Series([-1.0, -1.0], index=idx))
    with pytest.raises(AlignmentError):
        portfolio.drift_weights(a, a[::-1])


def test_group_observations():
    g = pd.DataFrame([[0, 0, 0], [1, 1, 2], [1, 0, 0]])
    x = pd.DataFrame([[1, 2, 3], [0.2, np.nan, 0.3], [1, 0, 0]], dtype="Float64")
    omit = evaluation.group_forward_returns(g, x, n_groups=2, missing="omit")
    strict = evaluation.group_forward_returns(g, x, n_groups=2, missing="propagate")
    assert omit.iloc[1, 0] == 0.2 and np.isnan(strict.iloc[1, 0])
    assert (
        evaluation.group_forward_returns(g, x, n_groups=2, missing="omit", min_observations=2)
        .isna()
        .all()
        .all()
    )
    np.testing.assert_allclose(
        evaluation.quantile_turnover(g, n_groups=2), [[np.nan, np.nan], [1, 1], [0, np.nan]]
    )
    assert evaluation.quantile_turnover(g, n_groups=2, lag=9).isna().all().all()
    with pytest.raises(AlignmentError):
        evaluation.group_forward_returns(g, x.iloc[:, ::-1], n_groups=2, missing="omit")
    with pytest.raises(ValueError):
        evaluation.quantile_turnover(g + 0.1, n_groups=2)


def test_flat_and_missing():
    x = pd.DataFrame([[0, 0, np.nan], [1, 1, 1], [np.nan] * 3])
    np.testing.assert_allclose(evaluation.market_breadth(x), [np.nan, 1, np.nan])
    assert evaluation.factor_rank_autocorrelation(x).isna().all()
    with pytest.raises(ValueError):
        evaluation.factor_rank_autocorrelation(x[::-1])


@pytest.mark.parametrize("p", [[np.nan], [1.01], [-0.1], [[0.2]], [0, 0.4]])
def test_bad_family(p):
    with pytest.raises(ValueError):
        evaluation.familywise_adjust(np.array(p), method="holm", total_trials=1)


@pytest.mark.parametrize("cov", [[], [[0]], [[1, 2], [2, 1]], [[1, 0], [1, 1]], [[np.nan]]])
def test_bad_covariance(cov):
    with pytest.raises(ValueError):
        risk.leading_eigenvalue_share(np.array(cov))


def test_wls_errors():
    x = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    y = x["a"]
    with pytest.raises(ValueError, match="rank"):
        attribution.cross_sectional_wls(y, x.assign(b=y), y)
    with pytest.raises(ValueError):
        attribution.cross_sectional_wls(y, x, y - 1)
    with pytest.raises(AlignmentError):
        attribution.cross_sectional_wls(y, x, y[::-1])
