"""Frozen examples for cross-project calculations."""

import numpy as np
import pandas as pd

from quant_core import attribution, evaluation, portfolio, risk, timeseries
from tests.golden._harness import assert_golden


def test_visibility():
    events = pd.DataFrame({"k": ["a", "a", "b"], "t": pd.to_datetime([3, 1, 1])})
    queries = pd.DataFrame({"k": ["a", "b", "a"], "t": pd.to_datetime([1, 2, 4])})
    positions = timeseries.pit_asof_indexer(
        events, queries, by="k", known_at="t", as_of="t", allow_exact_matches=False
    )
    assert_golden(
        "timeseries.pit_asof_indexer",
        # Serialize instants as integer nanoseconds. Timestamp boxing in to_dict
        # varies between supported pandas versions for these 1-3 ns examples.
        [frame.assign(t=frame.t.astype("int64")).to_dict("list") for frame in (events, queries)]
        + [False],
        positions.astype(float),
        rtol=0,
        atol=0,
    )


def test_holdings():
    a = pd.Series({"a": 0.2, "b": 0.5, "c": 0.3})
    b = pd.Series({"b": 0.7, "d": 0.3})
    r = pd.Series({"a": 0.1, "b": -0.4, "c": 0.05})
    assert_golden("portfolio.weight_hhi", a, portfolio.weight_hhi(a), rtol=1e-12, atol=1e-14)
    assert_golden(
        "portfolio.effective_holdings", a, portfolio.effective_holdings(a), rtol=1e-12, atol=1e-14
    )
    assert_golden(
        "portfolio.active_share",
        [a.to_dict(), b.to_dict()],
        portfolio.active_share(a, b),
        rtol=1e-12,
        atol=1e-14,
    )
    assert_golden(
        "portfolio.weight_overlap",
        [a.to_dict(), b.to_dict()],
        portfolio.weight_overlap(a, b),
        rtol=1e-12,
        atol=1e-14,
    )
    assert_golden(
        "portfolio.drift_weights",
        [a.to_dict(), r.to_dict()],
        portfolio.drift_weights(a, r),
        rtol=1e-12,
        atol=1e-14,
    )


def test_diagnostics():
    g = pd.DataFrame([[1, 1, 2, 2], [0, 1, 1, 2], [2, 2, 1, 0]])
    x = pd.DataFrame(
        [[0.03, 0.01, -0.02, 0.05], [0.02, 0.03, np.nan, 0.01], [-0.01, -0.02, 0.05, 0.03]]
    )
    ret = evaluation.group_forward_returns(g, x, n_groups=2, missing="propagate")
    assert_golden(
        "evaluation.group_forward_returns",
        [g.to_dict(), x.to_dict(), 2, "propagate"],
        ret,
        rtol=1e-12,
        atol=1e-14,
    )
    assert_golden(
        "evaluation.quantile_turnover",
        g,
        evaluation.quantile_turnover(g, n_groups=2),
        rtol=1e-12,
        atol=1e-14,
    )
    assert_golden(
        "evaluation.factor_rank_autocorrelation",
        x,
        evaluation.factor_rank_autocorrelation(x),
        rtol=1e-12,
        atol=1e-14,
    )
    assert_golden(
        "evaluation.market_breadth", x, evaluation.market_breadth(x), rtol=1e-12, atol=1e-14
    )
    p = np.array([0.04, 0.01, 0.7, 0.03])
    assert_golden(
        "evaluation.familywise_adjust",
        p,
        pd.Series(evaluation.familywise_adjust(p, method="holm")),
        rtol=1e-12,
        atol=1e-14,
    )
    cov = np.array([[2.0, 0.4], [0.4, 1.0]])
    assert_golden(
        "risk.leading_eigenvalue_share",
        cov,
        risk.leading_eigenvalue_share(cov),
        rtol=1e-12,
        atol=1e-14,
    )
    design = pd.DataFrame({"const": [1, 1, 1], "style": [1, -1, 0]})
    w = pd.Series([1, 4, 2])
    beta = attribution.cross_sectional_wls(x[0], design, w)
    assert_golden(
        "attribution.cross_sectional_wls",
        [x[0].tolist(), design.to_dict(), w.tolist()],
        beta,
        rtol=1e-12,
        atol=1e-14,
    )
