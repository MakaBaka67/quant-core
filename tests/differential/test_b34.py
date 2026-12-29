"""Independent small oracles, including uneven universes and tied values."""

import math
from collections import defaultdict

import numpy as np
import pandas as pd
import pytest

from quant_core import attribution, evaluation, portfolio, risk, timeseries
from tests.differential._oracles import require


@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize("ttl", [None, 0, 4])
def test_pit_scan(exact, ttl):
    rng = np.random.default_rng(38)
    events = pd.DataFrame(
        {
            "id": rng.integers(4, size=140),
            "t": pd.to_datetime(rng.integers(30, size=140), unit="D", utc=True),
        }
    ).drop_duplicates()
    queries = pd.DataFrame(
        {
            "id": rng.integers(5, size=150),
            "t": pd.to_datetime(rng.integers(-1, 41, size=150), unit="D", utc=True),
        },
        index=rng.integers(15, size=150),
    )
    max_age = None if ttl is None else pd.Timedelta(days=ttl)
    actual = timeseries.pit_asof_indexer(
        events,
        queries,
        by="id",
        known_at="t",
        as_of="t",
        allow_exact_matches=exact,
        max_age=max_age,
    )
    expected = []
    rows = list(events.itertuples(index=False))
    for k, t in queries.itertuples(index=False):
        matches = [
            (s, i)
            for i, (key, s) in enumerate(rows)
            if k == key and (s < t or (exact and s == t)) and (max_age is None or t - s <= max_age)
        ]
        expected.append(max(matches)[1] if matches else None)
    pd.testing.assert_series_equal(
        actual, pd.Series(expected, index=queries.index, dtype="Int64", name="event")
    )


@pytest.mark.parametrize("seed", range(5))
def test_reference_calculations(seed):
    stats = require("scipy.stats")
    sm = require("statsmodels.api")
    adjust = require("statsmodels.stats.multitest").multipletests
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.normal(size=(35, 5)))
    y = pd.Series(rng.normal(size=35))
    w = pd.Series(rng.lognormal(size=35))
    np.testing.assert_allclose(
        attribution.cross_sectional_wls(y, x, w), sm.WLS(y, x, weights=w).fit().params, atol=1e-13
    )
    s = np.linalg.svd(x - x.mean(), compute_uv=False)
    assert risk.leading_eigenvalue_share(x.cov().to_numpy()) == pytest.approx(s[0] ** 2 / (s @ s))
    p = rng.uniform(size=40).round(3) / 15
    for method in ["bonferroni", "holm"]:
        ref = adjust(np.r_[p, np.ones(7)], method=method)[1][: len(p)]
        np.testing.assert_allclose(
            evaluation.familywise_adjust(p, method=method, total_trials=47), ref
        )

    arr = rng.integers(-3, 4, size=(12, 19)).astype(float)
    arr[rng.random(arr.shape) < 0.18] = np.nan
    g = rng.integers(0, 6, size=arr.shape)
    groups = pd.DataFrame(g)
    panel = pd.DataFrame(arr)
    ranks = stats.rankdata(arr, axis=1, nan_policy="omit")
    ac = evaluation.factor_rank_autocorrelation(panel, lag=2)
    breadth = evaluation.market_breadth(panel)
    ret = evaluation.group_forward_returns(groups, panel, n_groups=5, missing="omit")
    turn = evaluation.quantile_turnover(groups, n_groups=5, lag=2)
    sets = defaultdict(set)
    for i, row in enumerate(arr):
        signs = [math.copysign(1, v) for v in row if v and math.isfinite(v)]
        assert breadth[i] == pytest.approx(sum(signs) / len(signs))
        if i >= 2:
            ok = np.isfinite(ranks[i] + ranks[i - 2])
            assert ac[i] == pytest.approx(stats.pearsonr(ranks[i, ok], ranks[i - 2, ok]).statistic)
        for j in range(1, 6):
            members = {k for k in range(len(row)) if g[i, k] == j}
            sets[i, j] = members
            valid = [row[k] for k in members if math.isfinite(row[k])]
            expected = sum(valid) / len(valid) if valid else np.nan
            np.testing.assert_allclose(ret.loc[i, j], expected, atol=1e-14)
            entrants = (
                len(members - sets[i - 2, j]) / len(members) if members and i >= 2 else np.nan
            )
            np.testing.assert_allclose(turn.loc[i, j], entrants)


def test_reference_portfolios():
    a = pd.Series({"x": 0.25, "y": 0.75})
    b = pd.Series({"z": 0.50, "y": 0.50})
    assert portfolio.weight_hhi(a) == 0.625
    assert portfolio.effective_holdings(a) == 1.6
    assert portfolio.active_share(a, b) == 0.50
    assert portfolio.weight_overlap(a, b) == 0.50
    # 25 and 75 become 50 and 60.
    np.testing.assert_allclose(
        portfolio.drift_weights(a, pd.Series({"x": 1.0, "y": -0.2})), [5 / 11, 6 / 11]
    )
