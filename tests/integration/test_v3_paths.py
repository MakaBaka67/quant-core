"""Synthetic release gates. Keep account verification on the application side."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core import evaluation, execution, factors, portfolio
from quant_core.timeseries._revision import revision_indexer


def test_historical_revision_path():
    e = pd.DataFrame(
        {
            "ticker": ["a"] * 3,
            "period": [1, 2, 1],
            "id": [11, 12, 13],
            "income": [10, 26, 12],
            "time": pd.to_datetime(["2024-04-30", "2024-08-31", "2024-09-15"]),
        }
    )

    def replay(events, day, exact):
        q = pd.DataFrame({"ticker": ["a"] * 2, "period": [1, 2], "cut": pd.to_datetime([day, day])})
        selected = revision_indexer(
            events,
            q,
            keys=["ticker"],
            period="period",
            known_at="time",
            event_id="id",
            as_of="cut",
            priority=None,
            allow_exact_matches=exact,
        )
        ytd = events.iloc[selected.position.to_numpy(int)].income.reset_index(drop=True)
        single = factors.cumulative_to_quarterly(ytd, is_period_start=pd.Series([True, False]))
        assert factors.trailing_twelve_months(single).isna().all()
        return selected.selected_id.tolist(), single.iloc[1]

    old = replay(e.iloc[:2], "2024-09-01", True)
    assert old == ([11, 12], 16)
    assert replay(e, "2024-09-01", True) == old
    assert replay(e, "2024-09-15", False) == old
    assert replay(e, "2024-09-15", True) == ([13, 12], 14)
    assert (
        replay(
            e.assign(time=e.time.replace(pd.Timestamp("2024-09-15"), pd.Timestamp("2024-08-30"))),
            "2024-09-01",
            True,
        )
        != old
    )
    scores = np.array([[old[1], 15, 17, 18]], dtype=float)
    g = evaluation.cross_sectional_quantile_groups(scores, n_groups=2)
    returns = pd.DataFrame([[0.1, 0.02, 0.04, np.nan]])
    path = evaluation.weighted_group_returns(
        pd.DataFrame(g),
        returns,
        pd.DataFrame([[0.3, 0.3, 0.2, 0.2]]),
        n_groups=2,
        missing="omit",
        min_observations=1,
        min_weight_coverage=0.5,
    )
    np.testing.assert_allclose(path.value, [[0.06, 0.04]])
    assert path.n_formed.iloc[0, 1] == 2
    assert not np.array_equal(
        g,
        evaluation.cross_sectional_quantile_groups(
            scores, n_groups=2, mask=returns.notna().to_numpy()
        ),
    )


def _check(q0, c0, p0, q1, c1, p1, fills, independent_equity, flow=0, dividend=0):
    """Single-asset integer-money fixture. Quantities and cash checked separately."""
    assert len({i for i, *_ in fills}) == len(fills)
    fee = sum(f for _, _, _, f in fills)
    assert q1 == q0 + sum(q for _, q, _, _ in fills)
    assert c1 == c0 - sum(q * p for _, q, p, _ in fills) - fee + flow + dividend
    trading = sum(q * (p1 - p) for _, q, p, _ in fills)
    assert independent_equity == c1 + q1 * p1
    assert independent_equity - (c0 + q0 * p0) - flow == q0 * (p1 - p0) + trading + dividend - fee


def test_ledger_replay():
    pos = portfolio.lookthrough_weights(
        pd.Series([0.6, 0.4]), pd.DataFrame([[0.5, 0.5, 0], [0, 0.75, 0.25]]), missing="raise"
    )
    report = portfolio.constraint_residuals(pos.exposure, budget=1, upper=0.65)
    assert not report.upper_violation.any()
    request = execution.net_trade_quantities([10, -6], asset_keys=["a", "a"])
    assert request.net["a"] == 4
    fills = [(1, 2, 102, 1)]
    _check(10, 500, 100, 12, 295, 105, fills, 1555)
    for qty, cash, actual, nav in [
        (13, 190, fills, 1555),
        (12, 296, fills, 1556),
        (12, 295, fills * 2, 1555),
        (12, 295, fills, 1556),
    ]:
        with pytest.raises(AssertionError):
            _check(10, 500, 100, qty, cash, 105, actual, nav)
    _check(0, 200, 100, 0, 210, 110, [(1, 1, 100, 0), (2, -1, 110, 0)], 210)
    _check(1, 100, 100, 1, 112, 105, [], 217, flow=10, dividend=2)


@pytest.mark.parametrize("n", [50, 500])
def test_large_tail_fit_independent_residuals(n):
    pytest.importorskip("cvxpy")
    a = np.random.default_rng(n).normal(scale=0.02, size=(64, n))
    idx = np.arange(n)
    e = np.column_stack((idx % 2 == 0, idx % 3 == 1)).astype(float)
    previous = np.ones(n) / n
    r = portfolio.minimum_cvar_weights(
        a,
        level=0.9,
        exposure_matrix=e,
        exposure_bounds={0: (0.2, 0.65), 1: (0.15, 0.55)},
        previous_weights=previous,
        turnover_limit=0.3,
        weight_bounds=(0, 3 / n),
    )
    report = portfolio.constraint_residuals(
        pd.Series(r.weights),
        budget=1,
        lower=0,
        upper=3 / n,
        exposure_matrix=pd.DataFrame(e),
        exposure_bounds=pd.DataFrame({"lower": [0.2, 0.15], "upper": [0.65, 0.55]}),
        previous_weights=pd.Series(previous),
        turnover_limit=0.3,
    )
    assert r.converged
    assert (
        max(
            abs(report.budget_error),
            report.turnover_violation,
            report.lower_violation.max(),
            report.upper_violation.max(),
            report.exposure_violation.to_numpy().max(),
        )
        <= 1e-6
    )
    losses = np.sort(-a @ r.weights)[::-1]
    assert r.objective_value == pytest.approx((sum(losses[:6]) + 0.4 * losses[6]) / 6.4, abs=1e-8)
