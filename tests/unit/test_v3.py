"""Rejections, boundary conventions and examples in the 3.0 proposal."""

import numpy as np
import pandas as pd
import pytest

from quant_core import attribution, evaluation, execution, portfolio
from quant_core.evaluation._intervals import label_intervals, purge_overlapping_labels
from quant_core.exceptions import AlignmentError, InfeasibleError, NumericalError
from quant_core.indicators._paired import paired_moments
from quant_core.timeseries._revision import revision_indexer


def test_semantic_exports():
    from quant_core import backtest, timeseries

    assert not hasattr(timeseries, "revision_indexer")
    assert not hasattr(evaluation, "purge_overlapping_labels")
    assert not hasattr(backtest, "reconcile_period")


def test_revision_tie_ttl_and_missing():
    e = pd.DataFrame(
        {
            "asset": ["a", "a"],
            "period": [1, 1],
            "t": pd.to_datetime(["2025-01-01"] * 2),
            "id": [1, 2],
        }
    )
    q = pd.DataFrame(
        {"asset": ["a"] * 4, "period": [1] * 4, "t": pd.date_range("2025-01-01", periods=4)}
    )

    def select(ev, q, priority=None):
        return revision_indexer(
            ev,
            q,
            keys=["asset"],
            period="period",
            known_at="t",
            as_of="t",
            event_id="id",
            priority=priority,
            max_age=pd.Timedelta(days=1),
            allow_exact_matches=False,
        )

    with pytest.raises(ValueError, match="ambiguous"):
        select(e, q)
    r = select(e, q, [("id", False)])
    assert r.reason.tolist() == ["not_visible", "ok", "expired", "expired"]
    assert r.selected_id.iloc[1] == 2
    assert r.age.iloc[1] == pd.Timedelta(days=1)
    assert select(e.iloc[:0], q).position.isna().all()
    assert select(e, q.iloc[:0]).position.empty
    with pytest.raises(TypeError):
        select(e, q.assign(t=q.t.dt.tz_localize("UTC")))
    with pytest.raises(ValueError):
        select(e.assign(id=1), q)


def test_two_clocks():
    s = pd.date_range("2024-01-01", periods=15, tz="Asia/Shanghai")

    def times(*days):
        return pd.Series(s[list(days)])

    labels = label_intervals(
        pd.Index(range(7)),
        times(1, 5, 7, 9, 3, 8, 0),
        times(2, 7, 8, 11, 4, 10, 1),
        times(4, 8, 9, 13, 6, 11, 2),
        label_known_at=times(4, 8, 9, 13, 6, 11, 2),
        allow_same_time_entry=False,
    )

    def audit(mode, cut=None, k=0, train=(0, 1, 2, 3), calendar=s):
        return purge_overlapping_labels(
            pd.Index(train),
            pd.Index([4, 5]),
            labels,
            mode=mode,
            sessions=calendar,
            fit_as_of=cut,
            post_embargo_sessions=k,
        )

    r = audit("retrospective", k=1)
    assert r.kept.tolist() == [2]
    assert r.reason.tolist() == ["overlap", "embargo", "overlap"]
    assert audit("walk_forward", s[2]).kept.empty
    assert audit("walk_forward", s[2], train=(0, 6)).kept.tolist() == [6]
    with pytest.raises(ValueError):
        audit("walk_forward", s[3])
    with pytest.raises(ValueError):
        audit("retrospective", k=4)
    with pytest.raises(ValueError):
        audit("retrospective", train=(4,))
    with pytest.raises(ValueError):
        audit("retrospective", calendar=s.delete(4))


def test_future_endpoints():
    s = pd.date_range("2025-01-01", periods=8)
    series = pd.Series

    def compute(t):
        a = label_intervals(
            pd.Index(["tr", "te"]),
            series(s[[0, 3]]),
            series(s[[1, 4]]),
            series([s[2], t]),
            label_known_at=series([s[2], t]),
            allow_same_time_entry=False,
        )
        return purge_overlapping_labels(
            pd.Index(["tr"]),
            pd.Index(["te"]),
            a,
            mode="walk_forward",
            fit_as_of=s[2],
            sessions=s,
            post_embargo_sessions=0,
        )

    assert compute(pd.NaT).kept.equals(compute(s[7]).kept)
    with pytest.raises(ValueError):
        compute(s[2])


def test_isolated_group_policies():
    g = pd.DataFrame([[1, 1, 1, 2], [1, 1, 1, 0]])
    r = pd.DataFrame([[0.1, np.nan, -0.2, np.nan], [0.2, np.nan, 0.1, np.nan]])
    w = pd.DataFrame([[0.6, 0.3, 0.1, 1], [0.6, 0, 0.1, 1]])

    def calc(policy, threshold=0.7, n=2):
        return evaluation.weighted_group_returns(
            g, r, w, n_groups=2, missing=policy, min_observations=n, min_weight_coverage=threshold
        )

    res = calc("omit")
    assert res.value.loc[0, 1] == pytest.approx(0.04 / 0.7)
    assert res.reason[2].tolist() == ["unobserved", "empty"]
    assert calc("propagate").reason[1].tolist() == ["missing", "ok"]
    assert calc("omit", 0.8).reason.loc[0, 1] == "coverage"
    assert calc("omit", n=3).reason.loc[0, 1] == "insufficient"
    w.iloc[0, 0] = -1
    with pytest.raises(ValueError):
        calc("omit")


@pytest.mark.parametrize(
    "values,origin,status",
    [
        ([], None, "empty"),
        ([0.1, 0.09], 1, "not_reached"),
        ([0, 0.04], None, "nonpositive"),
        ([0.1, np.nan], None, "nonfinite"),
        ([0.1, 0.05], 1, "ok"),
    ],
)
def test_decay_status(values, origin, status):
    d = evaluation.ic_half_life(
        pd.Series(values, index=range(1, len(values) + 1), dtype=float),
        direction=1,
        start="first",
        interpolate=False,
    )
    assert d.status == status and d.origin_lag == origin


def test_decay_and_ir():
    d = evaluation.ic_half_life(
        pd.Series([-0.01, -0.1, -0.1, -0.04], index=range(1, 5)),
        direction=-1,
        start="peak",
        interpolate=False,
    )
    assert d.origin_lag == 2 and d.elapsed == 2
    assert (
        evaluation.ic_half_life(
            pd.Series([0.1, 0.01], index=[1, 3]), direction=1, start="first", interpolate=True
        ).status
        == "gap"
    )

    def ir(x):
        return evaluation.annualized_ic_ir(
            pd.Series(x), periods_per_year=12, ddof=1, min_observations=2, zero_tolerance=1e-9
        )

    assert np.isnan(ir([0.1, 0.1 + 1e-12]))
    assert np.isnan(ir([0.1, np.nan]))
    with pytest.raises(ValueError):
        ir([1, np.inf])


def test_rank_and_constraints():
    x = pd.DataFrame([[1, 1, 0], [1, 1, 0], [1, 0, 1]])

    def fit(rhs=None, **kwargs):
        args = (
            {}
            if rhs is None
            else {
                "equality_matrix": pd.DataFrame([[0, 1, 1]] * len(rhs)),
                "equality_target": pd.Series(rhs),
            }
        )
        return attribution.constrained_factor_returns(
            pd.Series([0.01, 0.03, 0.06]), x, pd.Series([1, 1, 1]), **args, **kwargs
        )

    for rhs in ([0], [0, 0]):
        result = fit(rhs)
        np.testing.assert_allclose(result.coefficients, [0.04, -0.02, 0.02])
        np.testing.assert_allclose(result.residuals, [-0.01, 0.01, 0], atol=1e-15)
    with pytest.raises(InfeasibleError):
        fit([0, 1])
    with pytest.raises(NumericalError):
        fit()
    result = fit(ridge=0.1, penalty_mask=pd.Series([0, 1, 1]))
    assert result.data_rank == 2 and result.solve_rank == 3
    fixed = fit(equality_matrix=pd.DataFrame(np.eye(3)), equality_target=pd.Series([3, 2, 1]))
    assert fixed.free_dim == 0
    np.testing.assert_array_equal(fixed.coefficients, [3, 2, 1])
    with pytest.raises(AlignmentError):
        fit(penalty_mask=pd.Series([1, 1, 0], index=list("cba")))


def test_budget_shortfalls():
    c = pd.DataFrame([[0.75, np.nan]])
    b = pd.Series([0.8])
    r = portfolio.lookthrough_weights(b, c, missing="unallocated")
    assert r.unallocated == pytest.approx(0.4)
    assert r.missing_mask.iloc[0, 1]
    assert r.exposure.iloc[0] == pytest.approx(0.6)
    with pytest.raises(ValueError):
        portfolio.lookthrough_weights(b, c, missing="raise")
    with pytest.raises(ValueError):
        portfolio.lookthrough_weights(b, c.fillna(0.4), missing="raise")
    assert portfolio.constraint_residuals(b, budget=1).turnover is None
    with pytest.raises(ValueError):
        portfolio.constraint_residuals(b, budget=1, turnover_limit=0.1)
    with pytest.raises(AlignmentError):
        portfolio.constraint_residuals(b, budget=1, upper=pd.Series({"x": 1.0}))


def test_exact_lots():
    assert execution.net_trade_quantities([], asset_keys=[]).net.empty
    big = 2**55 + 7
    r = execution.net_trade_quantities([big, -big + 3, 1, -1], asset_keys=list("aabb"))
    assert r.net.tolist() == [3, 0] and r.internally_matched.tolist() == [big - 3, 1]
    with pytest.raises(ValueError):
        execution.net_trade_quantities([1, np.nan], asset_keys=list("ab"))


def test_pairwise_moments():
    x = np.array([[1, 1], [2, 1], [np.nan, 1], [4, 1]])
    y = np.array([[2, 1], [np.nan, 2], [6, 3], [8, 4]])

    def run(window, budget=400):
        return paired_moments(
            x + 1e10, y, window=window, min_periods=2, ddof=1, workspace_bytes=budget
        )

    cov, corr = run(4)
    assert cov[-1, 0] == 9 and corr[-1, 0] == pytest.approx(1)
    assert np.isnan(corr[:, 1]).all()
    np.testing.assert_allclose(cov, run(4, 1024)[0], equal_nan=True)
    assert np.isnan(run(3)[0][-1, 0])
    with pytest.raises(MemoryError):
        run(4, 1)
