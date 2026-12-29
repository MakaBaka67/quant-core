"""Regression checks for the numerical fixes in v2.0.0."""

import numpy as np
import pandas as pd
import pytest

from quant_core.backtest import rebalance_backtest
from quant_core.exceptions import InfeasibleError
from quant_core.factors import fwl_neutralize
from quant_core.portfolio import project_capped_weights
from quant_core.signals import rank_buffer_selection


def test_later_target_cannot_rewrite_earlier_nav():
    dates = pd.date_range("2026-01-05", periods=4)
    prices = pd.DataFrame({"A": [100.0, 110.0, 111.0, 111.0]}, index=dates)
    weights = pd.DataFrame({"A": [0.0] * 4}, index=dates)
    before = rebalance_backtest(prices, weights, frequency="3D").nav.copy()
    weights.iloc[2, 0] = 1.0
    after = rebalance_backtest(prices, weights, frequency="3D").nav
    pd.testing.assert_series_equal(before.iloc[:2], after.iloc[:2])


@pytest.mark.parametrize("mode", ["cash", "raise", "relax"])
def test_overlap_has_exact_feasible_solution(mode):
    # A+B <= .5 and A+C <= .5, A+B+C = 1 and A >= 0 force A=0, B=C=.5.
    caps = [
        (np.array(["x", "x", "other"]), {"x": 0.5}),
        (np.array(["y", "other", "y"]), {"y": 0.5}),
    ]
    result = project_capped_weights(np.array([0.8, 0.1, 0.1]), group_caps=caps, infeasible=mode)
    np.testing.assert_allclose(result, [0.0, 0.5, 0.5], atol=1e-10, rtol=0)


def test_cash_policy_never_exceeds_total_budget():
    with pytest.raises(InfeasibleError):
        project_capped_weights(np.array([0.5, 0.5]), lower_bounds=0.6)


def test_empty_scores_preserve_forced_holding():
    result = rank_buffer_selection(
        pd.Series(dtype=float), incumbents=["A"], forced_hold=["A"], top_k=1, buffer_rank=1
    )
    assert result == ["A"]


def test_missing_eligibility_cannot_silently_admit_asset():
    panel = pd.DataFrame([[1.0, 3.0, 101.0]])
    mask = pd.DataFrame([[True, True, np.nan]])
    result = fwl_neutralize(panel, eligible=mask, min_cross_section=2)
    np.testing.assert_allclose(result.to_numpy(), [[-1.0, 1.0, np.nan]], equal_nan=True)


@pytest.mark.parametrize("frequency", ["3D", "W", "MS", "ME"])
def test_appending_targets_preserves_nav_and_turnover_prefix(frequency):
    dates = pd.date_range("2026-01-01", periods=65)
    prices = pd.DataFrame({"A": np.arange(100.0, 165.0)}, index=dates)
    targets = pd.DataFrame({"A": np.arange(65) % 3 / 2.0}, index=dates)
    full = rebalance_backtest(prices, targets, frequency=frequency)
    for end in [2, 4, 30, 31, 32, 57]:
        prefix = rebalance_backtest(prices.iloc[:end], targets.iloc[:end], frequency=frequency)
        for name in ("nav", "turnover"):
            pd.testing.assert_series_equal(getattr(full, name).iloc[:end], getattr(prefix, name))


def test_month_end_afternoon_cannot_trade_at_midnight():
    dates = pd.to_datetime(["2026-01-30", "2026-01-31", "2026-02-01"])
    prices = pd.DataFrame({"A": [10.0, 12.0, 15.0]}, index=dates)
    target = pd.DataFrame({"A": [1.0]}, index=[pd.Timestamp("2026-01-31 15:00")])
    result = rebalance_backtest(prices, target, frequency="ME")
    assert result.nav.tolist() == [1.0, 1.0, 1.0]


@pytest.mark.parametrize("redistribute", [True, False])
def test_group_cap_cannot_silently_override_mandatory_lower_bounds(redistribute):
    with pytest.raises(InfeasibleError):
        project_capped_weights(
            np.array([0.5, 0.5]),
            lower_bounds=0.25,
            group_caps=[(np.array(["X", "X"]), 0.4)],
            redistribute=redistribute,
        )


def test_nullable_selection_and_eligibility():
    scores = pd.Series([pd.NA, 1.0], index=["A", "B"], dtype="Float64")
    assert rank_buffer_selection(scores, ["A"], forced_hold=["A"], top_k=2, buffer_rank=2) == [
        "A",
        "B",
    ]
    panel = pd.DataFrame([[1.0, 3.0, 101.0]])
    eligible = pd.DataFrame([[True, True, pd.NA]], dtype="boolean")
    result = fwl_neutralize(panel, eligible=eligible, min_cross_section=2)
    np.testing.assert_allclose(result.to_numpy(), [[-1.0, 1.0, np.nan]], equal_nan=True)


def test_sellability_keeps_relative_default_even_when_reference_uses_fixed_band():
    from quant_core.market_rules import is_sellable

    prices = [10.008, 10.012]
    assert is_sellable(prices, down_limit=[10.0, 10.0]).tolist() == [False, True]


def test_disjoint_caps_keep_cash_and_relax_only_when_requested():
    w = np.array([0.25, 0.25, 0.5])
    caps = [(np.array(["x", "x", "y"]), 0.4)]
    np.testing.assert_allclose(project_capped_weights(w, group_caps=caps), [0.2, 0.2, 0.4])
    np.testing.assert_allclose(project_capped_weights(w, group_caps=caps, infeasible="relax"), w)
    with pytest.raises(InfeasibleError):
        project_capped_weights(w, group_caps=caps, infeasible="raise")


def test_mixed_lots_and_small_two_sided_probabilities():
    from quant_core.evaluation.significance import ic_significance, newey_west_tstat
    from quant_core.evaluation.stats import student_t_two_sided_pvalue
    from quant_core.execution import net_trade_quantities

    for sign in [1, -1]:
        amounts = [sign * (2**53 + 1), -sign * 2**53, -sign * 0.5]
        assert net_trade_quantities(amounts, asset_keys=["A"] * 3).net["A"] == sign * 0.5
    series = pd.Series([0.0, 0.10] * 60)
    for fn in (ic_significance, newey_west_tstat):
        stat, prob = fn(series)
        assert prob > 0
        assert prob == pytest.approx(student_t_two_sided_pvalue(stat, df=119), abs=0.0)
