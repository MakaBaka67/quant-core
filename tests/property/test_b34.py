import numpy as np
import pandas as pd
import pytest

from quant_core import attribution, evaluation, portfolio, risk, timeseries


@pytest.mark.parametrize("seed", range(10))
def test_invariances(seed):
    rng = np.random.default_rng(seed)
    a = pd.Series(rng.dirichlet(np.ones(8)))
    b = pd.Series(rng.dirichlet(np.ones(6)), index=range(4, 10))
    assert portfolio.active_share(a, b) + portfolio.weight_overlap(b, a[::-1]) == pytest.approx(1.0)
    assert 1 <= portfolio.effective_holdings(a) <= len(a)
    assert portfolio.weight_hhi(a) == pytest.approx(portfolio.weight_hhi(a[::-1]))
    r, s = pd.Series(rng.uniform(-0.8, 1, 8)), pd.Series(rng.uniform(-0.8, 1, 8))
    np.testing.assert_allclose(
        portfolio.drift_weights(portfolio.drift_weights(a, r), s),
        portfolio.drift_weights(a, (1 + r) * (1 + s) - 1),
    )
    x = pd.DataFrame(rng.normal(size=(8, 3)))
    np.testing.assert_allclose(
        attribution.cross_sectional_wls(r, x, a), attribution.cross_sectional_wls(r, x, a * 1e60)
    )
    cov = x.cov().to_numpy()
    assert risk.leading_eigenvalue_share(cov) == pytest.approx(
        risk.leading_eigenvalue_share(cov * 1e-100)
    )
    np.testing.assert_allclose(evaluation.market_breadth(x), -evaluation.market_breadth(-x))
    np.testing.assert_allclose(
        evaluation.factor_rank_autocorrelation(x), evaluation.factor_rank_autocorrelation(np.exp(x))
    )
    g = pd.DataFrame(evaluation.cross_sectional_quantile_groups(x.to_numpy(), n_groups=2))
    np.testing.assert_allclose(
        evaluation.quantile_turnover(g, n_groups=2),
        evaluation.quantile_turnover(g.iloc[:, ::-1], n_groups=2),
    )
    ret = evaluation.group_forward_returns(g, x, missing="propagate", n_groups=2)
    np.testing.assert_allclose(
        ret, evaluation.group_forward_returns(g, x, missing="omit", n_groups=2)
    )
    holm = evaluation.familywise_adjust(a.to_numpy(), method="holm")
    assert (holm <= evaluation.familywise_adjust(a.to_numpy(), method="bonferroni")).all()


def test_future_revisions_cannot_change_past():
    e = pd.DataFrame({"key": [("a", 1), ("a", 2), ("a", 1)], "date": pd.to_datetime([1, 2, 6])})
    q = e.iloc[:2]

    def match(events):
        return timeseries.pit_asof_indexer(
            events, q, by="key", known_at="date", as_of="date", allow_exact_matches=True
        )

    pd.testing.assert_series_equal(match(e), match(q))
    assert match(e).tolist() == [0, 1]
