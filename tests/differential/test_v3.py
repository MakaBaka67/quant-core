"""Independent references: KKT, direct enumeration, scalar sums and closed forms."""

from __future__ import annotations

import math
from statistics import mean, stdev

import numpy as np
import pandas as pd
import pytest

from quant_core import attribution as at
from quant_core import evaluation as ev
from quant_core import execution as ex
from quant_core import portfolio as pf
from quant_core.timeseries._revision import revision_indexer


@pytest.mark.parametrize("ridge", [0.0, 0.5])
def test_kkt_and_scaling(ridge):
    rng = np.random.default_rng(511)
    x = rng.normal(size=(40, 6))
    y = rng.normal(size=40)
    w = rng.uniform(0.2, 2, size=40)
    c = rng.normal(size=(2, 6))
    d = np.array([0.3, -0.3])
    mask = np.array([0, 1, 1, 1, 1, 1])
    a = x.T @ (w[:, None] * x) + ridge * np.diag(mask)
    ref = np.linalg.solve(np.block([[a, c.T], [c, np.zeros((2, 2))]]), np.r_[x.T @ (w * y), d])[:6]
    for scale in (1.0, 7.0):
        fit = at.constrained_factor_returns(
            pd.Series(y),
            pd.DataFrame(x),
            pd.Series(w * scale),
            equality_matrix=pd.DataFrame(c),
            equality_target=pd.Series(d),
            ridge=ridge * scale,
            penalty_mask=pd.Series(mask),
        )
        np.testing.assert_allclose(fit.coefficients, ref, atol=1e-12)
        np.testing.assert_allclose(fit.constraint_error, 0, atol=1e-12)
        np.testing.assert_allclose(fit.residuals + fit.fitted, y, atol=1e-12)
        assert fit.data_rank == fit.solve_rank == fit.free_dim == 4
    raw = [pd.Series(y), pd.DataFrame(x), pd.Series(w)]
    np.testing.assert_allclose(
        at.constrained_factor_returns(*raw).coefficients, at.cross_sectional_wls(*raw), atol=1e-12
    )


def test_random_formation_and_statistics():
    rng = np.random.default_rng(49)
    g = pd.DataFrame(rng.integers(0, 5, size=(20, 30)))
    w = pd.DataFrame(rng.integers(0, 8, size=g.shape))
    r = pd.DataFrame(rng.normal(size=g.shape)).mask(rng.random(size=g.shape) < 0.25)
    result = ev.weighted_group_returns(
        g, r, w, n_groups=4, missing="omit", min_observations=2, min_weight_coverage=0.5
    )
    for i in range(len(g)):
        for j in range(1, 5):
            selected = [k for k in g if g.loc[i, k] == j and w.loc[i, k] > 0]
            seen = [k for k in selected if pd.notna(r.loc[i, k])]
            den = sum(w.loc[i, k] for k in seen)
            full = sum(w.loc[i, k] for k in selected)
            expected = (
                sum(w.loc[i, k] * r.loc[i, k] for k in seen) / den
                if len(seen) >= 2 and 2 * den >= full
                else np.nan
            )
            assert result.n_observed.loc[i, j] == len(seen)
            assert result.n_formed.loc[i, j] == len(selected)
            assert result.value.loc[i, j] == pytest.approx(expected, nan_ok=True)
    values = [0.08, 0.06, 0.03, 0.02]
    assert ev.annualized_ic_ir(
        pd.Series([*values, np.nan]),
        ddof=1,
        periods_per_year=252,
        min_observations=2,
        zero_tolerance=0,
    ) == pytest.approx(mean(values) * math.sqrt(252) / stdev(values))
    decay = ev.ic_half_life(
        pd.Series(values, index=range(1, 5)), direction=1, start="first", interpolate=True
    )
    assert decay.crossing_lag == pytest.approx(8 / 3)
    assert decay.elapsed == pytest.approx(5 / 3)


@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("age", [None, pd.Timedelta(3, "D")])
def test_point_in_time_against_truncation(exact, age):
    rng = np.random.default_rng(193)

    def frame(n):
        return pd.DataFrame(
            {
                "asset": rng.integers(0, 4, n),
                "period": rng.integers(1, 4, n),
                "time": pd.to_datetime(rng.integers(1, 24, n), unit="D"),
            }
        )

    e = frame(60).assign(id=np.arange(60) + 2**54, flag=rng.integers(0, 2, 60))
    q = frame(90)
    q.index = [1] * len(q)
    expected = []
    for row in q.itertuples():
        records = [
            r
            for r in e.itertuples()
            if (r.asset, r.period) == (row.asset, row.period)
            and (r.time < row.time or (exact and row.time == r.time))
        ]
        live = [r for r in records if age is None or row.time - r.time <= age]
        expected.append(
            max(live, key=lambda r: (r.flag, r.time, -r.id)).id
            if live
            else ("expired" if records else "not_visible")
        )
    for events in (e, e.sample(frac=1, random_state=311)):
        result = revision_indexer(
            events,
            q,
            keys=["asset"],
            period="period",
            known_at="time",
            event_id="id",
            as_of="time",
            allow_exact_matches=exact,
            priority=[("flag", False), ("time", False), ("id", True)],
            max_age=age,
        )
        assert result.position.index.equals(q.index)
        assert result.selected_id.where(result.position.notna(), result.reason).tolist() == expected
        for k, pos in enumerate(result.position):
            if pd.notna(pos):
                assert events.id.iloc[pos] == expected[k]


def test_conservation_and_violations():
    b = pd.Series([0.6, 0.4])
    c = pd.DataFrame([[0.5, 0.5, 0], [0, 0.75, 0.25]])
    pos = pf.lookthrough_weights(b, c, missing="raise")
    np.testing.assert_allclose(pos.exposure, [0.3, 0.6, 0.1])
    report = pf.constraint_residuals(
        pos.exposure,
        budget=1,
        upper=0.5,
        lower=0.2,
        max_abs_weights=0.45,
        previous_weights=pd.Series([0.5, 0.2, 0.3]),
        turnover_limit=0.15,
        exposure_matrix=pd.DataFrame([[1, 0], [1, 1], [0, 1]]),
        exposure_bounds=pd.DataFrame({"lower": [0.4, 0.8], "upper": [0.7, 1]}),
        frozen_weights=pd.Series({0: 0.5}),
    )
    np.testing.assert_allclose(report.exposure_violation, [[0, 0.2], [0.1, 0]])
    np.testing.assert_allclose(report.lower_violation, [0, 0, 0.1])
    np.testing.assert_allclose(report.upper_violation, [0, 0.1, 0])
    np.testing.assert_allclose(report.absolute_violation, [0, 0.15, 0])
    assert report.turnover_violation == pytest.approx(0.25)
    assert report.frozen_error[0] == pytest.approx(-0.2)
    rng = np.random.default_rng(29)
    keys = rng.integers(0, 7, 130)
    qty = rng.integers(-500, 501, len(keys))
    tx = ex.net_trade_quantities(qty, asset_keys=keys)
    for k in set(keys):
        q = qty[keys == k]
        assert tx.net[k] == q.sum()
        assert tx.gross[k] == abs(q).sum()
        assert tx.gross[k] == abs(tx.net[k]) + 2 * tx.internally_matched[k]
