"""Property tests for quant-core v1.1.0 primitives."""

from __future__ import annotations

import numpy as np

from quant_core.evaluation.ic import cross_sectional_quantile_groups, masked_cross_sectional_ic
from quant_core.options.black_scholes import black_scholes_price, implied_volatility
from quant_core.portfolio.projection import project_capped_weights


def test_masked_ic_and_groups_permutation_invariant() -> None:
    rng = np.random.default_rng(2026)
    f = rng.normal(size=(8, 25))
    r = rng.normal(size=(8, 25))
    f[:, [1, 2]] = f[:, [0, 0]]  # inject exact ties
    perm = rng.permutation(25)

    ic_a = masked_cross_sectional_ic(f, r, method="rank")
    ic_b = masked_cross_sectional_ic(f[:, perm], r[:, perm], method="rank")
    assert np.allclose(ic_a, ic_b, equal_nan=True, atol=1e-12)

    g_a = cross_sectional_quantile_groups(f, n_groups=5)
    g_b = cross_sectional_quantile_groups(f[:, perm], n_groups=5)
    assert np.array_equal(g_a[:, perm], g_b)


def test_project_capped_weights_invariants() -> None:
    rng = np.random.default_rng(314)
    ind = np.array(["A"] * 4 + ["B"] * 4 + ["C"] * 4)
    for _ in range(20):
        w = rng.uniform(0.0, 1.0, size=12)
        out = project_capped_weights(
            w, upper_bounds=0.20, group_caps=[(ind, 0.45)], target_sum=1.0, redistribute=True
        )
        assert np.isclose(out.sum(), 1.0, atol=1e-8)
        assert np.all(out >= -1e-12)
        assert np.all(out <= 0.20 + 1e-8)
        for lbl in ("A", "B", "C"):
            assert out[ind == lbl].sum() <= 0.45 + 1e-8


def test_implied_volatility_roundtrip_grid() -> None:
    for sigma in (0.10, 0.25, 0.60, 1.20):
        for opt in ("call", "put"):
            price = black_scholes_price(50.0, 52.0, 0.75, 0.04, sigma, option_type=opt)
            solved = implied_volatility(price, 50.0, 52.0, 0.75, 0.04, option_type=opt)
            assert abs(solved - sigma) < 1e-5
