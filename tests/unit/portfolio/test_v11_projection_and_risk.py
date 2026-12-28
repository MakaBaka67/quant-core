"""Unit tests for constrained simplex projection, rank buffer, and dual-Gram Ledoit-Wolf."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.exceptions import InfeasibleError
from quant_core.portfolio.projection import project_capped_weights
from quant_core.risk.covariance import ledoit_wolf_correlation_shrinkage
from quant_core.risk.exposure import historical_cvar
from quant_core.signals.ranking import rank_buffer_selection


def test_project_capped_weights_box_and_dual_groups() -> None:
    w = np.array([0.5, 0.3, 0.1, 0.05, 0.05])
    ind = np.array(["A", "A", "B", "B", "C"])
    cls = np.array(["X", "Y", "X", "Y", "Y"])
    out = project_capped_weights(
        w,
        upper_bounds=0.30,
        group_caps=[(ind, 0.45), (cls, 0.60)],
        target_sum=1.0,
        redistribute=True,
    )
    assert np.isclose(out.sum(), 1.0, atol=1e-9)
    assert np.all(out <= 0.30 + 1e-9)
    assert out[ind == "A"].sum() <= 0.45 + 1e-9
    assert out[cls == "Y"].sum() <= 0.60 + 1e-9

    # Non-redistributing cap-to-cash leaves clipped excess unallocated.
    cash_out = project_capped_weights(
        w,
        upper_bounds=0.25,
        group_caps=[(ind, 0.40)],
        target_sum=1.0,
        redistribute=False,
    )
    assert np.all(cash_out <= 0.25 + 1e-12)
    assert cash_out[ind == "A"].sum() <= 0.40 + 1e-12
    assert cash_out.sum() < 1.0

    # Infeasible handling modes.
    with pytest.raises(InfeasibleError):
        project_capped_weights(w, upper_bounds=0.10, target_sum=1.0, infeasible="raise")
    p_cash = project_capped_weights(w, upper_bounds=0.10, target_sum=1.0, infeasible="cash")
    assert p_cash.sum() == pytest.approx(0.50, abs=1e-12)
    p_relax = project_capped_weights(w, upper_bounds=0.10, target_sum=1.0, infeasible="relax")
    assert p_relax.sum() == pytest.approx(1.0, abs=1e-9)


def test_rank_buffer_selection_determinism_and_caps() -> None:
    scores = pd.Series({"A": 5.0, "B": 4.0, "C": 3.5, "D": 3.0, "E": 2.0, "F": np.nan})
    groups = pd.Series({"A": "G1", "B": "G1", "C": "G1", "D": "G2", "E": "G3"})
    # Without group cap: keep incumbent D (rank 3 < buffer_rank 4) and fill with A, B.
    sel = rank_buffer_selection(scores, incumbents=["D"], top_k=3, buffer_rank=4)
    assert sel == ["D", "A", "B"]

    # With max_per_group=1: D (G2) kept, A (G1) added, B/C blocked, E (G3) fills.
    sel_grp = rank_buffer_selection(
        scores, incumbents=["D"], top_k=3, buffer_rank=4, group_labels=groups, max_per_group=1
    )
    assert sel_grp == ["D", "A", "E"]

    # max_replace=0 retains out-of-buffer incumbent E.
    sel_rep = rank_buffer_selection(scores, incumbents=["E"], top_k=2, buffer_rank=2, max_replace=0)
    assert "E" in sel_rep and len(sel_rep) == 2


def test_ledoit_wolf_dual_matches_dense_and_cvar_tol() -> None:
    rng = np.random.default_rng(123)
    x = rng.normal(size=(25, 80))
    shrunk, delta = ledoit_wolf_correlation_shrinkage(x)
    assert shrunk.shape == (80, 80)
    assert np.allclose(shrunk, shrunk.T, atol=1e-12)
    assert np.allclose(np.diag(shrunk), 1.0, atol=1e-12)
    assert 0.0 <= delta <= 1.0

    # Verify dual-Gram identity against O(T * N^2) dense pi_sum.
    z = (x - x.mean(axis=0)) / x.std(axis=0, ddof=0)
    t_len, n_cols = z.shape
    s = (z.T @ z) / t_len
    np.fill_diagonal(s, 1.0)
    sq = z * z
    pi_dense = float(np.sum(sq.T @ sq)) / (t_len**2) - float(np.sum(s * s)) / t_len
    row_sq = np.sum(sq, axis=1)
    pi_dual = float(np.sum(row_sq * row_sq)) / (t_len**2) - float(np.sum(s * s)) / t_len
    assert pi_dual == pytest.approx(pi_dense, rel=1e-12)

    r = np.linspace(-0.1, 0.1, 21)
    cvar0 = historical_cvar(r, level=0.95)
    cvar_tol = historical_cvar(r, level=0.95, boundary_tolerance=1e-15)
    assert cvar_tol >= cvar0 - 1e-12
