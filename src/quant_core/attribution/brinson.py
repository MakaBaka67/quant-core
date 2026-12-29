"""Brinson-Hood-Beebower performance attribution: decomposing portfolio
excess return over a benchmark into allocation, selection, and
interaction effects.

Ports the deterministic core of analysis_v2/backtesting/attribution.py::
brinson_attribution (Brinson, Hood & Beebower 1986) -- the per-period,
per-group effect formulas and their mean-based aggregation are a fixed
textbook decomposition, not a business convention. The source's
DataFrame date/column intersection-and-alignment plumbing is not ported:
this module takes already-aligned ``(n_periods, n_groups)`` numpy arrays,
matching this package's numpy-first convention (align with
pandas -- kept out of quant_core -- before calling).
"""

from __future__ import annotations

import numpy as np

from quant_core._results import BrinsonAttributionResult
from quant_core._validate import require_no_inf


def brinson_attribution(
    portfolio_weights: np.ndarray,
    benchmark_weights: np.ndarray,
    portfolio_returns: np.ndarray,
    benchmark_returns: np.ndarray,
    *,
    method: str = "bhb",
) -> BrinsonAttributionResult:
    """Brinson performance attribution over ``(n_periods, n_groups)``
    weight/return matrices.

    All four inputs must share the same ``(n_periods, n_groups)`` shape.

    Parameters
    ----------
    method : {"bhb", "bf"}
        ``"bhb"`` (default, matching v1.0.x): Brinson-Hood-Beebower (1986),
        ``allocation = (pw - bw) * br``.
        ``"bf"``: Brinson-Fachler (1985),
        ``allocation = (pw - bw) * (br - R_b)`` where ``R_b = sum(bw * br)``.
        In both conventions, ``selection = bw * (pr - br)`` and
        ``interaction = (pw - bw) * (pr - br)``.

    Raises
    ------
    ValueError
        If ``method`` is invalid, shapes disagree, inputs are not 2D,
        or arrays are empty.
    """
    if method not in {"bhb", "bf"}:
        raise ValueError(f"brinson_attribution: method must be 'bhb' or 'bf', got {method!r}")
    pw = np.asarray(portfolio_weights, dtype=float)
    bw = np.asarray(benchmark_weights, dtype=float)
    pr = np.asarray(portfolio_returns, dtype=float)
    br = np.asarray(benchmark_returns, dtype=float)
    shapes = {pw.shape, bw.shape, pr.shape, br.shape}
    if len(shapes) != 1:
        raise ValueError(
            f"portfolio/benchmark weights and returns must share one shape, got {shapes}"
        )
    if pw.ndim != 2 or pw.shape[0] == 0 or pw.shape[1] == 0:
        raise ValueError(
            f"inputs must be non-empty 2D (n_periods, n_groups) arrays, got shape {pw.shape}"
        )
    require_no_inf(pw, "brinson_attribution: portfolio_weights")
    require_no_inf(bw, "brinson_attribution: benchmark_weights")
    require_no_inf(pr, "brinson_attribution: portfolio_returns")
    require_no_inf(br, "brinson_attribution: benchmark_returns")

    active = pw - bw
    active_return = pr - br
    if method == "bf":
        bench_total = np.sum(bw * br, axis=1, keepdims=True)
        allocation = active * (br - bench_total)
    else:
        allocation = active * br
    selection = bw * active_return
    interaction = active * active_return

    portfolio_total_return = float((pw * pr).sum(axis=1).mean())
    benchmark_total_return = float((bw * br).sum(axis=1).mean())

    return BrinsonAttributionResult(
        total_return=portfolio_total_return - benchmark_total_return,
        allocation_return=float(allocation.sum(axis=1).mean()),
        selection_return=float(selection.sum(axis=1).mean()),
        interaction_return=float(interaction.sum(axis=1).mean()),
        allocation_by_group=allocation.mean(axis=0),
        selection_by_group=selection.mean(axis=0),
        interaction_by_group=interaction.mean(axis=0),
    )
