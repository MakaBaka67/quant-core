"""Constrained simplex weight projection with box and simultaneous group caps.

Lightweight, zero-cvxpy projection primitive supporting both redistributing
water-filling (keeping ``sum(w) == target_sum`` whenever feasible) and
non-redistributing cap-to-cash scaling (leaving clipped excess unallocated).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from quant_core._validate import require_finite, require_non_negative
from quant_core.exceptions import InfeasibleError, NumericalError

GroupCapSpec = tuple[np.ndarray, Mapping[object, float] | float]


def _normalize_group_constraints(
    n: int,
    group_caps: Sequence[GroupCapSpec],
) -> list[tuple[np.ndarray, float]]:
    """Expand ``group_caps`` partitions into a flat list of ``(mask, cap)``."""
    constraints: list[tuple[np.ndarray, float]] = []
    for part_idx, (raw_labels, cap_spec) in enumerate(group_caps):
        labels = np.asarray(raw_labels, dtype=object)
        if labels.ndim != 1 or labels.shape[0] != n:
            raise ValueError(
                f"project_capped_weights: group_caps[{part_idx}] labels must be 1D of "
                f"length {n}, got shape {labels.shape}"
            )
        if isinstance(cap_spec, Mapping):
            for label, raw_cap in cap_spec.items():
                cap = float(raw_cap)
                require_non_negative(
                    cap, f"project_capped_weights: group_caps[{part_idx}][{label!r}]"
                )
                mask = labels == label
                if bool(mask.any()):
                    constraints.append((mask, cap))
        else:
            cap = float(cap_spec)
            require_non_negative(cap, f"project_capped_weights: group_caps[{part_idx}] cap")
            seen: list[object] = []
            for val in labels:
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    continue
                if val not in seen:
                    seen.append(val)
            for label in seen:
                mask = labels == label
                constraints.append((mask, cap))
    return constraints


def _scale_group_down(
    w: np.ndarray,
    mask: np.ndarray,
    cap: float,
    lb: np.ndarray,
) -> None:
    """Scale entries in ``mask`` down so their sum does not exceed ``cap``."""
    cur_sum = float(np.sum(w[mask]))
    if cur_sum <= cap:
        return
    lb_sum = float(np.sum(lb[mask]))
    excess = w[mask] - lb[mask]
    excess_sum = float(np.sum(excess))
    if excess_sum > 0.0:
        scale = max(0.0, (cap - lb_sum) / excess_sum)
        w[mask] = lb[mask] + excess * scale


def _max_investment(
    lb: np.ndarray,
    ub: np.ndarray,
    constraints: list[tuple[np.ndarray, float]],
    target: float,
    tol: float,
) -> np.ndarray:
    """Maximize invested weight when proportional filling stalls.

    After subtracting mandatory holdings, zero is a feasible starting
    point. A bounded-variable simplex lets us *reduce* a holding shared
    by two saturated groups to make room in both. Keep box limits as
    variable bounds, not an n-by-n identity matrix. The last row stores
    negative reduced costs. A complemented variable measures distance
    from its upper bound instead of its lower bound.
    """
    n = lb.size
    m = len(constraints) + 1
    table = np.empty((m + 1, n + 1))
    for row, (mask, cap) in enumerate(constraints):
        table[row, :-1] = mask
        table[row, -1] = max(0.0, cap - float(lb[mask].sum()))
    table[m - 1, :-1] = 1.0
    table[m - 1, -1] = max(0.0, target - float(lb.sum()))
    table[m, :-1] = -1.0
    table[m, -1] = 0.0

    bounds = np.r_[ub - lb, np.full(m, np.inf)]
    flipped = np.zeros(n + m, dtype=bool)
    basic = np.arange(n, n + m)  # Initially the group and budget slacks.
    nonbasic = np.arange(n)
    eps = 64 * np.finfo(float).eps
    for _ in range(20 * (m + n)):
        candidates = np.flatnonzero((table[m, :-1] < -eps) & (bounds[nonbasic] > 0))
        if not candidates.size:
            break
        # Bland's rule resolves degenerate vertices deterministically.
        j = candidates[np.argmin(nonbasic[candidates])]
        entering = nonbasic[j]
        direction = table[:m, j]
        b = table[:m, -1]
        steps = np.full(m, np.inf)
        down = direction > eps
        up = direction < -eps
        steps[down] = b[down] / direction[down]
        steps[up] = (bounds[basic[up]] - b[up]) / -direction[up]
        np.maximum(steps, 0.0, out=steps)
        step = steps.min()
        if bounds[entering] < step:
            # Entering variable reaches its other bound without a pivot.
            table[:, -1] -= table[:, j] * bounds[entering]
            table[:, j] *= -1
            flipped[entering] = ~flipped[entering]
            continue
        if not np.isfinite(step):
            raise NumericalError("project_capped_weights: unstable budget constraint")
        ties = np.flatnonzero(steps == step)
        i = ties[np.argmin(basic[ties])]
        leaving = basic[i]
        if up[i]:
            table[i] *= -1
            table[i, -1] += bounds[leaving]
            flipped[leaving] = ~flipped[leaving]

        # Exchange the entering column with the leaving basic variable.
        col = table[:, j].copy()
        table[:, j] = 0.0
        table[i, j] = 1.0
        table[i] /= col[i]
        col[i] = 0.0
        table -= col[:, None] * table[i]
        basic[i], nonbasic[j] = entering, leaving
    else:
        raise NumericalError("project_capped_weights: feasibility search did not converge")

    values = np.zeros(n + m)
    values[basic] = table[:m, -1]
    values[flipped] = bounds[flipped] - values[flipped]
    result = np.clip(lb + values[:n], lb, ub)
    if (
        not np.isfinite(result).all()
        or result.sum() > target + tol
        or any(result[mask].sum() > cap + tol for mask, cap in constraints)
    ):
        raise NumericalError("project_capped_weights: residual constraint violation")
    return result


def project_capped_weights(
    weights: np.ndarray,
    *,
    lower_bounds: np.ndarray | float = 0.0,
    upper_bounds: np.ndarray | float | None = None,
    group_caps: Sequence[GroupCapSpec] = (),
    target_sum: float = 1.0,
    redistribute: bool = True,
    infeasible: str = "cash",
    max_iterations: int = 100,
    tolerance: float = 1e-12,
) -> np.ndarray:
    """Project non-negative portfolio weights onto box and group-cap constraints.

    Parameters
    ----------
    weights : np.ndarray
        1D finite non-negative desired weights, shape ``(n,)``.
    lower_bounds : np.ndarray | float
        Elementwise lower bounds (default ``0.0``).
    upper_bounds : np.ndarray | float | None
        Elementwise upper bounds (defaults to ``target_sum``).
    group_caps : Sequence[tuple[np.ndarray, Mapping[object, float] | float]]
        Zero or more group partitions ``(labels_1d, cap_or_mapping)`` whose
        within-group weight sums must not exceed their respective caps.
        Multiple simultaneous (even overlapping) partitions are supported.
    target_sum : float
        Target total weight (default ``1.0``).
    redistribute : bool
        When ``True`` (default), proportionally redistributes clipped excess
        to unconstrained assets/groups to meet ``target_sum`` whenever feasible.
        When ``False``, clips exceeding assets/groups down without boosting
        others (excess remains unallocated in cash).
    infeasible : {"cash", "relax", "raise"}
        Handling when box/group constraints cannot reach ``target_sum``:
        ``"cash"`` leaves residual unallocated (``sum <= target_sum``);
        ``"relax"`` proportionally relaxes upper/group caps so
        ``sum == target_sum``; ``"raise"`` raises :class:`InfeasibleError`.
        Mandatory lower bounds exceeding the budget always raise. A group
        cap below its mandatory holdings raises unless explicitly relaxed.
        If proportional redistribution stalls, a bounded simplex checks
        feasibility before any cap is relaxed.
    """
    if infeasible not in {"cash", "relax", "raise"}:
        raise ValueError(
            f"project_capped_weights: infeasible must be 'cash', 'relax', or 'raise', "
            f"got {infeasible!r}"
        )
    if max_iterations < 1:
        raise ValueError(
            f"project_capped_weights: max_iterations must be >= 1, got {max_iterations!r}"
        )
    if tolerance <= 0.0 or not np.isfinite(tolerance):
        raise ValueError(
            f"project_capped_weights: tolerance must be finite and > 0, got {tolerance!r}"
        )
    w_in = np.asarray(weights, dtype=float)
    if w_in.ndim != 1:
        raise ValueError(f"project_capped_weights: weights must be 1D, got shape {w_in.shape}")
    require_finite(w_in, "project_capped_weights: weights")
    require_non_negative(w_in, "project_capped_weights: weights")
    require_finite(target_sum, "project_capped_weights: target_sum")
    require_non_negative(target_sum, "project_capped_weights: target_sum")

    n = w_in.shape[0]
    if n == 0:
        if redistribute and target_sum > tolerance and infeasible != "cash":
            raise InfeasibleError("project_capped_weights: no assets for a positive budget")
        return np.array([], dtype=float)

    lb = np.broadcast_to(np.asarray(lower_bounds, dtype=float), (n,)).copy()
    require_finite(lb, "project_capped_weights: lower_bounds")
    require_non_negative(lb, "project_capped_weights: lower_bounds")
    if upper_bounds is None:
        ub = np.full(n, float(target_sum), dtype=float)
    else:
        ub = np.broadcast_to(np.asarray(upper_bounds, dtype=float), (n,)).copy()
    require_finite(ub, "project_capped_weights: upper_bounds")
    if np.any(lb > ub + tolerance):
        raise ValueError("project_capped_weights: lower_bounds exceed upper_bounds")
    ub = np.maximum(ub, lb)

    constraints = _normalize_group_constraints(n, group_caps)

    lb_sum = float(lb.sum())
    if lb_sum > target_sum + tolerance:
        raise InfeasibleError("project_capped_weights: lower bounds exceed budget")
    if any(lb[m].sum() > cap + tolerance for m, cap in constraints):
        if infeasible != "relax":
            raise InfeasibleError("project_capped_weights: lower bounds exceed group cap")
        constraints = [(m, max(cap, float(lb[m].sum()))) for m, cap in constraints]

    if target_sum == 0.0:
        return np.zeros(n, dtype=float)

    w = np.clip(w_in, lb, ub)
    if not redistribute:
        # These passes only decrease positions, so an earlier cap stays satisfied.
        for mask, cap in constraints:
            _scale_group_down(w, mask, cap, lb)
        _scale_group_down(w, np.ones(n, dtype=bool), target_sum, lb)
        return w

    if float(np.sum(w)) <= tolerance:
        headroom = np.maximum(ub - lb, 0.0)
        h_sum = float(np.sum(headroom))
        if h_sum > 0.0:
            w = lb + headroom * min(1.0, max(0.0, (target_sum - float(np.sum(lb))) / h_sum))
        else:
            w = lb.copy()

    def _project_once(
        cur: np.ndarray, active_constraints: list[tuple[np.ndarray, float]]
    ) -> tuple[np.ndarray, bool]:
        x = cur.copy()
        for _ in range(max_iterations):
            x = np.clip(x, lb, ub)
            for mask, cap in active_constraints:
                _scale_group_down(x, mask, cap, lb)

            total = float(np.sum(x))
            residual = target_sum - total
            if abs(residual) <= tolerance:
                if all(float(np.sum(x[m])) <= cap + tolerance for m, cap in active_constraints):
                    return x, True

            if residual > 0.0:
                free = (ub - x) > tolerance
                for mask, cap in active_constraints:
                    if float(np.sum(x[mask])) >= cap - tolerance:
                        free &= ~mask
                if not bool(free.any()):
                    return x, False
                weights_free = x[free]
                w_free_sum = float(np.sum(weights_free))
                if w_free_sum > tolerance:
                    share = weights_free / w_free_sum
                else:
                    hr = ub[free] - x[free]
                    share = hr / float(np.sum(hr))
                step = residual * share
                # Respect elementwise upper bounds and remaining group headroom.
                alpha = 1.0
                up_room = ub[free] - x[free]
                pos = step > tolerance
                if bool(pos.any()):
                    alpha = min(alpha, float(np.min(up_room[pos] / step[pos])))
                add_full = np.zeros(n, dtype=float)
                add_full[free] = step
                for mask, cap in active_constraints:
                    g_add = float(np.sum(add_full[mask]))
                    if g_add > tolerance:
                        g_room = max(0.0, cap - float(np.sum(x[mask])))
                        alpha = min(alpha, g_room / g_add)
                alpha = max(0.0, min(1.0, alpha))
                x[free] += alpha * step
                if alpha <= 1e-15:
                    return x, False
            else:
                reducible = (x - lb) > tolerance
                if not bool(reducible.any()):
                    return x, False
                excess = x[reducible] - lb[reducible]
                ex_sum = float(np.sum(excess))
                drop = min(ex_sum, -residual)
                x[reducible] -= excess * (drop / ex_sum)

        total = float(np.sum(x))
        ok = abs(total - target_sum) <= tolerance and all(
            float(np.sum(x[m])) <= cap + tolerance for m, cap in active_constraints
        )
        return x, ok

    w_out, converged = _project_once(w, constraints)
    if converged:
        return w_out
    # Do not perturb proportional allocations when the fast path already
    # exhausted the available capacity (e.g. one disjoint partition).
    if not constraints or np.all(np.count_nonzero([m for m, _ in constraints], axis=0) <= 1):
        best = ub.copy()
        for mask, cap in constraints:
            _scale_group_down(best, mask, cap, lb)
        _scale_group_down(best, np.ones(n, dtype=bool), target_sum, lb)
    else:
        best = _max_investment(lb, ub, constraints, target_sum, tolerance)
    if abs(float(w_out.sum() - best.sum())) <= tolerance:
        best = w_out
    total = float(best.sum())
    if total >= target_sum - tolerance:
        return best
    if infeasible == "raise":
        raise InfeasibleError("project_capped_weights: could not satisfy all constraints")
    if infeasible == "cash":
        return best
    if total == 0:
        # All caps are zero. No proportional relaxation is defined.
        raise InfeasibleError("project_capped_weights: cannot proportionally relax zero capacity")
    return (best / total) * target_sum


__all__ = ["GroupCapSpec", "project_capped_weights"]
