"""Constrained simplex weight projection with box and simultaneous group caps.

Lightweight, zero-cvxpy projection primitive supporting both redistributing
water-filling (keeping ``sum(w) == target_sum`` whenever feasible) and
non-redistributing cap-to-cash scaling (leaving clipped excess unallocated).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from quant_core._validate import require_finite, require_non_negative
from quant_core.exceptions import InfeasibleError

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
    if lb_sum <= cap + 1e-15:
        excess = w[mask] - lb[mask]
        excess_sum = float(np.sum(excess))
        if excess_sum > 0.0:
            scale = max(0.0, (cap - lb_sum) / excess_sum)
            w[mask] = lb[mask] + excess * scale
        else:
            w[mask] = lb[mask]
    elif cur_sum > 0.0:
        w[mask] *= cap / cur_sum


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

    if target_sum == 0.0:
        return np.zeros(n, dtype=float)

    if not redistribute:
        w = np.clip(w_in, lb, ub)
        for _ in range(max_iterations):
            prev = w.copy()
            for mask, cap in constraints:
                _scale_group_down(w, mask, cap, lb)
            if float(np.max(np.abs(w - prev))) <= tolerance:
                break
        total = float(np.sum(w))
        if total > target_sum + tolerance:
            lb_total = float(np.sum(lb))
            if lb_total <= target_sum + tolerance:
                excess = w - lb
                ex_sum = float(np.sum(excess))
                if ex_sum > 0.0:
                    w = lb + excess * max(0.0, (target_sum - lb_total) / ex_sum)
            elif total > 0.0:
                w = w * (target_sum / total)
        return w

    # Feasibility checks for redistributing projection.
    lb_sum = float(np.sum(lb))
    ub_sum = float(np.sum(ub))
    hard_infeasible = lb_sum > target_sum + tolerance or ub_sum < target_sum - tolerance
    group_lb_infeasible = any(float(np.sum(lb[m])) > cap + tolerance for m, cap in constraints)
    if hard_infeasible or group_lb_infeasible:
        if infeasible == "raise":
            raise InfeasibleError("project_capped_weights: box or group constraints are infeasible")
        if infeasible == "relax":
            if lb_sum > target_sum + tolerance and lb_sum > 0.0:
                lb = lb * (target_sum / lb_sum)
            if ub_sum < target_sum - tolerance:
                ub = ub * (target_sum / ub_sum) if ub_sum > 0.0 else np.full(n, target_sum / n)
            constraints = [(m, max(cap, float(np.sum(lb[m])))) for m, cap in constraints]

    # Check group-partition total cap feasibility (exact when a partition covers all assets).
    for part_idx, _entry in enumerate(group_caps):
        part_constraints = _normalize_group_constraints(n, [group_caps[part_idx]])
        covered = np.zeros(n, dtype=bool)
        cap_sum = 0.0
        for mask, cap in part_constraints:
            covered |= mask
            cap_sum += min(cap, float(np.sum(ub[mask])))
        if bool(covered.all()) and cap_sum < target_sum - tolerance:
            if infeasible == "raise":
                raise InfeasibleError(
                    f"project_capped_weights: group_caps[{part_idx}] sum ({cap_sum}) < target_sum ({target_sum})"
                )
            if infeasible == "relax" and cap_sum > 0.0:
                scale = target_sum / cap_sum
                new_constraints: list[tuple[np.ndarray, float]] = []
                for mask, cap in constraints:
                    # Relax only constraints belonging to this infeasible partition.
                    if any(np.array_equal(mask, pm) for pm, _ in part_constraints):
                        new_constraints.append((mask, cap * scale))
                    else:
                        new_constraints.append((mask, cap))
                constraints = new_constraints

    w = np.clip(w_in, lb, ub)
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
        ok = abs(total - target_sum) <= max(tolerance, 1e-9) and all(
            float(np.sum(x[m])) <= cap + max(tolerance, 1e-9) for m, cap in active_constraints
        )
        return x, ok

    w_out, converged = _project_once(w, constraints)
    if not converged and infeasible == "raise":
        raise InfeasibleError("project_capped_weights: could not satisfy all constraints")
    if not converged and infeasible == "relax":
        # Iteratively relax binding group/upper caps so target_sum is achieved.
        cur_ub = ub.copy()
        cur_constraints = list(constraints)
        for _ in range(10):
            total = float(np.sum(w_out))
            if abs(total - target_sum) <= max(tolerance, 1e-9):
                break
            ratio = target_sum / max(total, 1e-12)
            cur_constraints = [
                (m, cap * ratio if float(np.sum(w_out[m])) >= cap - tolerance else cap)
                for m, cap in cur_constraints
            ]
            ub_prev = ub
            ub = np.where(w_out >= cur_ub - tolerance, cur_ub * ratio, cur_ub)
            cur_ub = ub
            w_out, converged = _project_once(w_out, cur_constraints)
            ub = ub_prev
            if converged:
                break
        if abs(float(np.sum(w_out)) - target_sum) > max(tolerance, 1e-9):
            cur_sum = float(np.sum(w_out))
            if cur_sum > 0.0:
                w_out = w_out * (target_sum / cur_sum)
    return w_out


__all__ = ["GroupCapSpec", "project_capped_weights"]
