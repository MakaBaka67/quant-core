"""Cross-sectional ranking signals: top-k membership and long/short
quantile buckets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._validate import require_no_inf


def top_k_signal(scores: pd.Series, k: int, *, long: bool = True, ties: str = "first") -> pd.Series:
    """Boolean membership in the top (``long=True``) or bottom
    (``long=False``) ``k`` scores.

    ``ties`` controls the tiebreak at the k-th boundary and defaults to
    ``"first"`` (earliest-in-``scores``-order wins), not this package's
    usual ``"average"`` default for ranks (docs/versioning.md section 7):
    ``"average"`` assigns tied entries the same fractional rank, which for
    a *count-based* cutoff either admits or excludes every tied entry
    together -- it cannot guarantee exactly ``k`` members, which is the
    whole point of "top-k". ``"first"`` is the only tie policy that keeps
    that guarantee (when ``k <= len(scores)``); pass ``"min"`` to
    (potentially) admit more than ``k`` on a tie instead of an arbitrary
    pick among them.

    NaN scores are never selected (treated as neither top nor bottom).
    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer, float, np.floating)):
        raise TypeError(f"top_k_signal: k must be an integer, got {type(k).__name__}")
    if not np.isfinite(k) or float(k) != int(k):
        raise ValueError(f"top_k_signal: k must be an integer, got {k!r}")
    require_no_inf(scores.to_numpy(), name="top_k_signal: scores")
    valid = scores.dropna()
    if k <= 0 or valid.empty:
        return pd.Series(False, index=scores.index)
    ascending = not long
    ranks = valid.rank(method=ties, ascending=ascending)
    selected = ranks <= k
    return selected.reindex(scores.index, fill_value=False)


def long_short_quantiles(
    scores: pd.Series, long_quantile: float, short_quantile: float
) -> pd.Series:
    """Direction signal from cross-sectional quantile buckets: ``1`` for
    scores at or above the ``(1 - long_quantile)`` quantile of ``scores``,
    ``-1`` for scores at or below the ``short_quantile`` quantile, ``0``
    otherwise.

    Both quantile fractions are computed from ``scores``' own distribution
    (``numpy.quantile`` with linear interpolation), not from an external
    reference -- this is a cross-sectional bucket, not a fixed-value
    threshold (see :func:`quant_core.signals.threshold.threshold_signal`
    for that case). Boundary values are included (``>=``/``<=``, not
    strict) since a quantile cutoff is inclusive by construction: the
    quantile value itself belongs to its own bucket.

    A degenerate/tied distribution can make the long and short cutoffs
    coincide (e.g. every score equal, or ``long_quantile + short_quantile
    == 1.0`` landing both cutoffs on the same repeated value), so a score
    can satisfy both the long and the short condition at once. Such a
    score is assigned ``0`` (neutral), never arbitrarily broken toward one
    side -- there is no real separation to act on, and picking a side
    would silently fabricate a direction the data does not support.

    Raises
    ------
    ValueError
        If ``long_quantile`` or ``short_quantile`` is not in ``(0, 1]``,
        or if they overlap (``short_quantile + long_quantile > 1``, which
        would place the same score in both buckets).
    """
    if not 0.0 < long_quantile <= 1.0:
        raise ValueError(f"long_quantile must be in (0, 1], got {long_quantile}")
    if not 0.0 < short_quantile <= 1.0:
        raise ValueError(f"short_quantile must be in (0, 1], got {short_quantile}")
    if long_quantile + short_quantile > 1.0:
        raise ValueError(
            f"long_quantile ({long_quantile}) + short_quantile ({short_quantile}) "
            "exceeds 1.0 -- the buckets would overlap"
        )

    valid = scores.dropna()
    result = pd.Series(0.0, index=scores.index)
    if valid.empty:
        return result.where(scores.notna(), np.nan)

    upper_cutoff = np.quantile(valid.to_numpy(), 1.0 - long_quantile)
    lower_cutoff = np.quantile(valid.to_numpy(), short_quantile)
    is_long = scores >= upper_cutoff
    is_short = scores <= lower_cutoff
    overlapping = is_long & is_short
    result = result.where(~(is_long & ~overlapping), 1.0)
    result = result.where(~(is_short & ~overlapping), -1.0)
    return result.where(scores.notna(), np.nan)


def rank_buffer_selection(
    scores: pd.Series,
    incumbents: object,
    *,
    top_k: int,
    buffer_rank: int,
    max_replace: int | None = None,
    min_score: float | None = None,
    group_labels: pd.Series | None = None,
    max_per_group: int | None = None,
    forced_hold: object = (),
) -> list[object]:
    """Deterministic cross-sectional top-k selection with rank-buffer hysteresis.

    Ranks finite scores descending with deterministic tie-break
    ``(-score, str(symbol))`` and selects up to ``top_k`` symbols:

    1. Retain ``forced_hold`` symbols that are currently in ``incumbents``
       (respecting ``top_k``).
    2. Retain incumbents whose 0-based rank is strictly below ``buffer_rank``
       (respecting ``min_score``, ``max_per_group``, and ``top_k``).
    3. If ``max_replace`` is given, retain best-ranked out-of-buffer eligible
       incumbents so at most ``max_replace`` eligible incumbents are dropped.
    4. Fill remaining slots up to ``top_k`` from the highest-ranked eligible
       newcomers (respecting ``max_per_group``).
    """
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise ValueError(f"rank_buffer_selection: top_k must be a non-negative int, got {top_k!r}")
    if isinstance(buffer_rank, bool) or not isinstance(buffer_rank, int) or buffer_rank < top_k:
        raise ValueError(
            f"rank_buffer_selection: buffer_rank ({buffer_rank!r}) must be an int >= top_k ({top_k})"
        )
    if max_replace is not None and (
        isinstance(max_replace, bool) or not isinstance(max_replace, int) or max_replace < 0
    ):
        raise ValueError(
            f"rank_buffer_selection: max_replace must be a non-negative int or None, "
            f"got {max_replace!r}"
        )
    if max_per_group is not None and (
        isinstance(max_per_group, bool) or not isinstance(max_per_group, int) or max_per_group < 1
    ):
        raise ValueError(
            f"rank_buffer_selection: max_per_group must be an int >= 1 or None, "
            f"got {max_per_group!r}"
        )
    if min_score is not None and not np.isfinite(min_score):
        raise ValueError(f"rank_buffer_selection: min_score must be finite, got {min_score!r}")

    if top_k == 0:
        return []

    inc_list = list(incumbents)  # type: ignore[call-overload]
    inc_set = set(inc_list)
    forced_set = set(forced_hold)  # type: ignore[call-overload]

    valid_items: list[tuple[object, float]] = []
    for sym, val in scores.items():
        if pd.isna(val):
            continue
        fv = float(val)
        if not np.isfinite(fv):
            continue
        if min_score is not None and fv <= min_score:
            continue
        valid_items.append((sym, fv))
    valid_items.sort(key=lambda item: (-item[1], str(item[0])))
    ranked = [sym for sym, _ in valid_items]
    rank_map = {sym: idx for idx, sym in enumerate(ranked)}

    group_counts: dict[object, int] = {}

    def _group_of(sym: object) -> object | None:
        if group_labels is None or sym not in group_labels.index:
            return None
        g = group_labels.loc[sym]
        if g is None or (isinstance(g, float) and np.isnan(g)):
            return None
        return g

    def _can_add(sym: object) -> bool:
        if max_per_group is None or group_labels is None:
            return True
        g = _group_of(sym)
        if g is None:
            return True
        return group_counts.get(g, 0) < max_per_group

    selected: list[object] = []
    selected_set: set[object] = set()

    def _add(sym: object) -> bool:
        if sym in selected_set or len(selected) >= top_k or not _can_add(sym):
            return False
        selected.append(sym)
        selected_set.add(sym)
        g = _group_of(sym)
        if g is not None:
            group_counts[g] = group_counts.get(g, 0) + 1
        return True

    # 1. Forced holds that are currently held.
    for sym in inc_list:
        if sym in forced_set:
            _add(sym)

    # 2. Eligible incumbents inside rank buffer (ordered by current rank).
    eligible_incumbents = sorted(
        (sym for sym in inc_set if sym in rank_map and sym not in selected_set),
        key=lambda sym: rank_map[sym],
    )
    in_buffer = [sym for sym in eligible_incumbents if rank_map[sym] < buffer_rank]
    out_buffer = [sym for sym in eligible_incumbents if rank_map[sym] >= buffer_rank]
    for sym in in_buffer:
        _add(sym)

    # 3. Optional max_replace turnover cap: keep best-ranked out-of-buffer incumbents.
    if max_replace is not None and out_buffer:
        allowed_drops = max(0, max_replace)
        n_to_keep = max(0, len(out_buffer) - allowed_drops)
        for sym in out_buffer[:n_to_keep]:
            _add(sym)

    # 4. Fill remaining slots with highest-ranked eligible symbols.
    for sym in ranked:
        if len(selected) >= top_k:
            break
        _add(sym)

    return selected
