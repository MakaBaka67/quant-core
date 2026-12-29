"""Point-in-time selection within reporting periods. Experimental consumer contract."""

from __future__ import annotations

import heapq
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant_core._validate import require_dataframe, require_unique_axis
from quant_core.timeseries.alignment import _age_ticks, _incomplete_keys


@dataclass(frozen=True)
class RevisionSelection:
    position: pd.Series
    selected_id: pd.Series
    selected_time: pd.Series
    age: pd.Series
    reason: pd.Series


def _elapsed(query: pd.arrays.DatetimeArray, stamp: pd.Series) -> pd.Series:
    try:
        return pd.Series(query - stamp.array, index=stamp.index)
    except OverflowError:
        # Two valid instants can be over 292 years apart. Coarsen units only
        # if every selected age is still representable exactly.
        valid = stamp.notna().to_numpy()
        ticks = query.asi8[valid].astype(np.uint64) - stamp.array.asi8[valid].astype(np.uint64)
        units = ("ns", "us", "ms", "s")
        for unit in units[units.index(query.unit) + 1 :]:
            if np.any(ticks % 1000):
                break
            ticks = ticks // 1000
            values = np.full(len(stamp), np.timedelta64("NaT"), dtype=f"timedelta64[{unit}]")
            values[valid] = ticks.astype(np.int64)
            return pd.Series(values, index=stamp.index)
        raise OverflowError("selected ages cannot share a lossless timedelta resolution") from None


def revision_indexer(
    events: pd.DataFrame,
    queries: pd.DataFrame,
    *,
    keys: Sequence[str],
    period: str,
    event_id: str,
    known_at: str,
    as_of: str,
    priority: Sequence[tuple[str, bool]] | None,
    allow_exact_matches: bool,
    max_age: pd.Timedelta | None = None,
) -> RevisionSelection:
    """Select one visible event per business key, report period and query time.

    Priority is an ordered list of (column, ascending) pairs, default latest
    known_at. A tie at first place raises. Age limit includes equality.
    Availability timestamps must use a common timezone and resolution.
    Positions refer to the original row order, stable IDs survive reordering.
    No cross join, no fiscal-period inference or automatic revision policy.
    """
    if len(keys) == 0 or isinstance(keys, str) or not isinstance(allow_exact_matches, bool):
        raise ValueError("explicit keys and equality flag required")
    group = [*keys, period]
    ranking = list(priority) if priority is not None else [(known_at, False)]
    cols = [col for col, _ in ranking]
    if (
        not cols
        or len(set(cols)) != len(cols)
        or any(not isinstance(flag, bool) for _, flag in ranking)
    ):
        raise ValueError("invalid priority")
    if len({*group, known_at, event_id}) != len(group) + 2 or as_of in group:
        raise ValueError("duplicate field roles")
    if max_age is not None and (not isinstance(max_age, pd.Timedelta) or max_age < pd.Timedelta(0)):
        raise ValueError("invalid age")
    for frame, when, extra in ((events, known_at, [event_id, *cols]), (queries, as_of, [])):
        require_dataframe(frame)
        require_unique_axis(frame.columns)
        fields = list(dict.fromkeys([*group, when, *extra]))
        if not set(fields) <= set(frame.columns) or any(
            _incomplete_keys(frame[col]) for col in fields
        ):
            raise ValueError("absent or missing required fields")
        if not pd.api.types.is_datetime64_any_dtype(frame[when].dtype):
            raise TypeError("datetime required")
    if events[known_at].dtype != queries[as_of].dtype or any(
        events[c].dtype != queries[c].dtype for c in group
    ):
        raise TypeError("mismatched key or time dtype")
    if pd.api.types.is_datetime64_any_dtype(events[period].dtype):
        if events[period].dtype != events[known_at].dtype:
            raise TypeError("normalize fiscal and availability timestamps before selection")
        if (events[period] > events[known_at]).any():
            raise ValueError("report unavailable before period end")
    if not events[event_id].is_unique:
        raise ValueError("duplicate event IDs")
    e = events.reset_index(drop=True)
    q = queries.reset_index(drop=True)
    # Integer codes avoid coercing IDs or keys to floats on unmatched rows.
    key = pd.MultiIndex.from_frame(pd.concat([e[group], q[group]], ignore_index=True)).factorize(
        sort=False
    )[0]
    n = len(e)
    et = e[known_at].array
    qt = q[as_of].array
    event_ticks, query_ticks = et.asi8, qt.asi8
    result = np.full(len(q), -1, dtype=np.intp)
    reasons = np.full(len(q), "not_visible", dtype=object)
    if n and len(q):
        ordered = e[cols].sort_values(cols, ascending=[flag for _, flag in ranking], kind="stable")
        # Adjacent equality on shifted integer columns must not lose bits above 2**53.
        ranks = pd.MultiIndex.from_frame(ordered).factorize(sort=False)[0][
            np.argsort(ordered.index.to_numpy())
        ]
        events_order = np.lexsort((event_ticks, key[:n]))
        queries_order = np.lexsort((query_ticks, key[n:]))
        limit = None if max_age is None else _age_ticks(max_age, et.unit)
        cursor = 0
        active: list[tuple[int, int]] = []
        current = -1
        for j in queries_order:
            code = key[n + j]
            if code != current:
                active.clear()
                current = code
            t = int(query_ticks[j])
            while cursor < n:
                i = events_order[cursor]
                if key[i] > code:
                    break
                if key[i] == code:
                    tick = int(event_ticks[i])
                    if tick > t or (tick == t and not allow_exact_matches):
                        break
                    heapq.heappush(active, (ranks[i], i))
                cursor += 1
            expired = False
            while active and limit is not None and t - int(event_ticks[active[0][1]]) > limit:
                heapq.heappop(active)
                expired = True
            if not active:
                if expired or (cursor and key[events_order[cursor - 1]] == code):
                    reasons[j] = "expired"
                continue
            rank, i = heapq.heappop(active)
            while active and active[0][0] == rank:
                if limit is None or t - int(event_ticks[active[0][1]]) <= limit:
                    raise ValueError("ambiguous top revision")
                heapq.heappop(active)
            heapq.heappush(active, (rank, i))
            result[j] = i
            reasons[j] = "ok"
    pos = pd.Series(result, dtype="Int64", index=queries.index).mask(result < 0)
    ids = (
        pd.Series(e[event_id].astype(object).to_numpy(), dtype=object)
        .reindex(result)
        .set_axis(queries.index)
    )
    stamp = pd.Series(et.take(result, allow_fill=True, fill_value=pd.NaT), index=queries.index)
    age = _elapsed(qt, stamp)
    return RevisionSelection(pos, ids, stamp, age, pd.Series(reasons, index=queries.index))
