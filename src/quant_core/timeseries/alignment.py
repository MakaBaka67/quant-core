"""Backward matching by the time information became observable."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._validate import require_dataframe


def _missing_component(key: object) -> bool:
    # pandas treats a tuple as one non-null value even if a field is missing.
    if isinstance(key, tuple):
        return any(_missing_component(part) for part in key)
    return bool(pd.isna(key))


def _incomplete_keys(keys: pd.Series) -> bool:
    if keys.isna().any():
        return True
    if isinstance(keys.dtype, pd.CategoricalDtype):
        keys = pd.Series(keys.cat.categories)
    return pd.api.types.is_object_dtype(keys.dtype) and any(
        isinstance(key, tuple) and _missing_component(key) for key in keys
    )


def _age_ticks(max_age: pd.Timedelta, unit: str) -> int:
    # Python integer scaling also handles a seconds-wide Timedelta that is
    # too large to first convert to nanoseconds.
    ns = {"s": 10**9, "ms": 10**6, "us": 10**3, "ns": 1}
    return int(max_age.asm8.view("i8")) * ns[max_age.unit] // ns[unit]


def pit_asof_indexer(
    events: pd.DataFrame,
    queries: pd.DataFrame,
    *,
    by: str,
    known_at: str,
    as_of: str,
    allow_exact_matches: bool,
    max_age: pd.Timedelta | None = None,
) -> pd.Series:
    """Find the last visible event position for each query within a key.

    Inputs may be unsorted. Supply actual availability timestamps, including
    publication delays. Use one key per independent history, e.g. a tuple of
    issuer and reporting period for revisions. Keys and timestamps must be
    nonmissing with matching dtypes on both sides. Duplicate event key/time
    pairs require upstream resolution. Exact equality is caller-controlled.
    Optional max_age is inclusive elapsed time, not trading sessions.

    Returns nullable Int64 positions in the original events frame, preserving
    the query order and index (even duplicates). Unmatched rows are pd.NA.
    """
    if not isinstance(allow_exact_matches, bool):
        raise TypeError("allow_exact_matches must be boolean")
    if max_age is not None and (not isinstance(max_age, pd.Timedelta) or max_age < pd.Timedelta(0)):
        raise ValueError("max_age must be a nonnegative pandas Timedelta")
    for frame, time, name in ((events, known_at, "events"), (queries, as_of, "queries")):
        require_dataframe(frame, name)
        if not frame.columns.is_unique or time == by or by not in frame or time not in frame:
            raise ValueError(f"{name} requires distinct, unique key and time columns")
        if not pd.api.types.is_datetime64_any_dtype(frame[time].dtype):
            raise TypeError(f"{time} must contain datetime values")
        if _incomplete_keys(frame[by]) or frame[time].isna().any():
            raise ValueError(f"{name} contains missing keys or timestamps")
    if events[known_at].dtype != queries[as_of].dtype or events[by].dtype != queries[by].dtype:
        raise TypeError("key and timestamp dtypes must match, including time zone")
    if events.duplicated([by, known_at]).any():
        raise ValueError("ambiguous events at the same key and time")

    def prepare(frame: pd.DataFrame, time: str, position: str) -> pd.DataFrame:
        # Isolate internal labels from caller column and index names.
        return pd.DataFrame(
            {"key": frame[by].array, "time": frame[time].array, position: np.arange(len(frame))}
        ).sort_values("time", kind="stable")

    matched = pd.merge_asof(
        prepare(queries, as_of, "query"),
        prepare(events, known_at, "event"),
        on="time",
        by="key",
        direction="backward",
        allow_exact_matches=allow_exact_matches,
    )
    positions = matched.sort_values("query")["event"].astype("Int64")
    positions.index = queries.index
    if max_age is not None:
        valid = positions.notna().to_numpy()
        prior = events[known_at].array.take(positions[valid].to_numpy(dtype=np.intp))
        # Unsigned backward differences cannot wrap to a negative age when
        # the timestamps straddle the signed timestamp range.
        current = queries[as_of].array[valid]
        age = current.asi8.astype(np.uint64) - prior.asi8.astype(np.uint64)
        # Compare in native ticks, even for dates outside datetime64[ns].
        limit = _age_ticks(max_age, current.unit)
        if limit < np.iinfo(np.uint64).max:
            positions.iloc[np.flatnonzero(valid)[age > np.uint64(limit)]] = pd.NA
    return positions
