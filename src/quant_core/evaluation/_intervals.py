"""Experimental label-time contracts pending paired application acceptance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from quant_core._validate import axes_equal, require_non_negative_integer, require_unique_axis
from quant_core.exceptions import AlignmentError


@dataclass(frozen=True)
class LabelIntervals:
    sample_id: pd.Index
    decision_at: pd.Series
    start: pd.Series
    end: pd.Series
    available: pd.Series
    valid: pd.Series
    reason: pd.Series


def _sample_axis(ids: pd.Index) -> pd.Index:
    axis = pd.Index(ids, copy=True, tupleize_cols=False)
    require_unique_axis(axis)
    if pd.api.types.is_object_dtype(axis.dtype) and any(
        isinstance(key, tuple) and any(pd.isna(v) for v in key) for key in axis
    ):
        raise ValueError("missing sample ID component")
    return axis


def label_intervals(
    sample_id: pd.Index,
    decision_at: pd.Series,
    entry_at: pd.Series,
    exit_at: pd.Series,
    *,
    label_known_at: pd.Series,
    allow_same_time_entry: bool,
) -> LabelIntervals:
    """Build closed realized intervals using equally indexed timestamps in one timezone.

    Input sample IDs follow row order. Unknown endpoints use NaT. A valid
    interval may still be unavailable at the fit cutoff.
    """
    ids = _sample_axis(sample_id)
    if not isinstance(allow_same_time_entry, bool):
        raise TypeError("explicit same-time flag required")
    times = (decision_at, entry_at, exit_at, label_known_at)
    for t in times:
        if (
            not isinstance(t, pd.Series)
            or not pd.api.types.is_datetime64_any_dtype(t.dtype)
            or t.dtype != decision_at.dtype
        ):
            raise TypeError("require matching datetime series")
        if len(t) != len(ids) or not axes_equal(t.index, decision_at.index):
            raise AlignmentError("timestamp rows differ")
    decision, start, end, known = (pd.Series(t.array.copy(), index=ids) for t in times)
    if decision.isna().any():
        raise ValueError("missing decision")
    bad = decision > start if allow_same_time_entry else decision >= start
    if (
        bad
        | (start >= end)
        | (end > known)
        | (decision >= end)
        | (decision >= known)
        | (start >= known)
    ).any():
        raise ValueError("contradictory label chronology")
    reason = pd.Series("ok", index=ids, dtype=object)
    for t, name in (
        (known, "missing_availability"),
        (end, "missing_exit"),
        (start, "missing_entry"),
    ):
        reason.loc[t.isna()] = name
    return LabelIntervals(ids, decision, start, end, known, reason.eq("ok"), reason)


@dataclass(frozen=True)
class PurgedIndices:
    kept: pd.Index
    excluded: pd.Index
    reason: pd.Series


def _overlaps(start: pd.Series, end: pd.Series, left: pd.Series, right: pd.Series) -> np.ndarray:
    # Prefix maxima handle nested test intervals without covering gaps.
    if not len(left):
        return np.zeros(len(start), dtype=bool)
    order = left.array.asi8.argsort()
    lasts = np.maximum.accumulate(right.array.asi8[order])
    i = np.searchsorted(left.array.asi8[order], end.array.asi8, side="right") - 1
    return (i >= 0) & (lasts[i] >= start.array.asi8)


def purge_overlapping_labels(
    train_ids: pd.Index,
    test_ids: pd.Index,
    intervals: LabelIntervals,
    *,
    mode: Literal["walk_forward", "retrospective"],
    sessions: pd.DatetimeIndex,
    post_embargo_sessions: int,
    fit_as_of: pd.Timestamp | None,
) -> PurgedIndices:
    """Return ordered training IDs and exclusion reasons, preserving all test decisions.

    Forward folds consult only the fit cutoff and first test decision.
    Offline folds additionally remove shared endpoints and whole sessions
    after exits. Sessions are normalized local dates in the same time zone.
    """
    a = intervals
    train = _sample_axis(train_ids)
    test = _sample_axis(test_ids)
    # pandas numeric union can round distinct large integer IDs to the same float.
    sample_keys = a.sample_id.astype(object)
    for group in (train, test):
        if not group.astype(object).isin(sample_keys).all():
            raise ValueError("unknown sample")
    if test.empty or train.astype(object).isin(test.astype(object)).any():
        raise ValueError("empty test or shared samples")
    require_non_negative_integer(post_embargo_sessions, "post_embargo_sessions")
    k = int(post_embargo_sessions)
    if (
        not isinstance(sessions, pd.DatetimeIndex)
        or not sessions.is_monotonic_increasing
        or not sessions.is_unique
        or sessions.hasnans
        or not sessions.equals(sessions.normalize())
        or sessions.dtype != a.start.dtype
    ):
        raise ValueError("expected ordered unique local session dates matching interval dtype")
    dec = a.decision_at.reindex(train)
    first = a.decision_at.reindex(test)
    for decisions in (dec, first):
        if not decisions.dt.normalize().isin(sessions).all():
            raise ValueError("unmapped session")
    if dec.dt.normalize().isin(first.dt.normalize()).any():
        raise ValueError("one decision session cannot span folds")
    why = pd.Series("kept", index=train, dtype=object)
    if mode == "walk_forward":
        if (
            k
            or not isinstance(fit_as_of, pd.Timestamp)
            or str(fit_as_of.tz) != str(sessions.tz)
            or not fit_as_of < first.min()
        ):
            raise ValueError("forward cutoff must precede test decisions, without post embargo")
        # A late label and one that never arrives must be indistinguishable.
        available = a.available.reindex(train)
        known = (dec <= fit_as_of) & (available <= fit_as_of)
        # Validate only endpoints already known at this cutoff. Looking at
        # later realized fills here would contaminate the training decision.
        eligible = train[(known & a.valid.reindex(train)).to_numpy()]
        for ts in (a.start, a.end):
            if not ts.reindex(eligible).dt.normalize().isin(sessions).all():
                raise ValueError("unmapped session")
        why.loc[~known] = "unavailable"
        why.loc[known & ~a.valid.reindex(train)] = "invalid"
    elif mode == "retrospective":
        if fit_as_of is not None or not a.valid.reindex(test).all():
            raise ValueError("offline audit requires complete test intervals and no cutoff")
        lo, hi = a.start.reindex(test), a.end.reindex(test)
        start, end = a.start.reindex(train), a.end.reindex(train)
        for ts in (lo, hi, start, end):
            if not ts.dropna().dt.normalize().isin(sessions).all():
                raise ValueError("unmapped session")
        if k:
            pos = sessions.get_indexer(hi.dt.normalize())
            if k >= len(sessions) or np.any(pos >= len(sessions) - k):
                raise ValueError("missing embargo calendar")
            first_day = pd.Series(sessions.take(pos + 1))
            last_day = pd.Series(sessions.take(pos + k))
            why.loc[_overlaps(start.dt.normalize(), end.dt.normalize(), first_day, last_day)] = (
                "embargo"
            )
        why.loc[_overlaps(start, end, lo, hi)] = "overlap"
        why.loc[~a.valid.reindex(train)] = "invalid"
    else:
        raise ValueError("unknown mode")
    keep = why.eq("kept").to_numpy()
    return PurgedIndices(train[keep], train[~keep], why[~keep])
