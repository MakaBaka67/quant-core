"""Fail closed on incomplete keys, lossy matching and elapsed-time overflow."""

import numpy as np
import pandas as pd
import pytest

from quant_core.evaluation._intervals import label_intervals, purge_overlapping_labels
from quant_core.timeseries import pit_asof_indexer
from quant_core.timeseries._revision import revision_indexer


def _revision(events, queries, age=None):
    return revision_indexer(
        events,
        queries,
        keys=["key"],
        period="period",
        event_id="id",
        known_at="t",
        as_of="t",
        priority=None,
        allow_exact_matches=True,
        max_age=age,
    )


def test_age_outside_ns_range():
    events = pd.DataFrame({"key": [1], "id": [1], "period": [1], "t": pd.to_datetime(["1700"])})
    queries = pd.DataFrame({"key": [1, 2], "period": [1, 1], "t": pd.to_datetime(["2200", "2020"])})
    result = _revision(events, queries, pd.Timedelta(np.timedelta64(20000000000, "s")))
    assert result.reason.tolist() == ["ok", "not_visible"]
    assert result.age.iloc[0].days == 182621
    assert pd.isna(result.age.iloc[1])
    assert _revision(events, queries, pd.Timedelta.max).reason.tolist() == [
        "expired",
        "not_visible",
    ]
    with pytest.raises(OverflowError, match="lossless"):
        _revision(events, queries.assign(t=queries.t + pd.Timedelta(1, "ns")))


@pytest.mark.parametrize("key", [("a", None), ("a", pd.NaT), ("a", np.nan)])
def test_partial_composite_key_never_matches(key):
    events = pd.DataFrame({"key": [key], "id": [1], "period": [1], "t": pd.to_datetime(["2025"])})
    with pytest.raises(ValueError, match="missing"):
        pit_asof_indexer(
            events, events, by="key", known_at="t", as_of="t", allow_exact_matches=True
        )
    with pytest.raises(ValueError, match="missing"):
        _revision(events, events)


def test_exact_sample_ids_and_visible_calendar():
    s = pd.date_range("2024-01-01", periods=10)
    labels = label_intervals(
        pd.Index([2**54 + 1, 2**54 + 7]),
        pd.Series(s[[0, 4]]),
        pd.Series(s[[1, 5]]),
        pd.Series(s[[2, 6]]),
        label_known_at=pd.Series(s[[3, 7]]),
        allow_same_time_entry=False,
    )

    def check(train, sessions):
        return purge_overlapping_labels(
            train,
            labels.sample_id[1:],
            labels,
            mode="walk_forward",
            fit_as_of=s[3],
            sessions=sessions,
            post_embargo_sessions=0,
        )

    with pytest.raises(ValueError, match="unknown"):
        check(pd.Index([float(2**54)]), s)
    with pytest.raises(ValueError, match="unmapped"):
        check(labels.sample_id[:1], s.delete(2))
    assert check(labels.sample_id[:1], s[:5]).kept.tolist() == [2**54 + 1]
    with pytest.raises(ValueError, match="missing embargo calendar"):
        purge_overlapping_labels(
            labels.sample_id[:1],
            labels.sample_id[1:],
            labels,
            mode="retrospective",
            sessions=s,
            fit_as_of=None,
            post_embargo_sessions=2**63,
        )


def test_missing_tuple_sample_id():
    t = pd.Series(pd.to_datetime(["2024-01-01"]))
    with pytest.raises(ValueError, match="missing sample"):
        label_intervals(
            pd.Index([("a", None)], tupleize_cols=False),
            t,
            t,
            t + pd.Timedelta(1, "D"),
            label_known_at=t + pd.Timedelta(1, "D"),
            allow_same_time_entry=True,
        )
