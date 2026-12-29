"""Reproducible 3.0 panel workloads. Run each version in its own process."""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from collections.abc import Callable

import numpy as np
import pandas as pd

from quant_core import __version__, evaluation, indicators


def _measure(op: str, callback: Callable, repeat: int, **case) -> None:
    callback()
    values = []
    for _ in range(repeat):
        t = time.perf_counter()
        callback()
        values.append(time.perf_counter() - t)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        json.dumps(
            dict(
                version=__version__,
                op=op,
                repeats=repeat,
                seconds=float(np.median(values)),
                p95=float(np.percentile(values, 95)),
                peak_process_mib=rss / (1024**2 if sys.platform == "darwin" else 1024),
                **case,
            )
        ),
        flush=True,
    )


def _pit(size: int, repeats: int):
    from quant_core.timeseries._revision import revision_indexer

    rng = np.random.default_rng(17)
    e = pd.DataFrame(
        {
            "symbol": np.repeat(np.arange(1000), 12),
            "period": np.tile(np.repeat(np.arange(4), 3), 1000),
            "time": pd.to_datetime(np.tile(np.arange(3), 4000), unit="D"),
            "id": np.arange(12000),
        }
    )
    q = pd.DataFrame(
        {
            "symbol": rng.integers(0, 1000, size),
            "period": rng.integers(0, 4, size),
            "time": pd.to_datetime(rng.integers(0, 5, size), unit="D"),
        }
    )
    ref = (
        12 * q.symbol + 3 * q.period + np.minimum((q.time - pd.Timestamp("1970-01-01")).dt.days, 2)
    )

    def sample():
        answer = revision_indexer(
            e,
            q,
            keys=["symbol"],
            period="period",
            known_at="time",
            as_of="time",
            event_id="id",
            priority=None,
            allow_exact_matches=True,
        )
        np.testing.assert_array_equal(answer.position.to_numpy(dtype=int), ref)

    _measure("pit", sample, repeats, queries=size)


def _panels(shape: tuple[int, int], missing: float, repeats: int):
    rng = np.random.default_rng(17)
    x, y = rng.standard_normal((2, *shape))
    x[rng.random(shape) < missing] = np.nan
    y[rng.random(shape) < missing] = np.nan
    x[0] = 0.0
    x[1, :100] = 1.0
    case = {"shape": shape, "missing": missing}

    # Apply the same row tiling to both versions, never split a cross-section.
    def groups():
        for i in range(0, len(x), 128):
            evaluation.cross_sectional_quantile_groups(x[i : i + 128], n_groups=5)

    def ic():
        for i in range(0, len(x), 128):
            evaluation.masked_cross_sectional_ic(x[i : i + 128], y[i : i + 128])

    _measure("groups", groups, repeats, **case)
    _measure("rank_ic", ic, repeats, **case)
    a, b = pd.DataFrame(x), pd.DataFrame(y)
    for window in (20, 252):

        def rolling(w=window):
            for j in range(0, shape[1], 256):
                indicators.ts_corr(a.iloc[:, j : j + 256], b.iloc[:, j : j + 256], window=w)

        _measure("ts_corr", rolling, repeats, window=window, **case)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["small", "large", "pit"])
    parser.add_argument("--repeat", type=int)
    parser.add_argument("--missing", type=float, nargs="+", default=[0.0, 0.1, 0.5])
    args = parser.parse_args()
    if args.case == "pit":
        for n in (100000, 1000000):
            _pit(n, args.repeat or 10)
    else:
        for rate in args.missing:
            _panels(
                (252, 1000) if args.case == "small" else (2500, 5000),
                rate,
                args.repeat or (30 if args.case == "small" else 10),
            )
