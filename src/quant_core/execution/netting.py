"""Aggregate signed requests already expressed in one nettable scope."""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
import pandas as pd

from quant_core.exceptions import AlignmentError


@dataclass(frozen=True)
class NetTrades:
    net: pd.Series
    gross: pd.Series
    internally_matched: pd.Series


def net_trade_quantities(
    deltas: Sequence[float] | pd.Series | np.ndarray,
    *,
    asset_keys: Sequence[Hashable] | pd.Series | pd.Index,
) -> NetTrades:
    """Sum signed quantities per asset in first-seen order. Buys are positive.

    Caller separates accounts, currencies, sessions and settlement buckets.
    Supply equal-length vectors in the same units. Integer lots use exact
    arithmetic. Matching is one-sided and never estimates fills or fees.
    """
    if (
        isinstance(deltas, pd.Series)
        and isinstance(asset_keys, pd.Series)
        and not deltas.index.equals(asset_keys.index)
    ):
        raise AlignmentError("request rows differ")
    if isinstance(asset_keys, (str, bytes)) or len(deltas) != len(asset_keys):
        raise ValueError("asset key count mismatch")
    keys = pd.Index(list(asset_keys), dtype=object, tupleize_cols=False)
    if any(pd.isna(k) if not isinstance(k, tuple) else any(pd.isna(v) for v in k) for k in keys):
        raise ValueError("missing asset")
    buys: dict[Hashable, list] = {}
    sells: dict[Hashable, list] = {}
    integer = True
    for key, value in zip(keys, deltas, strict=True):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError("finite real quantities required")
        integer = integer and isinstance(value, Integral)
        buys.setdefault(key, [])
        sells.setdefault(key, [])
        amount = int(value) if isinstance(value, Integral) else float(value)
        (buys if amount >= 0 else sells)[key].append(abs(amount))
    rows = []
    for key in buys:
        exact = all(isinstance(v, int) for v in buys[key]) and all(
            isinstance(v, int) for v in sells[key]
        )
        if exact:
            b, s = sum(buys[key]), sum(sells[key])
            net = b - s
        else:
            b, s = math.fsum(buys[key]), math.fsum(sells[key])
            net = math.fsum([*buys[key], *(-v for v in sells[key])])
        rows.append((net, b + s, min(b, s)))
    frame = pd.DataFrame(
        rows,
        columns=["net", "gross", "internally_matched"],
        index=pd.Index(list(buys), dtype=object, tupleize_cols=False),
    )
    if not integer and not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise OverflowError("netting overflow")
    return NetTrades(frame["net"], frame["gross"], frame["internally_matched"])
