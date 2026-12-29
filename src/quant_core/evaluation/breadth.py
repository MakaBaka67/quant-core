"""Cross-sectional advance/decline breadth."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._validate import (
    require_dataframe,
    require_no_inf,
    require_real_numeric,
    require_unique_axis,
)


def market_breadth(returns: pd.DataFrame) -> pd.Series:
    """Return (advances - declines) / (advances + declines) per row.

    Supply date x asset returns. NaNs and unchanged assets are excluded;
    all-flat or all-missing rows yield NaN. Infinity is invalid.
    """
    require_dataframe(returns, "returns")
    require_unique_axis(returns.columns)
    require_unique_axis(returns.index)
    require_real_numeric(returns, "returns")
    require_no_inf(returns, "returns")
    x = returns.to_numpy(dtype=float, na_value=np.nan)
    up, down = (x > 0).sum(axis=1), (x < 0).sum(axis=1)
    values = np.divide(up - down, up + down, out=np.full(len(x), np.nan), where=(up + down) > 0)
    return pd.Series(values, index=returns.index, name="market_breadth")
