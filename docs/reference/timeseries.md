# Time Series

::: quant_core.timeseries
    options:
      show_root_heading: false
      show_source: false
      members_order: source

## Point-in-time event matching

Pass the earliest timestamp at which each observation could actually be
used. For revisions of a given reporting period, include the period in the
key. Preserve the events row order until the returned positions are used.

```python
import pandas as pd
from quant_core.timeseries import pit_asof_indexer

events = pd.DataFrame({
    "id": ["A", "A"],
    "known": pd.to_datetime(["2025-03-10", "2025-03-12"]),
    "value": [10, 15],
})
queries = pd.DataFrame({
    "id": ["A", "A", "A"],
    "asof": pd.to_datetime(["2025-03-10", "2025-03-12", "2025-03-13"]),
})
idx = pit_asof_indexer(events, queries, by="id", known_at="known",
                       as_of="asof", allow_exact_matches=False)
visible = idx.map(events["value"].reset_index(drop=True))
assert pd.isna(visible.iloc[0]) and visible.iloc[1:].tolist() == [10, 15]
```
