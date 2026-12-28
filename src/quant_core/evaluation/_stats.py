"""Private re-export shim for :mod:`quant_core.evaluation.stats`.

Kept for backwards compatibility with internal imports from ``_stats``.
New callers should import directly from ``quant_core.evaluation.stats``
or ``quant_core.evaluation``.
"""

from __future__ import annotations

from quant_core.evaluation.stats import (
    _betacf,
    _betainc,
    normal_cdf,
    normal_ppf,
    student_t_two_sided_pvalue,
    t_cdf,
    t_sf,
)

__all__ = [
    "_betacf",
    "_betainc",
    "normal_cdf",
    "normal_ppf",
    "student_t_two_sided_pvalue",
    "t_cdf",
    "t_sf",
]
