"""Internal input-validation helpers shared across domain modules.

Not part of the public API. Domain modules call these to fail fast and
consistently rather than each hand-rolling shape/NaN checks.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from quant_core._typing import Panel
from quant_core.exceptions import InsufficientData


def require_series(x: object, name: str = "x") -> None:
    if not isinstance(x, pd.Series):
        raise TypeError(f"{name} must be a pandas Series, got {type(x).__name__}")


def require_dataframe(x: object, name: str = "x") -> None:
    if not isinstance(x, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame, got {type(x).__name__}")


def require_series_or_dataframe(x: object, name: str = "x") -> None:
    """Like :func:`require_series`, but also accepts a wide (date x symbol)
    panel. Used by ``quant_core.indicators`` functions that are
    axis-polymorphic (``quant_core._typing.Panel``)."""
    if not isinstance(x, (pd.Series, pd.DataFrame)):
        raise TypeError(f"{name} must be a pandas Series or DataFrame, got {type(x).__name__}")


def axes_equal(left: pd.Index, right: pd.Index) -> bool:
    """Compare labels without rounding integer identifiers into floating keys."""
    if left is right:
        return True
    if not left.equals(right):
        return False
    if (
        left.dtype == right.dtype
        and not isinstance(left, pd.MultiIndex)
        and not isinstance(right, pd.MultiIndex)
    ):
        return True
    # Index.equals can silently coerce integers to float64, also within a
    # MultiIndex. Box only heterogeneous axes and compare full tuple keys.
    return left.to_flat_index().astype(object).equals(right.to_flat_index().astype(object))


def require_aligned(*panels: Panel, names: Sequence[str] = ()) -> None:
    """Every argument must be the same shape-kind -- either all
    ``pd.Series`` sharing the same index, or all ``pd.DataFrame`` sharing
    the same index and columns -- so they can be combined elementwise
    (added, compared, multiplied against each other).

    Used by multi-argument axis-polymorphic functions (e.g.
    ``mfi(high, low, close, volume)``) before they do exactly that. Fewer
    than two arguments is trivially fine and returns immediately.
    """
    if len(panels) < 2:
        return
    from quant_core.exceptions import AlignmentError

    labels = list(names) if names else [f"arg{i}" for i in range(len(panels))]
    first = panels[0]
    first_is_frame = isinstance(first, pd.DataFrame)
    for label, p in zip(labels[1:], panels[1:], strict=True):
        if isinstance(p, pd.DataFrame) != first_is_frame:
            raise AlignmentError(
                f"{labels[0]} is a {type(first).__name__} but {label} is a "
                f"{type(p).__name__}; all inputs must be the same shape "
                "(all Series, or all DataFrame)"
            )
        if not axes_equal(first.index, p.index):
            raise AlignmentError(f"{label} is not aligned to {labels[0]} (index differs)")
        if (
            isinstance(first, pd.DataFrame)
            and isinstance(p, pd.DataFrame)
            and not axes_equal(first.columns, p.columns)
        ):
            raise AlignmentError(f"{label} is not aligned to {labels[0]} (columns differ)")


def require_same_index(a: pd.Series, b: pd.Series, *, a_name: str = "a", b_name: str = "b") -> None:
    if not axes_equal(a.index, b.index):
        from quant_core.exceptions import AlignmentError

        raise AlignmentError(f"{a_name} and {b_name} have different indices")


def require_min_periods(n_valid: int, min_periods: int, *, context: str = "") -> None:
    if n_valid < min_periods:
        suffix = f" ({context})" if context else ""
        raise InsufficientData(
            f"need at least {min_periods} valid observations, got {n_valid}{suffix}"
        )


def apply_nan_policy(x: pd.Series, policy: str) -> pd.Series:
    """Apply a NanPolicy ("propagate" | "omit" | "raise") to a Series."""
    if policy == "propagate":
        return x
    if policy == "omit":
        return x.dropna()
    if policy == "raise":
        if x.isna().any():
            raise ValueError("input contains NaN and nan_policy='raise'")
        return x
    raise ValueError(f"unknown nan_policy: {policy!r}")


def _to_float_array(x: object) -> np.ndarray:
    """Convert scalar, ndarray, Series, or DataFrame (including pandas nullable
    dtypes containing ``pd.NA``) into a float64 ndarray with ``pd.NA`` mapped
    to ``np.nan``."""
    if isinstance(x, (pd.Series, pd.DataFrame)):
        return x.to_numpy(dtype=float, na_value=np.nan)
    if isinstance(x, np.ndarray) and x.dtype == object:
        return np.where(pd.isna(x), np.nan, x).astype(float)
    return np.asarray(x, dtype=float)


def is_constant(x: np.ndarray | pd.Series, *, tol: float = 1e-12) -> bool:
    arr = _to_float_array(x)
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return True
    return bool(np.nanmax(valid) - np.nanmin(valid) < tol)


def require_finite(x: object, name: str = "x") -> None:
    """Reject NaN/+-inf anywhere in a scalar, array, Series, or DataFrame.

    Used at public boundaries that would otherwise let a non-finite input
    (a bad price, a NaN cost, an inf covariance entry) silently propagate
    into cash, positions, or an optimizer -- rather than each call site
    hand-rolling its own ``np.isnan``/``np.isinf`` check.
    """
    arr = _to_float_array(x)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite (no NaN/inf), got {x!r}")


def require_no_inf(x: object, name: str = "x") -> None:
    """Reject infinity while allowing NaN for shape-preserving NaN policies."""
    arr = _to_float_array(x)
    if np.any(np.isinf(arr)):
        raise ValueError(f"{name} must not contain inf, got {x!r}")


def require_positive(x: object, name: str = "x") -> None:
    """Reject non-positive, NaN, or inf values (scalar or array-like).

    NaN comparisons (``nan <= 0``) are always ``False`` in Python/NumPy,
    so a plain ``if x <= 0: raise`` silently admits NaN -- this checks
    finiteness first so a NaN is caught rather than passed through.
    """
    arr = _to_float_array(x)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0):
        raise ValueError(f"{name} must be finite and strictly positive, got {x!r}")


def require_non_negative(x: object, name: str = "x") -> None:
    """Reject negative, NaN, or inf values (scalar or array-like)."""
    arr = _to_float_array(x)
    if not np.all(np.isfinite(arr)) or np.any(arr < 0):
        raise ValueError(f"{name} must be finite and non-negative, got {x!r}")


def require_positive_integer(x: object, name: str = "x") -> None:
    """Reject anything but a strictly-positive integral value: rejects
    floats with a fractional part (``1.5``), non-positive values (``0``,
    ``-1``), and NaN/inf, but accepts an integral-valued float (``2.0``)
    since callers often compute a period count arithmetically.
    """
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be an int, got {type(x).__name__}")
    value = float(x)
    if not np.isfinite(value) or value <= 0 or value != int(value):
        raise ValueError(f"{name} must be a positive integer, got {x!r}")


def require_non_negative_integer(x: object, name: str = "x") -> None:
    """Reject anything but a non-negative integral value (0, 1, 2, ...)."""
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be an int, got {type(x).__name__}")
    value = float(x)
    if not np.isfinite(value) or value < 0 or value != int(value):
        raise ValueError(f"{name} must be a non-negative integer, got {x!r}")


def require_symmetric_psd(x: object, name: str = "covariance") -> np.ndarray:
    """Validate a finite square symmetric positive-semidefinite matrix."""
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{name} must be a square 2D array, got shape {arr.shape}")
    require_finite(arr, name=name)
    if not np.allclose(arr, arr.T, rtol=1e-10, atol=1e-12):
        raise ValueError(f"{name} must be symmetric")
    eigenvalues = np.linalg.eigvalsh(arr)
    scale = max(1.0, float(np.max(np.abs(arr))))
    if float(np.min(eigenvalues)) < -1e-10 * scale:
        raise ValueError(f"{name} must be positive semidefinite")
    return arr


def require_non_empty(x: pd.Series | pd.DataFrame, name: str = "x") -> None:
    """Reject an empty Series/DataFrame (zero rows) with a clear message,
    instead of letting it reach a lower-level operation (e.g. a resample
    or index op) that raises an unrelated, confusing error."""
    if len(x) == 0:
        raise ValueError(f"{name} must not be empty")


def require_unique_axis(axis: pd.Index) -> None:
    """Require unambiguous labels, including all levels of a MultiIndex."""
    if not axis.is_unique or any(axis.get_level_values(i).hasnans for i in range(axis.nlevels)):
        raise ValueError("expected unique nonmissing axis labels")


def require_real_numeric(x: object, name: str = "x") -> None:
    """Check before converting to float, preserving nullable real observations.

    Reject implicit coercion of strings, timestamps, booleans and complex
    values. Finiteness and the handling of missing data are separate checks.
    """
    from decimal import Decimal
    from numbers import Real

    if isinstance(x, pd.DataFrame):
        if all(getattr(dtype, "kind", None) in ("i", "u", "f") for dtype in x.dtypes):
            return
        for _, column in x.items():
            require_real_numeric(column, name)
        return
    if isinstance(x, pd.Series):
        if getattr(x.dtype, "kind", None) in ("i", "u", "f"):
            return
        arr = x.to_numpy()
    elif isinstance(x, np.ndarray):
        arr = x
    else:
        # Preserve mixed Python inputs such as [True, 1.] for validation.
        arr = np.asarray(x, dtype=object)
    if arr.dtype.kind in "iuf":
        return
    if arr.dtype.kind == "O":
        for value in arr.flat:
            if value is None or value is pd.NA:
                continue
            if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
                value, (Real, Decimal)
            ):
                break
        else:
            return
    raise TypeError(f"{name} must contain real numeric values")
