"""Normal and Student-t distribution functions, implemented without scipy.

quant_core keeps scipy out of its runtime dependency set
(docs/migration/technical-spec.md section 2). These pure-Python/NumPy
functions provide standard normal and Student-t CDF, survival, quantile,
and two-sided p-value evaluations verified against scipy to tight tolerance.

Algorithms:
  - normal_cdf: closed form via ``0.5 * math.erfc(-x / sqrt(2))`` for
    accurate far-left-tail precision.
  - normal_ppf: Acklam's rational approximation refined by one step of
    Halley's method for full double precision.
  - t_sf / t_cdf / student_t_two_sided_pvalue: via the regularized
    incomplete beta function computed with Numerical Recipes ``betacf``
    using ``fpmin = 1e-300``, ``max_iter = 300``, ``math.log1p(-x)``,
    and an underflow guard for very large degrees of freedom.
"""

from __future__ import annotations

import math

import numpy as np

_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)
_ERFC_VEC = np.vectorize(lambda v: 0.5 * math.erfc(-float(v) / _SQRT2), otypes=[float])


def normal_cdf(x: np.ndarray | float) -> np.ndarray | float:
    """Standard normal CDF ``P(Z <= x)``, elementwise.

    Uses ``0.5 * math.erfc(-x / sqrt(2))`` to retain relative accuracy in
    the far left tail while preserving ``NaN``.
    """
    if np.isscalar(x) or np.ndim(x) == 0:
        xv = float(np.asarray(x, dtype=float))
        if math.isnan(xv):
            return float("nan")
        return float(0.5 * math.erfc(-xv / _SQRT2))
    arr = np.asarray(x, dtype=float)
    return _ERFC_VEC(arr)


def normal_ppf(p: np.ndarray | float) -> np.ndarray | float:
    """Inverse standard normal CDF (quantile function), elementwise.

    Returns ``-inf`` for ``p <= 0.0``, ``+inf`` for ``p >= 1.0``, and
    ``NaN`` for ``p = NaN``.

    Acklam's algorithm: https://web.archive.org/web/20151030215612/http://home.online.no/~pjacklam/notes/invnorm/
    """
    p_arr = np.atleast_1d(np.asarray(p, dtype=float))
    out = np.empty_like(p_arr)

    a = [
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    ]
    d = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    ]

    p_low = 0.02425
    p_high = 1.0 - p_low

    for i, pv in enumerate(p_arr):
        if math.isnan(pv):
            out[i] = float("nan")
            continue
        if pv <= 0.0:
            out[i] = -np.inf
            continue
        if pv >= 1.0:
            out[i] = np.inf
            continue
        if pv < p_low:
            q = math.sqrt(-2.0 * math.log(pv))
            x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
                (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
            )
        elif pv <= p_high:
            q = pv - 0.5
            r = q * q
            x = (
                (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
                * q
                / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
            )
        else:
            q = math.sqrt(-2.0 * math.log(1.0 - pv))
            x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
                (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
            )
        # One step of Halley's rational method refines to ~full double precision.
        e = 0.5 * math.erfc(-x / _SQRT2) - pv
        u = e * _SQRT2PI * math.exp(0.5 * x * x)
        x = x - u / (1.0 + 0.5 * x * u)
        out[i] = x

    return float(out[0]) if np.isscalar(p) or np.ndim(p) == 0 else out


def _betacf(a: float, b: float, x: float, *, max_iter: int = 300, eps: float = 3e-14) -> float:
    """Continued-fraction evaluation for the incomplete beta function
    (Numerical Recipes ``betacf`` with hardened underflow guard)."""
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function ``I_x(a, b)``."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_beta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    log_bt = ln_beta + a * math.log(x) + b * math.log1p(-x)
    front = 0.0 if log_bt < -745.0 else math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return float(min(1.0, max(0.0, front * _betacf(a, b, x) / a)))
    return float(min(1.0, max(0.0, 1.0 - front * _betacf(b, a, 1.0 - x) / b)))


def t_sf(x: np.ndarray | float, *, df: float) -> np.ndarray | float:
    """Student-t survival function: ``P(T > x)`` for ``T ~ t(df)``.

    Preserves ``NaN``; returns ``0.0`` for ``+inf`` and ``1.0`` for ``-inf``.
    Raises ``ValueError`` if ``df`` is not finite and strictly positive.
    """
    df_f = float(df)
    if not math.isfinite(df_f) or df_f <= 0.0:
        raise ValueError(f"t_sf: df must be finite and > 0, got {df!r}")
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    out = np.empty_like(x_arr)
    for i, xv in enumerate(x_arr):
        if math.isnan(xv):
            out[i] = float("nan")
            continue
        if not math.isfinite(xv):
            out[i] = 0.0 if xv > 0.0 else 1.0
            continue
        val = float(xv)
        prob = (
            0.0 if abs(val) > 1e150 else 0.5 * _betainc(0.5 * df_f, 0.5, df_f / (df_f + val * val))
        )
        out[i] = prob if val > 0.0 else 1.0 - prob
    return float(out[0]) if np.isscalar(x) or np.ndim(x) == 0 else out


def t_cdf(x: np.ndarray | float, *, df: float) -> np.ndarray | float:
    """Student-t CDF: ``P(T <= x)`` for ``T ~ t(df)``.

    Uses symmetry ``P(T <= x) = P(T > -x) = t_sf(-x, df=df)`` for ``x < 0``
    to avoid catastrophic cancellation from ``1 - t_sf(x)`` in the left tail.
    """
    arr = np.asarray(x, dtype=float)
    is_scalar = np.isscalar(x) or np.ndim(x) == 0
    neg = arr < 0.0
    if is_scalar:
        val = float(arr)
        return float(t_sf(-val, df=df)) if val < 0.0 else float(1.0 - t_sf(val, df=df))
    out = np.empty_like(arr, dtype=float)
    if np.any(neg):
        out[neg] = np.asarray(t_sf(-arr[neg], df=df), dtype=float)
    if np.any(~neg):
        out[~neg] = 1.0 - np.asarray(t_sf(arr[~neg], df=df), dtype=float)
    return out


def student_t_two_sided_pvalue(t_stat: float, *, df: float) -> float:
    """Two-sided Student-t p-value: ``P(|T| >= |t_stat|)`` for ``T ~ t(df)``.

    Returns ``NaN`` when ``t_stat`` is ``NaN``, ``0.0`` when ``t_stat`` is
    infinite, and raises ``ValueError`` if ``df`` is not finite and ``> 0``.
    """
    df_f = float(df)
    if not math.isfinite(df_f) or df_f <= 0.0:
        raise ValueError(f"student_t_two_sided_pvalue: df must be finite and > 0, got {df!r}")
    tv = float(t_stat)
    if math.isnan(tv):
        return float("nan")
    if math.isinf(tv):
        return 0.0
    p = 2.0 * float(t_sf(abs(tv), df=df_f))
    return float(min(1.0, max(0.0, p)))


__all__ = [
    "normal_cdf",
    "normal_ppf",
    "student_t_two_sided_pvalue",
    "t_cdf",
    "t_sf",
]
