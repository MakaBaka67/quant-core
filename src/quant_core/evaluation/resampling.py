"""Block bootstrap and permutation resampling tests.

Ports analysis_v2/evaluation/robustness/bootstrap.py::block_bootstrap_ic_test
and analysis_v2/core/ic_core.py::block_bootstrap_ic_test -- these turned out
to be the same algorithm duplicated verbatim in two files (a same-name,
two-file duplicate flagged in docs/migration/inventory.md B4), so this is
one port, not a reconciliation of two.

``permutation_test_mean`` is new: a generic sign-flip permutation test for
whether a sample's mean differs from zero, the "置换检验" (permutation
test) ADR-0006 tier-1 names alongside block bootstrap. analysis_v2 has a
permutation test too (``anti_overfit.py::_placebo_permutation``), but it
is embedded in a specific cross-sectional-factor-panel workflow (per-date
IC recomputation with `scipy.stats.spearmanr`), not a standalone
extractable function -- this is a from-the-textbook implementation
instead, independently checked against ``scipy.stats.permutation_test``
in the differential suite.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._validate import require_no_inf, require_positive_integer
from quant_core.evaluation._stats import t_cdf


def block_bootstrap_mean(
    values: np.ndarray,
    *,
    block_size: int,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Moving-block bootstrap of the sample mean.

    Resamples ``values`` in contiguous blocks of ``block_size`` (rather
    than i.i.d. per-element resampling) so that autocorrelation in the
    original series is preserved in each bootstrap draw. Returns an array
    of ``n_bootstrap`` bootstrap sample means.

    Parameters
    ----------
    rng : numpy.random.Generator
        No default -- see docs/api-design.md section 6.
    """
    require_positive_integer(block_size, "block_bootstrap_mean: block_size")
    require_positive_integer(n_bootstrap, "block_bootstrap_mean: n_bootstrap")
    values = np.asarray(values, dtype=float)
    require_no_inf(values, "block_bootstrap_mean: values")
    n = len(values)
    if n == 0:
        return np.array([])
    n_blocks = int(np.ceil(n / block_size))
    means = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        start_indices = rng.integers(0, max(1, n - block_size + 1), size=n_blocks)
        sample = np.concatenate([values[s : s + block_size] for s in start_indices])[:n]
        means[i] = np.mean(sample)
    return means


def block_bootstrap_ic_test(
    ic_series: pd.Series,
    *,
    block_size: int = 4,
    n_bootstrap: int = 1000,
    alpha: float = 0.1,
    rng: np.random.Generator,
) -> dict:
    """Block-bootstrap significance test for an IC series' mean.

    Combines a parametric one-sample t-test (H0: mean(IC) <= 0, one-sided)
    with a nonparametric block-bootstrap p-value, so the two can be
    compared -- large disagreement between them is itself a useful signal
    that the IC series' autocorrelation structure is unusual.

    Parameters
    ----------
    alpha : float
        Significance level for ``is_significant``, applied to the
        block-bootstrap one-sided p-value (H0: mean(IC) <= 0).
    rng : numpy.random.Generator
        No default -- see docs/api-design.md section 6.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"block_bootstrap_ic_test: alpha must be in (0, 1), got {alpha}")
    require_positive_integer(block_size, "block_bootstrap_ic_test: block_size")
    require_positive_integer(n_bootstrap, "block_bootstrap_ic_test: n_bootstrap")
    clean = ic_series.dropna()
    require_no_inf(clean.to_numpy(), "block_bootstrap_ic_test: ic_series")
    n = len(clean)
    if n < 10:
        return {
            "mean_ic": float("nan"),
            "std_ic": float("nan"),
            "t_stat": float("nan"),
            "p_value": float("nan"),
            "bootstrap_p_value": float("nan"),
            "is_significant": False,
            "n_periods": n,
        }

    mean_ic = float(clean.mean())
    std_ic = float(clean.std())

    t_stat = mean_ic / (std_ic / np.sqrt(n) + 1e-8)
    p_value = float(1.0 - t_cdf(t_stat, df=n - 1))

    bootstrap_means = block_bootstrap_mean(
        clean.to_numpy(), block_size=block_size, n_bootstrap=n_bootstrap, rng=rng
    )
    bootstrap_p_value = float(np.mean(bootstrap_means <= 0))

    return {
        "mean_ic": mean_ic,
        "std_ic": std_ic,
        "t_stat": t_stat,
        "p_value": p_value,
        "bootstrap_p_value": bootstrap_p_value,
        "is_significant": bootstrap_p_value < alpha,
        "n_periods": n,
    }


def permutation_test_mean(
    values: np.ndarray,
    *,
    n_permutations: int,
    rng: np.random.Generator,
    alternative: str = "two-sided",
) -> dict:
    """Sign-flip permutation test for H0: the sample's mean is zero.

    Under H0 (the data-generating process is symmetric about zero), each
    observation's sign is exchangeable, so randomly flipping signs
    ``n_permutations`` times and recomputing the mean each time builds an
    exact, assumption-light null distribution for the observed mean --
    unlike a t-test, this makes no normality assumption.

    Parameters
    ----------
    rng : numpy.random.Generator
        No default -- see docs/api-design.md section 6.
    alternative : {"two-sided", "greater", "less"}
        Matches scipy.stats's convention and default ("two-sided"), which
        this function's differential test checks against directly.

    Notes
    -----
    NaN values are dropped before computing the observed mean and before
    permuting (matching this package's other resampling functions'
    treatment of missing data).
    """
    require_positive_integer(n_permutations, "permutation_test_mean: n_permutations")
    valid = np.asarray(values, dtype=float)
    require_no_inf(valid, "permutation_test_mean: values")
    valid = valid[~np.isnan(valid)]
    n = valid.size
    if n == 0:
        return {
            "observed_mean": float("nan"),
            "p_value": float("nan"),
            "n_permutations": n_permutations,
            "n_obs": 0,
        }

    observed = float(valid.mean())
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_permutations, n))
    permuted_means = (signs * valid).mean(axis=1)

    if alternative == "two-sided":
        p_value = float(np.mean(np.abs(permuted_means) >= abs(observed)))
    elif alternative == "greater":
        p_value = float(np.mean(permuted_means >= observed))
    elif alternative == "less":
        p_value = float(np.mean(permuted_means <= observed))
    else:
        raise ValueError(
            f"permutation_test_mean: unknown alternative {alternative!r}, "
            "expected 'two-sided', 'greater', or 'less'"
        )

    return {
        "observed_mean": observed,
        "p_value": p_value,
        "n_permutations": n_permutations,
        "n_obs": n,
    }


def block_sign_flip_test(
    values: np.ndarray | pd.Series,
    *,
    block_size: int,
    n_permutations: int,
    rng: np.random.Generator,
    statistic: str = "sharpe",
) -> dict[str, object]:
    """Block sign-flip permutation test preserving short-range autocorrelation.

    Splits the finite sequence into contiguous blocks of length ``block_size``
    and flips the sign of each block jointly by ``{-1, +1}`` per permutation,
    evaluating the exact Phipson-Smyth finite-sample one-sided p-value
    ``(ge_count + 1) / (n_permutations + 1)``.

    Parameters
    ----------
    statistic : {"sharpe", "mean"}
        Test statistic evaluated on each sign-flipped path. ``"sharpe"``
        computes unannualized ``mean / (std(ddof=1) + 1e-12)``.
    rng : numpy.random.Generator
        Explicit RNG instance.
    """
    require_positive_integer(block_size, "block_sign_flip_test: block_size")
    require_positive_integer(n_permutations, "block_sign_flip_test: n_permutations")
    if statistic not in {"sharpe", "mean"}:
        raise ValueError(
            f"block_sign_flip_test: statistic must be 'sharpe' or 'mean', got {statistic!r}"
        )
    raw = np.asarray(values, dtype=float)
    if raw.ndim != 1:
        raise ValueError(f"block_sign_flip_test: values must be 1D, got shape {raw.shape}")
    require_no_inf(raw, "block_sign_flip_test: values")
    valid = raw[~np.isnan(raw)]
    n = valid.size
    if n < 2:
        return {
            "observed": float("nan"),
            "p_value": float("nan"),
            "null_distribution": np.array([], dtype=float),
            "n_permutations": n_permutations,
        }

    def _stat_1d(arr: np.ndarray) -> float:
        m = float(np.mean(arr))
        if statistic == "mean":
            return m
        sd = float(np.std(arr, ddof=1))
        return m / (sd + 1e-12)

    observed = _stat_1d(valid)
    n_blocks = int(np.ceil(n / block_size))
    block_ids = np.arange(n) // block_size
    block_signs = rng.choice(np.array([-1.0, 1.0]), size=(n_permutations, n_blocks))
    elem_signs = block_signs[:, block_ids]
    permuted = elem_signs * valid[None, :]
    means = permuted.mean(axis=1)
    if statistic == "mean":
        null_dist = means
    else:
        stds = permuted.std(axis=1, ddof=1)
        null_dist = means / (stds + 1e-12)

    ge_count = int(np.sum(null_dist >= observed))
    p_value = float((ge_count + 1) / (n_permutations + 1))
    return {
        "observed": float(observed),
        "p_value": p_value,
        "null_distribution": null_dist,
        "n_permutations": n_permutations,
    }


def block_bootstrap_path_metrics(
    returns: np.ndarray | pd.Series,
    *,
    block_size: int,
    n_bootstrap: int,
    periods_per_year: float,
    rng: np.random.Generator,
    circular: bool = False,
    horizon: int | None = None,
) -> dict[str, np.ndarray]:
    """Moving- or circular-block bootstrap producing path-level CAGR, Sharpe,
    and 1.0-anchored maximum drawdown distributions.

    Returns ``{"cagr", "sharpe", "max_drawdown"}``, each a 1D float64 array
    of length ``n_bootstrap``. ``max_drawdown`` uses the package's negative
    convention in ``[-1, 0]`` (and ``-1.0`` if any compounded wealth hits
    ``<= 0``). ``sharpe`` is arithmetic annualized with ``ddof=1``.
    """
    require_positive_integer(block_size, "block_bootstrap_path_metrics: block_size")
    require_positive_integer(n_bootstrap, "block_bootstrap_path_metrics: n_bootstrap")
    if not np.isfinite(periods_per_year) or periods_per_year <= 0.0:
        raise ValueError(
            "block_bootstrap_path_metrics: periods_per_year must be finite and positive"
        )
    raw = np.asarray(returns, dtype=float)
    if raw.ndim != 1:
        raise ValueError(f"block_bootstrap_path_metrics: returns must be 1D, got shape {raw.shape}")
    require_no_inf(raw, "block_bootstrap_path_metrics: returns")
    valid = raw[~np.isnan(raw)]
    n = valid.size
    if n == 0:
        empty = np.array([], dtype=float)
        return {"cagr": empty, "sharpe": empty.copy(), "max_drawdown": empty.copy()}

    path_len = n if horizon is None else int(horizon)
    require_positive_integer(path_len, "block_bootstrap_path_metrics: horizon")

    eff_block = min(block_size, n)
    n_blocks = int(np.ceil(path_len / eff_block))
    offsets = np.arange(eff_block, dtype=int)
    max_start = n if circular else max(1, n - eff_block + 1)

    cagr_out = np.empty(n_bootstrap, dtype=float)
    sharpe_out = np.empty(n_bootstrap, dtype=float)
    mdd_out = np.empty(n_bootstrap, dtype=float)
    sqrt_ppy = float(np.sqrt(periods_per_year))
    years = path_len / float(periods_per_year)

    for i in range(n_bootstrap):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx = (starts[:, None] + offsets[None, :]).ravel()[:path_len]
        if circular:
            idx = idx % n
        path = valid[idx]

        sd = float(np.std(path, ddof=1)) if path_len >= 2 else 0.0
        sharpe_out[i] = (float(np.mean(path)) / sd * sqrt_ppy) if sd > 1e-15 else 0.0

        growth = 1.0 + path
        if np.any(growth <= 0.0):
            cagr_out[i] = -1.0
            mdd_out[i] = -1.0
            continue
        log_eq = np.cumsum(np.log(growth))
        total_log = float(log_eq[-1])
        ann_log = total_log / years
        cagr_out[i] = float(np.expm1(np.clip(ann_log, -700.0, 700.0)))
        peak_log = np.maximum(0.0, np.maximum.accumulate(log_eq))
        worst_log_dd = float(np.min(log_eq - peak_log))
        mdd_out[i] = float(np.expm1(np.clip(worst_log_dd, -700.0, 0.0)))

    return {"cagr": cagr_out, "sharpe": sharpe_out, "max_drawdown": mdd_out}
