"""Cross-sectional neutralization via OLS residuals."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._validate import require_dataframe


def neutralize(
    panel: pd.DataFrame,
    *,
    industry: pd.Series,
    min_group_size: int = 10,
    on_insufficient: str = "nan",
) -> pd.DataFrame:
    """Industry-neutralize a factor panel via per-date OLS residuals.

    For each date, regresses the cross-sectional percentile rank of
    ``panel`` against one-hot industry dummies and returns the residuals.
    Dates with fewer than ``min_group_size`` valid observations, with only
    one distinct industry, or with a failed least-squares solve follow the
    explicit ``on_insufficient`` policy. The safe default is ``"nan"`` so a
    caller cannot accidentally treat an unneutralized row as neutralized.

    Parameters
    ----------
    panel : pd.DataFrame
        Wide panel, index=date, columns=symbol.
    industry : pd.Series
        Industry label per symbol, indexed by symbol.
    min_group_size : int
        Minimum valid observations required to attempt neutralization.
    on_insufficient : {"nan", "passthrough", "raise"}
        Behavior when neutralization cannot be performed.
    """
    require_dataframe(panel, "panel")
    if min_group_size <= 0:
        raise ValueError("neutralize: min_group_size must be positive")
    if on_insufficient not in {"nan", "passthrough", "raise"}:
        raise ValueError("neutralize: on_insufficient must be 'nan', 'passthrough', or 'raise'")
    industry = industry.reindex(panel.columns)
    result = panel.copy() * np.nan

    def _handle_insufficient(date: object, row: pd.Series, reason: str) -> None:
        if on_insufficient == "passthrough":
            result.loc[date, row.index] = row.to_numpy()
        elif on_insufficient == "raise":
            raise ValueError(f"neutralize: cannot neutralize date {date!r}: {reason}")

    for date in panel.index:
        row = panel.loc[date].dropna()
        labels = industry.reindex(row.index)
        row = row[labels.notna()]
        labels = labels[labels.notna()]
        if len(row) < min_group_size:
            _handle_insufficient(date, row, f"{len(row)} observations < {min_group_size}")
            continue
        dummies = pd.get_dummies(labels)
        if dummies.shape[1] < 2:
            _handle_insufficient(date, row, "fewer than two distinct industries")
            continue
        y = row.rank(pct=True).to_numpy()
        try:
            beta, *_ = np.linalg.lstsq(dummies.to_numpy(dtype=float), y, rcond=None)
            resid = y - dummies.to_numpy(dtype=float) @ beta
            result.loc[date, row.index] = resid
        except np.linalg.LinAlgError:
            _handle_insufficient(date, row, "least-squares solve failed")

    return result


def fwl_neutralize(
    panel: pd.DataFrame,
    *,
    industry: pd.Series | pd.DataFrame | None = None,
    style_controls: object = (),
    eligible: pd.DataFrame | None = None,
    min_cross_section: int = 10,
) -> pd.DataFrame:
    """Frisch-Waugh-Lovell cross-sectional neutralization against industry
    fixed effects and zero or more continuous style controls.

    For each date:
      1. Restricts to rows where ``eligible`` is ``True`` (missing entries excluded),
         ``panel`` and all ``style_controls`` are finite, and ``industry``
         (if provided) is non-null.
      2. Requires ``n >= min_cross_section`` and ``n > n_groups + k``.
      3. Demeans ``y`` and style matrix ``X`` within each industry group
         (or globally when ``industry`` is ``None``).
      4. Applies column L2 scaling on demeaned ``X`` before SVD ``lstsq``
         so multi-scale controls (e.g. ``1e12`` market cap vs ``1e-6`` beta)
         remain well-conditioned, then restores ``y`` scale.
    """
    require_dataframe(panel, "panel")
    if (
        isinstance(min_cross_section, bool)
        or not isinstance(min_cross_section, int)
        or min_cross_section < 1
    ):
        raise ValueError(
            f"fwl_neutralize: min_cross_section must be a positive int, got {min_cross_section!r}"
        )
    controls = list(style_controls)  # type: ignore[call-overload]
    for control_index, ctrl in enumerate(controls):
        require_dataframe(ctrl, f"style_controls[{control_index}]")
    if eligible is not None:
        require_dataframe(eligible, "eligible")

    dates = panel.index
    cols = panel.columns
    n_t, n_n = panel.shape
    out = np.full((n_t, n_n), np.nan, dtype=np.float64)
    if n_t == 0 or n_n == 0:
        return pd.DataFrame(out, index=dates, columns=cols)

    f_arr = panel.to_numpy(dtype=np.float64, copy=False)
    style_arrs = [
        ctrl.reindex(index=dates, columns=cols).to_numpy(dtype=np.float64, copy=False)
        for ctrl in controls
    ]
    k = len(style_arrs)

    if eligible is not None:
        e_arr = (
            eligible.reindex(index=dates, columns=cols)
            .eq(True)
            .to_numpy(dtype=bool, na_value=False)
        )
    else:
        e_arr = np.ones((n_t, n_n), dtype=bool)

    ind_static: np.ndarray | None = None
    ind_df_arr: np.ndarray | None = None
    if isinstance(industry, pd.Series):
        ind_static = industry.reindex(cols).to_numpy(dtype=object)
    elif isinstance(industry, pd.DataFrame):
        ind_df_arr = industry.reindex(index=dates, columns=cols).to_numpy(dtype=object)
    elif industry is not None:
        raise TypeError("fwl_neutralize: industry must be a Series, DataFrame, or None")

    for t in range(n_t):
        valid = e_arr[t] & np.isfinite(f_arr[t])
        for sa in style_arrs:
            valid &= np.isfinite(sa[t])
        ind_row: np.ndarray | None = None
        if ind_static is not None:
            ind_row = ind_static
        elif ind_df_arr is not None:
            ind_row = ind_df_arr[t]
        if ind_row is not None:
            valid &= pd.notna(ind_row)

        idx = np.flatnonzero(valid)
        n = idx.size
        if n < min_cross_section:
            continue

        y = f_arr[t, idx].astype(np.float64, copy=True)
        y_scale = float(np.max(np.abs(y)))
        if y_scale > 0.0 and np.isfinite(y_scale):
            y /= y_scale
        else:
            y_scale = 1.0

        x_mat = (
            np.column_stack([sa[t, idx] for sa in style_arrs]).astype(np.float64, copy=True)
            if k > 0
            else None
        )
        if x_mat is not None:
            x_pre_max = np.max(np.abs(x_mat), axis=0)
            nz_pre = np.isfinite(x_pre_max) & (x_pre_max > 0.0)
            if bool(nz_pre.any()):
                x_mat[:, nz_pre] /= x_pre_max[nz_pre]

        if ind_row is not None:
            ind_clean = np.array([str(v).strip() for v in ind_row[idx]], dtype=object)
            cats, inv = np.unique(ind_clean, return_inverse=True)
            n_g = cats.size
            if n <= n_g + k:
                continue
            counts = np.bincount(inv, minlength=n_g).astype(np.float64)
            y_dm = y - (np.bincount(inv, weights=y, minlength=n_g) / counts)[inv]
            if x_mat is not None:
                x_dm = np.empty_like(x_mat)
                for j in range(k):
                    col = x_mat[:, j]
                    x_dm[:, j] = col - (np.bincount(inv, weights=col, minlength=n_g) / counts)[inv]
            else:
                x_dm = None
        else:
            if n <= 1 + k:
                continue
            y_dm = y - float(np.mean(y))
            x_dm = (x_mat - np.mean(x_mat, axis=0, keepdims=True)) if x_mat is not None else None

        if x_dm is not None:
            col_norms = np.linalg.norm(x_dm, axis=0)
            keep_cols = np.isfinite(col_norms) & (col_norms > 1e-12)
            if bool(keep_cols.any()):
                x_scaled = x_dm[:, keep_cols] / col_norms[keep_cols]
                try:
                    beta, *_ = np.linalg.lstsq(x_scaled, y_dm, rcond=None)
                    resid = y_dm - x_scaled @ beta
                except np.linalg.LinAlgError:
                    continue
            else:
                resid = y_dm
        else:
            resid = y_dm

        resid *= y_scale
        if np.all(np.isfinite(resid)):
            out[t, idx] = resid

    return pd.DataFrame(out, index=dates, columns=cols)
