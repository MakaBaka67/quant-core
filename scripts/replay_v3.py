"""Optional offline consumer checks. Supply isolated consumer imports on PYTHONPATH.

Run with an installed wheel and an explicit local research data directory.
Print aggregate diagnostics only. Do not call data providers or place orders.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from quant_core import __version__, evaluation, execution, portfolio, risk
from quant_core.timeseries._revision import revision_indexer


def _financials(data: Path) -> None:
    from factor_compute.qdata_provider import _as_of_panel

    # Restrict to comparable histories. Ambiguous same-day conflicting
    # releases require a source-specific priority that is unavailable here.
    inputs = sorted((data / "tushare" / "income").glob("sh_*.parquet"))[:30]
    if not inputs:
        raise ValueError("missing income history")
    f = (
        pd.concat(
            [
                pd.read_parquet(path, columns=["stock_code", "stat_date", "ann_date", "n_income"])
                for path in inputs
            ],
            ignore_index=True,
        )
        .dropna()
        .drop_duplicates()
    )
    f = f.rename(columns={"stock_code": "symbol"})
    f["date"] = pd.to_datetime(f.stat_date.astype(str), format="%Y%m%d")
    f["pub_date"] = pd.to_datetime(f.ann_date.astype(str), format="%Y%m%d")
    f["known"] = f[["date", "pub_date"]].max(axis=1)
    # Fingerprint the input before resolving same-day conflicts.
    print(
        "financial rows sha256",
        hashlib.sha256(pd.util.hash_pandas_object(f, index=False).to_numpy().tobytes()).hexdigest(),
    )
    dup = f.duplicated(["symbol", "date", "known"], keep=False)
    excluded = f.loc[dup, "symbol"].unique()
    if len(excluded):
        # Unresolved conflicting revisions must be explicitly rejected.
        key = f.loc[dup, ["symbol", "date", "known"]].iloc[[0]]
        try:
            revision_indexer(
                f.assign(id=np.arange(len(f))),
                key,
                keys=["symbol"],
                period="date",
                event_id="id",
                known_at="known",
                as_of="known",
                priority=None,
                allow_exact_matches=True,
            )
        except ValueError as exc:
            if "ambiguous top revision" not in str(exc):
                raise
        else:
            raise AssertionError("ambiguous same-day disclosure accepted")
    f = f[~f.symbol.isin(excluded)].reset_index(drop=True)
    f["id"] = f.index
    symbols = sorted(f.symbol.unique())
    if not symbols:
        raise ValueError("no comparable financial reports")
    days = pd.date_range("2021-01-01", "2026-06-01", freq="MS")
    ref = _as_of_panel(
        f,
        value_field="n_income",
        evaluation_dates=days,
        instruments=symbols,
        require_published=True,
    )
    pairs = f[["symbol", "date"]].drop_duplicates()
    result = []
    for day in days:
        q = pairs.assign(cut=day.as_unit("ns"))
        selected = revision_indexer(
            f,
            q,
            keys=["symbol"],
            period="date",
            event_id="id",
            known_at="known",
            as_of="cut",
            priority=None,
            allow_exact_matches=True,
        )
        visible = f.iloc[selected.position.dropna().to_numpy(dtype=int)]
        latest = (
            visible.sort_values("date")
            .drop_duplicates("symbol", keep="last")
            .set_index("symbol")
            .n_income
        )
        result.append(latest.reindex(symbols))
    np.testing.assert_allclose(np.asarray(result), ref.loc[days, symbols], equal_nan=True)
    print(
        "PIT",
        len(f),
        "events",
        len(symbols),
        "issuers",
        len(days),
        "cuts",
        len(excluded),
        "excluded issuers",
    )


def _research(data: Path) -> None:
    from factor_compute.factors._panel_ops import rolling_corr_2d, rolling_cov_2d
    from factor_evaluation._groups import assign_cross_section_groups_batch, masked_corr_2d
    from fpe.paper.model import _empirical_cvar

    from quant_core.indicators import ts_corr, ts_cov

    path = data / "panel_with_correct_returns_extended.parquet"
    with path.open("rb") as fh:
        print("panel sha256", hashlib.file_digest(fh, "sha256").hexdigest())
    f = pd.read_parquet(
        path, columns=["stock_code", "trade_date", "v9_pure_strev1", "correct_fwd_ret_1"]
    )
    panel = f.set_index(["trade_date", "stock_code"]).unstack().sort_index()  # noqa: PD010 - reject duplicate observations
    factor = panel["v9_pure_strev1"].astype(float)
    # This snapshot stores percentage points. Labels only enter evaluation.
    r = panel["correct_fwd_ret_1"].astype(float) / 100
    x, y = factor.to_numpy(), r.to_numpy()
    eligible = np.isfinite(x)
    old, _ = assign_cross_section_groups_batch(x, eligible, 5)
    g = evaluation.cross_sectional_quantile_groups(x, n_groups=5, mask=eligible)
    np.testing.assert_array_equal(old, g)
    valid = eligible & np.isfinite(y)
    old_ic = masked_corr_2d(x, y, valid, method="pearson")
    ic = evaluation.masked_cross_sectional_ic(x, y, mask=valid, method="pearson")
    # Independent exact-constant oracle. Record, never suppress, a consumer
    # that interprets numerical dust as an observed correlation.
    const = np.array(
        [
            len(np.unique(a[m])) == 1 or len(np.unique(b[m])) == 1
            for a, b, m in zip(x, y, valid, strict=True)
        ]
    )
    if not np.isnan(ic[const]).all():
        raise AssertionError("defined IC on a constant cross-section")
    for k in np.flatnonzero(const & np.isfinite(old_ic)):
        print("constant IC correction", panel.index[k], old_ic[k], "-> NaN")
    np.testing.assert_allclose(ic[~const], old_ic[~const], rtol=1e-9, atol=1e-12, equal_nan=True)
    if not np.isfinite(ic).any():
        raise ValueError("no comparable IC dates")
    res = evaluation.weighted_group_returns(
        pd.DataFrame(g, index=r.index, columns=r.columns),
        r,
        pd.DataFrame(1.0, index=r.index, columns=r.columns),
        n_groups=5,
        missing="omit",
        min_observations=1,
        min_weight_coverage=0,
    )
    for j in range(1, 6):
        ref = r.where(old == j).mean(axis=1)
        np.testing.assert_allclose(ref, res.value[j], atol=1e-12, equal_nan=True)
        sample = ref.dropna().to_numpy()
        np.testing.assert_allclose(
            risk.historical_cvar(sample, level=0.95, boundary_tolerance=1e-15),
            _empirical_cvar(sample, 0.95),
            atol=1e-12,
        )
    previous = factor.shift(1)
    n = (factor.notna() & previous.notna()).rolling(20, min_periods=1).sum()
    for old_op, op in ((rolling_cov_2d, ts_cov), (rolling_corr_2d, ts_corr)):
        expected = old_op(x, previous.to_numpy(), 20)
        actual = op(factor, previous, window=20).where(n >= 10)
        actual.iloc[:19] = np.nan
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-9, equal_nan=True)
    print(
        "research",
        len(f),
        "rows",
        x.shape,
        "panel",
        np.isfinite(ic).sum(),
        "IC dates",
        int(res.n_observed.sum().sum()),
        "observed",
    )


def _execution(bundle: Path) -> None:
    from etf_strategy_admission.execution import execute_rebalance
    from etf_strategy_admission.models import ExecutionScenario

    master = pd.read_parquet(bundle / "instrument_master.parquet")
    codes = ["510300.SH", "510500.SH"]
    market = pd.read_parquet(bundle / "etf_market_daily.parquet")
    market = market[market.security_code.isin(codes)]
    print(
        "ETF bars sha256",
        hashlib.sha256(
            pd.util.hash_pandas_object(market, index=False).to_numpy().tobytes()
        ).hexdigest(),
    )
    sessions = sorted(market.trade_date.unique())[-61:]
    if len(sessions) != 61:
        raise ValueError("require 61 sessions")

    def closing(day):
        return (
            market[market.trade_date == day].set_index("security_code").close.loc[codes].to_dict()
        )

    prices = closing(sessions[0])
    count = 0
    scenario = ExecutionScenario(
        scenario_id="shadow", participation_rate=0.01, min_trade_notional=100.0, lot_size=100
    )
    cash = 1_000_000.0
    holdings: dict[str, float] = {}
    for step, day in enumerate(sessions[1:]):
        bars = market.loc[market.trade_date == day].copy()
        opening = cash + sum(q * prices[k] for k, q in holdings.items())
        b = pd.Series([0.6, 0.4] if step % 2 == 0 else [0.2, 0.8])
        c = pd.DataFrame(np.eye(2), columns=codes)
        targets = portfolio.lookthrough_weights(b, c, missing="raise").exposure
        result = execute_rebalance(
            run_id="offline",
            strategy_id="fixture",
            strategy_version="v1",
            intent_id=str(step),
            trade_date=pd.Timestamp(day),
            current_prices=prices,
            execution_bars=bars,
            target_weights=targets.to_dict(),
            current_holdings=holdings,
            cash=cash,
            scenario=scenario,
            nav=opening,
            instrument_master=master,
        )
        filled = result.records.loc[result.records.filled_shares > 0]
        if filled.empty or not filled.order_id.is_unique:
            raise ValueError("missing or duplicate fixture fills")
        sign = filled.side.map({"buy": 1, "sell": -1})
        delta = execution.net_trade_quantities(
            sign * filled.filled_shares, asset_keys=filled.security_code
        )
        np.testing.assert_allclose(
            filled.filled_shares * filled.execution_price,
            filled.filled_notional,
            atol=1e-8,
            rtol=1e-12,
        )
        for k in set(holdings) | set(result.holdings_after) | set(delta.net.index):
            np.testing.assert_equal(
                holdings.get(k, 0) + delta.net.get(k, 0), result.holdings_after.get(k, 0)
            )
        np.testing.assert_allclose(
            cash - (sign * filled.filled_notional).sum() - filled.explicit_fees.sum(),
            result.cash_after,
            rtol=0,
            atol=1e-8,
        )
        marks = closing(day)
        end = result.cash_after + sum(q * marks[k] for k, q in result.holdings_after.items())
        holding_pnl = sum(q * (marks[k] - prices[k]) for k, q in holdings.items())
        trade_pnl = (
            sign * (filled.filled_shares * filled.security_code.map(marks) - filled.filled_notional)
        ).sum()
        np.testing.assert_allclose(
            end - opening, holding_pnl + trade_pnl - filled.explicit_fees.sum(), atol=1e-8, rtol=0
        )
        count += len(filled)
        prices = marks
        cash = result.cash_after
        holdings = dict(result.holdings_after)
    print("simulated rebalances", len(sessions) - 1, "fills", count, "last session", sessions[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    root = args.data
    print("quant-core", __version__)
    _financials(root)
    _research(root)
    _execution(args.bundle)
