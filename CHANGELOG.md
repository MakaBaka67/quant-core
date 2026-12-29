# Changelog

All notable changes to `quant-core` are documented here, organized by
release and, within a release, by the three change categories defined in
[docs/versioning.md](docs/versioning.md): interface changes, numerical-
semantics changes, and implementation changes. This file follows the
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) convention at the
level of "what changed and who is affected"; the batch-by-batch build
history with full implementation detail lives in
[docs/development-log.md](docs/development-log.md).

A **numerical-semantics change** (same input, different output -- including
a bug fix) is always called out explicitly with what changed, why, who is
affected, and what to do, per docs/versioning.md section 4. Everything else
here is an interface or implementation change and carries no such warning.

## [Unreleased] — 3.0.0a1

### Numerical semantics (major)

- Exact constant rows on wide strided arrays now return group zero and
  undefined IC for both the DataFrame and masked APIs. Accumulated mean
  error previously created spurious groups and finite correlations.
  DataFrame IC requires unique, nonmissing labels and intersects exact
  identifiers. Re-evaluate from the first impacted date.
- Pearson IC now scales extreme values before computing centered norms.
  Recheck previously zero or missing correlations on high-magnitude panels.
  The masked IC and quantile APIs require a finite nonnegative tolerance.
- The 3.0 preview also fixes near-singular constrained fits, group means,
  tail losses, tiny IC dispersion, long elapsed times and mixed lot sizes.
  Rerun affected comparisons. Verify asset and sample identifiers before
  upgrading. Distinct integer and floating labels that collapse in a float64
  comparison can now raise alignment errors. Supply finite real-valued inputs
  to the new numerical APIs and explicit, complete constraint labels.
- Retain the post-v2.0.0 left-tail correction for negative Student t inputs.
  For example, t=-10 with 120 degrees of freedom yields approximately
  8.57e-18 instead of zero. Recheck tail decisions when upgrading.
- To reproduce the old semantics pin v2.0.0. All 278 original signatures
  and prior domain exports are retained.

### Implementation

- Explicit formation weights and coverage, IC half-life and annualized
  ICIR, equality-constrained factor regression, look-through exposures,
  per-constraint residuals and signed request netting.
- Experimental revision and label-time policies and a bounded rolling
  reference remain internal. See [qualification](docs/v3/alpha.md).
- Encode PIT fixture times in integer nanoseconds for reproducible input
  digests across pandas 2.2 and 2.3. Frozen output positions are unchanged.

### Added

- Scenario expected shortfall with fractional boundary weights and optional
  minimum-CVaR optimization under portfolio constraints.
- Backward event matching with explicit visibility boundaries and expiry.
- Group forward returns, membership turnover, rank persistence and
  Holm/Bonferroni family-wise corrections.
- Cross-sectional WLS, breadth, first-component variance share, active
  share, weight overlap, concentration, effective holdings and weight drift.
  These are opt-in functions. No existing numerical defaults have changed.

## [2.0.0] - 2026-12-28

This maintenance release changes numerical results in four cases. Public
signatures are unchanged. Pin `v1.1.0` to reproduce affected historical
runs. Recompute results from the first affected observation before comparing
them with the new version.

### Numerical semantics (major)

- **Rebalancing** — `rebalance_backtest` now schedules the last eligible
  target at each right-closed interval's right boundary. Left labels could
  apply a future target to earlier returns. Multi-day and period-start
  schedules can change NAV, turnover and costs. Use strictly increasing,
  unique timestamps. Date each target at the first return it can earn.
  Shift decisions made at the close before supplying them.
- **Portfolio caps** — `project_capped_weights` now checks joint capacity
  when proportional redistribution stalls. Holding a shared asset could
  previously make a feasible portfolio appear infeasible. Check investment
  levels and group exposure for overlapping partitions in all three modes.
  Minimum holdings above the budget now raise `InfeasibleError`. Resolve
  conflicting lower bounds before rerunning. Proportional relaxation needs
  positive capacity.
- **Eligibility** — `fwl_neutralize` excludes missing eligibility flags.
  A missing flag could admit an outlier and change every residual for that
  date. Review affected cross sections and provide explicit eligibility.
- **Forced holdings** — `rank_buffer_selection` now retains forced
  incumbents on empty score dates and ignores missing nullable scores.
  Previously an empty panel could drop the entire selection. Review turnover
  on dates with missing scores and supply the intended forced holdings.

### Verification and maintenance

- Added regression tests, causal prefix checks and independent SciPy linear
  program comparisons for portfolio capacity. Kept existing golden values.
- Pinned external reference revisions and aligned transaction-cost and
  price-limit comparisons with their documented conventions. Core defaults
  for sell-side duty and relative price tolerance are unchanged.
- Checked solver scalar outputs and added type checking with CVXPY installed.
  Updated the lockfile to the supported pandas 2.x range.
- Feature development remains closed. Maintenance is limited to reproducible
  bugs, numerical or memory issues and compatibility fixes.

## [1.1.0] - 2026-12-27

Targeted capability consolidation release closing downstream bypass gaps, plus
initial-wealth baseline anchoring for return-based drawdowns (`c0bf96c`). Zero
existing golden anchor files modified.

### Added

- **Public distribution stats** (`quant_core.evaluation.stats`): promoted
  `normal_cdf` (using `math.erfc` for far-left-tail precision), `normal_ppf`,
  `t_sf` (hardened `fpmin=1e-300`, `max_iter=300`, `log1p(-x)`, underflow
  guard, and `NaN` preservation), `t_cdf`, and added
  `student_t_two_sided_pvalue`.
- **Inference & overfitting** (`quant_core.evaluation.significance`):
  `newey_west_variance`, `newey_west_effective_sample_size`,
  `newey_west_ols` (with optional uncompressed calendar-grid `valid_mask` and
  `NeweyWestOLSResult`), `single_series_cscv_pbo`, and `benjamini_yekutieli`.
- **Resampling** (`quant_core.evaluation.resampling`): `block_sign_flip_test`
  (preserving autocorrelation with Phipson-Smyth `+1` p-value) and
  `block_bootstrap_path_metrics` (moving/circular block bootstrap returning
  `cagr`, `sharpe`, and 1.0-anchored `max_drawdown` distributions).
- **Performance & benchmark** (`quant_core.evaluation`):
  `lo_sharpe_inference`, `downside_beta`, and `tail_correlation`.
- **Vectorized 2D IC & grouping** (`quant_core.evaluation.ic`):
  `masked_cross_sectional_ic` (exact integer `2 * average_rank`, zero Python
  fallback on ties, scale-invariant constant guard) and
  `cross_sectional_quantile_groups`.
- **Portfolio & risk** (`quant_core.portfolio.projection`,
  `quant_core.risk.covariance`): `project_capped_weights` (box + simultaneous
  multi-partition group caps, redistributing or cap-to-cash, with
  `"cash"|"relax"|"raise"` infeasibility modes) and
  `ledoit_wolf_correlation_shrinkage` (`O(T * N + N^2)` dual-Gram estimator).
- **Signals** (`quant_core.signals.ranking`): `rank_buffer_selection`
  (deterministic cross-sectional top-k selection with rank-buffer hysteresis,
  optional `max_replace`, `min_score`, `forced_hold`, and `max_per_group`).
- **Factors & indicators** (`quant_core.factors`, `quant_core.indicators`):
  `fwl_neutralize`, `rank_gaussian`, `scale_l1`, `causal_ema`, and `exp_wma`.
- **Execution** (`quant_core.execution`): `round_tiered_lots` (separate
  explicit `min_lots` and `step_lots`) and `trade_fee` (explicit rate inputs).
- **Options** (`quant_core.options`): `black_scholes_price`,
  `black_scholes_greeks` (returning `OptionGreeks`), and
  `implied_volatility`.
- **Backward-compatible keyword extensions** (all defaults preserve exact
  v1.0.2 outputs):
  - `deflated_sharpe_ratio`: `effective_n_method`, `maxlags`, `moment_floor`
  - `benjamini_hochberg`: `total_trials`
  - `sharpe_ratio`: `ddof`
  - `sortino_ratio`: `method` (`"downside_std" | "target_semideviation"`)
  - `drawdown_series`, `max_drawdown`, `calmar_ratio`: `anchor_initial`
  - `alpha_beta`: `annualize_method` (`"geometric" | "arithmetic"`)
  - `historical_cvar`: `boundary_tolerance`
  - `brinson_attribution`: `method` (`"bhb" | "bf"`)

### Fixed

- Included round 2–4 redteam audit hardening (`0b7b25d`): nullable dtype
  handling, numerical overflow guards, scalar parameter checks, and PIT
  alignment fixes (with full regression suite in
  `tests/unit/test_redteam_audit_regressions.py`).

## [1.0.2] - 2026-12-25

Closeout stabilization release aligning downstream pins across the core quant
stack and entering Bug-only maintenance mode.

### Fixed

- Consolidated audit fixes `#14`–`#58` (including poisoning `cumulative_nav`
  tail after interior missing returns) on a tagged release.
- Applied 3D OOM chunking for `transforms`, `oscillator`, and `ts_ops` to bound
  peak memory on large panels.
- Aligned `tests/differential/evaluation/test_benchmark_vs_statsmodels.py` with
  compounded period risk-free conversion (`annual_risk_free_to_period_rate`).
- Formatted Python sources/tests with `ruff format`.

## [1.0.1] - 2026-12-14

Final freeze-readiness polish: CI formatting alignment, zero-touch release and
docs automation, complete phantom-symbol cleanup, and remaining hot-path
vectorization (zero numerical-semantics changes).

### Added

- `.github/workflows/publish.yml` -- automated wheel/sdist build, isolated
  wheel smoke test, PyPI Trusted Publishing (OIDC), and GitHub Release on `v*`
  tags.
- `.github/workflows/docs.yml` -- automated MkDocs Material build and GitHub
  Pages deployment on `main`.

### Changed

- **Hot-path vectorization (implementation change, identical numerical semantics)**:
  - `evaluation.cross_sectional_ic(method="rank")` now uses a pure-NumPy
    tie-free `argsort` fast path (2.9x speedup on 2,500 x 5,000 panels:
    43.7 s -> 15.2 s), falling back to exact tie-averaged ranking per row when
    ties exist.
  - `factors.quantile_bucket` now uses vectorized `mergesort` + per-count
    cached `pd.qcut` labels (5.6 s on 2,500 x 5,000 panels).
  - `indicators.qlib_compat` (`qlib_ols_slope`, `qlib_ols_rsquare`,
    `qlib_ols_resi`) now use vectorized NumPy `sliding_window_view` + `einsum`
    instead of per-window `rolling().apply(np.polyfit)`.
- Relaxed NumPy upper bound in `pyproject.toml` from `<2.5` to `<3` for
  long-term NumPy 2.x compatibility.
- Removed remaining docstring and architecture-doc references to removed
  `runtime`, `accounting`, `fold_events`, and `legacy_*` symbols; formatted
  all Python sources with `ruff format`.

## [1.0.0] - 2026-12-13

First stable release with frozen 1.0 core boundaries (248 audited public
functions, 259 frozen API signatures, and 100% golden anchor coverage).

### Changed

- **Hot-path vectorization (implementation change, identical numerical semantics)**:
  - `evaluation.cross_sectional_ic` now computes row-wise Pearson and Rank IC
    via vectorized masked NumPy `einsum` instead of a Python per-date `.loc`
    loop (4.6x speedup on Pearson IC over a 2,500 x 5,000 panel).
  - `factors.winsorize` (`method="quantile"` and `method="mad"`) now uses
    vectorized NumPy `nanquantile`/`nanmedian` instead of `DataFrame.apply`
    (3.0x speedup on MAD winsorization over a 2,500 x 5,000 panel).
- Added [docs/benchmarks.md](docs/benchmarks.md) with reproducible 2,500-day x
  5,000-security (12.5M-cell) throughput baselines.

### Removed

- **1.0 Core boundary hardening (interface change)**:
  - Removed `quant_core.runtime` (`RuntimeKernel`, `ReceiptGate`,
    `BundleIdentity`, admission receipts) -- internal orchestration belongs in
    upper-layer runtime packages, not a stateless math core.
  - Removed `quant_core.accounting` (ledger state transitions and portfolio
    accounting value objects) -- tax-lot, dividend-withholding, and
    multi-currency accounting rules belong in execution/broker frameworks.
  - Removed `quant_core.backtest.fold_events` -- event-driven state folding
    belongs in upper-layer event engines; `quant_core.backtest` retains
    vectorized `backtest_weights`, `rebalance_backtest`, `compare_paths`, and
    `reconcile_vectorized_and_event_results`.
  - Removed six `legacy_*` compatibility shims from `quant_core.evaluation`
    (`legacy_alpha_beta`, `legacy_capture_ratios`, `legacy_treynor_ratio`,
    `legacy_newey_west_tstat`, `legacy_deflated_sharpe_significance`,
    `legacy_benjamini_hochberg`); downstream consumers migrating from older
    formulas should keep shims in their own adapter layer.

### Added

Eleven domain modules plus `attribution`, each a set of stateless functions
and immutable result objects (no I/O, no hidden state -- see
[AGENTS.md](AGENTS.md)):

- **`timeseries`** -- alignment, point-in-time joins, calendars, a
  survivorship-aware universe, and split/dividend adjustment.
- **`indicators`** -- rolling operators and technical indicators, all
  axis-polymorphic (`f(panel)[col] == f(panel[col])` for every column).
  Includes Qlib-compatible rolling operators (`qlib_compat`: `qlib_mean`,
  `qlib_std`, `qlib_sum`, `qlib_max`, `qlib_min`, `qlib_idxmax`, `qlib_idxmin`,
  `qlib_rank_pct`, `qlib_quantile`, `qlib_corr`, `qlib_ols_slope`,
  `qlib_ols_rsquare`, `qlib_ols_resi`) and Wilder/seeded smoothing primitives
  (`wilder`: `ema_seeded`, `wilder_mean_smooth`, `wilder_sum_smooth`).
- **`factors`** -- construction primitives (momentum, reversal, realized
  volatility, Amihud illiquidity, value ratios), cross-sectional processing
  (rank/zscore/winsorize/bucket), neutralization, and report-period
  arithmetic (TTM, YoY, quarterly).
- **`signals`** -- crossovers, thresholds, ranking-based long/short
  selection, holding-period and debounce logic, and an `AlphaOutput`
  combination contract.
- **`evaluation`** -- IC family, benchmark-relative statistics, drawdown and
  performance ratios, significance tests (deflated Sharpe, PBO, permutation),
  walk-forward/purged-K-fold splitting, and explicit forward-return labels
  with configurable decision-to-entry shift and holding period.
- **`risk`** -- EWMA/Newey-West/eigenfactor covariance estimation,
  Ledoit-Wolf shrinkage, exposure, and risk contribution.
- **`portfolio`** -- expected returns (historical/EWMA/Black-Litterman),
  score-to-weight conventions (rank/zscore/softmax, each named explicitly
  rather than one ambiguous default), constrained and cost-aware
  optimization, HRP, and volatility targeting.
- **`execution`** -- rebalance sizing, lot rounding, ADV participation
  limits, and Almgren-Chriss-style impact/cost models.
- **`accounting`** -- average-cost-basis ledger state transitions (fills,
  dividends, splits) and mark-to-market valuation.
- **`backtest`** -- vectorized rebalance backtesting with drift between
  rebalances, an event-fold primitive for custom event-driven backtests, and
  vectorized/event-driven path reconciliation.
- **`market_rules`** -- price-limit, suspension, T+N settlement, and
  board-lot tradability rules (differentially verified against
  `short-alpha-admission`).
- **`attribution`** -- Brinson and factor-return attribution (Tier 1,
  independently verified against `analysis_v2`).

**Stability note**: `signals`, `accounting`, `market_rules`, and `backtest`
were admitted as an explicit, documented exception to the project's usual
two-real-consumer bar (see [docs/roadmap.md](docs/roadmap.md)); their
tie-break/NaN/conflict conventions are recorded and anchored but not yet
cross-checked against a second independent real consumer. `investment-platform`
and `factor-portfolio-engine` are registered real consumers for parts of the
API (`docs/migration/catalog.yaml`, verified in CI rather than merely
claimed).

### Fixed

- **pandas floor corrected from `>=2.1` to `>=2.2,<3`.** `2.1` was never
  actually a working floor: `backtest.vectorized.rebalance_backtest`'s
  documented `"ME"`/`"YE"` frequency aliases (chosen over the deprecated
  `"M"`/`"A"` spelling) do not exist before pandas 2.2 and raise
  `ValueError` outright. Caught by adding a real "install the declared
  floor and run the suite" CI job (`constraints/minimum-deps.txt`) instead
  of only ever testing whatever pip resolves as latest. The new `<3` upper
  bound is deliberate too -- see the resolved numerical-semantics note in
  [docs/quality.md](docs/quality.md) about
  `Series.pct_change()`'s implicit `fill_method`.
- Eight boundary-condition bugs across `signals`/`accounting`/`timeseries`/
  `portfolio`/`backtest` found while adding an end-to-end pipeline test (full
  list in [docs/development-log.md](docs/development-log.md), Batch 20).
- Internal `.fillna(False).astype(bool)` calls in
  `indicators.ts_ops.bars_since`/`bars_since_count` and
  `signals.holding.hold_signal` rewritten as
  `.where(condition.notna(), False)` -- byte-identical output (verified
  against unchanged golden anchors), but the old form triggers a pandas
  `FutureWarning` about an implicit object-dtype downcast that is slated
  for removal. Implementation change (patch-level), not a numerical-
  semantics change.
- `risk.covariance`'s internal `.values` accesses changed to `.to_numpy()`
  (identical output; `.values` is pandas' discouraged spelling).
- `portfolio.hrp`'s internal dict-comprehension-over-`None` changed to
  `dict.fromkeys(...)` (identical output).
- Three internal `zip()` calls (`_validate.require_aligned`,
  `factors.combine.combine_factors`, plus two test helpers) now pass
  `strict=True`. In every case the paired sequences are already guaranteed
  equal-length by construction, so this changes no observed output for any
  currently-valid call; it turns a future length-mismatch bug into an
  immediate `ValueError` instead of a silent truncation.
- The remaining Batch 23 semantic gaps are now explicit: settlement queries
  at the known-calendar tail return `None`; dividends support optional
  withholding and are booked as non-trading cash adjustments with zero
  `realized_pnl`; `apply_cash_adjustment` covers other external cash flows;
  tradability APIs use `price` and canonical `buy`/`sell` side names while
  retaining `long`/`short` aliases.

### Resolved numerical-semantics questions

The following questions were raised during the dependency/semantic audit and
are now explicitly decided and covered by regression tests:

- The previously open `pct_change(fill_method=None)` and split-bootstrap
  probability questions are now resolved in the current working tree; see
  the corresponding entries under **Fixed** and
  [docs/quality.md](docs/quality.md).

### Batch 30 — release-blocking correctness and input-validation fixes (P0)

A dozen release-blocking defects, found by direct reproduction against
this repo's actual behavior (not assumed from a defect list) and each
confirmed with a failing-then-passing test:

1. **`rebalance_backtest`'s NAV base silently excluded cash and broke
   market-neutral books.** The "held with drift" mechanism computed
   ``portfolio_value_prev``/``segment_end_value`` as the invested legs'
   own dollar value (``sum(target_weight * cum_growth)``) and used that
   as the weight-normalization denominator. For a fully-invested
   long-only target (weights sum to 1) this is harmless, but for a
   partially-invested or dollar-neutral long/short target (e.g. 50% long
   / -50% short, net exposure ~0) that denominator passes through zero,
   and the existing ``.replace(0.0, np.nan).fillna(0.0)`` guard silently
   collapsed every subsequent drifted weight -- and every realized
   return -- to 0, for the rest of the segment. A daily-rebalanced 50/-50
   book reproduced this as a flat 0.0 return and NAV=1.0 every single
   day, when the correct answer tracks ``0.5*rA - 0.5*rB``. Fixed by
   including the uninvested/borrowed remainder (``1 - sum(target
   weights)``, assumed to earn a flat 0% as cash) in the value base, and
   by raising instead of silently zeroing if that total value base still
   drops to zero or below (a genuine wipeout, not a normal construction).
2. `backtest_weights`: NaN in `weights` is now rejected (previously
   `.fillna(0.0)` silently reinterpreted a bad/missing signal as "no
   position"); NaN in `returns` is now rejected *only* when the
   corresponding shifted weight is nonzero (a held position with an
   unknown return was previously summed via pandas' `skipna` default as
   if it were a real zero return; an unheld asset's NaN return is
   harmless and still doesn't raise). `lag` must now be non-negative
   (`lag=-1` previously applied a future weight to today's return with
   no validation at all).
3. `rebalance_backtest`: a `target_weights` column absent from `prices`
   (a typo, delisting, or missing price feed) is now a `ValueError`
   instead of being silently dropped via `.reindex(columns=prices
   .columns)`, which understated the intended exposure without any
   signal that it had happened.
4. Both backtest functions now reject empty `weights`/`returns`/`prices`/
   `target_weights` with a clear `ValueError` instead of an incidental
   `TypeError`/`IndexError` from whatever pandas operation happened to
   run into the empty frame first.
5. `cost_model` output (a caller-supplied callable) is now validated in
   both functions: must be a `pd.Series` sharing the turnover series's
   index, with finite, non-negative values. Previously an unvalidated
   negative "cost" silently inflated returns, a NaN cost NaN'd every
   downstream NAV point, and a mismatched index silently misaligned.
6. **Accounting ledger now rejects non-finite values everywhere they can
   enter**: `Fill.price`/`quantity`, `apply_fill`'s `fee`,
   `Dividend.amount_per_share`, `Split.ratio`, and `Position`/
   `AccountState`'s own fields all reject NaN/inf at construction, rather
   than one bad event silently turning cash and every position into NaN.
7. `execution.fills.fill_at_price`/`participation_fill` reject NaN/inf
   `quantity`/`price`/`available_quantity`/`bar_volume` -- previously a
   NaN `available_quantity` (or price) passed the existing `< 0`/`<= 0`
   guards (a NaN comparison is always `False`) and, combined with
   Python's `min()` keeping its first argument on a NaN comparison,
   produced a fill result no caller would expect (e.g. reporting "fully
   filled" for a NaN available quantity).
8. `market_rules.settlement.settlement_date` rejects a negative
   `settlement_days` (previously silently walked *backward* from the
   trade date -- settling before the trade happened).
9. `execution.sizing` (`target_quantities`, `round_lots`,
   `filter_minimum_notional`) and `market_rules.sizing.meets_minimum` now
   reject NaN/inf in `equity`/`weights`/`lot_sizes`/`trades`/`prices` and
   a negative `minimum`/`minimum_value`, instead of quietly propagating
   NaN through to a share-quantity result.
10. `portfolio.scaling.volatility_target_weights` and every
    `portfolio.optimization` solver entry point now reject a non-finite
    `covariance`/`expected_returns`/`budgets`/`benchmark_weights` via a
    shared `covariance` check, instead of handing an optimizer a matrix
    with a NaN entry.
11. **Positive-integer contracts are now enforced at two public
    boundaries** that previously only had a type *hint*, not a runtime
    check: `AlphaOutput.horizon` (a fractional or NaN horizon is
    rejected; `0` remains valid) and `signals.holding.hold_signal`'s
    `periods` (must be a positive integer when given -- `0`, a negative
    count, and a fractional bar count are all rejected).

New shared validators (`require_finite`, `require_positive`,
`require_non_negative`, `require_positive_integer`, `require_non_empty`)
added to the internal `quant_core._validate` module so future callers
don't hand-roll their own NaN/inf/shape checks.

### Batch 31 — public oracle coverage for 84 of the 97 `oracle: none` functions

`docs/migration/catalog.yaml` recorded 97 public functions with no coded
oracle at all. This batch installed TA-Lib, empyrical-reloaded, and
statsmodels as real (not merely declared) oracles, added a `manual` oracle
label for functions no third-party library computes under any name
(checked instead against an independently hand-derived reference,
computed via a mechanically different code path), and wrote a coded
differential test for every function where an independent expected result
exists per [ADR-0006](docs/decisions/0006-admission-tiers.md)'s
deterministic-Tier-1 bar:

- **`indicators`** (22/22): TA-Lib for 14 (`true_range`, `atr_norm`, `sma`,
  `hhv`, `llv`, `boll_width`, `dmi`, plus a second public confirmation of
  the already-oracled `atr`); the published Parkinson/Garman-Klass/
  Rogers-Satchell formulas for the 3 volatility estimators; independent
  hand-derived formulas for the remaining 5.
- **`evaluation`** (12/12): empyrical for 7 (`simple_returns`,
  `cumulative_nav`, `drawdown_series`, `log_returns`, `capture_ratios`,
  `treynor_ratio`, `max_consecutive_losses`); hand-derived/invariant checks
  for 5 (`ic_positive_ratio`, `ic_summary`, `block_bootstrap_mean`, and the
  two PBO-family functions -- see the findings below).
- **`factors`** (7/7): statsmodels OLS for `neutralize` (closing a
  previously-unverified claim from Batch 15); hand-derived formulas for
  the other 6.
- **`risk`** (4/4), **`timeseries`** (5/5), **`accounting`** (7/7): all
  hand-derived (linear algebra, calendar/split/dividend arithmetic,
  bookkeeping identities given the module's fixed average-cost
  convention).
- **`portfolio`** (14/14): closed-form KKT/tangency-portfolio solutions
  (independently derived via `np.linalg.inv`/`solve`, wide bounds so the
  QP/SOCP box constraint doesn't bind) for the 5 cvxpy-based optimizers;
  `risk_budget_weights` checked against its own first-order condition
  (fractional risk contribution equals target budget) rather than
  re-running its coordinate descent; hand-derived formulas for the
  remaining 8, including the Black-Litterman posterior.
- **`execution`** (5/7), **`market_rules`** (4/6), **`backtest`** (3/5),
  **`signals`** (2/9): the genuinely Tier-1 mechanical algorithms within
  these otherwise Tier-2 modules (sizing/lot-rounding arithmetic,
  calendar/interval lookups, the deterministic half of `backtest`,
  `cross_above`/`cross_below`), each hand-derived.

**13 entries stay `oracle: none` deliberately** -- genuine Tier-2 semantic
conventions (tie-breaks, entry/exit priority, NaN policy) where ADR-0006's
bar is two real consumers, not a formula; see
[docs/numerical-comparison.md](docs/numerical-comparison.md) for the full
list and reasoning.

**Real divergences found and documented, not silently fixed**: `true_range`/
`atr` disagree with TA-Lib at bar 0 by a boundary convention, which then
decays geometrically through `atr`'s warm-up (fully explained, not just
observed); `boll_width` differs from TA-Lib's `BBANDS` by a constant
population-vs-sample-stddev factor; `dmi` differs from TA-Lib during
warm-up because of a different Wilder-smoothing seed; `capture_ratios`
uses a genuinely different aggregation method than empyrical's
`up_capture`/`down_capture`, not a mere convention tweak; `simple_returns`
matches empyrical's values but not its shape; `close_location_value` is
not the textbook Chaikin CLV formula (an exact affine reparameterization
of it, not a different quantity); and
`split_bootstrap_overfit_probability` now uses the paired IS-vs-OOS definition
documented above. Full detail, measured magnitudes, and reproduction instructions in
[docs/numerical-comparison.md](docs/numerical-comparison.md).

## Governance and infrastructure (this round, no numerical-semantics impact)

Not a version-relevant change in the sense above -- recorded because it
changes how the project can be used and contributed to, not what any
function returns:

- `LICENSE` (MIT) and complete PyPI-facing `pyproject.toml` metadata
  (classifiers, keywords, project URLs, `authors`).
- English `README.md` as the primary entry point, `README.zh-CN.md`
  preserved and cross-linked; every other prose doc remains Chinese for now
  (noted explicitly in the README rather than left implicit).
- CI: a real Python x numpy/pandas version matrix (`test` job) including an
  explicit "install the declared floor and run everything" check, a `mypy`
  gate, an expanded `ruff` lint rule set (import sorting, pyupgrade,
  bugbear, numpy- and pandas-specific rules) plus `ruff format --check`,
  and workflow-level `permissions: contents: read` / `concurrency`
  cancellation. Turning on `ruff format --check` required actually running
  `ruff format` across the tree first -- most of this change's line count
  is that mechanical reformatting (line-wrapped call arguments, quote
  normalization; verified whitespace-only by re-running the full test
  suite, `mypy`, and the API/catalog snapshots after formatting, all
  unchanged), not new logic. The handful of accompanying real one-line
  fixes (two `== False` comparisons, `zip(..., strict=True)`, `.values` ->
  `.to_numpy()`, a dict comprehension, one intentional `noqa`) are listed
  under "Fixed" above.
- `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, issue/PR templates,
  and a `.pre-commit-config.yaml` mirroring CI's fast checks.
- This file split from a single 2000+ line batch log into this user-facing
  summary plus [docs/development-log.md](docs/development-log.md).
- `mkdocs`/`mkdocstrings` API-reference site scaffold: `mkdocs.yml` at the
  repo root reuses the existing `docs/` tree as-is and adds
  `docs/reference/*.md` (one page per domain module, auto-generated from
  docstrings). Build locally with `pip install -e ".[docs]"` then
  `mkdocs serve`; CI's `docs-build` job smoke-checks that it builds. Not
  yet deployed anywhere (no GitHub Pages target configured).
- `tests/benchmark/`: `pytest-benchmark` baselines for the rolling
  `.apply(..., raw=True)` call sites already flagged as a performance
  candidate, informational only (not a CI gate).

---

Full batch-by-batch history (B0 through B30, one section per development
batch with the reasoning behind each decision) is preserved in
[docs/development-log.md](docs/development-log.md).
