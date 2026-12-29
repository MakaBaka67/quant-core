# 3.0 接口约定与验收样例

[返回设计总览](design.md) · [实施与发布](delivery.md)

下列签名为**接口草案**。名称用来定位计算职责，尚未注册进公共目录。先用最小实现和独立样本验证，再冻结名称、返回类型和异常。文中示例是期望值，可直接转成测试。

## 共用输入和输出约定

| 对象 | 要求 |
|---|---|
| 面板 | `T × N` 表示交易时点 × 资产。时间严格递增，两个轴的标签都唯一且非空。多面板必须完全对齐，错位抛 `AlignmentError`。数组接口由调用方保证行列身份。事件表例外，允许乱序，结果保持查询顺序 |
| 时间 | 分开报告期、已知时间、决策、成交和标签结束。每条流使用一致的时区和精度，交易日由调用方提供。天数与交易日数量分别命名，不猜测缺失的盘中时间 |
| 单位 | 收益、权重、费率采用小数。函数名或参数标出基点、金额、数量和期数。跨币种先统一计价。年化必须提供 `periods_per_year` 和相应的复利约定 |
| 可用性 | 区分当期可入选、可买、可卖、收益已知和数据缺失。结构错误、无穷大与非法权重直接报错。批量结果中无观测的点保留 NaN 与原因，不能默认为零 |
| 数值 | 默认参考实现用 float64。标量样本不足时按约定抛 `InsufficientData` 或给出显式未定义状态。不可行用 `InfeasibleError`，数值求解失败用 `NumericalError`。不得静默放宽约束 |
| 可复算 | 显式传入随机生成器或预先生成的抽样下标。结果不与可写输入共享存储。结构化结果用冻结 dataclass；对数组单独测试无别名，冻结外壳并不能冻结数组内容 |

这些约定针对新接口。旧接口原有 NaN、默认值、异常和年化行为按原快照测试，变化必须单列。

## B1. 按报告期还原当时可见的版本

```text
timeseries.revision_indexer(
    events, queries, *, keys, period, known_at, as_of,
    priority, allow_exact_matches, max_age
) -> RevisionSelection(position, selected_time, age, reason)
```

查询表每行明确指定实体键、字段、报告期和截止时刻。事件表提供相同业务键、报告期、可用时间，以及可选的修订优先级列。一个查询只返回对应期的一条位置，`position` 为可空整数。保留原索引用于审计，不用 -1 代表缺失。只要求最近一次可见事件时直接使用开发分支的 `pit_asof_indexer`。

1. 先在同一实体、字段和报告期内过滤可见时间。等时由 `allow_exact_matches` 明确指定。`max_age` 是含端点的实际时长上限，先过滤再排序。
2. `priority` 是显式有序列及升降序，例为先按修订标志降序，再按可见时间降序。无业务优先级时按可见时间降序。并列首位若无唯一键则报错，禁止使用文件顺序决定结果。
3. 无匹配时统一标记“无可见记录”。已知记录超期可标记“已过期”。不区分“从未存在”和“未来才有”，防止原因码泄漏未来。批量查询不得构建事件数乘查询数的笛卡尔积。第一版为按键分组的朴素扫描参考，优化版按可见时间顺序处理，二者差分。
4. 应用构造完整财季网格，调用既有 `cumulative_to_quarterly`、`trailing_twelve_months` 和 `year_over_year`。缺季要保留空位。累计量可差分，时点存量不得误做季度差分。派生值记录用到的原始行及其最大可见时间。

**手算。** 某公司 Q1 累计利润为 10，4 月 30 日可用。半年累计 26，8 月 31 日可用。9 月 15 日 10 点 Q1 更正为 12。假设半年累计仍为 26。

| 截止时点 | 同时刻可见 | Q1 | Q2 单季 | 最新已披露报告期 |
|---|---|---:|---:|---|
| 8 月 1 日 | 是 | 10 | 缺失 | Q1 |
| 9 月 1 日 | 是 | 10 | 16 | Q2 |
| 9 月 15 日 10 点 | 否 | 10 | 16 | Q2 |
| 9 月 15 日 10 点 | 是 | 12 | 14 | Q2 |

更正 Q1 不会把最新报告期退回 Q1。对每个截止时刻，用截断后的事件表重新计算，与全量表按截止时刻筛选的**可用值及来源事件标识**相同。旧结果保持不变。输入行重排后比较稳定事件标识，位置编号可变。不可见未来记录存在与否不应作为特征使用。

## B2. 滚动计算与资源限制

内部先做 `_rolling_pairwise(x, y, *, window, min_periods, ddof, operation, max_work_bytes)`，通过现有 `ts_corr`、`ts_cov` 的兼容测试后再决定是否需要公开数组入口。先做均值、方差、协方差、相关；分位数和高阶矩单独验收。

- 固定后向窗口包含本行。相关和协方差只使用同一位置均有效的样本。有效数小于 `min_periods` 或不大于 `ddof` 时返回 NaN；相关系数任一边零方差也返回 NaN。
- 每列独立。按行分块时带入前 `window−1` 行，输出只写本块。递推型指标必须传入精确前态，不能用有限历史近似。截面排名需保留同一日期所有股票或做全局合并。
- `max_work_bytes` 只控制算法自有临时缓冲区，输入输出和进程峰值另报。连最小块都无法容纳时明确报错。使用大偏置小方差、非连续数组和块边界空洞测试数值稳定性。

**手算。** x 为 [1, 2, 缺失, 4]，y 为 [2, 缺失, 6, 8]，窗口为 4，最少两对，ddof 为 1。最后一行仅有 (1,2)、(4,8) 两对，协方差为 9，相关为 1。窗口改成 3 时仅剩一对，输出缺失。

## B3. 标签与分组收益

```text
evaluation.label_intervals(decision_at, entry_at, exit_at, *, label_known_at)
    -> LabelIntervals(start, end, available, valid)
evaluation.weighted_group_returns(groups, returns, formation_weights, *,
    n_groups, missing, min_observations, min_weight_coverage)
    -> GroupReturns(value, n_formed, n_observed, observed_weight_fraction)
```

固定期限价格收益复用 `forward_returns`。决策时点 t、入场延后 1 期、持有 1 期时，标签是 `P[t+2]/P[t+1]−1`。若价格 100、110、121，结果为 10%。若把首日改为 50，结果仍是 10%。入场与退出落在哪个可交易时点由调用方给定。要求决策不晚于入场，入场早于退出，标签可用时间不早于退出。若允许同一时间戳决策并成交，应用应显式给出先后证据。

分组固定于形成日，0 表示未入选。权重有限、非负，每组独立归一。`n_formed` 统计组内正权重资产，`n_observed` 统计其中有收益的资产。覆盖率为已观测权重除以形成权重。空组与零分母给出缺失。`propagate` 遇正权重缺失整组无效，`omit` 在覆盖率和样本数都达标后才重新归一。不得根据未来是否退市或停牌重新选组。

**手算。** 组内权重 [0.6, 0.3, 0.1]，收益 [10%, 缺失, −20%]。形成 3 只、观测 2 只、覆盖 70%。剔除且覆盖门槛 70% 时收益为 (0.06−0.02)/0.7，约 5.714286%。门槛 80% 或严格传播缺失时为 NaN。资产顺序改变不影响结果。

## C1. 延迟 IC 与时间切分

```text
evaluation.ic_half_life(ic_by_lag, *, direction, start, interpolate)
    -> DecayResult(origin_lag, crossing_lag, elapsed, status)
evaluation.annualized_ic_ir(ic, *, periods_per_year, ddof, min_observations,
    zero_tolerance) -> float
evaluation.purge_overlapping_labels(train_idx, test_idx, intervals, *,
    sessions, embargo_sessions, fit_as_of) -> PurgedIndices(kept, excluded, reason)
```

- 半衰期输入为按延迟期排列的单期 IC，区别于 `ic_decay` 对 IC 序列做自相关。方向乘以 +1 或 −1，起点由调用方指定为首期或最早正峰值。自起点后首次触及或跌破基准一半为穿越。离散与线性插值分开。无正起点、间断、未到达分别返回不同状态。峰值起点的选择使用整条曲线，只适合事后诊断。
- 延迟 1、2、3、4 期的 IC 为 0.08、0.06、0.03、0.02。离散穿越期 3，距起点 2 期；插值穿越期 2⅔，距起点 1⅔ 期。迁移旧实现时还要区分“仅缺档时插值”和“跨过阈值即插值”。首版只对连续有效滞后期做插值，前者继续走旧适配器。
- 年化 ICIR 定义为均值除以指定自由度标准差再乘年化频数平方根。无穷值报错，NaN 忽略，不足样本或低于等于零方差容差返回 NaN。将 NaN 映射为零由应用决定。重叠标签的推断另用 HAC，不能把简单年化当作显著性。
- 切分先由现有 `walk_forward_split` 或 `purged_kfold_split` 产生候选。新函数处理不等期持有，按闭区间 [入场, 退出] 排除与任意测试区间共享价格端点的训练记录；合并相交区间，不把两段之间的空档一并删掉。每个合并区间末尾后再隔离指定数量的交易日。若指定训练截止时点，另排除当时标签尚不可得的记录。训练与测试索引不得相交。
- 测试区间 [4,6] 和 [10,11]，隔离 1 个交易日，训练候选 [2,4]、[7,8]、[8,9]、[11,13]，交易日用整数表示。仅 [8,9] 可保留，前提是其标签已知。训练记录彼此允许重叠。单独测试零隔离与非交易日。

## C2. 可解释的截面回归

```text
attribution.constrained_factor_returns(y, X, weights, *,
    equality_matrix, equality_target, ridge, penalty_mask)
    -> FactorFit(coefficients, fitted, residuals, rank, constraint_error)
```

一行一个资产，列为暴露，标签严格一致。目标为 `Σ wᵢ(yᵢ−Xᵢβ)² + ridge × Σ maskⱼ βⱼ²`，约束为 `Cβ=d`。权重为正，ridge 非负，惩罚掩码以 0 或 1 指定每列是否参与，含常数项。暴露标准化、行业哑变量和样本筛选在外部完成。权重整体缩放时须同步缩放 ridge 才能保持相同目标。优先用零空间分解和最小二乘，避免直接求逆。

零惩罚且无约束时与 `cross_sectional_wls` 一致。给定截距和二元行业列，三只资产的行业为 A、A、B，收益 1%、3%、6%，等权，行业系数之和为零。期望截距 4%，行业 A 为 −2%、B 为 +2%，残差 −1%、+1%、0。矛盾等式与剩余秩不足分别报告，不静默加惩罚。

## D1. 穿透、净额与约束

```text
portfolio.lookthrough_weights(budgets, constituents, *, missing)
    -> Lookthrough(exposure, contributions, unallocated)
execution.net_trade_quantities(deltas, *, asset_keys)
    -> NetTrades(net, gross, internally_matched)
portfolio.constraint_residuals(weights, *, budget, lower, upper,
    exposure_matrix, exposure_bounds, previous_weights, turnover_limit,
    max_abs_weights, frozen_weights) -> ConstraintReport
```

- 穿透先做一层预算向量与成分矩阵的乘积，返回每个来源的贡献。上层可以逐层调用，需自行保证层级、日期和映射有效。首版限非负、总和不超过 1 的预算与各行权重。缺失成分显式报错或计入未分配，禁止静默归一。现金作为独立列，未分配不等于现金。
- 预算 60% 与 40%，两组各持 (A 50%, B 50%) 和 (B 75%, 现金 25%)。穿透后 A 30%、B 60%、现金 10%。溢价限制、替代证券和审批都不进入函数。
- 净额按可互抵的资产键求和，输入是有符号数量。上层先按账户、币种、交割和可抵消范围划分。总请求为绝对值之和，内部抵消的单边量为 `(gross−abs(net))/2`。同资产 +100、−60 给出净买 40、总请求 160、内抵 60。净额化、手数处理、费用顺序显式记录。
- 复用 `validate_weights` 的预算、界限和换手计算。增加逐行暴露约束、绝对上限、冻结仓位与最大违约位置。任意多组可用“资产 × 约束列”的 0/1 矩阵表达重叠归属。冻结约束是等式；不能为了满足预算自动减持冻结资产。报告预算绝对偏差、每个不等式的正违约量和等式绝对偏差，调用方按单位给容差。

## D2. 一期成交后对账

```text
backtest.reconcile_period(open_qty, open_cash, open_marks, filled_qty,
    fill_prices, close_qty, close_cash, close_marks, *, fees, external_cash,
    distribution_cash) -> PeriodReconciliation
```

首版只覆盖同币种、无杠杆、期内无拆并股的现货样例。输入实际成交，买入数量为正、卖出为负。每笔有符号成交金额等于数量乘成交价，同资产多笔先按金额与数量分别聚合。双向成交不能用净数量乘平均价替代。输入成交表允许资产重复，按资产求和。费用为非负金额。外部资金流与分红现金分列。

```text
数量残差 = 期末数量 − 期初数量 − Σ实际成交数量
现金残差 = 期末现金 − (期初现金 − Σ成交金额 − 费用 + 外部资金流 + 分红)
持仓损益 = Σ期初数量 × (期末标价 − 期初标价)
交易损益 = Σ每笔成交数量 × (对应期末标价 − 成交价)
权益残差 = 期末权益 − 期初权益 − 外部资金流
           − (持仓损益 + 交易损益 + 分红 − 费用)
```

期初持 10 股，标价 100，现金 500。计划买 4 股，只成交 2 股，成交价 102，费用 1，收盘价 105。期末数量为 12，现金为 295，权益 1,555。持仓损益 50、交易损益 6、费用 1，净增 55。未成交 2 股不产生持仓。若期末现金写成 296，现金和权益残差均为 +1。即使总权益恰好一致，也要分别报告数量与现金残差。

本函数只核对外部给出的两个截面和实际成交。保留原 `BacktestResult`、`ReconciliationResult`，新增独立诊断类型。公司行动、申赎时点的收益率选择、撮合和账本更新留给调用方。
