# quant-core 3.0.0a1 实现与验证

**3.x 主线已冻结 3.0.0a1 的 300 个公开数值函数，尚未发版。** 本轮以 `b16ccd0` 的设计为起点，未发布正式版、替换下游版本或删除旧实现。生产使用方继续固定原版本，后续仅处理缺陷、数值稳定性、内存和兼容性问题。下面的计数与 [API 快照](../api-snapshot.txt)、[逐函数目录](../migration/catalog.yaml) 一致。

## 1. 哪些可以试用

2.0 正式版的 278 个函数全部保留。开发分支已实现的 15 个函数和本轮新增的 7 个数值函数进入 alpha，合计 300 个。以下为预发布选择，稳定版须按[验收计划](delivery.md)重新决定。不把 300 当作真实采用数量。

| 领域 | 可在 alpha 导入的增量 | 数值检查、边界与采用条件 |
|---|---|---|
| 时间序列 | `pit_asof_indexer` | 与逐事件扫描比较。只做单键向后匹配。调用方决定实际可用时刻并消解同键同时刻冲突 |
| 因子评价 | `group_forward_returns`、`quantile_turnover`、`factor_rank_autocorrelation` | 固定形成日成员，直接逐行核对均值、集合差、各日独立排名。缺失策略、预热和空组须经消费者确认 |
| 统计与宽度 | `familywise_adjust`、`market_breadth` | Holm 与 Bonferroni 对照 statsmodels。涨跌比例与直接计数核对。平盘和分母的应用约定须单列 |
| 截面回归 | `cross_sectional_wls` | 与 statsmodels 核对，要求同样本满列秩，截距显式传入 |
| 持仓 | `weight_hhi`、`effective_holdings`、`active_share`、`weight_overlap`、`drift_weights` | 手算、资产重排和单位组合恒等式。现金要入轴，不能用于未分配资金未说明的组合 |
| 风险 | `leading_eigenvalue_share`、`scenario_expected_shortfall` | 谱分解与有限情景断点枚举。等概率尾部按质量截取，并列边界与历史 CVaR 分开 |
| 组合 | `minimum_cvar_weights` | 需要可选求解器。双资产枚举最优值，50 与 500 资产复算目标及暴露、换手、预算。多解比较可行性与目标 |
| 评价新增 | `weighted_group_returns`、`ic_half_life`、`annualized_ic_ir` | 逐行枚举、手算穿越、独立样本标准差。掩码、方向、起点、插值、年度频数、缺失决策均由调用方给定 |
| 归因新增 | `constrained_factor_returns` | 约束零空间求解与独立 KKT 方程对照。另验重复和矛盾约束、仅靠惩罚识别、设计完全被约束解释。检查 `data_rank`、`solve_rank` 和 `free_dim` |
| 组合新增 | `lookthrough_weights`、`constraint_residuals` | 核对各来源贡献与未分配合计。未指定的限制返回 `None`。仅检查给定点。冻结权重不可用来代替冻结数量 |
| 执行新增 | `net_trade_quantities` | 仅在调用方已划定的同一抵消范围内汇总净量、总量和单边抵消量。按整数最小单位可精确抵消。没有交易执行和费率决策 |

### 暂不导出的部分

- `timeseries._revision.revision_indexer` 对每个业务键和报告期维护可见版本。按已知时间扫描，用调用方指定的优先级选首位，同优先级冲突报错。支持乱序、重复查询、稳定 ID、截止等时和过期。上层须提供一致时区、精度、撤销处理和完整财季网格。缺少两份一致的业务约定，暂不导出。
- `evaluation._intervals.label_intervals` 与 `purge_overlapping_labels` 分别处理标签成熟和交叠。前向训练只看截止时已知的信息，离线分析按闭区间审计并支持交易日隔离。原行号切分保持原义。两种使用场景尚未完成独立消费者验收。
- `indicators._paired.paired_moments` 是带内存预算的两遍参考计算。跨块携带窗口历史，验证成对有效数和高偏置小方差。公开 `ts_corr`、`ts_cov` 仍走已验证的 pandas 路径。新算法逐窗重算，未作为加速实现启用。
- 账户账本与交易政策留在应用。D2 放入集成测试与离线核验脚本。3.x 多期交易、估值、概率预测和原生后端继续按[研究条件](delivery.md)评估。

## 2. 影响历史序列的两项修复

1. 负侧 `t_cdf` 沿用 `637ac3f` 对称性修复。自由度 120、t 为 −10 时原值可能为零，新值约 8.57×10⁻¹⁸。使用尾部判断的应用检查首次受影响的检验。
2. 本次修复完全相同的截面在不同内存布局下可能被识别为非常量的问题。对有效成员额外检查精确相等。真实面板 2021-01-04 的 467 个相等值原先可能全被分入第 3 组。修复后组号为 0，掩码 IC 缺失。下游旧 Pearson 结果约 1.29×10⁻¹⁶。需重算该日起依赖分组、有效样本和 IC 的结果。

黄金样例 `timeseries.pit_asof_indexer` 统一用整数纳秒描述输入，解决 pandas 2.2 与 2.3 字典序列化差异。冻结输出未改变。旧发布目录、主版本函数默认值与下游锁文件均未重写。

## 3. 调用示例

```python
import pandas as pd
from quant_core.evaluation import weighted_group_returns
from quant_core.portfolio import lookthrough_weights, constraint_residuals
from quant_core.execution import net_trade_quantities

groups = pd.DataFrame([[1, 1, 1, 2]])
returns = pd.DataFrame([[0.10, None, -0.20, 0.01]])
weights = pd.DataFrame([[0.6, 0.3, 0.1, 1.0]])
summary = weighted_group_returns(
    groups, returns, weights, n_groups=2, missing="omit",
    min_observations=2, min_weight_coverage=0.70,
)
assert abs(summary.value.loc[0, 1] - 0.04 / 0.7) < 1e-12
assert summary.reason.loc[0, 2] == "insufficient"

holdings = pd.DataFrame([[0.5, 0.5, 0], [0, 0.75, 0.25]],
                        columns=["A", "B", "cash"])
position = lookthrough_weights(pd.Series([0.6, 0.4]), holdings, missing="raise")
audit = constraint_residuals(position.exposure, budget=1, upper=0.55)
assert abs(audit.upper_violation["B"] - 0.05) < 1e-12
request = net_trade_quantities([100, -60], asset_keys=["A", "A"])
assert request.net["A"] == 40
```

## 4. 本轮证据

开发环境为 macOS arm64、Python 3.12.12、NumPy 2.4.6、pandas 2.3.3、CVXPY 1.9.2。测试包括 `tests/{unit,property,differential,golden}/test_v3.py` 与 `tests/integration/test_v3_paths.py`。正式标签的 278 条函数签名、12 个领域导出列表以子集方式检查。另对当前 300 个函数逐个核对黄金覆盖。

| 项目快照 | 每轮选定用例 | 对照范围 |
|---|---:|---|
| factor-compute · 5a587ca | 23 | 预热、窗口与财报时间精度 |
| factor-evaluation · 630243f | 16 | 统计推断与历史回归 |
| factor-portfolio-engine · c4eb94b | 30 | 市场指标、执行与端到端用例 |
| etf-strategy-admission · 17c3c12 | 18 | 独立应用成交与记账基线。该项目本身未声明 Core 依赖 |
| short-alpha-admission · 6753e5b 和 f75762c | 每份 39 | 两份快照分开运行。账户约束、记账、重叠与时点。只算一个消费者 |

在隔离进程中分别载入 `6dbe3f6`、候选 wheel、`6dbe3f6`。每轮上述选定用例共 165 次。仅覆盖所选路径与版本切换，未替生产应用重装依赖、执行真实订单或更改锁文件。

离线回放对照 29 家公司 758 条财报记录、66 个历史截止点。另 1 家同日同报告期有相互冲突的值，已检验会拒绝歧义输入。因无可信排序，未为它推断优先级。股票面板 650,687 条记录、1,322 日、497 列，核对了分组、Pearson IC、等权退化、滚动协方差与相关、历史 CVaR。输入收益按百分数换成小数。财报与股票面板是独立检查，不能据此证明某个实盘模型的完整历史训练无泄漏。

ETF 历史行情使用 61 个交易日，以前收盘价计量调仓前持仓，固定交替目标，模拟 60 次调仓、120 笔成交。按带符号的逐笔股数、实际模拟价格和费用核对各期现金、数量和损益。无独立券商权益或实际收到的成交回报。合成反例另验重复成交、部分成交、净量为零的往返交易、现金与股数相互抵消以及外部流入。

## 5. 复核方式

在隔离环境中安装源码及测试依赖。外部对照须提供相应本地仓库。目录检查中的消费者扫描仅证明导入位置。

```sh
git show v2.0.0:docs/api-snapshot.txt > /tmp/quant-core-v2-api.txt
python scripts/check_api_snapshot.py --baseline /tmp/quant-core-v2-api.txt
python -m pytest -q --benchmark-disable
QUANT_CORE_GOLDEN_COVERAGE=/tmp/quant-core-golden.json python -m pytest -q tests/golden
python scripts/check_catalog.py --golden-manifest /tmp/quant-core-golden.json --require golden
python scripts/benchmark_v3.py pit
python scripts/benchmark_v3.py small
python scripts/benchmark_v3.py large
```

在仅安装候选 wheel 的独立环境，另将上述前四个项目对应的 `src` 和配套依赖加入导入路径。运行 `python scripts/replay_v3.py DATA_DIR ETF_BUNDLE`。输入需包含本地财报、历史面板及 ETF 行情主表，脚本打印摘要和数据指纹，不写入任何应用状态。

## 6. 首轮验证记录（`d63746b`）

| 检查 | 本机记录 |
|---|---|
| 完整环境 | 源码与安装包各通过 2,622 项测试。另执行 252 项黄金测试，300 个目录条目的实际覆盖与声明一致。没有把 252 再加到总数中 |
| 最低依赖 | Python 3.12、NumPy 1.26.4、pandas 2.2.0。源码与 wheel 各通过 1,902 项基础测试，未装 CVXPY，15 项求解器相关检查跳过。完整环境已覆盖 |
| 兼容与质量 | 原有 13 个结果类字段及类型标注保持一致。签名、来源与消费者目录、Ruff、mypy、严格文档构建均通过。macOS 之外的平台与其余 Python 版本待 CI 复核 |
| 历史版本 | 12,000 个事件，固定种子，逐个核对预期，预热后测量 10 次。10 万与 100 万查询中位数约 0.172 秒和 1.364 秒，P95 约 0.204 秒和 1.555 秒。百万查询进程峰值约 417 MiB |
| 面板基准 | 对照 2.0.0。252×1,000 测 30 次，2,500×5,000 测 10 次。缺失率 0%、10%、50%，分组、秩 IC、20 和 252 期滚动相关。候选大面板进程峰值约 491 MiB。按行块计算截面，按列块计算滚动，两版本使用相同分块 |
| 复测 | 首轮先测候选再测基线，24 组有 8 组超过 1.10 倍，最慢约 1.274 倍，包括两个版本源码一致的滚动相关。其后隔离两个解释器，同机相邻交替先后次序。复测全部小面板及两种有缺失的大面板，共 20 组覆盖全部超限项，中位耗时比值 0.964 至 1.027。大面板零缺失只采用首轮数据。保留两轮记录，受机器负载影响，不据此宣称普遍加速 |

## 7. 主线合入前复核

本轮以 `637ac3f` 为主线基准，保留 2.0 的 278 个函数签名及 12 份领域导出列表。CI 从 v2.0.0 标签读取基准，另用当前快照检查 300 个公开函数及领域导出。主线推送仅运行检查。发版、文档部署和应用升级分别进行。

新增 45 个回归用例，覆盖极端尺度、常量截面、微小离散度、约束归因、时间跨度、缺失键、大整数资产标识、持仓约束和净额精度。截面 IC 按双方共有的完整标识匹配，拒绝重复或缺失的轴标签。掩码接口的常量阈值须有限且非负。升级方需用相同输入重算受影响的日期，详见变更日志。

| 检查 | 本机结果 |
|---|---|
| 全量 | 源码与隔离安装的 wheel 各通过 2,667 项。求解器子集 227 项已含在全量内 |
| 最低依赖 | wheel 通过 1,946 项，未安装 CVXPY 跳过 16 项。完整环境覆盖全部跳过项 |
| 下游与回放 | 第 4 节的六份快照依次载入旧版、候选和旧版，每轮通过 165 项。财报截止点、研究面板、60 次 ETF 模拟调仓和 120 笔模拟成交复核通过 |
| 面板性能 | 沿用第 6 节的两种面板和三种缺失率。两个隔离进程交替测量全部 24 组，候选与基线的中位耗时比在 0.959 至 1.023 之间。覆盖分组、掩码秩 IC 与两个滚动窗口，未用这些数字推断其他入口的性能 |
| 按报告期匹配 | 预热后各复测 5 次。10 万、100 万查询的中位耗时分别约 0.118、1.453 秒，P95 约 0.137、1.563 秒。百万查询进程峰值约 429 MiB |

**当前只适合隔离试用。** 进入正式版前，按每个应用的真实依赖锁和制品复核并演练恢复，要求两份独立实现确认涉及时间、缺失、起点和可抵消范围的共同约定。未确认的业务语义保留在应用或内部模块。正式版还需要目标平台 CI、受控性能复验和实际发布物复核。无独立账单的回放只说明内部守恒。未验证的应用不得直接切换或删除旧路径。
