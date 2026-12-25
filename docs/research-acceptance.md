# OmniFinan 研究流程验收

## 1.0.0

正式版沿用 0.2.0rc2 的计算逻辑与数据接口，版本号直接定为 1.0.0。下文保留候选版的实验和限制。SEC 验收使用公开快照与申报摘录，没有验证在线取数。安装包不含研究缓存、个人配置或历史工作流源码，旧实现可在[仓库归档](../archive/f675ccf/README.md)中查阅。

## 0.2.0rc2

第十二阶段沿用下文的原始样本、时间边界、候选和成本。只读回放，不重新请求 SEC，不使用投资账户。候选包仅在本地验收。

| Agent 任务 | 本轮验收 |
| --- | --- |
| [按日期留出和指定规则](../src/omnifinan/docs/interface-reference.md#a-date-bounded-holdout-and-a-fixed-rule) | 同一个 `walk_forward` 步骤传 `holdout=["2025-01-01", "2026-01-01"]` 和 `path_candidate="composite_score"`，省去原来的 732、250 两个长度。三条规则的 `summary` 与 `trials` 同上轮多候选结果一致，250 个收盘和 747 条目标记录同上轮单候选结果一致。训练冠军仍为动量，留出净收益 +6.00%。指定规则为复合因子，留出净收益 +10.63%。 |
| [三项流动性滞后](../src/omnifinan/docs/interface-reference.md#liquidity-and-crypto) | 仅传 WALCL、WDTGAL、RRPONTSYD 与 SPY。显式传 `lag_weeks` 为 0、1、4，312 个观察日与滞后组合的日期、配对标记和收益与原记录一致。保留 100、98、94 个有效配对。省略参数时保持原同周列。 |
| [外部财务报表](../src/omnifinan/docs/interface-reference.md#external-sec-facts) | 公开说明列出十个必需字段，并给出可运行的合成金额示例。布尔金额、混入非字符串的货币列现在会报错。用原 Apple 响应和 Microsoft 申报摘录重新核对 24 项金额、12 项累计差额、4 组相对收益。未验证在线取数或历史修订完备性。 |

`tasks.validate` 在取数前拒绝混用滚动与留出窗口、无效日期和不存在的路径名称。留出期按本地交易日期左闭右开，两个区块均至少两个收盘。若结束边界的前一天休市，提供其后的交易日以确认覆盖。多候选的逐日结果可能与训练冠军不同，解释前核对 `daily.candidate`、`trials.test_start` 和 `trials.test_end`。

完整环境运行 `python -m pytest tests -q`，490 项通过。使用与上轮相同的 Ruff 配置，活动代码与测试仍有 721 条提示。本轮未关闭任何检查。

## 第十一阶段 · 0.2.0rc1 真实研究验收

通过本地安装的公开接口执行五项研究。先固定对象、区间和比较规则，再取数、回放并独立复算。行情、计划、脚本、报告和校验值保存在仓库外。复算与原分析使用同批输入，能检验计算及时间对齐，无法排除来源错误。以下结果只适用于本轮快照。

### 覆盖与边界

| 研究 | 输入和方法 | 结果及限制 |
| --- | --- | --- |
| 美股同行 | 截至 2024-05-03 20:00 UTC，比较 [Apple](https://www.apple.com/newsroom/pdfs/fy2024-q2/FY24_Q2_Consolidated_Financial_Statements.pdf) 和 [Microsoft](https://www.microsoft.com/en-us/investor/earnings/FY-2024-Q3/press-release-webcast) 三月季。前者用已有 SEC 响应，后者手录五份公开申报。用 `quarterly_flows`、`earnings_trends` 和相对强弱复核。 | 核对 24 项单季金额、12 项累计差额、4 项相对收益。删除截止后 38 条记录，结果不变。Apple 单季净利润多 16.97 亿美元，自由现金流少 2.71 亿。缺少 `SEC_USER_AGENT`，未验收实时 SEC 请求或历史修订完备性。 |
| 板块轮动 | [11 只行业 ETF](https://www.ssga.com/us/en/individual/capabilities/equities/sector-investing/select-sector-etfs) 相对 SPY，另算四组股票的 `sector_breadth` 和合计 `breadth`。以 2025 年四个季末各自回看 20 个交易日。 | 逐列核对 15,728 行。领跑者为 XLE、XLK、XLK、XLF。6 月末 XLF 落后 2.02 个百分点，三只金融样本股全部跑赢。小组不能代表整个板块。`rank_change` 是相邻交易日的变化。 |
| 美国宏观 | 2023 至 2024 年按周三计算 [WALCL](https://fred.stlouisfed.org/series/WALCL) 减 [WDTGAL](https://fred.stlouisfed.org/series/WDTGAL)，除以 1,000 后减 [RRPONTSYD](https://fred.stlouisfed.org/series/RRPONTSYD)。将周变化与同周、下周、第 4 周的 SPY 单周收益配对。 | 回放 FRED 和 Yahoo 快照。核对 312 个候选配对，Pearson 分别为 −0.0003、+0.1815、−0.0017，有效数 100、98、94。下周收益起点早于 [H.4.1 通常发布时间](https://www.federalreserve.gov/releases/h41/)，仅作历史描述。 |
| 加密市场 | [Binance 现货](https://developers.binance.com/en/docs/catalog/core-trading-spot-trading/api/rest-api/market)和[永续](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/market-data)，BTC、ETH 对 USDT。UTC 2026-12-11 09:00 起至 12-25 09:00 前，一小时线，基差及未平仓量回看 72 小时，费率回看 21 期，最长 9 小时。 | 在线九步任务，逐个复核 320 个完整时点。最后共同完整时点为 08:00 UTC，晚 1 毫秒的费率未提前采用。09:00 未平仓量过期。两币过去 24 小时均出现数量下降、名义额上升。 |
| 因子验证 | 同一批 12 只股票，`composite_factor` 与 `walk_forward`。逐项复核滚动和留出期的训练选择、交易目标、成本与净值。 | 30 条候选分段、817 个冠军路径收盘、2,421 条目标记录与独立循环一致。固定规则另验 250 个收盘。留出收益未超过预设基准。 |

### 固定规则的复现和证伪

Yahoo 股息调整日线取 [2022-01-01, 2026-01-01)，24 个标的各 1,003 个交易日。股票分组为 XLK（AAPL、MSFT、NVDA）、XLF（BAC、GS、JPM）、XLY（AMZN、HD、MCD）、XLV（JNJ、LLY、UNH）。ETF 不进入因子池。股票池和分组为事后选样，价格为事后复权。2025 年只在这轮流程中按时间留出，不能视作独立盲测。

1. 固定主规则为 20 日动量与负 20 日波动率的等权截面标准分，减去组内平均分。对照为 20 日动量和 5 日反转。12 只齐全时取前三名等权做多。次日收盘成交，再下一收盘首次计收益。对目标权重变动绝对值之和收取 10 基点，首尾计费。基准为同池每日等权，免成本。
2. 2022 至 2024 年每段训练 126 个收盘、测试 63 个收盘。各段空仓起止，段间不计持有收益。9 段测试共 567 个收盘，余 39 个不足一段。逐段训练冠军合计 +34.89%，跑赢 3 段，分段等权 +73.54%。固定复合规则合计 −3.94%，跑赢 0 段。
3. 单独验证 2025 年。从留出前的 753 个收盘中减去 20 个预热日和 1 个执行间隔，训练 732 个收盘。核对测试首尾为 01-02 和 12-31，共 250 个收盘。固定复合规则四季均落后，按 0、10、20 基点分别为 +18.34%、+10.63%、+3.42%，等权 +21.66%。复利成本拖累为 7.70 个百分点，与每日成本率相加的 6.73% 口径不同。
4. 多候选的 `trials` 包含所有规则，`daily`、`targets` 只跟踪训练冠军。本次是 20 日动量（+6.00%）。单跑复合规则后核对起止日期、成交日和逐日净值，累计收益与原 `trials` 对应行一致。候选预热长度改变时重新计算日历。

### 正式版前的建议

本次未发现需要阻止发布的数值错误。优先补全外部财报输入字段、单位与可见时间示例，给多候选回测补充指定规则和日期核对示例。有合规联络配置后再做双公司 SEC 在线验收。需要独立三项流动性滞后分析时，再考虑扩展 `liquidity_comparison`。当前 `us_transmission` 还要求 DGS2 和 DGS10，本次额外依赖未损失样本。

## 0.2.0rc1

2026-12-25 对照 0.2.0a9 本地安装包，检查活动代码、依赖边界和回放结果。此版本用于发布前验收。行情来自此前保存的免费公开样本。本节检验的是数据处理和计算正确性，样本没有保留为独立盲测期。

### 执行时钟与结果

| 范围 | 复现与修复 |
| --- | --- |
| 回测日期 | 2023 至 2024 年 AAPL、MSFT、BAC、JPM 股息调整日线共 502 个交易日、2,008 行。评分用 `ret_5`，分界日为 2024 年元旦。NumPy 2.5.5 下，旧版传普通整数 2 得到 495 条次日执行的目标。传 `np.uint8(2)` 时，`1 - execution_lag` 回绕为 255，生成 247 条执行日期比信号早 255 个交易日的中间目标。第一条把 2024-01-09 映射到 2023-01-03，完整回测随后因缺失收益报错。修复后两种输入的 4 张结果表逐格相同，495 条目标都在下一交易日执行，1,940 条诊断标签的结束日均在入场后第 5 个交易日。 |
| 评分与成交 | 校验和直接算权重时拦截常见未来列名。交易验证拒绝标记价、指数价和字符串形式的多空开关。自定义因子按组内行标签对齐，冲突标签报错。内置表达式按标的独立滚动。调用者仍需证明外部评分当时可见。 |
| 阈值与数值 | 比较 100 到 120 的收益和 20% 阈值，验证严格及含等号的比较。精度不足以区分变化的常量基线不生成异常分数。估值先将 NumPy 标量转为 Python 标量，防止窄整数乘法溢出或减法回绕。估值信号遇到非正或非有限输入会报错。 |
| SEC 与 FRED | 修订前一秒和当秒采用各自可见的证据，拒绝把后续修订重新标记到早期截止日。模拟 FRED 第二页历史记录总数变化时终止查询。独立核对 20 个美东日期边界及 7,177 个按芝加哥自然日计算的逐小时开盘点。通用宏观快照按已公开版本筛选，可能包含提前发布的预测期，分析已实现数据时还需检查观察期。 |
| 加密货币与行情 | 验证从整点后 1 纳秒开始的 Binance 请求不多取整点柱。检查无时区缓存、负成交笔数、异常主动买量、布尔金额及 Yahoo 企业行动无效值。数据有缺口或刷新丢行时保留原缓存。 |

### 模块与安装边界

- 扫描安装包内 84 个 Python 文件的导入和重复函数体。合并因子挖掘与回测的日期过滤，保留历史导入名。这两处研究参数使用闭区间，数据查询仍使用左闭右开区间。
- 目录和任务编排共用公开函数清单与可预览的研究结果类型。命令行参数错误返回 JSON。预检拒绝空标的请求。数据查询异常报告保留来源上下文，避免在任务堆栈重复展示上游敏感文本。
- 验证无凭证导入和离线发现不启动旧服务、PDF 解析或行情客户端。保留 9 项直接运行依赖。开发依赖收敛为 pytest 和 Ruff。用最低声明版本组合复现并修正 Yahoo 行情及新闻的 curl-cffi 异常类导入问题。
- 旧服务、数据库、期权模块及归档按保留策略检查。未用真实账户、个人密钥或付费接口做在线验收。第三方服务未来的可用性与任意外部因子的时点可靠性均超出本次验证范围。

```powershell
python -m pytest tests/test_validation.py tests/test_walk_forward.py tests/test_factor_mining.py tests/test_factor_backtest.py tests/test_financials.py tests/test_fred.py tests/test_bars_cache.py tests/test_deterministic_analysis.py tests/test_tasks.py -q
```

### 安装包回归矩阵

| Python | NumPy | pandas | 验收结果 |
| --- | --- | --- | --- |
| 3.12.14 | 1.26.0 | 2.2.0 | 核心 402 项通过。其余有明确下限的运行依赖也使用声明的最低版本。pandas 输出 1 条 PyArrow 弃用提示。 |
| 3.12.14 | 1.26.4 | 2.2.3 | 核心 402 项通过 |
| 3.14.0 | 2.5.5 | 3.1.2 | 核心 402 项通过 |
| 3.14.0 | 2.5.5 | 3.1.2 | 带旧模块依赖的环境中，全部 464 项通过 |

三套核心环境各自通过依赖检查，并从同一缓存复算上面的两年样本、五步计划、SPY 和 BTC 的配对。行情指纹跨环境一致。Python 3.14 的五步计划生成 10 张结果表，逐项对照原生调用完全相同。与 0.2.0a9 对比，JSON 研究报告仅版本号有变化。另用 Apple 的公开申报样本离线复核 8 期财务比率。

与 0.2.0a9 对照，55 个公开数据和研究函数的签名保持不变。40 个调用可通过计划执行。wheel 和源码包中的 87 个库文件逐字节匹配工作区，源码包包含 46 个测试文件。36 份历史源码按原提交逐字节核查。两种发行包均通过 Twine 严格检查。

分发包的功能测试已通过，静态检查仍有遗留项。同一 Ruff 配置检查 `src/omnifinan` 和 `tests`，共 721 条提示，上一版本 723 条。主要是行长、测试常量和接口复杂度。保留原有检查配置，避免为消除提示变更历史接口。

## 0.2.0a9 研究任务与 Codex 验收

2026-12-25 使用[五步研究计划](../src/omnifinan/docs/interface-reference.md#research-plans)和上阶段的同一批行情，比对原生 Python、任务接口与命令行。在安装后的环境中执行，行情回放只读本地缓存。当前候选规则用于核对实现，不能作为独立盲测。

| 项目 | 核对结果 |
| --- | --- |
| 任务入口 | 8 个数据查询与 32 个表格研究函数。校验 JSON 类型、步骤顺序和引用类型。后续步骤结构出错时没有提前取数。相同查询只执行一次。缓存缺失时命令行输出结构化错误，不创建新缓存。 |
| 美股 | 2024 年 5 个标的共 1,260 根日线。因子打分仅包含 4 只股票，共 1,008 行。SPY 用于市场状态分组。含原始行情共 10 张表，逐格对照直接调用，连同索引和类型全部一致。命令行与 Python 输出的 JSON 报告一致。 |
| 独立 Skill 调用 | 另一个 Codex 代理根据 Skill 和公开接口编写三步任务。用相同缓存为 4 只股票相对 SPY 的 20 日收益排序，并单独计算 MSFT 的 5 日收益。按收盘价独立复算，前 5 行预热，折线的 247 个有效点逐一核对。 |
| SEC 财报 | 离线回放 Apple 原始申报，按同一截止时刻核对单季流量、8 期比率和同比。用测试数值验证 JSON 市值记录和原生三元组键的转换，未将测试值用于估值结论。 |
| 跨市场 | 合并 26 根 SPY 日线和 936 根 BTC 小时线，仅取收盘比较所需字段。−1、0、+1 个交易日分别得到 24、25、24 对样本。两个来源各有独立证据。 |
| 美国宏观 | 用免费 FRED CSV 请求 DGS10 和 DGS2，单位显式指定为百分数。2024 年窗口从 1 月 2 日起返回 261 个日期，利差 250 个有效值、11 个空值。用两列之差乘 100 复算基点值。将查询起点前移到 2023 年初再截取 2024 年，两列各多出 1 月 1 日一行空值，其余逐行一致。源证据记录各序列实际首末日期。已返回的空值在图中断线，未返回的日期不会自动补齐。CSV 无法证明历史发布版本。 |

```powershell
python -m pytest tests/test_task_spec.py tests/test_tasks.py tests/test_task_report.py -q
```

## 0.2.0a8 策略研究验收

2026-12-25 按[多因子与滚动验证示例](../src/omnifinan/docs/interface-reference.md#comparing-factor-rules-across-time)复算。美股使用 2024 年 Yahoo 股息调整价，股票固定为 AAPL、MSFT、BAC 和 JPM，SPY 仅用于标记市场环境。样本用于检查算法和接口，没有保留独立盲测期。

| 接口 | 核对结果 |
| --- | --- |
| `composite_factor` | 1,008 行中 80 行预热、928 行有分数。逐日复算 5 日涨幅与 20 日波动率的样本标准分数，按 2 和 −1 加权并减去组均值。两组中性分数的组均值绝对值均小于 10⁻¹²。 |
| `walk_forward` | 63 个收盘训练、21 个收盘测试，3 条规则共 8 轮、24 行比较。独立循环复算目标、进出场、每单位换手 0.001 成本、基准和 168 个测试日净收益。每段首尾均计费，首日无持有收益。8 轮中有 2 轮的训练冠军在测试期低于三条规则的中位数。该次数不能解释为过拟合概率。 |
| `regime_performance` | 仅用 SPY 前 20 个收益计算趋势与年化波动率，阈值 15%。上涨低波动 124 日、上涨高波动 19 日、下跌低波动 15 日、下跌高波动 10 日。逐日核对参考收盘时刻，合计 168 日。 |
| `signal_study` | 前 20 根定区间，下一根开盘入场，第 5 根收盘退出。按每只股票独立对照 227 个可执行起点，逐笔复算收益与重叠。突破、跌破、触及支撑、触及压力分别触发 102、29、46、183 次，各有 100、29、45、181 次完整。100 次完整突破中 86 次与其他同标的完整突破窗口重叠。不同类别也可能重复。 |
| `lead_lag` | [跨市场示例](../src/omnifinan/docs/interface-reference.md#cross-market-lead-and-lag)使用 2024-10-24 至 2024-12-02 左闭右开窗口，26 根 SPY 日线和 936 根 BTC 小时线。按 SPY 实际收盘取 BTC 成交价，UTC 18、20、21 点各有 1、7、18 次。独立复算 −1、0、+1 个美股交易日的相关系数，样本数依次为 24、25、24。去掉 11 月 15 日 21 点的 BTC 收盘价后，同步配对只剩 23 对。 |

离线测试还覆盖了未来价格变动不改写既有训练结果、平手决胜、成交延迟、空信号、未完成事件、不同收盘时刻、缺失价格和常数收益。

```powershell
python -m pytest tests/test_composite.py tests/test_walk_forward.py tests/test_signal_study.py tests/test_cross_asset.py tests/test_validation.py tests/test_factor_mining.py tests/test_factor_backtest.py -q
```

## 0.2.0a7 新增研究接口验收

2026-12-25 用公开样本和离线测试检查新增的 6 个接口。下表中的样本数量仅用于核对计算和缺口处理，不表示策略有效。

| 接口 | 输入与复算 |
| --- | --- |
| `sector_breadth` | 2019 至 2024 年 Yahoo 股息调整日线，AAPL、MSFT 一组，BAC、JPM 一组，SPY 单独作基准。1,510 个交易日，20 日回溯，共 2,980 行。逐组复算收益中位数、总体标准差、跑赢比例、站上前期均价比例和收盘新高新低计数。原有列与 `sector_rotation` 一致。仅代表给定的四只股票。 |
| `price_structure` | 同一批 5 个标的、7,550 根日线，分别用前 5、20、60 根计算。逐根复算极值、距离、收盘突破与跌破、前期趋势和相对成交量，共 22,225 行价格就绪，425 行预热。 |
| `earnings_trends` | 用下文 Apple 申报样本回放 8 期。2024-03-30 与 2023-04-01 两期均以各自半年累计值减去首季，独立复算 5 项单季同比和 3 项比率变化。没有外部市值，行情估值倍数保留为空。另用构造数据验证正负基数、跨年财季长度和修订边界。 |
| `us_cycle` | 2023 至 2024 年 [INDPRO](https://fred.stlouisfed.org/series/INDPRO) 和 [CPIAUCSL](https://fred.stlouisfed.org/series/CPIAUCSL) 各 24 个观测，按日历月取两组同比端点。3 个月比较有 15 个预热月和 9 个有效月。 |
| `us_transmission` | 同期 [DGS2](https://fred.stlouisfed.org/series/DGS2) 和 [DGS10](https://fred.stlouisfed.org/series/DGS10) 各 521 行，各有 21 个空值。与下文流动性及 SPY 样本按周三对齐。按日期复算 104 周的收益率变化、利差变化、流动性变化和 SPY 单周收益。滞后 0、1、4 周分别有 100、98、94 组完整配对。两个宏观接口均用 FRED CSV 最新版复算，历史修订只做离线用例。 |
| `perp_crowding` | 由下文 Binance 原始响应回放 72 小时，BTC、ETH 共 144 行。基差和 OI 取前 24 条，资金费率取前 3 笔，逐行核对时间、成交额占比及 OI 与成交币量之比。80 行完整，48 行预热，16 行输入缺失或过期。两份合约 08:00:00.001 UTC 的结算都未计入 08:00 收盘。 |

独立复算结果与接口输出一致。宏观面板的滞后周数按观测日期计算，不能证明公布时点先于交易。未平仓量相对成交量衡量的是市场参与程度，无法识别实际杠杆倍数。

```powershell
python -m pytest tests/test_screening.py tests/test_technical_indicators.py tests/test_financials.py tests/test_macro_research.py tests/test_liquidity.py tests/test_crypto_research.py tests/test_catalog.py -q
```

## 0.2.0a5 基础流程验收

验收日期为 2026-12-25。检查外部调用者能否从 `catalog.describe` 找到参数和限制，取得数据，复算研究结果，并用 `json.dumps(catalog.summarize(result), allow_nan=False)` 输出证据。所有查询使用左闭右开窗口。没有使用账户、持仓、付费源或期权数据。

| 场景 | 输入和取数方式 | 核对结果 |
| --- | --- | --- |
| 美股基本面 | Apple 公开 XBRL 和申报记录离线回放 | 96 行事实、48 行季度结果、8 期比率。最近一期 6 个 TTM 科目均与 Apple 财报复算一致。SEC 在线取数未通过。 |
| 美国宏观流动性 | 2023 至 2024 年 FRED CSV 和 Yahoo SPY 在线查询 | 104 个周三，102 个可计算水平，100 对有效周变化与收益，逐周十进制复算一致。未联网验证 FRED 历史版本。 |
| 加密货币市场结构 | Binance 公开接口，BTC 和 ETH 对 USDT | 144 组基差、18 笔结算、144 条未平仓量，均与原始响应复算一致。 |
| 技术分析 | Yahoo 拆股调整价，4 只股票各 44 个交易日 | 独立循环复算 13 个指标，含预热期，最大绝对误差小于 4 × 10⁻¹³。 |
| 策略回测 | 同一股票池，5 日收益和 RSI 两个固定规则 | 每个规则 37 个目标、108 个有效标签、38 个收益日。成交时点、费用、基准和分段统计与独立复算误差小于 10⁻¹²。 |

## 1. 财报可见性与修订

SEC 的直接请求返回 HTTP 403。回放仅在测试中将 EDGAR 的 HTTP 读取替换为固定版本的 [Apple 财报事实样本](https://github.com/andoludo/bearish/blob/35f7b6c83f95d6cf2c5d4d6c3c8e6c2439396bcc/tests/data/sources/sec_xbrl/CIK0000320193.json) 和 [申报记录样本](https://github.com/AmirDehkordi/FundamentalTracker/blob/a60560597a55938df1267eb47e532c1935bb6604/seed/bronze/data.sec.gov_submissions_CIK0000320193.json)。计算使用[接口文档中的 Apple 示例](../src/omnifinan/docs/interface-reference.md#company-flows-and-valuation)，起始日 2022-01-01，结束日 2024-05-01，截止时刻 2024-05-03 20:00 UTC。样本没有覆盖 2022 年第三财季现金流和资本开支所需的前序累计值，保留两处缺口。

[SEC 申报页](https://www.sec.gov/Archives/edgar/data/320193/000032019324000069/0000320193-24-000069-index.htm)列出的接收时间是纽约时间 5 月 2 日 18:04:25，申报日期是 5 月 3 日。回放至 22:04:24 UTC 得到 76 行，最新报告期为 2023-12-30。再推进一秒即纳入该份 10-Q。这个时间表示 EDGAR 接收文件，不保证新闻首次发布或数据服务可查询的时刻。

以 [FY2023 全年](https://www.apple.com/newsroom/pdfs/fy2023-q4/FY23_Q4_Consolidated_Financial_Statements.pdf) 加 [FY2024 上半年并减去对照列的 FY2023 上半年](https://www.apple.com/newsroom/pdfs/fy2024-q2/FY24_Q2_Consolidated_Financial_Statements.pdf) 复算，截至 2024-03-30 的 TTM 金额如下，单位为百万美元。

| 营收 | 毛利 | 营业利润 | 净利润 | 经营现金流 | 购建固定资产付款 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 381623 | 173966 | 118240 | 100389 | 110563 | 8644 |

真实样本含重复披露，没有金额修订。另用[构造的修订用例](../tests/test_financials.py)验证，若一季度从 100 修订到 110，半年累计 250 在同份修订报表中得到重申，则二季度为 140。修订前仍为 150。没有重申时保留 `prefix_revised_after_total`。

## 2. 周频流动性

用 `source="fred_csv", allow_partial=True` 拉取三条序列，检查 `coverage` 和 `issues`。按周三的 [WALCL](https://fred.stlouisfed.org/series/WALCL) 减 [WDTGAL](https://fred.stlouisfed.org/series/WDTGAL)，除以 1000 后减 [RRPONTSYD](https://fred.stlouisfed.org/series/RRPONTSYD)，单位为十亿美元。将每周变化与同一周三及七天前 SPY 的拆股调整收盘价变化配对。

逆回购的 521 条观测中有 22 个空值，2024-06-19 和 2024-12-25 是周三。两个周三的水平及相邻周变化均保留为空，未使用前一日替代。CSV 只有当前版本，可用于描述性比较。历史可见性需要带版本的数据以及按日重新计算的截止时间。

## 3. 加密货币

实际窗口为 2026-12-22 09:00 至 12-25 09:00 UTC。每币各 72 根现货、永续成交、标记和指数小时线。用永续成交收盘价除以现货收盘价再减 1 复算基差。分别核对基础币数量与 USDT 名义价值，标记和指数成交量保持为空。资金费以实际毫秒结算时间为准，查询成功无法独立证明每一期都已返回。

另测 BTC 2880 根三分钟线、864 条五分钟未平仓量和 2024 全年 1098 笔结算的分页边界。公开未平仓量只提供近期历史。以后复跑[示例](../src/omnifinan/docs/interface-reference.md#liquidity-and-crypto)应更新窗口，并记录实际起止时刻。

## 4. 技术分析与策略

[README 示例](../README.md#screen-a-fixed-universe-and-validate-one-rule)固定 AAPL、MSFT、JPM、BAC，2024-04-01 至 2024-06-01，5 月 1 日分样本，RSI 周期 5。收盘后得到信号，下一交易日收盘成交，单边成本 10 个基点。回测基准为四只股票每日等权，SPY 只用于筛选对比。单独扰动分割日以后的 OHLC，分割日前的指标、交易目标、有效标签和逐日收益保持不变。

另查 2019 至 2024 年四只股票和 SPY 的分红调整价，共 7550 根日线。按 2023-01-03 分样本，RSI 周期 14。截掉 2024 年后，剩余 6290 行指标与原结果一致。对比 1242 个共同收益日时排除截断窗口的最后一天，因为最后一天没有新的可执行目标。

[回撤回归](../tests/test_factor_backtest.py)单独核对起始净值 1。若首笔扣费 0.1%，再下跌 10%，最大回撤为 −10.09%。修复前 `perf_stats` 会给出 −10%，当时 `validate_factor` 的分段报告已单独修正。现在共用同一个统计口径。

这些检查验证给定数据和规则的计算。回测采用固定股票池和当前发布的历史调整价，不能据此推断策略有效性或历史成分股。

## 离线复验

在仓库根目录使用已安装核心包和 pytest 的环境运行以下命令。离线测试覆盖计算规则和边界。它们不验证服务在线状态，且不会下载上述公共样本。

```shell
python -m pytest -q tests/test_edgar.py tests/test_financials.py tests/test_liquidity.py tests/test_macro_alignment.py tests/test_binance.py tests/test_crypto_research.py tests/test_technical_indicators.py tests/test_factor_backtest.py tests/test_validation.py tests/test_catalog.py tests/test_research_workflow.py
```
