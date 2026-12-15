# Portfolio Reviewer

[English](README.md)

Portfolio Reviewer 用来复盘你已经持有的投资组合。它在你自己的电脑上运行，以只读方式读取券商对账单，用普通代码计算风险、敞口、情景和账户事务等各项数字，并且可以让 LLM agent 阅读这些数字，指出值得关注的地方。每条提醒都写明所依据的事实；带有可检验判断的提醒，到期后会进行事后回看。

![复盘页：标题、关键数字和重点提醒](docs/images/review.zh.png)

截图中的投资组合是虚构的。没有券商账户也可以试用，见[用示例组合试用](#用示例组合试用)。

## 它是什么，不是什么

它是：

- 对你已有持仓的分析，目前首先支持 Interactive Brokers（IBKR），可以通过 Flex Web Service、Flex XML 文件或你自己维护的 CSV 文件导入；
- 只读的：代码中没有任何下单、改单或撤单的路径；
- 本地的：持仓、价格、设置和结果都保存在你电脑上的一个文件夹里。

它不是：

- 投资、税务或法律建议。涉及税务的规则检查只说明日期、规则和后果，并以“请向税务专业人士确认”结尾；
- 交易工具、信号生成器或选股器。它不会建议你买什么；
- 业绩跟踪工具或记账系统。

## 工作方式

`pfr` 从券商读取对账单，存入本地 SQLite 数据库，再从公开数据源获取价格、分类、基金持仓、期权链和事件。所有数字都由代码计算，规则检查不用任何模型，直接把计算结果变成提醒。如果有可用的模型后端，五个专项 agent 会阅读一份精简的事实清单（默认只有权重和百分比，除非你允许发送金额），写出提醒草稿，每条都必须引用一个事实路径、一份文件或一个事件作为依据；随后由另一家厂商的模型做复核，决定保留、降级或删除每条草稿；最后由汇总环节排序并写出标题。在你看到之前，校验器会核对每条引用，并标出事实中找不到的数字。带有前瞻判断的提醒在生成时就写好验证条件和期限；期限过后，由代码根据已存的价格和事件判断是否应验。

![风险页：波动率、beta、风险贡献和走势相关的持仓](docs/images/risk.zh.png)

## 功能

- **券商数据**：IBKR Flex Web Service（token 和 query id）、手动下载的 IBKR Activity Flex XML 文件，或你自己维护的 CSV 文件。
- **每周复盘和每日检查**：每周复盘运行所有有数据可读的专项 agent；每日检查只在有新情况时（新出现或有更新的中等及以上严重程度的事件，或被触发的投资逻辑条件）运行事件、个股风险和投资逻辑三个 agent，否则不调用模型直接结束。
- **由代码计算的数字**：按资产类别、行业、细分行业、国家和货币划分的敞口，含 ETF 穿透；发行人层面的集中度；带收缩估计的协方差、风险贡献和相关持仓群；基于 ETF 代理的因子 beta；假设情景和历史情景，期权按完整模型重新定价；对冲候选方案及其成本和取舍。
- **事件**：SEC 公告、财报日期、分红和基金派息、宏观数据发布、信用和波动率压力信号、空头持仓、新闻标题，以及所持期权合约的到期日。事件向前覆盖约四个月，因此能显示每个持仓的下一次财报日期。
- **账户事务**：约 40 项规则检查，涵盖期权到期和行权、wash sale 和持有期（美国应税账户）、分红、现金、集中度、公司行动和保证金。
- **投资逻辑**：记录你持有某个标的的理由，并写下可量化的失效条件，每次复盘都由代码检查。
- **事后回看**：按 agent、类型和严重程度统计应验、未应验和无法判定的提醒，并把校准说明反馈给下一次复盘的 agent。未处理列表只反映当前的情况，不会把每次复盘的副本堆在一起：新的复盘会取代规则检查和重新运行过的 agent 之前留下的未处理提醒。被取代的提醒状态为“已被取代”，仍会评分，在提醒页面的“已被取代”筛选里可以看到。
- **本地网页应用**，页面包括：复盘、持仓（含账户事务）、风险（含对冲）、事件、投资逻辑、提醒（含事后回看和运行记录）和设置。每个页面底部有一条操作栏，显示最近一次任务，点击可进入任务页，“运行复盘”按钮也在这里。
- **中英文**：网页、报告和代码生成的消息都有英文和中文，在顶栏用 **EN / 中文** 切换。

## 快速开始

需要 Python 3.12 和 [uv](https://docs.astral.sh/uv/)。

```sh
git clone https://github.com/Anzide/portfolio-reviewer.git
cd portfolio-reviewer
uv sync
```

### 用示例组合试用

仓库里附带一个虚构的小型投资组合。下面的命令在单独的设置文件夹里对它运行一次复盘，然后启动网页应用，地址是 <http://127.0.0.1:8321/>：

```sh
export PFR_HOME=/tmp/pfr-demo
uv run pfr init --language zh --accept-yahoo-terms
uv run pfr import-csv tests/fixtures/csv/positions.csv \
  --trades tests/fixtures/csv/trades.csv
uv run pfr review --no-llm
uv run pfr serve
```

`--accept-yahoo-terms` 就是下面说的 Yahoo Finance 确认；不确认就没有价格，风险页面是空的。

### 使用你自己的账户

打开一个新的终端（这样 `PFR_HOME` 不再指向试用文件夹）：

```sh
uv run pfr init --language zh
uv run pfr serve
```

`pfr init` 会创建设置文件夹（默认 `~/.portfolio-reviewer`，可用 `--home PATH` 或 `PFR_HOME` 指定），写入 `config.toml` 和数据库，并列出还缺什么。打开 <http://127.0.0.1:8321/>；在连接券商之前，应用会打开设置向导。设置向导包括以下几部分：

1. **券商**：粘贴 IBKR Flex token 和 query id（IBKR 网页端的操作步骤见 [docs/SETUP.md](docs/SETUP.md)），或上传 Flex XML 文件或持仓 CSV（可附交易 CSV）。
2. **Yahoo Finance 价格**：在你添加需要密钥的数据源之前，价格、分类、期权链、财报日期和分红都来自 Yahoo。Yahoo 没有官方 API，其条款禁止未经许可的自动采集，因此在你确认一次之前它不会运行（在这里确认，或运行 `pfr init --accept-yahoo-terms`）。
3. **新闻标题**：Google News 和 Yahoo Finance 的新闻标题订阅源，默认关闭，需要你自己打开。
4. **联系邮箱**：它会发给 sec.gov 和 bls.gov，这两个网站要求自动化程序表明身份；不填写时，会跳过 SEC 公告、基于 SEC 的财报日期、N-PORT、SPDR 和 VanEck 的基金持仓，以及 BLS 的数据发布日期。
5. **账户类型**：现金账户还是保证金账户、是否 IRA，在券商数据没有说明时填写。
6. **模型后端**：哪些模型后端已安装并登录（可选，见[模型后端](#模型后端)）。

之后在设置页保存的设置，从下一个任务起生效，不需要重启 `pfr serve`；正在运行的任务仍按开始时的设置完成。

然后点页面底部操作栏里的“运行复盘”（复盘会先读取券商数据），或使用命令行：

```sh
uv run pfr review            # 完整复盘；有可用模型后端时运行 agent
uv run pfr review --no-llm   # 只做规则检查，报告由代码生成
```

其他命令：`pfr status`（查看设置状态）、`pfr sync`（读取一次券商数据）、`pfr score`（为期限已过的提醒评分）、`pfr import-csv POSITIONS [--trades TRADES]` 和 `pfr import-flex-xml FILE`。`uv run pfr --help` 列出全部选项。

`pfr serve` 运行期间，每天当地时间 07:30 运行每日检查，每周六运行每周复盘；服务停止期间错过的运行，会在服务重新启动时补上。它会等到设置完成：只要券商还没有就绪、也没有导入过持仓快照，它就不启动任何复盘。定时运行失败后，最多每小时重试一次。每次复盘的最后一步，都会对期限已过的提醒做事后回看。不启动服务、按计划运行的方法见 [docs/SETUP.md](docs/SETUP.md)。

## 模型后端

模型后端都不是必需的。没有可用的模型后端时，复盘照常运行：提醒来自规则检查，报告由代码生成。

| 模型后端 | 需要什么 | 默认模型 |
|---|---|---|
| Claude Code CLI（`claude_code`） | `claude` 命令，用你自己的订阅登录 | 中档的 Sonnet 模型 |
| Codex CLI（`codex`） | `codex` 命令，用你自己的账号登录 | CLI 自身的默认模型 |
| Antigravity CLI（`agy`） | `agy` 命令，用你自己的账号登录 | CLI 自身的默认模型 |
| Anthropic API（`anthropic_api`） | API key（`ANTHROPIC_API_KEY` 或在设置中填写），或 `ant auth login` 的登录配置 | 中档的 Sonnet 模型 |

模型后端按 `llm.chain` 的顺序尝试（默认依次为 Claude Code、Codex、Antigravity、Anthropic API），跳过未安装或未登录的；安装或登录之后，在设置向导或设置页点“重新检查”，会立即重新检查所有模型后端。复核环节优先使用与提醒作者不同厂商的模型后端。每个模型后端的模型和推理强度可以在设置中调整；在 `config.toml` 里用 `[llm.agents.<role>]` 可以为单个 agent 指定自己的模型后端顺序、模型或推理强度（role 可选 `events`、`portfolio_risk`、`holding_risk`、`thesis`、`hedge`、`critic`、`editor`）。agent 的 `model` 只用于其顺序中的第一个模型后端；故障切换后使用的模型后端用它自己在 `[llm.backends.<name>]` 中设置的模型，因为各模型后端的模型名称不通用。`effort` 用于第一个模型后端，后面的模型后端只在该取值对它有效时才使用（例如 `none` 只有 Antigravity 支持）。三个 CLI 模型后端运行时不带任何工具，并忽略你自己的 CLI 配置。Claude Code 和 Codex 的工作目录是一个空的临时文件夹；Antigravity 的工作目录是设置文件夹里的 `agy-workspace`，其中只有关闭其工具的两个 agent 文件。除非打开 `llm.allow_web_search`，否则不联网搜索。

## 哪些数据会离开你的电脑

- **发给券商**（IBKR Flex）：token 和 query id，用来获取对账单。
- **发给数据源**：要查询的股票代码、基金标识和公司名称。SEC EDGAR 和 BLS 还会在 User-Agent 请求头中收到你的联系邮箱，因为它们拒绝匿名访问。
- **发给你配置的模型厂商**：本次复盘的事实清单、agent 阅读的文件（SEC 公告摘录、新闻标题）以及你写的投资逻辑。默认情况下，事实清单只有权重和百分比，没有金额和股数；设置项“向模型发送金额”（`llm.share_dollar_amounts`）可以改变这一点。打开联网搜索后，搜索词会发给该厂商的搜索服务，可能透露你持有哪些公司。
- **不会发给任何人**：券商账户号码（agent 看到的是“账户 1”）、Flex token（只发给 IBKR）和 API key（只发给对应的服务）。

详见 [docs/PRIVACY.md](docs/PRIVACY.md)（英文）。

## 数据源和使用条款

| 数据源 | 用途 | 需要 | 条款 |
|---|---|---|---|
| IBKR Flex Web Service | 持仓、交易、现金往来 | 你的 Flex token 和 query id | 你自己的账户数据 |
| Yahoo Finance（通过 `yfinance`） | 价格、分类、期权链、基金前十大持仓、财报日期、分红 | 你的确认 | 没有官方 API；条款禁止未经许可的自动采集；`yfinance` 会以 Chrome 浏览器的身份访问；仅限个人使用 |
| SEC EDGAR | 公告、来自 8-K 第 2.02 项的财报日期、SIC 行业代码、N-PORT 基金持仓 | 联系邮箱 | 公开数据；必须声明 User-Agent |
| OpenFIGI | 把 N-PORT 持仓的 CUSIP 转换为股票代码 | 无（可选免费密钥） | 对公众免费开放 |
| SPDR（SSGA）、VanEck | 每日基金持仓文件 | 联系邮箱（基金发行人信息来自 SEC） | 网站条款；个人使用，不得再分发 |
| Frankfurter（ECB 汇率） | 参考汇率，用于在风险和因子计算中把以其他货币计价的持仓收益率换算为基础货币收益率（持仓市值使用券商对账单中的汇率） | 无 | 免费；需注明来源为 ECB |
| FRED | 3 个月国库券利率、信用利差、VIX、金融压力指数 | 无（可选免费密钥） | 大部分为公有领域，请求注明出处；ICE BofA 利差、Moody's Baa 利差和 Cboe VIX 受版权保护，仅限自己使用 |
| 美联储、BLS、BEA、TreasuryDirect | FOMC 会议、CPI 和就业数据发布、GDP 和 PCE 数据发布、国债拍卖 | 仅 BLS 需要联系邮箱 | 官方公开数据 |
| FINRA | 空头持仓 | 无 | 公开数据 |
| Cboe | SKEW 指数历史 | 无 | 公开的指数历史文件 |
| Tiingo | 价格和公司行动 | 你的免费密钥 | 仅限内部使用 |
| Alpha Vantage | ETF 持仓、财报日历 | 你的免费密钥 | 免费额度，每天 25 次请求 |
| Finnhub | 分类、财报日历、公司新闻标题 | 你的免费密钥 | 个人使用 |
| Google News RSS、Yahoo Finance RSS | 新闻标题 | 你的确认 | 条款和 robots.txt 不允许自动读取 |

两项确认：

1. **Yahoo Finance 市场数据**（`marketdata.yahoo_consent`）：在设置向导、“设置 > 市场数据”中确认，或运行 `pfr init --accept-yahoo-terms`。
2. **Google News 和 Yahoo Finance 的新闻标题订阅源**（`events.news_feeds_consent`）：默认关闭，可在设置向导或“设置 > 事件”（“使用 Google News 和 Yahoo 新闻标题订阅源”）中打开。它与 Yahoo 市场数据的确认相互独立。

密钥都由你自己申请，应用不附带任何密钥。获取的数据只保存在你的电脑上，不会提交到本仓库。出处说明：风险页在换算收益率时注明汇率来源，事件页注明每个压力指标的来源（例如 ICE BofA 利差来自 ICE Data Indices）。填写 FRED 密钥后，“设置 > 事件”中的 FRED 一行会显示 “This product uses the FRED® API but is not endorsed or certified by the Federal Reserve Bank of St. Louis.”。[docs/DATA_SOURCES.md](docs/DATA_SOURCES.md)（英文）列出了每个数据源以及缺少它时应用会怎样处理。

## 局限

- **只有日终数据。** IBKR 每天收盘后生成一次 Activity Flex 对账单，价格是每日收盘价。应用看不到盘中波动和当天的交易。
- **Flex 不提供保证金数据。** Flex Web Service 不发布保证金要求、剩余流动性或 SMA。依赖这些数字的保证金检查会显示“未评估”，不会去估算。账户类型（现金账户还是保证金账户、是否 IRA）来自 Flex 对账单的 Account Information 部分；使用 CSV 文件或 Flex 查询中没有这一部分时，请在设置向导或“设置 > 账户类型”中填写，否则依赖它的检查显示“未评估”。
- **外币现金不计入货币风险。** 风险和因子计算不包括券商现金，因此基础货币以外的现金余额在这些数字中不增加货币风险。它仍会出现在敞口的货币分布中。
- **beta 不稳定。** 因子 beta 和相关性来自最近一到两年的数据，会随时间变化。情景结果假设当前的 beta 保持不变。
- **免费的期权数据很有限。** Yahoo 是唯一免费的期权链来源，非交易时段和流动性差的合约报价常常过期或价差很大。应用用买卖中间价重新计算隐含波动率，剔除未通过流动性筛选的报价，没有可用报价时直接说明，而不给出价格。
- **基金穿透可能过期。** SEC N-PORT 持仓按季度发布，滞后一到三个月；Yahoo 只提供前十大持仓。结果旁会注明数据日期和覆盖比例。
- **基本面分析只限于 SEC 公告中的警示信号**：逾期提交、更换审计师、财务重述、持续经营疑虑、退市通知和内部人卖出。没有估值或盈利质量分析。
- **wash sale 只看一个账户。** 其他账户、配偶账户或 IRA 中的买入看不到，因此每条 wash sale 提醒都只是下限。
- **对冲分析只支持美元。** 基础货币不是美元的账户不会得到对冲方案。

## 文档

以下文档为英文：

- [docs/SETUP.md](docs/SETUP.md)：IBKR Flex 设置、CSV 格式、设置项、环境变量、定时运行。
- [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md)：每个数据源和事件源。
- [docs/PRIVACY.md](docs/PRIVACY.md)：保存了什么，发送了什么。
- [docs/METHODOLOGY.md](docs/METHODOLOGY.md)：每个数字的计算方法和局限。
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)：代码结构和约定。
- [CONTRIBUTING.md](CONTRIBUTING.md)：开发环境和仓库规则。
- [SECURITY.md](SECURITY.md)：如何报告安全问题。

## 许可证

MIT。见 [LICENSE](LICENSE)。

Portfolio Reviewer 是独立项目，与 Interactive Brokers、Yahoo、Anthropic、OpenAI、Google 以及文中提到的任何数据提供方都没有隶属、认可或赞助关系。产品名称是各自所有者的商标，这里只用来说明应用支持什么。每个模型后端都按你自己与厂商之间的协议使用。
