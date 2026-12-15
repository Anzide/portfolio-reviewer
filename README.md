# Portfolio Reviewer

[中文说明](README.zh-CN.md)

Portfolio Reviewer reviews the portfolio you already hold. It runs on your own
machine, reads your broker statement in read-only mode, computes risk,
exposure, scenario and housekeeping numbers with ordinary code, and can ask
LLM agents to read those numbers and point out what deserves attention. Every
alert cites the facts it rests on, and alerts that make a checkable claim are
scored once their horizon has passed.

![The Review page: headline, key figures and the top alerts](docs/images/review.png)

The screenshots show a made-up portfolio. To try the app without a broker
account, see [Try it on a sample portfolio](#try-it-on-a-sample-portfolio).

## What it is and what it is not

It is:

- an analysis of positions you already hold, starting with Interactive Brokers
  (IBKR) through the Flex Web Service, a Flex XML file or your own CSV files;
- read-only: there is no code path that can place, change or cancel an order;
- local: your positions, prices, settings and results live in one folder on
  your computer.

It is not:

- investment, tax or legal advice. Tax-related checks state dates, rules and
  consequences and end with "confirm with a tax professional";
- a trading tool, a signal generator or a stock screener. It does not
  suggest what to buy;
- a performance tracker or an accounting system.

## How it works

`pfr` reads a statement from your broker into a local SQLite database and
fetches prices, classifications, fund holdings, option chains and events from
public sources. Code computes every number, and rule checks turn the results
into alerts without any model. If an LLM backend is available, five
specialist agents read a compact fact sheet (weights and percentages only,
unless you allow dollar amounts) and write draft alerts that must cite a fact
path, a document or an event as evidence; a critic from a different vendor
keeps, downgrades or drops each draft, and an editor ranks everything and
writes the headline. A validator resolves every citation and flags any number
that is not in the facts before you see it. A forward-looking alert carries a
verification condition and a horizon written when it is created; after the
horizon, code decides from stored prices and events whether the claim held.

![The Risk page: volatility, beta, risk contributors and correlated positions](docs/images/risk.png)

## Features

- **Broker input**: IBKR Flex Web Service (token and query id), an IBKR
  Activity Flex XML file downloaded by hand, or CSV files you maintain.
- **Weekly review and daily check**: the weekly review runs every specialist
  agent that has data to read; the daily check runs the event, holding-risk
  and thesis agents only when there is something new (a new or updated event
  of medium severity or higher, or a triggered thesis condition), otherwise it
  finishes without a model call.
- **Numbers by code**: exposure by asset class, sector, industry, country and
  currency with ETF look-through; issuer-level concentration; covariance with
  shrinkage, risk contributions and clusters of correlated holdings; factor
  betas on ETF proxies; hypothetical and historical stress scenarios with full
  option repricing; hedge candidates with costs and trade-offs.
- **Events**: SEC filings, earnings dates, dividends and distributions, macro
  releases, credit and volatility stress signals, short interest, headlines
  and option expiries of held contracts. Events are kept about four months
  ahead, so the next earnings date of each holding is shown.
- **Account housekeeping**: about 40 rule checks for option expiries and
  assignment, wash sales and holding periods (US taxable accounts), dividends,
  cash, concentration, corporate actions and margin.
- **Investment theses**: record why you hold a position, with quantitative
  invalidation conditions that code checks on every run.
- **Scored alerts**: a scorecard of hits, misses and inconclusive outcomes by
  agent, kind and severity, fed back to the agents as a calibration note.
  The open list is the current view, not a pile of every run's copies: a new
  review replaces the earlier open alerts of the rule checks and of every
  agent that ran again. Replaced alerts get the status "Replaced", are still
  scored, and stay on the Alerts page under the filter "Replaced".
- **Local web app** with these pages: Review, Holdings (with housekeeping),
  Risk (with hedges), Events, Theses, Alerts (with Look-back, the scored
  outcomes, and Runs) and Settings. A bar at the bottom of every page shows
  the last job, opens the Jobs page and holds the **Run review** button.
- **English and Chinese** for the web app, the reports and the messages
  written by code. Switch with **EN / 中文** in the top bar.

## Quick start

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/Anzide/portfolio-reviewer.git
cd portfolio-reviewer
uv sync
```

### Try it on a sample portfolio

The repository ships a small synthetic portfolio. This reviews it in a
separate settings folder and then serves the app at <http://127.0.0.1:8321/>:

```sh
export PFR_HOME=/tmp/pfr-demo
uv run pfr init --language en --accept-yahoo-terms
uv run pfr import-csv tests/fixtures/csv/positions.csv \
  --trades tests/fixtures/csv/trades.csv
uv run pfr review --no-llm
uv run pfr serve
```

`--accept-yahoo-terms` is the Yahoo Finance acknowledgement described below;
without it there are no prices and the risk pages stay empty.

### Use your own account

In a new terminal (so that `PFR_HOME` no longer points at the demo folder):

```sh
uv run pfr init --language en
uv run pfr serve
```

`pfr init` creates the settings folder (`~/.portfolio-reviewer`, or the folder
given with `--home PATH` or `PFR_HOME`) with `config.toml` and the database,
and prints what is still missing. Open <http://127.0.0.1:8321/>; until a
broker is connected the app opens the Setup page. Its sections:

1. **Broker**: paste the IBKR Flex token and query id
   ([docs/SETUP.md](docs/SETUP.md) has the portal steps), or upload a Flex XML
   file or a positions CSV (and optionally a trades CSV).
2. **Yahoo Finance prices**: prices, classification, option chains, earnings
   dates and dividends come from Yahoo unless you add keyed sources. Yahoo has
   no official API and its terms forbid automated collection without
   permission, so it stays off until you acknowledge that once (here or with
   `pfr init --accept-yahoo-terms`).
3. **News headlines**: Google News and Yahoo Finance headline feeds, off until
   you switch them on.
4. **Contact email**: sent to sec.gov and bls.gov, which ask automated
   clients to identify themselves; without it, SEC filings, SEC-based
   earnings dates, N-PORT, SPDR and VanEck fund holdings and BLS release dates
   are skipped.
5. **Account type**: cash or margin, IRA or not, where the broker data does
   not say.
6. **LLM backends**: which backends are installed and signed in (optional,
   see [LLM backends](#llm-backends)).

Settings saved later, on the Settings page, take effect from the next job
without restarting `pfr serve`; a job already running finishes with the
settings it started with.

Then press **Run review** in the bar at the bottom of any page (a review reads
the broker first), or use the command line:

```sh
uv run pfr review            # full review, with agents if a backend is usable
uv run pfr review --no-llm   # rule checks only, report written by code
```

Other commands: `pfr status` (what is set up), `pfr sync` (read the broker
once), `pfr score` (score alerts whose horizon has passed),
`pfr import-csv POSITIONS [--trades TRADES]` and
`pfr import-flex-xml FILE`. `uv run pfr --help` lists all options.

While `pfr serve` runs, it starts the daily check at 07:30 local time and the
weekly review on Saturdays, and catches up on a run that was missed while it
was stopped. It waits until setup is complete: as long as no broker is ready
and no snapshot has been imported, it starts nothing. A scheduled run that
fails is retried at most once an hour. Every review ends by scoring the
alerts whose horizon has passed. See [docs/SETUP.md](docs/SETUP.md) for
running on a schedule without the server.

## LLM backends

None is required. Without a usable backend, every review still runs: the rule
checks produce the alerts and code writes the report.

| Backend | What you need | Default model |
|---|---|---|
| Claude Code CLI (`claude_code`) | the `claude` command, signed in with your own subscription | the mid-tier Sonnet model |
| Codex CLI (`codex`) | the `codex` command, signed in with your own account | the CLI's own default |
| Antigravity CLI (`agy`) | the `agy` command, signed in with your own account | the CLI's own default |
| Anthropic API (`anthropic_api`) | an API key (`ANTHROPIC_API_KEY` or Settings), or an `ant auth login` profile | the mid-tier Sonnet model |

Backends are tried in the order of `llm.chain` (default: Claude Code, Codex,
Antigravity, Anthropic API), skipping those that are not installed or not
signed in; after you install or sign in to one, **Check again** on the Setup
or Settings page re-checks every backend at once. The critic prefers a backend
from a different vendor than the one that wrote the alert it reviews. Each
backend's model and effort can be set in Settings, and `[llm.agents.<role>]`
in `config.toml` can give one agent its own chain, model or effort (roles:
`events`, `portfolio_risk`, `holding_risk`, `thesis`, `hedge`, `critic`,
`editor`). An agent's `model` goes only to the first backend of its chain;
a backend reached by fail-over uses its own `[llm.backends.<name>]` model,
because model names differ between backends. Its `effort` goes to the first
backend, and to later ones only where the value is valid for them (`none`,
for example, exists only for Antigravity). The CLI backends run with no tools
and with your own CLI configuration ignored. Claude Code and Codex run in an
empty temporary folder; Antigravity runs in the `agy-workspace` folder inside
the settings folder, which holds only the two agent files that switch off its
tools. Web search is off unless you turn on `llm.allow_web_search`.

## What leaves your machine

- **To your broker** (IBKR Flex): the token and query id, to fetch the
  statement.
- **To data sources**: the ticker symbols, fund identifiers and company names
  being looked up. SEC EDGAR and the BLS also receive your contact email
  address in the User-Agent header, because they block anonymous clients.
- **To the LLM vendor you configure**: the fact sheet of the run, the
  documents the agents read (SEC filing excerpts, headlines) and your thesis
  texts. By default the fact sheet holds weights and percentages, not dollar
  amounts or share counts; the setting "Send dollar amounts to models"
  (`llm.share_dollar_amounts`) changes that. With web search on, search
  queries go to the vendor's search service and can reveal which companies you
  hold.
- **Never sent anywhere**: the broker account number (agents see "Account 1"),
  the Flex token (except to IBKR) and API keys (except to their own service).

[docs/PRIVACY.md](docs/PRIVACY.md) has the details.

## Data sources and terms

| Source | Used for | Needs | Terms |
|---|---|---|---|
| IBKR Flex Web Service | positions, trades, cash activity | your Flex token and query id | your own account data |
| Yahoo Finance (via `yfinance`) | prices, classification, option chains, top-10 fund holdings, earnings dates, dividends | your acknowledgement | no official API; terms forbid automated collection without permission; `yfinance` presents itself as a Chrome browser; personal use |
| SEC EDGAR | filings, earnings dates from 8-K item 2.02, SIC codes, N-PORT fund holdings | contact email | public data; declared User-Agent required |
| OpenFIGI | CUSIP to ticker for N-PORT holdings | nothing (optional free key) | free and open to the public |
| SPDR (SSGA), VanEck | daily fund holdings files | contact email (fund issuer comes from SEC) | website terms; personal use, no redistribution |
| Frankfurter (ECB rates) | FX reference rates, to turn the returns of holdings priced in another currency into base-currency returns for risk and factors (positions are valued with the broker's FX rates) | nothing | free; cite the ECB as source |
| FRED | 3-month T-bill rate, credit spreads, VIX, stress indices | nothing (optional free key) | mostly public domain, citation requested; ICE BofA spreads, Moody's Baa spread and Cboe VIX are copyrighted: own use only |
| Federal Reserve, BLS, BEA, TreasuryDirect | FOMC meetings, CPI and jobs releases, GDP and PCE releases, Treasury auctions | contact email for BLS only | official public data |
| FINRA | short interest | nothing | public data |
| Cboe | SKEW index history | nothing | public index history file |
| Tiingo | prices and corporate actions | your free key | internal use only |
| Alpha Vantage | ETF holdings, earnings calendar | your free key | free tier, 25 requests a day |
| Finnhub | classification, earnings calendar, company headlines | your free key | personal use |
| Google News RSS, Yahoo Finance RSS | headlines | your acknowledgement | terms and robots.txt do not permit automated reading |

The two acknowledgements:

1. **Yahoo Finance market data** (`marketdata.yahoo_consent`): set on the
   Setup page, in Settings > Market data, or with
   `pfr init --accept-yahoo-terms`.
2. **Headline feeds from Google News and Yahoo Finance**
   (`events.news_feeds_consent`): off until you switch it on, on the Setup
   page or in Settings > Events ("Use Google News and Yahoo headline
   feeds"). It is separate from the Yahoo market-data acknowledgement.

Keys are your own; the app ships none. Fetched data stays on your machine and
is never committed to this repository. Attribution: the Risk page names the
FX source when it converts returns, and the Events page names the source of
each stress indicator (for example ICE Data Indices for the ICE BofA
spreads). With a FRED key, the FRED row in Settings > Events shows "This
product uses the FRED® API but is not endorsed or certified by the Federal
Reserve Bank of St. Louis."
[docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) lists every source and what the
app does without it.

## Limitations

- **End-of-day data.** IBKR prepares Activity Flex statements once a day
  after the close, and prices are daily closes. The app does not see intraday
  moves or today's trades.
- **No margin data from Flex.** The Flex Web Service publishes no margin
  requirement, excess liquidity or SMA. Margin checks that need those figures
  report "not evaluated" instead of estimating. The account type (cash or
  margin, IRA or not) comes from the Flex statement's Account Information
  section; with CSV files or a Flex query without it, set it on the Setup page
  or in Settings > Account type, otherwise the checks that need it report
  "not evaluated".
- **Foreign-currency cash adds no currency risk.** Broker cash is left out of
  the risk and factor numbers, so a cash balance in a currency other than the
  base currency adds no currency risk there. It still appears in the currency
  breakdown of the exposure.
- **Betas are unstable.** Factor betas and correlations come from the last
  one or two years and change over time. Scenario results assume today's betas
  hold.
- **Free option data is thin.** Yahoo is the only free option chain. Quotes
  are often stale or wide off-hours and for illiquid contracts; the app
  recomputes implied volatility from the mid, drops quotes that fail its
  liquidity filter, and says "no usable quote" instead of quoting a price.
- **Fund look-through can be old.** SEC N-PORT holdings are quarterly and one
  to three months old; Yahoo gives only the top 10. The as-of date and
  coverage are shown with the result.
- **Fundamentals are limited** to red flags found in SEC filings: late
  filings, auditor changes, restatements, going-concern language, delisting
  notices and insider sales. There is no valuation or earnings-quality
  analysis.
- **One account at a time** sees wash sales: purchases in other accounts, a
  spouse's accounts or IRAs are invisible, so every wash-sale statement is a
  lower bound.
- **Hedge analysis is USD only.** Accounts in other base currencies get no
  hedge suggestions.

## Documentation

- [docs/SETUP.md](docs/SETUP.md): IBKR Flex setup, CSV format, settings,
  environment variables, schedules.
- [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md): every provider and event
  source.
- [docs/PRIVACY.md](docs/PRIVACY.md): what is stored and what is sent.
- [docs/METHODOLOGY.md](docs/METHODOLOGY.md): how each number is computed and
  its limits.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): packages and conventions.
- [CONTRIBUTING.md](CONTRIBUTING.md): development setup and repository rules.
- [SECURITY.md](SECURITY.md): how to report a security problem.

## Licence

MIT. See [LICENSE](LICENSE).

Portfolio Reviewer is an independent project. It is not affiliated with,
endorsed by or sponsored by Interactive Brokers, Yahoo, Anthropic, OpenAI,
Google or any data provider named here. Product names are trademarks of their
owners and are used only to say what the app works with. Each LLM backend is
used under your own agreement with its vendor.
