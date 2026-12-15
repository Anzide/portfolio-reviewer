# Privacy

Portfolio Reviewer has no server of its own, no account, no analytics and no
telemetry. Everything it stores is on your machine; what it sends goes
directly from your machine to the services listed below.

## What is stored, and where

Everything lives in the settings folder (`~/.portfolio-reviewer`, or the
folder given with `pfr --home PATH <command>` or `PFR_HOME`), created readable
only by you.

| Path | Contents |
|---|---|
| `config.toml` | Settings, including the Flex token, API keys and your contact email address if you put them there. Written with owner-only permissions. Values supplied through environment variables are never written to it. |
| `pfr.sqlite` | Broker snapshots (positions, cash, NAV, account id), trades, cash transactions, prices and other fetched market data, cached provider answers, events, your theses, review runs with their facts and reports, alerts and their outcomes, and metadata of each model call (agent, backend, model, time, tokens, cost, whether the cost is an actual charge or an estimate, error), never the prompt text. Also the account type the broker reports (cash or margin, IRA, IB entity, customer type). |
| `raw/ibkr_flex/` | Every statement received from the Flex Web Service, compressed, as IBKR sent it. It contains whatever fields your Flex query includes; [SETUP.md](SETUP.md) lists the personal fields to leave unticked. |
| `imports/` | Flex XML and CSV files uploaded on the Setup page. |
| `ibkr_flex_guard.json` | The Flex lockout pause: error code, times and a short hash of the token and query id that cannot be turned back into the token. |
| `agy-workspace/` | Two agent files used by the Antigravity backend. No prompts. |
| `cache/yfinance/` | Only when Yahoo Finance is on: yfinance's own caches, the exchange time zone of each ticker it looked up and Yahoo's session cookie. Owner-only. |

Run records and their error messages can contain the broker account number
(for example in an error text from IBKR). They stay in the local database and
are shown only in the local web app. The facts a review computes, and so
everything an agent sees, use a neutral account id instead (`account-1`,
shown as "Account 1").

Deleting the settings folder removes everything the app stored.

## The local web app

`pfr serve` listens on 127.0.0.1 (port 8321) and has no login. It answers only
requests addressed to a loopback name (`localhost`, `127.0.0.1`, `[::1]`),
which also defeats DNS rebinding; requests from other sites are refused, and
every form carries a CSRF token. Pages are not cached and send no referrer to
other sites. `pfr serve --host` accepts only loopback addresses (`localhost`,
`127.0.0.1`, `::1`). To reach the app from another machine, use an SSH tunnel
to the loopback port.

## What each LLM backend is sent

Agents do not browse your files or call tools. For each agent call the app
builds a prompt and sends it to the backend you configured; the backend's
vendor processes it under the terms of your account with that vendor.

A prompt contains:

- the agent's instructions and the JSON schema of its answer;
- the fact sheet of the run: holdings by symbol with weights, exposure,
  risk, factor, scenario and hedge results, housekeeping results, events and
  the review thresholds;
- your thesis texts and conditions, for the thesis agent;
- third-party document excerpts (SEC filing exhibits) and headlines, for the
  agents that read documents;
- for the critic and the editor, the draft alerts of the other agents;
- the account label "Account 1", never the account number.

**Dollar amounts.** With "Send dollar amounts to models" off
(`llm.share_dollar_amounts = false`, the default), the fact sheet has no
market values, cash, net liquidation, profit and loss or other amounts in your
base currency, and no share or contract counts. Weights, percentages, prices,
ratios, betas and volatilities stay. Text written by code (notes, rule alerts,
evidence values) is scrubbed of currency amounts and quantities before the
critic and editor see it. Third-party documents keep their own figures (a
company's revenue, for example). With the switch on, models also see market
values, cash and profit or loss.

**Web search.** Off by default. With `llm.allow_web_search` on, the event and
holding-risk agents may search the web through their backend; the queries go
to that vendor's search service and can reveal which companies you hold. The
critic and the editor never search.

| Backend | Where the prompt goes | Local traces |
|---|---|---|
| Claude Code CLI | Anthropic, through your own `claude` login | runs in an empty temporary folder with no tools and no session saved; your `ANTHROPIC_API_KEY` is not passed to it |
| Codex CLI | OpenAI, through your own `codex` login | runs in an empty temporary folder, read-only sandbox, no session files, your Codex config ignored |
| Antigravity CLI | Google, through your own `agy` login | each conversation and its transcript folder are deleted after the call; agy keeps one small cache entry and one small file per app workspace in its own folder, neither holding prompt text |
| Anthropic API | Anthropic (`api.anthropic.com`), with your API key or `ant auth login` profile | none beyond the call metadata in the database |

Without a usable backend, or with `pfr review --no-llm`, nothing is sent to
any model.

## Hosts contacted, and with what identity

Requests go only to the hosts of the sources you have enabled
([DATA_SOURCES.md](DATA_SOURCES.md)). Each host has a rate budget, and
credentials in a URL or a header are removed from every log line and error
message.

| Host | What it receives | User-Agent |
|---|---|---|
| `ndcdyn.interactivebrokers.com` | Flex token, query id, date range | `PortfolioReviewer/<version> Python/<x.y>` |
| `www.sec.gov`, `data.sec.gov`, `efts.sec.gov` | ticker symbols, CIKs, filing ids | `portfolio-reviewer/<version> <your contact email>`, as the SEC requires |
| `www.bls.gov` | release calendar request | `portfolio-reviewer <your contact email>` (BLS refuses anonymous clients) |
| `www.federalreserve.gov`, `www.bea.gov`, `www.treasurydirect.gov` | calendar requests | `portfolio-reviewer` |
| `fred.stlouisfed.org` (or `api.stlouisfed.org` with a key) | series ids | the HTTP library's default (FRED stalls on custom agents) |
| `api.finra.org`, `cdn.cboe.com` | ticker symbols (FINRA), index file (Cboe) | `portfolio-reviewer` |
| `api.openfigi.com` | CUSIPs and ISINs of fund holdings | `portfolio-reviewer` |
| `www.ssga.com`, `www.vaneck.com` | fund symbols | `portfolio-reviewer` |
| `api.frankfurter.dev` | currency codes | `portfolio-reviewer` |
| Yahoo Finance hosts (through `yfinance`), `feeds.finance.yahoo.com` | ticker symbols | a Chrome browser's (market data: `yfinance` presents itself to Yahoo as Chrome); `portfolio-reviewer` (headline feed) |
| `news.google.com` | company names of your holdings | `portfolio-reviewer` |
| `api.tiingo.com`, `www.alphavantage.co`, `finnhub.io` | ticker symbols and your key for that service | `portfolio-reviewer` |
| LLM vendors | prompts as described above | the vendor's client |

Yahoo market data goes through the `yfinance` library, which presents itself
to Yahoo as a Chrome browser (Chrome's TLS handshake and User-Agent), because
Yahoo answers other clients with HTTP 429.

The contact email address goes only to the SEC hosts and the BLS. Leave it
empty and those sources are skipped.

Taken together, the data hosts can see which symbols you look up, but not
your quantities, values or account.

## Never sent

- The broker account number: not to models, not to data sources. The facts
  are scrubbed of anything that looks like an account number before an agent
  sees them.
- The Flex token: only to IBKR, never to a model, a log or an error message.
- API keys: each only to its own service.
- Your positions' quantities and values: never to a data source; to a model
  only if you turn on "Send dollar amounts to models".
