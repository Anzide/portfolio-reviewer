# Setup

This page covers connecting a broker, the CSV and Flex XML formats, the
settings folder, environment variables and running reviews on a schedule. The
quick start is in the [README](../README.md).

## 1. IBKR Flex Web Service

The Flex Web Service lets the app download your Activity Flex statement with a
token and a query id. It is read-only: the token can read the statements the
query includes and nothing else, and it is separate from your IBKR login.

The same steps are shown on the app's Setup page.

### 1.1 Turn on the Flex Web Service and get a token

1. Log in to the IBKR portal and open **Performance & Reports > Flex Queries**
   (or **Menu > Reporting > Flex Queries**).
2. In the **Flex Web Service Configuration** panel, click the gear icon, turn
   on **Flex Web Service Status** and save.
3. Click **Generate A New Token**. Set **Should Expire After** to 1 year and
   leave **Valid For IP Address** empty: home IP addresses change, and a
   mismatch gives error 1013.
4. Copy the token (a long string of digits) into **Settings > Broker** or the
   Setup page. Enter its expiry date in the "Token expiry date" field: IBKR
   has no way to tell the app, and an expired token gives error 1012.
5. Generating another token later replaces this one. If another program uses
   Flex with the same IBKR user, it must use the same token.

### 1.2 Create an Activity Flex Query

1. In the **Activity Flex Query** panel, click **+** and name the query, for
   example `portfolio-reviewer`. Do not use the Trade Confirmation Flex Query
   panel.
2. If you have several accounts, create one query per account.

### 1.3 Sections to tick

**Account Information, non-personal fields only.** Tick only: Account ID,
Currency, Account Type, Customer Type, Account Capabilities, IB Entity, Date
Opened, Date Funded.

Leave unticked: Name, every address field, Email, Date of Birth and anything
about beneficiaries. The app does not need them and never reads them.

The app reads the account type from these fields, Account Capabilities (cash
or margin) and Customer Type or Account Type (IRA or not), and uses it for the
margin, cash and IRA checks.
Without these fields, set the account type on the Setup page or in
**Settings > Account type** (section 4).

**Tick these with all fields (Select All):**

- Net Asset Value (NAV) in Base.
- Change in NAV, with Mode set to Realized & Unrealized.
- Cash Report, with the options Currency Breakout and Base Currency Summary.
- Open Positions, with Options Summary and Lot.
- Trades, with Options Executions, Closed Lots and Wash Sales.
- Options, Exercises, Assignments and Expirations.
- Cash Transactions, with Options Detail and every type (dividends, payment
  in lieu, withholding tax, interest, fees, deposits and withdrawals).
- Open Dividend Accruals and Change in Dividend Accruals.
- Financial Instrument Information.
- Currency Conversion Rate.
- Recommended: Corporate Actions and Transfers.

### 1.4 Delivery and general configuration

- **Delivery Configuration.** Accounts: your one account. Format: XML.
  Period: Last Business Day (the app asks for its own dates anyway).
- **General Configuration.**
  - Date Format: `yyyyMMdd` (`yyyy-MM-dd` also works).
  - Time Format: `HH:mm:ss TimeZone` (`HHmmss TimeZone` also works).
  - Date/Time Separator: `;` (semicolon).
  - Profit and Loss: Default. Include Canceled Trades: No. Include Audit
    Trail Fields: No.
  - Display Account Alias in Place of Account ID: No. Breakout by Day: No.

The parser accepts exactly these date and time formats and rejects others
with a message that names the setting to change.

### 1.5 Save and copy the Query ID

Click **Continue**, then **Create**. Back on the Flex Queries page, click the
info (i) icon next to the query and copy the Query ID into **Settings >
Broker**. Saving does not contact IBKR. Fetch a first statement with
**Sync holdings** on the Jobs page or `uv run pfr sync`.

### 1.6 Good to know

- **Timing.** IBKR prepares activity statements once a day after the close;
  they are usually ready after midnight US Eastern time. Each sync asks for
  the last `broker.ibkr_flex.lookback_days` days (default 30, at most 365)
  ending on the previous business day. Trades and cash transactions are
  merged by id, so overlapping windows are harmless. For the wash-sale and
  holding-period checks, set it to 365 for the first sync to load a year of
  trades, then set it back.
- **Lockout after failed requests.** IBKR locks out your whole IP address for
  hours after repeated failed requests (error 1025), and every retry with a
  wrong token counts toward it. The app therefore stops by itself:
  - after a configuration error (wrong or expired token, wrong query id, IP
    restriction, service turned off: errors 1010-1016 and 1020) it makes no
    further Flex request until you change the token or query id, or press
    **Allow one more try** on the Setup page;
  - after error 1017 or an unknown error code it pauses for one hour;
  - after error 1025 it pauses all Flex requests for six hours, whatever the
    settings.

  The pause is kept in `ibkr_flex_guard.json` in the settings folder, so the
  scheduler, the command line and the web app share it. The file holds no
  secret. Do not start syncs repeatedly with a wrong token.
- **Token expiry.** The token lasts at most one year. When it expires the
  sync fails with error 1012; generate a new token (1.1, step 3) and paste it
  in. Note the date when you create the token.
- **Rate limits.** IBKR allows one request per second and ten per minute per
  token; the app stays under both.
- **Raw statements.** Each statement received from IBKR is kept as received,
  compressed and readable only by you, in `raw/ibkr_flex/` in the settings
  folder.
- **Several accounts.** If one query covers several accounts, set
  `broker.ibkr_flex.account_id` to the one to review; empty means the first.

## 2. Importing a Flex XML file

Without the Flex Web Service you can download the statement by hand: run the
Activity Flex Query in the IBKR portal with Format XML, then either

- upload the file on the Setup page (the app copies it to
  `imports/flex-statement.xml` in the settings folder and sets
  `broker.kind = "ibkr_flex_file"`, so later syncs read that file), or
- import it once from the command line:

  ```sh
  uv run pfr import-flex-xml statement.xml [--account ACCOUNT_ID]
  ```

When no broker is set up yet, the command also sets `broker.kind =
"ibkr_flex_file"` and `broker.ibkr_flex.file_path` to that file, so later
reviews read it again instead of failing their sync stage. A broker that is
already set up is left as it is.

The query needs the same sections and date formats as in section 1. The
statement is end-of-day data as of the date the query covers.

## 3. CSV files

If your broker is not supported, keep two CSV files yourself: one with
positions (required) and one with trades (optional). Upload them on the Setup
page (copied to `imports/` in the settings folder) or import them once:

```sh
uv run pfr import-csv ~/portfolio/positions.csv \
  --trades ~/portfolio/trades.csv --as-of 2026-12-11
```

Without `--as-of` the command dates the snapshot today. When no broker is set
up yet, the command also sets `broker.kind = "csv"` and the file paths in
`[broker.csv]`, so later reviews read the files again instead of failing their
sync stage; a broker that is already set up is left as it is. When the files
are the broker (set by this command or on the Setup page), each sync dates the
snapshot by the positions file's last modification date.

### 3.1 Positions file

One row per holding. The header row names the columns, in any order; case
and surrounding spaces are ignored. Row numbers in error messages count the
header as row 1, as a spreadsheet does.

Required columns:

| Column | Meaning |
|---|---|
| `symbol` | Ticker, e.g. `GOOG`. For a cash row: the currency code. |
| `asset_class` | One of `stock`, `etf`, `option`, `future`, `bond`, `fund`, `crypto`, `cash`, `other`. |
| `quantity` | Signed: negative means short. Options: number of contracts. Cash rows: the balance (negative means borrowed). |
| `price` | Latest price per share or unit (per share for options, before the multiplier). May be empty for cash rows. |
| `cost_basis_price` | Average cost per share or unit; may be empty when unknown. |
| `currency` | ISO code of the price, e.g. `USD`. |

Optional columns:

| Column | Meaning |
|---|---|
| `name` | Description. |
| `multiplier` | Contract multiplier; default 100 for options, `0.01` for bonds (see below), 1 otherwise. |
| `underlying`, `expiry`, `strike`, `right` | Required for options: underlying ticker, expiry `YYYY-MM-DD`, strike, `call` or `put` (`C`/`P` also accepted). |
| `fx_rate_to_base` | Units of the base currency per one unit of `currency`. Required when `currency` differs from the base currency. |

A made-up example:

```csv
symbol,asset_class,quantity,price,cost_basis_price,currency,underlying,expiry,strike,right
GOOG,stock,40,182.50,150.00,USD,,,,
SPY,etf,25,600.00,520.00,USD,,,,
SGOV,etf,100,100.40,100.10,USD,,,,
NVDA 270115P00120000,option,2,8.40,9.10,USD,NVDA,2027-01-15,120,put
USD,cash,5000,,,USD,,,,
```

**Bonds.** Bond prices are quoted per 100 of face value, so enter the face
value as `quantity`, the quoted price as `price` and `0.01` as `multiplier`.
A bond row without a `multiplier` is read the same way (0.01) and the import
warns about it; if your price is per bond, set `multiplier` to 1. A made-up
example: 10,000 face value of a Treasury note at 99.50 is worth 9,950. In the
trades file, a bond trade without an `asset_class` takes the multiplier of the
same symbol in the positions file; a row that names `bond` as its
`asset_class` follows the same default and warning.

```csv
symbol,asset_class,quantity,price,cost_basis_price,currency,multiplier
T 4 2030,bond,10000,99.50,98.75,USD,0.01
```

Numbers may use a thousands separator (`"1,234.5"`, inside quotes). A
semicolon-delimited file, as some spreadsheet programs write it, is also read;
then commas are not accepted inside numbers.

CSV files carry no account-level data: net liquidation is positions plus
cash, and every margin field is empty. Set the account type (cash or margin,
IRA or not) on the Setup page or in **Settings > Account type**
(`account.capability`, `account.is_ira`);
otherwise the checks that depend on it report "not evaluated".

### 3.2 Trades file

Required columns: `date` (`YYYY-MM-DD`, or with a time and its UTC offset,
`2026-12-01T10:30:00-05:00`), `symbol`, `side` (`buy` or `sell`), `quantity`
(positive), `price`, `commission` (the amount paid; stored as a cost whatever
sign is written), `currency`.

Optional: `trade_id` (when missing, a stable id is derived from the row),
`asset_class` (default: the class of the same symbol in the positions file,
else `stock`), `multiplier`, `underlying`, `expiry`, `strike`, `right`,
`fx_rate_to_base`.

```csv
date,symbol,side,quantity,price,commission,currency
2026-11-03,GOOG,buy,10,175.20,1.00,USD
2026-11-20,SPY,sell,5,605.10,1.00,USD
```

## 4. The settings folder

Everything lives in one folder: `~/.portfolio-reviewer` by default, or the
folder given with `--home PATH` (before or after the command name, as in
`pfr --home PATH status` or `pfr status --home PATH`) or `PFR_HOME`. It is
created readable only by you.

| Path | What it holds |
|---|---|
| `config.toml` | All settings, written readable only by you because it can hold the Flex token and API keys. |
| `pfr.sqlite` | The database: snapshots, trades, cash transactions, prices, cached provider answers, events, theses, runs, facts, alerts, outcomes and LLM call metadata. |
| `ibkr_flex_guard.json` | The Flex lockout pause (no secret). |
| `raw/ibkr_flex/` | Statements received from the Flex Web Service, compressed. |
| `imports/` | Flex XML and CSV files uploaded on the Setup page. |
| `agy-workspace/` | Working folder of the Antigravity backend: two agent files that switch off its tools. |
| `cache/yfinance/` | Only when Yahoo Finance is on: `yfinance`'s own caches (the exchange time zone of each ticker it looked up and Yahoo's session cookie), readable only by you. |

Most settings can be changed on the Settings page. `config.toml` is plain
TOML; `pfr init` writes it with every default. Sections:

| Section | Notable keys |
|---|---|
| `[general]` | `language` (`en` or `zh`), `base_currency`, `contact_email` |
| `[broker]` | `kind` (`none`, `ibkr_flex`, `ibkr_flex_file`, `csv`); `[broker.ibkr_flex]` `token`, `query_id`, `account_id`, `lookback_days`, `token_expires`, `file_path`; `[broker.csv]` `positions_path`, `trades_path`, `account_id` |
| `[marketdata]` | `yahoo_consent`, `history_years` (default 20), `[marketdata.api_keys]` (`tiingo`, `alphavantage`, `finnhub`, `fred`, `openfigi`), `[marketdata.asset_class_overrides]` |
| `[events]` | `news_feeds_consent` |
| `[account]` | `capability` (`unknown`, `cash`, `margin`), `is_ira` (`unknown`, `yes`, `no`): the account type, used only where the broker data leaves it unknown |
| `[llm]` | `chain`, `share_dollar_amounts`, `critic_prefers_other_vendor`, `allow_web_search`, `max_parallel_per_backend`, `timeout_s`; `[llm.backends.<name>]` `enabled`, `model`, `effort`, `api_key`, `command`; `[llm.agents.<role>]` `chain`, `model`, `effort` |
| `[tax]` | `profile`: `us_taxable`, `us_ira`, `non_us` or `off` |
| `[hedging]` | `enabled`, `max_cost_pct_nav_per_year`, `min_hedge_effectiveness`, `sizing_tolerance`, `allow_options`, `allow_short_etf` |
| `[review]` | `benchmark`, `events_ahead_days`, `events_back_days`, `max_findings_in_summary`, concentration, cluster, idle-cash and margin thresholds |
| `[schedule]` | `enabled`, `daily_at`, `weekly_on` |

The review thresholds are judgment calls, not standards; the Settings page
marks them as such. A few settings can be changed in `config.toml` only:

- per-agent overrides (`[llm.agents.<role>]`);
- `[llm.backends.<name>]` `command`, the path of a CLI backend's executable
  when it is not on your `PATH` (empty means look it up on `PATH`);
- the broker file paths `broker.ibkr_flex.file_path`,
  `broker.csv.positions_path` and `broker.csv.trades_path`. An upload on the
  Setup page stores the file in `imports/` and points the broker at it;
  `pfr import-csv` and `pfr import-flex-xml` set them only while no broker is
  set up.

The Settings page shows the command and the file paths but does not change
them.

An agent's `model` applies only to the first backend of its chain; a backend
reached by fail-over uses its own `[llm.backends.<name>]` model. Its `effort`
applies to the first backend, and to later ones only where the value is valid
for them.

An empty `model` means the backend's own default; for `claude_code` and
`anthropic_api` that is the mid-tier model (Sonnet), because a review reads
several large fact sheets and the top model costs several times more.
`history_years` sets how far back daily prices are loaded (prices already
stored are kept); with fewer than ten years the scenarios lose their ten-year
factor covariance, and crisis replays that start before the window are left
out (the oldest starts in October 2007).

Settings saved on the Settings page take effect from the next job without
restarting `pfr serve`; a job already running finishes with the settings it
started with. A `config.toml` that is not valid TOML or holds an invalid value
stops every command with a short message that names the file and the field
(never its value) and exit status 1.

## 5. Environment variables

| Variable | Effect |
|---|---|
| `PFR_HOME` | The settings folder (overridden by `--home`). |
| `PFR_IBKR_FLEX_TOKEN` | The Flex token, instead of `config.toml`. |
| `PFR_IBKR_FLEX_QUERY_ID` | The Flex query id. |
| `ANTHROPIC_API_KEY` | The key of the Anthropic API backend. |

A value from the environment wins over `config.toml` and is never written back
to it; the Settings page shows "set by environment variable". The Claude Code
backend does not pass `ANTHROPIC_API_KEY` to the `claude` command, so a key in
your shell never replaces your subscription login there.

## 6. Running on a schedule

**With the server.** While `pfr serve` runs, its scheduler starts the daily
check every day at `schedule.daily_at` (default 07:30 local time) and the
weekly review on `schedule.weekly_on` (default Saturday) at the same time; the
weekly review counts as that day's daily check. A run missed while the server
was stopped starts when it comes back. Until setup is complete (no broker is
ready and no snapshot has been imported) the scheduler starts nothing. A
scheduled run that fails is retried at most once an hour, and the server log
gets one line saying why. Schedule changes saved on the
Settings page apply at once, without restarting `pfr serve`: if the new time
has already passed today and no review has started since, the review starts
right away. Every review also scores the alerts whose horizon has
passed, as its last stage; you can start scoring on its own from the Jobs
page (**Score past alerts**) or with `pfr score`.

**Without the server.** Use cron, launchd or another scheduler with the
command line, and set `schedule.enabled = false` if you also run `pfr serve`,
so the two do not both start reviews. A crontab example (replace the folder):

```cron
# Daily check on weekdays, after IBKR has prepared the previous day's statement
30 7 * * 1-5  cd /path/to/portfolio-reviewer && uv run pfr review --daily
# Weekly review on Saturday
30 7 * * 6    cd /path/to/portfolio-reviewer && uv run pfr review --weekly
```

`pfr review` exits with status 1 when the review could not run at all (for
example the broker sync failed and no earlier snapshot exists). A review in
which some stage failed still finishes, is marked partial, and lists the
problems.
