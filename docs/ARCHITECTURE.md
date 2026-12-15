# Architecture

Portfolio Reviewer reviews the portfolio you already hold. It runs on your own
machine, reads your broker in read-only mode, computes every number with
ordinary code, and uses LLM agents only to read those numbers and the fetched
documents and say what matters.

## Principles

1. **Numbers come from code.** Exposure, correlation, betas, scenario losses,
   option values, hedge sizes and rule checks are deterministic Python. An
   agent may cite a number; it may not produce one.
2. **Every claim cites evidence.** A finding points at a path in the run's
   facts JSON, at a fetched document or at an event. A validator resolves the
   references and flags numbers in the text that it cannot find in what the
   agent was shown.
3. **Claims are scorable.** Where possible a finding carries a verification
   condition and a horizon, written when the finding is created. After the
   horizon passes, code decides whether the claim held. Nothing is judged from
   memory.
4. **Read-only.** There is no code path that can place, change or cancel an
   order.
5. **Local-first.** Positions, prices, settings and results stay in one folder
   on the user's machine. What leaves it: requests to the data sources the
   user has enabled (symbols and identifiers, plus the contact address that
   SEC EDGAR and the BLS require), the broker request itself, and what an
   agent is shown. The user chooses which LLM backend sees the facts and
   whether dollar amounts are included. The broker account number never
   leaves.
6. **Weak data is labelled, never guessed around.** Missing, partial, stale and
   estimated data carry flags from the provider to the screen. A facts section
   that cannot be computed is `None` with a reason; the other sections still
   run.

## Layers

```
brokers/ ───┐
marketdata/ ├─> store/ ──> review.facts ──> review.rules ──┐
events/ ────┘      │         (analytics/,                   ├─> agents/ ──> store/ ──> web/, cli
                   │          thesis/, findings/)           │
                   └──────────── findings.scoring <─────────┘
                       engine.py runs the stages; jobs.py runs the engine in the background
```

| Package | Responsibility |
|---|---|
| `models.py` | Domain models: `Instrument`, `Position`, `Trade`, `CashTransaction`, `AccountSummary`, `AccountTraits` (cash or margin, IRA, as the broker reports them), `PortfolioSnapshot`, `BrokerStatement`. |
| `config.py` | User settings (`config.toml` in `PFR_HOME`, written owner-only), environment overrides for secrets (`PFR_IBKR_FLEX_TOKEN`, `PFR_IBKR_FLEX_QUERY_ID`, `ANTHROPIC_API_KEY`). A file that is not valid TOML or not a valid config raises `ConfigError`, which names the file and the fields without their values. |
| `net.py` | The single HTTP client: per-host rate budget, User-Agent, retries, circuit breaker, secret redaction. |
| `sec_common.py` | The shared SEC EDGAR client: contact-address User-Agent, one rate budget for all SEC hosts, caching of immutable filings. |
| `i18n.py` | English / Chinese text for messages written by code. |
| `store/` | SQLite. The only module that touches the database. Rich objects are stored as JSON next to the columns used for filtering; schema changes are new entries in `MIGRATIONS`. |
| `brokers/` | Read-only broker adapters (`BrokerAdapter.fetch() -> BrokerStatement`): IBKR Flex Web Service (with a persisted lockout guard and an archive of raw statements), Flex XML file, CSV import. `make_adapter(config, http)` picks one. |
| `marketdata/` | Provider capability protocols, the provider registry (`registry.PROVIDER_FACTORIES`, ranked per capability) and the `MarketData` service: prices, corporate actions, classification, fund holdings, option chains, FX, rates. It never raises for a provider failure: it serves what the store has and records the failure. |
| `events/` | Event sources (SEC EDGAR, earnings, distributions, macro calendar, stress signals, headlines, option expiries; `default_sources`, described by `SOURCE_CATALOGUE`) and the `EventService` that merges them into normalized, de-duplicated `Event` rows. Every reader of stored events goes through `events.service.visible_view` (or `visible_event`), so rows from a source whose consent switch is now off reach neither the facts, the agents nor the pages. |
| `analytics/` | Pure functions: returns, exposure, risk (covariance, clusters, contributions), factor betas, scenarios, option pricing, hedge candidates, and the housekeeping checks (`analytics/housekeeping/`, a registry of rule checks). |
| `thesis/` | Thesis records, rule checks of their quantitative invalidation conditions, and the service that creates and edits them. |
| `findings/` | The `Finding` model, verification specs, retrospective scoring and the scorecard. |
| `review/` | One review run: the facts contract (`review.models`: `ReviewFacts`, `ReviewReport`, `EngineStatus`), facts assembly (`review.facts`: gathers market inputs and runs every analytics section independently) and findings made by code (`review.rules`). |
| `llm/` | One `LLMBackend` protocol, four backends (Claude Code CLI, Codex CLI, Antigravity CLI, Anthropic API), schema handling, validation, retry and fail-over (`LLMService`). |
| `agents/` | Agent roles, prompts, the fact sheet (citable lines and money redaction), the evidence validator and the review pipeline. |
| `engine.py` | Orchestration: `Engine(home)` owns the config and the store of one data folder, builds the services on first use, and runs jobs: sync, review (daily, weekly, manual) and scoring. |
| `jobs.py` | `JobManager`: one background job at a time with visible stage progress, and the scheduler for the daily and weekly reviews while the server is up. |
| `web/` | Local web UI (FastAPI, server-rendered Jinja templates, locale JSON files per area). |
| `cli.py` | `pfr` command line: `init`, `status`, `sync`, `review`, `score`, `serve`, `import-csv`, `import-flex-xml`. A `ConfigError` is printed as a short message with exit code 1, without a traceback. |

## Engine and jobs

`Engine.run_job(kind, progress)` runs one job synchronously and reports each
stage as `(name, status, message)`. The web app runs it on a background
thread through `JobManager` (single flight: starting a job while one runs
returns the running one); the CLI calls it directly. Settings saved through
`Engine.save_config` take effect from the next job without a restart; a job
already running finishes with the settings it started with.

While a run is in progress it records the process that owns it
(`Run.stats["owner_pid"]`). A new `Engine` marks runs whose process is gone,
or that are older than 12 hours, as failed with "interrupted", so a stopped
server leaves no run "running". The setup to-do list warns 30 days before the
IBKR Flex token expires and again once it has expired.

A review runs these stages, with stable ids:

1. `sync`: fetch a statement from the broker and store it. A failed sync does
   not stop the review when an earlier snapshot exists; the run, its facts and
   its report say which snapshot was used.
2. `classification`: classification and fund holdings of the held symbols.
3. `prices`: daily bars over the windows the analytics need, option chains,
   corporate actions and the risk-free rate.
4. `events`: refresh every event source. A failing source never stops the
   review.
5. `analytics`: `review.facts.build_facts` computes the facts sections
   (portfolio, exposure, risk, factors, scenarios, hedging, housekeeping,
   events, theses, scorecard). A section that fails is `None` and
   `section_errors` says why. The broker account number is replaced with a
   neutral id before any analytics sees the data.
6. `rules`: `review.rules.rule_findings` turns the facts into findings with
   `agent="rules"`.
7. `agents`: `agents.pipeline.run_agents`. Without a usable backend, with
   `--no-llm`, or for a daily review with nothing new, the report is written
   by code from the rule findings. A daily review measures "new" from the
   time the previous review finished, since events stored during that review
   were already in its facts.
8. `save`: resolve evidence, store the facts, findings, report and thesis
   checks. An alert the user acknowledged or dismissed keeps that status in
   later runs (same `dedupe_key`) unless its severity rises. Then
   `Store.supersede_older(run_id, agents)` marks the open alerts of earlier
   runs that this run replaces as superseded: the same issue raised again
   (same non-empty `dedupe_key`), and everything reported before by the rule
   checks or by an agent that ran again. Hedge alerts are replaced only when
   raised again, because they are not repeated during their cooldown.
9. `scoring`: score the alerts whose horizon has passed (the scoring job
   below, shown as one stage). It runs only when something is due, after the
   review is saved, and a failure here never fails the review.

The run is marked `ok`, `partial` (some stage failed or a section is missing;
`Run.stage_errors` says which) or `failed`. The scoring job loads prices for
due findings and calls `findings.scoring.score_due`.

The scheduler (`jobs.due_job`) starts the weekly review on the configured
weekday and the daily review on other days once `schedule.daily_at` has
passed, and catches up on start when a run was missed. It runs only while
`pfr serve` is up, and it starts nothing until setup is complete: while
`Engine.status()` says the broker is not ready and no snapshot exists, no
review is started. A failed scheduled run is retried at most once an hour
instead of using up the day's slot, and the failure is logged in one line
without a traceback. The scheduler starts no separate scoring job, since every
review scores what is due as its last stage. A schedule changed on the
Settings page restarts the scheduler (`JobManager.restart_scheduler`), so it
applies at once.

## Web

`web.app.create_app()` is what `pfr serve` runs. Page modules live in
`web/routes/` (`shell`: setup, settings, jobs; `portfolio`: review, holdings,
housekeeping, risk, hedges; `activity`: events, theses, alerts, scorecard,
runs) and are registered in `web/routes/__init__.py`, whose docstring explains
how to add one. Templates are in `web/templates/<area>/`, text in
`web/locales/<area>.<lang>.json`, and styles in `web/static/app.css` (shared)
and `web/static/<area>.css`, which `templates/base.html` loads for every area
it names.

`web/security.py` keeps the server local: the `Host` header must be a loopback
name, every request (`GET` included) whose `Sec-Fetch-Site` is `cross-site` or
`same-site` is refused, unsafe requests also need a CSRF token and a
same-origin `Origin`/`Referer`, and responses carry a strict content security
policy and no caching. In text an agent wrote, a link stays clickable only
when it points at a document the app itself fetched for the run (an event or
exhibit URL in its facts, `agents.validate.fetched_document_urls`); any other
address is shown as plain text (`web/render.py`). Pages
read the latest stored run. They format, select and scale its stored results
(for example a share of net liquidation shown in money, or the worst of the
stored scenarios), and compute no analytics.

## Conventions

* **Types.** Money and quantities are `float`; compare with a tolerance.
  Models derive from `portfolio_reviewer.models.Model` (pydantic, unknown
  fields rejected). Anything that ends up in facts must serialize with
  `model_dump(mode="json")` and contain no `NaN` or infinity (use `None`).
* **Signs.** Quantity is signed (long positive). Market value is signed and
  includes the contract multiplier.
* **Symbols.** Upper-case. `Instrument.key` identifies a holding;
  `Instrument.market_symbol` is what market data is looked up by (the
  underlying for options).
* **Prices.** `close` is split-adjusted, `adj_close` is split- and
  dividend-adjusted. Returns are simple returns of `adj_close`. Prices are
  never forward-filled before computing returns.
* **Weights.** Exposure divided by net liquidation, signed. Option exposure is
  delta-adjusted notional.
* **Annualization.** Daily volatility times √252.
* **Time.** Calendar dates are exchange-local. Timestamps are UTC and
  timezone-aware. Analytics take an explicit `as_of` date and never call
  "today" themselves, so a run can be reproduced.
* **Analytics are pure.** They take models, frames and parameters and return
  result models. They do not read the store, the network or the clock.
  Thresholds are parameters with documented defaults.
* **Data quality travels with the data.** Results carry `notes` / flags that
  say what was missing or estimated and how much of the portfolio it affects.
* **User-facing text written by code** exists in English and Chinese through
  `i18n.tr` (Python) or the locale JSON files (web). Code comments and
  identifiers are English.
* **Secrets** (broker token, API keys) are read from config or environment,
  passed to `net.Http` as secrets so they are redacted, and never logged.
* **Privacy in facts.** The facts never contain the broker account number;
  the fact sheet shown to agents drops money amounts and quantities unless
  `llm.share_dollar_amounts` is on.

## Findings

Every agent and every rule check outputs `findings.models.Finding`:

* `kind`, `severity` (`info`, `watch`, `warning`, `critical`), `title`, `body`
  (a few sentences of Markdown);
* `evidence`: references into the facts JSON (`kind=fact`, `ref` is a
  canonical fact path such as `portfolio.positions[NVDA].weight`), to fetched
  documents (`kind=document`, `ref` is a URL) or to events (`kind=event`,
  `ref` is an event id);
* `verification`: optional `VerificationSpec`
  (`metric(subject[, benchmark]) comparator threshold` over `horizon_days`);
* `dedupe_key`: stable across runs for the same ongoing issue;
* `status`: open, acknowledged, dismissed, superseded (a later run replaced
  it), or dropped by the critic (kept for the scorecard, never
  shown as an alert). A superseded alert keeps its verification condition and
  is still scored. The Alerts page lists open alerts by default, which is
  the current view; superseded alerts are a filter of their own.

The scoring job evaluates due specs against stored prices and events and
writes a `FindingOutcome` (hit / miss / inconclusive). The scorecard
aggregates outcomes by agent, kind and severity; its calibration note is given
to the specialists and the critic in the next review.

## LLM backends

Agents do not call tools. The app fetches the evidence, builds a prompt and a
JSON schema, and asks a backend for one object. The service validates the
object itself, retries once with the validation errors, then fails over along
the agent's backend chain (`llm.chain`, or `llm.agents.<role>.chain`). The CLI
backends run with no tools and the user's CLI configuration ignored. Claude
Code and Codex run in an empty temporary working directory; Antigravity runs
in `agy-workspace/` in the data folder, which holds only the two app-owned
agent files that switch off its tools; web search is available only to roles allowed to
search and only when `llm.allow_web_search` is on. The critic prefers a
backend from a different vendor than the author of the finding it reviews.
Every attempt is logged as metadata (`LLMCallRecord`), never with the prompt
text. `cost_basis` says whether `cost_usd` is an `actual` charge, an
`estimate` (a list-price figure for a call on a subscription) or `none`; the
web shows estimates with an "est." pill and keeps them out of cost
totals.

A backend's status is checked on first use and cached;
`Engine.llm_status(refresh=True)`, the "Check again" action on the Setup and
Settings pages, re-checks every backend at once. Per-agent overrides
(`[llm.agents.<role>]`): `model` goes only to the first backend of that
agent's chain, and a backend reached by fail-over uses its own
`[llm.backends.<name>]` model, because model names are backend-specific.
`effort` goes to the first backend, and to later ones only where the value is
valid for them (`none`, for example, is accepted by Antigravity only).

## Testing

* Default tests use no network and no real CLI. Tests that do are marked
  `@pytest.mark.live` and are excluded unless selected. `yfinance` bypasses
  `net.Http`, so `tests/conftest.py` blocks its network entry points in every
  default test.
* Fixtures are synthetic. Fetched third-party data is never committed.
