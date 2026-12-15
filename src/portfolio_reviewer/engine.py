"""Orchestration: sync data, build facts, run rules, run agents, store the run.

``Engine(home)`` is the one object the web app, the scheduler and the command
line work through. It owns the configuration and the store of one data folder
and builds the services (broker adapter, market data, events, LLM) on first
use, so tests can inject fakes for any of them.

A review job (``run_job``) runs these stages, reported through ``progress``
with stable ids: ``sync``, ``classification``, ``prices``, ``events``,
``analytics``, ``rules``, ``agents``, ``save`` (and ``scoring`` for the
scoring job). The rules:

* a failed sync does not stop a review when an earlier snapshot exists; the
  run, its facts and its report say which snapshot was used;
* with no broker set up and an imported snapshot (``pfr import-csv`` /
  ``import-flex-xml``) the sync stage is skipped ("using the imported snapshot
  of DATE") and that snapshot is reviewed;
* stored events reach the facts only through ``events.service.visible_view``
  (no retired projections, nothing from a consent-gated source that is off);
* a snapshot whose net liquidation is zero or negative gets a facts note and a
  report line saying why the sections built on weights are missing;
* market data and event sources never stop a review: failed market-data
  requests (what, which provider, the provider's reason, secrets redacted)
  are named in the stage message and the facts' data notes, one line per kind
  of failure, and the stored data is used; requests no provider could take
  because Yahoo Finance's terms are not acknowledged are summed up in one
  line that names the fix (in full once per run);
* event sources are asked for a wider window than the review shows, so the
  next earnings and ex-dividend dates of every holding are known
  (``ReviewFacts.events.next_dates``);
* each facts section is computed independently (``review.facts``);
* when no model runs, the report is written by code from the rule findings
  (``agents.pipeline.fallback_report``) and says why: models switched off
  (``disabled``), a daily run with nothing new (``nothing_new``) or no usable
  backend (``no_backend``);
* the report says how many hedge suggestions are held back by the cool-down;
* the run is marked ``ok``, ``partial`` (some stage failed or a section is
  missing; ``Run.stage_errors`` says which) or ``failed``; the classification
  and prices stages count as failed when most of their requests failed;
* a daily run calls the models only for material that is new since the
  previous review finished (events stored during that review were in its
  facts already);
* an alert the user acknowledged or dismissed keeps that status in later runs
  (same ``dedupe_key``) unless its severity rises (``carry_user_status``);
* after a review's findings are saved, the open alerts of earlier runs that
  this run replaces are marked superseded (``Store.supersede_older``): the
  same issue reported again, and everything an agent that ran again (or the
  rule checks) reported before; so the open list is the current view, not a
  pile of every run's copies; superseded rows are still scored;
* the run's stats keep the agent drafts the validator refused or merged
  (``stats["rejected"]``: agent, title, reason in the run language);
* for the scheduler, a failed run counts as started for ``FAILED_RUN_RETRY``
  only (``last_run_started``), so a failing scheduled review is retried hourly;
* while a run is in progress it records the process that owns it
  (``Run.stats["owner_pid"]``); a new engine marks runs whose process is gone
  as failed ("interrupted"), so a stopped server leaves no run "running";
* the setup to-do list warns when the IBKR Flex token expires within
  ``TOKEN_WARNING_DAYS`` days or has expired;
* settings saved through ``save_config`` (the settings page) replace the
  config and every service built from it: the next job uses the new language,
  broker and sources without a restart, and a job already running finishes
  with the settings it started with.

The engine has no code path that can place, change or cancel an order.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import threading
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from .agents.factsheet import facts_data
from .agents.pipeline import (
    THESIS_AGENT,
    FallbackReason,
    PipelineResult,
    fallback_report,
    order_by_severity,
    run_agents,
)
from .agents.roles import new_material
from .agents.validate import RULES_AGENT
from .brokers import BrokerAdapter, BrokerError, make_adapter
from .config import Config, default_home
from .events import source_status
from .events.models import Event
from .events.service import EventService, visible_view
from .findings.models import (
    PORTFOLIO_SUBJECT,
    EvidenceKind,
    Finding,
    FindingKind,
    FindingStatus,
)
from .findings.scoring import score_due
from .i18n import Text, agent_label, tr
from .jobs import JobKind, Progress, StageStatus
from .marketdata.base import Flag
from .marketdata.service import FailureSummary, MarketData, last_settled_session
from .net import Http, redact
from .review.facts import (
    NEXT_DATE_TYPES,
    FactsContext,
    FactsParams,
    MarketInputs,
    build_facts,
    held_market_symbols,
    load_classification,
    load_prices,
    next_event_dates,
)
from .review.models import EngineStatus, ReviewFacts, ReviewReport, SyncReport
from .review.rules import resolve, rule_findings
from .store.db import Run, RunKind, RunStatus, Store
from .thesis.models import ThesisCheck

log = logging.getLogger(__name__)

NEW_YORK = ZoneInfo("America/New_York")
REVIEW_KINDS: tuple[str, ...] = ("daily", "weekly", "manual")
# ThesisCheck.checked_by values written by the app itself on every run.
AUTOMATIC_THESIS_CHECKERS: frozenset[str] = frozenset({RULES_AGENT, THESIS_AGENT})
_UNSET: Any = object()
# Run.stats key naming the process that owns a run while it is in progress.
OWNER_PID = "owner_pid"
# A run in progress with no owner recorded or whose owner cannot be checked
# counts as interrupted after this long.
UNOWNED_RUN_TIMEOUT = timedelta(hours=1)
# No run takes this long: one still "running" after it is stuck whatever its
# owner (a process id can be reused by an unrelated process).
MAX_RUN_AGE = timedelta(hours=12)
# The scheduler retries a failed scheduled run once this long has passed.
FAILED_RUN_RETRY = timedelta(hours=1)
# The setup to-do list warns this many days before the Flex token expires.
TOKEN_WARNING_DAYS = 30
# Notice shown once per run with its fix: requests waited for Yahoo's terms.
YAHOO_TERMS_NOTICE = "yahoo_terms"

MESSAGES: dict[str, Text] = {
    # setup steps
    "todo.broker": {
        "en": "Choose a broker on the setup page: IBKR Flex Web Service, a Flex XML file or "
        "CSV files.",
        "zh": "在设置页面选择券商：IBKR Flex Web Service、Flex XML 文件或 CSV 文件。",
    },
    "todo.broker_incomplete": {
        "en": "Finish the broker settings: {what}.",
        "zh": "请补全券商设置：{what}。",
    },
    "todo.flex_token": {"en": "the Flex token and Query ID", "zh": "Flex token 和 Query ID"},
    "todo.flex_file": {"en": "a readable Flex XML file", "zh": "可读取的 Flex XML 文件"},
    "todo.csv_file": {"en": "a readable positions CSV file", "zh": "可读取的持仓 CSV 文件"},
    "todo.yahoo": {
        "en": "Acknowledge the Yahoo Finance terms on the setup page; prices, classification "
        "and option chains come from it until you add other sources.",
        "zh": "在设置页面确认 Yahoo Finance 的使用条款；"
        "在添加其他数据源之前，价格、分类和期权链都来自它。",
    },
    "todo.contact": {
        "en": "Enter a contact email address. It is sent to sec.gov and bls.gov, which ask "
        "automated clients for one; without it, SEC filings and BLS release dates are skipped.",
        "zh": "填写联系邮箱。它会发给 sec.gov 和 bls.gov，"
        "这两个网站要求自动化程序提供联系方式；不填写时会跳过 SEC 文件和 BLS 发布日期。",
    },
    "todo.token_expiring": {
        "en": "Your IBKR Flex token expires on {date}, in {days} days. Generate a new token in "
        "the IBKR portal and enter it with its expiry date on the settings page; an expired "
        "token stops the broker sync (error 1012).",
        "zh": "IBKR Flex token 将于 {date} 到期，还有 {days} 天。请在 IBKR 网页端生成新的 token，"
        "并在设置页面填入新 token 和它的到期日；token 过期后券商同步会失败（错误 1012）。",
    },
    "todo.token_today": {
        "en": "Your IBKR Flex token expires on {date}, today. Generate a new token in the IBKR "
        "portal and enter it with its expiry date on the settings page; an expired token stops "
        "the broker sync (error 1012).",
        "zh": "IBKR Flex token 将于 {date} 到期，就是今天。请在 IBKR 网页端生成新的 token，"
        "并在设置页面填入新 token 和它的到期日；token 过期后券商同步会失败（错误 1012）。",
    },
    "todo.token_expired": {
        "en": "Your IBKR Flex token expired on {date}. Generate a new token in the IBKR portal "
        "and enter it with its expiry date on the settings page; until then the broker sync "
        "fails (error 1012) and reviews use the last snapshot.",
        "zh": "IBKR Flex token 已于 {date} 到期。请在 IBKR 网页端生成新的 token，"
        "并在设置页面填入新 token 和它的到期日；在此之前券商同步会失败（错误 1012），"
        "复盘使用最近一次的快照。",
    },
    "todo.llm": {
        "en": "Optional: no LLM backend is usable yet. Reviews still run and the report is "
        "written by code from the rule checks; sign in to Claude Code, Codex or Antigravity, "
        "or add an Anthropic API key, for agent reviews.",
        "zh": "可选：目前没有可用的模型后端。复盘仍会运行，报告由代码根据规则检查生成；"
        "如需 agent 参与复盘，请登录 Claude Code、Codex 或 Antigravity，或填写 Anthropic API key。",
    },
    # broker notes (status and setup pages)
    "note.no_margin": {
        "en": "{broker} carries no margin figures (excess liquidity, maintenance margin, SMA, "
        "look-ahead values). The margin checks are therefore reported as not evaluated; the app "
        "does not estimate them. Only the broker's live APIs (TWS, Client Portal) supply them.",
        "zh": "{broker}不包含保证金数据（超额流动性、维持保证金、SMA、look-ahead 数值），"
        "因此保证金相关的规则检查显示为未评估，本应用不做估算。"
        "这些数据只能从券商的实时接口（TWS、Client Portal）获得。",
    },
    "broker.flex": {"en": "An IBKR Flex statement", "zh": "IBKR Flex 报表"},
    "broker.csv": {"en": "A CSV positions file", "zh": "CSV 持仓文件"},
    # stages
    "sync.running": {"en": "Reading the broker", "zh": "正在读取券商数据"},
    "sync.ok": {
        "en": "{positions} positions as of {date}, {trades} new trades",
        "zh": "{date} 的 {positions} 个持仓，新增 {trades} 笔交易",
    },
    "sync.failed_using": {
        "en": "Broker sync failed: {error} This review uses the earlier snapshot of {date}.",
        "zh": "券商同步失败：{error} 本次复盘使用 {date} 的早先快照。",
    },
    "sync.imported": {
        "en": "No broker is set up; using the imported snapshot of {date}",
        "zh": "未设置券商；使用导入的 {date} 快照",
    },
    "sync.no_snapshot": {
        "en": "Broker sync failed and there is no earlier snapshot to review: {error}",
        "zh": "券商同步失败，且没有可供复盘的早先快照：{error}",
    },
    "classification.running": {"en": "Classifying holdings", "zh": "正在对持仓分类"},
    "classification.ok": {
        "en": "{n} symbols, {funds} fund holdings lists",
        "zh": "{n} 个标的，{funds} 份基金持仓明细",
    },
    "prices.running": {"en": "Loading prices and option chains", "zh": "正在加载价格和期权链"},
    "prices.ok": {
        "en": "{n} price series, {chains} option chains",
        "zh": "{n} 个价格序列，{chains} 个期权链",
    },
    "failures.requests": {
        "en": "{n} requests failed: {details}",
        "zh": "{n} 个请求失败：{details}",
    },
    "failures.requests_one": {"en": "1 request failed: {details}", "zh": "1 个请求失败：{details}"},
    "failures.yahoo_terms": {
        "en": "Yahoo Finance is off until you acknowledge its terms: run "
        "`pfr init --accept-yahoo-terms` or use the setup page",
        "zh": "Yahoo Finance 未启用：请运行 `pfr init --accept-yahoo-terms`，"
        "或在设置页面确认其使用条款",
    },
    "failures.yahoo_off": {
        "en": "Yahoo Finance is off (terms not acknowledged)",
        "zh": "Yahoo Finance 未启用（尚未确认使用条款）",
    },
    "failures.more": {
        "en": "and {n} more (listed in the data notes)",
        "zh": "另有 {n} 个（见数据说明）",
    },
    "list_sep": {"en": "; ", "zh": "；"},
    "run.interrupted": {
        "en": "Interrupted: the app stopped before this job finished.",
        "zh": "已中断：应用在这项任务完成前停止了。",
    },
    "events.running": {"en": "Refreshing events", "zh": "正在更新事件"},
    "events.ok": {
        "en": "{new} new, {updated} updated events",
        "zh": "新增 {new} 个事件，更新 {updated} 个",
    },
    "events.partly": {
        "en": "{new} new, {updated} updated events; failed sources: {sources}",
        "zh": "新增 {new} 个事件，更新 {updated} 个；失败的来源：{sources}",
    },
    "events.source": {"en": "{name} ({detail})", "zh": "{name}（{detail}）"},
    "events.failed": {
        "en": "The event refresh failed ({kind}); stored events are used.",
        "zh": "事件更新失败（{kind}），使用已存的事件。",
    },
    "analytics.running": {"en": "Computing the facts", "zh": "正在计算各项数据"},
    "analytics.ok": {"en": "All sections computed", "zh": "所有部分均已计算"},
    "analytics.gaps": {
        "en": "Computed; missing sections: {sections}",
        "zh": "已计算；缺失的部分：{sections}",
    },
    "rules.running": {"en": "Running the rule checks", "zh": "正在运行规则检查"},
    "rules.ok": {"en": "{n} alerts", "zh": "{n} 条提醒"},
    "rules.ok_one": {"en": "1 alert", "zh": "1 条提醒"},
    "rules.cooldown": {
        "en": "{n} alerts; {k} hedge suggestions in their cool-down period",
        "zh": "{n} 条提醒；{k} 条对冲方案处于冷却期",
    },
    "rules.cooldown_one": {
        "en": "1 alert; {k} hedge suggestions in their cool-down period",
        "zh": "1 条提醒；{k} 条对冲方案处于冷却期",
    },
    "agents.running": {"en": "Running the agents", "zh": "正在运行 agent"},
    "agents.llm": {
        "en": "{n} alerts; backends used: {backends}",
        "zh": "{n} 条提醒；使用的模型后端：{backends}",
    },
    "agents.llm_one": {
        "en": "1 alert; backends used: {backends}",
        "zh": "1 条提醒；使用的模型后端：{backends}",
    },
    "agents.code": {
        "en": "{n} alerts; report written by code",
        "zh": "{n} 条提醒；报告由代码生成",
    },
    "agents.code_one": {
        "en": "1 alert; report written by code",
        "zh": "1 条提醒；报告由代码生成",
    },
    "agents.disabled": {
        "en": "Model use is turned off for this run; report written by code",
        "zh": "本次复盘关闭了模型；报告由代码生成",
    },
    "agents.no_backend": {
        "en": "{n} alerts; no LLM backend is usable, report written by code",
        "zh": "{n} 条提醒；没有可用的模型后端，报告由代码生成",
    },
    "agents.no_backend_one": {
        "en": "1 alert; no LLM backend is usable, report written by code",
        "zh": "1 条提醒；没有可用的模型后端，报告由代码生成",
    },
    "agents.nothing_new": {
        "en": "Nothing new since the last review; no agent was run",
        "zh": "自上次复盘以来没有新情况，未运行 agent",
    },
    "agents.failed": {
        "en": "The agents failed ({kind}); report written by code from the rule checks.",
        "zh": "agent 运行失败（{kind}），报告由代码根据规则检查生成。",
    },
    "agents.errors": {"en": "{role} agent: {error}", "zh": "{role} agent：{error}"},
    "save.running": {"en": "Saving the review", "zh": "正在保存复盘结果"},
    "save.ok": {"en": "Saved", "zh": "已保存"},
    "scoring.running": {"en": "Scoring the alerts that are due", "zh": "正在为到期提醒评分"},
    "scoring.ok": {
        "en": "{scored} scored, {waiting} waiting for data, {manual} left for you",
        "zh": "已评分 {scored} 条，等待数据 {waiting} 条，需要你判断 {manual} 条",
    },
    "scoring.prices": {"en": "Loading prices for {n} symbols", "zh": "正在加载 {n} 个标的的价格"},
    "scoring.errors": {
        "en": "{n} alerts could not be scored",
        "zh": "{n} 条提醒无法评分",
    },
    "scoring.errors_one": {
        "en": "1 alert could not be scored",
        "zh": "1 条提醒无法评分",
    },
    "report.snapshot": {
        "en": "This review uses the snapshot of {date} because the broker sync failed.",
        "zh": "由于券商同步失败，本次复盘使用 {date} 的快照。",
    },
    "report.nlv_not_positive": {
        "en": "Net liquidation is zero or negative in this snapshot, so exposure, risk, factors, "
        "scenarios and hedging were not computed: their figures are fractions of net "
        "liquidation.",
        "zh": "本次快照的净清算价值为零或负数，因此没有计算敞口、风险、因子、情景和对冲："
        "这些数字都是相对净清算价值的比例。",
    },
    "report.cooldown_one": {
        "en": "1 hedge suggestion is in its cool-down period: it was shown in an earlier review "
        "and is not repeated in this one unless its severity rises.",
        "zh": "有 1 条对冲方案处于冷却期：之前的复盘已展示过，"
        "除非严重程度上升，本次复盘不重复提醒。",
    },
    "report.cooldown": {
        "en": "{n} hedge suggestions are in their cool-down period: they were shown in an "
        "earlier review and are not repeated in this one unless their severity rises.",
        "zh": "有 {n} 条对冲方案处于冷却期：之前的复盘已展示过，除非严重程度上升，"
        "本次复盘不重复提醒。",
    },
    "internal": {
        "en": "The {stage} stage failed with an internal error ({kind}). The log has details.",
        "zh": "“{stage}”步骤出现内部错误（{kind}），详情见日志。",
    },
    # stage and section names for the messages above (the web UI has the same
    # names in web/locales/shell.*.json and common.*.json)
    "stage.sync": {"en": "broker sync", "zh": "读取券商数据"},
    "stage.classification": {"en": "classification", "zh": "证券分类"},
    "stage.prices": {"en": "prices", "zh": "价格"},
    "stage.events": {"en": "events", "zh": "事件"},
    "stage.analytics": {"en": "analytics", "zh": "分析计算"},
    "stage.rules": {"en": "rule checks", "zh": "规则检查"},
    "stage.agents": {"en": "agents", "zh": "agent"},
    "stage.save": {"en": "save", "zh": "保存"},
    "stage.scoring": {"en": "scoring", "zh": "评分"},
    "section.portfolio": {"en": "portfolio", "zh": "组合"},
    "section.exposure": {"en": "exposure", "zh": "敞口"},
    "section.risk": {"en": "risk", "zh": "风险"},
    "section.factors": {"en": "factors", "zh": "因子"},
    "section.scenarios": {"en": "scenarios", "zh": "情景"},
    "section.hedging": {"en": "hedging", "zh": "对冲"},
    "section.housekeeping": {"en": "housekeeping", "zh": "账户事务"},
    "section.events": {"en": "events", "zh": "事件"},
    "section.theses": {"en": "theses", "zh": "投资逻辑"},
    "section.scorecard": {"en": "look-back", "zh": "事后回看"},
    "name_sep": {"en": ", ", "zh": "、"},
    "sync.internal": {
        "en": "Reading the broker failed with an internal error ({kind}). The log has details.",
        "zh": "读取券商数据时出现内部错误（{kind}），详情见日志。",
    },
}


def run_async(coro: Any) -> Any:
    """Run a coroutine to completion from synchronous code, also when the
    calling thread already runs an event loop (then in a worker thread)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _utcnow() -> datetime:
    return datetime.now(UTC)


def hedges_in_cooldown(facts: ReviewFacts) -> int:
    """Hedge suggestions of the run held back by the cool-down (shown in an
    earlier review, not repeated now)."""
    hedging = facts.hedging or {}
    return sum(1 for s in hedging.get("suggestions") or [] if s.get("status") == "cooldown")


def rank_findings(findings: Sequence[Finding], first_ids: Sequence[str]) -> list[Finding]:
    """Findings ranked 1..n: ``first_ids`` in their order, then the rest by severity."""
    by_id = {f.id: f for f in findings}
    head = [by_id[i] for i in dict.fromkeys(first_ids) if i in by_id]
    taken = {f.id for f in head}
    rest = order_by_severity([f for f in findings if f.id not in taken])
    return [f.model_copy(update={"rank": n}) for n, f in enumerate([*head, *rest], start=1)]


def carry_user_status(findings: Sequence[Finding], store: Store) -> list[Finding]:
    """``findings`` with the user's own status carried over from earlier runs.

    An open finding takes the status of the latest earlier finding with the
    same ``dedupe_key`` (the same ongoing issue) that the user acknowledged or
    dismissed, unless its severity is now higher than it was then. Copies
    the critic dropped are skipped; findings without a key stay as they are."""
    out: list[Finding] = []
    for f in findings:
        if f.status is not FindingStatus.OPEN or not f.dedupe_key:
            out.append(f)
            continue
        earlier = next(
            (
                e
                for e in store.findings(dedupe_key=f.dedupe_key, limit=50)
                if e.run_id != f.run_id and e.status is not FindingStatus.DROPPED_BY_CRITIC
            ),
            None,
        )
        if (
            earlier is not None
            and earlier.status in (FindingStatus.ACKNOWLEDGED, FindingStatus.DISMISSED)
            and f.severity.rank <= earlier.severity.rank
        ):
            f = f.model_copy(update={"status": earlier.status})
        out.append(f)
    return out


def owner_alive(pid: Any) -> bool | None:
    """Whether the process ``pid`` still runs; ``None`` when that cannot be
    told (no valid pid, or a platform without a harmless signal 0)."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    if pid == os.getpid():
        return True
    if os.name == "nt":  # os.kill would end the process there
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # it exists, owned by another user
        return True
    return True


class StageFailed(RuntimeError):
    """A stage failure that stops the job; the message is user-facing."""


@dataclass
class _Services:
    """One configuration and everything built from it. ``Engine.save_config``
    replaces the whole set; a running job keeps the set it started with."""

    config: Config
    http: Http | None = None
    market: MarketData | None = None
    events: EventService | None = None
    llm: Any = None
    synced_account: str | None = None  # account of the last successful sync


class Engine:
    """See the module docstring. Every service argument is optional:

    * ``http``: the shared ``net.Http`` (default: one with the config's secrets);
    * ``adapter``: a ``BrokerAdapter`` or ``config -> BrokerAdapter``
      (default ``brokers.make_adapter``);
    * ``market`` / ``providers``: a ``MarketData``, or the providers to build
      one with (default: the registry's);
    * ``events`` / ``event_sources``: an ``EventService``, or its sources;
    * ``llm``: an ``LLMService`` or anything with its ``run_structured``;
      ``None`` = never use a model (default: ``LLMService(config, store)``);
    * ``clock``: current UTC time.
    """

    def __init__(
        self,
        home: Path | str | None = None,
        *,
        clock: Callable[[], datetime] | None = None,
        http: Http | None = None,
        llm: Any = _UNSET,
        adapter: BrokerAdapter | Callable[[Config], BrokerAdapter] | None = None,
        market: MarketData | None = None,
        providers: Sequence[Any] | None = None,
        events: EventService | None = None,
        event_sources: Sequence[Any] | None = None,
    ):
        self.home = Path(home).expanduser() if home is not None else default_home()
        self.home.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.store = Store(Config.db_path_in(self.home))
        self._clock = clock or _utcnow
        self._http_given = http
        self._llm_given = llm
        self._adapter_given = adapter
        self._market_given = market
        self._providers = providers
        self._events_given = events
        self._event_sources = event_sources
        self._build_lock = threading.Lock()
        self._local = threading.local()  # .services: the set a job on this thread uses
        self._services = self._fresh_services(Config.load(self.home))
        self.facts_params = FactsParams()
        self.close_interrupted_runs()

    # -- services --------------------------------------------------------------

    def _fresh_services(self, config: Config) -> _Services:
        """A new set for ``config``: injected services carried over, the rest
        built on first use."""
        return _Services(
            config=config,
            http=self._http_given,
            market=self._market_given,
            events=self._events_given,
            llm=None if self._llm_given is _UNSET else self._llm_given,
        )

    def _view(self) -> _Services:
        """The set of the job running on this thread, else the current one."""
        pinned: _Services | None = getattr(self._local, "services", None)
        return pinned if pinned is not None else self._services

    @property
    def config(self) -> Config:
        return self._view().config

    @property
    def lang(self) -> str:
        return self.config.general.language

    def t(self, key: str, /, **params: object) -> str:
        return tr(MESSAGES[key], self.lang, **params)

    def _count_t(self, key: str, n: int, /, **params: object) -> str:
        """``key`` for a count: the ``_one`` form for exactly one."""
        if n == 1 and f"{key}_one" in MESSAGES:
            return self.t(f"{key}_one", **params)
        return self.t(key, n=n, **params)

    def _label(self, kind: str, name: str) -> str:
        """The user-facing name of a stage or facts section; unknown ids are shown as is."""
        text = MESSAGES.get(f"{kind}.{name}")
        return tr(text, self.lang) if text else name

    def now(self) -> datetime:
        return self._clock()

    @property
    def http(self) -> Http:
        view = self._view()
        with self._build_lock:
            if view.http is None:
                view.http = Http(
                    secrets=self._secrets(view.config), lang=view.config.general.language
                )
            return view.http

    def _secrets(self, config: Config | None = None) -> tuple[str, ...]:
        c = config or self.config
        values = [
            c.broker.ibkr_flex.token,
            *c.marketdata.api_keys.values(),
            *(b.api_key for b in c.llm.backends.values()),
        ]
        return tuple(v for v in values if v)

    @property
    def market(self) -> MarketData:
        view = self._view()
        if view.market is None:
            http = self.http
            with self._build_lock:
                if view.market is None:
                    view.market = MarketData(
                        self.store, view.config, http, self._providers, clock=self._clock
                    )
        return view.market

    @property
    def events(self) -> EventService:
        view = self._view()
        if view.events is None:
            http = self.http
            with self._build_lock:
                if view.events is None:
                    view.events = EventService(
                        self.store, view.config, http, self._event_sources, clock=self._clock
                    )
        return view.events

    @property
    def llm(self) -> Any:
        """The LLM service, or ``None`` when model use is off for this engine."""
        view = self._view()
        if self._llm_given is not _UNSET:
            return view.llm
        with self._build_lock:
            if view.llm is None:
                from .llm.service import LLMService

                view.llm = LLMService(view.config, self.store)
            return view.llm

    def _adapter(self) -> BrokerAdapter:
        given = self._adapter_given
        if given is None:
            return make_adapter(self.config, self.http, home=self.home)
        if isinstance(given, BrokerAdapter):
            return given
        return given(self.config)

    def save_config(self, config: Config) -> None:
        """Write ``config.toml`` and switch to a new set of services built from
        it (the config is reloaded with environment overrides applied). Every
        cached service, the language and the broker adapter follow the new
        settings from the next job on; a job already running finishes with the
        settings it started with."""
        config.save(self.home)
        fresh = self._fresh_services(Config.load(self.home))
        with self._build_lock:
            self._services = fresh

    @contextmanager
    def _pinned(self) -> Iterator[None]:
        """Run a job with the set that is current when it starts."""
        outer = getattr(self._local, "services", None)
        if outer is None:
            self._local.services = self._services
        try:
            yield
        finally:
            if outer is None:
                del self._local.services

    # -- runs left behind --------------------------------------------------------

    def close_interrupted_runs(self) -> list[str]:
        """Mark runs still "running" whose process has gone (the server or the
        command line was stopped mid-run) as failed with the message
        "interrupted". A run without a recorded owner, or whose owner cannot
        be checked, counts once it is older than ``UNOWNED_RUN_TIMEOUT``, and
        any run older than ``MAX_RUN_AGE`` counts. Returns the ids of the runs
        closed."""
        now = self.now()
        closed: list[str] = []
        for run in self.store.runs(limit=200):
            if run.status is not RunStatus.RUNNING:
                continue
            alive = owner_alive(run.stats.get(OWNER_PID))
            age = now - run.started_at
            if age <= MAX_RUN_AGE and (
                alive is True or (alive is None and age <= UNOWNED_RUN_TIMEOUT)
            ):
                continue
            run.status = RunStatus.FAILED
            run.error = self.t("run.interrupted")
            run.stats = {k: v for k, v in run.stats.items() if k != OWNER_PID}
            run.finished_at = now
            self.store.save_run(run)
            closed.append(run.id)
        if closed:
            log.warning("marked %d interrupted runs as failed", len(closed))
        return closed

    def _start_run(self, kind: RunKind) -> Run:
        run = self.store.create_run(kind)
        run.started_at = self.now()
        run.stats = {OWNER_PID: os.getpid()}
        self.store.save_run(run)
        return run

    # -- broker ----------------------------------------------------------------

    def sync(self) -> SyncReport:
        """Fetch a statement from the broker and store it."""
        kind = self.config.broker.kind
        try:
            adapter = self._adapter()
            statement = adapter.fetch()
        except BrokerError as exc:
            return SyncReport(ok=False, source=kind, error=exc.message_in(self.lang))
        except Exception as exc:  # the UI must get a report, never a traceback
            log.exception("broker sync failed")
            return SyncReport(
                ok=False, source=kind, error=self.t("sync.internal", kind=type(exc).__name__)
            )
        snap = statement.snapshot
        before = {t.trade_id for t in self.store.trades(snap.account_id)}
        self.store.save_statement(statement)
        self._view().synced_account = snap.account_id
        return SyncReport(
            ok=True,
            source=getattr(adapter, "name", kind) or kind,
            as_of=snap.as_of,
            positions=len(snap.positions),
            trades_new=sum(1 for t in statement.trades if t.trade_id not in before),
            warnings=list(statement.warnings),
        )

    def _configured_account(self) -> str | None:
        broker = self.config.broker
        if broker.kind in ("ibkr_flex", "ibkr_flex_file"):
            return broker.ibkr_flex.account_id or None
        if broker.kind == "csv":
            return broker.csv.account_id or "CSV"
        return None

    def latest_snapshot(self):
        account = self._configured_account()
        snap = self.store.latest_snapshot(account) if account else None
        return snap or self.store.latest_snapshot()

    # -- status ----------------------------------------------------------------

    def _broker_ready(self) -> tuple[bool, str | None]:
        broker = self.config.broker
        if broker.kind == "ibkr_flex":
            ok = bool(broker.ibkr_flex.token.strip() and broker.ibkr_flex.query_id.strip())
            return ok, None if ok else self.t("todo.flex_token")
        if broker.kind == "ibkr_flex_file":
            path = broker.ibkr_flex.file_path
            ok = bool(path) and Path(path).expanduser().is_file()
            return ok, None if ok else self.t("todo.flex_file")
        if broker.kind == "csv":
            path = broker.csv.positions_path
            ok = bool(path) and Path(path).expanduser().is_file()
            return ok, None if ok else self.t("todo.csv_file")
        return False, None

    def llm_status(self, refresh: bool = False) -> tuple[dict[str, dict[str, Any]], list[str]]:
        """Status fields per backend and the usable backends in chain order.
        ``refresh=True`` (the "Check again" action) re-checks every backend now
        instead of using the cached results, and clears the marks that failed
        calls left."""
        llm = self.llm
        if llm is None:
            return {}, []
        status_all = getattr(llm, "status_all", None)
        if status_all is None:
            name = str(getattr(llm, "name", "injected"))
            return {name: {"installed": True, "authenticated": None, "usable": True}}, [name]
        statuses = run_async(status_all(refresh=True) if refresh else status_all())
        fields = {
            name: {
                "installed": s.installed,
                "authenticated": s.authenticated,
                "version": s.version,
                "detail": s.detail,
                "usable": s.usable,
            }
            for name, s in statuses.items()
        }
        unavailable = llm.unavailable() if hasattr(llm, "unavailable") else {}
        enabled = self.config.llm.chain_for("")
        usable = [
            n for n in enabled if n in statuses and statuses[n].usable and n not in unavailable
        ]
        return fields, usable

    def status(self) -> EngineStatus:
        broker = self.config.broker
        ready, missing = self._broker_ready()
        snap = self.latest_snapshot()
        last = self.store.latest_run(kinds=[RunKind(k) for k in REVIEW_KINDS])
        backends, usable = self.llm_status()
        todo: list[str] = []
        if broker.kind == "none":
            todo.append(self.t("todo.broker"))
        elif not ready:
            todo.append(self.t("todo.broker_incomplete", what=missing or ""))
        if not self.config.marketdata.yahoo_consent:
            todo.append(self.t("todo.yahoo"))
        if not self.config.general.contact_email.strip():
            todo.append(self.t("todo.contact"))
        token_note = self._token_expiry_note()
        if token_note:
            todo.append(token_note)
        if not usable:
            todo.append(self.t("todo.llm"))
        sources = []
        for s in source_status(self.config, self.events.last_report()):
            row = s.model_dump(mode="json")
            row["enabled"] = s.state == "ready"
            row["ok"] = s.last_ok
            row["detail"] = s.last_detail or s.state_text
            sources.append(row)
        extra: dict[str, Any] = {}
        if "broker_notes" in EngineStatus.model_fields:
            # Filled once the status model carries the field (the web setup
            # page shows it); the command line prints broker_notes() itself.
            extra["broker_notes"] = self.broker_notes()
        return EngineStatus(
            **extra,
            broker_kind=broker.kind,
            broker_ready=ready,
            last_snapshot=snap.as_of if snap else None,
            last_run_id=last.id if last else None,
            last_run_at=last.started_at if last else None,
            llm_backends=backends,
            llm_usable=usable,
            data_providers=[p.model_dump(mode="json") for p in self.market.provider_status()],
            event_sources=sources,
            setup_todo=todo,
        )

    def _token_expiry_note(self) -> str | None:
        """A to-do line when the Flex token (as the user entered its expiry
        date) expires within ``TOKEN_WARNING_DAYS`` days or has expired."""
        broker = self.config.broker
        expires = broker.ibkr_flex.token_expires
        if broker.kind != "ibkr_flex" or expires is None:
            return None
        days = (expires - self.now().astimezone(NEW_YORK).date()).days
        if days < 0:
            return self.t("todo.token_expired", date=expires.isoformat())
        if days == 0:
            return self.t("todo.token_today", date=expires.isoformat())
        if days <= TOKEN_WARNING_DAYS:
            return self.t("todo.token_expiring", date=expires.isoformat(), days=days)
        return None

    def broker_notes(self) -> list[str]:
        """What the configured broker source cannot supply, for the status and
        setup pages: IBKR Flex statements and CSV files have no margin data."""
        kind = self.config.broker.kind
        if kind in ("ibkr_flex", "ibkr_flex_file"):
            return [self.t("note.no_margin", broker=self.t("broker.flex"))]
        if kind == "csv":
            return [self.t("note.no_margin", broker=self.t("broker.csv"))]
        return []

    def last_run_started(self, kinds: tuple[str, ...]) -> datetime | None:
        """Start of the most recent run of ``kinds`` that is no longer running,
        for the scheduler. A failed run counts for ``FAILED_RUN_RETRY`` after
        its start only: a failing scheduled run is retried at most hourly, not
        on every poll, and does not use up its period's slot."""
        valid = [RunKind(k) for k in kinds if k in RunKind._value2member_map_]
        if not valid:
            return None
        now = self.now()
        for run in self.store.runs(limit=200, kinds=valid):
            if run.status is RunStatus.RUNNING:
                continue
            if run.status is RunStatus.FAILED and now - run.started_at >= FAILED_RUN_RETRY:
                continue
            return run.started_at
        return None

    # -- jobs ------------------------------------------------------------------

    def run_job(self, kind: JobKind, progress: Progress, *, use_llm: bool = True) -> str | None:
        """Run one job synchronously (see ``jobs.EngineLike``). ``use_llm=False``
        writes the report by code even when a model is available."""
        kind = JobKind(kind)
        with self._pinned():
            if kind is JobKind.SYNC:
                progress("sync", StageStatus.RUNNING, self.t("sync.running"))
                report = self.sync()
                if not report.ok:
                    progress("sync", StageStatus.FAILED, report.error or "")
                    raise StageFailed(report.error or "")
                progress("sync", StageStatus.OK, self._sync_text(report))
                return None
            if kind is JobKind.SCORING:
                return self._scoring(progress)
            run_id = self._review(RunKind(kind.value), progress, use_llm=use_llm)
            self._score_after_review(progress)
            return run_id

    def _score_after_review(self, progress: Progress) -> None:
        """Score the alerts that have fallen due, as the last stage of every
        review, so the look-back fills in without the user starting it. It runs
        only when something is due, and a failure here never fails the review."""
        as_of = last_settled_session(self.now())
        if not self.store.findings(due_on_or_before=as_of, unscored_only=True, limit=1):
            return

        def as_one_stage(name: str, status: StageStatus, message: str = "") -> None:
            # The scoring job reports "prices" then "scoring"; inside a review both
            # are shown as the single stage "scoring".
            done = name == "scoring" and status is not StageStatus.RUNNING
            progress("scoring", status if done else StageStatus.RUNNING, message)

        try:
            self._scoring(as_one_stage)
        except Exception as exc:  # the review itself has already been saved
            log.warning("scoring after the review failed: %s", type(exc).__name__)
            progress("scoring", StageStatus.FAILED, str(exc) or type(exc).__name__)

    def _sync_text(self, report: SyncReport) -> str:
        return self.t(
            "sync.ok",
            positions=report.positions,
            date=report.as_of.isoformat() if report.as_of else "-",
            trades=report.trades_new,
        )

    def _fail_run(self, run: Run, message: str, stage_errors: dict[str, str]) -> None:
        run.status = RunStatus.FAILED
        run.error = message
        run.stage_errors = dict(stage_errors)
        run.stats = {k: v for k, v in run.stats.items() if k != OWNER_PID}
        run.finished_at = self.now()
        self.store.save_run(run)

    def _review(self, run_kind: RunKind, progress: Progress, *, use_llm: bool) -> str:
        # The daily gate looks for material since the last review that was
        # actually produced (a failed run showed the user nothing), measured
        # from when it finished: events are only fetched inside reviews, so
        # everything stored during that review was in its facts already.
        previous_review = self.store.latest_run(kinds=[RunKind(k) for k in REVIEW_KINDS])
        since = (
            (previous_review.finished_at or previous_review.started_at)
            if previous_review is not None
            else None
        )
        run = self._start_run(run_kind)
        stage_errors: dict[str, str] = {}
        stage = "sync"
        try:
            # -- sync
            snapshot, sync, sync_note, sync_skipped = self._review_sync(progress, stage_errors)
            run.account_id = snapshot.account_id
            run.as_of = snapshot.as_of
            self.store.save_run(run)
            today = self.now().astimezone(NEW_YORK).date()

            # -- market data
            # The market-data service outlives a run (the web app keeps one
            # engine), so only failures recorded from here on belong to it.
            run_failures_from = len(self.market.fetch_failures())
            inputs = MarketInputs()
            notices: set[str] = set()
            stage = "classification"
            stage_from = len(self.market.fetch_failures())
            self._soft_stage(
                stage,
                progress,
                stage_errors,
                lambda: load_classification(snapshot, self.market, inputs),
                lambda: self._classification_text(inputs, stage_from, notices),
            )
            stage = "prices"
            stage_from = len(self.market.fetch_failures())
            self._soft_stage(
                stage,
                progress,
                stage_errors,
                lambda: load_prices(
                    snapshot,
                    self.market,
                    inputs,
                    self.config,
                    snapshot.as_of,
                    self.facts_params,
                    self.store.theses(active_only=True),
                ),
                lambda: self._prices_text(inputs, stage_from, notices),
            )

            # -- events
            stage = "events"
            event_sources = self._refresh_events(snapshot, inputs, today, progress, stage_errors)

            # -- facts
            stage = "analytics"
            progress(stage, StageStatus.RUNNING, self.t("analytics.running"))
            created_at = self.now()
            facts = build_facts(
                self._facts_context(snapshot, today, event_sources, run_failures_from),
                inputs,
                self.config,
                run_id=run.id,
                kind=run_kind.value,
                generated_at=created_at,
            )
            if sync_note:
                facts.data_notes.insert(0, sync_note)
            if facts.section_errors:
                gaps = self.t(
                    "analytics.gaps",
                    sections=self.t("name_sep").join(
                        self._label("section", s) for s in sorted(facts.section_errors)
                    ),
                )
                stage_errors["analytics"] = gaps
                progress(stage, StageStatus.OK, gaps)
            else:
                progress(stage, StageStatus.OK, self.t("analytics.ok"))

            # -- rules
            stage = "rules"
            progress(stage, StageStatus.RUNNING, self.t("rules.running"))
            rules = rule_findings(facts, self.config, created_at=created_at)
            cooling = hedges_in_cooldown(facts)
            if rules.errors:
                stage_errors["rules"] = " ".join(rules.errors.values())
                progress(stage, StageStatus.FAILED, stage_errors["rules"])
            elif cooling:
                progress(
                    stage,
                    StageStatus.OK,
                    self._count_t("rules.cooldown", len(rules.findings), k=cooling),
                )
            else:
                progress(stage, StageStatus.OK, self._count_t("rules.ok", len(rules.findings)))

            # -- agents
            stage = "agents"
            result = self._agents(
                facts, rules.findings, run, run_kind, since, created_at, use_llm, progress,
                stage_errors,
            )  # fmt: skip

            # -- validate and save
            stage = "save"
            progress(stage, StageStatus.RUNNING, self.t("save.running"))
            findings = carry_user_status(
                resolve(result.findings, facts_data(facts, self.config.review)), self.store
            )
            report = self._final_report(result.report, findings, facts, sync_note, snapshot.as_of)
            self.store.save_facts(run.id, facts.model_dump(mode="json"))
            self.store.save_findings(findings)
            # The rule checks always ran; an agent ran when it logged a successful
            # model call in this run. Their earlier open alerts are replaced.
            ran = {RULES_AGENT, *(c.agent for c in self.store.llm_calls(run_id=run.id) if c.ok)}
            # Hedge alerts are not repeated during their cooldown while they still
            # apply, so an earlier one is replaced only when it is raised again.
            superseded = self.store.supersede_older(
                run.id, agents=ran, keep_kinds=[FindingKind.HEDGE]
            )
            self.store.save_report(run.id, report.model_dump(mode="json"))
            for check in self._thesis_checks(facts, result):
                self.store.add_thesis_check(check)
            progress(stage, StageStatus.OK, self.t("save.ok"))
            run.stats = {
                **self._stats(facts, findings, result, sync.ok),
                "superseded": superseded,
                **({"sync_skipped": True} if sync_skipped else {}),
            }
            run.stage_errors = dict(stage_errors)
            run.status = RunStatus.PARTIAL if stage_errors else RunStatus.OK
            run.finished_at = self.now()
            self.store.save_run(run)
            return run.id
        except StageFailed as exc:
            self._fail_run(run, str(exc), stage_errors)
            raise
        except Exception as exc:
            log.exception("review stage %s failed", stage)
            message = self.t("internal", stage=self._label("stage", stage), kind=type(exc).__name__)
            progress(stage, StageStatus.FAILED, message)
            self._fail_run(run, message, {**stage_errors, stage: message})
            raise StageFailed(message) from None

    def _review_sync(
        self, progress: Progress, stage_errors: dict[str, str]
    ) -> tuple[Any, SyncReport, str | None, bool]:
        """The review's sync stage: (snapshot to review, sync report, note for
        the facts and report, whether the sync was skipped). With no broker set
        up and an imported snapshot (``pfr import-csv`` / ``import-flex-xml``)
        the stage is skipped and that snapshot is reviewed; nothing failed.
        Raises ``StageFailed`` when there is nothing to review."""
        progress("sync", StageStatus.RUNNING, self.t("sync.running"))
        if self.config.broker.kind == "none":
            imported = self.latest_snapshot()
            if imported is not None:
                text = self.t("sync.imported", date=imported.as_of.isoformat())
                progress("sync", StageStatus.SKIPPED, text)
                return imported, SyncReport(ok=False, source="none"), None, True
        sync = self.sync()
        snapshot = (
            self.store.latest_snapshot(self._view().synced_account)
            if sync.ok and self._view().synced_account
            else self.latest_snapshot()
        )
        if sync.ok and snapshot is not None:
            progress("sync", StageStatus.OK, self._sync_text(sync))
            return snapshot, sync, None, False
        if snapshot is None:
            message = self.t("sync.no_snapshot", error=sync.error or "")
            stage_errors["sync"] = message
            progress("sync", StageStatus.FAILED, message)
            raise StageFailed(message)
        # The broker's message can name account numbers; it stays with the run
        # on this machine. The facts (which agents see) get a note without it.
        date_text = snapshot.as_of.isoformat()
        failed = self.t("sync.failed_using", error=sync.error or "", date=date_text)
        stage_errors["sync"] = failed
        progress("sync", StageStatus.FAILED, failed)
        return snapshot, sync, self.t("report.snapshot", date=date_text), False

    def _soft_stage(
        self,
        name: str,
        progress: Progress,
        stage_errors: dict[str, str],
        work: Callable[[], None],
        done: Callable[[], tuple[str, bool]],
    ) -> None:
        """A stage whose failure is noted but does not stop the review.
        ``done`` gives the stage message and whether most requests failed;
        then the stage is reported failed with that message."""
        progress(name, StageStatus.RUNNING, self.t(f"{name}.running"))
        try:
            work()
        except Exception as exc:
            log.exception("stage %s failed", name)
            message = self.t("internal", stage=self._label("stage", name), kind=type(exc).__name__)
            stage_errors[name] = message
            progress(name, StageStatus.FAILED, message)
            return
        message, mostly_failed = done()
        if mostly_failed:
            stage_errors[name] = message
            progress(name, StageStatus.FAILED, message)
        else:
            progress(name, StageStatus.OK, message)

    # -- failed requests --------------------------------------------------------

    def _failures_since(self, start: int) -> FailureSummary:
        """The market-data failures recorded since index ``start``, as the
        user reads them (``MarketData.summarize_failures``)."""
        return self.market.summarize_failures(self.market.fetch_failures()[start:])

    def _failure_lines(self, summary: FailureSummary) -> list[str]:
        """One line per kind of failure (what, which provider, the provider's
        reason), redacted of secrets."""
        secrets = self._secrets()
        return [redact(line, secrets) for line in summary.lines]

    def _failure_notes(self, summary: FailureSummary) -> list[str]:
        """The facts' notes on failed requests: the Yahoo terms line with its
        fix when requests waited for it, then one line per kind of failure."""
        terms = [self.t("failures.yahoo_terms")] if summary.yahoo_terms else []
        return [*terms, *self._failure_lines(summary)]

    def _failure_details(self, failures: list[str], limit: int = 5) -> str:
        shown = failures[:limit]
        if len(failures) > limit:
            shown.append(self.t("failures.more", n=len(failures) - limit))
        return self.t("list_sep").join(shown)

    def _loading_text(
        self, counts: str, loaded: int, summary: FailureSummary, notices: set[str]
    ) -> tuple[str, bool]:
        """A loading stage's message (``counts``, then its failures) and
        whether most of its requests failed: it got nothing, or fewer items
        than failed requests. The Yahoo terms line carries the fix only in the
        first stage of a run that needs it (``notices`` remembers)."""
        parts = [counts]
        if summary.yahoo_terms:
            shown = YAHOO_TERMS_NOTICE in notices
            parts.append(self.t("failures.yahoo_off" if shown else "failures.yahoo_terms"))
            notices.add(YAHOO_TERMS_NOTICE)
        if summary.lines:
            details = self._failure_details(self._failure_lines(summary))
            failed = summary.count - summary.yahoo_terms
            parts.append(self._count_t("failures.requests", failed, details=details))
        mostly_failed = summary.count > 0 and (loaded == 0 or summary.count > loaded)
        return self.t("list_sep").join(parts), mostly_failed

    def _classification_text(
        self, inputs: MarketInputs, start: int, notices: set[str]
    ) -> tuple[str, bool]:
        # A symbol nobody could classify still has a record, flagged MISSING.
        n = sum(1 for info in inputs.info.values() if Flag.MISSING not in info.provenance.flags)
        funds = len(inputs.holdings)
        counts = self.t("classification.ok", n=n, funds=funds)
        return self._loading_text(counts, n + funds, self._failures_since(start), notices)

    def _prices_text(self, inputs: MarketInputs, start: int, notices: set[str]) -> tuple[str, bool]:
        n = sum(1 for s in inputs.series.values() if not s.frame.empty)
        chains = len(inputs.chains)
        counts = self.t("prices.ok", n=n, chains=chains)
        return self._loading_text(counts, n + chains, self._failures_since(start), notices)

    # -- events -----------------------------------------------------------------

    def _refresh_events(self, snapshot, inputs, today, progress, stage_errors):
        progress("events", StageStatus.RUNNING, self.t("events.running"))
        review = self.config.review
        params = self.facts_params
        try:
            # The sources are asked for a wider window than the review shows:
            # earnings sources only return the next report date (often six to
            # eight weeks out) when asked far enough ahead. ``upcoming`` and
            # ``recent`` in the facts keep the configured windows.
            report = self.events.refresh(
                snapshot,
                inputs.info,
                today,
                back_days=max(review.events_back_days, params.events_fetch_back_days),
                ahead_days=max(review.events_ahead_days, params.events_fetch_ahead_days),
            )
        except Exception as exc:
            log.exception("event refresh failed")
            message = self.t("events.failed", kind=type(exc).__name__)
            stage_errors["events"] = message
            progress("events", StageStatus.FAILED, message)
            return None
        if report.failed:
            secrets = self._secrets()
            failed = []
            for name in report.failed:
                run = report.source(name)
                detail = redact(run.detail, secrets) if run is not None and run.detail else ""
                failed.append(self.t("events.source", name=name, detail=detail) if detail else name)
            message = self.t(
                "events.partly",
                new=report.new_events,
                updated=report.updated_events,
                sources=self.t("list_sep").join(failed),
            )
            stage_errors["events"] = message
            progress("events", StageStatus.FAILED, message)
        else:
            progress(
                "events",
                StageStatus.OK,
                self.t("events.ok", new=report.new_events, updated=report.updated_events),
            )
        return report.states()

    def _next_dates(self, held: list[str], today: date) -> list[Event]:
        """The next earnings and ex-dividend date of every held name, however
        far ahead: ``EventService.next_dates`` when the service has it, else
        the same selection over the stored events."""
        method = getattr(self.events, "next_dates", None)
        if callable(method):
            return list(method(held, today))
        rows = self.events.upcoming(
            held, today, self.facts_params.next_dates_ahead_days, types=list(NEXT_DATE_TYPES)
        )
        return next_event_dates(rows, held, today)

    def _visible_events(self, rows: Sequence[Event]) -> list[Event]:
        """Stored events as facts and prompts may use them
        (``events.service.visible_view``): retired projections and rows of a
        consent-gated source whose switch is off now are left out."""
        out: list[Event] = []
        for event in rows:
            shown = visible_view(event, self.config)
            if shown is not None:
                out.append(shown)
        return out

    def _facts_context(
        self, snapshot, today: date, event_sources, failures_from: int = 0
    ) -> FactsContext:
        store = self.store
        params = self.facts_params
        account = snapshot.account_id
        held = held_market_symbols(snapshot)
        theses = store.theses(active_only=True)
        # "Last reviewed" for the stale-thesis check means a review by
        # the user. Every run stores a rules check (and, with a model, a thesis
        # agent check); counting those would reset the age on every run and the
        # check could never fire. Without a user review the thesis's own
        # ``updated_at`` (its last edit) is used by the check.
        last_reviewed: dict[str, date] = {}
        for t in theses:
            for check in store.thesis_checks(t.id, limit=200):
                if check.checked_by not in AUTOMATIC_THESIS_CHECKERS:
                    last_reviewed[t.id] = check.checked_at.astimezone(NEW_YORK).date()
                    break
        prior = store.latest_run(kinds=[RunKind(k) for k in REVIEW_KINDS])
        prior_facts = store.facts(prior.id) if prior is not None else None
        return FactsContext(
            snapshot=snapshot,
            previous=store.snapshot_on(snapshot.as_of - timedelta(days=1), account),
            trades=store.trades(account),
            cash_transactions=store.cash_transactions(account),
            theses=theses,
            thesis_last_reviewed=last_reviewed,
            events_upcoming=self.events.upcoming(held, today),
            events_recent=self.events.recent(held, today),
            events_window=self._visible_events(
                store.events(
                    symbols=held,
                    start=snapshot.as_of - timedelta(days=params.housekeeping_events_back_days),
                    end=snapshot.as_of + timedelta(days=params.housekeeping_events_ahead_days),
                    include_market_wide=False,
                )
            ),
            event_sources=event_sources,
            findings_history=store.findings(),
            outcomes_history=store.outcomes(),
            prior_hedging=(prior_facts or {}).get("hedging"),
            known_accounts=store.account_ids(),
            market_notes=self._failure_notes(self._failures_since(failures_from)),
            events_next=self._next_dates(held, today),
        )

    # -- agents -----------------------------------------------------------------

    def _llm_for_run(self, use_llm: bool) -> Any:
        """The model service when at least one backend is usable, else ``None``."""
        if not use_llm or self.llm is None:
            return None
        if not hasattr(self.llm, "status_all"):
            return self.llm
        _, usable = self.llm_status()
        return self.llm if usable else None

    def _code_report(
        self, facts: ReviewFacts, rules: list[Finding], reason: FallbackReason, created_at: datetime
    ) -> ReviewReport:
        """The pipeline's code-written report, with the sentence for ``reason``."""
        return fallback_report(
            facts,
            rules,
            facts.language,
            reason=reason,
            max_top=self.config.review.max_findings_in_summary,
            generated_at=created_at,
        )

    def _agents(
        self,
        facts: ReviewFacts,
        rules: list[Finding],
        run: Run,
        run_kind: RunKind,
        since: datetime | None,
        created_at: datetime,
        use_llm: bool,
        progress: Progress,
        stage_errors: dict[str, str],
    ) -> PipelineResult:
        progress("agents", StageStatus.RUNNING, self.t("agents.running"))
        # Why no model runs, when none does: the user turned models off, a
        # daily run has nothing new since the last review, or no backend is
        # usable. The report says which.
        reason: FallbackReason | None = None
        llm: Any = None
        if not use_llm:
            reason = "disabled"
        elif run_kind is RunKind.DAILY and not new_material(
            facts_data(facts, self.config.review), since
        ):
            reason = "nothing_new"
        else:
            llm = self._llm_for_run(True)
            if llm is None:
                reason = "no_backend"
        if reason is not None:
            report = self._code_report(facts, rules, reason, created_at)
            ranked = rank_findings(rules, report.top_finding_ids)
            if reason == "no_backend":
                progress("agents", StageStatus.OK, self._count_t("agents.no_backend", len(ranked)))
            else:
                progress("agents", StageStatus.SKIPPED, self.t(f"agents.{reason}"))
            return PipelineResult(findings=ranked, report=report)
        try:
            result: PipelineResult = run_async(
                run_agents(
                    facts,
                    kind=run_kind.value,
                    llm=llm,
                    config=self.config,
                    rule_findings=rules,
                    documents=[],
                    run_id=run.id,
                    created_at=created_at,
                    progress=progress,
                    since=since,
                )
            )
        except Exception as exc:
            log.exception("agent pipeline failed")
            message = self.t("agents.failed", kind=type(exc).__name__)
            stage_errors["agents"] = message
            progress("agents", StageStatus.FAILED, message)
            report = self._code_report(facts, rules, "all_failed", created_at)
            return PipelineResult(
                findings=rank_findings(rules, report.top_finding_ids), report=report
            )
        n = len([f for f in result.findings if f.status is not FindingStatus.DROPPED_BY_CRITIC])
        if result.report.agent_errors:
            stage_errors["agents"] = "; ".join(
                self.t("agents.errors", role=agent_label(role, self.lang), error=err)
                for role, err in sorted(result.report.agent_errors.items())
            )
            progress("agents", StageStatus.FAILED, stage_errors["agents"])
        elif result.report.llm_used:
            progress(
                "agents",
                StageStatus.OK,
                self._count_t("agents.llm", n, backends=", ".join(result.report.backends_used)),
            )
        else:
            progress("agents", StageStatus.OK, self._count_t("agents.code", n))
        return result

    def _final_report(
        self,
        report: ReviewReport,
        findings: list[Finding],
        facts: ReviewFacts,
        sync_note: str | None,
        snapshot_date: date,
    ) -> ReviewReport:
        ids = {f.id for f in findings}
        update: dict[str, Any] = {
            "top_finding_ids": [i for i in report.top_finding_ids if i in ids],
            "language": facts.language,
        }
        notes: list[str] = []
        nav = facts.portfolio.net_liquidation
        if not math.isfinite(nav) or nav <= 0:
            notes.append(self.t("report.nlv_not_positive"))
        cooling = hedges_in_cooldown(facts)
        if cooling == 1:
            notes.append(self.t("report.cooldown_one"))
        elif cooling > 1:
            notes.append(self.t("report.cooldown", n=cooling))
        if sync_note:
            notes.append(self.t("report.snapshot", date=snapshot_date.isoformat()))
        if notes:
            update["summary"] = "\n\n".join([report.summary, *notes]).strip()
        return report.model_copy(update=update)

    def _thesis_checks(self, facts: ReviewFacts, result: PipelineResult) -> list[ThesisCheck]:
        checks = [
            ThesisCheck.model_validate(item.check) for item in facts.theses.items if item.check
        ]
        return [*checks, *result.thesis_checks]

    def _stats(
        self, facts: ReviewFacts, findings: list[Finding], result: PipelineResult, sync_ok: bool
    ) -> dict[str, Any]:
        unresolved = sum(
            1
            for f in findings
            for e in f.evidence
            if e.kind in (EvidenceKind.FACT, EvidenceKind.EVENT) and e.resolved is False
        )
        return {
            "snapshot_as_of": facts.as_of.isoformat(),
            "sync_ok": sync_ok,
            "findings": len(findings),
            "rule_findings": sum(1 for f in findings if f.agent == "rules"),
            "dropped_by_critic": result.report.findings_dropped_by_critic,
            "llm_used": result.report.llm_used,
            "backends_used": list(result.report.backends_used),
            "model_calls": result.model_calls,
            "section_errors": sorted(facts.section_errors),
            "unresolved_evidence": unresolved,
            "hedges_in_cooldown": hedges_in_cooldown(facts),
            # Agent drafts the validator refused or merged as duplicates, with
            # the reason in the run language, so the user can see why.
            "rejected": [r.model_dump(mode="json") for r in result.rejected],
        }

    # -- scoring ---------------------------------------------------------------

    def _scoring(self, progress: Progress) -> str:
        run = self._start_run(RunKind.SCORING)
        as_of = last_settled_session(self.now())
        run.as_of = as_of
        self.store.save_run(run)
        stage = "prices"
        try:
            due = self.store.findings(due_on_or_before=as_of, unscored_only=True)
            symbols: set[str] = set()
            start = as_of
            for f in due:
                spec = f.verification
                if spec is None:
                    continue
                start = min(start, spec.start_date)
                if spec.subject.upper() == PORTFOLIO_SUBJECT:
                    # The holdings of the account the finding was made for.
                    origin = self.store.get_run(f.run_id)
                    account = origin.account_id if origin is not None else None
                    snap = self.store.snapshot_on(spec.start_date, account)
                    symbols.update(held_market_symbols(snap) if snap else [])
                else:
                    symbols.add(spec.subject.upper())
                if spec.benchmark:
                    symbols.add(spec.benchmark.upper())
            progress(stage, StageStatus.RUNNING, self.t("scoring.prices", n=len(symbols)))
            if symbols:
                self.market.prices(sorted(symbols), start - timedelta(days=7), as_of)
            progress(stage, StageStatus.OK, self.t("scoring.prices", n=len(symbols)))
            stage = "scoring"
            progress(stage, StageStatus.RUNNING, self.t("scoring.running"))
            report = score_due(self.store, self.store.prices, as_of, now=self.now(), lang=self.lang)
            text = self.t(
                "scoring.ok",
                scored=len(report.scored),
                waiting=len(report.waiting_for_data),
                manual=len(report.manual),
            )
            stage_errors: dict[str, str] = {}
            if report.errors:
                stage_errors["scoring"] = self._count_t("scoring.errors", len(report.errors))
                progress(stage, StageStatus.FAILED, f"{text}; {stage_errors['scoring']}")
            else:
                progress(stage, StageStatus.OK, text)
            run.stats = {
                "scored": len(report.scored),
                "hits": sum(1 for o in report.scored if o.result.value == "hit"),
                "misses": sum(1 for o in report.scored if o.result.value == "miss"),
                "inconclusive": sum(1 for o in report.scored if o.result.value == "inconclusive"),
                "waiting_for_data": len(report.waiting_for_data),
                "manual": len(report.manual),
                "errors": len(report.errors),
            }
            run.stage_errors = stage_errors
            run.status = RunStatus.PARTIAL if stage_errors else RunStatus.OK
            run.finished_at = self.now()
            self.store.save_run(run)
            return run.id
        except Exception as exc:
            log.exception("scoring stage %s failed", stage)
            message = self.t("internal", stage=self._label("stage", stage), kind=type(exc).__name__)
            progress(stage, StageStatus.FAILED, message)
            self._fail_run(run, message, {stage: message})
            raise StageFailed(message) from None


__all__ = [
    "MESSAGES",
    "REVIEW_KINDS",
    "Engine",
    "StageFailed",
    "carry_user_status",
    "hedges_in_cooldown",
    "owner_alive",
    "rank_findings",
    "run_async",
]
