"""What a page handler needs: the engine, the store, the language, the
translation function, the job manager, and ``page()`` to render a template in
the shared layout.

Use them as FastAPI dependencies or call them with the request::

    @router.get("/holdings")
    def holdings(request: Request, engine: EngineDep, t: TDep) -> HTMLResponse:
        facts = latest_facts(engine.store)
        return page(request, "portfolio/holdings.html", {"facts": facts})
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Protocol

from fastapi import Depends, Request
from fastapi.responses import HTMLResponse
from jinja2 import Environment
from markupsafe import Markup

from ..agents.validate import fetched_document_urls
from ..config import Config, ConfigError
from ..i18n import agent_label
from ..jobs import JobKind, JobManager, JobState, JobStatus, Progress
from ..review.models import EngineStatus
from ..store.db import Store
from . import render
from .catalog import DEFAULT_LANG, Catalog, Translator

log = logging.getLogger(__name__)


class EngineProtocol(Protocol):
    """What the web layer uses of ``portfolio_reviewer.engine.Engine``."""

    config: Config
    store: Store

    def status(self) -> EngineStatus: ...

    def llm_status(self, refresh: bool = False) -> tuple[dict[str, dict[str, Any]], list[str]]: ...

    def run_job(self, kind: JobKind, progress: Progress) -> str | None: ...

    def last_run_started(self, kinds: tuple[str, ...]) -> datetime | None: ...

    def save_config(self, config: Config) -> None: ...


class EngineUnavailable(Exception):
    """The engine could not be built (usually a broken ``config.toml``). The
    message is safe to show: it never contains configuration values."""


class _StatusCheck:
    """One ``engine.status()`` call on its own thread (after
    ``engine.llm_status(refresh=True)`` when ``refresh``)."""

    def __init__(self, engine: EngineProtocol, refresh: bool):
        self.done = threading.Event()
        self.result: EngineStatus | None = None
        self.error: BaseException | None = None
        self._thread = threading.Thread(
            target=self._run, args=(engine, refresh), name="web-status", daemon=True
        )
        self._thread.start()

    def _run(self, engine: EngineProtocol, refresh: bool) -> None:
        try:
            if refresh:
                engine.llm_status(refresh=True)
            self.result = engine.status()
        except Exception as exc:
            # Raised again on the request that waits for it (shown as the error page).
            log.warning("the status check failed: %s", type(exc).__name__)
            self.error = exc
        finally:
            self.done.set()

    def wait(self, timeout_s: float) -> EngineStatus | None:
        """The status, or ``None`` while the check is still running."""
        if not self.done.wait(timeout_s):
            return None
        if self.error is not None:
            raise self.error
        return self.result


class StatusProbe:
    """Keeps a slow status check off the request thread.

    The first check of the model backends after the server starts or after the
    settings are saved can take many seconds (a CLI that hangs). The setup and
    settings pages call ``status(engine)``: it waits ``STATUS_WAIT_S`` for a
    fresh ``engine.status()`` and returns ``None`` when it is still running,
    so the page renders "checking…" and the script fills it in once
    ``pending()`` is false. A check that is still running is joined, never
    started twice; ``recheck(engine)`` starts a new one that first re-checks
    every backend (``engine.llm_status(refresh=True)``)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._check: _StatusCheck | None = None

    def _current(self, engine: EngineProtocol, refresh: bool = False) -> _StatusCheck:
        with self._lock:
            check = self._check
            if refresh or check is None or check.done.is_set():
                check = _StatusCheck(engine, refresh)
                self._check = check
            return check

    def status(self, engine: EngineProtocol, wait_s: float | None = None) -> EngineStatus | None:
        return self._current(engine).wait(STATUS_WAIT_S if wait_s is None else wait_s)

    def recheck(self, engine: EngineProtocol) -> None:
        self._current(engine, refresh=True)

    def forget(self) -> None:
        """Drop the running check (its result describes settings just replaced)."""
        with self._lock:
            self._check = None

    def pending(self) -> bool:
        with self._lock:
            return self._check is not None and not self._check.done.is_set()


# How long a page waits for the status before it renders "checking…".
STATUS_WAIT_S = 1.0


@dataclass(frozen=True)
class NavItem:
    key: str  # stable id, also the catalogue key ``shell.nav.<key>``
    path: str


@dataclass
class ShellState:
    """Per-app state, stored on ``app.state.shell``."""

    home: Path
    engine_factory: Callable[[], EngineProtocol]
    jobs: JobManager | None
    catalog: Catalog
    env: Environment
    nav: list[NavItem] = field(default_factory=list)  # entries whose page exists
    static_version: str = ""
    scheduler_started: bool = False  # set once the scheduler has been started in this process
    # Set when the app started while the engine could not be built (a broken
    # config.toml): the scheduler then starts on the first successful build.
    scheduler_deferred: bool = False
    status_probe: StatusProbe = field(default_factory=StatusProbe)
    _engine: EngineProtocol | None = None
    _engine_lock: threading.Lock = field(default_factory=threading.Lock)

    def engine(self) -> EngineProtocol:
        """The one engine of this process, built on first use."""
        if self._engine is not None:
            return self._engine
        start_scheduler = False
        with self._engine_lock:
            if self._engine is None:
                self._engine = self._build_engine()
                start_scheduler = self.scheduler_deferred
                self.scheduler_deferred = False
            engine = self._engine
        if start_scheduler:
            self._start_deferred_scheduler(engine)
        return engine

    def _build_engine(self) -> EngineProtocol:
        try:
            return self.engine_factory()
        except ConfigError as exc:
            # The message names the file, the line or the field paths, never a
            # value; the cause is dropped so no traceback carries the input.
            raise EngineUnavailable(str(exc)) from None
        except Exception as exc:
            log.exception("the engine could not be started")
            raise EngineUnavailable(type(exc).__name__) from exc

    def _start_deferred_scheduler(self, engine: EngineProtocol) -> None:
        schedule = engine.config.schedule
        if self.jobs is None or not schedule.enabled:
            return
        self.jobs.start_scheduler(schedule)
        self.scheduler_started = True
        log.info("scheduler started now that the configuration can be read")


# -- dependencies --------------------------------------------------------------


def get_shell(request: Request) -> ShellState:
    return request.app.state.shell


def get_engine(request: Request) -> EngineProtocol:
    """The engine; raises ``EngineUnavailable`` (rendered as an error page)."""
    return get_shell(request).engine()


def get_store(request: Request) -> Store:
    return get_engine(request).store


def get_config(request: Request) -> Config:
    """The effective configuration (environment overrides applied)."""
    return get_engine(request).config


def get_lang(request: Request) -> str:
    """The UI language from ``config.general.language``; English when the engine
    is unavailable."""
    try:
        return get_engine(request).config.general.language
    except EngineUnavailable:
        return DEFAULT_LANG


def get_t(request: Request) -> Translator:
    return get_shell(request).catalog.translator(get_lang(request))


def get_jobs(request: Request) -> JobManager:
    jobs = get_shell(request).jobs
    if jobs is None:  # create_app always sets one; this guards a misconfigured app
        raise EngineUnavailable("no job manager")
    return jobs


def get_csrf_token(request: Request) -> str:
    return request.state.csrf_token


EngineDep = Annotated[EngineProtocol, Depends(get_engine)]
StoreDep = Annotated[Store, Depends(get_store)]
ConfigDep = Annotated[Config, Depends(get_config)]
LangDep = Annotated[str, Depends(get_lang)]
TDep = Annotated[Translator, Depends(get_t)]
JobsDep = Annotated[JobManager, Depends(get_jobs)]


# -- job panel -------------------------------------------------------------------


def _job_dict(job: JobState, t: Translator, lang: str) -> dict[str, Any]:
    stages = []
    for stage in job.stages:
        key = f"shell.jobs.stage.{stage.name}"
        if t.has(key):  # type: ignore[attr-defined]
            label = t(key)
        elif stage.name.startswith("agent:"):
            # The pipeline reports each agent as "agent:<role>".
            role = agent_label(stage.name.split(":", 1)[1], lang)
            label = f"{role} agent"
        else:
            label = stage.name
        stages.append({
            "name": stage.name,
            "label": label,
            "status": stage.status.value,
            "status_label": t(f"shell.jobs.stage_status.{stage.status.value}"),
            "message": stage.message,
        })  # fmt: skip
    when = render.fmt_datetime(job.finished_at or job.started_at, lang)
    return {
        "id": job.id,
        "kind": job.kind.value,
        "kind_label": t(f"shell.jobs.kind.{job.kind.value}"),
        "status": job.status.value,
        "status_label": t(f"shell.jobs.status.{job.status.value}"),
        "started": render.fmt_datetime(job.started_at, lang),
        "finished": render.fmt_datetime(job.finished_at, lang) if job.finished_at else "",
        "summary": t(f"shell.jobs.summary.{job.status.value}", time=when),
        "run_id": job.run_id,
        "error": job.error,
        "stages": stages,
    }


def job_view(jobs: JobManager | None, t: Translator, lang: str) -> dict[str, Any]:
    """What the job panel shows: the running job, else the last finished one.
    The same dict is the JSON that the panel's script polls."""
    current = jobs.current() if jobs is not None else None
    job = current or (jobs.last() if jobs is not None else None)
    return {
        "running": current is not None,
        "job": _job_dict(job, t, lang) if job else None,
        "ok": job is not None and job.status in (JobStatus.OK, JobStatus.PARTIAL),
    }


# -- rendering -------------------------------------------------------------------


def template_context(request: Request, lang: str | None = None) -> dict[str, Any]:
    """The variables every template gets: ``t``, ``lang``, ``csrf_token``, the
    navigation, formatting functions bound to the language, and the agent
    text and evidence link helpers (``agent_md``, ``evidence_url``)."""
    shell = get_shell(request)
    lang = lang or get_lang(request)
    t = shell.catalog.translator(lang)
    jobs_view = job_view(shell.jobs, t, lang)
    path = request.url.path
    active = ""
    for item in shell.nav:
        if path == item.path or (item.path != "/" and path.startswith(item.path + "/")):
            active = item.key
    try:
        base_ccy = get_engine(request).config.general.base_currency
    except EngineUnavailable:
        base_ccy = "USD"

    def fact_label(label: str) -> str:
        """An evidence label; an internal field name gets its readable name."""
        if not render.is_raw_key(label):
            return label
        key = "common.fact." + label
        return t(key) if t.has(key) else label.replace("_", " ")  # type: ignore[attr-defined]

    documents = RunDocuments(request)
    return {
        "request": request,
        "t": t,
        "fact_label": fact_label,
        "fact_value": lambda ref, text: render.fmt_fact(ref, text, base_ccy, lang),
        "lang": lang,
        "csrf_token": getattr(request.state, "csrf_token", ""),
        "nav": shell.nav,
        "nav_active": active,
        "job_running": jobs_view["running"],
        "jobs_view": jobs_view,
        "static_version": shell.static_version,
        "md": render.markdown,
        "agent_md": _agent_markdown(documents),
        "evidence_url": lambda ev, finding: render.evidence_url(ev, documents(finding.run_id)),
        "num": lambda v, digits=2, signed=False: render.fmt_number(v, digits, lang, signed=signed),
        "pct": lambda v, digits=1, signed=False: render.fmt_percent(v, digits, lang, signed=signed),
        "money": lambda v, currency="USD", digits=0, signed=False: render.fmt_money(
            v, currency, digits, lang, signed=signed
        ),
        "date": lambda v, short=False: render.fmt_date(v, lang, short=short),
        "datetime": lambda v: render.fmt_datetime(v, lang),
        "iso_date": render.iso_date,
        "MISSING": render.MISSING,
    }


class RunDocuments:
    """Run id -> the URLs of the documents the app fetched for that run
    (``agents.validate.fetched_document_urls``), read from the run's stored
    facts at most once per page. A run without stored facts has none."""

    def __init__(self, request: Request):
        self._request = request
        self._urls: dict[str, frozenset[str]] = {}

    def __call__(self, run_id: str) -> frozenset[str]:
        if run_id not in self._urls:
            try:
                facts = get_engine(self._request).store.facts(run_id)
            except EngineUnavailable:
                facts = None
            self._urls[run_id] = fetched_document_urls(facts) if facts else frozenset()
        return self._urls[run_id]


def _agent_markdown(documents: RunDocuments) -> Callable[[str | None, Any], Markup]:
    def agent_md(text: str | None, source: Any) -> Markup:
        """Markdown an agent wrote, about the alert ``source`` (or a list of
        alerts, for the summary): only their linked document evidence URLs
        (``render.evidence_links``) stay clickable."""
        findings = [source] if hasattr(source, "evidence") else list(source or ())
        return render.markdown(text, render.evidence_links(findings, documents))

    return agent_md


# The neutral label the engine gives every account inside the facts.
NEUTRAL_ACCOUNT_LABELS = frozenset({"account-1"})


def account_ids(request: Request) -> list[str]:
    """Account numbers this app knows, to be kept off every page: stored
    snapshots and the account settings. Empty when the engine is unavailable."""
    try:
        engine = get_engine(request)
    except EngineUnavailable:
        return []
    broker = engine.config.broker
    ids = [*engine.store.account_ids(), broker.ibkr_flex.account_id, broker.csv.account_id]
    return [
        a for a in ids
        if a and a not in NEUTRAL_ACCOUNT_LABELS and render.looks_like_account_number(a)
    ]  # fmt: skip


def redact(request: Request, text: str, lang: str | None = None) -> str:
    """``text`` with the broker account numbers replaced by a neutral label."""
    t = get_shell(request).catalog.translator(lang or get_lang(request))
    return render.redact_accounts(text, account_ids(request), t("common.account_hidden"))


def page(
    request: Request,
    template: str,
    context: dict[str, Any] | None = None,
    *,
    status_code: int = 200,
    lang: str | None = None,
) -> HTMLResponse:
    """Render ``template`` (which extends ``base.html``) with the shared context
    plus ``context``."""
    shell = get_shell(request)
    variables = template_context(request, lang)
    variables.update(context or {})
    html = shell.env.get_template(template).render(variables)
    return HTMLResponse(redact(request, html, variables["lang"]), status_code=status_code)
