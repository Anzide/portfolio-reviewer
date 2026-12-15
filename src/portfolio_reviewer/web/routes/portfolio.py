"""Portfolio pages: Review (the home page), Holdings with its Housekeeping tab,
and Risk with its Hedges tab.

Every page reads one finished review run from the store: the latest one that
has facts, or the run named by ``?run=<id>`` (the run picker on each page sets
it). The stored facts are parsed back into ``ReviewFacts`` and each section
into the report model that produced it (``ExposureReport``, ``RiskReport``,
...), so the templates work with typed objects and a model change breaks the
tests instead of the page. A section that is ``None`` or that no longer parses
is shown as missing with the reason (``ReviewFacts.section_errors``, or why it
could not be read); the rest of the page still renders.

Nothing here changes state. Finding cards link to the alerts module's status
form when that module serves ``POST /alerts/{id}/status``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from pydantic import BaseModel, ValidationError
from starlette.routing import Route

from ...agents.pipeline import MESSAGES as PIPELINE_MESSAGES
from ...analytics.exposure import Breakdown, ExposureReport
from ...analytics.factors import FactorModelReport
from ...analytics.hedging import MESSAGES as HEDGE_MESSAGES
from ...analytics.hedging import HedgeReport, HedgeSuggestion
from ...analytics.housekeeping import HousekeepingReport, registered_checks
from ...analytics.risk import RiskReport
from ...analytics.scenarios import ScenarioReport, ScenarioResult
from ...config import Config
from ...findings.models import Finding, FindingKind, FindingStatus, Severity
from ...i18n import tr
from ...review.models import PositionChange, ReviewFacts, ReviewReport
from ...store.db import Run, RunKind, RunStatus, Store
from .. import render
from ..catalog import LANGS, Translator
from ..deps import get_engine, get_lang, get_t, page
from .shell import needs_setup

router = APIRouter()

# Run kinds whose runs carry facts (scoring runs do not).
REVIEW_KINDS: tuple[RunKind, ...] = (RunKind.DAILY, RunKind.WEEKLY, RunKind.MANUAL)
FINISHED: tuple[RunStatus, ...] = (RunStatus.OK, RunStatus.PARTIAL)
RUN_PICKER_LIMIT = 30  # runs offered in the picker, newest first
BREAKDOWN_DIMENSIONS: tuple[str, ...] = ("asset_class", "sector", "country", "currency")
MAX_BARS = 12  # buckets drawn per breakdown; the rest are summed into one bar
TOP_CONTRIBUTORS = 5
# The latest snapshot is flagged stale when it is older than this many calendar
# days (a Friday snapshot read on the Tuesday after a Monday holiday is 4 days old).
STALE_AFTER_DAYS = 5
SCENARIO_MODES: tuple[str, ...] = ("consistent", "isolated")
SEVERITY_ORDER: tuple[Severity, ...] = (
    Severity.CRITICAL,
    Severity.WARNING,
    Severity.WATCH,
    Severity.INFO,
)
SECTION_MODELS: dict[str, type[BaseModel]] = {
    "exposure": ExposureReport,
    "risk": RiskReport,
    "factors": FactorModelReport,
    "scenarios": ScenarioReport,
    "hedging": HedgeReport,
    "housekeeping": HousekeepingReport,
}

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_ALERT_STATUS_RE = re.compile(r"^/alerts/\{[A-Za-z_][A-Za-z0-9_]*\}/status$")

# -- loading a run -------------------------------------------------------------------


def today() -> date:
    """The local calendar date the staleness check measures from (tests replace it)."""
    return date.today()


@dataclass
class RunContext:
    """One review run as the pages show it."""

    run: Run | None = None  # None: no finished review run exists yet
    facts: ReviewFacts | None = None
    facts_error: str | None = None  # why ``facts`` is None although ``run`` is set
    report: ReviewReport | None = None
    report_error: str | None = None
    runs: list[Run] = field(default_factory=list)  # for the picker, newest first
    latest_id: str | None = None
    sections: dict[str, Any] = field(default_factory=dict)  # name -> parsed model or None
    section_errors: dict[str, str] = field(default_factory=dict)  # name -> reason shown

    @property
    def is_latest(self) -> bool:
        return self.run is not None and self.run.id == self.latest_id

    @property
    def query(self) -> str:
        """``?run=<id>`` for links that keep an earlier run; empty for the latest."""
        return "" if self.run is None or self.is_latest else f"?run={self.run.id}"


def _summary(exc: ValidationError, limit: int = 3) -> str:
    """Field paths and messages only; never the input values."""
    parts = []
    for error in exc.errors(include_input=False, include_url=False)[:limit]:
        loc = ".".join(str(p) for p in error.get("loc", ()))
        parts.append(f"{loc}: {error.get('msg', '')}")
    more = len(exc.errors()) - limit
    return "; ".join(parts) + (f" (+{more})" if more > 0 else "")


def parse_section[M: BaseModel](data: Any, model: type[M]) -> tuple[M | None, str | None]:
    """``model`` from a stored section dict; ``(None, reason)`` when it does not
    validate (facts written by another version of the app)."""
    if data is None:
        return None, None
    try:
        return model.model_validate(data), None
    except ValidationError as exc:
        return None, _summary(exc)


def finished_review_runs(store: Store, limit: int = RUN_PICKER_LIMIT) -> list[Run]:
    """Finished review runs (daily, weekly, manual), newest first."""
    return [r for r in store.runs(limit=limit * 2, kinds=REVIEW_KINDS) if r.status in FINISHED][
        :limit
    ]


def load_run(store: Store, run_id: str | None, t: Translator) -> RunContext:
    """The run to show: ``run_id`` when given (404 when it is not a finished
    review run), else the newest finished review run that has facts."""
    ctx = RunContext(runs=finished_review_runs(store))
    raw: dict[str, Any] | None = None
    for candidate in ctx.runs:
        stored = store.facts(candidate.id)
        if stored is not None:
            ctx.latest_id = candidate.id
            if run_id is None:
                ctx.run, raw = candidate, stored
            break
    if run_id is not None:
        if not _RUN_ID_RE.match(run_id):
            raise HTTPException(404)
        run = store.get_run(run_id)
        if run is None or run.kind not in REVIEW_KINDS or run.status not in FINISHED:
            raise HTTPException(404)
        ctx.run, raw = run, store.facts(run.id)
        if all(r.id != run.id for r in ctx.runs):
            ctx.runs.append(run)
    elif ctx.run is None and ctx.runs:
        ctx.run = ctx.runs[0]  # finished runs exist, none has facts

    if ctx.run is None:
        return ctx
    if raw is None:
        ctx.facts_error = t("portfolio.run.no_facts")
    else:
        ctx.facts, error = parse_section(raw, ReviewFacts)
        if error:
            ctx.facts_error = t("portfolio.run.facts_unreadable", detail=error)
    stored_report = store.report(ctx.run.id)
    if stored_report is not None:
        ctx.report, error = parse_section(stored_report, ReviewReport)
        if error:
            ctx.report_error = t("portfolio.run.report_unreadable", detail=error)

    if ctx.facts is not None:
        ctx.section_errors = dict(ctx.facts.section_errors)
        for name, model in SECTION_MODELS.items():
            parsed, error = parse_section(getattr(ctx.facts, name), model)
            ctx.sections[name] = parsed
            if error:
                ctx.section_errors[name] = t("portfolio.run.section_unreadable", detail=error)
    return ctx


def _run_label(run: Run, t: Translator, lang: str) -> str:
    kind = t(f"shell.jobs.run_kind.{run.kind.value}")
    when = render.fmt_datetime(run.started_at, lang)
    snap = render.fmt_date(run.as_of, lang) if run.as_of else render.MISSING
    return t("portfolio.run.option", kind=kind, when=when, as_of=snap)


def _post_paths(routes: Iterable[Any]) -> Iterable[str]:
    """Paths served with POST, recursing into included routers."""
    for route in routes:
        nested = getattr(route, "original_router", None)
        if nested is not None:
            yield from _post_paths(nested.routes)
        elif isinstance(route, Route) and "POST" in (route.methods or set()):
            yield route.path


def _alerts_status_url(request: Request) -> str | None:
    """Template ``/alerts/{id}/status`` when the alerts module serves it (POST)."""
    if any(_ALERT_STATUS_RE.match(path) for path in _post_paths(request.app.routes)):
        return "/alerts/{id}/status"
    return None


def _common(request: Request, ctx: RunContext, path: str) -> dict[str, Any]:
    t = get_t(request)
    lang = get_lang(request)
    facts = ctx.facts
    return {
        "rv": ctx,
        "facts": facts,
        "sections": ctx.sections,
        "section_errors": ctx.section_errors,
        "ccy": facts.portfolio.base_currency if facts else "USD",
        "stale": bool(
            facts is not None and ctx.is_latest and (today() - facts.as_of).days > STALE_AFTER_DAYS
        ),
        "run_options": [
            {
                "id": r.id,
                "label": _run_label(r, t, lang),
                "selected": ctx.run is not None and r.id == ctx.run.id,
            }
            for r in ctx.runs
        ],  # fmt: skip
        "page_path": path,
        "no_price_source": no_price_source(get_engine(request).config),
    }


def no_price_source(config: Config) -> bool:
    """True when no source of daily prices is switched on: neither the Yahoo
    acknowledgement nor a Tiingo key. Risk, factors, scenarios and hedges then
    cannot be computed, and their "not available" notes say how to fix it."""
    marketdata = config.marketdata
    return not marketdata.yahoo_consent and not (marketdata.api_keys.get("tiingo") or "").strip()


# -- review ----------------------------------------------------------------------------

# The sentences the pipeline appends to a summary it wrote itself (one per
# reason: no backend, models turned off, a quiet daily check, every agent
# failed, editor failure).
_CODE_REASON_KEYS: tuple[str, ...] = tuple(k for k in PIPELINE_MESSAGES if k.startswith("reason."))


def code_summary(report: ReviewReport | None) -> dict[str, Any]:
    """How the summary was written. ``by_code`` is true when the pipeline wrote it
    (no model output, or the editor's text was replaced). ``reason`` is the
    pipeline's own sentence saying why, taken out of ``body`` so the page shows
    it once; ``None`` when the summary carries no known reason sentence."""
    if report is None:
        return {"by_code": False, "reason": None, "body": ""}
    known = {
        tr(PIPELINE_MESSAGES[key], lang).strip() for key in _CODE_REASON_KEYS for lang in LANGS
    }
    paragraphs = report.summary.rstrip().split("\n\n")
    reason = None
    if len(paragraphs) > 1 and paragraphs[-1].strip() in known:
        reason = paragraphs.pop().strip()
    elif paragraphs and paragraphs[-1].strip() in known and not report.llm_used:
        reason = paragraphs.pop().strip()
    return {
        "by_code": reason is not None or not report.llm_used,
        "reason": reason,
        "body": "\n\n".join(paragraphs),
    }


def _finding_sort_key(f: Finding) -> tuple[int, int, int]:
    return (f.rank is None, f.rank or 0, -Severity(f.severity).rank)


def review_view(
    ctx: RunContext, findings: list[Finding], max_top: int, llm_calls: Iterable[Any]
) -> dict[str, Any]:
    """Top findings in the editor's order, the other findings grouped, and the
    agents, failures and notes of the run."""
    by_id = {f.id: f for f in findings}
    if ctx.report is not None and ctx.report.top_finding_ids:
        top = [by_id[i] for i in ctx.report.top_finding_ids if i in by_id]
        top_source = "editor"
    else:
        candidates = [f for f in findings if f.status == FindingStatus.OPEN]
        top = sorted(candidates, key=_finding_sort_key)[:max_top]
        top_source = "severity"
    top_ids = {f.id for f in top}
    rest = [f for f in findings if f.id not in top_ids]
    groups = []
    for kind in FindingKind:
        items = sorted(
            (f for f in rest if f.kind == kind and f.status == FindingStatus.OPEN),
            key=_finding_sort_key,
        )
        if items:
            groups.append({"kind": kind.value, "findings": items})
    closed = sorted(
        (f for f in rest if f.status in (FindingStatus.ACKNOWLEDGED, FindingStatus.DISMISSED)),
        key=_finding_sort_key,
    )
    dropped = [f for f in rest if f.status == FindingStatus.DROPPED_BY_CRITIC]
    # Reported again by a later review: the newest copy is the open one, so
    # these are listed on their own and count as neither open nor closed.
    superseded = sorted(
        (f for f in rest if f.status == FindingStatus.SUPERSEDED), key=_finding_sort_key
    )

    agents: dict[str, dict[str, Any]] = {}
    for call in llm_calls:
        row = agents.setdefault(
            call.agent, {"agent": call.agent, "backends": [], "ok": 0, "failed": 0, "errors": []}
        )
        if call.backend not in row["backends"]:
            row["backends"].append(call.backend)
        if call.ok:
            row["ok"] += 1
        else:
            row["failed"] += 1
            if call.error and call.error not in row["errors"]:
                row["errors"].append(call.error)
    for f in findings:  # agents whose calls were not logged still show their backend
        if f.agent == "rules":
            continue
        row = agents.setdefault(
            f.agent, {"agent": f.agent, "backends": [], "ok": 0, "failed": 0, "errors": []}
        )
        if f.backend and f.backend not in row["backends"]:
            row["backends"].append(f.backend)

    failures: list[dict[str, str]] = []
    if ctx.run is not None:
        if ctx.run.error:
            failures.append({"where": "run", "name": "", "message": ctx.run.error})
        for name, message in ctx.run.stage_errors.items():
            failures.append({"where": "stage", "name": name, "message": message})
    if ctx.report is not None:
        for name, message in ctx.report.agent_errors.items():
            failures.append({"where": "agent", "name": name, "message": message})
    for name, message in ctx.section_errors.items():
        failures.append({"where": "section", "name": name, "message": message})
    return {
        "summary": code_summary(ctx.report),
        "top": top,
        "top_source": top_source,
        "groups": groups,
        "closed": closed,
        "superseded": superseded,
        "dropped": dropped,
        "all_findings": findings,
        "rules_count": sum(1 for f in findings if f.agent == "rules"),
        "agents": sorted(agents.values(), key=lambda a: a["agent"]),
        "failures": failures,
    }


@router.get("/", response_class=HTMLResponse)
def review_page(request: Request, run: str | None = None) -> Response:
    engine = get_engine(request)
    t = get_t(request)
    ctx = load_run(engine.store, run, t)
    if ctx.run is None:
        status = engine.status()
        if needs_setup(status):
            return RedirectResponse("/setup", status_code=303)
        return page(request, "portfolio/review.html", {
            **_common(request, ctx, "/"), "status": status, "view": None,
        })  # fmt: skip
    findings = engine.store.findings(run_id=ctx.run.id)
    view = review_view(
        ctx,
        findings,
        engine.config.review.max_findings_in_summary,
        engine.store.llm_calls(run_id=ctx.run.id),
    )
    view["unconfirmed"] = render.unconfirmed_pages(findings, engine.store.facts(ctx.run.id))
    return page(request, "portfolio/review.html", {
        **_common(request, ctx, "/"),
        "status": engine.status(),
        "view": view,
        "action_url": _alerts_status_url(request),
    })  # fmt: skip


# -- holdings --------------------------------------------------------------------------


def breakdown_bars(breakdown: Breakdown, t: Translator, limit: int = MAX_BARS) -> list[dict]:
    """Bars for one breakdown: the ``limit`` largest buckets, every unclassified
    or unattributed bucket, and the rest summed into one bar."""
    shown: list[dict] = []
    rest_weight = 0.0
    rest_count = 0
    for i, bucket in enumerate(breakdown.buckets):
        flagged = bucket.key.startswith(("unclassified", "unattributed:"))
        if i < limit or flagged:
            shown.append({
                "label": bucket.label,
                "value": bucket.weight,
                "tone": "warning" if flagged and abs(bucket.weight) > 0 else "accent",
            })  # fmt: skip
        else:
            rest_weight += bucket.weight
            rest_count += 1
    if rest_count:
        shown.append({
            "label": t("portfolio.exposure.others", count=rest_count),
            "value": rest_weight,
            "tone": "muted",
        })  # fmt: skip
    return shown


EQUITY_CLASSES = frozenset({"equity", "stock"})


def asset_class_label(value: str | None, t: Translator) -> str:
    """The localized label of an asset class from either vocabulary: the app's
    classification (``treasury_bills``, ``commodity:gold``, ...) or the
    instrument's own class (``etf``, ``bond``, ...). Never the raw key."""
    key = (value or "other").strip().lower()
    if key.startswith("commodity:"):
        kind = key.split(":", 1)[1]
        specific = f"portfolio.asset_class.commodity_{kind}"
        return t(specific) if t.has(specific) else t("portfolio.asset_class.commodity")  # type: ignore[attr-defined]
    label = f"portfolio.asset_class.{key}"
    return t(label) if t.has(label) else t("portfolio.asset_class.other")  # type: ignore[attr-defined]


def holdings_view(ctx: RunContext, t: Translator) -> dict[str, Any]:
    facts = ctx.facts
    if facts is None:
        return {}
    changes: dict[str, PositionChange] = {c.key: c for c in facts.portfolio.changes}
    held = {p.key for p in facts.portfolio.positions}
    rows = []
    for p in facts.portfolio.positions:
        cost = p.market_value - p.unrealized_pnl if p.unrealized_pnl is not None else None
        # Equities show their sector; for funds and other classes a provider
        # "sector" (a T-bill ETF filed under "Financial Services") misleads, so
        # the asset class is shown instead.
        equity = p.asset_class.lower() in EQUITY_CLASSES
        rows.append({
            "p": p,
            "cost": cost,
            "change": changes.get(p.key),
            "equity": equity,
            "class_label": asset_class_label(p.asset_class, t),
        })  # fmt: skip
    closed = [c for c in facts.portfolio.changes if c.key not in held]
    exposure: ExposureReport | None = ctx.sections.get("exposure")
    charts = []
    if exposure is not None:
        for dim in BREAKDOWN_DIMENSIONS:
            breakdown = exposure.breakdowns.get(dim)
            if breakdown is not None:
                charts.append({
                    "dimension": dim,
                    "breakdown": breakdown,
                    "bars": breakdown_bars(breakdown, t),
                })  # fmt: skip
    return {"rows": rows, "closed": closed, "charts": charts, "exposure": exposure}


@router.get("/holdings", response_class=HTMLResponse)
def holdings_page(request: Request, run: str | None = None) -> HTMLResponse:
    engine = get_engine(request)
    t = get_t(request)
    ctx = load_run(engine.store, run, t)
    return page(request, "portfolio/holdings.html", {
        **_common(request, ctx, "/holdings"),
        "view": holdings_view(ctx, t),
        "tab": "holdings",
    })  # fmt: skip


def housekeeping_view(report: HousekeepingReport | None, lang: str) -> dict[str, Any]:
    if report is None:
        return {}
    names = {spec.check_id: tr(spec.description, lang) for spec in registered_checks()}
    groups = []
    for severity in SEVERITY_ORDER:
        items = sorted(
            (r for r in report.results if r.severity == severity),
            key=lambda r: (r.deadline is None, r.deadline, r.check_id),
        )
        if items:
            groups.append({"severity": severity.value, "results": items})
    return {
        "groups": groups,
        "not_evaluated": sorted(report.not_evaluated, key=lambda n: n.check_id),
        "names": names,
        "report": report,
    }


@router.get("/holdings/housekeeping", response_class=HTMLResponse)
def housekeeping_page(request: Request, run: str | None = None) -> HTMLResponse:
    engine = get_engine(request)
    t = get_t(request)
    ctx = load_run(engine.store, run, t)
    return page(request, "portfolio/housekeeping.html", {
        **_common(request, ctx, "/holdings/housekeeping"),
        "view": housekeeping_view(ctx.sections.get("housekeeping"), get_lang(request)),
        "tab": "housekeeping",
    })  # fmt: skip


# -- risk --------------------------------------------------------------------------------


def scenario_groups(report: ScenarioReport | None, mode: str) -> dict[str, list[ScenarioResult]]:
    """Hypothetical results in ``mode`` (consistent or isolated) and the replays."""
    if report is None:
        return {"hypothetical": [], "historical": []}
    return {
        "hypothetical": [r for r in report.results if r.kind == "hypothetical" and r.mode == mode],
        "historical": [r for r in report.results if r.kind == "historical"],
    }


def worst_scenario(report: ScenarioReport | None) -> ScenarioResult | None:
    """The scenario with the lowest computed result: consistent shocks and
    replays that gave a total (isolated shocks repeat the consistent ones)."""
    if report is None:
        return None
    candidates = [
        r
        for r in report.results
        if not r.refused
        and r.pnl_pct is not None
        and (r.kind == "historical" or r.mode == "consistent")
    ]
    return min(candidates, key=lambda r: r.pnl_pct or 0.0) if candidates else None


def risk_view(ctx: RunContext, mode: str) -> dict[str, Any]:
    risk: RiskReport | None = ctx.sections.get("risk")
    contributors: list[Any] = []
    others: list[Any] = []
    if risk is not None:
        ranked = sorted(
            risk.positions,
            key=lambda p: (p.contribution_pct is None, -(p.contribution_pct or 0.0)),
        )
        contributors = ranked[:TOP_CONTRIBUTORS]
        others = ranked[TOP_CONTRIBUTORS:]
    nav = ctx.facts.portfolio.net_liquidation if ctx.facts else None
    monthly_money = (
        risk.typical_monthly_move * nav
        if risk is not None and risk.typical_monthly_move is not None and nav
        else None
    )
    beta_money = risk.beta * nav if risk is not None and risk.beta is not None and nav else None
    # A looser group that has the same members as a cluster would repeat its row.
    shown = {frozenset(c.members) for c in risk.clusters} if risk is not None else set()
    related = (
        [g for g in risk.related_groups if frozenset(g.members) not in shown]
        if risk is not None
        else []
    )
    return {
        "risk": risk,
        "related_groups": related,
        "factors": ctx.sections.get("factors"),
        "scenarios": ctx.sections.get("scenarios"),
        "contributors": contributors,
        "other_positions": others,
        "monthly_money": monthly_money,
        "beta_money": beta_money,
        "mode": mode,
        "groups": scenario_groups(ctx.sections.get("scenarios"), mode),
        "worst": worst_scenario(ctx.sections.get("scenarios")),
    }


@router.get("/risk", response_class=HTMLResponse)
def risk_page(request: Request, run: str | None = None, scenarios: str | None = None) -> Response:
    engine = get_engine(request)
    t = get_t(request)
    mode = scenarios if scenarios in SCENARIO_MODES else "consistent"
    ctx = load_run(engine.store, run, t)
    return page(request, "portfolio/risk.html", {
        **_common(request, ctx, "/risk"),
        "view": risk_view(ctx, mode),
        "tab": "risk",
    })  # fmt: skip


def scenario_titles(report: HedgeReport, scenarios: ScenarioReport | None) -> dict[str, str]:
    """Scenario id -> title, from the hedge report's own scenarios and the run's
    scenario report, so a trigger that names a scenario shows its title."""
    titles = {r.id: r.title for r in scenarios.results} if scenarios is not None else {}
    titles.update({s.id: s.title for s in report.scenarios})
    return titles


def holding_fund(suggestion: HedgeSuggestion) -> str | None:
    """The held fund whose own options are the option alternatives, when the
    target is such a fund (``options_on_holding``); ``None`` otherwise."""
    if not suggestion.options_on_holding:
        return None
    return suggestion.option_instrument or next(
        iter(suggestion.target.members), suggestion.target.label
    )


def suggestion_notes(suggestion: HedgeSuggestion) -> list[str]:
    """The suggestion's notes without the sentences the page already shows
    elsewhere: ``options_note`` (under the alternatives table) and the engine's
    note that the target is a held fund with listed options (the page says it
    in place of the "no fund hedges well enough" sentence)."""
    shown: set[str] = set()
    if suggestion.options_note:
        shown.add(suggestion.options_note.strip())
    fund = holding_fund(suggestion)
    if fund is not None:
        message = HEDGE_MESSAGES["finding.options_on_holding"]
        shown.update(tr(message, lang, symbol=fund).strip() for lang in LANGS)
    return [n for n in suggestion.notes if n.strip() not in shown]


# Codes of the hedge report's notes (``analytics.hedging``, ``RiskNote.code``)
# -> the data flag each is shown with. A partial note says what a number
# leaves out; a not-evaluated one says a trigger or measure was skipped, and
# is listed with the "not evaluated" items even when the report files it as
# a note. Codes not listed here: "not evaluated" in ``not_evaluated``, no
# flag in ``notes``.
HEDGE_NOTE_FLAGS: dict[str, str] = {
    "risk_partial": "partial",
    "beta_partial": "partial",
    "risk_report_no_vol": "partial",
    "risk_unevaluated": "not_evaluated",
    "beta_uncovered": "not_evaluated",
    "risk_report_no_beta": "not_evaluated",
    "risk_benchmark": "not_evaluated",
}


def hedge_notes(report: HedgeReport) -> tuple[list[dict], list[dict]]:
    """``(not evaluated, other notes)``, each item ``{"note", "flag"}``."""
    skipped = [
        {"note": n, "flag": HEDGE_NOTE_FLAGS.get(n.code, "not_evaluated")}
        for n in report.not_evaluated
    ]
    other = []
    for n in report.notes:
        flag = HEDGE_NOTE_FLAGS.get(n.code)
        (skipped if flag == "not_evaluated" else other).append({"note": n, "flag": flag})
    return skipped, other


def hedges_view(report: HedgeReport | None, scenarios: ScenarioReport | None = None) -> dict:
    """The hedge report as the Hedges tab shows it. The standing disclaimer is
    the same on the report and on every suggestion, so the page shows it once,
    collapsed (each distinct text once, should a stored run ever carry several)."""
    if report is None:
        return {}
    shown_ids = {s.target.id for s in report.suggestions}
    others = [a for a in report.targets if a.target.id not in shown_ids]
    disclaimers = list(
        dict.fromkeys(
            d.strip() for d in (report.disclaimer, *(s.disclaimer for s in report.suggestions)) if d
        )
    )
    skipped, other_notes = hedge_notes(report)
    return {
        "report": report,
        "not_evaluated": skipped,
        "report_notes": other_notes,
        "suggestions": report.suggestions,
        "notes": {s.suggestion_id: suggestion_notes(s) for s in report.suggestions},
        "holding_funds": {s.suggestion_id: holding_fund(s) for s in report.suggestions},
        "disclaimers": disclaimers,
        "other_targets": others,
        "scenario_titles": scenario_titles(report, scenarios),
    }


@router.get("/risk/hedges", response_class=HTMLResponse)
def hedges_page(request: Request, run: str | None = None) -> HTMLResponse:
    engine = get_engine(request)
    t = get_t(request)
    ctx = load_run(engine.store, run, t)
    return page(request, "portfolio/hedges.html", {
        **_common(request, ctx, "/risk/hedges"),
        "view": hedges_view(ctx.sections.get("hedging"), ctx.sections.get("scenarios")),
        "tab": "hedges",
    })  # fmt: skip


__all__ = [
    "REVIEW_KINDS",
    "RunContext",
    "breakdown_bars",
    "finished_review_runs",
    "load_run",
    "parse_section",
    "router",
]
