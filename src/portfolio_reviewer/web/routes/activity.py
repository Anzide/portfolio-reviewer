"""Activity pages: events, theses, alerts (findings and their scorecard) and runs.

Data sources
------------
* **Holdings** come from the latest stored snapshot. A holding's weight is the
  sum of its positions' base-currency market values over net liquidation,
  per market symbol (options count under their underlying); it is used to
  order rows and is shown with the snapshot date.
* **Events** are read from the store, so the page shows what the last event
  refresh wrote, not only what the last review run saw. The window follows
  ``config.review.events_ahead_days`` / ``events_back_days`` and the split rule
  of ``EventService.upcoming`` / ``recent``: an event dated today is upcoming
  until it has occurred. Upcoming events are those of held names plus
  market-wide ones (macro releases); recent events are those of held names
  plus market-wide stress signals. Without a snapshot every stored event in
  the window is shown. Market-wide rows below ``MARKET_MIN_SEVERITY`` and
  Treasury bill auctions (``events.macro.is_bill_auction``) are hidden unless
  the user asks for all (``?market=all``); held names are never filtered by
  severity. Two rules apply to every event read from the store or from a
  run's facts (``events.service.visible_view``, as everywhere the app reads
  stored events): retired projections (``payload["superseded_by"]``) are
  never shown, and neither are rows of a consent-gated source whose switch
  is off now (headline feeds without ``config.events.news_feeds_consent``,
  Yahoo-based sources without ``config.marketdata.yahoo_consent``), so
  withdrawing consent also hides what those sources stored earlier, and a
  date conflict that only such a source caused. Source states come from
  ``events.source_status`` with the last refresh report.
* **Next dates** (the first section of the events page): each holding's next
  earnings and ex-dividend date, however far ahead, from the latest run's
  ``events.next_dates``, with the store filling what the run lacks.
* **Theses**, **findings**, **outcomes**, **runs** and **LLM calls** are read
  from the store; the scorecard is built from all stored findings and
  outcomes with the scorecard's defaults. The alerts list shows each ongoing
  issue once: the store marks older copies of an issue a later review
  reported again ``superseded``, a filter of its own. Costs the app
  estimated (``cost_basis="estimate"``) are shown apart, marked estimated,
  and never added to the reported cost.
* **Facts** of the latest finished review run supply ``section_errors``; a
  finding's detail page resolves its fact references against the facts of
  the run that produced it.

Writes
------
Every change is a POST with the shell's CSRF token, followed by a 303
redirect: thesis create / edit / deactivate / reactivate / delete, finding
status (acknowledged, dismissed, open again) and the user's own outcome for
findings whose verification metric is ``manual``. Findings the critic dropped
keep their status, so the scorecard's critic statistics stay true, and
superseded copies keep theirs too: the newest copy carries the status.
"""

from __future__ import annotations

import logging
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any
from urllib.parse import urlencode

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from pydantic import ValidationError
from starlette.datastructures import FormData

from ...agents.factsheet import FactIndex, facts_data
from ...agents.validate import fetched_document_urls
from ...config import Config
from ...events import SourceStatus, source_status
from ...events.macro import is_bill_auction
from ...events.models import DateStatus, Event, EventSeverity, EventType
from ...events.service import (
    REPORT_CACHE_KEY,
    REPORT_CACHE_NAMESPACE,
    SAME_REPORT_DAYS,
    RefreshReport,
    earnings_rank,
    visible_view,
)
from ...findings.models import (
    PORTFOLIO_SUBJECT,
    EvidenceKind,
    Finding,
    FindingKind,
    FindingOutcome,
    FindingStatus,
    Metric,
    OutcomeResult,
    Severity,
)
from ...findings.scorecard import GroupStats, build_scorecard
from ...models import AssetClass, PortfolioSnapshot
from ...review.models import ReviewFacts, ReviewReport
from ...store.db import Run, RunKind, Store, new_id, utcnow
from ...thesis.checks import parse_comparator, theses_due_for_review
from ...thesis.models import (
    ConditionKind,
    InvalidationCondition,
    QuantMetric,
    Thesis,
    ThesisCheck,
)
from ...thesis.service import (
    ConditionDraft,
    ThesisValidationError,
    create_thesis,
    deactivate_thesis,
    reactivate_thesis,
    update_thesis,
)
from .. import render
from ..catalog import Translator
from ..deps import get_engine, get_lang, get_t, page

log = logging.getLogger(__name__)

router = APIRouter()

REVIEW_KINDS: tuple[RunKind, ...] = (RunKind.DAILY, RunKind.WEEKLY, RunKind.MANUAL)
RUNS_SHOWN = 50
FINDINGS_SHOWN = 300
SCORED_SHOWN = 100
NEXT_DUE_SHOWN = 10
CHECKS_SHOWN = 50
# Market-wide events below this severity (Treasury bill auctions and other
# routine releases) are hidden from the calendar unless the user asks for all.
MARKET_MIN_SEVERITY = EventSeverity.LOW
# Event types listed in the "next dates" section, in column order.
NEXT_DATE_TYPES: tuple[EventType, ...] = (EventType.EARNINGS, EventType.DISTRIBUTION)
# The snapshot behind the weights is flagged stale after this many calendar days
# (the portfolio pages use the same limit).
STALE_AFTER_DAYS = 5
MAX_CONDITION_ROWS = 20
MAX_NOTE_CHARS = 500

_SYMBOL_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-^=]{0,14}$")
_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
_DONE_RE = re.compile(r"^[a-z_]{1,32}$")

# Event severity -> the severity colour class it is shown with.
EVENT_SEVERITY_TONE: dict[str, str] = {
    "critical": "critical",
    "high": "warning",
    "medium": "watch",
    "low": "info",
    "info": "info",
}

# Metrics whose thresholds are fractions, edited as percentages in the form.
FRACTION_METRICS = frozenset(
    {
        QuantMetric.WEIGHT,
        QuantMetric.DRAWDOWN_FROM_COST,
        QuantMetric.DRAWDOWN_FROM_HIGH,
        QuantMetric.RELATIVE_RETURN_SINCE_START,
    }
)
# The thesis service's ranges, in the units the form uses (percent; price > 0).
# Checked here first so the message speaks in those units.
_PERCENT_RANGES: dict[QuantMetric, tuple[float | None, float | None]] = {
    QuantMetric.WEIGHT: (-100.0, 100.0),
    QuantMetric.DRAWDOWN_FROM_COST: (-100.0, None),
    QuantMetric.DRAWDOWN_FROM_HIGH: (-100.0, 0.0),
    QuantMetric.RELATIVE_RETURN_SINCE_START: (-200.0, 200.0),
}
COMPARATOR_SIGN = {"lt": "<", "le": "≤", "gt": ">", "ge": "≥"}

# Thesis state order on the overview (most urgent first).
_STATE_RANK = {
    "none": 0,
    "broken": 1,
    "weakened": 2,
    "review_due": 3,
    "unknown": 4,
    "unchecked": 5,
    "intact": 6,
}


def today() -> date:
    """The local calendar date the pages measure windows from (tests replace it)."""
    return date.today()


# -- shared helpers ------------------------------------------------------------------


@dataclass(frozen=True)
class Holding:
    symbol: str  # market symbol (the underlying for options)
    name: str | None
    weight: float | None  # signed market value / net liquidation; None if NLV <= 0


def holdings_of(snapshot: PortfolioSnapshot | None) -> list[Holding]:
    """Non-cash holdings by market symbol, largest absolute weight first."""
    if snapshot is None:
        return []
    nlv = snapshot.net_liquidation
    values: dict[str, float] = defaultdict(float)
    names: dict[str, str | None] = {}
    for p in snapshot.positions:
        inst = p.instrument
        if inst.asset_class is AssetClass.CASH or abs(p.quantity) <= 1e-9:
            continue
        symbol = inst.market_symbol
        values[symbol] += p.market_value_base
        if not inst.is_option and names.get(symbol) is None:
            names[symbol] = inst.name
        names.setdefault(symbol, None)
    usable = math.isfinite(nlv) and nlv > 0
    out = [
        Holding(
            symbol=s,
            name=names.get(s),
            weight=(v / nlv if usable and math.isfinite(v) else None),
        )
        for s, v in values.items()
    ]
    return sorted(out, key=lambda h: (h.weight is None, -abs(h.weight or 0.0), h.symbol))


@dataclass
class LatestFacts:
    run: Run | None = None
    facts: ReviewFacts | None = None
    unreadable: bool = False  # stored, but does not match the facts model

    @property
    def section_errors(self) -> dict[str, str]:
        return self.facts.section_errors if self.facts is not None else {}


def latest_facts(store: Store) -> LatestFacts:
    """The facts of the latest finished review run (daily, weekly or manual)."""
    run = store.latest_run(kinds=REVIEW_KINDS)
    if run is None:
        return LatestFacts()
    data = store.facts(run.id)
    if data is None:
        return LatestFacts(run=run)
    try:
        return LatestFacts(run=run, facts=ReviewFacts.model_validate(data))
    except ValidationError:
        return LatestFacts(run=run, unreadable=True)


def key_symbol(instrument_key: str) -> str | None:
    """The market symbol inside an ``Instrument.key`` (None for cash)."""
    key = instrument_key.strip().upper()
    if not key or key.startswith("CASH."):
        return None
    if ":" in key:
        key = key.split(":", 1)[1]
    return key.split(" ", 1)[0] or None


def finding_symbols(finding: Finding) -> list[str]:
    """Holdings a finding concerns: its instrument keys and its verification subject."""
    out: list[str] = []
    for key in finding.instrument_keys:
        symbol = key_symbol(key)
        if symbol and symbol not in out:
            out.append(symbol)
    spec = finding.verification
    if spec is not None and spec.subject.upper() != PORTFOLIO_SUBJECT:
        subject = spec.subject.upper()
        if subject not in out:
            out.append(subject)
    return out


def local_path(value: Any, default: str) -> str:
    """``value`` when it is a path on this server, else ``default``."""
    if isinstance(value, str) and value.startswith("/") and not value.startswith("//"):
        if not any(ch in value for ch in "\\\r\n"):
            return value
    return default


def _done_flag(request: Request) -> str:
    value = request.query_params.get("done", "")
    return value if _DONE_RE.fullmatch(value) else ""


def _redirect(path: str) -> RedirectResponse:
    return RedirectResponse(path, status_code=303)


def _form_text(form: FormData, name: str, limit: int = 10_000) -> str:
    raw = form.get(name)
    return raw.strip()[:limit] if isinstance(raw, str) else ""


def plain_number(value: float) -> str:
    """A number as a form shows it: up to 4 decimals, no trailing zeros."""
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"


def parse_number(text: str) -> float | None:
    """'1,234.5' or '-25%' -> float; None when blank. Raises ValueError when not a
    finite number."""
    cleaned = text.replace(",", "").replace("%", "").replace("−", "-").strip()
    if not cleaned:
        return None
    number = float(cleaned)
    if not math.isfinite(number):
        raise ValueError(text)
    return number


def _parse_date(text: str) -> date | None:
    """ISO date or None when blank; raises ValueError when malformed."""
    return date.fromisoformat(text) if text else None


# -- events ----------------------------------------------------------------------------


@dataclass
class EventRow:
    event: Event
    symbols: list[str]
    weight: float | None  # largest absolute weight among the held symbols it concerns
    url: str | None
    items: list[str]
    tone: str  # severity colour class
    flags: list[str]  # data-quality flags: estimated, not_evaluated, ...
    conflict: bool  # providers disagree on the date

    @property
    def market_wide(self) -> bool:
        return self.event.is_market_wide


def visible_events(events: Iterable[Event], config: Config) -> list[Event]:
    """``events`` as a page may show them (``events.service.visible_view``):
    retired projections and rows of a consent-gated source whose switch is
    off now are left out, and what such a source contributed to a merged row
    (its provider view, a date conflict it caused) is taken out too."""
    return [view for e in events if (view := visible_view(e, config)) is not None]


def event_row(event: Event, weights: Mapping[str, float | None]) -> EventRow:
    symbols = list(event.symbols) or ([event.symbol] if event.symbol else [])
    held = [abs(w) for s in symbols if (w := weights.get(s)) is not None]
    items_raw = event.payload.get("items")
    items = [str(i) for i in items_raw] if isinstance(items_raw, list) else []
    flags: list[str] = []
    if event.date_status is DateStatus.ESTIMATED:
        flags.append("estimated")
    if event.payload.get("not_evaluated"):
        flags.append("not_evaluated")
    return EventRow(
        event=event,
        symbols=symbols,
        weight=max(held) if held else None,
        url=render.safe_url(event.url),
        items=items,
        tone=EVENT_SEVERITY_TONE.get(event.severity.value, "info"),
        flags=flags,
        conflict=bool(event.payload.get("conflict")),
    )


def _upcoming_order(row: EventRow) -> tuple[Any, ...]:
    moment = row.event.time or datetime.min.replace(tzinfo=UTC)
    return (row.market_wide, -(row.weight or 0.0), moment, -row.event.severity.rank, row.event.id)


def _recent_order(row: EventRow) -> tuple[Any, ...]:
    return (
        -row.event.severity.rank,
        -row.event.date.toordinal(),
        -(row.weight or 0.0),
        row.event.id,
    )


@dataclass
class SourceRow:
    name: str
    label: str
    state: str  # ok, partial, failing, not_run, needs_consent, needs_key, needs_contact, disabled
    tone: str
    detail: str
    new_events: int | None
    updated_events: int | None
    notice: str | None = None  # attribution the source's terms require while it runs


_SOURCE_TONE = {
    "ok": "ok",
    "partial": "warn",
    "failing": "bad",
    "not_run": "muted",
    "needs_consent": "warn",
    "needs_key": "warn",
    "needs_contact": "warn",
    "disabled": "muted",
}


def source_rows(config: Config, report: RefreshReport | None) -> list[SourceRow]:
    """Each event source with its state: what blocks it now (from the current
    settings) wins over how the last refresh went."""
    rows = []
    for status in source_status(config, report):
        rows.append(_source_row(status, report))
    return rows


def _source_row(status: SourceStatus, report: RefreshReport | None) -> SourceRow:
    run = report.source(status.name) if report is not None else None
    if status.state != "ready":
        state, detail = status.state, status.state_text
    elif run is None:
        state, detail = "not_run", ""
    elif run.status.value == "partial":
        state, detail = "partial", run.detail or " ".join(run.notes)
    elif run.ok:
        state, detail = "ok", run.detail
    else:
        state, detail = "failing", run.detail or " ".join(run.notes)
    return SourceRow(
        name=status.name,
        label=status.label,
        state=state,
        tone=_SOURCE_TONE[state],
        detail=detail,
        new_events=run.new_events if run is not None else None,
        updated_events=run.updated_events if run is not None else None,
        notice=status.notice if status.state == "ready" else None,
    )


def last_refresh(store: Store) -> RefreshReport | None:
    """The event service's last refresh report (None when absent or unreadable)."""
    data = store.cache_get(REPORT_CACHE_NAMESPACE, REPORT_CACHE_KEY)
    if data is None:
        return None
    try:
        return RefreshReport.model_validate(data)
    except ValidationError:
        return None


def snapshot_age(snapshot: PortfolioSnapshot | None, day: date) -> int | None:
    """Days since the snapshot when it is older than ``STALE_AFTER_DAYS``, else None."""
    if snapshot is None:
        return None
    age = (day - snapshot.as_of).days
    return age if age > STALE_AFTER_DAYS else None


@dataclass
class NextDateRow:
    """One holding with its next earnings date and next ex-dividend date."""

    symbol: str
    name: str | None
    dates: dict[str, Event | None]  # EventType value -> the next event, if known


def _facts_next_dates(facts: ReviewFacts | None) -> list[Event]:
    if facts is None:
        return []
    out = []
    for item in facts.events.next_dates:
        try:
            out.append(Event.model_validate(item))
        except ValidationError:
            # Written by another version of the app: the store fills the gap.
            log.warning("events.next_dates: a stored row does not match the Event model")
    return out


def next_date_rows(
    holdings: list[Holding], facts: ReviewFacts | None, store: Store, day: date, config: Config
) -> list[NextDateRow]:
    """The next earnings and ex-dividend date of every holding, however far
    ahead. The latest run's ``events.next_dates`` come first; the store fills
    what they lack (a holding added since, or a run without that section). A
    date already passed or marked occurred is never "next", and only rows
    that ``visible_events`` keeps are used."""
    held = {h.symbol for h in holdings}

    def upcoming(events: Iterable[Event]) -> dict[tuple[str, EventType], Event]:
        found: dict[tuple[str, EventType], list[Event]] = defaultdict(list)
        for e in visible_events(events, config):
            if e.type not in NEXT_DATE_TYPES or e.date < day:
                continue
            if e.date_status is DateStatus.OCCURRED:
                continue
            for symbol in e.symbols or ([e.symbol] if e.symbol else []):
                if symbol in held:
                    found[(symbol, e.type)].append(e)
        best: dict[tuple[str, EventType], Event] = {}
        for key, events_of in found.items():
            first = min(e.date for e in events_of)
            if key[1] is EventType.EARNINGS:
                # Rows of several providers for the same coming report: the
                # event service's precedence (confirmed before estimated).
                same = [e for e in events_of if (e.date - first).days <= SAME_REPORT_DAYS]
                best[key] = max(same, key=lambda e: (earnings_rank(e), -e.date.toordinal()))
            else:
                best[key] = min(events_of, key=lambda e: (e.date, e.id))
        return best

    chosen = upcoming(_facts_next_dates(facts))
    stored = upcoming(
        store.events(symbols=held, start=day, types=NEXT_DATE_TYPES, include_market_wide=False)
    )
    for key, event in stored.items():
        chosen.setdefault(key, event)
    return [
        NextDateRow(
            symbol=h.symbol,
            name=h.name,
            dates={t.value: chosen.get((h.symbol, t)) for t in NEXT_DATE_TYPES},
        )
        for h in holdings
    ]


def _events_url(symbol: str, type_value: str, market_all: bool) -> str:
    params = {"symbol": symbol, "type": type_value, "market": "all" if market_all else ""}
    query = urlencode({k: v for k, v in params.items() if v})
    return "/events" + (f"?{query}" if query else "")


@router.get("/events", response_class=HTMLResponse)
def events_page(request: Request) -> HTMLResponse:
    engine = get_engine(request)
    store, config = engine.store, engine.config
    day = today()
    snapshot = store.latest_snapshot()
    holdings = holdings_of(snapshot)
    weights = {h.symbol: h.weight for h in holdings}
    held = set(weights)

    symbol = request.query_params.get("symbol", "").strip().upper()
    if symbol not in held:
        symbol = ""
    type_value = request.query_params.get("type", "")
    event_type = EventType(type_value) if type_value in EventType._value2member_map_ else None
    market_all = request.query_params.get("market") == "all"

    ahead = config.review.events_ahead_days
    back = config.review.events_back_days
    end = day + timedelta(days=ahead)
    start = day - timedelta(days=back)

    def hidden(e: Event) -> bool:
        """A routine market-wide row the user has not asked to see."""
        if symbol or market_all or not e.is_market_wide:
            return False
        return e.severity.rank < MARKET_MIN_SEVERITY.rank or is_bill_auction(e)

    def shown(e: Event) -> bool:
        if symbol:
            return e.applies_to({symbol})
        if hidden(e):
            return False
        return not held or e.applies_to(held) or e.is_market_wide

    # Both windows before the type filter: the type choices count what is there.
    upcoming_all = [
        e
        for e in visible_events(store.events(start=day, end=end), config)
        if e.date_status is not DateStatus.OCCURRED
        and not (e.type is EventType.OPTION_EXPIRY and e.payload.get("held") is False)
    ]
    recent_all = [
        e
        for e in visible_events(store.events(start=start, end=day), config)
        if (e.date < day or e.date_status is DateStatus.OCCURRED)
        and (not e.is_market_wide or e.type is EventType.STRESS_SIGNAL)
    ]
    type_counts: dict[str, int] = defaultdict(int)
    for e in upcoming_all + recent_all:
        if shown(e):
            type_counts[e.type.value] += 1

    def of_type(e: Event) -> bool:
        return event_type is None or e.type is event_type

    hidden_market = sum(1 for e in upcoming_all + recent_all if of_type(e) and hidden(e))
    days: dict[date, list[EventRow]] = defaultdict(list)
    for e in upcoming_all:
        if of_type(e) and shown(e):
            days[e.date].append(event_row(e, weights))
    calendar = [(d, sorted(days[d], key=_upcoming_order)) for d in sorted(days)]
    recent = sorted(
        (event_row(e, weights) for e in recent_all if of_type(e) and shown(e)),
        key=_recent_order,
    )
    type_choices = [
        {
            "value": t.value,
            "count": type_counts.get(t.value, 0),
            "url": _events_url(symbol, t.value, market_all),
        }
        for t in EventType
        if type_counts.get(t.value) or t is event_type
    ]
    holding_choices = [
        {
            "value": h.symbol,
            "url": _events_url(h.symbol, event_type.value if event_type else "", market_all),
        }
        for h in holdings
    ]

    report = last_refresh(store)
    latest = latest_facts(store)
    return page(
        request,
        "activity/events.html",
        {
            "today": day,
            "window_end": end,
            "ahead_days": ahead,
            "back_days": back,
            "window_start": start,
            "calendar": calendar,
            "recent": recent,
            "holdings": holdings,
            "snapshot_as_of": snapshot.as_of if snapshot else None,
            "snapshot_age": snapshot_age(snapshot, day),
            "next_dates": next_date_rows(holdings, latest.facts, store, day, config),
            "next_date_types": [t.value for t in NEXT_DATE_TYPES],
            "market_all": market_all,
            "hidden_market": hidden_market,
            "market_toggle_url": _events_url(
                symbol, event_type.value if event_type else "", not market_all
            ),
            "filter_symbol": symbol,
            "filter_type": event_type.value if event_type else "",
            "type_choices": type_choices,
            "all_types_url": _events_url(symbol, "", market_all),
            "holding_choices": holding_choices,
            "all_holdings_url": _events_url("", event_type.value if event_type else "", market_all),
            "sources": (sources := source_rows(config, report)),
            # Events carry a source id; the page shows the source's name.
            "source_labels": {s.name: s.label for s in sources},
            "refresh": report,
            "latest": latest,
            "filtered": bool(symbol or event_type),
        },
    )


# -- theses ----------------------------------------------------------------------------


@dataclass
class ThesisRow:
    symbol: str
    name: str | None
    weight: float | None
    held: bool
    thesis: Thesis | None
    check: ThesisCheck | None
    state: str  # none, intact, weakened, broken, unknown (data missing), unchecked
    review_due: bool

    @property
    def rank(self) -> int:
        if self.state in ("broken", "weakened", "none"):
            return _STATE_RANK[self.state]
        if self.review_due:
            return _STATE_RANK["review_due"]
        return _STATE_RANK[self.state]


def thesis_state(check: ThesisCheck | None) -> str:
    if check is None:
        return "unchecked"
    return check.verdict.value


def thesis_rows(store: Store, holdings: list[Holding], day: date) -> list[ThesisRow]:
    """One row per held symbol without an active thesis and one per active thesis
    (a thesis whose symbol is no longer held is marked so). Most urgent first:
    no thesis, broken, weakened, review due, unknown, not checked, intact; then
    by weight."""
    active = store.theses(active_only=True)
    due = {t.id for t in theses_due_for_review(active, day)}
    by_symbol: dict[str, list[Thesis]] = defaultdict(list)
    for t in active:
        by_symbol[t.symbol.upper()].append(t)
    rows: list[ThesisRow] = []
    known = {h.symbol: h for h in holdings}
    for h in holdings:
        if not by_symbol.get(h.symbol):
            rows.append(ThesisRow(h.symbol, h.name, h.weight, True, None, None, "none", False))
    for t in active:
        h = known.get(t.symbol.upper())
        checks = store.thesis_checks(t.id, limit=1)
        check = checks[0] if checks else None
        rows.append(
            ThesisRow(
                symbol=t.symbol.upper(),
                name=h.name if h else None,
                weight=h.weight if h else None,
                held=h is not None,
                thesis=t,
                check=check,
                state=thesis_state(check),
                review_due=t.id in due,
            )
        )
    return sorted(rows, key=lambda r: (r.rank, -abs(r.weight or 0.0), r.symbol))


@dataclass
class ConditionRow:
    """One row of the condition builder, as the form shows it."""

    id: str = ""
    kind: str = "quant"
    description: str = ""
    metric: str = ""
    comparator: str = ""
    threshold: str = ""  # percent for fraction metrics, price otherwise
    benchmark: str = ""


@dataclass
class ThesisForm:
    symbol: str = ""
    summary: str = ""
    pillars: str = ""  # one per line
    horizon: str = ""
    target_weight: str = ""  # percent
    start_date: str = ""
    review_by: str = ""
    conditions: list[ConditionRow] = field(default_factory=list)


def threshold_text(metric: QuantMetric | None, threshold: float | None) -> str:
    if threshold is None:
        return ""
    if metric in FRACTION_METRICS:
        return plain_number(threshold * 100)
    return plain_number(threshold)


def form_from_thesis(thesis: Thesis) -> ThesisForm:
    rows = [
        ConditionRow(
            id=c.id,
            kind=c.kind.value,
            description=c.description,
            metric=c.metric.value if c.metric else "",
            comparator=c.comparator or "",
            threshold=threshold_text(c.metric, c.threshold),
            benchmark=c.benchmark or "",
        )
        for c in thesis.invalidation
    ]
    return ThesisForm(
        symbol=thesis.symbol,
        summary=thesis.summary,
        pillars="\n".join(thesis.pillars),
        horizon=thesis.horizon or "",
        target_weight=plain_number(thesis.target_weight * 100)
        if thesis.target_weight is not None
        else "",
        start_date=thesis.start_date.isoformat(),
        review_by=thesis.review_by.isoformat() if thesis.review_by else "",
        conditions=rows,
    )


def form_from_post(form: FormData) -> ThesisForm:
    try:
        count = int(_form_text(form, "rows") or "0")
    except ValueError:
        count = 0
    count = max(0, min(count, MAX_CONDITION_ROWS))
    rows = []
    for i in range(count):
        p = f"cond-{i}-"
        rows.append(
            ConditionRow(
                id=_form_text(form, p + "id", 64),
                kind=_form_text(form, p + "kind", 20) or "quant",
                description=_form_text(form, p + "description", 1000),
                metric=_form_text(form, p + "metric", 40),
                comparator=_form_text(form, p + "comparator", 4),
                threshold=_form_text(form, p + "threshold", 40),
                benchmark=_form_text(form, p + "benchmark", 16).upper(),
            )
        )
    return ThesisForm(
        symbol=_form_text(form, "symbol", 16).upper(),
        summary=_form_text(form, "summary"),
        pillars=_form_text(form, "pillars"),
        horizon=_form_text(form, "horizon", 200),
        target_weight=_form_text(form, "target_weight", 40),
        start_date=_form_text(form, "start_date", 10),
        review_by=_form_text(form, "review_by", 10),
        conditions=rows,
    )


def _row_blank(row: ConditionRow) -> bool:
    return not (row.description or row.metric or row.threshold or row.benchmark)


def condition_text(
    t: Translator, metric: QuantMetric, comparator: str, threshold: float, benchmark: str | None
) -> str:
    """A quantitative condition in words, e.g. 'Drawdown from high < -25%'."""
    if metric in FRACTION_METRICS:
        value = render.fmt_percent(threshold, 1, t.lang)  # type: ignore[attr-defined]
    else:
        value = render.fmt_number(threshold, 2, t.lang)  # type: ignore[attr-defined]
    text = f"{t('activity.theses.metric.' + metric.value)} {COMPARATOR_SIGN[comparator]} {value}"
    if benchmark:
        text += " " + t("activity.theses.versus", benchmark=benchmark)
    return text


@dataclass
class ParsedThesis:
    values: dict[str, Any]
    conditions: list[ConditionDraft | InvalidationCondition]


# Problems found in a thesis form, by the field they belong to: "symbol",
# "summary", "start_date", "review_by", "target_weight", "cond-<i>" (row i of
# the condition builder as posted) or "" (the thesis as a whole).
FormProblems = dict[str, str]


def parse_thesis(
    data: ThesisForm, t: Translator, existing: Thesis | None = None
) -> tuple[ParsedThesis | None, FormProblems]:
    """The thesis fields in the service's units, or the problems found, keyed by
    field so the form can show each one next to its input. Blank condition
    rows are ignored; a quantitative row without a description gets one
    written from its metric. Rows that carry the id of one of ``existing``'s
    conditions keep that id."""
    problems: FormProblems = {}
    if not data.symbol:
        problems["symbol"] = t("activity.theses.error.symbol")
    if not data.summary:
        problems["summary"] = t("activity.theses.error.summary")
    try:
        start = _parse_date(data.start_date)
    except ValueError:
        start = None
    if start is None:
        problems["start_date"] = t("activity.theses.error.start_date")
    try:
        review_by = _parse_date(data.review_by)
    except ValueError:
        review_by = None
        problems["review_by"] = t("activity.theses.error.review_by")
    if start is not None and review_by is not None and review_by < start:
        problems["review_by"] = t("activity.theses.error.review_before_start")
    target: float | None = None
    try:
        pct = parse_number(data.target_weight)
        if pct is not None:
            if not 0.0 <= pct <= 100.0:
                raise ValueError(data.target_weight)
            target = pct / 100.0
    except ValueError:
        problems["target_weight"] = t("activity.theses.error.target_weight")
    known_ids = {c.id for c in existing.invalidation} if existing else set()
    conditions: list[ConditionDraft | InvalidationCondition] = []
    number = 0
    for index, row in enumerate(data.conditions):
        if _row_blank(row):
            continue
        number += 1
        built, error = _parse_condition(row, number, t, known_ids)
        if error is not None:
            problems[f"cond-{index}"] = error
        elif built is not None:
            conditions.append(built)
    if problems:
        return None, problems
    pillars = [line.strip() for line in data.pillars.splitlines() if line.strip()]
    return (
        ParsedThesis(
            values={
                "summary": data.summary,
                "start_date": start,
                "pillars": pillars,
                "horizon": data.horizon or None,
                "target_weight": target,
                "review_by": review_by,
            },
            conditions=conditions,
        ),
        {},
    )


def _parse_condition(
    row: ConditionRow, n: int, t: Translator, known_ids: set[str]
) -> tuple[ConditionDraft | InvalidationCondition | None, str | None]:
    """One condition row, or the problem with it (``n`` numbers the non-blank rows)."""
    if row.kind not in ("quant", "qualitative"):
        return None, t("activity.theses.error.kind", n=n)
    kind = ConditionKind(row.kind)
    fields: dict[str, Any] = {"kind": kind, "description": row.description}
    if kind is ConditionKind.QUALITATIVE and not row.description:
        return None, t("activity.theses.error.description", n=n)
    if kind is ConditionKind.QUANT:
        if row.metric not in QuantMetric._value2member_map_:
            return None, t("activity.theses.error.metric", n=n)
        metric = QuantMetric(row.metric)
        comparator = parse_comparator(row.comparator)
        if comparator is None:
            return None, t("activity.theses.error.comparator", n=n)
        try:
            entered = parse_number(row.threshold)
        except ValueError:
            entered = None
        if entered is None:
            return None, t("activity.theses.error.threshold", n=n)
        if metric is QuantMetric.PRICE:
            if entered <= 0:
                return None, t("activity.theses.error.price", n=n)
            threshold = entered
        else:
            low, high = _PERCENT_RANGES[metric]
            if (low is not None and entered < low) or (high is not None and entered > high):
                key = "range_open" if high is None else "range"
                return None, t(
                    f"activity.theses.error.{key}",
                    n=n,
                    metric=t("activity.theses.metric." + metric.value),
                    low=plain_number(low or 0.0),
                    high=plain_number(high or 0.0),
                )
            threshold = entered / 100.0
        benchmark = row.benchmark or None
        if benchmark is not None and not _SYMBOL_RE.fullmatch(benchmark):
            return None, t("activity.theses.error.benchmark", n=n)
        if metric is not QuantMetric.RELATIVE_RETURN_SINCE_START:
            benchmark = None  # only the relative return uses a benchmark
        fields.update(
            metric=metric, comparator=comparator.value, threshold=threshold, benchmark=benchmark
        )
        if not row.description:
            fields["description"] = condition_text(
                t, metric, comparator.value, threshold, benchmark
            )
    if row.id and row.id in known_ids:
        return InvalidationCondition(id=row.id, **fields), None
    return ConditionDraft(**fields), None


def _thesis_page(
    request: Request,
    data: ThesisForm,
    *,
    thesis: Thesis | None,
    problems: FormProblems | None = None,
    status_code: int = 200,
) -> HTMLResponse:
    rows = list(data.conditions)
    if not rows or not _row_blank(rows[-1]):
        if len(rows) < MAX_CONDITION_ROWS:
            rows.append(ConditionRow())
    data.conditions = rows
    return page(
        request,
        "activity/thesis_form.html",
        {
            "form": data,
            "thesis": thesis,
            "problems": problems or {},
            "metrics": [m.value for m in QuantMetric],
            "fraction_metrics": sorted(m.value for m in FRACTION_METRICS),
            "comparators": list(COMPARATOR_SIGN.items()),
            "max_rows": MAX_CONDITION_ROWS,
        },
        status_code=status_code,
    )


def _get_thesis(store: Store, thesis_id: str) -> Thesis:
    thesis = store.get_thesis(thesis_id) if _ID_RE.fullmatch(thesis_id) else None
    if thesis is None:
        raise HTTPException(404)
    return thesis


@router.get("/theses", response_class=HTMLResponse)
def theses_page(request: Request) -> HTMLResponse:
    engine = get_engine(request)
    store = engine.store
    day = today()
    snapshot = store.latest_snapshot()
    rows = thesis_rows(store, holdings_of(snapshot), day)
    inactive = [t for t in store.theses(active_only=False) if not t.active]
    return page(
        request,
        "activity/theses.html",
        {
            "rows": rows,
            "inactive": inactive,
            "snapshot_as_of": snapshot.as_of if snapshot else None,
            "snapshot_age": snapshot_age(snapshot, day),
            "latest": latest_facts(store),
            "done": _done_flag(request),
            "today": day,
        },
    )


@router.get("/theses/new", response_class=HTMLResponse)
def thesis_new(request: Request) -> HTMLResponse:
    symbol = request.query_params.get("symbol", "").strip().upper()
    data = ThesisForm(
        symbol=symbol if _SYMBOL_RE.fullmatch(symbol) else "",
        start_date=today().isoformat(),
    )
    return _thesis_page(request, data, thesis=None)


@router.post("/theses/new")
async def thesis_create(request: Request) -> Response:
    engine = get_engine(request)
    store = engine.store
    t, lang = get_t(request), get_lang(request)
    form = await request.form()
    data = form_from_post(form)
    if _form_text(form, "action") == "add_row":
        return _thesis_page(request, data, thesis=None)
    parsed, problems = parse_thesis(data, t)
    if data.symbol and not _SYMBOL_RE.fullmatch(data.symbol):
        problems["symbol"] = t("activity.theses.error.symbol_format")
    elif data.symbol and store.theses(active_only=True, symbol=data.symbol):
        problems["symbol"] = t("activity.theses.error.exists", symbol=data.symbol)
    if parsed is None or problems:
        return _thesis_page(request, data, thesis=None, problems=problems, status_code=400)
    try:
        thesis = create_thesis(
            symbol=data.symbol,
            now=utcnow(),
            id_factory=new_id,
            invalidation=parsed.conditions,
            lang=lang,
            **parsed.values,
        )
    except ThesisValidationError as exc:
        problems = {"": " ".join(exc.problems)}
        return _thesis_page(request, data, thesis=None, problems=problems, status_code=400)
    store.save_thesis(thesis)
    return _redirect(f"/theses/{thesis.id}?done=saved")


@dataclass
class ConditionView:
    condition: InvalidationCondition
    text: str  # the rule in words for quantitative conditions, else ""
    state: str | None  # from the latest check: ok, triggered, unknown
    observed: str | None
    note: str


def condition_views(
    thesis: Thesis, check: ThesisCheck | None, t: Translator
) -> list[ConditionView]:
    results = {c.condition_id: c for c in check.conditions} if check else {}
    views = []
    for c in thesis.invalidation:
        text = ""
        if c.kind is ConditionKind.QUANT and c.metric and c.comparator and c.threshold is not None:
            comparator = parse_comparator(c.comparator)
            if comparator is not None:
                text = condition_text(t, c.metric, comparator.value, c.threshold, c.benchmark)
        result = results.get(c.id)
        observed = None
        if result is not None and result.observed_value is not None and c.metric is not None:
            if c.metric in FRACTION_METRICS:
                observed = render.fmt_percent(result.observed_value, 1, t.lang)  # type: ignore[attr-defined]
            else:
                observed = render.fmt_number(result.observed_value, 2, t.lang)  # type: ignore[attr-defined]
        views.append(
            ConditionView(
                condition=c,
                text=text,
                state=result.state.value if result else None,
                observed=observed,
                note=result.note if result else "",
            )
        )
    return views


@router.get("/theses/{thesis_id}", response_class=HTMLResponse)
def thesis_detail(thesis_id: str, request: Request) -> HTMLResponse:
    engine = get_engine(request)
    store = engine.store
    thesis = _get_thesis(store, thesis_id)
    checks = store.thesis_checks(thesis.id, limit=CHECKS_SHOWN)
    latest = checks[0] if checks else None
    day = today()
    holding = next(
        (h for h in holdings_of(store.latest_snapshot()) if h.symbol == thesis.symbol.upper()),
        None,
    )
    return page(
        request,
        "activity/thesis_detail.html",
        {
            "thesis": thesis,
            "checks": checks,
            "latest_check": latest,
            "conditions": condition_views(thesis, latest, get_t(request)),
            "condition_names": {c.id: c.description for c in thesis.invalidation},
            "holding": holding,
            "review_due": bool(theses_due_for_review([thesis], day)),
            "done": _done_flag(request),
        },
    )


@router.get("/theses/{thesis_id}/edit", response_class=HTMLResponse)
def thesis_edit(thesis_id: str, request: Request) -> HTMLResponse:
    thesis = _get_thesis(get_engine(request).store, thesis_id)
    return _thesis_page(request, form_from_thesis(thesis), thesis=thesis)


@router.post("/theses/{thesis_id}/edit")
async def thesis_save(thesis_id: str, request: Request) -> Response:
    engine = get_engine(request)
    store = engine.store
    t, lang = get_t(request), get_lang(request)
    thesis = _get_thesis(store, thesis_id)
    form = await request.form()
    data = form_from_post(form)
    data.symbol = thesis.symbol
    if _form_text(form, "action") == "add_row":
        return _thesis_page(request, data, thesis=thesis)
    parsed, problems = parse_thesis(data, t, existing=thesis)
    if parsed is None:
        return _thesis_page(request, data, thesis=thesis, problems=problems, status_code=400)
    try:
        updated = update_thesis(
            thesis,
            now=utcnow(),
            id_factory=new_id,
            invalidation=parsed.conditions,
            lang=lang,
            **parsed.values,
        )
    except ThesisValidationError as exc:
        problems = {"": " ".join(exc.problems)}
        return _thesis_page(request, data, thesis=thesis, problems=problems, status_code=400)
    store.save_thesis(updated)
    return _redirect(f"/theses/{thesis.id}?done=saved")


@router.post("/theses/{thesis_id}/deactivate")
def thesis_deactivate(thesis_id: str, request: Request) -> Response:
    store = get_engine(request).store
    thesis = _get_thesis(store, thesis_id)
    if thesis.active:
        store.save_thesis(deactivate_thesis(thesis, now=utcnow(), lang=get_lang(request)))
    return _redirect(f"/theses/{thesis.id}?done=deactivated")


@router.post("/theses/{thesis_id}/reactivate")
def thesis_reactivate(thesis_id: str, request: Request) -> Response:
    store = get_engine(request).store
    thesis = _get_thesis(store, thesis_id)
    if not thesis.active:
        others = [x for x in store.theses(active_only=True, symbol=thesis.symbol)]
        if others:
            return _redirect(f"/theses/{thesis.id}?done=active_exists")
        store.save_thesis(reactivate_thesis(thesis, now=utcnow(), lang=get_lang(request)))
    return _redirect(f"/theses/{thesis.id}?done=reactivated")


@router.get("/theses/{thesis_id}/delete", response_class=HTMLResponse)
def thesis_delete_confirm(thesis_id: str, request: Request) -> HTMLResponse:
    store = get_engine(request).store
    thesis = _get_thesis(store, thesis_id)
    checks = store.thesis_checks(thesis.id, limit=1000)
    return page(
        request, "activity/thesis_delete.html", {"thesis": thesis, "check_count": len(checks)}
    )


@router.post("/theses/{thesis_id}/delete")
def thesis_delete(thesis_id: str, request: Request) -> Response:
    store = get_engine(request).store
    thesis = _get_thesis(store, thesis_id)
    store.delete_thesis(thesis.id)
    return _redirect("/theses?done=deleted")


# -- alerts ----------------------------------------------------------------------------

# "open" shows each ongoing issue once: when a later review reports the same
# issue again (same ``dedupe_key``), the store marks the older copies
# superseded, which is a filter of its own.
STATUS_FILTERS: tuple[str, ...] = (
    "open",
    "acknowledged",
    "dismissed",
    "superseded",
    "dropped_by_critic",
    "all",
)
# Statuses the user cannot change: the critic's verdict, and copies a later
# review replaced (the newest copy carries the status).
FIXED_STATUSES = frozenset({FindingStatus.DROPPED_BY_CRITIC, FindingStatus.SUPERSEDED})
USER_STATUSES: dict[str, FindingStatus] = {
    "acknowledged": FindingStatus.ACKNOWLEDGED,
    "dismissed": FindingStatus.DISMISSED,
    "open": FindingStatus.OPEN,
}


def can_mark_by_hand(finding: Finding, outcome: FindingOutcome | None) -> bool:
    """Only claims code cannot score (metric ``manual``), and never over an
    outcome the scoring code wrote."""
    spec = finding.verification
    if spec is None or spec.metric is not Metric.MANUAL:
        return False
    return outcome is None or outcome.scored_by == "user"


@dataclass
class FindingRow:
    finding: Finding
    symbols: list[str]
    outcome: FindingOutcome | None
    manual: bool  # the user may mark the outcome


def _filter_value(request: Request, name: str, allowed: Iterable[str], default: str = "") -> str:
    value = request.query_params.get(name, default)
    return value if value in set(allowed) else default


@router.get("/alerts", response_class=HTMLResponse)
def alerts_page(request: Request) -> HTMLResponse:
    store = get_engine(request).store
    status = _filter_value(request, "status", STATUS_FILTERS, "open")
    kind = _filter_value(request, "kind", [k.value for k in FindingKind])
    severity = _filter_value(request, "severity", [s.value for s in Severity])
    # Every status is read so the status choices can show their counts; the
    # other filters apply to those counts too.
    findings = store.findings()
    outcomes = {o.finding_id: o for o in store.outcomes()}
    held = [h.symbol for h in holdings_of(store.latest_snapshot())]
    symbols_seen: set[str] = set(held)
    rows: list[FindingRow] = []
    for f in findings:
        symbols = finding_symbols(f)
        symbols_seen.update(symbols)
        rows.append(
            FindingRow(f, symbols, outcomes.get(f.id), can_mark_by_hand(f, outcomes.get(f.id)))
        )
    holding = request.query_params.get("holding", "").strip().upper()
    if holding not in symbols_seen:
        holding = ""
    if kind:
        rows = [r for r in rows if r.finding.kind.value == kind]
    if severity:
        rows = [r for r in rows if r.finding.severity.value == severity]
    if holding:
        rows = [r for r in rows if holding in r.symbols]
    status_counts: dict[str, int] = defaultdict(int)
    for r in rows:
        status_counts[r.finding.status.value] += 1
    status_counts["all"] = len(rows)
    if status != "all":
        rows = [r for r in rows if r.finding.status.value == status]
    rows.sort(
        key=lambda r: (-r.finding.severity.rank, -r.finding.created_at.timestamp(), r.finding.id)
    )
    total = len(rows)
    others = {k: v for k, v in (("kind", kind), ("severity", severity), ("holding", holding)) if v}
    query = {"status": status, **others}
    status_choices = [
        {
            "value": s,
            "count": status_counts.get(s, 0),
            "url": "/alerts?" + urlencode({"status": s, **others}),
        }
        for s in STATUS_FILTERS
    ]
    return page(
        request,
        "activity/alerts.html",
        {
            "rows": rows[:FINDINGS_SHOWN],
            "total": total,
            "shown": min(total, FINDINGS_SHOWN),
            "filter_status": status,
            "filter_kind": kind,
            "filter_severity": severity,
            "filter_holding": holding,
            "status_choices": status_choices,
            "kinds": [k.value for k in FindingKind],
            "severities": [s.value for s in sorted(Severity, key=lambda s: -s.rank)],
            "holding_options": sorted(symbols_seen),
            "here": "/alerts?" + urlencode(query),
            "any_findings": bool(findings),
            "done": _done_flag(request),
            "tab": "findings",
        },
    )


@dataclass
class GroupRow:
    key: str
    label: str
    stats: GroupStats


@router.get("/alerts/scorecard", response_class=HTMLResponse)
def scorecard_page(request: Request) -> HTMLResponse:
    store = get_engine(request).store
    t = get_t(request)
    day = today()
    findings = store.findings()
    outcomes = store.outcomes()
    card = build_scorecard(findings, outcomes)
    by_id = {f.id: f for f in findings}

    def rows(groups: list[GroupStats], prefix: str | None) -> list[GroupRow]:
        out = []
        for g in groups:
            key = f"{prefix}.{g.key}" if prefix else ""
            label = t(key) if prefix and t.has(key) else g.key  # type: ignore[attr-defined]
            out.append(GroupRow(g.key, label, g))
        return out

    scored = []
    for o in outcomes:  # newest first
        f = by_id.get(o.finding_id)
        if f is not None:
            scored.append((f, o))
    scored_ids = {o.finding_id for o in outcomes}
    waiting = [
        f
        for f in findings
        if f.verification is not None
        and f.id not in scored_ids
        and f.status is not FindingStatus.DROPPED_BY_CRITIC
    ]
    waiting.sort(key=lambda f: (f.due_date, f.id))
    next_due = [f for f in waiting if f.due_date is not None and f.due_date >= day]
    overdue = [f for f in waiting if f.due_date is not None and f.due_date < day]
    chart_rows = [
        {"label": r.label, "value": r.stats.hit_rate, "tone": "accent"}
        for r in rows(card.by_kind, "common.finding_kind")
        if r.stats.enough
    ]
    return page(
        request,
        "activity/scorecard.html",
        {
            "card": card,
            "by_agent": rows(card.by_agent, "activity.agent"),
            "by_kind": rows(card.by_kind, "common.finding_kind"),
            "by_severity": rows(card.by_severity, "common.severity"),
            "has_confidence": any(b.count for b in card.reliability),
            "scored": scored[:SCORED_SHOWN],
            "scored_total": len(scored),
            "next_due": next_due[:NEXT_DUE_SHOWN],
            "next_due_total": len(next_due),
            "overdue_auto": [
                f for f in overdue if f.verification and f.verification.metric is not Metric.MANUAL
            ],
            "overdue_manual": [
                f for f in overdue if f.verification and f.verification.metric is Metric.MANUAL
            ],
            "chart_rows": chart_rows,
            "today": day,
            "tab": "scorecard",
        },
    )


@dataclass
class EvidenceView:
    kind: str
    label: str
    ref: str
    quoted: str | None  # the value as the agent quoted it
    found: bool | None  # None: not checkable here (no facts for the run)
    value: str | None  # the value at the path in the run's facts / the event title
    url: str | None  # an event's link, or a document the app fetched (render.evidence_url)
    current_setting: bool = False  # resolved against today's settings, not the run's
    unconfirmed: bool = False  # a web page the LLM backend did not report as a source


def evidence_views(
    finding: Finding, facts: Mapping[str, Any] | None, store: Store, config: Config
) -> list[EvidenceView]:
    index = FactIndex(facts) if facts is not None else None
    settings_index = FactIndex(facts_data(facts, config.review)) if facts is not None else None
    unconfirmed = render.unconfirmed_pages([finding], facts).get(finding.id, frozenset())
    fetched = fetched_document_urls(facts) if facts is not None else frozenset()
    out = []
    for ev in finding.evidence:
        ref = ev.ref.strip()
        if ev.kind is EvidenceKind.FACT:
            if index is None or settings_index is None:
                out.append(EvidenceView("fact", ev.label, ref, ev.value, None, None, None))
                continue
            hit = index.resolve(ref)
            current = False
            if not hit.found and ref.startswith("settings."):
                hit = settings_index.resolve(ref)
                current = hit.found
            display = hit.display if hit.found else None
            if hit.found and display is None:
                display = None  # a section or a list of objects: the path exists
            out.append(
                EvidenceView("fact", ev.label, ref, ev.value, hit.found, display, None, current)
            )
        elif ev.kind is EvidenceKind.EVENT:
            event = store.get_event(ref) if _ID_RE.fullmatch(ref) else None
            out.append(
                EvidenceView(
                    "event",
                    ev.label,
                    ref,
                    ev.value,
                    event is not None,
                    event.title if event else None,
                    render.safe_url(event.url) if event else None,
                )
            )
        else:
            url = render.evidence_url(ev, fetched)
            out.append(
                EvidenceView(
                    "document",
                    ev.label,
                    ref,
                    ev.value,
                    ev.resolved,
                    None,
                    url,
                    unconfirmed=ev.ref in unconfirmed,
                )
            )
    return out


def newer_copy(store: Store, finding: Finding) -> Finding | None:
    """For a superseded alert, the newest copy of the same issue (same
    ``dedupe_key``) that a later review reported; ``None`` otherwise."""
    if finding.status is not FindingStatus.SUPERSEDED or not finding.dedupe_key:
        return None
    for other in store.findings(dedupe_key=finding.dedupe_key, limit=50):  # newest first
        if other.id != finding.id and other.status not in FIXED_STATUSES:
            return other
    return None


def _get_finding(store: Store, finding_id: str) -> Finding:
    finding = store.get_finding(finding_id) if _ID_RE.fullmatch(finding_id) else None
    if finding is None:
        raise HTTPException(404)
    return finding


@router.get("/alerts/{finding_id}", response_class=HTMLResponse)
def finding_detail(finding_id: str, request: Request) -> HTMLResponse:
    engine = get_engine(request)
    store = engine.store
    finding = _get_finding(store, finding_id)
    outcome = store.get_outcome(finding.id)
    facts = store.facts(finding.run_id)
    run = store.get_run(finding.run_id)
    return page(
        request,
        "activity/finding.html",
        {
            "f": finding,
            "outcome": outcome,
            "evidence": evidence_views(finding, facts, store, engine.config),
            "unconfirmed": render.unconfirmed_pages([finding], facts),
            "can_set_status": finding.status not in FIXED_STATUSES,
            "newer": newer_copy(store, finding),
            "facts_stored": facts is not None,
            "run": run,
            "symbols": finding_symbols(finding),
            "manual": can_mark_by_hand(finding, outcome),
            "comparator_sign": COMPARATOR_SIGN,
            "here": f"/alerts/{finding.id}",
            "done": _done_flag(request),
        },
    )


@router.post("/alerts/{finding_id}/status")
async def finding_status(finding_id: str, request: Request) -> Response:
    store = get_engine(request).store
    finding = _get_finding(store, finding_id)
    form = await request.form()
    target = USER_STATUSES.get(_form_text(form, "status", 32))
    if target is None or finding.status in FIXED_STATUSES:
        raise HTTPException(400)
    store.set_finding_status(finding.id, target)
    return _redirect(local_path(_form_text(form, "next", 500), f"/alerts/{finding.id}"))


@router.post("/alerts/{finding_id}/outcome")
async def finding_outcome(finding_id: str, request: Request) -> Response:
    store = get_engine(request).store
    finding = _get_finding(store, finding_id)
    if not can_mark_by_hand(finding, store.get_outcome(finding.id)):
        raise HTTPException(400)
    form = await request.form()
    value = _form_text(form, "result", 20)
    if value not in OutcomeResult._value2member_map_:
        raise HTTPException(400)
    store.save_outcome(
        FindingOutcome(
            finding_id=finding.id,
            scored_at=utcnow(),
            result=OutcomeResult(value),
            detail=_form_text(form, "note", MAX_NOTE_CHARS),
            scored_by="user",
        )
    )
    return _redirect(local_path(_form_text(form, "next", 500), f"/alerts/{finding.id}"))


# -- runs ------------------------------------------------------------------------------


@dataclass
class UsageRow:
    backend: str
    model: str | None
    calls: int = 0
    failed: int = 0
    attempts: int = 0
    seconds: float = 0.0
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None  # what the LLM backends reported; estimates are not added
    estimated_cost_usd: float | None = None  # the app's estimates, shown apart, never in totals
    tokens_partial: bool = False  # some calls did not report tokens
    cost_partial: bool = False  # some calls have no reported cost (an estimate or nothing)


def _add(total: float | int | None, value: float | int | None) -> Any:
    if value is None:
        return total
    return value if total is None else total + value


def usage_rows(calls: Iterable[Any]) -> list[UsageRow]:
    """LLM calls of one run summed per backend and model. A cost stored with
    ``cost_basis="estimate"`` is the app's own estimate: it is summed apart
    (``estimated_cost_usd``) and never added to the reported cost."""
    rows: dict[tuple[str, str | None], UsageRow] = {}
    for c in calls:
        row = rows.setdefault((c.backend, c.model), UsageRow(c.backend, c.model))
        row.calls += 1
        row.failed += 0 if c.ok else 1
        row.attempts += c.attempts
        row.seconds += c.duration_s if math.isfinite(c.duration_s) else 0.0
        if c.input_tokens is None or c.output_tokens is None:
            row.tokens_partial = True
        row.input_tokens = _add(row.input_tokens, c.input_tokens)
        row.output_tokens = _add(row.output_tokens, c.output_tokens)
        if c.cost_basis == "estimate":
            row.estimated_cost_usd = _add(row.estimated_cost_usd, c.cost_usd)
            row.cost_partial = True
        else:
            row.cost_partial = row.cost_partial or c.cost_usd is None
            row.cost_usd = _add(row.cost_usd, c.cost_usd)
    return sorted(rows.values(), key=lambda r: (r.backend, r.model or ""))


@dataclass
class RunView:
    run: Run
    usage: list[UsageRow]
    report: ReviewReport | None
    duration_s: float | None


@router.get("/runs", response_class=HTMLResponse)
def runs_page(request: Request) -> HTMLResponse:
    store = get_engine(request).store
    views = []
    for run in store.runs(limit=RUNS_SHOWN):
        raw = store.report(run.id)
        try:
            report = ReviewReport.model_validate(raw) if raw is not None else None
        except ValidationError:
            report = None
        duration = (run.finished_at - run.started_at).total_seconds() if run.finished_at else None
        views.append(
            RunView(run, usage_rows(store.llm_calls(run_id=run.id, limit=1000)), report, duration)
        )
    return page(request, "activity/runs.html", {"runs": views})


__all__ = [
    "EventRow",
    "Holding",
    "LatestFacts",
    "ThesisRow",
    "can_mark_by_hand",
    "event_row",
    "finding_symbols",
    "holdings_of",
    "key_symbol",
    "latest_facts",
    "parse_thesis",
    "router",
    "source_rows",
    "thesis_rows",
    "today",
    "usage_rows",
]
