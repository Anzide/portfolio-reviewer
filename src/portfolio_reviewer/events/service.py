"""The event service: runs the event sources and merges their rows into the store.

``EventService.refresh`` asks every source for events about the held symbols
and writes them through the dedupe rules of ``events/models.py``:

* One real-world event is one row, identified by ``dedupe_key`` (``Event.id``
  is derived from it). ``first_seen_at`` is set on the first insert and never
  changed. ``revision`` goes up by one, and ``updated_at`` is set, only on a
  material change (below). Other differences (a reworded title, a shifted
  percentile, one more publisher for a headline) are written without a new
  revision, so an alert that fires once per ``(id, revision)`` does not repeat.
  Materiality is judged against the row as it was when the refresh started:
  a row gets at most one new revision per refresh, and none when the sources'
  changes cancel out (one source drops a conflict flag, the next adds it back).
* Earnings rows from several providers merge by precedence
  ``SEC occurred > provider occurred > confirmed > tentative > estimated >
  SEC cadence estimate``; ties go to the source listed first. The winner
  supplies date, time and status; every provider's surprise is kept in
  ``payload["surprises"][provider]``, its reported quarters in
  ``payload["history"][provider]``, and every provider's view of the date in
  ``payload["providers"][provider]``. Confirmed or occurred dates more than
  ``EARNINGS_CONFLICT_DAYS`` apart set ``payload["conflict"] = True`` with
  ``payload["conflict_dates"]``.
* Any other row reported by two sources keeps the source listed first; a date
  disagreement is flagged the same way.
* Share classes: an event that carries a CIK applies to every held symbol with
  that CIK (``Event.symbols``), so GOOG and GOOGL get one row, not two.
* Headlines: a new headline whose title is a near duplicate of a stored one
  within 48 hours (``news.is_near_duplicate``) is folded into the stored row's
  ``payload["also_reported_by"]`` instead of becoming a second row.
* Held option contracts get an ``expiry:{instrument_key}`` event; a contract
  that is no longer held is marked ``payload["held"] = False`` and drops to
  info severity. An expiry whose date has passed becomes ``occurred`` at info
  severity, whether or not it was still held at expiry.
* Projected ex-dates: a distribution row with ``payload["estimated"]`` is
  retired (``payload["superseded_by"]``, info severity) once a non-estimated
  row for the same symbol is dated after the projection's last
  ``basis_ex_dates`` entry, because the real ex-date is then known. Retired
  rows are left out of every query.

Look-ahead: the earnings and distribution sources are asked for
``NEXT_DATES_AHEAD_DAYS`` ahead, longer than the review window, so
``next_dates`` knows each holding's next earnings and ex-dividend date even
when it lies beyond ``upcoming``. Every other source gets the review window.

Queries (``upcoming``, ``recent``, ``new_since``) leave out Treasury bill
auctions (``macro.is_bill_auction``: a dozen info rows a fortnight) unless
the caller passes ``all_macro=True``; coupon auctions stay.

Withdrawn consent: when the user turns a consent switch off again, nothing
the gated sources stored before is used (``visible_view``, also for the web
pages): every query (``next_dates`` too) leaves out the rows they supplied,
and strips their provider views, surprises, history and also-reported
entries from the other rows, working the date conflict and an occurred
earnings severity out again from the sources that remain. A refresh does the
same when it merges, so a row such a source had won is rebuilt from the
remaining sources and its data leaves the store.

Material change: a different type, subtype, severity, date, time, time of day,
date status, symbol set or CIK, or a payload difference outside
``VOLATILE_PAYLOAD_KEYS``. Titles are not compared because they are written in
the user's language, which can change between refreshes.

Sources are skipped, not failed, when they need a consent switch the user has
not turned on (``config.marketdata.yahoo_consent`` for Yahoo market data,
``config.events.news_feeds_consent`` for the Google News and Yahoo headline
feeds; ``events.consent_setting_for`` says which), an API key the user has not
set, or the SEC / BLS contact address. One failing source never fails the
refresh: its error goes into the ``RefreshReport``. Refreshes on one service
run one at a time.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field

from ..config import Config
from ..i18n import Text, fmt_num, tr
from ..marketdata.base import SecurityInfo
from ..models import AssetClass, Model, PortfolioSnapshot
from ..net import Http, redact
from ..review.models import SourceState
from . import (
    SOURCE_CATALOGUE,
    consent_given,
    consent_setting_for,
    consent_switch_label,
    switched_off_sources,
)
from .base import EventQuery, EventSource, SourceError
from .macro import is_bill_auction
from .models import DateStatus, Event, EventSeverity, EventType, Licence, TimeOfDay
from .news import add_also_reported, is_near_duplicate

if TYPE_CHECKING:  # the store imports ``events.models``; avoid the cycle at runtime
    from ..store.db import Store

OPTION_EXPIRY_SOURCE = "option_expiry"  # pseudo-source name for held-contract expiries
EARNINGS_CONFLICT_DAYS = 2
NEWS_DUPLICATE_WINDOW = timedelta(hours=48)
REPORT_CACHE_NAMESPACE = "events"
REPORT_CACHE_KEY = "last_refresh"

# How far ahead the earnings and distribution sources are asked, so the next
# report and ex-date of each holding are known beyond the review window. One
# quarter plus a margin covers every quarterly reporter and payer.
NEXT_DATES_AHEAD_DAYS = 120
NEXT_DATES_CATEGORIES = frozenset({"earnings", "distributions"})
NEXT_DATES_SOURCES = frozenset(
    info.name for info in SOURCE_CATALOGUE if info.category in NEXT_DATES_CATEGORIES
)
DISTRIBUTION_SOURCES = frozenset(
    info.name for info in SOURCE_CATALOGUE if info.category == "distributions"
)
# Earnings rows of different keys dated within this many days of the earliest
# one are taken as the same coming report (a quarter is about 91 days).
SAME_REPORT_DAYS = 45

# Sources whose requests carry the user's contact address (SEC, BLS).
CONTACT_SOURCES = frozenset({"sec_edgar", "earnings_sec_cadence", "macro_bls"})
# SEC-derived earnings rows: an "occurred" row from these wins over any provider.
SEC_EARNINGS_SOURCES = frozenset({"earnings_sec_cadence", "sec_edgar"})

# Payload keys whose change alone is not material (see the module docstring).
VOLATILE_PAYLOAD_KEYS = frozenset(
    {
        "also_reported_by",  # one more publisher for the same headline
        "matched",
        "feed_query",
        "percentile",  # stress windows slide every day
        "window_obs",
        "window_start",
        "not_evaluated",  # written in the user's language
        "providers",  # per-provider views; a resulting conflict is material
        "eps_estimate",  # consensus drifts daily
        "revenue_estimate",
        "history",
        "call_time",
        "superseded_by",  # a retired projection drops to info, which is material
        "first_seen_on",  # short-interest bookkeeping; a resulting date change is material
        "issuer_signal",  # follows the state and severity, which are compared
    }
)
_CORE_FIELDS = ("type", "subtype", "severity", "date", "time", "time_of_day", "date_status", "cik")

# Days to expiry -> severity for held option contracts (fixed table).
EXPIRY_MEDIUM_DAYS = 7
EXPIRY_LOW_DAYS = 30


def utcnow() -> datetime:
    return datetime.now(UTC)


MESSAGES: dict[str, Text] = {
    "skip.consent": {
        "en": (
            "Not run: this provider's terms do not permit automated collection. It runs "
            "only after you turn on “{switch}” in Settings."
        ),
        "zh": "未运行：该数据源的条款不允许自动采集，需要先在设置中打开“{switch}”才会运行。",
    },
    "skip.key": {
        "en": "Not run: needs your own API key ({key}) in Settings",
        "zh": "未运行：需要先在设置中填写你自己的 API key（{key}）",
    },
    "skip.contact": {
        "en": "Not run: needs a contact email address in Settings (the SEC and BLS require one)",
        "zh": "未运行：需要先在设置中填写联系邮箱（SEC 和 BLS 要求提供）",
    },
    "skip.disabled": {"en": "Turned off in Settings", "zh": "已在设置中关闭"},
    "error.unexpected": {
        "en": "Unexpected error in {source} ({kind}): {reason}",
        "zh": "{source} 出现意外错误（{kind}）：{reason}",
    },
    "error.merge": {
        "en": "Results from {source} could not be saved ({kind}): {reason}",
        "zh": "{source} 的结果无法保存（{kind}）：{reason}",
    },
    "expiry.title": {
        "en": "{key} expires: {side} {qty} contract(s), {right} {strike}",
        "zh": "{key} 到期：{side} {qty} 张合约，{right} 行权价 {strike}",
    },
    "expiry.title_closed": {
        "en": "{key} expires (no longer held)",
        "zh": "{key} 到期（已不再持有）",
    },
    "expiry.long": {"en": "long", "zh": "多头"},
    "expiry.short": {"en": "short", "zh": "空头"},
    "expiry.call": {"en": "call", "zh": "看涨"},
    "expiry.put": {"en": "put", "zh": "看跌"},
    "note.closed": {
        "en": "{count} expiry event(s) marked as no longer held",
        "zh": "{count} 个到期事件已标记为不再持有",
    },
    "note.superseded": {
        "en": "{count} projected ex-date(s) replaced by the date the provider now shows",
        "zh": "{count} 个推算的除息日已由数据源现在给出的日期取代",
    },
}


# -- report models ----------------------------------------------------------------


class SourceRunStatus(StrEnum):
    OK = "ok"
    PARTIAL = "partial"  # ran, but some holdings or series could not be read
    ERROR = "error"
    NEEDS_CONSENT = "needs_consent"
    NEEDS_KEY = "needs_key"
    NEEDS_CONTACT = "needs_contact"
    DISABLED = "disabled"


class SourceRun(Model):
    """What one source did in one refresh. ``detail`` and ``notes`` are safe to show."""

    name: str
    status: SourceRunStatus
    detail: str = ""
    fetched: int = 0  # rows the source returned
    new_events: int = 0
    updated_events: int = 0  # material changes (revision bumped)
    refreshed_events: int = 0  # written without a material change
    notes: list[str] = Field(default_factory=list)
    failed_symbols: list[str] = Field(default_factory=list)  # holdings that went unchecked

    @property
    def ok(self) -> bool:
        return self.status in (SourceRunStatus.OK, SourceRunStatus.PARTIAL)

    @property
    def skipped(self) -> bool:
        return self.status in (
            SourceRunStatus.NEEDS_CONSENT,
            SourceRunStatus.NEEDS_KEY,
            SourceRunStatus.NEEDS_CONTACT,
            SourceRunStatus.DISABLED,
        )

    def to_state(self) -> SourceState:
        detail = self.detail
        if not detail and self.status is SourceRunStatus.PARTIAL:
            detail = " ".join(self.notes)
        return SourceState(
            name=self.name,
            ok=self.ok,
            detail=detail,
            new_events=self.new_events,
            updated_events=self.updated_events,
        )


class RefreshReport(Model):
    started_at: datetime
    finished_at: datetime | None = None
    today: date
    window_start: date
    window_end: date
    symbols: list[str] = Field(default_factory=list)
    sources: list[SourceRun] = Field(default_factory=list)

    @property
    def new_events(self) -> int:
        return sum(s.new_events for s in self.sources)

    @property
    def updated_events(self) -> int:
        return sum(s.updated_events for s in self.sources)

    @property
    def failed(self) -> list[str]:
        return [s.name for s in self.sources if s.status is SourceRunStatus.ERROR]

    def source(self, name: str) -> SourceRun | None:
        return next((s for s in self.sources if s.name == name), None)

    def states(self) -> list[SourceState]:
        """For ``review.models.EventsFacts.sources``."""
        return [s.to_state() for s in self.sources]


# -- pure merge rules ---------------------------------------------------------------


def normalize_cik(value: str | None) -> str | None:
    digits = "".join(ch for ch in str(value or "") if ch.isdigit())
    return digits.zfill(10) if digits else None


def _json(event: Event) -> dict[str, Any]:
    return event.model_dump(mode="json")


def canonical(event: Event) -> Event:
    """``event`` as it reads back from the store (payload in JSON types, no NaN)."""
    return Event.model_validate_json(event.model_dump_json())


def is_material_change(old: Event, new: Event) -> bool:
    """See the module docstring."""
    a, b = _json(old), _json(new)
    if any(a[f] != b[f] for f in _CORE_FIELDS):
        return True
    if (a["symbol"], sorted(a["symbols"])) != (b["symbol"], sorted(b["symbols"])):
        return True

    def stable(payload: Mapping[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in payload.items() if k not in VOLATILE_PAYLOAD_KEYS}

    return stable(a["payload"]) != stable(b["payload"])


def earnings_rank(event: Event) -> int:
    """Precedence of an earnings row (higher wins)."""
    sec = event.source in SEC_EARNINGS_SOURCES
    if event.date_status is DateStatus.OCCURRED:
        return 5 if sec else 4
    if sec:
        return 0
    return {DateStatus.CONFIRMED: 3, DateStatus.TENTATIVE: 2, DateStatus.ESTIMATED: 1}.get(
        event.date_status, 1
    )


def _priority(priority: Mapping[str, int], source: str) -> int:
    return priority.get(source, len(priority))


def _union(*lists: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(s for items in lists for s in items))


def _provider_view(event: Event) -> dict[str, Any]:
    return {
        "date": event.date.isoformat(),
        "time": event.time.isoformat() if event.time else None,
        "time_of_day": event.time_of_day.value,
        "date_status": event.date_status.value,
        "severity": event.severity.value,
    }


def _earnings_conflict(providers: Mapping[str, Any]) -> dict[str, str] | None:
    """``conflict_dates`` when the confirmed or occurred views in ``providers``
    lie more than ``EARNINGS_CONFLICT_DAYS`` apart, else ``None``."""
    firm = {
        name: date.fromisoformat(view["date"])
        for name, view in providers.items()
        if view.get("date_status") in (DateStatus.CONFIRMED.value, DateStatus.OCCURRED.value)
    }
    if firm and (max(firm.values()) - min(firm.values())).days > EARNINGS_CONFLICT_DAYS:
        return {name: d.isoformat() for name, d in sorted(firm.items())}
    return None


def _occurred_severity(own: EventSeverity, providers: Mapping[str, Any]) -> EventSeverity:
    """The largest of ``own`` and every occurred provider view's severity."""
    occurred = [
        EventSeverity(view["severity"])
        for view in providers.values()
        if view.get("date_status") == DateStatus.OCCURRED.value and view.get("severity")
    ]
    return max([own, *occurred], key=lambda s: s.rank)


def _without(mapping: Any, excluded: frozenset[str]) -> dict[str, Any]:
    return {k: v for k, v in (mapping or {}).items() if k not in excluded}


def merge_earnings(
    stored: Event | None,
    incoming: Event,
    priority: Mapping[str, int],
    excluded: frozenset[str] = frozenset(),
) -> Event:
    """Merge one provider's earnings row into the stored row (pure). Views,
    surprises and history of the ``excluded`` providers (consent withdrawn)
    are dropped, and a stored row one of them won is not a candidate."""
    candidates = [incoming]
    if stored is not None and stored.source != incoming.source and stored.source not in excluded:
        candidates.append(stored)
    winner = max(candidates, key=lambda e: (earnings_rank(e), -_priority(priority, e.source)))

    providers: dict[str, Any] = {}
    surprises: dict[str, Any] = {}
    history: dict[str, Any] = {}
    if stored is not None:
        providers.update(stored.payload.get("providers") or {})
        providers.setdefault(stored.source, _provider_view(stored))
        surprises.update(stored.payload.get("surprises") or {})
        history.update(stored.payload.get("history") or {})
    providers[incoming.source] = _provider_view(incoming)
    surprises.update(incoming.payload.get("surprises") or {})
    history.update(incoming.payload.get("history") or {})
    providers = _without(providers, excluded)
    surprises = _without(surprises, excluded)
    history = _without(history, excluded)

    payload = {
        k: v
        for k, v in winner.payload.items()
        if k not in ("conflict", "conflict_dates", "surprises", "history")
    }
    payload["providers"] = providers
    if surprises:
        payload["surprises"] = surprises
    if history:
        payload["history"] = history
    conflict_dates = _earnings_conflict(providers)
    if conflict_dates is not None:
        payload["conflict"] = True
        payload["conflict_dates"] = conflict_dates

    severity = winner.severity
    if winner.date_status is DateStatus.OCCURRED:
        severity = _occurred_severity(severity, providers)

    others = [e for e in (stored, incoming) if e is not None]
    return winner.model_copy(
        update={
            "payload": payload,
            "severity": severity,
            "symbols": _union(winner.symbols, *(e.symbols for e in others)),
            "symbol": winner.symbol or next((e.symbol for e in others if e.symbol), None),
            "cik": winner.cik or next((e.cik for e in others if e.cik), None),
        }
    )


def _merge_also_reported(winner: Event, other: Event) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    seen = {winner.url}
    for entry in [
        *(winner.payload.get("also_reported_by") or []),
        *(other.payload.get("also_reported_by") or []),
    ]:
        url = entry.get("url") if isinstance(entry, dict) else None
        if url in seen:
            continue
        seen.add(url)
        entries.append(entry)
    return entries


def merge_generic(stored: Event | None, incoming: Event, priority: Mapping[str, int]) -> Event:
    """Merge a non-earnings row (pure). The same source replaces its own row; between
    two sources the one listed first wins and a date disagreement is flagged."""
    if stored is None:
        return incoming
    same_source = stored.source == incoming.source
    if same_source or _priority(priority, incoming.source) <= _priority(priority, stored.source):
        winner, other = incoming, stored
    else:
        winner, other = stored, incoming
    payload = {k: v for k, v in winner.payload.items() if k not in ("conflict", "conflict_dates")}
    if winner.type is EventType.NEWS:
        payload["also_reported_by"] = _merge_also_reported(winner, other)
    if not same_source and stored.date != incoming.date:
        payload["conflict"] = True
        payload["conflict_dates"] = {
            stored.source: stored.date.isoformat(),
            incoming.source: incoming.date.isoformat(),
        }
    return winner.model_copy(
        update={
            "payload": payload,
            "symbols": _union(winner.symbols, other.symbols),
            "symbol": winner.symbol or other.symbol,
            "cik": winner.cik or other.cik,
        }
    )


def merge_event(
    stored: Event | None,
    incoming: Event,
    priority: Mapping[str, int],
    excluded: frozenset[str] = frozenset(),
) -> Event:
    """Merge ``incoming`` into ``stored`` (pure). Data from the ``excluded``
    sources (consent withdrawn) in the stored row does not carry over."""
    if incoming.type is EventType.EARNINGS:
        return merge_earnings(stored, incoming, priority, excluded)
    return merge_generic(without_sources(stored, excluded), incoming, priority)


def without_sources(event: Event | None, excluded: frozenset[str]) -> Event | None:
    """``event`` with every trace of the ``excluded`` sources removed (pure):
    ``None`` when one of them supplied the row, else the row without their
    provider views, surprises, history and also-reported entries, and with the
    date conflict and an occurred earnings severity worked out again from the
    sources that remain. The row itself is returned when nothing changes."""
    if event is None or not excluded:
        return event
    if event.source in excluded:
        return None
    old = event.payload
    payload = dict(old)
    for key in ("providers", "surprises", "history"):
        if isinstance(old.get(key), dict):
            kept = _without(old[key], excluded)
            if kept or key == "providers":
                payload[key] = kept
            else:
                payload.pop(key)
    if isinstance(old.get("also_reported_by"), list):
        payload["also_reported_by"] = [
            entry
            for entry in old["also_reported_by"]
            if not (isinstance(entry, dict) and entry.get("source") in excluded)
        ]
    severity = event.severity
    rework = False  # whether the conflict flag is worked out again
    conflict_dates: dict[str, str] | None = None
    if event.type is EventType.EARNINGS and isinstance(old.get("providers"), dict):
        providers = payload["providers"]
        if providers != old["providers"]:
            rework = True
            conflict_dates = _earnings_conflict(providers)
            if event.date_status is DateStatus.OCCURRED and event.source in providers:
                own = providers[event.source].get("severity")
                severity = _occurred_severity(EventSeverity(own or severity), providers)
    elif isinstance(old.get("conflict_dates"), dict):
        kept_dates = _without(old["conflict_dates"], excluded)
        if kept_dates != old["conflict_dates"]:
            rework = True
            conflict_dates = kept_dates if len(kept_dates) >= 2 else None
    if rework:
        payload.pop("conflict", None)
        payload.pop("conflict_dates", None)
        if conflict_dates is not None:
            payload["conflict"] = True
            payload["conflict_dates"] = conflict_dates
    if payload == old and severity is event.severity:
        return event
    return event.model_copy(update={"payload": payload, "severity": severity})


def visible_view(event: Event, config: Config, sources: Iterable[object] = ()) -> Event | None:
    """The row as every query, page and prompt may use it, or ``None``: a
    retired projection is never used, and nothing from a consent-gated source
    whose switch is off now (``switched_off_sources``) is used either (see
    ``without_sources``)."""
    if event.payload.get("superseded_by"):
        return None
    return without_sources(event, switched_off_sources(config, sources))


def visible_event(event: Event, config: Config) -> bool:
    """Whether a stored row may be shown or used at all (``visible_view``)."""
    return visible_view(event, config) is not None


def fan_out(event: Event, cik_symbols: Mapping[str, Sequence[str]]) -> Event:
    """Extend ``event.symbols`` with every held share class of the event's issuer."""
    cik = normalize_cik(event.cik)
    held = cik_symbols.get(cik or "", ())
    if not held:
        return event
    symbols = _union(event.symbols, held)
    if symbols == event.symbols:
        return event
    return event.model_copy(update={"symbols": symbols, "symbol": event.symbol or symbols[0]})


def held_symbols(snapshot: PortfolioSnapshot | None) -> list[str]:
    """Market symbols of every non-cash holding (underlyings for options), sorted."""
    if snapshot is None:
        return []
    return sorted(
        {
            p.instrument.market_symbol
            for p in snapshot.positions
            if p.instrument.asset_class is not AssetClass.CASH and p.instrument.market_symbol
        }
    )


def cik_map(info: Mapping[str, SecurityInfo], symbols: Iterable[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for symbol in symbols:
        sec = info.get(symbol)
        cik = normalize_cik(sec.cik) if sec is not None else None
        if cik:
            out.setdefault(cik, []).append(symbol)
    return out


def expiry_severity(expiry: date, today: date) -> EventSeverity:
    days = (expiry - today).days
    if days < 0:
        return EventSeverity.INFO
    if days <= EXPIRY_MEDIUM_DAYS:
        return EventSeverity.MEDIUM
    if days <= EXPIRY_LOW_DAYS:
        return EventSeverity.LOW
    return EventSeverity.INFO


def option_expiry_events(snapshot: PortfolioSnapshot, today: date, lang: str = "en") -> list[Event]:
    """One ``OPTION_EXPIRY`` event per held option contract (pure).

    Severity (fixed table): expiry within ``EXPIRY_MEDIUM_DAYS`` calendar days =
    medium, within ``EXPIRY_LOW_DAYS`` = low, later or already past = info. The
    underlying price is not known here, so moneyness is not judged."""
    quantities: dict[str, float] = {}
    instruments = {}
    for position in snapshot.positions:
        inst = position.instrument
        if not inst.is_option or inst.expiry is None:
            continue
        quantities[inst.key] = quantities.get(inst.key, 0.0) + position.quantity
        instruments[inst.key] = inst
    events: list[Event] = []
    for key, inst in sorted(instruments.items()):
        quantity = quantities[key]
        if abs(quantity) < 1e-9:
            continue
        assert inst.expiry is not None
        short = quantity < 0
        right = inst.right.value if inst.right else None
        title = tr(
            MESSAGES["expiry.title"],
            lang,
            key=key,
            side=tr(MESSAGES["expiry.short" if short else "expiry.long"], lang),
            qty=fmt_num(abs(quantity), 0),
            right=tr(MESSAGES[f"expiry.{right}"], lang) if right else "-",
            strike=fmt_num(inst.strike, 2) if inst.strike is not None else "-",
        )
        events.append(
            Event.build(
                dedupe_key=f"expiry:{key}",
                type=EventType.OPTION_EXPIRY,
                subtype=right,
                severity=expiry_severity(inst.expiry, today),
                symbol=inst.market_symbol,
                date=inst.expiry,
                time_of_day=TimeOfDay.UNKNOWN,
                date_status=DateStatus.OCCURRED if inst.expiry < today else DateStatus.CONFIRMED,
                title=title,
                source=OPTION_EXPIRY_SOURCE,
                source_ref=key,
                licence=Licence.UNKNOWN,
                payload={
                    "instrument_key": key,
                    "underlying": inst.market_symbol,
                    "right": right,
                    "strike": inst.strike,
                    "expiry": inst.expiry.isoformat(),
                    "quantity": quantity,
                    "multiplier": inst.multiplier,
                    "short": short,
                    "held": True,
                },
            )
        )
    return events


def _sort_key(event: Event) -> tuple[date, datetime, int, str]:
    moment = event.time or datetime.min.replace(tzinfo=UTC)
    return (event.date, moment, -event.severity.rank, event.id)


# -- the service ---------------------------------------------------------------------


class EventService:
    """Runs the event sources and owns the merge into the store (see module docstring).

    ``sources`` defaults to ``events.default_sources(config, http, store)``.
    ``disabled`` lists source names the user turned off. ``clock`` returns the
    current UTC time (tests pass a fixed one)."""

    def __init__(
        self,
        store: Store,
        config: Config,
        http: Http,
        sources: Sequence[EventSource] | None = None,
        *,
        disabled: Iterable[str] = (),
        clock: Callable[[], datetime] = utcnow,
    ):
        self.store = store
        self.config = config
        self.http = http
        if sources is None:
            from . import default_sources

            sources = default_sources(config, http, store)
        self.sources: list[EventSource] = list(sources)
        if store.path != ":memory:":
            # Sources that keep files of their own (yfinance's caches) keep them
            # in the app's data folder, next to the database.
            data_folder = Path(store.path).parent
            for source in self.sources:
                use_data_folder = getattr(source, "use_data_folder", None)
                if callable(use_data_folder):
                    use_data_folder(data_folder)
        self.disabled = frozenset(disabled)
        self._clock = clock
        # Each row as it was before the running refresh touched it (None = new in
        # this refresh); see ``_commit``.
        self._originals: dict[str, Event | None] = {}
        self._update_runs: dict[str, SourceRun] = {}  # run that counted a row's update
        # Consent-gated sources switched off when the running refresh started:
        # their stored data does not carry into merged rows.
        self._off: frozenset[str] = frozenset()
        # ``refresh`` keeps per-refresh state on the instance; a scheduled run and
        # a web-triggered one must not interleave.
        self._refresh_lock = threading.Lock()
        self.lang = config.general.language

    # -- refresh -------------------------------------------------------------

    def refresh(
        self,
        snapshot: PortfolioSnapshot | None,
        info: Mapping[str, SecurityInfo] | None,
        today: date,
        *,
        back_days: int | None = None,
        ahead_days: int | None = None,
    ) -> RefreshReport:
        """Run every enabled source for the snapshot's holdings and merge the
        results. ``back_days`` / ``ahead_days`` default to
        ``config.review.events_back_days`` / ``events_ahead_days``; the earnings
        and distribution sources look at least ``NEXT_DATES_AHEAD_DAYS`` ahead.
        Concurrent calls on one service wait for each other."""
        with self._refresh_lock:
            return self._refresh(snapshot, info, today, back_days, ahead_days)

    def _refresh(
        self,
        snapshot: PortfolioSnapshot | None,
        info: Mapping[str, SecurityInfo] | None,
        today: date,
        back_days: int | None,
        ahead_days: int | None,
    ) -> RefreshReport:
        back = self.config.review.events_back_days if back_days is None else back_days
        ahead = self.config.review.events_ahead_days if ahead_days is None else ahead_days
        symbols = held_symbols(snapshot)
        info_map = {k.upper(): v for k, v in (info or {}).items()}
        query = EventQuery(
            symbols=symbols,
            info={s: info_map[s] for s in symbols if s in info_map},
            start=today - timedelta(days=back),
            end=today + timedelta(days=ahead),
            today=today,
        )
        report = RefreshReport(
            started_at=self._clock(),
            today=today,
            window_start=query.start,
            window_end=query.end,
            symbols=symbols,
        )
        self._originals = {}
        self._update_runs = {}
        self._off = self._switched_off()
        for source in self.sources:
            # Per-refresh state of a source (the Yahoo sources' unreachable mark).
            begin_refresh = getattr(source, "begin_refresh", None)
            if callable(begin_refresh):
                begin_refresh()
        priority = {s.name: i for i, s in enumerate(self.sources)}
        priority.setdefault(OPTION_EXPIRY_SOURCE, len(priority))
        ciks = cik_map(info_map, symbols)
        long_query = query.model_copy(
            update={"end": max(query.end, today + timedelta(days=NEXT_DATES_AHEAD_DAYS))}
        )
        news_pool = [
            e
            for e in self.store.events(
                start=query.start - timedelta(days=2),
                end=query.end + timedelta(days=2),
                types=[EventType.NEWS],
            )
            if e.source not in self._off
        ]
        for source in self.sources:
            source_query = long_query if source.name in NEXT_DATES_SOURCES else query
            run = self._run_source(source, source_query, priority, ciks, news_pool)
            if run.ok and source.name in DISTRIBUTION_SOURCES:
                try:
                    self._retire_projections(today, run)
                except Exception as exc:  # keep the fetched rows; say what was not done
                    run.status = SourceRunStatus.PARTIAL
                    run.notes.append(self._unexpected("error.merge", source.name, exc))
            report.sources.append(run)
        if snapshot is not None:
            report.sources.append(self._expiries(snapshot, today, priority, query.start))
        report.finished_at = self._clock()
        self.store.cache_put(
            REPORT_CACHE_NAMESPACE, REPORT_CACHE_KEY, report.model_dump(mode="json")
        )
        return report

    def last_report(self) -> RefreshReport | None:
        """The report of the last refresh, or ``None`` (also when unreadable)."""
        data = self.store.cache_get(REPORT_CACHE_NAMESPACE, REPORT_CACHE_KEY)
        if data is None:
            return None
        try:
            return RefreshReport.model_validate(data)
        except ValueError:
            return None  # stored in a shape this model does not read; the next refresh replaces it

    def _skip_reason(self, source: EventSource) -> SourceRun | None:
        name = source.name
        if name in self.disabled:
            return SourceRun(
                name=name,
                status=SourceRunStatus.DISABLED,
                detail=tr(MESSAGES["skip.disabled"], self.lang),
            )
        if getattr(source, "requires_consent", False):
            setting = consent_setting_for(source)
            if not consent_given(self.config, setting):
                return SourceRun(
                    name=name,
                    status=SourceRunStatus.NEEDS_CONSENT,
                    detail=tr(
                        MESSAGES["skip.consent"],
                        self.lang,
                        switch=consent_switch_label(setting, self.lang),
                    ),
                )
        key = getattr(source, "requires_key", None)
        if key and not (self.config.marketdata.api_keys.get(key) or "").strip():
            return SourceRun(
                name=name,
                status=SourceRunStatus.NEEDS_KEY,
                detail=tr(MESSAGES["skip.key"], self.lang, key=key),
            )
        if name in CONTACT_SOURCES and not self.config.general.contact_email.strip():
            return SourceRun(
                name=name,
                status=SourceRunStatus.NEEDS_CONTACT,
                detail=tr(MESSAGES["skip.contact"], self.lang),
            )
        return None

    def _secrets(self) -> tuple[str, ...]:
        cfg = self.config
        values = [
            *cfg.marketdata.api_keys.values(),
            cfg.broker.ibkr_flex.token,
            *(b.api_key for b in cfg.llm.backends.values()),
        ]
        return tuple(v for v in values if v)

    def _unexpected(self, key: str, source: str, exc: Exception) -> str:
        reason = redact(str(exc), self._secrets())[:300]
        return tr(MESSAGES[key], self.lang, source=source, kind=type(exc).__name__, reason=reason)

    def _run_source(
        self,
        source: EventSource,
        query: EventQuery,
        priority: Mapping[str, int],
        ciks: Mapping[str, Sequence[str]],
        news_pool: list[Event],
    ) -> SourceRun:
        skipped = self._skip_reason(source)
        if skipped is not None:
            return skipped
        run = SourceRun(name=source.name, status=SourceRunStatus.OK)
        try:
            events = list(source.fetch(query))
        except SourceError as exc:
            run.status = SourceRunStatus.ERROR
            run.detail = redact(str(exc), self._secrets())
            run.notes = _source_notes(source)
            run.failed_symbols = list(getattr(exc, "failed_symbols", None) or [])
            return run
        except Exception as exc:  # a bug or an unforeseen answer in one source
            run.status = SourceRunStatus.ERROR
            run.detail = self._unexpected("error.unexpected", source.name, exc)
            return run
        run.fetched = len(events)
        run.notes = _source_notes(source)
        run.failed_symbols = [str(s) for s in getattr(source, "last_failed_symbols", None) or []]
        if _source_partial(source):
            run.status = SourceRunStatus.PARTIAL
        try:
            for event in events:
                outcome = self._merge_one(event, priority, ciks, news_pool, run)
                _count(run, outcome)
        except Exception as exc:  # e.g. a row the store cannot validate
            run.status = SourceRunStatus.ERROR
            run.detail = self._unexpected("error.merge", source.name, exc)
        return run

    def _merge_one(
        self,
        event: Event,
        priority: Mapping[str, int],
        ciks: Mapping[str, Sequence[str]],
        news_pool: list[Event],
        run: SourceRun,
    ) -> str:
        event = canonical(fan_out(event, ciks))
        stored = self.store.get_event(event.id)
        if stored is None and event.type is EventType.NEWS:
            twin = next(
                (e for e in news_pool if is_near_duplicate(e, event, window=NEWS_DUPLICATE_WINDOW)),
                None,
            )
            if twin is not None:
                # The pool holds no row of a switched-off source, so ``kept`` is a row.
                kept = without_sources(twin, self._off) or twin
                merged = canonical(add_also_reported(kept, event))
                outcome, saved = self._commit(twin, merged, run)
                news_pool[news_pool.index(twin)] = saved
                return outcome
        merged = canonical(merge_event(stored, event, priority, self._off))
        outcome, saved = self._commit(stored, merged, run)
        if saved.type is EventType.NEWS:
            if stored is not None and stored in news_pool:
                news_pool[news_pool.index(stored)] = saved
            elif stored is None:
                news_pool.append(saved)
        return outcome

    def _commit(
        self, stored: Event | None, merged: Event, run: SourceRun
    ) -> tuple[Literal["new", "updated", "refreshed", "unchanged"], Event]:
        now = self._clock()
        # Materiality is judged against the row as it was when this refresh
        # started, so several sources touching one row give at most one new
        # revision, and changes that cancel out within a refresh (one source
        # drops a conflict flag, the next adds it back) give none.
        if merged.id not in self._originals:
            self._originals[merged.id] = stored
        original = self._originals[merged.id]
        if stored is None:
            final = merged.model_copy(
                update={"first_seen_at": now, "updated_at": now, "revision": 1}
            )
            self.store.upsert_events([final])
            return "new", final
        if original is None:
            # Inserted earlier in this refresh: still revision 1.
            keep = {
                "first_seen_at": stored.first_seen_at or now,
                "updated_at": stored.updated_at,
                "revision": 1,
            }
            outcome: Literal["updated", "refreshed"] = "refreshed"
        elif is_material_change(original, merged):
            keep = {
                "first_seen_at": original.first_seen_at or now,
                "updated_at": now if stored.revision == original.revision else stored.updated_at,
                "revision": original.revision + 1,
            }
            outcome = "updated" if stored.revision == original.revision else "refreshed"
        else:
            keep = {
                "first_seen_at": original.first_seen_at or now,
                "updated_at": original.updated_at,
                "revision": original.revision,
            }
            outcome = "refreshed"
            counted = self._update_runs.pop(merged.id, None)
            if counted is not None and stored.revision != original.revision:
                # An earlier source's change was undone: it is no longer an update.
                counted.updated_events -= 1
                counted.refreshed_events += 1
        final = merged.model_copy(update=keep)
        if _json(final) == _json(stored):
            return "unchanged", stored
        self.store.upsert_events([final])
        if outcome == "updated":
            self._update_runs[merged.id] = run
        return outcome, final

    def _retire_projections(self, today: date, run: SourceRun) -> None:
        """Retire projected ex-dates the provider has overtaken (module docstring).
        Only future projections are looked at; past ones are history either way."""
        rows = self.store.events(start=today, types=[EventType.DISTRIBUTION])
        projected = [
            e
            for e in rows
            if e.payload.get("estimated") is True and not e.payload.get("superseded_by")
        ]
        if not projected:
            return
        firm = self.store.events(
            start=today - timedelta(days=NEXT_DATES_AHEAD_DAYS), types=[EventType.DISTRIBUTION]
        )
        firm = [e for e in firm if not e.payload.get("estimated")]
        retired = 0
        for row in projected:
            basis = [d for d in row.payload.get("basis_ex_dates") or [] if isinstance(d, str)]
            try:
                last_basis = max(date.fromisoformat(d) for d in basis) if basis else None
            except ValueError:
                last_basis = None
            if last_basis is None:
                continue  # cannot tell which payment the projection stands for
            symbols = set(row.symbols) | ({row.symbol} if row.symbol else set())
            real = sorted(
                (e for e in firm if e.applies_to(symbols) and e.date > last_basis),
                key=lambda e: e.date,
            )
            if not real:
                continue
            merged = row.model_copy(
                update={
                    "payload": {**row.payload, "superseded_by": real[0].id},
                    "severity": EventSeverity.INFO,
                }
            )
            _count(run, self._commit(row, canonical(merged), run)[0])
            retired += 1
        if retired:
            run.notes.append(tr(MESSAGES["note.superseded"], self.lang, count=retired))

    def _expiries(
        self,
        snapshot: PortfolioSnapshot,
        today: date,
        priority: Mapping[str, int],
        window_start: date,
    ) -> SourceRun:
        run = SourceRun(name=OPTION_EXPIRY_SOURCE, status=SourceRunStatus.OK)
        try:
            events = option_expiry_events(snapshot, today, self.lang)
            run.fetched = len(events)
            held = {e.dedupe_key for e in events}
            for event in events:
                stored = self.store.get_event(event.id)
                merged = canonical(merge_event(stored, event, priority))
                _count(run, self._commit(stored, merged, run)[0])
            closed = 0
            for stored in self.store.events(start=window_start, types=[EventType.OPTION_EXPIRY]):
                if stored.dedupe_key in held:
                    continue
                if stored.date < today:
                    # Expired and no longer reported: it happened, whether the
                    # contract was held to expiry or closed before.
                    if (
                        stored.date_status is not DateStatus.OCCURRED
                        or stored.severity is not EventSeverity.INFO
                    ):
                        merged = stored.model_copy(
                            update={
                                "date_status": DateStatus.OCCURRED,
                                "severity": EventSeverity.INFO,
                            }
                        )
                        _count(run, self._commit(stored, canonical(merged), run)[0])
                    continue
                if stored.payload.get("held") is False:
                    continue
                key = stored.payload.get("instrument_key") or stored.dedupe_key
                merged = stored.model_copy(
                    update={
                        "payload": {**stored.payload, "held": False},
                        "severity": EventSeverity.INFO,
                        "title": tr(MESSAGES["expiry.title_closed"], self.lang, key=key),
                    }
                )
                _count(run, self._commit(stored, canonical(merged), run)[0])
                closed += 1
            if closed:
                run.notes.append(tr(MESSAGES["note.closed"], self.lang, count=closed))
        except Exception as exc:  # never let the expiry pass fail the refresh
            run.status = SourceRunStatus.ERROR
            run.detail = self._unexpected("error.merge", OPTION_EXPIRY_SOURCE, exc)
        return run

    # -- queries ---------------------------------------------------------------

    def upcoming(
        self,
        symbols: Iterable[str] | None,
        today: date,
        ahead_days: int | None = None,
        *,
        types: Iterable[EventType] | None = None,
        min_severity: EventSeverity | None = None,
        all_macro: bool = False,
    ) -> list[Event]:
        """Events that have not happened yet, dated ``today`` .. ``today + ahead_days``
        (default ``config.review.events_ahead_days``), soonest first. ``symbols``
        keeps events for those tickers plus market-wide ones; ``None`` = all.
        Expiries of contracts no longer held, retired projections and (unless
        ``all_macro``) Treasury bill auctions are left out."""
        ahead = self.config.review.events_ahead_days if ahead_days is None else ahead_days
        rows = self.store.events(
            symbols=symbols,
            start=today,
            end=today + timedelta(days=ahead),
            types=types,
            min_severity=min_severity,
        )
        out = [
            e
            for e in self._visible(rows, all_macro, min_severity)
            if e.date_status is not DateStatus.OCCURRED
            and not (e.type is EventType.OPTION_EXPIRY and e.payload.get("held") is False)
        ]
        return sorted(out, key=_sort_key)

    def recent(
        self,
        symbols: Iterable[str] | None,
        today: date,
        back_days: int | None = None,
        *,
        types: Iterable[EventType] | None = None,
        min_severity: EventSeverity | None = None,
        all_macro: bool = False,
    ) -> list[Event]:
        """Events that happened from ``today - back_days`` (default
        ``config.review.events_back_days``) up to today, newest first. Together
        with ``upcoming`` this splits the window without overlap: an event dated
        today is recent only once it has occurred. Retired projections and
        (unless ``all_macro``) Treasury bill auctions are left out."""
        back = self.config.review.events_back_days if back_days is None else back_days
        rows = self.store.events(
            symbols=symbols,
            start=today - timedelta(days=back),
            end=today,
            types=types,
            min_severity=min_severity,
        )
        out = [
            e
            for e in self._visible(rows, all_macro, min_severity)
            if e.date < today or e.date_status is DateStatus.OCCURRED
        ]
        return sorted(out, key=_sort_key, reverse=True)

    def next_dates(self, symbols: Iterable[str], today: date) -> list[Event]:
        """For each symbol, its next earnings event and its next ex-dividend
        (distribution) event, however far ahead, ordered by date. "Next" means
        dated ``today`` or later and not yet occurred. Earnings rows of several
        keys for the same coming report (dated within ``SAME_REPORT_DAYS`` of the
        earliest) are resolved by the earnings precedence (``earnings_rank``),
        then the earlier date, then the source listed first; an event shared by
        several symbols (share classes) appears once. How far ahead dates are
        known depends on the sources (``NEXT_DATES_AHEAD_DAYS``)."""
        wanted = [s.upper() for s in dict.fromkeys(symbols) if s and s.strip()]
        if not wanted:
            return []
        rows = self.store.events(
            symbols=wanted,
            start=today,
            types=[EventType.EARNINGS, EventType.DISTRIBUTION],
            include_market_wide=False,
        )
        rows = [e for e in self._visible(rows, False) if e.date_status is not DateStatus.OCCURRED]
        priority = {s.name: i for i, s in enumerate(self.sources)}
        chosen: dict[str, Event] = {}
        for symbol in wanted:
            mine = [e for e in rows if e.applies_to({symbol})]
            earnings = [e for e in mine if e.type is EventType.EARNINGS]
            if earnings:
                first = min(e.date for e in earnings)
                same = [e for e in earnings if (e.date - first).days <= SAME_REPORT_DAYS]
                best = max(
                    same,
                    key=lambda e: (
                        earnings_rank(e),
                        -e.date.toordinal(),
                        -_priority(priority, e.source),
                    ),
                )
                chosen.setdefault(best.id, best)
            dists = [e for e in mine if e.type is EventType.DISTRIBUTION]
            if dists:
                best = min(
                    dists,
                    key=lambda e: (
                        e.date,
                        bool(e.payload.get("estimated")),
                        _priority(priority, e.source),
                    ),
                )
                chosen.setdefault(best.id, best)
        return sorted(chosen.values(), key=_sort_key)

    def new_since(
        self,
        timestamp: datetime,
        min_severity: EventSeverity = EventSeverity.INFO,
        symbols: Iterable[str] | None = None,
        *,
        all_macro: bool = False,
    ) -> list[Event]:
        """Events first seen, or materially changed, at or after ``timestamp``
        (timezone-aware), at least ``min_severity``, oldest change first.
        Retired projections and (unless ``all_macro``) Treasury bill auctions
        are left out."""
        if timestamp.tzinfo is None:
            raise ValueError("timestamp must be timezone-aware (UTC)")
        rows = self.store.events(symbols=symbols, min_severity=min_severity)
        rows = self._visible(rows, all_macro, min_severity)

        def changed_at(e: Event) -> datetime | None:
            if e.first_seen_at is not None and e.first_seen_at >= timestamp:
                return e.first_seen_at
            if e.revision > 1 and e.updated_at is not None and e.updated_at >= timestamp:
                return e.updated_at
            return None

        hits = [(at, e) for e in rows if (at := changed_at(e)) is not None]
        return [e for _, e in sorted(hits, key=lambda pair: (pair[0], pair[1].id))]

    def _switched_off(self) -> frozenset[str]:
        return switched_off_sources(self.config, self.sources)

    def _visible(
        self,
        rows: Iterable[Event],
        all_macro: bool,
        min_severity: EventSeverity | None = None,
    ) -> list[Event]:
        """What a query returns of ``rows``: each row as ``visible_view`` gives
        it (retired projections and rows of switched-off sources left out),
        Treasury bill auctions only when the caller asks for every macro event,
        and ``min_severity`` checked again because a view can be milder."""
        off = self._switched_off()
        out: list[Event] = []
        for row in rows:
            if row.payload.get("superseded_by"):
                continue
            view = without_sources(row, off)
            if view is None or (not all_macro and is_bill_auction(view)):
                continue
            if min_severity is not None and view.severity.rank < min_severity.rank:
                continue
            out.append(view)
        return out


# -- helpers --------------------------------------------------------------------------


def _count(run: SourceRun, outcome: str) -> None:
    if outcome == "new":
        run.new_events += 1
    elif outcome == "updated":
        run.updated_events += 1
    elif outcome == "refreshed":
        run.refreshed_events += 1


def _source_notes(source: Any) -> list[str]:
    """Partial-read notes a source left behind (``last_notes`` or ``last_report``)."""
    notes = [str(n) for n in getattr(source, "last_notes", None) or []]
    report = getattr(source, "last_report", None)
    if report is not None:
        notes += [str(n) for n in getattr(report, "failures", None) or []]
        notes += [str(n) for n in getattr(report, "notes", None) or []]
    return notes


def _source_partial(source: Any) -> bool:
    if getattr(source, "last_partial", False):
        return True
    report = getattr(source, "last_report", None)
    return bool(report is not None and getattr(report, "failures", None))


__all__ = [
    "CONTACT_SOURCES",
    "NEXT_DATES_AHEAD_DAYS",
    "OPTION_EXPIRY_SOURCE",
    "VOLATILE_PAYLOAD_KEYS",
    "EventService",
    "RefreshReport",
    "SourceRun",
    "SourceRunStatus",
    "canonical",
    "earnings_rank",
    "expiry_severity",
    "fan_out",
    "held_symbols",
    "is_material_change",
    "merge_earnings",
    "merge_event",
    "merge_generic",
    "option_expiry_events",
    "visible_event",
    "visible_view",
    "without_sources",
]
