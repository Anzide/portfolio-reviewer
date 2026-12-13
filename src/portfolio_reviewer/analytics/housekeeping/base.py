"""Housekeeping checks: shared result types, the input context and the registry.

A housekeeping check is a deterministic rule over the portfolio (wash sales,
holding periods, option expiry, margin cushion, idle cash, ...). It reads a
``HousekeepingContext`` and yields ``CheckResult`` objects for things worth
telling the user, and ``NotEvaluated`` records for things it could not decide
because data is missing or the rule does not apply. Checks are pure: they never
read the store, the network or the clock; the engine builds the context.

Writing a check
---------------
Put the check in its own module in this package (it is imported automatically
by ``load_builtin_checks``) and register it::

    from .base import CheckFamily, HousekeepingContext, register_check
    from ...findings.models import Severity

    MESSAGES = {"title": {"en": "{pct} of the account is idle cash",
                          "zh": "账户有 {pct} 是闲置现金"}, ...}

    @register_check(
        "cash.idle",
        family=CheckFamily.CASH,
        research_ids=("CA-1",),
        params={"margin_over_target": 0.10},
        description={"en": "Idle cash share", "zh": "闲置现金占比"},
    )
    def idle_cash(ctx: HousekeepingContext):
        margin = ctx.param("cash.idle", "margin_over_target")
        ...
        yield ctx.result(
            "cash.idle",
            severity=Severity.INFO,
            title=ctx.tr(MESSAGES["title"], pct=fmt_pct(share)),
            body=ctx.tr(MESSAGES["body"], ...),
            facts={"cash": cash, "net_liquidation": nlv, "share": share},
            dedupe_key=f"cash.idle:{ctx.account_id}",
        )

Rules every check follows
-------------------------
* ``facts`` holds the exact numbers the text uses, so the evidence validator can
  find every number of ``title`` and ``body`` in it. Values must be JSON-safe;
  ``CheckResult`` converts dates and enums and rejects NaN and infinity (put
  ``None`` instead).
* Text goes through ``ctx.tr`` with English and Chinese templates.
* ``dedupe_key`` must be stable across runs for the same ongoing issue (build it
  from account, instrument key, trade id, lot date, ex-date; never from the run
  date unless the issue is about that date).
* Checks of the tax family set ``tax_pro=True``: ``ctx.result`` then appends the
  assumptions and the "not tax advice" footer to the body.
* A check that cannot run returns ``ctx.not_evaluated(...)`` with a reason the
  user can read. It never stays silent about missing data.
* Thresholds are registry ``params`` with documented defaults; users override
  them through ``HousekeepingContext.params`` (key ``"{check_id}.{name}"``).
  Portfolio-level thresholds that already live in ``ReviewConfig`` are read
  from ``ctx.review``.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import math
import pkgutil
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from enum import Enum, StrEnum
from typing import Any, Literal
from zoneinfo import ZoneInfo

from pydantic import Field, field_validator

from ...config import ReviewConfig, TaxConfig
from ...events.models import Event, EventType
from ...findings.models import Evidence, EvidenceKind, Finding, FindingKind, Severity
from ...i18n import Lang, Text, tr
from ...marketdata.base import CorporateAction, CorporateActionKind, OptionQuote, SecurityInfo
from ...models import (
    CashTransaction,
    Instrument,
    Lot,
    Model,
    PortfolioSnapshot,
    Position,
    Trade,
)

log = logging.getLogger(__name__)

EXCHANGE_TZ = ZoneInfo("America/New_York")
TaxProfile = Literal["us_taxable", "us_ira", "non_us", "off"]
TAX_PROFILES: tuple[str, ...] = ("us_taxable", "us_ira", "non_us", "off")


# -- small helpers -----------------------------------------------------------


def exchange_date(value: datetime | date) -> date:
    """Exchange-local (US/Eastern) calendar date of a timestamp.

    Timezone-aware datetimes are converted to New York time first, so a trade at
    19:30 ET (00:30 UTC the next day) keeps its own trade date. Naive datetimes
    are taken as already local (the models use naive midnight of the trade date
    when the source has no time)."""
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            return value.astimezone(EXCHANGE_TZ).date()
        return value.date()
    return value


def fmt_qty(value: float) -> str:
    """12.0 -> '12', 12.3456 -> '12.3456', 1500 -> '1,500'."""
    if abs(value - round(value)) < 1e-9:
        return f"{round(value):,}"
    return f"{value:,.6f}".rstrip("0").rstrip(".")


def finite_or_none(value: float | None) -> float | None:
    """``None`` for NaN / infinity, the value otherwise."""
    if value is None or not math.isfinite(value):
        return None
    return float(value)


def jsonable(value: Any, _path: str = "facts") -> Any:
    """Convert ``value`` into plain JSON types: dates become ISO strings, enums
    their value, models their JSON dump, sets sorted lists. Raises ``ValueError``
    on NaN / infinity and on types that have no JSON form, so a bad number is a
    bug at the check, not a ``NaN`` in the facts file."""
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{_path} is not finite ({value}); use None for unknown numbers")
        return value
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, Model):
        return jsonable(value.model_dump(mode="json"), _path)
    if isinstance(value, Mapping):
        return {str(k): jsonable(v, f"{_path}.{k}") for k, v in value.items()}
    if isinstance(value, set | frozenset):
        return sorted(jsonable(v, _path) for v in value)
    if isinstance(value, list | tuple):
        return [jsonable(v, f"{_path}[{i}]") for i, v in enumerate(value)]
    # numpy scalars and similar
    if hasattr(value, "item"):
        return jsonable(value.item(), _path)
    raise ValueError(f"{_path} has a type with no JSON form: {type(value).__name__}")


# -- results -----------------------------------------------------------------


class CheckFamily(StrEnum):
    TAX = "tax"
    OPTIONS = "options"
    DIVIDENDS = "dividends"
    MARGIN = "margin"
    CASH = "cash"
    CONCENTRATION = "concentration"
    CORPORATE_ACTIONS = "corporate_actions"
    DATA = "data"


class CheckResult(Model):
    """One thing a check wants to tell the user, with the numbers behind it."""

    check_id: str  # registry id, e.g. "tax.wash_sale.triggered"
    family: CheckFamily
    severity: Severity
    title: str  # rendered in ``language``
    body: str  # Markdown, rendered in ``language``; includes assumptions and footer
    language: Lang = "en"
    facts: dict[str, Any] = Field(default_factory=dict)  # exact numbers used, JSON-safe
    instrument_keys: list[str] = Field(default_factory=list)
    account_id: str | None = None
    as_of: date
    deadline: date | None = None  # e.g. the first safe repurchase date
    tax_pro: bool = False  # confirm with a tax professional before acting
    assumptions: list[str] = Field(default_factory=list)  # rendered sentences
    dedupe_key: str  # stable across runs for the same ongoing issue

    @field_validator("facts", mode="before")
    @classmethod
    def _json_safe(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            raise ValueError("facts must be a mapping")
        return jsonable(value)


class NotEvaluatedReason(StrEnum):
    TAX_PROFILE = "tax_profile"  # the account's tax profile switches the check off
    MISSING_DATA = "missing_data"  # an input the check needs is absent
    NOT_APPLICABLE = "not_applicable"  # the rule does not cover this case
    ERROR = "error"  # the check raised; ``detail["error"]`` has the type


class NotEvaluated(Model):
    """A check (or part of one) that could not be decided. Shown to the user so
    that silence is never mistaken for "all clear"."""

    check_id: str
    reason_code: NotEvaluatedReason
    reason: str  # rendered in the context language
    instrument_keys: list[str] = Field(default_factory=list)
    detail: dict[str, Any] = Field(default_factory=dict)

    @field_validator("detail", mode="before")
    @classmethod
    def _json_safe(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            raise ValueError("detail must be a mapping")
        return jsonable(value)


def finding_id(run_id: str, dedupe_key: str) -> str:
    """Deterministic finding id: the same issue in the same run has one id."""
    return hashlib.sha1(f"{run_id}|{dedupe_key}".encode()).hexdigest()[:16]


def to_finding(
    result: CheckResult,
    run_id: str,
    created_at: datetime,
    facts_path: str | None = None,
) -> Finding:
    """Turn a check result into a ``Finding`` of kind ``housekeeping``.

    ``facts_path`` is the dotted path of ``result`` inside the run's facts JSON
    (``HousekeepingReport.findings`` passes ``housekeeping.results.<i>``). When
    given, every top-level scalar fact and the deadline become ``fact``
    evidence, so the validator can resolve the numbers in the text. The
    deadline and the tax-professional flag are copied onto the finding."""
    evidence: list[Evidence] = []
    if facts_path:
        for name, value in result.facts.items():
            if isinstance(value, bool) or value is None or isinstance(value, dict | list):
                continue
            evidence.append(
                Evidence(
                    kind=EvidenceKind.FACT,
                    ref=f"{facts_path}.facts.{name}",
                    label=name,
                    value=str(value),
                )
            )
        if result.deadline is not None:
            evidence.append(
                Evidence(
                    kind=EvidenceKind.FACT,
                    ref=f"{facts_path}.deadline",
                    label="deadline",
                    value=result.deadline.isoformat(),
                )
            )
    return Finding(
        id=finding_id(run_id, result.dedupe_key),
        run_id=run_id,
        created_at=created_at,
        agent="rules",
        kind=FindingKind.HOUSEKEEPING,
        severity=result.severity,
        title=result.title,
        body=result.body,
        instrument_keys=list(result.instrument_keys),
        evidence=evidence,
        dedupe_key=result.dedupe_key,
        deadline=result.deadline,
        tax_pro=result.tax_pro,
    )


class HousekeepingReport(Model):
    """Everything one run of the housekeeping checks produced. The engine stores
    ``model_dump(mode="json")`` under the facts key ``housekeeping``."""

    account_id: str
    as_of: date
    language: Lang = "en"
    checks_run: list[str] = Field(default_factory=list)
    results: list[CheckResult] = Field(default_factory=list)
    not_evaluated: list[NotEvaluated] = Field(default_factory=list)

    def findings(
        self, run_id: str, created_at: datetime, facts_root: str = "housekeeping"
    ) -> list[Finding]:
        return [
            to_finding(r, run_id, created_at, f"{facts_root}.results.{i}")
            for i, r in enumerate(self.results)
        ]


# -- inputs ------------------------------------------------------------------


class Relation(StrEnum):
    """Wash-sale identity between two securities (research 1.3)."""

    SAME = "same"  # settled: substantially identical
    POSSIBLE = "possible"  # unsettled: may be treated as substantially identical
    DIFFERENT = "different"


class IdentityOverride(Model):
    """A user's own ruling on two symbols (e.g. two S&P 500 ETFs).

    Applies to the symbols themselves and to options on them."""

    symbol_a: str
    symbol_b: str
    relation: Relation
    note: str = ""


class ClosedLot(Model):
    """The part of one opening lot that a closing trade closed (IBKR Flex
    ``<Lot levelOfDetail="CLOSED_LOT">``). Optional input: without it the tax
    checks infer the closed lots first-in, first-out from the trade history."""

    account_id: str
    instrument_key: str
    close_trade_id: str  # ``Trade.trade_id`` of the closing trade
    open_trade_id: str | None = None  # ``Trade.trade_id`` of the opening trade, if known
    open_date: date  # trade date the lot was opened
    # In instrument units (shares / contracts). Stored as a positive number:
    # IBKR prints closing quantities with the closing trade's sign, so the sign
    # is dropped on input.
    quantity: float
    cost_basis_money: float | None = None  # positive cost of the closed part
    realized_pnl: float | None = None

    @field_validator("quantity")
    @classmethod
    def _positive_quantity(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("quantity must be a finite number")
        return abs(value)


class DividendEvent(Model):
    """One cash dividend of one symbol, normalized from whichever source had it."""

    symbol: str
    ex_date: date  # always the published ex-date; never derived from the record date
    amount_per_share: float | None = None
    pay_date: date | None = None
    currency: str = "USD"
    estimated: bool = False  # date or amount projected from past cadence, not announced
    source: str  # "broker_accrual", "corporate_action:<provider>", "event:<source>"


_EVENT_AMOUNT_KEYS = ("amount", "amount_per_share", "cash_amount", "dividend")


def _capital_gain_only(event: Event) -> bool:
    """A fund's capital-gain distribution with no dividend part. It is not a
    dividend for the qualified-dividend holding period, so it is left out."""
    if event.subtype == "capital_gain":
        return True
    gain = event.payload.get("capital_gain")
    return bool(gain) and not _event_amount(event)


def _event_amount(event: Event) -> float | None:
    for key in _EVENT_AMOUNT_KEYS:
        value = event.payload.get(key)
        if isinstance(value, int | float) and not isinstance(value, bool):
            return finite_or_none(float(value))
    return None


def _event_amount_estimate(event: Event) -> float | None:
    value = event.payload.get("amount_estimate")
    if isinstance(value, int | float) and not isinstance(value, bool):
        return finite_or_none(float(value))
    return None


@dataclass(kw_only=True)
class HousekeepingContext:
    """Everything the checks may read. Built by the engine; checks never fetch.

    Only ``snapshot`` and ``as_of`` are required. Every other input is optional
    and a check that needs a missing one reports ``NotEvaluated``.
    """

    snapshot: PortfolioSnapshot  # the reviewed account
    as_of: date  # review date (exchange-local); checks never call "today"
    language: Lang = "en"
    tax: TaxConfig = field(default_factory=TaxConfig)
    review: ReviewConfig = field(default_factory=ReviewConfig)
    # Threshold overrides, key "{check_id}.{param}".
    params: dict[str, float] = field(default_factory=dict)

    # History. Trades may include other accounts of the same tax household.
    trades: list[Trade] = field(default_factory=list)
    trade_history_start: date | None = None  # first date the trade list is complete from
    closed_lots: list[ClosedLot] = field(default_factory=list)
    cash_transactions: list[CashTransaction] = field(default_factory=list)

    # Reference and market data.
    security_info: dict[str, SecurityInfo] = field(default_factory=dict)  # by symbol
    corporate_actions: list[CorporateAction] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    option_quotes: dict[str, OptionQuote] = field(default_factory=dict)  # by instrument key
    # Daily split-adjusted closes by market symbol; used for spot and for prices on
    # past dates (e.g. the stock price when a covered call was written).
    closes: dict[str, dict[date, float]] = field(default_factory=dict)

    # Tax household. The app normally sees one account; these let the engine
    # describe others it has trades for, and let the user record what it cannot see.
    account_tax_profiles: dict[str, TaxProfile] = field(default_factory=dict)
    identity_overrides: list[IdentityOverride] = field(default_factory=list)
    household_notes: list[str] = field(default_factory=list)  # user's own words
    drip_symbols: frozenset[str] | None = None  # None = DRIP status unknown
    open_buy_order_keys: frozenset[str] | None = None  # None = open orders unknown
    broker_wash_sale_trade_ids: frozenset[str] = frozenset()  # loss sales the broker flagged

    _memo: dict[str, Any] = field(default_factory=dict, init=False, repr=False)

    # -- identity ------------------------------------------------------------

    @property
    def account_id(self) -> str:
        return self.snapshot.account_id

    @property
    def lots(self) -> list[Lot]:
        """Open tax lots of the reviewed account."""
        return self.snapshot.lots

    @property
    def tax_profile(self) -> str:
        """Tax profile of the reviewed account."""
        return self.account_tax_profiles.get(self.account_id, self.tax.profile)

    def profile_for(self, account_id: str) -> str:
        """Tax profile of any household account (defaults to the configured one)."""
        return self.account_tax_profiles.get(account_id, self.tax.profile)

    # -- text ----------------------------------------------------------------

    def tr(self, text: Text, /, **params: object) -> str:
        return tr(text, self.language, **params)

    # -- parameters ----------------------------------------------------------

    def param(self, check_id: str, name: str) -> float:
        """Threshold ``name`` of ``check_id``: the user's override if set, else
        the default declared at registration. Unknown names raise ``KeyError``."""
        key = f"{check_id}.{name}"
        if key in self.params:
            return float(self.params[key])
        return float(REGISTRY[check_id].params[name])

    # -- lookups -------------------------------------------------------------

    def position(self, key: str) -> Position | None:
        return self.snapshot.position(key)

    def instrument(self, key: str) -> Instrument | None:
        """Instrument for a key, from the positions first, then from trades."""
        pos = self.position(key)
        if pos is not None:
            return pos.instrument
        return self.memo("instruments_from_trades", self._instruments_from_trades).get(key)

    def _instruments_from_trades(self) -> dict[str, Instrument]:
        out: dict[str, Instrument] = {}
        for t in self.trades:
            out.setdefault(t.instrument.key, t.instrument)
        return out

    def close_on(self, symbol: str, day: date) -> float | None:
        return self.closes.get(symbol.upper(), {}).get(day)

    def last_close_before(self, symbol: str, day: date, max_gap_days: int = 7) -> float | None:
        """Close of the last trading day strictly before ``day`` (within
        ``max_gap_days``), or ``None``."""
        series = self.closes.get(symbol.upper(), {})
        for back in range(1, max_gap_days + 1):
            value = series.get(day - timedelta(days=back))
            if value is not None:
                return value
        return None

    def history_start(self) -> date | None:
        """First date from which the trade list is complete: the declared start,
        else the earliest trade date, else ``None`` (no history)."""
        if self.trade_history_start is not None:
            return self.trade_history_start
        dates = [t.trade_date for t in self.trades]
        return min(dates) if dates else None

    def dividend_events(self) -> list[DividendEvent]:
        """Cash dividends from broker accruals, corporate actions and distribution
        events, one per (symbol, ex-date). A source with an amount wins over one
        without; announced wins over estimated."""
        return self.memo("dividend_events", self._dividend_events)

    def _dividend_events(self) -> list[DividendEvent]:
        found: list[DividendEvent] = []
        for acc in self.snapshot.dividend_accruals:
            per_share = None
            if abs(acc.quantity) > 1e-12:
                per_share = finite_or_none(acc.gross_amount / acc.quantity)
            inst = self.instrument(acc.instrument_key)
            symbol = inst.market_symbol if inst else acc.instrument_key.upper()
            found.append(
                DividendEvent(
                    symbol=symbol,
                    ex_date=acc.ex_date,
                    amount_per_share=per_share,
                    pay_date=acc.pay_date,
                    currency=acc.currency,
                    source="broker_accrual",
                )
            )
        for ca in self.corporate_actions:
            if ca.kind is not CorporateActionKind.DIVIDEND:
                continue
            found.append(
                DividendEvent(
                    symbol=ca.symbol.upper(),
                    ex_date=ca.ex_date,
                    amount_per_share=finite_or_none(ca.amount),
                    pay_date=ca.pay_date,
                    currency=ca.currency,
                    estimated=ca.estimated,
                    source="corporate_action",
                )
            )
        for ev in self.events:
            if ev.type is not EventType.DISTRIBUTION or _capital_gain_only(ev):
                continue
            symbols = ev.symbols or ([ev.symbol] if ev.symbol else [])
            amount = _event_amount(ev)
            estimated = ev.date_status.value in ("estimated", "tentative")
            if amount is None:
                # Upcoming distributions often carry only the last amount, repeated.
                amount = _event_amount_estimate(ev)
                estimated = estimated or amount is not None
            for sym in symbols:
                found.append(
                    DividendEvent(
                        symbol=sym.upper(),
                        ex_date=ev.date,
                        amount_per_share=amount,
                        estimated=estimated,
                        source=f"event:{ev.source}",
                    )
                )
        by_key: dict[tuple[str, date], list[DividendEvent]] = {}
        for d in found:
            by_key.setdefault((d.symbol, d.ex_date), []).append(d)
        out: list[DividendEvent] = []
        for group in by_key.values():
            ranked = sorted(group, key=_dividend_rank, reverse=True)
            best = ranked[0]
            if best.amount_per_share is None:
                # An announced date without an amount borrows the best known amount.
                donor = next((d for d in ranked if d.amount_per_share is not None), None)
                if donor is not None:
                    best = best.model_copy(
                        update={
                            "amount_per_share": donor.amount_per_share,
                            "estimated": best.estimated or donor.estimated,
                        }
                    )
            out.append(best)
        return sorted(out, key=lambda d: (d.ex_date, d.symbol))

    # -- building results ----------------------------------------------------

    def memo(self, name: str, factory: Callable[[], Any]) -> Any:
        """Compute once per context; lets several checks share one analysis."""
        if name not in self._memo:
            self._memo[name] = factory()
        return self._memo[name]

    def result(
        self,
        check_id: str,
        *,
        severity: Severity,
        title: str,
        body: str,
        dedupe_key: str,
        facts: Mapping[str, Any] | None = None,
        instrument_keys: Iterable[str] = (),
        deadline: date | None = None,
        tax_pro: bool | None = None,
        assumptions: Iterable[str] = (),
        account_id: str | None = None,
    ) -> CheckResult:
        """Build a ``CheckResult`` for a registered check. ``tax_pro`` defaults
        to True for the tax family. When ``tax_pro`` is set, the assumptions are
        appended to the body as a list and the "not tax advice" footer last."""
        spec = REGISTRY[check_id]
        is_tax_pro = spec.family is CheckFamily.TAX if tax_pro is None else tax_pro
        notes = list(assumptions)
        text = body.rstrip()
        if notes:
            text += (
                "\n\n"
                + self.tr(MESSAGES["assumptions"])
                + "\n"
                + "\n".join(f"- {n}" for n in notes)
            )
        if is_tax_pro:
            text += "\n\n*" + self.tr(MESSAGES["tax_footer"]) + "*"
        return CheckResult(
            check_id=check_id,
            family=spec.family,
            severity=severity,
            title=title,
            body=text,
            language=self.language,
            facts=dict(facts or {}),
            instrument_keys=list(dict.fromkeys(instrument_keys)),
            account_id=account_id or self.account_id,
            as_of=self.as_of,
            deadline=deadline,
            tax_pro=is_tax_pro,
            assumptions=notes,
            dedupe_key=dedupe_key,
        )

    def not_evaluated(
        self,
        check_id: str,
        reason_code: NotEvaluatedReason,
        reason: str,
        *,
        instrument_keys: Iterable[str] = (),
        detail: Mapping[str, Any] | None = None,
    ) -> NotEvaluated:
        return NotEvaluated(
            check_id=check_id,
            reason_code=reason_code,
            reason=reason,
            instrument_keys=list(dict.fromkeys(instrument_keys)),
            detail=dict(detail or {}),
        )


def _dividend_rank(d: DividendEvent) -> tuple[int, int, int]:
    return (
        0 if d.estimated else 1,
        1 if d.amount_per_share is not None else 0,
        1 if d.source == "broker_accrual" else 0,
    )


# -- registry ----------------------------------------------------------------

CheckOutput = CheckResult | NotEvaluated
CheckFn = Callable[[HousekeepingContext], Iterable[CheckOutput]]


@dataclass(frozen=True)
class CheckSpec:
    check_id: str
    family: CheckFamily
    func: CheckFn
    research_ids: tuple[str, ...] = ()  # ids in data/research/housekeeping-rules.md
    # Tax profiles the check runs for; None = every profile.
    tax_profiles: frozenset[str] | None = None
    params: Mapping[str, float] = field(default_factory=dict)  # documented defaults
    description: Text = field(default_factory=dict)  # short name for settings and lists


REGISTRY: dict[str, CheckSpec] = {}


def register_check(
    check_id: str,
    *,
    family: CheckFamily,
    research_ids: tuple[str, ...] = (),
    tax_profiles: Iterable[str] | None = None,
    params: Mapping[str, float] | None = None,
    description: Text | None = None,
) -> Callable[[CheckFn], CheckFn]:
    """Decorator that adds a check to ``REGISTRY``. Registering the same id
    twice is an error unless it is the same function (module reload)."""

    def deco(func: CheckFn) -> CheckFn:
        existing = REGISTRY.get(check_id)
        if existing is not None and (
            existing.func.__module__ != func.__module__
            or existing.func.__qualname__ != func.__qualname__
        ):
            raise ValueError(f"housekeeping check {check_id!r} is already registered")
        profiles = None if tax_profiles is None else frozenset(tax_profiles)
        if profiles is not None and not profiles <= set(TAX_PROFILES):
            raise ValueError(f"unknown tax profile in {sorted(profiles)}")
        REGISTRY[check_id] = CheckSpec(
            check_id=check_id,
            family=family,
            func=func,
            research_ids=tuple(research_ids),
            tax_profiles=profiles,
            params=dict(params or {}),
            description=dict(description or {"en": check_id}),
        )
        return func

    return deco


_LOADED = False


def load_builtin_checks() -> None:
    """Import every module of this package so its checks register themselves."""
    global _LOADED
    if _LOADED:
        return
    package = importlib.import_module(__package__ or "portfolio_reviewer.analytics.housekeeping")
    for info in pkgutil.iter_modules(package.__path__):
        if info.name != "base":
            importlib.import_module(f"{package.__name__}.{info.name}")
    _LOADED = True


def registered_checks() -> list[CheckSpec]:
    load_builtin_checks()
    return sorted(REGISTRY.values(), key=lambda s: s.check_id)


def run_checks(
    ctx: HousekeepingContext,
    only: Iterable[str] | None = None,
    *,
    raise_errors: bool = False,
) -> HousekeepingReport:
    """Run the registered checks (or ``only`` these ids) and collect the output.

    A check gated off by the tax profile yields one ``NotEvaluated`` record with
    the reason. A check that raises, or yields something other than its own
    ``CheckResult`` / ``NotEvaluated``, is recorded as ``NotEvaluated(error)``
    and logged, so one broken rule does not hide the others; pass
    ``raise_errors=True`` in tests to see the exception instead. A dedupe key
    repeated within the run gets a ``#n`` suffix (and a log warning) so finding
    ids stay unique; checks should build keys that do not repeat."""
    load_builtin_checks()
    wanted = set(only) if only is not None else None
    if wanted is not None:
        unknown = wanted - set(REGISTRY)
        if unknown:
            raise KeyError(f"unknown housekeeping checks: {sorted(unknown)}")
    report = HousekeepingReport(account_id=ctx.account_id, as_of=ctx.as_of, language=ctx.language)
    seen_keys: dict[str, int] = {}
    for spec in registered_checks():
        if wanted is not None and spec.check_id not in wanted:
            continue
        if spec.tax_profiles is not None and ctx.tax_profile not in spec.tax_profiles:
            report.not_evaluated.append(
                ctx.not_evaluated(
                    spec.check_id,
                    NotEvaluatedReason.TAX_PROFILE,
                    ctx.tr(MESSAGES[f"profile.{ctx.tax_profile}"]),
                    detail={"tax_profile": ctx.tax_profile},
                )
            )
            continue
        report.checks_run.append(spec.check_id)
        try:
            outputs = list(spec.func(ctx))
            for out in outputs:
                if not isinstance(out, CheckResult | NotEvaluated):
                    raise TypeError(f"check {spec.check_id!r} yielded {type(out).__name__}")
                if out.check_id != spec.check_id:
                    raise ValueError(
                        f"check {spec.check_id!r} emitted a result for {out.check_id!r}"
                    )
        except Exception as exc:
            if raise_errors:
                raise
            log.exception("housekeeping check %s failed", spec.check_id)
            report.not_evaluated.append(
                ctx.not_evaluated(
                    spec.check_id,
                    NotEvaluatedReason.ERROR,
                    ctx.tr(MESSAGES["error"]),
                    detail={"error": type(exc).__name__},
                )
            )
            continue
        for out in outputs:
            if isinstance(out, CheckResult):
                key = out.dedupe_key
                if key in seen_keys:
                    # Finding ids derive from the dedupe key, so two results
                    # with one key would collide. Keep both, numbered.
                    seen_keys[key] += 1
                    log.warning("housekeeping check %s repeated dedupe key %s", spec.check_id, key)
                    out = out.model_copy(update={"dedupe_key": f"{key}#{seen_keys[key]}"})
                else:
                    seen_keys[key] = 1
                report.results.append(out)
            else:
                report.not_evaluated.append(out)
    report.results.sort(key=lambda r: (-r.severity.rank, r.check_id, r.dedupe_key))
    return report


MESSAGES: dict[str, Text] = {
    "assumptions": {"en": "Assumptions:", "zh": "前提："},
    "tax_footer": {
        "en": "This is an automated reading of IRS rules, not tax advice. "
        "Confirm with a tax professional before acting.",
        "zh": "以上是本应用对 IRS 规则的自动解读，不构成税务建议。采取行动前请向税务专业人士确认。",
    },
    "profile.us_ira": {
        "en": "Not checked: this account is set up as an IRA. Gains and losses inside an IRA "
        "are not taxed when realized, so wash-sale, holding-period and qualified-dividend "
        "rules do not apply to its own trades.",
        "zh": "未检查：此账户设置为 IRA。IRA 内的盈亏在实现时不征税，"
        "所以 wash sale、持有期和合格股息规则不适用于该账户自身的交易。",
    },
    "profile.non_us": {
        "en": "Not checked: the tax profile is set to non-US. US wash-sale, holding-period "
        "and qualified-dividend rules are only checked for US taxable accounts.",
        "zh": "未检查：税务身份设置为非美国。美国的 wash sale、持有期和合格股息规则"
        "只对美国应税账户检查。",
    },
    "profile.off": {
        "en": "Not checked: tax checks are turned off in settings.",
        "zh": "未检查：设置中关闭了税务检查。",
    },
    "profile.us_taxable": {
        "en": "Not checked for a US taxable account.",
        "zh": "美国应税账户不做此项检查。",
    },
    "error": {
        "en": "Not checked: this check failed with an internal error. The log has details.",
        "zh": "未检查：此项检查出现内部错误，详情见日志。",
    },
}
