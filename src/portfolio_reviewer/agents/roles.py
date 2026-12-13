"""Agent roles as data, and the structured outputs they return.

Five specialists read the fact sheet and write draft findings; the critic
reviews those drafts; the editor ranks everything (rule findings included) and
writes the run's headline. Agents never call tools and never compute numbers.

Which roles run
---------------
* Weekly and manual reviews run every specialist that has data.
* A daily review runs the daily specialists (events, holding_risk, thesis) only
  when there is new material: an event at or above medium severity that was
  first seen or updated since the previous review finished, or a thesis
  condition that rules marked as triggered in this run. Otherwise the daily review finishes
  without any model call (:func:`new_material`).

Web search is possible only for roles marked ``web_search`` and only when
``config.llm.allow_web_search`` is true. The critic and the editor never search.

Output models follow the portable schema rules (``llm.schema``): no free-form
maps, few optional fields, and at most 16 union-typed values per schema.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from ..config import Config
from ..events.models import EventSeverity, EventType
from ..findings.models import Comparator, EvidenceKind, FindingKind, Metric, Severity
from ..models import Model
from ..store.db import RunKind
from ..thesis.models import ConditionState, ThesisVerdict
from .factsheet import EVENT_FIELDS, Pick, SheetGroup

# -- output models -------------------------------------------------------------------


class Topic(StrEnum):
    """What a finding is about. With the agent, kind and instruments it forms
    the finding's ``dedupe_key``, so the same ongoing issue keeps its key from
    one run to the next even when the wording changes."""

    CONCENTRATION = "concentration"
    CORRELATION_CLUSTER = "correlation_cluster"
    FACTOR_EXPOSURE = "factor_exposure"
    STRESS_LOSS = "stress_loss"
    VOLATILITY = "volatility"
    DRAWDOWN = "drawdown"
    PRICE_MOVE = "price_move"
    LEVERAGE_MARGIN = "leverage_margin"
    CASH = "cash"
    OPTIONS = "options"
    EARNINGS = "earnings"
    FILING = "filing"
    INSIDER_OWNERSHIP = "insider_ownership"
    CORPORATE_ACTION = "corporate_action"
    DISTRIBUTION = "distribution"
    MACRO = "macro"
    NEWS = "news"
    STRESS_SIGNAL = "stress_signal"
    THESIS_STATUS = "thesis_status"
    HEDGE = "hedge"
    DATA_QUALITY = "data_quality"
    OTHER = "other"


class DraftEvidence(Model):
    kind: EvidenceKind = Field(
        description="fact: ref is a fact path; document: ref is a document URL; "
        "event: ref is an event id"
    )
    ref: str = Field(description="exact fact path, document URL or event id")
    label: str = Field(description="what this evidence shows, a few words")


class DraftVerification(Model):
    """A falsifiable check scored by code after ``horizon_days``."""

    metric: Metric
    subject: str = Field(description="a symbol from the fact sheet, or PORTFOLIO")
    benchmark: str | None = Field(description="relative_return only: the benchmark symbol")
    comparator: Comparator | None
    threshold: float | None = Field(description="fraction for returns, drawdown and volatility")
    horizon_days: int = Field(description="calendar days from start_date")
    start_date: str = Field(description="the run's as_of date, YYYY-MM-DD")
    event_type: str | None = Field(
        description="event_occurred only: an event type, optionally ':subtype prefix'"
    )
    statement: str = Field(description="the same claim in plain words, in the run's language")


class DraftFinding(Model):
    title: str = Field(description="one line, no trailing period")
    body: str = Field(description="Markdown, two to five sentences")
    severity: Severity
    kind: FindingKind
    topic: Topic
    instrument_keys: list[str] = Field(description="instrument keys from the fact sheet")
    evidence: list[DraftEvidence] = Field(description="at least one; every claim cites one")
    suggested_action: str | None = Field(
        description="analysis-style next step (what to look at or decide), never an order"
    )
    verification: DraftVerification | None
    confidence: float | None = Field(
        default=None, ge=0.0, le=1.0, description="probability that the verification holds"
    )


class SpecialistOutput(Model):
    findings: list[DraftFinding]


class ThesisVerdictDraft(Model):
    symbol: str
    verdict: ThesisVerdict
    rationale: str = Field(description="two or three sentences, in the run's language")
    evidence: list[DraftEvidence]


class ThesisOutput(Model):
    verdicts: list[ThesisVerdictDraft] = Field(description="one per thesis in the fact sheet")
    findings: list[DraftFinding] = Field(description="only for weakened or broken theses")


class CriticDecision(StrEnum):
    KEEP = "keep"
    DOWNGRADE = "downgrade"
    DROP = "drop"


class CriticVerdict(Model):
    finding_id: str
    verdict: CriticDecision
    reason: str = Field(description="one or two sentences, in the run's language")
    severity: Severity = Field(description="the severity after review; lower when downgrading")


class CriticOutput(Model):
    verdicts: list[CriticVerdict]


class EditorOutput(Model):
    headline: str = Field(description="one sentence, in the run's language")
    summary: str = Field(description="Markdown, a short paragraph or up to five bullets")
    top_finding_ids: list[str] = Field(description="most important first")


# -- roles ---------------------------------------------------------------------------


class RoleName(StrEnum):
    EVENTS = "events"
    PORTFOLIO_RISK = "portfolio_risk"
    HOLDING_RISK = "holding_risk"
    THESIS = "thesis"
    HEDGE = "hedge"
    CRITIC = "critic"
    EDITOR = "editor"


# -- fact sheet groups -----------------------------------------------------------------
#
# Each specialist lists its data as prioritized groups (``factsheet.SheetGroup``).
# Tier 1 is what the role cannot work without and is always shown; tiers 2-4
# are detail, dropped whole from the bottom when the sheet would pass the
# role's budget. Item filters receive (item, facts).


def _event_rank(event: Mapping[str, Any]) -> int:
    try:
        return EventSeverity(str(event.get("severity") or "info")).rank
    except ValueError:
        return 0


def _is_news(event: Mapping[str, Any], _facts: Mapping[str, Any] | None = None) -> bool:
    return event.get("type") == EventType.NEWS.value


def _at_least(level: EventSeverity, *, news: bool = False) -> Any:
    def test(event: Mapping[str, Any], _facts: Mapping[str, Any]) -> bool:
        return _event_rank(event) >= level.rank and (news or not _is_news(event))

    return test


def _below(level: EventSeverity) -> Any:
    def test(event: Mapping[str, Any], _facts: Mapping[str, Any]) -> bool:
        return _event_rank(event) < level.rank and not _is_news(event)

    return test


def _thesis_symbols(facts: Mapping[str, Any]) -> set[str]:
    items = (facts.get("theses") or {}).get("items") or []
    return {str((it.get("thesis") or {}).get("symbol") or "").upper() for it in items}


def _about_thesis(event: Mapping[str, Any], facts: Mapping[str, Any]) -> bool:
    symbols = {str(s).upper() for s in event.get("symbols") or []}
    if event.get("symbol"):
        symbols.add(str(event["symbol"]).upper())
    return bool(symbols & _thesis_symbols(facts))


def _thesis_news(event: Mapping[str, Any], facts: Mapping[str, Any]) -> bool:
    return _is_news(event) and _about_thesis(event, facts)


def _thesis_other(event: Mapping[str, Any], facts: Mapping[str, Any]) -> bool:
    return not _is_news(event) and _about_thesis(event, facts)


def _active(item: Mapping[str, Any], _facts: Mapping[str, Any]) -> bool:
    """A hedge suggestion shown in this run (not in its cool-down period)."""
    return item.get("status", "active") == "active"


def _not_shown(item: Mapping[str, Any], _facts: Mapping[str, Any]) -> bool:
    return item.get("shown") is False


def _not_failed_source(item: Mapping[str, Any], _facts: Mapping[str, Any]) -> bool:
    return item.get("ok") is False


def _not_refused(item: Mapping[str, Any], _facts: Mapping[str, Any]) -> bool:
    return not item.get("refused") and item.get("pnl_pct") is not None


def _worst_first(item: Mapping[str, Any]) -> tuple[bool, float]:
    value = item.get("pnl_pct")
    return (not isinstance(value, int | float), value if isinstance(value, int | float) else 0.0)


def _worst_cell(item: Mapping[str, Any]) -> float:
    value = item.get("total_pnl")
    return value if isinstance(value, int | float) else 0.0


def _largest_move(item: Mapping[str, Any]) -> float:
    value = item.get("pnl_pct")
    return -abs(value) if isinstance(value, int | float) else 0.0


HEADLINES_PER_HOLDING = 3
BREAKDOWN_DIMENSIONS = ("asset_class", "sector", "industry", "country", "currency")

_COMMON_GROUPS: tuple[SheetGroup, ...] = (
    SheetGroup("review thresholds", ("settings",)),
    SheetGroup("sections that could not be computed", ("section_errors",)),
    SheetGroup("data notes", ("data_notes",)),
)
_PORTFOLIO_SUMMARY = SheetGroup(
    "portfolio summary",
    ("portfolio",),
    scalars_only=True,
    fields=(
        "account_label",
        "as_of",
        "net_liquidation",
        "cash",
        "cash_weight",
        "previous_as_of",
        "net_liquidation_change",
    ),
)
_EVENT_HOLDINGS = SheetGroup(
    "holdings",
    ("portfolio.positions",),
    inline=True,
    fields=("symbol", "name", "asset_class", "is_option", "expiry", "weight", "has_thesis"),
)
_NEXT_DATES = SheetGroup(
    "next earnings and ex-dividend dates of each holding",
    ("events.next_dates",),
    inline=True,
    fields=EVENT_FIELDS,
)
_POSITION_CHANGES = SheetGroup(
    "position changes since the previous snapshot",
    ("portfolio.changes",),
    tier=2,
    inline=True,
    fields=("symbol", "kind"),
)


def _headlines(paths: tuple[str, ...], tier: int, where: Any = _is_news) -> SheetGroup:
    return SheetGroup(
        "news headlines (unverified third-party text)",
        paths,
        tier=tier,
        inline=True,
        fields=EVENT_FIELDS,
        pick=Pick(where=where, limit=HEADLINES_PER_HOLDING, per="symbol"),
        cap_note=f"news headlines beyond the {HEADLINES_PER_HOLDING} newest per holding",
    )


EVENTS_GROUPS: tuple[SheetGroup, ...] = (
    *_COMMON_GROUPS,
    _EVENT_HOLDINGS,
    _NEXT_DATES,
    SheetGroup(
        "upcoming events (low severity and above)",
        ("events.upcoming",),
        inline=True,
        fields=EVENT_FIELDS,
        pick=Pick(where=_at_least(EventSeverity.LOW)),
    ),
    SheetGroup(
        "recent events (medium severity and above)",
        ("events.recent",),
        inline=True,
        fields=EVENT_FIELDS,
        pick=Pick(where=_at_least(EventSeverity.MEDIUM)),
    ),
    SheetGroup(
        "event sources that failed",
        ("events.sources",),
        inline=True,
        fields=("name", "detail"),
        pick=Pick(where=_not_failed_source),
    ),
    SheetGroup(
        "upcoming events of info severity",
        ("events.upcoming",),
        tier=2,
        inline=True,
        fields=EVENT_FIELDS,
        pick=Pick(where=_below(EventSeverity.LOW)),
    ),
    SheetGroup(
        "recent low-severity events other than news",
        ("events.recent",),
        tier=2,
        inline=True,
        fields=EVENT_FIELDS,
        pick=Pick(where=_below(EventSeverity.MEDIUM), limit=4, per="symbol"),
        cap_note="low-severity events beyond 4 per holding",
    ),
    _headlines(("events.recent", "events.upcoming"), tier=3),
)

PORTFOLIO_RISK_GROUPS: tuple[SheetGroup, ...] = (
    *_COMMON_GROUPS,
    _PORTFOLIO_SUMMARY,
    SheetGroup(
        "holdings",
        ("portfolio.positions",),
        inline=True,
        fields=("symbol", "asset_class", "sector", "is_option", "weight", "market_value"),
    ),
    SheetGroup("exposure summary", ("exposure",), scalars_only=True),
    SheetGroup(
        "concentration by holding and by issuer",
        ("exposure.concentration_holding", "exposure.concentration_issuer"),
        scalars_only=True,
        fields=(
            "n_lines",
            "hhi",
            "effective_n",
            "top1_share",
            "top5_share",
            "largest_label",
            "largest_weight",
            "top5_weight",
            "excluded_weight",
            "excluded_symbols",
            "unattributed_weight",
        ),
    ),
    SheetGroup(
        "largest holdings and issuers",
        ("exposure.concentration_holding.lines", "exposure.concentration_issuer.lines"),
        inline=True,
        fields=("label", "symbols", "weight", "share"),
        pick=Pick(limit=10),
        cap_note="concentration lines beyond the 10 largest",
    ),
    SheetGroup(
        "portfolio risk summary",
        ("risk",),
        scalars_only=True,
    ),
    SheetGroup(
        "correlation clusters and related groups",
        ("risk.clusters", "risk.related_groups"),
    ),
    SheetGroup(
        "risk contribution per position",
        ("risk.positions",),
        inline=True,
        fields=(
            "symbol",
            "weight",
            "volatility",
            "beta",
            "contribution_pct",
            "cluster",
            "related_group",
            "method",
        ),
    ),
    SheetGroup("positions the risk model could not evaluate", ("risk.not_evaluated",)),
    SheetGroup(
        "stress scenarios, worst first",
        ("scenarios.results",),
        inline=True,
        fields=(
            "title",
            "kind",
            "mode",
            "pnl_pct",
            "modelled_share",
            "unevaluated_share",
            "refused",
            "refusal_reason",
        ),
        pick=Pick(order=_worst_first, limit=15),
        cap_note="stress scenarios beyond the 15 worst",
    ),
    SheetGroup(
        "exposure by asset class, sector, industry, country and currency",
        tuple(f"exposure.breakdowns.{d}.buckets" for d in BREAKDOWN_DIMENSIONS),
        tier=2,
        inline=True,
        fields=("label", "weight"),
    ),
    SheetGroup(
        "portfolio factor exposures",
        ("factors.portfolio.exposures",),
        tier=2,
        inline=True,
        fields=("label", "exposure"),
    ),
    SheetGroup(
        "factor model coverage",
        ("factors.portfolio",),
        tier=2,
        scalars_only=True,
        fields=("covered_weight", "gross_weight", "not_covered"),
    ),
    SheetGroup(
        "largest position moves in the 5 worst scenarios",
        ("scenarios.results[].positions",),
        tier=2,
        inline=True,
        fields=("symbol", "weight", "underlying_return", "pnl_pct", "status"),
        outer=Pick(where=_not_refused, order=_worst_first, limit=5),
        pick=Pick(order=_largest_move, limit=3),
        cap_note="per-position scenario lines beyond the 3 largest movers of the 5 worst scenarios",
    ),
    _POSITION_CHANGES,
    SheetGroup(
        "fund look-through and option exposure",
        ("exposure.funds", "exposure.options", "exposure.issues"),
        tier=3,
    ),
    SheetGroup(
        "factor betas per position",
        ("factors.positions[].betas",),
        tier=3,
        inline=True,
        fields=("factor", "beta", "significant"),
    ),
    SheetGroup(
        "notes of the risk, exposure, factor and scenario models",
        ("risk.notes", "exposure.notes", "factors.notes", "scenarios.notes"),
        tier=3,
        inline=True,
        fields=("code", "symbols", "message"),
    ),
    SheetGroup(
        "factor moves of the 3 worst scenarios",
        ("scenarios.results[].factor_moves",),
        tier=4,
        inline=True,
        fields=("factor", "label", "move"),
        outer=Pick(where=_not_refused, order=_worst_first, limit=3),
    ),
)

HOLDING_RISK_GROUPS: tuple[SheetGroup, ...] = (
    *_COMMON_GROUPS,
    SheetGroup(
        "holdings",
        ("portfolio.positions",),
        inline=True,
        fields=(
            "symbol",
            "name",
            "asset_class",
            "sector",
            "is_option",
            "expiry",
            "price",
            "weight",
            "unrealized_pct",
            "return_1d",
            "return_1m",
            "has_thesis",
        ),
    ),
    SheetGroup(
        "volatility and beta per position",
        ("risk.positions",),
        inline=True,
        fields=(
            "symbol",
            "volatility",
            "beta",
            "residual_volatility",
            "contribution_pct",
            "observations",
            "method",
        ),
    ),
    SheetGroup(
        "recent events (medium severity and above)",
        ("events.recent",),
        inline=True,
        fields=EVENT_FIELDS,
        pick=Pick(where=_at_least(EventSeverity.MEDIUM)),
    ),
    SheetGroup("positions the risk model could not evaluate", ("risk.not_evaluated",)),
    SheetGroup(
        "recent low-severity events other than news",
        ("events.recent",),
        tier=2,
        inline=True,
        fields=EVENT_FIELDS,
        pick=Pick(where=_below(EventSeverity.MEDIUM), limit=4, per="symbol"),
        cap_note="low-severity events beyond 4 per holding",
    ),
    SheetGroup(
        "factor fit per position",
        ("factors.positions",),
        tier=2,
        inline=True,
        fields=("symbol", "method", "r_squared", "residual_volatility", "low_confidence"),
    ),
    SheetGroup(
        "risk model notes",
        ("risk.notes",),
        tier=2,
        inline=True,
        fields=("code", "symbols", "message"),
    ),
    _headlines(("events.recent",), tier=3),
    SheetGroup(
        "upcoming events",
        ("events.upcoming",),
        tier=4,
        inline=True,
        fields=EVENT_FIELDS,
        pick=Pick(where=_at_least(EventSeverity.LOW)),
    ),
    SheetGroup(
        "next earnings and ex-dividend dates of each holding",
        ("events.next_dates",),
        tier=4,
        inline=True,
        fields=EVENT_FIELDS,
    ),
)

THESIS_GROUPS: tuple[SheetGroup, ...] = (
    *_COMMON_GROUPS,
    SheetGroup("theses and their rule checks", ("theses.items",)),
    SheetGroup(
        "holdings",
        ("portfolio.positions",),
        inline=True,
        fields=(
            "symbol",
            "name",
            "price",
            "cost_basis_price",
            "weight",
            "unrealized_pct",
            "return_1m",
            "has_thesis",
        ),
    ),
    _NEXT_DATES,
    SheetGroup(
        "events of the names with a thesis",
        ("events.upcoming", "events.recent"),
        tier=2,
        inline=True,
        fields=EVENT_FIELDS,
        pick=Pick(where=_thesis_other),
    ),
    _POSITION_CHANGES,
    _headlines(("events.recent",), tier=3, where=_thesis_news),
)

_ALTERNATIVE_FIELDS = (
    "kind",
    "label",
    "status",
    "reason",
    "instrument",
    "coverage",
    "carry_pct_nav",
    "max_loss_unlimited",
    "breakeven_price",
    "rn_prob_itm",
    "hedge_delta_share",
    "decay_per_year",
    "he_oos_vs_target",
    "capital_rule",
    "protection",
    "flags",
    "notes",
)
HEDGE_GROUPS: tuple[SheetGroup, ...] = (
    *_COMMON_GROUPS,
    _PORTFOLIO_SUMMARY,
    SheetGroup(
        "hedging summary",
        ("hedging",),
        scalars_only=True,
        fields=("enabled", "risk_free", "disclaimer"),
    ),
    SheetGroup(
        "hedge suggestions shown in this run",
        ("hedging.suggestions",),
        fields=(
            "status",
            "target",
            "triggers",
            "severity",
            "idio_share",
            "instrument",
            "sizing",
            "option_instrument",
            "contract_fallback",
            "expiry",
            "horizon_days",
            "flags",
            "notes",
            "disclaimer",
        ),
        pick=Pick(where=_active),
        cap_note="suggestions in their cool-down period (shown before, severity not higher)",
    ),
    SheetGroup(
        "alternatives of each suggestion",
        ("hedging.suggestions[].alternatives",),
        inline=True,
        fields=_ALTERNATIVE_FIELDS,
        outer=Pick(where=_active),
    ),
    SheetGroup(
        "legs of each alternative",
        ("hedging.suggestions[].alternatives[].legs",),
        inline=True,
        fields=(
            "symbol",
            "contract",
            "asset",
            "side",
            "right",
            "strike",
            "expiry",
            "unit_price",
            "price_side",
            "delta",
            "iv_mid",
            "open_interest",
            "spread_pct",
        ),
        outer=Pick(where=_active),
    ),
    SheetGroup(
        "how each alternative will be checked later",
        ("hedging.suggestions[].alternatives[].claim",),
        tier=2,
        inline=True,
        fields=(
            "horizon_end",
            "condition.symbol",
            "condition.trigger_price",
            "verification.statement",
            "predictions.rn_prob_itm",
        ),
        outer=Pick(where=_active),
    ),
    SheetGroup(
        "tax flags",
        ("hedging.suggestions[].alternatives[].tax_flags",),
        tier=2,
        inline=True,
        fields=("id", "message", "citation"),
        outer=Pick(where=_active),
    ),
    SheetGroup(
        "overlap with held funds",
        ("hedging.suggestions[].overlap",),
        tier=2,
        inline=True,
        outer=Pick(where=_active),
    ),
    SheetGroup(
        "runner-up hedge instruments",
        ("hedging.suggestions[].runners_up",),
        tier=2,
        inline=True,
        fields=("symbol", "status", "beta", "r_squared", "he_oos", "correlation", "coverage"),
        outer=Pick(where=_active),
    ),
    SheetGroup("hedging settings", ("hedging.config",), tier=2),
    SheetGroup(
        "targets that were assessed but not shown",
        ("hedging.targets",),
        tier=3,
        inline=True,
        fields=("target.label", "severity", "qualified", "reason"),
        pick=Pick(where=_not_shown),
    ),
    SheetGroup(
        "stress scenarios, worst first",
        ("scenarios.results",),
        tier=3,
        inline=True,
        fields=("title", "kind", "pnl_pct", "modelled_share", "refused"),
        pick=Pick(order=_worst_first, limit=5),
        cap_note="stress scenarios beyond the 5 worst",
    ),
    SheetGroup(
        "scenario results of each alternative",
        ("hedging.suggestions[].alternatives[].scenarios",),
        tier=4,
        inline=True,
        outer=Pick(where=_active),
        pick=Pick(order=_worst_cell, limit=5),
        cap_note="scenario results of each alternative beyond its 5 worst",
    ),
)


@dataclass(frozen=True)
class RoleSpec:
    name: str
    purpose: str  # one sentence, used in the system prompt
    sections: tuple[str, ...]  # facts sections the role reads, most important first
    output_model: type[BaseModel]
    finding_kinds: tuple[FindingKind, ...] = ()  # allowed kinds, the first is the default
    web_search: bool = False  # may search when config.llm.allow_web_search is true
    daily: bool = False
    weekly: bool = True  # weekly and manual reviews
    uses_documents: bool = False
    # The role is skipped when none of these sections has data.
    required: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()  # normalized paths left out of a section sheet (editor)
    groups: tuple[SheetGroup, ...] = ()  # specialists: the prioritized fact sheet
    budget_chars: int = 24_000  # target size of the fact sheet; tier 1 always fits

    @property
    def is_specialist(self) -> bool:
        return self.name not in (RoleName.CRITIC, RoleName.EDITOR)


ROLES: dict[str, RoleSpec] = {
    RoleName.EVENTS: RoleSpec(
        name=RoleName.EVENTS,
        purpose="You review upcoming and recent events for the names held: earnings, "
        "filings, distributions, corporate actions, macro releases and news, with the "
        "document excerpts provided.",
        sections=("events", "portfolio"),
        output_model=SpecialistOutput,
        finding_kinds=(FindingKind.EVENT,),
        web_search=True,
        daily=True,
        uses_documents=True,
        required=("events.upcoming", "events.recent", "events.next_dates"),
        groups=EVENTS_GROUPS,
    ),
    RoleName.PORTFOLIO_RISK: RoleSpec(
        name=RoleName.PORTFOLIO_RISK,
        purpose="You review portfolio-level risk: exposure, concentration, clusters of "
        "correlated positions, factor betas and stress scenario results.",
        sections=("portfolio", "exposure", "risk", "factors", "scenarios"),
        output_model=SpecialistOutput,
        finding_kinds=(FindingKind.RISK, FindingKind.EXPOSURE, FindingKind.STRESS),
        required=("exposure", "risk", "factors", "scenarios"),
        groups=PORTFOLIO_RISK_GROUPS,
    ),
    RoleName.HOLDING_RISK: RoleSpec(
        name=RoleName.HOLDING_RISK,
        purpose="You look for red flags per holding: filings, insider and ownership "
        "events, stress signals and unusual price behaviour.",
        sections=("portfolio", "events", "risk.positions", "risk.not_evaluated"),
        output_model=SpecialistOutput,
        finding_kinds=(FindingKind.RISK, FindingKind.EVENT, FindingKind.STRESS),
        web_search=True,
        daily=True,
        uses_documents=True,
        required=("portfolio.positions",),
        groups=HOLDING_RISK_GROUPS,
    ),
    RoleName.THESIS: RoleSpec(
        name=RoleName.THESIS,
        purpose="You judge whether each recorded investment thesis is intact, weakened or "
        "broken, given the rule checks of its invalidation conditions and the events.",
        sections=("theses", "portfolio", "events"),
        output_model=ThesisOutput,
        finding_kinds=(FindingKind.THESIS,),
        daily=True,
        uses_documents=True,
        required=("theses.items",),
        groups=THESIS_GROUPS,
    ),
    RoleName.HEDGE: RoleSpec(
        name=RoleName.HEDGE,
        purpose="You explain the hedge suggestions that code computed, their coverage, "
        "costs and trade-offs. You add no hedge of your own and you give no orders.",
        sections=("hedging", "portfolio", "scenarios"),
        output_model=SpecialistOutput,
        finding_kinds=(FindingKind.HEDGE,),
        required=("hedging",),
        groups=HEDGE_GROUPS,
    ),
    RoleName.CRITIC: RoleSpec(
        name=RoleName.CRITIC,
        purpose="You review draft findings written by other analysts and keep, downgrade "
        "or drop each one.",
        sections=(),
        output_model=CriticOutput,
        daily=True,
    ),
    RoleName.EDITOR: RoleSpec(
        name=RoleName.EDITOR,
        purpose="You rank the run's findings and write its headline and short summary.",
        sections=("portfolio",),
        output_model=EditorOutput,
        daily=True,
        exclude=("portfolio.positions", "portfolio.changes"),
    ),
}

SPECIALISTS: tuple[str, ...] = (
    RoleName.EVENTS,
    RoleName.PORTFOLIO_RISK,
    RoleName.HOLDING_RISK,
    RoleName.THESIS,
    RoleName.HEDGE,
)


def role(name: str) -> RoleSpec:
    return ROLES[name]


def specialists_for(kind: str) -> list[RoleSpec]:
    """Specialists that run in a review of ``kind`` (a ``RunKind`` value)."""
    k = RunKind(kind)
    if k is RunKind.SCORING:
        return []
    daily = k is RunKind.DAILY
    return [ROLES[n] for n in SPECIALISTS if (ROLES[n].daily if daily else ROLES[n].weekly)]


def allows_web_search(spec: RoleSpec, config: Config) -> bool:
    """Web search only for roles allowed to search, and only when the user turned it on."""
    return spec.web_search and spec.is_specialist and config.llm.allow_web_search


def _has_data(value: Any) -> bool:
    return value not in (None, {}, [], "")


def missing_data(spec: RoleSpec, data: Mapping[str, Any]) -> bool:
    """True when none of the role's required sections has data (the role is skipped)."""
    from .factsheet import FactIndex

    if not spec.required:
        return False
    index = FactIndex(data)
    for section in spec.required:
        resolved = index.resolve(section)
        if resolved.found and _has_data(resolved.value):
            return False
    return True


class SkipReason(StrEnum):
    NO_DATA = "no_data"
    NO_SUGGESTIONS = "no_suggestions"
    COOLDOWN = "cooldown"


def skip_reason(spec: RoleSpec, data: Mapping[str, Any]) -> SkipReason | None:
    """Why a specialist makes no model call in this run, or ``None``.

    A role without data is skipped. The hedge role is also skipped when no
    suggestion was computed, or when every suggestion is in its cool-down
    period (shown before and its severity has not risen enough): the user
    has already read that analysis."""
    if missing_data(spec, data):
        return SkipReason.NO_DATA
    if spec.name == RoleName.HEDGE:
        suggestions = (data.get("hedging") or {}).get("suggestions") or []
        if not suggestions:
            return SkipReason.NO_SUGGESTIONS
        if not any(isinstance(s, Mapping) and _active(s, data) for s in suggestions):
            return SkipReason.COOLDOWN
    return None


# -- daily gate ----------------------------------------------------------------------


@dataclass(frozen=True)
class NewMaterial:
    event_ids: tuple[str, ...]  # new or updated events at or above the severity floor
    triggered_conditions: tuple[str, ...]  # "SYMBOL:condition_id" of triggered conditions

    def __bool__(self) -> bool:
        return bool(self.event_ids or self.triggered_conditions)


def _utc(stamp: datetime) -> datetime:
    """Timestamps in the app are UTC; a naive one is read as UTC."""
    return stamp.replace(tzinfo=UTC) if stamp.tzinfo is None else stamp.astimezone(UTC)


def _parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return _utc(datetime.fromisoformat(value.replace("Z", "+00:00")))
    except ValueError:
        return None


def _after(stamp: datetime | None, since: datetime) -> bool:
    return stamp is not None and stamp >= _utc(since)


def new_material(
    data: Mapping[str, Any],
    since: datetime | None,
    *,
    min_severity: EventSeverity = EventSeverity.MEDIUM,
) -> NewMaterial:
    """What a daily review has to look at.

    An event counts when its severity is at least ``min_severity`` and it was
    first seen or updated at or after ``since``: when the previous review that
    finished (status ok or partial) ended, or when it started if it has no
    finish time. ``since=None`` means there was no such review: every such
    event counts.
    Thesis conditions count when this run's rule check marked them triggered
    and the position is still held."""
    events = data.get("events") or {}
    ids: list[str] = []
    for bucket in ("recent", "upcoming"):
        for event in events.get(bucket) or []:
            try:
                severity = EventSeverity(event.get("severity", "info"))
            except ValueError:
                continue
            if severity.rank < min_severity.rank:
                continue
            if since is not None and not (
                _after(_parse_time(event.get("first_seen_at")), since)
                or _after(_parse_time(event.get("updated_at")), since)
            ):
                continue
            event_id = str(event.get("id") or "")
            if event_id and event_id not in ids:
                ids.append(event_id)
    triggered: list[str] = []
    for item in (data.get("theses") or {}).get("items") or []:
        if not item.get("held", True):
            continue
        check = item.get("check") or {}
        symbol = str((item.get("thesis") or {}).get("symbol") or "")
        for condition in check.get("conditions") or []:
            if condition.get("state") == ConditionState.TRIGGERED.value:
                triggered.append(f"{symbol}:{condition.get('condition_id')}")
    return NewMaterial(tuple(ids), tuple(triggered))


def known_thesis_symbols(data: Mapping[str, Any]) -> dict[str, str]:
    """Thesis symbol -> thesis id, for active theses in the facts."""
    out: dict[str, str] = {}
    for item in (data.get("theses") or {}).get("items") or []:
        thesis = item.get("thesis") or {}
        if thesis.get("active") is False:
            continue
        symbol, thesis_id = thesis.get("symbol"), thesis.get("id")
        if isinstance(symbol, str) and isinstance(thesis_id, str):
            out.setdefault(symbol.upper(), thesis_id)
    return out


def as_of_of(data: Mapping[str, Any]) -> date:
    return date.fromisoformat(str(data["as_of"]))


def role_names(specs: Sequence[RoleSpec]) -> list[str]:
    return [s.name for s in specs]


__all__ = [
    "ROLES",
    "SPECIALISTS",
    "CriticDecision",
    "CriticOutput",
    "CriticVerdict",
    "DraftEvidence",
    "DraftFinding",
    "DraftVerification",
    "EditorOutput",
    "NewMaterial",
    "RoleName",
    "RoleSpec",
    "SkipReason",
    "SpecialistOutput",
    "ThesisOutput",
    "ThesisVerdictDraft",
    "Topic",
    "allows_web_search",
    "as_of_of",
    "known_thesis_symbols",
    "missing_data",
    "new_material",
    "role",
    "role_names",
    "skip_reason",
    "specialists_for",
]
