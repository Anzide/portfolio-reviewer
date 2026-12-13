"""The contract between the engine, the agent pipeline and the web UI.

``ReviewFacts`` is everything one review run knows, computed by code before any
agent runs. It is stored as JSON with the run (``store.save_facts``) and it is
the only thing findings may cite. ``ReviewReport`` is what the pipeline hands
back for the run's summary page (``store.save_report``).

Sections that hold another module's report are kept as the JSON form of that
report (``model_dump(mode="json")``); the docstring of each field names the
source model. A section is ``None`` when it could not be computed, and
``section_errors`` then says why in plain words.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Any

from pydantic import Field

from ..models import Model

FACTS_SCHEMA_VERSION = 1


class PositionRow(Model):
    key: str  # Instrument.key
    symbol: str  # market symbol (the underlying for options)
    name: str | None = None
    asset_class: str  # app vocabulary from SecurityInfo.asset_class, else the instrument's class
    sector: str | None = None
    is_option: bool = False
    expiry: date | None = None
    quantity: float
    price: float
    currency: str = "USD"
    market_value: float  # base currency, signed
    weight: float  # market value / net liquidation, signed
    cost_basis_price: float | None = None
    unrealized_pnl: float | None = None  # base currency
    unrealized_pct: float | None = None  # unrealized P&L / cost, fraction
    return_1d: float | None = None  # last daily return of the market symbol
    return_1m: float | None = None  # last 21 trading days
    has_thesis: bool = False


class ChangeKind(StrEnum):
    OPENED = "opened"
    CLOSED = "closed"
    INCREASED = "increased"
    REDUCED = "reduced"


class PositionChange(Model):
    key: str
    symbol: str
    kind: ChangeKind
    quantity_before: float
    quantity_after: float


class PortfolioFacts(Model):
    account_label: str  # never the broker account number; "Account 1" or the user's alias
    as_of: date
    base_currency: str
    net_liquidation: float
    cash: float
    cash_weight: float
    gross_position_value: float
    positions: list[PositionRow]  # sorted by absolute weight, largest first
    previous_as_of: date | None = None  # the snapshot the changes are measured against
    net_liquidation_change: float | None = None  # fraction, since the previous snapshot
    changes: list[PositionChange] = Field(default_factory=list)


class SourceState(Model):
    name: str
    ok: bool
    detail: str = ""  # error or "needs consent" / "needs key", safe to show
    new_events: int = 0
    updated_events: int = 0


class EventsFacts(Model):
    upcoming: list[dict[str, Any]] = Field(default_factory=list)  # events.models.Event, by date
    recent: list[dict[str, Any]] = Field(default_factory=list)  # Event, newest first
    # The next earnings date and the next ex-dividend date of every held name,
    # however far ahead (Event; may lie beyond the ``upcoming`` window).
    next_dates: list[dict[str, Any]] = Field(default_factory=list)
    sources: list[SourceState] = Field(default_factory=list)


class ThesisItem(Model):
    thesis: dict[str, Any]  # thesis.models.Thesis
    check: dict[str, Any] | None = None  # thesis.models.ThesisCheck from this run's rule check
    held: bool = True  # False when the position has been closed


class ThesesFacts(Model):
    items: list[ThesisItem] = Field(default_factory=list)
    without_thesis: list[str] = Field(default_factory=list)  # held market symbols with none


class ReviewFacts(Model):
    schema_version: int = FACTS_SCHEMA_VERSION
    run_id: str
    kind: str  # store.db.RunKind value
    as_of: date
    generated_at: datetime
    language: str  # "en" | "zh"
    portfolio: PortfolioFacts
    exposure: dict[str, Any] | None = None  # analytics.exposure.ExposureReport
    risk: dict[str, Any] | None = None  # analytics.risk.RiskReport
    factors: dict[str, Any] | None = None  # analytics.factors.FactorModelReport
    scenarios: dict[str, Any] | None = None  # analytics.scenarios.ScenarioReport
    hedging: dict[str, Any] | None = None  # analytics.hedging.HedgeReport
    housekeeping: dict[str, Any] | None = None  # analytics.housekeeping.HousekeepingReport
    events: EventsFacts = Field(default_factory=EventsFacts)
    theses: ThesesFacts = Field(default_factory=ThesesFacts)
    scorecard: dict[str, Any] | None = None  # findings.scorecard.Scorecard
    calibration_note: str | None = None  # findings.scorecard.calibration_note text
    section_errors: dict[str, str] = Field(default_factory=dict)  # section -> why it is missing
    data_notes: list[str] = Field(default_factory=list)  # data-quality notes for the whole run


class ReviewReport(Model):
    """The run's front page."""

    run_id: str
    generated_at: datetime
    language: str
    headline: str  # one sentence
    summary: str  # Markdown, a short paragraph or a few bullets
    top_finding_ids: list[str] = Field(default_factory=list)  # in display order
    llm_used: bool = False
    backends_used: list[str] = Field(default_factory=list)
    critic_same_vendor: bool | None = None  # True when no other vendor was available
    agent_errors: dict[str, str] = Field(default_factory=dict)  # agent role -> what went wrong
    findings_total: int = 0
    findings_dropped_by_critic: int = 0


# -- engine status, shown on the setup and settings pages -------------------


class SyncReport(Model):
    ok: bool
    source: str  # adapter name
    as_of: date | None = None
    positions: int = 0
    trades_new: int = 0
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None  # user-facing, says what to do


class EngineStatus(Model):
    broker_kind: str  # "none" | "ibkr_flex" | "csv"
    broker_ready: bool  # configured well enough to try a sync
    last_snapshot: date | None = None
    last_run_id: str | None = None
    last_run_at: datetime | None = None
    llm_backends: dict[str, dict[str, Any]] = Field(default_factory=dict)  # name -> status fields
    llm_usable: list[str] = Field(default_factory=list)  # backend names, in chain order
    data_providers: list[dict[str, Any]] = Field(default_factory=list)
    event_sources: list[dict[str, Any]] = Field(default_factory=list)
    setup_todo: list[str] = Field(default_factory=list)  # user-facing next steps, in order
    # What the configured broker source cannot supply (for example: no margin data).
    broker_notes: list[str] = Field(default_factory=list)
