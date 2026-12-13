"""Findings: the single output format of every agent and every rule check.

A finding is a claim about the portfolio that (a) cites evidence that exists in
the computed facts or in a fetched document and (b) where possible carries a
``VerificationSpec`` written at creation time, so that code can later decide
whether the claim held up. The retrospective module scores findings from those
specs; nothing is judged from memory after the fact.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum

from pydantic import Field

from ..models import Model


class Severity(StrEnum):
    INFO = "info"
    WATCH = "watch"
    WARNING = "warning"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return ["info", "watch", "warning", "critical"].index(self.value)


class FindingKind(StrEnum):
    EVENT = "event"
    RISK = "risk"
    EXPOSURE = "exposure"
    STRESS = "stress"
    HEDGE = "hedge"
    THESIS = "thesis"
    HOUSEKEEPING = "housekeeping"


class FindingStatus(StrEnum):
    OPEN = "open"
    ACKNOWLEDGED = "acknowledged"
    DISMISSED = "dismissed"
    DROPPED_BY_CRITIC = "dropped_by_critic"
    # A later run raised the same ongoing issue (same ``dedupe_key``). The row
    # keeps its verification and is still scored; it is just not listed twice.
    SUPERSEDED = "superseded"


class EvidenceKind(StrEnum):
    FACT = "fact"  # ``ref`` is a dotted path into the run's facts JSON
    DOCUMENT = "document"  # ``ref`` is a URL of a fetched filing / article
    EVENT = "event"  # ``ref`` is an Event id


class Evidence(Model):
    kind: EvidenceKind
    ref: str
    label: str
    value: str | None = None  # the quoted number or sentence, as shown to the user
    resolved: bool | None = None  # set by the validator: does ``ref`` exist?


class Metric(StrEnum):
    """What the retrospective measures over the horizon."""

    TOTAL_RETURN = "total_return"  # subject's total return, as a fraction
    RELATIVE_RETURN = "relative_return"  # subject return minus benchmark return
    MAX_DRAWDOWN = "max_drawdown"  # worst peak-to-trough, negative fraction
    REALIZED_VOL = "realized_vol"  # annualized daily-return volatility
    PRICE_LEVEL = "price_level"  # closing price touches a level (see comparator)
    EVENT_OCCURRED = "event_occurred"  # an event of ``event_type`` appears for the subject
    MANUAL = "manual"  # cannot be scored by code; the user marks it


class Comparator(StrEnum):
    LT = "lt"
    LE = "le"
    GT = "gt"
    GE = "ge"


PORTFOLIO_SUBJECT = "PORTFOLIO"


class VerificationSpec(Model):
    """A falsifiable statement: ``metric(subject[, benchmark]) comparator threshold``
    measured from ``start_date`` over ``horizon_days`` calendar days.

    Example: "GOOG underperforms QQQ by more than 5% within 30 days" is
    ``metric=relative_return, subject="GOOG", benchmark="QQQ", comparator=lt,
    threshold=-0.05, horizon_days=30``. The finding is a HIT if the statement
    turns out true.
    """

    metric: Metric
    subject: str  # a symbol, or PORTFOLIO_SUBJECT
    benchmark: str | None = None
    comparator: Comparator | None = None
    threshold: float | None = None
    horizon_days: int = Field(gt=0, le=730)
    start_date: date
    event_type: str | None = None  # for EVENT_OCCURRED
    statement: str  # the same claim in plain words, shown to the user

    @property
    def due_date(self) -> date:
        from datetime import timedelta

        return self.start_date + timedelta(days=self.horizon_days)


class Finding(Model):
    id: str
    run_id: str
    created_at: datetime
    agent: str  # role name, or "rules" for deterministic checks
    kind: FindingKind
    severity: Severity
    title: str
    body: str  # Markdown, a few sentences
    instrument_keys: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    suggested_action: str | None = None
    verification: VerificationSpec | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    status: FindingStatus = FindingStatus.OPEN
    rank: int | None = None  # position in the editor's ordering, 1 = most important
    critic_note: str | None = None
    unverified_numbers: list[str] = Field(default_factory=list)  # numbers not found in facts
    dedupe_key: str | None = None  # same key across runs = same ongoing issue
    deadline: date | None = None  # a date by which the user would have to act, if any
    tax_pro: bool = False  # touches tax rules: "confirm with a tax professional"
    backend: str | None = None  # which LLM backend produced it

    @property
    def due_date(self) -> date | None:
        return self.verification.due_date if self.verification else None


class OutcomeResult(StrEnum):
    HIT = "hit"  # the stated condition came true
    MISS = "miss"
    INCONCLUSIVE = "inconclusive"  # data missing, or the user marked it so


class FindingOutcome(Model):
    finding_id: str
    scored_at: datetime
    result: OutcomeResult
    observed_value: float | None = None
    detail: str = ""  # how the number was computed, e.g. "GOOG -7.1% vs QQQ -1.2%"
    scored_by: str = "rules"  # "rules" or "user"
    scorer_version: str | None = None  # version of the scoring code that produced it
