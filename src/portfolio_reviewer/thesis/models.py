"""Thesis tracker models.

A thesis records why a position is held and what would prove that reason wrong.
Quantitative invalidation conditions are checked by code on every run;
qualitative ones are judged by the thesis agent against fetched events.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum

from pydantic import Field

from ..models import Model


class ConditionKind(StrEnum):
    QUANT = "quant"
    QUALITATIVE = "qualitative"


class QuantMetric(StrEnum):
    PRICE = "price"  # last close
    DRAWDOWN_FROM_COST = "drawdown_from_cost"  # (price / average cost) - 1
    DRAWDOWN_FROM_HIGH = "drawdown_from_high"  # (price / highest close since thesis start) - 1
    WEIGHT = "weight"  # share of net liquidation, 0-1
    RELATIVE_RETURN_SINCE_START = "relative_return_since_start"  # vs ``benchmark``


class ConditionState(StrEnum):
    OK = "ok"
    TRIGGERED = "triggered"
    UNKNOWN = "unknown"  # data missing


class InvalidationCondition(Model):
    id: str
    description: str  # plain words, written or approved by the user
    kind: ConditionKind
    # QUANT only: triggered when ``metric comparator threshold`` is true.
    metric: QuantMetric | None = None
    comparator: str | None = None  # "lt" | "le" | "gt" | "ge"
    threshold: float | None = None
    benchmark: str | None = None


class ThesisVerdict(StrEnum):
    INTACT = "intact"
    WEAKENED = "weakened"
    BROKEN = "broken"
    UNKNOWN = "unknown"


class Thesis(Model):
    id: str
    symbol: str  # market symbol of the holding (underlying for options)
    created_at: datetime
    updated_at: datetime
    start_date: date  # when the position/thesis began; anchors "since start" metrics
    summary: str  # why I hold this, in the user's words
    pillars: list[str] = Field(default_factory=list)  # the claims the thesis rests on
    invalidation: list[InvalidationCondition] = Field(default_factory=list)
    horizon: str | None = None  # free text, e.g. "3-5 years"
    target_weight: float | None = None  # intended share of the portfolio, 0-1
    review_by: date | None = None  # the user's own "look again" date
    active: bool = True


class ConditionCheck(Model):
    condition_id: str
    state: ConditionState
    observed_value: float | None = None
    note: str = ""


class ThesisCheck(Model):
    """One review of a thesis, by rules (quant conditions) and/or the thesis agent."""

    id: str
    thesis_id: str
    run_id: str | None = None
    checked_at: datetime
    verdict: ThesisVerdict
    rationale: str = ""
    conditions: list[ConditionCheck] = Field(default_factory=list)
    checked_by: str = "rules"
