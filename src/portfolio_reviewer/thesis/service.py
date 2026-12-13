"""Create, update and deactivate theses, with validation.

Ids and timestamps are never invented here: the caller passes ``now`` (a
timezone-aware datetime) and an ``id_factory`` (for example
``store.db.new_id``), so the helpers are deterministic under test.

Validation
----------
Thesis: the symbol is a non-empty market symbol without spaces (stored
upper-case); the summary is not empty; ``target_weight`` is within [0, 1];
``review_by`` is not before ``start_date``; condition ids are unique.

Quantitative condition: ``metric``, ``comparator`` (``lt``/``le``/``gt``/``ge``,
or ``<``/``<=``/``>``/``>=``, stored as the word) and a finite ``threshold`` are
required, and the threshold must be in the metric's range, which catches a
percentage typed as a whole number:

* ``price``: > 0;
* ``weight``: between -1 and 1 (a fraction of net liquidation, 0.25 = 25%);
* ``drawdown_from_cost``: >= -1;
* ``drawdown_from_high``: between -1 and 0;
* ``relative_return_since_start``: between -2 and 2, and a benchmark is required
  so the check does not depend on a setting that may change later.

Qualitative condition: a description and no metric, comparator, threshold or
benchmark.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import date, datetime
from typing import TYPE_CHECKING, Any

from ..events.models import EventType
from ..findings.scoring import PriceLoader
from ..i18n import Text, tr
from ..models import Model, PortfolioSnapshot
from .checks import ThesisCheckParams, check_thesis, parse_comparator
from .models import (
    ConditionKind,
    InvalidationCondition,
    QuantMetric,
    Thesis,
    ThesisCheck,
)

if TYPE_CHECKING:  # the store imports thesis.models; avoid a runtime cycle
    from ..store.db import Store

IdFactory = Callable[[], str]


class ConditionDraft(Model):
    """An invalidation condition before it has an id (what a form submits)."""

    kind: ConditionKind
    description: str
    metric: QuantMetric | None = None
    comparator: str | None = None
    threshold: float | None = None
    benchmark: str | None = None


class ThesisValidationError(ValueError):
    """The input breaks one or more rules; ``problems`` are user-facing sentences."""

    def __init__(self, problems: Sequence[str]):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


class _Unset:
    def __repr__(self) -> str:
        return "UNSET"


UNSET: Any = _Unset()  # "leave this field as it is" in update_thesis

MESSAGES: dict[str, Text] = {
    "naive_now": {
        "en": "The timestamp must carry a time zone.",
        "zh": "时间戳必须带时区。",
    },
    "symbol": {
        "en": "The symbol must be a market symbol without spaces.",
        "zh": "代码必须是不含空格的市场代码。",
    },
    "summary": {"en": "The summary must not be empty.", "zh": "持有理由不能为空。"},
    "start_date": {"en": "The start date is required.", "zh": "必须填写起始日。"},
    "target_weight": {
        "en": "The target weight must be between 0 and 1 (0.25 means 25%).",
        "zh": "目标权重必须在 0 到 1 之间（0.25 表示 25%）。",
    },
    "review_by": {
        "en": "The review date {review_by} is before the start date {start}.",
        "zh": "复查日期 {review_by} 早于起始日 {start}。",
    },
    "duplicate_id": {
        "en": "Condition id {id} is used more than once.",
        "zh": "条件编号 {id} 重复。",
    },
    "description": {
        "en": "Condition {n}: the description must not be empty.",
        "zh": "条件 {n}：描述不能为空。",
    },
    "quant_missing": {
        "en": "Condition {n}: a quantitative condition needs a metric, a comparator and a "
        "threshold.",
        "zh": "条件 {n}：量化条件需要指标、比较方向和阈值。",
    },
    "comparator": {
        "en": "Condition {n}: unknown comparator '{value}' (use lt, le, gt or ge).",
        "zh": "条件 {n}：未知的比较方向“{value}”（请用 lt、le、gt 或 ge）。",
    },
    "threshold_nan": {
        "en": "Condition {n}: the threshold must be a finite number.",
        "zh": "条件 {n}：阈值必须是有效数字。",
    },
    "range.price": {
        "en": "Condition {n}: a price threshold must be above 0.",
        "zh": "条件 {n}：价格阈值必须大于 0。",
    },
    "range.weight": {
        "en": "Condition {n}: a weight is a fraction between -1 and 1 (0.25 means 25%).",
        "zh": "条件 {n}：权重是 -1 到 1 之间的小数（0.25 表示 25%）。",
    },
    "range.drawdown_from_cost": {
        "en": "Condition {n}: a drawdown from cost is a fraction of at least -1 "
        "(-0.25 means 25% below cost).",
        "zh": "条件 {n}：相对成本回撤是不小于 -1 的小数（-0.25 表示低于成本 25%）。",
    },
    "range.drawdown_from_high": {
        "en": "Condition {n}: a drawdown from the high is a fraction between -1 and 0 "
        "(-0.25 means 25% below the high).",
        "zh": "条件 {n}：相对高点回撤是 -1 到 0 之间的小数（-0.25 表示低于高点 25%）。",
    },
    "range.relative_return_since_start": {
        "en": "Condition {n}: a relative return is a fraction between -2 and 2 "
        "(-0.10 means 10 points behind).",
        "zh": "条件 {n}：相对回报是 -2 到 2 之间的小数（-0.10 表示落后 10 个百分点）。",
    },
    "benchmark": {
        "en": "Condition {n}: a relative return needs a benchmark symbol.",
        "zh": "条件 {n}：相对回报需要基准代码。",
    },
    "qualitative_fields": {
        "en": "Condition {n}: a qualitative condition takes no metric, comparator, "
        "threshold or benchmark.",
        "zh": "条件 {n}：定性条件不应带指标、比较方向、阈值或基准。",
    },
    "updated_before_created": {
        "en": "The update time is before the thesis was created.",
        "zh": "更新时间早于投资逻辑的创建时间。",
    },
    "no_id_factory": {
        "en": "New conditions need an id factory.",
        "zh": "新条件需要编号生成函数。",
    },
}

_RANGES: dict[QuantMetric, Callable[[float], bool]] = {
    QuantMetric.PRICE: lambda t: t > 0,
    QuantMetric.WEIGHT: lambda t: -1.0 <= t <= 1.0,
    QuantMetric.DRAWDOWN_FROM_COST: lambda t: t >= -1.0,
    QuantMetric.DRAWDOWN_FROM_HIGH: lambda t: -1.0 <= t <= 0.0,
    QuantMetric.RELATIVE_RETURN_SINCE_START: lambda t: -2.0 <= t <= 2.0,
}


def condition_problems(
    condition: InvalidationCondition | ConditionDraft, number: int = 1, lang: str = "en"
) -> list[str]:
    """Rule violations of one condition (empty when valid). ``number`` is its
    1-based position, used in the messages."""
    problems: list[str] = []
    n = number
    if not condition.description.strip():
        problems.append(tr(MESSAGES["description"], lang, n=n))
    if condition.kind is ConditionKind.QUALITATIVE:
        if any(
            v is not None
            for v in (
                condition.metric,
                condition.comparator,
                condition.threshold,
                condition.benchmark,
            )
        ):
            problems.append(tr(MESSAGES["qualitative_fields"], lang, n=n))
        return problems
    if condition.metric is None or condition.comparator is None or condition.threshold is None:
        problems.append(tr(MESSAGES["quant_missing"], lang, n=n))
        return problems
    if parse_comparator(condition.comparator) is None:
        problems.append(tr(MESSAGES["comparator"], lang, n=n, value=condition.comparator))
    t = condition.threshold
    if not math.isfinite(t):
        problems.append(tr(MESSAGES["threshold_nan"], lang, n=n))
    elif not _RANGES[condition.metric](t):
        problems.append(tr(MESSAGES[f"range.{condition.metric.value}"], lang, n=n))
    if condition.metric is QuantMetric.RELATIVE_RETURN_SINCE_START and not (
        condition.benchmark and condition.benchmark.strip()
    ):
        problems.append(tr(MESSAGES["benchmark"], lang, n=n))
    return problems


def make_condition(
    draft: ConditionDraft | InvalidationCondition,
    *,
    id_factory: IdFactory | None = None,
    number: int = 1,
    lang: str = "en",
) -> InvalidationCondition:
    """Validate and normalise one condition. A draft gets an id from ``id_factory``;
    an existing condition keeps its id. The comparator is stored as ``lt``/``le``/
    ``gt``/``ge`` and the benchmark upper-case."""
    problems = condition_problems(draft, number, lang)
    if problems:
        raise ThesisValidationError(problems)
    if isinstance(draft, InvalidationCondition):
        cond_id = draft.id
    elif id_factory is None:
        raise ThesisValidationError([tr(MESSAGES["no_id_factory"], lang)])
    else:
        cond_id = id_factory()
    comparator = parse_comparator(draft.comparator)
    return InvalidationCondition(
        id=cond_id,
        description=draft.description.strip(),
        kind=draft.kind,
        metric=draft.metric,
        comparator=comparator.value if comparator else None,
        threshold=draft.threshold,
        benchmark=draft.benchmark.strip().upper() if draft.benchmark else None,
    )


def create_thesis(
    *,
    symbol: str,
    start_date: date,
    summary: str,
    now: datetime,
    id_factory: IdFactory,
    pillars: Iterable[str] = (),
    invalidation: Iterable[ConditionDraft | InvalidationCondition] = (),
    horizon: str | None = None,
    target_weight: float | None = None,
    review_by: date | None = None,
    lang: str = "en",
) -> Thesis:
    """A new active thesis with ``id = id_factory()`` and both timestamps ``now``.
    Raises ``ThesisValidationError`` listing every problem found."""
    problems: list[str] = []
    if now.tzinfo is None:
        problems.append(tr(MESSAGES["naive_now"], lang))
    conditions = _conditions(invalidation, id_factory, lang, problems)
    fields = _thesis_fields(
        symbol=symbol,
        summary=summary,
        start_date=start_date,
        target_weight=target_weight,
        review_by=review_by,
        lang=lang,
        problems=problems,
    )
    if problems:
        raise ThesisValidationError(problems)
    return Thesis(
        id=id_factory(),
        created_at=now,
        updated_at=now,
        pillars=_pillars(pillars),
        invalidation=conditions,
        horizon=horizon.strip() if horizon and horizon.strip() else None,
        active=True,
        **fields,
    )


def update_thesis(
    thesis: Thesis,
    *,
    now: datetime,
    id_factory: IdFactory | None = None,
    summary: Any = UNSET,
    start_date: Any = UNSET,
    pillars: Any = UNSET,
    invalidation: Any = UNSET,
    horizon: Any = UNSET,
    target_weight: Any = UNSET,
    review_by: Any = UNSET,
    lang: str = "en",
) -> Thesis:
    """A copy of ``thesis`` with the given fields replaced and ``updated_at = now``.
    Fields left as ``UNSET`` keep their value; pass ``None`` to clear an optional
    one. The id, symbol, creation time and active flag do not change (a new
    symbol is a new thesis). ``invalidation`` replaces the whole list; drafts in
    it get ids from ``id_factory``, existing conditions keep theirs."""
    problems: list[str] = []
    if now.tzinfo is None:
        problems.append(tr(MESSAGES["naive_now"], lang))
    elif now < thesis.created_at:
        problems.append(tr(MESSAGES["updated_before_created"], lang))
    new_summary = thesis.summary if summary is UNSET else summary
    new_start = thesis.start_date if start_date is UNSET else start_date
    new_weight = thesis.target_weight if target_weight is UNSET else target_weight
    new_review = thesis.review_by if review_by is UNSET else review_by
    conditions = (
        list(thesis.invalidation)
        if invalidation is UNSET
        else _conditions(invalidation, id_factory, lang, problems)
    )
    fields = _thesis_fields(
        symbol=thesis.symbol,
        summary=new_summary,
        start_date=new_start,
        target_weight=new_weight,
        review_by=new_review,
        lang=lang,
        problems=problems,
    )
    if problems:
        raise ThesisValidationError(problems)
    data = thesis.model_dump()
    data.update(fields)
    data["updated_at"] = now
    data["invalidation"] = [c.model_dump() for c in conditions]
    if pillars is not UNSET:
        data["pillars"] = _pillars(pillars or ())
    if horizon is not UNSET:
        data["horizon"] = horizon.strip() if horizon and horizon.strip() else None
    return Thesis.model_validate(data)


def deactivate_thesis(thesis: Thesis, *, now: datetime, lang: str = "en") -> Thesis:
    """The thesis marked inactive (kept for history), ``updated_at = now``."""
    return _set_active(thesis, False, now, lang)


def reactivate_thesis(thesis: Thesis, *, now: datetime, lang: str = "en") -> Thesis:
    """The thesis marked active again, ``updated_at = now``."""
    return _set_active(thesis, True, now, lang)


def check_active_theses(
    store: Store,
    price_loader: PriceLoader,
    as_of: date,
    *,
    now: datetime,
    id_factory: IdFactory,
    snapshot: PortfolioSnapshot | None = None,
    run_id: str | None = None,
    weights: Mapping[str, float] | None = None,
    default_benchmark: str | None = None,
    lang: str = "en",
    params: ThesisCheckParams | None = None,
) -> list[ThesisCheck]:
    """Run the rules check on every active thesis and save the checks.
    ``snapshot`` defaults to the store's latest snapshot on or before ``as_of``.
    Each thesis's SPLIT events since it was last edited come from the store."""
    snap = snapshot if snapshot is not None else store.snapshot_on(as_of)
    checks = []
    for thesis in store.theses(active_only=True):
        splits = store.events(
            symbols=[thesis.symbol],
            start=thesis.updated_at.date(),
            end=as_of,
            types=[EventType.SPLIT],
            include_market_wide=False,
        )
        check = check_thesis(
            thesis,
            snap,
            price_loader,
            as_of,
            check_id=id_factory(),
            checked_at=now,
            run_id=run_id,
            weights=weights,
            default_benchmark=default_benchmark,
            events=splits,
            lang=lang,
            params=params,
        )
        store.add_thesis_check(check)
        checks.append(check)
    return checks


# -- internals ----------------------------------------------------------------


def _set_active(thesis: Thesis, active: bool, now: datetime, lang: str) -> Thesis:
    if now.tzinfo is None:
        raise ThesisValidationError([tr(MESSAGES["naive_now"], lang)])
    if now < thesis.created_at:
        raise ThesisValidationError([tr(MESSAGES["updated_before_created"], lang)])
    return thesis.model_copy(update={"active": active, "updated_at": now})


def _pillars(pillars: Iterable[str]) -> list[str]:
    return [p.strip() for p in pillars if p and p.strip()]


def _conditions(
    items: Iterable[ConditionDraft | InvalidationCondition],
    id_factory: IdFactory | None,
    lang: str,
    problems: list[str],
) -> list[InvalidationCondition]:
    out: list[InvalidationCondition] = []
    for i, item in enumerate(items, start=1):
        try:
            out.append(make_condition(item, id_factory=id_factory, number=i, lang=lang))
        except ThesisValidationError as exc:
            problems.extend(exc.problems)
    seen: set[str] = set()
    for c in out:
        if c.id in seen:
            problems.append(tr(MESSAGES["duplicate_id"], lang, id=c.id))
        seen.add(c.id)
    return out


def _thesis_fields(
    *,
    symbol: str,
    summary: str,
    start_date: date,
    target_weight: float | None,
    review_by: date | None,
    lang: str,
    problems: list[str],
) -> dict[str, Any]:
    sym = (symbol or "").strip().upper()
    if not sym or any(ch.isspace() for ch in sym):
        problems.append(tr(MESSAGES["symbol"], lang))
    text = (summary or "").strip()
    if not text:
        problems.append(tr(MESSAGES["summary"], lang))
    if target_weight is not None and not (
        math.isfinite(target_weight) and 0.0 <= target_weight <= 1.0
    ):
        problems.append(tr(MESSAGES["target_weight"], lang))
    if not isinstance(start_date, date):
        problems.append(tr(MESSAGES["start_date"], lang))
    elif review_by is not None and review_by < start_date:
        problems.append(
            tr(
                MESSAGES["review_by"],
                lang,
                review_by=review_by.isoformat(),
                start=start_date.isoformat(),
            )
        )
    return {
        "symbol": sym,
        "summary": text,
        "start_date": start_date,
        "target_weight": target_weight,
        "review_by": review_by,
    }


__all__ = [
    "UNSET",
    "ConditionDraft",
    "IdFactory",
    "ThesisValidationError",
    "check_active_theses",
    "condition_problems",
    "create_thesis",
    "deactivate_thesis",
    "make_condition",
    "reactivate_thesis",
    "update_thesis",
]
