"""Rule checks for theses: quantitative invalidation conditions, coverage and
review dates. Pure: prices come through a ``PriceLoader``, the clock and ids
are passed in.

Quantitative metrics (``QuantMetric``)
--------------------------------------
``price``
    the last ``close`` (split-adjusted, as quoted) on or before ``as_of``. When
    the stored prices are older than ``max_price_age_days``, the broker's mark
    from the snapshot is used if the snapshot is that recent, and the note says
    so. Stored closes are back-adjusted for splits, so after a split of the
    symbol later than the thesis's ``updated_at`` (from the ``events`` passed
    in) a price condition is UNKNOWN until the user saves the thesis again.
``drawdown_from_cost``
    ``last price / average cost - 1``. The average cost is the
    quantity-weighted ``cost_basis_price`` of the snapshot's stock/ETF/fund
    positions in the symbol (options and futures are not included). The value is
    computed literally for short positions too, and the note says the position
    is short.
``drawdown_from_high``
    ``A_last / max(A_t) - 1`` over the bars from ``start_date`` to ``as_of``,
    where ``A`` is ``adj_close``: a total-return drawdown, so an ex-dividend
    drop does not count as a loss. If the stored history starts more than
    ``max_start_gap_days`` after ``start_date`` the true high may be missing;
    the observed value is then an upper bound and the state is decided only
    when the bound settles it (otherwise unknown).
``weight``
    the symbol's share of net liquidation: taken from ``weights`` when the
    caller passes the exposure analytics' (delta-adjusted) weights, otherwise
    the snapshot's stock/ETF/fund market value in base currency divided by net
    liquidation, with options on the symbol named in the note as left out.
    Not holding the symbol gives 0.
``relative_return_since_start``
    ``(A_last / A_base - 1) - (B_last / B_base - 1)`` where the base is the first
    bar on or after ``start_date`` for each series, and ``B`` is the condition's
    benchmark (or ``default_benchmark``).

A condition is TRIGGERED when ``value comparator threshold`` is true, OK when
false, UNKNOWN when the data does not allow a decision.

Verdict by rules
----------------
BROKEN if any quantitative condition is triggered; otherwise UNKNOWN if any is
unknown or there are no quantitative conditions; otherwise WEAKENED if any is
near its threshold (within ``near_price_fraction`` of the threshold for
``price``, within ``near_fraction_points`` for the fraction metrics);
otherwise INTACT. Qualitative conditions are left for the thesis agent and are
not listed in a rules check.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import pandas as pd
from pydantic import Field

from ..events.models import Event, EventType
from ..findings.models import Comparator
from ..findings.scoring import PriceLoader, clean_series, compare
from ..i18n import Text, fmt_num, fmt_pct, join_sentences, tr
from ..models import AssetClass, Model, PortfolioSnapshot, Position
from .models import (
    ConditionCheck,
    ConditionKind,
    ConditionState,
    InvalidationCondition,
    QuantMetric,
    Thesis,
    ThesisCheck,
    ThesisVerdict,
)

_COMPARATOR_ALIASES = {"<": "lt", "<=": "le", ">": "gt", ">=": "ge", "≤": "le", "≥": "ge"}
_CMP_TEXT = {Comparator.LT: "<", Comparator.LE: "<=", Comparator.GT: ">", Comparator.GE: ">="}
_NON_LINEAR = (AssetClass.OPTION, AssetClass.FUTURE)


class ThesisCheckParams(Model):
    max_price_age_days: int = Field(default=5, ge=0)  # last bar vs as_of, calendar days
    max_start_gap_days: int = Field(default=4, ge=0)  # start_date -> first bar
    near_price_fraction: float = Field(default=0.05, ge=0.0)  # price within 5% of threshold
    near_fraction_points: float = Field(default=0.02, ge=0.0)  # fraction metrics: 2 points


def parse_comparator(value: str | Comparator | None) -> Comparator | None:
    """``"lt"`` / ``"<"`` / ``Comparator.LT`` -> ``Comparator.LT``; ``None`` when not
    recognised."""
    if value is None:
        return None
    if isinstance(value, Comparator):
        return value
    raw = value.strip().lower()
    try:
        return Comparator(_COMPARATOR_ALIASES.get(raw, raw))
    except ValueError:
        return None


MESSAGES: dict[str, Text] = {
    "state.triggered": {"en": "triggered", "zh": "已触发"},
    "state.ok": {"en": "not triggered", "zh": "未触发"},
    "condition": {
        "en": "Condition: {metric} {cmp} {threshold}; {state}.",
        "zh": "条件：{metric} {cmp} {threshold}；{state}。",
    },
    "metric.price": {"en": "price", "zh": "价格"},
    "metric.drawdown_from_cost": {"en": "drawdown from cost", "zh": "相对成本回撤"},
    "metric.drawdown_from_high": {"en": "drawdown from high", "zh": "相对高点回撤"},
    "metric.weight": {"en": "weight", "zh": "权重"},
    "metric.relative_return_since_start": {
        "en": "relative return since start",
        "zh": "自起始日以来的相对回报",
    },
    "obs.price": {
        "en": "{symbol} last close {price} on {date}.",
        "zh": "{symbol} 最新收盘价 {price}（{date}）。",
    },
    "obs.price_mark": {
        "en": "{symbol} broker mark {price} on {date} (stored prices are older).",
        "zh": "{symbol} 券商标记价 {price}（{date}；存储的价格较旧）。",
    },
    "obs.cost": {
        "en": "Price {price} vs average cost {cost}: {value}.",
        "zh": "价格 {price}，平均成本 {cost}：{value}。",
    },
    "obs.short": {
        "en": "The position is short, so a negative value here is a gain.",
        "zh": "该持仓为空头，此处为负值表示盈利。",
    },
    "obs.high": {
        "en": "{symbol} is {value} from its highest adjusted close since {start} ({high_date}).",
        "zh": "{symbol} 距 {start} 以来的最高复权收盘价（{high_date}）{value}。",
    },
    "obs.high_partial": {
        "en": "Prices start on {first}, after the thesis start {start}; the true high may be "
        "higher, so this is an upper bound.",
        "zh": "价格从 {first} 才开始，晚于投资逻辑的起始日 {start}；"
        "真实高点可能更高，此值只是上限。",
    },
    "obs.weight": {
        "en": "{symbol} is {value} of net liquidation ({source}).",
        "zh": "{symbol} 占净清算价值 {value}（{source}）。",
    },
    "source.weights": {"en": "exposure analytics", "zh": "敞口分析"},
    "source.snapshot": {"en": "snapshot of {date}", "zh": "{date} 的快照"},
    "obs.weight_options": {
        "en": "Options or futures on {symbol} are not included: {keys}.",
        "zh": "未计入 {symbol} 的期权或期货：{keys}。",
    },
    "obs.relative": {
        "en": "{symbol} {r_s} and {benchmark} {r_b} since {start} (to {end}): relative "
        "return {value}.",
        "zh": "{start} 起（至 {end}），{symbol} 回报 {r_s}，{benchmark} 回报 {r_b}，"
        "相对回报 {value}。",
    },
    "near": {
        "en": "Close to the threshold.",
        "zh": "已接近阈值。",
    },
    "unknown.incomplete": {
        "en": "The condition is missing a metric, comparator or threshold.",
        "zh": "该条件缺少指标、比较方向或阈值。",
    },
    "unknown.no_prices": {
        "en": "No stored prices for {symbol} up to {as_of}.",
        "zh": "截至 {as_of} 没有 {symbol} 的价格数据。",
    },
    "unknown.stale": {
        "en": "The latest price for {symbol} is from {last}, more than {days} days before {as_of}.",
        "zh": "{symbol} 最新价格停在 {last}，比 {as_of} 早 {days} 天以上。",
    },
    "unknown.late_start": {
        "en": "Prices for {symbol} start on {first}, more than {days} days after {start}.",
        "zh": "{symbol} 的价格从 {first} 才开始，比 {start} 晚了 {days} 天以上。",
    },
    "unknown.no_snapshot": {
        "en": "No portfolio snapshot is available.",
        "zh": "没有可用的组合快照。",
    },
    "unknown.no_position": {
        "en": "{symbol} is not held, so there is no cost basis.",
        "zh": "未持有 {symbol}，没有成本价。",
    },
    "unknown.no_cost": {
        "en": "The broker did not report a cost basis for {symbol}.",
        "zh": "券商没有提供 {symbol} 的成本价。",
    },
    "unknown.nlv": {
        "en": "Net liquidation is not positive, so weights are not defined.",
        "zh": "净清算价值不为正，权重无定义。",
    },
    "unknown.no_benchmark": {
        "en": "No benchmark is set for this condition.",
        "zh": "该条件没有设置基准。",
    },
    "unknown.not_finite": {
        "en": "The {metric} of {symbol} could not be computed: an input (market value, cost "
        "or weight) is missing a number.",
        "zh": "无法计算 {symbol} 的{metric}：输入数据（市值、成本或权重）缺少数值。",
    },
    "unknown.split": {
        "en": "{symbol} had a split on {date}, after this thesis was last edited on {edited}. "
        "Stored prices are in post-split terms; check that the price threshold is too, then "
        "save the thesis again.",
        "zh": "{symbol} 在 {date} 拆股，晚于投资逻辑最后编辑的日期 {edited}。"
        "存储的价格已按拆股调整；请确认价格阈值也是拆股后的价格，然后重新保存投资逻辑。",
    },
    "unknown.partial_undecided": {
        "en": "With the missing early history the condition cannot be decided.",
        "zh": "由于早期价格缺失，无法判断该条件。",
    },
    "rationale.broken": {
        "en": "{n} of {total} quantitative conditions triggered: {items}.",
        "zh": "{total} 个量化条件中有 {n} 个已触发：{items}。",
    },
    "rationale.unknown": {
        "en": "{n} of {total} quantitative conditions could not be checked: {items}.",
        "zh": "{total} 个量化条件中有 {n} 个无法检查：{items}。",
    },
    "rationale.weakened": {
        "en": "No quantitative condition triggered, but {n} close to the threshold: {items}.",
        "zh": "没有量化条件触发，但有 {n} 个接近阈值：{items}。",
    },
    "rationale.intact": {
        "en": "None of the {total} quantitative conditions triggered.",
        "zh": "{total} 个量化条件均未触发。",
    },
    "rationale.no_quant": {
        "en": "The thesis has no quantitative conditions.",
        "zh": "该投资逻辑没有量化条件。",
    },
    "rationale.qualitative": {
        "en": "{n} qualitative condition(s) are left for the thesis agent.",
        "zh": "另有 {n} 个定性条件留给投资逻辑 agent 判断。",
    },
}


def evaluate_condition(
    condition: InvalidationCondition,
    thesis: Thesis,
    snapshot: PortfolioSnapshot | None,
    price_loader: PriceLoader,
    as_of: date,
    *,
    weights: Mapping[str, float] | None = None,
    default_benchmark: str | None = None,
    events: Sequence[Event] = (),
    lang: str = "en",
    params: ThesisCheckParams | None = None,
) -> ConditionCheck:
    """Check one quantitative condition (see the module docstring for the metrics).
    A qualitative condition comes back UNKNOWN: it is the thesis agent's job.
    ``events`` should hold the symbol's SPLIT events since the thesis was last
    edited (other events are ignored)."""
    ctx = _Ctx(
        thesis=thesis,
        snapshot=snapshot,
        loader=price_loader,
        as_of=as_of,
        weights=weights,
        default_benchmark=default_benchmark,
        lang=lang,
        p=params or ThesisCheckParams(),
        events=events,
    )
    return _evaluate(ctx, condition).check


def check_thesis(
    thesis: Thesis,
    snapshot: PortfolioSnapshot | None,
    price_loader: PriceLoader,
    as_of: date,
    *,
    check_id: str,
    checked_at: datetime,
    run_id: str | None = None,
    weights: Mapping[str, float] | None = None,
    default_benchmark: str | None = None,
    events: Sequence[Event] = (),
    lang: str = "en",
    params: ThesisCheckParams | None = None,
) -> ThesisCheck:
    """Evaluate every quantitative condition of ``thesis`` and give a rules verdict.

    ``weights`` (market symbol -> share of net liquidation, e.g. delta-adjusted
    from the exposure analytics) overrides the snapshot for the ``weight``
    metric. ``events``: the symbol's SPLIT events since the thesis was last
    edited, so a price threshold in pre-split prices is not misread.
    ``check_id`` and ``checked_at`` are supplied by the caller."""
    ctx = _Ctx(
        thesis=thesis,
        snapshot=snapshot,
        loader=price_loader,
        as_of=as_of,
        weights=weights,
        default_benchmark=default_benchmark,
        lang=lang,
        p=params or ThesisCheckParams(),
        events=events,
    )
    quant = [c for c in thesis.invalidation if c.kind is ConditionKind.QUANT]
    qualitative = len(thesis.invalidation) - len(quant)
    results = [_evaluate(ctx, c) for c in quant]

    def items(rs: Sequence[_Result]) -> str:
        return "; ".join(r.condition.description for r in rs)

    triggered = [r for r in results if r.check.state is ConditionState.TRIGGERED]
    unknown = [r for r in results if r.check.state is ConditionState.UNKNOWN]
    near = [r for r in results if r.near]
    total = len(results)
    if triggered:
        verdict = ThesisVerdict.BROKEN
        text = tr(
            MESSAGES["rationale.broken"],
            lang,
            n=len(triggered),
            total=total,
            items=items(triggered),
        )
    elif not results:
        verdict = ThesisVerdict.UNKNOWN
        text = tr(MESSAGES["rationale.no_quant"], lang)
    elif unknown:
        verdict = ThesisVerdict.UNKNOWN
        text = tr(
            MESSAGES["rationale.unknown"], lang, n=len(unknown), total=total, items=items(unknown)
        )
    elif near:
        verdict = ThesisVerdict.WEAKENED
        text = tr(MESSAGES["rationale.weakened"], lang, n=len(near), items=items(near))
    else:
        verdict = ThesisVerdict.INTACT
        text = tr(MESSAGES["rationale.intact"], lang, total=total)
    if qualitative:
        text += " " + tr(MESSAGES["rationale.qualitative"], lang, n=qualitative)
    return ThesisCheck(
        id=check_id,
        thesis_id=thesis.id,
        run_id=run_id,
        checked_at=checked_at,
        verdict=verdict,
        rationale=text,
        conditions=[r.check for r in results],
        checked_by="rules",
    )


def held_symbols(snapshot: PortfolioSnapshot) -> set[str]:
    """Market symbols of every non-cash position with a non-zero quantity."""
    return {
        p.instrument.market_symbol
        for p in snapshot.positions
        if p.instrument.asset_class is not AssetClass.CASH and abs(p.quantity) > 1e-9
    }


def positions_without_thesis(snapshot: PortfolioSnapshot, theses: Iterable[Thesis]) -> list[str]:
    """Held market symbols (options count under their underlying) that have no
    active thesis, sorted."""
    covered = {t.symbol.upper() for t in theses if t.active}
    return sorted(held_symbols(snapshot) - covered)


def theses_without_position(snapshot: PortfolioSnapshot, theses: Iterable[Thesis]) -> list[Thesis]:
    """Active theses whose symbol is no longer held."""
    held = held_symbols(snapshot)
    return [t for t in theses if t.active and t.symbol.upper() not in held]


def theses_due_for_review(theses: Iterable[Thesis], as_of: date) -> list[Thesis]:
    """Active theses whose ``review_by`` date is on or before ``as_of``, oldest first."""
    due = [t for t in theses if t.active and t.review_by is not None and t.review_by <= as_of]
    return sorted(due, key=lambda t: (t.review_by, t.symbol, t.id))


# -- internals ----------------------------------------------------------------


@dataclass
class _Ctx:
    thesis: Thesis
    snapshot: PortfolioSnapshot | None
    loader: PriceLoader
    as_of: date
    weights: Mapping[str, float] | None
    default_benchmark: str | None
    lang: str
    p: ThesisCheckParams
    events: Sequence[Event] = ()
    cache: dict[tuple[str, str], pd.Series] = field(default_factory=dict)

    def series(self, symbol: str, column: str) -> pd.Series:
        key = (symbol, column)
        if key not in self.cache:
            start = min(self.thesis.start_date, self.as_of - timedelta(days=31))
            frame = self.loader(symbol, start, self.as_of)
            for col in ("close", "adj_close"):
                self.cache[(symbol, col)] = clean_series(frame, col)
        return self.cache[key]


@dataclass
class _Result:
    condition: InvalidationCondition
    check: ConditionCheck
    near: bool = False


class _Unknown(Exception):
    def __init__(self, text: str):
        super().__init__(text)
        self.text = text


@dataclass
class _Value:
    value: float
    text: str
    upper_bound: bool = False  # the true value is at most ``value``


def _d(ts: pd.Timestamp | date) -> str:
    return (ts.date() if isinstance(ts, pd.Timestamp) else ts).isoformat()


def _evaluate(ctx: _Ctx, cond: InvalidationCondition) -> _Result:
    lang = ctx.lang

    def unknown(text: str) -> _Result:
        return _Result(
            cond, ConditionCheck(condition_id=cond.id, state=ConditionState.UNKNOWN, note=text)
        )

    if cond.kind is not ConditionKind.QUANT:
        return unknown(tr(MESSAGES["rationale.qualitative"], lang, n=1))
    cmp = parse_comparator(cond.comparator)
    if cond.metric is None or cmp is None or cond.threshold is None:
        return unknown(tr(MESSAGES["unknown.incomplete"], lang))
    if not math.isfinite(cond.threshold):
        return unknown(tr(MESSAGES["unknown.incomplete"], lang))
    try:
        v = _measure(ctx, cond)
    except _Unknown as exc:
        return unknown(exc.text)
    if not math.isfinite(v.value):
        # A missing number in the broker data or the weights passed in.
        return unknown(
            tr(
                MESSAGES["unknown.not_finite"],
                lang,
                metric=tr(MESSAGES[f"metric.{cond.metric.value}"], lang),
                symbol=ctx.thesis.symbol.upper(),
            )
        )

    if cond.metric is QuantMetric.PRICE:
        split = _split_after_edit(ctx)
        if split is not None:
            text = tr(
                MESSAGES["unknown.split"],
                lang,
                symbol=ctx.thesis.symbol.upper(),
                date=_d(split.date),
                edited=_d(ctx.thesis.updated_at.date()),
            )
            return _Result(
                cond,
                ConditionCheck(
                    condition_id=cond.id,
                    state=ConditionState.UNKNOWN,
                    observed_value=v.value,
                    note=f"{v.text} {text}",
                ),
            )

    threshold = cond.threshold
    holds = compare(v.value, cmp, threshold)
    if v.upper_bound:
        # true value <= observed: "below" conditions that hold stay true, and
        # "above" conditions that fail stay false; anything else is undecided.
        decided = (cmp in (Comparator.LT, Comparator.LE) and holds) or (
            cmp in (Comparator.GT, Comparator.GE) and not holds
        )
        if not decided:
            text = f"{v.text} {tr(MESSAGES['unknown.partial_undecided'], lang)}"
            return _Result(
                cond,
                ConditionCheck(
                    condition_id=cond.id,
                    state=ConditionState.UNKNOWN,
                    observed_value=v.value,
                    note=text,
                ),
            )
    state = ConditionState.TRIGGERED if holds else ConditionState.OK
    near = False
    if state is ConditionState.OK and not v.upper_bound:
        margin = (
            ctx.p.near_price_fraction * abs(threshold)
            if cond.metric is QuantMetric.PRICE
            else ctx.p.near_fraction_points
        )
        near = abs(v.value - threshold) <= margin
    parts = [
        v.text,
        tr(
            MESSAGES["condition"],
            lang,
            metric=tr(MESSAGES[f"metric.{cond.metric.value}"], lang),
            cmp=_CMP_TEXT[cmp],
            threshold=_fmt(cond.metric, threshold),
            state=tr(MESSAGES["state.triggered" if holds else "state.ok"], lang),
        ),
    ]
    if near:
        parts.append(tr(MESSAGES["near"], lang))
    return _Result(
        cond,
        ConditionCheck(
            condition_id=cond.id,
            state=state,
            observed_value=v.value,
            note=join_sentences(parts, lang),
        ),
        near=near,
    )


def _split_after_edit(ctx: _Ctx) -> Event | None:
    """The first split of the thesis symbol after the thesis was last edited and on
    or before ``as_of``: a price threshold written before it is in old prices."""
    sym = ctx.thesis.symbol.upper()
    edited = ctx.thesis.updated_at.date()
    splits = [
        e
        for e in ctx.events
        if e.type is EventType.SPLIT and e.applies_to({sym}) and edited < e.date <= ctx.as_of
    ]
    return min(splits, key=lambda e: e.date) if splits else None


def _fmt(metric: QuantMetric, value: float) -> str:
    return fmt_num(value, 2) if metric is QuantMetric.PRICE else fmt_pct(value, 2)


def _measure(ctx: _Ctx, cond: InvalidationCondition) -> _Value:
    sym = ctx.thesis.symbol.upper()
    match cond.metric:
        case QuantMetric.PRICE:
            price, text = _last_price(ctx, sym)
            return _Value(price, text)
        case QuantMetric.DRAWDOWN_FROM_COST:
            return _drawdown_from_cost(ctx, sym)
        case QuantMetric.DRAWDOWN_FROM_HIGH:
            return _drawdown_from_high(ctx, sym)
        case QuantMetric.WEIGHT:
            return _weight(ctx, sym)
        case QuantMetric.RELATIVE_RETURN_SINCE_START:
            bench = (cond.benchmark or ctx.default_benchmark or "").upper()
            if not bench:
                raise _Unknown(tr(MESSAGES["unknown.no_benchmark"], ctx.lang))
            return _relative(ctx, sym, bench)
    raise _Unknown(tr(MESSAGES["unknown.incomplete"], ctx.lang))


def _recent(ctx: _Ctx, symbol: str, column: str) -> pd.Series:
    """The series up to ``as_of``; raises when empty or stale."""
    s = ctx.series(symbol, column)
    s = s[s.index <= pd.Timestamp(ctx.as_of)]
    if s.empty:
        raise _Unknown(
            tr(MESSAGES["unknown.no_prices"], ctx.lang, symbol=symbol, as_of=_d(ctx.as_of))
        )
    last = s.index[-1]
    if (pd.Timestamp(ctx.as_of) - last).days > ctx.p.max_price_age_days:
        raise _Unknown(
            tr(
                MESSAGES["unknown.stale"],
                ctx.lang,
                symbol=symbol,
                last=_d(last),
                days=ctx.p.max_price_age_days,
                as_of=_d(ctx.as_of),
            )
        )
    return s


def _linear_positions(ctx: _Ctx, symbol: str) -> list[Position]:
    snap = ctx.snapshot
    if snap is None:
        return []
    return [
        p
        for p in snap.positions
        if p.instrument.market_symbol == symbol
        and p.instrument.asset_class not in _NON_LINEAR
        and p.instrument.asset_class is not AssetClass.CASH
        and abs(p.quantity) > 1e-9
    ]


def _last_price(ctx: _Ctx, symbol: str) -> tuple[float, str]:
    try:
        s = _recent(ctx, symbol, "close")
    except _Unknown:
        snap = ctx.snapshot
        positions = _linear_positions(ctx, symbol)
        fresh = (
            snap is not None
            and (ctx.as_of - snap.as_of).days <= ctx.p.max_price_age_days
            and snap.as_of <= ctx.as_of
        )
        if positions and fresh and positions[0].mark_price > 0:
            assert snap is not None
            mark = positions[0].mark_price
            text = tr(
                MESSAGES["obs.price_mark"],
                ctx.lang,
                symbol=symbol,
                price=fmt_num(mark, 2),
                date=_d(snap.as_of),
            )
            return mark, text
        raise
    price = float(s.iloc[-1])
    text = tr(
        MESSAGES["obs.price"],
        ctx.lang,
        symbol=symbol,
        price=fmt_num(price, 2),
        date=_d(s.index[-1]),
    )
    return price, text


def _drawdown_from_cost(ctx: _Ctx, symbol: str) -> _Value:
    if ctx.snapshot is None:
        raise _Unknown(tr(MESSAGES["unknown.no_snapshot"], ctx.lang))
    positions = _linear_positions(ctx, symbol)
    if not positions:
        raise _Unknown(tr(MESSAGES["unknown.no_position"], ctx.lang, symbol=symbol))
    if any(p.cost_basis_price is None or p.cost_basis_price <= 0 for p in positions):
        raise _Unknown(tr(MESSAGES["unknown.no_cost"], ctx.lang, symbol=symbol))
    qty = sum(p.quantity for p in positions)
    if abs(qty) <= 1e-9:
        raise _Unknown(tr(MESSAGES["unknown.no_position"], ctx.lang, symbol=symbol))
    cost = sum(p.quantity * (p.cost_basis_price or 0.0) for p in positions) / qty
    price, price_text = _last_price(ctx, symbol)
    value = price / cost - 1.0
    parts = [
        price_text,
        tr(
            MESSAGES["obs.cost"],
            ctx.lang,
            price=fmt_num(price, 2),
            cost=fmt_num(cost, 2),
            value=fmt_pct(value, 2),
        ),
    ]
    if qty < 0:
        parts.append(tr(MESSAGES["obs.short"], ctx.lang))
    return _Value(value, join_sentences(parts, ctx.lang))


def _drawdown_from_high(ctx: _Ctx, symbol: str) -> _Value:
    s = _recent(ctx, symbol, "adj_close")
    start = ctx.thesis.start_date
    s = s[s.index >= pd.Timestamp(start)]
    if s.empty:
        raise _Unknown(
            tr(MESSAGES["unknown.no_prices"], ctx.lang, symbol=symbol, as_of=_d(ctx.as_of))
        )
    high_at = s.idxmax()
    value = float(s.iloc[-1] / s.loc[high_at] - 1.0)
    text = tr(
        MESSAGES["obs.high"],
        ctx.lang,
        symbol=symbol,
        value=fmt_pct(value, 2),
        start=_d(start),
        high_date=_d(high_at),
    )
    partial = (s.index[0] - pd.Timestamp(start)).days > ctx.p.max_start_gap_days
    if partial:
        text += " " + tr(
            MESSAGES["obs.high_partial"], ctx.lang, first=_d(s.index[0]), start=_d(start)
        )
    return _Value(value, text, upper_bound=partial)


def _weight(ctx: _Ctx, symbol: str) -> _Value:
    lang = ctx.lang
    if ctx.weights is not None:
        upper = {k.upper(): v for k, v in ctx.weights.items()}
        value = float(upper.get(symbol, 0.0))
        text = tr(
            MESSAGES["obs.weight"],
            lang,
            symbol=symbol,
            value=fmt_pct(value, 2),
            source=tr(MESSAGES["source.weights"], lang),
        )
        return _Value(value, text)
    snap = ctx.snapshot
    if snap is None:
        raise _Unknown(tr(MESSAGES["unknown.no_snapshot"], lang))
    nlv = snap.net_liquidation
    if not math.isfinite(nlv) or nlv <= 0:
        raise _Unknown(tr(MESSAGES["unknown.nlv"], lang))
    value = sum(p.market_value_base for p in _linear_positions(ctx, symbol)) / nlv
    parts = [
        tr(
            MESSAGES["obs.weight"],
            lang,
            symbol=symbol,
            value=fmt_pct(value, 2),
            source=tr(MESSAGES["source.snapshot"], lang, date=_d(snap.as_of)),
        )
    ]
    others = sorted(
        p.key
        for p in snap.positions
        if p.instrument.market_symbol == symbol and p.instrument.asset_class in _NON_LINEAR
    )
    if others:
        parts.append(
            tr(MESSAGES["obs.weight_options"], lang, symbol=symbol, keys=", ".join(others))
        )
    return _Value(value, join_sentences(parts, lang))


def _since_start(ctx: _Ctx, symbol: str) -> pd.Series:
    s = _recent(ctx, symbol, "adj_close")
    start = ctx.thesis.start_date
    s = s[s.index >= pd.Timestamp(start)]
    if s.empty:
        raise _Unknown(
            tr(MESSAGES["unknown.no_prices"], ctx.lang, symbol=symbol, as_of=_d(ctx.as_of))
        )
    if (s.index[0] - pd.Timestamp(start)).days > ctx.p.max_start_gap_days:
        raise _Unknown(
            tr(
                MESSAGES["unknown.late_start"],
                ctx.lang,
                symbol=symbol,
                first=_d(s.index[0]),
                days=ctx.p.max_start_gap_days,
                start=_d(start),
            )
        )
    return s


def _relative(ctx: _Ctx, symbol: str, bench: str) -> _Value:
    s = _since_start(ctx, symbol)
    b = _since_start(ctx, bench)
    r_s = float(s.iloc[-1] / s.iloc[0] - 1.0)
    r_b = float(b.iloc[-1] / b.iloc[0] - 1.0)
    value = r_s - r_b
    text = tr(
        MESSAGES["obs.relative"],
        ctx.lang,
        symbol=symbol,
        r_s=fmt_pct(r_s, 2),
        benchmark=bench,
        r_b=fmt_pct(r_b, 2),
        start=_d(s.index[0]),
        end=_d(s.index[-1]),
        value=fmt_pct(value, 2),
    )
    return _Value(value, text)


__all__ = [
    "MESSAGES",
    "ThesisCheckParams",
    "check_thesis",
    "evaluate_condition",
    "held_symbols",
    "parse_comparator",
    "positions_without_thesis",
    "theses_due_for_review",
    "theses_without_position",
]
