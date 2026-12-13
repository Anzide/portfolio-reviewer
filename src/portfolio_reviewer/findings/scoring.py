"""Retrospective scoring of findings.

A finding that carries a ``VerificationSpec`` is a dated, falsifiable claim:
``metric(subject[, benchmark]) comparator threshold`` over ``horizon_days``
calendar days from ``start_date``. Once the horizon has passed, this module
decides from stored prices and events whether the claim held. The spec is
frozen at creation; nothing here looks at what happened after the due date
except to confirm that the price history is complete up to it.

Window
------
* The **base bar** is the first trading day on or after ``start_date``.
* The **end bar** is the last trading day on or before ``due_date``
  (``start_date + horizon_days``).
* Trading days are the dates the price series has bars for; there is no
  separate exchange calendar. To tell a holiday from a hole in the data:

  - the base bar must be at most ``max_start_gap_days`` after ``start_date``;
  - the end is complete only when the series has a bar on or after the due
    date (this proves the feed is current) and the end bar is at most
    ``max_end_gap_days`` before the due date (weekend plus a holiday), so a
    hole before the due date is never taken as the end of the window. A due
    date on a weekend or holiday therefore waits for the next trading day;
  - for the portfolio the dates all holdings share must meet the same two
    distance limits;
  - path measures (drawdown, volatility, price level) also require that no two
    consecutive bars are more than ``max_internal_gap_days`` apart, because
    prices are never forward-filled.

Metrics (all on ``adj_close`` unless stated)
--------------------------------------------
``total_return``
    ``P_end / P_base - 1``.
``relative_return``
    subject total return minus benchmark total return, each over its own
    window as defined above.
``max_drawdown``
    ``min_t (P_t / max_{s<=t} P_s - 1)`` over the window, base bar included as
    the first peak. A fraction <= 0; ``-0.2`` means a 20% fall from a peak.
``realized_vol``
    sample standard deviation (ddof = 1) of the simple daily returns between
    consecutive window bars, times sqrt(252). Needs at least
    ``min_vol_returns`` returns.
``price_level``
    uses ``close`` (split-adjusted, not dividend-adjusted), because a level is
    quoted in market prices and dividend back-adjustment would move the
    history after the claim was written. With ``lt``/``le`` the observed value
    is the lowest close in the window, with ``gt``/``ge`` the highest close; the
    claim holds when that close satisfies the comparator ("touched"). A split
    of the subject between ``start_date`` and ``as_of`` makes the outcome
    inconclusive, since stored closes no longer match the level in the claim.
``event_occurred``
    the number of stored events of ``event_type`` dated from ``start_date`` to
    the due date (calendar days) that apply to the subject and whose
    ``date_status`` is confirmed or occurred. ``event_type`` is an
    ``EventType`` value, optionally followed by ``:`` and a subtype prefix
    (``"sec_filing:8-K"``). Without comparator and threshold the claim holds
    when at least one such event exists; otherwise the count is compared.
    Events in the window with an estimated or tentative date are not counted;
    when counting them would change the result, the outcome is treated as
    missing data (waits, then inconclusive) instead of a guess.

Portfolio subject
-----------------
``PORTFOLIO`` is the portfolio frozen at the start date: the weights then
(signed exposure / net liquidation per market symbol), held as buy-and-hold
positions, so later trades never change the score. The weights are the
exposure weights of the run that wrote the finding, the ones its agents saw
(``facts["exposure"]``: options delta-adjusted onto their underlying, futures
at notional, broker cash and cash-like funds as cash); positions the run could
not evaluate are left out and named in the detail. A finding whose run kept no
exposure facts falls back to the snapshot's market-value weights, with options
and futures left out and named. Its value index is
``V_t = 1 + sum_i w_i * (P_i,t / P_i,base - 1)`` on the dates all priced
constituents share; the remainder ``1 - sum_i w_i`` is cash at zero return.
Constituents without usable prices whose absolute weights add up to at most
``max_missing_weight`` are treated as cash and named in the detail; above
that the outcome waits for data and then becomes inconclusive. A price level
is not defined for the portfolio. For ``event_occurred`` the portfolio's
symbols and market-wide events count.

Outcomes
--------
HIT when the condition is true, MISS when false, INCONCLUSIVE when the data or
the spec does not allow a judgment; the detail then says what was missing.
Data problems are retried for ``grace_days`` after the due date (the caller
may not have fetched prices yet) before they become inconclusive. Manual specs
are never scored here; the user marks them.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import pandas as pd
from pydantic import Field

from ..events.models import DateStatus, Event, EventType
from ..i18n import Text, fmt_num, fmt_pct, join_sentences, tr
from ..models import AssetClass, Model, PortfolioSnapshot
from .models import (
    PORTFOLIO_SUBJECT,
    Comparator,
    Finding,
    FindingOutcome,
    Metric,
    OutcomeResult,
    VerificationSpec,
)

if TYPE_CHECKING:  # the store imports findings.models; avoid a runtime cycle
    from ..store.db import Store

SCORER_VERSION = "scoring-1"
TRADING_DAYS_PER_YEAR = 252


class PriceLoader(Protocol):
    """Daily bars for ``symbol`` between ``start`` and ``end`` inclusive, shaped like
    ``Store.prices``: indexed by date, float columns ``close`` and ``adj_close``.
    An empty frame when nothing is stored. ``Store.prices`` satisfies it."""

    def __call__(self, symbol: str, start: date, end: date) -> pd.DataFrame: ...


class ScoringParams(Model):
    """Data-quality thresholds. All are calendar days unless stated."""

    max_start_gap_days: int = Field(default=4, ge=0)  # start_date -> base bar
    max_end_gap_days: int = Field(default=4, ge=0)  # end bar -> due date
    max_internal_gap_days: int = Field(default=5, ge=1)  # between consecutive bars
    min_vol_returns: int = Field(default=5, ge=2)  # daily returns for realized vol
    grace_days: int = Field(default=7, ge=0)  # wait this long after due for data
    max_missing_weight: float = Field(default=0.02, ge=0.0)  # portfolio: |w| treated as cash


class PortfolioWeights(Model):
    """The portfolio frozen at a date, for the PORTFOLIO subject."""

    as_of: date
    weights: dict[str, float]  # market symbol -> signed exposure / net liquidation
    # Instrument key -> market value / net liquidation for positions left out
    # (options and futures whose exposure needs a delta or a notional that is
    # not available: all of them in a snapshot, the unevaluated ones in facts).
    excluded: dict[str, float] = Field(default_factory=dict)


class AttemptStatus(StrEnum):
    SCORED = "scored"  # ``outcome`` is set (hit, miss or inconclusive)
    NOT_DUE = "not_due"  # the due date is after ``as_of``
    WAITING_FOR_DATA = "waiting_for_data"  # due, data incomplete, still inside the grace period
    MANUAL = "manual"  # metric is MANUAL: the user marks it
    NO_SPEC = "no_spec"  # the finding has no verification spec


class ScoreAttempt(Model):
    finding_id: str
    status: AttemptStatus
    outcome: FindingOutcome | None = None
    reason: str = ""  # why it was not scored (waiting for data), in the requested language


class ScoringReport(Model):
    """What ``score_due`` did."""

    as_of: date
    scored: list[FindingOutcome] = Field(default_factory=list)
    waiting_for_data: list[str] = Field(default_factory=list)  # finding ids
    manual: list[str] = Field(default_factory=list)  # finding ids left for the user
    errors: dict[str, str] = Field(default_factory=dict)  # finding id -> error message


# -- messages -----------------------------------------------------------------

MESSAGES: dict[str, Text] = {
    "result.hit": {"en": "hit", "zh": "应验"},
    "result.miss": {"en": "miss", "zh": "未应验"},
    "condition": {
        "en": "Condition: {name} {cmp} {threshold}; result: {result}.",
        "zh": "条件：{name} {cmp} {threshold}；结果：{result}。",
    },
    "name.total_return": {"en": "total return", "zh": "总回报"},
    "name.relative_return": {"en": "relative return", "zh": "相对回报"},
    "name.max_drawdown": {"en": "maximum drawdown", "zh": "最大回撤"},
    "name.realized_vol": {"en": "realized volatility", "zh": "实际波动率"},
    "name.price_low": {"en": "lowest close", "zh": "最低收盘价"},
    "name.price_high": {"en": "highest close", "zh": "最高收盘价"},
    "name.event_count": {"en": "event count", "zh": "事件数"},
    "subject.portfolio": {
        "en": "the portfolio (buy-and-hold from the {as_of} weights)",
        "zh": "组合（按 {as_of} 的权重买入持有）",
    },
    "obs.total_return": {
        "en": "{subject} total return {value} from {start} ({p0}) to {end} ({p1}).",
        "zh": "{subject} 从 {start}（{p0}）到 {end}（{p1}）的总回报为 {value}。",
    },
    "obs.relative_return": {
        "en": "{subject} returned {r_s} ({start} to {end}) and {benchmark} returned {r_b} "
        "({b_start} to {b_end}): relative return {value}.",
        "zh": "{subject} 回报 {r_s}（{start} 至 {end}），{benchmark} 回报 {r_b}"
        "（{b_start} 至 {b_end}），相对回报 {value}。",
    },
    "obs.max_drawdown": {
        "en": "{subject} maximum drawdown {value} between {start} and {end} "
        "(peak {peak_date}, trough {trough_date}).",
        "zh": "{start} 至 {end}，{subject} 最大回撤 {value}"
        "（高点 {peak_date}，低点 {trough_date}）。",
    },
    "obs.no_drawdown": {
        "en": "{subject} had no drawdown between {start} and {end}.",
        "zh": "{start} 至 {end}，{subject} 没有回撤。",
    },
    "obs.realized_vol": {
        "en": "{subject} realized volatility {value} (annualized from {n} daily returns, "
        "{start} to {end}).",
        "zh": "{start} 至 {end}，{subject} 实际波动率 {value}（由 {n} 个日收益年化）。",
    },
    "obs.price_low": {
        "en": "{subject} lowest close {value} on {date} between {start} and {end}.",
        "zh": "{start} 至 {end}，{subject} 最低收盘价 {value}（{date}）。",
    },
    "obs.price_high": {
        "en": "{subject} highest close {value} on {date} between {start} and {end}.",
        "zh": "{start} 至 {end}，{subject} 最高收盘价 {value}（{date}）。",
    },
    "obs.events": {
        "en": "{count} {event_type} event(s) for {subject} between {start} and {end}.",
        "zh": "{start} 至 {end}，{subject} 有 {count} 个 {event_type} 事件。",
    },
    "obs.events_first": {
        "en": "First: {date} {title}.",
        "zh": "第一个：{date} {title}。",
    },
    "obs.events_uncounted": {
        "en": "{count} more with an estimated or tentative date were not counted.",
        "zh": "另有 {count} 个日期为预估或暂定的事件未计入。",
    },
    "note.cash_share": {
        "en": "Cash and other unpriced remainder: {weight} of net liquidation, at zero return.",
        "zh": "现金及其他未计价部分占净清算价值 {weight}，按零回报计。",
    },
    "note.missing_as_cash": {
        "en": "Treated as cash because prices are missing: {symbols} ({weight} of net "
        "liquidation).",
        "zh": "以下持仓缺少价格，按现金处理：{symbols}（占净清算价值 {weight}）。",
    },
    "note.excluded": {
        "en": "Left out because their exposure needs a delta or a notional: {keys} "
        "({weight} of net liquidation by market value).",
        "zh": "以下持仓的敞口需要 delta 或名义金额，未计入："
        "{keys}（按市值占净清算价值 {weight}）。",
    },
    "problem.no_threshold": {
        "en": "The claim has no comparator or threshold, so it cannot be judged.",
        "zh": "该判断缺少比较方向或阈值，无法评判。",
    },
    "problem.bad_threshold": {
        "en": "The claim's threshold is not a finite number.",
        "zh": "该判断的阈值不是有效数字。",
    },
    "problem.no_benchmark": {
        "en": "A relative return needs a benchmark and the claim names none.",
        "zh": "相对回报需要基准，但该判断没有指定基准。",
    },
    "problem.no_prices": {
        "en": "No prices stored for {symbol} between {start} and {end}.",
        "zh": "{start} 至 {end} 没有 {symbol} 的价格数据。",
    },
    "problem.late_start": {
        "en": "Prices for {symbol} start on {first}, more than {days} days after the start "
        "date {start}.",
        "zh": "{symbol} 的价格从 {first} 才开始，比起始日 {start} 晚了 {days} 天以上。",
    },
    "problem.early_end": {
        "en": "Prices for {symbol} end on {last}; a close on or after the due date {due} is "
        "needed to confirm the window.",
        "zh": "{symbol} 的价格只到 {last}；需要到期日 {due} 当天或之后的收盘价才能确认窗口完整。",
    },
    "problem.end_gap": {
        "en": "The last price for {symbol} on or before the due date {due} is from {last}, "
        "more than {days} days earlier; the end of the window is missing.",
        "zh": "{symbol} 在到期日 {due} 当天或之前的最后价格是 {last}，相差超过 {days} 天，"
        "窗口末端缺少数据。",
    },
    "problem.portfolio_window": {
        "en": "The portfolio's holdings share trading days only from {first} to {last}, "
        "which does not cover {start} to {due}.",
        "zh": "组合各持仓的共同交易日只有 {first} 至 {last}，未覆盖 {start} 至 {due}。",
    },
    "problem.events_unconfirmed": {
        "en": "{count} {event_type} event(s) for {subject} between {start} and {end} have an "
        "estimated or tentative date, and whether they happened decides the claim.",
        "zh": "{start} 至 {end}，{subject} 有 {count} 个 {event_type} 事件的日期为预估或暂定，"
        "而它们是否发生决定判断结果。",
    },
    "problem.gap": {
        "en": "Prices for {symbol} have no bars between {a} and {b}, so path measures "
        "would be wrong.",
        "zh": "{symbol} 的价格在 {a} 和 {b} 之间缺失，路径类指标无法正确计算。",
    },
    "problem.too_few_returns": {
        "en": "Only {n} daily returns for {symbol} between {start} and {end}; at least {min} "
        "are needed.",
        "zh": "{start} 至 {end}，{symbol} 只有 {n} 个日收益，至少需要 {min} 个。",
    },
    "problem.no_weights": {
        "en": "No portfolio snapshot near the start date {start}, so the portfolio at the "
        "start is unknown.",
        "zh": "起始日 {start} 附近没有组合快照，无法确定当时的组合。",
    },
    "problem.empty_portfolio": {
        "en": "The portfolio at {as_of} held no position with a price series.",
        "zh": "{as_of} 的组合中没有带价格序列的持仓。",
    },
    "problem.missing_constituents": {
        "en": "Prices are missing for {symbols}, {weight} of net liquidation, above the "
        "{limit} that may be treated as cash.",
        "zh": "{symbols} 缺少价格，占净清算价值 {weight}，超过可按现金处理的上限 {limit}。",
    },
    "problem.no_common_dates": {
        "en": "The portfolio's holdings share no trading days between {start} and {end}.",
        "zh": "{start} 至 {end}，组合各持仓没有共同的交易日。",
    },
    "problem.portfolio_nonpositive": {
        "en": "The portfolio value index reached zero or below on {date}; the measure is "
        "not defined.",
        "zh": "组合价值指数在 {date} 降到零或以下，该指标无定义。",
    },
    "problem.price_level_portfolio": {
        "en": "A price level is not defined for the portfolio.",
        "zh": "组合没有价格水平这一概念。",
    },
    "problem.split": {
        "en": "{symbol} had a split on {date}; stored closes no longer match the level in "
        "the claim.",
        "zh": "{symbol} 在 {date} 拆股，存储的收盘价已与判断中的价位不一致。",
    },
    "problem.no_event_type": {
        "en": "The claim names no event type.",
        "zh": "该判断没有指定事件类型。",
    },
    "problem.unknown_event_type": {
        "en": "Unknown event type '{event_type}'.",
        "zh": "未知的事件类型“{event_type}”。",
    },
    "problem.portfolio_holdings_unknown": {
        "en": "No {event_type} event was found, and without a start snapshot the "
        "portfolio's holdings are unknown.",
        "zh": "没有找到 {event_type} 事件；由于缺少起始快照，无法确定组合当时的持仓。",
    },
    "observed_without_condition": {
        "en": "Observed value only; no condition could be applied.",
        "zh": "只有观测值，无法应用条件。",
    },
}

_CMP_TEXT = {Comparator.LT: "<", Comparator.LE: "<=", Comparator.GT: ">", Comparator.GE: ">="}
_COUNTED_STATUSES = (DateStatus.CONFIRMED, DateStatus.OCCURRED)


# -- public API ---------------------------------------------------------------


def is_due(finding: Finding, as_of: date) -> bool:
    """True when the finding has a spec whose due date is on or before ``as_of``."""
    due = finding.due_date
    return due is not None and due <= as_of


def compare(value: float, comparator: Comparator, threshold: float, rel_tol: float = 1e-9) -> bool:
    """``value comparator threshold``, with values within ``rel_tol`` (relative to
    ``max(1, |threshold|)``) treated as equal: ``le``/``ge`` then hold and
    ``lt``/``gt`` do not, so ``252 / 280 - 1 <= -0.10`` is true despite rounding."""
    tol = rel_tol * max(1.0, abs(threshold))
    equal = abs(value - threshold) <= tol
    match comparator:
        case Comparator.LT:
            return value < threshold and not equal
        case Comparator.LE:
            return value < threshold or equal
        case Comparator.GT:
            return value > threshold and not equal
        case Comparator.GE:
            return value > threshold or equal
    raise ValueError(f"unknown comparator {comparator!r}")


def weights_from_snapshot(snapshot: PortfolioSnapshot) -> PortfolioWeights | None:
    """Freeze a snapshot as weights per market symbol (``market_value_base / net
    liquidation``, signed). Cash positions are skipped; options and futures are
    listed in ``excluded`` because their market value is not their exposure.
    ``None`` when net liquidation is not positive."""
    nlv = snapshot.net_liquidation
    if not math.isfinite(nlv) or nlv <= 0:
        return None
    weights: dict[str, float] = {}
    excluded: dict[str, float] = {}
    for pos in snapshot.positions:
        inst = pos.instrument
        if inst.asset_class is AssetClass.CASH:
            continue
        w = pos.market_value_base / nlv
        if not math.isfinite(w):
            continue
        if inst.asset_class in (AssetClass.OPTION, AssetClass.FUTURE):
            excluded[inst.key] = excluded.get(inst.key, 0.0) + w
            continue
        sym = inst.market_symbol
        weights[sym] = weights.get(sym, 0.0) + w
    return PortfolioWeights(as_of=snapshot.as_of, weights=weights, excluded=excluded)


# Exposure methods whose weight is a real exposure; "cash" counts as cash, and
# "not_evaluated" / "invalid" lines are left out (as in the run's risk section).
_EXPOSURE_METHODS = ("market_value", "delta_adjusted", "futures_notional")


def weights_from_facts(facts: Mapping[str, Any]) -> PortfolioWeights | None:
    """Freeze a run's exposure section (``facts["exposure"]``) as weights per
    market symbol: the signed exposure weights the run's agents saw. Lines the
    run could not evaluate go to ``excluded`` at market value / net liquidation.
    ``None`` when the run has no usable exposure section."""
    exposure = facts.get("exposure")
    if not isinstance(exposure, Mapping):
        return None
    try:
        as_of = date.fromisoformat(str(exposure["as_of"]))
    except (KeyError, ValueError):
        return None
    nlv = exposure.get("net_liquidation")
    weights: dict[str, float] = {}
    excluded: dict[str, float] = {}
    for line in exposure.get("positions") or []:
        method = line.get("method")
        weight = line.get("weight")
        if method in _EXPOSURE_METHODS:
            if isinstance(weight, int | float) and math.isfinite(weight):
                sym = str(line.get("market_symbol", "")).upper()
                weights[sym] = weights.get(sym, 0.0) + float(weight)
        elif method in ("not_evaluated", "invalid"):
            mv = line.get("market_value_base")
            if isinstance(mv, int | float) and isinstance(nlv, int | float) and nlv > 0:
                key = str(line.get("key", ""))
                excluded[key] = excluded.get(key, 0.0) + float(mv) / float(nlv)
    weights = {k: v for k, v in weights.items() if k and v != 0}
    if not weights:
        return None
    return PortfolioWeights(as_of=as_of, weights=weights, excluded=excluded)


def evaluate_finding(
    finding: Finding,
    price_loader: PriceLoader,
    events: Sequence[Event],
    as_of: date,
    portfolio_weights_at_start: PortfolioWeights | Mapping[str, float] | None = None,
    *,
    scored_at: datetime | None = None,
    lang: str = "en",
    params: ScoringParams | None = None,
) -> ScoreAttempt:
    """Like ``score_finding`` but says why nothing was scored.

    ``as_of`` is the last date whose closing prices are final. ``events`` should
    cover ``start_date`` to ``as_of`` for the subject (splits after the window
    matter for price levels). ``scored_at`` defaults to midnight UTC of
    ``as_of`` so the function stays free of the clock."""
    p = params or ScoringParams()
    spec = finding.verification
    if spec is None:
        return ScoreAttempt(finding_id=finding.id, status=AttemptStatus.NO_SPEC)
    if spec.metric is Metric.MANUAL:
        return ScoreAttempt(finding_id=finding.id, status=AttemptStatus.MANUAL)
    due = spec.due_date
    if as_of < due:
        return ScoreAttempt(finding_id=finding.id, status=AttemptStatus.NOT_DUE)

    when = scored_at or datetime.combine(as_of, time(0), tzinfo=UTC)
    ctx = _Context(spec=spec, as_of=as_of, lang=lang, p=p, loader=price_loader)
    weights = _normalize_weights(portfolio_weights_at_start, spec.start_date)

    def outcome(result: OutcomeResult, value: float | None, detail: str) -> ScoreAttempt:
        return ScoreAttempt(
            finding_id=finding.id,
            status=AttemptStatus.SCORED,
            outcome=FindingOutcome(
                finding_id=finding.id,
                scored_at=when,
                result=result,
                observed_value=value if value is not None and math.isfinite(value) else None,
                detail=detail,
                scored_by="rules",
                scorer_version=SCORER_VERSION,
            ),
        )

    try:
        obs = _observe(ctx, events, weights)
    except _DataProblem as exc:
        text = tr(MESSAGES[exc.key], lang, **exc.params)
        if (as_of - due).days < p.grace_days:
            return ScoreAttempt(
                finding_id=finding.id, status=AttemptStatus.WAITING_FOR_DATA, reason=text
            )
        return outcome(OutcomeResult.INCONCLUSIVE, None, text)
    except _SpecProblem as exc:
        return outcome(OutcomeResult.INCONCLUSIVE, None, tr(MESSAGES[exc.key], lang, **exc.params))

    comparator, threshold = spec.comparator, spec.threshold
    if spec.metric is Metric.EVENT_OCCURRED and comparator is None and threshold is None:
        comparator, threshold = Comparator.GE, 1.0
    parts = [obs.text, *obs.notes]
    if comparator is None or threshold is None:
        parts += [
            tr(MESSAGES["problem.no_threshold"], lang),
            tr(MESSAGES["observed_without_condition"], lang),
        ]
        return outcome(OutcomeResult.INCONCLUSIVE, obs.value, join_sentences(parts, lang))
    if not math.isfinite(threshold):
        parts.append(tr(MESSAGES["problem.bad_threshold"], lang))
        return outcome(OutcomeResult.INCONCLUSIVE, obs.value, join_sentences(parts, lang))

    held = compare(obs.value, comparator, threshold)
    result = OutcomeResult.HIT if held else OutcomeResult.MISS
    parts.append(
        tr(
            MESSAGES["condition"],
            lang,
            name=tr(MESSAGES[obs.name_key], lang),
            cmp=_CMP_TEXT[comparator],
            threshold=_fmt_value(spec.metric, threshold),
            result=tr(MESSAGES[f"result.{result.value}"], lang),
        )
    )
    return outcome(result, obs.value, join_sentences(parts, lang))


def score_finding(
    finding: Finding,
    price_loader: PriceLoader,
    events: Sequence[Event],
    as_of: date,
    portfolio_weights_at_start: PortfolioWeights | Mapping[str, float] | None = None,
    *,
    scored_at: datetime | None = None,
    lang: str = "en",
    params: ScoringParams | None = None,
) -> FindingOutcome | None:
    """Score one finding as of ``as_of``.

    Returns ``None`` when there is nothing to score yet: no spec, a manual spec
    (left for the user), not yet due, or due but still waiting for data inside
    the grace period. Otherwise a HIT / MISS / INCONCLUSIVE outcome whose
    ``detail`` states the numbers used. See the module docstring for the exact
    metric definitions and data rules."""
    return evaluate_finding(
        finding,
        price_loader,
        events,
        as_of,
        portfolio_weights_at_start,
        scored_at=scored_at,
        lang=lang,
        params=params,
    ).outcome


def score_due(
    store: Store,
    price_loader: PriceLoader,
    as_of: date,
    *,
    now: datetime | None = None,
    lang: str = "en",
    params: ScoringParams | None = None,
    max_snapshot_age_days: int = 7,
) -> ScoringReport:
    """Score every finding that is due on or before ``as_of`` and has no outcome
    yet, and save the outcomes. ``as_of`` must be a date whose closes are final.

    Events come from the store (subject's events from ``start_date`` to
    ``as_of``). For the PORTFOLIO subject the weights are the exposure weights
    in the facts of the finding's run; without them, the latest snapshot on or
    before ``start_date`` of the run's account. Either must be dated at most
    ``max_snapshot_age_days`` before the start date. A failure while scoring
    one finding is recorded in ``errors`` and does not stop the others."""
    scored_at = now or datetime.now(UTC)
    report = ScoringReport(as_of=as_of)
    for finding in store.findings(due_on_or_before=as_of, unscored_only=True):
        spec = finding.verification
        if spec is None:
            continue
        try:
            events = _events_for(store, spec, as_of)
            weights = (
                _weights_for(store, finding, spec, max_snapshot_age_days)
                if spec.subject.upper() == PORTFOLIO_SUBJECT
                else None
            )
            attempt = evaluate_finding(
                finding,
                price_loader,
                events,
                as_of,
                weights,
                scored_at=scored_at,
                lang=lang,
                params=params,
            )
        except Exception as exc:  # one bad finding must not stop the scoring run
            report.errors[finding.id] = f"{type(exc).__name__}: {exc}"
            continue
        if attempt.status is AttemptStatus.SCORED and attempt.outcome is not None:
            store.save_outcome(attempt.outcome)
            report.scored.append(attempt.outcome)
        elif attempt.status is AttemptStatus.WAITING_FOR_DATA:
            report.waiting_for_data.append(finding.id)
        elif attempt.status is AttemptStatus.MANUAL:
            report.manual.append(finding.id)
    return report


# -- price helpers (shared with thesis checks) --------------------------------


def clean_series(frame: pd.DataFrame | None, column: str) -> pd.Series:
    """One column of a price frame as a float series on a tz-naive, sorted,
    duplicate-free ``DatetimeIndex``. Missing, non-finite and non-positive
    values are dropped (never filled)."""
    if frame is None or len(frame) == 0 or column not in frame.columns:
        return pd.Series(dtype="float64", index=pd.DatetimeIndex([]))
    if isinstance(frame.index, pd.DatetimeIndex):
        index = frame.index
    elif "date" in frame.columns:
        index = pd.DatetimeIndex(pd.to_datetime(frame["date"]))
    else:
        index = pd.DatetimeIndex(pd.to_datetime(list(frame.index)))
    if index.tz is not None:
        index = index.tz_localize(None)
    values = pd.to_numeric(pd.Series(frame[column].to_numpy(), index=index), errors="coerce")
    values = values.astype("float64")
    values = values[np.isfinite(values.to_numpy()) & (values.to_numpy() > 0)]
    values = values[~values.index.duplicated(keep="last")].sort_index()
    values.index = values.index.normalize()
    return values


def max_drawdown(values: pd.Series) -> tuple[float, pd.Timestamp | None, pd.Timestamp | None]:
    """(drawdown, peak date, trough date) of a positive series; the first value is
    the first peak. ``(0.0, None, None)`` when the series never falls."""
    if values.empty:
        return 0.0, None, None
    running_peak = values.cummax()
    dd = values / running_peak - 1.0
    trough = dd.idxmin()
    worst = float(dd.loc[trough])
    if worst >= 0.0:
        return 0.0, None, None
    peak = values.loc[:trough].idxmax()
    return worst, peak, trough


def realized_vol(values: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Annualized sample (ddof=1) volatility of simple returns between consecutive values."""
    rets = values.pct_change().dropna()
    return float(rets.std(ddof=1) * math.sqrt(periods_per_year))


def largest_gap(index: pd.DatetimeIndex) -> tuple[pd.Timestamp, pd.Timestamp, int] | None:
    """The widest calendar gap between consecutive dates, or ``None`` with < 2 dates."""
    if len(index) < 2:
        return None
    days = np.diff(index.values).astype("timedelta64[D]").astype(int)
    i = int(np.argmax(days))
    return index[i], index[i + 1], int(days[i])


# -- internals ----------------------------------------------------------------


class _DataProblem(Exception):
    """Data missing or incomplete: retried during the grace period."""

    def __init__(self, key: str, **params: Any):
        super().__init__(key)
        self.key, self.params = key, params


class _SpecProblem(Exception):
    """The spec cannot be judged as written: inconclusive at once."""

    def __init__(self, key: str, **params: Any):
        super().__init__(key)
        self.key, self.params = key, params


@dataclass
class _Context:
    spec: VerificationSpec
    as_of: date
    lang: str
    p: ScoringParams
    loader: PriceLoader


@dataclass
class _Observation:
    value: float
    text: str
    name_key: str
    notes: list[str] = field(default_factory=list)


@dataclass
class _Subject:
    label: str
    values: pd.Series  # base bar .. end bar
    symbol_for_messages: str
    notes: list[str] = field(default_factory=list)


def _d(ts: pd.Timestamp | date) -> str:
    return (ts.date() if isinstance(ts, pd.Timestamp) else ts).isoformat()


def _fmt_value(metric: Metric, value: float) -> str:
    if metric is Metric.PRICE_LEVEL:
        return fmt_num(value, 2)
    if metric is Metric.EVENT_OCCURRED:
        return f"{value:g}"
    return fmt_pct(value, 2)


def _normalize_weights(
    raw: PortfolioWeights | Mapping[str, float] | None, start: date
) -> PortfolioWeights | None:
    if raw is None:
        return None
    if isinstance(raw, PortfolioWeights):
        return raw
    return PortfolioWeights(
        as_of=start, weights={k.upper(): float(v) for k, v in raw.items()}, excluded={}
    )


def _window(ctx: _Context, symbol: str, column: str = "adj_close") -> pd.Series:
    """The window of ``symbol`` (base bar .. end bar) or a ``_DataProblem``."""
    spec, p = ctx.spec, ctx.p
    start, due = spec.start_date, spec.due_date
    series = clean_series(ctx.loader(symbol, start, ctx.as_of), column)
    ts_start, ts_due = pd.Timestamp(start), pd.Timestamp(due)
    window = series[(series.index >= ts_start) & (series.index <= ts_due)]
    if window.empty:
        raise _DataProblem("problem.no_prices", symbol=symbol, start=_d(start), end=_d(due))
    base, end = window.index[0], window.index[-1]
    if (base - ts_start).days > p.max_start_gap_days:
        raise _DataProblem(
            "problem.late_start",
            symbol=symbol,
            first=_d(base),
            days=p.max_start_gap_days,
            start=_d(start),
        )
    # Without an exchange calendar, only a bar on or after the due date proves
    # that the feed is current and that no trading day before it is missing.
    if not bool((series.index >= ts_due).any()):
        raise _DataProblem("problem.early_end", symbol=symbol, last=_d(end), due=_d(due))
    if (ts_due - end).days > p.max_end_gap_days:
        raise _DataProblem(
            "problem.end_gap", symbol=symbol, last=_d(end), due=_d(due), days=p.max_end_gap_days
        )
    return window


def _check_gaps(ctx: _Context, subject: _Subject) -> None:
    gap = largest_gap(pd.DatetimeIndex(subject.values.index))
    if gap is not None and gap[2] > ctx.p.max_internal_gap_days:
        raise _DataProblem(
            "problem.gap", symbol=subject.symbol_for_messages, a=_d(gap[0]), b=_d(gap[1])
        )


def _symbol_subject(ctx: _Context, symbol: str, column: str = "adj_close") -> _Subject:
    return _Subject(label=symbol, values=_window(ctx, symbol, column), symbol_for_messages=symbol)


def _portfolio_subject(ctx: _Context, weights: PortfolioWeights | None) -> _Subject:
    spec, lang, p = ctx.spec, ctx.lang, ctx.p
    if weights is None:
        raise _SpecProblem("problem.no_weights", start=_d(spec.start_date))
    w = {k.upper(): v for k, v in weights.weights.items() if v != 0.0 and math.isfinite(v)}
    if not w:
        raise _SpecProblem("problem.empty_portfolio", as_of=_d(weights.as_of))
    present: dict[str, pd.Series] = {}
    missing: dict[str, float] = {}
    for sym in sorted(w):
        try:
            present[sym] = _window(ctx, sym)
        except _DataProblem:
            missing[sym] = w[sym]
    missing_weight = sum(abs(v) for v in missing.values())
    names = ", ".join(sorted(missing))
    if missing_weight > p.max_missing_weight + 1e-12 or not present:
        raise _DataProblem(
            "problem.missing_constituents",
            symbols=names or "-",
            weight=fmt_pct(missing_weight),
            limit=fmt_pct(p.max_missing_weight),
        )
    frame = pd.concat(present, axis=1, join="inner").sort_index()
    if frame.empty:
        raise _DataProblem(
            "problem.no_common_dates", start=_d(spec.start_date), end=_d(spec.due_date)
        )
    first, last = frame.index[0], frame.index[-1]
    if (first - pd.Timestamp(spec.start_date)).days > p.max_start_gap_days or (
        pd.Timestamp(spec.due_date) - last
    ).days > p.max_end_gap_days:
        raise _DataProblem(
            "problem.portfolio_window",
            first=_d(first),
            last=_d(last),
            start=_d(spec.start_date),
            due=_d(spec.due_date),
        )
    vec = pd.Series({sym: w[sym] for sym in frame.columns})
    value = 1.0 + (frame / frame.iloc[0] - 1.0).mul(vec, axis=1).sum(axis=1)
    nonpos = value[value <= 0]
    if not nonpos.empty:
        raise _SpecProblem("problem.portfolio_nonpositive", date=_d(nonpos.index[0]))

    notes = []
    priced_weight = float(vec.sum())
    cash = 1.0 - priced_weight
    if abs(cash) > 1e-9:
        notes.append(tr(MESSAGES["note.cash_share"], lang, weight=fmt_pct(cash)))
    if missing:
        notes.append(
            tr(
                MESSAGES["note.missing_as_cash"],
                lang,
                symbols=names,
                weight=fmt_pct(missing_weight),
            )
        )
    if weights.excluded:
        notes.append(
            tr(
                MESSAGES["note.excluded"],
                lang,
                keys=", ".join(sorted(weights.excluded)),
                weight=fmt_pct(sum(abs(v) for v in weights.excluded.values())),
            )
        )
    label = tr(MESSAGES["subject.portfolio"], lang, as_of=_d(weights.as_of))
    return _Subject(label=label, values=value, symbol_for_messages=PORTFOLIO_SUBJECT, notes=notes)


def _observe(
    ctx: _Context, events: Sequence[Event], weights: PortfolioWeights | None
) -> _Observation:
    spec, lang = ctx.spec, ctx.lang
    subject_sym = spec.subject.upper()
    is_portfolio = subject_sym == PORTFOLIO_SUBJECT

    if spec.metric is Metric.EVENT_OCCURRED:
        return _observe_events(ctx, events, weights, subject_sym, is_portfolio)

    if spec.metric is Metric.PRICE_LEVEL:
        if is_portfolio:
            raise _SpecProblem("problem.price_level_portfolio")
        if spec.comparator is None or spec.threshold is None:
            raise _SpecProblem("problem.no_threshold")
        for e in events:
            if (
                e.type is EventType.SPLIT
                and e.applies_to({subject_sym})
                and spec.start_date <= e.date <= ctx.as_of
            ):
                raise _SpecProblem("problem.split", symbol=subject_sym, date=_d(e.date))
        subject = _symbol_subject(ctx, subject_sym, column="close")
        _check_gaps(ctx, subject)
        vals = subject.values
        low = spec.comparator in (Comparator.LT, Comparator.LE)
        at = vals.idxmin() if low else vals.idxmax()
        key = "price_low" if low else "price_high"
        text = tr(
            MESSAGES[f"obs.{key}"],
            lang,
            subject=subject.label,
            value=fmt_num(float(vals.loc[at]), 2),
            date=_d(at),
            start=_d(vals.index[0]),
            end=_d(vals.index[-1]),
        )
        return _Observation(float(vals.loc[at]), text, f"name.{key}")

    subject = (
        _portfolio_subject(ctx, weights) if is_portfolio else _symbol_subject(ctx, subject_sym)
    )
    vals = subject.values
    start_s, end_s = _d(vals.index[0]), _d(vals.index[-1])

    if spec.metric in (Metric.TOTAL_RETURN, Metric.RELATIVE_RETURN):
        r_s = float(vals.iloc[-1] / vals.iloc[0] - 1.0)
        if spec.metric is Metric.TOTAL_RETURN:
            text = tr(
                MESSAGES["obs.total_return"],
                lang,
                subject=subject.label,
                value=fmt_pct(r_s, 2),
                start=start_s,
                end=end_s,
                p0=fmt_num(float(vals.iloc[0]), 4 if is_portfolio else 2),
                p1=fmt_num(float(vals.iloc[-1]), 4 if is_portfolio else 2),
            )
            return _Observation(r_s, text, "name.total_return", subject.notes)
        if not spec.benchmark:
            raise _SpecProblem("problem.no_benchmark")
        bench_sym = spec.benchmark.upper()
        bench = _window(ctx, bench_sym)
        r_b = float(bench.iloc[-1] / bench.iloc[0] - 1.0)
        rel = r_s - r_b
        text = tr(
            MESSAGES["obs.relative_return"],
            lang,
            subject=subject.label,
            r_s=fmt_pct(r_s, 2),
            start=start_s,
            end=end_s,
            benchmark=bench_sym,
            r_b=fmt_pct(r_b, 2),
            b_start=_d(bench.index[0]),
            b_end=_d(bench.index[-1]),
            value=fmt_pct(rel, 2),
        )
        return _Observation(rel, text, "name.relative_return", subject.notes)

    _check_gaps(ctx, subject)
    if spec.metric is Metric.MAX_DRAWDOWN:
        dd, peak, trough = max_drawdown(vals)
        if peak is None or trough is None:
            text = tr(
                MESSAGES["obs.no_drawdown"], lang, subject=subject.label, start=start_s, end=end_s
            )
        else:
            text = tr(
                MESSAGES["obs.max_drawdown"],
                lang,
                subject=subject.label,
                value=fmt_pct(dd, 2),
                start=start_s,
                end=end_s,
                peak_date=_d(peak),
                trough_date=_d(trough),
            )
        return _Observation(dd, text, "name.max_drawdown", subject.notes)

    if spec.metric is Metric.REALIZED_VOL:
        n = len(vals) - 1
        if n < ctx.p.min_vol_returns:
            raise _DataProblem(
                "problem.too_few_returns",
                n=n,
                symbol=subject.symbol_for_messages,
                start=start_s,
                end=end_s,
                min=ctx.p.min_vol_returns,
            )
        vol = realized_vol(vals)
        text = tr(
            MESSAGES["obs.realized_vol"],
            lang,
            subject=subject.label,
            value=fmt_pct(vol, 2),
            n=n,
            start=start_s,
            end=end_s,
        )
        return _Observation(vol, text, "name.realized_vol", subject.notes)

    raise ValueError(f"unsupported metric {spec.metric!r}")  # pragma: no cover - enum is closed


def _parse_event_type(raw: str) -> tuple[EventType, str | None]:
    type_part, _, subtype = raw.partition(":")
    return EventType(type_part.strip().lower()), (subtype.strip() or None)


def _observe_events(
    ctx: _Context,
    events: Sequence[Event],
    weights: PortfolioWeights | None,
    subject_sym: str,
    is_portfolio: bool,
) -> _Observation:
    spec, lang = ctx.spec, ctx.lang
    if not spec.event_type:
        raise _SpecProblem("problem.no_event_type")
    try:
        etype, sub_prefix = _parse_event_type(spec.event_type)
    except ValueError:
        raise _SpecProblem("problem.unknown_event_type", event_type=spec.event_type) from None

    if is_portfolio:
        symbols = {s.upper() for s in weights.weights} if weights else set()

        def applies(e: Event) -> bool:
            return e.is_market_wide or e.applies_to(symbols)
    else:

        def applies(e: Event) -> bool:
            return e.applies_to({subject_sym})

    def matches(e: Event) -> bool:
        if e.type is not etype or not (spec.start_date <= e.date <= spec.due_date):
            return False
        if sub_prefix and not (e.subtype or "").upper().startswith(sub_prefix.upper()):
            return False
        return applies(e)

    candidates = sorted({e.id: e for e in events if matches(e)}.values(), key=lambda e: e.date)
    counted = [e for e in candidates if e.date_status in _COUNTED_STATUSES]
    uncounted = len(candidates) - len(counted)
    if is_portfolio and weights is None and not counted:
        raise _SpecProblem("problem.portfolio_holdings_unknown", event_type=spec.event_type)

    label = (
        tr(MESSAGES["subject.portfolio"], lang, as_of=_d(weights.as_of))
        if is_portfolio and weights is not None
        else ("PORTFOLIO" if is_portfolio else subject_sym)
    )
    comparator, threshold = spec.comparator, spec.threshold
    if comparator is None and threshold is None:
        comparator, threshold = Comparator.GE, 1.0
    if (
        uncounted
        and comparator is not None
        and threshold is not None
        and math.isfinite(threshold)
        and compare(float(len(counted)), comparator, threshold)
        != compare(float(len(candidates)), comparator, threshold)
    ):
        # An estimated date inside the window may be an event that happened but
        # was not updated yet; counting it or not changes the result.
        raise _DataProblem(
            "problem.events_unconfirmed",
            count=uncounted,
            event_type=spec.event_type,
            subject=label,
            start=_d(spec.start_date),
            end=_d(spec.due_date),
        )
    parts = [
        tr(
            MESSAGES["obs.events"],
            lang,
            count=len(counted),
            event_type=spec.event_type,
            subject=label,
            start=_d(spec.start_date),
            end=_d(spec.due_date),
        )
    ]
    if counted:
        parts.append(
            tr(MESSAGES["obs.events_first"], lang, date=_d(counted[0].date), title=counted[0].title)
        )
    if uncounted:
        parts.append(tr(MESSAGES["obs.events_uncounted"], lang, count=uncounted))
    return _Observation(float(len(counted)), join_sentences(parts, lang), "name.event_count")


def _events_for(store: Store, spec: VerificationSpec, as_of: date) -> list[Event]:
    subject = spec.subject.upper()
    symbols = None if subject == PORTFOLIO_SUBJECT else [subject]
    return store.events(symbols=symbols, start=spec.start_date, end=as_of)


def _weights_for(
    store: Store, finding: Finding, spec: VerificationSpec, max_age_days: int
) -> PortfolioWeights | None:
    max_age = timedelta(days=max_age_days)
    facts = store.facts(finding.run_id)
    frozen = weights_from_facts(facts) if facts else None
    if frozen is not None and timedelta(0) <= spec.start_date - frozen.as_of <= max_age:
        return frozen
    run = store.get_run(finding.run_id)
    account_id = run.account_id if run is not None else None
    snapshot = store.snapshot_on(spec.start_date, account_id)
    if snapshot is None or spec.start_date - snapshot.as_of > max_age:
        return None
    return weights_from_snapshot(snapshot)


__all__ = [
    "MESSAGES",
    "SCORER_VERSION",
    "AttemptStatus",
    "PortfolioWeights",
    "PriceLoader",
    "ScoreAttempt",
    "ScoringParams",
    "ScoringReport",
    "clean_series",
    "compare",
    "evaluate_finding",
    "is_due",
    "largest_gap",
    "max_drawdown",
    "realized_vol",
    "score_due",
    "score_finding",
    "weights_from_facts",
    "weights_from_snapshot",
]
