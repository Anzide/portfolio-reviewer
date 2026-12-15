"""Market-implied stress signals from free sources.

=========================  ==================================================  ===============
source id                  what / where                                        access
=========================  ==================================================  ===============
``stress_fred``            credit spreads (ICE BofA HY / IG / CCC OAS, Moody's  keyless CSV, or
                           Baa - 10y), VIX, 10y - 2y curve, St. Louis Fed and   the FRED API
                           Chicago Fed financial-stress indices, from FRED      with a user key
``stress_cboe``            CBOE SKEW index history CSV                          keyless
``stress_short_interest``  FINRA consolidated short interest per held symbol    keyless API
                           (twice a month)
=========================  ==================================================  ===============

Every observation is stored as one ``STRESS_SIGNAL`` event keyed
``stress:{series}:{date}`` (``models.py``). Alerts are not separate rows: an
observation whose state differs from the last alerted state carries
``payload["alert"]`` (``"escalation"`` or ``"easing"``) and a raised severity.

Alert rule
----------
Each reading gets a state, ``normal`` / ``elevated`` / ``extreme`` (or
``unknown`` when there is not enough history to judge). Replaying the fetched
history from ``replay_days`` before the query window:

* the first known state is the baseline and raises nothing;
* a reading whose state differs from the last alerted state raises an alert,
  but only when at least ``cooldown_trading_days`` (default 5) trading days
  have passed since the previous alert; otherwise it waits, and the next
  reading after the cooldown that still differs raises it;
* weekly series count one weekly observation as a full cooldown.

Severity (fixed table): escalation into ``extreme`` = high, escalation into
``elevated`` = medium, easing = low, any reading without an alert = info.

Thresholds are judgment calls, not standards; all are constructor parameters:

=================  ==========================  =========================================
series             method                      elevated / extreme
=================  ==========================  =========================================
ICE BofA OAS (3)   percentile rank, 3 years    90th / 98th (ICE keeps 3 years on FRED)
BAA10Y             percentile rank, 20 years   90th / 98th
VIXCLS, SKEW       percentile rank, 10 years   90th / 98th
STLFSI4, NFCI      level (0 = average stress,  >= 0 / >= 1
                   units are standard devs)
T10Y2Y             level, lower is worse        < 0 (inverted)
short interest     days to cover; change vs    >= 5 days or >= +25% / >= 10 days
                   the previous report
=================  ==========================  =========================================

Short interest is read as a sign of stress at the issuer: bets against an
operating company or a sector. For funds that have no such issuer it is not:
cash-like funds (Treasury bills, money market), commodity and crypto trusts,
bond and other non-equity funds, and broad index funds are shorted as hedges
and through ETF creation / redemption. Their readings are still stored, at
info severity with no state and no alert (``payload["issuer_signal"] = False``,
``payload["not_issuer_signal"]`` says why), so a jump in a T-bill fund never
raises an alert. The classification comes from ``EventQuery.info`` (asset
class, quote type, fund category), else the built-in table of
``marketdata.classify``; a symbol with no classification is judged.

Percentile rank = share of readings in the window that are at or below the
current one (the current reading included). A percentile needs at least
``min_window_obs`` readings; with fewer the state is ``unknown`` and the
payload says why (``not_evaluated``).

Licences: the ICE BofA spreads, Moody's Baa spread and Cboe VIX are copyrighted
series that FRED republishes with permission; they are marked
``internal_use_only`` and cite their owner. Nothing here is ever redistributed
or bundled, only stored in the user's own database. FRED's terms prefer the
keyed API over scraping the graph CSV, so the API is used whenever the user
configured a FRED key; the UI must then show ``FRED_API_NOTICE``.

Not covered: single-name option skew needs Yahoo option chains
(terms-restricted), FINRA Reg SHO daily short *volume* is noisy market-maker
flow rather than short interest, and TRACE bond aggregates need a per-user
FINRA account. None of them is fetched.
"""

from __future__ import annotations

import csv
import io
import math
import zipfile
import zlib
from abc import ABC, abstractmethod
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from ..i18n import Text, fmt_pct, tr
from ..marketdata.base import ProviderError, SecurityInfo
from ..marketdata.classify import override_for
from ..marketdata.fred import (
    FRED_CSV_URL,
    FRED_HOST,
    FRED_POLICY,
    FRED_USER_AGENT,
    parse_fred_csv,
)
from ..models import Model
from ..net import HostPolicy, Http, HttpError, redact
from .base import EventQuery, SourceError
from .distributions import us_market_holidays
from .models import DateStatus, Event, EventSeverity, EventType, Licence, TimeOfDay

if TYPE_CHECKING:  # the store imports ``events.models``; avoid the cycle at runtime
    from ..store.db import Store

SOURCE_FRED = "stress_fred"
SOURCE_CBOE = "stress_cboe"
SOURCE_SHORT_INTEREST = "stress_short_interest"

FRED_API_HOST = "api.stlouisfed.org"
FRED_API_URL = f"https://{FRED_API_HOST}/fred/series/observations"
FRED_SERIES_PAGE = "https://fred.stlouisfed.org/series/{series}"
# Required verbatim by the FRED API terms whenever the API (user key) is used.
FRED_API_NOTICE = (
    "This product uses the FRED® API but is not endorsed or certified by the "
    "Federal Reserve Bank of St. Louis."
)
CBOE_HOST = "cdn.cboe.com"
CBOE_CSV_URL = f"https://{CBOE_HOST}/api/global/us_indices/daily_prices/{{index}}_History.csv"
CBOE_INDEX_PAGE = "https://www.cboe.com/us/indices/dashboard/{index}/"
FINRA_HOST = "api.finra.org"
FINRA_SHORT_INTEREST_URL = (
    f"https://{FINRA_HOST}/data/group/otcMarket/name/consolidatedShortInterest"
)
FINRA_PAGE = "https://www.finra.org/finra-data/browse-catalog/equity-short-interest"
FINRA_PUBLICATION_LAG_BUSINESS_DAYS = 7  # "provided for publication on the 7th business day"
FINRA_RECORD_LIMIT = 5000  # ``record-max-limit`` of the FINRA API

COOLDOWN_TRADING_DAYS = 5
REPLAY_DAYS = 365

HOST_POLICIES: dict[str, HostPolicy] = {
    # The API answered quickly to a plain library agent; the same agent as the
    # graph CSV is used because fredgraph stalls on custom agents.
    FRED_API_HOST: HostPolicy(
        min_interval_s=0.6, max_per_minute=100, user_agent=FRED_USER_AGENT, timeout_s=30.0
    ),
    "cboe.com": HostPolicy(min_interval_s=1.0, max_per_minute=20, timeout_s=30.0),
    # FINRA allows 1,200 synchronous requests a minute per IP; stay far below.
    FINRA_HOST: HostPolicy(min_interval_s=0.5, max_per_minute=60, timeout_s=30.0),
}


class StressState(StrEnum):
    UNKNOWN = "unknown"  # not enough history / data to judge
    NORMAL = "normal"
    ELEVATED = "elevated"
    EXTREME = "extreme"

    @property
    def rank(self) -> int:
        return {"unknown": -1, "normal": 0, "elevated": 1, "extreme": 2}[self.value]


AlertKind = Literal["escalation", "easing"]

MESSAGES: dict[str, Text] = {
    "state.normal": {"en": "normal", "zh": "正常"},
    "state.elevated": {"en": "elevated", "zh": "偏高"},
    "state.extreme": {"en": "extreme", "zh": "极高"},
    "state.unknown": {"en": "unknown", "zh": "无法判断"},
    "state.inverted": {"en": "inverted", "zh": "倒挂"},
    "title.percentile": {
        "en": "{label}: {value} (percentile {pct} over {years} years)",
        "zh": "{label}：{value}（过去 {years} 年百分位 {pct}）",
    },
    "title.level": {"en": "{label}: {value} ({state})", "zh": "{label}：{value}（{state}）"},
    "title.unknown": {
        "en": "{label}: {value} (not enough history to judge)",
        "zh": "{label}：{value}（历史数据不足，无法判断）",
    },
    "title.escalation": {
        "en": "{label} moved into the {state} range: {value}",
        "zh": "{label} 进入{state}区间：{value}",
    },
    "title.easing": {
        "en": "{label} eased back to the {state} range: {value}",
        "zh": "{label} 回落到{state}区间：{value}",
    },
    "si.label": {"en": "{symbol} short interest", "zh": "{symbol} 空头持仓"},
    "title.not_issuer": {
        "en": "{label}: {value} (a fund: short interest here is not an issuer stress signal)",
        "zh": "{label}：{value}（基金：这里的空头持仓不代表发行人承压）",
    },
    "si.value": {
        "en": "{shares} shares, {dtc} days to cover, {change} vs the previous report",
        "zh": "{shares} 股，回补天数 {dtc}，较上期 {change}",
    },
    "not_evaluated.history": {
        "en": "only {count} readings in the {years}-year window; {needed} are needed",
        "zh": "{years} 年窗口内只有 {count} 个读数，至少需要 {needed} 个",
    },
    "not_evaluated.si": {
        "en": "FINRA reported neither days to cover nor a change",
        "zh": "FINRA 未提供回补天数和变化幅度",
    },
    "note.stale": {
        "en": "{label}: the latest reading is from {date}, {days} days ago",
        "zh": "{label}：最新读数日期为 {date}，已是 {days} 天前",
    },
    "note.empty": {
        "en": "{label}: the provider returned no readings; not evaluated",
        "zh": "{label}：数据源没有返回任何读数，未评估",
    },
    "note.history_short": {
        "en": "{label}: not enough history for a percentile ({detail})",
        "zh": "{label}：历史数据不足，无法计算百分位（{detail}）",
    },
    "note.si_not_covered": {
        "en": "FINRA has no short interest for {symbols} in the last year",
        "zh": "FINRA 近一年没有 {symbols} 的空头持仓数据",
    },
    "note.si_failed": {
        "en": "FINRA short interest could not be read for {symbol}: {reason}",
        "zh": "无法读取 {symbol} 的 FINRA 空头持仓数据：{reason}",
    },
    "error.fetch": {
        "en": "{provider} could not be read: {reason}",
        "zh": "无法读取 {provider}：{reason}",
    },
    "error.parse": {
        "en": "{provider} returned data in an unexpected format: {reason}",
        "zh": "{provider} 返回的数据格式不符合预期：{reason}",
    },
    "error.fred_api": {
        "en": "The FRED API refused the request: {reason}",
        "zh": "FRED API 拒绝了请求：{reason}",
    },
    "error.si_all_failed": {
        "en": "FINRA short interest could not be read for any holding: {reasons}",
        "zh": "所有持仓的 FINRA 空头持仓数据都无法读取：{reasons}",
    },
    "error.all_empty": {
        "en": "{provider} returned no readings for any series",
        "zh": "{provider} 的所有序列都没有返回读数",
    },
}


# -- series specifications ------------------------------------------------------


@dataclass(frozen=True)
class StressSeriesSpec:
    """How one market-wide series is read and judged."""

    series_id: str  # provider id, e.g. FRED ``BAMLH0A0HYM2`` or CBOE ``SKEW``
    label: Text
    category: Literal["credit_spread", "volatility", "skew", "curve", "financial_conditions"]
    unit: Literal["percent", "index"]
    method: Literal["percentile", "level"]
    elevated: float  # percentile rank (0..1) or level
    extreme: float | None = None
    direction: Literal["up", "down"] = "up"  # "down": lower values are more stress
    window_years: int = 3  # percentile window
    min_window_obs: int = 250  # readings needed in the window for a percentile
    frequency: Literal["daily", "weekly"] = "daily"
    stale_after_days: int = 7
    licence: Licence = Licence.UNKNOWN
    attribution: str = ""
    state_labels: Mapping[str, Text] = field(default_factory=dict)  # per-series state names

    @property
    def dedupe_series(self) -> str:
        return self.series_id


_INTERNAL_USE = "via FRED (internal use only, not for redistribution)"
_ICE = f"ICE Data Indices, LLC, {_INTERNAL_USE}"
_MOODYS = f"Moody's, {_INTERNAL_USE}"
_CBOE_VIA_FRED = f"Chicago Board Options Exchange, {_INTERNAL_USE}"

FRED_SERIES: tuple[StressSeriesSpec, ...] = (
    StressSeriesSpec(
        series_id="BAMLH0A0HYM2",
        label={
            "en": "High-yield credit spread (ICE BofA OAS)",
            "zh": "高收益债信用利差（ICE BofA OAS）",
        },
        category="credit_spread",
        unit="percent",
        method="percentile",
        elevated=0.90,
        extreme=0.98,
        window_years=3,
        licence=Licence.INTERNAL_USE_ONLY,
        attribution=_ICE,
    ),
    StressSeriesSpec(
        series_id="BAMLC0A0CM",
        label={
            "en": "Investment-grade credit spread (ICE BofA OAS)",
            "zh": "投资级信用利差（ICE BofA OAS）",
        },
        category="credit_spread",
        unit="percent",
        method="percentile",
        elevated=0.90,
        extreme=0.98,
        window_years=3,
        licence=Licence.INTERNAL_USE_ONLY,
        attribution=_ICE,
    ),
    StressSeriesSpec(
        series_id="BAMLH0A3HYC",
        label={"en": "CCC credit spread (ICE BofA OAS)", "zh": "CCC 级信用利差（ICE BofA OAS）"},
        category="credit_spread",
        unit="percent",
        method="percentile",
        elevated=0.90,
        extreme=0.98,
        window_years=3,
        licence=Licence.INTERNAL_USE_ONLY,
        attribution=_ICE,
    ),
    StressSeriesSpec(
        series_id="BAA10Y",
        label={
            "en": "Moody's Baa yield minus 10-year Treasury",
            "zh": "穆迪 Baa 收益率减 10 年期美债收益率",
        },
        category="credit_spread",
        unit="percent",
        method="percentile",
        elevated=0.90,
        extreme=0.98,
        window_years=20,
        licence=Licence.INTERNAL_USE_ONLY,
        attribution=_MOODYS,
    ),
    StressSeriesSpec(
        series_id="VIXCLS",
        label={"en": "VIX", "zh": "VIX 波动率指数"},
        category="volatility",
        unit="index",
        method="percentile",
        elevated=0.90,
        extreme=0.98,
        window_years=10,
        licence=Licence.INTERNAL_USE_ONLY,
        attribution=_CBOE_VIA_FRED,
    ),
    StressSeriesSpec(
        series_id="T10Y2Y",
        label={"en": "10-year minus 2-year Treasury yield", "zh": "10 年期减 2 年期美债收益率"},
        category="curve",
        unit="percent",
        method="level",
        elevated=0.0,
        direction="down",
        attribution="Federal Reserve Bank of St. Louis via FRED",
        state_labels={"elevated": MESSAGES["state.inverted"]},
    ),
    StressSeriesSpec(
        series_id="STLFSI4",
        label={"en": "St. Louis Fed Financial Stress Index", "zh": "圣路易斯联储金融压力指数"},
        category="financial_conditions",
        unit="index",
        method="level",
        elevated=0.0,
        extreme=1.0,
        frequency="weekly",
        stale_after_days=14,
        attribution="Federal Reserve Bank of St. Louis via FRED",
    ),
    StressSeriesSpec(
        series_id="NFCI",
        label={
            "en": "Chicago Fed National Financial Conditions Index",
            "zh": "芝加哥联储全国金融状况指数（NFCI）",
        },
        category="financial_conditions",
        unit="index",
        method="level",
        elevated=0.0,
        extreme=1.0,
        frequency="weekly",
        stale_after_days=14,
        attribution="Federal Reserve Bank of Chicago via FRED",
    ),
)

CBOE_SERIES: tuple[StressSeriesSpec, ...] = (
    StressSeriesSpec(
        series_id="SKEW",
        label={"en": "Cboe SKEW index (tail-risk pricing)", "zh": "Cboe SKEW 指数（尾部风险定价）"},
        category="skew",
        unit="index",
        method="percentile",
        elevated=0.90,
        extreme=0.98,
        window_years=10,
        attribution="Cboe Global Markets",
    ),
)


# -- readings and the alert rule ---------------------------------------------------


class StressReading(Model):
    """One judged observation. Floats are finite; ``None`` means not available."""

    series: str
    date: date
    value: float
    percentile: float | None = None  # 0..1, share of window readings <= value
    window_obs: int | None = None
    window_start: date | None = None
    state: StressState
    alert: AlertKind | None = None
    previous_state: StressState | None = None  # last alerted state before this reading
    not_evaluated: str | None = None  # why the state is unknown


def is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d not in us_market_holidays(d.year)


def trading_days_between(start: date, end: date, *, skip_holidays: bool = True) -> int:
    """Trading days in ``(start, end]`` (weekdays minus regular NYSE holidays)."""
    count = 0
    day = start + timedelta(days=1)
    while day <= end:
        if day.weekday() < 5 and (not skip_holidays or day not in us_market_holidays(day.year)):
            count += 1
        day += timedelta(days=1)
    return count


def add_trading_days(start: date, n: int) -> date:
    """The ``n``-th trading day after ``start``."""
    day = start
    while n > 0:
        day += timedelta(days=1)
        if is_trading_day(day):
            n -= 1
    return day


def previous_trading_day_on_or_before(d: date) -> date:
    while not is_trading_day(d):
        d -= timedelta(days=1)
    return d


def apply_alert_rule(
    dated_states: Sequence[tuple[date, StressState]],
    *,
    cooldown_trading_days: int = COOLDOWN_TRADING_DAYS,
    weekly: bool = False,
) -> list[tuple[AlertKind | None, StressState | None]]:
    """Alert flags for a date-ordered run of states (see the module docstring).

    Returns one ``(alert, previous_alerted_state)`` per input. ``unknown`` states
    neither alert nor move the baseline."""
    out: list[tuple[AlertKind | None, StressState | None]] = []
    alerted: StressState | None = None
    last_alert: date | None = None
    for day, state in dated_states:
        previous = alerted
        alert: AlertKind | None = None
        if state is not StressState.UNKNOWN:
            if alerted is None:
                alerted = state  # baseline
            elif state is not alerted:
                if weekly:
                    cooled = last_alert is None or day > last_alert
                else:
                    cooled = (
                        last_alert is None
                        or trading_days_between(last_alert, day) >= cooldown_trading_days
                    )
                if cooled:
                    alert = "escalation" if state.rank > alerted.rank else "easing"
                    alerted = state
                    last_alert = day
        out.append((alert, previous))
    return out


def classify_value(spec: StressSeriesSpec, value: float, percentile: float | None) -> StressState:
    if spec.method == "percentile":
        if percentile is None:
            return StressState.UNKNOWN
        score = percentile
    else:
        score = value
    if spec.direction == "down":
        if spec.extreme is not None and score < spec.extreme:
            return StressState.EXTREME
        return StressState.ELEVATED if score < spec.elevated else StressState.NORMAL
    if spec.extreme is not None and score >= spec.extreme:
        return StressState.EXTREME
    return StressState.ELEVATED if score >= spec.elevated else StressState.NORMAL


def _years_before(d: date, years: int) -> date:
    try:
        return d.replace(year=d.year - years)
    except ValueError:  # 29 February
        return d.replace(year=d.year - years, day=28)


def evaluate_series(
    spec: StressSeriesSpec,
    points: Sequence[tuple[date, float]],
    *,
    evaluate_from: date,
    cooldown_trading_days: int = COOLDOWN_TRADING_DAYS,
    lang: str = "en",
) -> list[StressReading]:
    """Judge every reading dated on or after ``evaluate_from`` (pure).

    ``points`` may be unsorted and may contain duplicates (the last value for a
    date wins) and non-finite values (dropped). Readings before
    ``evaluate_from`` only feed the percentile windows."""
    by_date: dict[date, float] = {}
    for day, value in points:
        if value is not None and math.isfinite(value):
            by_date[day] = float(value)
    ordered = sorted(by_date.items())
    dates = [d for d, _ in ordered]
    values = np.array([v for _, v in ordered], dtype="float64")
    drafts: list[dict[str, Any]] = []
    for i, (day, value) in enumerate(ordered):
        if day < evaluate_from:
            continue
        draft: dict[str, Any] = {"series": spec.series_id, "date": day, "value": value}
        percentile: float | None = None
        if spec.method == "percentile":
            lo = bisect_right(dates, _years_before(day, spec.window_years))
            window = values[lo : i + 1]
            draft["window_obs"] = int(window.size)
            draft["window_start"] = dates[lo]
            if window.size >= spec.min_window_obs:
                percentile = float(np.count_nonzero(window <= value)) / float(window.size)
                draft["percentile"] = round(percentile, 4)
            else:
                draft["not_evaluated"] = tr(
                    MESSAGES["not_evaluated.history"],
                    lang,
                    count=int(window.size),
                    years=spec.window_years,
                    needed=spec.min_window_obs,
                )
        draft["state"] = classify_value(spec, value, percentile)
        drafts.append(draft)
    flags = apply_alert_rule(
        [(d["date"], d["state"]) for d in drafts],
        cooldown_trading_days=cooldown_trading_days,
        weekly=spec.frequency == "weekly",
    )
    return [
        StressReading(**draft, alert=alert, previous_state=previous)
        for draft, (alert, previous) in zip(drafts, flags, strict=True)
    ]


def alert_severity(alert: AlertKind | None, state: StressState) -> EventSeverity:
    if alert == "escalation":
        return EventSeverity.HIGH if state is StressState.EXTREME else EventSeverity.MEDIUM
    if alert == "easing":
        return EventSeverity.LOW
    return EventSeverity.INFO


def format_value(unit: str, value: float) -> str:
    return f"{value:.2f}%" if unit == "percent" else f"{value:.2f}"


def _state_name(spec: StressSeriesSpec | None, state: StressState, lang: str) -> str:
    if spec is not None and state.value in spec.state_labels:
        return tr(spec.state_labels[state.value], lang)
    return tr(MESSAGES[f"state.{state.value}"], lang)


def stress_dedupe_key(series: str, day: date) -> str:
    return f"stress:{series}:{day.isoformat()}"


def series_event(
    spec: StressSeriesSpec,
    reading: StressReading,
    *,
    source: str,
    via: str,
    url: str,
    lang: str = "en",
) -> Event:
    """A market-wide ``STRESS_SIGNAL`` event for one judged reading."""
    label = tr(spec.label, lang)
    value = format_value(spec.unit, reading.value)
    state = _state_name(spec, reading.state, lang)
    if reading.alert is not None:
        title = tr(MESSAGES[f"title.{reading.alert}"], lang, label=label, state=state, value=value)
    elif reading.state is StressState.UNKNOWN:
        title = tr(MESSAGES["title.unknown"], lang, label=label, value=value)
    elif spec.method == "percentile" and reading.percentile is not None:
        title = tr(
            MESSAGES["title.percentile"],
            lang,
            label=label,
            value=value,
            pct=f"{reading.percentile * 100:.0f}",
            years=spec.window_years,
        )
    else:
        title = tr(MESSAGES["title.level"], lang, label=label, value=value, state=state)
    payload: dict[str, Any] = {
        "series": spec.series_id,
        "category": spec.category,
        "value": reading.value,
        "unit": spec.unit,
        "method": spec.method,
        "percentile": reading.percentile,
        "window_years": spec.window_years if spec.method == "percentile" else None,
        "window_obs": reading.window_obs,
        "window_start": reading.window_start.isoformat() if reading.window_start else None,
        "state": reading.state.value,
        "thresholds": {
            "elevated": spec.elevated,
            "extreme": spec.extreme,
            "direction": spec.direction,
        },
        "alert": reading.alert,
        "previous_state": reading.previous_state.value if reading.previous_state else None,
        "frequency": spec.frequency,
        "attribution": spec.attribution,
        "via": via,
    }
    if reading.not_evaluated:
        payload["not_evaluated"] = reading.not_evaluated
    return Event.build(
        dedupe_key=stress_dedupe_key(spec.dedupe_series, reading.date),
        type=EventType.STRESS_SIGNAL,
        subtype=spec.category,
        severity=alert_severity(reading.alert, reading.state),
        date=reading.date,
        time_of_day=TimeOfDay.UNKNOWN,
        date_status=DateStatus.OCCURRED,
        title=title,
        url=url,
        source=source,
        source_ref=f"{spec.series_id}:{reading.date.isoformat()}",
        licence=spec.licence,
        payload=payload,
    )


# -- market-wide series sources ----------------------------------------------------


class _SeriesSource(ABC):
    """Shared plumbing: fetch history per series, judge, emit in-window events."""

    name: str
    provider: str
    requires_consent = False
    requires_key: str | None = None
    specs: tuple[StressSeriesSpec, ...]

    def __init__(
        self,
        *,
        lang: str,
        cooldown_trading_days: int,
        replay_days: int,
    ):
        self.lang = lang
        self.cooldown_trading_days = cooldown_trading_days
        self.replay_days = replay_days
        self.last_notes: list[str] = []
        self.last_partial = False
        # The last fetch, keyed by (today, starts, end): several refreshes on one
        # day reuse it instead of downloading the same history again.
        self._memo: tuple[tuple[Any, ...], dict[str, list[tuple[date, float]]]] | None = None
        # Series that could not be read in the last ``_fetch_points`` call, with
        # the (already localized, secret-free) reason. Set by subclasses that
        # fetch series one by one.
        self._series_errors: dict[str, str] = {}

    @abstractmethod
    def _fetch_points(
        self, starts: Mapping[str, date], end: date
    ) -> dict[str, list[tuple[date, float]]]:
        """One fetch for every spec: ``{series_id: [(date, value), ...]}``, each
        series from its start in ``starts`` up to ``end``."""

    @abstractmethod
    def _via(self) -> str:
        """Provider path recorded in ``payload["via"]``."""

    @abstractmethod
    def _url(self, spec: StressSeriesSpec) -> str:
        """Human page for the series."""

    def fetch(self, query: EventQuery) -> list[Event]:
        self.last_notes = []
        self.last_partial = False
        evaluate_from = query.start - timedelta(days=self.replay_days)
        end = min(query.end, query.today)
        if end < query.start:
            return []
        starts = {
            spec.series_id: _years_before(evaluate_from, spec.window_years) - timedelta(days=10)
            for spec in self.specs
        }
        memo_key = (query.today, tuple(sorted(starts.items())), end)
        if self._memo is not None and self._memo[0] == memo_key:
            points = self._memo[1]
            errors: dict[str, str] = {}
        else:
            self._series_errors = {}
            points = self._fetch_points(starts, end)
            errors = dict(self._series_errors)
            # A partial download is not reused: the next refresh tries again.
            self._memo = None if errors else (memo_key, points)
        events: list[Event] = []
        empty = 0
        for spec in self.specs:
            label = tr(spec.label, self.lang)
            if spec.series_id in errors:
                empty += 1
                self.last_notes.append(errors[spec.series_id])
                continue
            series_points = [(d, v) for d, v in points.get(spec.series_id, []) if d <= end]
            if not series_points:
                empty += 1
                self.last_notes.append(tr(MESSAGES["note.empty"], self.lang, label=label))
                continue
            latest = max(d for d, _ in series_points)
            age = (query.today - latest).days
            if age > spec.stale_after_days:
                self.last_notes.append(
                    tr(
                        MESSAGES["note.stale"],
                        self.lang,
                        label=label,
                        date=latest.isoformat(),
                        days=age,
                    )
                )
            readings = evaluate_series(
                spec,
                series_points,
                evaluate_from=evaluate_from,
                cooldown_trading_days=self.cooldown_trading_days,
                lang=self.lang,
            )
            in_window = [r for r in readings if query.start <= r.date <= end]
            short = next((r for r in in_window if r.not_evaluated), None)
            if short is not None:
                self.last_notes.append(
                    tr(
                        MESSAGES["note.history_short"],
                        self.lang,
                        label=label,
                        detail=short.not_evaluated,
                    )
                )
            events.extend(
                series_event(
                    spec, r, source=self.name, via=self._via(), url=self._url(spec), lang=self.lang
                )
                for r in in_window
            )
        if empty == len(self.specs):
            raise SourceError(
                tr(MESSAGES["error.all_empty"], self.lang, provider=self.provider), retryable=True
            )
        self.last_partial = empty > 0
        return sorted(events, key=lambda e: (e.date, e.dedupe_key))


class FredStressSource(_SeriesSource):
    """FRED stress series. Uses the keyless ``fredgraph.csv`` download (one request
    for every series, CSV or ZIP, see ``parse_fredgraph_response``), or the FRED
    API (one request per series) when ``api_key`` is set, which is the path
    FRED's terms document. Only market-wide events."""

    name = SOURCE_FRED
    provider = "FRED"

    def __init__(
        self,
        http: Http,
        *,
        api_key: str = "",
        series: Sequence[StressSeriesSpec] = FRED_SERIES,
        lang: str = "en",
        cooldown_trading_days: int = COOLDOWN_TRADING_DAYS,
        replay_days: int = REPLAY_DAYS,
    ):
        super().__init__(
            lang=lang, cooldown_trading_days=cooldown_trading_days, replay_days=replay_days
        )
        self._http = http
        self._key = (api_key or "").strip()
        if self._key:
            http.add_secret(self._key)
        self.specs = tuple(series)
        http.set_policy(FRED_HOST, FRED_POLICY)

    @property
    def uses_api(self) -> bool:
        return bool(self._key)

    @property
    def notice(self) -> str | None:
        """Text the UI must show while this source runs (FRED API terms)."""
        return FRED_API_NOTICE if self.uses_api else None

    def _via(self) -> str:
        return "fred_api" if self.uses_api else "fredgraph_csv"

    def _url(self, spec: StressSeriesSpec) -> str:
        return FRED_SERIES_PAGE.format(series=spec.series_id)

    def _safe(self, text: str) -> str:
        return redact(text, (self._key,) if self._key else ())

    def _fetch_points(
        self, starts: Mapping[str, date], end: date
    ) -> dict[str, list[tuple[date, float]]]:
        if self.uses_api:
            # One request per series: one that fails is a note, all failing is fatal.
            out: dict[str, list[tuple[date, float]]] = {}
            first_error: SourceError | None = None
            for sid, start in starts.items():
                try:
                    out[sid] = self._api_series(sid, start, end)
                except SourceError as exc:
                    first_error = first_error or exc
                    self._series_errors[sid] = f"{sid}: {exc}"
                    out[sid] = []
            if first_error is not None and len(self._series_errors) == len(starts):
                raise first_error
            return out
        ids = list(starts)
        try:
            # One request for every series, each from its own start date.
            response = self._http.get(
                FRED_CSV_URL,
                params={
                    "id": ",".join(ids),
                    "cosd": ",".join(starts[sid].isoformat() for sid in ids),
                    "coed": ",".join([end.isoformat()] * len(ids)),
                },
            )
        except HttpError as exc:
            raise SourceError(
                tr(
                    MESSAGES["error.fetch"], self.lang, provider="FRED", reason=self._safe(str(exc))
                ),
                retryable=exc.retryable,
            ) from None
        try:
            series = parse_fredgraph_response(response.content)
        except ValueError as exc:
            raise SourceError(
                tr(MESSAGES["error.parse"], self.lang, provider="FRED", reason=str(exc)),
                retryable=True,
            ) from None
        return {
            sid: [(d, v) for d, v in series.get(sid, []) if starts[sid] <= d <= end] for sid in ids
        }

    def _api_series(self, series_id: str, start: date, end: date) -> list[tuple[date, float]]:
        try:
            response = self._http.request(
                "GET",
                FRED_API_URL,
                params={
                    "series_id": series_id,
                    "api_key": self._key,
                    "file_type": "json",
                    "observation_start": start.isoformat(),
                    "observation_end": end.isoformat(),
                },
                ok_statuses=(200, 400),
            )
        except HttpError as exc:
            raise SourceError(
                tr(
                    MESSAGES["error.fetch"],
                    self.lang,
                    provider="FRED API",
                    reason=self._safe(str(exc)),
                ),
                retryable=exc.retryable,
            ) from None
        try:
            data = response.json()
        except ValueError:
            raise SourceError(
                tr(MESSAGES["error.parse"], self.lang, provider="FRED API", reason="not JSON"),
                retryable=False,
            ) from None
        try:
            return parse_fred_api_observations(data)
        except FredApiRefused as exc:
            raise SourceError(
                tr(MESSAGES["error.fred_api"], self.lang, reason=self._safe(str(exc))),
                retryable=False,
            ) from None
        except ValueError as exc:
            raise SourceError(
                tr(
                    MESSAGES["error.parse"],
                    self.lang,
                    provider="FRED API",
                    reason=f"{series_id}: {self._safe(str(exc))}",
                ),
                retryable=False,
            ) from None


class FredApiRefused(ValueError):
    """The FRED API answered with an ``error_message``."""


def parse_fred_api_observations(data: Any) -> list[tuple[date, float]]:
    """``fred/series/observations`` JSON -> ``[(date, value)]``. Missing values
    (``"."``) are dropped. Raises ``FredApiRefused`` for an error answer and
    ``ValueError`` for anything else that is not an observation list."""
    if not isinstance(data, dict):
        raise ValueError("answer is not an object")
    if "error_message" in data or "error_code" in data:
        raise FredApiRefused(str(data.get("error_message") or data.get("error_code")))
    rows = data.get("observations")
    if not isinstance(rows, list):
        raise ValueError("no observations list")
    out: list[tuple[date, float]] = []
    for row in rows:
        if not isinstance(row, dict) or "date" not in row:
            raise ValueError("observation without a date")
        day = date.fromisoformat(str(row["date"]))
        text = str(row.get("value", "")).strip()
        if text in ("", "."):
            continue
        value = float(text)
        if math.isfinite(value):
            out.append((day, value))
    return out


FREDGRAPH_MAX_MEMBER_BYTES = 50_000_000  # a ten-series, 30-year file is about 1 MB


def parse_fredgraph_response(content: bytes) -> dict[str, list[tuple[date, float]]]:
    """``fredgraph.csv`` answer -> ``{series_id: [(date, value), ...]}``.

    FRED answers with one CSV when every series has the same frequency, and
    with a ZIP holding one CSV per frequency (``daily.csv``, ``daily,_close.csv``,
    ``weekly,_ending_friday.csv``) plus a ``README.txt`` when they differ (seen
    live 2026-12-13). Both are read. Raises ``ValueError`` for anything else."""
    if content[:4] == b"PK\x03\x04":
        try:
            archive = zipfile.ZipFile(io.BytesIO(content))
        except zipfile.BadZipFile as exc:
            raise ValueError(f"broken ZIP answer ({exc})") from None
        texts = []
        for member in archive.infolist():
            if not member.filename.lower().endswith(".csv"):
                continue
            if member.file_size > FREDGRAPH_MAX_MEMBER_BYTES:
                raise ValueError(f"{member.filename} is larger than expected")
            try:
                raw = archive.read(member)
            except (
                zipfile.BadZipFile,
                zlib.error,
                EOFError,
                RuntimeError,
                NotImplementedError,
            ) as exc:
                # CRC mismatch, truncated data, encryption or an unknown compression.
                raise ValueError(f"{member.filename} could not be read ({exc})") from None
            texts.append(raw.decode("utf-8-sig", errors="replace"))
        if not texts:
            raise ValueError("ZIP answer without a CSV file")
    else:
        texts = [content.decode("utf-8-sig", errors="replace")]
    out: dict[str, list[tuple[date, float]]] = {}
    for text in texts:
        try:
            parsed = parse_fred_csv(text)
        except ProviderError as exc:
            raise ValueError(str(exc)) from None
        for sid, data in parsed.items():
            out.setdefault(sid.upper(), []).extend(
                (stamp.date(), float(value)) for stamp, value in data.items()
            )
    return out


def parse_cboe_history(text: str, column: str) -> list[tuple[date, float]]:
    """Cboe ``*_History.csv`` (``DATE,SKEW`` or ``DATE,OPEN,HIGH,LOW,CLOSE`` with
    ``MM/DD/YYYY`` dates) -> ``[(date, value)]`` for ``column`` (falls back to
    ``CLOSE``). Raises ``ValueError`` for anything that is not such a CSV."""
    body = text.lstrip("﻿").strip()
    if not body or body.startswith("<") or body.startswith("{"):
        raise ValueError("not a CSV file")
    reader = csv.reader(io.StringIO(body))
    header = [h.strip().upper() for h in next(reader, [])]
    if not header or header[0] != "DATE":
        raise ValueError(f"unexpected header {header[:5]!r}")
    wanted = column.upper()
    if wanted in header:
        col = header.index(wanted)
    elif "CLOSE" in header:
        col = header.index("CLOSE")
    else:
        raise ValueError(f"no {wanted} or CLOSE column in {header[:6]!r}")
    out: list[tuple[date, float]] = []
    for line_no, record in enumerate(reader, start=2):
        if not record or all(not c.strip() for c in record):
            continue
        if len(record) <= col:
            raise ValueError(f"line {line_no} has {len(record)} fields")
        try:
            day = datetime.strptime(record[0].strip(), "%m/%d/%Y").date()
        except ValueError:
            try:
                day = date.fromisoformat(record[0].strip())
            except ValueError:
                raise ValueError(f"line {line_no}: {record[0]!r} is not a date") from None
        cell = record[col].strip()
        if not cell:
            continue
        try:
            value = float(cell)
        except ValueError:
            raise ValueError(f"line {line_no}: {cell!r} is not a number") from None
        if math.isfinite(value):
            out.append((day, value))
    if not out:
        raise ValueError("the file has a header but no readings")
    return out


class CboeIndexSource(_SeriesSource):
    """Cboe index history CSVs (default: SKEW). ``cdn.cboe.com`` answers with a
    307 redirect to ``cdn-api.cboe.com``; the shared client follows it. VIX comes
    from FRED (``VIXCLS``) so it is not fetched twice."""

    name = SOURCE_CBOE
    provider = "Cboe"

    def __init__(
        self,
        http: Http,
        *,
        series: Sequence[StressSeriesSpec] = CBOE_SERIES,
        lang: str = "en",
        cooldown_trading_days: int = COOLDOWN_TRADING_DAYS,
        replay_days: int = REPLAY_DAYS,
    ):
        super().__init__(
            lang=lang, cooldown_trading_days=cooldown_trading_days, replay_days=replay_days
        )
        self._http = http
        self.specs = tuple(series)

    def _via(self) -> str:
        return "cboe_csv"

    def _url(self, spec: StressSeriesSpec) -> str:
        return CBOE_INDEX_PAGE.format(index=spec.series_id)

    def _fetch_points(
        self, starts: Mapping[str, date], end: date
    ) -> dict[str, list[tuple[date, float]]]:
        out: dict[str, list[tuple[date, float]]] = {}
        for sid, start in starts.items():
            try:
                text = self._http.get_text(CBOE_CSV_URL.format(index=sid))
            except HttpError as exc:
                raise SourceError(
                    tr(MESSAGES["error.fetch"], self.lang, provider="Cboe", reason=str(exc)),
                    retryable=exc.retryable,
                ) from None
            try:
                points = parse_cboe_history(text, sid)
            except ValueError as exc:
                raise SourceError(
                    tr(MESSAGES["error.parse"], self.lang, provider="Cboe", reason=f"{sid}: {exc}"),
                    retryable=False,
                ) from None
            out[sid] = [(d, v) for d, v in points if start <= d <= end]
        return out


# -- FINRA short interest -----------------------------------------------------------


class ShortInterestRow(Model):
    """One FINRA consolidated short-interest report for one symbol."""

    symbol: str
    settlement_date: date
    short_interest: float
    previous_short_interest: float | None = None
    change_frac: float | None = None  # +0.0776 = +7.76% vs the previous report
    days_to_cover: float | None = None
    average_daily_volume: float | None = None
    revision_flag: str | None = None
    issue_name: str | None = None
    market_class: str | None = None
    # The day this report was first fetched. FINRA can publish before the
    # computed publication day; the event is then dated on this day, which
    # stays fixed across refetches.
    first_seen_on: date | None = None


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def parse_finra_short_interest(data: Any) -> list[ShortInterestRow]:
    """FINRA ``consolidatedShortInterest`` rows -> one row per settlement date,
    oldest first. FINRA returns rows unsorted and republishes corrections
    (``revisionFlag``); a revised row wins over an unrevised one for the same
    date. Raises ``ValueError`` when the answer is not a list of rows."""
    if data is None:
        return []
    if not isinstance(data, list):
        raise ValueError("answer is not a list")
    by_date: dict[date, ShortInterestRow] = {}
    for raw in data:
        if not isinstance(raw, dict):
            raise ValueError("row is not an object")
        try:
            settlement = date.fromisoformat(str(raw.get("settlementDate")))
        except ValueError:
            raise ValueError(f"settlementDate {raw.get('settlementDate')!r}") from None
        current = _num(raw.get("currentShortPositionQuantity"))
        if current is None:
            raise ValueError(f"{settlement}: no currentShortPositionQuantity")
        change = _num(raw.get("changePercent"))
        revision = raw.get("revisionFlag")
        row = ShortInterestRow(
            symbol=str(raw.get("symbolCode") or "").upper(),
            settlement_date=settlement,
            short_interest=current,
            previous_short_interest=_num(raw.get("previousShortPositionQuantity")),
            change_frac=None if change is None else round(change / 100.0, 6),
            days_to_cover=_num(raw.get("daysToCoverQuantity")),
            average_daily_volume=_num(raw.get("averageDailyVolumeQuantity")),
            revision_flag=str(revision) if revision not in (None, "") else None,
            issue_name=raw.get("issueName") or None,
            market_class=raw.get("marketClassCode") or None,
        )
        kept = by_date.get(settlement)
        if kept is None or row.revision_flag or not kept.revision_flag:
            by_date[settlement] = row
    return [by_date[d] for d in sorted(by_date)]


def settlement_dates(year: int, month: int) -> tuple[date, date]:
    """FINRA short-interest settlement dates of a month: the trading day on or
    before the 15th and the trading day on or before the month end. (Derived
    from the published dates seen when checked: 2026-08-14, 10-15, 10-30, 11-13,
    11-30, 12-15, 12-31; FINRA's own calendar is authoritative.)"""
    mid = previous_trading_day_on_or_before(date(year, month, 15))
    nxt = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    end = previous_trading_day_on_or_before(nxt - timedelta(days=1))
    return mid, end


def publication_date(settlement: date) -> date:
    """FINRA publishes on the 7th business day after the settlement date
    (2026-11-30 -> 2026-12-09, 2026-12-31 -> 2027-01-12)."""
    return add_trading_days(settlement, FINRA_PUBLICATION_LAG_BUSINESS_DAYS)


def latest_publication_on_or_before(today: date) -> date:
    """The most recent expected publication date on or before ``today``."""
    best = date.min
    for back in range(0, 3):
        index = today.year * 12 + today.month - 1 - back
        for settlement in settlement_dates(index // 12, index % 12 + 1):
            published = publication_date(settlement)
            if published <= today and published > best:
                best = published
    return best


def classify_short_interest(
    row: ShortInterestRow, *, dtc_elevated: float, dtc_extreme: float, jump_frac: float
) -> StressState:
    dtc, change = row.days_to_cover, row.change_frac
    if dtc is None and change is None:
        return StressState.UNKNOWN
    if dtc is not None and dtc >= dtc_extreme:
        return StressState.EXTREME
    if (dtc is not None and dtc >= dtc_elevated) or (change is not None and change >= jump_frac):
        return StressState.ELEVATED
    return StressState.NORMAL


NotIssuerSignal = Literal["cash_like", "commodity_trust", "non_equity_fund", "broad_index_fund"]

# Morningstar categories of broad, diversified equity funds (lower case). A fund
# in a sector or thematic category (Technology, Equity Energy, ...) is still
# judged: short interest there is a bet against that sector.
BROAD_EQUITY_FUND_CATEGORIES: frozenset[str] = frozenset(
    {
        "large blend",
        "large growth",
        "large value",
        "mid-cap blend",
        "mid-cap growth",
        "mid-cap value",
        "small blend",
        "small growth",
        "small value",
        "foreign large blend",
        "foreign large growth",
        "foreign large value",
        "foreign small/mid blend",
        "foreign small/mid growth",
        "foreign small/mid value",
        "diversified emerging mkts",
        "diversified pacific/asia",
        "world large-stock blend",
        "world large-stock growth",
        "world large-stock value",
        "global large-stock blend",
        "global large-stock growth",
        "global large-stock value",
        "world small/mid stock",
        "europe stock",
        "japan stock",
        "china region",
        "india equity",
        "latin america stock",
        "pacific/asia ex-japan stk",
    }
)
# Well-known broad index funds, for when the provider gives no fund category.
BROAD_INDEX_FUNDS: frozenset[str] = frozenset(
    {
        "SPY", "VOO", "IVV", "SPLG", "VTI", "ITOT", "SCHB", "SCHX", "QQQ", "QQQM",
        "DIA", "IWM", "IWB", "IWV", "RSP", "MDY", "IJH", "IJR", "VT", "ACWI",
        "VEA", "VWO", "EFA", "EEM", "IEFA", "IEMG", "VXUS",
    }
)  # fmt: skip


def not_issuer_signal(symbol: str, info: SecurityInfo | None) -> NotIssuerSignal | None:
    """Why short interest in ``symbol`` is not an issuer stress signal, or
    ``None`` when it is (operating companies, sector funds, unknown symbols)."""
    sym = symbol.upper()
    asset_class = ((info.asset_class if info else None) or override_for(sym) or "").lower()
    is_fund = info.is_fund if info is not None else asset_class != ""
    if asset_class in ("treasury_bills", "cash"):
        return "cash_like"
    if asset_class.startswith("commodity:") or (is_fund and asset_class == "crypto"):
        return "commodity_trust"
    if not is_fund:
        return None
    if sym in BROAD_INDEX_FUNDS:
        return "broad_index_fund"
    if asset_class in ("equity", "real_estate", ""):
        category = ((info.fund_category if info else None) or "").strip().lower()
        return "broad_index_fund" if category in BROAD_EQUITY_FUND_CATEGORIES else None
    return "non_equity_fund"


class ShortInterestSource:
    """FINRA consolidated short interest for each held symbol (no key needed).

    One POST per symbol, and only when a new report can have appeared: rows are
    cached in the store (``cache`` namespace ``stress.finra_si``) with the day
    they were fetched, and refetched when an expected publication date has come
    since then or the copy is a week old (FINRA republishes corrections). The
    data is a twice-monthly series per share class, so events are not fanned
    out to other share classes. Events are dated on the expected publication
    day (the information is new then), or on the day the report was first
    fetched when FINRA published earlier; the key uses the settlement date.
    Funds where short interest is not an issuer signal are recorded at info
    with no alert (module docstring).
    """

    name = SOURCE_SHORT_INTEREST
    requires_consent = False
    requires_key: str | None = None
    cache_namespace = "stress.finra_si"

    def __init__(
        self,
        http: Http,
        store: Store | None = None,
        *,
        lang: str = "en",
        dtc_elevated: float = 5.0,
        dtc_extreme: float = 10.0,
        jump_frac: float = 0.25,
        cooldown_trading_days: int = COOLDOWN_TRADING_DAYS,
        history_days: int = 365,
        refetch_after_days: int = 7,
    ):
        self._http = http
        self._store = store
        self.lang = lang
        self.dtc_elevated = dtc_elevated
        self.dtc_extreme = dtc_extreme
        self.jump_frac = jump_frac
        self.cooldown_trading_days = cooldown_trading_days
        self.history_days = history_days
        self.refetch_after_days = refetch_after_days
        self.last_notes: list[str] = []
        self.last_partial = False
        self.last_fetched: list[str] = []  # symbols actually requested in the last fetch
        self.last_failed_symbols: list[str] = []  # holdings the last fetch could not read

    def fetch(self, query: EventQuery) -> list[Event]:
        self.last_notes = []
        self.last_partial = False
        self.last_fetched = []
        self.last_failed_symbols = []
        symbols = list(dict.fromkeys(s.strip().upper() for s in query.symbols if s.strip()))
        events: list[Event] = []
        failures: list[str] = []
        not_covered: list[str] = []
        for symbol in symbols:
            try:
                rows = self.rows(symbol, query.today)
            except SourceError as exc:
                failures.append(symbol)
                self.last_notes.append(
                    tr(MESSAGES["note.si_failed"], self.lang, symbol=symbol, reason=str(exc))
                )
                continue
            if not rows:
                not_covered.append(symbol)
                continue
            events.extend(self.build_events(symbol, rows, query, info=query.info.get(symbol)))
        self.last_failed_symbols = failures
        if symbols and len(failures) == len(symbols):
            raise SourceError(
                tr(MESSAGES["error.si_all_failed"], self.lang, reasons=" ".join(self.last_notes)),
                retryable=True,
                failed_symbols=failures,
            )
        if not_covered:
            self.last_notes.append(
                tr(MESSAGES["note.si_not_covered"], self.lang, symbols=", ".join(not_covered))
            )
        self.last_partial = bool(failures)
        return sorted(events, key=lambda e: (e.date, e.dedupe_key))

    # -- data ----------------------------------------------------------------

    def _needs_fetch(self, cached: Mapping[str, Any] | None, today: date) -> bool:
        if not cached:
            return True
        try:
            fetched_on = date.fromisoformat(str(cached.get("fetched_on")))
        except ValueError:
            return True
        if fetched_on > today:
            return True  # clock moved back: do not trust the copy
        if (today - fetched_on).days >= self.refetch_after_days:
            return True
        return fetched_on <= latest_publication_on_or_before(today)

    def rows(self, symbol: str, today: date) -> list[ShortInterestRow]:
        cached = self._store.cache_get(self.cache_namespace, symbol) if self._store else None
        if not self._needs_fetch(cached, today):
            try:
                return [ShortInterestRow.model_validate(r) for r in cached["rows"]]
            except (KeyError, TypeError, ValueError):
                pass  # an unreadable cache entry is simply refetched below
        rows = self._request(symbol, today)
        self.last_fetched.append(symbol)
        seen: dict[str, date] = {}
        for old in (cached or {}).get("rows") or []:
            if isinstance(old, Mapping) and old.get("first_seen_on"):
                try:
                    seen[str(old.get("settlement_date"))] = date.fromisoformat(
                        str(old["first_seen_on"])
                    )
                except ValueError:
                    continue  # an unreadable day is replaced by today below
        rows = [
            r.model_copy(update={"first_seen_on": seen.get(r.settlement_date.isoformat(), today)})
            for r in rows
        ]
        if self._store is not None:
            self._store.cache_put(
                self.cache_namespace,
                symbol,
                {
                    "fetched_on": today.isoformat(),
                    "rows": [r.model_dump(mode="json") for r in rows],
                },
            )
        return rows

    def _request(self, symbol: str, today: date) -> list[ShortInterestRow]:
        body = {
            "limit": FINRA_RECORD_LIMIT,
            "compareFilters": [
                {"compareType": "equal", "fieldName": "symbolCode", "fieldValue": symbol}
            ],
            "dateRangeFilters": [
                {
                    "fieldName": "settlementDate",
                    "startDate": (today - timedelta(days=self.history_days)).isoformat(),
                    "endDate": today.isoformat(),
                }
            ],
        }
        try:
            response = self._http.request(
                "POST",
                FINRA_SHORT_INTEREST_URL,
                json=body,
                headers={"Accept": "application/json"},
                ok_statuses=(200, 204),
            )
        except HttpError as exc:
            raise SourceError(
                tr(MESSAGES["error.fetch"], self.lang, provider="FINRA", reason=str(exc)),
                retryable=exc.retryable,
            ) from None
        if response.status_code == 204 or not response.content.strip():
            return []  # FINRA answers 204 with an empty body when nothing matches
        try:
            return parse_finra_short_interest(response.json())
        except ValueError as exc:
            raise SourceError(
                tr(MESSAGES["error.parse"], self.lang, provider="FINRA", reason=str(exc)),
                retryable=False,
            ) from None

    # -- events (pure) ---------------------------------------------------------

    def build_events(
        self,
        symbol: str,
        rows: Sequence[ShortInterestRow],
        query: EventQuery,
        *,
        info: SecurityInfo | None = None,
    ) -> list[Event]:
        exempt = not_issuer_signal(symbol, info)
        states = [
            classify_short_interest(
                r,
                dtc_elevated=self.dtc_elevated,
                dtc_extreme=self.dtc_extreme,
                jump_frac=self.jump_frac,
            )
            for r in rows
        ]
        flags = apply_alert_rule(
            [(r.settlement_date, s) for r, s in zip(rows, states, strict=True)],
            cooldown_trading_days=self.cooldown_trading_days,
        )
        events: list[Event] = []
        for row, state, (alert, previous) in zip(rows, states, flags, strict=True):
            published = publication_date(row.settlement_date)
            day = min(published, row.first_seen_on) if row.first_seen_on else published
            if not (query.start <= day <= query.end):
                continue
            if exempt is not None:
                events.append(self._event(symbol, row, None, None, None, published, day, exempt))
            else:
                events.append(self._event(symbol, row, state, alert, previous, published, day))
        return events

    def _event(
        self,
        symbol: str,
        row: ShortInterestRow,
        state: StressState | None,
        alert: AlertKind | None,
        previous: StressState | None,
        published: date,
        day: date,
        exempt: NotIssuerSignal | None = None,
    ) -> Event:
        label = tr(MESSAGES["si.label"], self.lang, symbol=symbol)
        value = tr(
            MESSAGES["si.value"],
            self.lang,
            shares=f"{row.short_interest:,.0f}",
            dtc="-" if row.days_to_cover is None else f"{row.days_to_cover:.2f}",
            change="-" if row.change_frac is None else _signed_pct(row.change_frac),
        )
        state_name = _state_name(None, state, self.lang) if state is not None else ""
        if state is None:
            title = tr(MESSAGES["title.not_issuer"], self.lang, label=label, value=value)
        elif alert is not None:
            title = tr(
                MESSAGES[f"title.{alert}"], self.lang, label=label, state=state_name, value=value
            )
        else:
            title = tr(
                MESSAGES["title.level"], self.lang, label=label, value=value, state=state_name
            )
        payload: dict[str, Any] = {
            "series": f"FINRA_SI.{symbol}",
            "category": "short_interest",
            "settlement_date": row.settlement_date.isoformat(),
            "expected_publication": published.isoformat(),
            "first_seen_on": row.first_seen_on.isoformat() if row.first_seen_on else None,
            "short_interest": row.short_interest,
            "previous_short_interest": row.previous_short_interest,
            "change_frac": row.change_frac,
            "days_to_cover": row.days_to_cover,
            "average_daily_volume": row.average_daily_volume,
            "revision_flag": row.revision_flag,
            "state": state.value if state is not None else None,
            "issuer_signal": exempt is None,
            "not_issuer_signal": exempt,
            "thresholds": {
                "days_to_cover_elevated": self.dtc_elevated,
                "days_to_cover_extreme": self.dtc_extreme,
                "jump_frac": self.jump_frac,
            },
            "alert": alert,
            "previous_state": previous.value if previous else None,
            "attribution": "FINRA",
            "via": "finra_api",
        }
        if state is StressState.UNKNOWN:
            payload["not_evaluated"] = tr(MESSAGES["not_evaluated.si"], self.lang)
        return Event.build(
            dedupe_key=stress_dedupe_key(f"FINRA_SI.{symbol}", row.settlement_date),
            type=EventType.STRESS_SIGNAL,
            subtype="short_interest",
            severity=alert_severity(alert, state) if state is not None else EventSeverity.INFO,
            symbol=symbol,
            date=day,
            time_of_day=TimeOfDay.UNKNOWN,
            date_status=DateStatus.OCCURRED,
            title=title,
            url=FINRA_PAGE,
            source=self.name,
            source_ref=f"{symbol}:{row.settlement_date.isoformat()}",
            licence=Licence.UNKNOWN,
            payload=payload,
        )


def _signed_pct(frac: float) -> str:
    return ("+" if frac > 0 else "") + fmt_pct(frac)


# -- wiring -------------------------------------------------------------------------


def build_stress_sources(
    http: Http,
    *,
    api_keys: Mapping[str, str] | None = None,
    store: Store | None = None,
    lang: str = "en",
) -> list[FredStressSource | ShortInterestSource | CboeIndexSource]:
    """The stress sources in the default order (docs/DATA_SOURCES.md, "Event
    sources"): FRED, FINRA short interest, Cboe. FRED uses its API when
    ``api_keys["fred"]`` is set and the keyless CSV otherwise."""
    fred_key = ((api_keys or {}).get("fred") or "").strip()
    return [
        FredStressSource(http, api_key=fred_key, lang=lang),
        ShortInterestSource(http, store, lang=lang),
        CboeIndexSource(http, lang=lang),
    ]


def install_host_policies(http: Http) -> None:
    """Rate budgets for the stress hosts (the FRED graph host gets the shared
    ``marketdata.fred.FRED_POLICY`` when a ``FredStressSource`` is built)."""
    for host, policy in HOST_POLICIES.items():
        http.set_policy(host, policy)


__all__ = [
    "CBOE_SERIES",
    "FRED_API_NOTICE",
    "FRED_SERIES",
    "CboeIndexSource",
    "FredStressSource",
    "ShortInterestRow",
    "ShortInterestSource",
    "StressReading",
    "StressSeriesSpec",
    "StressState",
    "alert_severity",
    "apply_alert_rule",
    "build_stress_sources",
    "classify_short_interest",
    "classify_value",
    "evaluate_series",
    "install_host_policies",
    "not_issuer_signal",
    "latest_publication_on_or_before",
    "parse_cboe_history",
    "parse_finra_short_interest",
    "parse_fred_api_observations",
    "parse_fredgraph_response",
    "publication_date",
    "series_event",
    "settlement_dates",
    "stress_dedupe_key",
    "trading_days_between",
]
