"""Dividend and fund-distribution events from Yahoo Finance (via yfinance).

For each held symbol the source reads the distribution history
(``Ticker.history(actions=True)``: ex-date and cash per share, split-adjusted;
funds also carry ``Capital Gains``) and produces:

* one ``DISTRIBUTION`` event per past ex-date inside the query window
  (``date_status = occurred``);
* the next ex-date, when Yahoo already shows one after the last paid ex-date
  (``info["exDividendDate"]``; ``date_status = tentative``, because the research
  did not verify that Yahoo only shows declared dates);
* otherwise a projection from the payment cadence (monthly, quarterly,
  semi-annual, annual), flagged ``date_status = estimated``,
  ``payload["estimated"] = True`` and titled as an estimate.

``Ticker.dividends`` history is used rather than ``info["dividendDate"]``,
which the research found stale (SOXX showed 2016-12-28). A fund that never
distributes (GLD) simply produces nothing.

Dedupe key: ``dist:{symbol}:{ex_date}``. A projected row is keyed by its
projected date, so when the real ex-date differs the service has to retire the
estimated row (see the module notes in the build report).

Severity rule table (fixed):

======================================================  ========
past ex-date, amount within 25% of the recent median     info
past ex-date with a capital-gain distribution            low
past ex-date, amount >= 125% of the recent median        low
past ex-date, amount <= 75% of the recent median (cut)   medium
upcoming ex-date shown by the provider                   low
projected ex-date                                        info
======================================================  ========
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from ..i18n import Text, tr
from ..marketdata.yahoo import default_cache_dir, yfinance_cache_dir
from ..models import Model
from .base import EventQuery, SourceError
from .earnings import (
    YahooClient,
    YahooError,
    YahooGate,
    YFinanceClient,
    finite,
    to_utc,
)
from .models import DateStatus, Event, EventSeverity, EventType, Licence, TimeOfDay

SOURCE = "distributions_yahoo"

CUT_RATIO = 0.75  # amount at or below this share of the recent median = a cut
RAISE_RATIO = 1.25  # amount at or above this share = a raise or a special payment

MESSAGES: dict[str, Text] = {
    "title.dividend": {
        "en": "{symbol} ex-dividend date: {amount} per share",
        "zh": "{symbol} 除息日：每股 {amount}",
    },
    "title.capital_gain": {
        "en": "{symbol} ex-date for a capital gain distribution of {amount} per share",
        "zh": "{symbol} 资本利得分配除息日：每股 {amount}",
    },
    "title.both": {
        "en": "{symbol} ex-date: dividend {dividend} and capital gain {capital_gain} per share",
        "zh": "{symbol} 除息日：每股股息 {dividend}，资本利得 {capital_gain}",
    },
    "title.upcoming": {
        "en": "{symbol} upcoming ex-dividend date",
        "zh": "{symbol} 即将除息",
    },
    "title.projected": {
        "en": "{symbol} estimated ex-dividend date (projected from {cadence} payments)",
        "zh": "{symbol} 预计除息日（按{cadence}派息规律推算，非公司公告）",
    },
    "cadence.monthly": {"en": "monthly", "zh": "每月"},
    "cadence.quarterly": {"en": "quarterly", "zh": "每季"},
    "cadence.semiannual": {"en": "semi-annual", "zh": "每半年"},
    "cadence.annual": {"en": "annual", "zh": "每年"},
    "error": {
        "en": "Yahoo Finance distribution data could not be read for {symbols}: {reason}",
        "zh": "无法读取 {symbols} 的 Yahoo Finance 分红数据：{reason}",
    },
}

# name, months between payments, accepted median interval in days, minimum intervals
_CADENCES: tuple[tuple[str, int, tuple[float, float], int], ...] = (
    ("monthly", 1, (24.0, 38.0), 3),
    ("quarterly", 3, (80.0, 102.0), 3),
    ("semiannual", 6, (165.0, 200.0), 2),
    ("annual", 12, (350.0, 380.0), 2),
)
_DAYS_PER_MONTH = 30.44
_REGULAR_SHARE = 0.75  # share of recent intervals that must fit the cadence
_INTERVAL_TOLERANCE = 0.25  # +-25% of the nominal interval
_MAX_SKIPPED = 1  # projected dates allowed to pass unpaid before we stop projecting


# -- US market calendar (approximation for projections only) ---------------------


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    last = date(year, month + 1, 1) - timedelta(days=1) if month < 12 else date(year, 12, 31)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _easter(year: int) -> date:
    """Gregorian Easter Sunday (anonymous Gregorian algorithm)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month, day = divmod(h + l_ - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _observed(d: date) -> date:
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def us_market_holidays(year: int) -> set[date]:
    """Regular NYSE full-day holidays for ``year``. Special closures (national days
    of mourning, weather) are not included; this only nudges projected dates."""
    days = {
        _nth_weekday(year, 1, 0, 3),  # Martin Luther King Jr. Day
        _nth_weekday(year, 2, 0, 3),  # Washington's Birthday
        _easter(year) - timedelta(days=2),  # Good Friday
        _last_weekday(year, 5, 0),  # Memorial Day
        _observed(date(year, 6, 19)),  # Juneteenth
        _observed(date(year, 7, 4)),  # Independence Day
        _nth_weekday(year, 9, 0, 1),  # Labor Day
        _nth_weekday(year, 11, 3, 4),  # Thanksgiving
        _observed(date(year, 12, 25)),  # Christmas
    }
    new_year = date(year, 1, 1)
    if new_year.weekday() == 6:
        days.add(new_year + timedelta(days=1))
    elif new_year.weekday() != 5:  # NYSE does not close on Dec 31 for a Saturday Jan 1
        days.add(new_year)
    return days


def next_business_day(d: date) -> date:
    """``d`` itself if it is a weekday and not a regular holiday, else the next one."""
    while d.weekday() >= 5 or d in us_market_holidays(d.year):
        d += timedelta(days=1)
    return d


def _is_business_day(d: date) -> bool:
    return d.weekday() < 5 and d not in us_market_holidays(d.year)


def business_day_in_month(d: date) -> date:
    """The next business day from ``d``, or the previous one when moving forward
    would leave ``d``'s month (a month-end payer goes ex earlier, not next month)."""
    forward = next_business_day(d)
    if forward.month == d.month:
        return forward
    back = d
    while not _is_business_day(back):
        back -= timedelta(days=1)
    return back


# -- cadence projection (pure) ------------------------------------------------------


class CadenceProjection(Model):
    cadence: str  # "monthly" | "quarterly" | "semiannual" | "annual"
    step_months: int
    next_ex_date: date
    day_of_month: int  # typical day the fund goes ex
    basis_ex_dates: list[date]  # the history the projection is based on (newest last)
    amount_estimate: float | None = None  # the last amount, repeated
    skipped: int = 0  # projected dates that passed without a recorded distribution


def _month_date(year: int, month: int, day: int) -> date:
    index = year * 12 + month - 1
    year, month = index // 12, index % 12 + 1
    last = (date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)).day
    return date(year, month, min(day, last))


def project_next_ex_date(
    ex_dates: Sequence[date],
    today: date,
    *,
    amounts: Sequence[float | None] | None = None,
    max_history: int = 9,
) -> CadenceProjection | None:
    """Project the next ex-date on or after ``today`` from past ex-dates.

    The cadence is the one whose interval range contains the median of the last
    ``max_history - 1`` intervals, provided at least 75% of those intervals are
    within 25% of the nominal interval. The projected day of month is the median
    day of the last four ex-dates (so "first business day" payers stay on the 1st),
    then moved to the next business day (or the previous one at a month end, see
    ``business_day_in_month``). Returns ``None`` when the history is too
    short or irregular, or when more than one projected date already passed with
    nothing recorded (the pattern has broken).
    """
    pairs = sorted(
        {d: (amounts[i] if amounts is not None else None) for i, d in enumerate(ex_dates)}.items()
    )
    if len(pairs) < 3:
        return None
    recent = pairs[-max_history:]
    dates = [d for d, _ in recent]
    intervals = [(b - a).days for a, b in zip(dates, dates[1:], strict=False)]
    median_interval = statistics.median(intervals)
    for name, months, (low, high), min_intervals in _CADENCES:
        if not (low <= median_interval <= high) or len(intervals) < min_intervals:
            continue
        nominal = months * _DAYS_PER_MONTH
        fitting = sum(abs(iv - nominal) <= _INTERVAL_TOLERANCE * nominal for iv in intervals)
        if fitting / len(intervals) < _REGULAR_SHARE:
            return None
        day = int(statistics.median(d.day for d in dates[-4:]))
        last = dates[-1]
        step = 1
        candidate = business_day_in_month(_month_date(last.year, last.month + months, day))
        skipped = 0
        while candidate < today:
            skipped += 1
            step += 1
            candidate = business_day_in_month(
                _month_date(last.year, last.month + months * step, day)
            )
        if skipped > _MAX_SKIPPED:
            return None
        return CadenceProjection(
            cadence=name,
            step_months=months,
            next_ex_date=candidate,
            day_of_month=day,
            basis_ex_dates=dates,
            amount_estimate=recent[-1][1],
            skipped=skipped,
        )
    return None


# -- source ----------------------------------------------------------------------------


class DistributionRecord(Model):
    """One ex-date read from the provider's history."""

    ex_date: date
    dividend: float | None = None  # cash per share, split-adjusted
    capital_gain: float | None = None


def parse_actions(frame: pd.DataFrame | None) -> list[DistributionRecord]:
    """Distribution rows of a yfinance ``history(actions=True)`` frame, oldest first.
    Ex-dates are taken in the exchange time zone of the index (never shifted to
    UTC, which would move a midnight New York ex-date to the previous day).
    Raises ``YahooError`` when the frame does not have the expected shape."""
    if frame is None or len(frame) == 0:
        return []
    if "Dividends" not in frame.columns or not isinstance(frame.index, pd.DatetimeIndex):
        raise YahooError("price history has no Dividends column", retryable=False)
    gains = frame["Capital Gains"] if "Capital Gains" in frame.columns else None
    records: dict[date, DistributionRecord] = {}
    for position, stamp in enumerate(frame.index):
        dividend = finite(frame["Dividends"].iloc[position])
        gain = finite(gains.iloc[position]) if gains is not None else None
        dividend = dividend if dividend and dividend > 0 else None
        gain = gain if gain and gain > 0 else None
        if dividend is None and gain is None:
            continue
        ex_date = stamp.date()
        existing = records.get(ex_date)
        if existing is not None:  # two bars on one date: keep the sum
            dividend = (existing.dividend or 0.0) + (dividend or 0.0) or None
            gain = (existing.capital_gain or 0.0) + (gain or 0.0) or None
        records[ex_date] = DistributionRecord(ex_date=ex_date, dividend=dividend, capital_gain=gain)
    return [records[d] for d in sorted(records)]


def _epoch_date(value: Any) -> date | None:
    """Yahoo date-only fields (``exDividendDate``) are epoch seconds at 00:00 UTC of
    the intended date; take the UTC date (1796601600 -> 2026-12-07, a Monday)."""
    moment = to_utc(value)
    return moment.date() if moment is not None else None


def _fmt_amount(amount: float, currency: str | None) -> str:
    text = f"{amount:.4f}".rstrip("0").rstrip(".")
    if currency is None:
        return text
    return f"${text}" if currency.upper() == "USD" else f"{text} {currency.upper()}"


def distribution_severity(
    record: DistributionRecord, previous: Sequence[DistributionRecord]
) -> tuple[EventSeverity, float | None]:
    """Severity of a past distribution and its amount relative to the median of the
    previous (up to three) dividends; see the module table."""
    severity = EventSeverity.LOW if record.capital_gain else EventSeverity.INFO
    prior = [r.dividend for r in previous[-3:] if r.dividend]
    if record.dividend is None or not prior:
        return severity, None
    ratio = record.dividend / statistics.median(prior)
    if ratio <= CUT_RATIO:
        return EventSeverity.MEDIUM, ratio
    if ratio >= RAISE_RATIO:
        return max(severity, EventSeverity.LOW, key=lambda s: s.rank), ratio
    return severity, ratio


class DistributionsSource:
    """Past distributions and the next ex-date for stocks and funds (Yahoo).

    ``requires_consent = True`` (Yahoo terms). Per symbol: one history call, and
    one quote-summary call for symbols that pay. Calls are spaced and retried on
    rate limits; any call that still fails makes ``fetch`` raise ``SourceError``.
    Symbols Yahoo does not know are absent from the result. A rate limit, or
    Yahoo found unreachable by ``gate`` (shared with the Yahoo earnings source),
    stops the fetch: the remaining symbols are reported unchecked.

    ``cache_dir`` is where yfinance keeps its caches; ``None`` means
    ``marketdata.yahoo.default_cache_dir()`` unless the service calls
    ``use_data_folder``. A source without a shared ``gate`` gets its own, reset
    at the start of every fetch.
    """

    name = SOURCE
    requires_consent = True

    def __init__(
        self,
        client: YahooClient | None = None,
        *,
        lang: str = "en",
        history_period: str = "5y",
        spacing_s: float = 1.5,
        max_retries: int = 2,
        backoff_s: float = 5.0,
        sleep: Callable[[float], None] = time.sleep,
        gate: YahooGate | None = None,
        cache_dir: Path | None = None,
    ):
        self._client = client
        self.lang = lang
        self.history_period = history_period
        self.spacing_s = spacing_s
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self._sleep = sleep
        self._own_gate = gate is None
        self.gate = gate if gate is not None else YahooGate(lang=lang)
        self.cache_dir = cache_dir

    @property
    def client(self) -> YahooClient:
        if self._client is None:
            self._client = YFinanceClient(self.cache_dir or default_cache_dir())
        return self._client

    def use_data_folder(self, folder: Path) -> None:
        """Called by the service with the app's data folder: yfinance's caches go below it."""
        self.cache_dir = yfinance_cache_dir(folder)

    def begin_refresh(self) -> None:
        """Called by the service before each refresh: Yahoo is tried again."""
        self.gate.reset()

    def _retry(self, fn: Callable[[], Any]) -> Any:
        return self.gate.call(
            fn, max_retries=self.max_retries, backoff_s=self.backoff_s, sleep=self._sleep
        )

    def fetch(self, query: EventQuery) -> list[Event]:
        if self._own_gate:
            self.gate.reset()
        events: list[Event] = []
        failures: list[str] = []
        unasked: list[str] = []
        reasons: list[str] = []
        symbols = list(dict.fromkeys(s.upper() for s in query.symbols))
        for index, symbol in enumerate(symbols):
            if index and self.spacing_s:
                self._sleep(self.spacing_s)
            try:
                events.extend(self._fetch_symbol(symbol, query))
            except YahooError as exc:
                failures.append(symbol)
                reasons.append(str(exc))
                if exc.rate_limited or exc.unreachable:
                    # Symbols after the stop are never asked: unchecked too.
                    unasked = symbols[index + 1 :]
                    break
        if failures:
            raise SourceError(
                tr(
                    MESSAGES["error"],
                    self.lang,
                    symbols=", ".join(failures),
                    reason="; ".join(dict.fromkeys(reasons)),
                ),
                retryable=True,
                failed_symbols=[*failures, *unasked],
            )
        return events

    def _fetch_symbol(self, symbol: str, query: EventQuery) -> list[Event]:
        frame = self._retry(lambda: self.client.actions_history(symbol, self.history_period))
        records = parse_actions(frame)
        if not records:
            return []
        info = self._retry(lambda: self.client.info(symbol)) or {}
        sec_info = query.info.get(symbol)
        currency = (sec_info.currency if sec_info else None) or info.get("currency")
        return self.build_events(symbol, records, info, query, currency=currency)

    def build_events(
        self,
        symbol: str,
        records: Sequence[DistributionRecord],
        info: Mapping[str, Any],
        query: EventQuery,
        *,
        currency: str | None,
    ) -> list[Event]:
        """Events for one symbol from its parsed history and quote summary (pure)."""
        events: list[Event] = []
        last = records[-1]
        info_ex = _epoch_date(info.get("exDividendDate"))
        info_pay = _epoch_date(info.get("dividendDate"))

        for position, record in enumerate(records):
            if not (query.start <= record.ex_date <= query.end):
                continue
            severity, ratio = distribution_severity(record, records[:position])
            payload: dict[str, Any] = {
                "provider": SOURCE,
                "ex_date": record.ex_date.isoformat(),
                "amount": record.dividend,
                "capital_gain": record.capital_gain,
                "currency": currency,
                "split_adjusted": True,
                "ratio_to_recent_median": None if ratio is None else round(ratio, 4),
            }
            if record is last and info_ex == record.ex_date and info_pay and info_pay >= info_ex:
                payload["pay_date"] = info_pay.isoformat()
            events.append(
                self._event(
                    symbol,
                    record.ex_date,
                    DateStatus.OCCURRED,
                    severity,
                    self._past_title(symbol, record, currency),
                    payload,
                )
            )

        if info_ex is not None and info_ex > last.ex_date and info_ex >= query.today:
            # Yahoo already shows the next ex-date.
            if query.start <= info_ex <= query.end:
                payload = {
                    "provider": SOURCE,
                    "ex_date": info_ex.isoformat(),
                    "amount": None,
                    "amount_estimate": last.dividend,
                    "currency": currency,
                    "pay_date": info_pay.isoformat() if info_pay and info_pay >= info_ex else None,
                    "basis": "provider_reported",
                }
                events.append(
                    self._event(
                        symbol,
                        info_ex,
                        DateStatus.TENTATIVE,
                        EventSeverity.LOW,
                        tr(MESSAGES["title.upcoming"], self.lang, symbol=symbol),
                        payload,
                    )
                )
            return events

        dividends = [r for r in records if r.dividend]
        projection = project_next_ex_date(
            [r.ex_date for r in dividends], query.today, amounts=[r.dividend for r in dividends]
        )
        if projection is not None and query.start <= projection.next_ex_date <= query.end:
            payload = {
                "provider": SOURCE,
                "ex_date": projection.next_ex_date.isoformat(),
                "estimated": True,
                "cadence": projection.cadence,
                "amount": None,
                "amount_estimate": projection.amount_estimate,
                "currency": currency,
                "basis_ex_dates": [d.isoformat() for d in projection.basis_ex_dates[-4:]],
                "skipped_projections": projection.skipped,
                "basis": "cadence_projection",
            }
            cadence = tr(MESSAGES[f"cadence.{projection.cadence}"], self.lang)
            events.append(
                self._event(
                    symbol,
                    projection.next_ex_date,
                    DateStatus.ESTIMATED,
                    EventSeverity.INFO,
                    tr(MESSAGES["title.projected"], self.lang, symbol=symbol, cadence=cadence),
                    payload,
                )
            )
        return events

    def _past_title(self, symbol: str, record: DistributionRecord, currency: str | None) -> str:
        if record.dividend and record.capital_gain:
            return tr(
                MESSAGES["title.both"],
                self.lang,
                symbol=symbol,
                dividend=_fmt_amount(record.dividend, currency),
                capital_gain=_fmt_amount(record.capital_gain, currency),
            )
        if record.capital_gain:
            return tr(
                MESSAGES["title.capital_gain"],
                self.lang,
                symbol=symbol,
                amount=_fmt_amount(record.capital_gain, currency),
            )
        return tr(
            MESSAGES["title.dividend"],
            self.lang,
            symbol=symbol,
            amount=_fmt_amount(record.dividend or 0.0, currency),
        )

    def _event(
        self,
        symbol: str,
        ex_date: date,
        status: DateStatus,
        severity: EventSeverity,
        title: str,
        payload: dict[str, Any],
    ) -> Event:
        if payload.get("amount") and payload.get("capital_gain"):
            subtype = "dividend+capital_gain"
        elif payload.get("capital_gain"):
            subtype = "capital_gain"
        else:
            subtype = "dividend"
        return Event.build(
            dedupe_key=f"dist:{symbol}:{ex_date.isoformat()}",
            type=EventType.DISTRIBUTION,
            subtype=subtype,
            severity=severity,
            symbol=symbol,
            date=ex_date,
            time_of_day=TimeOfDay.UNKNOWN,
            date_status=status,
            title=title,
            url=f"https://finance.yahoo.com/quote/{symbol}/history/",
            source=SOURCE,
            source_ref=f"{symbol}:{ex_date.isoformat()}",
            licence=Licence.PERSONAL_USE,
            payload=payload,
        )
