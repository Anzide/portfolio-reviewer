"""Earnings calendar sources.

Three providers produce the same normalized rows (``EventType.EARNINGS``):

* ``EarningsYahooSource`` (``earnings_yahoo``, default, needs the one-time Yahoo
  consent): upcoming date, time of day, the confirmed / estimated flag, the
  consensus estimate and the last reported quarters with their surprise.
* ``EarningsAlphaVantageSource`` (``earnings_alphavantage``, only with a user
  key): one whole-market calendar call per day, filtered to the holdings.
* ``EarningsFinnhubSource`` (``earnings_finnhub``, only with a user key):
  calendar with before / after market flag plus the last four surprises.

Every row is keyed ``earn:{cik or symbol}:{fiscal_period}`` where the fiscal
period is the fiscal quarter end as ``YYYY-MM`` (see ``events/models.py``). The
report date is deliberately not part of the key, so an estimated date that
later becomes confirmed, and then "occurred", updates one row.

Fiscal periods: providers that print a fiscal quarter end (Alpha Vantage
``fiscalDateEnding``, Finnhub ``period``) are used as given, snapped to the
nearest month end because 52/53-week fiscal years end a few days off the month
end (NVDA's quarter "ended 2026-10-25"; Yahoo reports it as 2026-10-31). When a
provider only gives a report date, the period is the latest quarter end of the
company's own quarter cycle before that date (``fiscal_period_basis = "cycle"``),
or of calendar quarters when the cycle is unknown (``"calendar_assumed"``, which
the payload says so the merge step and the UI can treat it as weak).

Surprises are stored per provider in ``payload["surprises"][provider]`` and are
never compared across providers: the research found Nasdaq at -27.9% and Yahoo
at -10.5% for the same GOOG quarter because their EPS bases differ.
``surprise_frac`` is a fraction (-0.1053 = -10.53%).

Severity rule table (fixed, not model-generated):

=====================================  ========
scheduled report (any date status)     medium
reported, |surprise| < 10%             medium
reported, |surprise| >= 10%            high
=====================================  ========
"""

from __future__ import annotations

import csv
import io
import logging
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from datetime import time as dtime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
from zoneinfo import ZoneInfo

import pandas as pd

from ..i18n import Text, tr
from ..marketdata.yahoo import default_cache_dir, use_private_yfinance_cache, yfinance_cache_dir
from ..net import HostPolicy, Http, HttpError, redact
from .base import EventQuery, SourceError
from .models import DateStatus, Event, EventSeverity, EventType, Licence, TimeOfDay

log = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")

SOURCE_YAHOO = "earnings_yahoo"
SOURCE_ALPHAVANTAGE = "earnings_alphavantage"
SOURCE_FINNHUB = "earnings_finnhub"

# Surprise at or beyond this fraction makes a reported quarter "high" severity.
LARGE_SURPRISE_FRAC = 0.10

ALPHAVANTAGE_URL = "https://www.alphavantage.co/query"
FINNHUB_URL = "https://finnhub.io/api/v1"

# Rate budgets for the keyed providers. Finnhub free plan: 60 calls/minute plus
# 30/second [DOCS]. Alpha Vantage free keys: 25 calls/day; this module makes one.
HOST_POLICIES: dict[str, HostPolicy] = {
    "alphavantage.co": HostPolicy(min_interval_s=1.0, max_per_minute=5),
    "finnhub.io": HostPolicy(min_interval_s=0.1, max_per_minute=55),
}

MESSAGES: dict[str, Text] = {
    "title.scheduled": {
        "en": "{symbol} earnings for the quarter ending {period}",
        "zh": "{symbol} 财报（截至 {period} 的季度）",
    },
    "title.estimated": {
        "en": "{symbol} earnings for the quarter ending {period} (estimated date)",
        "zh": "{symbol} 财报（截至 {period} 的季度，日期为预计）",
    },
    "title.reported": {
        "en": "{symbol} reported earnings for the quarter ending {period}",
        "zh": "{symbol} 已发布截至 {period} 的季度财报",
    },
    "error.yahoo": {
        "en": "Yahoo Finance earnings data could not be read for {symbols}: {reason}",
        "zh": "无法读取 {symbols} 的 Yahoo Finance 财报数据：{reason}",
    },
    "error.yahoo_unreachable": {
        "en": (
            "Yahoo Finance could not be reached ({error}); the remaining Yahoo requests "
            "of this run are skipped"
        ),
        "zh": "无法连接 Yahoo Finance（{error}），本次其余的 Yahoo 请求已跳过",
    },
    "error.av_message": {
        "en": "Alpha Vantage refused the earnings calendar request: {reason}",
        "zh": "Alpha Vantage 拒绝了财报日历请求：{reason}",
    },
    "error.av_malformed": {
        "en": (
            "Alpha Vantage returned a malformed earnings calendar ({reason}); this usually "
            "means the daily quota is used up or the key was refused"
        ),
        "zh": "Alpha Vantage 返回的财报日历格式不对（{reason}），通常是当日额度已用完或密钥被拒绝",
    },
    "error.http": {
        "en": "{provider} could not be reached: {reason}",
        "zh": "无法连接 {provider}：{reason}",
    },
    "error.finnhub_message": {
        "en": "Finnhub refused the request: {reason}",
        "zh": "Finnhub 拒绝了请求：{reason}",
    },
    "error.finnhub_shape": {
        "en": "Finnhub returned an unexpected response for {symbol}: {reason}",
        "zh": "Finnhub 对 {symbol} 的返回内容不符合预期：{reason}",
    },
}


# -- small shared helpers (also used by events.distributions) ----------------


def finite(value: Any) -> float | None:
    """``value`` as a float, or ``None`` when missing, non-numeric, NaN or infinite."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        text = value.strip().replace(",", "")
        if not text or text in {"-", "None", "null", "NaN"}:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
    else:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
    return number if math.isfinite(number) else None


def to_utc(value: Any) -> datetime | None:
    """Parse a provider timestamp: Unix epoch seconds (what yfinance 1.8.0 returns),
    an ISO string, or a datetime. Naive datetimes are taken as UTC."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return None
        value = value.to_pydatetime()
    if isinstance(value, datetime):
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    if isinstance(value, int | float):
        if not math.isfinite(value) or value <= 0:
            return None
        return datetime.fromtimestamp(float(value), UTC)
    if isinstance(value, str) and value.strip():
        text = value.strip()
        if text.isdigit():
            return datetime.fromtimestamp(int(text), UTC)
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
    return None


def classify_time_of_day(local: dtime) -> TimeOfDay:
    """New York wall-clock time -> session bucket: before 09:30 is before the open,
    16:00 or later is after the close, anything else is during the session."""
    if local < dtime(9, 30):
        return TimeOfDay.BMO
    if local >= dtime(16, 0):
        return TimeOfDay.AMC
    return TimeOfDay.INTRADAY


def month_end(year: int, month: int) -> date:
    if month == 12:
        return date(year, 12, 31)
    return date(year, month + 1, 1) - timedelta(days=1)


def add_months_to_month_end(d: date, months: int) -> date:
    """Month end ``months`` after the month of ``d`` (negative goes back)."""
    index = d.year * 12 + (d.month - 1) + months
    return month_end(index // 12, index % 12 + 1)


def snap_to_month_end(d: date) -> date:
    """Nearest month end. 52/53-week fiscal quarters end a few days either side of
    a month end (2026-10-25 -> 2026-10-31, 2027-02-01 -> 2027-01-31)."""
    previous = d.replace(day=1) - timedelta(days=1)
    current = month_end(d.year, d.month)
    return previous if (d - previous) < (current - d) else current


def infer_fiscal_period(report_date: date, quarter_end_anchor: date | None) -> tuple[str, str]:
    """Fiscal quarter (``YYYY-MM``) that a report on ``report_date`` covers.

    It is the latest quarter end strictly before the report date, on the company's
    own quarter cycle taken from ``quarter_end_anchor`` (any known fiscal quarter
    end). Returns ``(period, basis)`` with basis ``"cycle"``, or
    ``"calendar_assumed"`` when no anchor is known and calendar quarters are assumed.
    """
    if quarter_end_anchor is not None:
        residue = snap_to_month_end(quarter_end_anchor).month % 3
        basis = "cycle"
    else:
        residue = 0  # March, June, September, December
        basis = "calendar_assumed"
    candidate = month_end(report_date.year, report_date.month)
    while candidate >= report_date or candidate.month % 3 != residue:
        candidate = add_months_to_month_end(candidate, -1)
    return f"{candidate:%Y-%m}", basis


def normalize_cik(value: str | int | None) -> str | None:
    """``1652044`` / ``"CIK0001652044"`` -> ``"0001652044"`` (the SEC's 10-digit
    form, as ``sec_edgar`` keys its rows); ``None`` for anything that is not a CIK."""
    text = str(value if value is not None else "").strip().upper().removeprefix("CIK")
    if not text.isdigit() or len(text) > 10:
        return None
    return text.zfill(10)


def earnings_dedupe_key(symbol: str, cik: str | None, fiscal_period: str) -> str:
    """``earn:{cik or symbol}:{fiscal_period}``; issuer-level so share classes merge.
    The CIK is zero-padded so every provider's row meets the SEC cadence row."""
    return f"earn:{normalize_cik(cik) or symbol.upper()}:{fiscal_period}"


def earnings_severity(surprise_frac: float | None, reported: bool) -> EventSeverity:
    if reported and surprise_frac is not None and abs(surprise_frac) >= LARGE_SURPRISE_FRAC:
        return EventSeverity.HIGH
    return EventSeverity.MEDIUM


@dataclass
class IssuerGroup:
    """Held symbols that are one issuer (GOOG and GOOGL share CIK 1652044)."""

    primary: str
    symbols: list[str]
    cik: str | None

    @property
    def label(self) -> str:
        return "/".join(self.symbols)


def issuer_groups(query: EventQuery, *, skip_funds: bool = True) -> list[IssuerGroup]:
    """Group held symbols by CIK (when known) so an issuer is fetched once. Funds
    (``SecurityInfo.is_fund``) have no earnings and are skipped."""
    groups: dict[str, IssuerGroup] = {}
    for raw in query.symbols:
        symbol = raw.upper()
        info = query.info.get(symbol)
        if skip_funds and info is not None and info.is_fund:
            continue
        cik = normalize_cik(info.cik) if info is not None else None
        key = f"cik:{cik}" if cik else f"sym:{symbol}"
        if key in groups:
            if symbol not in groups[key].symbols:
                groups[key].symbols.append(symbol)
        else:
            groups[key] = IssuerGroup(primary=symbol, symbols=[symbol], cik=cik)
    return list(groups.values())


def _title(lang: str, status: DateStatus, label: str, period: str) -> str:
    if status is DateStatus.OCCURRED:
        key = "title.reported"
    elif status is DateStatus.ESTIMATED:
        key = "title.estimated"
    else:
        key = "title.scheduled"
    return tr(MESSAGES[key], lang, symbol=label, period=period)


def _in_window(d: date, query: EventQuery) -> bool:
    return query.start <= d <= query.end


def _round(value: float | None, digits: int = 6) -> float | None:
    return None if value is None else round(value, digits)


# -- Yahoo seam ----------------------------------------------------------------


class YahooError(Exception):
    """A Yahoo call failed. ``retryable`` is True for rate limits and transport errors.
    ``transport`` is True when Yahoo did not answer at all (network down, timeout,
    connection refused) or answered with a server error; ``unreachable`` is True
    when ``YahooGate`` has stopped calling Yahoo for the rest of the run."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = True,
        rate_limited: bool = False,
        transport: bool = False,
        unreachable: bool = False,
    ):
        super().__init__(message)
        self.retryable = retryable
        self.rate_limited = rate_limited
        self.transport = transport
        self.unreachable = unreachable


@runtime_checkable
class YahooClient(Protocol):
    """The few yfinance calls the event sources need. Implementations return ``None``
    when Yahoo does not cover the symbol (normal for ETFs) and raise ``YahooError``
    when the call failed; they never return a silently empty result for a failure."""

    def info(self, symbol: str) -> Mapping[str, Any] | None:
        """``Ticker.get_info()``: has ``earningsTimestampStart/End`` (epoch seconds),
        ``isEarningsDateEstimate``, ``mostRecentQuarter``, ``exDividendDate``..."""
        ...

    def earnings_dates(self, symbol: str) -> pd.DataFrame | None:
        """``Ticker.get_earnings_dates()``: index = tz-aware report datetimes, columns
        ``EPS Estimate``, ``Reported EPS``, ``Surprise(%)``."""
        ...

    def actions_history(self, symbol: str, period: str) -> pd.DataFrame | None:
        """Daily bars with actions: columns include ``Close``, ``Dividends`` and,
        for funds, ``Capital Gains``; index = tz-aware ex-dates."""
        ...


# Exception class names (anywhere in the exception's class hierarchy) that mean
# Yahoo was not reached: curl_cffi's DNSError, SSLError and ProxyError derive
# from its ConnectionError / RequestException, so the whole hierarchy is checked.
_TRANSIENT_ERRORS = {
    "Timeout",
    "TimeoutError",
    "ConnectionError",
    "ConnectTimeout",
    "ReadTimeout",
    "ChunkedEncodingError",
    "RemoteDisconnected",
    "CurlError",
    "RequestException",
}


def _is_transport_error(exc: BaseException) -> bool:
    """Whether ``exc`` (raised without an HTTP response) means Yahoo was not reached."""
    if isinstance(exc, TimeoutError | ConnectionError):
        return True
    return any(cls.__name__ in _TRANSIENT_ERRORS for cls in type(exc).__mro__)


class YFinanceClient:
    """Real ``YahooClient`` backed by yfinance.

    yfinance hides exceptions by default and returns empty results on failure,
    which would turn an outage into "no earnings" / "no dividends". The
    constructor switches that off process-wide (``yf.config.debug.hide_exceptions
    = False``) so failures surface and can be reported as a degraded source.

    It also points yfinance's on-disk caches (the time zone of every ticker it
    looks up, Yahoo's session cookie) at ``cache_dir``, owner-only, before
    yfinance first touches them (``marketdata.yahoo.use_private_yfinance_cache``);
    otherwise they would land in the user's shared cache folder.
    """

    def __init__(self, cache_dir: Path) -> None:
        use_private_yfinance_cache(cache_dir)
        import yfinance as yf

        yf.config.debug.hide_exceptions = False
        self._yf = yf

    def _ticker(self, symbol: str) -> Any:
        try:
            return self._yf.Ticker(symbol)
        except ValueError as exc:  # yfinance rejects some strings as malformed ISINs
            raise _NotCovered(str(exc)) from exc

    def _call(self, symbol: str, fn: Callable[[Any], Any]) -> Any:
        from yfinance.exceptions import YFRateLimitError, YFTickerMissingError

        try:
            return fn(self._ticker(symbol))
        except _NotCovered:
            return None
        except YFTickerMissingError:
            return None
        except YFRateLimitError as exc:
            raise YahooError(redact(str(exc)), retryable=True, rate_limited=True) from exc
        except Exception as exc:
            # With hide_exceptions off, yfinance lets the HTTP client's error through
            # (curl_cffi ``HTTPError``, which carries ``.response``). An unknown or
            # delisted symbol is a 404 from quoteSummary: not covered, not a failure.
            response = getattr(exc, "response", None)
            status = getattr(response, "status_code", None)
            if status == 404:
                return None
            message = redact(f"{type(exc).__name__}: {exc}")
            if status == 429:
                raise YahooError(message, retryable=True, rate_limited=True) from exc
            if isinstance(status, int):
                transient = status >= 500
            else:
                transient = _is_transport_error(exc)
            raise YahooError(message, retryable=transient, transport=transient) from exc

    def info(self, symbol: str) -> Mapping[str, Any] | None:
        data = self._call(symbol, lambda t: t.get_info())
        if data is None:
            return None
        if not isinstance(data, Mapping) or not data:
            raise YahooError("empty quote summary", retryable=True)
        return dict(data)

    def earnings_dates(self, symbol: str) -> pd.DataFrame | None:
        # ``limit`` is not honoured reliably (limit=3 returned 25 rows); callers slice.
        return self._call(symbol, lambda t: t.get_earnings_dates(limit=12))

    def actions_history(self, symbol: str, period: str) -> pd.DataFrame | None:
        frame = self._call(
            symbol,
            lambda t: t.history(period=period, interval="1d", actions=True, auto_adjust=False),
        )
        if frame is None or len(frame) == 0:
            return None  # yfinance answers "possibly delisted" with an empty frame
        return frame


class _NotCovered(Exception):
    pass


def call_with_retry(
    fn: Callable[[], Any],
    *,
    max_retries: int,
    backoff_s: float,
    sleep: Callable[[float], None],
) -> Any:
    """Run a Yahoo call, retrying retryable ``YahooError`` with exponential backoff."""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except YahooError as exc:
            if not exc.retryable or attempt >= max_retries:
                raise
            sleep(backoff_s * (2**attempt))
    raise AssertionError("unreachable")


# Calls in a row that failed with transport errors before Yahoo is left alone
# for the rest of the run.
UNREACHABLE_AFTER = 2


class YahooGate:
    """Stops the Yahoo event sources early when Yahoo cannot be reached.

    yfinance has its own HTTP session, so the circuit breaker in ``net.Http``
    never sees its failures; without this, every symbol of both Yahoo sources
    went through all its retries with the network down. One gate is shared by
    the earnings and the distributions source of a service.

    A call whose attempts all fail with transport errors (``YahooError.transport``)
    starts a streak. While a streak runs, calls get no retries; after
    ``unreachable_after`` such calls in a row the gate refuses every further call
    with an ``unreachable`` error until ``reset``, which the event service calls
    at the start of each refresh. Any answer from Yahoo (data, not covered, a
    rate limit, a refusal) ends the streak.
    """

    def __init__(self, *, lang: str = "en", unreachable_after: int = UNREACHABLE_AFTER):
        self.lang = lang
        self.unreachable_after = unreachable_after
        self._failed_in_row = 0
        self._error: str | None = None

    @property
    def unreachable(self) -> bool:
        return self._error is not None

    def reset(self) -> None:
        self._failed_in_row = 0
        self._error = None

    def _refusal(self) -> YahooError:
        message = tr(MESSAGES["error.yahoo_unreachable"], self.lang, error=self._error or "")
        return YahooError(message, retryable=True, transport=True, unreachable=True)

    def call(
        self,
        fn: Callable[[], Any],
        *,
        max_retries: int,
        backoff_s: float,
        sleep: Callable[[float], None],
    ) -> Any:
        """``call_with_retry(fn, ...)`` unless Yahoo is unreachable for this run."""
        if self._error is not None:
            raise self._refusal()
        retries = 0 if self._failed_in_row else max_retries
        try:
            result = call_with_retry(fn, max_retries=retries, backoff_s=backoff_s, sleep=sleep)
        except YahooError as exc:
            if not exc.transport:
                self._failed_in_row = 0
                raise
            self._failed_in_row += 1
            if self._failed_in_row < self.unreachable_after:
                raise
            self._error = str(exc)
            log.warning("Yahoo Finance unreachable; skipping it for the rest of this run: %s", exc)
            raise self._refusal() from exc
        self._failed_in_row = 0
        return result


# -- Yahoo source ----------------------------------------------------------------


@dataclass
class EarningsDraft:
    """One quarter being assembled from several Yahoo fields before it becomes an Event."""

    period: str
    basis: str
    report_date: date
    status: DateStatus
    time: datetime | None = None
    time_of_day: TimeOfDay = TimeOfDay.UNKNOWN
    eps_estimate: float | None = None
    eps_actual: float | None = None
    surprise_frac: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class EarningsYahooSource:
    """Upcoming and recent earnings from Yahoo Finance via yfinance.

    Yahoo has no official API and its terms forbid automated collection, so the
    source declares ``requires_consent = True``; the event service must not call
    it before the user has acknowledged that once.

    Two calls per issuer (``get_info`` and ``get_earnings_dates``), spaced by
    ``spacing_s`` and retried with backoff on rate limits and timeouts. Any call
    that still fails makes the whole fetch raise ``SourceError``; issuers Yahoo
    does not cover (ETFs, unknown symbols) are simply absent. A rate limit, or
    Yahoo found unreachable by ``gate`` (shared with the distributions source),
    stops the fetch: the remaining issuers are reported unchecked.

    ``cache_dir`` is where yfinance keeps its caches; ``None`` means
    ``marketdata.yahoo.default_cache_dir()`` unless the service calls
    ``use_data_folder``. A source without a shared ``gate`` gets its own, reset
    at the start of every fetch.
    """

    name = SOURCE_YAHOO
    requires_consent = True

    def __init__(
        self,
        client: YahooClient | None = None,
        *,
        lang: str = "en",
        history_quarters: int = 4,
        spacing_s: float = 1.5,
        max_retries: int = 2,
        backoff_s: float = 5.0,
        sleep: Callable[[float], None] = time.sleep,
        gate: YahooGate | None = None,
        cache_dir: Path | None = None,
    ):
        self._client = client
        self.lang = lang
        self.history_quarters = history_quarters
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

    def fetch(self, query: EventQuery) -> list[Event]:
        if self._own_gate:
            self.gate.reset()
        events: list[Event] = []
        failures: list[str] = []
        reasons: list[str] = []
        groups = issuer_groups(query)
        unchecked: list[str] = []
        for index, group in enumerate(groups):
            if index and self.spacing_s:
                self._sleep(self.spacing_s)
            try:
                events.extend(self._fetch_group(group, query))
            except YahooError as exc:
                failures.append(group.primary)
                unchecked.extend(group.symbols)
                reasons.append(str(exc))
                if exc.rate_limited or exc.unreachable:
                    # More calls now only extend the block, or cannot get through.
                    unchecked.extend(s for g in groups[index + 1 :] for s in g.symbols)
                    break
        if failures:
            raise SourceError(
                tr(
                    MESSAGES["error.yahoo"],
                    self.lang,
                    symbols=", ".join(failures),
                    reason="; ".join(dict.fromkeys(reasons)),
                ),
                retryable=True,
                failed_symbols=unchecked,
            )
        return events

    def _retry(self, fn: Callable[[], Any]) -> Any:
        return self.gate.call(
            fn, max_retries=self.max_retries, backoff_s=self.backoff_s, sleep=self._sleep
        )

    def _fetch_group(self, group: IssuerGroup, query: EventQuery) -> list[Event]:
        symbol = group.primary
        info = self._retry(lambda: self.client.info(symbol))
        if info is None:
            return []
        quote_type = str(info.get("quoteType") or "").upper()
        if quote_type in {"ETF", "MUTUALFUND", "INDEX", "CURRENCY", "CRYPTOCURRENCY"}:
            return []  # no earnings for funds; Yahoo answers them with 404 noise
        frame = self._retry(lambda: self.client.earnings_dates(symbol))
        drafts = self.build_drafts(info, frame, query.today)
        return [
            self._event(group, draft) for draft in drafts if _in_window(draft.report_date, query)
        ]

    # Public so tests and the SEC-cadence fallback can reuse the parsing.
    def build_drafts(
        self, info: Mapping[str, Any], frame: pd.DataFrame | None, today: date
    ) -> list[EarningsDraft]:
        anchor_dt = to_utc(info.get("mostRecentQuarter"))
        anchor = anchor_dt.date() if anchor_dt else None
        by_period: dict[str, EarningsDraft] = {}

        for when, estimate, actual, surprise_pct in _earnings_rows(frame):
            local = when.astimezone(ET)
            report_date = local.date()
            period, basis = infer_fiscal_period(report_date, anchor)
            duplicates = 0
            if period in by_period:
                kept = by_period[period]
                duplicates = kept.extra.get("duplicate_rows", 0) + 1
                # Rows come newest first. Keep the newest row unless only this older
                # one carries the reported EPS: results must never be shadowed.
                if kept.eps_actual is not None or actual is None:
                    kept.extra["duplicate_rows"] = duplicates
                    continue
            reported = actual is not None or report_date < today
            draft = EarningsDraft(
                period=period,
                basis=basis,
                report_date=report_date,
                status=DateStatus.OCCURRED if reported else DateStatus.ESTIMATED,
                time_of_day=classify_time_of_day(local.time()) if reported else TimeOfDay.UNKNOWN,
                eps_estimate=estimate,
                eps_actual=actual,
                surprise_frac=None if surprise_pct is None else surprise_pct / 100.0,
            )
            if reported and actual is None:
                draft.extra["results_missing"] = True
            if not reported and local.time() == dtime(16, 0):
                draft.extra["time_of_day_hint"] = TimeOfDay.AMC.value
            if duplicates:
                draft.extra["duplicate_rows"] = duplicates
            by_period[period] = draft

        upcoming = self._upcoming_from_info(info, anchor, today)
        if upcoming is not None:
            existing = by_period.get(upcoming.period)
            # A table row for the same quarter wins only when it carries results. A past
            # date without results is a stale estimate once Yahoo shows a newer date.
            if existing is None or existing.eps_actual is None:
                if existing is not None and upcoming.eps_estimate is None:
                    upcoming.eps_estimate = existing.eps_estimate
                by_period[upcoming.period] = upcoming

        history = [
            {
                "fiscal_period": d.period,
                "date": d.report_date.isoformat(),
                "eps_actual": _round(d.eps_actual),
                "eps_estimate": _round(d.eps_estimate),
                "surprise_frac": _round(d.surprise_frac),
            }
            for d in sorted(by_period.values(), key=lambda d: d.report_date, reverse=True)
            if d.status is DateStatus.OCCURRED and d.eps_actual is not None
        ][: self.history_quarters]
        for draft in by_period.values():
            if draft.status is not DateStatus.OCCURRED:
                draft.extra["history"] = {SOURCE_YAHOO: history}
        return sorted(by_period.values(), key=lambda d: d.report_date)

    def _upcoming_from_info(
        self, info: Mapping[str, Any], anchor: date | None, today: date
    ) -> EarningsDraft | None:
        start = to_utc(info.get("earningsTimestampStart"))
        if start is None:
            return None
        end = to_utc(info.get("earningsTimestampEnd")) or start
        local_start = start.astimezone(ET)
        if local_start.date() < today:
            return None  # a stale field; past quarters come from the earnings table
        period, basis = infer_fiscal_period(local_start.date(), anchor)
        flag = info.get("isEarningsDateEstimate")
        draft = EarningsDraft(
            period=period, basis=basis, report_date=local_start.date(), status=DateStatus.ESTIMATED
        )
        if flag is None:
            draft.extra["confirmation_known"] = False
        local_end = end.astimezone(ET)
        if local_end.date() != local_start.date():
            # Yahoo shows a date window, not a date.
            draft.extra["window_start"] = local_start.date().isoformat()
            draft.extra["window_end"] = local_end.date().isoformat()
        elif flag is False:
            draft.status = DateStatus.CONFIRMED
            draft.time = start
            draft.time_of_day = classify_time_of_day(local_start.time())
        elif local_start.time() == dtime(16, 0):
            # 16:00 ET exactly is Yahoo's placeholder for "after the close, time not set".
            draft.extra["time_of_day_hint"] = TimeOfDay.AMC.value
        call = to_utc(info.get("earningsCallTimestampStart"))
        if call is not None and call.astimezone(ET).date() >= local_start.date():
            draft.extra["call_time"] = call.isoformat()
        return draft

    def _event(self, group: IssuerGroup, draft: EarningsDraft) -> Event:
        payload: dict[str, Any] = {
            "provider": SOURCE_YAHOO,
            "fiscal_period": draft.period,
            "fiscal_period_basis": draft.basis,
            "eps_estimate": _round(draft.eps_estimate),
        }
        if draft.status is DateStatus.OCCURRED and draft.eps_actual is not None:
            payload["surprises"] = {
                SOURCE_YAHOO: {
                    "eps_actual": _round(draft.eps_actual),
                    "eps_estimate": _round(draft.eps_estimate),
                    "surprise_frac": _round(draft.surprise_frac),
                    # Yahoo's earnings history labels its numbers "normalized".
                    "eps_basis": "normalized",
                }
            }
        payload.update(draft.extra)
        reported = draft.status is DateStatus.OCCURRED
        return Event.build(
            dedupe_key=earnings_dedupe_key(group.primary, group.cik, draft.period),
            type=EventType.EARNINGS,
            subtype="reported" if reported else "scheduled",
            severity=earnings_severity(draft.surprise_frac, reported),
            symbol=group.primary,
            symbols=group.symbols,
            cik=group.cik,
            date=draft.report_date,
            time=draft.time,
            time_of_day=draft.time_of_day,
            date_status=draft.status,
            title=_title(self.lang, draft.status, group.label, draft.period),
            url=f"https://finance.yahoo.com/quote/{group.primary}/",
            source=SOURCE_YAHOO,
            source_ref=f"{group.primary}:{draft.period}",
            licence=Licence.PERSONAL_USE,
            payload=payload,
        )


_EARNINGS_COLUMNS = ("EPS Estimate", "Reported EPS", "Surprise(%)")


def _earnings_rows(
    frame: pd.DataFrame | None,
) -> list[tuple[datetime, float | None, float | None, float | None]]:
    """``get_earnings_dates`` frame -> ``(utc_time, estimate, actual, surprise_pct)``."""
    if frame is None or len(frame) == 0:
        return []
    missing = [c for c in _EARNINGS_COLUMNS if c not in frame.columns]
    if missing or not isinstance(frame.index, pd.DatetimeIndex):
        raise YahooError(
            f"earnings table has an unexpected shape (missing {missing or 'datetime index'})",
            retryable=False,
        )
    index = frame.index
    if index.tz is None:
        index = index.tz_localize(ET)
    rows = []
    for stamp, (_, row) in zip(index, frame.iterrows(), strict=True):
        if pd.isna(stamp):
            raise YahooError("earnings table has a row without a date", retryable=False)
        rows.append(
            (
                stamp.to_pydatetime().astimezone(UTC),
                finite(row["EPS Estimate"]),
                finite(row["Reported EPS"]),
                finite(row["Surprise(%)"]),
            )
        )
    return rows


# -- Alpha Vantage -----------------------------------------------------------------

_AV_TIME = {"pre-market": TimeOfDay.BMO, "post-market": TimeOfDay.AMC}
_AV_COLUMNS = ("symbol", "name", "reportDate", "fiscalDateEnding", "estimate", "currency")


@dataclass(frozen=True)
class AlphaVantageRow:
    symbol: str
    name: str
    report_date: date
    fiscal_date_ending: date | None
    estimate: float | None
    currency: str | None
    time_of_day: TimeOfDay
    time_raw: str


def normalize_symbol(symbol: str) -> str:
    """Compare tickers across providers: ``BRK.B``, ``BRK-B`` and ``BRK B`` match."""
    return symbol.strip().upper().replace(".", "-").replace(" ", "-").replace("/", "-")


def parse_alphavantage_calendar(text: str) -> list[AlphaVantageRow]:
    """Parse the ``EARNINGS_CALENDAR`` CSV. Raises ``ValueError`` for anything that
    is not a well-formed calendar, including the HTTP 200 refusal that arrives as a
    CSV header followed by the message split into characters (``I,n,f,o,r,m,a``)."""
    body = text.lstrip("﻿").strip()
    if not body:
        raise ValueError("empty body")
    if body.startswith("{"):
        raise ValueError("JSON message instead of CSV")
    reader = csv.reader(io.StringIO(body))
    header = next(reader, [])
    if tuple(h.strip() for h in header[: len(_AV_COLUMNS)]) != _AV_COLUMNS:
        raise ValueError(f"unexpected header {header[:7]!r}")
    has_time = len(header) > len(_AV_COLUMNS) and header[len(_AV_COLUMNS)].strip() == "timeOfTheDay"
    rows: list[AlphaVantageRow] = []
    for line_no, record in enumerate(reader, start=2):
        if not record or all(not cell.strip() for cell in record):
            continue
        if len(record) < len(_AV_COLUMNS):
            raise ValueError(f"line {line_no} has {len(record)} fields")
        try:
            report = date.fromisoformat(record[2].strip())
        except ValueError as exc:
            raise ValueError(f"line {line_no}: report date {record[2]!r} is not a date") from exc
        fiscal_text = record[3].strip()
        try:
            fiscal = date.fromisoformat(fiscal_text) if fiscal_text else None
        except ValueError as exc:
            raise ValueError(f"line {line_no}: fiscal date {fiscal_text!r} is not a date") from exc
        estimate_text = record[4].strip()
        estimate = finite(estimate_text)
        if estimate_text and estimate is None:
            raise ValueError(f"line {line_no}: estimate {estimate_text!r} is not a number")
        time_raw = record[6].strip() if has_time and len(record) > 6 else ""
        rows.append(
            AlphaVantageRow(
                symbol=record[0].strip().upper(),
                name=record[1].strip(),
                report_date=report,
                fiscal_date_ending=fiscal,
                estimate=estimate,
                currency=record[5].strip() or None,
                time_of_day=_AV_TIME.get(time_raw.lower(), TimeOfDay.UNKNOWN),
                time_raw=time_raw,
            )
        )
    return rows


def _json_message(text: str) -> str | None:
    """The text of an Alpha Vantage JSON refusal (``Information`` / ``Note`` /
    ``Error Message``), or ``None`` if ``text`` is not one."""
    import json

    body = text.lstrip("﻿").strip()
    if not body.startswith("{"):
        return None
    try:
        data = json.loads(body)
    except ValueError:
        return "unreadable JSON message"
    if isinstance(data, dict):
        for key in ("Error Message", "Information", "Note"):
            if key in data:
                return str(data[key])
        return ", ".join(sorted(str(k) for k in data)) or "empty JSON object"
    return "unexpected JSON"


class EarningsAlphaVantageSource:
    """Whole-market earnings calendar from Alpha Vantage (user key, 25 calls/day).

    One ``EARNINGS_CALENDAR`` call per calendar day, kept in memory and filtered to
    the holdings; a failed call never replaces the last good calendar. Dates are
    estimates (no confirmed flag in the CSV) and the calendar has gaps (NVDA was
    missing while inside the window), so an absent symbol proves nothing.
    """

    name = SOURCE_ALPHAVANTAGE
    requires_consent = False

    def __init__(self, http: Http, api_key: str, *, horizon: str = "3month", lang: str = "en"):
        if not api_key:
            raise ValueError("an Alpha Vantage key is required")
        self._http = http
        self._key = api_key
        http.add_secret(api_key)
        self.horizon = horizon
        self.lang = lang
        self._cache: tuple[date, list[AlphaVantageRow]] | None = None

    def calendar(self, today: date) -> list[AlphaVantageRow]:
        if self._cache is not None and self._cache[0] == today:
            return self._cache[1]
        try:
            text = self._http.get_text(
                ALPHAVANTAGE_URL,
                params={
                    "function": "EARNINGS_CALENDAR",
                    "horizon": self.horizon,
                    "apikey": self._key,
                },
            )
        except HttpError as exc:
            raise SourceError(
                tr(
                    MESSAGES["error.http"],
                    self.lang,
                    provider="Alpha Vantage",
                    reason=self._safe(str(exc)),
                ),
                retryable=exc.retryable,
            ) from None
        message = _json_message(text)
        if message is not None:
            raise SourceError(
                tr(MESSAGES["error.av_message"], self.lang, reason=self._safe(message)),
                retryable=False,
            )
        try:
            rows = parse_alphavantage_calendar(text)
            if not rows:
                # The whole-market calendar always lists hundreds of reports; a header
                # with no rows is a refusal or a cut-off body, not "nobody reports".
                raise ValueError("the calendar has a header but no rows")
        except ValueError as exc:
            raise SourceError(
                tr(MESSAGES["error.av_malformed"], self.lang, reason=self._safe(str(exc))),
                retryable=False,
            ) from None
        self._cache = (today, rows)
        return rows

    def _safe(self, text: str) -> str:
        return redact(text, (self._key,))

    def fetch(self, query: EventQuery) -> list[Event]:
        groups = issuer_groups(query)
        if not groups:
            return []
        by_symbol: dict[str, IssuerGroup] = {}
        for group in groups:
            for symbol in group.symbols:
                by_symbol[normalize_symbol(symbol)] = group
        events: dict[str, Event] = {}
        for row in self.calendar(query.today):
            group = by_symbol.get(normalize_symbol(row.symbol))
            if group is None or not _in_window(row.report_date, query):
                continue
            if row.fiscal_date_ending is not None:
                period, basis = f"{snap_to_month_end(row.fiscal_date_ending):%Y-%m}", "provider"
            else:
                period, basis = infer_fiscal_period(row.report_date, None)
            key = earnings_dedupe_key(group.primary, group.cik, period)
            payload: dict[str, Any] = {
                "provider": SOURCE_ALPHAVANTAGE,
                "fiscal_period": period,
                "fiscal_period_basis": basis,
                "eps_estimate": _round(row.estimate),
                "currency": row.currency,
            }
            if row.time_raw and row.time_of_day is TimeOfDay.UNKNOWN:
                payload["time_of_day_raw"] = row.time_raw
            events[key] = Event.build(
                dedupe_key=key,
                type=EventType.EARNINGS,
                subtype="scheduled",
                severity=earnings_severity(None, False),
                symbol=group.primary,
                symbols=group.symbols,
                cik=group.cik,
                date=row.report_date,
                time_of_day=row.time_of_day,
                date_status=DateStatus.ESTIMATED,
                title=_title(self.lang, DateStatus.ESTIMATED, group.label, period),
                source=SOURCE_ALPHAVANTAGE,
                source_ref=f"{row.symbol}:{row.fiscal_date_ending or row.report_date}",
                licence=Licence.PERSONAL_USE,
                payload=payload,
            )
        return sorted(events.values(), key=lambda e: (e.date, e.dedupe_key))


# -- Finnhub -----------------------------------------------------------------------

_FINNHUB_HOUR = {"bmo": TimeOfDay.BMO, "amc": TimeOfDay.AMC, "dmh": TimeOfDay.INTRADAY}


@dataclass(frozen=True)
class FinnhubSurprise:
    period: date  # fiscal quarter end as printed
    year: int | None
    quarter: int | None
    actual: float | None
    estimate: float | None
    surprise_pct: float | None


class EarningsFinnhubSource:
    """Earnings calendar (with ``bmo``/``amc``/``dmh``) and the last four surprises
    from Finnhub (user key; free plan 60 calls/minute, personal use).

    Two calls per issuer: ``/calendar/earnings`` for ``[start, end]`` and
    ``/stock/earnings`` for the surprises, whose ``period`` dates anchor the fiscal
    quarter of calendar rows (calendar rows only carry fiscal ``year``/``quarter``).
    Finnhub has no confirmed flag, so upcoming dates are ``estimated``.
    """

    name = SOURCE_FINNHUB
    requires_consent = False

    def __init__(self, http: Http, api_key: str, *, lang: str = "en"):
        if not api_key:
            raise ValueError("a Finnhub key is required")
        self._http = http
        self._key = api_key
        http.add_secret(api_key)
        self.lang = lang

    def _get(self, path: str, params: dict[str, Any]) -> Any:
        try:
            data = self._http.get_json(
                f"{FINNHUB_URL}{path}", params={**params, "token": self._key}
            )
        except HttpError as exc:
            raise SourceError(
                tr(
                    MESSAGES["error.http"],
                    self.lang,
                    provider="Finnhub",
                    reason=self._safe(str(exc)),
                ),
                retryable=exc.retryable,
            ) from None
        if isinstance(data, dict) and "error" in data:
            raise SourceError(
                tr(
                    MESSAGES["error.finnhub_message"],
                    self.lang,
                    reason=self._safe(str(data["error"])),
                ),
                retryable=False,
            )
        return data

    def _safe(self, text: str) -> str:
        return redact(text, (self._key,))

    def _shape_error(self, symbol: str, reason: str) -> SourceError:
        return SourceError(
            tr(MESSAGES["error.finnhub_shape"], self.lang, symbol=symbol, reason=reason),
            retryable=False,
        )

    def surprises(self, symbol: str) -> list[FinnhubSurprise]:
        data = self._get("/stock/earnings", {"symbol": symbol})
        if not isinstance(data, list):
            raise self._shape_error(symbol, "surprises are not a list")
        out = []
        for row in data:
            if not isinstance(row, dict):
                raise self._shape_error(symbol, "surprise row is not an object")
            try:
                period = date.fromisoformat(str(row.get("period")))
            except ValueError:
                raise self._shape_error(symbol, f"period {row.get('period')!r}") from None
            out.append(
                FinnhubSurprise(
                    period=period,
                    year=_int_or_none(row.get("year")),
                    quarter=_int_or_none(row.get("quarter")),
                    actual=finite(row.get("actual")),
                    estimate=finite(row.get("estimate")),
                    surprise_pct=finite(row.get("surprisePercent")),
                )
            )
        return sorted(out, key=lambda s: s.period, reverse=True)

    def calendar(self, symbol: str, start: date, end: date) -> list[dict[str, Any]]:
        data = self._get(
            "/calendar/earnings",
            {"from": start.isoformat(), "to": end.isoformat(), "symbol": symbol},
        )
        if not isinstance(data, dict):
            raise self._shape_error(symbol, "calendar is not an object")
        rows = data.get("earningsCalendar")
        if rows is None:
            rows = []  # Finnhub omits the list when there is nothing in the range
        if not isinstance(rows, list):
            raise self._shape_error(symbol, "earningsCalendar is not a list")
        parsed = []
        for row in rows:
            if not isinstance(row, dict):
                raise self._shape_error(symbol, "calendar row is not an object")
            try:
                report = date.fromisoformat(str(row.get("date")))
            except ValueError:
                raise self._shape_error(symbol, f"date {row.get('date')!r}") from None
            parsed.append({**row, "_date": report})
        return parsed

    def fetch(self, query: EventQuery) -> list[Event]:
        events: list[Event] = []
        for group in issuer_groups(query):
            surprises = self.surprises(group.primary)
            for row in self.calendar(group.primary, query.start, query.end):
                if normalize_symbol(str(row.get("symbol") or group.primary)) != normalize_symbol(
                    group.primary
                ):
                    continue
                if _in_window(row["_date"], query):
                    events.append(self._event(group, row, surprises, query.today))
        return events

    def _event(
        self,
        group: IssuerGroup,
        row: dict[str, Any],
        surprises: list[FinnhubSurprise],
        today: date,
    ) -> Event:
        report: date = row["_date"]
        year, quarter = _int_or_none(row.get("year")), _int_or_none(row.get("quarter"))
        period, basis = _finnhub_period(report, year, quarter, surprises)
        actual = finite(row.get("epsActual"))
        estimate = finite(row.get("epsEstimate"))
        reported = actual is not None or report < today
        status = DateStatus.OCCURRED if reported else DateStatus.ESTIMATED
        payload: dict[str, Any] = {
            "provider": SOURCE_FINNHUB,
            "fiscal_period": period,
            "fiscal_period_basis": basis,
            "eps_estimate": _round(estimate),
            "revenue_estimate": _round(finite(row.get("revenueEstimate")), 2),
        }
        surprise_frac: float | None = None
        if actual is not None:
            match = next(
                (s for s in surprises if f"{snap_to_month_end(s.period):%Y-%m}" == period), None
            )
            if match is not None and match.surprise_pct is not None:
                surprise_frac = match.surprise_pct / 100.0
                computed = False
            elif estimate:
                surprise_frac = (actual - estimate) / abs(estimate)
                computed = True
            else:
                computed = False
            payload["surprises"] = {
                SOURCE_FINNHUB: {
                    "eps_actual": _round(actual),
                    "eps_estimate": _round(estimate),
                    "surprise_frac": _round(surprise_frac),
                    "surprise_computed": computed,
                    "eps_basis": "unknown",
                    "revenue_actual": _round(finite(row.get("revenueActual")), 2),
                }
            }
        elif reported:
            payload["results_missing"] = True
        if not reported and surprises:
            payload["history"] = {
                SOURCE_FINNHUB: [
                    {
                        "fiscal_period": f"{snap_to_month_end(s.period):%Y-%m}",
                        "eps_actual": _round(s.actual),
                        "eps_estimate": _round(s.estimate),
                        "surprise_frac": _round(
                            None if s.surprise_pct is None else s.surprise_pct / 100.0
                        ),
                    }
                    for s in surprises[:4]
                ]
            }
        hour = str(row.get("hour") or "").lower()
        return Event.build(
            dedupe_key=earnings_dedupe_key(group.primary, group.cik, period),
            type=EventType.EARNINGS,
            subtype="reported" if reported else "scheduled",
            severity=earnings_severity(surprise_frac, reported),
            symbol=group.primary,
            symbols=group.symbols,
            cik=group.cik,
            date=report,
            time_of_day=_FINNHUB_HOUR.get(hour, TimeOfDay.UNKNOWN),
            date_status=status,
            title=_title(self.lang, status, group.label, period),
            source=SOURCE_FINNHUB,
            source_ref=f"{group.primary}:{year}Q{quarter}" if year and quarter else group.primary,
            licence=Licence.PERSONAL_USE,
            payload=payload,
        )


def _int_or_none(value: Any) -> int | None:
    number = finite(value)
    return None if number is None else int(number)


def _finnhub_period(
    report: date, year: int | None, quarter: int | None, surprises: Sequence[FinnhubSurprise]
) -> tuple[str, str]:
    """Fiscal period of a Finnhub calendar row. With a surprise row whose fiscal
    ``year``/``quarter`` and ``period`` date are known, the offset in quarters gives
    the exact period; otherwise infer from the report date on the known cycle."""
    anchor = next((s for s in surprises if s.year and s.quarter), None)
    if anchor is not None and year and quarter and anchor.year and anchor.quarter:
        offset = (year - anchor.year) * 4 + (quarter - anchor.quarter)
        period = add_months_to_month_end(snap_to_month_end(anchor.period), 3 * offset)
        return f"{period:%Y-%m}", "provider"
    return infer_fiscal_period(report, surprises[0].period if surprises else None)


# -- wiring ---------------------------------------------------------------------------


def build_earnings_sources(
    http: Http,
    api_keys: Mapping[str, str],
    *,
    lang: str = "en",
    yahoo_client: YahooClient | None = None,
    yahoo_gate: YahooGate | None = None,
) -> list[EarningsYahooSource | EarningsAlphaVantageSource | EarningsFinnhubSource]:
    """The earnings sources for a config: Yahoo always (the service gates it on
    consent), Alpha Vantage and Finnhub only when the user supplied a key in
    ``config.marketdata.api_keys`` (``"alphavantage"``, ``"finnhub"``).
    ``yahoo_gate`` is the ``YahooGate`` the Yahoo source shares with the
    distributions source."""
    sources: list[EarningsYahooSource | EarningsAlphaVantageSource | EarningsFinnhubSource] = [
        EarningsYahooSource(yahoo_client, lang=lang, gate=yahoo_gate)
    ]
    av_key = (api_keys.get("alphavantage") or "").strip()
    if av_key:
        sources.append(EarningsAlphaVantageSource(http, av_key, lang=lang))
    fh_key = (api_keys.get("finnhub") or "").strip()
    if fh_key:
        sources.append(EarningsFinnhubSource(http, fh_key, lang=lang))
    return sources
