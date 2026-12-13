"""Yahoo Finance through ``yfinance``.

Yahoo has no official API and its terms restrict automated access, so this
provider refuses every call (``AuthRequired``) until the user has acknowledged
that once (``config.marketdata.yahoo_consent``).

``yfinance`` sits behind the small ``YahooClient`` seam: ``YFinanceClient`` (and
``use_private_yfinance_cache``, which it calls) is the only code here that
imports it, and tests replace it with a fake. The provider
does all parsing, flagging and retrying, so that logic is tested without the
network.

Quirks handled here (see ``data/research/market-data.md`` section 3.1):

* **Rate limits.** ``yf.download()`` never raises: a 429 turns into an all-NaN
  column and a log line, which reads as "no data". This provider therefore
  calls ``Ticker.history()`` per symbol (in yfinance 1.8 ``download`` is a loop
  over the same per-symbol requests anyway) with ``hide_exceptions`` off, so a
  429 surfaces as ``YFRateLimitError`` -> ``RateLimited``. After the first 429
  it stops calling Yahoo for the rest of the batch (more requests only extend
  the block) and hands back what it already has on ``RateLimited.partial``.
  An all-NaN frame is still checked for and treated as "not covered".
* **Retries.** yfinance retries nothing by default (``retries = 0``, and never a
  429). Transport errors are retried here with exponential backoff; 429 and
  "not covered" are not.
* **Unreachable.** yfinance has its own HTTP session, so the per-host circuit
  breaker in ``net.Http`` never sees it. When ``UNREACHABLE_AFTER`` calls in a
  row have failed with transport errors after their retries (network down,
  proxy refusing), the provider stops calling Yahoo for
  ``UNREACHABLE_PAUSE_S`` and raises ``YahooUnreachable`` (a ``RateLimited``
  with the reason), which makes the service skip Yahoo for the rest of the run.
* **Caches.** yfinance keeps a time-zone cache keyed by ticker, Yahoo cookies
  and an ISIN cache on disk, by default in the user's cache folder
  (``~/Library/Caches/py-yfinance``) where other users can read them.
  ``YFinanceClient`` points them at ``<data folder>/cache/yfinance`` (owner
  only) before the first request.
* **Dates.** Daily bars come back stamped at local midnight of the exchange's
  time zone. The wall-clock date is kept (never converted to UTC first).
  Epoch fields from ``.info`` (``exDividendDate``, ``dividendDate``) are UTC
  midnights and are converted as UTC dates; ``Ticker.calendar`` is never used
  because it converts them in the machine's local zone and lands a day early
  west of UTC.
* **Previous close.** ``fast_info.previousClose`` (last extended-hours trade)
  and chart ``meta.chartPreviousClose`` (close before the requested range) are
  never read. Last and previous close come from the stored daily bars
  (``MarketData.latest_close``).
* **In-progress session.** A bar for today's local date fetched before
  ``SESSION_SETTLED_LOCAL`` is dropped: its "close" is a live price.
* **Sub-unit currencies.** London prices in pence (``GBp``) and similar are
  converted to the main unit.
* **Fund holdings** are Yahoo's top 10 only: flagged ``PARTIAL`` with their
  coverage. Yahoo gives no holdings date, so ``as_of`` is the fetch date and
  ``Provenance.as_of`` is ``None``.
* **Option quotes** with a zero bid, a crossed or wide market, no open interest
  or an implausible IV are flagged ``UNRELIABLE`` (research section 7).
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from datetime import time as dtime
from pathlib import Path
from typing import Any, Protocol
from zoneinfo import ZoneInfo

import pandas as pd

from ..config import Config, default_home
from ..i18n import Text, tr
from ..models import OptionRight
from ..net import Http
from .base import (
    AuthRequired,
    CorporateAction,
    CorporateActionKind,
    Flag,
    FxRate,
    Holding,
    HoldingsSnapshot,
    NotCovered,
    OptionChain,
    OptionQuote,
    PriceSeries,
    Provenance,
    ProviderError,
    RateLimited,
    SecurityInfo,
)
from .classify import classify, country_code

log = logging.getLogger(__name__)

NEW_YORK = ZoneInfo("America/New_York")
# A bar for the current local date is only final after this local time.
SESSION_SETTLED_LOCAL = dtime(18, 0)
# Research: back off at least 15 minutes after a 429 (Yahoo's own advice is
# "try after a while"; more requests only extend the block).
RATE_LIMIT_BACKOFF_S = 900.0
# How long actions seen during a price fetch are reused by ``get_actions``.
ACTIONS_MEMO_S = 600.0
# Calls in a row that failed with transport errors (each after its retries)
# before Yahoo is treated as unreachable, and how long it is then left alone.
UNREACHABLE_AFTER = 2
UNREACHABLE_PAUSE_S = 900.0
# Where yfinance's on-disk caches go, below the app's data folder.
YFINANCE_CACHE_SUBDIR = ("cache", "yfinance")

# Option quote quality thresholds (research section 7).
MAX_RELATIVE_SPREAD = 0.5  # (ask - bid) / mid
MAX_ASK_BID_RATIO = 2.0
MIN_IV = 0.01
MAX_IV = 5.0

# Quote currencies that are a hundredth of the ISO currency.
SUBUNIT_CURRENCIES: dict[str, tuple[str, float]] = {
    "GBp": ("GBP", 100.0),
    "GBX": ("GBP", 100.0),
    "ZAc": ("ZAR", 100.0),
    "ZAC": ("ZAR", 100.0),
    "ILA": ("ILS", 100.0),
}

MESSAGES: dict[str, Text] = {
    "consent": {
        "en": "Yahoo Finance is off until you acknowledge its terms on the settings page "
        "(or with `pfr init`).",
        "zh": "Yahoo Finance 尚未启用：请先在设置页面（或用 `pfr init`）确认其使用条款。",
    },
    "rate_limited": {
        "en": "Yahoo Finance rate-limited the request; it is paused for {minutes} minutes.",
        "zh": "Yahoo Finance 限制了请求频率，暂停 {minutes} 分钟后再试。",
    },
    "failed": {
        "en": "Yahoo Finance request for {symbol} failed after {attempts} attempts: {error}",
        "zh": "Yahoo Finance 请求 {symbol} 在 {attempts} 次尝试后仍然失败：{error}",
    },
    "unreachable": {
        "en": "Yahoo Finance could not be reached ({error}); it is paused for {minutes} minutes.",
        "zh": "无法连接 Yahoo Finance（{error}），暂停 {minutes} 分钟后再试。",
    },
}


# -- the seam ------------------------------------------------------------------


@dataclass
class HistoryResult:
    """``Ticker.history(auto_adjust=False, actions=True)`` plus chart metadata."""

    frame: pd.DataFrame  # Open High Low Close 'Adj Close' Volume Dividends 'Stock Splits' ...
    currency: str | None = None
    timezone: str | None = None  # IANA name, e.g. "America/New_York"


@dataclass
class FundData:
    """``Ticker.funds_data`` pieces the provider uses."""

    top_holdings: pd.DataFrame  # index Symbol; columns Name, 'Holding Percent' (fraction)
    asset_classes: dict[str, float | None] = field(default_factory=dict)
    overview: dict[str, str | None] = field(default_factory=dict)


@dataclass
class RawChain:
    calls: pd.DataFrame | None
    puts: pd.DataFrame | None
    underlying: Mapping[str, Any] | None


class YahooTransientError(ProviderError):
    """A network or server error that is worth retrying."""


class YahooUnreachable(RateLimited):
    """Yahoo could not be reached for several calls in a row. A ``RateLimited``
    so that the service pauses the provider, with the transport error as the
    reason."""


class YahooClient(Protocol):
    """What the provider needs from yfinance. Implementations raise
    ``RateLimited`` for a 429, ``NotCovered`` when Yahoo has no such symbol or
    data, ``YahooTransientError`` for errors worth retrying and
    ``ProviderError`` for anything else."""

    def history(self, symbol: str, start: date, end_exclusive: date) -> HistoryResult: ...

    def info(self, symbol: str) -> Mapping[str, Any]: ...

    def fund_data(self, symbol: str) -> FundData: ...

    def expiries(self, symbol: str) -> Sequence[str]: ...

    def option_chain(self, symbol: str, expiry: str) -> RawChain: ...


class _DropNoFundamentals(logging.Filter):
    """yfinance logs a 404 "No fundamentals data found" for every ETF ``.info``
    call even though the profile fields come back. It is noise."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "No fundamentals data found" not in record.getMessage()


# The folder yfinance's caches were last pointed at in this process.
_yfinance_cache_dir: Path | None = None
_yfinance_cache_lock = threading.Lock()


def yfinance_cache_dir(data_folder: Path) -> Path:
    """Where yfinance's caches go for the app data folder ``data_folder``."""
    return Path(data_folder).joinpath(*YFINANCE_CACHE_SUBDIR)


def default_cache_dir() -> Path:
    """yfinance cache folder below the default data folder (``PFR_HOME``)."""
    return yfinance_cache_dir(default_home())


def use_private_yfinance_cache(folder: Path) -> None:
    """Point yfinance's on-disk caches (time zones per ticker, cookies, ISINs)
    at ``folder``, created readable only by the user. The setting is
    process-wide and must be made before yfinance first touches its caches;
    calling it again with the same folder does nothing."""
    global _yfinance_cache_dir
    from yfinance import cache as yf_cache

    folder = Path(folder)
    with _yfinance_cache_lock:
        if _yfinance_cache_dir == folder:
            return
        # Every folder created here is owner-only, not just the last one.
        for missing in reversed([f for f in (folder, *folder.parents) if not f.exists()]):
            missing.mkdir(mode=0o700, exist_ok=True)
        folder.chmod(0o700)
        yf_cache.set_cache_location(str(folder))
        _yfinance_cache_dir = folder


class YFinanceClient:
    """The real client, used only through the ``YahooClient`` seam.

    It sets ``yfinance.config.debug.hide_exceptions = False`` (process-wide) so
    that errors raise instead of turning into empty frames and log lines, and
    moves yfinance's caches into ``cache_dir`` (``use_private_yfinance_cache``)."""

    def __init__(self, cache_dir: Path, timeout_s: float = 20.0):
        import yfinance as yf

        use_private_yfinance_cache(cache_dir)
        self._yf = yf
        self._timeout_s = timeout_s
        yf.config.debug.hide_exceptions = False
        yf_logger = logging.getLogger("yfinance")
        if not any(isinstance(f, _DropNoFundamentals) for f in yf_logger.filters):
            yf_logger.addFilter(_DropNoFundamentals())

    def history(self, symbol: str, start: date, end_exclusive: date) -> HistoryResult:
        try:
            ticker = self._yf.Ticker(symbol)
            frame = ticker.history(
                start=start.isoformat(),
                end=end_exclusive.isoformat(),
                interval="1d",
                auto_adjust=False,
                actions=True,
                timeout=self._timeout_s,
            )
            meta = ticker.get_history_metadata() or {}
        except Exception as exc:
            raise _translate(exc, symbol) from exc
        return HistoryResult(
            frame=frame,
            currency=meta.get("currency"),
            timezone=meta.get("exchangeTimezoneName"),
        )

    def info(self, symbol: str) -> Mapping[str, Any]:
        try:
            return dict(self._yf.Ticker(symbol).info or {})
        except Exception as exc:
            raise _translate(exc, symbol) from exc

    def fund_data(self, symbol: str) -> FundData:
        try:
            funds = self._yf.Ticker(symbol).funds_data
            return FundData(
                top_holdings=funds.top_holdings,
                asset_classes=dict(funds.asset_classes or {}),
                overview=dict(funds.fund_overview or {}),
            )
        except KeyError as exc:
            # With hide_exceptions off, yfinance re-raises the KeyError for a
            # quoteSummary without fund modules (any stock): no fund data.
            raise NotCovered(f"Yahoo has no fund data for {symbol}") from exc
        except Exception as exc:
            raise _translate(exc, symbol) from exc

    def expiries(self, symbol: str) -> Sequence[str]:
        try:
            return tuple(self._yf.Ticker(symbol).options)
        except Exception as exc:
            raise _translate(exc, symbol) from exc

    def option_chain(self, symbol: str, expiry: str) -> RawChain:
        try:
            chain = self._yf.Ticker(symbol).option_chain(expiry)
        except Exception as exc:
            raise _translate(exc, symbol) from exc
        return RawChain(calls=chain.calls, puts=chain.puts, underlying=chain.underlying)


def _translate(exc: Exception, symbol: str) -> ProviderError:
    """Map a yfinance / curl_cffi exception onto the provider error types."""
    from yfinance import exceptions as yfe

    if isinstance(exc, ProviderError):
        return exc
    if isinstance(exc, yfe.YFRateLimitError):
        return RateLimited(f"Yahoo rate limit ({symbol})", retry_after_s=RATE_LIMIT_BACKOFF_S)
    if isinstance(exc, yfe.YFTickerMissingError | yfe.YFInvalidPeriodError):
        return NotCovered(f"Yahoo has no data for {symbol}: {exc}")
    if isinstance(exc, yfe.YFDataException) and "no fund data" in str(exc).lower():
        return NotCovered(f"Yahoo has no fund data for {symbol}")
    if isinstance(exc, ValueError) and "Expiration" in str(exc):
        return NotCovered(f"Yahoo has no such option expiry for {symbol}")
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status == 429:
        return RateLimited(f"Yahoo rate limit ({symbol})", retry_after_s=RATE_LIMIT_BACKOFF_S)
    if status == 404:
        return NotCovered(f"Yahoo returned 404 for {symbol}")
    if status is not None and 400 <= status < 500 and status not in (401, 408):
        return ProviderError(f"Yahoo returned HTTP {status} for {symbol}")
    if isinstance(exc, KeyError | TypeError | AttributeError | IndexError):
        # A response that did not have the expected shape: retrying will not help.
        return ProviderError(f"Unexpected Yahoo response for {symbol}: {type(exc).__name__}")
    return YahooTransientError(f"{type(exc).__name__} for {symbol}")


# -- the provider ----------------------------------------------------------------


def to_yahoo_symbol(symbol: str) -> str:
    """Broker spelling -> Yahoo spelling. IBKR writes share classes with a space
    (``BRK B``); Yahoo uses a dash (``BRK-B``). Dots are left alone because they
    also mark exchange suffixes (``VOD.L``)."""
    sym = symbol.strip().upper()
    match = re.fullmatch(r"([A-Z]+)[ /]([A-Z])", sym)
    return f"{match.group(1)}-{match.group(2)}" if match else sym


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _epoch_utc_date(value: Any) -> date | None:
    """Yahoo date fields are epoch seconds of UTC midnight: convert in UTC."""
    if value is None:
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(seconds) or seconds <= 0:
        return None
    return datetime.fromtimestamp(seconds, tz=UTC).date()


def _num(value: Any) -> float | None:
    """Float or ``None`` for missing / NaN / infinite / non-numeric."""
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _int(value: Any) -> int | None:
    out = _num(value)
    return int(out) if out is not None else None


def _local_dates(index: pd.Index) -> pd.DatetimeIndex:
    """Exchange-local calendar dates from a yfinance index (tz-aware at local
    midnight, or already naive). Never converts to UTC first."""
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize()


class YahooProvider:
    """Prices, corporate actions, classification, top-10 fund holdings, option
    chains and FX (``EURUSD=X``) from Yahoo Finance."""

    name = "yahoo"
    requires = "consent"  # what the user must provide before it works
    # Lower is tried first; 50 is the default. Yahoo's holdings are a top-10
    # list and its FX is a fallback, so other providers go first for those.
    capability_rank: Mapping[str, int] = {"holdings": 90, "fx": 90}

    def __init__(
        self,
        consent: bool,
        client: YahooClient | None = None,
        *,
        lang: str = "en",
        min_interval_s: float = 1.0,
        max_retries: int = 2,
        backoff_s: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        clock: Callable[[], datetime] = _utc_now,
        cache_dir: Path | None = None,
    ):
        """``cache_dir`` is where yfinance keeps its caches; ``None`` means
        ``default_cache_dir()`` unless the service calls ``use_data_folder``."""
        self._consent = consent
        self._client = client
        self.cache_dir = cache_dir
        self._lang = lang
        self._min_interval_s = min_interval_s
        self._max_retries = max_retries
        self._backoff_s = backoff_s
        self._sleep = sleep
        self._monotonic = monotonic
        self._clock = clock
        self._last_call: float | None = None
        # Transport failures: calls in a row that used up their retries, and
        # the monotonic time until which Yahoo is left alone with the reason.
        self._state_lock = threading.Lock()
        self._failed_in_row = 0
        self._unreachable_until: float | None = None
        self._unreachable_error = ""
        # Actions seen in the last price fetch, so ``get_actions`` right after
        # ``get_daily_bars`` costs no extra request: symbol -> (start, end, actions).
        self._actions_seen: dict[str, tuple[date, date, float, list[CorporateAction]]] = {}

    @classmethod
    def from_config(cls, config: Config, http: Http) -> YahooProvider:
        """``http`` is unused: yfinance needs its own browser-impersonating
        session (plain HTTP clients get 429 from Yahoo)."""
        del http
        return cls(consent=config.marketdata.yahoo_consent, lang=config.general.language)

    def is_configured(self) -> bool:
        return self._consent

    def use_data_folder(self, folder: Path) -> None:
        """Called by the service with the app's data folder (``PFR_HOME``):
        yfinance's caches go below it."""
        self.cache_dir = yfinance_cache_dir(folder)

    # -- plumbing ----------------------------------------------------------

    def _require_consent(self) -> None:
        if not self._consent:
            raise AuthRequired(tr(MESSAGES["consent"], self._lang))

    def _get_client(self) -> YahooClient:
        if self._client is None:
            self._client = YFinanceClient(self.cache_dir or default_cache_dir())
        return self._client

    def _pace(self) -> None:
        if self._min_interval_s <= 0:
            return
        if self._last_call is not None:
            wait = self._last_call + self._min_interval_s - self._monotonic()
            if wait > 0:
                self._sleep(wait)
        self._last_call = self._monotonic()

    def _unreachable(self, error: str, remaining_s: float) -> YahooUnreachable:
        return YahooUnreachable(
            tr(
                MESSAGES["unreachable"],
                self._lang,
                error=error,
                minutes=max(1, round(remaining_s / 60)),
            ),
            retry_after_s=remaining_s,
        )

    def _check_reachable(self) -> None:
        """Raise ``YahooUnreachable`` while Yahoo is left alone."""
        with self._state_lock:
            until = self._unreachable_until
            error = self._unreachable_error
        if until is None:
            return
        remaining = until - self._monotonic()
        if remaining > 0:
            raise self._unreachable(error, remaining)
        with self._state_lock:
            self._unreachable_until = None
            self._failed_in_row = 0

    def _call[T](self, fn: Callable[..., T], *args: Any, symbol: str) -> T:
        """Call the client with pacing and retries on transient errors only.
        Calls that keep failing with transport errors mark Yahoo unreachable."""
        self._check_reachable()
        last: YahooTransientError | None = None
        for attempt in range(self._max_retries + 1):
            self._pace()
            try:
                result = fn(*args)
            except YahooTransientError as exc:
                last = exc
                if attempt < self._max_retries:
                    self._sleep(self._backoff_s * 2**attempt)
                continue
            except ProviderError:
                # Yahoo answered (not covered, rate limit, bad response): it is reachable.
                self._reset_failures()
                raise
            self._reset_failures()
            return result
        assert last is not None
        with self._state_lock:
            self._failed_in_row += 1
            unreachable = self._failed_in_row >= UNREACHABLE_AFTER
            if unreachable:
                self._unreachable_until = self._monotonic() + UNREACHABLE_PAUSE_S
                self._unreachable_error = str(last)
        if unreachable:
            log.warning("Yahoo Finance unreachable, pausing it: %s", last)
            raise self._unreachable(str(last), UNREACHABLE_PAUSE_S)
        raise ProviderError(
            tr(
                MESSAGES["failed"],
                self._lang,
                symbol=symbol,
                attempts=self._max_retries + 1,
                error=str(last),
            )
        )

    def _reset_failures(self) -> None:
        with self._state_lock:
            self._failed_in_row = 0

    def _rate_limited(self, exc: RateLimited, partial: Mapping[str, Any]) -> RateLimited:
        if isinstance(exc, YahooUnreachable):
            exc.partial = dict(partial)
            return exc
        retry = exc.retry_after_s or RATE_LIMIT_BACKOFF_S
        out = RateLimited(
            tr(MESSAGES["rate_limited"], self._lang, minutes=round(retry / 60)),
            retry_after_s=retry,
        )
        # Results obtained before the 429; the service keeps them.
        out.partial = dict(partial)  # type: ignore[attr-defined]
        return out

    def _some_failed(self, errors: Sequence[str], partial: Mapping[str, Any]) -> ProviderError:
        """One error for a batch in which some symbols failed. It carries the
        results of the others (``partial``) so one bad symbol does not cost the
        whole batch; the service tries the next provider for the rest."""
        out = ProviderError("; ".join(errors))
        out.partial = dict(partial)  # type: ignore[attr-defined]
        return out

    # -- prices and actions ------------------------------------------------

    def get_daily_bars(
        self, symbols: Sequence[str], start: date, end: date
    ) -> Mapping[str, PriceSeries]:
        self._require_consent()
        out: dict[str, PriceSeries] = {}
        errors: list[str] = []
        for symbol in symbols:
            sym = symbol.upper()
            try:
                result = self._call(
                    self._get_client().history,
                    to_yahoo_symbol(sym),
                    start,
                    end + timedelta(days=1),
                    symbol=sym,
                )
            except NotCovered:
                continue
            except RateLimited as exc:
                raise self._rate_limited(exc, out) from exc
            except AuthRequired:
                raise
            except ProviderError as exc:
                log.warning("Yahoo prices for %s failed: %s", sym, exc)
                errors.append(f"{sym}: {exc}")
                continue
            series, actions = self._parse_history(sym, result, start, end)
            self._actions_seen[sym] = (start, end, self._monotonic(), actions)
            if series is not None:
                out[sym] = series
        if errors:
            raise self._some_failed(errors, out)
        return out

    def _parse_history(
        self, symbol: str, result: HistoryResult, start: date, end: date
    ) -> tuple[PriceSeries | None, list[CorporateAction]]:
        raw = result.frame
        if raw is None or raw.empty or "Close" not in raw.columns:
            return None, []
        raw = raw.copy()
        tz = ZoneInfo(result.timezone) if result.timezone else _index_zone(raw.index)
        raw.index = _local_dates(raw.index)
        raw = raw[~raw.index.duplicated(keep="last")].sort_index()
        raw = raw[(raw.index >= pd.Timestamp(start)) & (raw.index <= pd.Timestamp(end))]

        currency, divisor = _currency(result.currency)
        actions = _actions_from_frame(symbol, raw, currency, divisor)

        close = pd.to_numeric(raw["Close"], errors="coerce") / divisor
        if "Adj Close" in raw.columns:
            adj = pd.to_numeric(raw["Adj Close"], errors="coerce") / divisor
        else:
            adj = pd.Series(float("nan"), index=raw.index)
        volume = (
            pd.to_numeric(raw["Volume"], errors="coerce")
            if "Volume" in raw.columns
            else pd.Series(float("nan"), index=raw.index)
        )
        frame = pd.DataFrame(
            {"close": close, "adj_close": adj, "volume": volume}, index=raw.index
        ).astype("float64")
        frame = frame[frame["close"].notna() & (frame["close"] > 0)]

        now_local = self._clock().astimezone(tz)
        if (
            not frame.empty
            and frame.index[-1].date() == now_local.date()
            and now_local.time() < SESSION_SETTLED_LOCAL
        ):
            frame = frame.iloc[:-1]
        if frame.empty:
            return None, actions
        frame.index = pd.DatetimeIndex(frame.index, name="date")

        flags: list[Flag] = []
        if frame["adj_close"].isna().any():
            flags.append(Flag.UNADJUSTED)
        series = PriceSeries(
            symbol=symbol,
            currency=currency,
            frame=frame,
            provenance=Provenance(
                source=self.name,
                fetched_at=self._clock(),
                as_of=frame.index[-1].date(),
                flags=flags,
            ),
        )
        return series, actions

    def get_actions(self, symbol: str, start: date, end: date) -> Sequence[CorporateAction]:
        """Dividends, splits and capital gains with ex-dates in ``[start, end]``.

        Amounts are per share on Yahoo's split-adjusted basis. When ``end`` is
        today or later, the next announced ex-dividend date from ``.info`` is
        added (amount unknown, so ``None``)."""
        self._require_consent()
        sym = symbol.upper()
        seen = self._actions_seen.get(sym)
        no_history = False
        if (
            seen
            and seen[0] <= start
            and seen[1] >= end
            and self._monotonic() - seen[2] <= ACTIONS_MEMO_S
        ):
            actions = [a for a in seen[3] if start <= a.ex_date <= end]
        else:
            try:
                result = self._call(
                    self._get_client().history,
                    to_yahoo_symbol(sym),
                    start,
                    end + timedelta(days=1),
                    symbol=sym,
                )
            except NotCovered:
                result = None
                no_history = True
            actions = []
            if result is not None:
                _, actions = self._parse_history(sym, result, start, end)
        today = self._clock().astimezone(NEW_YORK).date()
        info: Mapping[str, Any] | None = None
        if end >= today or no_history:
            info = self._info_or_none(sym)
        if info is not None and end >= today:
            upcoming = _announced_dividend(sym, info, start, end, actions)
            if upcoming is not None:
                actions.append(upcoming)
        if no_history and not (info or {}).get("quoteType"):
            # Yahoo does not know the symbol: that is "not covered", not "no
            # dividends", so the next provider gets a turn. A known symbol with
            # no bars in the window (a future or non-trading window) is simply
            # an answer without past actions.
            raise NotCovered(f"Yahoo does not know {sym}")
        return sorted(actions, key=lambda a: (a.ex_date, a.kind.value))

    def _info_or_none(self, symbol: str) -> Mapping[str, Any] | None:
        try:
            return self._call(self._get_client().info, to_yahoo_symbol(symbol), symbol=symbol)
        except NotCovered:
            return None

    # -- classification ----------------------------------------------------

    def get_security_info(self, symbols: Sequence[str]) -> Mapping[str, SecurityInfo]:
        self._require_consent()
        out: dict[str, SecurityInfo] = {}
        errors: list[str] = []
        for symbol in symbols:
            sym = symbol.upper()
            try:
                info = self._call(self._get_client().info, to_yahoo_symbol(sym), symbol=sym)
            except NotCovered:
                continue
            except RateLimited as exc:
                raise self._rate_limited(exc, out) from exc
            except AuthRequired:
                raise
            except ProviderError as exc:
                log.warning("Yahoo classification for %s failed: %s", sym, exc)
                errors.append(f"{sym}: {exc}")
                continue
            quote_type = info.get("quoteType")
            if not quote_type:
                continue  # Yahoo answers unknown symbols with a near-empty dict
            mix: dict[str, float | None] | None = None
            if str(quote_type).upper() in {"ETF", "MUTUALFUND"}:
                try:
                    mix = self._call(
                        self._get_client().fund_data, to_yahoo_symbol(sym), symbol=sym
                    ).asset_classes
                except RateLimited as exc:
                    raise self._rate_limited(exc, out) from exc
                except ProviderError as exc:
                    # The asset mix only refines the class; the profile is still usable.
                    log.info("Yahoo fund data for %s unavailable: %s", sym, exc)
            out[sym] = self._security_info(sym, info, mix)
        if errors:
            raise self._some_failed(errors, out)
        return out

    def _security_info(
        self, symbol: str, info: Mapping[str, Any], mix: Mapping[str, float | None] | None
    ) -> SecurityInfo:
        quote_type = str(info.get("quoteType")).upper()
        name = info.get("longName") or info.get("shortName")
        category = info.get("category")
        sector = info.get("sector") or None
        industry = info.get("industry") or None
        # Yahoo's netExpenseRatio is in percent (SPY 0.0945 = 0.0945 %).
        expense = _num(info.get("netExpenseRatio"))
        expense = expense / 100.0 if expense is not None else _num(info.get("expenseRatio"))
        dividend_yield = _num(info.get("trailingAnnualDividendYield"))
        if dividend_yield is None:
            dividend_yield = _num(info.get("yield"))
        currency, _ = _currency(info.get("currency"))
        return SecurityInfo(
            symbol=symbol,
            name=name,
            quote_type=quote_type,
            asset_class=classify(
                quote_type,
                name=name,
                category=category,
                sector=sector,
                industry=industry,
                fund_asset_mix=mix,
            ),
            sector=sector,
            industry=industry,
            taxonomy="yahoo" if sector or industry else None,
            country=country_code(info.get("country")),
            exchange=info.get("exchange"),
            currency=currency if info.get("currency") else None,
            fund_category=category,
            fund_family=info.get("fundFamily"),
            expense_ratio=expense,
            dividend_yield=dividend_yield,
            market_cap=_num(info.get("marketCap")),
            provenance=Provenance(source=self.name, fetched_at=self._clock()),
        )

    # -- fund holdings -----------------------------------------------------

    def get_holdings(self, fund_symbol: str) -> HoldingsSnapshot | None:
        self._require_consent()
        sym = fund_symbol.upper()
        try:
            data = self._call(self._get_client().fund_data, to_yahoo_symbol(sym), symbol=sym)
        except NotCovered:
            return None
        top = data.top_holdings
        if top is None or top.empty:
            return None  # e.g. SGOV and GLD: Yahoo lists no holdings
        holdings: list[Holding] = []
        for ticker, row in top.iterrows():
            weight = _num(row.get("Holding Percent"))
            if weight is None or weight <= 0:
                continue
            name = row.get("Name")
            # Bond funds list rows without a symbol (NaN or ""): no ticker.
            ticker_text = str(ticker).strip().upper() if isinstance(ticker, str) else ""
            holdings.append(
                Holding(
                    name=str(name) if isinstance(name, str) and name else ticker_text or "?",
                    ticker=ticker_text or None,
                    weight=weight,
                )
            )
        if not holdings:
            return None
        coverage = sum(h.weight for h in holdings)
        now = self._clock()
        return HoldingsSnapshot(
            fund_symbol=sym,
            as_of=now.astimezone(NEW_YORK).date(),
            holdings=holdings,
            coverage=coverage,
            provenance=Provenance(
                source=self.name,
                fetched_at=now,
                as_of=None,  # Yahoo does not say when the top-10 list was taken
                flags=[Flag.PARTIAL],
            ),
        )

    # -- options -----------------------------------------------------------

    def list_expiries(self, underlying: str) -> Sequence[date]:
        self._require_consent()
        sym = underlying.upper()
        raw = self._call(self._get_client().expiries, to_yahoo_symbol(sym), symbol=sym)
        out: set[date] = set()
        for text in raw:
            try:
                out.add(date.fromisoformat(str(text)[:10]))
            except ValueError:
                log.warning("Ignoring unparseable Yahoo expiry %r for %s", text, sym)
        return sorted(out)

    def get_chain(self, underlying: str, expiry: date) -> OptionChain:
        self._require_consent()
        sym = underlying.upper()
        raw = self._call(
            self._get_client().option_chain, to_yahoo_symbol(sym), expiry.isoformat(), symbol=sym
        )
        if raw.calls is None and raw.puts is None:
            raise NotCovered(f"Yahoo has no option chain for {sym} {expiry}")
        quotes: list[OptionQuote] = []
        for frame, right in ((raw.calls, OptionRight.CALL), (raw.puts, OptionRight.PUT)):
            if frame is None:
                continue
            for row in frame.to_dict("records"):
                quote = _option_quote(sym, expiry, right, row)
                if quote is not None:
                    quotes.append(quote)
        quotes.sort(key=lambda q: (q.right.value, q.strike))
        und = raw.underlying or {}
        now = self._clock()
        market_time = _num(und.get("regularMarketTime"))
        as_of = (
            datetime.fromtimestamp(market_time, tz=UTC).astimezone(NEW_YORK).date()
            if market_time
            else None
        )
        flags: list[Flag] = []
        if not quotes or all(Flag.UNRELIABLE in q.flags for q in quotes):
            flags.append(Flag.UNRELIABLE)
        return OptionChain(
            underlying=sym,
            underlying_price=_num(und.get("regularMarketPrice")),
            expiry=expiry,
            quotes=quotes,
            provenance=Provenance(source=self.name, fetched_at=now, as_of=as_of, flags=flags),
        )

    # -- FX ----------------------------------------------------------------

    def get_rates(
        self, base: str, quotes: Sequence[str], start: date, end: date
    ) -> Sequence[FxRate]:
        """Daily closes of Yahoo's ``{BASE}{QUOTE}=X`` pairs."""
        self._require_consent()
        base = base.upper()
        out: list[FxRate] = []
        for quote in quotes:
            quote = quote.upper()
            if quote == base:
                continue
            pair = f"{base}{quote}=X"
            try:
                result = self._call(
                    self._get_client().history, pair, start, end + timedelta(days=1), symbol=pair
                )
            except NotCovered:
                continue
            except RateLimited as exc:
                raise self._rate_limited(exc, {}) from exc
            series, _ = self._parse_history(pair, result, start, end)
            if series is None:
                continue
            for ts, rate in series.frame["close"].items():
                out.append(FxRate(date=ts.date(), base=base, quote=quote, rate=float(rate)))
        return out


# -- parsing helpers -------------------------------------------------------------


def _index_zone(index: pd.Index) -> ZoneInfo:
    tz = getattr(index, "tz", None)
    key = getattr(tz, "key", None) or (str(tz) if tz is not None else None)
    try:
        return ZoneInfo(key) if key else NEW_YORK
    except (KeyError, ValueError):
        return NEW_YORK


def _currency(code: Any) -> tuple[str, float]:
    """(ISO currency, divisor) for a Yahoo currency code."""
    if not code:
        return "USD", 1.0
    text = str(code)
    if text in SUBUNIT_CURRENCIES:
        return SUBUNIT_CURRENCIES[text]
    return text.upper(), 1.0


def _announced_dividend(
    symbol: str,
    info: Mapping[str, Any],
    start: date,
    end: date,
    known: Sequence[CorporateAction],
) -> CorporateAction | None:
    """The next announced ex-dividend date from ``.info`` (epoch of UTC
    midnight, read as a UTC date), unless it is already in ``known``."""
    ex = _epoch_utc_date(info.get("exDividendDate"))
    if ex is None or not (start <= ex <= end):
        return None
    if any(a.kind is CorporateActionKind.DIVIDEND and a.ex_date == ex for a in known):
        return None
    pay = _epoch_utc_date(info.get("dividendDate"))
    currency, _ = _currency(info.get("currency"))
    return CorporateAction(
        symbol=symbol,
        kind=CorporateActionKind.DIVIDEND,
        ex_date=ex,
        amount=None,
        pay_date=pay if pay is not None and pay >= ex else None,
        currency=currency,
    )


def _actions_from_frame(
    symbol: str, raw: pd.DataFrame, currency: str, divisor: float
) -> list[CorporateAction]:
    out: list[CorporateAction] = []
    columns = (
        ("Dividends", CorporateActionKind.DIVIDEND),
        ("Capital Gains", CorporateActionKind.CAPITAL_GAIN),
        ("Stock Splits", CorporateActionKind.SPLIT),
    )
    for column, kind in columns:
        if column not in raw.columns:
            continue
        values = pd.to_numeric(raw[column], errors="coerce")
        for ts, value in values.items():
            if pd.isna(value) or value <= 0:
                continue
            if kind is CorporateActionKind.SPLIT:
                out.append(
                    CorporateAction(symbol=symbol, kind=kind, ex_date=ts.date(), ratio=float(value))
                )
            else:
                out.append(
                    CorporateAction(
                        symbol=symbol,
                        kind=kind,
                        ex_date=ts.date(),
                        amount=float(value) / divisor,
                        currency=currency,
                    )
                )
    return out


def option_quote_flags(
    bid: float | None, ask: float | None, open_interest: int | None, iv: float | None
) -> list[Flag]:
    """``[UNRELIABLE]`` when the quote cannot be used for pricing or hedge
    costing: no positive bid or ask, a crossed market, a spread above
    ``MAX_RELATIVE_SPREAD`` of the mid or ask/bid above ``MAX_ASK_BID_RATIO``, no
    open interest (missing counts as none), or an IV outside
    ``[MIN_IV, MAX_IV]``."""
    unreliable = False
    if bid is None or ask is None or bid <= 0 or ask <= 0 or ask < bid:
        unreliable = True
    else:
        mid = (bid + ask) / 2.0
        if (ask - bid) / mid > MAX_RELATIVE_SPREAD or ask / bid > MAX_ASK_BID_RATIO:
            unreliable = True
    if open_interest is None or open_interest <= 0:
        unreliable = True
    if iv is None or iv <= MIN_IV or iv >= MAX_IV:
        unreliable = True
    return [Flag.UNRELIABLE] if unreliable else []


def _option_quote(
    underlying: str, expiry: date, right: OptionRight, row: Mapping[str, Any]
) -> OptionQuote | None:
    strike = _num(row.get("strike"))
    symbol = row.get("contractSymbol")
    if strike is None or not symbol:
        return None
    bid = _num(row.get("bid"))
    ask = _num(row.get("ask"))
    open_interest = _int(row.get("openInterest"))
    iv = _num(row.get("impliedVolatility"))
    last_trade = row.get("lastTradeDate")
    last_dt: datetime | None = None
    if last_trade is not None and not pd.isna(last_trade):
        ts = pd.Timestamp(last_trade)
        ts = ts.tz_localize(UTC) if ts.tzinfo is None else ts.tz_convert(UTC)
        last_dt = ts.to_pydatetime()
    flags = option_quote_flags(bid, ask, open_interest, iv)
    # Only standard 100-share contracts have a known deliverable. Adjusted
    # contracts (after a corporate action) are kept but flagged.
    if str(row.get("contractSize") or "REGULAR").upper() != "REGULAR" and not flags:
        flags = [Flag.UNRELIABLE]
    return OptionQuote(
        contract_symbol=str(symbol),
        underlying=underlying,
        expiry=expiry,
        right=right,
        strike=strike,
        bid=bid,
        ask=ask,
        last=_num(row.get("lastPrice")),
        volume=_int(row.get("volume")),
        open_interest=open_interest,
        iv_provider=iv,
        last_trade=last_dt,
        multiplier=100.0,
        flags=flags,
    )
