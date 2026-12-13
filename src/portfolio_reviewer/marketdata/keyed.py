"""Providers that work only with the user's own free API key.

Each is registered always (so the settings page can say what it needs) but is
skipped by ``MarketData`` until the user has entered a key
(``config.marketdata.api_keys``). The app never ships a key. Keys are
registered with ``net.Http`` as secrets and sent in a header where the
provider allows it, so they stay out of URLs and logs.

What the free tiers really include (research ``market-data.md`` section 3.8,
with the cross-check corrections):

* **Tiingo** (prices, dividends, splits). 50 requests/hour, 1,000/day, 500
  unique symbols/month, personal use. ``close`` is the *raw* price, unlike
  Yahoo's split-adjusted ``Close``; ``adjClose`` is split- and
  dividend-adjusted; ``divCash`` sits on the ex-date; ``splitFactor`` on the
  split date. This provider rebuilds the contract's split-adjusted ``close``
  from ``splitFactor`` (bars are fetched through today so later splits are
  included) and puts dividend amounts on the same split-adjusted basis.
  Sector data is a paid add-on, so Tiingo gives no classification.
* **Alpha Vantage** (fund holdings). 25 requests/day. ``ETF_PROFILE`` returns
  holdings with ``symbol``, ``description`` and ``weight`` as a *string*
  fraction, no CUSIP. Whether large funds (SPY, 504 names) come back complete
  was not verified, so a list whose weights cover less than ``PARTIAL_BELOW``
  is flagged ``PARTIAL``. Adjusted prices and options are premium. Alpha
  Vantage accepts the key only as a query parameter; ``net.Http`` redacts it.
* **Finnhub** (classification). 60 requests/minute, personal use.
  ``/stock/profile2`` is free and gives name, country, currency, exchange
  and ``finnhubIndustry`` (Finnhub's own industry scheme, stored as
  ``industry`` with ``taxonomy="finnhub"``). Candles, dividends and ETF data
  are premium. ``marketCapitalization`` has no documented unit, so it is not
  used.

Massive (ex-Polygon) and FMP free tiers do not meet the needs (2 years of
history; a fixed list of about 87 symbols), so they have no provider.
"""

from __future__ import annotations

import logging
import math
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from datetime import time as dtime
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo

import pandas as pd

from ..config import Config
from ..i18n import Text, tr
from ..net import HostPaused, HostPolicy, Http, HttpError, redact
from .base import (
    AuthRequired,
    CorporateAction,
    CorporateActionKind,
    Flag,
    Holding,
    HoldingsSnapshot,
    NotCovered,
    PriceSeries,
    Provenance,
    ProviderError,
    RateLimited,
    SecurityInfo,
)
from .classify import country_code
from .openfigi import normalize_listed_ticker

log = logging.getLogger(__name__)

NEW_YORK = ZoneInfo("America/New_York")
# A bar for today fetched before this New York time is a live price, not a close.
SESSION_SETTLED_LOCAL = dtime(18, 0)

TIINGO_HOST = "api.tiingo.com"
TIINGO_PRICES_URL = "https://api.tiingo.com/tiingo/daily/{ticker}/prices"
ALPHAVANTAGE_URL = "https://www.alphavantage.co/query"
FINNHUB_PROFILE_URL = "https://finnhub.io/api/v1/stock/profile2"

# Host budgets. The Alpha Vantage and Finnhub ones equal those of the earnings
# sources (``events/earnings.py``), which use the same hosts.
HOST_POLICIES: dict[str, HostPolicy] = {
    TIINGO_HOST: HostPolicy(
        min_interval_s=1.0, max_retries=1, breaker_threshold=3, breaker_cooldown_s=900.0
    ),
    "alphavantage.co": HostPolicy(min_interval_s=1.0, max_per_minute=5),
    "finnhub.io": HostPolicy(min_interval_s=0.1, max_per_minute=55),
}

TIINGO_PER_HOUR = 50
TIINGO_PER_DAY = 1000
ALPHAVANTAGE_PER_DAY = 25
# Fetched Tiingo rows are reused by ``get_actions`` for this many seconds.
ROWS_MEMO_S = 600.0
# Holdings lists whose weights add up to less than this are flagged PARTIAL.
PARTIAL_BELOW = 0.9
# Alpha Vantage weights are fractions; a sum above this means another unit.
MAX_FRACTION_SUM = 1.5

MESSAGES: dict[str, Text] = {
    "bad_key": {
        "en": "{provider} rejected the API key (HTTP {status}). "
        "Check the key on the settings page.",
        "zh": "{provider} 拒绝了 API key（HTTP {status}）。请在设置页面检查该 key。",
    },
    "no_key": {
        "en": "{provider} needs your own API key; add it on the settings page.",
        "zh": "{provider} 需要你自己的 API key，请在设置页面填写。",
    },
    "rate_limited": {
        "en": "{provider} request limit reached ({detail}); trying again later.",
        "zh": "已达到 {provider} 的请求上限（{detail}），稍后再试。",
    },
    "budget": {
        "en": "the free plan's {limit} requests per {window}",
        "zh": "免费套餐每{window} {limit} 次请求",
    },
    "window.hour": {"en": "hour", "zh": "小时"},
    "window.day": {"en": "day", "zh": "天"},
    "failed": {
        "en": "{provider} request for {symbol} failed: {error}",
        "zh": "{provider} 对 {symbol} 的请求失败：{error}",
    },
    "refused": {
        "en": "{provider} refused the request for {symbol}: {detail}",
        "zh": "{provider} 拒绝了对 {symbol} 的请求：{detail}",
    },
    "bad_response": {
        "en": "{provider} returned a response for {symbol} that could not be read ({detail}).",
        "zh": "{provider} 返回的 {symbol} 数据无法解析（{detail}）。",
    },
    "some_failed": {
        "en": "{provider} data could not be read for: {details}",
        "zh": "以下证券的 {provider} 数据读取失败：{details}",
    },
}


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _float(value: Any) -> float | None:
    """Number or numeric string -> finite float; anything else -> ``None``."""
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _key(config: Config, name: str) -> str | None:
    return (config.marketdata.api_keys.get(name) or "").strip() or None


def _apply_policies(http: Http, *hosts: str) -> None:
    for host in hosts:
        http.set_policy(host, HOST_POLICIES[host])


class _RollingBudget:
    """Request counts over rolling windows, e.g. 50 per hour and 1,000 per day.
    In-process only; the provider's own 429 handling covers restarts."""

    def __init__(self, limits: Sequence[tuple[int, float]], clock: Callable[[], float]):
        self.limits = list(limits)
        self._clock = clock
        self._stamps: deque[float] = deque()

    def take(self) -> tuple[int, float] | None:
        """Record one request and return ``None``, or return the exhausted
        ``(limit, window_s)`` without recording."""
        now = self._clock()
        longest = max(w for _, w in self.limits)
        while self._stamps and now - self._stamps[0] >= longest:
            self._stamps.popleft()
        for limit, window in self.limits:
            used = sum(1 for t in self._stamps if now - t < window)
            if used >= limit:
                return limit, window
        self._stamps.append(now)
        return None

    def retry_after(self, window: float) -> float:
        now = self._clock()
        inside = [t for t in self._stamps if now - t < window]
        return max(1.0, (inside[0] + window - now) if inside else window)


class _KeyedBase:
    name = ""
    label = ""
    requires = "api_key"

    def __init__(self, http: Http, api_key: str | None, *, lang: str):
        self._http = http
        self._key = (api_key or "").strip() or None
        self.lang = lang
        if self._key:
            http.add_secret(self._key)

    def is_configured(self) -> bool:
        return self._key is not None

    def _require_key(self) -> str:
        if self._key is None:
            raise AuthRequired(tr(MESSAGES["no_key"], self.lang, provider=self.label))
        return self._key

    def _msg(self, key: str, **params: object) -> str:
        return tr(MESSAGES[key], self.lang, provider=self.label, **params)

    def _said(self, text: Any) -> str:
        """Text from a provider's response body, shortened, without the key
        (a provider may echo it back)."""
        return redact(str(text)[:300], (self._key,) if self._key else ())

    def _budget_error(self, budget: _RollingBudget, hit: tuple[int, float]) -> RateLimited:
        limit, window = hit
        window_text = tr(MESSAGES["window.hour" if window <= 3600 else "window.day"], self.lang)
        detail = tr(MESSAGES["budget"], self.lang, limit=limit, window=window_text)
        return RateLimited(
            self._msg("rate_limited", detail=detail), retry_after_s=budget.retry_after(window)
        )

    def _http_error(self, exc: HttpError, symbol: str, retry_after_s: float) -> ProviderError:
        """Map a failed request to the provider error the service understands."""
        if isinstance(exc, HostPaused):
            return RateLimited(self._msg("failed", symbol=symbol, error=str(exc)), 900.0)
        if exc.status in (401, 403):
            return AuthRequired(self._msg("bad_key", status=exc.status))
        if exc.status == 429:
            return RateLimited(
                self._msg("rate_limited", detail="HTTP 429"), retry_after_s=retry_after_s
            )
        return ProviderError(self._msg("failed", symbol=symbol, error=str(exc)))

    def _partial(self, error: ProviderError, partial: Mapping[str, Any]) -> ProviderError:
        error.partial = dict(partial)  # type: ignore[attr-defined]
        return error


# -- Tiingo -------------------------------------------------------------------------


@dataclass(frozen=True)
class TiingoBar:
    """One row of ``/tiingo/daily/{ticker}/prices`` as Tiingo sends it."""

    day: date
    close: float  # raw, not split-adjusted
    adj_close: float | None
    volume: float | None
    adj_volume: float | None
    div_cash: float
    split_factor: float


def parse_tiingo_prices(body: Any) -> list[TiingoBar]:
    """Rows sorted by date; rows without a date or a positive close are
    dropped. Raises ``ValueError`` when ``body`` is not a list of objects."""
    if not isinstance(body, list):
        raise ValueError("expected a list of daily rows")
    rows: dict[date, TiingoBar] = {}
    for item in body:
        if not isinstance(item, Mapping):
            raise ValueError("a daily row is not an object")
        try:
            day = date.fromisoformat(str(item.get("date") or "")[:10])
        except ValueError:
            continue
        close = _float(item.get("close"))
        if close is None or close <= 0:
            continue
        split = _float(item.get("splitFactor"))
        rows[day] = TiingoBar(
            day=day,
            close=close,
            adj_close=_float(item.get("adjClose")),
            volume=_float(item.get("volume")),
            adj_volume=_float(item.get("adjVolume")),
            div_cash=_float(item.get("divCash")) or 0.0,
            split_factor=split if split is not None and split > 0 else 1.0,
        )
    return [rows[d] for d in sorted(rows)]


def _later_split_factors(bars: Sequence[TiingoBar]) -> list[float]:
    """For each bar, the product of the split factors of all later bars: the
    divisor that puts its raw price on today's share basis."""
    out = [1.0] * len(bars)
    running = 1.0
    for i in range(len(bars) - 1, -1, -1):
        out[i] = running
        running *= bars[i].split_factor
    return out


def tiingo_frame(bars: Sequence[TiingoBar]) -> pd.DataFrame:
    """Contract frame from Tiingo rows: ``close`` split-adjusted (raw close over
    later split factors), ``adj_close`` = ``adjClose``, ``volume`` =
    ``adjVolume`` (else raw volume times later split factors)."""
    factors = _later_split_factors(bars)
    records = []
    for bar, factor in zip(bars, factors, strict=True):
        volume = bar.adj_volume
        if volume is None and bar.volume is not None:
            volume = bar.volume * factor
        records.append(
            {
                "close": bar.close / factor,
                "adj_close": bar.adj_close if bar.adj_close is not None else float("nan"),
                "volume": volume if volume is not None else float("nan"),
            }
        )
    index = pd.DatetimeIndex([pd.Timestamp(b.day) for b in bars], name="date")
    return pd.DataFrame(records, index=index, columns=["close", "adj_close", "volume"]).astype(
        "float64"
    )


def tiingo_actions(symbol: str, bars: Sequence[TiingoBar]) -> list[CorporateAction]:
    """Dividends (per share on today's split basis) and splits from Tiingo rows."""
    factors = _later_split_factors(bars)
    out: list[CorporateAction] = []
    for bar, factor in zip(bars, factors, strict=True):
        if bar.div_cash > 0:
            out.append(
                CorporateAction(
                    symbol=symbol,
                    kind=CorporateActionKind.DIVIDEND,
                    ex_date=bar.day,
                    amount=bar.div_cash / factor,
                )
            )
        if abs(bar.split_factor - 1.0) > 1e-9:
            out.append(
                CorporateAction(
                    symbol=symbol,
                    kind=CorporateActionKind.SPLIT,
                    ex_date=bar.day,
                    ratio=bar.split_factor,
                )
            )
    return out


class TiingoProvider(_KeyedBase):
    """Daily bars and corporate actions from Tiingo (user key)."""

    name = "tiingo"
    label = "Tiingo"
    # Ahead of Yahoo (50) when the user has a key.
    capability_rank: Mapping[str, int] = {"prices": 10, "actions": 10}

    def __init__(
        self,
        http: Http,
        api_key: str | None,
        *,
        lang: str = "en",
        per_hour: int = TIINGO_PER_HOUR,
        per_day: int = TIINGO_PER_DAY,
        clock: Callable[[], datetime] = _utc_now,
        monotonic: Callable[[], float] = time.monotonic,
    ):
        super().__init__(http, api_key, lang=lang)
        _apply_policies(http, TIINGO_HOST)
        self._clock = clock
        self._monotonic = monotonic
        self._budget = _RollingBudget([(per_hour, 3600.0), (per_day, 86400.0)], monotonic)
        # symbol -> (first requested date, through date, fetched at, rows)
        self._rows: dict[str, tuple[date, date, float, list[TiingoBar]]] = {}

    @classmethod
    def from_config(cls, config: Config, http: Http) -> TiingoProvider:
        return cls(http, _key(config, "tiingo"), lang=config.general.language)

    def _today(self) -> date:
        return self._clock().astimezone(NEW_YORK).date()

    def _bars(self, symbol: str, start: date) -> list[TiingoBar] | None:
        """Rows from ``start`` through today, or ``None`` when Tiingo does not
        know the symbol. Raises ``RateLimited`` / ``AuthRequired`` /
        ``ProviderError``."""
        key = self._require_key()
        today = self._today()
        memo = self._rows.get(symbol)
        if (
            memo is not None
            and memo[0] <= start
            and memo[1] == today
            and self._monotonic() - memo[2] <= ROWS_MEMO_S
        ):
            return memo[3]
        hit = self._budget.take()
        if hit is not None:
            raise self._budget_error(self._budget, hit)
        ticker = quote(symbol.lower().replace(".", "-").replace("/", "-"), safe="-")
        try:
            response = self._http.get(
                TIINGO_PRICES_URL.format(ticker=ticker),
                params={"startDate": start.isoformat(), "endDate": today.isoformat()},
                headers={"Authorization": f"Token {key}", "Accept": "application/json"},
            )
        except HttpError as exc:
            if exc.status == 404:
                return None
            raise self._http_error(exc, symbol, retry_after_s=3600.0) from exc
        try:
            body = response.json()
        except ValueError as exc:
            raise ProviderError(
                self._msg("bad_response", symbol=symbol, detail="not JSON")
            ) from exc
        if isinstance(body, Mapping):
            detail = self._said(body.get("detail") or body)
            raise ProviderError(self._msg("refused", symbol=symbol, detail=detail))
        try:
            bars = parse_tiingo_prices(body)
        except ValueError as exc:
            raise ProviderError(self._msg("bad_response", symbol=symbol, detail=str(exc))) from exc
        self._rows[symbol] = (start, today, self._monotonic(), bars)
        return bars

    def get_daily_bars(
        self, symbols: Sequence[str], start: date, end: date
    ) -> Mapping[str, PriceSeries]:
        self._require_key()
        out: dict[str, PriceSeries] = {}
        errors: list[str] = []
        if start > end:
            return out
        for symbol in symbols:
            sym = symbol.strip().upper()
            if not sym:
                continue
            try:
                bars = self._bars(sym, start)
            except RateLimited as exc:
                raise self._partial(exc, out) from None
            except AuthRequired:
                raise
            except ProviderError as exc:
                log.warning("Tiingo prices for %s failed: %s", sym, exc)
                errors.append(f"{sym}: {exc}")
                continue
            if not bars:
                continue
            series = self._series(sym, bars, start, end)
            if series is not None:
                out[sym] = series
        if errors:
            raise self._partial(
                ProviderError(self._msg("some_failed", details="; ".join(errors))), out
            )
        return out

    def _series(
        self, symbol: str, bars: list[TiingoBar], start: date, end: date
    ) -> PriceSeries | None:
        frame = tiingo_frame(bars)
        now = self._clock()
        local = now.astimezone(NEW_YORK)
        if (
            not frame.empty
            and frame.index[-1].date() == local.date()
            and local.time() < SESSION_SETTLED_LOCAL
        ):
            frame = frame.iloc[:-1]
        frame = frame[(frame.index >= pd.Timestamp(start)) & (frame.index <= pd.Timestamp(end))]
        if frame.empty:
            return None
        flags = [Flag.UNADJUSTED] if frame["adj_close"].isna().any() else []
        return PriceSeries(
            symbol=symbol,
            currency="USD",
            frame=frame,
            provenance=Provenance(
                source=self.name, fetched_at=now, as_of=frame.index[-1].date(), flags=flags
            ),
        )

    def get_actions(self, symbol: str, start: date, end: date) -> Sequence[CorporateAction]:
        """Dividends and splits with ex-dates in ``[start, end]``. Tiingo does not
        announce future dividends, so nothing after the last bar is returned."""
        sym = symbol.strip().upper()
        bars = self._bars(sym, start)
        if bars is None:
            raise NotCovered(f"Tiingo does not know {sym}")
        return [a for a in tiingo_actions(sym, bars) if start <= a.ex_date <= end]


# -- Alpha Vantage ----------------------------------------------------------------------


def parse_etf_profile(
    body: Any, symbol: str, *, fetched_at: datetime, source: str = "alphavantage"
) -> HoldingsSnapshot | None:
    """Holdings from an ``ETF_PROFILE`` response, or ``None`` when it lists none.
    Raises ``ValueError`` for a malformed body."""
    if not isinstance(body, Mapping):
        raise ValueError("expected a JSON object")
    raw = body.get("holdings")
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise ValueError("holdings is not a list")
    holdings: list[Holding] = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise ValueError("a holding is not an object")
        weight = _float(item.get("weight"))
        if weight is None:
            continue  # "n/a"
        raw_symbol = str(item.get("symbol") or "").strip()
        name = str(item.get("description") or "").strip() or raw_symbol or "?"
        holdings.append(
            Holding(name=name, ticker=normalize_listed_ticker(raw_symbol), weight=weight)
        )
    if not holdings:
        return None
    total = sum(h.weight for h in holdings if h.weight > 0)
    if total > MAX_FRACTION_SUM:
        raise ValueError(f"weights add up to {total:.2f}, not fractions")
    holdings.sort(key=lambda h: -h.weight)
    updated: date | None = None
    try:
        updated = date.fromisoformat(str(body.get("last_updated") or "")[:10])
    except ValueError:
        updated = None
    flags = [Flag.PARTIAL] if total < PARTIAL_BELOW else []
    return HoldingsSnapshot(
        fund_symbol=symbol,
        # Without a date the fetch date stands in; Provenance.as_of stays None.
        as_of=updated or fetched_at.astimezone(NEW_YORK).date(),
        holdings=holdings,
        coverage=total,
        provenance=Provenance(source=source, fetched_at=fetched_at, as_of=updated, flags=flags),
    )


class AlphaVantageHoldingsProvider(_KeyedBase):
    """Full ETF holdings from Alpha Vantage ``ETF_PROFILE`` (user key)."""

    name = "alphavantage"
    label = "Alpha Vantage"
    # First for holdings when the user has a key (research section 1).
    capability_rank: Mapping[str, int] = {"holdings": 10}
    # 25 requests a day: one refresh per fund per week is plenty.
    cache_ttl: Mapping[str, timedelta] = {"holdings": timedelta(days=7)}

    def __init__(
        self,
        http: Http,
        api_key: str | None,
        *,
        lang: str = "en",
        per_day: int = ALPHAVANTAGE_PER_DAY,
        clock: Callable[[], datetime] = _utc_now,
        monotonic: Callable[[], float] = time.monotonic,
    ):
        super().__init__(http, api_key, lang=lang)
        _apply_policies(http, "alphavantage.co")
        self._clock = clock
        self._budget = _RollingBudget([(per_day, 86400.0)], monotonic)

    @classmethod
    def from_config(cls, config: Config, http: Http) -> AlphaVantageHoldingsProvider:
        return cls(http, _key(config, "alphavantage"), lang=config.general.language)

    def get_holdings(self, fund_symbol: str) -> HoldingsSnapshot | None:
        key = self._require_key()
        sym = fund_symbol.strip().upper()
        hit = self._budget.take()
        if hit is not None:
            raise self._budget_error(self._budget, hit)
        try:
            response = self._http.get(
                ALPHAVANTAGE_URL,
                params={"function": "ETF_PROFILE", "symbol": sym, "apikey": key},
            )
        except HttpError as exc:
            raise self._http_error(exc, sym, retry_after_s=3600.0) from exc
        try:
            body = response.json()
        except ValueError as exc:
            raise ProviderError(self._msg("bad_response", symbol=sym, detail="not JSON")) from exc
        if isinstance(body, Mapping):
            if "Error Message" in body:
                raise ProviderError(
                    self._msg("refused", symbol=sym, detail=self._said(body["Error Message"]))
                )
            for field in ("Information", "Note"):
                if field in body:
                    # The quota message and the premium-endpoint message both come
                    # here; the text is passed on so the user sees which it was.
                    raise RateLimited(
                        self._msg("rate_limited", detail=self._said(body[field])),
                        retry_after_s=3600.0,
                    )
        try:
            return parse_etf_profile(body, sym, fetched_at=self._clock(), source=self.name)
        except ValueError as exc:
            raise ProviderError(self._msg("bad_response", symbol=sym, detail=str(exc))) from exc


# -- Finnhub ---------------------------------------------------------------------------


def finnhub_symbol(symbol: str) -> str:
    """Finnhub writes US share classes with a dot: ``BRK-B`` -> ``BRK.B``."""
    return symbol.strip().upper().replace("-", ".").replace("/", ".")


def parse_finnhub_profile(
    body: Any, symbol: str, *, fetched_at: datetime, source: str = "finnhub"
) -> SecurityInfo | None:
    """Classification from ``/stock/profile2``; ``None`` for the empty object
    Finnhub sends for symbols it does not cover. Raises ``ValueError`` when the
    body is not an object."""
    if not isinstance(body, Mapping):
        raise ValueError("expected a JSON object")
    if not body or not (body.get("name") or body.get("ticker")):
        return None

    def text(key: str) -> str | None:
        value = body.get(key)
        if value is None:
            return None
        return str(value).strip() or None

    industry = text("finnhubIndustry")
    currency = text("currency")
    return SecurityInfo(
        symbol=symbol,
        name=text("name"),
        industry=industry,
        taxonomy="finnhub" if industry else None,
        country=country_code(text("country")),
        exchange=text("exchange"),
        currency=currency.upper() if currency else None,
        provenance=Provenance(source=source, fetched_at=fetched_at),
    )


class FinnhubProfileProvider(_KeyedBase):
    """Company profile (name, country, exchange, Finnhub industry) from
    Finnhub ``/stock/profile2`` (user key)."""

    name = "finnhub"
    label = "Finnhub"
    # After Yahoo (50), before SEC SIC codes (80): research section 1.
    capability_rank: Mapping[str, int] = {"classification": 60}

    def __init__(
        self,
        http: Http,
        api_key: str | None,
        *,
        lang: str = "en",
        clock: Callable[[], datetime] = _utc_now,
    ):
        super().__init__(http, api_key, lang=lang)
        _apply_policies(http, "finnhub.io")
        self._clock = clock

    @classmethod
    def from_config(cls, config: Config, http: Http) -> FinnhubProfileProvider:
        return cls(http, _key(config, "finnhub"), lang=config.general.language)

    def get_security_info(self, symbols: Sequence[str]) -> Mapping[str, SecurityInfo]:
        key = self._require_key()
        out: dict[str, SecurityInfo] = {}
        errors: list[str] = []
        for symbol in symbols:
            sym = symbol.strip().upper()
            if not sym:
                continue
            try:
                info = self._profile(sym, key)
            except RateLimited as exc:
                raise self._partial(exc, out) from None
            except AuthRequired:
                raise
            except ProviderError as exc:
                log.warning("Finnhub profile for %s failed: %s", sym, exc)
                errors.append(f"{sym}: {exc}")
                continue
            if info is not None:
                out[sym] = info
        if errors:
            raise self._partial(
                ProviderError(self._msg("some_failed", details="; ".join(errors))), out
            )
        return out

    def _profile(self, sym: str, key: str) -> SecurityInfo | None:
        try:
            response = self._http.get(
                FINNHUB_PROFILE_URL,
                params={"symbol": finnhub_symbol(sym)},
                headers={"X-Finnhub-Token": key},
            )
        except HttpError as exc:
            raise self._http_error(exc, sym, retry_after_s=60.0) from exc
        try:
            body = response.json()
        except ValueError as exc:
            raise ProviderError(self._msg("bad_response", symbol=sym, detail="not JSON")) from exc
        if isinstance(body, Mapping) and "error" in body:
            raise ProviderError(self._msg("refused", symbol=sym, detail=self._said(body["error"])))
        try:
            return parse_finnhub_profile(body, sym, fetched_at=self._clock(), source=self.name)
        except ValueError as exc:
            raise ProviderError(self._msg("bad_response", symbol=sym, detail=str(exc))) from exc


__all__ = [
    "AlphaVantageHoldingsProvider",
    "FinnhubProfileProvider",
    "TiingoBar",
    "TiingoProvider",
    "finnhub_symbol",
    "parse_etf_profile",
    "parse_finnhub_profile",
    "parse_tiingo_prices",
    "tiingo_actions",
    "tiingo_frame",
]
