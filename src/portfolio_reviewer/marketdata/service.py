"""The ``MarketData`` service: ordered providers, store-backed caching, flags.

Every public method returns data together with its provenance and quality
flags and never raises because a provider failed. When a fetch fails the
service serves what the store has, adds ``STALE`` where that is out of date,
records the failure (``fetch_failures()``, ``provider_status()``) and moves on,
so a review is never blocked by the network. ``summarize_failures()`` turns
recorded failures into lines for the user: one per kind of failure, and only a
count for the requests that wait for Yahoo Finance's terms to be acknowledged.

Providers per capability are tried in order of
``registry.rank(provider, capability)`` and then their list position. A
provider is skipped without a call while it ``is_configured()`` is false
(consent or key missing) or while it is degraded. ``NotCovered`` and empty
results move on to the next provider; ``RateLimited`` and a paused host mark
the provider degraded for at least ``DEGRADED_FOR`` (persisted in the store,
so the next run respects it too); other errors are recorded and the next
provider is tried. A provider that is unreachable (Yahoo, whose library
bypasses ``net.Http`` and its circuit breaker) reports that as ``RateLimited``.

A provider with a ``use_data_folder(path)`` method is given the app's data
folder (the database's folder) for any files it or its library keeps.

Freshness policy:

* prices live in the store's ``prices`` table. A symbol is refetched when the
  requested start is earlier than anything fetched before (full history), or
  when the last stored bar is older than the last settled session and the last
  fetch happened before that session settled (18:00 New York), with a
  ``PRICE_RETRY_AFTER`` fallback for holidays. A tail refresh re-fetches the
  last ``CORRECTION_WINDOW_DAYS`` to pick up late corrections; if the
  overlapping bars changed (a new dividend or split rewrites the whole
  adjusted history) or the provider changed, the full history is re-pulled so
  the series stays on one basis.
* everything else goes through ``store.cache_*`` with the TTLs in
  ``DEFAULT_TTL`` (a provider may override them with ``cache_ttl``). Negative
  answers ("nobody covers this") are cached for ``NEGATIVE_TTL``.
* option chains are refreshed every 15 minutes while the market is open; once
  it has closed, the snapshot taken during the last session is used instead
  of a fresh off-hours pull.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from datetime import time as dtime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from ..config import Config
from ..i18n import Text, tr
from ..models import Model
from ..net import HostPaused, Http, HttpError
from ..store.db import Store
from .base import (
    AuthRequired,
    CorporateAction,
    Flag,
    FxRate,
    HoldingsSnapshot,
    NotCovered,
    OptionChain,
    PriceSeries,
    Provenance,
    ProviderError,
    RateLimited,
    SecurityInfo,
)
from .classify import apply_overrides, override_for, validate_overrides
from .fred import RISK_FREE_SERIES
from .registry import capabilities_of, default_providers, rank
from .yahoo import YahooProvider

log = logging.getLogger(__name__)

NEW_YORK = ZoneInfo("America/New_York")
SESSION_OPEN_LOCAL = dtime(9, 30)
SESSION_CLOSE_LOCAL = dtime(16, 0)
# Daily bars are treated as final after this New York time.
SESSION_SETTLED_LOCAL = dtime(18, 0)

CORRECTION_WINDOW_DAYS = 7
PRICE_RETRY_AFTER = timedelta(hours=12)
# Relative change of an overlapping bar that means the history was re-based.
REBASE_TOLERANCE = 1e-4
DEGRADED_FOR = timedelta(minutes=15)
NEGATIVE_TTL = timedelta(days=1)
STALE_HOLDINGS_DAYS = 45  # holdings older than this are flagged STALE
RISK_FREE_LOOKBACK_DAYS = 14
RISK_FREE_STALE_DAYS = 7
STATUS_SUCCESS_WRITE_EVERY = timedelta(minutes=10)

DEFAULT_TTL: dict[str, timedelta] = {
    "classification": timedelta(days=30),
    "holdings": timedelta(days=7),
    "actions": timedelta(days=7),
    "actions_upcoming": timedelta(days=1),
    "expiries": timedelta(days=1),
    "options": timedelta(minutes=15),
    "fx": timedelta(hours=6),
    "rates": timedelta(hours=12),
}

PRICE_FIELDS = ("close", "adj_close", "volume")

NS_PRICE_META = "prices.meta"
NS_INFO = "security_info"
NS_HOLDINGS = "holdings"
NS_ACTIONS = "actions"
NS_EXPIRIES = "option_expiries"
NS_CHAIN = "option_chain"
NS_CHAIN_DAILY = "option_chain.daily"
NS_FX = "fx"
NS_RATES = "rates"
NS_STATUS = "provider_status"

MESSAGES: dict[str, Text] = {
    "status.ok": {"en": "Working", "zh": "正常"},
    "status.unused": {"en": "Not used yet", "zh": "尚未使用"},
    "status.needs.consent": {
        "en": "Off until you acknowledge its terms on the settings page",
        "zh": "未启用：请先在设置页面确认其使用条款",
    },
    "status.needs.api_key": {
        "en": "Off until you add your own API key on the settings page",
        "zh": "未启用：请先在设置页面填写你自己的 API key",
    },
    "status.needs.contact_email": {
        "en": "Off until you set a contact email address on the settings page",
        "zh": "未启用：请先在设置页面填写联系邮箱",
    },
    "status.needs.other": {
        "en": "Off until it is set up on the settings page",
        "zh": "未启用：请先在设置页面完成配置",
    },
    "status.degraded": {
        "en": "Paused until {until} UTC after: {error}",
        "zh": "暂停到 {until} UTC，原因：{error}",
    },
    "status.error": {"en": "Last request failed: {error}", "zh": "上次请求失败：{error}"},
    "failure.paused": {
        "en": "paused until {until} UTC after: {error}",
        "zh": "已暂停到 {until} UTC，原因：{error}",
    },
    "failure.no_provider": {
        "en": "No working provider for {capability} ({key})",
        "zh": "{key} 的{capability}没有可用的数据源",
    },
    "failure.failed": {
        "en": "{provider} could not fetch {capability} for {key}: {error}",
        "zh": "{provider} 获取 {key} 的{capability}失败：{error}",
    },
    # What each capability (registry.CAPABILITIES) supplies, as the user reads it.
    "capability.prices": {"en": "daily prices", "zh": "日线价格"},
    "capability.actions": {"en": "dividends and splits", "zh": "分红和拆股"},
    "capability.classification": {
        "en": "security details (type, sector)",
        "zh": "证券信息（类型、行业）",
    },
    "capability.holdings": {"en": "fund holdings", "zh": "基金持仓明细"},
    "capability.options": {"en": "option chains", "zh": "期权链"},
    "capability.fx": {"en": "exchange rates", "zh": "汇率"},
    "capability.rates": {"en": "interest rates", "zh": "利率"},
    "failure.unexpected": {
        "en": "unexpected {kind} in the provider",
        "zh": "数据源内部出现意外错误 {kind}",
    },
    "failure.mixed_basis": {
        "en": "{source} has bars only from {first}, but the stored history from {old_source} "
        "starts {old_first}; not mixed, because providers adjust prices differently",
        "zh": "{source} 只有 {first} 之后的数据，而已存的 {old_source} 数据从 {old_first} 开始；"
        "不同数据源的价格调整方式不同，因此不混用",
    },
    "failure.served_stale": {
        "en": "; showing cached data from {fetched}",
        "zh": "；改用 {fetched} 缓存的数据",
    },
    # One line for the same failure of several keys (symbols, pairs, series).
    "failure.no_provider_many": {
        "en": "No working provider for {capability} ({count}: {keys})",
        "zh": "{capability}没有可用的数据源（共 {count} 项：{keys}）",
    },
    "failure.failed_many": {
        "en": "{provider} could not fetch {capability} ({count}: {keys}): {error}",
        "zh": "{provider} 获取{capability}失败（共 {count} 项：{keys}）：{error}",
    },
    "failure.served_stale_many": {"en": "; showing cached data", "zh": "；改用缓存的数据"},
    "failure.keys_more": {"en": "{keys} and {n} more", "zh": "{keys} 及另外 {n} 项"},
    "failure.key_sep": {"en": ", ", "zh": "、"},
}

# A line that stands for several failed keys names at most this many of them.
SHOWN_KEYS = 5


def capability_label(capability: str, lang: str) -> str:
    """The user-facing name of a capability id (``registry.CAPABILITIES``);
    an unknown id is shown as is."""
    text = MESSAGES.get(f"capability.{capability}")
    return tr(text, lang) if text else capability


# -- result models -------------------------------------------------------------


class LatestClose(Model):
    """Last and previous official close, taken from the stored daily bars (never
    from a provider's "previous close" field)."""

    symbol: str
    last_date: date | None = None
    last_close: float | None = None
    prev_date: date | None = None
    prev_close: float | None = None
    provenance: Provenance


class CorporateActions(Model):
    symbol: str
    actions: list[CorporateAction]
    provenance: Provenance


class OptionExpiries(Model):
    underlying: str
    expiries: list[date]
    provenance: Provenance


class FxSeries(Model):
    """Daily rates, units of ``quote`` per one ``base``."""

    base: str
    quote: str
    rates: list[FxRate]
    provenance: Provenance

    def rate_on(self, day: date) -> FxRate | None:
        """Latest rate on or before ``day`` within this series."""
        best: FxRate | None = None
        for r in self.rates:
            if r.date <= day and (best is None or r.date > best.date):
                best = r
        return best


class RateSeries(Model):
    """A provider series (e.g. FRED ``DGS3MO``) in its own units."""

    model_config = {"arbitrary_types_allowed": True, "extra": "forbid"}

    series_id: str
    series: pd.Series
    provenance: Provenance


class RiskFreeRate(Model):
    series_id: str
    rate: float | None = None  # annual, as a fraction (4.36 % -> 0.0436)
    observation_date: date | None = None
    provenance: Provenance


class FetchFailure(Model):
    at: datetime
    capability: str
    key: str  # symbol(s), pair or series the fetch was for
    provider: str | None = None  # None = no provider could be tried
    error: str
    served_stale: bool = False  # cached data was served instead
    message: str  # for the user, in the configured language


@dataclass(frozen=True)
class FailureSummary:
    """Failed requests as the user reads them (``MarketData.summarize_failures``)."""

    count: int  # distinct failed requests
    # Requests not made because Yahoo Finance waits for its terms to be
    # acknowledged and no other provider of that data is set up.
    yahoo_terms: int
    # The other failures, one line per kind (capability, provider, error).
    lines: list[str] = field(default_factory=list)


class ProviderStatus(Model):
    """One row of the settings page."""

    name: str
    capabilities: list[str]
    enabled: bool  # configured (consent / key present)
    needs: str | None = None  # "consent" | "api_key" | "contact_email" when not enabled
    degraded: bool = False
    degraded_until: datetime | None = None
    last_error: str | None = None
    last_error_at: datetime | None = None
    last_success_at: datetime | None = None
    message: str


class _StatusRecord(Model):
    degraded_until: datetime | None = None
    last_error: str | None = None
    last_error_at: datetime | None = None
    last_success_at: datetime | None = None
    written_at: datetime | None = None


class _Attempt:
    """Outcome of one provider call."""

    __slots__ = ("ok", "value", "error", "not_covered")

    def __init__(
        self, ok: bool, value: Any = None, error: str | None = None, not_covered: bool = False
    ):
        self.ok = ok
        self.value = value
        self.error = error
        self.not_covered = not_covered


# -- calendar helpers ------------------------------------------------------------


def _prev_weekday(d: date) -> date:
    d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def last_settled_session(now: datetime) -> date:
    """Latest weekday whose daily bar is final at ``now`` (New York time).
    Exchange holidays are not modelled: a holiday only costs one extra fetch."""
    local = now.astimezone(NEW_YORK)
    d = local.date()
    if d.weekday() >= 5:
        while d.weekday() >= 5:
            d -= timedelta(days=1)
        return d
    if local.time() < SESSION_SETTLED_LOCAL:
        return _prev_weekday(d)
    return d


def settle_time(d: date) -> datetime:
    return datetime.combine(d, SESSION_SETTLED_LOCAL, NEW_YORK).astimezone(UTC)


def market_open(now: datetime) -> bool:
    local = now.astimezone(NEW_YORK)
    return local.weekday() < 5 and SESSION_OPEN_LOCAL <= local.time() < SESSION_CLOSE_LOCAL


def last_session_open(now: datetime) -> datetime:
    """Opening time of the latest session that has started at ``now``."""
    local = now.astimezone(NEW_YORK)
    d = local.date()
    if d.weekday() >= 5 or local.time() < SESSION_OPEN_LOCAL:
        d = _prev_weekday(d) if d.weekday() < 5 else d
        while d.weekday() >= 5:
            d -= timedelta(days=1)
    return datetime.combine(d, SESSION_OPEN_LOCAL, NEW_YORK).astimezone(UTC)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat()


def _parse_dt(text: str | None) -> datetime | None:
    if not text:
        return None
    dt = datetime.fromisoformat(text)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _empty_frame() -> pd.DataFrame:
    frame = pd.DataFrame(
        {c: pd.Series(dtype="float64") for c in PRICE_FIELDS},
        index=pd.DatetimeIndex([], name="date"),
    )
    return frame


def _with_flag(flags: Iterable[Flag], *extra: Flag) -> list[Flag]:
    out: list[Flag] = []
    for f in [*flags, *extra]:
        if f not in out:
            out.append(f)
    return out


# -- the service ---------------------------------------------------------------


class MarketData:
    """Market data for the rest of the app. Construct one per process or run::

    md = MarketData(store, config, http)
    md.prices(["SPY", "GOOG"], date(2023, 1, 1), date(2026, 12, 11))
    """

    def __init__(
        self,
        store: Store,
        config: Config,
        http: Http,
        providers: Sequence[Any] | None = None,
        *,
        asset_class_overrides: Mapping[str, str] | None = None,
        clock: Callable[[], datetime] = _utc_now,
    ):
        """``providers`` defaults to ``registry.default_providers(config, http)``.
        ``asset_class_overrides`` maps symbol -> asset class (validated; a bad
        value raises ``ValueError``); when ``None`` it is read from
        ``config.marketdata.asset_class_overrides`` if that setting exists.
        ``clock`` returns the current UTC time (tests pass a fixed one)."""
        self.store = store
        self.config = config
        self.http = http
        self.providers: list[Any] = (
            list(providers) if providers is not None else default_providers(config, http)
        )
        if store.path != ":memory:":
            # Providers that keep files of their own (yfinance's caches) keep
            # them in the app's data folder, next to the database.
            data_folder = Path(store.path).parent
            for p in self.providers:
                use_data_folder = getattr(p, "use_data_folder", None)
                if callable(use_data_folder):
                    use_data_folder(data_folder)
        if asset_class_overrides is None:
            asset_class_overrides = getattr(config.marketdata, "asset_class_overrides", None) or {}
        self.overrides = validate_overrides(asset_class_overrides)
        self.lang = config.general.language
        self._clock = clock
        self._lock = threading.RLock()
        self._failures: list[FetchFailure] = []
        self._status: dict[str, _StatusRecord] = {}
        for p in self.providers:
            cached = store.cache_get(NS_STATUS, p.name)
            self._status[p.name] = (
                _StatusRecord.model_validate(cached) if cached else _StatusRecord()
            )

    # -- provider plumbing -------------------------------------------------

    def _now(self) -> datetime:
        return self._clock()

    def _providers_for(self, capability: str) -> list[Any]:
        indexed = [
            (rank(p, capability), i, p)
            for i, p in enumerate(self.providers)
            if capability in capabilities_of(p)
        ]
        return [p for _, _, p in sorted(indexed, key=lambda t: (t[0], t[1]))]

    def _skip(self, provider: Any) -> tuple[str | None, str] | None:
        """``(provider, reason)`` when ``provider`` must not be called now, else
        ``None``. A provider that is not set up gives no provider name (the
        failure reads "no working provider"); a paused one names itself and
        says, in the user's language, until when and after which error."""
        is_configured = getattr(provider, "is_configured", None)
        if callable(is_configured) and not is_configured():
            return None, f"{provider.name} is not set up ({getattr(provider, 'requires', None)})"
        with self._lock:
            rec = self._status[provider.name]
            until, error = rec.degraded_until, rec.last_error
        if until is not None and self._now() < until:
            reason = tr(
                MESSAGES["failure.paused"],
                self.lang,
                until=until.astimezone(UTC).strftime("%Y-%m-%d %H:%M"),
                error=error or "",
            )
            return provider.name, reason
        return None

    def _ttl(self, provider_name: str | None, kind: str) -> timedelta:
        for p in self.providers:
            if p.name == provider_name:
                ttl = (getattr(p, "cache_ttl", None) or {}).get(kind)
                if ttl is not None:
                    return ttl
        return DEFAULT_TTL[kind]

    def _attempt(
        self, capability: str, provider: Any, key: str, call: Callable[[], Any]
    ) -> _Attempt:
        try:
            value = call()
        except NotCovered as exc:
            log.debug("%s does not cover %s %s: %s", provider.name, capability, key, exc)
            return _Attempt(False, not_covered=True)
        except RateLimited as exc:
            pause = max(DEGRADED_FOR, timedelta(seconds=exc.retry_after_s or 0))
            self._record_error(provider.name, str(exc), degrade_for=pause)
            return _Attempt(False, value=getattr(exc, "partial", None), error=str(exc))
        except HostPaused as exc:
            self._record_error(provider.name, str(exc), degrade_for=DEGRADED_FOR)
            return _Attempt(False, error=str(exc))
        except AuthRequired as exc:
            self._record_error(provider.name, str(exc))
            return _Attempt(False, error=str(exc))
        except (ProviderError, HttpError) as exc:
            self._record_error(provider.name, str(exc))
            # A batch call may hand back what it got before one item failed.
            return _Attempt(False, value=getattr(exc, "partial", None), error=str(exc))
        except Exception as exc:  # a provider bug must not stop a review
            log.exception("Unexpected error in %s (%s %s)", provider.name, capability, key)
            error = tr(MESSAGES["failure.unexpected"], self.lang, kind=type(exc).__name__)
            self._record_error(provider.name, error)
            return _Attempt(False, error=error)
        self._record_success(provider.name)
        return _Attempt(True, value=value)

    def _record_error(self, name: str, error: str, *, degrade_for: timedelta | None = None) -> None:
        now = self._now()
        with self._lock:
            rec = self._status[name]
            rec.last_error = error
            rec.last_error_at = now
            if degrade_for is not None:
                rec.degraded_until = now + degrade_for
            self._persist_status(name, rec, now)

    def _record_success(self, name: str) -> None:
        now = self._now()
        with self._lock:
            rec = self._status[name]
            changed = rec.last_error is not None or rec.degraded_until is not None
            rec.last_success_at = now
            rec.last_error = None
            rec.degraded_until = None
            due = rec.written_at is None or now - rec.written_at > STATUS_SUCCESS_WRITE_EVERY
            if changed or due:
                self._persist_status(name, rec, now)

    def _persist_status(self, name: str, rec: _StatusRecord, now: datetime) -> None:
        rec.written_at = now
        self.store.cache_put(NS_STATUS, name, rec.model_dump(mode="json"))

    def _fail(
        self,
        capability: str,
        key: str,
        provider: str | None,
        error: str | None,
        *,
        served_from: datetime | None = None,
    ) -> None:
        if provider is None or error is None:
            message = tr(
                MESSAGES["failure.no_provider"],
                self.lang,
                capability=capability_label(capability, self.lang),
                key=key,
            )
            error = error or message
        else:
            message = tr(
                MESSAGES["failure.failed"],
                self.lang,
                provider=provider,
                capability=capability_label(capability, self.lang),
                key=key,
                error=error,
            )
        if served_from is not None:
            message += tr(
                MESSAGES["failure.served_stale"],
                self.lang,
                fetched=served_from.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            )
        failure = FetchFailure(
            at=self._now(),
            capability=capability,
            key=key,
            provider=provider,
            error=error,
            served_stale=served_from is not None,
            message=message,
        )
        # The user reads failures through ``fetch_failures`` (stage messages,
        # data notes); the log keeps them only for whoever enables INFO.
        log.info("%s", message)
        with self._lock:
            self._failures.append(failure)

    def _first_of(
        self, capability: str, key: str, call: Callable[[Any], Any]
    ) -> tuple[Any, Any | None, tuple[str | None, str | None]]:
        """Try providers in order until one answers (value not ``None``).
        Returns ``(value, provider, (last_failed_provider, last_error))``."""
        last: tuple[str | None, str | None] = (None, None)
        for provider in self._providers_for(capability):
            skip = self._skip(provider)
            if skip is not None:
                if last[1] is None:
                    last = skip
                continue
            attempt = self._attempt(capability, provider, key, lambda p=provider: call(p))
            if attempt.ok and attempt.value is not None:
                return attempt.value, provider, (None, None)
            if attempt.error is not None:
                last = (provider.name, attempt.error)
        return None, None, last

    # -- failures and status -----------------------------------------------

    def fetch_failures(self) -> list[FetchFailure]:
        """Failures recorded by this instance, oldest first (for run notes)."""
        with self._lock:
            return list(self._failures)

    def waits_for_yahoo_terms(self, capability: str) -> bool:
        """True when no provider of ``capability`` is set up and one of them
        is Yahoo Finance waiting for its terms to be acknowledged."""
        waiting = False
        for provider in self._providers_for(capability):
            is_configured = getattr(provider, "is_configured", None)
            if not callable(is_configured) or is_configured():
                return False
            if provider.name == YahooProvider.name:
                waiting = True
        return waiting

    def summarize_failures(self, failures: Sequence[FetchFailure]) -> FailureSummary:
        """``failures`` as the user reads them. A failure repeated for the same
        key counts once. Requests no provider could take because Yahoo
        Finance waits for its terms are only counted (``yahoo_terms``); the
        others become one line per kind of failure (same capability,
        provider and error): its own message for one key, else one line with
        the count and the first ``SHOWN_KEYS`` keys."""
        groups: dict[tuple[str, str | None, str | None, bool], dict[str, FetchFailure]] = {}
        terms: set[tuple[str, str]] = set()
        waiting: dict[str, bool] = {}
        for f in failures:
            if f.provider is None:
                if f.capability not in waiting:
                    waiting[f.capability] = self.waits_for_yahoo_terms(f.capability)
                if waiting[f.capability]:
                    terms.add((f.capability, f.key))
                    continue
                # Without a provider the message carries no error text.
                kind = (f.capability, None, None, f.served_stale)
            else:
                kind = (f.capability, f.provider, f.error, f.served_stale)
            groups.setdefault(kind, {}).setdefault(f.key, f)
        lines = [self._failure_line(kind, list(by_key.values())) for kind, by_key in groups.items()]
        count = len(terms) + sum(len(by_key) for by_key in groups.values())
        return FailureSummary(count=count, yahoo_terms=len(terms), lines=lines)

    def _failure_line(
        self, kind: tuple[str, str | None, str | None, bool], failures: list[FetchFailure]
    ) -> str:
        if len(failures) == 1:
            return failures[0].message
        capability, provider, error, served_stale = kind
        keys = [f.key for f in failures]
        shown = tr(MESSAGES["failure.key_sep"], self.lang).join(keys[:SHOWN_KEYS])
        if len(keys) > SHOWN_KEYS:
            shown = tr(
                MESSAGES["failure.keys_more"], self.lang, keys=shown, n=len(keys) - SHOWN_KEYS
            )
        label = capability_label(capability, self.lang)
        if provider is None:
            line = tr(
                MESSAGES["failure.no_provider_many"],
                self.lang,
                capability=label,
                count=len(keys),
                keys=shown,
            )
        else:
            line = tr(
                MESSAGES["failure.failed_many"],
                self.lang,
                provider=provider,
                capability=label,
                count=len(keys),
                keys=shown,
                error=error or "",
            )
        if served_stale:
            line += tr(MESSAGES["failure.served_stale_many"], self.lang)
        return line

    def provider_status(self) -> list[ProviderStatus]:
        """One row per provider for the settings page."""
        now = self._now()
        out: list[ProviderStatus] = []
        for p in self.providers:
            is_configured = getattr(p, "is_configured", None)
            enabled = bool(is_configured()) if callable(is_configured) else True
            needs = None if enabled else (getattr(p, "requires", None) or "other")
            with self._lock:
                rec = self._status[p.name].model_copy()
            degraded = rec.degraded_until is not None and now < rec.degraded_until
            if not enabled:
                key = f"status.needs.{needs}"
                message = tr(MESSAGES.get(key, MESSAGES["status.needs.other"]), self.lang)
            elif degraded:
                assert rec.degraded_until is not None
                message = tr(
                    MESSAGES["status.degraded"],
                    self.lang,
                    until=rec.degraded_until.astimezone(UTC).strftime("%Y-%m-%d %H:%M"),
                    error=rec.last_error or "",
                )
            elif rec.last_error is not None:
                message = tr(MESSAGES["status.error"], self.lang, error=rec.last_error)
            elif rec.last_success_at is not None:
                message = tr(MESSAGES["status.ok"], self.lang)
            else:
                message = tr(MESSAGES["status.unused"], self.lang)
            out.append(
                ProviderStatus(
                    name=p.name,
                    capabilities=capabilities_of(p),
                    enabled=enabled,
                    needs=needs,
                    degraded=degraded,
                    degraded_until=rec.degraded_until if degraded else None,
                    last_error=rec.last_error,
                    last_error_at=rec.last_error_at,
                    last_success_at=rec.last_success_at,
                    message=message,
                )
            )
        return out

    # -- prices ------------------------------------------------------------

    def prices(self, symbols: Sequence[str], start: date, end: date) -> dict[str, PriceSeries]:
        """Daily bars for every requested symbol (upper-cased keys, all present).

        A symbol nobody has comes back with an empty frame and ``MISSING``; one
        whose refresh failed comes back from the store with ``STALE`` when its
        last bar is older than the last settled session."""
        syms = list(dict.fromkeys(s.strip().upper() for s in symbols if s.strip()))
        now = self._now()
        target = min(end, last_settled_session(now))
        failed: dict[str, tuple[str | None, str | None]] = {}

        plans: dict[tuple[date, date], list[str]] = {}
        modes: dict[str, str] = {}
        for sym in syms:
            plan = self._price_plan(sym, start, end, target, now)
            if plan is not None:
                fs, fe, mode = plan
                plans.setdefault((fs, fe), []).append(sym)
                modes[sym] = mode

        for (fs, fe), group in plans.items():
            results, errors, not_covered = self._fetch_prices(group, fs, fe)
            for sym, series in results.items():
                is_tail = modes[sym] == "tail"
                mixed = None if is_tail else self._mixed_basis(sym, series)
                if mixed is not None:
                    failed[sym] = mixed
                    continue
                rebase = self._store_series(sym, series, fs, is_tail, now)
                if rebase is not None:
                    redo, redo_errors, _ = self._fetch_prices([sym], rebase[0], rebase[1])
                    if sym in redo:
                        mixed = self._mixed_basis(sym, redo[sym])
                        if mixed is not None:
                            failed[sym] = mixed
                        else:
                            self._store_series(sym, redo[sym], rebase[0], False, now)
                    else:
                        failed[sym] = redo_errors.get(sym, (None, None))
            for sym in not_covered:
                self._mark_checked(sym, fs, now)
            failed.update(errors)

        out: dict[str, PriceSeries] = {}
        for sym in syms:
            out[sym] = self._serve_prices(sym, start, end, target, failed.get(sym))
        return out

    def _price_meta(self, symbol: str) -> dict[str, Any]:
        return self.store.cache_get(NS_PRICE_META, symbol) or {}

    def _price_plan(
        self, symbol: str, start: date, end: date, target: date, now: datetime
    ) -> tuple[date, date, str] | None:
        if start > end:
            return None
        meta = self._price_meta(symbol)
        fetched_at = _parse_dt(meta.get("fetched_at"))
        requested_from = (
            date.fromisoformat(meta["requested_from"]) if meta.get("requested_from") else None
        )
        coverage = self.store.price_coverage(symbol)
        if coverage is None:
            # Recently confirmed that no provider has this range: do not ask again yet.
            if (
                fetched_at is not None
                and requested_from is not None
                and requested_from <= start
                and now - fetched_at < NEGATIVE_TTL
            ):
                return None
            return (start, end, "full")
        first, last, _ = coverage
        if fetched_at is None:
            fetched_at = coverage[2] if coverage[2].tzinfo else coverage[2].replace(tzinfo=UTC)
        if start < min(first, requested_from or first):
            return (min(start, first), max(end, last), "full")
        if last >= target:
            return None
        if fetched_at >= settle_time(target) and now - fetched_at < PRICE_RETRY_AFTER:
            return None  # fetched after that session settled: a holiday or provider lag
        return (max(first, last - timedelta(days=CORRECTION_WINDOW_DAYS)), end, "tail")

    def _fetch_prices(
        self, symbols: list[str], start: date, end: date
    ) -> tuple[dict[str, PriceSeries], dict[str, tuple[str | None, str | None]], set[str]]:
        """(results, symbol -> (provider, error) for failures, symbols nobody covers)."""
        remaining = list(symbols)
        results: dict[str, PriceSeries] = {}
        errors: dict[str, tuple[str | None, str | None]] = {}
        for provider in self._providers_for("prices"):
            if not remaining:
                break
            skip = self._skip(provider)
            if skip is not None:
                for sym in remaining:
                    errors.setdefault(sym, skip)
                continue
            batch = list(remaining)
            attempt = self._attempt(
                "prices",
                provider,
                ",".join(batch),
                lambda p=provider, b=batch: p.get_daily_bars(b, start, end),
            )
            got = attempt.value or {}
            for key, series in got.items():
                sym = str(key).upper()
                if sym in remaining and series is not None and not series.frame.empty:
                    results[sym] = series
            remaining = [s for s in remaining if s not in results]
            if attempt.error is not None:
                for sym in remaining:
                    errors[sym] = (provider.name, attempt.error)
        for sym in results:
            errors.pop(sym, None)
        not_covered = {s for s in remaining if s not in errors}
        if not self._providers_for("prices"):
            for sym in remaining:
                errors[sym] = (None, None)
            not_covered = set()
        return results, errors, not_covered

    def _store_series(
        self, symbol: str, series: PriceSeries, fetch_start: date, is_tail: bool, now: datetime
    ) -> tuple[date, date] | None:
        """Write a fetched series. For a tail refresh whose overlap with the stored
        bars changed (or whose provider changed), write nothing and return the
        range to re-pull in full instead."""
        meta = self._price_meta(symbol)
        frame = series.frame
        source = series.provenance.source
        if is_tail:
            stored = self.store.prices(symbol, fetch_start, frame.index[-1].date())
            if meta.get("source") not in (None, source) or _rebased(stored, frame):
                coverage = self.store.price_coverage(symbol)
                first = coverage[0] if coverage else fetch_start
                last = max(coverage[1] if coverage else fetch_start, frame.index[-1].date())
                requested_from = (
                    date.fromisoformat(meta["requested_from"])
                    if meta.get("requested_from")
                    else first
                )
                return (min(first, requested_from), last)
        self.store.upsert_prices(symbol, frame, source)
        requested_from = fetch_start
        if meta.get("requested_from") and is_tail:
            requested_from = date.fromisoformat(meta["requested_from"])
        elif meta.get("requested_from"):
            requested_from = min(fetch_start, date.fromisoformat(meta["requested_from"]))
        self.store.cache_put(
            NS_PRICE_META,
            symbol,
            {
                "source": source,
                "currency": series.currency,
                "flags": [f.value for f in series.provenance.flags if f is not Flag.STALE],
                "fetched_at": _iso(now),
                "requested_from": requested_from.isoformat(),
            },
        )
        return None

    def _mixed_basis(self, symbol: str, series: PriceSeries) -> tuple[str, str] | None:
        """``(provider, error)`` when writing ``series`` would leave stored bars
        from another provider before its first bar. Providers adjust prices
        differently, so the stored history would jump at the seam; the stored
        series is kept (and served STALE) instead."""
        old_source = self._price_meta(symbol).get("source")
        source = series.provenance.source
        coverage = self.store.price_coverage(symbol)
        if old_source in (None, source) or coverage is None or series.frame.empty:
            return None
        new_first = series.frame.index[0].date()
        if new_first <= coverage[0]:
            return None  # every stored bar is replaced
        error = tr(
            MESSAGES["failure.mixed_basis"],
            self.lang,
            source=source,
            first=new_first.isoformat(),
            old_source=old_source,
            old_first=coverage[0].isoformat(),
        )
        return source, error

    def _mark_checked(self, symbol: str, fetch_start: date, now: datetime) -> None:
        """Remember that no provider had data from ``fetch_start``."""
        meta = self._price_meta(symbol)
        prev = meta.get("requested_from")
        meta["requested_from"] = (
            min(fetch_start, date.fromisoformat(prev)) if prev else fetch_start
        ).isoformat()
        meta["fetched_at"] = _iso(now)
        self.store.cache_put(NS_PRICE_META, symbol, meta)

    def _serve_prices(
        self,
        symbol: str,
        start: date,
        end: date,
        target: date,
        failure: tuple[str | None, str | None] | None,
    ) -> PriceSeries:
        meta = self._price_meta(symbol)
        frame = self.store.prices(symbol, start, end)
        fetched_at = _parse_dt(meta.get("fetched_at")) or self._now()
        flags = [Flag(f) for f in meta.get("flags", [])]
        coverage = self.store.price_coverage(symbol)
        if frame.empty:
            flags = _with_flag(flags, Flag.MISSING)
            if failure is not None:
                self._fail("prices", symbol, failure[0], failure[1])
        elif failure is not None:
            if coverage is not None and coverage[1] < target:
                flags = _with_flag(flags, Flag.STALE)
            self._fail("prices", symbol, failure[0], failure[1], served_from=fetched_at)
        if frame.empty:
            frame = _empty_frame()
        return PriceSeries(
            symbol=symbol,
            currency=meta.get("currency") or "USD",
            frame=frame,
            provenance=Provenance(
                source=meta.get("source") or "none",
                fetched_at=fetched_at,
                as_of=frame.index[-1].date() if not frame.empty else None,
                flags=flags,
            ),
        )

    def price_frame(
        self, symbols: Sequence[str], start: date, end: date, field: str = "adj_close"
    ) -> pd.DataFrame:
        """Wide frame: one column per symbol (requested order, upper-case), the
        union of trading dates as a ``DatetimeIndex`` named ``date``, ``NaN``
        where a symbol has no bar. Never forward-filled. ``frame.attrs["flags"]``
        maps symbol -> list of flag values."""
        if field not in PRICE_FIELDS:
            raise ValueError(f"field must be one of {PRICE_FIELDS}, got {field!r}")
        series = self.prices(symbols, start, end)
        columns = {sym: ps.frame[field] for sym, ps in series.items()}
        frame = pd.DataFrame(columns) if columns else pd.DataFrame()
        frame = frame.reindex(columns=list(series)).astype("float64")
        frame.index = pd.DatetimeIndex(frame.index, name="date")
        frame = frame.sort_index()
        frame.attrs["flags"] = {
            sym: [f.value for f in ps.provenance.flags] for sym, ps in series.items()
        }
        return frame

    def latest_close(self, symbol: str, as_of: date | None = None) -> LatestClose:
        """Last two closes on or before ``as_of`` (default: today in New York)."""
        day = as_of or self._now().astimezone(NEW_YORK).date()
        series = self.prices([symbol], day - timedelta(days=14), day)[symbol.strip().upper()]
        closes = series.frame["close"].dropna()
        last = closes.iloc[-1:] if len(closes) else closes
        prev = closes.iloc[-2:-1] if len(closes) > 1 else closes.iloc[0:0]
        return LatestClose(
            symbol=series.symbol,
            last_date=last.index[0].date() if len(last) else None,
            last_close=float(last.iloc[0]) if len(last) else None,
            prev_date=prev.index[0].date() if len(prev) else None,
            prev_close=float(prev.iloc[0]) if len(prev) else None,
            provenance=series.provenance,
        )

    # -- classification ----------------------------------------------------

    def security_info(self, symbols: Sequence[str]) -> dict[str, SecurityInfo]:
        """Classification for every requested symbol, with asset-class overrides
        applied (user, then built-in). A symbol nobody covers gets a record with
        only the override's asset class (if any) and ``MISSING``."""
        syms = list(dict.fromkeys(s.strip().upper() for s in symbols if s.strip()))
        now = self._now()
        out: dict[str, SecurityInfo] = {}
        cached: dict[str, tuple[SecurityInfo | None, datetime]] = {}
        need: list[str] = []
        for sym in syms:
            entry = self.store.cache_get(NS_INFO, sym)
            if entry:
                fetched = _parse_dt(entry["fetched_at"]) or now
                info = SecurityInfo.model_validate(entry["info"]) if entry.get("info") else None
                ttl = self._ttl(entry.get("source"), "classification") if info else NEGATIVE_TTL
                cached[sym] = (info, fetched)
                if now - fetched < ttl:
                    if info is not None:
                        out[sym] = info
                    continue
            need.append(sym)

        if need:
            fetched_infos, errors = self._fetch_classification(need)
            for sym in need:
                info = fetched_infos.get(sym)
                if info is not None:
                    self.store.cache_put(
                        NS_INFO,
                        sym,
                        {
                            "fetched_at": _iso(now),
                            "source": info.provenance.source,
                            "info": info.model_dump(mode="json"),
                        },
                    )
                    out[sym] = info
                    continue
                old_info, old_fetched = cached.get(sym, (None, now))
                if sym in errors:
                    provider, error = errors[sym]
                    if old_info is not None:
                        prov = old_info.provenance.model_copy(
                            update={"flags": _with_flag(old_info.provenance.flags, Flag.STALE)}
                        )
                        out[sym] = old_info.model_copy(update={"provenance": prov})
                        self._fail("classification", sym, provider, error, served_from=old_fetched)
                    else:
                        self._fail("classification", sym, provider, error)
                else:
                    # Every provider answered "not covered": remember that for a day.
                    self.store.cache_put(
                        NS_INFO, sym, {"fetched_at": _iso(now), "source": None, "info": None}
                    )

        result: dict[str, SecurityInfo] = {}
        for sym in syms:
            info = out.get(sym)
            if info is None:
                info = SecurityInfo(
                    symbol=sym,
                    asset_class=override_for(sym, self.overrides),
                    provenance=Provenance(source="none", fetched_at=now, flags=[Flag.MISSING]),
                )
            result[sym] = apply_overrides(info, self.overrides)
        return result

    def _fetch_classification(
        self, symbols: list[str]
    ) -> tuple[dict[str, SecurityInfo], dict[str, tuple[str | None, str | None]]]:
        """First provider that covers a symbol is primary; later providers only
        fill fields the primary left empty (asked only while ``asset_class`` or
        ``name`` is still missing)."""
        out: dict[str, SecurityInfo] = {}
        errors: dict[str, tuple[str | None, str | None]] = {}
        providers = self._providers_for("classification")
        if not providers:
            return out, {s: (None, None) for s in symbols}
        for provider in providers:
            wanted = [
                s
                for s in symbols
                if s not in out or out[s].asset_class is None or out[s].name is None
            ]
            if not wanted:
                break
            skip = self._skip(provider)
            if skip is not None:
                for sym in wanted:
                    if sym not in out:
                        errors.setdefault(sym, skip)
                continue
            attempt = self._attempt(
                "classification",
                provider,
                ",".join(wanted),
                lambda p=provider, w=wanted: p.get_security_info(w),
            )
            for key, info in (attempt.value or {}).items():
                sym = str(key).upper()
                if sym not in wanted or info is None:
                    continue
                out[sym] = _merge_info(out[sym], info) if sym in out else info
            if attempt.error is not None:
                for sym in wanted:
                    if sym not in out:
                        errors[sym] = (provider.name, attempt.error)
        for sym in out:
            errors.pop(sym, None)
        return out, errors

    # -- fund holdings -----------------------------------------------------

    def holdings(self, fund_symbol: str) -> HoldingsSnapshot | None:
        """Holdings of a fund from the best provider that covers it, or ``None``
        (the caller shows "look-through missing"). Holdings older than
        ``STALE_HOLDINGS_DAYS`` carry ``STALE``; top-10 lists carry ``PARTIAL``."""
        sym = fund_symbol.strip().upper()
        now = self._now()
        entry = self.store.cache_get(NS_HOLDINGS, sym)
        old: HoldingsSnapshot | None = None
        if entry:
            fetched = _parse_dt(entry["fetched_at"]) or now
            snap_json = entry.get("snapshot")
            old = HoldingsSnapshot.model_validate(snap_json) if snap_json else None
            ttl = self._ttl(entry.get("source"), "holdings") if old else NEGATIVE_TTL
            if now - fetched < ttl:
                return self._holdings_flags(old, now) if old else None

        snapshot, provider, (failed, error) = self._first_of(
            "holdings", sym, lambda p: p.get_holdings(sym)
        )
        if snapshot is not None:
            self.store.cache_put(
                NS_HOLDINGS,
                sym,
                {
                    "fetched_at": _iso(now),
                    "source": provider.name,
                    "snapshot": snapshot.model_dump(mode="json"),
                },
            )
            return self._holdings_flags(snapshot, now)
        if error is None and self._providers_for("holdings"):
            self.store.cache_put(
                NS_HOLDINGS, sym, {"fetched_at": _iso(now), "source": None, "snapshot": None}
            )
            return None
        if old is not None:
            self._fail("holdings", sym, failed, error, served_from=_parse_dt(entry["fetched_at"]))
            snap = self._holdings_flags(old, now)
            prov = snap.provenance.model_copy(
                update={"flags": _with_flag(snap.provenance.flags, Flag.STALE)}
            )
            return snap.model_copy(update={"provenance": prov})
        self._fail("holdings", sym, failed, error)
        return None

    def _holdings_flags(self, snapshot: HoldingsSnapshot, now: datetime) -> HoldingsSnapshot:
        today = now.astimezone(NEW_YORK).date()
        if (today - snapshot.as_of).days > STALE_HOLDINGS_DAYS and not snapshot.provenance.has(
            Flag.STALE
        ):
            prov = snapshot.provenance.model_copy(
                update={"flags": _with_flag(snapshot.provenance.flags, Flag.STALE)}
            )
            return snapshot.model_copy(update={"provenance": prov})
        return snapshot

    # -- corporate actions -------------------------------------------------

    def actions(self, symbol: str, start: date, end: date) -> CorporateActions:
        """Dividends, splits and capital gains with ex-dates in ``[start, end]``."""
        sym = symbol.strip().upper()
        now = self._now()
        today = now.astimezone(NEW_YORK).date()
        entry = self.store.cache_get(NS_ACTIONS, sym)
        fetch_start, fetch_end = start, end
        if entry:
            c_start = date.fromisoformat(entry["start"])
            c_end = date.fromisoformat(entry["end"])
            fetched = _parse_dt(entry["fetched_at"]) or now
            kind = "actions_upcoming" if end >= today else "actions"
            ttl = self._ttl(entry.get("source"), kind)
            if c_start <= start and c_end >= end and now - fetched < ttl:
                return self._serve_actions(sym, entry, start, end, stale=False)
            fetch_start, fetch_end = min(start, c_start), max(end, c_end)

        value, provider, (failed, error) = self._first_of(
            "actions", sym, lambda p: list(p.get_actions(sym, fetch_start, fetch_end))
        )
        if provider is not None:
            entry = {
                "start": fetch_start.isoformat(),
                "end": fetch_end.isoformat(),
                "fetched_at": _iso(now),
                "source": provider.name,
                "actions": [a.model_dump(mode="json") for a in value],
            }
            self.store.cache_put(NS_ACTIONS, sym, entry)
            return self._serve_actions(sym, entry, start, end, stale=False)
        if entry:
            self._fail("actions", sym, failed, error, served_from=_parse_dt(entry["fetched_at"]))
            return self._serve_actions(sym, entry, start, end, stale=True)
        self._fail("actions", sym, failed, error)
        return CorporateActions(
            symbol=sym,
            actions=[],
            provenance=Provenance(source="none", fetched_at=now, flags=[Flag.MISSING]),
        )

    def _serve_actions(
        self, symbol: str, entry: Mapping[str, Any], start: date, end: date, *, stale: bool
    ) -> CorporateActions:
        actions = [CorporateAction.model_validate(a) for a in entry["actions"]]
        actions = [a for a in actions if start <= a.ex_date <= end]
        flags: list[Flag] = [Flag.STALE] if stale else []
        if any(a.estimated for a in actions):
            flags.append(Flag.ESTIMATED)
        return CorporateActions(
            symbol=symbol,
            actions=actions,
            provenance=Provenance(
                source=entry.get("source") or "none",
                fetched_at=_parse_dt(entry["fetched_at"]) or self._now(),
                flags=flags,
            ),
        )

    # -- options -----------------------------------------------------------

    def option_expiries(self, underlying: str) -> OptionExpiries:
        """Listed expiries from today on (New York date)."""
        sym = underlying.strip().upper()
        now = self._now()
        today = now.astimezone(NEW_YORK).date()
        entry = self.store.cache_get(NS_EXPIRIES, sym)
        if entry:
            fetched = _parse_dt(entry["fetched_at"]) or now
            if now - fetched < self._ttl(entry.get("source"), "expiries"):
                return self._serve_expiries(sym, entry, today, stale=False)
        value, provider, (failed, error) = self._first_of(
            "options", sym, lambda p: list(p.list_expiries(sym)) or None
        )
        if provider is not None:
            entry = {
                "fetched_at": _iso(now),
                "source": provider.name,
                "expiries": [d.isoformat() for d in value],
            }
            self.store.cache_put(NS_EXPIRIES, sym, entry)
            return self._serve_expiries(sym, entry, today, stale=False)
        if entry:
            self._fail("options", sym, failed, error, served_from=_parse_dt(entry["fetched_at"]))
            return self._serve_expiries(sym, entry, today, stale=True)
        if error is not None or not self._providers_for("options"):
            self._fail("options", sym, failed, error)
        return OptionExpiries(
            underlying=sym,
            expiries=[],
            provenance=Provenance(source="none", fetched_at=now, flags=[Flag.MISSING]),
        )

    def _serve_expiries(
        self, symbol: str, entry: Mapping[str, Any], today: date, *, stale: bool
    ) -> OptionExpiries:
        expiries = sorted(
            d for d in (date.fromisoformat(x) for x in entry["expiries"]) if d >= today
        )
        return OptionExpiries(
            underlying=symbol,
            expiries=expiries,
            provenance=Provenance(
                source=entry.get("source") or "none",
                fetched_at=_parse_dt(entry["fetched_at"]) or self._now(),
                flags=[Flag.STALE] if stale else [],
            ),
        )

    def option_chain(self, underlying: str, expiry: date) -> OptionChain | None:
        """Quotes for one expiry. While the market is open a snapshot is reused
        for 15 minutes; once it has closed, a snapshot taken during the last
        session is reused rather than pulling off-hours quotes."""
        sym = underlying.strip().upper()
        now = self._now()
        key = f"{sym}:{expiry.isoformat()}"
        entry = self.store.cache_get(NS_CHAIN, key)
        if entry:
            fetched = _parse_dt(entry["fetched_at"]) or now
            fresh = now - fetched < self._ttl(entry.get("source"), "options")
            if not market_open(now) and fetched >= last_session_open(now):
                fresh = True
            if fresh:
                return OptionChain.model_validate(entry["chain"])
        chain, provider, (failed, error) = self._first_of(
            "options", key, lambda p: p.get_chain(sym, expiry)
        )
        if chain is not None:
            payload = {
                "fetched_at": _iso(now),
                "source": provider.name,
                "chain": chain.model_dump(mode="json"),
            }
            self.store.cache_put(NS_CHAIN, key, payload)
            # Keep the last snapshot of each session for history.
            session = last_session_open(now).astimezone(NEW_YORK).date().isoformat()
            self.store.cache_put(NS_CHAIN_DAILY, f"{key}:{session}", payload)
            return chain
        if entry:
            self._fail("options", key, failed, error, served_from=_parse_dt(entry["fetched_at"]))
            old = OptionChain.model_validate(entry["chain"])
            prov = old.provenance.model_copy(
                update={"flags": _with_flag(old.provenance.flags, Flag.STALE)}
            )
            return old.model_copy(update={"provenance": prov})
        self._fail("options", key, failed, error)
        return None

    # -- FX and rates ------------------------------------------------------

    def fx_rates(
        self, base: str, quotes: Sequence[str], start: date, end: date
    ) -> dict[str, FxSeries]:
        """Daily reference rates per quote currency (units of quote per one
        ``base``). A quote equal to ``base`` is omitted (the rate is 1)."""
        base = base.strip().upper()
        wanted = [q for q in dict.fromkeys(q.strip().upper() for q in quotes) if q and q != base]
        now = self._now()
        entries = {q: self.store.cache_get(NS_FX, f"{base}:{q}") for q in wanted}
        plans: dict[tuple[date, date], list[str]] = {}
        for q in wanted:
            entry = entries[q]
            ttl = self._ttl(entry.get("source") if entry else None, "fx")
            plan = _series_plan(entry, start, end, now, ttl)
            if plan is not None:
                plans.setdefault(plan, []).append(q)

        failures: dict[str, tuple[str | None, str | None]] = {}
        for (fs, fe), group in plans.items():
            remaining = list(group)
            got: dict[str, list[FxRate]] = {}
            answered: set[str] = set()
            for provider in self._providers_for("fx"):
                if not remaining:
                    break
                skip = self._skip(provider)
                if skip is not None:
                    for q in remaining:
                        failures.setdefault(q, skip)
                    continue
                batch = list(remaining)
                attempt = self._attempt(
                    "fx",
                    provider,
                    f"{base}/{','.join(batch)}",
                    lambda p=provider, b=batch, s=fs, e=fe: p.get_rates(base, b, s, e),
                )
                if attempt.ok:
                    answered.update(batch)
                    for rate in attempt.value or []:
                        if rate.base.upper() == base and rate.quote.upper() in remaining:
                            got.setdefault(rate.quote.upper(), []).append(rate)
                    for q in [q for q in remaining if q in got]:
                        entries[q] = _series_merge(
                            entries[q],
                            {r.date: r.rate for r in got[q]},
                            fs,
                            fe,
                            provider.name,
                            now,
                        )
                        self.store.cache_put(NS_FX, f"{base}:{q}", entries[q])
                        failures.pop(q, None)
                    remaining = [q for q in remaining if q not in got]
                elif attempt.error is not None:
                    for q in remaining:
                        failures[q] = (provider.name, attempt.error)
            for q in remaining:
                # A provider answered but had no rate in this window (a weekend or
                # holiday): record the window as covered if the pair is known.
                if q in answered and entries[q] and entries[q].get("points"):
                    entries[q] = _series_merge(entries[q], {}, fs, fe, "none", now)
                    self.store.cache_put(NS_FX, f"{base}:{q}", entries[q])
                    failures.pop(q, None)
            if not self._providers_for("fx"):
                for q in remaining:
                    failures[q] = (None, None)

        out: dict[str, FxSeries] = {}
        for q in wanted:
            entry = entries[q]
            points = _series_points(entry, start, end)
            flags: list[Flag] = []
            fetched_at = _parse_dt(entry["fetched_at"]) if entry else now
            if q in failures:
                served = fetched_at if entry and points else None
                self._fail("fx", f"{base}/{q}", *failures[q], served_from=served)
                if served is not None:
                    flags.append(Flag.STALE)
            if not points:
                flags.append(Flag.MISSING)
            out[q] = FxSeries(
                base=base,
                quote=q,
                rates=[FxRate(date=d, base=base, quote=q, rate=v) for d, v in points],
                provenance=Provenance(
                    source=(entry or {}).get("source") or "none",
                    fetched_at=fetched_at or now,
                    as_of=points[-1][0] if points else None,
                    flags=flags,
                ),
            )
        return out

    def fx_rate(self, base: str, quote: str, on: date, max_lookback_days: int = 7) -> FxRate | None:
        """The latest rate on or before ``on`` (``None`` if none within the
        lookback). Identity pairs return 1.0."""
        base, quote = base.strip().upper(), quote.strip().upper()
        if base == quote:
            return FxRate(date=on, base=base, quote=quote, rate=1.0)
        series = self.fx_rates(base, [quote], on - timedelta(days=max_lookback_days), on)
        return series[quote].rate_on(on)

    def rate_series(self, series_id: str, start: date, end: date) -> RateSeries:
        """A rate or index series (e.g. FRED ``DGS3MO``) in its own units."""
        sid = series_id.strip().upper()
        now = self._now()
        entry = self.store.cache_get(NS_RATES, sid)
        ttl = self._ttl(entry.get("source") if entry else None, "rates")
        plan = _series_plan(entry, start, end, now, ttl)
        failure: tuple[str | None, str | None] | None = None
        if plan is not None:
            fs, fe = plan
            value, provider, last = self._first_of(
                "rates", sid, lambda p: _non_empty(p.get_series(sid, fs, fe))
            )
            if provider is not None:
                points = {ts.date(): float(v) for ts, v in value.items()}
                entry = _series_merge(entry, points, fs, fe, provider.name, now)
                self.store.cache_put(NS_RATES, sid, entry)
            elif last[1] is not None or not self._providers_for("rates"):
                failure = last
            else:
                # Providers answered but have no observations for the window.
                entry = _series_merge(entry, {}, fs, fe, "none", now)
                self.store.cache_put(NS_RATES, sid, entry)
        points = _series_points(entry, start, end)
        flags: list[Flag] = []
        fetched_at = (_parse_dt(entry["fetched_at"]) if entry else None) or now
        if failure is not None:
            served = fetched_at if points else None
            self._fail("rates", sid, failure[0], failure[1], served_from=served)
            if served is not None:
                flags.append(Flag.STALE)
        if not points:
            flags.append(Flag.MISSING)
        index = pd.DatetimeIndex([pd.Timestamp(d) for d, _ in points], name="date")
        return RateSeries(
            series_id=sid,
            series=pd.Series([v for _, v in points], index=index, dtype="float64", name=sid),
            provenance=Provenance(
                source=(entry or {}).get("source") or "none",
                fetched_at=fetched_at,
                as_of=points[-1][0] if points else None,
                flags=flags,
            ),
        )

    def risk_free_rate(self, as_of: date, series_id: str = RISK_FREE_SERIES) -> RiskFreeRate:
        """Latest observation on or before ``as_of`` of a percent-quoted yield
        series (default FRED ``DGS3MO``), as a fraction. ``STALE`` when the
        observation is more than ``RISK_FREE_STALE_DAYS`` older than ``as_of``;
        ``rate=None`` and ``MISSING`` when there is none in the lookback."""
        rs = self.rate_series(series_id, as_of - timedelta(days=RISK_FREE_LOOKBACK_DAYS), as_of)
        flags = list(rs.provenance.flags)
        if rs.series.empty:
            return RiskFreeRate(
                series_id=rs.series_id,
                provenance=rs.provenance.model_copy(
                    update={"flags": _with_flag(flags, Flag.MISSING)}
                ),
            )
        obs = rs.series.index[-1].date()
        if (as_of - obs).days > RISK_FREE_STALE_DAYS:
            flags = _with_flag(flags, Flag.STALE)
        return RiskFreeRate(
            series_id=rs.series_id,
            rate=float(rs.series.iloc[-1]) / 100.0,
            observation_date=obs,
            provenance=rs.provenance.model_copy(update={"flags": flags, "as_of": obs}),
        )


# -- helpers ---------------------------------------------------------------------


def _rebased(stored: pd.DataFrame, fresh: pd.DataFrame) -> bool:
    """True when bars present in both frames disagree by more than
    ``REBASE_TOLERANCE`` (a new dividend or split re-based the history)."""
    if stored.empty:
        return False
    common = stored.index.intersection(fresh.index)
    if len(common) == 0:
        return False
    for column in ("close", "adj_close"):
        a = stored.loc[common, column].astype("float64")
        b = fresh.loc[common, column].astype("float64")
        mask = a.notna() & b.notna() & (a != 0)
        if mask.any() and ((b[mask] / a[mask] - 1.0).abs() > REBASE_TOLERANCE).any():
            return True
    return False


def _merge_info(primary: SecurityInfo, extra: SecurityInfo) -> SecurityInfo:
    """Fill ``primary``'s empty fields from ``extra``; provenance stays primary."""
    updates = {
        name: getattr(extra, name)
        for name in SecurityInfo.model_fields
        if name not in ("symbol", "provenance")
        and getattr(primary, name) is None
        and getattr(extra, name) is not None
    }
    return primary.model_copy(update=updates) if updates else primary


def _non_empty(series: pd.Series) -> pd.Series | None:
    return series if series is not None and not series.empty else None


def _series_plan(
    entry: Mapping[str, Any] | None, start: date, end: date, now: datetime, ttl: timedelta
) -> tuple[date, date] | None:
    """Range to fetch for a cached daily series, or ``None`` if the cache will do.

    ``entry["covered"]`` is the date range already requested successfully.
    Values for dates before the fetch day are final; the fetch day itself may
    not have been published yet, so a tail that reaches it is retried after
    ``ttl``."""
    if start > end:
        return None
    if not entry:
        return (start, end)
    c_start = date.fromisoformat(entry["covered"][0])
    c_end = date.fromisoformat(entry["covered"][1])
    fetched = _parse_dt(entry["fetched_at"]) or now
    final_through = min(c_end, fetched.astimezone(UTC).date() - timedelta(days=1))
    head = start < c_start
    tail = end > c_end or (end > final_through and now - fetched >= ttl)
    if head and tail:
        return (start, end)
    if head:
        return (start, c_start)
    if tail:
        # Never start after the first day that is not final: the merged entry
        # claims one contiguous covered range, so a later start would leave an
        # unfetched gap marked as covered.
        fetch_start = max(start, final_through - timedelta(days=CORRECTION_WINDOW_DAYS))
        return (min(fetch_start, final_through + timedelta(days=1)), end)
    return None


def _series_merge(
    entry: Mapping[str, Any] | None,
    points: Mapping[date, float],
    start: date,
    end: date,
    source: str,
    now: datetime,
) -> dict[str, Any]:
    merged: dict[str, float] = dict((entry or {}).get("points", {}))
    merged.update({d.isoformat(): float(v) for d, v in points.items()})
    if entry:
        c_start = min(start, date.fromisoformat(entry["covered"][0]))
        c_end = max(end, date.fromisoformat(entry["covered"][1]))
    else:
        c_start, c_end = start, end
    keep_source = source if points or not entry else entry.get("source") or source
    return {
        "covered": [c_start.isoformat(), c_end.isoformat()],
        "fetched_at": _iso(now),
        "source": keep_source,
        "points": dict(sorted(merged.items())),
    }


def _series_points(
    entry: Mapping[str, Any] | None, start: date, end: date
) -> list[tuple[date, float]]:
    if not entry:
        return []
    out = []
    for text, value in entry.get("points", {}).items():
        d = date.fromisoformat(text)
        if start <= d <= end:
            out.append((d, float(value)))
    return sorted(out)


__all__ = [
    "CorporateActions",
    "FetchFailure",
    "FxSeries",
    "LatestClose",
    "MarketData",
    "OptionExpiries",
    "ProviderStatus",
    "RateSeries",
    "RiskFreeRate",
    "capability_label",
]
