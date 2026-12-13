"""Market-data contract: record types and provider capability protocols.

A provider implements any subset of the capability protocols. The
``MarketData`` service (``marketdata/service.py``) holds an ordered provider
list per capability, tries them in order, caches results in the store and
always returns data together with its provenance and quality flags.

Weak data is never guessed around: a record that is missing, partial, stale or
estimated says so in ``Provenance.flags`` and the UI and the agents repeat it.

Price convention: ``close`` is split-adjusted but not dividend-adjusted;
``adj_close`` is split- and dividend-adjusted (total return). Analytics use
``adj_close`` for returns and ``close`` for option spot and display.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, datetime
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

import pandas as pd
from pydantic import Field

from ..models import Model, OptionRight


class Flag(StrEnum):
    MISSING = "missing"  # no provider has it
    STALE = "stale"  # older than the freshness target for its kind
    PARTIAL = "partial"  # e.g. only the top 10 holdings of a fund
    ESTIMATED = "estimated"  # e.g. next ex-date projected from past cadence
    UNADJUSTED = "unadjusted"  # bars without dividend adjustment
    UNRELIABLE = "unreliable"  # e.g. option quote with a zero bid or a huge spread
    TAXONOMY_MISMATCH = "taxonomy_mismatch"  # sources disagree on sector


class Provenance(Model):
    source: str  # provider name
    fetched_at: datetime  # UTC
    as_of: date | None = None  # the date the data describes
    flags: list[Flag] = Field(default_factory=list)

    def has(self, flag: Flag) -> bool:
        return flag in self.flags


class PriceSeries(Model):
    """Daily bars for one symbol. ``frame`` columns: ``close``, ``adj_close``,
    ``volume`` (float; NaN where unknown), indexed by a tz-naive ``DatetimeIndex``
    of exchange-local trading dates, ascending, no duplicates."""

    model_config = {"arbitrary_types_allowed": True, "extra": "forbid"}

    symbol: str
    currency: str = "USD"
    frame: pd.DataFrame
    provenance: Provenance


class CorporateActionKind(StrEnum):
    DIVIDEND = "dividend"
    SPLIT = "split"
    CAPITAL_GAIN = "capital_gain"


class CorporateAction(Model):
    symbol: str
    kind: CorporateActionKind
    ex_date: date
    amount: float | None = None  # cash per share (dividend / capital gain)
    ratio: float | None = None  # split ratio new/old, e.g. 10.0 for a 10-for-1
    pay_date: date | None = None
    record_date: date | None = None
    declared_date: date | None = None
    currency: str = "USD"
    estimated: bool = False  # projected, not announced


class SecurityInfo(Model):
    """Classification of one symbol.

    ``asset_class`` uses the app's own small vocabulary so exposure maths does
    not depend on a provider's wording:
    ``equity``, ``bond``, ``treasury_bills``, ``cash``, ``commodity:gold``,
    ``commodity:<other>``, ``real_estate``, ``crypto``, ``multi_asset``,
    ``other``. ``quote_type`` is ``EQUITY`` / ``ETF`` / ``MUTUALFUND`` / ...
    """

    symbol: str
    name: str | None = None
    quote_type: str | None = None
    asset_class: str | None = None
    sector: str | None = None
    industry: str | None = None
    taxonomy: str | None = None  # which source's sector scheme: "yahoo", "sic", ...
    country: str | None = None  # ISO 3166-1 alpha-2 of domicile
    exchange: str | None = None
    currency: str | None = None
    fund_category: str | None = None  # e.g. "Ultrashort Bond"
    fund_family: str | None = None
    expense_ratio: float | None = None  # fraction, 0.0009 = 0.09%
    dividend_yield: float | None = None  # trailing 12 months, fraction
    market_cap: float | None = None
    # Stated daily-reset leverage of a leveraged or inverse fund (3.0, -1.0, ...).
    leverage: float | None = None
    cik: str | None = None  # 10-digit, zero-padded
    sec_series_id: str | None = None
    cusip: str | None = None
    isin: str | None = None
    figi: str | None = None
    provenance: Provenance

    @property
    def is_fund(self) -> bool:
        return (self.quote_type or "").upper() in {"ETF", "MUTUALFUND"}


class Holding(Model):
    name: str
    ticker: str | None = None  # None until the CUSIP / ISIN is mapped
    cusip: str | None = None
    isin: str | None = None
    lei: str | None = None  # issuer LEI, the strongest issuer identifier when present
    weight: float  # fraction of net assets, 0..1
    maturity: date | None = None  # debt holdings
    is_collateral: bool = False  # securities-lending collateral; providers should drop these
    asset_category: str | None = None  # provider wording, e.g. N-PORT assetCat
    issuer_category: str | None = None
    sector: str | None = None
    country: str | None = None
    currency: str | None = None


class HoldingsSnapshot(Model):
    fund_symbol: str
    as_of: date
    holdings: list[Holding]
    coverage: float  # sum of the weights present, e.g. 0.42 for a top-10 list
    provenance: Provenance  # PARTIAL / STALE flags live here


class OptionQuote(Model):
    contract_symbol: str  # OCC symbol as the provider prints it
    underlying: str
    expiry: date
    right: OptionRight
    strike: float
    bid: float | None = None
    ask: float | None = None
    last: float | None = None
    volume: int | None = None
    open_interest: int | None = None
    iv_provider: float | None = None  # as reported by the provider
    last_trade: datetime | None = None
    multiplier: float = 100.0
    flags: list[Flag] = Field(default_factory=list)

    @property
    def mid(self) -> float | None:
        if self.bid is None or self.ask is None or self.bid <= 0 or self.ask <= 0:
            return None
        return (self.bid + self.ask) / 2.0


class OptionChain(Model):
    underlying: str
    underlying_price: float | None = None
    expiry: date
    quotes: list[OptionQuote]
    provenance: Provenance


class FxRate(Model):
    date: date
    base: str
    quote: str
    rate: float  # units of ``quote`` per one ``base``


# -- errors ----------------------------------------------------------------


class ProviderError(Exception):
    """A provider call failed. The service logs it and tries the next provider.

    A batch call that got part of the way may attach what it has as ``partial``
    (same shape as the method's normal return value); the service keeps it and
    asks the next provider only for the rest.
    """

    partial: Mapping[str, Any] | None = None


class RateLimited(ProviderError):
    def __init__(self, message: str = "rate limited", retry_after_s: float | None = None):
        super().__init__(message)
        self.retry_after_s = retry_after_s


class AuthRequired(ProviderError):
    """Missing or invalid user-supplied key, or a consent the user has not given."""


class NotCovered(ProviderError):
    """This provider does not cover the symbol or capability."""


# -- capability protocols --------------------------------------------------
#
# Optional attributes the service honours on any provider:
#   requires: str | None            "consent" | "api_key" | "contact_email" (what is needed)
#   is_configured() -> bool         False = skip this provider and say why on the settings page
#   capability_rank: Mapping[str, int]   lower is tried first within a capability (default 50)
#   cache_ttl: Mapping[str, timedelta]   per capability, overrides the service default
# ``NotCovered`` from ``get_actions`` means "symbol unknown here", not "no actions".


@runtime_checkable
class PriceHistoryProvider(Protocol):
    name: str

    def get_daily_bars(
        self, symbols: Sequence[str], start: date, end: date
    ) -> Mapping[str, PriceSeries]:
        """Symbols without data are simply absent from the result."""
        ...


@runtime_checkable
class CorporateActionsProvider(Protocol):
    name: str

    def get_actions(self, symbol: str, start: date, end: date) -> Sequence[CorporateAction]: ...


@runtime_checkable
class ClassificationProvider(Protocol):
    name: str

    def get_security_info(self, symbols: Sequence[str]) -> Mapping[str, SecurityInfo]: ...


@runtime_checkable
class FundHoldingsProvider(Protocol):
    name: str

    def get_holdings(self, fund_symbol: str) -> HoldingsSnapshot | None:
        """``None`` when this provider does not cover the fund."""
        ...


@runtime_checkable
class OptionsProvider(Protocol):
    name: str

    def list_expiries(self, underlying: str) -> Sequence[date]: ...

    def get_chain(self, underlying: str, expiry: date) -> OptionChain: ...


@runtime_checkable
class FxProvider(Protocol):
    name: str

    def get_rates(
        self, base: str, quotes: Sequence[str], start: date, end: date
    ) -> Sequence[FxRate]: ...


@runtime_checkable
class RateProvider(Protocol):
    """Interest-rate and index series by provider series id (e.g. FRED ``DGS3MO``)."""

    name: str

    def get_series(self, series_id: str, start: date, end: date) -> pd.Series:
        """Float series indexed by a tz-naive ``DatetimeIndex``; empty if unknown."""
        ...
