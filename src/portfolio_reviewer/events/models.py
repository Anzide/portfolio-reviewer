"""Normalized event record shared by every event source.

One real-world event is one row, however many providers report it. The row's
identity is its ``dedupe_key`` (rules below); ``id`` is a short hash of it.
Severity comes from fixed rule tables in the sources, never from an LLM.

Dedupe keys
-----------
* SEC filing: ``sec:{accession_number}`` (one filing = one event; 8-K items go
  into ``payload["items"]`` and the severity is the maximum over items).
* Earnings: ``earn:{cik or symbol}:{fiscal_period}`` with the fiscal quarter end
  as ``YYYY-MM``. The date is not part of the key, so an estimated date that
  becomes confirmed, and later "occurred", updates the same row.
* Distribution: ``dist:{symbol}:{ex_date}``.
* Macro: ``macro:{agency}:{release_code}:{reference_period}``,
  FOMC ``macro:FED:FOMC:{meeting_end_date}``.
* News: ``news:{sha1(normalized_url)}``.
* Stress signal observation: ``stress:{series}:{date}``.
* Option expiry of a held contract: ``expiry:{instrument_key}``.
"""

from __future__ import annotations

import hashlib
from datetime import date, datetime
from enum import StrEnum
from typing import Any

from pydantic import Field

from ..models import Model


class EventType(StrEnum):
    EARNINGS = "earnings"  # scheduled or reported; see ``date_status``
    SEC_FILING = "sec_filing"  # 8-K and other issuer filings; form in ``subtype``
    INSIDER_TRADE = "insider_trade"  # Form 4 open-market purchase / sale
    OWNERSHIP_CHANGE = "ownership_change"  # 13D / 13G
    LATE_FILING = "late_filing"  # NT 10-K / NT 10-Q
    RESTATEMENT = "restatement"
    GOING_CONCERN = "going_concern"
    DELISTING = "delisting"
    DISTRIBUTION = "distribution"  # dividend / fund distribution; ex-date is ``date``
    SPLIT = "split"
    CORPORATE_ACTION = "corporate_action"  # merger, tender offer, ...
    FUND_FILING = "fund_filing"  # prospectus change etc. for held ETFs
    MACRO = "macro"  # FOMC, CPI, jobs, GDP, PCE, Treasury auction
    NEWS = "news"
    STRESS_SIGNAL = "stress_signal"  # credit spreads, short interest, skew
    OPTION_EXPIRY = "option_expiry"
    OTHER = "other"


class EventSeverity(StrEnum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return ["info", "low", "medium", "high", "critical"].index(self.value)


class DateStatus(StrEnum):
    CONFIRMED = "confirmed"
    ESTIMATED = "estimated"
    TENTATIVE = "tentative"
    OCCURRED = "occurred"


class TimeOfDay(StrEnum):
    BMO = "bmo"  # before market open
    AMC = "amc"  # after market close
    INTRADAY = "intraday"
    UNKNOWN = "unknown"


class Licence(StrEnum):
    """What the app may do with the source's content. Nothing is ever redistributed;
    this only controls how much text is stored and shown."""

    PUBLIC_DOMAIN = "public_domain"
    PERSONAL_USE = "personal_use"
    INTERNAL_USE_ONLY = "internal_use_only"
    UNKNOWN = "unknown"


class Event(Model):
    id: str
    dedupe_key: str
    type: EventType
    subtype: str | None = None  # e.g. "8-K:2.02", "form4:S", "SCHEDULE 13D/A", "CPI"
    severity: EventSeverity = EventSeverity.INFO
    symbol: str | None = None  # primary held symbol; None for market-wide events
    symbols: list[str] = Field(default_factory=list)  # every held symbol it applies to
    cik: str | None = None  # 10-digit, zero-padded
    date: date  # exchange-local (America/New_York) calendar date
    time: datetime | None = None  # UTC instant when known
    time_of_day: TimeOfDay = TimeOfDay.UNKNOWN
    date_status: DateStatus = DateStatus.CONFIRMED
    title: str
    summary: str | None = None  # never a copied article body
    url: str | None = None  # canonical page (sec.gov filing index, publisher URL)
    source: str  # provider id, e.g. "sec_edgar", "earnings_yahoo"
    source_ref: str | None = None  # accession number / provider id / feed guid
    licence: Licence = Licence.UNKNOWN
    payload: dict[str, Any] = Field(default_factory=dict)  # typed extras per event type
    first_seen_at: datetime | None = None  # set by the event service on first insert
    updated_at: datetime | None = None
    revision: int = 1  # bumped by the event service on a material change

    @staticmethod
    def id_for(dedupe_key: str) -> str:
        return hashlib.sha1(dedupe_key.encode()).hexdigest()[:16]

    @classmethod
    def build(cls, *, dedupe_key: str, **fields: Any) -> Event:
        """Create an event whose ``id`` is derived from ``dedupe_key``. If ``symbol``
        is given and ``symbols`` is not, ``symbols`` becomes ``[symbol]``."""
        symbol = fields.get("symbol")
        if symbol:
            fields["symbol"] = symbol.upper()
            fields.setdefault("symbols", [symbol.upper()])
        fields["symbols"] = [s.upper() for s in fields.get("symbols", [])]
        return cls(id=cls.id_for(dedupe_key), dedupe_key=dedupe_key, **fields)

    def applies_to(self, symbols: set[str]) -> bool:
        return bool(symbols.intersection(self.symbols)) or (
            self.symbol is not None and self.symbol in symbols
        )

    @property
    def is_market_wide(self) -> bool:
        return self.symbol is None and not self.symbols
