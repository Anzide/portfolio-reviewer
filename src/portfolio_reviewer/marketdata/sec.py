"""SEC EDGAR as a market-data provider: identity, SIC classification and full
fund holdings from N-PORT.

All requests go through the shared ``sec_common.SecClient`` (declared
User-Agent with the user's own contact address, one rate budget for every SEC
host, caching). Without a contact address the provider is not configured and
makes no request.

Identity and classification
    ``company_tickers.json`` maps operating companies, UITs and grantor trusts
    (SPY, GLD) to a CIK; ``company_tickers_mf.json`` maps open-end fund share
    classes (SOXX, SGOV) to a trust CIK and a series. Operating companies get
    a sector from their SIC code (1987 codes, coarse: ``taxonomy="sic"``);
    funds get an asset class from their latest N-PORT (share of
    ``assetCat`` / ``issuerCat``, research section 4). SEC data cannot tell an
    ETF from a mutual fund, so ``quote_type`` stays ``None`` for funds.

N-PORT selection (research section 3.4 and the cross-check corrections)
    * The holdings date is ``repPdDate``; ``repPdEnd`` is the fiscal-year end
      (SGOV: ``repPdEnd`` 2027-02-28, ``repPdDate`` 2026-08-31).
    * Only the last month of each *fiscal* quarter is public, about 60 days
      later, and fiscal quarters differ per fund. No cadence is assumed: the
      newest ``NPORT-P`` is used and its age travels in ``STALE``.
    * A series feed (browse-edgar Atom) also lists ``NPORT-P/A`` amendments and
      carries no report period. The newest original filing decides the period;
      an amendment filed later for that same period replaces it. An amendment
      of an older period is ignored.
    * When the feed has no N-PORT at all, EDGAR full-text search is used; its
      hits are unsorted, so they are sorted here by period and filing date.

N-PORT weights
    ``pctVal`` is a percentage of *net* assets, so a fund with liabilities
    (unsettled purchases, collateral payable) sums above 100 % (SGOV: the
    T-bills alone are 106.1 %). Cash collateral from securities lending that
    the fund reinvested (``securityLending`` ``isCashCollateral = Y``) is left
    out, derivatives are left out of the holdings list (their ``pctVal`` is a
    mark-to-market value, not exposure), and the remaining long positions are
    rescaled to add up to 1. The raw sums stay on ``NportReport`` and in
    ``describe_nport`` so the gross-up is visible.

Holdings without a ticker in the filing get one from OpenFIGI (equity rows
only, largest weights first, within a request budget); unmapped rows keep
their name, CUSIP and ISIN.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import weakref
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal
from xml.etree.ElementTree import Element
from zoneinfo import ZoneInfo

from defusedxml import ElementTree as SafeET
from pydantic import Field

from ..config import Config
from ..i18n import Text, fmt_pct, tr
from ..models import Model
from ..net import Http, HttpError
from ..sec_common import (
    SecClient,
    SecContactMissing,
    SecError,
    SecFiling,
    SecIdentity,
    SecNotFound,
    SecUnavailable,
    document_url,
    normalize_cik,
    parse_date,
)
from ..store.db import Store
from .base import (
    Flag,
    Holding,
    HoldingsSnapshot,
    NotCovered,
    Provenance,
    ProviderError,
    RateLimited,
    SecurityInfo,
)
from .classify import (
    BOND,
    CASH,
    COMMODITY_PREFIX,
    DOMINANT_SHARE,
    EQUITY,
    MULTI_ASSET,
    OTHER,
    REAL_ESTATE,
    TREASURY_BILLS,
)
from .openfigi import OpenFigiMapper, normalize_listed_ticker

log = logging.getLogger(__name__)

NEW_YORK = ZoneInfo("America/New_York")
NPORT_FORM = "NPORT-P"
NPORT_DOCUMENT = "primary_doc.xml"
NPORT_CACHE = "sec.nport"  # parsed reports, keyed by accession (filings are immutable)
ISSUER_CACHE = "sec.fund_issuer"
ISSUER_MAX_AGE = timedelta(days=30)
TRUST_NAME_MAX_AGE = timedelta(days=30)
FEED_COUNTS = (40, 100)  # browse-edgar counts tried in turn (must be in ATOM_COUNTS)
MAX_AMENDMENTS_CHECKED = 4
SERIES_ID = re.compile(r"S\d{9}")

# Holdings older than this many days are flagged STALE (same as the service).
STALE_AFTER_DAYS = 45
# Derivative notional above this share of net assets: the holdings list does
# not describe the fund's exposure, so the snapshot is flagged PARTIAL.
DERIVATIVE_NOTIONAL_PARTIAL = 0.10
# Derivative notional above this share of net assets: the holdings mix says
# nothing about the fund's asset class (leveraged and inverse funds hold bills
# as swap collateral), so no asset class is derived from it.
DERIVATIVE_NOTIONAL_UNCLASSIFIED = 0.50
# A long gross-up above this many percentage points over 100 % gets a note.
GROSS_UP_NOTE_POINTS = 0.5
# Treasuries maturing within this many days of the report date count as bills.
BILL_MAX_DAYS = 397
# OpenFIGI requests per ``get_holdings`` call (keyless: 25/min, 10 ids each).
DEFAULT_MAX_MAP_REQUESTS = 30

# Entity types of registrants that are funds rather than operating companies.
FUND_ENTITY_TYPES = frozenset({"investment", "other"})
# SIC codes of trusts and investment vehicles: an operating-company filer with
# one of these is not a plain common stock (GLD is 6221).
NON_EQUITY_SICS = frozenset({"6221", "6726", "6795", "6792"})
REIT_SIC = "6798"

# Registrant names -> issuer of the daily holdings file (see ``issuers.py``).
ISSUER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("spdr", re.compile(r"\bSPDR\b|\bSELECT\s+SECTOR\b|\bSSGA\b", re.IGNORECASE)),
    ("vaneck", re.compile(r"\bVANECK\b|\bMARKET\s+VECTORS\b", re.IGNORECASE)),
)

GICS_SECTORS = (
    "Energy",
    "Materials",
    "Industrials",
    "Consumer Discretionary",
    "Consumer Staples",
    "Health Care",
    "Financials",
    "Information Technology",
    "Communication Services",
    "Utilities",
    "Real Estate",
)

# SIC code ranges -> GICS-like sector. Checked in order, so narrow ranges come
# before the broad ones they sit in. A judgment table: SIC predates GICS, so
# e.g. Alphabet (7370) lands in Information Technology, not Communication
# Services; ``taxonomy="sic"`` tells the reader which scheme it is.
SIC_SECTOR_RANGES: tuple[tuple[int, int, str], ...] = (
    (1220, 1241, "Energy"),
    (1310, 1389, "Energy"),
    (2900, 2999, "Energy"),
    (1000, 1099, "Materials"),
    (1400, 1499, "Materials"),
    (2830, 2836, "Health Care"),
    (2840, 2844, "Consumer Staples"),
    (2800, 2899, "Materials"),
    (2400, 2499, "Materials"),
    (2600, 2699, "Materials"),
    (3000, 3099, "Materials"),
    (3200, 3399, "Materials"),
    (100, 999, "Consumer Staples"),
    (2000, 2199, "Consumer Staples"),
    (2200, 2399, "Consumer Discretionary"),
    (2500, 2599, "Consumer Discretionary"),
    (2700, 2799, "Communication Services"),
    (3100, 3199, "Consumer Discretionary"),
    (3570, 3579, "Information Technology"),
    (3630, 3639, "Consumer Discretionary"),
    (3651, 3652, "Consumer Discretionary"),
    (3660, 3679, "Information Technology"),
    (3711, 3716, "Consumer Discretionary"),
    (3751, 3751, "Consumer Discretionary"),
    (3812, 3812, "Industrials"),
    (3820, 3829, "Information Technology"),
    (3840, 3851, "Health Care"),
    (3861, 3861, "Information Technology"),
    (3900, 3999, "Consumer Discretionary"),
    (3400, 3899, "Industrials"),
    (1500, 1799, "Industrials"),
    (4950, 4959, "Industrials"),
    (4900, 4999, "Utilities"),
    (4800, 4899, "Communication Services"),
    (4000, 4799, "Industrials"),
    (5122, 5122, "Health Care"),
    (5140, 5149, "Consumer Staples"),
    (5000, 5199, "Industrials"),
    (5400, 5499, "Consumer Staples"),
    (5912, 5912, "Consumer Staples"),
    (5200, 5999, "Consumer Discretionary"),
    (6500, 6553, "Real Estate"),
    (6798, 6798, "Real Estate"),
    (6000, 6799, "Financials"),
    (7370, 7379, "Information Technology"),
    (7800, 7899, "Communication Services"),
    (7300, 7399, "Industrials"),
    (7000, 7299, "Consumer Discretionary"),
    (7500, 7599, "Consumer Discretionary"),
    (7900, 7999, "Consumer Discretionary"),
    (8000, 8099, "Health Care"),
    (8200, 8299, "Consumer Discretionary"),
    (8100, 8199, "Industrials"),
    (8700, 8799, "Industrials"),
)

MESSAGES: dict[str, Text] = {
    "no_long": {
        "en": "The N-PORT filing of {symbol} lists no long holdings.",
        "zh": "{symbol} 的 N-PORT 报告中没有多头持仓。",
    },
    "bad_nport": {
        "en": "The N-PORT filing {accession} could not be read ({detail}).",
        "zh": "无法解析 N-PORT 报告 {accession}（{detail}）。",
    },
    "some_failed": {
        "en": "SEC data could not be read for: {details}",
        "zh": "以下证券的 SEC 数据读取失败：{details}",
    },
    "note.source": {
        "en": "Holdings as of {as_of} ({days} days old) from the SEC N-PORT filing {accession}.",
        "zh": "持仓数据截至 {as_of}（距今 {days} 天），来自 SEC N-PORT 报告 {accession}。",
    },
    "note.gross_up": {
        "en": "The filing's percentages add up to {raw} of net assets because the fund has "
        "liabilities ({liabs} of net assets); weights were rescaled so the long holdings "
        "add up to 100%.",
        "zh": "该报告中的百分比合计为净资产的 {raw}，因为基金有负债（占净资产的 {liabs}）；"
        "已按比例调整，使多头持仓合计为 100%。",
    },
    "note.collateral": {
        "en": "{pct} of net assets is reinvested cash collateral from securities lending; "
        "it is left out of the holdings.",
        "zh": "净资产中有 {pct} 是证券出借所得现金抵押品的再投资，未计入持仓。",
    },
    "note.derivatives": {
        "en": "Derivative positions left out of the holdings list: {count} (notional "
        "{notional} of net assets).",
        "zh": "有 {count} 个衍生品头寸（名义金额占净资产的 {notional}）未列入持仓。",
    },
    "note.derivatives_heavy": {
        "en": "Derivatives are large relative to the fund, so the holdings list does not "
        "show its real exposure.",
        "zh": "衍生品相对基金规模较大，持仓列表不能反映其真实敞口。",
    },
    "note.shorts": {
        "en": "Short positions included with negative weights: {count}.",
        "zh": "有 {count} 个空头头寸，以负权重计入。",
    },
    "note.final": {
        "en": "The fund marked this as its final N-PORT filing.",
        "zh": "基金将此标记为最后一份 N-PORT 报告。",
    },
    "note.unmapped": {
        "en": "Equity holdings without a ticker yet: {count} ({pct} of the fund); they keep "
        "their name and CUSIP.",
        "zh": "有 {count} 个股票持仓（占基金 {pct}）暂无股票代码，保留名称和 CUSIP。",
    },
    "note.map_failed": {
        "en": "Tickers could not be looked up on OpenFIGI: {error}",
        "zh": "无法在 OpenFIGI 查询股票代码：{error}",
    },
}


# -- small helpers ---------------------------------------------------------------


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child(el: Element | None, name: str) -> Element | None:
    if el is None:
        return None
    for c in el:
        if _local(c.tag) == name:
            return c
    return None


def _children(el: Element | None, name: str) -> list[Element]:
    if el is None:
        return []
    return [c for c in el if _local(c.tag) == name]


def _text(el: Element | None, name: str) -> str | None:
    c = _child(el, name)
    if c is None or c.text is None:
        return None
    value = c.text.strip()
    return value or None


def _float(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _clean_id(value: str | None, length: int) -> str | None:
    """Identifier of exactly ``length`` alphanumerics, else ``None`` (``N/A``,
    ``000000000`` and in-house codes are not identifiers)."""
    if not value:
        return None
    text = value.strip().upper()
    if len(text) != length or not text.isalnum() or set(text) == {"0"}:
        return None
    return text


def sic_sector(sic: str | int | None) -> str | None:
    """GICS-like sector for a SIC code, or ``None`` (see ``SIC_SECTOR_RANGES``)."""
    if sic is None:
        return None
    try:
        code = int(str(sic).strip())
    except ValueError:
        return None
    for lo, hi, sector in SIC_SECTOR_RANGES:
        if lo <= code <= hi:
            return sector
    return None


def issuer_from_name(name: str | None) -> str | None:
    """``"spdr"`` / ``"vaneck"`` from a registrant name, else ``None``."""
    if not name:
        return None
    for issuer, pattern in ISSUER_PATTERNS:
        if pattern.search(name):
            return issuer
    return None


# -- N-PORT model and parser -----------------------------------------------------


class NportHolding(Model):
    """One ``invstOrSec`` row, as filed."""

    name: str  # issuer name ("United States of America"), else the title
    title: str | None = None  # issue title ("U.S. Treasury Bills")
    lei: str | None = None
    cusip: str | None = None
    isin: str | None = None
    ticker: str | None = None  # from identifiers/ticker when the filer gave one
    balance: float | None = None
    units: str | None = None  # NS shares, PA principal, NC contracts, ...
    currency: str | None = None
    value_usd: float | None = None
    pct_value: float | None = None  # percent of net assets, as filed
    payoff_profile: str | None = None  # "Long", "Short", "N/A"
    asset_category: str | None = None  # EC, DBT, STIV, DE, ... (assetConditional: its assetCat)
    asset_description: str | None = None
    issuer_category: str | None = None  # CORP, UST, RF, ... (issuerConditional: its issuerCat)
    issuer_description: str | None = None  # e.g. "REIT" for issuerConditional
    country: str | None = None
    restricted: bool | None = None
    maturity: date | None = None
    collateral_value_usd: float | None = None  # reinvested cash collateral in this row
    derivative_kind: str | None = None  # derivCat: FUT, SWP, FWD, OPT, OTH, ...
    notional_usd: float | None = None

    @property
    def is_derivative(self) -> bool:
        return self.derivative_kind is not None or (self.asset_category or "").upper() == "DE"

    @property
    def is_short(self) -> bool:
        return (self.payoff_profile or "").lower() == "short" or (self.pct_value or 0.0) < 0

    @property
    def economic_pct(self) -> float:
        """``pct_value`` without the reinvested-collateral part (never negative;
        the side is in ``is_short``)."""
        pct = abs(self.pct_value or 0.0)
        if self.collateral_value_usd and self.value_usd and abs(self.value_usd) > 0:
            share = min(1.0, abs(self.collateral_value_usd) / abs(self.value_usd))
            pct *= 1.0 - share
        return pct


class NportReport(Model):
    """A parsed N-PORT-P filing plus the sums needed to read its weights."""

    fund_symbol: str | None = None
    cik: str
    accession: str
    form: str
    filing_date: date | None = None
    document_url: str
    registrant_name: str | None = None
    series_id: str | None = None
    series_name: str | None = None
    report_date: date  # repPdDate: the holdings date
    fiscal_year_end: date | None = None  # repPdEnd
    is_final: bool = False
    total_assets: float | None = None
    total_liabilities: float | None = None
    net_assets: float | None = None
    rows: list[NportHolding] = Field(default_factory=list)
    raw_pct_sum: float  # every pctVal added up, percent
    long_pct_sum: float  # long, non-derivative, net of collateral: the denominator
    short_pct_sum: float
    collateral_pct: float
    derivative_count: int
    derivative_notional_usd: float | None = None

    @property
    def long_gross_pct(self) -> float:
        """Long non-derivative ``pctVal`` including collateral rows, percent."""
        return sum(
            abs(r.pct_value or 0.0) for r in self.rows if not r.is_derivative and not r.is_short
        )

    @property
    def derivative_notional_share(self) -> float | None:
        if self.derivative_notional_usd is None or not self.net_assets:
            return None
        return self.derivative_notional_usd / self.net_assets


def parse_nport(
    content: bytes | str,
    *,
    cik: str,
    accession: str,
    form: str = NPORT_FORM,
    filing_date: date | None = None,
    fund_symbol: str | None = None,
    url: str | None = None,
) -> NportReport:
    """Parse an N-PORT ``primary_doc.xml``. Raises ``ValueError`` when the
    document is not an N-PORT or has no ``repPdDate``."""
    try:
        root = SafeET.fromstring(content)
    except SafeET.ParseError as exc:
        raise ValueError(f"not XML: {exc}") from exc
    form_data = _child(root, "formData")
    gen = _child(form_data, "genInfo")
    fund = _child(form_data, "fundInfo")
    if form_data is None or gen is None:
        raise ValueError("no formData/genInfo element")
    report_date = parse_date(_text(gen, "repPdDate"))
    if report_date is None:
        raise ValueError("no repPdDate")

    rows: list[NportHolding] = []
    for el in _children(_child(form_data, "invstOrSecs"), "invstOrSec"):
        rows.append(_parse_row(el))

    net_assets = _float(_text(fund, "netAssets"))
    # pctVal is sometimes missing; it is valUSD over net assets.
    if net_assets:
        rows = [
            r.model_copy(update={"pct_value": r.value_usd / net_assets * 100.0})
            if r.pct_value is None and r.value_usd is not None
            else r
            for r in rows
        ]
    plain = [r for r in rows if not r.is_derivative]
    derivatives = [r for r in rows if r.is_derivative]
    notionals = [r.notional_usd for r in derivatives if r.notional_usd is not None]
    cik10 = normalize_cik(cik)
    return NportReport(
        fund_symbol=fund_symbol.upper() if fund_symbol else None,
        cik=cik10,
        accession=accession,
        form=form,
        filing_date=filing_date,
        document_url=url or document_url(cik10, accession, NPORT_DOCUMENT),
        registrant_name=_text(gen, "regName"),
        series_id=(_text(gen, "seriesId") or "").upper() or None,
        series_name=_text(gen, "seriesName"),
        report_date=report_date,
        fiscal_year_end=parse_date(_text(gen, "repPdEnd")),
        is_final=(_text(gen, "isFinalFiling") or "").upper() == "Y",
        total_assets=_float(_text(fund, "totAssets")),
        total_liabilities=_float(_text(fund, "totLiabs")),
        net_assets=net_assets,
        rows=rows,
        raw_pct_sum=sum(r.pct_value or 0.0 for r in rows),
        long_pct_sum=sum(r.economic_pct for r in plain if not r.is_short),
        short_pct_sum=sum(r.economic_pct for r in plain if r.is_short),
        collateral_pct=sum(abs(r.pct_value or 0.0) - r.economic_pct for r in plain),
        derivative_count=len(derivatives),
        derivative_notional_usd=sum(notionals) if notionals else None,
    )


def _parse_row(el: Element) -> NportHolding:
    identifiers = _child(el, "identifiers")
    isin_el = _child(identifiers, "isin")
    ticker_el = _child(identifiers, "ticker")
    asset_cond = _child(el, "assetConditional")
    issuer_cond = _child(el, "issuerConditional")
    currency_cond = _child(el, "currencyConditional")
    lending = _child(el, "securityLending")

    collateral: float | None = None
    value_usd = _float(_text(el, "valUSD"))
    if (_text(lending, "isCashCollateral") or "").upper() == "Y":
        collateral = abs(value_usd) if value_usd is not None else None
    condition = _child(lending, "cashCollateralCondition")
    if condition is not None and (condition.get("isCashCollateral") or "").upper() == "Y":
        collateral = _float(condition.get("cashCollateralVal"))
        if collateral is None and value_usd is not None:
            collateral = abs(value_usd)

    derivative_kind: str | None = None
    notional: float | None = None
    deriv_info = _child(el, "derivativeInfo")
    if deriv_info is not None and len(deriv_info):
        deriv = deriv_info[0]
        derivative_kind = deriv.get("derivCat") or _local(deriv.tag)
        single = _float(_text(deriv, "notionalAmt"))
        amounts = [
            _float(a.get("amt")) for a in _children(_child(deriv, "notionalAmts"), "notionalAmt")
        ]
        values = [abs(a) for a in amounts if a is not None]
        if single is not None:
            notional = abs(single)
        elif values:
            notional = sum(values)

    name = _text(el, "name")
    title = _text(el, "title")
    if name in (None, "N/A"):
        name = title if title not in (None, "N/A") else None
    cusip = _clean_id(_text(el, "cusip"), 9)
    isin = _clean_id(isin_el.get("value") if isin_el is not None else None, 12)
    restricted = (_text(el, "isRestrictedSec") or "").upper()
    return NportHolding(
        name=name or cusip or isin or "?",
        title=title if title != "N/A" else None,
        lei=_text(el, "lei") if _text(el, "lei") != "N/A" else None,
        cusip=cusip,
        isin=isin,
        ticker=normalize_listed_ticker(ticker_el.get("value") if ticker_el is not None else None),
        balance=_float(_text(el, "balance")),
        units=_text(el, "units"),
        currency=_text(el, "curCd")
        or (currency_cond.get("curCd") if currency_cond is not None else None),
        value_usd=value_usd,
        pct_value=_float(_text(el, "pctVal")),
        payoff_profile=_text(el, "payoffProfile"),
        asset_category=_text(el, "assetCat")
        or (asset_cond.get("assetCat") if asset_cond is not None else None),
        asset_description=asset_cond.get("description") if asset_cond is not None else None,
        issuer_category=_text(el, "issuerCat")
        or (issuer_cond.get("issuerCat") if issuer_cond is not None else None),
        issuer_description=issuer_cond.get("desc") if issuer_cond is not None else None,
        country=_text(el, "invCountry"),
        restricted=True if restricted == "Y" else False if restricted == "N" else None,
        maturity=parse_date(_text(_child(el, "debtSec"), "maturityDt")),
        collateral_value_usd=collateral,
        derivative_kind=derivative_kind,
        notional_usd=notional,
    )


# -- pure conversions ------------------------------------------------------------


def holdings_from_nport(
    report: NportReport,
    *,
    today: date,
    tickers: Mapping[str, str] | None = None,
    stale_after_days: int = STALE_AFTER_DAYS,
    fetched_at: datetime | None = None,
    lang: str = "en",
) -> HoldingsSnapshot:
    """Holdings snapshot from a parsed report (see the module docstring for the
    weight rules). ``tickers`` maps a CUSIP or ISIN to a ticker for rows the
    filing gives none. ``coverage`` is the sum of the long weights (1.0 when
    the filing has long holdings). Flags: ``STALE`` when ``report_date`` is more
    than ``stale_after_days`` before ``today``; ``PARTIAL`` when derivative
    notional exceeds ``DERIVATIVE_NOTIONAL_PARTIAL`` of net assets. Raises
    ``NotCovered`` when the filing has no long holdings."""
    tickers = tickers or {}
    denominator = report.long_pct_sum
    symbol = report.fund_symbol or report.series_id or report.cik
    if denominator <= 0:
        raise NotCovered(tr(MESSAGES["no_long"], lang, symbol=symbol))
    holdings: list[Holding] = []
    for row in report.rows:
        if row.is_derivative:
            continue
        pct = row.economic_pct
        if pct <= 0:
            continue
        weight = pct / denominator * (-1.0 if row.is_short else 1.0)
        ticker = row.ticker
        if ticker is None:
            ticker = tickers.get(row.cusip or "") or tickers.get(row.isin or "")
        holdings.append(
            Holding(
                name=row.name,
                ticker=ticker,
                cusip=row.cusip,
                isin=row.isin,
                lei=row.lei,
                weight=weight,
                maturity=row.maturity,
                asset_category=row.asset_category,
                issuer_category=row.issuer_category,
                country=row.country,
                currency=row.currency,
            )
        )
    holdings.sort(key=lambda h: -h.weight)
    flags: list[Flag] = []
    if (today - report.report_date).days > stale_after_days:
        flags.append(Flag.STALE)
    share = report.derivative_notional_share
    if share is not None and share > DERIVATIVE_NOTIONAL_PARTIAL:
        flags.append(Flag.PARTIAL)
    return HoldingsSnapshot(
        fund_symbol=symbol,
        as_of=report.report_date,
        holdings=holdings,
        coverage=sum(h.weight for h in holdings if h.weight > 0),
        provenance=Provenance(
            source="sec_nport",
            fetched_at=fetched_at or datetime.now(UTC),
            as_of=report.report_date,
            flags=flags,
        ),
    )


def describe_nport(report: NportReport, *, today: date, lang: str = "en") -> list[str]:
    """Plain-language notes on how the report's weights were read."""
    notes = [
        tr(
            MESSAGES["note.source"],
            lang,
            as_of=report.report_date.isoformat(),
            days=(today - report.report_date).days,
            accession=report.accession,
        )
    ]
    gross = report.long_gross_pct
    if gross > 100.0 + GROSS_UP_NOTE_POINTS:
        liabs = (
            report.total_liabilities / report.net_assets
            if report.total_liabilities is not None and report.net_assets
            else None
        )
        notes.append(
            tr(
                MESSAGES["note.gross_up"],
                lang,
                raw=fmt_pct(gross / 100.0),
                liabs=fmt_pct(liabs) if liabs is not None else "?",
            )
        )
    if report.collateral_pct > 0:
        notes.append(
            tr(MESSAGES["note.collateral"], lang, pct=fmt_pct(report.collateral_pct / 100.0, 2))
        )
    if report.derivative_count:
        share = report.derivative_notional_share
        notes.append(
            tr(
                MESSAGES["note.derivatives"],
                lang,
                count=report.derivative_count,
                notional=fmt_pct(share, 2) if share is not None else "?",
            )
        )
        if share is not None and share > DERIVATIVE_NOTIONAL_PARTIAL:
            notes.append(tr(MESSAGES["note.derivatives_heavy"], lang))
    shorts = sum(1 for r in report.rows if r.is_short and not r.is_derivative)
    if shorts:
        notes.append(tr(MESSAGES["note.shorts"], lang, count=shorts))
    if report.is_final:
        notes.append(tr(MESSAGES["note.final"], lang))
    return notes


AssetBucket = Literal[
    "equity", "bond", "treasury_bills", "cash", "commodity", "real_estate", "fund", "other"
]


def _row_bucket(row: NportHolding, report_date: date) -> AssetBucket:
    asset = (row.asset_category or "").upper()
    issuer = (row.issuer_category or "").upper()
    if issuer == "RF" and asset not in ("STIV", "DBT"):
        return "fund"  # shares of another registered fund: its class is unknown here
    if asset in ("EC", "EP"):
        return "equity"
    if asset == "COMM":
        return "commodity"
    if asset == "RE":
        return "real_estate"
    if issuer == "UST" and asset in ("STIV", "DBT"):
        if asset == "STIV":
            return "treasury_bills"
        if row.maturity is not None and (row.maturity - report_date).days <= BILL_MAX_DAYS:
            return "treasury_bills"
        return "bond"
    if issuer == "RF" or asset == "STIV":
        return "cash"
    if asset in ("DBT", "LON", "SN") or asset.startswith("ABS"):
        return "bond"
    return "other"


_BUCKET_CLASS: dict[str, str] = {
    "equity": EQUITY,
    "bond": BOND,
    "treasury_bills": TREASURY_BILLS,
    "cash": CASH,
    "commodity": COMMODITY_PREFIX + "broad",
    "real_estate": REAL_ESTATE,
    "other": OTHER,
}


def nport_asset_mix(report: NportReport) -> dict[str, float]:
    """Share of the long, non-derivative, non-collateral holdings per bucket
    (``equity``, ``bond``, ``treasury_bills``, ``cash``, ``commodity``,
    ``real_estate``, ``fund`` = shares of other registered funds, ``other``)."""
    shares: dict[str, float] = defaultdict(float)
    for row in report.rows:
        if row.is_derivative or row.is_short:
            continue
        pct = row.economic_pct
        if pct > 0:
            shares[_row_bucket(row, report.report_date)] += pct
    total = sum(shares.values())
    if total <= 0:
        return {}
    return {k: v / total for k, v in sorted(shares.items())}


def nport_asset_class(report: NportReport) -> str | None:
    """Asset class of a fund from its holdings mix: the bucket holding at least
    ``DOMINANT_SHARE`` of the fund, else ``multi_asset``. ``None`` when the
    fund mostly holds other funds (their class is unknown here), holds
    nothing, or carries derivatives whose notional exceeds
    ``DERIVATIVE_NOTIONAL_UNCLASSIFIED`` of net assets (a leveraged or inverse
    fund's bills are collateral, not its exposure)."""
    share = report.derivative_notional_share
    if share is not None and share > DERIVATIVE_NOTIONAL_UNCLASSIFIED:
        return None
    mix = nport_asset_mix(report)
    if not mix:
        return None
    best, share = max(mix.items(), key=lambda kv: kv[1])
    if best == "fund":
        return None
    if share >= DOMINANT_SHARE:
        return _BUCKET_CLASS[best]
    return MULTI_ASSET


# -- shared client -----------------------------------------------------------------

_CLIENTS: weakref.WeakKeyDictionary[Http, dict[tuple[str, str], SecClient]] = (
    weakref.WeakKeyDictionary()
)
_CLIENTS_LOCK = threading.Lock()


def shared_sec_client(config: Config, http: Http, store: Store | None = None) -> SecClient:
    """One ``SecClient`` per ``Http`` and contact address, so every market-data
    provider built for that client shares one SEC rate budget and cache."""
    email = (config.general.contact_email or "").strip()
    lang = config.general.language
    with _CLIENTS_LOCK:
        per_http = _CLIENTS.setdefault(http, {})
        client = per_http.get((email, lang))
        if client is None or (store is not None and client.store is None):
            client = SecClient(http, store, email, lang=lang)
            per_http[(email, lang)] = client
        return client


class FundIssuerResolver:
    """Which issuer runs a fund (``"spdr"``, ``"vaneck"`` or ``None``), from the
    SEC registrant name: the company name for UITs (``SPDR S&P 500 ETF
    TRUST``), the trust name for a series (``SELECT SECTOR SPDR TRUST``).
    Lets an issuer-file provider ask the issuer only for its own funds, so the
    user's other tickers are never sent there."""

    def __init__(self, client: SecClient):
        self.client = client

    @property
    def configured(self) -> bool:
        return self.client.configured

    def issuer(self, symbol: str) -> str | None:
        identity = self.client.lookup(symbol)
        if identity is None:
            return None
        if identity.kind == "company":
            return issuer_from_name(identity.name)
        cached = self.client.cache_get(ISSUER_CACHE, identity.cik, ISSUER_MAX_AGE)
        if cached is not None:
            return cached.get("issuer")
        subs = self.client.submissions(identity.cik, max_age=TRUST_NAME_MAX_AGE)
        issuer = issuer_from_name(subs.name)
        self.client.cache_put(ISSUER_CACHE, identity.cik, {"issuer": issuer, "name": subs.name})
        return issuer


# -- the provider ------------------------------------------------------------------


class SecProvider:
    """Classification (identity, SIC sector, N-PORT asset class) and full fund
    holdings from N-PORT."""

    name = "sec"
    requires = "contact_email"
    # Last-resort classification (coarse SIC sectors); holdings after the daily
    # issuer files and the keyed Alpha Vantage list, before Yahoo's top 10.
    capability_rank: Mapping[str, int] = {"classification": 80, "holdings": 60}
    # N-PORT appears at most monthly: look for a new filing weekly.
    cache_ttl: Mapping[str, timedelta] = {
        "holdings": timedelta(days=7),
        "classification": timedelta(days=30),
    }

    def __init__(
        self,
        client: SecClient,
        *,
        mapper: OpenFigiMapper | None = None,
        max_map_requests: int = DEFAULT_MAX_MAP_REQUESTS,
        stale_after_days: int = STALE_AFTER_DAYS,
        lang: str = "en",
        clock: Callable[[], datetime] = _utc_now,
    ):
        self.client = client
        self.mapper = mapper
        self.max_map_requests = max_map_requests
        self.stale_after_days = stale_after_days
        self.lang = lang
        self._clock = clock
        self._notes: dict[str, list[str]] = {}

    @classmethod
    def from_config(cls, config: Config, http: Http, store: Store | None = None) -> SecProvider:
        return cls(
            shared_sec_client(config, http, store),
            mapper=OpenFigiMapper.from_config(config, http, store),
            lang=config.general.language,
        )

    def is_configured(self) -> bool:
        return self.client.configured

    def _today(self) -> date:
        return self._clock().astimezone(NEW_YORK).date()

    # -- classification ----------------------------------------------------

    def get_security_info(self, symbols: Sequence[str]) -> Mapping[str, SecurityInfo]:
        self.client.require_contact()
        out: dict[str, SecurityInfo] = {}
        errors: list[str] = []
        for symbol in symbols:
            sym = symbol.strip().upper()
            if not sym:
                continue
            try:
                info = self._security_info(sym)
            except SecContactMissing:
                raise
            except NotCovered:
                continue
            except RateLimited as exc:
                exc.partial = dict(out)  # type: ignore[attr-defined]
                raise
            except (ProviderError, HttpError) as exc:
                log.warning("SEC classification for %s failed: %s", sym, exc)
                errors.append(f"{sym}: {exc}")
                continue
            if info is not None:
                out[sym] = info
        if errors:
            failure = ProviderError(
                tr(MESSAGES["some_failed"], self.lang, details="; ".join(errors))
            )
            failure.partial = dict(out)  # type: ignore[attr-defined]
            raise failure
        return out

    def _security_info(self, sym: str) -> SecurityInfo | None:
        identity = self.client.lookup(sym)
        if identity is None:
            return None
        provenance = Provenance(source=self.name, fetched_at=self._clock())
        if identity.kind == "fund_series":
            report = self._report_for_classification(identity)
            return SecurityInfo(
                symbol=sym,
                name=report.series_name if report else None,
                asset_class=nport_asset_class(report) if report else None,
                fund_family=report.registrant_name if report else None,
                cik=identity.cik,
                sec_series_id=identity.series_id,
                provenance=provenance,
            )
        subs = self.client.submissions(identity.cik)
        exchange = None
        if sym in subs.tickers and len(subs.exchanges) == len(subs.tickers):
            exchange = subs.exchanges[subs.tickers.index(sym)]
        is_fund = (subs.entity_type or "").lower() in FUND_ENTITY_TYPES or any(
            f.base_form == NPORT_FORM for f in subs.filings
        )
        if is_fund:
            report = self._report_for_classification(identity)
            return SecurityInfo(
                symbol=sym,
                name=subs.name or identity.name,
                asset_class=nport_asset_class(report) if report else None,
                exchange=exchange,
                cik=identity.cik,
                sec_series_id=report.series_id if report else None,
                provenance=provenance,
            )
        sic = (subs.sic or "").strip() or None
        # A trust's SIC (GLD: 6221 commodity brokers) says nothing about what it
        # holds, so it gets no sector.
        sector = None if sic in NON_EQUITY_SICS else sic_sector(sic)
        quote_type: str | None = None
        asset_class: str | None = None
        if (subs.entity_type or "").lower() == "operating" and sic not in NON_EQUITY_SICS:
            quote_type = "EQUITY"
            asset_class = REAL_ESTATE if sic == REIT_SIC else EQUITY
        return SecurityInfo(
            symbol=sym,
            name=subs.name or identity.name,
            quote_type=quote_type,
            asset_class=asset_class,
            sector=sector,
            industry=subs.sic_description if sector else None,
            taxonomy="sic" if sector else None,
            exchange=exchange,
            cik=identity.cik,
            provenance=provenance,
        )

    def _report_for_classification(self, identity: SecIdentity) -> NportReport | None:
        """The fund's latest N-PORT, or ``None`` if it cannot be read. Only the
        asset class depends on it; the rest of the record stands without it."""
        try:
            return self._latest_report(identity)
        except NotCovered:
            return None
        except SecContactMissing:
            raise
        except SecError as exc:
            log.info("No N-PORT asset mix for %s: %s", identity.symbol, exc)
            return None

    # -- holdings ----------------------------------------------------------

    def get_holdings(self, fund_symbol: str) -> HoldingsSnapshot | None:
        """Full holdings from the latest N-PORT, or ``None`` when the symbol is not
        a fund that files N-PORT (operating companies, grantor trusts such as
        GLD)."""
        self.client.require_contact()
        sym = fund_symbol.strip().upper()
        report = self.nport_report(sym)
        if report is None:
            return None
        today = self._today()
        tickers, map_notes = self._map_tickers(report)
        snapshot = holdings_from_nport(
            report,
            today=today,
            tickers=tickers,
            stale_after_days=self.stale_after_days,
            fetched_at=self._clock(),
            lang=self.lang,
        )
        self._notes[sym] = describe_nport(report, today=today, lang=self.lang) + map_notes
        return snapshot

    def holdings_notes(self, fund_symbol: str) -> list[str]:
        """Notes from the last ``get_holdings`` of this fund in this process: the
        filing used, the gross-up, collateral and derivatives left out, holdings
        without a ticker. Empty if it has not been fetched."""
        return list(self._notes.get(fund_symbol.strip().upper(), []))

    def nport_report(self, fund_symbol: str) -> NportReport | None:
        """The latest N-PORT of a fund (parsed, cached per filing), or ``None``."""
        self.client.require_contact()
        sym = fund_symbol.strip().upper()
        identity = self.client.lookup(sym)
        if identity is None:
            return None
        try:
            report = self._latest_report(identity)
        except SecNotFound:
            return None
        return report.model_copy(update={"fund_symbol": sym}) if report else None

    def _latest_report(self, identity: SecIdentity) -> NportReport | None:
        if identity.kind == "company":
            subs = self.client.submissions(identity.cik)
            nport = [f for f in subs.filings if f.base_form == NPORT_FORM]
            if not nport:
                return None
            # The submissions API carries the report period: newest period wins,
            # then the latest filing for it (an amendment replaces the original).
            best = max(nport, key=lambda f: (f.report_date or date.min, f.filing_date))
            return self._load(best, identity)
        if not identity.series_id or not SERIES_ID.fullmatch(identity.series_id):
            # The fund map gave no usable series: there is no feed to read.
            log.info("No usable series id for %s: %r", identity.symbol, identity.series_id)
            return None
        filings: list[SecFiling] = []
        for count in FEED_COUNTS:
            feed = self.client.series_filings(identity.series_id, count=count)
            filings = [f for f in feed if f.base_form == NPORT_FORM]
            # Only an original filing fixes the period; a page holding nothing
            # but amendments (perhaps of old periods) asks for a longer feed.
            if any(not f.is_amendment for f in filings) or len(feed) < count:
                break
        if filings:
            return self._pick_from_feed(filings, identity)
        return self._from_full_text_search(identity)

    def _pick_from_feed(
        self, filings: Sequence[SecFiling], identity: SecIdentity
    ) -> NportReport | None:
        """The feed has no report period: the newest original filing decides it;
        a later amendment of that same period replaces it."""
        originals = [f for f in filings if not f.is_amendment]
        amendments = sorted(
            (f for f in filings if f.is_amendment), key=lambda f: f.filing_date, reverse=True
        )
        if originals:
            newest = max(originals, key=lambda f: f.filing_date)
            report = self._load(newest, identity)
            if report is None:
                return None
            for amendment in amendments[:MAX_AMENDMENTS_CHECKED]:
                if amendment.filing_date < newest.filing_date:
                    break
                amended = self._load(amendment, identity)
                if amended is not None and amended.report_date >= report.report_date:
                    return amended
            return report
        loaded = [self._load(f, identity) for f in amendments[:MAX_AMENDMENTS_CHECKED]]
        candidates = [r for r in loaded if r is not None]
        if not candidates:
            return None
        return max(candidates, key=lambda r: (r.report_date, r.filing_date or date.min))

    def _from_full_text_search(self, identity: SecIdentity) -> NportReport | None:
        if not identity.series_id:
            return None
        hits, _ = self.client.full_text_search(f'"{identity.series_id}"', forms=[NPORT_FORM])
        candidates = {h.accession: h for h in hits if (h.form or NPORT_FORM).startswith("NPORT")}
        if not candidates:
            return None
        # EFTS hits come back unsorted.
        best = max(
            candidates.values(),
            key=lambda h: (h.period_ending or date.min, h.file_date or date.min),
        )
        filing = SecFiling(
            cik=identity.cik,
            accession=best.accession,
            form=best.form or NPORT_FORM,
            filing_date=best.file_date or best.period_ending or date.min,
            report_date=best.period_ending,
            primary_document=best.file_name or NPORT_DOCUMENT,
        )
        return self._load(filing, identity)

    def _load(self, filing: SecFiling, identity: SecIdentity) -> NportReport | None:
        """Parsed report for one filing (cached forever by accession). ``None``
        when it belongs to another series than the one asked for."""
        cached = self.client.cache_get(NPORT_CACHE, filing.accession)
        if cached is not None:
            report = NportReport.model_validate(cached)
        else:
            name = filing.raw_primary_document
            if not name.lower().endswith(".xml"):
                name = NPORT_DOCUMENT
            content = self.client.document(filing.cik, filing.accession, name)
            try:
                report = parse_nport(
                    content,
                    cik=filing.cik,
                    accession=filing.accession,
                    form=filing.form,
                    filing_date=filing.filing_date,
                    url=document_url(filing.cik, filing.accession, name),
                )
            except ValueError as exc:
                raise SecUnavailable(
                    tr(
                        MESSAGES["bad_nport"],
                        self.lang,
                        accession=filing.accession,
                        detail=str(exc),
                    ),
                    retryable=False,
                ) from exc
            self.client.cache_put(NPORT_CACHE, filing.accession, report.model_dump(mode="json"))
        if identity.series_id and report.series_id and report.series_id != identity.series_id:
            log.warning(
                "N-PORT %s is for series %s, not %s; skipped",
                filing.accession,
                report.series_id,
                identity.series_id,
            )
            return None
        return report

    def _map_tickers(self, report: NportReport) -> tuple[dict[str, str], list[str]]:
        """CUSIP/ISIN -> ticker for equity rows without one, largest first."""
        wanted = sorted(
            (
                r
                for r in report.rows
                if not r.is_derivative
                and r.ticker is None
                and (r.cusip or r.isin)
                and (r.asset_category or "").upper() in ("EC", "EP")
                and (r.issuer_category or "").upper() != "RF"
                and r.economic_pct > 0
            ),
            key=lambda r: -r.economic_pct,
        )
        if not wanted:
            return {}, []
        notes: list[str] = []
        found: dict[str, str] = {}
        if self.mapper is not None:
            ids = [("ID_CUSIP", r.cusip) if r.cusip else ("ID_ISIN", r.isin) for r in wanted]
            answers: Mapping[tuple[str, str], Any] = {}
            try:
                answers = self.mapper.map_ids(
                    [(t, v) for t, v in ids if v], max_requests=self.max_map_requests
                )
            except ProviderError as exc:
                answers = getattr(exc, "partial", None) or {}
                notes.append(tr(MESSAGES["note.map_failed"], self.lang, error=str(exc)))
                log.warning("OpenFIGI mapping for %s failed: %s", report.accession, exc)
            for (_, value), match in answers.items():
                ticker = match.listed_ticker if match is not None else None
                if ticker:
                    found[value] = ticker
        missing = [r for r in wanted if (r.cusip or r.isin) not in found]
        if missing and report.long_pct_sum > 0:
            pct = sum(r.economic_pct for r in missing) / report.long_pct_sum
            notes.append(
                tr(MESSAGES["note.unmapped"], self.lang, count=len(missing), pct=fmt_pct(pct))
            )
        return found, notes


__all__ = [
    "FundIssuerResolver",
    "NportHolding",
    "NportReport",
    "SecProvider",
    "describe_nport",
    "holdings_from_nport",
    "issuer_from_name",
    "nport_asset_class",
    "nport_asset_mix",
    "parse_nport",
    "shared_sec_client",
    "sic_sector",
]
