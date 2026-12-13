"""Daily fund holdings files published by the fund issuers (SPDR, VanEck).

These files are a day old instead of the two to five months of N-PORT, and
they carry tickers, so they win over N-PORT when they exist (research
``market-data.md`` section 3.6 and gap 5: SPY's N-PORT put NVIDIA at 8.38 %
while the daily file said 4.99 %).

Which funds are asked. A provider asks its issuer only about that issuer's own
funds, so the user's other tickers are never sent to State Street or VanEck.
The issuer of a fund comes from its SEC registrant name
(``sec.FundIssuerResolver``), which is why these providers need the SEC
contact address like ``SecProvider`` does.

SPDR (State Street)
    ``holdings-daily-us-en-{symbol}.xlsx`` on ssga.com. Rows 1-3 are metadata
    (``Fund Name:``, ``Ticker Symbol:``, ``Holdings:`` / ``As of 10-Dec-2026``),
    then a header row with the cells ``Name, Ticker, Identifier, SEDOL, Weight,
    Sector, Shares Held, Local Currency``. Header cells are matched loosely
    (older files said ``Identifier(CUSIP)`` and ``Weight(%)``). ``Weight`` is
    in percent. The holdings end at the first row whose weight is not a number;
    disclaimer paragraphs follow. Non-ticker lines (CVRs such as ``2602335D``,
    the cash line ``-``) keep their name and identifier without a ticker.
    Funds that hold no securities (SPDR Gold Trust) have no file (HTTP 404).

VanEck
    ``/us/en/investments/{fund-slug}/downloads/holdings/`` on vaneck.com, which
    first redirects to set a cookie (``net.Http`` keeps cookies and follows
    redirects). The sheet starts with ``Daily Holdings (%)  12/10/2026`` (the
    sheet is named ``SMH_asof_20261210``), then a header row ``Number, Ticker,
    Holding Name, Identifier (FIGI), Shares, Asset Class, Market Value (US$),
    Notional Value, % of Net Assets``; numbers are text such as ``15.66%``.
    The URL needs a per-fund slug: ``VANECK_SLUGS`` holds the ones checked
    against the live site, others are derived from the fund's SEC series name
    (``VanEck Semiconductor ETF`` + ``SMH`` -> ``semiconductor-etf-smh``), the
    pattern of the checked slugs. A derived slug that answers 404 is logged and
    leaves the fund to the next provider (N-PORT); no other slug is guessed. A
    fund without an N-PORT series name (a grantor trust) is not covered.

Weights are fractions of net assets as the issuer prints them (not rescaled);
``coverage`` is their sum. A file older than ``stale_after_days`` is flagged
``STALE``; one whose weights cover less than ``PARTIAL_BELOW`` is ``PARTIAL``.
"""

from __future__ import annotations

import io
import logging
import re
import zipfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Any, Protocol
from zoneinfo import ZoneInfo

import openpyxl

from ..config import Config
from ..i18n import Text, tr
from ..net import HostPaused, HostPolicy, Http, HttpError
from ..store.db import Store
from .base import (
    Flag,
    Holding,
    HoldingsSnapshot,
    NotCovered,
    Provenance,
    ProviderError,
    RateLimited,
)
from .openfigi import normalize_listed_ticker
from .sec import FundIssuerResolver, SecProvider, shared_sec_client

log = logging.getLogger(__name__)

NEW_YORK = ZoneInfo("America/New_York")

SSGA_HOST = "www.ssga.com"
SSGA_URL = (
    "https://www.ssga.com/us/en/intermediary/library-content/products/fund-data/etfs/us/"
    "holdings-daily-us-en-{symbol}.xlsx"
)
VANECK_HOST = "www.vaneck.com"
VANECK_URL = "https://www.vaneck.com/us/en/investments/{slug}/downloads/holdings/"

# Slugs checked against the live site (research section 3.6).
VANECK_SLUGS: dict[str, str] = {"SMH": "semiconductor-etf-smh"}

ISSUER_POLICY = HostPolicy(
    min_interval_s=1.0,
    timeout_s=30.0,
    max_retries=1,
    breaker_threshold=3,
    breaker_cooldown_s=3600.0,
)

# A daily file older than this many days is flagged STALE.
STALE_AFTER_DAYS = 7
# Weights adding up to less than this are flagged PARTIAL.
PARTIAL_BELOW = 0.9
# Rows scanned for the header and the as-of date before giving up.
HEADER_SCAN_ROWS = 30
# Larger downloads are refused (the SPY file is 54 KB).
MAX_FILE_BYTES = 20_000_000
_ZIP_MAGIC = b"PK\x03\x04"

_MONTHS = {
    m: i
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
    )
}
_SSGA_DATE = re.compile(r"as\s+of\s+(\d{1,2})-([a-z]{3})-(\d{4})", re.IGNORECASE)
_US_DATE = re.compile(r"(\d{1,2})/(\d{1,2})/(\d{4})")
_SHEET_DATE = re.compile(r"asof_?(\d{4})(\d{2})(\d{2})", re.IGNORECASE)
_NUMBER = re.compile(r"^[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?$")

MESSAGES: dict[str, Text] = {
    "not_spreadsheet": {
        "en": "{issuer} did not return a holdings spreadsheet for {symbol} ({url}).",
        "zh": "{issuer} 没有返回 {symbol} 的持仓表格（{url}）。",
    },
    "too_large": {
        "en": "The {issuer} holdings file for {symbol} is larger than {limit} MB; not read.",
        "zh": "{issuer} 的 {symbol} 持仓文件超过 {limit} MB，未读取。",
    },
    "bad_file": {
        "en": "The {issuer} holdings file for {symbol} could not be read ({detail}).",
        "zh": "无法解析 {issuer} 的 {symbol} 持仓文件（{detail}）。",
    },
    "wrong_fund": {
        "en": "The {issuer} holdings file asked for {symbol} is for {other}.",
        "zh": "请求 {symbol} 得到的 {issuer} 持仓文件属于 {other}。",
    },
    "failed": {
        "en": "{issuer} holdings for {symbol} could not be fetched: {error}",
        "zh": "无法获取 {issuer} 的 {symbol} 持仓：{error}",
    },
    "no_slug": {
        "en": "No VanEck page is known for {symbol} and its SEC series name is unknown.",
        "zh": "未知 {symbol} 的 VanEck 页面地址，且查不到其 SEC 基金系列名称。",
    },
}


class IssuerResolver(Protocol):
    """Which issuer runs a fund (``sec.FundIssuerResolver`` in the app)."""

    @property
    def configured(self) -> bool: ...

    def issuer(self, symbol: str) -> str | None: ...


def _utc_now() -> datetime:
    return datetime.now(UTC)


# -- cell helpers ------------------------------------------------------------------


def _norm(cell: Any) -> str:
    """Header cell -> lower-case letters and digits only (``% of Net Assets`` ->
    ``ofnetassets``)."""
    return re.sub(r"[^a-z0-9]", "", str(cell or "").lower())


def _cell_text(cell: Any) -> str | None:
    if cell is None:
        return None
    text = str(cell).strip()
    if not text or text in {"-", "--", "N/A", "n/a"}:
        return None
    return text


def _number(cell: Any) -> float | None:
    """``8.18074``, ``"0.008919"``, ``"15.66%"``, ``"$1,234.50"`` -> float;
    ``" -- "``, text and non-finite values -> ``None``."""
    if isinstance(cell, bool):
        return None
    if isinstance(cell, int | float):
        value = float(cell)
    else:
        text = str(cell or "").strip().replace(",", "").replace("$", "").rstrip("%").strip()
        if not _NUMBER.match(text):
            return None
        value = float(text)
    return value if value == value and abs(value) != float("inf") else None


def _cusip(cell: Any) -> str | None:
    text = (_cell_text(cell) or "").upper()
    if len(text) != 9 or not text.isalnum() or set(text) == {"0"}:
        return None
    return text


# What openpyxl raises for a damaged file: a bad zip, a missing part, or XML
# that does not parse (``ParseError`` is a ``SyntaxError``). In read-only
# mode the sheet XML is parsed lazily, so reading the rows can raise too.
_XLSX_ERRORS = (
    zipfile.BadZipFile,
    KeyError,
    OSError,
    ValueError,
    SyntaxError,
    TypeError,
    AttributeError,
    IndexError,
)


def _read_rows(content: bytes) -> tuple[str, list[tuple[Any, ...]]]:
    """(sheet title, rows) of the first worksheet. Raises ``ValueError``."""
    try:
        book = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    except _XLSX_ERRORS as exc:
        raise ValueError(f"not an xlsx workbook: {type(exc).__name__}") from exc
    try:
        if not book.worksheets:
            raise ValueError("the workbook has no sheets")
        sheet = book.worksheets[0]
        try:
            return sheet.title, [tuple(row) for row in sheet.iter_rows(values_only=True)]
        except _XLSX_ERRORS as exc:
            raise ValueError(f"not an xlsx workbook: {type(exc).__name__}") from exc
    finally:
        book.close()


def _find_header(
    rows: Sequence[tuple[Any, ...]], fields: Mapping[str, Callable[[str], bool]], required: set[str]
) -> tuple[int, dict[str, int]]:
    for i, row in enumerate(rows[:HEADER_SCAN_ROWS]):
        found: dict[str, int] = {}
        for j, cell in enumerate(row):
            key = _norm(cell)
            if not key:
                continue
            for field, matches in fields.items():
                if field not in found and matches(key):
                    found[field] = j
                    break
        if required <= found.keys():
            return i, found
    raise ValueError(f"no header row with {', '.join(sorted(required))}")


def _get(row: tuple[Any, ...], index: int | None) -> Any:
    if index is None or index >= len(row):
        return None
    return row[index]


def _snapshot(
    source: str,
    symbol: str,
    as_of: date,
    holdings: list[Holding],
    *,
    today: date,
    fetched_at: datetime,
    stale_after_days: int,
) -> HoldingsSnapshot:
    holdings.sort(key=lambda h: -h.weight)
    coverage = sum(h.weight for h in holdings if h.weight > 0)
    flags: list[Flag] = []
    if (today - as_of).days > stale_after_days:
        flags.append(Flag.STALE)
    if coverage < PARTIAL_BELOW:
        flags.append(Flag.PARTIAL)
    return HoldingsSnapshot(
        fund_symbol=symbol,
        as_of=as_of,
        holdings=holdings,
        coverage=coverage,
        provenance=Provenance(source=source, fetched_at=fetched_at, as_of=as_of, flags=flags),
    )


# -- parsers -------------------------------------------------------------------------

_SPDR_FIELDS: dict[str, Callable[[str], bool]] = {
    "name": lambda k: k == "name",
    "ticker": lambda k: k == "ticker",
    "identifier": lambda k: k.startswith("identifier") or k == "cusip",
    "weight": lambda k: k.startswith("weight"),
    "sector": lambda k: k == "sector",
    "currency": lambda k: k in ("localcurrency", "currency"),
}


def _ssga_date(rows: Iterable[tuple[Any, ...]]) -> date | None:
    for row in rows:
        for cell in row:
            if isinstance(cell, datetime):
                return cell.date()
            match = _SSGA_DATE.search(str(cell or ""))
            if match:
                month = _MONTHS.get(match.group(2).lower())
                if month is None:
                    continue
                try:
                    return date(int(match.group(3)), month, int(match.group(1)))
                except ValueError:
                    continue
    return None


def parse_spdr_holdings(
    content: bytes,
    symbol: str,
    *,
    today: date,
    fetched_at: datetime,
    stale_after_days: int = STALE_AFTER_DAYS,
    source: str = "spdr",
) -> HoldingsSnapshot:
    """Parse an SSGA daily holdings xlsx. Raises ``ValueError`` when the file is
    not one (no header, no as-of date, another fund's file, no holdings)."""
    sym = symbol.strip().upper()
    _, rows = _read_rows(content)
    header_at, cols = _find_header(rows, _SPDR_FIELDS, {"name", "ticker", "weight"})
    meta = rows[:header_at]
    for row in meta:
        if _norm(_get(row, 0)) == "tickersymbol":
            stated = (_cell_text(_get(row, 1)) or "").upper()
            if stated and stated != sym:
                raise _WrongFund(stated)
    as_of = _ssga_date(meta)
    if as_of is None:
        raise ValueError("no 'As of' date above the header")
    holdings: list[Holding] = []
    for row in rows[header_at + 1 :]:
        weight = _number(_get(row, cols["weight"]))
        if weight is None:
            break  # disclaimer rows follow the holdings
        raw_ticker = _cell_text(_get(row, cols["ticker"]))
        cusip = _cusip(_get(row, cols.get("identifier")))
        name = _cell_text(_get(row, cols["name"])) or raw_ticker or cusip or "?"
        holdings.append(
            Holding(
                name=name,
                ticker=normalize_listed_ticker(raw_ticker),
                cusip=cusip,
                weight=weight / 100.0,
                sector=_cell_text(_get(row, cols.get("sector"))),
                currency=(_cell_text(_get(row, cols.get("currency"))) or "").upper() or None,
            )
        )
    if not holdings:
        raise ValueError("no holding rows under the header")
    return _snapshot(
        source,
        sym,
        as_of,
        holdings,
        today=today,
        fetched_at=fetched_at,
        stale_after_days=stale_after_days,
    )


_VANECK_FIELDS: dict[str, Callable[[str], bool]] = {
    "ticker": lambda k: k == "ticker",
    "name": lambda k: k in ("holdingname", "name"),
    "asset_class": lambda k: k == "assetclass",
    "weight": lambda k: k.startswith("ofnetassets") or k == "weight",
}


def _vaneck_date(title: str, rows: Iterable[tuple[Any, ...]]) -> date | None:
    for row in rows:
        for cell in row:
            if isinstance(cell, datetime):
                return cell.date()
            match = _US_DATE.search(str(cell or ""))
            if match:
                try:
                    return date(int(match.group(3)), int(match.group(1)), int(match.group(2)))
                except ValueError:
                    continue
    match = _SHEET_DATE.search(title)
    if match:
        try:
            return date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        except ValueError:
            return None
    return None


def parse_vaneck_holdings(
    content: bytes,
    symbol: str,
    *,
    today: date,
    fetched_at: datetime,
    stale_after_days: int = STALE_AFTER_DAYS,
    source: str = "vaneck",
) -> HoldingsSnapshot:
    """Parse a VanEck daily holdings xlsx. Raises ``ValueError`` when the file is
    not one."""
    sym = symbol.strip().upper()
    title, rows = _read_rows(content)
    header_at, cols = _find_header(rows, _VANECK_FIELDS, {"ticker", "name", "weight"})
    sheet_fund = title.split("_", 1)[0].strip().upper() if "_asof" in title.lower() else ""
    if sheet_fund and sheet_fund != sym:
        raise _WrongFund(sheet_fund)
    as_of = _vaneck_date(title, rows[:header_at])
    if as_of is None:
        raise ValueError("no holdings date in the title row or the sheet name")
    holdings: list[Holding] = []
    for row in rows[header_at + 1 :]:
        weight = _number(_get(row, cols["weight"]))
        if weight is None:
            break  # a disclaimer line follows the holdings
        raw_ticker = _cell_text(_get(row, cols["ticker"]))
        asset_class = _cell_text(_get(row, cols.get("asset_class")))
        name = _cell_text(_get(row, cols["name"])) or raw_ticker or asset_class or "?"
        holdings.append(
            Holding(
                name=name,
                ticker=normalize_listed_ticker(raw_ticker),
                weight=weight / 100.0,
                asset_category=asset_class,
            )
        )
    if not holdings:
        raise ValueError("no holding rows under the header")
    return _snapshot(
        source,
        sym,
        as_of,
        holdings,
        today=today,
        fetched_at=fetched_at,
        stale_after_days=stale_after_days,
    )


def vaneck_slug(symbol: str, series_name: str) -> str | None:
    """Derived page slug: ``("SMH", "VanEck Semiconductor ETF")`` ->
    ``"semiconductor-etf-smh"``. ``None`` when the name leaves nothing."""
    name = re.sub(r"^\s*(vaneck(\s+vectors)?|market\s+vectors)\b", "", series_name, flags=re.I)
    words = re.sub(r"[^a-z0-9]+", "-", name.lower().replace("&", " and ")).strip("-")
    if not words:
        return None
    return f"{words}-{symbol.strip().lower()}"


class _WrongFund(ValueError):
    def __init__(self, other: str):
        super().__init__(other)
        self.other = other


# -- providers -------------------------------------------------------------------------


class _IssuerFileProvider:
    """Shared plumbing: issuer check, download, parse, error mapping."""

    name = "issuer"
    issuer_key = ""
    issuer_label = ""
    host = ""
    requires = "contact_email"  # the issuer of a fund comes from SEC EDGAR
    # After the keyed Alpha Vantage list (10), before SEC N-PORT (60) and
    # Yahoo's top 10 (90).
    capability_rank: Mapping[str, int] = {"holdings": 20}
    cache_ttl: Mapping[str, timedelta] = {"holdings": timedelta(days=1)}

    def __init__(
        self,
        http: Http,
        resolver: IssuerResolver,
        *,
        stale_after_days: int = STALE_AFTER_DAYS,
        lang: str = "en",
        clock: Callable[[], datetime] = _utc_now,
    ):
        self._http = http
        self._resolver = resolver
        self.stale_after_days = stale_after_days
        self.lang = lang
        self._clock = clock
        http.set_policy(self.host, ISSUER_POLICY)

    def is_configured(self) -> bool:
        return bool(self._resolver.configured)

    def _url(self, symbol: str) -> str | None:
        raise NotImplementedError

    def _parse(self, content: bytes, symbol: str, today: date) -> HoldingsSnapshot:
        raise NotImplementedError

    def get_holdings(self, fund_symbol: str) -> HoldingsSnapshot | None:
        """The issuer's latest daily file, or ``None`` when the fund is not this
        issuer's or the issuer publishes no file for it."""
        sym = fund_symbol.strip().upper()
        if self._resolver.issuer(sym) != self.issuer_key:
            return None
        url = self._url(sym)
        if url is None:
            return None
        try:
            response = self._http.get(url)
        except HostPaused as exc:
            raise RateLimited(
                self._msg("failed", sym, error=str(exc)), retry_after_s=3600.0
            ) from exc
        except HttpError as exc:
            if exc.status in (404, 410):
                log.info("%s has no holdings file for %s (%s)", self.issuer_label, sym, exc.url)
                return None
            if exc.status == 429:
                raise RateLimited(
                    self._msg("failed", sym, error=str(exc)), retry_after_s=3600.0
                ) from exc
            raise ProviderError(self._msg("failed", sym, error=str(exc))) from exc
        content = response.content
        if len(content) > MAX_FILE_BYTES:
            raise ProviderError(self._msg("too_large", sym, limit=MAX_FILE_BYTES // 1_000_000))
        if not content.startswith(_ZIP_MAGIC):
            raise ProviderError(self._msg("not_spreadsheet", sym, url=url))
        today = self._clock().astimezone(NEW_YORK).date()
        try:
            return self._parse(content, sym, today)
        except _WrongFund as exc:
            raise ProviderError(self._msg("wrong_fund", sym, other=exc.other)) from exc
        except ValueError as exc:
            raise ProviderError(self._msg("bad_file", sym, detail=str(exc))) from exc

    def _msg(self, key: str, symbol: str, **params: object) -> str:
        return tr(MESSAGES[key], self.lang, issuer=self.issuer_label, symbol=symbol, **params)


class SpdrHoldingsProvider(_IssuerFileProvider):
    """Daily holdings of SPDR funds from ssga.com."""

    name = "spdr"
    issuer_key = "spdr"
    issuer_label = "State Street (SPDR)"
    host = SSGA_HOST

    @classmethod
    def from_config(
        cls, config: Config, http: Http, store: Store | None = None
    ) -> SpdrHoldingsProvider:
        client = shared_sec_client(config, http, store)
        return cls(http, FundIssuerResolver(client), lang=config.general.language)

    def _url(self, symbol: str) -> str | None:
        return SSGA_URL.format(symbol=symbol.lower())

    def _parse(self, content: bytes, symbol: str, today: date) -> HoldingsSnapshot:
        return parse_spdr_holdings(
            content,
            symbol,
            today=today,
            fetched_at=self._clock(),
            stale_after_days=self.stale_after_days,
            source=self.name,
        )


class VanEckHoldingsProvider(_IssuerFileProvider):
    """Daily holdings of VanEck funds from vaneck.com. ``slugs`` adds or
    overrides page slugs; ``series_name`` returns a fund's SEC series name for
    funds without a known slug (``None`` to use known slugs only)."""

    name = "vaneck"
    issuer_key = "vaneck"
    issuer_label = "VanEck"
    host = VANECK_HOST

    def __init__(
        self,
        http: Http,
        resolver: IssuerResolver,
        *,
        slugs: Mapping[str, str] | None = None,
        series_name: Callable[[str], str | None] | None = None,
        stale_after_days: int = STALE_AFTER_DAYS,
        lang: str = "en",
        clock: Callable[[], datetime] = _utc_now,
    ):
        super().__init__(http, resolver, stale_after_days=stale_after_days, lang=lang, clock=clock)
        self._slugs = {**VANECK_SLUGS, **{k.upper(): v for k, v in (slugs or {}).items()}}
        self._series_name = series_name

    @classmethod
    def from_config(
        cls, config: Config, http: Http, store: Store | None = None
    ) -> VanEckHoldingsProvider:
        client = shared_sec_client(config, http, store)
        sec = SecProvider(client, lang=config.general.language)

        def series_name(symbol: str) -> str | None:
            report = sec.nport_report(symbol)
            return report.series_name if report is not None else None

        return cls(
            http,
            FundIssuerResolver(client),
            series_name=series_name,
            lang=config.general.language,
        )

    def _url(self, symbol: str) -> str | None:
        slug = self._slugs.get(symbol)
        if slug is None and self._series_name is not None:
            name = self._series_name(symbol)
            slug = vaneck_slug(symbol, name) if name else None
            if slug is None:
                # No N-PORT (e.g. a VanEck grantor trust): no holdings file either.
                raise NotCovered(tr(MESSAGES["no_slug"], self.lang, symbol=symbol))
        if slug is None:
            return None
        return VANECK_URL.format(slug=slug)

    def _parse(self, content: bytes, symbol: str, today: date) -> HoldingsSnapshot:
        return parse_vaneck_holdings(
            content,
            symbol,
            today=today,
            fetched_at=self._clock(),
            stale_after_days=self.stale_after_days,
            source=self.name,
        )


__all__ = [
    "VANECK_SLUGS",
    "IssuerResolver",
    "SpdrHoldingsProvider",
    "VanEckHoldingsProvider",
    "parse_spdr_holdings",
    "parse_vaneck_holdings",
    "vaneck_slug",
]
