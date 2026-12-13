"""Shared SEC EDGAR client.

Used by the SEC event source (``events/sec_edgar.py``) and the SEC market-data
provider. Everything that talks to ``sec.gov`` goes through ``SecClient`` so the
SEC's fair-access rules live in one place:

* every request carries a declared User-Agent with the user's own contact
  address (``config.general.contact_email``); without one the client refuses
  to make any request;
* one rate budget (default 5 requests per second, half the SEC's limit) is
  shared by every SEC host (``www.sec.gov``, ``data.sec.gov``,
  ``efts.sec.gov``), on top of the per-host policy set on ``net.Http``;
* ``Accept-Encoding: gzip, deflate`` is sent, as the SEC's sample headers do.

Caching (in the store's generic cache, namespaces ``sec.*``):

* ticker -> CIK and fund series maps: 7 days, with the last good copy used when
  a refresh fails;
* submissions and fund-series feeds: a short age (minutes), so the event source
  and the earnings fallback share one fetch per run;
* filing indexes, documents, extracted text and per-filing parse results:
  forever, keyed by accession number (filings are immutable).

SEC content is public information; it may be stored and shown in full.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, date, datetime, timedelta
from html.parser import HTMLParser
from typing import Any, Literal
from urllib.parse import urljoin, urlsplit
from zoneinfo import ZoneInfo

from defusedxml import ElementTree as SafeET
from pydantic import Field

from . import __version__
from .i18n import Text, tr
from .marketdata.base import AuthRequired, NotCovered, ProviderError
from .models import Model
from .net import HostPolicy, Http, HttpError
from .store.db import Store

NEW_YORK = ZoneInfo("America/New_York")
SEC_DOMAIN = "sec.gov"
WWW = "https://www.sec.gov"
DATA = "https://data.sec.gov"
EFTS = "https://efts.sec.gov"
ARCHIVES_PREFIX = "/Archives/edgar/data/"
COMPANY_TICKERS_URL = f"{WWW}/files/company_tickers.json"
FUND_TICKERS_URL = f"{WWW}/files/company_tickers_mf.json"
BROWSE_URL = f"{WWW}/cgi-bin/browse-edgar"
EFTS_URL = f"{EFTS}/LATEST/search-index"

DEFAULT_MAX_REQUESTS_PER_SECOND = 5.0
TICKER_MAP_MAX_AGE = timedelta(days=7)
SUBMISSIONS_MAX_AGE = timedelta(minutes=15)
# Extracted text is cached up to this many characters per document; callers
# asking for more get at most this much (``FilingText.truncated`` says so).
TEXT_CACHE_MAX_CHARS = 200_000
# Raw documents are cached only when they are small (Form 4 / 13G XML, covers).
RAW_CACHE_MAX_BYTES = 512_000
ATOM_COUNTS = (10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 500)  # the only values browse-edgar accepts
EFTS_PAGE_SIZE = 100  # fixed by the service

_EMAIL = re.compile(r"^[^@\s<>\"'(),;:\\]+@[^@\s<>\"'(),;:\\]+\.[A-Za-z]{2,}$")
_ACCESSION = re.compile(r"^\d{10}-\d{2}-\d{6}$")
_ARCHIVE_PATH = re.compile(r"^/Archives/edgar/data/(\d{1,10})/(\d{18})(?:/(.*))?$")
_TEXT_EXTENSIONS = (".htm", ".html", ".txt", ".xml")

MESSAGES: dict[str, Text] = {
    "contact_missing": {
        "en": "SEC EDGAR needs a contact email address to identify this app. "
        "Set it under Settings > General > Contact email (or contact_email in config.toml).",
        "zh": "SEC EDGAR 要求请求方提供联系邮箱。请在「设置 > 通用 > 联系邮箱」"
        "（或 config.toml 的 contact_email）中填写。",
    },
    "contact_invalid": {
        "en": "The SEC contact email address is not valid. Enter one address such as "
        "name@example.org, without spaces.",
        "zh": "SEC 联系邮箱格式不正确。请填写一个邮箱地址，例如 name@example.org，不要包含空格。",
    },
    "unavailable": {
        "en": "SEC EDGAR could not be reached ({detail}).",
        "zh": "无法访问 SEC EDGAR（{detail}）。",
    },
    "not_found": {
        "en": "SEC EDGAR has no record at {what}.",
        "zh": "SEC EDGAR 中没有 {what} 的记录。",
    },
    "bad_response": {
        "en": "SEC EDGAR returned a response that could not be read ({detail}).",
        "zh": "SEC EDGAR 返回的内容无法解析（{detail}）。",
    },
    "url_rejected": {
        "en": "Only filing documents on www.sec.gov/Archives can be fetched, not {url}.",
        "zh": "只能读取 www.sec.gov/Archives 下的申报文件，不能读取 {url}。",
    },
    "not_text": {
        "en": "The filing document {name} is not a text document.",
        "zh": "申报文件 {name} 不是文本文档。",
    },
}


# -- errors ----------------------------------------------------------------


class SecError(ProviderError):
    """Base class for SEC failures. ``retryable`` tells callers whether trying
    again later can help."""

    retryable: bool = True

    def __init__(self, message: str, *, retryable: bool = True):
        super().__init__(message)
        self.retryable = retryable


class SecContactMissing(AuthRequired):
    """No (valid) contact email is configured, so no SEC request is made."""

    retryable = False


class SecUnavailable(SecError):
    """Network failure, HTTP error or an unreadable response."""


class SecNotFound(NotCovered):
    """HTTP 404: the CIK, series or document does not exist."""

    retryable = False


class SecUrlRejected(SecError):
    """A URL outside the EDGAR archive was passed to a document fetch."""

    def __init__(self, message: str):
        super().__init__(message, retryable=False)


# -- small helpers -----------------------------------------------------------


def normalize_cik(value: str | int) -> str:
    """``1652044`` / ``"CIK0001652044"`` -> ``"0001652044"``."""
    text = str(value).strip().upper().removeprefix("CIK")
    if not text.isdigit() or len(text) > 10:
        raise ValueError(f"not a CIK: {value!r}")
    return text.zfill(10)


def normalize_ticker(symbol: str) -> str:
    """Map broker spellings to SEC spelling: ``BRK.B`` / ``BRK B`` -> ``BRK-B``."""
    return re.sub(r"[.\s/]+", "-", symbol.strip().upper())


def accession_nodash(accession: str) -> str:
    return accession.replace("-", "")


def filing_folder_url(cik: str | int, accession: str) -> str:
    return f"{WWW}{ARCHIVES_PREFIX}{int(normalize_cik(cik))}/{accession_nodash(accession)}/"


def filing_index_url(cik: str | int, accession: str) -> str:
    """Human-readable filing index page (the canonical URL of a filing event)."""
    return f"{filing_folder_url(cik, accession)}{accession}-index.htm"


def document_url(cik: str | int, accession: str, name: str) -> str:
    return f"{filing_folder_url(cik, accession)}{name}"


def raw_document_name(primary_document: str) -> str:
    """``xslF345X06/ownership.xml`` is an XSLT-rendered view; the raw XML is
    ``ownership.xml`` in the same folder."""
    head, sep, tail = primary_document.rpartition("/")
    if sep and head.lower().startswith("xsl"):
        return tail
    return primary_document


def parse_sec_datetime(value: str | None) -> datetime | None:
    """Parse ``2026-10-15T20:01:15.000Z`` or ``2026-11-05T10:53:03-05:00`` to UTC."""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(UTC)


def parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value.strip()[:10])
    except ValueError:
        return None


def new_york_date(moment: datetime) -> date:
    """Exchange-local calendar date of a UTC instant."""
    return moment.astimezone(NEW_YORK).date()


def canonical_form(form: str) -> str:
    """One spelling per form: ``SCHEDULE 13G/A`` -> ``SC 13G/A`` (EDGAR renamed the
    Schedule 13D/G forms when they became structured XML; both spellings occur)."""
    form = re.sub(r"\s+", " ", form.strip().upper())
    return re.sub(r"^SCHEDULE ", "SC ", form)


def split_amendment(form: str) -> tuple[str, bool]:
    """``8-K/A`` -> (``8-K``, True)."""
    form = form.strip()
    if form.upper().endswith("/A"):
        return form[:-2], True
    return form, False


# -- text extraction ---------------------------------------------------------

_BLOCK_TAGS = frozenset(
    "p div br tr li ul ol h1 h2 h3 h4 h5 h6 table title section article blockquote pre hr "
    "header footer dl dt dd".split()
)
_CELL_TAGS = frozenset({"td", "th"})
_SKIP_TAGS = frozenset({"script", "style", "head", "ix:header", "noscript", "template"})
_VOID_TAGS = frozenset(
    "area base br col embed hr img input link meta param source track wbr".split()
)
_HIDDEN_STYLE = re.compile(r"display\s*:\s*none", re.I)
_SGML_HEADER = re.compile(r"</?(?:DOCUMENT|TYPE|SEQUENCE|FILENAME|DESCRIPTION|TEXT)>[^<\n]*")


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.stack: list[tuple[str, bool]] = []  # (tag, hidden)

    @property
    def hidden(self) -> bool:
        return bool(self.stack) and self.stack[-1][1]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _BLOCK_TAGS and not self.hidden:
            self.parts.append("\n")
        if tag in _CELL_TAGS and not self.hidden:
            self.parts.append(" | ")
        if tag in _VOID_TAGS:
            return
        style = next((v for k, v in attrs if k == "style" and v), "")
        hidden = self.hidden or tag in _SKIP_TAGS or bool(_HIDDEN_STYLE.search(style))
        self.stack.append((tag, hidden))

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _BLOCK_TAGS and not self.hidden:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _VOID_TAGS:
            return
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break
        else:
            return  # stray end tag: ignore
        if tag in _BLOCK_TAGS and not self.hidden:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.parts.append(data)


def html_to_text(markup: str) -> str:
    """Plain text of an HTML / XML filing document.

    Drops scripts, styles, the inline-XBRL header and anything styled
    ``display:none``; turns block elements into line breaks and table cells into
    `` | `` separators; collapses whitespace.
    """
    # EDGAR keeps the SGML envelope (<TYPE>EX-99.1 <SEQUENCE>2 ...) at the top of
    # some documents; it is not part of the content.
    markup = _SGML_HEADER.sub("", markup)
    parser = _TextExtractor()
    parser.feed(markup)
    parser.close()
    raw = "".join(parser.parts)
    raw = raw.replace("\xa0", " ").replace("​", "").replace("\r", "\n")
    lines: list[str] = []
    for line in raw.split("\n"):
        line = re.sub(r"[ \t\f\v]+", " ", line).strip()
        line = re.sub(r"^(\|\s*)+", "", line)
        line = re.sub(r"(\s*\|)+$", "", line)
        line = re.sub(r"(\|\s*){2,}", "| ", line).strip()
        lines.append(line)
    text = "\n".join(lines)
    text = re.sub(r"(?m)^([•·▪●○◦\-–])\n+(?=\S)", r"\1 ", text)  # bullet glyph on its own line
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def plain_text_to_text(raw: str) -> str:
    lines = [re.sub(r"[ \t\f\v]+", " ", line).strip() for line in raw.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def cap_text(text: str, max_chars: int) -> tuple[str, bool]:
    """Cut ``text`` to at most ``max_chars``, at a word boundary when one is near.
    Returns ``(text, truncated)``."""
    if max_chars <= 0:
        return "", bool(text)
    if len(text) <= max_chars:
        return text, False
    cut = text[:max_chars]
    boundary = max(cut.rfind(" "), cut.rfind("\n"))
    if boundary >= max_chars - 200 and boundary > 0:
        cut = cut[:boundary]
    return cut.rstrip(), True


def decode_document(content: bytes) -> str:
    """SEC documents are mostly ASCII with entities; older ones are Windows-1252."""
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return content.decode("cp1252", errors="replace")


# -- records -----------------------------------------------------------------


class SecIdentity(Model):
    """What a ticker maps to on EDGAR."""

    symbol: str  # as asked, upper-case
    cik: str  # 10-digit; for a fund series, the trust's CIK
    name: str | None = None
    kind: Literal["company", "fund_series"]
    series_id: str | None = None  # S000068768
    class_id: str | None = None  # C000219740


class SecFiling(Model):
    """One filing row (submissions API ``filings.recent`` or a series Atom feed)."""

    cik: str  # 10-digit CIK whose archive folder holds the filing
    accession: str  # 0001381197-26-000154
    form: str  # as filed, e.g. "8-K", "SCHEDULE 13G/A"
    filing_date: date
    report_date: date | None = None
    acceptance: datetime | None = None  # UTC
    items: list[str] = Field(default_factory=list)  # 8-K items, e.g. ["2.02", "9.01"]
    primary_document: str = ""  # may be an XSL path such as "xslF345X06/ownership.xml"
    primary_doc_description: str = ""
    size: int | None = None
    is_xbrl: bool = False

    @property
    def base_form(self) -> str:
        """Canonical form without the amendment suffix: ``SC 13G`` for ``SCHEDULE 13G/A``."""
        return split_amendment(canonical_form(self.form))[0]

    @property
    def is_amendment(self) -> bool:
        return split_amendment(self.form)[1]

    @property
    def index_url(self) -> str:
        return filing_index_url(self.cik, self.accession)

    @property
    def primary_url(self) -> str | None:
        if not self.primary_document:
            return None
        return document_url(self.cik, self.accession, self.primary_document)

    @property
    def raw_primary_document(self) -> str:
        return raw_document_name(self.primary_document)

    @property
    def event_date(self) -> date:
        """Exchange-local date the filing became public (acceptance), else the filing date."""
        return new_york_date(self.acceptance) if self.acceptance else self.filing_date


class SecSubmissions(Model):
    """Submissions API for one CIK; ``filings`` holds ``filings.recent`` (at least
    a year or 1,000 filings), newest first. Older pages are not fetched."""

    cik: str
    name: str | None = None
    entity_type: str | None = None
    sic: str | None = None
    sic_description: str | None = None
    tickers: list[str] = Field(default_factory=list)
    exchanges: list[str] = Field(default_factory=list)
    fiscal_year_end: str | None = None  # "MMDD", e.g. "1231"
    state_of_incorporation: str | None = None
    filings: list[SecFiling] = Field(default_factory=list)
    older_pages: int = 0  # paged history files that were not fetched
    fetched_at: datetime


class FilingDocument(Model):
    """One row of a filing index's document tables."""

    sequence: int | None = None
    description: str = ""
    name: str
    type: str = ""  # "8-K", "EX-99.1", "XML", ...
    size: int | None = None
    url: str


class FilingText(Model):
    requested_url: str
    url: str  # the document actually read (an index URL resolves to its primary document)
    text: str
    total_chars: int  # length of the full extracted text, when known
    truncated: bool
    content_type: Literal["html", "xml", "text"]


class EftsHit(Model):
    """One full-text search hit. Hits are per document, so one filing can appear
    several times; dedupe on ``accession``."""

    accession: str
    file_name: str
    form: str | None = None
    file_date: date | None = None
    period_ending: date | None = None
    ciks: list[str] = Field(default_factory=list)


# -- the client --------------------------------------------------------------


class _SharedLimiter:
    """One schedule for every SEC host. Reserves the next slot under a lock and
    sleeps once, so a fake ``sleep`` in tests never spins."""

    def __init__(
        self, interval_s: float, sleep: Callable[[float], None], clock: Callable[[], float]
    ):
        self.interval_s = interval_s
        self._sleep = sleep
        self._clock = clock
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        if self.interval_s <= 0:
            return
        with self._lock:
            now = self._clock()
            slot = max(now, self._next)
            self._next = slot + self.interval_s
        if slot > now:
            self._sleep(slot - now)


class SecClient:
    """Polite, cached access to EDGAR. See the module docstring for the rules.

    ``store`` may be ``None`` (tests, one-off scripts): results are then cached
    in memory for the life of the client only.
    """

    def __init__(
        self,
        http: Http,
        store: Store | None,
        contact_email: str,
        *,
        lang: str = "en",
        max_requests_per_second: float = DEFAULT_MAX_REQUESTS_PER_SECOND,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        if max_requests_per_second <= 0 or max_requests_per_second > 10:
            raise ValueError("max_requests_per_second must be in (0, 10]; the SEC allows 10")
        self.http = http
        self.store = store
        self.lang = lang
        self.contact_email = (contact_email or "").strip()
        interval = 1.0 / max_requests_per_second
        self._limiter = _SharedLimiter(interval, sleep, clock)
        self._memory: dict[tuple[str, str], tuple[datetime, Any]] = {}
        self._maps: tuple[datetime, dict[str, list[Any]], dict[str, list[Any]]] | None = None
        self._maps_lock = threading.Lock()
        if self.configured:
            http.set_policy(
                SEC_DOMAIN,
                HostPolicy(
                    min_interval_s=interval,
                    user_agent=self.user_agent,
                    timeout_s=30.0,
                    max_retries=2,
                ),
            )

    # -- identity --------------------------------------------------------

    @property
    def configured(self) -> bool:
        return bool(self.contact_email) and bool(_EMAIL.match(self.contact_email))

    @property
    def user_agent(self) -> str:
        return f"portfolio-reviewer/{__version__} {self.contact_email}"

    def require_contact(self) -> None:
        """Raise ``SecContactMissing`` unless a valid contact address is set."""
        if not self.contact_email:
            raise SecContactMissing(tr(MESSAGES["contact_missing"], self.lang))
        if not _EMAIL.match(self.contact_email):
            raise SecContactMissing(tr(MESSAGES["contact_invalid"], self.lang))

    # -- transport -------------------------------------------------------

    def _get(self, url: str, params: Mapping[str, Any] | None = None) -> bytes:
        self.require_contact()
        host = (urlsplit(url).hostname or "").lower()
        if host != SEC_DOMAIN and not host.endswith("." + SEC_DOMAIN):
            # Never send the user's contact address anywhere but the SEC.
            raise SecUrlRejected(tr(MESSAGES["url_rejected"], self.lang, url=url))
        self._limiter.wait()
        try:
            response = self.http.get(
                url,
                params=params,
                headers={"User-Agent": self.user_agent, "Accept-Encoding": "gzip, deflate"},
            )
        except HttpError as exc:
            if exc.status == 404:
                raise SecNotFound(tr(MESSAGES["not_found"], self.lang, what=exc.url)) from exc
            detail = f"HTTP {exc.status}" if exc.status else "network error"
            raise SecUnavailable(
                tr(MESSAGES["unavailable"], self.lang, detail=f"{detail}, {exc.url}"),
                retryable=exc.retryable,
            ) from exc
        return response.content

    def _get_json(self, url: str, params: Mapping[str, Any] | None = None) -> Any:
        content = self._get(url, params)
        try:
            return json.loads(content)
        except ValueError as exc:
            raise SecUnavailable(
                tr(MESSAGES["bad_response"], self.lang, detail=f"not JSON: {url}")
            ) from exc

    # -- cache -----------------------------------------------------------

    def cache_get(self, namespace: str, key: str, max_age: timedelta | None = None) -> Any | None:
        """Read a cached value (store or in-memory). Also used by the SEC sources
        to keep per-accession parse results."""
        if self.store is not None:
            return self.store.cache_get(namespace, key, max_age)
        hit = self._memory.get((namespace, key))
        if hit is None:
            return None
        stamp, value = hit
        if max_age is not None and datetime.now(UTC) - stamp > max_age:
            return None
        return value

    def cache_put(self, namespace: str, key: str, value: Any) -> None:
        if self.store is not None:
            self.store.cache_put(namespace, key, value)
        else:
            self._memory[(namespace, key)] = (datetime.now(UTC), value)

    # -- ticker maps -------------------------------------------------------

    def _load_maps(
        self, max_age: timedelta = TICKER_MAP_MAX_AGE
    ) -> tuple[dict[str, list[Any]], dict[str, list[Any]]]:
        with self._maps_lock:
            if self._maps and datetime.now(UTC) - self._maps[0] <= max_age:
                return self._maps[1], self._maps[2]
            companies = self._cached_map(
                "company", COMPANY_TICKERS_URL, _parse_company_map, max_age
            )
            funds = self._cached_map("fund", FUND_TICKERS_URL, _parse_fund_map, max_age)
            self._maps = (datetime.now(UTC), companies, funds)
            return companies, funds

    def _cached_map(
        self,
        key: str,
        url: str,
        parse: Callable[[Any], dict[str, list[Any]]],
        max_age: timedelta,
    ) -> dict[str, list[Any]]:
        fresh = self.cache_get("sec.tickers", key, max_age)
        if fresh is not None:
            return fresh
        try:
            try:
                parsed = parse(self._get_json(url))
            except (KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
                raise SecUnavailable(
                    tr(MESSAGES["bad_response"], self.lang, detail=url.rsplit("/", 1)[-1])
                ) from exc
        except SecUnavailable:
            stale = self.cache_get("sec.tickers", key)
            if stale is not None:
                return stale  # last good copy beats no map at all
            raise
        self.cache_put("sec.tickers", key, parsed)
        return parsed

    def lookup(self, symbol: str) -> SecIdentity | None:
        """Ticker -> CIK (operating companies, UITs, grantor trusts such as SPY and
        GLD) or -> trust CIK + series (open-end funds such as SOXX, SGOV).
        ``None`` when EDGAR does not list the ticker."""
        companies, funds = self._load_maps()
        sym = symbol.strip().upper()
        key = normalize_ticker(sym)
        if key in companies:
            cik, name = companies[key]
            return SecIdentity(symbol=sym, cik=normalize_cik(cik), name=name, kind="company")
        if key in funds:
            cik, series_id, class_id = funds[key]
            return SecIdentity(
                symbol=sym,
                cik=normalize_cik(cik),
                kind="fund_series",
                series_id=series_id,
                class_id=class_id,
            )
        return None

    # -- submissions -------------------------------------------------------

    def submissions(
        self, cik: str | int, *, max_age: timedelta | None = SUBMISSIONS_MAX_AGE
    ) -> SecSubmissions:
        cik10 = normalize_cik(cik)
        cached = self.cache_get("sec.submissions", cik10, max_age)
        if cached is not None:
            return SecSubmissions.model_validate(cached)
        data = self._get_json(f"{DATA}/submissions/CIK{cik10}.json")
        try:
            subs = _parse_submissions(cik10, data)
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise SecUnavailable(
                tr(MESSAGES["bad_response"], self.lang, detail=f"submissions CIK{cik10}")
            ) from exc
        self.cache_put("sec.submissions", cik10, subs.model_dump(mode="json"))
        return subs

    def series_filings(
        self, series_id: str, *, count: int = 40, max_age: timedelta | None = SUBMISSIONS_MAX_AGE
    ) -> list[SecFiling]:
        """Filings of one fund series (newest first) from the browse-edgar Atom
        feed. This watches one fund inside a multi-series trust without the
        trust's thousands of other filings."""
        if count not in ATOM_COUNTS:
            raise ValueError(f"count must be one of {ATOM_COUNTS}")
        series_id = series_id.strip().upper()
        if not re.fullmatch(r"S\d{9}", series_id):
            raise ValueError(f"not a series id: {series_id!r}")
        key = f"{series_id}:{count}"
        cached = self.cache_get("sec.series_feed", key, max_age)
        if cached is not None:
            return [SecFiling.model_validate(row) for row in cached]
        content = self._get(
            BROWSE_URL,
            params={
                "action": "getcompany",
                "CIK": series_id,
                "type": "",
                "count": str(count),
                "output": "atom",
            },
        )
        try:
            filings = parse_atom_feed(content)
        except SafeET.ParseError as exc:
            raise SecUnavailable(
                tr(MESSAGES["bad_response"], self.lang, detail=f"Atom feed {series_id}")
            ) from exc
        self.cache_put("sec.series_feed", key, [f.model_dump(mode="json") for f in filings])
        return filings

    # -- filing documents --------------------------------------------------

    def filing_documents(self, cik: str | int, accession: str) -> list[FilingDocument]:
        """Documents of a filing with their EDGAR types (``EX-99.1`` ...), read from
        the filing index page. Cached forever."""
        _check_accession(accession)
        cached = self.cache_get("sec.index", accession)
        if cached is not None:
            return [FilingDocument.model_validate(row) for row in cached]
        url = filing_index_url(cik, accession)
        docs = parse_filing_index(decode_document(self._get(url)), url)
        self.cache_put("sec.index", accession, [d.model_dump(mode="json") for d in docs])
        return docs

    def document(self, cik: str | int, accession: str, name: str) -> str:
        """Raw text of one filing document (HTML / XML / TXT). Small documents are
        cached forever; large ones are fetched each time (cache their derived
        results instead)."""
        _check_accession(accession)
        key = f"{accession}/{name}"
        cached = self.cache_get("sec.document", key)
        if cached is not None:
            return cached
        content = self._get(document_url(cik, accession, name))
        text = decode_document(content)
        if len(content) <= RAW_CACHE_MAX_BYTES:
            self.cache_put("sec.document", key, text)
        return text

    def filing_text(self, url: str, max_chars: int = 20_000) -> FilingText:
        """Plain text of a filing document on the EDGAR archive, capped at
        ``max_chars`` (at most ``TEXT_CACHE_MAX_CHARS``). An index URL
        (``...-index.htm`` or the folder) resolves to the primary document."""
        requested = url
        cik, accession, name = _parse_archive_url(url, self.lang)
        name = raw_document_name(name)
        if not name or name.endswith("/") or re.search(r"-index(-headers)?\.html?$", name):
            docs = self.filing_documents(cik, accession)
            primary = next((d for d in docs if d.name.lower().endswith(_TEXT_EXTENSIONS)), None)
            if primary is None:
                raise SecNotFound(tr(MESSAGES["not_found"], self.lang, what=url))
            name = primary.name
        if not name.lower().endswith(_TEXT_EXTENSIONS):
            raise SecError(tr(MESSAGES["not_text"], self.lang, name=name), retryable=False)
        doc_url = document_url(cik, accession, name)
        kind: Literal["html", "xml", "text"] = (
            "xml"
            if name.lower().endswith(".xml")
            else "text"
            if name.lower().endswith(".txt")
            else "html"
        )
        cached = self.cache_get("sec.text", doc_url)
        if cached is None:
            raw = decode_document(self._get(doc_url))
            if kind == "text" and "<html" not in raw[:20_000].lower():
                full = plain_text_to_text(raw)
            else:
                full = html_to_text(raw)
            stored, _ = cap_text(full, TEXT_CACHE_MAX_CHARS)
            cached = {"text": stored, "total_chars": len(full)}
            self.cache_put("sec.text", doc_url, cached)
        limit = max(0, min(max_chars, TEXT_CACHE_MAX_CHARS))
        text, cut = cap_text(cached["text"], limit)
        total = int(cached["total_chars"])
        return FilingText(
            requested_url=requested,
            url=doc_url,
            text=text,
            total_chars=total,
            truncated=cut or total > len(cached["text"]),
            content_type=kind,
        )

    # -- full-text search --------------------------------------------------

    def full_text_search(
        self,
        query: str,
        *,
        forms: Iterable[str] = (),
        ciks: Iterable[str | int] = (),
        start: date | None = None,
        end: date | None = None,
        offset: int = 0,
    ) -> tuple[list[EftsHit], int]:
        """EDGAR full-text search (the undocumented JSON behind sec.gov/edgar/search).
        Returns one page (100 hits, per document) and the reported total (capped
        at 10,000 by the service). Phrases go in double quotes."""
        params: dict[str, str] = {"q": query}
        form_list = [f.strip() for f in forms if f.strip()]
        if form_list:
            params["forms"] = ",".join(form_list)
        cik_list = [normalize_cik(c) for c in ciks]
        if cik_list:
            params["ciks"] = ",".join(cik_list)
        if start or end:
            params["dateRange"] = "custom"
            if start:
                params["startdt"] = start.isoformat()
            if end:
                params["enddt"] = end.isoformat()
        if offset:
            params["from"] = str(offset)
        data = self._get_json(EFTS_URL, params=params)
        try:
            if not isinstance(data, dict) or "hits" not in data:
                raise ValueError(str(data)[:200] if isinstance(data, dict) else "no hits")
            hits_block = data["hits"]
            total = int((hits_block.get("total") or {}).get("value") or 0)
            hits = [_parse_efts_hit(h) for h in hits_block.get("hits") or []]
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise SecUnavailable(
                tr(MESSAGES["bad_response"], self.lang, detail="full-text search")
            ) from exc
        return hits, total


# -- parsers -----------------------------------------------------------------


def _check_accession(accession: str) -> None:
    if not _ACCESSION.match(accession):
        raise ValueError(f"not an accession number: {accession!r}")


def _parse_archive_url(url: str, lang: str) -> tuple[str, str, str]:
    """Split an EDGAR archive URL into (cik10, accession, document name or '')."""
    parts = urlsplit(url.strip())
    path = parts.path
    if parts.path == "/ix" and parts.query.startswith("doc="):
        path = parts.query[4:].split("&", 1)[0]  # inline XBRL viewer link
    host = (parts.hostname or "").lower()
    match = _ARCHIVE_PATH.match(path)
    if parts.scheme != "https" or host not in ("www.sec.gov", "sec.gov") or not match:
        raise SecUrlRejected(tr(MESSAGES["url_rejected"], lang, url=url))
    cik, folder, rest = match.groups()
    # Dot segments (plain or percent-encoded) would leave the filing folder once the
    # URL is normalized; only plain names inside the folder are accepted.
    if rest and ("%" in rest or any(seg in (".", "..") for seg in rest.split("/"))):
        raise SecUrlRejected(tr(MESSAGES["url_rejected"], lang, url=url))
    accession = f"{folder[:10]}-{folder[10:12]}-{folder[12:]}"
    return normalize_cik(cik), accession, rest or ""


def _parse_company_map(data: Any) -> dict[str, list[Any]]:
    """``company_tickers.json``:
    ``{"0": {"cik_str": 1652044, "ticker": "GOOGL", "title": ...}}``."""
    rows = data.values() if isinstance(data, dict) else data
    out: dict[str, list[Any]] = {}
    for row in rows:
        ticker = normalize_ticker(str(row["ticker"]))
        out.setdefault(ticker, [int(row["cik_str"]), row.get("title")])
    if not out:
        raise ValueError("company_tickers.json is empty")
    return out


def _parse_fund_map(data: Any) -> dict[str, list[Any]]:
    """``company_tickers_mf.json``:
    ``{"fields": ["cik","seriesId","classId","symbol"], "data": [...]}``."""
    fields = [f.lower() for f in data["fields"]]
    i_cik, i_series, i_class, i_symbol = (
        fields.index("cik"),
        fields.index("seriesid"),
        fields.index("classid"),
        fields.index("symbol"),
    )
    out: dict[str, list[Any]] = {}
    for row in data["data"]:
        if not row[i_symbol]:
            continue
        out.setdefault(
            normalize_ticker(str(row[i_symbol])), [int(row[i_cik]), row[i_series], row[i_class]]
        )
    if not out:
        raise ValueError("company_tickers_mf.json is empty")
    return out


def _parse_submissions(cik10: str, data: dict[str, Any]) -> SecSubmissions:
    recent = data["filings"]["recent"]
    count = len(recent["accessionNumber"])

    def column(name: str) -> list[Any]:
        values = recent.get(name)
        return values if isinstance(values, list) and len(values) == count else [None] * count

    acc, forms, fdates, rdates, accepted, items, docs, descs, sizes, xbrl = (
        column("accessionNumber"),
        column("form"),
        column("filingDate"),
        column("reportDate"),
        column("acceptanceDateTime"),
        column("items"),
        column("primaryDocument"),
        column("primaryDocDescription"),
        column("size"),
        column("isXBRL"),
    )
    filings: list[SecFiling] = []
    for i in range(count):
        filing_date = parse_date(fdates[i])
        if not _ACCESSION.match(str(acc[i] or "")) or not forms[i] or filing_date is None:
            continue
        filings.append(
            SecFiling(
                cik=cik10,
                accession=acc[i],
                form=str(forms[i]).strip(),
                filing_date=filing_date,
                report_date=parse_date(rdates[i]),
                acceptance=parse_sec_datetime(accepted[i]),
                items=[x.strip() for x in str(items[i] or "").split(",") if x.strip()],
                primary_document=docs[i] or "",
                primary_doc_description=descs[i] or "",
                size=int(sizes[i]) if isinstance(sizes[i], int) else None,
                is_xbrl=bool(xbrl[i]),
            )
        )
    fye = str(data.get("fiscalYearEnd") or "").strip()
    return SecSubmissions(
        cik=cik10,
        name=data.get("name"),
        entity_type=data.get("entityType"),
        sic=data.get("sic") or None,
        sic_description=data.get("sicDescription") or None,
        tickers=[str(t).upper() for t in data.get("tickers") or [] if t],
        exchanges=[str(x) for x in data.get("exchanges") or [] if x],
        fiscal_year_end=fye if re.fullmatch(r"\d{4}", fye) else None,
        state_of_incorporation=data.get("stateOfIncorporation") or None,
        filings=filings,
        older_pages=len(data["filings"].get("files") or []),
        fetched_at=datetime.now(UTC),
    )


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_atom_feed(content: bytes) -> list[SecFiling]:
    """browse-edgar ``output=atom``: one ``<entry>`` per filing with ``<content>``
    children ``accession-number``, ``filing-date``, ``filing-type``, ``filing-href``."""
    root = SafeET.fromstring(content)
    filings: list[SecFiling] = []
    for entry in root.iter():
        if _local(entry.tag) != "entry":
            continue
        fields: dict[str, str] = {}
        for el in entry.iter():
            name = _local(el.tag)
            if el.text and el.text.strip() and name not in fields:
                fields[name] = el.text.strip()
        accession = fields.get("accession-number", "")
        filing_date = parse_date(fields.get("filing-date"))
        form = fields.get("filing-type")
        href = fields.get("filing-href", "")
        match = re.search(r"/Archives/edgar/data/(\d+)/", href)
        if not (_ACCESSION.match(accession) and filing_date and form and match):
            continue
        filings.append(
            SecFiling(
                cik=normalize_cik(match.group(1)),
                accession=accession,
                form=form,
                filing_date=filing_date,
                acceptance=parse_sec_datetime(fields.get("updated")),
                primary_doc_description=fields.get("form-name", ""),
            )
        )
    return filings


class _IndexTableParser(HTMLParser):
    """Rows of ``<table class="tableFile">`` on a filing index page."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.in_table = False
        self.rows: list[tuple[list[str], str | None]] = []
        self._cells: list[str] | None = None
        self._href: str | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr = dict(attrs)
        if tag == "table":
            self.in_table = "tablefile" in (attr.get("class") or "").lower()
        elif self.in_table and tag == "tr":
            self._cells, self._href = [], None
        elif self.in_table and tag in ("td", "th") and self._cells is not None:
            self._cell = []
        elif self.in_table and tag == "a" and self._cell is not None and self._href is None:
            self._href = attr.get("href")

    def handle_endtag(self, tag: str) -> None:
        if tag == "table":
            self.in_table = False
        elif tag in ("td", "th") and self._cell is not None and self._cells is not None:
            self._cells.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._cells is not None:
            if self._href:
                self.rows.append((self._cells, self._href))
            self._cells = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)


def parse_filing_index(markup: str, base_url: str) -> list[FilingDocument]:
    """Columns: Seq, Description, Document (link), Type, Size."""
    parser = _IndexTableParser()
    parser.feed(markup)
    folder = base_url.rsplit("/", 1)[0] + "/"
    docs: list[FilingDocument] = []
    seen: set[str] = set()
    for cells, href in parser.rows:
        if not href or len(cells) < 5:
            continue
        if href.startswith("/ix?doc="):
            href = href[len("/ix?doc=") :]
        absolute = urljoin(base_url, href)
        relative = absolute[len(folder) :] if absolute.startswith(folder) else ""
        name = raw_document_name(relative)
        if not name or "/" in name or name in seen:
            continue
        url = folder + name
        seen.add(name)
        seq, description, _, doc_type, size = cells[:5]
        docs.append(
            FilingDocument(
                sequence=int(seq) if seq.isdigit() else None,
                description=description,
                name=name,
                type=doc_type.upper(),
                size=int(size) if size.isdigit() else None,
                url=url,
            )
        )
    return docs


def _parse_efts_hit(hit: dict[str, Any]) -> EftsHit:
    source = hit.get("_source") or {}
    doc_id = str(hit.get("_id") or "")
    accession = source.get("adsh") or doc_id.split(":", 1)[0]
    if not _ACCESSION.match(str(accession)):
        raise ValueError(f"hit without accession: {doc_id!r}")
    return EftsHit(
        accession=accession,
        file_name=doc_id.split(":", 1)[1] if ":" in doc_id else "",
        form=source.get("form") or source.get("file_type"),
        file_date=parse_date(source.get("file_date")),
        period_ending=parse_date(source.get("period_ending")),
        ciks=[normalize_cik(c) for c in source.get("ciks") or []],
    )


def fetch_filing_text(client: SecClient, url: str, max_chars: int = 20_000) -> FilingText:
    """Plain text of an SEC filing document for an agent's evidence. Only
    ``https://www.sec.gov/Archives/edgar/data/...`` URLs are accepted (an index
    page resolves to its primary document); the text is capped at ``max_chars``
    and ``truncated`` says whether anything was cut."""
    return client.filing_text(url, max_chars)
