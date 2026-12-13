"""Headline sources: titles and links only, never article bodies.

=====================  ==========================================  =========================
source id              feed                                        access
=====================  ==========================================  =========================
``news_finnhub``       Finnhub ``/company-news`` per issuer        user key (``finnhub``);
                                                                   personal use
``news_google_rss``    Google News RSS search by company name      opt-in (consent)
``news_yahoo_rss``     Yahoo Finance headline RSS, all holdings    opt-in (consent)
                       in a few batched requests
=====================  ==========================================  =========================

Terms (research section 5, corrected after cross-check): Google's robots.txt
disallows ``/rss/`` and its terms forbid automated access against robots.txt;
Yahoo's feed host disallows everything and its terms forbid automated
collection. Neither is a default source: both declare ``requires_consent`` with
``consent_setting = "events.news_feeds_consent"``, so the event service runs
them only after the user switches on the headline feeds. That switch is
separate from the Yahoo market-data acknowledgement
(``config.marketdata.yahoo_consent``), which does not cover them.
Finnhub is an API meant for programs; it runs when the user supplies a key.
Company press releases are not duplicated here: they arrive as SEC 8-K
exhibits through ``sec_edgar``. GDELT (HTTP 429 on every attempt in research)
and Nasdaq RSS (terms forbid automated capture) are not implemented.

What is stored per headline: title (publisher suffix removed), link,
publisher, publication time, and which holdings it matched. Feed summaries
and article text are never stored (``Event.summary`` stays ``None``).

Relevance filter. Feeds are not specific (a Yahoo query for IBKR,GOOG returned
MSFT and Uber stories), so a headline is kept only when its title names a
held issuer: the company name with legal suffixes removed ("Interactive
Brokers Group, Inc." -> "Interactive Brokers", case-insensitive, whole words),
or the ticker as an upper-case whole word. Tickers of one or two letters, or
that are common words, count only in a ticker form (``$IT``, ``(IT)``,
``NYSE: IT``). Funds are skipped by default: their names rarely appear in
headlines and fund news is better read from SEC filings.

Dedupe. Key ``news:{sha1(normalized_url)}``; the normalized URL drops the
fragment, tracking parameters (``utm_*``, ``oc`` ...), a trailing slash and
the scheme / host case. Second pass (``collapse_near_duplicates``): headlines
whose normalized titles (lower-case, punctuation and the " - Publisher" suffix
removed) have a token-set ratio of at least 0.9 within 48 hours are one story;
the earliest is kept and the others are listed in
``payload["also_reported_by"]``. Titles shorter than three words collapse
only when identical, because a token-set ratio calls any subset a match, and
headlines about disjoint sets of holdings never collapse (templated titles
that differ only in the ticker score above 0.9). Links that are not absolute
``http(s)`` URLs are dropped.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from difflib import SequenceMatcher
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from xml.etree.ElementTree import ParseError
from zoneinfo import ZoneInfo

from defusedxml import ElementTree as SafeET

from ..i18n import Text, tr
from ..net import HostPolicy, Http, HttpError, redact
from . import NEWS_FEEDS_CONSENT
from .base import EventQuery, SourceError
from .earnings import IssuerGroup, classify_time_of_day, issuer_groups
from .models import DateStatus, Event, EventSeverity, EventType, Licence

ET = ZoneInfo("America/New_York")

SOURCE_FINNHUB = "news_finnhub"
SOURCE_GOOGLE = "news_google_rss"
SOURCE_YAHOO = "news_yahoo_rss"

FINNHUB_NEWS_URL = "https://finnhub.io/api/v1/company-news"
GOOGLE_NEWS_URL = "https://news.google.com/rss/search"
YAHOO_RSS_URL = "https://feeds.finance.yahoo.com/rss/2.0/headline"

NEAR_DUPLICATE_RATIO = 0.90
NEAR_DUPLICATE_WINDOW = timedelta(hours=48)
MIN_FUZZY_TOKENS = 3
YAHOO_BATCH = 10  # symbols per Yahoo RSS request
GOOGLE_MAX_DAYS = 30  # largest ``when:Nd`` asked of Google News

HOST_POLICIES: dict[str, HostPolicy] = {
    "news.google.com": HostPolicy(min_interval_s=2.0, max_per_minute=20),
    "feeds.finance.yahoo.com": HostPolicy(min_interval_s=2.0, max_per_minute=20),
    # finnhub.io is shared with the earnings source; its policy lives in events.earnings.
}

# Query parameters that only track the reader; dropped before hashing a URL.
_TRACKING_PARAMS = frozenset(
    {
        "oc",
        "ncid",
        "guccounter",
        "fbclid",
        "gclid",
        "mc_cid",
        "mc_eid",
        "cmpid",
        "ref",
        "src",
        "soc_src",
        "soc_trk",
        "yptr",
        ".tsrc",
    }
)
_TRACKING_PREFIXES = ("utm_", "guce_")

_LEGAL_SUFFIXES = re.compile(
    r"(?:[,\s]+(?:inc|incorporated|corp|corporation|co|company|ltd|limited|plc|llc|lp|l\.p|"
    r"n\.v|nv|s\.a|sa|ag|se|holdings?|group|class\s+[a-c]|common\s+stock|ordinary\s+shares|"
    r"ads|adr|the)\.?)+$",
    re.I,
)
_LEADING_THE = re.compile(r"^the\s+", re.I)
# Tickers that are also ordinary words; matched only in an explicit ticker form.
_WORD_TICKERS = frozenset(
    {
        "ALL", "AN", "ARE", "AT", "BE", "BIG", "CAN", "CAR", "DO", "EAT", "FOR", "FUN", "GO",
        "HAS", "IT", "KEY", "LOVE", "MAN", "NOW", "ON", "ONE", "OR", "OUT", "PLAY", "REAL",
        "SAVE", "SEE", "SO", "TRUE", "TWO", "UP", "USA", "WELL", "AI", "CEO", "EPS", "IPO",
        "ETF", "GDP", "CPI", "FED", "USD", "NEW", "BEST", "GOOD", "MOST", "NEXT", "OPEN",
    }
)  # fmt: skip

MESSAGES: dict[str, Text] = {
    "error.fetch": {
        "en": "{provider} could not be read: {reason}",
        "zh": "无法读取 {provider}：{reason}",
    },
    "error.parse": {
        "en": "{provider} returned a feed in an unexpected format: {reason}",
        "zh": "{provider} 返回的内容格式不符合预期：{reason}",
    },
    "error.refused": {
        "en": "{provider} refused the request: {reason}",
        "zh": "{provider} 拒绝了请求：{reason}",
    },
    "error.no_key": {
        "en": "{provider} needs an API key in Settings ({key})",
        "zh": "{provider} 需要先在设置中填写 API key（{key}）",
    },
    "error.all_failed": {
        "en": "{provider} could not be read for any holding: {reasons}",
        "zh": "所有持仓都无法从 {provider} 读取：{reasons}",
    },
    "note.failed": {
        "en": "{provider} could not be read for {who}: {reason}",
        "zh": "无法从 {provider} 读取 {who}：{reason}",
    },
    "note.dropped": {
        "en": "{provider}: {count} headlines did not name a holding and were dropped",
        "zh": "{provider}：{count} 条标题未提及任何持仓，已忽略",
    },
    "note.undated": {
        "en": "{provider}: {count} headlines had no usable date and were dropped",
        "zh": "{provider}：{count} 条标题没有可用的日期，已忽略",
    },
    "note.collapsed": {
        "en": "{provider}: {count} near-duplicate headlines were merged",
        "zh": "{provider}：合并了 {count} 条近似重复的标题",
    },
}


# -- headline model ------------------------------------------------------------------


@dataclass(frozen=True)
class Headline:
    """One feed item before the relevance filter."""

    title: str  # publisher suffix already removed
    url: str
    published: datetime | None  # UTC
    publisher: str | None = None
    publisher_url: str | None = None
    guid: str | None = None


# -- URL and title normalization -------------------------------------------------------


def normalize_url(url: str) -> str:
    """Canonical form of a link for hashing: lower-case scheme and host, no
    fragment, no tracking parameters, sorted query, no trailing slash."""
    parts = urlsplit(url.strip())
    scheme = (parts.scheme or "https").lower()
    if scheme == "http":
        scheme = "https"
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    port = f":{parts.port}" if parts.port and parts.port not in (80, 443) else ""
    query = sorted(
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if k.lower() not in _TRACKING_PARAMS and not k.lower().startswith(_TRACKING_PREFIXES)
    )
    path = parts.path.rstrip("/") or ""
    return urlunsplit((scheme, host + port, path, urlencode(query), ""))


def is_web_link(url: str) -> bool:
    """An absolute ``http(s)`` URL with a host and a valid port. Feed items whose
    link is anything else (``javascript:``, ``ftp:``, relative, a broken port)
    are dropped: the link is shown in pages and given to agents."""
    try:
        parts = urlsplit(url.strip())
        _ = parts.port  # raises ValueError for a non-numeric or out-of-range port
    except ValueError:
        return False
    return parts.scheme.lower() in ("http", "https") and bool(parts.hostname)


def news_dedupe_key(url: str) -> str:
    return "news:" + hashlib.sha1(normalize_url(url).encode()).hexdigest()


def strip_publisher(title: str, publisher: str | None) -> str:
    """ "Headline - Publisher" -> "Headline" when the suffix is the publisher."""
    text = title.strip()
    if publisher:
        for sep in (" - ", " | ", " – ", " — "):
            suffix = f"{sep}{publisher.strip()}"
            if text.lower().endswith(suffix.lower()):
                return text[: -len(suffix)].strip()
    return text


def normalize_title(title: str, publisher: str | None = None) -> str:
    """Lower-case, publisher suffix and punctuation removed, whitespace collapsed."""
    text = strip_publisher(title, publisher).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def token_set_ratio(a: str, b: str) -> float:
    """Token-set similarity in ``[0, 1]`` (the fuzzywuzzy definition with
    ``difflib`` ratios): compare the sorted common tokens with each side's
    common + remaining tokens and keep the best ratio."""
    ta, tb = set(a.split()), set(b.split())
    if not ta or not tb:
        return 0.0
    common = " ".join(sorted(ta & tb))
    rest_a = " ".join(sorted(ta - tb))
    rest_b = " ".join(sorted(tb - ta))
    with_a = f"{common} {rest_a}".strip()
    with_b = f"{common} {rest_b}".strip()

    def ratio(x: str, y: str) -> float:
        return SequenceMatcher(None, x, y).ratio() if x or y else 1.0

    scores = [ratio(with_a, with_b)]
    if common:
        scores += [ratio(common, with_a), ratio(common, with_b)]
    return max(scores)


def titles_match(a: str, b: str, *, threshold: float = NEAR_DUPLICATE_RATIO) -> bool:
    """Two normalized titles describe the same story (see the module docstring)."""
    if a == b:
        return bool(a)
    if len(a.split()) < MIN_FUZZY_TOKENS or len(b.split()) < MIN_FUZZY_TOKENS:
        return False
    return token_set_ratio(a, b) >= threshold


def _event_time(event: Event) -> datetime:
    if event.time is not None:
        return event.time
    return datetime.combine(event.date, datetime.min.time(), tzinfo=ET).astimezone(UTC)


def _publisher(event: Event) -> str | None:
    value = event.payload.get("publisher")
    return str(value) if value else None


def is_near_duplicate(
    a: Event,
    b: Event,
    *,
    window: timedelta = NEAR_DUPLICATE_WINDOW,
    threshold: float = NEAR_DUPLICATE_RATIO,
) -> bool:
    """Same story: published within ``window`` of each other, near-equal titles,
    and about at least one common holding when both name holdings. (Templated
    headlines that differ only in the ticker score above the threshold.)"""
    if abs(_event_time(a) - _event_time(b)) > window:
        return False
    if a.symbols and b.symbols and not set(a.symbols) & set(b.symbols):
        return False
    return titles_match(
        normalize_title(a.title, _publisher(a)),
        normalize_title(b.title, _publisher(b)),
        threshold=threshold,
    )


def also_reported_entry(event: Event) -> dict[str, Any]:
    return {
        "publisher": _publisher(event),
        "url": event.url,
        "time": _event_time(event).isoformat(),
        "source": event.source,
    }


def add_also_reported(kept: Event, other: Event) -> Event:
    """``kept`` with ``other`` recorded in ``payload["also_reported_by"]`` (once)."""
    entries = list(kept.payload.get("also_reported_by") or [])
    entry = also_reported_entry(other)
    if all(e.get("url") != entry["url"] for e in entries) and entry["url"] != kept.url:
        entries.append(entry)
    symbols = list(dict.fromkeys([*kept.symbols, *other.symbols]))
    return kept.model_copy(
        update={"payload": {**kept.payload, "also_reported_by": entries}, "symbols": symbols}
    )


def collapse_near_duplicates(
    events: Iterable[Event],
    *,
    window: timedelta = NEAR_DUPLICATE_WINDOW,
    threshold: float = NEAR_DUPLICATE_RATIO,
) -> list[Event]:
    """Collapse same-story headlines (pure). Items are taken earliest first; each
    later one that matches a kept item within ``window`` is folded into it. Items
    with the same key are merged too. Non-news events pass through unchanged."""
    items = list(events)
    others = [e for e in items if e.type is not EventType.NEWS]
    news = sorted(
        (e for e in items if e.type is EventType.NEWS),
        key=lambda e: (_event_time(e), e.dedupe_key),
    )
    kept: list[Event] = []
    for event in news:
        for i, existing in enumerate(kept):
            if existing.dedupe_key == event.dedupe_key or is_near_duplicate(
                existing, event, window=window, threshold=threshold
            ):
                kept[i] = add_also_reported(existing, event)
                break
        else:
            kept.append(event)
    return others + kept


# -- relevance -------------------------------------------------------------------------


def clean_company_name(name: str | None) -> str | None:
    """Company name as headlines write it, or ``None`` if too short to match on.

    "Interactive Brokers Group, Inc." -> "Interactive Brokers"; "Alphabet Inc." ->
    "Alphabet"; "The Coca-Cola Company" -> "Coca-Cola"."""
    if not name:
        return None
    text = re.sub(r"\s+", " ", name).strip().rstrip(".,")
    previous = None
    while previous != text:
        previous = text
        text = _LEGAL_SUFFIXES.sub("", text).strip().rstrip(".,").strip()
    text = _LEADING_THE.sub("", text).strip()
    return text if len(text) >= 3 else None


@dataclass
class _Target:
    group: IssuerGroup
    name: str | None
    name_re: re.Pattern[str] | None
    ticker_res: list[re.Pattern[str]]


def _ticker_patterns(ticker: str) -> list[re.Pattern[str]]:
    variants = {ticker, ticker.replace("-", "."), ticker.replace(".", "-")}
    patterns = []
    for variant in sorted(variants):
        esc = re.escape(variant)
        explicit = (
            rf"(?:\${esc}(?![\w.-])|\({esc}\)|(?:NYSE|NASDAQ|Nasdaq|NYSEARCA|AMEX|OTC)\s*:\s*{esc}"
            rf"(?![\w.-]))"
        )
        if len(variant.replace(".", "").replace("-", "")) <= 2 or variant in _WORD_TICKERS:
            patterns.append(re.compile(explicit))
        else:
            patterns.append(re.compile(rf"(?<![\w$.-])\$?{esc}(?![\w-]|\.\w)"))
    return patterns


class RelevanceFilter:
    """Decides which held issuers a headline is about (see the module docstring)."""

    def __init__(self, groups: Sequence[IssuerGroup], names: Mapping[str, str | None]):
        self.targets: list[_Target] = []
        for group in groups:
            name = None
            for symbol in group.symbols:
                name = clean_company_name(names.get(symbol))
                if name:
                    break
            name_re = (
                re.compile(rf"(?<!\w){re.escape(name)}(?:'s|’s)?(?!\w)", re.I) if name else None
            )
            tickers = [p for s in group.symbols for p in _ticker_patterns(s)]
            self.targets.append(_Target(group, name, name_re, tickers))

    def match(self, title: str) -> list[tuple[IssuerGroup, str]]:
        """``[(group, "name" | "ticker"), ...]`` in the order of ``groups``."""
        found: list[tuple[IssuerGroup, str]] = []
        for target in self.targets:
            if target.name_re is not None and target.name_re.search(title):
                found.append((target.group, "name"))
            elif any(p.search(title) for p in target.ticker_res):
                found.append((target.group, "ticker"))
        return found

    def name_for(self, group: IssuerGroup) -> str | None:
        return next((t.name for t in self.targets if t.group is group), None)


def _names(query: EventQuery) -> dict[str, str | None]:
    return {symbol: (info.name if info else None) for symbol, info in query.info.items()}


# -- RSS parsing ----------------------------------------------------------------------


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _rss_time(text: str | None) -> datetime | None:
    if not text or not text.strip():
        return None
    try:
        moment = parsedate_to_datetime(text.strip())
    except (TypeError, ValueError, IndexError):
        try:
            moment = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)


def parse_rss(content: bytes | str) -> list[Headline]:
    """RSS 2.0 ``<item>`` elements -> headlines. Reads ``title``, ``link``,
    ``pubDate``, ``guid`` and ``<source url=...>``; ``description`` is ignored on
    purpose. Raises ``ValueError`` when the document is not an RSS feed."""
    try:
        root = SafeET.fromstring(content)
    except (ParseError, ValueError) as exc:
        raise ValueError(f"not XML ({exc})") from None
    if _local(root.tag).lower() not in {"rss", "rdf"}:
        raise ValueError(f"root element is <{_local(root.tag)}>, not <rss>")
    channel = next((c for c in root if _local(c.tag) == "channel"), None)
    if channel is None:
        raise ValueError("no <channel>")
    out: list[Headline] = []
    for item in channel.iter():
        if _local(item.tag) != "item":
            continue
        fields: dict[str, Any] = {}
        for child in item:
            tag = _local(child.tag)
            if tag == "source":
                fields["publisher"] = (child.text or "").strip() or None
                fields["publisher_url"] = child.get("url") or None
            elif tag in {"title", "link", "pubDate", "guid"}:
                fields[tag] = (child.text or "").strip()
        title, link = fields.get("title"), fields.get("link")
        if not title or not link or not is_web_link(link):
            continue
        publisher = fields.get("publisher")
        out.append(
            Headline(
                title=strip_publisher(title, publisher),
                url=link,
                published=_rss_time(fields.get("pubDate")),
                publisher=publisher,
                publisher_url=fields.get("publisher_url"),
                guid=fields.get("guid") or None,
            )
        )
    return out


def _host(url: str) -> str | None:
    host = (urlsplit(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host or None


# -- the shared source logic ------------------------------------------------------------


class _NewsSource:
    """Relevance filtering, windowing and event building shared by every feed."""

    name: str
    provider: str
    requires_consent: bool
    requires_key: str | None = None
    licence: Licence = Licence.UNKNOWN

    def __init__(self, http: Http, *, lang: str = "en", skip_funds: bool = True):
        self._http = http
        self.lang = lang
        self.skip_funds = skip_funds
        self.last_notes: list[str] = []
        self.last_partial = False

    def _reset(self) -> None:
        self.last_notes = []
        self.last_partial = False

    def _fetch_error(self, exc: HttpError) -> SourceError:
        return SourceError(
            tr(MESSAGES["error.fetch"], self.lang, provider=self.provider, reason=str(exc)),
            retryable=exc.retryable,
        )

    def _parse_error(self, reason: str) -> SourceError:
        return SourceError(
            tr(MESSAGES["error.parse"], self.lang, provider=self.provider, reason=reason),
            retryable=False,
        )

    def build_events(
        self,
        headlines: Iterable[Headline],
        query: EventQuery,
        relevance: RelevanceFilter,
        *,
        queried: IssuerGroup | None = None,
        feed_query: str | None = None,
    ) -> list[Event]:
        """Filter, window and convert headlines (pure). ``queried`` is the issuer
        the feed was asked about; it is the primary symbol when it matches."""
        events: list[Event] = []
        dropped = undated = 0
        for item in headlines:
            if item.published is None:
                undated += 1
                continue
            matches = relevance.match(item.title)
            if not matches:
                dropped += 1
                continue
            local = item.published.astimezone(ET)
            if not (query.start <= local.date() <= query.end):
                continue
            ordered = sorted(matches, key=lambda m: m[0] is not queried)
            symbols = list(dict.fromkeys(s for group, _ in ordered for s in group.symbols))
            publisher = item.publisher or _host(item.url)
            payload: dict[str, Any] = {
                "provider": self.name,
                "publisher": publisher,
                "publisher_url": item.publisher_url,
                "matched": {group.primary: how for group, how in ordered},
                "also_reported_by": [],
            }
            if feed_query:
                payload["feed_query"] = feed_query
            events.append(
                Event.build(
                    dedupe_key=news_dedupe_key(item.url),
                    type=EventType.NEWS,
                    subtype="headline",
                    severity=EventSeverity.INFO,
                    symbol=ordered[0][0].primary,
                    symbols=symbols,
                    cik=ordered[0][0].cik if len(ordered) == 1 else None,
                    date=local.date(),
                    time=item.published,
                    time_of_day=classify_time_of_day(local.time()),
                    date_status=DateStatus.OCCURRED,
                    title=item.title,
                    url=item.url,
                    source=self.name,
                    source_ref=item.guid,
                    licence=self.licence,
                    payload=payload,
                )
            )
        if dropped:
            self.last_notes.append(
                tr(MESSAGES["note.dropped"], self.lang, provider=self.provider, count=dropped)
            )
        if undated:
            self.last_notes.append(
                tr(MESSAGES["note.undated"], self.lang, provider=self.provider, count=undated)
            )
        return events

    def _finish(self, events: list[Event]) -> list[Event]:
        collapsed = collapse_near_duplicates(events)
        merged = len(events) - len(collapsed)
        if merged:
            self.last_notes.append(
                tr(MESSAGES["note.collapsed"], self.lang, provider=self.provider, count=merged)
            )
        return sorted(collapsed, key=lambda e: (_event_time(e), e.dedupe_key))

    def _per_group(
        self,
        query: EventQuery,
        fetch_one: Callable[[IssuerGroup, RelevanceFilter], list[Event]],
    ) -> list[Event]:
        """Run ``fetch_one`` per issuer; one failing issuer is a note, all failing
        is a ``SourceError``."""
        groups = issuer_groups(query, skip_funds=self.skip_funds)
        relevance = RelevanceFilter(groups, _names(query))
        events: list[Event] = []
        failures: list[str] = []
        for group in groups:
            try:
                events.extend(fetch_one(group, relevance))
            except SourceError as exc:
                failures.append(group.label)
                self.last_notes.append(
                    tr(
                        MESSAGES["note.failed"],
                        self.lang,
                        provider=self.provider,
                        who=group.label,
                        reason=str(exc),
                    )
                )
        if groups and len(failures) == len(groups):
            raise SourceError(
                tr(
                    MESSAGES["error.all_failed"],
                    self.lang,
                    provider=self.provider,
                    reasons=" ".join(self.last_notes),
                ),
                retryable=True,
            )
        self.last_partial = bool(failures)
        return self._finish(events)


# -- Google News RSS (opt-in) ---------------------------------------------------------------


class GoogleNewsSource(_NewsSource):
    """Google News RSS search, one request per held issuer, by company name
    (``"Interactive Brokers" when:7d``); falls back to ``"TICKER" stock`` when no
    name is known. Links are Google redirect URLs, not publisher URLs."""

    name = SOURCE_GOOGLE
    provider = "Google News RSS"
    requires_consent = True
    consent_setting = NEWS_FEEDS_CONSENT

    def search_query(self, group: IssuerGroup, name: str | None, query: EventQuery) -> str:
        days = min(max((query.today - query.start).days, 1), GOOGLE_MAX_DAYS)
        subject = f'"{name}"' if name else f'"{group.primary}" stock'
        return f"{subject} when:{days}d"

    def fetch(self, query: EventQuery) -> list[Event]:
        self._reset()

        def one(group: IssuerGroup, relevance: RelevanceFilter) -> list[Event]:
            q = self.search_query(group, relevance.name_for(group), query)
            try:
                content = self._http.get_bytes(
                    GOOGLE_NEWS_URL,
                    params={"q": q, "hl": "en-US", "gl": "US", "ceid": "US:en"},
                )
            except HttpError as exc:
                raise self._fetch_error(exc) from None
            try:
                headlines = parse_rss(content)
            except ValueError as exc:
                raise self._parse_error(str(exc)) from None
            return self.build_events(headlines, query, relevance, queried=group, feed_query=q)

        return self._per_group(query, one)


# -- Yahoo Finance RSS (opt-in) ----------------------------------------------------------------


class YahooNewsSource(_NewsSource):
    """Yahoo Finance headline RSS for all held issuers, ``YAHOO_BATCH`` tickers per
    request. Items are often about other companies; the relevance filter decides."""

    name = SOURCE_YAHOO
    provider = "Yahoo Finance RSS"
    requires_consent = True
    consent_setting = NEWS_FEEDS_CONSENT

    def fetch(self, query: EventQuery) -> list[Event]:
        self._reset()
        groups = issuer_groups(query, skip_funds=self.skip_funds)
        relevance = RelevanceFilter(groups, _names(query))
        tickers = [g.primary for g in groups]
        batches = [tickers[i : i + YAHOO_BATCH] for i in range(0, len(tickers), YAHOO_BATCH)]
        events: list[Event] = []
        failures = 0
        for batch in batches:
            symbols = ",".join(batch)
            try:
                content = self._http.get_bytes(
                    YAHOO_RSS_URL, params={"s": symbols, "region": "US", "lang": "en-US"}
                )
                headlines = parse_rss(content)
            except HttpError as exc:
                failures += 1
                self.last_notes.append(
                    tr(
                        MESSAGES["note.failed"],
                        self.lang,
                        provider=self.provider,
                        who=symbols,
                        reason=str(exc),
                    )
                )
                continue
            except ValueError as exc:
                failures += 1
                self.last_notes.append(
                    tr(
                        MESSAGES["note.failed"],
                        self.lang,
                        provider=self.provider,
                        who=symbols,
                        reason=str(exc),
                    )
                )
                continue
            events.extend(self.build_events(headlines, query, relevance, feed_query=symbols))
        if batches and failures == len(batches):
            raise SourceError(
                tr(
                    MESSAGES["error.all_failed"],
                    self.lang,
                    provider=self.provider,
                    reasons=" ".join(self.last_notes),
                ),
                retryable=True,
            )
        self.last_partial = failures > 0
        return self._finish(events)


# -- Finnhub company news (keyed) -----------------------------------------------------------


def parse_finnhub_news(data: Any) -> list[Headline]:
    """Finnhub ``CompanyNews`` list -> headlines (``headline``, ``url``,
    ``datetime`` epoch seconds, ``source``, ``id``); ``summary`` and ``image`` are
    not read. Raises ``ValueError`` when the answer is not such a list."""
    if not isinstance(data, list):
        raise ValueError("answer is not a list")
    out: list[Headline] = []
    for row in data:
        if not isinstance(row, dict):
            raise ValueError("item is not an object")
        title = str(row.get("headline") or "").strip()
        url = str(row.get("url") or "").strip()
        if not title or not url or not is_web_link(url):
            continue
        stamp = row.get("datetime")
        published = None
        if isinstance(stamp, int | float) and not isinstance(stamp, bool) and stamp > 0:
            published = datetime.fromtimestamp(float(stamp), UTC)
        publisher = str(row.get("source") or "").strip() or None
        out.append(
            Headline(
                title=strip_publisher(title, publisher),
                url=url,
                published=published,
                publisher=publisher,
                guid=str(row["id"]) if row.get("id") is not None else None,
            )
        )
    return out


class FinnhubNewsSource(_NewsSource):
    """Finnhub ``/company-news`` per held issuer (user key; free plan 60 calls a
    minute, personal use, North American companies only)."""

    name = SOURCE_FINNHUB
    provider = "Finnhub"
    requires_consent = False
    requires_key = "finnhub"
    licence = Licence.PERSONAL_USE

    def __init__(self, http: Http, api_key: str = "", *, lang: str = "en", skip_funds: bool = True):
        super().__init__(http, lang=lang, skip_funds=skip_funds)
        self._key = (api_key or "").strip()
        if self._key:
            http.add_secret(self._key)

    def _safe(self, text: str) -> str:
        return redact(text, (self._key,) if self._key else ())

    def fetch(self, query: EventQuery) -> list[Event]:
        self._reset()
        if not self._key:
            raise SourceError(
                tr(MESSAGES["error.no_key"], self.lang, provider=self.provider, key="finnhub"),
                retryable=False,
            )
        start = query.start
        end = min(query.end, query.today)
        if end < start:
            return []

        def one(group: IssuerGroup, relevance: RelevanceFilter) -> list[Event]:
            try:
                data = self._http.get_json(
                    FINNHUB_NEWS_URL,
                    params={
                        "symbol": group.primary,
                        "from": start.isoformat(),
                        "to": end.isoformat(),
                        "token": self._key,
                    },
                )
            except HttpError as exc:
                raise SourceError(
                    tr(
                        MESSAGES["error.fetch"],
                        self.lang,
                        provider=self.provider,
                        reason=self._safe(str(exc)),
                    ),
                    retryable=exc.retryable,
                ) from None
            if isinstance(data, dict) and "error" in data:
                raise SourceError(
                    tr(
                        MESSAGES["error.refused"],
                        self.lang,
                        provider=self.provider,
                        reason=self._safe(str(data["error"])),
                    ),
                    retryable=False,
                )
            try:
                headlines = parse_finnhub_news(data)
            except ValueError as exc:
                raise self._parse_error(str(exc)) from None
            return self.build_events(headlines, query, relevance, queried=group)

        return self._per_group(query, one)


# -- wiring -------------------------------------------------------------------------------


def build_news_sources(
    http: Http, api_keys: Mapping[str, str] | None = None, *, lang: str = "en"
) -> list[FinnhubNewsSource | GoogleNewsSource | YahooNewsSource]:
    """Every news source. Finnhub is always listed (the service skips it without a
    key, and the settings page can say why); the RSS feeds need consent."""
    key = ((api_keys or {}).get("finnhub") or "").strip()
    return [
        FinnhubNewsSource(http, key, lang=lang),
        GoogleNewsSource(http, lang=lang),
        YahooNewsSource(http, lang=lang),
    ]


def install_host_policies(http: Http) -> None:
    for host, policy in HOST_POLICIES.items():
        http.set_policy(host, policy)
