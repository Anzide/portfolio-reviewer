"""Headline sources. Feeds are synthetic: shaped like Google News RSS, Yahoo
Finance RSS and Finnhub ``/company-news`` (checked 2026-12-12) with made-up
companies, headlines and dates in 2031."""

from datetime import UTC, date, datetime, timedelta

import httpx
import pytest

from portfolio_reviewer.events.base import EventQuery, EventSource, SourceError
from portfolio_reviewer.events.earnings import IssuerGroup
from portfolio_reviewer.events.models import Event, EventSeverity, EventType, Licence, TimeOfDay
from portfolio_reviewer.events.news import (
    FinnhubNewsSource,
    GoogleNewsSource,
    RelevanceFilter,
    YahooNewsSource,
    build_news_sources,
    clean_company_name,
    collapse_near_duplicates,
    news_dedupe_key,
    normalize_title,
    normalize_url,
    parse_finnhub_news,
    parse_rss,
    strip_publisher,
    titles_match,
    token_set_ratio,
)
from portfolio_reviewer.marketdata.base import Provenance, SecurityInfo
from portfolio_reviewer.net import Http

TODAY = date(2031, 3, 14)


def info(symbol: str, name: str, *, cik: str | None = None, quote_type: str = "EQUITY"):
    return SecurityInfo(
        symbol=symbol,
        name=name,
        quote_type=quote_type,
        cik=cik,
        provenance=Provenance(source="test", fetched_at=datetime(2031, 3, 1, tzinfo=UTC)),
    )


def query(infos: list[SecurityInfo], *, back: int = 7) -> EventQuery:
    return EventQuery(
        symbols=[i.symbol for i in infos],
        info={i.symbol: i for i in infos},
        start=TODAY - timedelta(days=back),
        end=TODAY + timedelta(days=14),
        today=TODAY,
    )


def mock_http(handler, seen: list | None = None) -> Http:
    def wrapped(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return handler(request)

    return Http(transport=httpx.MockTransport(wrapped), sleep=lambda s: None)


def rss(items: list[str]) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel>'
        "<title>feed</title>" + "".join(items) + "</channel></rss>"
    )


def item(title: str, link: str, pub: str | None, publisher: str | None = None) -> str:
    parts = [f"<title>{title}</title>", f"<link>{link}</link>", f"<guid>{link[-6:]}</guid>"]
    if pub:
        parts.append(f"<pubDate>{pub}</pubDate>")
    parts.append(
        "<description>&lt;p&gt;Article body that must never be stored.&lt;/p&gt;</description>"
    )
    if publisher:
        host = publisher.lower().replace(" ", "")
        parts.append(f'<source url="https://{host}.example">{publisher}</source>')
    return "<item>" + "".join(parts) + "</item>"


# -- normalization -----------------------------------------------------------------------


def test_normalize_url_and_key():
    raw = "HTTP://WWW.Example.com/a/b/?utm_source=x&b=2&a=1&oc=5#frag"
    assert normalize_url(raw) == "https://example.com/a/b?a=1&b=2"
    assert news_dedupe_key(raw) == news_dedupe_key("https://example.com/a/b?b=2&a=1")
    assert news_dedupe_key(raw).startswith("news:") and len(news_dedupe_key(raw)) == 45
    assert news_dedupe_key("https://example.com/a?id=1") != news_dedupe_key(
        "https://example.com/a?id=2"
    )


def test_titles():
    assert strip_publisher("Big news - Daily Ledger", "Daily Ledger") == "Big news"
    assert strip_publisher("Big news - Daily Ledger", None) == "Big news - Daily Ledger"
    assert normalize_title("Example's CEO: \"We're fine\" - Daily Ledger", "Daily Ledger") == (
        "example s ceo we re fine"
    )
    assert token_set_ratio("a b c", "c b a") == 1.0
    assert titles_match(
        "example brokers adds overnight trading", "example brokers adds overnight trading hours"
    )
    assert not titles_match("example brokers", "example brokers falls")  # under three words
    assert titles_match("example brokers", "example brokers")
    assert not titles_match(
        "example brokers adds overnight trading", "example brokers cuts margin rates"
    )


def news_event(url: str, title: str, at: datetime, publisher: str, symbols=("EXBR",)) -> Event:
    return Event.build(
        dedupe_key=news_dedupe_key(url),
        type=EventType.NEWS,
        symbol=symbols[0],
        symbols=list(symbols),
        date=at.date(),
        time=at,
        title=title,
        url=url,
        source="news_test",
        payload={"publisher": publisher, "also_reported_by": []},
    )


def test_collapse_near_duplicates_keeps_the_earliest():
    t0 = datetime(2031, 3, 10, 14, tzinfo=UTC)
    first = news_event("https://a.example/1", "Example Brokers adds overnight trading", t0, "A")
    later = news_event(
        "https://b.example/2",
        "Example Brokers adds overnight trading hours",
        t0 + timedelta(hours=10),
        "B",
        symbols=("EXBR", "EXBX"),
    )
    far = news_event(
        "https://c.example/3", "Example Brokers adds overnight trading", t0 + timedelta(days=3), "C"
    )
    other = news_event("https://d.example/4", "Example Brokers cuts margin rates", t0, "D")
    out = collapse_near_duplicates([later, far, first, other])
    assert len(out) == 3
    kept = next(e for e in out if e.url == "https://a.example/1")
    assert kept.payload["also_reported_by"] == [
        {
            "publisher": "B",
            "url": "https://b.example/2",
            "time": "2031-03-11T00:00:00+00:00",
            "source": "news_test",
        }
    ]
    assert kept.symbols == ["EXBR", "EXBX"]
    assert any(e.url == "https://c.example/3" for e in out)  # outside 48 hours


# -- relevance ------------------------------------------------------------------------------


def test_clean_company_name():
    assert clean_company_name("Interactive Brokers Group, Inc.") == "Interactive Brokers"
    assert clean_company_name("Alphabet Inc.") == "Alphabet"
    assert clean_company_name("The Coca-Cola Company") == "Coca-Cola"
    assert clean_company_name("AB Inc.") is None
    assert clean_company_name(None) is None


def test_relevance_filter_names_and_tickers():
    groups = [
        IssuerGroup("EXBR", ["EXBR"], None),
        IssuerGroup("IT", ["IT"], None),
        IssuerGroup("F", ["F"], None),
    ]
    rf = RelevanceFilter(groups, {"EXBR": "Example Brokers Group, Inc.", "IT": None, "F": None})

    def hits(title: str) -> list[tuple[str, str]]:
        return [(g.primary, how) for g, how in rf.match(title)]

    assert hits("example brokers wins award") == [("EXBR", "name")]
    assert hits("Example Brokers's quarter") == [("EXBR", "name")]
    assert hits("EXBR shares jump") == [("EXBR", "ticker")]
    assert hits("exbr shares jump") == []
    assert hits("EXBRX fund launches") == []
    assert hits("IT spending rises") == []
    assert hits("Gartner (IT) beats estimates") == [("IT", "ticker")]
    assert hits("Why $IT fell") == [("IT", "ticker")]
    assert hits("F-150 recall widens") == []
    assert hits("Carmaker NYSE: F slips") == [("F", "ticker")]


# -- parsing -----------------------------------------------------------------------------------


def test_parse_rss_reads_headline_fields_only():
    body = rss(
        [
            item(
                "Example Brokers adds overnight trading - Daily Ledger",
                "https://news.google.com/rss/articles/CBMiAAA1?oc=5",
                "Tue, 11 Mar 2031 03:00:00 GMT",
                "Daily Ledger",
            ),
            item("No link", "", "Tue, 11 Mar 2031 03:00:00 GMT"),
        ]
    )
    headlines = parse_rss(body.encode())
    assert len(headlines) == 1
    h = headlines[0]
    assert h.title == "Example Brokers adds overnight trading"
    assert h.publisher == "Daily Ledger" and h.publisher_url == "https://dailyledger.example"
    assert h.published == datetime(2031, 3, 11, 3, tzinfo=UTC)
    assert not hasattr(h, "summary")
    for bad in (b"<html><body>blocked</body></html>", b"not xml", b"<rss><nochannel/></rss>"):
        with pytest.raises(ValueError):
            parse_rss(bad)


def test_parse_finnhub_news():
    rows = [
        {
            "category": "company",
            "datetime": 1931000000,
            "headline": "Example Brokers expands",
            "id": 123,
            "image": "",
            "related": "EXBR",
            "source": "Daily Ledger",
            "summary": "long text",
            "url": "https://dailyledger.example/x",
        },
        {"headline": "", "url": "https://x.example"},
    ]
    out = parse_finnhub_news(rows)
    assert len(out) == 1 and out[0].guid == "123"
    assert out[0].published == datetime.fromtimestamp(1931000000, UTC)
    with pytest.raises(ValueError):
        parse_finnhub_news({"error": "x"})


# -- sources -----------------------------------------------------------------------------------

GOOGLE_FEED = rss(
    [
        item(
            "Example Brokers adds overnight trading - Daily Ledger",
            "https://news.google.com/rss/articles/CBMiAAA1?oc=5",
            "Tue, 11 Mar 2031 03:00:00 GMT",
            "Daily Ledger",
        ),
        item(
            "Example Brokers adds overnight trading hours - Market Wire",
            "https://news.google.com/rss/articles/CBMiAAA2?oc=5",
            "Tue, 11 Mar 2031 13:00:00 GMT",
            "Market Wire",
        ),
        item(
            "Software giant and ride-hailing app rise - Market Wire",
            "https://news.google.com/rss/articles/CBMiAAA3?oc=5",
            "Tue, 11 Mar 2031 13:00:00 GMT",
            "Market Wire",
        ),
        item(
            "Example Brokers names new CFO - Market Wire",
            "https://news.google.com/rss/articles/CBMiAAA4?oc=5",
            None,
            "Market Wire",
        ),
        item(
            "Example Brokers old story - Market Wire",
            "https://news.google.com/rss/articles/CBMiAAA5?oc=5",
            "Sat, 01 Feb 2031 13:00:00 GMT",
            "Market Wire",
        ),
    ]
)


def test_google_news_source():
    seen: list[httpx.Request] = []
    http = mock_http(lambda r: httpx.Response(200, text=GOOGLE_FEED), seen)
    source = GoogleNewsSource(http)
    assert isinstance(source, EventSource)
    assert source.requires_consent is True
    fund = info("EXFD", "Example Index Fund", quote_type="ETF")
    events = source.fetch(query([info("EXBR", "Example Brokers Group, Inc."), fund]))
    assert len(seen) == 1  # funds are skipped
    assert seen[0].url.params["q"] == '"Example Brokers" when:7d'
    assert seen[0].url.params["ceid"] == "US:en"
    assert len(events) == 1
    e = events[0]
    assert e.type is EventType.NEWS and e.severity is EventSeverity.INFO
    assert e.dedupe_key == news_dedupe_key("https://news.google.com/rss/articles/CBMiAAA1")
    assert e.title == "Example Brokers adds overnight trading"
    assert e.summary is None
    assert e.symbol == "EXBR" and e.symbols == ["EXBR"]
    # 03:00 UTC on 11 March is 23:00 New York time on 10 March (EDT).
    assert e.date == date(2031, 3, 10) and e.time_of_day is TimeOfDay.AMC
    assert e.payload["publisher"] == "Daily Ledger"
    assert e.payload["matched"] == {"EXBR": "name"}
    assert [x["publisher"] for x in e.payload["also_reported_by"]] == ["Market Wire"]
    assert "Article body" not in e.model_dump_json()
    notes = " ".join(source.last_notes)
    assert "1 headlines did not name a holding" in notes
    assert "1 headlines had no usable date" in notes
    assert "1 near-duplicate headlines were merged" in notes


def test_google_news_share_classes_fan_out():
    feed = rss(
        [
            item(
                "Alphabet unveils a new chip - Daily Ledger",
                "https://news.google.com/rss/articles/Z1",
                "Wed, 12 Mar 2031 15:00:00 GMT",
                "Daily Ledger",
            )
        ]
    )
    seen: list[httpx.Request] = []
    http = mock_http(lambda r: httpx.Response(200, text=feed), seen)
    infos = [
        info("GOOG", "Alphabet Inc.", cik="0001652044"),
        info("GOOGL", "Alphabet Inc.", cik="0001652044"),
    ]
    events = GoogleNewsSource(http).fetch(query(infos))
    assert len(seen) == 1  # one issuer, one request
    assert [(e.symbol, e.symbols, e.cik) for e in events] == [
        ("GOOG", ["GOOG", "GOOGL"], "0001652044")
    ]


def test_yahoo_news_source_batches_and_partial_failure():
    seen: list[httpx.Request] = []
    infos = [info(f"EXA{chr(65 + i)}", f"Example {chr(65 + i)}lpha Corp") for i in range(12)]

    def handler(request: httpx.Request) -> httpx.Response:
        if "EXAK" in request.url.params["s"]:
            return httpx.Response(403)  # Yahoo answers 403/429 to clients it blocks
        return httpx.Response(
            200,
            text=rss(
                [
                    item(
                        "EXAB beats estimates",
                        "https://finance.yahoo.example/n1?.tsrc=rss",
                        "Wed, 12 Mar 2031 15:00:00 GMT",
                    )
                ]
            ),
        )

    source = YahooNewsSource(mock_http(handler, seen))
    assert source.requires_consent is True
    events = source.fetch(query(infos))
    assert [len(r.url.params["s"].split(",")) for r in seen] == [10, 2]
    assert [e.symbol for e in events] == ["EXAB"]
    assert events[0].payload["publisher"] == "finance.yahoo.example"
    assert source.last_partial is True
    with pytest.raises(SourceError, match="could not be read for any holding"):
        YahooNewsSource(mock_http(lambda r: httpx.Response(403))).fetch(query(infos[:2]))


def test_finnhub_news_source_key_handling():
    key = "finnhubkey123456"
    infos = [info("EXBR", "Example Brokers Group, Inc.")]
    with pytest.raises(SourceError, match="needs an API key"):
        FinnhubNewsSource(mock_http(lambda r: httpx.Response(200, json=[]))).fetch(query(infos))

    seen: list[httpx.Request] = []
    rows = [
        {
            "category": "company",
            "datetime": int(datetime(2031, 3, 12, 15, tzinfo=UTC).timestamp()),
            "headline": "Example Brokers expands in Asia",
            "id": 7,
            "image": "",
            "related": "EXBR",
            "source": "Daily Ledger",
            "summary": "long text",
            "url": "https://dailyledger.example/x",
        },
    ]
    source = FinnhubNewsSource(mock_http(lambda r: httpx.Response(200, json=rows), seen), key)
    assert source.requires_key == "finnhub" and source.requires_consent is False
    events = source.fetch(query(infos))
    assert seen[0].url.params["symbol"] == "EXBR"
    assert seen[0].url.params["from"] == "2031-03-07" and seen[0].url.params["to"] == "2031-03-14"
    assert [e.title for e in events] == ["Example Brokers expands in Asia"]
    assert events[0].licence is Licence.PERSONAL_USE and events[0].summary is None
    assert events[0].source_ref == "7"

    with pytest.raises(SourceError) as exc:
        FinnhubNewsSource(mock_http(lambda r: httpx.Response(500)), key).fetch(query(infos))
    assert key not in str(exc.value)
    refused = mock_http(lambda r: httpx.Response(200, json={"error": f"Invalid API key {key}"}))
    with pytest.raises(SourceError) as exc:
        FinnhubNewsSource(refused, key).fetch(query(infos))
    assert key not in str(exc.value) and "refused" in str(exc.value)


def test_build_news_sources():
    http = Http(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    sources = build_news_sources(http, {"finnhub": "k" * 16})
    assert [s.name for s in sources] == ["news_finnhub", "news_google_rss", "news_yahoo_rss"]
    assert [s.requires_consent for s in sources] == [False, True, True]


# -- link schemes and story grouping -----------------------------------------------------------


def test_links_that_are_not_http_are_dropped():
    # A feed link with a non-numeric port made urlsplit().port raise inside the
    # dedupe key and failed the whole source; a javascript: link must never be
    # stored as an event URL (it ends up in pages and prompts).
    pub = "Wed, 12 Mar 2031 15:00:00 GMT"
    body = rss(
        [
            item("Example Brokers wins award", "javascript:alert(1)", pub),
            item("Example Brokers opens office", "https://news.example:abc/x", pub),
            item("Example Brokers hires CFO", "ftp://files.example/a", pub),
            item("Example Brokers adds trading hours", "https://news.example/ok", pub),
        ]
    )
    headlines = parse_rss(body)
    assert [h.url for h in headlines] == ["https://news.example/ok"]
    data = [
        {"headline": "Example Brokers wins", "url": "javascript:alert(1)", "datetime": 1931785200},
        {"headline": "Example Brokers grows", "url": "https://x.example/1", "datetime": 1931785200},
    ]
    assert [h.url for h in parse_finnhub_news(data)] == ["https://x.example/1"]

    http = mock_http(lambda r: httpx.Response(200, text=body))
    events = GoogleNewsSource(http).fetch(
        query([info("EXBR", "Example Brokers Group, Inc.", cik="0000000001")])
    )
    assert [e.url for e in events] == ["https://news.example/ok"]


def test_same_template_about_different_issuers_is_not_one_story():
    # "EXBR stock rises after earnings beat" and "SMPL stock rises ..." score 0.925
    # on the token-set ratio, but they are about different holdings: folding them
    # would show one company's headline under the other.
    at = datetime(2031, 3, 12, 14, tzinfo=UTC)

    def headline(url, title, symbol, when):
        return Event.build(
            dedupe_key=news_dedupe_key(url),
            type=EventType.NEWS,
            symbol=symbol,
            date=when.date(),
            time=when,
            title=title,
            url=url,
            source="news_test",
            payload={"publisher": "Wire", "also_reported_by": []},
        )

    a = headline("https://a.example/1", "EXBR stock rises after earnings beat", "EXBR", at)
    b = headline(
        "https://b.example/2",
        "SMPL stock rises after earnings beat",
        "SMPL",
        at + timedelta(hours=1),
    )
    assert titles_match(normalize_title(a.title), normalize_title(b.title))  # the titles alone
    out = collapse_near_duplicates([a, b])
    assert [(e.url, e.symbols) for e in out] == [
        ("https://a.example/1", ["EXBR"]),
        ("https://b.example/2", ["SMPL"]),
    ]
    # Same story about the same holding still collapses.
    c = headline(
        "https://c.example/3",
        "EXBR stock rises after earnings beat",
        "EXBR",
        at + timedelta(hours=2),
    )
    out = collapse_near_duplicates([a, c])
    assert len(out) == 1 and out[0].payload["also_reported_by"][0]["url"] == "https://c.example/3"
