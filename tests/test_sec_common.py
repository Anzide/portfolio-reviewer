"""SecClient: fair-access rules, maps, submissions, documents, text extraction.

All fixtures are synthetic (made-up issuers and values), shaped like the real
EDGAR responses described in data/research/events-sources.md section 2.
"""

import json
from datetime import UTC, date, datetime, timedelta

import httpx
import pytest

from portfolio_reviewer.net import Http
from portfolio_reviewer.sec_common import (
    TEXT_CACHE_MAX_CHARS,
    SecClient,
    SecContactMissing,
    SecError,
    SecNotFound,
    SecUnavailable,
    SecUrlRejected,
    canonical_form,
    cap_text,
    fetch_filing_text,
    filing_index_url,
    html_to_text,
    normalize_cik,
    normalize_ticker,
    parse_filing_index,
    raw_document_name,
)
from portfolio_reviewer.store.db import Store

CONTACT = "tester@example.org"


class FakeTime:
    def __init__(self):
        self.now = 1000.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class FakeSec:
    """Routes requests by URL (without query) to canned responses."""

    def __init__(self, routes: dict, fake: FakeTime):
        self.routes = dict(routes)
        self.fake = fake
        self.requests: list[httpx.Request] = []
        self.times: list[float] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        self.times.append(self.fake.now)
        url = str(request.url).split("?", 1)[0]
        route = self.routes.get(url)
        if route is None:
            return httpx.Response(404, text="Not Found")
        status, body = route if isinstance(route, tuple) else (200, route)
        if isinstance(body, (dict, list)):
            return httpx.Response(status, json=body)
        return httpx.Response(status, content=body.encode() if isinstance(body, str) else body)

    def urls(self) -> list[str]:
        return [str(r.url).split("?", 1)[0] for r in self.requests]


def make_client(routes: dict, *, contact: str = CONTACT, store: Store | None = None, lang="en"):
    fake = FakeTime()
    server = FakeSec(routes, fake)
    http = Http(transport=httpx.MockTransport(server), sleep=fake.sleep, clock=fake.clock)
    client = SecClient(http, store, contact, lang=lang, sleep=fake.sleep, clock=fake.clock)
    return client, server, fake


COMPANY_TICKERS = {
    "0": {"cik_str": 1234567, "ticker": "EXMP", "title": "Example Corp"},
    "1": {"cik_str": 1234567, "ticker": "EXMPA", "title": "Example Corp"},
    "2": {"cik_str": 7654321, "ticker": "BRK-B", "title": "Sample Holding Co"},
    "3": {"cik_str": 2222222, "ticker": "TRST", "title": "Sample Gold Trust"},
}
FUND_TICKERS = {
    "fields": ["cik", "seriesId", "classId", "symbol"],
    "data": [[3333333, "S000000001", "C000000001", "FNDX"], [3333333, "S000000002", None, None]],
}
TICKER_ROUTES = {
    "https://www.sec.gov/files/company_tickers.json": COMPANY_TICKERS,
    "https://www.sec.gov/files/company_tickers_mf.json": FUND_TICKERS,
}


def submissions_payload(rows: list[dict], **top) -> dict:
    keys = [
        "accessionNumber",
        "filingDate",
        "reportDate",
        "acceptanceDateTime",
        "act",
        "form",
        "items",
        "size",
        "isXBRL",
        "primaryDocument",
        "primaryDocDescription",
    ]
    recent = {k: [r.get(k, "") for r in rows] for k in keys}
    recent["size"] = [r.get("size", 1000) for r in rows]
    recent["isXBRL"] = [r.get("isXBRL", 0) for r in rows]
    data = {
        "cik": "0001234567",
        "entityType": "operating",
        "sic": "7370",
        "sicDescription": "Services-Prepackaged Software",
        "name": "Example Corp",
        "tickers": ["EXMP", "EXMPA"],
        "exchanges": ["Nasdaq", "Nasdaq"],
        "fiscalYearEnd": "1231",
        "stateOfIncorporation": "DE",
        "filings": {"recent": recent, "files": [{"name": "CIK0001234567-submissions-001.json"}]},
    }
    data.update(top)
    return data


SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK0001234567.json"
ROWS = [
    {
        "accessionNumber": "0001234567-26-000050",
        "filingDate": "2026-12-02",
        "reportDate": "2026-12-01",
        "acceptanceDateTime": "2026-12-03T00:18:42.000Z",
        "form": "4",
        "primaryDocument": "xslF345X06/ownership.xml",
    },
    {
        "accessionNumber": "0001234567-26-000040",
        "filingDate": "2026-10-28",
        "reportDate": "2026-10-28",
        "acceptanceDateTime": "2026-10-28T20:01:33.000Z",
        "form": "8-K",
        "items": "2.02,9.01",
        "primaryDocument": "exmp-20261028.htm",
        "isXBRL": 1,
    },
]

INDEX_URL = "https://www.sec.gov/Archives/edgar/data/1234567/000123456726000040/0001234567-26-000040-index.htm"
FOLDER = "/Archives/edgar/data/1234567/000123456726000040/"


def index_row(seq: str, desc: str, href: str, name: str, doc_type: str, size: str) -> str:
    cells = [seq, desc, f'<a href="{href}">{name}</a>', doc_type, size]
    return "<tr>" + "".join(f'<td scope="row">{c}</td>' for c in cells) + "</tr>"


INDEX_HTML = (
    '<html><body><table class="tableFile" summary="Document Format Files">'
    '<tr><th scope="col">Seq</th><th scope="col">Description</th><th scope="col">Document</th>'
    '<th scope="col">Type</th><th scope="col">Size</th></tr>'
    + index_row(
        "1", "8-K", f"/ix?doc={FOLDER}exmp-20261028.htm", "exmp-20261028.htm", "8-K", "41000"
    )
    + index_row("2", "EX-99.1", f"{FOLDER}exmp-ex99_1.htm", "exmp-ex99_1.htm", "EX-99.1", "90000")
    + index_row(
        "&nbsp;",
        "Complete submission text file",
        f"{FOLDER}0001234567-26-000040.txt",
        "0001234567-26-000040.txt",
        "&nbsp;",
        "140000",
    )
    + '</table><table class="tableFile" summary="Data Files">'
    + index_row(
        "5",
        "EXTRACTED XBRL INSTANCE DOCUMENT",
        f"{FOLDER}exmp-20261028_htm.xml",
        "exmp-20261028_htm.xml",
        "XML",
        "4000",
    )
    + "</table></body></html>"
)
PRIMARY_URL = "https://www.sec.gov/Archives/edgar/data/1234567/000123456726000040/exmp-20261028.htm"
PRIMARY_HTML = (
    "<html><body><div style='display:none'><ix:header>dei:Hidden 0001234567</ix:header></div>"
    "<p>FORM 8-K</p><p>Item 2.02 Results of Operations and Financial Condition.</p>"
    "<p>On October 28, 2026, Example Corp issued a press release.</p></body></html>"
)


# -- helpers ------------------------------------------------------------------


def test_identifier_helpers():
    assert normalize_cik(1234567) == "0001234567"
    assert normalize_cik("CIK0001234567") == "0001234567"
    with pytest.raises(ValueError):
        normalize_cik("12345678901")
    assert normalize_ticker("brk.b") == "BRK-B"
    assert normalize_ticker("BRK B") == "BRK-B"
    assert raw_document_name("xslF345X06/ownership.xml") == "ownership.xml"
    assert raw_document_name("exmp-20261028.htm") == "exmp-20261028.htm"
    assert canonical_form("SCHEDULE 13G/A") == "SC 13G/A"
    assert canonical_form("sc  13d") == "SC 13D"
    assert filing_index_url("0001234567", "0001234567-26-000040") == INDEX_URL


def test_html_to_text_strips_hidden_parts_and_keeps_structure():
    html = (
        "<html><head><title>Cover</title><style>.x{color:red}</style></head><body>"
        "<div style='display: none'><ix:header><ix:hidden>HIDDEN FACT</ix:hidden></ix:header></div>"
        "<p>Item 2.02&#160;Results &amp; Operations</p><script>var x = 1;</script>"
        "<table><tr><td>Revenue</td><td>1,234</td></tr>"
        "<tr><td>Net income</td><td>99</td></tr></table>"
        "<p>•</p><p>Bullet text</p></body></html>"
    )
    text = html_to_text(html)
    assert "HIDDEN FACT" not in text
    assert "var x" not in text and "color" not in text and "Cover" not in text
    assert "Item 2.02 Results & Operations" in text
    assert "Revenue | 1,234" in text
    assert "Net income | 99" in text
    assert "• Bullet text" in text
    assert "\n\n\n" not in text


def test_html_to_text_drops_sgml_envelope():
    raw = (
        "<DOCUMENT>\n<TYPE>EX-99.1\n<SEQUENCE>2\n<FILENAME>x.htm\n<TEXT>\n"
        "<html><p>Press release</p></html>"
    )
    assert html_to_text(raw) == "Press release"


def test_cap_text_cuts_at_word_boundary():
    assert cap_text("alpha beta gamma", 100) == ("alpha beta gamma", False)
    assert cap_text("alpha beta gamma", 12) == ("alpha beta", True)
    assert cap_text("abc", 0) == ("", True)


# -- contact address and fair access ---------------------------------------------


@pytest.mark.parametrize("contact", ["", "   ", "not-an-email", "two words@example.org"])
def test_refuses_without_valid_contact_and_sends_nothing(contact):
    client, server, _ = make_client(TICKER_ROUTES, contact=contact)
    assert not client.configured
    with pytest.raises(SecContactMissing) as err:
        client.lookup("EXMP")
    assert "contact" in str(err.value).lower()
    with pytest.raises(SecContactMissing):
        client.submissions("1234567")
    assert server.requests == []


def test_contact_message_in_chinese():
    client, _, _ = make_client(TICKER_ROUTES, contact="", lang="zh")
    with pytest.raises(SecContactMissing) as err:
        client.require_contact()
    assert "联系邮箱" in str(err.value)


def test_declared_user_agent_and_gzip_on_every_sec_host():
    routes = {
        **TICKER_ROUTES,
        SUBMISSIONS_URL: submissions_payload(ROWS),
        "https://efts.sec.gov/LATEST/search-index": {"hits": {"total": {"value": 0}, "hits": []}},
    }
    client, server, _ = make_client(routes)
    client.lookup("EXMP")
    client.submissions("1234567")
    client.full_text_search('"going concern"', ciks=["1234567"])
    hosts = {r.url.host for r in server.requests}
    assert hosts == {"www.sec.gov", "data.sec.gov", "efts.sec.gov"}
    for request in server.requests:
        assert request.headers["user-agent"] == f"portfolio-reviewer/0.1.0 {CONTACT}"
        assert request.headers["accept-encoding"] == "gzip, deflate"


def test_one_rate_budget_shared_across_sec_hosts():
    routes = {
        SUBMISSIONS_URL: submissions_payload(ROWS),
        "https://data.sec.gov/submissions/CIK0007654321.json": submissions_payload([]),
        "https://efts.sec.gov/LATEST/search-index": {"hits": {"total": {"value": 0}, "hits": []}},
        INDEX_URL: INDEX_HTML,
    }
    client, server, fake = make_client(routes)
    client.submissions("1234567", max_age=None)
    client.filing_documents("1234567", "0001234567-26-000040")
    client.submissions("7654321")
    client.full_text_search("x")
    client.submissions("1234567", max_age=None)  # cached: no request
    assert len(server.requests) == 4
    gaps = [b - a for a, b in zip(server.times, server.times[1:], strict=False)]
    # 5 requests per second at most, even though the requests alternate hosts.
    assert all(gap >= 0.2 - 1e-9 for gap in gaps)
    assert sum(fake.sleeps) == pytest.approx(0.6)


def test_rejects_rate_above_sec_limit():
    http = Http(transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    with pytest.raises(ValueError):
        SecClient(http, None, CONTACT, max_requests_per_second=11)


# -- ticker maps ------------------------------------------------------------------


def test_lookup_companies_share_classes_and_fund_series():
    client, server, _ = make_client(TICKER_ROUTES)
    exmp = client.lookup("exmp")
    assert (exmp.cik, exmp.kind, exmp.name) == ("0001234567", "company", "Example Corp")
    assert client.lookup("EXMPA").cik == "0001234567"
    assert client.lookup("BRK.B").cik == "0007654321"
    fund = client.lookup("FNDX")
    assert (fund.kind, fund.cik, fund.series_id, fund.class_id) == (
        "fund_series",
        "0003333333",
        "S000000001",
        "C000000001",
    )
    assert client.lookup("NOPE") is None
    assert len(server.requests) == 2  # both maps loaded once, then kept in memory


def test_ticker_maps_cached_in_store_and_stale_copy_used_on_failure():
    store = Store(":memory:")
    client, server, _ = make_client(TICKER_ROUTES, store=store)
    assert client.lookup("EXMP") is not None
    assert len(server.requests) == 2
    # A new client on the same store does not refetch.
    second, server2, _ = make_client({}, store=store)
    assert second.lookup("FNDX").series_id == "S000000001"
    assert server2.requests == []
    # Expired cache + failing host: the last good copy is used.
    stale_client, server3, _ = make_client({u: (503, "down") for u in TICKER_ROUTES}, store=store)
    stale_client._load_maps(max_age=timedelta(seconds=-1))
    assert stale_client.lookup("EXMP").cik == "0001234567"
    assert len(server3.requests) > 0


def test_ticker_maps_unavailable_without_cache():
    client, _, _ = make_client({u: (503, "down") for u in TICKER_ROUTES})
    with pytest.raises(SecUnavailable) as err:
        client.lookup("EXMP")
    assert err.value.retryable
    assert CONTACT not in str(err.value)


def test_malformed_ticker_map_is_unavailable_not_a_crash():
    client, _, _ = make_client(
        {**TICKER_ROUTES, "https://www.sec.gov/files/company_tickers.json": {"0": {"x": 1}}}
    )
    with pytest.raises(SecUnavailable):
        client.lookup("EXMP")


# -- submissions ------------------------------------------------------------------


def test_submissions_parsing():
    client, _, _ = make_client({SUBMISSIONS_URL: submissions_payload(ROWS)})
    subs = client.submissions(1234567)
    assert subs.cik == "0001234567"
    assert subs.fiscal_year_end == "1231"
    assert subs.tickers == ["EXMP", "EXMPA"]
    assert subs.older_pages == 1
    form4, eight_k = subs.filings
    # Accepted 2026-12-03 00:18 UTC = 2026-12-02 19:18 New York: the event date is the 2nd.
    assert form4.acceptance == datetime(2026, 12, 3, 0, 18, 42, tzinfo=UTC)
    assert form4.event_date == date(2026, 12, 2)
    assert form4.raw_primary_document == "ownership.xml"
    assert form4.report_date == date(2026, 12, 1)
    assert eight_k.items == ["2.02", "9.01"]
    assert eight_k.is_xbrl and not eight_k.is_amendment
    assert eight_k.index_url == INDEX_URL
    assert eight_k.primary_url == PRIMARY_URL


def test_submissions_cache_and_errors():
    store = Store(":memory:")
    client, server, _ = make_client({SUBMISSIONS_URL: submissions_payload(ROWS)}, store=store)
    client.submissions("1234567")
    client.submissions("1234567")
    assert len(server.requests) == 1
    with pytest.raises(SecNotFound):
        client.submissions("9999999")
    bad, _, _ = make_client({SUBMISSIONS_URL: {"cik": "1"}})
    with pytest.raises(SecUnavailable):
        bad.submissions("1234567")
    down, server_down, _ = make_client({SUBMISSIONS_URL: (503, "busy")})
    with pytest.raises(SecUnavailable) as err:
        down.submissions("1234567")
    assert "HTTP 503" in str(err.value)
    assert len(server_down.requests) == 3  # one try and two retries


# -- filing index, documents, text --------------------------------------------------


def test_filing_index_types_and_inline_viewer_links():
    docs = parse_filing_index(INDEX_HTML, INDEX_URL)
    assert [(d.sequence, d.name, d.type, d.size) for d in docs] == [
        (1, "exmp-20261028.htm", "8-K", 41000),
        (2, "exmp-ex99_1.htm", "EX-99.1", 90000),
        (None, "0001234567-26-000040.txt", "", 140000),
        (5, "exmp-20261028_htm.xml", "XML", 4000),
    ]
    assert docs[0].url == PRIMARY_URL


def test_filing_index_cached_forever():
    store = Store(":memory:")
    client, server, _ = make_client({INDEX_URL: INDEX_HTML}, store=store)
    client.filing_documents("1234567", "0001234567-26-000040")
    client.filing_documents("1234567", "0001234567-26-000040")
    assert len(server.requests) == 1
    with pytest.raises(ValueError):
        client.filing_documents("1234567", "not-an-accession")


def test_fetch_filing_text_resolves_index_and_caps():
    store = Store(":memory:")
    client, server, _ = make_client({INDEX_URL: INDEX_HTML, PRIMARY_URL: PRIMARY_HTML}, store=store)
    full = fetch_filing_text(client, INDEX_URL, max_chars=10_000)
    assert full.url == PRIMARY_URL and full.requested_url == INDEX_URL
    assert full.content_type == "html"
    assert full.text.startswith("FORM 8-K\n\nItem 2.02 Results of Operations")
    assert "Hidden" not in full.text
    assert not full.truncated and full.total_chars == len(full.text)
    short = fetch_filing_text(client, PRIMARY_URL, max_chars=20)
    assert short.text == "FORM 8-K\n\nItem 2.02"
    assert short.truncated
    # Index once, document once: the second read came from the cache.
    assert server.urls() == [INDEX_URL, PRIMARY_URL]
    viewer = fetch_filing_text(
        client,
        "https://www.sec.gov/ix?doc=/Archives/edgar/data/1234567/000123456726000040/exmp-20261028.htm",
    )
    assert viewer.url == PRIMARY_URL


def test_fetch_filing_text_max_chars_is_bounded_by_cache_size():
    long_html = "<p>" + ("word " * 50_000) + "</p>"  # 250,000 characters
    client, _, _ = make_client({PRIMARY_URL: long_html})
    text = fetch_filing_text(client, PRIMARY_URL, max_chars=10**9)
    assert len(text.text) <= TEXT_CACHE_MAX_CHARS
    assert text.truncated and text.total_chars == 249_999


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/Archives/edgar/data/1234567/000123456726000040/x.htm",
        "http://www.sec.gov/Archives/edgar/data/1234567/000123456726000040/x.htm",
        "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany",
        "https://data.sec.gov/submissions/CIK0001234567.json",
    ],
)
def test_fetch_filing_text_rejects_other_urls_without_a_request(url):
    client, server, _ = make_client({})
    with pytest.raises(SecUrlRejected):
        fetch_filing_text(client, url)
    assert server.requests == []


def test_non_text_documents_are_refused():
    client, server, _ = make_client({})
    with pytest.raises(SecError) as err:
        fetch_filing_text(
            client, "https://www.sec.gov/Archives/edgar/data/1234567/000123456726000040/logo.jpg"
        )
    assert "not a text document" in str(err.value)
    assert server.requests == []


def test_never_sends_contact_to_other_hosts():
    client, server, _ = make_client({})
    with pytest.raises(SecUrlRejected):
        client._get("https://evil.example.com/sec.gov")
    assert server.requests == []


# -- series feed and full-text search ------------------------------------------------

ATOM = b"""<?xml version="1.0" encoding="ISO-8859-1" ?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <company-info><cik>0003333333</cik><conformed-name>SAMPLE TRUST</conformed-name></company-info>
  <entry>
    <category label="form type" scheme="https://www.sec.gov/" term="497" />
    <content type="text/xml">
      <accession-number>0003333333-26-000123</accession-number>
      <filing-date>2026-12-01</filing-date>
      <filing-href>https://www.sec.gov/Archives/edgar/data/3333333/000333333326000123/0003333333-26-000123-index.htm</filing-href>
      <filing-type>497</filing-type>
      <form-name>Definitive materials</form-name>
    </content>
    <title>497  - Definitive materials</title>
    <updated>2026-12-01T16:30:00-05:00</updated>
  </entry>
  <entry>
    <content type="text/xml">
      <accession-number>broken</accession-number>
      <filing-date>2026-11-01</filing-date>
      <filing-type>497K</filing-type>
    </content>
  </entry>
</feed>"""


def test_series_feed_parsing_and_count_rule():
    client, server, _ = make_client({"https://www.sec.gov/cgi-bin/browse-edgar": ATOM})
    filings = client.series_filings("S000000001")
    assert len(filings) == 1
    f = filings[0]
    assert (f.cik, f.accession, f.form, f.filing_date) == (
        "0003333333",
        "0003333333-26-000123",
        "497",
        date(2026, 12, 1),
    )
    assert f.acceptance == datetime(2026, 12, 1, 21, 30, tzinfo=UTC)
    params = dict(server.requests[0].url.params)
    assert params == {
        "action": "getcompany",
        "CIK": "S000000001",
        "type": "",
        "count": "40",
        "output": "atom",
    }
    with pytest.raises(ValueError):
        client.series_filings("S000000001", count=15)  # browse-edgar answers 400
    with pytest.raises(ValueError):
        client.series_filings("0001100663")


def test_full_text_search_parses_hits_and_errors():
    body = {
        "hits": {
            "total": {"value": 2, "relation": "eq"},
            "hits": [
                {
                    "_id": "0001234567-26-000060:exmp-20260930.htm",
                    "_source": {
                        "ciks": ["0001234567"],
                        "form": "10-Q",
                        "file_date": "2026-11-05",
                        "period_ending": "2026-09-30",
                        "adsh": "0001234567-26-000060",
                    },
                }
            ],
        }
    }
    client, server, _ = make_client({"https://efts.sec.gov/LATEST/search-index": body})
    hits, total = client.full_text_search(
        '"substantial doubt" "going concern"',
        forms=["10-K", "10-Q"],
        ciks=["1234567"],
        start=date(2026, 11, 1),
        end=date(2026, 11, 30),
    )
    assert total == 2
    assert hits[0].accession == "0001234567-26-000060"
    assert hits[0].file_name == "exmp-20260930.htm"
    assert hits[0].period_ending == date(2026, 9, 30)
    params = dict(server.requests[0].url.params)
    assert params["forms"] == "10-K,10-Q"
    assert params["ciks"] == "0001234567"
    assert params["dateRange"] == "custom"
    assert (params["startdt"], params["enddt"]) == ("2026-11-01", "2026-11-30")

    error, _, _ = make_client(
        {
            "https://efts.sec.gov/LATEST/search-index": {
                "errorType": "Result window is too large",
            }
        }
    )
    with pytest.raises(SecUnavailable):
        error.full_text_search("x", offset=10_000)


def test_models_serialize_to_plain_json():
    client, _, _ = make_client({SUBMISSIONS_URL: submissions_payload(ROWS)})
    subs = client.submissions("1234567")
    json.dumps(subs.model_dump(mode="json"), allow_nan=False)


@pytest.mark.live
def test_live_lookup_and_filing_text():
    client = SecClient(Http(), None, "admin@example.com")
    assert client.lookup("IBKR").cik == "0001381197"
    sgov = client.lookup("SGOV")
    assert sgov.kind == "fund_series" and sgov.series_id == "S000068768"
    text = fetch_filing_text(
        client,
        "https://www.sec.gov/Archives/edgar/data/1381197/000138119726000154/"
        "0001381197-26-000154-index.htm",
        max_chars=2000,
    )
    assert text.url.endswith("ibkr-20261015.htm")
    assert "Item 2.02" in fetch_filing_text(client, text.url, max_chars=200_000).text


@pytest.mark.parametrize(
    "url",
    [
        "https://www.sec.gov/Archives/edgar/data/1234567/000123456726000040/../../../../../cgi-bin/x.htm",
        "https://www.sec.gov/Archives/edgar/data/1234567/000123456726000040/%2e%2e/%2e%2e/x.htm",
        "https://www.sec.gov/Archives/edgar/data/1234567/000123456726000040/./x.htm",
    ],
)
def test_fetch_filing_text_rejects_paths_that_leave_the_filing_folder(url):
    client, server, _ = make_client({})
    with pytest.raises(SecUrlRejected):
        fetch_filing_text(client, url)
    assert server.requests == []
