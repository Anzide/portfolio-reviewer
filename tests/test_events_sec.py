"""SEC EDGAR event sources: filings -> events, and the earnings cadence fallback.

Fixtures are synthetic: made-up issuers (Example Corp, CIK 1234567), people and
numbers, shaped like EDGAR's submissions JSON, filing index pages, ownership
XML, Schedule 13G XML, XBRL cover pages, full-text search and Atom feeds.
"""

import json
from datetime import UTC, date, datetime

import httpx
import pytest

from portfolio_reviewer.events.base import EventQuery, EventSource, SourceError
from portfolio_reviewer.events.models import (
    DateStatus,
    EventSeverity,
    EventType,
    Licence,
    TimeOfDay,
)
from portfolio_reviewer.events.sec_edgar import (
    EarningsSecCadenceSource,
    SecEdgarSource,
    classify_filing,
    earnings_issuer_id,
    fiscal_period_for,
    next_quarter_end,
    officer_roles_in_502,
    parse_delisting_class,
    parse_form4,
    step_down,
    time_of_day_for,
)
from portfolio_reviewer.marketdata.base import Provenance, SecurityInfo
from portfolio_reviewer.net import Http
from portfolio_reviewer.sec_common import SecClient
from portfolio_reviewer.store.db import Store

S = EventSeverity
CONTACT = "tester@example.org"
CIK = "0001234567"
TODAY = date(2026, 12, 12)
SUBMISSIONS = "https://data.sec.gov/submissions/CIK0001234567.json"
EFTS = "https://efts.sec.gov/LATEST/search-index"
BROWSE = "https://www.sec.gov/cgi-bin/browse-edgar"


class FakeTime:
    def __init__(self):
        self.now = 1000.0

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class FakeSec:
    def __init__(self, routes: dict):
        self.routes = routes
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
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


TICKERS = {
    "https://www.sec.gov/files/company_tickers.json": {
        "0": {"cik_str": 1234567, "ticker": "EXMP", "title": "Example Corp"},
        "1": {"cik_str": 1234567, "ticker": "EXMPA", "title": "Example Corp"},
        "2": {"cik_str": 2222222, "ticker": "TRST", "title": "Sample Trust"},
    },
    "https://www.sec.gov/files/company_tickers_mf.json": {
        "fields": ["cik", "seriesId", "classId", "symbol"],
        "data": [[3333333, "S000000001", "C000000001", "FNDX"]],
    },
}


def folder(acc: str, cik: int = 1234567) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/"


def index_url(acc: str) -> str:
    return f"{folder(acc)}{acc}-index.htm"


def row(acc, form, accepted, *, items="", primary="doc.htm", report="", xbrl=0, filed=None):
    return {
        "accessionNumber": acc,
        "filingDate": filed or accepted[:10],
        "reportDate": report,
        "acceptanceDateTime": accepted,
        "form": form,
        "items": items,
        "primaryDocument": primary,
        "isXBRL": xbrl,
    }


def submissions(rows: list[dict], fye: str | None = "1231") -> dict:
    keys = [
        "accessionNumber",
        "filingDate",
        "reportDate",
        "acceptanceDateTime",
        "form",
        "items",
        "primaryDocument",
        "isXBRL",
    ]
    recent = {k: [r[k] for r in rows] for k in keys}
    recent["primaryDocDescription"] = [""] * len(rows)
    recent["size"] = [1000] * len(rows)
    return {
        "cik": CIK,
        "name": "Example Corp",
        "entityType": "operating",
        "tickers": ["EXMP", "EXMPA"],
        "fiscalYearEnd": fye,
        "filings": {"recent": recent, "files": []},
    }


def index_page(acc: str, docs: list[tuple[str, str]]) -> str:
    """docs: (file name, EDGAR type)."""
    rows = "".join(
        f'<tr><td scope="row">{i}</td><td scope="row">{t}</td>'
        f'<td scope="row"><a href="{folder(acc)}{name}">{name}</a></td>'
        f'<td scope="row">{t}</td><td scope="row">1000</td></tr>'
        for i, (name, t) in enumerate(docs, start=1)
    )
    return f'<html><table class="tableFile">{rows}</table></html>'


def form4_xml(
    rows: list[tuple[str, float, float | None]],
    *,
    plan: str | None = "false",
    owner: str = "Doe Jane",
    officer_title: str | None = "Chief Financial Officer",
    director: str = "false",
    doc_type: str = "4",
) -> str:
    def tx(code, shares, price):
        price_xml = f"<value>{price}</value>" if price is not None else '<footnoteId id="F1"/>'
        return (
            "<nonDerivativeTransaction><securityTitle><value>Class A Common Stock</value>"
            "</securityTitle><transactionDate><value>2026-12-01</value></transactionDate>"
            f"<transactionCoding><transactionFormType>4</transactionFormType>"
            f"<transactionCode>{code}</transactionCode></transactionCoding>"
            f"<transactionAmounts><transactionShares><value>{shares}</value></transactionShares>"
            f"<transactionPricePerShare>{price_xml}</transactionPricePerShare>"
            "<transactionAcquiredDisposedCode><value>D</value></transactionAcquiredDisposedCode>"
            "</transactionAmounts><postTransactionAmounts><sharesOwnedFollowingTransaction>"
            "<value>5000</value></sharesOwnedFollowingTransaction></postTransactionAmounts>"
            "<ownershipNature><directOrIndirectOwnership><value>D</value>"
            "</directOrIndirectOwnership></ownershipNature></nonDerivativeTransaction>"
        )

    officer = (
        f"<isOfficer>true</isOfficer><officerTitle>{officer_title}</officerTitle>"
        if officer_title
        else "<isOfficer>false</isOfficer>"
    )
    plan_xml = f"<aff10b5One>{plan}</aff10b5One>" if plan is not None else ""
    return (
        '<?xml version="1.0"?><ownershipDocument><schemaVersion>X0609</schemaVersion>'
        f"<documentType>{doc_type}</documentType><periodOfReport>2026-12-01</periodOfReport>"
        "<issuer><issuerCik>0001234567</issuerCik><issuerName>Example Corp</issuerName>"
        "<issuerTradingSymbol>EXMP</issuerTradingSymbol></issuer>"
        "<reportingOwner><reportingOwnerId><rptOwnerCik>0009999999</rptOwnerCik>"
        f"<rptOwnerName>{owner}</rptOwnerName></reportingOwnerId>"
        f"<reportingOwnerRelationship><isDirector>{director}</isDirector>{officer}"
        "<isTenPercentOwner>false</isTenPercentOwner><isOther>false</isOther>"
        "</reportingOwnerRelationship></reportingOwner>"
        f"{plan_xml}<nonDerivativeTable>{''.join(tx(*r) for r in rows)}</nonDerivativeTable>"
        "</ownershipDocument>"
    )


def schedule13_xml(name: str, pct: float, form: str = "SCHEDULE 13G") -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<edgarSubmission xmlns="http://www.sec.gov/edgar/schedule13g" '
        'xmlns:com="http://www.sec.gov/edgar/common"><headerData>'
        f"<submissionType>{form}</submissionType></headerData><formData><coverPageHeader>"
        "<securitiesClassTitle>Common Stock</securitiesClassTitle>"
        f"<issuerInfo><issuerCik>{CIK}</issuerCik><issuerName>Example Corp</issuerName>"
        "</issuerInfo></coverPageHeader>"
        f"<coverPageHeaderReportingPersonDetails><reportingPersonName>{name}</reportingPersonName>"
        "<reportingPersonBeneficiallyOwnedAggregateNumberOfShares>4200000"
        "</reportingPersonBeneficiallyOwnedAggregateNumberOfShares>"
        f"<classPercent>{pct}</classPercent><typeOfReportingPerson>IA</typeOfReportingPerson>"
        "</coverPageHeaderReportingPersonDetails>"
        f"<items><item2><filingPersonName>{name}</filingPersonName></item2></items>"
        "</formData></edgarSubmission>"
    )


def make(routes: dict, *, store: Store | None = None, contact: str = CONTACT, lang="en", **kw):
    server = FakeSec({**TICKERS, **routes})
    fake = FakeTime()
    http = Http(transport=httpx.MockTransport(server), sleep=fake.sleep, clock=fake.clock)
    client = SecClient(http, store, contact, sleep=fake.sleep, clock=fake.clock, lang=lang)
    return SecEdgarSource(client, lang=lang, **kw), server


def query(symbols=("EXMP", "EXMPA"), start=date(2026, 10, 1), end=date(2026, 12, 31), **kw):
    return EventQuery(symbols=list(symbols), start=start, end=end, today=TODAY, **kw)


def info(symbol: str, cik: str | None = None, series: str | None = None) -> SecurityInfo:
    return SecurityInfo(
        symbol=symbol,
        cik=cik,
        sec_series_id=series,
        provenance=Provenance(source="test", fetched_at=datetime(2026, 12, 12, tzinfo=UTC)),
    )


def assert_plain_json(events) -> None:
    for e in events:
        json.dumps(e.model_dump(mode="json"), allow_nan=False)


# -- protocol and tables ------------------------------------------------------------


def test_sources_satisfy_protocol():
    source, _ = make({})
    assert isinstance(source, EventSource)
    assert source.name == "sec_edgar" and not source.requires_consent
    cadence = EarningsSecCadenceSource(source.client)
    assert isinstance(cadence, EventSource)
    assert cadence.name == "earnings_sec_cadence"


def test_form_rules_match_both_13dg_spellings_and_amendments():
    assert (
        classify_filing("SCHEDULE 13G/A")
        == classify_filing("SC 13G/A")
        == classify_filing("SC 13G")
    )
    assert classify_filing("SCHEDULE 13D").severity is S.HIGH
    assert classify_filing("SC 13D/A").amendment_severity is S.MEDIUM
    assert classify_filing("NT 10-K").type is EventType.LATE_FILING
    assert classify_filing("25-NSE").type is EventType.DELISTING
    assert classify_filing("10-K/A").amendment_severity is S.LOW
    assert classify_filing("144") is None and classify_filing("S-8") is None
    assert step_down(S.CRITICAL) is S.HIGH and step_down(S.INFO) is S.INFO


def test_time_of_day_rule():
    # Winter (EST = UTC-5) and summer (EDT = UTC-4).
    assert time_of_day_for(datetime(2026, 2, 4, 21, 1, tzinfo=UTC)) is TimeOfDay.AMC  # 16:01
    assert time_of_day_for(datetime(2026, 2, 4, 21, 0, tzinfo=UTC)) is TimeOfDay.AMC  # 16:00
    assert time_of_day_for(datetime(2026, 2, 4, 20, 59, tzinfo=UTC)) is TimeOfDay.INTRADAY
    assert time_of_day_for(datetime(2026, 2, 4, 12, 0, tzinfo=UTC)) is TimeOfDay.BMO  # 07:00
    assert time_of_day_for(datetime(2026, 7, 22, 13, 29, tzinfo=UTC)) is TimeOfDay.BMO  # 09:29
    assert time_of_day_for(datetime(2026, 7, 22, 13, 30, tzinfo=UTC)) is TimeOfDay.INTRADAY


# -- access rules --------------------------------------------------------------------


def test_missing_contact_is_a_non_retryable_source_error():
    source, server = make({}, contact="")
    with pytest.raises(SourceError) as err:
        source.fetch(query())
    assert not err.value.retryable
    assert "contact" in str(err.value).lower()
    assert server.requests == []
    cadence = EarningsSecCadenceSource(source.client)
    with pytest.raises(SourceError):
        cadence.fetch(query())


# -- 8-K -----------------------------------------------------------------------------

EARN_ACC = "0001234567-26-000040"


def test_eight_k_earnings_release_with_exhibit_excerpt():
    ex99 = (
        "<html><p>Example Corp reports third quarter 2026 results</p>"
        "<p>Revenue grew 12% to $5.0 billion.</p></html>"
    )
    routes = {
        SUBMISSIONS: submissions(
            [
                row(
                    EARN_ACC,
                    "8-K",
                    "2026-10-28T20:01:33.000Z",
                    items="2.02,9.01",
                    primary="exmp-20261028.htm",
                    report="2026-10-28",
                )
            ]
        ),
        index_url(EARN_ACC): index_page(
            EARN_ACC, [("exmp-20261028.htm", "8-K"), ("exmp-ex99_1.htm", "EX-99.1")]
        ),
        folder(EARN_ACC) + "exmp-ex99_1.htm": ex99,
    }
    source, _ = make(routes, exhibit_excerpt_chars=60)
    (event,) = source.fetch(query())
    assert event.dedupe_key == f"sec:{EARN_ACC}"
    assert event.id == event.id_for(f"sec:{EARN_ACC}")
    assert (event.type, event.subtype, event.severity) == (EventType.SEC_FILING, "8-K:2.02", S.LOW)
    assert (event.symbol, event.symbols, event.cik) == ("EXMP", ["EXMP", "EXMPA"], CIK)
    assert event.date == date(2026, 10, 28)
    assert event.time == datetime(2026, 10, 28, 20, 1, 33, tzinfo=UTC)
    assert event.time_of_day is TimeOfDay.AMC  # 16:01 New York
    assert event.url == index_url(EARN_ACC)
    assert event.licence is Licence.PUBLIC_DOMAIN
    assert event.source == "sec_edgar" and event.source_ref == EARN_ACC
    assert event.title == "EXMP/EXMPA: 8-K, Results of Operations and Financial Condition"
    assert event.summary == (
        "Items: 2.02 Results of Operations and Financial Condition; "
        "9.01 Financial Statements and Exhibits."
    )
    assert event.payload["items"] == ["2.02", "9.01"]
    exhibit = event.payload["exhibit"]
    assert exhibit["type"] == "EX-99.1" and exhibit["source"] == "exhibit"
    assert exhibit["excerpt"] == "Example Corp reports third quarter 2026 results\n\nRevenue"
    assert exhibit["truncated"] is True
    assert "not_evaluated" not in event.payload
    assert_plain_json([event])


def test_eight_k_titles_in_chinese():
    routes = {
        SUBMISSIONS: submissions([row(EARN_ACC, "8-K", "2026-10-28T20:01:33.000Z", items="1.03")])
    }
    source, _ = make(routes, lang="zh")
    (event,) = source.fetch(query())
    assert event.title == "EXMP/EXMPA：8-K，破产或接管"


@pytest.mark.parametrize(
    ("items", "expected"),
    [
        ("1.03,9.01", (EventType.SEC_FILING, "8-K:1.03", S.CRITICAL)),
        ("4.02", (EventType.RESTATEMENT, "8-K:4.02", S.CRITICAL)),
        ("3.01,9.01", (EventType.DELISTING, "8-K:3.01", S.HIGH)),
        ("1.01,2.03,9.01", (EventType.SEC_FILING, "8-K:1.01", S.MEDIUM)),
        ("2.06", (EventType.SEC_FILING, "8-K:2.06", S.HIGH)),
        ("5.07", (EventType.SEC_FILING, "8-K:5.07", S.INFO)),
        ("10.01", (EventType.SEC_FILING, "8-K:10.01", S.LOW)),
        ("9.01", None),
        ("6.01,9.01", None),
        ("5.05", None),
    ],
)
def test_eight_k_severity_is_max_over_items(items, expected):
    routes = {
        SUBMISSIONS: submissions([row(EARN_ACC, "8-K", "2026-11-02T15:00:00.000Z", items=items)])
    }
    source, server = make(routes)
    events = source.fetch(query())
    if expected is None:
        assert events == []
        return
    (event,) = events
    assert (event.type, event.subtype, event.severity) == expected
    assert event.time_of_day is TimeOfDay.INTRADAY  # 15:00 UTC = 10:00 EST (DST ended Nov 1)
    # No document was fetched for items without exhibit or officer checks.
    assert not any("/Archives/" in u for u in server.urls())


def test_multi_item_title_counts_the_rest():
    routes = {
        SUBMISSIONS: submissions(
            [row(EARN_ACC, "8-K", "2026-11-02T21:00:00.000Z", items="1.01,2.03,9.01")]
        )
    }
    source, _ = make(routes)
    (event,) = source.fetch(query())
    assert event.title == "EXMP/EXMPA: 8-K, Entry into a Material Definitive Agreement (+1 more)"
    assert event.payload["items"] == ["1.01", "2.03", "9.01"]


def test_eight_k_without_items_says_so():
    routes = {SUBMISSIONS: submissions([row(EARN_ACC, "8-K", "2026-11-02T21:00:00.000Z")])}
    source, _ = make(routes)
    (event,) = source.fetch(query())
    assert event.severity is S.LOW
    assert event.title == "EXMP/EXMPA: 8-K filed (items not listed)"
    assert event.payload["not_evaluated"] == {"items": "not_listed"}


def test_item_502_raised_to_high_only_when_ceo_or_cfo_is_named():
    ceo_acc, board_acc = "0001234567-26-000041", "0001234567-26-000042"
    ceo_doc = (
        "<p>Item 5.02 Departure of Directors or Certain Officers.</p>"
        "<p>On December 1, 2026, Jane Roe informed the Board that she will resign as "
        "Chief Executive Officer.</p><p>Item 9.01 Financial Statements and Exhibits.</p>"
    )
    board_doc = (
        "<p>Item 5.02 Election of Directors.</p><p>John Doe was elected to the Board.</p>"
        "<p>Item 9.01 Financial Statements and Exhibits.</p><p>By: Sam Poe, CFO</p>"
    )
    routes = {
        SUBMISSIONS: submissions(
            [
                row(ceo_acc, "8-K", "2026-12-02T21:05:00.000Z", items="5.02", primary="ceo.htm"),
                row(board_acc, "8-K", "2026-12-01T21:05:00.000Z", items="5.02", primary="b.htm"),
            ]
        ),
        folder(ceo_acc) + "ceo.htm": ceo_doc,
        folder(board_acc) + "b.htm": board_doc,
    }
    source, _ = make(routes)
    events = {e.source_ref: e for e in source.fetch(query())}
    assert events[ceo_acc].severity is S.HIGH
    assert events[ceo_acc].payload["officer_roles"] == ["CEO"]
    assert events[ceo_acc].summary.endswith("The Item 5.02 section names the CEO.")
    assert events[board_acc].severity is S.MEDIUM
    assert events[board_acc].payload["officer_roles"] == []


def test_officer_roles_helper():
    assert officer_roles_in_502("Item 5.02 the principal financial officer resigned") == ["CFO"]
    assert officer_roles_in_502("no heading; CEO and Chief Financial Officer") == ["CEO", "CFO"]
    assert officer_roles_in_502("Item 5.02(e) ceo bonus") == []  # acronyms are case-sensitive


def test_officer_check_failure_is_reported_not_guessed():
    routes = {
        SUBMISSIONS: submissions(
            [row(EARN_ACC, "8-K", "2026-12-02T21:05:00.000Z", items="5.02", primary="x.htm")]
        ),
        folder(EARN_ACC) + "x.htm": (503, "busy"),
    }
    source, _ = make(routes)
    (event,) = source.fetch(query())
    assert event.severity is S.MEDIUM
    assert event.payload["not_evaluated"] == {"officer_roles": "fetch_failed"}


def test_eight_k_amendment_links_original_and_steps_down():
    original, amendment = "0001234567-26-000030", "0001234567-26-000035"
    routes = {
        SUBMISSIONS: submissions(
            [
                row(
                    amendment,
                    "8-K/A",
                    "2026-11-10T21:00:00.000Z",
                    items="1.01",
                    report="2026-11-02",
                ),
                row(original, "8-K", "2026-11-02T21:00:00.000Z", items="1.01", report="2026-11-02"),
            ]
        )
    }
    source, _ = make(routes)
    events = {e.source_ref: e for e in source.fetch(query())}
    assert events[original].severity is S.MEDIUM
    amended = events[amendment]
    assert amended.dedupe_key == f"sec:{amendment}"
    assert (amended.subtype, amended.severity) == ("8-K/A:1.01", S.LOW)
    assert amended.payload["amendment"] is True
    assert amended.payload["amends"] == original
    assert amended.title.startswith("EXMP/EXMPA: 8-K/A amends an earlier report")


def test_exhibit_falls_back_to_primary_document():
    routes = {
        SUBMISSIONS: submissions(
            [row(EARN_ACC, "8-K", "2026-11-02T21:00:00.000Z", items="8.01", primary="main.htm")]
        ),
        index_url(EARN_ACC): index_page(EARN_ACC, [("main.htm", "8-K")]),
        folder(EARN_ACC)
        + "main.htm": "<p>Item 8.01 Other Events. The Board approved a buyback.</p>",
    }
    source, _ = make(routes)
    (event,) = source.fetch(query())
    exhibit = event.payload["exhibit"]
    assert exhibit["source"] == "primary_document" and exhibit["type"] is None
    assert exhibit["excerpt"] == "Item 8.01 Other Events. The Board approved a buyback."
    assert exhibit["truncated"] is False


# -- Form 4 ----------------------------------------------------------------------------

F4_ACC = "0001234567-26-000050"
F4_DOC = folder(F4_ACC) + "ownership.xml"


def form4_routes(xml: str, form: str = "4") -> dict:
    return {
        SUBMISSIONS: submissions(
            [
                row(
                    F4_ACC,
                    form,
                    "2026-12-03T00:18:42.000Z",
                    primary="xslF345X06/ownership.xml",
                    report="2026-12-01",
                    filed="2026-12-02",
                )
            ]
        ),
        F4_DOC: xml,
    }


def test_form4_sales_summed_and_other_codes_ignored():
    xml = form4_xml([("S", 1000, 150.10), ("S", 500, 150.30), ("F", 200, 150.00)])
    source, server = make(form4_routes(xml))
    (event,) = source.fetch(query())
    assert F4_DOC in server.urls()  # the raw XML, not the XSL-rendered view
    assert (event.type, event.subtype, event.severity) == (
        EventType.INSIDER_TRADE,
        "form4:S",
        S.LOW,
    )
    # Accepted 19:18 New York on Dec 2.
    assert event.date == date(2026, 12, 2) and event.time_of_day is TimeOfDay.AMC
    assert event.payload["sale_shares"] == 1500.0
    assert event.payload["sale_value"] == 225_250.0  # 1000*150.10 + 500*150.30
    assert event.payload["purchase_shares"] is None
    assert event.payload["other_codes"] == ["F"]
    assert [t["code"] for t in event.payload["transactions"]] == ["S", "S"]
    assert event.payload["plan_10b5_1"] is False
    assert event.payload["owners"][0]["officer_title"] == "Chief Financial Officer"
    assert event.title == (
        "EXMP/EXMPA: Doe Jane (Chief Financial Officer) sold 1,500 shares for about $225,250"
    )
    assert event.summary == "Not reported as a Rule 10b5-1 plan trade."
    assert_plain_json([event])


@pytest.mark.parametrize(
    ("rows", "plan", "severity", "code"),
    [
        ([("P", 10000, 120.0)], "false", S.HIGH, "P"),  # $1,200,000 purchase
        ([("P", 10000, 120.0)], "true", S.MEDIUM, "P"),  # same, pre-scheduled
        ([("P", 100, 50.0)], "false", S.MEDIUM, "P"),
        ([("S", 100, 50.0)], "true", S.INFO, "S"),
        ([("S", 20000, 60.0)], "false", S.MEDIUM, "S"),  # $1,200,000 sale
        ([("S", 100, 50.0)], None, S.LOW, "S"),  # older schema: no plan box
    ],
)
def test_form4_severity_table(rows, plan, severity, code):
    source, _ = make(form4_routes(form4_xml(rows, plan=plan)))
    (event,) = source.fetch(query())
    assert event.severity is severity
    assert event.subtype == f"form4:{code}"


def test_form4_without_open_market_trades_makes_no_event():
    xml = form4_xml([("C", 58220, 0), ("G", 1000, 0), ("M", 300, 10.0)])
    source, _ = make(form4_routes(xml))
    assert source.fetch(query()) == []
    assert source.last_report.notes == []


def test_form4_amendment_and_missing_price():
    xml = form4_xml([("S", 100, None)], officer_title=None, director="true", doc_type="4/A")
    source, _ = make(form4_routes(xml, form="4/A"))
    (event,) = source.fetch(query())
    assert event.subtype == "form4/A:S"
    assert event.severity is S.INFO  # low, one step down for the amendment
    assert event.title == "Amended Form 4. EXMP/EXMPA: Doe Jane (director) sold 100 shares"
    assert event.payload["sale_value"] is None
    assert event.payload["not_evaluated"] == {"value": "price_missing"}


def test_unparsable_form4_is_reported():
    source, _ = make(form4_routes("<html>not ownership</html>"))
    assert source.fetch(query()) == []
    assert source.last_report.notes == [
        "EXMP/EXMPA: 1 Form 4 filings could not be read or parsed and were skipped."
    ]


def test_parse_form4_direct():
    report = parse_form4(form4_xml([("P", 25, 81.2)], plan="true"))
    assert report.plan_10b5_1 is True
    (tx,) = report.transactions
    assert (tx.code, tx.shares, tx.price, tx.value) == ("P", 25.0, 81.2, 2030.0)
    assert tx.transaction_date == date(2026, 12, 1)
    with pytest.raises(ValueError):
        parse_form4("<other/>")


def test_form4_parse_cached_by_accession():
    store = Store(":memory:")
    routes = form4_routes(form4_xml([("S", 10, 10.0)]))
    source, server = make(routes, store=store)
    source.fetch(query())
    source.fetch(query())
    assert server.urls().count(F4_DOC) == 1


def test_document_budget_limits_and_reports():
    older = "0001234567-26-000049"
    routes = form4_routes(form4_xml([("S", 10, 10.0)]))
    routes[SUBMISSIONS]["filings"]["recent"] = submissions(
        [
            row(F4_ACC, "4", "2026-12-03T00:18:42.000Z", primary="xslF345X06/ownership.xml"),
            row(older, "4", "2026-11-20T21:00:00.000Z", primary="xslF345X06/ownership.xml"),
        ]
    )["filings"]["recent"]
    source, server = make(routes, max_documents_per_issuer=1)
    events = source.fetch(query())
    assert [e.source_ref for e in events] == [F4_ACC]  # the newest got the budget
    assert folder(older) + "ownership.xml" not in server.urls()
    assert source.last_report.notes == [
        "EXMP/EXMPA: 1 filings were not read in full (limit 1 documents per issuer per run)."
    ]


# -- Schedule 13D / 13G ----------------------------------------------------------------


def test_schedule_13_both_spellings():
    old_13g, new_13ga, new_13d, old_13da = (
        "0000900001-26-000001",
        "0000900002-26-000002",
        "0000900003-26-000003",
        "0000900004-26-000004",
    )
    xml_doc = "xslSCHEDULE_13G_X02/primary_doc.xml"
    routes = {
        SUBMISSIONS: submissions(
            [
                row(old_13g, "SC 13G", "2026-11-14T15:00:00.000Z", primary="sc13g.htm"),
                row(new_13ga, "SCHEDULE 13G/A", "2026-11-13T15:00:00.000Z", primary=xml_doc),
                row(new_13d, "SCHEDULE 13D", "2026-11-12T15:00:00.000Z", primary=xml_doc),
                row(old_13da, "SC 13D/A", "2026-11-11T15:00:00.000Z", primary="sc13da.htm"),
            ]
        ),
        folder(new_13ga) + "primary_doc.xml": schedule13_xml("Sample Asset Management", 6.10),
        folder(new_13d) + "primary_doc.xml": schedule13_xml(
            "Sample Activist Fund LP", 9.8, form="SCHEDULE 13D"
        ),
    }
    source, server = make(routes)
    events = {e.source_ref: e for e in source.fetch(query())}
    assert all(e.type is EventType.OWNERSHIP_CHANGE for e in events.values())

    g = events[old_13g]
    assert (g.subtype, g.severity) == ("SCHEDULE 13G", S.INFO)
    assert g.title == "EXMP/EXMPA: a large holder reports a passive stake (Schedule 13G)"
    # Old HTML filings: neither the holder nor the subject company is read.
    assert g.payload["not_evaluated"] == {
        "holders": "not_structured",
        "subject_company": "not_structured",
    }

    ga = events[new_13ga]
    assert (ga.subtype, ga.severity) == ("SCHEDULE 13G/A", S.INFO)
    assert ga.title == "EXMP/EXMPA: Sample Asset Management updates Schedule 13G (6.10%)"
    assert ga.payload["percent_of_class"] == 6.1
    assert "not_evaluated" not in ga.payload  # the cover page names Example Corp
    assert ga.payload["holders"] == [
        {"name": "Sample Asset Management", "percent": 6.1, "shares": 4_200_000.0}
    ]

    d = events[new_13d]
    assert (d.subtype, d.severity) == ("SCHEDULE 13D", S.HIGH)
    assert d.title.startswith(
        "EXMP/EXMPA: Sample Activist Fund LP reports a stake of 9.80% (Schedule 13D"
    )

    da = events[old_13da]
    assert (da.subtype, da.severity) == ("SCHEDULE 13D/A", S.MEDIUM)
    # Old HTML filings are not fetched at all.
    assert not any(u.endswith((".htm",)) and "sc13" in u for u in server.urls())


# -- late filings, delistings -------------------------------------------------------------


def test_late_filing_notice():
    acc = "0001234567-26-000060"
    routes = {SUBMISSIONS: submissions([row(acc, "NT 10-Q", "2026-11-16T21:30:00.000Z")])}
    source, _ = make(routes)
    (event,) = source.fetch(query())
    assert (event.type, event.subtype, event.severity) == (
        EventType.LATE_FILING,
        "NT 10-Q",
        S.HIGH,
    )
    assert event.title == "EXMP/EXMPA: late filing notice (NT 10-Q)"


FORM25_EQUITY = (
    "<p>FORM 25</p><p>Example Corp - Sample Exchange LLC</p>"
    "<p>(Exact name of Issuer as specified in its charter, and name of Exchange):</p>"
    "<p>1 Sample Plaza, Springfield</p>"
    "<p>(Address of principal executive offices):</p>"
    "<p>Class A common stock - $0.01 par value</p>"
    "<p>(Description of class of securities):</p>"
)


def test_form25_equity_and_notes():
    equity, notes = "0001234567-26-000070", "0001234567-26-000071"
    routes = {
        SUBMISSIONS: submissions(
            [
                row(equity, "25", "2026-11-20T21:00:00.000Z", primary="f25.htm"),
                row(notes, "25-NSE", "2026-11-19T21:00:00.000Z", primary="f25n.htm"),
            ]
        ),
        folder(equity) + "f25.htm": FORM25_EQUITY,
        folder(notes) + "f25n.htm": FORM25_EQUITY.replace(
            "Class A common stock - $0.01 par value", "4.125% Notes due 2031"
        ),
    }
    source, _ = make(routes)
    events = {e.source_ref: e for e in source.fetch(query())}
    eq = events[equity]
    assert (eq.type, eq.severity) == (EventType.DELISTING, S.HIGH)
    assert eq.payload["security_class"] == "Class A common stock - $0.01 par value"
    assert eq.payload["security_class_kind"] == "equity"
    assert eq.title == (
        "EXMP/EXMPA: notice of removal from listing (Form 25): "
        "Class A common stock - $0.01 par value"
    )
    assert "another exchange" in eq.summary
    nt = events[notes]
    assert (nt.severity, nt.payload["security_class_kind"]) == (S.LOW, "other")


def test_delisting_class_parser():
    assert parse_delisting_class("nothing here") == (None, "unknown")
    assert (
        parse_delisting_class(
            "x): Warrants to purchase common stock (Description of class of securities)"
        )[1]
        == "other"
    )
    assert (
        parse_delisting_class("x): Ordinary shares (Description of class of securities)")[1]
        == "equity"
    )


# -- periodic reports: restatement flag and going concern ---------------------------------

TENK, TENQ = "0001234567-26-000080", "0001234567-26-000081"
FILING_SUMMARY = (
    '<?xml version="1.0" encoding="utf-8"?><FilingSummary><MyReports>'
    "<Report><HtmlFileName>R2.htm</HtmlFileName><MenuCategory>Statements</MenuCategory>"
    "<Position>2</Position></Report>"
    "<Report><HtmlFileName>R1.htm</HtmlFileName><MenuCategory>Cover</MenuCategory>"
    "<Position>1</Position></Report></MyReports></FilingSummary>"
)


def cover(flag: str) -> str:
    return (
        '<table><tr class="re"><td class="pl"><a class="a" onclick="Show.showAR( this, '
        "'defref_dei_DocumentFinStmtErrorCorrectionFlag', window );\">Document Financial "
        f'Statement Error Correction [Flag]</a></td><td class="text">{flag}<span></span></td>'
        "</tr></table>"
    )


def efts_body(accessions: list[str]) -> dict:
    return {
        "hits": {
            "total": {"value": len(accessions), "relation": "eq"},
            "hits": [
                {"_id": f"{a}:doc.htm", "_source": {"adsh": a, "form": "10-Q", "ciks": [CIK]}}
                for a in accessions
            ],
        }
    }


def periodic_routes(flag: str, efts) -> dict:
    return {
        SUBMISSIONS: submissions(
            [
                row(TENQ, "10-Q", "2026-11-05T21:01:47.000Z", primary="q.htm", xbrl=1),
                row(TENK, "10-K", "2026-11-04T21:08:27.000Z", primary="k.htm", xbrl=1),
            ]
        ),
        folder(TENK) + "FilingSummary.xml": FILING_SUMMARY,
        folder(TENK) + "R1.htm": cover(flag),
        EFTS: efts,
    }


def test_restatement_flag_and_going_concern_upgrade_periodic_reports():
    source, server = make(periodic_routes("true", efts_body([TENQ])))
    events = {e.source_ref: e for e in source.fetch(query())}
    k = events[TENK]
    assert (k.type, k.severity, k.subtype) == (EventType.RESTATEMENT, S.HIGH, "10-K")
    assert k.payload["error_correction_flag"] is True
    assert k.payload["going_concern_text"] is False
    assert k.title == (
        "EXMP/EXMPA: 10-K marks a correction of an error in previously issued financial statements"
    )
    q = events[TENQ]
    assert (q.type, q.severity) == (EventType.GOING_CONCERN, S.HIGH)
    assert q.title == "EXMP/EXMPA: 10-Q mentions substantial doubt about going concern"
    assert "Read the filing" in q.summary
    assert "error_correction_flag" not in q.payload  # the cover flag is a 10-K item
    # One full-text search covers both reports.
    assert server.urls().count(EFTS) == 1
    params = dict(next(r for r in server.requests if r.url.host == "efts.sec.gov").url.params)
    assert params["q"] == '"substantial doubt" "going concern"'
    assert params["ciks"] == CIK
    assert (params["startdt"], params["enddt"]) == ("2026-11-03", "2026-11-06")


def test_clean_periodic_reports_stay_info():
    source, _ = make(periodic_routes("false", efts_body([])))
    events = {e.source_ref: e for e in source.fetch(query())}
    assert (events[TENK].type, events[TENK].severity) == (EventType.SEC_FILING, S.INFO)
    assert events[TENK].payload["error_correction_flag"] is False
    assert events[TENQ].title == "EXMP/EXMPA: 10-Q filed"


def test_failed_checks_are_marked_not_evaluated():
    routes = periodic_routes("false", (500, "error"))
    del routes[folder(TENK) + "FilingSummary.xml"]
    source, _ = make(routes)
    events = {e.source_ref: e for e in source.fetch(query())}
    assert events[TENK].payload["not_evaluated"] == {
        "error_correction_flag": "fetch_failed",
        "going_concern": "search_failed",
    }
    assert events[TENK].payload["error_correction_flag"] is None
    assert events[TENQ].payload["going_concern_text"] is None
    assert events[TENQ].type is EventType.SEC_FILING


def test_fresh_negative_going_concern_result_is_not_cached():
    store = Store(":memory:")
    routes = periodic_routes("false", efts_body([]))
    source, server = make(routes, store=store)
    fresh = query(start=date(2026, 11, 1))
    fresh = fresh.model_copy(update={"today": date(2026, 11, 6)})  # 1-2 days after filing
    source.fetch(fresh)
    source.fetch(fresh)
    assert server.urls().count(EFTS) == 2  # index may lag: asked again
    source.fetch(query())  # today 2026-12-12: settled, cached afterwards
    source.fetch(query())
    assert server.urls().count(EFTS) == 3


# -- fund series ----------------------------------------------------------------------------


def atom(entries: list[tuple[str, str, str]]) -> str:
    body = "".join(
        f"<entry><content type='text/xml'><accession-number>{acc}</accession-number>"
        f"<filing-date>{day}</filing-date><filing-href>{folder(acc, 3333333)}{acc}-index.htm"
        f"</filing-href><filing-type>{form}</filing-type></content>"
        f"<updated>{day}T16:30:00-05:00</updated></entry>"
        for acc, form, day in entries
    )
    return f'<?xml version="1.0" encoding="ISO-8859-1" ?><feed xmlns="http://www.w3.org/2005/Atom">{body}</feed>'


def test_fund_series_filings():
    routes = {
        BROWSE: atom(
            [
                ("0003333333-26-000010", "497", "2026-12-01"),
                ("0003333333-26-000009", "NPORT-P", "2026-11-25"),
                ("0003333333-26-000008", "N-CSRS", "2026-11-05"),
                ("0003333333-26-000007", "485BPOS", "2026-08-01"),
            ]
        )
    }
    source, server = make(routes)
    events = source.fetch(query(symbols=["FNDX"]))
    assert [(e.subtype, e.type, e.severity) for e in events] == [
        ("N-CSRS", EventType.FUND_FILING, S.INFO),
        ("497", EventType.FUND_FILING, S.LOW),
    ]
    prospectus = events[1]
    assert prospectus.symbol == "FNDX" and prospectus.cik == "0003333333"
    assert prospectus.payload["series_id"] == "S000000001"
    assert prospectus.title.startswith("FNDX: prospectus or supplement filed (497)")
    assert (
        prospectus.url == f"{folder('0003333333-26-000010', 3333333)}0003333333-26-000010-index.htm"
    )
    assert source.last_report.skipped_filings == 1  # NPORT-P
    assert not any("submissions" in u for u in server.urls())


# -- issuers, windows, failures ---------------------------------------------------------------


def test_window_filter_skips_documents_outside_it():
    old = "0001234567-26-000001"
    routes = {
        SUBMISSIONS: submissions(
            [row(old, "4", "2026-06-01T21:00:00.000Z", primary="xslF345X06/ownership.xml")]
        )
    }
    source, server = make(routes)
    assert source.fetch(query()) == []
    assert server.urls()[-1] == SUBMISSIONS


def test_not_covered_symbols_and_info_fallback():
    other = "https://data.sec.gov/submissions/CIK0005555555.json"
    routes = {
        other: submissions([row("0005555555-26-000001", "NT 10-K", "2026-11-30T21:00:00.000Z")])
    }
    source, _ = make(routes)
    q = query(symbols=["NOPE", "OTHR"], info={"OTHR": info("OTHR", cik="5555555")})
    (event,) = source.fetch(q)
    assert (event.symbol, event.cik) == ("OTHR", "0005555555")
    assert source.last_report.not_covered == ["NOPE"]
    assert source.last_report.notes == ["Not found on SEC EDGAR: NOPE."]


def test_one_failing_issuer_does_not_hide_the_others():
    trust = "https://data.sec.gov/submissions/CIK0002222222.json"
    routes = {
        SUBMISSIONS: submissions([row(EARN_ACC, "8-K", "2026-11-02T21:00:00.000Z", items="1.03")]),
        trust: (503, "busy"),
    }
    source, _ = make(routes)
    events = source.fetch(query(symbols=["EXMP", "TRST"]))
    assert [e.symbol for e in events] == ["EXMP"]
    assert len(source.last_report.failures) == 1
    assert source.last_report.failures[0].startswith("TRST: SEC EDGAR could not be reached")
    only_trust, _ = make(routes)
    with pytest.raises(SourceError) as err:
        only_trust.fetch(query(symbols=["TRST"]))
    assert err.value.retryable


def test_ticker_map_outage_falls_back_to_known_ciks():
    routes = {
        "https://www.sec.gov/files/company_tickers.json": (503, "down"),
        SUBMISSIONS: submissions([row(EARN_ACC, "8-K", "2026-11-02T21:00:00.000Z", items="1.03")]),
    }
    source, _ = make(routes)
    q = query(symbols=["EXMP", "ZZZ"], info={"EXMP": info("EXMP", cik="0001234567")})
    (event,) = source.fetch(q)
    assert event.symbol == "EXMP"
    # ZZZ was never looked up: it is "not checked", not "not on EDGAR".
    assert source.last_report.not_covered == []
    assert source.last_report.not_checked == ["ZZZ"]
    assert source.last_report.failures == [
        "Not checked, because the SEC ticker lists could not be loaded: ZZZ."
    ]
    assert source.last_report.notes[0].startswith("The SEC ticker lists could not be loaded")


def test_unlisted_forms_are_counted_as_skipped():
    routes = {
        SUBMISSIONS: submissions(
            [
                row("0001234567-26-000090", "144", "2026-11-02T21:00:00.000Z"),
                row("0001234567-26-000091", "S-8", "2026-11-03T21:00:00.000Z"),
            ]
        )
    }
    source, _ = make(routes)
    assert source.fetch(query()) == []
    assert source.last_report.skipped_filings == 2


# -- earnings cadence -------------------------------------------------------------------------

RELEASES = [
    ("0001234567-25-000090", "2025-10-29T20:01:48.000Z"),  # quarter ended 2025-09
    ("0001234567-26-000012", "2026-02-04T21:01:37.000Z"),  # 2025-12
    ("0001234567-26-000043", "2026-04-29T20:01:35.000Z"),  # 2026-03
    ("0001234567-26-000066", "2026-07-22T20:01:36.000Z"),  # 2026-06
    ("0001234567-26-000080", "2026-10-28T20:01:33.000Z"),  # 2026-09
]


def cadence(rows: list[dict], fye: str | None = "1231", **kw):
    server = FakeSec({**TICKERS, SUBMISSIONS: submissions(rows, fye=fye)})
    fake = FakeTime()
    http = Http(transport=httpx.MockTransport(server), sleep=fake.sleep, clock=fake.clock)
    client = SecClient(http, None, CONTACT, sleep=fake.sleep, clock=fake.clock)
    return EarningsSecCadenceSource(client, **kw), server


def release_rows(releases=RELEASES) -> list[dict]:
    return [row(acc, "8-K", ts, items="2.02,9.01") for acc, ts in reversed(releases)]


def test_fiscal_period_rules():
    assert fiscal_period_for(date(2026, 10, 28), "1231") == (
        date(2026, 9, 30),
        "fiscal_year_end:1231",
    )
    assert fiscal_period_for(date(2026, 2, 4), "1231")[0] == date(2025, 12, 31)
    assert fiscal_period_for(date(2026, 8, 1), "0930")[0] == date(2026, 6, 30)
    # 52/53-week year ending near the 25th of January.
    assert fiscal_period_for(date(2026, 11, 19), "0125")[0] == date(2026, 10, 25)
    assert next_quarter_end(date(2026, 10, 25), "0125") == date(2027, 1, 25)
    # Fiscal year ending in February: quarter ends at month end.
    assert fiscal_period_for(date(2026, 4, 10), "0228")[0] == date(2026, 2, 28)
    assert fiscal_period_for(date(2026, 7, 1), "0228")[0] == date(2026, 5, 31)
    assert fiscal_period_for(date(2026, 7, 1), None) == (date(2026, 6, 30), "calendar_assumed")


def test_cadence_occurred_and_estimated_same_quarter_last_year():
    source, _ = cadence(release_rows())
    q = query(start=date(2026, 9, 1), end=date(2027, 3, 31))
    occurred, estimated = source.fetch(q)

    assert occurred.dedupe_key == "earn:EXMP:2026-09"
    assert (occurred.type, occurred.date_status) == (EventType.EARNINGS, DateStatus.OCCURRED)
    assert occurred.date == date(2026, 10, 28) and occurred.time_of_day is TimeOfDay.AMC
    assert occurred.time == datetime(2026, 10, 28, 20, 1, 33, tzinfo=UTC)
    assert occurred.source == "earnings_sec_cadence"
    assert occurred.source_ref == "0001234567-26-000080"
    assert occurred.payload["fiscal_period"] == "2026-09"
    assert occurred.title == "EXMP/EXMPA: earnings released (quarter ended 2026-09)"

    # Same quarter last year: Wed 2026-02-04 + 52 weeks = Wed 2027-02-03.
    assert estimated.dedupe_key == "earn:EXMP:2026-12"
    assert estimated.date == date(2027, 2, 3)
    assert estimated.date.weekday() == date(2026, 2, 4).weekday() == 2
    assert estimated.date_status is DateStatus.ESTIMATED
    assert estimated.time is None
    assert estimated.time_of_day is TimeOfDay.AMC  # the last four releases were all after close
    assert estimated.payload["method"] == "same_quarter_last_year"
    assert estimated.payload["based_on_accession"] == "0001234567-26-000012"
    assert estimated.payload["flags"] == ["estimated"]
    assert estimated.payload["overdue"] is False
    assert (
        estimated.title
        == "EXMP/EXMPA: earnings expected around 2027-02-03 (estimated from past filings)"
    )
    assert "2026-02-04" in estimated.summary
    # The next one (2026-04-29 + 364 = 2027-04-28) is after the window end.
    assert_plain_json([occurred, estimated])


def test_cadence_key_uses_cik_when_classification_knows_it():
    source, _ = cadence(release_rows())
    q = query(
        start=date(2026, 10, 1),
        end=date(2026, 10, 31),
        info={"EXMPA": info("EXMPA", cik="1234567")},
    )
    (event,) = source.fetch(q)
    assert event.dedupe_key == "earn:0001234567:2026-09"
    assert earnings_issuer_id(["EXMP"], {}) == "EXMP"


def test_cadence_thirteen_week_fallback_and_overdue():
    source, _ = cadence(release_rows(RELEASES[-2:]))
    q = EventQuery(
        symbols=["EXMP"], start=date(2027, 1, 1), end=date(2027, 6, 30), today=date(2027, 2, 10)
    )
    first, second = source.fetch(q)
    # No release for the 2025-12 quarter: 2026-10-28 + 13 weeks = 2027-01-27 (a Wednesday).
    assert (first.date, first.payload["fiscal_period"]) == (date(2027, 1, 27), "2026-12")
    assert first.payload["method"] == "last_release_plus_13_weeks"
    assert first.payload["overdue"] is True
    assert first.summary.endswith("no results filing has appeared yet.")
    # 2027-03 quarter: 2026-04 is missing too (only two releases), so 26 weeks after.
    assert (second.date, second.payload["fiscal_period"]) == (date(2027, 4, 28), "2027-03")
    assert second.payload["overdue"] is False


def test_cadence_non_december_fiscal_year():
    rows = [row("0001234567-26-000099", "8-K", "2026-11-19T21:20:00.000Z", items="2.02")]
    source, _ = cadence(rows, fye="0125")
    (occurred,) = source.fetch(query(start=date(2026, 11, 1), end=date(2026, 12, 31)))
    assert occurred.payload["fiscal_period"] == "2026-10"
    assert occurred.payload["fiscal_period_basis"] == "fiscal_year_end:0125"
    assert occurred.time_of_day is TimeOfDay.AMC


def test_cadence_without_fiscal_year_end_says_calendar_assumed():
    source, _ = cadence(release_rows(), fye=None)
    (event,) = source.fetch(query(start=date(2026, 10, 1), end=date(2026, 10, 31)))
    assert event.payload["fiscal_period_basis"] == "calendar_assumed"


def test_cadence_first_release_of_a_quarter_wins_and_amendments_ignored():
    rows = [
        row("0001234567-26-000085", "8-K/A", "2026-11-20T21:00:00.000Z", items="2.02"),
        row("0001234567-26-000084", "8-K", "2026-11-15T13:00:00.000Z", items="2.02,7.01"),
        row("0001234567-26-000080", "8-K", "2026-10-28T20:01:33.000Z", items="2.02,9.01"),
    ]
    source, _ = cadence(rows)
    (event,) = source.fetch(query(start=date(2026, 10, 1), end=date(2026, 11, 30)))
    assert event.source_ref == "0001234567-26-000080"
    assert event.payload["releases"] == ["0001234567-26-000080", "0001234567-26-000084"]


def test_cadence_without_releases_reports_it():
    rows = [row("0001234567-26-000001", "10-Q", "2026-11-05T21:00:00.000Z")]
    source, _ = cadence(rows)
    assert source.fetch(query()) == []
    assert source.last_report.notes == [
        "EXMP/EXMPA: no 8-K Item 2.02 earnings releases on file; no estimate made."
    ]


def test_cadence_skips_fund_series_and_fails_loudly_when_nothing_works():
    source, server = cadence(release_rows())
    assert source.fetch(query(symbols=["FNDX"])) == []
    assert not any("browse-edgar" in u for u in server.urls())
    broken = FakeSec({**TICKERS, SUBMISSIONS: (503, "busy")})
    fake = FakeTime()
    client = SecClient(
        Http(transport=httpx.MockTransport(broken), sleep=fake.sleep, clock=fake.clock),
        None,
        CONTACT,
        sleep=fake.sleep,
        clock=fake.clock,
    )
    with pytest.raises(SourceError):
        EarningsSecCadenceSource(client).fetch(query())


def test_cadence_and_filing_source_share_one_submissions_fetch():
    store = Store(":memory:")
    rows = [row(EARN_ACC, "8-K", "2026-10-28T20:01:33.000Z", items="2.02,9.01")]
    routes = {SUBMISSIONS: submissions(rows), index_url(EARN_ACC): index_page(EARN_ACC, [])}
    source, server = make(routes, store=store)
    EarningsSecCadenceSource(source.client).fetch(query())
    source.fetch(query())
    assert server.urls().count(SUBMISSIONS) == 1


@pytest.mark.live
def test_live_ibkr_filings_and_cadence():
    client = SecClient(Http(), None, "admin@example.com")
    q = EventQuery(symbols=["IBKR"], start=date(2026, 10, 1), end=date(2027, 3, 31), today=TODAY)
    events = {e.source_ref: e for e in SecEdgarSource(client).fetch(q)}
    earnings_8k = events["0001381197-26-000154"]
    assert earnings_8k.payload["items"] == ["2.02", "9.01"]
    assert earnings_8k.payload["exhibit"]["type"] == "EX-99.1"
    estimates = [
        e
        for e in EarningsSecCadenceSource(client).fetch(q)
        if e.date_status is DateStatus.ESTIMATED
    ]
    # The cadence estimate for IBKR's Q4 2026 release (last year's Q4 release date
    # plus 52 weeks) is 2027-01-19.
    assert estimates[0].date == date(2027, 1, 19)


# -- holders, ticker map outages, series feeds, amendments, Form 4 -----------------------------


def holder_13g_xml(issuer_cik: str, issuer: str, holder: str, pct: float) -> str:
    """Structured 13G (X0202 layout, prefixed namespace as some filing agents write it)."""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sch:edgarSubmission xmlns:sch="http://www.sec.gov/edgar/schedule13g">'
        "<sch:headerData><sch:submissionType>SCHEDULE 13G</sch:submissionType>"
        "<sch:filerInfo><sch:filer><sch:filerCredentials><sch:cik>0001234567</sch:cik>"
        "</sch:filerCredentials></sch:filer></sch:filerInfo></sch:headerData>"
        "<sch:formData><sch:coverPageHeader>"
        "<sch:securitiesClassTitle>Class A Ordinary Shares</sch:securitiesClassTitle>"
        f"<sch:issuerInfo><sch:issuerCik>{issuer_cik}</sch:issuerCik>"
        f"<sch:issuerName>{issuer}</sch:issuerName></sch:issuerInfo></sch:coverPageHeader>"
        "<sch:coverPageHeaderReportingPersonDetails>"
        f"<sch:reportingPersonName>{holder}</sch:reportingPersonName>"
        f"<sch:classPercent>{pct}</sch:classPercent>"
        "</sch:coverPageHeaderReportingPersonDetails></sch:formData></sch:edgarSubmission>"
    )


def test_filings_where_the_held_company_is_the_holder_are_not_its_events():
    # A held company that owns stakes in other companies files 13G and Form 4 as the
    # reporting person; EDGAR lists those filings under its own CIK as well.
    own_13g, about_us, own_f4 = (
        "0001234567-26-000062",
        "0000900005-26-000005",
        "0001234567-26-000063",
    )
    xml_doc = "xslSCHEDULE_13G_X02/primary_doc.xml"
    other_issuer_f4 = form4_xml([("P", 1_000_000, 5.0)], owner="Example Corp").replace(
        "<issuerCik>0001234567</issuerCik><issuerName>Example Corp</issuerName>",
        "<issuerCik>0007777777</issuerCik><issuerName>Sample Robotics Inc</issuerName>",
    )
    routes = {
        SUBMISSIONS: submissions(
            [
                row(own_13g, "SCHEDULE 13G", "2026-11-20T21:00:00.000Z", primary=xml_doc),
                row(about_us, "SCHEDULE 13G", "2026-11-19T21:00:00.000Z", primary=xml_doc),
                row(own_f4, "4", "2026-11-18T21:00:00.000Z", primary="xslF345X06/f4.xml"),
            ]
        ),
        folder(own_13g) + "primary_doc.xml": holder_13g_xml(
            "0007777777", "Sample Robotics Inc", "Example Corp", 7.3
        ),
        folder(about_us) + "primary_doc.xml": holder_13g_xml(
            CIK, "Example Corp", "Sample Asset Management", 5.2
        ),
        folder(own_f4) + "f4.xml": other_issuer_f4,
    }
    source, _ = make(routes)
    events = source.fetch(query())
    assert [e.source_ref for e in events] == [about_us]
    assert events[0].title == (
        "EXMP/EXMPA: Sample Asset Management reports a passive stake of 5.20% (Schedule 13G)"
    )
    assert source.last_report.skipped_filings == 2


def test_parse_form4_reads_issuer_cik():
    assert parse_form4(form4_xml([("S", 1, 1.0)])).issuer_cik == CIK


def test_ticker_map_outage_without_known_ciks_is_a_source_error():
    routes = {"https://www.sec.gov/files/company_tickers.json": (503, "down")}
    source, server = make(routes)
    with pytest.raises(SourceError) as err:
        source.fetch(query(symbols=["EXMP"]))
    assert err.value.retryable
    # Not checked is not the same as "not on EDGAR".
    assert source.last_report.not_covered == []
    assert source.last_report.not_checked == ["EXMP"]
    cadence_source = EarningsSecCadenceSource(source.client)
    with pytest.raises(SourceError):
        cadence_source.fetch(query(symbols=["EXMP"]))
    assert cadence_source.last_report.not_checked == ["EXMP"]


def test_malformed_series_id_in_classification_is_not_a_crash():
    source, server = make({"https://www.sec.gov/files/company_tickers.json": (503, "down")})
    q = query(symbols=["ODD"], info={"ODD": info("ODD", cik="3333333", series="not-a-series")})
    assert source.fetch(q) == []
    assert source.last_report.not_covered == ["ODD"]
    assert not any("browse-edgar" in u for u in server.urls())


def test_invalid_series_feed_count_is_rejected_up_front():
    with pytest.raises(ValueError):
        make({}, series_feed_count=15)


def test_series_feed_that_does_not_reach_the_window_start_says_so():
    entries = [(f"0003333333-26-{i:06d}", "497K", f"2026-11-{30 - i:02d}") for i in range(10)]
    source, _ = make({BROWSE: atom(entries)}, series_feed_count=10)
    events = source.fetch(query(symbols=["FNDX"], start=date(2026, 1, 1)))
    assert len(events) == 10
    assert source.last_report.notes == [
        "FNDX: the EDGAR series feed only reaches back to 2026-11-21; "
        "older filings in the requested period were not checked."
    ]
    # A feed with fewer entries than requested is complete.
    short, _ = make({BROWSE: atom(entries[:3])}, series_feed_count=10)
    short.fetch(query(symbols=["FNDX"], start=date(2026, 1, 1)))
    assert short.last_report.notes == []


def test_periodic_amendment_links_the_original_report():
    original, amendment = "0001234567-26-000020", "0001234567-26-000095"
    routes = {
        SUBMISSIONS: submissions(
            [
                row(amendment, "10-K/A", "2026-11-25T21:00:00.000Z", report="2025-12-31"),
                row(original, "10-K", "2026-02-20T21:00:00.000Z", report="2025-12-31"),
            ]
        )
    }
    source, _ = make(routes, check_going_concern=False, check_restatement_flag=False)
    (event,) = source.fetch(query())
    assert (event.subtype, event.severity) == ("10-K/A", S.LOW)
    assert event.payload["amends"] == original


def test_form4_fetch_failure_is_not_called_a_parse_failure():
    routes = form4_routes(form4_xml([("S", 10, 10.0)]))
    routes[F4_DOC] = (503, "busy")
    source, _ = make(routes)
    assert source.fetch(query()) == []
    assert source.last_report.notes == [
        "EXMP/EXMPA: 1 Form 4 filings could not be read or parsed and were skipped."
    ]


@pytest.mark.parametrize(
    ("cls", "kind"),
    [
        ("Common Stock and Preferred Stock Purchase Rights", "equity"),
        ("Class A Common Stock, par value $0.01 per share", "equity"),
        ("American Depositary Shares, each representing one ordinary share", "equity"),
        ("Warrants, each exercisable for one share of Common Stock", "other"),
        ("1.375% Notes due 2029", "other"),
        ("Depositary Shares, each a 1/1000th interest in a share of 5.25% Preferred", "other"),
    ],
)
def test_delisting_class_is_decided_by_the_leading_noun(cls, kind):
    text = f"(Address of principal executive offices): {cls} (Description of class of securities)"
    assert parse_delisting_class(text) == (cls, kind)


def test_fiscal_year_ending_in_the_first_days_of_a_month_counts_as_previous_month_end():
    # 52/53-week year ending on the Saturday nearest December 31 (EDGAR "0102").
    assert fiscal_period_for(date(2026, 2, 10), "0102")[0] == date(2025, 12, 31)
    assert fiscal_period_for(date(2026, 4, 28), "0102")[0] == date(2026, 3, 31)
    assert next_quarter_end(date(2025, 12, 31), "0102") == date(2026, 3, 31)
    # Year ending early February (retailer, "0201"): quarters end Jan/Apr/Jul/Oct.
    assert fiscal_period_for(date(2026, 3, 5), "0201")[0] == date(2026, 1, 31)
