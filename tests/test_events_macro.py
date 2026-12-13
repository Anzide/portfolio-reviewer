"""Macro calendar sources. Fixtures are hand-written in the shape of the real pages
(checked 2026-12-12) with made-up dates in 2030-2032."""

import json
from datetime import UTC, date, datetime
from datetime import time as dtime

import httpx
import pytest

from portfolio_reviewer.config import Config
from portfolio_reviewer.events.base import EventQuery, EventSource, SourceError
from portfolio_reviewer.events.macro import (
    MACRO_SEVERITY,
    BeaReleaseSource,
    BlsReleaseSource,
    FomcSource,
    TreasuryAuctionSource,
    build_macro_sources,
    classify_bea_summary,
    host_policies,
    parse_bls_schedule,
    parse_fed_rss,
    parse_fomc_calendar,
    parse_ics,
    parse_treasury_upcoming,
    period_label,
)
from portfolio_reviewer.events.models import DateStatus, EventSeverity, EventType, TimeOfDay
from portfolio_reviewer.net import Http

TODAY = date(2031, 3, 1)


def query(start=date(2030, 12, 1), end=date(2032, 2, 28), today=TODAY) -> EventQuery:
    return EventQuery(symbols=["SPY"], start=start, end=end, today=today)


def mock_http(
    routes: dict[str, httpx.Response | str | bytes | object], seen: list | None = None
) -> Http:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        body = routes.get(request.url.path)
        if body is None:
            return httpx.Response(404)
        if isinstance(body, httpx.Response):
            return body
        if isinstance(body, bytes):
            return httpx.Response(200, content=body)
        if isinstance(body, str):
            return httpx.Response(200, text=body)
        return httpx.Response(200, json=body)

    return Http(transport=httpx.MockTransport(handler), sleep=lambda s: None)


# -- FOMC -------------------------------------------------------------------------------


def fomc_row(month: str, dates: str, minutes: str = "", shaded: bool = False) -> str:
    shade = "fomc-meeting--shaded " if shaded else ""
    return f"""
        <div class="{shade}row fomc-meeting" ">
            <div class="{shade}fomc-meeting__month col-xs-5 col-sm-3 col-md-2">
                <strong>{month}</strong></div>
            <div class="fomc-meeting__date col-xs-4 col-sm-9 col-md-10 col-lg-1">{dates}</div>
            <div class="col-xs-12 col-md-4 col-lg-2">
               <strong>Statement:</strong><br>
               <a href="/x.pdf">PDF</a> | <a href="/x.htm">HTML</a><br>
            </div>
            <div class="col-xs-12 col-md-4 col-lg-3"><br></div>
            <div class="col-xs-12 col-md-4 col-lg-4 fomc-meeting__minutes">
                {minutes}
            </div>
        </div>"""


MINUTES_JAN = (
    '<strong>Minutes:</strong> <a href="/m.pdf">PDF</a> | <a href="/m.htm">HTML</a>'
    "<br>(Released February 19, 2031)"
)
MINUTES_DEC = (
    '<strong>Minutes:</strong> <a href="/m.pdf">PDF</a> | <a href="/m.htm">HTML</a>'
    "<br>(Released December 31, 2030)"
)

FOMC_PAGE = f"""<html><body>
<div class="panel panel-default">
    <div class="panel-heading"><h4><a id="1">2031 FOMC Meetings</a></h4></div>
    {fomc_row("January", "28-29", MINUTES_JAN)}
    {fomc_row("March", "18-19*", shaded=True)}
    {fomc_row("Apr/May", "30-1")}
    {fomc_row("June", "17-18*", shaded=True)}
    {fomc_row("July", "22 (notation vote)")}
    {fomc_row("October", "28-29", "<p>Monetary Policy Strategy Meeting</p>")}
    {fomc_row("November", "5 (cancelled)")}
    {fomc_row("December", "9-10*", shaded=True)}
    <div class="panel-footer">* Meeting associated with a Summary of Economic Projections.</div>
</div>
<div class="panel panel-default">
    <div class="panel-heading"><h4><a id="2">2030 FOMC Meetings</a></h4></div>
    {fomc_row("March", "3 (unscheduled)")}
    {fomc_row("December", "10-11*", MINUTES_DEC, shaded=True)}
</div>
<div class="row"><p>Note: A two-day meeting is scheduled for January 27-28, 2032. Each meeting
date is tentative until confirmed at the meeting immediately preceding it.</p></div>
</body></html>"""

FED_RSS = """﻿<?xml version="1.0" encoding="utf-8" ?>
<rss version="2.0"><channel>
  <title>FRB: Press Release - Monetary Policy</title>
  <item>
    <title>Federal Reserve issues FOMC statement</title>
    <link><![CDATA[https://www.federalreserve.gov/newsevents/pressreleases/monetary20310216a.htm]]></link>
    <pubDate><![CDATA[Sun, 16 Feb 2031 22:00:00 GMT]]></pubDate>
  </item>
  <item>
    <title>Minutes of the Federal Open Market Committee, January 28-29, 2031</title>
    <link><![CDATA[https://www.federalreserve.gov/newsevents/pressreleases/monetary20310219a.htm]]></link>
    <pubDate><![CDATA[Wed, 19 Feb 2031 19:00:00 GMT]]></pubDate>
  </item>
  <item>
    <title>Federal Reserve issues FOMC statement</title>
    <link><![CDATA[https://www.federalreserve.gov/newsevents/pressreleases/monetary20310129a.htm]]></link>
    <pubDate><![CDATA[Wed, 29 Jan 2031 19:00:00 GMT]]></pubDate>
  </item>
</channel></rss>""".encode()

FED_ROUTES = {
    "/monetarypolicy/fomccalendars.htm": FOMC_PAGE,
    "/feeds/press_monetary.xml": FED_RSS,
}


def test_parse_fomc_calendar_rows_and_labels():
    meetings = {m.end: m for m in parse_fomc_calendar(FOMC_PAGE)}
    assert sorted(meetings) == [
        date(2030, 3, 3),
        date(2030, 12, 11),
        date(2031, 1, 29),
        date(2031, 3, 19),
        date(2031, 5, 1),
        date(2031, 6, 18),
        date(2031, 7, 22),
        date(2031, 10, 29),
        date(2031, 12, 10),
        date(2032, 1, 28),
    ]  # the cancelled November meeting is left out
    assert meetings[date(2031, 5, 1)].start == date(2031, 4, 30)  # "Apr/May 30-1"
    assert meetings[date(2031, 3, 19)].sep and not meetings[date(2031, 1, 29)].sep
    assert meetings[date(2031, 1, 29)].minutes_released == date(2031, 2, 19)
    strategy = meetings[date(2031, 10, 29)]
    assert strategy.decision is False and strategy.label == "Monetary Policy Strategy Meeting"
    assert meetings[date(2031, 7, 22)].decision is False  # notation vote
    assert meetings[date(2030, 3, 3)].unscheduled is True
    assert meetings[date(2032, 1, 28)].from_note is True


def test_fomc_source_statuses_times_and_severity():
    events = FomcSource(mock_http(FED_ROUTES)).fetch(query())
    by_key = {e.dedupe_key: e for e in events}

    assert by_key["macro:FED:FOMC:2031-01-29"].date_status is DateStatus.OCCURRED
    march = by_key["macro:FED:FOMC:2031-03-19"]
    # Confirmed: the meeting immediately before it (January) has taken place.
    assert march.date_status is DateStatus.CONFIRMED
    assert march.time == datetime(2031, 3, 19, 18, 0, tzinfo=UTC)  # 14:00 EDT
    assert march.time_of_day is TimeOfDay.INTRADAY
    assert march.severity is EventSeverity.HIGH and march.subtype == "FOMC"
    assert march.title == "FOMC meeting and rate decision, with economic projections"
    assert march.payload["start_date"] == "2031-03-18" and march.payload["sep"] is True
    assert by_key["macro:FED:FOMC:2031-05-01"].date_status is DateStatus.TENTATIVE

    strategy = by_key["macro:FED:FOMC:2031-10-29"]
    assert strategy.payload["decision"] is False and strategy.subtype == "FOMC:no_decision"
    assert strategy.time is None and strategy.severity is EventSeverity.LOW
    assert (
        strategy.title == "FOMC meeting without a rate decision: Monetary Policy Strategy Meeting"
    )
    assert "macro:FED:FOMC-MINUTES:2031-10-29" not in by_key

    assert by_key["macro:FED:FOMC:2032-01-28"].date_status is DateStatus.TENTATIVE

    minutes_jan = by_key["macro:FED:FOMC-MINUTES:2031-01-29"]
    assert minutes_jan.date == date(2031, 2, 19) and minutes_jan.date_status is DateStatus.OCCURRED
    minutes_mar = by_key["macro:FED:FOMC-MINUTES:2031-03-19"]
    assert minutes_mar.date == date(2031, 4, 9) and minutes_mar.date_status is DateStatus.ESTIMATED

    # Unscheduled statement from the RSS on a date that is not a meeting.
    unscheduled = by_key["macro:FED:FOMC:2031-02-16"]
    assert unscheduled.severity is EventSeverity.CRITICAL
    assert unscheduled.payload["unscheduled"] is True
    assert unscheduled.time == datetime(2031, 2, 16, 22, 0, tzinfo=UTC)
    assert unscheduled.url.endswith("monetary20310216a.htm")
    # The scheduled January statement in the RSS does not create a second event.
    assert (
        sum(1 for e in events if e.date == date(2031, 1, 29) and e.subtype != "FOMC:minutes") == 1
    )

    assert all(e.type is EventType.MACRO and e.source == "macro_fed" for e in events)
    assert all(e.is_market_wide for e in events)
    json.dumps([e.model_dump(mode="json") for e in events], allow_nan=False)


def test_fomc_window_filters_by_event_date():
    events = FomcSource(mock_http(FED_ROUTES)).fetch(
        query(start=date(2031, 3, 1), end=date(2031, 3, 31))
    )
    assert [e.dedupe_key for e in events] == ["macro:FED:FOMC:2031-03-19"]


def test_fomc_chinese_titles():
    events = FomcSource(mock_http(FED_ROUTES), lang="zh").fetch(
        query(start=date(2031, 3, 19), end=date(2031, 3, 19))
    )
    assert events[0].title == "FOMC 会议及利率决议（含经济预测 SEP）"


@pytest.mark.parametrize(
    "page",
    [
        "<html><body>maintenance</body></html>",
        FOMC_PAGE.replace("17-18*", "mid-June"),
    ],
)
def test_fomc_layout_change_raises(page):
    routes = {**FED_ROUTES, "/monetarypolicy/fomccalendars.htm": page}
    with pytest.raises(SourceError) as excinfo:
        FomcSource(mock_http(routes)).fetch(query())
    assert excinfo.value.retryable is False


def test_fomc_rss_failure_or_bad_xml_raises():
    with pytest.raises(SourceError):
        FomcSource(
            mock_http({**FED_ROUTES, "/feeds/press_monetary.xml": httpx.Response(500)})
        ).fetch(query())
    with pytest.raises(SourceError):
        FomcSource(mock_http({**FED_ROUTES, "/feeds/press_monetary.xml": b"<html>not rss"})).fetch(
            query()
        )


def test_parse_fed_rss_handles_bom_and_entities():
    items = parse_fed_rss(FED_RSS)
    assert len(items) == 3 and items[0].published == datetime(2031, 2, 16, 22, 0, tzinfo=UTC)


# -- BLS ---------------------------------------------------------------------------------

BLS_CPI_PAGE = """<html><body>
<table id="main-content-table"><tr><td>navigation</td></tr></table>
<h2>Schedule of Releases for the Consumer Price Index</h2>
<table class="release-list">
<thead><tr><th>Reference Month</th><th>Release Date</th><th>Release Time</th></tr></thead>
<tbody>
<tr class="release-list-even-row"><td>January 2031</td><td>Feb. 12, 2031</td><td>08:30 AM</td></tr>
<tr class="release-list-odd-row"><td>February 2031</td><td>Mar. 12, 2031</td><td>08:30 AM</td></tr>
<tr class="release-list-even-row"><td>March 2031</td><td>To be announced</td><td></td></tr>
<tr class="release-list-odd-row"><td>August 2031</td><td>Sept. 11, 2031</td><td>08:30 AM</td></tr>
</tbody></table></body></html>"""

BLS_JOLTS_PAGE = BLS_CPI_PAGE.replace(
    "Consumer Price Index", "Job Openings and Labor Turnover Survey"
).replace("08:30 AM", "10:00 AM")


def test_parse_bls_schedule():
    rows = parse_bls_schedule(BLS_CPI_PAGE)
    assert [(r.reference_period, r.release_date, r.release_time) for r in rows] == [
        ("2031-01", date(2031, 2, 12), dtime(8, 30)),
        ("2031-02", date(2031, 3, 12), dtime(8, 30)),
        ("2031-08", date(2031, 9, 11), dtime(8, 30)),  # "Sept." abbreviation
    ]
    with pytest.raises(ValueError):
        parse_bls_schedule("<html>no table</html>")
    with pytest.raises(ValueError):
        parse_bls_schedule(BLS_CPI_PAGE.replace("Mar. 12, 2031", "Mar 12th 2031"))


def test_bls_source_sends_contact_user_agent_and_builds_events():
    seen: list[httpx.Request] = []
    routes = {
        "/schedule/news_release/cpi.htm": BLS_CPI_PAGE,
        "/schedule/news_release/jolts.htm": BLS_JOLTS_PAGE,
    }
    source = BlsReleaseSource(
        mock_http(routes, seen), "admin@example.com", releases=("CPI", "JOLTS")
    )
    events = {e.dedupe_key: e for e in source.fetch(query(end=date(2031, 6, 30)))}
    assert all(r.headers["user-agent"] == "portfolio-reviewer admin@example.com" for r in seen)

    cpi = events["macro:BLS:CPI:2031-02"]
    assert cpi.date == date(2031, 3, 12)
    assert cpi.time == datetime(2031, 3, 12, 12, 30, tzinfo=UTC)  # 08:30 EDT
    assert cpi.time_of_day is TimeOfDay.BMO
    assert cpi.date_status is DateStatus.CONFIRMED
    assert cpi.severity is EventSeverity.HIGH
    assert cpi.title == "Consumer Price Index (CPI) for February 2031"
    assert cpi.licence.value == "public_domain"
    assert events["macro:BLS:CPI:2031-01"].date_status is DateStatus.OCCURRED
    jolts = events["macro:BLS:JOLTS:2031-02"]
    assert jolts.time_of_day is TimeOfDay.INTRADAY and jolts.severity is EventSeverity.LOW
    assert "macro:BLS:CPI:2031-08" not in events  # after the window


def test_bls_source_chinese_title():
    source = BlsReleaseSource(
        mock_http({"/schedule/news_release/cpi.htm": BLS_CPI_PAGE}),
        "a@example.com",
        releases=("CPI",),
        lang="zh",
    )
    events = {e.dedupe_key: e for e in source.fetch(query())}
    assert events["macro:BLS:CPI:2031-02"].title == "消费者价格指数（CPI）：2031 年 2 月"


def test_bls_without_contact_refuses_before_any_request():
    seen: list[httpx.Request] = []
    source = BlsReleaseSource(mock_http({}, seen), "  ")
    with pytest.raises(SourceError, match="contact_email") as excinfo:
        source.fetch(query())
    assert excinfo.value.retryable is False and seen == []


def test_bls_403_is_a_source_error():
    routes = {"/schedule/news_release/cpi.htm": httpx.Response(403)}
    with pytest.raises(SourceError, match="403"):
        BlsReleaseSource(mock_http(routes), "a@example.com", releases=("CPI",)).fetch(query())


def test_bls_unknown_release_code():
    with pytest.raises(ValueError):
        BlsReleaseSource(mock_http({}), "a@example.com", releases=("XYZ",))


# -- ICS + BEA ---------------------------------------------------------------------------

BEA_ICS = (
    "BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID://BEA-Release-Calendar-Subscription//\r\n"
    "BEGIN:VEVENT\r\nSUMMARY:GDP (Advance Estimate)\\, 4th Quarter and Year 2030\r\n"
    "DTSTART;VALUE=DATE-TIME:20310130T133000Z\r\nUID:a1\r\nEND:VEVENT\r\n"
    "BEGIN:VEVENT\r\nSUMMARY:Personal Income and Outlays\\, December 2030\r\n"
    "DTSTART:20310130T133000Z\r\nUID:a2\r\nEND:VEVENT\r\n"
    "BEGIN:VEVENT\r\nSUMMARY:Gross Domestic Product by State and Personal Income by State\\, 4th"
    " Quarter 2030\r\nDTSTART:20310327T123000Z\r\nUID:a3\r\nEND:VEVENT\r\n"
    "BEGIN:VEVENT\r\nSUMMARY:GDP (Second Estimate) and Corporate Profits\\, 4th Quarter and"
    " Year 20\r\n 30\r\nDTSTART:20310227T133000Z\r\nUID:a4\r\nEND:VEVENT\r\n"
    "BEGIN:VEVENT\r\nSUMMARY:Gross Domestic Product\\, 4th Quarter and Year 2030"
    " (Third Estimate)\\, GDP by Industry\\, and Corporate Profits\r\n"
    "DTSTART;TZID=America/New_York:20310327T083000\r\n"
    "UID:a5\r\nEND:VEVENT\r\n"
    "BEGIN:VEVENT\r\nSUMMARY:Personal Income and Outlays\\, January and February 2031\r\n"
    "DTSTART;VALUE=DATE:20310328\r\nUID:a6\r\nEND:VEVENT\r\n"
    "BEGIN:VEVENT\r\nSUMMARY:U.S. International Trade in Goods and Services\\, January 2031\r\n"
    "DTSTART:20310305T133000Z\r\nUID:a7\r\nEND:VEVENT\r\n"
    "END:VCALENDAR\r\n"
)


def test_parse_ics_unfolds_unescapes_and_reads_time_zones():
    text = (
        "BEGIN:VCALENDAR\nBEGIN:VEVENT\nSUMMARY:Real Earnings\\; test\\\\x\\nline\n"
        "DTSTART;TZID=US-Eastern:20310312T083000\nEND:VEVENT\n"
        'BEGIN:VEVENT\nSUMMARY:Floating\nDTSTART;X-NOTE="a:b":20310104T100000\nEND:VEVENT\nEND:VCALENDAR\n'
    )
    first, second = parse_ics(text)
    assert first.summary == "Real Earnings; test\\x\nline"
    assert first.start == datetime(2031, 3, 12, 12, 30, tzinfo=UTC)  # BLS-style non-IANA TZID
    assert second.start == datetime(2031, 1, 4, 15, 0, tzinfo=UTC)  # floating = New York
    with pytest.raises(ValueError):
        parse_ics("<html>error page</html>")
    with pytest.raises(ValueError):
        parse_ics("BEGIN:VCALENDAR\nBEGIN:VEVENT\nSUMMARY:x\nEND:VEVENT\nEND:VCALENDAR")


@pytest.mark.parametrize(
    ("summary", "expected"),
    [
        ("GDP (Advance Estimate), 4th Quarter and Year 2030", ("GDP-ADVANCE", "2030Q4")),
        (
            "Gross Domestic Product, 3rd Quarter 2030 (Initial Estimate) and Corporate Profits",
            ("GDP-INITIAL", "2030Q3"),
        ),
        (
            "GDP (Third Estimate), Industries, Corporate Profits, State GDP, 1st Quarter 2031",
            ("GDP-THIRD", "2031Q1"),
        ),
        ("Personal Income and Outlays, October and November 2030", ("PCE", "2030-11")),
        ("GDP by County and Personal Income by County, 2030", None),
        ("Gross Domestic Product for Puerto Rico, 2029", None),
        ("U.S. International Trade in Goods and Services, December 2030", None),
    ],
)
def test_classify_bea_summary(summary, expected):
    result = classify_bea_summary(summary)
    assert (None if result is None else (result.release_code, result.reference_period)) == expected


def test_classify_bea_rejects_unreadable_gdp_title():
    with pytest.raises(ValueError):
        classify_bea_summary("GDP (Advance Estimate), Winter 2031")


def test_bea_source_events():
    events = {
        e.dedupe_key: e
        for e in BeaReleaseSource(
            mock_http({"/news/schedule/ics/online-calendar-subscription.ics": BEA_ICS})
        ).fetch(query())
    }
    assert set(events) == {
        "macro:BEA:GDP-ADVANCE:2030Q4",
        "macro:BEA:PCE:2030-12",
        "macro:BEA:GDP-SECOND:2030Q4",
        "macro:BEA:GDP-THIRD:2030Q4",
        "macro:BEA:PCE:2031-02",
    }
    advance = events["macro:BEA:GDP-ADVANCE:2030Q4"]
    assert advance.date == date(2031, 1, 30) and advance.date_status is DateStatus.OCCURRED
    assert advance.time == datetime(2031, 1, 30, 13, 30, tzinfo=UTC)
    assert advance.time_of_day is TimeOfDay.BMO and advance.severity is EventSeverity.HIGH
    assert advance.title == "GDP for Q4 2030, advance estimate"
    third = events["macro:BEA:GDP-THIRD:2030Q4"]
    assert (
        third.time == datetime(2031, 3, 27, 12, 30, tzinfo=UTC)
        and third.severity is EventSeverity.LOW
    )
    assert third.date_status is DateStatus.CONFIRMED
    pce = events["macro:BEA:PCE:2031-02"]
    assert pce.time is None and pce.time_of_day is TimeOfDay.UNKNOWN
    assert pce.title == "Personal income and outlays (PCE) for February 2031"


def test_bea_parse_failure_is_a_source_error():
    bad = BEA_ICS.replace("4th Quarter and Year 2030\r\n", "sometime\r\n", 1)
    with pytest.raises(SourceError):
        BeaReleaseSource(
            mock_http({"/news/schedule/ics/online-calendar-subscription.ics": bad})
        ).fetch(query())


def test_period_labels():
    assert period_label("2030Q4", "en") == "Q4 2030"
    assert period_label("2030Q4", "zh") == "2030 年第 4 季度"
    assert period_label("2031-02", "zh") == "2031 年 2 月"


# -- Treasury ----------------------------------------------------------------------------

TD_ROWS = [
    {"cusip": "912797AA1", "securityType": "Bill", "securityTerm": "13-Week", "type": "Bill",
     "auctionDate": None, "competitiveAuctionCloseDate": "2031-03-03T00:00:00",
     "competitiveAuctionCloseTime": "11:30 AM", "offeringAmount": "90000000000", "reopening": "No",
     "cashManagementBill": "No", "announcementDate": "2031-02-27T00:00:00",
     "issueDate": "2031-03-06T00:00:00", "maturityDate": "2031-06-05T00:00:00"},
    {"cusip": "91282CAA2", "securityType": "Note", "securityTerm": "9-Year 10-Month",
     "type": "Note",
     "auctionDate": None, "competitiveAuctionCloseDate": "2031-03-11T00:00:00",
     "competitiveAuctionCloseTime": "01:00 PM", "offeringAmount": "", "reopening": "Yes"},
    {"cusip": "91282CAB0", "securityType": "Note", "securityTerm": "4-Year 10-Month",
     "type": "TIPS",
     "auctionDate": None, "competitiveAuctionCloseDate": "2031-03-20T00:00:00",
     "competitiveAuctionCloseTime": "", "offeringAmount": "", "reopening": "Yes"},
    {"cusip": "91282CAC8", "securityType": "Note", "securityTerm": "1-Year 10-Month", "type": "FRN",
     "auctionDate": "2031-03-25T00:00:00", "competitiveAuctionCloseDate": "",
     "competitiveAuctionCloseTime": "", "offeringAmount": "", "reopening": "Yes"},
    {"cusip": "912797AB9", "securityType": "Bill", "securityTerm": "6-Week", "type": "Bill",
     "competitiveAuctionCloseDate": "2031-02-25T00:00:00", "cashManagementBill": "Yes",
     "offeringAmount": "50000000000"},
]  # fmt: skip


def test_parse_treasury_rows():
    auctions = {a.cusip: a for a in parse_treasury_upcoming(TD_ROWS)}
    bill = auctions["912797AA1"]
    assert bill.auction_date == date(2031, 3, 3)  # auctionDate is null in upcoming rows
    assert bill.close_time == dtime(11, 30) and bill.offering_amount == 9.0e10
    assert auctions["91282CAA2"].close_time == dtime(13, 0)
    assert auctions["91282CAA2"].term_years == pytest.approx(9.8333, abs=1e-4)
    assert auctions["91282CAC8"].auction_date == date(2031, 3, 25)
    assert auctions["912797AB9"].kind == "CMB"
    with pytest.raises(ValueError):
        parse_treasury_upcoming([{"securityTerm": "13-Week"}])
    with pytest.raises(ValueError):
        parse_treasury_upcoming({"error": "maintenance"})


def test_treasury_source_events():
    seen: list[httpx.Request] = []
    source = TreasuryAuctionSource(mock_http({"/TA_WS/securities/upcoming": TD_ROWS}, seen))
    events = {e.payload["cusip"]: e for e in source.fetch(query())}
    assert seen[0].url.params["format"] == "json"
    bill = events["912797AA1"]
    assert bill.dedupe_key == "macro:UST:AUCTION:912797AA1_2031-03-03"
    assert bill.time == datetime(2031, 3, 3, 16, 30, tzinfo=UTC)  # 11:30 EST
    assert bill.time_of_day is TimeOfDay.INTRADAY
    assert bill.date_status is DateStatus.CONFIRMED and bill.severity is EventSeverity.INFO
    assert bill.title == "Treasury auction: 13-Week Bill"
    ten_year = events["91282CAA2"]
    assert ten_year.date_status is DateStatus.TENTATIVE  # offering amount not announced yet
    assert ten_year.severity is EventSeverity.MEDIUM
    assert ten_year.title == "Treasury auction: 9-Year 10-Month Note (reopening)"
    assert events["91282CAB0"].severity is EventSeverity.LOW and events["91282CAB0"].time is None
    assert events["91282CAC8"].severity is EventSeverity.INFO  # FRN
    assert events["912797AB9"].date_status is DateStatus.OCCURRED
    json.dumps([e.model_dump(mode="json") for e in events.values()], allow_nan=False)


def test_treasury_bad_payload_is_a_source_error():
    with pytest.raises(SourceError):
        TreasuryAuctionSource(mock_http({"/TA_WS/securities/upcoming": [{"cusip": ""}]})).fetch(
            query()
        )
    with pytest.raises(SourceError):
        TreasuryAuctionSource(mock_http({"/TA_WS/securities/upcoming": "<html>"})).fetch(query())


# -- wiring --------------------------------------------------------------------------------


def test_host_policies_and_build_sources():
    policies = host_policies("me@example.com")
    assert policies["bls.gov"].user_agent == "portfolio-reviewer me@example.com"
    assert policies["federalreserve.gov"].user_agent is None
    assert host_policies("")["bls.gov"].user_agent is None

    config = Config()
    config.general.language = "zh"
    sources = build_macro_sources(mock_http({}), config)
    assert [s.name for s in sources] == ["macro_fed", "macro_bls", "macro_bea", "macro_treasury"]
    assert all(isinstance(s, EventSource) and s.requires_consent is False for s in sources)
    assert all(s.lang == "zh" for s in sources)


def test_severity_table_covers_every_code_used():
    for key in (
        "FED:FOMC",
        "BLS:CPI",
        "BLS:EMPSIT",
        "BEA:GDP-ADVANCE",
        "BEA:PCE",
        "UST:AUCTION-LONG",
    ):
        assert key in MACRO_SEVERITY


# -- live (official publishers; by hand only) ---------------------------------------------


def live_http() -> Http:
    return Http(policies=host_policies("admin@example.com"))


@pytest.mark.live
def test_live_fomc():
    today = date.today()
    events = FomcSource(live_http()).fetch(
        EventQuery(symbols=[], start=today, end=today.replace(year=today.year + 1), today=today)
    )
    assert any(e.subtype == "FOMC" for e in events)


@pytest.mark.live
def test_live_bls_bea_treasury():
    today = date.today()
    q = EventQuery(symbols=[], start=today, end=today.replace(year=today.year + 1), today=today)
    http = live_http()
    assert BlsReleaseSource(http, "admin@example.com", releases=("CPI",)).fetch(q)
    assert BeaReleaseSource(http).fetch(q)
    TreasuryAuctionSource(http).fetch(q)


def test_bill_auctions_are_recognised_and_coupon_auctions_are_not():
    from portfolio_reviewer.events.macro import is_bill_auction

    source = TreasuryAuctionSource(mock_http({"/TA_WS/securities/upcoming": TD_ROWS}))
    events = {e.payload["cusip"]: e for e in source.fetch(query())}
    assert is_bill_auction(events["912797AA1"])  # 13-week bill
    assert is_bill_auction(events["912797AB9"])  # cash management bill
    assert not is_bill_auction(events["91282CAA2"])  # note
    assert not is_bill_auction(events["91282CAB0"])
    assert not is_bill_auction(events["91282CAC8"])  # FRN
    other = events["91282CAA2"].model_copy(update={"type": EventType.EARNINGS})
    assert not is_bill_auction(other)
