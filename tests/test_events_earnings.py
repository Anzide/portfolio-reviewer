import json
import logging
import stat
from datetime import UTC, date, datetime
from datetime import time as dtime

import httpx
import pandas as pd
import pytest

from portfolio_reviewer.events.base import EventQuery, EventSource, SourceError
from portfolio_reviewer.events.earnings import (
    EarningsAlphaVantageSource,
    EarningsFinnhubSource,
    EarningsYahooSource,
    YahooError,
    YahooGate,
    build_earnings_sources,
    classify_time_of_day,
    earnings_dedupe_key,
    infer_fiscal_period,
    parse_alphavantage_calendar,
    snap_to_month_end,
    to_utc,
)
from portfolio_reviewer.events.models import DateStatus, EventSeverity, TimeOfDay
from portfolio_reviewer.marketdata.base import Provenance, SecurityInfo
from portfolio_reviewer.net import Http

TODAY = date(2026, 12, 12)


def epoch(*args: int) -> int:
    return int(datetime(*args, tzinfo=UTC).timestamp())


def sec_info(symbol: str, *, quote_type: str = "EQUITY", cik: str | None = None) -> SecurityInfo:
    return SecurityInfo(
        symbol=symbol,
        quote_type=quote_type,
        cik=cik,
        provenance=Provenance(source="test", fetched_at=datetime(2026, 12, 12, tzinfo=UTC)),
    )


def query(symbols, *, info=None, start=date(2026, 10, 1), end=date(2027, 3, 31)) -> EventQuery:
    return EventQuery(symbols=symbols, info=info or {}, start=start, end=end, today=TODAY)


def earnings_frame(rows) -> pd.DataFrame:
    """rows: (New York wall time, estimate, reported, surprise %) newest first."""
    index = pd.DatetimeIndex(pd.to_datetime([r[0] for r in rows])).tz_localize("America/New_York")
    return pd.DataFrame(
        {
            "EPS Estimate": [r[1] for r in rows],
            "Reported EPS": [r[2] for r in rows],
            "Surprise(%)": [r[3] for r in rows],
        },
        index=index,
    )


class FakeYahoo:
    def __init__(self, info=None, frames=None, errors=None):
        self.infos = info or {}
        self.frames = frames or {}
        self.errors = errors or {}  # (method, symbol) -> list of exceptions to raise first
        self.calls: list[tuple[str, str]] = []

    def _maybe_fail(self, method, symbol):
        pending = self.errors.get((method, symbol))
        if pending:
            raise pending.pop(0)

    def info(self, symbol):
        self.calls.append(("info", symbol))
        self._maybe_fail("info", symbol)
        return self.infos.get(symbol)

    def earnings_dates(self, symbol):
        self.calls.append(("earnings_dates", symbol))
        self._maybe_fail("earnings_dates", symbol)
        return self.frames.get(symbol)

    def actions_history(self, symbol, period):
        raise AssertionError("not used by the earnings source")


def yahoo_source(client, **kwargs):
    sleeps: list[float] = []
    source = EarningsYahooSource(client, sleep=sleeps.append, **kwargs)
    return source, sleeps


# -- pure helpers ---------------------------------------------------------------------


def test_snap_to_month_end_handles_52_53_week_quarters():
    assert snap_to_month_end(date(2026, 10, 25)) == date(2026, 10, 31)  # NVDA-style quarter end
    assert snap_to_month_end(date(2027, 2, 1)) == date(2027, 1, 31)
    assert snap_to_month_end(date(2026, 9, 30)) == date(2026, 9, 30)
    assert snap_to_month_end(date(2026, 9, 27)) == date(2026, 9, 30)


@pytest.mark.parametrize(
    ("report", "anchor", "expected"),
    [
        (date(2027, 2, 3), date(2026, 9, 30), ("2026-12", "cycle")),  # calendar-year company
        (date(2026, 7, 22), date(2026, 9, 30), ("2026-06", "cycle")),  # past row before anchor
        (date(2026, 12, 14), date(2026, 8, 31), ("2026-11", "cycle")),  # May fiscal year
        (date(2027, 2, 24), date(2026, 10, 25), ("2027-01", "cycle")),  # 52/53-week year
        (date(2026, 10, 15), None, ("2026-09", "calendar_assumed")),
    ],
)
def test_infer_fiscal_period(report, anchor, expected):
    assert infer_fiscal_period(report, anchor) == expected


def test_to_utc_reads_yfinance_epoch_seconds_and_iso_strings():
    # Research: get_info() returns epoch seconds; 1797282000 = 2026-12-14T21:00Z.
    assert to_utc(1797282000) == datetime(2026, 12, 14, 21, 0, tzinfo=UTC)
    assert to_utc("2026-12-14T21:00:00Z") == datetime(2026, 12, 14, 21, 0, tzinfo=UTC)
    assert to_utc(None) is None and to_utc(float("nan")) is None and to_utc("garbage") is None


def test_time_of_day_buckets():
    assert classify_time_of_day(dtime(7, 0)) is TimeOfDay.BMO
    assert classify_time_of_day(dtime(9, 30)) is TimeOfDay.INTRADAY
    assert classify_time_of_day(dtime(16, 0)) is TimeOfDay.AMC
    assert classify_time_of_day(dtime(16, 5)) is TimeOfDay.AMC


def test_dedupe_key_uses_cik_when_known():
    assert earnings_dedupe_key("goog", None, "2026-12") == "earn:GOOG:2026-12"
    assert earnings_dedupe_key("GOOG", "0001652044", "2026-12") == "earn:0001652044:2026-12"


# -- Yahoo -----------------------------------------------------------------------------


ACME_FRAME = earnings_frame(
    [
        ("2027-02-03 16:00", 1.50, None, None),
        ("2026-10-28 16:00", 1.20, 1.08, -10.0),
        ("2026-07-22 16:00", 1.10, 1.12, 1.82),
    ]
)
ACME_INFO_ESTIMATED = {
    "quoteType": "EQUITY",
    "earningsTimestampStart": epoch(2027, 2, 3, 21, 0),  # 16:00 New York
    "earningsTimestampEnd": epoch(2027, 2, 3, 21, 0),
    "isEarningsDateEstimate": True,
    "mostRecentQuarter": epoch(2026, 9, 30),
}


def test_yahoo_estimated_upcoming_and_reported_quarters():
    client = FakeYahoo(info={"ACME": ACME_INFO_ESTIMATED}, frames={"ACME": ACME_FRAME})
    source, _ = yahoo_source(client)
    events = {e.dedupe_key: e for e in source.fetch(query(["ACME"]))}

    assert set(events) == {"earn:ACME:2026-12", "earn:ACME:2026-09"}  # July is outside the window
    upcoming = events["earn:ACME:2026-12"]
    assert upcoming.date == date(2027, 2, 3)
    assert upcoming.date_status is DateStatus.ESTIMATED
    # 16:00 ET with an estimated date is Yahoo's placeholder: no time, only a hint.
    assert upcoming.time is None and upcoming.time_of_day is TimeOfDay.UNKNOWN
    assert upcoming.payload["time_of_day_hint"] == "amc"
    assert upcoming.payload["eps_estimate"] == 1.5
    assert upcoming.severity is EventSeverity.MEDIUM
    assert upcoming.title == "ACME earnings for the quarter ending 2026-12 (estimated date)"
    history = upcoming.payload["history"]["earnings_yahoo"]
    assert [h["fiscal_period"] for h in history] == ["2026-09", "2026-06"]

    reported = events["earn:ACME:2026-09"]
    assert reported.date_status is DateStatus.OCCURRED
    assert reported.time_of_day is TimeOfDay.AMC
    assert reported.payload["surprises"]["earnings_yahoo"] == {
        "eps_actual": 1.08,
        "eps_estimate": 1.2,
        "surprise_frac": -0.1,
        "eps_basis": "normalized",
    }
    assert reported.severity is EventSeverity.HIGH  # |surprise| >= 10%
    assert reported.source == "earnings_yahoo" and reported.symbols == ["ACME"]
    json.dumps([e.model_dump(mode="json") for e in events.values()], allow_nan=False)


def test_yahoo_confirmed_date_gets_time_and_session():
    info = {
        "quoteType": "EQUITY",
        "earningsTimestampStart": 1797282000,  # 2026-12-14 16:00 ET (research ORCL value)
        "earningsTimestampEnd": 1797282000,
        "isEarningsDateEstimate": False,
        "mostRecentQuarter": epoch(2026, 8, 31),
        "earningsCallTimestampStart": epoch(2026, 12, 14, 22, 0),
    }
    source, _ = yahoo_source(FakeYahoo(info={"ORCX": info}, frames={"ORCX": None}))
    [event] = source.fetch(query(["ORCX"]))
    assert event.dedupe_key == "earn:ORCX:2026-11"
    assert event.date_status is DateStatus.CONFIRMED
    assert event.time == datetime(2026, 12, 14, 21, 0, tzinfo=UTC)
    assert event.time_of_day is TimeOfDay.AMC
    assert event.payload["call_time"] == "2026-12-14T22:00:00+00:00"
    assert event.title == "ORCX earnings for the quarter ending 2026-11"


def test_yahoo_date_window_and_unknown_confirmation():
    info = {
        "quoteType": "EQUITY",
        "earningsTimestampStart": epoch(2027, 1, 19, 13, 0),
        "earningsTimestampEnd": epoch(2027, 1, 26, 13, 0),
        "mostRecentQuarter": epoch(2026, 9, 30),
    }
    source, _ = yahoo_source(FakeYahoo(info={"WIN": info}, frames={}))
    [event] = source.fetch(query(["WIN"]))
    assert event.date == date(2027, 1, 19)
    assert event.date_status is DateStatus.ESTIMATED
    assert event.payload["window_start"] == "2027-01-19"
    assert event.payload["window_end"] == "2027-01-26"
    assert event.payload["confirmation_known"] is False


def test_yahoo_without_quarter_anchor_says_period_is_assumed():
    info = {"quoteType": "EQUITY", "earningsTimestampStart": epoch(2027, 1, 20, 21, 0)}
    source, _ = yahoo_source(FakeYahoo(info={"NOQ": info}))
    [event] = source.fetch(query(["NOQ"]))
    assert event.payload["fiscal_period"] == "2026-12"
    assert event.payload["fiscal_period_basis"] == "calendar_assumed"


def test_yahoo_skips_funds_without_calling_the_earnings_table():
    client = FakeYahoo(info={"SPYX": {"quoteType": "ETF"}, "ACME": ACME_INFO_ESTIMATED})
    source, _ = yahoo_source(client)
    events = source.fetch(
        query(["FUNDX", "SPYX", "ACME"], info={"FUNDX": sec_info("FUNDX", quote_type="ETF")})
    )
    assert ("info", "FUNDX") not in client.calls  # classified as a fund up front
    assert ("earnings_dates", "SPYX") not in client.calls  # Yahoo says ETF
    assert {e.symbol for e in events} == {"ACME"}


def test_yahoo_share_classes_are_one_issuer():
    client = FakeYahoo(info={"GOOG": ACME_INFO_ESTIMATED}, frames={"GOOG": ACME_FRAME})
    source, _ = yahoo_source(client)
    cik = "0001652044"
    events = source.fetch(
        query(
            ["GOOG", "GOOGL"],
            info={"GOOG": sec_info("GOOG", cik=cik), "GOOGL": sec_info("GOOGL", cik=cik)},
        )
    )
    assert [c for c in client.calls if c[0] == "info"] == [("info", "GOOG")]
    upcoming = next(e for e in events if e.date_status is DateStatus.ESTIMATED)
    assert upcoming.dedupe_key == "earn:0001652044:2026-12"
    assert upcoming.symbols == ["GOOG", "GOOGL"] and upcoming.cik == cik
    assert upcoming.title.startswith("GOOG/GOOGL earnings")


def test_yahoo_spacing_and_backoff_on_rate_limit():
    errors = {("info", "BBB"): [YahooError("Too Many Requests", rate_limited=True)]}
    client = FakeYahoo(info={"AAA": ACME_INFO_ESTIMATED, "BBB": ACME_INFO_ESTIMATED}, errors=errors)
    source, sleeps = yahoo_source(client, spacing_s=1.5, backoff_s=5.0)
    events = source.fetch(query(["AAA", "BBB"]))
    assert sleeps == [1.5, 5.0]  # spacing before BBB, then one backoff
    assert {e.symbol for e in events} == {"AAA", "BBB"}


def test_yahoo_persistent_failure_raises_and_returns_nothing():
    errors = {("info", "BBB"): [YahooError("Too Many Requests", rate_limited=True)] * 3}
    client = FakeYahoo(
        info={"AAA": ACME_INFO_ESTIMATED, "BBB": ACME_INFO_ESTIMATED, "CCC": ACME_INFO_ESTIMATED},
        errors=errors,
    )
    source, sleeps = yahoo_source(client, max_retries=2, backoff_s=2.0, spacing_s=0)
    with pytest.raises(SourceError) as excinfo:
        source.fetch(query(["AAA", "BBB", "CCC"]))
    assert "BBB" in str(excinfo.value)
    assert sleeps == [2.0, 4.0]
    assert ("info", "CCC") not in client.calls  # stopped after the rate limit
    assert excinfo.value.failed_symbols == ["BBB", "CCC"]


def test_yahoo_unexpected_table_shape_is_an_error_not_empty():
    bad = pd.DataFrame(
        {"Estimate": [1.0]}, index=pd.DatetimeIndex([pd.Timestamp("2026-10-28", tz="UTC")])
    )
    source, _ = yahoo_source(FakeYahoo(info={"ACME": ACME_INFO_ESTIMATED}, frames={"ACME": bad}))
    with pytest.raises(SourceError, match="unexpected shape"):
        source.fetch(query(["ACME"]))


def test_yahoo_uncovered_symbol_is_absent():
    source, _ = yahoo_source(FakeYahoo(info={}))
    assert source.fetch(query(["ZZZ"])) == []


def test_yahoo_source_satisfies_protocol_and_chinese_title():
    source, _ = yahoo_source(FakeYahoo(info={"ACME": ACME_INFO_ESTIMATED}), lang="zh")
    assert isinstance(source, EventSource) and source.requires_consent is True
    [event] = source.fetch(query(["ACME"]))
    assert event.title == "ACME 财报（截至 2026-12 的季度，日期为预计）"


# -- Alpha Vantage ----------------------------------------------------------------------

AV_CSV = (
    "symbol,name,reportDate,fiscalDateEnding,estimate,currency,timeOfTheDay\r\n"
    "ACME,ACME CORP,2026-12-14,2026-11-30,1.56,USD,post-market\r\n"
    "BRK-B,BERKSHIRE TEST,2027-02-27,2026-12-31,,USD,\r\n"
    "SUNR,SUNRISE INC,2027-01-20,2026-12-31,0.40,USD,pre-market\r\n"
    "LATE,LATE INC,2027-06-30,2027-05-31,0.10,USD,\r\n"
    "OTHR,NOT HELD,2026-12-15,2026-11-30,0.20,USD,post-market\r\n"
)


def av_http(bodies: list[str], seen: list[httpx.Request]) -> Http:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, text=bodies[min(len(seen), len(bodies)) - 1])

    return Http(transport=httpx.MockTransport(handler), sleep=lambda s: None)


def test_alphavantage_parses_whole_market_calendar_once_per_day():
    seen: list[httpx.Request] = []
    source = EarningsAlphaVantageSource(av_http([AV_CSV], seen), "AVKEY123456")
    q = query(["ACME", "BRK.B", "SUNR", "LATE"])
    events = {e.symbol: e for e in source.fetch(q)}
    assert set(events) == {"ACME", "BRK.B", "SUNR"}  # LATE is after the window, OTHR not held
    acme = events["ACME"]
    assert acme.dedupe_key == "earn:ACME:2026-11"
    assert acme.date == date(2026, 12, 14)
    assert acme.time_of_day is TimeOfDay.AMC
    assert acme.date_status is DateStatus.ESTIMATED
    assert (
        acme.payload["eps_estimate"] == 1.56 and acme.payload["fiscal_period_basis"] == "provider"
    )
    assert events["SUNR"].time_of_day is TimeOfDay.BMO
    assert events["BRK.B"].payload["eps_estimate"] is None
    assert events["BRK.B"].time_of_day is TimeOfDay.UNKNOWN
    params = seen[0].url.params
    assert params["function"] == "EARNINGS_CALENDAR" and params["horizon"] == "3month"

    source.fetch(q)
    assert len(seen) == 1  # same day: no second call
    source.fetch(q.model_copy(update={"today": date(2026, 12, 13)}))
    assert len(seen) == 2


def test_alphavantage_refusal_as_split_characters_is_an_error_and_keeps_cache():
    header = "symbol,name,reportDate,fiscalDateEnding,estimate,currency,timeOfTheDay"
    garbage = f"{header}\r\nI,n,f,o,r,m,a\r\n"
    seen: list[httpx.Request] = []
    source = EarningsAlphaVantageSource(av_http([AV_CSV, garbage], seen), "AVKEY123456")
    q = query(["ACME"])
    assert len(source.fetch(q)) == 1
    with pytest.raises(SourceError, match="malformed") as excinfo:
        source.fetch(q.model_copy(update={"today": date(2026, 12, 13)}))
    assert excinfo.value.retryable is False
    assert source._cache is not None and source._cache[0] == TODAY  # last good calendar kept


def test_alphavantage_json_message_is_an_error_without_the_key():
    body = json.dumps({"Information": "The key AVKEY123456 has reached its daily limit."})
    source = EarningsAlphaVantageSource(av_http([body], []), "AVKEY123456")
    with pytest.raises(SourceError) as excinfo:
        source.fetch(query(["ACME"]))
    assert "AVKEY123456" not in str(excinfo.value)
    assert "daily limit" in str(excinfo.value)


def test_alphavantage_http_error_hides_key():
    def handler(request):
        return httpx.Response(503)

    http = Http(transport=httpx.MockTransport(handler), sleep=lambda s: None)
    source = EarningsAlphaVantageSource(http, "AVKEY123456")
    with pytest.raises(SourceError) as excinfo:
        source.fetch(query(["ACME"]))
    assert "AVKEY123456" not in str(excinfo.value) and excinfo.value.retryable


def test_parse_alphavantage_rejects_bad_rows():
    with pytest.raises(ValueError):
        parse_alphavantage_calendar("")
    with pytest.raises(ValueError):
        parse_alphavantage_calendar("a,b,c\r\n1,2,3\r\n")
    with pytest.raises(ValueError, match="estimate"):
        parse_alphavantage_calendar(
            "symbol,name,reportDate,fiscalDateEnding,estimate,currency\r\nX,X,2026-12-14,2026-11-30,abc,USD\r\n"
        )
    assert (
        parse_alphavantage_calendar(
            "symbol,name,reportDate,fiscalDateEnding,estimate,currency,timeOfTheDay\r\n"
        )
        == []
    )


# -- Finnhub ----------------------------------------------------------------------------


def finnhub_http(routes: dict[str, object], seen: list[httpx.Request], status: int = 200) -> Http:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if status != 200:
            return httpx.Response(status, json={"error": "Invalid API key"})
        return httpx.Response(200, json=routes[request.url.path])

    return Http(transport=httpx.MockTransport(handler), sleep=lambda s: None)


FH_SURPRISES = [
    {"actual": 0.9, "estimate": 1.0, "period": "2026-10-26", "quarter": 3, "surprise": -0.1,
     "surprisePercent": -10.0, "symbol": "ACME", "year": 2027},
    {"actual": 0.8, "estimate": 0.75, "period": "2026-07-27", "quarter": 2, "surprise": 0.05,
     "surprisePercent": 6.6667, "symbol": "ACME", "year": 2027},
]  # fmt: skip
FH_CALENDAR = {
    "earningsCalendar": [
        {"date": "2027-02-24", "epsActual": None, "epsEstimate": 1.1, "hour": "amc", "quarter": 4,
         "revenueActual": None, "revenueEstimate": 5.0e9, "symbol": "ACME", "year": 2027},
        {"date": "2026-11-18", "epsActual": 0.9, "epsEstimate": 1.0, "hour": "bmo", "quarter": 3,
         "revenueActual": 4.1e9, "revenueEstimate": 4.0e9, "symbol": "ACME", "year": 2027},
    ]
}  # fmt: skip


def test_finnhub_calendar_with_fiscal_period_from_surprises():
    seen: list[httpx.Request] = []
    routes = {"/api/v1/calendar/earnings": FH_CALENDAR, "/api/v1/stock/earnings": FH_SURPRISES}
    source = EarningsFinnhubSource(finnhub_http(routes, seen), "FHTOKEN987654")
    events = {e.date: e for e in source.fetch(query(["ACME"]))}

    upcoming = events[date(2027, 2, 24)]
    # Anchor: fiscal 2027 Q3 ended 2026-10-26 (-> 2026-10); Q4 is one quarter later.
    assert upcoming.dedupe_key == "earn:ACME:2027-01"
    assert upcoming.payload["fiscal_period_basis"] == "provider"
    assert upcoming.time_of_day is TimeOfDay.AMC
    assert upcoming.date_status is DateStatus.ESTIMATED
    assert upcoming.payload["history"]["earnings_finnhub"][0]["surprise_frac"] == -0.1

    reported = events[date(2026, 11, 18)]
    assert reported.dedupe_key == "earn:ACME:2026-10"
    assert reported.time_of_day is TimeOfDay.BMO
    assert reported.date_status is DateStatus.OCCURRED
    assert reported.payload["surprises"]["earnings_finnhub"]["surprise_frac"] == -0.1
    assert reported.payload["surprises"]["earnings_finnhub"]["surprise_computed"] is False
    assert reported.severity is EventSeverity.HIGH

    calendar_request = next(r for r in seen if r.url.path.endswith("/calendar/earnings"))
    assert calendar_request.url.params["from"] == "2026-10-01"
    assert calendar_request.url.params["to"] == "2027-03-31"
    assert calendar_request.url.params["symbol"] == "ACME"


def test_finnhub_auth_error_hides_token():
    source = EarningsFinnhubSource(finnhub_http({}, [], status=401), "FHTOKEN987654")
    with pytest.raises(SourceError) as excinfo:
        source.fetch(query(["ACME"]))
    assert "FHTOKEN987654" not in str(excinfo.value)
    assert excinfo.value.retryable is False


def test_finnhub_error_body_and_bad_shape():
    routes = {"/api/v1/stock/earnings": {"error": "You don't have access to this resource."}}
    with pytest.raises(SourceError, match="access"):
        EarningsFinnhubSource(finnhub_http(routes, []), "FHTOKEN987654").fetch(query(["ACME"]))
    routes = {
        "/api/v1/stock/earnings": FH_SURPRISES,
        "/api/v1/calendar/earnings": {"earningsCalendar": [{"date": "soon", "symbol": "ACME"}]},
    }
    with pytest.raises(SourceError, match="unexpected"):
        EarningsFinnhubSource(finnhub_http(routes, []), "FHTOKEN987654").fetch(query(["ACME"]))


def test_build_sources_enables_keyed_providers_only_with_a_key():
    http = Http(transport=httpx.MockTransport(lambda r: httpx.Response(200)), sleep=lambda s: None)
    assert [s.name for s in build_earnings_sources(http, {}, yahoo_client=FakeYahoo())] == [
        "earnings_yahoo"
    ]
    names = [
        s.name
        for s in build_earnings_sources(
            http, {"alphavantage": "AVKEY123456", "finnhub": " "}, yahoo_client=FakeYahoo()
        )
    ]
    assert names == ["earnings_yahoo", "earnings_alphavantage"]


# -- live -------------------------------------------------------------------------------


@pytest.mark.live
def test_live_yahoo_earnings_for_public_tickers():
    source = EarningsYahooSource(spacing_s=1.0)
    events = source.fetch(
        EventQuery(
            symbols=["GOOG", "GLD"],
            start=date.today(),
            end=date.today().replace(year=date.today().year + 1),
            today=date.today(),
        )
    )
    assert any(e.symbol == "GOOG" and e.date_status is not DateStatus.OCCURRED for e in events)
    assert not any(e.symbol == "GLD" for e in events)


# -- review fixes ------------------------------------------------------------------------


def test_yahoo_fresh_upcoming_date_beats_a_stale_past_estimate_for_the_same_quarter():
    # Yahoo's earnings table still shows the old estimated date (Dec 10, no results),
    # while get_info already has the new date (Dec 17). The quarter has not reported.
    frame = earnings_frame(
        [
            ("2026-12-10 16:00", 1.50, None, None),
            ("2026-07-22 16:00", 1.10, 1.12, 1.82),
        ]
    )
    info = {
        "quoteType": "EQUITY",
        "earningsTimestampStart": epoch(2026, 12, 17, 21, 0),
        "earningsTimestampEnd": epoch(2026, 12, 17, 21, 0),
        "isEarningsDateEstimate": False,
        "mostRecentQuarter": epoch(2026, 6, 30),
    }
    source, _ = yahoo_source(FakeYahoo(info={"SLIP": info}, frames={"SLIP": frame}))
    [event] = [e for e in source.fetch(query(["SLIP"])) if e.payload["fiscal_period"] == "2026-09"]
    assert event.date == date(2026, 12, 17)
    assert event.date_status is DateStatus.CONFIRMED
    assert event.subtype == "scheduled"
    assert event.payload["eps_estimate"] == 1.5  # carried over from the table row
    assert "results_missing" not in event.payload


class _FakeResponse:
    def __init__(self, status_code: int):
        self.status_code = status_code


class _FakeHTTPError(OSError):
    """Shaped like curl_cffi's HTTPError: carries the response."""

    def __init__(self, status_code: int, url: str):
        super().__init__(f"HTTP Error {status_code}: for url {url}")
        self.response = _FakeResponse(status_code)


class _FakeTicker:
    def __init__(self, exc: Exception):
        self._exc = exc

    def get_info(self):
        raise self._exc


class _FakeYf:
    def __init__(self, exc: Exception):
        self._exc = exc

    def Ticker(self, symbol):  # noqa: N802 - mirrors yfinance
        return _FakeTicker(self._exc)


@pytest.fixture
def yf_cache(tmp_path):
    """A private yfinance cache folder for the test. yfinance's cache location is
    process-wide: it is put back afterwards."""
    from yfinance import cache

    from portfolio_reviewer.marketdata import yahoo as yahoo_module

    managers = (cache._TzDBManager, cache._CookieDBManager, cache._ISINDBManager)
    before = [m.get_location() for m in managers]
    yield tmp_path / "home" / "cache" / "yfinance"
    for manager, location in zip(managers, before, strict=True):
        manager.set_location(location)
    yahoo_module._yfinance_cache_dir = None


@pytest.fixture
def client_raising(yf_cache):
    def make(exc: Exception):
        from portfolio_reviewer.events.earnings import YFinanceClient

        client = YFinanceClient(yf_cache)
        client._yf = _FakeYf(exc)
        return client

    return make


def test_yfinance_client_maps_http_404_to_not_covered(client_raising):
    # With hide_exceptions off, an unknown or delisted symbol makes get_info raise an
    # HTTP 404 error. That symbol is not covered; it must not fail the whole source.
    client = client_raising(_FakeHTTPError(404, "https://query2.finance.yahoo.com/x"))
    assert client.info("NOPE") is None
    source, _ = yahoo_source(client)
    assert source.fetch(query(["NOPE"])) == []


def test_yfinance_client_http_errors_are_classified_and_redacted(client_raising):
    url = "https://query2.finance.yahoo.com/v10/finance/quoteSummary/X?crumb=SECRETCRUMB42"
    with pytest.raises(YahooError) as excinfo:
        client_raising(_FakeHTTPError(503, url)).info("X")
    assert excinfo.value.retryable is True
    assert "SECRETCRUMB42" not in str(excinfo.value)
    with pytest.raises(YahooError) as excinfo:
        client_raising(_FakeHTTPError(429, url)).info("X")
    assert excinfo.value.rate_limited is True and excinfo.value.retryable is True
    assert excinfo.value.transport is False
    with pytest.raises(YahooError) as excinfo:
        client_raising(_FakeHTTPError(401, url)).info("X")
    assert "SECRETCRUMB42" not in str(excinfo.value)
    assert excinfo.value.retryable is False and excinfo.value.transport is False


def test_yfinance_client_counts_curl_connection_errors_as_transport(client_raising):
    # With the network down yfinance raises curl_cffi's DNSError / ProxyError, which
    # derive from its ConnectionError / RequestException: Yahoo was not reached.
    from curl_cffi.requests.exceptions import DNSError, ProxyError

    for exc in (DNSError("Could not resolve host: query2.finance.yahoo.com"), ProxyError("x")):
        with pytest.raises(YahooError) as excinfo:
            client_raising(exc).info("X")
        assert excinfo.value.retryable is True and excinfo.value.transport is True


def test_yfinance_client_keeps_its_caches_in_the_given_folder(yf_cache):
    # Without this, the events client wrote held tickers (tkr-tz.db) and Yahoo's
    # cookie to the shared ~/Library/Caches/py-yfinance whenever the market data
    # Yahoo provider had not set the folder first in the same process.
    from yfinance import cache

    from portfolio_reviewer.events.earnings import YFinanceClient

    YFinanceClient(yf_cache)
    assert yf_cache.is_dir() and stat.S_IMODE(yf_cache.stat().st_mode) == 0o700
    for manager in (cache._TzDBManager, cache._CookieDBManager, cache._ISINDBManager):
        assert manager.get_location() == str(yf_cache)


def test_yahoo_source_puts_yfinance_caches_in_the_data_folder(tmp_path, yf_cache):
    from yfinance import cache

    source = EarningsYahooSource()
    source.use_data_folder(tmp_path / "home")
    assert source.cache_dir == tmp_path / "home" / "cache" / "yfinance"
    assert source.client is not None  # builds the real client; no request is made
    assert cache._TzDBManager.get_location() == str(tmp_path / "home" / "cache" / "yfinance")


def _down(symbol: str) -> YahooError:
    return YahooError(f"ConnectError: {symbol}", retryable=True, transport=True)


def test_yahoo_source_stops_after_two_unreachable_calls(caplog):
    # Network down: every call fails with a transport error. The first call uses
    # its retries, the next is tried once, then Yahoo is left alone for the run.
    symbols = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    errors = {("info", s): [_down(s)] * 10 for s in symbols}
    client = FakeYahoo(info={s: ACME_INFO_ESTIMATED for s in symbols}, errors=errors)
    source, sleeps = yahoo_source(client, max_retries=2, backoff_s=5.0, spacing_s=1.5)
    with caplog.at_level(logging.WARNING, logger="portfolio_reviewer.events.earnings"):
        with pytest.raises(SourceError) as excinfo:
            source.fetch(query(symbols))
    assert client.calls == [("info", "AAA")] * 3 + [("info", "BBB")]
    assert sleeps == [5.0, 10.0, 1.5]
    assert excinfo.value.failed_symbols == symbols
    assert "could not be reached" in str(excinfo.value)
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and warnings[0].exc_info is None
    assert "\n" not in warnings[0].getMessage()


def test_yahoo_gate_is_shared_and_reset_for_the_next_refresh():
    from portfolio_reviewer.events.distributions import DistributionsSource

    gate = YahooGate()
    errors = {("info", s): [_down(s)] * 10 for s in ("AAA", "BBB")}
    earnings_client = FakeYahoo(info={"AAA": ACME_INFO_ESTIMATED}, errors=errors)
    earnings, _ = yahoo_source(earnings_client, gate=gate, spacing_s=0)
    with pytest.raises(SourceError):
        earnings.fetch(query(["AAA", "BBB"]))
    assert gate.unreachable

    class NoCalls:
        def actions_history(self, symbol, period):
            raise AssertionError("Yahoo was found unreachable in this run")

        def info(self, symbol):
            raise AssertionError("Yahoo was found unreachable in this run")

    distributions = DistributionsSource(NoCalls(), gate=gate, sleep=lambda s: None)
    with pytest.raises(SourceError, match="could not be reached") as excinfo:
        distributions.fetch(query(["AAA", "BBB"]))
    assert excinfo.value.failed_symbols == ["AAA", "BBB"]

    earnings.begin_refresh()  # the service does this before every refresh
    assert not gate.unreachable
    earnings._client = FakeYahoo(info={"AAA": ACME_INFO_ESTIMATED})
    assert {e.symbol for e in earnings.fetch(query(["AAA"]))} == {"AAA"}


def test_yahoo_answer_ends_the_unreachable_streak():
    # A transport failure, then an answer from Yahoo (a symbol it does not cover),
    # then another transport failure: never two in a row, so every symbol is asked.
    errors = {("info", "AAA"): [_down("AAA")] * 3, ("info", "CCC"): [_down("CCC")] * 3}
    client = FakeYahoo(info={"DDD": ACME_INFO_ESTIMATED}, errors=errors)
    source, _ = yahoo_source(client, max_retries=2, spacing_s=0)
    with pytest.raises(SourceError) as excinfo:
        source.fetch(query(["AAA", "BBB", "CCC", "DDD"]))
    assert ("info", "DDD") in client.calls
    assert excinfo.value.failed_symbols == ["AAA", "CCC"]
    assert "could not be reached" not in str(excinfo.value)


def test_unreachable_message_in_chinese():
    errors = {("info", s): [_down(s)] * 10 for s in ("AAA", "BBB")}
    source, _ = yahoo_source(FakeYahoo(info={}, errors=errors), lang="zh", spacing_s=0)
    with pytest.raises(SourceError) as excinfo:
        source.fetch(query(["AAA", "BBB"]))
    assert "无法连接 Yahoo Finance（ConnectError: BBB），本次其余的 Yahoo 请求已跳过" in str(
        excinfo.value
    )


def test_alphavantage_header_only_calendar_is_an_error_not_an_empty_market():
    # The whole-market 3-month calendar always has rows (1,276 on 2026-12-12); a body
    # with only the header is a refusal or a truncated response, not "no earnings".
    header = "symbol,name,reportDate,fiscalDateEnding,estimate,currency,timeOfTheDay\r\n"
    seen: list[httpx.Request] = []
    source = EarningsAlphaVantageSource(av_http([header], seen), "AVKEY123456")
    with pytest.raises(SourceError, match="malformed"):
        source.fetch(query(["ACME"]))
    assert source._cache is None


def test_yahoo_duplicate_rows_for_a_quarter_keep_the_one_with_results():
    # Two table rows fall in the same fiscal quarter: a later row without results
    # (for example a follow-up event) must not hide the row that has the reported EPS.
    frame = earnings_frame(
        [
            ("2026-11-05 10:00", None, None, None),
            ("2026-10-28 16:00", 1.20, 1.08, -10.0),
        ]
    )
    info = {"quoteType": "EQUITY", "mostRecentQuarter": epoch(2026, 9, 30)}
    source, _ = yahoo_source(FakeYahoo(info={"DUP": info}, frames={"DUP": frame}))
    [event] = source.fetch(query(["DUP"]))
    assert event.dedupe_key == "earn:DUP:2026-09"
    assert event.date == date(2026, 10, 28)
    assert event.payload["surprises"]["earnings_yahoo"]["eps_actual"] == 1.08
    assert event.payload["duplicate_rows"] == 1
    assert "results_missing" not in event.payload


def test_dedupe_key_and_issuer_groups_normalize_the_cik():
    # SEC cadence rows key by the zero-padded CIK; a provider that hands over
    # an unpadded CIK must produce the same key, and share classes whose CIKs
    # are spelled differently are still one issuer.
    assert earnings_dedupe_key("GOOG", "1652044", "2026-12") == "earn:0001652044:2026-12"
    assert earnings_dedupe_key("GOOG", "CIK1652044", "2026-12") == "earn:0001652044:2026-12"
    assert earnings_dedupe_key("GOOG", "not-a-cik", "2026-12") == "earn:GOOG:2026-12"
    client = FakeYahoo(info={"GOOG": ACME_INFO_ESTIMATED}, frames={"GOOG": ACME_FRAME})
    source, _ = yahoo_source(client)
    events = source.fetch(
        query(
            ["GOOG", "GOOGL"],
            info={
                "GOOG": sec_info("GOOG", cik="1652044"),
                "GOOGL": sec_info("GOOGL", cik="0001652044"),
            },
        )
    )
    assert [c for c in client.calls if c[0] == "info"] == [("info", "GOOG")]
    upcoming = next(e for e in events if e.date_status is DateStatus.ESTIMATED)
    assert upcoming.dedupe_key == "earn:0001652044:2026-12"
    assert upcoming.cik == "0001652044"
    assert upcoming.symbols == ["GOOG", "GOOGL"]
