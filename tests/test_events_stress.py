"""Stress-signal sources. Fixtures are synthetic: shaped like the real FRED graph
CSV, FRED API JSON, Cboe history CSV and FINRA short-interest rows (checked
2026-12-12), with made-up values, mostly in 2030-2031."""

import io
import json
import zipfile
from dataclasses import replace
from datetime import date, timedelta

import httpx
import pytest

from portfolio_reviewer.events.base import EventQuery, EventSource, SourceError
from portfolio_reviewer.events.models import EventSeverity, EventType, Licence
from portfolio_reviewer.events.stress import (
    CBOE_SERIES,
    FRED_API_NOTICE,
    FRED_SERIES,
    CboeIndexSource,
    FredStressSource,
    ShortInterestRow,
    ShortInterestSource,
    StressSeriesSpec,
    StressState,
    apply_alert_rule,
    build_stress_sources,
    classify_short_interest,
    classify_value,
    evaluate_series,
    latest_publication_on_or_before,
    parse_cboe_history,
    parse_finra_short_interest,
    parse_fred_api_observations,
    parse_fredgraph_response,
    publication_date,
    settlement_dates,
    trading_days_between,
)
from portfolio_reviewer.net import Http
from portfolio_reviewer.store.db import Store

HY = next(s for s in FRED_SERIES if s.series_id == "BAMLH0A0HYM2")
CURVE = next(s for s in FRED_SERIES if s.series_id == "T10Y2Y")
STLFSI = next(s for s in FRED_SERIES if s.series_id == "STLFSI4")


def weekdays(start: date, end: date) -> list[date]:
    out, d = [], start
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def mock_http(handler, seen: list | None = None) -> Http:
    def wrapped(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return handler(request)

    return Http(transport=httpx.MockTransport(wrapped), sleep=lambda s: None)


def query(today: date, *, back: int = 7, ahead: int = 14, symbols=()) -> EventQuery:
    return EventQuery(
        symbols=list(symbols),
        start=today - timedelta(days=back),
        end=today + timedelta(days=ahead),
        today=today,
    )


# -- alert rule -------------------------------------------------------------------------


def test_trading_days_between_skips_weekends_and_holidays():
    # (Fri 2031-01-17, Wed 2031-01-22]: Mon 20 is MLK day -> Tue 21, Wed 22.
    assert trading_days_between(date(2031, 1, 17), date(2031, 1, 22)) == 2
    assert trading_days_between(date(2031, 3, 3), date(2031, 3, 10)) == 5


def test_alert_rule_baseline_cooldown_and_unknown():
    n, e, u = StressState.NORMAL, StressState.ELEVATED, StressState.UNKNOWN
    days = [
        (date(2031, 3, 3), u),  # unknown: no baseline yet
        (date(2031, 3, 4), n),  # baseline, no alert
        (date(2031, 3, 5), e),  # first change: escalation
        (date(2031, 3, 6), n),  # 1 trading day later: waits
        (date(2031, 3, 7), u),  # unknown never alerts
        (date(2031, 3, 11), n),  # 4 trading days after 03-05: still waits
        (date(2031, 3, 12), n),  # 5 trading days: easing
        (date(2031, 3, 13), n),  # same state: nothing
    ]
    flags = apply_alert_rule(days, cooldown_trading_days=5)
    assert [a for a, _ in flags] == [None, None, "escalation", None, None, None, "easing", None]
    assert flags[2][1] is StressState.NORMAL
    assert flags[6][1] is StressState.ELEVATED


def test_alert_rule_weekly_series_has_no_extra_cooldown():
    n, e = StressState.NORMAL, StressState.ELEVATED
    flags = apply_alert_rule(
        [(date(2031, 3, 7), n), (date(2031, 3, 14), e), (date(2031, 3, 21), n)], weekly=True
    )
    assert [a for a, _ in flags] == [None, "escalation", "easing"]


def test_classify_value_levels_and_direction():
    assert classify_value(CURVE, -0.10, None) is StressState.ELEVATED  # inverted curve
    assert classify_value(CURVE, 0.25, None) is StressState.NORMAL
    assert classify_value(STLFSI, 1.2, None) is StressState.EXTREME
    assert classify_value(STLFSI, 0.3, None) is StressState.ELEVATED
    assert classify_value(STLFSI, -0.45, None) is StressState.NORMAL
    assert classify_value(HY, 3.0, None) is StressState.UNKNOWN  # no percentile
    assert classify_value(HY, 3.0, 0.95) is StressState.ELEVATED
    assert classify_value(HY, 3.0, 0.98) is StressState.EXTREME


def test_evaluate_series_percentile_window_and_minimum():
    spec = StressSeriesSpec(
        series_id="TEST",
        label={"en": "Test", "zh": "测试"},
        category="volatility",
        unit="index",
        method="percentile",
        elevated=0.90,
        extreme=0.98,
        window_years=1,
        min_window_obs=10,
    )
    days = [date(2031, 1, d) for d in range(1, 13)]
    values = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 5, 30]
    points = list(zip(days, values, strict=True)) + [(date(2031, 1, 13), float("nan"))]
    readings = evaluate_series(spec, points, evaluate_from=date(2031, 1, 1))
    assert len(readings) == 12  # the NaN is dropped
    assert all(r.state is StressState.UNKNOWN for r in readings[:9])
    assert readings[0].not_evaluated == "only 1 readings in the 1-year window; 10 are needed"
    # 2031-01-10: 19 is the highest of 10 readings -> percentile 1.0 -> extreme, baseline.
    assert readings[9].percentile == 1.0 and readings[9].state is StressState.EXTREME
    assert readings[9].alert is None
    # 2031-01-11: 5 is the lowest of 11 -> 1/11 = 0.0909 -> normal: easing alert.
    assert readings[10].percentile == pytest.approx(0.0909, abs=1e-4)
    assert readings[10].alert == "easing"
    # 2031-01-12: 30 -> extreme again, but only one trading day later: no alert.
    assert readings[11].state is StressState.EXTREME and readings[11].alert is None
    for r in readings:
        r.model_dump(mode="json")


# -- FRED -----------------------------------------------------------------------------------

TODAY = date(2031, 3, 14)  # Friday


def fred_csv(hy: dict[date, float], curve: dict[date, float]) -> str:
    lines = ["observation_date,BAMLH0A0HYM2,T10Y2Y"]
    for d in sorted(set(hy) | set(curve)):
        a = hy.get(d)
        b = curve.get(d)
        lines.append(f"{d.isoformat()},{'' if a is None else a},{'.' if b is None else b}")
    return "\n".join(lines) + "\n"


def fred_fixture() -> str:
    days = weekdays(date(2031, 1, 1), date(2031, 3, 13))
    # A slowly falling spread: every reading is the lowest so far (percentile 1/n).
    hy = {d: round(4.0 - 0.01 * i, 4) for i, d in enumerate(days)}
    hy[date(2031, 3, 11)] = 5.0  # jump: the highest of the window -> extreme
    hy[date(2031, 3, 12)] = 3.0
    hy[date(2031, 3, 13)] = 2.9
    curve = {d: 0.5 for d in days}
    curve[date(2031, 3, 12)] = -0.1
    curve[date(2031, 3, 13)] = -0.12
    return fred_csv(hy, curve)


def fred_source(http: Http, **kwargs) -> FredStressSource:
    specs = [replace(HY, window_years=1, min_window_obs=20), CURVE]
    return FredStressSource(http, series=specs, replay_days=30, **kwargs)


def test_fred_csv_source_events_alerts_and_licence():
    seen: list[httpx.Request] = []
    body = fred_fixture()
    http = mock_http(lambda r: httpx.Response(200, text=body), seen)
    source = fred_source(http)
    assert isinstance(source, EventSource)
    assert source.requires_consent is False and source.notice is None
    events = source.fetch(query(TODAY))
    assert len(seen) == 1
    assert seen[0].url.host == "fred.stlouisfed.org"
    assert seen[0].url.params["id"] == "BAMLH0A0HYM2,T10Y2Y"
    by_key = {e.dedupe_key: e for e in events}
    # In-window weekdays 03-07, 03-10 .. 03-13 for both series.
    assert len(events) == 10
    jump = by_key["stress:BAMLH0A0HYM2:2031-03-11"]
    assert jump.type is EventType.STRESS_SIGNAL and jump.is_market_wide
    assert jump.severity is EventSeverity.HIGH
    assert jump.payload["alert"] == "escalation"
    assert jump.payload["previous_state"] == "normal"
    assert jump.payload["percentile"] == 1.0
    assert jump.payload["via"] == "fredgraph_csv"
    assert jump.licence is Licence.INTERNAL_USE_ONLY
    assert "internal use only" in jump.payload["attribution"]
    assert jump.url == "https://fred.stlouisfed.org/series/BAMLH0A0HYM2"
    assert (
        jump.title == "High-yield credit spread (ICE BofA OAS) moved into the extreme range: 5.00%"
    )
    # The next day is back to normal, but inside the cooldown: no alert, info.
    after = by_key["stress:BAMLH0A0HYM2:2031-03-12"]
    assert after.payload["state"] == "normal" and after.payload["alert"] is None
    assert after.severity is EventSeverity.INFO
    inverted = by_key["stress:T10Y2Y:2031-03-12"]
    assert inverted.severity is EventSeverity.MEDIUM
    assert (
        inverted.title
        == "10-year minus 2-year Treasury yield moved into the inverted range: -0.10%"
    )
    assert by_key["stress:T10Y2Y:2031-03-13"].payload["alert"] is None
    for e in events:
        e.model_dump(mode="json")
    # Same day again: the history is reused, not downloaded twice.
    source.fetch(query(TODAY))
    assert len(seen) == 1


@pytest.mark.parametrize(
    ("series_id", "owner"),
    [
        ("BAMLH0A0HYM2", "ICE Data Indices"),
        ("BAMLC0A0CM", "ICE Data Indices"),
        ("BAMLH0A3HYC", "ICE Data Indices"),
        ("BAA10Y", "Moody's"),
        ("VIXCLS", "Chicago Board Options Exchange"),
    ],
)
def test_copyrighted_fred_series_are_internal_use_only_and_cite_their_owner(series_id, owner):
    spec = next(s for s in FRED_SERIES if s.series_id == series_id)
    assert spec.licence is Licence.INTERNAL_USE_ONLY
    assert spec.attribution.startswith(owner)
    assert "via FRED (internal use only, not for redistribution)" in spec.attribution


def test_public_fred_series_keep_their_publisher_attribution():
    internal = {"BAMLH0A0HYM2", "BAMLC0A0CM", "BAMLH0A3HYC", "BAA10Y", "VIXCLS"}
    for spec in FRED_SERIES:
        if spec.series_id not in internal:
            assert spec.licence is Licence.UNKNOWN
            assert spec.attribution.endswith("via FRED")


def test_fred_source_chinese_titles():
    http = mock_http(lambda r: httpx.Response(200, text=fred_fixture()))
    events = fred_source(http, lang="zh").fetch(query(TODAY))
    jump = next(e for e in events if e.dedupe_key == "stress:BAMLH0A0HYM2:2031-03-11")
    assert jump.title == "高收益债信用利差（ICE BofA OAS） 进入极高区间：5.00%"


def test_fred_source_notes_stale_and_missing_series():
    days = weekdays(date(2031, 1, 1), date(2031, 3, 13))
    body = fred_csv({d: 4.0 - 0.01 * i for i, d in enumerate(days)}, {})
    http = mock_http(lambda r: httpx.Response(200, text=body))
    source = fred_source(http)
    events = source.fetch(query(date(2031, 3, 24), back=14))
    assert {e.payload["series"] for e in events} == {"BAMLH0A0HYM2"}
    assert source.last_partial is True
    assert any("returned no readings" in n for n in source.last_notes)
    assert any("11 days ago" in n for n in source.last_notes)


def test_fred_source_errors():
    http = mock_http(lambda r: httpx.Response(200, text="observation_date,BAMLH0A0HYM2,T10Y2Y\n"))
    with pytest.raises(SourceError, match="no readings for any series"):
        fred_source(http).fetch(query(TODAY))
    http = mock_http(lambda r: httpx.Response(200, text="<html>maintenance</html>"))
    with pytest.raises(SourceError, match="FRED returned data in an unexpected format"):
        fred_source(http).fetch(query(TODAY))
    http = mock_http(lambda r: httpx.Response(404))
    with pytest.raises(SourceError, match="FRED could not be read"):
        fred_source(http).fetch(query(TODAY))


def fredgraph_zip() -> bytes:
    """FRED answers with a ZIP, one CSV per frequency, when the series differ."""
    days = weekdays(date(2031, 1, 1), date(2031, 3, 13))
    daily = "observation_date,BAMLH0A0HYM2\n" + "".join(
        f"{d.isoformat()},{4.0 - 0.01 * i:.2f}\n" for i, d in enumerate(days)
    )
    fridays = [d for d in days if d.weekday() == 4]
    weekly = "observation_date,STLFSI4\n" + "".join(
        f"{d.isoformat()},{-0.5 + 0.01 * i:.4f}\n" for i, d in enumerate(fridays)
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("README.txt", "FRED Graph Observations\n")
        archive.writestr("daily,_close.csv", daily)
        archive.writestr("weekly,_ending_friday.csv", weekly)
    return buffer.getvalue()


def test_fredgraph_zip_answer_is_read():
    parsed = parse_fredgraph_response(fredgraph_zip())
    assert set(parsed) == {"BAMLH0A0HYM2", "STLFSI4"}
    assert parsed["STLFSI4"][0] == (date(2031, 1, 3), -0.5)
    with pytest.raises(ValueError):
        parse_fredgraph_response(b"PK\x03\x04broken")
    with pytest.raises(ValueError):
        parse_fredgraph_response(b"<html>error</html>")

    seen: list[httpx.Request] = []
    body = fredgraph_zip()
    http = mock_http(
        lambda r: httpx.Response(200, content=body, headers={"content-type": "application/zip"}),
        seen,
    )
    source = FredStressSource(
        http, series=[replace(HY, window_years=1, min_window_obs=20), STLFSI], replay_days=30
    )
    events = source.fetch(query(TODAY))
    assert {e.payload["series"] for e in events} == {"BAMLH0A0HYM2", "STLFSI4"}
    weekly = [e for e in events if e.payload["series"] == "STLFSI4"]
    assert [e.date for e in weekly] == [date(2031, 3, 7)]
    assert weekly[0].payload["state"] == "normal"  # -0.5 + 0.09 = -0.41 < 0
    # Each series is asked from its own start (percentile window + replay).
    assert seen[0].url.params["cosd"] == "2030-01-26,2028-01-26"


def test_fred_api_used_with_key_and_key_never_leaks():
    key = "fredkey1234567890"
    seen: list[httpx.Request] = []
    observations = [
        {"date": d.isoformat(), "value": "." if i == 3 else f"{0.5:.2f}"}
        for i, d in enumerate(weekdays(date(2031, 1, 1), date(2031, 3, 13)))
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params["series_id"] == "T10Y2Y":
            return httpx.Response(200, json={"observations": observations})
        return httpx.Response(
            400, json={"error_code": 400, "error_message": f"Bad Request. api_key {key} invalid"}
        )

    http = mock_http(handler, seen)
    source = FredStressSource(http, api_key=key, series=[CURVE], replay_days=30)
    assert source.uses_api and source.notice == FRED_API_NOTICE
    events = source.fetch(query(TODAY))
    assert seen[0].url.host == "api.stlouisfed.org"
    assert seen[0].url.params["api_key"] == key
    assert seen[0].url.params["file_type"] == "json"
    assert events and all(e.payload["via"] == "fred_api" for e in events)

    bad = FredStressSource(http, api_key=key, series=[HY], replay_days=30)
    with pytest.raises(SourceError) as info:
        bad.fetch(query(TODAY))
    assert key not in str(info.value)
    assert "refused" in str(info.value)

    down = mock_http(lambda r: httpx.Response(503))
    with pytest.raises(SourceError) as info:
        FredStressSource(down, api_key=key, series=[CURVE]).fetch(query(TODAY))
    assert key not in str(info.value)


def test_parse_fred_api_observations():
    assert parse_fred_api_observations(
        {
            "observations": [
                {"date": "2031-01-02", "value": "3.10"},
                {"date": "2031-01-03", "value": "."},
            ]
        }
    ) == [(date(2031, 1, 2), 3.10)]
    with pytest.raises(ValueError):
        parse_fred_api_observations({"nothing": 1})


# -- Cboe ---------------------------------------------------------------------------------------


def skew_csv() -> str:
    days = weekdays(date(2030, 1, 1), date(2031, 3, 13))
    rows = ["DATE,SKEW"] + [f"{d:%m/%d/%Y},{130 + (i % 7)}" for i, d in enumerate(days)]
    return "\n".join(rows) + "\n"


def test_parse_cboe_history_formats():
    assert parse_cboe_history("DATE,SKEW\n03/12/2031,140.92\n", "SKEW") == [
        (date(2031, 3, 12), 140.92)
    ]
    ohlc = "DATE,OPEN,HIGH,LOW,CLOSE\n03/12/2031,20,22,19,21.5\n"
    assert parse_cboe_history(ohlc, "VIX") == [(date(2031, 3, 12), 21.5)]
    for bad in ("<html></html>", "", "DATE,SKEW\n", "WHEN,SKEW\n03/12/2031,1\n"):
        with pytest.raises(ValueError):
            parse_cboe_history(bad, "SKEW")


def test_cboe_source_follows_the_redirect():
    seen: list[httpx.Request] = []
    body = skew_csv()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "cdn.cboe.com":
            target = str(request.url).replace("cdn.cboe.com", "cdn-api.cboe.com")
            return httpx.Response(307, headers={"Location": target})
        return httpx.Response(200, text=body)

    source = CboeIndexSource(mock_http(handler, seen), replay_days=30)
    events = source.fetch(query(TODAY))
    assert [r.url.host for r in seen] == ["cdn.cboe.com", "cdn-api.cboe.com"]
    assert seen[0].url.path == "/api/global/us_indices/daily_prices/SKEW_History.csv"
    assert {e.dedupe_key for e in events} == {
        f"stress:SKEW:{d.isoformat()}" for d in weekdays(date(2031, 3, 7), date(2031, 3, 13))
    }
    assert all(e.subtype == "skew" and e.payload["via"] == "cboe_csv" for e in events)
    assert CBOE_SERIES[0].series_id == "SKEW"


def test_cboe_source_403_is_a_source_error():
    with pytest.raises(SourceError, match="Cboe could not be read"):
        CboeIndexSource(mock_http(lambda r: httpx.Response(403))).fetch(query(TODAY))


# -- FINRA short interest -------------------------------------------------------------------------


def finra_row(settlement: str, current: int, dtc: float | None, change: float | None, **extra):
    row = {
        "accountingYearMonthNumber": 20261,
        "averageDailyVolumeQuantity": 1_000_000,
        "changePercent": change,
        "changePreviousNumber": 0,
        "currentShortPositionQuantity": current,
        "daysToCoverQuantity": dtc,
        "issueName": "Example Corp Class A",
        "issuerServicesGroupExchangeCode": "R",
        "marketClassCode": "NNM",
        "previousShortPositionQuantity": 900_000,
        "revisionFlag": None,
        "settlementDate": settlement,
        "stockSplitFlag": None,
        "symbolCode": "EXMP",
    }
    row.update(extra)
    return row


def test_finra_calendar_matches_published_dates():
    assert settlement_dates(2026, 8) == (date(2026, 8, 14), date(2026, 8, 31))
    assert settlement_dates(2026, 11) == (date(2026, 11, 13), date(2026, 11, 30))
    assert publication_date(date(2026, 11, 30)) == date(2026, 12, 9)
    assert publication_date(date(2026, 12, 15)) == date(2026, 12, 24)
    assert publication_date(date(2026, 12, 31)) == date(2027, 1, 12)
    assert latest_publication_on_or_before(date(2026, 12, 10)) == date(2026, 12, 9)
    assert latest_publication_on_or_before(date(2026, 12, 8)) == date(2026, 11, 24)


def test_parse_finra_sorts_and_prefers_revisions():
    rows = parse_finra_short_interest(
        [
            finra_row("2030-11-29", 1_200_000, 3.0, 5.0),
            finra_row("2030-11-15", 1_000_000, 2.0, 1.0),
            finra_row("2030-11-29", 1_250_000, 3.1, 6.0, revisionFlag="R"),
        ]
    )
    assert [r.settlement_date for r in rows] == [date(2030, 11, 15), date(2030, 11, 29)]
    assert rows[1].short_interest == 1_250_000 and rows[1].revision_flag == "R"
    assert rows[1].change_frac == pytest.approx(0.06)
    assert parse_finra_short_interest(None) == []
    with pytest.raises(ValueError):
        parse_finra_short_interest({"error": "x"})
    with pytest.raises(ValueError):
        parse_finra_short_interest([{"settlementDate": "2030-11-15"}])


def test_classify_short_interest_thresholds():
    def row(dtc, change):
        return ShortInterestRow(
            symbol="X",
            settlement_date=date(2030, 1, 15),
            short_interest=1,
            days_to_cover=dtc,
            change_frac=change,
        )

    kw = {"dtc_elevated": 5.0, "dtc_extreme": 10.0, "jump_frac": 0.25}
    assert classify_short_interest(row(2.0, 0.1), **kw) is StressState.NORMAL
    assert classify_short_interest(row(2.0, 0.3), **kw) is StressState.ELEVATED
    assert classify_short_interest(row(6.0, None), **kw) is StressState.ELEVATED
    assert classify_short_interest(row(12.0, -0.2), **kw) is StressState.EXTREME
    assert classify_short_interest(row(None, None), **kw) is StressState.UNKNOWN


def test_short_interest_source_events_and_cache():
    seen: list[httpx.Request] = []
    rows = [
        finra_row("2030-11-29", 1_200_000, 6.0, 20.0),
        finra_row("2030-11-15", 1_000_000, 2.0, 1.0),
    ]
    http = mock_http(lambda r: httpx.Response(200, json=rows), seen)
    store = Store(":memory:")
    source = ShortInterestSource(http, store)
    today = date(2030, 12, 12)
    # 2030-11-29 settles; published on the 7th trading day after: 2030-12-10.
    events = source.fetch(query(today, back=30, symbols=["EXMP"]))
    assert len(seen) == 1 and seen[0].method == "POST"
    body = json.loads(seen[0].content)
    assert body["compareFilters"] == [
        {"compareType": "equal", "fieldName": "symbolCode", "fieldValue": "EXMP"}
    ]
    assert body["dateRangeFilters"][0]["endDate"] == "2030-12-12"
    assert [e.date for e in events] == [date(2030, 11, 26), date(2030, 12, 10)]
    latest = events[-1]
    assert latest.dedupe_key == "stress:FINRA_SI.EXMP:2030-11-29"
    assert latest.symbol == "EXMP" and latest.symbols == ["EXMP"]
    assert latest.payload["alert"] == "escalation" and latest.severity is EventSeverity.MEDIUM
    assert latest.title == (
        "EXMP short interest moved into the elevated range: "
        "1,200,000 shares, 6.00 days to cover, +20.0% vs the previous report"
    )
    assert events[0].payload["alert"] is None  # baseline
    # Fetched after the last publication date: the cached copy is used.
    source.fetch(query(date(2030, 12, 13), back=30, symbols=["EXMP"]))
    assert len(seen) == 1 and source.last_fetched == []
    # A new publication date has come: fetched again.
    source.fetch(query(date(2030, 12, 26), back=30, symbols=["EXMP"]))
    assert len(seen) == 2


def test_short_interest_not_covered_and_failures():
    def handler(request: httpx.Request) -> httpx.Response:
        symbol = json.loads(request.content)["compareFilters"][0]["fieldValue"]
        if symbol == "NONE":
            return httpx.Response(204)
        if symbol == "BAD":
            return httpx.Response(500)
        return httpx.Response(200, json=[finra_row("2030-11-29", 10, 1.0, 0.0, symbolCode=symbol)])

    source = ShortInterestSource(mock_http(handler))
    events = source.fetch(query(date(2030, 12, 12), symbols=["NONE", "BAD", "EXMP"]))
    assert [e.symbol for e in events] == ["EXMP"]
    assert source.last_partial is True
    assert source.last_failed_symbols == ["BAD"]
    assert any("FINRA has no short interest for NONE" in n for n in source.last_notes)
    assert any("BAD" in n for n in source.last_notes)
    with pytest.raises(SourceError, match="any holding"):
        ShortInterestSource(mock_http(lambda r: httpx.Response(500))).fetch(
            query(date(2030, 12, 12), symbols=["BAD"])
        )


def test_build_stress_sources_order_and_keys():
    http = Http(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    sources = build_stress_sources(http)
    assert [s.name for s in sources] == ["stress_fred", "stress_short_interest", "stress_cboe"]
    assert all(not s.requires_consent for s in sources)
    assert sources[0].uses_api is False
    keyed = build_stress_sources(http, api_keys={"fred": "k" * 16})
    assert keyed[0].uses_api is True


# -- corrupt downloads and partial FRED answers ------------------------------------------------


def test_fredgraph_zip_with_a_corrupt_member_is_a_value_error():
    # A member whose bytes do not match its CRC makes zipfile raise BadZipFile on
    # read, which is not a ValueError; the parser must still report a format error.
    good = fredgraph_zip()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("daily.csv", "observation_date,VIXCLS\n2031-01-02,20.00\n")
    data = bytearray(buffer.getvalue())
    at = data.find(b"20.00")
    data[at] = ord("9")  # corrupt the stored bytes, CRC no longer matches
    with pytest.raises(ValueError, match="daily.csv"):
        parse_fredgraph_response(bytes(data))
    http = mock_http(lambda r: httpx.Response(200, content=bytes(data)))
    with pytest.raises(SourceError, match="unexpected format"):
        FredStressSource(http, series=[CURVE], replay_days=30).fetch(query(TODAY))
    assert parse_fredgraph_response(good)  # the well-formed archive still reads


def test_fred_api_one_failing_series_is_partial_not_fatal():
    key = "fredkey1234567890"
    seen: list[httpx.Request] = []
    observations = [
        {"date": d.isoformat(), "value": "0.50"}
        for d in weekdays(date(2031, 1, 1), date(2031, 3, 13))
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params["series_id"] == "T10Y2Y":
            return httpx.Response(200, json={"observations": observations})
        return httpx.Response(503)

    http = mock_http(handler, seen)
    source = FredStressSource(
        http,
        api_key=key,
        series=[CURVE, replace(HY, window_years=1, min_window_obs=20)],
        replay_days=30,
    )
    events = source.fetch(query(TODAY))
    # In-window weekdays 03-07, 03-10 .. 03-13 for T10Y2Y only.
    assert [e.date for e in events] == [
        date(2031, 3, 7),
        date(2031, 3, 10),
        date(2031, 3, 11),
        date(2031, 3, 12),
        date(2031, 3, 13),
    ]
    assert {e.payload["series"] for e in events} == {"T10Y2Y"}
    assert source.last_partial is True
    assert any("FRED API could not be read" in n for n in source.last_notes)
    assert all(key not in n for n in source.last_notes)
    assert not any("returned no readings" in n for n in source.last_notes)
    # A partial result is not reused for the rest of the day: the next fetch retries.
    before = len(seen)
    source.fetch(query(TODAY))
    assert len(seen) > before
    # Every series failing is still a SourceError.
    down = FredStressSource(
        mock_http(lambda r: httpx.Response(503)), api_key=key, series=[CURVE, HY]
    )
    with pytest.raises(SourceError, match="FRED API could not be read"):
        down.fetch(query(TODAY))


# -- short interest: funds where it is not an issuer signal --------------------------------------


def _info(symbol: str, quote_type: str, asset_class: str | None, category: str | None = None):
    from datetime import UTC, datetime

    from portfolio_reviewer.marketdata.base import Provenance, SecurityInfo

    return SecurityInfo(
        symbol=symbol,
        quote_type=quote_type,
        asset_class=asset_class,
        fund_category=category,
        provenance=Provenance(source="test", fetched_at=datetime(2030, 12, 1, tzinfo=UTC)),
    )


def test_short_interest_jump_in_cash_like_commodity_and_broad_funds_is_info_without_alert():
    def handler(request: httpx.Request) -> httpx.Response:
        symbol = json.loads(request.content)["compareFilters"][0]["fieldValue"]
        return httpx.Response(
            200,
            json=[
                finra_row("2030-11-15", 1_000_000, 1.0, 1.0, symbolCode=symbol),
                finra_row("2030-11-29", 1_300_000, 1.0, 28.0, symbolCode=symbol),
            ],
        )

    info = {
        "TBLX": _info("TBLX", "ETF", "treasury_bills", "Ultrashort Bond"),
        "GLDX": _info("GLDX", "ETF", "commodity:gold", "Commodities Focused"),
        "IDXX": _info("IDXX", "ETF", "equity", "Large Blend"),
        "BNDX": _info("BNDX", "ETF", "bond", "Intermediate Core Bond"),
        "SECX": _info("SECX", "ETF", "equity", "Technology"),
        "EXMP": _info("EXMP", "EQUITY", "equity"),
    }
    symbols = [*info, "SGOV"]  # no classification: the built-in T-bill list applies
    q = EventQuery(
        symbols=symbols,
        info=info,
        start=date(2030, 12, 5),
        end=date(2030, 12, 26),
        today=date(2030, 12, 12),
    )
    events = {e.symbol: e for e in ShortInterestSource(mock_http(handler)).fetch(q)}
    assert set(events) == set(symbols)
    expected_reason = {
        "TBLX": "cash_like",
        "SGOV": "cash_like",
        "GLDX": "commodity_trust",
        "IDXX": "broad_index_fund",
        "BNDX": "non_equity_fund",
    }
    for symbol, reason in expected_reason.items():
        event = events[symbol]
        assert event.severity is EventSeverity.INFO, symbol
        assert event.payload["alert"] is None
        assert event.payload["issuer_signal"] is False
        assert event.payload["not_issuer_signal"] == reason
        assert event.payload["state"] is None
        assert "not an issuer stress signal" in event.title
        assert "elevated" not in event.title
    # Operating companies and sector funds are still judged.
    for symbol in ("EXMP", "SECX"):
        event = events[symbol]
        assert event.payload["alert"] == "escalation" and event.severity is EventSeverity.MEDIUM
        assert event.payload["issuer_signal"] is True
    zh = ShortInterestSource(mock_http(handler), lang="zh").fetch(
        q.model_copy(update={"symbols": ["TBLX"]})
    )
    assert "不代表发行人承压" in zh[0].title


def test_short_interest_published_before_the_computed_day_is_dated_when_first_seen():
    # FINRA can publish before the computed 7th NYSE business day. The row then
    # must not sit in the future (invisible to both upcoming and recent), and
    # its date must not move on later refreshes.
    rows = [
        finra_row("2030-11-15", 1_000_000, 2.0, 1.0),
        finra_row("2030-11-29", 1_050_000, 2.0, 5.0),
    ]
    store = Store(":memory:")
    source = ShortInterestSource(mock_http(lambda r: httpx.Response(200, json=rows)), store)
    early = date(2030, 12, 9)  # computed publication of 2030-11-29 is 2030-12-10
    first = {e.dedupe_key: e for e in source.fetch(query(early, back=30, symbols=["EXMP"]))}
    row = first["stress:FINRA_SI.EXMP:2030-11-29"]
    assert row.date == early
    assert row.payload["expected_publication"] == "2030-12-10"
    later = {
        e.dedupe_key: e for e in source.fetch(query(date(2030, 12, 12), back=30, symbols=["EXMP"]))
    }
    assert source.last_fetched == ["EXMP"]  # a publication day passed: fetched again
    assert later["stress:FINRA_SI.EXMP:2030-11-29"].date == early
    assert later["stress:FINRA_SI.EXMP:2030-11-15"].date == date(2030, 11, 26)
