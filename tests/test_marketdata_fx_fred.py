"""Frankfurter and FRED providers against synthetic HTTP responses."""

from datetime import date

import httpx
import pandas as pd
import pytest

from portfolio_reviewer.marketdata.base import NotCovered, ProviderError, RateLimited
from portfolio_reviewer.marketdata.fred import (
    FRED_HOST,
    FRED_USER_AGENT,
    FredCsvProvider,
    parse_fred_csv,
)
from portfolio_reviewer.marketdata.fx import FrankfurterProvider, parse_frankfurter
from portfolio_reviewer.net import HostPaused, Http


class FakeTime:
    """Clock that advances only when the client sleeps (no real waiting)."""

    def __init__(self):
        self.now = 1000.0

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def make_http(handler) -> Http:
    fake = FakeTime()
    return Http(
        user_agent="portfolio-reviewer",
        transport=httpx.MockTransport(handler),
        sleep=fake.sleep,
        clock=fake.clock,
    )


# -- Frankfurter -------------------------------------------------------------------


def test_frankfurter_time_series_request_and_parse():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "amount": 1.0,
                "base": "USD",
                "start_date": "2023-01-02",
                "end_date": "2023-01-06",
                "rates": {
                    "2023-01-02": {"EUR": 0.95120, "GBP": 0.8400},
                    "2023-01-03": {"EUR": 0.95480, "GBP": 0.8450},
                },
            },
        )

    p = FrankfurterProvider(make_http(handler))
    rates = p.get_rates("usd", ["EUR", "gbp", "USD"], date(2023, 1, 2), date(2023, 1, 6))
    assert len(seen) == 1
    req = seen[0]
    assert req.url.host == "api.frankfurter.dev"
    assert req.url.path == "/v1/2023-01-02..2023-01-06"
    assert req.url.params["base"] == "USD"
    assert req.url.params["symbols"] == "EUR,GBP"  # the base itself is not requested
    assert [(r.quote, r.date, r.rate) for r in rates] == [
        ("EUR", date(2023, 1, 2), 0.95120),
        ("EUR", date(2023, 1, 3), 0.95480),
        ("GBP", date(2023, 1, 2), 0.8400),
        ("GBP", date(2023, 1, 3), 0.8450),
    ]
    assert all(r.base == "USD" for r in rates)


def test_frankfurter_long_ranges_are_chunked_by_year():
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        return httpx.Response(200, json={"base": "USD", "rates": {}})

    FrankfurterProvider(make_http(handler)).get_rates(
        "USD", ["EUR"], date(2024, 1, 1), date(2025, 6, 30)
    )
    assert paths == ["/v1/2024-01-01..2024-12-31", "/v1/2025-01-01..2025-06-30"]


def test_frankfurter_unknown_currency_and_server_errors():
    def not_found(request):
        return httpx.Response(404, json={"message": "not found"})

    with pytest.raises(NotCovered):
        FrankfurterProvider(make_http(not_found)).get_rates(
            "USD", ["XYZ"], date(2026, 12, 1), date(2026, 12, 2)
        )

    calls = []

    def broken(request):
        calls.append(1)
        return httpx.Response(503)

    with pytest.raises(ProviderError) as err:
        FrankfurterProvider(make_http(broken)).get_rates(
            "USD", ["EUR"], date(2026, 12, 1), date(2026, 12, 2)
        )
    assert "503" in str(err.value)
    assert len(calls) == 3  # first try plus two retries from the host policy


def test_parse_frankfurter_shapes():
    single = {"amount": 1.0, "base": "USD", "date": "2026-12-11", "rates": {"EUR": 0.91230}}
    rates = parse_frankfurter(single, "USD", date(2026, 12, 11), date(2026, 12, 11))
    assert [(r.date, r.quote, r.rate) for r in rates] == [(date(2026, 12, 11), "EUR", 0.91230)]
    # A range starting on a holiday may include the previous working day: dropped.
    early = {"base": "USD", "rates": {"2026-12-24": {"EUR": 0.9}, "2026-12-28": {"EUR": 0.91}}}
    rates = parse_frankfurter(early, "USD", date(2026, 12, 25), date(2026, 12, 31))
    assert [r.date for r in rates] == [date(2026, 12, 28)]
    with pytest.raises(ProviderError):
        parse_frankfurter({"base": "EUR", "rates": {}}, "USD", date(2026, 1, 1), date(2026, 1, 2))
    with pytest.raises(ProviderError):
        parse_frankfurter({"error": "x"}, "USD", date(2026, 1, 1), date(2026, 1, 2))


# -- FRED --------------------------------------------------------------------------

DGS3MO_CSV = (
    "observation_date,DGS3MO\n"
    "2026-12-04,4.34\n"
    "2026-12-07,4.37\n"
    "2026-12-08,\n"
    "2026-12-09,4.38\n"
    "2026-12-10,4.36\n"
)


def test_fred_request_uses_library_user_agent_and_long_timeout():
    seen: list[httpx.Request] = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, text=DGS3MO_CSV, headers={"content-type": "application/csv"})

    http = make_http(handler)
    p = FredCsvProvider(http)
    series = p.get_series("dgs3mo", date(2026, 12, 1), date(2026, 12, 11))
    req = seen[0]
    assert req.url.host == FRED_HOST
    assert req.url.params["id"] == "DGS3MO"
    assert req.url.params["cosd"] == "2026-12-01"
    assert req.url.params["coed"] == "2026-12-11"
    # FRED hangs for custom or browser agents; it must not get our generic one.
    assert req.headers["user-agent"] == FRED_USER_AGENT
    assert FRED_USER_AGENT.startswith("python-httpx/")
    assert http.policy_for(FRED_HOST).timeout_s >= 45
    assert isinstance(series.index, pd.DatetimeIndex) and series.index.tz is None
    assert list(series.index.date) == [
        date(2026, 12, 4),
        date(2026, 12, 7),
        date(2026, 12, 9),
        date(2026, 12, 10),
    ]
    assert series.iloc[-1] == pytest.approx(4.36)


def test_fred_many_series_send_one_date_per_series():
    seen: list[httpx.Request] = []
    body = (
        "observation_date,DGS3MO,DEXUSEU\n"
        "2026-11-30,4.30,1.05\n"  # outside the window: dropped
        "2026-12-01,4.32,\n"
        "2026-12-02,4.33,1.0700\n"
    )

    def handler(request):
        seen.append(request)
        return httpx.Response(200, text=body)

    out = FredCsvProvider(make_http(handler)).get_many(
        ["DGS3MO", "DEXUSEU"], date(2026, 12, 1), date(2026, 12, 11)
    )
    params = seen[0].url.params
    assert params["id"] == "DGS3MO,DEXUSEU"
    assert params["cosd"] == "2026-12-01,2026-12-01"
    assert params["coed"] == "2026-12-11,2026-12-11"
    assert out["DGS3MO"].tolist() == [4.32, 4.33]
    assert out["DEXUSEU"].tolist() == [1.0700]


def test_parse_fred_csv_missing_markers_and_bad_bodies():
    parsed = parse_fred_csv("DATE,X\n2016-01-18,.\n2016-01-19,1.5\n2016-01-20,nan-ish\n")
    assert parsed["X"].tolist() == [1.5]
    with pytest.raises(ProviderError):
        parse_fred_csv("<!DOCTYPE html><html>error</html>")
    with pytest.raises(ProviderError):
        parse_fred_csv("")


def test_fred_unknown_series_and_errors():
    def not_found(request):
        return httpx.Response(404, text="Not Found")

    with pytest.raises(NotCovered):
        FredCsvProvider(make_http(not_found)).get_series("NOPE", date(2026, 1, 1), date(2026, 2, 1))

    def html(request):
        return httpx.Response(200, text="<html>maintenance</html>")

    with pytest.raises(ProviderError):
        FredCsvProvider(make_http(html)).get_series("DGS3MO", date(2026, 1, 1), date(2026, 2, 1))

    def empty_series(request):
        return httpx.Response(200, text="observation_date,DGS3MO\n")

    series = FredCsvProvider(make_http(empty_series)).get_series(
        "DGS3MO", date(2026, 1, 1), date(2026, 2, 1)
    )
    assert series.empty and series.dtype == "float64"


@pytest.mark.parametrize("provider_cls", [FrankfurterProvider, FredCsvProvider])
def test_rate_limit_and_paused_host_reach_the_service_as_such(provider_cls):
    # A 429 must become RateLimited and an open circuit breaker must stay
    # HostPaused, so the service pauses the provider instead of retrying it.
    calls = []

    def too_many(request):
        calls.append(1)
        return httpx.Response(429)

    http = make_http(too_many)
    p = provider_cls(http)

    def fetch():
        if provider_cls is FrankfurterProvider:
            return p.get_rates("USD", ["EUR"], date(2026, 12, 1), date(2026, 12, 2))
        return p.get_series("DGS3MO", date(2026, 12, 1), date(2026, 12, 2))

    with pytest.raises(RateLimited):
        fetch()
    # Three failed calls open the breaker (policy breaker_threshold=3).
    for _ in range(2):
        with pytest.raises(RateLimited):
            fetch()
    sent = len(calls)
    with pytest.raises(HostPaused):
        fetch()
    assert len(calls) == sent


@pytest.mark.live
def test_live_fred_and_frankfurter():
    http = Http(user_agent="portfolio-reviewer")
    series = FredCsvProvider(http).get_series("DGS3MO", date(2026, 12, 1), date(2026, 12, 11))
    assert len(series) >= 5 and 0 < series.iloc[-1] < 20
    rates = FrankfurterProvider(http).get_rates(
        "USD", ["EUR"], date(2026, 12, 7), date(2026, 12, 11)
    )
    assert len(rates) >= 4
