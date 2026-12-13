"""Keyed providers (Tiingo, Alpha Vantage, Finnhub) against synthetic responses,
and the default registry order. Fixtures are made up, shaped like the
responses described in data/research/market-data.md section 3.8."""

import json
import math
from datetime import UTC, date, datetime

import httpx
import pytest

from portfolio_reviewer.config import Config
from portfolio_reviewer.marketdata import registry
from portfolio_reviewer.marketdata.base import (
    AuthRequired,
    CorporateActionKind,
    Flag,
    NotCovered,
    ProviderError,
    RateLimited,
)
from portfolio_reviewer.marketdata.keyed import (
    AlphaVantageHoldingsProvider,
    FinnhubProfileProvider,
    TiingoProvider,
    finnhub_symbol,
    parse_etf_profile,
    parse_tiingo_prices,
    tiingo_actions,
    tiingo_frame,
)
from portfolio_reviewer.net import Http

SUNDAY = datetime(2026, 12, 13, 15, 0, tzinfo=UTC)
KEY = "user-secret-key-0042"


class Mono:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class Server:
    def __init__(self, handler):
        self.handler = handler
        self.requests: list[httpx.Request] = []

    def __call__(self, request):
        self.requests.append(request)
        return self.handler(request)


class FakeTime:
    """Clock that advances only when the client sleeps (no real waiting)."""

    def __init__(self):
        self.now = 1000.0

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def make_http(handler):
    server = Server(handler)
    fake = FakeTime()
    http = Http(transport=httpx.MockTransport(server), sleep=fake.sleep, clock=fake.clock)
    return http, server


def tiingo_row(day, close, adj, *, volume=None, adj_volume=None, div=0.0, split=1.0):
    return {
        "date": f"{day}T00:00:00.000Z",
        "close": close,
        "high": close,
        "low": close,
        "open": close,
        "volume": volume,
        "adjClose": adj,
        "adjHigh": adj,
        "adjLow": adj,
        "adjOpen": adj,
        "adjVolume": adj_volume,
        "divCash": div,
        "splitFactor": split,
    }


# A 10-for-1 split on 2026-06-10 and dividends before and after it.
SPLIT_ROWS = [
    tiingo_row("2026-06-08", 1000.0, 99.0, volume=100, adj_volume=1000),
    tiingo_row("2026-06-09", 1010.0, 100.0, volume=200, div=2.0),
    tiingo_row("2026-06-10", 102.0, 101.5, volume=3000, adj_volume=3000, split=10.0),
    tiingo_row("2026-06-11", 103.0, 103.0, volume=2500, adj_volume=2500, div=0.5),
]


# -- Tiingo ---------------------------------------------------------------------------


def test_tiingo_frame_puts_raw_close_on_split_adjusted_basis():
    bars = parse_tiingo_prices(SPLIT_ROWS)
    frame = tiingo_frame(bars)
    assert list(frame.columns) == ["close", "adj_close", "volume"]
    assert frame["close"].tolist() == [100.0, 101.0, 102.0, 103.0]
    assert frame["adj_close"].tolist() == [99.0, 100.0, 101.5, 103.0]
    # adjVolume where given, otherwise raw volume times the later split factors.
    assert frame["volume"].tolist() == [1000.0, 2000.0, 3000.0, 2500.0]
    assert frame.index.name == "date" and frame.index.tz is None
    actions = tiingo_actions("XMPL", bars)
    assert [(a.kind, a.ex_date, a.amount, a.ratio) for a in actions] == [
        (CorporateActionKind.DIVIDEND, date(2026, 6, 9), 0.2, None),  # 2.00 / 10
        (CorporateActionKind.SPLIT, date(2026, 6, 10), None, 10.0),
        (CorporateActionKind.DIVIDEND, date(2026, 6, 11), 0.5, None),
    ]


def test_tiingo_parse_drops_bad_rows_and_rejects_non_lists():
    bars = parse_tiingo_prices(
        [{"date": "bad", "close": 1}, {"date": "2026-01-02", "close": 0}, SPLIT_ROWS[3]]
    )
    assert [b.day for b in bars] == [date(2026, 6, 11)]
    with pytest.raises(ValueError):
        parse_tiingo_prices({"detail": "nope"})


def tiingo_server(rows_by_ticker, status_by_ticker=None):
    def handler(request):
        ticker = request.url.path.split("/")[3]
        status = (status_by_ticker or {}).get(ticker)
        if status:
            return httpx.Response(status, json={"detail": "x"}, headers={"Retry-After": "0"})
        if ticker not in rows_by_ticker:
            return httpx.Response(404, json={"detail": f"Error: Ticker '{ticker}' not found"})
        return httpx.Response(200, json=rows_by_ticker[ticker])

    return handler


def test_tiingo_daily_bars_request_and_window():
    http, server = make_http(tiingo_server({"xmpl": SPLIT_ROWS, "shc-b": SPLIT_ROWS[2:]}))
    provider = TiingoProvider(http, KEY, clock=lambda: SUNDAY, monotonic=Mono())
    out = provider.get_daily_bars(["XMPL", "SHC.B", "NONE"], date(2026, 6, 9), date(2026, 6, 10))
    assert set(out) == {"XMPL", "SHC.B"}
    xmpl = out["XMPL"]
    # Trimmed to the window, but split-adjusted with the split inside it.
    assert xmpl.frame["close"].tolist() == [101.0, 102.0]
    assert xmpl.provenance.source == "tiingo" and xmpl.provenance.as_of == date(2026, 6, 10)
    assert xmpl.provenance.flags == [] and xmpl.currency == "USD"
    first = server.requests[0]
    assert first.url.path == "/tiingo/daily/xmpl/prices"
    # Fetched through today so later splits are known.
    assert first.url.params["startDate"] == "2026-06-09"
    assert first.url.params["endDate"] == "2026-12-13"
    assert first.headers["Authorization"] == f"Token {KEY}"
    assert all(KEY not in str(r.url) for r in server.requests)
    assert server.requests[1].url.path == "/tiingo/daily/shc-b/prices"
    # get_actions right after reuses the fetched rows.
    actions = provider.get_actions("XMPL", date(2026, 6, 9), date(2026, 6, 30))
    assert [a.kind for a in actions] == [
        CorporateActionKind.DIVIDEND,
        CorporateActionKind.SPLIT,
        CorporateActionKind.DIVIDEND,
    ]
    assert len(server.requests) == 3
    with pytest.raises(NotCovered):
        provider.get_actions("NONE", date(2026, 6, 9), date(2026, 6, 30))


def test_tiingo_drops_todays_unsettled_bar():
    friday_afternoon = datetime(2026, 12, 11, 19, 0, tzinfo=UTC)  # 14:00 New York
    rows = [tiingo_row("2026-12-10", 50.0, 50.0), tiingo_row("2026-12-11", 51.0, 51.0)]
    http, _ = make_http(tiingo_server({"xmpl": rows}))
    provider = TiingoProvider(http, KEY, clock=lambda: friday_afternoon, monotonic=Mono())
    series = provider.get_daily_bars(["XMPL"], date(2026, 12, 1), date(2026, 12, 11))["XMPL"]
    assert series.frame.index[-1].date() == date(2026, 12, 10)


def test_tiingo_hourly_budget_keeps_partial_results():
    rows = {t: SPLIT_ROWS for t in ("a", "b", "c")}
    http, server = make_http(tiingo_server(rows))
    mono = Mono()
    provider = TiingoProvider(http, KEY, per_hour=2, clock=lambda: SUNDAY, monotonic=mono)
    with pytest.raises(RateLimited) as caught:
        provider.get_daily_bars(["A", "B", "C"], date(2026, 6, 8), date(2026, 6, 11))
    assert set(caught.value.partial) == {"A", "B"}
    assert len(server.requests) == 2
    assert math.isclose(caught.value.retry_after_s, 3600.0)
    mono.now = 3601.0  # an hour later the budget is free again
    assert set(provider.get_daily_bars(["C"], date(2026, 6, 8), date(2026, 6, 11))) == {"C"}


def test_tiingo_errors():
    handler = tiingo_server({"ok": SPLIT_ROWS}, {"bad": 500, "limit": 429, "deny": 401})
    http, _ = make_http(handler)
    provider = TiingoProvider(http, KEY, clock=lambda: SUNDAY, monotonic=Mono())
    with pytest.raises(ProviderError) as caught:
        provider.get_daily_bars(["OK", "BAD"], date(2026, 6, 8), date(2026, 6, 11))
    assert set(caught.value.partial) == {"OK"} and "BAD" in str(caught.value)
    with pytest.raises(RateLimited):
        provider.get_daily_bars(["LIMIT"], date(2026, 6, 8), date(2026, 6, 11))
    with pytest.raises(AuthRequired, match="rejected the API key"):
        provider.get_daily_bars(["DENY"], date(2026, 6, 8), date(2026, 6, 11))
    no_key = TiingoProvider(http, None)
    assert no_key.is_configured() is False and no_key.requires == "api_key"
    with pytest.raises(AuthRequired, match="needs your own API key"):
        no_key.get_daily_bars(["OK"], date(2026, 6, 8), date(2026, 6, 11))


# -- Alpha Vantage ----------------------------------------------------------------------

ETF_PROFILE = {
    "net_assets": "1000000000",
    "net_expense_ratio": "0.0020",
    "last_updated": "2026-12-11 00:01 UTC",
    "sectors": [{"sector": "INFORMATION TECHNOLOGY", "weight": "0.700"}],
    "holdings": [
        {"symbol": "ACME", "description": "ACME CHIPS CORP", "weight": "0.4500"},
        {"symbol": "SHC.B", "description": "SAMPLE HOLDING CO", "weight": "0.3000"},
        {"symbol": "n/a", "description": "US DOLLAR", "weight": "0.2400"},
        {"symbol": "ODD", "description": "ODD LINE", "weight": "n/a"},
    ],
}


def test_parse_etf_profile():
    snap = parse_etf_profile(ETF_PROFILE, "XMPL", fetched_at=SUNDAY)
    assert snap.as_of == date(2026, 12, 11) and snap.provenance.as_of == date(2026, 12, 11)
    assert [(h.ticker, h.name, h.weight) for h in snap.holdings] == [
        ("ACME", "ACME CHIPS CORP", 0.45),
        ("SHC-B", "SAMPLE HOLDING CO", 0.30),
        (None, "US DOLLAR", 0.24),
    ]
    assert math.isclose(snap.coverage, 0.99) and snap.provenance.flags == []
    short = {**ETF_PROFILE, "holdings": ETF_PROFILE["holdings"][:2], "last_updated": ""}
    partial = parse_etf_profile(short, "XMPL", fetched_at=SUNDAY)
    assert partial.provenance.flags == [Flag.PARTIAL]  # 75 % covered
    assert partial.provenance.as_of is None and partial.as_of == date(2026, 12, 13)
    assert parse_etf_profile({}, "XMPL", fetched_at=SUNDAY) is None
    with pytest.raises(ValueError, match="not fractions"):
        parse_etf_profile(
            {"holdings": [{"symbol": "A", "weight": "45.0"}]}, "XMPL", fetched_at=SUNDAY
        )
    json.dumps(snap.model_dump(mode="json"), allow_nan=False)


def test_alphavantage_provider_request_quota_and_refusals():
    bodies = {
        "XMPL": ETF_PROFILE,
        "NONE": {},
        "QUOTA": {"Information": "Our standard API rate limit is 25 requests per day."},
        "BADSYM": {"Error Message": "Invalid API call."},
    }

    def handler(request):
        symbol = request.url.params["symbol"]
        if symbol == "DOWN":
            return httpx.Response(500, headers={"Retry-After": "0"})
        return httpx.Response(200, json=bodies[symbol])

    http, server = make_http(handler)
    provider = AlphaVantageHoldingsProvider(http, KEY, per_day=5, clock=lambda: SUNDAY)
    assert provider.capability_rank == {"holdings": 10}
    snap = provider.get_holdings("xmpl")
    assert snap.fund_symbol == "XMPL" and snap.provenance.source == "alphavantage"
    params = server.requests[0].url.params
    assert params["function"] == "ETF_PROFILE" and params["symbol"] == "XMPL"
    assert provider.get_holdings("NONE") is None
    with pytest.raises(RateLimited, match="25 requests per day"):
        provider.get_holdings("QUOTA")
    with pytest.raises(ProviderError, match="Invalid API call"):
        provider.get_holdings("BADSYM")
    with pytest.raises(ProviderError) as caught:
        provider.get_holdings("DOWN")
    assert KEY not in str(caught.value)  # the key is a query parameter here: redacted
    with pytest.raises(RateLimited, match="5 requests per day"):
        provider.get_holdings("XMPL")  # the in-process daily budget is used up


# -- Finnhub ------------------------------------------------------------------------------

PROFILE = {
    "country": "US",
    "currency": "usd",
    "exchange": "NASDAQ NMS - GLOBAL MARKET",
    "finnhubIndustry": "Semiconductors",
    "ipo": "1999-01-22",
    "marketCapitalization": 4000000,
    "name": "Acme Chips Corp",
    "ticker": "ACME",
}


def test_finnhub_profiles():
    def handler(request):
        symbol = request.url.params["symbol"]
        if symbol == "LIMIT":
            return httpx.Response(429, headers={"Retry-After": "0"})
        if symbol == "BAD":
            return httpx.Response(200, json={"error": "Something went wrong"})
        if symbol == "SHC.B":
            return httpx.Response(
                200, json={**PROFILE, "name": "Sample Holding", "ticker": "SHC.B"}
            )
        return httpx.Response(200, json=PROFILE if symbol == "ACME" else {})

    http, server = make_http(handler)
    provider = FinnhubProfileProvider(http, KEY, clock=lambda: SUNDAY)
    infos = provider.get_security_info(["acme", "SHC-B", "ETFX"])
    assert set(infos) == {"ACME", "SHC-B"}
    acme = infos["ACME"]
    assert acme.name == "Acme Chips Corp" and acme.industry == "Semiconductors"
    assert acme.taxonomy == "finnhub" and acme.sector is None
    assert acme.country == "US" and acme.currency == "USD"
    assert acme.market_cap is None and acme.asset_class is None  # unit undocumented
    assert server.requests[0].headers["X-Finnhub-Token"] == KEY
    assert server.requests[1].url.params["symbol"] == "SHC.B"
    assert all(KEY not in str(r.url) for r in server.requests)
    with pytest.raises(RateLimited) as caught:
        provider.get_security_info(["ACME", "LIMIT"])
    assert set(caught.value.partial) == {"ACME"}
    with pytest.raises(ProviderError, match="Something went wrong") as failed:
        provider.get_security_info(["BAD", "ACME"])
    assert set(failed.value.partial) == {"ACME"}
    assert finnhub_symbol("brk/b") == "BRK.B"


def test_finnhub_rejected_key():
    http, _ = make_http(lambda r: httpx.Response(401, json={"error": "Invalid API key"}))
    with pytest.raises(AuthRequired):
        FinnhubProfileProvider(http, KEY).get_security_info(["ACME"])


# -- registry ------------------------------------------------------------------------------


def order(providers, capability):
    ranked = [
        (registry.rank(p, capability), i, p.name)
        for i, p in enumerate(providers)
        if capability in registry.capabilities_of(p)
    ]
    return [name for _, _, name in sorted(ranked)]


def test_registry_default_order_and_key_gating():
    http, _ = make_http(lambda r: httpx.Response(500))
    config = Config()
    providers = registry.default_providers(config, http)
    assert order(providers, "prices") == ["tiingo", "yahoo"]
    assert order(providers, "actions") == ["tiingo", "yahoo"]
    assert order(providers, "classification") == ["yahoo", "finnhub", "sec"]
    assert order(providers, "holdings") == ["alphavantage", "spdr", "vaneck", "sec", "yahoo"]
    enabled = {p.name: p.is_configured() for p in providers if hasattr(p, "is_configured")}
    assert not any(enabled[n] for n in ("tiingo", "alphavantage", "finnhub", "spdr", "sec"))

    config.marketdata.api_keys = {"tiingo": KEY, "alphavantage": "av-key-123456", "finnhub": " "}
    config.general.contact_email = "tester@example.org"
    enabled = {p.name: p.is_configured() for p in registry.default_providers(config, http)}
    assert enabled["tiingo"] and enabled["alphavantage"] and enabled["sec"] and enabled["spdr"]
    assert enabled["finnhub"] is False  # a blank key is no key


# -- review fixes --------------------------------------------------------------------------


def test_key_echoed_in_a_provider_message_is_redacted():
    echo = f"The key {KEY} is not valid for this request"

    def handler(request):
        host = request.url.host
        if host == "api.tiingo.com":
            return httpx.Response(200, json={"detail": echo})
        if host == "www.alphavantage.co":
            field = "Information" if request.url.params["symbol"] == "INFO" else "Error Message"
            return httpx.Response(200, json={field: echo})
        return httpx.Response(200, json={"error": echo})

    http, _ = make_http(handler)
    tiingo = TiingoProvider(http, KEY, clock=lambda: SUNDAY, monotonic=Mono())
    with pytest.raises(ProviderError) as caught:
        tiingo.get_daily_bars(["ACME"], date(2026, 6, 8), date(2026, 6, 11))
    assert KEY not in str(caught.value) and "is not valid" in str(caught.value)
    alpha = AlphaVantageHoldingsProvider(http, KEY, clock=lambda: SUNDAY)
    for symbol in ("INFO", "ERR"):
        with pytest.raises(ProviderError) as caught:
            alpha.get_holdings(symbol)
        assert KEY not in str(caught.value) and "is not valid" in str(caught.value)
    finnhub = FinnhubProfileProvider(http, KEY, clock=lambda: SUNDAY)
    with pytest.raises(ProviderError) as caught:
        finnhub.get_security_info(["ACME"])
    assert KEY not in str(caught.value) and "is not valid" in str(caught.value)


def test_tiingo_symbol_cannot_change_the_request_path():
    http, server = make_http(lambda r: httpx.Response(404, json={"detail": "not found"}))
    provider = TiingoProvider(http, KEY, clock=lambda: SUNDAY, monotonic=Mono())
    assert provider.get_daily_bars(["A?B#C"], date(2026, 6, 8), date(2026, 6, 11)) == {}
    url = server.requests[0].url
    assert url.raw_path.split(b"?")[0] == b"/tiingo/daily/a%3Fb%23c/prices"
    assert set(url.params) == {"startDate", "endDate"}
