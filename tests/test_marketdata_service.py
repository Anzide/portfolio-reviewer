"""MarketData service: provider order, fallback, caching, stale serving, status.

All providers are in-memory fakes or HTTP mocks with synthetic values."""

import json
import math
from datetime import UTC, date, datetime, timedelta

import httpx
import pandas as pd
import pytest

from portfolio_reviewer.config import Config
from portfolio_reviewer.marketdata import registry
from portfolio_reviewer.marketdata.base import (
    AuthRequired,
    CorporateAction,
    CorporateActionKind,
    Flag,
    Holding,
    HoldingsSnapshot,
    NotCovered,
    OptionChain,
    OptionQuote,
    PriceSeries,
    Provenance,
    ProviderError,
    RateLimited,
    SecurityInfo,
)
from portfolio_reviewer.marketdata.fred import FredCsvProvider
from portfolio_reviewer.marketdata.fx import FrankfurterProvider
from portfolio_reviewer.marketdata.service import (
    MarketData,
    last_settled_session,
    market_open,
)
from portfolio_reviewer.models import OptionRight
from portfolio_reviewer.net import HostPaused, Http
from portfolio_reviewer.store.db import Store

SAT = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)  # Saturday; last settled session Fri 12-11


class Clock:
    def __init__(self, now: datetime):
        self.now = now

    def __call__(self) -> datetime:
        return self.now


class FakeTime:
    def __init__(self):
        self.now = 1000.0

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def make_http(handler=None) -> Http:
    fake = FakeTime()

    def default(request):
        return httpx.Response(500)

    return Http(
        transport=httpx.MockTransport(handler or default), sleep=fake.sleep, clock=fake.clock
    )


def bars(start: str, end: str, *, base: float = 100.0, adj_factor: float = 1.0) -> pd.DataFrame:
    """Business-day bars with close = base + i and adj_close = close * adj_factor."""
    idx = pd.bdate_range(start, end, name="date")
    close = [base + i for i in range(len(idx))]
    return pd.DataFrame(
        {
            "close": close,
            "adj_close": [c * adj_factor for c in close],
            "volume": [1000.0] * len(idx),
        },
        index=idx,
    )


class FakePrices:
    def __init__(self, name: str, data: dict[str, pd.DataFrame], rank: int | None = None):
        self.name = name
        self.data = data
        self.calls: list[tuple[tuple[str, ...], date, date]] = []
        self.error: Exception | None = None
        if rank is not None:
            self.capability_rank = {"prices": rank}

    def get_daily_bars(self, symbols, start, end):
        self.calls.append((tuple(symbols), start, end))
        if self.error is not None:
            raise self.error
        out = {}
        for sym in symbols:
            frame = self.data.get(sym)
            if frame is None:
                continue
            part = frame[(frame.index >= pd.Timestamp(start)) & (frame.index <= pd.Timestamp(end))]
            if part.empty:
                continue
            out[sym] = PriceSeries(
                symbol=sym,
                frame=part.copy(),
                provenance=Provenance(source=self.name, fetched_at=SAT),
            )
        return out


def service(providers, clock=None, store=None, **kwargs) -> MarketData:
    return MarketData(
        store or Store(":memory:"),
        Config(),
        make_http(),
        providers,
        clock=clock or Clock(SAT),
        **kwargs,
    )


# -- calendar --------------------------------------------------------------------


def test_session_helpers():
    assert last_settled_session(SAT) == date(2026, 12, 11)
    # Friday 17:00 New York: the Friday bar is not final yet.
    assert last_settled_session(datetime(2026, 12, 11, 22, 0, tzinfo=UTC)) == date(2026, 12, 10)
    assert last_settled_session(datetime(2026, 12, 11, 23, 30, tzinfo=UTC)) == date(2026, 12, 11)
    # Monday morning: Friday.
    assert last_settled_session(datetime(2026, 12, 14, 14, 0, tzinfo=UTC)) == date(2026, 12, 11)
    assert market_open(datetime(2026, 12, 14, 15, 0, tzinfo=UTC))  # 10:00 New York
    assert not market_open(SAT)


# -- prices ----------------------------------------------------------------------


def test_prices_fetch_once_then_serve_from_store():
    yahoo = FakePrices("yahoo", {"SPY": bars("2026-11-02", "2026-12-11")})
    md = service([yahoo])
    out = md.prices(["spy", "SPY"], date(2026, 11, 2), date(2026, 12, 11))
    assert list(out) == ["SPY"]
    spy = out["SPY"]
    assert len(spy.frame) == 30
    assert spy.frame["close"].iloc[-1] == 129.0
    assert spy.provenance.source == "yahoo" and spy.provenance.flags == []
    assert spy.provenance.as_of == date(2026, 12, 11)
    assert yahoo.calls == [(("SPY",), date(2026, 11, 2), date(2026, 12, 11))]
    md.prices(["SPY"], date(2026, 11, 2), date(2026, 12, 11))
    md.prices(["SPY"], date(2026, 11, 20), date(2026, 12, 11))
    assert len(yahoo.calls) == 1
    assert md.fetch_failures() == []


def test_failed_refresh_serves_store_with_stale_flag_and_records_failure():
    store = Store(":memory:")
    yahoo = FakePrices("yahoo", {"SPY": bars("2026-11-02", "2026-12-11")})
    service([yahoo], store=store).prices(["SPY"], date(2026, 11, 2), date(2026, 12, 11))
    # Tuesday evening: Mon and Tue bars are due, but the provider is down.
    clock = Clock(datetime(2026, 12, 15, 23, 30, tzinfo=UTC))
    yahoo.error = ProviderError("HTTP 503")
    md = service([yahoo], clock=clock, store=store)
    spy = md.prices(["SPY"], date(2026, 11, 2), date(2026, 12, 15))["SPY"]
    assert len(spy.frame) == 30
    assert spy.provenance.flags == [Flag.STALE]
    [failure] = md.fetch_failures()
    assert failure.capability == "prices" and failure.key == "SPY"
    assert failure.provider == "yahoo" and failure.served_stale
    assert "HTTP 503" in failure.error and "cached" in failure.message
    failure.model_dump(mode="json")


def test_symbol_nobody_has_is_missing_and_negative_cached():
    yahoo = FakePrices("yahoo", {})
    md = service([yahoo])
    out = md.prices(["ZZZZ"], date(2026, 11, 2), date(2026, 12, 11))
    assert out["ZZZZ"].frame.empty
    assert list(out["ZZZZ"].frame.columns) == ["close", "adj_close", "volume"]
    assert out["ZZZZ"].provenance.flags == [Flag.MISSING]
    assert md.fetch_failures() == []  # "not covered" is an answer, not a failure
    md.prices(["ZZZZ"], date(2026, 11, 2), date(2026, 12, 11))
    assert len(yahoo.calls) == 1


def test_tail_refresh_refetches_correction_window_only():
    store = Store(":memory:")
    full = bars("2026-11-02", "2026-12-15")
    yahoo = FakePrices("yahoo", {"SPY": full})
    service([yahoo], store=store).prices(["SPY"], date(2026, 11, 2), date(2026, 12, 11))
    clock = Clock(datetime(2026, 12, 15, 23, 30, tzinfo=UTC))
    spy = service([yahoo], clock=clock, store=store).prices(
        ["SPY"], date(2026, 11, 2), date(2026, 12, 15)
    )["SPY"]
    assert yahoo.calls[-1] == (("SPY",), date(2026, 12, 4), date(2026, 12, 15))
    assert len(yahoo.calls) == 2
    assert spy.frame.index[-1].date() == date(2026, 12, 15)
    assert len(spy.frame) == 32


def test_new_dividend_rebases_history_and_triggers_full_refetch():
    store = Store(":memory:")
    yahoo = FakePrices("yahoo", {"SPY": bars("2026-11-02", "2026-12-11")})
    service([yahoo], store=store).prices(["SPY"], date(2026, 11, 2), date(2026, 12, 11))
    # A dividend on 12-14 lowers every earlier adj_close by 1 %.
    rebased = bars("2026-11-02", "2026-12-15", adj_factor=0.99)
    rebased.loc["2026-12-14":, "adj_close"] = rebased.loc["2026-12-14":, "close"]
    yahoo.data["SPY"] = rebased
    clock = Clock(datetime(2026, 12, 15, 23, 30, tzinfo=UTC))
    spy = service([yahoo], clock=clock, store=store).prices(
        ["SPY"], date(2026, 11, 2), date(2026, 12, 15)
    )["SPY"]
    assert yahoo.calls[1][1] == date(2026, 12, 4)  # tail first
    assert yahoo.calls[2] == (("SPY",), date(2026, 11, 2), date(2026, 12, 15))  # then all
    assert spy.frame.loc["2026-11-02", "adj_close"] == pytest.approx(99.0)
    assert spy.frame.loc["2026-12-15", "adj_close"] == spy.frame.loc["2026-12-15", "close"]


def test_earlier_start_pulls_full_history_once():
    store = Store(":memory:")
    yahoo = FakePrices("yahoo", {"SPY": bars("2026-10-01", "2026-12-11")})
    md = service([yahoo], store=store)
    md.prices(["SPY"], date(2026, 11, 2), date(2026, 12, 11))
    spy = md.prices(["SPY"], date(2026, 9, 1), date(2026, 12, 11))["SPY"]
    assert yahoo.calls[1] == (("SPY",), date(2026, 9, 1), date(2026, 12, 11))
    assert spy.frame.index[0].date() == date(2026, 10, 1)
    # The provider has nothing before 10-01: asking again must not refetch.
    md.prices(["SPY"], date(2026, 9, 1), date(2026, 12, 11))
    assert len(yahoo.calls) == 2


def test_fallback_order_rank_and_unconfigured_providers():
    class Locked(FakePrices):
        requires = "api_key"

        def is_configured(self):
            return False

    keyed = Locked("tiingo", {"SPY": bars("2026-12-01", "2026-12-11")}, rank=10)
    first = FakePrices("first", {"SPY": bars("2026-12-01", "2026-12-11")}, rank=20)
    second = FakePrices("second", {"GLD": bars("2026-12-01", "2026-12-11", base=400)})
    md = service([second, first, keyed])
    out = md.prices(["SPY", "GLD"], date(2026, 12, 1), date(2026, 12, 11))
    assert keyed.calls == []
    assert first.calls == [(("SPY", "GLD"), date(2026, 12, 1), date(2026, 12, 11))]
    assert second.calls == [(("GLD",), date(2026, 12, 1), date(2026, 12, 11))]
    assert out["SPY"].provenance.source == "first"
    assert out["GLD"].provenance.source == "second"
    status = {s.name: s for s in md.provider_status()}
    assert status["tiingo"].enabled is False and status["tiingo"].needs == "api_key"
    assert "API key" in status["tiingo"].message
    assert status["first"].message == "Working"


def test_rate_limit_keeps_partial_degrades_provider_and_persists():
    store = Store(":memory:")
    clock = Clock(SAT)
    primary = FakePrices("yahoo", {"SPY": bars("2026-12-01", "2026-12-11")})
    backup = FakePrices("backup", {"GLD": bars("2026-12-01", "2026-12-11", base=400)}, rank=60)

    def limited(symbols, start, end):
        primary.calls.append((tuple(symbols), start, end))
        exc = RateLimited("Too Many Requests", retry_after_s=60)
        spy = primary.data["SPY"]
        exc.partial = {
            "SPY": PriceSeries(
                symbol="SPY", frame=spy, provenance=Provenance(source="yahoo", fetched_at=SAT)
            )
        }
        raise exc

    primary.get_daily_bars = limited
    md = service([primary, backup], clock=clock, store=store)
    out = md.prices(["SPY", "GLD"], date(2026, 12, 1), date(2026, 12, 11))
    assert out["SPY"].provenance.source == "yahoo" and len(out["SPY"].frame) == 9
    assert out["GLD"].provenance.source == "backup"
    status = {s.name: s for s in md.provider_status()}["yahoo"]
    assert status.degraded and status.degraded_until == SAT + timedelta(minutes=15)
    assert "Too Many Requests" in status.message

    # A new instance (next run) within the window skips Yahoo without calling it.
    clock.now = SAT + timedelta(minutes=5)
    md2 = service([primary, backup], clock=clock, store=store)
    md2.prices(["NVDA"], date(2026, 12, 1), date(2026, 12, 11))
    assert len(primary.calls) == 1
    clock.now = SAT + timedelta(minutes=16)
    service([primary, backup], clock=clock, store=store).prices(
        ["NVDA"], date(2026, 12, 1), date(2026, 12, 11)
    )
    assert len(primary.calls) == 2


def test_unreachable_yahoo_is_paused_for_the_run_and_says_why():
    # Network down with Yahoo on: a few symbols use up their retries, then the
    # provider is degraded and every later capability skips it without a call.
    from portfolio_reviewer.marketdata.yahoo import YahooProvider, YahooTransientError

    class Down:
        def __init__(self):
            self.calls = 0

        def _fail(self, symbol, *args):
            self.calls += 1
            raise YahooTransientError(f"ConnectError for {symbol}")

        history = info = fund_data = expiries = option_chain = _fail

    client = Down()
    yahoo = YahooProvider(True, client, min_interval_s=0.0, sleep=lambda s: None)
    md = service([yahoo])
    symbols = [f"SYM{i}" for i in range(20)]
    md.prices(symbols, date(2026, 12, 1), date(2026, 12, 11))
    after_prices = client.calls
    assert after_prices <= 9  # not 3 attempts for each of the 20 symbols
    md.security_info(symbols)
    md.holdings("SOXX")
    md.option_expiries("NVDA")
    assert client.calls == after_prices
    status = {s.name: s for s in md.provider_status()}["yahoo"]
    assert status.degraded
    assert "could not be reached" in status.message and "ConnectError" in status.message
    # Every failure says why, including those of the calls that skipped Yahoo.
    failures = md.fetch_failures()
    assert {f.capability for f in failures} >= {"prices", "classification", "holdings"}
    for failure in failures:
        assert "could not be reached" in failure.message, failure.message
    skipped = [f for f in failures if f.capability == "classification"]
    assert all(f.provider == "yahoo" and "paused until" in f.message for f in skipped)


def test_host_paused_and_unexpected_errors_never_raise():
    class Paused(FakePrices):
        def get_daily_bars(self, symbols, start, end):
            raise HostPaused("paused", status=None, url="https://x.test", retryable=True)

    class Buggy(FakePrices):
        def get_daily_bars(self, symbols, start, end):
            raise KeyError("chart")

    md = service([Paused("p", {}), Buggy("b", {})])
    out = md.prices(["SPY"], date(2026, 12, 1), date(2026, 12, 11))
    assert out["SPY"].provenance.flags == [Flag.MISSING]
    [failure] = md.fetch_failures()
    assert failure.provider == "b" and "KeyError" in failure.error
    status = {s.name: s for s in md.provider_status()}
    assert status["p"].degraded and not status["b"].degraded


def test_no_provider_at_all_is_reported():
    md = service([])
    out = md.prices(["SPY"], date(2026, 12, 1), date(2026, 12, 11))
    assert out["SPY"].provenance.flags == [Flag.MISSING]
    [failure] = md.fetch_failures()
    assert failure.provider is None and "No working provider" in failure.message


def test_price_frame_is_wide_and_never_filled():
    a = bars("2026-12-01", "2026-12-11")
    b = bars("2026-12-01", "2026-12-11", base=50).drop(pd.Timestamp("2026-12-07"))
    md = service([FakePrices("yahoo", {"AAA": a, "BBB": b})])
    frame = md.price_frame(["aaa", "BBB", "ZZZ"], date(2026, 12, 1), date(2026, 12, 11))
    assert list(frame.columns) == ["AAA", "BBB", "ZZZ"]
    assert frame.index.name == "date" and len(frame) == 9
    assert math.isnan(frame.loc["2026-12-07", "BBB"])
    assert frame.loc["2026-12-04", "BBB"] == 53.0
    assert frame.loc["2026-12-08", "BBB"] == 55.0  # the bar after the gap, not shifted
    assert frame["ZZZ"].isna().all()
    assert frame.attrs["flags"] == {"AAA": [], "BBB": [], "ZZZ": ["missing"]}
    with pytest.raises(ValueError):
        md.price_frame(["AAA"], date(2026, 12, 1), date(2026, 12, 11), field="open")


def test_latest_close_comes_from_stored_bars():
    frame = pd.DataFrame(
        {
            "close": [698.00, 699.25, 702.40],
            "adj_close": [698.0, 699.25, 702.4],
            "volume": [1.0] * 3,
        },
        index=pd.DatetimeIndex(["2026-12-09", "2026-12-10", "2026-12-11"], name="date"),
    )
    md = service([FakePrices("yahoo", {"SPY": frame})])
    latest = md.latest_close("SPY", date(2026, 12, 12))
    assert (latest.last_date, latest.last_close) == (date(2026, 12, 11), 702.40)
    assert (latest.prev_date, latest.prev_close) == (date(2026, 12, 10), 699.25)
    latest.model_dump(mode="json")
    empty = service([FakePrices("yahoo", {})]).latest_close("NONE", date(2026, 12, 12))
    assert empty.last_close is None and empty.provenance.flags == [Flag.MISSING]


# -- classification ----------------------------------------------------------------


class FakeInfo:
    def __init__(self, name, infos: dict[str, dict], rank=None):
        self.name = name
        self.infos = infos
        self.calls: list[tuple[str, ...]] = []
        self.error: Exception | None = None
        if rank is not None:
            self.capability_rank = {"classification": rank}

    def get_security_info(self, symbols):
        self.calls.append(tuple(symbols))
        if self.error is not None:
            raise self.error
        return {
            s: SecurityInfo(
                symbol=s, provenance=Provenance(source=self.name, fetched_at=SAT), **self.infos[s]
            )
            for s in symbols
            if s in self.infos
        }


def test_security_info_overrides_caching_and_missing():
    yahoo = FakeInfo(
        "yahoo",
        {
            "SGOV": {"name": "0-3 Month Treasury", "quote_type": "ETF", "asset_class": "bond"},
            "GLD": {"name": "Gold", "quote_type": "ETF", "asset_class": "other"},
            "GOOG": {"name": "Alphabet", "quote_type": "EQUITY", "asset_class": "equity"},
        },
    )
    md = service([yahoo], asset_class_overrides={"goog": "Multi Asset"})
    out = md.security_info(["SGOV", "GLD", "GOOG", "XYZ"])
    assert out["SGOV"].asset_class == "treasury_bills"  # built-in override
    assert out["GLD"].asset_class == "commodity:gold"
    assert out["GOOG"].asset_class == "multi_asset"  # the user's override wins
    assert out["XYZ"].provenance.flags == [Flag.MISSING] and out["XYZ"].asset_class is None
    assert md.fetch_failures() == []
    md.security_info(["SGOV", "GLD", "GOOG", "XYZ"])
    assert yahoo.calls == [("SGOV", "GLD", "GOOG", "XYZ")]  # cached, negatives too
    for info in out.values():
        json.dumps(info.model_dump(mode="json"))
    with pytest.raises(ValueError):
        service([yahoo], asset_class_overrides={"GOOG": "stonks"})


def test_security_info_missing_symbol_keeps_override_class():
    md = service([FakeInfo("yahoo", {})])
    assert md.security_info(["IAU"])["IAU"].asset_class == "commodity:gold"


def test_security_info_stale_after_ttl_when_provider_fails():
    store = Store(":memory:")
    yahoo = FakeInfo("yahoo", {"GOOG": {"name": "Alphabet", "asset_class": "equity"}})
    service([yahoo], store=store).security_info(["GOOG"])
    yahoo.error = ProviderError("HTTP 500")
    clock = Clock(SAT + timedelta(days=31))
    md = service([yahoo], clock=clock, store=store)
    info = md.security_info(["GOOG"])["GOOG"]
    assert info.name == "Alphabet" and info.provenance.flags == [Flag.STALE]
    assert md.fetch_failures()[0].served_stale
    # Within the TTL nothing is fetched.
    calls = len(yahoo.calls)
    service([yahoo], clock=Clock(SAT + timedelta(days=29)), store=store).security_info(["GOOG"])
    assert len(yahoo.calls) == calls


def test_security_info_later_provider_fills_gaps():
    primary = FakeInfo("yahoo", {"ABC": {"name": "Abc Corp", "sector": "Industrials"}})
    secondary = FakeInfo(
        "sec",
        {"ABC": {"asset_class": "equity", "cik": "0000000001", "sector": "SIC 3674"}},
        rank=80,
    )
    info = service([secondary, primary]).security_info(["ABC"])["ABC"]
    assert info.asset_class == "equity" and info.cik == "0000000001"
    assert info.sector == "Industrials"  # primary value kept
    assert info.provenance.source == "yahoo"


# -- holdings, actions -------------------------------------------------------------


class FakeHoldings:
    def __init__(self, name, snapshots, rank=None):
        self.name = name
        self.snapshots = snapshots
        self.calls: list[str] = []
        self.error: Exception | None = None
        if rank is not None:
            self.capability_rank = {"holdings": rank}

    def get_holdings(self, fund_symbol):
        self.calls.append(fund_symbol)
        if self.error is not None:
            raise self.error
        return self.snapshots.get(fund_symbol)


def _snapshot(source, as_of, coverage, flags=()):
    return HoldingsSnapshot(
        fund_symbol="SPY",
        as_of=as_of,
        holdings=[Holding(name="Alpha", ticker="AAA", weight=coverage)],
        coverage=coverage,
        provenance=Provenance(source=source, fetched_at=SAT, flags=list(flags)),
    )


def test_holdings_order_staleness_and_negative_cache():
    nport = FakeHoldings("sec_nport", {"SPY": _snapshot("sec_nport", date(2026, 9, 30), 1.0)})
    yahoo = FakeHoldings(
        "yahoo", {"SPY": _snapshot("yahoo", date(2026, 12, 12), 0.42, [Flag.PARTIAL])}, rank=90
    )
    md = service([yahoo, nport])
    snap = md.holdings("spy")
    assert snap.provenance.source == "sec_nport"
    assert snap.provenance.flags == [Flag.STALE]  # 73 days old
    assert yahoo.calls == []
    nport.snapshots = {}
    snap = service([yahoo, nport]).holdings("SPY")
    assert snap.provenance.flags == [Flag.PARTIAL] and snap.coverage == 0.42
    nobody = service([FakeHoldings("x", {})])
    assert nobody.holdings("GLD") is None
    assert nobody.holdings("GLD") is None
    assert nobody.providers[0].calls == ["GLD"]


def test_holdings_serves_cache_when_refresh_fails():
    store = Store(":memory:")
    p = FakeHoldings("issuer", {"SPY": _snapshot("issuer", date(2026, 12, 10), 0.9995)})
    service([p], store=store).holdings("SPY")
    p.error = ProviderError("HTTP 406")
    md = service([p], clock=Clock(SAT + timedelta(days=8)), store=store)
    snap = md.holdings("SPY")
    assert snap.coverage == pytest.approx(0.9995)
    assert snap.provenance.flags == [Flag.STALE]
    assert md.fetch_failures()[0].provider == "issuer"


class FakeActions:
    name = "yahoo"

    def __init__(self, actions):
        self.actions = actions
        self.calls: list[tuple[date, date]] = []
        self.error: Exception | None = None

    def get_actions(self, symbol, start, end):
        self.calls.append((start, end))
        if self.error is not None:
            raise self.error
        return [a for a in self.actions if start <= a.ex_date <= end]


def test_actions_cache_and_stale():
    divs = [
        CorporateAction(symbol="SPY", kind=CorporateActionKind.DIVIDEND, ex_date=d, amount=amt)
        for d, amt in [(date(2026, 6, 19), 1.70), (date(2026, 9, 18), 1.75)]
    ]
    store = Store(":memory:")
    p = FakeActions(divs)
    md = service([p], store=store)
    got = md.actions("SPY", date(2026, 1, 1), date(2026, 12, 1))
    assert [a.amount for a in got.actions] == [1.70, 1.75]
    assert got.provenance.flags == []
    sub = md.actions("SPY", date(2026, 7, 1), date(2026, 10, 1))
    assert [a.ex_date for a in sub.actions] == [date(2026, 9, 18)]
    assert len(p.calls) == 1
    # A wider window refetches the union of both ranges.
    md.actions("SPY", date(2025, 1, 1), date(2026, 12, 1))
    assert p.calls[-1] == (date(2025, 1, 1), date(2026, 12, 1))
    p.error = ProviderError("down")
    later = service([p], clock=Clock(SAT + timedelta(days=8)), store=store)
    stale = later.actions("SPY", date(2026, 1, 1), date(2026, 12, 1))
    assert stale.provenance.flags == [Flag.STALE] and len(stale.actions) == 2
    none = service([FakeActions([])]).actions("XYZ", date(2026, 1, 1), date(2026, 2, 1))
    assert none.actions == [] and none.provenance.flags == []


# -- options -----------------------------------------------------------------------


class FakeOptions:
    name = "yahoo"

    def __init__(self):
        self.chain_calls = 0
        self.expiry_calls = 0
        self.error: Exception | None = None

    def list_expiries(self, underlying):
        self.expiry_calls += 1
        if self.error is not None:
            raise self.error
        return [date(2026, 12, 11), date(2026, 12, 18), date(2027, 1, 15)]

    def get_chain(self, underlying, expiry):
        self.chain_calls += 1
        if self.error is not None:
            raise self.error
        quote = OptionQuote(
            contract_symbol="SPY261218C00705000",
            underlying=underlying,
            expiry=expiry,
            right=OptionRight.CALL,
            strike=705.0,
            bid=8.40,
            ask=8.60,
            open_interest=1000,
            iv_provider=0.2150,
        )
        return OptionChain(
            underlying=underlying,
            underlying_price=702.40,
            expiry=expiry,
            quotes=[quote],
            provenance=Provenance(source="yahoo", fetched_at=SAT),
        )


def test_option_chain_ttl_and_after_close_snapshot():
    store = Store(":memory:")
    p = FakeOptions()
    friday_1500 = datetime(2026, 12, 11, 20, 0, tzinfo=UTC)
    clock = Clock(friday_1500)
    md = service([p], clock=clock, store=store)
    expiry = date(2026, 12, 18)
    assert md.option_chain("SPY", expiry).underlying_price == 702.40
    clock.now = friday_1500 + timedelta(minutes=10)
    md.option_chain("SPY", expiry)
    assert p.chain_calls == 1
    clock.now = friday_1500 + timedelta(minutes=50)  # 15:50, still open, TTL passed
    md.option_chain("SPY", expiry)
    assert p.chain_calls == 2
    # Saturday: the snapshot from Friday's session is used, no weekend pull.
    clock.now = SAT
    md.option_chain("SPY", expiry)
    assert p.chain_calls == 2
    # A cache from an older session is refreshed; if that fails it is served STALE.
    clock.now = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)
    p.error = ProviderError("down")
    chain = md.option_chain("SPY", expiry)
    assert chain.provenance.flags == [Flag.STALE]
    assert service([FakeOptions()], clock=clock).option_chain("QQQ", expiry) is not None


def test_option_expiries_drop_past_dates_and_go_stale():
    store = Store(":memory:")
    p = FakeOptions()
    md = service([p], store=store)
    got = md.option_expiries("SPY")
    assert got.expiries == [date(2026, 12, 18), date(2027, 1, 15)]
    md.option_expiries("SPY")
    assert p.expiry_calls == 1
    p.error = ProviderError("down")
    later = service([p], clock=Clock(SAT + timedelta(days=2)), store=store).option_expiries("SPY")
    assert later.provenance.flags == [Flag.STALE] and len(later.expiries) == 2


# -- FX and rates -----------------------------------------------------------------


def frankfurter_handler(calls):
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        start, end = request.url.path.rsplit("/", 1)[1].split("..")
        days = pd.bdate_range(start, end)
        symbols = request.url.params["symbols"].split(",")
        rates = {
            d.date().isoformat(): {s: 0.90 + i / 1000 for s in symbols} for i, d in enumerate(days)
        }
        return httpx.Response(200, json={"base": request.url.params["base"], "rates": rates})

    return handler


def test_fx_rates_cache_identity_and_lookback():
    calls: list[str] = []
    http = make_http(frankfurter_handler(calls))
    md = MarketData(
        Store(":memory:"), Config(), http, [FrankfurterProvider(http)], clock=Clock(SAT)
    )
    out = md.fx_rates("usd", ["EUR", "USD"], date(2026, 12, 7), date(2026, 12, 11))
    assert list(out) == ["EUR"]
    eur = out["EUR"]
    assert [r.rate for r in eur.rates] == [0.900, 0.901, 0.902, 0.903, 0.904]
    assert eur.provenance.source == "frankfurter" and eur.provenance.as_of == date(2026, 12, 11)
    md.fx_rates("USD", ["EUR"], date(2026, 12, 8), date(2026, 12, 10))
    assert len(calls) == 1
    # Sunday lookup falls back to Friday's rate within the cached window.
    rate = md.fx_rate("USD", "EUR", date(2026, 12, 13))
    assert rate.date == date(2026, 12, 11) and rate.rate == 0.904
    assert md.fx_rate("EUR", "eur", date(2026, 12, 13)).rate == 1.0


def test_fx_weekend_window_does_not_refetch_and_failures_go_stale():
    calls: list[str] = []
    http = make_http(frankfurter_handler(calls))
    store = Store(":memory:")
    md = MarketData(store, Config(), http, [FrankfurterProvider(http)], clock=Clock(SAT))
    md.fx_rates("USD", ["EUR"], date(2026, 12, 7), date(2026, 12, 11))
    weekend = md.fx_rates("USD", ["EUR"], date(2026, 12, 12), date(2026, 12, 13))
    assert weekend["EUR"].rates == [] and weekend["EUR"].provenance.flags == [Flag.MISSING]
    md.fx_rates("USD", ["EUR"], date(2026, 12, 12), date(2026, 12, 13))
    assert len(calls) == 2

    def down(request):
        return httpx.Response(503)

    http2 = make_http(down)
    later = MarketData(
        store, Config(), http2, [FrankfurterProvider(http2)], clock=Clock(SAT + timedelta(days=3))
    )
    out = later.fx_rates("USD", ["EUR"], date(2026, 12, 7), date(2026, 12, 15))
    assert out["EUR"].provenance.flags == [Flag.STALE]
    assert len(out["EUR"].rates) == 5
    assert later.fetch_failures()[0].capability == "fx"


def test_fx_request_after_a_gap_does_not_mark_the_gap_covered():
    # Cached 12-07..12-11 (final, fetched on 12-12), then a later window
    # 12-21..12-23 is asked for. The fetch must start right after the cached
    # range, or 12-14..12-18 would count as covered without ever being fetched
    # and come back empty for good.
    calls: list[str] = []
    http = make_http(frankfurter_handler(calls))
    clock = Clock(SAT)
    md = MarketData(Store(":memory:"), Config(), http, [FrankfurterProvider(http)], clock=clock)
    md.fx_rates("USD", ["EUR"], date(2026, 12, 7), date(2026, 12, 11))
    clock.now = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
    md.fx_rates("USD", ["EUR"], date(2026, 12, 21), date(2026, 12, 23))
    assert calls[-1] == "/v1/2026-12-12..2026-12-23"
    gap = md.fx_rates("USD", ["EUR"], date(2026, 12, 14), date(2026, 12, 18))["EUR"]
    assert [r.date for r in gap.rates] == [date(2026, 12, d) for d in (14, 15, 16, 17, 18)]
    assert gap.provenance.flags == []
    assert len(calls) == 2


def test_series_plan_reaches_back_to_the_last_final_day():
    from portfolio_reviewer.marketdata.service import _series_plan

    entry = {
        "covered": ["2026-12-01", "2026-12-11"],
        "fetched_at": "2026-12-11T10:00:00+00:00",  # the 12-11 value may not exist yet
        "points": {},
    }
    now = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
    ttl = timedelta(hours=6)
    # Final through 12-10, so the fetch starts at 12-11 at the latest.
    assert _series_plan(entry, date(2026, 12, 21), date(2026, 12, 23), now, ttl) == (
        date(2026, 12, 11),
        date(2026, 12, 23),
    )
    # A start inside the correction window is kept.
    assert _series_plan(entry, date(2026, 12, 5), date(2026, 12, 23), now, ttl) == (
        date(2026, 12, 5),
        date(2026, 12, 23),
    )
    assert _series_plan(entry, date(2026, 12, 2), date(2026, 12, 9), now, ttl) is None


def test_provider_error_with_partial_results_keeps_them():
    # A provider that fails for one symbol hands back what it already has.
    class OneBad(FakePrices):
        def get_daily_bars(self, symbols, start, end):
            got = super().get_daily_bars(symbols, start, end)
            exc = ProviderError("BAD: failed after 3 attempts")
            exc.partial = got
            raise exc

    first = OneBad("yahoo", {"SPY": bars("2026-12-01", "2026-12-11")})
    backup = FakePrices("backup", {"BAD": bars("2026-12-01", "2026-12-11", base=5)}, rank=60)
    md = service([first, backup])
    out = md.prices(["SPY", "BAD"], date(2026, 12, 1), date(2026, 12, 11))
    assert out["SPY"].provenance.source == "yahoo" and len(out["SPY"].frame) == 9
    assert out["BAD"].provenance.source == "backup"
    assert backup.calls == [(("BAD",), date(2026, 12, 1), date(2026, 12, 11))]
    assert md.fetch_failures() == []


FRED_BODY = (
    "observation_date,DGS3MO\n"
    "2026-11-30,4.31\n"
    "2026-12-07,4.37\n"
    "2026-12-08,4.37\n"
    "2026-12-09,4.38\n"
    "2026-12-10,4.36\n"
    "2026-12-11,\n"
)


def test_risk_free_rate_from_fred():
    calls: list[httpx.Request] = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, text=FRED_BODY)

    http = make_http(handler)
    md = MarketData(Store(":memory:"), Config(), http, [FredCsvProvider(http)], clock=Clock(SAT))
    rf = md.risk_free_rate(date(2026, 12, 12))
    assert rf.rate == pytest.approx(0.0436)
    assert rf.observation_date == date(2026, 12, 10)
    assert rf.series_id == "DGS3MO" and rf.provenance.flags == []
    assert calls[0].url.params["cosd"] == "2026-11-28"
    md.risk_free_rate(date(2026, 12, 12))
    assert len(calls) == 1
    # No look-ahead: as of 12-08 the 12-08 value is used.
    assert md.risk_free_rate(date(2026, 12, 8)).observation_date == date(2026, 12, 8)
    # Sunday 12-06: the last observation is Monday 11-30, 6 days back, which is
    # still inside the 7-day freshness limit.
    sunday = md.risk_free_rate(date(2026, 12, 6))
    assert sunday.observation_date == date(2026, 11, 30)
    assert sunday.rate == pytest.approx(0.0431) and sunday.provenance.flags == []
    json.dumps(rf.model_dump(mode="json"))


def test_risk_free_rate_stale_and_missing():
    def only_old(request):
        return httpx.Response(200, text="observation_date,DGS3MO\n2026-11-30,4.31\n")

    http = make_http(only_old)
    md = MarketData(Store(":memory:"), Config(), http, [FredCsvProvider(http)], clock=Clock(SAT))
    rf = md.risk_free_rate(date(2026, 12, 12))
    assert rf.observation_date == date(2026, 11, 30)
    assert rf.provenance.flags == [Flag.STALE]

    def down(request):
        return httpx.Response(503)

    http2 = make_http(down)
    md2 = MarketData(Store(":memory:"), Config(), http2, [FredCsvProvider(http2)], clock=Clock(SAT))
    missing = md2.risk_free_rate(date(2026, 12, 12))
    assert missing.rate is None and missing.provenance.flags == [Flag.MISSING]
    assert md2.fetch_failures()[0].provider == "fred"
    json.dumps(missing.model_dump(mode="json"))


# -- registry and status ----------------------------------------------------------


def test_default_providers_and_status_page():
    config = Config()
    http = make_http()
    providers = registry.default_providers(config, http)
    assert [type(p).__name__ for p in providers] == [
        "YahooProvider",
        "FrankfurterProvider",
        "FredCsvProvider",
        "TiingoProvider",
        "AlphaVantageHoldingsProvider",
        "FinnhubProfileProvider",
        "SpdrHoldingsProvider",
        "VanEckHoldingsProvider",
        "SecProvider",
    ]
    assert registry.capabilities_of(providers[0]) == [
        "prices",
        "actions",
        "classification",
        "holdings",
        "options",
        "fx",
    ]
    assert registry.rank(providers[0], "holdings") == 90
    assert registry.rank(providers[0], "prices") == registry.DEFAULT_RANK
    config.general.language = "zh"
    md = MarketData(Store(":memory:"), config, http, clock=Clock(SAT))
    rows = {s.name: s for s in md.provider_status()}
    assert rows["yahoo"].enabled is False and rows["yahoo"].needs == "consent"
    assert "使用条款" in rows["yahoo"].message
    assert rows["frankfurter"].enabled and rows["frankfurter"].message == "尚未使用"
    assert rows["fred"].capabilities == ["rates"]
    for row in rows.values():
        json.dumps(row.model_dump(mode="json"))
    # Without consent Yahoo is never called: prices are simply missing.
    out = md.prices(["SPY"], date(2026, 12, 1), date(2026, 12, 11))
    assert out["SPY"].provenance.flags == [Flag.MISSING]
    assert "not set up" in md.fetch_failures()[0].error
    consented = Config()
    consented.marketdata.yahoo_consent = True
    assert registry.default_providers(consented, http)[0].is_configured()


def test_auth_required_and_not_covered_are_handled():
    class NeedsKey(FakePrices):
        def get_daily_bars(self, symbols, start, end):
            raise AuthRequired("key rejected")

    class Nope(FakePrices):
        def get_daily_bars(self, symbols, start, end):
            raise NotCovered("no")

    md = service([NeedsKey("k", {}), Nope("n", {})])
    out = md.prices(["SPY"], date(2026, 12, 1), date(2026, 12, 11))
    assert out["SPY"].provenance.flags == [Flag.MISSING]
    [failure] = md.fetch_failures()
    assert failure.provider == "k" and failure.error == "key rejected"


def test_provider_switch_never_mixes_price_bases_in_the_store():
    # The fallback provider has a shorter history than what is stored. Writing
    # it would leave older bars on the first provider's basis (a fake jump at
    # the seam), so the stored series is kept and served STALE instead.
    store = Store(":memory:")
    first = FakePrices("first", {"SPY": bars("2026-11-02", "2026-12-15")})
    second = FakePrices(
        "second", {"SPY": bars("2026-12-01", "2026-12-15", adj_factor=0.98)}, rank=60
    )
    service([first, second], store=store).prices(["SPY"], date(2026, 11, 2), date(2026, 12, 11))
    first.error = ProviderError("down")
    clock = Clock(datetime(2026, 12, 15, 23, 30, tzinfo=UTC))
    md = service([first, second], clock=clock, store=store)
    spy = md.prices(["SPY"], date(2026, 11, 2), date(2026, 12, 15))["SPY"]
    assert (spy.frame["adj_close"] / spy.frame["close"]).round(6).unique().tolist() == [1.0]
    assert spy.frame.index[-1].date() == date(2026, 12, 11)
    assert spy.provenance.source == "first" and spy.provenance.flags == [Flag.STALE]
    [failure] = md.fetch_failures()
    assert failure.provider == "second" and failure.served_stale
    assert "2026-12-01" in failure.error

    # A head extension served by a different, shorter provider is refused too.
    store2 = Store(":memory:")
    a = FakePrices("a", {"QQQ": bars("2026-11-02", "2026-12-11")})
    b = FakePrices("b", {"QQQ": bars("2026-11-23", "2026-12-11", adj_factor=0.9)}, rank=60)
    service([a, b], store=store2).prices(["QQQ"], date(2026, 11, 16), date(2026, 12, 11))
    a.error = ProviderError("down")
    md2 = service([a, b], store=store2)
    qqq = md2.prices(["QQQ"], date(2026, 11, 2), date(2026, 12, 11))["QQQ"]
    assert (qqq.frame["adj_close"] / qqq.frame["close"]).round(6).unique().tolist() == [1.0]


def test_provider_switch_on_tail_re_pulls_full_history_from_one_source():
    store = Store(":memory:")
    first = FakePrices("first", {"SPY": bars("2026-11-02", "2026-12-15")})
    second = FakePrices("second", {"SPY": bars("2026-11-02", "2026-12-15", adj_factor=0.98)})
    second.capability_rank = {"prices": 60}
    service([first, second], store=store).prices(["SPY"], date(2026, 11, 2), date(2026, 12, 11))
    first.error = ProviderError("down")
    clock = Clock(datetime(2026, 12, 15, 23, 30, tzinfo=UTC))
    md = service([first, second], clock=clock, store=store)
    spy = md.prices(["SPY"], date(2026, 11, 2), date(2026, 12, 15))["SPY"]
    assert second.calls == [
        (("SPY",), date(2026, 12, 4), date(2026, 12, 15)),
        (("SPY",), date(2026, 11, 2), date(2026, 12, 15)),
    ]
    assert spy.provenance.source == "second" and spy.provenance.flags == []
    # Every stored bar now has the second source's basis: no jump at the seam.
    assert (spy.frame["adj_close"] / spy.frame["close"]).round(6).unique().tolist() == [0.98]


# -- failures as the user reads them -------------------------------------------------


def _default_service(lang: str = "en", **marketdata) -> MarketData:
    config = Config()
    config.general.language = lang
    for name, value in marketdata.items():
        setattr(config.marketdata, name, value)
    return MarketData(Store(":memory:"), config, make_http(), clock=Clock(SAT))


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_requests_waiting_for_yahoo_terms_are_only_counted(lang):
    md = _default_service(lang)
    symbols = ["SPY", "GLD", "QQQ", "IEF", "UUP", "USO", "TLT"]
    md.prices(symbols, date(2026, 12, 1), date(2026, 12, 11))
    md.security_info(symbols[:3])
    failures = md.fetch_failures()
    assert len(failures) == 10
    assert md.waits_for_yahoo_terms("prices") and md.waits_for_yahoo_terms("classification")
    assert not md.waits_for_yahoo_terms("fx")  # Frankfurter needs nothing
    summary = md.summarize_failures(failures)
    assert summary.count == 10 and summary.yahoo_terms == 10 and summary.lines == []
    # A repeated request counts once.
    assert md.summarize_failures([*failures, *failures]).count == 10


def test_a_keyed_provider_means_prices_do_not_wait_for_yahoo_terms():
    md = _default_service(api_keys={"tiingo": "SYNTHETIC"})
    assert not md.waits_for_yahoo_terms("prices")
    assert md.waits_for_yahoo_terms("options")


def test_unconfigured_providers_without_yahoo_are_listed_not_counted_as_terms():
    class Locked(FakePrices):
        requires = "api_key"

        def is_configured(self):
            return False

    md = service([Locked("tiingo", {})])
    md.prices(["SPY", "GLD"], date(2026, 12, 1), date(2026, 12, 11))
    summary = md.summarize_failures(md.fetch_failures())
    assert summary.yahoo_terms == 0
    assert summary.lines == ["No working provider for daily prices (2: SPY, GLD)"]


@pytest.mark.parametrize(
    ("lang", "line"),
    [
        (
            "en",
            "broken could not fetch daily prices (7: A1, A2, A3, A4, A5 and 2 more): "
            "network is unreachable",
        ),
        (
            "zh",
            "broken 获取日线价格失败（共 7 项：A1、A2、A3、A4、A5 及另外 2 项）："
            "network is unreachable",
        ),
    ],
)
def test_the_same_failure_of_many_keys_is_one_line(lang, line):
    broken = FakePrices("broken", {})
    broken.error = ProviderError("network is unreachable")
    config = Config()
    config.general.language = lang
    md = MarketData(Store(":memory:"), config, make_http(), [broken], clock=Clock(SAT))
    for sym in ["A1", "A2", "A3", "A4", "A5", "A6", "A7"]:
        md.prices([sym], date(2026, 12, 1), date(2026, 12, 11))
    failures = md.fetch_failures()
    summary = md.summarize_failures(failures)
    assert summary.count == 7 and summary.yahoo_terms == 0
    assert summary.lines == [line]
    # One key keeps its own message.
    assert md.summarize_failures(failures[:1]).lines == [failures[0].message]


def test_failures_differing_in_error_or_cached_data_stay_apart():
    store = Store(":memory:")
    stored = {s: bars("2026-11-02", "2026-12-11") for s in ("SPY", "GLD")}
    broken = FakePrices("broken", stored)
    service([broken], store=store).prices(["SPY", "GLD"], date(2026, 11, 2), date(2026, 12, 11))
    # Tuesday evening: new bars are due, but the provider is down.
    md = service([broken], clock=Clock(datetime(2026, 12, 15, 23, 30, tzinfo=UTC)), store=store)
    broken.error = ProviderError("timed out")
    md.prices(["SPY", "GLD", "QQQ", "IEF"], date(2026, 11, 2), date(2026, 12, 15))
    broken.error = ProviderError("HTTP 503")
    md.prices(["UUP"], date(2026, 11, 2), date(2026, 12, 15))
    summary = md.summarize_failures(md.fetch_failures())
    assert summary.count == 5
    assert summary.lines == [
        "broken could not fetch daily prices (2: SPY, GLD): timed out; showing cached data",
        "broken could not fetch daily prices (2: QQQ, IEF): timed out",
        "broken could not fetch daily prices for UUP: HTTP 503",
    ]


def test_failures_are_logged_below_warning(caplog):
    md = service([])
    with caplog.at_level("INFO", logger="portfolio_reviewer.marketdata.service"):
        md.prices(["SPY"], date(2026, 12, 1), date(2026, 12, 11))
    records = [r for r in caplog.records if "No working provider" in r.getMessage()]
    assert records and all(r.levelname == "INFO" for r in records)
