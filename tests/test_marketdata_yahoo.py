"""YahooProvider tests. Every frame and dict here is synthetic: shaped like
yfinance 1.8 output, with made-up values."""

import math
import stat
import time
from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest

from portfolio_reviewer.marketdata import yahoo as yahoo_module
from portfolio_reviewer.marketdata.base import (
    AuthRequired,
    CorporateActionKind,
    Flag,
    NotCovered,
    ProviderError,
    RateLimited,
)
from portfolio_reviewer.marketdata.classify import (
    BUILTIN_OVERRIDES,
    apply_overrides,
    classify,
    country_code,
    is_valid_asset_class,
    normalize_asset_class,
)
from portfolio_reviewer.marketdata.yahoo import (
    UNREACHABLE_AFTER,
    UNREACHABLE_PAUSE_S,
    FundData,
    HistoryResult,
    RawChain,
    YahooProvider,
    YahooTransientError,
    _translate,
    option_quote_flags,
    to_yahoo_symbol,
)
from portfolio_reviewer.models import OptionRight

# Attempts per call with the provider's default retries.
YAHOO_ATTEMPTS = 3

# Saturday 2026-12-12 12:00 UTC: the last settled session is Friday 2026-12-11.
SAT_NOON = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)


def yahoo_frame(rows, tz="America/New_York"):
    """rows: (date, close, adj_close, volume, dividend, split[, capital_gain])."""
    idx = pd.DatetimeIndex([pd.Timestamp(r[0]) for r in rows]).tz_localize(tz)
    data = {
        "Open": [r[1] for r in rows],
        "High": [r[1] for r in rows],
        "Low": [r[1] for r in rows],
        "Close": [r[1] for r in rows],
        "Adj Close": [r[2] for r in rows],
        "Volume": [r[3] for r in rows],
        "Dividends": [r[4] for r in rows],
        "Stock Splits": [r[5] for r in rows],
    }
    if any(len(r) > 6 for r in rows):
        data["Capital Gains"] = [r[6] if len(r) > 6 else 0.0 for r in rows]
    return pd.DataFrame(data, index=idx)


SPY_ROWS = [
    ("2026-09-16", 660.00, 657.00, 70e6, 0.0, 0.0, 0.0),
    ("2026-09-17", 662.00, 659.00, 71e6, 0.0, 0.0, 0.0),
    ("2026-09-18", 661.00, 661.00, 90e6, 1.75, 0.0, 0.0),
    ("2026-09-21", 665.00, 665.00, 60e6, 0.0, 0.0, 0.0),
]


class FakeClient:
    """Stand-in for YFinanceClient. ``errors[(method, symbol)]`` is a queue of
    exceptions raised (``None`` = succeed) before the normal answer."""

    def __init__(self):
        self.histories: dict[str, HistoryResult] = {}
        self.infos: dict[str, dict] = {}
        self.funds: dict[str, FundData] = {}
        self.expiry_lists: dict[str, list[str]] = {}
        self.chains: dict[tuple[str, str], RawChain] = {}
        self.errors: dict[tuple[str, str], list] = {}
        self.calls: list[tuple[str, str]] = []

    def _enter(self, method, symbol):
        self.calls.append((method, symbol))
        queue = self.errors.get((method, symbol))
        if queue:
            exc = queue.pop(0)
            if exc is not None:
                raise exc

    def history(self, symbol, start, end_exclusive):
        self._enter("history", symbol)
        if symbol not in self.histories:
            raise NotCovered(symbol)
        return self.histories[symbol]

    def info(self, symbol):
        self._enter("info", symbol)
        return self.infos.get(symbol, {"trailingPegRatio": None})

    def fund_data(self, symbol):
        self._enter("fund_data", symbol)
        if symbol not in self.funds:
            raise NotCovered(symbol)
        return self.funds[symbol]

    def expiries(self, symbol):
        self._enter("expiries", symbol)
        return self.expiry_lists.get(symbol, [])

    def option_chain(self, symbol, expiry):
        self._enter("option_chain", symbol)
        if (symbol, expiry) not in self.chains:
            raise NotCovered(symbol)
        return self.chains[(symbol, expiry)]


class Sleeps:
    def __init__(self):
        self.calls: list[float] = []
        self.now = 0.0

    def sleep(self, s):
        self.calls.append(s)
        self.now += s

    def monotonic(self):
        return self.now


def provider(client, *, clock=SAT_NOON, consent=True, sleeps=None, min_interval_s=0.0, lang="en"):
    sleeps = sleeps or Sleeps()
    return YahooProvider(
        consent,
        client,
        lang=lang,
        min_interval_s=min_interval_s,
        sleep=sleeps.sleep,
        monotonic=sleeps.monotonic,
        clock=lambda: clock,
    )


# -- consent ---------------------------------------------------------------------


def test_every_call_needs_consent_and_message_is_translated():
    client = FakeClient()
    p = provider(client, consent=False, lang="zh")
    assert not p.is_configured()
    calls = [
        lambda: p.get_daily_bars(["SPY"], date(2026, 1, 1), date(2026, 2, 1)),
        lambda: p.get_actions("SPY", date(2026, 1, 1), date(2026, 2, 1)),
        lambda: p.get_security_info(["SPY"]),
        lambda: p.get_holdings("SPY"),
        lambda: p.list_expiries("SPY"),
        lambda: p.get_chain("SPY", date(2026, 12, 17)),
        lambda: p.get_rates("USD", ["EUR"], date(2026, 1, 1), date(2026, 2, 1)),
    ]
    for call in calls:
        with pytest.raises(AuthRequired) as err:
            call()
        assert "Yahoo Finance" in str(err.value) and "确认" in str(err.value)
    assert client.calls == []


# -- prices ----------------------------------------------------------------------


def test_daily_bars_columns_dates_and_actions():
    client = FakeClient()
    client.histories["SPY"] = HistoryResult(yahoo_frame(SPY_ROWS), "USD", "America/New_York")
    p = provider(client)
    out = p.get_daily_bars(["spy"], date(2026, 9, 16), date(2026, 9, 21))
    series = out["SPY"]
    frame = series.frame
    assert list(frame.columns) == ["close", "adj_close", "volume"]
    assert frame.index.tz is None and frame.index.name == "date"
    assert [d.date() for d in frame.index] == [
        date(2026, 9, 16),
        date(2026, 9, 17),
        date(2026, 9, 18),
        date(2026, 9, 21),
    ]
    # Adj Close < Close before the ex-date, equal from it (total-return basis).
    assert frame.loc["2026-09-17", "adj_close"] == pytest.approx(659.0)
    assert frame.loc["2026-09-18", "adj_close"] == frame.loc["2026-09-18", "close"]
    assert series.provenance.source == "yahoo"
    assert series.provenance.as_of == date(2026, 9, 21)
    assert series.provenance.flags == []
    # Actions seen during the bar fetch are reused: no second history call.
    actions = p.get_actions("SPY", date(2026, 9, 16), date(2026, 9, 21))
    assert client.calls == [("history", "SPY")]
    assert len(actions) == 1
    assert actions[0].kind is CorporateActionKind.DIVIDEND
    assert actions[0].ex_date == date(2026, 9, 18)
    assert actions[0].amount == pytest.approx(1.75)


def test_dates_are_exchange_local_not_utc():
    # Tokyo midnight is the previous day in UTC; the bar must keep its local date.
    client = FakeClient()
    rows = [
        ("2026-12-10", 3000.0, 3000.0, 1e6, 0.0, 0.0),
        ("2026-12-11", 3010.0, 3010.0, 1e6, 0, 0),
    ]
    client.histories["7203.T"] = HistoryResult(yahoo_frame(rows, "Asia/Tokyo"), "JPY", "Asia/Tokyo")
    out = provider(client).get_daily_bars(["7203.T"], date(2026, 12, 10), date(2026, 12, 11))
    assert [d.date() for d in out["7203.T"].frame.index] == [date(2026, 12, 10), date(2026, 12, 11)]
    assert out["7203.T"].currency == "JPY"


def test_in_progress_session_bar_is_dropped_until_settled():
    rows = [("2026-12-10", 699.25, 699.25, 1e6, 0, 0), ("2026-12-11", 704.00, 704.00, 1e6, 0, 0)]
    client = FakeClient()
    client.histories["SPY"] = HistoryResult(yahoo_frame(rows), "USD", "America/New_York")
    during = datetime(2026, 12, 11, 20, 0, tzinfo=UTC)  # 15:00 New York
    out = provider(client, clock=during).get_daily_bars(
        ["SPY"], date(2026, 12, 10), date(2026, 12, 11)
    )
    assert out["SPY"].frame.index[-1].date() == date(2026, 12, 10)
    after = datetime(2026, 12, 11, 23, 30, tzinfo=UTC)  # 18:30 New York
    out = provider(client, clock=after).get_daily_bars(
        ["SPY"], date(2026, 12, 10), date(2026, 12, 11)
    )
    assert out["SPY"].frame.index[-1].date() == date(2026, 12, 11)


def test_pence_prices_are_converted_to_pounds():
    rows = [("2026-12-10", 1234.0, 1200.0, 5e6, 3.5, 0.0)]
    client = FakeClient()
    client.histories["VOD.L"] = HistoryResult(
        yahoo_frame(rows, "Europe/London"), "GBp", "Europe/London"
    )
    p = provider(client)
    series = p.get_daily_bars(["VOD.L"], date(2026, 12, 10), date(2026, 12, 10))["VOD.L"]
    assert series.currency == "GBP"
    assert series.frame["close"].iloc[0] == pytest.approx(12.34)
    assert series.frame["adj_close"].iloc[0] == pytest.approx(12.00)
    action = p.get_actions("VOD.L", date(2026, 12, 10), date(2026, 12, 10))[0]
    assert action.amount == pytest.approx(0.035) and action.currency == "GBP"


def test_nan_rows_and_all_nan_frames():
    rows = [
        ("2026-12-08", float("nan"), float("nan"), float("nan"), 0.25, 0.0),
        ("2026-12-09", 50.0, 49.0, float("nan"), 0.0, 0.0),
    ]
    client = FakeClient()
    client.histories["ABC"] = HistoryResult(yahoo_frame(rows), "USD", "America/New_York")
    client.histories["DEAD"] = HistoryResult(
        yahoo_frame([("2026-12-09", float("nan"), float("nan"), 0, 0, 0)]), "USD", None
    )
    p = provider(client)
    out = p.get_daily_bars(["ABC", "DEAD", "NOPE"], date(2026, 12, 8), date(2026, 12, 9))
    assert set(out) == {"ABC"}  # all-NaN and unknown symbols are simply absent
    assert len(out["ABC"].frame) == 1
    assert math.isnan(out["ABC"].frame["volume"].iloc[0])
    # The dividend on the NaN-price row is still an action.
    actions = p.get_actions("ABC", date(2026, 12, 8), date(2026, 12, 9))
    assert [(a.ex_date, a.amount) for a in actions] == [(date(2026, 12, 8), 0.25)]


def test_missing_adj_close_is_flagged_unadjusted():
    frame = yahoo_frame([("2026-12-09", 50.0, 50.0, 1.0, 0, 0)]).drop(columns=["Adj Close"])
    client = FakeClient()
    client.histories["RAW"] = HistoryResult(frame, "USD", "America/New_York")
    out = provider(client).get_daily_bars(["RAW"], date(2026, 12, 9), date(2026, 12, 9))
    assert Flag.UNADJUSTED in out["RAW"].provenance.flags


def test_split_and_capital_gain_actions():
    rows = [
        ("2024-06-07", 1200.0, 1200.0, 1e6, 0.0, 0.0),
        ("2024-06-10", 121.8, 121.8, 1e7, 0.0, 10.0),
        ("2024-12-16", 100.0, 100.0, 1e6, 0.0, 0.0, 0.42),
    ]
    client = FakeClient()
    client.histories["NVDA"] = HistoryResult(yahoo_frame(rows), "USD", "America/New_York")
    actions = provider(client).get_actions("NVDA", date(2024, 6, 1), date(2024, 12, 31))
    assert [(a.kind, a.ex_date, a.ratio, a.amount) for a in actions] == [
        (CorporateActionKind.SPLIT, date(2024, 6, 10), 10.0, None),
        (CorporateActionKind.CAPITAL_GAIN, date(2024, 12, 16), None, 0.42),
    ]


def test_announced_ex_dividend_epoch_is_read_as_utc_date(monkeypatch):
    # 1796601600 is 2026-12-07 00:00 UTC. Converting it in New York or Los
    # Angeles time (what Ticker.calendar does) gives 2026-12-06.
    monkeypatch.setenv("TZ", "America/Los_Angeles")
    time.tzset()
    try:
        assert datetime.fromtimestamp(1796601600).date() == date(2026, 12, 6)
        client = FakeClient()
        client.histories["GOOG"] = HistoryResult(
            yahoo_frame([("2026-09-08", 240.0, 239.0, 1e6, 0.21, 0.0)]), "USD", "America/New_York"
        )
        client.infos["GOOG"] = {
            "quoteType": "EQUITY",
            "currency": "USD",
            "exDividendDate": 1796601600,
            "dividendDate": 1797292800,  # 2026-12-15 00:00 UTC
        }
        friday = datetime(2026, 12, 4, 23, 30, tzinfo=UTC)
        actions = provider(client, clock=friday).get_actions(
            "GOOG", date(2026, 9, 1), date(2026, 12, 31)
        )
    finally:
        monkeypatch.delenv("TZ")
        time.tzset()
    upcoming = actions[-1]
    assert upcoming.ex_date == date(2026, 12, 7)
    assert upcoming.pay_date == date(2026, 12, 15)
    assert upcoming.amount is None
    assert actions[0].ex_date == date(2026, 9, 8)


def test_announced_dividend_not_duplicated_when_already_in_history():
    client = FakeClient()
    client.histories["GOOG"] = HistoryResult(
        yahoo_frame([("2026-12-07", 240.0, 240.0, 1e6, 0.21, 0.0)]), "USD", "America/New_York"
    )
    client.infos["GOOG"] = {"quoteType": "EQUITY", "exDividendDate": 1796601600}
    actions = provider(client).get_actions("GOOG", date(2026, 12, 1), date(2026, 12, 31))
    assert [(a.ex_date, a.amount) for a in actions] == [(date(2026, 12, 7), 0.21)]


# -- errors, retries, rate limits ----------------------------------------------------


def test_rate_limit_stops_the_batch_and_keeps_partial_results():
    client = FakeClient()
    client.histories["SPY"] = HistoryResult(yahoo_frame(SPY_ROWS), "USD", "America/New_York")
    client.histories["GLD"] = HistoryResult(yahoo_frame(SPY_ROWS), "USD", "America/New_York")
    client.errors[("history", "GLD")] = [RateLimited("429", retry_after_s=900)]
    p = provider(client)
    with pytest.raises(RateLimited) as err:
        p.get_daily_bars(["SPY", "GLD", "NVDA"], date(2026, 9, 16), date(2026, 9, 21))
    assert set(err.value.partial) == {"SPY"}
    assert err.value.retry_after_s == 900
    # One attempt for GLD (a 429 is not retried) and nothing for NVDA.
    assert client.calls == [("history", "SPY"), ("history", "GLD")]


def test_one_failing_symbol_does_not_lose_the_rest_of_the_batch():
    client = FakeClient()
    client.histories["SPY"] = HistoryResult(yahoo_frame(SPY_ROWS), "USD", "America/New_York")
    client.histories["GLD"] = HistoryResult(yahoo_frame(SPY_ROWS), "USD", "America/New_York")
    client.errors[("history", "BAD")] = [ProviderError("Unexpected Yahoo response for BAD")]
    with pytest.raises(ProviderError) as err:
        provider(client).get_daily_bars(["SPY", "BAD", "GLD"], date(2026, 9, 16), date(2026, 9, 21))
    assert not isinstance(err.value, RateLimited)
    assert "BAD" in str(err.value)
    # Symbols before and after the failing one are fetched and handed back.
    assert set(err.value.partial) == {"SPY", "GLD"}
    assert ("history", "GLD") in client.calls

    client.infos["A"] = {"quoteType": "EQUITY", "longName": "A"}
    client.infos["C"] = {"quoteType": "EQUITY", "longName": "C"}
    client.errors[("info", "B")] = [YahooTransientError("ConnectError for B")] * 3
    with pytest.raises(ProviderError) as err:
        provider(client).get_security_info(["A", "B", "C"])
    assert set(err.value.partial) == {"A", "C"}


def test_actions_for_a_symbol_yahoo_does_not_know_are_not_covered():
    # "Yahoo has no such symbol" must not read as "no dividends": the service
    # then tries the next provider and labels the result MISSING.
    client = FakeClient()
    with pytest.raises(NotCovered):
        provider(client).get_actions("ZZZZ", date(2026, 1, 1), date(2026, 12, 31))
    # A known symbol with no actions in the window is an empty answer.
    client.histories["NVDA"] = HistoryResult(
        yahoo_frame([("2026-03-02", 120.0, 120.0, 1e6, 0.0, 0.0)]), "USD", "America/New_York"
    )
    assert provider(client).get_actions("NVDA", date(2026, 3, 1), date(2026, 3, 31)) == []
    # A future-only window has no bars even for a known ETF: still an answer.
    client.infos["SPY"] = {"quoteType": "ETF", "longName": "Example S&P 500 ETF"}
    assert provider(client).get_actions("SPY", date(2026, 12, 14), date(2027, 1, 31)) == []
    # A past window without bars: Yahoo's .info decides whether it knows the symbol.
    assert provider(client).get_actions("SPY", date(2026, 12, 5), date(2026, 12, 6)) == []


def test_transient_errors_are_retried_with_backoff():
    client = FakeClient()
    client.histories["SPY"] = HistoryResult(yahoo_frame(SPY_ROWS), "USD", "America/New_York")
    client.errors[("history", "SPY")] = [YahooTransientError("x"), YahooTransientError("y")]
    sleeps = Sleeps()
    out = provider(client, sleeps=sleeps).get_daily_bars(
        ["SPY"], date(2026, 9, 16), date(2026, 9, 21)
    )
    assert "SPY" in out
    assert sleeps.calls == [2.0, 4.0]


def test_transient_errors_give_up_after_retries():
    client = FakeClient()
    client.errors[("info", "SPY")] = [YahooTransientError("ConnectError for SPY")] * 3
    with pytest.raises(ProviderError) as err:
        provider(client).get_security_info(["SPY"])
    assert not isinstance(err.value, RateLimited)
    assert "3 attempts" in str(err.value)
    assert client.calls.count(("info", "SPY")) == 3


def test_unreachable_yahoo_pauses_the_provider_instead_of_retrying_every_symbol():
    # Network down: every request fails with a transport error. After
    # UNREACHABLE_AFTER calls in a row have used up their retries, the provider
    # stops calling Yahoo and says why, as a pause the service honours.
    client = FakeClient()
    client.histories["SPY"] = HistoryResult(yahoo_frame(SPY_ROWS), "USD", "America/New_York")
    symbols = ["SPY", "GLD", "NVDA", "SOXX", "IBKR", "GOOG"]
    for sym in symbols[1:]:
        client.errors[("history", sym)] = [YahooTransientError(f"ConnectError for {sym}")] * 9
        client.errors[("info", sym)] = [YahooTransientError(f"ConnectError for {sym}")] * 9
    sleeps = Sleeps()
    p = provider(client, sleeps=sleeps, lang="zh")
    with pytest.raises(RateLimited) as err:
        p.get_daily_bars(symbols, date(2026, 9, 16), date(2026, 9, 21))
    assert err.value.retry_after_s == UNREACHABLE_PAUSE_S
    assert "无法连接 Yahoo Finance" in str(err.value) and "ConnectError" in str(err.value)
    # What came back before the failures is kept.
    assert set(err.value.partial) == {"SPY"}
    attempts = 1 + YAHOO_ATTEMPTS * UNREACHABLE_AFTER
    assert len(client.calls) == attempts
    # Every other capability now answers at once, without a request.
    for call in (
        lambda: p.get_security_info(["GOOG"]),
        lambda: p.get_holdings("SOXX"),
        lambda: p.list_expiries("NVDA"),
        lambda: p.get_chain("NVDA", date(2026, 12, 18)),
        lambda: p.get_actions("NVDA", date(2026, 1, 1), date(2026, 2, 1)),
        lambda: p.get_rates("USD", ["EUR"], date(2026, 1, 1), date(2026, 2, 1)),
    ):
        with pytest.raises(RateLimited):
            call()
    assert len(client.calls) == attempts
    # After the pause the provider tries again.
    sleeps.now += UNREACHABLE_PAUSE_S + 1
    with pytest.raises(ProviderError):
        p.get_security_info(["GOOG"])
    assert len(client.calls) > attempts


def test_one_unreachable_symbol_between_good_ones_does_not_pause_yahoo():
    client = FakeClient()
    for sym in ("A", "C", "E"):
        client.infos[sym] = {"quoteType": "EQUITY", "longName": sym}
    client.errors[("info", "B")] = [YahooTransientError("ConnectError for B")] * 3
    client.errors[("info", "D")] = [YahooTransientError("ConnectError for D")] * 3
    p = provider(client)
    with pytest.raises(ProviderError) as err:
        p.get_security_info(["A", "B", "C", "D", "E"])
    assert not isinstance(err.value, RateLimited)
    assert set(err.value.partial) == {"A", "C", "E"}
    # Not paused: the next call reaches Yahoo.
    assert set(p.get_security_info(["A"])) == {"A"}


def test_requests_are_paced():
    client = FakeClient()
    client.infos["A"] = {"quoteType": "EQUITY", "longName": "A"}
    client.infos["B"] = {"quoteType": "EQUITY", "longName": "B"}
    sleeps = Sleeps()
    provider(client, sleeps=sleeps, min_interval_s=1.0).get_security_info(["A", "B"])
    assert sleeps.calls == [1.0]


def test_translate_maps_yfinance_errors():
    from yfinance import exceptions as yfe

    assert isinstance(_translate(yfe.YFRateLimitError(), "SPY"), RateLimited)
    missing = yfe.YFPricesMissingError("ZZZZ", "")
    assert isinstance(_translate(missing, "ZZZZ"), NotCovered)
    assert isinstance(_translate(yfe.YFTzMissingError("ZZZZ"), "ZZZZ"), NotCovered)
    no_expiry = ValueError("Expiration `2030-01-01` cannot be found. Available expirations are: []")
    assert isinstance(_translate(no_expiry, "SPY"), NotCovered)
    parse = _translate(KeyError("chart"), "SPY")
    assert type(parse) is ProviderError
    assert isinstance(_translate(ConnectionError("reset"), "SPY"), YahooTransientError)

    class Resp:
        def __init__(self, code):
            self.status_code = code

    class HTTPErr(Exception):
        def __init__(self, code):
            super().__init__(f"HTTP {code}")
            self.response = Resp(code)

    assert isinstance(_translate(HTTPErr(429), "SPY"), RateLimited)
    assert isinstance(_translate(HTTPErr(404), "SPY"), NotCovered)
    assert isinstance(_translate(HTTPErr(503), "SPY"), YahooTransientError)
    assert isinstance(_translate(HTTPErr(401), "SPY"), YahooTransientError)  # crumb refresh


@pytest.fixture
def yf_cache():
    """yfinance's cache folder is process-wide: put it back after the test."""
    from yfinance import cache

    managers = (cache._TzDBManager, cache._CookieDBManager, cache._ISINDBManager)
    before = [m.get_location() for m in managers]
    yield cache
    for manager, location in zip(managers, before, strict=True):
        manager.set_location(location)
    yahoo_module._yfinance_cache_dir = None


def test_real_client_keeps_yfinance_caches_in_the_data_folder(tmp_path, yf_cache):
    # yfinance would otherwise write the held tickers (time-zone cache) and
    # Yahoo cookies to ~/Library/Caches/py-yfinance, readable by other users.
    from portfolio_reviewer.marketdata.yahoo import YFinanceClient

    folder = tmp_path / "home" / "cache" / "yfinance"
    YFinanceClient(cache_dir=folder)
    assert folder.is_dir()
    for created in (folder, folder.parent, folder.parent.parent):
        assert stat.S_IMODE(created.stat().st_mode) == 0o700
    for manager in (yf_cache._TzDBManager, yf_cache._CookieDBManager, yf_cache._ISINDBManager):
        assert manager.get_location() == str(folder)
    yf_cache.get_tz_cache().store("EXMP", "America/New_York")
    assert (folder / "tkr-tz.db").exists()


def test_service_points_yahoo_at_the_data_folder(tmp_path, yf_cache):
    import httpx

    from portfolio_reviewer.config import Config
    from portfolio_reviewer.marketdata.service import MarketData
    from portfolio_reviewer.net import Http
    from portfolio_reviewer.store.db import Store

    config = Config()
    config.marketdata.yahoo_consent = True
    home = tmp_path / "home"
    offline = Http(transport=httpx.MockTransport(lambda request: httpx.Response(500)))
    md = MarketData(Store(home / "pfr.sqlite"), config, offline)
    yahoo = next(p for p in md.providers if p.name == "yahoo")
    assert yahoo.cache_dir == home / "cache" / "yfinance"
    yahoo._get_client()  # builds the real client; no request is made
    assert yf_cache._TzDBManager.get_location() == str(home / "cache" / "yfinance")


def test_real_client_reports_missing_fund_data_as_not_covered(tmp_path, yf_cache):
    # With hide_exceptions off, yfinance re-raises the KeyError from a
    # quoteSummary without fund modules (any stock, e.g. NVDA, checked live).
    from portfolio_reviewer.marketdata.yahoo import YFinanceClient

    class NoFundTicker:
        def __init__(self, symbol):
            self.symbol = symbol

        @property
        def funds_data(self):
            raise KeyError("topHoldings")

    class FakeYf:
        Ticker = NoFundTicker

    client = YFinanceClient(cache_dir=tmp_path / "cache" / "yfinance")
    client._yf = FakeYf
    with pytest.raises(NotCovered):
        client.fund_data("NVDA")
    p = provider(client)
    assert p.get_holdings("NVDA") is None


def test_symbol_spelling():
    assert to_yahoo_symbol("BRK B") == "BRK-B"
    assert to_yahoo_symbol("brk/b") == "BRK-B"
    assert to_yahoo_symbol("VOD.L") == "VOD.L"
    assert to_yahoo_symbol("SPY") == "SPY"


# -- classification ------------------------------------------------------------------


def test_security_info_for_stock_and_funds():
    client = FakeClient()
    client.infos["GOOG"] = {
        "quoteType": "EQUITY",
        "longName": "Alphabet Inc.",
        "sector": "Communication Services",
        "industry": "Internet Content & Information",
        "country": "United States",
        "exchange": "NMS",
        "currency": "USD",
        "trailingAnnualDividendYield": 0.0032,
        "marketCap": 3.2e12,
    }
    client.infos["SPY"] = {
        "quoteType": "ETF",
        "longName": "Example S&P 500 ETF Trust",
        "category": "Large Blend",
        "fundFamily": "Example Family",
        "netExpenseRatio": 0.0945,  # percent
        "yield": 0.0103,
        "currency": "USD",
    }
    client.funds["SPY"] = FundData(
        top_holdings=pd.DataFrame(),
        asset_classes={"stockPosition": 0.9987, "cashPosition": 0.0013, "bondPosition": 0.0},
    )
    client.infos["SGOV"] = {
        "quoteType": "ETF",
        "longName": "iShares 0-3 Month Treasury Bond ETF",
        "category": "Ultrashort Bond",
    }
    client.funds["SGOV"] = FundData(
        top_holdings=pd.DataFrame(), asset_classes={"cashPosition": 0.9750, "bondPosition": 0.0250}
    )
    client.infos["GLD"] = {
        "quoteType": "ETF",
        "longName": "SPDR Gold Shares",
        "category": "Commodities Focused",
    }
    client.errors[("fund_data", "GLD")] = [ProviderError("fund data broke")]
    out = provider(client).get_security_info(["GOOG", "SPY", "SGOV", "GLD", "NOPE"])
    assert set(out) == {"GOOG", "SPY", "SGOV", "GLD"}
    goog = out["GOOG"]
    assert (goog.asset_class, goog.country, goog.taxonomy) == ("equity", "US", "yahoo")
    assert goog.sector == "Communication Services"
    assert goog.dividend_yield == pytest.approx(0.0032)
    spy = out["SPY"]
    assert spy.asset_class == "equity" and spy.is_fund
    assert spy.expense_ratio == pytest.approx(0.000945)
    assert spy.dividend_yield == pytest.approx(0.0103)
    assert spy.taxonomy is None and spy.fund_category == "Large Blend"
    assert out["SGOV"].asset_class == "treasury_bills"
    # GLD's fund data failed; the profile alone still classifies it.
    assert out["GLD"].asset_class == "commodity:gold"
    for info in out.values():
        info.model_dump(mode="json")


def test_security_info_rate_limit_keeps_partial():
    client = FakeClient()
    client.infos["A"] = {"quoteType": "EQUITY", "longName": "A"}
    client.errors[("info", "B")] = [RateLimited("429")]
    with pytest.raises(RateLimited) as err:
        provider(client).get_security_info(["A", "B", "C"])
    assert set(err.value.partial) == {"A"}
    assert ("info", "C") not in client.calls


# -- holdings ------------------------------------------------------------------------


def test_top_holdings_are_partial_with_coverage():
    client = FakeClient()
    top = pd.DataFrame(
        {"Name": ["Alpha Corp", "Beta Inc", None], "Holding Percent": [0.08, 0.06, 0.04]},
        index=pd.Index(["AAA", "BBB", "CCC"], name="Symbol"),
    )
    client.funds["SPY"] = FundData(top_holdings=top)
    snap = provider(client).get_holdings("SPY")
    assert snap is not None
    assert [h.ticker for h in snap.holdings] == ["AAA", "BBB", "CCC"]
    assert snap.holdings[2].name == "CCC"
    assert snap.coverage == pytest.approx(0.18)
    assert snap.provenance.flags == [Flag.PARTIAL]
    assert snap.provenance.as_of is None
    assert snap.as_of == date(2026, 12, 12)
    # Rows without a symbol (bond funds) must not get a made-up ticker such as
    # "NAN", which is a real fund's ticker.
    no_symbol = pd.DataFrame(
        {"Name": ["United States Treasury 4.25%", "Alpha Corp"], "Holding Percent": [0.05, 0.03]},
        index=pd.Index([float("nan"), "AAA"], name="Symbol"),
    )
    client.funds["AGGX"] = FundData(top_holdings=no_symbol)
    bond = provider(client).get_holdings("AGGX")
    assert [h.ticker for h in bond.holdings] == [None, "AAA"]
    assert bond.holdings[0].name == "United States Treasury 4.25%"
    client.funds["GLD"] = FundData(top_holdings=pd.DataFrame(columns=["Name", "Holding Percent"]))
    assert provider(client).get_holdings("GLD") is None
    assert provider(client).get_holdings("NOPE") is None


# -- options -------------------------------------------------------------------------


def test_option_quote_flags():
    assert option_quote_flags(8.40, 8.60, 1200, 0.2150) == []
    assert option_quote_flags(0.0, 0.05, 10, 0.30) == [Flag.UNRELIABLE]  # zero bid
    assert option_quote_flags(1.20, 5.40, 1, 0.50) == [Flag.UNRELIABLE]  # wide market
    assert option_quote_flags(2.00, 1.90, 100, 0.30) == [Flag.UNRELIABLE]  # crossed
    assert option_quote_flags(1.00, 1.10, None, 0.30) == [Flag.UNRELIABLE]  # no OI
    assert option_quote_flags(1.00, 1.10, 0, 0.30) == [Flag.UNRELIABLE]
    assert option_quote_flags(0.05, 0.06, 50, 0.004) == [Flag.UNRELIABLE]  # SGOV-style IV
    assert option_quote_flags(1.00, 1.10, 50, 5.5) == [Flag.UNRELIABLE]
    assert option_quote_flags(1.00, 1.10, 50, None) == [Flag.UNRELIABLE]


def _chain_rows(rows):
    return pd.DataFrame(
        [
            {
                "contractSymbol": sym,
                "lastTradeDate": pd.Timestamp("2026-12-11 20:59:00", tz="UTC"),
                "strike": strike,
                "lastPrice": last,
                "bid": bid,
                "ask": ask,
                "change": 0.0,
                "percentChange": 0.0,
                "volume": vol,
                "openInterest": oi,
                "impliedVolatility": iv,
                "inTheMoney": False,
                "contractSize": "REGULAR",
                "currency": "USD",
            }
            for sym, strike, last, bid, ask, vol, oi, iv in rows
        ]
    )


def test_option_chain_parsing():
    client = FakeClient()
    calls = _chain_rows(
        [
            ("SPY261217C00705000", 705.0, 8.5, 8.40, 8.60, 5000.0, 12000.0, 0.2150),
            ("SPY261217C00900000", 900.0, 0.01, 0.0, 0.01, float("nan"), float("nan"), 0.9),
        ]
    )
    puts = _chain_rows([("SPY261217P00700000", 700.0, 6.0, 5.9, 6.1, 100.0, 800.0, 0.25)])
    client.chains[("SPY", "2026-12-17")] = RawChain(
        calls=calls,
        puts=puts,
        underlying={"regularMarketPrice": 702.40, "regularMarketTime": 1797022800},
    )
    client.expiry_lists["SPY"] = ["2026-12-17", "2026-12-14", "garbage"]
    p = provider(client)
    assert p.list_expiries("SPY") == [date(2026, 12, 14), date(2026, 12, 17)]
    chain = p.get_chain("SPY", date(2026, 12, 17))
    assert chain.underlying_price == pytest.approx(702.40)
    assert chain.provenance.as_of == date(2026, 12, 11)  # 16:00 New York
    assert chain.provenance.flags == []
    by_symbol = {q.contract_symbol: q for q in chain.quotes}
    good = by_symbol["SPY261217C00705000"]
    assert good.right is OptionRight.CALL and good.flags == []
    assert good.mid == pytest.approx(8.50)
    assert good.open_interest == 12000 and good.volume == 5000
    assert good.last_trade == datetime(2026, 12, 11, 20, 59, tzinfo=UTC)
    bad = by_symbol["SPY261217C00900000"]
    assert bad.flags == [Flag.UNRELIABLE]
    assert bad.volume is None and bad.open_interest is None and bad.mid is None
    assert by_symbol["SPY261217P00700000"].right is OptionRight.PUT
    chain.model_dump(mode="json")
    with pytest.raises(NotCovered):
        p.get_chain("SPY", date(2030, 1, 18))


def test_chain_with_only_unreliable_quotes_is_flagged():
    client = FakeClient()
    calls = _chain_rows([("SGOV261218C00100000", 100.0, 0.05, 0.0, 0.1, 1.0, 1.0, 0.004)])
    client.chains[("SGOV", "2026-12-18")] = RawChain(calls=calls, puts=None, underlying={})
    chain = provider(client).get_chain("SGOV", date(2026, 12, 18))
    assert chain.provenance.flags == [Flag.UNRELIABLE]
    assert chain.underlying_price is None and chain.provenance.as_of is None


# -- FX ------------------------------------------------------------------------------


def test_fx_from_currency_pairs():
    client = FakeClient()
    rows = [("2026-12-10", 1.0800, 1.0800, 0, 0, 0), ("2026-12-11", 1.0850, 1.0850, 0, 0, 0)]
    client.histories["EURUSD=X"] = HistoryResult(
        yahoo_frame(rows, "Europe/London"), "USD", "Europe/London"
    )
    rates = provider(client).get_rates(
        "eur", ["USD", "EUR", "XXX"], date(2026, 12, 10), date(2026, 12, 11)
    )
    assert [(r.date, r.base, r.quote, r.rate) for r in rates] == [
        (date(2026, 12, 10), "EUR", "USD", 1.0800),
        (date(2026, 12, 11), "EUR", "USD", 1.0850),
    ]
    assert ("history", "EUREUR=X") not in client.calls


# -- classify.py ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("quote_type", "kwargs", "expected"),
    [
        ("EQUITY", {"sector": "Technology", "industry": "Semiconductors"}, "equity"),
        ("EQUITY", {"sector": "Real Estate", "industry": "REIT - Industrial"}, "real_estate"),
        (
            "ETF",
            {"name": "Example 1-3 Month T-Bill ETF", "category": "Ultrashort Bond"},
            "treasury_bills",
        ),
        ("ETF", {"name": "JPMorgan Ultra-Short Income ETF", "category": "Ultrashort Bond"}, "bond"),
        ("ETF", {"name": "SPDR Gold Shares", "category": "Commodities Focused"}, "commodity:gold"),
        (
            "ETF",
            {"name": "iShares Silver Trust", "category": "Commodities Focused"},
            "commodity:silver",
        ),
        (
            "ETF",
            {"name": "United States Oil Fund", "category": "Commodities Focused"},
            "commodity:oil",
        ),
        (
            "ETF",
            {"name": "Broad Commodity Strategy", "category": "Commodities Broad Basket"},
            "commodity:broad",
        ),
        ("ETF", {"name": "iShares Bitcoin Trust", "category": "Digital Assets"}, "crypto"),
        ("ETF", {"name": "Bitcoin Miners ETF", "category": "Technology"}, "equity"),
        ("ETF", {"name": "Gold Miners ETF", "category": "Equity Precious Metals"}, "equity"),
        ("ETF", {"name": "Vanguard Real Estate", "category": "Real Estate"}, "real_estate"),
        ("ETF", {"name": "Core Aggregate", "category": "Intermediate Core Bond"}, "bond"),
        ("ETF", {"name": "Balanced Fund", "category": "Moderate Allocation"}, "multi_asset"),
        ("ETF", {"name": "Trend Fund", "category": "Systematic Trend"}, "other"),
        ("ETF", {"name": "3x Bull", "category": "Trading--Leveraged Equity"}, "equity"),
        (
            "MUTUALFUND",
            {"name": "Prime Money Market", "category": "Money Market - Taxable"},
            "cash",
        ),
        (
            "ETF",
            {"name": "X", "fund_asset_mix": {"stockPosition": 0.3, "bondPosition": 0.5}},
            "multi_asset",
        ),
        ("ETF", {"name": "X", "fund_asset_mix": {"bondPosition": 0.95}}, "bond"),
        # A NaN share (pandas-derived data) is unknown, not a winner of max().
        (
            "ETF",
            {"name": "X", "fund_asset_mix": {"stockPosition": float("nan"), "bondPosition": 0.95}},
            "bond",
        ),
        ("CRYPTOCURRENCY", {}, "crypto"),
        ("CURRENCY", {}, "cash"),
        ("INDEX", {}, "other"),
        (None, {}, "other"),
    ],
)
def test_classify(quote_type, kwargs, expected):
    assert classify(quote_type, **kwargs) == expected


def test_overrides_and_vocabulary():
    from portfolio_reviewer.marketdata.base import Provenance, SecurityInfo

    prov = Provenance(source="yahoo", fetched_at=SAT_NOON)
    shv = SecurityInfo(symbol="SHV", asset_class="bond", provenance=prov)
    assert BUILTIN_OVERRIDES["SHV"] == "treasury_bills"
    assert apply_overrides(shv).asset_class == "treasury_bills"
    assert apply_overrides(shv, {"shv": "Cash"}).asset_class == "cash"
    assert apply_overrides(shv, use_builtin=False).asset_class == "bond"
    with pytest.raises(ValueError):
        apply_overrides(shv, {"SHV": "stonks"})
    assert is_valid_asset_class("commodity:natural_gas")
    assert not is_valid_asset_class("commodity:")
    assert normalize_asset_class(" Multi Asset ") == "multi_asset"
    assert country_code("United States") == "US" and country_code("us") == "US"
    assert country_code("Atlantis") is None and country_code(None) is None


# -- live ----------------------------------------------------------------------------


@pytest.mark.live
def test_live_yahoo_spy_history_and_info():
    p = YahooProvider(consent=True)
    end = date.today() - timedelta(days=1)
    out = p.get_daily_bars(["SPY"], end - timedelta(days=30), end)
    frame = out["SPY"].frame
    assert len(frame) > 10
    assert (frame["adj_close"] <= frame["close"] + 1e-9).all()
    info = p.get_security_info(["SPY"])["SPY"]
    assert info.quote_type == "ETF" and info.asset_class == "equity"
