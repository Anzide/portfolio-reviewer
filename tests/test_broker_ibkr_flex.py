import gzip
import json
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from portfolio_reviewer.brokers import flex_guard, make_adapter
from portfolio_reviewer.brokers.base import BrokerAdapter, BrokerError
from portfolio_reviewer.brokers.ibkr_flex import (
    FLEX_HOST_POLICY,
    FLEX_SETUP_STEPS,
    FLEX_USER_AGENT,
    MESSAGES,
    FlexClient,
    FlexError,
    FlexGuard,
    IBKRFlexAdapter,
    IBKRFlexFileAdapter,
    flex_account_profile,
    flex_setup_steps,
    last_business_day,
    parse_flex_statement,
    parse_flex_statements,
    settings_fingerprint,
)
from portfolio_reviewer.config import Config
from portfolio_reviewer.models import (
    AccountTraits,
    AssetClass,
    CashTransactionType,
    OptionRight,
    PortfolioSnapshot,
    Side,
)
from portfolio_reviewer.net import Http

FIXTURES = Path(__file__).parent / "fixtures" / "ibkr_flex"
BASIC = (FIXTURES / "activity_basic.xml").read_text("utf-8")
MULTI = (FIXTURES / "activity_multicurrency.xml").read_text("utf-8")
TOKEN = "123456789012345678901234"  # 24 digits, made up
QUERY = "987654"
BASE = "https://flex.test/AccountManagement/FlexWebService"
NOW = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)  # 07:00 New York
PERIOD = (date(2026, 11, 12), date(2026, 12, 11))


def status(code: int, message: str = "msg", state: str = "Fail") -> str:
    return (
        "<FlexStatementResponse timestamp='12 December, 2026 03:39 AM EST'>\n"
        f"<Status>{state}</Status>\n<ErrorCode>{code}</ErrorCode>\n"
        f"<ErrorMessage>{message}</ErrorMessage>\n</FlexStatementResponse>"
    )


SEND_OK = (
    '<FlexStatementResponse timestamp="12 December, 2026 03:39 AM EST">'
    "<Status>Success</Status><ReferenceCode>5550001</ReferenceCode>"
    "<Url>https://gdcdyn.interactivebrokers.com/AccountManagement/FlexWebService/GetStatement</Url>"
    "</FlexStatementResponse>"
)


class Clock:
    def __init__(self, now: datetime = NOW):
        self.now = now
        self.sleeps: list[float] = []

    def __call__(self) -> datetime:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)


class FakeTime:
    """Monotonic clock for net.Http whose sleep advances it, so rate limits cost nothing."""

    def __init__(self):
        self.now = 1000.0

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def fake_http(handler) -> Http:
    fake = FakeTime()
    return Http(transport=httpx.MockTransport(handler), sleep=fake.sleep, clock=fake.clock)


class Server:
    """Answers SendRequest / GetStatement from two queues and records requests."""

    def __init__(self, send: list, get: list | None = None):
        self.send = list(send)
        self.get = list(get or [])
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        queue = self.send if request.url.path.endswith("/SendRequest") else self.get
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, httpx.Response):
            return item
        return httpx.Response(200, text=item, headers={"content-type": "text/xml"})


def make_client(server: Server, clock: Clock, *, token=TOKEN, query=QUERY, guard=None, **kw):
    http = fake_http(server)
    client = FlexClient(
        http, token, query, base_url=BASE, guard=guard or FlexGuard(), sleep=clock.sleep,
        now=clock, **kw,
    )  # fmt: skip
    return client, http


# ---------------------------------------------------------------------------
# Client: request flow
# ---------------------------------------------------------------------------


def test_send_then_poll_until_ready_with_documented_params_and_waits():
    server = Server(
        [SEND_OK], [status(1019, "Statement generation in progress.", "Warn")] * 2 + [BASIC]
    )
    clock = Clock()
    client, _ = make_client(server, clock)
    body = client.fetch_xml(*PERIOD)
    assert body.decode("utf-8") == BASIC
    send, *polls = server.requests
    assert dict(send.url.params) == {
        "t": TOKEN, "q": QUERY, "v": "3", "fd": "20261112", "td": "20261211",
    }  # fmt: skip
    assert all(dict(p.url.params) == {"t": TOKEN, "q": "5550001", "v": "3"} for p in polls)
    assert len(polls) == 3
    assert {r.headers["user-agent"] for r in server.requests} == {FLEX_USER_AGENT}
    assert FLEX_USER_AGENT.startswith("PortfolioReviewer/")
    # 5 s before the first poll, then 5 s and 10 s between polls.
    assert clock.sleeps == [5.0, 5.0, 10.0]


def test_rate_budget_policy_is_registered_for_the_flex_host():
    http = fake_http(lambda r: httpx.Response(500))
    FlexClient(http, TOKEN, QUERY)
    policy = http.policy_for("ndcdyn.interactivebrokers.com")
    assert policy is FLEX_HOST_POLICY
    assert policy.max_per_minute <= 10 and policy.min_interval_s >= 1.0
    assert policy.user_agent == FLEX_USER_AGENT


def test_requests_stay_within_ibkr_rate_budget():
    fake = FakeTime()
    times: list[float] = []

    def handler(request):
        times.append(fake.now)
        if request.url.path.endswith("/SendRequest"):
            return httpx.Response(200, text=SEND_OK)
        return httpx.Response(200, text=status(1019, "in progress", "Warn"))

    http = Http(transport=httpx.MockTransport(handler), sleep=fake.sleep, clock=fake.clock)
    client = FlexClient(http, TOKEN, QUERY, base_url=BASE, sleep=lambda s: None, now=Clock(),
                        max_polls=10)  # fmt: skip
    with pytest.raises(FlexError):
        client.fetch_xml(*PERIOD)
    assert len(times) == 11
    gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
    assert min(gaps) >= 1.0  # at most one request per second
    for i in range(len(times)):
        in_window = [t for t in times if times[i] <= t < times[i] + 60.0]
        assert len(in_window) <= 8  # under IBKR's 10 per minute


def test_throttle_on_send_waits_a_minute_then_continues():
    server = Server([status(1018, "Too many requests"), SEND_OK], [BASIC])
    clock = Clock()
    client, _ = make_client(server, clock)
    client.fetch_xml(*PERIOD)
    assert clock.sleeps[0] == 60.0
    assert len(server.requests) == 3


def test_transient_send_errors_are_retried_a_bounded_number_of_times():
    server = Server([status(1001, "Statement could not be generated")])
    clock = Clock()
    client, _ = make_client(server, clock, max_send_attempts=3)
    with pytest.raises(FlexError) as err:
        client.fetch_xml(*PERIOD)
    assert err.value.code == 1001 and err.value.retryable and err.value.key == "transient"
    assert len(server.requests) == 3
    assert clock.sleeps == [30.0, 60.0]
    assert client.guard_state() is None  # transient errors do not block


def test_poll_gives_up_after_max_polls():
    server = Server([SEND_OK], [status(1019, "in progress", "Warn")])
    clock = Clock()
    client, _ = make_client(server, clock, max_polls=4)
    with pytest.raises(FlexError) as err:
        client.fetch_xml(*PERIOD)
    assert err.value.key == "poll_timeout" and err.value.retryable
    assert len(server.requests) == 1 + 4
    assert clock.sleeps == [5.0, 5.0, 10.0, 15.0]


def test_throttle_during_poll_waits_sixty_seconds():
    server = Server([SEND_OK], [status(1018, "Too many"), BASIC])
    clock = Clock()
    client, _ = make_client(server, clock)
    client.fetch_xml(*PERIOD)
    assert clock.sleeps == [5.0, 60.0]


@pytest.mark.parametrize("code", [1004, 1005, 1006, 1007, 1008])
def test_data_not_ready_is_retryable_and_not_blocked(code):
    server = Server([SEND_OK], [status(code, "not ready")])
    client, _ = make_client(server, Clock())
    with pytest.raises(FlexError) as err:
        client.fetch_xml(*PERIOD)
    assert err.value.key == "not_ready" and err.value.retryable and err.value.code == code
    assert len(server.requests) == 2  # stops at once: no polling through 1004-1008
    assert client.guard_state() is None


def test_1003_for_recent_end_is_not_ready_but_for_old_range_is_unavailable():
    server = Server([SEND_OK], [status(1003, "Statement is not available.")])
    client, _ = make_client(server, Clock())
    with pytest.raises(FlexError) as err:
        client.fetch_xml(*PERIOD)
    assert err.value.key == "not_ready" and err.value.retryable

    server = Server([SEND_OK], [status(1003, "Statement is not available.")])
    client, _ = make_client(server, Clock())
    with pytest.raises(FlexError) as err:
        client.fetch_xml(date(2025, 1, 1), date(2025, 1, 31))
    assert err.value.key == "unavailable" and not err.value.retryable
    assert "2025-01-01" in err.value.user_message


# ---------------------------------------------------------------------------
# Client: configuration errors and the lockout guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("code", [1010, 1011, 1012, 1013, 1014, 1015, 1016, 1020])
def test_config_errors_stop_immediately_and_block_until_settings_change(code):
    server = Server([status(code, "Token is invalid.")])
    clock = Clock()
    guard = FlexGuard()
    client, _ = make_client(server, clock, guard=guard)
    with pytest.raises(FlexError) as err:
        client.fetch_xml(*PERIOD)
    e = err.value
    assert e.code == code and not e.retryable
    assert len(server.requests) == 1 and clock.sleeps == []  # never retried
    assert e.messages["en"] and e.messages["zh"] and e.messages["en"] != e.messages["zh"]
    assert TOKEN not in e.user_message and TOKEN not in e.detail and TOKEN not in str(e)

    # A second attempt with the same settings does not reach IBKR at all.
    with pytest.raises(FlexError) as again:
        client.fetch_xml(*PERIOD)
    assert again.value.key == "blocked" and again.value.code == code
    assert len(server.requests) == 1
    # A day later it is still blocked: only a settings change lifts it.
    clock.now += timedelta(days=1)
    with pytest.raises(FlexError):
        client.fetch_xml(*PERIOD)
    assert len(server.requests) == 1

    # New token -> one new attempt is allowed.
    server2 = Server([SEND_OK], [BASIC])
    client2, _ = make_client(server2, clock, token="999999999999999999999999", guard=guard)
    client2.fetch_xml(*PERIOD)
    assert len(server2.requests) == 2


def test_expired_token_message_says_what_to_do_in_the_portal():
    server = Server([status(1012, "Token has expired.")])
    client, _ = make_client(server, Clock())
    with pytest.raises(FlexError) as err:
        client.fetch_xml(*PERIOD)
    assert "Generate A New Token" in err.value.messages["en"]
    assert "Generate A New Token" in err.value.messages["zh"]


def test_lockout_1025_blocks_every_token_for_hours():
    server = Server([status(1025, "Too many failed attempts. Please review your configuration.")])
    clock = Clock()
    guard = FlexGuard()
    client, _ = make_client(server, clock, guard=guard)
    with pytest.raises(FlexError) as err:
        client.fetch_xml(*PERIOD)
    assert err.value.code == 1025 and not err.value.retryable
    assert "2026-12-12 18:00 UTC" in err.value.user_message  # NOW + 6 h

    other, _ = make_client(Server([SEND_OK], [BASIC]), clock, token="1" * 24, guard=guard)
    clock.now += timedelta(hours=5)
    with pytest.raises(FlexError) as blocked:
        other.fetch_xml(*PERIOD)
    assert blocked.value.key == "blocked_lockout"
    # clear() (the user fixed the settings) keeps the IP-wide pause.
    guard.clear()
    with pytest.raises(FlexError):
        other.fetch_xml(*PERIOD)
    clock.now += timedelta(hours=1, minutes=1)
    assert other.fetch_xml(*PERIOD).decode() == BASIC
    assert guard.load().lockout_until is None


def test_reference_code_error_and_unknown_codes_pause_for_an_hour():
    for code, key in [(1017, "code_1017"), (1999, "code_unknown")]:
        server = Server([SEND_OK], [status(code, "Something")])
        clock = Clock()
        client, _ = make_client(server, clock)
        with pytest.raises(FlexError) as err:
            client.fetch_xml(*PERIOD)
        assert err.value.key == key and not err.value.retryable
        assert len(server.requests) == 2
        with pytest.raises(FlexError) as blocked:
            client.fetch_xml(*PERIOD)
        assert blocked.value.key == "blocked"
        clock.now += timedelta(hours=1)
        server.send, server.get = [SEND_OK], [BASIC]
        client.fetch_xml(*PERIOD)


def test_guard_persists_without_secrets_and_survives_a_damaged_file(tmp_path):
    path = tmp_path / "home" / "guard.json"
    FlexGuard(path).record(1015, settings_fingerprint(TOKEN, QUERY), NOW, "Token is invalid.")
    assert (path.stat().st_mode & 0o777) == 0o600
    assert TOKEN not in path.read_text()
    state = FlexGuard(path).active_block(settings_fingerprint(TOKEN, QUERY), NOW)
    assert state is not None and state.blocked_code == 1015
    assert FlexGuard(path).active_block(settings_fingerprint("2" * 24, QUERY), NOW) is None
    # The superseded block was dropped from the file.
    assert FlexGuard(path).load().blocked_code is None

    path.write_text("{not json")
    assert FlexGuard(path).load().blocked_code is None


def test_setup_page_guard_shares_the_file_with_make_adapter(tmp_path):
    config = Config()
    config.broker.kind = "ibkr_flex"
    config.broker.ibkr_flex.token = TOKEN
    config.broker.ibkr_flex.query_id = QUERY
    server = Server([status(1015, "Token is invalid.")])
    http = fake_http(server)
    adapter = make_adapter(config, http, home=tmp_path, base_url=BASE)
    assert isinstance(adapter, IBKRFlexAdapter) and isinstance(adapter, BrokerAdapter)
    with pytest.raises(BrokerError):
        adapter.fetch()
    assert flex_guard(tmp_path).load().blocked_code == 1015
    flex_guard(tmp_path).clear()
    assert flex_guard(tmp_path).load().blocked_code is None


# ---------------------------------------------------------------------------
# Client: local validation and odd answers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("token", "query", "key"),
    [
        ("", QUERY, "no_token"),
        ("12345", QUERY, "bad_token"),
        ("1234567890123456789012ab", QUERY, "bad_token"),
        (TOKEN, "", "no_query"),
        (TOKEN, "Q-42", "bad_query"),
    ],
)
def test_bad_settings_are_refused_before_any_request(token, query, key):
    server = Server([SEND_OK])
    client, _ = make_client(server, Clock(), token=token, query=query)
    with pytest.raises(FlexError) as err:
        client.fetch_xml(*PERIOD)
    assert err.value.key == key and server.requests == []


@pytest.mark.parametrize(
    ("start", "end", "reason"),
    [
        (date(2025, 12, 1), date(2026, 12, 11), "365 days"),
        (date(2026, 12, 11), date(2026, 12, 1), "start is after the end"),
        (date(2026, 12, 1), date(2026, 12, 13), "future"),
    ],
)
def test_bad_ranges_are_refused_before_any_request(start, end, reason):
    server = Server([SEND_OK])
    client, _ = make_client(server, Clock())
    with pytest.raises(FlexError) as err:
        client.fetch_xml(start, end)
    assert err.value.key == "bad_range" and reason in err.value.messages["en"]
    assert "无法请求" in err.value.messages["zh"]
    assert server.requests == []


def test_range_of_exactly_365_days_is_allowed():
    server = Server([SEND_OK], [BASIC])
    client, _ = make_client(server, Clock())
    client.fetch_xml(date(2025, 12, 12), date(2026, 12, 11))


def test_csv_answer_is_explained_as_a_format_setting():
    csv_body = (FIXTURES / "activity_csv_format.txt").read_text()
    client, _ = make_client(Server([SEND_OK], [csv_body]), Clock())
    with pytest.raises(FlexError) as err:
        client.fetch_xml(*PERIOD)
    assert err.value.key == "not_xml_csv" and "Format to XML" in err.value.user_message


def test_html_and_http_403_answers():
    page = httpx.Response(200, text="<html><body>Maintenance</body></html>")
    client, _ = make_client(Server([page]), Clock())
    with pytest.raises(FlexError) as err:
        client.fetch_xml(*PERIOD)
    assert err.value.key == "html"

    denied = httpx.Response(403, text="Error 403 - Access Denied")
    client, _ = make_client(Server([denied]), Clock())
    with pytest.raises(FlexError) as err:
        client.fetch_xml(*PERIOD)
    assert err.value.key == "http_403"
    assert TOKEN not in err.value.detail and TOKEN not in err.value.user_message


def test_server_errors_become_retryable_broker_errors_without_the_token():
    client, _ = make_client(Server([httpx.Response(503)]), Clock())
    with pytest.raises(FlexError) as err:
        client.fetch_xml(*PERIOD)
    assert err.value.key == "http_error" and err.value.retryable
    assert TOKEN not in err.value.user_message and TOKEN not in err.value.detail


def test_old_version_two_answer_is_reported():
    old = (
        "<FlexStatementResponse timestamp='12 December, 2026 03:41 AM EST'>"
        "<code>Invalid request or unable to validate request.</code>"
        "<url>https://gdcdyn.interactivebrokers.com/x</url></FlexStatementResponse>"
    )
    client, _ = make_client(Server([old]), Clock())
    with pytest.raises(FlexError) as err:
        client.fetch_xml(*PERIOD)
    assert err.value.key == "old_format"
    assert "Invalid request" in err.value.user_message


def test_lower_case_url_element_in_success_answer_is_fine():
    send_ok = SEND_OK.replace("<Url>", "<url>").replace("</Url>", "</url>")
    client, _ = make_client(Server([send_ok], [BASIC]), Clock())
    assert client.fetch_xml(*PERIOD).decode() == BASIC


# ---------------------------------------------------------------------------
# Adapters
# ---------------------------------------------------------------------------


def test_last_business_day():
    assert last_business_day(date(2026, 12, 14)) == date(2026, 12, 11)  # Monday -> Friday
    assert last_business_day(date(2026, 12, 12)) == date(2026, 12, 11)  # Saturday -> Friday
    assert last_business_day(date(2026, 12, 10)) == date(2026, 12, 9)


def test_web_adapter_requests_the_last_business_day_window_and_archives_raw_xml(tmp_path):
    server = Server([SEND_OK], [BASIC])
    clock = Clock(datetime(2026, 12, 14, 12, 0, tzinfo=UTC))
    client, _ = make_client(server, clock)
    adapter = IBKRFlexAdapter(
        client, archive_dir=tmp_path / "raw", today=lambda: date(2026, 12, 14)
    )
    statement = adapter.fetch()
    assert dict(server.requests[0].url.params)["fd"] == "20261112"
    assert dict(server.requests[0].url.params)["td"] == "20261211"
    assert statement.snapshot.source == "ibkr_flex"
    assert statement.warnings == []
    assert adapter.last_archive is not None
    assert gzip.decompress(adapter.last_archive.read_bytes()).decode() == BASIC
    assert (adapter.last_archive.stat().st_mode & 0o777) == 0o600


def test_web_adapter_warns_when_ibkr_returns_another_period():
    server = Server([SEND_OK], [BASIC])
    client, _ = make_client(server, Clock(datetime(2026, 12, 16, 12, 0, tzinfo=UTC)))
    adapter = IBKRFlexAdapter(client, lookback_days=1, today=lambda: date(2026, 12, 16))
    statement = adapter.fetch()
    assert any("instead of the requested 2026-12-15 to 2026-12-15" in w for w in statement.warnings)


def test_file_adapter(tmp_path):
    adapter = IBKRFlexFileAdapter(FIXTURES / "activity_basic.xml")
    statement = adapter.fetch()
    assert statement.snapshot.source == "ibkr_flex_file"
    assert statement.snapshot.net_liquidation == pytest.approx(72810.54)
    with pytest.raises(FlexError) as err:
        IBKRFlexFileAdapter(tmp_path / "missing.xml", lang="zh").fetch()
    assert err.value.key == "file_missing" and "无法读取" in err.value.user_message


def test_make_adapter_none_kind_names_every_source_and_the_setup_page():
    with pytest.raises(BrokerError) as err:
        make_adapter(Config(), fake_http(lambda r: httpx.Response(500)))
    en = err.value.message_in("en")
    assert en.startswith("No broker is set up.") and en == err.value.user_message
    for needle in ("Setup page", "Flex Web Service", "Flex XML file", "CSV files",
                   "pfr import-flex-xml", "pfr import-csv"):  # fmt: skip
        assert needle in en, needle
    assert "Settings > Broker" not in en
    zh = err.value.message_in("zh")
    for needle in ("设置向导", "Flex XML", "CSV", "pfr import-flex-xml", "pfr import-csv"):
        assert needle in zh, needle
    config = Config()
    config.general.language = "zh"
    with pytest.raises(BrokerError) as err:
        make_adapter(config, fake_http(lambda r: httpx.Response(500)))
    assert err.value.user_message == zh


def test_web_page_in_an_uploaded_file_is_not_blamed_on_ibkr(tmp_path):
    page = "<!DOCTYPE html><html><body>Sign in</body></html>"
    with pytest.raises(FlexError) as err:
        parse_flex_statement(page, source="ibkr_flex_file")
    assert err.value.key == "html_file"
    en = err.value.message_in("en")
    assert "web page, not a Flex XML statement" in en and "Format XML" in en
    assert "try again later" not in en and "IBKR returned" not in en
    assert "网页" in err.value.message_in("zh") and "稍后再试" not in err.value.message_in("zh")
    saved = tmp_path / "statement.xml"
    saved.write_text(page)
    with pytest.raises(FlexError) as err:
        IBKRFlexFileAdapter(saved).fetch()
    assert err.value.key == "html_file"
    # The same page from the Flex Web Service still reads as an IBKR outage.
    with pytest.raises(FlexError) as err:
        parse_flex_statement(page)
    assert err.value.key == "html"


@pytest.mark.parametrize(
    ("info", "expected"),
    [
        (
            {"accountType": "Individual", "customerType": "Individual",
             "accountCapabilities": "Margin", "ibEntity": "IBLLC-US"},
            {"capability": "margin", "is_ira": False, "ib_entity": "IBLLC-US",
             "customer_type": "Individual"},
        ),
        (
            {"accountType": "Individual", "customerType": "IRA Roth New",
             "accountCapabilities": "Cash", "ibEntity": "IBLLC-US"},
            {"capability": "cash", "is_ira": True, "ib_entity": "IBLLC-US",
             "customer_type": "IRA Roth New"},
        ),
        (
            {"accountType": "IRA", "accountCapabilities": "Portfolio Margin"},
            {"capability": "margin", "is_ira": True, "ib_entity": None, "customer_type": None},
        ),
        (
            {"accountCapabilities": "Reg T Margin", "customerType": "Irani Holdings LLC"},
            {"capability": "margin", "is_ira": False, "ib_entity": None,
             "customer_type": "Irani Holdings LLC"},
        ),
        (
            {"accountCapabilities": "Something New", "accountType": " "},
            {"capability": None, "is_ira": None, "ib_entity": None, "customer_type": None},
        ),
        ({}, {"capability": None, "is_ira": None, "ib_entity": None, "customer_type": None}),
    ],
)  # fmt: skip
def test_account_profile_from_account_information(info, expected):
    assert flex_account_profile(info) == expected


# ---------------------------------------------------------------------------
# Parser: the synthetic sample statement (fixtures/ibkr_flex/activity_basic.xml)
# ---------------------------------------------------------------------------


def test_basic_statement_snapshot_numbers():
    st = parse_flex_statement(BASIC)
    snap = st.snapshot
    assert snap.account_id == "U0000000" and snap.as_of == date(2026, 12, 11)
    assert snap.base_currency == "USD"
    assert (st.period_start, st.period_end) == PERIOD
    assert snap.summary.net_liquidation == pytest.approx(72810.54)
    assert snap.summary.cash == pytest.approx(27120.20)
    # GLD 15,200 + GOOG 9,000 + IBKR 864.19 + SGOV 20,100 + SOXX put 510
    assert snap.summary.gross_position_value == pytest.approx(45674.19)
    assert snap.summary.initial_margin is None and snap.summary.maintenance_margin is None
    assert snap.summary.excess_liquidity is None
    assert [p.key for p in snap.positions] == [
        "GLD", "GOOG", "IBKR", "SGOV", "SOXX 270115P00250000",
    ]  # fmt: skip
    assert st.warnings == []


def test_basic_statement_positions_and_instruments():
    snap = parse_flex_statement(BASIC).snapshot
    gld = snap.position("GLD")
    assert gld.instrument.asset_class is AssetClass.ETF
    assert gld.instrument.conid == 51529211 and gld.instrument.isin == "US78463V1070"
    assert gld.quantity == 40 and gld.mark_price == 380 and gld.market_value == 15200
    assert gld.cost_basis_money == pytest.approx(12001.0)
    assert gld.unrealized_pnl == pytest.approx(3199.0)
    goog = snap.position("GOOG")
    assert goog.instrument.asset_class is AssetClass.STOCK
    ibkr = snap.position("IBKR")
    assert ibkr.quantity == pytest.approx(12.3456)  # fractional
    assert ibkr.market_value == pytest.approx(864.19)
    put = snap.position("SOXX 270115P00250000")
    inst = put.instrument
    assert inst.asset_class is AssetClass.OPTION and inst.market_symbol == "SOXX"
    assert (inst.expiry, inst.strike, inst.right) == (date(2027, 1, 15), 250.0, OptionRight.PUT)
    assert inst.multiplier == 100 and put.market_value == pytest.approx(510.0)
    assert put.cost_basis_price == pytest.approx(6.2065)


def test_basic_statement_lots_cash_and_accruals():
    snap = parse_flex_statement(BASIC).snapshot
    ibkr_lots = [lot for lot in snap.lots if lot.instrument_key == "IBKR"]
    assert sorted(lot.quantity for lot in ibkr_lots) == pytest.approx([2.3456, 10.0])
    assert sum(lot.cost_basis_money for lot in ibkr_lots) == pytest.approx(711.32)
    goog_lot = next(lot for lot in snap.lots if lot.instrument_key == "GOOG")
    # 2026-12-03 14:30:11 New York (EST, UTC-5) -> 19:30:11 UTC
    assert goog_lot.open_datetime == datetime(2026, 12, 3, 19, 30, 11, tzinfo=UTC)
    assert len(snap.lots) == 6
    cash = {c.currency: c for c in snap.cash}
    assert cash["USD"].amount == pytest.approx(26957.45)
    assert cash["EUR"].fx_rate_to_base == pytest.approx(1.085)
    assert cash["EUR"].amount_base == pytest.approx(162.75)
    assert sum(c.amount_base for c in snap.cash) == pytest.approx(27120.20)  # = BASE_SUMMARY
    (accrual,) = snap.dividend_accruals
    assert accrual.instrument_key == "GOOG" and accrual.gross_amount == pytest.approx(6.30)
    assert (accrual.ex_date, accrual.pay_date) == (date(2026, 12, 8), date(2026, 12, 15))


def test_basic_statement_trades_are_executions_only():
    trades = parse_flex_statement(BASIC).trades
    assert [t.trade_id for t in trades] == [
        "5100000005",
        "5100000010",
        "5100000006",
        "5100000007",
        "5100000009",
    ]  # fmt: skip  (the closed <Lot> row is not a trade)
    sell = trades[0]
    assert sell.side is Side.SELL and sell.quantity == 50 and sell.price == 290
    assert sell.proceeds == pytest.approx(14500.0) and sell.commission == pytest.approx(-1.0)
    assert sell.realized_pnl == pytest.approx(-1002.0) and sell.is_opening is False
    assert sell.trade_datetime == datetime(2026, 11, 18, 15, 33, 44, tzinfo=UTC)
    expiry = trades[1]
    assert expiry.codes == ["Ep"] and expiry.instrument.key == "SOXX 261120P00230000"
    frac = trades[2]
    assert frac.quantity == pytest.approx(2.3456) and frac.codes == ["FP"]
    assert frac.is_opening is True and frac.side is Side.BUY


def test_basic_statement_cash_transactions():
    txns = parse_flex_statement(BASIC).cash_transactions
    div, interest = txns
    assert div.type is CashTransactionType.DIVIDEND and div.amount == 72.0
    assert div.instrument_key == "SGOV" and div.date == date(2026, 12, 5)
    assert interest.type is CashTransactionType.INTEREST and interest.instrument_key is None


def test_personal_fields_are_never_read():
    st = parse_flex_statement(BASIC)
    dumped = json.dumps(st.model_dump(mode="json"), allow_nan=False)
    for value in ("SAMPLE INVESTOR", "investor@example.com", "Example Street", "1990-01-01"):
        assert value not in dumped


def test_snapshot_carries_the_account_type_from_account_information():
    snap = parse_flex_statement(BASIC).snapshot
    assert snap.account == AccountTraits(
        capability="margin", is_ira=False, ib_entity="IBLLC-US", customer_type="Individual"
    )
    # The traits hold the account type only, never the account number.
    assert "U0000000" not in snap.account.model_dump_json()
    # Stored snapshots are JSON: the traits survive the round trip.
    assert PortfolioSnapshot.model_validate_json(snap.model_dump_json()).account == snap.account


def test_snapshot_account_reports_an_ira_cash_account():
    xml = BASIC.replace('customerType="Individual" accountCapabilities="Margin"',
                        'customerType="IRA Roth New" accountCapabilities="Cash"')  # fmt: skip
    assert xml != BASIC
    account = parse_flex_statement(xml).snapshot.account
    assert account.capability == "cash" and account.is_ira is True
    assert account.customer_type == "IRA Roth New"


def test_snapshot_account_is_none_without_account_information(tmp_path):
    xml = re.sub(r"\s*<AccountInformation [^>]*/>", "", BASIC)
    assert "<AccountInformation" not in xml
    assert parse_flex_statement(xml).snapshot.account is None
    saved = tmp_path / "statement.xml"
    saved.write_text(xml, "utf-8")
    assert IBKRFlexFileAdapter(saved).fetch().snapshot.account is None
    file_snapshot = IBKRFlexFileAdapter(FIXTURES / "activity_basic.xml").fetch().snapshot
    assert file_snapshot.account is not None and file_snapshot.account.capability == "margin"


# ---------------------------------------------------------------------------
# Parser: multi-currency variant
# ---------------------------------------------------------------------------


def test_multicurrency_statement():
    st = parse_flex_statement(MULTI)
    snap = st.snapshot
    assert snap.summary.net_liquidation == pytest.approx(10909.63)  # MTM-mode ChangeInNAV is fine
    sap = snap.position("SAP")
    assert sap.instrument.currency == "EUR" and sap.fx_rate_to_base == pytest.approx(1.10)
    assert sap.market_value == pytest.approx(2000.0)
    assert sap.market_value_base == pytest.approx(2200.0)
    assert sap.instrument.isin == "DE0000000001"  # filled from Financial Instrument Information
    spy = snap.position("SPY")
    assert spy.market_value == pytest.approx(3300.0)  # "3,300.00"
    assert spy.instrument.isin == "US0000000001"  # from securityID / securityIDType=ISIN
    call = snap.position("NVDA 270115C00200000")
    assert call.quantity == -2 and call.market_value == pytest.approx(-700.0)
    assert call.instrument.right is OptionRight.CALL
    assert snap.position("CASH.EUR") is None and len(snap.positions) == 3
    cash = {c.currency: c.amount_base for c in snap.cash}
    assert cash == pytest.approx({"USD": 5000.0, "EUR": 1100.0})
    assert snap.lots == []


def test_multicurrency_trades_dedupe_cancels_time_zones_and_commission_currency():
    st = parse_flex_statement(MULTI)
    trades = {t.trade_id: t for t in st.trades}
    assert set(trades) == {"8000000001", "8000000002", "8000000003"}
    assert trades["8000000001"].trade_datetime == datetime(2026, 12, 10, 15, 30, tzinfo=UTC)
    assert trades["8000000001"].proceeds == pytest.approx(-3300.0)
    assert trades["8000000001"].codes == ["FP", "P"]
    sap = trades["8000000003"]
    # 3.00 USD commission in a EUR trade: -3.00 * 1 / 1.09 EUR
    assert sap.commission == pytest.approx(-3.0 / 1.09)
    assert sap.fx_rate_to_base == pytest.approx(1.09) and sap.currency == "EUR"
    short = trades["8000000002"]
    assert short.side is Side.SELL and short.quantity == 2 and short.is_opening is True
    warnings = "\n".join(st.warnings)
    assert "1 repeated Trade rows" in warnings
    assert "2 canceled trade rows" in warnings
    assert "Include Canceled Trades to No" in warnings


def test_multicurrency_cash_transactions():
    st = parse_flex_statement(MULTI)
    by_id = {x.transaction_id: x for x in st.cash_transactions}
    assert len(st.cash_transactions) == 7  # duplicate and SUMMARY rows dropped
    assert by_id["8000000011"].type is CashTransactionType.DIVIDEND
    assert by_id["8000000011"].currency == "EUR"
    assert by_id["8000000011"].fx_rate_to_base == pytest.approx(1.10)
    assert by_id["8000000012"].type is CashTransactionType.WITHHOLDING_TAX
    assert by_id["8000000012"].amount == pytest.approx(-5.28)
    assert by_id["8000000013"].type is CashTransactionType.PAYMENT_IN_LIEU
    deposit = by_id["8000000014"]
    assert deposit.type is CashTransactionType.DEPOSIT_WITHDRAWAL and deposit.amount == 1000.0
    assert deposit.description == "Deposit"
    assert "JANE" not in json.dumps(st.model_dump(mode="json"))
    assert by_id["8000000015"].type is CashTransactionType.FEE
    assert by_id["8000000016"].type is CashTransactionType.INTEREST
    assert by_id["8000000017"].type is CashTransactionType.OTHER
    # Local (New York) date, not the UTC date: 20:20 EST on Dec 5 is Dec 6 in UTC.
    assert by_id["8000000011"].date == date(2026, 12, 5)


def test_multicurrency_warnings_report_unknowns_and_ibkr_message():
    warnings = parse_flex_statement(MULTI).warnings
    joined = "\n".join(warnings)
    assert "Note from IBKR: Realized P/L figures were recalculated" in joined
    assert "FancyNewSection" in joined
    assert "OpenPosition@brandNewField" in joined
    assert "'Price Adjustments'" in joined
    assert "no lot rows" in joined
    assert "currency rows in Open Positions" in joined


def test_warnings_follow_the_language():
    warnings = parse_flex_statement(MULTI, lang="zh").warnings
    assert any("跳过了本应用不认识的对账单部分" in w for w in warnings)


# ---------------------------------------------------------------------------
# Parser: date/time formats
# ---------------------------------------------------------------------------


def with_attr(xml: str, old: str, new: str, count: int = 1) -> str:
    assert old in xml, old
    return xml.replace(old, new, count)


@pytest.mark.parametrize(
    "generated",
    [
        "2026-12-12;021530",
        "2026-12-12;02:15:30",
        "2026-12-12;02:15:30 EST",
        "20261212;021530 EST",
        "2026-12-12,021530",
        "2026-12-12 02:15:30 EDT",
        "20261212021530",
        "2026-12-12",
    ],
)
def test_accepted_date_time_formats(generated):
    xml = with_attr(BASIC, 'whenGenerated="2026-12-12;021530"', f'whenGenerated="{generated}"')
    assert parse_flex_statement(xml).snapshot.as_of == date(2026, 12, 11)


@pytest.mark.parametrize(
    "value", ["11/12/2026", "12/11/2026", "11/12/26", "12-Nov-26", "2026-13-01"]
)
def test_ambiguous_or_invalid_dates_are_refused_with_the_fix(value):
    xml = with_attr(BASIC, 'fromDate="2026-11-12" toDate', f'fromDate="{value}" toDate')
    with pytest.raises(FlexError) as err:
        parse_flex_statement(xml)
    assert err.value.key == "date_format"
    assert "Date Format to yyyyMMdd" in err.value.messages["en"]
    assert "General Configuration" in err.value.messages["zh"]


def test_time_zone_suffixes_are_converted_to_utc():
    sell = 'dateTime="2026-11-18;103344"'
    for suffix, expected in [
        (" EST", datetime(2026, 11, 18, 15, 33, 44, tzinfo=UTC)),
        (" EDT", datetime(2026, 11, 18, 14, 33, 44, tzinfo=UTC)),
        (" CET", datetime(2026, 11, 18, 9, 33, 44, tzinfo=UTC)),
        (" +0100", datetime(2026, 11, 18, 9, 33, 44, tzinfo=UTC)),
    ]:
        xml = with_attr(BASIC, sell, f'dateTime="2026-11-18;10:33:44{suffix}"')
        trade = parse_flex_statement(xml).trades[0]
        assert trade.trade_datetime == expected, suffix
        assert trade.trade_date == date(2026, 11, 18)


def test_unknown_time_zone_is_taken_as_eastern_with_a_warning():
    xml = with_attr(BASIC, 'dateTime="2026-11-18;103344"', 'dateTime="2026-11-18;10:33:44 XYZT"')
    st = parse_flex_statement(xml)
    assert st.trades[0].trade_datetime == datetime(2026, 11, 18, 15, 33, 44, tzinfo=UTC)
    assert any("XYZT" in w for w in st.warnings)


def test_unreadable_value_in_a_row_is_reported_not_fatal():
    head, tail = BASIC.rsplit('payDate="2026-12-15" quantity="30"', 1)  # the open accrual row
    xml = head + 'payDate="MULTI" quantity="30"' + tail
    gld = 'fifoPnlUnrealized="3199.00" side="Long" levelOfDetail="SUMMARY"'
    xml = with_attr(xml, gld, gld.replace("3199.00", "abc"))
    st = parse_flex_statement(xml)
    assert st.snapshot.dividend_accruals[0].pay_date is None  # MULTI -> empty
    assert st.snapshot.position("GLD").unrealized_pnl is None
    assert any("'abc'" in w and "fifoPnlUnrealized" in w for w in st.warnings)


# ---------------------------------------------------------------------------
# Parser: settings and sections that must be fixed
# ---------------------------------------------------------------------------


def test_non_xml_and_unsafe_documents():
    with pytest.raises(FlexError) as err:
        parse_flex_statement((FIXTURES / "activity_csv_format.txt").read_bytes())
    assert err.value.key == "not_xml_csv"
    with pytest.raises(FlexError) as err:
        parse_flex_statement(BASIC[: len(BASIC) // 2])
    assert err.value.key == "not_xml"
    bomb = (
        '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]>'
        "<FlexQueryResponse>&a;</FlexQueryResponse>"
    )
    with pytest.raises(FlexError) as err:
        parse_flex_statement(bomb)
    assert err.value.key == "unsafe_xml"
    with pytest.raises(FlexError) as err:
        parse_flex_statement("")
    assert err.value.key == "empty"
    with pytest.raises(FlexError) as err:
        parse_flex_statement("<Something/>")
    assert err.value.key == "wrong_root"


def test_error_answer_saved_as_a_file_maps_its_code():
    with pytest.raises(FlexError) as err:
        parse_flex_statement(status(1012, "Token has expired."))
    assert err.value.code == 1012 and "Generate A New Token" in err.value.user_message


def test_trade_confirmation_query_is_refused():
    xml = with_attr(BASIC, 'type="AF"', 'type="TCF"')
    with pytest.raises(FlexError) as err:
        parse_flex_statement(xml)
    assert err.value.key == "tcf" and "Activity Flex Query" in err.value.user_message


def test_missing_type_is_read_as_activity_with_a_warning():
    st = parse_flex_statement(with_attr(BASIC, ' type="AF"', ""))
    assert any("query type" in w for w in st.warnings)


def test_account_alias_is_refused():
    xml = BASIC.replace('accountId="U0000000"', 'accountId="My IRA"')
    with pytest.raises(FlexError) as err:
        parse_flex_statement(xml)
    assert err.value.key == "alias" and "My IRA" in err.value.user_message
    assert "Display Account Alias in Place of Account ID" in err.value.user_message
    xml = with_attr(BASIC, 'acctAlias="" model="" currency="USD" name=',
                    'acctAlias="U0000000" model="" currency="USD" name=')  # fmt: skip
    with pytest.raises(FlexError) as err:
        parse_flex_statement(xml)
    assert err.value.key == "alias"


def _statement_block(xml: str) -> str:
    return re.search(r"    <FlexStatement .*?</FlexStatement>\n", xml, re.S).group(0)


def test_several_accounts():
    block = _statement_block(BASIC)
    second = block.replace('accountId="U0000000"', 'accountId="U0000001"')
    xml = BASIC.replace(block, block + second).replace('count="1"', 'count="2"')
    statements = parse_flex_statements(xml)
    assert [s.snapshot.account_id for s in statements] == ["U0000000", "U0000001"]
    with pytest.raises(FlexError) as err:
        parse_flex_statement(xml)
    assert err.value.key == "multi_account" and "U0000001" in err.value.user_message
    assert parse_flex_statement(xml, account_id="U0000001").snapshot.account_id == "U0000001"
    with pytest.raises(FlexError) as err:
        parse_flex_statement(xml, account_id="U9999999")
    assert err.value.key == "account_not_found"


def test_breakout_by_day_is_refused():
    block = _statement_block(BASIC)
    xml = BASIC.replace(block, block + block)
    with pytest.raises(FlexError) as err:
        parse_flex_statement(xml)
    assert err.value.key == "breakout_by_day" and "Breakout by Day to No" in err.value.user_message


def _drop_section(xml: str, tag: str) -> str:
    out, n = re.subn(rf"\s*<{tag}>.*?</{tag}>", "", xml, flags=re.S)
    assert n == 1, tag
    return out


def test_missing_open_positions_with_holdings_is_refused():
    with pytest.raises(FlexError) as err:
        parse_flex_statement(_drop_section(BASIC, "OpenPositions"))
    assert err.value.key == "missing_positions"
    assert "45,674.19 USD" in err.value.user_message  # 72,810.54 - 27,120.20 - 16.15
    assert "Summary and Lot" in err.value.user_message


def test_missing_nav_sections():
    no_summary = _drop_section(BASIC, "EquitySummaryInBase")
    st = parse_flex_statement(no_summary)
    assert st.snapshot.net_liquidation == pytest.approx(72810.54)  # ChangeInNAV endingValue
    assert any("Change in NAV" in w for w in st.warnings)
    neither = re.sub(r"\s*<ChangeInNAV [^>]*/>", "", no_summary)
    with pytest.raises(FlexError) as err:
        parse_flex_statement(neither)
    assert err.value.key == "missing_nav"


def test_missing_cash_report_and_missing_conversion_rate():
    with pytest.raises(FlexError) as err:
        parse_flex_statement(_drop_section(BASIC, "CashReport"))
    assert err.value.key == "missing_cash" and "Currency Breakout" in err.value.user_message
    with pytest.raises(FlexError) as err:
        parse_flex_statement(_drop_section(BASIC, "ConversionRates"))
    assert err.value.key == "missing_fx" and "EUR" in err.value.user_message


def test_missing_activity_sections_only_warn():
    xml = _drop_section(_drop_section(BASIC, "Trades"), "CashTransactions")
    st = parse_flex_statement(xml)
    assert st.trades == [] and st.cash_transactions == []
    joined = "\n".join(st.warnings)
    assert "no Trades section" in joined and "no Cash Transactions section" in joined


def test_base_summary_only_cash_report():
    xml = re.sub(r'\s*<CashReportCurrency [^>]*levelOfDetail="Currency"[^>]*/>', "", BASIC)
    st = parse_flex_statement(xml)
    assert [(c.currency, c.amount) for c in st.snapshot.cash] == [("USD", pytest.approx(27120.20))]
    assert any("Currency Breakout" in w for w in st.warnings)


def test_lot_rows_only_are_added_up_into_positions():
    xml = re.sub(r'\s*<OpenPosition [^>]*levelOfDetail="SUMMARY"[^>]*/>', "", BASIC)
    st = parse_flex_statement(xml)
    ibkr = st.snapshot.position("IBKR")
    assert ibkr.quantity == pytest.approx(12.3456)
    assert ibkr.market_value == pytest.approx(864.19)
    assert ibkr.cost_basis_money == pytest.approx(711.32)
    assert ibkr.cost_basis_price == pytest.approx(711.32 / 12.3456)
    assert st.snapshot.summary.gross_position_value == pytest.approx(45674.19)
    assert any("lot rows only" in w for w in st.warnings)


def test_missing_holding_shows_up_as_a_nav_mismatch():
    xml = re.sub(r'\s*<OpenPosition [^>]*symbol="GLD"[^>]*/>', "", BASIC)
    st = parse_flex_statement(xml)
    assert st.snapshot.position("GLD") is None
    assert any("differ from IBKR's net asset value" in w and "-15,200.00" in w for w in st.warnings)


def test_short_side_with_positive_quantity_is_read_as_short():
    xml = MULTI.replace('position="-2" markPrice="3.50"', 'position="2" markPrice="3.50"')
    st = parse_flex_statement(xml)
    assert st.snapshot.position("NVDA 270115C00200000").quantity == -2
    assert any("side says Short" in w for w in st.warnings)


def test_unknown_asset_category_becomes_other_with_a_warning():
    xml = BASIC.replace('assetCategory="STK" subCategory="ETF" symbol="GLD"',
                        'assetCategory="NEWCAT" subCategory="ETF" symbol="GLD"')  # fmt: skip
    st = parse_flex_statement(xml)
    gld = next(p for p in st.snapshot.positions if p.instrument.symbol == "GLD")
    assert gld.instrument.asset_class is AssetClass.OTHER and gld.key == "other:GLD"
    assert any("'NEWCAT'" in w for w in st.warnings)


def test_every_message_has_both_languages_and_setup_steps_render():
    for key, text in MESSAGES.items():
        assert set(text) == {"en", "zh"}, key
    assert len(FLEX_SETUP_STEPS) >= 6
    en = flex_setup_steps("en")
    zh = flex_setup_steps("zh")
    assert len(en) == len(zh)
    flat_en = "\n".join(i for _, items in en for i in items)
    for needle in (
        "Format: XML",
        "Summary and Lot",
        "Executions",
        "Leave unticked",
        "Breakout by Day",
    ):
        assert needle in flat_en
    flat_zh = "\n".join(i for _, items in zh for i in items)
    assert "不要勾选" in flat_zh and "Currency Breakout" in flat_zh


def test_setup_notes_name_the_real_button_and_the_real_pauses():
    notes_en = dict(flex_setup_steps("en"))["Good to know"]
    notes_zh = dict(flex_setup_steps("zh"))["注意事项"]
    lockout_en = next(n for n in notes_en if "1025" in n)
    lockout_zh = next(n for n in notes_zh if "1025" in n)
    # There is no Test button; syncing is what contacts IBKR.
    assert "Test" not in lockout_en and "测试" not in lockout_zh
    assert "Sync holdings" in lockout_en and "同步持仓" in lockout_zh
    # The pauses match FlexGuard (docs/SETUP.md 1.6).
    for needle in ("one hour", "six hours", "1017", "clear the block"):
        assert needle in lockout_en, needle
    for needle in ("一小时", "六小时", "1017"):
        assert needle in lockout_zh, needle


# ---------------------------------------------------------------------------
# Parser and client edge cases
# ---------------------------------------------------------------------------


def test_option_without_underlying_symbol_still_gets_the_occ_key():
    xml = BASIC.replace('underlyingSymbol="SOXX"', 'underlyingSymbol=""')
    xml = re.sub(r"<SecuritiesInfo>.*?</SecuritiesInfo>", "<SecuritiesInfo/>", xml, flags=re.S)
    st = parse_flex_statement(xml)
    put = st.snapshot.position("SOXX 270115P00250000")
    assert put is not None and put.instrument.market_symbol == "SOXX"
    assert st.trades[1].instrument.key == "SOXX 261120P00230000"
    assert any("Underlying Symbol" in w for w in st.warnings)


def test_empty_cash_report_with_cash_in_nav_is_refused():
    xml = re.sub(r"<CashReport>.*?</CashReport>", "<CashReport/>", BASIC, flags=re.S)
    with pytest.raises(FlexError) as err:
        parse_flex_statement(xml)
    assert err.value.key == "missing_cash" and "27,120.20 USD" in err.value.user_message


def test_number_too_large_for_a_float_is_reported_not_silently_dropped():
    gld = 'fifoPnlUnrealized="3199.00" side="Long" levelOfDetail="SUMMARY"'
    st = parse_flex_statement(with_attr(BASIC, gld, gld.replace("3199.00", "1e400")))
    assert st.snapshot.position("GLD").unrealized_pnl is None
    assert any("'1e400'" in w for w in st.warnings)


def test_single_letter_zulu_suffix_is_utc():
    xml = with_attr(BASIC, 'dateTime="2026-11-18;103344"', 'dateTime="2026-11-18;10:33:44 Z"')
    st = parse_flex_statement(xml)
    assert st.trades[0].trade_datetime == datetime(2026, 11, 18, 10, 33, 44, tzinfo=UTC)
    assert st.warnings == []


def test_mark_to_market_change_in_nav_mode_is_reported():
    warnings = parse_flex_statement(MULTI).warnings
    assert any("Mark-to-Market" in w and "Realized & Unrealized" in w for w in warnings)
    assert not any("Mark-to-Market" in w for w in parse_flex_statement(BASIC).warnings)


def test_trade_correction_and_trade_time_only():
    xml = with_attr(BASIC, 'transactionType="ExchTrade" exchange="NASDAQ" quantity="-50"',
                    'transactionType="TradeCorrect" exchange="NASDAQ" quantity="-50"')  # fmt: skip
    xml = with_attr(xml, 'dateTime="2026-11-18;103344"', 'tradeTime="103344"')
    st = parse_flex_statement(xml)
    assert st.trades[0].trade_id == "5100000005"
    assert st.trades[0].trade_datetime == datetime(2026, 11, 18, 15, 33, 44, tzinfo=UTC)
    assert any("1 trade corrections (TradeCorrect)" in w for w in st.warnings)


def test_archive_failure_is_a_broker_error(tmp_path):
    blocker = tmp_path / "raw"
    blocker.write_text("a file where the archive folder should be")
    server = Server([SEND_OK], [BASIC])
    client, _ = make_client(server, Clock(datetime(2026, 12, 14, 12, 0, tzinfo=UTC)))
    adapter = IBKRFlexAdapter(client, archive_dir=blocker / "ibkr_flex",
                              today=lambda: date(2026, 12, 14))  # fmt: skip
    with pytest.raises(BrokerError) as err:
        adapter.fetch()
    assert isinstance(err.value, FlexError) and err.value.key == "archive_failed"
    assert err.value.messages["zh"] and TOKEN not in err.value.user_message


@pytest.mark.parametrize(
    "body", [b"%PDF-1.7\n%\xe2\xe3", b"PK\x03\x04\x14\x00", gzip.compress(BASIC.encode())]
)
def test_binary_files_are_not_called_csv(body):
    with pytest.raises(FlexError) as err:
        parse_flex_statement(body)
    assert err.value.key == "not_statement_file"
    assert "Format XML" in err.value.messages["en"] and err.value.messages["zh"]


def test_blocked_message_names_the_actions_that_really_lift_the_block():
    server = Server([status(1014, "Query is invalid.")])
    client, _ = make_client(server, Clock())
    with pytest.raises(FlexError):
        client.fetch_xml(*PERIOD)
    with pytest.raises(FlexError) as err:
        client.fetch_xml(*PERIOD)
    en = err.value.messages["en"]
    assert "Retry" in en and "save the broker settings again" not in en
    assert "重试" in err.value.messages["zh"]
