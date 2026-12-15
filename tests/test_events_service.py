"""Event service: source gating, merge rules, option expiries and queries. All
sources here are fakes returning hand-written events (made-up issuers, 2031)."""

from datetime import UTC, date, datetime, timedelta

import httpx
import pytest

from portfolio_reviewer.config import Config
from portfolio_reviewer.events import (
    SOURCE_CATALOGUE,
    default_sources,
    source_status,
    source_switched_on,
    switched_off_sources,
)
from portfolio_reviewer.events.base import EventQuery, SourceError
from portfolio_reviewer.events.earnings import YahooError
from portfolio_reviewer.events.models import DateStatus, Event, EventSeverity, EventType
from portfolio_reviewer.events.news import news_dedupe_key
from portfolio_reviewer.events.service import (
    EventService,
    RefreshReport,
    SourceRunStatus,
    earnings_rank,
    is_material_change,
    merge_earnings,
    option_expiry_events,
    visible_event,
    visible_view,
    without_sources,
)
from portfolio_reviewer.marketdata.base import Provenance, SecurityInfo
from portfolio_reviewer.models import (
    AccountSummary,
    AssetClass,
    Instrument,
    OptionRight,
    PortfolioSnapshot,
    Position,
)
from portfolio_reviewer.net import Http
from portfolio_reviewer.store.db import Store

TODAY = date(2031, 3, 14)
T0 = datetime(2031, 3, 14, 12, tzinfo=UTC)


class Clock:
    def __init__(self, now: datetime = T0):
        self.now = now

    def __call__(self) -> datetime:
        return self.now


class FakeSource:
    def __init__(self, name, events=(), *, consent=False, key=None, error=None, notes=()):
        self.name = name
        self.requires_consent = consent
        self.requires_key = key
        self.events = list(events)
        self.error = error
        self.calls: list[EventQuery] = []
        self.last_notes = list(notes)
        self.last_partial = bool(notes)

    def fetch(self, query: EventQuery):
        self.calls.append(query)
        if self.error is not None:
            raise self.error
        return list(self.events)


def ev(key: str, source: str = "src_a", **fields) -> Event:
    fields.setdefault("type", EventType.SEC_FILING)
    fields.setdefault("date", date(2031, 3, 12))
    fields.setdefault("title", f"title {key}")
    fields.setdefault("date_status", DateStatus.OCCURRED)
    return Event.build(dedupe_key=key, source=source, **fields)


def earn(source: str, status: DateStatus, day: date, **fields) -> Event:
    return ev(
        "earn:0000000001:2031-03",
        source,
        type=EventType.EARNINGS,
        symbol="EXBR",
        cik="0000000001",
        date=day,
        date_status=status,
        severity=fields.pop("severity", EventSeverity.MEDIUM),
        **fields,
    )


def sec_info(symbol: str, cik: str | None = None) -> SecurityInfo:
    return SecurityInfo(
        symbol=symbol,
        quote_type="EQUITY",
        cik=cik,
        provenance=Provenance(source="test", fetched_at=T0),
    )


def position(inst: Instrument, qty: float, price: float = 10.0) -> Position:
    mv = qty * price * inst.multiplier
    return Position(
        instrument=inst, quantity=qty, mark_price=price, market_value=mv, market_value_base=mv
    )


def snapshot(*positions: Position) -> PortfolioSnapshot:
    return PortfolioSnapshot(
        account_id="U0000000",
        as_of=TODAY,
        source="csv",
        positions=list(positions),
        summary=AccountSummary(net_liquidation=100_000.0, cash=10_000.0),
    )


STOCKS = snapshot(
    position(Instrument(symbol="GOOG", asset_class=AssetClass.STOCK), 10),
    position(Instrument(symbol="GOOGL", asset_class=AssetClass.STOCK), 5),
    position(Instrument(symbol="EXBR", asset_class=AssetClass.STOCK), 20),
)
INFO = {
    "GOOG": sec_info("GOOG", "1652044"),
    "GOOGL": sec_info("GOOGL", "0001652044"),
    "EXBR": sec_info("EXBR", "0000000001"),
}


def service(sources, config: Config | None = None, clock: Clock | None = None, **kw):
    config = config or Config()
    config.general.contact_email = config.general.contact_email or "dev@example.com"
    return EventService(Store(":memory:"), config, Http(), sources, clock=clock or Clock(), **kw)


# -- gating and failure isolation ------------------------------------------------------


def test_refresh_gates_sources_and_isolates_failures():
    config = Config()
    config.general.contact_email = ""
    config.marketdata.api_keys = {"finnhub": "", "alphavantage": "abc123secret"}
    ok = FakeSource("src_ok", [ev("sec:1")], notes=["one series missing"])
    consent = FakeSource("news_google_rss", [ev("news:1")], consent=True)
    keyed = FakeSource("news_finnhub", key="finnhub")
    contact = FakeSource("sec_edgar")
    broken = FakeSource("src_broken", error=SourceError("Provider X could not be read: HTTP 503"))
    buggy = FakeSource("src_bug", error=RuntimeError("boom: key abc123secret refused"))
    off = FakeSource("src_off", [ev("sec:2")])
    svc = EventService(
        Store(":memory:"),
        config,
        Http(),
        [ok, consent, keyed, contact, broken, buggy, off],
        disabled={"src_off"},
        clock=Clock(),
    )
    report = svc.refresh(STOCKS, INFO, TODAY)
    status = {s.name: s.status for s in report.sources}
    assert status == {
        "src_ok": SourceRunStatus.PARTIAL,
        "news_google_rss": SourceRunStatus.NEEDS_CONSENT,
        "news_finnhub": SourceRunStatus.NEEDS_KEY,
        "sec_edgar": SourceRunStatus.NEEDS_CONTACT,
        "src_broken": SourceRunStatus.ERROR,
        "src_bug": SourceRunStatus.ERROR,
        "src_off": SourceRunStatus.DISABLED,
        "option_expiry": SourceRunStatus.OK,
    }
    assert not consent.calls and not keyed.calls and not contact.calls and not off.calls
    assert report.source("src_ok").new_events == 1
    assert report.source("src_ok").notes == ["one series missing"]
    assert report.source("src_broken").detail == "Provider X could not be read: HTTP 503"
    assert "abc123secret" not in report.source("src_bug").detail
    assert "RuntimeError" in report.source("src_bug").detail
    assert report.failed == ["src_broken", "src_bug"]
    assert report.new_events == 1
    assert report.symbols == ["EXBR", "GOOG", "GOOGL"]
    states = {s.name: s for s in report.states()}
    assert states["src_ok"].ok and states["src_ok"].detail == "one series missing"
    assert not states["news_finnhub"].ok
    assert states["news_finnhub"].detail == "Not run: needs your own API key (finnhub) in Settings"
    consent_detail = states["news_google_rss"].detail
    assert "terms do not permit automated collection" in consent_detail
    assert "restrict" not in consent_detail
    # The query covers the configured window around today.
    q = ok.calls[0]
    assert (q.start, q.end, q.today) == (date(2031, 3, 7), date(2031, 3, 28), TODAY)
    assert set(q.info) == {"GOOG", "GOOGL", "EXBR"}
    # The report survives in the store.
    assert svc.last_report() == report


def test_consent_lets_gated_sources_run():
    config = Config()
    config.marketdata.yahoo_consent = True
    gated = FakeSource("earnings_yahoo", consent=True)
    service([gated], config).refresh(STOCKS, INFO, TODAY)
    assert len(gated.calls) == 1


# -- revisions -------------------------------------------------------------------------------


def test_first_seen_kept_and_revision_only_on_material_change():
    clock = Clock()
    source = FakeSource("src_a", [ev("sec:1", severity=EventSeverity.LOW)])
    svc = service([source], clock=clock)
    svc.refresh(None, None, TODAY)
    stored = svc.store.get_event(Event.id_for("sec:1"))
    assert (stored.first_seen_at, stored.updated_at, stored.revision) == (T0, T0, 1)

    clock.now = T0 + timedelta(hours=1)
    report = svc.refresh(None, None, TODAY)
    assert report.source("src_a").new_events == 0 and report.source("src_a").updated_events == 0
    assert svc.store.get_event(Event.id_for("sec:1")).updated_at == T0

    # A new title (e.g. the language changed) is written but is not material.
    source.events = [ev("sec:1", severity=EventSeverity.LOW, title="neuer Titel")]
    clock.now = T0 + timedelta(hours=2)
    report = svc.refresh(None, None, TODAY)
    assert report.source("src_a").refreshed_events == 1
    stored = svc.store.get_event(Event.id_for("sec:1"))
    assert stored.title == "neuer Titel" and stored.revision == 1 and stored.updated_at == T0

    # A severity change is material.
    source.events = [ev("sec:1", severity=EventSeverity.HIGH)]
    clock.now = T0 + timedelta(hours=3)
    report = svc.refresh(None, None, TODAY)
    assert report.source("src_a").updated_events == 1
    stored = svc.store.get_event(Event.id_for("sec:1"))
    assert stored.revision == 2
    assert stored.first_seen_at == T0 and stored.updated_at == T0 + timedelta(hours=3)


def test_material_change_rules():
    base = ev(
        "stress:X:2031-03-12",
        type=EventType.STRESS_SIGNAL,
        payload={"state": "normal", "percentile": 0.5},
    )
    assert not is_material_change(
        base, base.model_copy(update={"payload": {"state": "normal", "percentile": 0.6}})
    )
    assert is_material_change(
        base, base.model_copy(update={"payload": {"state": "elevated", "percentile": 0.6}})
    )
    assert is_material_change(base, base.model_copy(update={"date": date(2031, 3, 13)}))
    assert is_material_change(base, base.model_copy(update={"symbols": ["EXBR"]}))
    assert not is_material_change(base, base.model_copy(update={"title": "x", "url": "https://x"}))


# -- earnings precedence ---------------------------------------------------------------------------


def test_earnings_rank_order():
    ranks = [
        earnings_rank(earn("earnings_sec_cadence", DateStatus.OCCURRED, TODAY)),
        earnings_rank(earn("earnings_yahoo", DateStatus.OCCURRED, TODAY)),
        earnings_rank(earn("earnings_yahoo", DateStatus.CONFIRMED, TODAY)),
        earnings_rank(earn("earnings_yahoo", DateStatus.TENTATIVE, TODAY)),
        earnings_rank(earn("earnings_alphavantage", DateStatus.ESTIMATED, TODAY)),
        earnings_rank(earn("earnings_sec_cadence", DateStatus.ESTIMATED, TODAY)),
    ]
    assert ranks == sorted(ranks, reverse=True) and len(set(ranks)) == 6


def test_earnings_merge_across_sources_and_refreshes():
    d = date(2031, 3, 20)
    cadence = FakeSource(
        "earnings_sec_cadence",
        [earn("earnings_sec_cadence", DateStatus.ESTIMATED, date(2031, 3, 18))],
    )
    yahoo = FakeSource("earnings_yahoo", [earn("earnings_yahoo", DateStatus.CONFIRMED, d)])
    av = FakeSource(
        "earnings_alphavantage",
        [earn("earnings_alphavantage", DateStatus.ESTIMATED, date(2031, 3, 21))],
    )
    clock = Clock()
    svc = service([yahoo, av, cadence], clock=clock)
    report = svc.refresh(STOCKS, INFO, TODAY)
    key = Event.id_for("earn:0000000001:2031-03")
    row = svc.store.get_event(key)
    assert (row.source, row.date, row.date_status) == ("earnings_yahoo", d, DateStatus.CONFIRMED)
    assert set(row.payload["providers"]) == {
        "earnings_yahoo",
        "earnings_alphavantage",
        "earnings_sec_cadence",
    }
    assert row.payload["providers"]["earnings_alphavantage"]["date"] == "2031-03-21"
    assert "conflict" not in row.payload
    assert report.source("earnings_yahoo").new_events == 1
    assert report.source("earnings_alphavantage").new_events == 0

    # The results come out: Yahoo with a surprise, then the SEC 8-K 2.02.
    yahoo.events = [
        earn(
            "earnings_yahoo",
            DateStatus.OCCURRED,
            d,
            severity=EventSeverity.HIGH,
            payload={"surprises": {"earnings_yahoo": {"surprise_frac": -0.15}}},
        )
    ]
    cadence.events = [
        earn(
            "earnings_sec_cadence",
            DateStatus.OCCURRED,
            date(2031, 3, 20),
            payload={"accession": "1"},
        )
    ]
    av.events = []
    clock.now = T0 + timedelta(days=7)
    svc.refresh(STOCKS, INFO, TODAY + timedelta(days=7))
    row = svc.store.get_event(key)
    assert row.source == "earnings_sec_cadence" and row.date_status is DateStatus.OCCURRED
    assert row.payload["accession"] == "1"
    assert row.payload["surprises"] == {"earnings_yahoo": {"surprise_frac": -0.15}}
    assert row.severity is EventSeverity.HIGH  # the largest of the occurred views
    assert row.first_seen_at == T0 and row.revision == 2


def test_earnings_conflict_between_confirmed_dates():
    a = earn("earnings_yahoo", DateStatus.CONFIRMED, date(2031, 3, 20))
    b = earn("earnings_other", DateStatus.CONFIRMED, date(2031, 3, 25))
    merged = merge_earnings(a, b, {"earnings_yahoo": 0, "earnings_other": 1})
    assert merged.source == "earnings_yahoo"
    assert merged.payload["conflict"] is True
    assert merged.payload["conflict_dates"] == {
        "earnings_other": "2031-03-25",
        "earnings_yahoo": "2031-03-20",
    }
    close = earn("earnings_other", DateStatus.CONFIRMED, date(2031, 3, 22))
    assert (
        "conflict"
        not in merge_earnings(merged, close, {"earnings_yahoo": 0, "earnings_other": 1}).payload
    )


def test_generic_conflict_and_priority():
    first = FakeSource(
        "src_first", [ev("dist:EXBR:2031-03-12", "src_first", date=date(2031, 3, 12))]
    )
    second = FakeSource(
        "src_second", [ev("dist:EXBR:2031-03-12", "src_second", date=date(2031, 3, 13))]
    )
    svc = service([first, second])
    svc.refresh(STOCKS, INFO, TODAY)
    row = svc.store.get_event(Event.id_for("dist:EXBR:2031-03-12"))
    assert row.source == "src_first" and row.date == date(2031, 3, 12)
    assert row.payload["conflict_dates"] == {"src_first": "2031-03-12", "src_second": "2031-03-13"}


# -- share classes and news -------------------------------------------------------------------


def test_share_classes_fan_out_by_cik():
    filing = ev("sec:0001652044-31-000001", symbol="GOOG", cik="0001652044")
    svc = service([FakeSource("sec_test", [filing])])
    svc.refresh(STOCKS, INFO, TODAY)
    row = svc.store.get_event(filing.id)
    assert row.symbols == ["GOOG", "GOOGL"]
    assert [e.id for e in svc.recent(["GOOGL"], TODAY)] == [filing.id]


def test_news_near_duplicates_across_sources_fold_into_one_row():
    at = datetime(2031, 3, 12, 14, tzinfo=UTC)

    def headline(url, title, source, when):
        return ev(
            news_dedupe_key(url),
            source,
            type=EventType.NEWS,
            symbol="EXBR",
            date=when.date(),
            time=when,
            title=title,
            url=url,
            payload={"publisher": source, "also_reported_by": []},
        )

    a = FakeSource(
        "news_a",
        [headline("https://a.example/1", "Example Brokers adds overnight trading", "news_a", at)],
    )
    b = FakeSource(
        "news_b",
        [
            headline(
                "https://b.example/9",
                "Example Brokers adds overnight trading hours",
                "news_b",
                at + timedelta(hours=5),
            )
        ],
    )
    svc = service([a, b])
    report = svc.refresh(STOCKS, INFO, TODAY)
    rows = svc.store.events(types=[EventType.NEWS])
    assert len(rows) == 1
    assert rows[0].url == "https://a.example/1"
    assert [x["url"] for x in rows[0].payload["also_reported_by"]] == ["https://b.example/9"]
    assert report.source("news_b").new_events == 0
    # Re-running keeps one row and one entry.
    svc.refresh(STOCKS, INFO, TODAY)
    rows = svc.store.events(types=[EventType.NEWS])
    assert len(rows) == 1 and len(rows[0].payload["also_reported_by"]) == 1


# -- option expiries ---------------------------------------------------------------------------


def put(expiry: date) -> Instrument:
    return Instrument(
        symbol="EXBR",
        asset_class=AssetClass.OPTION,
        underlying_symbol="EXBR",
        multiplier=100.0,
        expiry=expiry,
        strike=40.0,
        right=OptionRight.PUT,
    )


def test_option_expiry_events_table():
    snap = snapshot(
        position(put(date(2031, 3, 19)), -3, 1.2),
        position(put(date(2031, 4, 10)), 2, 2.0),
        position(put(date(2031, 9, 19)), 1, 4.0),
    )
    events = option_expiry_events(snap, TODAY)
    assert [(e.dedupe_key, e.severity) for e in events] == [
        ("expiry:EXBR 310319P00040000", EventSeverity.MEDIUM),
        ("expiry:EXBR 310410P00040000", EventSeverity.LOW),
        ("expiry:EXBR 310919P00040000", EventSeverity.INFO),
    ]
    first = events[0]
    assert first.title == "EXBR 310319P00040000 expires: short 3 contract(s), put 40.00"
    assert first.symbol == "EXBR" and first.date_status is DateStatus.CONFIRMED
    assert first.payload["short"] is True and first.payload["multiplier"] == 100.0
    zh = option_expiry_events(snap, TODAY, "zh")[0]
    assert zh.title == "EXBR 310319P00040000 到期：空头 3 张合约，看跌 行权价 40.00"


def test_closed_contract_expiry_is_marked_and_hidden():
    contract = put(date(2031, 3, 19))
    with_put = snapshot(
        position(Instrument(symbol="EXBR", asset_class=AssetClass.STOCK), 100),
        position(contract, -1),
    )
    clock = Clock()
    svc = service([], clock=clock)
    report = svc.refresh(with_put, INFO, TODAY)
    assert report.source("option_expiry").new_events == 1
    upcoming = svc.upcoming(["EXBR"], TODAY)
    assert [e.type for e in upcoming] == [EventType.OPTION_EXPIRY]

    clock.now = T0 + timedelta(days=1)
    without = snapshot(position(Instrument(symbol="EXBR", asset_class=AssetClass.STOCK), 100))
    report = svc.refresh(without, INFO, TODAY + timedelta(days=1))
    row = svc.store.get_event(Event.id_for(f"expiry:{contract.key}"))
    assert row.payload["held"] is False and row.severity is EventSeverity.INFO
    assert row.title == "EXBR 310319P00040000 expires (no longer held)"
    assert report.source("option_expiry").updated_events == 1
    assert svc.upcoming(["EXBR"], TODAY + timedelta(days=1)) == []


# -- queries -----------------------------------------------------------------------------------


def test_upcoming_recent_and_new_since():
    events = [
        ev(
            "macro:BLS:CPI:2031-02",
            type=EventType.MACRO,
            date=date(2031, 3, 18),
            date_status=DateStatus.CONFIRMED,
            severity=EventSeverity.HIGH,
        ),
        ev(
            "earn:EXBR:2031-03",
            type=EventType.EARNINGS,
            symbol="EXBR",
            date=TODAY,
            date_status=DateStatus.CONFIRMED,
        ),
        ev("sec:today", symbol="EXBR", date=TODAY),
        ev("sec:old", symbol="EXBR", date=date(2031, 3, 10), severity=EventSeverity.MEDIUM),
        ev("sec:other", symbol="ZZZZ", date=date(2031, 3, 11)),
        ev("sec:too-old", symbol="EXBR", date=date(2031, 2, 1)),
    ]
    clock = Clock()
    source = FakeSource("src_a", events)
    svc = service([source], clock=clock)
    svc.refresh(STOCKS, INFO, TODAY)
    up = svc.upcoming(["EXBR"], TODAY)
    assert [e.dedupe_key for e in up] == ["earn:EXBR:2031-03", "macro:BLS:CPI:2031-02"]
    rec = svc.recent(["EXBR"], TODAY)
    assert [e.dedupe_key for e in rec] == ["sec:today", "sec:old"]
    assert [e.dedupe_key for e in svc.recent(["EXBR"], TODAY, 60)][-1] == "sec:too-old"
    assert [e.dedupe_key for e in svc.upcoming(None, TODAY, 2)] == ["earn:EXBR:2031-03"]

    mark = T0 + timedelta(minutes=30)
    clock.now = T0 + timedelta(hours=1)
    source.events = [
        ev("sec:new", symbol="EXBR", severity=EventSeverity.HIGH),
        ev("sec:old", symbol="EXBR", date=date(2031, 3, 10), severity=EventSeverity.HIGH),
    ]
    svc.refresh(STOCKS, INFO, TODAY)
    assert {e.dedupe_key for e in svc.new_since(mark)} == {"sec:new", "sec:old"}
    assert svc.new_since(mark, EventSeverity.CRITICAL) == []
    assert (
        len(svc.new_since(T0)) == 7
    )  # 6 first seen at T0 + 1 new (the revised one is among the 6)
    with pytest.raises(ValueError):
        svc.new_since(datetime(2031, 3, 14))


# -- wiring --------------------------------------------------------------------------------------


def test_yahoo_sources_share_a_gate_and_use_the_data_folder(tmp_path):
    # Both Yahoo sources stop together once Yahoo is unreachable, keep yfinance's
    # caches next to the database, and are tried again at the next refresh.
    config = Config()
    config.general.contact_email = "dev@example.com"
    config.marketdata.yahoo_consent = True
    http = Http(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    svc = EventService(Store(tmp_path / "home" / "pfr.sqlite"), config, http, clock=Clock())
    yahoo = [s for s in svc.sources if s.name in {"earnings_yahoo", "distributions_yahoo"}]
    assert len(yahoo) == 2
    assert yahoo[0].gate is yahoo[1].gate
    assert all(s.cache_dir == tmp_path / "home" / "cache" / "yfinance" for s in yahoo)

    class Down:
        def info(self, symbol):
            raise YahooError(f"ConnectError: {symbol}", retryable=True, transport=True)

        def earnings_dates(self, symbol):
            raise AssertionError("not reached")

        def actions_history(self, symbol, period):
            raise YahooError(f"ConnectError: {symbol}", retryable=True, transport=True)

    for source in yahoo:
        source._client = Down()
        source._sleep = lambda s: None
    svc.sources = yahoo
    report = svc.refresh(STOCKS, INFO, TODAY)
    runs = {r.name: r for r in report.sources}
    assert runs["distributions_yahoo"].status is SourceRunStatus.ERROR
    assert "could not be reached" in (runs["distributions_yahoo"].detail or "")
    assert yahoo[0].gate.unreachable

    class Up:
        def info(self, symbol):
            return None

        def actions_history(self, symbol, period):
            return None

    for source in yahoo:
        source._client = Up()
    report = svc.refresh(STOCKS, INFO, TODAY)
    assert {r.name: r.status for r in report.sources}["distributions_yahoo"] is SourceRunStatus.OK


def test_default_sources_order_and_status():
    config = Config()
    config.general.contact_email = "dev@example.com"
    http = Http(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    names = [s.name for s in default_sources(config, http, Store(":memory:"))]
    assert names == [
        "sec_edgar",
        "earnings_yahoo",
        "earnings_sec_cadence",
        "distributions_yahoo",
        "macro_fed",
        "macro_bls",
        "macro_bea",
        "macro_treasury",
        "stress_fred",
        "stress_short_interest",
        "stress_cboe",
        "news_finnhub",
        "news_google_rss",
        "news_yahoo_rss",
    ]
    assert http.policy_for("api.finra.org").max_per_minute == 60
    assert http.policy_for("news.google.com").min_interval_s == 2.0
    config.marketdata.api_keys = {"alphavantage": "a" * 16, "finnhub": "f" * 16, "fred": "r" * 16}
    keyed = [s.name for s in default_sources(config, http)]
    assert keyed[1:4] == ["earnings_yahoo", "earnings_alphavantage", "earnings_finnhub"]
    catalogue = [i.name for i in SOURCE_CATALOGUE]
    assert set(keyed) <= set(catalogue)

    rows = {r.name: r for r in source_status(config)}
    assert rows["stress_fred"].notice and "FRED" in rows["stress_fred"].notice
    assert rows["news_finnhub"].state == "ready"
    assert rows["news_google_rss"].state == "needs_consent"
    config.marketdata.yahoo_consent = True
    config.events.news_feeds_consent = True
    config.general.language = "zh"
    report = RefreshReport(started_at=T0, today=TODAY, window_start=TODAY, window_end=TODAY)
    zh = {r.name: r for r in source_status(config, report, disabled={"news_yahoo_rss"})}
    assert zh["news_google_rss"].state == "ready"
    assert zh["news_yahoo_rss"].state_text == "已关闭"
    assert zh["sec_edgar"].label == "SEC EDGAR 公告"
    blank = Config()
    assert {r.name: r.state for r in source_status(blank)}["sec_edgar"] == "needs_contact"
    for row in zh.values():
        row.model_dump(mode="json")


def test_consent_gated_sources_state_their_terms():
    terms = {i.name: i.terms for i in SOURCE_CATALOGUE if i.requires_consent}
    assert {"earnings_yahoo", "distributions_yahoo", "news_yahoo_rss"} <= set(terms)
    for name, text in terms.items():
        assert "restrict" not in text["en"] and "限制" not in text["zh"], name
    yahoo = terms["earnings_yahoo"]
    assert "forbid automated collection without permission" in yahoo["en"]
    assert "禁止未经许可的自动采集" in yahoo["zh"]
    for name in ("news_google_rss", "news_yahoo_rss"):
        assert "robots.txt do not permit automated reading" in terms[name]["en"], name
        assert "robots.txt 不允许自动读取" in terms[name]["zh"], name


# -- revisions when sources disagree -----------------------------------------------------------


def test_conflicting_sources_do_not_bump_the_revision_on_every_refresh():
    # Two sources disagree on a date. The first source replaces its own row (which
    # drops the conflict) and the second adds the conflict back: the row ends each
    # refresh as it started, so it must not get a new revision (alerts fire once
    # per (id, revision)).
    first = FakeSource(
        "src_first", [ev("dist:EXBR:2031-03-12", "src_first", date=date(2031, 3, 12))]
    )
    second = FakeSource(
        "src_second", [ev("dist:EXBR:2031-03-12", "src_second", date=date(2031, 3, 13))]
    )
    clock = Clock()
    svc = service([first, second], clock=clock)
    svc.refresh(STOCKS, INFO, TODAY)
    key = Event.id_for("dist:EXBR:2031-03-12")
    assert svc.store.get_event(key).revision == 1
    for hours in (1, 2):
        clock.now = T0 + timedelta(hours=hours)
        report = svc.refresh(STOCKS, INFO, TODAY)
        row = svc.store.get_event(key)
        assert row.revision == 1 and row.updated_at == T0
        assert row.payload["conflict"] is True
        assert report.updated_events == 0
    assert svc.new_since(T0 + timedelta(minutes=1)) == []


def test_net_change_within_one_refresh_is_one_revision():
    # Within one refresh a row changed by two sources gets exactly one new
    # revision when the end result differs from the stored row.
    a = FakeSource("src_a", [ev("sec:9", "src_a", severity=EventSeverity.LOW)])
    clock = Clock()
    svc = service([a], clock=clock)
    svc.refresh(None, None, TODAY)
    b = FakeSource("src_b", [ev("sec:9", "src_b", severity=EventSeverity.HIGH)])
    svc.sources = [a, b]
    a.events = [ev("sec:9", "src_a", severity=EventSeverity.MEDIUM)]
    clock.now = T0 + timedelta(hours=1)
    report = svc.refresh(None, None, TODAY)
    row = svc.store.get_event(Event.id_for("sec:9"))
    # src_a is listed first and wins; its new severity is the material change.
    assert row.severity is EventSeverity.MEDIUM and row.source == "src_a"
    assert row.revision == 2 and row.updated_at == T0 + timedelta(hours=1)
    assert report.source("src_a").updated_events == 1
    assert report.source("src_b").updated_events == 0


# -- headline feeds have their own consent ---------------------------------------------------


def test_headline_feeds_wait_for_their_own_switch_not_the_yahoo_acknowledgement():
    from portfolio_reviewer.events.news import GoogleNewsSource, YahooNewsSource

    assert GoogleNewsSource.consent_setting == "events.news_feeds_consent"
    assert YahooNewsSource.consent_setting == "events.news_feeds_consent"
    config = Config()
    config.marketdata.yahoo_consent = True  # Yahoo market data acknowledged only
    market = FakeSource("earnings_yahoo", consent=True)
    google = FakeSource("news_google_rss", consent=True)
    yahoo_rss = FakeSource("news_yahoo_rss", consent=True)
    report = service([market, google, yahoo_rss], config).refresh(STOCKS, INFO, TODAY)
    assert len(market.calls) == 1
    assert not google.calls and not yahoo_rss.calls
    run = report.source("news_google_rss")
    assert run.status is SourceRunStatus.NEEDS_CONSENT
    assert "Use Google News and Yahoo headline feeds" in run.detail
    rows = {r.name: r for r in source_status(config)}
    assert rows["earnings_yahoo"].state == "ready"
    assert rows["news_google_rss"].state == "needs_consent"
    assert rows["news_google_rss"].consent_setting == "events.news_feeds_consent"
    assert "Use Google News and Yahoo headline feeds" in rows["news_yahoo_rss"].state_text

    # The other way round: headline feeds on, Yahoo market data not acknowledged.
    config = Config()
    config.events.news_feeds_consent = True
    config.general.language = "zh"
    market, google = (
        FakeSource("distributions_yahoo", consent=True),
        FakeSource("news_google_rss", consent=True),
    )
    report = service([market, google], config).refresh(STOCKS, INFO, TODAY)
    assert google.calls and not market.calls
    assert "使用 Yahoo Finance" in report.source("distributions_yahoo").detail
    zh = {r.name: r for r in source_status(config)}
    assert zh["news_google_rss"].state == "ready"
    assert zh["distributions_yahoo"].state == "needs_consent"
    assert zh["distributions_yahoo"].consent_setting == "marketdata.yahoo_consent"
    assert zh["distributions_yahoo"].state_text == "需要先在设置中打开“使用 Yahoo Finance”"
    assert zh["sec_edgar"].consent_setting is None


# -- Treasury bill auctions --------------------------------------------------------------------


def auction(kind: str, day: date, cusip: str) -> Event:
    return ev(
        f"macro:UST:AUCTION:{cusip}_{day.isoformat()}",
        "macro_treasury",
        type=EventType.MACRO,
        subtype=f"AUCTION:{kind}",
        date=day,
        date_status=DateStatus.CONFIRMED,
        payload={"agency": "UST", "release_code": "AUCTION", "kind": kind},
    )


def test_bill_auctions_are_left_out_of_the_review_unless_all_macro_events_are_asked_for():
    rows = [
        auction("Bill", date(2031, 3, 17), "912797AA1"),
        auction("CMB", date(2031, 3, 18), "912797AB9"),
        auction("Note", date(2031, 3, 19), "91282CAA9"),
        auction("Bond", date(2031, 3, 20), "912810AA1"),
        auction("Bill", date(2031, 3, 11), "912797AC7"),
        auction("Note", date(2031, 3, 12), "91282CAB7"),
    ]
    svc = service([FakeSource("macro_treasury", rows)])
    svc.refresh(STOCKS, INFO, TODAY)
    kinds = [e.subtype for e in svc.upcoming(["EXBR"], TODAY)]
    assert kinds == ["AUCTION:Note", "AUCTION:Bond"]
    assert [e.subtype for e in svc.recent(["EXBR"], TODAY)] == ["AUCTION:Note"]
    every = svc.upcoming(["EXBR"], TODAY, types=[EventType.MACRO], all_macro=True)
    assert [e.subtype for e in every] == [
        "AUCTION:Bill",
        "AUCTION:CMB",
        "AUCTION:Note",
        "AUCTION:Bond",
    ]
    assert len(svc.recent(None, TODAY, all_macro=True)) == 2
    assert all(e.payload["kind"] not in ("Bill", "CMB") for e in svc.new_since(T0))
    assert len(svc.new_since(T0, all_macro=True)) == 6


# -- next dates --------------------------------------------------------------------------------


def dist(symbol: str, day: date, status: DateStatus, **payload) -> Event:
    return ev(
        f"dist:{symbol}:{day.isoformat()}",
        "distributions_yahoo",
        type=EventType.DISTRIBUTION,
        subtype="dividend",
        symbol=symbol,
        date=day,
        date_status=status,
        payload=payload,
    )


def test_next_dates_gives_each_symbol_its_next_earnings_and_ex_dividend_date():
    exbr_earn = [
        # Two keys for the same coming report: the provider's confirmed date
        # beats the SEC cadence estimate, whatever the key.
        ev(
            "earn:0000000001:2031-06",
            "earnings_sec_cadence",
            type=EventType.EARNINGS,
            symbol="EXBR",
            cik="0000000001",
            date=date(2031, 4, 30),
            date_status=DateStatus.ESTIMATED,
        ),
        ev(
            "earn:EXBR:2031-06",
            "earnings_yahoo",
            type=EventType.EARNINGS,
            symbol="EXBR",
            date=date(2031, 5, 6),
            date_status=DateStatus.CONFIRMED,
        ),
        # The quarter after: never the "next" one.
        ev(
            "earn:0000000001:2031-09",
            "earnings_sec_cadence",
            type=EventType.EARNINGS,
            symbol="EXBR",
            cik="0000000001",
            date=date(2031, 7, 29),
            date_status=DateStatus.ESTIMATED,
        ),
        # Already reported.
        ev(
            "earn:0000000001:2031-03",
            "earnings_yahoo",
            type=EventType.EARNINGS,
            symbol="EXBR",
            date=date(2031, 3, 10),
            date_status=DateStatus.OCCURRED,
        ),
    ]
    goog_earn = ev(
        "earn:0001652044:2031-03",
        "earnings_yahoo",
        type=EventType.EARNINGS,
        symbol="GOOG",
        cik="0001652044",
        date=date(2031, 4, 22),
        date_status=DateStatus.ESTIMATED,
    )
    dists = [
        dist("EXBR", date(2031, 3, 1), DateStatus.OCCURRED, amount=0.5),
        dist("EXBR", date(2031, 5, 28), DateStatus.TENTATIVE, amount=None),
        dist("EXBR", date(2031, 8, 28), DateStatus.ESTIMATED, estimated=True),
    ]
    earnings_src = FakeSource("earnings_yahoo", [*exbr_earn, goog_earn])
    dist_src = FakeSource("distributions_yahoo", dists)
    config = Config()
    config.marketdata.yahoo_consent = True
    svc = service([earnings_src, dist_src], config)
    svc.refresh(STOCKS, INFO, TODAY)
    # The calendar sources are asked further ahead than the review window, so
    # a date beyond it can be known.
    assert earnings_src.calls[0].end > TODAY + timedelta(days=90)
    assert dist_src.calls[0].end == earnings_src.calls[0].end

    nxt = svc.next_dates(["EXBR", "GOOG", "GOOGL", "NOPE"], TODAY)
    assert [(e.dedupe_key, e.date) for e in nxt] == [
        ("earn:0001652044:2031-03", date(2031, 4, 22)),  # GOOG and GOOGL share it
        ("earn:EXBR:2031-06", date(2031, 5, 6)),
        ("dist:EXBR:2031-05-28", date(2031, 5, 28)),
    ]
    assert nxt[0].symbols == ["GOOG", "GOOGL"]
    assert svc.next_dates([], TODAY) == []


def test_review_window_query_is_unchanged_for_other_sources():
    other = FakeSource("macro_fed")
    service([other]).refresh(STOCKS, INFO, TODAY)
    assert other.calls[0].end == TODAY + timedelta(days=14)


def test_projected_ex_date_is_retired_once_the_real_one_is_known():
    projected = dist(
        "EXBR",
        date(2031, 3, 27),
        DateStatus.ESTIMATED,
        estimated=True,
        basis_ex_dates=["2030-09-26", "2030-12-27"],
    )
    source = FakeSource("distributions_yahoo", [projected])
    config = Config()
    config.marketdata.yahoo_consent = True
    clock = Clock()
    svc = service([source], config, clock)
    svc.refresh(STOCKS, INFO, TODAY)
    assert [e.date for e in svc.next_dates(["EXBR"], TODAY)] == [date(2031, 3, 27)]

    # The provider now shows the real ex-date, a few days off the projection.
    source.events = [dist("EXBR", date(2031, 3, 25), DateStatus.TENTATIVE, amount=None)]
    clock.now = T0 + timedelta(hours=1)
    svc.refresh(STOCKS, INFO, TODAY)
    old = svc.store.get_event(projected.id)
    assert old.payload["superseded_by"] == Event.id_for("dist:EXBR:2031-03-25")
    assert old.severity is EventSeverity.INFO
    assert [e.date for e in svc.upcoming(["EXBR"], TODAY)] == [date(2031, 3, 25)]
    assert [e.date for e in svc.next_dates(["EXBR"], TODAY)] == [date(2031, 3, 25)]


# -- option expiries after the expiry date -----------------------------------------------------


def test_past_expiry_of_a_contract_no_longer_reported_becomes_occurred_info():
    contract = put(date(2031, 3, 19))
    with_put = snapshot(
        position(Instrument(symbol="EXBR", asset_class=AssetClass.STOCK), 100),
        position(contract, -1),
    )
    clock = Clock()
    svc = service([], clock=clock)
    svc.refresh(with_put, INFO, TODAY)
    # The contract expired; the next refresh runs after the expiry date and
    # the contract is gone from the positions.
    later = date(2031, 3, 21)
    clock.now = T0 + timedelta(days=7)
    without = snapshot(position(Instrument(symbol="EXBR", asset_class=AssetClass.STOCK), 100))
    svc.refresh(without, INFO, later)
    row = svc.store.get_event(Event.id_for(f"expiry:{contract.key}"))
    assert row.date_status is DateStatus.OCCURRED
    assert row.severity is EventSeverity.INFO
    assert [e.severity for e in svc.recent(["EXBR"], later)] == [EventSeverity.INFO]


# -- concurrent refreshes ----------------------------------------------------------------------


def test_refreshes_on_one_service_run_one_at_a_time():
    import threading

    entered = threading.Event()
    release = threading.Event()
    active: list[int] = []
    overlap: list[bool] = []

    class Slow(FakeSource):
        def fetch(self, query):
            active.append(1)
            overlap.append(len(active) > 1)
            entered.set()
            release.wait(5)
            active.pop()
            return []

    svc = EventService(Store(":memory:"), Config(), Http(), [Slow("src_slow")], clock=Clock())
    first = threading.Thread(target=svc.refresh, args=(None, None, TODAY))
    second = threading.Thread(target=svc.refresh, args=(None, None, TODAY))
    first.start()
    assert entered.wait(5)
    second.start()
    second.join(0.2)
    release.set()
    first.join(5)
    second.join(5)
    assert overlap == [False, False]


def test_earnings_merge_keeps_every_providers_history():
    stored = earn(
        "earnings_finnhub",
        DateStatus.CONFIRMED,
        date(2031, 4, 20),
        payload={"history": {"earnings_finnhub": [{"period": "2030-12"}]}},
    )
    incoming = earn(
        "earnings_yahoo",
        DateStatus.ESTIMATED,
        date(2031, 4, 21),
        payload={"history": {"earnings_yahoo": [{"period": "2030-09"}]}},
    )
    merged = merge_earnings(stored, incoming, {"earnings_yahoo": 0, "earnings_finnhub": 1})
    assert merged.source == "earnings_finnhub"  # confirmed beats estimated
    assert merged.payload["history"] == {
        "earnings_finnhub": [{"period": "2030-12"}],
        "earnings_yahoo": [{"period": "2030-09"}],
    }


def test_source_error_names_the_holdings_that_went_unchecked():
    broken = FakeSource(
        "src_broken", error=SourceError("Yahoo failed for GOOG", failed_symbols=["GOOG", "EXBR"])
    )
    report = service([broken]).refresh(STOCKS, INFO, TODAY)
    run = report.source("src_broken")
    assert run.status is SourceRunStatus.ERROR
    assert run.failed_symbols == ["GOOG", "EXBR"]


# -- withdrawn consent ---------------------------------------------------------------------


def _consented() -> Config:
    config = Config()
    config.marketdata.yahoo_consent = True
    config.events.news_feeds_consent = True
    return config


def _headline(url: str, title: str, source: str, when: datetime, **payload) -> Event:
    return ev(
        news_dedupe_key(url),
        source,
        type=EventType.NEWS,
        symbol="EXBR",
        date=when.date(),
        time=when,
        title=title,
        url=url,
        payload={"publisher": source, "also_reported_by": [], **payload},
    )


def test_switched_off_sources_follow_each_consent_switch():
    config = Config()
    off = switched_off_sources(config)
    assert {"earnings_yahoo", "distributions_yahoo", "news_google_rss", "news_yahoo_rss"} <= off
    assert "sec_edgar" not in off and not source_switched_on(config, "earnings_yahoo")
    assert source_switched_on(config, "sec_edgar")
    config.events.news_feeds_consent = True
    off = switched_off_sources(config)
    assert "news_google_rss" not in off and "earnings_yahoo" in off
    # A gated source outside the catalogue counts by its own switch.
    extra = FakeSource("src_gated", consent=True)
    assert "src_gated" in switched_off_sources(Config(), [extra])
    assert "src_gated" not in switched_off_sources(_consented(), [extra])


def test_rows_of_a_source_whose_consent_was_withdrawn_leave_every_query():
    at = datetime(2031, 3, 12, 14, tzinfo=UTC)
    news = FakeSource(
        "news_google_rss",
        [_headline("https://a.example/1", "Example Brokers opens a branch", "news_google_rss", at)],
        consent=True,
    )
    dists = FakeSource(
        "distributions_yahoo",
        [dist("EXBR", date(2031, 3, 20), DateStatus.CONFIRMED, amount=0.5)],
        consent=True,
    )
    filing = FakeSource("sec_edgar", [ev("sec:1", "sec_edgar", symbol="EXBR")])
    config = _consented()
    svc = service([filing, news, dists], config)
    svc.refresh(STOCKS, INFO, TODAY)
    assert len(svc.recent(None, TODAY)) == 2
    assert [e.source for e in svc.upcoming(None, TODAY)] == ["distributions_yahoo"]
    assert [e.source for e in svc.next_dates(["EXBR"], TODAY)] == ["distributions_yahoo"]

    config.events.news_feeds_consent = False
    config.marketdata.yahoo_consent = False
    assert [e.source for e in svc.recent(None, TODAY)] == ["sec_edgar"]
    assert svc.upcoming(None, TODAY) == []
    assert svc.next_dates(["EXBR"], TODAY) == []
    assert [e.source for e in svc.new_since(T0 - timedelta(days=1))] == ["sec_edgar"]
    stored = svc.store.events()
    assert [e.source for e in stored if visible_event(e, config)] == ["sec_edgar"]
    assert all(visible_view(e, config) is None for e in stored if e.source != "sec_edgar")


def test_withdrawn_provider_no_longer_sets_the_date_conflict():
    sec = FakeSource(
        "earnings_sec_cadence",
        [earn("earnings_sec_cadence", DateStatus.OCCURRED, date(2031, 3, 5))],
    )
    yahoo = FakeSource(
        "earnings_yahoo",
        [
            earn(
                "earnings_yahoo",
                DateStatus.OCCURRED,
                date(2031, 3, 10),
                severity=EventSeverity.HIGH,
                payload={
                    "surprises": {"earnings_yahoo": {"surprise_frac": -0.2}},
                    "history": {"earnings_yahoo": [{"period": "2030-12"}]},
                },
            )
        ],
        consent=True,
    )
    config = _consented()
    svc = service([sec, yahoo], config)
    svc.refresh(STOCKS, INFO, TODAY)
    key = Event.id_for("earn:0000000001:2031-03")
    row = svc.store.get_event(key)
    assert row.source == "earnings_sec_cadence" and row.payload["conflict"] is True
    assert row.severity is EventSeverity.HIGH

    config.marketdata.yahoo_consent = False
    (shown,) = svc.recent(None, TODAY, 30)
    assert shown.id == key and shown.source == "earnings_sec_cadence"
    assert "conflict" not in shown.payload and "conflict_dates" not in shown.payload
    assert set(shown.payload["providers"]) == {"earnings_sec_cadence"}
    assert "surprises" not in shown.payload and "history" not in shown.payload
    assert shown.severity is EventSeverity.MEDIUM  # Yahoo's view no longer raises it

    # The next refresh (Yahoo skipped) drops Yahoo's data from the stored row too.
    svc.refresh(STOCKS, INFO, TODAY)
    row = svc.store.get_event(key)
    assert "conflict" not in row.payload
    assert set(row.payload["providers"]) == {"earnings_sec_cadence"}
    assert "surprises" not in row.payload and row.severity is EventSeverity.MEDIUM


def test_row_won_by_a_withdrawn_provider_is_rebuilt_from_the_rest_on_refresh():
    yahoo = FakeSource(
        "earnings_yahoo",
        [earn("earnings_yahoo", DateStatus.CONFIRMED, date(2031, 4, 20))],
        consent=True,
    )
    cadence = FakeSource(
        "earnings_sec_cadence",
        [earn("earnings_sec_cadence", DateStatus.ESTIMATED, date(2031, 4, 22))],
    )
    config = _consented()
    svc = service([yahoo, cadence], config)
    svc.refresh(STOCKS, INFO, TODAY)
    assert [e.source for e in svc.upcoming(None, TODAY, 60)] == ["earnings_yahoo"]

    config.marketdata.yahoo_consent = False
    assert svc.upcoming(None, TODAY, 60) == []  # Yahoo's date is not shown any more
    svc.refresh(STOCKS, INFO, TODAY)
    (row,) = svc.upcoming(None, TODAY, 60)
    assert (row.source, row.date) == ("earnings_sec_cadence", date(2031, 4, 22))
    assert set(row.payload["providers"]) == {"earnings_sec_cadence"}
    assert [e.source for e in svc.next_dates(["EXBR"], TODAY)] == ["earnings_sec_cadence"]


def test_headline_folded_from_a_withdrawn_feed_and_generic_conflicts_are_dropped():
    at = datetime(2031, 3, 12, 14, tzinfo=UTC)
    keyed = FakeSource(
        "news_finnhub",
        [
            _headline(
                "https://a.example/1", "Example Brokers adds overnight trading", "news_finnhub", at
            )
        ],
    )
    feed = FakeSource(
        "news_yahoo_rss",
        [
            _headline(
                "https://b.example/9",
                "Example Brokers adds overnight trading hours",
                "news_yahoo_rss",
                at + timedelta(hours=2),
            )
        ],
        consent=True,
    )
    first = FakeSource("sec_edgar", [ev("dist:EXBR:2031-03-12", "sec_edgar")])
    second = FakeSource(
        "distributions_yahoo",
        [ev("dist:EXBR:2031-03-12", "distributions_yahoo", date=date(2031, 3, 13))],
        consent=True,
    )
    config = _consented()
    config.marketdata.api_keys = {"finnhub": "k"}
    svc = service([keyed, feed, first, second], config)
    svc.refresh(STOCKS, INFO, TODAY)
    news = svc.store.events(types=[EventType.NEWS])
    assert [x["source"] for x in news[0].payload["also_reported_by"]] == ["news_yahoo_rss"]
    assert svc.store.get_event(Event.id_for("dist:EXBR:2031-03-12")).payload["conflict"] is True

    config.events.news_feeds_consent = False
    config.marketdata.yahoo_consent = False
    rows = {e.dedupe_key: e for e in svc.recent(None, TODAY)}
    (headline,) = [e for e in rows.values() if e.type is EventType.NEWS]
    assert headline.payload["also_reported_by"] == []
    filing = rows["dist:EXBR:2031-03-12"]
    assert "conflict" not in filing.payload and "conflict_dates" not in filing.payload


def test_new_headline_is_not_folded_into_a_row_of_a_withdrawn_feed():
    at = datetime(2031, 3, 12, 14, tzinfo=UTC)
    feed = FakeSource(
        "news_google_rss",
        [
            _headline(
                "https://a.example/1",
                "Example Brokers adds overnight trading",
                "news_google_rss",
                at,
            )
        ],
        consent=True,
    )
    keyed = FakeSource("news_finnhub")
    config = _consented()
    config.marketdata.api_keys = {"finnhub": "k"}
    svc = service([feed, keyed], config)
    svc.refresh(STOCKS, INFO, TODAY)
    config.events.news_feeds_consent = False
    keyed.events = [
        _headline(
            "https://b.example/9",
            "Example Brokers adds overnight trading hours",
            "news_finnhub",
            at + timedelta(hours=2),
        )
    ]
    report = svc.refresh(STOCKS, INFO, TODAY)
    assert report.source("news_finnhub").new_events == 1
    assert [e.url for e in svc.recent(None, TODAY)] == ["https://b.example/9"]


def test_without_sources_returns_the_row_itself_when_nothing_changes():
    row = earn("earnings_sec_cadence", DateStatus.OCCURRED, date(2031, 3, 5))
    merged = merge_earnings(None, row, {})
    assert without_sources(merged, frozenset({"earnings_yahoo"})) is merged
    assert without_sources(merged, frozenset()) is merged
    assert without_sources(None, frozenset({"earnings_yahoo"})) is None
    assert without_sources(merged, frozenset({"earnings_sec_cadence"})) is None
