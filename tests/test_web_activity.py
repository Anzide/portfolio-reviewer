"""Activity pages: events, theses, alerts, scorecard and runs."""

from __future__ import annotations

import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from portfolio_reviewer.config import Config
from portfolio_reviewer.events.models import DateStatus, Event, EventSeverity, EventType, TimeOfDay
from portfolio_reviewer.events.service import (
    REPORT_CACHE_KEY,
    REPORT_CACHE_NAMESPACE,
    RefreshReport,
    SourceRun,
    SourceRunStatus,
)
from portfolio_reviewer.findings.models import (
    Comparator,
    Evidence,
    EvidenceKind,
    Finding,
    FindingKind,
    FindingOutcome,
    FindingStatus,
    Metric,
    OutcomeResult,
    Severity,
    VerificationSpec,
)
from portfolio_reviewer.models import (
    AccountSummary,
    AssetClass,
    BrokerStatement,
    Instrument,
    OptionRight,
    PortfolioSnapshot,
    Position,
)
from portfolio_reviewer.review.models import (
    EngineStatus,
    EventsFacts,
    PortfolioFacts,
    PositionRow,
    ReviewFacts,
    ReviewReport,
)
from portfolio_reviewer.store.db import LLMCallRecord, Run, RunKind, RunStatus, Store
from portfolio_reviewer.thesis.models import (
    ConditionCheck,
    ConditionKind,
    ConditionState,
    InvalidationCondition,
    QuantMetric,
    Thesis,
    ThesisCheck,
    ThesisVerdict,
)
from portfolio_reviewer.web import create_app
from portfolio_reviewer.web.catalog import Catalog
from portfolio_reviewer.web.routes import ROUTERS, activity

BASE = "http://127.0.0.1:8765"
TODAY = date(2026, 12, 14)  # a Monday
NOW = datetime(2026, 12, 14, 15, 0, tzinfo=UTC)


# -- fakes and builders ------------------------------------------------------------------


class FakeEngine:
    """The engine contract the web layer uses; the store is real."""

    def __init__(self, home: Path):
        self.home = home
        Config(general={"contact_email": "admin@example.com"}).save(home)
        self.config = Config.load(home)
        self.store = Store(Config.db_path_in(home))

    def status(self) -> EngineStatus:
        return EngineStatus(broker_kind="csv", broker_ready=True, last_snapshot=TODAY)

    def run_job(self, kind, progress):
        return None

    def last_run_started(self, kinds):
        return None

    def save_config(self, config: Config) -> None:
        config.save(self.home)
        self.config = Config.load(self.home)


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setattr(activity, "today", lambda: TODAY)
    return FakeEngine(tmp_path)


@pytest.fixture
def client(tmp_path, engine):
    return TestClient(create_app(tmp_path, engine_factory=lambda: engine), base_url=BASE)


def set_language(engine: FakeEngine, lang: str) -> None:
    engine.save_config(
        engine.config.model_copy(
            update={"general": engine.config.general.model_copy(update={"language": lang})}
        )
    )


def csrf_of(client: TestClient, path: str) -> str:
    match = re.search(r'name="csrf_token" value="([0-9a-f]{64})"', client.get(path).text)
    assert match, f"no CSRF field on {path}"
    return match.group(1)


def stock(symbol: str, value: float, *, name: str | None = None) -> Position:
    inst = Instrument(symbol=symbol, asset_class=AssetClass.STOCK, name=name)
    return Position(
        instrument=inst,
        quantity=100,
        mark_price=value / 100,
        market_value=value,
        market_value_base=value,
    )


def snapshot() -> PortfolioSnapshot:
    put = Instrument(
        symbol="SOXX",
        asset_class=AssetClass.OPTION,
        underlying_symbol="SOXX",
        expiry=TODAY + timedelta(days=4),
        strike=200.0,
        right=OptionRight.PUT,
        multiplier=100,
    )
    return PortfolioSnapshot(
        account_id="U1",
        as_of=TODAY - timedelta(days=3),
        source="csv",
        positions=[
            stock("GOOG", 24_000, name="Alphabet Inc."),
            stock("SOXX", 9_000),
            Position(
                instrument=put,
                quantity=-1,
                mark_price=10.0,
                market_value=-1_000,
                market_value_base=-1_000,
            ),
            stock("SGOV", 30_000),
        ],
        summary=AccountSummary(net_liquidation=100_000, cash=38_000),
    )


def event(key: str, **kw) -> Event:
    base = {"source": "test", "title": key, "date": TODAY}
    base.update(kw)
    return Event.build(dedupe_key=key, **base)


def seed_events(store: Store) -> None:
    store.upsert_events(
        [
            event(
                "earn:GOOG",
                type=EventType.EARNINGS,
                symbol="GOOG",
                date=TODAY + timedelta(days=3),
                time_of_day=TimeOfDay.AMC,
                date_status=DateStatus.ESTIMATED,
                title="GOOG earnings for the quarter ending 2026-12",
                severity=EventSeverity.MEDIUM,
            ),
            event(
                "dist:SOXX",
                type=EventType.DISTRIBUTION,
                symbol="SOXX",
                date=TODAY + timedelta(days=3),
                title="SOXX goes ex-dividend",
                severity=EventSeverity.LOW,
            ),
            event(
                "macro:BLS:CPI",
                type=EventType.MACRO,
                date=TODAY + timedelta(days=3),
                title="CPI for November 2026",
                severity=EventSeverity.MEDIUM,
                url="https://www.bls.gov/schedule/cpi.htm",
            ),
            event(
                "earn:AAPL",
                type=EventType.EARNINGS,
                symbol="AAPL",
                date=TODAY + timedelta(days=3),
                title="AAPL earnings (not held)",
            ),
            event(
                "sec:0001",
                type=EventType.SEC_FILING,
                symbol="GOOG",
                subtype="8-K",
                date=TODAY - timedelta(days=2),
                severity=EventSeverity.HIGH,
                title="GOOG filed an 8-K",
                payload={"items": ["2.02", "5.02"]},
                url="https://www.sec.gov/Archives/edgar/data/1/0001-index.htm",
            ),
            event(
                "form4:1",
                type=EventType.INSIDER_TRADE,
                symbol="GOOG",
                date=TODAY - timedelta(days=1),
                severity=EventSeverity.LOW,
                title="Director sold 1,000 shares",
            ),
            event(
                "stress:hy:1",
                type=EventType.STRESS_SIGNAL,
                date=TODAY - timedelta(days=1),
                severity=EventSeverity.MEDIUM,
                title="High-yield spread elevated",
                payload={"not_evaluated": "window short"},
            ),
            event(
                "macro:BLS:PPI",
                type=EventType.MACRO,
                date=TODAY - timedelta(days=1),
                date_status=DateStatus.OCCURRED,
                title="PPI for November 2026 (past macro)",
            ),
            event(
                "expiry:old",
                type=EventType.OPTION_EXPIRY,
                symbol="SOXX",
                date=TODAY + timedelta(days=2),
                title="Old contract expiry",
                payload={"held": False},
            ),
        ]
    )


def finding(fid: str, **kw) -> Finding:
    base = dict(
        id=fid,
        run_id="run1",
        created_at=datetime(2026, 12, 1, 14, 0, tzinfo=UTC),
        agent="holding_risk",
        kind=FindingKind.RISK,
        severity=Severity.WARNING,
        title=f"Finding {fid}",
        body="Concentrated. <script>alert(1)</script> See [filing](https://www.sec.gov/x).",
        instrument_keys=["GOOG"],
    )
    base.update(kw)
    return Finding(**base)


def spec(
    metric: Metric = Metric.RELATIVE_RETURN, start: date = date(2026, 11, 1), days: int = 30, **kw
) -> VerificationSpec:
    base = dict(
        metric=metric,
        subject="GOOG",
        benchmark="QQQ",
        comparator=Comparator.LT,
        threshold=-0.05,
        horizon_days=days,
        start_date=start,
        statement="GOOG trails QQQ by more than 5% within 30 days",
    )
    base.update(kw)
    return VerificationSpec(**base)


def save_run_with_facts(store: Store, run_id: str = "run1", **section) -> None:
    store.save_run(
        Run(
            id=run_id,
            kind=RunKind.WEEKLY,
            status=RunStatus.OK,
            started_at=datetime(2026, 12, 1, 12, 0, tzinfo=UTC),
            finished_at=datetime(2026, 12, 1, 12, 5, tzinfo=UTC),
            as_of=date(2026, 11, 30),
        )
    )
    portfolio = PortfolioFacts(
        account_label="Account 1",
        as_of=date(2026, 11, 30),
        base_currency="USD",
        net_liquidation=100_000.0,
        cash=38_000.0,
        cash_weight=0.38,
        gross_position_value=62_000.0,
        positions=[
            PositionRow(
                key="GOOG",
                symbol="GOOG",
                asset_class="stock",
                quantity=100,
                price=240.0,
                market_value=24_000.0,
                weight=0.24,
            )
        ],
    )
    facts = ReviewFacts(
        run_id=run_id,
        kind="weekly",
        as_of=date(2026, 11, 30),
        generated_at=datetime(2026, 12, 1, 12, 4, tzinfo=UTC),
        language="en",
        portfolio=portfolio,
        **section,
    )
    store.save_facts(run_id, facts.model_dump(mode="json"))


def thesis(tid: str = "t1", symbol: str = "GOOG", **kw) -> Thesis:
    base = dict(
        id=tid,
        symbol=symbol,
        created_at=datetime(2026, 1, 5, tzinfo=UTC),
        updated_at=datetime(2026, 1, 5, tzinfo=UTC),
        start_date=date(2026, 1, 5),
        summary="Search cash flows fund **AI** spending.",
        pillars=["Search share holds"],
        invalidation=[
            InvalidationCondition(
                id="c1",
                description="Falls 25% from the high",
                kind=ConditionKind.QUANT,
                metric=QuantMetric.DRAWDOWN_FROM_HIGH,
                comparator="lt",
                threshold=-0.25,
            ),
            InvalidationCondition(
                id="c2", description="Loses search share", kind=ConditionKind.QUALITATIVE
            ),
        ],
    )
    base.update(kw)
    return Thesis(**base)


# -- catalogue -----------------------------------------------------------------------------


def test_activity_catalogue_defines_the_same_keys_in_both_languages():
    catalog = Catalog()
    areas = catalog.areas()
    assert set(areas["activity"]) == {"en", "zh"}
    assert areas["activity"]["en"] == areas["activity"]["zh"]
    assert "activity" not in catalog.mismatches()


def test_router_is_registered():
    assert activity.router in ROUTERS


# -- pure helpers ----------------------------------------------------------------------------


def test_holdings_group_by_market_symbol_and_sort_by_weight():
    rows = activity.holdings_of(snapshot())
    assert [h.symbol for h in rows] == ["SGOV", "GOOG", "SOXX"]
    soxx = rows[2]
    assert soxx.weight == pytest.approx((9_000 - 1_000) / 100_000)  # shares plus the short put
    assert rows[1].name == "Alphabet Inc."
    assert activity.holdings_of(None) == []


def test_key_symbol_reads_every_instrument_key_form():
    assert activity.key_symbol("GOOG") == "GOOG"
    assert activity.key_symbol("SOXX 270115P00200000") == "SOXX"
    assert activity.key_symbol("future:ES") == "ES"
    assert activity.key_symbol("CASH.USD") is None


def test_usage_rows_sum_per_backend_and_flag_missing_numbers():
    calls = [
        LLMCallRecord(
            id="a",
            agent="events",
            backend="anthropic",
            model="m1",
            started_at=NOW,
            duration_s=10.0,
            ok=True,
            input_tokens=1000,
            output_tokens=200,
            cost_usd=0.01,
        ),
        LLMCallRecord(
            id="b",
            agent="critic",
            backend="anthropic",
            model="m1",
            started_at=NOW,
            duration_s=5.5,
            ok=True,
            attempts=2,
            input_tokens=500,
            output_tokens=100,
        ),
        LLMCallRecord(
            id="c",
            agent="hedge",
            backend="codex",
            started_at=NOW,
            duration_s=3.0,
            ok=False,
            error="timeout",
        ),
    ]
    rows = activity.usage_rows(calls)
    assert [(r.backend, r.calls, r.failed) for r in rows] == [("anthropic", 2, 0), ("codex", 1, 1)]
    a = rows[0]
    assert (a.input_tokens, a.output_tokens, a.attempts) == (1500, 300, 3)
    assert a.cost_usd == pytest.approx(0.01) and a.cost_partial and not a.tokens_partial
    assert a.seconds == pytest.approx(15.5)
    assert rows[1].input_tokens is None and rows[1].tokens_partial


# -- events ------------------------------------------------------------------------------------


def _stat(html: str, label: str) -> str:
    """The value of the key-figure tile with ``label``."""
    match = re.search(
        rf'<span class="stat-label">{re.escape(label)}</span><span class="stat-value">(.*?)</span>',
        html,
    )
    assert match, f"no tile {label}"
    return match.group(1)


def visible(html: str) -> str:
    """The text of the page's main content."""
    main = html.split("<main", 1)[1].split("</main>", 1)[0]
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", main))


def _section(html: str, heading: str) -> str:
    start = html.index(heading)
    end = html.find("<section", start)
    return html[start : end if end != -1 else len(html)]


def test_events_page_orders_a_day_by_holding_weight(client, engine):
    store = engine.store
    store.save_statement(BrokerStatement(snapshot=snapshot()))
    seed_events(store)
    html = client.get("/events").text
    upcoming = _section(html, "Next 14 days")
    # One day, three events: GOOG (24%) before SOXX (8%) before the market-wide CPI.
    assert upcoming.index("GOOG earnings") < upcoming.index("SOXX goes ex-dividend")
    assert upcoming.index("SOXX goes ex-dividend") < upcoming.index("CPI for November 2026")
    assert "AAPL earnings" not in html  # not held
    assert "Old contract expiry" not in html  # contract no longer held
    assert "After the close" in upcoming and "flag-estimated" in upcoming
    assert "24.0%" in upcoming and "8.0%" in upcoming
    assert 'href="https://www.bls.gov/schedule/cpi.htm" rel="noopener noreferrer"' in upcoming
    recent = _section(html, "Last 7 days")
    # Most severe first: the high 8-K, the medium stress signal, the low insider trade.
    assert recent.index("GOOG filed an 8-K") < recent.index("High-yield spread elevated")
    assert recent.index("High-yield spread elevated") < recent.index("Director sold")
    assert "items 2.02, 5.02" in recent
    assert "flag-not_evaluated" in recent
    assert "PPI for November 2026" not in html  # a past macro release is not news here


def test_events_filters_by_holding_and_type(client, engine):
    engine.store.save_statement(BrokerStatement(snapshot=snapshot()))
    seed_events(engine.store)
    html = client.get("/events?symbol=SOXX").text
    assert "SOXX goes ex-dividend" in html
    assert "GOOG earnings" not in html and "CPI for November" not in html
    html = client.get("/events?type=insider_trade").text
    assert "Director sold" in html and "GOOG filed an 8-K" not in html
    html = client.get("/events?symbol=NOPE&type=bogus").text  # unknown values = no filter
    assert "GOOG earnings" in html


def _seed_gated_events(store: Store) -> None:
    """Rows of consent-gated sources, a retired projection and bill auctions."""
    store.upsert_events(
        [
            event("news:g:1", source="news_google_rss", type=EventType.NEWS, symbol="GOOG",
                  date=TODAY - timedelta(days=1), severity=EventSeverity.MEDIUM,
                  title="GFEED story about Alphabet"),
            event("news:y:1", source="news_yahoo_rss", type=EventType.NEWS, symbol="GOOG",
                  date=TODAY - timedelta(days=2), severity=EventSeverity.MEDIUM,
                  title="YFEED story about Alphabet"),
            event("earn:yahoo:SOXX", source="earnings_yahoo", type=EventType.EARNINGS,
                  symbol="SOXX", date=TODAY + timedelta(days=5), severity=EventSeverity.MEDIUM,
                  title="SOXX earnings from Yahoo"),
            event("dist:yahoo:GOOG", source="distributions_yahoo", type=EventType.DISTRIBUTION,
                  symbol="GOOG", date=TODAY + timedelta(days=6), severity=EventSeverity.LOW,
                  title="GOOG ex-dividend from Yahoo"),
            event("dist:proj:SGOV", source="test", type=EventType.DISTRIBUTION, symbol="SGOV",
                  date=TODAY + timedelta(days=4), severity=EventSeverity.INFO,
                  title="SGOV projected ex-dividend (retired)",
                  payload={"estimated": True, "superseded_by": "dist:real:SGOV"}),
            event("auction:bill:1", source="macro_treasury", type=EventType.MACRO,
                  subtype="AUCTION:BILL", date=TODAY + timedelta(days=2),
                  severity=EventSeverity.LOW, title="13-week bill auction"),
            event("auction:note:1", source="macro_treasury", type=EventType.MACRO,
                  subtype="AUCTION:NOTE", date=TODAY + timedelta(days=2),
                  severity=EventSeverity.LOW, title="10-year note auction"),
        ]
    )  # fmt: skip


def _set_consents(engine: FakeEngine, *, yahoo: bool, news: bool) -> None:
    config = engine.config
    engine.save_config(
        config.model_copy(
            update={
                "marketdata": config.marketdata.model_copy(update={"yahoo_consent": yahoo}),
                "events": config.events.model_copy(update={"news_feeds_consent": news}),
            }
        )
    )


def test_events_hide_rows_of_sources_the_user_has_not_switched_on(client, engine):
    engine.store.save_statement(BrokerStatement(snapshot=snapshot()))
    _seed_gated_events(engine.store)
    _set_consents(engine, yahoo=False, news=False)
    for query in ("", "?market=all", "?symbol=GOOG", "?type=news", "?type=earnings"):
        html = client.get("/events" + query).text
        for title in ("GFEED story", "YFEED story", "SOXX earnings from Yahoo",
                      "GOOG ex-dividend from Yahoo"):  # fmt: skip
            assert title not in html, (query, title)
    # The next-dates table does not take Yahoo dates either.
    nxt = _section(client.get("/events").text, "Next dates")
    assert "Dec 19, 2026" not in nxt and "Dec 20, 2026" not in nxt
    # Switched on: the same rows are shown.
    _set_consents(engine, yahoo=True, news=True)
    html = client.get("/events").text
    assert "GFEED story" in html and "YFEED story" in html
    assert "SOXX earnings from Yahoo" in html and "GOOG ex-dividend from Yahoo" in html
    # Withdrawn again (only the headline switch): headlines go, Yahoo data stays.
    _set_consents(engine, yahoo=True, news=False)
    html = client.get("/events").text
    assert "GFEED story" not in html and "YFEED story" not in html
    assert "SOXX earnings from Yahoo" in html


def test_events_skip_retired_projections_and_bill_auctions_unless_all(client, engine):
    engine.store.save_statement(BrokerStatement(snapshot=snapshot()))
    _seed_gated_events(engine.store)
    html = client.get("/events").text
    assert "SGOV projected ex-dividend" not in html
    assert "13-week bill auction" not in html
    assert "10-year note auction" in html  # coupon auctions stay
    assert "Show 1 minor market event" in html and 'href="/events?market=all"' in html
    shown_all = client.get("/events?market=all").text
    assert "13-week bill auction" in shown_all
    assert "SGOV projected ex-dividend" not in shown_all  # retired rows never come back
    assert "SGOV projected ex-dividend" not in client.get("/events?symbol=SGOV").text
    nxt = _section(html, "Next dates")
    assert "Dec 18, 2026" not in nxt  # the retired projection is not a next date


def test_events_next_dates_from_the_run_respect_consent(client, engine):
    engine.store.save_statement(BrokerStatement(snapshot=snapshot()))
    yahoo_row = event("earn:yahoo:GOOG", source="earnings_yahoo", type=EventType.EARNINGS,
                      symbol="GOOG", date=TODAY + timedelta(days=40),
                      title="GOOG earnings from Yahoo")  # fmt: skip
    save_run_with_facts(
        engine.store,
        events=EventsFacts(next_dates=[yahoo_row.model_dump(mode="json")]),
    )
    _set_consents(engine, yahoo=False, news=False)
    nxt = _section(client.get("/events").text, "Next dates")
    assert "Jan 23, 2027" not in nxt
    _set_consents(engine, yahoo=True, news=False)
    nxt = _section(client.get("/events").text, "Next dates")
    assert "Jan 23, 2027" in nxt


def test_events_source_states_come_from_settings_and_the_last_refresh(client, engine):
    report = RefreshReport(
        started_at=NOW,
        finished_at=NOW,
        today=TODAY,
        window_start=TODAY - timedelta(days=7),
        window_end=TODAY + timedelta(days=14),
        sources=[
            SourceRun(
                name="sec_edgar", status=SourceRunStatus.ERROR, detail="SEC is not reachable"
            ),
            SourceRun(name="macro_fed", status=SourceRunStatus.OK, new_events=3, updated_events=1),
        ],
    )
    engine.store.cache_put(REPORT_CACHE_NAMESPACE, REPORT_CACHE_KEY, report.model_dump(mode="json"))
    html = client.get("/events").text
    sources = _section(html, 'id="sources"')
    sec_row = sources[sources.index('id="source-sec_edgar"') :]
    assert "Failing" in sec_row[:400] and "SEC is not reachable" in sec_row[:600]
    assert ">sec_edgar<" not in sources  # the internal source name is not shown
    fed_row = sources[sources.index('id="source-macro_fed"') :]
    assert "3 new, 1 updated" in fed_row[:600]
    yahoo_row = sources[sources.index('id="source-earnings_yahoo"') :]
    assert "Needs consent" in yahoo_row[:400]  # Yahoo consent is off in the settings
    assert "Not run yet" in sources  # sources the last refresh did not run


def test_events_page_renders_with_no_data_and_shows_the_missing_section(client, engine):
    html = client.get("/events").text
    assert "No events in the next 14 days." in html
    assert "Not refreshed yet" in html
    save_run_with_facts(engine.store, section_errors={"events": "The SEC was not reachable."})
    html = client.get("/events").text
    assert "notice-missing" in html and "The SEC was not reachable." in html


# -- theses ------------------------------------------------------------------------------------


def _with_holdings(engine: FakeEngine) -> None:
    engine.store.save_statement(BrokerStatement(snapshot=snapshot()))


def test_theses_overview_lists_holdings_without_a_thesis_first(client, engine):
    _with_holdings(engine)
    store = engine.store
    store.save_thesis(thesis(review_by=date(2026, 12, 1)))
    store.add_thesis_check(
        ThesisCheck(
            id="k1",
            thesis_id="t1",
            checked_at=NOW,
            verdict=ThesisVerdict.BROKEN,
            conditions=[
                ConditionCheck(
                    condition_id="c1", state=ConditionState.TRIGGERED, observed_value=-0.31
                )
            ],
        )
    )
    store.save_thesis(thesis("t9", "NVDA"))  # active, but NVDA is not held
    html = client.get("/theses").text
    table = html[html.index("<tbody>") :]
    assert table.index("SGOV") < table.index("SOXX") < table.index("GOOG") < table.index("NVDA")
    assert 'href="/theses/new?symbol=SGOV"' in table
    goog = table[table.index("GOOG") :]
    assert "Broken" in goog[:800] and "Review due" in goog[:800]
    nvda = table[table.index("NVDA") :]
    assert "Not held" in nvda[:400] and "Not checked yet" in nvda[:800]

    detail = client.get("/theses/t1").text
    assert "-31.0%" in detail and "Triggered" in detail
    assert "Drawdown from high &lt; -25.0%" in detail
    assert "<strong>AI</strong>" in detail  # the summary is Markdown


def test_create_thesis_with_the_condition_builder(client, engine):
    _with_holdings(engine)
    token = csrf_of(client, "/theses/new?symbol=SOXX")
    form = {
        "csrf_token": token,
        "symbol": "soxx",
        "summary": "Chip demand",
        "pillars": "AI capex\n\n",
        "horizon": "3 years",
        "target_weight": "8",
        "start_date": "2026-12-01",
        "review_by": "2027-06-01",
        "rows": "3",
        "cond-0-kind": "quant",
        "cond-0-metric": "drawdown_from_high",
        "cond-0-comparator": "lt",
        "cond-0-threshold": "-25",
        "cond-0-benchmark": "",
        "cond-0-description": "",
        "cond-1-kind": "qualitative",
        "cond-1-metric": "price",
        "cond-1-comparator": "gt",
        "cond-1-threshold": "",
        "cond-1-description": "Capex guidance is cut",
        "cond-2-kind": "quant",
        "cond-2-metric": "",
        "cond-2-comparator": "",
        "cond-2-threshold": "",
        "cond-2-description": "",
    }
    response = client.post("/theses/new", data=form, follow_redirects=False)
    assert response.status_code == 303
    saved = engine.store.theses(symbol="SOXX")
    assert len(saved) == 1
    th = saved[0]
    assert response.headers["location"] == f"/theses/{th.id}?done=saved"
    assert th.pillars == ["AI capex"] and th.target_weight == pytest.approx(0.08)
    quant, qual = th.invalidation
    assert quant.metric is QuantMetric.DRAWDOWN_FROM_HIGH and quant.threshold == pytest.approx(
        -0.25
    )
    assert quant.description == "Drawdown from high < -25.0%"  # written from the rule
    assert qual.kind is ConditionKind.QUALITATIVE and qual.metric is None  # quant fields ignored
    assert qual.description == "Capex guidance is cut"

    again = client.post("/theses/new", data=form, follow_redirects=False)
    assert again.status_code == 400
    assert "SOXX already has an active thesis" in again.text


def test_thesis_form_reports_problems_in_percent_and_keeps_the_input(client, engine):
    token = csrf_of(client, "/theses/new")
    form = {
        "csrf_token": token,
        "symbol": "GOOG",
        "summary": "",
        "start_date": "2026-12-01",
        "target_weight": "150",
        "rows": "1",
        "cond-0-kind": "quant",
        "cond-0-metric": "drawdown_from_high",
        "cond-0-comparator": "lt",
        "cond-0-threshold": "-150",
        "cond-0-description": "too deep",
    }
    response = client.post("/theses/new", data=form)
    assert response.status_code == 400
    assert "a threshold for Drawdown from high must be between -100% and 0%" in response.text
    assert "The target weight must be a percentage from 0 to 100." in response.text
    assert 'value="-150"' in response.text and 'value="too deep"' in response.text
    assert engine.store.theses(active_only=False) == []
    form.update(target_weight="", **{"cond-0-threshold": "-20"})
    response = client.post("/theses/new", data=form)
    assert response.status_code == 400
    assert "Say in a sentence or two why you hold it." in response.text


def test_add_row_redisplays_the_form_without_saving(client, engine):
    token = csrf_of(client, "/theses/new")
    form = {
        "csrf_token": token,
        "symbol": "GOOG",
        "summary": "x",
        "start_date": "2026-12-01",
        "rows": "1",
        "cond-0-kind": "qualitative",
        "cond-0-description": "first",
        "action": "add_row",
    }
    html = client.post("/theses/new", data=form).text
    assert 'name="rows" value="2"' in html and 'name="cond-1-kind"' in html
    assert 'value="first"' in html
    assert engine.store.theses(active_only=False) == []


def test_edit_keeps_condition_ids_and_threshold_units(client, engine):
    engine.store.save_thesis(thesis())
    html = client.get("/theses/t1/edit").text
    assert 'name="cond-0-id" value="c1"' in html and 'value="-25"' in html
    token = csrf_of(client, "/theses/t1/edit")
    form = {
        "csrf_token": token,
        "summary": "Updated",
        "start_date": "2026-01-05",
        "rows": "2",
        "cond-0-id": "c1",
        "cond-0-kind": "quant",
        "cond-0-metric": "drawdown_from_high",
        "cond-0-comparator": "le",
        "cond-0-threshold": "-30",
        "cond-0-description": "Falls 30%",
        "cond-1-kind": "quant",
        "cond-1-metric": "relative_return_since_start",
        "cond-1-comparator": "lt",
        "cond-1-threshold": "-10",
        "cond-1-benchmark": "qqq",
        "cond-1-description": "",
    }
    response = client.post("/theses/t1/edit", data=form, follow_redirects=False)
    assert response.status_code == 303
    th = engine.store.get_thesis("t1")
    assert th.summary == "Updated" and th.symbol == "GOOG"
    first, second = th.invalidation
    assert first.id == "c1" and first.comparator == "le" and first.threshold == pytest.approx(-0.30)
    assert second.id != "c1" and second.benchmark == "QQQ"
    assert second.threshold == pytest.approx(-0.10)
    assert second.description == "Relative return since start < -10.0% vs QQQ"


def test_deactivate_reactivate_and_delete_with_confirmation(client, engine):
    store = engine.store
    store.save_thesis(thesis())
    store.add_thesis_check(
        ThesisCheck(id="k1", thesis_id="t1", checked_at=NOW, verdict=ThesisVerdict.INTACT)
    )
    token = csrf_of(client, "/theses/t1")
    r = client.post("/theses/t1/deactivate", data={"csrf_token": token}, follow_redirects=False)
    assert r.status_code == 303 and store.get_thesis("t1").active is False
    assert "Inactive (1)" in client.get("/theses").text
    client.post("/theses/t1/reactivate", data={"csrf_token": token})
    assert store.get_thesis("t1").active is True

    confirm = client.get("/theses/t1/delete").text
    assert "Its 1 recorded check goes too" in confirm and 'action="/theses/t1/delete"' in confirm
    assert "This can&#39;t be undone." in confirm
    assert store.get_thesis("t1") is not None  # the GET only asks
    r = client.post("/theses/t1/delete", data={"csrf_token": token}, follow_redirects=False)
    assert r.headers["location"] == "/theses?done=deleted"
    assert store.get_thesis("t1") is None and store.thesis_checks("t1") == []
    assert "Thesis deleted." in client.get("/theses?done=deleted").text


def test_delete_question_without_checks_names_no_count(client, engine):
    engine.store.save_thesis(thesis())
    text = visible(client.get("/theses/t1/delete").text)
    assert "Delete the GOOG thesis?" in text and "This can't be undone." in text.replace(
        "&#39;", "'"
    )
    assert "0 recorded checks" not in text


def test_posts_without_the_csrf_token_are_refused(client, engine):
    engine.store.save_thesis(thesis())
    assert client.post("/theses/t1/delete", data={}).status_code == 403
    assert engine.store.get_thesis("t1") is not None


def test_unknown_ids_are_not_found(client):
    assert client.get("/theses/nope").status_code == 404
    assert client.get("/alerts/nope").status_code == 404
    assert client.get("/theses/bad%20id").status_code == 404


def test_theses_page_renders_with_no_data(client):
    html = client.get("/theses").text
    assert "No theses yet" in html and 'href="/theses/new"' in html


# -- alerts ------------------------------------------------------------------------------------


def seed_findings(store: Store) -> None:
    store.save_findings(
        [
            finding("f1", severity=Severity.CRITICAL, verification=spec()),
            finding(
                "f2",
                kind=FindingKind.EVENT,
                severity=Severity.WATCH,
                instrument_keys=["SOXX 270115P00200000"],
                verification=spec(
                    Metric.MANUAL,
                    subject="SOXX",
                    benchmark=None,
                    comparator=None,
                    threshold=None,
                    statement="SOXX guidance is cut this quarter",
                ),
            ),
            finding("f3", status=FindingStatus.DISMISSED),
            finding("f4", status=FindingStatus.DROPPED_BY_CRITIC, verification=spec()),
        ]
    )


def test_alerts_list_filters_and_shows_verification(client, engine):
    seed_findings(engine.store)
    html = client.get("/alerts").text  # open by default
    assert "Finding f1" in html and "Finding f2" in html
    assert "Finding f3" not in html and "Finding f4" not in html
    assert html.index("Finding f1") < html.index("Finding f2")  # critical first
    assert "GOOG trails QQQ by more than 5% within 30 days" in html
    assert "scored on Dec 1, 2026" not in html and "due Dec 1, 2026" in html
    assert "Needs your mark" in html  # f2 is a manual claim
    html = client.get("/alerts?holding=SOXX").text
    assert "Finding f2" in html and "Finding f1" not in html
    html = client.get("/alerts?status=dropped_by_critic").text
    assert "Finding f4" in html and "/alerts/f4/status" not in html  # no status buttons for it
    html = client.get("/alerts?status=all&kind=event").text
    assert "Finding f2" in html and "Finding f1" not in html
    html = client.get("/alerts?severity=info").text
    assert "No alert matches these filters" in html


def test_alerts_page_with_no_findings(client):
    assert "No alerts yet" in client.get("/alerts?status=all").text


def test_status_change_and_the_critic_drop_is_kept(client, engine):
    seed_findings(engine.store)
    token = csrf_of(client, "/alerts")
    r = client.post(
        "/alerts/f1/status",
        follow_redirects=False,
        data={"csrf_token": token, "status": "acknowledged", "next": "/alerts?kind=risk"},
    )
    assert r.status_code == 303 and r.headers["location"] == "/alerts?kind=risk"
    assert engine.store.get_finding("f1").status is FindingStatus.ACKNOWLEDGED
    r = client.post(
        "/alerts/f1/status",
        follow_redirects=False,
        data={"csrf_token": token, "status": "open", "next": "https://evil.example/"},
    )
    assert r.headers["location"] == "/alerts/f1"  # never redirects off the server
    r = client.post("/alerts/f4/status", data={"csrf_token": token, "status": "open"})
    assert r.status_code == 400
    assert engine.store.get_finding("f4").status is FindingStatus.DROPPED_BY_CRITIC
    r = client.post("/alerts/f1/status", data={"csrf_token": token, "status": "dropped_by_critic"})
    assert r.status_code == 400


def test_manual_outcomes_only_for_claims_code_cannot_score(client, engine):
    seed_findings(engine.store)
    token = csrf_of(client, "/alerts")
    r = client.post(
        "/alerts/f2/outcome",
        follow_redirects=False,
        data={"csrf_token": token, "result": "hit", "note": "Guidance cut on Dec 10"},
    )
    assert r.status_code == 303
    outcome = engine.store.get_outcome("f2")
    assert outcome.result is OutcomeResult.HIT and outcome.scored_by == "user"
    assert outcome.detail == "Guidance cut on Dec 10"
    assert (
        client.post("/alerts/f1/outcome", data={"csrf_token": token, "result": "hit"}).status_code
        == 400
    )
    assert (
        client.post("/alerts/f2/outcome", data={"csrf_token": token, "result": "maybe"}).status_code
        == 400
    )
    # An outcome the scoring code wrote is never overwritten by hand.
    engine.store.save_outcome(
        FindingOutcome(finding_id="f2", scored_at=NOW, result=OutcomeResult.MISS, scored_by="rules")
    )
    assert (
        client.post("/alerts/f2/outcome", data={"csrf_token": token, "result": "hit"}).status_code
        == 400
    )


def fetched_filing_events(*urls: str) -> EventsFacts:
    """The events section of a run whose filings the app fetched from ``urls``."""
    return EventsFacts(
        recent=[
            {"id": f"e{i}", "type": "filing", "title": "8-K", "url": url}
            for i, url in enumerate(urls)
        ]
    )


def test_finding_detail_resolves_evidence_against_the_runs_facts(client, engine):
    save_run_with_facts(engine.store, events=fetched_filing_events("https://www.sec.gov/x"))
    seed_events(engine.store)
    engine.store.save_findings(
        [
            finding(
                "f1",
                verification=spec(),
                confidence=0.7,
                critic_note="Weight is *right*.",
                unverified_numbers=["31%"],
                evidence=[
                    Evidence(
                        kind=EvidenceKind.FACT,
                        ref="portfolio.positions[GOOG].weight",
                        label="Weight",
                        value="24%",
                    ),
                    Evidence(
                        kind=EvidenceKind.FACT,
                        ref="portfolio.positions[AAPL].weight",
                        label="Ghost",
                    ),
                    Evidence(kind=EvidenceKind.FACT, ref="settings.benchmark", label="Benchmark"),
                    Evidence(kind=EvidenceKind.DOCUMENT, ref="https://www.sec.gov/x", label="8-K"),
                    Evidence(
                        kind=EvidenceKind.DOCUMENT, ref="javascript:alert(1)", label="Bad link"
                    ),
                    Evidence(kind=EvidenceKind.EVENT, ref=Event.id_for("sec:0001"), label="Filing"),
                ],
            )
        ]
    )
    html = client.get("/alerts/f1").text
    assert "&lt;script&gt;" in html and "<script>alert" not in html
    assert 'href="https://www.sec.gov/x" rel="noopener noreferrer"' in html
    # The evidence check: each reference resolved against the run's facts.
    check = html.split('id="evidence-check-h"', 1)[1].split("</section>", 1)[0]
    assert "javascript:alert" not in check.split("Bad link")[1].split("</tr>")[0].replace(
        '<code class="ev-ref">javascript:alert(1)</code>', ""
    )
    weight_row = check[check.index(">Weight") :].split("</tr>")[0]
    assert "24%" in weight_row and "24.0%" in weight_row and "0.24" not in weight_row
    ghost_row = check[check.index(">Ghost") :].split("</tr>")[0]
    assert "flag-unverified" in ghost_row
    bench_row = check[check.index(">Benchmark") :].split("</tr>")[0]
    assert "SPY" in bench_row and "current setting" in bench_row
    assert "GOOG filed an 8-K" in check  # the event reference, resolved
    unverified = Catalog().t("en", "common.finding.unverified_numbers", numbers="31%")
    assert unverified in html  # on the shared alert card
    assert "<em>right</em>" in html  # critic note as Markdown
    assert "70%" in html  # stated confidence
    assert "Not scored yet" in html.split('id="outcome-h"', 1)[1]
    assert 'href="/runs#run-run1"' in html


def test_alert_page_links_only_documents_the_app_fetched(client, engine):
    fetched = "https://www.sec.gov/Archives/edgar/data/1/ex99.htm"
    found = "https://news.example.com/story"  # a page the LLM backend found
    planted = "https://evil.example/login"  # a URL the validator could not resolve
    save_run_with_facts(engine.store, events=fetched_filing_events(fetched))
    body = f"See [the filing]({fetched}), [a story]({found}) and [sign in]({planted})."
    engine.store.save_findings(
        [
            finding(
                "f1",
                body=body,
                evidence=[
                    Evidence(kind=EvidenceKind.DOCUMENT, ref=fetched, label="8-K", resolved=True),
                    Evidence(kind=EvidenceKind.DOCUMENT, ref=found, label="Story", resolved=True),
                    Evidence(
                        kind=EvidenceKind.DOCUMENT, ref=planted, label="Login", resolved=False
                    ),
                ],
            )
        ]
    )
    html = client.get("/alerts/f1").text
    assert html.count(f'href="{fetched}"') == 2  # in the text and in the evidence check
    for url in (found, planted):
        assert f'href="{url}"' not in html
        assert f'<code class="ev-ref">{url}</code>' in html  # the address, as plain text
        assert f"({url})" in html  # and after the link text in the body
    check = html.split('id="evidence-check-h"', 1)[1].split("</section>", 1)[0]
    assert "flag-unverified" in check[check.index(">Login") :].split("</tr>")[0]


def test_alert_page_without_stored_facts_links_no_document(client, engine):
    url = "https://www.sec.gov/x"
    engine.store.save_findings(
        [
            finding(
                "f1",
                evidence=[
                    Evidence(kind=EvidenceKind.DOCUMENT, ref=url, label="8-K", resolved=True)
                ],
            )
        ]
    )
    html = client.get("/alerts/f1").text
    assert f'href="{url}"' not in html
    assert f'<code class="ev-ref">{url}</code>' in html


def _rule_evidence() -> list[Evidence]:
    """Evidence as the rule checks write it: the raw key as the label and the
    number as ``str(value)``."""
    return [
        Evidence(kind=EvidenceKind.FACT, ref="portfolio.positions[GOOG].weight",
                 label="weight", value="0.24", resolved=True),
        Evidence(kind=EvidenceKind.FACT, ref="portfolio.net_liquidation",
                 label="net_liquidation", value="100000", resolved=True),
        Evidence(kind=EvidenceKind.FACT, ref="portfolio.as_of",
                 label="as_of", value="2026-11-30", resolved=True),
    ]  # fmt: skip


def test_evidence_values_are_formatted_by_fact_type(client, engine):
    save_run_with_facts(engine.store)
    engine.store.save_findings([finding("f9", evidence=_rule_evidence())])
    html = client.get("/alerts/f9").text
    weight = html[html.index("<td>Weight ") :].split("</tr>")[0]
    assert "24.0%" in weight and "0.24<" not in weight
    nav_row = html[html.index("<td>Net liquidation ") :].split("</tr>")[0]
    assert "$100,000" in nav_row and "100000<" not in nav_row
    assert "Nov 30, 2026" in html
    assert "net_liquidation <" not in html and ">net_liquidation<" not in html
    engine.config.general.language = "zh"
    html = client.get("/alerts/f9").text
    assert "净清算价值" in html and "24.0%" in html


def test_finding_detail_without_stored_facts_says_so(client, engine):
    engine.store.save_findings(
        [
            finding(
                "f1",
                evidence=[Evidence(kind=EvidenceKind.FACT, ref="portfolio.cash", label="Cash")],
            )
        ]
    )
    html = client.get("/alerts/f1").text
    assert "are not stored" in html and "flag-not_evaluated" in html
    assert "review not found" in html


# -- scorecard ---------------------------------------------------------------------------------


def test_scorecard_with_too_few_and_the_due_list(client, engine):
    store = engine.store
    store.save_findings(
        [
            finding("a", verification=spec()),
            finding("b", verification=spec(), dedupe_key=None),
            finding("c", verification=spec(start=TODAY - timedelta(days=10), days=30)),  # due Jan 3
            finding(
                "d",
                verification=spec(
                    Metric.MANUAL, start=date(2026, 11, 1), days=10, statement="Manual claim"
                ),
            ),  # past due, unscored
            finding("e"),  # not scorable
        ]
    )
    store.save_outcome(
        FindingOutcome(
            finding_id="a",
            scored_at=NOW,
            result=OutcomeResult.HIT,
            detail="GOOG -7.1% vs QQQ -1.2%",
        )
    )
    store.save_outcome(FindingOutcome(finding_id="b", scored_at=NOW, result=OutcomeResult.MISS))
    html = client.get("/alerts/scorecard").text
    assert _stat(html, "Decided") == "2" and "1 hit" in html
    assert _stat(html, "Inconclusive") == "0" and _stat(html, "Pending") == "2"
    assert _stat(html, "Hit rate") == "—" and "Too few to judge (2 of 20 decided)" in html
    assert "1 not scorable" in html
    assert "GOOG -7.1% vs QQQ -1.2%" in html
    due = _section(html, "Due dates")
    assert "Jan 3, 2027" in due
    manual = due.split("Needs your mark", 1)[1]
    assert '<span class="badge tone-warn num">1</span>' in manual and 'href="/alerts/d"' in manual
    set_language(engine, "zh")
    html = client.get("/alerts/scorecard").text
    # "无法判定" is the inconclusive outcome; the too-few note must not reuse it.
    assert "样本太少（已判定 2 / 20）" in html and "样本太少，无法判定" not in html


def test_scorecard_lists_overdue_automatic_claims_without_contradiction(client, engine):
    engine.store.save_findings(
        [finding("o", verification=spec(start=date(2026, 10, 1), days=30, statement="Past claim"))]
    )
    due = _section(client.get("/alerts/scorecard").text, "Due dates")
    assert "Nothing due." not in due
    assert "Past due" in due and 'href="/alerts/o"' in due
    assert "Scored in the next review." in due and "the scoring job" not in due
    engine.config.general.language = "zh"
    due = _section(client.get("/alerts/scorecard").text, "到期日")
    assert "没有待评分的提醒" not in due and "下次复盘" in due and "评分任务" not in due


def test_scorecard_shows_the_rate_and_interval_from_twenty_decided(client, engine):
    store = engine.store
    found, outcomes = [], []
    for i in range(20):
        found.append(finding(f"s{i}", verification=spec(), confidence=0.9))
        result = OutcomeResult.HIT if i < 15 else OutcomeResult.MISS
        outcomes.append(FindingOutcome(finding_id=f"s{i}", scored_at=NOW, result=result))
    store.save_findings(found)
    for o in outcomes:
        store.save_outcome(o)
    html = client.get("/alerts/scorecard").text
    # 15 of 20: 75%; Wilson 90% interval by hand: centre 0.7202, half-width 0.1524.
    assert _stat(html, "Hit rate") == "75%" and "90% range 57%–87%" in html
    # Brier: 15 * 0.01 + 5 * 0.81 = 4.2, over 20 = 0.210.
    assert '<span class="stat-value">0.210</span>' in html
    assert "20 alerts with a stated confidence" in html
    assert "Stated confidence vs outcome" in html  # the reliability table
    assert "Hit rate by kind" in html  # the chart, with its table alternative
    assert "<summary>Table</summary>" in html


def test_scorecard_with_no_findings(client):
    html = client.get("/alerts/scorecard").text
    assert "No scorable alerts yet" in html and "Nothing due." in html


# -- runs ----------------------------------------------------------------------------------------


def test_runs_page_shows_status_problems_and_model_usage(client, engine):
    store = engine.store
    store.save_run(
        Run(
            id="r1",
            kind=RunKind.WEEKLY,
            status=RunStatus.PARTIAL,
            started_at=datetime(2026, 12, 12, 7, 30, tzinfo=UTC),
            finished_at=datetime(2026, 12, 12, 7, 32, 5, tzinfo=UTC),
            as_of=date(2026, 12, 11),
            stage_errors={"events": "SEC is not reachable"},
        )
    )
    store.save_report(
        "r1",
        ReviewReport(
            run_id="r1",
            generated_at=NOW,
            language="en",
            headline="h",
            summary="s",
            findings_total=7,
            findings_dropped_by_critic=2,
            agent_errors={"hedge": "No backend answered"},
        ).model_dump(mode="json"),
    )
    for rec in (
        LLMCallRecord(
            id="a",
            run_id="r1",
            agent="events",
            backend="anthropic",
            model="m1",
            started_at=NOW,
            duration_s=10,
            ok=True,
            input_tokens=1000,
            output_tokens=200,
            cost_usd=0.01,
        ),
        LLMCallRecord(
            id="b",
            run_id="r1",
            agent="critic",
            backend="anthropic",
            model="m1",
            started_at=NOW,
            duration_s=5,
            ok=True,
            input_tokens=500,
            output_tokens=100,
        ),
    ):
        store.log_llm_call(rec)
    html = client.get("/runs").text
    row = html[html.index('id="run-r1"') :]
    assert "Partial" in row and "Weekly" in row
    assert "125 seconds" in row
    assert "2 calls" in row and "1,500 in / 300 out" in row
    assert "$0.01" in row and "flag-partial" in row  # one call reported no cost
    assert "2 problems" in row and "SEC is not reachable" in row and "No backend answered" in row
    assert "7" in row and "(2 dropped)" in row


def test_runs_page_with_no_runs(client):
    assert "No runs yet" in client.get("/runs").text


# -- language --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "/events",
        "/theses",
        "/theses/new",
        "/alerts",
        "/alerts/scorecard",
        "/runs",
        "/theses/t1",
        "/theses/t1/edit",
        "/theses/t1/delete",
        "/alerts/f1",
    ],
)
def test_every_page_renders_in_chinese(client, engine, path):
    _with_holdings(engine)
    seed_events(engine.store)
    save_run_with_facts(engine.store)
    seed_findings(engine.store)
    engine.store.save_thesis(thesis())
    set_language(engine, "zh")
    response = client.get(path)
    assert response.status_code == 200
    assert 'lang="zh-CN"' in response.text


def test_events_heading_follows_the_configured_window(client, engine):
    engine.config.review.events_ahead_days = 60
    html = client.get("/events").text
    assert "Next two weeks" not in html and "next two weeks" not in html
    assert "Next 60 days" in html and "No events in the next 60 days." in html
    engine.config.general.language = "zh"
    html = client.get("/events").text
    assert "两周" not in html
    assert "未来 60 天" in html and "未来 60 天没有事件。" in html
    engine.config.review.events_ahead_days = 1
    engine.config.general.language = "en"
    assert "Next 1 day<" in client.get("/events").text


def test_runs_page_lists_each_stored_run_once(client, engine):
    assert 'id="run-' not in client.get("/runs").text
    save_run_with_facts(engine.store, "run1")
    assert client.get("/runs").text.count('id="run-') == 1
    save_run_with_facts(engine.store, "run2")
    html = client.get("/runs").text
    assert html.count('id="run-') == 2 and "50" not in visible(html)


# -- final round -------------------------------------------------------------------------------


def test_a_date_conflict_from_a_withdrawn_source_is_not_shown(client, engine):
    """The events page reads stored rows through ``events.service.visible_view``:
    a merged earnings row keeps its SEC date, but the "sources disagree" flag
    that only Yahoo caused goes once Yahoo consent is withdrawn."""
    engine.store.save_statement(BrokerStatement(snapshot=snapshot()))
    first, second = TODAY + timedelta(days=5), TODAY + timedelta(days=12)
    engine.store.upsert_events([
        event("earn:GOOG:merged", source="earnings_sec_cadence", type=EventType.EARNINGS,
              symbol="GOOG", date=first, date_status=DateStatus.CONFIRMED,
              title="GOOG earnings (merged)",
              payload={
                  "providers": {
                      "earnings_sec_cadence": {"date": first.isoformat(),
                                               "date_status": "confirmed"},
                      "earnings_yahoo": {"date": second.isoformat(), "date_status": "confirmed"},
                  },
                  "conflict": True,
                  "conflict_dates": {"earnings_sec_cadence": first.isoformat(),
                                     "earnings_yahoo": second.isoformat()},
              }),
    ])  # fmt: skip
    _set_consents(engine, yahoo=True, news=False)
    assert "Sources disagree on the date" in client.get("/events").text
    _set_consents(engine, yahoo=False, news=False)
    html = client.get("/events").text
    assert "GOOG earnings (merged)" in html
    assert "Sources disagree on the date" not in html


def test_events_page_uses_the_events_helpers():
    assert not hasattr(activity, "_CONSENT_GATED")
    assert not hasattr(activity, "source_switched_on")


def _ongoing(fid: str, run_id: str, status: FindingStatus, day: int) -> Finding:
    return finding(fid, run_id=run_id, dedupe_key="risk:GOOG:concentration", status=status,
                   title="GOOG is a large share of the account",
                   created_at=datetime(2026, 12, day, 14, 0, tzinfo=UTC))  # fmt: skip


def test_alerts_show_each_ongoing_issue_once(client, engine):
    engine.store.save_findings([
        _ongoing("old1", "run1", FindingStatus.SUPERSEDED, 1),
        _ongoing("old2", "run2", FindingStatus.SUPERSEDED, 8),
        _ongoing("new3", "run3", FindingStatus.OPEN, 14),
    ])  # fmt: skip
    html = client.get("/alerts").text
    assert html.count("GOOG is a large share of the account") == 1
    assert 'href="/alerts/new3"' in html
    assert 'href="/alerts?status=superseded">Replaced <span class="seg-count num">2</span>' in html
    older = client.get("/alerts?status=superseded").text
    assert 'href="/alerts/old1"' in older and 'href="/alerts/old2"' in older
    assert 'href="/alerts/new3"' not in older
    assert 'action="/alerts/old1/status"' not in older  # the newest copy carries the status
    everything = client.get("/alerts?status=all").text
    assert everything.count("GOOG is a large share of the account") == 3


def test_a_superseded_alert_points_to_the_newest_copy(client, engine):
    engine.store.save_findings([
        _ongoing("old1", "run1", FindingStatus.SUPERSEDED, 1),
        _ongoing("new3", "run3", FindingStatus.OPEN, 14),
    ])  # fmt: skip
    html = client.get("/alerts/old1").text
    assert "A later review replaced this alert" in html
    assert 'href="/alerts/new3"' in html and "Open the newest copy (Dec 14, 2026)" in html
    assert 'action="/alerts/old1/status"' not in html
    token = csrf_of(client, "/alerts/new3")
    response = client.post(
        "/alerts/old1/status", data={"csrf_token": token, "status": "open"},
        follow_redirects=False,
    )  # fmt: skip
    assert response.status_code == 400
    assert engine.store.get_finding("old1").status is FindingStatus.SUPERSEDED
    assert "A later review replaced this alert" not in client.get("/alerts/new3").text


def test_superseded_alerts_in_chinese(client, engine):
    set_language(engine, "zh")
    engine.store.save_findings([_ongoing("old1", "run1", FindingStatus.SUPERSEDED, 1)])
    html = client.get("/alerts?status=superseded").text
    assert "已被取代" in html


def test_estimated_costs_are_badged_and_kept_out_of_the_cost():
    calls = [
        LLMCallRecord(id="a", agent="risk", backend="claude_code", model="m", started_at=NOW,
                      duration_s=2.0, ok=True, cost_usd=0.05, cost_basis="actual"),
        LLMCallRecord(id="b", agent="critic", backend="claude_code", model="m", started_at=NOW,
                      duration_s=2.0, ok=True, cost_usd=0.02, cost_basis="estimate"),
        LLMCallRecord(id="c", agent="editor", backend="claude_code", model="m", started_at=NOW,
                      duration_s=2.0, ok=True, cost_usd=0.01),  # an old row: no basis
    ]  # fmt: skip
    (row,) = activity.usage_rows(calls)
    assert row.cost_usd == pytest.approx(0.06)
    assert row.estimated_cost_usd == pytest.approx(0.02)
    assert row.cost_partial


def test_runs_page_shows_estimates_with_the_badge(client, engine):
    engine.store.save_run(
        Run(id="run9", kind=RunKind.WEEKLY, status=RunStatus.OK, started_at=NOW,
            finished_at=NOW + timedelta(minutes=2))
    )  # fmt: skip
    engine.store.log_llm_call(
        LLMCallRecord(id="e1", run_id="run9", agent="risk", backend="codex", started_at=NOW,
                      duration_s=4.0, ok=True, cost_usd=0.0234, cost_basis="estimate")
    )  # fmt: skip
    html = client.get("/runs").text
    usage = html.split('id="run-run9"')[1].split("</details>")[0]
    cost = re.sub(r"\s+", " ", usage.split("</tr>")[1].split("<td")[4])
    assert "$0.02" in cost and ">est.<" in cost
    assert "Estimated from token counts" in cost  # the badge says what it is
    assert not re.search(r'num"> \$0\.02', cost)  # never shown as a reported cost


def test_agent_links_are_clickable_only_for_document_evidence(client, engine):
    save_run_with_facts(engine.store, events=fetched_filing_events("https://www.sec.gov/f"))
    engine.store.save_findings([
        finding("w1", body="See [the filing](https://www.sec.gov/f) and [a blog](https://blog.example/x).",
                critic_note="Compare [this](https://other.example/y).",
                evidence=[Evidence(kind=EvidenceKind.DOCUMENT, ref="https://www.sec.gov/f",
                                   label="filing", resolved=True)]),
    ])  # fmt: skip
    html = client.get("/alerts/w1").text
    assert 'href="https://www.sec.gov/f" rel="noopener noreferrer"' in html
    assert 'href="https://blog.example/x"' not in html and "(https://blog.example/x)" in html
    assert 'href="https://other.example/y"' not in html


def test_unconfirmed_web_pages_are_labelled(client, engine):
    save_run_with_facts(engine.store)
    engine.store.save_findings([
        finding("w2", severity=Severity.INFO,
                body="Reports say supply is tight. Web page only: the LLM backend did not "
                     "report its sources, so the app could not confirm this page.",
                evidence=[Evidence(kind=EvidenceKind.DOCUMENT, ref="https://news.example/a",
                                   label="article", resolved=True)]),
        finding("w3", body="A plain alert.",
                evidence=[Evidence(kind=EvidenceKind.DOCUMENT, ref="https://news.example/b",
                                   label="article", resolved=True)]),
    ])  # fmt: skip
    html = client.get("/alerts/w2").text
    assert "Unconfirmed web page" in html
    # Labelled, and shown as plain text: never a link.
    assert 'href="https://news.example/a"' not in html
    assert '<code class="ev-ref">https://news.example/a</code>' in html
    assert "Unconfirmed web page" not in client.get("/alerts/w3").text


def test_thesis_check_rationale_links_are_plain_text(client, engine):
    engine.store.save_thesis(thesis())
    engine.store.add_thesis_check(
        ThesisCheck(id="ck9", thesis_id="t1", checked_at=NOW, checked_by="thesis",
                    verdict=ThesisVerdict.INTACT,
                    rationale="Still fine, see [here](https://blog.example/z).")
    )  # fmt: skip
    html = client.get("/theses/t1").text
    assert "Still fine" in html and 'href="https://blog.example/z"' not in html
