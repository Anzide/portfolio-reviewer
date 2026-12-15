"""Facts assembly: hand-checked pieces and the section independence."""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest
from test_engine import (
    ACCOUNT,
    AS_OF,
    INFO,
    NOW,
    FakeProvider,
    make_snapshot,
    offline_http,
)

import portfolio_reviewer.review.facts as facts_module
from portfolio_reviewer.config import Config
from portfolio_reviewer.marketdata.base import FxRate, PriceSeries, Provenance, SecurityInfo
from portfolio_reviewer.marketdata.service import FxSeries, MarketData
from portfolio_reviewer.models import (
    AccountSummary,
    AccountTraits,
    AssetClass,
    Instrument,
    PortfolioSnapshot,
    Position,
)
from portfolio_reviewer.review.facts import (
    NEUTRAL_ACCOUNT_ID,
    FactsContext,
    MarketInputs,
    _hedge_expiry,
    account_label,
    account_profile,
    build_facts,
    clean_json,
    gather_market_inputs,
    load_classification,
    portfolio_facts,
    position_changes,
    price_plan,
    risk_params,
)
from portfolio_reviewer.review.models import ChangeKind
from portfolio_reviewer.store.db import Store

GENERATED = datetime(2026, 12, 12, 15, 0, tzinfo=UTC)


def pos(symbol: str, qty: float, mark: float, cls: AssetClass = AssetClass.STOCK, **kw) -> Position:
    return Position(
        instrument=Instrument(symbol=symbol, asset_class=cls),
        quantity=qty,
        mark_price=mark,
        market_value=qty * mark,
        market_value_base=qty * mark,
        **kw,
    )


def snap(positions: list[Position], cash: float = 0.0, as_of: date = AS_OF) -> PortfolioSnapshot:
    nav = cash + sum(p.market_value_base for p in positions)
    return PortfolioSnapshot(
        account_id=ACCOUNT,
        as_of=as_of,
        source="test",
        positions=positions,
        summary=AccountSummary(net_liquidation=nav, cash=cash),
    )


def context(snapshot: PortfolioSnapshot, **kw) -> FactsContext:
    base = dict(
        snapshot=snapshot,
        previous=None,
        trades=[],
        cash_transactions=[],
        theses=[],
        thesis_last_reviewed={},
        events_upcoming=[],
        events_recent=[],
        events_window=[],
        event_sources=[],
        findings_history=[],
        outcomes_history=[],
        prior_hedging=None,
        known_accounts=[snapshot.account_id],
    )
    base.update(kw)
    return FactsContext(**base)


# -- small pieces ----------------------------------------------------------------------


def test_position_changes_by_kind():
    before = snap([pos("AAA", 10, 1), pos("BBB", 10, 1), pos("CCC", 10, 1), pos("DDD", 5, 1)])
    after = snap([pos("AAA", 15, 1), pos("BBB", 4, 1), pos("DDD", -5, 1), pos("EEE", 1, 1)])
    changes = {c.key: c for c in position_changes(after, before)}
    assert changes["AAA"].kind is ChangeKind.INCREASED
    assert (changes["AAA"].quantity_before, changes["AAA"].quantity_after) == (10, 15)
    assert changes["BBB"].kind is ChangeKind.REDUCED
    assert changes["CCC"].kind is ChangeKind.CLOSED and changes["CCC"].quantity_after == 0
    assert changes["DDD"].kind is ChangeKind.OPENED  # long 5 -> short 5: a new direction
    assert changes["EEE"].kind is ChangeKind.OPENED and changes["EEE"].quantity_before == 0
    assert len(changes) == 5


def test_account_label_and_scrubbing():
    assert account_label("U2", ["U1", "U2"], "en") == "Account 2"
    assert account_label("U0", ["U1", "U2"], "zh") == "账户 1"
    cleaned = clean_json(
        {"a": float("nan"), "b": [float("inf"), 1.5], "c": f"key cash:{ACCOUNT}"},
        [(ACCOUNT, NEUTRAL_ACCOUNT_ID)],
    )
    assert cleaned == {"a": None, "b": [None, 1.5], "c": "key cash:account-1"}


def test_portfolio_facts_rows_by_hand():
    goog = pos(
        "GOOG", 10, 100.0, cost_basis_price=80.0, cost_basis_money=800.0, unrealized_pnl=200.0
    )
    snapshot = snap([goog], cash=1000.0)  # net liquidation 2,000
    idx = pd.bdate_range(end=pd.Timestamp(AS_OF), periods=23, name="date")
    values = [80.0] + [88.0] + [95.0] * 19 + [100.0, 110.0]
    frame = pd.DataFrame({"close": values, "adj_close": values, "volume": 1.0}, index=idx)
    inputs = MarketInputs(
        series={
            "GOOG": PriceSeries(
                symbol="GOOG", frame=frame, provenance=Provenance(source="t", fetched_at=NOW)
            )
        }
    )
    facts = portfolio_facts(snapshot, None, inputs, "Account 1", {"GOOG"})
    row = facts.positions[0]
    assert row.weight == pytest.approx(0.5) and facts.cash_weight == pytest.approx(0.5)
    assert row.unrealized_pct == pytest.approx(0.25)  # 200 / 800
    assert row.return_1d == pytest.approx(0.10)  # 110 / 100 - 1
    assert row.return_1m == pytest.approx(0.25)  # 110 / 88 - 1, 21 sessions back
    assert row.has_thesis and row.asset_class == "stock"
    assert facts.gross_position_value == pytest.approx(1000.0)


def test_price_plan_windows_and_symbols():
    snapshot = snap([pos("NVDA", 1, 100.0), pos("SGOV", 1, 100.0, AssetClass.ETF)])
    inputs = MarketInputs()
    md = MarketData(
        Store(":memory:"), Config(), offline_http(), [FakeProvider()], clock=lambda: NOW
    )
    load_classification(snapshot, md, inputs)
    assert inputs.targets["NVDA"].sector_etf == "SOXX"
    assert inputs.targets["SGOV"].cash_like
    plan = price_plan(snapshot, inputs, Config(), AS_OF)
    assert plan.long_start == date(2006, 12, 11)  # 20 years of history by default
    for sym in ("NVDA", "SGOV", "SPY", "IEF", "UUP", "GLD", "USO", "SOXX", "BIL"):
        assert sym in plan.long_symbols
    assert "QQQ" in plan.short_symbols and "SQQQ" in plan.short_symbols
    assert not set(plan.short_symbols) & set(plan.long_symbols)
    assert plan.short_start == AS_OF - timedelta(days=3 * 366)
    config = Config()
    config.hedging.enabled = False
    assert price_plan(snapshot, inputs, config, AS_OF).short_symbols == []


def test_hedge_expiry_prefers_standard_monthly_near_90_days():
    # 2027-02-19 (70 days, monthly), 2027-03-12 (91 days, weekly), 2027-03-19 (98, monthly)
    expiries = [date(2027, 1, 8), date(2027, 2, 19), date(2027, 3, 12), date(2027, 3, 19)]
    assert _hedge_expiry(expiries, AS_OF) == date(2027, 3, 19)
    assert _hedge_expiry([date(2027, 1, 8)], AS_OF) is None


# -- whole facts -----------------------------------------------------------------------


def test_facts_without_prices_report_missing_sections_in_chinese():
    config = Config()
    config.general.language = "zh"
    snapshot = make_snapshot()
    info = {
        s: SecurityInfo(symbol=s, provenance=Provenance(source="t", fetched_at=NOW), **INFO[s])
        for s in INFO
    }
    facts = build_facts(
        context(snapshot), MarketInputs(info=info), config, run_id="r1", kind="manual",
        generated_at=GENERATED,
    )  # fmt: skip
    assert facts.portfolio.account_label == "账户 1"
    assert facts.exposure is not None  # needs no prices
    option = facts.exposure["options"]["lines"][0]
    # No price history: spot comes from the held NVDA shares, volatility from the mark.
    assert option["spot_source"] == "position_mark" and option["vol_source"] == "mark_implied"
    assert facts.risk is None
    assert facts.section_errors["risk"] == "未能计算：基准 SPY 没有价格历史。"
    assert facts.factors is None and "SPY" in facts.section_errors["factors"]
    assert facts.scenarios is None and "因子模型" in facts.section_errors["scenarios"]
    assert facts.housekeeping is not None and facts.scorecard is not None
    assert any("没有价格历史" in n for n in facts.data_notes)
    assert ACCOUNT not in json.dumps(facts.model_dump(mode="json"))


def test_facts_from_market_inputs_and_weights_fallback(monkeypatch):
    config = Config()
    snapshot = make_snapshot()
    md = MarketData(Store(":memory:"), config, offline_http(), [FakeProvider()], clock=lambda: NOW)
    inputs = gather_market_inputs(snapshot, md, config, AS_OF)
    assert set(inputs.holdings) == {"SOXX"} and inputs.option_quotes
    assert inputs.risk_free == pytest.approx(0.043)

    def broken(*args, **kwargs):
        raise ValueError("synthetic")

    monkeypatch.setattr(facts_module, "compute_exposure", broken)
    facts = build_facts(
        context(snapshot), inputs, config, run_id="r2", kind="weekly", generated_at=GENERATED
    )
    assert facts.exposure is None and "ValueError" in facts.section_errors["exposure"]
    assert any("market-value weights" in n for n in facts.data_notes)
    nav = snapshot.net_liquidation
    weights = {p["symbol"]: p["weight"] for p in facts.risk["positions"]}
    # Market-value weights; the option is left out, so NVDA is its shares only.
    assert weights["NVDA"] == pytest.approx(snapshot.positions[0].market_value_base / nav)
    assert weights["SOXX"] == pytest.approx(snapshot.positions[2].market_value_base / nav)
    assert facts.factors is not None and facts.scenarios is not None
    assert math.isclose(facts.portfolio.cash_weight, 20_000.0 / nav)


def test_option_row_keeps_its_own_class_and_name():
    snapshot = make_snapshot()
    info = {
        s: SecurityInfo(symbol=s, provenance=Provenance(source="t", fetched_at=NOW), **INFO[s])
        for s in INFO
    }
    facts = portfolio_facts(snapshot, None, MarketInputs(info=info), "Account 1", set())
    put = next(r for r in facts.positions if r.is_option)
    shares = next(r for r in facts.positions if r.key == "NVDA")
    # The underlying's classification describes the shares, not the contract.
    assert shares.asset_class == "equity" and shares.name == "NVIDIA Corp"
    assert put.asset_class == "option" and put.sector is None
    assert put.name != "NVIDIA Corp" and put.symbol == "NVDA"


def test_failing_return_panel_does_not_stop_the_facts(monkeypatch):
    config = Config()
    snapshot = make_snapshot()
    md = MarketData(Store(":memory:"), config, offline_http(), [FakeProvider()], clock=lambda: NOW)
    inputs = gather_market_inputs(snapshot, md, config, AS_OF)

    def broken(*args, **kwargs):
        raise ValueError("synthetic")

    monkeypatch.setattr(facts_module, "simple_returns", broken)
    facts = build_facts(
        context(snapshot), inputs, config, run_id="r3", kind="weekly", generated_at=GENERATED
    )
    assert facts.exposure is not None and facts.housekeeping is not None
    assert facts.risk is None and "risk" in facts.section_errors
    assert any("ValueError" in n for n in facts.data_notes)


def test_every_known_account_number_is_scrubbed():
    snapshot = make_snapshot()
    other = "U7777777"
    facts = build_facts(
        context(snapshot, known_accounts=[ACCOUNT, other], market_notes=[f"{other} note"]),
        MarketInputs(), Config(), run_id="r4", kind="manual", generated_at=GENERATED,
    )  # fmt: skip
    text = json.dumps(facts.model_dump(mode="json"))
    assert other not in text and ACCOUNT not in text
    assert facts.portfolio.account_label == "Account 2"  # U7777777 sorts first


# -- price and holdings plans, next dates, account notes, sessions ---------------------


class _RecordingProvider(FakeProvider):
    """FakeProvider that also classifies a gold trust and a T-bill fund."""

    EXTRA = {
        "GLD": {
            "name": "Gold trust (synthetic)",
            "quote_type": "ETF",
            "asset_class": "commodity:gold",
        },
        "SGOV": {
            "name": "T-bill fund (synthetic)",
            "quote_type": "ETF",
            "asset_class": "treasury_bills",
        },
    }

    def __init__(self) -> None:
        super().__init__()
        self.holdings_asked: list[str] = []

    def get_security_info(self, symbols):
        out = super().get_security_info(symbols)
        for s in symbols:
            if s in self.EXTRA:
                out[s] = SecurityInfo(
                    symbol=s,
                    provenance=Provenance(source=self.name, fetched_at=NOW),
                    **self.EXTRA[s],
                )
        return out

    def get_holdings(self, fund_symbol):
        self.holdings_asked.append(fund_symbol)
        return super().get_holdings(fund_symbol)


def test_no_holdings_request_for_commodity_trusts_and_cash_like_funds():
    provider = _RecordingProvider()
    md = MarketData(Store(":memory:"), Config(), offline_http(), [provider], clock=lambda: NOW)
    snapshot = snap(
        [
            pos("GLD", 10, 100.0, AssetClass.ETF),
            pos("SGOV", 10, 100.0, AssetClass.ETF),
            pos("SOXX", 10, 100.0, AssetClass.ETF),
        ]
    )
    inputs = MarketInputs()
    load_classification(snapshot, md, inputs)
    assert provider.holdings_asked == ["SOXX"]
    assert not [f for f in md.fetch_failures() if f.capability == "holdings"]
    facts = build_facts(
        context(snapshot), inputs, Config(), run_id="r5", kind="manual", generated_at=GENERATED
    )
    assert not any("GLD" in n and "holdings" in n.lower() for n in facts.data_notes)
    # Without any classification the curated tables still keep GLD out.
    assert facts_module.look_through_meaningless("GLD", None)
    assert facts_module.look_through_meaningless("BIL", None)
    assert not facts_module.look_through_meaningless("SOXX", None)


def test_price_plan_loads_every_standard_scenario_proxy():
    snapshot = snap([pos("GOOG", 1, 100.0)])
    md = MarketData(
        Store(":memory:"), Config(), offline_http(), [FakeProvider()], clock=lambda: NOW
    )
    inputs = MarketInputs()
    load_classification(snapshot, md, inputs)
    plan = price_plan(snapshot, inputs, Config(), AS_OF)
    for sym in ("SPY", "IEF", "UUP", "GLD", "SOXX", "USO"):
        assert sym in plan.long_symbols, sym
    assert set(facts_module.scenario_proxies()) >= {"SPY", "IEF", "UUP", "GLD", "SOXX", "USO"}


def test_semiconductor_shock_is_evaluated_without_semiconductor_holdings():
    config = Config()
    snapshot = snap([pos("GOOG", 100, 100.0)], cash=5_000.0)
    md = MarketData(Store(":memory:"), config, offline_http(), [FakeProvider()], clock=lambda: NOW)
    inputs = gather_market_inputs(snapshot, md, config, AS_OF)
    facts = build_facts(
        context(snapshot), inputs, config, run_id="r6", kind="weekly", generated_at=GENERATED
    )
    assert facts.scenarios is not None, facts.section_errors
    semis = next(
        r
        for r in facts.scenarios["results"]
        if r["id"] == "semis_crash" and r["mode"] == "consistent"
    )
    assert semis["refusal_reason"] != "no_covariance", semis["notes"]
    assert semis["pnl_pct"] is not None


def test_next_event_dates_picks_the_next_earnings_and_ex_date_per_name():
    from portfolio_reviewer.events.models import DateStatus, Event, EventType

    def ev(key, kind, sym, day, status=DateStatus.CONFIRMED, symbols=None):
        return Event.build(
            dedupe_key=key, type=kind, symbol=sym, symbols=symbols or [sym], date=day,
            date_status=status, title=key, source="t",
        )  # fmt: skip

    rows = [
        ev("e1", EventType.EARNINGS, "GOOG", AS_OF + timedelta(days=50)),
        ev("e2", EventType.EARNINGS, "GOOG", AS_OF + timedelta(days=140)),
        ev("e0", EventType.EARNINGS, "GOOG", AS_OF - timedelta(days=1), DateStatus.OCCURRED),
        ev("d1", EventType.DISTRIBUTION, "GOOG", AS_OF + timedelta(days=80)),
        ev("s1", EventType.SEC_FILING, "GOOG", AS_OF + timedelta(days=2)),
        ev("e3", EventType.EARNINGS, "NVDA", AS_OF + timedelta(days=70)),
        ev("x1", EventType.EARNINGS, "AAPL", AS_OF + timedelta(days=3)),  # not held
    ]
    picked = facts_module.next_event_dates(rows, ["GOOG", "NVDA"], AS_OF)
    assert [e.dedupe_key for e in picked] == ["e1", "e3", "d1"]
    facts = build_facts(
        context(make_snapshot(), events_next=picked), MarketInputs(), Config(), run_id="r7",
        kind="manual", generated_at=GENERATED,
    )  # fmt: skip
    assert [e["dedupe_key"] for e in facts.events.next_dates] == ["e1", "e3", "d1"]
    assert facts.events.upcoming == []


def test_margin_and_account_type_notes_are_separate_and_say_why():
    facts = build_facts(
        context(make_snapshot()), MarketInputs(), Config(), run_id="r8", kind="manual",
        generated_at=GENERATED,
    )  # fmt: skip
    margin = [n for n in facts.data_notes if "margin figures" in n]
    assert margin and "IBKR Flex" in margin[0] and "not evaluated" in margin[0]
    assert any("account type" in n for n in facts.data_notes)
    config = Config()
    config.general.language = "zh"
    config.tax.profile = "us_ira"
    zh = build_facts(
        context(make_snapshot()), MarketInputs(), config, run_id="r9", kind="manual",
        generated_at=GENERATED,
    )  # fmt: skip
    assert any("保证金数值" in n and "未评估" in n for n in zh.data_notes)
    # The IRA profile answers the IRA question only; cash or margin is still unknown.
    assert any("账户类型" in n and "设置" in n for n in zh.data_notes)
    config.account.capability = "cash"
    known = build_facts(
        context(make_snapshot()), MarketInputs(), config, run_id="r10", kind="manual",
        generated_at=GENERATED,
    )  # fmt: skip
    assert not any("账户类型" in n for n in known.data_notes)


def _profile_seen(monkeypatch, snapshot: PortfolioSnapshot, config: Config):
    """The AccountProfile build_facts hands to the housekeeping checks."""
    seen = []
    real = facts_module.run_all

    def spy(ctx):
        seen.append(ctx.extras.account)
        return real(ctx)

    monkeypatch.setattr(facts_module, "run_all", spy)
    build_facts(
        context(snapshot), MarketInputs(), config, run_id="acct", kind="manual",
        generated_at=GENERATED,
    )  # fmt: skip
    assert len(seen) == 1
    return seen[0]


def test_account_traits_from_the_broker_reach_housekeeping(monkeypatch):
    traits = AccountTraits(
        capability="margin", is_ira=False, ib_entity="IBLLC-US", customer_type="Individual"
    )
    snapshot = make_snapshot().model_copy(update={"account": traits})
    config = Config()
    config.account.capability = "cash"  # the broker's answer wins
    config.account.is_ira = "yes"
    profile = _profile_seen(monkeypatch, snapshot, config)
    assert (profile.capability, profile.is_ira) == ("margin", False)
    assert (profile.ib_entity, profile.customer_type) == ("IBLLC-US", "Individual")


def test_account_setting_fills_in_only_what_the_broker_leaves_unknown(monkeypatch):
    snapshot = make_snapshot().model_copy(update={"account": AccountTraits(capability="cash")})
    config = Config()
    config.account.capability = "margin"
    config.account.is_ira = "no"
    profile = _profile_seen(monkeypatch, snapshot, config)
    assert (profile.capability, profile.is_ira) == ("cash", False)
    # A CSV snapshot carries no traits: the setting alone answers.
    config.account.is_ira = "yes"
    profile = _profile_seen(monkeypatch, make_snapshot(), config)
    assert (profile.capability, profile.is_ira, profile.ib_entity) == ("margin", True, None)


@pytest.mark.parametrize(
    ("broker", "setting", "tax", "expected"),
    [
        (None, "unknown", "us_taxable", None),
        (None, "unknown", "us_ira", True),
        (False, "unknown", "us_ira", True),  # either one saying IRA is enough
        (None, "no", "us_taxable", False),
        (True, "no", "us_taxable", True),
    ],
)
def test_ira_question_reads_broker_then_setting_then_tax_profile(broker, setting, tax, expected):
    snapshot = make_snapshot().model_copy(update={"account": AccountTraits(is_ira=broker)})
    config = Config()
    config.account.is_ira = setting
    config.tax.profile = tax
    assert account_profile(snapshot, config).is_ira is expected


def test_hedge_session_counts_skip_nyse_holidays():
    params = facts_module.hedge_params(AS_OF)
    assert date(2026, 12, 25) in params.holidays and date(2027, 1, 1) in params.holidays
    assert date(2023, 7, 4) in params.holidays


def test_risk_says_when_no_position_could_be_valued(monkeypatch):
    monkeypatch.setattr(facts_module, "_weights_from_exposure", lambda report: {})
    snapshot = make_snapshot()
    info = {
        s: SecurityInfo(symbol=s, provenance=Provenance(source="t", fetched_at=NOW), **INFO[s])
        for s in INFO
    }
    facts = build_facts(
        context(snapshot), MarketInputs(info=info), Config(), run_id="r10", kind="manual",
        generated_at=GENERATED,
    )  # fmt: skip
    assert "no position could be valued" in facts.section_errors["risk"]
    assert "only cash" not in facts.section_errors["risk"]


# -- review findings, final round ----------------------------------------------------------


def _thesis(symbol: str, start: date, benchmark: str | None = None, active: bool = True):
    from portfolio_reviewer.thesis.models import ConditionKind, InvalidationCondition, Thesis

    conditions = [
        InvalidationCondition(
            id="rel",
            description=f"{symbol} lags {benchmark} by 20%",
            kind=ConditionKind.QUANT,
            metric="relative_return_since_start",
            comparator="lt",
            threshold=-0.20,
            benchmark=benchmark,
        )
    ]
    stamp = datetime(start.year, start.month, start.day, tzinfo=UTC)
    return Thesis(
        id=f"th-{symbol}",
        symbol=symbol,
        created_at=stamp,
        updated_at=stamp,
        start_date=start,
        summary="Synthetic thesis.",
        invalidation=conditions,
        active=active,
    )


def test_price_plan_loads_thesis_symbols_and_benchmarks_from_the_thesis_start():
    snapshot = snap([pos("GOOG", 1, 100.0)])
    inputs = MarketInputs()
    config = Config()
    config.hedging.enabled = False
    config.marketdata.history_years = 2  # long window starts 2024-12-11
    theses = [
        _thesis("GOOG", date(2021, 3, 1), benchmark="VGT"),  # VGT: never otherwise loaded
        _thesis("AAA", date(2026, 6, 1), benchmark="QQQ"),  # AAA: no longer held
        _thesis("OLD", date(2020, 1, 2), benchmark="XLK", active=False),  # inactive: ignored
    ]
    plan = price_plan(snapshot, inputs, config, AS_OF, theses=theses)
    windows = plan.windows()
    starts = {sym: start for syms, start in windows for sym in syms}
    # Every symbol appears in exactly one request.
    assert sum(len(syms) for syms, _ in windows) == len(starts)
    for sym in ("GOOG", "VGT"):
        assert starts[sym] <= date(2021, 3, 1), sym
    for sym in ("AAA", "QQQ"):
        assert starts[sym] <= date(2026, 6, 1), sym
    assert "XLK" not in starts and "OLD" not in starts
    assert starts["SPY"] == plan.long_start == date(2024, 12, 11)


def test_price_plan_extends_the_short_hedge_window_for_an_older_thesis_benchmark():
    snapshot = snap([pos("GOOG", 1, 100.0)])
    plan = price_plan(
        snapshot, MarketInputs(), Config(), AS_OF, theses=[_thesis("GOOG", date(2022, 1, 3), "QQQ")]
    )
    assert "QQQ" not in plan.short_symbols  # the 3-year window starts 2023-12-09
    starts = {sym: start for syms, start in plan.windows() for sym in syms}
    assert starts["QQQ"] <= date(2022, 1, 3)


def test_relative_return_thesis_against_an_unheld_benchmark_is_evaluated():
    config = Config()
    config.hedging.enabled = False
    snapshot = snap([pos("GOOG", 100, 100.0)], cash=5_000.0)
    md = MarketData(Store(":memory:"), config, offline_http(), [FakeProvider()], clock=lambda: NOW)
    thesis = _thesis("GOOG", date(2025, 3, 3), benchmark="VGT")
    inputs = MarketInputs()
    load_classification(snapshot, md, inputs)
    facts_module.load_prices(snapshot, md, inputs, config, AS_OF, theses=[thesis])
    facts = build_facts(
        context(snapshot, theses=[thesis]), inputs, config, run_id="r9", kind="weekly",
        generated_at=GENERATED,
    )  # fmt: skip
    check = facts.theses.items[0].check
    state = check["conditions"][0]
    assert state["state"] != "unknown", state
    assert state["observed_value"] is not None


def test_option_rows_do_not_show_the_underlying_return_as_their_own():
    put = Position(
        instrument=Instrument(
            symbol="GOOG  270319P00090000",
            asset_class=AssetClass.OPTION,
            underlying_symbol="GOOG",
            multiplier=100.0,
            expiry=date(2027, 3, 19),
            strike=90.0,
        ),
        quantity=1,
        mark_price=2.0,
        market_value=200.0,
        market_value_base=200.0,
    )
    snapshot = snap([pos("GOOG", 10, 110.0), put], cash=1000.0)
    idx = pd.bdate_range(end=pd.Timestamp(AS_OF), periods=23, name="date")
    values = [80.0] + [88.0] + [95.0] * 19 + [100.0, 110.0]
    frame = pd.DataFrame({"close": values, "adj_close": values, "volume": 1.0}, index=idx)
    inputs = MarketInputs(
        series={
            "GOOG": PriceSeries(
                symbol="GOOG", frame=frame, provenance=Provenance(source="t", fetched_at=NOW)
            )
        }
    )
    rows = {r.key: r for r in portfolio_facts(snapshot, None, inputs, "Account 1", set()).positions}
    assert rows["GOOG"].return_1d == pytest.approx(0.10)
    option = rows[put.instrument.key]
    assert option.return_1d is None and option.return_1m is None


# -- FX and non-positive net liquidation ------------------------------------------------


class FxMarket:
    """Only what load_fx_rates asks for: EUR quoted per one USD."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, list[str], date, date]] = []

    def fx_rates(self, base, quotes, start, end):
        self.asked.append((base, list(quotes), start, end))
        rates = [
            FxRate(date=AS_OF - timedelta(days=1), base=base, quote="EUR", rate=0.8),
            FxRate(date=AS_OF, base=base, quote="EUR", rate=0.5),
        ]
        prov = Provenance(source="frankfurter", fetched_at=NOW)
        return {"EUR": FxSeries(base=base, quote="EUR", rates=rates, provenance=prov)}


def _eur_series(symbol: str) -> PriceSeries:
    idx = pd.bdate_range(end=pd.Timestamp(AS_OF), periods=3, name="date")
    frame = pd.DataFrame({"close": 1.0, "adj_close": 1.0, "volume": 1.0}, index=idx)
    prov = Provenance(source="t", fetched_at=NOW)
    return PriceSeries(symbol=symbol, currency="EUR", frame=frame, provenance=prov)


def test_fx_rates_are_loaded_as_base_currency_per_unit_of_each_foreign_currency():
    sap = pos("SAP", 10, 200.0).model_copy(
        update={
            "instrument": Instrument(symbol="SAP", asset_class=AssetClass.STOCK, currency="EUR")
        }
    )
    snapshot = snap([sap, pos("GOOG", 10, 100.0)])
    inputs = MarketInputs(series={"SAP": _eur_series("SAP")})
    market = FxMarket()
    facts_module.load_fx_rates(snapshot, market, inputs, AS_OF)
    assert [(b, q) for b, q, *_ in market.asked] == [("USD", ["EUR"])]
    assert market.asked[0][2] == AS_OF - timedelta(days=3 * 366)
    eur = inputs.fx_rates["EUR"]
    # 0.8 EUR per USD is 1.25 USD per EUR.
    assert list(eur.round(6)) == [1.25, 2.0]
    assert eur.index[-1] == pd.Timestamp(AS_OF)


def test_no_fx_request_when_every_price_is_in_the_base_currency():
    market = FxMarket()
    inputs = MarketInputs()
    facts_module.load_fx_rates(snap([pos("GOOG", 10, 100.0)]), market, inputs, AS_OF)
    assert market.asked == [] and inputs.fx_rates == {}


def test_risk_and_factors_get_currencies_and_fx_rates(monkeypatch):
    config = Config()
    snapshot = make_snapshot()
    md = MarketData(Store(":memory:"), config, offline_http(), [FakeProvider()], clock=lambda: NOW)
    inputs = gather_market_inputs(snapshot, md, config, AS_OF)
    soxx = inputs.series["SOXX"]
    inputs.series["SOXX"] = soxx.model_copy(update={"currency": "EUR"})
    eur = pd.Series({pd.Timestamp(AS_OF): 1.1})
    inputs.fx_rates["EUR"] = eur
    seen: dict[str, dict] = {}

    def spy(name, real):
        def wrapper(*args, **kwargs):
            seen[name] = kwargs
            return real(*args, **kwargs)

        return wrapper

    monkeypatch.setattr(facts_module, "compute_risk", spy("risk", facts_module.compute_risk))
    monkeypatch.setattr(
        facts_module,
        "estimate_factor_model",
        spy("factors", facts_module.estimate_factor_model),
    )
    build_facts(
        context(snapshot), inputs, config, run_id="fx", kind="weekly", generated_at=GENERATED
    )
    for name in ("risk", "factors"):
        kwargs = seen[name]
        assert kwargs["currencies"]["SOXX"] == "EUR" and kwargs["currencies"]["NVDA"] == "USD"
        assert kwargs["base_currency"] == "USD"
        assert kwargs["fx_rates"]["EUR"] is eur


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_zero_or_negative_net_liquidation_is_explained(lang):
    config = Config()
    config.general.language = lang
    deficit = snap([pos("GOOG", 10, 100.0)], cash=-3000.0)  # net liquidation -2,000
    facts = build_facts(
        context(deficit), MarketInputs(), config, run_id="nlv", kind="manual",
        generated_at=GENERATED,
    )  # fmt: skip
    expected = facts_module._t("section.nlv_not_positive", lang)
    for section in ("exposure", "risk", "factors", "scenarios", "hedging"):
        assert facts.section_errors[section] == expected
    note = facts_module._t("note.nlv_not_positive", lang)
    assert note in facts.data_notes
    assert facts.housekeeping is not None and "housekeeping" not in facts.section_errors
    word = "net liquidation" if lang == "en" else "净清算价值"
    assert word in note and word in expected


def test_related_threshold_never_exceeds_the_cluster_threshold():
    # compute_risk refuses related_correlation > cluster_correlation, and the
    # Settings page accepts any cluster threshold from 0 to 1.
    default = risk_params(Config(), "SPY")
    assert (default.cluster_correlation, default.related_correlation) == (0.70, 0.50)
    low = risk_params(Config(review={"cluster_correlation": 0.3}), "SPY")
    assert (low.cluster_correlation, low.related_correlation) == (0.3, 0.3)
