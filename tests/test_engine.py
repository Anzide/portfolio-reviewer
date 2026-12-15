"""End-to-end tests of the engine on a synthetic portfolio.

Everything external is faked: one market-data provider that serves synthetic
random-walk prices, classification, fund holdings, option chains and a T-bill
yield; one event source; a broker adapter; a scripted LLM. No network, no CLI.
The other review test modules import this world.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import zlib
from datetime import UTC, date, datetime, timedelta
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from portfolio_reviewer.analytics.options import bs_price
from portfolio_reviewer.brokers import BrokerError
from portfolio_reviewer.config import Config
from portfolio_reviewer.engine import Engine, StageFailed
from portfolio_reviewer.events.models import DateStatus, Event, EventSeverity, EventType
from portfolio_reviewer.findings.models import (
    Comparator,
    Evidence,
    EvidenceKind,
    Finding,
    FindingKind,
    FindingStatus,
    Metric,
    OutcomeResult,
    Severity,
    VerificationSpec,
)
from portfolio_reviewer.jobs import JobKind, StageStatus
from portfolio_reviewer.llm.base import LLMResult, Usage, Vendor
from portfolio_reviewer.llm.schema import validate_output
from portfolio_reviewer.marketdata.base import (
    Holding,
    HoldingsSnapshot,
    OptionChain,
    OptionQuote,
    PriceSeries,
    Provenance,
    SecurityInfo,
)
from portfolio_reviewer.models import (
    AccountSummary,
    AssetClass,
    BrokerStatement,
    CashBalance,
    Instrument,
    OptionRight,
    PortfolioSnapshot,
    Position,
    Side,
    Trade,
)
from portfolio_reviewer.net import Http
from portfolio_reviewer.review.models import ReviewFacts, ReviewReport
from portfolio_reviewer.store.db import RunKind, RunStatus
from portfolio_reviewer.thesis.models import ConditionKind, InvalidationCondition, Thesis

AS_OF = date(2026, 12, 11)  # a Friday
NOW = datetime(2026, 12, 12, 15, 0, tzinfo=UTC)  # Saturday: Friday's bars are final
ACCOUNT = "U9876543"  # made up; must never appear in the facts
PUT_EXPIRY = date(2027, 3, 19)  # third Friday of March 2027
HISTORY_START = date(2005, 1, 3)

# Symbol -> (beta to the synthetic market, idiosyncratic daily volatility).
PROFILE: dict[str, tuple[float, float]] = {
    "SPY": (1.0, 0.0),
    "NVDA": (1.8, 0.022),
    "GOOG": (1.1, 0.012),
    "SOXX": (1.5, 0.008),
    "QQQ": (1.15, 0.003),
    "IEF": (-0.15, 0.004),
    "UUP": (-0.05, 0.004),
    "GLD": (0.05, 0.009),
    "USO": (0.4, 0.02),
    "BIL": (0.0, 0.0002),
}


def _bdays() -> pd.DatetimeIndex:
    return pd.bdate_range(HISTORY_START, AS_OF, name="date")


def _market_returns() -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.normal(0.0004, 0.011, len(_bdays()))


def synthetic_prices(symbol: str) -> pd.DataFrame:
    """Deterministic made-up daily bars: ``r = beta * market + noise``."""
    idx = _bdays()
    beta, vol = PROFILE.get(symbol, (0.9, 0.01))
    rng = np.random.default_rng(zlib.crc32(symbol.encode()))
    rets = beta * _market_returns() + rng.normal(0.0, vol, len(idx))
    start = 20.0 + zlib.crc32(symbol.encode()) % 200
    close = start * np.cumprod(1.0 + rets)
    return pd.DataFrame(
        {"close": close, "adj_close": close, "volume": np.full(len(idx), 5_000_000.0)},
        index=idx,
    )


PRICES: dict[str, pd.DataFrame] = {}


def price(symbol: str) -> pd.DataFrame:
    if symbol not in PRICES:
        PRICES[symbol] = synthetic_prices(symbol)
    return PRICES[symbol]


def last_close(symbol: str) -> float:
    return float(price(symbol)["close"].iloc[-1])


def put_strike() -> float:
    return float(round(last_close("NVDA") * 0.9))


INFO: dict[str, dict[str, Any]] = {
    "NVDA": {
        "name": "NVIDIA Corp",
        "quote_type": "EQUITY",
        "asset_class": "equity",
        "sector": "Technology",
        "industry": "Semiconductors",
        "country": "US",
        "cik": "0001045810",
    },
    "GOOG": {
        "name": "Alphabet Inc",
        "quote_type": "EQUITY",
        "asset_class": "equity",
        "sector": "Communication Services",
        "industry": "Internet Content & Information",
        "country": "US",
    },
    "SOXX": {
        "name": "iShares Semiconductor ETF",
        "quote_type": "ETF",
        "asset_class": "equity",
        "fund_category": "Technology",
    },
}


class FakeProvider:
    """Every capability the engine uses, with synthetic data."""

    name = "fake"

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.holdings_missing = False

    def get_daily_bars(self, symbols, start, end):
        self.calls.append("prices")
        out = {}
        for sym in symbols:
            frame = price(sym)
            part = frame[(frame.index >= pd.Timestamp(start)) & (frame.index <= pd.Timestamp(end))]
            if part.empty:
                continue
            out[sym] = PriceSeries(
                symbol=sym,
                frame=part.copy(),
                provenance=Provenance(source=self.name, fetched_at=NOW),
            )
        return out

    def get_security_info(self, symbols):
        self.calls.append("classification")
        return {
            s: SecurityInfo(
                symbol=s, provenance=Provenance(source=self.name, fetched_at=NOW), **INFO[s]
            )
            for s in symbols
            if s in INFO
        }

    def get_holdings(self, fund_symbol):
        self.calls.append("holdings")
        if fund_symbol != "SOXX" or self.holdings_missing:
            return None
        return HoldingsSnapshot(
            fund_symbol="SOXX",
            as_of=AS_OF - timedelta(days=10),
            holdings=[
                Holding(name="NVIDIA Corp", ticker="NVDA", weight=0.10, sector="Technology"),
                Holding(name="Broadcom Inc", ticker="AVGO", weight=0.09, sector="Technology"),
                Holding(name="Advanced Micro Devices", ticker="AMD", weight=0.08),
            ],
            coverage=0.27,
            provenance=Provenance(source=self.name, fetched_at=NOW, flags=[]),
        )

    def list_expiries(self, underlying):
        self.calls.append("expiries")
        return [date(2026, 12, 18), PUT_EXPIRY]

    def get_chain(self, underlying, expiry):
        self.calls.append("chain")
        spot = last_close(underlying)
        t = (expiry - AS_OF).days / 365.0
        quotes = []
        for m in (0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1):
            strike = float(round(spot * m))
            for right in (OptionRight.PUT, OptionRight.CALL):
                fair = bs_price(right, spot, strike, t, 0.4, 0.04)
                quotes.append(
                    OptionQuote(
                        contract_symbol=f"{underlying}{expiry:%y%m%d}{right.value[0].upper()}"
                        f"{round(strike * 1000):08d}",
                        underlying=underlying,
                        expiry=expiry,
                        right=right,
                        strike=strike,
                        bid=round(fair * 0.99, 2),
                        ask=round(fair * 1.01 + 0.01, 2),
                        open_interest=5000,
                        volume=800,
                    )
                )
        return OptionChain(
            underlying=underlying,
            underlying_price=spot,
            expiry=expiry,
            quotes=quotes,
            provenance=Provenance(source=self.name, fetched_at=NOW, as_of=AS_OF),
        )

    def get_actions(self, symbol, start, end):
        self.calls.append("actions")
        return []

    def get_series(self, series_id, start, end):
        self.calls.append("rates")
        idx = pd.bdate_range(start, end, name="date")
        return pd.Series(4.30, index=idx, dtype="float64")


class FakeSource:
    name = "fake_events"
    requires_consent = False
    requires_key = None

    def __init__(self, events=(), error: Exception | None = None):
        self.events = list(events)
        self.error = error
        self.last_notes: list[str] = []
        self.last_partial = False

    def fetch(self, query):
        if self.error is not None:
            raise self.error
        return list(self.events)


NVDA_8K = Event.build(
    dedupe_key="sec:0001045810-26-000099",
    type=EventType.SEC_FILING,
    subtype="8-K:5.02",
    severity=EventSeverity.HIGH,
    symbol="NVDA",
    cik="0001045810",
    date=AS_OF - timedelta(days=1),
    date_status=DateStatus.OCCURRED,
    title="8-K: departure of a director (synthetic)",
    url="https://www.sec.gov/Archives/edgar/data/1045810/000104581026000099/index.htm",
    source="fake_events",
)
GOOG_EARNINGS = Event.build(
    dedupe_key="earn:GOOG:2026-12",
    type=EventType.EARNINGS,
    severity=EventSeverity.MEDIUM,
    symbol="GOOG",
    date=AS_OF + timedelta(days=5),
    date_status=DateStatus.CONFIRMED,
    title="GOOG earnings (synthetic)",
    source="fake_events",
)


def stock(symbol: str, qty: float, asset_class: AssetClass = AssetClass.STOCK) -> Position:
    mark = last_close(symbol)
    return Position(
        instrument=Instrument(symbol=symbol, asset_class=asset_class),
        quantity=qty,
        mark_price=mark,
        market_value=qty * mark,
        market_value_base=qty * mark,
        cost_basis_price=mark * 0.8,
        cost_basis_money=qty * mark * 0.8,
        unrealized_pnl=qty * mark * 0.2,
    )


def nvda_put(qty: float = 2.0) -> Position:
    strike = put_strike()
    mark = round(bs_price(OptionRight.PUT, last_close("NVDA"), strike, 0.27, 0.4, 0.04), 2)
    return Position(
        instrument=Instrument(
            symbol=f"NVDA  {PUT_EXPIRY:%y%m%d}P{round(strike * 1000):08d}",
            asset_class=AssetClass.OPTION,
            multiplier=100.0,
            underlying_symbol="NVDA",
            expiry=PUT_EXPIRY,
            strike=strike,
            right=OptionRight.PUT,
        ),
        quantity=qty,
        mark_price=mark,
        market_value=qty * 100 * mark,
        market_value_base=qty * 100 * mark,
        cost_basis_price=mark,
        cost_basis_money=qty * 100 * mark,
        unrealized_pnl=0.0,
    )


def make_snapshot(as_of: date = AS_OF, nvda_qty: float = 300.0) -> PortfolioSnapshot:
    positions = [
        stock("NVDA", nvda_qty),
        stock("GOOG", 150.0),
        stock("SOXX", 120.0, AssetClass.ETF),
        nvda_put(),
    ]
    cash = 20_000.0
    nav = cash + sum(p.market_value_base for p in positions)
    return PortfolioSnapshot(
        account_id=ACCOUNT,
        as_of=as_of,
        source="fake",
        positions=positions,
        cash=[CashBalance(currency="USD", amount=cash, amount_base=cash)],
        summary=AccountSummary(net_liquidation=nav, cash=cash),
    )


def make_statement(as_of: date = AS_OF, nvda_qty: float = 300.0) -> BrokerStatement:
    snap = make_snapshot(as_of, nvda_qty)
    trade = Trade(
        trade_id="T1",
        account_id=ACCOUNT,
        instrument=Instrument(symbol="GOOG", asset_class=AssetClass.STOCK),
        trade_datetime=datetime(2026, 6, 1, 15, tzinfo=UTC),
        trade_date=date(2026, 6, 1),
        side=Side.BUY,
        quantity=150.0,
        price=last_close("GOOG") * 0.8,
        proceeds=-150.0 * last_close("GOOG") * 0.8,
        is_opening=True,
    )
    return BrokerStatement(snapshot=snap, trades=[trade])


class FakeAdapter:
    name = "fake"

    def __init__(self, statement: BrokerStatement | None = None, error: str | None = None):
        self.statement = statement or make_statement()
        self.error = error
        self.calls = 0

    def fetch(self) -> BrokerStatement:
        self.calls += 1
        if self.error is not None:
            raise BrokerError(self.error, messages={"en": self.error, "zh": "同步失败（测试）"})
        return self.statement


DEFAULT_ANSWERS: dict[str, dict[str, Any]] = {
    "events": {"findings": []},
    "portfolio_risk": {"findings": []},
    "holding_risk": {"findings": []},
    "hedge": {"findings": []},
    "thesis": {"verdicts": [], "findings": []},
    "critic": {"verdicts": []},
    "editor": {"headline": "Review done.", "summary": "Nothing new.", "top_finding_ids": []},
}


class FakeLLM:
    """Scripted ``run_structured``; answers are validated like the real service."""

    name = "claude_code"

    def __init__(self, script: dict[str, list[Any]] | None = None):
        self.script = {k: list(v) for k, v in (script or {}).items()}
        self.calls: list[str] = []

    async def run_structured(
        self,
        agent,
        system_prompt,
        user_prompt,
        output_model,
        *,
        allow_web_search=False,
        avoid_vendor=None,
        run_id=None,
    ):
        self.calls.append(agent)
        queue = self.script.get(agent) or []
        item = queue.pop(0) if queue else DEFAULT_ANSWERS[agent]
        if agent == "editor" and item is DEFAULT_ANSWERS["editor"]:
            # Pick the first two findings the editor was shown.
            # Finding blocks are "<finding id=...>" (earlier prompts: "- id ...").
            ids = re.findall(r'^(?:- id |<finding id=")([0-9a-f]{16})\b', user_prompt, flags=re.M)[
                :2
            ]
            item = {**item, "top_finding_ids": ids}
        if isinstance(item, Exception):
            raise item
        checked = validate_output(output_model, item)
        assert not isinstance(checked, list), checked
        vendor = Vendor.OPENAI if avoid_vendor else Vendor.ANTHROPIC
        result = LLMResult(
            data=item,
            raw_text=json.dumps(item),
            backend="codex" if avoid_vendor else "claude_code",
            vendor=vendor,
            model=None,
            usage=Usage(),
            duration_s=0.0,
        )
        return checked, result


def offline_http() -> Http:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected network call to {request.url.host}")

    return Http(transport=httpx.MockTransport(refuse), sleep=lambda s: None)


def write_config(home, **review) -> Config:
    config = Config()
    config.general.contact_email = "admin@example.com"
    config.marketdata.yahoo_consent = True
    config.broker.kind = "csv"
    config.broker.csv.account_id = ACCOUNT
    positions = home / "positions.csv"
    positions.write_text("symbol,quantity\n", "utf-8")  # read only by the real adapter
    config.broker.csv.positions_path = str(positions)
    for key, value in review.items():
        setattr(config.review, key, value)
    config.save(home)
    return config


def make_engine(home, *, adapter=None, llm: Any = None, sources=None, provider=None) -> Engine:
    return Engine(
        home,
        clock=lambda: NOW,
        http=offline_http(),
        llm=llm,
        adapter=adapter or FakeAdapter(),
        providers=[provider or FakeProvider()],
        event_sources=sources if sources is not None else [FakeSource([NVDA_8K, GOOG_EARNINGS])],
    )


def add_thesis(engine: Engine) -> Thesis:
    thesis = Thesis(
        id="th-nvda",
        symbol="NVDA",
        created_at=datetime(2026, 1, 5, tzinfo=UTC),
        updated_at=datetime(2026, 1, 5, tzinfo=UTC),
        start_date=date(2026, 1, 5),
        summary="Data-centre demand keeps growing (synthetic).",
        invalidation=[
            InvalidationCondition(
                id="c1",
                description="NVDA grows above 20% of the account",
                kind=ConditionKind.QUANT,
                metric="weight",
                comparator="gt",
                threshold=0.20,
            )
        ],
    )
    engine.store.save_thesis(thesis)
    return thesis


class Recorder:
    def __init__(self) -> None:
        self.events: list[tuple[str, StageStatus, str]] = []

    def __call__(self, name: str, status: StageStatus, message: str = "") -> None:
        self.events.append((name, status, message))

    def final(self) -> dict[str, StageStatus]:
        out: dict[str, StageStatus] = {}
        for name, status, _ in self.events:
            out[name] = status
        return out


@pytest.fixture
def home(tmp_path, monkeypatch):
    for env in ("PFR_IBKR_FLEX_TOKEN", "PFR_IBKR_FLEX_QUERY_ID", "ANTHROPIC_API_KEY", "PFR_HOME"):
        monkeypatch.delenv(env, raising=False)
    write_config(tmp_path)
    return tmp_path


# -- end to end ------------------------------------------------------------------------


def test_weekly_review_end_to_end(home):
    llm = FakeLLM()
    engine = make_engine(home, llm=llm)
    add_thesis(engine)
    progress = Recorder()

    run_id = engine.run_job(JobKind.WEEKLY, progress)

    assert run_id is not None
    run = engine.store.get_run(run_id)
    assert run is not None and run.kind is RunKind.WEEKLY
    assert run.as_of == AS_OF and run.status in (RunStatus.OK, RunStatus.PARTIAL)
    stages = progress.final()
    for name in ("sync", "classification", "prices", "events", "analytics", "rules", "agents"):
        assert stages[name] in (StageStatus.OK,), (name, progress.events)
    assert stages["save"] is StageStatus.OK

    raw = engine.store.facts(run_id)
    assert raw is not None
    assert ACCOUNT not in json.dumps(raw)  # the account number never enters the facts
    json.dumps(raw, allow_nan=False)  # no NaN or infinity anywhere
    facts = ReviewFacts.model_validate(raw)
    assert facts.portfolio.account_label == "Account 1"
    for section in ("exposure", "risk", "factors", "scenarios", "hedging", "housekeeping"):
        assert getattr(facts, section) is not None, (section, facts.section_errors)
    assert facts.section_errors == {}
    assert facts.scorecard is not None and facts.calibration_note
    # Positions: four rows, largest first, the option's expiry carried.
    keys = [p.key for p in facts.portfolio.positions]
    assert len(keys) == 4 and keys[0] == "NVDA"
    put = next(p for p in facts.portfolio.positions if p.is_option)
    assert put.expiry == PUT_EXPIRY and put.symbol == "NVDA"
    nav = facts.portfolio.net_liquidation
    assert math.isclose(facts.portfolio.positions[0].weight, 300 * last_close("NVDA") / nav)
    # Look-through of the fund and the option's delta in the exposure report.
    funds = {f["symbol"]: f for f in facts.exposure["funds"]}
    assert funds["SOXX"]["status"] == "partial"
    option = facts.exposure["options"]["lines"][0]
    assert option["status"] == "evaluated" and option["delta"] < 0
    # Events: the 8-K is recent, earnings upcoming; the source state is recorded.
    assert [e["id"] for e in facts.events.recent] == [NVDA_8K.id]
    assert [e["id"] for e in facts.events.upcoming][:1] == [GOOG_EARNINGS.id]
    assert any(s.name == "fake_events" and s.ok for s in facts.events.sources)
    # Thesis rules check: NVDA's weight is above 20%, so the thesis is broken.
    item = facts.theses.items[0]
    assert item.check is not None and item.check["verdict"] == "broken"
    assert "GOOG" in facts.theses.without_thesis

    findings = engine.store.findings(run_id=run_id)
    by_key = {f.dedupe_key: f for f in findings}
    assert "rules:thesis.broken:th-nvda" in by_key
    assert f"rules:event:{NVDA_8K.id}" in by_key
    assert by_key[f"rules:event:{NVDA_8K.id}"].severity is Severity.WATCH
    for f in findings:
        for ev in f.evidence:
            if ev.kind in (EvidenceKind.FACT, EvidenceKind.EVENT):
                assert ev.resolved is True, (f.dedupe_key, ev.ref)

    report = ReviewReport.model_validate(engine.store.report(run_id))
    assert report.llm_used and report.headline == "Review done."
    assert "editor" in llm.calls and "critic" not in llm.calls  # no agent finding to review
    checks = engine.store.thesis_checks("th-nvda")
    assert checks and checks[0].run_id == run_id
    assert engine.last_run_started(("weekly",)) == NOW


def test_review_without_usable_model_uses_code_report(home):
    engine = make_engine(home, llm=None)
    progress = Recorder()
    run_id = engine.run_job(JobKind.MANUAL, progress)
    report = ReviewReport.model_validate(engine.store.report(run_id))
    assert report.llm_used is False
    assert "written by code" in report.summary
    findings = engine.store.findings(run_id=run_id)
    assert report.findings_total == len(findings) > 0
    assert progress.final()["agents"] is StageStatus.OK


def test_no_llm_flag_skips_the_model(home):
    llm = FakeLLM()
    engine = make_engine(home, llm=llm)
    progress = Recorder()
    run_id = engine.run_job(JobKind.MANUAL, progress, use_llm=False)
    assert llm.calls == []
    assert progress.final()["agents"] is StageStatus.SKIPPED
    assert ReviewReport.model_validate(engine.store.report(run_id)).llm_used is False


def test_failing_section_leaves_the_rest(home, monkeypatch):
    import portfolio_reviewer.review.facts as facts_module

    def boom(*args, **kwargs):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(facts_module, "estimate_factor_model", boom)
    engine = make_engine(home, llm=None)
    run_id = engine.run_job(JobKind.MANUAL, Recorder())
    run = engine.store.get_run(run_id)
    assert run.status is RunStatus.PARTIAL and "analytics" in run.stage_errors
    facts = ReviewFacts.model_validate(engine.store.facts(run_id))
    assert facts.factors is None
    assert "RuntimeError" in facts.section_errors["factors"]
    # Scenarios need the factor model and say so; the other sections are there.
    assert facts.scenarios is None and "factor model" in facts.section_errors["scenarios"]
    assert facts.exposure is not None and facts.risk is not None
    assert facts.housekeeping is not None and facts.hedging is not None


def test_sync_failure_with_earlier_snapshot_reviews_it(home):
    engine = make_engine(home, llm=None)
    engine.store.save_statement(make_statement(AS_OF - timedelta(days=1)))
    engine._adapter_given = FakeAdapter(error="The Flex token has expired.")
    progress = Recorder()
    run_id = engine.run_job(JobKind.DAILY, progress)
    run = engine.store.get_run(run_id)
    assert run.status is RunStatus.PARTIAL and run.as_of == AS_OF - timedelta(days=1)
    assert "The Flex token has expired." in run.stage_errors["sync"]
    assert progress.final()["sync"] is StageStatus.FAILED
    facts = ReviewFacts.model_validate(engine.store.facts(run_id))
    assert facts.as_of == AS_OF - timedelta(days=1)
    assert "2026-12-10" in facts.data_notes[0]
    report = ReviewReport.model_validate(engine.store.report(run_id))
    assert "snapshot of 2026-12-10" in report.summary


def test_sync_failure_without_snapshot_fails_the_job(home):
    engine = make_engine(home, adapter=FakeAdapter(error="No broker is set up."), llm=None)
    progress = Recorder()
    with pytest.raises(StageFailed, match="No broker is set up."):
        engine.run_job(JobKind.WEEKLY, progress)
    runs = engine.store.runs()
    assert len(runs) == 1 and runs[0].status is RunStatus.FAILED
    assert "No broker is set up." in (runs[0].error or "")
    # A failed run counts as started, so the scheduler does not retry every poll.
    assert engine.last_run_started(("weekly", "manual")) == NOW


def test_sync_job_and_report(home):
    engine = make_engine(home)
    report = engine.sync()
    assert report.ok and report.positions == 4 and report.trades_new == 1
    assert engine.sync().trades_new == 0  # the same trade is not new twice
    failing = make_engine(home, adapter=FakeAdapter(error="Token expired."))
    bad = failing.sync()
    assert not bad.ok and bad.error == "Token expired."
    with pytest.raises(StageFailed, match="Token expired."):
        failing.run_job(JobKind.SYNC, Recorder())


def test_daily_run_with_nothing_new_makes_no_model_call(home):
    llm = FakeLLM()
    engine = make_engine(home, llm=llm, sources=[FakeSource([])])
    engine.run_job(JobKind.WEEKLY, Recorder())
    calls_after_weekly = len(llm.calls)
    run_id = engine.run_job(JobKind.DAILY, Recorder())
    assert len(llm.calls) == calls_after_weekly
    report = ReviewReport.model_validate(engine.store.report(run_id))
    assert report.llm_used is False and "no agent was run" in report.summary


def test_event_source_failure_is_noted_not_fatal(home):
    from portfolio_reviewer.events.base import SourceError

    engine = make_engine(home, llm=None, sources=[FakeSource(error=SourceError("feed down"))])
    progress = Recorder()
    run_id = engine.run_job(JobKind.MANUAL, progress)
    run = engine.store.get_run(run_id)
    assert progress.final()["events"] is StageStatus.FAILED
    assert "fake_events" in run.stage_errors["events"]
    assert run.status is RunStatus.PARTIAL


# -- scoring -----------------------------------------------------------------------------


def test_scoring_job_scores_due_findings(home):
    engine = make_engine(home, llm=None)
    engine.store.save_statement(make_statement(date(2026, 10, 1)))
    start = date(2026, 10, 1)
    spec = VerificationSpec(
        metric=Metric.TOTAL_RETURN,
        subject="GOOG",
        comparator=Comparator.GT,
        threshold=-1.0,  # any finite return beats -100%: a hit
        horizon_days=30,
        start_date=start,
        statement="GOOG does not go to zero within 30 days (synthetic).",
    )
    finding = Finding(
        id="f-due",
        run_id="old-run",
        created_at=datetime(2026, 10, 1, tzinfo=UTC),
        agent="holding_risk",
        kind=FindingKind.RISK,
        severity=Severity.WATCH,
        title="Synthetic claim",
        body="Synthetic.",
        evidence=[Evidence(kind=EvidenceKind.FACT, ref="portfolio.as_of", label="as_of")],
        verification=spec,
    )
    engine.store.save_findings([finding])
    progress = Recorder()
    run_id = engine.run_job(JobKind.SCORING, progress)
    run = engine.store.get_run(run_id)
    assert run.kind is RunKind.SCORING and run.status is RunStatus.OK
    assert run.stats["scored"] == 1 and run.stats["hits"] == 1
    outcome = engine.store.get_outcome("f-due")
    assert outcome is not None and outcome.result is OutcomeResult.HIT
    expected = last_close("GOOG")  # made-up series: recompute the window return by hand
    frame = price("GOOG")
    base = frame.loc[frame.index >= pd.Timestamp(start), "adj_close"].iloc[0]
    end = frame.loc[frame.index <= pd.Timestamp(start + timedelta(days=30)), "adj_close"].iloc[-1]
    assert expected > 0
    assert math.isclose(outcome.observed_value, end / base - 1, rel_tol=1e-9)
    assert progress.final()["scoring"] is StageStatus.OK


# -- status and config ------------------------------------------------------------------


def test_status_lists_setup_steps_in_language(tmp_path, monkeypatch):
    for env in ("PFR_IBKR_FLEX_TOKEN", "PFR_IBKR_FLEX_QUERY_ID", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(env, raising=False)
    config = Config()
    config.general.language = "zh"
    config.save(tmp_path)
    engine = Engine(
        tmp_path, clock=lambda: NOW, http=offline_http(), llm=None, providers=[FakeProvider()],
        event_sources=[],
    )  # fmt: skip
    status = engine.status()
    assert status.broker_kind == "none" and status.broker_ready is False
    assert status.last_snapshot is None and status.llm_usable == []
    assert len(status.setup_todo) == 4
    assert status.setup_todo[0].startswith("在设置页面选择券商")
    assert "Yahoo Finance" in status.setup_todo[1]
    assert "联系邮箱" in status.setup_todo[2]
    assert status.setup_todo[3].startswith("可选")
    assert status.data_providers[0]["name"] == "fake"

    config.general.language = "en"
    config.general.contact_email = "admin@example.com"
    config.marketdata.yahoo_consent = True
    config.broker.kind = "ibkr_flex"
    engine.save_config(config)
    status = engine.status()
    assert status.setup_todo[0] == ("Finish the broker settings: the Flex token and Query ID.")
    assert len(status.setup_todo) == 2  # the broker and the optional LLM note
    assert Config.load(tmp_path).broker.kind == "ibkr_flex"


def test_status_after_a_review(home):
    engine = make_engine(home, llm=FakeLLM())
    run_id = engine.run_job(JobKind.MANUAL, Recorder())
    status = engine.status()
    assert status.last_snapshot == AS_OF and status.last_run_id == run_id
    assert status.broker_kind == "csv" and status.llm_usable == ["claude_code"]
    assert status.setup_todo == []
    assert any(row["name"] == "sec_edgar" for row in status.event_sources)


# -- review defects found in review ------------------------------------------------------


def test_stale_thesis_check_is_not_reset_by_automatic_checks(home):
    # The thesis was last edited on 2026-01-05, 340 days before AS_OF: stale
    # (concentration.stale_thesis).
    engine = make_engine(home, llm=FakeLLM())
    add_thesis(engine)
    stale = "concentration.stale_thesis"
    first = engine.run_job(JobKind.WEEKLY, Recorder())
    second = engine.run_job(JobKind.WEEKLY, Recorder())
    for run_id in (first, second):
        results = engine.store.facts(run_id)["housekeeping"]["results"]
        assert any(r["check_id"] == stale for r in results), run_id
    # The rules and agent checks of the first run are stored, but are not a review.
    assert engine.store.thesis_checks("th-nvda")


def test_sync_failure_note_in_facts_has_no_broker_text(home):
    engine = make_engine(home, llm=None)
    engine.store.save_statement(make_statement(AS_OF - timedelta(days=1)))
    error = "Account U5555555 is not in the statement (it contains U7777777)."
    engine._adapter_given = FakeAdapter(error=error)
    run_id = engine.run_job(JobKind.MANUAL, Recorder())
    raw = json.dumps(engine.store.facts(run_id))
    assert "U5555555" not in raw and "U7777777" not in raw
    facts = ReviewFacts.model_validate(engine.store.facts(run_id))
    assert "2026-12-10" in facts.data_notes[0]
    # The full broker message stays with the run, on this machine.
    assert error in engine.store.get_run(run_id).stage_errors["sync"]


def test_failed_sync_without_snapshot_records_the_stage(home):
    engine = make_engine(home, adapter=FakeAdapter(error="No broker is set up."), llm=None)
    with pytest.raises(StageFailed):
        engine.run_job(JobKind.MANUAL, Recorder())
    run = engine.store.runs()[0]
    assert "No broker is set up." in run.stage_errors["sync"]


def test_daily_gate_measures_from_the_last_successful_review(home, monkeypatch):
    import portfolio_reviewer.engine as engine_module

    times = [NOW]
    engine = Engine(
        home, clock=lambda: times[0], http=offline_http(), llm=None, adapter=FakeAdapter(),
        providers=[FakeProvider()], event_sources=[FakeSource([])],
    )  # fmt: skip
    engine.run_job(JobKind.WEEKLY, Recorder())  # succeeds at NOW

    real_build = engine_module.build_facts

    def boom(*args, **kwargs):
        raise RuntimeError("synthetic")

    times[0] = NOW + timedelta(hours=1)
    monkeypatch.setattr(engine_module, "build_facts", boom)
    with pytest.raises(StageFailed):
        engine.run_job(JobKind.MANUAL, Recorder())  # fails one hour later
    monkeypatch.setattr(engine_module, "build_facts", real_build)

    seen: list[Any] = []
    real_gate = engine_module.new_material

    def spy(data, since, **kwargs):
        seen.append(since)
        return real_gate(data, since, **kwargs)

    monkeypatch.setattr(engine_module, "new_material", spy)
    times[0] = NOW + timedelta(hours=2)
    engine.run_job(JobKind.DAILY, Recorder())
    assert seen == [NOW]  # not the failed run's start


# -- event windows, fallback reasons, failure messages, hedge cool-down --------------------


class RecordingSource(FakeSource):
    def __init__(self, events=(), error: Exception | None = None):
        super().__init__(events, error)
        self.queries: list[Any] = []

    def fetch(self, query):
        self.queries.append(query)
        return super().fetch(query)


GOOG_NEXT_EARNINGS = Event.build(
    dedupe_key="earn:GOOG:2027-02",
    type=EventType.EARNINGS,
    severity=EventSeverity.MEDIUM,
    symbol="GOOG",
    date=AS_OF + timedelta(days=55),
    date_status=DateStatus.ESTIMATED,
    title="GOOG earnings (synthetic, eight weeks out)",
    source="fake_events",
)
NVDA_EX_DATE = Event.build(
    dedupe_key="dist:NVDA:2027-03-05",
    type=EventType.DISTRIBUTION,
    severity=EventSeverity.INFO,
    symbol="NVDA",
    date=AS_OF + timedelta(days=84),
    date_status=DateStatus.ESTIMATED,
    title="NVDA ex-dividend (synthetic)",
    source="fake_events",
)


def test_events_are_fetched_far_enough_ahead_for_the_next_earnings(home):
    source = RecordingSource([NVDA_8K, GOOG_NEXT_EARNINGS, NVDA_EX_DATE])
    engine = make_engine(home, llm=None, sources=[source])
    run_id = engine.run_job(JobKind.MANUAL, Recorder())
    query = source.queries[0]
    assert (query.end - query.today).days >= 120 and (query.today - query.start).days >= 35
    facts = ReviewFacts.model_validate(engine.store.facts(run_id))
    # The review windows stay as configured (14 days ahead, 7 back) ...
    assert GOOG_NEXT_EARNINGS.id not in {e["id"] for e in facts.events.upcoming}
    # ... and the next dates of every held name are there however far ahead.
    assert {e["id"] for e in facts.events.next_dates} == {GOOG_NEXT_EARNINGS.id, NVDA_EX_DATE.id}


def test_next_dates_prefer_the_event_service_method(home):
    engine = make_engine(home, llm=None, sources=[FakeSource([GOOG_NEXT_EARNINGS])])
    asked: list[tuple[list[str], date]] = []

    def next_dates(symbols, today):
        asked.append((list(symbols), today))
        return [NVDA_EX_DATE]

    engine.events.next_dates = next_dates  # type: ignore[attr-defined]
    run_id = engine.run_job(JobKind.MANUAL, Recorder())
    facts = ReviewFacts.model_validate(engine.store.facts(run_id))
    assert asked and "GOOG" in asked[0][0]
    assert [e["id"] for e in facts.events.next_dates] == [NVDA_EX_DATE.id]


def _spy_fallback(monkeypatch) -> list[Any]:
    import portfolio_reviewer.engine as engine_module

    seen: list[Any] = []
    real = engine_module.fallback_report

    def spy(*args, **kwargs):
        seen.append(kwargs.get("reason"))
        return real(*args, **kwargs)

    monkeypatch.setattr(engine_module, "fallback_report", spy)
    return seen


def test_no_llm_run_says_model_use_was_turned_off(home, monkeypatch):
    seen = _spy_fallback(monkeypatch)
    engine = make_engine(home, llm=FakeLLM())
    progress = Recorder()
    run_id = engine.run_job(JobKind.MANUAL, progress, use_llm=False)
    report = ReviewReport.model_validate(engine.store.report(run_id))
    assert "disabled" in seen
    # The sentence says models were off, not that none was usable.
    assert "backend" not in report.summary and " off " in report.summary
    assert progress.final()["agents"] is StageStatus.SKIPPED


def test_code_report_reasons_no_backend_and_nothing_new(home, monkeypatch):
    seen = _spy_fallback(monkeypatch)
    engine = make_engine(home, llm=None, sources=[FakeSource([])])
    engine.run_job(JobKind.WEEKLY, Recorder())
    assert "no_backend" in seen
    seen.clear()
    daily = make_engine(home, llm=FakeLLM(), sources=[FakeSource([])])
    run_id = daily.run_job(JobKind.DAILY, Recorder())
    assert "nothing_new" in seen and "no_backend" not in seen
    report = ReviewReport.model_validate(daily.store.report(run_id))
    assert "no agent was run" in report.summary


class FailingRatesProvider(FakeProvider):
    def __init__(self, secret: str) -> None:
        super().__init__()
        self.secret = secret
        self.fail = True

    def get_series(self, series_id, start, end):
        from portfolio_reviewer.marketdata.base import ProviderError

        if self.fail:
            raise ProviderError(f"HTTP 503 from the rate service (token {self.secret})")
        return super().get_series(series_id, start, end)


def test_each_failed_request_is_named_without_secrets(home):
    secret = "SYNTHETICKEY12345"
    config = Config.load(home)
    config.marketdata.api_keys["fred"] = secret
    config.save(home)
    provider = FailingRatesProvider(secret)
    engine = make_engine(home, llm=None, provider=provider)
    progress = Recorder()
    run_id = engine.run_job(JobKind.MANUAL, progress)
    prices = [
        m for name, status, m in progress.events if name == "prices" and status is StageStatus.OK
    ]
    assert prices and "failed" in prices[-1]
    assert "fake" in prices[-1] and "HTTP 503" in prices[-1] and secret not in prices[-1]
    facts = ReviewFacts.model_validate(engine.store.facts(run_id))
    notes = [n for n in facts.data_notes if "HTTP 503" in n]
    assert notes and "fake" in notes[0] and secret not in json.dumps(engine.store.facts(run_id))
    # A later run on the same engine does not repeat the earlier run's failures.
    provider.fail = False
    later = engine.run_job(JobKind.MANUAL, Recorder())
    assert not [n for n in engine.store.facts(later)["data_notes"] if "HTTP 503" in n]


def test_failed_event_source_is_named_with_its_reason(home):
    from portfolio_reviewer.events.base import SourceError

    engine = make_engine(home, llm=None, sources=[FakeSource(error=SourceError("feed down"))])
    run_id = engine.run_job(JobKind.MANUAL, Recorder())
    assert "feed down" in engine.store.get_run(run_id).stage_errors["events"]


def test_report_says_how_many_hedge_suggestions_are_in_cooldown(home):
    engine = make_engine(home, llm=None)
    first = engine.run_job(JobKind.WEEKLY, Recorder())
    assert "cool-down" not in engine.store.report(first)["summary"]
    progress = Recorder()
    second = engine.run_job(JobKind.WEEKLY, progress)
    suggestions = engine.store.facts(second)["hedging"]["suggestions"]
    n = sum(1 for s in suggestions if s["status"] == "cooldown")
    assert n >= 1
    summary = engine.store.report(second)["summary"]
    assert f"{n} hedge suggestion" in summary and "cool-down" in summary
    assert engine.store.get_run(second).stats["hedges_in_cooldown"] == n
    rules = [m for name, s, m in progress.events if name == "rules" and s is StageStatus.OK]
    assert "cool-down" in rules[-1]


def test_cooldown_counts_from_the_day_the_suggestion_was_last_shown(home):
    import portfolio_reviewer.review.facts as facts_module

    engine = make_engine(home, llm=None)
    first = engine.run_job(JobKind.WEEKLY, Recorder())
    second = engine.run_job(JobKind.WEEKLY, Recorder())
    hedging = engine.store.facts(second)["hedging"]
    target = next(s["target"]["id"] for s in hedging["suggestions"] if s["status"] == "cooldown")
    # Pretend the cool-down run was a week later: its suggestion carries that date.
    for s in hedging["suggestions"]:
        s["created_asof"] = (AS_OF + timedelta(days=7)).isoformat()
    history = engine.store.findings(run_id=first)
    prior, ok = facts_module._prior_hedge(hedging, history)
    assert ok and prior[target].issued_on == AS_OF  # shown on AS_OF, not restarted


def test_status_explains_that_the_broker_files_carry_no_margin_data(home):
    engine = make_engine(home, llm=None)  # a CSV broker
    notes = engine.broker_notes()
    assert notes and "CSV" in notes[0] and "no margin figures" in notes[0]
    config = Config.load(home)
    config.broker.kind = "ibkr_flex"
    config.general.language = "zh"
    engine.save_config(config)
    notes = engine.broker_notes()
    assert notes and "IBKR Flex 报表不包含保证金数据" in notes[0] and "未评估" in notes[0]


def test_portfolio_scoring_uses_the_findings_account(home):
    class Recording(FakeProvider):
        def __init__(self):
            super().__init__()
            self.bars: list[str] = []

        def get_daily_bars(self, symbols, start, end):
            self.bars += list(symbols)
            return super().get_daily_bars(symbols, start, end)

    provider = Recording()
    engine = make_engine(home, llm=None, provider=provider)
    start = date(2026, 10, 1)
    engine.store.save_statement(make_statement(start))  # ACCOUNT: NVDA, GOOG, SOXX
    other = make_snapshot(start).model_copy(
        update={"account_id": "U1111111", "positions": [stock("QQQ", 10.0)]}
    )
    engine.store.save_statement(BrokerStatement(snapshot=other))
    run = engine.store.create_run(RunKind.WEEKLY, account_id=ACCOUNT, as_of=start)
    spec = VerificationSpec(
        metric=Metric.TOTAL_RETURN,
        subject="PORTFOLIO",
        comparator=Comparator.GT,
        threshold=-1.0,
        horizon_days=30,
        start_date=start,
        statement="The portfolio does not go to zero (synthetic).",
    )
    engine.store.save_findings(
        [
            Finding(
                id="f-portfolio",
                run_id=run.id,
                created_at=datetime(2026, 10, 1, tzinfo=UTC),
                agent="portfolio_risk",
                kind=FindingKind.RISK,
                severity=Severity.WATCH,
                title="Synthetic portfolio claim",
                body="Synthetic.",
                evidence=[Evidence(kind=EvidenceKind.FACT, ref="portfolio.as_of", label="as_of")],
                verification=spec,
            )
        ]
    )
    engine.run_job(JobKind.SCORING, Recorder())
    assert "NVDA" in provider.bars and "QQQ" not in provider.bars


# -- user-facing names instead of internal ids ---------------------------------------------


def _chinese(engine: Engine) -> None:
    config = Config.load(engine.home)
    config.general.language = "zh"
    engine.save_config(config)


def test_internal_stage_error_names_the_stage_not_its_id(home, monkeypatch):
    import portfolio_reviewer.engine as engine_module

    def boom(*args, **kwargs):
        raise RuntimeError("synthetic")

    monkeypatch.setattr(engine_module, "build_facts", boom)
    engine = make_engine(home, llm=None)
    _chinese(engine)
    with pytest.raises(StageFailed) as info:
        engine.run_job(JobKind.MANUAL, Recorder())
    assert str(info.value) == "“分析计算”步骤出现内部错误（RuntimeError），详情见日志。"


def test_missing_sections_are_named_in_the_stage_message(home, monkeypatch):
    import portfolio_reviewer.review.facts as facts_module

    def boom(*args, **kwargs):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(facts_module, "estimate_factor_model", boom)
    engine = make_engine(home, llm=None)
    _chinese(engine)
    progress = Recorder()
    engine.run_job(JobKind.MANUAL, progress)
    [message] = [m for name, s, m in progress.events if name == "analytics" and m.startswith("已")]
    assert message == "已计算；缺失的部分：因子、情景"


# -- a brand-new home with no network at all --------------------------------------------


class NoNetwork:
    """Every request fails as if the machine were offline; records the hosts asked."""

    def __init__(self) -> None:
        self.hosts: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.hosts.append(request.url.host)
        raise httpx.ConnectError("network is unreachable", request=request)


class FailingProvider:
    """A provider of every capability whose every call fails."""

    name = "offline_fake"

    def _fail(self, *args, **kwargs):
        from portfolio_reviewer.marketdata.base import ProviderError

        raise ProviderError("network is unreachable")

    get_daily_bars = get_security_info = get_holdings = get_expiries = get_chain = _fail
    get_actions = get_rates = get_series = _fail


def offline_home(home) -> None:
    """A fresh data folder: the CSV fixture as the broker, a contact address so
    the SEC sources run, defaults for the rest (Yahoo stays off until its terms
    are acknowledged)."""
    from pathlib import Path

    fixtures = Path(__file__).parent / "fixtures" / "csv"
    config = Config()
    config.general.contact_email = "admin@example.com"
    config.broker.kind = "csv"
    config.broker.csv.positions_path = str(fixtures / "positions.csv")
    config.save(home)


# Words that mean the text is a code identifier or a traceback, not an explanation.
NOT_PLAIN = re.compile(r"Error\b|Exception|Traceback|None\b|\bnan\b|_[a-z]+_|\{|\}")


@pytest.mark.parametrize("lang", ["en", "zh"])
@pytest.mark.parametrize("providers", ["registry", "fake"])
def test_review_on_a_new_home_with_no_network_completes_partial(
    tmp_path, monkeypatch, lang, providers
):
    for env in ("PFR_IBKR_FLEX_TOKEN", "PFR_IBKR_FLEX_QUERY_ID", "ANTHROPIC_API_KEY", "PFR_HOME"):
        monkeypatch.delenv(env, raising=False)
    import sys
    import types

    touched: list[str] = []

    class NoYFinance(types.ModuleType):
        """yfinance has its own HTTP session; any use of it would reach Yahoo."""

        def __getattr__(self, name: str) -> Any:
            touched.append(name)
            raise ConnectionError("network is unreachable")

    monkeypatch.setitem(sys.modules, "yfinance", NoYFinance("yfinance"))
    offline_home(tmp_path)
    if lang == "zh":
        config = Config.load(tmp_path)
        config.general.language = "zh"
        config.save(tmp_path)
    network = NoNetwork()
    http = Http(transport=httpx.MockTransport(network), sleep=lambda s: None)
    engine = Engine(
        tmp_path,
        clock=lambda: NOW,
        http=http,
        llm=None,
        providers=None if providers == "registry" else [FailingProvider()],
        event_sources=None if providers == "registry" else [FakeSource(error=ConnectionError())],
    )
    progress = Recorder()
    run_id = engine.run_job(JobKind.MANUAL, progress)

    run = engine.store.get_run(run_id)
    assert run is not None and run.status is RunStatus.PARTIAL, (run, progress.events)
    if providers == "registry":
        assert network.hosts  # the real providers and sources did try
    stages = progress.final()
    assert stages["sync"] is StageStatus.OK and stages["save"] is StageStatus.OK
    assert stages["events"] is StageStatus.FAILED
    raw = engine.store.facts(run_id)
    assert raw is not None
    json.dumps(raw, allow_nan=False)
    facts = ReviewFacts.model_validate(raw)
    assert facts.portfolio.positions  # the holdings come from the broker file
    # Every section that could not be computed says why, in plain words.
    missing = {
        name
        for name in ("exposure", "risk", "factors", "scenarios", "hedging", "housekeeping")
        if getattr(facts, name) is None
    }
    assert missing and missing <= set(facts.section_errors), (missing, facts.section_errors)
    for name, reason in facts.section_errors.items():
        assert reason and len(reason) > 15, (name, reason)
        assert not NOT_PLAIN.search(reason), (name, reason)
        if lang == "zh":
            assert re.search(r"[一-鿿]", reason), (name, reason)
    assert run.stage_errors.get("analytics")
    # The report is there and is written by code.
    report = ReviewReport.model_validate(engine.store.report(run_id))
    assert report.llm_used is False and report.summary
    assert report.language == lang
    assert touched == []


YAHOO_TERMS = {
    "en": "Yahoo Finance is off until you acknowledge its terms: run "
    "`pfr init --accept-yahoo-terms` or use the setup page",
    "zh": "Yahoo Finance 未启用：请运行 `pfr init --accept-yahoo-terms`，"
    "或在设置页面确认其使用条款",
}
YAHOO_OFF = {
    "en": "Yahoo Finance is off (terms not acknowledged)",
    "zh": "Yahoo Finance 未启用（尚未确认使用条款）",
}


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_review_without_yahoo_terms_says_so_once_instead_of_per_symbol(
    tmp_path, monkeypatch, caplog, lang
):
    """A first run: Yahoo not acknowledged, no key and no contact email, so no
    provider can give classification or prices."""
    for env in ("PFR_IBKR_FLEX_TOKEN", "PFR_IBKR_FLEX_QUERY_ID", "ANTHROPIC_API_KEY", "PFR_HOME"):
        monkeypatch.delenv(env, raising=False)
    import sys
    import types
    from pathlib import Path

    class NoYFinance(types.ModuleType):
        def __getattr__(self, name: str) -> Any:
            raise AssertionError("Yahoo must not be called before its terms are acknowledged")

    monkeypatch.setitem(sys.modules, "yfinance", NoYFinance("yfinance"))
    config = Config()
    config.general.language = lang
    config.broker.kind = "csv"
    config.broker.csv.positions_path = str(Path(__file__).parent / "fixtures/csv/positions.csv")
    config.save(tmp_path)
    http = Http(transport=httpx.MockTransport(NoNetwork()), sleep=lambda s: None)
    engine = Engine(tmp_path, clock=lambda: NOW, http=http, llm=None, event_sources=[])
    progress = Recorder()
    with caplog.at_level("WARNING"):
        run_id = engine.run_job(JobKind.MANUAL, progress)

    done = {n: (s, m) for n, s, m in progress.events if s is not StageStatus.RUNNING}
    classification, prices = done["classification"], done["prices"]
    # The cause and its fix once, in the first stage that needed Yahoo; the
    # next stage names the cause only.
    assert classification[0] is StageStatus.FAILED and prices[0] is StageStatus.FAILED
    assert YAHOO_TERMS[lang] in classification[1] and YAHOO_OFF[lang] in prices[1]
    assert YAHOO_TERMS[lang] not in prices[1]
    run = engine.store.get_run(run_id)
    assert sum(YAHOO_TERMS[lang] in m for m in run.stage_errors.values()) == 1
    notes = engine.store.facts(run_id)["data_notes"]
    assert sum(YAHOO_TERMS[lang] in n for n in notes) == 1
    # No line per symbol anywhere: not in the stages, the notes or the log.
    no_provider = "No working provider" if lang == "en" else "没有可用的数据源"
    texts = [classification[1], prices[1], *run.stage_errors.values(), *notes]
    assert not [t for t in texts if no_provider in t], texts
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING], caplog.records


def test_classification_with_every_request_failed_is_not_ok(home):
    class NoClassification(FakeProvider):
        def get_security_info(self, symbols):
            from portfolio_reviewer.marketdata.base import ProviderError

            raise ProviderError("network is unreachable")

    engine = make_engine(home, llm=None, provider=NoClassification())
    progress = Recorder()
    run_id = engine.run_job(JobKind.MANUAL, progress)
    assert progress.final()["classification"] is StageStatus.FAILED
    message = engine.store.get_run(run_id).stage_errors["classification"]
    # Placeholder records of unclassified symbols are not counted as loaded.
    assert message.startswith("0 symbols"), message


def test_the_same_failure_for_many_symbols_is_one_line_in_the_stage(home):
    engine = make_engine(home, llm=None, provider=FailingProvider())
    progress = Recorder()
    run_id = engine.run_job(JobKind.MANUAL, progress)
    message = engine.store.get_run(run_id).stage_errors["prices"]
    lines = message.split(": ", 1)[1].split("; ")
    prices = [line for line in lines if "daily prices" in line]
    assert len(prices) == 1, message
    assert re.fullmatch(
        r"offline_fake could not fetch daily prices \(\d+: (\w+, ){4}\w+ and \d+ more\): "
        r"network is unreachable",
        prices[0],
    ), prices


# -- market-data failures name what was asked for, not the capability id --------------------


CAPABILITY_IDS = ("prices", "actions", "classification", "holdings", "options", "fx", "rates")


@pytest.mark.parametrize(
    ("lang", "labels"),
    [
        ("en", ("daily prices", "security details", "dividends and splits", "interest rates")),
        ("zh", ("日线价格", "证券信息", "分红和拆股", "利率")),
    ],
)
def test_failed_requests_name_the_data_not_the_capability_id(home, lang, labels):
    from portfolio_reviewer.marketdata.service import capability_label

    config = Config.load(home)
    config.general.language = lang
    config.save(home)
    engine = make_engine(home, llm=None, provider=FailingProvider())
    progress = Recorder()
    run_id = engine.run_job(JobKind.MANUAL, progress)
    texts = [
        m
        for name, status, m in progress.events
        if name in ("classification", "prices") and status is not StageStatus.RUNNING
    ]
    notes = engine.store.facts(run_id)["data_notes"]
    failures = engine.market.fetch_failures()
    assert failures
    for f in failures:
        label = capability_label(f.capability, lang)
        assert label in f.message, (label, f.message)
        for cap in CAPABILITY_IDS:
            assert f"for {cap} " not in f.message and f"fetch {cap} " not in f.message, f.message
    if lang == "zh":
        # The Chinese text names no capability id at all.
        for text in [*texts, *notes, *(f.message for f in failures)]:
            for cap in CAPABILITY_IDS:
                assert not re.search(rf"(?<![\w-]){cap}(?![\w-])", text), (cap, text)
    joined = "\n".join(f.message for f in failures)
    for label in labels:
        assert label in joined, (label, joined)
    for cap in CAPABILITY_IDS:
        assert capability_label(cap, lang) and capability_label(cap, lang) != cap
    assert capability_label("unknown_capability", lang) == "unknown_capability"


# -- settings changed while the server runs ----------------------------------------------


def _fixture(*parts: str) -> str:
    from pathlib import Path

    return str(Path(__file__).parent.joinpath("fixtures", *parts))


def _messages(progress: Recorder) -> list[str]:
    return [m for _, status, m in progress.events if m and status is StageStatus.RUNNING]


def test_switching_language_and_broker_takes_effect_on_the_next_job(home):
    config = Config.load(home)
    config.broker.csv.positions_path = _fixture("csv", "positions.csv")
    config.broker.csv.account_id = ""
    config.save(home)
    # The real adapters (make_adapter); everything else faked.
    engine = Engine(
        home,
        clock=lambda: NOW,
        http=offline_http(),
        llm=None,
        providers=[FailingRatesProvider("unused")],
        event_sources=[FakeSource([NVDA_8K])],
    )
    first = Recorder()
    first_id = engine.run_job(JobKind.MANUAL, first)
    run = engine.store.get_run(first_id)
    assert run.account_id == "CSV" and "Reading the broker" in _messages(first)
    assert engine.store.facts(first_id)["language"] == "en"

    config = Config.load(home)
    config.general.language = "zh"
    config.broker.kind = "ibkr_flex_file"
    config.broker.ibkr_flex.file_path = _fixture("ibkr_flex", "activity_basic.xml")
    engine.save_config(config)  # what the settings page does; no restart

    second = Recorder()
    second_id = engine.run_job(JobKind.MANUAL, second)
    run = engine.store.get_run(second_id)
    assert run.account_id == "U0000000"  # the Flex file's account, not the CSV one
    assert "正在读取券商数据" in _messages(second)
    assert not [m for m in _messages(second) if re.search(r"[A-Za-z]{4,} [a-z]{3,}", m)]
    facts = ReviewFacts.model_validate(engine.store.facts(second_id))
    assert facts.language == "zh"
    symbols = {p.symbol for p in facts.portfolio.positions}
    assert "SGOV" in symbols and "SAP" not in symbols  # SGOV is only in the Flex file
    report = ReviewReport.model_validate(engine.store.report(second_id))
    assert report.language == "zh" and "提醒" in report.summary
    # Market-data failures of the new job are written in the new language.
    assert any("利率" in n for n in facts.data_notes), facts.data_notes
    assert engine.market.lang == "zh"
    assert [f.message for f in engine.market.fetch_failures()]
    assert all("rates" not in f.message for f in engine.market.fetch_failures())


def test_settings_saved_during_a_job_apply_from_the_next_job(home):
    engine = make_engine(home, llm=None, provider=FailingRatesProvider("unused"))
    saved: list[bool] = []

    def save_midway(name: str, status: StageStatus, message: str = "") -> None:
        progress(name, status, message)
        if name == "events" and status is StageStatus.RUNNING and not saved:
            config = Config.load(home)
            config.general.language = "zh"
            engine.save_config(config)  # the settings page, while the review runs
            saved.append(True)

    progress = Recorder()
    run_id = engine.run_job(JobKind.MANUAL, save_midway)
    assert saved and engine.config.general.language == "zh"
    # The running job kept the settings it started with: one language throughout.
    messages = _messages(progress)
    assert all(not re.search(r"[一-鿿]", m) for m in messages), messages
    assert engine.store.facts(run_id)["language"] == "en"
    assert ReviewReport.model_validate(engine.store.report(run_id)).language == "en"
    notes = engine.store.facts(run_id)["data_notes"]
    assert any("could not fetch interest rates" in n for n in notes), notes
    # The next job uses the new settings.
    nxt = Recorder()
    next_id = engine.run_job(JobKind.MANUAL, nxt)
    assert engine.store.facts(next_id)["language"] == "zh"
    assert "正在读取券商数据" in _messages(nxt)
    assert any("利率" in n for n in engine.store.facts(next_id)["data_notes"])


# -- review findings, final round ----------------------------------------------------------


class Ticking:
    """A clock that moves forward on every reading, as a real one does."""

    def __init__(self, start: datetime, step: timedelta = timedelta(milliseconds=40)) -> None:
        self.now = start
        self.step = step

    def __call__(self) -> datetime:
        self.now += self.step
        return self.now


def ticking_engine(home, clock: Ticking, llm: Any, events=(NVDA_8K,)) -> Engine:
    return Engine(
        home, clock=clock, http=offline_http(), llm=llm, adapter=FakeAdapter(),
        providers=[FakeProvider()], event_sources=[FakeSource(list(events))],
    )  # fmt: skip


def test_daily_check_after_a_review_does_not_rerun_agents_for_its_events(home):
    clock = Ticking(NOW)
    llm = FakeLLM()
    engine = ticking_engine(home, clock, llm)
    engine.run_job(JobKind.WEEKLY, Recorder())
    assert "events" in llm.calls
    after_weekly = len(llm.calls)
    clock.now += timedelta(hours=20)
    progress = Recorder()
    run_id = engine.run_job(JobKind.DAILY, progress)
    assert len(llm.calls) == after_weekly, llm.calls[after_weekly:]
    assert progress.final()["agents"] is StageStatus.SKIPPED
    report = ReviewReport.model_validate(engine.store.report(run_id))
    assert report.llm_used is False


def test_unchanged_event_starts_the_agents_on_one_daily_check_only(home):
    clock = Ticking(NOW)
    llm = FakeLLM()
    engine = ticking_engine(home, clock, llm)
    counts = []
    for _ in range(3):
        before = len(llm.calls)
        engine.run_job(JobKind.DAILY, Recorder())
        counts.append(len(llm.calls) - before)
        clock.now += timedelta(days=1)
    assert counts[0] > 0 and counts[1:] == [0, 0], counts


def test_dismissed_alert_stays_dismissed_on_the_next_review_unless_it_gets_worse(home):
    from portfolio_reviewer.findings.models import FindingStatus

    engine = make_engine(home, llm=None)
    first_run = engine.run_job(JobKind.MANUAL, Recorder())
    first = {f.dedupe_key: f for f in engine.store.findings(run_id=first_run)}
    assert len(first) >= 2
    dismissed_key, acknowledged_key = sorted(first)[:2]
    engine.store.set_finding_status(first[dismissed_key].id, FindingStatus.DISMISSED)
    engine.store.set_finding_status(first[acknowledged_key].id, FindingStatus.ACKNOWLEDGED)

    second_run = engine.run_job(JobKind.MANUAL, Recorder())
    second = {f.dedupe_key: f for f in engine.store.findings(run_id=second_run)}
    assert second[dismissed_key].status is FindingStatus.DISMISSED
    assert second[acknowledged_key].status is FindingStatus.ACKNOWLEDGED
    others = set(second) - {dismissed_key, acknowledged_key}
    assert all(second[k].status is FindingStatus.OPEN for k in others)


def test_user_status_carries_over_only_while_severity_does_not_rise(home):
    from portfolio_reviewer.engine import carry_user_status
    from portfolio_reviewer.findings.models import FindingStatus

    engine = make_engine(home, llm=None)

    def finding(fid: str, run_id: str, severity: Severity, key: str, **kw) -> Finding:
        return Finding(
            id=fid, run_id=run_id, created_at=NOW, agent="rules", kind=FindingKind.RISK,
            severity=severity, title=fid, body="", dedupe_key=key, **kw,
        )  # fmt: skip

    engine.store.save_findings(
        [
            finding("a1", "r1", Severity.WARNING, "k:same", status=FindingStatus.DISMISSED),
            finding("b1", "r1", Severity.WATCH, "k:worse", status=FindingStatus.ACKNOWLEDGED),
            finding("c1", "r1", Severity.WARNING, "k:open"),
        ]
    )
    new = [
        finding("a2", "r2", Severity.WATCH, "k:same"),
        finding("b2", "r2", Severity.WARNING, "k:worse"),
        finding("c2", "r2", Severity.WARNING, "k:open"),
        finding("d2", "r2", Severity.WARNING, "k:new"),
        finding("e2", "r2", Severity.WATCH, "k:same", status=FindingStatus.DROPPED_BY_CRITIC),
    ]
    carried = {f.id: f.status for f in carry_user_status(new, engine.store)}
    assert carried == {
        "a2": FindingStatus.DISMISSED,
        "b2": FindingStatus.OPEN,  # severity rose: shown again
        "c2": FindingStatus.OPEN,
        "d2": FindingStatus.OPEN,
        "e2": FindingStatus.DROPPED_BY_CRITIC,
    }


def test_runs_left_running_by_a_dead_process_are_marked_interrupted(home):
    import subprocess
    import sys

    engine = make_engine(home, llm=None)
    dead = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"],
                          capture_output=True, text=True, check=True)  # fmt: skip
    orphan = engine.store.create_run(RunKind.MANUAL)
    orphan.stats = {"owner_pid": int(dead.stdout)}
    engine.store.save_run(orphan)
    unowned = engine.store.create_run(RunKind.WEEKLY)  # no owner recorded
    unowned.started_at = NOW - timedelta(hours=3)
    engine.store.save_run(unowned)
    alive = engine.store.create_run(RunKind.DAILY)
    alive.stats = {"owner_pid": os.getpid()}
    engine.store.save_run(alive)
    stuck = engine.store.create_run(RunKind.SCORING)  # its pid now belongs to another process
    stuck.started_at = NOW - timedelta(days=2)
    stuck.stats = {"owner_pid": os.getpid()}
    engine.store.save_run(stuck)

    config = Config.load(home)
    config.general.language = "zh"
    config.save(home)
    make_engine(home, llm=None)  # a restart

    for run_id in (orphan.id, unowned.id, stuck.id):
        run = engine.store.get_run(run_id)
        assert run.status is RunStatus.FAILED, run
        assert run.finished_at is not None
        assert run.error == "已中断：应用在这项任务完成前停止了。"
        assert "owner_pid" not in run.stats
    assert engine.store.get_run(alive.id).status is RunStatus.RUNNING


def test_review_runs_record_their_process_while_running(home, monkeypatch):
    import portfolio_reviewer.engine as engine_module

    engine = make_engine(home, llm=None)
    seen: list[Any] = []
    real = engine_module.load_prices

    def spy(*args, **kwargs):
        running = engine.store.runs(limit=1)[0]
        seen.append((running.status, running.stats.get("owner_pid")))
        return real(*args, **kwargs)

    monkeypatch.setattr(engine_module, "load_prices", spy)
    run_id = engine.run_job(JobKind.MANUAL, Recorder())
    assert seen == [(RunStatus.RUNNING, os.getpid())]
    assert "owner_pid" not in engine.store.get_run(run_id).stats


def test_price_stage_with_every_request_failed_is_not_ok(home):
    engine = make_engine(home, llm=None, provider=FailingProvider())
    progress = Recorder()
    run_id = engine.run_job(JobKind.MANUAL, progress)
    stages = progress.final()
    assert stages["prices"] is StageStatus.FAILED
    assert stages["classification"] is StageStatus.FAILED
    run = engine.store.get_run(run_id)
    assert "requests failed" in run.stage_errors["prices"]
    assert run.status is RunStatus.PARTIAL


def test_price_stage_with_a_few_failures_stays_ok(home):
    class OneFailure(FakeProvider):
        def get_daily_bars(self, symbols, start, end):
            out = super().get_daily_bars(symbols, start, end)
            out.pop("USO", None)
            return out

    engine = make_engine(home, llm=None, provider=OneFailure())
    progress = Recorder()
    engine.run_job(JobKind.MANUAL, progress)
    assert progress.final()["prices"] is StageStatus.OK


def test_thesis_against_an_unheld_benchmark_gets_its_prices(home):
    engine = make_engine(home, llm=None)
    thesis = add_thesis(engine)
    thesis.invalidation.append(
        InvalidationCondition(
            id="c2",
            description="NVDA lags VGT by 30% (synthetic)",
            kind=ConditionKind.QUANT,
            metric="relative_return_since_start",
            comparator="lt",
            threshold=-0.30,
            benchmark="VGT",
        )
    )
    engine.store.save_thesis(thesis)
    run_id = engine.run_job(JobKind.MANUAL, Recorder())
    facts = ReviewFacts.model_validate(engine.store.facts(run_id))
    conditions = {c["condition_id"]: c for c in facts.theses.items[0].check["conditions"]}
    assert conditions["c2"]["state"] != "unknown", conditions["c2"]
    assert conditions["c2"]["observed_value"] is not None


@pytest.mark.parametrize(
    ("days", "lang", "expected"),
    [
        (12, "en", "Your IBKR Flex token expires on 2026-12-24"),
        (12, "zh", "IBKR Flex token 将于 2026-12-24 到期"),
        (-3, "en", "Your IBKR Flex token expired on 2026-12-09"),
        (-3, "zh", "IBKR Flex token 已于 2026-12-09 到期"),
    ],
)
def test_status_warns_before_the_flex_token_expires(home, days, lang, expected):
    config = Config.load(home)
    config.general.language = lang
    config.broker.kind = "ibkr_flex"
    config.broker.ibkr_flex.token = "tok-synthetic-123"
    config.broker.ibkr_flex.query_id = "42"
    config.broker.ibkr_flex.token_expires = NOW.date() + timedelta(days=days)
    config.save(home)
    status = make_engine(home, llm=FakeLLM()).status()
    assert any(expected in step for step in status.setup_todo), status.setup_todo
    assert not any("tok-synthetic-123" in step for step in status.setup_todo)


def test_status_says_nothing_about_a_token_far_from_expiry(home):
    config = Config.load(home)
    config.broker.kind = "ibkr_flex"
    config.broker.ibkr_flex.token = "tok"
    config.broker.ibkr_flex.query_id = "42"
    config.broker.ibkr_flex.token_expires = NOW.date() + timedelta(days=200)
    config.save(home)
    status = make_engine(home, llm=FakeLLM()).status()
    assert not any("token" in step.lower() for step in status.setup_todo), status.setup_todo


def test_contact_to_do_names_every_site_that_receives_the_address(tmp_path, monkeypatch):
    monkeypatch.delenv("PFR_HOME", raising=False)
    Config().save(tmp_path)
    for lang in ("en", "zh"):
        config = Config.load(tmp_path)
        config.general.language = lang
        config.save(tmp_path)
        todo = make_engine(tmp_path, llm=None).status().setup_todo
        contact = next(step for step in todo if "sec.gov" in step)
        assert "bls.gov" in contact


# -- final round: interfaces and requests ---------------------------------------------


def test_default_tests_cannot_reach_yahoo_through_yfinance():
    """tests/conftest.py blocks yfinance's network entry points in default tests;
    the parts that make no request still work."""
    import sys

    import yfinance
    from conftest import BlockedYFinance, YFinanceBlocked
    from yfinance import exceptions as yfe

    assert isinstance(sys.modules["yfinance"], BlockedYFinance)
    assert issubclass(yfe.YFRateLimitError, Exception)
    with pytest.raises(YFinanceBlocked):
        yfinance.Ticker("EXMP")
    with pytest.raises(YFinanceBlocked):
        yfinance.download("EXMP")
    assert sys.modules["yfinance"].touched == ["Ticker", "download"]
    sys.modules["yfinance"].touched.clear()  # this test touched them on purpose


def test_http_error_texts_follow_the_run_language(home):
    config = Config.load(home)
    config.general.language = "zh"
    config.save(home)
    engine = Engine(home, clock=lambda: NOW, llm=None, adapter=FakeAdapter())
    assert engine.http.lang == "zh"
    config.general.language = "en"
    engine.save_config(config)
    assert engine.http.lang == "en"


def test_english_stage_messages_say_alerts(home):
    engine = make_engine(home, llm=None)
    progress = Recorder()
    engine.run_job(JobKind.MANUAL, progress)
    texts = {name: msg for name, status, msg in progress.events if status is StageStatus.OK}
    assert re.fullmatch(r"\d+ alerts?", texts["rules"]) or "alert" in texts["rules"]
    assert "alert" in texts["agents"]
    assert not any("finding" in msg for _, _, msg in progress.events)
    assert engine._count_t("rules.ok", 1) == "1 alert"
    assert engine._count_t("rules.ok", 3) == "3 alerts"
    assert engine._count_t("scoring.errors", 1) == "1 alert could not be scored"
    _chinese(engine)
    assert engine._count_t("rules.ok", 1) == "1 条提醒"


def test_review_with_no_broker_uses_the_imported_snapshot(home):
    config = Config.load(home)
    config.broker.kind = "none"
    config.save(home)
    adapter = FakeAdapter()
    engine = make_engine(home, adapter=adapter, llm=None)
    engine.store.save_statement(make_statement())  # what pfr import-csv stores
    progress = Recorder()
    run_id = engine.run_job(JobKind.MANUAL, progress)
    assert adapter.calls == 0
    sync = [(status, msg) for name, status, msg in progress.events if name == "sync"][-1]
    assert sync == (
        StageStatus.SKIPPED,
        "No broker is set up; using the imported snapshot of 2026-12-11",
    )
    run = engine.store.get_run(run_id)
    assert "sync" not in run.stage_errors and run.as_of == AS_OF
    assert run.stats["sync_skipped"] is True
    report = ReviewReport.model_validate(engine.store.report(run_id))
    assert "broker sync failed" not in report.summary


def test_review_with_no_broker_and_no_snapshot_still_fails(home):
    config = Config.load(home)
    config.broker.kind = "none"
    config.save(home)
    engine = make_engine(home, adapter=FakeAdapter(error="No broker is set up."), llm=None)
    with pytest.raises(StageFailed, match="No broker is set up."):
        engine.run_job(JobKind.MANUAL, Recorder())


def test_rejected_drafts_are_stored_with_the_run(home, monkeypatch):
    import portfolio_reviewer.engine as engine_module
    from portfolio_reviewer.agents.pipeline import RejectedDraft

    real = engine_module.run_agents

    async def with_rejections(*args, **kwargs):
        result = await real(*args, **kwargs)
        draft = RejectedDraft(agent="events", title="Duplicate 8-K note", reason="Merged.")
        return result.model_copy(update={"rejected": [draft]})

    monkeypatch.setattr(engine_module, "run_agents", with_rejections)
    engine = make_engine(home, llm=FakeLLM())
    run_id = engine.run_job(JobKind.MANUAL, Recorder())
    stats = engine.store.get_run(run_id).stats
    assert stats["rejected"] == [
        {"agent": "events", "title": "Duplicate 8-K note", "reason": "Merged."}
    ]
    # A code-written report has no drafts to reject.
    plain = make_engine(home, llm=None).run_job(JobKind.MANUAL, Recorder())
    assert engine.store.get_run(plain).stats["rejected"] == []


def test_a_new_review_supersedes_the_open_copies_of_ongoing_alerts(home):
    engine = make_engine(home, llm=None)
    first = engine.run_job(JobKind.MANUAL, Recorder())
    second = engine.run_job(JobKind.MANUAL, Recorder())
    old = {f.dedupe_key: f for f in engine.store.findings(run_id=first)}
    new = {f.dedupe_key: f for f in engine.store.findings(run_id=second)}
    shared = [k for k in new if k and k in old]
    assert shared
    for key in shared:
        assert old[key].status is FindingStatus.SUPERSEDED
        assert new[key].status is FindingStatus.OPEN
    open_keys = [f.dedupe_key for f in engine.store.findings(statuses=[FindingStatus.OPEN])]
    assert len(open_keys) == len(set(open_keys))  # each ongoing issue listed once
    replaced = [f for f in old.values() if f.status is FindingStatus.SUPERSEDED]
    assert engine.store.get_run(second).stats["superseded"] == len(replaced) >= len(shared)
    # A hedge alert in its cooldown is not raised again; the earlier one stays open.
    for key, finding in old.items():
        if key not in new and finding.kind.value == "hedge":
            assert finding.status is FindingStatus.OPEN
        elif key not in new:
            assert finding.status is FindingStatus.SUPERSEDED


class StatusLLM:
    """An LLM service seam with status_all(refresh) and no model calls."""

    name = "claude_code"

    def __init__(self) -> None:
        self.refreshes: list[bool] = []

    async def status_all(self, refresh: bool = False):
        from types import SimpleNamespace

        self.refreshes.append(refresh)
        status = SimpleNamespace(
            installed=True, authenticated=True, version="1", detail="", usable=True
        )
        return {"claude_code": status}

    def unavailable(self):
        return {}


def test_llm_status_check_again_refreshes_every_backend(home):
    llm = StatusLLM()
    engine = make_engine(home, llm=llm)
    fields, usable = engine.llm_status()
    assert usable == ["claude_code"] and fields["claude_code"]["usable"] is True
    engine.llm_status(refresh=True)
    assert llm.refreshes == [False, True]


def test_a_failed_scheduled_run_blocks_its_slot_for_an_hour_only(home):
    engine = make_engine(home, adapter=FakeAdapter(error="No broker is set up."), llm=None)
    with pytest.raises(StageFailed):
        engine.run_job(JobKind.WEEKLY, Recorder())
    assert engine.last_run_started(("weekly",)) == NOW
    engine._clock = lambda: NOW + timedelta(minutes=59)
    assert engine.last_run_started(("weekly",)) == NOW
    engine._clock = lambda: NOW + timedelta(hours=1)
    assert engine.last_run_started(("weekly",)) is None  # the scheduler may retry
    # An earlier successful run is what counts then.
    engine._adapter_given = FakeAdapter()
    engine._clock = lambda: NOW - timedelta(days=1)
    engine.run_job(JobKind.WEEKLY, Recorder())
    engine._clock = lambda: NOW + timedelta(hours=2)
    assert engine.last_run_started(("weekly",)) == NOW - timedelta(days=1)


def test_housekeeping_events_leave_out_withdrawn_sources(home):
    config = Config.load(home)
    config.marketdata.yahoo_consent = False  # Yahoo-based event sources withdrawn
    config.save(home)
    engine = make_engine(home, llm=None, sources=[])
    kept = Event.build(
        dedupe_key="split:NVDA:test",
        type=EventType.SPLIT,
        severity=EventSeverity.MEDIUM,
        symbol="NVDA",
        date=AS_OF - timedelta(days=20),
        date_status=DateStatus.OCCURRED,
        title="NVDA split (synthetic)",
        source="fake_events",
    )
    withdrawn = Event.build(
        dedupe_key="dist:NVDA:yahoo",
        type=EventType.DISTRIBUTION,
        severity=EventSeverity.LOW,
        symbol="NVDA",
        date=AS_OF - timedelta(days=10),
        date_status=DateStatus.OCCURRED,
        title="NVDA dividend (synthetic)",
        source="distributions_yahoo",
    )
    retired = kept.model_copy(
        update={"id": "retired-1", "payload": {"estimated": True, "superseded_by": kept.id}}
    )
    engine.store.upsert_events([kept, withdrawn, retired])
    ctx = engine._facts_context(make_snapshot(), AS_OF, None)
    assert [e.id for e in ctx.events_window] == [kept.id]


def test_report_explains_a_zero_or_negative_net_liquidation(home):
    statement = make_statement()
    summary = statement.snapshot.summary.model_copy(update={"net_liquidation": -5_000.0})
    snapshot = statement.snapshot.model_copy(update={"summary": summary})
    engine = make_engine(
        home, adapter=FakeAdapter(statement.model_copy(update={"snapshot": snapshot})), llm=None
    )
    run_id = engine.run_job(JobKind.MANUAL, Recorder())
    report = ReviewReport.model_validate(engine.store.report(run_id))
    assert "Net liquidation is zero or negative" in report.summary
    facts = ReviewFacts.model_validate(engine.store.facts(run_id))
    assert facts.risk is None and "net liquidation" in facts.section_errors["risk"]
    assert any("Net liquidation is zero or negative" in n for n in facts.data_notes)
