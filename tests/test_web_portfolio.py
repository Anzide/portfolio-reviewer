"""Portfolio pages: Review, Holdings, Housekeeping, Risk, Hedges.

Sample facts are built from the real report models (``compute_exposure`` for
exposure, the other reports instantiated directly with hand-checkable values)
and dumped with ``model_dump(mode="json")``, so a model change breaks these
tests rather than the pages.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from portfolio_reviewer.analytics.exposure import compute_exposure
from portfolio_reviewer.analytics.factors import (
    FactorBeta,
    FactorContribution,
    FactorExposure,
    FactorInfo,
    FactorModelReport,
    PortfolioFactorExposure,
    PositionFactorModel,
)
from portfolio_reviewer.analytics.hedging import MESSAGES as HEDGE_MESSAGES
from portfolio_reviewer.analytics.hedging import (
    ClaimCondition,
    ClaimPredictions,
    ContractSizing,
    FrozenHolding,
    FrozenInputs,
    HedgeAlternative,
    HedgeClaim,
    HedgeLeg,
    HedgeParams,
    HedgeReport,
    HedgeSizing,
    HedgeSuggestion,
    HedgeTarget,
    InstrumentMetrics,
    ProtectionRange,
    TargetAssessment,
    TaxFlag,
    TriggerResult,
)
from portfolio_reviewer.analytics.housekeeping import (
    CheckFamily,
    CheckResult,
    HousekeepingReport,
    NotEvaluated,
    NotEvaluatedReason,
)
from portfolio_reviewer.analytics.risk import (
    Cluster,
    CorrelationMatrix,
    PositionRisk,
    RiskNote,
    RiskReport,
    UnevaluatedPosition,
)
from portfolio_reviewer.analytics.scenarios import (
    FactorMove,
    PositionScenarioResult,
    ScenarioReport,
    ScenarioResult,
)
from portfolio_reviewer.config import Config, HedgingConfig
from portfolio_reviewer.findings.models import (
    Comparator,
    Evidence,
    EvidenceKind,
    Finding,
    FindingKind,
    FindingStatus,
    Metric,
    Severity,
    VerificationSpec,
)
from portfolio_reviewer.i18n import tr
from portfolio_reviewer.marketdata.base import Provenance, SecurityInfo
from portfolio_reviewer.models import (
    AccountSummary,
    AssetClass,
    CashBalance,
    Instrument,
    OptionRight,
    PortfolioSnapshot,
    Position,
)
from portfolio_reviewer.review.models import (
    ChangeKind,
    EngineStatus,
    PortfolioFacts,
    PositionChange,
    PositionRow,
    ReviewFacts,
    ReviewReport,
)
from portfolio_reviewer.store.db import LLMCallRecord, Run, RunKind, RunStatus, Store
from portfolio_reviewer.web import create_app
from portfolio_reviewer.web.catalog import Catalog
from portfolio_reviewer.web.routes.portfolio import breakdown_bars, parse_section

BASE = "http://127.0.0.1:8765"
AS_OF = date(2026, 12, 11)
PREV = date(2026, 12, 4)
GENERATED = datetime(2026, 12, 12, 7, 30, tzinfo=UTC)
TEMPLATES = Path(__file__).parents[1] / "src/portfolio_reviewer/web/templates/portfolio"
ROUTE_FILE = Path(__file__).parents[1] / "src/portfolio_reviewer/web/routes/portfolio.py"


# -- fakes -----------------------------------------------------------------------------


class FakeEngine:
    """The engine contract the web layer uses; no jobs run."""

    def __init__(self, home: Path, status: EngineStatus | None = None, lang: str = "en"):
        self.home = home
        self.config = Config.load(home)
        self.config.general.language = lang
        self.store = Store(Config.db_path_in(home))
        self._status = status or EngineStatus(
            broker_kind="csv", broker_ready=True, last_snapshot=AS_OF
        )

    def status(self) -> EngineStatus:
        return self._status

    def run_job(self, kind, progress):
        return None

    def last_run_started(self, kinds):
        return None

    def save_config(self, config: Config) -> None:
        self.config = config


def make_client(home: Path, engine: FakeEngine) -> TestClient:
    return TestClient(create_app(home, engine_factory=lambda: engine), base_url=BASE)


@pytest.fixture
def home(tmp_path, monkeypatch):
    for env in ("PFR_IBKR_FLEX_TOKEN", "PFR_IBKR_FLEX_QUERY_ID", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(env, raising=False)
    return tmp_path


@pytest.fixture
def engine(home):
    return FakeEngine(home)


@pytest.fixture
def client(home, engine):
    return make_client(home, engine)


# -- sample data (synthetic) ----------------------------------------------------------------


def _prov() -> Provenance:
    return Provenance(source="test", fetched_at=GENERATED, as_of=AS_OF)


def _info(symbol: str, sector: str | None, quote: str = "EQUITY") -> SecurityInfo:
    return SecurityInfo(
        symbol=symbol,
        name=f"{symbol} Inc.",
        quote_type=quote,
        asset_class="equity",
        sector=sector,
        taxonomy="yahoo",
        country="US" if quote == "EQUITY" else None,
        currency="USD",
        provenance=_prov(),
    )


def _pos(symbol: str, value: float, asset_class: AssetClass = AssetClass.STOCK) -> Position:
    return Position(
        instrument=Instrument(symbol=symbol, asset_class=asset_class),
        quantity=value / 100.0,
        mark_price=100.0,
        market_value=value,
        market_value_base=value,
    )


def exposure_report() -> dict:
    """GOOG 60k, NVDA 20k, SPY 10k (no holdings known), cash 10k: NAV 100k."""
    snapshot = PortfolioSnapshot(
        account_id="U0000000",
        as_of=AS_OF,
        source="test",
        positions=[_pos("GOOG", 60_000), _pos("NVDA", 20_000), _pos("SPY", 10_000, AssetClass.ETF)],
        cash=[CashBalance(currency="USD", amount=10_000, amount_base=10_000)],
        summary=AccountSummary(net_liquidation=100_000, cash=10_000),
    )
    info = {
        "GOOG": _info("GOOG", "Communication Services"),
        "NVDA": _info("NVDA", "Technology"),
        "SPY": _info("SPY", None, quote="ETF"),
    }
    return compute_exposure(snapshot, info, {}).model_dump(mode="json")


def risk_report() -> dict:
    return RiskReport(
        as_of=AS_OF,
        benchmark="SPY",
        window_start=date(2025, 12, 11),
        window_end=AS_OF,
        sample_rows=251,
        periods_per_year=252,
        volatility=0.20,
        typical_monthly_move=0.20 / 12**0.5,  # 0.057735
        beta=1.10,
        benchmark_volatility=0.16,
        diversification_ratio=1.25,
        shrinkage=0.08,
        mean_correlation=0.5,
        gross_weight=0.90,
        evaluated_gross_weight=0.80,
        cluster_correlation=0.70,
        related_correlation=0.50,
        positions=[
            PositionRisk(symbol="GOOG", weight=0.60, volatility=0.30, beta=1.1,
                         marginal_contribution=0.2, contribution=0.13, contribution_pct=0.65,
                         observations=251, method="sample", cluster=1),
            PositionRisk(symbol="NVDA", weight=0.20, volatility=0.50, beta=1.8,
                         marginal_contribution=0.35, contribution=0.07, contribution_pct=0.35,
                         observations=80, method="regression", anchor="SOXX", anchor_beta=1.2,
                         residual_volatility=0.25, cluster=1),
        ],
        clusters=[Cluster(id=1, members=["GOOG", "NVDA"], weight=0.80, gross_weight=0.80,
                          contribution=0.2, risk_share=1.0, mean_correlation=0.74,
                          min_correlation=0.74)],
        related_groups=[],
        correlation=CorrelationMatrix(symbols=["GOOG", "NVDA"],
                                      matrix=[[1.0, 0.74], [0.74, 1.0]], estimated=["NVDA"]),
        not_evaluated=[UnevaluatedPosition(symbol="SPY", weight=0.10, observations=3,
                                           reason="short_history")],
        notes=[RiskNote(code="regression", symbols=["NVDA"], weight=0.2,
                        message="NVDA risk is estimated from SOXX.")],
    ).model_dump(mode="json")  # fmt: skip


def factor_report() -> dict:
    return FactorModelReport(
        as_of=AS_OF,
        window_start=date(2024, 12, 11),
        window_end=AS_OF,
        window=504,
        min_obs=126,
        periods_per_year=252,
        factors=[FactorInfo(proxy="SPY", key="MKT", kind="core", label="US equity market",
                            observations=504, available=True)],
        positions=[
            PositionFactorModel(symbol="GOOG", method="regression",
                                betas=[FactorBeta(factor="SPY", beta=1.05, t_stat=12.3,
                                                  significant=True),
                                       FactorBeta(factor="IEF", beta=-0.10, t_stat=-0.8,
                                                  significant=False)],
                                r_squared=0.48, adj_r_squared=0.47, residual_volatility=0.22,
                                observations=504),
            PositionFactorModel(symbol="SPY", method="not_evaluated", reason="no_history"),
        ],
        portfolio=PortfolioFactorExposure(
            exposures=[FactorExposure(factor="SPY", label="US equity market", exposure=0.63,
                                      exposure_base=63_000.0,
                                      contributors=[FactorContribution(symbol="GOOG",
                                                                       weight=0.6, beta=1.05,
                                                                       exposure=0.63)])],
            gross_weight=0.9, covered_weight=0.6, not_covered=["SPY"], net_liquidation=100_000.0,
        ),
        notes=[],
    ).model_dump(mode="json")  # fmt: skip


def _scenario(id_, kind, mode, title, pnl, **kw) -> ScenarioResult:
    nav = 100_000.0
    return ScenarioResult(
        id=id_, kind=kind, mode=mode, title=title,
        factor_moves=kw.pop("moves", [FactorMove(factor="SPY", label="SPY", move=-0.20,
                                                 source="shocked")]),
        vol_multiplier=kw.pop("vol_multiplier", 1.5),
        pnl=pnl, pnl_pct=None if pnl is None else pnl / nav,
        unevaluated_share=kw.pop("unevaluated_share", 0.0),
        positions=kw.pop("positions", [PositionScenarioResult(
            key="GOOG", symbol="GOOG", asset_class=AssetClass.STOCK, exposure=60_000.0,
            weight=0.6, underlying_return=-0.21, status="observed", pnl=-12_600.0,
            pnl_pct=-0.126)]),
        notes=[], **kw,
    )  # fmt: skip


def scenario_report() -> dict:
    return ScenarioReport(
        as_of=AS_OF,
        net_liquidation=100_000.0,
        factor_model_window_start=date(2024, 12, 11),
        factor_model_window_end=AS_OF,
        covariance_window_start=date(2016, 12, 12),
        covariance_window_end=AS_OF,
        results=[
            _scenario("spy_down_20", "hypothetical", "consistent", "Market falls 20%", -18_000.0,
                      moves=[FactorMove(factor="SPY", label="SPY", move=-0.20, source="shocked"),
                             FactorMove(factor="IEF", label="IEF", move=0.02, source="implied")]),
            _scenario("spy_down_20", "hypothetical", "isolated", "Market falls 20% alone",
                      -15_000.0),
            _scenario("gfc", "historical", "replay", "2008 financial crisis", -30_000.0,
                      start=date(2007, 10, 9), end=date(2009, 3, 9), modelled_share=0.25,
                      uncertainty=4_000.0, vol_multiplier=2.0),
            _scenario("dotcom", "historical", "replay", "Dot-com crash", None,
                      start=date(2000, 3, 24), end=date(2002, 10, 9), modelled_share=0.8,
                      refused=True, refusal_reason="mostly_modelled"),
        ],
        notes=[RiskNote(code="instantaneous", message="Moves are applied at once.")],
    ).model_dump(mode="json")  # fmt: skip


def hedge_report() -> dict:
    target = HedgeTarget(
        id="single:GOOG",
        kind="single",
        label="GOOG",
        members={"GOOG": 60_000.0},
        value=60_000.0,
        weight=0.60,
        risk_share=0.65,
    )
    trigger = TriggerResult(
        id="T1", value=0.60, threshold=0.20, effective_threshold=0.20, fired=True, evaluated=True
    )
    verification = VerificationSpec(
        metric=Metric.PRICE_LEVEL,
        subject="QQQ",
        comparator=Comparator.LE,
        threshold=450.0,
        horizon_days=90,
        start_date=AS_OF,
        statement="QQQ closes at or below 450.00 before Mar 11, 2027.",
    )
    leg = HedgeLeg(
        symbol="QQQ",
        asset="option",
        side="long",
        quantity=1,
        right=OptionRight.PUT,
        strike=450.0,
        expiry=date(2027, 3, 19),
        unit_price=12.0,
        price_side="ask",
        multiplier=100.0,
    )
    claim = HedgeClaim(
        claim_id="c1",
        suggestion_id="s1",
        alt_id="put",
        created_asof=AS_OF,
        horizon_end=date(2027, 3, 11),
        checkpoints=[date(2027, 1, 10)],
        frozen=FrozenInputs(
            target={"GOOG": FrozenHolding(quantity=600, price=100.0, value=60_000.0)},
            legs=[leg],
            underlier="QQQ",
            underlier_price=500.0,
            beta=1.1,
            te_ann=0.18,
            he_oos=0.45,
            risk_free=0.04,
            dividend_yield=0.006,
            fees=0.0,
            chain_source="test",
            chain_as_of=AS_OF,
            returns_window=[date(2025, 12, 11), AS_OF],
        ),
        condition=ClaimCondition(symbol="QQQ", trigger_price=450.0, window_days=90),
        predictions=ClaimPredictions(
            scenario_pnl={"spy_down_20": 3_000.0},
            band_1sigma=2_500.0,
            cost_if_no_condition=-1_200.0,
            offset_at_trigger=0.4,
            rn_prob_itm=0.2,
        ),
        verification=verification,
    )
    alternatives = [
        HedgeAlternative(
            id="put",
            kind="put",
            label="Buy QQQ puts",
            status="available",
            instrument="QQQ",
            legs=[leg],
            cost_today=1_200.0,
            carry_per_year=4_800.0,
            carry_pct_nav=0.048,
            max_loss_hedge_leg=1_200.0,
            protection=ProtectionRange(underlier="QQQ", lower_price=None, upper_price=450.0),
            capital_needed=1_200.0,
            tax_flags=[
                TaxFlag(
                    id="straddle",
                    message="Straddle rules may apply; discuss with a tax professional.",
                    citation="IRC 1092",
                )
            ],
            claim=claim,
        ),
        HedgeAlternative(
            id="short",
            kind="short_etf",
            label="Short QQQ",
            status="excluded",
            reason="Short positions are switched off in settings.",
        ),
    ]
    suggestion = HedgeSuggestion(
        suggestion_id="s1",
        created_asof=AS_OF,
        status="active",
        target=target,
        triggers=[trigger],
        severity=3.0,
        factor_r2=0.55,
        idio_share=0.45,
        instrument=InstrumentMetrics(
            symbol="QQQ",
            status="ok",
            observations=504,
            beta=1.1,
            r_squared=0.55,
            he_oos=0.45,
            te_ann=0.18,
            rolling_beta_min=0.9,
            rolling_beta_max=1.6,
            beta_unstable=True,
        ),
        runners_up=[InstrumentMetrics(symbol="XLC", status="ok")],
        candidates=[],
        sizing=HedgeSizing(
            instrument="QQQ",
            beta=1.1,
            target_value=60_000.0,
            hedge_notional=66_000.0,
            shares=132,
            share_notional=66_000.0,
            contracts=ContractSizing(
                notional=66_000.0,
                price=500.0,
                multiplier=100.0,
                k_exact=1.32,
                contracts=1,
                coverage=0.76,
                k_floor=1,
                coverage_floor=0.76,
                k_ceil=2,
                coverage_ceil=1.52,
                ceil_blocked=True,
                capped=False,
            ),
            exceeds_net_liquidation=False,
        ),
        option_instrument="QQQ",
        expiry=date(2027, 3, 19),
        horizon_days=90,
        dividend_yields=[],
        alternatives=alternatives,
        overlap=[],
        returns_window=[date(2025, 12, 11), AS_OF],
        flags=[],
        notes=[],
        disclaimer="Analysis only. Not a recommendation to trade.",
    )
    return HedgeReport(
        as_of=AS_OF, enabled=True, config=HedgingConfig(), params=HedgeParams(), risk_free=0.04,
        portfolio=None,
        targets=[TargetAssessment(target=target, triggers=[trigger], gates=[], severity=3.0,
                                  qualified=True, shown=True, suggestion_id="s1"),
                 TargetAssessment(target=HedgeTarget(id="portfolio", kind="portfolio",
                                                     label="Whole portfolio", members={},
                                                     value=90_000.0, weight=0.9),
                                  triggers=[], gates=[], severity=None, qualified=False,
                                  shown=False, reason="Beta 1.10 is below 1.30.")],
        suggestions=[suggestion], scenarios=[],
        not_evaluated=[RiskNote(code="no_chain", symbols=["NVDA"],
                                message="No option chain for NVDA, so its puts were not priced.")],
        notes=[], disclaimer="This is an analysis of possible hedging approaches, not advice.",
    ).model_dump(mode="json")  # fmt: skip


def housekeeping_report() -> dict:
    def result(check_id, severity, title, deadline=None, tax_pro=False):
        return CheckResult(
            check_id=check_id,
            family=CheckFamily.TAX,
            severity=severity,
            title=title,
            body=f"Body of **{title}**",
            as_of=AS_OF,
            deadline=deadline,
            tax_pro=tax_pro,
            dedupe_key=check_id,
        )

    return HousekeepingReport(
        account_id="U0000000", as_of=AS_OF, checks_run=["a", "b", "c", "d"],
        results=[
            result("cash.idle", Severity.INFO, "Idle cash is 10%"),
            result("tax.wash_sale.window", Severity.WARNING, "Wash sale window for NVDA",
                   deadline=date(2026, 12, 30), tax_pro=True),
            result("options.expiry", Severity.CRITICAL, "Option expires in 2 days",
                   deadline=date(2026, 12, 13)),
        ],
        not_evaluated=[NotEvaluated(check_id="dividends.capture",
                                    reason_code=NotEvaluatedReason.MISSING_DATA,
                                    reason="No dividend calendar for SPY.")],
    ).model_dump(mode="json")  # fmt: skip


def portfolio_facts() -> PortfolioFacts:
    return PortfolioFacts(
        account_label="Account 1", as_of=AS_OF, base_currency="USD",
        net_liquidation=100_000.0, cash=10_000.0, cash_weight=0.10,
        gross_position_value=90_000.0,
        positions=[
            PositionRow(key="GOOG", symbol="GOOG", name="Alphabet Inc.", asset_class="equity",
                        sector="Communication Services", quantity=600, price=100.0,
                        market_value=60_000.0, weight=0.60, cost_basis_price=80.0,
                        unrealized_pnl=12_000.0, unrealized_pct=0.25, return_1d=0.012,
                        return_1m=-0.034, has_thesis=True),
            PositionRow(key="NVDA", symbol="NVDA", asset_class="equity", sector="Technology",
                        quantity=200, price=100.0, market_value=20_000.0, weight=0.20),
            PositionRow(key="SPY", symbol="SPY", asset_class="etf", quantity=100, price=100.0,
                        market_value=10_000.0, weight=0.10),
        ],
        previous_as_of=PREV, net_liquidation_change=0.021,
        changes=[
            PositionChange(key="NVDA", symbol="NVDA", kind=ChangeKind.INCREASED,
                           quantity_before=150, quantity_after=200),
            PositionChange(key="SOXX", symbol="SOXX", kind=ChangeKind.CLOSED,
                           quantity_before=40, quantity_after=0),
        ],
    )  # fmt: skip


def full_facts(run_id: str, **override) -> dict:
    facts = ReviewFacts(
        run_id=run_id, kind="weekly", as_of=AS_OF, generated_at=GENERATED, language="en",
        portfolio=portfolio_facts(),
        exposure=exposure_report(), risk=risk_report(), factors=factor_report(),
        scenarios=scenario_report(), hedging=hedge_report(),
        housekeeping=housekeeping_report(),
        data_notes=["SPY holdings are not available; its exposure is not looked through."],
    )  # fmt: skip
    data = facts.model_dump(mode="json")
    data.update(override)
    return data


def finding(
    fid: str, run_id: str, kind: FindingKind, severity: Severity, title: str, **kw
) -> Finding:
    kw.setdefault("agent", "risk")
    kw.setdefault("body", f"About {title}.")
    return Finding(id=fid, run_id=run_id, created_at=GENERATED, kind=kind, severity=severity,
                   title=title, **kw)  # fmt: skip


def add_run(
    store: Store,
    run_id: str,
    *,
    started: datetime = GENERATED,
    facts: dict | None,
    report: dict | None = None,
    status: RunStatus = RunStatus.OK,
    kind: RunKind = RunKind.WEEKLY,
    **kw,
) -> Run:
    run = Run(id=run_id, kind=kind, status=status, started_at=started,
              finished_at=started + timedelta(minutes=3), as_of=AS_OF, **kw)  # fmt: skip
    store.save_run(run)
    if facts is not None:
        store.save_facts(run_id, facts)
    if report is not None:
        store.save_report(run_id, report)
    return run


@pytest.fixture
def full_run(engine):
    store = engine.store
    # The filing the app fetched: the one document an alert's evidence may link.
    filing = {"id": "e1", "type": "filing", "title": "8-K", "url": "https://www.sec.gov/x"}
    events = {"upcoming": [], "recent": [filing], "next_dates": [], "sources": []}
    add_run(store, "run1", facts=full_facts("run1", events=events),
            stage_errors={"events": "SEC is not reachable"},
            report=ReviewReport(
                run_id="run1", generated_at=GENERATED, language="en",
                headline="GOOG is 60% of the account and drives most of its risk.",
                summary="- GOOG carries **65%** of the risk.\n- <script>alert(1)</script>\n"
                        "- [filing](https://www.sec.gov/x)\n"
                        "- [a page no alert cites](https://example.org/p)",
                top_finding_ids=["f2", "f1"], llm_used=True, backends_used=["anthropic"],
                critic_same_vendor=True, agent_errors={"events": "Backend timed out."},
                findings_total=5, findings_dropped_by_critic=1,
            ).model_dump(mode="json"))  # fmt: skip
    store.save_findings([
        finding("f1", "run1", FindingKind.RISK, Severity.WARNING, "GOOG and NVDA are one bet",
                rank=2, backend="anthropic"),
        finding("f2", "run1", FindingKind.EXPOSURE, Severity.CRITICAL, "GOOG is 60% of NAV",
                rank=1, backend="anthropic",
                evidence=[Evidence(kind=EvidenceKind.DOCUMENT, ref="https://www.sec.gov/x",
                                   label="filing", resolved=True)]),
        finding("f3", "run1", FindingKind.EVENT, Severity.WATCH, "NVDA reports on Feb 25",
                agent="events"),
        finding("f4", "run1", FindingKind.HOUSEKEEPING, Severity.INFO, "Idle cash is 10%",
                agent="rules", status=FindingStatus.ACKNOWLEDGED),
        finding("f5", "run1", FindingKind.RISK, Severity.INFO, "Weak claim about SOXX",
                status=FindingStatus.DROPPED_BY_CRITIC),
    ])  # fmt: skip
    store.log_llm_call(
        LLMCallRecord(
            id="c1",
            run_id="run1",
            agent="risk",
            backend="anthropic",
            started_at=GENERATED,
            duration_s=3.0,
            ok=True,
        )
    )
    store.log_llm_call(
        LLMCallRecord(
            id="c2",
            run_id="run1",
            agent="events",
            backend="codex",
            started_at=GENERATED,
            duration_s=60.0,
            ok=False,
            error="timed out after 60 s",
        )
    )
    return store


def row_of(html: str, symbol: str) -> str:
    """The table row whose header cell starts with ``symbol``."""
    for chunk in html.split("<tr>"):
        if re.match(r'\s*<th scope="row">\s*' + re.escape(symbol) + r"\b", chunk):
            return chunk.split("</tr>")[0]
    raise AssertionError(f"no row for {symbol}")


def text_of(html: str) -> str:
    """Visible text, tags removed and whitespace collapsed (for ordering checks)."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))


# -- catalogue -------------------------------------------------------------------------------


def test_both_languages_define_the_same_keys():
    catalog = Catalog()
    assert "portfolio" in catalog.areas()
    assert catalog.mismatches().get("portfolio") is None


def test_every_literal_key_in_templates_and_routes_exists():
    catalog = Catalog()
    sources = [p.read_text("utf-8") for p in TEMPLATES.glob("*.html")]
    sources.append(ROUTE_FILE.read_text("utf-8"))
    keys = set()
    for src in sources:
        keys |= set(
            re.findall(r"""t\(\s*["']((?:portfolio|common|shell)\.[a-z0-9_.]+[a-z0-9_])["']""", src)
        )
    assert len(keys) > 150
    missing = sorted(k for k in keys if not catalog.has(k, "en") or not catalog.has(k, "zh"))
    assert missing == []


@pytest.mark.parametrize("prefix, values", [
    ("portfolio.change.", [k.value for k in ChangeKind]),
    ("portfolio.funds.status.", ["full", "partial", "missing", "cash_like", "leveraged"]),
    ("portfolio.housekeeping.reason.", [r.value for r in NotEvaluatedReason]),
    ("portfolio.scenarios.status.", ["observed", "proxy", "modelled", "cash", "not_evaluated"]),
    ("portfolio.scenarios.refused.", ["mostly_modelled", "incomplete", "no_covariance"]),
    ("portfolio.scenarios.reason.", ["no_betas", "factor_move_unavailable",
                                     "market_factor_unavailable", "no_price_history",
                                     "terms_missing", "no_spot", "no_vol", "invalid_inputs"]),
    ("portfolio.risk.reason.", ["no_history", "short_history", "anchor_unavailable"]),
    ("portfolio.factors.method.", ["regression", "is_factor", "cash_like", "proxy",
                                   "not_evaluated"]),
    ("portfolio.factors.reason.", ["no_history", "short_history", "proxy_unavailable",
                                   "market_factor_unavailable", "regression_failed"]),
    ("portfolio.hedges.target_kind.", ["single", "sleeve", "cluster", "factor_group",
                                       "portfolio"]),
    ("portfolio.hedges.trigger.", ["T1", "T2", "T3", "T4", "T5"]),
    ("portfolio.hedges.alt_status.", ["available", "over_budget", "comparison_only", "excluded",
                                      "refused", "not_evaluated"]),
    ("portfolio.hedges.overlap.", ["likely_not_met", "may_be_met", "undetermined",
                                   "not_evaluated"]),
    ("portfolio.review.where.", ["run", "stage", "agent", "section"]),
])  # fmt: skip
def test_every_model_value_has_a_label(prefix, values):
    catalog = Catalog()
    for value in values:
        for lang in ("en", "zh"):
            assert catalog.has(prefix + value, lang), (prefix + value, lang)


# -- no data ----------------------------------------------------------------------------------


def test_home_sends_to_setup_while_not_usable(home):
    engine = FakeEngine(
        home, EngineStatus(broker_kind="none", broker_ready=False, setup_todo=["Choose a broker."])
    )
    response = make_client(home, engine).get("/", follow_redirects=False)
    assert response.status_code == 303 and response.headers["location"] == "/setup"


def test_home_without_a_run_offers_to_run_a_review(client):
    html = client.get("/").text
    assert "No review yet" in html
    assert "data-job-panel" not in html  # the bar along the foot holds the button
    assert 'name="kind" value="manual"' in html and 'action="/jobs/start"' in html
    assert 'name="csrf_token"' in html
    assert 'name="kind" value="sync"' not in html  # only the review button here


@pytest.mark.parametrize("path", ["/holdings", "/holdings/housekeeping", "/risk", "/risk/hedges"])
def test_pages_render_without_any_run(client, path):
    response = client.get(path)
    assert response.status_code == 200
    assert "No review yet" in response.text
    assert 'href="/jobs"' in response.text  # the bar along the foot


def test_nav_lists_the_portfolio_pages(client):
    html = client.get("/holdings").text
    assert 'href="/holdings" aria-current="page"' in html
    assert 'href="/risk"' in html


def test_run_without_facts_says_so(client, engine):
    add_run(engine.store, "bare", facts=None)
    for path in ("/", "/holdings", "/risk", "/risk/hedges", "/holdings/housekeeping"):
        html = client.get(path).text
        assert "This review stored no facts" in html, path


# -- review ----------------------------------------------------------------------------------


def test_review_page_shows_summary_and_top_findings_in_editor_order(client, full_run):
    html = client.get("/").text
    assert "GOOG is 60% of the account and drives most of its risk." in html
    # Agent Markdown: rendered, raw HTML escaped, links safe.
    assert "<strong>65%</strong>" in html
    assert "<script>alert(1)</script>" not in html and "&lt;script&gt;" in html
    # A link the run's alerts cite stays clickable; any other is plain text.
    assert 'href="https://www.sec.gov/x" rel="noopener noreferrer"' in html
    assert 'href="https://example.org/p"' not in html
    assert '<span class="unlinked">a page no alert cites</span>' in html
    # Run line: snapshot date and run kind; partial badge not shown for an OK run.
    assert "Holdings as of" in html and "Dec 11, 2026" in html and "Weekly review" in html
    # Key figures.
    assert "$100,000" in html and "+2.1%" in html and "since Dec 4, 2026" in html
    # Editor order: f2 before f1, regardless of severity sort.
    top = html.split('id="top-h"')[1].split('id="more-h"')[0]
    assert top.index("GOOG is 60% of NAV") < top.index("GOOG and NVDA are one bet")
    # Other open findings are grouped by kind and collapsed.
    more = html.split('id="more-h"')[1].split('id="run-h"')[0]
    assert "<details" in more and "Event" in more and "NVDA reports on Feb 25" in more
    assert "Acknowledged and dismissed" in html and "Idle cash is 10%" in html
    assert "Dropped by critic" in html and "Weak claim about SOXX" in html
    # Findings link to the alerts module's status form.
    assert 'action="/alerts/f2/status"' in html


def test_review_page_lists_agents_failures_and_notes(client, full_run):
    html = client.get("/").text
    details = html.split('id="run-h"')[1]
    agents = text_of(details.split("Problems")[0])
    assert "risk anthropic 1 0" in agents  # agent, backend, ok, failed
    assert "Events agent codex 0 1 timed out after 60 s" in agents
    assert "The critic ran on the same vendor" in details
    assert "Rule checks: 1 alert" in details
    problems = text_of(details.split("Problems")[1].split("Data notes")[0])
    assert "Step Events : SEC is not reachable" in problems
    assert "Agent Events agent : Backend timed out." in problems
    assert "SPY holdings are not available" in details


def test_review_without_report_orders_by_rank_then_severity(client, engine):
    add_run(engine.store, "r2", facts=full_facts("r2"))
    engine.store.save_findings([
        finding("a", "r2", FindingKind.RISK, Severity.INFO, "Info finding"),
        finding("b", "r2", FindingKind.RISK, Severity.CRITICAL, "Critical finding"),
        finding("c", "r2", FindingKind.RISK, Severity.WATCH, "Ranked finding", rank=1),
    ])  # fmt: skip
    html = client.get("/").text
    assert "No written summary" in html
    assert "Sorted by severity" in html
    top = text_of(html.split('id="top-h"')[1])
    assert top.index("Ranked finding") < top.index("Critical finding") < top.index("Info finding")


# -- holdings ----------------------------------------------------------------------------------


def test_holdings_positions_table(client, full_run):
    html = client.get("/holdings").text
    table = html.split('id="pos-h"')[1].split('id="exp-h"')[0]
    goog = text_of(row_of(table, "GOOG"))
    # weight, value, cost = value - unrealised, unrealised, 1D, 1M, sector, thesis
    for expected in (
        "60.0%",
        "$60,000",
        "$48,000",
        "+$12,000",
        "+25.0%",
        "+1.2%",
        "-3.4%",
        "Communication Services",
        "Recorded",
    ):
        assert expected in goog, expected
    assert "Last daily return up to Dec 11, 2026" in table
    assert "Return over the last 21 trading days up to Dec 11, 2026" in table
    nvda = text_of(row_of(table, "NVDA"))
    assert "Increased" in nvda and "150.00 → 200.00" in nvda
    assert row_of(table, "NVDA").count("flag-missing") == 3  # no cost, no returns
    spy = text_of(row_of(table, "SPY"))
    assert "ETF" in spy and "Not recorded" in spy  # asset class instead of a sector; no thesis
    assert "Closed since the last snapshot" in table and "SOXX" in table


def test_holdings_exposure_section(client, full_run):
    html = client.get("/holdings").text
    exp = html.split('id="exp-h"')[1]
    assert "By sector" in exp and "By country" in exp and "By currency" in exp
    sector = exp.split("By sector")[1].split("By country")[0]
    assert "Communication Services" in sector and "60.0%" in sector
    assert "Technology" in sector and "20.0%" in sector
    assert "<summary>Table</summary>" in sector  # the chart's text alternative
    assert "Unclassified 0.0% · funds not looked through 10.0%" in sector
    # Concentration at both levels; SPY has no holdings so the issuer level is partial.
    assert "By holding GOOG Inc. 60.0% 90.0% 2.0" in text_of(exp)
    assert "By issuer, looking through funds GOOG Inc. 60.0% 80.0% 1.6" in text_of(exp)
    assert "10.0% left out (funds without holdings: SPY)" in exp
    # Fund look-through coverage and data flags.
    funds = exp.split("Fund look-through coverage")[1].split("Options")[0]
    assert "SPY" in funds and "Not available" in funds
    assert "No options" in exp
    assert "Data flags" in exp


def test_single_asset_funds_need_no_look_through(client, engine):
    from portfolio_reviewer.analytics.exposure import FundLookThrough

    gold = FundLookThrough(symbol="GLD", exposure_base=5_000.0, weight=0.05, status="full",
                           coverage=1.0, n_holdings=1, single_asset=True)  # fmt: skip
    exposure = exposure_report()
    exposure["funds"].append(gold.model_dump(mode="json"))
    add_run(engine.store, "rg", facts=full_facts("rg", exposure=exposure))
    html = client.get("/holdings").text
    funds = html.split("Fund look-through coverage")[1].split("<h3>")[0]
    gld = text_of(row_of(funds, "GLD"))
    assert "Single asset, no look-through needed" in gld
    assert "Full" not in gld and "100%" not in gld
    assert not re.search(r"(?<![\d.,])1(?![\d.,%])", gld)  # no holdings count
    assert "SPY" in funds and "Not available" in funds  # other funds unchanged


def test_breakdown_bars_keep_unclassified_and_sum_the_rest():
    from portfolio_reviewer.analytics.exposure import Breakdown, Bucket

    buckets = [
        Bucket(key=f"s{i}", label=f"S{i}", exposure_base=0.0, weight=0.05) for i in range(14)
    ]
    buckets.append(Bucket(key="unclassified", label="Unclassified", exposure_base=0.0, weight=0.03))
    breakdown = Breakdown(
        dimension="sector",
        buckets=buckets,
        total_weight=0.73,
        unclassified_weight=0.03,
        unattributed_weight=0.0,
    )
    bars = breakdown_bars(breakdown, Catalog().translator("en"), limit=12)
    labels = [b["label"] for b in bars]
    assert labels[:12] == [f"S{i}" for i in range(12)]
    assert labels[12] == "Unclassified" and bars[12]["tone"] == "warning"
    assert labels[13] == "2 smaller groups"
    assert bars[13]["value"] == pytest.approx(0.10)


def test_housekeeping_tab(client, full_run):
    html = client.get("/holdings/housekeeping").text
    assert 'href="/holdings/housekeeping" aria-current="page"' in html
    section = text_of(html.split('id="hk-h"')[1])
    assert section.index("Option expires in 2 days") < section.index("Wash sale window for NVDA")
    assert section.index("Wash sale window for NVDA") < section.index("Idle cash is 10%")
    assert "Act by Dec 13, 2026" in section and "Act by Dec 30, 2026" in section
    assert "Confirm with a tax professional" in section
    assert "<strong>Wash sale window for NVDA</strong>" in html  # body rendered as Markdown
    assert "Rule checks not evaluated" in section and "Data missing" in section
    assert "No dividend calendar for SPY." in section
    assert "4 rule checks ran" in section
    assert "their silence is not an all-clear" in section  # behind the "?" hint


# -- risk --------------------------------------------------------------------------------------


def test_risk_page_figures(client, full_run):
    html = client.get("/risk").text
    risk = text_of(html.split('id="risk-h"')[1].split('id="fac-h"')[0])
    assert "Daily returns from Dec 11, 2025 to Dec 11, 2026 (251 days)" in risk
    assert "Volatility 20.0% per year" in risk
    # 0.20 / sqrt(12) = 5.77% of 100,000 = 5,774
    assert "± 5.8%" in risk and "± $5,774" in risk
    assert "Beta to SPY 1.10" in risk and "like $110,000 of SPY" in risk
    # The worst computed scenario: the 2008 replay (the refused dot-com replay has no total).
    assert "Worst scenario -30.0% 2008 financial crisis" in risk
    assert "Diversification ratio 1.25" in risk
    assert "80.0%" in risk and "of 90.0% gross exposure" in risk
    assert "flag-partial" in html.split('id="risk-h"')[1].split('id="fac-h"')[0]
    # Contributors: risk share against weight; NVDA is estimated from SOXX.
    assert "GOOG +60.0% +65.0%" in risk and "NVDA +20.0% +35.0%" in risk
    assert "Estimated from SOXX" in risk
    # Cluster, heatmap, unevaluated position, notes.
    assert "GOOG, NVDA +80.0% 100.0% 0.74" in risk
    assert "Correlation of daily returns" in risk and "GOOG · NVDA: 0.74" in risk
    assert "Estimated from a related series: NVDA" in risk
    assert "SPY +10.0% 3 days of history, too few" in risk
    assert "NVDA risk is estimated from SOXX." in risk


def test_risk_page_shows_related_groups_below_the_cluster_threshold(client, engine):
    # No pair reaches 0.70, but the looser 0.50 grouping finds one: the page must show it,
    # because alerts refer to it.
    risk = risk_report()
    group = risk["clusters"][0] | {"mean_correlation": 0.58, "min_correlation": 0.58}
    risk["clusters"] = []
    risk["related_groups"] = [group]
    add_run(engine.store, "r6", facts=full_facts("r6", risk=risk))
    text = text_of(client.get("/risk").text.split('id="risk-h"')[1].split('id="fac-h"')[0])
    assert "Related positions (correlation ≥ 0.50)" in text
    assert "GOOG, NVDA +80.0% 100.0% 0.58" in text
    assert "No positions move as one" not in text and "correlation ≥ 0.70" not in text


def test_risk_page_does_not_repeat_a_cluster_as_a_related_group(client, engine):
    risk = risk_report()
    risk["related_groups"] = [dict(risk["clusters"][0])]
    add_run(engine.store, "r7", facts=full_facts("r7", risk=risk))
    text = text_of(client.get("/risk").text.split('id="risk-h"')[1].split('id="fac-h"')[0])
    assert text.count("GOOG, NVDA +80.0% 100.0% 0.74") == 1
    assert "Related positions" not in text


def test_risk_page_factors_and_limitations(client, full_run):
    html = client.get("/risk").text
    fac = html.split('id="fac-h"')[1].split('id="sc-h"')[0]
    text = text_of(fac)
    assert "US equity market SPY +63.0% +$63,000" in text
    assert "Covers 60.0% of 90.0% gross exposure" in text and "flag-partial" in fac
    # Detail (t-statistics, R-squared) is collapsed.
    detail = fac.split("<details")[1]
    assert "SPY 1.05" in text_of(detail) and "(t 12.3)" in detail and "0.48" in detail
    assert "IEF -0.10" in text_of(detail)
    assert "no price history" in detail
    # The limits of the numbers are in docs/METHODOLOGY.md, not on the page.
    assert 'id="lim-h"' not in html and "What these numbers cannot tell you" not in html
    method = (Path(__file__).parents[1] / "docs" / "METHODOLOGY.md").read_text("utf-8")
    method = re.sub(r"\s+", " ", method)
    assert "they are not backtests" in method and "normally distributed factor moves" in method
    assert '"worst scenario" is the lowest computed result' in method


def test_scenarios_default_to_consistent_and_isolated_on_demand(client, full_run):
    html = client.get("/risk").text
    sc = html.split('id="sc-h"')[1]
    text = text_of(sc)
    assert "If it happened today" in text and "If history repeated today" in text
    assert "Market falls 20%" in text and "Market falls 20% alone" not in text
    assert "-$18,000 -18.0% 1.50× Full" in text  # every position evaluated
    assert "IEF +2.0%" in text and "flag-estimated" in sc  # implied move flagged
    assert 'href="/risk?scenarios=isolated#scenarios"' in sc
    # Replays: money, percent and modelled share; a refused replay gives no total.
    assert "2008 financial crisis" in text and "-$30,000 -30.0%" in text and "25%" in text
    assert "± $4,000" in text
    assert "Dot-com crash" in text and "Too little history to replay" in text
    # Per-position detail is collapsed.
    assert "Per position (1)" in text and "-$12,600" in text

    isolated = client.get("/risk?scenarios=isolated").text
    assert "Market falls 20% alone" in isolated and "-$15,000" in isolated
    assert 'aria-current="page">Shocked factors only' in isolated
    assert client.get("/risk?scenarios=bogus").status_code == 200  # falls back to consistent


def test_hedges_tab(client, full_run):
    html = client.get("/risk/hedges").text
    assert 'href="/risk/hedges" aria-current="page"' in html
    text = text_of(html)
    assert "Analysis, not advice." in text
    assert "Single position" in text and "$60,000" in text and "60.0% of net liquidation" in text
    assert "T1 Single position weight 60.0%, above 20.0%" in text
    assert "Out-of-sample effectiveness 45%" in text and "Hedge with QQQ" in text
    assert "132 shares or 1 contract (76% covered)" in text
    assert "tracking error 18.0% per year" in text and "Beta has been unstable." in text
    assert "45% of its risk is its own and cannot be hedged" in text
    assert "Buy QQQ puts" in text and "Available" in text and "+$1,200" in text
    assert "Straddle rules may apply" in text and "IRC 1092" in text
    assert "Short QQQ" in text and "Excluded by settings" in text
    assert "Short positions are switched off in settings." in text
    # Frozen claim and when it will be scored.
    assert "Mar 11, 2027" in text and "Frozen on Dec 11, 2026" in text
    assert "QQQ closes at or below 450.00 before Mar 11, 2027." in text
    assert "One-sigma basis band $2,500" in text
    # Not evaluated and the targets that did not qualify.
    assert "No option chain for NVDA, so its puts were not priced." in text
    assert "Whole portfolio 90.0% Did not qualify: Beta 1.10 is below 1.30." in text
    assert "Analysis only. Not a recommendation to trade." in text
    assert "This is an analysis of possible hedging approaches, not advice." in text


def _holding_fund_hedges() -> dict:
    """The hedge report of a run whose only target is a held liquid fund (SPY)
    with listed options: no hedge fund, options on SPY itself, no option priced."""
    data = json.loads(json.dumps(hedge_report()))
    sug = data["suggestions"][0]
    note = "No option alternative is priced: SPY: 10 shares held, an option covers 100."
    holding_note = tr(HEDGE_MESSAGES["finding.options_on_holding"], "en", symbol="SPY")
    sug.update(
        target={**sug["target"], "id": "single:SPY", "label": "SPY", "members": {"SPY": 10_000.0}},
        instrument=None, runners_up=[], sizing=None, option_instrument="SPY",
        options_on_holding=True, options_note=note, expiry=None,
        notes=[note, holding_note], disclaimer=data["disclaimer"],
    )  # fmt: skip
    second = json.loads(json.dumps(sug))
    goog = {**sug["target"], "id": "single:GOOG", "label": "GOOG"}
    second.update(suggestion_id="s2", target=goog, options_on_holding=False, options_note=None,
                  notes=[])  # fmt: skip
    data["suggestions"] = [sug, second]
    return data


def test_hedges_on_a_held_fund_with_listed_options(client, engine):
    add_run(engine.store, "rf", facts=full_facts("rf", hedging=_holding_fund_hedges()))
    html = client.get("/risk/hedges").text
    text = text_of(html)
    spy = text_of(html.split('id="sug-1"')[1].split('id="sug-2"')[0])
    assert "SPY has listed options of its own" in spy
    assert "No fund hedges it well enough" not in spy
    # The engine's note saying the same is not repeated under "Notes".
    assert spy.count("no other fund is used as a hedge") == 1
    goog = text_of(html.split('id="sug-2"')[1])
    assert "No fund hedges it well enough" in goog  # not a held fund: the old sentence
    # The note on unpriced options appears once, under the alternatives table.
    assert text.count("No option alternative is priced") == 1
    after_table = spy.split("Alternative Status")[1]
    assert "No option alternative is priced" in after_table
    # No expiry: the horizon line does not end in "option expiry —".
    assert "Horizon 90 days" in spy
    assert "expiring" not in spy and "options expiring —" not in text


def test_hedges_disclaimer_is_shown_once_per_page(client, engine):
    add_run(engine.store, "rd", facts=full_facts("rd", hedging=_holding_fund_hedges()))
    text = text_of(client.get("/risk/hedges").text)
    assert text.count("This is an analysis of possible hedging approaches, not advice.") == 1


def test_hedge_stress_trigger_and_scenario_results_say_computed(client, engine):
    data = json.loads(json.dumps(hedge_report()))
    data["suggestions"][0]["triggers"].append(
        TriggerResult(id="T4", value=0.498, threshold=0.2, effective_threshold=0.2, fired=True,
                      evaluated=True, detail="gfc").model_dump(mode="json")
    )  # fmt: skip
    add_run(engine.store, "rs", facts=full_facts("rs", hedging=data))
    hedges = text_of(client.get("/risk/hedges").text)
    assert "Computed loss in a stress scenario 49.8%, above 20.0%" in hedges
    risk = client.get("/risk").text
    sc = text_of(risk.split('id="sc-h"')[1])
    assert "Computed result (USD)" in sc
    for page_text in (hedges, text_of(risk)):
        assert not re.search(r"\bwill (lose|fall|drop)\b", page_text)


def test_hedges_disabled_says_where_to_turn_it_on(client, engine):
    data = json.loads(json.dumps(hedge_report()))
    data.update(enabled=False, suggestions=[], targets=[], not_evaluated=[])
    add_run(engine.store, "r3", facts=full_facts("r3", hedging=data))
    html = client.get("/risk/hedges").text
    assert "Hedge analysis is off" in html and 'href="/settings"' in html


# -- missing and unreadable sections ----------------------------------------------------------


def test_missing_sections_show_the_reason(client, engine):
    facts = full_facts(
        "r4",
        risk=None,
        factors=None,
        scenarios=None,
        hedging=None,
        exposure=None,
        housekeeping=None,
        section_errors={
            "risk": "Not enough price history: 12 of 60 days.",
            "hedging": "No returns for the candidate funds.",
        },
    )
    add_run(engine.store, "r4", facts=facts)
    risk = client.get("/risk").text
    assert "Risk is not available for this review." in risk
    assert "Not enough price history: 12 of 60 days." in risk
    assert "Factors is not available for this review." in risk
    assert "No reason recorded." in risk
    hedges = client.get("/risk/hedges").text
    assert "No returns for the candidate funds." in hedges
    holdings = client.get("/holdings").text
    assert "Exposure is not available for this review." in holdings
    assert "$60,000" in holdings  # positions still render
    assert "Housekeeping is not available" in client.get("/holdings/housekeeping").text
    review = client.get("/").text
    assert "Not enough price history: 12 of 60 days." in review  # listed under problems


def test_unreadable_section_is_reported_not_crashed(client, engine):
    broken = risk_report()
    broken["volatility"] = "high"
    broken["surprise"] = 1
    add_run(engine.store, "r5", facts=full_facts("r5", risk=broken))
    html = client.get("/risk").text
    assert "Risk is not available for this review." in html
    assert "could not be read" in html and "volatility" in html
    assert '"high"' not in html  # input values are never echoed
    assert "Market falls 20%" in html  # other sections still render


def test_parse_section():
    model, error = parse_section({"as_of": "2026-12-11"}, RiskReport)
    assert model is None and "benchmark" in error
    assert parse_section(None, RiskReport) == (None, None)
    parsed, error = parse_section(risk_report(), RiskReport)
    assert error is None and parsed.volatility == 0.20


# -- run picker ---------------------------------------------------------------------------------


def test_run_picker_opens_an_earlier_run(client, engine, full_run):
    old = full_facts("old")
    old["portfolio"]["net_liquidation"] = 77_000.0
    add_run(
        engine.store,
        "old",
        started=GENERATED - timedelta(days=7),
        facts=old,
        kind=RunKind.DAILY,
        status=RunStatus.PARTIAL,
    )
    latest = client.get("/holdings").text
    assert '<option value="run1" selected>' in latest and '<option value="old">' in latest
    assert "Earlier review" not in latest

    earlier = client.get("/holdings?run=old").text
    assert "$77,000" in earlier and "Earlier review" in earlier and "Daily check" in earlier
    assert "Done with problems" in earlier
    assert '<option value="old" selected>' in earlier
    assert 'href="/holdings/housekeeping?run=old"' in earlier  # tabs keep the run
    risk = client.get("/risk?run=old").text
    assert 'href="/risk?run=old&amp;scenarios=isolated#scenarios"' in risk


@pytest.mark.parametrize("run_id", ["nope", "../etc", "x" * 80])
def test_unknown_run_is_404(client, full_run, run_id):
    assert client.get("/holdings", params={"run": run_id}).status_code == 404


def test_scoring_and_running_runs_are_not_shown(client, engine, full_run):
    add_run(
        engine.store,
        "score",
        started=GENERATED + timedelta(hours=1),
        facts=None,
        kind=RunKind.SCORING,
    )
    add_run(
        engine.store,
        "live",
        started=GENERATED + timedelta(hours=2),
        facts=full_facts("live"),
        status=RunStatus.RUNNING,
    )
    html = client.get("/").text
    assert "GOOG is 60% of the account" in html  # still run1
    assert client.get("/?run=score").status_code == 404
    assert client.get("/?run=live").status_code == 404


# -- language ----------------------------------------------------------------------------------


def test_pages_render_in_chinese(home, full_run):
    engine = FakeEngine(home, lang="zh")
    client = make_client(home, engine)
    assert "重点提醒" in client.get("/").text
    holdings = client.get("/holdings").text
    assert "持仓明细" in holdings and "按行业" in holdings and "2026年12月11日" in holdings
    risk = client.get("/risk").text
    assert "典型的单月波动" in risk and "如果今天发生" in risk
    assert "总敞口为 90.0%" in risk
    hedges = client.get("/risk/hedges").text
    assert "仅为分析，不构成建议" in hedges and "未触发：Beta 1.10" in hedges
    assert "未能评估的规则检查" in client.get("/holdings/housekeeping").text


def test_pages_have_no_inline_scripts_or_styles(client, full_run):
    for path in ("/", "/holdings", "/holdings/housekeeping", "/risk", "/risk/hedges"):
        html = client.get(path).text
        assert "style=" not in html, path
        assert re.search(r"<script(?![^>]*\bsrc=)", html) is None, path


def _priceless_run(engine) -> None:
    facts = full_facts(
        "r6", risk=None, factors=None, scenarios=None, hedging=None,
        section_errors={"risk": "Not computed: there is no price history for the benchmark SPY."},
    )  # fmt: skip
    add_run(engine.store, "r6", facts=facts)


def test_missing_sections_say_how_to_get_price_history(client, engine):
    """With neither the Yahoo acknowledgement nor a Tiingo key, the sections that
    need price history say so and link to the setup step."""
    _priceless_run(engine)
    risk = client.get("/risk").text
    assert risk.count("No price source: turn on Yahoo Finance or add a Tiingo key") >= 3
    assert 'href="/setup#yahoo"' in risk
    hedges = client.get("/risk/hedges").text
    assert "No price source: turn on Yahoo Finance or add a Tiingo key" in hedges
    zh_engine = FakeEngine(engine.home, lang="zh")
    zh = make_client(engine.home, zh_engine).get("/risk").text
    assert "启用 Yahoo Finance 或填写 Tiingo key" in zh
    # Once a price source is enabled the hint goes away (the reason stays).
    engine.config.marketdata.yahoo_consent = True
    risk = client.get("/risk").text
    assert "No price source" not in risk
    assert "there is no price history for the benchmark SPY" in risk
    engine.config.marketdata.yahoo_consent = False
    engine.config.marketdata.api_keys["tiingo"] = "synthetic-key"
    assert "needs the Yahoo Finance acknowledgement" not in client.get("/risk").text


def test_review_page_lists_open_setup_steps_after_the_first_run(home, full_run):
    engine = FakeEngine(home, EngineStatus(
        broker_kind="csv", broker_ready=True, last_snapshot=AS_OF,
        setup_todo=["Acknowledge the Yahoo Finance terms (setup page)."],
    ))  # fmt: skip
    html = make_client(home, engine).get("/").text
    assert "Acknowledge the Yahoo Finance terms (setup page)." in html
    assert 'href="/setup"' in html


def test_review_cards_format_rule_evidence(client, engine):
    add_run(engine.store, "r7", facts=full_facts("r7"))
    engine.store.save_findings([
        finding("h1", "r7", FindingKind.HOUSEKEEPING, Severity.WARNING, "Idle cash", agent="rules",
                evidence=[
                    Evidence(kind=EvidenceKind.FACT, ref="housekeeping.results[0].facts.share",
                             label="share", value="0.187084", resolved=True),
                    Evidence(kind=EvidenceKind.FACT, ref="portfolio.net_liquidation",
                             label="net_liquidation", value="39020", resolved=True),
                ]),
    ])  # fmt: skip
    card = client.get("/").text.split('id="finding-h1"')[1].split("</article>")[0]
    assert "18.7%" in card and "0.187084" not in card
    assert "$39,020" in card and ">39020<" not in card
    assert "Share of net liquidation" in card and "Net liquidation" in card


# -- final round -------------------------------------------------------------------------------


def test_new_hedge_note_codes_are_rendered_with_their_flags(client, engine):
    data = json.loads(json.dumps(hedge_report()))
    data["not_evaluated"] += [
        RiskNote(code="risk_partial", symbols=["SPY"], weight=0.1,
                 message="SPY (10.0% of net liquidation) has fewer than 60 return days.")
        .model_dump(mode="json"),
        RiskNote(code="beta_uncovered", symbols=["NVDA"], weight=0.2,
                 message="NVDA (20.0% of net liquidation) has no beta to SPY.")
        .model_dump(mode="json"),
    ]  # fmt: skip
    data["notes"] = [
        RiskNote(code="risk_benchmark", message="The risk section measures beta to QQQ, not SPY.")
        .model_dump(mode="json"),
        RiskNote(code="risk_report_no_vol", message="The risk section has no portfolio volatility.")
        .model_dump(mode="json"),
    ]  # fmt: skip
    data["suggestions"][0]["alternatives"].append(
        HedgeAlternative(id="trim", kind="trim", label="Trim GOOG", status="not_evaluated",
                         reason_code="no_shares", reason="No shares of GOOG to sell.")
        .model_dump(mode="json")
    )  # fmt: skip
    add_run(engine.store, "rn", facts=full_facts("rn", hedging=data))
    html = client.get("/risk/hedges").text
    skipped = html.split('id="ne-h"')[1].split("</ul>")[0]
    # Partial notes say so; the benchmark note joins the "not evaluated" list.
    assert re.search(r">Partial</span>\s*SPY \(10.0%", skipped)
    assert re.search(r">Not evaluated</span>\s*NVDA \(20.0%", skipped)
    assert re.search(r">Not evaluated</span>\s*The risk section measures beta to QQQ", skipped)
    blocks = html.split('id="ne-h"')[1].split('<details class="option">')
    notes = next(b for b in blocks if "<summary>Notes" in b)
    assert re.search(r">Partial</span>\s*The risk section has no portfolio volatility", notes)
    assert "The risk section measures beta to QQQ" not in notes
    assert "No shares of GOOG to sell." in html


def test_review_page_lists_superseded_alerts_apart(client, engine):
    """Viewing an earlier review: its alerts that a later review reported again
    are neither open nor closed; they are listed on their own, without forms."""
    add_run(engine.store, "run1", facts=full_facts("run1"))
    engine.store.save_findings([
        finding("o1", "run1", FindingKind.RISK, Severity.WARNING, "Still open here"),
        finding("s1", "run1", FindingKind.RISK, Severity.CRITICAL, "Reported again later",
                status=FindingStatus.SUPERSEDED, dedupe_key="k1"),
    ])  # fmt: skip
    html = client.get("/").text
    top = html.split('id="top-h"')[1].split("</section>")[0]
    assert "Still open here" in top and "Reported again later" not in top
    group = html.split("Replaced by a later review")[1].split("</details>\n")[0]
    assert "Reported again later" in group
    assert 'action="/alerts/s1/status"' not in html


def test_review_page_labels_unconfirmed_web_pages(client, engine):
    add_run(engine.store, "run1", facts=full_facts("run1"))
    engine.store.save_findings([
        finding("w1", "run1", FindingKind.EVENT, Severity.INFO, "Supply looks tight",
                body="Reports say so. Web page only: the LLM backend did not report its "
                     "sources, so the app could not confirm this page.",
                evidence=[Evidence(kind=EvidenceKind.DOCUMENT, ref="https://news.example/a",
                                   label="article", resolved=True)]),
    ])  # fmt: skip
    html = client.get("/").text
    assert "Unconfirmed web page" in html


def test_run_bar_names_the_language_a_review_was_written_in(home, full_run):
    """Alert and summary text stays as written: a review written in the other
    interface language says which language it is in."""
    english = make_client(home, FakeEngine(home, lang="en")).get("/").text
    bar = english.split('class="run-bar"')[1].split("</div>")[0]
    assert "Written in" not in bar
    chinese = make_client(home, FakeEngine(home, lang="zh")).get("/holdings").text
    bar = chinese.split('class="run-bar"')[1].split("</div>")[0]
    assert "以英文撰写" in bar


def test_review_page_has_no_job_panel_and_no_run_sentences(client, full_run):
    html = client.get("/").text
    assert "data-job-panel" not in html
    main = html.split('id="main"')[1].split("</main>")[0]
    assert 'action="/jobs/start"' not in main  # the button lives in the bar along the foot
    assert "Run a review" not in main and "Jobs page" not in main
