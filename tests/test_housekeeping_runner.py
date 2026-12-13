"""The housekeeping runner: ordering, not-evaluated records, thresholds from the
context, the trading calendar and a full run over a synthetic account.

All symbols other than public tickers are synthetic and every amount is made up.
"""

import json
from datetime import UTC, date, datetime

import pytest

from portfolio_reviewer.analytics.housekeeping import (
    REGISTRY,
    CheckFamily,
    HousekeepingContext,
    NotEvaluatedReason,
    register_check,
)
from portfolio_reviewer.analytics.housekeeping.runner import (
    AccountProfile,
    ClusterInput,
    HousekeepingExtras,
    InterestRates,
    ListingData,
    MarginValues,
    ReviewContext,
    TradingCalendar,
    account_kind,
    extras_of,
    run_all,
    spot,
)
from portfolio_reviewer.config import ReviewConfig, TaxConfig
from portfolio_reviewer.findings.models import FindingKind, Severity
from portfolio_reviewer.marketdata.base import CorporateAction, CorporateActionKind
from portfolio_reviewer.models import (
    AccountSummary,
    AssetClass,
    Instrument,
    OptionRight,
    PortfolioSnapshot,
    Position,
)

D = date
ACCT = "U1"
AS_OF = D(2026, 12, 14)  # Monday

NON_TAX_CHECKS = {
    "options.expiry",
    "options.moneyness",
    "options.auto_exercise_cost",
    "options.early_assignment_dividend",
    "options.pin_risk",
    "options.post_expiry_margin",
    "options.deep_itm_short",
    "options.adjusted",
    "dividends.upcoming",
    "dividends.accrual_unpaid",
    "dividends.payment_in_lieu",
    "dividends.withholding_rate",
    "margin.cushion",
    "margin.leverage",
    "margin.sma",
    "margin.look_ahead",
    "margin.day_trades",
    "cash.idle",
    "cash.borrow_with_cash_like",
    "cash.margin_loan",
    "cash.unsettled_trading",
    "cash.negative_no_borrow",
    "concentration.single_name",
    "concentration.cluster",
    "concentration.leftovers",
    "concentration.no_thesis",
    "concentration.stale_thesis",
    "corporate.pending",
    "corporate.listing",
    "corporate.split",
    "corporate.special_dividend",
}


def stock(symbol: str) -> Instrument:
    return Instrument(symbol=symbol, asset_class=AssetClass.STOCK)


def opt(und: str, expiry: date, right: OptionRight, strike: float) -> Instrument:
    return Instrument(
        symbol=f"{und} opt",
        asset_class=AssetClass.OPTION,
        underlying_symbol=und,
        expiry=expiry,
        strike=strike,
        right=right,
        multiplier=100,
    )


def pos(inst: Instrument, qty: float, mark: float) -> Position:
    mv = qty * mark * inst.multiplier
    return Position(
        instrument=inst, quantity=qty, mark_price=mark, market_value=mv, market_value_base=mv
    )


def rich_ctx(lang: str = "en", **kw) -> ReviewContext:
    """An account that trips checks of several severities."""
    short_call = opt("XYZ", D(2026, 12, 15), OptionRight.CALL, 100)
    snap = PortfolioSnapshot(
        account_id=ACCT,
        as_of=AS_OF,
        source="ibkr_flex",
        positions=[
            pos(stock("XYZ"), 100, 110),  # $11,000
            pos(short_call, -1, 10.05),
            pos(stock("NVDA"), 250, 100),  # $25,000 -> 25% of NLV
            pos(stock("SOXX"), 200, 100),  # $20,000
        ],
        summary=AccountSummary(
            net_liquidation=100_000,
            cash=-12_000,
            excess_liquidity=12_000,
            gross_position_value=160_000,
        ),
    )
    extras = HousekeepingExtras(
        account=AccountProfile(capability="margin", ib_entity="IBLLC-US"),
        margin=MarginValues(sma=1_000, look_ahead_excess_liquidity=5_000, day_trades_remaining=-1),
        rates=InterestRates(margin_loan_rate=0.06),
        clusters=[ClusterInput(name="Chips", members=["NVDA", "SOXX"], mean_correlation=0.9)],
        theses=[],
        listing=ListingData(directory_date=AS_OF),
    )
    return ReviewContext(
        snapshot=snap,
        as_of=AS_OF,
        language=lang,  # type: ignore[arg-type]
        closes={"XYZ": {AS_OF: 110.0}, "NVDA": {AS_OF: 100.0}, "SOXX": {AS_OF: 100.0}},
        corporate_actions=[
            CorporateAction(
                symbol="XYZ",
                kind=CorporateActionKind.DIVIDEND,
                ex_date=D(2026, 12, 15),
                amount=0.50,
            )
        ],
        extras=extras,
        **kw,
    )


def test_results_sorted_by_severity_then_deadline():
    report = run_all(rich_ctx(), raise_errors=True)
    ranks = [r.severity.rank for r in report.results]
    assert ranks == sorted(ranks, reverse=True)
    for a, b in zip(report.results, report.results[1:], strict=False):
        if a.severity is b.severity:
            assert (a.deadline or D.max) <= (b.deadline or D.max)
    first = report.results[0]
    # Short XYZ 100C, $10 in the money, time value $0.05 < $0.50 dividend going ex tomorrow.
    assert first.severity is Severity.CRITICAL
    assert first.check_id in {"options.expiry", "options.early_assignment_dividend"}
    assert first.deadline is not None and first.deadline <= D(2026, 12, 15)


def test_full_run_covers_every_non_tax_check_and_is_json_safe():
    report = run_all(rich_ctx(), raise_errors=True)
    assert NON_TAX_CHECKS <= set(report.checks_run) | {n.check_id for n in report.not_evaluated}
    assert NON_TAX_CHECKS <= set(REGISTRY)
    dumped = json.dumps(report.model_dump(mode="json"), allow_nan=False)
    assert "NaN" not in dumped and "Infinity" not in dumped
    ids = {r.check_id for r in report.results}
    assert {
        "options.early_assignment_dividend",
        "margin.cushion",
        "cash.margin_loan",
        "concentration.single_name",
        "concentration.cluster",
        "concentration.no_thesis",
    } <= ids
    findings = report.findings("run1", datetime(2026, 12, 14, 12, tzinfo=UTC))
    assert len(findings) == len(report.results)
    assert all(f.kind is FindingKind.HOUSEKEEPING and f.agent == "rules" for f in findings)
    assert len({f.id for f in findings}) == len(findings)


def test_every_registered_non_tax_check_has_research_wording_in_both_languages():
    en = run_all(rich_ctx("en"), raise_errors=True)
    zh = run_all(rich_ctx("zh"), raise_errors=True)
    assert [r.dedupe_key for r in en.results] == [r.dedupe_key for r in zh.results]
    assert [r.facts for r in en.results] == [r.facts for r in zh.results]
    for r in zh.results:
        assert r.language == "zh"
        assert any("一" <= ch <= "鿿" for ch in r.title + r.body), r.check_id
    for spec in REGISTRY.values():
        if spec.check_id in NON_TAX_CHECKS:
            assert spec.description.get("en") and spec.description.get("zh")


def test_not_evaluated_records_carry_reasons_and_are_sorted():
    snap = PortfolioSnapshot(
        account_id=ACCT,
        as_of=AS_OF,
        source="csv",
        positions=[pos(stock("XYZ"), 10, 100)],
        summary=AccountSummary(net_liquidation=10_000, cash=9_000),
    )
    report = run_all(ReviewContext(snapshot=snap, as_of=AS_OF), raise_errors=True)
    ne = {n.check_id: n for n in report.not_evaluated}
    assert [n.check_id for n in report.not_evaluated] == sorted(
        n.check_id for n in report.not_evaluated
    )
    for check_id in (
        "margin.cushion",
        "margin.sma",
        "margin.look_ahead",
        "concentration.cluster",
        "concentration.no_thesis",
        "corporate.listing",
        "corporate.pending",
        "cash.unsettled_trading",
    ):
        assert ne[check_id].reason_code is NotEvaluatedReason.MISSING_DATA
        assert ne[check_id].reason.startswith("Not checked")
    assert ne["dividends.withholding_rate"].reason_code is NotEvaluatedReason.TAX_PROFILE


def test_plain_housekeeping_context_runs_with_empty_extras():
    snap = PortfolioSnapshot(
        account_id=ACCT,
        as_of=AS_OF,
        source="csv",
        summary=AccountSummary(net_liquidation=100_000, cash=40_000),
    )
    ctx = HousekeepingContext(snapshot=snap, as_of=AS_OF)
    assert extras_of(ctx) == HousekeepingExtras()
    assert account_kind(ctx) is None
    report = run_all(ctx, only=["cash.idle", "margin.cushion"], raise_errors=True)
    assert [r.check_id for r in report.results] == ["cash.idle"]
    assert report.results[0].facts["cash_share"] == pytest.approx(0.40)
    assert [n.check_id for n in report.not_evaluated] == ["margin.cushion"]


def test_thresholds_come_from_the_context():
    snap = PortfolioSnapshot(
        account_id=ACCT,
        as_of=AS_OF,
        source="csv",
        positions=[pos(stock("NVDA"), 150, 100)],  # 15%
        summary=AccountSummary(net_liquidation=100_000, cash=20_000),
    )
    default = ReviewContext(snapshot=snap, as_of=AS_OF)
    report = run_all(default, only=["cash.idle", "concentration.single_name"])
    assert {r.check_id: r.severity for r in report.results} == {
        "cash.idle": Severity.INFO,  # 20% > 5% + 10%
        "concentration.single_name": Severity.INFO,  # 15% > 10%
    }
    tuned = ReviewContext(
        snapshot=snap,
        as_of=AS_OF,
        params={"cash.idle.target_share": 0.15},
        review=ReviewConfig(single_name_watch=0.05, single_name_warning=0.12),
    )
    report = run_all(tuned, only=["cash.idle", "concentration.single_name"])
    assert {r.check_id: r.severity for r in report.results} == {
        "concentration.single_name": Severity.WARNING
    }


def test_failing_check_is_recorded_as_not_evaluated():
    check_id = "test.runner.always_fails"

    @register_check(check_id, family=CheckFamily.DATA, description={"en": "x", "zh": "x"})
    def broken(ctx):
        raise RuntimeError("boom")
        yield  # pragma: no cover

    try:
        snap = PortfolioSnapshot(
            account_id=ACCT,
            as_of=AS_OF,
            source="csv",
            summary=AccountSummary(net_liquidation=1, cash=0),
        )
        report = run_all(ReviewContext(snapshot=snap, as_of=AS_OF), only=[check_id])
        (ne,) = report.not_evaluated
        assert ne.reason_code is NotEvaluatedReason.ERROR
        assert ne.detail == {"error": "RuntimeError"}
        with pytest.raises(RuntimeError):
            run_all(ReviewContext(snapshot=snap, as_of=AS_OF), only=[check_id], raise_errors=True)
    finally:
        REGISTRY.pop(check_id, None)


def test_tax_profile_gates_reach_the_runner():
    ctx = rich_ctx(tax=TaxConfig(profile="off"))
    report = run_all(ctx, only=["dividends.payment_in_lieu", "tax.wash_sale.triggered"])
    assert {n.reason_code for n in report.not_evaluated} == {NotEvaluatedReason.TAX_PROFILE}


def test_trading_calendar():
    cal = TradingCalendar()
    assert cal.trading_days_until(D(2026, 12, 12), D(2026, 12, 18)) == 5  # Sat -> Fri
    assert cal.next_trading_day(D(2026, 12, 24)) == D(2026, 12, 28)  # Christmas, weekend
    assert cal.previous_trading_day(D(2026, 11, 27)) == D(2026, 11, 25)  # Thanksgiving
    assert cal.add_trading_days(D(2026, 10, 31), 3) == D(2026, 11, 4)
    closed = TradingCalendar([D(2026, 12, 16)])
    assert closed.trading_days_until(D(2026, 12, 14), D(2026, 12, 18)) == 3


def test_spot_falls_back_from_close_to_mark_to_last_close():
    snap = PortfolioSnapshot(
        account_id=ACCT,
        as_of=AS_OF,
        source="csv",
        positions=[pos(stock("XYZ"), 10, 101.0)],
        summary=AccountSummary(net_liquidation=1_000, cash=0),
    )
    ctx = ReviewContext(
        snapshot=snap,
        as_of=AS_OF,
        closes={"XYZ": {AS_OF: 100.0}, "ABC": {D(2026, 12, 11): 50.0}},
    )
    assert spot(ctx, "XYZ").source == "close"
    assert spot(ctx, "ABC").value == 50.0 and spot(ctx, "ABC").day == D(2026, 12, 11)
    ctx.closes.pop("XYZ")
    ctx._memo.clear()
    assert spot(ctx, "XYZ").source == "position_mark"
    assert spot(ctx, "NONE") is None
