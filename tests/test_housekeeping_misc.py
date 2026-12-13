"""Dividend, margin, cash, concentration and corporate-action housekeeping checks.

Expected values are the hand-checkable examples of the check table in
data/research/housekeeping-rules.md (section 9). Symbols other than the public
tickers named in the research examples are synthetic; every amount is made up.
"""

import json
from datetime import UTC, date, datetime

import pytest

from portfolio_reviewer.analytics.housekeeping import NotEvaluatedReason
from portfolio_reviewer.analytics.housekeeping.corporate import canonical_form, ratio_text
from portfolio_reviewer.analytics.housekeeping.margin import pdt_entity
from portfolio_reviewer.analytics.housekeeping.runner import (
    AccountProfile,
    ClusterInput,
    HousekeepingExtras,
    InterestRates,
    ListingData,
    MarginValues,
    ReviewContext,
    TradingHalt,
    run_all,
)
from portfolio_reviewer.config import ReviewConfig, TaxConfig
from portfolio_reviewer.events.models import Event, EventType
from portfolio_reviewer.findings.models import Severity
from portfolio_reviewer.marketdata.base import CorporateAction, CorporateActionKind
from portfolio_reviewer.models import (
    AccountSummary,
    AssetClass,
    CashBalance,
    CashTransaction,
    CashTransactionType,
    DividendAccrual,
    Instrument,
    Lot,
    OptionRight,
    PortfolioSnapshot,
    Position,
    Side,
    Trade,
)
from portfolio_reviewer.thesis.models import Thesis

D = date
ACCT = "U1"
AS_OF = D(2026, 12, 11)  # a Friday


def stock(symbol: str, asset_class: AssetClass = AssetClass.STOCK) -> Instrument:
    return Instrument(symbol=symbol, asset_class=asset_class)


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


def summary(nlv: float = 100_000, cash: float = 0.0, **kw) -> AccountSummary:
    return AccountSummary(net_liquidation=nlv, cash=cash, **kw)


def ctx_for(
    positions: list[Position] = (),  # type: ignore[assignment]
    *,
    acct_summary: AccountSummary | None = None,
    as_of: date = AS_OF,
    extras: HousekeepingExtras | None = None,
    lang: str = "en",
    source: str = "ibkr_flex",
    **kw,
) -> ReviewContext:
    snap_fields = {k: kw.pop(k) for k in ("cash_balances", "dividend_accruals", "lots") if k in kw}
    snap = PortfolioSnapshot(
        account_id=ACCT,
        as_of=as_of,
        source=source,
        positions=list(positions),
        cash=snap_fields.get("cash_balances", []),
        dividend_accruals=snap_fields.get("dividend_accruals", []),
        lots=snap_fields.get("lots", []),
        summary=acct_summary or summary(),
    )
    return ReviewContext(
        snapshot=snap,
        as_of=as_of,
        language=lang,  # type: ignore[arg-type]
        extras=extras or HousekeepingExtras(),
        **kw,
    )


def run(ctx: ReviewContext, check_id: str):
    report = run_all(ctx, only=[check_id], raise_errors=True)
    json.dumps(report.model_dump(mode="json"), allow_nan=False)
    return report.results, report.not_evaluated


def margin_acct(**kw) -> HousekeepingExtras:
    return HousekeepingExtras(account=AccountProfile(capability="margin"), **kw)


_seq = iter(range(1, 10_000))


def trade(inst, day, side, qty, price, hour=15, account=ACCT) -> Trade:
    total = qty * price * inst.multiplier
    return Trade(
        trade_id=f"t{next(_seq)}",
        account_id=account,
        instrument=inst,
        trade_datetime=datetime(day.year, day.month, day.day, hour, 0, tzinfo=UTC),
        trade_date=day,
        side=side,
        quantity=qty,
        price=price,
        proceeds=-total if side is Side.BUY else total,
    )


# == dividends ==================================================================


def test_dv1_short_stock_owes_dividend_and_long_holdings_summarised():
    # Research: short 100 XYZ, div $0.50 ex 2026-12-15 -> warning "owe $50".
    cas = [
        CorporateAction(
            symbol="XYZ", kind=CorporateActionKind.DIVIDEND, ex_date=D(2026, 12, 15), amount=0.5
        ),
        CorporateAction(
            symbol="ABC",
            kind=CorporateActionKind.DIVIDEND,
            ex_date=D(2026, 12, 17),
            amount=0.25,
            pay_date=D(2027, 1, 5),
        ),
        CorporateAction(  # 8 days ahead: outside the 7-day window
            symbol="DEF", kind=CorporateActionKind.DIVIDEND, ex_date=D(2026, 12, 19), amount=1.0
        ),
    ]
    ctx = ctx_for(
        [pos(stock("XYZ"), -100, 50), pos(stock("ABC"), 200, 20), pos(stock("DEF"), 10, 30)],
        corporate_actions=cas,
    )
    results, _ = run(ctx, "dividends.upcoming")
    by_sev = {r.severity: r for r in results}
    short = by_sev[Severity.WARNING]
    assert short.facts["amount_owed"] == pytest.approx(50.0)
    assert short.deadline == D(2026, 12, 15)
    assert "$50.00" in short.title
    long = by_sev[Severity.INFO]
    assert long.facts["n_holdings"] == 1
    assert long.facts["expected_total"] == pytest.approx(50.0)  # 200 x $0.25
    assert "paid on 2027-01-05" in long.body


def test_dv1_pay_dates_of_accruals():
    accrual = DividendAccrual(
        instrument_key="SPY",
        ex_date=D(2026, 12, 1),
        pay_date=D(2026, 12, 15),
        quantity=10,
        gross_amount=42.10,
    )
    ctx = ctx_for([pos(stock("SPY", AssetClass.ETF), 10, 600)], dividend_accruals=[accrual])
    results, _ = run(ctx, "dividends.upcoming")
    pay = next(r for r in results if "payments" in r.facts)
    assert pay.facts["payments"][0]["amount"] == pytest.approx(42.10)
    assert "$42.10 to be paid on 2026-12-15" in pay.body


def test_dv2_accrual_past_pay_date_is_warning():
    # Research: accrual $42.10 pay 2026-10-31 still open on 2026-12-12 -> warning.
    accrual = DividendAccrual(
        instrument_key="SPY",
        ex_date=D(2026, 10, 24),
        pay_date=D(2026, 10, 31),
        quantity=10,
        gross_amount=42.10,
    )
    ctx = ctx_for(
        [pos(stock("SPY", AssetClass.ETF), 10, 600)],
        dividend_accruals=[accrual],
        as_of=D(2026, 12, 12),
    )
    (r,), _ = run(ctx, "dividends.accrual_unpaid")
    assert r.severity is Severity.WARNING
    assert r.facts["overdue_after"] == "2026-11-04"  # 3 trading days after Sat 10-31
    assert "$42.10" in r.title and "2026-10-31" in r.title


def test_dv2_within_grace_and_missing_pay_date():
    recent = DividendAccrual(
        instrument_key="SPY",
        ex_date=D(2026, 12, 1),
        pay_date=D(2026, 12, 8),
        quantity=10,
        gross_amount=42.10,
    )
    nodate = DividendAccrual(
        instrument_key="ABC", ex_date=D(2026, 12, 1), quantity=5, gross_amount=1.0
    )
    ctx = ctx_for(dividend_accruals=[recent, nodate])
    results, ne = run(ctx, "dividends.accrual_unpaid")
    assert not results  # 2026-12-08 + 3 trading days = 2026-12-11, not before as_of
    assert ne[0].instrument_keys == ["ABC"]


def test_dv3_payment_in_lieu_at_risk_from_margin_debit():
    # Research: cash -$20,000; holdings $50,000 going ex this week ->
    # min($50,000, 1.4 x $20,000) = $28,000 may receive PIL.
    cas = [
        CorporateAction(
            symbol="XYZ", kind=CorporateActionKind.DIVIDEND, ex_date=D(2026, 12, 14), amount=0.3
        )
    ]
    ctx = ctx_for(
        [pos(stock("XYZ"), 500, 100)],
        acct_summary=summary(cash=-20_000),
        corporate_actions=cas,
    )
    (r,), _ = run(ctx, "dividends.payment_in_lieu")
    assert r.severity is Severity.INFO and r.tax_pro
    assert r.facts["lendable_value"] == pytest.approx(28_000)
    assert r.facts["at_risk_value"] == pytest.approx(28_000)
    assert "not tax advice" in r.body


def test_dv3_received_payment_in_lieu():
    txn = CashTransaction(
        transaction_id="c1",
        account_id=ACCT,
        date=D(2026, 11, 30),
        type=CashTransactionType.PAYMENT_IN_LIEU,
        amount=31.20,
        instrument_key="NVDA",
    )
    ctx = ctx_for(
        [pos(stock("NVDA"), 100, 150)],
        acct_summary=summary(cash=-5_000),
        cash_transactions=[txn],
    )
    (r,), _ = run(ctx, "dividends.payment_in_lieu")
    assert "$31.20" in r.title and "ordinary income" in r.body
    assert "margin loan" in r.body


def test_dv3_ira_profile_is_not_evaluated():
    ctx = ctx_for(tax=TaxConfig(profile="us_ira"))
    results, ne = run(ctx, "dividends.payment_in_lieu")
    assert not results and ne[0].reason_code is NotEvaluatedReason.TAX_PROFILE


def _dividend_txns(withheld: float) -> list[CashTransaction]:
    return [
        CashTransaction(
            transaction_id="d1",
            account_id=ACCT,
            date=D(2026, 11, 20),
            type=CashTransactionType.DIVIDEND,
            amount=100.0,
            instrument_key="XYZ",
        ),
        CashTransaction(
            transaction_id="w1",
            account_id=ACCT,
            date=D(2026, 11, 20),
            type=CashTransactionType.WITHHOLDING_TAX,
            amount=-withheld,
            instrument_key="XYZ",
        ),
    ]


def test_dv4_withholding_above_treaty_rate_is_warning():
    # Research: gross $100, withheld $30, treaty 15% -> warning.
    ctx = ctx_for(
        [pos(stock("XYZ"), 100, 50)],
        tax=TaxConfig(profile="non_us"),
        cash_transactions=_dividend_txns(30.0),
        extras=HousekeepingExtras(treaty_withholding_rate=0.15),
    )
    (r,), _ = run(ctx, "dividends.withholding_rate")
    assert r.severity is Severity.WARNING and r.tax_pro
    assert r.facts["withholding_rate"] == pytest.approx(0.30)
    assert "30.0% withheld, 15.0% expected" in r.title


def test_dv4_matching_rate_missing_treaty_and_us_profile():
    base = {"tax": TaxConfig(profile="non_us"), "cash_transactions": _dividend_txns(15.0)}
    ok = ctx_for(extras=HousekeepingExtras(treaty_withholding_rate=0.15), **base)
    assert run(ok, "dividends.withholding_rate") == ([], [])
    unset = ctx_for(**base)
    results, ne = run(unset, "dividends.withholding_rate")
    assert ne[0].reason_code is NotEvaluatedReason.MISSING_DATA
    us = ctx_for(cash_transactions=_dividend_txns(30.0))
    results, ne = run(us, "dividends.withholding_rate")
    assert not results and ne[0].reason_code is NotEvaluatedReason.TAX_PROFILE


# == margin =====================================================================

RESEARCH_BANDS = ReviewConfig(margin_cushion_warning=0.15, margin_cushion_critical=0.08)


@pytest.mark.parametrize(
    ("el", "expected"),
    [
        (7_900, Severity.CRITICAL),
        (8_000, Severity.WARNING),  # bounds are strict "<"
        (0, Severity.CRITICAL),
        (20_000, Severity.INFO),
        (31_000, None),
    ],
)
def test_mg1_cushion_bands_from_research_table(el, expected):
    ctx = ctx_for(acct_summary=summary(excess_liquidity=el), review=RESEARCH_BANDS)
    results, _ = run(ctx, "margin.cushion")
    if expected is None:
        assert results == []
    else:
        assert results[0].severity is expected
        assert results[0].facts["cushion"] == pytest.approx(el / 100_000)


def test_mg1_default_bands_follow_review_config():
    # Defaults: warning below 25%, critical below 10% (IBKR's own 10% warning).
    ctx = ctx_for(acct_summary=summary(excess_liquidity=8_000))
    (r,), _ = run(ctx, "margin.cushion")
    assert r.severity is Severity.CRITICAL
    assert r.facts["bands"]["critical_below"] == 0.10


def test_mg1b_price_shock_distance():
    # Research: EL $8,000, long stock $120,000, maintenance 25% -> 8,000 / 90,000 = 8.9%.
    ctx = ctx_for(
        [pos(stock("XYZ"), 1_200, 100)],
        acct_summary=summary(nlv=100_000, excess_liquidity=8_000),
        review=RESEARCH_BANDS,
    )
    (r,), _ = run(ctx, "margin.cushion")
    assert r.facts["price_drop_to_zero_excess"] == pytest.approx(8_000 / 90_000, abs=1e-6)
    assert r.facts["price_drop_severity"] == "critical"
    assert r.facts["cushion_severity"] == "warning"
    assert r.severity is Severity.CRITICAL
    assert "A 8.9% drop" in r.body and "$8,000, 8.0% of your $100,000 account" in r.body


def test_mg1_missing_excess_liquidity_is_not_evaluated_never_estimated():
    ctx = ctx_for([pos(stock("XYZ"), 1_200, 100)])
    results, ne = run(ctx, "margin.cushion")
    assert results == []
    assert ne[0].reason_code is NotEvaluatedReason.MISSING_DATA
    assert "does not estimate" in ne[0].reason


def test_mg2_leverage_bands():
    # Research: GPV 180,000 / NLV 100,000 = 1.8 -> warning.
    ctx = ctx_for(acct_summary=summary(gross_position_value=180_000))
    (r,), _ = run(ctx, "margin.leverage")
    assert r.severity is Severity.WARNING and r.facts["leverage"] == pytest.approx(1.8)
    assert "1.80×" in r.title
    ctx = ctx_for(acct_summary=summary(gross_position_value=210_000))
    assert run(ctx, "margin.leverage")[0][0].severity is Severity.CRITICAL
    ctx = ctx_for(acct_summary=summary(gross_position_value=120_000))
    assert run(ctx, "margin.leverage") == ([], [])  # 1.2 is not above 1.2


def test_mg2_gross_value_from_positions_when_broker_gives_none():
    ctx = ctx_for([pos(stock("XYZ"), 1_000, 100), pos(stock("ABC"), -300, 100)])
    (r,), _ = run(ctx, "margin.leverage")
    assert r.facts["gross_position_value"] == pytest.approx(130_000)
    assert r.facts["gross_position_value_source"] == "positions"
    assert r.severity is Severity.INFO


def test_mg3_negative_sma_near_end_of_day_is_critical():
    # Research: SMA -$500 at 15:30 ET -> critical.
    at = datetime(2026, 12, 11, 20, 30, tzinfo=UTC)  # 15:30 ET
    ctx = ctx_for(extras=margin_acct(margin=MarginValues(sma=-500, observed_at=at, source="tws")))
    (r,), _ = run(ctx, "margin.sma")
    assert r.severity is Severity.CRITICAL and r.facts["near_end_of_day_check"] is True
    morning = datetime(2026, 12, 11, 15, 0, tzinfo=UTC)  # 10:00 ET
    ctx = ctx_for(extras=margin_acct(margin=MarginValues(sma=-500, observed_at=morning)))
    assert run(ctx, "margin.sma")[0][0].severity is Severity.WARNING


def test_mg3_missing_sma_margin_vs_cash_account():
    results, ne = run(ctx_for(extras=margin_acct()), "margin.sma")
    assert ne[0].reason_code is NotEvaluatedReason.MISSING_DATA
    cash = HousekeepingExtras(account=AccountProfile(capability="cash"))
    results, ne = run(ctx_for(extras=cash), "margin.sma")
    assert ne[0].reason_code is NotEvaluatedReason.NOT_APPLICABLE


def test_mg4_look_ahead_deficit_is_warning():
    # Research: look-ahead EL -$1,200 -> warning.
    ctx = ctx_for(extras=margin_acct(margin=MarginValues(look_ahead_excess_liquidity=-1_200)))
    (r,), _ = run(ctx, "margin.look_ahead")
    assert r.severity is Severity.WARNING and "-$1,200" in r.title
    results, ne = run(ctx_for(extras=margin_acct()), "margin.look_ahead")
    assert ne[0].reason_code is NotEvaluatedReason.MISSING_DATA


def test_mg5_day_trades_shown_only_when_supplied_and_entity_subject():
    # Research: DayTradesRemaining = 1 -> info "1 day trade left".
    acct = AccountProfile(capability="margin", ib_entity="IBLLC-US")
    ctx = ctx_for(
        extras=HousekeepingExtras(account=acct, margin=MarginValues(day_trades_remaining=1))
    )
    (r,), _ = run(ctx, "margin.day_trades")
    assert r.severity is Severity.INFO and "1 day trades left" in r.title
    unlimited = HousekeepingExtras(account=acct, margin=MarginValues(day_trades_remaining=-1))
    assert run(ctx_for(extras=unlimited), "margin.day_trades") == ([], [])
    ireland = AccountProfile(capability="margin", ib_entity="IBIE")
    other = HousekeepingExtras(account=ireland, margin=MarginValues(day_trades_remaining=1))
    results, ne = run(ctx_for(extras=other), "margin.day_trades")
    assert not results and ne[0].reason_code is NotEvaluatedReason.NOT_APPLICABLE


def test_pdt_entity_gate():
    assert pdt_entity("IBLLC-US") is True
    assert pdt_entity("IB-UK") is True
    assert pdt_entity("IBCE") is False
    assert pdt_entity(None) is None


# == cash =======================================================================


def test_ca1_idle_cash_with_ibkr_interest_terms():
    # Research: cash $30,000, NLV $100,000, target 5% -> 30% > 15% -> info;
    # at IBKR the first $10,000 earns 0%.
    ctx = ctx_for(
        acct_summary=summary(cash=30_000),
        extras=HousekeepingExtras(rates=InterestRates(cash_rate=0.0364)),
    )
    (r,), _ = run(ctx, "cash.idle")
    assert r.severity is Severity.INFO
    assert r.facts["cash_share"] == pytest.approx(0.30)
    assert r.facts["threshold"] == pytest.approx(0.15)
    assert r.facts["no_interest_amount"] == pytest.approx(10_000)
    # $20,000 x 3.64% / 360 x 30 = $60.67 a month.
    assert r.facts["monthly_interest"] == pytest.approx(60.67, abs=0.01)
    assert "$10,000 of it earns no interest" in r.body


def test_ca1_below_threshold_and_scaled_rate_for_small_accounts():
    assert run(ctx_for(acct_summary=summary(cash=15_000)), "cash.idle") == ([], [])
    ctx = ctx_for(acct_summary=summary(nlv=50_000, cash=20_000))
    (r,), _ = run(ctx, "cash.idle")
    assert r.facts["rate_scale"] == pytest.approx(0.5)
    assert "50.0% of its posted rate" in r.body


def test_ca2_borrowing_while_holding_sgov():
    # Research: cash -$20,000, SGOV $50,000, rate 6.0% -> 20,000 x 0.06 / 360 x 30 = $100.
    ctx = ctx_for(
        [pos(stock("SGOV", AssetClass.ETF), 500, 100)],
        acct_summary=summary(cash=-20_000),
        extras=margin_acct(rates=InterestRates(margin_loan_rate=0.06)),
    )
    (r,), _ = run(ctx, "cash.borrow_with_cash_like")
    assert r.severity is Severity.WARNING
    assert r.facts["monthly_interest"] == pytest.approx(100.0)
    assert r.facts["cash_like_value"] == pytest.approx(50_000)
    assert "about $100.00 a month at 6.00%" in r.body


def test_ca3_margin_loan_bands():
    # Research: cash -$25,000, NLV $100,000 -> 25% -> warning.
    ctx = ctx_for(acct_summary=summary(cash=-25_000), extras=margin_acct())
    (r,), _ = run(ctx, "cash.margin_loan")
    assert r.severity is Severity.WARNING and r.facts["borrow_ratio"] == pytest.approx(0.25)
    assert "interest rate not supplied" in r.body
    ctx = ctx_for(acct_summary=summary(cash=-5_000), extras=margin_acct())
    assert run(ctx, "cash.margin_loan")[0][0].severity is Severity.INFO


def test_ca4_sale_of_position_bought_with_unsettled_proceeds():
    # Research: cash account: sell A Mon (settles Tue), buy B Mon, sell B Mon -> warning.
    a, b = stock("AAA"), stock("BBB")
    mon = D(2026, 12, 7)
    trades = [
        trade(a, mon, Side.SELL, 10, 100, hour=15),
        trade(b, mon, Side.BUY, 5, 150, hour=16),
        trade(b, mon, Side.SELL, 5, 152, hour=17),
    ]
    ctx = ctx_for(
        trades=trades, extras=HousekeepingExtras(account=AccountProfile(capability="cash"))
    )
    (r,), _ = run(ctx, "cash.unsettled_trading")
    assert r.severity is Severity.WARNING
    assert r.facts["funding_settle_date"] == "2026-12-08"
    assert r.facts["freeze_until_if_violation"] == "2027-03-07"
    assert "§220.8(c)" in r.body


def test_ca4_resale_after_settlement_is_fine_and_ira_margin_is_out_of_scope():
    a, b = stock("AAA"), stock("BBB")
    trades = [
        trade(a, D(2026, 12, 7), Side.SELL, 10, 100),
        trade(b, D(2026, 12, 7), Side.BUY, 5, 150, hour=16),
        trade(b, D(2026, 12, 8), Side.SELL, 5, 152),
    ]
    cash = HousekeepingExtras(account=AccountProfile(capability="cash"))
    assert run(ctx_for(trades=trades, extras=cash), "cash.unsettled_trading") == ([], [])
    ira_margin = HousekeepingExtras(account=AccountProfile(capability="margin", is_ira=True))
    results, ne = run(ctx_for(trades=trades, extras=ira_margin), "cash.unsettled_trading")
    assert not results and ne[0].reason_code is NotEvaluatedReason.NOT_APPLICABLE
    results, ne = run(ctx_for(trades=trades), "cash.unsettled_trading")
    assert ne[0].reason_code is NotEvaluatedReason.MISSING_DATA  # account type unknown


@pytest.mark.parametrize(
    ("source", "lang", "where"),
    [
        ("ibkr_flex", "en", "Account Capabilities field of the IBKR Flex statement"),
        ("ibkr_flex", "zh", "IBKR Flex 报表的 Account Capabilities 字段"),
        ("csv", "en", "A CSV import does not carry it"),
        ("csv", "zh", "CSV 导入的数据不含这一信息"),
        ("manual", "en", "The broker data does not report it"),
        ("manual", "zh", "券商数据没有提供这一信息"),
    ],
)
def test_unknown_account_type_names_the_source_and_the_account_setting(source, lang, where):
    # Only cash vs margin is missing (IRA falls back to the tax profile), and
    # the account settings fill in what the broker data leaves unknown.
    trades = [trade(stock("AAA"), D(2026, 12, 7), Side.SELL, 10, 100)]
    negative = {
        "acct_summary": summary(cash=-12),
        "cash_balances": [CashBalance(currency="USD", amount=-12, amount_base=-12)],
    }
    for check, kw in (
        ("cash.unsettled_trading", {"trades": trades}),
        ("cash.negative_no_borrow", negative),
    ):
        results, (ne,) = run(ctx_for(source=source, lang=lang, **kw), check)
        assert not results and ne.reason_code is NotEvaluatedReason.MISSING_DATA
        assert where in ne.reason
        if lang == "en":
            assert "cash or a margin account" in ne.reason
            assert "set the account type in Settings" in ne.reason
            assert "IRA" not in ne.reason
        else:
            assert "现金账户还是保证金账户" in ne.reason
            assert "在设置中填写账户类型" in ne.reason
            assert "IRA" not in ne.reason
        assert ne.detail == {"missing": "account_type", "broker_source": source}


def test_ca5_negative_cash_in_ira_is_critical():
    # Research: IRA cash -$12 -> critical.
    ctx = ctx_for(
        acct_summary=summary(cash=-12),
        cash_balances=[CashBalance(currency="USD", amount=-12, amount_base=-12)],
        tax=TaxConfig(profile="us_ira"),
    )
    (r,), _ = run(ctx, "cash.negative_no_borrow")
    assert r.severity is Severity.CRITICAL and "-$12.00" in r.title
    # The same in a margin account is a loan, not an anomaly.
    ctx = ctx_for(acct_summary=summary(cash=-12), extras=margin_acct())
    assert run(ctx, "cash.negative_no_borrow") == ([], [])
    results, ne = run(ctx_for(acct_summary=summary(cash=-12)), "cash.negative_no_borrow")
    assert ne[0].reason_code is NotEvaluatedReason.MISSING_DATA


# == concentration ==============================================================


def test_cc1_single_name_with_option_delta_supplied():
    # Research: NVDA shares $15,000 + call delta exposure $7,000, NLV $100,000 -> 22%.
    call = opt("NVDA", D(2027, 6, 18), OptionRight.CALL, 150)
    ctx = ctx_for(
        [pos(stock("NVDA"), 100, 150), pos(call, 1, 30)],
        extras=HousekeepingExtras(position_exposures={call.key: 7_000}),
    )
    (r,), _ = run(ctx, "concentration.single_name")
    assert r.severity is Severity.WARNING
    assert r.facts["share"] == pytest.approx(0.22)
    assert r.facts["direct_share"] == pytest.approx(0.15)
    assert r.facts["options_delta_share"] == pytest.approx(0.07)
    assert "+15.0% held directly" in r.body and "+7.0% delta from options" in r.body


def test_cc1_bands_and_exemptions():
    ctx = ctx_for(
        [
            pos(stock("AAA"), 360, 100),  # 36% -> critical
            pos(stock("BBB"), 110, 100),  # 11% -> info
            pos(stock("SPY", AssetClass.ETF), 400, 100),  # broad index: exempt
            pos(stock("SGOV", AssetClass.ETF), 300, 100),  # cash-like: exempt
        ]
    )
    results, _ = run(ctx, "concentration.single_name")
    assert {r.facts["symbol"]: r.severity for r in results} == {
        "AAA": Severity.CRITICAL,
        "BBB": Severity.INFO,
    }


def test_cc1_option_delta_from_its_own_mark_and_unpriced_option():
    call = opt("XYZ", D(2027, 6, 18), OptionRight.CALL, 100)
    unpriced = opt("ABC", D(2027, 6, 18), OptionRight.CALL, 100)
    ctx = ctx_for(
        [pos(call, 10, 12.0), pos(unpriced, 1, 5.0)],
        closes={"XYZ": {AS_OF: 100.0}},
    )
    results, ne = run(ctx, "concentration.single_name")
    (r,) = results
    # An at-the-money call has a delta near 0.55: 10 x 100 x 0.55 x $100 = about $55,000.
    assert 0.5 < r.facts["share"] < 0.6
    assert ne[0].instrument_keys == [unpriced.key]


def test_cc2_cluster_concentration():
    # Research: NVDA 22% + SOXX 19% = 41% -> warning.
    ctx = ctx_for(
        [pos(stock("NVDA"), 220, 100), pos(stock("SOXX", AssetClass.ETF), 190, 100)],
        extras=HousekeepingExtras(
            clusters=[
                ClusterInput(name="Semiconductors", members=["NVDA", "SOXX"], mean_correlation=0.88)
            ]
        ),
    )
    (r,), _ = run(ctx, "concentration.cluster")
    assert r.severity is Severity.WARNING
    assert r.facts["share"] == pytest.approx(0.41)
    assert "0.88" in r.body and "Semiconductors (NVDA, SOXX) is 41.0%" in r.title


def test_cc2_without_risk_report_is_not_evaluated():
    results, ne = run(ctx_for([pos(stock("NVDA"), 220, 100)]), "concentration.cluster")
    assert not results and ne[0].reason_code is NotEvaluatedReason.MISSING_DATA


def test_cc3_leftovers():
    # Research: 0.37 GOOG worth $70 -> info.
    old_lot = Lot(
        instrument_key="OLD",
        open_datetime=datetime(2025, 1, 6),
        quantity=4,
        cost_basis_price=90,
        cost_basis_money=360,
    )
    cheap = opt("XYZ", D(2027, 1, 15), OptionRight.PUT, 50)
    ctx = ctx_for(
        [
            pos(stock("GOOG"), 0.37, 70 / 0.37),
            pos(stock("OLD"), 4, 100),  # $400 = 0.4%, untouched since 2025-01-06
            pos(cheap, 1, 0.03),  # $3 option
            pos(stock("BIG"), 100, 100),
        ],
        lots=[old_lot],
    )
    (r,), _ = run(ctx, "concentration.leftovers")
    assert r.severity is Severity.INFO
    reasons = {p["instrument_key"]: p["reasons"] for p in r.facts["positions"]}
    assert reasons == {
        "GOOG": ["small", "fractional"],
        "OLD": ["stale"],
        cheap.key: ["option_small"],
    }
    assert r.facts["total_value"] == pytest.approx(473.0)
    assert "0.37 GOOG: $70.00" in r.body and "fractional-share permission" in r.body


def test_cc4_no_thesis():
    # Research: NVDA 22% with no thesis -> warning.
    now = datetime(2026, 1, 5, tzinfo=UTC)
    thesis = Thesis(
        id="t1",
        symbol="AAPL",
        created_at=now,
        updated_at=now,
        start_date=D(2026, 1, 5),
        summary="Services growth",
    )
    ctx = ctx_for(
        [pos(stock("NVDA"), 220, 100), pos(stock("AAPL"), 100, 100), pos(stock("TINY"), 10, 100)],
        extras=HousekeepingExtras(theses=[thesis]),
    )
    results, _ = run(ctx, "concentration.no_thesis")
    by_sev = {r.severity: r for r in results}
    assert by_sev[Severity.WARNING].facts["symbol"] == "NVDA"
    assert "NVDA (22.0% of the account) has no written thesis" == by_sev[Severity.WARNING].title
    assert by_sev[Severity.INFO].facts["symbols"] == ["TINY"]
    results, ne = run(ctx_for([pos(stock("NVDA"), 220, 100)]), "concentration.no_thesis")
    assert ne[0].reason_code is NotEvaluatedReason.MISSING_DATA


def test_cc5_stale_thesis():
    # Research: last reviewed 2026-05-01 -> info.
    created = datetime(2026, 1, 5, tzinfo=UTC)
    stale = Thesis(
        id="t1",
        symbol="NVDA",
        created_at=created,
        updated_at=created,
        start_date=D(2026, 1, 5),
        summary="AI demand",
    )
    fresh = Thesis(
        id="t2",
        symbol="AAPL",
        created_at=created,
        updated_at=datetime(2026, 11, 1, tzinfo=UTC),
        start_date=D(2026, 1, 5),
        summary="Services",
    )
    ctx = ctx_for(
        [pos(stock("NVDA"), 10, 100), pos(stock("AAPL"), 10, 100)],
        extras=HousekeepingExtras(
            theses=[stale, fresh], thesis_last_reviewed={"t1": D(2026, 5, 1)}
        ),
    )
    (r,), _ = run(ctx, "concentration.stale_thesis")
    assert r.facts["thesis_id"] == "t1" and r.facts["days_since_review"] == 224
    assert "last reviewed on 2026-05-01, 224 days ago" in r.body


# == corporate actions ==========================================================


def sec_event(form: str, day: date, symbol: str, **payload) -> Event:
    return Event.build(
        dedupe_key=f"sec:{form}:{symbol}:{day}",
        type=EventType.CORPORATE_ACTION if form.startswith("SC") else EventType.SEC_FILING,
        subtype=form,
        symbol=symbol,
        date=day,
        title=f"{symbol} filed {form}",
        source="sec_edgar",
        url="https://www.sec.gov/Archives/edgar/data/0/0-index.htm",
        payload={"form": form, **payload},
    )


def test_cx1_tender_offer_on_holding_is_warning():
    # Research: hold RPID; SC TO-T/A filed 2026-12-09 -> warning.
    ctx = ctx_for(
        [pos(stock("RPID"), 100, 5)],
        events=[
            sec_event("SC TO-T/A", D(2026, 12, 9), "RPID"),
            sec_event("SC TO-T", D(2026, 10, 1), "RPID"),  # older than 30 days
            sec_event("SC TO-T", D(2026, 12, 9), "OTHER"),  # not held
        ],
    )
    (r,), _ = run(ctx, "corporate.pending")
    assert r.severity is Severity.WARNING
    assert r.facts["reason"] == "tender"
    assert "election through your broker" in r.body


def test_cx1_delisting_form_items_and_deadline():
    events = [
        sec_event("25-NSE", D(2026, 12, 8), "AAA"),
        sec_event("8-K", D(2026, 12, 4), "BBB", items=["1.01", "9.01"]),
        sec_event("8-K", D(2026, 12, 4), "CCC", items=["2.02"]),
        sec_event("SC TO-I", D(2026, 12, 4), "DDD", election_deadline="2026-12-15"),
    ]
    ctx = ctx_for(
        [pos(stock(s), 10, 10) for s in ("AAA", "BBB", "CCC", "DDD")],
        events=events,
    )
    results, _ = run(ctx, "corporate.pending")
    by_sym = {r.instrument_keys[0]: r for r in results}
    assert set(by_sym) == {"AAA", "BBB", "DDD"}
    assert by_sym["AAA"].severity is Severity.CRITICAL
    assert by_sym["BBB"].facts["items"] == ["1.01"]
    assert by_sym["DDD"].severity is Severity.CRITICAL  # 2 trading days to the deadline
    assert by_sym["DDD"].deadline == D(2026, 12, 15)


def test_cx1_without_events_is_not_evaluated():
    results, ne = run(ctx_for([pos(stock("AAA"), 1, 1)]), "corporate.pending")
    assert ne[0].reason_code is NotEvaluatedReason.MISSING_DATA


def test_cx2_listing_and_halts():
    listing = ListingData(
        directory_date=AS_OF,
        previously_listed=["GONE", "NEW1", "HALT"],
        missing_days={"GONE": 2, "NEW1": 1},
        halts=[
            TradingHalt(symbol="HALT", halt_date=D(2026, 12, 10), reason_code="T1"),
            TradingHalt(symbol="BACK", halt_date=D(2026, 12, 10), resumed=True),
        ],
    )
    ctx = ctx_for(
        [pos(stock(s), 10, 10) for s in ("GONE", "NEW1", "HALT", "BACK", "OTCX")],
        extras=HousekeepingExtras(listing=listing),
    )
    results, _ = run(ctx, "corporate.listing")
    assert sorted(r.instrument_keys[0] for r in results) == ["GONE", "HALT"]
    assert all(r.severity is Severity.CRITICAL for r in results)
    results, ne = run(ctx_for([pos(stock("A"), 1, 1)]), "corporate.listing")
    assert ne[0].reason_code is NotEvaluatedReason.MISSING_DATA


def _split_ctx(qty_after: float, ratio: float = 10.0, prev_qty: float = 10.0) -> ReviewContext:
    prev = PortfolioSnapshot(
        account_id=ACCT,
        as_of=D(2024, 6, 7),
        source="ibkr_flex",
        positions=[pos(stock("NVDA"), prev_qty, 1200)],
        summary=summary(),
    )
    split = CorporateAction(
        symbol="NVDA", kind=CorporateActionKind.SPLIT, ex_date=D(2024, 6, 10), ratio=ratio
    )
    return ctx_for(
        [pos(stock("NVDA"), qty_after, 120)],
        as_of=D(2024, 6, 10),
        corporate_actions=[split],
        extras=HousekeepingExtras(previous_snapshot=prev),
    )


def test_cx3_split_reflected_and_not_reflected():
    # Research: NVDA 10:1 on 2024-06-10: 10 sh -> 100 sh OK; 10 -> 10 -> warning.
    (r,), _ = run(_split_ctx(100), "corporate.split")
    assert r.severity is Severity.INFO and r.facts["consistent"] is True
    assert "10-for-1" in r.title
    (r,), _ = run(_split_ctx(10), "corporate.split")
    assert r.severity is Severity.WARNING and r.facts["consistent"] is False
    assert r.facts["expected_quantity"] == pytest.approx(100)


def test_cx3_reverse_split_with_cash_in_lieu():
    # 1-for-10 on 25 shares -> 2.5; the half share is paid in cash -> 2 shares.
    (r,), _ = run(_split_ctx(2, ratio=0.1, prev_qty=25), "corporate.split")
    assert r.severity is Severity.WARNING  # reverse split
    assert r.facts["consistent"] is True and r.facts["fraction_cashed_out"] is True
    assert "1-for-10" in r.title


def test_cx3_without_previous_snapshot_is_not_evaluated():
    split = CorporateAction(
        symbol="NVDA", kind=CorporateActionKind.SPLIT, ex_date=D(2026, 12, 1), ratio=10.0
    )
    ctx = ctx_for([pos(stock("NVDA"), 100, 120)], corporate_actions=[split])
    results, ne = run(ctx, "corporate.split")
    assert not results and ne[0].instrument_keys == ["NVDA"]


def test_special_dividend_on_option_underlying():
    call = opt("XYZ", D(2027, 1, 15), OptionRight.CALL, 50)
    ev = Event.build(
        dedupe_key="dist:XYZ:2026-12-16",
        type=EventType.DISTRIBUTION,
        subtype="dividend",
        symbol="XYZ",
        date=D(2026, 12, 16),
        title="XYZ dividend",
        source="test",
        payload={"amount": 2.0, "ratio_to_recent_median": 8.0},
    )
    regular = ev.model_copy(update={"payload": {"amount": 0.26, "ratio_to_recent_median": 1.0}})
    ctx = ctx_for([pos(call, 1, 3.0)], events=[ev, regular])
    (r,), _ = run(ctx, "corporate.special_dividend")
    assert r.severity is Severity.INFO and r.facts["amount_per_share"] == 2.0
    assert "$0.125" in r.body


def test_corporate_helpers():
    assert canonical_form("SCHEDULE TO-T/A") == "SC TO-T"
    assert ratio_text(10.0) == "10-for-1"
    assert ratio_text(0.1) == "1-for-10"
    assert ratio_text(1.5) == "3-for-2"


def test_misc_texts_render_in_chinese():
    ctx = ctx_for(acct_summary=summary(cash=30_000), lang="zh")
    (r,), _ = run(ctx, "cash.idle")
    assert r.title == "账户有 30.0% 是未投资的现金"
    assert "不计利息" in r.body


# == review findings (second pass) ==============================================


def test_margin_values_reject_naive_timestamps():
    # A naive time would be read in the machine's own time zone: not reproducible.
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        MarginValues(sma=-500, observed_at=datetime(2026, 12, 11, 15, 30))


def test_mg3_stale_observation_is_not_critical_and_deadline_is_the_review_date():
    at = datetime(2026, 12, 9, 20, 30, tzinfo=UTC)  # 15:30 ET two days before AS_OF
    ctx = ctx_for(extras=margin_acct(margin=MarginValues(sma=-500, observed_at=at)))
    (r,), _ = run(ctx, "margin.sma")
    assert r.severity is Severity.WARNING
    assert r.facts["near_end_of_day_check"] is False
    assert r.deadline == AS_OF


def test_special_dividend_ignores_an_ordinary_dividend_raise():
    # Regular dividends are never adjusted by OCC, however large (research 8.1): a 30%
    # raise is not a special dividend. Five times the recent median is flagged.
    call = opt("XYZ", D(2027, 1, 15), OptionRight.CALL, 50)

    def dist(amount: float, ratio: float) -> Event:
        return Event.build(
            dedupe_key=f"dist:XYZ:{amount}",
            type=EventType.DISTRIBUTION,
            subtype="dividend",
            symbol="XYZ",
            date=D(2026, 12, 16),
            title="XYZ dividend",
            source="test",
            payload={"amount": amount, "ratio_to_recent_median": ratio},
        )

    ctx = ctx_for([pos(call, 1, 3.0)], events=[dist(0.65, 1.3)])
    assert run(ctx, "corporate.special_dividend") == ([], [])
    ctx = ctx_for([pos(call, 1, 3.0)], events=[dist(2.5, 5.0)])
    (r,), _ = run(ctx, "corporate.special_dividend")
    assert r.facts["amount_per_share"] == 2.5


def test_cx1_matches_a_lower_case_primary_symbol():
    ev = Event(
        id="e1",
        dedupe_key="sec:x",
        type=EventType.CORPORATE_ACTION,
        symbol="rpid",
        date=D(2026, 12, 9),
        title="Tender offer",
        source="sec_edgar",
        payload={"form": "SC TO-T"},
    )
    (r,), _ = run(ctx_for([pos(stock("RPID"), 100, 5)], events=[ev]), "corporate.pending")
    assert r.instrument_keys == ["RPID"]


def test_cc1_non_finite_supplied_exposure_falls_back_to_the_option_mark():
    call = opt("NVDA", D(2027, 1, 15), OptionRight.CALL, 100)
    ctx = ctx_for(
        [pos(stock("NVDA"), 150, 100), pos(call, 1, 10.0)],
        closes={"NVDA": {AS_OF: 100.0}},
        extras=HousekeepingExtras(position_exposures={call.key: float("nan")}),
    )
    (r,), ne = run(ctx, "concentration.single_name")
    assert not ne
    assert 0 < r.facts["options_delta_share"] < 0.1


def _stale_ctx(lot_day: date, trades: list[Trade] | None = None) -> ReviewContext:
    lot = Lot(
        instrument_key="OLD",
        open_datetime=datetime(lot_day.year, lot_day.month, lot_day.day),
        quantity=4,
        cost_basis_price=90,
        cost_basis_money=360,
    )
    return ctx_for([pos(stock("OLD"), 4, 100)], lots=[lot], trades=trades or [])


def test_cc3_stale_means_untouched_for_more_than_365_days():
    # AS_OF 2026-12-11; 365 days earlier is 2025-12-11.
    assert run(_stale_ctx(D(2025, 12, 11)), "concentration.leftovers") == ([], [])
    (r,), _ = run(_stale_ctx(D(2025, 12, 10)), "concentration.leftovers")
    assert r.facts["positions"][0]["reasons"] == ["stale"]


def test_cc3_trade_in_another_household_account_does_not_refresh_the_position():
    other = trade(stock("OLD"), D(2026, 11, 2), Side.BUY, 1, 100, account="U2")
    (r,), _ = run(_stale_ctx(D(2025, 1, 6), [other]), "concentration.leftovers")
    assert r.facts["positions"][0]["reasons"] == ["stale"]
    mine = trade(stock("OLD"), D(2026, 11, 2), Side.BUY, 1, 100)
    assert run(_stale_ctx(D(2025, 1, 6), [mine]), "concentration.leftovers") == ([], [])


# == end-to-end run fixes (2026-12) =============================================


def test_cc1_direct_holding_only_does_not_repeat_the_share():
    # A plain holding: the second figure would equal the first, so it is left out.
    ctx = ctx_for([pos(stock("GLD", AssetClass.ETF), 251, 100)])
    (r,), _ = run(ctx, "concentration.single_name")
    assert r.facts["share"] == pytest.approx(0.251)
    assert r.body == "GLD is 25.1% of your account ($25,100)."
    assert "itself" not in r.body and r.body.count("25.1%") == 1
    zh = ctx_for([pos(stock("GLD", AssetClass.ETF), 251, 100)], lang="zh")
    (rz,), _ = run(zh, "concentration.single_name")
    assert rz.body == "GLD 占你账户的 25.1%（$25,100）。"


def test_cc1_options_only_says_where_the_exposure_comes_from_without_repeating_it():
    call = opt("XYZ", D(2027, 6, 18), OptionRight.CALL, 100)
    ctx = ctx_for(
        [pos(call, 1, 30)],
        extras=HousekeepingExtras(position_exposures={call.key: 22_000}),
    )
    (r,), _ = run(ctx, "concentration.single_name")
    assert r.facts["share"] == pytest.approx(0.22)
    assert r.body.count("22.0%") == 1
    assert "all of it is delta from options" in r.body


def test_chinese_texts_use_the_glossary():
    import pathlib

    import portfolio_reviewer.analytics.housekeeping as hk

    folder = pathlib.Path(hk.__file__).parent
    for path in sorted(folder.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        # "you" is 你; net liquidation is 净清算价值; 复核 is the critic, not a date.
        for word in ("您", "净清算值", "占净资产", "论点", "复核日", "以后的复查"):
            assert word not in text, f"{path.name} contains {word}"


def test_cc4_unpriced_option_is_not_shown_as_zero_share():
    # Two NVDA puts with no underlying price: their delta cannot be computed, so
    # NVDA's share of the account is unknown. It must not be reported as 0.0%
    # nor put in the "smaller positions" bucket on that basis.
    put = opt("NVDA", D(2027, 1, 15), OptionRight.PUT, 120)
    ctx = ctx_for(
        [pos(put, 2, 8.40), pos(stock("TINY"), 10, 100), pos(stock("BIG"), 100, 100)],
        extras=HousekeepingExtras(theses=[]),
    )
    results, ne = run(ctx, "concentration.no_thesis")
    small = [r for r in results if "symbols" in r.facts]
    assert small and all("NVDA" not in r.facts["symbols"] for r in small)
    (unknown,) = [r for r in results if r.facts.get("symbol") == "NVDA"]
    assert unknown.severity is Severity.WARNING
    assert unknown.facts["share"] is None
    assert unknown.facts["unpriced_option_keys"] == [put.key]
    assert unknown.facts["option_market_value"] == pytest.approx(1680.0)
    assert "0.0%" not in unknown.title + unknown.body
    assert "not known" in unknown.title
    assert "1.7%" in unknown.body and "not its exposure" in unknown.body
    assert [n.instrument_keys for n in ne] == [[put.key]]
    zh, _ = run(
        ctx_for([pos(put, 2, 8.40)], extras=HousekeepingExtras(theses=[]), lang="zh"),
        "concentration.no_thesis",
    )
    assert "无法确定" in zh[0].title


def test_cc4_partly_unpriced_name_uses_the_priced_part_only_as_a_floor():
    put = opt("NVDA", D(2027, 1, 15), OptionRight.PUT, 120)
    # 10% held directly: above the 5% line even without the option -> warning, with a note.
    ctx = ctx_for(
        [pos(stock("NVDA"), 100, 100), pos(put, 2, 8.40)], extras=HousekeepingExtras(theses=[])
    )
    (r,), _ = run(ctx, "concentration.no_thesis")
    assert r.severity is Severity.WARNING and r.facts["share"] == pytest.approx(0.10)
    assert r.facts["share_is_lower_bound"] is True
    assert "could not be valued" in r.body
    # 2% held directly: below the line, but the option may add more -> size not known.
    ctx = ctx_for(
        [pos(stock("NVDA"), 20, 100), pos(put, 2, 8.40)], extras=HousekeepingExtras(theses=[])
    )
    (r,), _ = run(ctx, "concentration.no_thesis")
    assert r.severity is Severity.WARNING and r.facts["share"] is None
    assert r.facts["known_share"] == pytest.approx(0.02)


def test_cc2_reports_the_net_share_next_to_the_gross_share():
    # AAA has a protective put: its gross (long side) share is larger than its
    # net exposure. The risk section's cluster weight uses net exposure, so the
    # housekeeping finding must show the net figure too.
    put = opt("AAA", D(2027, 6, 18), OptionRight.PUT, 100)
    ctx = ctx_for(
        [pos(stock("AAA"), 300, 100), pos(stock("AAB"), 200, 100)],
        extras=HousekeepingExtras(
            clusters=[ClusterInput(name="Cluster 1", members=["AAA", "AAB"])],
            position_exposures={put.key: -8_000.0},
        ),
    )
    ctx.snapshot.positions.append(pos(put, 1, 5.0))
    (r,), _ = run(ctx, "concentration.cluster")
    assert r.facts["share"] == pytest.approx(0.50)
    assert r.facts["net_share"] == pytest.approx(0.42)
    assert r.facts["member_net_shares"] == {"AAA": pytest.approx(0.22), "AAB": pytest.approx(0.20)}
    assert "Net of the opposite side it is +42.0%." in r.body
    # Without opposite-side positions there is nothing to add.
    plain = ctx_for(
        [pos(stock("AAA"), 300, 100), pos(stock("AAB"), 200, 100)],
        extras=HousekeepingExtras(clusters=[ClusterInput(name="C", members=["AAA", "AAB"])]),
    )
    (r,), _ = run(plain, "concentration.cluster")
    assert "Net of" not in r.body and r.facts["net_share"] == pytest.approx(0.50)


@pytest.mark.parametrize(
    ("source", "lang", "expected", "absent"),
    [
        ("csv", "en", "CSV imports do not include margin values", "Flex"),
        ("csv", "zh", "CSV 导入的数据不包含保证金数据", "Flex"),
        ("ibkr_flex", "en", "IBKR's Flex reports do not include margin values", "CSV"),
        ("ibkr_flex_file", "zh", "IBKR 的 Flex 报表不包含保证金数据", "CSV"),
        ("other_broker", "en", "This broker source does not include margin values", "Flex"),
    ],
)
def test_margin_missing_names_the_configured_source(source, lang, expected, absent):
    # Nothing in the app accepts margin values, so the text must not say
    # "enter them yourself"; it names the source the statement came from.
    _, ne = run(ctx_for(extras=margin_acct(), source=source, lang=lang), "margin.sma")
    (n,) = ne
    assert expected in n.reason and absent not in n.reason
    assert "yourself" not in n.reason and "手动" not in n.reason


def test_cx1_8k_items_take_the_events_own_severity():
    # The SEC source grades 8-K items (5.03 low, 1.01 medium, 3.01 high); the
    # housekeeping result must agree with the finding made from the same event:
    # high -> warning, critical -> critical, anything lower -> info.
    from portfolio_reviewer.events.models import EventSeverity

    def graded(symbol, items, sev):
        ev = sec_event("8-K", D(2026, 12, 4), symbol, items=items)
        return ev.model_copy(update={"severity": sev})

    events = [
        graded("AAA", ["5.03", "9.01"], EventSeverity.LOW),
        graded("BBB", ["1.01"], EventSeverity.MEDIUM),
        graded("CCC", ["3.01"], EventSeverity.HIGH),
    ]
    ctx = ctx_for([pos(stock(s), 10, 10) for s in ("AAA", "BBB", "CCC")], events=events)
    results, _ = run(ctx, "corporate.pending")
    by_sym = {r.instrument_keys[0]: r for r in results}
    assert {s: r.severity for s, r in by_sym.items()} == {
        "AAA": Severity.INFO,
        "BBB": Severity.INFO,
        "CCC": Severity.WARNING,
    }
    assert {s: r.facts["event_severity"] for s, r in by_sym.items()} == {
        "AAA": "low",
        "BBB": "medium",
        "CCC": "high",
    }
    # A routine bylaws filing is described as such, not as a merger or a listing problem.
    assert "bylaws" in by_sym["AAA"].body
    assert "merger" not in by_sym["AAA"].body and "listing" not in by_sym["AAA"].body
    assert "listing standard" in by_sym["CCC"].body
    zh = ctx_for([pos(stock("AAA"), 10, 10)], events=events[:1], lang="zh")
    (r,), _ = run(zh, "corporate.pending")
    assert "章程" in r.body
