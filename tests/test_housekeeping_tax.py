"""Tax housekeeping checks: wash sales, holding periods, qualified dividends.

Expected values come from IRS Publication 550 worked examples and
hand-checkable examples. All symbols except public tickers are synthetic, and
every price and amount is made up.
"""

import json
import math
from datetime import UTC, date, datetime

import pytest

from portfolio_reviewer.analytics.housekeeping import (
    REGISTRY,
    CheckFamily,
    CheckResult,
    ClosedLot,
    HousekeepingContext,
    IdentityOverride,
    NotEvaluatedReason,
    Relation,
    register_check,
    run_checks,
    to_finding,
)
from portfolio_reviewer.analytics.housekeeping.base import exchange_date, fmt_qty, jsonable
from portfolio_reviewer.analytics.housekeeping.tax import (
    analyze_wash_sales,
    classify_covered_call,
    first_long_term_sale_date,
    first_safe_repurchase_date,
    qualified_dividend_held_days,
    qualified_dividend_hold_until,
    wash_window,
)
from portfolio_reviewer.config import TaxConfig
from portfolio_reviewer.findings.models import FindingKind, Severity
from portfolio_reviewer.marketdata.base import CorporateAction, CorporateActionKind
from portfolio_reviewer.models import (
    AccountSummary,
    AssetClass,
    Instrument,
    Lot,
    OptionRight,
    PortfolioSnapshot,
    Position,
    Side,
    Trade,
)

ACCT = "U1"
D = date


# -- builders ------------------------------------------------------------------


def stock(symbol: str, asset_class: AssetClass = AssetClass.STOCK) -> Instrument:
    return Instrument(symbol=symbol, asset_class=asset_class)


def option(und: str, expiry: date, right: OptionRight, strike: float) -> Instrument:
    return Instrument(
        symbol=f"{und} opt",
        asset_class=AssetClass.OPTION,
        underlying_symbol=und,
        expiry=expiry,
        strike=strike,
        right=right,
        multiplier=100,
    )


_seq = iter(range(1, 10_000))


def trade(
    inst: Instrument,
    day: date,
    side: Side,
    qty: float,
    *,
    total: float,
    account: str = ACCT,
    realized: float | None = None,
    trade_id: str | None = None,
    hour: int = 15,
) -> Trade:
    """``total`` is the gross amount of the trade (positive)."""
    return Trade(
        trade_id=trade_id or f"t{next(_seq)}",
        account_id=account,
        instrument=inst,
        trade_datetime=datetime(day.year, day.month, day.day, hour, 0, tzinfo=UTC),
        trade_date=day,
        side=side,
        quantity=qty,
        price=total / qty / inst.multiplier,
        proceeds=-total if side is Side.BUY else total,
        realized_pnl=realized,
    )


def buy(inst, day, qty, total, **kw) -> Trade:
    return trade(inst, day, Side.BUY, qty, total=total, **kw)


def sell(inst, day, qty, total, **kw) -> Trade:
    return trade(inst, day, Side.SELL, qty, total=total, **kw)


def position(inst: Instrument, qty: float, mark: float) -> Position:
    mv = qty * mark * inst.multiplier
    return Position(
        instrument=inst, quantity=qty, mark_price=mark, market_value=mv, market_value_base=mv
    )


def lot(inst: Instrument, day: date, qty: float, cost: float) -> Lot:
    return Lot(
        instrument_key=inst.key,
        open_datetime=datetime(day.year, day.month, day.day),
        quantity=qty,
        cost_basis_price=cost / qty / inst.multiplier,
        cost_basis_money=cost,
    )


def snapshot(as_of: date, positions=(), lots=()) -> PortfolioSnapshot:
    return PortfolioSnapshot(
        account_id=ACCT,
        as_of=as_of,
        source="test",
        positions=list(positions),
        lots=list(lots),
        summary=AccountSummary(net_liquidation=100_000.0, cash=10_000.0),
    )


def ctx_for(as_of: date, *, positions=(), lots=(), trades=(), **kw) -> HousekeepingContext:
    return HousekeepingContext(
        snapshot=snapshot(as_of, positions, lots), as_of=as_of, trades=list(trades), **kw
    )


def results(ctx: HousekeepingContext, check_id: str) -> list[CheckResult]:
    report = run_checks(ctx, only=[check_id], raise_errors=True)
    return [r for r in report.results if r.check_id == check_id]


# -- dates -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("acquired", "expected"),
    [
        (D(2025, 12, 15), D(2026, 12, 16)),  # long-term-soon example
        (D(2024, 1, 31), D(2025, 2, 1)),  # Pub 550 example (month end, both rules agree)
        (D(2024, 2, 29), D(2025, 3, 1)),  # leap day
        (D(2023, 2, 28), D(2024, 3, 1)),  # Rev. Rul. 66-7; the +1-day formula gives 02-29
        (D(2024, 2, 28), D(2025, 3, 1)),  # not a month end in a leap year
        (D(2024, 4, 30), D(2025, 5, 1)),
        (D(2023, 12, 31), D(2025, 1, 1)),
        (D(2024, 6, 15), D(2025, 6, 16)),
    ],
)
def test_first_long_term_sale_date(acquired, expected):
    assert first_long_term_sale_date(acquired) == expected


def test_pub550_holding_period_example():
    # Bought 2024-01-31: a sale on 2025-01-29 is short-term, on 2025-02-06 long-term.
    lt = first_long_term_sale_date(D(2024, 1, 31))
    assert D(2025, 1, 29) < lt <= D(2025, 2, 6)


def test_wash_window_and_safe_date():
    assert wash_window(D(2026, 12, 1)) == (D(2026, 11, 1), D(2026, 12, 31))
    assert first_safe_repurchase_date(D(2026, 12, 1)) == D(2027, 1, 1)


def test_qualified_dividend_counting_pub550():
    # Example 1: 32 days by the statute's count (Pub 550 prints 34) -> not qualified.
    held = qualified_dividend_held_days(D(2025, 7, 7), D(2025, 8, 8), D(2025, 7, 14))
    assert held == 32 and held <= 60
    # Example 2: 63 days (Pub 550 prints 61) -> qualified.
    held = qualified_dividend_held_days(D(2025, 7, 11), D(2025, 9, 12), D(2025, 7, 14))
    assert held == 63 and held > 60
    # Lot bought long before the window: capped at the 121-day window.
    assert qualified_dividend_held_days(D(2020, 1, 1), D(2026, 1, 1), D(2025, 7, 14)) == 121
    # Days with a hedge in place do not count.
    held = qualified_dividend_held_days(
        D(2025, 7, 11), D(2025, 9, 12), D(2025, 7, 14), [(D(2025, 8, 1), D(2025, 8, 10))]
    )
    assert held == 63 - 10


def test_qualified_dividend_hold_until():
    # Qualified-dividend prospective example.
    assert qualified_dividend_hold_until(D(2026, 12, 1), D(2026, 12, 5)) == D(2027, 1, 31)
    # A closed 10-day hedge pushes it out by 10 days (bought 2026-11-01: 2027-01-01 -> 01-11).
    hedge = [(D(2026, 12, 10), D(2026, 12, 19))]
    assert qualified_dividend_hold_until(D(2026, 11, 1), D(2026, 12, 5)) == D(2027, 1, 1)
    assert qualified_dividend_hold_until(D(2026, 11, 1), D(2026, 12, 5), hedge) == D(2027, 1, 11)
    # Bought 2026-12-01 the same hedge leaves too few days before the window ends 2027-02-03.
    assert qualified_dividend_hold_until(D(2026, 12, 1), D(2026, 12, 5), hedge) is None
    # An open-ended hedge blocks it.
    assert (
        qualified_dividend_hold_until(D(2026, 12, 1), D(2026, 12, 5), [(D(2026, 12, 10), None)])
        is None
    )
    # Preferred-stock rule: 90 days before, more than 90 needed.
    assert qualified_dividend_hold_until(
        D(2026, 12, 1), D(2026, 12, 5), days_before=90, required=91
    ) == D(2027, 3, 2)


@pytest.mark.parametrize(
    ("strike", "expiry", "written", "prior", "day_close", "expected"),
    [
        (110, D(2027, 1, 15), D(2026, 12, 20), 100.0, None, "suspends"),  # 26 days to expiry
        (110, D(2028, 3, 17), D(2026, 12, 1), 100.0, None, "possible"),  # over 12 months
        (95, D(2027, 3, 19), D(2026, 12, 1), 100.0, 100.5, "suspends"),  # in the money
        (100, D(2027, 3, 19), D(2026, 12, 1), 100.0, 100.5, "no_effect"),  # at the money
        (110, D(2027, 3, 19), D(2026, 12, 1), 100.0, 101.0, "no_effect"),  # out of the money
        (110, D(2027, 3, 19), D(2026, 12, 1), None, None, "possible"),  # no price
        (110, D(2027, 3, 19), D(2026, 12, 1), 100.0, 115.0, "possible"),  # gap day
    ],
)
def test_classify_covered_call(strike, expiry, written, prior, day_close, expected):
    assert classify_covered_call(strike, expiry, written, prior, day_close)[0] == expected


def test_exchange_date_uses_new_york_time():
    # 19:30 ET on 2026-12-11 is 00:30 UTC on 2026-12-12.
    assert exchange_date(datetime(2026, 12, 12, 0, 30, tzinfo=UTC)) == D(2026, 12, 11)
    assert exchange_date(datetime(2026, 12, 12)) == D(2026, 12, 12)


# -- tax.wash_sale.triggered: triggered wash sales -----------------------------------

NVDA = stock("NVDA")


def _nvda_case(replacement_account: str, profile: str) -> HousekeepingContext:
    # Example: buy 100 NVDA for $15,000, sell for $13,000 (loss $2,000),
    # buy 100 for $12,800 in another account within 30 days.
    trades = [
        buy(NVDA, D(2026, 3, 2), 100, 15_000),
        sell(NVDA, D(2026, 11, 10), 100, 13_000, trade_id="sale1"),
        buy(NVDA, D(2026, 11, 25), 100, 12_800, account=replacement_account, trade_id="rb"),
    ]
    return ctx_for(
        D(2026, 12, 12),
        trades=trades,
        account_tax_profiles={replacement_account: profile},
    )


def test_wash_sale_other_taxable_account():
    ctx = _nvda_case("B2", "us_taxable")
    [r] = results(ctx, "tax.wash_sale.triggered")
    assert r.severity is Severity.WARNING
    assert r.tax_pro
    assert r.facts["loss"] == 2000.0
    assert r.facts["disallowed_loss"] == 2000.0
    assert r.facts["allowed_loss"] == 0.0
    [m] = r.facts["replacements"]
    assert m["account_id"] == "B2"
    assert m["basis_adjustment"] == pytest.approx(2000.0)
    assert m["acquisition_cost"] == pytest.approx(12_800.0)
    assert m["adjusted_cost"] == pytest.approx(14_800.0)
    assert "$14,800.00" in r.body and "$2,000.00" in r.title
    assert "not tax advice" in r.body
    assert r.dedupe_key == "tax.wash_sale.triggered:U1:sale1"


def test_wash_sale_ira_replacement_is_critical_and_permanent():
    ctx = _nvda_case("IRA9", "us_ira")
    [r] = results(ctx, "tax.wash_sale.triggered")
    assert r.severity is Severity.CRITICAL
    [m] = r.facts["replacements"]
    assert m["in_ira"] is True
    assert m["basis_adjustment"] == 0.0
    assert m["adjusted_cost"] == pytest.approx(12_800.0)  # basis stays $12,800
    assert r.facts["permanently_disallowed_ira"] == 2000.0
    assert "Rev. Rul. 2008-5" in r.body


M = stock("MMM")  # stands for Pub 550's "M" stock


def test_pub550_example1_partial_lots():
    trades = [
        buy(M, D(2024, 9, 20), 100, 5_000),
        buy(M, D(2024, 12, 13), 50, 2_750, trade_id="b50"),
        buy(M, D(2024, 12, 20), 25, 1_125, trade_id="b25"),
        sell(M, D(2025, 1, 3), 100, 4_000, trade_id="s100"),
    ]
    ctx = ctx_for(D(2025, 3, 1), positions=[position(M, 75, 50.0)], trades=trades)
    [sale] = analyze_wash_sales(ctx).loss_sales
    assert sale.loss == pytest.approx(1000.0)
    assert sale.pnl_source == "computed"
    assert sale.disallowed_same == pytest.approx(750.0)
    by_id = {m.acquisition_trade_id: m for m in sale.same}
    assert by_id["b50"].adjusted_cost == pytest.approx(3_250.0)
    assert by_id["b25"].adjusted_cost == pytest.approx(1_375.0)
    [r] = results(ctx, "tax.wash_sale.triggered")
    assert r.facts["disallowed_loss"] == 750.0
    assert r.facts["allowed_loss"] == 250.0


def test_pub550_example2_first_shares_bought_absorb_the_loss():
    trades = [
        buy(M, D(2024, 9, 16), 100, 5_000),
        sell(M, D(2025, 1, 29), 100, 4_000, trade_id="s"),
        buy(M, D(2025, 2, 3), 50, 2_000, trade_id="b0203"),
        buy(M, D(2025, 2, 4), 50, 2_000, trade_id="b0204"),
        buy(M, D(2025, 2, 5), 50, 2_000, trade_id="b0205"),
        buy(M, D(2025, 2, 6), 50, 2_000, trade_id="b0206"),
    ]
    ctx = ctx_for(D(2025, 3, 15), positions=[position(M, 200, 40.0)], trades=trades)
    [sale] = analyze_wash_sales(ctx).loss_sales
    adj = {m.acquisition_trade_id: m.basis_adjustment for m in sale.same}
    assert adj == {"b0203": pytest.approx(500.0), "b0204": pytest.approx(500.0)}
    assert sale.disallowed_same == pytest.approx(1000.0)


def test_loss_on_one_block_is_not_netted_against_gains_on_others():
    # Pub 550 "loss and gain on same day": blocks at $158, $100 and $95 sold at $125.
    trades = [
        buy(M, D(2024, 9, 23), 100, 15_800),
        buy(M, D(2024, 10, 9), 100, 10_000),
        buy(M, D(2024, 10, 23), 100, 9_500),
        # The broker's realized P&L for the whole sale is a net gain of $2,200.
        sell(M, D(2024, 12, 27), 300, 37_500, realized=2_200.0, trade_id="s300"),
        buy(M, D(2025, 1, 10), 250, 30_000, trade_id="b250"),
    ]
    ctx = ctx_for(D(2025, 3, 1), positions=[position(M, 250, 120.0)], trades=trades)
    [sale] = analyze_wash_sales(ctx).loss_sales
    assert sale.loss == pytest.approx(3_300.0)
    assert sale.units_sold == 100
    [m] = sale.same
    assert m.share_equivalents == pytest.approx(100.0)
    assert m.disallowed_loss == pytest.approx(3_300.0)


def test_closed_lot_records_override_fifo():
    trades = [
        buy(M, D(2026, 1, 5), 100, 10_000, trade_id="old"),
        buy(M, D(2026, 11, 20), 100, 9_000, trade_id="new"),
        sell(M, D(2026, 12, 1), 100, 8_000, trade_id="s"),
    ]
    # The broker closed the November lot (specific identification), not the oldest.
    closed = [
        ClosedLot(
            account_id=ACCT,
            instrument_key="MMM",
            close_trade_id="s",
            open_trade_id="new",
            open_date=D(2026, 11, 20),
            quantity=100,
            cost_basis_money=9_000,
            realized_pnl=-1_000,
        )
    ]
    ctx = ctx_for(
        D(2026, 12, 12), positions=[position(M, 100, 80.0)], trades=trades, closed_lots=closed
    )
    [sale] = analyze_wash_sales(ctx).loss_sales
    assert sale.composition_source == "closed_lots"
    assert sale.loss == pytest.approx(1_000.0)
    # The sold November shares are not their own replacement; the January lot is
    # outside the window, so nothing matches yet.
    assert sale.same == []
    [r] = results(ctx, "tax.wash_sale.window_open")
    assert r.facts["loss_not_yet_disallowed"] == 1_000.0


def test_sold_shares_are_not_their_own_replacement_with_fifo():
    trades = [
        buy(M, D(2026, 11, 20), 100, 9_000),
        sell(M, D(2026, 12, 1), 100, 8_000),
    ]
    ctx = ctx_for(D(2026, 12, 12), trades=trades)
    [sale] = analyze_wash_sales(ctx).loss_sales
    assert sale.same == [] and sale.possible == []


def test_broker_reported_wash_sale_is_info():
    ctx = _nvda_case("B2", "us_taxable")
    ctx.broker_wash_sale_trade_ids = frozenset({"sale1"})
    [r] = results(ctx, "tax.wash_sale.triggered")
    assert r.severity is Severity.INFO
    assert r.facts["broker_reported"] is True
    assert "1099-B" in r.body


def test_wash_sale_triggered_window_still_open_is_mentioned():
    trades = [
        buy(NVDA, D(2026, 3, 2), 100, 15_000),
        sell(NVDA, D(2026, 12, 1), 100, 13_000, trade_id="s"),
        buy(NVDA, D(2026, 12, 8), 40, 5_000, trade_id="b40"),
    ]
    ctx = ctx_for(D(2026, 12, 12), positions=[position(NVDA, 40, 125.0)], trades=trades)
    [r] = results(ctx, "tax.wash_sale.triggered")
    assert r.facts["disallowed_loss"] == 800.0  # 2,000 x 40 / 100
    assert "2026-12-31" in r.body
    [w] = results(ctx, "tax.wash_sale.window_open")
    assert w.facts["loss_not_yet_disallowed"] == 1_200.0
    assert w.deadline == D(2027, 1, 1)


# -- option replacements ----------------------------------------------------------

GOOG = stock("GOOG")
GOOG_CALL = option("GOOG", D(2027, 3, 19), OptionRight.CALL, 300)
GOOG_PUT = option("GOOG", D(2027, 3, 19), OptionRight.PUT, 250)


def _goog_loss(extra: list[Trade]) -> HousekeepingContext:
    trades = [
        buy(GOOG, D(2026, 6, 1), 200, 60_000),
        sell(GOOG, D(2026, 12, 1), 200, 50_000, trade_id="gs"),  # loss $10,000
        *extra,
    ]
    return ctx_for(D(2026, 12, 12), trades=trades)


def test_bought_call_is_a_replacement_counted_by_multiplier():
    ctx = _goog_loss([buy(GOOG_CALL, D(2026, 12, 5), 1, 1_500, trade_id="call")])
    [sale] = analyze_wash_sales(ctx).loss_sales
    [m] = sale.same
    assert m.relation is Relation.SAME
    assert m.share_equivalents == pytest.approx(100.0)  # 1 contract x 100
    assert m.disallowed_loss == pytest.approx(5_000.0)  # half of the 200 shares
    [r] = results(ctx, "tax.wash_sale.triggered")
    assert any("multiplier" in a for a in r.assumptions)


def test_long_put_is_never_a_replacement():
    ctx = _goog_loss([buy(GOOG_PUT, D(2026, 12, 5), 1, 900)])
    [sale] = analyze_wash_sales(ctx).loss_sales
    assert sale.same == [] and sale.possible == []


def test_written_put_is_only_a_possible_replacement():
    ctx = _goog_loss([sell(GOOG_PUT, D(2026, 12, 5), 1, 900, trade_id="wp")])
    ctx.snapshot.positions.append(position(GOOG_PUT, -1, 9.0))
    [sale] = analyze_wash_sales(ctx).loss_sales
    assert sale.same == []
    [m] = sale.possible
    assert m.relation is Relation.POSSIBLE and m.share_equivalents == pytest.approx(100.0)
    assert results(ctx, "tax.wash_sale.triggered") == []
    [r] = results(ctx, "tax.wash_sale.possible")
    assert r.severity is Severity.INFO
    assert "IRS has not ruled" in r.body


def test_opening_flag_keeps_a_written_put_when_the_snapshot_lacks_it():
    wp = sell(GOOG_PUT, D(2026, 12, 5), 1, 900, trade_id="wp").model_copy(
        update={"is_opening": True}
    )
    ctx = _goog_loss([wp])
    analysis = analyze_wash_sales(ctx)
    assert [m.acquisition_trade_id for m in analysis.loss_sales[0].possible] == ["wp"]
    assert analysis.history_gaps == [GOOG_PUT.key]


def test_option_loss_and_other_series_is_possible():
    other = option("GOOG", D(2027, 6, 18), OptionRight.CALL, 320)
    trades = [
        buy(GOOG_CALL, D(2026, 10, 1), 2, 4_000),
        sell(GOOG_CALL, D(2026, 12, 1), 2, 1_000, trade_id="cs"),  # loss $3,000
        buy(other, D(2026, 12, 3), 2, 1_200),
    ]
    ctx = ctx_for(D(2026, 12, 12), trades=trades)
    [sale] = analyze_wash_sales(ctx).loss_sales
    assert sale.same == []
    assert [m.relation for m in sale.possible] == [Relation.POSSIBLE]


def test_index_options_are_excluded():
    spx = option("SPX", D(2027, 3, 19), OptionRight.CALL, 6000)
    trades = [
        buy(spx, D(2026, 10, 1), 1, 9_000),
        sell(spx, D(2026, 12, 1), 1, 4_000),
        buy(spx, D(2026, 12, 3), 1, 4_100),
    ]
    assert analyze_wash_sales(ctx_for(D(2026, 12, 12), trades=trades)).loss_sales == []


# -- tax.wash_sale.possible: user-linked ETF pairs ------------------------------------

ETF_A = stock("AAAX", AssetClass.ETF)
ETF_B = stock("BBBX", AssetClass.ETF)


def _etf_pair(overrides) -> HousekeepingContext:
    trades = [
        buy(ETF_A, D(2026, 6, 1), 10, 6_000),
        sell(ETF_A, D(2026, 12, 1), 10, 5_500, trade_id="as"),
        buy(ETF_B, D(2026, 12, 3), 10, 5_510),
    ]
    return ctx_for(
        D(2026, 12, 12),
        positions=[position(ETF_B, 10, 551.0)],
        trades=trades,
        identity_overrides=overrides,
    )


def test_etf_pair_marked_possible():
    ctx = _etf_pair([IdentityOverride(symbol_a="AAAX", symbol_b="bbbx", relation="possible")])
    assert results(ctx, "tax.wash_sale.triggered") == []
    [r] = results(ctx, "tax.wash_sale.possible")
    assert r.severity is Severity.INFO
    assert r.facts["possibly_disallowed_loss"] == 500.0
    assert "substantially identical" in r.body


def test_etf_pair_default_is_different_and_user_can_mark_same():
    assert analyze_wash_sales(_etf_pair([])).loss_sales[0].possible == []
    ctx = _etf_pair([IdentityOverride(symbol_a="AAAX", symbol_b="BBBX", relation="same")])
    [r] = results(ctx, "tax.wash_sale.triggered")
    assert r.facts["disallowed_loss"] == 500.0


# -- tax.wash_sale.window_open: window open ---------------------------------------


def _goog_window(as_of: date, **kw) -> HousekeepingContext:
    trades = [
        buy(GOOG, D(2026, 6, 1), 50, 15_000),
        sell(GOOG, D(2026, 12, 1), 50, 14_000, trade_id="g50"),
    ]
    return ctx_for(as_of, trades=trades, **kw)


def test_wash_window_open_example():
    [r] = results(_goog_window(D(2026, 12, 12)), "tax.wash_sale.window_open")
    assert r.severity is Severity.INFO
    assert r.deadline == D(2027, 1, 1)
    assert r.facts["last_wash_date"] == "2026-12-31"
    assert "through 2026-12-31" in r.body and "Safe from 2027-01-01" in r.body
    assert r.facts["drip_on"] is None
    assert any("dividend reinvestment" in a for a in r.assumptions)


def test_wash_window_drip_or_open_order_raises_to_warning():
    [r] = results(
        _goog_window(D(2026, 12, 12), drip_symbols=frozenset({"GOOG"})),
        "tax.wash_sale.window_open",
    )
    assert r.severity is Severity.WARNING and r.facts["drip_on"] is True
    [r] = results(
        _goog_window(D(2026, 12, 12), open_buy_order_keys=frozenset({"GOOG"})),
        "tax.wash_sale.window_open",
    )
    assert r.severity is Severity.WARNING


def test_wash_window_closed():
    assert results(_goog_window(D(2027, 1, 1)), "tax.wash_sale.window_open") == []
    assert len(results(_goog_window(D(2026, 12, 31)), "tax.wash_sale.window_open")) == 1


# -- tax.wash_sale.recent_purchase: recent purchases ----------------------------------

SOXX = stock("SOXX", AssetClass.ETF)


def test_recent_purchase_example():
    # Lot of 100 SOXX bought 2025-06-02 at $300, mark $250; 10 SOXX bought 2026-11-20.
    trades = [buy(SOXX, D(2026, 11, 20), 10, 2_550, trade_id="r10")]
    ctx = ctx_for(
        D(2026, 12, 12),
        positions=[position(SOXX, 110, 250.0)],
        lots=[lot(SOXX, D(2025, 6, 2), 100, 30_000), lot(SOXX, D(2026, 11, 20), 10, 2_550)],
        trades=trades,
    )
    [r] = results(ctx, "tax.wash_sale.recent_purchase")
    assert r.severity is Severity.INFO
    assert r.deadline == D(2026, 12, 21)
    [old] = r.facts["lots"]  # the November lot is not its own replacement
    assert old["acquired"] == "2025-06-02"
    assert old["unrealized_loss"] == 5_000.0
    assert old["affected_share_equivalents"] == 10.0
    assert old["deferred_if_sold_today"] == 500.0
    assert "$500.00" in r.body and "2026-12-21" in r.body


def test_recent_purchase_no_result_without_recent_purchase_or_without_loss():
    lots = [lot(SOXX, D(2025, 6, 2), 100, 30_000)]
    old_buy = [buy(SOXX, D(2026, 10, 1), 10, 2_550)]
    ctx = ctx_for(
        D(2026, 12, 12), positions=[position(SOXX, 110, 250.0)], lots=lots, trades=old_buy
    )
    assert results(ctx, "tax.wash_sale.recent_purchase") == []
    recent = [buy(SOXX, D(2026, 11, 20), 10, 2_550)]
    ctx = ctx_for(D(2026, 12, 12), positions=[position(SOXX, 110, 350.0)], lots=lots, trades=recent)
    assert results(ctx, "tax.wash_sale.recent_purchase") == []


# -- short sales ---------------------------------------------------------------------


def test_short_cover_loss_with_reshort():
    trades = [
        sell(GOOG, D(2026, 11, 2), 10, 2_800),
        buy(GOOG, D(2026, 11, 20), 10, 3_000, trade_id="cover"),  # loss $200
        sell(GOOG, D(2026, 12, 2), 10, 3_050, trade_id="reshort"),
    ]
    ctx = ctx_for(D(2026, 12, 12), positions=[position(GOOG, -10, 305.0)], trades=trades)
    [r] = results(ctx, "tax.wash_sale.short_sale")
    assert r.facts["loss"] == pytest.approx(200.0)
    assert r.facts["reshort_trade_ids"] == ["reshort"]


# -- tax.holding.long_term_soon --------------------------------------------------------


def test_long_term_soon_gain_within_a_week_is_warning():
    ctx = ctx_for(
        D(2026, 12, 12),
        positions=[position(NVDA, 40, 140.0)],
        lots=[lot(NVDA, D(2025, 12, 15), 40, 4_000)],  # gain $1,600
    )
    [r] = results(ctx, "tax.holding.long_term_soon")
    assert r.severity is Severity.WARNING
    assert r.deadline == D(2026, 12, 16)
    assert r.facts["days_left"] == 4
    assert r.facts["unrealized_pnl"] == 1_600.0
    assert "becomes long-term on 2026-12-16" in r.body and "$1,600.00" in r.body


def test_long_term_soon_loss_is_info_and_far_lots_are_silent():
    ctx = ctx_for(
        D(2026, 12, 12),
        positions=[position(NVDA, 60, 90.0)],
        lots=[
            lot(NVDA, D(2025, 12, 15), 40, 4_000),  # loss, 4 days
            lot(NVDA, D(2025, 6, 1), 10, 1_000),  # already long-term
            lot(NVDA, D(2026, 6, 1), 10, 1_000),  # far away
        ],
    )
    [r] = results(ctx, "tax.holding.long_term_soon")
    assert r.severity is Severity.INFO
    assert "short-term character" in r.body


def test_long_term_soon_month_end_lot_uses_rev_rul_66_7():
    ctx = ctx_for(
        D(2026, 12, 12),
        positions=[position(NVDA, 10, 100.0)],
        lots=[lot(NVDA, D(2025, 12, 31), 10, 1_000)],
    )
    [r] = results(ctx, "tax.holding.long_term_soon")
    assert r.deadline == D(2027, 1, 1)
    assert r.facts["month_end_rule"] is True
    assert any("Rev. Rul. 66-7" in a for a in r.assumptions)


def test_long_term_soon_wash_sale_replacement_tacks_holding_period():
    # Sold a lot held 300 days at a loss, rebought the next day: the new shares
    # carry the 300 days, so they turn long-term 300 days early.
    trades = [
        buy(M, D(2025, 2, 1), 100, 10_000),
        sell(M, D(2025, 11, 28), 100, 8_000),  # held 300 days
        buy(M, D(2025, 12, 1), 100, 8_100, trade_id="rep"),
    ]
    ctx = ctx_for(
        D(2026, 1, 20),
        positions=[position(M, 100, 85.0)],
        lots=[lot(M, D(2025, 12, 1), 100, 10_100)],
        trades=trades,
    )
    [r] = results(ctx, "tax.holding.long_term_soon")
    assert r.facts["tacked_days"] == 300
    assert r.facts["holding_start"] == "2025-02-04"  # 2025-12-01 minus 300 days
    assert r.deadline == D(2026, 2, 5)
    assert any("300 days" in a for a in r.assumptions)


def test_long_term_soon_not_evaluated_without_lots():
    ctx = ctx_for(D(2026, 12, 12), positions=[position(NVDA, 10, 100.0)])
    report = run_checks(ctx, only=["tax.holding.long_term_soon"], raise_errors=True)
    [ne] = report.not_evaluated
    assert ne.reason_code is NotEvaluatedReason.MISSING_DATA and ne.instrument_keys == ["NVDA"]


# -- tax.holding.hedge_clock -----------------------------------------------------------

SOXX_PUT = option("SOXX", D(2027, 1, 15), OptionRight.PUT, 250)


def test_hedge_clock_protective_put_on_short_term_lot():
    # Example: SOXX lot bought 2026-03-02, put bought 2026-12-10.
    trades = [
        buy(SOXX, D(2026, 3, 2), 100, 25_000),
        buy(SOXX_PUT, D(2026, 12, 10), 1, 700, trade_id="put"),
    ]
    ctx = ctx_for(
        D(2026, 12, 12),
        positions=[position(SOXX, 100, 260.0), position(SOXX_PUT, 1, 7.0)],
        lots=[lot(SOXX, D(2026, 3, 2), 100, 25_000)],
        trades=trades,
    )
    [r] = results(ctx, "tax.holding.hedge_clock")
    assert r.facts["hedges"][0]["kind"] == "long_put"
    assert r.facts["lots"][0]["acquired"] == "2026-03-02"
    assert "Put option as short sale" in r.body


def test_hedge_clock_put_hides_the_plain_long_term_date():
    trades = [
        buy(SOXX, D(2025, 12, 20), 100, 25_000),
        buy(SOXX_PUT, D(2026, 12, 10), 1, 700),
    ]
    ctx = ctx_for(
        D(2026, 12, 12),
        positions=[position(SOXX, 100, 260.0), position(SOXX_PUT, 1, 7.0)],
        lots=[lot(SOXX, D(2025, 12, 20), 100, 25_000)],
        trades=trades,
    )
    assert results(ctx, "tax.holding.long_term_soon") == []
    assert len(results(ctx, "tax.holding.hedge_clock")) == 1


def test_hedge_clock_out_of_the_money_covered_call_has_no_effect():
    call = option("SOXX", D(2027, 3, 19), OptionRight.CALL, 300)
    trades = [
        buy(SOXX, D(2026, 3, 2), 100, 25_000),
        sell(call, D(2026, 12, 1), 1, 500),
    ]
    ctx = ctx_for(
        D(2026, 12, 12),
        positions=[position(SOXX, 100, 260.0), position(call, -1, 4.0)],
        lots=[lot(SOXX, D(2026, 3, 2), 100, 25_000)],
        trades=trades,
        closes={"SOXX": {D(2026, 11, 30): 255.0, D(2026, 12, 1): 256.0}},
    )
    assert results(ctx, "tax.holding.hedge_clock") == []


# -- tax.dividend.qualified_holding ----------------------------------------------------

XYZ = stock("XYZQ")


def _div(ex: date, amount: float = 0.5) -> CorporateAction:
    return CorporateAction(
        symbol="XYZQ", kind=CorporateActionKind.DIVIDEND, ex_date=ex, amount=amount
    )


def test_qualified_dividend_pub550_example1_sold_too_early():
    trades = [
        buy(XYZ, D(2025, 7, 7), 10_000, 100_000),
        sell(XYZ, D(2025, 8, 8), 10_000, 101_000),
    ]
    ctx = ctx_for(D(2025, 8, 20), trades=trades, corporate_actions=[_div(D(2025, 7, 14), 0.2)])
    [r] = results(ctx, "tax.dividend.qualified_holding")
    assert r.facts["kind"] == "sold"
    assert r.facts["held_days"] == 32
    assert r.facts["dividend_amount"] == 2_000.0
    assert "ordinary income" in r.body


def test_qualified_dividend_pub550_example2_held_long_enough():
    trades = [
        buy(XYZ, D(2025, 7, 11), 10_000, 100_000),
        sell(XYZ, D(2025, 9, 12), 10_000, 101_000),
    ]
    ctx = ctx_for(D(2025, 9, 20), trades=trades, corporate_actions=[_div(D(2025, 7, 14), 0.2)])
    assert results(ctx, "tax.dividend.qualified_holding") == []


def test_qualified_dividend_prospective_hold_until():
    # Example: bought 2026-12-01, ex 2026-12-05, today 2026-12-12.
    ctx = ctx_for(
        D(2026, 12, 12),
        positions=[position(XYZ, 100, 50.0)],
        lots=[lot(XYZ, D(2026, 12, 1), 100, 5_000)],
        corporate_actions=[_div(D(2026, 12, 5))],
    )
    [r] = results(ctx, "tax.dividend.qualified_holding")
    assert r.deadline == D(2027, 1, 31)
    assert r.facts["held_days"] == 11
    assert r.facts["dividend_amount"] == 50.0
    assert "through 2027-01-31" in r.body and "$50.00" in r.body


def test_qualified_dividend_in_the_money_covered_call_pauses_the_count():
    call = option("XYZQ", D(2027, 3, 19), OptionRight.CALL, 45)
    trades = [
        buy(XYZ, D(2026, 11, 20), 100, 5_000),
        sell(call, D(2026, 11, 25), 1, 700),
    ]
    ctx = ctx_for(
        D(2026, 12, 12),
        positions=[position(XYZ, 100, 50.0), position(call, -1, 7.0)],
        lots=[lot(XYZ, D(2026, 11, 20), 100, 5_000)],
        trades=trades,
        corporate_actions=[_div(D(2026, 12, 5))],
        closes={"XYZQ": {D(2026, 11, 24): 50.0, D(2026, 11, 25): 50.5}},
    )
    [r] = results(ctx, "tax.dividend.qualified_holding")
    assert r.facts["held_days"] == 4  # 11-21 .. 11-24, then the call is open
    assert r.facts["hold_until"] is None
    assert "paused" in r.title


def test_qualified_dividend_call_without_prices_is_a_possibility():
    call = option("XYZQ", D(2027, 3, 19), OptionRight.CALL, 60)
    trades = [
        buy(XYZ, D(2026, 11, 20), 100, 5_000),
        sell(call, D(2026, 11, 25), 1, 100),
    ]
    ctx = ctx_for(
        D(2026, 12, 12),
        positions=[position(XYZ, 100, 50.0), position(call, -1, 1.0)],
        lots=[lot(XYZ, D(2026, 11, 20), 100, 5_000)],
        trades=trades,
        corporate_actions=[_div(D(2026, 12, 5))],
    )
    [r] = results(ctx, "tax.dividend.qualified_holding")
    assert r.deadline == D(2027, 1, 20)
    assert r.facts["hold_until_if_calls_suspend"] is None
    assert "may not qualify" in r.body


def test_qualified_dividend_not_evaluated_without_dividend_data():
    ctx = ctx_for(
        D(2026, 12, 12),
        positions=[position(XYZ, 100, 50.0)],
        lots=[lot(XYZ, D(2026, 12, 1), 100, 5_000)],
    )
    report = run_checks(ctx, only=["tax.dividend.qualified_holding"], raise_errors=True)
    assert report.results == []
    [ne] = report.not_evaluated
    assert ne.reason_code is NotEvaluatedReason.MISSING_DATA


# -- gating, data gaps, plumbing ---------------------------------------------------------

TAX_CHECKS = [cid for cid, spec in REGISTRY.items() if spec.family is CheckFamily.TAX]


@pytest.mark.parametrize("profile", ["us_ira", "non_us", "off"])
def test_tax_checks_gated_on_profile(profile):
    ctx = _nvda_case("B2", "us_taxable")
    ctx.tax = TaxConfig(profile=profile)
    report = run_checks(ctx, only=TAX_CHECKS, raise_errors=True)
    assert report.results == []
    assert {ne.check_id for ne in report.not_evaluated} == set(TAX_CHECKS)
    assert all(ne.reason_code is NotEvaluatedReason.TAX_PROFILE for ne in report.not_evaluated)
    assert report.checks_run == []


def test_no_trade_history_is_reported():
    ctx = ctx_for(D(2026, 12, 12), positions=[position(GOOG, 10, 300.0)])
    report = run_checks(ctx, only=["tax.wash_sale.triggered"], raise_errors=True)
    [ne] = report.not_evaluated
    assert ne.reason_code is NotEvaluatedReason.MISSING_DATA
    assert "no trade history" in ne.reason


def test_sale_with_unknown_loss_is_reported():
    # Shares held before the history starts, no realized P&L from the broker.
    trades = [sell(GOOG, D(2026, 12, 1), 10, 2_500, trade_id="mystery")]
    ctx = ctx_for(D(2026, 12, 12), trades=trades)
    report = run_checks(ctx, only=["tax.wash_sale.triggered"], raise_errors=True)
    [ne] = report.not_evaluated
    assert ne.detail["trade_ids"] == ["mystery"]


def test_prehistory_sale_uses_broker_realized_pnl():
    trades = [
        sell(GOOG, D(2026, 12, 1), 10, 2_500, realized=-400.0, trade_id="s"),
        buy(GOOG, D(2026, 12, 5), 10, 2_450, trade_id="b"),
    ]
    ctx = ctx_for(D(2026, 12, 12), positions=[position(GOOG, 10, 245.0)], trades=trades)
    [sale] = analyze_wash_sales(ctx).loss_sales
    assert sale.pnl_source == "broker" and sale.loss == pytest.approx(400.0)
    assert sale.disallowed_same == pytest.approx(400.0)


def test_chinese_rendering():
    ctx = _nvda_case("B2", "us_taxable")
    ctx.language = "zh"
    [r] = results(ctx, "tax.wash_sale.triggered")
    assert r.language == "zh"
    assert "不能抵扣" in r.title
    assert "税务专业人士" in r.body
    assert "$14,800.00" in r.body


def test_every_tax_result_is_json_safe_and_tax_pro():
    ctx = _nvda_case("B2", "us_taxable")
    report = run_checks(ctx, raise_errors=True)
    assert report.results
    dumped = json.dumps(report.model_dump(mode="json"), allow_nan=False)
    assert "NaN" not in dumped
    for r in report.results:
        if r.family is CheckFamily.TAX:
            assert r.tax_pro and r.assumptions
            assert any("account U1" in a for a in r.assumptions)


def test_to_finding_and_stable_dedupe():
    created = datetime(2026, 12, 12, 12, tzinfo=UTC)
    r1 = run_checks(_nvda_case("B2", "us_taxable"), raise_errors=True)
    r2 = run_checks(_nvda_case("B2", "us_taxable"), raise_errors=True)
    f1 = r1.findings("run-1", created)
    f2 = r2.findings("run-2", created)
    assert [f.dedupe_key for f in f1] == [f.dedupe_key for f in f2]
    assert f1[0].id != f2[0].id
    f = next(x for x in f1 if x.dedupe_key.startswith("tax.wash_sale.triggered"))
    assert f.kind is FindingKind.HOUSEKEEPING and f.agent == "rules"
    refs = {e.ref: e.value for e in f.evidence}
    idx = next(i for i, r in enumerate(r1.results) if r.check_id == "tax.wash_sale.triggered")
    assert refs[f"housekeeping.results.{idx}.facts.disallowed_loss"] == "2000.0"
    bare = to_finding(r1.results[idx], "run-1", created)
    assert bare.evidence == [] and bare.dedupe_key == f.dedupe_key


def test_check_result_rejects_nan_and_converts_dates():
    ok = CheckResult(
        check_id="x",
        family=CheckFamily.TAX,
        severity=Severity.INFO,
        title="t",
        body="b",
        as_of=D(2026, 12, 12),
        facts={"when": D(2026, 1, 2), "n": 1.5, "none": None},
        dedupe_key="x",
    )
    assert ok.facts["when"] == "2026-01-02"
    with pytest.raises(ValueError):
        CheckResult(
            check_id="x",
            family=CheckFamily.TAX,
            severity=Severity.INFO,
            title="t",
            body="b",
            as_of=D(2026, 12, 12),
            facts={"bad": math.nan},
            dedupe_key="x",
        )
    with pytest.raises(ValueError):
        jsonable({"bad": object()})


def test_registry_rejects_duplicates_and_unknown_ids():
    with pytest.raises(ValueError):

        @register_check("tax.wash_sale.triggered", family=CheckFamily.TAX)
        def clash(ctx):
            return []

    with pytest.raises(KeyError):
        run_checks(ctx_for(D(2026, 12, 12)), only=["no.such.check"])


def test_param_override():
    ctx = ctx_for(
        D(2026, 12, 12),
        positions=[position(NVDA, 10, 100.0)],
        lots=[lot(NVDA, D(2026, 1, 1), 10, 1_000)],  # long-term on 2027-01-02, 21 days
        params={"tax.holding.long_term_soon.window_days": 10},
    )
    assert ctx.param("tax.holding.long_term_soon", "window_days") == 10
    assert results(ctx, "tax.holding.long_term_soon") == []
    ctx.params.clear()
    assert len(results(ctx, "tax.holding.long_term_soon")) == 1


def test_fmt_qty():
    assert fmt_qty(12.0) == "12" and fmt_qty(1500) == "1,500" and fmt_qty(12.3456) == "12.3456"


# -- lots, splits, distributions, bad inputs, executions -------------------------------


def test_same_day_lots_have_distinct_keys_and_replacement_shares_tack_once():
    # 50 shares held 300 days sold at a loss; 100 bought back the next trading day in
    # two orders. Only the first 50 bought replace the sold shares (Pub 550 order).
    trades = [
        buy(M, D(2025, 2, 1), 50, 5_000),
        sell(M, D(2025, 11, 28), 50, 4_000),
        buy(M, D(2025, 12, 1), 50, 4_050, trade_id="rep1", hour=14),
        buy(M, D(2025, 12, 1), 50, 4_050, trade_id="rep2", hour=15),
    ]
    first = lot(M, D(2025, 12, 1), 50, 5_050).model_copy(
        update={"open_datetime": datetime(2025, 12, 1, 14, tzinfo=UTC)}
    )
    second = lot(M, D(2025, 12, 1), 50, 4_050).model_copy(
        update={"open_datetime": datetime(2025, 12, 1, 15, tzinfo=UTC)}
    )
    ctx = ctx_for(
        D(2026, 1, 20), positions=[position(M, 100, 85.0)], lots=[second, first], trades=trades
    )
    [r] = results(ctx, "tax.holding.long_term_soon")
    assert r.facts["quantity"] == 50 and r.facts["tacked_days"] == 300
    assert r.deadline == D(2026, 2, 5)


def test_two_lots_bought_the_same_day_get_distinct_dedupe_keys():
    lots = [
        lot(NVDA, D(2025, 12, 15), 10, 1_000).model_copy(
            update={"open_datetime": datetime(2025, 12, 15, 15, tzinfo=UTC)}
        ),
        lot(NVDA, D(2025, 12, 15), 10, 1_100).model_copy(
            update={"open_datetime": datetime(2025, 12, 15, 18, tzinfo=UTC)}
        ),
    ]
    ctx = ctx_for(D(2026, 12, 12), positions=[position(NVDA, 20, 140.0)], lots=lots)
    report = run_checks(ctx, only=["tax.holding.long_term_soon"], raise_errors=True)
    keys = [r.dedupe_key for r in report.results]
    assert len(keys) == 2 and len(set(keys)) == 2
    ids = {f.id for f in report.findings("run", datetime(2026, 12, 12, tzinfo=UTC))}
    assert len(ids) == 2


def test_capital_gain_distribution_is_not_a_dividend():
    from portfolio_reviewer.events.models import DateStatus, Event, EventType

    def dist(subtype: str, payload: dict) -> Event:
        return Event.build(
            dedupe_key=f"dist:XYZQ:{subtype}",
            type=EventType.DISTRIBUTION,
            subtype=subtype,
            symbol="XYZQ",
            date=D(2026, 12, 5),
            date_status=DateStatus.OCCURRED,
            title="distribution",
            source="test",
            payload=payload,
        )

    base = dict(positions=[position(XYZ, 100, 50.0)], lots=[lot(XYZ, D(2026, 12, 1), 100, 5_000)])
    cg = dist("capital_gain", {"amount": 0.0, "capital_gain": 1.2})
    ctx = ctx_for(D(2026, 12, 12), events=[cg], **base)
    assert ctx.dividend_events() == []
    assert results(ctx, "tax.dividend.qualified_holding") == []
    both = dist("dividend+capital_gain", {"amount": 0.3, "capital_gain": 1.2})
    ctx = ctx_for(D(2026, 12, 12), events=[both], **base)
    [d] = ctx.dividend_events()
    assert d.amount_per_share == 0.3
    [r] = results(ctx, "tax.dividend.qualified_holding")
    assert r.facts["dividend_amount"] == 30.0


def test_nan_mark_does_not_break_the_checks():
    bad = position(NVDA, 40, 140.0).model_copy(update={"mark_price": math.nan})
    ctx = ctx_for(D(2026, 12, 12), positions=[bad], lots=[lot(NVDA, D(2025, 12, 15), 40, 4_000)])
    report = run_checks(ctx, only=["tax.holding.long_term_soon"])
    assert not [n for n in report.not_evaluated if n.reason_code is NotEvaluatedReason.ERROR]
    [r] = report.results
    assert r.facts["unrealized_pnl"] is None and r.deadline == D(2026, 12, 16)
    ctx = ctx_for(
        D(2026, 12, 12),
        positions=[bad],
        lots=[lot(NVDA, D(2025, 6, 2), 40, 8_000)],
        trades=[buy(NVDA, D(2026, 11, 20), 10, 1_500)],
    )
    report = run_checks(ctx, only=["tax.wash_sale.recent_purchase"], raise_errors=True)
    [ne] = report.not_evaluated
    assert ne.reason_code is NotEvaluatedReason.MISSING_DATA and ne.instrument_keys == ["NVDA"]


def test_split_in_the_history_is_applied_to_the_lots():
    # 10 shares bought before a 10-for-1 split are 100 shares after it. A later sale
    # of 50 closes half of that lot (cost $5,000) for $3,000: a $2,000 loss.
    split = CorporateAction(
        symbol="NVDA", kind=CorporateActionKind.SPLIT, ex_date=D(2026, 6, 10), ratio=10.0
    )
    trades = [
        buy(NVDA, D(2026, 2, 2), 10, 10_000, trade_id="pre"),
        buy(NVDA, D(2026, 7, 1), 50, 4_000, trade_id="post"),
        sell(NVDA, D(2026, 11, 2), 50, 3_000, trade_id="s"),
    ]
    ctx = ctx_for(
        D(2026, 11, 20),
        positions=[position(NVDA, 100, 60.0)],
        lots=[lot(NVDA, D(2026, 2, 2), 50, 5_000), lot(NVDA, D(2026, 7, 1), 50, 4_000)],
        trades=trades,
        corporate_actions=[split],
    )
    analysis = analyze_wash_sales(ctx)
    assert analysis.undetermined_trade_ids == []
    assert analysis.history_gaps == [] and analysis.lot_method_mismatch == []
    [sale] = analysis.loss_sales
    assert sale.loss == pytest.approx(2_000.0) and sale.pnl_source == "computed"
    assert sale.units_sold == 50 and sale.same == []


def test_closed_lot_quantity_sign_is_normalized():
    closed = ClosedLot(
        account_id=ACCT,
        instrument_key="MMM",
        close_trade_id="s",
        open_trade_id="new",
        open_date=D(2026, 11, 20),
        quantity=-100,  # IBKR prints closing quantities with the trade's sign
        cost_basis_money=9_000,
        realized_pnl=-1_000,
    )
    assert closed.quantity == 100
    trades = [
        buy(M, D(2026, 1, 5), 100, 10_000, trade_id="old"),
        buy(M, D(2026, 11, 20), 100, 9_000, trade_id="new"),
        sell(M, D(2026, 12, 1), 100, 8_000, trade_id="s"),
    ]
    ctx = ctx_for(
        D(2026, 12, 12), positions=[position(M, 100, 80.0)], trades=trades, closed_lots=[closed]
    )
    [sale] = analyze_wash_sales(ctx).loss_sales
    assert sale.loss == pytest.approx(1_000.0) and sale.units_sold == 100


def test_a_check_with_a_bad_output_does_not_break_the_run():
    @register_check("test.bad_output", family=CheckFamily.DATA)
    def bad(ctx):
        yield ctx.not_evaluated("other.id", NotEvaluatedReason.MISSING_DATA, "x")

    try:
        ctx = ctx_for(D(2026, 12, 12))
        report = run_checks(ctx, only=["test.bad_output"])
        [ne] = report.not_evaluated
        assert ne.check_id == "test.bad_output" and ne.reason_code is NotEvaluatedReason.ERROR
        with pytest.raises(ValueError):
            run_checks(ctx, only=["test.bad_output"], raise_errors=True)
    finally:
        REGISTRY.pop("test.bad_output", None)


def test_qualified_dividend_without_trades_says_sold_lots_were_not_checked():
    ctx = ctx_for(
        D(2026, 12, 12),
        positions=[position(XYZ, 100, 50.0)],
        lots=[lot(XYZ, D(2026, 12, 1), 100, 5_000)],
        corporate_actions=[_div(D(2026, 12, 5))],
    )
    report = run_checks(ctx, only=["tax.dividend.qualified_holding"], raise_errors=True)
    assert len(report.results) == 1
    [ne] = report.not_evaluated
    assert ne.reason_code is NotEvaluatedReason.MISSING_DATA and "trade history" in ne.reason


def test_broker_pnl_spread_over_lots_is_stated():
    # Two blocks held before the history; the broker's net P&L is spread over them.
    trades = [
        sell(GOOG, D(2026, 12, 1), 10, 2_500, realized=-400.0, trade_id="s"),
        buy(GOOG, D(2026, 12, 5), 10, 2_450, trade_id="b"),
    ]
    closed = [
        ClosedLot(
            account_id=ACCT,
            instrument_key="GOOG",
            close_trade_id="s",
            open_date=D(2025, 1, 2),
            quantity=q,
        )
        for q in (4, 6)
    ]
    ctx = ctx_for(
        D(2026, 12, 12),
        positions=[position(GOOG, 10, 245.0)],
        trades=trades,
        closed_lots=closed,
    )
    [sale] = analyze_wash_sales(ctx).loss_sales
    assert sale.pnl_source in ("broker", "broker_allocated")
    [r] = results(ctx, "tax.wash_sale.triggered")
    assert any("realized P&L" in a for a in r.assumptions)


def test_one_sale_filled_in_several_executions_is_not_its_own_replacement():
    # Both lots (200 shares) sold the same day in two fills: nothing is held
    # afterwards, so neither fill is replaced by the other fill's shares.
    trades = [
        buy(M, D(2026, 11, 2), 100, 10_000),
        buy(M, D(2026, 11, 20), 100, 9_500),
        sell(M, D(2026, 12, 1), 120, 9_600, trade_id="fill1", hour=15),
        sell(M, D(2026, 12, 1), 80, 6_400, trade_id="fill2", hour=16),
    ]
    ctx = ctx_for(D(2026, 12, 12), trades=trades)
    sales = analyze_wash_sales(ctx).loss_sales
    assert sorted(s.loss for s in sales) == pytest.approx([1_200.0, 2_300.0])  # 3,500 in all
    assert all(s.same == [] for s in sales)
    assert results(ctx, "tax.wash_sale.triggered") == []
    # A purchase after the sale still replaces it.
    ctx = ctx_for(D(2026, 12, 12), trades=[*trades, buy(M, D(2026, 12, 5), 50, 4_000)])
    assert len(results(ctx, "tax.wash_sale.triggered")) == 1


@pytest.mark.parametrize("bad", [math.nan, math.inf, 0.0, -5.0])
def test_covered_call_with_an_unusable_price_is_a_possibility(bad):
    expiry, written = D(2027, 3, 19), D(2026, 12, 1)
    assert classify_covered_call(95, expiry, written, bad, None) == ("possible", "no_price")
    # A bad writing-day close is ignored; the prior close still decides.
    assert classify_covered_call(95, expiry, written, 100.0, bad)[0] == "suspends"


# -- deadlines, inferred lots and how they are stated ---------------------------------------


def test_to_finding_carries_deadline_and_tax_pro():
    created = datetime(2026, 12, 12, 12, tzinfo=UTC)
    trades = [
        buy(NVDA, D(2026, 3, 2), 100, 15_000),
        sell(NVDA, D(2026, 12, 1), 100, 13_000, trade_id="s"),
    ]
    ctx = ctx_for(D(2026, 12, 12), trades=trades)
    [r] = results(ctx, "tax.wash_sale.window_open")
    assert r.deadline is not None and r.tax_pro
    f = to_finding(r, "run-1", created)
    assert f.deadline == r.deadline
    assert f.tax_pro is True
    plain = r.model_copy(update={"deadline": None, "tax_pro": False})
    g = to_finding(plain, "run-1", created)
    assert g.deadline is None and g.tax_pro is False


def test_fifo_inferred_lots_are_stated_in_the_result():
    # No closed-lot records from the broker: which shares the sale closed is
    # inferred first-in, first-out, and the result says so in text and facts.
    trades = [
        buy(NVDA, D(2026, 3, 2), 100, 15_000),
        sell(NVDA, D(2026, 11, 10), 100, 13_000, trade_id="sale1"),
        buy(NVDA, D(2026, 11, 25), 100, 12_800, trade_id="rb"),
    ]
    ctx = ctx_for(D(2026, 12, 12), positions=[position(NVDA, 100, 128.0)], trades=trades)
    [r] = results(ctx, "tax.wash_sale.triggered")
    assert r.facts["composition_source"] == "fifo"
    assert any("first-in, first-out" in a for a in r.assumptions)
    assert "first-in, first-out" in r.body
    zh = ctx_for(
        D(2026, 12, 12), positions=[position(NVDA, 100, 128.0)], trades=trades, language="zh"
    )
    [rz] = results(zh, "tax.wash_sale.triggered")
    assert any("先进先出" in a for a in rz.assumptions)


def test_qualified_dividend_sale_facts_say_how_lots_were_matched():
    trades = [
        buy(NVDA, D(2026, 10, 20), 100, 15_000),
        sell(NVDA, D(2026, 11, 20), 100, 15_500, trade_id="s"),
    ]
    ctx = ctx_for(
        D(2026, 12, 12),
        trades=trades,
        corporate_actions=[
            CorporateAction(
                symbol="NVDA",
                kind=CorporateActionKind.DIVIDEND,
                ex_date=D(2026, 11, 5),
                amount=0.5,
            )
        ],
    )
    [r] = results(ctx, "tax.dividend.qualified_holding")
    assert r.facts["kind"] == "sold"
    assert r.facts["composition_source"] == "fifo"
    assert any("first-in, first-out" in a for a in r.assumptions)
