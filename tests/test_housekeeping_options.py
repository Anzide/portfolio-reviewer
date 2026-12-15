"""Option housekeeping checks.

Expected values are hand-checkable examples. XYZ is a synthetic symbol and
every price is made up.
"""

import json
from datetime import date

import pytest

from portfolio_reviewer.analytics.housekeeping import NotEvaluatedReason
from portfolio_reviewer.analytics.housekeeping.runner import (
    AccountProfile,
    HousekeepingExtras,
    MarginValues,
    ReviewContext,
    run_all,
)
from portfolio_reviewer.findings.models import Severity
from portfolio_reviewer.marketdata.base import CorporateAction, CorporateActionKind, OptionQuote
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
C, P = OptionRight.CALL, OptionRight.PUT


def opt(und: str, expiry: date, right: OptionRight, strike: float, mult: float = 100) -> Instrument:
    return Instrument(
        symbol=f"{und} opt",
        asset_class=AssetClass.OPTION,
        underlying_symbol=und,
        expiry=expiry,
        strike=strike,
        right=right,
        multiplier=mult,
    )


def stock(symbol: str) -> Instrument:
    return Instrument(symbol=symbol, asset_class=AssetClass.STOCK)


def pos(inst: Instrument, qty: float, mark: float) -> Position:
    mv = qty * mark * inst.multiplier
    return Position(
        instrument=inst, quantity=qty, mark_price=mark, market_value=mv, market_value_base=mv
    )


def ctx_for(
    as_of: date,
    positions: list[Position],
    *,
    closes: dict[str, dict[date, float]] | None = None,
    nlv: float = 100_000,
    cash: float = 50_000,
    available_funds: float | None = None,
    extras: HousekeepingExtras | None = None,
    quotes: dict[str, OptionQuote] | None = None,
    corporate_actions: list[CorporateAction] | None = None,
    lang: str = "en",
) -> ReviewContext:
    snap = PortfolioSnapshot(
        account_id=ACCT,
        as_of=as_of,
        source="ibkr_flex",
        positions=positions,
        summary=AccountSummary(net_liquidation=nlv, cash=cash, available_funds=available_funds),
    )
    return ReviewContext(
        snapshot=snap,
        as_of=as_of,
        language=lang,  # type: ignore[arg-type]
        closes=closes or {},
        option_quotes=quotes or {},
        corporate_actions=corporate_actions or [],
        extras=extras or HousekeepingExtras(),
    )


def run(ctx: ReviewContext, check_id: str):
    report = run_all(ctx, only=[check_id], raise_errors=True)
    json.dumps(report.model_dump(mode="json"), allow_nan=False)
    return report.results, report.not_evaluated


def quote(inst: Instrument, bid: float, ask: float) -> OptionQuote:
    return OptionQuote(
        contract_symbol=inst.key.replace(" ", ""),
        underlying=inst.market_symbol,
        expiry=inst.expiry,
        right=inst.right,
        strike=inst.strike,
        bid=bid,
        ask=ask,
        multiplier=inst.multiplier,
    )


# -- options.expiry: expiry ----------------------------------------------------


def test_expiry_short_call_five_trading_days_out_is_info():
    # Example: short 2 XYZ 150C expiring 2026-12-18, today 2026-12-12 (Sat) -> 5 tdays, info.
    short = opt("XYZ", D(2026, 12, 18), C, 150)
    later = opt("XYZ", D(2026, 12, 28), C, 160)  # 10 trading days: not listed
    ctx = ctx_for(
        D(2026, 12, 12),
        [pos(short, -2, 1.10), pos(later, -1, 0.50)],
        closes={"XYZ": {D(2026, 12, 11): 140.0}},
    )
    results, ne = run(ctx, "options.expiry")
    assert len(results) == 1 and not ne
    r = results[0]
    assert r.severity is Severity.INFO
    assert r.facts["trading_days_to_expiry"] == 5
    assert r.facts["n_positions"] == 1
    assert r.deadline == D(2026, 12, 18)
    assert "short 2 XYZ 2026-12-18 150C" in r.body
    assert "out of the money by $10.00" in r.body
    assert "17:25 ET" in r.body


def test_expiry_one_day_short_is_warning_and_expiry_day_itm_short_is_critical():
    short = opt("XYZ", D(2026, 12, 18), C, 150)
    ctx = ctx_for(D(2026, 12, 17), [pos(short, -2, 1.0)], closes={"XYZ": {D(2026, 12, 17): 140.0}})
    (r,), _ = run(ctx, "options.expiry")
    assert r.severity is Severity.WARNING and r.facts["trading_days_to_expiry"] == 1
    ctx = ctx_for(D(2026, 12, 18), [pos(short, -2, 4.2)], closes={"XYZ": {D(2026, 12, 18): 154.10}})
    (r,), _ = run(ctx, "options.expiry")
    assert r.severity is Severity.CRITICAL
    assert "in the money by $4.10" in r.body
    assert "today" in r.title


def test_expiry_long_otm_one_day_out_stays_info():
    long = opt("XYZ", D(2026, 12, 18), P, 100)
    ctx = ctx_for(D(2026, 12, 17), [pos(long, 1, 0.2)], closes={"XYZ": {D(2026, 12, 17): 120.0}})
    (r,), _ = run(ctx, "options.expiry")
    assert r.severity is Severity.INFO


def test_expiry_missing_terms_and_expired_positions_are_not_evaluated():
    broken = Instrument(symbol="XYZ opt", asset_class=AssetClass.OPTION, underlying_symbol="XYZ")
    old = opt("XYZ", D(2026, 12, 4), C, 100)
    ctx = ctx_for(D(2026, 12, 12), [pos(broken, 1, 1.0), pos(old, 1, 0.0)])
    results, ne = run(ctx, "options.expiry")
    assert not results
    codes = sorted(n.reason_code for n in ne)
    assert codes == [NotEvaluatedReason.MISSING_DATA, NotEvaluatedReason.NOT_APPLICABLE]


# -- options.moneyness: moneyness ----------------------------------------------


def test_moneyness_long_itm_call_costing_more_than_available_funds_is_critical():
    # Example: long 2 XYZ 100C, S=101.50, available funds $3,500 -> buys 200 sh = $20,000.
    long = opt("XYZ", D(2026, 12, 18), C, 100)
    ctx = ctx_for(
        D(2026, 12, 18),
        [pos(long, 2, 1.5)],
        closes={"XYZ": {D(2026, 12, 18): 101.50}},
        available_funds=3_500,
    )
    (r,), ne = run(ctx, "options.moneyness")
    assert not ne
    assert r.severity is Severity.CRITICAL
    assert r.facts["in_the_money"] is True
    assert r.facts["shares"] == 200
    assert r.facts["strike_notional"] == 20_000
    assert r.facts["cost_base"] == 20_000
    assert "buy 200 shares of XYZ at $100.00, $20,000 in total" in r.body
    assert "$3,500" in r.body


def test_moneyness_close_exactly_at_strike_is_near_not_itm():
    # S close 100.00 -> not auto-exercised (needs >= $0.01); near the money -> warning.
    long = opt("XYZ", D(2026, 12, 18), C, 100)
    ctx = ctx_for(
        D(2026, 12, 18),
        [pos(long, 2, 0.05)],
        closes={"XYZ": {D(2026, 12, 18): 100.00}},
        available_funds=3_500,
    )
    (r,), _ = run(ctx, "options.moneyness")
    assert r.severity is Severity.WARNING
    assert r.facts["in_the_money"] is False
    assert "near the money" in r.title


def test_moneyness_one_cent_in_the_money_counts_and_short_call_uncovered():
    short = opt("XYZ", D(2026, 12, 18), C, 100)
    ctx = ctx_for(
        D(2026, 12, 18),
        [pos(short, -1, 0.05), pos(stock("XYZ"), 40, 100.01)],
        closes={"XYZ": {D(2026, 12, 18): 100.01}},
    )
    (r,), _ = run(ctx, "options.moneyness")
    assert r.facts["in_the_money"] is True
    assert r.severity is Severity.WARNING
    assert r.facts["resulting_short_shares"] == pytest.approx(60)
    assert "deliver 100 shares of XYZ" in r.body


def test_moneyness_far_otm_gives_nothing_and_missing_spot_is_not_evaluated():
    far = opt("XYZ", D(2026, 12, 18), C, 150)
    nospot = opt("ABC", D(2026, 12, 18), C, 50)
    ctx = ctx_for(
        D(2026, 12, 18),
        [pos(far, 1, 0.01), pos(nospot, 1, 0.5)],
        closes={"XYZ": {D(2026, 12, 18): 120.0}},
    )
    results, ne = run(ctx, "options.moneyness")
    assert not results
    assert len(ne) == 1 and ne[0].instrument_keys == [nospot.key]


# -- options.auto_exercise_cost: auto-exercise cost ----------------------------


def test_auto_exercise_itm_by_less_than_exit_cost_is_info():
    # Example: long 1 XYZ 50C, S close 50.03 -> intrinsic $3 < $0.65 + exit costs.
    long = opt("XYZ", D(2026, 12, 18), C, 50)
    ctx = ctx_for(
        D(2026, 12, 18),
        [pos(long, 1, 0.03)],
        closes={"XYZ": {D(2026, 12, 18): 50.03}},
        extras=HousekeepingExtras(exercise_instructions={long.key: "lapse"}),
    )
    (r,), _ = run(ctx, "options.auto_exercise_cost")
    assert r.severity is Severity.INFO
    assert r.facts["intrinsic_per_contract"] == pytest.approx(3.0)
    assert r.facts["exit_cost_per_contract"] == pytest.approx(3.65)
    assert r.facts["instruction_on_file"] == "lapse"
    assert "17:25 ET" in r.body


def test_auto_exercise_well_in_the_money_gives_nothing():
    long = opt("XYZ", D(2026, 12, 18), C, 50)
    ctx = ctx_for(D(2026, 12, 18), [pos(long, 1, 1.0)], closes={"XYZ": {D(2026, 12, 18): 51.0}})
    results, _ = run(ctx, "options.auto_exercise_cost")
    assert not results


# -- options.early_assignment_dividend: early assignment before ex-dividend ----


def _op4_ctx(as_of: date, bid: float = 10.10, ask: float = 10.30, amount: float | None = 0.50):
    short = opt("XYZ", D(2027, 1, 15), C, 100)
    ca = CorporateAction(
        symbol="XYZ", kind=CorporateActionKind.DIVIDEND, ex_date=D(2026, 12, 15), amount=amount
    )
    return short, ctx_for(
        as_of,
        [pos(short, -1, 10.2)],
        closes={"XYZ": {as_of: 110.0}},
        quotes={short.key: quote(short, bid, ask)},
        corporate_actions=[ca],
    )


def test_early_assignment_ex_date_next_trading_day_is_critical():
    # Example: short 1 XYZ 100C, S=110, mid 10.20 -> time value 0.20 < div 0.50,
    # ex 2026-12-15, today 2026-12-14 -> critical; owe 100 sh + $50.
    short, ctx = _op4_ctx(D(2026, 12, 14))
    (r,), ne = run(ctx, "options.early_assignment_dividend")
    assert not ne
    assert r.severity is Severity.CRITICAL
    assert r.facts["time_value"] == pytest.approx(0.20)
    assert r.facts["option_price_source"] == "quote_mid"
    assert r.facts["likely_exercise_date"] == "2026-12-14"
    assert r.facts["dividend_on_position"] == pytest.approx(50.0)
    assert r.deadline == D(2026, 12, 14)
    assert "short 100 XYZ on the ex-date and owe the $50.00 dividend" in r.body


def test_early_assignment_ex_date_within_five_trading_days_is_warning():
    _, ctx = _op4_ctx(D(2026, 12, 10))
    (r,), _ = run(ctx, "options.early_assignment_dividend")
    assert r.severity is Severity.WARNING


def test_early_assignment_time_value_above_dividend_gives_nothing():
    _, ctx = _op4_ctx(D(2026, 12, 14), bid=10.50, ask=10.70)  # time value 0.60 > 0.50
    results, _ = run(ctx, "options.early_assignment_dividend")
    assert not results


def test_early_assignment_unknown_dividend_amount_is_not_evaluated():
    short, ctx = _op4_ctx(D(2026, 12, 14), amount=None)
    results, ne = run(ctx, "options.early_assignment_dividend")
    assert not results
    assert ne[0].reason_code is NotEvaluatedReason.MISSING_DATA
    assert ne[0].instrument_keys == [short.key]


# -- options.pin_risk: pin risk ------------------------------------------------


def test_pin_risk_short_put_closing_inside_pin_band_is_warning():
    # Example: short 1 XYZ 100P, S close 100.02 -> within 0.50 band -> warning.
    short = opt("XYZ", D(2026, 12, 18), P, 100)
    ctx = ctx_for(
        D(2026, 12, 18), [pos(short, -1, 0.01)], closes={"XYZ": {D(2026, 12, 18): 100.02}}
    )
    (r,), _ = run(ctx, "options.pin_risk")
    assert r.severity is Severity.WARNING
    assert r.facts["band"] == pytest.approx(0.50)
    assert r.facts["distance"] == pytest.approx(0.02)
    assert "17:30 ET" in r.body


def test_pin_risk_outside_band_and_missing_close():
    short = opt("XYZ", D(2026, 12, 18), P, 100)
    ctx = ctx_for(D(2026, 12, 18), [pos(short, -1, 0.01)], closes={"XYZ": {D(2026, 12, 18): 100.6}})
    assert run(ctx, "options.pin_risk") == ([], [])
    ctx = ctx_for(D(2026, 12, 18), [pos(short, -1, 0.01)], closes={"XYZ": {D(2026, 12, 17): 100.0}})
    results, ne = run(ctx, "options.pin_risk")
    assert not results and ne[0].reason_code is NotEvaluatedReason.MISSING_DATA


# -- options.post_expiry_margin: post-expiry margin ----------------------------


def test_post_expiry_margin_ibkr_example_margin_deficit():
    # IBKR: 20 long 50C, S=51, equity $2,000 -> +2,000 sh ($102,000); Reg T 50% needs
    # $51,000 -> deficit about $49,000.
    long = opt("XYZ", D(2026, 12, 18), C, 50)
    ctx = ctx_for(
        D(2026, 12, 17),
        [pos(long, 20, 1.0)],
        closes={"XYZ": {D(2026, 12, 17): 51.0}},
        nlv=2_000,
        cash=0,
        extras=HousekeepingExtras(account=AccountProfile(capability="margin")),
    )
    (r,), _ = run(ctx, "options.post_expiry_margin")
    assert r.severity is Severity.CRITICAL
    assert r.facts["method"] == "margin_simulation"
    assert r.facts["equity_after"] == pytest.approx(2_000)
    assert r.facts["requirement_after"] == pytest.approx(51_000)
    assert r.facts["deficit"] == pytest.approx(49_000)
    assert r.facts["delivered_shares"] == {"XYZ": 2000}


def test_post_expiry_margin_cash_account_cannot_pay_for_exercise():
    long = opt("XYZ", D(2026, 12, 18), C, 50)
    ctx = ctx_for(
        D(2026, 12, 18),
        [pos(long, 1, 1.0)],
        closes={"XYZ": {D(2026, 12, 18): 51.0}},
        cash=1_000,
        extras=HousekeepingExtras(account=AccountProfile(capability="cash")),
    )
    (r,), _ = run(ctx, "options.post_expiry_margin")
    assert r.severity is Severity.CRITICAL
    assert r.facts["cash_after"] == pytest.approx(-4_000)


def test_post_expiry_margin_broker_value_wins_over_simulation():
    long = opt("XYZ", D(2026, 12, 18), C, 50)
    ctx = ctx_for(
        D(2026, 12, 17),
        [pos(long, 1, 1.0)],
        closes={"XYZ": {D(2026, 12, 17): 51.0}},
        extras=HousekeepingExtras(margin=MarginValues(post_expiration_excess=-500, source="tws")),
    )
    (r,), _ = run(ctx, "options.post_expiry_margin")
    assert r.severity is Severity.CRITICAL
    assert r.facts["post_expiration_excess"] == -500
    assert r.facts["source"] == "tws"


# -- options.deep_itm_short: deep ITM short ------------------------------------


def test_deep_itm_short_put_with_tiny_time_value_is_info():
    # Example: short 1 XYZ 120P, S=100, put mid 20.03 -> time value 0.03 -> info.
    short = opt("XYZ", D(2027, 1, 15), P, 120)
    ctx = ctx_for(
        D(2026, 12, 11),
        [pos(short, -1, 20.03)],
        closes={"XYZ": {D(2026, 12, 11): 100.0}},
        quotes={short.key: quote(short, 20.00, 20.06)},
    )
    (r,), _ = run(ctx, "options.deep_itm_short")
    assert r.severity is Severity.INFO
    assert r.facts["time_value"] == pytest.approx(0.03)
    assert r.facts["days_to_expiry"] == 35


def test_deep_itm_short_no_option_price_is_not_evaluated():
    short = opt("XYZ", D(2027, 1, 15), P, 120)
    ctx = ctx_for(D(2026, 12, 11), [pos(short, -1, 0.0)], closes={"XYZ": {D(2026, 12, 11): 100.0}})
    results, ne = run(ctx, "options.deep_itm_short")
    assert not results and ne[0].instrument_keys == [short.key]


# -- options.adjusted: adjusted ------------------------------------------------


def test_adjusted_deliverable_is_info():
    # Example: NVDA calls after a hypothetical 10:1 split, deliverable 1,000 shares.
    adjusted = opt("NVDA", D(2027, 1, 15), C, 15, mult=1000)
    standard = opt("NVDA", D(2027, 1, 15), C, 150)
    ctx = ctx_for(D(2026, 12, 11), [pos(adjusted, 1, 1.0), pos(standard, 1, 10.0)])
    (r,), _ = run(ctx, "options.adjusted")
    assert r.severity is Severity.INFO
    assert r.facts["deliverable_shares"] == 1000
    assert "1,000 shares of NVDA" in r.body


def test_option_texts_render_in_chinese():
    short = opt("XYZ", D(2026, 12, 18), P, 100)
    ctx = ctx_for(
        D(2026, 12, 18),
        [pos(short, -1, 0.01)],
        closes={"XYZ": {D(2026, 12, 18): 100.02}},
        lang="zh",
    )
    (r,), _ = run(ctx, "options.pin_risk")
    assert "pin risk" in r.title and "收于 $100.02" in r.body
    assert r.language == "zh"


def test_no_options_means_no_output():
    ctx = ctx_for(D(2026, 12, 11), [pos(stock("XYZ"), 10, 100.0)])
    report = run_all(
        ctx,
        only=[
            "options.expiry",
            "options.moneyness",
            "options.auto_exercise_cost",
            "options.early_assignment_dividend",
            "options.pin_risk",
            "options.post_expiry_margin",
            "options.deep_itm_short",
            "options.adjusted",
        ],
        raise_errors=True,
    )
    assert report.results == [] and report.not_evaluated == []


# -- review findings (second pass) ---------------------------------------------


def test_early_assignment_weekend_review_after_the_exercise_day_points_at_the_ex_date():
    # Saturday 2026-12-12 review, ex-date Monday 2026-12-14: holders had to exercise by
    # Friday 2026-12-11, which has passed. Still critical, but the deadline must not lie
    # in the past and the text must not predict an exercise on a past day.
    short = opt("XYZ", D(2027, 1, 15), C, 100)
    ca = CorporateAction(
        symbol="XYZ", kind=CorporateActionKind.DIVIDEND, ex_date=D(2026, 12, 14), amount=0.50
    )
    ctx = ctx_for(
        D(2026, 12, 12),
        [pos(short, -1, 10.2)],
        closes={"XYZ": {D(2026, 12, 11): 110.0}},
        quotes={short.key: quote(short, 10.10, 10.30)},
        corporate_actions=[ca],
    )
    (r,), _ = run(ctx, "options.early_assignment_dividend")
    assert r.severity is Severity.CRITICAL
    assert r.facts["likely_exercise_date"] == "2026-12-11"
    assert r.deadline == D(2026, 12, 14)
    assert "are likely to exercise on 2026-12-11" not in r.body
    assert "assignment notice" in r.body


def test_moneyness_funds_are_compared_with_every_exercise_on_the_same_expiry():
    # Two long calls of $10,000 each against $15,000 of available funds: each alone
    # fits, together they do not -> both critical.
    a = opt("XYZ", D(2026, 12, 18), C, 100)
    b = opt("ABC", D(2026, 12, 18), C, 100)
    ctx = ctx_for(
        D(2026, 12, 18),
        [pos(a, 1, 1.5), pos(b, 1, 1.5)],
        closes={"XYZ": {D(2026, 12, 18): 101.5}, "ABC": {D(2026, 12, 18): 101.5}},
        available_funds=15_000,
    )
    results, _ = run(ctx, "options.moneyness")
    assert [r.severity for r in results] == [Severity.CRITICAL, Severity.CRITICAL]
    assert all(r.facts["expiry_net_cost_base"] == pytest.approx(20_000) for r in results)


def test_moneyness_call_spread_assigned_on_both_legs_is_not_a_funding_problem():
    # Long 100C / short 105C, S=110: buy 100 sh at $100 and deliver them at $105 ->
    # net +$500, so $3,500 of available funds is enough.
    lo = opt("XYZ", D(2026, 12, 18), C, 100)
    hi = opt("XYZ", D(2026, 12, 18), C, 105)
    ctx = ctx_for(
        D(2026, 12, 18),
        [pos(lo, 1, 10.0), pos(hi, -1, 5.0)],
        closes={"XYZ": {D(2026, 12, 18): 110.0}},
        available_funds=3_500,
    )
    results, _ = run(ctx, "options.moneyness")
    assert all(r.severity is Severity.WARNING for r in results)
    long_leg = next(r for r in results if r.facts["instrument_key"] == lo.key)
    assert long_leg.facts["expiry_net_cost_base"] == pytest.approx(-500)


def test_auto_exercise_instruction_on_file_is_translated():
    long = opt("XYZ", D(2026, 12, 18), C, 50)
    ctx = ctx_for(
        D(2026, 12, 18),
        [pos(long, 1, 0.03)],
        closes={"XYZ": {D(2026, 12, 18): 50.03}},
        extras=HousekeepingExtras(exercise_instructions={long.key: "lapse"}),
        lang="zh",
    )
    (r,), _ = run(ctx, "options.auto_exercise_cost")
    assert "放弃行权" in r.body and "lapse" not in r.body


def test_moneyness_assignment_on_top_of_an_existing_short_states_the_full_short():
    # Already short 50 XYZ; assignment of 1 short call adds 100 -> short 150 in total.
    short = opt("XYZ", D(2026, 12, 18), C, 100)
    ctx = ctx_for(
        D(2026, 12, 18),
        [pos(short, -1, 2.0), pos(stock("XYZ"), -50, 102.0)],
        closes={"XYZ": {D(2026, 12, 18): 102.0}},
    )
    (r,), _ = run(ctx, "options.moneyness")
    assert r.facts["resulting_short_shares"] == pytest.approx(150)
    assert "already short 50 shares of XYZ" in r.body
    assert "leave you short 150 shares" in r.body


# -- early assignment: covered calls and estimated distributions ----------------------------


def test_early_assignment_shares_cover_only_as_many_short_calls_as_they_can():
    # 100 shares, two short ITM calls before the ex-date: the shares cover one
    # call; the other leaves the account short 100 shares on the ex-date.
    near = opt("XYZ", D(2027, 1, 15), C, 100)
    deep = opt("XYZ", D(2027, 1, 15), C, 95)
    ca = CorporateAction(
        symbol="XYZ", kind=CorporateActionKind.DIVIDEND, ex_date=D(2026, 12, 15), amount=0.50
    )
    ctx = ctx_for(
        D(2026, 12, 14),
        [pos(stock("XYZ"), 100, 110.0), pos(near, -1, 10.2), pos(deep, -1, 15.1)],
        closes={"XYZ": {D(2026, 12, 14): 110.0}},
        quotes={near.key: quote(near, 10.10, 10.30), deep.key: quote(deep, 15.00, 15.20)},
        corporate_actions=[ca],
    )
    results, _ = run(ctx, "options.early_assignment_dividend")
    by_key = {r.facts["instrument_key"]: r for r in results}
    assert set(by_key) == {near.key, deep.key}
    # The deeper call (least time value) is the likelier assignment and takes the shares.
    assert by_key[deep.key].facts["shares_covered"] == pytest.approx(100)
    assert "would be called away" in by_key[deep.key].body
    assert by_key[near.key].facts["shares_covered"] == pytest.approx(0)
    assert "short 100 XYZ on the ex-date" in by_key[near.key].body


def test_early_assignment_uses_the_estimated_amount_of_an_upcoming_distribution():
    from portfolio_reviewer.events.models import DateStatus, Event, EventType

    short = opt("XYZ", D(2027, 1, 15), C, 100)
    ev = Event.build(
        dedupe_key="dist:XYZ:2026-12-15",
        type=EventType.DISTRIBUTION,
        symbol="XYZ",
        date=D(2026, 12, 15),
        date_status=DateStatus.CONFIRMED,
        title="XYZ ex-dividend",
        source="distributions_yahoo",
        payload={"amount": None, "amount_estimate": 0.50},
    )
    ctx = ctx_for(
        D(2026, 12, 14),
        [pos(short, -1, 10.2)],
        closes={"XYZ": {D(2026, 12, 14): 110.0}},
        quotes={short.key: quote(short, 10.10, 10.30)},
    )
    ctx.events = [ev]
    (r,), ne = run(ctx, "options.early_assignment_dividend")
    assert not ne
    assert r.facts["dividend_per_share"] == pytest.approx(0.50)
    assert r.facts["dividend_estimated"] is True
    assert "estimated" in r.body


def test_announced_date_without_amount_borrows_the_estimated_amount():
    from portfolio_reviewer.events.models import DateStatus, Event, EventType

    ca = CorporateAction(
        symbol="XYZ", kind=CorporateActionKind.DIVIDEND, ex_date=D(2026, 12, 15), amount=None
    )
    ev = Event.build(
        dedupe_key="dist:XYZ:2026-12-15",
        type=EventType.DISTRIBUTION,
        symbol="XYZ",
        date=D(2026, 12, 15),
        date_status=DateStatus.ESTIMATED,
        title="XYZ ex-dividend",
        source="distributions_yahoo",
        payload={"amount": None, "amount_estimate": 0.40},
    )
    ctx = ctx_for(D(2026, 12, 14), [], corporate_actions=[ca])
    ctx.events = [ev]
    [d] = ctx.dividend_events()
    assert d.source == "corporate_action"
    assert d.amount_per_share == pytest.approx(0.40) and d.estimated
