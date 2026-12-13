import json
import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from portfolio_reviewer.analytics.exposure import OptionMarketInputs
from portfolio_reviewer.analytics.factors import (
    FactorBeta,
    FactorCovariance,
    FactorInfo,
    FactorModelReport,
    PositionFactorModel,
    factor_exposures,
)
from portfolio_reviewer.analytics.options import bs_greeks, bs_price, year_fraction
from portfolio_reviewer.analytics.scenarios import (
    HISTORICAL_WINDOWS,
    STANDARD_HYPOTHETICALS,
    BondDuration,
    HistoricalWindow,
    HypotheticalScenario,
    ScenarioParams,
    hypothetical_vol_multiplier,
    rate_shock_return,
    replay_vol_multiplier,
    reprice_option,
    run_scenarios,
    window_return,
)
from portfolio_reviewer.models import AssetClass, Instrument, OptionRight, Position

AS_OF = date(2026, 12, 11)
NAV = 100_000.0
C, P = OptionRight.CALL, OptionRight.PUT


# ---------------------------------------------------------------------------
# Helpers


def _stock(symbol: str, value: float, price: float = 100.0, **kw) -> Position:
    ac = kw.pop("asset_class", AssetClass.STOCK)
    return Position(
        instrument=Instrument(symbol=symbol, asset_class=ac),
        quantity=value / price,
        mark_price=price,
        market_value=value,
        market_value_base=value,
        **kw,
    )


def _option(
    underlying: str,
    right: OptionRight,
    strike: float,
    expiry: date,
    qty: float,
    unit_price: float,
) -> Position:
    inst = Instrument(
        symbol=f"{underlying} OPT",
        asset_class=AssetClass.OPTION,
        multiplier=100.0,
        underlying_symbol=underlying,
        expiry=expiry,
        strike=strike,
        right=right,
    )
    mv = qty * 100.0 * unit_price
    return Position(
        instrument=inst, quantity=qty, mark_price=unit_price, market_value=mv, market_value_base=mv
    )


def _model(symbol: str, betas: dict[str, float], method="regression", resid_daily=None, proxy=None):
    return PositionFactorModel(
        symbol=symbol,
        method=method,
        proxy=proxy,
        betas=[
            FactorBeta(factor=f, beta=b, t_stat=None, significant=True) for f, b in betas.items()
        ],
        residual_volatility_daily=resid_daily,
        residual_volatility=None if resid_daily is None else resid_daily * math.sqrt(252),
        observations=504,
    )


def _report(*models: PositionFactorModel, sectors: tuple[str, ...] = ()) -> FactorModelReport:
    infos = [
        FactorInfo(proxy=p, key=p, kind="core", label=p, observations=504, available=True)
        for p in ("SPY", "IEF", "UUP", "GLD", "USO")
    ] + [
        FactorInfo(proxy=p, key=p, kind="sector", label=p, observations=504, available=True)
        for p in sectors
    ]
    return FactorModelReport(
        as_of=AS_OF,
        window_start=date(2024, 12, 10),
        window_end=AS_OF,
        window=504,
        min_obs=126,
        periods_per_year=252,
        factors=infos,
        positions=list(models),
        notes=[],
    )


SPY_IEF_COV = FactorCovariance.from_matrix(
    ["SPY", "IEF"], [[0.0256, -0.00336], [-0.00336, 0.0049]], AS_OF
)
EQUITY_BEAR = HypotheticalScenario(id="bear", title={"en": "SPY -20%"}, shocks={"SPY": -0.20})


def _dump(report) -> dict:
    data = report.model_dump(mode="json")
    json.dumps(data, allow_nan=False)
    return data


def _line(result, key):
    return next(p for p in result.positions if p.key == key)


def _prices(series: dict[str, list[tuple[date, float]]], start: date, end: date) -> pd.DataFrame:
    """Business-day price frame; each symbol is linearly interpolated between
    the given anchor points and NaN outside them."""
    idx = pd.bdate_range(start, end)
    frame = pd.DataFrame(index=idx)
    for sym, points in series.items():
        s = pd.Series({pd.Timestamp(d): v for d, v in points}, dtype="float64")
        frame[sym] = s.reindex(idx.union(s.index)).interpolate(limit_area="inside").reindex(idx)
    return frame


# ---------------------------------------------------------------------------
# Building blocks


def test_rate_shock_return_duration_and_convexity_rule():
    # IEF, 10y +100bp with the empirical 10y beta 6.79: convexity not added at 100bp.
    ret, conv = rate_shock_return(0.01, 6.79, 58.0)
    assert (ret, conv) == (pytest.approx(-0.0679), False)
    # TLT: duration 14.97, convexity 3.15 per 100 = 315: +1.575% at 100bp.
    ret, conv = rate_shock_return(0.01, 14.97, 315.0)
    assert (ret, conv) == (pytest.approx(-0.1497 + 0.01575), True)
    # IEF parallel +200bp: -13.84% + 1/2 * 58 * 0.0004 = -12.68%.
    ret, conv = rate_shock_return(0.02, 6.92, 58.0)
    assert (ret, conv) == (pytest.approx(-0.1268), True)
    # Unknown convexity: duration only, whatever the size.
    assert rate_shock_return(-0.02, 14.97, None) == (pytest.approx(0.2994), False)


def test_volatility_multipliers():
    assert hypothetical_vol_multiplier(-0.20) == pytest.approx(1.5)
    assert hypothetical_vol_multiplier(-0.10) == pytest.approx(1.25)
    assert hypothetical_vol_multiplier(0.10) == 1.0
    assert hypothetical_vol_multiplier(-0.95) == 3.0  # cap
    covid = next(w for w in HISTORICAL_WINDOWS if w.id == "covid_2020")
    assert covid.vix_end / covid.vix_start > 3
    assert replay_vol_multiplier(covid) == 3.0
    taper = next(w for w in HISTORICAL_WINDOWS if w.id == "taper_2013")
    assert replay_vol_multiplier(taper) == pytest.approx(20.1 / 13.4)
    calm = HistoricalWindow(
        id="x",
        title={"en": "x"},
        start=date(2020, 1, 1),
        end=date(2020, 2, 1),
        vix_start=40.0,
        vix_end=10.0,
        description={"en": "x"},
    )
    assert replay_vol_multiplier(calm) == 0.5  # floor


def test_reprice_option_research_case_f():
    # Short put, S = K = 100, T = 0.25, r = 5%, vol 30% -> 45%, spot -20%:
    # -$1,528.83 per contract; delta-only -$874.19 (delta -0.437097).
    rep = reprice_option(P, 100, 100, 0.25, 0.30, 0.05, 0.0, -0.20, 1.5)
    assert -100 * rep.change == pytest.approx(-1528.83, abs=0.01)
    assert rep.delta == pytest.approx(-0.437097, abs=1e-6)
    assert -100 * rep.delta * 100 * -0.20 == pytest.approx(-874.19, abs=0.01)
    assert (rep.spot_after, rep.vol_after) == (pytest.approx(80.0), pytest.approx(0.45))
    # Long call, T = 1, vol 20% -> 30%, S 100 -> 80: -5.8974 per share; at
    # unchanged vol -8.5912; delta-only -12.7366.
    call = reprice_option(C, 100, 100, 1.0, 0.20, 0.05, 0.0, -0.20, 1.5)
    assert call.price == pytest.approx(10.450584, abs=1e-6)
    assert call.change == pytest.approx(-5.8974, abs=1e-4)
    assert reprice_option(C, 100, 100, 1.0, 0.20, 0.05, 0.0, -0.20, 1.0).change == pytest.approx(
        -8.5912, abs=1e-4
    )
    assert call.delta * 100 * -0.20 == pytest.approx(-12.7366, abs=1e-4)
    # Long put at S 80, vol 30%: +14.1026 vs delta-only +7.2634.
    put = reprice_option(P, 100, 100, 1.0, 0.20, 0.05, 0.0, -0.20, 1.5)
    assert put.change == pytest.approx(14.1026, abs=1e-4)
    # No move, no vol change: no P&L.
    assert reprice_option(P, 100, 90, 0.5, 0.3, 0.04, 0.01, 0.0, 1.0).change == pytest.approx(0.0)
    # A -100% move stays defined: the put is worth the discounted strike.
    wipe = reprice_option(P, 100, 100, 0.25, 0.30, 0.05, 0.0, -1.0, 1.0)
    assert wipe.price_after == pytest.approx(100 * math.exp(-0.05 * 0.25), abs=1e-6)


def test_window_return_endpoints():
    idx = pd.to_datetime(["2020-02-14", "2020-02-18", "2020-02-19", "2020-03-20", "2020-03-23"])
    s = pd.Series([99.0, 100.0, 101.0, 70.0, 67.0], index=idx)
    assert window_return(s, date(2020, 2, 19), date(2020, 3, 23)) == pytest.approx(67 / 101 - 1)
    # A non-trading start date uses the last close before it, within the gap limit.
    assert window_return(s, date(2020, 2, 17), date(2020, 3, 23)) == pytest.approx(67 / 99 - 1)
    assert window_return(s, date(2020, 2, 17), date(2020, 3, 23), max_gap_days=2) is None
    # A series that starts after the window start has no window return.
    assert window_return(s, date(2020, 1, 2), date(2020, 3, 23)) is None
    assert window_return(s.where(s.index != idx[-1]), date(2020, 2, 19), date(2020, 3, 23)) == (
        pytest.approx(70 / 101 - 1)
    )


def test_scenario_data_is_well_formed():
    ids = [s.id for s in STANDARD_HYPOTHETICALS]
    assert ids == [
        "equity_bear",
        "rates_up",
        "dollar_up",
        "gold_down",
        "semis_crash",
        "oil_spike",
        "stagflation",
    ]
    stag = STANDARD_HYPOTHETICALS[-1]
    assert stag.shocks == {"SPY": -0.15, "USO": 0.30} and stag.rate_shock_bp == 100
    assert all(s.title.get("zh") for s in STANDARD_HYPOTHETICALS)
    assert len(HISTORICAL_WINDOWS) == 16
    assert len({w.id for w in HISTORICAL_WINDOWS}) == 16
    by = {w.id: w for w in HISTORICAL_WINDOWS}
    assert (by["gfc_full"].start, by["gfc_full"].end) == (date(2007, 10, 9), date(2009, 3, 9))
    assert (by["us_downgrade_2011"].start, by["us_downgrade_2011"].end) == (
        date(2011, 7, 7),
        date(2011, 10, 3),
    )
    assert "29 April" in by["us_downgrade_2011"].description["en"]
    assert (by["covid_2020"].start, by["covid_2020"].end) == (date(2020, 2, 19), date(2020, 3, 23))
    assert (by["rates_2022"].vix_start, by["rates_2022"].vix_end) == (16.6, 33.6)
    assert sum(w.headline for w in HISTORICAL_WINDOWS) == 6
    assert all(w.title.get("zh") and w.description.get("zh") for w in HISTORICAL_WINDOWS)


def test_scenario_definitions_validate():
    with pytest.raises(ValidationError):
        HypotheticalScenario(id="none", title={"en": "x"})
    with pytest.raises(ValidationError):
        HypotheticalScenario(id="bad", title={"en": "x"}, shocks={"SPY": -1.5})
    with pytest.raises(ValidationError):
        HistoricalWindow(
            id="w",
            title={"en": "w"},
            start=date(2020, 2, 1),
            end=date(2020, 1, 1),
            vix_start=10,
            vix_end=20,
            description={"en": "w"},
        )
    assert HypotheticalScenario(id="x", title={"en": "x"}, shocks={"spy": -0.1}).shocks == {
        "SPY": -0.1
    }


# ---------------------------------------------------------------------------
# Hypothetical scenarios


def test_isolated_and_consistent_research_case_e():
    fm = _report(_model("ABC", {"SPY": 1.2, "IEF": 0.5}))
    rep = run_scenarios(
        [_stock("ABC", 10_000.0), _stock("CASH", 5_000.0, asset_class=AssetClass.CASH)],
        NAV,
        AS_OF,
        fm,
        factor_covariance=SPY_IEF_COV,
        hypotheticals=[EQUITY_BEAR],
        windows=[],
    )
    iso = rep.result("bear", "isolated")
    con = rep.result("bear", "consistent")
    assert iso.pnl == pytest.approx(-2_400.0)
    assert iso.pnl_pct == pytest.approx(-0.024)
    assert con.pnl == pytest.approx(-2_268.75)
    assert con.pnl_pct == pytest.approx(-0.0226875)
    moves = {m.factor: m for m in con.factor_moves}
    assert moves["SPY"].source == "shocked" and moves["SPY"].move == -0.20
    assert moves["IEF"].source == "implied" and moves["IEF"].move == pytest.approx(0.02625)
    assert [m.factor for m in iso.factor_moves] == ["SPY"]
    line = _line(con, "ABC")
    assert (line.status, line.weight) == ("modelled", pytest.approx(0.10))
    assert line.underlying_return == pytest.approx(-0.226875)
    cash = _line(con, "CASH.USD")
    assert (cash.status, cash.pnl) == ("cash", 0.0)
    assert con.vol_multiplier == pytest.approx(1.5)
    assert rep.results[0].mode == "consistent"  # headline first
    codes = {n.code for n in rep.notes}
    assert {"limitation.instantaneous", "limitation.betas", "limitation.conditional"} <= codes
    assert "limitation.options" not in codes
    _dump(rep)


def test_isolated_pnl_equals_factor_exposures_and_is_linear():
    fm = _report(
        _model("NVDA", {"SPY": 1.8, "IEF": -0.3, "SOXX": 0.6}),
        _model("GOOG", {"SPY": 1.1, "XLC": 0.3}),
        _model("GLD", {"GLD": 1.0}, method="is_factor"),
        sectors=("SOXX", "XLC"),
    )
    positions = [_stock("NVDA", 30_000.0), _stock("GOOG", 20_000.0), _stock("GLD", 10_000.0)]
    shocks = {"SPY": -0.10, "SOXX": -0.20, "GLD": 0.05, "XLC": 0.02}
    sc = HypotheticalScenario(id="mix", title={"en": "mix"}, shocks=shocks)
    double = HypotheticalScenario(
        id="mix2", title={"en": "mix"}, shocks={k: 2 * v for k, v in shocks.items()}
    )
    rep = run_scenarios(positions, NAV, AS_OF, fm, hypotheticals=[sc, double], windows=[])
    iso = rep.result("mix", "isolated")
    weights = {"NVDA": 0.30, "GOOG": 0.20, "GLD": 0.10}
    exposures = factor_exposures(fm, weights, NAV)
    expected = sum(e.exposure_base * shocks.get(e.factor, 0.0) for e in exposures.exposures)
    assert iso.pnl == pytest.approx(expected)
    assert iso.pnl == pytest.approx(30_000 * (-0.18 - 0.12) + 20_000 * (-0.11 + 0.006) + 500)
    assert rep.result("mix2", "isolated").pnl == pytest.approx(2 * iso.pnl)
    # Without a covariance, consistent mode is refused, isolated still shown.
    con = rep.result("mix", "consistent")
    assert con.refused and con.refusal_reason == "no_covariance" and con.pnl is None
    assert any(n.code == "no_covariance" for n in con.notes)


def test_consistent_mode_with_factor_missing_from_covariance():
    fm = _report(
        _model("ABC", {"SPY": 1.0, "XLK": 0.5}),
        _model("XLK", {"XLK": 1.0}, method="is_factor"),
        sectors=("XLK",),
    )
    rep = run_scenarios(
        [_stock("ABC", 10_000.0), _stock("XLK", 1_000.0)],
        NAV,
        AS_OF,
        fm,
        factor_covariance=SPY_IEF_COV,
        hypotheticals=[EQUITY_BEAR],
        windows=[],
    )
    con = rep.result("bear", "consistent")
    abc = _line(con, "ABC")
    assert abc.underlying_return == pytest.approx(-0.20)  # XLK beta counts as zero
    assert abc.missing_factors == ["XLK"]
    xlk = _line(con, "XLK")
    assert (xlk.status, xlk.reason) == ("not_evaluated", "factor_move_unavailable")
    assert con.unevaluated_share == pytest.approx(1_000 / 11_000)
    assert con.pnl == pytest.approx(-2_000.0)  # 9.1% unevaluated: under the 10% limit
    assert {"missing_factor_move", "not_evaluated"} <= {n.code for n in con.notes}


def test_rate_scenarios_10y_and_parallel_with_bond_duration():
    fm = _report(
        _model("IEF", {"IEF": 1.0}, method="is_factor"),
        _model("TLT", {"IEF": 1.84, "SPY": -0.05}),
    )
    positions = [_stock("IEF", 10_000.0), _stock("TLT", 10_000.0)]
    up10 = HypotheticalScenario(id="up10", title={"en": "10y"}, rate_shock_bp=100.0)
    par = HypotheticalScenario(
        id="par", title={"en": "parallel"}, rate_shock_bp=100.0, curve_move="parallel"
    )
    rep = run_scenarios(
        positions,
        NAV,
        AS_OF,
        fm,
        bond_durations={"tlt": BondDuration(effective_duration=14.97, convexity=315.0)},
        hypotheticals=[up10, par],
        windows=[],
    )
    a = rep.result("up10", "isolated")
    assert (a.rates_duration, a.convexity_included, a.curve_move) == (6.79, False, "10y")
    assert _line(a, "IEF").underlying_return == pytest.approx(-0.0679)
    assert _line(a, "TLT").underlying_return == pytest.approx(1.84 * -0.0679)  # 10y beta
    b = rep.result("par", "isolated")
    assert b.rates_duration == 6.92
    assert _line(b, "IEF").underlying_return == pytest.approx(-0.0692)
    # Parallel move: TLT from its own effective duration and convexity.
    assert _line(b, "TLT").underlying_return == pytest.approx(-0.1497 + 0.01575)
    assert any(n.code == "duration_override" for n in b.notes)
    conv = next(n for n in a.notes if n.code == "rates_conversion")
    assert "-6.79%" in conv.message and "6.79" in conv.message


def test_rate_shock_and_direct_rates_shock_conflict():
    bad = HypotheticalScenario(
        id="bad", title={"en": "x"}, shocks={"IEF": -0.05}, rate_shock_bp=100.0
    )
    with pytest.raises(ValueError, match="IEF"):
        run_scenarios([], NAV, AS_OF, _report(), hypotheticals=[bad], windows=[])


def test_options_are_repriced_in_full_with_vol_shock():
    expiry = AS_OF + timedelta(days=90)
    t = year_fraction(AS_OF, expiry)
    r, vol = 0.05, 0.30
    put_price = bs_price(P, 100.0, 100.0, t, vol, r)
    call_price = bs_price(C, 100.0, 110.0, t, 0.25, r)
    short_put = _option("SPY", P, 100.0, expiry, -1, put_price)
    long_call = _option("SPY", C, 110.0, expiry, 2, call_price)
    inputs = {"SPY": OptionMarketInputs(spot=100.0, rate=r, vol=0.25)}
    rep = run_scenarios(
        [short_put, long_call],
        NAV,
        AS_OF,
        _report(),
        factor_covariance=SPY_IEF_COV,
        option_inputs=inputs,
        hypotheticals=[EQUITY_BEAR],
        windows=[],
    )
    iso = rep.result("bear", "isolated")
    put_line = _line(iso, short_put.key)
    o = put_line.option
    assert o.vol_source == "mark_implied" and o.vol == pytest.approx(0.30, abs=1e-6)
    assert o.vol_after == pytest.approx(0.45, abs=1e-6)
    expected_put = -100 * (bs_price(P, 80.0, 100.0, t, 0.45, r) - put_price)
    assert put_line.pnl == pytest.approx(expected_put, abs=1e-4)
    delta = bs_greeks(P, 100.0, 100.0, t, 0.30, r).delta
    assert o.delta_pnl == pytest.approx(-100 * delta * 100 * -0.20, abs=1e-4)
    assert put_line.pnl < o.delta_pnl  # delta understates the short put's loss
    assert put_line.exposure == pytest.approx(-100 * delta * 100)
    call_line = _line(iso, long_call.key)
    expected_call = 200 * (bs_price(C, 80.0, 110.0, t, 0.25 * 1.5, r) - call_price)
    assert call_line.pnl == pytest.approx(expected_call, abs=1e-4)
    assert iso.pnl == pytest.approx(expected_put + expected_call, abs=1e-3)
    # The put is at the money and short-dated: no American-exercise flag.
    assert not o.american_put_flag
    codes = {n.code for n in rep.notes}
    assert {"limitation.options", "limitation.vol_rule"} <= codes


def test_option_flags_and_not_evaluated_options():
    long_dated = AS_OF + timedelta(days=400)
    itm_put = _option("ABC", P, 120.0, long_dated, 1, 25.0)
    no_vol = _option("XYZ", C, 50.0, AS_OF + timedelta(days=30), 10, 0.0)
    no_spot = _option("QQQ", C, 500.0, AS_OF + timedelta(days=30), 1, 5.0)
    fm = _report(_model("ABC", {"SPY": 1.0}), _model("XYZ", {"SPY": 1.0}))
    rep = run_scenarios(
        [itm_put, no_vol, no_spot, _stock("XYZ", 20_000.0, price=50.0)],
        NAV,
        AS_OF,
        fm,
        option_inputs={"ABC": OptionMarketInputs(spot=100.0)},
        hypotheticals=[EQUITY_BEAR],
        windows=[],
    )
    iso = rep.result("bear", "isolated")
    flagged = _line(iso, itm_put.key)
    assert flagged.option.american_put_flag and flagged.option.rate_assumed
    assert _line(iso, no_vol.key).reason == "no_vol"
    assert _line(iso, no_spot.key).reason == "no_spot"
    codes = {n.code for n in rep.notes}
    assert {
        "american_puts",
        "rate_assumed",
        "option_not_evaluated.no_vol",
        "option_not_evaluated.no_spot",
    } <= codes
    # 10 calls on 50 x 100 = $50,000 of notional could not be evaluated: no total.
    assert iso.refused and iso.refusal_reason == "incomplete" and iso.pnl is None
    assert iso.pnl_pct is None
    _dump(rep)


def test_futures_use_notional_and_unknown_symbols_are_not_evaluated():
    fut = Position(
        instrument=Instrument(
            symbol="ESZ6", asset_class=AssetClass.FUTURE, multiplier=50.0, underlying_symbol="SPY"
        ),
        quantity=1,
        mark_price=600.0,
        market_value=0.0,
        market_value_base=0.0,
    )
    rep = run_scenarios(
        [fut, _stock("MYST", 500.0)],
        NAV,
        AS_OF,
        _report(),
        hypotheticals=[EQUITY_BEAR],
        windows=[],
    )
    iso = rep.result("bear", "isolated")
    line = _line(iso, fut.key)
    assert line.exposure == pytest.approx(30_000.0)
    assert line.pnl == pytest.approx(-6_000.0)
    myst = _line(iso, "MYST")
    assert (myst.status, myst.reason) == ("not_evaluated", "no_betas")
    assert iso.pnl == pytest.approx(-6_000.0)  # 500 / 30,500 unevaluated is under the limit


def test_non_positive_nav_and_chinese_text():
    fm = _report(_model("ABC", {"SPY": 1.0}))
    rep = run_scenarios(
        [_stock("ABC", 10_000.0)],
        -5_000.0,
        AS_OF,
        fm,
        hypotheticals=[STANDARD_HYPOTHETICALS[0]],
        windows=[],
        lang="zh",
    )
    iso = rep.result("equity_bear", "isolated")
    assert iso.pnl == pytest.approx(-2_000.0) and iso.pnl_pct is None
    assert _line(iso, "ABC").weight is None
    assert iso.title == "美股下跌 20%（SPY）"
    assert any(n.code == "nav_not_positive" and "净清算价值" in n.message for n in rep.notes)
    with pytest.raises(ValueError):
        run_scenarios([], math.nan, AS_OF, fm)


# ---------------------------------------------------------------------------
# Historical replays


COVID = next(w for w in HISTORICAL_WINDOWS if w.id == "covid_2020")
D0, D1 = date(2020, 2, 3), date(2020, 4, 3)
S0, S1 = COVID.start, COVID.end


def _covid_prices(**extra) -> pd.DataFrame:
    # SPY -33.7% and IEF +6.4% over the window (research table 4.2, rounded).
    series = {
        "SPY": [(D0, 99.0), (S0, 100.0), (S1, 66.3), (D1, 70.0)],
        "IEF": [(D0, 100.0), (S0, 100.0), (S1, 106.4), (D1, 106.0)],
    }
    series.update(extra)
    return _prices(series, D0, D1)


def test_replay_mixes_observed_and_modelled_research_case_g():
    fm = _report(
        _model("NEWCO", {"SPY": 1.2, "IEF": 0.5}, resid_daily=0.01),
        _model("SPY", {"SPY": 1.0}, method="is_factor"),
    )
    prices = _covid_prices()
    rep = run_scenarios(
        [_stock("NEWCO", 10_000.0), _stock("SPY", 20_000.0)],
        NAV,
        AS_OF,
        fm,
        prices=prices,
        hypotheticals=[],
        windows=[COVID],
    )
    res = rep.result("covid_2020", "replay")
    new = _line(res, "NEWCO")
    assert new.status == "modelled"
    assert new.underlying_return == pytest.approx(-0.3724)  # 1.2 * -33.7% + 0.5 * 6.4%
    spy = _line(res, "SPY")
    assert (spy.status, spy.pnl) == ("observed", pytest.approx(-6_740.0))
    assert res.pnl == pytest.approx(-6_740.0 - 3_724.0)
    assert res.modelled_share == pytest.approx(3_724.0 / 10_464.0)
    assert not res.refused
    n_days = len(pd.bdate_range(S0, S1)) - 1
    assert new.band == pytest.approx(10_000.0 * 0.01 * math.sqrt(n_days))
    assert res.uncertainty == pytest.approx(new.band)
    assert res.vol_multiplier == 3.0
    assert (res.start, res.end) == (S0, S1)
    moves = {m.factor: m for m in res.factor_moves}
    assert moves["SPY"].move == pytest.approx(-0.337) and moves["SPY"].source == "observed"
    assert moves["GLD"].move is None and moves["GLD"].source == "unavailable"
    assert any(n.code == "modelled_lines" for n in res.notes)
    assert any(n.code == "limitation.replay" for n in rep.notes)
    _dump(rep)


def test_replay_refuses_a_single_number_when_mostly_modelled():
    fm = _report(_model("NEWCO", {"SPY": 1.2, "IEF": 0.5}, resid_daily=0.01))
    rep = run_scenarios(
        [_stock("NEWCO", 10_000.0), _stock("OLDCO", 1_000.0)],
        NAV,
        AS_OF,
        fm,
        prices=_covid_prices(OLDCO=[(D0, 50.0), (S0, 50.0), (S1, 40.0), (D1, 41.0)]),
        hypotheticals=[],
        windows=[COVID],
    )
    res = rep.result("covid_2020", "replay")
    assert _line(res, "OLDCO").pnl == pytest.approx(-200.0)
    assert res.modelled_share == pytest.approx(3_724.0 / 3_924.0)
    assert res.refused and res.refusal_reason == "mostly_modelled"
    assert res.pnl is None and res.pnl_pct is None
    assert any(n.code == "refused.mostly_modelled" for n in res.notes)


def test_replay_predecessor_proxy_and_sector_fold():
    fm = _report(
        _model("SGOV", {}, method="cash_like"),
        _model("GOOG2", {"SPY": 1.0, "XLC": 0.5}, resid_daily=0.0),
        sectors=("XLC",),
    )
    prices = _covid_prices(
        SGOV=[(date(2020, 6, 1), 100.0), (D1, 100.0)],  # listed after the window
        BIL=[(D0, 91.40), (S0, 91.45), (S1, 91.50), (D1, 91.52)],
        XLC=[(date(2020, 3, 1), 50.0), (D1, 40.0)],  # no price on the window start
    )
    rep = run_scenarios(
        [_stock("SGOV", 50_000.0), _stock("GOOG2", 10_000.0)],
        NAV,
        AS_OF,
        fm,
        prices=prices,
        hypotheticals=[],
        windows=[COVID],
    )
    res = rep.result("covid_2020", "replay")
    sgov = _line(res, "SGOV")
    assert (sgov.status, sgov.source) == ("proxy", "BIL")
    assert sgov.underlying_return == pytest.approx(91.50 / 91.45 - 1)
    goog = _line(res, "GOOG2")
    assert goog.underlying_return == pytest.approx(1.5 * -0.337)  # XLC beta moved onto SPY
    assert goog.missing_factors == ["XLC"]
    codes = {n.code for n in res.notes}
    assert {"proxy_lines", "factor_absent_in_window", "modelled_lines"} <= codes


def test_replay_option_uses_window_move_and_vix_ratio():
    expiry = AS_OF + timedelta(days=200)
    t = year_fraction(AS_OF, expiry)
    price = bs_price(P, 600.0, 580.0, t, 0.18, 0.04)
    put = _option("SPY", P, 580.0, expiry, 3, price)
    rep = run_scenarios(
        [put],
        NAV,
        AS_OF,
        _report(),
        prices=_covid_prices(),
        option_inputs={"SPY": OptionMarketInputs(spot=600.0, rate=0.04)},
        hypotheticals=[],
        windows=[COVID],
    )
    line = _line(rep.result("covid_2020", "replay"), put.key)
    assert line.status == "observed"
    after = bs_price(P, 600.0 * (1 - 0.337), 580.0, t, 0.18 * 3.0, 0.04)
    assert line.pnl == pytest.approx(300 * (after - price), rel=1e-6)
    assert line.option.vol_after == pytest.approx(0.54, abs=1e-6)
    assert line.option.vol_multiplier == 3.0


def test_replays_need_prices():
    rep = run_scenarios(
        [_stock("ABC", 1_000.0)], NAV, AS_OF, _report(), hypotheticals=[], windows=None
    )
    assert rep.results == []
    assert any(n.code == "no_prices" for n in rep.notes)


def test_modelled_move_below_minus_100_percent_is_capped():
    fm = _report(_model("LEV", {"SPY": 3.5}, resid_daily=0.02))
    rep = run_scenarios(
        [_stock("LEV", 1_000.0)],
        NAV,
        AS_OF,
        fm,
        prices=_covid_prices(),
        hypotheticals=[],
        windows=[COVID],
        params=ScenarioParams(max_modelled_share=1.0),
    )
    res = rep.result("covid_2020", "replay")
    assert _line(res, "LEV").underlying_return == -1.0
    assert res.pnl == pytest.approx(-1_000.0)
    assert any(n.code == "capped_move" for n in res.notes)
    assert np.isfinite(res.uncertainty)


def test_non_finite_position_values_are_reported_not_propagated():
    bad = _stock("ABC", 1_000.0).model_copy(update={"market_value_base": math.nan})
    fm = _report(_model("ABC", {"SPY": 1.0}), _model("DEF", {"SPY": 1.0}))
    rep = run_scenarios(
        [bad, _stock("DEF", 50_000.0)],
        NAV,
        AS_OF,
        fm,
        hypotheticals=[EQUITY_BEAR],
        windows=[],
    )
    iso = rep.result("bear", "isolated")
    line = _line(iso, "ABC")
    assert (line.status, line.reason, line.pnl, line.exposure) == (
        "not_evaluated",
        "invalid_inputs",
        None,
        None,
    )
    assert iso.pnl == pytest.approx(-10_000.0)
    _dump(rep)


# ---------------------------------------------------------------------------
# Review fixes


def test_replay_without_market_prices_is_not_evaluated():
    # Without SPY prices the market beta cannot be applied; the line must not be
    # modelled from IEF alone (that would drop a 1.2 market beta silently).
    fm = _report(_model("NEWCO", {"SPY": 1.2, "IEF": 0.5}, resid_daily=0.01))
    prices = _covid_prices().drop(columns=["SPY"])
    rep = run_scenarios(
        [_stock("NEWCO", 10_000.0)],
        NAV,
        AS_OF,
        fm,
        prices=prices,
        hypotheticals=[],
        windows=[COVID],
    )
    line = _line(rep.result("covid_2020", "replay"), "NEWCO")
    assert (line.status, line.reason, line.pnl) == (
        "not_evaluated",
        "market_factor_unavailable",
        None,
    )
    assert line.missing_factors == ["SPY"]


def test_replay_window_after_as_of_is_skipped_and_later_prices_unused():
    fm = _report(_model("SPY", {"SPY": 1.0}, method="is_factor"))
    prices = _covid_prices()
    as_of = date(2020, 3, 10)  # before the COVID trough
    rep = run_scenarios(
        [_stock("SPY", 10_000.0)],
        NAV,
        as_of,
        fm,
        prices=prices,
        hypotheticals=[],
        windows=[COVID],
    )
    assert rep.result("covid_2020", "replay") is None
    note = next(n for n in rep.notes if n.code == "window_after_as_of")
    assert "covid_2020" in note.message or "COVID" in note.message
    # A window that ends on or before as_of runs on prices up to as_of only.
    early = HistoricalWindow(
        id="early",
        title={"en": "early"},
        start=S0,
        end=date(2020, 3, 9),
        vix_start=14.4,
        vix_end=54.5,
        description={"en": "early"},
    )
    rep = run_scenarios(
        [_stock("SPY", 10_000.0)],
        NAV,
        date(2020, 3, 9),
        fm,
        prices=prices,
        hypotheticals=[],
        windows=[early],
    )
    res = rep.result("early", "replay")
    spy_0309 = float(prices.loc["2020-03-09", "SPY"])
    assert _line(res, "SPY").underlying_return == pytest.approx(spy_0309 / 100.0 - 1)


def test_replay_of_sector_etf_folded_onto_market_has_unknown_band():
    # XLC did not exist in 2020-02; held XLC is replayed through SPY. That is a
    # model with an unknown residual, not a zero-uncertainty line.
    fm = _report(
        _model("XLC", {"XLC": 1.0}, method="is_factor"),
        _model("SPY", {"SPY": 1.0}, method="is_factor"),
        sectors=("XLC",),
    )
    rep = run_scenarios(
        [_stock("XLC", 10_000.0), _stock("SPY", 40_000.0)],
        NAV,
        AS_OF,
        fm,
        prices=_covid_prices(),
        hypotheticals=[],
        windows=[COVID],
    )
    res = rep.result("covid_2020", "replay")
    xlc = _line(res, "XLC")
    assert (xlc.status, xlc.underlying_return) == ("modelled", pytest.approx(-0.337))
    assert xlc.band is None
    assert any(n.code == "no_band" and n.symbols == ["XLC"] for n in res.notes)


def test_non_finite_fx_on_option_and_cash_lines_never_reaches_the_output():
    expiry = AS_OF + timedelta(days=90)
    t = year_fraction(AS_OF, expiry)
    put = _option("SPY", P, 100.0, expiry, -1, bs_price(P, 100.0, 100.0, t, 0.3, 0.05))
    bad_put = put.model_copy(update={"fx_rate_to_base": math.nan})
    cash = _stock("CASH", 5_000.0, asset_class=AssetClass.CASH).model_copy(
        update={"market_value_base": math.inf}
    )
    rep = run_scenarios(
        [bad_put, cash, _stock("DEF", 50_000.0)],
        NAV,
        AS_OF,
        _report(_model("DEF", {"SPY": 1.0})),
        option_inputs={"SPY": OptionMarketInputs(spot=100.0, rate=0.05)},
        hypotheticals=[EQUITY_BEAR],
        windows=[],
    )
    iso = rep.result("bear", "isolated")
    line = _line(iso, put.key)
    assert (line.status, line.reason, line.exposure, line.weight) == (
        "not_evaluated",
        "invalid_inputs",
        None,
        None,
    )
    assert _line(iso, "CASH.USD").exposure is None
    assert math.isfinite(iso.unevaluated_share)
    assert iso.pnl == pytest.approx(-10_000.0)
    _dump(rep)
