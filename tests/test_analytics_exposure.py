import json
from datetime import UTC, date, datetime, timedelta

import pytest

from portfolio_reviewer.analytics.exposure import (
    DERIVATIVES_BUCKET,
    UNCLASSIFIED,
    ExposureError,
    ExposureParams,
    ExposureReport,
    OptionMarketInputs,
    compute_exposure,
)
from portfolio_reviewer.analytics.options import bs_greeks, bs_price, year_fraction
from portfolio_reviewer.marketdata.base import (
    Flag,
    Holding,
    HoldingsSnapshot,
    Provenance,
    SecurityInfo,
)
from portfolio_reviewer.models import (
    AccountSummary,
    AssetClass,
    CashBalance,
    Instrument,
    OptionRight,
    PortfolioSnapshot,
    Position,
)

AS_OF = date(2026, 12, 12)
FETCHED = datetime(2026, 12, 12, 6, 0, tzinfo=UTC)
C, P = OptionRight.CALL, OptionRight.PUT


# -- builders (synthetic data only) ----------------------------------------------


def prov(source: str = "test", flags: tuple[Flag, ...] = ()) -> Provenance:
    return Provenance(source=source, fetched_at=FETCHED, as_of=AS_OF, flags=list(flags))


def sec(
    symbol: str,
    *,
    quote: str = "EQUITY",
    asset_class: str | None = "equity",
    sector: str | None = "Technology",
    industry: str | None = None,
    country: str | None = "US",
    currency: str | None = "USD",
    name: str | None = None,
    cik: str | None = None,
    cusip: str | None = None,
    taxonomy: str | None = "yahoo",
    fund_category: str | None = None,
    flags: tuple[Flag, ...] = (),
) -> SecurityInfo:
    return SecurityInfo(
        symbol=symbol,
        name=name or f"{symbol} Inc.",
        quote_type=quote,
        asset_class=asset_class,
        sector=sector,
        industry=industry,
        taxonomy=taxonomy,
        country=country,
        currency=currency,
        cik=cik,
        cusip=cusip,
        fund_category=fund_category,
        provenance=prov(flags=flags),
    )


def fund_info(symbol: str, asset_class: str = "equity", **kw) -> SecurityInfo:
    kw.setdefault("sector", None)
    kw.setdefault("country", None)
    kw.setdefault("name", f"{symbol} ETF")
    return sec(symbol, quote="ETF", asset_class=asset_class, **kw)


def pos(
    symbol: str,
    value: float,
    *,
    asset_class: AssetClass = AssetClass.STOCK,
    currency: str = "USD",
    fx: float = 1.0,
    mark: float = 100.0,
) -> Position:
    inst = Instrument(symbol=symbol, asset_class=asset_class, currency=currency)
    return Position(
        instrument=inst,
        quantity=value / mark,
        mark_price=mark,
        market_value=value,
        fx_rate_to_base=fx,
        market_value_base=value * fx,
    )


def etf(symbol: str, value: float, mark: float = 100.0) -> Position:
    return pos(symbol, value, asset_class=AssetClass.ETF, mark=mark)


def option(
    underlying: str,
    right: OptionRight,
    strike: float,
    expiry: date,
    qty: float,
    unit_price: float,
    *,
    currency: str = "USD",
    fx: float = 1.0,
) -> Position:
    inst = Instrument(
        symbol=underlying,
        asset_class=AssetClass.OPTION,
        currency=currency,
        multiplier=100.0,
        underlying_symbol=underlying,
        expiry=expiry,
        strike=strike,
        right=right,
    )
    mv = qty * 100.0 * unit_price
    return Position(
        instrument=inst,
        quantity=qty,
        mark_price=unit_price,
        market_value=mv,
        fx_rate_to_base=fx,
        market_value_base=mv * fx,
    )


def snap(positions: list[Position], cash: float, nav: float | None = None) -> PortfolioSnapshot:
    total = sum(p.market_value_base for p in positions) + cash
    return PortfolioSnapshot(
        account_id="U0000000",
        as_of=AS_OF,
        source="test",
        positions=positions,
        cash=[CashBalance(currency="USD", amount=cash, amount_base=cash)],
        summary=AccountSummary(net_liquidation=total if nav is None else nav, cash=cash),
    )


def hold(
    fund: str,
    lines: list[Holding],
    *,
    as_of: date = AS_OF,
    flags: tuple[Flag, ...] = (),
) -> HoldingsSnapshot:
    return HoldingsSnapshot(
        fund_symbol=fund,
        as_of=as_of,
        holdings=lines,
        coverage=sum(h.weight for h in lines),
        provenance=prov("nport", flags),
    )


def h(name: str, weight: float, ticker: str | None = None, **kw) -> Holding:
    return Holding(name=name, ticker=ticker, weight=weight, **kw)


def bucket(report: ExposureReport, dim: str, key: str):
    for b in report.breakdowns[dim].buckets:
        if b.key == key:
            return b
    return None


def weight(report: ExposureReport, dim: str, key: str) -> float:
    b = bucket(report, dim, key)
    return b.weight if b else 0.0


def issue(report: ExposureReport, code: str):
    found = [i for i in report.issues if i.code == code]
    assert found, f"no issue {code}; have {[i.code for i in report.issues]}"
    return found[0]


def codes(report: ExposureReport) -> set[str]:
    return {i.code for i in report.issues}


# -- research section 8.A -----------------------------------------------------------------


def case_a() -> tuple[PortfolioSnapshot, dict, dict]:
    snapshot = snap([pos("A", 30_000), pos("B", 20_000), etf("E", 40_000)], cash=10_000)
    info = {
        "A": sec("A", sector="Technology"),
        "B": sec("B", sector="Health Care"),
        "C": sec("C", sector="Technology"),
        "D": sec("D", sector="Energy"),
        "E": fund_info("E"),
    }
    holdings = {"E": hold("E", [h("A Inc", 0.5, "A"), h("C Inc", 0.3, "C"), h("D Inc", 0.2, "D")])}
    return snapshot, info, holdings


def test_research_case_a_concentration_by_issuer_and_by_holding():
    r = compute_exposure(*case_a())
    issuer = r.concentration_issuer
    # A 50,000, B 20,000, C 12,000, D 8,000 over 90,000 risky exposure (cash excluded).
    assert issuer.hhi == pytest.approx(3108 / 8100)
    assert issuer.hhi == pytest.approx(0.3837, abs=5e-5)
    assert issuer.effective_n == pytest.approx(2.606, abs=5e-4)
    assert issuer.largest_id == "ticker:A"
    assert issuer.largest_weight == pytest.approx(0.50)
    assert issuer.top1_share == pytest.approx(50 / 90)
    assert [ln.exposure_base for ln in issuer.lines] == pytest.approx([50e3, 20e3, 12e3, 8e3])
    a = issuer.lines[0]
    assert (a.direct_base, a.look_through_base) == pytest.approx((30e3, 20e3))
    assert issuer.excluded_weight == 0 and not issuer.hhi_is_lower_bound

    holding = r.concentration_holding
    # A 30,000, B 20,000, E 40,000.
    assert holding.hhi == pytest.approx(2900 / 8100)
    assert holding.hhi == pytest.approx(0.3580, abs=5e-5)
    assert holding.effective_n == pytest.approx(2.793, abs=5e-4)
    assert holding.largest_id == "E"


def test_research_case_a_breakdowns_cash_and_leverage():
    r = compute_exposure(*case_a())
    assert weight(r, "asset_class", "equity") == pytest.approx(0.90)
    assert weight(r, "asset_class", "cash_like") == pytest.approx(0.10)
    # Technology = A 30k + A 20k + C 12k through E.
    tech = bucket(r, "sector", "Technology")
    assert tech.weight == pytest.approx(0.62)
    assert [(c.symbol, c.exposure_base) for c in tech.contributors] == [
        ("E", pytest.approx(32e3)),
        ("A", pytest.approx(30e3)),
    ]
    assert weight(r, "sector", "Health Care") == pytest.approx(0.20)
    assert weight(r, "sector", "Energy") == pytest.approx(0.08)
    assert weight(r, "sector", "asset_class:cash_like") == pytest.approx(0.10)
    assert weight(r, "currency", "USD") == pytest.approx(1.0)
    for dim, bd in r.breakdowns.items():
        assert bd.total_weight == pytest.approx(1.0), dim
        assert bucket(r, dim, UNCLASSIFIED) is not None  # always shown, here at zero
        # The fixtures give no industry, so all equity is unclassified there.
        assert bd.unclassified_weight == pytest.approx(0.90 if dim == "industry" else 0.0)
    assert issue(r, "industry_unclassified").affected_weight == pytest.approx(0.90)
    assert r.cash_and_equivalents_weight == pytest.approx(0.10)
    assert r.gross_leverage == pytest.approx(0.90)
    assert r.margin_debt_base == 0
    assert r.funds[0].status == "full" and r.funds[0].coverage == pytest.approx(1.0)
    assert r.reconciliation_gap_base == pytest.approx(0.0)


# -- funds: partial, missing, stale, scaled, derivatives -------------------------------------


def test_partial_holdings_attribute_remainder_to_unattributed_bucket():
    snapshot = snap([pos("NVDA", 50_000), etf("SOXX", 40_000)], cash=10_000)
    info = {
        "NVDA": sec("NVDA", industry="Semiconductors"),
        "AVGO": sec("AVGO", industry="Semiconductors"),
        "SOXX": fund_info("SOXX", sector="Technology"),
    }
    holdings = {
        "SOXX": hold(
            "SOXX",
            [h("NVIDIA CORP", 0.25, "NVDA"), h("BROADCOM INC", 0.17, "AVGO")],
            flags=(Flag.PARTIAL,),
        )
    }
    r = compute_exposure(snapshot, info, holdings)
    # 40,000 x (1 - 0.42) = 23,200 unattributed.
    unattributed = bucket(r, "sector", "unattributed:SOXX")
    assert unattributed.exposure_base == pytest.approx(23_200)
    assert unattributed.hint == "Technology"
    assert unattributed.label == "Unattributed (SOXX)"
    assert weight(r, "sector", "Technology") == pytest.approx((50_000 + 16_800) / 100_000)
    # The asset class of the remainder is the fund's own.
    assert weight(r, "asset_class", "equity") == pytest.approx(0.90)
    assert r.breakdowns["sector"].unattributed_weight == pytest.approx(0.232)

    fund = r.funds[0]
    assert (fund.status, fund.coverage, fund.unattributed_base) == (
        "partial",
        pytest.approx(0.42),
        pytest.approx(23_200),
    )
    partial = issue(r, "holdings_partial")
    assert partial.flag is Flag.PARTIAL
    assert partial.affected_weight == pytest.approx(0.232)
    assert "42.0%" in partial.message and "23.2%" in partial.message

    conc = r.concentration_issuer
    # NVDA 50,000 + 10,000; AVGO 6,800; 23,200 unattributed stays in the basis.
    assert conc.basis_base == pytest.approx(90_000)
    assert conc.lines[0].exposure_base == pytest.approx(60_000)
    assert conc.hhi == pytest.approx((60 / 90) ** 2 + (6.8 / 90) ** 2)
    assert conc.hhi_is_lower_bound and conc.unattributed_weight == pytest.approx(0.232)
    assert any("lower bound" in n for n in r.notes)


def test_fund_without_holdings_is_one_line_and_left_out_of_issuer_concentration():
    snapshot = snap([pos("NVDA", 30_000), etf("SPY", 60_000)], cash=10_000)
    info = {"NVDA": sec("NVDA"), "SPY": fund_info("SPY", fund_category="Large Blend")}
    r = compute_exposure(snapshot, info, {})
    assert weight(r, "asset_class", "equity") == pytest.approx(0.90)
    spy = bucket(r, "sector", "unattributed:SPY")
    assert spy.weight == pytest.approx(0.60) and spy.hint == "Large Blend"
    assert weight(r, "country", "unattributed:SPY") == pytest.approx(0.60)
    missing = issue(r, "holdings_missing")
    assert missing.flag is Flag.MISSING and missing.affected_weight == pytest.approx(0.60)
    assert r.funds[0].status == "missing"

    issuer = r.concentration_issuer
    assert issuer.excluded_symbols == ["SPY"]
    assert issuer.excluded_weight == pytest.approx(0.60)
    assert issuer.n_lines == 1 and issuer.hhi == pytest.approx(1.0)
    holding = r.concentration_holding
    assert holding.hhi == pytest.approx((2 / 3) ** 2 + (1 / 3) ** 2)


def test_stale_holdings_say_how_old_they_are():
    snapshot, info, _ = case_a()
    holdings = {
        "E": hold("E", [h("A Inc", 0.5, "A"), h("C Inc", 0.5, "C")], as_of=date(2026, 9, 30))
    }
    r = compute_exposure(snapshot, info, holdings)
    stale = issue(r, "holdings_stale")
    assert stale.flag is Flag.STALE
    assert stale.affected_weight == pytest.approx(0.40)
    assert "2026-09-30" in stale.message and "73 days old" in stale.message
    assert r.funds[0].age_days == 73 and r.funds[0].stale
    assert Flag.STALE in r.funds[0].flags

    fresh = {"E": hold("E", [h("A Inc", 1.0, "A")], as_of=AS_OF - timedelta(days=45))}
    assert "holdings_stale" not in codes(compute_exposure(snapshot, info, fresh))


def test_weights_above_one_are_scaled_and_reported():
    snapshot = snap([etf("E", 50_000)], cash=50_000)
    info = {"E": fund_info("E"), "A": sec("A"), "C": sec("C")}
    # N-PORT pctVal is relative to net assets: 64.14% + 42.76% = 106.9%.
    holdings = {"E": hold("E", [h("A Inc", 0.6414, "A"), h("C Inc", 0.4276, "C")])}
    r = compute_exposure(snapshot, info, holdings)
    fund = r.funds[0]
    assert fund.raw_weight_sum == pytest.approx(1.069)
    assert fund.coverage == pytest.approx(1.0) and fund.status == "full"
    assert fund.unattributed_base == pytest.approx(0.0, abs=1e-9)
    assert r.concentration_issuer.lines[0].exposure_base == pytest.approx(50_000 * 0.6414 / 1.069)
    scaled = issue(r, "holdings_scaled")
    assert "106.9%" in scaled.message
    assert r.breakdowns["asset_class"].total_weight == pytest.approx(1.0)


def test_fund_cash_and_derivative_lines():
    snapshot = snap([etf("SOXX", 100_000)], cash=0)
    info = {"SOXX": fund_info("SOXX"), "NVDA": sec("NVDA")}
    holdings = {
        "SOXX": hold(
            "SOXX",
            [
                h("NVIDIA CORP", 0.95, "NVDA", asset_category="EC"),
                h("BLK CSH FND TREASURY SL AGENCY", 0.03, asset_category="STIV"),
                h("PHLX SEMICONDUCTOR DEC26", 0.02, asset_category="DE"),
            ],
        )
    }
    r = compute_exposure(snapshot, info, holdings)
    assert weight(r, "asset_class", "equity") == pytest.approx(0.95)
    assert weight(r, "asset_class", "cash_like") == pytest.approx(0.03)
    assert weight(r, "asset_class", DERIVATIVES_BUCKET) == pytest.approx(0.02)
    assert r.breakdowns["asset_class"].unclassified_weight == pytest.approx(0.02)
    assert r.cash_in_funds_base == pytest.approx(3_000)
    assert r.cash_and_equivalents_weight == pytest.approx(0.03)
    assert issue(r, "derivatives_in_fund").affected_weight == pytest.approx(0.02)
    conc = r.concentration_issuer
    # Cash is out of the basis, derivatives are in it but are not a name.
    assert conc.basis_base == pytest.approx(97_000)
    assert conc.n_lines == 1 and conc.hhi == pytest.approx((95 / 97) ** 2)


def test_holding_lines_without_category_inherit_and_currency_from_country():
    snapshot = snap([etf("EFA", 100_000)], cash=0)
    info = {"EFA": fund_info("EFA")}
    holdings = {
        "EFA": hold(
            "EFA",
            [
                h("TOYOTA MOTOR CORP", 0.6, country="JP"),
                h("NESTLE SA", 0.4, country="CH", currency="CHF"),
            ],
        )
    }
    r = compute_exposure(snapshot, info, holdings)
    assert weight(r, "currency", "JPY") == pytest.approx(0.6)
    assert weight(r, "currency", "CHF") == pytest.approx(0.4)
    assert weight(r, "country", "JP") == pytest.approx(0.6)
    assert issue(r, "currency_from_country").affected_weight == pytest.approx(0.6)
    assert issue(r, "asset_class_inherited").affected_weight == pytest.approx(1.0)
    assert issue(r, "issuer_by_name").affected_weight == pytest.approx(1.0)
    # No sector anywhere: unclassified, stated as such.
    assert weight(r, "sector", UNCLASSIFIED) == pytest.approx(1.0)
    assert issue(r, "sector_unclassified").affected_weight == pytest.approx(1.0)
    assert [ln.id for ln in r.concentration_issuer.lines] == ["name:TOYOTA MOTOR", "name:NESTLE"]


def test_nested_fund_is_not_looked_through_again():
    snapshot = snap([etf("AOR", 100_000)], cash=0)
    info = {"AOR": fund_info("AOR", "multi_asset"), "IVV": fund_info("IVV"), "A": sec("A")}
    holdings = {"AOR": hold("AOR", [h("ISHARES CORE S&P 500", 0.6, "IVV"), h("A", 0.4, "A")])}
    r = compute_exposure(snapshot, info, holdings)
    nested = issue(r, "nested_fund")
    assert nested.affected_weight == pytest.approx(0.6)
    assert nested.subjects == ["AOR", "IVV"]
    assert weight(r, "sector", "unattributed:IVV") == pytest.approx(0.6)
    assert r.concentration_issuer.n_lines == 1
    assert r.concentration_issuer.unattributed_weight == pytest.approx(0.6)


# -- issuer merge ---------------------------------------------------------------------------


def test_share_classes_merge_into_one_issuer():
    alphabet = "0001652044"
    snapshot = snap([pos("GOOG", 20_000), etf("SPY", 50_000)], cash=30_000)
    info = {
        "GOOG": sec("GOOG", name="Alphabet Inc.", cik=alphabet, cusip="02079K107"),
        "SPY": fund_info("SPY"),
        "MSFT": sec("MSFT"),
    }
    holdings = {
        "SPY": hold(
            "SPY",
            [
                h("ALPHABET INC-CL A", 0.04, cusip="02079K305"),
                h("ALPHABET INC-CL C", 0.03, isin="US02079K1079"),
                h("MICROSOFT CORP", 0.93, "MSFT"),
            ],
        )
    }
    r = compute_exposure(snapshot, info, holdings)
    lines = {ln.id: ln for ln in r.concentration_issuer.lines}
    goog = lines[f"cik:{alphabet}"]
    assert goog.exposure_base == pytest.approx(20_000 + 50_000 * 0.07)
    assert goog.label == "Alphabet Inc."
    assert goog.symbols == ["GOOG"]
    assert (goog.direct_base, goog.look_through_base) == pytest.approx((20_000, 3_500))
    assert r.concentration_issuer.n_lines == 2
    # At holding level GOOG stays its own line.
    assert {ln.id for ln in r.concentration_holding.lines} == {"GOOG", "SPY"}


def test_issuer_name_matching_respects_different_ciks():
    snapshot = snap([pos("AAA", 10_000), pos("BBB", 10_000)], cash=0)
    info = {
        "AAA": sec("AAA", name="Fox Holdings Inc", cik="1"),
        "BBB": sec("BBB", name="Fox Holdings Corp", cik="2"),
    }
    r = compute_exposure(snapshot, info, {})
    assert r.concentration_issuer.n_lines == 2
    info["BBB"] = sec("BBB", name="Fox Holdings Corp", cik=None)
    r2 = compute_exposure(snapshot, info, {})
    assert r2.concentration_issuer.n_lines == 1
    assert r2.concentration_issuer.lines[0].symbols == ["AAA", "BBB"]


# -- cash-like, margin, leverage -------------------------------------------------------------


def test_cash_like_fund_margin_and_leverage():
    snapshot = snap([pos("NVDA", 130_000), etf("SGOV", 20_000)], cash=-50_000)
    info = {"NVDA": sec("NVDA"), "SGOV": fund_info("SGOV", "treasury_bills")}
    r = compute_exposure(snapshot, info, {})
    assert r.net_liquidation == pytest.approx(100_000)
    assert r.cash_base == pytest.approx(-50_000)
    assert r.margin_debt_base == pytest.approx(50_000)
    assert r.cash_like_funds_base == pytest.approx(20_000)
    assert r.cash_and_equivalents_weight == pytest.approx(-0.30)
    assert weight(r, "asset_class", "cash_like") == pytest.approx(-0.30)
    assert weight(r, "asset_class", "equity") == pytest.approx(1.30)
    assert r.gross_exposure_base == pytest.approx(150_000)
    assert r.gross_leverage == pytest.approx(1.5)
    assert r.risky_gross_exposure_base == pytest.approx(130_000)
    # SGOV is neither a holding-level nor an issuer-level concentration line.
    assert r.concentration_holding.n_lines == 1
    assert r.concentration_holding.hhi == pytest.approx(1.0)
    assert r.concentration_issuer.excluded_weight == 0
    assert [f.status for f in r.funds] == ["cash_like"]
    assert "holdings_missing" not in codes(r)


def test_curated_cash_like_list_works_without_classification():
    snapshot = snap([pos("BIL", 10_000, asset_class=AssetClass.ETF)], cash=0)
    r = compute_exposure(snapshot, {}, {})
    assert weight(r, "asset_class", "cash_like") == pytest.approx(1.0)
    assert r.concentration_holding.n_lines == 0 and r.concentration_holding.hhi is None


def test_leveraged_fund_with_configured_factor():
    snapshot = snap([etf("SOXL", 20_000)], cash=80_000)
    info = {"SOXL": fund_info("SOXL", name="Direxion Daily Semiconductor Bull 3X Shares")}
    params = ExposureParams(fund_leverage={"SOXL": 3.0})
    r = compute_exposure(snapshot, info, {}, params=params)
    assert weight(r, "asset_class", "equity") == pytest.approx(0.60)
    assert r.gross_leverage == pytest.approx(0.60)
    assert r.funds[0].status == "leveraged" and r.funds[0].leverage == 3.0
    assert "leverage_applied" in codes(r)
    # Without the factor: counted at 1x and flagged.
    r1 = compute_exposure(snapshot, info, {})
    assert weight(r1, "asset_class", "equity") == pytest.approx(0.20)
    unknown = issue(r1, "leverage_unknown")
    assert unknown.flag is Flag.UNRELIABLE and unknown.affected_weight == pytest.approx(0.20)


@pytest.mark.parametrize(
    ("name", "category", "flagged"),
    [
        ("ProShares UltraPro Short QQQ", None, True),
        ("ProShares Ultra QQQ", None, True),
        ("Some Fund", "Trading--Inverse Equity", True),
        ("iShares Ultra Short-Term Bond Active ETF", "Ultrashort Bond", False),
        ("Vanguard Short-Term Bond ETF", None, False),
        ("SPDR S&P 500 ETF Trust", "Large Blend", False),
    ],
)
def test_leverage_name_detection(name, category, flagged):
    snapshot = snap([etf("X", 10_000)], cash=0)
    info = {"X": fund_info("X", name=name, fund_category=category)}
    assert ("leverage_unknown" in codes(compute_exposure(snapshot, info, {}))) is flagged


# -- options ---------------------------------------------------------------------------------


def expiry_for(t_years: float) -> date:
    return AS_OF + timedelta(days=round(t_years * 365) - 1)


def test_research_case_h_delta_adjusted_notional_from_mark():
    expiry = expiry_for(1.0)
    assert year_fraction(AS_OF, expiry) == pytest.approx(1.0)
    price = bs_price(C, 100, 100, 1.0, 0.20, r=0.05)  # 10.450584
    snapshot = snap([option("F", C, 100, expiry, 2, price)], cash=100_000)
    inputs = {"F": OptionMarketInputs(spot=100, vol=0.35, vol_source="realized_1y", rate=0.05)}
    r = compute_exposure(snapshot, {"F": sec("F")}, {}, option_inputs=inputs)
    line = r.options.lines[0]
    assert line.status == "evaluated" and line.vol_source == "mark_implied"
    assert line.vol == pytest.approx(0.20, abs=1e-6)
    assert line.delta == pytest.approx(0.636831, abs=1e-6)
    assert line.delta_notional_base == pytest.approx(12_736.61, abs=0.01)
    assert line.notional_base == pytest.approx(20_000)
    assert r.options.delta_adjusted_exposure_base == pytest.approx(12_736.61, abs=0.01)
    # Exposure goes to the underlying; the option's market value is not counted again.
    nav = 100_000 + 2 * 100 * price
    assert weight(r, "sector", "Technology") == pytest.approx(12_736.61 / nav, abs=1e-7)
    assert r.concentration_holding.lines[0].id == "F"
    assert r.gross_exposure_base == pytest.approx(12_736.61, abs=0.01)
    assert r.options.nearest_days_to_expiry == 364
    assert "option_vol_fallback" not in codes(r)
    assert any("Black-Scholes-Merton" in n for n in r.notes)


def test_option_falls_back_to_supplied_vol_when_mark_is_unusable():
    expiry = expiry_for(1.0)
    # 0.01 per share is below the European lower bound of a call 10 points in the money.
    snapshot = snap([option("F", C, 90, expiry, 2, 0.01)], cash=100_000)
    inputs = {"F": OptionMarketInputs(spot=100, vol=0.20, vol_source="realized_1y", rate=0.05)}
    r = compute_exposure(snapshot, {"F": sec("F")}, {}, option_inputs=inputs)
    line = r.options.lines[0]
    expected = bs_greeks(C, 100, 90, 1.0, 0.20, 0.05).delta
    assert line.vol_source == "realized_1y" and line.delta == pytest.approx(expected)
    fallback = issue(r, "option_vol_fallback")
    assert fallback.flag is Flag.ESTIMATED
    assert "realized_1y" in fallback.message
    assert fallback.affected_weight == pytest.approx(abs(line.delta_notional_base) / 100_002)


def test_research_short_put_delta():
    expiry = expiry_for(0.25)  # 91 days -> t = 0.2493
    t = year_fraction(AS_OF, expiry)
    price = bs_price(P, 100, 100, t, 0.30, r=0.05)
    snapshot = snap([option("SPY", P, 100, expiry, -1, price)], cash=50_000)
    inputs = {"SPY": OptionMarketInputs(spot=100, rate=0.05)}
    r = compute_exposure(snapshot, {"SPY": fund_info("SPY")}, {}, option_inputs=inputs)
    line = r.options.lines[0]
    # Research F: delta of the put -0.437097 at T = 0.25; one day less moves it slightly.
    assert line.delta == pytest.approx(-0.437097, abs=1e-3)
    assert line.delta_notional_base == pytest.approx(-1 * 100 * line.delta * 100)
    assert line.delta_notional_base > 0  # a short put is long the underlying
    assert r.options.short_option_notional_base == pytest.approx(10_000)
    # Underlying is a fund without holdings: the delta exposure is unattributed SPY.
    assert weight(r, "sector", "unattributed:SPY") == pytest.approx(
        line.delta_notional_base / r.net_liquidation
    )


def test_option_without_spot_is_not_evaluated_and_reported():
    expiry = expiry_for(0.5)
    snapshot = snap([pos("A", 50_000), option("XYZ", C, 50, expiry, 3, 4.0)], cash=48_800)
    r = compute_exposure(snapshot, {"A": sec("A"), "XYZ": sec("XYZ")}, {})
    line = r.options.lines[0]
    assert line.status == "not_evaluated" and line.reason == "no_spot"
    assert line.delta_notional_base is None
    assert r.options.n_not_evaluated == 1
    assert r.options.not_evaluated_weight == pytest.approx(1_200 / 100_000)
    missing = issue(r, "option_no_spot")
    assert missing.flag is Flag.MISSING
    assert missing.affected_weight == pytest.approx(0.012)
    assert "no underlying price" in missing.message
    # Nothing from XYZ reaches the breakdowns.
    assert all(c.symbol != "XYZ" for b in r.breakdowns["sector"].buckets for c in b.contributors)
    assert r.positions[-1].method == "not_evaluated"


def test_option_spot_from_held_position_and_missing_vol():
    expiry = expiry_for(0.5)
    t = year_fraction(AS_OF, expiry)
    good = bs_price(C, 100, 110, t, 0.30)  # priced at rate 0 = the fallback rate
    snapshot = snap(
        [pos("A", 10_000, mark=100.0), option("A", C, 110, expiry, 1, good)], cash=10_000
    )
    r = compute_exposure(snapshot, {"A": sec("A")}, {})
    line = r.options.lines[0]
    assert line.spot_source == "position_mark" and line.spot == 100.0
    assert line.vol == pytest.approx(0.30, abs=1e-6) and line.rate_assumed
    assert {"option_spot_from_position", "option_rate_assumed"} <= codes(r)
    # Holding line A = stock + option delta.
    assert r.concentration_holding.lines[0].exposure_base == pytest.approx(
        10_000 + 100 * line.delta * 100
    )

    # A mark below the European floor and no supplied vol: not evaluated.
    snapshot_bad = snap([pos("A", 10_000), option("A", C, 80, expiry, 1, 0.5)], cash=10_000)
    bad = compute_exposure(snapshot_bad, {"A": sec("A")}, {}).options.lines[0]
    assert (bad.status, bad.reason) == ("not_evaluated", "no_vol")


def test_option_on_fund_with_holdings_is_looked_through():
    expiry = expiry_for(1.0)
    snapshot = snap([option("SOXX", P, 100, expiry, -2, 0.0)], cash=100_000)
    info = {"SOXX": fund_info("SOXX"), "NVDA": sec("NVDA"), "AVGO": sec("AVGO")}
    holdings = {"SOXX": hold("SOXX", [h("NVIDIA", 0.6, "NVDA"), h("BROADCOM", 0.4, "AVGO")])}
    inputs = {"SOXX": OptionMarketInputs(spot=100, vol=0.3, rate=0.0)}
    r = compute_exposure(snapshot, info, holdings, option_inputs=inputs)
    d = r.options.lines[0].delta_notional_base
    lines = {ln.id: ln.exposure_base for ln in r.concentration_issuer.lines}
    assert lines["ticker:NVDA"] == pytest.approx(0.6 * d)
    assert lines["ticker:AVGO"] == pytest.approx(0.4 * d)


def test_option_contract_terms_missing_and_expired():
    inst = Instrument(symbol="ZZZ", asset_class=AssetClass.OPTION, underlying_symbol="ZZZ")
    broken = Position(
        instrument=inst, quantity=1, mark_price=1, market_value=100, market_value_base=100
    )
    expired = option("A", C, 90, AS_OF - timedelta(days=3), 1, 10.0)
    snapshot = snap([pos("A", 10_000), broken, expired], cash=0)
    r = compute_exposure(snapshot, {"A": sec("A")}, {})
    by_key = {o.key: o for o in r.options.lines}
    assert by_key["option:ZZZ"].reason == "terms_missing"
    old = by_key[expired.key]
    assert old.status == "evaluated" and old.delta == 1.0
    assert old.expired and old.days_to_expiry == 0
    assert "option_expired" in codes(r) and "option_terms_missing" in codes(r)


def test_option_inputs_flags_are_carried():
    expiry = expiry_for(1.0)
    snapshot = snap([option("F", C, 100, expiry, 1, 0.0)], cash=10_000)
    inputs = {"F": OptionMarketInputs(spot=100, vol=0.2, rate=0.05, flags=[Flag.STALE])}
    r = compute_exposure(snapshot, {"F": sec("F")}, {}, option_inputs=inputs)
    assert issue(r, "option_inputs_stale").flag is Flag.STALE


# -- classification gaps, currencies, taxonomy ---------------------------------------------------


def test_missing_classification_is_unclassified_and_reported():
    snapshot = snap([pos("A", 40_000), pos("ZZZ", 30_000), etf("QQQX", 20_000)], cash=10_000)
    r = compute_exposure(snapshot, {"A": sec("A")}, {})
    # A stock without data is still equity (broker type); an ETF without data is not.
    assert weight(r, "asset_class", "equity") == pytest.approx(0.70)
    assert weight(r, "asset_class", UNCLASSIFIED) == pytest.approx(0.20)
    assert weight(r, "sector", UNCLASSIFIED) == pytest.approx(0.30)
    assert weight(r, "sector", "unattributed:QQQX") == pytest.approx(0.20)
    assert weight(r, "currency", "USD") == pytest.approx(0.80)
    missing = issue(r, "classification_missing")
    assert missing.subjects == ["QQQX", "ZZZ"]
    assert missing.affected_weight == pytest.approx(0.50)
    assert issue(r, "sector_unclassified").subjects == ["ZZZ"]
    assert issue(r, "asset_class_unclassified").affected_weight == pytest.approx(0.20)


def test_commodity_fund_sector_is_not_applicable():
    snapshot = snap([etf("GLD", 25_000)], cash=75_000)
    info = {"GLD": fund_info("GLD", "commodity:gold", fund_category="Commodities Focused")}
    r = compute_exposure(snapshot, info, {})
    assert weight(r, "asset_class", "commodity") == pytest.approx(0.25)
    assert weight(r, "sector", "asset_class:commodity") == pytest.approx(0.25)
    assert weight(r, "country", "asset_class:commodity") == pytest.approx(0.25)
    assert weight(r, "currency", "USD") == pytest.approx(1.0)
    assert bucket(r, "sector", "asset_class:commodity").label == "Not applicable (Commodities)"
    assert "sector_unclassified" not in codes(r)


def test_foreign_currency_position_uses_base_value():
    sap = pos("SAP", 10_000, currency="EUR", fx=1.1)
    snapshot = PortfolioSnapshot(
        account_id="U0000000",
        as_of=AS_OF,
        source="test",
        positions=[sap],
        cash=[
            CashBalance(currency="USD", amount=5_000, amount_base=5_000),
            CashBalance(currency="EUR", amount=1_000, fx_rate_to_base=1.1, amount_base=1_100),
        ],
        summary=AccountSummary(net_liquidation=17_100, cash=6_100),
    )
    info = {"SAP": sec("SAP", country="DE", currency="EUR")}
    r = compute_exposure(snapshot, info, {})
    assert weight(r, "currency", "EUR") == pytest.approx(12_100 / 17_100)
    assert weight(r, "currency", "USD") == pytest.approx(5_000 / 17_100)
    assert weight(r, "country", "DE") == pytest.approx(11_000 / 17_100)
    assert r.cash_base == pytest.approx(6_100)


def test_mixed_taxonomies_and_flagged_classification():
    snapshot = snap([pos("A", 50_000), pos("B", 50_000)], cash=0)
    info = {
        "A": sec("A", sector="Technology"),
        "B": sec("B", sector="Services-Computer Programming", taxonomy="sic", flags=(Flag.STALE,)),
    }
    r = compute_exposure(snapshot, info, {})
    assert r.breakdowns["sector"].taxonomies == ["sic", "yahoo"]
    assert issue(r, "taxonomy_mixed").flag is Flag.TAXONOMY_MISMATCH
    stale = issue(r, "info_stale")
    assert stale.subjects == ["B"] and stale.affected_weight == pytest.approx(0.5)


# -- accounting checks ---------------------------------------------------------------------------


def test_reconciliation_gap_is_reported_not_bucketed():
    snapshot = snap([pos("A", 90_000)], cash=5_000, nav=100_000)
    r = compute_exposure(snapshot, {"A": sec("A")}, {})
    assert r.reconciliation_gap_base == pytest.approx(5_000)
    gap = issue(r, "reconciliation_gap")
    assert gap.affected_weight == pytest.approx(0.05)
    assert r.breakdowns["asset_class"].total_weight == pytest.approx(0.95)


def test_futures_count_at_notional():
    fut = Position(
        instrument=Instrument(
            symbol="MESZ6",
            asset_class=AssetClass.FUTURE,
            multiplier=5,
            underlying_symbol="MES",
        ),
        quantity=2,
        mark_price=6_000,
        market_value=0.0,
        market_value_base=0.0,
    )
    snapshot = snap([fut], cash=100_000)
    r = compute_exposure(snapshot, {}, {})
    assert r.positions[0].exposure_base == pytest.approx(60_000)
    assert r.gross_leverage == pytest.approx(0.60)
    assert "futures_notional" in codes(r)


def test_invalid_market_value_is_left_out_and_reported():
    bad = pos("A", 10_000).model_copy(update={"market_value_base": float("nan")})
    snapshot = snap([pos("B", 10_000)], cash=0, nav=20_000)
    snapshot = snapshot.model_copy(update={"positions": [bad, *snapshot.positions]})
    r = compute_exposure(snapshot, {"B": sec("B")}, {})
    assert issue(r, "invalid_value").subjects == ["A"]
    assert [p.method for p in r.positions] == ["invalid", "market_value"]
    json.dumps(r.model_dump(mode="json"), allow_nan=False)


def test_non_positive_net_liquidation_raises():
    with pytest.raises(ExposureError):
        compute_exposure(snap([pos("A", 10_000)], cash=-10_000), {}, {})


def test_json_safe_and_deterministic():
    expiry = expiry_for(0.5)
    snapshot, info, holdings = case_a()
    positions = [*snapshot.positions, option("A", P, 90, expiry, -1, 2.0)]
    s1 = snapshot.model_copy(update={"positions": positions})
    s2 = snapshot.model_copy(update={"positions": list(reversed(positions))})
    info2 = dict(reversed(list(info.items())))
    inputs = {"A": OptionMarketInputs(spot=100, vol=0.3, rate=0.04)}
    d1 = compute_exposure(s1, info, holdings, option_inputs=inputs).model_dump(mode="json")
    d2 = compute_exposure(s2, info2, holdings, option_inputs=inputs).model_dump(mode="json")
    assert json.dumps(d1, allow_nan=False) == json.dumps(d2, allow_nan=False)


def test_breakdowns_agree_on_the_total():
    snapshot = snap([pos("NVDA", 50_000), etf("SOXX", 40_000), etf("SGOV", 20_000)], cash=-10_000)
    info = {
        "NVDA": sec("NVDA"),
        "SOXX": fund_info("SOXX"),
        "SGOV": fund_info("SGOV", "treasury_bills"),
    }
    holdings = {"SOXX": hold("SOXX", [h("NVIDIA", 0.3, "NVDA", country="US")])}
    r = compute_exposure(snapshot, info, holdings)
    totals = {dim: bd.total_weight for dim, bd in r.breakdowns.items()}
    assert all(v == pytest.approx(1.0) for v in totals.values()), totals
    assert weight(r, "asset_class", "cash_like") == pytest.approx(r.cash_and_equivalents_weight)


def test_chinese_labels_and_messages():
    snapshot = snap([pos("A", 50_000), etf("SPY", 40_000)], cash=10_000)
    r = compute_exposure(snapshot, {"A": sec("A"), "SPY": fund_info("SPY")}, {}, lang="zh")
    assert bucket(r, "asset_class", "equity").label == "股票"
    assert bucket(r, "sector", UNCLASSIFIED).label == "未分类"
    assert bucket(r, "sector", "unattributed:SPY").label == "SPY 未穿透部分"
    assert "无法穿透" in issue(r, "holdings_missing").message
    assert "40.0%" in issue(r, "holdings_missing").message


def test_params_reject_non_finite_values():
    with pytest.raises(ValueError):
        ExposureParams(fund_leverage={"SOXL": float("inf")})
    with pytest.raises(ValueError):
        ExposureParams(fallback_rate=float("nan"))
    with pytest.raises(ValueError):
        ExposureParams(min_reliable_iv=float("inf"))


# -- review fixes ------------------------------------------------------------------------------


def test_option_with_non_finite_fx_or_multiplier_never_leaks_nan():
    expiry = expiry_for(1.0)
    inputs = {"F": OptionMarketInputs(spot=100, vol=0.2, rate=0.0)}
    good = option("F", C, 100, expiry, 1, 10.0)
    bad_fx = good.model_copy(update={"fx_rate_to_base": float("nan")})
    r = compute_exposure(snap([bad_fx], cash=1_000), {"F": sec("F")}, {}, option_inputs=inputs)
    assert r.positions[0].method == "invalid"
    assert issue(r, "invalid_value").subjects == [good.key]
    json.dumps(r.model_dump(mode="json"), allow_nan=False)

    bad_m = good.model_copy(
        update={"instrument": good.instrument.model_copy(update={"multiplier": float("nan")})}
    )
    r2 = compute_exposure(snap([bad_m], cash=1_000), {"F": sec("F")}, {}, option_inputs=inputs)
    assert r2.options.lines[0].reason == "terms_missing"
    json.dumps(r2.model_dump(mode="json"), allow_nan=False)


def test_holdings_snapshot_without_usable_lines_counts_as_missing():
    snapshot = snap([pos("A", 50_000), etf("E", 50_000)], cash=0)
    info = {"A": sec("A"), "E": fund_info("E")}
    empty = HoldingsSnapshot(
        fund_symbol="E", as_of=AS_OF, holdings=[], coverage=0.0, provenance=prov()
    )
    r = compute_exposure(snapshot, info, {"E": empty})
    assert r.funds[0].status == "missing"
    assert issue(r, "holdings_missing").affected_weight == pytest.approx(0.5)
    assert r.concentration_issuer.excluded_symbols == ["E"]
    assert not r.concentration_issuer.hhi_is_lower_bound
    assert r.concentration_issuer.hhi == pytest.approx(1.0)

    nan_only = empty.model_copy(update={"holdings": [h("X", float("nan"), "X")]})
    r2 = compute_exposure(snapshot, info, {"E": nan_only})
    assert r2.funds[0].status == "missing"
    assert {"holdings_missing", "holdings_invalid"} <= codes(r2)


def test_provider_partial_flag_makes_the_fund_partial():
    snapshot = snap([etf("E", 100_000)], cash=0)
    info = {"E": fund_info("E"), "A": sec("A")}
    holdings = {"E": hold("E", [h("A Inc", 0.95, "A")], flags=(Flag.PARTIAL,))}
    r = compute_exposure(snapshot, info, holdings)
    assert r.funds[0].status == "partial"
    assert issue(r, "holdings_partial").affected_weight == pytest.approx(0.05)


def test_weights_are_scaled_by_the_sum_of_long_weights():
    snapshot = snap([etf("E", 100_000)], cash=0)
    info = {"E": fund_info("E"), "A": sec("A"), "C": sec("C")}
    lines = [
        h("A Inc", 0.70, "A"),
        h("C Inc", 0.37, "C"),
        h("INDEX FUTURE DEC26", -0.03, asset_category="DE"),
    ]
    r = compute_exposure(snapshot, info, {"E": hold("E", lines)})
    # Long weights 107%: every line is divided by 1.07 (market-data.md 3.4 correction).
    ids = {ln.id: ln.exposure_base for ln in r.concentration_issuer.lines}
    assert ids["ticker:A"] == pytest.approx(100_000 * 0.70 / 1.07)
    assert r.funds[0].derivatives_base == pytest.approx(-100_000 * 0.03 / 1.07)
    assert r.funds[0].raw_weight_sum == pytest.approx(1.04)
    assert "107.0%" in issue(r, "holdings_scaled").message


def test_supplied_vol_message_when_mark_iv_is_switched_off():
    expiry = expiry_for(1.0)
    price = bs_price(C, 100, 100, 1.0, 0.20, r=0.05)
    snapshot = snap([option("F", C, 100, expiry, 2, price)], cash=100_000)
    inputs = {"F": OptionMarketInputs(spot=100, vol=0.25, vol_source="chain_iv", rate=0.05)}
    params = ExposureParams(prefer_mark_implied_vol=False)
    r = compute_exposure(snapshot, {"F": sec("F")}, {}, option_inputs=inputs, params=params)
    assert r.options.lines[0].vol == pytest.approx(0.25)
    msg = issue(r, "option_vol_fallback").message
    assert "no usable implied volatility" not in msg and "chain_iv" in msg


def test_expired_option_ignores_supplied_vol():
    expired = option("A", C, 90, AS_OF - timedelta(days=3), 1, 10.0)
    inputs = {"A": OptionMarketInputs(spot=100, vol=0.3, rate=0.0)}
    r = compute_exposure(
        snap([pos("A", 10_000), expired], cash=0), {"A": sec("A")}, {}, option_inputs=inputs
    )
    line = r.options.lines[0]
    assert line.delta == 1.0 and line.vol is None and line.vol_source is None
    assert "option_vol_fallback" not in codes(r)


def test_bulgaria_is_in_the_euro_area():
    snapshot = snap([etf("E", 100_000)], cash=0)
    holdings = {"E": hold("E", [h("SOFIA BANK AD", 1.0, country="BG", asset_category="EC")])}
    r = compute_exposure(snapshot, {"E": fund_info("E")}, holdings)
    assert weight(r, "currency", "EUR") == pytest.approx(1.0)


def test_option_rate_and_spot_issues_state_the_weight_affected():
    expiry = expiry_for(0.5)
    t = year_fraction(AS_OF, expiry)
    price = bs_price(C, 100, 110, t, 0.30)
    snapshot = snap([pos("A", 10_000), option("A", C, 110, expiry, 1, price)], cash=10_000)
    r = compute_exposure(snapshot, {"A": sec("A")}, {})
    d = abs(r.options.lines[0].delta_notional_base)
    assert issue(r, "option_rate_assumed").affected_weight == pytest.approx(d / r.net_liquidation)
    spot = issue(r, "option_spot_from_position")
    assert spot.affected_weight == pytest.approx(d / r.net_liquidation)


# -- end-to-end run fixes (2026-12) ------------------------------------------------------------


def test_physical_commodity_trust_needs_no_look_through():
    # A gold trust holds one asset: it is one line in its asset class, in its
    # trading currency, with no data flag and no "not looked through" bucket.
    snapshot = snap([pos("NVDA", 30_000), etf("GLD", 25_000)], cash=45_000)
    info = {
        "NVDA": sec("NVDA"),
        "GLD": fund_info("GLD", "commodity:gold", fund_category="Commodities Focused"),
    }
    r = compute_exposure(snapshot, info, {})
    assert weight(r, "asset_class", "commodity") == pytest.approx(0.25)
    assert weight(r, "currency", "USD") == pytest.approx(1.0)
    assert all(not b.key.startswith("unattributed:") for bd in r.breakdowns.values()
               for b in bd.buckets)  # fmt: skip
    assert not [i for i in r.issues if "GLD" in i.subjects]
    [gld] = r.funds
    assert gld.status == "full" and gld.single_asset and gld.flags == []
    assert gld.coverage == pytest.approx(1.0) and gld.unattributed_base == 0.0
    issuer = r.concentration_issuer
    assert issuer.excluded_symbols == [] and issuer.excluded_weight == 0.0
    assert not issuer.hhi_is_lower_bound
    lines = {tuple(ln.symbols): ln for ln in issuer.lines}
    assert lines[("GLD",)].weight == pytest.approx(0.25)
    assert lines[("GLD",)].direct_base == pytest.approx(25_000)
    assert issuer.hhi == pytest.approx((30 / 55) ** 2 + (25 / 55) ** 2)
    zh = compute_exposure(snapshot, info, {}, lang="zh")
    assert not [i for i in zh.issues if "GLD" in i.subjects]


def test_trusts_on_the_same_commodity_merge_and_crypto_trusts_stay_apart():
    snapshot = snap(
        [etf("GLD", 20_000), etf("IAU", 10_000), etf("IBIT", 15_000), etf("ETHA", 5_000)],
        cash=50_000,
    )
    info = {
        "GLD": fund_info("GLD", "commodity:gold"),
        "IAU": fund_info("IAU", "commodity:gold"),
        "IBIT": fund_info("IBIT", "crypto"),
        "ETHA": fund_info("ETHA", "crypto"),
    }
    r = compute_exposure(snapshot, info, {})
    assert weight(r, "asset_class", "commodity") == pytest.approx(0.30)
    assert weight(r, "asset_class", "crypto") == pytest.approx(0.20)
    assert weight(r, "currency", "USD") == pytest.approx(1.0)
    assert {f.symbol: f.status for f in r.funds} == dict.fromkeys(
        ["ETHA", "GLD", "IAU", "IBIT"], "full"
    )
    issuer = r.concentration_issuer
    by_symbols = {tuple(ln.symbols): ln.weight for ln in issuer.lines}
    assert by_symbols == pytest.approx({("GLD", "IAU"): 0.30, ("IBIT",): 0.15, ("ETHA",): 0.05})
    assert issuer.excluded_symbols == []
    assert "holdings_missing" not in codes(r)


def test_fund_where_look_through_matters_keeps_the_missing_flag():
    snapshot = snap([etf("GLD", 25_000), etf("QQQ", 25_000)], cash=50_000)
    info = {"GLD": fund_info("GLD", "commodity:gold"), "QQQ": fund_info("QQQ")}
    r = compute_exposure(snapshot, info, {})
    missing = issue(r, "holdings_missing")
    assert missing.subjects == ["QQQ"] and missing.flag is Flag.MISSING
    assert r.concentration_issuer.excluded_symbols == ["QQQ"]
    assert {f.symbol: f.status for f in r.funds} == {"GLD": "full", "QQQ": "missing"}


def test_expired_option_never_gives_a_negative_days_to_expiry():
    expired = option("A", C, 90, AS_OF - timedelta(days=3), 1, 10.0)
    live = option("A", C, 110, AS_OF + timedelta(days=30), 1, 2.0)
    snapshot = snap([pos("A", 10_000), expired, live], cash=0)
    r = compute_exposure(snapshot, {"A": sec("A")}, {})
    assert r.options.nearest_expiry == AS_OF + timedelta(days=30)
    assert r.options.nearest_days_to_expiry == 30
    assert all(o.days_to_expiry is None or o.days_to_expiry >= 0 for o in r.options.lines)
    only_expired = compute_exposure(snap([pos("A", 10_000), expired], cash=0), {"A": sec("A")}, {})
    assert only_expired.options.nearest_expiry is None
    assert only_expired.options.nearest_days_to_expiry is None
    assert "option_expired" in codes(only_expired)


def test_stated_leverage_from_classification_is_used():
    snapshot = snap([etf("SOXL", 20_000)], cash=80_000)
    info = {
        "SOXL": fund_info("SOXL", name="Direxion Daily Semiconductor Bull 3X Shares").model_copy(
            update={"leverage": 3.0}
        )
    }
    r = compute_exposure(snapshot, info, {})
    assert r.funds[0].status == "leveraged" and r.funds[0].leverage == 3.0
    assert weight(r, "asset_class", "equity") == pytest.approx(0.60)
    assert "leverage_unknown" not in codes(r)
    # A factor in the parameters wins over the classification.
    r2 = compute_exposure(snapshot, info, {}, params=ExposureParams(fund_leverage={"SOXL": 2.0}))
    assert r2.funds[0].leverage == 2.0


def test_zero_fund_leverage_is_rejected():
    with pytest.raises(ValueError):
        ExposureParams(fund_leverage={"SOXL": 0.0})


def test_chinese_messages_use_the_glossary():
    import pathlib

    import portfolio_reviewer.analytics.exposure as ex

    text = pathlib.Path(ex.__file__).read_text(encoding="utf-8")
    for word in ("您", "占净资产", "净资产为", "与净资产", "论点"):
        assert word not in text, word
    snapshot = snap([pos("A", 50_000), etf("SPY", 40_000)], cash=10_000)
    r = compute_exposure(snapshot, {"A": sec("A"), "SPY": fund_info("SPY")}, {}, lang="zh")
    assert "净清算价值" in issue(r, "holdings_missing").message


def test_cash_position_counts_as_broker_cash_not_as_leverage():
    # The docstring promises broker cash is left out of leverage; a cash row
    # that arrives as a position is broker cash too.
    cash_row = pos("USD", 20_000, asset_class=AssetClass.CASH, mark=1.0)
    snapshot = snap([pos("A", 80_000), cash_row], cash=0)
    r = compute_exposure(snapshot, {"A": sec("A")}, {})
    assert r.gross_leverage == pytest.approx(0.80)
    assert r.net_leverage == pytest.approx(0.80)
    assert r.cash_like_funds_base == pytest.approx(0.0)
    assert r.cash_and_equivalents_weight == pytest.approx(0.20)
    assert weight(r, "asset_class", "cash_like") == pytest.approx(0.20)


def test_securities_lending_collateral_is_not_fund_cash():
    # N-PORT lists cash collateral for lent securities; it is offset by a
    # liability, so it is not part of what the fund holds.
    snapshot = snap([etf("E", 100_000)], cash=0)
    lines = [
        h("A Inc", 0.6, "A"),
        h("B Inc", 0.4, "B"),
        h("Collateral pool", 0.03, asset_category="STIV", is_collateral=True),
    ]
    info = {"E": fund_info("E"), "A": sec("A"), "B": sec("B")}
    r = compute_exposure(snapshot, info, {"E": hold("E", lines)})
    assert weight(r, "asset_class", "equity") == pytest.approx(1.0)
    assert r.cash_in_funds_base == pytest.approx(0.0)
    assert r.funds[0].n_holdings == 2 and r.funds[0].status == "full"


def test_holdings_with_the_same_lei_are_one_issuer():
    snapshot = snap([etf("E", 100_000)], cash=0)
    lines = [
        h("Alpha Holdings Senior Note", 0.3, lei="5493001KJTIIGC8Y1R12", asset_category="DBT"),
        h("Alpha Finance Sub Note", 0.2, lei="5493001KJTIIGC8Y1R12", asset_category="DBT"),
        h("Beta Corp Note", 0.5, lei="549300ZZZZZZZZZZZZ99", asset_category="DBT"),
    ]
    r = compute_exposure(snapshot, {"E": fund_info("E", "bond")}, {"E": hold("E", lines)})
    issuer = r.concentration_issuer
    assert issuer.n_lines == 2
    assert sorted(ln.weight for ln in issuer.lines) == pytest.approx([0.5, 0.5])
    assert "issuer_by_name" not in codes(r)
