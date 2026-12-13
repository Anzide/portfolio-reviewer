"""Tests for analytics.hedging.

Every market input here is made up: spot prices, option quotes (bid, ask, open
interest), dividends, fund holdings, the T-bill yield and the index volatility.
The option quotes were generated from a Black-Scholes-Merton price at chosen
volatilities and rounded to cents. Expected values were worked out by hand in
a separate script (own Black-Scholes-Merton and implied-volatility solver,
plain arithmetic), not with the code under test. The unit vectors follow the
method of the research file ``hedging-method.md`` (with its cross-check
corrections) on these synthetic inputs; the pipeline tests use a synthetic
book of 75,000 USD (NVDA 30,000, GOOG 15,000, IBKR, GLD, SGOV 10,000 each)
with made-up returns.
"""

import json
import math
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from portfolio_reviewer.analytics.hedging import (
    CandidateInstrument,
    HedgeParams,
    HedgeScenario,
    PriorHedgeState,
    RateInput,
    SleeveDefinition,
    _Built,
    _enforce_refusals,
    _Payoff,
    build_hedge_report,
    check_quote,
    continuous_rate,
    daily_reset_return,
    dividend_yield,
    etf_overlap,
    hedge_findings,
    inverse_decay_per_year,
    inverse_fund_ratio,
    is_standard_monthly,
    lowest_qualified_benchmark,
    mid_implied_vol,
    scenarios_from_report,
    sessions_between,
    size_contracts,
    wording_violations,
)
from portfolio_reviewer.analytics.options import bs_greeks
from portfolio_reviewer.analytics.risk import RiskNote
from portfolio_reviewer.analytics.scenarios import (
    FactorMove,
    PositionScenarioResult,
    ScenarioReport,
    ScenarioResult,
)
from portfolio_reviewer.config import HedgingConfig
from portfolio_reviewer.findings.models import Comparator, FindingKind, Metric
from portfolio_reviewer.marketdata.base import (
    CorporateAction,
    CorporateActionKind,
    Flag,
    Holding,
    HoldingsSnapshot,
    OptionChain,
    OptionQuote,
    Provenance,
)
from portfolio_reviewer.models import (
    AccountSummary,
    AssetClass,
    Instrument,
    Lot,
    OptionRight,
    PortfolioSnapshot,
    Position,
)

AS_OF = date(2026, 12, 11)
EXPIRY = date(2027, 3, 19)
T = 98 / 365
NAV = 75_000.0
C, P = OptionRight.CALL, OptionRight.PUT
# Synthetic prices (not market data).
SPOT = {
    "SPY": 671.85,
    "QQQ": 601.47,
    "QQQM": 246.30,
    "SMH": 412.35,
    "SOXX": 128.90,
    "NVDA": 118.70,
    "GOOG": 238.60,
    "IBKR": 70.00,
    "GLD": 380.00,
    "SGOV": 100.50,
    "PSQ": 30.00,
    "SQQQ": 15.00,
}
WEIGHTS = {"NVDA": 0.4, "GOOG": 0.2, "IBKR": 0.4 / 3, "GLD": 0.4 / 3, "SGOV": 0.4 / 3}
UNIVERSE = [
    CandidateInstrument(symbol="SPY", exposure_tags=["broad_us"], index_key="SPX"),
    CandidateInstrument(symbol="QQQ", exposure_tags=["nasdaq100"], index_key="NDX"),
    CandidateInstrument(symbol="QQQM", exposure_tags=["nasdaq100"], index_key="NDX"),
    CandidateInstrument(symbol="SMH", exposure_tags=["semiconductors"]),
    CandidateInstrument(symbol="SOXX", exposure_tags=["semiconductors"]),
]
# A made-up 91-day T-bill discount yield of 3.90%.
RATE = RateInput(value=0.0390, convention="tbill_discount", days=91, source="test")
# Config with a large enough budget that the put rows stay "available".
CFG = HedgingConfig(max_cost_pct_nav_per_year=0.10)
NVDA_QTY = 252.74  # 30,000 / 118.70, rounded to cents
QQQ_Q = 2.751 / 601.47  # trailing four synthetic QQQ dividends / spot
# Scenario B1 (QQQ -20%): the sleeve loses 27% of 45,000.
B1_SLEEVE = 30_000 * -0.34 + 15_000 * -0.13  # -12,150
# Scenario H1 (historical replay): the sleeve loses 15,375 = 20.5% of net liquidation.
H1_SLEEVE = 30_000 * -0.41 + 15_000 * -0.205  # -15,375


# ---------------------------------------------------------------------------
# Unit vectors (research method, synthetic inputs)


def test_tbill_discount_to_continuous():
    # 3.90% discount yield, 91 days: price 1 - 0.039 x 91/360 = 0.990142,
    # continuous rate -ln(0.990142) / (91/365) = 3.9738% (research 5.3 correction).
    assert continuous_rate(RATE) == pytest.approx(0.039738, abs=5e-6)
    assert continuous_rate(RateInput(value=0.05, convention="annual")) == pytest.approx(
        math.log(1.05)
    )
    assert continuous_rate(RateInput(value=0.04, convention="continuous")) == 0.04


def _quote(
    right, strike, bid, ask, oi=2000, und="QQQ", expiry=EXPIRY, last=None, mult=100.0, flags=None
):
    return OptionQuote(
        contract_symbol=f"{und}{expiry:%y%m%d}{right.value[0].upper()}{round(strike * 1000):08d}",
        underlying=und,
        expiry=expiry,
        right=right,
        strike=strike,
        bid=bid,
        ask=ask,
        open_interest=oi,
        last_trade=last or datetime(2026, 12, 11, 20, 0, tzinfo=UTC),
        multiplier=mult,
        flags=flags or [],
    )


def test_bsm_iv_vector_and_corrected_dividend_yield():
    # Synthetic vector: S 601.47, K 540, T 98/365, r 0.0398. With the
    # five-payment yield (3.363 / 601.47 = 0.00559) the mid 9.81 gives IV
    # 0.2807 and delta -0.190; with the corrected four-payment yield
    # (2.751 / 601.47 = 0.00457) the IV from the mid is 0.2810.
    q540 = _quote(P, 540, 9.74, 9.88, oi=6400)
    iv = mid_implied_vol(q540, 601.47, T, 0.0398, 3.363 / 601.47)
    assert iv == pytest.approx(0.2807, abs=3e-4)
    g = bs_greeks(P, 601.47, 540, T, iv, 0.0398, 3.363 / 601.47)
    assert g.price == pytest.approx(9.81, abs=0.01)
    assert g.delta == pytest.approx(-0.190, abs=1e-3)
    iv_corrected = mid_implied_vol(q540, 601.47, T, 0.0398, QQQ_Q)
    assert iv_corrected == pytest.approx(0.2810, abs=3e-4)


def test_contract_rounding_vectors():
    # Synthetic vector: N 57,000, P 601.47 -> k_exact 0.948, 1 contract = 105.5%.
    qqq = size_contracts(57_000, 601.47, 100, max_ratio=1.10)
    assert qqq.k_exact == pytest.approx(0.948, abs=1e-3)
    assert qqq.contracts == 1
    assert qqq.coverage == pytest.approx(1.055, abs=0.005)
    # N 88,500, P 671.85 -> 1.317 -> 1 (75.9%); 2 would be 151.8%.
    spy = size_contracts(88_500, 671.85, 100, max_ratio=1.0)
    assert spy.k_exact == pytest.approx(1.317, abs=1e-3)
    assert spy.contracts == 1
    assert spy.coverage == pytest.approx(0.759, abs=1e-3)
    assert spy.k_ceil == 2 and spy.coverage_ceil == pytest.approx(1.518, abs=1e-3)
    assert spy.ceil_blocked
    # Rounding to the nearest would exceed the cap, so it rounds down instead.
    capped = size_contracts(57_000, 601.47, 100, max_ratio=1.0)
    assert capped.contracts == 0 and capped.capped
    # A smaller fund contract: 41,200 at 148.30 -> 2.778 -> 3 contracts = 108%.
    xlk = size_contracts(41_200, 148.30, 100, max_ratio=1.10)
    assert xlk.contracts == 3 and xlk.coverage == pytest.approx(1.080, abs=1e-3)


def test_inverse_fund_formulas():
    # Research vector 5: L -3, sigma 0.30, T 0.25 -> drag factor 0.8737.
    assert inverse_fund_ratio(0.0, -3.0, 0.30, 0.25) == pytest.approx(0.8737, abs=1e-4)
    # Research vector 7 (FINRA RN 09-31): -1x on 100 -> 101 -> 100 loses 0.02%,
    # on 100 -> 110 -> 100 loses 1.82%.
    assert daily_reset_return(-1.0, [100, 101, 100]) == pytest.approx(-0.0002, abs=1e-5)
    assert daily_reset_return(-1.0, [100, 110, 100]) == pytest.approx(-0.0182, abs=1e-4)
    # Decay with a made-up index volatility of 0.221: PSQ (fee 0.95% + sigma^2)
    # on 57,000 -> about 3,325 per year; SQQQ (fee/3 + 2 sigma^2 of the hedged
    # notional) -> about 5,746 per year.
    assert 57_000 * inverse_decay_per_year(-1.0, 0.221, 0.0095) == pytest.approx(3_325, abs=5)
    sqqq = 57_000 / 3 * inverse_decay_per_year(-3.0, 0.221, 0.0094)
    assert sqqq == pytest.approx(5_746, abs=10)
    # QQQ -20%, path vol 40%, rf 3.9%, T 98/365: PSQ on 57,000 gains about
    # 12,521, so a sleeve losing 12,150 ends at about +371.
    pnl = 57_000 * (inverse_fund_ratio(-0.20, -1.0, 0.40, T, 0.039, 0.0095) - 1)
    assert -12_150 + pnl == pytest.approx(371, abs=5)


def test_overlap_ratio_upper_bound():
    # Synthetic holdings list: QQQ hedge 57,000, NVDA 7.1% of the fund, GOOG
    # not listed -> ratio 0.071, far below 0.70.
    snap = HoldingsSnapshot(
        fund_symbol="QQQ",
        as_of=date(2026, 11, 30),
        holdings=[
            Holding(name="NVIDIA", ticker="NVDA", weight=0.071),
            Holding(name="Other big", ticker="AAPL", weight=0.08),
            Holding(name="Small", ticker="ZZZZ", weight=0.02),
        ],
        coverage=0.50,
        provenance=Provenance(
            source="test", fetched_at=datetime(2026, 12, 11, tzinfo=UTC), flags=[Flag.PARTIAL]
        ),
    )
    res = etf_overlap("QQQ", 57_000, snap, {"NVDA": 30_000, "GOOG": 15_000})
    assert res.lower == pytest.approx(0.071)
    # GOOG unlisted: at most the smallest listed weight (0.02) can be added.
    assert res.upper == pytest.approx(0.091)
    assert res.verdict == "likely_not_met" and res.partial
    assert etf_overlap("QQQ", 57_000, None, {"NVDA": 1}).verdict == "not_evaluated"


def _div(sym, d, amount, estimated=False):
    return CorporateAction(
        symbol=sym, kind=CorporateActionKind.DIVIDEND, ex_date=d, amount=amount, estimated=estimated
    )


def test_dividend_window_counts_four_payments_not_five():
    # Gap 1: anchoring at the last ex-date with ">=" caught a fifth payment.
    # Synthetic QQQ dividends: the 2025-09-22 payment is outside the window.
    acts = [
        _div("QQQ", date(2025, 9, 22), 0.612),
        _div("QQQ", date(2025, 12, 22), 0.648),
        _div("QQQ", date(2026, 3, 23), 0.671),
        _div("QQQ", date(2026, 6, 22), 0.703),
        _div("QQQ", date(2026, 9, 22), 0.729),
    ]
    dy = dividend_yield("QQQ", acts, 601.47, AS_OF)
    assert dy.payments == 4 and dy.method == "trailing"
    assert dy.trailing_sum == pytest.approx(2.751)
    assert dy.q == pytest.approx(QQQ_Q)
    assert dy.next_ex_date is not None and dy.next_ex_date > AS_OF


def test_dividend_forward_rate_after_a_change():
    # Synthetic NVDA dividends: the trailing four payments 0.03, 0.12, 0.12,
    # 0.12 sum to 0.39 (the 2025-12-04 payment is outside the window); the
    # raise inside the window switches to the forward rate (last payment x
    # payments in the window) = 0.48.
    nvda = [
        _div("NVDA", date(2025, 12, 4), 0.03),
        _div("NVDA", date(2026, 3, 11), 0.03),
        _div("NVDA", date(2026, 6, 4), 0.12),
        _div("NVDA", date(2026, 9, 10), 0.12),
        _div("NVDA", date(2026, 12, 2), 0.12),
    ]
    dy = dividend_yield("NVDA", nvda, 118.70, AS_OF)
    assert dy.trailing_sum == pytest.approx(0.39) and dy.payments == 4
    assert dy.method == "forward" and dy.annual_amount == pytest.approx(0.48)
    raised = [
        _div("X", date(2026, 3, 1), 0.01),
        _div("X", date(2026, 6, 1), 0.01),
        _div("X", date(2026, 9, 1), 0.01),
        _div("X", date(2026, 12, 1), 0.25),
    ]
    fwd = dividend_yield("X", raised, 100.0, AS_OF)
    assert fwd.method == "forward" and fwd.annual_amount == pytest.approx(1.00)
    assert fwd.q == pytest.approx(0.01)
    assert dividend_yield("X", None, 100.0, AS_OF).method == "not_supplied"
    assert dividend_yield("X", [], 100.0, AS_OF).q == 0.0


def test_lowest_qualified_benchmark_with_the_corrections():
    # NVDA at 118.70, 98 days, K 130 (> 50): the second-highest strike below the
    # price is 110; (D)(iv) floor is 118.70 - 10 = 108.70, so LQB = 110.
    strikes = [100, 105, 110, 115, 120, 125, 130]
    assert lowest_qualified_benchmark(strikes, 118.70, 98, 130) == 110
    # Sparse strikes: the (D)(iv) floor price - 10 wins.
    assert lowest_qualified_benchmark([90, 95], 118.70, 98, 130) == pytest.approx(108.70)
    # Price <= 25: never below 85% of the price; 30 days -> highest strike below.
    assert lowest_qualified_benchmark([15, 17.5], 20.0, 30, 22.5) == 17.5
    assert lowest_qualified_benchmark([10, 12], 20.0, 30, 22.5) == pytest.approx(17.0)


def test_liquidity_filter():
    ok = _quote(P, 540, 9.74, 9.88, oi=6400)
    assert check_quote(ok, 1, AS_OF).passes
    # XLK 135P 1.80/2.12: 16.3% spread fails.
    xlk = _quote(P, 135, 1.80, 2.12, oi=3100, und="XLK")
    assert check_quote(xlk, 1, AS_OF).reasons == ["wide_spread"]
    # XLF 48P 0.70/0.85: mid below 1.00 and spread 0.15 > 0.10 (gap 3).
    assert "wide_spread" in check_quote(_quote(P, 48, 0.70, 0.85, oi=98_000), 1, AS_OF).reasons
    # Open interest must be at least max(500, 10 x contracts).
    assert "low_open_interest" in check_quote(_quote(P, 540, 9.74, 9.88, oi=600), 70, AS_OF).reasons
    stale = _quote(P, 540, 9.74, 9.88, last=datetime(2026, 12, 2, 20, tzinfo=UTC))
    assert "stale_trade" in check_quote(stale, 1, AS_OF).reasons
    assert (
        "non_standard_contract"
        in check_quote(_quote(P, 540, 9.74, 9.88, mult=110.0), 1, AS_OF).reasons
    )
    assert check_quote(_quote(P, 540, 0.0, 9.88), 1, AS_OF).reasons[0] == "no_bid"
    flagged = _quote(P, 540, 9.74, 9.88, flags=[Flag.UNRELIABLE])
    assert "provider_unreliable" in check_quote(flagged, 1, AS_OF).reasons


def test_calendar_helpers():
    assert is_standard_monthly(date(2027, 3, 19))
    assert not is_standard_monthly(date(2027, 3, 26))
    # Good Friday 2027-03-26 is not the third Friday; a holiday on the third
    # Friday moves the monthly to the Thursday.
    assert is_standard_monthly(date(2027, 3, 18), holidays=[date(2027, 3, 19)])
    assert sessions_between(date(2026, 12, 11), date(2026, 12, 14)) == 1
    assert sessions_between(date(2026, 12, 11), date(2026, 12, 11)) == 0
    assert sessions_between(date(2026, 12, 23), date(2026, 12, 28), [date(2026, 12, 25)]) == 2


def test_wording_rule():
    assert wording_violations("Buy 1 QQQ put before Friday.")
    assert wording_violations("You should hedge now")
    assert wording_violations("Semis will fall.")
    assert not wording_violations(
        "One way to reduce this exposure would be a put on QQQ. The table compares it."
    )


def test_scenarios_from_report():
    def pos(sym, r):
        return PositionScenarioResult(
            key=sym,
            symbol=sym,
            asset_class=AssetClass.STOCK,
            exposure=1.0,
            weight=0.1,
            underlying_return=r,
            status="observed",
            pnl=0.0,
            pnl_pct=0.0,
        )

    def res(rid, mode, refused=False):
        return ScenarioResult(
            id=rid,
            kind="hypothetical",
            mode=mode,
            title=rid,
            factor_moves=[
                FactorMove(factor="SPY", label="SPY", move=-0.2, source="shocked"),
                FactorMove(factor="IEF", label="IEF", move=None, source="unavailable"),
            ],
            vol_multiplier=1.5,
            pnl=None if refused else -1.0,
            pnl_pct=None,
            unevaluated_share=0,
            refused=refused,
            positions=[pos("NVDA", -0.35), pos("GLD", None)],
            notes=[],
        )

    rep = ScenarioReport(
        as_of=AS_OF,
        net_liquidation=NAV,
        factor_model_window_start=None,
        factor_model_window_end=None,
        covariance_window_start=None,
        covariance_window_end=None,
        results=[res("spx", "consistent"), res("spx", "isolated"), res("bad", "consistent", True)],
        notes=[],
    )
    out = scenarios_from_report(rep)
    assert [s.id for s in out] == ["spx:consistent"]
    assert out[0].moves == {"SPY": -0.2, "NVDA": -0.35}


# ---------------------------------------------------------------------------
# Synthetic book for the pipeline


def _returns(n=600, seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=pd.Timestamp(AS_OF), periods=n)
    mkt = rng.normal(0, 0.011, n)
    tech = rng.normal(0, 0.008, n)
    qqq = 1.1 * mkt + 0.8 * tech + rng.normal(0, 0.002, n)
    data = {
        "SPY": mkt,
        "QQQ": qqq,
        "QQQM": qqq + rng.normal(0, 0.0003, n),
        "SMH": 1.2 * qqq + rng.normal(0, 0.012, n),
        "SOXX": 0.5 * qqq + rng.normal(0, 0.02, n),
        "NVDA": 1.6 * qqq + rng.normal(0, 0.022, n),
        "GOOG": 1.0 * qqq + rng.normal(0, 0.012, n),
        "IBKR": 1.0 * mkt + rng.normal(0, 0.02, n),
        "GLD": rng.normal(0, 0.012, n),
        "SGOV": 0.00017 + rng.normal(0, 0.00005, n),
        "PSQ": -qqq + rng.normal(0, 0.0005, n),
    }
    return pd.DataFrame(data, index=idx)


def _snapshot(nvda_qty=NVDA_QTY, extra=(), as_of=AS_OF, nav=NAV):
    def stock(sym, qty, asset=AssetClass.STOCK):
        px = SPOT[sym]
        return Position(
            instrument=Instrument(symbol=sym, asset_class=asset),
            quantity=qty,
            mark_price=px,
            market_value=qty * px,
            market_value_base=qty * px,
        )

    positions = [
        stock("NVDA", nvda_qty),
        stock("GOOG", 15_000 / SPOT["GOOG"]),
        stock("IBKR", 10_000 / SPOT["IBKR"]),
        stock("GLD", 10_000 / SPOT["GLD"], AssetClass.ETF),
        stock("SGOV", 10_000 / SPOT["SGOV"], AssetClass.ETF),
        *extra,
    ]
    lots = [
        Lot(
            instrument_key="NVDA",
            open_datetime=datetime(2026, 6, 1),
            quantity=nvda_qty,
            cost_basis_price=100.0,
            cost_basis_money=100.0 * nvda_qty,
        ),
        Lot(
            instrument_key="GOOG",
            open_datetime=datetime(2024, 1, 2),
            quantity=62.87,
            cost_basis_price=140.0,
            cost_basis_money=140.0 * 62.87,
        ),
    ]
    return PortfolioSnapshot(
        account_id="U1",
        as_of=as_of,
        source="test",
        positions=positions,
        lots=lots,
        summary=AccountSummary(net_liquidation=nav, cash=0.0),
    )


def _prov(as_of=AS_OF):
    return Provenance(source="test", fetched_at=datetime(2026, 12, 11, 22, tzinfo=UTC), as_of=as_of)


def _chains(qqq_bid_zero=False, qqq_as_of=AS_OF):
    # Synthetic quotes: Black-Scholes-Merton prices (r 3.97%, q from the
    # synthetic dividends) at chosen volatilities, bid/ask rounded to cents.
    zero = 0.0 if qqq_bid_zero else None
    qqq_puts = [  # vols 0.335 .. 0.277 from the lowest strike up
        (475, 3.25, 3.29),
        (480, 3.51, 3.56),
        (485, 3.79, 3.84),
        (535, 8.97, 9.09),
        (540, 9.74, 9.88),
        (545, 10.58, 10.72),
    ]
    qqq = OptionChain(
        underlying="QQQ",
        underlying_price=601.47,
        expiry=EXPIRY,
        provenance=_prov(qqq_as_of),
        quotes=[
            _quote(
                P,
                k,
                zero if zero is not None else b,
                a,
                oi=6400 if k == 540 else 18_900 if k == 480 else 2000,
            )
            for k, b, a in qqq_puts
        ],
    )
    # A weekly expiry at 105 days and an early one outside the tenor window.
    weekly = OptionChain(
        underlying="QQQ",
        underlying_price=601.47,
        expiry=date(2027, 3, 26),
        provenance=_prov(),
        quotes=[_quote(P, 540, 1.0, 50.0, expiry=date(2027, 3, 26))],
    )
    early = OptionChain(
        underlying="QQQ",
        underlying_price=601.47,
        expiry=date(2027, 1, 15),
        provenance=_prov(),
        quotes=[_quote(P, 540, 1.0, 50.0, expiry=date(2027, 1, 15))],
    )
    # QQQM: thin, 22% spread, OI 150 -> fails the filter.
    qqqm = OptionChain(
        underlying="QQQM",
        underlying_price=246.30,
        expiry=EXPIRY,
        provenance=_prov(),
        quotes=[_quote(P, k, 4.4, 5.5, oi=150, und="QQQM") for k in (215, 220, 225)],
    )
    nvda_quotes = [  # put vols 0.52 .. 0.48, call vols 0.46 .. 0.51
        _quote(P, 100, 4.30, 4.40, und="NVDA", oi=4000),
        _quote(P, 105, 5.51, 5.64, und="NVDA", oi=14_200),
        _quote(P, 110, 6.96, 7.13, und="NVDA", oi=4000),
        _quote(C, 110, 16.15, 16.54, und="NVDA", oi=3000),
        _quote(C, 115, 13.53, 13.86, und="NVDA", oi=3000),
        _quote(C, 120, 11.28, 11.56, und="NVDA", oi=4000),
        _quote(C, 125, 9.49, 9.72, und="NVDA", oi=4000),
        _quote(C, 130, 8.00, 8.19, und="NVDA", oi=11_800),
        _quote(C, 135, 6.75, 6.92, und="NVDA", oi=4000),
        _quote(C, 140, 5.73, 5.86, und="NVDA", oi=4000),
    ]
    nvda = OptionChain(
        underlying="NVDA",
        underlying_price=118.70,
        expiry=EXPIRY,
        provenance=_prov(),
        quotes=nvda_quotes,
    )
    return [qqq, weekly, early, qqqm, nvda]


DIVIDENDS = {  # synthetic
    "QQQ": [
        _div("QQQ", date(2025, 9, 22), 0.612),
        _div("QQQ", date(2025, 12, 22), 0.648),
        _div("QQQ", date(2026, 3, 23), 0.671),
        _div("QQQ", date(2026, 6, 22), 0.703),
        _div("QQQ", date(2026, 9, 22), 0.729),
    ],
    "NVDA": [
        _div("NVDA", date(2026, 3, 11), 0.03),
        _div("NVDA", date(2026, 6, 4), 0.12),
        _div("NVDA", date(2026, 9, 10), 0.12),
        _div("NVDA", date(2026, 12, 2), 0.12),
    ],
}

# Made-up scenario moves. B1: NVDA -34%, GOOG -13% -> the sleeve moves -27%.
SCENARIOS = [
    HedgeScenario(
        id="H1",
        title="Worst 63-day window",
        kind="historical",
        moves={"QQQ": -0.112, "NVDA": -0.41, "GOOG": -0.205},
        path_vol={"QQQ": 0.30},
        start=date(2026, 9, 10),
        end=date(2026, 12, 10),
        weighting="buy_and_hold",
    ),
    HedgeScenario(
        id="B1",
        title="QQQ -20%",
        moves={"QQQ": -0.20, "NVDA": -0.34, "GOOG": -0.13},
        path_vol={"QQQ": 0.40},
    ),
    HedgeScenario(
        id="B2", title="Flat", moves={"QQQ": 0.0, "NVDA": 0.0, "GOOG": 0.0}, path_vol={"QQQ": 0.25}
    ),
    HedgeScenario(id="B3", title="QQQ +12%", moves={"QQQ": 0.12}, path_vol={"QQQ": 0.20}),
]


def _report(**kw):
    args = dict(
        spot=SPOT,
        config=CFG,
        weights=WEIGHTS,
        chains=_chains(),
        scenarios=SCENARIOS,
        risk_free=RATE,
        dividends=DIVIDENDS,
        universe=UNIVERSE,
    )
    args.update(kw)
    snapshot = args.pop("snapshot", None) or _snapshot()
    returns = args.pop("returns", None)
    returns = _returns() if returns is None else returns
    return build_hedge_report(snapshot, returns, AS_OF, **args)


@pytest.fixture(scope="module")
def report():
    return _report()


def _sug(report, target_id):
    return next(s for s in report.suggestions if s.target.id == target_id)


def _alt(sug, kind):
    return next(a for a in sug.alternatives if a.kind == kind)


def _cell(alt, sid):
    return next(c for c in alt.scenarios if c.scenario_id == sid)


# ---------------------------------------------------------------------------
# Pipeline: qualification


def test_report_is_json_safe(report):
    dumped = report.model_dump(mode="json")
    json.dumps(dumped, allow_nan=False)


def test_qualification_and_ordering(report):
    by_id = {a.target.id: a for a in report.targets}
    nvda = by_id["single:NVDA"]
    t1 = next(t for t in nvda.triggers if t.id == "T1")
    assert t1.fired and t1.value == pytest.approx(0.40)
    goog = by_id["single:GOOG"]
    assert next(t for t in goog.triggers if t.id == "T1").fired  # exactly at 20%
    sleeve = by_id["group:GOOG+NVDA"]
    assert sleeve.target.kind == "factor_group" and sleeve.target.source in (
        "factor:QQQ",
        "factor:QQQM",
    )
    t2 = next(t for t in sleeve.triggers if t.id == "T2")
    assert t2.fired and t2.value == pytest.approx(0.60)
    # T4: the H1 replay loses 15,375 = 20.5% of net liquidation (threshold 10%).
    t4 = next(t for t in sleeve.triggers if t.id == "T4")
    assert t4.fired and t4.scenario_id == "H1" and t4.value == pytest.approx(0.205)
    assert t4.value == pytest.approx(-H1_SLEEVE / NAV)
    assert t4.detail == "Worst 63-day window"  # the caller's title, shown to the user
    assert sleeve.severity == pytest.approx(
        max(0.60 / 0.35, (sleeve.target.risk_share or 0) / 0.50, 0.205 / 0.10)
    )
    # NVDA (severity 2.0) and GOOG sit inside the higher-ranked sleeve (2.05).
    assert nvda.severity == pytest.approx(2.0)
    assert not goog.shown and "NVDA + GOOG" in (goog.reason or "")
    assert not nvda.shown and nvda.qualified
    # IBKR has no move in the scenarios: T4 is not evaluated, not "zero".
    ibkr_t4 = next(t for t in by_id["single:IBKR"].triggers if t.id == "T4")
    assert not ibkr_t4.evaluated and ibkr_t4.value is None
    assert not by_id["single:IBKR"].qualified
    # Portfolio beta to SPY (about 1.06 by construction) stays below 1.3.
    port = by_id["portfolio"]
    assert not port.triggers[0].fired
    assert report.portfolio.beta == pytest.approx(
        0.4 * 1.76 + 0.2 * 1.1 + (0.4 / 3) * 1.0, abs=0.12
    )
    shown = [s.target.id for s in report.suggestions]
    assert shown == ["group:GOOG+NVDA"]
    # Without scenarios (no T4) NVDA ranks first and both are shown.
    no_t4 = _report(scenarios=[])
    assert [s.target.id for s in no_t4.suggestions] == ["single:NVDA", "group:GOOG+NVDA"]
    risk_shares = report.portfolio.risk_shares
    assert sum(v for v in risk_shares.values() if v is not None) == pytest.approx(1.0)


def test_instrument_selection_and_metrics(report):
    sug = _sug(report, "group:GOOG+NVDA")
    inst = sug.instrument
    assert inst.symbol == "QQQ"
    # Hand check of beta, R^2, TE and HE_oos from the same windows.
    r = _returns()
    sleeve = (30_000 * r["NVDA"] + 15_000 * r["GOOG"]) / 45_000
    test, train = slice(-252, None), slice(-504, -252)
    y, x = sleeve.iloc[test].to_numpy(), r["QQQ"].iloc[test].to_numpy()
    beta = np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1)
    assert inst.beta == pytest.approx(beta, rel=1e-9)
    assert inst.r_squared == pytest.approx(np.corrcoef(y, x)[0, 1] ** 2, rel=1e-9)
    assert inst.te_ann == pytest.approx(np.std(y - beta * x, ddof=1) * math.sqrt(252), rel=1e-9)
    yt, xt = sleeve.iloc[train].to_numpy(), r["QQQ"].iloc[train].to_numpy()
    b_train = np.cov(yt, xt, ddof=1)[0, 1] / np.var(xt, ddof=1)
    he = 1 - np.var(y - b_train * x, ddof=1) / np.var(y, ddof=1)
    assert inst.he_oos == pytest.approx(he, rel=1e-9)
    assert inst.beta_prev == pytest.approx(b_train, rel=1e-9)
    # Band over the 98 days to the selected expiry.
    assert sug.expiry == EXPIRY and sug.horizon_days == 98
    assert inst.basis_band_1sigma == pytest.approx(inst.te_ann * math.sqrt(98 / 365) * 45_000)
    # QQQM has the same exposure but its puts fail the liquidity filter.
    qqqm = next(m for m in sug.candidates if m.symbol == "QQQM")
    assert qqqm.passes_effectiveness and qqqm.liquid_put_at_target is False
    assert [m.symbol for m in sug.runners_up][0] in ("QQQM", "SPY", "SMH")
    assert sug.factor_r2 == pytest.approx(inst.r_squared)
    assert sug.idio_share == pytest.approx(1 - inst.r_squared)
    # SOXX fails gate G3's threshold (weak link to the sleeve by construction).
    soxx = next(m for m in sug.candidates if m.symbol == "SOXX")
    assert not soxx.passes_effectiveness


def test_sizing(report):
    sug = _sug(report, "group:GOOG+NVDA")
    sz = sug.sizing
    assert sz.instrument == "QQQ"
    assert sz.hedge_notional == pytest.approx(sug.instrument.beta * 45_000)
    # Beta 1.2670 from the synthetic returns: 57,017 to hedge, 94 shares.
    assert sz.hedge_notional == pytest.approx(57_017, abs=1)
    assert sz.shares == math.floor(sz.hedge_notional / 601.47) == 94
    assert sz.contracts.contracts == 1
    assert sz.contracts.coverage == pytest.approx(60_147 / sz.hedge_notional)
    assert sz.contracts.coverage == pytest.approx(1.0549, abs=1e-4)
    assert report.params.max_hedge_ratio is None  # cap = 1 + sizing_tolerance = 1.25
    assert sz.contracts.coverage <= 1.25


# ---------------------------------------------------------------------------
# Pipeline: the alternatives table (research Table A layout, synthetic quotes)


def test_put_row(report):
    sug = _sug(report, "group:GOOG+NVDA")
    put = _alt(sug, "put")
    assert put.status == "available"
    leg = put.legs[0]
    # 0.9 x 601.47 = 541.32 -> the nearest listed strike is 540.
    assert (leg.strike, leg.expiry, leg.side, leg.price_side) == (540, EXPIRY, "long", "ask")
    assert put.cost_today == pytest.approx(988.0)
    assert put.carry_per_year == pytest.approx(988 / T)  # 3,680 per year
    assert put.max_loss_hedge_leg == pytest.approx(988.0)
    assert put.breakeven_price == pytest.approx(540 - 9.88)
    assert put.half_spread_cost == pytest.approx((9.88 - 9.74) / 2 * 100)
    # IV from the mid 9.81 with r = 3.974% and the corrected QQQ yield: 0.2810;
    # risk-neutral probability of finishing in the money N(-d2) = 0.232.
    assert leg.iv_mid == pytest.approx(0.2810, abs=5e-4)
    assert put.rn_prob_itm == pytest.approx(0.232, abs=0.003)
    assert put.protection.upper_price == 540
    assert put.protection.target_move_from == pytest.approx(
        sug.instrument.beta * (540 / 601.47 - 1)
    )
    # B1: QQQ_T = 481.176; put pays 5,882.4; sleeve -12,150 -> -7,255.6.
    b1 = _cell(put, "B1")
    assert b1.unhedged_pnl == pytest.approx(B1_SLEEVE)
    assert b1.hedge_pnl == pytest.approx(100 * (540 - 601.47 * 0.8) - 988)
    assert b1.total_pnl == pytest.approx(-7_255.6, abs=0.01)
    # H1: QQQ_T = 534.105, the put pays only 589 while the sleeve loses 15,375 (basis risk).
    h1 = _cell(put, "H1")
    assert h1.unhedged_pnl == pytest.approx(H1_SLEEVE)
    assert h1.total_pnl == pytest.approx(-15_773.54, abs=0.01)
    assert _cell(put, "B2").total_pnl == pytest.approx(-988)
    assert put.claim.predictions.scenario_pnl["B1"] == pytest.approx(b1.total_pnl)


def test_put_spread_trim_and_beta_mapping(report):
    sug = _sug(report, "group:GOOG+NVDA")
    spread = _alt(sug, "put_spread")
    # 0.8 x 601.47 = 481.18 -> 480; debit 100 x (9.88 - 3.51).
    assert [leg.strike for leg in spread.legs] == [540, 480]
    assert [leg.side for leg in spread.legs] == ["long", "short"]
    assert spread.cost_today == pytest.approx(637.0)
    assert spread.facts["max_payout"] == pytest.approx(6_000.0)
    assert spread.protection.lower_price == 480
    # B1 ends above 480, so the spread pays as much as the put.
    assert _cell(spread, "B1").total_pnl == pytest.approx(-6_904.6, abs=0.01)
    trim = _alt(sug, "trim")
    # A third of the shares held, rounded down: NVDA 252.74 / 3 -> 84, GOOG
    # 62.867 / 3 -> 20; freed 84 x 118.70 + 20 x 238.60 = 14,742.80.
    assert [(leg.symbol, leg.quantity) for leg in trim.legs] == [("NVDA", 84), ("GOOG", 20)]
    assert trim.capital_freed == pytest.approx(14_742.80)
    # B1: -12,150 unhedged + 84 x 118.70 x 0.34 + 20 x 238.60 x 0.13 = -8,139.57.
    assert _cell(trim, "B1").total_pnl == pytest.approx(-8_139.572)
    # B3 gives only QQQ +12%: the members are beta-mapped onto QQQ.
    r = _returns()
    window = r[["NVDA", "GOOG", "QQQ"]].dropna().iloc[-252:]
    b = {
        s: np.cov(window[s], window["QQQ"], ddof=1)[0, 1] / np.var(window["QQQ"], ddof=1)
        for s in ("NVDA", "GOOG")
    }
    b3 = _cell(_alt(sug, "unhedged"), "B3")
    assert sorted(b3.mapped) == ["GOOG", "NVDA"]
    assert b3.unhedged_pnl == pytest.approx((30_000 * b["NVDA"] + 15_000 * b["GOOG"]) * 0.12)


def test_own_name_collar_and_covered_call(report):
    sug = _sug(report, "group:GOOG+NVDA")
    collar = _alt(sug, "collar")
    assert collar.status == "available"
    put_leg, call_leg = collar.legs
    # Put nearest 0.9 x 118.70 = 106.83 -> 105; call nearest 1.1 x 118.70 = 130.57 -> 130.
    assert (put_leg.strike, put_leg.side, call_leg.strike, call_leg.side) == (
        105,
        "long",
        130,
        "short",
    )
    assert put_leg.quantity == 2 and call_leg.quantity == 2  # 200 of 252.74 shares
    assert collar.cost_today == pytest.approx(-472.0)  # net credit 200 x (8.00 - 5.64)
    assert collar.max_loss_hedge_leg == pytest.approx(2_268.0)  # 200 x (118.70 - 105) - 472
    # B1: NVDA_T = 118.70 x 0.66 = 78.342; the puts pay 200 x 26.658 = 5,331.6.
    b1 = _cell(collar, "B1")
    assert b1.total_pnl == pytest.approx(-6_346.4, abs=0.01)
    assert _cell(collar, "B2").total_pnl == pytest.approx(472.0)
    assert any("52.7" in n for n in collar.notes)  # shares left uncovered
    ids = {f.id for f in collar.tax_flags}
    assert {
        "tax.straddle_same_stock",
        "tax.collar_is_straddle",
        "tax.collar_band_narrow",
        "tax.qcc",
        "tax.put_as_short_sale",
        "tax.holding_period_suspended",
        "tax.qualified_dividend_days",
    } <= ids
    qcc = next(f for f in collar.tax_flags if f.id == "tax.qcc")
    # Call strikes below 118.70 are 110 and 115: the second highest is 110,
    # above the floor 118.70 - 10 = 108.70.
    assert qcc.detail["lowest_qualified_benchmark"] == 110
    assert qcc.detail["qualified"] is True
    covered = _alt(sug, "covered_call")
    assert covered.cost_today == pytest.approx(-1_600.0)  # 200 x 8.00
    assert covered.max_loss_hedge_leg is None and "no_floor" in covered.flags
    assert "early_assignment_risk" not in covered.flags  # extrinsic 8.00 > dividend 0.12
    assert _cell(covered, "B1").total_pnl == pytest.approx(-10_550.0)
    for alt in (collar, covered):
        assert all(f.message.endswith("tax professional.") for f in alt.tax_flags)


def test_inverse_fund_is_a_comparison_row(report):
    sug = _sug(report, "group:GOOG+NVDA")
    rows = [a for a in sug.alternatives if a.kind == "inverse_fund"]
    assert {a.instrument for a in rows} == {"PSQ", "SQQQ"}
    for a in rows:
        assert a.status == "comparison_only" and "finra_rn_09_31" in a.flags
        assert "09-31" in a.reason
    psq = next(a for a in rows if a.instrument == "PSQ")
    n_h = sug.sizing.hedge_notional
    rf = continuous_rate(RATE)
    expected = n_h * (inverse_fund_ratio(-0.20, -1.0, 0.40, T, rf, 0.0095) - 1)
    b1 = _cell(psq, "B1")
    assert b1.hedge_pnl == pytest.approx(expected)
    assert b1.total_after_cash_cost == pytest.approx(b1.total_pnl - rf * n_h * T)
    # PSQ returns are supplied, so it is tested against the sleeve (negative beta).
    assert psq.he_oos_vs_target is not None and psq.he_oos_vs_target > 0.3
    sqqq = next(a for a in rows if a.instrument == "SQQQ")
    assert sqqq.capital_needed == pytest.approx(n_h / 3)
    assert any("not verified" in n or "SQQQ" in n for n in sqqq.notes)


def test_short_etf_only_when_allowed(report):
    sug = _sug(report, "group:GOOG+NVDA")
    short = _alt(sug, "short_etf")
    assert short.status == "excluded" and short.reason_code == "short_not_allowed"
    allowed = _report(config=HedgingConfig(max_cost_pct_nav_per_year=0.10, allow_short_etf=True))
    sug2 = _sug(allowed, "group:GOOG+NVDA")
    short = _alt(sug2, "short_etf")
    assert short.status == "available" and short.max_loss_unlimited
    n = sug2.sizing.shares
    assert n == 94
    value = n * 601.47
    q = QQQ_Q  # corrected trailing yield (four payments)
    assert short.carry_per_year == pytest.approx(value * (q + 0.003))
    assert short.cost_over_horizon == pytest.approx(value * (q + 0.003) * T)
    assert short.capital_needed == pytest.approx(0.5 * value)
    assert short.maintenance_margin == pytest.approx(max(5 * n, 0.3 * value))
    b1 = _cell(short, "B1")
    assert b1.total_pnl == pytest.approx(B1_SLEEVE + value * 0.20 - value * (q + 0.003) * T)
    # 94 shares at 601.47 carry about 115 over 98 days (q 0.457% + borrow 0.30%).
    assert short.cost_over_horizon == pytest.approx(114.97, abs=0.01)


def test_claims_and_verification(report):
    sug = _sug(report, "group:GOOG+NVDA")
    put = _alt(sug, "put")
    claim = put.claim
    assert claim.condition.symbol == "QQQ"
    # Trigger 0.9 x 601.47 = 541.32.
    assert claim.condition.trigger_price == pytest.approx(541.32)
    spec = claim.verification
    assert spec.metric is Metric.PRICE_LEVEL and spec.comparator is Comparator.LE
    assert spec.subject == "QQQ" and spec.threshold == pytest.approx(541.32)
    assert spec.horizon_days == 98 and spec.start_date == AS_OF
    assert claim.horizon_end == EXPIRY
    assert claim.checkpoints == [date(2027, 1, 10), date(2027, 3, 11), EXPIRY]
    assert claim.frozen.legs[0].unit_price == 9.88
    assert claim.frozen.target["NVDA"].value == pytest.approx(30_000)
    assert claim.predictions.cost_if_no_condition == pytest.approx(988)
    # At the trigger (541.32) the 540 put is out of the money: offset = cost only.
    assert claim.predictions.offset_at_trigger < 0
    # Every priced row, the baseline included, has its own claim.
    priced = [a for a in sug.alternatives if a.status in ("available", "comparison_only")]
    assert all(a.claim is not None for a in priced)
    assert _alt(sug, "unhedged").claim.predictions.scenario_pnl["H1"] == pytest.approx(-15_375)


def test_single_name_rounding_fallback_refuses_thin_quotes():
    # NVDA alone: one QQQ contract would be about 150% of the hedge (60,147
    # against 1.336 x 30,000 = 40,086), above the cap, so it rounds to zero;
    # QQQM fits on size (2 contracts = 123%) but its puts are not liquid.
    sug = _sug(_report(scenarios=[]), "single:NVDA")
    assert sug.instrument.symbol == "QQQ"
    put = _alt(sug, "put")
    assert put.status == "not_evaluated" and put.reason_code == "zero_contracts"
    assert put.cost_today is None and put.claim is None
    assert "one QQQ option contract covers 100 shares worth $60,147" in put.reason
    assert "more than 125% of the computed hedge" in put.reason
    # The own-name rows are priced, so the fund rows keep their own reason.
    assert sug.options_note is None
    # The cap defaults to 1 + sizing_tolerance.
    assert sug.sizing.contracts.capped and sug.sizing.contracts.contracts == 0


# ---------------------------------------------------------------------------
# Refusals and gates


def test_disabled_returns_nothing():
    rep = _report(config=HedgingConfig(enabled=False))
    assert not rep.enabled and rep.suggestions == [] and rep.targets == []
    assert rep.notes[0].code == "disabled"


def test_options_off_excludes_option_rows():
    rep = _report(config=HedgingConfig(max_cost_pct_nav_per_year=0.10, allow_options=False))
    sug = _sug(rep, "group:GOOG+NVDA")
    for kind in ("put", "put_spread", "collar", "covered_call"):
        alt = _alt(sug, kind)
        assert alt.status == "excluded" and alt.reason_code == "options_not_allowed"


def test_over_budget_with_default_config():
    rep = _report(config=HedgingConfig())  # budget 2% of 75,000 = 1,500 per year
    put = _alt(_sug(rep, "group:GOOG+NVDA"), "put")
    assert put.status == "over_budget" and put.carry_per_year > 1_500
    assert put.carry_pct_nav == pytest.approx(put.carry_per_year / NAV)


def test_unreliable_quotes_are_not_quoted():
    rep = _report(chains=_chains(qqq_bid_zero=True))
    sug = _sug(rep, "group:GOOG+NVDA")
    qqq = next(m for m in sug.candidates if m.symbol == "QQQ")
    assert qqq.liquid_put_at_target is False
    put = _alt(sug, "put")
    assert put.status == "refused" and put.reason_code == "quote_unreliable"
    assert put.reason.startswith("Not quoted:") and put.cost_today is None
    assert put.claim is None and put.scenarios == []


def test_stale_chain_is_not_priced():
    rep = _report(chains=_chains(qqq_as_of=date(2026, 12, 2)))
    put = _alt(_sug(rep, "group:GOOG+NVDA"), "put")
    assert put.status == "not_evaluated" and "2026-12-02" in put.reason


def test_no_naked_calls_when_shares_are_already_covered():
    short_calls = Position(
        instrument=Instrument(
            symbol="NVDA 270319C00140000",
            asset_class=AssetClass.OPTION,
            underlying_symbol="NVDA",
            multiplier=100,
            expiry=EXPIRY,
            strike=140,
            right=C,
        ),
        quantity=-2,
        mark_price=5.8,
        market_value=-1160,
        market_value_base=-1160,
    )
    rep = _report(snapshot=_snapshot(extra=[short_calls]))
    sug = _sug(rep, "group:GOOG+NVDA")
    for kind in ("collar", "covered_call"):
        alt = _alt(sug, kind)
        assert alt.status == "excluded" and alt.reason_code == "lot_too_small"


def test_refusal_check_catches_a_naked_leg(report):
    from portfolio_reviewer.analytics import hedging as h

    sug = _sug(report, "group:GOOG+NVDA")
    covered = _alt(sug, "covered_call").model_copy(deep=True)
    covered.legs[0].quantity = 5  # 500 shares; only 252 are held
    ctx = h._Ctx(
        snapshot=_snapshot(),
        returns=_returns(),
        as_of=AS_OF,
        config=CFG,
        params=HedgeParams(),
        lang="en",
        nav=NAV,
        weights=WEIGHTS,
        values={},
        spot=SPOT,
        adv={},
        chains={},
        scenarios=[],
        rf=None,
        dividends={},
        holdings={},
        universe=UNIVERSE,
        inverse_funds=[],
        tags={},
        tax_profile="us_taxable",
        cash_like=set(),
        shares_held={"NVDA": NVDA_QTY},
    )
    b = _Built(
        alt=covered,
        payoff=_Payoff(needs=(), fn=lambda m, s: 0.0),
        underlier="NVDA",
        underlier_price=SPOT["NVDA"],
    )
    _enforce_refusals(b, None, ctx)
    assert b.alt.status == "refused" and b.alt.reason_code == "naked" and b.payoff is None
    # A short put without a long put above it is refused as well.
    spread = _alt(sug, "put_spread").model_copy(deep=True)
    spread.legs = [spread.legs[1]]
    b2 = _Built(alt=spread, payoff=None, underlier="QQQ", underlier_price=SPOT["QQQ"])
    _enforce_refusals(b2, None, ctx)
    assert b2.alt.reason_code == "naked"
    # Above the cap.
    put = _alt(sug, "put").model_copy(deep=True)
    b3 = _Built(alt=put, payoff=None, underlier="QQQ", underlier_price=SPOT["QQQ"])
    _enforce_refusals(b3, (put.hedge_notional or 0) / 2, ctx)
    assert b3.alt.reason_code == "over_cap"


def test_leveraged_funds_are_never_the_instrument():
    universe = [*UNIVERSE, CandidateInstrument(symbol="PSQ", leveraged_or_inverse=True)]
    rep = _report(universe=universe)
    sug = _sug(rep, "group:GOOG+NVDA")
    assert "PSQ" not in {m.symbol for m in sug.candidates}
    assert sug.instrument.symbol == "QQQ"


def test_no_effective_instrument_leaves_trim_and_own_name_options():
    universe = [CandidateInstrument(symbol="SOXX", exposure_tags=["semiconductors"])]
    sleeve = SleeveDefinition(id="tech", label="Tech sleeve", members=["nvda", "GOOG"])
    rep = _report(universe=universe, sleeves=[sleeve])
    sug = _sug(rep, "group:GOOG+NVDA")
    assert sug.target.kind == "sleeve" and sug.target.label == "Tech sleeve"
    assert sug.instrument is None and sug.sizing is None
    g3 = next(
        g for a in rep.targets if a.target.id == sug.target.id for g in a.gates if g.id == "G3"
    )
    assert not g3.passed
    assert _alt(sug, "trim").status == "available"
    assert _alt(sug, "collar").status == "available"
    for kind in ("short_etf", "put", "put_spread"):
        assert _alt(sug, kind).reason_code == "no_instrument"
    assert not any(a.kind == "inverse_fund" for a in sug.alternatives)
    f = hedge_findings(rep, "run1", datetime(2026, 12, 12, tzinfo=UTC))
    body = next(x.body for x in f if x.dedupe_key == "hedge:group:GOOG+NVDA")
    assert "No liquid fund tracks this exposure well" in body


def test_stale_snapshot_and_short_history():
    rep = _report(snapshot=_snapshot(as_of=date(2026, 12, 8)))
    assert rep.suggestions == [] and rep.notes[-1].code == "snapshot_stale"
    short = _report(returns=_returns(n=200))
    assert short.suggestions == []
    assert any(n.code == "target_short_history" for n in short.not_evaluated)
    # Returns that end three weeks before as_of fail G2 as stale.
    stale = _report(returns=_returns().iloc[:-15])
    assert stale.suggestions == []
    assert any(n.code == "target_stale_returns" for n in stale.not_evaluated)


def test_materiality_gate():
    small = {k: v for k, v in WEIGHTS.items()}
    rep = _report(snapshot=_snapshot(nvda_qty=20, nav=6_000.0), weights=small)
    for a in rep.targets:
        assert not a.shown
    nvda = next(a for a in rep.targets if a.target.id == "single:NVDA")
    assert any(g.id == "G4" and not g.passed for g in nvda.gates)


def test_tax_profile_off_removes_flags():
    rep = _report(tax_profile="us_ira")
    for sug in rep.suggestions:
        assert all(a.tax_flags == [] for a in sug.alternatives)
        assert sug.overlap == []


def test_hysteresis_and_cooldown():
    weights = dict(WEIGHTS, GOOG=0.17, GLD=0.4 / 3 + 0.03)
    plain = _report(weights=weights)
    goog = next(a for a in plain.targets if a.target.id == "single:GOOG")
    assert not next(t for t in goog.triggers if t.id == "T1").fired
    prior = {"single:GOOG": PriorHedgeState(target_id="single:GOOG", active=True)}
    held = _report(weights=weights, prior=prior)
    goog = next(a for a in held.targets if a.target.id == "single:GOOG")
    t1 = next(t for t in goog.triggers if t.id == "T1")
    assert t1.fired and t1.effective_threshold == pytest.approx(0.15)
    # Shown five sessions ago at the same severity: cool-down, no finding.
    first = _report(scenarios=[])
    sev = _sug(first, "single:NVDA").severity
    cool = _report(
        scenarios=[],
        prior={
            "single:NVDA": PriorHedgeState(
                target_id="single:NVDA", active=True, issued_on=date(2026, 12, 4), severity=sev
            )
        },
    )
    assert _sug(cool, "single:NVDA").status == "cooldown"
    keys = {f.dedupe_key for f in hedge_findings(cool, "r", datetime(2026, 12, 12, tzinfo=UTC))}
    assert "hedge:single:NVDA" not in keys
    # A severity rise of 25% or more lifts the cool-down.
    risen = _report(
        scenarios=[],
        prior={
            "single:NVDA": PriorHedgeState(
                target_id="single:NVDA",
                active=True,
                issued_on=date(2026, 12, 4),
                severity=sev / 1.3,
            )
        },
    )
    assert _sug(risen, "single:NVDA").status == "active"


def test_missing_rate_and_scenarios_are_stated():
    rep = _report(risk_free=None, scenarios=[])
    codes = {n.code for n in rep.notes}
    assert {"no_rate", "no_scenarios"} <= codes
    sug = _sug(rep, "group:GOOG+NVDA")
    assert all(a.scenarios == [] for a in sug.alternatives)
    assert not any(t.id == "T4" for t in sug.triggers)


def test_weights_from_snapshot_note_options():
    opt = Position(
        instrument=Instrument(
            symbol="QQQ 270319P00540000",
            asset_class=AssetClass.OPTION,
            underlying_symbol="QQQ",
            multiplier=100,
            expiry=EXPIRY,
            strike=540,
            right=P,
        ),
        quantity=1,
        mark_price=9.81,
        market_value=981,
        market_value_base=981,
    )
    rep = _report(snapshot=_snapshot(extra=[opt]), weights=None)
    note = next(n for n in rep.not_evaluated if n.code == "options_not_weighted")
    assert note.symbols == ["QQQ"] and isinstance(note, RiskNote)
    assert rep.portfolio.weights["NVDA"] == pytest.approx(NVDA_QTY * 118.70 / NAV)


# ---------------------------------------------------------------------------
# Findings


def _resolve(root, ref):
    node = root
    for part in ref.split("."):
        node = node[int(part)] if isinstance(node, list) else node[part]
    return node


def test_findings_are_neutral_scorable_and_cite_facts(report):
    created = datetime(2026, 12, 12, 7, 30, tzinfo=UTC)
    findings = hedge_findings(report, "run1", created)
    assert [f.dedupe_key for f in findings] == ["hedge:group:GOOG+NVDA"]
    facts = {"hedging": report.model_dump(mode="json")}
    for f in findings:
        assert f.kind is FindingKind.HEDGE and f.agent == "rules"
        assert f.suggested_action is None
        assert not wording_violations(f.title + "\n" + f.body)
        assert "not investment, tax or legal advice" in f.body
        assert f.verification is not None and f.verification.metric is Metric.PRICE_LEVEL
        for ev in f.evidence:
            _resolve(facts, ev.ref)
    sleeve = findings[0]
    assert sleeve.title == "NVDA + GOOG: 60.0% of the account; hedge alternatives compared"
    assert "QQQ 540 put, 2027-03-19, 1 contract(s): costs about $988 today" in sleeve.body
    assert "brings in about $1,600 today" in sleeve.body
    assert 'in scenario "Worst 63-day window" the computed result is' in sleeve.body
    assert "QQQ short position" in sleeve.body  # listed under "Not shown"
    assert "tax professional" in sleeve.body
    assert sleeve.verification.subject == "QQQ"
    assert sleeve.verification.threshold == pytest.approx(541.32)
    assert sleeve.id == hedge_findings(report, "run1", created)[0].id


def test_findings_in_chinese():
    rep = _report(lang="zh")
    findings = hedge_findings(rep, "run1", datetime(2026, 12, 12, tzinfo=UTC), lang="zh")
    sleeve = findings[0]
    assert "对冲方案比较" in sleeve.title
    assert "不构成投资、税务或法律建议" in sleeve.body
    assert "看跌期权（put）" in sleeve.body
    assert rep.suggestions[0].disclaimer.startswith("这是根据你的数据")
    json.dumps(rep.model_dump(mode="json"), allow_nan=False, ensure_ascii=False)


def test_scenario_validation():
    with pytest.raises(ValueError):
        HedgeScenario(id="x", title="x", moves={"QQQ": -1.0})
    with pytest.raises(ValueError):
        HedgeScenario(id="x", title="x", moves={"QQQ": float("nan")})
    s = HedgeScenario(id="x", title="x", moves={"qqq": -0.1})
    assert s.moves == {"QQQ": -0.1}


def test_sessions_cover_week_of_weekend_quotes():
    # Quotes from Friday checked on Monday are one session old.
    q = _quote(P, 540, 9.74, 9.88, last=datetime(2026, 12, 11, 20, tzinfo=UTC))
    assert check_quote(q, 1, AS_OF + timedelta(days=3)).passes


# ---------------------------------------------------------------------------
# Review fixes


def test_user_labels_and_tickers_do_not_break_the_wording_check():
    # A sleeve label (user text) or a ticker such as SAFE that matches a banned
    # word must not make the findings step raise: the rule is for our own text.
    sleeve = SleeveDefinition(id="s", label="Safe picks", members=["NVDA", "GOOG"])
    scen = [*SCENARIOS, HedgeScenario(id="Sell-off. Buy", title="x", moves={"QQQ": -0.05})]
    rep = _report(sleeves=[sleeve], scenarios=scen)
    findings = hedge_findings(rep, "r", datetime(2026, 12, 12, tzinfo=UTC))
    assert any(f.title.startswith("Safe picks:") for f in findings)
    # Alternative labels are descriptions, not imperatives.
    trim = _alt(_sug(rep, "group:GOOG+NVDA"), "trim")
    assert trim.label == "Selling 33% of the shares held"


def _held_qqq_report(**cfg):
    qqq_value = 3 * 601.47
    qqq_pos = Position(
        instrument=Instrument(symbol="QQQ", asset_class=AssetClass.ETF),
        quantity=3,
        mark_price=601.47,
        market_value=qqq_value,
        market_value_base=qqq_value,
        unrealized_pnl=500.0,
    )
    weights = dict(WEIGHTS, SGOV=0.4 / 3 - qqq_value / NAV, QQQ=qqq_value / NAV)
    config = HedgingConfig(max_cost_pct_nav_per_year=0.10, allow_short_etf=True, **cfg)
    return _report(snapshot=_snapshot(extra=[qqq_pos]), weights=weights, config=config)


def test_hedge_fund_held_outside_the_target_raises_same_property_flags():
    # 3 QQQ shares with a gain are held outside the NVDA+GOOG sleeve. Shorting
    # QQQ is a short sale of the same property (IRC 1259(c)(1)(A)) and a QQQ put
    # is an option on held stock (IRC 1092), whatever the target is.
    sug = _sug(_held_qqq_report(), "group:GOOG+NVDA")
    assert sug.instrument.symbol == "QQQ"
    short_ids = {f.id for f in _alt(sug, "short_etf").tax_flags}
    assert {"tax.constructive_sale", "tax.closed_transaction_exception"} <= short_ids
    put_ids = {f.id for f in _alt(sug, "put").tax_flags}
    assert "tax.straddle_same_stock" in put_ids
    # QQQ pays dividends: days with diminished risk may not count (IRC 246(c)(4)).
    assert "tax.qualified_dividend_days" in put_ids
    inverse_ids = {f.id for a in sug.alternatives if a.kind == "inverse_fund" for f in a.tax_flags}
    assert "tax.constructive_sale_inverse" in inverse_ids


def test_dividend_forward_rate_catches_a_change_inside_the_window():
    # Synthetic payments 0.03 then 0.12 three times: at 2026-12-11 the last two
    # payments are equal, yet the trailing 0.39 understates the forward 0.48
    # (0.12 x 4). Any payment in the window that differs from the last by more
    # than 20% switches to the forward rate.
    nvda = [
        _div("NVDA", date(2026, 3, 11), 0.03),
        _div("NVDA", date(2026, 6, 4), 0.12),
        _div("NVDA", date(2026, 9, 10), 0.12),
        _div("NVDA", date(2026, 12, 2), 0.12),
    ]
    dy = dividend_yield("NVDA", nvda, 118.70, AS_OF)
    assert dy.method == "forward" and dy.trailing_sum == pytest.approx(0.39)
    assert dy.annual_amount == pytest.approx(0.48)
    assert dy.q == pytest.approx(0.004044, abs=1e-6)  # 0.48 / 118.70 = 0.40%, not 0.33%


def test_path_vol_must_be_non_negative():
    with pytest.raises(ValueError):
        HedgeScenario(id="x", title="x", moves={"QQQ": 0.1}, path_vol={"QQQ": -0.3})
    assert HedgeScenario(id="x", title="x", moves={}, path_vol={"qqq": 0.0}).path_vol == {
        "QQQ": 0.0
    }


def test_non_usd_base_currency_is_not_sized():
    # Fund and option prices are in USD; without FX conversion a EUR account
    # cannot be sized, so nothing is worked out and the report says why.
    snap = _snapshot().model_copy(update={"base_currency": "EUR"})
    rep = _report(snapshot=snap)
    assert rep.suggestions == []
    note = next(n for n in rep.not_evaluated if n.code == "base_currency")
    assert "EUR" in note.message


def test_foreign_currency_holdings_are_left_out_of_targets():
    asml = Position(
        instrument=Instrument(symbol="ASML", asset_class=AssetClass.STOCK, currency="EUR"),
        quantity=10,
        mark_price=700.0,
        market_value=7_000.0,
        fx_rate_to_base=1.1,
        market_value_base=7_700.0,
    )
    weights = dict(WEIGHTS, ASML=0.25)
    returns = _returns()
    returns["ASML"] = returns["QQQ"] * 1.2
    rep = _report(snapshot=_snapshot(extra=[asml]), weights=weights, returns=returns)
    assert not any("ASML" in a.target.members for a in rep.targets)
    note = next(n for n in rep.not_evaluated if n.code == "foreign_currency")
    assert note.symbols == ["ASML"]


def test_short_history_for_the_out_of_sample_test_is_stated():
    # 300 days pass G2 (252) but leave too little for the out-of-sample fit
    # (126 training days needed): that is missing data, not "no fund tracks it".
    rep = _report(returns=_returns(n=300))
    sug = _sug(rep, "group:GOOG+NVDA")
    assert sug.instrument is None and "oos_history_short" in sug.flags
    g3 = next(
        g for a in rep.targets if a.target.id == sug.target.id for g in a.gates if g.id == "G3"
    )
    assert not g3.passed and "out-of-sample" in g3.detail
    body = next(
        f.body
        for f in hedge_findings(rep, "r", datetime(2026, 12, 12, tzinfo=UTC))
        if f.dedupe_key == "hedge:group:GOOG+NVDA"
    )
    assert "No liquid fund tracks this exposure well" not in body
    assert "out-of-sample" in body


def test_non_finite_weights_are_rejected():
    with pytest.raises(ValueError):
        _report(weights=dict(WEIGHTS, NVDA=float("nan")))


def test_alternative_ids_are_unique_per_suggestion():
    # Two held names without a usable chain: both own-name rows are excluded,
    # and their ids still differ.
    goog = 400 * SPOT["GOOG"]
    weights = dict(WEIGHTS, GOOG=goog / NAV)
    snap = _snapshot(extra=[])
    snap.positions[1] = snap.positions[1].model_copy(
        update={"quantity": 400, "market_value": goog, "market_value_base": goog}
    )
    chains = [c for c in _chains() if c.underlying != "NVDA"]
    rep = _report(snapshot=snap, weights=weights, chains=chains)
    for sug in rep.suggestions:
        ids = [a.id for a in sug.alternatives]
        assert len(ids) == len(set(ids)), ids


# ---------------------------------------------------------------------------
# Real-run fixes: a held fund is not its own hedge; scenario titles; contract size


GOLD_UNIVERSE = [
    *UNIVERSE,
    CandidateInstrument(symbol="GLD", exposure_tags=["gold"], index_key="GOLD"),
    # Another gold trust: same underlying through the module's table, no index_key here.
    CandidateInstrument(symbol="IAU", exposure_tags=["gold"]),
    # Not in any table, but moves exactly with GLD.
    CandidateInstrument(symbol="GOLDX", exposure_tags=["gold"]),
]


def _gold_returns():
    r = _returns()
    rng = np.random.default_rng(11)
    r["IAU"] = r["GLD"] + rng.normal(0, 0.0002, len(r))
    r["GOLDX"] = r["GLD"] + rng.normal(0, 0.0003, len(r))
    return r


def _gold_chain():
    from portfolio_reviewer.analytics.options import bs_price

    s, t, r = 380.0, T, continuous_rate(RATE)
    quotes = []
    for right, strikes in ((P, (300, 305, 310, 335, 340, 345)), (C, (410, 415, 420, 425))):
        for k in strikes:
            mid = bs_price(right, s, k, t, 0.20, r, 0.0)
            quotes.append(_quote(right, k, mid * 0.99, mid * 1.01, oi=5000, und="GLD"))
    return OptionChain(
        underlying="GLD", underlying_price=s, expiry=EXPIRY, provenance=_prov(), quotes=quotes
    )


def _gold_report(gld_shares=40.0, chain=True, lang="en", **kw):
    gld_value = gld_shares * SPOT["GLD"]
    snap = _snapshot()
    gld = next(i for i, p in enumerate(snap.positions) if p.instrument.symbol == "GLD")
    snap.positions[gld] = snap.positions[gld].model_copy(
        update={"quantity": gld_shares, "market_value": gld_value, "market_value_base": gld_value}
    )
    weights = dict(WEIGHTS, GLD=gld_value / NAV, SGOV=WEIGHTS["SGOV"] - 0.10)
    chains = [*_chains(), _gold_chain()] if chain else _chains()
    return _report(
        snapshot=snap,
        weights=weights,
        chains=chains,
        universe=GOLD_UNIVERSE,
        returns=_gold_returns(),
        dollar_volume={"GLD": 3e9},
        lang=lang,
        **kw,
    )


def test_held_liquid_fund_is_compared_with_options_on_itself():
    # Seen in an end-to-end run: a large fund holding was picked as its own
    # hedge ("effectiveness 100%, tracking error 0"). A liquid fund with listed
    # options is compared with trimming and options on itself instead.
    rep = _gold_report()
    sug = _sug(rep, "single:GLD")
    assert sug.options_on_holding is True
    assert sug.instrument is None and sug.sizing is None and sug.factor_r2 is None
    assert sug.candidates == [] and sug.runners_up == []
    assert not any(a.instrument == "GLD" and a.kind == "short_etf" for a in sug.alternatives)
    g3 = next(
        g for a in rep.targets if a.target.id == "single:GLD" for g in a.gates if g.id == "G3"
    )
    assert g3.passed and "GLD" in g3.detail and "options" in g3.detail
    # 40 shares against a 100-share contract: said once, in plain words, and
    # the four option rows are not repeated with a formula each.
    assert sug.options_note == (
        "No option alternative is priced: one GLD option contract covers 100 shares "
        "and the position is 40 shares."
    )
    assert [a.kind for a in sug.alternatives] == ["unhedged", "trim"]
    body = next(
        f.body
        for f in hedge_findings(rep, "r", datetime(2026, 12, 12, tzinfo=UTC))
        if f.dedupe_key == "hedge:single:GLD"
    )
    assert body.count("one GLD option contract covers 100 shares") == 1
    assert "effectiveness" not in body and "No liquid fund tracks" not in body
    assert "GLD is itself a liquid fund with listed options" in body


def test_held_fund_with_a_full_contract_gets_puts_on_itself():
    rep = _gold_report(gld_shares=300.0)
    sug = _sug(rep, "single:GLD")
    assert sug.options_on_holding and sug.instrument is None and sug.options_note is None
    put = _alt(sug, "put")
    assert put.status in ("available", "over_budget") and put.instrument == "GLD"
    assert put.legs[0].symbol == "GLD" and put.legs[0].quantity == 3
    assert put.legs[0].strike == 340  # nearest listed strike to 0.9 x 380
    assert put.claim is not None and put.claim.frozen.he_oos is None
    assert _alt(sug, "put_spread").legs[1].strike == 305
    assert _alt(sug, "collar").status in ("available", "over_budget")
    assert sug.expiry == EXPIRY
    assert "tax.straddle_same_stock" in {f.id for f in put.tax_flags}


def test_same_underlying_funds_are_not_hedge_candidates():
    # Without a GLD chain the holding is not treated as optionable, so the fund
    # candidates are evaluated, but never GLD itself, another gold trust (IAU)
    # or a fund that moves exactly with it (GOLDX).
    rep = _gold_report(chain=False)
    sug = _sug(rep, "single:GLD")
    assert not sug.options_on_holding
    syms = {m.symbol for m in sug.candidates}
    assert not syms & {"GLD", "IAU", "GOLDX"} and "SPY" in syms
    assert sug.instrument is None
    assert any("GLD" in n and "IAU" in n and "GOLDX" in n for n in sug.notes)


def test_held_fund_findings_in_chinese():
    rep = _gold_report(lang="zh")
    sug = _sug(rep, "single:GLD")
    assert (
        sug.options_note == "没有可计价的期权方案：一张 GLD 期权合约对应 100 股，而持仓只有 40 股。"
    )
    dumped = json.dumps(rep.model_dump(mode="json"), ensure_ascii=False)
    assert "净清算值" not in dumped  # glossary: 净清算价值
    f = next(
        x
        for x in hedge_findings(rep, "r", datetime(2026, 12, 12, tzinfo=UTC), lang="zh")
        if x.dedupe_key == "hedge:single:GLD"
    )
    assert "GLD 本身是流动性好、有挂牌期权的基金" in f.body
    assert f.body.count("一张 GLD 期权合约") == 1


def test_option_rows_too_small_for_one_contract_are_stated_once():
    # NVDA alone with 50 shares: one QQQ contract is above the cap and 50 shares
    # cannot back a call, so no option row is priced; one sentence says why.
    rep = _report(snapshot=_snapshot(nvda_qty=50), scenarios=[])
    sug = _sug(rep, "single:NVDA")
    kinds = [a.kind for a in sug.alternatives]
    assert not {"put", "put_spread", "collar", "covered_call"} & set(kinds)
    note = sug.options_note
    assert note.startswith("No option alternative is priced: one QQQ option contract")
    assert "only 50 NVDA shares are free to back calls" in note
    assert sug.notes.count(note) == 1


def test_finding_text_names_scenarios_by_title(report):
    f = hedge_findings(report, "r", datetime(2026, 12, 12, tzinfo=UTC))[0]
    assert "H1" not in f.title + f.body
    assert '"Worst 63-day window"' in f.body
    zh = hedge_findings(_report(lang="zh"), "r", datetime(2026, 12, 12, tzinfo=UTC), lang="zh")[0]
    assert "“Worst 63-day window”" in zh.body and "H1" not in zh.body


def test_scenario_titles_do_not_trip_the_wording_check():
    scen = [*SCENARIOS[1:], SCENARIOS[0].model_copy(update={"title": "Sell-off. Buy the dip"})]
    findings = hedge_findings(_report(scenarios=scen), "r", datetime(2026, 12, 12, tzinfo=UTC))
    assert findings


def test_inverse_fund_states_assumed_path_vol_only_when_used(report):
    psq = next(a for a in _sug(report, "group:GOOG+NVDA").alternatives if a.instrument == "PSQ")
    # Every scenario gives a QQQ path volatility: nothing is assumed.
    assert not any("is assumed" in n for n in psq.notes)
    scen = [*SCENARIOS, HedgeScenario(id="B4", title="QQQ -10%", moves={"QQQ": -0.10})]
    psq2 = next(
        a
        for a in _sug(_report(scenarios=scen), "group:GOOG+NVDA").alternatives
        if a.instrument == "PSQ"
    )
    assert any("is assumed" in n for n in psq2.notes)


def test_refused_put_spread_label_uses_a_listed_strike():
    chains = _chains()
    qqq = chains[0]
    quotes = [q.model_copy(update={"bid": 0.0}) if q.strike < 535 else q for q in qqq.quotes]
    chains[0] = qqq.model_copy(update={"quotes": quotes})
    spread = _alt(_sug(_report(chains=chains), "group:GOOG+NVDA"), "put_spread")
    assert spread.status == "refused"
    assert "540/480 put spread" in spread.label and "481." not in spread.label


def test_trust_filed_as_stock_is_still_recognised_as_a_fund():
    # Brokers file some trusts (GLD) as stock; the fund lists still mark it.
    from portfolio_reviewer.analytics import hedging as h

    snap = _snapshot()
    i = next(i for i, p in enumerate(snap.positions) if p.instrument.symbol == "GLD")
    snap.positions[i] = snap.positions[i].model_copy(
        update={"instrument": Instrument(symbol="GLD", asset_class=AssetClass.STOCK)}
    )
    ctx = h._Ctx(
        snapshot=snap,
        returns=_returns(),
        as_of=AS_OF,
        config=CFG,
        params=HedgeParams(),
        lang="en",
        nav=NAV,
        weights=WEIGHTS,
        values={},
        spot=SPOT,
        adv={},
        chains={},
        scenarios=[],
        rf=None,
        dividends={},
        holdings={},
        universe=UNIVERSE,
        inverse_funds=[],
        tags={},
        tax_profile="us_taxable",
        cash_like=set(),
    )
    assert h._is_fund("GLD", ctx) and not h._is_fund("NVDA", ctx)


# ---------------------------------------------------------------------------
# Portfolio measures with a short-history holding


def _short_history_book(bbb_weight=-0.066, bbb_days=90):
    """The synthetic book plus a short BBB with only ``bbb_days`` of returns
    (a recent listing): weights rescaled so they still describe the book."""
    r = _returns()
    rng = np.random.default_rng(11)
    bbb = 0.55 * r["SPY"] + rng.normal(0, 0.015, len(r))
    bbb.iloc[:-bbb_days] = np.nan
    r["BBB"] = bbb
    weights = dict(WEIGHTS)
    weights["BBB"] = bbb_weight
    bbb_pos = Position(
        instrument=Instrument(symbol="BBB", asset_class=AssetClass.STOCK),
        quantity=-100,
        mark_price=-bbb_weight * NAV / 100,
        market_value=bbb_weight * NAV,
        market_value_base=bbb_weight * NAV,
    )
    return r, weights, _snapshot(extra=[bbb_pos])


def _risk_for(r, weights):
    from portfolio_reviewer.analytics.risk import compute_risk

    cols = [c for c in dict.fromkeys([*weights, "SPY"]) if c in r]
    return compute_risk(weights, r[cols], r["SPY"], AS_OF, cash_like=["SGOV"])


def test_risk_shares_and_beta_come_from_the_risk_report():
    r, weights, snap = _short_history_book()
    risk = _risk_for(r, weights)
    assert risk.volatility is not None and risk.beta is not None
    rep = _report(returns=r, weights=weights, snapshot=snap, risk=risk)
    by_sym = {p.symbol: p for p in risk.positions}
    shares = rep.portfolio.risk_shares
    # One holding with 90 days of returns must not switch T3 off for everyone.
    assert shares["NVDA"] == pytest.approx(by_sym["NVDA"].contribution_pct)
    assert shares["BBB"] == pytest.approx(by_sym["BBB"].contribution_pct)
    assert rep.portfolio.volatility == pytest.approx(risk.volatility)
    nvda = next(a for a in rep.targets if a.target.id == "single:NVDA")
    assert next(t for t in nvda.triggers if t.id == "T3").evaluated
    # T5 uses the same beta as the risk page, the short included.
    assert rep.portfolio.beta == pytest.approx(risk.beta)
    port = next(a for a in rep.targets if a.target.id == "portfolio")
    assert next(t for t in port.triggers if t.id == "T5").value == pytest.approx(risk.beta)


def test_without_a_risk_report_short_history_names_are_left_out_and_named():
    r, weights, snap = _short_history_book()
    rep = _report(returns=r, weights=weights, snapshot=snap)
    shares = rep.portfolio.risk_shares
    assert shares["NVDA"] is not None and shares["BBB"] is None
    codes = {n.code: n for n in rep.not_evaluated}
    assert codes["risk_partial"].symbols == ["BBB"]
    assert codes["risk_partial"].weight == pytest.approx(0.066)
    nvda = next(a for a in rep.targets if a.target.id == "single:NVDA")
    assert next(t for t in nvda.triggers if t.id == "T3").evaluated
    # BBB's beta cannot be estimated from 90 days (needs 126): at 6.6% of net
    # liquidation the uncovered weight is too large, so T5 is not evaluated.
    assert rep.portfolio.beta is None
    assert codes["beta_uncovered"].symbols == ["BBB"]
    port = next(a for a in rep.targets if a.target.id == "portfolio")
    assert not next(t for t in port.triggers if t.id == "T5").evaluated
    # A small uncovered short is left out of the beta, and named.
    r, weights, snap = _short_history_book(bbb_weight=-0.01)
    rep = _report(returns=r, weights=weights, snapshot=snap)
    assert rep.portfolio.beta is not None
    codes = {n.code: n for n in rep.not_evaluated}
    assert codes["beta_partial"].symbols == ["BBB"]
    assert "BBB" in codes["beta_partial"].message


def test_t4_uses_the_scenario_sections_repriced_pnl():
    # The scenario section repriced NVDA's options: the holding loses 5,000 in
    # H1 where value x move would say 12,300. T4 must quote the same loss.
    repriced = SCENARIOS[0].model_copy(
        update={"position_pnl": {"NVDA": -5_000.0, "GOOG": -3_075.0}}
    )
    rep = _report(scenarios=[repriced, *SCENARIOS[1:]])
    nvda = next(a for a in rep.targets if a.target.id == "single:NVDA")
    t4 = next(t for t in nvda.triggers if t.id == "T4")
    # B1 (no repricing given) is linear: 30,000 x -0.34 = -10,200 -> worse than H1's -5,000.
    assert t4.scenario_id == "B1" and t4.value == pytest.approx(10_200 / NAV)
    sleeve = next(a for a in rep.targets if a.target.id == "group:GOOG+NVDA")
    t4 = next(t for t in sleeve.triggers if t.id == "T4")
    assert t4.scenario_id == "B1" and t4.value == pytest.approx(-B1_SLEEVE / NAV)
    repriced_b1 = SCENARIOS[1].model_copy(update={"position_pnl": {"NVDA": -4_000.0}})
    rep = _report(scenarios=[repriced, repriced_b1])
    sleeve = next(a for a in rep.targets if a.target.id == "group:GOOG+NVDA")
    t4 = next(t for t in sleeve.triggers if t.id == "T4")
    # H1: -5,000 - 3,075; B1: NVDA repriced -4,000, GOOG linear 15,000 x -0.13 = -1,950.
    assert t4.scenario_id == "H1" and t4.value == pytest.approx(8_075 / NAV)


def test_scenarios_from_report_keeps_the_repriced_pnl_per_symbol():
    def pos(key, sym, r, pnl):
        return PositionScenarioResult(
            key=key,
            symbol=sym,
            asset_class=AssetClass.OPTION if key != sym else AssetClass.STOCK,
            exposure=1.0,
            weight=0.1,
            underlying_return=r,
            status="observed",
            pnl=pnl,
            pnl_pct=None,
        )

    res = ScenarioResult(
        id="bear",
        kind="hypothetical",
        mode="consistent",
        title="bear",
        factor_moves=[FactorMove(factor="SPY", label="SPY", move=-0.2, source="shocked")],
        vol_multiplier=1.0,
        pnl=-1.0,
        pnl_pct=None,
        unevaluated_share=0,
        positions=[
            pos("AAA", "AAA", -0.3, -9_000.0),
            pos("AAA P", "AAA", -0.3, 6_797.43),
            pos("BBB", "BBB", -0.2, -100.0),
            pos("BBB C", "BBB", -0.2, None),  # not repriced: BBB is left to value x move
        ],
        notes=[],
    )
    rep = ScenarioReport(
        as_of=AS_OF,
        net_liquidation=NAV,
        factor_model_window_start=None,
        factor_model_window_end=None,
        covariance_window_start=None,
        covariance_window_end=None,
        results=[res],
        notes=[],
    )
    (out,) = scenarios_from_report(rep)
    assert out.position_pnl == {"AAA": pytest.approx(-2_202.57)}


def test_trim_is_sized_from_shares_held_not_from_delta_adjusted_value():
    # NVDA's delta-adjusted weight is lower than its shares (a protective put):
    # the trim still sells a third of the 252.74 shares, rounded down.
    weights = dict(WEIGHTS, NVDA=0.30)
    rep = _report(weights=weights)
    sug = next(s for s in rep.suggestions if s.target.id == "single:NVDA")
    trim = _alt(sug, "trim")
    (leg,) = trim.legs
    assert leg.quantity == 84 and float(leg.quantity).is_integer()
    assert trim.capital_freed == pytest.approx(84 * 118.70)
    assert trim.facts["shares_held"] == {"NVDA": pytest.approx(NVDA_QTY)}
