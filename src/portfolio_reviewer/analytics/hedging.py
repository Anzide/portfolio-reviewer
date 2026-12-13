"""Hedge suggestions, computed by code (research ``hedging-method.md``).

The module is a deterministic pipeline. Every number is computed here; an LLM
may later explain the resulting JSON but never picks instruments, strikes or
quantities.

``qualify -> select instrument -> size -> price alternatives -> scenarios ->
tax flags -> freeze a scorable claim``

Qualification (research 2)
    Targets are single long holdings, groups (the caller's sleeves, the risk
    module's correlation clusters, and *factor groups*: held names whose
    one-year R-squared to a non-market candidate fund is at least
    ``group_min_r2``) and the whole risky book. A target qualifies when any
    trigger fires (T1 single-name weight, T2 group weight, T3 Euler risk share,
    T4 stress loss, T5 portfolio beta to the market) and all gates pass (G1
    hedging enabled, G2 fresh data, G4 materiality, G5 hysteresis and
    cool-down). G3 (an instrument with out-of-sample hedge effectiveness of at
    least ``HedgingConfig.min_hedge_effectiveness``) does not disqualify: without
    it only trimming and options on the held names are compared. Severity is
    the largest ``value / threshold`` of the fired triggers and is used only for
    ordering. A single name inside a shown group of higher severity, and a group
    inside a larger shown group of higher severity, is not shown separately; at
    most ``max_suggestions`` targets are worked out.

    The risk shares (T3), the portfolio volatility and the beta (T5) come from
    the caller's ``RiskReport`` when it describes the same weights, so they
    agree with the risk section (short histories mapped onto anchors and
    proxies). Without one they are computed here over the names with at least
    ``min_return_days`` of returns; names left out are listed, and T5 is not
    evaluated when names without a beta weigh more than
    ``beta_uncovered_tolerance``.

Instrument (research 3)
    For every candidate fund (data: :data:`DEFAULT_UNIVERSE`, SPY and QQQ always
    included): minimum-variance beta, R-squared, out-of-sample hedge
    effectiveness (beta fitted on the ``window`` days before the test window,
    evaluated on the last ``window`` days), weekly beta and R-squared, tracking
    error, a one-sigma basis band in money for the horizon, the range of the
    rolling 63-day beta, dollar volume and contract fit. Ranking: out-of-sample
    effectiveness; within ``top_band`` of the best, prefer a liquid put at the
    target strike, then the smaller rounding error, then the larger dollar
    volume. Leveraged and inverse funds are never the instrument.

Sizing (research 4.1)
    ``N = beta * V``. Shares are rounded down. Contracts are notional-matched,
    ``k = round(N / (100 S))``, rounded down instead when that would exceed
    ``max_hedge_ratio``; coverage is ``k / k_exact``. When the coverage misses
    1 by more than ``HedgingConfig.sizing_tolerance`` (or the put is not
    liquid) the next qualifying fund with a smaller contract is tried.

    ``max_hedge_ratio`` defaults to ``1 + HedgingConfig.sizing_tolerance`` (the
    over-hedge the user accepts after rounding), not the research's 1.0: with
    1.0 the research's own worked example (one QQQ contract = 107% of the
    computed hedge) would be impossible, and every round-up would become a
    round-down.

Alternatives (research 4.3, one table)
    no hedge, trim, short the fund, daily-reset inverse funds (comparison rows
    only, with the decay formula and the FINRA RN 09-31 note), put, put
    spread, collar and covered call on held names (100-share lots only). Each
    row has executable prices (ask to buy, bid to sell), cost today, cost over
    the horizon, carry per year, maximum loss of the hedge leg, protection
    range, capital needed, liquidity checks, scenario results and tax flags.

    Scenario results are evaluated at the option expiry with intrinsic values,
    so every cell can be checked by hand. A symbol the scenario does not move
    is beta-mapped when the scenario allows it: onto the selected hedge fund
    when the scenario moves that fund, otherwise onto the market. This holds
    for held names and other funds alike, and the cell lists what was mapped.

Not a hedge
    A fund candidate that is the target itself, or tracks the same underlying
    as the whole target (:data:`SAME_UNDERLYING`, ``CandidateInstrument.
    index_key``, or an in-sample R-squared of at least
    ``same_underlying_r2``), is left out: shorting it is trimming with extra
    steps. When the target is a single holding that is itself a liquid fund
    with listed options, no fund is searched at all: the alternatives are
    trimming and options on the holding itself (no hedge instrument, no
    effectiveness figure). When no option row can be priced because one
    contract is larger than the position or the hedge allows, the rows are
    replaced by one sentence (``HedgeSuggestion.options_note``).

Options (research 5)
    Implied volatility is recomputed from the mid with Black-Scholes-Merton
    (``analytics.options``), the rate from the caller's T-bill yield and the
    dividend yield from ex-dates in ``(as_of - 365 days, as_of]`` (the research
    cross-check fixed a window that caught a fifth payment); a forward rate
    (last payment times frequency) is used when the last payment differs from
    an earlier one in the window by more than 20%. The provider's IV field is
    not used.
    A quote that fails the liquidity filter or whose mid gives no implied
    volatility is not used; when no usable quote is left the row says so
    instead of quoting a price. Time to expiry is calendar days / 365 from the
    close of ``as_of`` to the close of the expiry date.

Claims (research 6)
    Every alternative, the no-hedge baseline included, carries a frozen claim:
    the inputs (quantities, prices, beta, tracking error, rates), the
    condition ("the underlier closes at or below 90% of today's close before
    the horizon ends"), predictions (scenario results, the basis band, the cost
    if the condition is not met, the market-implied probability) and a
    :class:`VerificationSpec` (metric ``price_level``) for the condition.

Refusals (research 7.1), enforced in code
    No order tickets; no size above ``max_hedge_ratio`` of the computed hedge;
    short positions only when ``allow_short_etf``; options only when
    ``allow_options``; no naked short options (a short call needs held shares
    not already covered, a short put needs a long put of the same expiry above
    it); leveraged and inverse funds only as comparison rows; tax output only
    as flags "to discuss with a tax professional"; no predictions.

Everything here is pure: no store, no network, no clock.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from pydantic import Field, field_validator
from scipy.stats import norm

from ..config import HedgingConfig
from ..findings.models import (
    Comparator,
    Evidence,
    EvidenceKind,
    Finding,
    FindingKind,
    Metric,
    Severity,
    VerificationSpec,
)
from ..i18n import Lang, Text, fmt_money, fmt_num, fmt_pct, tr
from ..marketdata.base import (
    CorporateAction,
    CorporateActionKind,
    Flag,
    HoldingsSnapshot,
    OptionChain,
    OptionQuote,
    PriceSeries,
)
from ..models import QTY_EPS, AssetClass, Model, OptionRight, PortfolioSnapshot
from .exposure import DEFAULT_CASH_LIKE_SYMBOLS
from .options import bs_greeks, implied_vol
from .returns import date_index
from .risk import PositionRisk, RiskNote, RiskReport, risk_decomposition, sample_covariance
from .risk import beta as pair_beta
from .scenarios import ScenarioMode, ScenarioReport

ENGINE_VERSION = "hedge-0.1.0"
DISCLAIMER_VERSION = "d1"
DAYS_PER_YEAR = 365.0
TRADING_DAYS_PER_YEAR = 252
EXCHANGE_TZ = ZoneInfo("America/New_York")
_EPS = 1e-9

AltKind = Literal[
    "unhedged",
    "trim",
    "short_etf",
    "inverse_fund",
    "put",
    "put_spread",
    "collar",
    "covered_call",
]
# available: priced and within the configured limits; over_budget: priced but its
# carry is above ``max_cost_pct_nav_per_year``; comparison_only: inverse funds;
# excluded: switched off by the user's settings or not possible for this account;
# refused: the inputs are unreliable or the row would break a hard rule;
# not_evaluated: data needed for the row is missing.
AltStatus = Literal[
    "available", "over_budget", "comparison_only", "excluded", "refused", "not_evaluated"
]
TargetKind = Literal["single", "sleeve", "cluster", "factor_group", "portfolio"]
TriggerId = Literal["T1", "T2", "T3", "T4", "T5"]
GateId = Literal["G1", "G2", "G3", "G4", "G5"]
SuggestionStatus = Literal["active", "cooldown"]
CellStatus = Literal["evaluated", "not_evaluated"]
OverlapVerdict = Literal["likely_not_met", "may_be_met", "undetermined", "not_evaluated"]
RateConvention = Literal["continuous", "annual", "tbill_discount"]
DividendMethod = Literal["trailing", "forward", "none", "not_supplied"]


# ---------------------------------------------------------------------------
# Candidate universe and inverse funds (data, user-editable)


class CandidateInstrument(Model):
    """A fund that may serve as the hedge instrument.

    ``index_key`` names the index the fund tracks, so funds on the same index
    (QQQ / QQQM) and inverse funds on it can be matched. ``leveraged_or_inverse``
    funds are never selected as the instrument."""

    symbol: str
    exposure_tags: list[str] = Field(default_factory=list)
    index_key: str | None = None
    leveraged_or_inverse: bool = False
    note: str | None = None

    @field_validator("symbol")
    @classmethod
    def _upper(cls, value: str) -> str:
        return value.upper()


GENERIC_CANDIDATES: tuple[str, ...] = ("SPY", "QQQ")

DEFAULT_UNIVERSE: tuple[CandidateInstrument, ...] = (
    CandidateInstrument(symbol="SPY", exposure_tags=["broad_us"], index_key="SPX"),
    CandidateInstrument(
        symbol="QQQ", exposure_tags=["nasdaq100", "growth", "technology"], index_key="NDX"
    ),
    CandidateInstrument(
        symbol="QQQM",
        exposure_tags=["nasdaq100", "growth"],
        index_key="NDX",
        note="smaller contract than QQQ; options are often thin",
    ),
    CandidateInstrument(symbol="XLK", exposure_tags=["technology"], index_key="S5INFT"),
    CandidateInstrument(symbol="SMH", exposure_tags=["semiconductors"]),
    CandidateInstrument(
        symbol="SOXX", exposure_tags=["semiconductors"], index_key="NYSE_SEMICONDUCTOR"
    ),
    CandidateInstrument(symbol="TLT", exposure_tags=["rates"]),
    CandidateInstrument(symbol="IEF", exposure_tags=["rates"]),
    CandidateInstrument(symbol="GLD", exposure_tags=["gold"], index_key="GOLD"),
    CandidateInstrument(symbol="IWM", exposure_tags=["small_caps"], index_key="RUT"),
    CandidateInstrument(symbol="XLF", exposure_tags=["financials"]),
    CandidateInstrument(symbol="XLE", exposure_tags=["energy"]),
    CandidateInstrument(symbol="XLV", exposure_tags=["health_care"]),
    CandidateInstrument(symbol="XLI", exposure_tags=["industrials"]),
    CandidateInstrument(symbol="XLU", exposure_tags=["utilities"]),
    CandidateInstrument(symbol="XLP", exposure_tags=["consumer_staples"]),
    CandidateInstrument(symbol="XLY", exposure_tags=["consumer_discretionary"]),
)

# Funds that track the same underlying, keyed like ``CandidateInstrument.
# index_key``. A fund on the same underlying as the whole target is never a
# hedge candidate for it (shorting it is a trim). Data, user-editable; a fund
# missing here is still caught by ``HedgeParams.same_underlying_r2``.
SAME_UNDERLYING: dict[str, tuple[str, ...]] = {
    "SPX": ("SPY", "VOO", "IVV", "SPLG", "SPYM"),
    "NDX": ("QQQ", "QQQM"),
    "RUT": ("IWM", "VTWO"),
    "GOLD": ("GLD", "IAU", "GLDM", "SGOL", "AAAU", "BAR", "OUNZ"),
}


class InverseFund(Model):
    """A daily-reset inverse fund, shown only as a comparison row.

    ``index_key`` must match the instrument's ``CandidateInstrument.index_key``.
    ``expense_ratio`` ``None`` = not verified; the row then assumes zero and says
    the decay is understated."""

    symbol: str
    index_key: str
    index_name: str
    leverage: float = Field(lt=0)
    expense_ratio: float | None = Field(default=None, ge=0)
    source: str = ""


DEFAULT_INVERSE_FUNDS: tuple[InverseFund, ...] = (
    InverseFund(
        symbol="PSQ",
        index_key="NDX",
        index_name="Nasdaq-100",
        leverage=-1.0,
        expense_ratio=0.0095,
        source="ProShares fund page, read 2026-12-12",
    ),
    InverseFund(
        symbol="SQQQ",
        index_key="NDX",
        index_name="Nasdaq-100",
        leverage=-3.0,
        expense_ratio=0.0094,
        source="ProShares fund page, read 2026-12-12",
    ),
    InverseFund(
        symbol="SH",
        index_key="SPX",
        index_name="S&P 500",
        leverage=-1.0,
        expense_ratio=0.0088,
        source="ProShares fund page, read 2026-12-12",
    ),
    InverseFund(
        symbol="SOXS",
        index_key="NYSE_SEMICONDUCTOR",
        index_name="NYSE Semiconductor Index",
        leverage=-3.0,
        expense_ratio=None,
        source="Direxion 497K filed 2026-02-27 (index); expense ratio not verified",
    ),
)


# ---------------------------------------------------------------------------
# Other inputs


class HedgeScenario(Model):
    """One stress scenario as the hedge module needs it.

    ``moves``: symbol -> simple return over the scenario. ``path_vol``:
    annualized volatility along the path per symbol, used for daily-reset
    funds (missing = the symbol's realized volatility, flagged as assumed).
    ``beta_fill``: symbols without a move are beta-mapped, onto the selected
    hedge fund when the scenario moves it, otherwise onto the market.
    ``title`` is what the user reads; ``id`` stays internal. ``start``/``end``/``weighting``
    record how a historical replay was built, so it can be reproduced.
    ``position_pnl``: market symbol -> the scenario section's P&L of every
    held position on that symbol (options fully repriced), when all of them
    were evaluated; trigger T4 uses it in place of ``value x move``."""

    id: str
    title: str
    kind: Literal["historical", "hypothetical"] = "hypothetical"
    moves: dict[str, float]
    position_pnl: dict[str, float] = Field(default_factory=dict)
    path_vol: dict[str, float] = Field(default_factory=dict)
    start: date | None = None
    end: date | None = None
    weighting: Literal["instantaneous", "buy_and_hold", "daily_rebalanced"] = "instantaneous"
    beta_fill: bool = True

    @field_validator("moves")
    @classmethod
    def _upper_finite(cls, value: dict[str, float]) -> dict[str, float]:
        out: dict[str, float] = {}
        for k, v in value.items():
            if not math.isfinite(v) or v <= -1.0:
                raise ValueError(f"value for {k} must be finite and above -1")
            out[k.upper()] = float(v)
        return out

    @field_validator("position_pnl")
    @classmethod
    def _upper_finite_pnl(cls, value: dict[str, float]) -> dict[str, float]:
        out: dict[str, float] = {}
        for k, v in value.items():
            if not math.isfinite(v):
                raise ValueError(f"P&L for {k} must be finite")
            out[k.upper()] = float(v)
        return out

    @field_validator("path_vol")
    @classmethod
    def _upper_vol(cls, value: dict[str, float]) -> dict[str, float]:
        out: dict[str, float] = {}
        for k, v in value.items():
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f"path volatility for {k} must be finite and not negative")
            out[k.upper()] = float(v)
        return out


class RateInput(Model):
    """The risk-free rate as quoted. ``tbill_discount`` is a bank-discount yield
    such as ^IRX (``days`` to maturity); ``annual`` is an annually compounded
    yield; ``continuous`` is used as is."""

    value: float = Field(allow_inf_nan=False)
    convention: RateConvention = "annual"
    days: int = Field(default=91, gt=0)
    source: str = ""
    as_of: date | None = None


class SleeveDefinition(Model):
    """A user-defined group of holdings to assess as one target."""

    id: str
    label: str
    members: list[str]

    @field_validator("members")
    @classmethod
    def _upper(cls, value: list[str]) -> list[str]:
        return sorted({m.upper() for m in value})


class PriorHedgeState(Model):
    """What an earlier run said about a target (for hysteresis and cool-down)."""

    target_id: str
    active: bool  # the target qualified in the latest earlier run
    issued_on: date | None = None  # date the suggestion was last shown
    severity: float | None = None  # its severity then


class HedgeParams(Model):
    """Thresholds and assumptions. Every default is from the research and is a
    judgment call, not a standard."""

    # -- triggers (fractions of net liquidation unless stated)
    single_name_weight: float = Field(default=0.20, gt=0)  # T1
    group_weight: float = Field(default=0.35, gt=0)  # T2
    single_name_risk_share: float = Field(default=0.35, gt=0)  # T3, single name
    group_risk_share: float = Field(default=0.50, gt=0)  # T3, group
    stress_loss: float = Field(default=0.10, gt=0)  # T4: loss in any scenario
    portfolio_beta: float = Field(default=1.3, gt=0)  # T5: beta to market_symbol
    # T5 is not evaluated when holdings without a beta weigh more than this.
    beta_uncovered_tolerance: float = Field(default=0.02, ge=0)
    # A target that was active stays active until it falls this far below the trigger.
    hysteresis_weight: float = Field(default=0.05, ge=0)  # T1-T4
    hysteresis_beta: float = Field(default=0.10, ge=0)  # T5
    cooldown_sessions: int = Field(default=20, ge=0)
    reissue_severity_rise: float = Field(default=0.25, ge=0)
    # -- gates
    max_snapshot_age_sessions: int = Field(default=1, ge=0)
    max_chain_age_sessions: int = Field(default=1, ge=0)
    min_return_days: int = Field(default=252, ge=20)
    # The latest complete return row may be this many calendar days before as_of.
    max_returns_staleness_days: int = Field(default=5, ge=0)
    min_hedge_notional: float = Field(default=5_000.0, ge=0)
    # -- targets
    group_min_r2: float = Field(default=0.40, ge=0, le=1)
    group_min_member_weight: float = Field(default=0.05, ge=0)
    max_suggestions: int = Field(default=3, ge=1)
    market_symbol: str = "SPY"
    cash_like_symbols: list[str] = Field(default_factory=lambda: list(DEFAULT_CASH_LIKE_SYMBOLS))
    # -- estimation
    window: int = Field(default=252, ge=20)
    min_train_obs: int = Field(default=126, ge=20)
    rolling_beta_window: int = Field(default=63, ge=10)
    beta_instability_ratio: float = Field(default=1.5, gt=1)
    min_weekly_obs: int = Field(default=26, ge=5)
    top_band: float = Field(default=0.05, ge=0)
    runners_up: int = Field(default=2, ge=0)
    min_dollar_volume: float = Field(default=20_000_000.0, ge=0)  # 20-day median
    # -- sizing
    # Largest coverage after rounding; None = 1 + HedgingConfig.sizing_tolerance.
    max_hedge_ratio: float | None = Field(default=None, gt=0)
    contract_multiplier: float = Field(default=100.0, gt=0)
    # -- options
    target_tenor_days: int = Field(default=90, gt=0)
    tenor_days_before: int = Field(default=20, ge=0)
    tenor_days_after: int = Field(default=45, ge=0)
    put_moneyness: float = Field(default=0.90, gt=0)
    spread_lower_moneyness: float = Field(default=0.80, gt=0)
    collar_call_moneyness: float = Field(default=1.10, gt=1)
    max_strike_distance: float = Field(default=0.05, ge=0)  # moneyness window for neighbours
    neighbour_strikes: int = Field(default=2, ge=0)
    max_rel_spread: float = Field(default=0.10, gt=0)
    low_price_mid: float = Field(default=1.00, ge=0)
    max_abs_spread_low_price: float = Field(default=0.10, gt=0)
    min_open_interest: int = Field(default=500, ge=0)
    oi_per_contract: int = Field(default=10, ge=0)
    max_quote_age_sessions: int = Field(default=2, ge=0)
    min_reliable_iv: float = Field(default=0.01, gt=0)
    max_reliable_iv: float = Field(default=5.0, gt=0)
    max_own_name_rows: int = Field(default=2, ge=0)
    # A candidate this close to the target (in-sample R-squared) tracks the same
    # underlying and is not a hedge (another S&P 500 fund for an S&P 500 fund).
    same_underlying_r2: float = Field(default=0.995, gt=0, le=1)
    fee_per_contract: float = Field(default=0.0, ge=0)  # your broker's commission
    dividend_change_threshold: float = Field(default=0.20, ge=0)
    long_option_full_payment_days: int = Field(default=274, gt=0)  # ~9 months, FINRA 4210(f)(2)
    claim_trigger_moneyness: float = Field(default=0.90, gt=0, lt=1)
    checkpoint_days: list[int] = Field(default_factory=lambda: [30, 90])
    # -- costs and margin
    trim_fraction: float = Field(default=1.0 / 3.0, gt=0, lt=1)
    borrow_rate: float = Field(default=0.003, ge=0)  # assumed general-collateral fee
    short_proceeds_rate: float = Field(default=0.0, ge=0)  # IBKR: 0% below 100k USD
    regt_initial: float = Field(default=1.5, ge=1)  # 12 CFR 220.12(c)(1)
    short_maintenance_pct: float = Field(default=0.30, ge=0)  # FINRA 4210(c)(3)
    short_maintenance_per_share: float = Field(default=5.0, ge=0)
    overlap_threshold: float = Field(default=0.70, gt=0, le=1)  # Treas. Reg. 1.246-5(c)(1)(iii)
    holidays: list[date] = Field(default_factory=list)  # exchange holidays for session counts


# ---------------------------------------------------------------------------
# Result models


class TriggerResult(Model):
    id: TriggerId
    value: float | None
    threshold: float
    effective_threshold: float  # lower than ``threshold`` when hysteresis applies
    fired: bool
    evaluated: bool
    detail: str | None = None  # shown to the user: the scenario title (T4), the market (T5)
    scenario_id: str | None = None  # T4: the internal id of the worst scenario


class GateResult(Model):
    id: GateId
    passed: bool
    detail: str


class HedgeTarget(Model):
    id: str  # stable across runs: "single:NVDA", "group:GOOG+NVDA", "portfolio"
    kind: TargetKind
    label: str
    source: str | None = None  # "factor:QQQ", "cluster:1", the sleeve id
    members: dict[str, float]  # symbol -> value in base currency
    value: float
    weight: float  # value / net liquidation
    risk_share: float | None = None  # sum of Euler risk shares


class TargetAssessment(Model):
    target: HedgeTarget
    triggers: list[TriggerResult]
    gates: list[GateResult]
    severity: float | None
    qualified: bool
    shown: bool
    reason: str | None = None  # why it is not qualified or not shown
    suggestion_id: str | None = None


class InstrumentMetrics(Model):
    symbol: str
    status: Literal["ok", "no_returns", "short_history", "no_price", "flat"]
    observations: int = 0
    correlation: float | None = None
    beta: float | None = None
    r_squared: float | None = None
    beta_prev: float | None = None  # fitted on the window before the test window
    he_oos: float | None = None
    weekly_beta: float | None = None
    weekly_r_squared: float | None = None
    te_ann: float | None = None
    basis_band_1sigma: float | None = None  # money, over ``horizon_days``
    horizon_days: int | None = None
    rolling_beta_min: float | None = None
    rolling_beta_max: float | None = None
    beta_unstable: bool | None = None
    dollar_volume: float | None = None
    price: float | None = None
    contract_notional: float | None = None
    k_exact: float | None = None
    coverage: float | None = None  # after rounding with the cap
    rounding_error: float | None = None  # |coverage - 1|
    passes_effectiveness: bool = False
    liquid_put_at_target: bool | None = None  # None = no chain supplied
    target_put_spread_pct: float | None = None


class ContractSizing(Model):
    notional: float
    price: float
    multiplier: float
    k_exact: float
    contracts: int
    coverage: float | None
    k_floor: int
    coverage_floor: float | None
    k_ceil: int
    coverage_ceil: float | None
    ceil_blocked: bool  # rounding up would exceed max_hedge_ratio
    capped: bool  # nearest rounding exceeded the cap, so it was rounded down


class HedgeSizing(Model):
    instrument: str
    beta: float
    target_value: float
    hedge_notional: float  # beta * target value
    shares: int  # rounded down
    share_notional: float
    contracts: ContractSizing
    exceeds_net_liquidation: bool


class DividendYield(Model):
    symbol: str
    q: float  # continuous yield used for pricing
    method: DividendMethod
    trailing_sum: float | None = None
    payments: int = 0
    annual_amount: float | None = None
    next_ex_date: date | None = None
    next_amount: float | None = None
    next_estimated: bool = True


class QuoteCheck(Model):
    passes: bool
    reasons: list[str]
    mid: float | None = None
    spread_pct: float | None = None
    min_open_interest: int


class HedgeLeg(Model):
    """One leg, for identification only: there is no order ticket."""

    symbol: str  # underlying or share symbol
    contract: str | None = None  # OCC symbol as the provider prints it
    asset: Literal["shares", "option", "fund"]
    side: Literal["long", "short", "sell_held"]
    quantity: float
    right: OptionRight | None = None
    strike: float | None = None
    expiry: date | None = None
    unit_price: float | None = None
    price_side: Literal["ask", "bid", "close"] | None = None
    multiplier: float = 1.0
    bid: float | None = None
    ask: float | None = None
    iv_mid: float | None = None
    delta: float | None = None
    open_interest: int | None = None
    spread_pct: float | None = None


class ProtectionRange(Model):
    underlier: str
    lower_price: float | None  # None = no lower bound
    upper_price: float | None
    target_move_from: float | None = None  # beta-mapped move of the target
    target_move_to: float | None = None
    both_directions: bool = False  # trim / short: also removes upside
    upside_cap_price: float | None = None  # collar / covered call


class ScenarioCell(Model):
    scenario_id: str
    status: CellStatus
    unhedged_pnl: float | None = None
    hedge_pnl: float | None = None
    total_pnl: float | None = None
    total_after_cash_cost: float | None = None  # rows that tie up cash
    mapped: list[str] = Field(default_factory=list)  # beta-mapped symbols
    missing: list[str] = Field(default_factory=list)


class TaxFlag(Model):
    id: str
    message: str  # "may apply ... discuss with a tax professional"
    citation: str
    detail: dict[str, Any] = Field(default_factory=dict)

    @field_validator("detail")
    @classmethod
    def _finite(cls, value: dict[str, Any]) -> dict[str, Any]:
        for k, v in value.items():
            if isinstance(v, float) and not math.isfinite(v):
                raise ValueError(f"detail {k} is not finite")
        return value


class OverlapResult(Model):
    fund: str
    position_value: float
    lower: float | None
    upper: float | None
    verdict: OverlapVerdict
    coverage: float | None
    partial: bool


class ClaimCondition(Model):
    type: Literal["underlier_close_le"] = "underlier_close_le"
    symbol: str
    trigger_price: float
    window_days: int


class ClaimPredictions(Model):
    scenario_pnl: dict[str, float | None]
    band_1sigma: float | None
    cost_if_no_condition: float | None
    offset_at_trigger: float | None  # hedge P&L / loss of the target if it ends at the trigger
    rn_prob_itm: float | None


class FrozenHolding(Model):
    quantity: float | None
    price: float | None
    value: float


class FrozenInputs(Model):
    target: dict[str, FrozenHolding]
    legs: list[HedgeLeg]
    underlier: str
    underlier_price: float
    beta: float | None
    te_ann: float | None
    he_oos: float | None
    risk_free: float | None
    dividend_yield: float | None
    fees: float
    chain_source: str | None
    chain_as_of: date | None
    returns_window: list[date]
    engine_version: str = ENGINE_VERSION


class HedgeClaim(Model):
    claim_id: str
    suggestion_id: str
    alt_id: str
    created_asof: date
    horizon_end: date
    checkpoints: list[date]
    frozen: FrozenInputs
    condition: ClaimCondition
    predictions: ClaimPredictions
    verification: VerificationSpec


class HedgeAlternative(Model):
    id: str
    kind: AltKind
    label: str
    status: AltStatus
    reason_code: str | None = None
    reason: str | None = None
    instrument: str | None = None
    legs: list[HedgeLeg] = Field(default_factory=list)
    hedge_notional: float | None = None
    coverage: float | None = None
    cost_today: float | None = None  # positive = paid, negative = credit received
    cost_over_horizon: float | None = None  # if nothing moves
    carry_per_year: float | None = None
    carry_pct_nav: float | None = None
    max_loss_hedge_leg: float | None = None
    max_loss_unlimited: bool = False
    protection: ProtectionRange | None = None
    capital_needed: float | None = None
    capital_freed: float | None = None
    capital_rule: str | None = None
    maintenance_margin: float | None = None
    half_spread_cost: float | None = None
    breakeven_price: float | None = None
    rn_prob_itm: float | None = None
    hedge_delta_share: float | None = None
    delta_matched_contracts: float | None = None
    decay_per_year: float | None = None  # inverse funds: fee + (L^2 - L)/2 sigma^2
    he_oos_vs_target: float | None = None  # inverse funds tested against the target
    facts: dict[str, Any] = Field(default_factory=dict)  # extra numbers the row cites
    flags: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    scenarios: list[ScenarioCell] = Field(default_factory=list)
    tax_flags: list[TaxFlag] = Field(default_factory=list)
    claim: HedgeClaim | None = None


class HedgeSuggestion(Model):
    suggestion_id: str
    created_asof: date
    engine_version: str = ENGINE_VERSION
    status: SuggestionStatus
    target: HedgeTarget
    triggers: list[TriggerResult]
    severity: float
    factor_r2: float | None
    idio_share: float | None
    instrument: InstrumentMetrics | None
    runners_up: list[InstrumentMetrics]
    candidates: list[InstrumentMetrics]
    sizing: HedgeSizing | None
    option_instrument: str | None
    contract_fallback: str | None = None  # "QQQ -> QQQM" when the smaller contract was used
    # The target is one holding that is itself a liquid fund with listed options:
    # no hedge fund is searched; the option rows are options on the holding.
    options_on_holding: bool = False
    # Why no option alternative is priced, said once, when every option row
    # failed on contract size (those rows are then left out of the table).
    options_note: str | None = None
    expiry: date | None
    horizon_days: int
    dividend_yields: list[DividendYield]
    alternatives: list[HedgeAlternative]
    overlap: list[OverlapResult]
    returns_window: list[date]
    flags: list[str]
    notes: list[str]
    disclaimer: str
    disclaimer_version: str = DISCLAIMER_VERSION


class PortfolioMeasures(Model):
    net_liquidation: float
    weights: dict[str, float]
    risk_shares: dict[str, float | None]
    volatility: float | None
    beta: float | None
    beta_covered_weight: float
    risk_window: list[date]


class HedgeReport(Model):
    as_of: date
    engine_version: str = ENGINE_VERSION
    language: Lang = "en"
    base_currency: str = "USD"
    enabled: bool
    config: HedgingConfig
    params: HedgeParams
    risk_free: float | None
    portfolio: PortfolioMeasures | None
    targets: list[TargetAssessment]
    suggestions: list[HedgeSuggestion]
    scenarios: list[HedgeScenario]
    not_evaluated: list[RiskNote]
    notes: list[RiskNote]
    disclaimer: str
    disclaimer_version: str = DISCLAIMER_VERSION


# ---------------------------------------------------------------------------
# Messages


DISCLAIMER: Text = {
    "en": "This is an analysis of possible hedging approaches computed from your data. It is "
    "not investment, tax or legal advice and not a recommendation to trade. Option and short "
    "positions can lose more than shown in scenarios. Data may be delayed or wrong.",
    "zh": "这是根据你的数据计算出的几种可能对冲方式的分析，不构成投资、税务或法律建议，"
    "也不是交易建议。期权和空头头寸的亏损可能超过情景中显示的金额。数据可能有延迟或错误。",
}

MESSAGES: dict[str, Text] = {
    # -- report notes
    "disabled": {
        "en": "Hedge analysis is turned off in the settings (hedging.enabled).",
        "zh": "设置中关闭了对冲分析（hedging.enabled）。",
    },
    "snapshot_stale": {
        "en": "The positions are from {snap}, {sessions} sessions before {as_of}; hedge "
        "suggestions need positions at most {max} session(s) old.",
        "zh": "持仓数据日期为 {snap}，比 {as_of} 早 {sessions} 个交易日；对冲分析要求持仓"
        "数据不超过 {max} 个交易日。",
    },
    "weights_from_snapshot": {
        "en": "Option positions on {symbols} ({weight} of net liquidation) are not in the "
        "weights: pass delta-adjusted weights from the exposure module to include them.",
        "zh": "{symbols} 的期权头寸（占净清算价值 {weight}）未计入权重：需要使用敞口模块的 "
        "delta 调整后权重才能计入。",
    },
    "no_returns": {
        "en": "{symbols} ({weight} of net liquidation) have no returns in the window and are "
        "left out of risk shares and betas.",
        "zh": "{symbols}（占净清算价值 {weight}）在窗口内没有收益率数据，未计入风险贡献和 beta。",
    },
    "risk_short": {
        "en": "Only {rows} complete return days (fewer than {min}); risk shares are not "
        "evaluated and trigger T3 is skipped.",
        "zh": "只有 {rows} 个完整的收益率交易日（少于 {min}）；未计算风险贡献，跳过触发条件 T3。",
    },
    "risk_partial": {
        "en": "{symbols} ({weight} of net liquidation) have fewer than {min} return days and are "
        "left out of the risk shares, which describe the rest of the book; targets that "
        "include them skip trigger T3.",
        "zh": "{symbols}（占净清算价值 {weight}）的收益率数据少于 {min} 个交易日，未计入风险"
        "贡献，风险贡献只描述其余持仓；包含它们的对象跳过触发条件 T3。",
    },
    "risk_unevaluated": {
        "en": "{symbols} ({weight} of net liquidation) are not in the risk section's numbers; "
        "targets that include them skip trigger T3.",
        "zh": "{symbols}（占净清算价值 {weight}）不在风险部分的计算结果中；包含它们的对象"
        "跳过触发条件 T3。",
    },
    "risk_report_no_vol": {
        "en": "The risk section has no portfolio volatility; risk shares may be missing.",
        "zh": "风险部分没有组合波动率，风险贡献可能缺失。",
    },
    "risk_report_no_beta": {
        "en": "The risk section has no portfolio beta to {symbol}; trigger T5 is not evaluated.",
        "zh": "风险部分没有组合对 {symbol} 的 beta；跳过触发条件 T5。",
    },
    "risk_benchmark": {
        "en": "The risk section measures beta to {benchmark}, not {symbol}; trigger T5 is not "
        "evaluated.",
        "zh": "风险部分的 beta 以 {benchmark} 为基准，而不是 {symbol}；跳过触发条件 T5。",
    },
    "beta_partial": {
        "en": "{symbols} ({weight} of net liquidation) have no beta to {market} and are left out "
        "of the portfolio beta.",
        "zh": "{symbols}（占净清算价值 {weight}）对 {market} 的 beta 无法计算，"
        "组合 beta 未计入它们。",
    },
    "beta_uncovered": {
        "en": "{symbols} ({weight} of net liquidation, more than {tol}) have no beta to "
        "{market}; the portfolio beta and trigger T5 are not evaluated.",
        "zh": "{symbols}（占净清算价值 {weight}，超过 {tol}）对 {market} 的 beta 无法计算；"
        "未计算组合 beta，跳过触发条件 T5。",
    },
    "no_market": {
        "en": "No returns for {symbol}; the portfolio beta and trigger T5 are not evaluated.",
        "zh": "没有 {symbol} 的收益率数据；未计算组合 beta，跳过触发条件 T5。",
    },
    "no_scenarios": {
        "en": "No stress scenarios were passed in: trigger T4 and the scenario columns are "
        "not evaluated.",
        "zh": "没有压力情景结果：跳过触发条件 T4，情景列未计算。",
    },
    "no_rate": {
        "en": "No risk-free rate was passed in: option implied volatilities are computed "
        "with a zero rate, and inverse-fund financing is left out.",
        "zh": "没有无风险利率：期权隐含波动率按零利率计算，反向基金的融资收益未计入。",
    },
    "target_stale_returns": {
        "en": "{label}: the latest complete return day is {last}, more than {days} days "
        "before {as_of}; not evaluated.",
        "zh": "{label}：最近一个完整的收益率交易日是 {last}，比 {as_of} 早超过 {days} 天；未评估。",
    },
    "target_short_history": {
        "en": "{label}: only {rows} complete return days for its members (fewer than {min}); "
        "not evaluated.",
        "zh": "{label}：成分的完整收益率交易日只有 {rows} 个（少于 {min}）；未评估。",
    },
    "target_missing_returns": {
        "en": "{label}: no returns for {symbols}; not evaluated.",
        "zh": "{label}：{symbols} 没有收益率数据；未评估。",
    },
    "not_shown_covered": {
        "en": "Covered by the larger target {other}, which ranks higher.",
        "zh": "已包含在排序更靠前的更大目标 {other} 中。",
    },
    "not_shown_cap": {
        "en": "Not worked out: at most {n} targets are shown per run.",
        "zh": "未展开：每次最多展示 {n} 个目标。",
    },
    "no_trigger": {"en": "No trigger fired.", "zh": "没有触发条件被满足。"},
    "base_currency": {
        "en": "The account's base currency is {currency}. Fund and option prices are in USD "
        "and this module does not convert currencies, so no hedge is worked out.",
        "zh": "账户的基础货币是 {currency}。基金和期权价格以美元计价，本模块不做货币换算，"
        "因此不计算对冲方案。",
    },
    "foreign_currency": {
        "en": "{symbols} ({weight} of net liquidation) are priced in another currency than "
        "{currency}; they are left out of the hedge targets because this module does not "
        "convert currencies.",
        "zh": "{symbols}（占净清算价值 {weight}）不以 {currency} 计价；本模块不做货币换算，"
        "因此未将其列入对冲目标。",
    },
    "g3_short": {
        "en": "the out-of-sample test needs {need} return days ({window} to test plus at least "
        "{train} to fit); only {rows} are available, so no fund could be tested",
        "zh": "样本外检验需要 {need} 个收益率交易日（检验 {window} 个，拟合至少 {train} 个）；"
        "目前只有 {rows} 个，因此无法检验任何基金",
    },
    "not_material": {
        "en": "The computed hedge ({notional}) is below the materiality floor ({floor}).",
        "zh": "计算出的对冲规模（{notional}）低于最低规模（{floor}）。",
    },
    "cooldown": {
        "en": "Shown on {issued}, {sessions} sessions ago; not repeated within {n} sessions "
        "unless the severity rises by {rise}.",
        "zh": "已于 {issued} 展示（{sessions} 个交易日前）；除非严重程度上升 {rise}，"
        "{n} 个交易日内不重复提示。",
    },
    # -- gates
    "g1": {"en": "hedging enabled", "zh": "对冲分析已开启"},
    "g2": {
        "en": "{rows} complete return days (need {min}); positions from {snap}",
        "zh": "完整收益率交易日 {rows} 个（需要 {min} 个）；持仓日期 {snap}",
    },
    "g3_pass": {
        "en": "{symbol} has out-of-sample hedge effectiveness {he} (need {min})",
        "zh": "{symbol} 的样本外对冲有效性为 {he}（需要 {min}）",
    },
    "g3_fail": {
        "en": "no liquid fund tracks this exposure well (best out-of-sample hedge "
        "effectiveness {he}, need {min})",
        "zh": "没有流动性好的基金能较好地跟踪这一敞口（最好的样本外对冲有效性为 {he}，需要 {min}）",
    },
    "g3_none": {
        "en": "no candidate fund could be evaluated",
        "zh": "没有可以评估的候选基金",
    },
    "g3_self": {
        "en": "{symbol} is itself a liquid fund with listed options; options on it are compared "
        "directly, so no other fund is needed",
        "zh": "{symbol} 本身是流动性好、有挂牌期权的基金；直接比较它自身的期权，不需要另找基金",
    },
    "candidates_same": {
        "en": "Left out of the fund candidates: {symbols}. Each is the holding itself or tracks "
        "the same underlying, so shorting it would amount to trimming, not hedging.",
        "zh": "未列入候选基金：{symbols}。它们就是该持仓本身，或跟踪同一标的，做空它们等于减持，"
        "不是对冲。",
    },
    "g4": {
        "en": "hedge notional {notional}, floor {floor}",
        "zh": "对冲名义金额 {notional}，最低规模 {floor}",
    },
    "g5_ok": {"en": "not in the cool-down period", "zh": "不在冷却期内"},
    # -- suggestion notes and flags
    "beta_unstable": {
        "en": "The rolling 63-day beta of the target to {symbol} ranged from {lo} to {hi} "
        "within the year: the hedge ratio has moved materially.",
        "zh": "目标相对 {symbol} 的 63 日滚动 beta 在一年内介于 {lo} 和 {hi} 之间：对冲比例"
        "变化较大。",
    },
    "exceeds_nav": {
        "en": "The computed hedge notional ({notional}) is larger than the whole account "
        "({nav}), because a high-beta position needs a large low-beta hedge.",
        "zh": "计算出的对冲名义金额（{notional}）超过整个账户（{nav}），因为高 beta 的持仓"
        "需要较大的低 beta 对冲。",
    },
    "rounding_outside": {
        "en": "{k} contract(s) of {symbol} = {coverage} of the computed hedge; no qualifying "
        "fund with a smaller contract fits better.",
        "zh": "{k} 张 {symbol} 合约 = 计算对冲量的 {coverage}；没有合约更小且更合适的合格基金。",
    },
    "contract_fallback": {
        "en": "Options are priced on {to} instead of {frm}: {reason}.",
        "zh": "期权按 {to} 而不是 {frm} 计价：{reason}。",
    },
    "fallback_rounding": {
        "en": "one {frm} contract would be {coverage} of the computed hedge",
        "zh": "一张 {frm} 合约相当于计算对冲量的 {coverage}",
    },
    "fallback_liquidity": {
        "en": "no {frm} put near the target strike passes the liquidity filter",
        "zh": "{frm} 在目标行权价附近没有通过流动性筛选的看跌期权",
    },
    "chain_stale": {
        "en": "The option chain for {symbol} is from {chain}, more than {max} session(s) "
        "before {as_of}; options on it are not priced.",
        "zh": "{symbol} 的期权链日期为 {chain}，比 {as_of} 早超过 {max} 个交易日；不对其期权计价。",
    },
    "no_expiry": {
        "en": "No {symbol} expiry between {lo} and {hi} days was supplied.",
        "zh": "未提供 {symbol} 在 {lo} 到 {hi} 天之间到期的期权链。",
    },
    "dividend_forward": {
        "en": "{symbol}: the last dividend differs from the one before by more than {pct}; "
        "the dividend yield uses the forward rate (last payment x {n}).",
        "zh": "{symbol}：最近一次分红与前一次相差超过 {pct}；股息率按前瞻口径计算（最近一次"
        "分红 x {n}）。",
    },
    "dividend_missing": {
        "en": "{symbol}: no dividend history was supplied; the dividend yield is taken as "
        "zero, which overstates put values slightly for a payer.",
        "zh": "{symbol}：未提供分红记录；股息率按零计算，对派息标的会略微高估看跌期权价值。",
    },
    "european_iv": {
        "en": "Implied volatility comes from the European Black-Scholes-Merton formula; for "
        "puts near or in the money the American early-exercise premium makes it slightly "
        "high.",
        "zh": "隐含波动率按欧式 Black-Scholes-Merton 公式计算；对接近或处于价内的看跌期权，"
        "美式提前行权溢价会使其略微偏高。",
    },
    "scenarios_at_expiry": {
        "en": "Scenario results are evaluated at the option expiry with intrinsic values; "
        "beta-mapped symbols are listed per cell.",
        "zh": "情景结果按期权到期时的内在价值计算；经 beta 映射的标的在每个单元格中列出。",
    },
    "ranked_by_regression": {
        "en": "The instrument is ranked by out-of-sample regression fit; the scenario "
        "results of the runners-up can still be better in a given scenario.",
        "zh": "对冲工具按样本外回归拟合度排序；在某个具体情景中，备选工具的结果仍可能更好。",
    },
    # -- alternative labels
    "alt.unhedged": {"en": "No hedge", "zh": "不对冲"},
    "alt.trim": {"en": "Selling {pct} of the shares held", "zh": "卖出所持股份的 {pct}"},
    "alt.short_etf": {
        "en": "{symbol} short position, {n} shares",
        "zh": "{symbol} 空头头寸，{n} 股",
    },
    "alt.inverse_fund": {
        "en": "{symbol} ({lev}x daily inverse fund), comparison only",
        "zh": "{symbol}（{lev} 倍每日反向基金），仅作对比",
    },
    "alt.put": {
        "en": "{symbol} {strike} put, {expiry}, {k} contract(s)",
        "zh": "{symbol} {strike} 看跌期权（put），{expiry} 到期，{k} 张",
    },
    "alt.put_spread": {
        "en": "{symbol} {k1}/{k2} put spread, {expiry}, {k} contract(s)",
        "zh": "{symbol} {k1}/{k2} 看跌价差（put spread），{expiry} 到期，{k} 张",
    },
    "alt.collar": {
        "en": "{symbol} collar {kp}/{kc}, {expiry}, on {shares} shares",
        "zh": "{symbol} 领口策略（collar）{kp}/{kc}，{expiry} 到期，覆盖 {shares} 股",
    },
    "alt.short_etf_generic": {"en": "Fund short position", "zh": "基金空头头寸"},
    "alt.put_generic": {"en": "{symbol} put", "zh": "{symbol} 看跌期权（put）"},
    "alt.put_spread_generic": {
        "en": "{symbol} put spread",
        "zh": "{symbol} 看跌价差（put spread）",
    },
    "alt.put_fund": {"en": "Fund put", "zh": "基金看跌期权（put）"},
    "alt.put_spread_fund": {"en": "Fund put spread", "zh": "基金看跌价差（put spread）"},
    "alt.collar_generic": {"en": "{symbol} collar", "zh": "{symbol} 领口策略（collar）"},
    "alt.covered_call_generic": {
        "en": "{symbol} covered call",
        "zh": "{symbol} 备兑看涨（covered call）",
    },
    "alt.covered_call": {
        "en": "{symbol} covered call {kc}, {expiry}, on {shares} shares",
        "zh": "{symbol} 备兑看涨（covered call）{kc}，{expiry} 到期，覆盖 {shares} 股",
    },
    # -- alternative status reasons
    "reason.short_not_allowed": {
        "en": "Not shown: needs a margin account that allows short sales. Turn on "
        "hedging.allow_short_etf if yours does.",
        "zh": "未展示：需要允许卖空的保证金账户。如账户允许，可开启 hedging.allow_short_etf。",
    },
    "reason.options_not_allowed": {
        "en": "Not shown: options are turned off (hedging.allow_options).",
        "zh": "未展示：期权已关闭（hedging.allow_options）。",
    },
    "reason.no_instrument": {
        "en": "Not evaluated: no fund passed the hedge-effectiveness test.",
        "zh": "未评估：没有基金通过对冲有效性检验。",
    },
    "reason.no_price": {
        "en": "Not evaluated: no price for {symbol}.",
        "zh": "未评估：没有 {symbol} 的价格。",
    },
    "reason.trim_no_shares": {
        "en": "Not evaluated: no shares are held directly (the exposure comes from options).",
        "zh": "未评估：没有直接持有的股份（敞口来自期权）。",
    },
    "reason.zero_shares": {
        "en": "Not evaluated: one share of {symbol} ({price}) is more than the computed hedge.",
        "zh": "未评估：一股 {symbol}（{price}）已超过计算出的对冲量。",
    },
    "reason.zero_contracts": {
        "en": "Not priced: {part}.",
        "zh": "未计价：{part}。",
    },
    "part.contract_over_hedge": {
        "en": "one {symbol} option contract covers {mult} shares worth {notional}, more than "
        "{cap} of the computed hedge ({hedge})",
        "zh": "一张 {symbol} 期权合约对应 {mult} 股，价值 {notional}，"
        "超过计算对冲量（{hedge}）的 {cap}",
    },
    "part.contract_over_position": {
        "en": "one {symbol} option contract covers {mult} shares and the position is {shares} "
        "shares",
        "zh": "一张 {symbol} 期权合约对应 {mult} 股，而持仓只有 {shares} 股",
    },
    "part.lot_too_small": {
        "en": "only {shares} {symbol} shares are free to back calls, fewer than the {mult} one "
        "option contract covers",
        "zh": "可用于备兑的 {symbol} 只有 {shares} 股，少于一张期权合约对应的 {mult} 股",
    },
    "options_unpriced": {
        "en": "No option alternative is priced: {parts}.",
        "zh": "没有可计价的期权方案：{parts}。",
    },
    "reason.no_chain": {
        "en": "Not evaluated: no usable option chain for {symbol}.",
        "zh": "未评估：没有可用的 {symbol} 期权链。",
    },
    "reason.quote_unreliable": {
        "en": "Not quoted: no {symbol} option near the target strike has a reliable quote "
        "({reasons}).",
        "zh": "没有报价：{symbol} 在目标行权价附近没有可靠的期权报价（{reasons}）。",
    },
    "reason.quotes_inconsistent": {
        "en": "Not quoted: the {symbol} quotes give a non-positive spread debit, so they are "
        "not consistent.",
        "zh": "没有报价：{symbol} 的报价使价差成本不为正，报价前后不一致。",
    },
    "reason.lot_too_small": {
        "en": "Not possible: {shares} shares of {symbol} are free to cover calls; 100 are "
        "needed per contract.",
        "zh": "无法构建：{symbol} 可用于备兑的股数为 {shares}，每张合约需要 100 股。",
    },
    "reason.naked": {
        "en": "Refused: a leg would be a short option not covered by held shares or a long option.",
        "zh": "拒绝：有一条腿是没有持股或多头期权覆盖的卖出期权。",
    },
    "reason.over_cap": {
        "en": "Refused: the hedge notional is above {cap} of the computed hedge.",
        "zh": "拒绝：对冲名义金额超过计算对冲量的 {cap}。",
    },
    "reason.over_budget": {
        "en": "Carry of {carry} per year is above the configured budget of {budget} "
        "({pct} of net liquidation).",
        "zh": "每年持有成本 {carry} 超过设置的预算 {budget}（净清算价值的 {pct}）。",
    },
    "reason.no_inverse_returns": {
        "en": "Not tested against the target: no returns for {symbol}.",
        "zh": "未针对目标检验：没有 {symbol} 的收益率数据。",
    },
    "reason.inverse_comparison": {
        "en": "Comparison only. FINRA Regulatory Notice 09-31: leveraged and inverse funds "
        "reset daily and are typically unsuitable for retail investors who plan to hold them "
        "longer than one trading session. Decay versus a static short: {decay} per year.",
        "zh": "仅作对比。FINRA 监管通告 09-31：杠杆和反向基金每日重置，通常不适合计划持有"
        "超过一个交易日的散户投资者。相对静态空头的损耗：每年 {decay}。",
    },
    # -- row notes
    "note.trim": {
        "en": "Spread and commission are not included; selling realizes gains or losses.",
        "zh": "未计入买卖价差和佣金；卖出会实现盈亏。",
    },
    "note.trim_not_held": {
        "en": "{symbols}: no shares held directly (the exposure comes from options), so "
        "nothing is sold there.",
        "zh": "{symbols}：没有直接持有的股份（敞口来自期权），因此这部分不卖出。",
    },
    "note.short_carry": {
        "en": "Carry = dividends paid ({q}) + assumed borrow fee ({borrow}) - interest on "
        "proceeds ({proceeds}) per year; the borrow fee is an assumption.",
        "zh": "持有成本 = 需支付的分红（{q}）+ 假设的借券费（{borrow}）- 卖空所得利息"
        "（{proceeds}），按年计；借券费为假设值。",
    },
    "note.inverse_fee_unknown": {
        "en": "The expense ratio of {symbol} is not verified and is taken as zero, so the "
        "decay is understated.",
        "zh": "{symbol} 的费率未经核实，按零计算，因此损耗被低估。",
    },
    "note.inverse_vol_assumed": {
        "en": "Path volatility {vol} (realized, one year) is assumed where a scenario gives none.",
        "zh": "情景未给出路径波动率时，假设为 {vol}（一年已实现波动率）。",
    },
    "note.inverse_margin": {
        "en": "Cash account: the full amount is tied up. In a margin account FINRA RN 09-53 "
        "sets maintenance at 25% x {lev} for a long position; brokers may require more.",
        "zh": "现金账户需全额占用资金。在保证金账户中，FINRA RN 09-53 规定多头维持保证金为 "
        "25% x {lev}；券商可能要求更高。",
    },
    "note.long_option_margin": {
        "en": "Expires in more than nine months: up to 75% of the market value may be "
        "financed under FINRA 4210(f)(2).",
        "zh": "到期时间超过九个月：按 FINRA 4210(f)(2)，最多可融资市值的 75%。",
    },
    "note.collar_uncovered": {
        "en": "{n} shares of {symbol} are outside the collar and stay unprotected.",
        "zh": "{symbol} 有 {n} 股不在领口策略内，仍无保护。",
    },
    "note.early_assignment": {
        "en": "The short call's time value ({extrinsic}) is below the next dividend "
        "({dividend}, ex-date about {ex}); early assignment before the ex-date is possible.",
        "zh": "卖出看涨期权的时间价值（{extrinsic}）低于下一次分红（{dividend}，除息日约为 "
        "{ex}）；除息日前可能被提前指派。",
    },
    "note.covered_call_floor": {
        "en": "No floor: the premium ({premium} per share, {pct} of the price) only cushions "
        "the first part of a decline.",
        "zh": "没有下限保护：权利金（每股 {premium}，占价格的 {pct}）只能缓冲最初一段下跌。",
    },
    "note.put_spread_gap": {
        "en": "No protection below {k2}.",
        "zh": "低于 {k2} 后没有保护。",
    },
    "note.rn_prob": {
        "en": "Probability of finishing in the money is market-implied (risk-neutral), not a "
        "forecast.",
        "zh": "到期处于价内的概率是市场隐含的（风险中性）概率，不是预测。",
    },
    # -- findings
    "finding.title": {
        "en": "{label}: {weight} of the account; hedge alternatives compared",
        "zh": "{label}：占账户 {weight}，对冲方案比较",
    },
    "finding.triggers": {"en": "What triggered this: {items}.", "zh": "触发原因：{items}。"},
    "trigger.T1": {
        "en": "single holding at {value} of net liquidation (threshold {threshold})",
        "zh": "单一持仓占净清算价值 {value}（阈值 {threshold}）",
    },
    "trigger.T2": {
        "en": "group at {value} of net liquidation (threshold {threshold})",
        "zh": "持仓组合占净清算价值 {value}（阈值 {threshold}）",
    },
    "trigger.T3": {
        "en": "{value} of portfolio variance (threshold {threshold})",
        "zh": "占组合方差的 {value}（阈值 {threshold}）",
    },
    "trigger.T4": {
        "en": 'loss of {value} of net liquidation in scenario "{scenario}" (threshold {threshold})',
        "zh": "在“{scenario}”情景中亏损净清算价值的 {value}（阈值 {threshold}）",
    },
    "trigger.T5": {
        "en": "portfolio beta to {market} of {value} (threshold {threshold})",
        "zh": "组合相对 {market} 的 beta 为 {value}（阈值 {threshold}）",
    },
    "finding.coverable": {
        "en": "A hedge with {symbol} could cover about {r2} of this position's daily "
        "variance; the other {idio} is specific to the holdings and is reachable only by "
        "trimming or by options on the names themselves. Even if sized exactly, the hedged "
        "position can differ from the hedge by about {band} over {days} days in a typical "
        "(1σ) case.",
        "zh": "用 {symbol} 对冲大约可以覆盖该持仓日波动方差的 {r2}；其余 {idio} 属于个股"
        "特有风险，只能通过减持或个股期权降低。即使规模完全匹配，对冲后的持仓与对冲工具在 "
        "{days} 天内的典型（1σ）偏差约为 {band}。",
    },
    "finding.no_oos": {
        "en": "The return history is too short for the out-of-sample hedge-effectiveness "
        "test, so no fund is evaluated and only trimming and options on the held names are "
        "compared.",
        "zh": "收益率历史太短，无法进行样本外对冲有效性检验，因此未评估基金，只比较减持和"
        "持有个股的期权。",
    },
    "finding.no_instrument": {
        "en": "No liquid fund tracks this exposure well, so only trimming and options on the "
        "held names are compared.",
        "zh": "没有流动性好的基金能较好地跟踪这一敞口，因此只比较减持和持有个股的期权。",
    },
    "finding.options_on_holding": {
        "en": "{symbol} is itself a liquid fund with listed options, so the alternatives are "
        "trimming it and options on {symbol} itself; no other fund is used as a hedge.",
        "zh": "{symbol} 本身是流动性好、有挂牌期权的基金，因此比较的是减持和 {symbol} 自身的"
        "期权，不另用其他基金对冲。",
    },
    "finding.alternatives": {
        "en": "The table compares these alternatives:",
        "zh": "下表比较了这些方案：",
    },
    "finding.alt_line": {
        "en": "- {label}: {cost}; {scenario}",
        "zh": "- {label}：{cost}；{scenario}",
    },
    "finding.cost_pay": {
        "en": "costs about {amount} today at executable prices",
        "zh": "按可成交价格今天约需 {amount}",
    },
    "finding.cost_credit": {
        "en": "brings in about {amount} today at executable prices",
        "zh": "按可成交价格今天约收入 {amount}",
    },
    "finding.cost_none": {
        "en": "no upfront cost (carry about {carry} per year)",
        "zh": "无前期成本（每年持有成本约 {carry}）",
    },
    "finding.cost_trim": {
        "en": "frees about {amount} of capital",
        "zh": "约释放 {amount} 资金",
    },
    "finding.scenario": {
        "en": 'in scenario "{scenario}" the computed result is {total} versus {unhedged} unhedged',
        "zh": "在“{scenario}”情景中计算结果为 {total}，不对冲为 {unhedged}",
    },
    "finding.no_scenario": {
        "en": "no scenario result",
        "zh": "没有情景结果",
    },
    "finding.not_shown": {"en": "Not shown: {items}.", "zh": "未展示：{items}。"},
    "finding.tax": {
        "en": "{n} tax flag(s) may apply to these alternatives; discuss them with a tax "
        "professional.",
        "zh": "这些方案可能涉及 {n} 项税务提示；请与税务专业人士讨论。",
    },
    "finding.check": {
        "en": "How this will be checked later: {statement}",
        "zh": "之后如何检验：{statement}",
    },
    "claim.statement": {
        "en": "{symbol} closes at or below {price} on some day by {end}; the alternatives' "
        "results are then measured against their frozen predictions.",
        "zh": "{symbol} 在 {end} 前某日收盘价不高于 {price}；届时将各方案的结果与冻结的预测对比。",
    },
}

# Tax flags (research 4.5): flags only, never conclusions.
TAX_TEXT: dict[str, tuple[Text, str]] = {
    "tax.constructive_sale": (
        {
            "en": "A short position in the same or substantially identical property as an "
            "appreciated holding may be treated as a constructive sale (gain recognized as if "
            "sold). Discuss with a tax professional.",
            "zh": "对已有浮盈的持仓做空相同或实质相同的资产，可能被视为推定出售（按出售确认"
            "收益）。请与税务专业人士讨论。",
        },
        "IRC §1259(c)(1)(A); Pub 550 (2025 edition)",
    ),
    "tax.constructive_sale_inverse": (
        {
            "en": "An inverse fund on an index fund you hold with a gain is not literally a "
            "short sale of the same property, but it may raise a §1259(c)(1)(E) question. "
            "Discuss with a tax professional.",
            "zh": "对有浮盈的指数基金持仓买入反向基金，字面上不是对相同资产的卖空，但可能涉及 "
            "§1259(c)(1)(E) 的问题。请与税务专业人士讨论。",
        },
        "IRC §1259(c)(1)(E); no final regulations",
    ),
    "tax.closed_transaction_exception": (
        {
            "en": "If the hedge is open at year end or closed during the year, the "
            "closed-transaction exception (closed by the 30th day after year end, then 60 days "
            "unhedged) may matter. Discuss with a tax professional.",
            "zh": "如果对冲在年末仍未平仓或在年内平仓，可能涉及已平仓交易例外（年末后第 30 天"
            "前平仓，随后 60 天不对冲）。请与税务专业人士讨论。",
        },
        "IRC §1259(c)(3)",
    ),
    "tax.short_term_gain_on_short": (
        {
            "en": "Shorting while holding substantially identical property for one year or "
            "less may make the gain short-term. Discuss with a tax professional.",
            "zh": "在持有实质相同资产不满一年时做空，收益可能被视为短期。请与税务专业人士讨论。",
        },
        "IRC §1233(b)(1)",
    ),
    "tax.straddle_same_stock": (
        {
            "en": "Options on a stock you hold may form a straddle (offsetting positions). "
            "Discuss with a tax professional.",
            "zh": "持有股票的同时持有该股票的期权，可能构成跨式（相互抵消的头寸）。"
            "请与税务专业人士讨论。",
        },
        "IRC §1092(c), §1092(d)(3)",
    ),
    "tax.straddle_loss_deferral": (
        {
            "en": "In a straddle, a loss may be allowed only to the extent it exceeds the "
            "unrecognized gain in the offsetting position. Discuss with a tax professional.",
            "zh": "在跨式中，亏损可能只能在超过对冲头寸未实现收益的部分内扣除。"
            "请与税务专业人士讨论。",
        },
        "IRC §1092(a)(1)(A)",
    ),
    "tax.holding_period_suspended": (
        {
            "en": "The holding period of stock held one year or less may stop running while "
            "the offsetting position is open. Discuss with a tax professional.",
            "zh": "持有不满一年的股票，在对冲头寸存续期间持有期可能暂停计算。请与税务专业人士"
            "讨论。",
        },
        "Treas. Reg. §1.1092(b)-2T(a); IRC §1092(f)(2)",
    ),
    "tax.put_as_short_sale": (
        {
            "en": "Buying a put on stock held one year or less may be treated as a short sale "
            "and restart the holding period. Discuss with a tax professional.",
            "zh": "对持有不满一年的股票买入看跌期权，可能被视为卖空并重新计算持有期。"
            "请与税务专业人士讨论。",
        },
        "IRC §1233(b); Pub 550 (2025 edition)",
    ),
    "tax.qualified_dividend_days": (
        {
            "en": "Days on which your risk of loss is diminished may not count toward the "
            "qualified-dividend holding period. Discuss with a tax professional.",
            "zh": "风险被降低的天数可能不计入合格股息的持有期。请与税务专业人士讨论。",
        },
        "IRC §246(c)(4); Pub 550 (2025 edition)",
    ),
    "tax.carrying_costs_capitalized": (
        {
            "en": "Interest and carrying charges allocable to a straddle may have to be added "
            "to basis instead of deducted. Discuss with a tax professional.",
            "zh": "与跨式相关的利息和持有费用可能需要计入成本而不能扣除。请与税务专业人士讨论。",
        },
        "IRC §263(g); Pub 550 (2025 edition)",
    ),
    "tax.qcc": (
        {
            "en": "Whether this call is a qualified covered call was computed from the listed "
            "strikes (detail); a qualified covered call is outside the straddle rules. Discuss "
            "with a tax professional.",
            "zh": "已根据挂牌行权价计算该看涨期权是否属于合格备兑看涨（见明细）；合格备兑看涨"
            "不适用跨式规则。请与税务专业人士讨论。",
        },
        "IRC §1092(c)(4)(B)-(D), (G)",
    ),
    "tax.collar_is_straddle": (
        {
            "en": "The put leg of a collar may make it a straddle; the covered-call exception "
            "covers only the call. Discuss with a tax professional.",
            "zh": "领口策略中的看跌期权可能使其构成跨式；备兑看涨例外只适用于看涨部分。"
            "请与税务专业人士讨论。",
        },
        "IRC §1092(c)(4)(A)-(B) (interpretation)",
    ),
    "tax.collar_band_narrow": (
        {
            "en": "A narrow collar may raise a constructive-sale question; there are no final "
            "regulations. Discuss with a tax professional.",
            "zh": "区间较窄的领口策略可能涉及推定出售问题；目前没有最终法规。请与税务专业人士"
            "讨论。",
        },
        "IRC §1259(c)(1)(E); no final regulations",
    ),
    "tax.etf_overlap_straddle": (
        {
            "en": "A fund hedge can be 'substantially similar or related property' if its "
            "holdings overlap your stocks by 70% or more; the overlap was computed (detail), "
            "the anti-abuse rule was not evaluated. Discuss with a tax professional.",
            "zh": "如果基金持仓与你的股票重叠达到 70% 或以上，基金对冲可能属于"
            "“实质相似或相关资产”；已计算重叠比例（见明细），未评估反滥用规则。"
            "请与税务专业人士讨论。",
        },
        "Treas. Reg. §1.1092(d)-2(a), §1.246-5(c)(1)(iii)",
    ),
    "tax.wash_sale": (
        {
            "en": "Selling a lot at a loss may be a wash sale if the same stock, or a call or "
            "other option to acquire it, is bought within 30 days before or after. Discuss "
            "with a tax professional.",
            "zh": "如果在亏损卖出前后 30 天内买入相同股票或可获得该股票的看涨期权等，可能构成"
            "洗售（wash sale）。请与税务专业人士讨论。",
        },
        "IRC §1091(a); Pub 550 (2025 edition)",
    ),
    "tax.lots_unknown": (
        {
            "en": "Tax-lot dates are missing for {symbols}; holding-period flags could not be "
            "evaluated. Discuss with a tax professional.",
            "zh": "{symbols} 缺少税务批次日期；无法评估与持有期相关的提示。请与税务专业人士讨论。",
        },
        "",
    ),
}

# Patterns that never appear in text written by this module (research 7.2).
BANNED_PATTERNS: tuple[str, ...] = (
    r"\byou should\b",
    r"\bwe recommend\b",
    r"(?:^|[.!?]\s+|\n-?\s*)(buy|sell|short|write)\b",
    r"\bguarantee",
    r"\bsafe\b",
    r"\brisk-free\b",
    r"\bwill (fall|rise|drop)\b",
)


def wording_violations(text: str) -> list[str]:
    """Banned patterns found in ``text`` (case-insensitive), for the neutral-
    wording rule: analysis of options, never an instruction or a prediction."""
    return [p for p in BANNED_PATTERNS if re.search(p, text, flags=re.IGNORECASE)]


# ---------------------------------------------------------------------------
# Small pure helpers (also used by tests and other modules)


def _f(value: float | None) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def continuous_rate(rate: RateInput) -> float:
    """Continuously compounded rate. A T-bill discount yield ``d`` with ``n``
    days to maturity has price ``1 - d n / 360`` and continuous rate
    ``-ln(price) / (n / 365)`` (3.90% -> 3.974%)."""
    if rate.convention == "continuous":
        return rate.value
    if rate.convention == "annual":
        if rate.value <= -1:
            raise ValueError("annual rate must be above -100%")
        return math.log1p(rate.value)
    price = 1.0 - rate.value * rate.days / 360.0
    if price <= 0:
        raise ValueError("discount yield too large for its maturity")
    return -math.log(price) / (rate.days / DAYS_PER_YEAR)


def sessions_between(start: date, end: date, holidays: Iterable[date] = ()) -> int:
    """Trading sessions after ``start`` up to and including ``end`` (weekdays
    minus ``holidays``); 0 when ``end <= start``."""
    if end <= start:
        return 0
    hol = [np.datetime64(d, "D") for d in holidays]
    return int(
        np.busday_count(
            np.datetime64(start + timedelta(days=1), "D"),
            np.datetime64(end + timedelta(days=1), "D"),
            holidays=hol,
        )
    )


def is_standard_monthly(expiry: date, holidays: Iterable[date] = ()) -> bool:
    """Third Friday of the month, or the Thursday before it when that Friday is
    an exchange holiday."""
    first = expiry.replace(day=1)
    third_friday = first + timedelta(days=(4 - first.weekday()) % 7 + 14)
    if expiry == third_friday:
        return True
    return third_friday in set(holidays) and expiry == third_friday - timedelta(days=1)


def size_contracts(
    notional: float, price: float, multiplier: float = 100.0, max_ratio: float = 1.10
) -> ContractSizing:
    """Notional-matched contract count: ``k_exact = notional / (multiplier *
    price)``, rounded to the nearest whole contract, or down when the nearest
    would exceed ``max_ratio`` of the computed hedge."""
    if price <= 0 or multiplier <= 0:
        raise ValueError("price and multiplier must be positive")
    k_exact = max(notional, 0.0) / (multiplier * price)

    def cov(k: int) -> float | None:
        return k / k_exact if k_exact > 0 else None

    k_floor = math.floor(k_exact + _EPS)
    k_ceil = math.ceil(k_exact - _EPS)
    k = math.floor(k_exact + 0.5)
    capped = False
    if k_exact > 0 and k / k_exact > max_ratio + _EPS:
        k, capped = k_floor, True
    ceil_cov = cov(k_ceil)
    return ContractSizing(
        notional=notional,
        price=price,
        multiplier=multiplier,
        k_exact=k_exact,
        contracts=int(k),
        coverage=cov(int(k)),
        k_floor=int(k_floor),
        coverage_floor=cov(int(k_floor)),
        k_ceil=int(k_ceil),
        coverage_ceil=ceil_cov,
        ceil_blocked=bool(ceil_cov is not None and ceil_cov > max_ratio + _EPS),
        capped=capped,
    )


def inverse_fund_ratio(
    move: float, leverage: float, vol: float, t: float, rf: float = 0.0, fee: float = 0.0
) -> float:
    """``V_T / V_0`` of a daily-reset fund under the lognormal approximation:
    ``(1 + move)^L * exp(-(L^2 - L)/2 * vol^2 * t) * exp(((1 - L) rf - fee) t)``."""
    if move <= -1:
        raise ValueError("move must be above -100%")
    drag = math.exp(-(leverage * leverage - leverage) / 2.0 * vol * vol * t)
    financing = math.exp(((1.0 - leverage) * rf - fee) * t)
    return (1.0 + move) ** leverage * drag * financing


def inverse_decay_per_year(leverage: float, vol: float, fee: float = 0.0) -> float:
    """Decay versus a frictionless static position, per unit of fund value and
    year: ``fee + (L^2 - L)/2 * vol^2``."""
    return fee + (leverage * leverage - leverage) / 2.0 * vol * vol


def daily_reset_return(leverage: float, levels: Sequence[float]) -> float:
    """Return of an ideal daily-reset fund (no fee, no financing) over a path of
    index levels (FINRA RN 09-31: -1x on 100 -> 110 -> 100 loses 1.82%)."""
    value = 1.0
    for prev, cur in zip(levels, levels[1:], strict=False):
        value *= 1.0 + leverage * (cur / prev - 1.0)
    return value - 1.0


def dividend_yield(
    symbol: str,
    actions: Sequence[CorporateAction] | None,
    spot: float,
    as_of: date,
    change_threshold: float = 0.20,
) -> DividendYield:
    """Continuous dividend yield from cash dividends with ex-dates in
    ``(as_of - 365 days, as_of]``. When the last payment differs from any
    earlier payment in the window by more than ``change_threshold``, the
    forward rate ``last payment x number of payments in the window`` is used
    instead. Also projects the next
    ex-date (an announced or estimated future one if supplied, else the last
    ex-date plus the median gap) for the early-assignment check."""
    sym = symbol.upper()
    if actions is None:
        return DividendYield(symbol=sym, q=0.0, method="not_supplied")
    divs = sorted(
        (
            a
            for a in actions
            if a.kind is CorporateActionKind.DIVIDEND and a.amount is not None and a.amount > 0
        ),
        key=lambda a: a.ex_date,
    )
    past = [a for a in divs if a.ex_date <= as_of and not a.estimated]
    future = [a for a in divs if a.ex_date > as_of]
    start = as_of - timedelta(days=365)
    trailing = [a for a in past if a.ex_date > start]
    total = float(sum(a.amount or 0.0 for a in trailing))
    n = len(trailing)
    method: DividendMethod = "trailing" if n else "none"
    annual = total
    if n >= 2:
        # A change anywhere in the window, not only between the last two
        # payments: after a raise the trailing sum understates the forward rate
        # until a full year at the new rate has passed (for example 0.39
        # trailing vs 0.48 forward with the last two payments equal).
        last = trailing[-1].amount or 0.0
        changed = any(
            (a.amount or 0.0) > 0 and abs(last / (a.amount or 1.0) - 1.0) > change_threshold
            for a in trailing[:-1]
        )
        if changed:
            annual = last * n
            method = "forward"
    next_ex: date | None = None
    next_amount: float | None = None
    estimated = True
    if future:
        next_ex, next_amount, estimated = future[0].ex_date, future[0].amount, future[0].estimated
    elif len(past) >= 2:
        recent = past[-5:]
        gaps = [(b.ex_date - a.ex_date).days for a, b in zip(recent, recent[1:], strict=False)]
        gap = int(np.median(gaps))
        if gap > 0:
            next_ex = past[-1].ex_date + timedelta(days=gap)
            while next_ex <= as_of:
                next_ex += timedelta(days=gap)
            next_amount = past[-1].amount
    q = annual / spot if spot > 0 else 0.0
    return DividendYield(
        symbol=sym,
        q=q,
        method=method,
        trailing_sum=total,
        payments=n,
        annual_amount=annual,
        next_ex_date=next_ex,
        next_amount=next_amount,
        next_estimated=estimated,
    )


def lowest_qualified_benchmark(
    strikes: Iterable[float], price: float, days_to_expiry: int, strike: float
) -> float | None:
    """Lowest qualified bench mark of IRC §1092(c)(4)(D) for a call at
    ``strike``: the highest listed strike below the applicable price (the
    second highest when more than 90 days to expiry and the strike is above
    50); never below 85% of the price when the price is at most 25, and never
    below ``price - 10`` when the price is at most 150. ``price`` is the prior
    close (the opening-price rule of (G) is not evaluated)."""
    below = sorted(k for k in strikes if k < price - _EPS)
    lqb: float | None = None
    if below:
        if days_to_expiry > 90 and strike > 50 and len(below) >= 2:
            lqb = below[-2]
        else:
            lqb = below[-1]
    if price <= 25:
        lqb = max(lqb or 0.0, 0.85 * price)
    if price <= 150:
        lqb = max(lqb or 0.0, price - 10.0)
    return lqb


def etf_overlap(
    fund: str,
    position_value: float,
    holdings: HoldingsSnapshot | None,
    held_values: Mapping[str, float],
    threshold: float = 0.70,
) -> OverlapResult:
    """Overlap test of Treas. Reg. §1.246-5(c)(1)(iii): the subportfolio is
    ``sum over held stocks of min(value held, fund weight x position value)``,
    and the ratio is subportfolio / position value. With a partial holdings
    list the ratio is a range: unlisted held names can add at most the
    uncovered weight, each at most the smallest listed weight."""
    if holdings is None or position_value <= 0:
        return OverlapResult(
            fund=fund,
            position_value=position_value,
            lower=None,
            upper=None,
            verdict="not_evaluated",
            coverage=None,
            partial=False,
        )
    listed: dict[str, float] = {}
    for h in holdings.holdings:
        if h.ticker:
            listed[h.ticker.upper()] = listed.get(h.ticker.upper(), 0.0) + h.weight
    held = {s.upper(): v for s, v in held_values.items() if v > 0}
    sub = sum(min(v, listed[s] * position_value) for s, v in held.items() if s in listed)
    lower = sub / position_value
    gap = max(0.0, 1.0 - holdings.coverage)
    partial = gap > 0.005 or holdings.provenance.has(Flag.PARTIAL)
    upper = lower
    unlisted = [s for s in held if s not in listed]
    if partial and unlisted:
        cap_each = min(listed.values()) if listed else gap
        extra = sum(min(held[s] / position_value, cap_each) for s in unlisted)
        upper = lower + min(gap, extra)
    if upper < threshold:
        verdict: OverlapVerdict = "likely_not_met"
    elif lower >= threshold:
        verdict = "may_be_met"
    else:
        verdict = "undetermined"
    return OverlapResult(
        fund=fund,
        position_value=position_value,
        lower=lower,
        upper=upper,
        verdict=verdict,
        coverage=holdings.coverage,
        partial=partial,
    )


def check_quote(
    quote: OptionQuote,
    contracts: int,
    as_of: date,
    params: HedgeParams | None = None,
) -> QuoteCheck:
    """Liquidity filter of research 5.6: positive bid, spread at most 10% of the
    mid (or 0.10 when the mid is below 1.00), open interest at least
    ``max(500, 10 x contracts)``, a trade within the last 2 sessions, a standard
    100-share contract and no unreliable / stale flag from the provider."""
    p = params or HedgeParams()
    reasons: list[str] = []
    mid = spread_pct = None
    bid, ask = quote.bid, quote.ask
    if bid is None or bid <= 0:
        reasons.append("no_bid")
    if ask is None or ask <= 0:
        reasons.append("no_ask")
    if bid is not None and ask is not None and bid > 0 and ask > 0:
        if ask < bid:
            reasons.append("crossed")
        else:
            mid = (bid + ask) / 2.0
            spread = ask - bid
            spread_pct = spread / mid
            if mid < p.low_price_mid:
                ok = spread <= p.max_abs_spread_low_price + _EPS
            else:
                ok = spread_pct <= p.max_rel_spread + _EPS
            if not ok:
                reasons.append("wide_spread")
    min_oi = max(p.min_open_interest, p.oi_per_contract * max(contracts, 0))
    if quote.open_interest is None or quote.open_interest < min_oi:
        reasons.append("low_open_interest")
    if quote.last_trade is None:
        reasons.append("no_last_trade")
    else:
        ts = quote.last_trade
        traded = (ts if ts.tzinfo else ts.replace(tzinfo=UTC)).astimezone(EXCHANGE_TZ).date()
        if sessions_between(traded, as_of, p.holidays) > p.max_quote_age_sessions:
            reasons.append("stale_trade")
    if abs(quote.multiplier - p.contract_multiplier) > _EPS:
        reasons.append("non_standard_contract")
    if Flag.UNRELIABLE in quote.flags:
        reasons.append("provider_unreliable")
    if Flag.STALE in quote.flags:
        reasons.append("stale_quote")
    return QuoteCheck(
        passes=not reasons,
        reasons=reasons,
        mid=mid,
        spread_pct=spread_pct,
        min_open_interest=min_oi,
    )


def mid_implied_vol(
    quote: OptionQuote,
    spot: float,
    t: float,
    r: float,
    q: float,
    params: HedgeParams | None = None,
) -> float | None:
    """Implied volatility from the quote's mid (Black-Scholes-Merton), or
    ``None`` when the mid gives none inside the reliable range."""
    p = params or HedgeParams()
    mid = quote.mid
    if mid is None or spot <= 0:
        return None
    iv = implied_vol(quote.right, mid, spot, quote.strike, t, r, q)
    if iv is None or not (p.min_reliable_iv <= iv <= p.max_reliable_iv):
        return None
    return iv


def scenarios_from_report(
    report: ScenarioReport, modes: Sequence[ScenarioMode] = ("consistent", "replay")
) -> list[HedgeScenario]:
    """Turn the stress module's results into hedge scenarios: the underlying
    return of every evaluated position and every factor move. Refused results
    are skipped. Ids are ``"{scenario id}:{mode}"``."""
    out: list[HedgeScenario] = []
    for res in report.results:
        if res.mode not in modes or res.refused:
            continue
        moves: dict[str, float] = {}
        for fm in res.factor_moves:
            if fm.move is not None and math.isfinite(fm.move) and fm.move > -1:
                moves[fm.factor.upper()] = fm.move
        pnl: dict[str, float] = {}
        unpriced: set[str] = set()
        for pos in res.positions:
            sym = pos.symbol.upper()
            r = pos.underlying_return
            if r is not None and math.isfinite(r) and r > -1:
                moves[sym] = r
            if pos.pnl is not None and math.isfinite(pos.pnl):
                pnl[sym] = pnl.get(sym, 0.0) + pos.pnl
            else:
                unpriced.add(sym)
        if not moves:
            continue
        out.append(
            HedgeScenario(
                id=f"{res.id}:{res.mode}",
                title=res.title,
                kind=res.kind,
                moves=moves,
                position_pnl={k: v for k, v in pnl.items() if k not in unpriced},
                start=res.start,
                end=res.end,
                weighting="buy_and_hold" if res.kind == "historical" else "instantaneous",
            )
        )
    return out


def market_inputs_from_series(
    series: Mapping[str, PriceSeries], as_of: date, days: int = 20
) -> tuple[dict[str, float], dict[str, float]]:
    """Latest close on or before ``as_of`` and the ``days``-day median dollar
    volume (close x volume) per symbol, from the market-data price series."""
    spot: dict[str, float] = {}
    adv: dict[str, float] = {}
    for sym, ps in series.items():
        frame = ps.frame.copy()
        frame.index = date_index(frame.index, sym)
        frame = frame.loc[frame.index <= pd.Timestamp(as_of)]
        closes = frame["close"].dropna()
        if closes.empty:
            continue
        spot[sym.upper()] = float(closes.iloc[-1])
        if "volume" in frame:
            dv = (frame["close"] * frame["volume"]).dropna().iloc[-days:]
            if len(dv):
                adv[sym.upper()] = float(dv.median())
    return spot, adv


# ---------------------------------------------------------------------------
# Internal context


@dataclass
class _Ctx:
    snapshot: PortfolioSnapshot
    returns: pd.DataFrame
    as_of: date
    config: HedgingConfig
    params: HedgeParams
    lang: str
    nav: float
    weights: dict[str, float]
    values: dict[str, float]
    spot: dict[str, float]
    adv: dict[str, float]
    chains: dict[tuple[str, date], OptionChain]
    scenarios: list[HedgeScenario]
    rf: float | None
    dividends: Mapping[str, Sequence[CorporateAction]]
    holdings: Mapping[str, HoldingsSnapshot]
    universe: list[CandidateInstrument]
    inverse_funds: list[InverseFund]
    tags: Mapping[str, Sequence[str]]
    tax_profile: str
    cash_like: set[str]
    shares_held: dict[str, float] = field(default_factory=dict)
    short_call_shares: dict[str, float] = field(default_factory=dict)
    notes: list[RiskNote] = field(default_factory=list)
    not_evaluated: list[RiskNote] = field(default_factory=list)
    div_cache: dict[str, DividendYield] = field(default_factory=dict)
    foreign: set[str] = field(default_factory=set)  # priced in another currency than base

    @property
    def cap(self) -> float:
        """Largest hedge ratio after rounding (``max_hedge_ratio``)."""
        if self.params.max_hedge_ratio is not None:
            return self.params.max_hedge_ratio
        return 1.0 + self.config.sizing_tolerance

    def t(self, key: str, **kw: object) -> str:
        return tr(MESSAGES[key], self.lang, **kw)

    def note(self, code: str, message: str, symbols: Sequence[str] = ()) -> None:
        self.notes.append(RiskNote(code=code, symbols=list(symbols), message=message))

    def window_returns(self) -> pd.DataFrame:
        frame = self.returns.loc[self.returns.index <= pd.Timestamp(self.as_of)]
        return frame

    def div(self, symbol: str) -> DividendYield:
        sym = symbol.upper()
        if sym not in self.div_cache:
            spot = self.spot.get(sym, 0.0)
            acts = self.dividends.get(sym)
            self.div_cache[sym] = dividend_yield(
                sym, acts, spot, self.as_of, self.params.dividend_change_threshold
            )
        return self.div_cache[sym]


def _money(ctx: _Ctx, value: float) -> str:
    return fmt_money(value, ctx.snapshot.base_currency)


def _fmt_strike(k: float) -> str:
    return f"{k:g}"


# ---------------------------------------------------------------------------
# Regression metrics


def _beta_r2(y: np.ndarray, x: np.ndarray) -> tuple[float, float, float] | None:
    """(beta, correlation, R^2) of ``y`` on ``x``; ``None`` for a flat ``x``."""
    if len(y) < 3:
        return None
    xc, yc = x - x.mean(), y - y.mean()
    sxx, syy = float(xc @ xc), float(yc @ yc)
    if sxx <= 1e-18 or syy <= 1e-18:
        return None
    b = float(xc @ yc) / sxx
    corr = float(xc @ yc) / math.sqrt(sxx * syy)
    return b, corr, corr * corr


def _weekly(frame: pd.DataFrame, min_days: int = 3) -> pd.DataFrame:
    grouped = (1.0 + frame).groupby(pd.Grouper(freq="W-FRI"))
    weekly = grouped.prod() - 1.0
    counts = grouped.size()
    return weekly.loc[counts.reindex(weekly.index).fillna(0) >= min_days]


def _evaluate_candidate(
    target_r: pd.Series,
    hedge_r: pd.Series | None,
    symbol: str,
    target_value: float,
    horizon_days: int,
    ctx: _Ctx,
) -> InstrumentMetrics:
    p = ctx.params
    price = ctx.spot.get(symbol)
    adv = ctx.adv.get(symbol)
    if hedge_r is None:
        return InstrumentMetrics(symbol=symbol, status="no_returns", dollar_volume=adv, price=price)
    both = pd.concat([target_r.rename("s"), hedge_r.rename("h")], axis=1, join="inner").dropna()
    test = both.iloc[-p.window :]
    if len(test) < p.min_return_days:
        return InstrumentMetrics(
            symbol=symbol,
            status="short_history",
            observations=len(test),
            dollar_volume=adv,
            price=price,
        )
    y, x = test["s"].to_numpy(), test["h"].to_numpy()
    fit = _beta_r2(y, x)
    if fit is None:
        return InstrumentMetrics(
            symbol=symbol, status="flat", observations=len(test), dollar_volume=adv, price=price
        )
    b, corr, r2 = fit
    te = float(np.std(y - b * x, ddof=1)) * math.sqrt(TRADING_DAYS_PER_YEAR)
    train = both.iloc[: -p.window].iloc[-p.window :] if len(both) > p.window else both.iloc[:0]
    beta_prev = he_oos = None
    if len(train) >= p.min_train_obs:
        prev = _beta_r2(train["s"].to_numpy(), train["h"].to_numpy())
        if prev is not None:
            beta_prev = prev[0]
            var_y = float(np.var(y, ddof=1))
            if var_y > 0:
                he_oos = 1.0 - float(np.var(y - beta_prev * x, ddof=1)) / var_y
    wk = _weekly(test)
    weekly_beta = weekly_r2 = None
    if len(wk) >= p.min_weekly_obs:
        wfit = _beta_r2(wk["s"].to_numpy(), wk["h"].to_numpy())
        if wfit is not None:
            weekly_beta, weekly_r2 = wfit[0], wfit[2]
    roll = (
        test["s"].rolling(p.rolling_beta_window).cov(test["h"])
        / test["h"].rolling(p.rolling_beta_window).var()
    ).dropna()
    roll = roll[np.isfinite(roll)]
    rb_min = float(roll.min()) if len(roll) else None
    rb_max = float(roll.max()) if len(roll) else None
    unstable = None
    if rb_min is not None and rb_max is not None:
        unstable = bool(rb_min <= 0 or rb_max / rb_min > p.beta_instability_ratio)
    band = te * math.sqrt(horizon_days / DAYS_PER_YEAR) * target_value
    metrics = InstrumentMetrics(
        symbol=symbol,
        status="ok" if price else "no_price",
        observations=len(test),
        correlation=_f(corr),
        beta=_f(b),
        r_squared=_f(r2),
        beta_prev=_f(beta_prev),
        he_oos=_f(he_oos),
        weekly_beta=_f(weekly_beta),
        weekly_r_squared=_f(weekly_r2),
        te_ann=_f(te),
        basis_band_1sigma=_f(band),
        horizon_days=horizon_days,
        rolling_beta_min=_f(rb_min),
        rolling_beta_max=_f(rb_max),
        beta_unstable=unstable,
        dollar_volume=adv,
        price=price,
    )
    if price and b > 0:
        sizing = size_contracts(b * target_value, price, p.contract_multiplier, ctx.cap)
        metrics.contract_notional = p.contract_multiplier * price
        metrics.k_exact = sizing.k_exact
        metrics.coverage = sizing.coverage
        metrics.rounding_error = abs((sizing.coverage or 0.0) - 1.0)
    metrics.passes_effectiveness = bool(
        metrics.status == "ok"
        and b > 0
        and he_oos is not None
        and he_oos >= ctx.config.min_hedge_effectiveness
        and (adv is None or adv >= p.min_dollar_volume)
    )
    return metrics


# ---------------------------------------------------------------------------
# Option selection


@dataclass
class _OptionPick:
    quote: OptionQuote
    check: QuoteCheck
    iv: float
    delta: float
    rn_prob_itm: float  # N(-d2) for puts, N(d2) for calls
    shifted: bool  # not the strike nearest the target (liquidity)


@dataclass
class _ChainCtx:
    underlying: str
    chain: OptionChain
    spot: float
    t: float
    dte: int
    r: float
    q: float


def _choose_chain(symbol: str, ctx: _Ctx) -> tuple[_ChainCtx | None, str | None]:
    """Expiry per research 5.2: DTE in ``[tenor - before, tenor + after]``,
    standard monthly preferred, then nearest the target tenor."""
    p = ctx.params
    lo, hi = p.target_tenor_days - p.tenor_days_before, p.target_tenor_days + p.tenor_days_after
    options = [
        (exp, ch)
        for (und, exp), ch in ctx.chains.items()
        if und == symbol and lo <= (exp - ctx.as_of).days <= hi
    ]
    if not options:
        return None, ctx.t("no_expiry", symbol=symbol, lo=lo, hi=hi)
    options.sort(
        key=lambda e: (
            not is_standard_monthly(e[0], p.holidays),
            abs((e[0] - ctx.as_of).days - p.target_tenor_days),
        )
    )
    expiry, chain = options[0]
    chain_date = chain.provenance.as_of or chain.provenance.fetched_at.date()
    if (
        sessions_between(chain_date, ctx.as_of, p.holidays) > p.max_chain_age_sessions
        or Flag.STALE in chain.provenance.flags
    ):
        return None, ctx.t(
            "chain_stale",
            symbol=symbol,
            chain=chain_date.isoformat(),
            max=p.max_chain_age_sessions,
            as_of=ctx.as_of.isoformat(),
        )
    spot = ctx.spot.get(symbol) or chain.underlying_price
    if not spot or spot <= 0:
        return None, tr(MESSAGES["reason.no_price"], ctx.lang, symbol=symbol)
    dte = (expiry - ctx.as_of).days
    return (
        _ChainCtx(
            underlying=symbol,
            chain=chain,
            spot=float(spot),
            t=dte / DAYS_PER_YEAR,
            dte=dte,
            r=ctx.rf or 0.0,
            q=ctx.div(symbol).q,
        ),
        None,
    )


def _pick_option(
    cc: _ChainCtx,
    right: OptionRight,
    target_strike: float,
    contracts: int,
    ctx: _Ctx,
    *,
    min_strike: float | None = None,
    max_strike: float | None = None,
    accept: Callable[[OptionQuote], bool] | None = None,
) -> tuple[_OptionPick | None, list[str]]:
    """The listed strike nearest ``target_strike`` that passes the liquidity
    filter and gives an implied volatility from its mid; neighbours up to
    ``neighbour_strikes`` away and within ``max_strike_distance`` of the target
    moneyness are tried when it does not. Returns the reasons of the nearest
    strike when nothing passes."""
    p = ctx.params
    quotes = [
        q
        for q in cc.chain.quotes
        if q.right is right
        and (min_strike is None or q.strike >= min_strike - _EPS)
        and (max_strike is None or q.strike <= max_strike + _EPS)
    ]
    if not quotes:
        return None, ["no_strikes"]
    quotes.sort(key=lambda q: (abs(q.strike - target_strike), q.strike))
    nearest = quotes[0]
    by_strike = sorted({q.strike for q in quotes})
    idx = by_strike.index(nearest.strike)
    allowed = set(by_strike[max(0, idx - p.neighbour_strikes) : idx + p.neighbour_strikes + 1])
    first_reasons: list[str] | None = None
    for q in quotes:
        if q.strike not in allowed:
            continue
        if q is not nearest and abs(q.strike - target_strike) / cc.spot > p.max_strike_distance:
            continue
        check = check_quote(q, contracts, ctx.as_of, p)
        reasons = list(check.reasons)
        iv = None
        if check.passes:
            iv = mid_implied_vol(q, cc.spot, cc.t, cc.r, cc.q, p)
            if iv is None:
                reasons.append("iv_unsolvable")
        if not reasons and accept is not None and not accept(q):
            reasons.append("not_accepted")
        if reasons or iv is None:
            if first_reasons is None:
                first_reasons = reasons
            continue
        g = bs_greeks(right, cc.spot, q.strike, cc.t, iv, cc.r, cc.q)
        sig = iv * math.sqrt(cc.t)
        d1 = (math.log(cc.spot / q.strike) + (cc.r - cc.q + 0.5 * iv * iv) * cc.t) / sig
        d2 = d1 - sig
        prob = float(norm.cdf(-d2)) if right is OptionRight.PUT else float(norm.cdf(d2))
        return (
            _OptionPick(
                quote=q,
                check=check,
                iv=iv,
                delta=g.delta,
                rn_prob_itm=prob,
                shifted=q is not nearest,
            ),
            [],
        )
    return None, first_reasons or ["no_strikes"]


def _option_leg(
    pick: _OptionPick, cc: _ChainCtx, side: Literal["long", "short"], k: int
) -> HedgeLeg:
    q = pick.quote
    long = side == "long"
    return HedgeLeg(
        symbol=cc.underlying,
        contract=q.contract_symbol,
        asset="option",
        side=side,
        quantity=float(k),
        right=q.right,
        strike=q.strike,
        expiry=q.expiry,
        unit_price=q.ask if long else q.bid,
        price_side="ask" if long else "bid",
        multiplier=q.multiplier,
        bid=q.bid,
        ask=q.ask,
        iv_mid=pick.iv,
        delta=pick.delta,
        open_interest=q.open_interest,
        spread_pct=pick.check.spread_pct,
    )


# ---------------------------------------------------------------------------
# Scenario evaluation


@dataclass
class _Payoff:
    """Hedge P&L at the horizon as a function of the symbols' moves."""

    needs: tuple[str, ...]
    fn: Callable[[Mapping[str, float], HedgeScenario], float]
    cash_cost: float = 0.0  # rf * capital * T, for rows that tie up cash


@dataclass
class _ScenarioEnv:
    members: dict[str, float]  # symbol -> value
    anchor: str | None
    betas_anchor: dict[str, float]
    betas_market: dict[str, float]
    market: str


def _resolve_move(sym: str, scen: HedgeScenario, env: _ScenarioEnv) -> tuple[float | None, bool]:
    if sym in scen.moves:
        return scen.moves[sym], False
    if not scen.beta_fill:
        return None, False
    if env.anchor and env.anchor in scen.moves and sym in env.betas_anchor:
        return env.betas_anchor[sym] * scen.moves[env.anchor], True
    if env.market in scen.moves and sym in env.betas_market:
        return env.betas_market[sym] * scen.moves[env.market], True
    return None, False


def _evaluate_cells(
    payoff: _Payoff | None, scenarios: Sequence[HedgeScenario], env: _ScenarioEnv
) -> list[ScenarioCell]:
    cells: list[ScenarioCell] = []
    for scen in scenarios:
        needed = list(env.members) + (list(payoff.needs) if payoff else [])
        moves: dict[str, float] = {}
        mapped: list[str] = []
        missing: list[str] = []
        for sym in dict.fromkeys(needed):
            m, was_mapped = _resolve_move(sym, scen, env)
            if m is None or m <= -1:
                missing.append(sym)
            else:
                moves[sym] = m
                if was_mapped:
                    mapped.append(sym)
        if missing:
            cells.append(ScenarioCell(scenario_id=scen.id, status="not_evaluated", missing=missing))
            continue
        unhedged = sum(v * moves[s] for s, v in env.members.items())
        hedge = payoff.fn(moves, scen) if payoff else 0.0
        total = unhedged + hedge
        after = total - payoff.cash_cost if payoff and payoff.cash_cost else None
        cells.append(
            ScenarioCell(
                scenario_id=scen.id,
                status="evaluated",
                unhedged_pnl=_f(unhedged),
                hedge_pnl=_f(hedge),
                total_pnl=_f(total),
                total_after_cash_cost=_f(after),
                mapped=mapped,
            )
        )
    return cells


# ---------------------------------------------------------------------------
# Measures, targets and qualification


def _weights_from_snapshot(ctx: _Ctx) -> dict[str, float]:
    weights: dict[str, float] = {}
    opt_syms: list[str] = []
    opt_w = 0.0
    for pos in ctx.snapshot.positions:
        inst = pos.instrument
        if inst.asset_class is AssetClass.CASH:
            continue
        if inst.is_option:
            opt_syms.append(inst.market_symbol)
            opt_w += abs(pos.market_value_base) / ctx.nav
            continue
        sym = inst.market_symbol
        weights[sym] = weights.get(sym, 0.0) + pos.market_value_base / ctx.nav
    if opt_syms:
        msg = ctx.t(
            "weights_from_snapshot",
            symbols=", ".join(sorted(set(opt_syms))),
            weight=fmt_pct(opt_w),
        )
        ctx.not_evaluated.append(
            RiskNote(
                code="options_not_weighted",
                symbols=sorted(set(opt_syms)),
                weight=opt_w,
                message=msg,
            )
        )
    return weights


def _portfolio_measures(ctx: _Ctx, risk: RiskReport | None = None) -> PortfolioMeasures:
    """Risk shares (T3), portfolio volatility and beta to the market (T5).

    Taken from the risk report when it describes the same weights: it maps
    short histories onto anchors and proxies, so the hedge triggers agree with
    the risk section. Otherwise computed here over the names with enough
    history; names left out are named in ``not_evaluated``."""
    p = ctx.params
    frame = ctx.window_returns()
    have = [s for s in ctx.weights if s in frame.columns]
    missing = [s for s in ctx.weights if s not in frame.columns and abs(ctx.weights[s]) > 0]
    if missing:
        w = sum(abs(ctx.weights[s]) for s in missing)
        ctx.not_evaluated.append(
            RiskNote(
                code="no_returns",
                symbols=missing,
                weight=w,
                message=ctx.t("no_returns", symbols=", ".join(missing), weight=fmt_pct(w)),
            )
        )
    shares: dict[str, float | None] = dict.fromkeys(ctx.weights)
    by_symbol = _risk_positions(ctx, risk)
    if by_symbol is not None and risk is not None:
        return _measures_from_risk(ctx, risk, by_symbol, shares, missing)
    vol = None
    window: list[date] = []
    tail = frame.iloc[-p.window :]
    counts = tail[have].notna().sum() if have else pd.Series(dtype=float)
    enough = [s for s in have if counts[s] >= p.min_return_days]
    short = [s for s in have if s not in enough and abs(ctx.weights[s]) > 0]
    if short and enough:
        _add_not_evaluated(ctx, "risk_partial", short, min=p.min_return_days)
    complete = frame[enough].dropna().iloc[-p.window :] if enough else frame.iloc[:0]
    if len(complete) >= p.min_return_days and enough:
        cov = sample_covariance(complete) * TRADING_DAYS_PER_YEAR
        dec = risk_decomposition({s: ctx.weights[s] for s in enough}, cov)
        vol = _f(dec.volatility)
        for s in enough:
            shares[s] = _f(dec.contribution_pct.get(s))
        window = [complete.index[0].date(), complete.index[-1].date()]
    else:
        ctx.note("risk_short", ctx.t("risk_short", rows=len(complete), min=p.min_return_days))
    beta_p = None
    covered = 0.0
    mkt = p.market_symbol
    if mkt in frame.columns:
        total = 0.0
        uncovered: list[str] = []
        for s in have:
            if s in ctx.cash_like:
                covered += abs(ctx.weights[s])
                continue
            b = pair_beta(tail[s], tail[mkt], min_obs=p.min_return_days // 2)
            if b is not None:
                total += ctx.weights[s] * b
                covered += abs(ctx.weights[s])
            elif abs(ctx.weights[s]) > 0:
                uncovered.append(s)
        beta_p = total if covered > 0 else None
        if not _beta_coverage_ok(ctx, uncovered):
            beta_p = None
    else:
        ctx.note("no_market", ctx.t("no_market", symbol=mkt))
    return PortfolioMeasures(
        net_liquidation=ctx.nav,
        weights=dict(ctx.weights),
        risk_shares=shares,
        volatility=vol,
        beta=_f(beta_p),
        beta_covered_weight=covered,
        risk_window=window,
    )


def _risk_positions(ctx: _Ctx, risk: RiskReport | None) -> dict[str, PositionRisk] | None:
    """The risk report's positions by symbol, or None when the report does not
    describe the same weights as the hedge analysis (then it cannot be used)."""
    if risk is None or not risk.positions:
        return None
    by_symbol = {pr.symbol.upper(): pr for pr in risk.positions}
    unevaluated = {u.symbol.upper() for u in risk.not_evaluated}
    for s, w in ctx.weights.items():
        if abs(w) <= 0:
            continue
        pr = by_symbol.get(s)
        if pr is None:
            if s not in unevaluated:
                return None
        elif abs(pr.weight - w) > 1e-9 * max(1.0, abs(w)):
            return None
    return by_symbol


def _measures_from_risk(
    ctx: _Ctx,
    risk: RiskReport,
    by_symbol: Mapping[str, PositionRisk],
    shares: dict[str, float | None],
    missing: Sequence[str],
) -> PortfolioMeasures:
    p = ctx.params
    for s in shares:
        pr = by_symbol.get(s)
        shares[s] = _f(pr.contribution_pct) if pr is not None else None
    left_out = [
        s
        for s in ctx.weights
        if s not in by_symbol and s not in missing and abs(ctx.weights[s]) > 0
    ]
    if left_out:
        _add_not_evaluated(ctx, "risk_unevaluated", left_out)
    vol = _f(risk.volatility)
    if vol is None:
        ctx.note("risk_report_no_vol", ctx.t("risk_report_no_vol"))
    window = [d for d in (risk.window_start, risk.window_end) if d is not None]
    beta_p: float | None = None
    covered = sum(abs(ctx.weights[s]) for s in ctx.weights if s in by_symbol)
    if risk.benchmark.upper() == p.market_symbol.upper():
        uncovered = [*missing, *left_out]
        if risk.beta is None:
            ctx.note("risk_report_no_beta", ctx.t("risk_report_no_beta", symbol=p.market_symbol))
        elif _beta_coverage_ok(ctx, uncovered):
            beta_p = risk.beta
    else:
        ctx.note(
            "risk_benchmark",
            ctx.t("risk_benchmark", benchmark=risk.benchmark, symbol=p.market_symbol),
        )
    return PortfolioMeasures(
        net_liquidation=ctx.nav,
        weights=dict(ctx.weights),
        risk_shares=shares,
        volatility=vol,
        beta=_f(beta_p),
        beta_covered_weight=covered if beta_p is not None else 0.0,
        risk_window=window if len(window) == 2 else [],
    )


def _add_not_evaluated(ctx: _Ctx, code: str, symbols: Sequence[str], **kw: object) -> float:
    w = sum(abs(ctx.weights[s]) for s in symbols)
    ctx.not_evaluated.append(
        RiskNote(
            code=code,
            symbols=list(symbols),
            weight=w,
            message=ctx.t(code, symbols=", ".join(symbols), weight=fmt_pct(w), **kw),
        )
    )
    return w


def _beta_coverage_ok(ctx: _Ctx, uncovered: Sequence[str]) -> bool:
    """Name the holdings without a beta to the market. False (T5 not evaluated)
    when they weigh more than ``beta_uncovered_tolerance``."""
    if not uncovered:
        return True
    p = ctx.params
    w = sum(abs(ctx.weights[s]) for s in uncovered)
    ok = w <= p.beta_uncovered_tolerance + _EPS
    _add_not_evaluated(
        ctx,
        "beta_partial" if ok else "beta_uncovered",
        sorted(uncovered),
        market=p.market_symbol,
        tol=fmt_pct(p.beta_uncovered_tolerance),
    )
    return ok


def _target_id(kind: TargetKind, members: Sequence[str]) -> str:
    if kind == "portfolio":
        return "portfolio"
    if kind == "single":
        return f"single:{members[0]}"
    return "group:" + "+".join(sorted(members))


def _make_target(
    kind: TargetKind,
    members: Sequence[str],
    ctx: _Ctx,
    measures: PortfolioMeasures,
    *,
    source: str | None = None,
    label: str | None = None,
) -> HedgeTarget:
    mem = sorted(members, key=lambda s: -ctx.values[s])
    values = {s: ctx.values[s] for s in mem}
    shares = [measures.risk_shares.get(s) for s in mem]
    rs = None if any(v is None for v in shares) else float(sum(v or 0.0 for v in shares))
    if label is None:
        label = {
            "single": mem[0],
            "portfolio": "Portfolio" if ctx.lang == "en" else "组合",
        }.get(kind, " + ".join(mem))
    value = float(sum(values.values()))
    return HedgeTarget(
        id=_target_id(kind, mem),
        kind=kind,
        label=label,
        source=source,
        members=values,
        value=value,
        weight=value / ctx.nav,
        risk_share=_f(rs),
    )


def _member_r2(ctx: _Ctx, sym: str, hedge: str) -> float | None:
    frame = ctx.window_returns()
    if sym not in frame or hedge not in frame:
        return None
    both = frame[[sym, hedge]].dropna().iloc[-ctx.params.window :]
    if len(both) < ctx.params.min_return_days:
        return None
    fit = _beta_r2(both[sym].to_numpy(), both[hedge].to_numpy())
    return fit[2] if fit else None


def _build_targets(
    ctx: _Ctx,
    measures: PortfolioMeasures,
    sleeves: Sequence[SleeveDefinition],
    risk: RiskReport | None,
) -> list[HedgeTarget]:
    p = ctx.params
    risky = [
        s
        for s, w in ctx.weights.items()
        if w > QTY_EPS and s not in ctx.cash_like and s not in ctx.foreign
    ]
    targets: list[HedgeTarget] = [_make_target("single", [s], ctx, measures) for s in risky]
    seen: set[frozenset[str]] = set()

    def add_group(kind: TargetKind, members: Iterable[str], source: str, label: str | None):
        mem = sorted({m for m in members if m in risky})
        key = frozenset(mem)
        if len(mem) < 2 or key in seen or len(mem) == len(risky):
            return
        seen.add(key)
        targets.append(_make_target(kind, mem, ctx, measures, source=source, label=label))

    for sl in sleeves:
        add_group("sleeve", sl.members, sl.id, sl.label)
    if risk is not None:
        for cl in risk.clusters:
            add_group("cluster", [m.upper() for m in cl.members], f"cluster:{cl.id}", None)
    market_tagged = {c.symbol for c in ctx.universe if "broad_us" in c.exposure_tags}
    for cand in ctx.universe:
        if cand.leveraged_or_inverse or cand.symbol == p.market_symbol:
            continue
        if cand.symbol in market_tagged:
            continue
        members = [
            s
            for s in risky
            if ctx.weights[s] >= p.group_min_member_weight
            and s != cand.symbol
            and (r2 := _member_r2(ctx, s, cand.symbol)) is not None
            and r2 >= p.group_min_r2
        ]
        add_group("factor_group", members, f"factor:{cand.symbol}", None)
    if risky:
        targets.append(_make_target("portfolio", risky, ctx, measures))
    return targets


def _stress_loss(target: HedgeTarget, ctx: _Ctx) -> tuple[float | None, HedgeScenario | None]:
    """Worst scenario loss of the target as a fraction of net liquidation: the
    scenario section's repriced P&L per symbol where it has one (options
    included), otherwise the delta-adjusted value times the move."""
    worst: float | None = None
    worst_scen: HedgeScenario | None = None
    for scen in ctx.scenarios:
        if not all(s in scen.position_pnl or s in scen.moves for s in target.members):
            continue
        loss = (
            sum(
                scen.position_pnl[s] if s in scen.position_pnl else v * scen.moves[s]
                for s, v in target.members.items()
            )
            / ctx.nav
        )
        if worst is None or loss < worst:
            worst, worst_scen = loss, scen
    return worst, worst_scen


def _assess_triggers(
    target: HedgeTarget,
    ctx: _Ctx,
    measures: PortfolioMeasures,
    prior: PriorHedgeState | None,
) -> list[TriggerResult]:
    p = ctx.params
    active = bool(prior and prior.active)
    out: list[TriggerResult] = []

    def add(
        tid: TriggerId,
        value: float | None,
        thr: float,
        hyst: float,
        detail: str | None = None,
        scenario_id: str | None = None,
    ) -> None:
        eff = max(thr - hyst, 0.0) if active else thr
        out.append(
            TriggerResult(
                id=tid,
                value=_f(value),
                threshold=thr,
                effective_threshold=eff,
                fired=value is not None and value >= eff - _EPS,
                evaluated=value is not None,
                detail=detail,
                scenario_id=scenario_id,
            )
        )

    hw = p.hysteresis_weight
    if target.kind == "portfolio":
        add("T5", measures.beta, p.portfolio_beta, p.hysteresis_beta, p.market_symbol)
        return out
    single = target.kind == "single"
    if single:
        add("T1", target.weight, p.single_name_weight, hw)
        add("T3", target.risk_share, p.single_name_risk_share, hw)
    else:
        add("T2", target.weight, p.group_weight, hw)
        add("T3", target.risk_share, p.group_risk_share, hw)
    if ctx.scenarios:
        loss, worst = _stress_loss(target, ctx)
        add(
            "T4",
            -loss if loss is not None else None,
            p.stress_loss,
            hw,
            worst.title if worst else None,
            worst.id if worst else None,
        )
    return out


def _severity(triggers: Sequence[TriggerResult]) -> float | None:
    vals = [t.value / t.threshold for t in triggers if t.fired and t.value is not None]
    return max(vals) if vals else None


# ---------------------------------------------------------------------------
# Tax flags


@dataclass
class _LotInfo:
    has_lots: bool
    gain: float  # unrealized, all lots
    short_term: bool  # some lot held one year or less
    loss_lot: bool
    st_gain: float
    lt_gain: float


def _one_year_after(d: date) -> date:
    try:
        return d.replace(year=d.year + 1)
    except ValueError:  # 29 February
        return d.replace(year=d.year + 1, day=28)


def _lot_info(ctx: _Ctx, symbol: str) -> _LotInfo:
    pos = ctx.snapshot.position(symbol)
    lots = [lot for lot in ctx.snapshot.lots if lot.instrument_key.upper() == symbol]
    mark = pos.mark_price if pos else ctx.spot.get(symbol)
    if not lots or mark is None:
        gain = pos.unrealized_pnl if pos and pos.unrealized_pnl is not None else 0.0
        return _LotInfo(False, gain, False, gain < 0, 0.0, 0.0)
    st = lt = 0.0
    short_term = loss = False
    for lot in lots:
        g = (mark - lot.cost_basis_price) * lot.quantity
        opened = lot.open_datetime.date()
        if ctx.as_of > _one_year_after(opened):
            lt += g
        else:
            st += g
            short_term = True
        loss = loss or g < 0
    return _LotInfo(True, st + lt, short_term, loss, st, lt)


def _tax(ctx: _Ctx, flag_id: str, **detail: Any) -> TaxFlag:
    text, citation = TAX_TEXT[flag_id]
    fmt = {k: v for k, v in detail.items() if isinstance(v, str)}
    message = tr(text, ctx.lang, **fmt) if fmt else tr(text, ctx.lang)
    clean = {k: (_f(v) if isinstance(v, float) else v) for k, v in detail.items()}
    return TaxFlag(id=flag_id, message=message, citation=citation, detail=clean)


def _lots_unknown_flag(ctx: _Ctx, symbols: Sequence[str]) -> list[TaxFlag]:
    unknown = [s for s in symbols if not _lot_info(ctx, s).has_lots]
    return [_tax(ctx, "tax.lots_unknown", symbols=", ".join(unknown))] if unknown else []


def _overlap_flags(ctx: _Ctx, overlap: OverlapResult | None, carrying_cost: bool) -> list[TaxFlag]:
    if overlap is None:
        return []
    flags = [
        _tax(
            ctx,
            "tax.etf_overlap_straddle",
            fund=overlap.fund,
            ratio_lower=overlap.lower,
            ratio_upper=overlap.upper,
            verdict=overlap.verdict,
            partial_holdings=overlap.partial,
            anti_abuse_rule="not evaluated",
        )
    ]
    if overlap.verdict in ("may_be_met", "undetermined", "not_evaluated"):
        flags.append(_tax(ctx, "tax.straddle_loss_deferral"))
        flags.append(_tax(ctx, "tax.qualified_dividend_days"))
        if carrying_cost:
            flags.append(_tax(ctx, "tax.carrying_costs_capitalized"))
    return flags


def _holds(ctx: _Ctx, symbol: str, target: HedgeTarget) -> bool:
    """The account holds ``symbol`` long, in the target or anywhere else: the
    same-property tax rules look at the taxpayer's positions, not the target."""
    return symbol in target.members or ctx.shares_held.get(symbol, 0.0) > QTY_EPS


def _same_property_flags(ctx: _Ctx, symbol: str, target: HedgeTarget) -> list[TaxFlag]:
    """Short sale of a fund the user holds (in the target or elsewhere)."""
    if not _holds(ctx, symbol, target):
        return []
    info = _lot_info(ctx, symbol)
    flags: list[TaxFlag] = []
    if info.gain > 0:
        flags.append(_tax(ctx, "tax.constructive_sale", symbol=symbol, unrealized_gain=info.gain))
        flags.append(_tax(ctx, "tax.closed_transaction_exception"))
    if info.short_term or not info.has_lots:
        flags.append(_tax(ctx, "tax.short_term_gain_on_short", lots_known=info.has_lots))
    return flags


# ---------------------------------------------------------------------------
# Alternatives


@dataclass
class _Built:
    alt: HedgeAlternative
    payoff: _Payoff | None
    underlier: str | None  # for the claim condition
    underlier_price: float | None
    beta: float | None = None
    he: float | None = None
    te: float | None = None


def _alt(kind: AltKind, label: str, status: AltStatus, **kw: Any) -> HedgeAlternative:
    return HedgeAlternative(id=kw.pop("id", kind), kind=kind, label=label, status=status, **kw)


def _excluded(
    kind: AltKind,
    label: str,
    code: str,
    reason: str,
    status: AltStatus = "excluded",
    alt_id: str | None = None,
):
    return _Built(
        alt=_alt(kind, label, status, id=alt_id or kind, reason_code=code, reason=reason),
        payoff=None,
        underlier=None,
        underlier_price=None,
    )


def _apply_budget(alt: HedgeAlternative, ctx: _Ctx) -> None:
    budget = ctx.config.max_cost_pct_nav_per_year * ctx.nav
    if alt.carry_per_year is not None:
        alt.carry_pct_nav = _f(alt.carry_per_year / ctx.nav)
    if alt.carry_per_year is not None and alt.carry_per_year > budget + _EPS:
        reason = ctx.t(
            "reason.over_budget",
            carry=_money(ctx, alt.carry_per_year),
            budget=_money(ctx, budget),
            pct=fmt_pct(ctx.config.max_cost_pct_nav_per_year),
        )
        if alt.status == "available":
            alt.status = "over_budget"
            alt.reason_code, alt.reason = "over_budget", reason
        else:
            alt.flags.append("over_budget")
            alt.notes.append(reason)


def _units_held(ctx: _Ctx, symbol: str) -> tuple[float, float | None]:
    """Long shares / fund units held directly in ``symbol`` and their value per
    unit in base currency (the spot when known, else the snapshot's mark)."""
    qty = value = 0.0
    for pos in ctx.snapshot.positions:
        inst = pos.instrument
        if (
            inst.market_symbol != symbol
            or inst.is_option
            or inst.asset_class in (AssetClass.CASH, AssetClass.FUTURE)
            or pos.quantity <= QTY_EPS
        ):
            continue
        qty += pos.quantity
        value += pos.market_value_base
    if qty <= QTY_EPS:
        return 0.0, None
    price = ctx.spot.get(symbol)
    return qty, price if price else value / qty


def _trim(target: HedgeTarget, ctx: _Ctx) -> _Built:
    """Sell ``trim_fraction`` of the shares held in each member, rounded down
    to whole shares (a holding under one share is sold in its fraction). The
    sizing uses shares, not the delta-adjusted value: options on the name stay
    as they are, and the payoff counts only the shares sold."""
    f = ctx.params.trim_fraction
    legs: list[HedgeLeg] = []
    held: dict[str, float] = {}
    sold_value: dict[str, float] = {}
    not_held: list[str] = []
    st = lt = 0.0
    for sym in target.members:
        units, price = _units_held(ctx, sym)
        if units <= QTY_EPS or price is None:
            not_held.append(sym)
            continue
        qty = float(math.floor(units * f + 1e-9))
        if qty <= 0:
            qty = units * f
        held[sym] = units
        sold_value[sym] = qty * price
        legs.append(
            HedgeLeg(
                symbol=sym,
                asset="shares",
                side="sell_held",
                quantity=qty,
                unit_price=price,
                price_side="close",
            )
        )
        info = _lot_info(ctx, sym)
        st += info.st_gain * qty / units
        lt += info.lt_gain * qty / units
    label = ctx.t("alt.trim", pct=fmt_pct(f, 0))
    if not legs:
        return _excluded(
            "trim", label, "no_shares", ctx.t("reason.trim_no_shares"), status="not_evaluated"
        )
    freed = float(sum(sold_value.values()))
    tax: list[TaxFlag] = []
    if any(_lot_info(ctx, s).loss_lot for s in held):
        tax.append(_tax(ctx, "tax.wash_sale", symbols=", ".join(held)))
    tax += _lots_unknown_flag(ctx, list(held))
    notes = [ctx.t("note.trim")]
    if not_held:
        notes.append(ctx.t("note.trim_not_held", symbols=", ".join(not_held)))
    alt = _alt(
        "trim",
        label,
        "available",
        legs=legs,
        hedge_notional=freed,
        cost_today=None,
        cost_over_horizon=None,
        carry_per_year=0.0,
        capital_needed=0.0,
        capital_freed=freed,
        capital_rule="none",
        protection=ProtectionRange(
            underlier=target.label, lower_price=None, upper_price=None, both_directions=True
        ),
        facts={
            "trim_fraction": f,
            "shares_held": held,
            "shares_sold": {leg.symbol: leg.quantity for leg in legs},
            "not_held": not_held,
            "est_realized_gain_short_term": _f(st),
            "est_realized_gain_long_term": _f(lt),
            "lots_known": all(_lot_info(ctx, s).has_lots for s in held),
        },
        notes=notes,
        tax_flags=tax,
    )
    payoff = _Payoff(needs=(), fn=lambda m, s: -sum(v * m[x] for x, v in sold_value.items()))
    return _Built(alt=alt, payoff=payoff, underlier=None, underlier_price=None)


def _short_etf(
    target: HedgeTarget,
    sizing: HedgeSizing,
    metrics: InstrumentMetrics,
    t: float,
    ctx: _Ctx,
    overlap: OverlapResult | None,
) -> _Built:
    p = ctx.params
    sym = sizing.instrument
    label = ctx.t("alt.short_etf", symbol=sym, n=sizing.shares)
    if not ctx.config.allow_short_etf:
        return _excluded("short_etf", label, "short_not_allowed", ctx.t("reason.short_not_allowed"))
    price = metrics.price or 0.0
    if sizing.shares < 1:
        return _excluded(
            "short_etf",
            label,
            "zero_shares",
            ctx.t("reason.zero_shares", symbol=sym, price=_money(ctx, price)),
            "not_evaluated",
        )
    n = sizing.shares
    value = n * price
    q = ctx.div(sym).q
    carry_rate = q + p.borrow_rate - p.short_proceeds_rate
    carry_y = value * carry_rate
    carry_t = carry_y * t
    maint = max(p.short_maintenance_per_share * n, p.short_maintenance_pct * value)
    tax = _same_property_flags(ctx, sym, target) + _overlap_flags(ctx, overlap, True)
    alt = _alt(
        "short_etf",
        label,
        "available",
        instrument=sym,
        legs=[
            HedgeLeg(
                symbol=sym,
                asset="shares",
                side="short",
                quantity=float(n),
                unit_price=price,
                price_side="close",
            )
        ],
        hedge_notional=value,
        coverage=value / sizing.hedge_notional if sizing.hedge_notional > 0 else None,
        cost_today=0.0,
        cost_over_horizon=carry_t,
        carry_per_year=carry_y,
        max_loss_unlimited=True,
        protection=ProtectionRange(
            underlier=sym,
            lower_price=None,
            upper_price=None,
            both_directions=True,
        ),
        capital_needed=value * (p.regt_initial - 1.0),
        capital_rule="regt_initial_150pct",
        maintenance_margin=maint,
        facts={
            "dividend_yield": q,
            "borrow_rate": p.borrow_rate,
            "short_proceeds_rate": p.short_proceeds_rate,
        },
        notes=[
            ctx.t(
                "note.short_carry",
                q=fmt_pct(q, 2),
                borrow=fmt_pct(p.borrow_rate, 2),
                proceeds=fmt_pct(p.short_proceeds_rate, 2),
            )
        ],
        tax_flags=tax,
    )
    payoff = _Payoff(needs=(sym,), fn=lambda m, s: -value * m[sym] - carry_t)
    return _Built(alt, payoff, sym, price, metrics.beta, metrics.he_oos, metrics.te_ann)


def _inverse(
    fund: InverseFund,
    target: HedgeTarget,
    target_r: pd.Series,
    sizing: HedgeSizing,
    index_symbol: str,
    t: float,
    horizon_days: int,
    ctx: _Ctx,
    overlap: OverlapResult | None,
) -> _Built:
    p = ctx.params
    lev = fund.leverage
    label = ctx.t("alt.inverse_fund", symbol=fund.symbol, lev=fmt_num(lev, 0))
    frame = ctx.window_returns()
    tail = frame[index_symbol].dropna().iloc[-p.window :] if index_symbol in frame else None
    vol = None
    if tail is not None and len(tail) >= p.min_return_days:
        vol = float(tail.std(ddof=1)) * math.sqrt(TRADING_DAYS_PER_YEAR)
    if vol is None:
        return _excluded(
            "inverse_fund",
            label,
            "no_returns",
            ctx.t("reason.no_inverse_returns", symbol=index_symbol),
            "not_evaluated",
        )
    fee = fund.expense_ratio or 0.0
    rf = ctx.rf or 0.0
    v0 = sizing.hedge_notional / abs(lev)
    decay = inverse_decay_per_year(lev, vol, fee)
    notes = [ctx.t("note.inverse_margin", lev=fmt_num(abs(lev), 0))]
    if any(index_symbol not in s.path_vol for s in ctx.scenarios):
        # The realized volatility stands in only where a scenario gives none.
        notes.insert(0, ctx.t("note.inverse_vol_assumed", vol=fmt_pct(vol)))
    if fund.expense_ratio is None:
        notes.append(ctx.t("note.inverse_fee_unknown", symbol=fund.symbol))
    he = None
    fund_r = frame[fund.symbol] if fund.symbol in frame else None
    if fund_r is not None:
        m = _evaluate_candidate(target_r, fund_r, fund.symbol, target.value, horizon_days, ctx)
        he = m.he_oos
    else:
        notes.append(ctx.t("reason.no_inverse_returns", symbol=fund.symbol))
    tax: list[TaxFlag] = []
    same_index = [
        c.symbol
        for c in ctx.universe
        if c.index_key == fund.index_key and _holds(ctx, c.symbol, target)
    ]
    for sym in same_index:
        if _lot_info(ctx, sym).gain > 0:
            tax.append(_tax(ctx, "tax.constructive_sale_inverse", symbol=sym))
    tax += _overlap_flags(ctx, overlap, False)
    cash_cost = rf * v0 * t
    alt = _alt(
        "inverse_fund",
        label,
        "comparison_only",
        id=f"inverse_{fund.symbol.lower()}",
        reason_code="comparison_only",
        reason=ctx.t("reason.inverse_comparison", decay=fmt_pct(decay)),
        instrument=fund.symbol,
        legs=[HedgeLeg(symbol=fund.symbol, asset="fund", side="long", quantity=v0, multiplier=1.0)],
        hedge_notional=sizing.hedge_notional,
        cost_today=0.0,
        cost_over_horizon=_f(v0 * decay * t),
        carry_per_year=_f(v0 * decay),
        max_loss_hedge_leg=v0,
        protection=ProtectionRange(
            underlier=index_symbol, lower_price=None, upper_price=None, both_directions=True
        ),
        capital_needed=v0,
        capital_rule="cash_full",
        decay_per_year=_f(decay),
        he_oos_vs_target=_f(he),
        facts={
            "leverage": lev,
            "expense_ratio": fund.expense_ratio,
            "path_vol_default": vol,
            "fund_value": v0,
            "cash_opportunity_cost": cash_cost,
            "index": fund.index_name,
            "source": fund.source,
        },
        flags=["finra_rn_09_31"],
        notes=notes,
        tax_flags=tax,
    )

    def fn(m: Mapping[str, float], s: HedgeScenario) -> float:
        sig = s.path_vol.get(index_symbol, vol)
        return v0 * (inverse_fund_ratio(m[index_symbol], lev, sig, t, rf, fee) - 1.0)

    payoff = _Payoff(needs=(index_symbol,), fn=fn, cash_cost=cash_cost)
    return _Built(alt, payoff, index_symbol, ctx.spot.get(index_symbol))


def _put_alts(
    target: HedgeTarget,
    metrics: InstrumentMetrics,
    cc: _ChainCtx,
    pick: _OptionPick,
    k: int,
    hedge_notional: float,
    ctx: _Ctx,
    overlap: OverlapResult | None,
) -> list[_Built]:
    p = ctx.params
    sym = cc.underlying
    beta = metrics.beta or 0.0
    q1 = pick.quote
    ask1 = q1.ask or 0.0
    mult = q1.multiplier
    fees = p.fee_per_contract * k
    cost = k * mult * ask1 + fees
    expiry = q1.expiry
    k1 = q1.strike
    s0 = cc.spot
    leg1 = _option_leg(pick, cc, "long", k)
    base_tax = _overlap_flags(ctx, overlap, False)
    if _holds(ctx, sym, target):
        base_tax = [_tax(ctx, "tax.straddle_same_stock"), _tax(ctx, "tax.straddle_loss_deferral")]
        info = _lot_info(ctx, sym)
        if info.short_term or not info.has_lots:
            base_tax.append(_tax(ctx, "tax.put_as_short_sale", lots_known=info.has_lots))
        if ctx.div(sym).q > 0:
            base_tax.append(_tax(ctx, "tax.qualified_dividend_days"))
    capital_rule = "paid_in_full"
    notes = [ctx.t("note.rn_prob")]
    if cc.dte > p.long_option_full_payment_days:
        capital_rule = "75pct_loan_value"
        notes.append(ctx.t("note.long_option_margin"))
    if k1 >= 0.98 * s0:
        notes.append(ctx.t("european_iv"))
    flags = ["strike_shifted_for_liquidity"] if pick.shifted else []
    put = _alt(
        "put",
        ctx.t("alt.put", symbol=sym, strike=_fmt_strike(k1), expiry=expiry.isoformat(), k=k),
        "available",
        id=f"put_{_fmt_strike(k1)}_{expiry:%Y%m%d}",
        instrument=sym,
        legs=[leg1],
        hedge_notional=k * mult * s0,
        coverage=k * mult * s0 / hedge_notional if hedge_notional > 0 else None,
        cost_today=cost,
        cost_over_horizon=cost,
        carry_per_year=cost / cc.t,
        max_loss_hedge_leg=cost,
        protection=ProtectionRange(
            underlier=sym,
            lower_price=None,
            upper_price=k1,
            target_move_from=beta * (k1 / s0 - 1.0),
            target_move_to=None,
        ),
        capital_needed=cost,
        capital_rule=capital_rule,
        half_spread_cost=((q1.ask or 0) - (q1.bid or 0)) / 2.0 * mult * k,
        breakeven_price=k1 - ask1,
        rn_prob_itm=pick.rn_prob_itm,
        hedge_delta_share=k * mult * s0 * abs(pick.delta) / hedge_notional
        if hedge_notional > 0
        else None,
        delta_matched_contracts=hedge_notional / (mult * s0 * abs(pick.delta))
        if pick.delta
        else None,
        flags=flags,
        notes=notes,
        tax_flags=list(base_tax),
    )
    put_payoff = _Payoff(
        needs=(sym,), fn=lambda m, s: k * mult * max(k1 - s0 * (1 + m[sym]), 0.0) - cost
    )
    out = [_Built(put, put_payoff, sym, s0, metrics.beta, metrics.he_oos, metrics.te_ann)]

    lower = p.spread_lower_moneyness * s0
    pick2, reasons = _pick_option(cc, OptionRight.PUT, lower, k, ctx, max_strike=k1 - _EPS)
    spread_label_tpl = {"symbol": sym, "expiry": expiry.isoformat(), "k": k}
    if pick2 is None:
        listed = [
            q.strike for q in cc.chain.quotes if q.right is OptionRight.PUT and q.strike < k1 - _EPS
        ]
        refused_label = (
            ctx.t(
                "alt.put_spread",
                k1=_fmt_strike(k1),
                k2=_fmt_strike(min(listed, key=lambda x: (abs(x - lower), x))),
                **spread_label_tpl,
            )
            if listed
            else ctx.t("alt.put_spread_generic", symbol=sym)
        )
        out.append(
            _excluded(
                "put_spread",
                refused_label,
                "quote_unreliable",
                ctx.t("reason.quote_unreliable", symbol=sym, reasons=", ".join(reasons)),
                "refused",
            )
        )
        return out
    q2 = pick2.quote
    k2 = q2.strike
    label = ctx.t("alt.put_spread", k1=_fmt_strike(k1), k2=_fmt_strike(k2), **spread_label_tpl)
    debit = k * mult * (ask1 - (q2.bid or 0.0)) + 2 * fees
    if debit <= 0:
        out.append(
            _excluded(
                "put_spread",
                label,
                "quotes_inconsistent",
                ctx.t("reason.quotes_inconsistent", symbol=sym),
                "refused",
            )
        )
        return out
    spread = _alt(
        "put_spread",
        label,
        "available",
        id=f"put_spread_{_fmt_strike(k1)}_{_fmt_strike(k2)}_{expiry:%Y%m%d}",
        instrument=sym,
        legs=[leg1, _option_leg(pick2, cc, "short", k)],
        hedge_notional=k * mult * s0,
        coverage=k * mult * s0 / hedge_notional if hedge_notional > 0 else None,
        cost_today=debit,
        cost_over_horizon=debit,
        carry_per_year=debit / cc.t,
        max_loss_hedge_leg=debit,
        protection=ProtectionRange(
            underlier=sym,
            lower_price=k2,
            upper_price=k1,
            target_move_from=beta * (k1 / s0 - 1.0),
            target_move_to=beta * (k2 / s0 - 1.0),
        ),
        capital_needed=debit,
        capital_rule="debit_paid",
        half_spread_cost=(((q1.ask or 0) - (q1.bid or 0)) + ((q2.ask or 0) - (q2.bid or 0)))
        / 2.0
        * mult
        * k,
        breakeven_price=k1 - debit / (k * mult),
        facts={"max_payout": k * mult * (k1 - k2)},
        flags=flags + (["strike_shifted_for_liquidity"] if pick2.shifted else []),
        notes=[ctx.t("note.put_spread_gap", k2=_fmt_strike(k2))],
        tax_flags=list(base_tax),
    )

    def spread_fn(m: Mapping[str, float], s: HedgeScenario) -> float:
        st = s0 * (1 + m[sym])
        return k * mult * (max(k1 - st, 0.0) - max(k2 - st, 0.0)) - debit

    out.append(
        _Built(
            spread,
            _Payoff(needs=(sym,), fn=spread_fn),
            sym,
            s0,
            metrics.beta,
            metrics.he_oos,
            metrics.te_ann,
        )
    )
    return out


def _free_shares(ctx: _Ctx, sym: str) -> float:
    return max(ctx.shares_held.get(sym, 0.0) - ctx.short_call_shares.get(sym, 0.0), 0.0)


def _qcc_flags(ctx: _Ctx, cc: _ChainCtx, strike: float) -> list[TaxFlag]:
    strikes = [q.strike for q in cc.chain.quotes if q.right is OptionRight.CALL]
    lqb = lowest_qualified_benchmark(strikes, cc.spot, cc.dte, strike)
    deep_itm = lqb is not None and strike < lqb - _EPS
    qualified = cc.dte > 30 and not deep_itm
    flags = [
        _tax(
            ctx,
            "tax.qcc",
            lowest_qualified_benchmark=lqb,
            strike=strike,
            days_to_expiry=cc.dte,
            deep_in_the_money=deep_itm,
            qualified=qualified,
            applicable_price=cc.spot,
            opening_price_rule="not evaluated",
        )
    ]
    if not qualified:
        flags += [_tax(ctx, "tax.straddle_same_stock"), _tax(ctx, "tax.straddle_loss_deferral")]
    elif strike < cc.spot:
        flags.append(_tax(ctx, "tax.holding_period_suspended"))
    return flags


def _early_assignment(ctx: _Ctx, cc: _ChainCtx, pick: _OptionPick, alt: HedgeAlternative) -> None:
    dy = ctx.div(cc.underlying)
    q = pick.quote
    if dy.next_ex_date is None or dy.next_amount is None or dy.next_ex_date > q.expiry:
        return
    extrinsic = (q.bid or 0.0) - max(cc.spot - q.strike, 0.0)
    if extrinsic < dy.next_amount:
        alt.flags.append("early_assignment_risk")
        alt.notes.append(
            ctx.t(
                "note.early_assignment",
                extrinsic=fmt_num(extrinsic),
                dividend=fmt_num(dy.next_amount),
                ex=dy.next_ex_date.isoformat(),
            )
        )


def _own_name_alts(sym: str, target: HedgeTarget, ctx: _Ctx) -> list[_Built]:
    p = ctx.params
    out: list[_Built] = []
    free = _free_shares(ctx, sym)
    k = int(math.floor(free / p.contract_multiplier + _EPS))
    collar_label = ctx.t("alt.collar_generic", symbol=sym)
    collar_id, cc_id = f"collar_{sym.lower()}", f"covered_call_{sym.lower()}"
    cc_label = ctx.t("alt.covered_call_generic", symbol=sym)
    if not ctx.config.allow_options:
        reason = ctx.t("reason.options_not_allowed")
        return [
            _excluded("collar", collar_label, "options_not_allowed", reason, alt_id=collar_id),
            _excluded("covered_call", cc_label, "options_not_allowed", reason, alt_id=cc_id),
        ]
    if k < 1:
        reason = ctx.t("reason.lot_too_small", shares=fmt_num(free, 0), symbol=sym)
        return [
            _excluded("collar", collar_label, "lot_too_small", reason, alt_id=collar_id),
            _excluded("covered_call", cc_label, "lot_too_small", reason, alt_id=cc_id),
        ]
    cc, why = _choose_chain(sym, ctx)
    if cc is None:
        reason = why or ctx.t("reason.no_chain", symbol=sym)
        return [
            _excluded(
                "collar", collar_label, "no_chain", reason, "not_evaluated", alt_id=collar_id
            ),
            _excluded("covered_call", cc_label, "no_chain", reason, "not_evaluated", alt_id=cc_id),
        ]
    s0 = cc.spot
    mult = p.contract_multiplier
    shares = k * mult
    fees = p.fee_per_contract * k
    lots = _lot_info(ctx, sym)
    dy = ctx.div(sym)
    # Call strike: from the strike nearest collar_call_moneyness x S upwards.
    calls = sorted(
        {q.strike for q in cc.chain.quotes if q.right is OptionRight.CALL and q.strike > s0}
    )
    call_floor = (
        min(calls, key=lambda x: (abs(x - p.collar_call_moneyness * s0), x)) if calls else None
    )
    put_pick, put_reasons = _pick_option(
        cc, OptionRight.PUT, p.put_moneyness * s0, k, ctx, max_strike=s0
    )
    # -- collar
    if put_pick is None or call_floor is None:
        out.append(
            _excluded(
                "collar",
                collar_label,
                "quote_unreliable",
                ctx.t(
                    "reason.quote_unreliable",
                    symbol=sym,
                    reasons=", ".join(put_reasons or ["no_strikes"]),
                ),
                "refused",
                alt_id=collar_id,
            )
        )
    else:
        put_ask = put_pick.quote.ask or 0.0
        call_pick, call_reasons = _pick_option(
            cc,
            OptionRight.CALL,
            call_floor,
            k,
            ctx,
            min_strike=call_floor,
            accept=lambda q: (q.bid or 0.0) >= put_ask,
        )
        if call_pick is None:
            call_pick, call_reasons = _pick_option(
                cc, OptionRight.CALL, call_floor, k, ctx, min_strike=call_floor
            )
        if call_pick is None:
            out.append(
                _excluded(
                    "collar",
                    collar_label,
                    "quote_unreliable",
                    ctx.t("reason.quote_unreliable", symbol=sym, reasons=", ".join(call_reasons)),
                    "refused",
                    alt_id=collar_id,
                )
            )
        else:
            kp, kc = put_pick.quote.strike, call_pick.quote.strike
            expiry_s = put_pick.quote.expiry.isoformat()
            net = shares * (put_ask - (call_pick.quote.bid or 0.0)) + 2 * fees
            tax = [
                _tax(ctx, "tax.straddle_same_stock"),
                _tax(ctx, "tax.straddle_loss_deferral"),
                _tax(ctx, "tax.collar_is_straddle"),
                _tax(ctx, "tax.collar_band_narrow", band_width=(kc - kp) / s0),
            ]
            if lots.short_term or not lots.has_lots:
                tax.append(_tax(ctx, "tax.put_as_short_sale", lots_known=lots.has_lots))
                tax.append(_tax(ctx, "tax.holding_period_suspended", lots_known=lots.has_lots))
            if dy.q > 0:
                tax.append(_tax(ctx, "tax.qualified_dividend_days"))
            tax.append(_tax(ctx, "tax.carrying_costs_capitalized", applies_if="margin interest"))
            tax += _qcc_flags(ctx, cc, kc)
            tax += _lots_unknown_flag(ctx, [sym])
            uncovered = ctx.shares_held.get(sym, 0.0) - shares
            notes = [ctx.t("note.rn_prob")]
            if uncovered > QTY_EPS:
                notes.append(ctx.t("note.collar_uncovered", n=fmt_num(uncovered, 1), symbol=sym))
            collar = _alt(
                "collar",
                ctx.t(
                    "alt.collar",
                    symbol=sym,
                    kp=_fmt_strike(kp),
                    kc=_fmt_strike(kc),
                    expiry=expiry_s,
                    shares=int(shares),
                ),
                "available",
                id=f"collar_{sym.lower()}_{_fmt_strike(kp)}_{_fmt_strike(kc)}_"
                f"{put_pick.quote.expiry:%Y%m%d}",
                instrument=sym,
                legs=[_option_leg(put_pick, cc, "long", k), _option_leg(call_pick, cc, "short", k)],
                hedge_notional=shares * s0,
                coverage=shares * s0 / target.value if target.value > 0 else None,
                cost_today=net,
                cost_over_horizon=net,
                carry_per_year=net / cc.t,
                max_loss_hedge_leg=shares * (s0 - kp) + net,
                protection=ProtectionRange(
                    underlier=sym, lower_price=None, upper_price=kp, upside_cap_price=kc
                ),
                capital_needed=max(net, 0.0),
                capital_rule="calls_covered_by_stock",
                half_spread_cost=(
                    ((put_pick.quote.ask or 0) - (put_pick.quote.bid or 0))
                    + ((call_pick.quote.ask or 0) - (call_pick.quote.bid or 0))
                )
                / 2.0
                * shares,
                rn_prob_itm=put_pick.rn_prob_itm,
                facts={
                    "shares_covered": shares,
                    "shares_uncovered": max(uncovered, 0.0),
                    "max_loss_on_collared_shares": shares * (s0 - kp) + net,
                },
                flags=["strike_shifted_for_liquidity"]
                if put_pick.shifted or call_pick.shifted
                else [],
                notes=notes,
                tax_flags=tax,
            )
            _early_assignment(ctx, cc, call_pick, collar)

            def collar_fn(m: Mapping[str, float], s: HedgeScenario, kp=kp, kc=kc, net=net):
                nt = s0 * (1 + m[sym])
                return shares * (max(kp - nt, 0.0) - max(nt - kc, 0.0)) - net

            out.append(_Built(collar, _Payoff(needs=(sym,), fn=collar_fn), sym, s0))
    # -- covered call
    if call_floor is None:
        out.append(
            _excluded(
                "covered_call",
                cc_label,
                "quote_unreliable",
                ctx.t("reason.quote_unreliable", symbol=sym, reasons="no_strikes"),
                "refused",
                alt_id=cc_id,
            )
        )
        return out
    cpick, creasons = _pick_option(cc, OptionRight.CALL, call_floor, k, ctx, min_strike=s0)
    if cpick is None:
        out.append(
            _excluded(
                "covered_call",
                cc_label,
                "quote_unreliable",
                ctx.t("reason.quote_unreliable", symbol=sym, reasons=", ".join(creasons)),
                "refused",
                alt_id=cc_id,
            )
        )
        return out
    kc = cpick.quote.strike
    bid = cpick.quote.bid or 0.0
    credit = shares * bid - fees
    tax = _qcc_flags(ctx, cc, kc)
    if dy.q > 0:
        tax.append(_tax(ctx, "tax.qualified_dividend_days"))
    tax += _lots_unknown_flag(ctx, [sym])
    covered = _alt(
        "covered_call",
        ctx.t(
            "alt.covered_call",
            symbol=sym,
            kc=_fmt_strike(kc),
            expiry=cpick.quote.expiry.isoformat(),
            shares=int(shares),
        ),
        "available",
        id=f"covered_call_{sym.lower()}_{_fmt_strike(kc)}_{cpick.quote.expiry:%Y%m%d}",
        instrument=sym,
        legs=[_option_leg(cpick, cc, "short", k)],
        hedge_notional=shares * s0,
        coverage=shares * s0 / target.value if target.value > 0 else None,
        cost_today=-credit,
        cost_over_horizon=-credit,
        carry_per_year=-credit / cc.t,
        max_loss_hedge_leg=None,
        protection=ProtectionRange(
            underlier=sym, lower_price=s0 - bid, upper_price=s0, upside_cap_price=kc
        ),
        capital_needed=0.0,
        capital_rule="calls_covered_by_stock",
        half_spread_cost=((cpick.quote.ask or 0) - bid) / 2.0 * shares,
        breakeven_price=s0 - bid,
        facts={"premium_per_share": bid, "cushion_pct": bid / s0},
        flags=["no_floor"] + (["strike_shifted_for_liquidity"] if cpick.shifted else []),
        notes=[ctx.t("note.covered_call_floor", premium=fmt_num(bid), pct=fmt_pct(bid / s0))],
        tax_flags=tax,
    )
    _early_assignment(ctx, cc, cpick, covered)

    def cc_fn(m: Mapping[str, float], s: HedgeScenario) -> float:
        return -shares * max(s0 * (1 + m[sym]) - kc, 0.0) + credit

    out.append(_Built(covered, _Payoff(needs=(sym,), fn=cc_fn), sym, s0))
    return out


# ---------------------------------------------------------------------------
# Hard refusals


def _enforce_refusals(b: _Built, cap_notional: float | None, ctx: _Ctx) -> None:
    """Research 7.1, checked on every priced row after it is built."""
    alt = b.alt
    if alt.status in ("excluded", "refused", "not_evaluated"):
        return
    longs_puts = [
        leg
        for leg in alt.legs
        if leg.asset == "option" and leg.side == "long" and leg.right is OptionRight.PUT
    ]
    used_shares: dict[str, float] = {}
    for leg in alt.legs:
        if leg.asset != "option" or leg.side != "short":
            continue
        ok = False
        if leg.right is OptionRight.CALL:
            need = leg.quantity * leg.multiplier
            used = used_shares.get(leg.symbol, 0.0) + need
            ok = used <= _free_shares(ctx, leg.symbol) + _EPS
            used_shares[leg.symbol] = used
        elif leg.right is OptionRight.PUT:
            ok = any(
                lp.symbol == leg.symbol
                and lp.expiry == leg.expiry
                and (lp.strike or 0) > (leg.strike or 0)
                and lp.quantity >= leg.quantity - _EPS
                for lp in longs_puts
            )
        if not ok:
            alt.status, alt.reason_code, alt.reason = "refused", "naked", ctx.t("reason.naked")
            b.payoff = None
            return
    if (
        cap_notional is not None
        and alt.kind in ("short_etf", "inverse_fund", "put", "put_spread")
        and alt.hedge_notional is not None
        and alt.hedge_notional > ctx.cap * cap_notional + 1e-6
    ):
        alt.status, alt.reason_code = "refused", "over_cap"
        alt.reason = ctx.t("reason.over_cap", cap=fmt_pct(ctx.cap, 0))
        b.payoff = None


# ---------------------------------------------------------------------------
# Claims


def _claim(
    b: _Built,
    suggestion_id: str,
    target: HedgeTarget,
    default_underlier: str,
    default_price: float,
    horizon_days: int,
    expiry: date | None,
    env: _ScenarioEnv,
    band: float | None,
    window: list[date],
    chain_info: tuple[str | None, date | None],
    ctx: _Ctx,
) -> HedgeClaim:
    p = ctx.params
    und = b.underlier or default_underlier
    px = b.underlier_price or default_price
    trigger = round(p.claim_trigger_moneyness * px, 2)
    end = ctx.as_of + timedelta(days=horizon_days)
    checkpoints = sorted(
        {ctx.as_of + timedelta(days=d) for d in p.checkpoint_days if d < horizon_days} | {end}
    )
    alt = b.alt
    scen_pnl = {c.scenario_id: c.total_pnl for c in alt.scenarios}
    trig = HedgeScenario(id="claim_trigger", title="claim trigger", moves={und: trigger / px - 1.0})
    offset = None
    cell = _evaluate_cells(b.payoff, [trig], env)[0] if b.payoff or alt.kind == "unhedged" else None
    if cell is not None and cell.status == "evaluated" and (cell.unhedged_pnl or 0) < 0:
        offset = _f((cell.hedge_pnl or 0.0) / -(cell.unhedged_pnl or 1.0))
    frozen = FrozenInputs(
        target={
            s: FrozenHolding(
                quantity=(v / ctx.spot[s]) if ctx.spot.get(s) else None,
                price=ctx.spot.get(s),
                value=v,
            )
            for s, v in target.members.items()
        },
        legs=alt.legs,
        underlier=und,
        underlier_price=px,
        beta=b.beta,
        te_ann=b.te,
        he_oos=b.he,
        risk_free=ctx.rf,
        dividend_yield=ctx.div(und).q if und in ctx.spot else None,
        fees=p.fee_per_contract * sum(leg.quantity for leg in alt.legs if leg.asset == "option"),
        chain_source=chain_info[0],
        chain_as_of=chain_info[1],
        returns_window=window,
    )
    statement = ctx.t("claim.statement", symbol=und, price=fmt_num(trigger), end=end.isoformat())
    spec = VerificationSpec(
        metric=Metric.PRICE_LEVEL,
        subject=und,
        comparator=Comparator.LE,
        threshold=trigger,
        horizon_days=min(max(horizon_days, 1), 730),
        start_date=ctx.as_of,
        statement=statement,
    )
    return HedgeClaim(
        claim_id=f"{suggestion_id}:{alt.id}",
        suggestion_id=suggestion_id,
        alt_id=alt.id,
        created_asof=ctx.as_of,
        horizon_end=expiry or end,
        checkpoints=checkpoints,
        frozen=frozen,
        condition=ClaimCondition(symbol=und, trigger_price=trigger, window_days=horizon_days),
        predictions=ClaimPredictions(
            scenario_pnl=scen_pnl,
            band_1sigma=band,
            cost_if_no_condition=alt.cost_over_horizon,
            offset_at_trigger=offset,
            rn_prob_itm=alt.rn_prob_itm,
        ),
        verification=spec,
    )


# ---------------------------------------------------------------------------
# One suggestion


def _target_returns(target: HedgeTarget, ctx: _Ctx) -> pd.Series:
    frame = ctx.window_returns()[list(target.members)].dropna()
    w = pd.Series(target.members) / target.value
    return frame @ w.reindex(frame.columns)


def _underlying_key(symbol: str, ctx: _Ctx) -> str | None:
    """The underlying a fund tracks: its ``index_key`` in the universe, else
    :data:`SAME_UNDERLYING`; ``None`` when unknown (stocks included)."""
    sym = symbol.upper()
    for c in ctx.universe:
        if c.symbol == sym and c.index_key:
            return c.index_key
    for key, funds in SAME_UNDERLYING.items():
        if sym in funds:
            return key
    return None


def _same_as_target(symbol: str, target: HedgeTarget, ctx: _Ctx) -> bool:
    """``symbol`` is the target itself, or every member of the target tracks
    the same underlying as ``symbol`` (another gold trust for a gold trust)."""
    key = _underlying_key(symbol, ctx)
    return all(
        m == symbol or (key is not None and _underlying_key(m, ctx) == key) for m in target.members
    )


def _candidates_for(target: HedgeTarget, ctx: _Ctx) -> tuple[list[CandidateInstrument], list[str]]:
    """Candidate funds for ``target`` and the symbols left out because they
    are the target or track the same underlying (not a hedge)."""
    tags = {t for s in target.members for t in ctx.tags.get(s, ())}
    out: list[CandidateInstrument] = []
    same: list[str] = []
    for c in ctx.universe:
        if c.leveraged_or_inverse:
            continue
        if not (not tags or c.symbol in GENERIC_CANDIDATES or tags & set(c.exposure_tags)):
            continue
        if _same_as_target(c.symbol, target, ctx):
            same.append(c.symbol)
            continue
        out.append(c)
    return out, same


def _is_fund(symbol: str, ctx: _Ctx) -> bool:
    for pos in ctx.snapshot.positions:
        inst = pos.instrument
        if inst.market_symbol == symbol and inst.asset_class in (AssetClass.ETF, AssetClass.FUND):
            return True
    # Brokers file some trusts (GLD) as stock; the fund lists know better.
    return any(c.symbol == symbol for c in ctx.universe) or symbol in {
        f for funds in SAME_UNDERLYING.values() for f in funds
    }


def _options_on_holding(target: HedgeTarget, ctx: _Ctx) -> str | None:
    """The symbol when ``target`` is one holding that is itself a liquid fund
    with listed options (a chain was supplied and its dollar volume, when
    known, is at least ``min_dollar_volume``); ``None`` otherwise."""
    if target.kind != "single":
        return None
    sym = next(iter(target.members))
    if not _is_fund(sym, ctx) or not any(und == sym for und, _ in ctx.chains):
        return None
    adv = ctx.adv.get(sym)
    if adv is not None and adv < ctx.params.min_dollar_volume:
        return None
    return sym


def _fmt_shares(n: float) -> str:
    return fmt_num(n, 0) if abs(n - round(n)) < 1e-6 else fmt_num(n, 2)


@dataclass
class _HoldingOptions:
    rows: list[_Built]
    cc: _ChainCtx | None
    priced: bool  # at least one contract fits
    size_part: str | None  # why no contract fits, for ``options_note``


def _holding_option_rows(sym: str, target: HedgeTarget, ctx: _Ctx) -> _HoldingOptions:
    """Put and put spread on the held fund itself, notional-matched to the
    holding (beta 1 by definition: no regression, no effectiveness figure)."""
    p = ctx.params
    put_label = ctx.t("alt.put_generic", symbol=sym)
    spread_label = ctx.t("alt.put_spread_generic", symbol=sym)

    def both(code: str, reason: str, status: AltStatus) -> list[_Built]:
        return [
            _excluded("put", put_label, code, reason, status),
            _excluded("put_spread", spread_label, code, reason, status),
        ]

    if not ctx.config.allow_options:
        reason = ctx.t("reason.options_not_allowed")
        return _HoldingOptions(both("options_not_allowed", reason, "excluded"), None, False, None)
    cc, why = _choose_chain(sym, ctx)
    if cc is None:
        reason = why or ctx.t("reason.no_chain", symbol=sym)
        return _HoldingOptions(both("no_chain", reason, "not_evaluated"), None, False, None)
    mult = p.contract_multiplier
    cs = size_contracts(target.value, cc.spot, mult, ctx.cap)
    if cs.contracts < 1:
        shares = ctx.shares_held.get(sym) or target.value / cc.spot
        part = ctx.t(
            "part.contract_over_position",
            symbol=sym,
            mult=fmt_num(mult, 0),
            shares=_fmt_shares(shares),
        )
        rows = both("zero_contracts", ctx.t("reason.zero_contracts", part=part), "not_evaluated")
        return _HoldingOptions(rows, cc, False, part)
    pick, reasons = _pick_option(
        cc, OptionRight.PUT, p.put_moneyness * cc.spot, cs.contracts, ctx, max_strike=cc.spot
    )
    if pick is None:
        reason = ctx.t(
            "reason.quote_unreliable", symbol=sym, reasons=", ".join(reasons or ["no_strikes"])
        )
        return _HoldingOptions(both("quote_unreliable", reason, "refused"), cc, True, None)
    holding = InstrumentMetrics(symbol=sym, status="ok", beta=1.0, price=cc.spot)
    rows = _put_alts(target, holding, cc, pick, cs.contracts, target.value, ctx, None)
    return _HoldingOptions(rows, cc, True, None)


def _rank(metrics: list[InstrumentMetrics], p: HedgeParams) -> list[InstrumentMetrics]:
    passing = sorted(
        (m for m in metrics if m.passes_effectiveness), key=lambda m: -(m.he_oos or 0.0)
    )
    if not passing:
        return []
    top = passing[0].he_oos or 0.0
    band = [m for m in passing if (m.he_oos or 0.0) >= top - p.top_band - _EPS]
    rest = [m for m in passing if m not in band]
    band.sort(
        key=lambda m: (
            {True: 0, None: 1, False: 2}[m.liquid_put_at_target],
            m.rounding_error if m.rounding_error is not None else 9.0,
            -(m.dollar_volume or 0.0),
            -(m.he_oos or 0.0),
        )
    )
    return band + rest


def _option_target(
    m: InstrumentMetrics, target_value: float, ctx: _Ctx
) -> tuple[_ChainCtx | None, _OptionPick | None, ContractSizing | None, str | None, list[str]]:
    if not m.price or not m.beta:
        return None, None, None, None, []
    cc, why = _choose_chain(m.symbol, ctx)
    if cc is None:
        return None, None, None, why, []
    sizing = size_contracts(m.beta * target_value, cc.spot, ctx.params.contract_multiplier, ctx.cap)
    k = max(sizing.contracts, 1)
    pick, reasons = _pick_option(
        cc, OptionRight.PUT, ctx.params.put_moneyness * cc.spot, k, ctx, max_strike=cc.spot
    )
    return cc, pick, sizing, None, reasons


def _build_suggestion(
    assessment: TargetAssessment, ctx: _Ctx, prior_status: SuggestionStatus
) -> HedgeSuggestion:
    p = ctx.params
    target = assessment.target
    sid = f"hs_{ctx.as_of.isoformat()}_{target.id}_v1"
    target_r = _target_returns(target, ctx)
    window = [target_r.index[-p.window :][0].date(), target_r.index[-1].date()]
    frame = ctx.window_returns()
    horizon = p.target_tenor_days
    notes: list[str] = []
    flags: list[str] = []
    # A held liquid fund with listed options: options on it, no fund search.
    holding_fund = _options_on_holding(target, ctx)
    metrics: list[InstrumentMetrics] = []
    if holding_fund is None:
        candidates, same = _candidates_for(target, ctx)
        metrics = [
            _evaluate_candidate(
                target_r,
                frame[c.symbol] if c.symbol in frame else None,
                c.symbol,
                target.value,
                horizon,
                ctx,
            )
            for c in candidates
        ]
        # A fund that moves with the target almost exactly tracks the same
        # underlying even when no table says so.
        twins = [
            m.symbol
            for m in metrics
            if m.r_squared is not None and m.r_squared >= p.same_underlying_r2 - _EPS
        ]
        metrics = [m for m in metrics if m.symbol not in twins]
        if same or twins:
            notes.append(ctx.t("candidates_same", symbols=", ".join([*same, *twins])))
    # Option liquidity at the target strike, for the ranking tie-break.
    opt_cache: dict[str, tuple] = {}
    if ctx.config.allow_options:
        for m in metrics:
            if m.passes_effectiveness:
                res = _option_target(m, target.value, ctx)
                opt_cache[m.symbol] = res
                cc, pick, _, why, _r = res
                if cc is not None:
                    m.liquid_put_at_target = pick is not None
                    m.target_put_spread_pct = pick.check.spread_pct if pick else None
    ranked = _rank(metrics, p)
    selected = ranked[0] if ranked else None
    runners = ranked[1 : 1 + p.runners_up]
    best_he = max((m.he_oos for m in metrics if m.he_oos is not None), default=None)
    oos_short = False
    if holding_fund is not None:
        g3 = GateResult(id="G3", passed=True, detail=ctx.t("g3_self", symbol=holding_fund))
    elif selected is not None:
        g3 = GateResult(
            id="G3",
            passed=True,
            detail=ctx.t(
                "g3_pass",
                symbol=selected.symbol,
                he=fmt_num(selected.he_oos or 0, 3),
                min=fmt_num(ctx.config.min_hedge_effectiveness, 2),
            ),
        )
    elif best_he is None and any(m.status in ("ok", "no_price") for m in metrics):
        rows = len(target_r)
        need = p.window + p.min_train_obs
        detail = ctx.t("g3_short", need=need, window=p.window, train=p.min_train_obs, rows=rows)
        g3 = GateResult(id="G3", passed=False, detail=detail)
        oos_short = True
        flags.append("oos_history_short")
        ctx.not_evaluated.append(
            RiskNote(
                code="oos_history_short",
                symbols=list(target.members),
                weight=target.weight,
                message=f"{target.label}: {detail}",
            )
        )
    elif best_he is not None:
        g3 = GateResult(
            id="G3",
            passed=False,
            detail=ctx.t(
                "g3_fail",
                he=fmt_num(best_he, 3),
                min=fmt_num(ctx.config.min_hedge_effectiveness, 2),
            ),
        )
    else:
        g3 = GateResult(id="G3", passed=False, detail=ctx.t("g3_none"))
    assessment.gates.append(g3)
    if holding_fund is not None:
        notes.append(ctx.t("finding.options_on_holding", symbol=holding_fund))
    elif selected is None:
        key = "finding.no_oos" if oos_short else "finding.no_instrument"
        notes.append(tr(MESSAGES[key], ctx.lang))

    sizing: HedgeSizing | None = None
    if selected is not None and selected.price and selected.beta:
        n_h = selected.beta * target.value
        cs = size_contracts(n_h, selected.price, p.contract_multiplier, ctx.cap)
        sizing = HedgeSizing(
            instrument=selected.symbol,
            beta=selected.beta,
            target_value=target.value,
            hedge_notional=n_h,
            shares=int(math.floor(n_h / selected.price + _EPS)),
            share_notional=math.floor(n_h / selected.price + _EPS) * selected.price,
            contracts=cs,
            exceeds_net_liquidation=n_h > ctx.nav,
        )
        if sizing.exceeds_net_liquidation:
            flags.append("hedge_exceeds_net_liquidation")
            notes.append(ctx.t("exceeds_nav", notional=_money(ctx, n_h), nav=_money(ctx, ctx.nav)))
        if selected.beta_unstable:
            flags.append("beta_unstable")
            notes.append(
                ctx.t(
                    "beta_unstable",
                    symbol=selected.symbol,
                    lo=fmt_num(selected.rolling_beta_min or 0),
                    hi=fmt_num(selected.rolling_beta_max or 0),
                )
            )
        notes.append(ctx.t("ranked_by_regression"))

    # -- option instrument (research 4.1 smaller-contract fallback)
    option_m: InstrumentMetrics | None = None
    option_res = None
    fallback: str | None = None
    opt_reason_text: str | None = None
    if selected is not None and ctx.config.allow_options:
        tol = ctx.config.sizing_tolerance

        def fits(res) -> bool:
            sz = res[2]
            return (
                res[1] is not None
                and sz is not None
                and sz.contracts >= 1
                and sz.coverage is not None
                and abs(sz.coverage - 1.0) <= tol + _EPS
            )

        sel_res = opt_cache.get(selected.symbol) or _option_target(selected, target.value, ctx)
        if fits(sel_res):
            option_m, option_res = selected, sel_res
        else:
            sel_liquid = sel_res[1] is not None
            for m in ranked[1:]:
                if sel_liquid and (m.contract_notional or 1e18) >= (
                    selected.contract_notional or 0
                ):
                    continue
                res = opt_cache.get(m.symbol) or _option_target(m, target.value, ctx)
                if fits(res):
                    option_m, option_res = m, res
                    if sel_liquid and sel_res[2] is not None:
                        why = ctx.t(
                            "fallback_rounding",
                            frm=selected.symbol,
                            coverage=fmt_pct(sel_res[2].coverage_ceil or 0, 0)
                            if sel_res[2].contracts == 0
                            else fmt_pct(sel_res[2].coverage or 0, 0),
                        )
                    else:
                        why = ctx.t("fallback_liquidity", frm=selected.symbol)
                    fallback = f"{selected.symbol} -> {m.symbol}"
                    notes.append(
                        ctx.t("contract_fallback", to=m.symbol, frm=selected.symbol, reason=why)
                    )
                    break
            if option_m is None and sel_liquid:
                option_m, option_res = selected, sel_res
                sz = sel_res[2]
                if sz is not None and sz.contracts >= 1:
                    flags.append("rounding_outside_tolerance")
                    notes.append(
                        ctx.t(
                            "rounding_outside",
                            k=sz.contracts,
                            symbol=selected.symbol,
                            coverage=fmt_pct(sz.coverage or 0.0, 0),
                        )
                    )
            if option_m is None:
                option_res = sel_res
                if sel_res[3]:
                    opt_reason_text = sel_res[3]
                else:
                    opt_reason_text = ctx.t(
                        "reason.quote_unreliable",
                        symbol=selected.symbol,
                        reasons=", ".join(sel_res[4] or ["no_strikes"]),
                    )

    holding_opts = _holding_option_rows(holding_fund, target, ctx) if holding_fund else None
    expiry: date | None = None
    chain_info: tuple[str | None, date | None] = (None, None)
    cc_used: _ChainCtx | None = None
    if option_m is not None and option_res and option_res[0] is not None:
        cc_used = option_res[0]
    elif holding_opts is not None and holding_opts.priced:
        cc_used = holding_opts.cc
    if cc_used is not None:
        cc0 = cc_used
        expiry = cc0.chain.expiry
        horizon = cc0.dte
        chain_info = (
            cc0.chain.provenance.source,
            cc0.chain.provenance.as_of or cc0.chain.provenance.fetched_at.date(),
        )
    if selected is not None and selected.te_ann is not None:
        selected.basis_band_1sigma = _f(
            selected.te_ann * math.sqrt(horizon / DAYS_PER_YEAR) * target.value
        )
        selected.horizon_days = horizon
    t_years = horizon / DAYS_PER_YEAR

    # -- scenario environment
    anchor = selected.symbol if selected else None
    test_idx = target_r.index[-p.window :]
    sub = frame.loc[frame.index.isin(test_idx)]
    betas_anchor: dict[str, float] = {}
    betas_market: dict[str, float] = {}
    syms = set(target.members) | {m.symbol for m in metrics} | {f.symbol for f in ctx.inverse_funds}
    for s in syms:
        if s not in sub:
            continue
        if anchor and anchor in sub and s != anchor:
            b = pair_beta(sub[s], sub[anchor], min_obs=p.min_return_days // 2)
            if b is not None:
                betas_anchor[s] = b
        if p.market_symbol in sub and s != p.market_symbol:
            b = pair_beta(sub[s], sub[p.market_symbol], min_obs=p.min_return_days // 2)
            if b is not None:
                betas_market[s] = b
    env = _ScenarioEnv(
        members=dict(target.members),
        anchor=anchor,
        betas_anchor=betas_anchor,
        betas_market=betas_market,
        market=p.market_symbol,
    )

    # -- overlap tests
    held_values = {s: v for s, v in ctx.values.items() if v > 0}
    overlaps: dict[str, OverlapResult] = {}

    def overlap_for(fund: str, value: float) -> OverlapResult | None:
        if ctx.tax_profile != "us_taxable":
            return None
        if fund not in overlaps:
            overlaps[fund] = etf_overlap(
                fund, value, ctx.holdings.get(fund), held_values, p.overlap_threshold
            )
        return overlaps[fund]

    # -- alternatives
    built: list[_Built] = []
    baseline = _Built(
        alt=_alt(
            "unhedged",
            ctx.t("alt.unhedged"),
            "available",
            cost_today=0.0,
            cost_over_horizon=0.0,
            carry_per_year=0.0,
            capital_needed=0.0,
        ),
        payoff=None,
        underlier=None,
        underlier_price=None,
        beta=selected.beta if selected else None,
        he=None,
        te=selected.te_ann if selected else None,
    )
    built.append(baseline)
    built.append(_trim(target, ctx))
    # Parts of the one sentence that says why no option row is priced.
    size_parts: list[str] = []
    if holding_opts is not None:
        # Shorting the holding itself is a trim; only options on it are compared.
        built.extend(holding_opts.rows)
        if holding_opts.size_part:
            size_parts.append(holding_opts.size_part)
    elif selected is None or sizing is None:
        for kind, key in (
            ("short_etf", "alt.short_etf_generic"),
            ("put", "alt.put_fund"),
            ("put_spread", "alt.put_spread_fund"),
        ):
            built.append(
                _excluded(
                    kind,
                    ctx.t(key),
                    "no_instrument",
                    ctx.t("reason.no_instrument"),
                    "not_evaluated",
                )
            )
    else:
        built.append(
            _short_etf(
                target,
                sizing,
                selected,
                t_years,
                ctx,
                overlap_for(selected.symbol, sizing.share_notional),
            )
        )
        cand_by_sym = {c.symbol: c for c in ctx.universe}
        idx_key = cand_by_sym[selected.symbol].index_key if selected.symbol in cand_by_sym else None
        for fund in ctx.inverse_funds:
            if idx_key is None or fund.index_key != idx_key:
                continue
            built.append(
                _inverse(
                    fund,
                    target,
                    target_r,
                    sizing,
                    selected.symbol,
                    t_years,
                    horizon,
                    ctx,
                    overlap_for(selected.symbol, sizing.hedge_notional),
                )
            )
        opt_sym = option_m.symbol if option_m is not None else selected.symbol
        put_label = ctx.t("alt.put_generic", symbol=opt_sym)
        spread_label = ctx.t("alt.put_spread_generic", symbol=opt_sym)
        if not ctx.config.allow_options:
            r = ctx.t("reason.options_not_allowed")
            built.append(_excluded("put", put_label, "options_not_allowed", r))
            built.append(_excluded("put_spread", spread_label, "options_not_allowed", r))
        elif option_m is None or option_res is None or option_res[1] is None:
            reason = opt_reason_text or ctx.t("reason.no_chain", symbol=selected.symbol)
            code = "quote_unreliable" if option_res and option_res[0] is not None else "no_chain"
            status: AltStatus = "refused" if code == "quote_unreliable" else "not_evaluated"
            built.append(_excluded("put", put_label, code, reason, status))
            built.append(_excluded("put_spread", spread_label, code, reason, status))
        else:
            cc0, pick0, cs0 = option_res[0], option_res[1], option_res[2]
            assert cc0 is not None and pick0 is not None and cs0 is not None
            n_opt = (option_m.beta or 0.0) * target.value
            if cs0.contracts < 1:
                part = ctx.t(
                    "part.contract_over_hedge",
                    symbol=option_m.symbol,
                    mult=fmt_num(cs0.multiplier, 0),
                    notional=_money(ctx, cs0.multiplier * cs0.price),
                    cap=fmt_pct(ctx.cap, 0),
                    hedge=_money(ctx, n_opt),
                )
                size_parts.append(part)
                r = ctx.t("reason.zero_contracts", part=part)
                built.append(_excluded("put", put_label, "zero_contracts", r, "not_evaluated"))
                built.append(
                    _excluded("put_spread", spread_label, "zero_contracts", r, "not_evaluated")
                )
            else:
                ov = overlap_for(option_m.symbol, cs0.contracts * cs0.multiplier * cc0.spot)
                built.extend(_put_alts(target, option_m, cc0, pick0, cs0.contracts, n_opt, ctx, ov))
    # Own-name options: held names with free 100-share lots, largest first. When
    # no member has one, the largest held member shows why (lot too small).
    held = [s for s in target.members if ctx.shares_held.get(s, 0.0) > 0 and s not in ctx.cash_like]
    own = [s for s in held if _free_shares(ctx, s) >= p.contract_multiplier - _EPS]
    for s in (own or held[:1])[: p.max_own_name_rows]:
        rows = _own_name_alts(s, target, ctx)
        built.extend(rows)
        if s != holding_fund and any(b.alt.reason_code == "lot_too_small" for b in rows):
            size_parts.append(
                ctx.t(
                    "part.lot_too_small",
                    symbol=s,
                    shares=_fmt_shares(_free_shares(ctx, s)),
                    mult=fmt_num(p.contract_multiplier, 0),
                )
            )
    # When no option row is priced and the ones that failed on contract size
    # would each repeat the same arithmetic, say it once instead.
    options_note: str | None = None
    option_kinds = ("put", "put_spread", "collar", "covered_call")
    option_rows = [b for b in built if b.alt.kind in option_kinds]
    size_rows = [b for b in option_rows if b.alt.reason_code in ("zero_contracts", "lot_too_small")]
    if size_rows and size_parts and not any(b.alt.status == "available" for b in option_rows):
        sep = "；" if ctx.lang == "zh" else "; "
        options_note = ctx.t("options_unpriced", parts=sep.join(size_parts))
        dropped = {id(b) for b in size_rows}
        built = [b for b in built if id(b) not in dropped]
        notes.insert(0, options_note)

    # -- refusals, budget, scenarios, claims
    cap_by_instrument: dict[str, float] = {}
    if holding_fund is not None:
        cap_by_instrument[holding_fund] = target.value
    for m in metrics:
        if m.beta and m.beta > 0:
            cap_by_instrument[m.symbol] = m.beta * target.value
    for b in built:
        cap = None
        if b.alt.kind == "inverse_fund" and sizing is not None:
            cap = sizing.hedge_notional
        elif b.alt.instrument:
            cap = cap_by_instrument.get(b.alt.instrument)
        _enforce_refusals(b, cap, ctx)
        if b.alt.status in ("available", "comparison_only"):
            _apply_budget(b.alt, ctx)
        if ctx.tax_profile != "us_taxable":
            b.alt.tax_flags = []
        priced = b.alt.status in ("available", "over_budget", "comparison_only")
        if priced and ctx.scenarios:
            b.alt.scenarios = _evaluate_cells(b.payoff, ctx.scenarios, env)
    default_und = selected.symbol if selected else next(iter(target.members))
    default_px = (selected.price if selected else None) or ctx.spot.get(default_und) or 0.0
    band = selected.basis_band_1sigma if selected else None
    for b in built:
        if b.alt.status in ("available", "over_budget", "comparison_only") and default_px > 0:
            b.alt.claim = _claim(
                b,
                sid,
                target,
                default_und,
                default_px,
                horizon,
                expiry,
                env,
                band,
                window,
                chain_info,
                ctx,
            )
    if ctx.scenarios:
        notes.append(ctx.t("scenarios_at_expiry"))

    priced_syms = {leg.symbol for b in built for leg in b.alt.legs if leg.asset != "fund"}
    if selected is not None:
        priced_syms.add(selected.symbol)
    dys = [ctx.div(s) for s in sorted(priced_syms) if s in ctx.spot]
    for dy in dys:
        if dy.method == "forward":
            notes.append(
                ctx.t(
                    "dividend_forward",
                    symbol=dy.symbol,
                    pct=fmt_pct(p.dividend_change_threshold, 0),
                    n=dy.payments,
                )
            )
        elif dy.method == "not_supplied" and dy.symbol in {
            leg.symbol for b in built for leg in b.alt.legs if leg.asset == "option"
        }:
            notes.append(ctx.t("dividend_missing", symbol=dy.symbol))

    return HedgeSuggestion(
        suggestion_id=sid,
        created_asof=ctx.as_of,
        status=prior_status,
        target=target,
        triggers=assessment.triggers,
        severity=assessment.severity or 0.0,
        factor_r2=selected.r_squared if selected else None,
        idio_share=_f(1.0 - selected.r_squared) if selected and selected.r_squared else None,
        instrument=selected,
        runners_up=runners,
        candidates=metrics,
        sizing=sizing,
        option_instrument=option_m.symbol if option_m else holding_fund,
        contract_fallback=fallback,
        options_on_holding=holding_fund is not None,
        options_note=options_note,
        expiry=expiry,
        horizon_days=horizon,
        dividend_yields=dys,
        alternatives=[b.alt for b in built],
        overlap=list(overlaps.values()),
        returns_window=window,
        flags=flags,
        notes=notes,
        disclaimer=tr(DISCLAIMER, ctx.lang),
    )


# ---------------------------------------------------------------------------
# Entry point


def build_hedge_report(
    snapshot: PortfolioSnapshot,
    returns: pd.DataFrame,
    as_of: date,
    *,
    spot: Mapping[str, float],
    config: HedgingConfig | None = None,
    params: HedgeParams | None = None,
    weights: Mapping[str, float] | None = None,
    chains: Sequence[OptionChain] = (),
    scenarios: Sequence[HedgeScenario] = (),
    risk_free: RateInput | None = None,
    dividends: Mapping[str, Sequence[CorporateAction]] | None = None,
    dollar_volume: Mapping[str, float] | None = None,
    holdings: Mapping[str, HoldingsSnapshot] | None = None,
    risk: RiskReport | None = None,
    sleeves: Sequence[SleeveDefinition] = (),
    exposure_tags: Mapping[str, Sequence[str]] | None = None,
    universe: Sequence[CandidateInstrument] = DEFAULT_UNIVERSE,
    inverse_funds: Sequence[InverseFund] = DEFAULT_INVERSE_FUNDS,
    prior: Mapping[str, PriorHedgeState] | None = None,
    tax_profile: str = "us_taxable",
    lang: str = "en",
) -> HedgeReport:
    """Qualify concentrations, pick and size hedge instruments, and price the
    alternatives on one table (see the module docstring).

    ``returns``: daily simple returns of ``adj_close`` (columns = upper-case
    symbols, ``DatetimeIndex``), covering the held names, the candidate funds,
    the market symbol and, where available, the inverse funds; at least
    ``2 x window`` rows for the out-of-sample test. ``spot``: latest close
    (split-adjusted, not dividend-adjusted) per symbol, used for contract
    notionals and option pricing. ``weights``: signed exposure / net
    liquidation per market symbol (delta-adjusted, from the exposure module);
    derived from the snapshot's stock and fund positions when omitted.
    ``chains``: option chains (any underlyings and expiries); ``scenarios``:
    stress moves (see :func:`scenarios_from_report`); ``risk_free``: the
    T-bill rate; ``dividends``: corporate actions per symbol (for the dividend
    yield); ``dollar_volume``: 20-day median dollar volume; ``holdings``: fund
    holdings for the overlap test; ``risk``: its correlation clusters become
    targets; ``prior``: the previous run's state per target id (hysteresis and
    cool-down). Nothing is fetched here."""
    cfg = config or HedgingConfig()
    p = params or HedgeParams()
    nav = snapshot.net_liquidation
    if not math.isfinite(nav) or nav <= 0:
        raise ValueError("net liquidation must be positive")
    frame = returns.copy()
    frame.index = date_index(frame.index, "returns")
    frame.columns = [str(c).upper() for c in frame.columns]
    frame = frame.sort_index()
    rf = continuous_rate(risk_free) if risk_free is not None else None
    ctx = _Ctx(
        snapshot=snapshot,
        returns=frame,
        as_of=as_of,
        config=cfg,
        params=p,
        lang=lang,
        nav=nav,
        weights={},
        values={},
        spot={k.upper(): float(v) for k, v in spot.items() if v and math.isfinite(v) and v > 0},
        adv={k.upper(): float(v) for k, v in (dollar_volume or {}).items() if math.isfinite(v)},
        chains={(c.underlying.upper(), c.expiry): c for c in chains},
        scenarios=list(scenarios),
        rf=rf,
        dividends={k.upper(): v for k, v in (dividends or {}).items()},
        holdings={k.upper(): v for k, v in (holdings or {}).items()},
        universe=list(universe),
        inverse_funds=list(inverse_funds),
        tags={k.upper(): v for k, v in (exposure_tags or {}).items()},
        tax_profile=tax_profile,
        cash_like={s.upper() for s in p.cash_like_symbols},
    )
    report_kw: dict[str, Any] = {
        "as_of": as_of,
        "language": "zh" if lang == "zh" else "en",
        "base_currency": snapshot.base_currency,
        "config": cfg,
        "params": p,
        "risk_free": rf,
        "scenarios": list(scenarios),
        "disclaimer": tr(DISCLAIMER, lang),
    }
    if not cfg.enabled:
        ctx.note("disabled", ctx.t("disabled"))
        return HedgeReport(
            enabled=False,
            portfolio=None,
            targets=[],
            suggestions=[],
            not_evaluated=[],
            notes=ctx.notes,
            **report_kw,
        )

    if snapshot.base_currency.upper() != "USD":
        msg = ctx.t("base_currency", currency=snapshot.base_currency)
        ctx.not_evaluated.append(RiskNote(code="base_currency", message=msg))
        return HedgeReport(
            enabled=True,
            portfolio=None,
            targets=[],
            suggestions=[],
            not_evaluated=ctx.not_evaluated,
            notes=ctx.notes,
            **report_kw,
        )
    if weights is not None:
        bad = sorted(str(k) for k, v in weights.items() if not math.isfinite(float(v)))
        if bad:
            raise ValueError(f"weights must be finite: {', '.join(bad)}")
    ctx.weights = (
        {k.upper(): float(v) for k, v in weights.items()}
        if weights is not None
        else _weights_from_snapshot(ctx)
    )
    base_ccy = snapshot.base_currency.upper()
    for pos in snapshot.positions:
        inst = pos.instrument
        if inst.asset_class is not AssetClass.CASH and inst.currency.upper() != base_ccy:
            ctx.foreign.add(inst.market_symbol)
    foreign = sorted(s for s in ctx.foreign if s in ctx.weights)
    if foreign:
        w_f = sum(abs(ctx.weights[s]) for s in foreign)
        ctx.not_evaluated.append(
            RiskNote(
                code="foreign_currency",
                symbols=foreign,
                weight=w_f,
                message=ctx.t(
                    "foreign_currency",
                    symbols=", ".join(foreign),
                    weight=fmt_pct(w_f),
                    currency=snapshot.base_currency,
                ),
            )
        )
    ctx.values = {s: w * nav for s, w in ctx.weights.items()}
    for pos in snapshot.positions:
        inst = pos.instrument
        if inst.asset_class in (AssetClass.STOCK, AssetClass.ETF) and pos.quantity > 0:
            sym = inst.market_symbol
            ctx.shares_held[sym] = ctx.shares_held.get(sym, 0.0) + pos.quantity
        if inst.is_option and inst.right is OptionRight.CALL and pos.quantity < 0:
            sym = inst.market_symbol
            ctx.short_call_shares[sym] = ctx.short_call_shares.get(sym, 0.0) + abs(pos.quantity) * (
                inst.multiplier or p.contract_multiplier
            )
    if rf is None:
        ctx.note("no_rate", ctx.t("no_rate"))
    if not scenarios:
        ctx.note("no_scenarios", ctx.t("no_scenarios"))

    snap_age = sessions_between(snapshot.as_of, as_of, p.holidays)
    measures = _portfolio_measures(ctx, risk)
    if snap_age > p.max_snapshot_age_sessions:
        ctx.note(
            "snapshot_stale",
            ctx.t(
                "snapshot_stale",
                snap=snapshot.as_of.isoformat(),
                sessions=snap_age,
                as_of=as_of.isoformat(),
                max=p.max_snapshot_age_sessions,
            ),
        )
        return HedgeReport(
            enabled=True,
            portfolio=measures,
            targets=[],
            suggestions=[],
            not_evaluated=ctx.not_evaluated,
            notes=ctx.notes,
            **report_kw,
        )

    targets = _build_targets(ctx, measures, sleeves, risk)
    prior = prior or {}
    assessments: list[TargetAssessment] = []
    for target in targets:
        triggers = _assess_triggers(target, ctx, measures, prior.get(target.id))
        sev = _severity(triggers)
        gates = [GateResult(id="G1", passed=True, detail=ctx.t("g1"))]
        missing = [s for s in target.members if s not in frame.columns]
        complete = frame.iloc[:0] if missing else frame[list(target.members)].dropna()
        complete = complete.loc[complete.index <= pd.Timestamp(as_of)]
        rows = len(complete.iloc[-p.window :])
        last = complete.index[-1].date() if len(complete) else None
        stale = last is not None and (as_of - last).days > p.max_returns_staleness_days
        g2 = not missing and rows >= p.min_return_days and not stale
        gates.append(
            GateResult(
                id="G2",
                passed=g2,
                detail=ctx.t(
                    "g2", rows=rows, min=p.min_return_days, snap=snapshot.as_of.isoformat()
                ),
            )
        )
        reason = None
        if sev is None:
            reason = ctx.t("no_trigger")
        elif missing:
            reason = ctx.t("target_missing_returns", label=target.label, symbols=", ".join(missing))
            ctx.not_evaluated.append(
                RiskNote(
                    code="target_missing_returns",
                    symbols=missing,
                    weight=target.weight,
                    message=reason,
                )
            )
        elif stale and last is not None:
            reason = ctx.t(
                "target_stale_returns",
                label=target.label,
                last=last.isoformat(),
                days=p.max_returns_staleness_days,
                as_of=as_of.isoformat(),
            )
            ctx.not_evaluated.append(
                RiskNote(
                    code="target_stale_returns",
                    symbols=list(target.members),
                    weight=target.weight,
                    message=reason,
                )
            )
        elif not g2:
            reason = ctx.t(
                "target_short_history", label=target.label, rows=rows, min=p.min_return_days
            )
            ctx.not_evaluated.append(
                RiskNote(
                    code="target_short_history",
                    symbols=list(target.members),
                    weight=target.weight,
                    message=reason,
                )
            )
        assessments.append(
            TargetAssessment(
                target=target,
                triggers=triggers,
                gates=gates,
                severity=sev,
                qualified=sev is not None and g2,
                shown=False,
                reason=reason,
            )
        )

    # Order, subsumption and cap.
    qualified = sorted(
        (a for a in assessments if a.qualified), key=lambda a: (-(a.severity or 0), a.target.id)
    )
    shown: list[TargetAssessment] = []
    suggestions: list[HedgeSuggestion] = []
    for a in qualified:
        mem = set(a.target.members)
        cover = next(
            (
                s
                for s in shown
                if s.target.kind != "single"
                and s.target.kind != "portfolio"
                and mem < set(s.target.members)
                and (s.severity or 0) >= (a.severity or 0)
            ),
            None,
        )
        if cover is not None:
            a.reason = ctx.t("not_shown_covered", other=cover.target.label)
            continue
        if len(shown) >= p.max_suggestions:
            a.reason = ctx.t("not_shown_cap", n=p.max_suggestions)
            continue
        status: SuggestionStatus = "active"
        pr = prior.get(a.target.id)
        if pr and pr.issued_on is not None:
            ago = sessions_between(pr.issued_on, as_of, p.holidays)
            rise_ok = (
                pr.severity is not None
                and (a.severity or 0) >= pr.severity * (1 + p.reissue_severity_rise) - _EPS
            )
            if ago < p.cooldown_sessions and not rise_ok:
                status = "cooldown"
                a.gates.append(
                    GateResult(
                        id="G5",
                        passed=False,
                        detail=ctx.t(
                            "cooldown",
                            issued=pr.issued_on.isoformat(),
                            sessions=ago,
                            n=p.cooldown_sessions,
                            rise=fmt_pct(p.reissue_severity_rise, 0),
                        ),
                    )
                )
        if status == "active":
            a.gates.append(GateResult(id="G5", passed=True, detail=ctx.t("g5_ok")))
        sug = _build_suggestion(a, ctx, status)
        # G4 materiality, on the computed hedge notional.
        n_h = sug.sizing.hedge_notional if sug.sizing else a.target.value
        contract_notionals = [
            m.contract_notional
            for m in sug.candidates
            if m.passes_effectiveness and m.contract_notional
        ]
        floor = max(p.min_hedge_notional, 0.5 * min(contract_notionals, default=0.0))
        g4 = n_h >= floor - _EPS
        a.gates.append(
            GateResult(
                id="G4",
                passed=g4,
                detail=ctx.t("g4", notional=_money(ctx, n_h), floor=_money(ctx, floor)),
            )
        )
        if not g4:
            a.qualified = False
            a.reason = ctx.t("not_material", notional=_money(ctx, n_h), floor=_money(ctx, floor))
            continue
        a.shown = True
        a.suggestion_id = sug.suggestion_id
        shown.append(a)
        suggestions.append(sug)

    return HedgeReport(
        enabled=True,
        portfolio=measures,
        targets=assessments,
        suggestions=suggestions,
        not_evaluated=ctx.not_evaluated,
        notes=ctx.notes,
        **report_kw,
    )


# ---------------------------------------------------------------------------
# Findings


def _finding_id(run_id: str, key: str) -> str:
    return hashlib.sha1(f"{run_id}|{key}".encode()).hexdigest()[:16]


def _trigger_text(t: TriggerResult, lang: str, titles: Mapping[str, str]) -> str:
    if t.id == "T5":
        return tr(
            MESSAGES["trigger.T5"],
            lang,
            market=t.detail or "SPY",
            value=fmt_num(t.value or 0),
            threshold=fmt_num(t.threshold),
        )
    if t.id == "T4":
        return tr(
            MESSAGES["trigger.T4"],
            lang,
            value=fmt_pct(t.value or 0),
            # Reports stored before scenario_id existed kept the id in detail.
            scenario=titles.get(t.scenario_id or t.detail or "", t.detail or "-"),
            threshold=fmt_pct(t.threshold),
        )
    return tr(
        MESSAGES[f"trigger.{t.id}"],
        lang,
        value=fmt_pct(t.value or 0),
        threshold=fmt_pct(t.threshold),
    )


def hedge_findings(
    report: HedgeReport,
    run_id: str,
    created_at: datetime,
    lang: str = "en",
    facts_root: str = "hedging",
) -> list[Finding]:
    """One finding of kind ``hedge`` per active suggestion. The text is an
    analysis of alternatives, never an instruction; it quotes only quantities
    from the report (which are within the configured caps), and carries the
    disclaimer and the claim's verification spec. ``facts_root`` is the key of
    the report in the run's facts JSON."""
    out: list[Finding] = []
    # Scenarios are named by the titles the caller passed in, never by id.
    titles = {s.id: s.title for s in report.scenarios}
    for i, sug in enumerate(report.suggestions):
        if sug.status != "active":
            continue
        root = f"{facts_root}.suggestions.{i}"
        cur = report.base_currency
        t = sug.target
        title = tr(MESSAGES["finding.title"], lang, label=t.label, weight=fmt_pct(t.weight))
        lines: list[str] = []
        fired = [_trigger_text(x, lang, titles) for x in sug.triggers if x.fired]
        sep = "；" if lang == "zh" else "; "
        lines.append(tr(MESSAGES["finding.triggers"], lang, items=sep.join(fired)))
        evidence = [
            Evidence(
                kind=EvidenceKind.FACT,
                ref=f"{root}.target.weight",
                label="weight",
                value=fmt_pct(t.weight),
            ),
            Evidence(
                kind=EvidenceKind.FACT,
                ref=f"{root}.severity",
                label="severity",
                value=fmt_num(sug.severity),
            ),
        ]
        inst = sug.instrument
        if sug.options_on_holding:
            lines.append(
                tr(MESSAGES["finding.options_on_holding"], lang, symbol=next(iter(t.members)))
            )
        elif inst is not None and inst.r_squared is not None:
            lines.append(
                tr(
                    MESSAGES["finding.coverable"],
                    lang,
                    symbol=inst.symbol,
                    r2=fmt_pct(inst.r_squared, 0),
                    idio=fmt_pct(1.0 - inst.r_squared, 0),
                    band="±" + fmt_money(inst.basis_band_1sigma or 0.0, cur),
                    days=sug.horizon_days,
                )
            )
            evidence.append(
                Evidence(
                    kind=EvidenceKind.FACT,
                    ref=f"{root}.factor_r2",
                    label="factor_r2",
                    value=fmt_pct(inst.r_squared, 0),
                )
            )
            evidence.append(
                Evidence(
                    kind=EvidenceKind.FACT,
                    ref=f"{root}.instrument.basis_band_1sigma",
                    label="basis_band_1sigma",
                    value=fmt_money(inst.basis_band_1sigma or 0.0, cur),
                )
            )
        elif "oos_history_short" in sug.flags:
            lines.append(tr(MESSAGES["finding.no_oos"], lang))
        else:
            lines.append(tr(MESSAGES["finding.no_instrument"], lang))
        lines.append("")
        lines.append(tr(MESSAGES["finding.alternatives"], lang))
        not_shown: list[str] = []
        n_tax = 0
        for j, alt in enumerate(sug.alternatives):
            if alt.status not in ("available", "comparison_only") or alt.kind == "unhedged":
                if alt.status in ("excluded", "refused", "not_evaluated", "over_budget"):
                    not_shown.append(alt.label)
                continue
            n_tax += len(alt.tax_flags)
            if alt.kind == "trim":
                cost = tr(
                    MESSAGES["finding.cost_trim"],
                    lang,
                    amount=fmt_money(alt.capital_freed or 0.0, cur),
                )
            elif alt.cost_today and alt.cost_today > 0:
                cost = tr(MESSAGES["finding.cost_pay"], lang, amount=fmt_money(alt.cost_today, cur))
            elif alt.cost_today and alt.cost_today < 0:
                cost = tr(
                    MESSAGES["finding.cost_credit"], lang, amount=fmt_money(-alt.cost_today, cur)
                )
            else:
                cost = tr(
                    MESSAGES["finding.cost_none"],
                    lang,
                    carry=fmt_money(alt.carry_per_year or 0.0, cur),
                )
            cells = [c for c in alt.scenarios if c.status == "evaluated"]
            if cells:
                worst = min(cells, key=lambda c: c.unhedged_pnl or 0.0)
                scen = tr(
                    MESSAGES["finding.scenario"],
                    lang,
                    scenario=titles.get(worst.scenario_id, worst.scenario_id),
                    total=fmt_money(worst.total_pnl or 0.0, cur),
                    unhedged=fmt_money(worst.unhedged_pnl or 0.0, cur),
                )
            else:
                scen = tr(MESSAGES["finding.no_scenario"], lang)
            lines.append(
                tr(MESSAGES["finding.alt_line"], lang, label=alt.label, cost=cost, scenario=scen)
            )
            if alt.cost_today is not None:
                evidence.append(
                    Evidence(
                        kind=EvidenceKind.FACT,
                        ref=f"{root}.alternatives.{j}.cost_today",
                        label=f"{alt.id}.cost_today",
                        value=fmt_money(alt.cost_today, cur),
                    )
                )
        if sug.options_note:
            lines.append(sug.options_note)
        lines.append("")
        if not_shown:
            lines.append(tr(MESSAGES["finding.not_shown"], lang, items=sep.join(not_shown)))
        if n_tax:
            lines.append(tr(MESSAGES["finding.tax"], lang, n=n_tax))
        spec = None
        base = next((a for a in sug.alternatives if a.kind == "unhedged" and a.claim), None)
        if base is not None and base.claim is not None:
            spec = base.claim.verification
            lines.append(tr(MESSAGES["finding.check"], lang, statement=spec.statement))
        lines.append("")
        lines.append(f"*{tr(DISCLAIMER, lang)}*")
        body = "\n".join(lines)
        # The rule applies to this module's own wording. Text that comes from the
        # caller (target and sleeve labels, scenario ids) and symbols (a ticker
        # such as SAFE) are masked before the check so they cannot trip it.
        check = title + "\n" + body
        user_text = {t.label, *t.members, *(s.id for s in report.scenarios), *titles.values()}
        user_text |= {a.instrument for a in sug.alternatives if a.instrument}
        user_text |= {leg.symbol for a in sug.alternatives for leg in a.legs}
        for token in sorted((u for u in user_text if u), key=len, reverse=True):
            check = check.replace(token, "X")
        violations = wording_violations(check) if lang == "en" else []
        if violations:
            raise ValueError(f"hedge finding text breaks the neutral-wording rule: {violations}")
        sev = Severity.WATCH if sug.severity >= 1.5 else Severity.INFO
        key = f"hedge:{t.id}"
        out.append(
            Finding(
                id=_finding_id(run_id, key),
                run_id=run_id,
                created_at=created_at,
                agent="rules",
                kind=FindingKind.HEDGE,
                severity=sev,
                title=title,
                body=body,
                instrument_keys=list(t.members),
                evidence=evidence,
                suggested_action=None,
                verification=spec,
                dedupe_key=key,
            )
        )
    return out
