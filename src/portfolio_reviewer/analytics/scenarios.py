"""Scenario and stress tests: hypothetical factor shocks and historical replays.

Method (research ``analytics-method.md`` sections 4, 7, 8 and the cross-check):

* **Instantaneous.** Every scenario applies a move to today's holdings at
  once: no rebalancing, no time decay, no drift.
* **Hypothetical factor shocks** are moves of the factor proxies (``SPY -20%``,
  ``UUP +10%`` ...) or a change in the 10-year yield. Each is run in two modes:

  - *isolated*: the shocked factors move, every other factor stays at zero
    (easy to explain, but "SPY -20% while semis are unchanged" is inconsistent);
  - *consistent* (the headline): the other factors move by their conditional
    expectation ``E[f_u | f_s = x_s] = S_us S_ss^-1 x_s`` under the long-window
    factor covariance from :func:`analytics.factors.estimate_factor_covariance`.
    The implied moves are part of the result, so the assumption is visible.

  A position moves by ``sum_k beta_k f_k`` with its betas from
  :func:`analytics.factors.estimate_factor_model`.
* **Rates.** A yield change ``dy`` becomes an ``IEF`` return
  ``-D dy (+ 1/2 C dy^2)``. ``curve_move="10y"`` uses the empirical 10-year
  beta of IEF (``rates_proxy_duration_10y``, 6.79 in the research);
  ``"parallel"`` uses IEF's effective duration (6.92), and for that case a bond
  fund with a known effective duration (``bond_durations``) is priced from its
  own duration instead of its beta to IEF. The convexity term is added when the
  convexity is known and ``|D| > 10`` or ``|dy| > 100bp``. Convexity is in the
  usual years-squared unit: an iShares page value of 0.58 ("per 100") is 58.
* **Historical replays** use fixed close-to-close windows (``HISTORICAL_WINDOWS``,
  verified on 2026-12-12). Per position: (1) its own adjusted prices over the
  window (*observed*); (2) else a designated predecessor, e.g. ``SGOV -> BIL``
  (*proxy*, counted as observed); (3) else its factor model with today's betas
  and the factors' window returns (*modelled*), with a band of
  ``+- sigma_resid_daily * sqrt(trading days)``. A sector factor that did not
  exist yet is folded into the market factor (beta_MKT + beta_sector on SPY).
  The share of the result that is modelled is reported, and when more than
  ``max_modelled_share`` (half) of the absolute P&L is modelled, no total is
  given ("too little history to replay").
* **Options are always repriced in full** with Black-Scholes-Merton
  (``analytics.options``), never by delta: the underlying moves by its scenario
  return and the volatility is multiplied by the scenario's volatility
  multiplier. Hypothetical: ``1 + vol_per_market_drop * max(-SPY move, 0)``
  (default 2.5, so SPY -20% gives x1.5), capped at x3 and floored at x0.5;
  a scenario can set its own multiplier. Replays: ``VIX_end / VIX_start`` with
  the same cap and floor. One multiplier for all strikes (no skew); European
  pricing (puts with more than half a year left or in the money are flagged,
  since the early-exercise premium is then material).
* **Output.** P&L per scenario in base currency and as a fraction of net
  liquidation, per-position detail, and the method's limitations as notes.

Everything here is pure: no store, no network, no clock.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import Field, field_validator, model_validator

from ..i18n import Text, fmt_money, fmt_num, fmt_pct, tr
from ..models import QTY_EPS, AssetClass, Model, OptionRight, Position
from .exposure import OptionMarketInputs
from .factors import (
    MARKET,
    RATES,
    FactorCovariance,
    FactorModelReport,
    conditional_moves,
    factor_label,
)
from .options import bs_greeks, bs_price, implied_vol, year_fraction
from .returns import date_index
from .risk import RiskNote

ScenarioKind = Literal["hypothetical", "historical"]
ScenarioMode = Literal["isolated", "consistent", "replay"]
CurveMove = Literal["10y", "parallel"]
LineStatus = Literal["observed", "proxy", "modelled", "cash", "not_evaluated"]
MoveSource = Literal["shocked", "implied", "observed", "unavailable"]
RefusalReason = Literal["mostly_modelled", "incomplete", "no_covariance"]
LineReason = Literal[
    "no_betas",
    "factor_move_unavailable",
    "market_factor_unavailable",
    "no_price_history",
    "terms_missing",
    "no_spot",
    "no_vol",
    "invalid_inputs",
]


# ---------------------------------------------------------------------------
# Scenario definitions (data)


class HypotheticalScenario(Model):
    """A hypothetical shock. ``shocks``: factor proxy -> return (``-0.20`` =
    -20%). ``rate_shock_bp``: change in yield in basis points, turned into a
    return of the rates proxy; do not shock the rates proxy directly as well.
    ``vol_multiplier``: ``None`` = the rule in :class:`ScenarioParams`."""

    id: str
    title: Text
    shocks: dict[str, float] = Field(default_factory=dict)
    rate_shock_bp: float | None = None
    curve_move: CurveMove = "10y"
    vol_multiplier: float | None = Field(default=None, gt=0)

    @field_validator("shocks")
    @classmethod
    def _upper_shocks(cls, value: dict[str, float]) -> dict[str, float]:
        out: dict[str, float] = {}
        for k, v in value.items():
            if not math.isfinite(v) or v <= -1.0:
                raise ValueError(f"shock for {k} must be finite and above -100%")
            out[k.upper()] = float(v)
        return out

    @model_validator(mode="after")
    def _check(self) -> HypotheticalScenario:
        if not self.shocks and self.rate_shock_bp is None:
            raise ValueError(f"scenario {self.id!r} shocks nothing")
        if self.rate_shock_bp is not None and not math.isfinite(self.rate_shock_bp):
            raise ValueError(f"scenario {self.id!r}: rate shock must be finite")
        return self


class HistoricalWindow(Model):
    """A close-to-close historical window. ``vix_start`` / ``vix_end`` are the
    VIX closes on those dates (they set the option volatility multiplier).
    ``headline``: part of the short list shown on the main page."""

    id: str
    title: Text
    start: date
    end: date
    vix_start: float = Field(gt=0)
    vix_end: float = Field(gt=0)
    description: Text
    headline: bool = False

    @model_validator(mode="after")
    def _check(self) -> HistoricalWindow:
        if self.end <= self.start:
            raise ValueError(f"window {self.id!r} must end after it starts")
        return self


STANDARD_HYPOTHETICALS: tuple[HypotheticalScenario, ...] = (
    HypotheticalScenario(
        id="equity_bear",
        title={"en": "US stocks -20% (SPY)", "zh": "美股下跌 20%（SPY）"},
        shocks={MARKET: -0.20},
    ),
    HypotheticalScenario(
        id="rates_up",
        title={"en": "10-year yield +100bp", "zh": "10 年期收益率上升 100 个基点"},
        rate_shock_bp=100.0,
        curve_move="10y",
    ),
    HypotheticalScenario(
        id="dollar_up",
        title={
            "en": "US dollar index (DXY) +10%, via UUP",
            "zh": "美元指数（DXY）上涨 10%，以 UUP 代表",
        },
        shocks={"UUP": 0.10},
    ),
    HypotheticalScenario(
        id="gold_down",
        title={"en": "Gold -15% (GLD)", "zh": "黄金下跌 15%（GLD）"},
        shocks={"GLD": -0.15},
    ),
    HypotheticalScenario(
        id="semis_crash",
        title={"en": "Semiconductors -30% (SOXX)", "zh": "半导体下跌 30%（SOXX）"},
        shocks={"SOXX": -0.30},
    ),
    HypotheticalScenario(
        id="oil_spike",
        title={"en": "Oil futures +30% (USO)", "zh": "原油期货上涨 30%（USO）"},
        shocks={"USO": 0.30},
    ),
    HypotheticalScenario(
        id="stagflation",
        title={
            "en": "Stagflation: US stocks -15%, 10-year yield +100bp, oil futures +30%",
            "zh": "滞胀：美股下跌 15%，10 年期收益率上升 100 个基点，原油期货上涨 30%",
        },
        shocks={MARKET: -0.15, "USO": 0.30},
        rate_shock_bp=100.0,
        curve_move="10y",
    ),
)

# Peak / trough closes located on ^GSPC, VIX closes on the same dates
# (research section 4.2, re-verified in the cross-check).
HISTORICAL_WINDOWS: tuple[HistoricalWindow, ...] = (
    HistoricalWindow(
        id="gfc_full",
        title={"en": "Global financial crisis 2007-09", "zh": "2007-09 年全球金融危机"},
        start=date(2007, 10, 9),
        end=date(2009, 3, 9),
        vix_start=16.1,
        vix_end=49.7,
        description={
            "en": "S&P 500 peak to trough: -56.8%; Treasuries and gold rose.",
            "zh": "标普 500 从高点到低点下跌 56.8%；美国国债和黄金上涨。",
        },
        headline=True,
    ),
    HistoricalWindow(
        id="gfc_lehman",
        title={"en": "Lehman collapse, autumn 2008", "zh": "2008 年秋雷曼兄弟倒闭"},
        start=date(2008, 9, 2),
        end=date(2008, 11, 20),
        vix_start=22.0,
        vix_end=80.9,
        description={
            "en": "The sharpest leg of the financial crisis: S&P 500 -41.1%.",
            "zh": "金融危机中跌势最急的一段：标普 500 下跌 41.1%。",
        },
    ),
    HistoricalWindow(
        id="gfc_final",
        title={
            "en": "Final leg of the financial crisis, early 2009",
            "zh": "2009 年初金融危机最后一段",
        },
        start=date(2009, 1, 6),
        end=date(2009, 3, 9),
        vix_start=38.6,
        vix_end=49.7,
        description={
            "en": "S&P 500 -27.6%, led by banks; long Treasuries also fell.",
            "zh": "标普 500 下跌 27.6%，银行股领跌；长期国债同时下跌。",
        },
    ),
    HistoricalWindow(
        id="us_downgrade_2011",
        title={"en": "US credit downgrade, 2011", "zh": "2011 年美国主权信用评级下调"},
        start=date(2011, 7, 7),
        end=date(2011, 10, 3),
        vix_start=15.9,
        vix_end=45.5,
        description={
            "en": "S&P 500 -18.8% from the pre-downgrade high of 7 July (the cycle high was "
            "29 April; measured from there the fall was -19.4%).",
            "zh": "标普 500 从 7 月 7 日评级下调前的高点下跌 18.8%"
            "（本轮最高点在 4 月 29 日，从那里算跌幅为 19.4%）。",
        },
    ),
    HistoricalWindow(
        id="taper_2013",
        title={"en": "Taper tantrum, 2013", "zh": "2013 年缩减购债恐慌"},
        start=date(2013, 5, 21),
        end=date(2013, 6, 24),
        vix_start=13.4,
        vix_end=20.1,
        description={
            "en": "A rates shock: the 10-year yield rose 60bp and stocks and bonds fell together.",
            "zh": "利率冲击：10 年期收益率上升 60 个基点，股票和债券同时下跌。",
        },
    ),
    HistoricalWindow(
        id="china_2015",
        title={"en": "China devaluation, August 2015", "zh": "2015 年 8 月人民币贬值"},
        start=date(2015, 8, 17),
        end=date(2015, 8, 25),
        vix_start=13.0,
        vix_end=36.0,
        description={
            "en": "A one-week sell-off: SPY -11.1%, bonds roughly flat.",
            "zh": "一周内的急跌：SPY 下跌 11.1%，债券基本持平。",
        },
    ),
    HistoricalWindow(
        id="oil_china_2016",
        title={"en": "Oil and China, early 2016", "zh": "2016 年初原油与中国冲击"},
        start=date(2015, 12, 29),
        end=date(2016, 2, 11),
        vix_start=16.1,
        vix_end=28.1,
        description={
            "en": "S&P 500 -12.0% with oil futures -29%; Treasuries and gold rose.",
            "zh": "标普 500 下跌 12.0%，原油期货下跌 29%；美国国债和黄金上涨。",
        },
    ),
    HistoricalWindow(
        id="volmageddon_2018",
        title={"en": "Volatility spike, February 2018", "zh": "2018 年 2 月波动率飙升"},
        start=date(2018, 1, 26),
        end=date(2018, 2, 8),
        vix_start=11.1,
        vix_end=33.5,
        description={
            "en": "S&P 500 -10.2% in two weeks while VIX tripled; bonds fell too.",
            "zh": "两周内标普 500 下跌 10.2%，VIX 涨到三倍；债券也下跌。",
        },
    ),
    HistoricalWindow(
        id="q4_2018",
        title={"en": "Fourth quarter 2018", "zh": "2018 年第四季度"},
        start=date(2018, 9, 20),
        end=date(2018, 12, 24),
        vix_start=11.8,
        vix_end=36.1,
        description={
            "en": "S&P 500 -19.8% on rate and growth worries; oil futures -37%.",
            "zh": "利率和增长担忧下标普 500 下跌 19.8%；原油期货下跌 37%。",
        },
        headline=True,
    ),
    HistoricalWindow(
        id="covid_2020",
        title={"en": "COVID crash, 2020", "zh": "2020 年新冠疫情暴跌"},
        start=date(2020, 2, 19),
        end=date(2020, 3, 23),
        vix_start=14.4,
        vix_end=61.6,
        description={
            "en": "S&P 500 -33.9% in five weeks; Treasuries rose, oil futures -56%.",
            "zh": "五周内标普 500 下跌 33.9%；美国国债上涨，原油期货下跌 56%。",
        },
        headline=True,
    ),
    HistoricalWindow(
        id="rates_2022",
        title={"en": "2022 rate shock", "zh": "2022 年加息冲击"},
        start=date(2022, 1, 3),
        end=date(2022, 10, 12),
        vix_start=16.6,
        vix_end=33.6,
        description={
            "en": "Rising rates with falling stocks: S&P 500 -25.4%, long Treasuries -29%; "
            "bonds did not hedge stocks.",
            "zh": "利率上升、股市下跌：标普 500 下跌 25.4%，长期国债下跌 29%；债券没有对冲股票。",
        },
        headline=True,
    ),
    HistoricalWindow(
        id="svb_2023",
        title={"en": "SVB bank failure, March 2023", "zh": "2023 年 3 月硅谷银行倒闭"},
        start=date(2023, 3, 8),
        end=date(2023, 3, 13),
        vix_start=19.1,
        vix_end=26.5,
        description={
            "en": "A bank-sector shock: financials -9.5%, the broad market -3.4%.",
            "zh": "银行业冲击：金融板块下跌 9.5%，大盘下跌 3.4%。",
        },
    ),
    HistoricalWindow(
        id="carry_unwind_2024",
        title={"en": "Carry-trade unwind, summer 2024", "zh": "2024 年夏季套息交易平仓"},
        start=date(2024, 7, 16),
        end=date(2024, 8, 5),
        vix_start=13.2,
        vix_end=38.6,
        description={
            "en": "S&P 500 -8.5% with semiconductors -22%.",
            "zh": "标普 500 下跌 8.5%，半导体下跌 22%。",
        },
        headline=True,
    ),
    HistoricalWindow(
        id="tariff_2025",
        title={"en": "2025 tariff shock", "zh": "2025 年关税冲击"},
        start=date(2025, 2, 19),
        end=date(2025, 4, 8),
        vix_start=15.3,
        vix_end=52.3,
        description={
            "en": "S&P 500 -18.9%, semiconductors -33%; Treasuries roughly flat.",
            "zh": "标普 500 下跌 18.9%，半导体下跌 33%；美国国债基本持平。",
        },
        headline=True,
    ),
    HistoricalWindow(
        id="tariff_2025_core",
        title={"en": "2025 tariff shock, 2-8 April", "zh": "2025 年关税冲击（4 月 2-8 日）"},
        start=date(2025, 4, 2),
        end=date(2025, 4, 8),
        vix_start=21.5,
        vix_end=52.3,
        description={
            "en": "The core week of the tariff shock: S&P 500 -12.1%; bonds fell as well.",
            "zh": "关税冲击最集中的一周：标普 500 下跌 12.1%；债券也下跌。",
        },
    ),
    HistoricalWindow(
        id="decline_2026",
        title={"en": "October-November 2026 decline", "zh": "2026 年 10-11 月下跌"},
        start=date(2026, 10, 6),
        end=date(2026, 11, 20),
        vix_start=15.0,
        vix_end=35.9,
        description={
            "en": "S&P 500 -11.6% with semiconductors -37% and gold -15.5%. The cause has not "
            "been confirmed by a primary source.",
            "zh": "标普 500 下跌 11.6%，半导体下跌 37%，黄金下跌 15.5%。原因尚未得到一手来源证实。",
        },
    ),
)


# ---------------------------------------------------------------------------
# Parameters and result models


class BondDuration(Model):
    """Issuer-published risk numbers of a bond fund. ``convexity`` is in
    years squared (an iShares page value of 0.58 is 58)."""

    effective_duration: float = Field(allow_inf_nan=False)
    convexity: float | None = Field(default=None, allow_inf_nan=False)
    source: str | None = None
    as_of: date | None = None


class ScenarioParams(Model):
    """Parameters of :func:`run_scenarios`. The volatility rule and the
    refusal thresholds are judgment calls, not standards."""

    market_proxy: str = MARKET
    rates_proxy: str = RATES
    # IEF sensitivity to the 10-year yield (empirical, 2 years daily, research 3.3)
    # and its effective duration / convexity (iShares, as of 2026-12-10). Pass the
    # data layer's current values when available.
    rates_proxy_duration_10y: float = Field(default=6.79, gt=0)
    rates_proxy_effective_duration: float = Field(default=6.92, gt=0)
    rates_proxy_convexity: float | None = Field(default=58.0, ge=0)
    # Convexity is added when |duration| > this or |dy| > convexity_min_shock.
    convexity_min_duration: float = 10.0
    convexity_min_shock: float = 0.01  # 100bp
    # Option volatility multiplier.
    vol_per_market_drop: float = Field(default=2.5, ge=0)  # SPY -20% -> x1.5
    vol_multiplier_floor: float = Field(default=0.5, gt=0)
    vol_multiplier_cap: float = Field(default=3.0, gt=0)
    # Totals are withheld when more than this share of the absolute P&L is modelled.
    max_modelled_share: float = Field(default=0.5, ge=0, le=1)
    # ... or when positions worth more than this share of gross exposure cannot be evaluated.
    max_unevaluated_share: float = Field(default=0.10, ge=0, le=1)
    # Predecessor series for replays (SGOV started in 2020; BIL in 2007).
    replay_proxies: dict[str, str] = Field(default_factory=lambda: {"SGOV": "BIL"})
    # A window price may be this many calendar days older than the window date.
    max_price_gap_days: int = Field(default=5, ge=0)
    # Implied volatility from the option's own mark, within this range, is preferred.
    prefer_mark_implied_vol: bool = True
    min_reliable_iv: float = Field(default=0.01, gt=0)
    max_reliable_iv: float = Field(default=5.0, gt=0)
    fallback_rate: float = 0.0  # used when the option inputs carry no rate; flagged
    american_put_years: float = Field(default=0.5, ge=0)  # flag longer-dated puts


class FactorMove(Model):
    factor: str
    label: str
    move: float | None  # return of the proxy; None = unavailable
    source: MoveSource


class OptionScenarioDetail(Model):
    right: OptionRight
    strike: float
    expiry: date
    years_to_expiry: float
    spot: float
    spot_after: float
    vol: float
    vol_after: float
    vol_multiplier: float  # shown next to every option line
    vol_source: str
    rate: float
    rate_assumed: bool
    dividend_yield: float
    price: float  # model value per unit before the shock
    price_after: float
    delta: float
    delta_pnl: float  # what a delta-only estimate would say (base currency), for comparison
    american_put_flag: bool  # European pricing understates this put's value noticeably


class PositionScenarioResult(Model):
    key: str
    symbol: str  # market symbol (the underlying for options)
    asset_class: AssetClass
    exposure: float | None  # base currency; delta-adjusted notional for options
    weight: float | None  # exposure / net liquidation
    underlying_return: float | None
    status: LineStatus
    source: str | None = None  # proxy series (replays) or factor stand-in used
    reason: LineReason | None = None
    pnl: float | None
    pnl_pct: float | None  # fraction of net liquidation
    band: float | None = None  # +- money, modelled replay lines only
    missing_factors: list[str] = Field(default_factory=list)
    option: OptionScenarioDetail | None = None


class ScenarioResult(Model):
    id: str
    kind: ScenarioKind
    mode: ScenarioMode
    title: str
    description: str | None = None
    start: date | None = None
    end: date | None = None
    factor_moves: list[FactorMove]
    rate_shock_bp: float | None = None
    curve_move: CurveMove | None = None
    rates_duration: float | None = None  # duration that turned the yield change into IEF
    convexity_included: bool = False
    vol_multiplier: float
    pnl: float | None  # base currency; None when refused
    pnl_pct: float | None
    modelled_share: float | None = None  # replays: share of |P&L| that is modelled
    uncertainty: float | None = None  # replays: sum of the modelled lines' bands
    unevaluated_share: float  # share of gross exposure that could not be evaluated
    refused: bool = False
    refusal_reason: RefusalReason | None = None
    positions: list[PositionScenarioResult]
    notes: list[RiskNote]


class ScenarioReport(Model):
    as_of: date
    net_liquidation: float
    factor_model_window_start: date | None
    factor_model_window_end: date | None
    covariance_window_start: date | None
    covariance_window_end: date | None
    results: list[ScenarioResult]
    notes: list[RiskNote]

    def result(self, scenario_id: str, mode: ScenarioMode) -> ScenarioResult | None:
        for r in self.results:
            if r.id == scenario_id and r.mode == mode:
                return r
        return None


# ---------------------------------------------------------------------------
# Messages


MESSAGES: dict[str, Text] = {
    "limitation.instantaneous": {
        "en": "Scenarios apply the move to today's holdings at once: no rebalancing, no time "
        "decay, no drift.",
        "zh": "情景分析把变动一次性作用于当前持仓：不考虑调仓、时间价值衰减或期间漂移。",
    },
    "limitation.betas": {
        "en": "Results assume today's factor betas hold; betas change over time (NVDA's "
        "one-year beta to SPY ranged from 1.0 to 2.9 since 2017).",
        "zh": "结果假设当前的因子 beta 保持不变；beta 会随时间变化"
        "（2017 年以来 NVDA 对 SPY 的一年期 beta 在 1.0 到 2.9 之间）。",
    },
    "limitation.linear": {
        "en": "The factor model is linear; in real crashes moves are non-linear and "
        "correlations rise toward one.",
        "zh": "因子模型是线性的；真实暴跌中价格变动是非线性的，相关性会趋近于一。",
    },
    "limitation.conditional": {
        "en": "Consistent mode assumes factor returns are jointly normal; real tails are fatter.",
        "zh": "联动模式假设因子收益服从联合正态分布；真实的尾部风险更大。",
    },
    "limitation.proxies": {
        "en": "Factors are ETFs with their own quirks: USO holds oil futures and can drift "
        "far from the spot oil price; UUP tracks the DXY index (mostly the euro), not the "
        "broad dollar, and earns carry over long windows.",
        "zh": "因子由 ETF 代表，各有偏差：USO 持有原油期货，可能与原油现货价格相差很大；"
        "UUP 跟踪 DXY 指数（以欧元为主），不是广义美元，长期还包含利差收益。",
    },
    "limitation.replay": {
        "en": "Historical replays apply past moves to today's holdings; they are not "
        "backtests. Modelled lines apply a daily linear model to multi-week moves, which "
        "can be off by a few percentage points for large falls.",
        "zh": "历史重演把过去的价格变动套用到当前持仓，并不是回测。按模型估算的部分把日度线性模型"
        "用于数周的累计变动，大幅下跌时可能相差几个百分点。",
    },
    "limitation.options": {
        "en": "Options are repriced in full with European Black-Scholes and one volatility "
        "multiplier for all strikes (no skew); liquidity and gap risk are not modelled.",
        "zh": "期权按欧式 Black-Scholes 模型完整重新定价，所有行权价使用同一个波动率倍数"
        "（不考虑波动率偏斜）；不考虑流动性和跳空风险。",
    },
    "limitation.vol_rule": {
        "en": "Hypothetical scenarios raise option volatility by {per_drop} times the market "
        "fall (SPY -20% gives x{example}), between x{floor} and x{cap}; replays use the "
        "ratio of VIX at the end and start of the window. These are heuristics.",
        "zh": "假设情景中期权波动率按市场跌幅的 {per_drop} 倍上调（SPY 下跌 20% 对应 x{example}），"
        "范围在 x{floor} 到 x{cap} 之间；历史重演使用窗口末与窗口初 VIX 的比值。这些都是经验规则。",
    },
    "american_puts": {
        "en": "{keys}: European pricing understates these puts (more than {years} years to "
        "expiry or in the money); the early-exercise premium can reach several percent of the "
        "price.",
        "zh": "{keys}：欧式定价会低估这些看跌期权（距到期超过 {years} 年或处于价内）；"
        "提前行权溢价可达价格的百分之几。",
    },
    "option_not_evaluated.terms_missing": {
        "en": "{key} ({value}) lacks its strike, expiry, right or multiplier; it is left out "
        "of the scenarios.",
        "zh": "{key}（{value}）缺少行权价、到期日、类型或合约乘数，情景分析不包括它。",
    },
    "option_not_evaluated.no_spot": {
        "en": "{key} ({value}) has no price for its underlying; it is left out of the scenarios.",
        "zh": "{key}（{value}）缺少标的价格，情景分析不包括它。",
    },
    "option_not_evaluated.no_vol": {
        "en": "{key} ({value}) has no usable volatility (its mark gives none and none was "
        "supplied); it is left out of the scenarios.",
        "zh": "{key}（{value}）没有可用的波动率（无法从报价反推，也没有提供），情景分析不包括它。",
    },
    "option_not_evaluated.invalid_inputs": {
        "en": "{key} has a quantity or exchange rate that is not a finite number; it is left "
        "out of the scenarios.",
        "zh": "{key} 的数量或汇率不是有效数字，情景分析不包括它。",
    },
    "rate_assumed": {
        "en": "{keys}: no interest rate was supplied; {rate} was assumed for option pricing.",
        "zh": "{keys}：未提供利率，期权定价假设利率为 {rate}。",
    },
    "foreign_currency": {
        "en": "{keys} are held in another currency; scenarios move them by their market "
        "return only, not by the exchange rate.",
        "zh": "{keys} 以其他货币计价；情景分析只按其市场收益变动，不考虑汇率变动。",
    },
    "nav_not_positive": {
        "en": "Net liquidation is not positive; results are shown in money only.",
        "zh": "净清算价值不为正，结果只显示金额。",
    },
    "no_prices": {
        "en": "No price history was supplied; historical replays were not run.",
        "zh": "未提供价格历史，没有进行历史重演。",
    },
    "window_after_as_of": {
        "en": "{windows} end after {as_of}; these replays were not run.",
        "zh": "{windows} 的结束日期晚于 {as_of}，没有进行这些重演。",
    },
    "no_covariance": {
        "en": "Consistent mode needs the long-window covariance of {factors}; it is not "
        "available, so only the isolated result is shown.",
        "zh": "联动模式需要 {factors} 的长窗口协方差；目前没有，因此只显示单独模式的结果。",
    },
    "refused.mostly_modelled": {
        "en": "{share} of this replay's result is modelled rather than observed (limit "
        "{limit}); too little history to give one number.",
        "zh": "本次重演结果中有 {share} 来自模型估算而非实际数据（上限 {limit}）；"
        "历史太短，不给出单一数字。",
    },
    "refused.incomplete": {
        "en": "Positions making up {share} of gross exposure could not be evaluated (limit "
        "{limit}); no total is given.",
        "zh": "占总敞口 {share} 的持仓无法评估（上限 {limit}），因此不给出合计。",
    },
    "not_evaluated": {
        "en": "{keys} ({share} of gross exposure) could not be evaluated in this scenario.",
        "zh": "{keys}（占总敞口 {share}）在本情景中无法评估。",
    },
    "missing_factor_move": {
        "en": "{factors} have no implied move in consistent mode (not in the factor "
        "covariance); the betas of {keys} on them count as zero.",
        "zh": "{factors} 在联动模式下没有推算的变动（不在因子协方差中）；"
        "{keys} 对它们的 beta 按零计算。",
    },
    "factor_absent_in_window": {
        "en": "{factors} did not trade over this window; sector betas were moved onto "
        "{market} and other missing factors count as zero for the modelled lines.",
        "zh": "{factors} 在该窗口内尚未上市或无数据；按模型估算的持仓把行业 beta 并入 {market}，"
        "其他缺失因子按零计算。",
    },
    "modelled_lines": {
        "en": "{keys} had no price history over this window and were modelled from today's "
        "factor betas.",
        "zh": "{keys} 在该窗口内没有价格历史，按当前因子 beta 估算。",
    },
    "proxy_lines": {
        "en": "{pairs}: the predecessor series stands in over this window.",
        "zh": "{pairs}：该窗口内用前身序列代替。",
    },
    "capped_move": {
        "en": "{keys}: the modelled move was below -100% and was capped at -100%.",
        "zh": "{keys}：模型估算的跌幅超过 100%，已按 -100% 计算。",
    },
    "no_band": {
        "en": "{keys} were mapped onto a stand-in ETF without a residual estimate; their "
        "uncertainty band is unknown.",
        "zh": "{keys} 是用替代 ETF 估算的，没有残差估计，不确定区间未知。",
    },
    "rates_conversion": {
        "en": "{bp}bp in the {curve} yield becomes {proxy} {move} using duration {duration}"
        "{convexity}.",
        "zh": "{curve}收益率变动 {bp} 个基点，"
        "按久期 {duration}{convexity} 换算为 {proxy} 变动 {move}。",
    },
    "duration_override": {
        "en": "{keys} are priced from their own effective duration for this parallel move.",
        "zh": "对于这一平行移动，{keys} 按各自的有效久期定价。",
    },
}

_CURVE_LABEL: dict[str, Text] = {
    "10y": {"en": "10-year", "zh": "10 年期"},
    "parallel": {"en": "parallel (whole curve)", "zh": "整条曲线（平行移动）"},
}
_CONVEXITY_TEXT: Text = {"en": " and convexity {c}", "zh": " 和凸性 {c}"}


class _Notes:
    def __init__(self, lang: str) -> None:
        self.lang = lang
        self.items: list[RiskNote] = []

    def add(self, code: str, symbols: list[str], weight: float | None, /, **fields: object) -> None:
        self.items.append(
            RiskNote(
                code=code,
                symbols=symbols,
                weight=weight,
                message=tr(MESSAGES[code], self.lang, **fields),
            )
        )


# ---------------------------------------------------------------------------
# Building blocks


def rate_shock_return(
    delta_yield: float,
    duration: float,
    convexity: float | None = None,
    *,
    min_duration: float = 10.0,
    min_shock: float = 0.01,
) -> tuple[float, bool]:
    """Return of a bond fund for a yield change ``delta_yield`` (0.01 = 100bp):
    ``-D dy``, plus ``1/2 C dy^2`` when ``convexity`` is known and ``|D| >
    min_duration`` or ``|dy| > min_shock``. Returns (return, convexity used)."""
    ret = -duration * delta_yield
    use = convexity is not None and (
        abs(duration) > min_duration or abs(delta_yield) > min_shock + 1e-12
    )
    if use:
        ret += 0.5 * convexity * delta_yield * delta_yield  # type: ignore[operator]
    return ret, use


def hypothetical_vol_multiplier(market_move: float, params: ScenarioParams | None = None) -> float:
    """Option volatility multiplier for a market (SPY) move: ``1 + k *
    max(-move, 0)``, within the floor and cap. Rallies leave volatility as is."""
    p = params or ScenarioParams()
    raw = 1.0 + p.vol_per_market_drop * max(-market_move, 0.0)
    return min(max(raw, p.vol_multiplier_floor), p.vol_multiplier_cap)


def replay_vol_multiplier(window: HistoricalWindow, params: ScenarioParams | None = None) -> float:
    """``VIX_end / VIX_start`` within the floor and cap."""
    p = params or ScenarioParams()
    return min(max(window.vix_end / window.vix_start, p.vol_multiplier_floor), p.vol_multiplier_cap)


@dataclass(frozen=True)
class OptionReprice:
    price: float  # per unit before
    price_after: float
    spot_after: float
    vol_after: float
    delta: float

    @property
    def change(self) -> float:
        return self.price_after - self.price


def reprice_option(
    right: OptionRight,
    spot: float,
    strike: float,
    t: float,
    vol: float,
    r: float,
    q: float,
    spot_return: float,
    vol_multiplier: float,
) -> OptionReprice:
    """Full Black-Scholes-Merton reprice per unit of the underlying, same time
    to expiry (instantaneous). A move of -100% or worse leaves a tiny positive
    spot so the formula stays defined."""
    greeks = bs_greeks(right, spot, strike, t, vol, r, q)
    spot_after = max(spot * (1.0 + spot_return), spot * 1e-9)
    vol_after = vol * vol_multiplier
    after = bs_price(right, spot_after, strike, t, vol_after, r, q)
    return OptionReprice(
        price=greeks.price,
        price_after=after,
        spot_after=spot_after,
        vol_after=vol_after,
        delta=greeks.delta,
    )


def window_return(series: pd.Series, start: date, end: date, max_gap_days: int = 5) -> float | None:
    """Close-to-close return ``P_end / P_start - 1`` of an adjusted price
    series. Each endpoint is the last valid price on or before the window date
    and at most ``max_gap_days`` before it; ``None`` when either is missing
    (e.g. the security did not exist yet)."""
    s = pd.Series(series, dtype="float64")
    s.index = date_index(s.index, "prices")
    s = s.sort_index()
    s = s[np.isfinite(s.to_numpy()) & (s.to_numpy() > 0)]
    p0 = _price_at(s, start, max_gap_days)
    p1 = _price_at(s, end, max_gap_days)
    if p0 is None or p1 is None:
        return None
    return p1 / p0 - 1.0


def _price_at(s: pd.Series, d: date, max_gap_days: int) -> float | None:
    upto = s[s.index <= pd.Timestamp(d)]
    if upto.empty:
        return None
    last = upto.index[-1].date()
    if (d - last).days > max_gap_days:
        return None
    return float(upto.iloc[-1])


# ---------------------------------------------------------------------------
# Lines (one per position)


@dataclass
class _OptionState:
    right: OptionRight
    strike: float
    expiry: date
    t: float
    spot: float
    vol: float
    vol_source: str
    rate: float
    rate_assumed: bool
    q: float
    units: float  # quantity * multiplier
    fx: float


@dataclass
class _Line:
    pos: Position
    key: str
    symbol: str
    asset_class: AssetClass
    kind: Literal["linear", "option", "cash"]
    exposure: float | None  # base currency
    gross: float  # for the unevaluated share
    option: _OptionState | None = None
    reason: LineReason | None = None


@dataclass
class _Move:
    ret: float | None
    status: LineStatus
    source: str | None = None
    reason: LineReason | None = None
    band_daily: float | None = None  # residual daily vol for modelled replay lines
    missing: list[str] = field(default_factory=list)
    capped: bool = False
    duration_override: bool = False


def _finite(x: float | None) -> bool:
    return x is not None and math.isfinite(x)


def _build_lines(
    positions: Sequence[Position],
    as_of: date,
    option_inputs: Mapping[str, OptionMarketInputs],
    params: ScenarioParams,
    notes: _Notes,
) -> list[_Line]:
    held_marks: dict[str, float] = {}
    for p in positions:
        inst = p.instrument
        if inst.is_option or inst.asset_class in (AssetClass.FUTURE, AssetClass.CASH):
            continue
        if _finite(p.mark_price) and p.mark_price > 0:
            held_marks.setdefault(inst.market_symbol, p.mark_price)
    lines: list[_Line] = []
    assumed_rate: list[str] = []
    for p in sorted(positions, key=lambda x: (x.key, x.quantity)):
        inst = p.instrument
        sym = inst.market_symbol
        ac = inst.asset_class
        if ac is AssetClass.CASH:
            cash = p.market_value_base if _finite(p.market_value_base) else None
            lines.append(_Line(p, p.key, sym, ac, "cash", cash, 0.0))
            continue
        if not inst.is_option:
            if ac is AssetClass.FUTURE:
                exposure = p.quantity * inst.multiplier * p.mark_price * p.fx_rate_to_base
            else:
                exposure = p.market_value_base
            if not _finite(exposure):
                lines.append(_Line(p, p.key, sym, ac, "linear", None, 0.0, reason="invalid_inputs"))
                continue
            lines.append(_Line(p, p.key, sym, ac, "linear", exposure, abs(exposure)))
            continue
        line, rate_assumed = _option_line(p, as_of, option_inputs.get(sym), held_marks, params)
        if rate_assumed:
            assumed_rate.append(p.key)
        lines.append(line)
        if line.reason is not None:
            notes.add(
                f"option_not_evaluated.{line.reason}",
                [p.key],
                None,
                key=p.key,
                value=fmt_money(p.market_value_base),
            )
    if assumed_rate:
        notes.add(
            "rate_assumed",
            assumed_rate,
            None,
            keys=", ".join(assumed_rate),
            rate=fmt_pct(params.fallback_rate, 2),
        )
    return lines


def _option_line(
    p: Position,
    as_of: date,
    inputs: OptionMarketInputs | None,
    held_marks: Mapping[str, float],
    params: ScenarioParams,
) -> tuple[_Line, bool]:
    inst = p.instrument
    sym = inst.market_symbol
    m = inst.multiplier
    fx = p.fx_rate_to_base

    def failed(reason: LineReason, spot: float | None = None) -> tuple[_Line, bool]:
        # Without a delta the notional is the best available size for the share
        # of the book that could not be evaluated.
        gross = abs(p.quantity * m * spot * fx) if spot is not None else math.nan
        if not math.isfinite(gross):
            gross = abs(p.market_value_base) if _finite(p.market_value_base) else 0.0
        return _Line(p, p.key, sym, inst.asset_class, "option", None, gross, reason=reason), False

    if not (_finite(fx) and _finite(p.quantity)):
        return failed("invalid_inputs")
    if (
        inst.right is None
        or inst.expiry is None
        or not _finite(inst.strike)
        or (inst.strike or 0) <= 0
        or not _finite(m)
        or m <= 0
    ):
        return failed("terms_missing")
    if inputs is not None and inputs.spot is not None:
        spot = inputs.spot
    elif sym in held_marks:
        spot = held_marks[sym]
    else:
        return failed("no_spot")
    rate_assumed = inputs is None or inputs.rate is None
    r = params.fallback_rate if rate_assumed else float(inputs.rate)  # type: ignore[union-attr, arg-type]
    q = inputs.dividend_yield if inputs is not None else 0.0
    t = year_fraction(as_of, inst.expiry)
    strike = float(inst.strike)  # type: ignore[arg-type]
    vol: float | None = None
    vol_source = ""
    units = p.quantity * m
    if params.prefer_mark_implied_vol and abs(units) > QTY_EPS and _finite(p.market_value):
        iv = implied_vol(inst.right, p.market_value / units, spot, strike, t, r, q)
        if iv is not None and params.min_reliable_iv <= iv <= params.max_reliable_iv:
            vol, vol_source = iv, "mark_implied"
    if vol is None and inputs is not None and inputs.vol is not None:
        vol, vol_source = inputs.vol, inputs.vol_source
    if vol is None:
        if t > 0:
            return failed("no_vol", spot)
        vol, vol_source = 0.0, "expired"
    delta = bs_greeks(inst.right, spot, strike, t, vol, r, q).delta
    state = _OptionState(
        right=inst.right,
        strike=strike,
        expiry=inst.expiry,
        t=t,
        spot=spot,
        vol=vol,
        vol_source=vol_source,
        rate=r,
        rate_assumed=rate_assumed,
        q=q,
        units=units,
        fx=fx,
    )
    exposure = units * delta * spot * fx
    line = _Line(p, p.key, sym, inst.asset_class, "option", exposure, abs(exposure), option=state)
    return line, rate_assumed


# ---------------------------------------------------------------------------
# Moves of one market symbol


@dataclass
class _HypContext:
    factor_model: FactorModelReport
    moves: dict[str, float]  # factor proxy -> move in this mode
    complete: bool  # consistent mode: a factor missing here has no implied move
    rates_proxy: str
    delta_yield: float | None
    parallel: bool
    durations: Mapping[str, BondDuration]
    params: ScenarioParams


def _hyp_move(sym: str, ctx: _HypContext) -> _Move:
    if sym in ctx.moves:
        return _Move(ctx.moves[sym], "modelled")
    model = ctx.factor_model.position(sym)
    if model is None or model.method == "not_evaluated":
        return _Move(None, "not_evaluated", reason="no_betas")
    if model.method == "cash_like":
        return _Move(0.0, "modelled")
    override = ctx.parallel and ctx.delta_yield is not None and sym in ctx.durations
    total = 0.0
    missing: list[str] = []
    used = 0
    for b in model.betas:
        if override and b.factor == ctx.rates_proxy:
            continue
        if b.factor in ctx.moves:
            total += b.beta * ctx.moves[b.factor]
            used += 1
        elif ctx.complete:
            missing.append(b.factor)
    if override:
        d = ctx.durations[sym]
        ret, _ = rate_shock_return(
            ctx.delta_yield,  # type: ignore[arg-type]
            d.effective_duration,
            d.convexity,
            min_duration=ctx.params.convexity_min_duration,
            min_shock=ctx.params.convexity_min_shock,
        )
        total += ret
        used += 1
    if missing and used == 0:
        return _Move(None, "not_evaluated", reason="factor_move_unavailable", missing=missing)
    source = model.proxy if model.method == "proxy" else None
    move = _Move(total, "modelled", source=source, missing=missing, duration_override=override)
    return _cap(move)


def _cap(move: _Move) -> _Move:
    if move.ret is not None and move.ret < -1.0:
        move.ret = -1.0
        move.capped = True
    return move


@dataclass
class _ReplayContext:
    factor_model: FactorModelReport
    prices: pd.DataFrame
    window: HistoricalWindow
    factor_returns: dict[str, float | None]
    core: set[str]
    market: str
    n_days: int
    params: ScenarioParams


def _series_return(prices: pd.DataFrame, sym: str, w: HistoricalWindow, gap: int) -> float | None:
    if sym not in prices.columns:
        return None
    return window_return(prices[sym], w.start, w.end, gap)


def _replay_move(sym: str, ctx: _ReplayContext) -> _Move:
    gap = ctx.params.max_price_gap_days
    own = _series_return(ctx.prices, sym, ctx.window, gap)
    if own is not None:
        return _Move(own, "observed")
    proxy = ctx.params.replay_proxies.get(sym)
    if proxy:
        prox = _series_return(ctx.prices, proxy.upper(), ctx.window, gap)
        if prox is not None:
            return _Move(prox, "proxy", source=proxy.upper())
    model = ctx.factor_model.position(sym)
    if model is None or model.method == "not_evaluated":
        return _Move(None, "not_evaluated", reason="no_price_history")
    if model.method == "cash_like":
        return _Move(0.0, "modelled", band_daily=0.0)
    betas: dict[str, float] = {}
    missing: list[str] = []
    for b in model.betas:
        if b.factor not in ctx.factor_returns:
            ctx.factor_returns[b.factor] = _series_return(ctx.prices, b.factor, ctx.window, gap)
        r = ctx.factor_returns[b.factor]
        if r is not None:
            betas[b.factor] = betas.get(b.factor, 0.0) + b.beta
        elif b.factor == ctx.market:
            # The market beta is the bulk of an equity's move: never count it as zero.
            return _Move(
                None, "not_evaluated", reason="market_factor_unavailable", missing=[ctx.market]
            )
        elif b.factor not in ctx.core and b.factor != ctx.market:
            # A sector ETF that did not exist yet: its beta moves onto the market.
            betas[ctx.market] = betas.get(ctx.market, 0.0) + b.beta
            missing.append(b.factor)
        else:
            missing.append(b.factor)
    if ctx.market in betas and ctx.factor_returns.get(ctx.market) is None:
        return _Move(None, "not_evaluated", reason="market_factor_unavailable", missing=missing)
    if not betas and missing:
        return _Move(None, "not_evaluated", reason="factor_move_unavailable", missing=missing)
    total = sum(beta * (ctx.factor_returns[f] or 0.0) for f, beta in betas.items())
    # Only a regression has a residual estimate. A factor ETF only gets here
    # when its own series is missing, i.e. it was folded onto the market: its
    # residual is unknown, not zero.
    band = model.residual_volatility_daily if model.method == "regression" else None
    source = model.proxy if model.method == "proxy" else None
    return _cap(_Move(total, "modelled", source=source, band_daily=band, missing=missing))


# ---------------------------------------------------------------------------
# Evaluating one scenario


def _evaluate(
    lines: list[_Line],
    move_of: dict[str, _Move],
    vol_multiplier: float,
    nav: float,
    n_days: int | None,
    params: ScenarioParams,
) -> list[PositionScenarioResult]:
    out: list[PositionScenarioResult] = []
    for ln in lines:
        weight = ln.exposure / nav if ln.exposure is not None and nav > 0 else None
        base = {
            "key": ln.key,
            "symbol": ln.symbol,
            "asset_class": ln.asset_class,
            "exposure": ln.exposure,
            "weight": weight,
        }
        if ln.kind == "cash":
            out.append(
                PositionScenarioResult(
                    **base,
                    underlying_return=0.0,
                    status="cash",
                    pnl=0.0,
                    pnl_pct=0.0 if nav > 0 else None,
                )
            )
            continue
        if ln.reason is not None:
            out.append(
                PositionScenarioResult(
                    **base,
                    underlying_return=None,
                    status="not_evaluated",
                    reason=ln.reason,
                    pnl=None,
                    pnl_pct=None,
                )
            )
            continue
        mv = move_of[ln.symbol]
        if mv.ret is None:
            out.append(
                PositionScenarioResult(
                    **base,
                    underlying_return=None,
                    status="not_evaluated",
                    reason=mv.reason,
                    missing_factors=mv.missing,
                    pnl=None,
                    pnl_pct=None,
                )
            )
            continue
        band = None
        if mv.status == "modelled" and mv.band_daily is not None and n_days is not None:
            band = abs(ln.exposure or 0.0) * mv.band_daily * math.sqrt(n_days)
        detail: OptionScenarioDetail | None = None
        if ln.kind == "linear":
            pnl = (ln.exposure or 0.0) * mv.ret
        else:
            o = ln.option
            assert o is not None
            rep = reprice_option(
                o.right, o.spot, o.strike, o.t, o.vol, o.rate, o.q, mv.ret, vol_multiplier
            )
            pnl = o.units * rep.change * o.fx
            american = o.right is OptionRight.PUT and (
                o.t > params.american_put_years or o.spot < o.strike
            )
            detail = OptionScenarioDetail(
                right=o.right,
                strike=o.strike,
                expiry=o.expiry,
                years_to_expiry=o.t,
                spot=o.spot,
                spot_after=rep.spot_after,
                vol=o.vol,
                vol_after=rep.vol_after,
                vol_multiplier=vol_multiplier,
                vol_source=o.vol_source,
                rate=o.rate,
                rate_assumed=o.rate_assumed,
                dividend_yield=o.q,
                price=rep.price,
                price_after=rep.price_after,
                delta=rep.delta,
                delta_pnl=o.units * rep.delta * o.spot * mv.ret * o.fx,
                american_put_flag=american,
            )
        if not math.isfinite(pnl) or (band is not None and not math.isfinite(band)):
            # A non-finite FX rate or price slipped through: say so, never emit NaN.
            out.append(
                PositionScenarioResult(
                    **base,
                    underlying_return=mv.ret,
                    status="not_evaluated",
                    reason="invalid_inputs",
                    pnl=None,
                    pnl_pct=None,
                )
            )
            continue
        out.append(
            PositionScenarioResult(
                **base,
                underlying_return=mv.ret,
                status=mv.status,
                source=mv.source,
                pnl=pnl,
                pnl_pct=pnl / nav if nav > 0 else None,
                band=band,
                missing_factors=mv.missing,
                option=detail,
            )
        )
    return out


def _assemble(
    *,
    head: dict[str, object],
    lines: list[_Line],
    results: list[PositionScenarioResult],
    nav: float,
    params: ScenarioParams,
    notes: _Notes,
    replay: bool,
) -> ScenarioResult:
    # ``results`` is in the order of ``lines`` (one result per line).
    gross_total = math.fsum(ln.gross for ln in lines if ln.kind != "cash")
    unevaluated = [
        ln for ln, r in zip(lines, results, strict=True) if ln.kind != "cash" and r.pnl is None
    ]
    uneval_gross = math.fsum(ln.gross for ln in unevaluated)
    uneval_share = uneval_gross / gross_total if gross_total > 0 else 0.0
    if unevaluated:
        keys = [ln.key for ln in unevaluated]
        notes.add("not_evaluated", keys, None, keys=", ".join(keys), share=fmt_pct(uneval_share))

    evaluated = [r for r in results if r.pnl is not None]
    modelled_share: float | None = None
    uncertainty: float | None = None
    if replay:
        abs_all = math.fsum(abs(r.pnl or 0.0) for r in evaluated)
        abs_mod = math.fsum(abs(r.pnl or 0.0) for r in evaluated if r.status == "modelled")
        modelled_share = abs_mod / abs_all if abs_all > 0 else 0.0
        bands = [r.band for r in evaluated if r.status == "modelled" and r.band is not None]
        uncertainty = math.fsum(bands) if any(r.status == "modelled" for r in evaluated) else 0.0
        no_band = [r.key for r in evaluated if r.status == "modelled" and r.band is None]
        if no_band:
            notes.add("no_band", no_band, None, keys=", ".join(no_band))

    reason: RefusalReason | None = None
    if replay and modelled_share is not None and modelled_share > params.max_modelled_share:
        reason = "mostly_modelled"
        notes.add(
            "refused.mostly_modelled",
            [],
            None,
            share=fmt_pct(modelled_share),
            limit=fmt_pct(params.max_modelled_share, 0),
        )
    elif uneval_share > params.max_unevaluated_share:
        reason = "incomplete"
        notes.add(
            "refused.incomplete",
            [],
            None,
            share=fmt_pct(uneval_share),
            limit=fmt_pct(params.max_unevaluated_share, 0),
        )
    total = None if reason else math.fsum(r.pnl or 0.0 for r in evaluated)
    ordered = sorted(
        results, key=lambda r: (r.pnl is None, r.pnl if r.pnl is not None else 0.0, r.key)
    )
    return ScenarioResult(
        **head,  # type: ignore[arg-type]
        pnl=total,
        pnl_pct=total / nav if total is not None and nav > 0 else None,
        modelled_share=modelled_share,
        uncertainty=uncertainty,
        unevaluated_share=uneval_share,
        refused=reason is not None,
        refusal_reason=reason,
        positions=ordered,
        notes=notes.items,
    )


def _line_notes(moves: dict[str, _Move], notes: _Notes, *, replay: bool, market: str) -> None:
    capped = sorted(s for s, m in moves.items() if m.capped)
    if capped:
        notes.add("capped_move", capped, None, keys=", ".join(capped))
    override = sorted(s for s, m in moves.items() if m.duration_override)
    if override:
        notes.add("duration_override", override, None, keys=", ".join(override))
    if replay:
        modelled = sorted(s for s, m in moves.items() if m.status == "modelled")
        if modelled:
            notes.add("modelled_lines", modelled, None, keys=", ".join(modelled))
        proxied = sorted(s for s, m in moves.items() if m.status == "proxy")
        if proxied:
            pairs = ", ".join(f"{s} <- {moves[s].source}" for s in proxied)
            notes.add("proxy_lines", proxied, None, pairs=pairs)
        absent = sorted({f for m in moves.values() if m.ret is not None for f in m.missing})
        if absent:
            notes.add(
                "factor_absent_in_window", absent, None, factors=", ".join(absent), market=market
            )
    else:
        missing = sorted({f for m in moves.values() for f in m.missing})
        if missing:
            keys = sorted(s for s, m in moves.items() if m.missing)
            notes.add(
                "missing_factor_move",
                missing,
                None,
                factors=", ".join(missing),
                keys=", ".join(keys),
            )


def _factor_move_list(
    moves: Mapping[str, float | None], shocked: Iterable[str], lang: str, *, replay: bool = False
) -> list[FactorMove]:
    shocked_set = set(shocked)
    out: list[FactorMove] = []
    for f in sorted(moves, key=lambda f: (f not in shocked_set, f)):
        v = moves[f]
        if replay:
            source: MoveSource = "observed" if v is not None else "unavailable"
        elif f in shocked_set:
            source = "shocked"
        else:
            source = "implied" if v is not None else "unavailable"
        out.append(FactorMove(factor=f, label=factor_label(f, lang), move=v, source=source))
    return out


def _run_hypothetical(
    sc: HypotheticalScenario,
    lines: list[_Line],
    symbols: list[str],
    factor_model: FactorModelReport,
    cov: FactorCovariance | None,
    durations: Mapping[str, BondDuration],
    nav: float,
    params: ScenarioParams,
    lang: str,
) -> list[ScenarioResult]:
    rates = params.rates_proxy.upper()
    market = params.market_proxy.upper()
    shocks = dict(sc.shocks)
    delta_y: float | None = None
    duration: float | None = None
    convexity_used = False
    if sc.rate_shock_bp is not None:
        if rates in shocks:
            raise ValueError(f"scenario {sc.id!r} shocks {rates} and the yield at the same time")
        delta_y = sc.rate_shock_bp / 10_000.0
        duration = (
            params.rates_proxy_duration_10y
            if sc.curve_move == "10y"
            else params.rates_proxy_effective_duration
        )
        shocks[rates], convexity_used = rate_shock_return(
            delta_y,
            duration,
            params.rates_proxy_convexity,
            min_duration=params.convexity_min_duration,
            min_shock=params.convexity_min_shock,
        )
    title = tr(sc.title, lang)
    out: list[ScenarioResult] = []

    def rate_note(notes: _Notes) -> None:
        if delta_y is None or duration is None:
            return
        conv = (
            tr(_CONVEXITY_TEXT, lang, c=fmt_num(params.rates_proxy_convexity or 0.0, 0))
            if convexity_used
            else ""
        )
        notes.add(
            "rates_conversion",
            [rates],
            None,
            bp=fmt_num(sc.rate_shock_bp or 0.0, 0),
            curve=tr(_CURVE_LABEL[sc.curve_move], lang),
            proxy=rates,
            move=fmt_pct(shocks[rates], 2),
            duration=fmt_num(duration, 2),
            convexity=conv,
        )

    def vol_for(market_move: float) -> float:
        if sc.vol_multiplier is None:
            return hypothetical_vol_multiplier(market_move, params)
        return min(max(sc.vol_multiplier, params.vol_multiplier_floor), params.vol_multiplier_cap)

    for mode in ("consistent", "isolated"):
        notes = _Notes(lang)
        rate_note(notes)
        head: dict[str, object] = {
            "id": sc.id,
            "kind": "hypothetical",
            "mode": mode,
            "title": title,
            "rate_shock_bp": sc.rate_shock_bp,
            "curve_move": sc.curve_move if sc.rate_shock_bp is not None else None,
            "rates_duration": duration,
            "convexity_included": convexity_used,
        }
        if mode == "consistent":
            missing = sorted(set(shocks) - set(cov.symbols if cov else []))
            if cov is None or not cov.symbols or missing:
                factors = ", ".join(missing or sorted(shocks))
                notes.add("no_covariance", missing or sorted(shocks), None, factors=factors)
                vm = vol_for(shocks.get(market, 0.0))
                out.append(
                    ScenarioResult(
                        **head,  # type: ignore[arg-type]
                        factor_moves=_factor_move_list(dict(shocks), shocks, lang),
                        vol_multiplier=vm,
                        pnl=None,
                        pnl_pct=None,
                        unevaluated_share=1.0,
                        refused=True,
                        refusal_reason="no_covariance",
                        positions=[],
                        notes=notes.items,
                    )
                )
                continue
            moves = conditional_moves(cov, shocks)
        else:
            moves = dict(shocks)
        vm = vol_for(moves.get(market, 0.0))
        ctx = _HypContext(
            factor_model=factor_model,
            moves=moves,
            complete=mode == "consistent",
            rates_proxy=rates,
            delta_yield=delta_y,
            parallel=sc.curve_move == "parallel",
            durations=durations,
            params=params,
        )
        move_of = {s: _hyp_move(s, ctx) for s in symbols}
        _line_notes(move_of, notes, replay=False, market=market)
        results = _evaluate(lines, move_of, vm, nav, None, params)
        head["factor_moves"] = _factor_move_list(dict(moves), shocks, lang)
        head["vol_multiplier"] = vm
        out.append(
            _assemble(
                head=head,
                lines=lines,
                results=results,
                nav=nav,
                params=params,
                notes=notes,
                replay=False,
            )
        )
    return out


def _run_replay(
    w: HistoricalWindow,
    lines: list[_Line],
    symbols: list[str],
    factor_model: FactorModelReport,
    prices: pd.DataFrame,
    nav: float,
    params: ScenarioParams,
    lang: str,
) -> ScenarioResult:
    market = params.market_proxy.upper()
    gap = params.max_price_gap_days
    factors = [f.proxy for f in factor_model.factors]
    factor_returns: dict[str, float | None] = {
        f: _series_return(prices, f, w, gap) for f in factors
    }
    if market not in factor_returns:
        factor_returns[market] = _series_return(prices, market, w, gap)
    if market in prices.columns and prices[market].notna().any():
        idx = prices.index[prices[market].notna()]
        n_days = int(((idx > pd.Timestamp(w.start)) & (idx <= pd.Timestamp(w.end))).sum())
    else:
        n_days = int(np.busday_count(w.start, w.end))
    core = {f.proxy for f in factor_model.factors if f.kind != "sector"}
    ctx = _ReplayContext(
        factor_model=factor_model,
        prices=prices,
        window=w,
        factor_returns=factor_returns,
        core=core,
        market=market,
        n_days=n_days,
        params=params,
    )
    move_of = {s: _replay_move(s, ctx) for s in symbols}
    notes = _Notes(lang)
    _line_notes(move_of, notes, replay=True, market=market)
    vm = replay_vol_multiplier(w, params)
    results = _evaluate(lines, move_of, vm, nav, n_days, params)
    shown = {f: factor_returns.get(f) for f in factors}
    head: dict[str, object] = {
        "id": w.id,
        "kind": "historical",
        "mode": "replay",
        "title": tr(w.title, lang),
        "description": tr(w.description, lang),
        "start": w.start,
        "end": w.end,
        "factor_moves": _factor_move_list(shown, [], lang, replay=True),
        "vol_multiplier": vm,
    }
    return _assemble(
        head=head,
        lines=lines,
        results=results,
        nav=nav,
        params=params,
        notes=notes,
        replay=True,
    )


def _prepare_prices(prices: pd.DataFrame) -> pd.DataFrame:
    frame = prices.copy()
    frame.index = date_index(prices.index, "prices")
    frame.columns = [str(c).upper() for c in frame.columns]
    if frame.columns.has_duplicates:
        raise ValueError("duplicate symbols in the price frame")
    if frame.index.has_duplicates:
        raise ValueError("duplicate dates in the price frame")
    frame = frame.apply(pd.to_numeric, errors="coerce").astype("float64").sort_index()
    values = frame.to_numpy(copy=True)
    values[~np.isfinite(values) | (values <= 0)] = np.nan
    return pd.DataFrame(values, index=frame.index, columns=frame.columns)


# ---------------------------------------------------------------------------
# run_scenarios


def run_scenarios(
    positions: Sequence[Position],
    net_liquidation: float,
    as_of: date,
    factor_model: FactorModelReport,
    *,
    factor_covariance: FactorCovariance | None = None,
    prices: pd.DataFrame | None = None,
    option_inputs: Mapping[str, OptionMarketInputs] | None = None,
    bond_durations: Mapping[str, BondDuration] | None = None,
    hypotheticals: Sequence[HypotheticalScenario] | None = None,
    windows: Sequence[HistoricalWindow] | None = None,
    params: ScenarioParams | None = None,
    lang: str = "en",
) -> ScenarioReport:
    """Run hypothetical shocks (consistent and isolated mode) and historical
    replays on today's holdings.

    ``positions``: the snapshot's positions (stocks, funds, options, futures;
    cash lines are carried at zero P&L). ``net_liquidation`` in base currency.
    ``factor_model``: from :func:`analytics.factors.estimate_factor_model`; it
    must cover every market symbol held, option underlyings included.
    ``factor_covariance``: from :func:`analytics.factors.estimate_factor_covariance`
    over every factor a scenario shocks and every factor in the model; without
    it, consistent mode is refused. ``prices``: adjusted closes (wide, long
    history) of the held market symbols, the factor proxies and the replay
    predecessors; without it no replay is run. ``option_inputs``: per
    underlying spot, fallback volatility, rate and dividend yield, as for
    ``analytics.exposure``. ``bond_durations``: issuer durations per market
    symbol for parallel rate moves. ``hypotheticals`` / ``windows`` default to
    :data:`STANDARD_HYPOTHETICALS` / :data:`HISTORICAL_WINDOWS`; pass an empty
    sequence to skip a kind.
    """
    params = params or ScenarioParams()
    if not math.isfinite(net_liquidation):
        raise ValueError("net liquidation must be a finite number")
    nav = float(net_liquidation)
    hyps = STANDARD_HYPOTHETICALS if hypotheticals is None else tuple(hypotheticals)
    wins = HISTORICAL_WINDOWS if windows is None else tuple(windows)
    notes = _Notes(lang)
    if nav <= 0:
        notes.add("nav_not_positive", [], None)
    inputs = {k.upper(): v for k, v in (option_inputs or {}).items()}
    durations = {k.upper(): v for k, v in (bond_durations or {}).items()}

    lines = _build_lines(positions, as_of, inputs, params, notes)
    symbols = sorted({ln.symbol for ln in lines if ln.kind != "cash" and ln.reason is None})

    results: list[ScenarioResult] = []
    for sc in hyps:
        results += _run_hypothetical(
            sc, lines, symbols, factor_model, factor_covariance, durations, nav, params, lang
        )
    if wins:
        if prices is None:
            notes.add("no_prices", [], None)
        else:
            # Nothing after ``as_of`` may enter a run (reproducibility, no look-ahead).
            frame = _prepare_prices(prices)
            frame = frame[frame.index <= pd.Timestamp(as_of)]
            late = [w for w in wins if w.end > as_of]
            if late:
                notes.add(
                    "window_after_as_of",
                    [],
                    None,
                    windows=", ".join(f"{tr(w.title, lang)} ({w.id})" for w in late),
                    as_of=as_of.isoformat(),
                )
            for w in wins:
                if w.end > as_of:
                    continue
                results.append(
                    _run_replay(w, lines, symbols, factor_model, frame, nav, params, lang)
                )

    # -- report-level data notes ------------------------------------------------
    american = [
        ln.key
        for ln in lines
        if ln.option is not None
        and ln.option.right is OptionRight.PUT
        and (ln.option.t > params.american_put_years or ln.option.spot < ln.option.strike)
    ]
    if american:
        notes.add(
            "american_puts",
            american,
            None,
            keys=", ".join(american),
            years=fmt_num(params.american_put_years, 1),
        )
    foreign = sorted(
        {ln.key for ln in lines if ln.kind != "cash" and abs(ln.pos.fx_rate_to_base - 1.0) > 1e-12}
    )
    if foreign:
        notes.add("foreign_currency", foreign, None, keys=", ".join(foreign))

    # -- limitations -----------------------------------------------------------
    for code in ("limitation.instantaneous", "limitation.betas", "limitation.linear"):
        notes.add(code, [], None)
    if hyps:
        notes.add("limitation.conditional", [], None)
    notes.add("limitation.proxies", [], None)
    if wins and prices is not None:
        notes.add("limitation.replay", [], None)
    if any(ln.kind == "option" for ln in lines):
        notes.add("limitation.options", [], None)
        notes.add(
            "limitation.vol_rule",
            [],
            None,
            per_drop=fmt_num(params.vol_per_market_drop, 2),
            example=fmt_num(hypothetical_vol_multiplier(-0.20, params), 2),
            floor=fmt_num(params.vol_multiplier_floor, 2),
            cap=fmt_num(params.vol_multiplier_cap, 2),
        )

    return ScenarioReport(
        as_of=as_of,
        net_liquidation=nav,
        factor_model_window_start=factor_model.window_start,
        factor_model_window_end=factor_model.window_end,
        covariance_window_start=factor_covariance.window_start if factor_covariance else None,
        covariance_window_end=factor_covariance.window_end if factor_covariance else None,
        results=results,
        notes=notes.items,
    )
