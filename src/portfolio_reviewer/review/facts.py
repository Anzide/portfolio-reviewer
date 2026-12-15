"""Facts assembly: everything one review knows, computed by code before any agent runs.

``build_facts`` turns the account snapshot, the market data already loaded for
the run (``MarketInputs``) and the store's history into a ``ReviewFacts``.
Every section is computed by the existing analytics; this module only gathers
their inputs and keeps the sections independent:

* a section that fails or lacks data is ``None`` and ``section_errors`` says
  why, in the run's language; the other sections still complete;
* a section that needs another one's output falls back to a simpler input when
  it can (market-value weights when exposure is missing) and says so in
  ``data_notes``.

Market data is gathered in two steps the engine reports as separate stages:
``load_classification`` (classification and fund holdings) and ``load_prices``
(daily bars over the windows the analytics need, option chains, dividends and
the risk-free rate). ``MarketData`` never raises for a provider failure, it
serves what the store has and records the failure; those failures become data
notes. Fund holdings are not requested where look-through means nothing
(physical commodity trusts, cash-like and spot crypto funds), and every proxy
the standard scenarios shock is loaded and enters the long-window factor
covariance, whatever is held.

Privacy: the broker account number never enters the facts. The snapshot,
trades and cash transactions are relabelled with a neutral account id
(``account-1``) before any analytics sees them, so dedupe keys stay stable and
contain no account number, and the finished JSON is scrubbed once more.
"""

from __future__ import annotations

import hashlib
import logging
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
from pydantic import Field

from ..analytics.exposure import (
    DEFAULT_CASH_LIKE_SYMBOLS,
    ExposureError,
    ExposureReport,
    OptionMarketInputs,
    compute_exposure,
)
from ..analytics.factors import (
    CORE_FACTORS,
    FactorCovariance,
    FactorModelReport,
    FactorTarget,
    assign_factor_target,
    estimate_factor_covariance,
    estimate_factor_model,
)
from ..analytics.hedging import (
    DEFAULT_INVERSE_FUNDS,
    DEFAULT_UNIVERSE,
    HedgeParams,
    HedgeReport,
    PriorHedgeState,
    RateInput,
    build_hedge_report,
    continuous_rate,
    is_standard_monthly,
    market_inputs_from_series,
    scenarios_from_report,
)
from ..analytics.housekeeping.base import HousekeepingReport
from ..analytics.housekeeping.runner import (
    AccountProfile,
    ClusterInput,
    HousekeepingExtras,
    ReviewContext,
    run_all,
)
from ..analytics.options import implied_vol, year_fraction
from ..analytics.returns import simple_returns
from ..analytics.risk import RiskParams, RiskReport, compute_risk
from ..analytics.scenarios import (
    STANDARD_HYPOTHETICALS,
    HypotheticalScenario,
    ScenarioParams,
    ScenarioReport,
    run_scenarios,
)
from ..config import Config
from ..events.distributions import us_market_holidays
from ..events.models import DateStatus, Event, EventType
from ..findings.scorecard import build_scorecard, calibration_note
from ..i18n import Text, tr
from ..marketdata.base import (
    CorporateAction,
    Flag,
    HoldingsSnapshot,
    OptionChain,
    OptionQuote,
    PriceSeries,
    SecurityInfo,
)
from ..marketdata.classify import BUILTIN_OVERRIDES
from ..models import (
    QTY_EPS,
    AssetClass,
    CashTransaction,
    Model,
    PortfolioSnapshot,
    Position,
    Trade,
)
from ..thesis.checks import check_thesis, positions_without_thesis
from ..thesis.models import Thesis, ThesisCheck
from .models import (
    ChangeKind,
    EventsFacts,
    PortfolioFacts,
    PositionChange,
    PositionRow,
    ReviewFacts,
    SourceState,
    ThesesFacts,
    ThesisItem,
)

log = logging.getLogger(__name__)

NEUTRAL_ACCOUNT_ID = "account-1"
SECTIONS: tuple[str, ...] = (
    "exposure",
    "risk",
    "factors",
    "scenarios",
    "hedging",
    "housekeeping",
    "events",
    "theses",
    "scorecard",
)

MESSAGES: dict[str, Text] = {
    "account.label": {"en": "Account {n}", "zh": "账户 {n}"},
    "section.error": {
        "en": "Not computed: an internal error ({kind}) occurred. The log has details.",
        "zh": "未能计算：发生内部错误（{kind}），详情见日志。",
    },
    "section.no_positions": {
        "en": "Not computed: the account holds no positions.",
        "zh": "未能计算：账户中没有持仓。",
    },
    "section.no_benchmark": {
        "en": "Not computed: there is no price history for the benchmark {symbol}.",
        "zh": "未能计算：基准 {symbol} 没有价格历史。",
    },
    "section.no_factors": {
        "en": "Not computed: there is no price history for the market factor {symbol}.",
        "zh": "未能计算：市场因子 {symbol} 没有价格历史。",
    },
    "section.needs_factors": {
        "en": "Not computed: the scenarios need the factor model, which is missing.",
        "zh": "未能计算：情景分析需要因子模型，但因子模型缺失。",
    },
    "section.not_held": {
        "en": "Not computed: the account holds only cash.",
        "zh": "未能计算：账户只持有现金。",
    },
    "section.no_weights": {
        "en": "Not computed: no position could be valued for its weight (the exposure report "
        "left every position not evaluated).",
        "zh": "未能计算：没有任何持仓能算出权重（敞口报告中所有持仓都未评估）。",
    },
    "note.weights_fallback": {
        "en": "Exposure could not be computed, so risk, factor and hedge figures use market-value "
        "weights; options are left out of them.",
        "zh": "敞口未能计算，因此风险、因子和对冲数字使用市值权重，其中不包括期权。",
    },
    "note.missing_prices": {
        "en": "No price history for {symbols}; figures that need it leave these out.",
        "zh": "{symbols} 没有价格历史；需要它的数字不包括这些标的。",
    },
    "note.stale_prices": {
        "en": "Prices for {symbols} could not be refreshed; the stored, older prices are used.",
        "zh": "{symbols} 的价格未能更新，使用的是已存的较旧价格。",
    },
    "note.no_holdings": {
        "en": "No holdings list for the funds {symbols}; their look-through is missing.",
        "zh": "基金 {symbols} 没有持仓明细，无法穿透分析。",
    },
    "note.no_risk_free": {
        "en": "No risk-free rate was available; option values and hedge costs assume a rate of 0%.",
        "zh": "没有可用的无风险利率；期权估值和对冲成本按 0% 利率计算。",
    },
    "note.no_covariance": {
        "en": "The long-window factor covariance could not be estimated, so consistent "
        "scenarios are not available.",
        "zh": "未能估计长窗口因子协方差，因此无法给出联动情景的结果。",
    },
    "note.prior_hedge": {
        "en": "The previous run's hedge results could not be read; hedge hysteresis starts "
        "fresh in this run.",
        "zh": "无法读取上次复盘的对冲结果；本次复盘重新开始判断对冲方案的冷却期。",
    },
    "note.account_unknown": {
        "en": "The account type (cash or margin account, IRA or not) is not fully known, so "
        "the rule checks that depend on it are reported as not evaluated. The broker data "
        "does not say; you can set it in Settings.",
        "zh": "账户类型（现金或保证金账户、是否 IRA）不完全确定，依赖它的规则检查显示为未评估。"
        "券商数据没有提供这一信息，你可以在设置中填写。",
    },
    "section.nlv_not_positive": {
        "en": "Not computed: net liquidation is zero or negative, and this figure is a "
        "fraction of net liquidation.",
        "zh": "未能计算：净清算价值为零或负数，而这项数字是相对净清算价值的比例。",
    },
    "note.nlv_not_positive": {
        "en": "Net liquidation is zero or negative in this snapshot (possible for a margin "
        "account in deficit). Exposure, risk, factors, scenarios and hedging are fractions of "
        "net liquidation, so they were not computed; positions, housekeeping, events and "
        "theses were.",
        "zh": "本次快照的净清算价值为零或负数（保证金账户出现亏空时可能如此）。敞口、风险、因子、"
        "情景和对冲都是相对净清算价值的比例，因此没有计算；持仓、账户事务、事件和投资逻辑照常计算。",
    },
    "note.no_margin_data": {
        "en": "The broker data has no margin figures (excess liquidity, maintenance margin). "
        "IBKR Flex statements and CSV files do not include them, so the margin checks are "
        "reported as not evaluated; nothing is estimated.",
        "zh": "券商数据中没有保证金数值（超额流动性、维持保证金）。IBKR Flex 报表和 CSV "
        "文件都不包含这些数据，因此保证金相关的规则检查显示为未评估，不做估算。",
    },
    "note.no_returns": {
        "en": "Daily returns could not be computed (internal error {kind}; the log has "
        "details), so figures that need price history are missing.",
        "zh": "未能计算日收益率（内部错误 {kind}，详情见日志），因此需要价格历史的数字缺失。",
    },
    "note.no_option_inputs": {
        "en": "Option spot, volatility and rate inputs could not be prepared (internal error "
        "{kind}; the log has details); options are valued from their own marks.",
        "zh": "未能准备期权的现价、波动率和利率输入（内部错误 {kind}，详情见日志）；"
        "期权按其自身标价估值。",
    },
    "note.events_sources_unknown": {
        "en": "The event sources were not refreshed in this run; the stored events are used.",
        "zh": "本次复盘没有更新事件来源，使用的是已存的事件。",
    },
}


def _t(key: str, lang: str, /, **params: object) -> str:
    return tr(MESSAGES[key], lang, **params)


# -- inputs --------------------------------------------------------------------------


class FactsParams(Model):
    """Windows and limits for gathering market data. Defaults follow the
    analytics' own windows (risk 1 year, factors 2 years, factor covariance
    10 years, replays back to 2007); ``history_years`` comes from
    ``config.marketdata.history_years`` when not set."""

    history_years: int | None = Field(default=None, ge=1, le=40)
    # Hedge candidates only need the hedge window twice over (2 x 252 returns).
    hedge_history_days: int = Field(default=3 * 366, ge=400)
    # Option chains for hedge pricing: these funds always, plus held names
    # weighing at least ``chain_min_weight``, at most ``max_chain_names`` names.
    chain_funds: list[str] = Field(default_factory=lambda: ["SPY", "QQQ"])
    chain_min_weight: float = Field(default=0.05, ge=0)
    max_chain_names: int = Field(default=6, ge=0)
    # Dividend history for yields: ex-dates within this many days before as_of.
    dividend_lookback_days: int = Field(default=400, ge=366)
    # Events passed to the housekeeping checks: this window around as_of.
    housekeeping_events_back_days: int = Field(default=400, ge=0)
    housekeeping_events_ahead_days: int = Field(default=60, ge=0)
    # Window the event sources are asked for. Wider than the review windows
    # (``config.review.events_*_days``): earnings sources only return the next
    # report date, often six to eight weeks out, when asked far enough ahead.
    events_fetch_ahead_days: int = Field(default=120, ge=1)
    events_fetch_back_days: int = Field(default=35, ge=0)
    # The next earnings and ex-dividend dates are looked up this far ahead.
    next_dates_ahead_days: int = Field(default=400, ge=1)
    # Every active thesis's symbol and benchmarks are loaded from this many
    # days before its start date (or before the last ``thesis_recent_days``,
    # whichever is earlier: ``thesis.checks`` reads that window too), so the
    # "since start" conditions have a start price whatever is held.
    thesis_lead_days: int = Field(default=7, ge=0)
    thesis_recent_days: int = Field(default=31, ge=1)
    # FX rates for held series in another currency than the account's base:
    # this many days before as_of, enough for the risk (1 year) and factor
    # (2 year) windows.
    fx_history_days: int = Field(default=3 * 366, ge=400)


@dataclass
class MarketInputs:
    """Market data loaded for one run. ``series`` holds every price series
    requested (keys upper-case); ``option_quotes`` maps held option keys to
    their quote in the chain."""

    info: dict[str, SecurityInfo] = field(default_factory=dict)
    holdings: dict[str, HoldingsSnapshot] = field(default_factory=dict)
    series: dict[str, PriceSeries] = field(default_factory=dict)
    chains: list[OptionChain] = field(default_factory=list)
    option_quotes: dict[str, OptionQuote] = field(default_factory=dict)
    actions: dict[str, list[CorporateAction]] = field(default_factory=dict)
    risk_free: float | None = None  # annual, fraction
    risk_free_source: str | None = None
    risk_free_date: date | None = None
    targets: dict[str, FactorTarget] = field(default_factory=dict)
    # Per currency other than the account's base: a level series of base
    # currency per one unit of it, indexed by date (``analytics.returns.to_base_currency``).
    fx_rates: dict[str, pd.Series] = field(default_factory=dict)

    def adj_frame(self, symbols: Iterable[str] | None = None) -> pd.DataFrame:
        return _frame(self.series, "adj_close", symbols)

    def close_frame(self, symbols: Iterable[str] | None = None) -> pd.DataFrame:
        return _frame(self.series, "close", symbols)


def _frame(
    series: Mapping[str, PriceSeries], column: str, symbols: Iterable[str] | None
) -> pd.DataFrame:
    wanted = list(series) if symbols is None else [s.upper() for s in symbols]
    cols = {
        s: series[s].frame[column]
        for s in wanted
        if s in series and not series[s].frame.empty and column in series[s].frame
    }
    if not cols:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="date"), dtype="float64")
    frame = pd.DataFrame(cols).astype("float64").sort_index()
    frame.index = pd.DatetimeIndex(frame.index, name="date")
    return frame


def held_market_symbols(snapshot: PortfolioSnapshot) -> list[str]:
    """Market symbols of every non-cash position (underlyings for options), sorted."""
    return sorted(
        {
            p.instrument.market_symbol
            for p in snapshot.positions
            if p.instrument.asset_class is not AssetClass.CASH and abs(p.quantity) > QTY_EPS
        }
    )


# Asset classes of funds whose holdings list says nothing useful: a physical
# commodity trust holds bullion, a T-bill or money-market fund holds cash-like
# paper, a spot crypto trust holds the coin. Their exposure is the fund itself.
NO_LOOK_THROUGH_CLASSES: frozenset[str] = frozenset({"treasury_bills", "cash", "crypto"})


def look_through_meaningless(symbol: str, info: SecurityInfo | None) -> bool:
    """True for a fund whose holdings are not worth requesting (see
    ``NO_LOOK_THROUGH_CLASSES``; any ``commodity:*`` class counts too). Without
    a classification the curated tables decide."""
    sym = symbol.upper()
    if sym in DEFAULT_CASH_LIKE_SYMBOLS:
        return True
    asset_class = (info.asset_class if info is not None else None) or BUILTIN_OVERRIDES.get(sym)
    value = (asset_class or "").lower()
    if value.startswith("commodity:") or value in NO_LOOK_THROUGH_CLASSES:
        return True
    return info is not None and (info.quote_type or "").upper() == "MONEYMARKET"


def load_classification(snapshot: PortfolioSnapshot, market: Any, inputs: MarketInputs) -> None:
    """Classification of the held market symbols and holdings of held funds
    (not of funds whose look-through is meaningless, ``look_through_meaningless``)."""
    symbols = held_market_symbols(snapshot)
    inputs.info.update(market.security_info(symbols) if symbols else {})
    for sym in symbols:
        info = inputs.info.get(sym)
        inst_fund = any(
            p.instrument.market_symbol == sym
            and p.instrument.asset_class in (AssetClass.ETF, AssetClass.FUND)
            for p in snapshot.positions
        )
        if look_through_meaningless(sym, info):
            continue
        if (info is not None and info.is_fund) or inst_fund:
            snap = market.holdings(sym)
            if snap is not None:
                inputs.holdings[sym] = snap
    inputs.targets = {
        sym: assign_factor_target(sym, inputs.info.get(sym), cash_like_symbols=_cash_like(inputs))
        for sym in symbols
    }


def _cash_like(inputs: MarketInputs) -> list[str]:
    extra = [
        s
        for s, i in inputs.info.items()
        if (i.asset_class or "").lower() in ("treasury_bills", "cash")
    ]
    return sorted({*DEFAULT_CASH_LIKE_SYMBOLS, *extra})


def scenario_proxies(
    hypotheticals: Sequence[HypotheticalScenario] | None = None,
    params: ScenarioParams | None = None,
) -> list[str]:
    """Every factor proxy the hypothetical shocks reference (default: the
    standard set): the shocked proxies, the rates proxy of a yield shock and
    the market proxy that sets the option volatility rule. Consistent mode
    needs all of them in the long-window factor covariance, whatever is held."""
    sp = params or ScenarioParams()
    out: list[str] = [sp.market_proxy.upper()]
    for sc in STANDARD_HYPOTHETICALS if hypotheticals is None else hypotheticals:
        out += [s.upper() for s in sc.shocks]
        if sc.rate_shock_bp is not None:
            out.append(sp.rates_proxy.upper())
    return list(dict.fromkeys(out))


@dataclass(frozen=True)
class PricePlan:
    """Which symbols are loaded over which window. Each symbol is in one
    list only: ``thesis_symbols`` holds the thesis symbols and benchmarks
    whose thesis starts before the window they would otherwise get."""

    long_symbols: list[str]
    long_start: date
    short_symbols: list[str]
    short_start: date
    end: date
    thesis_symbols: list[str] = field(default_factory=list)
    thesis_start: date | None = None

    def windows(self) -> list[tuple[list[str], date]]:
        """The price requests: (symbols, start), each up to ``end``."""
        out = [(self.long_symbols, self.long_start), (self.short_symbols, self.short_start)]
        if self.thesis_start is not None:
            out.append((self.thesis_symbols, self.thesis_start))
        return [(symbols, start) for symbols, start in out if symbols]


def thesis_price_needs(
    theses: Sequence[Thesis], as_of: date, params: FactsParams | None = None
) -> dict[str, date]:
    """Symbol -> the earliest date the checks of the active theses read it
    from: each thesis's own symbol and the benchmarks its conditions name
    (a condition without one uses the review benchmark, loaded anyway)."""
    p = params or FactsParams()
    needs: dict[str, date] = {}
    for thesis in theses:
        if not thesis.active:
            continue
        start = min(thesis.start_date, as_of - timedelta(days=p.thesis_recent_days))
        need = start - timedelta(days=p.thesis_lead_days)
        symbols = [thesis.symbol, *(c.benchmark for c in thesis.invalidation if c.benchmark)]
        for raw in symbols:
            sym = (raw or "").strip().upper()
            if sym:
                needs[sym] = min(needs.get(sym, need), need)
    return needs


def price_plan(
    snapshot: PortfolioSnapshot,
    inputs: MarketInputs,
    config: Config,
    as_of: date,
    params: FactsParams | None = None,
    theses: Sequence[Thesis] = (),
) -> PricePlan:
    """Which symbols are loaded over which window. ``theses``: the active
    theses, whose symbols and benchmarks are loaded from their start dates."""
    p = params or FactsParams()
    years = p.history_years or config.marketdata.history_years
    held = held_market_symbols(snapshot)
    benchmark = config.review.benchmark.upper()
    long: list[str] = [*held, benchmark, *(f.proxy.upper() for f in CORE_FACTORS)]
    for target in inputs.targets.values():
        long += [s for s in (target.sector_etf, target.short_history_proxy) if s]
    long += scenario_proxies()
    replay = ScenarioParams().replay_proxies
    long += [replay[s] for s in held if s in replay]
    long = list(dict.fromkeys(s.upper() for s in long))
    short: list[str] = []
    if config.hedging.enabled:
        hedge = [c.symbol for c in DEFAULT_UNIVERSE] + [f.symbol for f in DEFAULT_INVERSE_FUNDS]
        short = [s for s in dict.fromkeys(s.upper() for s in hedge) if s not in long]
    try:
        long_start = as_of.replace(year=as_of.year - years)
    except ValueError:  # 29 February
        long_start = as_of.replace(year=as_of.year - years, day=28)
    short_start = as_of - timedelta(days=p.hedge_history_days)
    thesis_symbols: list[str] = []
    thesis_start: date | None = None
    for sym, need in thesis_price_needs(theses, as_of, p).items():
        if (sym in long and long_start <= need) or (sym in short and short_start <= need):
            continue
        thesis_symbols.append(sym)
        thesis_start = need if thesis_start is None else min(thesis_start, need)
    moved = set(thesis_symbols)
    return PricePlan(
        long_symbols=[s for s in long if s not in moved],
        long_start=long_start,
        short_symbols=[s for s in short if s not in moved],
        short_start=short_start,
        end=as_of,
        thesis_symbols=thesis_symbols,
        thesis_start=thesis_start,
    )


def series_currencies(snapshot: PortfolioSnapshot, inputs: MarketInputs) -> dict[str, str]:
    """Market symbol -> currency of its prices: the price series' own currency,
    else the held instrument's (upper-case)."""
    out: dict[str, str] = {}
    for pos in snapshot.positions:
        inst = pos.instrument
        if inst.asset_class is not AssetClass.CASH and inst.currency:
            out.setdefault(inst.market_symbol, inst.currency.upper())
    for sym, series in inputs.series.items():
        if series.currency:
            out[sym.upper()] = series.currency.upper()
    return out


def load_fx_rates(
    snapshot: PortfolioSnapshot,
    market: Any,
    inputs: MarketInputs,
    as_of: date,
    params: FactsParams | None = None,
) -> None:
    """``inputs.fx_rates`` for every price currency other than the account's
    base, from the FX provider over ``params.fx_history_days``. The provider
    quotes units of each currency per one base; the analytics take the
    inverse. A currency without rates is left out, and risk and factors then
    note that series as kept in its own currency."""
    p = params or FactsParams()
    base = snapshot.base_currency.upper()
    foreign = sorted({c for c in series_currencies(snapshot, inputs).values() if c != base})
    if not foreign:
        return
    start = as_of - timedelta(days=p.fx_history_days)
    for ccy, series in market.fx_rates(base, foreign, start, as_of).items():
        levels = {
            pd.Timestamp(r.date): 1.0 / r.rate
            for r in series.rates
            if r.rate is not None and math.isfinite(r.rate) and r.rate > 0
        }
        if levels:
            inputs.fx_rates[ccy.upper()] = pd.Series(levels, dtype="float64").sort_index()


def load_prices(
    snapshot: PortfolioSnapshot,
    market: Any,
    inputs: MarketInputs,
    config: Config,
    as_of: date,
    params: FactsParams | None = None,
    theses: Sequence[Thesis] = (),
) -> None:
    """Daily bars (``price_plan``), FX rates for series in another currency
    than the base (``load_fx_rates``), option chains (held contracts and hedge
    tenors), dividends and the risk-free rate."""
    p = params or FactsParams()
    plan = price_plan(snapshot, inputs, config, as_of, p, theses)
    for symbols, start in plan.windows():
        inputs.series.update(market.prices(symbols, start, plan.end))
    load_fx_rates(snapshot, market, inputs, as_of, p)

    rf = market.risk_free_rate(as_of)
    if rf.rate is not None and math.isfinite(rf.rate):
        inputs.risk_free = rf.rate
        inputs.risk_free_source = rf.series_id
        inputs.risk_free_date = rf.observation_date

    # Chains of the held option contracts.
    seen: set[tuple[str, date]] = set()
    for pos in snapshot.positions:
        inst = pos.instrument
        if not inst.is_option or inst.expiry is None or inst.expiry < as_of:
            continue
        und = inst.market_symbol
        if (und, inst.expiry) in seen:
            continue
        seen.add((und, inst.expiry))
        chain = market.option_chain(und, inst.expiry)
        if chain is not None:
            inputs.chains.append(chain)
    for pos in snapshot.positions:
        inst = pos.instrument
        if not inst.is_option:
            continue
        quote = _quote_for(inputs.chains, pos)
        if quote is not None:
            inputs.option_quotes[inst.key] = quote

    # Chains at the hedge tenor, for hedge pricing.
    if config.hedging.enabled and config.hedging.allow_options and p.max_chain_names > 0:
        nav = snapshot.net_liquidation
        weights: dict[str, float] = {}
        if nav > 0:
            for pos in snapshot.positions:
                if _linear(pos):
                    sym = pos.instrument.market_symbol
                    weights[sym] = weights.get(sym, 0.0) + pos.market_value_base / nav
        names = [s for s, w in sorted(weights.items(), key=lambda kv: -abs(kv[1]))]
        names = [s for s in names if abs(weights[s]) >= p.chain_min_weight]
        wanted = list(dict.fromkeys([*(f.upper() for f in p.chain_funds), *names]))
        for sym in wanted[: p.max_chain_names]:
            expiry = _hedge_expiry(market.option_expiries(sym).expiries, as_of)
            if expiry is None or (sym, expiry) in seen:
                continue
            seen.add((sym, expiry))
            chain = market.option_chain(sym, expiry)
            if chain is not None:
                inputs.chains.append(chain)

    # Dividends (hedge yields, housekeeping dividend checks).
    div_symbols = {*held_market_symbols(snapshot), *(c.underlying.upper() for c in inputs.chains)}
    start = as_of - timedelta(days=p.dividend_lookback_days)
    for sym in sorted(div_symbols):
        acts = market.actions(sym, start, as_of + timedelta(days=60))
        if acts.actions:
            inputs.actions[sym] = list(acts.actions)


def gather_market_inputs(
    snapshot: PortfolioSnapshot,
    market: Any,
    config: Config,
    as_of: date,
    params: FactsParams | None = None,
    theses: Sequence[Thesis] = (),
) -> MarketInputs:
    """Both loading steps in one call."""
    inputs = MarketInputs()
    load_classification(snapshot, market, inputs)
    load_prices(snapshot, market, inputs, config, as_of, params, theses)
    return inputs


def hedge_params(as_of: date) -> HedgeParams:
    """``HedgeParams`` defaults with the regular NYSE full-day holidays from
    four years before ``as_of`` to the year after, so session counts (quote
    age, the suggestion cool-down) skip them."""
    years = range(as_of.year - 4, as_of.year + 2)
    return HedgeParams(holidays=sorted(d for y in years for d in us_market_holidays(y)))


def _hedge_expiry(expiries: Sequence[date], as_of: date) -> date | None:
    """The expiry the hedge module will pick: 70-135 days out, standard
    monthly first, then nearest 90 days (``hedge_params`` values)."""
    hp = hedge_params(as_of)
    target = hp.target_tenor_days
    lo, hi = target - hp.tenor_days_before, target + hp.tenor_days_after
    options = [e for e in expiries if lo <= (e - as_of).days <= hi]
    if not options:
        return None
    options.sort(
        key=lambda e: (not is_standard_monthly(e, hp.holidays), abs((e - as_of).days - target))
    )
    return options[0]


def _quote_for(chains: Sequence[OptionChain], pos: Position) -> OptionQuote | None:
    inst = pos.instrument
    if inst.expiry is None or inst.strike is None or inst.right is None:
        return None
    for chain in chains:
        if chain.underlying.upper() != inst.market_symbol or chain.expiry != inst.expiry:
            continue
        for q in chain.quotes:
            if q.right is inst.right and abs(q.strike - inst.strike) < 1e-6:
                return q
    return None


def _linear(pos: Position) -> bool:
    inst = pos.instrument
    return (
        inst.asset_class not in (AssetClass.OPTION, AssetClass.FUTURE, AssetClass.CASH)
        and abs(pos.quantity) > QTY_EPS
    )


# -- account neutralisation ----------------------------------------------------------


def account_label(account_id: str, known_accounts: Sequence[str], lang: str) -> str:
    """ "Account N" with N the position of ``account_id`` among the known
    accounts (sorted), never the account number itself."""
    ordered = sorted(set(known_accounts) | {account_id})
    return _t("account.label", lang, n=ordered.index(account_id) + 1)


def neutral_snapshot(snapshot: PortfolioSnapshot) -> PortfolioSnapshot:
    return snapshot.model_copy(update={"account_id": NEUTRAL_ACCOUNT_ID})


def _neutral_trades(trades: Iterable[Trade]) -> list[Trade]:
    return [t.model_copy(update={"account_id": NEUTRAL_ACCOUNT_ID}) for t in trades]


def _neutral_cash(rows: Iterable[CashTransaction]) -> list[CashTransaction]:
    return [x.model_copy(update={"account_id": NEUTRAL_ACCOUNT_ID}) for x in rows]


def _looks_like_account_number(account_id: str) -> bool:
    return len(account_id) >= 5 and any(ch.isdigit() for ch in account_id)


def clean_json(value: Any, scrub: Sequence[tuple[str, str]] = ()) -> Any:
    """JSON value with non-finite floats as ``None`` and each ``(secret,
    replacement)`` substituted in every string."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        for secret, repl in scrub:
            if secret and secret in value:
                value = value.replace(secret, repl)
        return value
    if isinstance(value, dict):
        return {clean_json(k, scrub): clean_json(v, scrub) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [clean_json(v, scrub) for v in value]
    return value


# -- section helpers -----------------------------------------------------------------


class SectionUnavailable(Exception):
    """A section cannot be computed; the message is user-facing (run language)."""


@dataclass
class _Sections:
    lang: str
    errors: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def run(self, name: str, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except (SectionUnavailable, ExposureError) as exc:
            self.errors[name] = str(exc)
        except Exception as exc:  # one section must never stop the others
            log.exception("facts section %s failed", name)
            self.errors[name] = _t("section.error", self.lang, kind=type(exc).__name__)
        return None

    def note(self, text: str) -> None:
        if text and text not in self.notes:
            self.notes.append(text)


def _join(symbols: Iterable[str]) -> str:
    return ", ".join(sorted(symbols))


def risk_params(config: Config, benchmark: str) -> RiskParams:
    """The risk settings of a review. The looser "related" grouping never asks
    for more correlation than the cluster threshold set in ``config.review``."""
    cluster = config.review.cluster_correlation
    related = RiskParams.model_fields["related_correlation"].default
    return RiskParams(
        benchmark=benchmark,
        cluster_correlation=cluster,
        related_correlation=min(related, cluster),
    )


def _weights_from_exposure(report: ExposureReport) -> dict[str, float]:
    out: dict[str, float] = {}
    for p in report.positions:
        if p.method in ("cash", "not_evaluated", "invalid") or p.weight is None:
            continue
        if not math.isfinite(p.weight):
            continue
        out[p.market_symbol] = out.get(p.market_symbol, 0.0) + p.weight
    return {k: v for k, v in out.items() if abs(v) > 0}


def _weights_from_positions(snapshot: PortfolioSnapshot) -> dict[str, float]:
    nav = snapshot.net_liquidation
    out: dict[str, float] = {}
    if not math.isfinite(nav) or nav <= 0:
        return out
    for pos in snapshot.positions:
        if _linear(pos) and math.isfinite(pos.market_value_base):
            sym = pos.instrument.market_symbol
            out[sym] = out.get(sym, 0.0) + pos.market_value_base / nav
    return {k: v for k, v in out.items() if abs(v) > 0}


def _option_inputs(
    snapshot: PortfolioSnapshot, inputs: MarketInputs, as_of: date, returns: pd.DataFrame
) -> dict[str, OptionMarketInputs]:
    """Spot, volatility, rate and dividend yield per option underlying. The
    volatility is the implied volatility of the held contract's quote in the
    chain (``chain_iv``), else the underlying's one-year realized volatility."""
    rate = math.log1p(inputs.risk_free) if inputs.risk_free is not None else None
    closes = inputs.close_frame()
    out: dict[str, OptionMarketInputs] = {}
    for pos in snapshot.positions:
        inst = pos.instrument
        if not inst.is_option:
            continue
        und = inst.market_symbol
        if und in out:
            continue
        spot = _last_value(closes, und, as_of)
        info = inputs.info.get(und)
        q = info.dividend_yield if info and info.dividend_yield is not None else 0.0
        q = math.log1p(q) if q is not None and math.isfinite(q) and q > -1 else 0.0
        vol, source = None, "realized_1y"
        quote = inputs.option_quotes.get(inst.key)
        if quote is not None and quote.mid is not None and spot and inst.expiry and inst.strike:
            iv = implied_vol(
                inst.right,
                quote.mid,
                spot,
                inst.strike,
                year_fraction(as_of, inst.expiry),
                rate or 0.0,
                q,
            )
            if iv is not None and math.isfinite(iv):
                vol, source = iv, "chain_iv"
        if vol is None and und in returns.columns:
            r = returns[und].dropna()
            r = r[r.index <= pd.Timestamp(as_of)].iloc[-252:]
            if len(r) >= 60:
                sd = float(r.std(ddof=1)) * math.sqrt(252)
                vol = sd if math.isfinite(sd) and sd > 0 else None
        flags: list[Flag] = []
        if und in inputs.series:
            flags = [f for f in inputs.series[und].provenance.flags if f is Flag.STALE]
        out[und] = OptionMarketInputs(
            spot=spot if spot and spot > 0 else None,
            vol=vol,
            vol_source=source,
            rate=rate,
            dividend_yield=q,
            flags=flags,
        )
    return out


def _last_value(frame: pd.DataFrame, symbol: str, as_of: date) -> float | None:
    if symbol not in frame.columns:
        return None
    s = frame[symbol].dropna()
    s = s[s.index <= pd.Timestamp(as_of)]
    if s.empty:
        return None
    v = float(s.iloc[-1])
    return v if math.isfinite(v) else None


def _returns_1d_1m(
    adj: pd.DataFrame, symbol: str, as_of: date
) -> tuple[float | None, float | None]:
    if symbol not in adj.columns:
        return None, None
    s = adj[symbol].dropna()
    s = s[(s.index <= pd.Timestamp(as_of)) & (s > 0)]
    r1 = float(s.iloc[-1] / s.iloc[-2] - 1) if len(s) >= 2 else None
    r21 = float(s.iloc[-1] / s.iloc[-22] - 1) if len(s) >= 22 else None
    return (
        r1 if r1 is not None and math.isfinite(r1) else None,
        r21 if r21 is not None and math.isfinite(r21) else None,
    )


# -- portfolio -----------------------------------------------------------------------


def portfolio_facts(
    snapshot: PortfolioSnapshot,
    previous: PortfolioSnapshot | None,
    inputs: MarketInputs,
    label: str,
    thesis_symbols: set[str],
) -> PortfolioFacts:
    """Position rows and the changes since ``previous``."""
    nav = snapshot.net_liquidation
    adj = inputs.adj_frame()
    rows: list[PositionRow] = []
    for pos in snapshot.positions:
        inst = pos.instrument
        if inst.asset_class is AssetClass.CASH:
            continue
        sym = inst.market_symbol
        info = inputs.info.get(sym)
        upnl = (
            pos.unrealized_pnl * pos.fx_rate_to_base
            if pos.unrealized_pnl is not None and math.isfinite(pos.unrealized_pnl)
            else None
        )
        cost = pos.cost_basis_money
        pct = (
            pos.unrealized_pnl / abs(cost)
            if pos.unrealized_pnl is not None and cost is not None and abs(cost) > 1e-9
            else None
        )
        # The market symbol's classification and price history describe the
        # underlying; a derivative keeps its own class and description, and has
        # no daily bars of its own, so it shows no 1-day or 1-month return.
        derivative = inst.asset_class in (AssetClass.OPTION, AssetClass.FUTURE)
        r1, r21 = (None, None) if derivative else _returns_1d_1m(adj, sym, snapshot.as_of)
        own = None if derivative else info
        rows.append(
            PositionRow(
                key=inst.key,
                symbol=sym,
                name=(own.name if own and own.name else None) or inst.name,
                asset_class=(own.asset_class if own and own.asset_class else None)
                or inst.asset_class.value,
                sector=own.sector if own else None,
                is_option=inst.is_option,
                expiry=inst.expiry,
                quantity=pos.quantity,
                price=pos.mark_price,
                currency=inst.currency,
                market_value=pos.market_value_base,
                weight=pos.market_value_base / nav if nav > 0 else 0.0,
                cost_basis_price=pos.cost_basis_price,
                unrealized_pnl=upnl,
                unrealized_pct=pct if pct is not None and math.isfinite(pct) else None,
                return_1d=r1,
                return_1m=r21,
                has_thesis=sym in thesis_symbols,
            )
        )
    rows.sort(key=lambda r: (-abs(r.weight), r.key))
    gross = snapshot.summary.gross_position_value
    if gross is None or not math.isfinite(gross):
        gross = sum(abs(p.market_value_base) for p in snapshot.positions)
    cash = snapshot.summary.cash
    facts = PortfolioFacts(
        account_label=label,
        as_of=snapshot.as_of,
        base_currency=snapshot.base_currency,
        net_liquidation=nav,
        cash=cash,
        cash_weight=cash / nav if nav > 0 else 0.0,
        gross_position_value=gross,
        positions=rows,
    )
    if previous is not None:
        facts.previous_as_of = previous.as_of
        if previous.net_liquidation > 0:
            facts.net_liquidation_change = nav / previous.net_liquidation - 1
        facts.changes = position_changes(snapshot, previous)
    return facts


def position_changes(
    snapshot: PortfolioSnapshot, previous: PortfolioSnapshot
) -> list[PositionChange]:
    """Opened, closed, increased and reduced positions by instrument key.
    A position whose sign flipped counts as opened (a new direction)."""

    def quantities(s: PortfolioSnapshot) -> dict[str, tuple[float, str]]:
        out: dict[str, tuple[float, str]] = {}
        for p in s.positions:
            if p.instrument.asset_class is AssetClass.CASH:
                continue
            q = out.get(p.key, (0.0, p.instrument.market_symbol))[0] + p.quantity
            out[p.key] = (q, p.instrument.market_symbol)
        return out

    now, before = quantities(snapshot), quantities(previous)
    changes: list[PositionChange] = []
    for key in sorted(set(now) | set(before)):
        q1, sym = now.get(key, (0.0, before.get(key, (0.0, ""))[1]))
        q0 = before.get(key, (0.0, sym))[0]
        if abs(q1 - q0) <= QTY_EPS:
            continue
        if abs(q0) <= QTY_EPS or (abs(q1) > QTY_EPS and (q0 > 0) != (q1 > 0)):
            kind = ChangeKind.OPENED
        elif abs(q1) <= QTY_EPS:
            kind = ChangeKind.CLOSED
        elif abs(q1) > abs(q0):
            kind = ChangeKind.INCREASED
        else:
            kind = ChangeKind.REDUCED
        changes.append(
            PositionChange(key=key, symbol=sym, kind=kind, quantity_before=q0, quantity_after=q1)
        )
    return changes


# -- the builder ---------------------------------------------------------------------


@dataclass
class FactsContext:
    """Everything ``build_facts`` reads besides the market inputs."""

    snapshot: PortfolioSnapshot  # the real snapshot (account number inside)
    previous: PortfolioSnapshot | None
    trades: list[Trade]
    cash_transactions: list[CashTransaction]
    theses: list[Thesis]
    thesis_last_reviewed: dict[str, date]
    events_upcoming: list[Event]
    events_recent: list[Event]
    events_window: list[Event]  # for housekeeping (dividends, splits, corporate actions)
    event_sources: list[SourceState] | None  # None = not refreshed in this run
    findings_history: list[Any]  # findings.models.Finding
    outcomes_history: list[Any]  # findings.models.FindingOutcome
    prior_hedging: dict[str, Any] | None  # the previous run's facts["hedging"]
    known_accounts: list[str]
    market_notes: list[str] = field(default_factory=list)  # fetch failures, user-facing
    # Next earnings and ex-dividend date per held name (``next_event_dates``).
    events_next: list[Event] = field(default_factory=list)


def build_facts(
    ctx: FactsContext,
    inputs: MarketInputs,
    config: Config,
    *,
    run_id: str,
    kind: str,
    generated_at: datetime,
) -> ReviewFacts:
    """Compute every section of the run's facts (see the module docstring).

    The snapshot date is the analytics' ``as_of``. Raises only when the
    portfolio section itself cannot be built (a malformed snapshot)."""
    lang = config.general.language
    real = ctx.snapshot
    snap = neutral_snapshot(real)
    as_of = snap.as_of
    nav = snap.net_liquidation
    # Weights are fractions of net liquidation: when it is zero or negative
    # with positions held (a margin account in deficit) the sections built on
    # them say so instead of failing. An empty account keeps its own messages.
    nav_ok = (math.isfinite(nav) and nav > 0) or not snap.positions
    benchmark = config.review.benchmark.upper()
    sec = _Sections(lang)
    if not nav_ok:
        sec.note(_t("note.nlv_not_positive", lang))

    def need_nav() -> None:
        if not nav_ok:
            raise SectionUnavailable(_t("section.nlv_not_positive", lang))

    label = account_label(real.account_id, ctx.known_accounts, lang)
    for text in ctx.market_notes:
        sec.note(text)

    active = [t for t in ctx.theses if t.active]
    thesis_symbols = {t.symbol.upper() for t in active}
    previous = neutral_snapshot(ctx.previous) if ctx.previous else None
    portfolio = portfolio_facts(snap, previous, inputs, label, thesis_symbols)
    held = held_market_symbols(snap)
    _price_notes(sec, inputs, held, benchmark)

    adj = inputs.adj_frame()
    returns = pd.DataFrame(index=pd.DatetimeIndex([], name="date"), dtype="float64")
    option_inputs: dict[str, OptionMarketInputs] = {}
    # Shared inputs: a failure here must not stop the sections that can do
    # without them (exposure values options from their marks, housekeeping
    # needs no return panel).
    try:
        if not adj.empty:
            returns = simple_returns(adj, calendar_symbol=benchmark)
    except Exception as exc:
        log.exception("return panel failed")
        returns = pd.DataFrame(index=pd.DatetimeIndex([], name="date"), dtype="float64")
        sec.note(_t("note.no_returns", lang, kind=type(exc).__name__))
    try:
        option_inputs = _option_inputs(snap, inputs, as_of, returns)
    except Exception as exc:
        log.exception("option inputs failed")
        sec.note(_t("note.no_option_inputs", lang, kind=type(exc).__name__))
    cash_like = _cash_like(inputs)
    currencies = series_currencies(snap, inputs)

    # -- exposure
    def exposure() -> ExposureReport:
        need_nav()
        if not snap.positions and not snap.cash:
            raise SectionUnavailable(_t("section.no_positions", lang))
        return compute_exposure(
            snap, inputs.info, inputs.holdings, option_inputs=option_inputs, lang=lang
        )

    exposure_report: ExposureReport | None = sec.run("exposure", exposure)
    funds = exposure_report.funds if exposure_report else []
    # A commodity trust or T-bill fund has no holdings worth a list; it is
    # not "missing" its look-through.
    funds_missing = [
        f.symbol
        for f in funds
        if f.status == "missing"
        and not look_through_meaningless(f.symbol, inputs.info.get(f.symbol))
    ]
    if funds_missing:
        sec.note(_t("note.no_holdings", lang, symbols=_join(funds_missing)))
    if exposure_report is not None:
        weights = _weights_from_exposure(exposure_report)
    else:
        weights = _weights_from_positions(snap)
        if weights:
            sec.note(_t("note.weights_fallback", lang))
    if inputs.risk_free is None:
        sec.note(_t("note.no_risk_free", lang))

    # -- risk
    def risk() -> RiskReport:
        need_nav()
        if not weights:
            evaluated_none = bool(held) and exposure_report is not None
            raise SectionUnavailable(
                _t("section.no_weights" if evaluated_none else "section.not_held", lang)
            )
        if benchmark not in returns.columns or returns[benchmark].dropna().empty:
            raise SectionUnavailable(_t("section.no_benchmark", lang, symbol=benchmark))
        proxies = {
            s: t.short_history_proxy
            for s, t in inputs.targets.items()
            if t.short_history_proxy and t.short_history_proxy in returns.columns
        }
        cols = [c for c in dict.fromkeys([*weights, *proxies.values(), benchmark]) if c in returns]
        return compute_risk(
            weights,
            returns[cols],
            returns[benchmark],
            as_of,
            risk_params(config, benchmark),
            proxies=proxies,
            cash_like=cash_like,
            currencies={c: currencies[c] for c in cols if c in currencies},
            base_currency=snap.base_currency,
            fx_rates=inputs.fx_rates,
            lang=lang,
        )

    risk_report: RiskReport | None = sec.run("risk", risk)

    # -- factors
    factor_cols = list(
        dict.fromkeys(
            [f.proxy.upper() for f in CORE_FACTORS]
            + [t.sector_etf for t in inputs.targets.values() if t.sector_etf]
        )
    )

    def factors() -> FactorModelReport:
        need_nav()
        if not held:
            raise SectionUnavailable(_t("section.not_held", lang))
        market_proxy = CORE_FACTORS[0].proxy.upper()
        if market_proxy not in returns.columns or returns[market_proxy].dropna().empty:
            raise SectionUnavailable(_t("section.no_factors", lang, symbol=market_proxy))
        pos_cols = [s for s in held if s in returns.columns]
        fac_cols = [s for s in factor_cols if s in returns.columns]
        return estimate_factor_model(
            returns[pos_cols],
            returns[fac_cols],
            as_of,
            targets={s: inputs.targets[s] for s in held if s in inputs.targets},
            weights=weights,
            net_liquidation=nav,
            currencies={c: currencies[c] for c in [*pos_cols, *fac_cols] if c in currencies},
            base_currency=snap.base_currency,
            fx_rates=inputs.fx_rates,
            lang=lang,
        )

    factor_report: FactorModelReport | None = sec.run("factors", factors)

    # -- scenarios
    def scenarios() -> ScenarioReport:
        need_nav()
        if factor_report is None:
            raise SectionUnavailable(_t("section.needs_factors", lang))
        cov: FactorCovariance | None = None
        try:
            # Every proxy a standard shock references plus every factor of the
            # model, so a "semiconductors -30%" shock is evaluated in
            # consistent mode also for a portfolio without semiconductor names.
            wanted = [*factor_cols, *(f.proxy.upper() for f in factor_report.factors)]
            wanted += scenario_proxies()
            fac_cols = [s for s in dict.fromkeys(wanted) if s in returns.columns]
            cov = estimate_factor_covariance(returns[fac_cols], as_of, lang=lang)
        except Exception:
            log.exception("factor covariance failed")
            sec.note(_t("note.no_covariance", lang))
        return run_scenarios(
            snap.positions,
            nav,
            as_of,
            factor_report,
            factor_covariance=cov,
            prices=adj,
            option_inputs=option_inputs,
            lang=lang,
        )

    scenario_report: ScenarioReport | None = sec.run("scenarios", scenarios)

    # -- hedging
    def hedging() -> HedgeReport:
        need_nav()
        spot, adv = market_inputs_from_series(inputs.series, as_of)
        prior, prior_ok = _prior_hedge(ctx.prior_hedging, ctx.findings_history)
        if not prior_ok:
            sec.note(_t("note.prior_hedge", lang))
        rate = (
            RateInput(
                value=inputs.risk_free,
                convention="annual",
                source=inputs.risk_free_source or "",
                as_of=inputs.risk_free_date,
            )
            if inputs.risk_free is not None
            else None
        )
        if rate is not None:
            continuous_rate(rate)  # rejects an impossible rate before the report does
        return build_hedge_report(
            snap,
            returns,
            as_of,
            spot=spot,
            config=config.hedging,
            params=hedge_params(as_of),
            weights=weights or None,
            chains=inputs.chains,
            scenarios=scenarios_from_report(scenario_report) if scenario_report else (),
            risk_free=rate,
            dividends=inputs.actions,
            dollar_volume=adv,
            holdings=inputs.holdings,
            risk=risk_report,
            prior=prior,
            tax_profile=config.tax.profile,
            lang=lang,
        )

    hedge_report: HedgeReport | None = sec.run("hedging", hedging)

    # -- theses (rules check of the quantitative conditions)
    def theses() -> ThesesFacts:
        items: list[ThesisItem] = []
        held_set = set(held)
        for thesis in active:
            splits = [
                e
                for e in ctx.events_window
                if e.type is EventType.SPLIT
                and e.applies_to({thesis.symbol.upper()})
                and thesis.updated_at.date() <= e.date <= as_of
            ]
            check: ThesisCheck = check_thesis(
                thesis,
                snap,
                _price_loader(inputs),
                as_of,
                check_id=thesis_check_id(run_id, thesis.id),
                checked_at=generated_at,
                run_id=run_id,
                weights=weights or None,
                default_benchmark=benchmark,
                events=splits,
                lang=lang,
            )
            items.append(
                ThesisItem(
                    thesis=thesis.model_dump(mode="json"),
                    check=check.model_dump(mode="json"),
                    held=thesis.symbol.upper() in held_set,
                )
            )
        return ThesesFacts(items=items, without_thesis=positions_without_thesis(snap, active))

    theses_facts: ThesesFacts | None = sec.run("theses", theses)

    # -- housekeeping
    def housekeeping() -> HousekeepingReport:
        clusters = (
            [
                ClusterInput(
                    name=_cluster_name(c.id, lang),
                    members=c.members,
                    mean_correlation=c.mean_correlation,
                )
                for c in risk_report.clusters
            ]
            if risk_report is not None
            else None
        )
        account = account_profile(snap, config)
        if snap.summary.maintenance_margin is None and snap.summary.excess_liquidity is None:
            sec.note(_t("note.no_margin_data", lang))
        if account.capability is None or account.is_ira is None:
            sec.note(_t("note.account_unknown", lang))
        closes: dict[str, dict[date, float]] = {}
        close_frame = inputs.close_frame(held)
        for sym in close_frame.columns:
            s = close_frame[sym].dropna()
            s = s[s.index >= pd.Timestamp(as_of - timedelta(days=800))]
            closes[sym] = {ts.date(): float(v) for ts, v in s.items() if math.isfinite(v)}
        actions = [a for acts in inputs.actions.values() for a in acts]
        context = ReviewContext(
            snapshot=snap,
            as_of=as_of,
            language=lang,
            tax=config.tax,
            review=config.review,
            trades=_neutral_trades(ctx.trades),
            cash_transactions=_neutral_cash(ctx.cash_transactions),
            security_info=dict(inputs.info),
            corporate_actions=actions,
            events=list(ctx.events_window),
            option_quotes=dict(inputs.option_quotes),
            closes=closes,
            extras=HousekeepingExtras(
                account=account,
                position_exposures=(
                    {p.key: p.exposure_base for p in exposure_report.positions}
                    if exposure_report is not None
                    else None
                ),
                clusters=clusters,
                theses=active,
                thesis_last_reviewed=dict(ctx.thesis_last_reviewed),
                cash_like_symbols=cash_like,
                previous_snapshot=neutral_snapshot(ctx.previous) if ctx.previous else None,
            ),
        )
        return run_all(context)

    housekeeping_report: HousekeepingReport | None = sec.run("housekeeping", housekeeping)

    # -- events
    def events() -> EventsFacts:
        if ctx.event_sources is None:
            sec.note(_t("note.events_sources_unknown", lang))
        return EventsFacts(
            upcoming=[e.model_dump(mode="json") for e in ctx.events_upcoming],
            recent=[e.model_dump(mode="json") for e in ctx.events_recent],
            next_dates=[e.model_dump(mode="json") for e in ctx.events_next],
            sources=list(ctx.event_sources or []),
        )

    events_facts: EventsFacts | None = sec.run("events", events)

    # -- scorecard
    def scorecard() -> tuple[dict[str, Any], str]:
        card = build_scorecard(ctx.findings_history, ctx.outcomes_history)
        return card.model_dump(mode="json"), calibration_note(card, lang)

    card = sec.run("scorecard", scorecard)

    facts = ReviewFacts(
        run_id=run_id,
        kind=kind,
        as_of=as_of,
        generated_at=generated_at,
        language=lang,
        portfolio=portfolio,
        exposure=_dump(exposure_report),
        risk=_dump(risk_report),
        factors=_dump(factor_report),
        scenarios=_dump(scenario_report),
        hedging=_dump(hedge_report),
        housekeeping=_dump(housekeeping_report),
        events=events_facts or EventsFacts(),
        theses=theses_facts or ThesesFacts(),
        scorecard=card[0] if card else None,
        calibration_note=card[1] if card else None,
        section_errors=dict(sec.errors),
        data_notes=list(sec.notes),
    )
    scrub: list[tuple[str, str]] = []
    accounts = {
        real.account_id,
        *ctx.known_accounts,
        *(t.account_id for t in ctx.trades),
        *(x.account_id for x in ctx.cash_transactions),
    }
    if ctx.previous is not None:
        accounts.add(ctx.previous.account_id)
    # Longest first, so an account id that contains another is replaced whole.
    for acct in sorted(accounts, key=lambda a: (-len(a), a)):
        if acct and _looks_like_account_number(acct):
            scrub.append((acct, NEUTRAL_ACCOUNT_ID))
    return ReviewFacts.model_validate(clean_json(facts.model_dump(mode="json"), scrub))


def account_profile(snapshot: PortfolioSnapshot, config: Config) -> AccountProfile:
    """The account type for the housekeeping checks. Each field comes from the
    broker data (``snapshot.account``) first, then from ``config.account``,
    which only fills in what the broker leaves unknown. The IRA question also
    reads the tax profile: the broker, the account setting or the "us_ira"
    tax profile saying IRA is enough."""
    traits = snapshot.account
    setting = config.account
    capability = traits.capability if traits is not None else None
    if capability is None and setting.capability != "unknown":
        capability = setting.capability
    is_ira = traits.is_ira if traits is not None else None
    if is_ira is None and setting.is_ira != "unknown":
        is_ira = setting.is_ira == "yes"
    if config.tax.profile == "us_ira":
        is_ira = True
    return AccountProfile(
        capability=capability,
        is_ira=is_ira,
        ib_entity=traits.ib_entity if traits is not None else None,
        customer_type=traits.customer_type if traits is not None else None,
    )


def thesis_check_id(run_id: str, thesis_id: str) -> str:
    """Deterministic id of this run's rules check of one thesis."""
    return hashlib.sha1(f"{run_id}|thesis|{thesis_id}".encode()).hexdigest()[:16]


def _cluster_name(cluster_id: int, lang: str) -> str:
    return tr({"en": "Cluster {n}", "zh": "相关组 {n}"}, lang, n=cluster_id)


def _price_loader(inputs: MarketInputs) -> Callable[[str, date, date], pd.DataFrame]:
    """``thesis.checks.PriceLoader`` over the run's loaded series."""

    def load(symbol: str, start: date, end: date) -> pd.DataFrame:
        ps = inputs.series.get(symbol.upper())
        if ps is None or ps.frame.empty:
            return pd.DataFrame(
                {"close": [], "adj_close": []},
                index=pd.DatetimeIndex([], name="date"),
                dtype="float64",
            )
        f = ps.frame
        return f[(f.index >= pd.Timestamp(start)) & (f.index <= pd.Timestamp(end))]

    return load


def _price_notes(sec: _Sections, inputs: MarketInputs, held: list[str], benchmark: str) -> None:
    wanted = [*held, benchmark]
    missing = [s for s in wanted if s not in inputs.series or inputs.series[s].frame.empty]
    stale = [
        s
        for s in wanted
        if s in inputs.series
        and not inputs.series[s].frame.empty
        and inputs.series[s].provenance.has(Flag.STALE)
    ]
    if missing:
        sec.note(_t("note.missing_prices", sec.lang, symbols=_join(set(missing))))
    if stale:
        sec.note(_t("note.stale_prices", sec.lang, symbols=_join(set(stale))))


HEDGE_FINDING_PREFIX = "hedge:"  # analytics.hedging.hedge_findings: dedupe key "hedge:<target id>"
_NEW_YORK = ZoneInfo("America/New_York")


def hedge_last_shown(findings_history: Iterable[Any]) -> dict[str, date]:
    """Target id -> the date its hedge suggestion was last shown, from the
    stored hedge findings (one per active suggestion and run). The date is the
    claim's start date (the run's as-of date), else the finding's creation day."""
    out: dict[str, date] = {}
    for f in findings_history:
        key = getattr(f, "dedupe_key", None) or ""
        if not key.startswith(HEDGE_FINDING_PREFIX):
            continue
        spec = getattr(f, "verification", None)
        day = spec.start_date if spec is not None else f.created_at.astimezone(_NEW_YORK).date()
        target = key[len(HEDGE_FINDING_PREFIX) :]
        if target not in out or day > out[target]:
            out[target] = day
    return out


def _prior_hedge(
    data: Mapping[str, Any] | None, findings_history: Iterable[Any] = ()
) -> tuple[dict[str, PriorHedgeState], bool]:
    """Hysteresis and cool-down state from the previous run's hedge report and
    the stored hedge findings.

    ``issued_on`` is the last day the suggestion was actually shown. A
    suggestion held back by the cool-down carries its own run's date in
    ``created_asof``; counting that as "shown" would restart the cool-down on
    every run, so only active suggestions and stored findings count."""
    shown = hedge_last_shown(findings_history)
    if not data:
        report = None
        ok = True
    else:
        try:
            report = HedgeReport.model_validate(data)
            ok = True
        except ValueError:
            report, ok = None, False
    if report is not None:
        for sug in report.suggestions:
            if sug.status == "active":
                day = shown.get(sug.target.id)
                shown[sug.target.id] = max(day, sug.created_asof) if day else sug.created_asof
    state: dict[str, PriorHedgeState] = {}
    for a in report.targets if report is not None else []:
        state[a.target.id] = PriorHedgeState(
            target_id=a.target.id,
            active=a.qualified,
            issued_on=shown.get(a.target.id),
            severity=a.severity,
        )
    for target_id, day in shown.items():
        state.setdefault(
            target_id, PriorHedgeState(target_id=target_id, active=False, issued_on=day)
        )
    return state, ok


NEXT_DATE_TYPES: tuple[EventType, ...] = (EventType.EARNINGS, EventType.DISTRIBUTION)


def next_event_dates(events: Iterable[Event], symbols: Iterable[str], today: date) -> list[Event]:
    """For every symbol, its next earnings event and its next distribution
    (ex-dividend date) dated ``today`` or later that has not occurred, soonest
    first. An event shared by several symbols (share classes) appears once."""
    rows = [
        e
        for e in events
        if e.type in NEXT_DATE_TYPES
        and e.date >= today
        and e.date_status is not DateStatus.OCCURRED
    ]
    rows.sort(key=lambda e: (e.date, e.id))
    picked: dict[str, Event] = {}
    for sym in sorted({s.upper() for s in symbols}):
        for kind in NEXT_DATE_TYPES:
            hit = next((e for e in rows if e.type is kind and e.applies_to({sym})), None)
            if hit is not None:
                picked[hit.id] = hit
    return sorted(picked.values(), key=lambda e: (e.date, e.id))


def _dump(model: Model | None) -> dict[str, Any] | None:
    return model.model_dump(mode="json") if model is not None else None


__all__ = [
    "NEUTRAL_ACCOUNT_ID",
    "SECTIONS",
    "FactsContext",
    "FactsParams",
    "MarketInputs",
    "PricePlan",
    "SectionUnavailable",
    "account_label",
    "build_facts",
    "clean_json",
    "gather_market_inputs",
    "hedge_last_shown",
    "hedge_params",
    "held_market_symbols",
    "load_classification",
    "load_prices",
    "look_through_meaningless",
    "neutral_snapshot",
    "next_event_dates",
    "portfolio_facts",
    "position_changes",
    "price_plan",
    "scenario_proxies",
    "thesis_check_id",
    "thesis_price_needs",
]
