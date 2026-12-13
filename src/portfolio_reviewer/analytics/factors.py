"""Factor betas on tradable ETF proxies.

Method (research ``analytics-method.md`` sections 0, 2.2, 3, 7, 8):

* **Factor set.** Five core factors, each a liquid ETF (raw daily total
  returns): US equity market ``SPY``, rates ``IEF``, US dollar index ``UUP``
  (DXY, EUR-heavy; not the broad trade-weighted dollar), gold ``GLD`` and oil
  futures ``USO`` (front-month futures, which can drift far from spot oil). On
  top of these, each position gets **one** sector or industry ETF (``SOXX`` for
  semiconductors, the SPDR sector funds otherwise) chosen by
  :func:`assign_factor_target`. Broad index funds get no sector factor. Credit
  and style ETFs are left out on purpose (collinear with the market).
* **Regression.** Per position, plain OLS with an intercept over the last
  ``window`` (504) daily returns up to ``as_of``, on the rows where the
  position and every factor in its design have a return. At least
  ``min_obs`` (126) rows; ``min_obs_low`` (60) to 125 rows give a regression
  flagged ``low_confidence``; fewer rows map the position onto a proxy ETF with
  beta 1 and no residual (its sector ETF, the market for other equities, GLD /
  USO for gold / oil funds), and without a proxy it is not evaluated.
* **Standard errors.** Newey-West (Bartlett kernel), lag
  ``floor(4 (T/100)^(2/9))`` computed from the number of rows (5 for 504), with
  the small-sample factor ``n / (n - k)``. Equal to statsmodels
  ``HAC(maxlags=L, use_correction=True)``.
* **Reported per position:** betas with t-statistics (``significant`` when
  ``|t| >= 2``), R-squared, adjusted R-squared, residual volatility (``sqrt(SSE
  / (n - k))``, annualized with sqrt(252)), rows and window dates. The intercept
  ("alpha") is estimated but **never reported**: it is noise and invites
  "this stock generates alpha" claims.
* **Positions that are factors** (``SPY``, ``GLD``, ``SOXX`` ...) get beta 1 on
  themselves and no residual; cash-like positions get no betas at all (zero
  sensitivity to every factor).
* **Collinearity.** The variance inflation factor of every design column is
  reported. A factor that the caller added beyond the default set is dropped
  when its VIF exceeds ``max_vif`` (5); for the default set a high VIF is only
  noted (the market and sector betas are then hard to separate, their sum is
  reliable).
* **Portfolio exposures.** ``sum_i w_i * beta_ik`` per factor, with ``w_i`` the
  signed exposure / net liquidation per market symbol (options delta-mapped by
  the caller). These are multivariate (partial) betas: the SPY exposure here is
  not the one-factor beta to SPY of ``analytics.risk``.
* **Factor covariance for conditional scenarios** (:func:`estimate_factor_covariance`):
  a long window on purpose (2520 daily rows, at least 750), 1/T sample
  covariance of the factors with a complete history (listwise rows, as in
  ``analytics.returns``); a factor with a shorter history (e.g. ``XLC`` from
  2018) is added through its regression on those factors, which keeps the
  matrix positive semi-definite.

Betas are unstable over time; every number carries its window, and scenario
results built on them assume today's betas hold.

Everything here is pure: no store, no network, no clock.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import Field

from ..i18n import Text, fmt_num, fmt_pct, tr
from ..marketdata.base import SecurityInfo
from ..models import Model
from .exposure import DEFAULT_CASH_LIKE_SYMBOLS
from .returns import (
    DAILY_PERIODS_PER_YEAR,
    ReturnsParams,
    date_index,
    select_window,
    to_base_currency,
)
from .risk import ZERO_STD, RiskNote, sample_covariance

FactorKind = Literal["core", "sector", "extra"]
TargetRule = Literal[
    "cash_like",
    "is_factor",
    "override",
    "curated_fund",
    "industry",
    "sector",
    "fund_category",
    "broad_fund",
    "not_equity",
    "unclassified",
]
FactorMethod = Literal["regression", "is_factor", "cash_like", "proxy", "not_evaluated"]
NotEvaluatedReason = Literal[
    "no_history",
    "short_history",
    "proxy_unavailable",
    "market_factor_unavailable",
    "regression_failed",
]
CovarianceMethod = Literal["sample", "regression"]

MARKET = "SPY"
RATES = "IEF"
USD = "UUP"
GOLD = "GLD"
OIL = "USO"
SEMIS = "SOXX"


# ---------------------------------------------------------------------------
# The factor set as data


class FactorDef(Model):
    """One factor. ``proxy`` is the ETF whose daily total return is the factor;
    everything (betas, shocks, covariance) is keyed by it."""

    key: str  # short name, e.g. "MKT"
    proxy: str
    kind: FactorKind = "core"
    label: Text


CORE_FACTORS: tuple[FactorDef, ...] = (
    FactorDef(
        key="MKT",
        proxy=MARKET,
        label={"en": "US stock market (SPY)", "zh": "美国股市（SPY）"},
    ),
    FactorDef(
        key="RATES",
        proxy=RATES,
        label={
            "en": "Interest rates (IEF, 7-10 year Treasuries)",
            "zh": "利率（IEF，7-10 年期美国国债）",
        },
    ),
    FactorDef(
        key="USD",
        proxy=USD,
        label={
            "en": "US dollar index, DXY (UUP)",
            "zh": "美元指数 DXY（UUP）",
        },
    ),
    FactorDef(key="GOLD", proxy=GOLD, label={"en": "Gold (GLD)", "zh": "黄金（GLD）"}),
    FactorDef(
        key="OIL",
        proxy=OIL,
        label={"en": "Oil futures (USO)", "zh": "原油期货（USO）"},
    ),
)

# Sector and industry ETFs a position can be mapped to, with their labels.
SECTOR_FACTORS: tuple[FactorDef, ...] = (
    FactorDef(
        key="SEMIS",
        proxy=SEMIS,
        kind="sector",
        label={"en": "Semiconductors (SOXX)", "zh": "半导体（SOXX）"},
    ),
    FactorDef(
        key="TECH",
        proxy="XLK",
        kind="sector",
        label={"en": "Information technology (XLK)", "zh": "信息技术（XLK）"},
    ),
    FactorDef(
        key="FINANCIALS",
        proxy="XLF",
        kind="sector",
        label={"en": "Financials (XLF)", "zh": "金融（XLF）"},
    ),
    FactorDef(
        key="ENERGY", proxy="XLE", kind="sector", label={"en": "Energy (XLE)", "zh": "能源（XLE）"}
    ),
    FactorDef(
        key="HEALTH",
        proxy="XLV",
        kind="sector",
        label={"en": "Health care (XLV)", "zh": "医疗保健（XLV）"},
    ),
    FactorDef(
        key="INDUSTRIALS",
        proxy="XLI",
        kind="sector",
        label={"en": "Industrials (XLI)", "zh": "工业（XLI）"},
    ),
    FactorDef(
        key="DISCRETIONARY",
        proxy="XLY",
        kind="sector",
        label={"en": "Consumer discretionary (XLY)", "zh": "非必需消费品（XLY）"},
    ),
    FactorDef(
        key="STAPLES",
        proxy="XLP",
        kind="sector",
        label={"en": "Consumer staples (XLP)", "zh": "必需消费品（XLP）"},
    ),
    FactorDef(
        key="UTILITIES",
        proxy="XLU",
        kind="sector",
        label={"en": "Utilities (XLU)", "zh": "公用事业（XLU）"},
    ),
    FactorDef(
        key="MATERIALS",
        proxy="XLB",
        kind="sector",
        label={"en": "Materials (XLB)", "zh": "原材料（XLB）"},
    ),
    FactorDef(
        key="REAL_ESTATE",
        proxy="XLRE",
        kind="sector",
        label={"en": "Real estate (XLRE)", "zh": "房地产（XLRE）"},
    ),
    FactorDef(
        key="COMMUNICATION",
        proxy="XLC",
        kind="sector",
        label={"en": "Communication services (XLC)", "zh": "通信服务（XLC）"},
    ),
)

DEFAULT_FACTOR_PROXIES: frozenset[str] = frozenset(f.proxy for f in CORE_FACTORS + SECTOR_FACTORS)
_FACTOR_LABELS: dict[str, Text] = {f.proxy: f.label for f in CORE_FACTORS + SECTOR_FACTORS}

# Mapping rule, in order (see :func:`assign_factor_target`). Keys are matched
# case-insensitively. Both Yahoo's and GICS wording are listed.
INDUSTRY_ETFS: dict[str, str] = {
    "semiconductors": SEMIS,
    "semiconductor equipment & materials": SEMIS,
    "semiconductors & semiconductor equipment": SEMIS,
    "semiconductor equipment": SEMIS,
    # SEC SIC 3674 description (SEC classification carries it as the industry).
    "semiconductors & related devices": SEMIS,
}
SECTOR_ETFS: dict[str, str] = {
    "technology": "XLK",
    "information technology": "XLK",
    "financial services": "XLF",
    "financials": "XLF",
    "financial": "XLF",
    "energy": "XLE",
    "healthcare": "XLV",
    "health care": "XLV",
    "industrials": "XLI",
    "consumer cyclical": "XLY",
    "consumer discretionary": "XLY",
    "consumer defensive": "XLP",
    "consumer staples": "XLP",
    "utilities": "XLU",
    "basic materials": "XLB",
    "materials": "XLB",
    "real estate": "XLRE",
    "communication services": "XLC",
}
# Morningstar-style fund categories of single-sector equity funds.
FUND_CATEGORY_ETFS: dict[str, str] = {
    "technology": "XLK",
    "financial": "XLF",
    "equity energy": "XLE",
    "health": "XLV",
    "industrials": "XLI",
    "consumer cyclical": "XLY",
    "consumer defensive": "XLP",
    "utilities": "XLU",
    "real estate": "XLRE",
    "communications": "XLC",
}
# Funds whose category is too coarse for what they hold.
CURATED_FUND_ETFS: dict[str, str] = {
    "SMH": SEMIS,
    "SOXQ": SEMIS,
    "PSI": SEMIS,
    "XSD": SEMIS,
    "FTXL": SEMIS,
}
# Stand-in for a non-equity fund with too little history of its own.
COMMODITY_PROXIES: dict[str, str] = {"commodity:gold": GOLD, "commodity:oil": OIL}


def factor_label(proxy: str, lang: str = "en") -> str:
    """Display label of a factor proxy (the ticker itself when unknown)."""
    text = _FACTOR_LABELS.get(proxy.upper())
    return tr(text, lang) if text else proxy.upper()


class FactorTarget(Model):
    """How one position is modelled: its sector factor (``None`` = core
    factors only), the ETF that stands in for it when its own history is too
    short, and the rule that decided it."""

    symbol: str
    sector_etf: str | None = None
    short_history_proxy: str | None = None
    cash_like: bool = False
    rule: TargetRule


def _equity_like(info: SecurityInfo | None) -> bool:
    if info is None:
        return False
    ac = (info.asset_class or "").lower()
    if ac in ("equity", "real_estate"):
        return True
    return not ac and (info.quote_type or "").upper() == "EQUITY"


def assign_factor_target(
    symbol: str,
    info: SecurityInfo | None,
    *,
    overrides: Mapping[str, str | None] | None = None,
    cash_like_symbols: Iterable[str] = DEFAULT_CASH_LIKE_SYMBOLS,
) -> FactorTarget:
    """Choose the sector / industry factor for one market symbol.

    Rule, first match wins:

    1. cash-like (curated T-bill list or asset class ``treasury_bills`` /
       ``cash``): no factors at all;
    2. the symbol is itself a factor proxy: beta 1 on itself;
    3. the user's override (``None`` = no sector factor);
    4. a curated fund table (``SMH`` -> ``SOXX``);
    5. equity: industry table (semiconductors -> ``SOXX``), then sector table
       (``Technology`` -> ``XLK``), then fund category (``Technology`` ->
       ``XLK``); any other equity fund is a broad fund without a sector factor;
       an equity with no sector is ``unclassified`` (core factors only);
    6. anything else (bonds, commodities, crypto, multi-asset): core factors only.

    The short-history proxy is the sector ETF, else ``SPY`` for equities,
    ``GLD`` / ``USO`` for gold / oil funds, else none.
    """
    sym = symbol.upper()
    cash_set = {s.upper() for s in cash_like_symbols}
    ac = (info.asset_class or "").lower() if info else ""
    if sym in cash_set or ac in ("treasury_bills", "cash"):
        return FactorTarget(symbol=sym, cash_like=True, rule="cash_like")
    if sym in DEFAULT_FACTOR_PROXIES:
        return FactorTarget(symbol=sym, short_history_proxy=sym, rule="is_factor")
    equity = _equity_like(info)
    default_proxy = MARKET if equity else COMMODITY_PROXIES.get(ac)

    def target(etf: str | None, rule: TargetRule) -> FactorTarget:
        etf = etf.upper() if etf else None
        return FactorTarget(
            symbol=sym,
            sector_etf=etf,
            short_history_proxy=etf or default_proxy,
            rule=rule,
        )

    over = {str(k).upper(): v for k, v in (overrides or {}).items()}
    if sym in over:
        return target(over[sym], "override")
    if sym in CURATED_FUND_ETFS:
        return target(CURATED_FUND_ETFS[sym], "curated_fund")
    if not equity:
        return target(None, "not_equity")
    assert info is not None
    industry = (info.industry or "").strip().lower()
    sector = (info.sector or "").strip().lower()
    category = (info.fund_category or "").strip().lower()
    if industry in INDUSTRY_ETFS:
        return target(INDUSTRY_ETFS[industry], "industry")
    if sector in SECTOR_ETFS:
        return target(SECTOR_ETFS[sector], "sector")
    if info.is_fund:
        if category in FUND_CATEGORY_ETFS:
            return target(FUND_CATEGORY_ETFS[category], "fund_category")
        return target(None, "broad_fund")
    return target(None, "unclassified")


# ---------------------------------------------------------------------------
# OLS with Newey-West standard errors


def newey_west_lags(n: int) -> int:
    """Rule-of-thumb lag ``floor(4 (n/100)^(2/9))``: 4 for 252, 5 for 504, 6 for 756."""
    if n <= 0:
        return 0
    return int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))


@dataclass(frozen=True)
class OLSFit:
    """OLS with an intercept. ``intercept`` is kept for checks; it never goes
    into a report. ``t_stats`` entries are ``None`` for an exact fit (no
    residual), where a t-statistic is meaningless."""

    coefficients: np.ndarray  # slopes, one per column of X
    standard_errors: np.ndarray
    t_stats: list[float | None]
    intercept: float
    intercept_standard_error: float
    r_squared: float | None  # None when y does not vary
    adj_r_squared: float | None
    residual_std: float  # sqrt(SSE / (n - k)), per period
    observations: int
    lags: int
    exact_fit: bool


def ols_newey_west(y: np.ndarray, x: np.ndarray, lags: int | None = None) -> OLSFit:
    """Regress ``y`` (n) on ``x`` (n x p) with an intercept.

    Newey-West covariance with Bartlett weights ``1 - l/(L+1)`` and the
    small-sample factor ``n/(n-k)`` (k = p + 1); ``lags=None`` uses
    :func:`newey_west_lags`. Requires ``n > k`` and a full-rank design.
    """
    yv = np.asarray(y, dtype="float64").ravel()
    xv = np.asarray(x, dtype="float64")
    if xv.ndim == 1:
        xv = xv[:, None]
    n, p = xv.shape
    k = p + 1
    if yv.shape[0] != n:
        raise ValueError("y and x must have the same number of rows")
    if n <= k:
        raise ValueError(f"need more than {k} observations, got {n}")
    if not (np.isfinite(yv).all() and np.isfinite(xv).all()):
        raise ValueError("y and x must be finite")
    design = np.column_stack([np.ones(n), xv])
    if np.linalg.matrix_rank(design) < k:
        raise ValueError("design matrix is rank deficient")
    lag = newey_west_lags(n) if lags is None else int(lags)
    if lag < 0:
        raise ValueError("lags must be >= 0")
    xtx_inv = np.linalg.inv(design.T @ design)
    coef = xtx_inv @ design.T @ yv
    resid = yv - design @ coef
    sse = float(resid @ resid)
    yc = yv - yv.mean()
    sst = float(yc @ yc)

    u = design * resid[:, None]
    meat = u.T @ u
    for lg in range(1, min(lag, n - 1) + 1):
        weight = 1.0 - lg / (lag + 1.0)
        gamma = u[lg:].T @ u[:-lg]
        meat += weight * (gamma + gamma.T)
    cov = xtx_inv @ meat @ xtx_inv * (n / (n - k))
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))

    resid_std = math.sqrt(sse / (n - k))
    y_std = math.sqrt(sst / n)
    # No residual left (up to rounding): t-statistics would be division by ~0.
    exact = resid_std <= max(ZERO_STD, 1e-9 * y_std)
    t_stats: list[float | None] = []
    for b, s in zip(coef[1:], se[1:], strict=True):
        t_stats.append(None if exact or s <= 0 else float(b / s))
    if y_std <= ZERO_STD:
        r2: float | None = None
        adj: float | None = None
    else:
        r2 = 1.0 - sse / sst
        adj = 1.0 - (1.0 - r2) * (n - 1) / (n - k)
    return OLSFit(
        coefficients=coef[1:].copy(),
        standard_errors=se[1:].copy(),
        t_stats=t_stats,
        intercept=float(coef[0]),
        intercept_standard_error=float(se[0]),
        r_squared=r2,
        adj_r_squared=adj,
        residual_std=resid_std,
        observations=n,
        lags=lag,
        exact_fit=exact,
    )


def variance_inflation(x: np.ndarray) -> np.ndarray:
    """VIF of every column: the diagonal of the inverse correlation matrix.
    A single column has VIF 1; perfectly collinear columns give infinity."""
    xv = np.asarray(x, dtype="float64")
    if xv.ndim != 2:
        raise ValueError("x must be two-dimensional")
    p = xv.shape[1]
    if p == 1:
        return np.ones(1)
    corr = np.corrcoef(xv, rowvar=False)
    try:
        inv = np.linalg.inv(corr)
    except np.linalg.LinAlgError:
        return np.full(p, math.inf)
    vif = np.diag(inv).copy()
    vif[~np.isfinite(vif) | (vif < 0)] = math.inf
    return vif


# ---------------------------------------------------------------------------
# Messages


MESSAGES: dict[str, Text] = {
    "fx_converted": {
        "en": "{symbols}: priced in {currencies}; returns converted to {base} with daily "
        "exchange rates before the regressions.",
        "zh": "{symbols}：以 {currencies} 计价；回归前已按每日汇率将收益率换算为 {base}。",
    },
    "foreign_currency": {
        "en": "{symbols}: priced in {currencies} and no exchange-rate history was available; "
        "the betas are measured on returns in that currency, not in {base}, so currency moves "
        "(the dollar factor included) are not reflected.",
        "zh": "{symbols}：以 {currencies} 计价，且没有汇率历史；beta 按该货币的收益率估计，"
        "未换算为 {base}，因此没有反映汇率变动（包括美元因子）。",
    },
    "factor_unavailable": {
        "en": "The factor {factor} has only {obs} returns in the window (at least {min_obs} "
        "are needed); it is left out of every regression.",
        "zh": "因子 {factor} 在窗口内只有 {obs} 个收益率（至少需要 {min_obs} 个），"
        "所有回归都不使用它。",
    },
    "market_unavailable": {
        "en": "The market factor {factor} has too little history in the window; no factor "
        "regression was run.",
        "zh": "市场因子 {factor} 在窗口内历史不足，因此没有进行因子回归。",
    },
    "low_confidence": {
        "en": "{symbol} has only {obs} usable returns (fewer than {min_obs}); its betas are "
        "estimated but less reliable.",
        "zh": "{symbol} 只有 {obs} 个可用收益率（少于 {min_obs} 个）；其 beta 已估算，"
        "但可靠性较低。",
    },
    "proxy": {
        "en": "{symbol} has only {obs} usable returns; {proxy} stands in for it "
        "(beta 1, no risk of its own).",
        "zh": "{symbol} 只有 {obs} 个可用收益率；用 {proxy} 代替它"
        "（beta 取 1，不计自身特有风险）。",
    },
    "not_evaluated.no_history": {
        "en": "{symbol} has no usable returns in the window and no stand-in ETF; it has no "
        "factor betas.",
        "zh": "{symbol} 在窗口内没有可用收益率，也没有可代替的 ETF；没有因子 beta。",
    },
    "not_evaluated.short_history": {
        "en": "{symbol} has only {obs} usable returns (at least {min_low} are needed) and no "
        "stand-in ETF; it has no factor betas.",
        "zh": "{symbol} 只有 {obs} 个可用收益率（至少需要 {min_low} 个），也没有可代替的 ETF；"
        "没有因子 beta。",
    },
    "not_evaluated.proxy_unavailable": {
        "en": "{symbol} has only {obs} usable returns and its stand-in {proxy} has too "
        "little history; it has no factor betas.",
        "zh": "{symbol} 只有 {obs} 个可用收益率，代替它的 {proxy} 历史也不足；没有因子 beta。",
    },
    "not_evaluated.market_factor_unavailable": {
        "en": "{symbol} could not be regressed because the market factor has too little "
        "history; it has no factor betas.",
        "zh": "市场因子历史不足，{symbol} 无法回归，没有因子 beta。",
    },
    "not_evaluated.regression_failed": {
        "en": "{symbol} has {obs} usable returns, but no regression was possible on them (the "
        "market factor does not vary or the factors duplicate each other) and there is no "
        "stand-in ETF; it has no factor betas.",
        "zh": "{symbol} 有 {obs} 个可用收益率，但无法据此回归"
        "（市场因子没有变化，或因子之间完全重合），也没有可代替的 ETF；没有因子 beta。",
    },
    "sector_dropped": {
        "en": "The sector factor {sector} of {symbol} has too little history over the "
        "position's own dates; {symbol} is regressed on the core factors only.",
        "zh": "{symbol} 的行业因子 {sector} 在该持仓的日期范围内历史不足；"
        "{symbol} 只对核心因子回归。",
    },
    "factor_collinear": {
        "en": "{factor} duplicates other factors for {symbol} and is left out of its regression.",
        "zh": "对 {symbol} 而言，{factor} 与其他因子完全重合，回归中不使用它。",
    },
    "extra_factor_vif": {
        "en": "The added factor {factor} has a variance inflation factor of {vif} for "
        "{symbol} (limit {limit}); it is left out of that regression.",
        "zh": "新增因子 {factor} 在 {symbol} 的回归中方差膨胀因子为 {vif}（上限 {limit}），"
        "该回归不使用它。",
    },
    "high_vif": {
        "en": "For {symbol}, {factor} overlaps strongly with other factors (variance "
        "inflation {vif}); the individual betas are hard to separate, their sum is more "
        "reliable.",
        "zh": "在 {symbol} 的回归中，{factor} 与其他因子高度重叠（方差膨胀因子 {vif}）；"
        "单个 beta 难以区分，它们的合计更可靠。",
    },
    "stale_factors": {
        "en": "The latest factor return is from {last}, {days} days before {as_of}.",
        "zh": "最新的因子收益率日期是 {last}，比 {as_of} 早 {days} 天。",
    },
    "unstable_betas": {
        "en": "Betas change over time; these are estimated over {start} to {end} and "
        "describe that period.",
        "zh": "beta 会随时间变化；这些数值基于 {start} 至 {end} 的数据，只代表这一时期。",
    },
    "exposure_uncovered": {
        "en": "{symbols} ({weight} of net liquidation) have no factor betas and are not in "
        "the factor exposures.",
        "zh": "{symbols}（占净清算价值 {weight}）没有因子 beta，未计入因子敞口。",
    },
    "partial_betas": {
        "en": "These are multivariate betas: the market exposure here holds the other factors "
        "fixed and differs from the single-factor beta to SPY.",
        "zh": "这里是多因子 beta：市场敞口是在其他因子不变时的敏感度，"
        "与只对 SPY 计算的单因子 beta 不同。",
    },
    "cov_short_factor": {
        "en": "{factor} has only {obs} returns in the long window; its covariance comes from "
        "its regression on the other factors.",
        "zh": "{factor} 在长窗口内只有 {obs} 个收益率；它的协方差由它对其他因子的回归推出。",
    },
    "cov_factor_excluded": {
        "en": "{factor} has only {obs} returns in the long window (at least {min_obs} are "
        "needed); scenarios cannot condition on it.",
        "zh": "{factor} 在长窗口内只有 {obs} 个收益率（至少需要 {min_obs} 个）；"
        "情景分析无法以它为条件。",
    },
    "cov_unavailable": {
        "en": "No factor has {min_obs} complete returns in the long window; scenarios cannot "
        "be made consistent across factors.",
        "zh": "长窗口内没有任何因子拥有 {min_obs} 个完整收益率；情景分析无法在因子之间保持一致。",
    },
    "cov_short_sample": {
        "en": "Only {rows} complete days are in the factor covariance (fewer than {min_obs}).",
        "zh": "因子协方差只有 {rows} 个完整交易日（少于 {min_obs} 个）。",
    },
}


# ---------------------------------------------------------------------------
# Result models


class FactorParams(Model):
    """Parameters of :func:`estimate_factor_model`. Defaults follow the research."""

    window: int = Field(default=504, ge=10)  # daily returns ending at ``as_of`` (2 years)
    min_obs: int = Field(default=126, ge=10)  # full-confidence regression
    min_obs_low: int = Field(default=60, ge=10)  # below this: proxy mapping
    periods_per_year: int = DAILY_PERIODS_PER_YEAR
    nw_lags: int | None = Field(default=None, ge=0)  # None = floor(4 (T/100)^(2/9))
    significance_t: float = Field(default=2.0, gt=0)
    max_vif: float = Field(default=5.0, gt=1)
    max_staleness_days: int = Field(default=5, ge=0)
    # Core factors. Factors whose proxy is not in the default set count as added
    # by the user and are subject to the VIF limit.
    factors: list[FactorDef] = Field(default_factory=lambda: list(CORE_FACTORS))


class FactorInfo(Model):
    proxy: str
    key: str
    kind: FactorKind
    label: str
    observations: int  # returns in the window
    available: bool  # enough history to enter regressions


class FactorBeta(Model):
    factor: str  # proxy symbol
    beta: float
    t_stat: float | None  # None for identities and exact fits
    significant: bool  # |t| >= significance_t (identities count as significant)
    vif: float | None = None


class PositionFactorModel(Model):
    symbol: str
    method: FactorMethod
    reason: NotEvaluatedReason | None = None
    sector_etf: str | None = None
    proxy: str | None = None  # stand-in ETF for method "proxy"
    betas: list[FactorBeta] = Field(default_factory=list)
    r_squared: float | None = None
    adj_r_squared: float | None = None
    residual_volatility: float | None = None  # annualized
    residual_volatility_daily: float | None = None
    observations: int = 0  # rows used in the regression (own returns otherwise)
    window_start: date | None = None
    window_end: date | None = None
    nw_lags: int | None = None
    low_confidence: bool = False
    max_vif: float | None = None

    def beta_map(self) -> dict[str, float]:
        """Factor proxy -> beta; factors not listed have beta 0."""
        return {b.factor: b.beta for b in self.betas}

    @property
    def has_betas(self) -> bool:
        return self.method != "not_evaluated"


class FactorContribution(Model):
    symbol: str
    weight: float
    beta: float
    exposure: float  # weight * beta


class FactorExposure(Model):
    factor: str
    label: str
    exposure: float  # sum of weight * beta, fraction of net liquidation
    exposure_base: float | None  # in base currency when net liquidation is known
    contributors: list[FactorContribution]


class PortfolioFactorExposure(Model):
    exposures: list[FactorExposure]
    gross_weight: float  # sum |w| of all weights passed in
    covered_weight: float  # sum |w| of positions with betas
    not_covered: list[str]
    net_liquidation: float | None


class FactorModelReport(Model):
    as_of: date
    window_start: date | None
    window_end: date | None
    window: int
    min_obs: int
    periods_per_year: int
    factors: list[FactorInfo]
    positions: list[PositionFactorModel]
    portfolio: PortfolioFactorExposure | None = None
    notes: list[RiskNote]

    def position(self, symbol: str) -> PositionFactorModel | None:
        sym = symbol.upper()
        for p in self.positions:
            if p.symbol == sym:
                return p
        return None


# ---------------------------------------------------------------------------
# Helpers


def _prepare(frame: pd.DataFrame, what: str) -> pd.DataFrame:
    out = frame.copy()
    out.index = date_index(frame.index, what)
    out.columns = [str(c).upper() for c in out.columns]
    if out.columns.has_duplicates:
        raise ValueError(f"duplicate symbols in {what}")
    if out.index.has_duplicates:
        raise ValueError(f"duplicate dates in {what}")
    out = out.apply(pd.to_numeric, errors="coerce").astype("float64")
    return out.replace([np.inf, -np.inf], np.nan).sort_index()


def _clean(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return float(value)


class _Notes:
    """Collects ``RiskNote`` items rendered in one language."""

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
# estimate_factor_model


@dataclass
class _Context:
    params: FactorParams
    window: pd.DataFrame
    observations: pd.Series
    available: dict[str, bool]
    market: str
    extra: set[str]
    notes: _Notes

    def n_obs(self, sym: str) -> int:
        return int(self.observations[sym]) if sym in self.observations.index else 0


def estimate_factor_model(
    position_returns: pd.DataFrame,
    factor_returns: pd.DataFrame,
    as_of: date,
    params: FactorParams | None = None,
    *,
    targets: Mapping[str, FactorTarget] | None = None,
    weights: Mapping[str, float] | None = None,
    net_liquidation: float | None = None,
    currencies: Mapping[str, str] | None = None,
    base_currency: str = "USD",
    fx_rates: Mapping[str, pd.Series] | None = None,
    lang: str = "en",
) -> FactorModelReport:
    """Per-position factor betas and, with ``weights``, portfolio exposures.

    ``position_returns``: wide frame of daily simple returns per market symbol
    (gaps as ``NaN``), as from ``analytics.returns.simple_returns``.
    ``factor_returns``: the same for the factor proxies (core factors and every
    sector ETF named in ``targets``); where a symbol is in both, this frame
    wins. The market proxy's dates are the calendar. ``targets``: output of
    :func:`assign_factor_target` per market symbol; a symbol without a target
    is regressed on the core factors only and has no stand-in. Every symbol in
    ``position_returns`` or ``targets`` gets a result. ``weights``: signed
    exposure / net liquidation per market symbol (options delta-mapped);
    ``net_liquidation`` adds money amounts to the exposures. ``currencies``:
    the currency of each position's price series; a series not in
    ``base_currency`` is turned into base-currency returns with ``fx_rates``
    (:func:`analytics.returns.to_base_currency`) and noted, or, without rates,
    kept in its own currency and noted as such.
    """
    params = params or FactorParams()
    if params.min_obs_low > params.min_obs:
        raise ValueError("min_obs_low must not exceed min_obs")
    notes = _Notes(lang)
    core_defs = list(params.factors)
    core = [f.proxy.upper() for f in core_defs]
    if not core:
        raise ValueError("at least one factor is needed")
    if len(set(core)) != len(core):
        raise ValueError("duplicate factor proxies")
    market = MARKET if MARKET in core else core[0]
    target_map = {str(k).upper(): v for k, v in (targets or {}).items()}

    pos = _prepare(position_returns, "position_returns")
    if currencies:
        fx = to_base_currency(pos, currencies, base_currency, fx_rates)
        pos = fx.returns
        w_up = {str(k).upper(): float(v) for k, v in (weights or {}).items()}
        for code, found in (("fx_converted", fx.converted), ("foreign_currency", fx.unconverted)):
            if found:
                syms = sorted(found)
                share = sum(abs(w_up[x]) for x in syms if x in w_up) if w_up else None
                notes.add(
                    code,
                    syms,
                    share,
                    symbols=", ".join(syms),
                    currencies=", ".join(sorted(set(found.values()))),
                    base=base_currency.upper(),
                )
    fac = _prepare(factor_returns, "factor_returns")
    combined = pd.concat([fac, pos[[c for c in pos.columns if c not in fac.columns]]], axis=1)
    if market in combined.columns and combined[market].notna().any():
        calendar = combined.index[combined[market].notna()]
    else:
        calendar = combined.index[combined.notna().any(axis=1)]
    combined = combined.reindex(calendar)
    rp = ReturnsParams(
        window=params.window,
        min_obs=params.min_obs,
        periods_per_year=params.periods_per_year,
        max_staleness_days=params.max_staleness_days,
    )
    panel = select_window(combined, as_of, rp, calendar_symbol=market)
    win = panel.window_returns
    obs = win.notna().sum()

    # Sector factors in use: those named by a target, and sector ETFs held
    # directly (beta 1 on themselves), so ``factors`` lists every factor a
    # position has a beta on.
    sector_proxies = {f.proxy for f in SECTOR_FACTORS}
    used_sectors = sorted(
        {t.sector_etf for t in target_map.values() if t.sector_etf and t.sector_etf not in core}
        | {
            s
            for s in set(pos.columns) | set(target_map)
            if s in sector_proxies
            and s not in core
            and not (s in target_map and target_map[s].cash_like)
        }
    )
    factor_universe = set(core) | {f.proxy for f in SECTOR_FACTORS} | set(used_sectors)
    ctx = _Context(
        params=params,
        window=win,
        observations=obs,
        available={},
        market=market,
        extra={f for f in core if f not in DEFAULT_FACTOR_PROXIES},
        notes=notes,
    )
    ctx.available = {f: ctx.n_obs(f) >= params.min_obs for f in sorted(factor_universe)}

    # -- factor availability --------------------------------------------------
    infos: list[FactorInfo] = [
        FactorInfo(
            proxy=sym,
            key=f.key,
            kind="core" if sym in DEFAULT_FACTOR_PROXIES else "extra",
            label=tr(f.label, lang),
            observations=ctx.n_obs(sym),
            available=ctx.available[sym],
        )
        for f, sym in zip(core_defs, core, strict=True)
    ]
    sector_keys = {f.proxy: f.key for f in SECTOR_FACTORS}
    infos += [
        FactorInfo(
            proxy=sym,
            key=sector_keys.get(sym, sym),
            kind="sector",
            label=factor_label(sym, lang),
            observations=ctx.n_obs(sym),
            available=ctx.available[sym],
        )
        for sym in used_sectors
    ]
    for f in core:
        if not ctx.available[f]:
            notes.add(
                "factor_unavailable",
                [f],
                None,
                factor=f,
                obs=ctx.n_obs(f),
                min_obs=params.min_obs,
            )
    market_ok = ctx.available[market]
    if not market_ok:
        notes.add("market_unavailable", [market], None, factor=market)
    if panel.last_date is not None and (as_of - panel.last_date).days > params.max_staleness_days:
        notes.add(
            "stale_factors",
            [],
            None,
            last=panel.last_date.isoformat(),
            days=(as_of - panel.last_date).days,
            as_of=as_of.isoformat(),
        )
    core_avail = [f for f in core if ctx.available[f]]

    # -- per position ------------------------------------------------------------
    symbols = sorted(set(pos.columns) | set(target_map))
    results: list[PositionFactorModel] = []
    for sym in symbols:
        tgt = target_map.get(sym)
        own = ctx.n_obs(sym)
        if tgt is not None and tgt.cash_like:
            results.append(PositionFactorModel(symbol=sym, method="cash_like", observations=own))
        elif sym in factor_universe:
            results.append(
                PositionFactorModel(
                    symbol=sym,
                    method="is_factor",
                    betas=[FactorBeta(factor=sym, beta=1.0, t_stat=None, significant=True)],
                    residual_volatility=0.0,
                    residual_volatility_daily=0.0,
                    observations=own,
                )
            )
        elif not market_ok and own >= params.min_obs_low:
            results.append(
                PositionFactorModel(
                    symbol=sym,
                    method="not_evaluated",
                    reason="market_factor_unavailable",
                    observations=own,
                )
            )
            notes.add("not_evaluated.market_factor_unavailable", [sym], None, symbol=sym)
        elif own < params.min_obs_low:
            results.append(_fallback(sym, tgt, own, ctx))
        else:
            results.append(_regress_position(sym, tgt, core, core_avail, ctx))

    regressed = [r for r in results if r.method == "regression"]
    if regressed:
        notes.add(
            "unstable_betas",
            [],
            None,
            start=min(r.window_start for r in regressed if r.window_start).isoformat(),
            end=max(r.window_end for r in regressed if r.window_end).isoformat(),
        )

    report = FactorModelReport(
        as_of=as_of,
        window_start=panel.window_start,
        window_end=panel.window_end,
        window=params.window,
        min_obs=params.min_obs,
        periods_per_year=params.periods_per_year,
        factors=infos,
        positions=results,
        notes=notes.items,
    )
    if weights is not None:
        portfolio, extra_notes = _portfolio_exposure(report, weights, net_liquidation, lang)
        report = report.model_copy(
            update={"portfolio": portfolio, "notes": report.notes + extra_notes}
        )
    return report


def _fallback(
    sym: str,
    tgt: FactorTarget | None,
    rows: int,
    ctx: _Context,
    *,
    regression_failed: bool = False,
) -> PositionFactorModel:
    """Too little history for a regression (or, with ``regression_failed``,
    enough rows but no possible fit): the stand-in ETF with beta 1, or not
    evaluated."""
    stand_in = tgt.short_history_proxy if tgt else None
    if stand_in is not None and stand_in != sym:
        if ctx.available.get(stand_in, False):
            ctx.notes.add("proxy", [sym], None, symbol=sym, obs=rows, proxy=stand_in)
            return PositionFactorModel(
                symbol=sym,
                method="proxy",
                proxy=stand_in,
                sector_etf=tgt.sector_etf if tgt else None,
                betas=[FactorBeta(factor=stand_in, beta=1.0, t_stat=None, significant=True)],
                observations=rows,
            )
        ctx.notes.add(
            "not_evaluated.proxy_unavailable", [sym], None, symbol=sym, obs=rows, proxy=stand_in
        )
        return PositionFactorModel(
            symbol=sym,
            method="not_evaluated",
            reason="proxy_unavailable",
            proxy=stand_in,
            observations=rows,
        )
    reason: NotEvaluatedReason
    if regression_failed:
        reason = "regression_failed"
    else:
        reason = "no_history" if rows == 0 else "short_history"
    ctx.notes.add(
        f"not_evaluated.{reason}",
        [sym],
        None,
        symbol=sym,
        obs=rows,
        min_low=ctx.params.min_obs_low,
    )
    return PositionFactorModel(symbol=sym, method="not_evaluated", reason=reason, observations=rows)


def _regress_position(
    sym: str,
    tgt: FactorTarget | None,
    core: list[str],
    core_avail: list[str],
    ctx: _Context,
) -> PositionFactorModel:
    params, win = ctx.params, ctx.window
    sector = tgt.sector_etf if tgt else None
    if sector in core:
        sector = None
    design = list(core_avail)
    if sector is not None:
        rows_core = win[sym].notna() & win[design].notna().all(axis=1)
        keep = False
        if ctx.available.get(sector, False) and sector in win.columns:
            n_core = int(rows_core.sum())
            n_sec = int((rows_core & win[sector].notna()).sum())
            # Keep the sector unless it costs the regression its full confidence.
            keep = n_sec >= params.min_obs or n_sec == n_core
        if keep:
            design.append(sector)
        else:
            ctx.notes.add("sector_dropped", [sym], None, symbol=sym, sector=sector)
            sector = None
    fitted = _fit_position(sym, design, ctx)
    if fitted is None:
        usable = int((win[sym].notna() & win[design].notna().all(axis=1)).sum())
        return _fallback(sym, tgt, usable, ctx, regression_failed=usable >= params.min_obs_low)
    if fitted[0].observations < params.min_obs_low:
        return _fallback(sym, tgt, fitted[0].observations, ctx)
    fit, used, vifs, rows = fitted
    low = fit.observations < params.min_obs
    if low:
        ctx.notes.add(
            "low_confidence", [sym], None, symbol=sym, obs=fit.observations, min_obs=params.min_obs
        )
    for f, v in zip(used, vifs, strict=True):
        if f not in ctx.extra and f != ctx.market and v > params.max_vif:
            ctx.notes.add("high_vif", [sym], None, symbol=sym, factor=f, vif=_fmt_vif(v))
    return PositionFactorModel(
        symbol=sym,
        method="regression",
        sector_etf=sector if sector in used else None,
        betas=[
            FactorBeta(
                factor=f,
                beta=float(b),
                t_stat=_clean(t),
                significant=t is not None and abs(t) >= params.significance_t,
                vif=_clean(float(v)),
            )
            for f, b, t, v in zip(used, fit.coefficients, fit.t_stats, vifs, strict=True)
        ],
        r_squared=_clean(fit.r_squared),
        adj_r_squared=_clean(fit.adj_r_squared),
        residual_volatility=_clean(fit.residual_std * math.sqrt(params.periods_per_year)),
        residual_volatility_daily=_clean(fit.residual_std),
        observations=fit.observations,
        window_start=rows[0].date(),
        window_end=rows[-1].date(),
        nw_lags=fit.lags,
        low_confidence=low,
        max_vif=_clean(float(np.max(vifs))),
    )


def _fmt_vif(v: float) -> str:
    return fmt_num(float(v), 1) if math.isfinite(v) else "inf"


def _fit_position(
    sym: str, design: list[str], ctx: _Context
) -> tuple[OLSFit, list[str], np.ndarray, pd.DatetimeIndex] | None:
    """Fit one position, dropping flat or duplicate factors (never the market)
    and added factors over the VIF limit. ``None`` when no fit is possible."""
    win, params = ctx.window, ctx.params
    design = list(design)
    while True:
        rows = win[sym].notna() & win[design].notna().all(axis=1)
        data = win.loc[rows, [sym, *design]]
        n = len(data)
        if n <= len(design) + 1:
            return None
        x = data[design].to_numpy()
        y = data[sym].to_numpy()
        flat = [f for f, s in zip(design, x.std(axis=0), strict=True) if s <= ZERO_STD]
        if ctx.market in flat:
            return None
        if flat:
            for f in flat:
                design.remove(f)
                ctx.notes.add("factor_collinear", [sym], None, symbol=sym, factor=f)
            continue
        if np.linalg.matrix_rank(np.column_stack([np.ones(n), x])) < len(design) + 1:
            dropped = None
            for f in reversed(design):
                if f == ctx.market:
                    continue
                rest = data[[g for g in design if g != f]].to_numpy()
                if np.linalg.matrix_rank(np.column_stack([np.ones(n), rest])) == len(design):
                    dropped = f
                    break
            if dropped is None:
                return None
            design.remove(dropped)
            ctx.notes.add("factor_collinear", [sym], None, symbol=sym, factor=dropped)
            continue
        vifs = variance_inflation(x)
        bad = [(v, f) for f, v in zip(design, vifs, strict=True) if f in ctx.extra]
        bad = [(v, f) for v, f in bad if v > params.max_vif]
        if bad:
            v, f = max(bad)
            design.remove(f)
            ctx.notes.add(
                "extra_factor_vif",
                [sym],
                None,
                symbol=sym,
                factor=f,
                vif=_fmt_vif(v),
                limit=fmt_num(params.max_vif, 1),
            )
            continue
        return ols_newey_west(y, x, params.nw_lags), design, vifs, pd.DatetimeIndex(data.index)


def _portfolio_exposure(
    report: FactorModelReport,
    weights: Mapping[str, float],
    net_liquidation: float | None,
    lang: str,
) -> tuple[PortfolioFactorExposure, list[RiskNote]]:
    notes = _Notes(lang)
    w: dict[str, float] = {}
    for k, v in weights.items():
        sym = str(k).upper()
        if sym in w:
            raise ValueError(f"duplicate weight for {sym}")
        if not math.isfinite(float(v)):
            raise ValueError(f"weight for {sym} is not finite")
        if float(v) != 0.0:
            w[sym] = float(v)
    nav = (
        net_liquidation if net_liquidation is not None and math.isfinite(net_liquidation) else None
    )
    by_symbol = {p.symbol: p for p in report.positions}
    order = [i.proxy for i in report.factors]
    # Labels of factors the caller added (the default set is labelled in ``lang``).
    added_labels = {i.proxy: i.label for i in report.factors if i.proxy not in _FACTOR_LABELS}
    contributions: dict[str, list[FactorContribution]] = {}
    covered = 0.0
    uncovered: list[str] = []
    for sym in sorted(w):
        model = by_symbol.get(sym)
        if model is None or not model.has_betas:
            uncovered.append(sym)
            continue
        covered += abs(w[sym])
        for b in model.betas:
            contributions.setdefault(b.factor, []).append(
                FactorContribution(symbol=sym, weight=w[sym], beta=b.beta, exposure=w[sym] * b.beta)
            )
            if b.factor not in order:
                order.append(b.factor)
    exposures: list[FactorExposure] = []
    for f in order:
        contrib = sorted(contributions.get(f, []), key=lambda c: (-abs(c.exposure), c.symbol))
        total = math.fsum(c.exposure for c in contrib)
        exposures.append(
            FactorExposure(
                factor=f,
                label=added_labels.get(f) or factor_label(f, lang),
                exposure=total,
                exposure_base=None if nav is None else total * nav,
                contributors=contrib,
            )
        )
    if uncovered:
        share = math.fsum(w[s] for s in uncovered)
        notes.add(
            "exposure_uncovered",
            uncovered,
            share,
            symbols=", ".join(uncovered),
            weight=fmt_pct(share),
        )
    notes.add("partial_betas", [], None)
    portfolio = PortfolioFactorExposure(
        exposures=exposures,
        gross_weight=math.fsum(abs(v) for v in w.values()),
        covered_weight=covered,
        not_covered=uncovered,
        net_liquidation=nav,
    )
    return portfolio, notes.items


def factor_exposures(
    report: FactorModelReport,
    weights: Mapping[str, float],
    net_liquidation: float | None = None,
    lang: str = "en",
) -> PortfolioFactorExposure:
    """Portfolio exposure per factor, ``sum_i w_i beta_ik`` in fractions of net
    liquidation, from an existing factor model."""
    return _portfolio_exposure(report, weights, net_liquidation, lang)[0]


# ---------------------------------------------------------------------------
# Long-window factor covariance (for conditional scenarios)


class FactorCovarianceParams(Model):
    window: int = Field(default=2520, ge=10)  # 10 years of daily returns
    min_obs: int = Field(default=750, ge=10)  # sample set
    min_obs_fill: int = Field(default=250, ge=10)  # added through a regression
    max_row_loss: float = Field(default=0.10, ge=0, le=1)
    periods_per_year: int = DAILY_PERIODS_PER_YEAR
    max_staleness_days: int = Field(default=5, ge=0)


class FactorCovariance(Model):
    """Annualized factor covariance. ``methods[s]`` says whether a factor is in
    the sample set or was added through its regression on it."""

    as_of: date
    window_start: date | None
    window_end: date | None
    observations: int  # complete rows of the sample set
    symbols: list[str]
    matrix: list[list[float]]
    methods: dict[str, CovarianceMethod]
    excluded: list[str]  # factors without enough history to be included
    notes: list[RiskNote]

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.matrix, index=self.symbols, columns=self.symbols)

    @classmethod
    def from_matrix(
        cls, symbols: list[str], matrix: np.ndarray | list[list[float]], as_of: date
    ) -> FactorCovariance:
        """Wrap a known covariance matrix (for user-defined assumptions and tests)."""
        m = np.asarray(matrix, dtype="float64")
        syms = [s.upper() for s in symbols]
        if m.shape != (len(syms), len(syms)) or not np.isfinite(m).all():
            raise ValueError("matrix must be a finite square matrix matching symbols")
        m = (m + m.T) / 2
        return cls(
            as_of=as_of,
            window_start=None,
            window_end=None,
            observations=0,
            symbols=syms,
            matrix=m.tolist(),
            methods=dict.fromkeys(syms, "sample"),
            excluded=[],
            notes=[],
        )


def estimate_factor_covariance(
    factor_returns: pd.DataFrame,
    as_of: date,
    params: FactorCovarianceParams | None = None,
    *,
    calendar_symbol: str = MARKET,
    lang: str = "en",
) -> FactorCovariance:
    """Long-window covariance of the factor proxies (every column of
    ``factor_returns``: daily simple returns, gaps as ``NaN``)."""
    params = params or FactorCovarianceParams()
    notes = _Notes(lang)
    fac = _prepare(factor_returns, "factor_returns")
    cal = calendar_symbol.upper()
    if cal in fac.columns and fac[cal].notna().any():
        fac = fac.reindex(fac.index[fac[cal].notna()])
        cal_sym: str | None = cal
    else:
        fac = fac.loc[fac.notna().any(axis=1)]
        cal_sym = None
    rp = ReturnsParams(
        window=params.window,
        min_obs=params.min_obs,
        max_row_loss=params.max_row_loss,
        periods_per_year=params.periods_per_year,
        max_staleness_days=params.max_staleness_days,
    )
    panel = select_window(fac, as_of, rp, calendar_symbol=cal_sym)
    win = panel.window_returns
    core = panel.core
    sample = panel.core_returns
    if panel.last_date is not None and (as_of - panel.last_date).days > params.max_staleness_days:
        notes.add(
            "stale_factors",
            [],
            None,
            last=panel.last_date.isoformat(),
            days=(as_of - panel.last_date).days,
            as_of=as_of.isoformat(),
        )
    if len(sample) < 2 or not core:
        notes.add("cov_unavailable", [], None, min_obs=params.min_obs)
        return FactorCovariance(
            as_of=as_of,
            window_start=panel.window_start,
            window_end=panel.window_end,
            observations=0,
            symbols=[],
            matrix=[],
            methods={},
            excluded=sorted(win.columns),
            notes=notes.items,
        )
    if len(sample) < params.min_obs:
        notes.add("cov_short_sample", [], None, rows=len(sample), min_obs=params.min_obs)
    cov_core = sample_covariance(sample).to_numpy() * params.periods_per_year

    fills: dict[str, tuple[np.ndarray, float]] = {}
    excluded: list[str] = []
    for c in panel.coverage:
        if c.symbol in core:
            continue
        rows = win[c.symbol].notna() & win[core].notna().all(axis=1)
        n = int(rows.sum())
        fit: OLSFit | None = None
        if n >= params.min_obs_fill and n > len(core) + 1:
            data = win.loc[rows, [c.symbol, *core]]
            try:
                # Only the slopes and the residual variance are used: no lags needed.
                fit = ols_newey_west(data[c.symbol].to_numpy(), data[core].to_numpy(), lags=0)
            except ValueError:
                fit = None
        if fit is None:
            excluded.append(c.symbol)
            notes.add(
                "cov_factor_excluded",
                [c.symbol],
                None,
                factor=c.symbol,
                obs=n,
                min_obs=params.min_obs_fill,
            )
            continue
        # 1/T residual variance, the same convention as the sample matrix.
        resid_var = fit.residual_std**2 * (n - len(core) - 1) / n * params.periods_per_year
        fills[c.symbol] = (fit.coefficients, resid_var)
        notes.add("cov_short_factor", [c.symbol], None, factor=c.symbol, obs=c.observations)
    symbols = list(core) + sorted(fills)
    a = np.zeros((len(symbols), len(core)))
    resid = np.zeros(len(symbols))
    for i, s in enumerate(symbols):
        if s in core:
            a[i, core.index(s)] = 1.0
        else:
            a[i, :] = fills[s][0]
            resid[i] = fills[s][1]
    full = a @ cov_core @ a.T + np.diag(resid)
    full = (full + full.T) / 2
    order = sorted(range(len(symbols)), key=lambda i: symbols[i])
    full = full[np.ix_(order, order)]
    symbols = [symbols[i] for i in order]
    return FactorCovariance(
        as_of=as_of,
        window_start=sample.index[0].date(),
        window_end=sample.index[-1].date(),
        observations=len(sample),
        symbols=symbols,
        matrix=full.tolist(),
        methods={s: ("sample" if s in core else "regression") for s in symbols},
        excluded=sorted(excluded),
        notes=notes.items,
    )


def conditional_moves(cov: FactorCovariance, shocks: Mapping[str, float]) -> dict[str, float]:
    """Zero-mean Gaussian conditional expectation ``E[f_u | f_s = x_s] =
    S_us S_ss^-1 x_s`` for every factor in ``cov``; shocked factors keep their
    given value. Every shocked factor must be in ``cov`` (``KeyError``
    otherwise). A singular ``S_ss`` (two shocked factors that move as one) is
    solved in the least-squares sense."""
    syms = [s.upper() for s in cov.symbols]
    shock = {str(k).upper(): float(v) for k, v in shocks.items()}
    missing = sorted(set(shock) - set(syms))
    if missing:
        raise KeyError(f"no covariance for {', '.join(missing)}")
    if not shock:
        return dict.fromkeys(syms, 0.0)
    m = np.asarray(cov.matrix, dtype="float64")
    s_idx = [syms.index(s) for s in sorted(shock)]
    x = np.array([shock[s] for s in sorted(shock)])
    s_ss = m[np.ix_(s_idx, s_idx)]
    solved, *_ = np.linalg.lstsq(s_ss, x, rcond=None)
    implied = m[:, s_idx] @ solved
    out = {s: float(v) for s, v in zip(syms, implied, strict=True)}
    out.update(shock)
    return out
