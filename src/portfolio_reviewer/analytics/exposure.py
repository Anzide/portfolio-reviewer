"""Exposure analytics: what the portfolio is exposed to, relative to net liquidation.

``compute_exposure`` is a pure function. It takes the account snapshot, the
classification of every symbol, the fund holdings that are known and, for
options, the market inputs per underlying, and returns an ``ExposureReport``.
It reads no store, no network and no clock.

Method (docs/METHODOLOGY.md, section 2 "Exposure and look-through")
-------------------------------------------------------------------
* **Exposure per position.** Stocks, ETFs and funds: market value in base
  currency. Options: delta-adjusted notional ``q * m * delta * S`` (converted
  with the position's FX rate) added to the underlying; the option's own market
  value stays in net liquidation but is not counted again as exposure.
  Futures: notional ``q * m * price``. Broker cash: its base amount.
* **Weights** are exposure divided by net liquidation, signed.
* **Look-through.** A fund with known holdings is split into its holdings
  (``V * h_k``). Long weights that add up to more than one (N-PORT ``pctVal``
  is a share of *net* assets, so funds with liabilities exceed 100 %) are
  scaled by their sum and the raw sum is reported. The part of a fund not
  covered by its holdings list is "unattributed (fund X)". A fund without
  holdings (single-asset funds aside, see below) is wholly unattributed. In
  both cases the asset-class breakdown uses the fund's own asset class,
  because that is known with confidence; sector, industry, country and
  currency use the ``unattributed:<FUND>`` bucket, which carries the fund's
  own value as a hint. Derivative lines inside a fund go to
  ``unclassified:derivatives`` (their reported value is not their notional).
  Funds marked as leveraged or inverse (``ExposureParams.fund_leverage``, else
  ``SecurityInfo.leverage``) are multiplied by their factor and not looked
  through.
* **Single-asset funds.** A fund whose own asset class is a commodity or crypto
  (physical gold or silver trusts, spot bitcoin trusts, commodity pools) holds
  one kind of asset, so look-through would add nothing: it is one line in its
  asset class and its trading currency, with no data flag, and it counts as a
  name in issuer concentration. Trusts on the same commodity
  (``commodity:gold``) are one line there, like share classes of one issuer.
* **Not applicable vs unclassified.** Sector and industry apply to equity
  only, country does not apply to cash, commodities or crypto. A line where the
  dimension does not apply goes to ``asset_class:<class>``; a line where it
  applies but the data is missing goes to ``unclassified``. Every breakdown
  contains an ``unclassified`` bucket, even at zero.
* **Cash and cash-like.** Broker cash, money-market funds, T-bill funds
  (curated list ``DEFAULT_CASH_LIKE_SYMBOLS`` or classification
  ``treasury_bills`` / ``cash``) and cash lines inside funds. Securities-lending
  collateral rows (``Holding.is_collateral``) are dropped: a liability offsets
  them. Cash-like
  exposure is left out of concentration.
* **Concentration** (gross weights, so shorts count). Holding level: one line
  per market symbol (options merged into their underlying, funds as one
  line). Issuer level: look-through lines merged by issuer (CIK, LEI, CUSIP
  issuer prefix, ISIN, ticker, then normalised issuer name), so GOOG and GOOGL are one
  issuer. Funds without holdings (other than single-asset funds) and leveraged
  funds are left out of the issuer level entirely and their weight is reported
  as ``excluded_weight``. The unattributed part of a
  partly covered fund stays in the denominator but is not a name (it is spread
  over the fund's smaller, unlisted holdings), so issuer HHI is then a lower
  bound (``hhi_is_lower_bound``).
* **Leverage** = gross exposure of all positions (cash-like funds included,
  broker cash excluded, also when it arrives as a cash position, options at
  delta-adjusted notional) over net liquidation.

Options use the European Black-Scholes-Merton delta (``analytics.options``).
Volatility comes, in order, from the option's own mark (implied volatility),
then from ``OptionMarketInputs.vol``. Spot comes from ``OptionMarketInputs.spot``,
then from the mark of a held position in the underlying. An option for which
spot or volatility is missing is **not evaluated**: its delta exposure is left
out of every breakdown and concentration figure, and an issue states its
market value as a share of net liquidation.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Annotated, Literal

from pydantic import Field, field_validator

from ..i18n import Text, fmt_money, fmt_pct, tr
from ..marketdata.base import Flag, Holding, HoldingsSnapshot, SecurityInfo
from ..models import QTY_EPS, AssetClass, Model, OptionRight, PortfolioSnapshot, Position
from .options import bs_greeks, implied_vol, year_fraction

# -- vocabulary ---------------------------------------------------------------

EQUITY = "equity"
FIXED_INCOME = "fixed_income"
CASH_LIKE = "cash_like"
COMMODITY = "commodity"
REAL_ESTATE = "real_estate"
CRYPTO = "crypto"
MULTI_ASSET = "multi_asset"
OTHER = "other"
ASSET_CLASSES: tuple[str, ...] = (
    EQUITY,
    FIXED_INCOME,
    CASH_LIKE,
    COMMODITY,
    REAL_ESTATE,
    CRYPTO,
    MULTI_ASSET,
    OTHER,
)

UNCLASSIFIED = "unclassified"
# Funds of these classes hold one kind of asset and are never looked through.
_SINGLE_ASSET_CLASSES = frozenset({COMMODITY, CRYPTO})
DERIVATIVES_BUCKET = "unclassified:derivatives"
UNATTRIBUTED_PREFIX = "unattributed:"
NOT_APPLICABLE_PREFIX = "asset_class:"

Dimension = Literal["asset_class", "sector", "industry", "country", "currency"]
DIMENSIONS: tuple[Dimension, ...] = ("asset_class", "sector", "industry", "country", "currency")
_SUB_DIMENSIONS: tuple[Dimension, ...] = ("sector", "industry", "country", "currency")

# T-bill and floating-rate Treasury ETFs treated as cash-like without further
# evidence. Callers extend the list through ``ExposureParams.cash_like_symbols``
# (for example after the risk module's statistical check: annual vol < 1 % and
# |beta to SPY| < 0.02).
DEFAULT_CASH_LIKE_SYMBOLS: tuple[str, ...] = (
    "BIL",
    "BILS",
    "CLIP",
    "GBIL",
    "SGOV",
    "SHV",
    "TBIL",
    "TFLO",
    "USFR",
    "XBIL",
)

# Country (ISO 3166-1 alpha-2) -> currency, used only when a fund holding line
# says nothing about its currency. The result is flagged as estimated.
_EURO_AREA = (
    "AT BE BG CY DE EE ES FI FR GR HR IE IT LT LU LV MT NL PT SI SK"  # 21 members (BG from 2026)
).split()
COUNTRY_CURRENCY: dict[str, str] = {
    **{c: "EUR" for c in _EURO_AREA},
    "AU": "AUD",
    "BR": "BRL",
    "CA": "CAD",
    "CH": "CHF",
    "CN": "CNY",
    "DK": "DKK",
    "GB": "GBP",
    "HK": "HKD",
    "IL": "ILS",
    "IN": "INR",
    "JP": "JPY",
    "KR": "KRW",
    "MX": "MXN",
    "NO": "NOK",
    "NZ": "NZD",
    "SE": "SEK",
    "SG": "SGD",
    "TW": "TWD",
    "US": "USD",
    "ZA": "ZAR",
}

# N-PORT ``assetCat`` codes.
_NPORT_CATEGORY: dict[str, str] = {
    "EC": EQUITY,
    "EP": EQUITY,
    "DBT": FIXED_INCOME,
    "LON": FIXED_INCOME,
    "ABS-MBS": FIXED_INCOME,
    "ABS-ABCP": FIXED_INCOME,
    "ABS-APCP": FIXED_INCOME,
    "ABS-CBDO": FIXED_INCOME,
    "ABS-O": FIXED_INCOME,
    "STIV": CASH_LIKE,
    "RE": REAL_ESTATE,
    "COMM": COMMODITY,
    "SN": OTHER,
    "DE": DERIVATIVES_BUCKET,
    "DIR": DERIVATIVES_BUCKET,
    "DFE": DERIVATIVES_BUCKET,
    "DCR": DERIVATIVES_BUCKET,
    "DCO": DERIVATIVES_BUCKET,
    "DO": DERIVATIVES_BUCKET,
}
# Free-text categories (issuer files, other providers), matched by keyword in order.
_CATEGORY_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("FUTURE", DERIVATIVES_BUCKET),
    ("SWAP", DERIVATIVES_BUCKET),
    ("FORWARD", DERIVATIVES_BUCKET),
    ("OPTION", DERIVATIVES_BUCKET),
    ("DERIVATIVE", DERIVATIVES_BUCKET),
    ("MONEY MARKET", CASH_LIKE),
    ("CASH", CASH_LIKE),
    ("EQUITY", EQUITY),
    ("STOCK", EQUITY),
    ("FIXED INCOME", FIXED_INCOME),
    ("BOND", FIXED_INCOME),
    ("DEBT", FIXED_INCOME),
    ("REAL ESTATE", REAL_ESTATE),
    ("COMMODIT", COMMODITY),
)

# Names of funds that are probably leveraged or inverse. Only used to warn when
# no factor is configured; never to guess one.
_LEVERAGE_NAME_RE = re.compile(
    r"(?<![A-Z0-9])-?[1-4]X(?![A-Z0-9])|\bULTRAPRO\b|\bULTRASHORT\b|\bINVERSE\b|\bBEAR\b"
    r"|\bULTRA\b(?![\s-]*SHORT)"
)

_NAME_SUFFIXES = frozenset(
    "INC INCORPORATED CORP CORPORATION CO COMPANY LTD LIMITED PLC SA NV AG SE LLC LP "
    "HOLDINGS HOLDING GROUP CL CLASS A B C ADR ADS ORD SHS REG COM NEW SPONSORED THE".split()
)


# -- input and output models ----------------------------------------------------


class OptionMarketInputs(Model):
    """Market inputs for the options on one underlying, supplied by the caller.

    ``spot`` is the underlying price in the option's currency. ``vol`` is the
    annualized volatility used when the option's own mark gives no usable
    implied volatility; ``vol_source`` says where it came from (for example
    ``realized_1y`` or ``chain_iv``). ``rate`` and ``dividend_yield`` are
    continuously compounded. ``flags`` carry the provider's quality flags
    (``stale``, ``estimated``) into the report."""

    spot: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    vol: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    vol_source: str = "supplied"
    rate: float | None = Field(default=None, allow_inf_nan=False)
    dividend_yield: float = Field(default=0.0, allow_inf_nan=False)
    flags: list[Flag] = Field(default_factory=list)


class ExposureParams(Model):
    """Thresholds and curated lists."""

    # Holdings covering less than this share of a fund are "partial".
    full_coverage_threshold: float = Field(default=0.90, gt=0, le=1, allow_inf_nan=False)
    # Holdings older than this (calendar days before ``as_of``) are "stale".
    holdings_max_age_days: int = Field(default=45, ge=0)
    # Holding weights adding up to more than 1 + this are scaled back to 1.
    holdings_sum_tolerance: float = Field(default=0.005, ge=0, allow_inf_nan=False)
    # Positions + cash may differ from net liquidation by this share before an issue is raised.
    reconcile_tolerance: float = Field(default=0.005, ge=0, allow_inf_nan=False)
    cash_like_symbols: list[str] = Field(default_factory=lambda: list(DEFAULT_CASH_LIKE_SYMBOLS))
    # Daily-reset leverage factor per fund symbol, e.g. {"SQQQ": -3.0, "SOXL": 3.0}.
    fund_leverage: dict[str, Annotated[float, Field(allow_inf_nan=False)]] = Field(
        default_factory=dict
    )
    # Back implied volatility out of the option's own mark before using ``OptionMarketInputs.vol``.
    prefer_mark_implied_vol: bool = True
    # Implied volatilities outside this range are unreliable.
    min_reliable_iv: float = Field(default=0.01, gt=0, allow_inf_nan=False)
    max_reliable_iv: float = Field(default=5.0, gt=0, allow_inf_nan=False)
    # Rate used when ``OptionMarketInputs.rate`` is missing; the report flags it.
    fallback_rate: float = Field(default=0.0, allow_inf_nan=False)
    # How many lines each concentration level lists (all lines enter the HHI).
    top_n: int = Field(default=10, ge=5)

    @field_validator("fund_leverage")
    @classmethod
    def _non_zero_leverage(cls, value: dict[str, float]) -> dict[str, float]:
        zero = sorted(k for k, v in value.items() if v == 0.0)
        if zero:
            raise ValueError(f"fund_leverage must not be zero ({', '.join(zero)})")
        return value


class Contribution(Model):
    """How much one holding (by market symbol, or ``CASH.<CCY>``) adds to a bucket."""

    symbol: str
    exposure_base: float
    weight: float


class Bucket(Model):
    key: str  # class value, "unclassified", "unattributed:<FUND>", "asset_class:<class>", ...
    label: str
    exposure_base: float
    weight: float  # exposure / net liquidation, signed
    hint: str | None = None  # unattributed buckets: the fund's own classification
    contributors: list[Contribution] = Field(default_factory=list)


class Breakdown(Model):
    dimension: Dimension
    buckets: list[Bucket]  # largest absolute weight first; "unclassified" always present
    total_weight: float  # sum of bucket weights (1.0 for an unlevered, fully reconciled account)
    unclassified_weight: float  # "unclassified" and "unclassified:derivatives"
    unattributed_weight: float  # all "unattributed:<FUND>" buckets
    taxonomies: list[str] = Field(default_factory=list)  # sector/industry schemes in use


FundStatus = Literal["full", "partial", "missing", "cash_like", "leveraged"]


class FundLookThrough(Model):
    symbol: str
    exposure_base: float  # after the leverage factor
    weight: float
    status: FundStatus
    leverage: float = 1.0
    coverage: float | None = None  # share of the fund covered by holding lines (after scaling)
    raw_weight_sum: float | None = None  # sum of the provider's weights before scaling
    n_holdings: int = 0
    holdings_as_of: date | None = None
    age_days: int | None = None
    stale: bool = False
    source: str | None = None
    unattributed_base: float = 0.0
    derivatives_base: float = 0.0
    flags: list[Flag] = Field(default_factory=list)
    # One commodity or crypto asset: needs no look-through, status "full".
    single_asset: bool = False


class ConcentrationLine(Model):
    id: str  # holding level: the market symbol; issuer level: "cik:...", "cusip6:...", ...
    label: str
    symbols: list[str]  # tickers seen for this line
    exposure_base: float
    weight: float  # of net liquidation, signed
    share: float  # |exposure| / basis
    direct_base: float  # held directly or through options
    look_through_base: float  # held through funds


class Concentration(Model):
    level: Literal["holding", "issuer"]
    basis_base: float  # sum of |exposure| of names, plus unattributed fund parts
    n_lines: int
    hhi: float | None  # sum of squared shares; None when there is nothing at risk
    effective_n: float | None  # 1 / HHI
    top1_share: float | None
    top5_share: float | None
    largest_id: str | None
    largest_label: str | None
    largest_weight: float | None  # of net liquidation, signed
    top5_weight: float | None  # sum of |exposure| of the five largest over net liquidation
    lines: list[ConcentrationLine]  # the ``top_n`` largest
    excluded_weight: float = 0.0  # left out entirely (funds without look-through)
    excluded_symbols: list[str] = Field(default_factory=list)
    unattributed_weight: float = 0.0  # in the basis but not a name
    hhi_is_lower_bound: bool = False


OptionStatus = Literal["evaluated", "not_evaluated"]


class OptionExposure(Model):
    key: str
    underlying: str
    right: OptionRight | None
    strike: float | None
    expiry: date | None
    days_to_expiry: int | None  # 0 once expired (``expired`` says so)
    quantity: float
    multiplier: float | None  # None when the broker's multiplier is not a usable number
    market_value_base: float
    status: OptionStatus
    reason: str | None = None  # not evaluated: "terms_missing" | "no_spot" | "no_vol"
    spot: float | None = None
    spot_source: str | None = None  # "inputs" | "position_mark"
    vol: float | None = None
    vol_source: str | None = None  # "mark_implied" or ``OptionMarketInputs.vol_source``
    rate: float | None = None
    rate_assumed: bool = False
    dividend_yield: float | None = None
    delta: float | None = None  # per unit of the underlying
    delta_notional_base: float | None = None  # q * m * delta * S, base currency
    notional_base: float | None = None  # q * m * S, base currency
    expired: bool = False  # expiry before ``as_of``; the broker still lists it


class OptionsSummary(Model):
    delta_adjusted_exposure_base: float  # evaluated options only
    short_option_notional_base: float  # |q * m * S| of short options with a known spot
    nearest_expiry: date | None  # options not yet expired
    nearest_days_to_expiry: int | None
    n_options: int
    n_not_evaluated: int
    not_evaluated_weight: float  # |market value| of options left out / net liquidation
    lines: list[OptionExposure]


ExposureMethod = Literal[
    "market_value", "delta_adjusted", "futures_notional", "cash", "not_evaluated", "invalid"
]


class PositionExposure(Model):
    key: str
    market_symbol: str
    asset_class: AssetClass
    market_value_base: float | None
    exposure_base: float | None  # before any fund leverage factor
    weight: float | None
    method: ExposureMethod


class DataIssue(Model):
    """Something missing, partial, stale or estimated, and how much it affects."""

    code: str
    flag: Flag | None  # None for notes that are not a data-quality problem
    subjects: list[str]
    affected_weight: float | None  # share of net liquidation affected, absolute
    message: str


class ExposureReport(Model):
    as_of: date
    base_currency: str
    net_liquidation: float
    cash_base: float  # broker cash, signed (negative = margin loan)
    cash_like_funds_base: float  # T-bill and money-market funds
    cash_in_funds_base: float  # cash lines found by look-through
    cash_and_equivalents_base: float
    cash_and_equivalents_weight: float
    margin_debt_base: float
    gross_exposure_base: float
    gross_leverage: float  # gross exposure / net liquidation
    net_exposure_base: float
    net_leverage: float
    risky_gross_exposure_base: float  # gross exposure without cash-like funds
    reconciliation_gap_base: float  # net liquidation - (positions + cash)
    breakdowns: dict[str, Breakdown]
    funds: list[FundLookThrough]
    concentration_holding: Concentration
    concentration_issuer: Concentration
    options: OptionsSummary
    positions: list[PositionExposure]
    issues: list[DataIssue]
    notes: list[str]
    params: ExposureParams


class ExposureError(ValueError):
    """The inputs cannot produce an exposure report (e.g. non-positive net liquidation)."""


# -- messages -------------------------------------------------------------------

MESSAGES: dict[str, Text] = {
    "error.nav": {
        "en": "Net liquidation is {nav}; exposure weights need a positive net liquidation.",
        "zh": "净清算价值为 {nav}，计算敞口权重需要净清算价值为正。",
    },
    "label.unclassified": {"en": "Unclassified", "zh": "未分类"},
    "label.derivatives": {
        "en": "Unclassified (derivatives held by funds)",
        "zh": "未分类（基金持有的衍生品）",
    },
    "label.unattributed": {"en": "Unattributed ({fund})", "zh": "{fund} 未穿透部分"},
    "label.not_applicable": {"en": "Not applicable ({cls})", "zh": "不适用（{cls}）"},
    "class.equity": {"en": "Equity", "zh": "股票"},
    "class.fixed_income": {"en": "Fixed income", "zh": "固定收益"},
    "class.cash_like": {"en": "Cash and cash-like", "zh": "现金及类现金"},
    "class.commodity": {"en": "Commodities", "zh": "大宗商品"},
    "class.real_estate": {"en": "Real estate", "zh": "房地产"},
    "class.crypto": {"en": "Crypto", "zh": "加密资产"},
    "class.multi_asset": {"en": "Multi-asset", "zh": "多资产"},
    "class.other": {"en": "Other", "zh": "其他"},
    "dim.asset_class": {"en": "Asset class", "zh": "资产类别"},
    "dim.sector": {"en": "Sector", "zh": "行业"},
    "dim.industry": {"en": "Industry", "zh": "细分行业"},
    "dim.country": {"en": "Country", "zh": "国家或地区"},
    "dim.currency": {"en": "Currency", "zh": "货币"},
    "issue.classification_missing": {
        "en": "No classification data for {symbols}; {pct} of net liquidation is classified "
        "only from the broker's instrument type or not at all.",
        "zh": "{symbols} 没有分类数据，占净清算价值 {pct} 的部分只能按券商的品种类型分类，"
        "或无法分类。",
    },
    "issue.unclassified": {
        "en": "{dimension}: {pct} of net liquidation is unclassified ({symbols}).",
        "zh": "{dimension}：占净清算价值 {pct} 的部分未分类（{symbols}）。",
    },
    "issue.info_flagged": {
        "en": "Classification of {symbols} is marked {flag} by its source "
        "({pct} of net liquidation).",
        "zh": "{symbols} 的分类数据被来源标记为 {flag}（占净清算价值 {pct}）。",
    },
    "issue.taxonomy_mixed": {
        "en": "Sector names come from different schemes ({taxonomies}); the same sector can "
        "appear under two names.",
        "zh": "行业名称来自不同的分类体系（{taxonomies}），同一行业可能以两个名称出现。",
    },
    "issue.holdings_missing": {
        "en": "No holdings are known for {fund}, so it cannot be looked through: {pct} of net "
        "liquidation is shown as one line in its asset class and is left out of issuer "
        "concentration.",
        "zh": "没有 {fund} 的持仓数据，无法穿透：占净清算价值 {pct} 的部分"
        "按基金整体计入其资产类别，且不计入发行人集中度。",
    },
    "issue.holdings_partial": {
        "en": "Holdings of {fund} cover {coverage} of the fund; the rest, {pct} of net "
        "liquidation, is shown as unattributed.",
        "zh": "{fund} 的持仓数据只覆盖基金的 {coverage}，"
        "其余部分（占净清算价值 {pct}）列为未穿透。",
    },
    "issue.holdings_stale": {
        "en": "Holdings of {fund} are as of {holdings_as_of} ({days} days old); the "
        "look-through of {pct} of net liquidation may be out of date.",
        "zh": "{fund} 的持仓数据截至 {holdings_as_of}（已过去 {days} 天），"
        "占净清算价值 {pct} 的穿透结果可能已过时。",
    },
    "issue.holdings_flagged": {
        "en": "Holdings of {fund} are marked {flag} by their source ({pct} of net liquidation).",
        "zh": "{fund} 的持仓数据被来源标记为 {flag}（占净清算价值 {pct}）。",
    },
    "issue.holdings_scaled": {
        "en": "Long holding weights of {fund} add up to {raw}; they were scaled to 100% "
        "(weights relative to net assets include the fund's liabilities).",
        "zh": "{fund} 的多头持仓权重合计为 {raw}，已按比例缩放到 100%"
        "（相对基金净资产的权重会把基金负债的影响算进去）。",
    },
    "issue.holdings_invalid": {
        "en": "{n} holding lines of {fund} have no usable weight and were skipped.",
        "zh": "{fund} 有 {n} 条持仓没有可用的权重，已跳过。",
    },
    "issue.derivatives_in_fund": {
        "en": "{fund} holds derivatives worth {pct} of net liquidation at reported value; "
        "their notional exposure is not known and they are shown as unclassified.",
        "zh": "{fund} 持有的衍生品按报告价值占净清算价值 {pct}；其名义敞口未知，列为未分类。",
    },
    "issue.nested_fund": {
        "en": "{fund} holds other funds ({symbols}, {pct} of net liquidation); they are not "
        "looked through.",
        "zh": "{fund} 持有其他基金（{symbols}，占净清算价值 {pct}），这部分未继续穿透。",
    },
    "issue.asset_class_inherited": {
        "en": "Asset class of {pct} of net liquidation held through {fund} comes from the "
        "fund's own classification, because the holding lines do not state it.",
        "zh": "通过 {fund} 持有的部分中，占净清算价值 {pct} 的持仓没有标明资产类别，"
        "改用基金本身的资产类别。",
    },
    "issue.currency_from_country": {
        "en": "Currency of {pct} of net liquidation held through {fund} was inferred from "
        "the issuer's country.",
        "zh": "通过 {fund} 持有的部分中，占净清算价值 {pct} 的持仓的货币是按发行人所在国家推断的。",
    },
    "issue.issuer_by_name": {
        "en": "{pct} of net liquidation held through {fund} has no ticker, CUSIP or ISIN; "
        "those lines are grouped into issuers by name.",
        "zh": "通过 {fund} 持有的部分中，占净清算价值 {pct} 的持仓没有代码、CUSIP 或 ISIN，"
        "按发行人名称归并。",
    },
    "issue.leverage_applied": {
        "en": "{fund} is a daily-reset leveraged or inverse fund; its exposure is its market "
        "value times {factor} and it is not looked through.",
        "zh": "{fund} 是每日重置的杠杆或反向基金，敞口按市值乘以 {factor} 计算，不做穿透。",
    },
    "issue.leverage_unknown": {
        "en": "{fund} looks like a leveraged or inverse fund, but no leverage factor is "
        "configured; it is counted at 1x ({pct} of net liquidation), which may be wrong.",
        "zh": "{fund} 看起来是杠杆或反向基金，但没有配置杠杆倍数，按 1 倍计算"
        "（占净清算价值 {pct}），结果可能不对。",
    },
    "issue.option_not_evaluated": {
        "en": "Delta could not be computed for {symbols} ({reason}); their delta exposure is "
        "left out. Their market value is {pct} of net liquidation.",
        "zh": "{symbols} 无法计算 delta（{reason}），其 delta 敞口未计入。"
        "这些期权的市值占净清算价值 {pct}。",
    },
    "reason.terms_missing": {"en": "contract terms missing", "zh": "合约条款不全"},
    "reason.no_spot": {"en": "no underlying price", "zh": "缺少标的价格"},
    "reason.no_vol": {
        "en": "no usable volatility: the mark gives no implied volatility and none was supplied",
        "zh": "没有可用的波动率：无法从期权市价反推隐含波动率，调用方也未提供",
    },
    "issue.option_vol_fallback": {
        "en": "Delta of {symbols} uses the supplied volatility ({source}) because the option "
        "mark gives no usable implied volatility ({pct} of net liquidation at delta-adjusted "
        "notional).",
        "zh": "{symbols} 的期权市价无法反推出可用的隐含波动率，delta 改用提供的波动率"
        "（{source}）计算（按 delta 调整后的名义金额占净清算价值 {pct}）。",
    },
    "issue.option_vol_supplied": {
        "en": "Delta of {symbols} uses the supplied volatility ({source}); implied volatility "
        "from the option mark is switched off ({pct} of net liquidation at delta-adjusted "
        "notional).",
        "zh": "{symbols} 的 delta 使用提供的波动率（{source}）计算，未从期权市价反推隐含波动率"
        "（按 delta 调整后的名义金额占净清算价值 {pct}）。",
    },
    "issue.option_rate_assumed": {
        "en": "No interest rate was supplied for {symbols}; {rate} was used.",
        "zh": "{symbols} 没有提供利率，按 {rate} 计算。",
    },
    "issue.option_spot_from_position": {
        "en": "Underlying price for {symbols} is the mark of the held position.",
        "zh": "{symbols} 的标的价格取自账户中该标的持仓的市价。",
    },
    "issue.option_inputs_flagged": {
        "en": "Option inputs for {underlying} are marked {flag} ({pct} of net liquidation at "
        "delta-adjusted notional).",
        "zh": "{underlying} 的期权输入数据被标记为 {flag}"
        "（按 delta 调整后的名义金额占净清算价值 {pct}）。",
    },
    "issue.option_expired": {
        "en": "{symbols} are past expiry on {as_of}; delta is taken from intrinsic value.",
        "zh": "{symbols} 在 {as_of} 已过到期日，delta 按内在价值取值。",
    },
    "issue.invalid_value": {
        "en": "Market value, quantity or FX rate of {symbols} is not a finite number; these "
        "positions are left out.",
        "zh": "{symbols} 的市值、数量或汇率不是有效数字，这些持仓未计入。",
    },
    "issue.reconciliation_gap": {
        "en": "Positions and cash add up to {total}, which differs from net liquidation {nav} "
        "by {pct}; the difference (accruals or unpriced items) is not in any bucket.",
        "zh": "持仓与现金合计 {total}，与净清算价值 {nav} 相差 {pct}；"
        "差额（应计项目或未定价项目）未计入任何类别。",
    },
    "issue.futures_notional": {
        "en": "Futures {symbols} are counted at notional (quantity x multiplier x price).",
        "zh": "期货 {symbols} 按名义金额（数量 x 乘数 x 价格）计入敞口。",
    },
    "note.options_model": {
        "en": "Option deltas use the Black-Scholes-Merton model for European options. Listed US "
        "equity options are American, so deltas of deep in-the-money puts and of calls just "
        "before an ex-dividend date are approximate.",
        "zh": "期权 delta 按欧式期权的 Black-Scholes-Merton 模型计算。"
        "美国上市的股票期权是美式期权，"
        "深度实值的看跌期权和临近除息日的看涨期权，其 delta 只是近似值。",
    },
    "note.issuer_lower_bound": {
        "en": "Unattributed parts of partly covered funds stay in the denominator of issuer "
        "concentration but do not count as names, so the issuer HHI is a lower bound.",
        "zh": "部分覆盖的基金中未穿透的部分计入发行人集中度的分母，但不作为单一名称计算，"
        "因此发行人 HHI 是下限。",
    },
    "note.direct_currency": {
        "en": "The currency of a directly held security is its trading currency; for ADRs and "
        "other foreign listings the economic currency can differ.",
        "zh": "直接持有的证券按其交易货币计；ADR 等境外上市证券的实际货币敞口可能不同。",
    },
}


def _label_for_class(cls: str, lang: str) -> str:
    entry = MESSAGES.get(f"class.{cls}")
    return tr(entry, lang) if entry else cls


# -- small helpers ----------------------------------------------------------------


def _finite(x: float | None) -> bool:
    return x is not None and math.isfinite(x)


def _upper(s: str | None) -> str | None:
    s = (s or "").strip()
    return s.upper() if s else None


def _report_class(value: str | None) -> str | None:
    """Map a ``SecurityInfo.asset_class`` value to the report's asset classes."""
    if not value:
        return None
    v = value.strip().lower()
    if v in ASSET_CLASSES:
        return v
    if v == "bond":
        return FIXED_INCOME
    if v in ("treasury_bills", "cash", "treasury"):
        return CASH_LIKE
    if v.startswith("commodity"):
        return COMMODITY
    return None


def _class_from_instrument(ac: AssetClass | None) -> str | None:
    return (
        {
            AssetClass.STOCK: EQUITY,
            AssetClass.BOND: FIXED_INCOME,
            AssetClass.CRYPTO: CRYPTO,
            AssetClass.CASH: CASH_LIKE,
        }.get(ac)
        if ac is not None
        else None
    )


def _holding_category(category: str | None) -> str | None:
    """Asset class (or the derivatives bucket) from a holding's category wording."""
    if not category:
        return None
    c = category.strip().upper()
    if c in _NPORT_CATEGORY:
        return _NPORT_CATEGORY[c]
    for word, cls in _CATEGORY_KEYWORDS:
        if word in c:
            return cls
    return None


def _applicable(dim: Dimension, cls: str) -> bool:
    if dim in ("sector", "industry"):
        return cls in (EQUITY, UNCLASSIFIED)
    if dim == "country":
        return cls not in (CASH_LIKE, COMMODITY, CRYPTO)
    return True


def _ticker_id(ticker: str | None) -> str | None:
    t = re.sub(r"[^A-Z0-9]", "", (ticker or "").upper())
    return f"ticker:{t}" if t else None


def _name_key(name: str | None) -> str | None:
    tokens = re.sub(r"[^A-Z0-9 ]", " ", (name or "").upper()).split()
    while tokens and tokens[-1] in _NAME_SUFFIXES:
        tokens.pop()
    while tokens and tokens[0] == "THE":
        tokens.pop(0)
    key = " ".join(tokens)
    return key if len(key) >= 3 else None


def _strong_ids(
    ticker: str | None,
    cik: str | None,
    cusip: str | None,
    isin: str | None,
    lei: str | None = None,
) -> set[str]:
    ids: set[str] = set()
    le = re.sub(r"[^A-Z0-9]", "", (lei or "").upper())
    if len(le) == 20:
        ids.add(f"lei:{le}")
    if t := _ticker_id(ticker):
        ids.add(t)
    if cik and cik.strip().isdigit():
        ids.add(f"cik:{int(cik.strip()):010d}")
    cu = (cusip or "").strip().upper()
    if len(cu) == 9:
        ids.add(f"cusip6:{cu[:6]}")
    isn = (isin or "").strip().upper()
    if len(isn) == 12:
        ids.add(f"isin:{isn}")
        if isn[:2] in ("US", "CA"):
            ids.add(f"cusip6:{isn[2:8]}")
    return ids


ASSET_ID_PREFIX = "asset:"
_ID_PRIORITY = (
    ASSET_ID_PREFIX,
    "cik:",
    "lei:",
    "cusip6:",
    "isin:",
    "ticker:",
    "name:",
    "line:",
)


def _best_id(ids: Iterable[str]) -> str:
    ids = sorted(ids)
    for prefix in _ID_PRIORITY:
        for i in ids:
            if i.startswith(prefix):
                return i
    return ids[0]


def _join(items: Iterable[str]) -> str:
    return ", ".join(sorted(set(items)))


# -- internal records ---------------------------------------------------------------


@dataclass
class _Line:
    """One economic exposure line after look-through."""

    source: str  # market symbol of the holding it comes from, or CASH.<CCY>
    exposure: float  # base currency, signed
    asset_class: str  # report class, UNCLASSIFIED or DERIVATIVES_BUCKET
    keys: dict[str, str]  # sub-dimension -> bucket key
    hints: dict[str, str | None] = field(default_factory=dict)
    taxonomy: str | None = None
    # Issuer concentration.
    is_name: bool = False
    in_issuer_basis: bool = False  # unattributed fund parts and fund derivatives
    via_fund: bool = False
    strong_ids: set[str] = field(default_factory=set)
    name_id: str | None = None
    label: str | None = None
    ticker: str | None = None
    cik: str | None = None


@dataclass
class _Issues:
    lang: str
    nav: float
    items: list[DataIssue] = field(default_factory=list)

    def add(
        self,
        code: str,
        flag: Flag | None,
        subjects: Iterable[str],
        affected: float | None,
        message_key: str,
        /,
        **params: object,
    ) -> None:
        weight = abs(affected) / self.nav if affected is not None else None
        if weight is not None:
            params.setdefault("pct", fmt_pct(weight))
        self.items.append(
            DataIssue(
                code=code,
                flag=flag,
                subjects=sorted(set(subjects)),
                affected_weight=weight,
                message=tr(MESSAGES[message_key], self.lang, **params),
            )
        )


# -- options ------------------------------------------------------------------------


def _option_exposure(
    pos: Position,
    as_of: date,
    inputs: OptionMarketInputs | None,
    held_marks: Mapping[str, float],
    params: ExposureParams,
) -> OptionExposure:
    inst = pos.instrument
    und = inst.market_symbol
    m = inst.multiplier
    qty = pos.quantity
    fx = pos.fx_rate_to_base
    base = OptionExposure(
        key=pos.key,
        underlying=und,
        right=inst.right,
        strike=inst.strike,
        expiry=inst.expiry,
        days_to_expiry=max(0, (inst.expiry - as_of).days) if inst.expiry else None,
        quantity=qty,
        multiplier=m if _finite(m) else None,
        market_value_base=pos.market_value_base,
        status="not_evaluated",
        expired=inst.expiry is not None and inst.expiry < as_of,
    )
    if (
        inst.right is None
        or inst.expiry is None
        or not _finite(inst.strike)
        or inst.strike <= 0  # type: ignore[operator]
        or not _finite(m)
        or m <= 0
    ):
        return base.model_copy(update={"reason": "terms_missing"})

    if inputs is not None and inputs.spot is not None:
        spot, spot_source = inputs.spot, "inputs"
    elif und in held_marks:
        spot, spot_source = held_marks[und], "position_mark"
    else:
        return base.model_copy(update={"reason": "no_spot"})
    notional_base = qty * m * spot * fx
    base = base.model_copy(
        update={"spot": spot, "spot_source": spot_source, "notional_base": notional_base}
    )

    rate_assumed = inputs is None or inputs.rate is None
    r = params.fallback_rate if rate_assumed else inputs.rate  # type: ignore[union-attr]
    q = inputs.dividend_yield if inputs is not None else 0.0
    t = year_fraction(as_of, inst.expiry)

    vol: float | None = None
    vol_source: str | None = None
    if params.prefer_mark_implied_vol and abs(qty * m) > QTY_EPS and _finite(pos.market_value):
        unit_price = pos.market_value / (qty * m)
        iv = implied_vol(inst.right, unit_price, spot, inst.strike, t, r, q)
        if iv is not None and params.min_reliable_iv <= iv <= params.max_reliable_iv:
            vol, vol_source = iv, "mark_implied"
    if vol is None and t > 0 and inputs is not None and inputs.vol is not None:
        vol, vol_source = inputs.vol, inputs.vol_source
    if vol is None and t > 0:
        return base.model_copy(update={"reason": "no_vol", "rate": r, "rate_assumed": rate_assumed})

    greeks = bs_greeks(inst.right, spot, inst.strike, t, vol or 0.0, r, q)
    return base.model_copy(
        update={
            "status": "evaluated",
            "vol": vol,
            "vol_source": vol_source,
            "rate": r,
            "rate_assumed": rate_assumed,
            "dividend_yield": q,
            "delta": greeks.delta,
            "delta_notional_base": qty * m * greeks.delta * spot * fx,
        }
    )


# -- main entry point -------------------------------------------------------------------


def compute_exposure(
    snapshot: PortfolioSnapshot,
    info: Mapping[str, SecurityInfo],
    holdings: Mapping[str, HoldingsSnapshot],
    *,
    option_inputs: Mapping[str, OptionMarketInputs] | None = None,
    params: ExposureParams | None = None,
    lang: str = "en",
) -> ExposureReport:
    """Exposure of ``snapshot`` relative to its net liquidation.

    ``info`` maps market symbols (and, where known, the tickers of fund
    holdings) to their classification; ``holdings`` maps fund symbols to their
    latest holdings; ``option_inputs`` maps option underlyings to spot,
    volatility and rate. Keys are matched case-insensitively. User-facing text
    (labels, issue messages, notes) is written in ``lang``.

    Raises ``ExposureError`` when net liquidation is not a positive number.
    """
    params = params or ExposureParams()
    nav = snapshot.net_liquidation
    if not _finite(nav) or nav <= 0:
        raise ExposureError(tr(MESSAGES["error.nav"], lang, nav=nav))
    as_of = snapshot.as_of
    base_ccy = snapshot.base_currency.upper()
    info_by = {k.upper(): v for k, v in info.items()}
    holdings_by = {k.upper(): v for k, v in holdings.items()}
    inputs_by = {k.upper(): v for k, v in (option_inputs or {}).items()}
    cash_like_set = {s.upper() for s in params.cash_like_symbols}
    leverage_by = {k.upper(): v for k, v in params.fund_leverage.items()}
    issues = _Issues(lang=lang, nav=nav)
    notes: list[str] = []

    positions = sorted(snapshot.positions, key=lambda p: (p.key, p.quantity, p.market_value_base))

    # Instrument type and mark per market symbol (non-option positions only).
    inst_class: dict[str, AssetClass] = {}
    inst_ccy: dict[str, str] = {}
    held_marks: dict[str, float] = {}
    for p in positions:
        sym = p.instrument.market_symbol
        inst_ccy.setdefault(sym, p.instrument.currency.upper())
        if p.instrument.is_option or p.instrument.asset_class is AssetClass.FUTURE:
            continue
        inst_class.setdefault(sym, p.instrument.asset_class)
        if _finite(p.mark_price) and p.mark_price > 0:
            held_marks.setdefault(sym, p.mark_price)

    # 1. Exposure per position. ``sources`` keeps one entry per position so
    # gross exposure does not net a stock against an option on it.
    sources: list[tuple[str, float]] = []  # (market symbol, exposure in base currency)
    position_rows: list[PositionExposure] = []
    option_rows: list[OptionExposure] = []
    invalid: list[str] = []
    futures: list[str] = []
    cash_positions: list[tuple[str, str, float]] = []  # (key, currency, base amount)
    positions_value = 0.0
    for p in positions:
        inst = p.instrument
        sym = inst.market_symbol
        # Options and futures convert their own notional with the FX rate.
        needs_fx = inst.is_option or inst.asset_class is AssetClass.FUTURE
        if (
            not _finite(p.market_value_base)
            or not _finite(p.market_value)
            or (needs_fx and not (_finite(p.fx_rate_to_base) and _finite(p.quantity)))
        ):
            invalid.append(p.key)
            position_rows.append(
                PositionExposure(
                    key=p.key,
                    market_symbol=sym,
                    asset_class=inst.asset_class,
                    market_value_base=None,
                    exposure_base=None,
                    weight=None,
                    method="invalid",
                )
            )
            continue
        positions_value += p.market_value_base
        method: ExposureMethod
        exposure: float | None
        if inst.is_option:
            oe = _option_exposure(p, as_of, inputs_by.get(sym), held_marks, params)
            option_rows.append(oe)
            exposure = oe.delta_notional_base
            method = "delta_adjusted" if exposure is not None else "not_evaluated"
        elif inst.asset_class is AssetClass.FUTURE:
            exposure = p.quantity * inst.multiplier * p.mark_price * p.fx_rate_to_base
            if not _finite(exposure):
                exposure, method = None, "invalid"
                invalid.append(p.key)
            else:
                method = "futures_notional"
                futures.append(p.key)
        elif inst.asset_class is AssetClass.CASH:
            exposure, method = p.market_value_base, "cash"
            cash_positions.append((p.key, inst.currency.upper(), p.market_value_base))
        else:
            exposure, method = p.market_value_base, "market_value"
        if exposure is not None and method != "cash":
            sources.append((sym, exposure))
        position_rows.append(
            PositionExposure(
                key=p.key,
                market_symbol=sym,
                asset_class=inst.asset_class,
                market_value_base=p.market_value_base,
                exposure_base=exposure,
                weight=exposure / nav if exposure is not None else None,
                method=method,
            )
        )

    # 2. Broker cash.
    cash_lines: list[_Line] = []
    if snapshot.cash:
        cash_items = sorted(
            ((c.currency.upper(), c.amount_base) for c in snapshot.cash if _finite(c.amount_base)),
        )
    elif _finite(snapshot.summary.cash):
        cash_items = [(base_ccy, snapshot.summary.cash)]
    else:
        cash_items = []
    cash_base = sum(a for _, a in cash_items)
    for ccy, amount in cash_items:
        cash_lines.append(_cash_line(f"CASH.{ccy}", amount, ccy))
    for key, ccy, amount in cash_positions:
        cash_lines.append(_cash_line(key, amount, ccy))
    cash_position_total = sum(a for _, _, a in cash_positions)

    # 3. Classify each market symbol.
    exposure_by_symbol: dict[str, float] = defaultdict(float)
    gross_by_symbol: dict[str, float] = defaultdict(float)
    for sym, v in sources:
        exposure_by_symbol[sym] += v
        gross_by_symbol[sym] += abs(v)

    lines: list[_Line] = []
    funds: list[FundLookThrough] = []
    holding_level: list[tuple[str, str, float, list[str]]] = []  # id, label, exposure, symbols
    excluded_symbols: list[str] = []
    excluded_amount = 0.0
    no_info: list[str] = []
    no_info_amount = 0.0
    gross = 0.0
    net = 0.0
    cash_like_funds = 0.0
    risky_gross = 0.0

    for sym in sorted(exposure_by_symbol):
        v_raw = exposure_by_symbol[sym]
        si = info_by.get(sym)
        ic = inst_class.get(sym)
        hs = holdings_by.get(sym)
        is_fund = (
            (si is not None and si.is_fund)
            or ic in (AssetClass.ETF, AssetClass.FUND)
            or hs is not None
        )
        cash_like = (
            sym in cash_like_set
            or ic is AssetClass.CASH
            or (si is not None and _report_class(si.asset_class) == CASH_LIKE)
            or (si is not None and (si.quote_type or "").upper() == "MONEYMARKET")
        )
        leverage = _fund_leverage(sym, si, leverage_by) if is_fund and not cash_like else 1.0
        v = v_raw * leverage
        gross += gross_by_symbol[sym] * abs(leverage)
        net += v
        if si is None:
            no_info.append(sym)
            no_info_amount += abs(v)
        if si is not None:
            for flag in sorted(set(si.provenance.flags)):
                issues.add(
                    f"info_{flag.value}",
                    flag,
                    [sym],
                    v,
                    "issue.info_flagged",
                    symbols=sym,
                    flag=flag.value,
                )

        if cash_like:
            cash_like_funds += v
            ccy = _upper(si.currency if si else None) or inst_ccy.get(sym, base_ccy)
            line = _cash_line(sym, v, ccy)
            lines.append(line)
            if is_fund:
                funds.append(
                    FundLookThrough(symbol=sym, exposure_base=v, weight=v / nav, status="cash_like")
                )
            continue

        risky_gross += gross_by_symbol[sym] * abs(leverage)
        label = (si.name if si and si.name else None) or sym
        holding_level.append((sym, label, v, [sym]))

        if not is_fund:
            lines.append(_direct_line(sym, v, si, ic, inst_ccy.get(sym, base_ccy)))
            continue

        fund_cls = _report_class(si.asset_class if si else None) or UNCLASSIFIED
        if leverage != 1.0:
            issues.add(
                "leverage_applied",
                None,
                [sym],
                v,
                "issue.leverage_applied",
                fund=sym,
                factor=_fmt_factor(leverage),
            )
            lines.append(_residual_line(sym, v, fund_cls, si))
            excluded_symbols.append(sym)
            excluded_amount += abs(v)
            funds.append(
                FundLookThrough(
                    symbol=sym,
                    exposure_base=v,
                    weight=v / nav,
                    status="leveraged",
                    leverage=leverage,
                    unattributed_base=v,
                )
            )
            continue
        if sym not in leverage_by and _stated_leverage(si) is None and _looks_leveraged(si):
            issues.add(
                "leverage_unknown",
                Flag.UNRELIABLE,
                [sym],
                v,
                "issue.leverage_unknown",
                fund=sym,
            )

        if fund_cls in _SINGLE_ASSET_CLASSES:
            # One commodity or crypto asset: look-through has nothing to add.
            lines.append(_single_asset_line(sym, v, fund_cls, si, inst_ccy.get(sym, base_ccy)))
            funds.append(
                FundLookThrough(
                    symbol=sym,
                    exposure_base=v,
                    weight=v / nav,
                    status="full",
                    coverage=1.0,
                    n_holdings=1,
                    single_asset=True,
                )
            )
            continue

        if hs is not None and not any(
            _finite(x.weight) and x.weight != 0 and not x.is_collateral for x in hs.holdings
        ):
            # A holdings list with no usable line says nothing about the fund.
            n_bad = sum(1 for x in hs.holdings if not _finite(x.weight) and not x.is_collateral)
            if n_bad:
                issues.add(
                    "holdings_invalid",
                    Flag.PARTIAL,
                    [sym],
                    None,
                    "issue.holdings_invalid",
                    fund=sym,
                    n=n_bad,
                )
            hs = None
        if hs is None:
            lines.append(_residual_line(sym, v, fund_cls, si))
            excluded_symbols.append(sym)
            excluded_amount += abs(v)
            issues.add(
                "holdings_missing", Flag.MISSING, [sym], v, "issue.holdings_missing", fund=sym
            )
            funds.append(
                FundLookThrough(
                    symbol=sym,
                    exposure_base=v,
                    weight=v / nav,
                    status="missing",
                    unattributed_base=v,
                    flags=[Flag.MISSING],
                )
            )
            continue

        fund_lines, fund_row = _look_through(
            sym, v, fund_cls, si, hs, info_by, cash_like_set, as_of, params, issues
        )
        lines.extend(fund_lines)
        funds.append(fund_row)

    lines.extend(cash_lines)

    if no_info:
        issues.add(
            "classification_missing",
            Flag.MISSING,
            no_info,
            no_info_amount,
            "issue.classification_missing",
            symbols=_join(no_info),
        )

    # 4. Options and other position-level issues.
    _option_issues(
        option_rows, inputs_by, as_of, issues, notes, lang, params.prefer_mark_implied_vol
    )
    if invalid:
        issues.add(
            "invalid_value",
            Flag.MISSING,
            invalid,
            None,
            "issue.invalid_value",
            symbols=_join(invalid),
        )
    if futures:
        issues.add(
            "futures_notional",
            None,
            futures,
            None,
            "issue.futures_notional",
            symbols=_join(futures),
        )

    # 5. Reconciliation: positions at market value plus cash vs net liquidation.
    gap = nav - (positions_value + cash_base)
    if abs(gap) / nav > params.reconcile_tolerance:
        issues.add(
            "reconciliation_gap",
            Flag.PARTIAL,
            [],
            gap,
            "issue.reconciliation_gap",
            total=fmt_money(positions_value + cash_base, base_ccy),
            nav=fmt_money(nav, base_ccy),
        )

    # 6. Breakdowns.
    breakdowns = {dim: _breakdown(dim, lines, nav, lang) for dim in DIMENSIONS}
    for dim, bd in breakdowns.items():
        unc = [b for b in bd.buckets if b.key in (UNCLASSIFIED, DERIVATIVES_BUCKET)]
        amount = sum(abs(c.exposure_base) for b in unc for c in b.contributors)
        if amount > 0:
            issues.add(
                f"{dim}_unclassified",
                Flag.MISSING,
                [c.symbol for b in unc for c in b.contributors],
                amount,
                "issue.unclassified",
                dimension=tr(MESSAGES[f"dim.{dim}"], lang),
                symbols=_join(c.symbol for b in unc for c in b.contributors),
            )
    sector_tax = breakdowns["sector"].taxonomies
    if len(sector_tax) > 1:
        issues.add(
            "taxonomy_mixed",
            Flag.TAXONOMY_MISMATCH,
            [],
            None,
            "issue.taxonomy_mixed",
            taxonomies=", ".join(sector_tax),
        )

    # 7. Concentration.
    conc_holding = _concentration(
        "holding",
        [_ConcInput(i, lab, e, syms, e, 0.0) for i, lab, e, syms in holding_level],
        extra_basis=0.0,
        excluded_symbols=[],
        excluded_amount=0.0,
        nav=nav,
        top_n=params.top_n,
    )
    issuer_inputs, unattributed_amount = _issuers(lines)
    conc_issuer = _concentration(
        "issuer",
        issuer_inputs,
        extra_basis=unattributed_amount,
        excluded_symbols=excluded_symbols,
        excluded_amount=excluded_amount,
        nav=nav,
        top_n=params.top_n,
    )
    if conc_issuer.hhi_is_lower_bound:
        notes.append(tr(MESSAGES["note.issuer_lower_bound"], lang))
    notes.append(tr(MESSAGES["note.direct_currency"], lang))

    cash_in_funds = sum(ln.exposure for ln in lines if ln.asset_class == CASH_LIKE and ln.via_fund)
    cash_eq = cash_base + cash_position_total + cash_like_funds + cash_in_funds

    evaluated = [o for o in option_rows if o.status == "evaluated"]
    not_eval = [o for o in option_rows if o.status != "evaluated"]
    expiries = [o.expiry for o in option_rows if o.expiry is not None and o.expiry >= as_of]
    nearest = min(expiries) if expiries else None
    options = OptionsSummary(
        delta_adjusted_exposure_base=sum(o.delta_notional_base or 0.0 for o in evaluated),
        short_option_notional_base=sum(
            abs(o.notional_base) for o in option_rows if o.quantity < 0 and o.notional_base
        ),
        nearest_expiry=nearest,
        nearest_days_to_expiry=(nearest - as_of).days if nearest else None,
        n_options=len(option_rows),
        n_not_evaluated=len(not_eval),
        not_evaluated_weight=sum(abs(o.market_value_base) for o in not_eval) / nav,
        lines=option_rows,
    )

    issues.items.sort(key=lambda i: (i.code, i.subjects, i.message))
    return ExposureReport(
        as_of=as_of,
        base_currency=base_ccy,
        net_liquidation=nav,
        cash_base=cash_base,
        cash_like_funds_base=cash_like_funds,
        cash_in_funds_base=cash_in_funds,
        cash_and_equivalents_base=cash_eq,
        cash_and_equivalents_weight=cash_eq / nav,
        margin_debt_base=max(0.0, -cash_base),
        # Cash rows that arrive as positions are broker cash: not leverage.
        gross_exposure_base=gross,
        gross_leverage=gross / nav,
        net_exposure_base=net,
        net_leverage=net / nav,
        risky_gross_exposure_base=risky_gross,
        reconciliation_gap_base=gap,
        breakdowns={dim: breakdowns[dim] for dim in DIMENSIONS},
        funds=sorted(funds, key=lambda f: f.symbol),
        concentration_holding=conc_holding,
        concentration_issuer=conc_issuer,
        options=options,
        positions=position_rows,
        issues=issues.items,
        notes=notes,
        params=params,
    )


def _fmt_factor(x: float) -> str:
    """3.0 -> '3', -1.5 -> '-1.5'."""
    return f"{x:g}"


def _stated_leverage(si: SecurityInfo | None) -> float | None:
    """The classification's stated daily-reset factor, if it is a usable number."""
    if si is None or not _finite(si.leverage) or si.leverage == 0.0:
        return None
    return si.leverage


def _fund_leverage(sym: str, si: SecurityInfo | None, configured: Mapping[str, float]) -> float:
    """Leverage factor of a fund: the configured one, else the stated one, else 1."""
    if sym in configured:
        return configured[sym]
    stated = _stated_leverage(si)
    return stated if stated is not None else 1.0


def _looks_leveraged(si: SecurityInfo | None) -> bool:
    if si is None:
        return False
    if (si.fund_category or "").strip().lower().startswith("trading"):
        return True
    return bool(_LEVERAGE_NAME_RE.search((si.name or "").upper()))


# -- line builders ------------------------------------------------------------------------


def _cash_line(source: str, amount: float, ccy: str) -> _Line:
    na = NOT_APPLICABLE_PREFIX + CASH_LIKE
    return _Line(
        source=source,
        exposure=amount,
        asset_class=CASH_LIKE,
        keys={"sector": na, "industry": na, "country": na, "currency": ccy},
    )


def _direct_line(
    sym: str, v: float, si: SecurityInfo | None, ic: AssetClass | None, listing_ccy: str
) -> _Line:
    cls = _report_class(si.asset_class if si else None)
    if cls is None and si is not None and (si.quote_type or "").upper() == "EQUITY":
        cls = EQUITY
    cls = cls or _class_from_instrument(ic) or UNCLASSIFIED
    keys: dict[str, str] = {}
    values = {
        "sector": si.sector if si else None,
        "industry": si.industry if si else None,
        "country": _upper(si.country) if si else None,
        "currency": _upper(si.currency if si else None) or listing_ccy,
    }
    for dim in _SUB_DIMENSIONS:
        if not _applicable(dim, cls):
            keys[dim] = NOT_APPLICABLE_PREFIX + cls
        else:
            keys[dim] = (values[dim] or "").strip() or UNCLASSIFIED
    return _Line(
        source=sym,
        exposure=v,
        asset_class=cls,
        keys=keys,
        taxonomy=(si.taxonomy if si and si.sector and cls in (EQUITY, UNCLASSIFIED) else None),
        is_name=True,
        strong_ids=_strong_ids(
            sym, si.cik if si else None, si.cusip if si else None, si.isin if si else None
        ),
        name_id=_name_key(si.name if si else None),
        label=(si.name if si and si.name else sym),
        ticker=sym,
        cik=si.cik if si else None,
    )


def _single_asset_line(
    fund: str, v: float, fund_cls: str, si: SecurityInfo | None, listing_ccy: str
) -> _Line:
    """A fund that holds one commodity or crypto asset, as one exposure line."""
    keys: dict[str, str] = {
        dim: NOT_APPLICABLE_PREFIX + fund_cls for dim in _SUB_DIMENSIONS if dim != "currency"
    }
    keys["currency"] = _upper(si.currency if si else None) or listing_ccy
    ids = _strong_ids(
        fund, si.cik if si else None, si.cusip if si else None, si.isin if si else None
    )
    kind = (si.asset_class or "").strip().lower() if si else ""
    if kind.startswith("commodity:") and kind != "commodity:broad":
        ids.add(ASSET_ID_PREFIX + kind)  # trusts on the same commodity are one line
    return _Line(
        source=fund,
        exposure=v,
        asset_class=fund_cls,
        keys=keys,
        is_name=True,
        strong_ids=ids,
        label=(si.name if si and si.name else fund),
        ticker=fund,
        cik=si.cik if si else None,
    )


def _residual_line(fund: str, v: float, fund_cls: str, si: SecurityInfo | None) -> _Line:
    """The part of a fund that is not looked through."""
    keys: dict[str, str] = {}
    hints: dict[str, str | None] = {
        "sector": (si.sector or si.fund_category) if si else None,
        "industry": si.industry if si else None,
        "country": _upper(si.country) if si else None,
        "currency": _upper(si.currency) if si else None,
    }
    for dim in _SUB_DIMENSIONS:
        if fund_cls != UNCLASSIFIED and not _applicable(dim, fund_cls):
            keys[dim] = NOT_APPLICABLE_PREFIX + fund_cls
        else:
            keys[dim] = UNATTRIBUTED_PREFIX + fund
    return _Line(source=fund, exposure=v, asset_class=fund_cls, keys=keys, hints=hints)


def _look_through(
    fund: str,
    v: float,
    fund_cls: str,
    si: SecurityInfo | None,
    hs: HoldingsSnapshot,
    info_by: Mapping[str, SecurityInfo],
    cash_like_set: set[str],
    as_of: date,
    params: ExposureParams,
    issues: _Issues,
) -> tuple[list[_Line], FundLookThrough]:
    # Securities-lending collateral is offset by a liability: not a holding.
    held = [h for h in hs.holdings if not h.is_collateral]
    valid: list[Holding] = [h for h in held if _finite(h.weight)]
    n_invalid = len(held) - len(valid)
    if n_invalid:
        issues.add(
            "holdings_invalid",
            Flag.PARTIAL,
            [fund],
            None,
            "issue.holdings_invalid",
            fund=fund,
            n=n_invalid,
        )
    raw_sum = sum(h.weight for h in valid)
    # Weights relative to net assets (such as N-PORT ``pctVal``) are renormalised
    # by the sum of the long weights: with shorts or borrowing, the long weights
    # of a fund can add up to more than 100%.
    long_sum = sum(h.weight for h in valid if h.weight > 0)
    scale = 1.0
    if long_sum > 1.0 + params.holdings_sum_tolerance:
        scale = 1.0 / long_sum
        issues.add(
            "holdings_scaled",
            Flag.ESTIMATED,
            [fund],
            v,
            "issue.holdings_scaled",
            fund=fund,
            raw=fmt_pct(long_sum),
        )
    coverage = raw_sum * scale
    flags: list[Flag] = sorted(set(hs.provenance.flags))
    provider_partial = Flag.PARTIAL in flags

    lines: list[_Line] = []
    derivatives = 0.0
    inherited = 0.0
    from_country = 0.0
    by_name = 0.0
    nested: list[str] = []
    nested_amount = 0.0
    ordered = sorted(enumerate(valid), key=lambda iw: (-abs(iw[1].weight), iw[1].name, iw[0]))
    for idx, h in ordered:
        e = v * h.weight * scale
        ticker = _upper(h.ticker)
        hi = info_by.get(ticker) if ticker else None
        cat = _holding_category(h.asset_category)
        if cat is None and hi is not None:
            cat = _report_class(hi.asset_class)
            if cat is None and (hi.quote_type or "").upper() == "EQUITY":
                cat = EQUITY
        if cat is None and ticker in cash_like_set:
            cat = CASH_LIKE
        if cat is None:
            cat = fund_cls
            inherited += abs(e)

        if cat == DERIVATIVES_BUCKET:
            derivatives += e
            lines.append(
                _Line(
                    source=fund,
                    exposure=e,
                    asset_class=DERIVATIVES_BUCKET,
                    keys=dict.fromkeys(_SUB_DIMENSIONS, DERIVATIVES_BUCKET),
                    in_issuer_basis=True,
                    via_fund=True,
                )
            )
            continue
        if cat == CASH_LIKE:
            ccy = _upper(h.currency) or _upper(hi.currency if hi else None) or UNCLASSIFIED
            line = _cash_line(fund, e, ccy)
            line.via_fund = True
            lines.append(line)
            continue
        if hi is not None and hi.is_fund and ticker:
            # A fund inside a fund: classified as a whole, not looked through again.
            nested.append(ticker)
            nested_amount += abs(e)
            nested_line = _residual_line(ticker, e, cat, hi)
            nested_line.source = fund
            nested_line.in_issuer_basis = True
            nested_line.via_fund = True
            lines.append(nested_line)
            continue

        country = _upper(h.country) or _upper(hi.country if hi else None)
        ccy = _upper(h.currency) or _upper(hi.currency if hi else None)
        if ccy is None and country in COUNTRY_CURRENCY:
            ccy = COUNTRY_CURRENCY[country]
            from_country += abs(e)
        if hi is not None and hi.sector:
            sector, taxonomy = hi.sector, hi.taxonomy
        elif h.sector:
            sector, taxonomy = h.sector, hs.provenance.source
        else:
            sector, taxonomy = None, None
        values = {
            "sector": sector,
            "industry": hi.industry if hi else None,
            "country": country,
            "currency": ccy,
        }
        keys = {
            dim: (
                NOT_APPLICABLE_PREFIX + cat
                if not _applicable(dim, cat)
                else ((values[dim] or "").strip() or UNCLASSIFIED)
            )
            for dim in _SUB_DIMENSIONS
        }
        ids = _strong_ids(
            ticker,
            hi.cik if hi else None,
            h.cusip or (hi.cusip if hi else None),
            h.isin or (hi.isin if hi else None),
            h.lei,
        )
        name_id = _name_key(h.name)
        if not ids:
            by_name += abs(e)
        lines.append(
            _Line(
                source=fund,
                exposure=e,
                asset_class=cat,
                keys=keys,
                taxonomy=taxonomy if sector and cat in (EQUITY, UNCLASSIFIED) else None,
                is_name=True,
                via_fund=True,
                strong_ids=ids if (ids or name_id) else {f"line:{fund}:{idx}"},
                name_id=name_id,
                label=h.name,
                ticker=ticker,
                cik=hi.cik if hi else None,
            )
        )

    residual = v * (1.0 - coverage)
    if abs(residual) > 0:
        res_line = _residual_line(fund, residual, fund_cls, si)
        res_line.in_issuer_basis = True
        lines.append(res_line)

    age = (as_of - hs.as_of).days
    stale = age > params.holdings_max_age_days or Flag.STALE in flags
    # The provider knows when it returned only the top N lines, whatever they add up to.
    partial = coverage < params.full_coverage_threshold or (provider_partial and coverage < 1.0)
    if partial and Flag.PARTIAL not in flags:
        flags.append(Flag.PARTIAL)
    if stale and Flag.STALE not in flags:
        flags.append(Flag.STALE)
    flags = sorted(set(flags))

    if partial:
        issues.add(
            "holdings_partial",
            Flag.PARTIAL,
            [fund],
            residual,
            "issue.holdings_partial",
            fund=fund,
            coverage=fmt_pct(coverage),
        )
    if stale:
        issues.add(
            "holdings_stale",
            Flag.STALE,
            [fund],
            v,
            "issue.holdings_stale",
            fund=fund,
            holdings_as_of=hs.as_of.isoformat(),
            days=age,
        )
    for flag in flags:
        if flag not in (Flag.PARTIAL, Flag.STALE):
            issues.add(
                f"holdings_{flag.value}",
                flag,
                [fund],
                v,
                "issue.holdings_flagged",
                fund=fund,
                flag=flag.value,
            )
    if derivatives:
        issues.add(
            "derivatives_in_fund",
            Flag.PARTIAL,
            [fund],
            derivatives,
            "issue.derivatives_in_fund",
            fund=fund,
        )
    if nested:
        issues.add(
            "nested_fund",
            Flag.PARTIAL,
            [fund, *nested],
            nested_amount,
            "issue.nested_fund",
            fund=fund,
            symbols=_join(nested),
        )
    if inherited:
        issues.add(
            "asset_class_inherited",
            Flag.ESTIMATED,
            [fund],
            inherited,
            "issue.asset_class_inherited",
            fund=fund,
        )
    if from_country:
        issues.add(
            "currency_from_country",
            Flag.ESTIMATED,
            [fund],
            from_country,
            "issue.currency_from_country",
            fund=fund,
        )
    if by_name:
        issues.add(
            "issuer_by_name",
            Flag.ESTIMATED,
            [fund],
            by_name,
            "issue.issuer_by_name",
            fund=fund,
        )

    row = FundLookThrough(
        symbol=fund,
        exposure_base=v,
        weight=v / issues.nav,
        status="partial" if partial else "full",
        coverage=coverage,
        raw_weight_sum=raw_sum,
        n_holdings=len(valid),
        holdings_as_of=hs.as_of,
        age_days=age,
        stale=stale,
        source=hs.provenance.source,
        unattributed_base=residual,
        derivatives_base=derivatives,
        flags=flags,
    )
    return lines, row


# -- breakdowns -------------------------------------------------------------------------------


def _bucket_label(key: str, dim: Dimension, lang: str) -> str:
    if key == UNCLASSIFIED:
        return tr(MESSAGES["label.unclassified"], lang)
    if key == DERIVATIVES_BUCKET:
        return tr(MESSAGES["label.derivatives"], lang)
    if key.startswith(UNATTRIBUTED_PREFIX):
        return tr(MESSAGES["label.unattributed"], lang, fund=key[len(UNATTRIBUTED_PREFIX) :])
    if key.startswith(NOT_APPLICABLE_PREFIX):
        cls = key[len(NOT_APPLICABLE_PREFIX) :]
        return tr(MESSAGES["label.not_applicable"], lang, cls=_label_for_class(cls, lang))
    if dim == "asset_class":
        return _label_for_class(key, lang)
    return key


def _breakdown(dim: Dimension, lines: list[_Line], nav: float, lang: str) -> Breakdown:
    amounts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    hints: dict[str, str | None] = {}
    taxonomies: set[str] = set()
    for ln in lines:
        key = ln.asset_class if dim == "asset_class" else ln.keys[dim]
        amounts[key][ln.source] += ln.exposure
        if key.startswith(UNATTRIBUTED_PREFIX) and dim != "asset_class":
            hints.setdefault(key, ln.hints.get(dim))
        if (
            dim in ("sector", "industry")
            and ln.taxonomy
            and not key.startswith((UNCLASSIFIED, UNATTRIBUTED_PREFIX, NOT_APPLICABLE_PREFIX))
        ):
            taxonomies.add(ln.taxonomy)
    amounts.setdefault(UNCLASSIFIED, defaultdict(float))
    buckets: list[Bucket] = []
    for key, contrib in amounts.items():
        total = sum(contrib.values())
        contributors = sorted(
            (
                Contribution(symbol=s, exposure_base=a, weight=a / nav)
                for s, a in contrib.items()
                if a != 0.0
            ),
            key=lambda c: (-abs(c.exposure_base), c.symbol),
        )
        buckets.append(
            Bucket(
                key=key,
                label=_bucket_label(key, dim, lang),
                exposure_base=total,
                weight=total / nav,
                hint=hints.get(key),
                contributors=contributors,
            )
        )
    buckets.sort(key=lambda b: (-abs(b.exposure_base), b.key))
    return Breakdown(
        dimension=dim,
        buckets=buckets,
        total_weight=sum(b.weight for b in buckets),
        unclassified_weight=sum(
            b.weight for b in buckets if b.key in (UNCLASSIFIED, DERIVATIVES_BUCKET)
        ),
        unattributed_weight=sum(b.weight for b in buckets if b.key.startswith(UNATTRIBUTED_PREFIX)),
        taxonomies=sorted(taxonomies),
    )


# -- concentration ------------------------------------------------------------------------------


@dataclass
class _ConcInput:
    id: str
    label: str
    exposure: float
    symbols: list[str]
    direct: float
    look_through: float


class _IssuerSets:
    """Union-find over issuer identifiers that remembers the CIKs of each group."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.ciks: dict[str, set[str]] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
            self.ciks[x] = {x} if x.startswith("cik:") else set()
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:  # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str, *, unless_cik_conflict: bool = False) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        ca, cb = self.ciks[ra], self.ciks[rb]
        if unless_cik_conflict and ca and cb and not (ca & cb):
            return
        keep, drop = min(ra, rb), max(ra, rb)
        self.parent[drop] = keep
        self.ciks[keep] = ca | cb
        del self.ciks[drop]


def _issuers(lines: list[_Line]) -> tuple[list[_ConcInput], float]:
    """Merge name lines into issuers; return them and the unattributed amount.

    Lines sharing any strong identifier (ticker, CIK, LEI, CUSIP issuer
    prefix, ISIN) are one issuer. Normalised issuer names then join groups too, unless
    both groups carry CIKs and the CIKs differ."""
    names = [ln for ln in lines if ln.is_name and ln.asset_class != CASH_LIKE]
    unattributed = sum(
        abs(ln.exposure) for ln in lines if ln.in_issuer_basis and ln.asset_class != CASH_LIKE
    )
    sets = _IssuerSets()

    def anchor(ln: _Line) -> str:
        return min(ln.strong_ids) if ln.strong_ids else f"name:{ln.name_id}"

    for ln in names:
        ids = sorted(ln.strong_ids) or [anchor(ln)]
        for i in ids:
            sets.union(ids[0], i)
    by_name: dict[str, list[str]] = defaultdict(list)
    for ln in names:
        if ln.name_id:
            by_name[ln.name_id].append(anchor(ln))
    for _name, anchors in sorted(by_name.items()):
        for other in anchors[1:]:
            sets.union(anchors[0], other, unless_cik_conflict=True)

    groups: dict[str, list[_Line]] = defaultdict(list)
    for ln in names:
        groups[sets.find(anchor(ln))].append(ln)
    ids_by_root: dict[str, set[str]] = defaultdict(set)
    for i in list(sets.parent):
        ids_by_root[sets.find(i)].add(i)

    out: list[_ConcInput] = []
    for root, members in groups.items():
        best = _best_id(ids_by_root[root])
        exposure = sum(m.exposure for m in members)
        direct = sum(m.exposure for m in members if not m.via_fund)
        pool = [m for m in members if not m.via_fund and m.label] or members
        label_line = sorted(pool, key=lambda m: (-abs(m.exposure), m.label or ""))[0]
        out.append(
            _ConcInput(
                id=best,
                label=label_line.label or best,
                exposure=exposure,
                symbols=sorted({m.ticker for m in members if m.ticker}),
                direct=direct,
                look_through=exposure - direct,
            )
        )
    return out, unattributed


def _concentration(
    level: Literal["holding", "issuer"],
    items: list[_ConcInput],
    *,
    extra_basis: float,
    excluded_symbols: list[str],
    excluded_amount: float,
    nav: float,
    top_n: int,
) -> Concentration:
    items = [i for i in items if abs(i.exposure) > 0]
    items.sort(key=lambda i: (-abs(i.exposure), i.id))
    basis = sum(abs(i.exposure) for i in items) + extra_basis
    lines = [
        ConcentrationLine(
            id=i.id,
            label=i.label,
            symbols=i.symbols,
            exposure_base=i.exposure,
            weight=i.exposure / nav,
            share=abs(i.exposure) / basis,
            direct_base=i.direct,
            look_through_base=i.look_through,
        )
        for i in items
    ]
    if not lines or basis <= 0:
        return Concentration(
            level=level,
            basis_base=basis,
            n_lines=0,
            hhi=None,
            effective_n=None,
            top1_share=None,
            top5_share=None,
            largest_id=None,
            largest_label=None,
            largest_weight=None,
            top5_weight=None,
            lines=[],
            excluded_weight=excluded_amount / nav,
            excluded_symbols=sorted(excluded_symbols),
            unattributed_weight=extra_basis / nav,
            hhi_is_lower_bound=extra_basis > 0,
        )
    hhi = sum(ln.share**2 for ln in lines)
    return Concentration(
        level=level,
        basis_base=basis,
        n_lines=len(lines),
        hhi=hhi,
        effective_n=1.0 / hhi,
        top1_share=lines[0].share,
        top5_share=sum(ln.share for ln in lines[:5]),
        largest_id=lines[0].id,
        largest_label=lines[0].label,
        largest_weight=lines[0].weight,
        top5_weight=sum(abs(ln.weight) for ln in lines[:5]),
        lines=lines[:top_n],
        excluded_weight=excluded_amount / nav,
        excluded_symbols=sorted(excluded_symbols),
        unattributed_weight=extra_basis / nav,
        hhi_is_lower_bound=extra_basis > 0,
    )


# -- option issues -------------------------------------------------------------------------------


def _option_issues(
    rows: list[OptionExposure],
    inputs_by: Mapping[str, OptionMarketInputs],
    as_of: date,
    issues: _Issues,
    notes: list[str],
    lang: str,
    mark_iv_tried: bool,
) -> None:
    if not rows:
        return
    notes.append(tr(MESSAGES["note.options_model"], lang))
    by_reason: dict[str, list[OptionExposure]] = defaultdict(list)
    for o in rows:
        if o.status != "evaluated":
            by_reason[o.reason or "no_vol"].append(o)
    for reason in sorted(by_reason):
        group = by_reason[reason]
        issues.add(
            f"option_{reason}",
            Flag.MISSING,
            [o.key for o in group],
            sum(abs(o.market_value_base) for o in group),
            "issue.option_not_evaluated",
            symbols=_join(o.key for o in group),
            reason=tr(MESSAGES[f"reason.{reason}"], lang),
        )
    evaluated = [o for o in rows if o.status == "evaluated"]
    fallback: dict[str, list[OptionExposure]] = defaultdict(list)
    for o in evaluated:
        if o.vol_source != "mark_implied" and o.vol_source is not None:
            fallback[o.vol_source].append(o)
    for source in sorted(fallback):
        group = fallback[source]
        issues.add(
            "option_vol_fallback",
            Flag.ESTIMATED,
            [o.key for o in group],
            sum(abs(o.delta_notional_base or 0.0) for o in group),
            "issue.option_vol_fallback" if mark_iv_tried else "issue.option_vol_supplied",
            symbols=_join(o.key for o in group),
            source=source,
        )
    assumed = [o for o in rows if o.rate_assumed and o.rate is not None]
    if assumed:
        issues.add(
            "option_rate_assumed",
            Flag.ESTIMATED,
            [o.key for o in assumed],
            sum(abs(o.delta_notional_base or 0.0) for o in assumed),
            "issue.option_rate_assumed",
            symbols=_join(o.key for o in assumed),
            rate=fmt_pct(assumed[0].rate or 0.0, 2),
        )
    from_pos = [o for o in rows if o.spot_source == "position_mark"]
    if from_pos:
        issues.add(
            "option_spot_from_position",
            None,
            [o.key for o in from_pos],
            sum(abs(o.delta_notional_base or 0.0) for o in from_pos),
            "issue.option_spot_from_position",
            symbols=_join(o.key for o in from_pos),
        )
    expired = [o for o in rows if o.expiry is not None and o.expiry < as_of]
    if expired:
        issues.add(
            "option_expired",
            Flag.STALE,
            [o.key for o in expired],
            sum(abs(o.market_value_base) for o in expired),
            "issue.option_expired",
            symbols=_join(o.key for o in expired),
            as_of=as_of.isoformat(),
        )
    underlyings = sorted({o.underlying for o in rows})
    for und in underlyings:
        inp = inputs_by.get(und)
        if inp is None:
            continue
        used = [o for o in evaluated if o.underlying == und]
        for flag in sorted(set(inp.flags)):
            issues.add(
                f"option_inputs_{flag.value}",
                flag,
                [und],
                sum(abs(o.delta_notional_base or 0.0) for o in used),
                "issue.option_inputs_flagged",
                underlying=und,
                flag=flag.value,
            )
