"""Margin and liquidity housekeeping checks.

Rules and test cases: ``data/research/housekeeping-rules.md`` sections 5 and 9.

IBKR's Flex reports carry no margin values at all (research 5.1, corrected
after cross-check): excess liquidity, maintenance margin, SMA, look-ahead and
post-expiration values come only from TWS / Client Portal; CSV imports carry
none either. The not-evaluated text names the statement's source.
These checks read them from ``AccountSummary`` and ``HousekeepingExtras.margin``
and never estimate one that is missing: the check is then recorded as not
evaluated, with the reason.

Checks (research ids in brackets):

* ``margin.cushion`` [MG-1, MG-1b]: excess liquidity as a share of net
  liquidation (IBKR's ``Cushion``), plus the uniform drop in long stock that
  would bring excess liquidity to zero. Cushion bands: ``info`` below
  ``info_below`` (30%), ``warning`` below ``ReviewConfig.margin_cushion_warning``,
  ``critical`` below ``ReviewConfig.margin_cushion_critical`` or when excess
  liquidity is zero or less. Price-shock bands: ``warning`` below 20%,
  ``critical`` below 10%. All bounds are strict ``<``.
* ``margin.leverage`` [MG-2]: gross position value / net liquidation;
  ``info`` above 1.2, ``warning`` above 1.5, ``critical`` above 2.0. Gross
  position value is the broker's figure, else the sum of absolute position
  values of the same statement (the same definition, not an estimate).
* ``margin.sma`` [MG-3]: negative SMA. ``warning``; ``critical`` when the value
  was observed within an hour of IBKR's end-of-day check (15:50 ET) or later
  in the session.
* ``margin.look_ahead`` [MG-4]: negative look-ahead excess liquidity.
  ``warning``. (The post-expiry half of MG-4 is ``options.post_expiry_margin``.)
* ``margin.day_trades`` [MG-5]: the broker's day-trade count when it supplies
  one other than -1 (unlimited). ``info``. Accounts carried by IBKR entities
  outside the US and UK are not subject to the rule and are skipped.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import datetime, time, timedelta

from ...findings.models import Severity
from ...i18n import Text, fmt_pct, join_sentences
from .base import (
    EXCHANGE_TZ,
    CheckFamily,
    CheckOutput,
    HousekeepingContext,
    NotEvaluatedReason,
    register_check,
)
from .runner import account_kind, calendar, extras_of, is_linear, money

CHECK_CUSHION = "margin.cushion"
CHECK_LEVERAGE = "margin.leverage"
CHECK_SMA = "margin.sma"
CHECK_LOOK_AHEAD = "margin.look_ahead"
CHECK_DAY_TRADES = "margin.day_trades"

SMA_CHECK_TIME = time(15, 50)  # IBKR starts its end-of-day SMA check around 15:50 ET
MARKET_CLOSE = time(16, 0)
_EPS = 1e-9

# IBKR entities whose accounts are subject to the FINRA pattern-day-trader rule
# (IBKR FAQ, research 5.5): IB LLC and IB UK. Matched on the letters of Flex
# ``AccountInformation.ibEntity``, upper case, e.g. "IBLLC-US" -> "IBLLCUS".
_PDT_ENTITY_PREFIXES = ("IBLLC", "IBUK")


def _band(value: float, critical: float, warning: float, info: float | None) -> Severity | None:
    """Severity for a "lower is worse" metric with strict ``<`` bounds."""
    if value < critical:
        return Severity.CRITICAL
    if value < warning:
        return Severity.WARNING
    if info is not None and value < info:
        return Severity.INFO
    return None


def _worst(*values: Severity | None) -> Severity | None:
    found = [v for v in values if v is not None]
    return max(found, key=lambda s: s.rank) if found else None


def _missing(ctx: HousekeepingContext, check_id: str, what: str) -> CheckOutput:
    return ctx.not_evaluated(
        check_id,
        NotEvaluatedReason.MISSING_DATA,
        ctx.tr(MESSAGES["ne.missing"], what=ctx.tr(MESSAGES[f"what.{what}"]))
        + " "
        + ctx.tr(MESSAGES[_source_key(ctx.snapshot.source)])
        + " "
        + ctx.tr(MESSAGES["ne.no_estimate"]),
        detail={"missing": what, "broker_source": ctx.snapshot.source},
    )


def _source_key(source: str) -> str:
    """Message naming why the statement's source has no margin values."""
    if source.startswith("ibkr_flex"):
        return "src.ibkr_flex"
    if source == "csv":
        return "src.csv"
    return "src.other"


def _source_note(ctx: HousekeepingContext) -> list[str]:
    m = extras_of(ctx).margin
    if m.observed_at is None:
        return []
    when = m.observed_at.astimezone(EXCHANGE_TZ).strftime("%Y-%m-%d %H:%M")
    return [ctx.tr(MESSAGES["a.observed"], when=when, source=m.source or "?")]


# -- MG-1 cushion -----------------------------------------------------------------


@register_check(
    CHECK_CUSHION,
    family=CheckFamily.MARGIN,
    research_ids=("MG-1", "MG-1b"),
    params={
        "info_below": 0.30,
        "shock_warning_below": 0.20,
        "shock_critical_below": 0.10,
        "maintenance_rate": 0.25,
    },
    description={"en": "Margin cushion", "zh": "保证金缓冲"},
)
def check_cushion(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    summary = ctx.snapshot.summary
    el = summary.excess_liquidity
    if el is None:
        yield _missing(ctx, CHECK_CUSHION, "excess_liquidity")
        return
    nlv = summary.net_liquidation
    base = ctx.snapshot.base_currency
    if nlv <= 0 and el > 0:
        yield ctx.not_evaluated(
            CHECK_CUSHION,
            NotEvaluatedReason.NOT_APPLICABLE,
            ctx.tr(MESSAGES["ne.nlv"]),
            detail={"net_liquidation": nlv},
        )
        return
    info_below = ctx.param(CHECK_CUSHION, "info_below")
    warn_below = ctx.review.margin_cushion_warning
    crit_below = ctx.review.margin_cushion_critical
    maint = ctx.param(CHECK_CUSHION, "maintenance_rate")
    shock_warn = ctx.param(CHECK_CUSHION, "shock_warning_below")
    shock_crit = ctx.param(CHECK_CUSHION, "shock_critical_below")

    cushion = el / nlv if nlv > 0 else None
    if el <= 0:
        sev_cushion: Severity | None = Severity.CRITICAL
    else:
        sev_cushion = _band(cushion or 0.0, crit_below, warn_below, info_below)
    long_stock = sum(
        p.market_value_base
        for p in ctx.snapshot.positions
        if is_linear(p) and p.market_value_base > 0
    )
    shock = None
    if el > 0 and long_stock > 0 and maint < 1:
        shock = el / (long_stock * (1 - maint))
    sev_shock = _band(shock, shock_crit, shock_warn, None) if shock is not None else None
    severity = _worst(sev_cushion, sev_shock)
    if severity is None:
        return

    parts: list[str] = []
    if el <= 0:
        title = ctx.tr(MESSAGES["mg1.title.negative"], el=money(el, base))
        parts.append(ctx.tr(MESSAGES["mg1.body.negative"], el=money(el, base)))
    else:
        title = ctx.tr(MESSAGES["mg1.title"], pct=fmt_pct(cushion or 0.0))
        parts.append(
            ctx.tr(
                MESSAGES["mg1.body"],
                el=money(el, base),
                pct=fmt_pct(cushion or 0.0),
                nlv=money(nlv, base),
            )
        )
    notes = _source_note(ctx)
    if shock is not None:
        parts.append(ctx.tr(MESSAGES["mg1.shock"], drop=fmt_pct(shock)))
        notes.append(ctx.tr(MESSAGES["a.shock"], rate=fmt_pct(maint, 0)))
    parts.append(ctx.tr(MESSAGES["mg1.ibkr"]))
    yield ctx.result(
        CHECK_CUSHION,
        severity=severity,
        title=title,
        body=join_sentences(parts, ctx.language),
        facts={
            "excess_liquidity": el,
            "net_liquidation": nlv,
            "cushion": round(cushion, 6) if cushion is not None else None,
            "cushion_severity": sev_cushion,
            "long_stock_value": round(long_stock, 2),
            "maintenance_rate": maint,
            "price_drop_to_zero_excess": round(shock, 6) if shock is not None else None,
            "price_drop_severity": sev_shock,
            "bands": {
                "info_below": info_below,
                "warning_below": warn_below,
                "critical_below": crit_below,
                "shock_warning_below": shock_warn,
                "shock_critical_below": shock_crit,
            },
            "source": extras_of(ctx).margin.source or "broker",
        },
        assumptions=notes,
        dedupe_key=f"{CHECK_CUSHION}:{ctx.account_id}",
    )


# -- MG-2 leverage ----------------------------------------------------------------


@register_check(
    CHECK_LEVERAGE,
    family=CheckFamily.MARGIN,
    research_ids=("MG-2",),
    params={"info_above": 1.2, "warning_above": 1.5, "critical_above": 2.0},
    description={"en": "Leverage", "zh": "杠杆"},
)
def check_leverage(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    summary = ctx.snapshot.summary
    nlv = summary.net_liquidation
    base = ctx.snapshot.base_currency
    if nlv <= 0:
        yield ctx.not_evaluated(
            CHECK_LEVERAGE,
            NotEvaluatedReason.NOT_APPLICABLE,
            ctx.tr(MESSAGES["ne.nlv"]),
            detail={"net_liquidation": nlv},
        )
        return
    if summary.gross_position_value is not None:
        gpv, source = float(summary.gross_position_value), "broker"
    else:
        gpv = sum(abs(p.market_value_base) for p in ctx.snapshot.positions)
        source = "positions"
    leverage = gpv / nlv
    info = ctx.param(CHECK_LEVERAGE, "info_above")
    warn = ctx.param(CHECK_LEVERAGE, "warning_above")
    crit = ctx.param(CHECK_LEVERAGE, "critical_above")
    if leverage > crit:
        severity = Severity.CRITICAL
    elif leverage > warn:
        severity = Severity.WARNING
    elif leverage > info:
        severity = Severity.INFO
    else:
        return
    lev_text = f"{leverage:.2f}"
    yield ctx.result(
        CHECK_LEVERAGE,
        severity=severity,
        title=ctx.tr(MESSAGES["mg2.title"], lev=lev_text),
        body=ctx.tr(MESSAGES["mg2.body"], lev=lev_text, gpv=money(gpv, base), nlv=money(nlv, base)),
        facts={
            "gross_position_value": round(gpv, 2),
            "gross_position_value_source": source,
            "net_liquidation": nlv,
            "leverage": round(leverage, 4),
            "bands": {"info_above": info, "warning_above": warn, "critical_above": crit},
        },
        dedupe_key=f"{CHECK_LEVERAGE}:{ctx.account_id}",
    )


# -- MG-3 SMA ---------------------------------------------------------------------


@register_check(
    CHECK_SMA,
    family=CheckFamily.MARGIN,
    research_ids=("MG-3",),
    params={"critical_window_minutes": 60},
    description={"en": "Negative SMA", "zh": "SMA 为负"},
)
def check_sma(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    margin = extras_of(ctx).margin
    if margin.sma is None:
        if account_kind(ctx) in ("cash", "ira_cash"):
            yield ctx.not_evaluated(
                CHECK_SMA, NotEvaluatedReason.NOT_APPLICABLE, ctx.tr(MESSAGES["ne.sma_cash"])
            )
        else:
            yield _missing(ctx, CHECK_SMA, "sma")
        return
    if margin.sma >= 0:
        return
    base = ctx.snapshot.base_currency
    window = int(ctx.param(CHECK_SMA, "critical_window_minutes"))
    near_check = False
    if margin.observed_at is not None:
        local = margin.observed_at.astimezone(EXCHANGE_TZ)
        observed_day = local.date()
        start = (datetime.combine(observed_day, SMA_CHECK_TIME) - timedelta(minutes=window)).time()
        # Only a reading from the review day itself says how close today's check is.
        near_check = (
            observed_day == ctx.as_of
            and calendar(ctx).is_trading_day(observed_day)
            and start <= local.time() < MARKET_CLOSE
        )
    parts = [ctx.tr(MESSAGES["mg3.body"], sma=money(margin.sma, base))]
    if near_check:
        parts.append(ctx.tr(MESSAGES["mg3.near"]))
    yield ctx.result(
        CHECK_SMA,
        severity=Severity.CRITICAL if near_check else Severity.WARNING,
        title=ctx.tr(MESSAGES["mg3.title"], sma=money(margin.sma, base)),
        body=join_sentences(parts, ctx.language),
        facts={
            "sma": margin.sma,
            "observed_at": margin.observed_at,
            "near_end_of_day_check": near_check,
            "critical_window_minutes": window,
            "source": margin.source or "broker",
        },
        deadline=ctx.as_of,
        assumptions=_source_note(ctx),
        dedupe_key=f"{CHECK_SMA}:{ctx.account_id}",
    )


# -- MG-4 look-ahead --------------------------------------------------------------


@register_check(
    CHECK_LOOK_AHEAD,
    family=CheckFamily.MARGIN,
    research_ids=("MG-4",),
    description={"en": "Look-ahead margin deficit", "zh": "下一次保证金调整后的缺口"},
)
def check_look_ahead(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    margin = extras_of(ctx).margin
    value = margin.look_ahead_excess_liquidity
    if value is None:
        yield _missing(ctx, CHECK_LOOK_AHEAD, "look_ahead")
        return
    if value >= 0:
        return
    base = ctx.snapshot.base_currency
    yield ctx.result(
        CHECK_LOOK_AHEAD,
        severity=Severity.WARNING,
        title=ctx.tr(MESSAGES["mg4.title"], value=money(value, base)),
        body=ctx.tr(MESSAGES["mg4.body"], value=money(value, base)),
        facts={
            "look_ahead_excess_liquidity": value,
            "observed_at": margin.observed_at,
            "source": margin.source or "broker",
        },
        assumptions=_source_note(ctx),
        dedupe_key=f"{CHECK_LOOK_AHEAD}:{ctx.account_id}",
    )


# -- MG-5 day trades --------------------------------------------------------------


def pdt_entity(entity: str | None) -> bool | None:
    """Whether an IBKR entity's accounts are subject to the pattern-day-trader
    rule: True for IB LLC and IB UK, False for the other entities, ``None``
    when the entity is unknown."""
    if not entity:
        return None
    letters = re.sub(r"[^A-Z]", "", entity.upper())
    return letters.startswith(_PDT_ENTITY_PREFIXES)


@register_check(
    CHECK_DAY_TRADES,
    family=CheckFamily.MARGIN,
    research_ids=("MG-5",),
    description={"en": "Day-trading status", "zh": "日内交易状态"},
)
def check_day_trades(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    acct = extras_of(ctx).account
    margin = extras_of(ctx).margin
    if pdt_entity(acct.ib_entity) is False:
        yield ctx.not_evaluated(
            CHECK_DAY_TRADES,
            NotEvaluatedReason.NOT_APPLICABLE,
            ctx.tr(MESSAGES["ne.entity"], entity=acct.ib_entity or ""),
            detail={"ib_entity": acct.ib_entity},
        )
        return
    remaining = margin.day_trades_remaining
    if remaining is None:
        if account_kind(ctx) in ("cash", "ira_cash"):
            return  # cash accounts are not subject to the count
        yield _missing(ctx, CHECK_DAY_TRADES, "day_trades")
        return
    if remaining == -1:
        return  # unlimited
    yield ctx.result(
        CHECK_DAY_TRADES,
        severity=Severity.INFO,
        title=ctx.tr(MESSAGES["mg5.title"], n=remaining),
        body=ctx.tr(MESSAGES["mg5.body"], n=remaining),
        facts={
            "day_trades_remaining": remaining,
            "ib_entity": acct.ib_entity,
            "observed_at": margin.observed_at,
            "source": margin.source or "broker",
        },
        dedupe_key=f"{CHECK_DAY_TRADES}:{ctx.account_id}",
    )


# -- text -------------------------------------------------------------------------

MESSAGES: dict[str, Text] = {
    "what.excess_liquidity": {"en": "excess liquidity", "zh": "超额流动性（excess liquidity）"},
    "what.sma": {"en": "SMA", "zh": "特别备忘账户（SMA）"},
    "what.look_ahead": {
        "en": "look-ahead excess liquidity",
        "zh": "下一次调整后的超额流动性（look-ahead excess liquidity）",
    },
    "what.day_trades": {"en": "day-trade count", "zh": "日内交易次数"},
    "ne.missing": {
        "en": "Not checked: the broker data has no {what}.",
        "zh": "未检查：券商数据中没有{what}。",
    },
    "src.ibkr_flex": {
        "en": "IBKR's Flex reports do not include margin values; IBKR shows them only in TWS "
        "and Client Portal.",
        "zh": "IBKR 的 Flex 报表不包含保证金数据；IBKR 只在 TWS 和 Client Portal 中显示这些数据。",
    },
    "src.csv": {
        "en": "CSV imports do not include margin values.",
        "zh": "CSV 导入的数据不包含保证金数据。",
    },
    "src.other": {
        "en": "This broker source does not include margin values.",
        "zh": "这个券商数据来源不包含保证金数据。",
    },
    "ne.no_estimate": {
        "en": "The app does not estimate them.",
        "zh": "本应用不会估算这些数值。",
    },
    "ne.nlv": {
        "en": "Not checked: net liquidation is zero or negative, so a share of it is not "
        "meaningful.",
        "zh": "未检查：净清算价值为零或负数，按其比例计算没有意义。",
    },
    "ne.sma_cash": {
        "en": "Not checked: SMA applies to margin accounts; this is a cash account.",
        "zh": "未检查：SMA 只适用于保证金账户，此账户是现金账户。",
    },
    "ne.entity": {
        "en": "Not checked: accounts carried by {entity} are not subject to the US "
        "pattern-day-trader rule.",
        "zh": "未检查：由 {entity} 托管的账户不受美国 pattern day trader 规则约束。",
    },
    "a.observed": {
        "en": "Margin values as read at {when} ET (source: {source}).",
        "zh": "保证金数据读取于美东时间 {when}（来源：{source}）。",
    },
    "a.shock": {
        "en": "The price drop assumes every long stock and fund position falls by the same "
        "percentage and a {rate} maintenance rate. IBKR's house rates can be higher, which "
        "makes the real distance shorter.",
        "zh": "价格跌幅假设所有多头股票和基金持仓按相同比例下跌，维持保证金率为 {rate}。"
        "IBKR 的内部保证金率可能更高，实际距离会更短。",
    },
    "mg1.title": {
        "en": "Margin cushion is {pct} of net liquidation",
        "zh": "保证金缓冲占净清算价值的 {pct}",
    },
    "mg1.title.negative": {
        "en": "Excess liquidity is {el}: the account is below its maintenance margin",
        "zh": "超额流动性为 {el}：账户已低于维持保证金",
    },
    "mg1.body": {
        "en": "Excess liquidity is {el}, {pct} of your {nlv} account.",
        "zh": "超额流动性为 {el}，占你 {nlv} 账户的 {pct}。",
    },
    "mg1.body.negative": {
        "en": "Excess liquidity is {el}. When it is negative IBKR may start liquidating "
        "positions at any time.",
        "zh": "超额流动性为 {el}。超额流动性为负时，IBKR 随时可能开始强制平仓。",
    },
    "mg1.shock": {
        "en": "A {drop} drop in your stock holdings would bring excess liquidity to zero.",
        "zh": "你的股票持仓下跌 {drop} 就会让超额流动性归零。",
    },
    "mg1.ibkr": {
        "en": "IBKR liquidates automatically when excess liquidity turns negative, without a "
        "margin call.",
        "zh": "超额流动性转负时，IBKR 会自动强制平仓，不会先发追加保证金通知。",
    },
    "mg2.title": {
        "en": "Gross positions are {lev}× net liquidation",
        "zh": "总持仓是净清算价值的 {lev} 倍",
    },
    "mg2.body": {
        "en": "Gross positions are {lev}× your net liquidation value ({gpv} against {nlv}). "
        "A move in the holdings changes the account value by that multiple.",
        "zh": "总持仓是净清算价值的 {lev} 倍（{gpv} 对 {nlv}）。"
        "持仓的涨跌会按这个倍数影响账户价值。",
    },
    "mg3.title": {"en": "SMA is negative ({sma})", "zh": "SMA 为负（{sma}）"},
    "mg3.body": {
        "en": "The Special Memorandum Account (SMA) is {sma}. IBKR checks SMA at the end of "
        "the day, from about 15:50 ET, and liquidates positions if it is still negative "
        "(Reg T).",
        "zh": "特别备忘账户（SMA）为 {sma}。IBKR 在收盘前（约美东时间 15:50 起）检查 SMA，"
        "如果仍为负会强制平仓（Reg T）。",
    },
    "mg3.near": {
        "en": "The value was read close to that check, so there is little time left to act.",
        "zh": "该数值读取时已接近检查时间，留给你处理的时间不多。",
    },
    "mg4.title": {
        "en": "Excess liquidity at the next margin change would be {value}",
        "zh": "下一次保证金调整后的超额流动性将为 {value}",
    },
    "mg4.body": {
        "en": "The broker projects excess liquidity of {value} at the next margin change (for "
        "example the overnight requirement). If it is still negative then, IBKR may "
        "liquidate positions.",
        "zh": "券商预计下一次保证金调整（例如隔夜要求）后的超额流动性为 {value}。"
        "如果届时仍为负，IBKR 可能会强制平仓。",
    },
    "mg5.title": {
        "en": "{n} day trades left under your broker's current rules",
        "zh": "按券商当前规则，你还剩 {n} 次日内交易",
    },
    "mg5.body": {
        "en": "The broker reports {n} day trades remaining. FINRA replaced the pattern day "
        "trader count with intraday margin standards from 2026-06-04, and firms may phase "
        "the change in until 2027-10-20. IBKR moves accounts over one by one, so this count "
        "applies only until your account is migrated.",
        "zh": "券商显示你还剩 {n} 次日内交易。FINRA 自 2026-06-04 起以日内保证金标准取代了 "
        "pattern day trader 的次数限制，券商可在 2027-10-20 前逐步过渡。IBKR 按账户逐个迁移，"
        "所以这一次数只在你的账户迁移之前有效。",
    },
}
