"""Cash housekeeping checks: idle cash, borrowing, negative cash and trading on
unsettled proceeds in a cash account.

Rules and test cases: ``data/research/housekeeping-rules.md`` sections 6 and 9.

Checks (research ids in brackets):

* ``cash.idle`` [CA-1]: cash above the target share plus a margin
  (``target_share`` 5% + ``ReviewConfig.idle_cash_watch`` 10 points). ``info``.
  At IBKR the first USD 10,000 of cash earns no interest and the rate is scaled
  by NAV / 100,000 below that NAV; the text says so for IBKR USD accounts.
* ``cash.borrow_with_cash_like`` [CA-2]: negative cash while holding T-bill or
  money-market funds. ``warning``.
* ``cash.margin_loan`` [CA-3]: a margin loan; ``info``, ``warning`` above 20%
  of net liquidation. Skipped for accounts that cannot borrow (CA-5 covers
  them).
* ``cash.unsettled_trading`` [CA-4]: in a cash-type account (IRA Cash included,
  IRA Margin not), a purchase made while a sale's proceeds were unsettled,
  followed by a sale of the new position before those proceeds settled.
  ``warning`` (Reg T 12 CFR 220.8(c) 90-day freeze risk).
* ``cash.negative_no_borrow`` [CA-5]: negative cash in a cash account or an
  IRA. ``critical``.

Cash is ``AccountSummary.cash`` (base currency, trade-date). Interest estimates
use settled cash (Flex Cash Report ``endingSettledCash``, passed as
``HousekeepingExtras.settled_cash``) when available, because IBKR accrues
interest on settled balances, and ``balance x annual rate / 360 x 30`` per
month (USD uses a 360-day year at IBKR). Without a rate the estimate is left
out and the text says so. Settlement is T+1 on trading days for US stocks,
ETFs and options.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date, timedelta

from ...findings.models import Severity
from ...i18n import Text, fmt_pct, join_sentences
from ...models import AssetClass, Side, Trade
from .base import (
    CheckFamily,
    CheckOutput,
    HousekeepingContext,
    NotEvaluatedReason,
    fmt_qty,
    register_check,
)
from .runner import account_kind, account_type_unknown, calendar, extras_of, is_ira, join, money

CHECK_IDLE = "cash.idle"
CHECK_BORROW_CASH_LIKE = "cash.borrow_with_cash_like"
CHECK_LOAN = "cash.margin_loan"
CHECK_UNSETTLED = "cash.unsettled_trading"
CHECK_NEGATIVE = "cash.negative_no_borrow"

IBKR_NO_INTEREST_BALANCE = 10_000.0  # USD; IBKR pays no interest on the first 10,000
IBKR_FULL_RATE_NAV = 100_000.0  # USD; below this NAV the rate is scaled by NAV / 100,000
DAY_COUNT = 360.0
DAYS_PER_MONTH = 30.0
_CASH_LIKE_CLASSES = ("treasury_bills", "cash")
_SETTLING = (AssetClass.STOCK, AssetClass.ETF, AssetClass.FUND, AssetClass.OPTION)
_EPS = 1e-9


def monthly_interest(balance: float, annual_rate: float) -> float:
    """``balance x rate / 360 x 30``: one month of interest on a USD balance."""
    return balance * annual_rate / DAY_COUNT * DAYS_PER_MONTH


def is_ibkr(ctx: HousekeepingContext) -> bool:
    return ctx.snapshot.source.lower().startswith("ibkr") or bool(extras_of(ctx).account.ib_entity)


def cash_like_holdings(ctx: HousekeepingContext) -> dict[str, float]:
    """Long T-bill / money-market holdings by symbol, base currency."""
    listed = {s.upper() for s in extras_of(ctx).cash_like_symbols}
    out: dict[str, float] = {}
    for p in ctx.snapshot.positions:
        inst = p.instrument
        if inst.is_option or p.market_value_base <= 0:
            continue
        sym = inst.symbol.upper()
        info = ctx.security_info.get(sym)
        if sym in listed or (info is not None and info.asset_class in _CASH_LIKE_CLASSES):
            out[sym] = out.get(sym, 0.0) + p.market_value_base
    return out


def _interest_balance(ctx: HousekeepingContext) -> tuple[float, str]:
    settled = extras_of(ctx).settled_cash
    if settled is not None:
        return float(settled), "settled_cash"
    return float(ctx.snapshot.summary.cash), "cash"


def _loan_sentence(ctx: HousekeepingContext, loan: float) -> tuple[str, float | None]:
    rate = extras_of(ctx).rates.margin_loan_rate
    base = ctx.snapshot.base_currency
    if rate is None:
        return ctx.tr(MESSAGES["rate.unknown"]), None
    month = monthly_interest(loan, rate)
    return ctx.tr(MESSAGES["rate.loan"], month=money(month, base), rate=fmt_pct(rate, 2)), month


# -- CA-1 idle cash -----------------------------------------------------------


@register_check(
    CHECK_IDLE,
    family=CheckFamily.CASH,
    research_ids=("CA-1",),
    params={"target_share": 0.05},
    description={"en": "Idle cash", "zh": "闲置现金"},
)
def check_idle(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    summary = ctx.snapshot.summary
    nlv = summary.net_liquidation
    if nlv <= 0:
        yield ctx.not_evaluated(
            CHECK_IDLE, NotEvaluatedReason.NOT_APPLICABLE, ctx.tr(MESSAGES["ne.nlv"])
        )
        return
    target = ctx.param(CHECK_IDLE, "target_share")
    margin = ctx.review.idle_cash_watch
    cash = max(summary.cash, 0.0)
    share = cash / nlv
    if share <= target + margin + _EPS:
        return
    base = ctx.snapshot.base_currency
    parts = [
        ctx.tr(
            MESSAGES["ca1.body"],
            pct=fmt_pct(share),
            cash=money(cash, base),
            target=fmt_pct(target),
            limit=fmt_pct(target + margin),
        )
    ]
    facts: dict[str, object] = {
        "cash": summary.cash,
        "net_liquidation": nlv,
        "cash_share": round(share, 6),
        "target_share": target,
        "margin_over_target": margin,
        "threshold": round(target + margin, 6),
    }
    if is_ibkr(ctx) and base.upper() == "USD":
        balance, source = _interest_balance(ctx)
        no_interest = min(max(balance, 0.0), IBKR_NO_INTEREST_BALANCE)
        scale = min(1.0, nlv / IBKR_FULL_RATE_NAV)
        facts |= {
            "interest_balance": balance,
            "interest_balance_source": source,
            "no_interest_amount": round(no_interest, 2),
            "rate_scale": round(scale, 4),
        }
        parts.append(ctx.tr(MESSAGES["ca1.ibkr_free"], free=money(no_interest, base)))
        if scale < 1:
            parts.append(ctx.tr(MESSAGES["ca1.ibkr_scaled"], scale=fmt_pct(scale)))
        rate = extras_of(ctx).rates.cash_rate
        if rate is not None:
            earning = max(balance - IBKR_NO_INTEREST_BALANCE, 0.0)
            month = monthly_interest(earning, rate * scale)
            facts |= {"cash_rate": rate, "monthly_interest": round(month, 2)}
            parts.append(
                ctx.tr(
                    MESSAGES["ca1.earns"],
                    earning=money(earning, base),
                    month=money(month, base),
                    rate=fmt_pct(rate * scale, 2),
                )
            )
    yield ctx.result(
        CHECK_IDLE,
        severity=Severity.INFO,
        title=ctx.tr(MESSAGES["ca1.title"], pct=fmt_pct(share)),
        body=join_sentences(parts, ctx.language),
        facts=facts,
        dedupe_key=f"{CHECK_IDLE}:{ctx.account_id}",
    )


# -- CA-2 borrowing while holding cash-like assets ------------------------------


@register_check(
    CHECK_BORROW_CASH_LIKE,
    family=CheckFamily.CASH,
    research_ids=("CA-2",),
    description={
        "en": "Borrowing while holding cash-like assets",
        "zh": "持有类现金资产的同时借款",
    },
)
def check_borrow_with_cash_like(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    cash = ctx.snapshot.summary.cash
    if cash >= -_EPS:
        return
    holdings = cash_like_holdings(ctx)
    value = sum(holdings.values())
    if value <= _EPS:
        return
    base = ctx.snapshot.base_currency
    balance, source = _interest_balance(ctx)
    loan_for_interest = max(-balance, 0.0)
    rate_text, month = _loan_sentence(ctx, loan_for_interest)
    symbols = sorted(holdings)
    yield ctx.result(
        CHECK_BORROW_CASH_LIKE,
        severity=Severity.WARNING,
        title=ctx.tr(MESSAGES["ca2.title"], loan=money(-cash, base), value=money(value, base)),
        body=ctx.tr(
            MESSAGES["ca2.body"],
            loan=money(-cash, base),
            rate=rate_text,
            value=money(value, base),
            symbols=", ".join(symbols),
            cut=money(min(-cash, value), base),
        ),
        facts={
            "cash": cash,
            "loan": -cash,
            "interest_balance": balance,
            "interest_balance_source": source,
            "margin_loan_rate": extras_of(ctx).rates.margin_loan_rate,
            "monthly_interest": round(month, 2) if month is not None else None,
            "cash_like_value": round(value, 2),
            "cash_like_holdings": {s: round(v, 2) for s, v in holdings.items()},
            "loan_reduction_possible": round(min(-cash, value), 2),
        },
        instrument_keys=symbols,
        dedupe_key=f"{CHECK_BORROW_CASH_LIKE}:{ctx.account_id}",
    )


# -- CA-3 margin loan -----------------------------------------------------------


@register_check(
    CHECK_LOAN,
    family=CheckFamily.CASH,
    research_ids=("CA-3",),
    params={"warning_share": 0.20},
    description={"en": "Margin loan", "zh": "保证金借款"},
)
def check_margin_loan(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    cash = ctx.snapshot.summary.cash
    if cash >= -_EPS:
        return
    kind = account_kind(ctx)
    if kind in ("cash", "ira_cash", "ira_margin") or is_ira(ctx):
        return  # cannot borrow; ``cash.negative_no_borrow`` reports it
    nlv = ctx.snapshot.summary.net_liquidation
    if nlv <= 0:
        yield ctx.not_evaluated(
            CHECK_LOAN, NotEvaluatedReason.NOT_APPLICABLE, ctx.tr(MESSAGES["ne.nlv"])
        )
        return
    warn = ctx.param(CHECK_LOAN, "warning_share")
    loan = -cash
    ratio = loan / nlv
    base = ctx.snapshot.base_currency
    balance, source = _interest_balance(ctx)
    rate_text, month = _loan_sentence(ctx, max(-balance, 0.0))
    parts = [
        ctx.tr(MESSAGES["ca3.body"], loan=money(loan, base), pct=fmt_pct(ratio), rate=rate_text),
        ctx.tr(MESSAGES["ca3.pil"]),
    ]
    if kind is None:
        parts.append(ctx.tr(MESSAGES["ca3.kind_unknown"]))
    yield ctx.result(
        CHECK_LOAN,
        severity=Severity.WARNING if ratio > warn + _EPS else Severity.INFO,
        title=ctx.tr(MESSAGES["ca3.title"], loan=money(loan, base), pct=fmt_pct(ratio)),
        body=join_sentences(parts, ctx.language),
        facts={
            "cash": cash,
            "loan": loan,
            "net_liquidation": nlv,
            "borrow_ratio": round(ratio, 6),
            "warning_share": warn,
            "interest_balance": balance,
            "interest_balance_source": source,
            "margin_loan_rate": extras_of(ctx).rates.margin_loan_rate,
            "monthly_interest": round(month, 2) if month is not None else None,
        },
        dedupe_key=f"{CHECK_LOAN}:{ctx.account_id}",
    )


# -- CA-4 trading on unsettled proceeds -----------------------------------------


def _settle_date(ctx: HousekeepingContext, t: Trade) -> date:
    """T+1 on trading days."""
    return calendar(ctx).add_trading_days(t.trade_date, 1)


@register_check(
    CHECK_UNSETTLED,
    family=CheckFamily.CASH,
    research_ids=("CA-4",),
    params={"lookback_days": 30},
    description={
        "en": "Trading on unsettled cash in a cash account",
        "zh": "现金账户用未交割资金交易",
    },
)
def check_unsettled_trading(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    kind = account_kind(ctx)
    if kind is None:
        yield account_type_unknown(ctx, CHECK_UNSETTLED)
        return
    if kind in ("margin", "ira_margin"):
        yield ctx.not_evaluated(
            CHECK_UNSETTLED,
            NotEvaluatedReason.NOT_APPLICABLE,
            ctx.tr(MESSAGES["ne.ca4_margin"]),
            detail={"account_kind": kind},
        )
        return
    if not ctx.trades:
        yield ctx.not_evaluated(
            CHECK_UNSETTLED, NotEvaluatedReason.MISSING_DATA, ctx.tr(MESSAGES["ne.no_trades"])
        )
        return
    lookback = int(ctx.param(CHECK_UNSETTLED, "lookback_days"))
    start = ctx.as_of - timedelta(days=lookback)
    trades = sorted(
        (
            t
            for t in ctx.trades
            if t.account_id == ctx.account_id
            and start <= t.trade_date <= ctx.as_of
            and t.instrument.asset_class in _SETTLING
        ),
        key=lambda t: (t.trade_datetime, t.trade_id),
    )
    sales = [t for t in trades if t.side is Side.SELL]
    buys = [t for t in trades if t.side is Side.BUY]
    reported: set[str] = set()
    base = ctx.snapshot.base_currency
    for b in buys:
        funding = [
            s
            for s in sales
            if s.instrument.key != b.instrument.key
            and s.trade_datetime <= b.trade_datetime
            and s.trade_date <= b.trade_date < _settle_date(ctx, s)
        ]
        if not funding:
            continue
        for c in sales:
            if c.instrument.key != b.instrument.key or c.trade_id in reported:
                continue
            if c.trade_datetime < b.trade_datetime:
                continue
            open_funding = [s for s in funding if c.trade_date < _settle_date(ctx, s)]
            if not open_funding:
                continue
            s = open_funding[0]
            settle = _settle_date(ctx, s)
            freeze_until = c.trade_date + timedelta(days=90)
            reported.add(c.trade_id)
            yield ctx.result(
                CHECK_UNSETTLED,
                severity=Severity.WARNING,
                title=ctx.tr(
                    MESSAGES["ca4.title"], sym=b.instrument.symbol, date=c.trade_date.isoformat()
                ),
                body=ctx.tr(
                    MESSAGES["ca4.body"],
                    sold=s.instrument.symbol,
                    sold_date=s.trade_date.isoformat(),
                    settle=settle.isoformat(),
                    sym=b.instrument.symbol,
                    qty=fmt_qty(b.quantity),
                    buy_date=b.trade_date.isoformat(),
                    resale_date=c.trade_date.isoformat(),
                    cost=money(abs(b.proceeds), b.currency),
                    freeze=freeze_until.isoformat(),
                ),
                facts={
                    "account_kind": kind,
                    "funding_sale_trade_id": s.trade_id,
                    "funding_sale_date": s.trade_date,
                    "funding_settle_date": settle,
                    "buy_trade_id": b.trade_id,
                    "buy_date": b.trade_date,
                    "buy_cost": abs(b.proceeds),
                    "resale_trade_id": c.trade_id,
                    "resale_date": c.trade_date,
                    "freeze_until_if_violation": freeze_until,
                    "base_currency": base,
                },
                instrument_keys=[b.instrument.key, s.instrument.key],
                assumptions=[ctx.tr(MESSAGES["ca4.a.cash"]), ctx.tr(MESSAGES["ca4.a.t1"])],
                dedupe_key=f"{CHECK_UNSETTLED}:{ctx.account_id}:{c.trade_id}",
            )


# -- CA-5 negative cash without borrowing ---------------------------------------


@register_check(
    CHECK_NEGATIVE,
    family=CheckFamily.CASH,
    research_ids=("CA-5",),
    description={
        "en": "Negative cash in an IRA or cash account",
        "zh": "IRA 或现金账户出现负现金",
    },
)
def check_negative_no_borrow(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    snap = ctx.snapshot
    negative_lines = [c for c in snap.cash if c.amount < -_EPS]
    if snap.summary.cash >= -_EPS and not negative_lines:
        return
    kind = account_kind(ctx)
    ira = is_ira(ctx)
    if not ira and kind is None:
        yield account_type_unknown(ctx, CHECK_NEGATIVE)
        return
    if not ira and kind == "margin":
        return  # a margin loan; ``cash.margin_loan`` reports it
    base = snap.base_currency
    lines = [money(c.amount, c.currency) for c in negative_lines]
    acct_label = ctx.tr(MESSAGES["acct.ira" if ira else "acct.cash"])
    parts = [ctx.tr(MESSAGES["ca5.body"], acct=acct_label, cash=money(snap.summary.cash, base))]
    if lines:
        parts.append(ctx.tr(MESSAGES["ca5.lines"], lines=join(ctx, lines)))
    parts.append(ctx.tr(MESSAGES["ca5.action"]))
    yield ctx.result(
        CHECK_NEGATIVE,
        severity=Severity.CRITICAL,
        title=ctx.tr(MESSAGES["ca5.title"], acct=acct_label, cash=money(snap.summary.cash, base)),
        body=join_sentences(parts, ctx.language),
        facts={
            "cash": snap.summary.cash,
            "account_kind": kind,
            "is_ira": ira,
            "negative_balances": {c.currency: c.amount for c in negative_lines},
        },
        deadline=ctx.as_of,
        dedupe_key=f"{CHECK_NEGATIVE}:{ctx.account_id}",
    )


# -- text -----------------------------------------------------------------------

MESSAGES: dict[str, Text] = {
    "ne.nlv": {
        "en": "Not checked: net liquidation is zero or negative, so a share of it is not "
        "meaningful.",
        "zh": "未检查：净清算价值为零或负数，按其比例计算没有意义。",
    },
    "ne.ca4_margin": {
        "en": "Not checked: the unsettled-funds rule applies to cash accounts (including IRA "
        "Cash); this is a margin account.",
        "zh": "未检查：未交割资金规则只适用于现金账户（包括 IRA Cash），此账户是保证金账户。",
    },
    "ne.no_trades": {
        "en": "Not checked: no trade history was supplied.",
        "zh": "未检查：没有提供交易记录。",
    },
    "rate.unknown": {"en": "interest rate not supplied", "zh": "未提供利率"},
    "rate.loan": {"en": "about {month} a month at {rate}", "zh": "按 {rate} 计每月约 {month}"},
    "ca1.title": {
        "en": "{pct} of the account is uninvested cash",
        "zh": "账户有 {pct} 是未投资的现金",
    },
    "ca1.body": {
        "en": "{pct} of the account ({cash}) is uninvested cash, above your {target} target "
        "plus the {limit} alert level.",
        "zh": "账户有 {pct}（{cash}）是未投资的现金，"
        "超过了你设定的目标 {target} 再加 {limit} 的提醒阈值。",
    },
    "ca1.ibkr_free": {
        "en": "At IBKR's current terms, {free} of it earns no interest (the first USD 10,000).",
        "zh": "按 IBKR 当前的条款，其中 {free} 不计利息（前 10,000 美元）。",
    },
    "ca1.ibkr_scaled": {
        "en": "Because net liquidation is below USD 100,000, IBKR pays only {scale} of its "
        "posted rate on the rest.",
        "zh": "由于净清算价值低于 100,000 美元，IBKR 对其余部分只按公布利率的 {scale} 付息。",
    },
    "ca1.earns": {
        "en": "The remaining {earning} earns about {month} a month at {rate}.",
        "zh": "其余 {earning} 按 {rate} 计每月约有 {month} 利息。",
    },
    "ca2.title": {
        "en": "Borrowing {loan} while holding {value} of cash-like funds",
        "zh": "借款 {loan}，同时持有 {value} 的类现金基金",
    },
    "ca2.body": {
        "en": "You are borrowing {loan} ({rate}) while holding {value} of cash-like funds "
        "({symbols}). Selling some of them would cut the loan by up to {cut}.",
        "zh": "你借款 {loan}（{rate}），同时持有 {value} 的类现金基金（{symbols}）。"
        "卖出其中一部分最多可减少 {cut} 的借款。",
    },
    "ca3.title": {
        "en": "Margin loan of {loan} ({pct} of net liquidation)",
        "zh": "保证金借款 {loan}（占净清算价值的 {pct}）",
    },
    "ca3.body": {
        "en": "The account borrows {loan}, {pct} of net liquidation ({rate}).",
        "zh": "账户借款 {loan}，占净清算价值的 {pct}（{rate}）。",
    },
    "ca3.pil": {
        "en": "While it borrows, the broker may lend out shares worth up to 140% of the loan, "
        "and dividends on lent shares arrive as payments in lieu, taxed as ordinary income.",
        "zh": "有借款期间，券商可以借出价值最高为借款 140% 的股票，被借出股票的股息会以"
        "替代股息（payment in lieu）的形式到账，按普通收入征税。",
    },
    "ca3.kind_unknown": {
        "en": "The account type is unknown; if this is a cash account or an IRA, negative "
        "cash should not happen at all.",
        "zh": "账户类型未知；如果这是现金账户或 IRA，本不应出现负现金。",
    },
    "ca4.title": {
        "en": "Sale of {sym} on {date} may have used unsettled funds",
        "zh": "{date} 卖出 {sym} 可能使用了未交割资金",
    },
    "ca4.body": {
        "en": "You sold {sold} on {sold_date} (proceeds settle {settle}), bought {qty} {sym} "
        "for {cost} on {buy_date}, and sold {sym} on {resale_date}, before the {sold} "
        "proceeds settled. In a cash account, selling a security bought with unsettled "
        "proceeds may trigger a 90-day freeze under Reg T §220.8(c): purchases must then be "
        "paid in full on the trade date, until {freeze}.",
        "zh": "你在 {sold_date} 卖出 {sold}（资金 {settle} 交割），在 {buy_date} 用 {cost} 买入 "
        "{qty} 股 {sym}，又在 {resale_date} 卖出 {sym}，此时 {sold} 的卖出资金尚未交割。"
        "在现金账户中，卖出用未交割资金买入的证券可能触发 Reg T §220.8(c) 的 90 天冻结："
        "在 {freeze} 之前，买入必须在交易当日全额付款。",
    },
    "ca4.a.cash": {
        "en": "The app cannot see whether settled cash already covered the purchase; if it "
        "did, there is no violation.",
        "zh": "本应用无法确认买入时已交割的现金是否足够；如果足够，则不构成违规。",
    },
    "ca4.a.t1": {
        "en": "Settlement is taken as T+1 on trading days.",
        "zh": "交割按交易日 T+1 计算。",
    },
    "acct.ira": {"en": "IRA", "zh": "IRA"},
    "acct.cash": {"en": "cash account", "zh": "现金账户"},
    "ca5.title": {
        "en": "Negative cash ({cash}) in an account that cannot borrow ({acct})",
        "zh": "不能借款的账户（{acct}）出现负现金（{cash}）",
    },
    "ca5.body": {
        "en": "This {acct} shows cash of {cash}. It cannot borrow, so a negative balance is "
        "either a debit the broker will act on or an error in the data.",
        "zh": "此{acct}的现金为 {cash}。该账户不能借款，所以负余额要么是券商会处理的欠款，"
        "要么是数据错误。",
    },
    "ca5.lines": {
        "en": "Negative currency balances: {lines}.",
        "zh": "为负的币种余额：{lines}。",
    },
    "ca5.action": {
        "en": "Check the statement and contact the broker if it is not a data error.",
        "zh": "请核对对账单；如果不是数据错误，请联系券商。",
    },
}
