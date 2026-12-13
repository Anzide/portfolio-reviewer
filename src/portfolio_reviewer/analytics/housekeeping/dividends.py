"""Dividend housekeeping checks: upcoming ex-dates and pay dates, accruals that
were not paid, and payments in lieu of dividends.

Rules and test cases: ``data/research/housekeeping-rules.md`` sections 4 and 9.
Ex-dates are always the published ones (``HousekeepingContext.dividend_events``
merges broker accruals, provider corporate actions and distribution events);
they are never derived from a record date, because large distributions follow a
different rule (FINRA Rule 11140, RN 24-04).

Checks (research ids in brackets):

* ``dividends.upcoming`` [DV-1]: holdings going ex within 7 days (``info``),
  short stock positions that will owe the dividend (``warning``), and accrued
  dividends paying within 7 days (``info``).
* ``dividends.accrual_unpaid`` [DV-2]: an open accrual more than 3 trading days
  past its pay date. ``warning``.
* ``dividends.payment_in_lieu`` [DV-3]: payments in lieu received, shares that
  may receive one because the account borrows (IBKR re-hypothecates up to 140%
  of the debit balance), or SYEP enrolment before ex-dates. ``info``, TAX-PRO.
  Runs for US taxable and non-US profiles; an IRA cannot borrow.

* ``dividends.withholding_rate`` [DV-4]: for non-US accounts, US dividends
  whose withheld share differs from the user's treaty rate
  (``HousekeepingExtras.treaty_withholding_rate``) by more than 1 percentage
  point. ``warning``, TAX-PRO. Dividends and withholding are matched by
  instrument and date in the cash transactions; only USD dividends of symbols
  not classified as non-US count as US-source.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from datetime import date, timedelta

from ...findings.models import Severity
from ...i18n import Text, fmt_pct
from ...models import CashTransactionType
from .base import (
    CheckFamily,
    CheckOutput,
    DividendEvent,
    HousekeepingContext,
    NotEvaluatedReason,
    fmt_qty,
    register_check,
)
from .runner import calendar, extras_of, is_ira, is_linear, money

CHECK_UPCOMING = "dividends.upcoming"
CHECK_UNPAID = "dividends.accrual_unpaid"
CHECK_PIL = "dividends.payment_in_lieu"
CHECK_WITHHOLDING = "dividends.withholding_rate"

PIL_REHYPOTHECATION_RATE = 1.40  # IBKR LLC: 140% of the debit balance can be lent out
_EPS = 1e-9


def _linear_holdings(ctx: HousekeepingContext) -> dict[str, tuple[float, float]]:
    """Market symbol -> (signed shares, market value in base) of stock, ETF and
    fund positions."""
    out: dict[str, tuple[float, float]] = {}
    for p in ctx.snapshot.positions:
        if not is_linear(p) or abs(p.quantity) < _EPS:
            continue
        sym = p.instrument.market_symbol
        qty, value = out.get(sym, (0.0, 0.0))
        out[sym] = (qty + p.quantity, value + p.market_value_base)
    return out


def _upcoming(ctx: HousekeepingContext, days: int) -> list[DividendEvent]:
    end = ctx.as_of + timedelta(days=days)
    return [d for d in ctx.dividend_events() if ctx.as_of <= d.ex_date <= end]


def _short_hash(parts: list[str]) -> str:
    return hashlib.sha1("|".join(sorted(parts)).encode()).hexdigest()[:12]


# -- DV-1 ---------------------------------------------------------------------


@register_check(
    CHECK_UPCOMING,
    family=CheckFamily.DIVIDENDS,
    research_ids=("DV-1",),
    params={"days_ahead": 7},
    description={"en": "Upcoming ex-dates and pay dates", "zh": "即将到来的除息日和派息日"},
)
def check_upcoming(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    days = int(ctx.param(CHECK_UPCOMING, "days_ahead"))
    holdings = _linear_holdings(ctx)
    long_lines: list[str] = []
    long_facts: list[dict[str, object]] = []
    total = 0.0
    known = 0
    currencies: set[str] = set()
    for d in _upcoming(ctx, days):
        held = holdings.get(d.symbol.upper())
        if held is None:
            continue
        qty, _ = held
        amount = d.amount_per_share * abs(qty) if d.amount_per_share is not None else None
        if qty < 0:
            yield _short_owes(ctx, d, -qty, amount)
            continue
        currencies.add(d.currency)
        if amount is not None:
            total += amount
            known += 1
        long_lines.append(_ex_line(ctx, d, qty, amount))
        long_facts.append(
            {
                "symbol": d.symbol,
                "ex_date": d.ex_date,
                "pay_date": d.pay_date,
                "shares": qty,
                "amount_per_share": d.amount_per_share,
                "expected_amount": round(amount, 2) if amount is not None else None,
                "estimated": d.estimated,
                "source": d.source,
            }
        )
    if long_lines:
        cur = next(iter(currencies)) if len(currencies) == 1 else ctx.snapshot.base_currency
        n = len(long_lines)
        if known == n:
            title = ctx.tr(MESSAGES["dv1.title"], n=n, days=days, total=money(total, cur))
        elif known:
            title = ctx.tr(
                MESSAGES["dv1.title.partial"],
                n=n,
                days=days,
                total=money(total, cur),
                known=known,
            )
        else:
            title = ctx.tr(MESSAGES["dv1.title.unknown"], n=n, days=days)
        notes = []
        if any(f["estimated"] for f in long_facts):
            notes.append(ctx.tr(MESSAGES["dv1.estimated"]))
        if len(currencies) > 1:
            notes.append(ctx.tr(MESSAGES["dv1.currencies"]))
        yield ctx.result(
            CHECK_UPCOMING,
            severity=Severity.INFO,
            title=title,
            body="\n".join(f"- {line}" for line in long_lines),
            facts={
                "days_ahead": days,
                "n_holdings": n,
                "expected_total": round(total, 2),
                "amounts_known": known,
                "holdings": long_facts,
            },
            instrument_keys=[str(f["symbol"]) for f in long_facts],
            assumptions=notes,
            dedupe_key=f"{CHECK_UPCOMING}:ex:{ctx.account_id}:"
            + _short_hash([f"{f['symbol']}:{f['ex_date']}" for f in long_facts]),
        )
    yield from _pay_dates(ctx, days)


def _ex_line(ctx: HousekeepingContext, d: DividendEvent, qty: float, amount: float | None) -> str:
    if amount is None:
        line = ctx.tr(MESSAGES["dv1.line.unknown"], symbol=d.symbol, ex=d.ex_date.isoformat())
    else:
        line = ctx.tr(
            MESSAGES["dv1.line"],
            symbol=d.symbol,
            ex=d.ex_date.isoformat(),
            per_share=money(d.amount_per_share or 0.0, d.currency),
            qty=fmt_qty(qty),
            amount=money(amount, d.currency),
        )
    if d.pay_date is not None:
        line += ctx.tr(MESSAGES["dv1.paid"], pay=d.pay_date.isoformat())
    if d.estimated:
        line += ctx.tr(MESSAGES["dv1.est_mark"])
    return line


def _short_owes(
    ctx: HousekeepingContext, d: DividendEvent, shares: float, amount: float | None
) -> CheckOutput:
    if amount is None:
        title = ctx.tr(MESSAGES["dv1.short.title.unknown"], qty=fmt_qty(shares), symbol=d.symbol)
        body = ctx.tr(
            MESSAGES["dv1.short.body.unknown"],
            qty=fmt_qty(shares),
            symbol=d.symbol,
            ex=d.ex_date.isoformat(),
        )
    else:
        title = ctx.tr(
            MESSAGES["dv1.short.title"],
            qty=fmt_qty(shares),
            symbol=d.symbol,
            amount=money(amount, d.currency),
        )
        body = ctx.tr(
            MESSAGES["dv1.short.body"],
            qty=fmt_qty(shares),
            symbol=d.symbol,
            amount=money(amount, d.currency),
            ex=d.ex_date.isoformat(),
            per_share=money(d.amount_per_share or 0.0, d.currency),
        )
    return ctx.result(
        CHECK_UPCOMING,
        severity=Severity.WARNING,
        title=title,
        body=body,
        facts={
            "symbol": d.symbol,
            "short_shares": shares,
            "ex_date": d.ex_date,
            "amount_per_share": d.amount_per_share,
            "amount_owed": round(amount, 2) if amount is not None else None,
            "estimated": d.estimated,
            "source": d.source,
        },
        instrument_keys=[d.symbol],
        deadline=d.ex_date,
        assumptions=[ctx.tr(MESSAGES["dv1.estimated"])] if d.estimated else [],
        dedupe_key=f"{CHECK_UPCOMING}:short:{ctx.account_id}:{d.symbol}:{d.ex_date.isoformat()}",
    )


def _pay_dates(ctx: HousekeepingContext, days: int) -> Iterator[CheckOutput]:
    end = ctx.as_of + timedelta(days=days)
    due = [
        a
        for a in ctx.snapshot.dividend_accruals
        if a.pay_date is not None and ctx.as_of <= a.pay_date <= end
    ]
    if not due:
        return
    lines: list[str] = []
    facts: list[dict[str, object]] = []
    for a in sorted(due, key=lambda a: (a.pay_date, a.instrument_key)):
        amount = a.net_amount if a.net_amount is not None else a.gross_amount
        inst = ctx.instrument(a.instrument_key)
        symbol = inst.market_symbol if inst else a.instrument_key
        lines.append(
            ctx.tr(
                MESSAGES["dv1.pay.line"],
                symbol=symbol,
                amount=money(amount, a.currency),
                pay=a.pay_date.isoformat() if a.pay_date else "",
            )
        )
        facts.append(
            {
                "symbol": symbol,
                "ex_date": a.ex_date,
                "pay_date": a.pay_date,
                "amount": amount,
                "net": a.net_amount is not None,
                "currency": a.currency,
            }
        )
    yield ctx.result(
        CHECK_UPCOMING,
        severity=Severity.INFO,
        title=ctx.tr(MESSAGES["dv1.pay.title"], n=len(lines), days=days),
        body="\n".join(f"- {line}" for line in lines),
        facts={"days_ahead": days, "payments": facts},
        instrument_keys=[str(f["symbol"]) for f in facts],
        dedupe_key=f"{CHECK_UPCOMING}:pay:{ctx.account_id}:"
        + _short_hash([f"{f['symbol']}:{f['ex_date']}" for f in facts]),
    )


# -- DV-2 ---------------------------------------------------------------------


@register_check(
    CHECK_UNPAID,
    family=CheckFamily.DIVIDENDS,
    research_ids=("DV-2",),
    params={"grace_trading_days": 3},
    description={"en": "Dividend accrual not paid", "zh": "应计股息未到账"},
)
def check_accrual_unpaid(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    grace = int(ctx.param(CHECK_UNPAID, "grace_trading_days"))
    cal = calendar(ctx)
    no_pay_date: list[str] = []
    for a in ctx.snapshot.dividend_accruals:
        if a.pay_date is None:
            no_pay_date.append(a.instrument_key)
            continue
        overdue_after = cal.add_trading_days(a.pay_date, grace)
        if overdue_after >= ctx.as_of:
            continue
        amount = a.net_amount if a.net_amount is not None else a.gross_amount
        inst = ctx.instrument(a.instrument_key)
        symbol = inst.market_symbol if inst else a.instrument_key
        yield ctx.result(
            CHECK_UNPAID,
            severity=Severity.WARNING,
            title=ctx.tr(
                MESSAGES["dv2.title"],
                amount=money(amount, a.currency),
                symbol=symbol,
                pay=a.pay_date.isoformat(),
            ),
            body=ctx.tr(
                MESSAGES["dv2.body"],
                amount=money(amount, a.currency),
                symbol=symbol,
                ex=a.ex_date.isoformat(),
                pay=a.pay_date.isoformat(),
                grace=grace,
            ),
            facts={
                "symbol": symbol,
                "instrument_key": a.instrument_key,
                "ex_date": a.ex_date,
                "pay_date": a.pay_date,
                "overdue_after": overdue_after,
                "amount": amount,
                "gross_amount": a.gross_amount,
                "net_amount": a.net_amount,
                "currency": a.currency,
            },
            instrument_keys=[a.instrument_key],
            dedupe_key=f"{CHECK_UNPAID}:{ctx.account_id}:{a.instrument_key}:"
            f"{a.ex_date.isoformat()}",
        )
    if no_pay_date:
        yield ctx.not_evaluated(
            CHECK_UNPAID,
            NotEvaluatedReason.MISSING_DATA,
            ctx.tr(MESSAGES["ne.no_pay_date"], keys=", ".join(sorted(set(no_pay_date)))),
            instrument_keys=no_pay_date,
        )


# -- DV-3 ---------------------------------------------------------------------


@register_check(
    CHECK_PIL,
    family=CheckFamily.DIVIDENDS,
    research_ids=("DV-3",),
    tax_profiles=("us_taxable", "non_us"),
    params={"lookback_days": 90, "days_ahead": 7},
    description={"en": "Payment in lieu of dividends", "zh": "替代股息（Payment in Lieu）"},
)
def check_payment_in_lieu(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    lookback = int(ctx.param(CHECK_PIL, "lookback_days"))
    days = int(ctx.param(CHECK_PIL, "days_ahead"))
    cash = ctx.snapshot.summary.cash
    base = ctx.snapshot.base_currency
    syep = extras_of(ctx).syep_enrolled
    start = ctx.as_of - timedelta(days=lookback)
    # A: payments in lieu received.
    for t in ctx.cash_transactions:
        if t.type is not CashTransactionType.PAYMENT_IN_LIEU or t.account_id != ctx.account_id:
            continue
        if not start <= t.date <= ctx.as_of:
            continue
        inst = ctx.instrument(t.instrument_key) if t.instrument_key else None
        symbol = inst.market_symbol if inst else (t.instrument_key or "?")
        if cash < 0:
            why = ctx.tr(MESSAGES["dv3.why.loan"])
        elif syep:
            why = ctx.tr(MESSAGES["dv3.why.syep"])
        else:
            why = ctx.tr(MESSAGES["dv3.why.unknown"])
        yield ctx.result(
            CHECK_PIL,
            severity=Severity.INFO,
            title=ctx.tr(
                MESSAGES["dv3.received.title"], amount=money(t.amount, t.currency), symbol=symbol
            ),
            body=ctx.tr(
                MESSAGES["dv3.received.body"],
                amount=money(t.amount, t.currency),
                symbol=symbol,
                date=t.date.isoformat(),
            )
            + " "
            + why,
            facts={
                "transaction_id": t.transaction_id,
                "date": t.date,
                "amount": t.amount,
                "currency": t.currency,
                "symbol": symbol,
                "cash": cash,
                "syep_enrolled": syep,
            },
            instrument_keys=[t.instrument_key] if t.instrument_key else [],
            tax_pro=True,
            dedupe_key=f"{CHECK_PIL}:received:{ctx.account_id}:{t.transaction_id}",
        )
    # B and C need holdings going ex soon.
    holdings = _linear_holdings(ctx)
    going_ex: dict[str, tuple[float, str]] = {}
    for d in _upcoming(ctx, days):
        held = holdings.get(d.symbol.upper())
        if held is not None and held[0] > 0:
            going_ex.setdefault(d.symbol.upper(), (held[1], d.ex_date.isoformat()))
    if not going_ex:
        return
    value = sum(v for v, _ in going_ex.values())
    symbols = sorted(going_ex)
    if cash < -_EPS and not is_ira(ctx):
        debit = -cash
        lendable = PIL_REHYPOTHECATION_RATE * debit
        at_risk = min(value, lendable)
        yield ctx.result(
            CHECK_PIL,
            severity=Severity.INFO,
            title=ctx.tr(MESSAGES["dv3.risk.title"], at_risk=money(at_risk, base)),
            body=ctx.tr(
                MESSAGES["dv3.risk.body"],
                debit=money(debit, base),
                lendable=money(lendable, base),
                value=money(value, base),
                symbols=", ".join(symbols),
                at_risk=money(at_risk, base),
                days=days,
            ),
            facts={
                "cash": cash,
                "debit": debit,
                "rehypothecation_rate": PIL_REHYPOTHECATION_RATE,
                "lendable_value": round(lendable, 2),
                "value_going_ex": round(value, 2),
                "at_risk_value": round(at_risk, 2),
                "symbols": symbols,
            },
            instrument_keys=symbols,
            tax_pro=True,
            assumptions=[ctx.tr(MESSAGES["dv3.a.approx"])],
            dedupe_key=f"{CHECK_PIL}:loan:{ctx.account_id}:"
            + _short_hash([f"{s}:{going_ex[s][1]}" for s in symbols]),
        )
    if syep:
        yield ctx.result(
            CHECK_PIL,
            severity=Severity.INFO,
            title=ctx.tr(MESSAGES["dv3.syep.title"], n=len(symbols)),
            body=ctx.tr(MESSAGES["dv3.syep.body"], symbols=", ".join(symbols), days=days),
            facts={"syep_enrolled": True, "symbols": symbols, "value_going_ex": round(value, 2)},
            instrument_keys=symbols,
            tax_pro=True,
            dedupe_key=f"{CHECK_PIL}:syep:{ctx.account_id}:"
            + _short_hash([f"{s}:{going_ex[s][1]}" for s in symbols]),
        )


# -- DV-4 ---------------------------------------------------------------------


@register_check(
    CHECK_WITHHOLDING,
    family=CheckFamily.DIVIDENDS,
    research_ids=("DV-4",),
    tax_profiles=("non_us",),
    params={"lookback_days": 365, "tolerance": 0.01},
    description={"en": "Dividend withholding rate", "zh": "股息预扣税率"},
)
def check_withholding_rate(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    treaty = extras_of(ctx).treaty_withholding_rate
    if treaty is None:
        yield ctx.not_evaluated(
            CHECK_WITHHOLDING, NotEvaluatedReason.MISSING_DATA, ctx.tr(MESSAGES["ne.no_treaty"])
        )
        return
    if not ctx.cash_transactions:
        yield ctx.not_evaluated(
            CHECK_WITHHOLDING,
            NotEvaluatedReason.MISSING_DATA,
            ctx.tr(MESSAGES["ne.no_cash_transactions"]),
        )
        return
    lookback = int(ctx.param(CHECK_WITHHOLDING, "lookback_days"))
    tol = ctx.param(CHECK_WITHHOLDING, "tolerance")
    start = ctx.as_of - timedelta(days=lookback)
    gross: dict[tuple[str, date], float] = {}
    withheld: dict[tuple[str, date], float] = {}
    currency: dict[tuple[str, date], str] = {}
    for t in ctx.cash_transactions:
        if t.account_id != ctx.account_id or not t.instrument_key:
            continue
        if not start <= t.date <= ctx.as_of:
            continue
        key = (t.instrument_key, t.date)
        if t.type is CashTransactionType.DIVIDEND:
            gross[key] = gross.get(key, 0.0) + t.amount
            currency[key] = t.currency
        elif t.type is CashTransactionType.WITHHOLDING_TAX:
            withheld[key] = withheld.get(key, 0.0) - t.amount
    for key in sorted(gross):
        g = gross[key]
        if g <= _EPS or currency[key].upper() != "USD":
            continue
        inst_key, day = key
        inst = ctx.instrument(inst_key)
        symbol = inst.market_symbol if inst else inst_key
        info = ctx.security_info.get(symbol)
        if info is not None and info.country and info.country.upper() != "US":
            continue
        w = withheld.get(key, 0.0)
        rate = w / g
        if abs(rate - treaty) <= tol + _EPS:
            continue
        yield ctx.result(
            CHECK_WITHHOLDING,
            severity=Severity.WARNING,
            title=ctx.tr(
                MESSAGES["dv4.title"],
                symbol=symbol,
                actual=fmt_pct(rate),
                expected=fmt_pct(treaty),
            ),
            body=ctx.tr(
                MESSAGES["dv4.body"],
                symbol=symbol,
                gross=money(g, "USD"),
                date=day.isoformat(),
                withheld=money(w, "USD"),
                actual=fmt_pct(rate),
                expected=fmt_pct(treaty),
            ),
            facts={
                "symbol": symbol,
                "instrument_key": inst_key,
                "date": day,
                "gross_dividend": round(g, 2),
                "withheld": round(w, 2),
                "withholding_rate": round(rate, 6),
                "treaty_rate": treaty,
                "tolerance": tol,
            },
            instrument_keys=[inst_key],
            tax_pro=True,
            assumptions=[ctx.tr(MESSAGES["dv4.a.source"])],
            dedupe_key=f"{CHECK_WITHHOLDING}:{ctx.account_id}:{inst_key}:{day.isoformat()}",
        )


# -- text ---------------------------------------------------------------------

MESSAGES: dict[str, Text] = {
    "dv1.title": {
        "en": "Holdings going ex-dividend in the next {days} days: {n} (about {total})",
        "zh": "未来 {days} 天内有 {n} 个持仓除息（约 {total}）",
    },
    "dv1.title.partial": {
        "en": "Holdings going ex-dividend in the next {days} days: {n} (about {total} for "
        "the {known} with a known amount)",
        "zh": "未来 {days} 天内有 {n} 个持仓除息（已知金额的 {known} 个约 {total}）",
    },
    "dv1.title.unknown": {
        "en": "Holdings going ex-dividend in the next {days} days: {n}",
        "zh": "未来 {days} 天内有 {n} 个持仓除息",
    },
    "dv1.line": {
        "en": "{symbol}: ex-date {ex}, {per_share} per share, about {amount} on {qty} shares",
        "zh": "{symbol}：除息日 {ex}，每股 {per_share}，{qty} 股约 {amount}",
    },
    "dv1.line.unknown": {
        "en": "{symbol}: ex-date {ex}, amount not announced",
        "zh": "{symbol}：除息日 {ex}，金额未公布",
    },
    "dv1.paid": {"en": ", paid on {pay}", "zh": "，{pay} 派发"},
    "dv1.est_mark": {"en": " (estimated)", "zh": "（估算）"},
    "dv1.estimated": {
        "en": "Dates or amounts marked as estimated are projected from past payments, "
        "not announced.",
        "zh": "标为估算的日期或金额是根据以往派息推算的，并未公布。",
    },
    "dv1.currencies": {
        "en": "The total adds amounts in different currencies without conversion.",
        "zh": "合计金额把不同币种直接相加，没有换算。",
    },
    "dv1.short.title": {
        "en": "Short {qty} {symbol}: you will owe the {amount} dividend",
        "zh": "空头 {qty} 股 {symbol}：你需要支付 {amount} 的股息",
    },
    "dv1.short.body": {
        "en": "You are short {qty} {symbol}, which goes ex-dividend on {ex} ({per_share} per "
        "share). A short position owes the dividend on the ex-date: {amount} will be charged "
        "to the account.",
        "zh": "你持有 {qty} 股 {symbol} 的空头，该股于 {ex} 除息（每股 {per_share}）。"
        "空头在除息日需要支付股息：账户将被扣除 {amount}。",
    },
    "dv1.short.title.unknown": {
        "en": "Short {qty} {symbol}: you will owe its next dividend",
        "zh": "空头 {qty} 股 {symbol}：你需要支付下一次股息",
    },
    "dv1.short.body.unknown": {
        "en": "You are short {qty} {symbol}, which goes ex-dividend on {ex}. A short position "
        "owes the dividend on the ex-date; the amount is not announced yet.",
        "zh": "你持有 {qty} 股 {symbol} 的空头，该股于 {ex} 除息。空头在除息日需要支付股息；"
        "金额尚未公布。",
    },
    "dv1.pay.title": {
        "en": "Dividend payments due in the next {days} days: {n}",
        "zh": "未来 {days} 天内有 {n} 笔股息到账",
    },
    "dv1.pay.line": {
        "en": "{symbol}: {amount} to be paid on {pay}",
        "zh": "{symbol}：{amount}，{pay} 派发",
    },
    "dv2.title": {
        "en": "Your {amount} {symbol} dividend (pay date {pay}) has not posted",
        "zh": "你的 {symbol} 股息 {amount}（派息日 {pay}）尚未到账",
    },
    "dv2.body": {
        "en": "The {symbol} dividend of {amount} (ex-date {ex}, pay date {pay}) is still "
        "listed as accrued more than {grace} trading days after its pay date. Check with "
        "the broker.",
        "zh": "{symbol} 的股息 {amount}（除息日 {ex}，派息日 {pay}）在派息日之后超过 {grace} "
        "个交易日仍显示为应计。请向券商核实。",
    },
    "dv3.received.title": {
        "en": "{amount} received as payment in lieu of dividends on {symbol}",
        "zh": "{symbol} 收到 {amount} 的替代股息（Payment in Lieu）",
    },
    "dv3.received.body": {
        "en": "You received {amount} as payment in lieu of dividends on {symbol} on {date}. "
        "A payment in lieu is taxed as ordinary income, not as a qualified dividend. It is "
        "paid when your shares were lent out on the record date.",
        "zh": "你在 {date} 收到 {symbol} 的替代股息 {amount}。替代股息按普通收入征税，"
        "不是合格股息。它出现在登记日你的股票被借出的时候。",
    },
    "dv3.why.loan": {
        "en": "Here the likely reason is the margin loan: the broker may lend shares worth up "
        "to 140% of the debit balance.",
        "zh": "这里很可能是因为保证金借款：券商可以借出价值最高为借方余额 140% 的股票。",
    },
    "dv3.why.syep": {
        "en": "Here the likely reason is the Stock Yield Enhancement Program.",
        "zh": "这里很可能是因为参加了 Stock Yield Enhancement Program（SYEP）。",
    },
    "dv3.why.unknown": {
        "en": "The account does not borrow now and SYEP enrolment is unknown.",
        "zh": "账户目前没有借款，是否参加 SYEP 未知。",
    },
    "dv3.risk.title": {
        "en": "Up to {at_risk} of shares going ex may receive payment in lieu",
        "zh": "即将除息的股票中最多 {at_risk} 可能收到替代股息",
    },
    "dv3.risk.body": {
        "en": "The account borrows {debit}. The broker may lend out shares worth up to 140% "
        "of that ({lendable}). Holdings worth {value} go ex-dividend in the next {days} days "
        "({symbols}), so up to {at_risk} of them may receive a payment in lieu, taxed as "
        "ordinary income instead of as a qualified dividend.",
        "zh": "账户借款 {debit}。券商最多可以借出价值为其 140% 的股票（{lendable}）。未来 "
        "{days} 天内除息的持仓价值 {value}（{symbols}），因此其中最多 {at_risk} 可能收到"
        "替代股息，按普通收入而不是合格股息征税。",
    },
    "dv3.a.approx": {
        "en": "The 140% figure is IBKR LLC's rule; which shares are lent is the broker's "
        "choice, so this is an upper bound.",
        "zh": "140% 是 IBKR LLC 的规则；借出哪些股票由券商决定，所以这是上限。",
    },
    "dv3.syep.title": {
        "en": "Holdings in share lending going ex-dividend soon: {n}",
        "zh": "{n} 个参加股票出借的持仓即将除息",
    },
    "dv3.syep.body": {
        "en": "The account is enrolled in the Stock Yield Enhancement Program. Shares on loan "
        "on the record date receive a payment in lieu instead of the dividend ({symbols}, "
        "next {days} days). IBKR may pay a gross-up to US taxpayers.",
        "zh": "账户参加了 Stock Yield Enhancement Program。登记日处于出借状态的股票会收到"
        "替代股息而不是股息（{symbols}，未来 {days} 天）。IBKR 可能会向美国纳税人支付补偿"
        "（gross-up）。",
    },
    "dv4.title": {
        "en": "{symbol} dividend: {actual} withheld, {expected} expected",
        "zh": "{symbol} 股息：预扣 {actual}，预期 {expected}",
    },
    "dv4.body": {
        "en": "Of the {gross} {symbol} dividend on {date}, {withheld} was withheld ({actual}). "
        "Your treaty setting expects {expected}. Your W-8BEN may be missing or expired, or "
        "the treaty rate in your settings may not match your country.",
        "zh": "{date} 的 {symbol} 股息 {gross} 中被预扣了 {withheld}（{actual}）。按你设置的协定"
        "税率应为 {expected}。你的 W-8BEN 可能缺失或已过期，也可能是设置中的协定税率与你的"
        "国家不符。",
    },
    "dv4.a.source": {
        "en": "USD dividends are taken as US-source unless the security is classified as "
        "non-US; withholding is matched to the dividend by instrument and date.",
        "zh": "除非证券被归类为非美国证券，美元股息均视为来自美国；预扣税按证券和日期与股息对应。",
    },
    "ne.no_treaty": {
        "en": "Not checked: no treaty withholding rate is set for this account.",
        "zh": "未检查：此账户没有设置协定预扣税率。",
    },
    "ne.no_cash_transactions": {
        "en": "Not checked: no cash transactions (dividends and withholding) were supplied.",
        "zh": "未检查：没有提供现金流水（股息和预扣税）。",
    },
    "ne.no_pay_date": {
        "en": "Not checked: dividend accruals without a pay date for {keys}.",
        "zh": "未检查：{keys} 的应计股息没有派息日。",
    },
}
