"""Option housekeeping checks: expiry, automatic exercise, early assignment,
pin risk and the post-expiry margin test.

Rules and test cases: ``data/research/housekeeping-rules.md`` sections 3 and 9
(OCC Rule 805 exercise-by-exception at $0.01 in the money, FINRA Rule
2360(b)(23)(A) 17:30 ET decision deadline, IBKR's 17:25 ET cut-off and its
expiration liquidation practice, Cboe on early exercise before ex-dividend).

Checks (research ids in brackets):

* ``options.expiry`` [OP-1]: options expiring within 5 trading days, one result
  per expiry date. ``info``; ``warning`` within 1 trading day for a short option
  or an in-the-money long; ``critical`` on expiry day for a short option in the
  money or within 2% of the strike.
* ``options.moneyness`` [OP-2]: an expiring option in the money (automatic
  exercise / assignment) or within 2% of the strike. ``warning``; ``critical``
  when the shares to be bought cost more than the available funds.
* ``options.auto_exercise_cost`` [OP-3]: a long option in the money by less
  than the cost of selling the delivered shares. ``info``.
* ``options.early_assignment_dividend`` [OP-4]: a short call in the money whose
  time value is below a dividend going ex within 5 trading days. ``critical`` if
  the ex-date is the next trading day, else ``warning``.
* ``options.pin_risk`` [OP-5]: a short physically settled option expiring today
  with the underlying within ``max(0.5% of strike, $0.10)`` of the strike.
  ``warning``.
* ``options.post_expiry_margin`` [OP-6]: IBKR's post-expiration excess when
  supplied, otherwise a simulation of exercise / assignment of everything in
  the money. ``critical`` below zero, ``warning`` below 10% of net liquidation.
* ``options.deep_itm_short`` [OP-7]: a short option in the money with less
  than $0.05 of time value and more than 5 days to expiry. ``info``.
* ``options.adjusted`` [OP-8, CX-4]: a contract whose deliverable is not 100
  shares. ``info``.

Prices: the underlying is the close on ``as_of``, else a held position's mark,
else the last close within 7 days (``runner.spot``). Option prices are the
quote mid (``ctx.option_quotes``) when there is one, else the position's mark.
Moneyness uses ``m = (S - K) / K`` for calls and ``(K - S) / K`` for puts; an
option is in the money for automatic exercise when it is $0.01 or more in the
money, so an option closing exactly at the strike is not.

Not modelled: early-close days (the texts say the cut-off is earlier then),
OCC deliverables other than shares (cash in lieu, other securities), and option
margin requirements other than the stock delivered (OP-6 is a lower bound).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date

from ...findings.models import Severity
from ...i18n import Text, fmt_pct
from ...models import Instrument, OptionRight, Position
from .base import (
    CheckFamily,
    CheckOutput,
    DividendEvent,
    HousekeepingContext,
    NotEvaluatedReason,
    fmt_qty,
    register_check,
)
from .runner import (
    Spot,
    account_kind,
    calendar,
    extras_of,
    is_linear,
    money,
    price,
    spot,
    stock_quantity,
)
from .tax import INDEX_OPTION_ROOTS

CHECK_EXPIRY = "options.expiry"
CHECK_MONEYNESS = "options.moneyness"
CHECK_EXERCISE_COST = "options.auto_exercise_cost"
CHECK_EARLY_DIVIDEND = "options.early_assignment_dividend"
CHECK_PIN = "options.pin_risk"
CHECK_POST_EXPIRY = "options.post_expiry_margin"
CHECK_DEEP_ITM = "options.deep_itm_short"
CHECK_ADJUSTED = "options.adjusted"

ITM_MIN = 0.01  # OCC exercise-by-exception threshold, per share
STANDARD_DELIVERABLE = 100.0
_EPS = 1e-9


# -- option view ----------------------------------------------------------------


@dataclass(frozen=True)
class OptionView:
    """One held option with the derived numbers every check uses."""

    position: Position
    inst: Instrument
    underlying: str
    right: OptionRight
    strike: float
    expiry: date
    multiplier: float
    quantity: float  # signed contracts
    trading_days: int  # trading days in (as_of, expiry]
    spot: Spot | None

    @property
    def key(self) -> str:
        return self.inst.key

    @property
    def is_long(self) -> bool:
        return self.quantity > 0

    @property
    def contracts(self) -> float:
        return abs(self.quantity)

    @property
    def shares(self) -> float:
        """Shares delivered on exercise / assignment of the whole position."""
        return self.contracts * self.multiplier

    @property
    def intrinsic(self) -> float | None:
        """Per share, rounded to 1/100 of a cent; ``None`` without a spot price."""
        if self.spot is None:
            return None
        s = self.spot.value
        raw = s - self.strike if self.right is OptionRight.CALL else self.strike - s
        return round(max(raw, 0.0), 4)

    @property
    def in_the_money(self) -> bool | None:
        """$0.01 or more in the money (automatic exercise)."""
        if self.spot is None:
            return None
        s = self.spot.value
        raw = s - self.strike if self.right is OptionRight.CALL else self.strike - s
        return round(raw, 4) >= ITM_MIN - _EPS

    @property
    def moneyness(self) -> float | None:
        if self.spot is None:
            return None
        s = self.spot.value
        raw = s - self.strike if self.right is OptionRight.CALL else self.strike - s
        return raw / self.strike

    @property
    def fx(self) -> float:
        return self.position.fx_rate_to_base

    @property
    def currency(self) -> str:
        return self.inst.currency

    @property
    def physically_settled(self) -> bool:
        return self.underlying not in INDEX_OPTION_ROOTS


@dataclass(frozen=True)
class _Book:
    options: list[OptionView]
    missing_terms: list[str]  # keys of option positions without expiry/strike/right
    expired: list[str]  # keys of options whose expiry is before as_of


def option_book(ctx: HousekeepingContext) -> _Book:
    """Held options of the reviewed account (memoized per context)."""
    return ctx.memo("options.book", lambda: _build_book(ctx))


def _build_book(ctx: HousekeepingContext) -> _Book:
    cal = calendar(ctx)
    out: list[OptionView] = []
    missing: list[str] = []
    expired: list[str] = []
    for p in ctx.snapshot.positions:
        inst = p.instrument
        if not inst.is_option or abs(p.quantity) < _EPS:
            continue
        if inst.expiry is None or inst.strike is None or inst.right is None or inst.strike <= 0:
            missing.append(inst.key)
            continue
        if inst.expiry < ctx.as_of:
            expired.append(inst.key)
            continue
        und = inst.market_symbol
        out.append(
            OptionView(
                position=p,
                inst=inst,
                underlying=und,
                right=inst.right,
                strike=float(inst.strike),
                expiry=inst.expiry,
                multiplier=float(inst.multiplier or STANDARD_DELIVERABLE),
                quantity=float(p.quantity),
                trading_days=cal.trading_days_until(ctx.as_of, inst.expiry),
                spot=spot(ctx, und),
            )
        )
    out.sort(key=lambda o: (o.expiry, o.underlying, o.strike, o.right.value, o.key))
    return _Book(out, missing, expired)


def option_price(ctx: HousekeepingContext, o: OptionView) -> tuple[float | None, str]:
    """Per-share option price: quote mid, else the position's mark."""
    quote = ctx.option_quotes.get(o.key)
    if quote is not None and quote.mid is not None:
        return float(quote.mid), "quote_mid"
    if o.position.mark_price > 0:
        return float(o.position.mark_price), "mark"
    return None, "none"


def label(o: OptionView) -> str:
    """``NVDA 2026-12-18 150C``."""
    cp = "C" if o.right is OptionRight.CALL else "P"
    return f"{o.underlying} {o.expiry.isoformat()} {o.strike:g}{cp}"


def _side(ctx: HousekeepingContext, o: OptionView) -> str:
    key = "side.long" if o.is_long else "side.short"
    return ctx.tr(MESSAGES[key], n=fmt_qty(o.contracts), label=label(o))


def _money_state(ctx: HousekeepingContext, o: OptionView) -> str:
    if o.spot is None:
        return ctx.tr(MESSAGES["state.no_spot"])
    if o.in_the_money:
        return ctx.tr(MESSAGES["state.itm"], amount=price(o.intrinsic or 0.0, o.currency))
    s = o.spot.value
    gap = abs(s - o.strike)
    if gap < _EPS:
        return ctx.tr(MESSAGES["state.atm"])
    return ctx.tr(MESSAGES["state.otm"], amount=price(gap, o.currency))


def _option_facts(o: OptionView) -> dict[str, object]:
    return {
        "instrument_key": o.key,
        "underlying": o.underlying,
        "right": o.right,
        "strike": o.strike,
        "expiry": o.expiry,
        "contracts": o.quantity,
        "multiplier": o.multiplier,
        "trading_days_to_expiry": o.trading_days,
        "spot": o.spot.value if o.spot else None,
        "spot_date": o.spot.day if o.spot else None,
        "spot_source": o.spot.source if o.spot else None,
        "intrinsic_per_share": o.intrinsic,
        "moneyness": round(o.moneyness, 6) if o.moneyness is not None else None,
    }


def _no_spot(ctx: HousekeepingContext, check_id: str, keys: list[str]) -> Iterator[CheckOutput]:
    if keys:
        yield ctx.not_evaluated(
            check_id,
            NotEvaluatedReason.MISSING_DATA,
            ctx.tr(MESSAGES["ne.no_spot"], keys=", ".join(keys)),
            instrument_keys=keys,
        )


def _available_funds(ctx: HousekeepingContext) -> tuple[float | None, str]:
    """Money available to pay for delivered shares, base currency."""
    summary = ctx.snapshot.summary
    if summary.available_funds is not None:
        return float(summary.available_funds), "available_funds"
    if account_kind(ctx) in ("cash", "ira_cash"):
        settled = extras_of(ctx).settled_cash
        if settled is not None:
            return float(settled), "settled_cash"
        return float(summary.cash), "cash"
    return None, "unknown"


# -- OP-1 expiry -----------------------------------------------------------------


@register_check(
    CHECK_EXPIRY,
    family=CheckFamily.OPTIONS,
    research_ids=("OP-1",),
    params={"days_ahead": 5, "near_band": 0.02},
    description={"en": "Option expirations", "zh": "期权到期"},
)
def check_expiry(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    book = option_book(ctx)
    days_ahead = int(ctx.param(CHECK_EXPIRY, "days_ahead"))
    band = ctx.param(CHECK_EXPIRY, "near_band")
    if book.missing_terms:
        yield ctx.not_evaluated(
            CHECK_EXPIRY,
            NotEvaluatedReason.MISSING_DATA,
            ctx.tr(MESSAGES["ne.terms"], keys=", ".join(book.missing_terms)),
            instrument_keys=book.missing_terms,
        )
    if book.expired:
        yield ctx.not_evaluated(
            CHECK_EXPIRY,
            NotEvaluatedReason.NOT_APPLICABLE,
            ctx.tr(MESSAGES["ne.expired"], keys=", ".join(book.expired)),
            instrument_keys=book.expired,
        )
    by_expiry: dict[date, list[OptionView]] = {}
    for o in book.options:
        if o.trading_days <= days_ahead:
            by_expiry.setdefault(o.expiry, []).append(o)
    for expiry, opts in sorted(by_expiry.items()):
        tdays = opts[0].trading_days
        items: list[str] = []
        lines: list[dict[str, object]] = []
        severity = Severity.INFO
        for o in opts:
            sev = Severity.INFO
            near = o.moneyness is not None and abs(o.moneyness) < band
            if not o.is_long and tdays == 0 and (o.in_the_money or near):
                sev = Severity.CRITICAL
            elif tdays <= 1 and (not o.is_long or o.in_the_money):
                sev = Severity.WARNING
            if sev.rank > severity.rank:
                severity = sev
            items.append(
                ctx.tr(MESSAGES["op1.item"], side=_side(ctx, o), state=_money_state(ctx, o))
            )
            lines.append(_option_facts(o) | {"severity": sev})
        when = (
            ctx.tr(MESSAGES["when.today"])
            if tdays == 0
            else ctx.tr(MESSAGES["when.day" if tdays == 1 else "when.days"], n=tdays)
        )
        title_key = "op1.title.one" if len(opts) == 1 else "op1.title.many"
        body = ctx.tr(MESSAGES["op1.body"], items="\n".join(f"- {i}" for i in items))
        body += "\n\n" + ctx.tr(MESSAGES["cutoff"])
        yield ctx.result(
            CHECK_EXPIRY,
            severity=severity,
            title=ctx.tr(MESSAGES[title_key], n=len(opts), date=expiry.isoformat(), when=when),
            body=body,
            facts={
                "expiry": expiry,
                "trading_days_to_expiry": tdays,
                "n_positions": len(opts),
                "positions": lines,
            },
            instrument_keys=[o.key for o in opts],
            deadline=expiry,
            dedupe_key=f"{CHECK_EXPIRY}:{ctx.account_id}:{expiry.isoformat()}",
        )


# -- OP-2 moneyness into expiry --------------------------------------------------


@register_check(
    CHECK_MONEYNESS,
    family=CheckFamily.OPTIONS,
    research_ids=("OP-2",),
    params={"days_ahead": 5, "near_band": 0.02},
    description={"en": "In or near the money into expiry", "zh": "临近到期的实值或近平值期权"},
)
def check_moneyness(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    days_ahead = int(ctx.param(CHECK_MONEYNESS, "days_ahead"))
    band = ctx.param(CHECK_MONEYNESS, "near_band")
    no_spot: list[str] = []
    funds, funds_source = _available_funds(ctx)
    # Net cash paid (base currency) if every option in the money on one expiry date
    # is exercised or assigned: purchases (long calls, short puts) minus sales (long
    # puts, short calls). The funds test uses this total, so two exercises that each
    # fit but together do not are caught, and a spread whose legs offset is not.
    net_cost: dict[date, float] = {}
    for o in option_book(ctx).options:
        if o.trading_days <= days_ahead and o.in_the_money:
            sign = 1.0 if (o.right is OptionRight.CALL) == o.is_long else -1.0
            net_cost[o.expiry] = net_cost.get(o.expiry, 0.0) + sign * o.shares * o.strike * o.fx
    for o in option_book(ctx).options:
        if o.trading_days > days_ahead:
            continue
        if o.spot is None or o.moneyness is None:
            no_spot.append(o.key)
            continue
        itm = bool(o.in_the_money)
        if not itm and abs(o.moneyness) >= band:
            continue
        cur = o.currency
        s = o.spot.value
        facts = _option_facts(o) | {
            "in_the_money": itm,
            "near_band": band,
            "shares": o.shares,
            "available_funds": funds,
            "available_funds_source": funds_source,
        }
        severity = Severity.WARNING
        parts: list[str] = []
        if itm:
            notional = o.shares * o.strike
            facts["strike_notional"] = round(notional, 2)
            buys = (o.right is OptionRight.CALL) == o.is_long  # long call / short put
            held = stock_quantity(ctx, o.underlying)
            facts["shares_held"] = held
            expiry_net = net_cost.get(o.expiry, 0.0)
            facts["expiry_net_cost_base"] = round(expiry_net, 2)
            if o.is_long:
                key = "op2.long_call" if o.right is OptionRight.CALL else "op2.long_put"
            else:
                key = "op2.short_call" if o.right is OptionRight.CALL else "op2.short_put"
            parts.append(
                ctx.tr(
                    MESSAGES[key],
                    shares=fmt_qty(o.shares),
                    und=o.underlying,
                    strike=price(o.strike, cur),
                    amount=money(notional, cur),
                )
            )
            if buys:
                cost_base = notional * o.fx
                facts["cost_base"] = round(cost_base, 2)
                if funds is None:
                    parts.append(ctx.tr(MESSAGES["op2.funds_unknown"]))
                elif expiry_net > funds + _EPS:
                    severity = Severity.CRITICAL
                    base = ctx.snapshot.base_currency
                    if abs(expiry_net - cost_base) > 0.005:
                        parts.append(
                            ctx.tr(
                                MESSAGES["op2.net_cost"],
                                date=o.expiry.isoformat(),
                                net=money(expiry_net, base),
                            )
                        )
                    parts.append(ctx.tr(MESSAGES["op2.funds_short"], funds=money(funds, base)))
            else:
                # Shares leave the account: a short stock position unless held.
                remaining = held - o.shares
                if remaining < -_EPS:
                    facts["resulting_short_shares"] = -remaining
                    parts.append(
                        ctx.tr(
                            MESSAGES["op2.uncovered" if held >= 0 else "op2.short_more"],
                            held=fmt_qty(abs(held)),
                            short=fmt_qty(-remaining),
                            und=o.underlying,
                        )
                    )
            title = ctx.tr(
                MESSAGES["op2.title.itm"],
                label=label(o),
                amount=price(o.intrinsic or 0.0, cur),
                date=o.expiry.isoformat(),
            )
        else:
            parts.append(
                ctx.tr(
                    MESSAGES["op2.near"],
                    side=_side(ctx, o),
                    pct=fmt_pct(abs(o.moneyness), 2),
                    spot=price(s, cur),
                    strike=price(o.strike, cur),
                )
            )
            title = ctx.tr(MESSAGES["op2.title.near"], label=label(o), date=o.expiry.isoformat())
        parts.append(ctx.tr(MESSAGES["cutoff"]))
        yield ctx.result(
            CHECK_MONEYNESS,
            severity=severity,
            title=title,
            body="\n\n".join(parts),
            facts=facts,
            instrument_keys=[o.key, o.underlying],
            deadline=o.expiry,
            dedupe_key=f"{CHECK_MONEYNESS}:{ctx.account_id}:{o.key}",
        )
    yield from _no_spot(ctx, CHECK_MONEYNESS, no_spot)


# -- OP-3 automatic exercise that costs more than it brings ----------------------


@register_check(
    CHECK_EXERCISE_COST,
    family=CheckFamily.OPTIONS,
    research_ids=("OP-3",),
    params={"days_ahead": 5, "option_commission": 0.65, "stock_exit_cost_per_share": 0.03},
    description={"en": "Automatic exercise surprise", "zh": "意外的自动行权"},
)
def check_auto_exercise_cost(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    days_ahead = int(ctx.param(CHECK_EXERCISE_COST, "days_ahead"))
    commission = ctx.param(CHECK_EXERCISE_COST, "option_commission")
    per_share = ctx.param(CHECK_EXERCISE_COST, "stock_exit_cost_per_share")
    instructions = extras_of(ctx).exercise_instructions
    no_spot: list[str] = []
    for o in option_book(ctx).options:
        if not o.is_long or o.trading_days > days_ahead:
            continue
        if o.spot is None:
            no_spot.append(o.key)
            continue
        if not o.in_the_money:
            continue
        value = (o.intrinsic or 0.0) * o.multiplier
        cost = commission + per_share * o.multiplier
        if value >= cost - _EPS:
            continue
        cur = o.currency
        parts = [
            ctx.tr(
                MESSAGES["op3.body"],
                label=label(o),
                intrinsic=price(o.intrinsic or 0.0, cur),
                value=money(value, cur),
                cost=money(cost, cur),
                shares=fmt_qty(o.shares),
                und=o.underlying,
            )
        ]
        instruction = (instructions or {}).get(o.key)
        if instruction:
            known = f"instruction.{instruction.strip().lower()}"
            shown = ctx.tr(MESSAGES[known]) if known in MESSAGES else instruction
            parts.append(ctx.tr(MESSAGES["op3.on_file"], instruction=shown))
        yield ctx.result(
            CHECK_EXERCISE_COST,
            severity=Severity.INFO,
            title=ctx.tr(MESSAGES["op3.title"], label=label(o)),
            body="\n\n".join(parts),
            facts=_option_facts(o)
            | {
                "intrinsic_per_contract": round(value, 2),
                "exit_cost_per_contract": round(cost, 2),
                "option_commission": commission,
                "stock_exit_cost_per_share": per_share,
                "instruction_on_file": instruction,
            },
            instrument_keys=[o.key],
            deadline=o.expiry,
            assumptions=[ctx.tr(MESSAGES["op3.assumption"])],
            dedupe_key=f"{CHECK_EXERCISE_COST}:{ctx.account_id}:{o.key}",
        )
    yield from _no_spot(ctx, CHECK_EXERCISE_COST, no_spot)


# -- OP-4 early assignment before an ex-dividend date ----------------------------


@register_check(
    CHECK_EARLY_DIVIDEND,
    family=CheckFamily.OPTIONS,
    research_ids=("OP-4",),
    params={"days_ahead": 5},
    description={
        "en": "Early-assignment risk before ex-dividend dates",
        "zh": "除息日前的提前指派风险",
    },
)
def check_early_assignment_dividend(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    days_ahead = int(ctx.param(CHECK_EARLY_DIVIDEND, "days_ahead"))
    cal = calendar(ctx)
    shorts = [o for o in option_book(ctx).options if not o.is_long and o.right is OptionRight.CALL]
    if not shorts:
        return
    upcoming: dict[str, list] = {}
    for d in ctx.dividend_events():
        if d.ex_date > ctx.as_of and cal.trading_days_until(ctx.as_of, d.ex_date) <= days_ahead:
            upcoming.setdefault(d.symbol.upper(), []).append(d)
    no_spot: list[str] = []
    no_amount: list[str] = []
    no_price: list[str] = []
    long_call_unds = {
        o.underlying for o in option_book(ctx).options if o.is_long and o.right is OptionRight.CALL
    }
    at_risk: list[tuple[OptionView, DividendEvent, float, str, float, float]] = []
    for o in shorts:
        # Holders exercise on the trading day before the ex-date, so the call
        # must still be alive then (an expiry on that day counts).
        divs = [
            d
            for d in upcoming.get(o.underlying, [])
            if cal.previous_trading_day(d.ex_date) <= o.expiry
        ]
        if not divs:
            continue
        if o.spot is None:
            no_spot.append(o.key)
            continue
        s = o.spot.value
        if s <= o.strike + _EPS:
            continue
        d = divs[0]
        if d.amount_per_share is None:
            no_amount.append(o.key)
            continue
        opt_price, price_source = option_price(ctx, o)
        if opt_price is None:
            no_price.append(o.key)
            continue
        intrinsic = s - o.strike
        extrinsic = opt_price - intrinsic
        if extrinsic >= d.amount_per_share - _EPS:
            continue
        at_risk.append((o, d, opt_price, price_source, intrinsic, extrinsic))

    # The shares held cover the calls one after another, the likeliest
    # assignment (least time value) first, so two calls never share one lot.
    covered: dict[str, float] = {}
    left: dict[str, float] = {}
    for o, *_ in sorted(at_risk, key=lambda x: (x[5], x[0].strike, x[0].key)):
        if o.underlying not in left:
            left[o.underlying] = max(stock_quantity(ctx, o.underlying), 0.0)
        take = min(left[o.underlying], o.shares)
        covered[o.key] = take
        left[o.underlying] -= take

    for o, d, opt_price, price_source, intrinsic, extrinsic in at_risk:
        exercise_day = cal.previous_trading_day(d.ex_date)
        critical = cal.next_trading_day(ctx.as_of) == d.ex_date
        # Seen from a weekend or holiday, the last day to exercise for the dividend
        # may already be over: the assignment, if any, has happened.
        exercise_passed = exercise_day < ctx.as_of
        cur = o.currency
        owed = d.amount_per_share * o.shares
        held = stock_quantity(ctx, o.underlying)
        cover = covered[o.key]
        short_shares = o.shares - cover
        parts = [
            ctx.tr(
                MESSAGES["op4.body.passed" if exercise_passed else "op4.body"],
                side=_side(ctx, o),
                itm=price(intrinsic, cur),
                extrinsic=price(max(extrinsic, 0.0), cur),
                source=ctx.tr(MESSAGES[f"src.{price_source}"]),
                div=price(d.amount_per_share, cur),
                ex=d.ex_date.isoformat(),
                day=exercise_day.isoformat(),
            )
        ]
        if cover > _EPS:
            parts.append(
                ctx.tr(
                    MESSAGES["op4.covered"],
                    shares=fmt_qty(cover),
                    und=o.underlying,
                    owed=money(d.amount_per_share * cover, cur),
                )
            )
        if short_shares > _EPS:
            parts.append(
                ctx.tr(
                    MESSAGES["op4.uncovered"],
                    shares=fmt_qty(short_shares),
                    und=o.underlying,
                    owed=money(d.amount_per_share * short_shares, cur),
                )
            )
            if cover <= _EPS and held > _EPS:
                parts.append(ctx.tr(MESSAGES["op4.shares_used"], und=o.underlying))
        if o.underlying in long_call_unds:
            parts.append(ctx.tr(MESSAGES["op4.spread"]))
        notes = []
        if d.estimated:
            notes.append(ctx.tr(MESSAGES["op4.estimated"]))
        yield ctx.result(
            CHECK_EARLY_DIVIDEND,
            severity=Severity.CRITICAL if critical else Severity.WARNING,
            title=ctx.tr(
                MESSAGES["op4.title"], label=label(o), und=o.underlying, ex=d.ex_date.isoformat()
            ),
            body="\n\n".join(parts),
            facts=_option_facts(o)
            | {
                "option_price": opt_price,
                "option_price_source": price_source,
                "time_value": round(extrinsic, 4),
                "dividend_per_share": d.amount_per_share,
                "dividend_source": d.source,
                "dividend_estimated": d.estimated,
                "ex_date": d.ex_date,
                "likely_exercise_date": exercise_day,
                "dividend_on_position": round(owed, 2),
                "shares": o.shares,
                "shares_held": held,
                "shares_covered": cover,
            },
            instrument_keys=[o.key, o.underlying],
            deadline=d.ex_date if exercise_passed else exercise_day,
            assumptions=notes,
            dedupe_key=f"{CHECK_EARLY_DIVIDEND}:{ctx.account_id}:{o.key}:{d.ex_date.isoformat()}",
        )
    yield from _no_spot(ctx, CHECK_EARLY_DIVIDEND, no_spot)
    if no_amount:
        yield ctx.not_evaluated(
            CHECK_EARLY_DIVIDEND,
            NotEvaluatedReason.MISSING_DATA,
            ctx.tr(MESSAGES["ne.no_div_amount"], keys=", ".join(no_amount)),
            instrument_keys=no_amount,
        )
    if no_price:
        yield ctx.not_evaluated(
            CHECK_EARLY_DIVIDEND,
            NotEvaluatedReason.MISSING_DATA,
            ctx.tr(MESSAGES["ne.no_price"], keys=", ".join(no_price)),
            instrument_keys=no_price,
        )


# -- OP-5 pin risk ---------------------------------------------------------------


@register_check(
    CHECK_PIN,
    family=CheckFamily.OPTIONS,
    research_ids=("OP-5",),
    params={"band_pct": 0.005, "band_min": 0.10},
    description={"en": "Pin risk at expiry", "zh": "到期时的 pin risk"},
)
def check_pin_risk(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    band_pct = ctx.param(CHECK_PIN, "band_pct")
    band_min = ctx.param(CHECK_PIN, "band_min")
    no_close: list[str] = []
    for o in option_book(ctx).options:
        if o.is_long or o.expiry != ctx.as_of or not o.physically_settled:
            continue
        close = ctx.close_on(o.underlying, ctx.as_of)
        if close is None:
            # The pin band is about expiry-day prices; an older price says nothing.
            no_close.append(o.key)
            continue
        band = max(band_pct * o.strike, band_min)
        gap = close - o.strike
        if abs(gap) > band + _EPS:
            continue
        cur = o.currency
        yield ctx.result(
            CHECK_PIN,
            severity=Severity.WARNING,
            title=ctx.tr(MESSAGES["op5.title"], label=label(o)),
            body=ctx.tr(
                MESSAGES["op5.body"],
                und=o.underlying,
                close=price(close, cur),
                side=_side(ctx, o),
                strike=price(o.strike, cur),
                band=price(band, cur),
                shares=fmt_qty(o.shares),
            ),
            facts=_option_facts(o)
            | {"close": close, "distance": round(gap, 4), "band": round(band, 4)},
            instrument_keys=[o.key, o.underlying],
            deadline=o.expiry,
            dedupe_key=f"{CHECK_PIN}:{ctx.account_id}:{o.key}",
        )
    if no_close:
        yield ctx.not_evaluated(
            CHECK_PIN,
            NotEvaluatedReason.MISSING_DATA,
            ctx.tr(MESSAGES["ne.no_close"], keys=", ".join(no_close)),
            instrument_keys=no_close,
        )


# -- OP-6 post-expiry margin -----------------------------------------------------


@register_check(
    CHECK_POST_EXPIRY,
    family=CheckFamily.OPTIONS,
    research_ids=("OP-6", "MG-4"),
    params={
        "days_ahead": 3,
        "warning_share": 0.10,
        "new_position_rate": 0.50,
        "long_maintenance_rate": 0.25,
        "short_maintenance_rate": 0.30,
    },
    description={"en": "Post-expiry margin", "zh": "到期后的保证金"},
)
def check_post_expiry_margin(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    days_ahead = int(ctx.param(CHECK_POST_EXPIRY, "days_ahead"))
    warn_share = ctx.param(CHECK_POST_EXPIRY, "warning_share")
    book = option_book(ctx)
    expiring = [o for o in book.options if o.trading_days <= days_ahead]
    if not expiring:
        return
    nlv = ctx.snapshot.net_liquidation
    base = ctx.snapshot.base_currency
    next_expiry = min(o.expiry for o in expiring)
    supplied = extras_of(ctx).margin.post_expiration_excess
    if supplied is not None:
        if supplied >= warn_share * nlv:
            return
        severity = Severity.CRITICAL if supplied < 0 else Severity.WARNING
        yield ctx.result(
            CHECK_POST_EXPIRY,
            severity=severity,
            title=ctx.tr(MESSAGES["op6.title.broker"], amount=money(supplied, base)),
            body=ctx.tr(
                MESSAGES["op6.body.broker"],
                amount=money(supplied, base),
                pct=fmt_pct(supplied / nlv) if nlv > 0 else "—",
            )
            + "\n\n"
            + ctx.tr(MESSAGES["op6.ibkr"]),
            facts={
                "post_expiration_excess": supplied,
                "net_liquidation": nlv,
                "share_of_net_liquidation": supplied / nlv if nlv > 0 else None,
                "source": extras_of(ctx).margin.source or "broker",
            },
            instrument_keys=[o.key for o in expiring],
            deadline=next_expiry,
            dedupe_key=f"{CHECK_POST_EXPIRY}:{ctx.account_id}:{next_expiry.isoformat()}",
        )
        return
    missing = [o.key for o in expiring if o.spot is None]
    if missing:
        yield ctx.not_evaluated(
            CHECK_POST_EXPIRY,
            NotEvaluatedReason.MISSING_DATA,
            ctx.tr(MESSAGES["ne.no_spot"], keys=", ".join(missing)),
            instrument_keys=missing,
        )
        return
    yield from _simulate_post_expiry(ctx, expiring, next_expiry, warn_share)


def _simulate_post_expiry(
    ctx: HousekeepingContext, expiring: list[OptionView], next_expiry: date, warn_share: float
) -> Iterator[CheckOutput]:
    exercised = [o for o in expiring if o.in_the_money]
    if not exercised:
        return
    snap = ctx.snapshot
    nlv = snap.net_liquidation
    base = snap.base_currency
    kind = account_kind(ctx)
    # Shares delivered per underlying (signed) and the cash paid for them (base).
    delivered: dict[str, float] = {}
    cash_change = 0.0
    for o in exercised:
        sign = 1.0 if (o.right is OptionRight.CALL) == o.is_long else -1.0
        delivered[o.underlying] = delivered.get(o.underlying, 0.0) + sign * o.shares
        cash_change -= sign * o.shares * o.strike * o.fx
    exercised_keys = {o.key for o in exercised}
    expiring_keys = {o.key for o in expiring}
    if kind in ("cash", "ira_cash", "ira_margin"):
        # No borrowing: the cash must cover purchases, and short stock is not allowed.
        cash_after = snap.summary.cash + cash_change
        shorts = [u for u, q in delivered.items() if stock_quantity(ctx, u) + q < -_EPS]
        if cash_after >= -_EPS and not shorts:
            return
        body = ctx.tr(
            MESSAGES["op6.body.cash"],
            cash=money(snap.summary.cash, base),
            after=money(cash_after, base),
        )
        if shorts:
            body += "\n\n" + ctx.tr(MESSAGES["op6.short_stock"], und=", ".join(sorted(shorts)))
        yield ctx.result(
            CHECK_POST_EXPIRY,
            severity=Severity.CRITICAL,
            title=ctx.tr(MESSAGES["op6.title.cash"], after=money(cash_after, base)),
            body=body + "\n\n" + ctx.tr(MESSAGES["op6.ibkr"]),
            facts={
                "method": "cash_simulation",
                "account_kind": kind,
                "cash": snap.summary.cash,
                "cash_change": round(cash_change, 2),
                "cash_after": round(cash_after, 2),
                "delivered_shares": delivered,
                "short_stock_after": shorts,
            },
            instrument_keys=sorted(exercised_keys),
            deadline=next_expiry,
            assumptions=[ctx.tr(MESSAGES["op6.a.itm"])],
            dedupe_key=f"{CHECK_POST_EXPIRY}:{ctx.account_id}:{next_expiry.isoformat()}",
        )
        return
    new_rate = ctx.param(CHECK_POST_EXPIRY, "new_position_rate")
    long_rate = ctx.param(CHECK_POST_EXPIRY, "long_maintenance_rate")
    short_rate = ctx.param(CHECK_POST_EXPIRY, "short_maintenance_rate")
    # Equity after expiry: options in the money turn into stock and cash worth their
    # intrinsic value; the rest expire worthless. Long options that remain are not
    # part of equity with loan value.
    equity = nlv
    for o in expiring:
        equity -= o.position.market_value_base
        if o.key in exercised_keys:
            sign = 1.0 if o.is_long else -1.0
            equity += sign * (o.intrinsic or 0.0) * o.shares * o.fx
    remaining_long_options = sum(
        p.market_value_base
        for p in snap.positions
        if p.instrument.is_option and p.quantity > 0 and p.key not in expiring_keys
    )
    equity -= remaining_long_options
    requirement = 0.0
    for p in snap.positions:
        if not is_linear(p) or p.instrument.symbol.upper() in delivered:
            continue
        rate = long_rate if p.market_value_base >= 0 else short_rate
        requirement += rate * abs(p.market_value_base)
    for und, add in delivered.items():
        s = next(o.spot.value * o.fx for o in exercised if o.underlying == und and o.spot)
        before = stock_quantity(ctx, und)
        after = before + add
        # Shares already held on the same side keep the maintenance rate; shares
        # that open or extend a position are new and need the Reg T rate.
        if before * after > 0:
            kept = before if abs(after) > abs(before) else after
        else:
            kept = 0.0
        new = after - kept
        kept_rate = long_rate if kept >= 0 else short_rate
        requirement += kept_rate * abs(kept) * s + new_rate * abs(new) * s
    excess = equity - requirement
    if excess >= warn_share * nlv:
        return
    severity = Severity.CRITICAL if excess < 0 else Severity.WARNING
    notes = [ctx.tr(MESSAGES["op6.a.itm"]), ctx.tr(MESSAGES["op6.a.lower_bound"])]
    if kind is None:
        notes.append(ctx.tr(MESSAGES["op6.a.margin_assumed"]))
    yield ctx.result(
        CHECK_POST_EXPIRY,
        severity=severity,
        title=ctx.tr(MESSAGES["op6.title.sim"], amount=money(-excess, base))
        if excess < 0
        else ctx.tr(MESSAGES["op6.title.sim_low"], amount=money(excess, base)),
        body=ctx.tr(
            MESSAGES["op6.body.sim"],
            equity=money(equity, base),
            req=money(requirement, base),
            excess=money(excess, base),
            new_rate=fmt_pct(new_rate, 0),
        )
        + "\n\n"
        + ctx.tr(MESSAGES["op6.ibkr"]),
        facts={
            "method": "margin_simulation",
            "account_kind": kind,
            "net_liquidation": nlv,
            "equity_after": round(equity, 2),
            "requirement_after": round(requirement, 2),
            "excess_after": round(excess, 2),
            "deficit": round(-excess, 2) if excess < 0 else 0.0,
            "remaining_long_options_value": round(remaining_long_options, 2),
            "delivered_shares": delivered,
            "new_position_rate": new_rate,
            "long_maintenance_rate": long_rate,
            "short_maintenance_rate": short_rate,
        },
        instrument_keys=sorted(exercised_keys),
        deadline=next_expiry,
        assumptions=notes,
        dedupe_key=f"{CHECK_POST_EXPIRY}:{ctx.account_id}:{next_expiry.isoformat()}",
    )


# -- OP-7 deep in-the-money short ------------------------------------------------


@register_check(
    CHECK_DEEP_ITM,
    family=CheckFamily.OPTIONS,
    research_ids=("OP-7",),
    params={"max_time_value": 0.05, "min_days_to_expiry": 5},
    description={"en": "Deep in-the-money short options", "zh": "深度实值的空头期权"},
)
def check_deep_itm_short(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    max_tv = ctx.param(CHECK_DEEP_ITM, "max_time_value")
    min_days = ctx.param(CHECK_DEEP_ITM, "min_days_to_expiry")
    no_spot: list[str] = []
    no_price: list[str] = []
    for o in option_book(ctx).options:
        if o.is_long or (o.expiry - ctx.as_of).days <= min_days:
            continue
        if o.spot is None:
            no_spot.append(o.key)
            continue
        if not o.in_the_money:
            continue
        opt_price, source = option_price(ctx, o)
        if opt_price is None:
            no_price.append(o.key)
            continue
        extrinsic = opt_price - (o.intrinsic or 0.0)
        if extrinsic >= max_tv - _EPS:
            continue
        cur = o.currency
        yield ctx.result(
            CHECK_DEEP_ITM,
            severity=Severity.INFO,
            title=ctx.tr(MESSAGES["op7.title"], label=label(o)),
            body=ctx.tr(
                MESSAGES["op7.body"],
                side=_side(ctx, o),
                itm=price(o.intrinsic or 0.0, cur),
                extrinsic=price(max(extrinsic, 0.0), cur),
                source=ctx.tr(MESSAGES[f"src.{source}"]),
                days=(o.expiry - ctx.as_of).days,
                shares=fmt_qty(o.shares),
                und=o.underlying,
            ),
            facts=_option_facts(o)
            | {
                "option_price": opt_price,
                "option_price_source": source,
                "time_value": round(extrinsic, 4),
                "days_to_expiry": (o.expiry - ctx.as_of).days,
                "shares": o.shares,
            },
            instrument_keys=[o.key, o.underlying],
            dedupe_key=f"{CHECK_DEEP_ITM}:{ctx.account_id}:{o.key}",
        )
    yield from _no_spot(ctx, CHECK_DEEP_ITM, no_spot)
    if no_price:
        yield ctx.not_evaluated(
            CHECK_DEEP_ITM,
            NotEvaluatedReason.MISSING_DATA,
            ctx.tr(MESSAGES["ne.no_price"], keys=", ".join(no_price)),
            instrument_keys=no_price,
        )


# -- OP-8 adjusted options -------------------------------------------------------


@register_check(
    CHECK_ADJUSTED,
    family=CheckFamily.OPTIONS,
    research_ids=("OP-8", "CX-4"),
    description={"en": "Adjusted (non-standard) options", "zh": "调整后的（非标准）期权"},
)
def check_adjusted(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    for o in option_book(ctx).options:
        quote = ctx.option_quotes.get(o.key)
        deliverable = o.multiplier
        if quote is not None and abs(quote.multiplier - STANDARD_DELIVERABLE) > _EPS:
            deliverable = float(quote.multiplier)
        if abs(deliverable - STANDARD_DELIVERABLE) < _EPS:
            continue
        yield ctx.result(
            CHECK_ADJUSTED,
            severity=Severity.INFO,
            title=ctx.tr(MESSAGES["op8.title"], label=label(o)),
            body=ctx.tr(
                MESSAGES["op8.body"],
                label=label(o),
                deliverable=fmt_qty(deliverable),
                und=o.underlying,
            ),
            facts=_option_facts(o) | {"deliverable_shares": deliverable},
            instrument_keys=[o.key],
            dedupe_key=f"{CHECK_ADJUSTED}:{ctx.account_id}:{o.key}",
        )


# -- text ------------------------------------------------------------------------

MESSAGES: dict[str, Text] = {
    "side.long": {"en": "long {n} {label}", "zh": "多头 {n} 张 {label}"},
    "side.short": {"en": "short {n} {label}", "zh": "空头 {n} 张 {label}"},
    "state.itm": {"en": "in the money by {amount}", "zh": "实值 {amount}"},
    "state.otm": {"en": "out of the money by {amount}", "zh": "虚值 {amount}"},
    "state.atm": {"en": "exactly at the strike", "zh": "恰好等于行权价"},
    "state.no_spot": {"en": "underlying price unknown", "zh": "标的价格未知"},
    "src.quote_mid": {"en": "quote mid", "zh": "报价中间价"},
    "src.mark": {"en": "broker mark", "zh": "券商标记价"},
    "when.today": {"en": "today", "zh": "今天"},
    "when.day": {"en": "next trading day", "zh": "下一个交易日"},
    "when.days": {"en": "in {n} trading days", "zh": "还有 {n} 个交易日"},
    "cutoff": {
        "en": "Options $0.01 or more in the money at the close are exercised automatically. "
        "The holder's deadline for exercise decisions is 17:30 ET on expiry day; IBKR takes "
        "instructions until 17:25 ET (earlier on early-close days).",
        "zh": "收盘时实值 0.01 美元或以上的期权会被自动行权。持有人决定是否行权的截止时间是"
        "到期日美东时间 17:30；IBKR 接受指令到美东时间 17:25（提前收市日更早）。",
    },
    "op1.title.one": {
        "en": "1 option position expires on {date} ({when})",
        "zh": "1 个期权持仓将于 {date} 到期（{when}）",
    },
    "op1.title.many": {
        "en": "{n} option positions expire on {date} ({when})",
        "zh": "{n} 个期权持仓将于 {date} 到期（{when}）",
    },
    "op1.body": {"en": "Expiring:\n{items}", "zh": "即将到期：\n{items}"},
    "op1.item": {"en": "{side} ({state})", "zh": "{side}（{state}）"},
    "op2.title.itm": {
        "en": "{label} is in the money by {amount} going into expiry on {date}",
        "zh": "{label} 临近 {date} 到期，实值 {amount}",
    },
    "op2.title.near": {
        "en": "{label} is near the money going into expiry on {date}",
        "zh": "{label} 临近 {date} 到期，接近平值",
    },
    "op2.long_call": {
        "en": "It will be exercised automatically unless you instruct otherwise: you would "
        "buy {shares} shares of {und} at {strike}, {amount} in total.",
        "zh": "除非另行指示，它会被自动行权：你将以每股 {strike} 买入 {shares} 股 {und}，"
        "共 {amount}。",
    },
    "op2.long_put": {
        "en": "It will be exercised automatically unless you instruct otherwise: you would "
        "sell {shares} shares of {und} at {strike}, {amount} in total.",
        "zh": "除非另行指示，它会被自动行权：你将以每股 {strike} 卖出 {shares} 股 {und}，"
        "共 {amount}。",
    },
    "op2.short_call": {
        "en": "Expect assignment: you would deliver {shares} shares of {und} at {strike}, "
        "{amount} in total.",
        "zh": "预计会被指派：你需要以每股 {strike} 交付 {shares} 股 {und}，共 {amount}。",
    },
    "op2.short_put": {
        "en": "Expect assignment: you would buy {shares} shares of {und} at {strike}, "
        "{amount} in total.",
        "zh": "预计会被指派：你需要以每股 {strike} 买入 {shares} 股 {und}，共 {amount}。",
    },
    "op2.funds_short": {
        "en": "You have {funds} of available funds; this may create a margin deficit, or "
        "IBKR may close the position before the close.",
        "zh": "你的可用资金为 {funds}；这可能造成保证金不足，IBKR 也可能在收盘前平掉该持仓。",
    },
    "op2.net_cost": {
        "en": "Counting every option in the money that expires on {date}, exercise and "
        "assignment would cost {net} net.",
        "zh": "把 {date} 到期的所有实值期权都算上，行权和指派合计净支出 {net}。",
    },
    "op2.funds_unknown": {
        "en": "Available funds were not supplied, so the cost could not be compared with them.",
        "zh": "未提供可用资金数据，因此无法将这笔金额与之比较。",
    },
    "op2.uncovered": {
        "en": "You hold {held} shares of {und}, so this would leave you short {short} shares.",
        "zh": "你持有 {held} 股 {und}，因此这会使你形成 {short} 股的空头头寸。",
    },
    "op2.short_more": {
        "en": "You are already short {held} shares of {und}, so this would leave you short "
        "{short} shares.",
        "zh": "你已持有 {held} 股 {und} 的空头，因此这会使空头增加到 {short} 股。",
    },
    "op2.near": {
        "en": "Your {side} is {pct} from the strike ({spot} against {strike}). Whether it "
        "ends in the money depends on the last trades and on after-hours moves.",
        "zh": "你的{side}距行权价 {pct}（标的 {spot}，行权价 {strike}）。到期时是否实值"
        "取决于最后的成交和盘后走势。",
    },
    "op3.title": {
        "en": "{label}: automatic exercise would cost more than it brings",
        "zh": "{label}：自动行权的成本高于其价值",
    },
    "op3.body": {
        "en": "{label} is in the money by only {intrinsic} per share ({value} per contract), "
        "less than the estimated {cost} per contract it costs to sell the delivered shares. "
        "Automatic exercise would give you {shares} shares of {und} and a loss after costs. "
        "If you want cash only, close it or submit a do-not-exercise instruction; IBKR takes "
        "it until 17:25 ET on expiry day.",
        "zh": "{label} 每股只有 {intrinsic} 的实值（每张 {value}），低于卖出交割股票的估计成本"
        "（每张 {cost}）。自动行权会让你得到 {shares} 股 {und}，扣除成本后亏损。如果你只想要"
        "现金，请平仓或提交不行权指令；IBKR 接受该指令到到期日美东时间 17:25。",
    },
    "op3.on_file": {
        "en": "An instruction is already on file for this option: {instruction}.",
        "zh": "该期权已有指令在案：{instruction}。",
    },
    "instruction.exercise": {"en": "exercise", "zh": "行权"},
    "instruction.lapse": {"en": "lapse (do not exercise)", "zh": "放弃行权"},
    "op3.assumption": {
        "en": "Cost per contract = option commission + an estimate per share for commission, "
        "fees and half the bid/ask spread when selling the shares. Both are settings.",
        "zh": "每张成本 = 期权佣金 + 卖出股票时每股的佣金、费用和半个买卖价差的估计。"
        "两者都可在设置中调整。",
    },
    "op4.title": {
        "en": "{label} may be assigned early before {und} goes ex-dividend on {ex}",
        "zh": "{und} 于 {ex} 除息前，{label} 可能被提前指派",
    },
    "op4.body": {
        "en": "Your {side} is {itm} in the money with only {extrinsic} of time value "
        "({source}), less than the {div} dividend going ex on {ex}. Holders are likely to "
        "exercise on {day}.",
        "zh": "你的{side}实值 {itm}，时间价值只有 {extrinsic}（{source}），低于 {ex} 除息的"
        "每股 {div} 股息。持有人很可能在 {day} 行权。",
    },
    "op4.body.passed": {
        "en": "Your {side} is {itm} in the money with only {extrinsic} of time value "
        "({source}), less than the {div} dividend going ex on {ex}. Holders who wanted the "
        "dividend had to exercise by {day}; check the account for an assignment notice "
        "before the market opens.",
        "zh": "你的{side}实值 {itm}，时间价值只有 {extrinsic}（{source}），低于 {ex} 除息的"
        "每股 {div} 股息。想拿到股息的持有人须在 {day} 之前行权；请在开盘前查看账户是否"
        "收到指派通知。",
    },
    "op4.covered": {
        "en": "Your {shares} shares of {und} would be called away before the ex-date, so you "
        "would not receive the {owed} dividend on them.",
        "zh": "你的 {shares} 股 {und} 会在除息日前被行权交割，因此你拿不到这部分 {owed} 的股息。",
    },
    "op4.uncovered": {
        "en": "You would be short {shares} {und} on the ex-date and owe the {owed} dividend.",
        "zh": "除息日你将持有 {shares} 股 {und} 的空头，并需支付 {owed} 的股息。",
    },
    "op4.shares_used": {
        "en": "Your {und} shares already cover another short call that is likelier to be assigned.",
        "zh": "你持有的 {und} 股票已用于覆盖另一张更可能被指派的空头看涨期权。",
    },
    "op4.spread": {
        "en": "IBKR may also exercise your long call or close your spread if the account "
        "lacks equity for the dividend.",
        "zh": "如果账户权益不足以支付股息，IBKR 也可能行使你的多头看涨期权或平掉你的价差组合。",
    },
    "op4.estimated": {
        "en": "The dividend date or amount is estimated, not announced.",
        "zh": "股息日期或金额是估算值，尚未公布。",
    },
    "op5.title": {"en": "Pin risk on {label}", "zh": "{label} 存在 pin risk"},
    "op5.body": {
        "en": "{und} closed at {close} against your {side} (strike {strike}), within the "
        "{band} pin band. Whether you get assigned is uncertain and can depend on after-hours "
        "trading until 17:30 ET. You may find an unhedged position of {shares} shares of "
        "{und} on the next trading day.",
        "zh": "{und} 收于 {close}，你的{side}行权价为 {strike}，处于 {band} 的 pin 区间内。"
        "是否被指派不确定，可能取决于美东时间 17:30 之前的盘后交易。下一个交易日你可能会"
        "发现账户里多出 {shares} 股未对冲的 {und}。",
    },
    "op6.title.broker": {
        "en": "Post-expiry excess is {amount}",
        "zh": "到期后的超额流动性为 {amount}",
    },
    "op6.body.broker": {
        "en": "Your broker projects the account's excess liquidity after the coming "
        "expiration at {amount} ({pct} of net liquidation).",
        "zh": "券商预计本次到期后账户的超额流动性为 {amount}（占净清算价值的 {pct}）。",
    },
    "op6.ibkr": {
        "en": "IBKR runs this test from 3 days before expiry and usually starts liquidating "
        "about 2 hours before the close, without a margin call.",
        "zh": "IBKR 从到期前 3 天开始做这项测试，通常在收盘前约 2 小时开始强制平仓，"
        "不会先发追加保证金通知。",
    },
    "op6.title.sim": {
        "en": "If expiring options are exercised, the account would be about {amount} short "
        "of margin",
        "zh": "如果到期期权被行权，账户的保证金缺口约为 {amount}",
    },
    "op6.title.sim_low": {
        "en": "After expiry the margin cushion would be only about {amount}",
        "zh": "到期后保证金缓冲只剩约 {amount}",
    },
    "op6.body.sim": {
        "en": "If every option in the money is exercised or assigned and the rest expire, "
        "equity would be about {equity} against a requirement of at least {req} (new stock "
        "positions at the Reg T {new_rate}), leaving {excess}.",
        "zh": "如果所有实值期权都被行权或指派、其余期权作废，账户权益约为 {equity}，"
        "而保证金要求至少为 {req}（新股票持仓按 Reg T {new_rate} 计算），剩余 {excess}。",
    },
    "op6.title.cash": {
        "en": "Expiring options would leave cash at {after}",
        "zh": "期权到期后现金将变为 {after}",
    },
    "op6.body.cash": {
        "en": "This account cannot borrow. If every option in the money is exercised or "
        "assigned, cash would go from {cash} to {after}.",
        "zh": "此账户不能借款。如果所有实值期权都被行权或指派，现金将从 {cash} 变为 {after}。",
    },
    "op6.short_stock": {
        "en": "It would also leave a short stock position in {und}, which this account "
        "cannot hold.",
        "zh": "这还会在 {und} 上形成股票空头，而此账户不能持有空头。",
    },
    "op6.a.itm": {
        "en": "Options $0.01 or more in the money at the latest close are exercised or "
        "assigned; the others expire.",
        "zh": "按最近收盘价实值 0.01 美元或以上的期权被行权或指派，其余作废。",
    },
    "op6.a.lower_bound": {
        "en": "This is a lower bound: IBKR's house margin is higher, and margin on the "
        "remaining options is not included.",
        "zh": "这是下限：IBKR 的内部保证金要求更高，且未计入剩余期权的保证金。",
    },
    "op6.a.margin_assumed": {
        "en": "The account type is unknown; margin-account rules were assumed.",
        "zh": "账户类型未知，按保证金账户规则计算。",
    },
    "op7.title": {
        "en": "{label} may be assigned early",
        "zh": "{label} 可能被提前指派",
    },
    "op7.body": {
        "en": "Your {side} is {itm} in the money with only {extrinsic} of time value "
        "({source}) and {days} days to expiry. Holders gain little by waiting, so early "
        "assignment is possible at any time; it would move {shares} shares of {und}.",
        "zh": "你的{side}实值 {itm}，时间价值只有 {extrinsic}（{source}），距到期还有 {days} 天。"
        "持有人等待的收益很小，随时可能提前行权；这会涉及 {shares} 股 {und}。",
    },
    "op8.title": {"en": "{label} is an adjusted option", "zh": "{label} 是调整后的期权"},
    "op8.body": {
        "en": "{label} delivers {deliverable} shares of {und} per contract instead of 100, "
        "usually after a split, merger or special dividend. Prices and exercise amounts "
        "differ from standard contracts; check the OCC Information Memo for its terms.",
        "zh": "{label} 每张交割 {deliverable} 股 {und}，而不是 100 股，通常是拆股、合并或特别"
        "股息之后调整的结果。其价格和行权金额与标准合约不同；具体条款请查阅 OCC Information Memo。",
    },
    "ne.terms": {
        "en": "Not checked: expiry, strike or right is missing for {keys}.",
        "zh": "未检查：{keys} 缺少到期日、行权价或期权类型。",
    },
    "ne.expired": {
        "en": "Not checked: {keys} expired before the review date but is still in the "
        "positions; refresh the broker statement.",
        "zh": "未检查：{keys} 已在本次复盘日期之前到期，但仍在持仓中；请刷新券商对账单。",
    },
    "ne.no_spot": {
        "en": "Not checked: no recent price of the underlying for {keys}.",
        "zh": "未检查：{keys} 缺少标的的近期价格。",
    },
    "ne.no_close": {
        "en": "Not checked: no closing price of the underlying on the expiry day for {keys}.",
        "zh": "未检查：{keys} 缺少标的在到期日的收盘价。",
    },
    "ne.no_div_amount": {
        "en": "Not checked: the dividend amount going ex soon is unknown for the underlying "
        "of {keys}.",
        "zh": "未检查：{keys} 的标的即将除息，但股息金额未知。",
    },
    "ne.no_price": {
        "en": "Not checked: no option price (quote or mark) for {keys}.",
        "zh": "未检查：{keys} 缺少期权价格（报价或标记价）。",
    },
}
