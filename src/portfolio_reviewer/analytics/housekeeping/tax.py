"""Tax-related housekeeping checks for a US taxable account.

Rules and test cases: ``data/research/housekeeping-rules.md`` sections 1, 2, 9
and 10 (IRS Publication 550, 26 U.S.C. 1091, 1222, 246(c), Rev. Rul. 2008-5,
Rev. Rul. 66-7). Every result is TAX-PRO: it states the dates and amounts and
their consequence, never which trade to make, and it lists its assumptions.
The app normally sees one account, so every wash-sale statement is a lower
bound: purchases in other accounts, a spouse's accounts, IRAs and DRIPs count
too.

Checks (research ids in brackets):

* ``tax.wash_sale.triggered`` [WS-1]: a loss sale already matched by a purchase
  of the same security within 30 days. ``warning``; ``critical`` when the
  replacement is in an IRA; ``info`` when the broker reported it too.
* ``tax.wash_sale.possible`` [WS-4]: the same, and the recent-purchase case,
  for "possible" identity (option variants, user-linked ETF pairs). ``info``,
  never above ``warning``.
* ``tax.wash_sale.window_open`` [WS-2]: a loss sale whose 30-day window is
  still open, with the first safe repurchase date. ``info``; ``warning`` with
  DRIP on or an open buy order.
* ``tax.wash_sale.recent_purchase`` [WS-3]: open lots at a loss whose sale today
  would be a wash sale because of purchases in the last 30 days. ``info``.
* ``tax.wash_sale.short_sale`` [1.2]: a loss on covering a short with another
  short sale of the same security within 30 days. ``info``; amount not computed.
* ``tax.holding.long_term_soon`` [HP-1]: a lot turns long-term within N days.
  ``info``; ``warning`` with an unrealized gain and 7 days or less left.
* ``tax.holding.hedge_clock`` [HP-3]: a long put or a covered call held while
  a lot was short-term may restart or suspend its holding period. ``info``.
* ``tax.dividend.qualified_holding`` [HP-2]: a dividend that will likely not be
  qualified, or how long to hold for it to be. ``info``.

Matching follows Publication 550: replacement shares are matched in the order
they were bought, beginning with the first; each replacement share absorbs one
loss only; shares sold in the same account on the day of the loss sale (the
sale itself, or other fills of the same order) are never a replacement; stock
splits in the history rescale the lots; each closed lot of a sale is judged on
its own, so a loss on one block is not netted against gains on other blocks
sold the same day. Option
contracts count as ``contracts x multiplier`` shares. Long puts are never a
replacement.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Literal

from pydantic import Field

from ...findings.models import Severity
from ...i18n import Text, fmt_money
from ...marketdata.base import CorporateActionKind
from ...models import QTY_EPS, AssetClass, Instrument, Lot, Model, OptionRight, Side, Trade
from .base import (
    EXCHANGE_TZ,
    CheckFamily,
    CheckOutput,
    ClosedLot,
    DividendEvent,
    HousekeepingContext,
    NotEvaluatedReason,
    Relation,
    exchange_date,
    fmt_qty,
    register_check,
)

WASH_DAYS = 30  # statute: 30 days before and 30 days after the sale
QD_DAYS_BEFORE = 60  # 246(c) as modified by 1(h)(11)(B)(iii)
QD_REQUIRED_DAYS = 61  # "more than 60 days"
_MONEY_EPS = 0.005  # half a cent

US_TAXABLE = frozenset({"us_taxable"})

# Option roots of broad-based indexes. Their options are section 1256 contracts
# and are left out of wash-sale and holding-period checks (research 1.3, 2.1).
# The list is from general knowledge, not from an exchange file; a security-info
# quote type of INDEX for the underlying is also accepted.
INDEX_OPTION_ROOTS = frozenset(
    {"SPX", "SPXW", "XSP", "NDX", "NDXP", "XND", "RUT", "RUTW", "MRUT", "DJX", "OEX", "XEO", "VIX"}
)

_STOCKLIKE = frozenset({AssetClass.STOCK, AssetClass.ETF, AssetClass.FUND})
_WASH_CLASSES = _STOCKLIKE | {AssetClass.BOND, AssetClass.OPTION}
_HOLDING_CLASSES = _WASH_CLASSES | {AssetClass.CRYPTO}

CHECK_TRIGGERED = "tax.wash_sale.triggered"
CHECK_POSSIBLE = "tax.wash_sale.possible"
CHECK_WINDOW = "tax.wash_sale.window_open"
CHECK_RECENT = "tax.wash_sale.recent_purchase"
CHECK_SHORT = "tax.wash_sale.short_sale"
CHECK_LONG_TERM = "tax.holding.long_term_soon"
CHECK_HEDGE = "tax.holding.hedge_clock"
CHECK_QUALIFIED = "tax.dividend.qualified_holding"


# =============================================================================
# Dates
# =============================================================================


def is_month_end(day: date) -> bool:
    return (day + timedelta(days=1)).month != day.month


def first_long_term_sale_date(acquired: date) -> date:
    """First trade date on which a sale of a lot bought on ``acquired`` is
    long-term (held more than one year; the holding period starts the day after
    the purchase and includes the sale date).

    Rev. Rul. 66-7: a purchase on the last day of a month is long-term from the
    first day of the 13th month after the purchase month (2023-02-28 ->
    2024-03-01, 2024-02-29 -> 2025-03-01). Otherwise the day after the
    anniversary (2024-01-15 -> 2025-01-16; Pub 550: bought 2024-01-31, a sale
    on 2025-01-29 is short-term and on 2025-02-06 long-term)."""
    if is_month_end(acquired):
        year, month = acquired.year + 1, acquired.month + 1
        if month == 13:
            year, month = year + 1, 1
        return date(year, month, 1)
    return acquired.replace(year=acquired.year + 1) + timedelta(days=1)


def wash_window(sale_date: date) -> tuple[date, date]:
    """Inclusive window of acquisition dates that make a loss sale a wash sale."""
    return sale_date - timedelta(days=WASH_DAYS), sale_date + timedelta(days=WASH_DAYS)


def first_safe_repurchase_date(sale_date: date) -> date:
    return sale_date + timedelta(days=WASH_DAYS + 1)


Interval = tuple[date | None, date | None]  # inclusive; None = open on that side


def _covered(day: date, intervals: Iterable[Interval]) -> bool:
    for start, end in intervals:
        if (start is None or start <= day) and (end is None or day <= end):
            return True
    return False


def qualified_dividend_held_days(
    acquired: date,
    until: date,
    ex_date: date,
    suspended: Iterable[Interval] = (),
    *,
    days_before: int = QD_DAYS_BEFORE,
) -> int:
    """Days held in the window ``[ex - days_before, ex + days_before]``,
    counting from the day after ``acquired`` through ``until`` (the sale date,
    or the review date for an open lot) and skipping days inside ``suspended``
    intervals (long puts, short calls that suspend the count). Common stock:
    ``days_before=60`` (121-day window, more than 60 days needed); preferred
    stock with dividends for periods over 366 days: ``days_before=90``.

    Pub 550 Example 1 (bought 2025-07-07, ex 2025-07-14, sold 2025-08-08): 32.
    Example 2 (bought 2025-07-11, sold 2025-09-12): 63."""
    suspended = list(suspended)
    start = max(acquired + timedelta(days=1), ex_date - timedelta(days=days_before))
    end = min(until, ex_date + timedelta(days=days_before))
    count = 0
    day = start
    while day <= end:
        if not _covered(day, suspended):
            count += 1
        day += timedelta(days=1)
    return count


def qualified_dividend_hold_until(
    acquired: date,
    ex_date: date,
    suspended: Iterable[Interval] = (),
    *,
    days_before: int = QD_DAYS_BEFORE,
    required: int = QD_REQUIRED_DAYS,
) -> date | None:
    """First sale date on which the holding test is met, or ``None`` when it
    cannot be met inside the window (an open-ended suspension, or too many
    suspended days). For an unhedged lot bought after ``ex - days_before`` this
    is ``acquired + 61 days`` (bought 2026-12-01, ex 2026-12-05 -> 2027-01-31)."""
    suspended = list(suspended)
    day = max(acquired + timedelta(days=1), ex_date - timedelta(days=days_before))
    end = ex_date + timedelta(days=days_before)
    count = 0
    while day <= end:
        if not _covered(day, suspended):
            count += 1
            if count >= required:
                return day
        day += timedelta(days=1)
    return None


CallClass = Literal["suspends", "no_effect", "possible"]


def _one_year_after(day: date) -> date:
    """Same calendar date a year later (Feb 29 -> Feb 28)."""
    if day.month == 2 and day.day == 29:
        return date(day.year + 1, 2, 28)
    return day.replace(year=day.year + 1)


def classify_covered_call(
    strike: float,
    expiry: date,
    written: date,
    prior_close: float | None,
    written_day_close: float | None = None,
) -> tuple[CallClass, str]:
    """Does a short call on stock you hold suspend the stock's holding period
    (qualified-dividend count, and long-term clock for in-the-money calls)?

    Research 2.2 (26 U.S.C. 246(c)(4), 1092(c)(4), 1092(f)):

    * written 30 days or less before expiry: not a qualified covered call ->
      ``suspends``;
    * term over 12 months: the research lists it as not qualified, but the
      statute has a special benchmark rule for such options -> ``possible``;
    * strike below the applicable stock price (prior close): either deep in the
      money (not qualified) or a qualified call in the money (1092(f)); both
      suspend -> ``suspends``;
    * strike at or above that price: a qualified call out of the money (an OTM
      call cannot fail the deep-in-the-money test) -> ``no_effect``;
    * no prior close, or the writing day closed more than 10% above it (the
      applicable price may then be the opening price, which the app does not
      have) -> ``possible``.

    Returns the class and a reason code."""
    if (expiry - written).days <= 30:
        return "suspends", "term_30_days_or_less"
    if expiry > _one_year_after(written):
        return "possible", "term_over_12_months"
    if prior_close is None or not math.isfinite(prior_close) or prior_close <= 0:
        return "possible", "no_price"
    if (
        written_day_close is not None
        and math.isfinite(written_day_close)
        and written_day_close > 1.10 * prior_close
    ):
        return "possible", "price_gap"
    if strike < prior_close:
        return "suspends", "in_the_money"
    return "no_effect", "qualified_out_of_the_money"


# =============================================================================
# Identity
# =============================================================================


def _is_index_option(inst: Instrument, ctx: HousekeepingContext) -> bool:
    if not inst.is_option:
        return False
    und = inst.market_symbol
    if und in INDEX_OPTION_ROOTS:
        return True
    info = ctx.security_info.get(und)
    return bool(info and (info.quote_type or "").upper() == "INDEX")


def wash_eligible(inst: Instrument, ctx: HousekeepingContext) -> bool:
    """Stock, funds, bonds and equity options. Futures, currencies, crypto held
    directly and broad-based index options are left out (research 1.3)."""
    return inst.asset_class in _WASH_CLASSES and not _is_index_option(inst, ctx)


def underlying_relation(a: Instrument, b: Instrument, ctx: HousekeepingContext) -> Relation:
    """Relation between the securities behind two instruments (the underlying
    for options). A user override wins; the same symbol, CUSIP or ISIN is
    ``same``; anything else is ``different`` (different issuers ordinarily are
    not substantially identical; ETF pairs only through the user's table)."""
    sa, sb = a.market_symbol, b.market_symbol
    for ov in ctx.identity_overrides:
        if {ov.symbol_a.upper(), ov.symbol_b.upper()} == {sa, sb}:
            return ov.relation
    if sa == sb:
        return Relation.SAME
    if not a.is_option and not b.is_option:
        if a.cusip and a.cusip == b.cusip:
            return Relation.SAME
        if a.isin and a.isin == b.isin:
            return Relation.SAME
    return Relation.DIFFERENT


def wash_relation(
    sold: Instrument,
    acquired: Instrument,
    ctx: HousekeepingContext,
    *,
    written_put: bool = False,
) -> Relation | None:
    """How an acquisition relates to a security sold (or about to be sold) at a
    loss; ``None`` when it cannot be a replacement.

    * stock/fund/bond sold: the same security, or a call bought on it, is
      ``same`` (26 U.S.C. 1091(a), "contract or option to acquire"); a put
      written on it is ``possible`` (Rev. Rul. 85-87 has no numeric test); a
      long put is never a replacement;
    * long option sold: the same series is ``same``; another series of the same
      type on the same underlying is ``possible``; the underlying stock after a
      call loss is ``possible``;
    * a ``possible`` link between the underlyings downgrades ``same`` to
      ``possible``."""
    if not (wash_eligible(sold, ctx) and wash_eligible(acquired, ctx)):
        return None
    if sold.key == acquired.key and not written_put:
        return Relation.SAME
    base = underlying_relation(sold, acquired, ctx)
    if base is Relation.DIFFERENT:
        return None
    rel: Relation | None
    if not sold.is_option:
        if not acquired.is_option:
            rel = Relation.SAME
        elif acquired.right is OptionRight.CALL and not written_put:
            rel = Relation.SAME
        elif acquired.right is OptionRight.PUT and written_put:
            rel = Relation.POSSIBLE
        else:
            rel = None
    elif acquired.is_option:
        rel = Relation.POSSIBLE if not written_put and acquired.right is sold.right else None
    else:
        rel = Relation.POSSIBLE if sold.right is OptionRight.CALL else None
    if rel is Relation.SAME and base is Relation.POSSIBLE:
        rel = Relation.POSSIBLE
    return rel


# =============================================================================
# Lot ledger: replay the trade history
# =============================================================================


@dataclass(eq=False)
class _Open:
    """Units opened by one trade (or held before the history starts)."""

    open_id: str
    account_id: str
    instrument: Instrument
    trade_date: date | None  # None = opened before the trade history
    order: tuple
    units: float  # positive, instrument units; scaled by later stock splits
    cost: float | None  # long: total paid incl. commission; short: net received
    long: bool
    remaining: float = 0.0  # same scale as ``units``
    closed_on: date | None = None
    units0: float = 0.0  # ``units`` as acquired, before any later split

    def __post_init__(self) -> None:
        self.remaining = self.units
        self.units0 = self.units

    @property
    def mult(self) -> float:
        return self.instrument.multiplier or 1.0

    @property
    def equiv(self) -> float:
        """Size of the acquisition in shares as acquired (contracts x multiplier)."""
        return self.units0 * self.mult

    @property
    def written_put(self) -> bool:
        return (not self.long) and self.instrument.right is OptionRight.PUT


@dataclass(eq=False)
class _Piece:
    open: _Open
    units: float  # instrument units at the time of the closing trade
    cost: float | None  # cost of these units
    pnl: float | None  # from a closed-lot record, when known
    fraction: float  # share of ``open`` these units are (split-proof)

    @property
    def units_as_acquired(self) -> float:
        return self.fraction * self.open.units0


@dataclass(eq=False)
class _Close:
    trade: Trade
    account_id: str
    instrument: Instrument
    trade_date: date
    order: tuple
    closes_long: bool
    units: float  # closing units of the trade (the rest opened a new position)
    pieces: list[_Piece]
    source: Literal["closed_lots", "fifo"]


@dataclass
class _Ledger:
    opens: list[_Open] = field(default_factory=list)
    closes: list[_Close] = field(default_factory=list)
    # keys whose replayed open lots disagree with the broker's open lots
    lot_method_mismatch: set[str] = field(default_factory=set)
    unmatched_closed_lots: list[str] = field(default_factory=list)
    # keys where the history holds more purchases than the snapshot explains
    history_gaps: set[str] = field(default_factory=set)


def _order(t: Trade) -> tuple:
    return (t.trade_date, t.trade_datetime.timestamp(), t.trade_id)


def _build_ledger(ctx: HousekeepingContext) -> _Ledger:
    ledger = _Ledger()
    seen: set[str] = set()
    trades: list[Trade] = []
    for t in ctx.trades:
        if t.trade_id in seen or t.trade_date > ctx.as_of or t.quantity <= QTY_EPS:
            continue
        seen.add(t.trade_id)
        trades.append(t)
    closed_by_trade: dict[str, list[ClosedLot]] = defaultdict(list)
    for cl in ctx.closed_lots:
        closed_by_trade[cl.close_trade_id].append(cl)

    groups: dict[tuple[str, str], list[Trade]] = defaultdict(list)
    for t in trades:
        groups[(t.account_id, t.instrument.key)].append(t)

    snap = ctx.snapshot
    for (account, key), group in groups.items():
        group.sort(key=_order)
        inst = group[0].instrument
        # Trades and stock splits in time order. A split applies before the
        # trades of its ex-date (they are already in post-split shares).
        timeline: list[tuple[tuple, Trade | float]] = [(_order(t), t) for t in group]
        timeline += [((day, float("-inf"), ""), ratio) for day, ratio in _splits(ctx, inst)]
        timeline.sort(key=lambda item: item[0])
        # Quantity held before the first event: undo the events back from the end.
        end_qty = 0.0
        if account == snap.account_id:
            pos = snap.position(key)
            end_qty = pos.quantity if pos else 0.0
        start_qty = end_qty
        for (day, _, _), event in reversed(timeline):
            if day > snap.as_of:
                continue
            if isinstance(event, Trade):
                start_qty -= event.quantity if event.side is Side.BUY else -event.quantity
            else:
                start_qty /= event
        if account == snap.account_id:
            if start_qty < -QTY_EPS and end_qty >= -QTY_EPS:
                # More bought than is held, and no short position now: closing
                # trades (an expiry, a transfer) are missing from the history.
                # Do not invent a short that would turn later buys into covers.
                ledger.history_gaps.add(key)
                start_qty = 0.0
        else:
            # No snapshot for other accounts: assume flat at the end unless more
            # was sold than bought.
            start_qty = max(0.0, start_qty)
        if start_qty > QTY_EPS:
            # Sales the broker marks as opening (sell to open) never close shares
            # held before the history; if they explain the gap, it is a gap.
            opening_sells = sum(
                t.quantity for t in group if t.side is Side.SELL and t.is_opening is True
            )
            if opening_sells > QTY_EPS:
                ledger.history_gaps.add(key)
                start_qty = max(0.0, start_qty - opening_sells)
        longs: list[_Open] = []
        shorts: list[_Open] = []
        if abs(start_qty) > QTY_EPS:
            pre = _Open(
                open_id=f"prehistory:{account}:{key}",
                account_id=account,
                instrument=inst,
                trade_date=None,
                order=(date.min, 0.0, ""),
                units=abs(start_qty),
                cost=None,
                long=start_qty > 0,
            )
            (longs if pre.long else shorts).append(pre)
            ledger.opens.append(pre)
        for _, event in timeline:
            if not isinstance(event, Trade):
                for o in (*longs, *shorts):
                    if o.remaining > QTY_EPS:
                        o.units *= event
                        o.remaining *= event
                continue
            t = event
            if t.side is Side.SELL:
                _replay_sell(t, longs, shorts, closed_by_trade.get(t.trade_id, []), ledger)
            else:
                _replay_buy(t, longs, shorts, ledger)
        if account == snap.account_id:
            _compare_with_broker_lots(ctx, key, longs, ledger)
    return ledger


def _splits(ctx: HousekeepingContext, inst: Instrument) -> list[tuple[date, float]]:
    """Stock splits of ``inst`` up to the review date as (ex-date, new/old ratio).
    Options are left alone: after a split the exchange adjusts the contract
    (a new deliverable and usually a new symbol) rather than the quantity."""
    if inst.is_option:
        return []
    out: dict[date, float] = {}
    for ca in ctx.corporate_actions:
        if (
            ca.kind is CorporateActionKind.SPLIT
            and ca.symbol.upper() == inst.symbol.upper()
            and ca.ex_date <= ctx.as_of
            and not ca.estimated
            and ca.ratio is not None
            and math.isfinite(ca.ratio)
            and ca.ratio > 0
            and abs(ca.ratio - 1.0) > 1e-12
        ):
            out[ca.ex_date] = ca.ratio  # one split per ex-date even if sources repeat it
    return sorted(out.items())


def _take(o: _Open, units: float, day: date) -> None:
    o.remaining -= units
    if o.remaining <= QTY_EPS:
        o.remaining = 0.0
        o.closed_on = day


def _replay_sell(
    t: Trade,
    longs: list[_Open],
    shorts: list[_Open],
    specified: list[ClosedLot],
    ledger: _Ledger,
) -> None:
    available = 0.0 if t.is_opening is True else sum(o.remaining for o in longs)
    closing = min(t.quantity, available)
    pieces: list[_Piece] = []
    left = closing
    source: Literal["closed_lots", "fifo"] = "closed_lots" if specified else "fifo"
    for cl in specified:
        if left <= QTY_EPS:
            break
        target = _find_open_for_closed_lot(cl, longs)
        if target is None:
            ledger.unmatched_closed_lots.append(cl.close_trade_id)
            source = "fifo"
            continue
        units = min(cl.quantity, target.remaining, left)
        if units <= QTY_EPS:
            continue
        share = units / cl.quantity
        pieces.append(
            _Piece(
                open=target,
                units=units,
                cost=None if cl.cost_basis_money is None else cl.cost_basis_money * share,
                pnl=None if cl.realized_pnl is None else cl.realized_pnl * share,
                fraction=units / target.units,
            )
        )
        _take(target, units, t.trade_date)
        left -= units
    for o in longs:
        if left <= QTY_EPS:
            break
        if o.remaining <= QTY_EPS:
            continue
        units = min(o.remaining, left)
        pieces.append(
            _Piece(
                open=o,
                units=units,
                cost=None if o.cost is None else o.cost * units / o.units,
                pnl=None,
                fraction=units / o.units,
            )
        )
        _take(o, units, t.trade_date)
        left -= units
    if closing > QTY_EPS:
        ledger.closes.append(
            _Close(
                trade=t,
                account_id=t.account_id,
                instrument=t.instrument,
                trade_date=t.trade_date,
                order=_order(t),
                closes_long=True,
                units=closing,
                pieces=pieces,
                source=source,
            )
        )
    opening = t.quantity - closing
    if opening > QTY_EPS:
        net = t.proceeds + t.commission
        short = _Open(
            open_id=t.trade_id,
            account_id=t.account_id,
            instrument=t.instrument,
            trade_date=t.trade_date,
            order=_order(t),
            units=opening,
            cost=net * opening / t.quantity,
            long=False,
        )
        shorts.append(short)
        ledger.opens.append(short)


def _replay_buy(t: Trade, longs: list[_Open], shorts: list[_Open], ledger: _Ledger) -> None:
    available = 0.0 if t.is_opening is True else sum(o.remaining for o in shorts)
    cover = min(t.quantity, available)
    left = cover
    pieces: list[_Piece] = []
    for o in shorts:
        if left <= QTY_EPS:
            break
        if o.remaining <= QTY_EPS:
            continue
        units = min(o.remaining, left)
        pieces.append(
            _Piece(
                open=o,
                units=units,
                cost=None if o.cost is None else o.cost * units / o.units,
                pnl=None,
                fraction=units / o.units,
            )
        )
        _take(o, units, t.trade_date)
        left -= units
    if cover > QTY_EPS:
        ledger.closes.append(
            _Close(
                trade=t,
                account_id=t.account_id,
                instrument=t.instrument,
                trade_date=t.trade_date,
                order=_order(t),
                closes_long=False,
                units=cover,
                pieces=pieces,
                source="fifo",
            )
        )
    opening = t.quantity - cover
    if opening > QTY_EPS:
        paid = -(t.proceeds + t.commission)
        new = _Open(
            open_id=t.trade_id,
            account_id=t.account_id,
            instrument=t.instrument,
            trade_date=t.trade_date,
            order=_order(t),
            units=opening,
            cost=paid * opening / t.quantity,
            long=True,
        )
        longs.append(new)
        ledger.opens.append(new)


def _find_open_for_closed_lot(cl: ClosedLot, longs: list[_Open]) -> _Open | None:
    live = [o for o in longs if o.remaining > QTY_EPS]
    if cl.open_trade_id:
        for o in live:
            if o.open_id == cl.open_trade_id:
                return o
    for o in live:
        if o.trade_date == cl.open_date:
            return o
    for o in live:
        if o.trade_date is None:
            return o
    return None


def _compare_with_broker_lots(
    ctx: HousekeepingContext, key: str, longs: list[_Open], ledger: _Ledger
) -> None:
    """Flag a key when the replay leaves lots the broker does not show (the
    account probably uses another lot-matching method than first-in, first-out)."""
    broker = [lot for lot in ctx.lots if lot.instrument_key == key and lot.quantity > 0]
    if not broker:
        return
    by_date: dict[date, float] = defaultdict(float)
    for lot in broker:
        by_date[exchange_date(lot.open_datetime)] += lot.quantity
    for o in longs:
        if o.trade_date is None or o.remaining <= QTY_EPS:
            continue
        if by_date.get(o.trade_date, 0.0) + 1e-6 < o.remaining:
            ledger.lot_method_mismatch.add(key)
            return


def _ledger(ctx: HousekeepingContext) -> _Ledger:
    return ctx.memo("tax.ledger", lambda: _build_ledger(ctx))


# =============================================================================
# Wash-sale analysis (public result models)
# =============================================================================


class ReplacementMatch(Model):
    """Replacement shares matched to (part of) one loss sale."""

    acquisition_trade_id: str
    account_id: str
    instrument_key: str
    trade_date: date
    relation: Relation
    share_equivalents: float  # matched, shares (contracts x multiplier for options)
    acquisition_share_equivalents: float  # size of the whole acquisition
    disallowed_loss: float  # positive amount of loss this match disallows
    basis_adjustment: float  # added to the replacement's basis (0 in an IRA)
    acquisition_cost: float | None = None  # basis before this sale's adjustment
    adjusted_cost: float | None = None  # basis after it
    in_ira: bool = False
    sold_lot_acquired: date | None = None  # when the replaced shares were bought
    sale_date: date  # the loss sale's trade date (for holding-period tacking)


class LossSale(Model):
    """One sale with at least one losing closed lot, and what matched it."""

    trade_id: str
    account_id: str
    instrument_key: str
    trade_date: date
    currency: str = "USD"
    units_sold: float  # instrument units of the losing lots
    share_equivalents: float  # of the losing lots
    loss: float  # positive, total of the losing lots
    pnl_source: Literal["closed_lots", "computed", "broker", "broker_allocated"]
    composition_source: Literal["closed_lots", "fifo"]
    window_start: date
    window_end: date
    first_safe_date: date
    history_covers_window: bool
    broker_reported: bool = False
    same: list[ReplacementMatch] = Field(default_factory=list)
    possible: list[ReplacementMatch] = Field(default_factory=list)

    @property
    def matched_same(self) -> float:
        return sum(m.share_equivalents for m in self.same)

    @property
    def disallowed_same(self) -> float:
        return sum(m.disallowed_loss for m in self.same)

    @property
    def unwashed_share_equivalents(self) -> float:
        return max(0.0, self.share_equivalents - self.matched_same)


class ShortSaleLoss(Model):
    trade_id: str
    account_id: str
    instrument_key: str
    trade_date: date
    currency: str = "USD"
    loss: float
    reshort_trade_ids: list[str]
    reshort_dates: list[date]


class WashSaleAnalysis(Model):
    loss_sales: list[LossSale] = Field(default_factory=list)
    short_sale_losses: list[ShortSaleLoss] = Field(default_factory=list)
    undetermined_trade_ids: list[str] = Field(default_factory=list)  # loss unknown
    history_start: date | None = None
    lot_method_mismatch: list[str] = Field(default_factory=list)
    history_gaps: list[str] = Field(default_factory=list)


@dataclass
class _WashState:
    analysis: WashSaleAnalysis
    consumed_same: dict[str, float]  # open_id -> share equivalents used as replacement
    consumed_possible: dict[str, float]
    acquisitions: list[_Open]


def _acquisitions(ledger: _Ledger) -> list[_Open]:
    """Dated purchases that can replace sold shares: long opens and written puts."""
    acqs = [o for o in ledger.opens if o.trade_date is not None and (o.long or o.written_put)]
    acqs.sort(key=lambda o: o.order)
    return acqs


def _piece_pnls(close: _Close, adjustments: dict[str, float]) -> tuple[list[float | None], str]:
    """P&L of each closed lot of a sale. Closed-lot records win, then our own
    cost (raised by wash-sale adjustments from earlier matches), then the
    broker's realized P&L spread over the lots whose cost is unknown."""
    t = close.trade
    net = t.proceeds + t.commission
    pnls: list[float | None] = []
    source = "computed"
    for p in close.pieces:
        if p.pnl is not None:
            pnls.append(p.pnl)
            source = "closed_lots"
        elif p.cost is not None:
            own_adj = adjustments.get(p.open.open_id, 0.0) * p.fraction
            pnls.append(net * p.units / t.quantity - p.cost - own_adj)
        else:
            pnls.append(None)
    unknown = [i for i, v in enumerate(pnls) if v is None]
    if unknown and t.realized_pnl is not None:
        known = sum(v for v in pnls if v is not None)
        rest = t.realized_pnl - known
        units = sum(close.pieces[i].units for i in unknown)
        for i in unknown:
            pnls[i] = rest * close.pieces[i].units / units if units > QTY_EPS else None
        source = "broker" if len(close.pieces) == 1 else "broker_allocated"
    return pnls, source


def analyze_wash_sales(ctx: HousekeepingContext) -> WashSaleAnalysis:
    """Match every loss sale in a US taxable account against purchases of the
    same or a possibly identical security within 30 days (all accounts in the
    trade list). Cached on the context."""
    return _wash_state(ctx).analysis


def _wash_state(ctx: HousekeepingContext) -> _WashState:
    return ctx.memo("tax.wash_state", lambda: _compute_wash_state(ctx))


def _compute_wash_state(ctx: HousekeepingContext) -> _WashState:
    ledger = _ledger(ctx)
    acqs = _acquisitions(ledger)
    history_start = ctx.history_start()
    analysis = WashSaleAnalysis(
        history_start=history_start,
        lot_method_mismatch=sorted(ledger.lot_method_mismatch),
        history_gaps=sorted(ledger.history_gaps),
    )
    state = _WashState(analysis, defaultdict(float), defaultdict(float), acqs)
    adjustments: dict[str, float] = defaultdict(float)
    # Shares sold on one day in one account: one order often arrives as several
    # fills (separate trade rows), and none of them replaces another. Same
    # scale as ``_Open.equiv`` (shares as acquired).
    sold_that_day: dict[tuple[str, str, date], dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    for c in ledger.closes:
        if c.closes_long:
            day = sold_that_day[(c.account_id, c.instrument.key, c.trade_date)]
            for p in c.pieces:
                day[p.open.open_id] += p.units_as_acquired * p.open.mult

    for close in sorted(ledger.closes, key=lambda c: c.order):
        if ctx.profile_for(close.account_id) != "us_taxable":
            continue
        if not wash_eligible(close.instrument, ctx):
            continue
        if not close.closes_long:
            _short_sale_loss(ctx, close, ledger, analysis)
            continue
        pnls, pnl_source = _piece_pnls(close, adjustments)
        if any(v is None for v in pnls):
            analysis.undetermined_trade_ids.append(close.trade.trade_id)
        losing = [
            (p, -v)
            for p, v in zip(close.pieces, pnls, strict=True)
            if v is not None and v < -_MONEY_EPS
        ]
        if not losing:
            continue
        prior_adj = dict(adjustments)  # basis raised by earlier loss sales
        excluded = sold_that_day[(close.account_id, close.instrument.key, close.trade_date)]
        d = close.trade_date
        w_start, w_end = wash_window(d)
        sale = LossSale(
            trade_id=close.trade.trade_id,
            account_id=close.account_id,
            instrument_key=close.instrument.key,
            trade_date=d,
            currency=close.trade.currency,
            units_sold=sum(p.units for p, _ in losing),
            share_equivalents=sum(p.units * p.open.mult for p, _ in losing),
            loss=sum(loss for _, loss in losing),
            pnl_source=pnl_source,  # type: ignore[arg-type]
            composition_source=close.source,
            window_start=w_start,
            window_end=w_end,
            first_safe_date=first_safe_repurchase_date(d),
            history_covers_window=history_start is not None and history_start <= w_start,
            broker_reported=close.trade.trade_id in ctx.broker_wash_sale_trade_ids,
        )
        candidates = [
            (o, rel)
            for o in acqs
            if o.trade_date is not None
            and w_start <= o.trade_date <= w_end
            and o.trade_date <= ctx.as_of
            and (
                rel := wash_relation(close.instrument, o.instrument, ctx, written_put=o.written_put)
            )
            is not None
        ]
        for piece, loss in sorted(losing, key=lambda x: x[0].open.order):
            equiv = piece.units * piece.open.mult
            per_equiv = loss / equiv
            left = equiv
            for o, rel in candidates:
                if left <= QTY_EPS or rel is not Relation.SAME:
                    continue
                avail = o.equiv - state.consumed_same[o.open_id] - excluded.get(o.open_id, 0.0)
                if avail <= QTY_EPS:
                    continue
                take = min(avail, left)
                state.consumed_same[o.open_id] += take
                left -= take
                in_ira = ctx.profile_for(o.account_id) == "us_ira"
                adj = 0.0 if in_ira else per_equiv * take
                adjustments[o.open_id] += adj
                sale.same.append(_match(o, rel, take, per_equiv, adj, in_ira, piece, d, prior_adj))
            for o, rel in candidates:
                if left <= QTY_EPS or rel is not Relation.POSSIBLE:
                    continue
                avail = (
                    o.equiv
                    - state.consumed_same[o.open_id]
                    - state.consumed_possible[o.open_id]
                    - excluded.get(o.open_id, 0.0)
                )
                if avail <= QTY_EPS:
                    continue
                take = min(avail, left)
                state.consumed_possible[o.open_id] += take
                left -= take
                in_ira = ctx.profile_for(o.account_id) == "us_ira"
                sale.possible.append(
                    _match(
                        o,
                        rel,
                        take,
                        per_equiv,
                        0.0 if in_ira else per_equiv * take,
                        in_ira,
                        piece,
                        d,
                        prior_adj,
                    )
                )
        sale.same = _merge_matches(sale.same)
        sale.possible = _merge_matches(sale.possible)
        analysis.loss_sales.append(sale)
    return state


def _match(
    o: _Open,
    rel: Relation,
    take: float,
    per_equiv: float,
    adj: float,
    in_ira: bool,
    piece: _Piece,
    sale_date: date,
    prior_adj: dict[str, float],
) -> ReplacementMatch:
    assert o.trade_date is not None
    cost = None if o.cost is None else o.cost + prior_adj.get(o.open_id, 0.0)
    return ReplacementMatch(
        acquisition_trade_id=o.open_id,
        account_id=o.account_id,
        instrument_key=o.instrument.key,
        trade_date=o.trade_date,
        relation=rel,
        share_equivalents=take,
        acquisition_share_equivalents=o.equiv,
        disallowed_loss=per_equiv * take,
        basis_adjustment=adj,
        acquisition_cost=cost,
        adjusted_cost=None if cost is None else cost + adj,
        in_ira=in_ira,
        sold_lot_acquired=piece.open.trade_date,
        sale_date=sale_date,
    )


def _merge_matches(matches: list[ReplacementMatch]) -> list[ReplacementMatch]:
    """One entry per (acquisition, replaced lot date); costs show the total
    adjustment of the acquisition from this sale."""
    merged: dict[tuple[str, date | None], ReplacementMatch] = {}
    for m in matches:
        k = (m.acquisition_trade_id, m.sold_lot_acquired)
        cur = merged.get(k)
        if cur is None:
            merged[k] = m
            continue
        merged[k] = cur.model_copy(
            update={
                "share_equivalents": cur.share_equivalents + m.share_equivalents,
                "disallowed_loss": cur.disallowed_loss + m.disallowed_loss,
                "basis_adjustment": cur.basis_adjustment + m.basis_adjustment,
            }
        )
    totals: dict[str, float] = defaultdict(float)
    for m in merged.values():
        totals[m.acquisition_trade_id] += m.basis_adjustment
    out = []
    for m in merged.values():
        adjusted = (
            None
            if m.acquisition_cost is None
            else m.acquisition_cost + totals[m.acquisition_trade_id]
        )
        out.append(m.model_copy(update={"adjusted_cost": adjusted}))
    return out


def _short_sale_loss(
    ctx: HousekeepingContext, close: _Close, ledger: _Ledger, analysis: WashSaleAnalysis
) -> None:
    t = close.trade
    paid = -(t.proceeds + t.commission) * close.units / t.quantity
    if all(p.cost is not None for p in close.pieces):
        pnl: float | None = sum(p.cost or 0.0 for p in close.pieces) - paid
    elif t.realized_pnl is not None:
        pnl = t.realized_pnl
    else:
        pnl = None
    if pnl is None or pnl >= -_MONEY_EPS:
        if pnl is None:
            analysis.undetermined_trade_ids.append(t.trade_id)
        return
    covered = {p.open.open_id for p in close.pieces}
    w_start, w_end = wash_window(close.trade_date)
    reshorts = sorted(
        (
            o
            for o in ledger.opens
            if not o.long
            and o.trade_date is not None
            and o.account_id == close.account_id
            and o.instrument.key == close.instrument.key
            and o.open_id not in covered
            and w_start <= o.trade_date <= min(w_end, ctx.as_of)
        ),
        key=lambda o: o.order,
    )
    if not reshorts:
        return
    analysis.short_sale_losses.append(
        ShortSaleLoss(
            trade_id=t.trade_id,
            account_id=close.account_id,
            instrument_key=close.instrument.key,
            trade_date=close.trade_date,
            currency=t.currency,
            loss=-pnl,
            reshort_trade_ids=[o.open_id for o in reshorts],
            reshort_dates=[o.trade_date for o in reshorts if o.trade_date is not None],
        )
    )


# =============================================================================
# Hedges on held stock (puts and covered calls)
# =============================================================================


class Hedge(Model):
    """A long put or a short call on an underlying, and when it was held."""

    instrument_key: str
    underlying: str
    kind: Literal["long_put", "short_call"]
    start: date | None  # None = opened before the trade history
    end: date | None  # None = still open
    strike: float | None = None
    expiry: date | None = None
    effect: CallClass  # long puts always "suspends"
    reason: str


def underlying_hedges(ctx: HousekeepingContext) -> list[Hedge]:
    """Long puts and short calls on any underlying, from the trade history and
    from option positions the history does not explain. Cached on the context."""
    return ctx.memo("tax.hedges", lambda: _compute_hedges(ctx))


def _compute_hedges(ctx: HousekeepingContext) -> list[Hedge]:
    ledger = _ledger(ctx)
    hedges: list[Hedge] = []
    seen_keys: set[str] = set()
    for o in ledger.opens:
        inst = o.instrument
        if not inst.is_option or o.account_id != ctx.account_id:
            continue
        seen_keys.add(inst.key)
        if o.long and inst.right is OptionRight.PUT:
            kind: Literal["long_put", "short_call"] = "long_put"
        elif not o.long and inst.right is OptionRight.CALL:
            kind = "short_call"
        else:
            continue
        hedges.append(_hedge(ctx, inst, kind, o.trade_date, o.closed_on))
    for pos in ctx.snapshot.positions:
        inst = pos.instrument
        if not inst.is_option or inst.key in seen_keys or abs(pos.quantity) <= QTY_EPS:
            continue
        if pos.quantity > 0 and inst.right is OptionRight.PUT:
            hedges.append(_hedge(ctx, inst, "long_put", None, None))
        elif pos.quantity < 0 and inst.right is OptionRight.CALL:
            hedges.append(_hedge(ctx, inst, "short_call", None, None))
    return hedges


def _hedge(
    ctx: HousekeepingContext,
    inst: Instrument,
    kind: Literal["long_put", "short_call"],
    start: date | None,
    closed_on: date | None,
) -> Hedge:
    end = closed_on
    if inst.expiry is not None and (end is None or end > inst.expiry) and inst.expiry < ctx.as_of:
        end = inst.expiry  # expired even if the expiry booking is missing
    effect: CallClass
    if kind == "long_put":
        effect, reason = "suspends", "long_put"
    elif start is None or inst.expiry is None or inst.strike is None:
        effect, reason = "possible", "write_date_unknown"
    else:
        und = inst.market_symbol
        effect, reason = classify_covered_call(
            inst.strike,
            inst.expiry,
            start,
            ctx.last_close_before(und, start),
            ctx.close_on(und, start),
        )
    return Hedge(
        instrument_key=inst.key,
        underlying=inst.market_symbol,
        kind=kind,
        start=start,
        end=end,
        strike=inst.strike,
        expiry=inst.expiry,
        effect=effect,
        reason=reason,
    )


def _hedges_on(ctx: HousekeepingContext, symbol: str) -> list[Hedge]:
    return [h for h in underlying_hedges(ctx) if h.underlying == symbol.upper()]


def _overlaps_short_term(h: Hedge, acquired: date, ctx: HousekeepingContext) -> bool:
    """Was the hedge held at some time while a lot bought on ``acquired`` was
    held for one year or less?

    A hedge opened before the trade history (``start`` unknown) is only known
    to be held from the history start, or, with no history, on the review
    date; it counts when the lot was still short-term then."""
    lt = first_long_term_sale_date(acquired)
    if h.end is not None and h.end < acquired:
        return False
    if h.start is not None:
        return h.start < lt
    known_from = ctx.history_start() or ctx.as_of
    return lt > known_from


# =============================================================================
# Text
# =============================================================================

MESSAGES: dict[str, Text] = {
    # -- assumptions -----------------------------------------------------------
    "a.one_account": {
        "en": "The app sees only account {account}. Purchases in your other accounts, your "
        "spouse's accounts, IRAs and dividend reinvestment plans count too and are not "
        "visible here.",
        "zh": "本应用只能看到账户 {account}。你其他账户、配偶账户、IRA 和股息再投资计划中的买入"
        "同样计算在内，这里看不到。",
    },
    "a.household_note": {"en": "Your note: {note}", "zh": "你的备注：{note}"},
    "a.trade_dates": {
        "en": "Dates are trade dates, not settlement dates.",
        "zh": "日期均为交易日期，不是交割日期。",
    },
    "a.fifo": {
        "en": "Which shares each sale closed was worked out first-in, first-out from the trade "
        "history; if the account uses another lot-matching method, the amounts can differ.",
        "zh": "每笔卖出对应哪些股份，是按先进先出从交易记录推算的；如果账户使用其他批次匹配方法，"
        "金额可能不同。",
    },
    "a.lot_mismatch": {
        "en": "The broker's open lots for {keys} do not match a first-in, first-out replay, so "
        "the account may use another lot-matching method; amounts may be off.",
        "zh": "券商显示的 {keys} 未平仓批次与先进先出推算的结果不一致，账户可能使用了其他批次"
        "匹配方法，金额可能有偏差。",
    },
    "a.history_gap": {
        "en": "The trade history has more purchases of {keys} than the account now holds and "
        "no matching sales; some closing trades (an expiry or a transfer) seem to be missing.",
        "zh": "交易记录中 {keys} 的买入多于账户当前持有量，且没有对应的卖出；"
        "可能缺少部分平仓记录（如到期或转出）。",
    },
    "a.history_short": {
        "en": "The trade history starts on {start}; purchases before that date were not checked.",
        "zh": "交易记录从 {start} 开始，此前的买入没有检查。",
    },
    "a.option_equiv": {
        "en": "An option contract is counted as its multiplier in shares (usually 100), not "
        "adjusted by delta; no IRS rule settles this.",
        "zh": "一张期权合约按合约乘数（通常 100 股）计算，不按 delta 调整；IRS 对此没有明确规定。",
    },
    "a.safe_date": {
        "en": "The safe date assumes no other purchase of the same or a substantially identical "
        "security in any account you or your spouse own.",
        "zh": "安全日期的前提是：你和配偶的所有账户都没有再买入相同或实质相同的证券。",
    },
    "a.possible_identity": {
        "en": "Whether these securities are substantially identical is not settled; the IRS "
        "has not ruled.",
        "zh": "这些证券是否“实质相同”没有定论，IRS 没有作出裁定。",
    },
    "a.drip_unknown": {
        "en": "The app does not know whether dividend reinvestment is on; a reinvested dividend "
        "is a purchase.",
        "zh": "本应用不知道是否开启了股息再投资；再投资的股息也算买入。",
    },
    "a.month_end": {
        "en": "Bought on the last day of a month: the date follows Rev. Rul. 66-7, long-term "
        "from the first day of the 13th month after the purchase month.",
        "zh": "月末最后一天买入：按 Rev. Rul. 66-7，从买入月份之后第 13 个月的第一天起为长期。",
    },
    "a.tacked": {
        "en": "{qty} of these shares replaced shares sold in a wash sale, so their holding "
        "period includes the {days} days the sold shares were held.",
        "zh": "其中 {qty} 股是 wash sale 的替代股份，持有期包含被卖出股份已持有的 {days} 天。",
    },
    "a.tacked_assumed": {
        "en": "If some shares of this lot were sold since, the app assumes the wash-sale "
        "replacement shares are the ones still held.",
        "zh": "如果该批次之后卖出过部分股份，本应用假定仍持有的是 wash sale 替代股份。",
    },
    "a.cost_basis": {
        "en": "Gain or loss uses the broker's cost basis for the lot and the latest mark price.",
        "zh": "盈亏按券商提供的批次成本和最新市价计算。",
    },
    "a.whole_holding": {
        "en": "A hedge is applied to the whole holding; an option that covers only part of the "
        "shares may affect fewer of them.",
        "zh": "对冲按整个持仓计算；如果期权只覆盖部分股份，受影响的股份可能更少。",
    },
    "a.common_stock": {
        "en": "Uses the common-stock rule: more than 60 days in the 121-day period that begins "
        "60 days before the ex-dividend date. Preferred stock with dividends for periods over "
        "366 days needs more than 90 days in a 181-day period.",
        "zh": "按普通股规则计算：在除息日前 60 天开始的 121 天内持有超过 60 天。"
        "股息期超过 366 天的优先股需要在 181 天内持有超过 90 天。",
    },
    "a.broker_pnl": {
        "en": "The loss is the broker's realized P&L for this sale; the cost of the shares "
        "sold is not in the trade history.",
        "zh": "亏损金额取自券商报告的这笔卖出的已实现盈亏；交易记录中没有所卖股份的成本。",
    },
    "a.broker_pnl_allocated": {
        "en": "Some lots of this sale have no cost in the trade history, so the broker's "
        "realized P&L for the sale was spread over them in proportion to shares; the loss of "
        "each lot is an estimate.",
        "zh": "这笔卖出的部分批次在交易记录中没有成本，因此按股数把券商报告的已实现盈亏分摊到"
        "这些批次上；每个批次的亏损是估算值。",
    },
    "a.broker_reported": {
        "en": "Your broker reported this wash sale as well, so it should already be on your "
        "Form 1099-B.",
        "zh": "券商也报告了这笔 wash sale，它应该已经在你的 1099-B 表上。",
    },
    "a.no_advice": {
        "en": "This states dates and consequences only; it does not say which trade to make.",
        "zh": "这里只说明日期和后果，不建议具体如何交易。",
    },
    # -- quantities --------------------------------------------------------------
    "q.shares": {"en": "{qty} {label}", "zh": "{qty} 股 {label}"},
    "q.contracts": {"en": "{qty} contracts of {label}", "zh": "{qty} 张 {label}"},
    "q.equiv": {"en": "{qty} shares' worth", "zh": "相当于 {qty} 股"},
    "list.sep": {"en": "; ", "zh": "；"},
    "in_account": {"en": " in account {account}", "zh": "（账户 {account}）"},
    "in_ira": {"en": " in your IRA (account {account})", "zh": "（IRA 账户 {account}）"},
    # -- WS-1 --------------------------------------------------------------------
    "ws1.title": {
        "en": "Wash sale: {disallowed} of the {label} loss on {date} is disallowed",
        "zh": "Wash sale：{date} 卖出 {label} 的亏损中有 {disallowed} 不能抵扣",
    },
    "ws1.body": {
        "en": "You sold {sold} on {date} at a loss of {loss}. Within 30 days before or after "
        "that sale you bought {replacements}. {disallowed} of the loss is disallowed and "
        "{allowed} remains deductible.",
        "zh": "你在 {date} 卖出 {sold}，亏损 {loss}。在这笔卖出前后 30 天内，你买入了 "
        "{replacements}。亏损中 {disallowed} 不能抵扣，{allowed} 仍可抵扣。",
    },
    "ws1.basis": {
        "en": "The disallowed loss is added to the cost basis of the new shares: {items}.",
        "zh": "不能抵扣的亏损计入新股份的成本：{items}。",
    },
    "ws1.basis_item": {
        "en": "{what} bought {date}, {before} becomes {after}",
        "zh": "{date} 买入的 {what}，成本由 {before} 变为 {after}",
    },
    "ws1.ira": {
        "en": "Part of the replacement was bought in an IRA. Under Rev. Rul. 2008-5 that part "
        "of the loss ({amount}) is not added to any basis: it is lost for good.",
        "zh": "部分替代股份是在 IRA 中买入的。按 Rev. Rul. 2008-5，这部分亏损（{amount}）"
        "不计入任何成本，永久无法抵扣。",
    },
    "ws1.window_open": {
        "en": "The 30-day window stays open through {end}; another purchase before then would "
        "disallow more of the remaining loss.",
        "zh": "30 天窗口到 {end} 才结束；在此之前再买入，剩余亏损中会有更多不能抵扣。",
    },
    "ws.item": {"en": "{what} on {date}{where}", "zh": "{date} 的 {what}{where}"},
    # -- WS-4 --------------------------------------------------------------------
    "ws4.title": {
        "en": "Possible wash sale: {label} loss on {date} and a purchase of {others}",
        "zh": "可能的 wash sale：{date} 的 {label} 亏损与买入 {others}",
    },
    "ws4.body": {
        "en": "You sold {sold} on {date} at a loss of {loss}, and within 30 days you bought "
        "{replacements}. These may be treated as substantially identical; the IRS has not "
        "ruled. If they are, {amount} of the loss would be disallowed.",
        "zh": "你在 {date} 卖出 {sold}，亏损 {loss}；30 天内你又买入了 {replacements}。"
        "这些证券可能被视为实质相同，IRS 没有作出裁定。如果被视为相同，亏损中有 {amount} "
        "不能抵扣。",
    },
    "ws4.recent_title": {
        "en": "Selling {label} at a loss now might be a wash sale",
        "zh": "现在亏损卖出 {label} 可能构成 wash sale",
    },
    "ws4.recent_body": {
        "en": "You bought {replacements} in the last 30 days. They may be treated as "
        "substantially identical to {label}; the IRS has not ruled. If they are, selling your "
        "{label} lots at a loss today would defer up to {amount} of the loss.",
        "zh": "你在过去 30 天内买入了 {replacements}。它们可能被视为与 {label} 实质相同，"
        "IRS 没有作出裁定。如果被视为相同，今天亏损卖出 {label} 的批次，最多会有 {amount} "
        "的亏损被递延。",
    },
    # -- WS-2 --------------------------------------------------------------------
    "ws2.title": {
        "en": "{label} sold at a loss on {date}: buying it back before {safe} would be a wash sale",
        "zh": "{date} 亏损卖出 {label}：{safe} 之前买回会构成 wash sale",
    },
    "ws2.body": {
        "en": "You sold {sold} at a loss on {date}; {loss} of that loss is not disallowed so "
        "far. Buying {what} in any of your accounts (including IRAs and your spouse's) through "
        "{last} would disallow it. Safe from {safe}.",
        "zh": "你在 {date} 亏损卖出 {sold}，目前其中 {loss} 的亏损仍可抵扣。"
        "在 {last} 之前（含当天），在你的任何账户（包括 IRA 和配偶的账户）买入{what}，"
        "这部分亏损都将不能抵扣。从 {safe} 起买入不受影响。",
    },
    "ws2.what_stock": {
        "en": "{label}, or call options on {label},",
        "zh": " {label} 或 {label} 的看涨期权",
    },
    "ws2.what_option": {
        "en": "the same option, or possibly another {right} on {und},",
        "zh": "同一期权，或者可能包括 {und} 的其他{right}",
    },
    "right.call": {"en": "call", "zh": "看涨期权"},
    "right.put": {"en": "put", "zh": "看跌期权"},
    "ws2.drip": {
        "en": "Dividend reinvestment on {label} is on: a dividend reinvested before {safe} is a "
        "purchase.",
        "zh": "{label} 开启了股息再投资：{safe} 之前再投资的股息也算买入。",
    },
    "ws2.order": {
        "en": "There is an open buy order for {label}.",
        "zh": "{label} 有未成交的买入订单。",
    },
    # -- WS-3 --------------------------------------------------------------------
    "ws3.title": {
        "en": "Selling {label} at a loss now would be a wash sale",
        "zh": "现在亏损卖出 {label} 会构成 wash sale",
    },
    "ws3.body": {
        "en": "You bought {replacements} in the last 30 days. Selling these lots at a loss "
        "today would defer part of the loss:\n{lines}\n\nFrom {clear} those purchases no "
        "longer count, provided you do not buy {label} again within 30 days after the sale.",
        "zh": "你在过去 30 天内买入了 {replacements}。今天亏损卖出以下批次，部分亏损会被递延："
        "\n{lines}\n\n从 {clear} 起，上述买入不再计入，前提是卖出后 30 天内不再买入 {label}。",
    },
    "ws3.line": {
        "en": "- the {date} lot ({what}, unrealized loss {loss}): {affected} affected, "
        "{deferred} deferred",
        "zh": "- {date} 买入的批次（{what}，浮亏 {loss}）：涉及{affected}，{deferred} 的亏损被递延",
    },
    # -- short sale --------------------------------------------------------------
    "short.title": {
        "en": "Loss on covering a short in {label} with another short sale within 30 days",
        "zh": "回补 {label} 空头亏损，且 30 天内又做空了同一证券",
    },
    "short.body": {
        "en": "You closed a short position in {label} on {date} at a loss of {loss} and sold "
        "{label} short again on {dates}. Wash-sale rules also apply to short sales, with their "
        'own timing rules (Publication 550, "Short sales"). The app does not compute the '
        "disallowed amount.",
        "zh": "你在 {date} 回补 {label} 空头，亏损 {loss}，并在 {dates} 再次做空 {label}。"
        "Wash sale 规则同样适用于卖空，时间规则另有规定（Publication 550“Short sales”）。"
        "本应用不计算不能抵扣的金额。",
    },
    # -- HP-1 --------------------------------------------------------------------
    "hp1.title": {
        "en": "{label} lot becomes long-term on {lt} ({days} days)",
        "zh": "{label} 批次将于 {lt} 转为长期持有（还有 {days} 天）",
    },
    "hp1.gain": {
        "en": "Your {acq} {label} lot ({what}, unrealized gain {pnl}) becomes long-term on {lt}. "
        "Selling before then makes the gain short-term.",
        "zh": "你 {acq} 买入的 {label} 批次（{what}，浮盈 {pnl}）将于 {lt} 转为长期持有。"
        "在此之前卖出，收益按短期计算。",
    },
    "hp1.loss": {
        "en": "Your {acq} {label} lot ({what}, unrealized loss {pnl}) becomes long-term on {lt}. "
        "A loss keeps its short-term character only if the shares are sold before then.",
        "zh": "你 {acq} 买入的 {label} 批次（{what}，浮亏 {pnl}）将于 {lt} 转为长期持有。"
        "只有在此之前卖出，亏损才保持短期性质。",
    },
    "hp1.flat": {
        "en": "Your {acq} {label} lot ({what}) becomes long-term on {lt}. A sale before then is "
        "short-term.",
        "zh": "你 {acq} 买入的 {label} 批次（{what}）将于 {lt} 转为长期持有。"
        "在此之前卖出按短期计算。",
    },
    "hp1.tacked_unknown": {
        "en": "Part of this lot replaced shares sold in a wash sale that were bought before the "
        "trade history starts, so the holding period of that part is longer than shown.",
        "zh": "该批次部分股份是 wash sale 的替代股份，被卖出的股份在交易记录开始前买入，"
        "因此这部分的持有期比显示的更长。",
    },
    # -- HP-3 --------------------------------------------------------------------
    "hp3.title": {
        "en": "Options on {label} may change the holding period of {n} lot(s)",
        "zh": "{label} 的期权可能改变 {n} 个批次的持有期",
    },
    "hp3.body": {
        "en": "These {label} lots were held one year or less while you held these options: "
        "{hedges}. Lots: {lots}.",
        "zh": "以下 {label} 批次持有不超过一年时，你持有这些期权：{hedges}。涉及批次：{lots}。",
    },
    "hp3.put_rule": {
        "en": "A put bought while the stock is held one year or less is generally treated as "
        "a short sale: the holding period starts again when the put is sold, exercised or "
        'expires (Publication 550, "Put option as short sale").',
        "zh": "在股票持有不超过一年时买入的看跌期权，一般按卖空处理：持有期在看跌期权卖出、"
        "行权或到期时重新开始计算（Publication 550“Put option as short sale”）。",
    },
    "hp3.call_rule": {
        "en": "While a covered call that is in the money when written, or is not a qualified "
        "covered call, is open, the days may not count toward the stock's holding period, and "
        "the straddle rules may apply.",
        "zh": "如果备兑看涨期权在卖出时为价内，或不属于合格备兑看涨期权，则在其未平仓期间，"
        "股票持有期可能暂停计算，还可能适用跨式（straddle）规则。",
    },
    "hp3.call_possible": {
        "en": "Whether a covered call has this effect depends on its strike against the stock "
        "price on the day it was written, which the app could not fully check.",
        "zh": "备兑看涨期权是否有这种影响，取决于卖出当天行权价与股价的关系，本应用无法完全核实。",
    },
    "hp3.hidden": {
        "en": "The one-year date for these lots is therefore not shown.",
        "zh": "因此这里不显示这些批次的一年期满日期。",
    },
    "hp3.hedge": {
        "en": "{label} ({kind}, {start} to {end})",
        "zh": "{label}（{kind}，{start} 至 {end}）",
    },
    "hp3.kind.long_put": {"en": "long put", "zh": "买入看跌"},
    "hp3.kind.short_call": {"en": "short call", "zh": "卖出看涨"},
    "hp3.before_history": {"en": "before the trade history", "zh": "交易记录之前"},
    "hp3.open": {"en": "now (still open)", "zh": "现在，仍未平仓"},
    "hp3.lot": {"en": "{date} ({what})", "zh": "{date}（{what}）"},
    # -- HP-2 --------------------------------------------------------------------
    "hp2.closed_title": {
        "en": "{label} dividend going ex on {ex} will likely not be qualified",
        "zh": "{ex} 除息的 {label} 股息可能不属于合格股息",
    },
    "hp2.closed_body": {
        "en": "You held {what} for {held} days of the 121-day period around the {ex} "
        "ex-dividend date (more than 60 are needed) and sold on {sold}. The dividend{amount} "
        "will likely be taxed as ordinary income, not as a qualified dividend.",
        "zh": "在 {ex} 除息日前后的 121 天内，你持有 {what} {held} 天（需要超过 60 天），"
        "并于 {sold} 卖出。这笔股息{amount}可能按普通收入征税，而不是按合格股息。",
    },
    "hp2.open_title": {
        "en": "Hold {label} through {until} for the {ex} dividend to be qualified",
        "zh": "{label} 需持有至 {until}，{ex} 除息的股息才算合格股息",
    },
    "hp2.open_body": {
        "en": "You bought {what} on {acq}; it went ex-dividend on {ex}. Keep the shares through "
        "{until} for the dividend{amount} to count as qualified ({held} of the 61 days needed "
        "so far).",
        "zh": "你在 {acq} 买入 {what}，{ex} 除息。需持有至 {until}（含当天），这笔股息{amount}"
        "才算合格股息（目前已计 {held} 天，共需 61 天）。",
    },
    "hp2.possible_date": {
        "en": "If the covered call on {label} suspends the count, the date becomes {alt}.",
        "zh": "如果 {label} 的备兑看涨期权使计数暂停，日期将变为 {alt}。",
    },
    "hp2.possible_never": {
        "en": "If the covered call on {label} suspends the count, the dividend may not qualify "
        "at all.",
        "zh": "如果 {label} 的备兑看涨期权使计数暂停，这笔股息可能无法成为合格股息。",
    },
    "hp2.blocked_title": {
        "en": "{label} dividend going ex on {ex}: holding count paused by an open option",
        "zh": "{ex} 除息的 {label} 股息：持有天数因未平仓期权暂停计算",
    },
    "hp2.blocked_body": {
        "en": "You bought {what} on {acq}; it went ex-dividend on {ex}. Days while you hold "
        "{hedges} do not count toward the 61 days ({held} so far), so the dividend{amount} "
        "qualifies only if enough unhedged days remain before {window_end}.",
        "zh": "你在 {acq} 买入 {what}，{ex} 除息。持有 {hedges} 期间的天数不计入所需的 61 天"
        "（目前已计 {held} 天），因此只有在 {window_end} 之前还有足够的无对冲天数，"
        "这笔股息{amount}才能成为合格股息。",
    },
    "hp2.never_title": {
        "en": "{label} dividend going ex on {ex} can no longer be qualified",
        "zh": "{ex} 除息的 {label} 股息已无法成为合格股息",
    },
    "hp2.never_body": {
        "en": "You bought {what} on {acq}; it went ex-dividend on {ex}. With the hedged days "
        "left out, the lot cannot reach 61 days before the window ends on {window_end} "
        "({held} so far). The dividend{amount} will likely be taxed as ordinary income.",
        "zh": "你在 {acq} 买入 {what}，{ex} 除息。扣除对冲期间的天数后，该批次在窗口于 "
        "{window_end} 结束前无法达到 61 天（目前已计 {held} 天）。这笔股息{amount}可能按普通"
        "收入征税。",
    },
    "hp2.amount": {"en": " (about {amount})", "zh": "（约 {amount}）"},
    # -- not evaluated -----------------------------------------------------------
    "ne.no_trades": {
        "en": "Not checked: there is no trade history, so past sales and recent purchases are "
        "unknown.",
        "zh": "未检查：没有交易记录，无法得知过去的卖出和近期的买入。",
    },
    "ne.loss_unknown": {
        "en": "Some sales could not be checked because their gain or loss is unknown (no "
        "realized P&L and no cost basis in the trade history): {trades}.",
        "zh": "部分卖出无法检查，因为不知道其盈亏（交易记录中没有已实现盈亏，也没有成本）："
        "{trades}。",
    },
    "ne.no_lots": {
        "en": "Not checked for {keys}: the broker sent no tax lots for these positions.",
        "zh": "未检查 {keys}：券商没有提供这些持仓的税务批次。",
    },
    "ne.no_mark": {
        "en": "Not checked for {keys}: there is no usable current price or lot cost, so "
        "unrealized losses are unknown.",
        "zh": "未检查 {keys}：没有可用的当前价格或批次成本，无法得知浮亏。",
    },
    "ne.no_trades_dividend": {
        "en": "Shares sold around recent ex-dividend dates were not checked: there is no trade "
        "history. Shares still held were checked.",
        "zh": "近期除息日前后卖出的股份没有检查：没有交易记录。仍持有的股份已检查。",
    },
    "ne.no_dividends": {
        "en": "Not checked: no ex-dividend dates are available for the holdings.",
        "zh": "未检查：没有持仓的除息日数据。",
    },
    "ne.dividend_unknown_lot": {
        "en": "Not checked for {keys}: the shares sold were bought before the trade history "
        "starts, so the days held around the ex-dividend date are unknown.",
        "zh": "未检查 {keys}：卖出的股份在交易记录开始前买入，无法得知除息日前后的持有天数。",
    },
    "ne.short_lots": {
        "en": "Not checked for short lots of {keys}: holding periods of short sales follow "
        "separate rules.",
        "zh": "未检查 {keys} 的空头批次：卖空的持有期适用另外的规则。",
    },
}


def _t(ctx: HousekeepingContext, name: str, **params: object) -> str:
    return ctx.tr(MESSAGES[name], **params)


def _sentences(ctx: HousekeepingContext, parts: Iterable[str]) -> str:
    """Join sentences: a space in English, nothing in Chinese."""
    return ("" if ctx.language == "zh" else " ").join(parts)


def _money(value: float, currency: str = "USD") -> str:
    return fmt_money(value, currency, 2)


def _label(inst: Instrument) -> str:
    return inst.key if inst.is_option else inst.symbol.upper()


def _what(ctx: HousekeepingContext, inst: Instrument, units: float) -> str:
    if inst.is_option:
        return _t(ctx, "q.contracts", qty=fmt_qty(units), label=_label(inst))
    return _t(ctx, "q.shares", qty=fmt_qty(units), label=_label(inst))


def _instrument_by_key(ctx: HousekeepingContext, key: str, ledger: _Ledger) -> Instrument | None:
    inst = ctx.instrument(key)
    if inst is not None:
        return inst
    for o in ledger.opens:
        if o.instrument.key == key:
            return o.instrument
    return None


def _base_assumptions(ctx: HousekeepingContext, *, uses_history: bool) -> list[str]:
    notes = [_t(ctx, "a.one_account", account=ctx.account_id)]
    notes += [_t(ctx, "a.household_note", note=n) for n in ctx.household_notes]
    notes.append(_t(ctx, "a.trade_dates"))
    if uses_history:
        start = ctx.history_start()
        if start is not None:
            notes.append(_t(ctx, "a.history_short", start=start.isoformat()))
    return notes


def _wash_assumptions(
    ctx: HousekeepingContext, keys: Iterable[str], *, fifo: bool, options: bool
) -> list[str]:
    notes = _base_assumptions(ctx, uses_history=True)
    if fifo:
        notes.append(_t(ctx, "a.fifo"))
    mismatch = sorted(set(keys) & _ledger(ctx).lot_method_mismatch)
    if mismatch:
        notes.append(_t(ctx, "a.lot_mismatch", keys=", ".join(mismatch)))
    gaps = sorted(set(keys) & _ledger(ctx).history_gaps)
    if gaps:
        notes.append(_t(ctx, "a.history_gap", keys=", ".join(gaps)))
    if options:
        notes.append(_t(ctx, "a.option_equiv"))
    return notes


def _pnl_notes(ctx: HousekeepingContext, sale: LossSale) -> list[str]:
    """Say where a sale's loss came from when it is not our own computation."""
    if sale.pnl_source == "broker":
        return [_t(ctx, "a.broker_pnl")]
    if sale.pnl_source == "broker_allocated":
        return [_t(ctx, "a.broker_pnl_allocated")]
    return []


# =============================================================================
# Checks: wash sales
# =============================================================================

_WASH_DESCRIPTIONS: dict[str, Text] = {
    CHECK_TRIGGERED: {"en": "Wash sale already triggered", "zh": "已触发的 wash sale"},
    CHECK_POSSIBLE: {"en": "Possible wash sale (unsettled identity)", "zh": "可能的 wash sale"},
    CHECK_WINDOW: {"en": "Wash-sale window still open", "zh": "wash sale 窗口未结束"},
    CHECK_RECENT: {
        "en": "Selling now would be a wash sale",
        "zh": "现在卖出会构成 wash sale",
    },
    CHECK_SHORT: {"en": "Wash sale on a short sale", "zh": "卖空的 wash sale"},
}


def _no_trades(ctx: HousekeepingContext, check_id: str) -> Iterator[CheckOutput]:
    yield ctx.not_evaluated(check_id, NotEvaluatedReason.MISSING_DATA, _t(ctx, "ne.no_trades"))


def _replacement_list(
    ctx: HousekeepingContext, matches: list[ReplacementMatch], ledger: _Ledger
) -> str:
    items = []
    for m in matches:
        inst = _instrument_by_key(ctx, m.instrument_key, ledger)
        mult = inst.multiplier if inst and inst.multiplier else 1.0
        what = (
            _what(ctx, inst, m.share_equivalents / mult)
            if inst
            else f"{fmt_qty(m.share_equivalents)} {m.instrument_key}"
        )
        if m.in_ira:
            where = _t(ctx, "in_ira", account=m.account_id)
        elif m.account_id != ctx.account_id:
            where = _t(ctx, "in_account", account=m.account_id)
        else:
            where = ""
        items.append(_t(ctx, "ws.item", what=what, date=m.trade_date.isoformat(), where=where))
    return _t(ctx, "list.sep").join(items)


def _match_facts(m: ReplacementMatch) -> dict[str, object]:
    return m.model_dump(mode="json")


def _sale_facts(sale: LossSale) -> dict[str, object]:
    return {
        "sale_trade_id": sale.trade_id,
        "sale_date": sale.trade_date,
        "instrument_key": sale.instrument_key,
        "currency": sale.currency,
        "units_sold_at_loss": sale.units_sold,
        "share_equivalents_sold_at_loss": sale.share_equivalents,
        "loss": round(sale.loss, 2),
        "pnl_source": sale.pnl_source,
        "composition_source": sale.composition_source,
        "window_start": sale.window_start,
        "window_end": sale.window_end,
        "first_safe_date": sale.first_safe_date,
        "history_covers_window": sale.history_covers_window,
        "broker_reported": sale.broker_reported,
    }


@register_check(
    CHECK_TRIGGERED,
    family=CheckFamily.TAX,
    research_ids=("WS-1",),
    tax_profiles=US_TAXABLE,
    description=_WASH_DESCRIPTIONS[CHECK_TRIGGERED],
)
def check_wash_sale_triggered(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    if not ctx.trades:
        yield from _no_trades(ctx, CHECK_TRIGGERED)
        return
    analysis = analyze_wash_sales(ctx)
    ledger = _ledger(ctx)
    for sale in analysis.loss_sales:
        if not sale.same:
            continue
        inst = _instrument_by_key(ctx, sale.instrument_key, ledger)
        assert inst is not None
        cur = sale.currency
        disallowed = sale.disallowed_same
        allowed = sale.loss - disallowed
        ira_amount = sum(m.disallowed_loss for m in sale.same if m.in_ira)
        severity = Severity.WARNING
        if ira_amount > _MONEY_EPS:
            severity = Severity.CRITICAL
        elif sale.broker_reported:
            severity = Severity.INFO
        label = _label(inst)
        title = _t(
            ctx,
            "ws1.title",
            disallowed=_money(disallowed, cur),
            label=label,
            date=sale.trade_date.isoformat(),
        )
        parts = [
            _t(
                ctx,
                "ws1.body",
                sold=_what(ctx, inst, sale.units_sold),
                date=sale.trade_date.isoformat(),
                loss=_money(sale.loss, cur),
                replacements=_replacement_list(ctx, sale.same, ledger),
                disallowed=_money(disallowed, cur),
                allowed=_money(allowed, cur),
            )
        ]
        taxable = [m for m in sale.same if not m.in_ira and m.acquisition_cost is not None]
        if taxable:
            items = []
            seen: set[str] = set()
            for m in taxable:
                if m.acquisition_trade_id in seen:
                    continue
                seen.add(m.acquisition_trade_id)
                acq_inst = _instrument_by_key(ctx, m.instrument_key, ledger) or inst
                mult = acq_inst.multiplier or 1.0
                items.append(
                    _t(
                        ctx,
                        "ws1.basis_item",
                        what=_what(ctx, acq_inst, m.acquisition_share_equivalents / mult),
                        date=m.trade_date.isoformat(),
                        before=_money(m.acquisition_cost or 0.0, cur),
                        after=_money(m.adjusted_cost or 0.0, cur),
                    )
                )
            parts.append(_t(ctx, "ws1.basis", items=_t(ctx, "list.sep").join(items)))
        if ira_amount > _MONEY_EPS:
            parts.append(_t(ctx, "ws1.ira", amount=_money(ira_amount, cur)))
        if sale.window_end >= ctx.as_of and sale.unwashed_share_equivalents > QTY_EPS:
            parts.append(_t(ctx, "ws1.window_open", end=sale.window_end.isoformat()))
        keys = [sale.instrument_key] + [m.instrument_key for m in sale.same]
        notes = _wash_assumptions(
            ctx,
            keys,
            fifo=sale.composition_source == "fifo",
            options=any(_is_opt_key(ctx, k, ledger) for k in keys),
        )
        notes += _pnl_notes(ctx, sale)
        if sale.broker_reported:
            notes.append(_t(ctx, "a.broker_reported"))
        facts = _sale_facts(sale) | {
            "disallowed_loss": round(disallowed, 2),
            "allowed_loss": round(allowed, 2),
            "permanently_disallowed_ira": round(ira_amount, 2),
            "matched_share_equivalents": sale.matched_same,
            "replacements": [_match_facts(m) for m in sale.same],
        }
        yield ctx.result(
            CHECK_TRIGGERED,
            severity=severity,
            title=title,
            body="\n\n".join(parts),
            facts=facts,
            instrument_keys=keys,
            account_id=sale.account_id,
            assumptions=notes,
            dedupe_key=f"{CHECK_TRIGGERED}:{sale.account_id}:{sale.trade_id}",
        )
    yield from _loss_unknown(ctx, CHECK_TRIGGERED, analysis)


def _is_opt_key(ctx: HousekeepingContext, key: str, ledger: _Ledger) -> bool:
    inst = _instrument_by_key(ctx, key, ledger)
    return bool(inst and inst.is_option)


def _loss_unknown(
    ctx: HousekeepingContext, check_id: str, analysis: WashSaleAnalysis
) -> Iterator[CheckOutput]:
    if analysis.undetermined_trade_ids:
        ids = sorted(set(analysis.undetermined_trade_ids))
        yield ctx.not_evaluated(
            check_id,
            NotEvaluatedReason.MISSING_DATA,
            _t(ctx, "ne.loss_unknown", trades=", ".join(ids)),
            detail={"trade_ids": ids},
        )


@register_check(
    CHECK_POSSIBLE,
    family=CheckFamily.TAX,
    research_ids=("WS-4",),
    tax_profiles=US_TAXABLE,
    description=_WASH_DESCRIPTIONS[CHECK_POSSIBLE],
)
def check_wash_sale_possible(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    if not ctx.trades:
        yield from _no_trades(ctx, CHECK_POSSIBLE)
        return
    analysis = analyze_wash_sales(ctx)
    ledger = _ledger(ctx)
    for sale in analysis.loss_sales:
        if not sale.possible:
            continue
        inst = _instrument_by_key(ctx, sale.instrument_key, ledger)
        assert inst is not None
        cur = sale.currency
        amount = sum(m.disallowed_loss for m in sale.possible)
        in_ira = any(m.in_ira for m in sale.possible)
        others = ", ".join(
            dict.fromkeys(_display_key(ctx, m.instrument_key, ledger) for m in sale.possible)
        )
        keys = [sale.instrument_key] + [m.instrument_key for m in sale.possible]
        notes = _wash_assumptions(
            ctx,
            keys,
            fifo=sale.composition_source == "fifo",
            options=any(_is_opt_key(ctx, k, ledger) for k in keys),
        )
        notes += _pnl_notes(ctx, sale)
        notes.append(_t(ctx, "a.possible_identity"))
        yield ctx.result(
            CHECK_POSSIBLE,
            # Unsettled identity: info, never above warning (IRA replacement).
            severity=Severity.WARNING if in_ira else Severity.INFO,
            title=_t(
                ctx,
                "ws4.title",
                label=_label(inst),
                date=sale.trade_date.isoformat(),
                others=others,
            ),
            body=_t(
                ctx,
                "ws4.body",
                sold=_what(ctx, inst, sale.units_sold),
                date=sale.trade_date.isoformat(),
                loss=_money(sale.loss, cur),
                replacements=_replacement_list(ctx, sale.possible, ledger),
                amount=_money(amount, cur),
            ),
            facts=_sale_facts(sale)
            | {
                "kind": "past_sale",
                "possibly_disallowed_loss": round(amount, 2),
                "replacements": [_match_facts(m) for m in sale.possible],
            },
            instrument_keys=keys,
            account_id=sale.account_id,
            assumptions=notes,
            dedupe_key=f"{CHECK_POSSIBLE}:{sale.account_id}:{sale.trade_id}",
        )
    yield from _recent_purchase_results(ctx, possible=True)


def _display_key(ctx: HousekeepingContext, key: str, ledger: _Ledger) -> str:
    inst = _instrument_by_key(ctx, key, ledger)
    return _label(inst) if inst else key


@register_check(
    CHECK_WINDOW,
    family=CheckFamily.TAX,
    research_ids=("WS-2",),
    tax_profiles=US_TAXABLE,
    description=_WASH_DESCRIPTIONS[CHECK_WINDOW],
)
def check_wash_sale_window_open(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    if not ctx.trades:
        yield from _no_trades(ctx, CHECK_WINDOW)
        return
    analysis = analyze_wash_sales(ctx)
    ledger = _ledger(ctx)
    for sale in analysis.loss_sales:
        if ctx.as_of > sale.window_end or sale.unwashed_share_equivalents <= QTY_EPS:
            continue
        inst = _instrument_by_key(ctx, sale.instrument_key, ledger)
        assert inst is not None
        cur = sale.currency
        at_risk = sale.loss * sale.unwashed_share_equivalents / sale.share_equivalents
        label = _label(inst)
        und = inst.market_symbol
        if inst.is_option:
            right = _t(ctx, "right.call" if inst.right is OptionRight.CALL else "right.put")
            what = _t(ctx, "ws2.what_option", right=right, und=und)
        else:
            what = _t(ctx, "ws2.what_stock", label=label)
        parts = [
            _t(
                ctx,
                "ws2.body",
                sold=_what(ctx, inst, sale.units_sold),
                date=sale.trade_date.isoformat(),
                loss=_money(at_risk, cur),
                what=what,
                last=sale.window_end.isoformat(),
                safe=sale.first_safe_date.isoformat(),
            )
        ]
        severity = Severity.INFO
        drip_on = ctx.drip_symbols is not None and und in {s.upper() for s in ctx.drip_symbols}
        order_open = ctx.open_buy_order_keys is not None and (
            sale.instrument_key in ctx.open_buy_order_keys or und in ctx.open_buy_order_keys
        )
        if drip_on:
            severity = Severity.WARNING
            parts.append(_t(ctx, "ws2.drip", label=und, safe=sale.first_safe_date.isoformat()))
        if order_open:
            severity = Severity.WARNING
            parts.append(_t(ctx, "ws2.order", label=label))
        notes = _wash_assumptions(
            ctx,
            [sale.instrument_key],
            fifo=sale.composition_source == "fifo",
            options=inst.is_option,
        )
        notes += _pnl_notes(ctx, sale)
        notes.append(_t(ctx, "a.safe_date"))
        if ctx.drip_symbols is None:
            notes.append(_t(ctx, "a.drip_unknown"))
        yield ctx.result(
            CHECK_WINDOW,
            severity=severity,
            title=_t(
                ctx,
                "ws2.title",
                label=label,
                date=sale.trade_date.isoformat(),
                safe=sale.first_safe_date.isoformat(),
            ),
            body="\n\n".join(parts),
            facts=_sale_facts(sale)
            | {
                "loss_not_yet_disallowed": round(at_risk, 2),
                "unwashed_share_equivalents": sale.unwashed_share_equivalents,
                "last_wash_date": sale.window_end,
                "drip_on": None if ctx.drip_symbols is None else drip_on,
                "open_buy_order": None if ctx.open_buy_order_keys is None else order_open,
            },
            instrument_keys=[sale.instrument_key],
            account_id=sale.account_id,
            deadline=sale.first_safe_date,
            assumptions=notes,
            dedupe_key=f"{CHECK_WINDOW}:{sale.account_id}:{sale.trade_id}",
        )
    yield from _loss_unknown(ctx, CHECK_WINDOW, analysis)


@register_check(
    CHECK_RECENT,
    family=CheckFamily.TAX,
    research_ids=("WS-3",),
    tax_profiles=US_TAXABLE,
    description=_WASH_DESCRIPTIONS[CHECK_RECENT],
)
def check_wash_sale_recent_purchase(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    if not ctx.trades:
        yield from _no_trades(ctx, CHECK_RECENT)
        return
    yield from _recent_purchase_results(ctx, possible=False)


@dataclass
class _LossLot:
    lot: Lot
    inst: Instrument
    acquired: date
    equiv: float
    unrealized: float  # negative


def _loss_lots(ctx: HousekeepingContext, check_id: str) -> tuple[list[_LossLot], list[CheckOutput]]:
    out: list[_LossLot] = []
    no_mark: list[str] = []
    for lot in ctx.lots:
        if lot.quantity <= QTY_EPS:
            continue
        pos = ctx.position(lot.instrument_key)
        if pos is None or not _finite(pos.mark_price, lot.cost_basis_money):
            no_mark.append(lot.instrument_key)
            continue
        inst = pos.instrument
        if not wash_eligible(inst, ctx):
            continue
        mult = inst.multiplier or 1.0
        unrealized = lot.quantity * mult * pos.mark_price - lot.cost_basis_money
        if unrealized < -_MONEY_EPS:
            out.append(
                _LossLot(
                    lot, inst, exchange_date(lot.open_datetime), lot.quantity * mult, unrealized
                )
            )
    notes: list[CheckOutput] = []
    if no_mark:
        keys = sorted(set(no_mark))
        notes.append(
            ctx.not_evaluated(
                check_id,
                NotEvaluatedReason.MISSING_DATA,
                _t(ctx, "ne.no_mark", keys=", ".join(keys)),
                instrument_keys=keys,
            )
        )
    return out, notes


def _finite(*values: float | None) -> bool:
    return all(v is not None and math.isfinite(v) for v in values)


def _recent_purchase_results(ctx: HousekeepingContext, *, possible: bool) -> Iterator[CheckOutput]:
    """WS-3 (``possible=False``) and its WS-4 variant (``possible=True``)."""
    check_id = CHECK_POSSIBLE if possible else CHECK_RECENT
    state = _wash_state(ctx)
    ledger = _ledger(ctx)
    loss_lots, notes = _loss_lots(ctx, check_id)
    yield from notes
    since = ctx.as_of - timedelta(days=WASH_DAYS)
    wanted = Relation.POSSIBLE if possible else Relation.SAME
    by_key: dict[str, list[_LossLot]] = defaultdict(list)
    for ll in loss_lots:
        by_key[ll.inst.key].append(ll)
    for key, lots in sorted(by_key.items()):
        inst = lots[0].inst
        candidates: list[tuple[_Open, float]] = []
        for o in state.acquisitions:
            if o.trade_date is None or not (since <= o.trade_date <= ctx.as_of):
                continue
            if wash_relation(inst, o.instrument, ctx, written_put=o.written_put) is not wanted:
                continue
            avail = o.equiv - state.consumed_same[o.open_id]
            if possible:
                avail -= state.consumed_possible[o.open_id]
            if avail > QTY_EPS:
                candidates.append((o, avail))
        cur = lots[0].lot.currency
        lines = []
        lot_facts = []
        used: dict[str, tuple[_Open, float]] = {}
        max_deferred = 0.0
        for ll in sorted(lots, key=lambda x: x.acquired):
            # A lot is not its own replacement: leave out the purchase it came from.
            own = [
                (o, a)
                for o, a in candidates
                if not (
                    o.account_id == ctx.account_id
                    and o.instrument.key == key
                    and o.trade_date == ll.acquired
                )
            ]
            total = sum(a for _, a in own)
            if total <= QTY_EPS:
                continue
            for o, a in own:
                used[o.open_id] = (o, a)
            affected = min(ll.equiv, total)
            deferred = -ll.unrealized * affected / ll.equiv
            max_deferred = max(max_deferred, deferred)
            lines.append(
                _t(
                    ctx,
                    "ws3.line",
                    date=ll.acquired.isoformat(),
                    what=_what(ctx, inst, ll.lot.quantity),
                    loss=_money(-ll.unrealized, cur),
                    affected=_t(ctx, "q.equiv", qty=fmt_qty(affected)),
                    deferred=_money(deferred, cur),
                )
            )
            lot_facts.append(
                {
                    "acquired": ll.acquired,
                    "quantity": ll.lot.quantity,
                    "share_equivalents": ll.equiv,
                    "cost_basis_money": ll.lot.cost_basis_money,
                    "unrealized_loss": round(-ll.unrealized, 2),
                    "replacement_share_equivalents": total,
                    "affected_share_equivalents": affected,
                    "deferred_if_sold_today": round(deferred, 2),
                }
            )
        if not used:
            continue
        recent = sorted(used.values(), key=lambda x: x[0].order)
        total_recent = sum(a for _, a in recent)
        clear = max(o.trade_date for o, _ in recent if o.trade_date) + timedelta(days=WASH_DAYS + 1)
        matches = [
            ReplacementMatch(
                acquisition_trade_id=o.open_id,
                account_id=o.account_id,
                instrument_key=o.instrument.key,
                trade_date=o.trade_date,
                relation=wanted,
                share_equivalents=a,
                acquisition_share_equivalents=o.equiv,
                disallowed_loss=0.0,
                basis_adjustment=0.0,
                acquisition_cost=o.cost,
                adjusted_cost=o.cost,
                in_ira=ctx.profile_for(o.account_id) == "us_ira",
                sale_date=ctx.as_of,
            )
            for o, a in recent
            if o.trade_date is not None
        ]
        replacements = _replacement_list(ctx, matches, ledger)
        keys = [key] + [m.instrument_key for m in matches]
        assumptions = _wash_assumptions(
            ctx, keys, fifo=False, options=any(_is_opt_key(ctx, k, ledger) for k in keys)
        )
        assumptions.append(_t(ctx, "a.cost_basis"))
        assumptions.append(_t(ctx, "a.safe_date"))
        if possible:
            assumptions.append(_t(ctx, "a.possible_identity"))
        facts = {
            "kind": "recent_purchase",
            "instrument_key": key,
            "currency": cur,
            "mark_price": ctx.position(key).mark_price,  # type: ignore[union-attr]
            "lookback_start": since,
            "recent_share_equivalents": total_recent,
            "clear_date": clear,
            "max_deferred_if_sold_today": round(max_deferred, 2),
            "lots": lot_facts,
            "recent_purchases": [m.model_dump(mode="json") for m in matches],
        }
        if possible:
            title = _t(ctx, "ws4.recent_title", label=_label(inst))
            body = _t(
                ctx,
                "ws4.recent_body",
                replacements=replacements,
                label=_label(inst),
                amount=_money(max_deferred, cur),
            )
        else:
            title = _t(ctx, "ws3.title", label=_label(inst))
            body = _t(
                ctx,
                "ws3.body",
                replacements=replacements,
                lines="\n".join(lines),
                clear=clear.isoformat(),
                label=_label(inst),
            )
        yield ctx.result(
            check_id,
            severity=Severity.INFO,
            title=title,
            body=body,
            facts=facts,
            instrument_keys=keys,
            deadline=clear,
            assumptions=assumptions,
            dedupe_key=f"{check_id}:recent:{ctx.account_id}:{key}",
        )


@register_check(
    CHECK_SHORT,
    family=CheckFamily.TAX,
    research_ids=("WS-1",),
    tax_profiles=US_TAXABLE,
    description=_WASH_DESCRIPTIONS[CHECK_SHORT],
)
def check_wash_sale_short(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    if not ctx.trades:
        yield from _no_trades(ctx, CHECK_SHORT)
        return
    ledger = _ledger(ctx)
    for s in analyze_wash_sales(ctx).short_sale_losses:
        inst = _instrument_by_key(ctx, s.instrument_key, ledger)
        assert inst is not None
        dates = ", ".join(d.isoformat() for d in s.reshort_dates)
        yield ctx.result(
            CHECK_SHORT,
            severity=Severity.INFO,
            title=_t(ctx, "short.title", label=_label(inst)),
            body=_t(
                ctx,
                "short.body",
                label=_label(inst),
                date=s.trade_date.isoformat(),
                loss=_money(s.loss, s.currency),
                dates=dates,
            ),
            facts=s.model_dump(mode="json"),
            instrument_keys=[s.instrument_key],
            account_id=s.account_id,
            assumptions=_wash_assumptions(
                ctx, [s.instrument_key], fifo=True, options=inst.is_option
            ),
            dedupe_key=f"{CHECK_SHORT}:{s.account_id}:{s.trade_id}",
        )


# =============================================================================
# Checks: holding period
# =============================================================================


@dataclass
class _Segment:
    units: float  # instrument units of the lot in this segment
    start: date  # acquisition date to count from (shifted back for tacking)
    tacked_days: int  # days carried over from wash-sale shares (0 = none)
    tacking_unknown: bool = False


def _lot_time(lot: Lot) -> float:
    """Sort key for lots opened on the same day (naive times are exchange-local)."""
    dt = lot.open_datetime
    return (dt if dt.tzinfo is not None else dt.replace(tzinfo=EXCHANGE_TZ)).timestamp()


def _lot_key(lot: Lot) -> str:
    """Identifies a lot across runs, also when several lots share a trade date."""
    return lot.open_datetime.isoformat()


def _lot_segments(ctx: HousekeepingContext, lot: Lot, inst: Instrument) -> list[_Segment]:
    """Split a lot into parts with one holding-period start each. Wash-sale
    replacement shares carry over the holding period of the shares they
    replaced (Pub 550; 26 U.S.C. 1091(d))."""
    plan = ctx.memo("tax.tacking_plan", lambda: _tacking_plan(ctx))
    segments = plan.get(id(lot))
    if segments is None:
        return [_Segment(lot.quantity, exchange_date(lot.open_datetime), 0)]
    return segments


def _tacking_plan(ctx: HousekeepingContext) -> dict[int, list[_Segment]]:
    """Segments of every open lot. Replacement shares are handed out once: when
    the broker splits one day's purchases into several lots, the shares bought
    first (and the lots opened first) take the carried-over holding period."""
    matches: list[tuple[tuple, str, ReplacementMatch]] = []
    if ctx.trades:
        order = {o.open_id: o.order for o in _ledger(ctx).opens}
        for sale in analyze_wash_sales(ctx).loss_sales:
            for m in sale.same:
                if m.in_ira or m.account_id != ctx.account_id:
                    continue
                matches.append((order.get(m.acquisition_trade_id, ()), sale.trade_id, m))
    matches.sort(key=lambda x: x[0])
    left_by_match: dict[tuple[str, str, date | None], float] = {}
    plan: dict[int, list[_Segment]] = {}
    for lot in sorted(ctx.lots, key=lambda x: (exchange_date(x.open_datetime), _lot_time(x))):
        if lot.quantity <= QTY_EPS:
            continue
        pos = ctx.position(lot.instrument_key)
        inst = pos.instrument if pos else ctx.instrument(lot.instrument_key)
        acquired = exchange_date(lot.open_datetime)
        segments: list[_Segment] = []
        left = lot.quantity
        mult = (inst.multiplier if inst else 1.0) or 1.0
        for _, sale_id, m in matches:
            if left <= QTY_EPS:
                break
            if m.instrument_key != lot.instrument_key or m.trade_date != acquired:
                continue
            k = (sale_id, m.acquisition_trade_id, m.sold_lot_acquired)
            avail = left_by_match.setdefault(k, m.share_equivalents)
            if avail <= QTY_EPS:
                continue
            units = min(avail / mult, left)
            left_by_match[k] = avail - units * mult
            left -= units
            if m.sold_lot_acquired is None:
                segments.append(_Segment(units, acquired, 0, tacking_unknown=True))
            else:
                days = (m.sale_date - m.sold_lot_acquired).days
                segments.append(_Segment(units, acquired - timedelta(days=days), days))
        if left > QTY_EPS:
            segments.append(_Segment(left, acquired, 0))
        plan[id(lot)] = segments
    return plan


def _clock_affected_lots(ctx: HousekeepingContext) -> dict[tuple[str, date], list[Hedge]]:
    """(instrument key, acquired) of stock lots whose clock a hedge may change."""
    affected: dict[tuple[str, date], list[Hedge]] = {}
    for lot in ctx.lots:
        pos = ctx.position(lot.instrument_key)
        if pos is None or lot.quantity <= QTY_EPS:
            continue
        inst = pos.instrument
        if inst.asset_class not in _STOCKLIKE:
            continue
        acquired = exchange_date(lot.open_datetime)
        hedges = [
            h
            for h in _hedges_on(ctx, inst.market_symbol)
            if h.effect != "no_effect" and _overlaps_short_term(h, acquired, ctx)
        ]
        if hedges:
            affected[(inst.key, acquired)] = hedges
    return affected


@register_check(
    CHECK_LONG_TERM,
    family=CheckFamily.TAX,
    research_ids=("HP-1",),
    tax_profiles=US_TAXABLE,
    params={"window_days": 30, "warning_days": 7},
    description={"en": "Lot about to turn long-term", "zh": "即将转为长期持有的批次"},
)
def check_long_term_soon(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    """HP-1. Params: ``window_days`` (default 30) how far ahead to look;
    ``warning_days`` (default 7) when a lot with a gain becomes a warning."""
    window = int(ctx.param(CHECK_LONG_TERM, "window_days"))
    warn_days = int(ctx.param(CHECK_LONG_TERM, "warning_days"))
    missing_lots = [
        p.key
        for p in ctx.snapshot.positions
        if abs(p.quantity) > QTY_EPS
        and p.instrument.asset_class in _HOLDING_CLASSES
        and not any(lot.instrument_key == p.key for lot in ctx.lots)
    ]
    if missing_lots:
        yield ctx.not_evaluated(
            CHECK_LONG_TERM,
            NotEvaluatedReason.MISSING_DATA,
            _t(ctx, "ne.no_lots", keys=", ".join(sorted(missing_lots))),
            instrument_keys=sorted(missing_lots),
        )
    short_lots = sorted({lot.instrument_key for lot in ctx.lots if lot.quantity < -QTY_EPS})
    if short_lots:
        yield ctx.not_evaluated(
            CHECK_LONG_TERM,
            NotEvaluatedReason.NOT_APPLICABLE,
            _t(ctx, "ne.short_lots", keys=", ".join(short_lots)),
            instrument_keys=short_lots,
        )
    hedged = _clock_affected_lots(ctx)
    for lot in ctx.lots:
        if lot.quantity <= QTY_EPS:
            continue
        pos = ctx.position(lot.instrument_key)
        inst = pos.instrument if pos else ctx.instrument(lot.instrument_key)
        if inst is None or inst.asset_class not in _HOLDING_CLASSES:
            continue
        if _is_index_option(inst, ctx):
            continue  # section 1256: 60/40 regardless of holding period
        acquired = exchange_date(lot.open_datetime)
        if (inst.key, acquired) in hedged:
            continue  # reported by tax.holding.hedge_clock instead of a date
        mult = inst.multiplier or 1.0
        for seg in _lot_segments(ctx, lot, inst):
            lt = first_long_term_sale_date(seg.start)
            days_left = (lt - ctx.as_of).days
            if not (0 < days_left <= window):
                continue
            pnl = None
            if pos is not None and _finite(pos.mark_price, lot.cost_basis_money):
                cost = lot.cost_basis_money * seg.units / lot.quantity
                pnl = seg.units * mult * pos.mark_price - cost
            severity = Severity.INFO
            if pnl is not None and pnl > _MONEY_EPS and days_left <= warn_days:
                severity = Severity.WARNING
            label = _label(inst)
            fields = {
                "acq": acquired.isoformat(),
                "label": label,
                "what": _what(ctx, inst, seg.units),
                "lt": lt.isoformat(),
            }
            if pnl is not None and pnl > _MONEY_EPS:
                body = _t(ctx, "hp1.gain", pnl=_money(pnl, lot.currency), **fields)
            elif pnl is not None and pnl < -_MONEY_EPS:
                body = _t(ctx, "hp1.loss", pnl=_money(-pnl, lot.currency), **fields)
            else:
                body = _t(ctx, "hp1.flat", **fields)
            notes = _base_assumptions(ctx, uses_history=False)
            if is_month_end(seg.start):
                notes.append(_t(ctx, "a.month_end"))
            if seg.tacked_days:
                notes.append(_t(ctx, "a.tacked", qty=fmt_qty(seg.units), days=seg.tacked_days))
                if seg.units < lot.quantity - QTY_EPS or lot.quantity < _acq_units(
                    ctx, inst.key, acquired
                ):
                    notes.append(_t(ctx, "a.tacked_assumed"))
            if seg.tacking_unknown:
                body = _sentences(ctx, [body, _t(ctx, "hp1.tacked_unknown")])
            if pnl is not None:
                notes.append(_t(ctx, "a.cost_basis"))
            notes.append(_t(ctx, "a.no_advice"))
            yield ctx.result(
                CHECK_LONG_TERM,
                severity=severity,
                title=_t(ctx, "hp1.title", label=label, lt=lt.isoformat(), days=days_left),
                body=body,
                facts={
                    "instrument_key": inst.key,
                    "acquired": acquired,
                    "holding_start": seg.start,
                    "tacked_days": seg.tacked_days,
                    "tacking_unknown": seg.tacking_unknown,
                    "month_end_rule": is_month_end(seg.start),
                    "quantity": seg.units,
                    "first_long_term_date": lt,
                    "days_left": days_left,
                    "unrealized_pnl": None if pnl is None else round(pnl, 2),
                    "currency": lot.currency,
                },
                instrument_keys=[inst.key],
                deadline=lt,
                assumptions=notes,
                dedupe_key=f"{CHECK_LONG_TERM}:{ctx.account_id}:{inst.key}:"
                f"{_lot_key(lot)}:{seg.start.isoformat()}",
            )


def _acq_units(ctx: HousekeepingContext, key: str, day: date) -> float:
    return sum(
        o.units
        for o in _ledger(ctx).opens
        if o.long
        and o.account_id == ctx.account_id
        and o.instrument.key == key
        and o.trade_date == day
    )


@register_check(
    CHECK_HEDGE,
    family=CheckFamily.TAX,
    research_ids=("HP-3",),
    tax_profiles=US_TAXABLE,
    description={
        "en": "Option on a short-term lot changes its tax clock",
        "zh": "期权改变短期批次的持有期",
    },
)
def check_hedge_clock(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    affected = _clock_affected_lots(ctx)
    by_underlying: dict[str, list[tuple[Lot, Instrument, list[Hedge]]]] = defaultdict(list)
    for lot in ctx.lots:
        pos = ctx.position(lot.instrument_key)
        if pos is None:
            continue
        hedges = affected.get((pos.instrument.key, exchange_date(lot.open_datetime)))
        if hedges:
            by_underlying[pos.instrument.market_symbol].append((lot, pos.instrument, hedges))
    for und, items in sorted(by_underlying.items()):
        hedges: dict[str, Hedge] = {}
        for _, _, hs in items:
            for h in hs:
                hedges.setdefault(f"{h.instrument_key}:{h.start}", h)
        hedge_list = sorted(hedges.values(), key=lambda h: (h.start or date.min, h.instrument_key))
        hedge_text = _t(ctx, "list.sep").join(_hedge_text(ctx, h) for h in hedge_list)
        lots_text = _t(ctx, "list.sep").join(
            _t(
                ctx,
                "hp3.lot",
                date=exchange_date(lot.open_datetime).isoformat(),
                what=_what(ctx, inst, lot.quantity),
            )
            for lot, inst, _ in sorted(items, key=lambda x: x[0].open_datetime)
        )
        parts = [_t(ctx, "hp3.body", label=und, hedges=hedge_text, lots=lots_text)]
        if any(h.kind == "long_put" for h in hedge_list):
            parts.append(_t(ctx, "hp3.put_rule"))
        if any(h.kind == "short_call" for h in hedge_list):
            parts.append(_t(ctx, "hp3.call_rule"))
        if any(h.effect == "possible" for h in hedge_list):
            parts.append(_t(ctx, "hp3.call_possible"))
        parts.append(_t(ctx, "hp3.hidden"))
        notes = _base_assumptions(ctx, uses_history=True)
        notes.append(_t(ctx, "a.whole_holding"))
        keys = [inst.key for _, inst, _ in items] + [h.instrument_key for h in hedge_list]
        yield ctx.result(
            CHECK_HEDGE,
            severity=Severity.INFO,
            title=_t(ctx, "hp3.title", label=und, n=len(items)),
            body=_sentences(ctx, parts),
            facts={
                "underlying": und,
                "hedges": [h.model_dump(mode="json") for h in hedge_list],
                "lots": [
                    {
                        "instrument_key": inst.key,
                        "acquired": exchange_date(lot.open_datetime),
                        "quantity": lot.quantity,
                        "plain_first_long_term_date": first_long_term_sale_date(
                            exchange_date(lot.open_datetime)
                        ),
                    }
                    for lot, inst, _ in items
                ],
            },
            instrument_keys=keys,
            assumptions=notes,
            dedupe_key=f"{CHECK_HEDGE}:{ctx.account_id}:{und}",
        )


def _hedge_text(ctx: HousekeepingContext, h: Hedge) -> str:
    start = h.start.isoformat() if h.start else _t(ctx, "hp3.before_history")
    end = h.end.isoformat() if h.end else _t(ctx, "hp3.open")
    return _t(
        ctx,
        "hp3.hedge",
        label=h.instrument_key,
        kind=_t(ctx, f"hp3.kind.{h.kind}"),
        start=start,
        end=end,
    )


# =============================================================================
# Check: qualified-dividend holding period
# =============================================================================


def _suspensions(hedges: Iterable[Hedge], *, include_possible: bool) -> list[Interval]:
    out: list[Interval] = []
    for h in hedges:
        if h.effect == "suspends" or (include_possible and h.effect == "possible"):
            out.append((h.start, h.end))
    return out


@register_check(
    CHECK_QUALIFIED,
    family=CheckFamily.TAX,
    research_ids=("HP-2",),
    tax_profiles=US_TAXABLE,
    params={"lookback_days": 90},
    description={"en": "Qualified-dividend holding period", "zh": "合格股息持有期"},
)
def check_qualified_dividend(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    """HP-2. Param ``lookback_days`` (default 90): how far back an ex-date may
    be for sold lots to be reported. Open lots are reported while the ex-date
    is in the last 60 days."""
    lookback = int(ctx.param(CHECK_QUALIFIED, "lookback_days"))
    dividends = [
        d
        for d in ctx.dividend_events()
        if not d.estimated
        and d.ex_date <= ctx.as_of
        and d.ex_date >= ctx.as_of - timedelta(days=max(lookback, QD_DAYS_BEFORE))
    ]
    held_symbols = {
        p.instrument.market_symbol
        for p in ctx.snapshot.positions
        if p.instrument.asset_class in _STOCKLIKE and p.quantity > QTY_EPS
    }
    if not ctx.dividend_events() and held_symbols:
        yield ctx.not_evaluated(
            CHECK_QUALIFIED, NotEvaluatedReason.MISSING_DATA, _t(ctx, "ne.no_dividends")
        )
        return
    unknown: set[str] = set()
    if not ctx.trades and any(d.ex_date >= ctx.as_of - timedelta(days=lookback) for d in dividends):
        yield ctx.not_evaluated(
            CHECK_QUALIFIED, NotEvaluatedReason.MISSING_DATA, _t(ctx, "ne.no_trades_dividend")
        )
    for div in dividends:
        if div.ex_date >= ctx.as_of - timedelta(days=lookback) and ctx.trades:
            yield from _qualified_closed(ctx, div, unknown)
        if div.ex_date >= ctx.as_of - timedelta(days=QD_DAYS_BEFORE):
            yield from _qualified_open(ctx, div)
    if unknown:
        keys = sorted(unknown)
        yield ctx.not_evaluated(
            CHECK_QUALIFIED,
            NotEvaluatedReason.MISSING_DATA,
            _t(ctx, "ne.dividend_unknown_lot", keys=", ".join(keys)),
            instrument_keys=keys,
        )


def _amount_text(ctx: HousekeepingContext, per_share: float | None, units: float, cur: str) -> str:
    if per_share is None:
        return ""
    return _t(ctx, "hp2.amount", amount=_money(per_share * units, cur))


def _qualified_closed(
    ctx: HousekeepingContext, div: DividendEvent, unknown: set[str]
) -> Iterator[CheckOutput]:
    ledger = _ledger(ctx)
    hist = ctx.history_start()
    hedges = _hedges_on(ctx, div.symbol)
    strict = _suspensions(hedges, include_possible=False)
    for close in ledger.closes:
        inst = close.instrument
        if (
            not close.closes_long
            or inst.asset_class not in _STOCKLIKE
            or inst.market_symbol != div.symbol
            or close.trade_date < div.ex_date
            or ctx.profile_for(close.account_id) != "us_taxable"
        ):
            continue
        rows = []
        for p in close.pieces:
            acquired = p.open.trade_date
            if acquired is None:
                if hist is None or hist > div.ex_date:
                    unknown.add(inst.key)
                    continue
                # Bought before the history starts: count from the day before it,
                # which gives a lower bound on the days held.
                bound = hist - timedelta(days=1)
                held = qualified_dividend_held_days(bound, close.trade_date, div.ex_date, strict)
                if held <= QD_REQUIRED_DAYS - 1:
                    unknown.add(inst.key)
                continue
            if acquired >= div.ex_date:
                continue  # bought on or after the ex-date: no dividend on these shares
            held = qualified_dividend_held_days(acquired, close.trade_date, div.ex_date, strict)
            if held < QD_REQUIRED_DAYS:
                rows.append((p, acquired, held))
        if not rows:
            continue
        units = sum(p.units for p, _, _ in rows)
        cur = close.trade.currency
        held_min = min(h for _, _, h in rows)
        notes = _base_assumptions(ctx, uses_history=True)
        notes.append(_t(ctx, "a.common_stock"))
        if close.source == "fifo":
            notes.append(_t(ctx, "a.fifo"))
        if hedges:
            notes.append(_t(ctx, "a.whole_holding"))
        yield ctx.result(
            CHECK_QUALIFIED,
            severity=Severity.INFO,
            title=_t(ctx, "hp2.closed_title", label=_label(inst), ex=div.ex_date.isoformat()),
            body=_t(
                ctx,
                "hp2.closed_body",
                what=_what(ctx, inst, units),
                held=held_min,
                ex=div.ex_date.isoformat(),
                sold=close.trade_date.isoformat(),
                amount=_amount_text(ctx, div.amount_per_share, units, cur),
            ),
            facts={
                "kind": "sold",
                "instrument_key": inst.key,
                "ex_date": div.ex_date,
                "window_start": div.ex_date - timedelta(days=QD_DAYS_BEFORE),
                "window_end": div.ex_date + timedelta(days=QD_DAYS_BEFORE),
                "sale_trade_id": close.trade.trade_id,
                "sale_date": close.trade_date,
                "composition_source": close.source,
                "quantity": units,
                "held_days": held_min,
                "required_days": QD_REQUIRED_DAYS,
                "dividend_per_share": div.amount_per_share,
                "dividend_amount": None
                if div.amount_per_share is None
                else round(div.amount_per_share * units, 2),
                "dividend_source": div.source,
                "lots": [{"acquired": a, "quantity": p.units, "held_days": h} for p, a, h in rows],
            },
            instrument_keys=[inst.key],
            account_id=close.account_id,
            assumptions=notes,
            dedupe_key=f"{CHECK_QUALIFIED}:sold:{close.account_id}:{inst.key}:"
            f"{div.ex_date.isoformat()}:{close.trade.trade_id}",
        )


def _qualified_open(ctx: HousekeepingContext, div: DividendEvent) -> Iterator[CheckOutput]:
    hedges = _hedges_on(ctx, div.symbol)
    strict = _suspensions(hedges, include_possible=False)
    loose = _suspensions(hedges, include_possible=True)
    window_end = div.ex_date + timedelta(days=QD_DAYS_BEFORE)
    for lot in ctx.lots:
        pos = ctx.position(lot.instrument_key)
        if pos is None or lot.quantity <= QTY_EPS:
            continue
        inst = pos.instrument
        if inst.asset_class not in _STOCKLIKE or inst.market_symbol != div.symbol:
            continue
        acquired = exchange_date(lot.open_datetime)
        if acquired >= div.ex_date:
            continue
        held = qualified_dividend_held_days(acquired, ctx.as_of, div.ex_date, strict)
        if held >= QD_REQUIRED_DAYS:
            continue
        until = qualified_dividend_hold_until(acquired, div.ex_date, strict)
        alt = qualified_dividend_hold_until(acquired, div.ex_date, loose)
        open_hedges = [h for h in hedges if h.end is None and h.effect != "no_effect"]
        cur = lot.currency
        fields = {
            "label": _label(inst),
            "what": _what(ctx, inst, lot.quantity),
            "acq": acquired.isoformat(),
            "ex": div.ex_date.isoformat(),
            "held": held,
            "amount": _amount_text(ctx, div.amount_per_share, lot.quantity, cur),
        }
        deadline = until
        if until is not None:
            title = _t(ctx, "hp2.open_title", until=until.isoformat(), **fields)
            body = _t(ctx, "hp2.open_body", until=until.isoformat(), **fields)
            if alt != until:
                extra = (
                    _t(ctx, "hp2.possible_date", label=_label(inst), alt=alt.isoformat())
                    if alt is not None
                    else _t(ctx, "hp2.possible_never", label=_label(inst))
                )
                body = _sentences(ctx, [body, extra])
        elif any(h.effect == "suspends" for h in open_hedges):
            title = _t(ctx, "hp2.blocked_title", **fields)
            body = _t(
                ctx,
                "hp2.blocked_body",
                hedges=", ".join(h.instrument_key for h in open_hedges),
                window_end=window_end.isoformat(),
                **fields,
            )
        else:
            title = _t(ctx, "hp2.never_title", **fields)
            body = _t(ctx, "hp2.never_body", window_end=window_end.isoformat(), **fields)
        notes = _base_assumptions(ctx, uses_history=False)
        notes.append(_t(ctx, "a.common_stock"))
        if hedges:
            notes.append(_t(ctx, "a.whole_holding"))
        notes.append(_t(ctx, "a.no_advice"))
        yield ctx.result(
            CHECK_QUALIFIED,
            severity=Severity.INFO,
            title=title,
            body=body,
            facts={
                "kind": "open",
                "instrument_key": inst.key,
                "acquired": acquired,
                "quantity": lot.quantity,
                "ex_date": div.ex_date,
                "window_start": div.ex_date - timedelta(days=QD_DAYS_BEFORE),
                "window_end": window_end,
                "held_days": held,
                "required_days": QD_REQUIRED_DAYS,
                "hold_until": until,
                "hold_until_if_calls_suspend": alt,
                "dividend_per_share": div.amount_per_share,
                "dividend_amount": None
                if div.amount_per_share is None
                else round(div.amount_per_share * lot.quantity, 2),
                "dividend_source": div.source,
                "hedges": [h.model_dump(mode="json") for h in hedges],
            },
            instrument_keys=[inst.key] + [h.instrument_key for h in hedges],
            deadline=deadline,
            assumptions=notes,
            dedupe_key=f"{CHECK_QUALIFIED}:open:{ctx.account_id}:{inst.key}:"
            f"{_lot_key(lot)}:{div.ex_date.isoformat()}",
        )
