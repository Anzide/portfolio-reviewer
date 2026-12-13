"""Corporate-action housekeeping checks.

Rules and test cases: ``data/research/housekeeping-rules.md`` sections 8 and 9.

Checks (research ids in brackets):

* ``corporate.pending`` [CX-1]: a filing on a held name in the last 30 days
  that signals a corporate action: 8-K items 1.01, 2.01, 3.01, 3.03, 5.03
  with the event's own severity (graded by item in
  ``events.sec_edgar.ITEM_SEVERITY``: ``high`` is ``warning``, ``critical``
  stays ``critical``, lower is ``info``, as in the review's filing findings;
  ``facts["event_severity"]`` carries it) or 1.03 bankruptcy (``critical``);
  forms SC TO-T, SC TO-I,
  SC 14D9, SC 13E3, DEFM14A, PREM14A, S-4, 425 (``warning``) and Form 25 /
  25-NSE (``critical``, ``warning`` when the delisted class is not the stock),
  amendments included. Events of type ``corporate_action`` count too.
  Tender offers become ``critical`` within 3 trading days of an election
  deadline when the event carries one (``payload["election_deadline"]``).
* ``corporate.listing`` [CX-2]: a held symbol that is halted without a
  resumption time, or that was in an earlier Nasdaq Trader directory file and
  has been missing for 2 consecutive daily files. ``critical``. Symbols never
  in the directory (OTC, foreign) are not judged.
* ``corporate.split`` [CX-3]: a split with an ex-date since the previous
  snapshot. ``info`` when the quantity moved by the ratio; ``warning`` for a
  reverse split or when the quantity did not follow the ratio (a data problem).
* ``corporate.special_dividend`` [research 8.1]: a cash distribution of at
  least $0.125 per share that looks non-regular (marked special, or at least
  twice the recent median), on an underlying of held options. OCC may adjust
  the options. ``info``.

Option adjustments themselves (CX-4) are ``options.adjusted``.

Not covered, because no input carries them yet: spin-offs, rights offerings
and odd-lot tenders (IBKR Flex reports them only after processing, in the
Corporate Actions section the adapter does not read), and broker election
deadlines unless an event supplies one.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, timedelta

from ...events.models import Event, EventSeverity, EventType
from ...findings.models import Severity
from ...i18n import Text, join_sentences
from ...marketdata.base import CorporateActionKind
from ...models import Side
from .base import (
    CheckFamily,
    CheckOutput,
    HousekeepingContext,
    NotEvaluatedReason,
    finite_or_none,
    fmt_qty,
    register_check,
)
from .runner import calendar, extras_of, is_linear, price, stock_quantity

CHECK_PENDING = "corporate.pending"
CHECK_LISTING = "corporate.listing"
CHECK_SPLIT = "corporate.split"
CHECK_SPECIAL = "corporate.special_dividend"

WATCH_ITEMS = frozenset({"1.01", "2.01", "3.01", "3.03", "5.03"})
CRITICAL_ITEMS = frozenset({"1.03"})
WATCH_FORMS = frozenset(
    {"SC TO-T", "SC TO-I", "SC 14D9", "SC 13E3", "DEFM14A", "PREM14A", "S-4", "425"}
)
DELISTING_FORMS = frozenset({"25", "25-NSE"})
TENDER_FORMS = frozenset({"SC TO-T", "SC TO-I", "SC 14D9"})
OCC_SPECIAL_DIVIDEND_MIN = 0.125  # USD per share (OCC By-Laws, research 8.1)
_EPS = 1e-9


def canonical_form(form: str) -> str:
    """Upper case, "SCHEDULE " spelled "SC ", without the "/A" suffix."""
    f = form.strip().upper()
    if f.startswith("SCHEDULE "):
        f = "SC " + f[len("SCHEDULE ") :]
    if f.endswith("/A"):
        f = f[:-2]
    return f


def _event_form(ev: Event) -> str | None:
    form = ev.payload.get("form")
    if isinstance(form, str) and form:
        return form
    if ev.subtype:
        return ev.subtype.split(":", 1)[0]
    return None


def _event_items(ev: Event) -> list[str]:
    items = ev.payload.get("items")
    if isinstance(items, list):
        return [str(i) for i in items]
    return []


def held_symbols(ctx: HousekeepingContext) -> set[str]:
    """Market symbols of every position (options count for their underlying)."""
    return {p.instrument.market_symbol for p in ctx.snapshot.positions if abs(p.quantity) > _EPS}


def _hash(parts: list[str]) -> str:
    return hashlib.sha1("|".join(sorted(parts)).encode()).hexdigest()[:12]


# -- CX-1 pending corporate action ------------------------------------------------


@register_check(
    CHECK_PENDING,
    family=CheckFamily.CORPORATE_ACTIONS,
    research_ids=("CX-1",),
    params={"lookback_days": 30, "deadline_trading_days": 3},
    description={"en": "Corporate action pending on a holding", "zh": "持仓的待处理公司行动"},
)
def check_pending(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    if not ctx.events:
        yield ctx.not_evaluated(
            CHECK_PENDING, NotEvaluatedReason.MISSING_DATA, ctx.tr(MESSAGES["ne.no_events"])
        )
        return
    lookback = int(ctx.param(CHECK_PENDING, "lookback_days"))
    deadline_days = int(ctx.param(CHECK_PENDING, "deadline_trading_days"))
    start = ctx.as_of - timedelta(days=lookback)
    held = held_symbols(ctx)
    cal = calendar(ctx)
    for ev in sorted(ctx.events, key=lambda e: (e.date, e.dedupe_key)):
        if not start <= ev.date <= ctx.as_of:
            continue
        symbols = sorted(
            {s.upper() for s in ev.symbols} | ({ev.symbol.upper()} if ev.symbol else set())
        )
        symbols = [s for s in symbols if s in held]
        if not symbols:
            continue
        raw_form = _event_form(ev)
        form = canonical_form(raw_form) if raw_form else None
        items = _event_items(ev)
        hit_items = sorted(i for i in items if i in WATCH_ITEMS | CRITICAL_ITEMS)
        severity: Severity | None = None
        reason: str
        if form in DELISTING_FORMS:
            other_class = ev.payload.get("security_class_kind") == "other"
            severity = Severity.WARNING if other_class else Severity.CRITICAL
            reason = "delisting_other" if other_class else "delisting"
        elif any(i in CRITICAL_ITEMS for i in hit_items):
            severity = Severity.CRITICAL
            reason = "bankruptcy"
        elif form in TENDER_FORMS:
            severity = Severity.WARNING
            reason = "tender"
        elif form in WATCH_FORMS:
            severity = Severity.WARNING
            reason = "merger"
        elif hit_items:
            # The SEC source grades every 8-K item (events.sec_edgar.ITEM_SEVERITY,
            # a 5.03 bylaws change is low, a 3.01 listing notice high); the
            # finding made from this event uses the same grade.
            severity = _item_severity(ev.severity)
            reason = "items"
        elif ev.type is EventType.CORPORATE_ACTION:
            severity = Severity.WARNING
            reason = "generic"
        if severity is None:
            continue
        deadline = _election_deadline(ev)
        if reason == "tender" and deadline is not None and deadline >= ctx.as_of:
            if cal.trading_days_until(ctx.as_of, deadline) <= deadline_days:
                severity = Severity.CRITICAL
        parts = [
            ctx.tr(
                MESSAGES["cx1.body"],
                title=ev.title,
                form=raw_form or ev.type.value,
                date=ev.date.isoformat(),
            )
        ]
        if hit_items:
            parts.append(ctx.tr(MESSAGES["cx1.items"], items=", ".join(hit_items)))
        if reason == "items":
            parts.extend(ctx.tr(MESSAGES[f"cx1.item.{i}"]) for i in hit_items)
        else:
            parts.append(ctx.tr(MESSAGES[f"cx1.why.{reason}"]))
        if deadline is not None:
            parts.append(ctx.tr(MESSAGES["cx1.deadline"], deadline=deadline.isoformat()))
        yield ctx.result(
            CHECK_PENDING,
            severity=severity,
            title=ctx.tr(
                MESSAGES["cx1.title"],
                symbols=", ".join(symbols),
                form=raw_form or ev.type.value,
                date=ev.date.isoformat(),
            ),
            body=join_sentences(parts, ctx.language),
            facts={
                "event_id": ev.id,
                "event_type": ev.type,
                "form": raw_form,
                "items": hit_items,
                "filed": ev.date,
                "url": ev.url,
                "reason": reason,
                "event_severity": ev.severity,
                "election_deadline": deadline,
            },
            instrument_keys=symbols,
            deadline=deadline,
            dedupe_key=f"{CHECK_PENDING}:{ctx.account_id}:{ev.dedupe_key}",
        )


def _item_severity(event_severity: EventSeverity) -> Severity:
    """Result severity of an 8-K graded by its items, the same mapping the
    review's filing findings use: high is a warning, critical critical, the
    rest info."""
    if event_severity is EventSeverity.CRITICAL:
        return Severity.CRITICAL
    if event_severity is EventSeverity.HIGH:
        return Severity.WARNING
    return Severity.INFO


def _election_deadline(ev: Event) -> date | None:
    value = ev.payload.get("election_deadline")
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value[:10])
        except ValueError:
            return None
    return None


# -- CX-2 listing and halts -------------------------------------------------------


@register_check(
    CHECK_LISTING,
    family=CheckFamily.CORPORATE_ACTIONS,
    research_ids=("CX-2",),
    params={"min_missing_days": 2},
    description={"en": "Symbol no longer listed or halted", "zh": "标的已退市或停牌"},
)
def check_listing(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    listing = extras_of(ctx).listing
    if listing is None:
        yield ctx.not_evaluated(
            CHECK_LISTING, NotEvaluatedReason.MISSING_DATA, ctx.tr(MESSAGES["ne.no_listing"])
        )
        return
    min_days = int(ctx.param(CHECK_LISTING, "min_missing_days"))
    held = held_symbols(ctx)
    halted: set[str] = set()
    for h in sorted(listing.halts, key=lambda h: (h.symbol, h.halt_date)):
        sym = h.symbol.upper()
        if sym not in held or h.resumed or sym in halted:
            continue
        halted.add(sym)
        code = h.reason_code or "?"
        yield ctx.result(
            CHECK_LISTING,
            severity=Severity.CRITICAL,
            title=ctx.tr(MESSAGES["cx2.halt.title"], sym=sym, date=h.halt_date.isoformat()),
            body=ctx.tr(
                MESSAGES["cx2.halt.body"], sym=sym, date=h.halt_date.isoformat(), code=code
            ),
            facts={"symbol": sym, "halt_date": h.halt_date, "reason_code": h.reason_code},
            instrument_keys=[sym],
            dedupe_key=f"{CHECK_LISTING}:halt:{ctx.account_id}:{sym}:{h.halt_date.isoformat()}",
        )
    previously = {s.upper() for s in listing.previously_listed}
    missing = {s.upper(): n for s, n in listing.missing_days.items()}
    for sym in sorted(held & previously):
        days = missing.get(sym, 0)
        if days < min_days:
            continue
        yield ctx.result(
            CHECK_LISTING,
            severity=Severity.CRITICAL,
            title=ctx.tr(MESSAGES["cx2.missing.title"], sym=sym),
            body=ctx.tr(
                MESSAGES["cx2.missing.body"],
                sym=sym,
                n=days,
                date=listing.directory_date.isoformat(),
            ),
            facts={
                "symbol": sym,
                "missing_days": days,
                "min_missing_days": min_days,
                "directory_date": listing.directory_date,
            },
            instrument_keys=[sym],
            dedupe_key=f"{CHECK_LISTING}:missing:{ctx.account_id}:{sym}",
        )


# -- CX-3 splits ------------------------------------------------------------------


@dataclass(frozen=True)
class SplitEvent:
    symbol: str
    ex_date: date
    ratio: float  # new shares per old share; 10.0 = 10-for-1, 0.1 = 1-for-10
    source: str


def _event_ratio(ev: Event) -> float | None:
    p = ev.payload
    for key in ("ratio", "split_ratio"):
        value = p.get(key)
        if isinstance(value, int | float) and not isinstance(value, bool):
            return finite_or_none(float(value))
    num, den = p.get("numerator"), p.get("denominator")
    if isinstance(num, int | float) and isinstance(den, int | float) and den:
        return finite_or_none(float(num) / float(den))
    return None


def split_events(ctx: HousekeepingContext) -> list[SplitEvent]:
    """Splits from provider corporate actions and split events, one per
    (symbol, ex-date); a provider record wins over an event."""
    found: dict[tuple[str, date], SplitEvent] = {}
    for ca in ctx.corporate_actions:
        if ca.kind is not CorporateActionKind.SPLIT or not ca.ratio or ca.ratio <= 0:
            continue
        key = (ca.symbol.upper(), ca.ex_date)
        found[key] = SplitEvent(key[0], ca.ex_date, float(ca.ratio), "corporate_action")
    for ev in ctx.events:
        if ev.type is not EventType.SPLIT:
            continue
        ratio = _event_ratio(ev)
        if ratio is None or ratio <= 0:
            continue
        for sym in ev.symbols or ([ev.symbol] if ev.symbol else []):
            key = (sym.upper(), ev.date)
            found.setdefault(key, SplitEvent(key[0], ev.date, ratio, f"event:{ev.source}"))
    return sorted(found.values(), key=lambda s: (s.ex_date, s.symbol))


def ratio_text(ratio: float) -> str:
    """10.0 -> '10-for-1', 0.1 -> '1-for-10', 1.5 -> '3-for-2'."""
    for den in range(1, 101):
        num = ratio * den
        if abs(num - round(num)) < 1e-6:
            return f"{round(num)}-for-{den}"
    return f"{ratio:g}-for-1"


@register_check(
    CHECK_SPLIT,
    family=CheckFamily.CORPORATE_ACTIONS,
    research_ids=("CX-3",),
    params={"lookback_days": 30},
    description={"en": "Splits: check lots and options", "zh": "拆股：核对批次和期权"},
)
def check_split(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    splits = split_events(ctx)
    if not splits:
        return
    prev = extras_of(ctx).previous_snapshot
    held_now = {p.instrument.market_symbol for p in ctx.snapshot.positions}
    if prev is None:
        start = ctx.as_of - timedelta(days=int(ctx.param(CHECK_SPLIT, "lookback_days")))
        recent = sorted(
            {s.symbol for s in splits if start < s.ex_date <= ctx.as_of and s.symbol in held_now}
        )
        if recent:
            yield ctx.not_evaluated(
                CHECK_SPLIT,
                NotEvaluatedReason.MISSING_DATA,
                ctx.tr(MESSAGES["ne.no_previous"], symbols=", ".join(recent)),
                instrument_keys=recent,
            )
        return
    held_before = {p.instrument.market_symbol for p in prev.positions}
    for s in splits:
        if not prev.as_of < s.ex_date <= ctx.as_of:
            continue
        if s.symbol not in held_now | held_before:
            continue
        before = sum(
            p.quantity
            for p in prev.positions
            if is_linear(p) and p.instrument.symbol.upper() == s.symbol
        )
        after = stock_quantity(ctx, s.symbol)
        pre, post = _trades_between(ctx, s, prev.as_of)
        expected = (before + pre) * s.ratio + post
        tol = 1e-6 * max(1.0, abs(expected))
        consistent = abs(after - expected) <= tol
        cashed_out = False
        if not consistent and s.ratio < 1 and expected > 0:
            # Reverse splits usually pay cash for the fractional share.
            floor = float(int(expected + 1e-9))
            cashed_out = abs(after - floor) <= tol
            consistent = cashed_out
        reverse = s.ratio < 1
        options = sorted(
            p.key
            for p in ctx.snapshot.positions
            if p.instrument.is_option and p.instrument.market_symbol == s.symbol
        )
        severity = Severity.WARNING if (reverse or not consistent) else Severity.INFO
        parts = [
            ctx.tr(
                MESSAGES["cx3.body"],
                sym=s.symbol,
                ratio=ratio_text(s.ratio),
                date=s.ex_date.isoformat(),
                before=fmt_qty(before),
                after=fmt_qty(after),
            )
        ]
        if consistent:
            parts.append(ctx.tr(MESSAGES["cx3.ok"]))
            if cashed_out:
                parts.append(ctx.tr(MESSAGES["cx3.cashed_out"]))
        else:
            parts.append(ctx.tr(MESSAGES["cx3.mismatch"], expected=fmt_qty(expected)))
        if reverse:
            parts.append(ctx.tr(MESSAGES["cx3.reverse"]))
        if options:
            parts.append(ctx.tr(MESSAGES["cx3.options"], keys=", ".join(options)))
        notes = [ctx.tr(MESSAGES["cx3.a.trades"])] if (pre or post) else []
        yield ctx.result(
            CHECK_SPLIT,
            severity=severity,
            title=ctx.tr(
                MESSAGES["cx3.title.ok" if consistent else "cx3.title.mismatch"],
                sym=s.symbol,
                ratio=ratio_text(s.ratio),
            ),
            body=join_sentences(parts, ctx.language),
            facts={
                "symbol": s.symbol,
                "ex_date": s.ex_date,
                "ratio": s.ratio,
                "source": s.source,
                "previous_snapshot_date": prev.as_of,
                "quantity_before": before,
                "quantity_after": after,
                "net_traded_before_ex": pre,
                "net_traded_from_ex": post,
                "expected_quantity": round(expected, 6),
                "consistent": consistent,
                "fraction_cashed_out": cashed_out,
                "reverse_split": reverse,
                "options": options,
            },
            instrument_keys=[s.symbol, *options],
            assumptions=notes,
            dedupe_key=f"{CHECK_SPLIT}:{ctx.account_id}:{s.symbol}:{s.ex_date.isoformat()}",
        )


def _trades_between(ctx: HousekeepingContext, s: SplitEvent, since: date) -> tuple[float, float]:
    """Net shares traded in the account after ``since``: before the ex-date and
    from the ex-date on (each in the share terms of its own date)."""
    pre = post = 0.0
    for t in ctx.trades:
        if t.account_id != ctx.account_id or not since < t.trade_date <= ctx.as_of:
            continue
        inst = t.instrument
        if inst.is_option or inst.symbol.upper() != s.symbol:
            continue
        signed = t.quantity if t.side is Side.BUY else -t.quantity
        if t.trade_date < s.ex_date:
            pre += signed
        else:
            post += signed
    return pre, post


# -- special dividends ------------------------------------------------------------


@register_check(
    CHECK_SPECIAL,
    family=CheckFamily.CORPORATE_ACTIONS,
    research_ids=(),  # research section 8.1 table, no check id
    # ratio_to_median: an amount at least this multiple of the recent median counts
    # as non-regular. It sits well above the events module's "raise" level (1.25),
    # because OCC never adjusts regular dividends, however large (research 8.1).
    params={"min_amount": OCC_SPECIAL_DIVIDEND_MIN, "ratio_to_median": 2.0, "days_ahead": 30},
    description={
        "en": "Special dividend on an option underlying",
        "zh": "期权标的的特别股息",
    },
)
def check_special_dividend(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    option_unds: dict[str, list[str]] = {}
    for p in ctx.snapshot.positions:
        if p.instrument.is_option and abs(p.quantity) > _EPS:
            option_unds.setdefault(p.instrument.market_symbol, []).append(p.key)
    if not option_unds:
        return
    min_amount = ctx.param(CHECK_SPECIAL, "min_amount")
    ratio_min = ctx.param(CHECK_SPECIAL, "ratio_to_median")
    end = ctx.as_of + timedelta(days=int(ctx.param(CHECK_SPECIAL, "days_ahead")))
    for ev in sorted(ctx.events, key=lambda e: (e.date, e.dedupe_key)):
        if ev.type is not EventType.DISTRIBUTION or not ctx.as_of <= ev.date <= end:
            continue
        amount = ev.payload.get("amount")
        if not isinstance(amount, int | float) or isinstance(amount, bool):
            continue
        special_flag = ev.payload.get("special") is True or "special" in (ev.subtype or "")
        ratio = ev.payload.get("ratio_to_recent_median")
        large = isinstance(ratio, int | float) and ratio >= ratio_min
        if amount < min_amount - _EPS or not (special_flag or large):
            continue
        for sym in sorted(
            {s.upper() for s in ev.symbols} | ({ev.symbol.upper()} if ev.symbol else set())
        ):
            keys = option_unds.get(sym)
            if not keys:
                continue
            why = ctx.tr(MESSAGES["sd.flagged" if special_flag else "sd.large"])
            yield ctx.result(
                CHECK_SPECIAL,
                severity=Severity.INFO,
                title=ctx.tr(MESSAGES["sd.title"], sym=sym, amount=price(float(amount))),
                body=ctx.tr(
                    MESSAGES["sd.body"],
                    sym=sym,
                    amount=price(float(amount)),
                    ex=ev.date.isoformat(),
                    why=why,
                    keys=", ".join(sorted(keys)),
                ),
                facts={
                    "symbol": sym,
                    "ex_date": ev.date,
                    "amount_per_share": float(amount),
                    "flagged_special": special_flag,
                    "ratio_to_recent_median": ratio if isinstance(ratio, int | float) else None,
                    "min_amount": min_amount,
                    "options": sorted(keys),
                },
                instrument_keys=[sym, *sorted(keys)],
                deadline=ev.date,
                dedupe_key=f"{CHECK_SPECIAL}:{ctx.account_id}:{sym}:{ev.date.isoformat()}",
            )


# -- text -------------------------------------------------------------------------

MESSAGES: dict[str, Text] = {
    "ne.no_events": {
        "en": "Not checked: no filings or corporate-action events were supplied for this run.",
        "zh": "未检查：本次复盘没有提供申报文件或公司行动事件。",
    },
    "ne.no_listing": {
        "en": "Not checked: the Nasdaq Trader symbol directory and halts feed were not supplied.",
        "zh": "未检查：没有提供 Nasdaq Trader 的代码目录和停牌信息。",
    },
    "ne.no_previous": {
        "en": "Not checked: {symbols} split recently, but there is no earlier snapshot to "
        "compare the quantities with.",
        "zh": "未检查：{symbols} 近期拆股，但没有更早的持仓快照可以比较数量。",
    },
    "cx1.title": {
        "en": "{symbols}: {form} filed on {date}",
        "zh": "{symbols}：{date} 提交了 {form}",
    },
    "cx1.body": {"en": "{title} ({form}, {date}).", "zh": "{title}（{form}，{date}）。"},
    "cx1.items": {"en": "8-K items: {items}.", "zh": "8-K 事项：{items}。"},
    "cx1.why.delisting": {
        "en": "A Form 25 removes the security from its exchange. Trading may move to OTC with "
        "much less liquidity, and IBKR may restrict the position.",
        "zh": "Form 25 表示该证券将从交易所摘牌。之后可能转到 OTC 交易，流动性大幅下降，"
        "IBKR 也可能限制该持仓。",
    },
    "cx1.why.delisting_other": {
        "en": "The filing removes a class other than the common stock (for example notes or "
        "warrants); check whether it is the class you hold.",
        "zh": "该文件摘牌的不是普通股（例如债券或认股权证）；请确认是否是你持有的类别。",
    },
    "cx1.why.bankruptcy": {
        "en": "The company reported a bankruptcy or receivership. Shares can lose most of "
        "their value and may be delisted.",
        "zh": "公司报告了破产或接管。股票可能大幅贬值，也可能被摘牌。",
    },
    "cx1.why.tender": {
        "en": "Tender offers need an election through your broker before its deadline, which "
        "is earlier than the offer's own.",
        "zh": "要约收购需要在截止日前通过券商做出选择，券商的截止时间早于要约本身的截止时间。",
    },
    "cx1.why.merger": {
        "en": "This usually concerns a merger or acquisition: the position may be converted or "
        "cashed out, and options on it adjusted.",
        "zh": "这通常与合并或收购有关：该持仓可能被转换或以现金收购，相关期权也会被调整。",
    },
    "cx1.item.1.01": {
        "en": "Item 1.01: a material agreement was signed; sometimes this is a merger agreement.",
        "zh": "事项 1.01：公司签订了重大协议，有时是合并协议。",
    },
    "cx1.item.2.01": {
        "en": "Item 2.01: an acquisition or sale of significant assets was completed.",
        "zh": "事项 2.01：公司完成了重大资产的收购或出售。",
    },
    "cx1.item.3.01": {
        "en": "Item 3.01: the exchange sent a delisting notice or the company does not meet a "
        "listing standard.",
        "zh": "事项 3.01：交易所发出了退市通知，或公司不符合某项上市标准。",
    },
    "cx1.item.3.03": {
        "en": "Item 3.03: the rights of shareholders were changed (for example by a reverse "
        "split or new terms of the shares).",
        "zh": "事项 3.03：股东权利发生变更（例如合股或股份条款变化）。",
    },
    "cx1.item.5.03": {
        "en": "Item 5.03: the articles or bylaws were amended or the fiscal year changed; "
        "usually routine, occasionally a name change or reverse split.",
        "zh": "事项 5.03：公司修订了公司章程或细则，或更改了财年；通常是例行事务，"
        "偶尔涉及更名或合股。",
    },
    "cx1.why.generic": {
        "en": "Check whether it needs an election or changes the position.",
        "zh": "请确认它是否需要你做出选择，或会改变该持仓。",
    },
    "cx1.deadline": {
        "en": "Election deadline on file: {deadline}.",
        "zh": "已知的选择截止日：{deadline}。",
    },
    "cx2.halt.title": {
        "en": "Trading in {sym} is halted (since {date})",
        "zh": "{sym} 已停牌（自 {date} 起）",
    },
    "cx2.halt.body": {
        "en": "Trading in {sym} has been halted since {date} (reason code {code}) and has not "
        "resumed. You cannot trade it until it resumes, and IBKR may restrict the position.",
        "zh": "{sym} 自 {date} 起停牌（原因代码 {code}），尚未恢复交易。恢复之前无法交易，"
        "IBKR 也可能限制该持仓。",
    },
    "cx2.missing.title": {
        "en": "{sym} is no longer in the US listings directory",
        "zh": "{sym} 已不在美国上市证券目录中",
    },
    "cx2.missing.body": {
        "en": "{sym} has been missing from the Nasdaq Trader symbol directory for {n} "
        "consecutive daily files (latest {date}). It may have been delisted or renamed; "
        "check the broker's notices.",
        "zh": "{sym} 已连续 {n} 个交易日的 Nasdaq Trader 代码目录文件中缺失（最新为 {date}）。"
        "它可能已退市或更名；请查看券商的通知。",
    },
    "cx3.title.ok": {"en": "{sym} split {ratio}", "zh": "{sym} 按 {ratio} 拆股"},
    "cx3.title.mismatch": {
        "en": "{sym} split {ratio}, but the position does not reflect it",
        "zh": "{sym} 按 {ratio} 拆股，但持仓数量没有相应变化",
    },
    "cx3.body": {
        "en": "{sym} split {ratio} with ex-date {date}. The position went from {before} to "
        "{after} shares.",
        "zh": "{sym} 按 {ratio} 拆股，除权日 {date}。持仓从 {before} 股变为 {after} 股。",
    },
    "cx3.ok": {
        "en": "That matches the ratio. Check that the lots and cost basis per share were "
        "adjusted too.",
        "zh": "这与拆股比例一致。请确认批次和每股成本也已相应调整。",
    },
    "cx3.cashed_out": {
        "en": "The fractional share appears to have been paid out in cash.",
        "zh": "不足一股的部分似乎已以现金支付。",
    },
    "cx3.mismatch": {
        "en": "At the split ratio it should be {expected} shares. The split may not be in the "
        "broker data yet; check the quantities, lots and cost basis.",
        "zh": "按拆股比例应为 {expected} 股。券商数据可能尚未反映拆股；请核对数量、批次和成本。",
    },
    "cx3.reverse": {
        "en": "Reverse splits often come before a delisting or a cash-out of small holdings.",
        "zh": "合股（反向拆股）之后常常伴随退市或零碎持股被现金收购。",
    },
    "cx3.options": {
        "en": "Options on it ({keys}) are adjusted contracts now; their deliverable differs "
        "from 100 shares.",
        "zh": "相关期权（{keys}）现在是调整后的合约，交割数量不再是 100 股。",
    },
    "cx3.a.trades": {
        "en": "Trades between the two snapshots are included at their own dates' share counts.",
        "zh": "两次快照之间的交易按各自交易日的股数计入。",
    },
    "sd.title": {
        "en": "{sym} pays a possibly special dividend of {amount}",
        "zh": "{sym} 将派发可能属于特别股息的 {amount}",
    },
    "sd.body": {
        "en": "{sym} goes ex on {ex} with {amount} per share, {why}. OCC adjusts options for "
        "non-regular cash dividends of $0.125 per share or more, so your options ({keys}) may "
        "become adjusted contracts; a large dividend also raises the risk of early assignment "
        "on short calls.",
        "zh": "{sym} 于 {ex} 除息，每股 {amount}，{why}。OCC 会对每股 0.125 美元及以上的非常规"
        "现金股息调整期权，所以你的期权（{keys}）可能变成调整后的合约；大额股息也会提高空头"
        "看涨期权被提前指派的风险。",
    },
    "sd.flagged": {"en": "marked as special", "zh": "被标为特别股息"},
    "sd.large": {
        "en": "well above its recent dividends",
        "zh": "明显高于近期的股息",
    },
}
