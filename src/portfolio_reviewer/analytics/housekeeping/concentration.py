"""Concentration and sizing housekeeping checks.

Rules and test cases: ``data/research/housekeeping-rules.md`` sections 7 and 9.

Exposure per name (market symbol, options merged into their underlying):
stock, ETF, fund and other directly held positions at market value in base
currency, plus each option's delta-adjusted exposure. The option exposure comes
from ``HousekeepingExtras.position_exposures`` (the exposure report) when given,
otherwise from the option's own mark: implied volatility, then the
Black-Scholes-Merton delta with zero rate and dividend yield
(``analytics.options``). An option whose delta cannot be computed is left out
and listed as not evaluated. Futures are left out (their market value is not
their exposure). The share of a name is its larger side (long parts or short
parts) over net liquidation; the net figure is reported too.

Checks (research ids in brackets):

* ``concentration.single_name`` [CC-1]: ``info`` above
  ``ReviewConfig.single_name_watch`` (10%), ``warning`` above
  ``ReviewConfig.single_name_warning`` (20%), ``critical`` above 35%. Broad
  index trackers (``HousekeepingExtras.broad_index_symbols``) and cash-like
  funds are exempt.
* ``concentration.cluster`` [CC-2]: groups of holdings that move together, as
  plain data from the risk report (``HousekeepingExtras.clusters``). ``info``
  above 25%, ``warning`` above 40%, on the members' larger sides; the net
  share (the risk section's cluster weight) is reported next to it.
* ``concentration.leftovers`` [CC-3]: tiny positions, fractional shares, option
  positions worth under $5, and small positions untouched for over a year.
  ``info``.
* ``concentration.no_thesis`` [CC-4]: held names without an active thesis.
  ``warning`` above 5% of net liquidation, one ``info`` for the rest. A name
  with an option whose delta cannot be computed has no known share: it gets
  its own ``warning`` saying so (with the options' market value, labelled as
  not being the exposure) unless the part that can be valued is already above
  5%.
* ``concentration.stale_thesis`` [CC-5]: a thesis not reviewed for 180 days or
  past its review-by date. ``info``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date, timedelta

from ...findings.models import Severity
from ...i18n import Text, fmt_pct
from ...models import AssetClass, Position
from ..options import bs_greeks, implied_vol, year_fraction
from .base import (
    CheckFamily,
    CheckOutput,
    CheckResult,
    HousekeepingContext,
    NotEvaluatedReason,
    exchange_date,
    finite_or_none,
    fmt_qty,
    register_check,
)
from .runner import extras_of, is_linear, join, money, spot

CHECK_SINGLE = "concentration.single_name"
CHECK_CLUSTER = "concentration.cluster"
CHECK_LEFTOVERS = "concentration.leftovers"
CHECK_NO_THESIS = "concentration.no_thesis"
CHECK_STALE_THESIS = "concentration.stale_thesis"

_CASH_LIKE_CLASSES = ("treasury_bills", "cash")
_EPS = 1e-9


# -- exposure per name -----------------------------------------------------------


@dataclass
class NameExposure:
    """Exposure of one market symbol in base currency."""

    symbol: str
    direct: float = 0.0  # shares / fund units / other direct holdings, signed
    option_parts: dict[str, float] = field(default_factory=dict)  # option key -> delta exposure

    @property
    def options(self) -> float:
        return sum(self.option_parts.values())

    @property
    def net(self) -> float:
        return self.direct + self.options

    @property
    def long(self) -> float:
        return max(self.direct, 0.0) + sum(v for v in self.option_parts.values() if v > 0)

    @property
    def short(self) -> float:
        return min(self.direct, 0.0) + sum(v for v in self.option_parts.values() if v < 0)

    @property
    def gross_side(self) -> float:
        """The larger of the long and the short side, as a positive number."""
        return max(self.long, -self.short)


@dataclass
class ExposureBook:
    names: dict[str, NameExposure]
    unpriced_options: list[str]  # option keys whose delta could not be computed
    futures: list[str]  # future keys left out


def option_delta_exposure(ctx: HousekeepingContext, p: Position) -> float | None:
    """Delta-adjusted exposure of an option position in base currency: the
    supplied figure when there is one, else from the option's own mark."""
    supplied = extras_of(ctx).position_exposures
    if supplied is not None:
        value = finite_or_none(supplied.get(p.key))
        if value is not None:
            return value
    inst = p.instrument
    if inst.expiry is None or inst.strike is None or inst.right is None or inst.strike <= 0:
        return None
    if inst.expiry < ctx.as_of:
        return None
    s = spot(ctx, inst.market_symbol)
    if s is None or p.mark_price <= 0:
        return None
    t = year_fraction(ctx.as_of, inst.expiry)
    vol = implied_vol(inst.right, p.mark_price, s.value, inst.strike, t)
    if vol is None:
        return None
    delta = bs_greeks(inst.right, s.value, inst.strike, t, vol).delta
    return finite_or_none(
        p.quantity * (inst.multiplier or 100.0) * delta * s.value * p.fx_rate_to_base
    )


def exposure_book(ctx: HousekeepingContext) -> ExposureBook:
    """Exposure per market symbol (memoized per context)."""
    return ctx.memo("concentration.book", lambda: _build_book(ctx))


def _build_book(ctx: HousekeepingContext) -> ExposureBook:
    names: dict[str, NameExposure] = {}
    unpriced: list[str] = []
    futures: list[str] = []
    for p in ctx.snapshot.positions:
        inst = p.instrument
        if abs(p.quantity) < _EPS or inst.asset_class is AssetClass.CASH:
            continue
        if inst.asset_class is AssetClass.FUTURE:
            futures.append(p.key)
            continue
        sym = inst.market_symbol
        entry = names.setdefault(sym, NameExposure(sym))
        if inst.is_option:
            value = option_delta_exposure(ctx, p)
            if value is None:
                unpriced.append(p.key)
            else:
                entry.option_parts[p.key] = value
        else:
            entry.direct += p.market_value_base
    return ExposureBook(names, unpriced, futures)


def is_cash_like(ctx: HousekeepingContext, symbol: str) -> bool:
    sym = symbol.upper()
    if sym in {s.upper() for s in extras_of(ctx).cash_like_symbols}:
        return True
    info = ctx.security_info.get(sym)
    return info is not None and info.asset_class in _CASH_LIKE_CLASSES


def is_broad_index(ctx: HousekeepingContext, symbol: str) -> bool:
    return symbol.upper() in {s.upper() for s in extras_of(ctx).broad_index_symbols}


def _hash(parts: list[str]) -> str:
    return hashlib.sha1("|".join(sorted(parts)).encode()).hexdigest()[:12]


def _nlv_not_positive(ctx: HousekeepingContext, check_id: str) -> CheckOutput:
    return ctx.not_evaluated(
        check_id, NotEvaluatedReason.NOT_APPLICABLE, ctx.tr(MESSAGES["ne.nlv"])
    )


# -- CC-1 single name -----------------------------------------------------------


@register_check(
    CHECK_SINGLE,
    family=CheckFamily.CONCENTRATION,
    research_ids=("CC-1",),
    params={"critical_above": 0.35},
    description={"en": "Single-name concentration", "zh": "单一标的集中度"},
)
def check_single_name(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    nlv = ctx.snapshot.net_liquidation
    if nlv <= 0:
        yield _nlv_not_positive(ctx, CHECK_SINGLE)
        return
    book = exposure_book(ctx)
    info = ctx.review.single_name_watch
    warn = ctx.review.single_name_warning
    crit = ctx.param(CHECK_SINGLE, "critical_above")
    base = ctx.snapshot.base_currency
    for sym, e in sorted(book.names.items()):
        if is_broad_index(ctx, sym) or is_cash_like(ctx, sym):
            continue
        share = e.gross_side / nlv
        if share > crit + _EPS:
            severity = Severity.CRITICAL
        elif share > warn + _EPS:
            severity = Severity.WARNING
        elif share > info + _EPS:
            severity = Severity.INFO
        else:
            continue
        # The split into direct holding and option delta is only worth saying
        # when both are present; with one source it would repeat the share.
        has_direct = abs(e.direct) > _EPS
        if has_direct and e.option_parts:
            parts = [
                ctx.tr(MESSAGES["cc1.part.direct"], pct=_signed_pct(e.direct / nlv)),
                ctx.tr(MESSAGES["cc1.part.options"], pct=_signed_pct(e.options / nlv)),
            ]
            body_key = "cc1.body"
        elif e.option_parts:
            parts, body_key = [], "cc1.body.options_only"
        else:
            parts, body_key = [], "cc1.body.plain"
        body = ctx.tr(
            MESSAGES[body_key],
            sym=sym,
            pct=fmt_pct(share),
            parts=join(ctx, parts),
            value=money(e.gross_side, base),
        )
        if abs(e.net - e.gross_side) > 0.005 * nlv:
            body += " " + ctx.tr(MESSAGES["cc1.net"], net=_signed_pct(e.net / nlv))
        notes = []
        if any(k in book.unpriced_options for k in _option_keys_for(ctx, sym)):
            notes.append(ctx.tr(MESSAGES["cc1.a.unpriced"]))
        yield ctx.result(
            CHECK_SINGLE,
            severity=severity,
            title=ctx.tr(MESSAGES["cc1.title"], sym=sym, pct=fmt_pct(share)),
            body=body,
            facts={
                "symbol": sym,
                "share": round(share, 6),
                "exposure": round(e.gross_side, 2),
                "direct_share": round(e.direct / nlv, 6),
                "options_delta_share": round(e.options / nlv, 6),
                "net_share": round(e.net / nlv, 6),
                "net_liquidation": nlv,
                "option_parts": {k: round(v, 2) for k, v in e.option_parts.items()},
                "bands": {"info_above": info, "warning_above": warn, "critical_above": crit},
            },
            instrument_keys=[sym, *e.option_parts],
            assumptions=notes,
            dedupe_key=f"{CHECK_SINGLE}:{ctx.account_id}:{sym}",
        )
    if book.unpriced_options:
        yield ctx.not_evaluated(
            CHECK_SINGLE,
            NotEvaluatedReason.MISSING_DATA,
            ctx.tr(MESSAGES["ne.unpriced"], keys=", ".join(book.unpriced_options)),
            instrument_keys=book.unpriced_options,
        )
    if book.futures:
        yield ctx.not_evaluated(
            CHECK_SINGLE,
            NotEvaluatedReason.NOT_APPLICABLE,
            ctx.tr(MESSAGES["ne.futures"], keys=", ".join(book.futures)),
            instrument_keys=book.futures,
        )


def _option_keys_for(ctx: HousekeepingContext, sym: str) -> list[str]:
    return [
        p.key
        for p in ctx.snapshot.positions
        if p.instrument.is_option and p.instrument.market_symbol == sym
    ]


def _signed_pct(value: float) -> str:
    text = fmt_pct(value)
    return text if text.startswith("-") else "+" + text


# -- CC-2 clusters --------------------------------------------------------------


@register_check(
    CHECK_CLUSTER,
    family=CheckFamily.CONCENTRATION,
    research_ids=("CC-2",),
    params={"info_above": 0.25, "warning_above": 0.40},
    description={"en": "Cluster concentration", "zh": "相关持仓群的集中度"},
)
def check_cluster(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    clusters = extras_of(ctx).clusters
    if clusters is None:
        yield ctx.not_evaluated(
            CHECK_CLUSTER, NotEvaluatedReason.MISSING_DATA, ctx.tr(MESSAGES["ne.clusters"])
        )
        return
    nlv = ctx.snapshot.net_liquidation
    if nlv <= 0:
        yield _nlv_not_positive(ctx, CHECK_CLUSTER)
        return
    info = ctx.param(CHECK_CLUSTER, "info_above")
    warn = ctx.param(CHECK_CLUSTER, "warning_above")
    book = exposure_book(ctx)
    for cl in clusters:
        members = sorted(
            {m.upper() for m in cl.members if m.upper() in book.names and not is_cash_like(ctx, m)}
        )
        if len(members) < 2:
            continue
        shares = {m: book.names[m].gross_side / nlv for m in members}
        total = sum(shares.values())
        if total > warn + _EPS:
            severity = Severity.WARNING
        elif total > info + _EPS:
            severity = Severity.INFO
        else:
            continue
        net_shares = {m: book.names[m].net / nlv for m in members}
        net_total = sum(net_shares.values())
        member_text = join(ctx, [f"{m} {fmt_pct(shares[m])}" for m in members])
        body = ctx.tr(MESSAGES["cc2.body"], name=cl.name, members=member_text, pct=fmt_pct(total))
        if abs(net_total - total) > 0.005:
            # The risk section weighs clusters by net exposure; show that figure
            # too so the two findings about one group can be reconciled.
            body += " " + ctx.tr(MESSAGES["cc1.net"], net=_signed_pct(net_total))
        if cl.mean_correlation is not None:
            body += " " + ctx.tr(MESSAGES["cc2.corr"], corr=f"{cl.mean_correlation:.2f}")
        yield ctx.result(
            CHECK_CLUSTER,
            severity=severity,
            title=ctx.tr(
                MESSAGES["cc2.title"], name=cl.name, members=", ".join(members), pct=fmt_pct(total)
            ),
            body=body,
            facts={
                "cluster": cl.name,
                "cluster_source": cl.source,
                "members": members,
                "member_shares": {m: round(v, 6) for m, v in shares.items()},
                "member_net_shares": {m: round(v, 6) for m, v in net_shares.items()},
                "share": round(total, 6),
                "net_share": round(net_total, 6),
                "mean_correlation": cl.mean_correlation,
                "bands": {"info_above": info, "warning_above": warn},
            },
            instrument_keys=members,
            dedupe_key=f"{CHECK_CLUSTER}:{ctx.account_id}:{_hash(members)}",
        )


# -- CC-3 leftovers -------------------------------------------------------------


@register_check(
    CHECK_LEFTOVERS,
    family=CheckFamily.CONCENTRATION,
    research_ids=("CC-3",),
    params={
        "min_value": 100.0,
        "min_share": 0.001,
        "option_min_value": 5.0,
        "stale_share": 0.005,
        "stale_days": 365,
    },
    description={"en": "Tiny leftover positions", "zh": "零碎的剩余持仓"},
)
def check_leftovers(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    nlv = ctx.snapshot.net_liquidation
    if nlv <= 0:
        yield _nlv_not_positive(ctx, CHECK_LEFTOVERS)
        return
    min_value = ctx.param(CHECK_LEFTOVERS, "min_value")
    min_share = ctx.param(CHECK_LEFTOVERS, "min_share")
    option_min = ctx.param(CHECK_LEFTOVERS, "option_min_value")
    stale_share = ctx.param(CHECK_LEFTOVERS, "stale_share")
    stale_days = int(ctx.param(CHECK_LEFTOVERS, "stale_days"))
    small_limit = max(min_value, min_share * nlv)
    stale_cutoff = ctx.as_of - timedelta(days=stale_days)
    # "Untouched for more than ``stale_days``": no lot opened and no trade in this
    # account on or after the cutoff. Trades of other household accounts do not count.
    traded_recently = {
        t.instrument.key
        for t in ctx.trades
        if t.account_id == ctx.account_id and t.trade_date >= stale_cutoff
    }
    newest_lot: dict[str, date] = {}
    for lot in ctx.lots:
        day = exchange_date(lot.open_datetime)
        cur = newest_lot.get(lot.instrument_key)
        if cur is None or day > cur:
            newest_lot[lot.instrument_key] = day
    base = ctx.snapshot.base_currency
    items: list[dict[str, object]] = []
    lines: list[str] = []
    total = 0.0
    fractional = False
    for p in ctx.snapshot.positions:
        inst = p.instrument
        if abs(p.quantity) < _EPS or inst.asset_class is AssetClass.CASH:
            continue
        value = abs(p.market_value_base)
        reasons: list[str] = []
        if inst.is_option:
            if value < option_min - _EPS:
                reasons.append("option_small")
        elif value < small_limit - _EPS:
            reasons.append("small")
        if is_linear(p) and abs(p.quantity - round(p.quantity)) > 1e-6:
            reasons.append("fractional")
            fractional = True
        newest = newest_lot.get(p.key)
        if (
            value / nlv < stale_share
            and newest is not None
            and newest < stale_cutoff
            and p.key not in traded_recently
        ):
            reasons.append("stale")
        if not reasons:
            continue
        label = inst.key if inst.is_option else inst.symbol.upper()
        why = join(ctx, [ctx.tr(MESSAGES[f"cc3.why.{r}"]) for r in reasons])
        lines.append(
            ctx.tr(
                MESSAGES["cc3.line"],
                qty=fmt_qty(p.quantity),
                label=label,
                value=money(p.market_value_base, base),
                why=why,
            )
        )
        items.append(
            {
                "instrument_key": p.key,
                "quantity": p.quantity,
                "value": round(p.market_value_base, 2),
                "reasons": reasons,
            }
        )
        total += p.market_value_base
    if not items:
        return
    body = "\n".join(f"- {line}" for line in lines) + "\n\n" + ctx.tr(MESSAGES["cc3.action"])
    if fractional:
        body += " " + ctx.tr(MESSAGES["cc3.fractional"])
    keys = [str(i["instrument_key"]) for i in items]
    yield ctx.result(
        CHECK_LEFTOVERS,
        severity=Severity.INFO,
        title=ctx.tr(MESSAGES["cc3.title"], n=len(items), total=money(total, base)),
        body=body,
        facts={
            "n_positions": len(items),
            "total_value": round(total, 2),
            "small_limit": round(small_limit, 2),
            "option_min_value": option_min,
            "stale_share": stale_share,
            "stale_days": stale_days,
            "positions": items,
        },
        instrument_keys=keys,
        dedupe_key=f"{CHECK_LEFTOVERS}:{ctx.account_id}:{_hash(keys)}",
    )


# -- CC-4 no thesis -------------------------------------------------------------


@register_check(
    CHECK_NO_THESIS,
    family=CheckFamily.CONCENTRATION,
    research_ids=("CC-4",),
    params={"warning_share": 0.05},
    description={"en": "Positions without a thesis", "zh": "没有记录投资逻辑的持仓"},
)
def check_no_thesis(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    theses = extras_of(ctx).theses
    if theses is None:
        yield ctx.not_evaluated(
            CHECK_NO_THESIS, NotEvaluatedReason.MISSING_DATA, ctx.tr(MESSAGES["ne.theses"])
        )
        return
    nlv = ctx.snapshot.net_liquidation
    if nlv <= 0:
        yield _nlv_not_positive(ctx, CHECK_NO_THESIS)
        return
    warn = ctx.param(CHECK_NO_THESIS, "warning_share")
    covered = {t.symbol.upper() for t in theses if t.active}
    book = exposure_book(ctx)
    unpriced_by_name = _unpriced_by_name(ctx, book)
    base = ctx.snapshot.base_currency
    small: list[tuple[str, float]] = []
    for sym, e in sorted(book.names.items()):
        if sym in covered or is_cash_like(ctx, sym):
            continue
        share = e.gross_side / nlv
        unpriced = unpriced_by_name.get(sym, [])
        if unpriced and share <= warn + _EPS:
            # Part of the exposure is missing, so the share is only a floor and
            # cannot place the name below the warning line: say so instead.
            yield _no_thesis_size_unknown(ctx, sym, share, unpriced, nlv, warn, base)
            continue
        if share <= warn + _EPS:
            small.append((sym, share))
            continue
        notes = [ctx.tr(MESSAGES["cc1.a.unpriced"])] if unpriced else []
        facts: dict[str, object] = {"symbol": sym, "share": round(share, 6), "warning_share": warn}
        if unpriced:
            facts |= {"share_is_lower_bound": True, "unpriced_option_keys": unpriced}
        yield ctx.result(
            CHECK_NO_THESIS,
            severity=Severity.WARNING,
            title=ctx.tr(MESSAGES["cc4.title"], sym=sym, pct=fmt_pct(share)),
            body=ctx.tr(MESSAGES["cc4.body"], sym=sym, pct=fmt_pct(share)),
            facts=facts,
            instrument_keys=[sym, *unpriced],
            assumptions=notes,
            dedupe_key=f"{CHECK_NO_THESIS}:{ctx.account_id}:{sym}",
        )
    if small:
        symbols = [s for s, _ in small]
        total = sum(v for _, v in small)
        yield ctx.result(
            CHECK_NO_THESIS,
            severity=Severity.INFO,
            title=ctx.tr(MESSAGES["cc4.small.title"], n=len(small)),
            body=ctx.tr(
                MESSAGES["cc4.small.body"],
                n=len(small),
                symbols=", ".join(symbols),
                pct=fmt_pct(total),
            ),
            facts={
                "symbols": symbols,
                "shares": {s: round(v, 6) for s, v in small},
                "total_share": round(total, 6),
                "warning_share": warn,
            },
            instrument_keys=symbols,
            dedupe_key=f"{CHECK_NO_THESIS}:{ctx.account_id}:small:{_hash(symbols)}",
        )
    if book.unpriced_options:
        yield ctx.not_evaluated(
            CHECK_NO_THESIS,
            NotEvaluatedReason.MISSING_DATA,
            ctx.tr(MESSAGES["ne.unpriced"], keys=", ".join(book.unpriced_options)),
            instrument_keys=book.unpriced_options,
        )


def _unpriced_by_name(ctx: HousekeepingContext, book: ExposureBook) -> dict[str, list[str]]:
    """Option keys whose delta could not be computed, per market symbol."""
    unpriced = set(book.unpriced_options)
    out: dict[str, list[str]] = {}
    for p in ctx.snapshot.positions:
        if p.key in unpriced:
            out.setdefault(p.instrument.market_symbol, []).append(p.key)
    return out


def _no_thesis_size_unknown(
    ctx: HousekeepingContext,
    sym: str,
    known_share: float,
    unpriced: list[str],
    nlv: float,
    warn: float,
    base: str,
) -> CheckResult:
    """CC-4 for a name whose exposure cannot be measured because some of its
    options have no delta. The options' market value is shown, labelled as not
    being their exposure; the warning level is kept because the size is unknown."""
    keys = set(unpriced)
    option_value = sum(p.market_value_base for p in ctx.snapshot.positions if p.key in keys)
    body = ctx.tr(
        MESSAGES["cc4.unknown.body"],
        sym=sym,
        keys=", ".join(unpriced),
        value=money(option_value, base),
        pct=fmt_pct(abs(option_value) / nlv),
    )
    if known_share > _EPS:
        body += " " + ctx.tr(MESSAGES["cc4.unknown.known"], pct=fmt_pct(known_share))
    return ctx.result(
        CHECK_NO_THESIS,
        severity=Severity.WARNING,
        title=ctx.tr(MESSAGES["cc4.unknown.title"], sym=sym),
        body=body,
        facts={
            "symbol": sym,
            "share": None,
            "known_share": round(known_share, 6),
            "unpriced_option_keys": unpriced,
            "option_market_value": round(option_value, 2),
            "warning_share": warn,
        },
        instrument_keys=[sym, *unpriced],
        dedupe_key=f"{CHECK_NO_THESIS}:{ctx.account_id}:{sym}",
    )


# -- CC-5 stale thesis ----------------------------------------------------------


@register_check(
    CHECK_STALE_THESIS,
    family=CheckFamily.CONCENTRATION,
    research_ids=("CC-5",),
    params={"max_age_days": 180},
    description={"en": "Stale thesis", "zh": "过久未复查的投资逻辑"},
)
def check_stale_thesis(ctx: HousekeepingContext) -> Iterator[CheckOutput]:
    extras = extras_of(ctx)
    if extras.theses is None:
        yield ctx.not_evaluated(
            CHECK_STALE_THESIS, NotEvaluatedReason.MISSING_DATA, ctx.tr(MESSAGES["ne.theses"])
        )
        return
    max_age = int(ctx.param(CHECK_STALE_THESIS, "max_age_days"))
    held = set(exposure_book(ctx).names)
    for t in sorted(extras.theses, key=lambda t: (t.symbol, t.id)):
        sym = t.symbol.upper()
        if not t.active or sym not in held:
            continue
        last = extras.thesis_last_reviewed.get(t.id) or exchange_date(t.updated_at)
        age = (ctx.as_of - last).days
        overdue = t.review_by is not None and t.review_by < ctx.as_of
        if age <= max_age and not overdue:
            continue
        parts: list[str] = []
        if age > max_age:
            parts.append(ctx.tr(MESSAGES["cc5.age"], last=last.isoformat(), days=age))
        if overdue and t.review_by is not None:
            parts.append(ctx.tr(MESSAGES["cc5.due"], due=t.review_by.isoformat()))
        yield ctx.result(
            CHECK_STALE_THESIS,
            severity=Severity.INFO,
            title=ctx.tr(MESSAGES["cc5.title"], sym=sym),
            body=ctx.tr(MESSAGES["cc5.body"], sym=sym, why=join(ctx, parts)),
            facts={
                "thesis_id": t.id,
                "symbol": sym,
                "last_reviewed": last,
                "days_since_review": age,
                "max_age_days": max_age,
                "review_by": t.review_by,
            },
            instrument_keys=[sym],
            dedupe_key=f"{CHECK_STALE_THESIS}:{ctx.account_id}:{t.id}",
        )


# -- text -----------------------------------------------------------------------

MESSAGES: dict[str, Text] = {
    "ne.nlv": {
        "en": "Not checked: net liquidation is zero or negative, so a share of it is not "
        "meaningful.",
        "zh": "未检查：净清算价值为零或负数，按其比例计算没有意义。",
    },
    "ne.unpriced": {
        "en": "Not counted: the delta of {keys} could not be computed (no underlying price, "
        "no usable option mark, or no exposure figure), so its exposure is left out.",
        "zh": "未计入：{keys} 的 delta 无法计算（缺少标的价格、可用的期权价格或敞口数据），"
        "其敞口未计入。",
    },
    "ne.futures": {
        "en": "Not counted: futures ({keys}) are left out because their market value is not "
        "their exposure.",
        "zh": "未计入：期货（{keys}）的市值不等于其敞口，因此未计入。",
    },
    "ne.clusters": {
        "en": "Not checked: the risk report's clusters were not supplied (the risk analysis "
        "did not run or had too little price history).",
        "zh": "未检查：没有提供风险报告中的相关持仓群（风险分析未运行或价格历史不足）。",
    },
    "ne.theses": {
        "en": "Not checked: thesis records were not loaded.",
        "zh": "未检查：没有加载投资逻辑记录。",
    },
    "cc1.title": {"en": "{sym} is {pct} of the account", "zh": "{sym} 占账户的 {pct}"},
    "cc1.body": {
        "en": "{sym} is {pct} of your account ({value}; {parts}).",
        "zh": "{sym} 占你账户的 {pct}（{value}；{parts}）。",
    },
    "cc1.body.plain": {
        "en": "{sym} is {pct} of your account ({value}).",
        "zh": "{sym} 占你账户的 {pct}（{value}）。",
    },
    "cc1.body.options_only": {
        "en": "{sym} is {pct} of your account ({value}, all of it is delta from options).",
        "zh": "{sym} 占你账户的 {pct}（{value}，全部来自期权 delta）。",
    },
    "cc1.part.direct": {"en": "{pct} held directly", "zh": "直接持有 {pct}"},
    "cc1.part.options": {"en": "{pct} delta from options", "zh": "期权 delta {pct}"},
    "cc1.net": {
        "en": "Net of the opposite side it is {net}.",
        "zh": "与反方向持仓相抵后为 {net}。",
    },
    "cc1.a.unpriced": {
        "en": "Some options on this name could not be valued and are not included.",
        "zh": "该标的上有部分期权无法估值，未计入。",
    },
    "cc2.title": {
        "en": "{name} ({members}) is {pct} of the account",
        "zh": "{name}（{members}）占账户的 {pct}",
    },
    "cc2.body": {
        "en": "Holdings that tend to move together, {name} ({members}), add up to {pct} of the "
        "account.",
        "zh": "走势相近的一组持仓 {name}（{members}）合计占账户的 {pct}。",
    },
    "cc2.corr": {
        "en": "Their average pairwise correlation of daily returns is {corr}.",
        "zh": "它们日收益率的平均两两相关系数为 {corr}。",
    },
    "cc3.title": {
        "en": "Small leftover positions: {n} (total {total})",
        "zh": "{n} 个零碎持仓（合计 {total}）",
    },
    "cc3.line": {"en": "{qty} {label}: {value} ({why})", "zh": "{qty} {label}：{value}（{why}）"},
    "cc3.why.small": {"en": "very small", "zh": "金额很小"},
    "cc3.why.option_small": {"en": "option worth under $5", "zh": "期权价值不足 5 美元"},
    "cc3.why.fractional": {"en": "fractional quantity", "zh": "非整数数量"},
    "cc3.why.stale": {
        "en": "small and untouched for over a year",
        "zh": "金额小且一年多未变动",
    },
    "cc3.action": {
        "en": "Consider closing or consolidating them.",
        "zh": "可以考虑平仓或合并。",
    },
    "cc3.fractional": {
        "en": "Closing a fractional share may need the broker's fractional-share permission.",
        "zh": "卖出零碎股可能需要券商的零碎股交易权限。",
    },
    "cc4.title": {
        "en": "{sym} ({pct} of the account) has no written thesis",
        "zh": "{sym}（占账户 {pct}）没有书面的投资逻辑",
    },
    "cc4.body": {
        "en": "{sym} is {pct} of the account and has no thesis on record. Add one so future "
        "reviews can check it against what happens.",
        "zh": "{sym} 占账户的 {pct}，但没有记录投资逻辑。补充一条，"
        "以后复盘时才能对照实际情况检验它。",
    },
    "cc4.small.title": {
        "en": "Smaller positions without a written thesis: {n}",
        "zh": "{n} 个较小的持仓没有书面的投资逻辑",
    },
    "cc4.small.body": {
        "en": "These positions have no thesis on record: {symbols} ({pct} of the account "
        "together).",
        "zh": "{n} 个持仓（{symbols}；合计占账户 {pct}）没有记录投资逻辑。",
    },
    "cc4.unknown.title": {
        "en": "{sym} has no written thesis; its share of the account is not known",
        "zh": "{sym} 没有书面的投资逻辑，其占账户的比例无法确定",
    },
    "cc4.unknown.body": {
        "en": "{sym} has no thesis on record. Its share of the account could not be measured: "
        "the delta of {keys} could not be computed (no underlying price or no usable option "
        "mark). The options' market value is {value} ({pct} of the account), which is not its "
        "exposure. Add a thesis so future reviews can check it against what happens.",
        "zh": "{sym} 没有记录投资逻辑。它占账户的比例无法计算：{keys} 的 delta 无法计算"
        "（缺少标的价格或可用的期权价格）。这些期权的市值为 {value}（占账户 {pct}），"
        "但市值不等于其敞口。补充一条投资逻辑，以后复盘时才能对照实际情况检验它。",
    },
    "cc4.unknown.known": {
        "en": "The part that could be valued is {pct} of the account.",
        "zh": "可以估值的部分占账户的 {pct}。",
    },
    "cc5.title": {"en": "The {sym} thesis is due for a review", "zh": "{sym} 的投资逻辑需要复查"},
    "cc5.body": {"en": "The {sym} thesis: {why}.", "zh": "{sym} 的投资逻辑：{why}。"},
    "cc5.age": {
        "en": "last reviewed on {last}, {days} days ago",
        "zh": "上次复查于 {last}，已过 {days} 天",
    },
    "cc5.due": {"en": "your review-by date {due} has passed", "zh": "已过你设定的复查日期 {due}"},
}
