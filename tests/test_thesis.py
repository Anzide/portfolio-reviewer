"""Thesis rule checks and the create/update helpers. Synthetic data."""

from datetime import UTC, date, datetime, timedelta
from itertools import count

import pandas as pd
import pytest

from portfolio_reviewer.events.models import Event, EventType
from portfolio_reviewer.models import (
    AccountSummary,
    AssetClass,
    BrokerStatement,
    Instrument,
    OptionRight,
    PortfolioSnapshot,
    Position,
)
from portfolio_reviewer.store.db import Store
from portfolio_reviewer.thesis.checks import (
    check_thesis,
    evaluate_condition,
    parse_comparator,
    positions_without_thesis,
    theses_due_for_review,
    theses_without_position,
)
from portfolio_reviewer.thesis.models import (
    ConditionKind,
    ConditionState,
    InvalidationCondition,
    QuantMetric,
    Thesis,
    ThesisVerdict,
)
from portfolio_reviewer.thesis.service import (
    UNSET,
    ConditionDraft,
    ThesisValidationError,
    check_active_theses,
    create_thesis,
    deactivate_thesis,
    make_condition,
    reactivate_thesis,
    update_thesis,
)

NOW = datetime(2026, 1, 23, 22, 0, tzinfo=UTC)
START = date(2026, 1, 5)
AS_OF = date(2026, 1, 23)
DAYS = [d.date() for d in pd.bdate_range("2026-01-05", periods=15)]  # .. 2026-01-23


def frame(dates, adj, close=None) -> pd.DataFrame:
    idx = pd.DatetimeIndex(pd.to_datetime(dates), name="date")
    return pd.DataFrame({"close": close if close is not None else adj, "adj_close": adj}, index=idx)


class Loader:
    def __init__(self, frames):
        self.frames = frames

    def __call__(self, symbol, start, end):
        f = self.frames.get(symbol.upper())
        if f is None:
            return frame([], [])
        return f[(f.index >= pd.Timestamp(start)) & (f.index <= pd.Timestamp(end))]


def linear(p0: float, p1: float, n: int = 15) -> list[float]:
    return [p0 + (p1 - p0) * i / (n - 1) for i in range(n)]


def cond(cid, metric=None, comparator=None, threshold=None, benchmark=None, kind=None):
    return InvalidationCondition(
        id=cid,
        description=f"condition {cid}",
        kind=kind or (ConditionKind.QUANT if metric else ConditionKind.QUALITATIVE),
        metric=metric,
        comparator=comparator,
        threshold=threshold,
        benchmark=benchmark,
    )


def thesis(*conds, symbol="GOOG", tid="t1", **kw) -> Thesis:
    base = dict(
        id=tid,
        symbol=symbol,
        created_at=NOW - timedelta(days=30),
        updated_at=NOW - timedelta(days=30),
        start_date=START,
        summary="Search cash flows fund AI spending.",
        invalidation=list(conds),
    )
    base.update(kw)
    return Thesis(**base)


GOOG = Instrument(symbol="GOOG", asset_class=AssetClass.STOCK)
GOOG_PUT = Instrument(
    symbol="GOOG",
    asset_class=AssetClass.OPTION,
    underlying_symbol="GOOG",
    expiry=date(2026, 3, 20),
    strike=240,
    right=OptionRight.PUT,
    multiplier=100,
)


def snapshot(as_of=AS_OF, qty=50.0, mark=252.0, cost=280.0, extra=()) -> PortfolioSnapshot:
    positions = [
        Position(
            instrument=GOOG,
            quantity=qty,
            mark_price=mark,
            market_value=qty * mark,
            market_value_base=qty * mark,
            cost_basis_price=cost,
        ),
        Position(
            instrument=GOOG_PUT,
            quantity=1,
            mark_price=3.0,
            market_value=300,
            market_value_base=300,
            cost_basis_price=4.0,
        ),
        *extra,
    ]
    return PortfolioSnapshot(
        account_id="U1",
        as_of=as_of,
        source="test",
        positions=positions,
        summary=AccountSummary(net_liquidation=50_000, cash=50_000 - qty * mark - 300),
    )


# GOOG: adj rises to 120 on day 5 then falls to 96; close ends at 252.
ADJ = [100, 105, 110, 115, 118, 120, 115, 110, 105, 100, 98, 97, 96.5, 96.2, 96.0]
CLOSE = [x * 2.625 for x in ADJ]  # last close 252.0
LOADER = Loader(
    {
        "GOOG": frame(DAYS, ADJ, CLOSE),
        "SPY": frame(DAYS, linear(500, 505)),
        "QQQ": frame(DAYS, linear(600, 594)),
    }
)


def run(c, snap=None, loader=LOADER, **kw):
    return evaluate_condition(c, thesis(c), snap, loader, AS_OF, **kw)


# -- single metrics ---------------------------------------------------------------


def test_comparator_parsing():
    assert parse_comparator("<").value == "lt" and parse_comparator(">=").value == "ge"
    assert parse_comparator("GT").value == "gt" and parse_comparator("about") is None


def test_price_condition():
    r = run(cond("c", QuantMetric.PRICE, "lt", 260))
    assert r.state is ConditionState.TRIGGERED
    assert r.observed_value == pytest.approx(252.0)
    assert "2026-01-23" in r.note
    assert run(cond("c", QuantMetric.PRICE, "lt", 200)).state is ConditionState.OK


def test_drawdown_from_cost():
    # 252 / 280 - 1 = -0.1
    r = run(cond("c", QuantMetric.DRAWDOWN_FROM_COST, "le", -0.20), snapshot())
    assert r.state is ConditionState.OK
    assert r.observed_value == pytest.approx(-0.1)
    assert "280.00" in r.note
    assert run(cond("c", QuantMetric.DRAWDOWN_FROM_COST, "le", -0.10), snapshot()).state is (
        ConditionState.TRIGGERED
    )
    no_cost = snapshot(cost=None)
    assert run(cond("c", QuantMetric.DRAWDOWN_FROM_COST, "le", -0.2), no_cost).state is (
        ConditionState.UNKNOWN
    )
    assert run(cond("c", QuantMetric.DRAWDOWN_FROM_COST, "le", -0.2), None).state is (
        ConditionState.UNKNOWN
    )
    short = run(cond("c", QuantMetric.DRAWDOWN_FROM_COST, "le", -0.2), snapshot(qty=-50))
    assert short.observed_value == pytest.approx(-0.1) and "short" in short.note


def test_drawdown_from_high_uses_adjusted_closes():
    # high 120 on 2026-01-12, last 96 -> 96/120 - 1 = -0.20
    r = run(cond("c", QuantMetric.DRAWDOWN_FROM_HIGH, "lt", -0.15))
    assert r.state is ConditionState.TRIGGERED
    assert r.observed_value == pytest.approx(-0.20)
    assert "2026-01-12" in r.note


def test_drawdown_from_high_with_missing_early_history_is_a_bound():
    late = Loader({"GOOG": frame(DAYS[7:], ADJ[7:])})  # starts 2026-01-14 at 110
    # observed 96/110 - 1 = -0.1273; the true high may be higher (deeper drawdown)
    hit = run(cond("c", QuantMetric.DRAWDOWN_FROM_HIGH, "lt", -0.10), loader=late)
    assert hit.state is ConditionState.TRIGGERED  # already true with the partial high
    assert hit.observed_value == pytest.approx(96 / 110 - 1)
    undecided = run(cond("c", QuantMetric.DRAWDOWN_FROM_HIGH, "lt", -0.20), loader=late)
    assert undecided.state is ConditionState.UNKNOWN
    assert "upper bound" in undecided.note
    settled = run(cond("c", QuantMetric.DRAWDOWN_FROM_HIGH, "ge", -0.05), loader=late)
    assert settled.state is ConditionState.OK


def test_weight_from_snapshot_and_from_analytics():
    # 50 x 252 = 12,600 of 50,000 = 0.252; the put is left out and named.
    r = run(cond("c", QuantMetric.WEIGHT, "gt", 0.25), snapshot())
    assert r.state is ConditionState.TRIGGERED
    assert r.observed_value == pytest.approx(0.252)
    assert "GOOG 260320P00240000" in r.note
    r2 = run(cond("c", QuantMetric.WEIGHT, "gt", 0.25), snapshot(), weights={"goog": 0.2})
    assert r2.state is ConditionState.OK and r2.observed_value == pytest.approx(0.2)
    not_held = run(cond("c", QuantMetric.WEIGHT, "gt", 0.25), snapshot(), weights={})
    assert not_held.observed_value == 0.0


def test_relative_return_since_start():
    # GOOG adj 100 -> 96 = -4%; SPY 500 -> 505 = +1%; relative -5%
    c = cond("c", QuantMetric.RELATIVE_RETURN_SINCE_START, "lt", -0.03, benchmark="SPY")
    r = run(c)
    assert r.state is ConditionState.TRIGGERED
    assert r.observed_value == pytest.approx(-0.05)
    no_bench = cond("c", QuantMetric.RELATIVE_RETURN_SINCE_START, "lt", -0.03)
    assert run(no_bench).state is ConditionState.UNKNOWN
    # QQQ 600 -> 594 = -1%: relative -3%, with the default benchmark
    r2 = run(no_bench, default_benchmark="QQQ")
    assert r2.observed_value == pytest.approx(-0.03)


def test_stale_prices_fall_back_to_a_fresh_broker_mark():
    stale = Loader({"GOOG": frame(DAYS[:6], ADJ[:6], CLOSE[:6])})  # ends 2026-01-12
    c = cond("c", QuantMetric.PRICE, "lt", 260)
    r = run(c, None, loader=stale)
    assert r.state is ConditionState.UNKNOWN and "2026-01-12" in r.note
    r2 = run(c, snapshot(mark=251.0), loader=stale)
    assert r2.state is ConditionState.TRIGGERED and r2.observed_value == 251.0
    assert "broker mark" in r2.note
    old_snap = snapshot(as_of=date(2026, 1, 9))
    assert run(c, old_snap, loader=stale).state is ConditionState.UNKNOWN


SPLIT = Event.build(
    dedupe_key="split:GOOG:2026-01-20",
    type=EventType.SPLIT,
    symbol="GOOG",
    date=date(2026, 1, 20),
    title="2-for-1 split",
    source="test",
)


def test_price_condition_after_a_split_is_unknown():
    # The threshold 260 was written on 2025-12-24 (updated_at), before the split on
    # 01-20; the stored closes are in post-split prices, so 252 < 260 means nothing.
    c = cond("c", QuantMetric.PRICE, "lt", 260)
    r = evaluate_condition(c, thesis(c), None, LOADER, AS_OF, events=[SPLIT])
    assert r.state is ConditionState.UNKNOWN
    assert "2026-01-20" in r.note and r.observed_value == pytest.approx(252.0)
    # Edited after the split: the threshold is taken as current.
    edited = thesis(c, updated_at=datetime(2026, 1, 21, tzinfo=UTC))
    assert evaluate_condition(c, edited, None, LOADER, AS_OF, events=[SPLIT]).state is (
        ConditionState.TRIGGERED
    )
    # A split of another symbol or outside the period does not matter.
    other = SPLIT.model_copy(update={"symbol": "NVDA", "symbols": ["NVDA"]})
    assert evaluate_condition(c, thesis(c), None, LOADER, AS_OF, events=[other]).state is (
        ConditionState.TRIGGERED
    )
    # Drawdowns use adjusted closes and stay decided.
    dd = cond("d", QuantMetric.DRAWDOWN_FROM_HIGH, "lt", -0.15)
    assert evaluate_condition(dd, thesis(dd), None, LOADER, AS_OF, events=[SPLIT]).state is (
        ConditionState.TRIGGERED
    )
    zh = evaluate_condition(c, thesis(c), None, LOADER, AS_OF, events=[SPLIT], lang="zh")
    assert "拆股" in zh.note


def test_non_finite_inputs_give_unknown_not_ok():
    nan = float("nan")
    cases = [
        run(cond("c", QuantMetric.WEIGHT, "gt", 0.25), snapshot(), weights={"GOOG": nan}),
        run(cond("c", QuantMetric.DRAWDOWN_FROM_COST, "lt", -0.2), snapshot(cost=nan)),
        run(cond("c", QuantMetric.WEIGHT, "gt", 0.25), snapshot(mark=nan)),
    ]
    for r in cases:
        assert r.state is ConditionState.UNKNOWN and r.observed_value is None
        assert "nan" not in r.note.lower()
        assert "NaN" not in r.model_dump_json()


def test_incomplete_condition_and_chinese_note():
    r = run(cond("c", QuantMetric.PRICE, None, 260))
    assert r.state is ConditionState.UNKNOWN
    zh = run(cond("c", QuantMetric.PRICE, "lt", 260), lang="zh")
    assert "已触发" in zh.note


# -- verdicts ---------------------------------------------------------------------


def check(t, snap=None, **kw):
    return check_thesis(t, snap, LOADER, AS_OF, check_id="k1", checked_at=NOW, **kw)


def test_verdict_broken_when_any_condition_triggers():
    t = thesis(
        cond("a", QuantMetric.PRICE, "lt", 260),
        cond("b", QuantMetric.PRICE, "lt", 100),
        cond("q", kind=ConditionKind.QUALITATIVE),
    )
    c = check(t, run_id="r9")
    assert c.verdict is ThesisVerdict.BROKEN
    assert [x.condition_id for x in c.conditions] == ["a", "b"]  # qualitative not listed
    assert "1 of 2" in c.rationale and "condition a" in c.rationale
    assert "1 qualitative" in c.rationale
    assert (c.id, c.thesis_id, c.run_id, c.checked_at, c.checked_by) == (
        "k1",
        "t1",
        "r9",
        NOW,
        "rules",
    )
    assert c.model_dump(mode="json")["verdict"] == "broken"


def test_verdict_intact_weakened_unknown():
    intact = check(thesis(cond("a", QuantMetric.PRICE, "lt", 200)))
    assert intact.verdict is ThesisVerdict.INTACT
    # 252 vs 240: within 5% of 240 (12) -> near
    weak = check(thesis(cond("a", QuantMetric.PRICE, "lt", 240)))
    assert weak.verdict is ThesisVerdict.WEAKENED
    assert "Close to the threshold" in weak.conditions[0].note
    unknown = check(thesis(cond("a", QuantMetric.WEIGHT, "gt", 0.3)), None)
    assert unknown.verdict is ThesisVerdict.UNKNOWN
    none = check(thesis(cond("q", kind=ConditionKind.QUALITATIVE)))
    assert none.verdict is ThesisVerdict.UNKNOWN and none.conditions == []
    # fraction metric near: -0.1 vs -0.11 is within 2 points
    near = check(thesis(cond("a", QuantMetric.DRAWDOWN_FROM_COST, "lt", -0.11)), snapshot())
    assert near.verdict is ThesisVerdict.WEAKENED


# -- coverage and review dates ------------------------------------------------------


def test_positions_without_thesis_and_theses_without_position():
    nvda_call = Instrument(
        symbol="NVDA",
        asset_class=AssetClass.OPTION,
        underlying_symbol="NVDA",
        expiry=date(2026, 6, 18),
        strike=150,
        right=OptionRight.CALL,
    )
    cash = Instrument(symbol="EUR", asset_class=AssetClass.CASH, currency="EUR")
    extra = [
        Position(
            instrument=nvda_call, quantity=1, mark_price=5, market_value=500, market_value_base=500
        ),
        Position(
            instrument=cash, quantity=100, mark_price=1, market_value=100, market_value_base=108
        ),
    ]
    snap = snapshot(extra=extra)
    theses = [
        thesis(tid="g"),
        thesis(tid="s", symbol="SGOV"),
        thesis(tid="n", symbol="NVDA", active=False),
    ]
    assert positions_without_thesis(snap, theses) == ["NVDA"]
    assert [t.id for t in theses_without_position(snap, theses)] == ["s"]


def test_theses_due_for_review():
    ts = [
        thesis(tid="a", review_by=date(2026, 1, 23)),
        thesis(tid="b", review_by=date(2026, 1, 10)),
        thesis(tid="c", review_by=date(2026, 2, 1)),
        thesis(tid="d"),
        thesis(tid="e", review_by=date(2026, 1, 1), active=False),
    ]
    assert [t.id for t in theses_due_for_review(ts, AS_OF)] == ["b", "a"]


# -- service ------------------------------------------------------------------------


def ids():
    c = count(1)
    return lambda: f"id{next(c)}"


def test_create_thesis_generates_ids_and_normalises():
    t = create_thesis(
        symbol=" goog ",
        start_date=START,
        summary="  Search cash flows.  ",
        now=NOW,
        id_factory=ids(),
        pillars=["Search share holds", " ", "Cloud margin grows"],
        invalidation=[
            ConditionDraft(
                kind=ConditionKind.QUANT,
                description="Falls 25% from the high",
                metric=QuantMetric.DRAWDOWN_FROM_HIGH,
                comparator="<=",
                threshold=-0.25,
            ),
            ConditionDraft(
                kind=ConditionKind.QUANT,
                description="Lags the market by 15 points",
                metric=QuantMetric.RELATIVE_RETURN_SINCE_START,
                comparator="lt",
                threshold=-0.15,
                benchmark="spy",
            ),
            ConditionDraft(kind=ConditionKind.QUALITATIVE, description="Search share drops"),
        ],
        target_weight=0.15,
        review_by=date(2026, 6, 30),
    )
    assert t.id == "id4" and [c.id for c in t.invalidation] == ["id1", "id2", "id3"]
    assert t.symbol == "GOOG" and t.summary == "Search cash flows."
    assert t.created_at == t.updated_at == NOW and t.active
    assert t.pillars == ["Search share holds", "Cloud margin grows"]
    assert t.invalidation[0].comparator == "le" and t.invalidation[1].benchmark == "SPY"


def test_create_thesis_lists_every_problem():
    with pytest.raises(ThesisValidationError) as err:
        create_thesis(
            symbol="",
            start_date=START,
            summary=" ",
            now=NOW,
            id_factory=ids(),
            invalidation=[
                ConditionDraft(kind=ConditionKind.QUANT, description="x", metric=QuantMetric.PRICE),
                ConditionDraft(
                    kind=ConditionKind.QUANT,
                    description="y",
                    metric=QuantMetric.DRAWDOWN_FROM_HIGH,
                    comparator="lt",
                    threshold=-25,
                ),
                ConditionDraft(
                    kind=ConditionKind.QUANT,
                    description="z",
                    metric=QuantMetric.RELATIVE_RETURN_SINCE_START,
                    comparator="about",
                    threshold=-0.1,
                ),
                ConditionDraft(
                    kind=ConditionKind.QUALITATIVE, description="w", metric=QuantMetric.PRICE
                ),
            ],
            target_weight=15,
            review_by=date(2025, 12, 1),
        )
    text = " | ".join(err.value.problems)
    assert "symbol" in text and "summary" in text
    assert "Condition 1: a quantitative condition needs" in text
    assert "Condition 2: a drawdown from the high" in text
    assert "Condition 3: unknown comparator 'about'" in text
    assert "Condition 3: a relative return needs a benchmark" in text
    assert "Condition 4: a qualitative condition takes no metric" in text
    assert "target weight" in text and "2025-12-01" in text


def test_validation_messages_in_chinese_and_naive_time():
    with pytest.raises(ThesisValidationError) as err:
        create_thesis(
            symbol="GOOG",
            start_date=START,
            summary="",
            now=datetime(2026, 1, 23, 22, 0),
            id_factory=ids(),
            lang="zh",
        )
    assert any("时区" in p for p in err.value.problems)
    assert any("持有理由不能为空" in p for p in err.value.problems)


def test_make_condition_keeps_existing_id_and_needs_factory_for_drafts():
    existing = cond("keep", QuantMetric.PRICE, ">", 300)
    assert make_condition(existing).id == "keep"
    assert make_condition(existing).comparator == "gt"
    with pytest.raises(ThesisValidationError):
        make_condition(ConditionDraft(kind=ConditionKind.QUALITATIVE, description="d"))


def test_update_thesis():
    t = create_thesis(
        symbol="GOOG",
        start_date=START,
        summary="s",
        now=NOW,
        id_factory=ids(),
        review_by=date(2026, 6, 30),
        horizon="3-5 years",
    )
    later = NOW + timedelta(days=1)
    u = update_thesis(
        t,
        now=later,
        id_factory=lambda: "new",
        summary="s2",
        review_by=None,
        invalidation=[
            *t.invalidation,
            ConditionDraft(
                kind=ConditionKind.QUANT,
                description="weight above 30%",
                metric=QuantMetric.WEIGHT,
                comparator="gt",
                threshold=0.3,
            ),
        ],
    )
    assert (u.id, u.symbol, u.created_at, u.updated_at) == (t.id, "GOOG", NOW, later)
    assert u.summary == "s2" and u.review_by is None and u.horizon == "3-5 years"
    assert [c.id for c in u.invalidation] == ["new"]
    same = update_thesis(u, now=later, summary=UNSET)
    assert same.invalidation == u.invalidation
    with pytest.raises(ThesisValidationError):
        update_thesis(t, now=NOW - timedelta(days=1), summary="x")
    with pytest.raises(ThesisValidationError):
        update_thesis(t, now=later, start_date=date(2026, 7, 1))  # after review_by
    dup = cond("d", QuantMetric.PRICE, "lt", 1)
    with pytest.raises(ThesisValidationError) as err:
        update_thesis(t, now=later, invalidation=[dup, dup])
    assert "more than once" in err.value.problems[0]
    # The start date is required: clearing it is a validation error, not a crash.
    with pytest.raises(ThesisValidationError) as err:
        update_thesis(t, now=later, start_date=None)
    assert "start date" in err.value.problems[0]


def test_deactivate_and_reactivate():
    t = thesis()
    off = deactivate_thesis(t, now=NOW)
    assert not off.active and off.updated_at == NOW and off.id == t.id
    on = reactivate_thesis(off, now=NOW + timedelta(hours=1))
    assert on.active
    with pytest.raises(ThesisValidationError):
        deactivate_thesis(t, now=datetime(2026, 1, 1))


def test_check_active_theses_saves_checks():
    store = Store(":memory:")
    store.save_statement(BrokerStatement(snapshot=snapshot()))
    store.save_thesis(thesis(cond("a", QuantMetric.WEIGHT, "gt", 0.25)))
    store.save_thesis(thesis(tid="off", active=False))
    checks = check_active_theses(store, LOADER, AS_OF, now=NOW, id_factory=ids(), run_id="r1")
    assert len(checks) == 1 and checks[0].verdict is ThesisVerdict.BROKEN
    saved = store.thesis_checks("t1")
    assert saved[0].conditions[0].observed_value == pytest.approx(0.252)


def test_check_active_theses_reads_splits_from_the_store():
    store = Store(":memory:")
    store.save_thesis(thesis(cond("a", QuantMetric.PRICE, "lt", 260)))
    store.upsert_events([SPLIT])
    checks = check_active_theses(store, LOADER, AS_OF, now=NOW, id_factory=ids())
    assert checks[0].verdict is ThesisVerdict.UNKNOWN
    assert "2026-01-20" in checks[0].conditions[0].note
