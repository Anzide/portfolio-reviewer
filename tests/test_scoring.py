"""Retrospective scoring: hand-checkable price series, synthetic values."""

import math
from datetime import UTC, date, datetime

import pandas as pd
import pytest

from portfolio_reviewer.events.models import DateStatus, Event, EventType
from portfolio_reviewer.findings.models import (
    PORTFOLIO_SUBJECT,
    Comparator,
    Finding,
    FindingKind,
    Metric,
    OutcomeResult,
    Severity,
    VerificationSpec,
)
from portfolio_reviewer.findings.scoring import (
    AttemptStatus,
    PortfolioWeights,
    evaluate_finding,
    max_drawdown,
    realized_vol,
    score_due,
    score_finding,
    weights_from_facts,
    weights_from_snapshot,
)
from portfolio_reviewer.models import (
    AccountSummary,
    AssetClass,
    BrokerStatement,
    Instrument,
    OptionRight,
    PortfolioSnapshot,
    Position,
)
from portfolio_reviewer.store.db import RunKind, Store

NOW = datetime(2026, 2, 1, 12, 0, tzinfo=UTC)
START = date(2026, 1, 5)  # a Monday


def bdays(start: str, n: int) -> list[date]:
    return [d.date() for d in pd.bdate_range(start, periods=n)]


def frame(dates: list[date], adj: list[float], close: list[float] | None = None) -> pd.DataFrame:
    idx = pd.DatetimeIndex(pd.to_datetime(dates), name="date")
    return pd.DataFrame(
        {"close": close if close is not None else adj, "adj_close": adj, "volume": 1.0},
        index=idx,
    )


class Loader:
    """In-memory price loader with the Store.prices signature."""

    def __init__(self, frames: dict[str, pd.DataFrame]):
        self.frames = frames
        self.calls: list[tuple[str, date, date]] = []

    def __call__(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        self.calls.append((symbol, start, end))
        f = self.frames.get(symbol.upper())
        if f is None:
            return frame([], [])
        mask = (f.index >= pd.Timestamp(start)) & (f.index <= pd.Timestamp(end))
        return f[mask]


def finding(spec: VerificationSpec | None, fid: str = "f1", **kw) -> Finding:
    base = dict(
        id=fid,
        run_id="r1",
        created_at=datetime(2026, 1, 5, 22, 0, tzinfo=UTC),
        agent="risk",
        kind=FindingKind.RISK,
        severity=Severity.WARNING,
        title="t",
        body="b",
        verification=spec,
    )
    base.update(kw)
    return Finding(**base)


def spec(metric: Metric, subject: str = "GOOG", horizon: int = 14, **kw) -> VerificationSpec:
    return VerificationSpec(
        metric=metric,
        subject=subject,
        horizon_days=horizon,
        start_date=kw.pop("start_date", START),
        statement="synthetic claim",
        **kw,
    )


# 15 business days 2026-01-05 .. 2026-01-23; due date for horizon 14 is 2026-01-19.
DAYS = bdays("2026-01-05", 15)


def linear(p0: float, p_due: float) -> list[float]:
    """Prices moving linearly from p0 on 01-05 to p_due on 01-19 (index 10), then flat."""
    out = [p0 + (p_due - p0) * i / 10 for i in range(11)]
    return out + [p_due] * 4


# -- metric helpers ------------------------------------------------------------


def test_max_drawdown_hand_series():
    s = pd.Series([100, 110, 99, 105, 88, 95.0], index=pd.DatetimeIndex(pd.to_datetime(DAYS[:6])))
    dd, peak, trough = max_drawdown(s)
    assert dd == pytest.approx(88 / 110 - 1)  # -0.2
    assert dd == pytest.approx(-0.2)
    assert peak.date() == DAYS[1] and trough.date() == DAYS[4]
    assert max_drawdown(pd.Series([1.0, 2.0, 3.0]))[0] == 0.0


def test_realized_vol_hand_series():
    # returns 2%, -2%, 2%, -1%, 1%: mean 0.4%, sum of squared deviations 0.00132,
    # sample variance 0.00033, daily sd 0.0181659, annualized x sqrt(252) = 0.288375
    prices = [100.0]
    for r in [0.02, -0.02, 0.02, -0.01, 0.01]:
        prices.append(prices[-1] * (1 + r))
    assert realized_vol(pd.Series(prices)) == pytest.approx(math.sqrt(0.00033 * 252), rel=1e-9)
    assert math.sqrt(0.00033 * 252) == pytest.approx(0.288375, abs=1e-6)


# -- single-symbol metrics ------------------------------------------------------


def test_total_return_hit_and_detail():
    loader = Loader({"GOOG": frame(DAYS, linear(100, 93))})
    f = finding(spec(Metric.TOTAL_RETURN, comparator=Comparator.LT, threshold=-0.05))
    out = score_finding(f, loader, [], as_of=date(2026, 1, 23))
    assert out is not None
    assert out.result is OutcomeResult.HIT
    assert out.observed_value == pytest.approx(-0.07)
    assert "2026-01-05" in out.detail and "2026-01-19" in out.detail
    assert "-7.00%" in out.detail and "< -5.00%" in out.detail
    assert out.scored_by == "rules"
    assert out.scored_at == datetime(2026, 1, 23, tzinfo=UTC)
    assert out.model_dump(mode="json")["observed_value"] == pytest.approx(-0.07)


def test_total_return_miss():
    loader = Loader({"GOOG": frame(DAYS, linear(100, 97))})
    f = finding(spec(Metric.TOTAL_RETURN, comparator=Comparator.LT, threshold=-0.05))
    out = score_finding(f, loader, [], as_of=date(2026, 1, 23))
    assert out.result is OutcomeResult.MISS
    assert out.observed_value == pytest.approx(-0.03)


def test_relative_return_vs_benchmark_example_from_contract():
    # "GOOG underperforms QQQ by more than 5% within 14 days": GOOG -7%, QQQ -1% -> -6%.
    loader = Loader({"GOOG": frame(DAYS, linear(100, 93)), "QQQ": frame(DAYS, linear(200, 198))})
    s = spec(Metric.RELATIVE_RETURN, benchmark="QQQ", comparator=Comparator.LT, threshold=-0.05)
    out = score_finding(finding(s), loader, [], as_of=date(2026, 1, 23))
    assert out.result is OutcomeResult.HIT
    assert out.observed_value == pytest.approx(-0.06)
    assert "QQQ" in out.detail and "-1.00%" in out.detail


def test_relative_return_without_benchmark_is_inconclusive():
    loader = Loader({"GOOG": frame(DAYS, linear(100, 93))})
    s = spec(Metric.RELATIVE_RETURN, comparator=Comparator.LT, threshold=-0.05)
    out = score_finding(finding(s), loader, [], as_of=date(2026, 1, 23))
    assert out.result is OutcomeResult.INCONCLUSIVE
    assert "benchmark" in out.detail


def test_max_drawdown_window_ignores_prices_after_due_date():
    path = [100, 110, 99, 105, 88, 95, 96, 97, 98, 99, 100]  # 01-05 .. 01-19
    after = [50, 50, 50, 50]  # a crash after the due date must not count
    loader = Loader({"GOOG": frame(DAYS, path + after)})
    s = spec(Metric.MAX_DRAWDOWN, comparator=Comparator.LT, threshold=-0.15)
    out = score_finding(finding(s), loader, [], as_of=date(2026, 1, 23))
    assert out.result is OutcomeResult.HIT
    assert out.observed_value == pytest.approx(-0.2)
    assert "2026-01-06" in out.detail and "2026-01-09" in out.detail


def test_realized_vol_spec():
    prices = [100.0]
    for r in [0.02, -0.02, 0.02, -0.01, 0.01]:
        prices.append(prices[-1] * (1 + r))
    days = bdays("2026-01-05", 8)
    loader = Loader({"GOOG": frame(days, prices + [prices[-1]] * 2)})
    # horizon 7 -> due Monday 2026-01-12: six bars, five returns.
    s = spec(Metric.REALIZED_VOL, horizon=7, comparator=Comparator.GT, threshold=0.25)
    out = score_finding(finding(s), loader, [], as_of=date(2026, 1, 14))
    assert out.result is OutcomeResult.HIT
    assert out.observed_value == pytest.approx(0.288375, abs=1e-6)
    assert "5" in out.detail


def test_realized_vol_too_few_returns():
    days = bdays("2026-01-05", 4)
    loader = Loader({"GOOG": frame(days, [100, 101, 102, 103])})
    s = spec(Metric.REALIZED_VOL, horizon=3, comparator=Comparator.GT, threshold=0.25)
    out = score_finding(finding(s), loader, [], as_of=date(2026, 1, 30))
    assert out.result is OutcomeResult.INCONCLUSIVE
    assert "Only 3 daily returns" in out.detail


def test_price_level_uses_close_and_touch():
    adj = linear(100, 100)
    close = [260, 258, 255, 249.5, 252, 255, 256, 257, 258, 259, 260, 240, 240, 240, 240]
    loader = Loader({"GOOG": frame(DAYS, adj, close=close)})
    below = spec(Metric.PRICE_LEVEL, comparator=Comparator.LT, threshold=250)
    out = score_finding(finding(below), loader, [], as_of=date(2026, 1, 23))
    assert out.result is OutcomeResult.HIT
    assert out.observed_value == pytest.approx(249.5)
    assert "2026-01-08" in out.detail
    above = spec(Metric.PRICE_LEVEL, comparator=Comparator.GE, threshold=270)
    out = score_finding(finding(above), loader, [], as_of=date(2026, 1, 23))
    assert out.result is OutcomeResult.MISS
    assert out.observed_value == pytest.approx(260)
    # the 240 closes after the due date do not count
    deep = spec(Metric.PRICE_LEVEL, comparator=Comparator.LT, threshold=245)
    assert score_finding(finding(deep), loader, [], as_of=date(2026, 1, 23)).result is (
        OutcomeResult.MISS
    )


def test_price_level_split_makes_inconclusive():
    loader = Loader({"GOOG": frame(DAYS, linear(100, 100))})
    split = Event.build(
        dedupe_key="split:GOOG:2026-01-21",
        type=EventType.SPLIT,
        symbol="GOOG",
        date=date(2026, 1, 21),
        title="10-for-1 split",
        source="test",
    )
    s = spec(Metric.PRICE_LEVEL, comparator=Comparator.LT, threshold=90)
    out = score_finding(finding(s), loader, [split], as_of=date(2026, 1, 23))
    assert out.result is OutcomeResult.INCONCLUSIVE
    assert "split" in out.detail


def test_price_level_on_portfolio_and_without_comparator_inconclusive():
    loader = Loader({"GOOG": frame(DAYS, linear(100, 100))})
    s = spec(Metric.PRICE_LEVEL, subject=PORTFOLIO_SUBJECT, comparator=Comparator.LT, threshold=1)
    out = score_finding(
        finding(s), loader, [], as_of=date(2026, 1, 23), portfolio_weights_at_start={"GOOG": 1.0}
    )
    assert out.result is OutcomeResult.INCONCLUSIVE
    s2 = spec(Metric.PRICE_LEVEL, threshold=90)
    out2 = score_finding(finding(s2), loader, [], as_of=date(2026, 1, 23))
    assert out2.result is OutcomeResult.INCONCLUSIVE
    assert "comparator or threshold" in out2.detail


def test_missing_threshold_reports_observed_value():
    loader = Loader({"GOOG": frame(DAYS, linear(100, 93))})
    out = score_finding(finding(spec(Metric.TOTAL_RETURN)), loader, [], as_of=date(2026, 1, 23))
    assert out.result is OutcomeResult.INCONCLUSIVE
    assert out.observed_value == pytest.approx(-0.07)


# -- events ---------------------------------------------------------------------


def _event(key: str, d: date, etype=EventType.EARNINGS, status=DateStatus.CONFIRMED, **kw):
    return Event.build(
        dedupe_key=key,
        type=etype,
        symbol=kw.pop("symbol", "GOOG"),
        date=d,
        date_status=status,
        title=kw.pop("title", key),
        source="test",
        **kw,
    )


def test_event_occurred_default_condition_is_at_least_one():
    ev = _event("earn:GOOG:2025-12", date(2026, 1, 12), status=DateStatus.OCCURRED, title="Q4")
    s = spec(Metric.EVENT_OCCURRED, event_type="earnings")
    out = score_finding(finding(s), Loader({}), [ev], as_of=date(2026, 1, 19))
    assert out.result is OutcomeResult.HIT
    assert out.observed_value == 1
    assert "2026-01-12 Q4" in out.detail


def test_event_occurred_other_symbols_and_later_dates_do_not_count():
    other = _event("earn:NVDA:2025-12", date(2026, 1, 12), symbol="NVDA")
    late = _event("earn:GOOG:2026-03", date(2026, 1, 25))  # after the due date
    s = spec(Metric.EVENT_OCCURRED, event_type="earnings")
    out = score_finding(finding(s), Loader({}), [other, late], as_of=date(2026, 1, 30))
    assert out.result is OutcomeResult.MISS
    assert out.observed_value == 0


def test_event_with_unconfirmed_date_that_decides_the_claim_is_not_a_miss():
    # An estimated date inside the window: the event may have happened and the
    # source not updated yet. Counting it (1) or not (0) gives different results,
    # so the outcome waits and then becomes inconclusive instead of a MISS.
    est = _event("earn:GOOG:2025-12", date(2026, 1, 12), status=DateStatus.ESTIMATED)
    s = spec(Metric.EVENT_OCCURRED, event_type="earnings")
    att = evaluate_finding(finding(s), Loader({}), [est], as_of=date(2026, 1, 20))
    assert att.status is AttemptStatus.WAITING_FOR_DATA
    out = score_finding(finding(s), Loader({}), [est], as_of=date(2026, 1, 30))
    assert out.result is OutcomeResult.INCONCLUSIVE
    assert "estimated or tentative" in out.detail
    # When the counted events already settle it, the unconfirmed one is only mentioned.
    occurred = _event("earn:GOOG:2025-09", date(2026, 1, 6), status=DateStatus.OCCURRED)
    out = score_finding(finding(s), Loader({}), [est, occurred], as_of=date(2026, 1, 30))
    assert out.result is OutcomeResult.HIT and out.observed_value == 1
    assert "1 more" in out.detail


def test_event_subtype_prefix_and_count_threshold():
    evs = [
        _event("sec:1", date(2026, 1, 6), EventType.SEC_FILING, subtype="8-K:2.02"),
        _event("sec:2", date(2026, 1, 8), EventType.SEC_FILING, subtype="8-K:5.02"),
        _event("sec:3", date(2026, 1, 9), EventType.SEC_FILING, subtype="10-Q"),
    ]
    s = spec(
        Metric.EVENT_OCCURRED, event_type="sec_filing:8-K", comparator=Comparator.GE, threshold=2
    )
    out = score_finding(finding(s), Loader({}), evs, as_of=date(2026, 1, 19))
    assert out.result is OutcomeResult.HIT and out.observed_value == 2


def test_event_type_unknown_or_missing():
    s = spec(Metric.EVENT_OCCURRED, event_type="earthquake")
    out = score_finding(finding(s), Loader({}), [], as_of=date(2026, 1, 19))
    assert out.result is OutcomeResult.INCONCLUSIVE and "earthquake" in out.detail
    out = score_finding(
        finding(spec(Metric.EVENT_OCCURRED)), Loader({}), [], as_of=date(2026, 1, 19)
    )
    assert out.result is OutcomeResult.INCONCLUSIVE


def test_portfolio_event_counts_market_wide_and_holdings():
    fomc = Event.build(
        dedupe_key="macro:FED:FOMC:2026-01-14",
        type=EventType.MACRO,
        date=date(2026, 1, 14),
        title="FOMC",
        source="test",
    )
    s = spec(Metric.EVENT_OCCURRED, subject=PORTFOLIO_SUBJECT, event_type="macro")
    # Without weights a market-wide event still decides it.
    assert score_finding(finding(s), Loader({}), [fomc], as_of=date(2026, 1, 19)).result is (
        OutcomeResult.HIT
    )
    # Without weights and without any event the holdings are unknown: inconclusive.
    out = score_finding(finding(s), Loader({}), [], as_of=date(2026, 1, 19))
    assert out.result is OutcomeResult.INCONCLUSIVE
    s2 = spec(Metric.EVENT_OCCURRED, subject=PORTFOLIO_SUBJECT, event_type="earnings")
    ev = _event("earn:SGOV", date(2026, 1, 9), symbol="SGOV")
    hit = score_finding(finding(s2), Loader({}), [ev], date(2026, 1, 19), {"SGOV": 0.2})
    miss = score_finding(finding(s2), Loader({}), [ev], date(2026, 1, 19), {"GLD": 0.2})
    assert hit.result is OutcomeResult.HIT and miss.result is OutcomeResult.MISS


# -- portfolio ------------------------------------------------------------------


def test_portfolio_buy_and_hold_from_start_weights():
    # A +10%, B -10%, 20% cash: V = 1 + 0.5*0.10 + 0.3*(-0.10) = 1.02
    loader = Loader({"A": frame(DAYS, linear(100, 110)), "B": frame(DAYS, linear(50, 45))})
    weights = PortfolioWeights(
        as_of=date(2026, 1, 2), weights={"A": 0.5, "B": 0.3}, excluded={"A 260320C00100000": 0.01}
    )
    s = spec(Metric.TOTAL_RETURN, subject=PORTFOLIO_SUBJECT, comparator=Comparator.GT, threshold=0)
    out = score_finding(finding(s), loader, [], date(2026, 1, 23), weights)
    assert out.result is OutcomeResult.HIT
    assert out.observed_value == pytest.approx(0.02)
    assert "2026-01-02" in out.detail  # the frozen weights' date
    assert "20.0%" in out.detail  # cash remainder
    assert "A 260320C00100000" in out.detail  # excluded option is named


def test_portfolio_drawdown_is_of_the_value_index():
    # A falls 20% to day 4 and recovers; B flat; weights 0.5/0.5 -> index min 0.9.
    a = [100, 95, 90, 85, 80, 90, 100, 100, 100, 100, 100, 100, 100, 100, 100]
    loader = Loader({"A": frame(DAYS, a), "B": frame(DAYS, [10.0] * 15)})
    s = spec(
        Metric.MAX_DRAWDOWN, subject=PORTFOLIO_SUBJECT, comparator=Comparator.LT, threshold=-0.15
    )
    out = score_finding(finding(s), loader, [], date(2026, 1, 23), {"A": 0.5, "B": 0.5})
    assert out.observed_value == pytest.approx(-0.10)
    assert out.result is OutcomeResult.MISS


def test_portfolio_small_missing_constituent_is_cash_large_one_waits():
    loader = Loader({"A": frame(DAYS, linear(100, 110))})
    s = spec(Metric.TOTAL_RETURN, subject=PORTFOLIO_SUBJECT, comparator=Comparator.GT, threshold=0)
    out = score_finding(finding(s), loader, [], date(2026, 1, 23), {"A": 0.5, "ZZZ": 0.01})
    assert out.observed_value == pytest.approx(0.05)
    assert "ZZZ" in out.detail and "Treated as cash" in out.detail
    att = evaluate_finding(finding(s), loader, [], date(2026, 1, 23), {"A": 0.5, "ZZZ": 0.10})
    assert att.status is AttemptStatus.WAITING_FOR_DATA
    assert "ZZZ" in att.reason
    late = score_finding(finding(s), loader, [], date(2026, 1, 30), {"A": 0.5, "ZZZ": 0.10})
    assert late.result is OutcomeResult.INCONCLUSIVE and "ZZZ" in late.detail


def test_portfolio_without_weights_is_inconclusive():
    s = spec(Metric.TOTAL_RETURN, subject=PORTFOLIO_SUBJECT, comparator=Comparator.GT, threshold=0)
    out = score_finding(finding(s), Loader({}), [], date(2026, 1, 23))
    assert out.result is OutcomeResult.INCONCLUSIVE
    assert "snapshot" in out.detail


def test_weights_from_snapshot_excludes_options_and_cash():
    goog = Instrument(symbol="GOOG", asset_class=AssetClass.STOCK)
    opt = Instrument(
        symbol="GOOG",
        asset_class=AssetClass.OPTION,
        underlying_symbol="GOOG",
        expiry=date(2026, 3, 20),
        strike=250,
        right=OptionRight.PUT,
        multiplier=100,
    )
    sgov = Instrument(symbol="SGOV", asset_class=AssetClass.ETF)
    snap = PortfolioSnapshot(
        account_id="U1",
        as_of=date(2026, 1, 2),
        source="test",
        positions=[
            Position(
                instrument=goog,
                quantity=20,
                mark_price=250,
                market_value=5000,
                market_value_base=5000,
            ),
            Position(
                instrument=opt, quantity=1, mark_price=2, market_value=200, market_value_base=200
            ),
            Position(
                instrument=sgov,
                quantity=30,
                mark_price=100,
                market_value=3000,
                market_value_base=3000,
            ),
        ],
        summary=AccountSummary(net_liquidation=10000, cash=1800),
    )
    w = weights_from_snapshot(snap)
    assert w.weights == pytest.approx({"GOOG": 0.5, "SGOV": 0.3})
    assert w.excluded == pytest.approx({"GOOG 260320P00250000": 0.02})
    broke = snap.model_copy(update={"summary": AccountSummary(net_liquidation=0, cash=0)})
    assert weights_from_snapshot(broke) is None


# -- due dates and data completeness -------------------------------------------


def test_not_due_manual_and_no_spec_return_none():
    loader = Loader({"GOOG": frame(DAYS, linear(100, 93))})
    s = spec(Metric.TOTAL_RETURN, comparator=Comparator.LT, threshold=-0.05)
    assert score_finding(finding(s), loader, [], as_of=date(2026, 1, 18)) is None
    assert loader.calls == []  # nothing loaded before the due date
    manual = spec(Metric.MANUAL)
    att = evaluate_finding(finding(manual), loader, [], as_of=date(2026, 2, 1))
    assert att.status is AttemptStatus.MANUAL and att.outcome is None
    assert score_finding(finding(None), loader, [], as_of=date(2026, 2, 1)) is None


def test_stale_end_waits_then_becomes_inconclusive():
    loader = Loader({"GOOG": frame(DAYS[:6], linear(100, 93)[:6])})  # stops 2026-01-12
    s = spec(Metric.TOTAL_RETURN, comparator=Comparator.LT, threshold=-0.05)
    att = evaluate_finding(finding(s), loader, [], as_of=date(2026, 1, 21))
    assert att.status is AttemptStatus.WAITING_FOR_DATA
    assert "2026-01-12" in att.reason
    out = score_finding(finding(s), loader, [], as_of=date(2026, 1, 26))  # 7 days after due
    assert out.result is OutcomeResult.INCONCLUSIVE
    assert "end on 2026-01-12" in out.detail


def test_due_on_weekend_waits_for_the_next_bar():
    days = bdays("2026-01-05", 6)  # Mon 2026-01-05 .. Mon 2026-01-12
    loader = Loader({"GOOG": frame(days, [100, 99, 98, 97, 96, 95])})
    s = spec(Metric.TOTAL_RETURN, horizon=5, comparator=Comparator.LT, threshold=-0.03)  # Sat
    att = evaluate_finding(finding(s), loader, [], as_of=date(2026, 1, 10))
    assert att.status is AttemptStatus.WAITING_FOR_DATA  # Saturday's run cannot confirm yet
    # Sunday: still no bar after the due date, so a stale feed cannot be ruled out.
    att = evaluate_finding(finding(s), loader, [], as_of=date(2026, 1, 11))
    assert att.status is AttemptStatus.WAITING_FOR_DATA
    # Monday's bar confirms the window; it ends at Friday's close 96: 96/100 - 1 = -4%.
    out = score_finding(finding(s), loader, [], as_of=date(2026, 1, 12))
    assert out.result is OutcomeResult.HIT
    assert out.observed_value == pytest.approx(-0.04)
    assert "2026-01-09" in out.detail


def test_stale_feed_is_not_taken_as_the_window_end():
    # Due Monday 2026-01-19 (a trading day); the stored prices stop on Thursday 01-15
    # at 100 while the true path fell. Four calendar days short of the due date
    # looks like a long weekend, but no bar after the due date confirms it.
    keep = [d for d in DAYS if d <= date(2026, 1, 15)]
    loader = Loader({"GOOG": frame(keep, [100.0] * len(keep))})
    s = spec(Metric.TOTAL_RETURN, comparator=Comparator.LT, threshold=-0.05)
    att = evaluate_finding(finding(s), loader, [], as_of=date(2026, 1, 20))
    assert att.status is AttemptStatus.WAITING_FOR_DATA
    assert "2026-01-15" in att.reason


def test_hole_before_the_due_date_is_not_used_as_the_window_end():
    # Bars 01-05..01-07 at 100, nothing 01-08..01-19, then 01-20.. at 80. The bar
    # after the due date must not make 01-07 count as the end of the window.
    keep = [d for d in DAYS if d <= date(2026, 1, 7) or d >= date(2026, 1, 20)]
    loader = Loader({"GOOG": frame(keep, [100.0, 100, 100, 80, 80, 80, 80])})
    s = spec(Metric.TOTAL_RETURN, comparator=Comparator.LT, threshold=-0.05)
    att = evaluate_finding(finding(s), loader, [], as_of=date(2026, 1, 23))
    assert att.status is AttemptStatus.WAITING_FOR_DATA
    out = score_finding(finding(s), loader, [], as_of=date(2026, 2, 1))
    assert out.result is OutcomeResult.INCONCLUSIVE
    assert out.observed_value is None
    assert "2026-01-07" in out.detail and "2026-01-19" in out.detail


def test_portfolio_common_dates_must_cover_the_window():
    # Each holding alone ends within 4 days of the due date 01-19, but they share
    # no bar after 01-14 (A lacks 01-16 and 01-19, B lacks 01-15): 5 days short.
    a_days = [d for d in DAYS if d not in (date(2026, 1, 16), date(2026, 1, 19))]
    b_days = [d for d in DAYS if d != date(2026, 1, 15)]
    loader = Loader(
        {
            "A": frame(a_days, [100.0] * len(a_days)),
            "B": frame(b_days, [50.0] * len(b_days)),
        }
    )
    s = spec(Metric.TOTAL_RETURN, subject=PORTFOLIO_SUBJECT, comparator=Comparator.GT, threshold=0)
    out = score_finding(finding(s), loader, [], date(2026, 2, 1), {"A": 0.5, "B": 0.5})
    assert out.result is OutcomeResult.INCONCLUSIVE
    assert "2026-01-14" in out.detail


def test_holiday_on_due_date_confirmed_by_later_bar():
    days = [d for d in DAYS if d != date(2026, 1, 19)]  # Monday 01-19 closed
    adj = [100.0] * 9 + [94.0] + [90.0] * 4  # 01-16 = 94, 01-20 onwards 90
    loader = Loader({"GOOG": frame(days, adj)})
    s = spec(Metric.TOTAL_RETURN, comparator=Comparator.LT, threshold=-0.05)
    # On the holiday itself nothing confirms the window yet.
    early = evaluate_finding(finding(s), loader, [], as_of=date(2026, 1, 19))
    assert early.status is AttemptStatus.WAITING_FOR_DATA
    out = score_finding(finding(s), loader, [], as_of=date(2026, 1, 20))
    assert out.result is OutcomeResult.HIT
    assert out.observed_value == pytest.approx(-0.06)  # ends at the 01-16 close
    assert "2026-01-16" in out.detail


def test_late_start_is_inconclusive_after_grace():
    loader = Loader({"GOOG": frame(DAYS[5:], [100.0] * 10)})  # starts 2026-01-12
    s = spec(Metric.TOTAL_RETURN, comparator=Comparator.LT, threshold=-0.05)
    out = score_finding(finding(s), loader, [], as_of=date(2026, 2, 1))
    assert out.result is OutcomeResult.INCONCLUSIVE
    assert "start on 2026-01-12" in out.detail


def test_internal_gap_blocks_path_metrics_but_not_returns():
    keep = [d for i, d in enumerate(DAYS) if i not in (3, 4, 5, 6)]  # 01-07 -> 01-14 gap
    adj = [100.0, 101, 102, 95, 96, 97, 93, 93, 93, 93, 93]  # 01-19 = 93
    loader = Loader({"GOOG": frame(keep, adj)})
    dd = spec(Metric.MAX_DRAWDOWN, comparator=Comparator.LT, threshold=-0.05)
    out = score_finding(finding(dd), loader, [], as_of=date(2026, 2, 1))
    assert out.result is OutcomeResult.INCONCLUSIVE
    assert "2026-01-07" in out.detail and "2026-01-14" in out.detail
    tr_ = spec(Metric.TOTAL_RETURN, comparator=Comparator.LT, threshold=-0.05)
    assert score_finding(finding(tr_), loader, [], as_of=date(2026, 2, 1)).result is (
        OutcomeResult.HIT
    )


def test_bad_rows_are_dropped_not_filled():
    adj = linear(100, 93)
    adj[3] = float("nan")
    adj[4] = -1.0
    loader = Loader({"GOOG": frame(DAYS, adj)})
    s = spec(Metric.TOTAL_RETURN, comparator=Comparator.LT, threshold=-0.05)
    out = score_finding(finding(s), loader, [], as_of=date(2026, 1, 23))
    assert out.observed_value == pytest.approx(-0.07)


def test_chinese_detail():
    loader = Loader({"GOOG": frame(DAYS, linear(100, 93))})
    f = finding(spec(Metric.TOTAL_RETURN, comparator=Comparator.LT, threshold=-0.05))
    out = score_finding(f, loader, [], as_of=date(2026, 1, 23), lang="zh")
    assert "总回报" in out.detail and "结果：应验。" in out.detail
    assert "。 " not in out.detail  # no half-width space between Chinese sentences


# -- score_due against the store ------------------------------------------------


def test_score_due_saves_outcomes_once_and_reports_the_rest():
    store = Store(":memory:")
    run = store.create_run(RunKind.WEEKLY, account_id="U1", as_of=START)
    for sym, path in {"GOOG": linear(100, 93), "A": linear(100, 110), "B": linear(50, 45)}.items():
        store.upsert_prices(sym, frame(DAYS, path), source="test")
    a = Instrument(symbol="A", asset_class=AssetClass.STOCK)
    b = Instrument(symbol="B", asset_class=AssetClass.ETF)
    snap = PortfolioSnapshot(
        account_id="U1",
        as_of=date(2026, 1, 2),
        source="test",
        positions=[
            Position(
                instrument=a, quantity=50, mark_price=100, market_value=5000, market_value_base=5000
            ),
            Position(
                instrument=b, quantity=60, mark_price=50, market_value=3000, market_value_base=3000
            ),
        ],
        summary=AccountSummary(net_liquidation=10000, cash=2000),
    )
    store.save_statement(BrokerStatement(snapshot=snap))

    def mk(fid, s):
        return finding(s, fid=fid, run_id=run.id)

    store.save_findings(
        [
            mk("goog", spec(Metric.TOTAL_RETURN, comparator=Comparator.LT, threshold=-0.05)),
            mk(
                "pf",
                spec(
                    Metric.TOTAL_RETURN,
                    subject=PORTFOLIO_SUBJECT,
                    comparator=Comparator.GT,
                    threshold=0.0,
                ),
            ),
            mk("manual", spec(Metric.MANUAL)),
            mk(
                "later",
                spec(Metric.TOTAL_RETURN, horizon=60, comparator=Comparator.LT, threshold=0),
            ),
            mk(
                "nodata",
                spec(Metric.TOTAL_RETURN, subject="ZZZ", comparator=Comparator.LT, threshold=0),
            ),
            mk(
                "boom",
                spec(Metric.TOTAL_RETURN, subject="ERR", comparator=Comparator.LT, threshold=0),
            ),
        ]
    )

    def loader(symbol, start, end):
        if symbol == "ERR":
            raise RuntimeError("provider down")
        return store.prices(symbol, start, end)

    as_of = date(2026, 1, 23)
    report = score_due(store, loader, as_of, now=NOW)
    assert {o.finding_id for o in report.scored} == {"goog", "pf"}
    assert report.manual == ["manual"]
    assert report.waiting_for_data == ["nodata"]
    assert "provider down" in report.errors["boom"]
    assert store.get_outcome("goog").result is OutcomeResult.HIT
    pf = store.get_outcome("pf")
    assert pf.observed_value == pytest.approx(0.02)
    assert pf.scored_at == NOW
    # A second run does not rescore what is already scored.
    again = score_due(store, loader, as_of, now=NOW)
    assert again.scored == []


def test_compare_treats_rounding_noise_as_equal():
    from portfolio_reviewer.findings.scoring import compare

    v = 252 / 280 - 1  # -0.09999999999999998
    assert compare(v, Comparator.LE, -0.10) and not compare(v, Comparator.LT, -0.10)
    assert compare(v, Comparator.GE, -0.10) and not compare(v, Comparator.GT, -0.10)
    assert compare(-0.11, Comparator.LT, -0.10) and not compare(-0.09, Comparator.LE, -0.10)


def test_threshold_boundary_in_a_score():
    loader = Loader({"GOOG": frame(DAYS, linear(100, 95))})  # exactly -5%
    le = spec(Metric.TOTAL_RETURN, comparator=Comparator.LE, threshold=-0.05)
    lt = spec(Metric.TOTAL_RETURN, comparator=Comparator.LT, threshold=-0.05)
    assert score_finding(finding(le), loader, [], date(2026, 1, 23)).result is OutcomeResult.HIT
    assert score_finding(finding(lt), loader, [], date(2026, 1, 23)).result is OutcomeResult.MISS


# -- portfolio claims use the run's exposure weights ------------------------------


def _exposure_facts(as_of: date) -> dict:
    """The ``exposure`` section of a run's facts: a stock, a delta-adjusted put on
    it, a fund, broker cash and an option that could not be evaluated."""

    def line(key, sym, cls, mv, weight, method):
        return {
            "key": key,
            "market_symbol": sym,
            "asset_class": cls,
            "market_value_base": mv,
            "exposure_base": None if weight is None else weight * 10000,
            "weight": weight,
            "method": method,
        }

    return {
        "exposure": {
            "as_of": as_of.isoformat(),
            "net_liquidation": 10000.0,
            "positions": [
                line("A", "A", "stock", 5000.0, 0.5, "market_value"),
                line("A 260320P00090000", "A", "option", 150.0, -0.2, "delta_adjusted"),
                line("B", "B", "etf", 3000.0, 0.3, "market_value"),
                line("USD", "USD", "cash", 1750.0, 0.175, "cash"),
                line("B 260320C00060000", "B", "option", 100.0, None, "not_evaluated"),
            ],
        }
    }


def test_weights_from_facts_take_the_exposure_weights():
    w = weights_from_facts(_exposure_facts(date(2026, 1, 2)))
    assert w.as_of == date(2026, 1, 2)
    assert w.weights == pytest.approx({"A": 0.3, "B": 0.3})
    assert w.excluded == pytest.approx({"B 260320C00060000": 0.01})
    assert weights_from_facts({"exposure": None}) is None
    assert weights_from_facts({}) is None
    assert weights_from_facts({"exposure": {"as_of": "2026-01-02", "positions": []}}) is None


def test_score_due_scores_a_portfolio_claim_with_the_run_exposure_weights():
    store = Store(":memory:")
    run = store.create_run(RunKind.WEEKLY, account_id="U1", as_of=START)
    store.upsert_prices("A", frame(DAYS, linear(100, 110)), source="test")
    store.upsert_prices("B", frame(DAYS, linear(50, 45)), source="test")
    a = Instrument(symbol="A", asset_class=AssetClass.STOCK)
    b = Instrument(symbol="B", asset_class=AssetClass.ETF)
    snap = PortfolioSnapshot(
        account_id="U1",
        as_of=date(2026, 1, 2),
        source="test",
        positions=[
            Position(
                instrument=a, quantity=50, mark_price=100, market_value=5000, market_value_base=5000
            ),
            Position(
                instrument=b, quantity=60, mark_price=50, market_value=3000, market_value_base=3000
            ),
        ],
        summary=AccountSummary(net_liquidation=10000, cash=2000),
    )
    store.save_statement(BrokerStatement(snapshot=snap))
    store.save_facts(run.id, _exposure_facts(date(2026, 1, 2)))
    s = spec(Metric.TOTAL_RETURN, subject=PORTFOLIO_SUBJECT, comparator=Comparator.GT, threshold=0)
    store.save_findings([finding(s, fid="pf", run_id=run.id)])
    score_due(store, store.prices, date(2026, 1, 23), now=NOW)
    pf = store.get_outcome("pf")
    # 0.3 x +10% + 0.3 x -10% = 0; market-value weights would give +2%.
    assert pf.observed_value == pytest.approx(0.0, abs=1e-12)
    assert pf.result is OutcomeResult.MISS
    assert "B 260320C00060000" in pf.detail
