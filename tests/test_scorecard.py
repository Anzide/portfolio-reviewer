"""Scorecard aggregation and the calibration note."""

from datetime import UTC, date, datetime, timedelta

import pytest

from portfolio_reviewer.findings.models import (
    Comparator,
    Finding,
    FindingKind,
    FindingOutcome,
    FindingStatus,
    Metric,
    OutcomeResult,
    Severity,
    VerificationSpec,
)
from portfolio_reviewer.findings.scorecard import (
    build_scorecard,
    calibration_note,
    wilson_interval,
)

T0 = datetime(2026, 1, 5, 22, 0, tzinfo=UTC)
H, M, X = OutcomeResult.HIT, OutcomeResult.MISS, OutcomeResult.INCONCLUSIVE


def mk(
    fid: str,
    *,
    agent: str = "risk",
    kind: FindingKind = FindingKind.RISK,
    severity: Severity = Severity.WARNING,
    confidence: float | None = None,
    status: FindingStatus = FindingStatus.OPEN,
    dedupe_key: str | None = None,
    start: date = date(2026, 1, 5),
    horizon: int = 30,
    scorable: bool = True,
) -> Finding:
    spec = (
        VerificationSpec(
            metric=Metric.TOTAL_RETURN,
            subject="GOOG",
            comparator=Comparator.LT,
            threshold=-0.05,
            horizon_days=horizon,
            start_date=start,
            statement="GOOG falls more than 5%",
        )
        if scorable
        else None
    )
    return Finding(
        id=fid,
        run_id="r",
        created_at=T0,
        agent=agent,
        kind=kind,
        severity=severity,
        title=fid,
        body="b",
        verification=spec,
        confidence=confidence,
        status=status,
        dedupe_key=dedupe_key,
    )


def out(fid: str, result: OutcomeResult) -> FindingOutcome:
    return FindingOutcome(finding_id=fid, scored_at=T0 + timedelta(days=40), result=result)


def batch(prefix: str, hits: int, misses: int, **kw) -> tuple[list[Finding], list[FindingOutcome]]:
    fs, os_ = [], []
    for i in range(hits + misses):
        fid = f"{prefix}{i}"
        fs.append(mk(fid, **kw))
        os_.append(out(fid, H if i < hits else M))
    return fs, os_


def test_wilson_matches_reference_values():
    # Reference: statsmodels proportion_confint(method="wilson"), computed offline.
    assert wilson_interval(15, 20, 0.90) == pytest.approx((0.5677982, 0.8726228), abs=1e-6)
    assert wilson_interval(0, 20, 0.90) == pytest.approx((0.0, 0.1191578), abs=1e-6)
    assert wilson_interval(12, 25, 0.95) == pytest.approx((0.3003129, 0.6650148), abs=1e-6)
    with pytest.raises(ValueError):
        wilson_interval(3, 0)


def test_counts_rates_and_groups():
    fs, os_ = batch("r", 15, 5, agent="risk")
    fs2, os2 = batch("e", 2, 1, agent="event", kind=FindingKind.EVENT, severity=Severity.WATCH)
    pending = mk("p1")
    inconc = mk("i1")
    no_spec = mk("n1", scorable=False)
    card = build_scorecard(
        [*fs, *fs2, pending, inconc, no_spec], [*os_, *os2, out("i1", X), out("ghost", H)]
    )
    o = card.overall
    assert (o.scorable, o.pending, o.hits, o.misses, o.inconclusive, o.decided) == (
        25,
        1,
        17,
        6,
        1,
        23,
    )
    assert o.enough and o.hit_rate == pytest.approx(17 / 23)
    assert card.not_scorable == 1 and card.orphan_outcomes == 1

    risk = next(g for g in card.by_agent if g.key == "risk")
    assert risk.decided == 20 and risk.hit_rate == pytest.approx(0.75)
    assert (risk.interval_low, risk.interval_high) == pytest.approx(
        (0.5677982, 0.8726228), abs=1e-6
    )
    event = next(g for g in card.by_agent if g.key == "event")
    assert event.decided == 3 and not event.enough
    assert event.hit_rate is None and event.interval_low is None  # too few to judge
    assert [g.key for g in card.by_severity] == ["watch", "warning"]
    assert {g.key for g in card.by_kind} == {"risk", "event"}
    assert card.model_dump(mode="json")["overall"]["hits"] == 17


def test_brier_and_reliability():
    # 10 findings at confidence 0.8 (8 hit), 10 at 0.3 (6 hit).
    fs, os_ = [], []
    for i in range(10):
        fs.append(mk(f"a{i}", confidence=0.8))
        os_.append(out(f"a{i}", H if i < 8 else M))
        fs.append(mk(f"b{i}", confidence=0.3))
        os_.append(out(f"b{i}", H if i < 6 else M))
    card = build_scorecard(fs, os_, min_count=10)
    o = card.overall
    # Brier: 0.8 group 8*(0.2^2)+2*(0.8^2) = 0.32+1.28 = 1.60;
    #        0.3 group 6*(0.7^2)+4*(0.3^2) = 2.94+0.36 = 3.30; (1.60+3.30)/20 = 0.245
    assert o.brier == pytest.approx(0.245)
    assert o.mean_confidence == pytest.approx(0.55)
    assert o.hit_rate_with_confidence == pytest.approx(0.70)
    bins = {(b.low, b.high): b for b in card.reliability}
    assert bins[(0.8, 1.0)].count == 10 and bins[(0.8, 1.0)].hit_rate == pytest.approx(0.8)
    assert bins[(0.2, 0.4)].count == 10 and bins[(0.2, 0.4)].hit_rate == pytest.approx(0.6)
    assert bins[(0.0, 0.2)].count == 0 and bins[(0.0, 0.2)].hit_rate is None
    # With the default minimum of 20, a bin of 10 is too few to show a rate.
    default = build_scorecard(fs, os_)
    assert default.overall.brier == pytest.approx(0.245)  # 20 findings overall
    small = {(b.low, b.high): b for b in default.reliability}[(0.8, 1.0)]
    assert small.count == 10 and small.hit_rate is None
    assert small.mean_confidence == pytest.approx(0.8)


def test_repeats_collapse_within_shown_and_dropped_separately():
    # The critic dropped the first raise of an issue and kept the next day's. The
    # shown finding must not disappear because a dropped one came first.
    fs = [
        mk("d1", dedupe_key="k", status=FindingStatus.DROPPED_BY_CRITIC, start=date(2026, 1, 5)),
        mk("d2", dedupe_key="k", start=date(2026, 1, 6)),
    ]
    card = build_scorecard(fs, [out("d1", M), out("d2", H)], min_count=1)
    assert card.overall.scorable == 1 and card.overall.hits == 1
    assert card.dropped_by_critic.scorable == 1 and card.dropped_by_critic.misses == 1
    assert card.collapsed_repeats == 0


def test_brier_needs_min_count():
    fs, os_ = batch("a", 3, 2, confidence=0.9)
    card = build_scorecard(fs, os_)
    assert card.overall.with_confidence == 5 and card.overall.brier is None


def test_dropped_by_critic_kept_apart_and_dismissed_kept_in():
    fs, os_ = batch("d", 1, 3, status=FindingStatus.DROPPED_BY_CRITIC)
    kept = mk("k", status=FindingStatus.DISMISSED)
    card = build_scorecard([*fs, kept], [*os_, out("k", H)])
    assert card.overall.decided == 1 and card.overall.hits == 1
    assert card.dropped_by_critic.decided == 4 and card.dropped_by_critic.hits == 1


def test_repeated_claims_with_overlapping_windows_count_once():
    # The same issue raised on three consecutive days with 30-day windows, then
    # again after the first window ended.
    fs = [
        mk("d1", dedupe_key="conc:NVDA", start=date(2026, 1, 5)),
        mk("d2", dedupe_key="conc:NVDA", start=date(2026, 1, 6)),
        mk("d3", dedupe_key="conc:NVDA", start=date(2026, 1, 7)),
        mk("d4", dedupe_key="conc:NVDA", start=date(2026, 2, 4)),  # = due date of d1
    ]
    os_ = [out(f.id, H) for f in fs]
    card = build_scorecard(fs, os_, min_count=1)
    assert card.overall.decided == 2 and card.collapsed_repeats == 2
    raw = build_scorecard(fs, os_, min_count=1, collapse_repeats=False)
    assert raw.overall.decided == 4 and raw.collapsed_repeats == 0


def test_calibration_note_small_sample():
    fs, os_ = batch("a", 3, 2)
    note = calibration_note(build_scorecard(fs, os_))
    assert "5 past findings" in note and "too few" in note
    assert "%" not in note  # no rate on a small sample
    zh = calibration_note(build_scorecard(fs, os_), "zh")
    assert "样本太少" in zh
    assert calibration_note(build_scorecard([], [])).startswith("Track record: no past")


def test_calibration_note_with_rates_and_overconfidence():
    fs, os_ = batch("r", 12, 8, agent="risk", confidence=0.9)
    fs2, os2 = batch("e", 1, 1, agent="event", confidence=0.9)
    card = build_scorecard([*fs, *fs2], [*os_, *os2])
    note = calibration_note(card)
    assert "13 of 22 scored findings held (59%; 90% interval" in note
    assert "risk 12/20 (60%)" in note
    assert "event too few to judge (2)" in note
    assert "Brier score" in note and "state lower confidence" in note


def test_calibration_note_flags_many_inconclusive():
    fs, os_ = batch("r", 1, 1)
    extra = [mk(f"x{i}") for i in range(3)]
    card = build_scorecard([*fs, *extra], [*os_, *[out(f.id, X) for f in extra]])
    assert "could not be judged" in calibration_note(card)


def test_calibration_note_in_chinese_uses_the_glossary_and_full_width_separators():
    fs, os_ = batch("r", 12, 8, agent="risk", confidence=0.9)
    fs2, os2 = batch("e", 1, 1, agent="event", confidence=0.9)
    zh = calibration_note(build_scorecard([*fs, *fs2], [*os_, *os2]), "zh")
    assert "22 条已评分提醒中 13 条应验" in zh
    assert "按 agent：" in zh and "；" in zh
    assert "发现" not in zh and "成立" not in zh and "证据" not in zh
    assert "; " not in zh and "。 " not in zh
