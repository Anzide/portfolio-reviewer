"""Scorecard: how past scorable findings turned out.

Counting rules
--------------
* Only findings with a ``VerificationSpec`` count ("scorable"); the others are
  counted in ``not_scorable`` and otherwise ignored.
* A scorable finding without an outcome is **pending**. An outcome is a hit, a
  miss or inconclusive; **decided** = hits + misses. Inconclusive outcomes are
  reported but never enter a rate.
* Findings the critic dropped were never shown to the user. They are kept out
  of every group and reported on their own in ``dropped_by_critic``, which
  shows whether the critic was right to drop them. Findings the user dismissed
  stay in: dismissing a claim does not change whether it held.
* Repeated claims: with ``collapse_repeats`` on (the default), findings that
  share a ``dedupe_key`` and whose windows overlap count once (the earliest).
  The same ongoing issue raised in ten daily runs is one call, not ten.
* Small samples: below ``min_count`` decided findings a group reports its
  counts and ``enough = False``, and no hit rate, interval or Brier score.
  The default of 20 follows the hedge research ("no track record until
  N >= 20 scored claims").
* ``hit_rate`` = hits / decided, with a Wilson score interval at
  ``confidence_level`` (default 90%).
* Brier score over decided findings that carry a ``confidence``:
  ``mean((confidence - y)^2)`` with ``y = 1`` for a hit and ``0`` for a miss.
  0 is perfect; always saying 50% gives 0.25. The reliability table bins those
  findings by stated confidence (fifths of [0, 1]); a bin shows its hit rate
  only from ``min_count`` findings on.
* Repeats are collapsed within the shown findings and within the dropped ones
  separately.

The scorecard is pure: it takes findings and outcomes and returns a model.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from datetime import date

from pydantic import Field
from scipy.stats import norm

from ..i18n import Text, fmt_pct, join_sentences, tr
from ..models import Model
from .models import Finding, FindingOutcome, FindingStatus, OutcomeResult

DEFAULT_MIN_COUNT = 20
DEFAULT_CONFIDENCE_LEVEL = 0.90
_BIN_EDGES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


class GroupStats(Model):
    key: str  # agent name, kind, severity, or "all"
    scorable: int = 0  # findings with a verification spec
    pending: int = 0  # scorable, no outcome yet
    hits: int = 0
    misses: int = 0
    inconclusive: int = 0
    decided: int = 0  # hits + misses
    enough: bool = False  # decided >= min_count
    hit_rate: float | None = None  # None below min_count
    interval_low: float | None = None  # Wilson interval, None below min_count
    interval_high: float | None = None
    with_confidence: int = 0  # decided findings that stated a confidence
    brier: float | None = None  # None when with_confidence < min_count
    mean_confidence: float | None = None  # None when with_confidence < min_count
    hit_rate_with_confidence: float | None = None  # same findings as the Brier score


class ReliabilityBin(Model):
    low: float
    high: float
    count: int
    mean_confidence: float | None = None  # None when the bin is empty
    hit_rate: float | None = None  # None below min_count ("too few to judge")


class Scorecard(Model):
    min_count: int
    confidence_level: float
    overall: GroupStats
    by_agent: list[GroupStats] = Field(default_factory=list)
    by_kind: list[GroupStats] = Field(default_factory=list)
    by_severity: list[GroupStats] = Field(default_factory=list)
    dropped_by_critic: GroupStats
    reliability: list[ReliabilityBin] = Field(default_factory=list)
    not_scorable: int = 0  # findings without a verification spec
    collapsed_repeats: int = 0  # repeated claims counted once
    orphan_outcomes: int = 0  # outcomes whose finding was not passed in


def wilson_interval(
    hits: int, n: int, confidence_level: float = DEFAULT_CONFIDENCE_LEVEL
) -> tuple[float, float]:
    """Wilson score interval ``(low, high)`` for ``hits`` successes in ``n`` trials."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= hits <= n:
        raise ValueError("hits must be between 0 and n")
    z = float(norm.ppf(0.5 + confidence_level / 2))
    p = hits / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def build_scorecard(
    findings: Iterable[Finding],
    outcomes: Iterable[FindingOutcome],
    *,
    min_count: int = DEFAULT_MIN_COUNT,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    collapse_repeats: bool = True,
) -> Scorecard:
    """Aggregate outcomes by agent, kind and severity (see module docstring)."""
    if min_count < 1:
        raise ValueError("min_count must be at least 1")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")
    all_findings = list(findings)
    by_id = {f.id: f for f in all_findings}
    outcome_of: dict[str, FindingOutcome] = {}
    orphans = 0
    for o in outcomes:
        if o.finding_id in by_id:
            outcome_of[o.finding_id] = o
        else:
            orphans += 1

    scorable = [f for f in all_findings if f.verification is not None]
    not_scorable = len(all_findings) - len(scorable)
    shown = [f for f in scorable if f.status is not FindingStatus.DROPPED_BY_CRITIC]
    dropped = [f for f in scorable if f.status is FindingStatus.DROPPED_BY_CRITIC]
    collapsed = 0
    if collapse_repeats:
        # Separately, so a dropped first raise never hides the shown repeat.
        shown, collapsed_shown = _collapse(shown)
        dropped, collapsed_dropped = _collapse(dropped)
        collapsed = collapsed_shown + collapsed_dropped

    def stats(key: str, group: Sequence[Finding]) -> GroupStats:
        return _stats(key, group, outcome_of, min_count, confidence_level)

    def grouped(key_of: Callable[[Finding], str]) -> list[GroupStats]:
        groups: dict[str, list[Finding]] = defaultdict(list)
        for f in shown:
            groups[key_of(f)].append(f)
        return [stats(k, groups[k]) for k in sorted(groups)]

    return Scorecard(
        min_count=min_count,
        confidence_level=confidence_level,
        overall=stats("all", shown),
        by_agent=grouped(lambda f: f.agent),
        by_kind=grouped(lambda f: f.kind.value),
        by_severity=sorted(
            grouped(lambda f: f.severity.value), key=lambda g: _severity_rank(g.key)
        ),
        dropped_by_critic=stats(FindingStatus.DROPPED_BY_CRITIC.value, dropped),
        reliability=_reliability(shown, outcome_of, min_count),
        not_scorable=not_scorable,
        collapsed_repeats=collapsed,
        orphan_outcomes=orphans,
    )


def _severity_rank(value: str) -> int:
    order = ["info", "watch", "warning", "critical"]
    return order.index(value) if value in order else len(order)


def _collapse(findings: Sequence[Finding]) -> tuple[list[Finding], int]:
    """Keep one finding per run of overlapping windows within each dedupe_key."""
    keep: list[Finding] = []
    by_key: dict[str, list[Finding]] = defaultdict(list)
    for f in findings:
        if f.dedupe_key:
            by_key[f.dedupe_key].append(f)
        else:
            keep.append(f)
    dropped = 0
    for group in by_key.values():
        specs = [(f.verification, f) for f in group if f.verification is not None]
        specs.sort(key=lambda sf: (sf[0].start_date, sf[1].created_at, sf[1].id))
        last_due: date | None = None
        for spec, f in specs:
            if last_due is None or spec.start_date >= last_due:
                keep.append(f)
                last_due = spec.due_date
            else:
                dropped += 1
    return keep, dropped


def _stats(
    key: str,
    group: Sequence[Finding],
    outcome_of: dict[str, FindingOutcome],
    min_count: int,
    confidence_level: float,
) -> GroupStats:
    s = GroupStats(key=key, scorable=len(group))
    pairs: list[tuple[float, int]] = []
    for f in group:
        o = outcome_of.get(f.id)
        if o is None:
            s.pending += 1
            continue
        if o.result is OutcomeResult.INCONCLUSIVE:
            s.inconclusive += 1
            continue
        y = 1 if o.result is OutcomeResult.HIT else 0
        s.hits += y
        s.misses += 1 - y
        if f.confidence is not None:
            pairs.append((f.confidence, y))
    s.decided = s.hits + s.misses
    s.with_confidence = len(pairs)
    s.enough = s.decided >= min_count
    if s.enough:
        s.hit_rate = s.hits / s.decided
        s.interval_low, s.interval_high = wilson_interval(s.hits, s.decided, confidence_level)
    if len(pairs) >= min_count:
        s.brier = sum((c - y) ** 2 for c, y in pairs) / len(pairs)
        s.mean_confidence = sum(c for c, _ in pairs) / len(pairs)
        s.hit_rate_with_confidence = sum(y for _, y in pairs) / len(pairs)
    return s


def _reliability(
    group: Sequence[Finding], outcome_of: dict[str, FindingOutcome], min_count: int
) -> list[ReliabilityBin]:
    bins: list[list[tuple[float, int]]] = [[] for _ in range(len(_BIN_EDGES) - 1)]
    for f in group:
        o = outcome_of.get(f.id)
        if f.confidence is None or o is None or o.result is OutcomeResult.INCONCLUSIVE:
            continue
        i = min(int(f.confidence * 5), 4)  # [0,0.2) ... [0.8,1.0]
        bins[i].append((f.confidence, 1 if o.result is OutcomeResult.HIT else 0))
    out = []
    for i, b in enumerate(bins):
        out.append(
            ReliabilityBin(
                low=_BIN_EDGES[i],
                high=_BIN_EDGES[i + 1],
                count=len(b),
                mean_confidence=sum(c for c, _ in b) / len(b) if b else None,
                hit_rate=sum(y for _, y in b) / len(b) if len(b) >= min_count else None,
            )
        )
    return out


# -- calibration note for the next review ---------------------------------------

MESSAGES: dict[str, Text] = {
    "none": {
        "en": "Track record: no past finding has been scored yet.",
        "zh": "过往记录：还没有已评分的提醒。",
    },
    "too_few": {
        "en": "Track record: {decided} past findings have been scored ({hits} held, {misses} "
        "did not). Fewer than {min} is too few to judge, so do not change your confidence "
        "because of it.",
        "zh": "过往记录：已有 {decided} 条提醒完成评分（{hits} 条应验，{misses} 条未应验）。"
        "少于 {min} 条，样本太少，无法判断，不要因此调整你的置信度。",
    },
    "overall": {
        "en": "Track record: {hits} of {decided} scored findings held ({rate}; {cl} interval "
        "{low} to {high}).",
        "zh": "过往记录：{decided} 条已评分提醒中 {hits} 条应验"
        "（{rate}；{cl} 区间 {low} 至 {high}）。",
    },
    "group_rate": {
        "en": "{key} {hits}/{decided} ({rate})",
        "zh": "{key} {hits}/{decided}（{rate}）",
    },
    "group_few": {
        "en": "{key} too few to judge ({decided})",
        "zh": "{key} 样本太少（{decided} 条）",
    },
    "item_sep": {"en": "; ", "zh": "；"},
    "by_agent": {"en": "By agent: {items}.", "zh": "按 agent：{items}。"},
    "by_kind": {"en": "By kind: {items}.", "zh": "按类别：{items}。"},
    "brier": {
        "en": "Brier score {brier} over {n} findings that stated a confidence (lower is "
        "better; always saying 50% gives 0.25). Stated confidence averaged {conf}; {rate} "
        "of those findings held.",
        "zh": "{n} 条给出置信度的提醒，Brier 分数 {brier}（越低越好；总说 50% 得 0.25）。"
        "平均置信度 {conf}，实际应验 {rate}。",
    },
    "overconfident": {
        "en": "Confidence has run higher than outcomes: state lower confidence unless the "
        "evidence is strong.",
        "zh": "置信度一直高于实际结果：除非依据充分，请给出更低的置信度。",
    },
    "underconfident": {
        "en": "Outcomes have run higher than stated confidence: you may state somewhat higher "
        "confidence when the evidence supports it.",
        "zh": "实际结果一直高于所给置信度：依据支持时可以适当提高置信度。",
    },
    "inconclusive": {
        "en": "{n} scored findings could not be judged for lack of data; write claims about "
        "symbols with stored prices and with a comparator and threshold.",
        "zh": "{n} 条提醒因缺少数据无法判定；请针对有价格数据的代码写判断，并给出比较方向和阈值。",
    },
    "dropped": {
        "en": "Findings dropped by the critic: {hits} of {decided} held.",
        "zh": "被复核否决的提醒：{decided} 条中 {hits} 条应验。",
    },
}


def calibration_note(
    scorecard: Scorecard, lang: str = "en", *, calibration_gap: float = 0.10
) -> str:
    """A few sentences on the track record, for the agents' next prompt.

    Rates appear only for groups with enough decided findings. A confidence
    hint is added when the mean stated confidence and the observed hit rate of
    the same findings differ by more than ``calibration_gap``."""
    o = scorecard.overall
    if o.decided == 0 and o.inconclusive == 0:
        return tr(MESSAGES["none"], lang)
    lines: list[str] = []
    if not o.enough:
        lines.append(
            tr(
                MESSAGES["too_few"],
                lang,
                decided=o.decided,
                hits=o.hits,
                misses=o.misses,
                min=scorecard.min_count,
            )
        )
    else:
        assert o.hit_rate is not None and o.interval_low is not None
        assert o.interval_high is not None
        lines.append(
            tr(
                MESSAGES["overall"],
                lang,
                hits=o.hits,
                decided=o.decided,
                rate=fmt_pct(o.hit_rate, 0),
                cl=fmt_pct(scorecard.confidence_level, 0),
                low=fmt_pct(o.interval_low, 0),
                high=fmt_pct(o.interval_high, 0),
            )
        )
        for msg_key, groups in (("by_agent", scorecard.by_agent), ("by_kind", scorecard.by_kind)):
            items = [_group_text(g, lang) for g in groups if g.decided > 0]
            if items:
                lines.append(
                    tr(MESSAGES[msg_key], lang, items=tr(MESSAGES["item_sep"], lang).join(items))
                )
    if o.brier is not None:
        assert o.mean_confidence is not None and o.hit_rate_with_confidence is not None
        lines.append(
            tr(
                MESSAGES["brier"],
                lang,
                brier=f"{o.brier:.3f}",
                n=o.with_confidence,
                conf=fmt_pct(o.mean_confidence, 0),
                rate=fmt_pct(o.hit_rate_with_confidence, 0),
            )
        )
        gap = o.mean_confidence - o.hit_rate_with_confidence
        if gap > calibration_gap:
            lines.append(tr(MESSAGES["overconfident"], lang))
        elif gap < -calibration_gap:
            lines.append(tr(MESSAGES["underconfident"], lang))
    scored = o.decided + o.inconclusive
    if o.inconclusive and o.inconclusive * 4 > scored:
        lines.append(tr(MESSAGES["inconclusive"], lang, n=o.inconclusive))
    d = scorecard.dropped_by_critic
    if d.enough:
        lines.append(tr(MESSAGES["dropped"], lang, hits=d.hits, decided=d.decided))
    return join_sentences(lines, lang)


def _group_text(g: GroupStats, lang: str) -> str:
    if g.enough and g.hit_rate is not None:
        return tr(
            MESSAGES["group_rate"],
            lang,
            key=g.key,
            hits=g.hits,
            decided=g.decided,
            rate=fmt_pct(g.hit_rate, 0),
        )
    return tr(MESSAGES["group_few"], lang, key=g.key, decided=g.decided)


__all__ = [
    "DEFAULT_CONFIDENCE_LEVEL",
    "DEFAULT_MIN_COUNT",
    "GroupStats",
    "ReliabilityBin",
    "Scorecard",
    "build_scorecard",
    "calibration_note",
    "wilson_interval",
]
