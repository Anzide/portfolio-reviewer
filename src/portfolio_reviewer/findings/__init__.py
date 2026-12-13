"""Findings: the output format of every agent and rule check, their
retrospective scoring and the scorecard built from the scores.

``models`` holds the data types; ``scoring`` decides whether a due claim held;
``scorecard`` aggregates outcomes and writes the calibration note for the
next review.
"""

from .scorecard import (
    GroupStats,
    ReliabilityBin,
    Scorecard,
    build_scorecard,
    calibration_note,
    wilson_interval,
)
from .scoring import (
    AttemptStatus,
    PortfolioWeights,
    PriceLoader,
    ScoreAttempt,
    ScoringParams,
    ScoringReport,
    evaluate_finding,
    is_due,
    score_due,
    score_finding,
    weights_from_facts,
    weights_from_snapshot,
)

__all__ = [
    "AttemptStatus",
    "GroupStats",
    "PortfolioWeights",
    "PriceLoader",
    "ReliabilityBin",
    "ScoreAttempt",
    "Scorecard",
    "ScoringParams",
    "ScoringReport",
    "build_scorecard",
    "calibration_note",
    "evaluate_finding",
    "is_due",
    "score_due",
    "score_finding",
    "weights_from_facts",
    "weights_from_snapshot",
    "wilson_interval",
]
