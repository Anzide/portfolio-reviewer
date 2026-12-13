"""Deterministic housekeeping checks (wash sales, holding periods, options,
dividends, margin, cash, concentration, corporate actions).

Typical use by the engine::

    from portfolio_reviewer.analytics.housekeeping import HousekeepingContext, run_checks

    ctx = HousekeepingContext(snapshot=snap, as_of=snap.as_of, trades=trades, ...)
    report = run_checks(ctx)
    facts["housekeeping"] = report.model_dump(mode="json")
    findings = report.findings(run_id, created_at)

Every module in this package registers its checks on import;
``load_builtin_checks`` (called by ``run_checks``) imports them all.
"""

from .base import (
    REGISTRY,
    CheckFamily,
    CheckResult,
    CheckSpec,
    ClosedLot,
    DividendEvent,
    HousekeepingContext,
    HousekeepingReport,
    IdentityOverride,
    NotEvaluated,
    NotEvaluatedReason,
    Relation,
    load_builtin_checks,
    register_check,
    registered_checks,
    run_checks,
    to_finding,
)

__all__ = [
    "REGISTRY",
    "CheckFamily",
    "CheckResult",
    "CheckSpec",
    "ClosedLot",
    "DividendEvent",
    "HousekeepingContext",
    "HousekeepingReport",
    "IdentityOverride",
    "NotEvaluated",
    "NotEvaluatedReason",
    "Relation",
    "load_builtin_checks",
    "register_check",
    "registered_checks",
    "run_checks",
    "to_finding",
]
