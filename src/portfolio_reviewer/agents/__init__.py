"""Agent roles, prompts, the evidence validator and the review pipeline.

Agents never call tools and never compute numbers: they read a fact sheet
prepared by code (``factsheet``), return structured draft findings
(``roles``), and everything they claim is checked by ``validate`` before the
``pipeline`` hands the run's findings and front page back to the engine.
"""

from .factsheet import (
    AgentDocument,
    FactIndex,
    FactSheet,
    Pick,
    SheetGroup,
    SheetLimits,
    build_fact_sheet,
    build_role_sheet,
    documents_from_facts,
    redact_facts,
)
from .pipeline import (
    FALLBACK_REASONS,
    FallbackReason,
    PipelineResult,
    RejectedDraft,
    fallback_report,
    order_by_severity,
    rank_findings,
    run_agents,
)
from .roles import (
    ROLES,
    SPECIALISTS,
    CriticOutput,
    DraftFinding,
    EditorOutput,
    RoleName,
    RoleSpec,
    SpecialistOutput,
    ThesisOutput,
    new_material,
    skip_reason,
    specialists_for,
)
from .validate import (
    RULES_AGENT,
    ValidationContext,
    ValidationOutcome,
    validate_draft,
    validate_finding,
)

__all__ = [
    "FALLBACK_REASONS",
    "ROLES",
    "RULES_AGENT",
    "SPECIALISTS",
    "AgentDocument",
    "CriticOutput",
    "DraftFinding",
    "EditorOutput",
    "FactIndex",
    "FactSheet",
    "FallbackReason",
    "Pick",
    "PipelineResult",
    "RejectedDraft",
    "RoleName",
    "RoleSpec",
    "SheetGroup",
    "SheetLimits",
    "SpecialistOutput",
    "ThesisOutput",
    "ValidationContext",
    "ValidationOutcome",
    "build_fact_sheet",
    "build_role_sheet",
    "documents_from_facts",
    "fallback_report",
    "new_material",
    "order_by_severity",
    "rank_findings",
    "redact_facts",
    "run_agents",
    "skip_reason",
    "specialists_for",
    "validate_draft",
    "validate_finding",
]
