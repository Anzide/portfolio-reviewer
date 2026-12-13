"""The review pipeline: specialists in parallel, then the critic, then the editor.

1. **Gate.** A daily review calls a model only when there is new material
   (``roles.new_material``); otherwise it returns the code-written report with
   no model call. A run without an LLM service does the same. A specialist
   with nothing to read is skipped (``roles.skip_reason``); the hedge role is
   also skipped when every suggestion is in its cool-down period.
2. **Specialists** run concurrently (the service limits parallel calls per
   backend). Each sees its own prioritized fact sheet
   (``factsheet.build_role_sheet``; money-redacted unless
   ``config.llm.share_dollar_amounts``) and, where relevant, the document
   excerpts. Their drafts go through the validator; rejected drafts are
   recorded, never shown. Accepted drafts of one agent that share a
   ``dedupe_key`` are merged (the best-supported one stays) and each agent
   keeps at most :data:`MAX_FINDINGS_PER_ROLE`, most severe first.
3. **Critic.** Accepted agent findings are grouped by the vendor that wrote
   them and each group is reviewed in one call that avoids that vendor
   (``avoid_vendor``) when ``config.llm.critic_prefers_other_vendor`` is on.
   When only the same vendor was available the report says so
   (``critic_same_vendor``). Dropped findings are kept with status
   ``dropped_by_critic`` so the scorecard can tell whether the critic was right.
   A critic reason with numbers the critic was not shown is replaced by a note.
   The critic and the editor read each finding inside ``<finding>`` tags as data.
4. **Editor** ranks rule findings and surviving agent findings together and
   writes the headline and summary. A headline or summary with numbers that
   are not in the facts is replaced by the code-written one.

One failed agent never fails the run: the error goes into
``ReviewReport.agent_errors`` and the pipeline continues. Finding ids are
derived from the run id, the agent and the draft's position, so a run is
reproducible; ``dedupe_key`` is ``agent:kind:topic:subject`` and stays the
same across runs for the same ongoing issue.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field, ValidationError

from ..config import Config
from ..findings.models import Evidence, EvidenceKind, Finding, FindingStatus, Severity
from ..i18n import Text, tr
from ..jobs import StageStatus
from ..llm.base import LLMError, LLMResult, Vendor
from ..llm.service import NoBackendAvailable
from ..models import Model
from ..review.models import ReviewFacts, ReviewReport
from ..store.db import RunKind
from ..thesis.models import ConditionCheck, ThesisCheck
from .factsheet import (
    HIDDEN_TEXT,
    AgentDocument,
    FactIndex,
    NumberSet,
    Redaction,
    build_fact_sheet,
    build_role_sheet,
    documents_from_facts,
    extract_numbers,
    facts_data,
    redact_facts,
    render_documents,
    scrub_text,
)
from .prompts import (
    critic_user_prompt,
    editor_user_prompt,
    specialist_user_prompt,
    system_prompt,
)
from .roles import (
    ROLES,
    CriticDecision,
    CriticOutput,
    CriticVerdict,
    DraftFinding,
    EditorOutput,
    RoleName,
    RoleSpec,
    ThesisOutput,
    ThesisVerdictDraft,
    allows_web_search,
    known_thesis_symbols,
    new_material,
    skip_reason,
    specialists_for,
)
from .validate import (
    RULES_AGENT,
    ValidationContext,
    resolve_evidence,
    unverified_numbers,
    validate_draft,
)

log = logging.getLogger(__name__)

THESIS_AGENT = RoleName.THESIS.value

MESSAGES: dict[str, Text] = {
    "headline.none": {
        "en": "No alerts in this review.",
        "zh": "本次复盘没有需要关注的提醒。",
    },
    "headline.top": {
        "en": "{count} alerts; the most serious: {title}",
        "zh": "共 {count} 条提醒，最需要关注的是：{title}",
    },
    "headline.one": {
        "en": "One alert: {title}",
        "zh": "1 条提醒：{title}",
    },
    "summary.counts": {
        "en": "This review has {count} alerts: {parts}.",
        "zh": "本次复盘共有 {count} 条提醒：{parts}。",
    },
    "summary.none": {
        "en": "The rule checks found nothing that needs attention.",
        "zh": "规则检查没有发现需要关注的问题。",
    },
    "summary.top": {"en": "Most important:", "zh": "重点提醒："},
    # Why no model wrote the summary (fallback_report ``reason``).
    "reason.no_backend": {
        "en": "No usable LLM backend was available, so this summary was written by code "
        "from the rule checks.",
        "zh": "没有可用的模型后端，这份摘要由代码根据规则检查结果生成。",
    },
    "reason.disabled": {
        "en": "Models were switched off for this run, so this summary was written by code "
        "from the rule checks.",
        "zh": "本次复盘关闭了模型，这份摘要由代码根据规则检查结果生成。",
    },
    "reason.nothing_new": {
        "en": "Nothing new since the last review: no new events at medium severity or above and "
        "no triggered thesis conditions, so no agent was run.",
        "zh": "自上次复盘以来没有新情况：没有中等及以上级别的新事件，也没有触发的投资逻辑条件，"
        "因此没有运行 agent。",
    },
    "reason.all_failed": {
        "en": "Every agent failed in this run, so this summary was written by code from the "
        "rule checks.",
        "zh": "本次复盘中所有 agent 都失败了，这份摘要由代码根据规则检查结果生成。",
    },
    "reason.editor": {
        "en": "This summary was written by code.",
        "zh": "这份摘要由代码生成。",
    },
    "severity.critical": {"en": "{n} critical", "zh": "严重 {n} 条"},
    "severity.warning": {"en": "{n} warning", "zh": "警告 {n} 条"},
    "severity.watch": {"en": "{n} watch", "zh": "关注 {n} 条"},
    "severity.info": {"en": "{n} info", "zh": "提示 {n} 条"},
    "list_sep": {"en": ", ", "zh": "，"},
    "critic.missing": {
        "en": "The critic returned no verdict for this alert.",
        "zh": "复核没有对这条提醒给出意见。",
    },
    "rejected.duplicate": {
        "en": "Same issue as another alert from this agent in this run ({title}); the "
        "better-supported one was kept.",
        "zh": "与这个 agent 在本次复盘中的另一条提醒是同一问题（{title}），"
        "已保留依据更充分的那一条。",
    },
    "rejected.cap": {
        "en": "This agent returned more than {n} alerts; only the {n} most severe were kept.",
        "zh": "这个 agent 返回的提醒超过 {n} 条，只保留了最严重的 {n} 条。",
    },
    "critic.numbers": {
        "en": "The critic's reason used numbers not found in the facts ({numbers}), so it is "
        "not shown.",
        "zh": "复核的理由使用了数据中没有的数字（{numbers}），因此不显示。",
    },
    "critic.failed": {
        "en": "Not reviewed: the critic could not run.",
        "zh": "未经复核：复核无法运行。",
    },
    "editor.numbers": {
        "en": "The editor's summary used numbers not found in the facts ({numbers}); a "
        "summary written by code is shown instead.",
        "zh": "汇总使用了数据中没有的数字（{numbers}），已改为显示代码生成的摘要。",
    },
    "editor.no_ids": {
        "en": "The editor chose no valid alerts; alerts are ordered by severity.",
        "zh": "汇总没有选出有效的提醒，已按严重程度排序。",
    },
    "skipped.no_data": {
        "en": "No data for this agent in this run.",
        "zh": "本次复盘没有这个 agent 需要的数据。",
    },
    "skipped.no_suggestions": {
        "en": "No hedge suggestion was computed in this run.",
        "zh": "本次复盘没有计算出对冲方案。",
    },
    "skipped.cooldown": {
        "en": "Every hedge suggestion is in its cool-down period: it was shown recently and "
        "its severity has not risen enough to show it again.",
        "zh": "所有对冲方案都在冷却期内：最近已经展示过，严重程度也没有升高到需要再次展示。",
    },
    "internal_error": {
        "en": "The agent stopped with an internal error ({kind}).",
        "zh": "agent 因内部错误停止（{kind}）。",
    },
    "progress.start": {"en": "running", "zh": "运行中"},
    "progress.done": {"en": "alerts: {n}", "zh": "{n} 条提醒"},
    "progress.skipped": {"en": "skipped: {reason}", "zh": "已跳过：{reason}"},
    "thesis.verdict_dropped": {
        "en": "Thesis verdict for {symbol} was not used: {why}",
        "zh": "{symbol} 的投资逻辑判断未被采用：{why}",
    },
    "thesis.unknown_symbol": {
        "en": "no thesis is recorded for this symbol.",
        "zh": "该代码没有记录投资逻辑。",
    },
    "thesis.no_evidence": {
        "en": "none of its evidence could be found.",
        "zh": "其依据都找不到。",
    },
    "thesis.numbers": {
        "en": "its rationale uses numbers not in the facts ({numbers}).",
        "zh": "其理由使用了数据中没有的数字（{numbers}）。",
    },
}

# Why a run's summary was written by code (``fallback_report``). Old names are
# still accepted: "no_llm" = "no_backend", "daily_quiet" = "nothing_new".
FallbackReason = Literal["no_backend", "disabled", "nothing_new", "all_failed", "editor"]
FALLBACK_REASONS: tuple[str, ...] = (
    "no_backend",
    "disabled",
    "nothing_new",
    "all_failed",
    "editor",
)
_REASON_ALIASES = {"no_llm": "no_backend", "daily_quiet": "nothing_new"}

_KIND_ORDER = ["thesis", "event", "risk", "stress", "exposure", "hedge", "housekeeping"]

# At most this many alerts per agent per run (the most severe are kept); a
# judgment call that keeps one agent from filling the page.
MAX_FINDINGS_PER_ROLE = 8

Progress = Callable[[str, StageStatus, str], None]


class StructuredLLM(Protocol):
    """What the pipeline needs from ``llm.service.LLMService``."""

    async def run_structured(
        self,
        agent: str,
        system_prompt: str,
        user_prompt: str,
        output_model: type[Any],
        *,
        allow_web_search: bool = False,
        avoid_vendor: Vendor | str | None = None,
        run_id: str | None = None,
    ) -> tuple[Any, LLMResult]: ...


class RejectedDraft(Model):
    agent: str
    title: str
    reason: str  # user-facing, run language


class PipelineResult(Model):
    findings: list[Finding]  # rule findings and agent findings, ranked; dropped ones included
    report: ReviewReport
    thesis_checks: list[ThesisCheck] = Field(default_factory=list)  # checked_by = "thesis"
    rejected: list[RejectedDraft] = Field(default_factory=list)  # drafts the validator refused
    validation_notes: dict[str, list[str]] = Field(default_factory=dict)  # finding id -> notes
    thesis_notes: list[str] = Field(default_factory=list)  # thesis verdicts that were not used
    skipped_roles: dict[str, str] = Field(default_factory=dict)  # role -> why it did not run
    model_calls: int = 0


# -- deterministic ordering and the code-written report ------------------------------


def _sort_key(f: Finding) -> tuple[int, int, int, str, str]:
    kind_rank = _KIND_ORDER.index(f.kind.value) if f.kind.value in _KIND_ORDER else len(_KIND_ORDER)
    return (-f.severity.rank, 0 if f.agent == RULES_AGENT else 1, kind_rank, f.title, f.id)


def order_by_severity(findings: Sequence[Finding]) -> list[Finding]:
    """Severity first (critical on top), then rule findings, then kind, title and id."""
    return sorted(findings, key=_sort_key)


def _severity_parts(findings: Sequence[Finding], lang: str) -> str:
    parts = []
    for sev in (Severity.CRITICAL, Severity.WARNING, Severity.WATCH, Severity.INFO):
        n = sum(1 for f in findings if f.severity is sev)
        if n:
            parts.append(tr(MESSAGES[f"severity.{sev.value}"], lang, n=n))
    return tr(MESSAGES["list_sep"], lang).join(parts)


def _template_text(
    ordered: Sequence[Finding], lang: str, reason: str | None, max_top: int
) -> tuple[str, str]:
    if not ordered:
        headline = tr(MESSAGES["headline.none"], lang)
        summary_lines = [tr(MESSAGES["summary.none"], lang)]
    else:
        top = ordered[0]
        if len(ordered) == 1:
            headline = tr(MESSAGES["headline.one"], lang, title=top.title)
        else:
            headline = tr(MESSAGES["headline.top"], lang, count=len(ordered), title=top.title)
        summary_lines = [
            tr(
                MESSAGES["summary.counts"],
                lang,
                count=len(ordered),
                parts=_severity_parts(ordered, lang),
            ),
            "",
            tr(MESSAGES["summary.top"], lang),
            *[f"- {f.title}" for f in ordered[:max_top]],
        ]
    if reason:
        summary_lines += ["", tr(MESSAGES[f"reason.{reason}"], lang)]
    return headline, "\n".join(summary_lines)


def fallback_report(
    facts: ReviewFacts,
    rule_findings: Sequence[Finding],
    lang: str,
    reason: FallbackReason | str | None = "no_backend",
    *,
    max_top: int = 5,
    generated_at: datetime | None = None,
) -> ReviewReport:
    """The front page for a run without usable model output: findings ordered
    by severity and a template summary in ``lang``.

    ``reason`` adds one sentence that says truthfully why no model wrote it:
    ``"no_backend"`` (no usable LLM backend), ``"disabled"`` (models switched
    off for this run), ``"nothing_new"`` (a daily check with nothing new),
    ``"all_failed"`` (every agent failed), ``"editor"`` (the editor's text was
    replaced) or ``None`` (no sentence)."""
    if reason is not None:
        reason = _REASON_ALIASES.get(reason, reason)
        if reason not in FALLBACK_REASONS:
            raise ValueError(f"unknown fallback reason {reason!r}")
    ordered = order_by_severity(
        [f for f in rule_findings if f.status is not FindingStatus.DROPPED_BY_CRITIC]
    )
    headline, summary = _template_text(ordered, lang, reason, max_top)
    return ReviewReport(
        run_id=facts.run_id,
        generated_at=generated_at or facts.generated_at,
        language=lang,
        headline=headline,
        summary=summary,
        top_finding_ids=[f.id for f in ordered[:max_top]],
        llm_used=False,
        findings_total=len(rule_findings),
    )


def rank_findings(findings: Sequence[Finding], first_ids: Sequence[str] = ()) -> list[Finding]:
    """Findings with ``rank`` set: shown ones ranked (``first_ids`` first, in
    that order, the rest by :func:`order_by_severity`), then the ones the
    critic dropped, without a rank."""
    shown = [f for f in findings if f.status is not FindingStatus.DROPPED_BY_CRITIC]
    dropped = [f for f in findings if f.status is FindingStatus.DROPPED_BY_CRITIC]
    by_id = {f.id: f for f in shown}
    head = [by_id[i] for i in first_ids if i in by_id]
    rest = order_by_severity([f for f in shown if f.id not in set(first_ids)])
    out = [f.model_copy(update={"rank": n}) for n, f in enumerate([*head, *rest], start=1)]
    return out + [f.model_copy(update={"rank": None}) for f in order_by_severity(dropped)]


# -- helpers -------------------------------------------------------------------------


def _finding_id(run_id: str, agent: str, index: int | str) -> str:
    return hashlib.sha1(f"{run_id}:{agent}:{index}".encode()).hexdigest()[:16]


def dedupe_key(agent: str, draft: DraftFinding, evidence: Sequence[Evidence]) -> str:
    """``agent:kind:topic:subject``; the subject is the first resolved event id,
    else the sorted instrument keys, else ``PORTFOLIO``."""
    events = sorted(e.ref for e in evidence if e.kind is EvidenceKind.EVENT and e.resolved)
    if events:
        subject = f"event={events[0]}"
    else:
        keys = sorted({k.strip().upper() for k in draft.instrument_keys if k.strip()})
        subject = "+".join(keys) if keys else "PORTFOLIO"
    return f"{agent}:{draft.kind.value}:{draft.topic.value}:{subject}"


def _error_text(exc: BaseException, lang: str) -> str:
    if isinstance(exc, LLMError):
        return str(exc)
    return tr(MESSAGES["internal_error"], lang, kind=type(exc).__name__)


@dataclass(frozen=True)
class _ModelView:
    """How findings are shown to the critic and the editor. With redaction on,
    code-written text loses its money amounts and quantities, and fact
    evidence shows the value of the redacted facts (a hidden field shows
    ``[amount hidden]``), so the user's amounts never reach a model through
    rule findings or through a path an agent guessed."""

    hidden: tuple[float, ...] = ()
    index: FactIndex | None = None  # the redacted facts; None = no redaction
    quantities: tuple[float, ...] = ()  # hidden share and contract counts
    ratios: tuple[float, ...] = ()  # hidden account-scaled ratios
    event_titles: dict[str, str] = field(default_factory=dict)  # id -> redacted title

    @classmethod
    def of(cls, redaction: Redaction | None) -> _ModelView:
        if redaction is None:
            return cls()
        titles: dict[str, str] = {}
        events = redaction.data.get("events") or {}
        for bucket in ("upcoming", "recent", "next_dates"):
            for event in events.get(bucket) or []:
                if isinstance(event, dict) and event.get("id"):
                    titles[str(event["id"])] = str(event.get("title") or "")
        return cls(
            tuple(redaction.hidden),
            FactIndex(redaction.data),
            tuple(redaction.quantities),
            tuple(redaction.ratios),
            titles,
        )

    def scrub(self, value: str, *, code_written: bool) -> str:
        return scrub_text(
            value,
            self.hidden,
            currency=code_written,
            quantities=self.quantities,
            ratios=self.ratios,
        )

    def finding(self, f: Finding) -> Finding:
        if self.index is None:
            return f
        rule = f.agent == RULES_AGENT

        def text(value: str | None) -> str | None:
            return self.scrub(value, code_written=rule) if value else value

        return f.model_copy(
            update={
                "title": text(f.title) or "",
                "body": text(f.body) or "",
                "suggested_action": text(f.suggested_action),
                "evidence": [self._evidence(e) for e in f.evidence],
            }
        )

    def _evidence(self, e: Evidence) -> Evidence:
        assert self.index is not None
        if e.value is None:
            return e
        if e.kind is EvidenceKind.FACT:
            if not e.resolved:
                return e.model_copy(update={"value": None})
            hit = self.index.resolve(e.ref)
            return e.model_copy(update={"value": hit.display if hit.found else HIDDEN_TEXT})
        if e.kind is EvidenceKind.EVENT and e.ref in self.event_titles:
            # The title as the redacted facts show it (an expiry title loses its count).
            return e.model_copy(update={"value": self.event_titles[e.ref]})
        return e.model_copy(update={"value": self.scrub(e.value, code_written=False)})

    def title(self, f: Finding) -> str:
        return self.finding(f).title


@dataclass
class _Specialist:
    spec: RoleSpec
    result: LLMResult | None = None
    output: BaseModel | None = None
    error: BaseException | None = None
    ctx: ValidationContext | None = None


@dataclass
class _State:
    lang: str
    run_id: str
    created_at: datetime
    progress: Progress | None
    calls: int = 0
    backends: list[str] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)
    no_backend: dict[str, bool] = field(default_factory=dict)

    def report_progress(self, role: str, status: StageStatus, message: str) -> None:
        if self.progress is not None:
            self.progress(f"agent:{role}", status, message)

    def used(self, result: LLMResult) -> None:
        if result.backend not in self.backends:
            self.backends.append(result.backend)


async def _call(
    state: _State,
    llm: StructuredLLM,
    spec: RoleSpec,
    system: str,
    user: str,
    *,
    web: bool = False,
    avoid_vendor: Vendor | None = None,
) -> tuple[Any, LLMResult]:
    state.calls += 1
    output, result = await llm.run_structured(
        spec.name,
        system,
        user,
        spec.output_model,
        allow_web_search=web,
        avoid_vendor=avoid_vendor,
        run_id=state.run_id,
    )
    state.used(result)
    return output, result


# -- the pipeline --------------------------------------------------------------------


async def run_agents(
    facts: ReviewFacts,
    *,
    kind: str,
    llm: StructuredLLM | None,
    config: Config,
    rule_findings: Sequence[Finding],
    documents: Sequence[AgentDocument],
    run_id: str,
    created_at: datetime,
    progress: Progress | None = None,
    since: datetime | None = None,
    llm_off_reason: FallbackReason = "no_backend",
) -> PipelineResult:
    """Run the agents of a ``kind`` review (a ``RunKind`` value) over ``facts``.

    ``llm`` is the ``LLMService`` (``None`` = no model call: code-written
    report, whose summary gives ``llm_off_reason``: ``"no_backend"`` when no
    backend is usable, ``"disabled"`` when models were switched off for this
    run). ``documents`` are extra fetched excerpts; excerpts attached to the
    events in ``facts`` are added automatically. ``since`` is the boundary of
    the daily gate: when the previous review that finished (status ok or
    partial) ended, or when it started if it has no finish time (``None`` = no
    such review). ``progress`` receives ``("agent:<role>", status, message)``
    per agent."""
    if RunKind(kind) is RunKind.SCORING:
        raise ValueError("a scoring run has no agents")
    lang = facts.language
    max_top = config.review.max_findings_in_summary
    rules = list(rule_findings)
    data = facts_data(facts, config.review)
    state = _State(lang=lang, run_id=run_id, created_at=created_at, progress=progress)

    def quiet(reason: FallbackReason, skipped: dict[str, str] | None = None) -> PipelineResult:
        report = fallback_report(
            facts, rules, lang, reason=reason, max_top=max_top, generated_at=created_at
        )
        return PipelineResult(
            findings=rank_findings(rules, report.top_finding_ids),
            report=report,
            skipped_roles=skipped or {},
        )

    specs = specialists_for(kind)
    if llm is None:
        return quiet(llm_off_reason)
    if RunKind(kind) is RunKind.DAILY and not new_material(data, since):
        return quiet("nothing_new")

    skipped: dict[str, str] = {}
    runnable: list[RoleSpec] = []
    for spec in specs:
        why = skip_reason(spec, data)
        if why is not None:
            skipped[spec.name] = tr(MESSAGES[f"skipped.{why.value}"], lang)
            state.report_progress(
                spec.name,
                StageStatus.SKIPPED,
                tr(MESSAGES["progress.skipped"], lang, reason=skipped[spec.name]),
            )
        else:
            runnable.append(spec)

    redact = not config.llm.share_dollar_amounts
    redaction = redact_facts(data) if redact else None
    hidden = redaction.hidden if redaction is not None else []
    view = _ModelView.of(redaction)
    all_docs = _merge_documents(documents, documents_from_facts(facts))
    rule_titles = [f"[{f.severity.value}] {view.title(f)}" for f in order_by_severity(rules)]

    runs = await asyncio.gather(
        *(
            _run_specialist(state, llm, spec, data, config, all_docs, hidden, rule_titles, redact)
            for spec in runnable
        )
    )

    agent_findings: list[Finding] = []
    vendors: dict[str, Vendor] = {}
    rejected: list[RejectedDraft] = []
    notes: dict[str, list[str]] = {}
    thesis_checks: list[ThesisCheck] = []
    thesis_notes: list[str] = []
    for run in runs:
        if run.error is not None:
            state.errors[run.spec.name] = _error_text(run.error, lang)
            state.no_backend[run.spec.name] = isinstance(run.error, NoBackendAvailable)
            state.report_progress(run.spec.name, StageStatus.FAILED, state.errors[run.spec.name])
            continue
        assert run.output is not None and run.result is not None and run.ctx is not None
        drafts: list[DraftFinding] = list(getattr(run.output, "findings", []))
        candidates: list[tuple[Finding, list[str]]] = []
        for i, draft in enumerate(drafts):
            evidence = resolve_evidence(
                [Evidence(kind=e.kind, ref=e.ref, label=e.label) for e in draft.evidence], run.ctx
            )
            outcome = validate_draft(
                draft,
                run.ctx,
                finding_id=_finding_id(run_id, run.spec.name, i),
                run_id=run_id,
                created_at=created_at,
                agent=run.spec.name,
                backend=run.result.backend,
                allowed_kinds=run.spec.finding_kinds,
            )
            if outcome.finding is not None:
                # The key uses the kind the finding was filed under and only the
                # instrument keys the validator kept.
                filed = draft.model_copy(
                    update={
                        "kind": outcome.finding.kind,
                        "instrument_keys": outcome.finding.instrument_keys,
                    }
                )
                outcome.finding = outcome.finding.model_copy(
                    update={"dedupe_key": dedupe_key(run.spec.name, filed, evidence)}
                )
            if outcome.finding is None:
                rejected.append(
                    RejectedDraft(
                        agent=run.spec.name, title=draft.title, reason=outcome.rejected or ""
                    )
                )
                continue
            candidates.append((outcome.finding, outcome.problems))
        kept, extra = _merge_and_cap(candidates, lang)
        rejected += [
            RejectedDraft(agent=run.spec.name, title=f.title, reason=why) for f, why in extra
        ]
        accepted = len(kept)
        for f, problems in kept:
            agent_findings.append(f)
            vendors[f.id] = run.result.vendor
            if problems:
                notes[f.id] = problems
        if isinstance(run.output, ThesisOutput):
            checks, dropped_notes = _thesis_checks(run.output.verdicts, data, run.ctx, state)
            thesis_checks += checks
            thesis_notes += dropped_notes
        state.report_progress(
            run.spec.name, StageStatus.OK, tr(MESSAGES["progress.done"], lang, n=accepted)
        )

    if runnable and not any(r.error is None for r in runs):
        reason: FallbackReason = "no_backend" if all(state.no_backend.values()) else "all_failed"
        result = quiet(reason, skipped)
        result.report = result.report.model_copy(update={"agent_errors": dict(state.errors)})
        result.model_calls = state.calls
        result.rejected = rejected
        return result

    critic_same_vendor = await _run_critic(
        state, llm, config, data, agent_findings, vendors, notes, view
    )
    all_findings = [*rules, *agent_findings]
    shown = [f for f in all_findings if f.status is not FindingStatus.DROPPED_BY_CRITIC]

    headline, summary, top_ids = await _run_editor(state, llm, config, data, shown, max_top, view)
    ranked = rank_findings(all_findings, top_ids)
    report = ReviewReport(
        run_id=run_id,
        generated_at=created_at,
        language=lang,
        headline=headline,
        summary=summary,
        top_finding_ids=top_ids,
        llm_used=bool(state.backends),
        backends_used=list(state.backends),
        critic_same_vendor=critic_same_vendor,
        agent_errors=dict(state.errors),
        findings_total=len(all_findings),
        findings_dropped_by_critic=sum(
            1 for f in all_findings if f.status is FindingStatus.DROPPED_BY_CRITIC
        ),
    )
    return PipelineResult(
        findings=ranked,
        report=report,
        thesis_checks=thesis_checks,
        rejected=rejected,
        validation_notes=notes,
        thesis_notes=thesis_notes,
        skipped_roles=skipped,
        model_calls=state.calls,
    )


def _support(f: Finding) -> tuple[int, int]:
    """How well a finding is supported: resolved evidence, then severity."""
    return (sum(1 for e in f.evidence if e.resolved), f.severity.rank)


def _merge_and_cap(
    candidates: Sequence[tuple[Finding, list[str]]], lang: str
) -> tuple[list[tuple[Finding, list[str]]], list[tuple[Finding, str]]]:
    """One agent's accepted findings: those sharing a ``dedupe_key`` are merged
    (the best-supported one stays, the first on a tie), then at most
    :data:`MAX_FINDINGS_PER_ROLE` stay, most severe first. Returns the kept
    findings in their original order and the left-out ones with the reason."""
    best: dict[str, int] = {}
    for n, (f, _) in enumerate(candidates):
        key = f.dedupe_key or f.id
        if key not in best or _support(f) > _support(candidates[best[key]][0]):
            best[key] = n
    keep = set(best.values())
    left: list[tuple[Finding, str]] = []
    for n, (f, _) in enumerate(candidates):
        if n not in keep:
            winner = candidates[best[f.dedupe_key or f.id]][0]
            left.append((f, tr(MESSAGES["rejected.duplicate"], lang, title=winner.title)))
    ranked = sorted(
        keep, key=lambda n: (-candidates[n][0].severity.rank, -_support(candidates[n][0])[0], n)
    )
    over = set(ranked[MAX_FINDINGS_PER_ROLE:])
    for n in sorted(over):
        reason = tr(MESSAGES["rejected.cap"], lang, n=MAX_FINDINGS_PER_ROLE)
        left.append((candidates[n][0], reason))
    kept = [candidates[n] for n in sorted(keep - over)]
    return kept, left


def _merge_documents(*groups: Sequence[AgentDocument]) -> list[AgentDocument]:
    out: list[AgentDocument] = []
    seen: set[str] = set()
    for group in groups:
        for doc in group:
            if doc.url not in seen:
                seen.add(doc.url)
                out.append(doc)
    return out


async def _run_specialist(
    state: _State,
    llm: StructuredLLM,
    spec: RoleSpec,
    data: dict[str, Any],
    config: Config,
    documents: Sequence[AgentDocument],
    hidden: Sequence[float],
    rule_titles: Sequence[str],
    redact: bool,
) -> _Specialist:
    run = _Specialist(spec)
    state.report_progress(
        spec.name, StageStatus.RUNNING, tr(MESSAGES["progress.start"], state.lang)
    )
    try:
        web = allows_web_search(spec, config)
        sheet = build_role_sheet(data, spec.groups, redact=redact, budget_chars=spec.budget_chars)
        docs = list(documents) if spec.uses_documents else []
        docs_text, doc_numbers = (
            render_documents(docs, hidden=hidden) if docs else ("", NumberSet())
        )
        user = specialist_user_prompt(
            spec,
            sheet,
            as_of=str(data["as_of"]),
            run_kind=str(data.get("kind")),
            lang=state.lang,
            documents_text=docs_text,
            rule_titles=rule_titles,
            calibration_note=data.get("calibration_note"),
        )
        system = system_prompt(spec, lang=state.lang, web_search=web)
        output, result = await _call(state, llm, spec, system, user, web=web)
        ctx = ValidationContext.build(
            data, sheet=sheet, documents=docs, document_numbers=doc_numbers, lang=state.lang
        )
        # The rule-check titles and the track-record note are in the prompt too.
        for text in [*rule_titles, data.get("calibration_note") or ""]:
            ctx.numbers.add_text(text)
        if result.web_sources:
            ctx.document_urls = ctx.document_urls | frozenset(result.web_sources)
        elif web:
            ctx.unconfirmed_web = True  # the backend searched but reports no sources
        run.output, run.result, run.ctx = output, result, ctx
    except Exception as exc:  # one failed agent never fails the run
        if not isinstance(exc, LLMError):
            log.exception("agent %s failed", spec.name)
        run.error = exc
    return run


def _condition_checks(raw: Sequence[Any]) -> list[ConditionCheck]:
    """The rule check's conditions; an entry that does not parse (facts from an
    older version) is left out rather than failing the run."""
    out: list[ConditionCheck] = []
    for item in raw:
        try:
            out.append(ConditionCheck.model_validate(item))
        except ValidationError:
            log.warning("thesis condition in the facts could not be read; left out")
    return out


def _thesis_checks(
    verdicts: Sequence[ThesisVerdictDraft],
    data: dict[str, Any],
    ctx: ValidationContext,
    state: _State,
) -> tuple[list[ThesisCheck], list[str]]:
    """Agent verdicts as ``ThesisCheck`` rows; a verdict on an unknown thesis,
    without resolvable evidence or with unverified numbers is not used."""
    symbols = known_thesis_symbols(data)
    rule_checks: dict[str, list[ConditionCheck]] = {}
    for item in (data.get("theses") or {}).get("items") or []:
        thesis_id = (item.get("thesis") or {}).get("id")
        check = item.get("check") or {}
        if thesis_id:
            rule_checks[thesis_id] = _condition_checks(check.get("conditions") or [])
    checks: list[ThesisCheck] = []
    dropped: list[str] = []
    for v in verdicts:
        symbol = v.symbol.strip().upper()

        def drop(why: str, symbol: str = symbol) -> None:
            dropped.append(
                tr(MESSAGES["thesis.verdict_dropped"], state.lang, symbol=symbol, why=why)
            )

        thesis_id = symbols.get(symbol)
        if thesis_id is None:
            drop(tr(MESSAGES["thesis.unknown_symbol"], state.lang))
            continue
        evidence = resolve_evidence(
            [Evidence(kind=e.kind, ref=e.ref, label=e.label) for e in v.evidence], ctx
        )
        if not any(e.resolved for e in evidence):
            drop(tr(MESSAGES["thesis.no_evidence"], state.lang))
            continue
        numbers = unverified_numbers([v.rationale], ctx)
        if numbers:
            drop(tr(MESSAGES["thesis.numbers"], state.lang, numbers=", ".join(numbers)))
            continue
        checks.append(
            ThesisCheck(
                id=_finding_id(state.run_id, "thesis-check", symbol),
                thesis_id=thesis_id,
                run_id=state.run_id,
                checked_at=state.created_at,
                verdict=v.verdict,
                rationale=v.rationale.strip(),
                conditions=rule_checks.get(thesis_id, []),
                checked_by=THESIS_AGENT,
            )
        )
    return checks, dropped


async def _run_critic(
    state: _State,
    llm: StructuredLLM,
    config: Config,
    data: dict[str, Any],
    findings: list[Finding],
    vendors: dict[str, Vendor],
    notes: dict[str, list[str]],
    view: _ModelView,
) -> bool | None:
    """Apply the critic's verdicts to ``findings`` in place. Returns
    ``critic_same_vendor`` (``None`` when the critic did not run or vendor
    separation is turned off)."""
    if not findings:
        return None
    spec = ROLES[RoleName.CRITIC]
    prefer_other = config.llm.critic_prefers_other_vendor
    groups: dict[Vendor, list[int]] = {}
    for i, f in enumerate(findings):
        groups.setdefault(vendors[f.id], []).append(i)
    system = system_prompt(spec, lang=state.lang)
    note = data.get("calibration_note")
    as_of = str(data["as_of"])
    state.report_progress(
        spec.name, StageStatus.RUNNING, tr(MESSAGES["progress.start"], state.lang)
    )

    shown = {f.id: view.finding(f) for f in findings}  # what the critic model is shown

    async def review(vendor: Vendor, indexes: list[int]) -> tuple[Vendor, list[int], Any]:
        group = [shown[findings[i].id] for i in indexes]
        user = critic_user_prompt(group, notes, as_of=as_of, lang=state.lang, calibration_note=note)
        try:
            output, result = await _call(
                state, llm, spec, system, user, avoid_vendor=vendor if prefer_other else None
            )
        except Exception as exc:  # the findings stay, unreviewed
            if not isinstance(exc, LLMError):
                log.exception("critic failed")
            return vendor, indexes, exc
        return vendor, indexes, (output, result)

    outcomes = await asyncio.gather(*(review(v, ix) for v, ix in groups.items()))
    same_vendor: list[bool] = []
    errors: list[str] = []
    for vendor, indexes, outcome in outcomes:
        if isinstance(outcome, BaseException):
            errors.append(_error_text(outcome, state.lang))
            for i in indexes:
                findings[i] = findings[i].model_copy(
                    update={"critic_note": tr(MESSAGES["critic.failed"], state.lang)}
                )
            continue
        output, result = outcome
        assert isinstance(output, CriticOutput)
        same_vendor.append(result.vendor == vendor)
        by_id: dict[str, CriticVerdict] = {}
        for v in output.verdicts:
            by_id.setdefault(v.finding_id.strip(), v)
        for i in indexes:
            f = findings[i]
            seen = _seen_numbers(shown[f.id], notes.get(f.id, []), note)
            findings[i] = _apply_verdict(f, by_id.get(f.id), state.lang, seen)
    if errors:
        state.errors[spec.name] = "\n".join(dict.fromkeys(errors))
        state.report_progress(spec.name, StageStatus.FAILED, state.errors[spec.name])
    else:
        state.report_progress(spec.name, StageStatus.OK, "")
    if not same_vendor or not prefer_other:
        return None
    return any(same_vendor)


def _seen_numbers(f: Finding, problems: Sequence[str], calibration: str | None) -> NumberSet:
    """Numbers the critic was shown with finding ``f`` (as given to it): its text
    and verification, its evidence values, the validator's notes and the
    track-record note. Numbers flagged as unverified count too: the critic is
    shown them as flags and may name them in its reason."""
    known = NumberSet()
    texts = [f.title, f.body, f.suggested_action, *problems, calibration]
    if f.verification is not None:
        texts.append(f.verification.statement)
        known.extend([float(f.verification.horizon_days)])
        if f.verification.threshold is not None:
            known.extend([f.verification.threshold])
    texts += [e.value for e in f.evidence]
    for text in texts:
        known.add_text(text or "")
    return known


def _apply_verdict(
    finding: Finding, verdict: CriticVerdict | None, lang: str, known: NumberSet | None = None
) -> Finding:
    """The finding after the critic's verdict. A reason with numbers that are
    not in ``known`` (what the critic was shown) is replaced by a note."""
    if verdict is None:
        return finding.model_copy(update={"critic_note": tr(MESSAGES["critic.missing"], lang)})
    note = verdict.reason.strip() or None
    if note and known is not None:
        bad = unverified_numbers([note], known)
        if bad:
            note = tr(MESSAGES["critic.numbers"], lang, numbers=", ".join(bad))
    if verdict.verdict is CriticDecision.DROP:
        return finding.model_copy(
            update={"status": FindingStatus.DROPPED_BY_CRITIC, "critic_note": note}
        )
    if (
        verdict.verdict is CriticDecision.DOWNGRADE
        and verdict.severity.rank < finding.severity.rank
    ):
        return finding.model_copy(update={"severity": verdict.severity, "critic_note": note})
    # Keep, or a "downgrade" that is not lower: the critic may not raise a severity.
    return finding.model_copy(update={"critic_note": note})


async def _run_editor(
    state: _State,
    llm: StructuredLLM,
    config: Config,
    data: dict[str, Any],
    shown: list[Finding],
    max_top: int,
    view: _ModelView,
) -> tuple[str, str, list[str]]:
    """Headline, summary and top ids; code-written text when the editor fails
    or writes numbers that are not in the facts."""
    ordered = order_by_severity(shown)
    template_headline, template_summary = _template_text(ordered, state.lang, None, max_top)
    fallback_ids = [f.id for f in ordered[:max_top]]
    if not shown:
        return template_headline, template_summary, []
    spec = ROLES[RoleName.EDITOR]
    redact = not config.llm.share_dollar_amounts
    sheet = build_fact_sheet(data, spec.sections, redact=redact, exclude=spec.exclude)
    seen = [view.finding(f) for f in shown]  # what the editor model is shown
    user = editor_user_prompt(
        seen,
        sheet,
        as_of=str(data["as_of"]),
        run_kind=str(data.get("kind")),
        lang=state.lang,
        max_top=max_top,
    )
    state.report_progress(
        spec.name, StageStatus.RUNNING, tr(MESSAGES["progress.start"], state.lang)
    )
    try:
        output, _result = await _call(state, llm, spec, system_prompt(spec, lang=state.lang), user)
    except Exception as exc:
        if not isinstance(exc, LLMError):
            log.exception("editor failed")
        state.errors[spec.name] = _error_text(exc, state.lang)
        state.report_progress(spec.name, StageStatus.FAILED, state.errors[spec.name])
        return template_headline, _with_reason(template_summary, state.lang), fallback_ids
    assert isinstance(output, EditorOutput)

    valid = {f.id for f in shown}
    top_ids = [i for i in dict.fromkeys(x.strip() for x in output.top_finding_ids) if i in valid]
    top_ids = top_ids[:max_top]
    problems: list[str] = []
    if not top_ids:
        problems.append(tr(MESSAGES["editor.no_ids"], state.lang))
        top_ids = fallback_ids

    # Numbers the editor saw: its fact sheet and the findings' text, minus the
    # numbers already flagged as unverified there.
    known = NumberSet()
    known.merge(sheet.numbers)
    for f in seen:
        for text in (f.title, f.body):
            for token in extract_numbers(text):
                if token.text not in f.unverified_numbers:
                    known.add_text(token.text)
    bad = unverified_numbers([output.headline, output.summary], known)
    headline, summary = output.headline.strip(), output.summary.strip()
    if bad:
        problems.append(tr(MESSAGES["editor.numbers"], state.lang, numbers=", ".join(bad)))
        headline, summary = template_headline, _with_reason(template_summary, state.lang)
    if problems:
        state.errors[spec.name] = " ".join(problems)
    state.report_progress(spec.name, StageStatus.OK, "")
    return headline, summary, top_ids


def _with_reason(summary: str, lang: str) -> str:
    return f"{summary}\n\n{tr(MESSAGES['reason.editor'], lang)}"


__all__ = [
    "FALLBACK_REASONS",
    "MAX_FINDINGS_PER_ROLE",
    "MESSAGES",
    "FallbackReason",
    "PipelineResult",
    "RejectedDraft",
    "StructuredLLM",
    "dedupe_key",
    "fallback_report",
    "order_by_severity",
    "rank_findings",
    "run_agents",
]
