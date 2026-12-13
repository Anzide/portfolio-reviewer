"""Findings made by code: no model needed, same input gives the same output.

``rule_findings(facts, config, created_at=...)`` reads only the run's facts and
the review thresholds and returns ``Finding`` objects with ``agent="rules"``:

* **housekeeping**: every result of the housekeeping checks
  (``HousekeepingReport.findings``, which carry the deadline and tax flag),
  except 8-K filings flagged by ``corporate.pending``: those become findings
  of kind ``event`` whose severity follows the SEC 8-K item table (high or
  above is a warning, critical stays critical, the rest is info);
* **thesis**: one finding per thesis whose rules check is ``broken`` (a
  quantitative invalidation condition triggered), listing the triggered
  conditions;
* **events**: events of high or critical severity that apply to a held name
  (market-wide events are left to the agents);
* **concentration**: what the housekeeping checks cannot see. The
  housekeeping single-name check works on directly held names, so this rule
  covers issuers whose weight *including fund holdings* (look-through) is at
  or above ``ReviewConfig.single_name_watch``; and correlation clusters whose
  share of portfolio risk is at or above
  ``ReviewConfig.cluster_risk_share_warning`` (the housekeeping cluster check
  works on weights, not risk);
* **stress**: the worst consistent or historical scenario when applying it to
  today's holdings gives a loss of at least ``RuleParams.stress_loss_watch``
  of net liquidation (worded as a computed result, never as a forecast);
* **hedge**: one finding per active hedge suggestion
  (``analytics.hedging.hedge_findings``), which carries the suggestion's
  scorable claim.

Evidence references are written as canonical fact paths (the syntax of
``agents.factsheet``) and resolved against the facts here, so every reference
of a rule finding resolves. A finding id is derived from the run id and the
dedupe key; the dedupe key names the ongoing issue, never the run date, so the
same issue is recognised across runs.

Rule findings state facts about the portfolio as it is; only the hedge
findings make a forward-looking claim, and only they carry a verification
spec. A concentration or stress figure is not a prediction that could be
scored.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from pydantic import Field

from ..agents.factsheet import FactIndex, PathError, join_path, list_key_field, parse_path
from ..agents.validate import RULES_AGENT
from ..analytics.hedging import HedgeReport, hedge_findings
from ..analytics.housekeeping.base import CheckResult, HousekeepingReport
from ..analytics.housekeeping.corporate import CHECK_PENDING, canonical_form
from ..config import Config
from ..events.models import EventSeverity
from ..events.sec_edgar import ITEM_SEVERITY, UNKNOWN_ITEM_SEVERITY, step_down
from ..findings.models import Evidence, EvidenceKind, Finding, FindingKind, Severity
from ..i18n import Text, fmt_num, fmt_pct, tr
from ..models import Model
from ..thesis.models import QuantMetric
from .models import ReviewFacts

log = logging.getLogger(__name__)


class RuleParams(Model):
    """Thresholds that ``ReviewConfig`` does not carry yet. Fractions of net
    liquidation; judgment calls, not standards (the stress default matches the
    hedge module's T4 trigger)."""

    stress_loss_watch: float = Field(default=0.10, gt=0)
    stress_loss_warning: float = Field(default=0.20, gt=0)
    # Look-through exposure below this share of net liquidation is not "through funds".
    min_look_through_weight: float = Field(default=0.005, ge=0)


MESSAGES: dict[str, Text] = {
    "thesis.title": {
        "en": "{symbol} thesis broken: {n} of {total} conditions triggered",
        "zh": "{symbol} 的投资逻辑已被推翻：{total} 个条件中有 {n} 个触发",
    },
    "thesis.condition": {
        "en": "- {description} (observed: {value})",
        "zh": "- {description}（观测值：{value}）",
    },
    "thesis.not_held": {
        "en": "The position has been closed; the thesis is still marked active.",
        "zh": "该持仓已经平仓，但投资逻辑仍标为有效。",
    },
    "event.title": {"en": "{symbol}: {title}", "zh": "{symbol}：{title}"},
    "event.body.upcoming": {
        "en": "A {severity}-severity event for a held name is coming up on {date} "
        "(date {status}). Source: {source}.",
        "zh": "持仓标的有一项{severity}级别的事件将在 {date} 发生（日期状态：{status}）。"
        "来源：{source}。",
    },
    "event.body.recent": {
        "en": "A {severity}-severity event for a held name happened on {date}. Source: {source}.",
        "zh": "持仓标的在 {date} 发生了一项{severity}级别的事件。来源：{source}。",
    },
    "event.status.confirmed": {"en": "confirmed", "zh": "已确认"},
    "event.status.estimated": {"en": "estimated", "zh": "预计"},
    "event.status.tentative": {"en": "tentative", "zh": "暂定"},
    "event.status.occurred": {"en": "occurred", "zh": "已发生"},
    "event.severity.high": {"en": "high", "zh": "高"},
    "event.severity.critical": {"en": "critical", "zh": "严重"},
    "issuer.title": {
        "en": "{label} is {pct} of the account, counting fund holdings",
        "zh": "计入基金持仓后，{label} 占账户的 {pct}",
    },
    "issuer.body": {
        "en": "Held directly or through options: {direct}; through funds: {look}. The "
        "single-name levels are {watch} (watch) and {warning} (warning) of net liquidation.",
        "zh": "直接持有或通过期权持有：{direct}；通过基金持有：{look}。"
        "单一标的的关注线和警告线分别是净清算价值的 {watch} 和 {warning}。",
    },
    "cluster.title": {
        "en": "{n} positions that move together carry {pct} of portfolio risk",
        "zh": "{n} 个走势相近的持仓贡献了组合 {pct} 的风险",
    },
    "cluster.body": {
        "en": "Members: {members}. Average correlation {corr}; together {weight} of net "
        "liquidation. The warning level is {threshold} of portfolio risk.",
        "zh": "成员：{members}。平均相关系数 {corr}；合计占净清算价值的 {weight}。"
        "警告线是组合风险的 {threshold}。",
    },
    "stress.title": {
        "en": 'Stress test: applying "{scenario}" to today\'s holdings gives a {pct} loss',
        "zh": "压力测试：把“{scenario}”套用到当前持仓，计算结果为亏损 {pct}",
    },
    "stress.body": {
        "en": "Applied to today's holdings, {count} of {total} scenarios give a loss of at least "
        '{threshold} of net liquidation. The largest is "{scenario}" ({mode}). These figures '
        "are computed by applying each scenario's moves to the current positions at once; "
        "a scenario is not a forecast.",
        "zh": "{total} 个情景中有 {count} 个套用到当前持仓后，"
        "亏损至少达到净清算价值的 {threshold}。亏损最大的是“{scenario}”（{mode}）。"
        "这些数字是把每个情景的变动一次性作用于当前持仓计算出来的；情景不是预测。",
    },
    "mode.consistent": {"en": "factor-consistent", "zh": "联动"},
    "mode.replay": {"en": "historical replay", "zh": "历史重演"},
    "error": {
        "en": "These rule checks failed with an internal error ({kind}); the log has details.",
        "zh": "这部分规则检查出现内部错误（{kind}），详情见日志。",
    },
}


@dataclass
class RuleResult:
    findings: list[Finding] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)  # rule group -> user-facing message


def finding_id(run_id: str, dedupe_key: str) -> str:
    return hashlib.sha1(f"{run_id}|{dedupe_key}".encode()).hexdigest()[:16]


# -- fact paths ----------------------------------------------------------------------


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("]", "\\]")


def canonical_path(data: Mapping[str, Any], path: str) -> str | None:
    """``path`` rewritten in the fact-sheet syntax, or ``None`` when it does
    not exist. List items may be given by index (``results.3`` or
    ``results[3]``) or by their natural key; the result addresses each list
    the way ``FactIndex`` does (by key where the list has one)."""
    try:
        tokens = parse_path(path.strip())
    except PathError:
        return None
    node: Any = data
    out = ""
    for token, bracketed in tokens:
        if isinstance(node, Mapping):
            if token not in node:
                return None
            node = node[token]
            out = join_path(out, token)
            continue
        if not isinstance(node, list):
            return None
        key_field = list_key_field(node)
        item: Any = None
        if bracketed and key_field is not None:
            item = next((it for it in node if _key_of(it, key_field) == token), None)
        if item is None and token.isdigit() and int(token) < len(node):
            item = node[int(token)]
        if item is None:
            return None
        label = _key_of(item, key_field) if key_field is not None else token
        out = f"{out}[{_escape(label)}]"
        node = item
    return out


def _key_of(item: Any, key_field: str) -> str:
    value: Any = item
    for part in key_field.split("."):
        value = value.get(part) if isinstance(value, Mapping) else None
    return str(value)


def resolve(findings: list[Finding], data: Mapping[str, Any]) -> list[Finding]:
    """Canonical fact paths with their values; event references checked
    against the run's events. References that do not resolve stay, marked
    ``resolved=False`` (and are logged: a rule should never write one)."""
    index = FactIndex(data)
    events = data.get("events") or {}
    event_ids = {
        str(e.get("id"))
        for bucket in ("upcoming", "recent", "next_dates")
        for e in events.get(bucket) or []
    }
    out: list[Finding] = []
    for f in findings:
        evidence: list[Evidence] = []
        for ev in f.evidence:
            if ev.kind is EvidenceKind.FACT:
                ref = canonical_path(data, ev.ref) or ev.ref
                hit = index.resolve(ref)
                if not hit.found:
                    log.warning("rule finding %s cites a missing fact %s", f.dedupe_key, ev.ref)
                evidence.append(
                    ev.model_copy(
                        update={
                            "ref": ref,
                            "resolved": hit.found,
                            "value": hit.display if hit.found else ev.value,
                        }
                    )
                )
            elif ev.kind is EvidenceKind.EVENT:
                evidence.append(ev.model_copy(update={"resolved": ev.ref in event_ids}))
            else:
                evidence.append(ev)
        out.append(f.model_copy(update={"evidence": evidence}))
    return out


def _fact(ref: str, label: str) -> Evidence:
    return Evidence(kind=EvidenceKind.FACT, ref=ref, label=label)


# -- rule groups ---------------------------------------------------------------------


@dataclass
class _Ctx:
    facts: ReviewFacts
    data: dict[str, Any]
    config: Config
    params: RuleParams
    run_id: str
    created_at: datetime
    lang: str

    def t(self, key: str, /, **params: object) -> str:
        return tr(MESSAGES[key], self.lang, **params)

    def finding(
        self,
        key: str,
        *,
        kind: FindingKind,
        severity: Severity,
        title: str,
        body: str,
        evidence: list[Evidence],
        instrument_keys: list[str] | None = None,
    ) -> Finding:
        return Finding(
            id=finding_id(self.run_id, key),
            run_id=self.run_id,
            created_at=self.created_at,
            agent=RULES_AGENT,
            kind=kind,
            severity=severity,
            title=title,
            body=body,
            instrument_keys=instrument_keys or [],
            evidence=evidence,
            dedupe_key=key,
        )


def _housekeeping(ctx: _Ctx) -> list[Finding]:
    """The housekeeping results as they are, except 8-K filings flagged by the
    corporate-action check: those are events, judged by the 8-K's own severity
    in the SEC event table (``_filing_finding``)."""
    if ctx.facts.housekeeping is None:
        return []
    report = HousekeepingReport.model_validate(ctx.facts.housekeeping)
    events = _events_by_id(ctx)
    out: list[Finding] = []
    for result, f in zip(report.results, report.findings(ctx.run_id, ctx.created_at), strict=True):
        out.append(_filing_finding(result, f, events) if _is_8k_result(result) else f)
    return out


def _events_by_id(ctx: _Ctx) -> dict[str, dict[str, Any]]:
    return {
        str(e.get("id")): e
        for bucket in ("upcoming", "recent")
        for e in getattr(ctx.facts.events, bucket)
    }


def _is_8k_result(result: CheckResult) -> bool:
    form = result.facts.get("form")
    if result.check_id != CHECK_PENDING or not isinstance(form, str):
        return False
    return canonical_form(form) == "8-K"


def _filing_severity(result: CheckResult, events: Mapping[str, Mapping[str, Any]]) -> EventSeverity:
    """The 8-K's severity in the SEC event table: the one the housekeeping
    check carries (``facts["event_severity"]``), else the stored event's when
    the run has it, else the most severe flagged item (an amendment one step
    lower, as the event source does)."""
    carried = result.facts.get("event_severity")
    if carried is not None:
        try:
            return EventSeverity(carried)
        except ValueError:
            log.warning("check %s carries an unknown event severity", result.check_id)
    event = events.get(str(result.facts.get("event_id")))
    if event is not None:
        try:
            return EventSeverity(event.get("severity"))
        except ValueError:
            log.warning("event %s has an unknown severity", result.facts.get("event_id"))
    found: list[EventSeverity] = []
    for item in result.facts.get("items") or []:
        sev = ITEM_SEVERITY[item] if item in ITEM_SEVERITY else UNKNOWN_ITEM_SEVERITY
        if sev is not None:
            found.append(sev)
    severity = max(found, key=lambda s: s.rank, default=EventSeverity.INFO)
    form = str(result.facts.get("form") or "").strip().upper()
    return step_down(severity) if form.endswith("/A") else severity


def _finding_severity(event_severity: EventSeverity) -> Severity:
    """Only what the event table marks high or above is a warning."""
    if event_severity is EventSeverity.CRITICAL:
        return Severity.CRITICAL
    if event_severity is EventSeverity.HIGH:
        return Severity.WARNING
    return Severity.INFO


def _filing_finding(
    result: CheckResult, finding: Finding, events: Mapping[str, Mapping[str, Any]]
) -> Finding:
    evidence = list(finding.evidence)
    event_id = str(result.facts.get("event_id"))
    if event_id in events:
        evidence.insert(0, Evidence(kind=EvidenceKind.EVENT, ref=event_id, label="event"))
    return finding.model_copy(
        update={
            "kind": FindingKind.EVENT,
            "severity": _finding_severity(_filing_severity(result, events)),
            "evidence": evidence,
        }
    )


def _filings_in_housekeeping(ctx: _Ctx) -> set[str]:
    """Event ids of the 8-K filings that ``_housekeeping`` already reports."""
    if ctx.facts.housekeeping is None:
        return set()
    report = HousekeepingReport.model_validate(ctx.facts.housekeeping)
    return {str(r.facts.get("event_id")) for r in report.results if _is_8k_result(r)}


# Thesis metrics whose values are fractions (shown as percentages, as the
# thresholds are); ``price`` is a price.
FRACTION_METRICS: frozenset[str] = frozenset(
    {
        QuantMetric.WEIGHT.value,
        QuantMetric.DRAWDOWN_FROM_COST.value,
        QuantMetric.DRAWDOWN_FROM_HIGH.value,
        QuantMetric.RELATIVE_RETURN_SINCE_START.value,
    }
)


def _observed(metric: Any, value: Any) -> str:
    """A condition's observed value in its metric's unit."""
    if not isinstance(value, int | float) or isinstance(value, bool):
        return "-"
    if metric in FRACTION_METRICS:
        return fmt_pct(value, 1)
    if metric == QuantMetric.PRICE.value:
        return fmt_num(value, 2)
    return fmt_num(value, 4)


def _theses(ctx: _Ctx) -> list[Finding]:
    out: list[Finding] = []
    for i, item in enumerate(ctx.facts.theses.items):
        check = item.check or {}
        if check.get("verdict") != "broken":
            continue
        thesis = item.thesis
        symbol = str(thesis.get("symbol", "")).upper()
        descriptions = {
            c.get("id"): c.get("description", "") for c in thesis.get("invalidation", [])
        }
        metrics = {c.get("id"): c.get("metric") for c in thesis.get("invalidation", [])}
        conditions = check.get("conditions") or []
        triggered = [(j, c) for j, c in enumerate(conditions) if c.get("state") == "triggered"]
        root = f"theses.items.{i}"
        lines = [str(check.get("rationale") or "")]
        evidence = [_fact(f"{root}.check.verdict", "verdict")]
        for j, c in triggered:
            value = c.get("observed_value")
            lines.append(
                ctx.t(
                    "thesis.condition",
                    description=descriptions.get(c.get("condition_id"), c.get("condition_id")),
                    value=_observed(metrics.get(c.get("condition_id")), value),
                )
            )
            path = (
                f"{root}.check.conditions.{j}.observed_value"
                if value is not None
                else f"{root}.check.conditions.{j}.state"
            )
            evidence.append(_fact(path, str(c.get("condition_id"))))
        if not item.held:
            lines.append(ctx.t("thesis.not_held"))
        out.append(
            ctx.finding(
                f"rules:thesis.broken:{thesis.get('id')}",
                kind=FindingKind.THESIS,
                severity=Severity.WARNING,
                title=ctx.t("thesis.title", symbol=symbol, n=len(triggered), total=len(conditions)),
                body="\n".join(line for line in lines if line),
                evidence=evidence,
                instrument_keys=[symbol] if item.held else [],
            )
        )
    return out


def _events(ctx: _Ctx) -> list[Finding]:
    held = {p.symbol.upper() for p in ctx.facts.portfolio.positions}
    reported = _filings_in_housekeeping(ctx)
    out: list[Finding] = []
    for bucket in ("upcoming", "recent"):
        for i, event in enumerate(getattr(ctx.facts.events, bucket)):
            if str(event.get("id")) in reported:
                continue  # one finding per filing: the housekeeping group has it
            try:
                severity = EventSeverity(event.get("severity", "info"))
            except ValueError:
                continue
            if severity.rank < EventSeverity.HIGH.rank:
                continue
            symbols = {str(s).upper() for s in event.get("symbols") or []}
            if event.get("symbol"):
                symbols.add(str(event["symbol"]).upper())
            names = sorted(symbols & held)
            if not names:
                continue
            sev_text = ctx.t(f"event.severity.{severity.value}")
            body_key = "event.body.upcoming" if bucket == "upcoming" else "event.body.recent"
            body = ctx.t(
                body_key,
                severity=sev_text,
                date=event.get("date"),
                status=_date_status(ctx, event.get("date_status")),
                source=event.get("source", ""),
            )
            if event.get("summary"):
                body += "\n\n" + str(event["summary"])
            root = f"events.{bucket}.{i}"
            evidence = [
                Evidence(kind=EvidenceKind.EVENT, ref=str(event["id"]), label="event"),
                _fact(f"{root}.date", "date"),
                _fact(f"{root}.severity", "severity"),
            ]
            if event.get("url"):
                evidence.append(
                    Evidence(kind=EvidenceKind.DOCUMENT, ref=str(event["url"]), label="source")
                )
            out.append(
                ctx.finding(
                    f"rules:event:{event['id']}",
                    kind=FindingKind.EVENT,
                    severity=Severity.WARNING
                    if severity is EventSeverity.CRITICAL
                    else Severity.WATCH,
                    title=_event_title(ctx, names, str(event.get("title") or "")),
                    body=body,
                    evidence=evidence,
                    instrument_keys=names,
                )
            )
    return out


def _event_title(ctx: _Ctx, names: list[str], title: str) -> str:
    """``SYM: title``, unless the event title already starts with the names."""
    label = ", ".join(names)
    for sep in (":", "："):
        if title.startswith(label + sep):
            return title
    return ctx.t("event.title", symbol=label, title=title)


def _date_status(ctx: _Ctx, value: Any) -> str:
    key = f"event.status.{value}"
    return ctx.t(key) if key in MESSAGES else str(value or "-")


def _issuer_concentration(ctx: _Ctx) -> list[Finding]:
    exposure = ctx.facts.exposure
    if not exposure:
        return []
    review = ctx.config.review
    conc = exposure.get("concentration_issuer") or {}
    out: list[Finding] = []
    nav = ctx.facts.portfolio.net_liquidation
    for i, line in enumerate(conc.get("lines") or []):
        weight = abs(float(line.get("weight") or 0.0))
        look = float(line.get("look_through_base") or 0.0)
        if weight < review.single_name_watch or nav <= 0:
            continue
        if abs(look) / nav < ctx.params.min_look_through_weight:
            continue  # held directly: the housekeeping single-name check covers it
        severity = Severity.WARNING if weight >= review.single_name_warning else Severity.WATCH
        direct = float(line.get("direct_base") or 0.0)
        root = f"exposure.concentration_issuer.lines.{i}"
        out.append(
            ctx.finding(
                f"rules:concentration.issuer:{line.get('id')}",
                kind=FindingKind.EXPOSURE,
                severity=severity,
                title=ctx.t("issuer.title", label=line.get("label"), pct=fmt_pct(weight)),
                body=ctx.t(
                    "issuer.body",
                    direct=fmt_pct(direct / nav),
                    look=fmt_pct(look / nav),
                    watch=fmt_pct(review.single_name_watch, 0),
                    warning=fmt_pct(review.single_name_warning, 0),
                ),
                evidence=[
                    _fact(f"{root}.weight", "weight"),
                    _fact(f"{root}.look_through_base", "look_through_base"),
                    _fact(f"{root}.direct_base", "direct_base"),
                ],
                instrument_keys=[s.upper() for s in line.get("symbols") or []],
            )
        )
    return out


def _clusters(ctx: _Ctx) -> list[Finding]:
    risk = ctx.facts.risk
    if not risk:
        return []
    threshold = ctx.config.review.cluster_risk_share_warning
    out: list[Finding] = []
    for i, cluster in enumerate(risk.get("clusters") or []):
        share = cluster.get("risk_share")
        if share is None or share < threshold:
            continue
        members = sorted(cluster.get("members") or [])
        root = f"risk.clusters.{i}"
        out.append(
            ctx.finding(
                f"rules:risk.cluster:{'+'.join(members)}",
                kind=FindingKind.RISK,
                severity=Severity.WARNING,
                title=ctx.t("cluster.title", n=len(members), pct=fmt_pct(share)),
                body=ctx.t(
                    "cluster.body",
                    members=", ".join(members),
                    corr=f"{float(cluster.get('mean_correlation') or 0.0):.2f}",
                    weight=fmt_pct(float(cluster.get("weight") or 0.0)),
                    threshold=fmt_pct(threshold, 0),
                ),
                evidence=[
                    _fact(f"{root}.risk_share", "risk_share"),
                    _fact(f"{root}.mean_correlation", "mean_correlation"),
                    _fact(f"{root}.members", "members"),
                ],
                instrument_keys=members,
            )
        )
    return out


def _stress(ctx: _Ctx) -> list[Finding]:
    scenarios = ctx.facts.scenarios
    if not scenarios:
        return []
    p = ctx.params
    evaluated = [
        (i, r)
        for i, r in enumerate(scenarios.get("results") or [])
        if r.get("mode") in ("consistent", "replay")
        and not r.get("refused")
        and r.get("pnl_pct") is not None
    ]
    losing = [(i, r) for i, r in evaluated if r["pnl_pct"] <= -p.stress_loss_watch]
    if not losing:
        return []
    i, worst = min(losing, key=lambda pair: pair[1]["pnl_pct"])
    loss = -float(worst["pnl_pct"])
    name = str(worst.get("title") or worst.get("id") or "")
    severity = Severity.WARNING if loss >= p.stress_loss_warning else Severity.WATCH
    root = f"scenarios.results.{i}"
    return [
        ctx.finding(
            "rules:stress:portfolio",
            kind=FindingKind.STRESS,
            severity=severity,
            title=ctx.t("stress.title", scenario=name, pct=fmt_pct(loss)),
            body=ctx.t(
                "stress.body",
                count=len(losing),
                total=len(evaluated),
                threshold=fmt_pct(p.stress_loss_watch, 0),
                scenario=name,
                mode=ctx.t(f"mode.{worst['mode']}"),
            ),
            evidence=[_fact(f"{root}.pnl_pct", "pnl_pct"), _fact(f"{root}.title", "scenario")],
        )
    ]


def _hedges(ctx: _Ctx) -> list[Finding]:
    if not ctx.facts.hedging:
        return []
    report = HedgeReport.model_validate(ctx.facts.hedging)
    return hedge_findings(report, ctx.run_id, ctx.created_at, ctx.lang)


RULE_GROUPS: dict[str, Callable[[_Ctx], list[Finding]]] = {
    "housekeeping": _housekeeping,
    "thesis": _theses,
    "events": _events,
    "concentration": lambda ctx: [*_issuer_concentration(ctx), *_clusters(ctx)],
    "stress": _stress,
    "hedge": _hedges,
}


def rule_findings(
    facts: ReviewFacts,
    config: Config,
    *,
    created_at: datetime,
    params: RuleParams | None = None,
) -> RuleResult:
    """All rule findings of the run, evidence resolved. A rule group that
    raises is reported in ``errors`` and the other groups still run."""
    lang = facts.language
    data = facts.model_dump(mode="json")
    ctx = _Ctx(
        facts=facts,
        data=data,
        config=config,
        params=params or RuleParams(),
        run_id=facts.run_id,
        created_at=created_at,
        lang=lang,
    )
    result = RuleResult()
    seen: set[str] = set()
    for name, group in RULE_GROUPS.items():
        try:
            found = group(ctx)
        except Exception as exc:  # one rule group must not hide the others
            log.exception("rule group %s failed", name)
            result.errors[name] = tr(MESSAGES["error"], lang, kind=type(exc).__name__)
            continue
        for f in found:
            if f.id in seen:
                continue
            seen.add(f.id)
            result.findings.append(f)
    result.findings = resolve(result.findings, data)
    return result


__all__ = [
    "MESSAGES",
    "RULE_GROUPS",
    "RuleParams",
    "RuleResult",
    "canonical_path",
    "finding_id",
    "resolve",
    "rule_findings",
]
