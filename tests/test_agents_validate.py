from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from test_agents_factsheet import (
    EXHIBIT_URL,
    EXMP_8K_ID,
    EXMP_8K_URL,
    NVDA_EARNINGS_ID,
    REVIEW,
    make_facts,
)

from portfolio_reviewer.agents.factsheet import (
    build_fact_sheet,
    build_role_sheet,
    documents_from_facts,
    render_documents,
)
from portfolio_reviewer.agents.roles import (
    ROLES,
    DraftEvidence,
    DraftFinding,
    DraftVerification,
    RoleName,
    Topic,
)
from portfolio_reviewer.agents.validate import (
    RULES_AGENT,
    ValidationContext,
    banned_phrases,
    check_verification,
    validate_draft,
    validate_finding,
)
from portfolio_reviewer.findings.models import (
    Evidence,
    EvidenceKind,
    Finding,
    FindingKind,
    Metric,
    Severity,
)

CREATED = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)
HEDGING = {
    "suggestions": [
        {
            "id": "h1",
            "target": "NVDA and SOXX cluster",
            "effectiveness": 0.42,
            "alternatives": [
                {"key": "QQQ 270115P00500000", "symbol": "QQQ", "cost_pct_nav": 0.0123}
            ],
        }
    ]
}


def ctx(**kw: Any) -> ValidationContext:
    return ValidationContext.build(make_facts(hedging=HEDGING), review=REVIEW, **kw)


def fact(ref: str, label: str = "x") -> DraftEvidence:
    return DraftEvidence(kind=EvidenceKind.FACT, ref=ref, label=label)


def spec(**kw: Any) -> DraftVerification:
    base: dict[str, Any] = dict(
        metric=Metric.RELATIVE_RETURN,
        subject="NVDA",
        benchmark="SPY",
        comparator="lt",
        threshold=-0.05,
        horizon_days=30,
        start_date="2026-12-12",
        event_type=None,
        statement="NVDA trails SPY by more than 5% within 30 days",
    )
    base.update(kw)
    return DraftVerification(**base)


def draft(**kw: Any) -> DraftFinding:
    base: dict[str, Any] = dict(
        title="NVDA is a large single position",
        body="NVDA is 22.3% of net liquidation, above the 20% warning level.",
        severity=Severity.WARNING,
        kind=FindingKind.RISK,
        topic=Topic.CONCENTRATION,
        instrument_keys=["NVDA"],
        evidence=[
            fact("portfolio.positions[NVDA].weight", "NVDA weight"),
            fact("settings.single_name_warning", "warning level"),
        ],
        suggested_action="Review whether the position size still matches the thesis.",
        verification=None,
        confidence=None,
    )
    base.update(kw)
    return DraftFinding(**base)


def check(d: DraftFinding, c: ValidationContext | None = None, **kw: Any):
    return validate_draft(
        d,
        c or ctx(),
        finding_id="f1",
        run_id="run-1",
        created_at=CREATED,
        agent=kw.pop("agent", "portfolio_risk"),
        backend="claude_code",
        **kw,
    )


# -- evidence --------------------------------------------------------------------------


def test_evidence_is_resolved_and_takes_the_real_value():
    d = draft(
        evidence=[
            DraftEvidence(
                kind=EvidenceKind.FACT, ref=" portfolio.positions[NVDA].weight ", label="w"
            ),
            DraftEvidence(kind=EvidenceKind.EVENT, ref=EXMP_8K_ID, label="8-K"),
            DraftEvidence(kind=EvidenceKind.DOCUMENT, ref=EXHIBIT_URL, label="exhibit"),
            DraftEvidence(kind=EvidenceKind.DOCUMENT, ref=EXMP_8K_URL, label="filing"),
            fact("portfolio.positions[TSLA].weight"),
            DraftEvidence(kind=EvidenceKind.EVENT, ref="no-such-event", label="?"),
            DraftEvidence(kind=EvidenceKind.DOCUMENT, ref="https://example.com/x", label="?"),
        ]
    )
    out = check(d)
    assert out.finding is not None
    evidence = out.finding.evidence
    assert [e.resolved for e in evidence] == [True, True, True, True, False, False, False]
    assert evidence[0].ref == "portfolio.positions[NVDA].weight"
    assert evidence[0].value == "0.2234"
    assert evidence[1].value == "Example Corp 8-K: results of operations"
    assert len([p for p in out.problems if "could not be found" in p]) == 3


def test_draft_without_resolvable_evidence_is_rejected():
    out = check(draft(evidence=[fact("portfolio.positions[TSLA].weight"), fact("nope")]))
    assert out.finding is None
    assert out.rejected == "None of the cited evidence exists in this run's facts or documents."


def test_rule_findings_pass_through_untouched():
    rule = Finding(
        id="r1",
        run_id="run-1",
        created_at=CREATED,
        agent=RULES_AGENT,
        kind=FindingKind.HOUSEKEEPING,
        severity=Severity.WATCH,
        title="Idle cash 99.9% of the account",  # a number not in the facts
        body="x",
        evidence=[Evidence(kind=EvidenceKind.FACT, ref="no.such.path", label="x")],
    )
    out = validate_finding(rule, ctx())
    assert out.finding is rule and out.problems == []


# -- numbers ---------------------------------------------------------------------------


def test_invented_numbers_are_listed_and_rounded_ones_accepted():
    body = (
        "NVDA is 22.3% (about 22%) of net liquidation and 0.2234 as a fraction; the 20% "
        "warning level applies. It could fall 45% and is 23% of the account. 3 holdings."
    )
    out = check(draft(body=body))
    assert out.finding is not None
    assert out.finding.unverified_numbers == ["45%", "23%"]


def test_numbers_are_checked_against_the_sheet_the_agent_saw():
    facts = make_facts()
    redacted = build_fact_sheet(facts, ["portfolio"], redact=True, review=REVIEW)
    plain = build_fact_sheet(facts, ["portfolio"], redact=False, review=REVIEW)
    body = "Net liquidation is $987,654 and NVDA is 22.3% of it."
    in_redacted = check(draft(body=body), ValidationContext.build(facts, sheet=redacted))
    in_plain = check(draft(body=body), ValidationContext.build(facts, sheet=plain))
    assert in_redacted.finding is not None and in_plain.finding is not None
    assert in_redacted.finding.unverified_numbers == ["$987,654"]
    assert in_plain.finding.unverified_numbers == []


def test_document_numbers_and_verification_terms_count_as_known():
    events = ROLES[RoleName.EVENTS]
    facts = make_facts(hedging=HEDGING)
    sheet = build_role_sheet(facts, events.groups, redact=True, review=REVIEW)
    c = ctx(sheet=sheet)
    d = draft(
        body="Revenue was $96.4 billion, up 17%. NVDA may trail SPY by 5% within 30 days.",
        evidence=[DraftEvidence(kind=EvidenceKind.DOCUMENT, ref=EXHIBIT_URL, label="ex")],
        verification=spec(),
        confidence=0.35,
    )
    without_docs = check(d, c)
    assert without_docs.finding is not None
    assert without_docs.finding.unverified_numbers == ["$96.4 billion", "17%"]
    docs = documents_from_facts(make_facts())
    _, doc_numbers = render_documents(docs)
    with_docs = check(d, ctx(sheet=sheet, documents=docs, document_numbers=doc_numbers))
    assert with_docs.finding is not None and with_docs.finding.unverified_numbers == []
    assert with_docs.finding.confidence == 0.35


# -- verification specs ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"start_date": "2026-12-01"}, "start date 2026-12-01 is not the run date 2026-12-12"),
        ({"start_date": "next week"}, "start date next week is not the run date"),
        ({"horizon_days": 400}, "horizon of 400 days is outside 1 to 365 days"),
        ({"horizon_days": 0}, "horizon of 0 days is outside 1 to 365 days"),
        ({"subject": "TSLA"}, "subject 'TSLA' is not a symbol"),
        ({"benchmark": None}, "needs a benchmark symbol"),
        ({"benchmark": "NVDA"}, "needs a benchmark symbol"),
        ({"metric": Metric.MANUAL}, "cannot be scored by code"),
        ({"metric": Metric.TOTAL_RETURN, "threshold": None}, "comparator and a finite threshold"),
        (
            {"metric": Metric.PRICE_LEVEL, "subject": "PORTFOLIO", "benchmark": None},
            "not defined for the whole portfolio",
        ),
        (
            {
                "metric": Metric.EVENT_OCCURRED,
                "event_type": "lawsuit",
                "comparator": None,
                "threshold": None,
            },
            "'lawsuit' is not a known event type",
        ),
        # percentages written as whole numbers instead of fractions
        ({"threshold": -5.0}, "threshold -5 is outside -1 to 1"),
        (
            {"metric": Metric.MAX_DRAWDOWN, "benchmark": None, "threshold": -15.0},
            "threshold -15 is outside -1 to 0",
        ),
        (
            {"metric": Metric.REALIZED_VOL, "benchmark": None, "threshold": 45.0},
            "threshold 45 is outside 0 to 3",
        ),
    ],
)
def test_unscorable_verification_is_removed(changes, message):
    out = check(draft(verification=spec(**changes), confidence=0.6))
    assert out.finding is not None
    assert out.finding.verification is None and out.finding.confidence is None
    assert any(message in p for p in out.problems), out.problems


def test_scorable_verification_is_kept():
    c = ctx()
    kept, note = check_verification(spec(subject="nvda"), c)
    assert note is None and kept is not None
    assert (kept.subject, kept.benchmark, kept.horizon_days) == ("NVDA", "SPY", 30)
    assert kept.start_date.isoformat() == "2026-12-12"
    event, note = check_verification(
        spec(
            metric=Metric.EVENT_OCCURRED,
            subject="GOOG",
            benchmark="SPY",
            comparator=None,
            threshold=None,
            event_type="sec_filing:8-K",
        ),
        c,
    )
    assert note is None and event is not None
    assert event.benchmark is None and event.event_type == "sec_filing:8-K"
    portfolio, note = check_verification(
        spec(metric=Metric.MAX_DRAWDOWN, subject="PORTFOLIO", benchmark=None, threshold=-0.1), c
    )
    assert note is None and portfolio is not None


# -- instruments, kinds and hedge wording ----------------------------------------------


def test_unknown_instruments_are_removed_and_kind_is_coerced():
    out = check(
        draft(instrument_keys=["NVDA", "TSLA", "soxx 270115p00200000"], kind=FindingKind.HEDGE),
        allowed_kinds=(FindingKind.RISK, FindingKind.EXPOSURE),
    )
    assert out.finding is not None
    assert out.finding.kind is FindingKind.RISK
    assert out.finding.instrument_keys == ["NVDA", "SOXX 270115P00200000"]
    assert any("'TSLA' is not in this run's facts" in p for p in out.problems)
    assert any("filed as 'risk'" in p for p in out.problems)


HEDGE_EVIDENCE = [fact("hedging.suggestions[h1].effectiveness", "effectiveness")]


def hedge(body: str, **kw: Any) -> DraftFinding:
    return draft(
        title="A QQQ put would cover part of the NVDA and SOXX cluster",
        body=body,
        kind=FindingKind.HEDGE,
        topic=Topic.HEDGE,
        instrument_keys=kw.pop("instrument_keys", ["QQQ 270115P00500000"]),
        evidence=HEDGE_EVIDENCE,
        suggested_action=kw.pop("suggested_action", None),
        **kw,
    )


@pytest.mark.parametrize(
    "body",
    [
        "You should buy 1 QQQ put to protect the cluster.",
        "Buy QQQ puts before earnings.",
        "We recommend this alternative.",
        "This hedge is risk-free and safe.",
        "Semiconductors will fall next month.",
        "建议您买入 QQQ 看跌期权。",
        "该方案稳赚不赔。",
        "成本不高。买入 QQQ 看跌期权即可。",
    ],
)
def test_hedge_findings_with_order_language_are_rejected(body):
    out = check(hedge(body), agent="hedge")
    assert out.finding is None
    assert out.rejected is not None and "order-like or promotional wording" in out.rejected


def test_analytic_hedge_wording_passes():
    body = (
        "One way to reduce this exposure would be the QQQ put in the computed table; its "
        "effectiveness is 0.42. Short positions can lose more than shown in scenarios."
    )
    out = check(hedge(body), agent="hedge")
    assert out.finding is not None, out.rejected
    assert out.finding.unverified_numbers == []


def test_hedge_naming_an_instrument_outside_the_suggestions_is_rejected():
    out = check(hedge("One way would be a put.", instrument_keys=["TSLA"]), agent="hedge")
    assert out.finding is None
    assert "TSLA" in (out.rejected or "")


def test_banned_phrases_report_the_matches():
    assert banned_phrases("Sell 2 contracts. You should act.") == ["You should", "Sell 2"]
    assert banned_phrases("Selling pressure eased; the write-up explains it.") == []


def test_problems_are_written_in_the_run_language():
    c = ctx(lang="zh")
    out = check(draft(evidence=[fact("nope")]), c)
    assert out.rejected == "引用的依据在本次复盘的数据或文件中都不存在。"
    removed = check(draft(verification=spec(horizon_days=999)), c)
    assert removed.problems == ["已移除验证条件：期限 999 天不在 1 到 365 天之间。"]


def test_numbers_in_a_removed_verification_statement_are_still_checked():
    d = draft(verification=spec(horizon_days=999, statement="NVDA falls 37% in 999 days"))
    out = check(d)
    assert out.finding is not None and out.finding.verification is None
    assert out.finding.unverified_numbers == ["37%"]
    assert NVDA_EARNINGS_ID  # imported fixture id stays in use for the pipeline tests


def test_hedge_verification_statement_is_checked_for_order_language():
    body = "One way to reduce this exposure would be the QQQ put in the computed table."
    for horizon in (30, 999):  # kept and removed specs alike
        v = spec(
            statement="Semiconductors will fall more than 5% within 30 days", horizon_days=horizon
        )
        out = check(hedge(body, verification=v), agent="hedge")
        assert out.finding is None
        assert "will fall" in (out.rejected or "")


# -- real-run fixes: direction of verifications, findings about the sheet, headlines ---

DRAWDOWN_WARNING = dict(
    title="NVDA could see a deep drawdown",
    body="NVDA is 22.3% of net liquidation with a volatility of 52.1%.",
    severity=Severity.WARNING,
    kind=FindingKind.RISK,
    topic=Topic.DRAWDOWN,
    evidence=[fact("portfolio.positions[NVDA].weight"), fact("risk.positions[NVDA].volatility")],
    confidence=0.3,
)


def _drawdown(comparator: str, statement: str, **kw: Any) -> DraftVerification:
    return spec(
        metric=Metric.MAX_DRAWDOWN,
        benchmark=None,
        comparator=comparator,
        threshold=-0.08,
        statement=statement,
        **kw,
    )


@pytest.mark.parametrize(
    ("verification", "kept"),
    [
        # the adverse outcome the warning is about: a hit means the warning was right
        (_drawdown("lt", "NVDA falls more than 8% from its peak within 30 days"), True),
        # the benign outcome, by comparator and by wording
        (_drawdown("gt", "NVDA's drawdown stays under 8% within 30 days"), False),
        (_drawdown("lt", "The drawdown will stay under 8%"), False),
        (_drawdown("lt", "回撤不超过 8%"), False),
        (spec(comparator="gt", threshold=-0.05, statement="NVDA keeps pace with SPY"), False),
        (
            spec(
                metric=Metric.REALIZED_VOL,
                benchmark=None,
                comparator="lt",
                threshold=0.4,
                statement="NVDA volatility drops below 40%",
            ),
            False,
        ),
        (
            spec(
                metric=Metric.TOTAL_RETURN,
                benchmark=None,
                comparator="gt",
                threshold=-0.1,
                statement="NVDA loses less than 10%",
            ),
            False,
        ),
    ],
)
def test_verification_must_state_the_adverse_outcome(verification, kept):
    out = check(draft(**DRAWDOWN_WARNING, verification=verification))
    assert out.finding is not None
    assert (out.finding.verification is not None) is kept, out.problems
    if not kept:
        assert out.finding.confidence is None
        assert any("benign outcome" in p for p in out.problems), out.problems


def test_direction_is_not_judged_for_info_or_for_a_short_position():
    info = dict(DRAWDOWN_WARNING, severity=Severity.INFO)
    out = check(draft(**info, verification=_drawdown("gt", "NVDA falls less than 8%")))
    assert out.finding is not None and out.finding.verification is not None

    facts = make_facts(hedging=HEDGING)
    facts.portfolio.positions[1].weight = -0.1517  # short GOOG shares
    c = ValidationContext.build(facts, review=REVIEW)
    rally = spec(
        metric=Metric.TOTAL_RETURN,
        subject="GOOG",
        benchmark=None,
        comparator="gt",
        threshold=0.1,
        statement="GOOG rises more than 10% within 30 days",
    )
    out = check(draft(**DRAWDOWN_WARNING, verification=rally), c)
    assert out.finding is not None and out.finding.verification is not None


@pytest.mark.parametrize(
    ("title", "body", "topic"),
    [
        ("The fact sheet is truncated", "Some data is not shown.", Topic.DATA_QUALITY),
        ("Privacy masking hid the dividend date", "The date is unclear.", Topic.DISTRIBUTION),
        ("数据表被截断", "部分事件未显示。", Topic.DATA_QUALITY),
        ("Missing details", "The sheet shows [amount hidden] for the cash.", Topic.DATA_QUALITY),
    ],
)
def test_findings_about_the_sheet_itself_are_rejected(title, body, topic):
    out = check(draft(title=title, body=body, topic=topic))
    assert out.finding is None
    assert "about the fact sheet" in (out.rejected or "")


@pytest.mark.parametrize(
    ("title", "topic"),
    [
        ("EXMP omitted from a major index", Topic.CORPORATE_ACTION),
        ("EXMP omitted its quarterly dividend", Topic.DISTRIBUTION),
        ("GOOG faces an EU privacy fine", Topic.NEWS),
        ("NVDA left out of the index rebalance", Topic.CORPORATE_ACTION),
        ("Redacted exhibit in the EXMP 8-K", Topic.FILING),
        ("GOOG 隐私诉讼", Topic.NEWS),
    ],
)
def test_real_findings_that_use_omission_words_are_kept(title, topic):
    out = check(draft(title=title, body="NVDA is 22.3% of net liquidation.", topic=topic))
    assert out.finding is not None, out.rejected


def test_omission_words_still_reject_a_data_quality_finding_or_one_about_the_sheet():
    out = check(draft(title="Several holdings omitted", body="x", topic=Topic.DATA_QUALITY))
    assert out.finding is None
    out = check(
        draft(title="Dividend amounts left out", body="The fact sheet shows [amount hidden].")
    )
    assert out.finding is None


def test_a_data_gap_mentioned_inside_a_real_finding_is_kept():
    body = "NVDA is 22.3% of net liquidation; its volatility is missing for this run."
    out = check(draft(body=body))
    assert out.finding is not None


NEWS_ID = "abcdef0123456789"


def _news_ctx() -> ValidationContext:
    facts = make_facts(hedging=HEDGING)
    facts.events.recent.append(
        {
            "id": NEWS_ID,
            "type": "news",
            "severity": "info",
            "symbol": "GOOG",
            "date": "2026-12-11",
            "title": "Anthropic has committed at least $121.3 Billion to Google Cloud",
            "url": "https://news.example.com/goog",
            "source": "news_rss",
            "payload": {},
        }
    )
    return ValidationContext.build(facts, review=REVIEW)


def test_a_finding_on_headlines_only_is_capped_at_info_and_says_so():
    c = _news_ctx()
    rumour = draft(
        title="Large cloud commitment reported for Alphabet",
        body="A headline reports a commitment of $121.3 billion to Google Cloud.",
        severity=Severity.WARNING,
        kind=FindingKind.EVENT,
        topic=Topic.NEWS,
        instrument_keys=["GOOG"],
        evidence=[DraftEvidence(kind=EvidenceKind.EVENT, ref=NEWS_ID, label="headline")],
    )
    out = check(rumour, c, agent="events")
    assert out.finding is not None
    assert out.finding.severity is Severity.INFO
    assert out.finding.body.endswith(
        "Headline only: not confirmed by a filing or by the computed facts."
    )
    assert out.finding.unverified_numbers == []  # copied exactly, with its unit
    assert any("only on news headlines" in p for p in out.problems)

    # The same figure converted with the wrong unit is flagged.
    wrong = rumour.model_copy(update={"body": "据报道承诺金额为 121.3 亿美元。仅依据新闻标题。"})
    out = check(wrong, c, agent="events")
    assert out.finding is not None and out.finding.unverified_numbers == ["121.3 亿"]
    assert out.finding.body == "据报道承诺金额为 121.3 亿美元。仅依据新闻标题。"  # marker present

    # A finding that also cites computed facts is not headline-only.
    backed = rumour.model_copy(
        update={"evidence": [*rumour.evidence, fact("portfolio.positions[GOOG].weight")]}
    )
    out = check(backed, c, agent="events")
    assert out.finding is not None and out.finding.severity is Severity.WARNING


# -- evidence must be something the agent was shown -------------------------------------


def test_whole_sections_and_paths_the_agent_never_saw_are_not_evidence():
    facts = make_facts()
    events = ROLES[RoleName.EVENTS]
    sheet = build_role_sheet(facts, events.groups, redact=True, review=REVIEW)
    c = ValidationContext.build(facts, sheet=sheet, review=REVIEW)
    for ref in ("portfolio", "settings", "events", "portfolio.net_liquidation"):
        out = check(
            draft(
                title="NVDA faces a going-concern warning",
                body="A going-concern warning was filed.",
                severity=Severity.CRITICAL,
                kind=FindingKind.EVENT,
                topic=Topic.FILING,
                evidence=[fact(ref)],
            ),
            c,
            agent="events",
        )
        assert out.finding is None, ref
        assert out.rejected == "None of the cited evidence exists in this run's facts or documents."
        assert any("was not in the fact sheet" in p for p in out.problems), (ref, out.problems)
    # A leaf line and a field of a one-line record that the sheet shows still count.
    assert f"events.recent[{EXMP_8K_ID}] = " in sheet.text
    for ref in ("settings.events_ahead_days", f"events.recent[{EXMP_8K_ID}].title"):
        assert ref.split(".")[0] in sheet.text
        out = check(draft(evidence=[fact(ref)]), c, agent="events")
        assert out.finding is not None, ref
        assert out.finding.evidence[0].resolved, ref
    # Event ids count only when the sheet (or a document) showed them.
    risk = ROLES[RoleName.PORTFOLIO_RISK]
    risk_sheet = build_role_sheet(facts, risk.groups, redact=True, review=REVIEW)
    assert EXMP_8K_ID not in risk_sheet.text
    rc = ValidationContext.build(facts, sheet=risk_sheet, review=REVIEW)
    event_only = draft(evidence=[DraftEvidence(kind=EvidenceKind.EVENT, ref=EXMP_8K_ID, label="e")])
    assert check(event_only, rc).finding is None
    assert check(event_only, c, agent="events").finding is not None
    # Without a sheet (tests, tools) every path of the facts still resolves.
    assert check(draft(evidence=[fact("portfolio.net_liquidation")])).finding is not None
