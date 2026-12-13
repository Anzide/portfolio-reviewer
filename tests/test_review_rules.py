"""Rule findings on hand-built facts: thresholds, evidence paths, dedupe keys."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

import pytest

import portfolio_reviewer.review.rules as rules_module
from portfolio_reviewer.config import Config
from portfolio_reviewer.events.models import EventSeverity, EventType
from portfolio_reviewer.findings.models import EvidenceKind, FindingKind, Severity
from portfolio_reviewer.review.models import (
    EventsFacts,
    PortfolioFacts,
    PositionRow,
    ReviewFacts,
    ThesesFacts,
    ThesisItem,
)
from portfolio_reviewer.review.rules import RuleParams, canonical_path, finding_id, rule_findings

AS_OF = date(2026, 12, 11)
CREATED = datetime(2026, 12, 12, 15, 0, tzinfo=UTC)


def row(symbol: str, weight: float) -> PositionRow:
    return PositionRow(
        key=symbol,
        symbol=symbol,
        asset_class="equity",
        quantity=10,
        price=100.0,
        market_value=weight * 100_000,
        weight=weight,
    )


def facts(run_id: str = "run-a", lang: str = "en", **sections: Any) -> ReviewFacts:
    return ReviewFacts(
        run_id=run_id,
        kind="weekly",
        as_of=AS_OF,
        generated_at=CREATED,
        language=lang,
        portfolio=PortfolioFacts(
            account_label="Account 1",
            as_of=AS_OF,
            base_currency="USD",
            net_liquidation=100_000.0,
            cash=10_000.0,
            cash_weight=0.10,
            gross_position_value=90_000.0,
            positions=[row("NVDA", 0.30), row("GOOG", 0.25)],
        ),
        **sections,
    )


def scenario(sid: str, mode: str, pnl_pct: float, refused: bool = False) -> dict[str, Any]:
    return {
        "id": sid,
        "mode": mode,
        "kind": "historical" if mode == "replay" else "hypothetical",
        "title": f"Scenario {sid}",
        "pnl_pct": None if refused else pnl_pct,
        "refused": refused,
    }


def event(eid: str, symbol: str | None, severity: EventSeverity, day: date) -> dict[str, Any]:
    return {
        "id": eid,
        "type": EventType.SEC_FILING.value,
        "severity": severity.value,
        "symbol": symbol,
        "symbols": [symbol] if symbol else [],
        "date": day.isoformat(),
        "date_status": "occurred",
        "title": f"Filing {eid}",
        "source": "sec_edgar",
        "url": f"https://www.sec.gov/{eid}",
    }


def run(f: ReviewFacts, config: Config | None = None, **kw):
    return rule_findings(f, config or Config(), created_at=CREATED, **kw)


def keyed(result) -> dict[str, Any]:
    return {f.dedupe_key: f for f in result.findings}


# -- paths ----------------------------------------------------------------------------


def test_canonical_path_uses_list_keys_or_indexes():
    data = {
        "portfolio": {"positions": [{"key": "NVDA", "weight": 0.3}, {"key": "GOOG"}]},
        "results": [{"check_id": "a", "facts": {"share": 0.2}}, {"check_id": "a"}],
        "odd": {"weird name": 1},
    }
    assert canonical_path(data, "portfolio.positions.1.key") == "portfolio.positions[GOOG].key"
    assert canonical_path(data, "portfolio.positions[NVDA].weight") == (
        "portfolio.positions[NVDA].weight"
    )
    assert canonical_path(data, "results.0.facts.share") == "results[0].facts.share"
    assert canonical_path(data, "odd.weird name") == "odd[weird name]"
    assert canonical_path(data, "results.5.facts") is None
    assert canonical_path(data, "portfolio.missing") is None


# -- stress ---------------------------------------------------------------------------


def test_stress_watch_and_warning_levels():
    results = [
        scenario("equity_bear", "consistent", -0.12),
        scenario("equity_bear", "isolated", -0.30),  # isolated mode is not used
        scenario("covid_2020", "replay", -0.40, refused=True),  # refused: no total
        scenario("rates_up", "consistent", -0.02),
    ]
    found = keyed(run(facts(scenarios={"results": results})))
    stress = found["rules:stress:portfolio"]
    assert stress.severity is Severity.WATCH and stress.kind is FindingKind.STRESS
    assert stress.title == (
        'Stress test: applying "Scenario equity_bear" to today\'s holdings gives a 12.0% loss'
    )
    assert "1 of 2 scenarios" in stress.body
    ev = stress.evidence[0]
    assert ev.ref == "scenarios.results[0].pnl_pct" and ev.resolved and ev.value == "-0.12"
    results[3] = scenario("rates_up", "consistent", -0.22)
    worse = keyed(run(facts(scenarios={"results": results})))["rules:stress:portfolio"]
    assert worse.severity is Severity.WARNING and "22.0%" in worse.title
    assert "2 of 2 scenarios" in worse.body
    calm = [scenario("equity_bear", "consistent", -0.09)]
    assert "rules:stress:portfolio" not in keyed(run(facts(scenarios={"results": calm})))
    custom = run(facts(scenarios={"results": calm}), params=RuleParams(stress_loss_watch=0.05))
    assert "rules:stress:portfolio" in keyed(custom)


# A scenario is applied to today's holdings; it is not a forecast of what will happen.
FORECAST_WORDS_EN = ("will lose", "would cost", "will cost", "would lose", "expected")
FORECAST_WORDS_ZH = ("将亏损", "将会", "预计", "会亏损")


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_stress_finding_is_a_computed_result_not_a_forecast(lang):
    worst = scenario("covid_2020", "replay", -0.498)
    worst["title"] = "COVID crash, 2020" if lang == "en" else "2020 年新冠疫情暴跌"
    results = [worst, scenario("equity_bear", "consistent", -0.12)]
    stress = keyed(run(facts(lang=lang, scenarios={"results": results})))["rules:stress:portfolio"]
    text = stress.title + "\n" + stress.body
    banned = FORECAST_WORDS_EN if lang == "en" else FORECAST_WORDS_ZH
    assert not [w for w in banned if w in text], text
    assert worst["title"] in stress.title and worst["title"] in stress.body
    assert "covid_2020" not in text  # named by its title, not its id
    assert "49.8%" in stress.title
    if lang == "en":
        assert stress.title == (
            'Stress test: applying "COVID crash, 2020" to today\'s holdings gives a 49.8% loss'
        )
        assert "not a forecast" in stress.body
    else:
        assert (
            stress.title == "压力测试：把“2020 年新冠疫情暴跌”套用到当前持仓，计算结果为亏损 49.8%"
        )
        assert "不是预测" in stress.body


def test_stress_scenario_without_title_is_named_by_its_id():
    nameless = scenario("equity_bear", "consistent", -0.15)
    del nameless["title"]
    stress = keyed(run(facts(scenarios={"results": [nameless]})))["rules:stress:portfolio"]
    assert '"equity_bear"' in stress.title and "None" not in stress.title + stress.body


# -- concentration --------------------------------------------------------------------


def test_cluster_risk_share_threshold_from_config():
    clusters = [
        {"id": 1, "members": ["SOXX", "NVDA"], "weight": 0.45, "risk_share": 0.62,
         "mean_correlation": 0.81},
        {"id": 2, "members": ["GLD", "IEF"], "weight": 0.10, "risk_share": 0.05,
         "mean_correlation": 0.72},
    ]  # fmt: skip
    found = keyed(run(facts(risk={"clusters": clusters})))
    cluster = found["rules:risk.cluster:NVDA+SOXX"]
    assert cluster.severity is Severity.WARNING
    assert cluster.title == "2 positions that move together carry 62.0% of portfolio risk"
    assert "Average correlation 0.81" in cluster.body and "50%" in cluster.body
    assert [e.ref for e in cluster.evidence][0] == "risk.clusters[1].risk_share"
    assert all(e.resolved for e in cluster.evidence)
    assert len([k for k in found if k.startswith("rules:risk.cluster")]) == 1
    config = Config()
    config.review.cluster_risk_share_warning = 0.70
    assert not [k for k in keyed(run(facts(risk={"clusters": clusters}), config)) if "cluster" in k]


def test_issuer_concentration_counts_only_look_through_names():
    lines = [
        {"id": "cik:0001045810", "label": "NVIDIA Corp", "symbols": ["NVDA"], "weight": 0.24,
         "direct_base": 21_000.0, "look_through_base": 3_000.0},
        {"id": "cik:0001652044", "label": "Alphabet", "symbols": ["GOOG"], "weight": 0.25,
         "direct_base": 25_000.0, "look_through_base": 0.0},  # held directly: housekeeping's
        {"id": "cusip6:000000", "label": "Small Co", "symbols": ["SMLL"], "weight": 0.04,
         "direct_base": 0.0, "look_through_base": 4_000.0},
    ]  # fmt: skip
    found = keyed(run(facts(exposure={"concentration_issuer": {"lines": lines}})))
    nvda = found["rules:concentration.issuer:cik:0001045810"]
    assert nvda.severity is Severity.WARNING  # 24% >= the 20% warning level
    assert nvda.title == "NVIDIA Corp is 24.0% of the account, counting fund holdings"
    assert "21.0%" in nvda.body and "3.0%" in nvda.body
    assert nvda.evidence[0].ref == "exposure.concentration_issuer.lines[cik:0001045810].weight"
    assert nvda.evidence[0].resolved
    assert not any("0001652044" in k or "000000" in k for k in found)


# -- events and theses ------------------------------------------------------------------


def test_events_high_severity_for_held_names_only():
    events = EventsFacts(
        recent=[
            event("e1", "NVDA", EventSeverity.HIGH, date(2026, 12, 10)),
            event("e2", "AAPL", EventSeverity.CRITICAL, date(2026, 12, 10)),  # not held
            event("e3", None, EventSeverity.CRITICAL, date(2026, 12, 10)),  # market-wide
        ],
        upcoming=[
            event("e4", "GOOG", EventSeverity.CRITICAL, date(2026, 12, 15)),
            event("e5", "GOOG", EventSeverity.MEDIUM, date(2026, 12, 16)),
        ],
    )
    found = keyed(run(facts(events=events)))
    assert set(found) == {"rules:event:e1", "rules:event:e4"}
    assert found["rules:event:e1"].severity is Severity.WATCH
    assert found["rules:event:e4"].severity is Severity.WARNING
    assert found["rules:event:e4"].title == "GOOG: Filing e4"
    assert "coming up on 2026-12-15" in found["rules:event:e4"].body
    evidence = found["rules:event:e1"].evidence
    assert (evidence[0].kind, evidence[0].ref, evidence[0].resolved) == (
        EvidenceKind.EVENT,
        "e1",
        True,
    )
    refs = [e.ref for e in evidence[1:3]]
    assert refs == ["events.recent[e1].date", "events.recent[e1].severity"]
    assert evidence[3].kind is EvidenceKind.DOCUMENT


def hk_result(check_id: str, family: str, severity: Severity, key: str, **kw: Any) -> dict:
    return {
        "check_id": check_id,
        "family": family,
        "severity": severity.value,
        "title": kw.pop("title", f"Result {key}"),
        "body": "Body.",
        "as_of": AS_OF.isoformat(),
        "dedupe_key": key,
        **kw,
    }


def housekeeping(*results: dict) -> dict[str, Any]:
    return {"account_id": "account-1", "as_of": AS_OF.isoformat(), "results": list(results)}


def pending_8k(eid: str, items: list[str], severity: Severity, form: str = "8-K") -> dict:
    """A corporate.pending result for an 8-K, as the housekeeping check writes it."""
    return hk_result(
        "corporate.pending",
        "corporate_actions",
        severity,
        f"corporate.pending:account-1:sec:{eid}",
        title=f"NVDA: {form} filed on 2026-11-20",
        facts={
            "event_id": eid,
            "event_type": "sec_filing",
            "form": form,
            "items": items,
            "filed": "2026-11-20",
            "url": f"https://www.sec.gov/{eid}",
            "reason": "bankruptcy" if "1.03" in items else "items",
            "election_deadline": None,
        },
        instrument_keys=["NVDA"],
    )


def test_housekeeping_findings_keep_deadline_and_tax_flag():
    wash = hk_result(
        "tax.wash_sale.window",
        "tax",
        Severity.WATCH,
        "tax.wash_sale.window:account-1:NVDA",
        deadline="2027-01-05",
        tax_pro=True,
    )
    found = keyed(run(facts(housekeeping=housekeeping(wash))))
    f = found["tax.wash_sale.window:account-1:NVDA"]
    assert f.kind is FindingKind.HOUSEKEEPING and f.severity is Severity.WATCH
    assert f.deadline == date(2027, 1, 5) and f.tax_pro is True
    assert any(e.ref.endswith(".deadline") and e.resolved for e in f.evidence)


def test_routine_8k_follows_the_event_severity_table():
    """The housekeeping corporate-action check flags 8-K items 1.01, 2.01, 3.01,
    3.03 and 5.03 as warnings; the finding follows the 8-K's own severity in
    the SEC event table instead, and is an event, not account housekeeping."""
    low = event("e-low", "NVDA", EventSeverity.LOW, date(2026, 11, 20))  # 5.03 bylaws
    low["payload"] = {"form": "8-K", "items": ["5.03", "9.01"]}
    high = event("e-high", "NVDA", EventSeverity.HIGH, date(2026, 11, 21))  # 3.01 listing
    high["payload"] = {"form": "8-K", "items": ["3.01"]}
    crit = event("e-crit", "NVDA", EventSeverity.CRITICAL, date(2026, 11, 22))  # 1.03
    crit["payload"] = {"form": "8-K", "items": ["1.03"]}
    tender = hk_result(
        "corporate.pending",
        "corporate_actions",
        Severity.WARNING,
        "corporate.pending:account-1:sec:e-tender",
        facts={"event_id": "e-tender", "form": "SC TO-T", "items": [], "reason": "tender"},
    )
    report = housekeeping(
        pending_8k("e-low", ["5.03"], Severity.WARNING),
        pending_8k("e-high", ["3.01"], Severity.WARNING),
        pending_8k("e-crit", ["1.03"], Severity.CRITICAL),
        tender,
    )
    found = keyed(run(facts(housekeeping=report, events=EventsFacts(recent=[crit, high, low]))))
    routine = found["corporate.pending:account-1:sec:e-low"]
    assert (routine.kind, routine.severity) == (FindingKind.EVENT, Severity.INFO)
    assert routine.instrument_keys == ["NVDA"]
    flagged = found["corporate.pending:account-1:sec:e-high"]
    assert (flagged.kind, flagged.severity) == (FindingKind.EVENT, Severity.WARNING)
    bankrupt = found["corporate.pending:account-1:sec:e-crit"]
    assert (bankrupt.kind, bankrupt.severity) == (FindingKind.EVENT, Severity.CRITICAL)
    # The filing is cited as the event it is.
    cited = [(e.kind, e.ref, e.resolved) for e in flagged.evidence if e.kind is EvidenceKind.EVENT]
    assert cited == [(EvidenceKind.EVENT, "e-high", True)]
    # One finding per filing: the event rule does not repeat the flagged 8-Ks.
    assert "rules:event:e-high" not in found and "rules:event:e-crit" not in found
    # A tender offer needs an election through the broker: still housekeeping.
    offer = found["corporate.pending:account-1:sec:e-tender"]
    assert (offer.kind, offer.severity) == (FindingKind.HOUSEKEEPING, Severity.WARNING)


def test_8k_outside_the_event_window_uses_the_item_table():
    """When the filing is older than the events in the facts, the severity
    comes from the 8-K item table (an amendment one step lower)."""
    report = housekeeping(
        pending_8k("old-low", ["5.03"], Severity.WARNING),
        pending_8k("old-high", ["3.01"], Severity.WARNING),
        pending_8k("old-amend", ["3.01"], Severity.WARNING, form="8-K/A"),
    )
    found = keyed(run(facts(housekeeping=report)))
    severities = {k.rsplit(":", 1)[1]: (f.kind, f.severity) for k, f in found.items()}
    assert severities == {
        "old-low": (FindingKind.EVENT, Severity.INFO),
        "old-high": (FindingKind.EVENT, Severity.WARNING),
        "old-amend": (FindingKind.EVENT, Severity.INFO),
    }
    assert all(e.kind is not EvidenceKind.EVENT for f in found.values() for e in f.evidence)


def test_8k_severity_carried_by_the_housekeeping_check_wins():
    """corporate.pending writes the event's own severity into its facts; the
    finding follows it even when the run has no event row and the items
    alone would grade the filing differently."""
    carried = pending_8k("carried", ["5.03"], Severity.WARNING)
    carried["facts"]["event_severity"] = EventSeverity.HIGH.value
    lowered = pending_8k("lowered", ["3.01"], Severity.WARNING)
    lowered["facts"]["event_severity"] = EventSeverity.MEDIUM.value
    found = keyed(run(facts(housekeeping=housekeeping(carried, lowered))))
    severities = {k.rsplit(":", 1)[1]: f.severity for k, f in found.items()}
    assert severities == {"carried": Severity.WARNING, "lowered": Severity.INFO}


def test_event_title_does_not_repeat_the_symbol():
    filing = event("e7", "NVDA", EventSeverity.HIGH, date(2026, 12, 10))
    filing["title"] = "NVDA: 8-K, Departure of Directors or Officers"
    found = keyed(run(facts(events=EventsFacts(recent=[filing]))))
    assert found["rules:event:e7"].title == "NVDA: 8-K, Departure of Directors or Officers"
    zh = event("e8", "NVDA", EventSeverity.HIGH, date(2026, 12, 10))
    zh["title"] = "NVDA：8-K，董事或高管离任或任命"
    found = keyed(run(facts(lang="zh", events=EventsFacts(recent=[zh]))))
    assert found["rules:event:e8"].title == "NVDA：8-K，董事或高管离任或任命"


def test_broken_thesis_finding_in_chinese():
    thesis = {
        "id": "th1",
        "symbol": "NVDA",
        "invalidation": [
            {"id": "c1", "description": "跌破 100 美元", "kind": "quant", "metric": "price"},
            {"id": "c2", "description": "权重超过 20%", "kind": "quant", "metric": "weight"},
        ],
    }
    check = {
        "id": "chk",
        "thesis_id": "th1",
        "checked_at": CREATED.isoformat(),
        "verdict": "broken",
        "rationale": "2 个条件中有 1 个触发。",
        "conditions": [
            {"condition_id": "c1", "state": "ok", "observed_value": 120.0},
            {"condition_id": "c2", "state": "triggered", "observed_value": 0.3},
        ],
    }
    intact = {**check, "id": "chk2", "thesis_id": "th2", "verdict": "intact"}
    theses = ThesesFacts(
        items=[
            ThesisItem(thesis=thesis, check=check),
            ThesisItem(thesis={**thesis, "id": "th2", "symbol": "GOOG"}, check=intact),
        ]
    )
    found = keyed(run(facts(lang="zh", theses=theses)))
    f = found["rules:thesis.broken:th1"]
    assert f.title == "NVDA 的投资逻辑已被推翻：2 个条件中有 1 个触发"
    assert "权重超过 20%（观测值：30.0%）" in f.body
    assert f.kind is FindingKind.THESIS and f.instrument_keys == ["NVDA"]
    refs = [e.ref for e in f.evidence]
    assert refs == [
        "theses.items[NVDA].check.verdict",
        "theses.items[NVDA].check.conditions[c2].observed_value",
    ]
    assert all(e.resolved for e in f.evidence)
    assert "rules:thesis.broken:th2" not in found


# -- identity and robustness --------------------------------------------------------------


def test_dedupe_keys_are_stable_across_runs():
    results = [scenario("equity_bear", "consistent", -0.15)]
    first = run(facts("run-a", scenarios={"results": results})).findings[0]
    second = run(facts("run-b", scenarios={"results": results})).findings[0]
    assert first.dedupe_key == second.dedupe_key == "rules:stress:portfolio"
    assert first.id == finding_id("run-a", first.dedupe_key) != second.id


def test_failing_rule_group_is_reported_and_others_run(monkeypatch):
    def boom(ctx):
        raise KeyError("synthetic")

    monkeypatch.setitem(rules_module.RULE_GROUPS, "events", boom)
    results = [scenario("equity_bear", "consistent", -0.15)]
    result = run(facts(scenarios={"results": results}))
    assert "KeyError" in result.errors["events"]
    assert [f.dedupe_key for f in result.findings] == ["rules:stress:portfolio"]


def test_empty_facts_give_no_findings():
    result = run(facts())
    assert result.findings == [] and result.errors == {}


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_every_message_has_both_languages(lang):
    for key, text in rules_module.MESSAGES.items():
        assert text.get(lang), (key, lang)


def test_event_date_status_is_translated():
    upcoming = event("e9", "GOOG", EventSeverity.HIGH, date(2026, 12, 15))
    upcoming["date_status"] = "estimated"
    found = keyed(run(facts(lang="zh", events=EventsFacts(upcoming=[upcoming]))))
    body = found["rules:event:e9"].body
    assert "estimated" not in body and "预计" in body
    found = keyed(run(facts(events=EventsFacts(upcoming=[upcoming]))))
    assert "(date estimated)" in found["rules:event:e9"].body


# Words the Chinese glossary rules out (thesis is 投资逻辑, net liquidation is
# 净清算价值, a finding is 提醒, to score is 评分, "you" is 你).
BANNED_ZH = ("论点", "净资产", "您", "结论", "打分", "LLM 后端")


def test_chinese_messages_follow_the_glossary():
    from portfolio_reviewer import cli, engine
    from portfolio_reviewer.review import facts as facts_module
    from portfolio_reviewer.review import rules as rules_module

    for module in (rules_module, facts_module, engine, cli):
        for key, text in module.MESSAGES.items():
            for word in BANNED_ZH:
                assert word not in text["zh"], (module.__name__, key, word)


@pytest.mark.parametrize(
    ("metric", "value", "shown"),
    [
        ("weight", 0.3391, "(observed: 33.9%)"),
        ("drawdown_from_cost", -0.254, "(observed: -25.4%)"),
        ("drawdown_from_high", -0.31, "(observed: -31.0%)"),
        ("relative_return_since_start", -0.2049, "(observed: -20.5%)"),
        ("price", 1234.5, "(observed: 1,234.50)"),
    ],
)
def test_broken_thesis_shows_the_observed_value_in_the_metric_unit(metric, value, shown):
    thesis = {
        "id": "th1",
        "symbol": "NVDA",
        "invalidation": [
            {"id": "c1", "description": "Condition", "kind": "quant", "metric": metric}
        ],
    }
    check = {
        "id": "chk",
        "thesis_id": "th1",
        "checked_at": CREATED.isoformat(),
        "verdict": "broken",
        "rationale": "1 of 1 conditions triggered.",
        "conditions": [{"condition_id": "c1", "state": "triggered", "observed_value": value}],
    }
    theses = ThesesFacts(items=[ThesisItem(thesis=thesis, check=check)])
    f = keyed(run(facts(theses=theses)))["rules:thesis.broken:th1"]
    assert f"- Condition {shown}" in f.body


def test_evidence_citing_a_next_dates_event_stays_resolved():
    from portfolio_reviewer.findings.models import Evidence, Finding
    from portfolio_reviewer.review.rules import resolve

    events = EventsFacts(
        recent=[event("e1", "NVDA", EventSeverity.HIGH, date(2026, 12, 10))],
        next_dates=[event("n1", "GOOG", EventSeverity.MEDIUM, date(2027, 2, 3))],
    )
    data = facts(events=events).model_dump(mode="json")

    def cites(ref: str) -> Finding:
        return Finding(
            id=f"f-{ref}", run_id="run-a", created_at=CREATED, agent="events",
            kind=FindingKind.EVENT, severity=Severity.WATCH, title="t", body="b",
            evidence=[Evidence(kind=EvidenceKind.EVENT, ref=ref, label="event", resolved=True)],
        )  # fmt: skip

    out = {
        f.id: f.evidence[0].resolved for f in resolve([cites("n1"), cites("e1"), cites("zz")], data)
    }
    assert out == {"f-n1": True, "f-e1": True, "f-zz": False}
