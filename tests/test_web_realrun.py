"""Regression tests for defects found by using the UI end to end in Chinese.

Each test reproduces one of them with synthetic data: inconsistent terms, raw
asset-class keys, a first snapshot flagged as missing data, market-wide events
flooding the calendar, the news-feed switch and the model hint in settings,
raw scenario ids on the hedges tab, a code-written summary explained twice,
finding deadlines and tax tags, and the broker account number on any page.
"""

from __future__ import annotations

import json
import re
from datetime import timedelta

import pytest
import test_web_activity as act
import test_web_portfolio as pf
import test_web_review as rv
from fastapi.testclient import TestClient

from portfolio_reviewer.agents.pipeline import MESSAGES as PIPELINE_MESSAGES
from portfolio_reviewer.config import Config
from portfolio_reviewer.events.models import DateStatus, EventSeverity, EventType, TimeOfDay
from portfolio_reviewer.findings.models import FindingKind, Severity
from portfolio_reviewer.i18n import tr
from portfolio_reviewer.jobs import StageStatus
from portfolio_reviewer.models import BrokerStatement
from portfolio_reviewer.review.models import ReviewReport
from portfolio_reviewer.web import create_app
from portfolio_reviewer.web.catalog import LOCALES_DIR, Catalog
from portfolio_reviewer.web.routes import activity

TODAY = act.TODAY


@pytest.fixture
def home(tmp_path, monkeypatch):
    for env in ("PFR_IBKR_FLEX_TOKEN", "PFR_IBKR_FLEX_QUERY_ID", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setattr(activity, "today", lambda: TODAY)
    return tmp_path


@pytest.fixture
def engine(home):
    return rv.FakeEngine(home)


@pytest.fixture
def client(home, engine):
    return TestClient(create_app(home, engine_factory=lambda: engine), base_url=rv.BASE)


def _values(lang: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(LOCALES_DIR.glob(f"*.{lang}.json")):
        out |= rv._flatten(json.loads(path.read_text("utf-8")))
    return out


def _text(html: str) -> str:
    return rv.visible_text(html)


# -- 1. terminology ---------------------------------------------------------------------------

# Words the glossary replaces, with what it replaces them by.
ZH_FORBIDDEN = {
    "审查": "复盘",
    "论点": "投资逻辑",
    "结论": "提醒",
    "发现": "提醒",
    "仓位": "权重",
    "您": "你",
    "智能体": "agent",
    "审核": "复核",
    "审稿": "复核",
    "评审": "复核",
    "编辑角色": "汇总",
    "评分表": "事后回看",
    "评分记录": "事后回看",
    "账户维护": "账户事务",
    "不完整": "部分",
    "估计": "估算",
    "证据": "依据",
    "LLM 后端": "模型后端",
}


def test_chinese_catalogue_follows_the_glossary():
    problems = []
    for key, value in _values("zh").items():
        for word, use in ZH_FORBIDDEN.items():
            if word in value:
                problems.append(f"{key}: '{word}' -> '{use}': {value}")
        # "review" is 复盘; 评估 is allowed only for "not evaluated".
        if "评估" in re.sub(r"(未|无法|不能|未能|已)评估|评估重叠", "", value):
            problems.append(f"{key}: '评估' -> '复盘': {value}")
        # "LLM backend" is 模型后端, never a bare 后端.
        if re.search(r"(?<!模型)后端", value):
            problems.append(f"{key}: '后端' -> '模型后端': {value}")
    assert not problems, "\n".join(problems[:20])


def test_run_kinds_read_in_glossary_terms():
    """A daily run is 每日检查 / "Daily check", a weekly one 每周复盘 / "Weekly
    review", in every catalogue that names run kinds."""
    zh, en = _values("zh"), _values("en")
    kinds = [k for k in zh if re.search(r"\.(kind|run_kind)\.(daily|weekly)$", k)]
    assert kinds
    for key in kinds:
        daily = key.endswith(".daily")
        assert zh[key] == ("每日检查" if daily else "每周复盘"), key
        assert en[key] == ("Daily check" if daily else "Weekly review"), key


def test_english_catalogue_uses_the_same_terms():
    problems = []
    for key, value in _values("en").items():
        for word in ("finding", "scorecard", "track record"):
            if re.search(rf"\b{word}", value, re.I):
                problems.append(f"{key}: {value}")
        # 模型后端 is "LLM backend" on the English side.
        if re.search(r"(?<!LLM )\bbackends?\b", value, re.I):
            problems.append(f"{key}: 'backend' -> 'LLM backend': {value}")
    assert not problems, "\n".join(problems[:20])


def test_both_languages_still_define_the_same_keys():
    assert Catalog().mismatches() == {}


def test_navigation_reads_in_glossary_terms(home, engine, client):
    rv.set_language(engine, "zh")
    html = client.get("/settings").text
    nav = html.split('class="mainnav"', 1)[1].split("</nav>", 1)[0]
    labels = [re.sub(r"<[^>]+>", "", m).strip() for m in re.findall(r"<a\b[^>]*>(.*?)</a>", nav)]
    # The Jobs page is reached from the bar along the foot.
    jobs = html.split('class="app-bar-label"', 1)[1].split("</strong>", 1)[0].split(">", 1)[1]
    labels.append(jobs.strip())
    assert labels == ["复盘", "持仓", "风险", "事件", "投资逻辑", "提醒", "设置", "任务"]


# -- 2. asset-class labels in the holdings table ----------------------------------------------


def _facts_with_funds() -> dict:
    facts = pf.full_facts("run1")
    rows = facts["portfolio"]["positions"]
    rows.append(dict(rows[2], key="SGOV", symbol="SGOV", asset_class="treasury_bills",
                     sector="Financial Services"))  # fmt: skip
    rows.append(dict(rows[2], key="GLD", symbol="GLD", asset_class="commodity:gold", sector=None))
    rows.append(dict(rows[2], key="PPLT", symbol="PPLT", asset_class="commodity:platinum"))
    return facts


def test_holdings_sector_column_shows_the_asset_class_of_funds(home, engine, client):
    rv.set_language(engine, "zh")
    pf.add_run(engine.store, "run1", facts=_facts_with_funds())
    html = client.get("/holdings").text
    assert "短期国债" in pf.row_of(html, "SGOV")
    assert "Financial Services" not in pf.row_of(html, "SGOV")
    assert "黄金" in pf.row_of(html, "GLD")
    assert "大宗商品" in pf.row_of(html, "PPLT")
    for raw in ("treasury_bills", "commodity:gold", "commodity:platinum"):
        assert raw not in _text(html), raw
    assert "Communication Services" in pf.row_of(html, "GOOG")  # equities keep their sector


# -- 3. a first snapshot is not a data problem ---------------------------------------------


def test_first_snapshot_is_plain_text_without_a_missing_badge(home, engine, client):
    facts = pf.full_facts("run1")
    facts["portfolio"].update(previous_as_of=None, net_liquidation_change=None, changes=[])
    pf.add_run(engine.store, "run1", facts=facts)
    for path in ("/", "/holdings"):
        html = client.get(path).text
        assert "No earlier snapshot" in html, path
        before = html.split("No earlier snapshot", 1)[0][-300:]
        assert "flag-missing" not in before, path


# -- 4. events: market-wide filter and next dates per holding ------------------------------


def _auctions(store, n: int = 6) -> None:
    store.upsert_events([
        act.event(f"macro:TREAS:AUCTION:Bill:{i}", type=EventType.MACRO, subtype="AUCTION:Bill",
                  date=TODAY + timedelta(days=1 + i % 5), title=f"13-week bill auction {i}",
                  severity=EventSeverity.INFO)
        for i in range(n)
    ])  # fmt: skip


def test_events_hide_minor_market_wide_rows_until_asked(home, engine, client):
    engine.store.save_statement(BrokerStatement(snapshot=act.snapshot()))
    act.seed_events(engine.store)
    engine.store.upsert_events([
        act.event("news:goog", type=EventType.NEWS, symbol="GOOG", date=TODAY + timedelta(days=1),
                  title="GOOG headline", severity=EventSeverity.INFO)
    ])  # fmt: skip
    _auctions(engine.store)
    html = client.get("/events").text
    assert "CPI for November 2026" in html  # medium market-wide stays
    assert "GOOG headline" in html  # held names are never filtered
    assert "13-week bill auction" not in html
    assert 'href="/events?market=all"' in html
    assert "Show 6 minor market events" in html
    everything = client.get("/events?market=all").text
    assert everything.count("13-week bill auction") == 6
    assert 'href="/events"' in everything


def test_events_market_toggle_keeps_the_other_filters(home, engine, client):
    engine.store.save_statement(BrokerStatement(snapshot=act.snapshot()))
    _auctions(engine.store)
    html = client.get("/events?type=macro").text
    assert 'href="/events?type=macro&amp;market=all"' in html
    assert client.get("/events?type=macro&market=all").text.count("13-week bill auction") == 6


def _next_date_facts() -> dict:
    facts = pf.full_facts("run1")
    far = act.event("earn:GOOG:2027-03", type=EventType.EARNINGS, symbol="GOOG",
                    date=TODAY + timedelta(days=45), time_of_day=TimeOfDay.AMC,
                    date_status=DateStatus.CONFIRMED, source="earnings_nasdaq",
                    title="GOOG earnings")  # fmt: skip
    facts["events"] = {"next_dates": [far.model_dump(mode="json")]}
    return facts


def test_events_page_lists_the_next_dates_of_every_holding(home, engine, client):
    engine.store.save_statement(BrokerStatement(snapshot=act.snapshot()))
    act.seed_events(engine.store)  # SOXX ex-dividend in three days, GOOG estimate
    pf.add_run(engine.store, "run1", facts=_next_date_facts())
    html = client.get("/events").text
    section = html.split('id="next-dates"', 1)[1].split("</section>", 1)[0]
    assert html.index('id="next-dates"') < html.index("Next 14 days")
    goog = pf.row_of(section, "GOOG")
    assert "Jan 28, 2027" in goog  # from the run's facts, beyond the two-week window
    assert "After the close" in goog and "Confirmed" in goog and "earnings_nasdaq" in goog
    soxx = pf.row_of(section, "SOXX")
    assert "Dec 17, 2026" in soxx  # ex-dividend, from the store
    sgov = pf.row_of(section, "SGOV")
    assert sgov.count("—") >= 2  # nothing known: dashes, not a guess


def test_next_dates_fall_back_to_the_store_and_mark_estimates(home, engine, client):
    engine.store.save_statement(BrokerStatement(snapshot=act.snapshot()))
    act.seed_events(engine.store)
    html = client.get("/events").text  # no run at all
    section = html.split('id="next-dates"', 1)[1].split("</section>", 1)[0]
    goog = pf.row_of(section, "GOOG")
    assert "Dec 17, 2026" in goog and "flag-estimated" in goog


# -- 5. settings: news-feed consent and the model hint ---------------------------------------


def test_settings_offer_the_news_feed_switch_with_its_terms(home, engine, client):
    html = client.get("/settings").text
    assert 'name="events.news_feeds_consent"' in html
    assert "Google News" in html and "Yahoo Finance" in html
    assert "separate from the yahoo finance prices switch" in html.lower()
    token = rv.token_of(client, "/settings")
    response = client.post("/settings/events", data={"csrf_token": token,
                                                     "events.news_feeds_consent": "1"},
                           follow_redirects=False)  # fmt: skip
    assert response.status_code == 303
    assert Config.load(home).events.news_feeds_consent is True


def test_setup_offers_the_news_feed_switch(home, engine, client):
    html = client.get("/setup").text
    assert 'action="/setup/news"' in html
    token = rv.token_of(client)
    client.post("/setup/news", data={"csrf_token": token, "consent": "yes"})
    assert Config.load(home).events.news_feeds_consent is True
    assert "Stop using the headline feeds" in client.get("/setup").text
    client.post("/setup/news", data={"csrf_token": token, "consent": "no"})
    assert Config.load(home).events.news_feeds_consent is False


def test_anthropic_model_fields_explain_the_mid_tier_default(home, engine, client):
    html = client.get("/settings").text
    for name in ("claude_code", "anthropic_api"):
        field = html.split(f'id="f-llm-backends-{name}-model"', 1)[1].split("</div>", 1)[0]
        assert "mid-tier" in field and "costs several times more" in field, name
    codex = html.split('id="f-llm-backends-codex-model"', 1)[1].split("</div>", 1)[0]
    assert "mid-tier" not in codex


# -- 6. hedges: scenario titles and suggestions without a fund -------------------------------


def _hedge_facts(no_fund: bool = False) -> dict:
    facts = pf.full_facts("run1")
    hedging = facts["hedging"]
    hedging["scenarios"] = [{"id": "spy_down_20", "title": "S&P 500 falls 20%",
                             "moves": {"SPY": -0.2}}]  # fmt: skip
    hedging["suggestions"][0]["triggers"].append({
        "id": "T4", "value": 0.12, "threshold": 0.10, "effective_threshold": 0.10,
        "fired": True, "evaluated": True, "detail": "spy_down_20",
    })  # fmt: skip
    if no_fund:
        hedging["suggestions"][0].update(instrument=None, sizing=None, runners_up=[],
                                          option_instrument="GOOG")  # fmt: skip
    return facts


def test_hedges_show_scenario_titles_not_ids(home, engine, client):
    pf.add_run(engine.store, "run1", facts=_hedge_facts())
    html = client.get("/risk/hedges").text
    assert "S&amp;P 500 falls 20%" in html
    assert "spy_down_20" not in _text(html)


def test_hedge_without_a_fund_has_no_instrument_or_basis_blocks(home, engine, client):
    pf.add_run(engine.store, "run1", facts=_hedge_facts(no_fund=True))
    html = client.get("/risk/hedges").text
    assert "Hedge instrument" not in html
    assert "Basis risk" not in html
    assert "the alternatives use its own options" in html


# -- 7. a summary written by code says why, once ---------------------------------------------


def test_code_written_summary_states_its_reason_once(home, engine, client):
    # Whatever reasons the pipeline defines; the first stands for all of them.
    reason_key = next(key for key in PIPELINE_MESSAGES if key.startswith("reason."))
    reason = tr(PIPELINE_MESSAGES[reason_key], "en")
    pf.add_run(engine.store, "run1", facts=pf.full_facts("run1"), report=ReviewReport(
        run_id="run1", generated_at=pf.GENERATED, language="en", headline="2 findings",
        summary=f"This review has 2 findings.\n\n{reason}", llm_used=False, findings_total=2,
    ).model_dump(mode="json"))  # fmt: skip
    text = _text(client.get("/").text)
    assert text.count(reason) == 1
    assert "no LLM agent" not in text
    assert "Written by code" in text


def test_code_written_summary_without_a_known_reason_still_says_so(home, engine, client):
    pf.add_run(engine.store, "run1", facts=pf.full_facts("run1"), report=ReviewReport(
        run_id="run1", generated_at=pf.GENERATED, language="en", headline="2 findings",
        summary="This review has 2 findings.", llm_used=False, findings_total=2,
    ).model_dump(mode="json"))  # fmt: skip
    text = _text(client.get("/").text)
    assert "Written by code" in text
    assert "no LLM agent" not in text


def test_code_written_summary_with_an_unknown_reason_sentence_keeps_it_in_the_body(
    home, engine, client
):
    # A stored run whose last paragraph is a reason sentence the app does not
    # define: the page still renders, marks the summary as written by code and
    # shows the sentence once, as part of the summary.
    unknown = "This summary was produced without a model for a reason not listed here."
    pf.add_run(engine.store, "run1", facts=pf.full_facts("run1"), report=ReviewReport(
        run_id="run1", generated_at=pf.GENERATED, language="en", headline="2 findings",
        summary=f"This review has 2 findings.\n\n{unknown}", llm_used=False, findings_total=2,
    ).model_dump(mode="json"))  # fmt: skip
    response = client.get("/")
    assert response.status_code == 200
    text = _text(response.text)
    assert "Written by code" in text
    assert text.count(unknown) == 1
    assert text.index("This review has 2 findings.") < text.index(unknown)


# -- 8. finding cards: deadline and tax tag ----------------------------------------------------


def test_finding_cards_show_deadline_and_tax_tag(home, engine, client):
    pf.add_run(engine.store, "run1", facts=pf.full_facts("run1"))
    engine.store.save_findings([
        pf.finding("f1", "run1", FindingKind.HOUSEKEEPING, Severity.WARNING, "Wash sale window",
                   agent="rules", deadline=TODAY + timedelta(days=5), tax_pro=True),
        pf.finding("f2", "run1", FindingKind.RISK, Severity.WATCH, "Plain finding"),
    ])  # fmt: skip
    for path in ("/", "/alerts"):
        html = client.get(path).text
        card = html.split('id="finding-f1"', 1)[1].split("</article>", 1)[0]
        assert "Act by Dec 19, 2026" in card, path
        assert "badge-tax" in card, path
    plain = client.get("/").text.split('id="finding-f2"', 1)[1].split("</article>", 1)[0]
    assert "Act by" not in plain and "badge-tax" not in plain


# -- 9. the broker account number never reaches a page ---------------------------------------

ACCOUNT = "U7654321"


class LeakyEngine(rv.FakeEngine):
    def run_job(self, kind, progress):
        progress("sync", StageStatus.FAILED, f"IBKR: account {ACCOUNT} is not in the statement")
        raise RuntimeError(f"Flex error 1020 for account {ACCOUNT}")


def test_account_number_is_never_rendered(home):
    eng = LeakyEngine(home)
    config = Config.load(home, apply_env=False)
    config.broker.ibkr_flex.account_id = ACCOUNT
    config.broker.csv.account_id = ACCOUNT
    eng.save_config(config)
    rv.seed_full(eng.store)
    snap = act.snapshot().model_copy(update={"account_id": ACCOUNT})
    eng.store.save_statement(BrokerStatement(snapshot=snap))
    facts = pf.full_facts("run2")
    facts["housekeeping"]["account_id"] = ACCOUNT
    facts["housekeeping"]["results"][0]["title"] = f"Idle cash in {ACCOUNT}"
    pf.add_run(eng.store, "run2", facts=facts, account_id=ACCOUNT,
               error=f"IBKR rejected account {ACCOUNT}",
               stage_errors={"sync": f"statement for {ACCOUNT} is a day old"})  # fmt: skip
    eng.store.save_findings([
        pf.finding("f9", "run2", FindingKind.HOUSEKEEPING, Severity.INFO,
                   f"Account {ACCOUNT} holds idle cash", agent="rules",
                   body=f"In {ACCOUNT} the cash is idle."),
    ])  # fmt: skip
    leaky = TestClient(create_app(home, engine_factory=lambda: eng), base_url=rv.BASE)
    rv._start(leaky)
    for _ in range(50):
        state = leaky.get("/jobs/state.json").json()
        if not state["running"]:
            break
    assert ACCOUNT not in json.dumps(state)
    pages = rv.html_pages(leaky.app) + ["/holdings/housekeeping?run=run2", "/?run=run2",
                                        "/alerts/f9"]  # fmt: skip
    for path in pages:
        html = leaky.get(path).text
        assert ACCOUNT not in html, path


def test_next_earnings_prefers_a_confirmed_date_for_the_same_report(home, engine, client):
    engine.store.save_statement(BrokerStatement(snapshot=act.snapshot()))
    act.seed_events(engine.store)  # GOOG estimate in three days
    engine.store.upsert_events([
        act.event("earn:GOOG:nasdaq", type=EventType.EARNINGS, symbol="GOOG",
                  date=TODAY + timedelta(days=5), date_status=DateStatus.CONFIRMED,
                  time_of_day=TimeOfDay.BMO, source="earnings_nasdaq", title="GOOG earnings"),
    ])  # fmt: skip
    section = client.get("/events").text.split('id="next-dates"', 1)[1].split("</section>", 1)[0]
    goog = pf.row_of(section, "GOOG")
    assert "Dec 19, 2026" in goog and "Before the open" in goog and "flag-estimated" not in goog


def test_code_written_summary_in_chinese_states_its_reason_once(home, engine, client):
    rv.set_language(engine, "zh")
    reason_key = next(key for key in PIPELINE_MESSAGES if key.startswith("reason."))
    reason = tr(PIPELINE_MESSAGES[reason_key], "zh")
    pf.add_run(engine.store, "run1", facts=pf.full_facts("run1"), report=ReviewReport(
        run_id="run1", generated_at=pf.GENERATED, language="zh", headline="共 2 条提醒",
        summary=f"本次复盘共有 2 条提醒。\n\n{reason}", llm_used=False, findings_total=2,
    ).model_dump(mode="json"))  # fmt: skip
    text = _text(client.get("/").text)
    assert text.count(reason) == 1
    assert "由代码撰写" in text
