"""Cross-cutting review of the whole web UI: every page in every data state,
security rules on every route, both languages, design rules, navigation and
the job panel.

Pages are discovered from the app's routes, so a page added later is covered
without editing this file (path parameters are filled from ``PATH_VALUES``).
Sample data is built from the real models (the builders of the portfolio and
activity tests are reused) and dumped with ``model_dump(mode="json")``.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import timedelta
from pathlib import Path

import pytest
import test_web_activity as act
import test_web_portfolio as pf
from fastapi.testclient import TestClient
from starlette.routing import Route

from portfolio_reviewer.config import Config
from portfolio_reviewer.events.models import EventSeverity, EventType
from portfolio_reviewer.findings.models import (
    Evidence,
    EvidenceKind,
    FindingKind,
    FindingStatus,
    Severity,
)
from portfolio_reviewer.jobs import JobKind, JobManager, StageStatus
from portfolio_reviewer.models import BrokerStatement
from portfolio_reviewer.review.models import EngineStatus, ReviewReport
from portfolio_reviewer.store.db import LLMCallRecord, RunKind, RunStatus, Store
from portfolio_reviewer.web import create_app
from portfolio_reviewer.web.catalog import Catalog
from portfolio_reviewer.web.routes import activity
from portfolio_reviewer.web.security import CONTENT_SECURITY_POLICY

BASE = "http://127.0.0.1:8765"
STATIC = Path(__file__).parents[1] / "src/portfolio_reviewer/web/static"
SECTIONS = ("exposure", "risk", "factors", "scenarios", "hedging", "housekeeping")
HOSTILE = '<script>alert("pwn")</script><img src=x onerror=alert(1)>'
HOSTILE_LINK = "[click](javascript:alert(1))"
# Synthetic secrets: each is unique so a leak anywhere is found by substring.
SECRETS = {
    "broker.ibkr_flex.token": "FLEXTOKENSECRET111222333",
    "marketdata.api_keys.tiingo": "TIINGOSECRET444555666",
    "marketdata.api_keys.fred": "FREDSECRET777888999",
    "llm.backends.anthropic.api_key": "sk-ant-SECRETAAA000BBB",
}
PATH_VALUES = {"thesis_id": "t1", "finding_id": "f1"}
UPLOAD_ROUTES = (("positions", "/setup/broker/csv"), ("statement", "/setup/broker/flex-file"))


# -- fakes ------------------------------------------------------------------------------------


class FakeEngine:
    """The engine contract the web layer uses; real store, real config file."""

    def __init__(self, home: Path, lang: str = "en"):
        self.home = home
        Config(general={"contact_email": "admin@example.com", "language": lang}).save(home)
        self.config = Config.load(home)
        self.store = Store(Config.db_path_in(home))
        self.status_value = EngineStatus(
            broker_kind="csv", broker_ready=True, last_snapshot=act.TODAY
        )
        self.behaviour = "ok"
        self.gate: threading.Event | None = None

    def status(self) -> EngineStatus:
        return self.status_value

    def run_job(self, kind, progress):
        progress("sync", StageStatus.RUNNING, "reading broker")
        if self.gate is not None:
            self.gate.wait(5)
        progress("sync", StageStatus.OK, "4 positions")
        if self.behaviour == "boom":
            progress("analytics", StageStatus.RUNNING, "")
            raise RuntimeError(HOSTILE)
        if self.behaviour == "partial":
            progress("events", StageStatus.FAILED, HOSTILE)
        return "run42"

    def last_run_started(self, kinds):
        return None

    def save_config(self, config: Config) -> None:
        config.save(self.home)
        self.config = Config.load(self.home)


@pytest.fixture
def home(tmp_path, monkeypatch):
    for env in ("PFR_IBKR_FLEX_TOKEN", "PFR_IBKR_FLEX_QUERY_ID", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setattr(activity, "today", lambda: act.TODAY)
    return tmp_path


@pytest.fixture
def engine(home):
    return FakeEngine(home)


@pytest.fixture
def client(home, engine):
    return TestClient(create_app(home, engine_factory=lambda: engine), base_url=BASE)


def token_of(client: TestClient, path: str = "/setup") -> str:
    """The CSRF token of the forms on ``path``."""
    match = re.search(r'name="csrf_token" value="([0-9a-f]{64})"', client.get(path).text)
    assert match, f"no CSRF field on {path}"
    return match.group(1)


def set_language(engine: FakeEngine, lang: str) -> None:
    config = Config.load(engine.home, apply_env=False)
    config.general.language = lang
    engine.save_config(config)


# -- sample data ------------------------------------------------------------------------------


def seed_full(store: Store, **facts_override) -> None:
    """Every kind of data the pages read: a finished review run with all facts
    sections, its report, findings, LLM calls, a snapshot, events, a thesis with a
    check, outcomes and a refresh report."""
    store.save_statement(BrokerStatement(snapshot=act.snapshot()))
    pf.add_run(
        store,
        "run1",
        facts=pf.full_facts("run1", **facts_override),
        stage_errors={"events": "SEC is not reachable"},
        report=ReviewReport(
            run_id="run1", generated_at=pf.GENERATED, language="en",
            headline="GOOG is 60% of the account.",
            summary="- GOOG carries **65%** of the risk.", top_finding_ids=["f2", "f1"],
            llm_used=True, backends_used=["anthropic"], findings_total=4,
        ).model_dump(mode="json"),
    )  # fmt: skip
    store.save_findings([
        pf.finding("f1", "run1", FindingKind.RISK, Severity.WARNING, "GOOG and NVDA are one bet",
                   rank=2, backend="anthropic", verification=act.spec()),
        pf.finding("f2", "run1", FindingKind.EXPOSURE, Severity.CRITICAL, "GOOG is 60% of NAV",
                   rank=1),
        pf.finding("f3", "run1", FindingKind.EVENT, Severity.WATCH, "NVDA reports on Feb 25",
                   agent="events", status=FindingStatus.ACKNOWLEDGED),
        pf.finding("f4", "run1", FindingKind.RISK, Severity.INFO, "Dropped claim",
                   status=FindingStatus.DROPPED_BY_CRITIC),
    ])  # fmt: skip
    store.log_llm_call(
        LLMCallRecord(id="c1", run_id="run1", agent="risk", backend="anthropic",
                      started_at=pf.GENERATED, duration_s=3.0, ok=True)
    )  # fmt: skip
    act.seed_events(store)
    store.save_thesis(act.thesis())


def seed_hostile(store: Store) -> None:
    """User, agent and provider text carrying markup, in every place a page shows it."""
    snap = act.snapshot()
    snap.positions.append(act.stock("EVIL", 1_000, name=HOSTILE))
    store.save_statement(BrokerStatement(snapshot=snap))
    facts = pf.full_facts("run1", data_notes=[HOSTILE, HOSTILE_LINK],
                          section_errors={"events": HOSTILE})  # fmt: skip
    facts["portfolio"]["positions"][0]["name"] = HOSTILE
    facts["portfolio"]["account_label"] = HOSTILE
    pf.add_run(
        store, "run1", facts=facts, error=HOSTILE, stage_errors={"events": HOSTILE},
        status=RunStatus.PARTIAL,
        report=ReviewReport(
            run_id="run1", generated_at=pf.GENERATED, language="en", headline=HOSTILE,
            summary=HOSTILE + "\n\n" + HOSTILE_LINK, top_finding_ids=["f1"],
            agent_errors={"risk": HOSTILE},
        ).model_dump(mode="json"),
    )  # fmt: skip
    store.save_findings([
        pf.finding(
            "f1", "run1", FindingKind.RISK, Severity.WARNING, HOSTILE,
            body=HOSTILE + " " + HOSTILE_LINK, suggested_action=HOSTILE, critic_note=HOSTILE,
            agent=HOSTILE, backend=HOSTILE, instrument_keys=["EVIL"],
            evidence=[
                Evidence(kind=EvidenceKind.FACT, ref=HOSTILE, label=HOSTILE, value=HOSTILE),
                Evidence(kind=EvidenceKind.DOCUMENT, ref="javascript:alert(1)", label=HOSTILE),
                Evidence(kind=EvidenceKind.EVENT, ref=HOSTILE, label=HOSTILE),
            ],
            verification=act.spec(statement=HOSTILE),
        ),
    ])  # fmt: skip
    store.log_llm_call(
        LLMCallRecord(id="c1", run_id="run1", agent=HOSTILE, backend=HOSTILE, model=HOSTILE,
                      started_at=pf.GENERATED, duration_s=1.0, ok=False, error=HOSTILE)
    )  # fmt: skip
    store.upsert_events([
        act.event("evil:1", type=EventType.NEWS, symbol="EVIL", title=HOSTILE,
                  url="javascript:alert(1)", severity=EventSeverity.HIGH,
                  payload={"items": [HOSTILE]}),
        act.event("evil:2", type=EventType.SEC_FILING, symbol="EVIL", title=HOSTILE,
                  date=act.TODAY - timedelta(days=1), url="javascript:alert(2)"),
    ])  # fmt: skip
    store.save_thesis(
        act.thesis(symbol="EVIL", summary=HOSTILE + " " + HOSTILE_LINK, pillars=[HOSTILE],
                   horizon=HOSTILE)
    )  # fmt: skip


# -- page discovery ---------------------------------------------------------------------------


def _routes(routes, method: str) -> list[str]:
    out: list[str] = []
    for route in routes:
        nested = getattr(route, "original_router", None)
        if nested is not None:
            out += _routes(nested.routes, method)
        elif isinstance(route, Route) and method in (route.methods or set()):
            out.append(route.path)
    return out


def _fill(path: str) -> str:
    return re.sub(r"\{(\w+)\}", lambda m: PATH_VALUES[m.group(1)], path)


def html_pages(app) -> list[str]:
    """Every HTML page served with GET (the JSON endpoint is checked separately)."""
    paths = sorted(set(_routes(app.routes, "GET")))
    return [_fill(p) for p in paths if not p.endswith(".json") and not p.startswith("/static")]


def post_routes(app) -> list[str]:
    return sorted({_fill(p.replace("{section}", "general")) for p in _routes(app.routes, "POST")})


def visible_text(html: str, *, prose_only: bool = False) -> str:
    """Text a reader sees. ``prose_only`` also drops choice lists and code
    samples (a select option "None" and a CSV example are not value leaks)."""
    body = html.split("<body>", 1)[-1]
    body = re.sub(r"<(script|style)\b.*?</\1>", " ", body, flags=re.S)
    # The language switch names each language in that language.
    body = re.sub(r'<form\b[^>]*class="lang-switch".*?</form>', " ", body, flags=re.S)
    if prose_only:
        body = re.sub(r"<(option|code|pre)\b.*?</\1>", " ", body, flags=re.S)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", body))


def catalog_values(lang: str) -> dict[str, str]:
    catalog = Catalog()
    return {key: catalog.t(lang, key) for key in _all_keys(catalog)}


def _all_keys(catalog: Catalog) -> set[str]:
    keys: set[str] = set()
    for area in catalog.areas():
        path = Path(catalog_dir()) / f"{area}.en.json"
        keys |= set(_flatten(json.loads(path.read_text("utf-8"))))
    return keys


def catalog_dir() -> Path:
    from portfolio_reviewer.web.catalog import LOCALES_DIR

    return Path(LOCALES_DIR)


def _flatten(data: dict, prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for key, value in data.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            out |= _flatten(value, name)
        else:
            out[name] = value
    return out


def assert_page_is_clean(html: str, lang: str, keys: set[str]) -> None:
    """No raw catalogue key, no Python value leak, no unformatted float, and in
    English no Chinese characters."""
    text = visible_text(html, prose_only=True)
    leaked = {k for k in re.findall(r"\b[a-z]+(?:\.[a-z0-9_]+){2,}\b", text) if k in keys}
    assert not leaked, f"raw catalogue keys on the page: {sorted(leaked)[:5]}"
    for word in (r"\bNone\b", r"\bnan\b", r"\bNaN\b", r"\binf\b", r"\bTrue\b", r"\bFalse\b"):
        assert not re.search(word, text), f"{word} on the page: " + _around(text, word)
    assert not re.search(r"\d\.\d{5,}", text), "unformatted float: " + _around(text, r"\d\.\d{5,}")
    if lang == "en":
        assert not re.search(r"[一-鿿]", text), "Chinese in an English page: " + _around(
            text, r"[一-鿿]"
        )


def _around(text: str, pattern: str) -> str:
    match = re.search(pattern, text)
    return text[max(0, match.start() - 60) : match.end() + 60] if match else ""


# -- every page in every data state -------------------------------------------------------------


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_every_page_renders_with_an_empty_store(home, engine, client, lang):
    set_language(engine, lang)
    keys = _all_keys(Catalog())
    for path in html_pages(client.app):
        response = client.get(path)
        if "{" in path or path in ("/theses/t1", "/theses/t1/edit", "/theses/t1/delete",
                                   "/alerts/f1"):  # fmt: skip
            assert response.status_code == 404, path  # no such record yet, in the layout
            assert "<nav" in response.text
            continue
        assert response.status_code == 200, (path, response.status_code)
        assert f'lang="{"zh-CN" if lang == "zh" else "en"}"' in response.text
        assert_page_is_clean(response.text, lang, keys)


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_every_page_renders_with_full_data(home, engine, client, lang):
    seed_full(engine.store)
    set_language(engine, lang)
    keys = _all_keys(Catalog())
    for path in html_pages(client.app):
        response = client.get(path)
        assert response.status_code == 200, (path, response.status_code)
        assert_page_is_clean(response.text, lang, keys)


def test_chinese_pages_do_not_show_english_catalogue_text(home, engine, client):
    seed_full(engine.store)
    set_language(engine, "zh")
    en, zh = catalog_values("en"), catalog_values("zh")
    # Sentences only: three words or more, no placeholders, and translated differently.
    sentences = {
        v for k, v in en.items()
        if len(v.split()) >= 3 and "{" not in v and zh.get(k) != v
    }  # fmt: skip
    for path in html_pages(client.app):
        text = visible_text(client.get(path).text)
        mixed = [s for s in sentences if s in text]
        assert not mixed, (path, mixed[:3])


@pytest.mark.parametrize("section", SECTIONS)
def test_every_page_renders_with_each_section_missing(home, engine, client, section):
    reason = f"The {section} step failed: synthetic reason."
    seed_full(engine.store, **{section: None, "section_errors": {section: reason}})
    shown_on = []
    for path in html_pages(client.app):
        response = client.get(path)
        assert response.status_code == 200, (path, section)
        if reason in response.text:
            shown_on.append(path)
    assert shown_on, f"the reason for the missing {section} section is shown nowhere"


def test_missing_section_reason_is_on_the_page_that_owns_it(home, engine, client):
    owners = {
        "exposure": "/holdings",
        "risk": "/risk",
        "factors": "/risk",
        "scenarios": "/risk",
        "hedging": "/risk/hedges",
        "housekeeping": "/holdings/housekeeping",
    }
    reasons = {s: f"{s} synthetic reason" for s in SECTIONS}
    seed_full(engine.store, **{s: None for s in SECTIONS}, section_errors=reasons)
    for section, path in owners.items():
        html = client.get(path).text
        assert reasons[section] in html, (section, path)
        assert "notice-missing" in html


# -- security ------------------------------------------------------------------------------------


def test_every_post_route_needs_the_csrf_token(home, engine, client):
    seed_full(engine.store)
    client.get("/settings")  # session cookie
    for path in post_routes(client.app):
        response = client.post(path, data={"status": "dismissed"}, follow_redirects=False)
        assert response.status_code == 403, path
        assert "<nav" in response.text  # the refusal is a page in the layout
    assert engine.store.get_finding("f1").status is FindingStatus.OPEN


def test_every_post_route_refuses_a_foreign_origin(home, engine, client):
    seed_full(engine.store)
    html = client.get("/settings").text
    token = re.search(r'name="csrf_token" value="([0-9a-f]{64})"', html).group(1)
    for path in post_routes(client.app):
        for headers in ({"origin": "http://evil.example"}, {"sec-fetch-site": "cross-site"},
                        {"origin": "http://127.0.0.1:9999"}):  # fmt: skip
            response = client.post(path, data={"csrf_token": token, "status": "dismissed"},
                                   headers=headers, follow_redirects=False)  # fmt: skip
            assert response.status_code == 403, (path, headers)
    assert engine.store.get_finding("f1").status is FindingStatus.OPEN


def test_every_route_refuses_a_foreign_host(home, engine):
    app = create_app(home, engine_factory=lambda: engine)
    foreign = TestClient(app, base_url="http://evil.example")
    for path in html_pages(app) + ["/jobs/state.json"]:
        response = foreign.get(path)
        assert response.status_code == 400, path
        assert "FLEX" not in response.text
    rebinding = TestClient(app, base_url="http://127.0.0.1.evil.example:8765")
    assert rebinding.get("/").status_code == 400


def _db_dump(home: Path) -> list[str]:
    with sqlite3.connect(Config.db_path_in(home)) as conn:
        return list(conn.iterdump())


def test_no_get_request_changes_state(home, engine, client):
    seed_full(engine.store)
    config_before = Config.path_in(home).read_bytes()
    db_before = _db_dump(home)
    for path in html_pages(client.app) + ["/jobs/state.json"]:
        client.get(path)
        client.get(path + "?status=dismissed&action=delete")
    assert Config.path_in(home).read_bytes() == config_before
    assert _db_dump(home) == db_before
    assert client.app.state.shell.jobs.current() is None
    assert client.app.state.shell.jobs.last() is None


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_every_response_carries_the_security_headers(home, engine, client, lang):
    seed_full(engine.store)
    set_language(engine, lang)
    for path in html_pages(client.app) + ["/jobs/state.json", "/no-such-page"]:
        response = client.get(path)
        headers = response.headers
        assert headers["content-security-policy"] == CONTENT_SECURITY_POLICY, path
        assert headers["x-frame-options"] == "DENY"
        assert headers["x-content-type-options"] == "nosniff"
        assert headers["cache-control"] == "no-store", path


def test_no_stored_or_environment_secret_is_ever_echoed(home, engine, client, monkeypatch):
    config = Config.load(home, apply_env=False)
    data = config.model_dump(mode="json")
    for path, value in SECRETS.items():
        node = data
        *parents, leaf = path.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value
    engine.save_config(Config.model_validate(data))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-ENVSECRET999")
    engine.config = Config.load(home)
    seed_full(engine.store)
    pages = html_pages(client.app) + ["/jobs/state.json", "/setup", "/settings"]
    for path in pages:
        html = client.get(path).text
        for secret in [*SECRETS.values(), "sk-ant-ENVSECRET999"]:
            assert secret not in html, (path, secret)
    # A failed save (bad value elsewhere in the section) keeps the secret out of the page too.
    token = re.search(r'name="csrf_token" value="([0-9a-f]{64})"', html).group(1)
    response = client.post(
        "/settings/marketdata",
        data={"csrf_token": token, "marketdata.api_keys.finnhub": "NEWSECRET123456",
              "marketdata.history_years": "abc"},
    )  # fmt: skip
    assert response.status_code == 400 and "NEWSECRET123456" not in response.text


def _assert_no_injection(html: str, where: str) -> None:
    assert "<script>alert" not in html, where
    assert "<img src=x" not in html, where
    assert 'href="javascript:' not in html.lower(), where
    assert "&lt;script&gt;" in html or HOSTILE not in visible_text(html), where


def test_hostile_text_is_escaped_on_every_page(home, engine, client):
    seed_hostile(engine.store)
    for path in html_pages(client.app):
        response = client.get(path.replace("/theses/t1", "/theses/t1"))
        assert response.status_code in (200, 404), path
        _assert_no_injection(response.text, path)
    for path in ("/events?symbol=EVIL", "/alerts?holding=EVIL", "/alerts?status=all"):
        _assert_no_injection(client.get(path).text, path)
    # The hostile text does reach the pages, escaped (it is not silently dropped).
    assert "&lt;script&gt;alert" in client.get("/alerts/f1").text
    assert "&lt;script&gt;alert" in client.get("/").text


def test_hostile_query_parameters_are_not_reflected_raw(home, engine, client):
    seed_full(engine.store)
    evil = '"><script>alert(1)</script>'
    for path in html_pages(client.app):
        for name in ("run", "symbol", "type", "status", "kind", "severity", "holding", "saved",
                     "done", "scenarios"):  # fmt: skip
            response = client.get(path, params={name: evil})
            assert "<script>alert" not in response.text, (path, name)


def test_hostile_job_error_is_escaped_in_panel_and_json(home, engine, client):
    engine.behaviour = "boom"
    token = re.search(r'name="csrf_token" value="([0-9a-f]{64})"', client.get("/jobs").text)
    client.post("/jobs/start", data={"csrf_token": token.group(1), "kind": "sync"})
    client.app.state.shell.jobs.wait(5)
    html = client.get("/jobs").text
    _assert_no_injection(html, "/jobs")
    assert "&lt;script&gt;" in html
    view = client.get("/jobs/state.json").json()
    assert view["job"]["status"] == "failed" and view["job"]["error"] == HOSTILE
    assert client.get("/jobs/state.json").headers["content-type"].startswith("application/json")


def test_hostile_thesis_form_input_is_escaped_when_redisplayed(home, engine, client):
    token = token_of(client, "/theses/new")
    response = client.post("/theses/new", data={
        "csrf_token": token, "symbol": "GOOG", "summary": HOSTILE, "pillars": HOSTILE,
        "horizon": HOSTILE, "start_date": "not a date", "rows": "1",
        "cond-0-kind": "qualitative", "cond-0-description": HOSTILE,
    })  # fmt: skip
    assert response.status_code == 400
    _assert_no_injection(response.text, "thesis form")
    assert response.text.count("&lt;script&gt;alert") >= 3  # summary, pillars, condition kept


def test_upload_file_names_and_contents_are_never_rendered_raw(home, engine, client):
    token = token_of(client, "/setup")
    hostile_csv = ("symbol,quantity,price\n" + HOSTILE + ",1,1\n").encode()
    for field, url in UPLOAD_ROUTES:
        response = client.post(
            url, data={"csrf_token": token},
            files={field: (HOSTILE + ".csv", hostile_csv, "text/csv")},
        )  # fmt: skip
        assert response.status_code == 400, url
        _assert_no_injection(response.text, url)
    assert not (home / "imports").exists() or not any((home / "imports").iterdir())


def test_flex_upload_with_entity_expansion_is_refused_quickly(home, engine, client):
    token = token_of(client, "/setup")
    bomb = (
        b'<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">'
        b'<!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">'
        b'<!ENTITY lol3 "&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;">]>'
        b"<FlexQueryResponse>&lol3;</FlexQueryResponse>"
    )
    external = (
        b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY e SYSTEM "file:///etc/passwd">]>'
        b"<FlexQueryResponse>&e;</FlexQueryResponse>"
    )
    for payload in (bomb, external):
        response = client.post(
            "/setup/broker/flex-file", data={"csrf_token": token},
            files={"statement": ("s.xml", payload, "text/xml")},
        )  # fmt: skip
        assert response.status_code == 400
        assert "root:" not in response.text and "lollol" not in response.text
    assert not (home / "imports" / "flex-statement.xml").exists()


def test_upload_size_limit_applies_to_every_upload_route(home, engine):
    app = create_app(home, engine_factory=lambda: engine)
    client = TestClient(app, base_url=BASE)
    token = token_of(client, "/setup")
    big = b"x" * (25 * 1024 * 1024 + 10)
    for field, url in UPLOAD_ROUTES:
        response = client.post(url, data={"csrf_token": token},
                               files={field: ("a.csv", big, "text/csv")})  # fmt: skip
        assert response.status_code == 413, url


# -- design rules ---------------------------------------------------------------------------------


def test_no_external_assets_inline_scripts_or_styles(home, engine, client):
    seed_full(engine.store)
    for path in html_pages(client.app):
        html = client.get(path).text
        assert not re.search(r'<(script|link|img|iframe)[^>]+(src|href)="(https?:)?//', html), path
        assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", html), path  # inline script
        assert " style=" not in html and "<style" not in html, path
        assert not re.search(r"\son[a-z]+=", html), path  # inline event handlers
    css = (STATIC / "app.css").read_text("utf-8")
    assert "@import" not in css and not re.search(r"url\((['\"])?(https?:)?//", css)
    js = (STATIC / "app.js").read_text("utf-8")
    assert not re.search(r"https?://", js) and "innerHTML" not in js


def test_every_chart_has_a_table_as_its_text_alternative(home, engine, client):
    seed_full(engine.store)
    seen = 0
    for path in html_pages(client.app):
        html = client.get(path).text
        for figure in re.findall(r'<figure class="chart.*?</figure>', html, flags=re.S):
            seen += 1
            assert "<svg" in figure or "notice" in figure or "muted" in figure
            if "<svg" in figure:
                assert "<table" in figure, path
                for svg in re.findall(r"<svg\b[^>]*>", figure):
                    assert 'aria-hidden="true"' in svg, path
    assert seen >= 3


def test_every_post_form_carries_the_token_and_targets_a_post_route(home, engine, client):
    seed_full(engine.store)
    posts = {p for p in _routes(client.app.routes, "POST")}
    patterns = [re.compile("^" + re.sub(r"\{\w+\}", r"[^/]+", p) + "$") for p in posts]
    pages = html_pages(client.app) + ["/alerts/f2", "/theses/t1/edit"]
    for path in pages:
        html = client.get(path).text
        for form in re.findall(r"<form\b.*?</form>", html, flags=re.S):
            head = re.match(r"<form\b[^>]*>", form).group(0)
            method = re.search(r'method="(\w+)"', head)
            if method is None or method.group(1).lower() != "post":
                assert 'name="csrf_token"' not in form  # GET forms do not leak the token
                continue
            assert 'name="csrf_token"' in form, (path, head)
            action = re.search(r'action="([^"]*)"', head)
            target = action.group(1).split("?")[0].split("#")[0] if action else path
            assert any(p.match(target) for p in patterns), (path, target)


def test_every_local_link_resolves(home, engine, client):
    seed_full(engine.store)
    seen: set[str] = set()
    broken = []
    for path in html_pages(client.app):
        for href in re.findall(r'href="(/[^"#]*)', client.get(path).text):
            href = href.replace("&amp;", "&")
            if href in seen or href.startswith("/static/"):
                continue
            seen.add(href)
            response = client.get(href, follow_redirects=False)
            if response.status_code not in (200, 303):
                broken.append((path, href, response.status_code))
    assert not broken, broken[:5]
    assert len(seen) > 20


def test_numbers_and_dates_are_formatted_the_same_on_every_page(home, engine, client):
    seed_full(engine.store)
    for lang in ("en", "zh"):
        set_language(engine, lang)
        for path in html_pages(client.app):
            text = visible_text(client.get(path).text, prose_only=True)
            # ISO dates are only for machines (<time datetime=...>), never shown as text.
            assert not re.search(r"\b20\d\d-\d\d-\d\d\b", text), (
                lang,
                path,
                _around(text, r"\b20\d\d-\d\d-\d\d\b"),
            )


# -- job panel and progress endpoint -------------------------------------------------------------


def _start(client: TestClient, kind: str = "manual") -> None:
    token = re.search(r'name="csrf_token" value="([0-9a-f]{64})"', client.get("/jobs").text)
    response = client.post("/jobs/start", data={"csrf_token": token.group(1), "kind": kind,
                                                 "next": "/"}, follow_redirects=False)  # fmt: skip
    assert response.status_code == 303 and response.headers["location"] == "/"


def test_job_panel_and_endpoint_for_running_finished_partial_and_failed(home, engine, client):
    jobs: JobManager = client.app.state.shell.jobs
    view = client.get("/jobs/state.json").json()
    assert view == {"running": False, "job": None, "ok": False}

    engine.gate = threading.Event()
    _start(client)
    view = client.get("/jobs/state.json").json()
    assert view["running"] is True and view["job"]["status"] == "running"
    assert view["job"]["stages"][0]["status"] == "running"
    html = client.get("/jobs").text
    assert 'data-running="true"' in html and "disabled" in html
    engine.gate.set()
    jobs.wait(5)

    view = client.get("/jobs/state.json").json()
    assert view["running"] is False and view["ok"] is True and view["job"]["status"] == "ok"
    assert view["job"]["run_id"] == "run42"
    html = client.get("/jobs").text
    assert 'data-running="false"' in html and "tone-ok" in html

    engine.gate = None
    engine.behaviour = "partial"
    _start(client)
    jobs.wait(5)
    view = client.get("/jobs/state.json").json()
    assert view["job"]["status"] == "partial" and view["ok"] is True
    assert [s["status"] for s in view["job"]["stages"]] == ["ok", "failed"]
    assert "tone-warn" in client.get("/jobs").text

    engine.behaviour = "boom"
    _start(client)
    jobs.wait(5)
    view = client.get("/jobs/state.json").json()
    assert view["job"]["status"] == "failed" and view["ok"] is False
    assert view["job"]["stages"][-1]["status"] == "failed"
    html = client.get("/jobs").text
    assert "tone-bad" in html and "data-job-error" in html


def test_job_button_on_the_review_page_returns_there(home, engine, client):
    html = client.get("/").text
    bar = html.split("data-job-bar")[1].split("</footer>")[0]
    assert 'action="/jobs/start"' in bar and 'name="next" value="/"' in bar


def test_job_start_while_one_runs_does_not_start_a_second(home, engine, client):
    engine.gate = threading.Event()
    _start(client)
    first = client.get("/jobs/state.json").json()["job"]["id"]
    _start(client, "sync")
    assert client.get("/jobs/state.json").json()["job"]["id"] == first
    engine.gate.set()
    client.app.state.shell.jobs.wait(5)


def test_job_kind_labels_exist_for_every_job_kind():
    catalog = Catalog()
    for kind in JobKind:
        for lang in ("en", "zh"):
            assert catalog.has(f"shell.jobs.kind.{kind.value}", lang)
    for status in ("ok", "partial", "failed", "running"):
        assert catalog.has(f"shell.jobs.status.{status}", "en")


def test_run_kind_labels_exist_for_every_run_kind():
    catalog = Catalog()
    for kind in RunKind:
        for lang in ("en", "zh"):
            assert catalog.has(f"shell.jobs.run_kind.{kind.value}", lang)


# -- defects found in review (each test failed before its fix) ----------------------------------


def _heatmap(html: str) -> str:
    return re.search(r'<figure class="chart chart-heatmap">.*?</figure>', html, re.S).group(0)


def test_heatmap_legend_describes_the_colours_it_draws(home, engine, client):
    seed_full(engine.store)
    figure = _heatmap(client.get("/risk").text)
    # The diagonal (a position with itself, correlation +1) is the darkest "together" cell.
    first_cell = re.search(r'<rect class="(h\d|hna)"', figure).group(1)
    assert first_cell == "h6"
    en = Catalog().t("en", "portfolio.risk.heatmap_note")
    zh = Catalog().t("zh", "portfolio.risk.heatmap_note")
    assert re.search(r"red[^,]*together", en) and re.search(r"blue[^,]*apart", en)
    assert "红色表示同向" in zh and "蓝色表示反向" in zh
    css = (STATIC / "app.css").read_text("utf-8")
    assert "--h6: #ae4338" in css and "--h0: #454f7e" in css  # h6 red, h0 blue


def test_heatmap_leaves_room_for_the_rotated_column_labels(home, engine, client):
    seed_full(engine.store)
    figure = _heatmap(client.get("/risk").text)
    width = int(re.search(r'<svg class="heatmap" width="(\d+)"', figure).group(1))
    columns = len(re.findall(r'<text class="hm-col"', figure))
    # left gutter 104 + 28 per column; the last label leans right by up to ~70 px.
    assert width >= 104 + 28 * columns + 70


def _post_thesis(client: TestClient, **fields) -> str:
    token = token_of(client, "/theses/new")
    data = {"csrf_token": token, "symbol": "GOOG", "summary": "Cash flows.",
            "start_date": "2026-12-01", "rows": "2"}  # fmt: skip
    data.update(fields)
    response = client.post("/theses/new", data=data)
    assert response.status_code == 400
    return response.text


def _field(html: str, input_id: str) -> str:
    """The form field block (``div.field``) holding the input with ``input_id``."""
    for block in re.findall(r'<div class="field">.*?</div>\s*(?=<div class="field">|<fieldset|'
                            r'<button)', html, flags=re.S):  # fmt: skip
        if f'id="{input_id}"' in block:
            return block
    raise AssertionError(f"no field {input_id}")


def test_thesis_form_errors_sit_next_to_their_fields(home, engine, client):
    html = _post_thesis(
        client, summary="", target_weight="150", start_date="12/01/2026",
        **{"cond-1-kind": "quant", "cond-1-metric": "drawdown_from_high",
           "cond-1-comparator": "lt", "cond-1-threshold": "-150"},
    )  # fmt: skip
    summary = _field(html, "th-summary")
    assert 'class="field-error"' in summary and 'aria-invalid="true"' in summary
    target = _field(html, "th-target")
    assert "The target weight must be a percentage from 0 to 100." in target
    assert 'aria-invalid="true"' in target and 'value="150"' in target
    start = _field(html, "th-start")
    assert 'class="field-error"' in start and 'value="12/01/2026"' in start
    table = html.split('class="data compact"')[1].split("</table>")[0]
    rows = re.findall(r"<tr\b.*?</tr>", table, flags=re.S)  # header, row 0, row 1, its error
    assert "is-invalid" in rows[2] and "is-invalid" not in rows[1]
    assert "between -100% and 0%" in rows[3] and 'class="field-error"' in rows[3]
    # The fields that are fine carry no error, and a summary at the top points down.
    assert 'class="field-error"' not in _field(html, "th-pillars")
    # (The first form on the page is the language switch in the top bar.)
    assert 'role="alert"' in html.split("<main", 1)[1].split("<form")[0]


def test_thesis_form_date_order_and_wordless_qualitative_row(home, engine, client):
    html = _post_thesis(client, review_by="2026-11-01",
                        **{"cond-0-kind": "qualitative", "cond-0-benchmark": "SPY"})  # fmt: skip
    assert "must not be before the start date" in _field(html, "th-review")
    table = html.split('class="data compact"')[1].split("</table>")[0]
    rows = re.findall(r"<tr\b.*?</tr>", table, flags=re.S)
    assert "is-invalid" in rows[1] and "describe in words" in rows[2]
    assert engine.store.theses(active_only=False) == []


def test_thesis_form_duplicate_symbol_error_is_on_the_symbol(home, engine, client):
    engine.store.save_thesis(act.thesis())
    html = _post_thesis(client)
    symbol = _field(html, "th-symbol")
    assert "GOOG" in symbol and 'class="field-error"' in symbol


def test_review_page_finding_actions_return_to_the_review(home, engine, client):
    seed_full(engine.store)
    html = client.get("/").text
    cards = re.findall(r'<form method="post" action="/alerts/f\d/status">.*?</form>', html, re.S)
    assert cards and all('name="next" value="/"' in form for form in cards)
    token = re.search(r'name="csrf_token" value="([0-9a-f]{64})"', html).group(1)
    form = {"csrf_token": token, "status": "dismissed", "next": "/"}
    response = client.post("/alerts/f2/status", data=form, follow_redirects=False)
    assert response.status_code == 303 and response.headers["location"] == "/"
    # An earlier run keeps its ?run= on the way back.
    pf.add_run(engine.store, "run2", facts=pf.full_facts("run2"),
               started=pf.GENERATED + timedelta(days=1))  # fmt: skip
    html = client.get("/?run=run1").text
    assert 'name="next" value="/?run=run1"' in html


def test_finding_card_head_shows_the_status_only_when_not_open(home, engine, client):
    seed_full(engine.store)
    html = client.get("/").text

    def head(fid: str) -> str:
        return html.split(f'id="finding-{fid}"', 1)[1].split("</header>", 1)[0]

    assert ">Open<" not in head("f1") and "Due for scoring" in head("f1")
    assert 'tone-accent">Acknowledged<' in head("f3")


def test_stylesheet_marks_the_current_tab_and_fits_the_condition_builder():
    css = (STATIC / "app.css").read_text("utf-8")
    assert re.search(r'\.subnav a\[aria-current="page"\][^{]*\{', css)
    assert re.search(r"\.run-bar\s*\{", css) and re.search(r"table\.key-figures\s*\{", css)
    assert re.search(r"table\.data\.compact (select|input)[^{]*\{[^}]*min-width:\s*0", css)


def test_setup_names_an_unconnected_broker_in_words(home, engine, client):
    broker = client.get("/setup").text.split('id="broker-state"')[1].split("</header>")[0]
    assert ">Not connected<" in broker
    set_language(engine, "zh")
    assert "未连接" in client.get("/setup").text


def test_counts_of_one_read_in_the_singular(home, engine, client):
    catalog = Catalog()
    assert catalog.t("en", "shell.jobs.stage_problems", count=1) == "1 step had problems"
    assert catalog.t("en", "shell.jobs.stage_problems", count=2) == "2 steps had problems"
    assert catalog.t("en", "activity.runs.problems", count=1) == "1 problem"
    # Every singular form belongs to a counted string, in both languages.
    for lang in ("en", "zh"):
        for key in _all_keys(catalog):
            if key.endswith("_one"):
                base = key[: -len("_one")]
                assert catalog.has(base, lang) and "{count}" in catalog.t(lang, base)
    pf.add_run(engine.store, "run1", facts=None, stage_errors={"events": "SEC is down"})
    assert "1 step had problems" in client.get("/jobs").text


def test_hedge_tax_flag_text_is_collapsed(home, engine, client):
    seed_full(engine.store)
    html = client.get("/risk/hedges").text
    flags = re.findall(r'<details class="tax-flag">.*?</details>', html, flags=re.S)
    assert flags and all("<summary>" in f and "IRC" in f for f in flags)
    # Outside the collapsed block, a row header carries only the label and badges.
    for head in re.findall(r'<th scope="row">(.*?)</th>', html, flags=re.S):
        open_text = re.sub(r"<details.*?</details>", "", head, flags=re.S)
        assert "IRC" not in open_text


def test_run_bar_flags_a_stale_snapshot(home, engine, client, monkeypatch):
    from portfolio_reviewer.web.routes import portfolio

    seed_full(engine.store)
    monkeypatch.setattr(portfolio, "today", lambda: pf.AS_OF + timedelta(days=2))
    assert "flag-stale" not in client.get("/").text
    monkeypatch.setattr(portfolio, "today", lambda: pf.AS_OF + timedelta(days=10))
    for path in ("/", "/holdings", "/risk", "/risk/hedges", "/holdings/housekeeping"):
        bar = client.get(path).text.split('class="run-bar"')[1].split("</div>")[0]
        assert "flag-stale" in bar, path


def test_setup_checks_the_trades_file_before_storing_it(home, engine, client):
    token = token_of(client, "/setup")
    positions = (Path(__file__).parent / "fixtures/csv/positions.csv").read_bytes()
    bad_trades = b"date,symbol,quantity,price\nyesterday,GOOG,ten,1\n"
    response = client.post(
        "/setup/broker/csv", data={"csrf_token": token},
        files={"positions": ("p.csv", positions, "text/csv"),
               "trades": ("t.csv", bad_trades, "text/csv")},
    )  # fmt: skip
    assert response.status_code == 400
    assert 'id="err-trades"' in response.text
    assert not (home / "imports").exists()
    assert Config.load(home, apply_env=False).broker.kind == "none"
    good_trades = (Path(__file__).parent / "fixtures/csv/trades.csv").read_bytes()
    response = client.post(
        "/setup/broker/csv", data={"csrf_token": token},
        files={"positions": ("p.csv", positions, "text/csv"),
               "trades": ("t.csv", good_trades, "text/csv")},
        follow_redirects=False,
    )  # fmt: skip
    assert response.status_code == 303
    assert (home / "imports" / "trades.csv").read_bytes() == good_trades


# -- notices and citations --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lang", "notice"),
    [
        ("en", "Analysis of your own data. Not investment, tax or legal advice."),
        ("zh", "基于你自己数据的分析，不构成投资、税务或法律建议。"),
    ],
)
def test_every_page_ends_with_the_not_advice_line_above_the_foot_bar(
    home, engine, client, lang, notice
):
    seed_full(engine.store)
    set_language(engine, lang)
    for path in [*html_pages(client.app), "/no-such-page"]:
        html = client.get(path).text
        main = html.split('<main id="main"')[1].split("</main>")[0]
        # Inside <main>, whose bottom padding keeps it clear of the fixed bar.
        assert f'<p class="page-note">{notice}</p>' in main, path
        assert notice not in html.split('class="app-bar"')[1], path
    css = (STATIC / "app.css").read_text("utf-8")
    page_rule = css.split(".page {")[1].split("}")[0]
    assert "padding: 1.6rem clamp(16px, 3vw, 32px) calc(110px" in page_rule
    assert ".page-note {" in css


def _fx_note() -> dict:
    return {
        "code": "fx_converted",
        "symbols": ["ASML"],
        "weight": 0.1,
        "message": "ASML is priced in EUR; its returns were converted to USD.",
    }


def test_risk_page_cites_the_fx_source_only_when_returns_were_converted(home, engine, client):
    seed_full(engine.store)
    assert "ECB reference rates" not in client.get("/risk").text
    risk = pf.risk_report()
    risk["notes"].append(_fx_note())
    pf.add_run(engine.store, "run2", facts=pf.full_facts("run2", risk=risk))
    html = client.get("/risk").text
    line = "FX: ECB reference rates via Frankfurter; Yahoo Finance where missing"
    assert f'<p class="muted small">{line}</p>' in html
    set_language(engine, "zh")
    assert "汇率：ECB 参考汇率，经 Frankfurter 获取" in client.get("/risk").text


def test_risk_page_cites_the_fx_source_for_factor_conversion_too(home, engine, client):
    seed_full(engine.store)
    factors = pf.factor_report()
    factors["notes"].append(_fx_note())
    pf.add_run(engine.store, "run2", facts=pf.full_facts("run2", factors=factors))
    assert "FX: ECB reference rates via Frankfurter" in client.get("/risk").text


def test_stress_signal_rows_show_the_stored_attribution(home, engine, client):
    seed_full(engine.store)
    owner = "Moody's, via FRED (internal use only, not for redistribution)"
    engine.store.upsert_events(
        [
            act.event(
                "stress:BAA10Y:1",
                type=EventType.STRESS_SIGNAL,
                date=act.TODAY - timedelta(days=1),
                severity=EventSeverity.MEDIUM,
                title="Baa spread elevated",
                payload={"attribution": owner},
            ),
            act.event(
                "stress:T10Y2Y:1",
                type=EventType.STRESS_SIGNAL,
                date=act.TODAY - timedelta(days=1),
                severity=EventSeverity.MEDIUM,
                title="Curve inverted",
            ),
            act.event(
                "news:1",
                type=EventType.NEWS,
                symbol="GOOG",
                date=act.TODAY - timedelta(days=1),
                title="Some headline",
                payload={"attribution": "Not shown"},
            ),
        ]
    )
    html = client.get("/events").text
    row = html.split("Baa spread elevated")[1].split("</tr>")[0]
    assert '<div class="muted">Data: Moody&#39;s, via FRED (internal use only' in row
    assert "Curve inverted" in html and "Some headline" in html
    # A stress row without a stored attribution and other event types show none.
    assert html.count("Data: ") == 1 and "Not shown" not in html
    set_language(engine, "zh")
    assert "数据：Moody&#39;s, via FRED" in client.get("/events").text
