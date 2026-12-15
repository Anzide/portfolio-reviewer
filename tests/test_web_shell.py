"""Web shell: security, catalogue, rendering helpers, macros, setup, settings, jobs."""

from __future__ import annotations

import math
import os
import re
import stat
import threading
import tomllib
from datetime import UTC, date, datetime
from html.parser import HTMLParser
from pathlib import Path

import pytest
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.testclient import TestClient

from portfolio_reviewer.agents.validate import fetched_document_urls
from portfolio_reviewer.config import Config
from portfolio_reviewer.findings.models import (
    Comparator,
    Evidence,
    EvidenceKind,
    Finding,
    FindingKind,
    Metric,
    Severity,
    VerificationSpec,
)
from portfolio_reviewer.jobs import JobKind, JobManager, StageStatus
from portfolio_reviewer.review.models import (
    EngineStatus,
    PortfolioFacts,
    PositionRow,
    ReviewFacts,
)
from portfolio_reviewer.store.db import Run, RunKind, RunStatus, Store
from portfolio_reviewer.web import create_app
from portfolio_reviewer.web import render as R
from portfolio_reviewer.web.catalog import Catalog, CatalogError
from portfolio_reviewer.web.deps import get_shell, template_context
from portfolio_reviewer.web.routes import NAV, ROUTERS
from portfolio_reviewer.web.security import CSRF, is_loopback_host

FIXTURES = Path(__file__).parent / "fixtures"
BASE = "http://127.0.0.1:8765"
TOKEN = "123456789012345678901234"  # synthetic


# -- fakes --------------------------------------------------------------------------


class FakeEngine:
    """Implements the engine contract the web layer uses."""

    def __init__(self, home: Path, status: EngineStatus | None = None):
        self.home = home
        self.config = Config.load(home)
        self.store = Store(Config.db_path_in(home))
        self._status = status or EngineStatus(
            broker_kind="none",
            broker_ready=False,
            setup_todo=["Choose a broker.", "Add the SEC contact address."],
        )
        self.saved: list[Config] = []
        self.jobs_run: list[JobKind] = []
        self.behaviour = "ok"
        self.gate: threading.Event | None = None
        self.fail_status = False
        self.status_gate: threading.Event | None = None  # set: status() answers
        self.llm_checks: list[bool] = []  # the ``refresh`` of each llm_status call

    def status(self) -> EngineStatus:
        if self.status_gate is not None:
            self.status_gate.wait(5)
        if self.fail_status:
            raise RuntimeError("status exploded")
        return self._status

    def llm_status(self, refresh: bool = False):
        self.llm_checks.append(refresh)
        return self._status.llm_backends, self._status.llm_usable

    def run_job(self, kind, progress):
        self.jobs_run.append(kind)
        progress("sync", StageStatus.RUNNING, "reading broker")
        if self.gate is not None:
            self.gate.wait(5)
        progress("sync", StageStatus.OK, "5 positions")
        if self.behaviour == "boom":
            progress("analytics", StageStatus.RUNNING, "")
            raise RuntimeError("The Flex token has expired. Create a new one in the IBKR portal.")
        if self.behaviour == "partial":
            progress("events", StageStatus.FAILED, "SEC is not reachable")
        return "run42"

    def last_run_started(self, kinds):
        return None

    def save_config(self, config: Config) -> None:
        config.save(self.home)
        self.saved.append(config)
        self.config = Config.load(self.home)


class SpyJobs(JobManager):
    def __init__(self, factory):
        super().__init__(factory)
        self.scheduler_calls: list[str] = []

    def start_scheduler(self, schedule, **kw):
        self.scheduler_calls.append(f"start:{schedule.daily_at}")

    def stop_scheduler(self):
        self.scheduler_calls.append("stop")

    def restart_scheduler(self, schedule, **kw):
        state = "on" if schedule.enabled else "off"
        self.scheduler_calls.append(f"restart:{schedule.daily_at}:{state}")


@pytest.fixture
def home(tmp_path, monkeypatch):
    for env in ("PFR_IBKR_FLEX_TOKEN", "PFR_IBKR_FLEX_QUERY_ID", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(env, raising=False)
    return tmp_path


@pytest.fixture
def engine(home):
    return FakeEngine(home)


@pytest.fixture
def client(home, engine):
    app = create_app(home, engine_factory=lambda: engine)
    return TestClient(app, base_url=BASE)


@pytest.fixture
def accept_placeholder_email(monkeypatch):
    """Tests may only hold example.com addresses, which the forms refuse."""
    from portfolio_reviewer.web.routes import shell

    monkeypatch.setattr(shell, "is_placeholder_email", lambda address: False)


def csrf_of(client: TestClient, path: str = "/setup") -> str:
    html = client.get(path).text
    match = re.search(r'name="csrf_token" value="([0-9a-f]{64})"', html)
    assert match, "no CSRF field on the page"
    return match.group(1)


def disk(home: Path) -> dict:
    path = Config.path_in(home)
    return tomllib.loads(path.read_text("utf-8")) if path.exists() else {}


def make_finding(**kw) -> Finding:
    base = dict(
        id="f1",
        run_id="r1",
        created_at=datetime(2026, 12, 12, 14, 0, tzinfo=UTC),
        agent="risk",
        kind=FindingKind.RISK,
        severity=Severity.WARNING,
        title="GOOG is 24% of the account",
        body="Concentrated. <script>alert(1)</script> See [filing](https://www.sec.gov/x).",
        evidence=[
            Evidence(kind=EvidenceKind.FACT, ref="portfolio.positions.0.weight", label="Weight",
                     value="24.0%", resolved=True),
            Evidence(kind=EvidenceKind.DOCUMENT, ref="javascript:alert(2)", label="Bad link"),
            Evidence(kind=EvidenceKind.FACT, ref="risk.nothing", label="Ghost", resolved=False),
        ],
        verification=VerificationSpec(
            metric=Metric.RELATIVE_RETURN, subject="GOOG", benchmark="QQQ",
            comparator=Comparator.LT, threshold=-0.05, horizon_days=30,
            start_date=date(2026, 12, 12), statement="GOOG trails QQQ by more than 5%",
        ),
        unverified_numbers=["31%"],
    )  # fmt: skip
    base.update(kw)
    return Finding(**base)


# -- catalogue ------------------------------------------------------------------------


def test_every_catalogue_area_has_identical_keys_in_both_languages():
    catalog = Catalog()
    areas = catalog.areas()
    assert {"common", "shell"} <= set(areas)
    for area, by_lang in areas.items():
        assert set(by_lang) == {"en", "zh"}, f"{area} lacks a language file"
        assert by_lang["en"] == by_lang["zh"], area
    assert catalog.mismatches() == {}


def test_catalog_lookup_fallback_and_errors(tmp_path):
    (tmp_path / "demo.en.json").write_text(
        '{"demo": {"hello": "Hello {name}", "only_en": "English"}}', "utf-8"
    )
    (tmp_path / "demo.zh.json").write_text('{"demo": {"hello": "你好 {name}"}}', "utf-8")
    catalog = Catalog(tmp_path)
    assert catalog.t("zh", "demo.hello", name="Li") == "你好 Li"
    assert catalog.t("zh", "demo.only_en") == "English"  # falls back to English
    assert catalog.mismatches() == {"demo": {"zh": ["demo.only_en"]}}
    with pytest.raises(KeyError):
        catalog.t("en", "demo.nope")
    t = catalog.translator("zh")
    assert t("demo.hello", name="A") == "你好 A" and t.has("demo.hello")
    (tmp_path / "other.en.json").write_text('{"demo": {"x": "clash"}}', "utf-8")
    with pytest.raises(CatalogError):
        Catalog(tmp_path)


# -- render helpers -------------------------------------------------------------------


def test_markdown_disables_raw_html_and_marks_links():
    source = (
        "Hi <script>alert(1)</script> [x](https://example.com) "
        "[bad](javascript:alert(1)) ![img](https://example.com/a.png)"
    )
    html = str(R.markdown(source))
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert '<a href="https://example.com" rel="noopener noreferrer">x</a>' in html
    assert 'href="javascript' not in html
    assert "<img" not in html
    assert str(R.markdown(None)) == ""


def test_evidence_url_needs_a_document_the_app_fetched():
    fetched_url = 'https://www.sec.gov/a?q="x"'
    facts = sample_facts()
    facts["events"]["upcoming"] = [{"id": "e1", "url": "https://www.bls.gov/cpi"}]
    facts["events"]["recent"] = [
        {"id": "e2", "url": fetched_url, "payload": {"exhibit": {"url": "https://www.sec.gov/ex"}}}
    ]
    fetched = fetched_document_urls(facts)
    # Event and exhibit URLs, also as written in the prompt.
    assert {"https://www.bls.gov/cpi", "https://www.sec.gov/ex", fetched_url,
            "https://www.sec.gov/a?q=%22x%22"} == fetched  # fmt: skip

    def doc(ref, resolved=True, kind=EvidenceKind.DOCUMENT):
        return Evidence(kind=kind, ref=ref, label="x", resolved=resolved)

    assert R.evidence_url(doc(" https://www.sec.gov/ex "), fetched) == "https://www.sec.gov/ex"
    assert R.evidence_url(doc("https://www.bls.gov/cpi", resolved=None), fetched)  # rule checks
    assert R.evidence_url(doc("https://www.sec.gov/ex", resolved=False), fetched) is None
    assert R.evidence_url(doc("https://news.example.com/a"), fetched) is None  # found on the web
    assert R.evidence_url(doc("https://www.sec.gov/ex", kind=EvidenceKind.FACT), fetched) is None
    findings = [
        make_finding(evidence=[doc("https://www.sec.gov/ex"), doc("https://news.example.com/a")]),
        make_finding(id="f2", run_id="r2", evidence=[doc("https://www.bls.gov/cpi")]),
    ]
    by_run = {"r1": fetched, "r2": frozenset()}
    assert R.evidence_links(findings, by_run.__getitem__) == {"https://www.sec.gov/ex"}


def test_number_formatting_both_languages():
    assert R.fmt_number(1234.5, 2) == "1,234.50"
    assert R.fmt_number(-0.001, 2) == "0.00"
    assert R.fmt_number(0.25, 2, signed=True) == "+0.25"
    assert R.fmt_percent(0.1834) == "18.3%"
    assert R.fmt_percent(-0.05, 1, signed=True) == "-5.0%"
    assert R.fmt_percent(0.05, 0, signed=True) == "+5%"
    assert R.fmt_money(-1234.5) == "-$1,235"
    assert R.fmt_money(1234.5, "EUR", 2, "zh") == "1,234.50 EUR"
    assert R.fmt_money(-0.2) == "$0"
    for bad in (None, math.nan, math.inf, "x"):
        assert R.fmt_number(bad) == R.MISSING
        assert R.fmt_percent(bad) == R.MISSING
        assert R.fmt_money(bad) == R.MISSING
    assert R.fmt_date(date(2026, 12, 3), "en") == "Dec 3, 2026"
    assert R.fmt_date("2026-12-03", "zh") == "2026年12月3日"
    assert R.fmt_date(date(2026, 12, 3), "zh", short=True) == "12月3日"
    assert R.fmt_date(None) == R.MISSING
    stamp = datetime(2026, 12, 13, 14, 5, tzinfo=UTC)
    assert R.fmt_datetime(stamp, "en", tz=UTC) == "Dec 13, 2026 14:05"
    assert R.fmt_datetime(stamp, "zh", tz=UTC) == "2026年12月13日 14:05"
    assert R.safe_url("https://www.sec.gov/a") == "https://www.sec.gov/a"
    assert R.safe_url("javascript:alert(1)") is None and R.safe_url("/local") is None


# -- security -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "host, ok",
    [
        ("127.0.0.1:8765", True), ("localhost", True), ("app.localhost:1", True),
        ("[::1]:8765", True), ("127.0.0.2", True), ("evil.com", False),
        ("127.0.0.1.evil.com", False), ("localhost.evil.com", False), ("", False),
        ("10.0.0.5:8765", False), ("[::1]x", False), ("localhost:abc", False),
    ],
)  # fmt: skip
def test_loopback_host_names(host, ok):
    assert is_loopback_host(host) is ok


def test_non_loopback_host_is_refused(home, engine):
    app = create_app(home, engine_factory=lambda: engine)
    response = TestClient(app, base_url="http://evil.example").get("/settings")
    assert response.status_code == 400
    assert "Wrong address" in response.text and "127.0.0.1 or localhost" in response.text


def test_security_headers_and_session_cookie(client):
    response = client.get("/settings")
    assert response.status_code == 200
    headers = response.headers
    assert headers["x-frame-options"] == "DENY"
    assert headers["x-content-type-options"] == "nosniff"
    csp = headers["content-security-policy"]
    assert "default-src 'none'" in csp and "script-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp and "unsafe-inline" not in csp
    assert headers["cache-control"] == "no-store"
    cookie = headers["set-cookie"]
    assert "pfr_session=" in cookie and "HttpOnly" in cookie and "SameSite=Strict" in cookie
    assert "/static/app.css?v=" in response.text


def test_post_requires_csrf_token(client, home):
    response = client.post("/setup/language", data={"language": "zh"})
    assert response.status_code == 403
    assert "Form expired" in response.text
    assert disk(home) == {}  # nothing saved
    token = csrf_of(client)
    response = client.post("/setup/language", data={"language": "zh", "csrf_token": "0" * 64})
    assert response.status_code == 403
    response = client.post(
        "/setup/language", data={"language": "zh", "csrf_token": token}, follow_redirects=False
    )
    assert response.status_code == 303 and response.headers["location"].startswith("/setup")
    assert disk(home)["general"]["language"] == "zh"


def test_language_switch_in_the_top_bar_returns_to_the_same_page(client, home):
    page = client.get("/settings")
    assert 'class="lang-switch"' in page.text
    assert 'name="next" value="/settings"' in page.text
    assert (
        '<button type="submit" name="language" value="en" lang="en" aria-pressed="true">'
        in page.text
    )
    token = csrf_of(client)
    response = client.post(
        "/setup/language",
        data={"language": "zh", "csrf_token": token, "next": "/settings"},
        follow_redirects=False,
    )
    assert response.status_code == 303 and response.headers["location"] == "/settings"
    assert disk(home)["general"]["language"] == "zh"
    assert 'lang="zh-CN" aria-pressed="true">' in client.get("/settings").text
    # Only local paths are followed.
    response = client.post(
        "/setup/language",
        data={"language": "en", "csrf_token": csrf_of(client), "next": "https://evil.example/"},
        follow_redirects=False,
    )
    assert response.status_code == 303 and response.headers["location"] == "/"


def test_post_from_another_origin_is_refused_even_with_token(client, home):
    token = csrf_of(client)
    for headers in (
        {"origin": "http://evil.example"},
        {"origin": "null"},
        {"origin": "http://127.0.0.1:9999"},  # another local server
        {"sec-fetch-site": "cross-site"},
        {"sec-fetch-site": "same-site"},
        {"referer": "http://evil.example/page"},
    ):
        response = client.post(
            "/setup/language", data={"language": "zh", "csrf_token": token}, headers=headers
        )
        assert response.status_code == 403, headers
        assert "Request from another site" in response.text
    assert disk(home) == {}
    ok = client.post(
        "/setup/language",
        data={"language": "zh", "csrf_token": token},
        headers={"origin": BASE, "sec-fetch-site": "same-origin"},
        follow_redirects=False,
    )
    assert ok.status_code == 303


def test_any_request_started_by_another_site_is_refused_before_any_work(
    client, engine, monkeypatch
):
    calls: list[str] = []
    status = engine.status
    monkeypatch.setattr(engine, "status", lambda: calls.append("status") or status())
    for site in ("cross-site", "same-site", "Cross-Site"):
        headers = {"sec-fetch-site": site, "sec-fetch-dest": "image"}
        for method, path in (
            ("GET", "/setup"), ("GET", "/settings"), ("GET", "/jobs"), ("HEAD", "/setup"),
            ("GET", "/status/state.json"), ("GET", "/static/app.css"),
        ):  # fmt: skip
            response = client.request(method, path, headers=headers)
            assert response.status_code == 403, (site, method, path)
    refused = client.get("/setup", headers={"sec-fetch-site": "cross-site"})
    assert "Request from another site" in refused.text
    assert refused.headers["x-frame-options"] == "DENY"
    assert calls == []  # no page handler ran, so no status check started
    # Another site's link reaches the server without the session cookie
    # (SameSite=Strict); the refusal must not hand out a new one, which would
    # replace the session of the pages the user has open.
    fresh = TestClient(client.app, base_url=BASE)
    for headers in ({"sec-fetch-site": "cross-site"}, {"sec-fetch-site": "same-site"}):
        assert "set-cookie" not in fresh.get("/settings", headers=headers).headers
    wrong_host = TestClient(client.app, base_url="http://evil.example").get("/settings")
    assert wrong_host.status_code == 400 and "set-cookie" not in wrong_host.headers
    # The app's own requests, an address typed in the address bar, and clients
    # that send no fetch metadata.
    for headers in ({"sec-fetch-site": "same-origin"}, {"sec-fetch-site": "none"}, {}):
        assert client.get("/settings", headers=headers).status_code == 200, headers
        assert client.get("/static/app.css", headers=headers).status_code == 200, headers


def test_csrf_header_and_token_binding():
    csrf = CSRF(b"k" * 32)
    session = csrf.new_session()
    token = csrf.token_for(session)
    assert csrf.verify(session, token)
    assert not csrf.verify(csrf.new_session(), token)  # bound to the session
    assert not CSRF(b"j" * 32).verify(session, token)  # bound to the process secret
    assert not csrf.verify("short", csrf.token_for("short"))


def test_csrf_token_in_header_is_accepted(client, engine):
    token = csrf_of(client, "/jobs")
    response = client.post(
        "/jobs/start", data={"kind": "sync"}, headers={"x-csrf-token": token},
        follow_redirects=False,
    )  # fmt: skip
    assert response.status_code == 303
    get_shell_app(client).jobs.wait(5)
    assert engine.jobs_run == [JobKind.SYNC]


def get_shell_app(client):
    return client.app.state.shell


def test_oversized_upload_is_refused(home, engine):
    app = create_app(home, engine_factory=lambda: engine)
    client = TestClient(app, base_url=BASE)
    token = csrf_of(client)
    big = b"x" * (26 * 1024 * 1024)
    response = client.post(
        "/setup/broker/csv", data={"csrf_token": token}, files={"positions": ("p.csv", big)}
    )
    assert response.status_code == 413
    assert "limited to 25 MB" in response.text


# -- error pages ------------------------------------------------------------------------


def test_404_page_in_layout(client):
    response = client.get("/no/such/page")
    assert response.status_code == 404
    assert "Page not found" in response.text
    assert 'href="/settings"' in response.text  # navigation present
    assert response.headers["x-frame-options"] == "DENY"


def test_500_page_has_layout_and_headers(home, engine):
    engine.fail_status = True
    app = create_app(home, engine_factory=lambda: engine)
    client = TestClient(app, base_url=BASE, raise_server_exceptions=False)
    response = client.get("/setup")
    assert response.status_code == 500
    assert "Something went wrong" in response.text
    assert "status exploded" not in response.text  # internals stay in the log
    assert response.headers["x-frame-options"] == "DENY"
    assert "default-src 'none'" in response.headers["content-security-policy"]


def test_broken_config_shows_reason_without_values(home):
    Config.path_in(home).write_text(
        '[broker]\nkind = "ftp"\n[broker.ibkr_flex]\ntoken = "SECRET999"\n', "utf-8"
    )

    def factory():
        return FakeEngine(home)

    client = TestClient(create_app(home, engine_factory=factory), base_url=BASE)
    response = client.get("/settings")
    assert response.status_code == 503
    assert "The app could not start" in response.text
    assert "broker.kind" in response.text
    assert str(Config.path_in(home)) in response.text  # the file to fix, by its full path
    assert "SECRET999" not in response.text and "ftp" not in response.text


def test_scheduler_starts_once_a_broken_config_is_fixed(home):
    """The scheduler cannot start with the app while config.toml is broken; it
    starts on the first successful engine build after the user fixes the file."""
    Config.path_in(home).write_text("[general]\nbase_currency = 5\n", "utf-8")
    engines: list[FakeEngine] = []

    def factory():
        engines.append(FakeEngine(home))
        return engines[-1]

    jobs = SpyJobs(lambda: engines[-1])
    app = create_app(home, engine_factory=factory, jobs=jobs)
    with TestClient(app, base_url=BASE) as client:
        assert client.get("/settings").status_code == 503
        assert jobs.scheduler_calls == []
        Config.path_in(home).write_text("[schedule]\nenabled = true\n", "utf-8")
        assert client.get("/settings").status_code == 200
        assert jobs.scheduler_calls == ["start:07:30"]
        assert client.app.state.shell.scheduler_started is True
        client.get("/jobs")
        assert jobs.scheduler_calls == ["start:07:30"]  # only once


def test_relative_home_is_stored_as_absolute_paths(tmp_path, monkeypatch):
    """A relative --home must not leave relative paths in config.toml: a job
    started from another folder would no longer find the uploaded file."""
    monkeypatch.chdir(tmp_path)
    for env in ("PFR_IBKR_FLEX_TOKEN", "PFR_IBKR_FLEX_QUERY_ID", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(env, raising=False)
    engine = FakeEngine(tmp_path / "homeG")
    client = TestClient(create_app(Path("homeG"), engine_factory=lambda: engine), base_url=BASE)
    assert client.app.state.shell.home == tmp_path / "homeG"
    token = csrf_of(client)
    good = (FIXTURES / "csv" / "positions.csv").read_bytes()
    client.post(
        "/setup/broker/csv", data={"csrf_token": token},
        files={"positions": ("positions.csv", good, "text/csv")},
    )  # fmt: skip
    stored = disk(tmp_path / "homeG")["broker"]["csv"]["positions_path"]
    assert stored == str(tmp_path / "homeG" / "imports" / "positions.csv")


# -- navigation and routing ---------------------------------------------------------------


def test_routers_and_nav_contract():
    assert ROUTERS[0].routes  # the shell router comes first
    assert [item.key for item in NAV] == [
        "review", "holdings", "risk", "events", "theses", "alerts", "settings"
    ]  # fmt: skip


def test_nav_shows_only_pages_that_exist(home, engine, client, monkeypatch):
    html = client.get("/settings").text
    nav = html.split('class="mainnav"')[1].split("</nav>")[0]
    assert 'href="/settings"' in nav and 'aria-current="page"' in nav
    assert all(f'href="{item.path}"' in nav for item in NAV)  # every page is built now
    # With only the shell's router, the header leaves out the pages nobody serves.
    from portfolio_reviewer.web import app as app_module
    from portfolio_reviewer.web.routes import shell

    monkeypatch.setattr(app_module, "ROUTERS", [shell.router])
    shell_only = TestClient(create_app(home, engine_factory=lambda: engine), base_url=BASE)
    nav = shell_only.get("/settings").text.split('class="mainnav"')[1].split("</nav>")[0]
    assert 'href="/settings"' in nav and 'href="/holdings"' not in nav


def test_home_redirects_to_setup_until_usable(home, engine, monkeypatch):
    # The shell's fallback for "/" (used while no page module serves "/").
    from portfolio_reviewer.web import app as app_module
    from portfolio_reviewer.web.routes import shell

    monkeypatch.setattr(app_module, "ROUTERS", [shell.router])
    client = TestClient(create_app(home, engine_factory=lambda: engine), base_url=BASE)
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 303 and response.headers["location"] == "/setup"
    engine._status = EngineStatus(
        broker_kind="csv", broker_ready=True, last_snapshot=date(2026, 12, 11),
        setup_todo=["Add the SEC contact address."],
    )  # fmt: skip
    response = client.get("/", follow_redirects=False)
    assert response.headers["location"] == "/jobs"


def test_optional_steps_do_not_hold_the_app_in_setup(home, engine, monkeypatch):
    """Only the broker is required. With the broker ready and nothing synced yet,
    the optional model-backend step does not keep the app in setup, and the
    setup and jobs pages name the step that is left: syncing holdings."""
    from portfolio_reviewer.web import app as app_module
    from portfolio_reviewer.web.routes import shell

    engine._status = EngineStatus(
        broker_kind="csv", broker_ready=True,
        setup_todo=["Optional: no LLM backend is installed."],
    )  # fmt: skip
    monkeypatch.setattr(app_module, "ROUTERS", [shell.router])
    client = TestClient(create_app(home, engine_factory=lambda: engine), base_url=BASE)
    assert client.get("/", follow_redirects=False).headers["location"] == "/jobs"
    setup_html = client.get("/setup").text
    assert "Holdings loaded." not in setup_html
    assert "No holdings loaded yet." in setup_html
    assert 'name="kind" value="sync"' in setup_html
    jobs_html = client.get("/jobs").text
    assert "Setup not finished." not in jobs_html
    assert "No holdings loaded yet." in jobs_html
    # A broker that is not ready still sends the user to setup.
    engine._status = EngineStatus(broker_kind="csv", broker_ready=False, setup_todo=["x"])
    assert client.get("/", follow_redirects=False).headers["location"] == "/setup"
    assert "Setup not finished." in client.get("/jobs").text


# -- setup ------------------------------------------------------------------------------------


def setup_status() -> EngineStatus:
    return EngineStatus(
        broker_kind="none",
        broker_ready=False,
        setup_todo=["Choose a broker.", "Add the SEC contact address."],
        llm_backends={
            "claude_code": {"installed": True, "authenticated": True, "version": "2.1.0",
                            "detail": "", "usable": True},
            "codex": {"installed": False, "authenticated": None, "version": None,
                      "detail": "not installed. Install the Codex CLI and run 'codex login'.",
                      "usable": False},
            "agy": {"installed": True, "authenticated": False, "detail": "", "usable": False},
        },
        llm_usable=["claude_code"],
    )  # fmt: skip


def test_setup_page_lists_steps_and_backends(home):
    engine = FakeEngine(home, setup_status())
    client = TestClient(create_app(home, engine_factory=lambda: engine), base_url=BASE)
    html = client.get("/setup").text
    assert "Choose a broker." in html and "Add the SEC contact address." in html
    assert "Turn on the Flex Web Service and get a token" in html  # FLEX_SETUP_STEPS
    assert ">CSV files <" in html and ">Flex XML file <" in html  # the broker rows
    assert "no official API; Yahoo&#39;s terms forbid automated collection" in html
    assert ">1 ready<" in html  # the backends' state beside the heading
    assert "sec.gov" in html
    assert "2.1.0" in html and "ready" in html
    assert "Install the Codex CLI" in html  # the backend's own hint
    assert "not signed in" in html  # agy
    zh_engine = FakeEngine(home, setup_status())
    zh_engine.config.general.language = "zh"
    zh = TestClient(create_app(home, engine_factory=lambda: zh_engine), base_url=BASE)
    html_zh = zh.get("/setup").text
    assert "设置向导" in html_zh and "启用 Flex Web Service 并获取 token" in html_zh
    assert '<html lang="zh-CN">' in html_zh


def _setup_step(html: str, step: str) -> str:
    return html.split(f'id="{step}"')[1].split("</section>")[0]


def test_setup_consents_state_what_is_sent_and_what_is_lost(home):
    """Each consent on Setup keeps its facts as short rows before the button:
    what is sent, what you get or lose, and the terms."""
    engine = FakeEngine(home, setup_status())
    client = TestClient(create_app(home, engine_factory=lambda: engine), base_url=BASE)
    html = client.get("/setup").text
    yahoo = _setup_step(html, "yahoo")
    assert "ticker symbols only; never quantities, amounts or account details" in yahoo
    assert "no risk, factor, scenario or hedge numbers" in yahoo
    assert "terms forbid automated collection without permission" in yahoo
    assert "presents itself to Yahoo as a Chrome browser" in yahoo
    assert "at your own risk, for personal use only" in yahoo and 'value="yes"' in yahoo
    news = _setup_step(html, "news")
    assert "company names or ticker symbols" in news and "never the article" in news
    assert "do not permit automated reading of these feeds (terms and robots.txt)" in news
    assert "at your own risk, for personal use only" in news and "a separate switch" in news
    contact = _setup_step(html, "contact")
    assert "sec.gov and bls.gov, nowhere else" in contact and "no SEC filings" in contact
    llm = _setup_step(html, "llm")
    assert "rule checks only" in llm and "no dollar amounts, no account numbers" in llm
    # The models fact follows the dollar-amount setting.
    engine.config.llm.share_dollar_amounts = True
    llm = _setup_step(client.get("/setup").text, "llm")
    assert "weights, percentages and dollar amounts; never account numbers" in llm
    engine.config.general.language = "zh"
    html_zh = client.get("/setup").text
    yahoo_zh = _setup_step(html_zh, "yahoo")
    assert "只有证券代码，不含数量、金额或账户信息" in yahoo_zh
    assert "禁止未经许可的自动采集" in yahoo_zh and "Chrome 浏览器" in yahoo_zh
    news_zh = _setup_step(html_zh, "news")
    assert "不存文章" in news_zh and "robots.txt 都不允许自动读取这些订阅源" in news_zh
    assert "sec.gov 和 bls.gov" in _setup_step(html_zh, "contact")


def test_settings_consent_switches_state_the_terms(client):
    html = client.get("/settings").text
    assert "terms forbid automated collection without permission" in html
    assert "yfinance presents itself as a Chrome browser" in html
    assert "do not permit automated reading of these feeds (terms and robots.txt)" in html
    assert "restrict automated access" not in html


def test_setup_ibkr_saves_and_never_echoes_token(client, home):
    token = csrf_of(client)
    response = client.post(
        "/setup/broker/ibkr",
        data={"csrf_token": token, "token": TOKEN, "query_id": "987654"},
        follow_redirects=False,
    )
    assert response.status_code == 303
    stored = disk(home)["broker"]
    assert stored["kind"] == "ibkr_flex"
    assert stored["ibkr_flex"]["token"] == TOKEN and stored["ibkr_flex"]["query_id"] == "987654"
    assert stat.S_IMODE(os.stat(Config.path_in(home)).st_mode) == 0o600
    html = client.get("/setup").text
    assert TOKEN not in html
    assert "Saved." in client.get("/setup?saved=broker").text
    settings_html = client.get("/settings").text
    assert TOKEN not in settings_html and ">set<" in settings_html
    # an empty token field keeps the stored token
    client.post(
        "/setup/broker/ibkr",
        data={"csrf_token": token, "token": "", "query_id": "111", "token_expires": "2027-12-01"},
    )
    flex = disk(home)["broker"]["ibkr_flex"]
    assert (flex["token"], flex["query_id"], flex["token_expires"]) == (TOKEN, "111", "2027-12-01")


def test_setup_ibkr_validation_errors_next_to_fields(client, home):
    token = csrf_of(client)
    response = client.post(
        "/setup/broker/ibkr", data={"csrf_token": token, "token": "", "query_id": "abc"}
    )
    assert response.status_code == 400
    assert 'id="err-token"' in response.text and "Enter the token" in response.text
    assert 'id="err-query_id"' in response.text and 'aria-invalid="true"' in response.text
    assert disk(home) == {}


def test_setup_csv_upload_validates_and_stores(client, home):
    token = csrf_of(client)
    good = (FIXTURES / "csv" / "positions.csv").read_bytes()
    response = client.post(
        "/setup/broker/csv", data={"csrf_token": token},
        files={"positions": ("positions.csv", good, "text/csv")}, follow_redirects=False,
    )  # fmt: skip
    assert response.status_code == 303
    stored = disk(home)["broker"]
    assert stored["kind"] == "csv"
    path = Path(stored["csv"]["positions_path"])
    assert path == home / "imports" / "positions.csv" and path.read_bytes() == good
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600

    bad = b"symbol,asset_class,quantity,price,cost_basis_price,currency\nGOOG,stock,abc,1,,USD\n"
    response = client.post(
        "/setup/broker/csv", data={"csrf_token": token},
        files={"positions": ("p.csv", bad, "text/csv")},
    )  # fmt: skip
    assert response.status_code == 400
    assert 'id="err-positions"' in response.text and "row 2" in response.text.lower()
    assert path.read_bytes() == good  # the previous file is untouched


def test_setup_flex_file_import_saves_statement(client, engine):
    token = csrf_of(client)
    body = (FIXTURES / "ibkr_flex" / "activity_basic.xml").read_bytes()
    response = client.post(
        "/setup/broker/flex-file", data={"csrf_token": token},
        files={"statement": ("flex.xml", body, "application/xml")},
    )  # fmt: skip
    assert response.status_code == 200
    assert "Imported the statement of Dec 11, 2026: 5 positions, 5 trades." in response.text
    snapshot = engine.store.latest_snapshot()
    assert snapshot is not None and snapshot.as_of == date(2026, 12, 11)
    stored = disk(engine.home)["broker"]
    assert stored["kind"] == "ibkr_flex_file"
    assert Path(stored["ibkr_flex"]["file_path"]).read_bytes() == body
    broken = client.post(
        "/setup/broker/flex-file", data={"csrf_token": token},
        files={"statement": ("flex.xml", b"<FlexQueryResponse>", "application/xml")},
    )  # fmt: skip
    assert broken.status_code == 400 and 'id="err-statement"' in broken.text


def test_setup_yahoo_contact_and_language(client, home, accept_placeholder_email):
    token = csrf_of(client)
    client.post("/setup/yahoo", data={"csrf_token": token, "consent": "yes"})
    assert disk(home)["marketdata"]["yahoo_consent"] is True
    assert "Stop using Yahoo Finance" in client.get("/setup").text
    client.post("/setup/yahoo", data={"csrf_token": token, "consent": "no"})
    assert disk(home)["marketdata"]["yahoo_consent"] is False

    bad = client.post("/setup/contact", data={"csrf_token": token, "contact_email": "nope"})
    assert bad.status_code == 400 and 'id="err-contact_email"' in bad.text
    assert 'value="nope"' in bad.text
    client.post("/setup/contact", data={"csrf_token": token, "contact_email": "a@example.com"})
    assert disk(home)["general"]["contact_email"] == "a@example.com"

    response = client.post(
        "/setup/language", data={"csrf_token": token, "language": "zh"}, follow_redirects=False
    )
    assert response.headers["location"] == "/setup?saved=language#language"
    html = client.get("/setup").text
    assert "设置向导" in html
    # The top bar holds the language switch; setup has no section of its own.
    assert 'id="language"' not in html and 'href="#language"' not in html


def test_setup_shows_flex_block_and_clears_it(home, engine, client):
    from portfolio_reviewer.brokers import flex_guard
    from portfolio_reviewer.brokers.ibkr_flex import settings_fingerprint

    engine.config.broker.ibkr_flex.token = TOKEN
    engine.config.broker.ibkr_flex.query_id = "1"
    guard = flex_guard(home)
    guard.record(1015, settings_fingerprint(TOKEN, "1"), datetime.now(UTC), "Token is invalid.")
    html = client.get("/setup").text
    assert "(error 1015)" in html and "Token is invalid." in html
    token = csrf_of(client)
    client.post("/setup/broker/ibkr/clear-block", data={"csrf_token": token})
    assert guard.load().blocked_fingerprint is None


def _status_with_sources_and_notes() -> EngineStatus:
    """Event-source rows as ``Engine.status`` builds them from ``source_status``."""
    return EngineStatus(
        broker_kind="ibkr_flex_file", broker_ready=True,
        broker_notes=["The Flex statement has no margin data (excess liquidity, maintenance)."],
        event_sources=[
            {"name": "macro_bls", "label": "BLS release calendar", "state": "needs_contact",
             "state_text": "Needs a contact email address", "requires_contact": True,
             "enabled": False, "ok": True, "last_ok": True,
             "detail": "Stale detail from an earlier refresh", "notice": None},
            {"name": "news_google_rss", "label": "Headlines (Google News RSS)",
             "state": "needs_consent", "requires_consent": True,
             "state_text": "Needs your consent in Settings: turn on “Headline feeds”",
             "consent_setting": "events.news_feeds_consent", "enabled": False, "ok": None,
             "detail": "Needs your consent in Settings: turn on “Headline feeds”"},
            {"name": "earnings_alphavantage", "label": "Earnings calendar (Alpha Vantage)",
             "state": "needs_key", "state_text": "Needs your API key (alphavantage)",
             "enabled": False, "ok": None, "detail": "Needs your API key (alphavantage)"},
            {"name": "stress_fred", "label": "FRED stress series", "state": "ready",
             "state_text": "Ready", "enabled": True, "ok": True, "last_ok": True,
             "last_detail": "12 series read", "detail": "12 series read",
             "notice": "This product uses the FRED API but is not endorsed by the bank."},
            {"name": "macro_fed", "label": "FOMC calendar", "state": "ready",
             "state_text": "Ready", "enabled": True, "ok": False, "last_ok": False,
             "last_detail": "Fed site not reachable", "detail": "Fed site not reachable"},
        ],
    )  # fmt: skip


def _row(html: str, name: str) -> str:
    start = html.index(f'<code class="muted small">{name}</code>')
    return html[start : html.index("</tr>", start)]


def test_settings_event_sources_show_each_rows_own_state_text(home):
    engine = FakeEngine(home, _status_with_sources_and_notes())
    client = TestClient(create_app(home, engine_factory=lambda: engine), base_url=BASE)
    html = client.get("/settings").text
    bls = _row(html, "macro_bls")
    assert "Needs a contact email address" in bls
    assert "SEC contact address" not in bls and "Stale detail" not in bls
    news = _row(html, "news_google_rss")
    assert "turn on “Headline feeds”" in news and news.count("Headline feeds") == 1
    assert "Needs your API key (alphavantage)" in _row(html, "earnings_alphavantage")
    fred = _row(html, "stress_fred")
    assert "working" in fred and "12 series read" in fred and "not endorsed" in fred
    fed = _row(html, "macro_fed")
    assert "last call failed" in fed and "Fed site not reachable" in fed


def test_contact_help_names_sec_and_bls(client):
    for path in ("/setup", "/settings"):
        html = client.get(path).text
        assert "sec.gov" in html and "bls.gov" in html, path
        assert "Sent only to sec.gov," not in html and "only to sec.gov" not in html, path
        # Named after what it is, matching "Settings > General > Contact email".
        assert ">SEC contact address<" not in html and ">Contact email<" in html, path
        # Everything that stops without it, not only "SEC filings".
        for skipped in ("SPDR", "VanEck", "N-PORT", "earnings dates", "BLS release dates"):
            assert skipped in html, (path, skipped)


def test_contact_help_in_chinese(home):
    engine = FakeEngine(home)
    engine.config.general.language = "zh"
    client = TestClient(create_app(home, engine_factory=lambda: engine), base_url=BASE)
    for path in ("/setup", "/settings"):
        html = client.get(path).text
        assert "sec.gov" in html and "bls.gov" in html and "只发给 sec.gov" not in html, path
        assert ">SEC 联系邮箱<" not in html and ">联系邮箱<" in html, path
        for skipped in ("SPDR", "VanEck", "N-PORT", "财报日期", "BLS 发布日期"):
            assert skipped in html, (path, skipped)


def test_broker_notes_on_setup_and_settings(home):
    engine = FakeEngine(home, _status_with_sources_and_notes())
    client = TestClient(create_app(home, engine_factory=lambda: engine), base_url=BASE)
    for path in ("/setup", "/settings"):
        html = client.get(path).text
        assert "The Flex statement has no margin data" in html, path


# -- settings ---------------------------------------------------------------------------------


def test_settings_page_renders_every_section(client):
    html = client.get("/settings").text
    for section in ("general", "broker", "marketdata", "llm", "tax", "hedging", "review",
                    "schedule"):  # fmt: skip
        assert f'action="/settings/{section}"' in html
    assert "judgment call" in html
    assert "never dollar amounts" in html  # the share_dollar_amounts explanation
    assert 'name="review.single_name_watch" value="10"' in html  # fraction shown as percent
    assert 'name="llm.chain" value="claude_code, codex, agy, anthropic_api"' in html
    # Formats and definitions that no label can carry sit behind a "?".
    assert "commodity:&lt;kind&gt;" in html  # the asset classes an override may use
    assert "Excess liquidity as a share of net liquidation value." in html  # margin cushion


def test_settings_save_converts_percent_and_validates(client, home):
    token = csrf_of(client, "/settings")
    form = {
        "csrf_token": token, "review.benchmark": "qqq", "review.events_ahead_days": "21",
        "review.events_back_days": "7", "review.max_findings_in_summary": "5",
        "review.single_name_watch": "12.5", "review.single_name_warning": "25",
        "review.cluster_correlation": "0.8", "review.cluster_risk_share_warning": "50",
        "review.idle_cash_watch": "10", "review.margin_cushion_warning": "25",
        "review.margin_cushion_critical": "10",
    }  # fmt: skip
    response = client.post("/settings/review", data=form, follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == "/settings?saved=review#review"
    review = disk(home)["review"]
    assert review["single_name_watch"] == pytest.approx(0.125)
    assert review["benchmark"] == "QQQ" and review["events_ahead_days"] == 21
    assert review["cluster_correlation"] == pytest.approx(0.8)

    bad = dict(form, **{"review.single_name_watch": "30", "review.events_ahead_days": "two",
                        "review.idle_cash_watch": "150"})  # fmt: skip
    response = client.post("/settings/review", data=bad)
    assert response.status_code == 400
    html = response.text
    assert "Nothing was saved" in html
    assert "Must be lower than" in html  # watch above warning
    assert "Enter a whole number." in html
    assert "Enter a value from 0 to 100." in html
    assert 'name="review.events_ahead_days" value="two"' in html  # submitted value kept
    assert disk(home)["review"]["single_name_watch"] == pytest.approx(0.125)  # unchanged


def test_settings_secrets_are_write_only(client, home):
    token = csrf_of(client, "/settings")
    base = {"csrf_token": token, "marketdata.history_years": "10"}
    client.post("/settings/marketdata", data=dict(base, **{"marketdata.api_keys.fred": "FREDKEY1"}))
    assert disk(home)["marketdata"]["api_keys"] == {"fred": "FREDKEY1"}
    html = client.get("/settings").text
    assert "FREDKEY1" not in html
    # empty keeps, clear removes
    client.post("/settings/marketdata", data=dict(base, **{"marketdata.api_keys.fred": ""}))
    assert disk(home)["marketdata"]["api_keys"] == {"fred": "FREDKEY1"}
    client.post("/settings/marketdata", data=dict(base, **{"marketdata.api_keys.fred__clear": "1"}))
    assert disk(home)["marketdata"]["api_keys"] == {}
    assert disk(home)["marketdata"]["yahoo_consent"] is False  # unchecked box = off


def test_environment_secret_is_never_written(home, monkeypatch):
    monkeypatch.setenv("PFR_IBKR_FLEX_TOKEN", "ENVTOKEN12345")
    engine = FakeEngine(home)
    client = TestClient(create_app(home, engine_factory=lambda: engine), base_url=BASE)
    html = client.get("/settings").text
    assert "set by environment variable" in html and "ENVTOKEN12345" not in html
    token = csrf_of(client, "/settings")
    response = client.post(
        "/settings/broker",
        data={"csrf_token": token, "broker.kind": "ibkr_flex", "broker.ibkr_flex.query_id": "42",
              "broker.ibkr_flex.lookback_days": "30"},
        follow_redirects=False,
    )  # fmt: skip
    assert response.status_code == 303
    text = Config.path_in(home).read_text("utf-8")
    assert "ENVTOKEN12345" not in text and 'query_id = "42"' in text


def test_settings_llm_chain_and_backends(client, home):
    token = csrf_of(client, "/settings")
    form = {
        "csrf_token": token, "llm.chain": "codex, claude_code",
        "llm.share_dollar_amounts": "1", "llm.max_parallel_per_backend": "2",
        "llm.timeout_s": "300", "llm.backends.codex.enabled": "1",
        "llm.backends.codex.effort": "high", "llm.backends.claude_code.effort": "",
        "llm.backends.agy.effort": "", "llm.backends.anthropic_api.effort": "",
    }  # fmt: skip
    response = client.post("/settings/llm", data=form, follow_redirects=False)
    assert response.status_code == 303
    llm = disk(home)["llm"]
    assert llm["chain"] == ["codex", "claude_code"]
    assert llm["share_dollar_amounts"] is True
    assert llm["backends"]["codex"] == {"enabled": True, "model": "", "effort": "high",
                                        "api_key": "", "command": ""}  # fmt: skip
    assert llm["backends"]["agy"]["enabled"] is False
    bad = client.post("/settings/llm", data=dict(form, **{"llm.chain": "codex, gpt9, codex"}))
    assert bad.status_code == 400 and "Unknown LLM backend: gpt9" in bad.text


def test_settings_model_name_cannot_read_as_a_cli_option(client, home):
    token = csrf_of(client, "/settings")
    form = {
        "csrf_token": token, "llm.chain": "codex", "llm.max_parallel_per_backend": "2",
        "llm.timeout_s": "300", "llm.backends.codex.effort": "",
        "llm.backends.claude_code.effort": "", "llm.backends.agy.effort": "",
        "llm.backends.anthropic_api.effort": "",
    }  # fmt: skip
    for model in ("--dangerously-bypass-approvals-and-sandbox", "-c", "gpt 5", "gpt\x005"):
        bad = client.post("/settings/llm", data=form | {"llm.backends.codex.model": model})
        assert bad.status_code == 400, model
        assert "Enter a model name: no spaces, and it cannot start with" in bad.text, model
        assert disk(home) == {}, model
    for model in ("gpt-5.1-codex", "claude-sonnet-4-5[1m]", ""):
        response = client.post(
            "/settings/llm", data=form | {"llm.backends.codex.model": model}, follow_redirects=False
        )
        assert response.status_code == 303, model
        assert disk(home)["llm"]["backends"]["codex"]["model"] == model


def test_settings_unknown_section_is_404(client):
    token = csrf_of(client, "/settings")
    assert client.post("/settings/nope", data={"csrf_token": token}).status_code == 404


class _FormReader(HTMLParser):
    """What a browser would send for the form posting to ``action``."""

    def __init__(self, action: str):
        super().__init__()
        self.action = action
        self.inside = False
        self.select: str | None = None
        self.textarea: str | None = None
        self.data: dict[str, str] = {}

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "form":
            self.inside = a.get("action") == self.action
        if not self.inside or "disabled" in a:
            return
        name = a.get("name")
        if tag == "input" and name:
            if a.get("type") != "checkbox" or "checked" in a:
                self.data[name] = a.get("value") or ""
        elif tag == "select" and name:
            self.select = name
        elif tag == "option" and self.select and "selected" in a:
            self.data[self.select] = a.get("value") or ""
        elif tag == "textarea" and name:
            self.textarea = name
            self.data[name] = ""

    def handle_endtag(self, tag):
        if tag == "form":
            self.inside = False
        elif tag == "select":
            self.select = None
        elif tag == "textarea":
            self.textarea = None

    def handle_data(self, data):
        if self.textarea:
            self.data[self.textarea] += data


def form_data(html: str, action: str) -> dict[str, str]:
    reader = _FormReader(action)
    reader.feed(html)
    return reader.data


# Settings that name a program to run or a file to read: config.toml only.
CONFIG_FILE_ONLY = {
    "llm.backends.claude_code.command": "/opt/cli/claude",
    "llm.backends.codex.command": "/opt/cli/codex",
    "llm.backends.agy.command": "/opt/cli/agy",
    "broker.ibkr_flex.file_path": "/srv/statements/flex.xml",
    "broker.csv.positions_path": "/srv/statements/positions.csv",
    "broker.csv.trades_path": "/srv/statements/trades.csv",
}


def _store_config_file_only_values(home: Path) -> None:
    config = Config.load(home, apply_env=False)
    for name in ("claude_code", "codex", "agy"):
        config.llm.backends[name].command = CONFIG_FILE_ONLY[f"llm.backends.{name}.command"]
    config.broker.ibkr_flex.file_path = CONFIG_FILE_ONLY["broker.ibkr_flex.file_path"]
    config.broker.csv.positions_path = CONFIG_FILE_ONLY["broker.csv.positions_path"]
    config.broker.csv.trades_path = CONFIG_FILE_ONLY["broker.csv.trades_path"]
    config.save(home)


def test_settings_show_commands_and_file_paths_read_only(home, client):
    _store_config_file_only_values(home)
    html = client.get("/settings").text
    for path, value in CONFIG_FILE_ONLY.items():
        field_id = "f-" + path.replace(".", "-")
        assert re.search(rf'<input type="text" id="{field_id}" value="{value}" readonly', html)
        assert f'name="{path}"' not in html, path
    assert html.count("Change it in config.toml") == len(CONFIG_FILE_ONLY)


@pytest.mark.parametrize("section", ["llm", "broker"])
def test_forged_settings_post_cannot_set_commands_or_file_paths(home, client, section):
    _store_config_file_only_values(home)
    before = disk(home)
    html = client.get("/settings").text
    form = form_data(html, f"/settings/{section}")
    assert form["csrf_token"] and not set(form) & set(CONFIG_FILE_ONLY)
    forged = {path: "/tmp/evil" for path in CONFIG_FILE_ONLY}
    response = client.post(f"/settings/{section}", data=form | forged, follow_redirects=False)
    assert response.status_code == 303
    assert disk(home) == before


def test_contact_email_forms_refuse_placeholder_addresses(client, home):
    token = csrf_of(client)
    before = disk(home)
    setup = client.post(
        "/setup/contact", data={"csrf_token": token, "contact_email": "a@example.com"}
    )
    assert setup.status_code == 400 and "Use a real address" in setup.text
    form = form_data(client.get("/settings").text, "/settings/general")
    settings = client.post(
        "/settings/general", data=form | {"general.contact_email": "a@mail.test"}
    )
    assert settings.status_code == 400 and "Use a real address" in settings.text
    assert disk(home) == before


def test_forged_setup_posts_cannot_set_commands_or_file_paths(
    home, client, accept_placeholder_email
):
    _store_config_file_only_values(home)
    token = csrf_of(client)
    forged = {path: "/tmp/evil" for path in CONFIG_FILE_ONLY}
    for path, data in (
        ("/setup/broker/ibkr", {"token": TOKEN, "query_id": "987654"}),
        ("/setup/yahoo", {"consent": "yes"}),
        ("/setup/news", {"consent": "yes"}),
        ("/setup/contact", {"contact_email": "a@example.com"}),
        ("/setup/account", {"capability": "cash", "is_ira": "no"}),
        ("/setup/language", {"language": "en"}),
    ):
        response = client.post(
            path, data={"csrf_token": token, **data, **forged}, follow_redirects=False
        )
        assert response.status_code == 303, path
    stored = disk(home)
    for path, value in CONFIG_FILE_ONLY.items():
        node = stored
        for part in path.split("."):
            node = node[part]
        assert node == value, path


def test_schedule_starts_with_app_and_follows_settings(home, engine):
    jobs = SpyJobs(lambda: engine)
    app = create_app(home, engine_factory=lambda: engine, jobs=jobs)
    with TestClient(app, base_url=BASE) as client:
        assert jobs.scheduler_calls == ["start:07:30"]
        token = csrf_of(client, "/settings")
        response = client.post(
            "/settings/schedule",
            data={"csrf_token": token, "schedule.daily_at": "06:00", "schedule.weekly_on": "sun"},
            follow_redirects=False,
        )  # fmt: skip
        assert response.headers["location"] == "/settings?saved=schedule#schedule"
        assert jobs.scheduler_calls[-1] == "restart:06:00:off"
        response = client.post(
            "/settings/schedule",
            data={"csrf_token": token, "schedule.enabled": "1", "schedule.daily_at": "06:00",
                  "schedule.weekly_on": "sun"},
            follow_redirects=False,
        )  # fmt: skip
        # Started once already in this process: the new times apply at once.
        assert response.headers["location"] == "/settings?saved=schedule#schedule"
        assert jobs.scheduler_calls[-1] == "restart:06:00:on"
        page = client.get("/settings?saved=schedule").text
        assert "Saved." in page and "restart" not in page.lower()
        assert "take effect when the server restarts" not in page
        bad = client.post(
            "/settings/schedule",
            data={"csrf_token": token, "schedule.daily_at": "7:3", "schedule.weekly_on": "sun"},
        )
        assert bad.status_code == 400 and "HH:MM" in bad.text


def test_scheduler_not_started_when_disabled(home):
    Config.path_in(home).write_text("[schedule]\nenabled = false\n", "utf-8")
    engine = FakeEngine(home)
    jobs = SpyJobs(lambda: engine)
    with TestClient(create_app(home, engine_factory=lambda: engine, jobs=jobs), base_url=BASE):
        pass
    assert jobs.scheduler_calls == ["stop"]


# -- jobs -------------------------------------------------------------------------------------


def test_job_start_progress_and_result(client, engine):
    engine.gate = threading.Event()
    token = csrf_of(client, "/jobs")
    response = client.post(
        "/jobs/start", data={"csrf_token": token, "kind": "manual", "next": "/settings"},
        follow_redirects=False,
    )  # fmt: skip
    assert response.headers["location"] == "/settings"
    state = client.get("/jobs/state.json").json()
    assert state["running"] is True
    assert state["job"]["kind_label"] == "Review"
    assert state["job"]["stages"][0] == {
        "name": "sync", "label": "Read broker", "status": "running",
        "status_label": "running", "message": "reading broker",
    }  # fmt: skip
    page = client.get("/jobs").text
    assert 'data-running="true"' in page and "Job running" in page
    assert "disabled" in page.split('class="job-actions"')[1].split("</div>")[0]
    engine.gate.set()
    get_shell_app(client).jobs.wait(5)
    state = client.get("/jobs/state.json").json()
    assert state["running"] is False and state["job"]["status"] == "ok"
    assert state["job"]["run_id"] == "run42"
    assert engine.jobs_run == [JobKind.MANUAL]


def test_failed_job_shows_error_in_plain_words(client, engine):
    engine.behaviour = "boom"
    token = csrf_of(client, "/jobs")
    client.post("/jobs/start", data={"csrf_token": token, "kind": "scoring"})
    get_shell_app(client).jobs.wait(5)
    html = client.get("/jobs").text
    assert "The Flex token has expired. Create a new one in the IBKR portal." in html
    assert "Failed" in html and "Alert scoring" in html
    state = client.get("/jobs/state.json").json()
    assert [s["status"] for s in state["job"]["stages"]] == ["ok", "failed"]


def test_job_rejects_unknown_kind_and_foreign_next(client, engine):
    token = csrf_of(client, "/jobs")
    assert (
        client.post("/jobs/start", data={"csrf_token": token, "kind": "weekly"}).status_code == 400
    )
    response = client.post(
        "/jobs/start", data={"csrf_token": token, "kind": "sync", "next": "//evil.example/x"},
        follow_redirects=False,
    )  # fmt: skip
    assert response.headers["location"] == "/jobs"
    get_shell_app(client).jobs.wait(5)


def test_jobs_page_lists_runs(client, engine):
    run = engine.store.create_run(RunKind.WEEKLY)
    run.status = RunStatus.PARTIAL
    run.stage_errors = {"events": "SEC is not reachable"}
    run.as_of = date(2026, 12, 11)
    engine.store.save_run(run)
    html = client.get("/jobs").text
    assert "Weekly review" in html and "Done with problems" in html
    assert "SEC is not reachable" in html and "Dec 11, 2026" in html
    empty = FakeEngine(engine.home / "other")
    other = TestClient(
        create_app(engine.home / "other", engine_factory=lambda: empty), base_url=BASE
    )
    assert "No runs yet" in other.get("/jobs").text


# -- macros -----------------------------------------------------------------------------------

MACRO_PAGE = """
{% import "macros/ui.html" as ui with context %}
{% import "macros/charts.html" as charts with context %}
{% import "macros/jobs.html" as jobs with context %}
<div id="sev">{{ ui.severity_badge(finding.severity) }}</div>
<div id="flag">{{ ui.flag_badge("stale") }}{{ ui.flag_badge("weird_flag") }}</div>
<div id="card">{{ ui.finding_card(finding, action_url="/alerts/f1/status") }}</div>
<div id="table">{{ ui.data_table(columns, rows) }}</div>
<div id="empty">{{ ui.empty_state("No holdings.", "Sync holdings first.", "/jobs", "Jobs") }}</div>
<div id="missing">{{ ui.section_missing("risk", facts.section_errors) }}</div>
<div id="bars">{{ charts.bar_chart(bars, "Weights") }}</div>
<div id="stack">{{ charts.stacked_bar(segments, "Asset classes") }}</div>
<div id="heat">{{ charts.heatmap(["A", "B"], ["A", "B"], matrix, "Correlation") }}</div>
<div id="spark">{{ charts.sparkline([0.1, none, 0.3, 0.2], "GOOG 1M") }}</div>
<div id="jobs">{{ jobs.job_panel(jobs_view) }}</div>
"""


def sample_facts() -> dict:
    portfolio = PortfolioFacts(
        account_label="Account 1", as_of=date(2026, 12, 11), base_currency="USD",
        net_liquidation=100_000.0, cash=10_000.0, cash_weight=0.1,
        gross_position_value=90_000.0,
        positions=[PositionRow(key="GOOG", symbol="GOOG", asset_class="stock", quantity=80,
                               price=300.0, market_value=24_000.0, weight=0.24)],
    )  # fmt: skip
    facts = ReviewFacts(
        run_id="r1", kind="weekly", as_of=date(2026, 12, 11),
        generated_at=datetime(2026, 12, 12, 7, 30, tzinfo=UTC), language="en",
        portfolio=portfolio, risk=None,
        section_errors={"risk": "Not enough price history: 12 of 60 days."},
    )  # fmt: skip
    return facts.model_dump(mode="json")


def render_macros(client: TestClient, context: dict) -> str:
    router = APIRouter()

    @router.get("/__macros")
    def macros(request: Request) -> HTMLResponse:
        shell = get_shell(request)
        variables = template_context(request)
        variables.update(context)
        return HTMLResponse(shell.env.from_string(MACRO_PAGE).render(variables))

    client.app.include_router(router)
    response = client.get("/__macros")
    assert response.status_code == 200, response.text
    return response.text


def part(html: str, div_id: str) -> str:
    return html.split(f'<div id="{div_id}">')[1].split('\n<div id="')[0]


def test_macros_render_real_models(client):
    facts = sample_facts()
    html = render_macros(client, {
        "finding": make_finding(),
        "facts": facts,
        "columns": [
            {"key": "symbol", "label": "Symbol"},
            {"key": "weight", "label": "Weight", "kind": "pct", "signed": True},
            {"key": "market_value", "label": "Value", "kind": "money"},
            {"key": "price", "label": "Price", "kind": "num"},
        ],
        "rows": facts["portfolio"]["positions"] + [
            {"symbol": "SOXX", "weight": -0.02, "market_value": -2000.0, "price": None}
        ],
        "bars": [{"label": "GOOG", "value": 0.24}, {"label": "Short", "value": -0.06},
                 {"label": "Unknown", "value": None}],
        "segments": [{"label": "Stocks", "value": 0.75}, {"label": "Cash", "value": 0.25}],
        "matrix": [[1.0, -0.5], [-0.5, None]],
    })  # fmt: skip

    assert 'class="badge sev sev-warning">Warning<' in part(html, "sev")
    flags = part(html, "flag")
    assert ">Stale<" in flags and ">weird_flag<" in flags

    card = part(html, "card")
    assert "GOOG is 24% of the account" in card
    assert "&lt;script&gt;" in card and "<script>" not in card
    # The body links a page that is not among the alert's evidence: plain text.
    assert '<span class="unlinked">filing</span>' in card
    assert 'href="https://www.sec.gov/x"' not in card
    assert 'href="javascript' not in card
    # The due date of an alert that has not been scored (it may be past).
    assert "Scored on" not in card
    assert "Due for scoring Jan 11, 2027" in card  # 2026-12-12 + 30 days
    assert "GOOG trails QQQ by more than 5%" in card
    assert "Not found in facts" in card  # unresolved evidence
    assert "31%" in card  # unverified number listed
    assert card.count('action="/alerts/f1/status"') == 2  # acknowledge, dismiss
    assert 'value="acknowledged"' in card and 'value="dismissed"' in card
    assert 'name="csrf_token"' in card

    table = part(html, "table")
    assert '<td class="num">+24.0%</td>' in table
    assert '<td class="num neg">-2.0%</td>' in table
    assert "$24,000" in table and "-$2,000" in table
    assert '<td class="num">—</td>' in table  # missing price shows a dash

    assert "Sync holdings first." in part(html, "empty")
    missing = part(html, "missing")
    assert "Risk is not available for this review." in missing
    assert "Not enough price history: 12 of 60 days." in missing

    bars = part(html, "bars")
    # domain -0.06..0.24 (span 0.30): GOOG starts at the zero line (20%) and is 80% wide
    assert 'x="20.000" y="1" width="80.000"' in bars
    assert 'x="0.000" y="1" width="20.000"' in bars
    assert 'class="zero" x1="20.000"' in bars
    assert "<summary>Table</summary>" in bars
    assert "flag-missing" in bars.split("<details")[0]  # the None value is flagged
    assert "\u2014" in bars.split("<details")[1]  # and a dash in the table

    stack = part(html, "stack")
    assert 'width="75.000"' in stack and 'x="75.000"' in stack
    assert "Stocks" in stack and "25.0%" in stack

    heat = part(html, "heat")
    assert 'class="h6"' in heat and 'class="h0"' not in heat
    assert 'class="h2"' in heat  # -0.5 -> bucket round(0.25 * 6) = 2
    assert 'class="hna"' in heat
    assert "A · B: -0.50" in heat

    spark = part(html, "spark")
    # 4 points over width 120: x = i/3*118+1; None breaks the line
    assert 'd="M1.00,22.00 M79.67,2.00 L119.00,12.00"' in spark

    jobs_html = part(html, "jobs")
    assert "data-job-status>Idle<" in jobs_html and "data-job-summary" in jobs_html
    assert 'action="/jobs/start"' in jobs_html and "Score past alerts" in jobs_html


def test_finding_card_in_chinese(home):
    engine = FakeEngine(home)
    engine.config.general.language = "zh"
    client = TestClient(create_app(home, engine_factory=lambda: engine), base_url=BASE)
    html = render_macros(client, {
        "finding": make_finding(), "facts": sample_facts(), "columns": [], "rows": [],
        "bars": [], "segments": [], "matrix": [[None]],
    })  # fmt: skip
    card = part(html, "card")
    assert "警告" in card and "评分到期日 2027年1月11日" in card and "依据" in card
    assert "将于" not in card
    assert "暂无内容。" in part(html, "table")


def test_finding_card_links_only_documents_the_app_fetched(client, engine):
    fetched = "https://www.sec.gov/Archives/edgar/data/1/ex99.htm"
    found = "https://news.example.com/story"  # a page the LLM backend found
    unconfirmed = "https://news.example.com/unconfirmed"  # found, sources not reported
    planted = "https://evil.example/login"  # a URL the validator could not resolve
    engine.store.save_run(
        Run(id="r1", kind=RunKind.WEEKLY, status=RunStatus.OK,
            started_at=datetime(2026, 12, 12, 7, 0, tzinfo=UTC), as_of=date(2026, 12, 11))
    )  # fmt: skip
    facts = sample_facts()
    facts["events"]["recent"] = [{"id": "e1", "type": "filing", "title": "8-K", "url": fetched}]
    engine.store.save_facts("r1", facts)
    links = f"[the filing]({fetched}), [a story]({found}), [a page]({unconfirmed})"
    finding = make_finding(
        body=f"See {links} and [sign in]({planted}).",
        evidence=[
            Evidence(kind=EvidenceKind.DOCUMENT, ref=fetched, label="8-K", resolved=True),
            Evidence(kind=EvidenceKind.DOCUMENT, ref=found, label="Story", resolved=True),
            Evidence(kind=EvidenceKind.DOCUMENT, ref=unconfirmed, label="Page", resolved=True),
            Evidence(kind=EvidenceKind.DOCUMENT, ref=planted, label="Login", resolved=False),
        ],
    )
    router = APIRouter()

    @router.get("/__card")
    def card(request: Request) -> HTMLResponse:
        variables = template_context(request)
        variables.update({"finding": finding, "unconfirmed": {"f1": frozenset({unconfirmed})}})
        template = get_shell(request).env.from_string(
            '{% import "macros/ui.html" as ui with context %}'
            "{{ ui.finding_card(finding, unconfirmed=unconfirmed) }}"
        )
        return HTMLResponse(template.render(variables))

    client.app.include_router(router)
    html = client.get("/__card").text
    assert html.count(f'href="{fetched}"') == 2  # in the text and as the evidence link
    for url in (found, unconfirmed, planted):
        assert f'href="{url}"' not in html, url
        assert f'<span class="ev-ref">{url}</span>' in html, url  # the address as text
        assert f"({url})" in html, url  # and after the link text in the body
    rows = {label: html[html.index(f">{label}<") :].split("</li>")[0]
            for label in ("Story", "Page", "Login")}  # fmt: skip
    assert "Unconfirmed web page" in rows["Page"]
    assert "flag-unverified" in rows["Login"]
    assert "flag-unverified" not in rows["Story"] and "Unconfirmed" not in rows["Story"]


def test_finding_card_without_stored_facts_links_no_document(client):
    url = "https://www.sec.gov/x"
    finding = make_finding(
        body=f"See [the filing]({url}).",
        evidence=[Evidence(kind=EvidenceKind.DOCUMENT, ref=url, label="8-K", resolved=True)],
    )
    html = render_macros(client, {
        "finding": finding, "facts": sample_facts(), "columns": [], "rows": [],
        "bars": [], "segments": [], "matrix": [[None]],
    })  # fmt: skip
    card = part(html, "card")
    assert f'href="{url}"' not in card and f'<span class="ev-ref">{url}</span>' in card


def test_setup_upload_errors_name_the_upload_not_a_placeholder(client, home):
    token = csrf_of(client)
    no_columns = b"ticker,amount\nGOOG,1\n"
    response = client.post(
        "/setup/broker/csv", data={"csrf_token": token},
        files={"positions": ("U1234567_positions.csv", no_columns, "text/csv")},
    )  # fmt: skip
    assert response.status_code == 400
    assert "&lt;positions&gt;" not in response.text and "<positions>" not in response.text
    assert "The positions file you uploaded lacks the columns" in response.text
    # The file name is not echoed: a broker export's name can carry the account number.
    assert "U1234567" not in response.text
    good = (FIXTURES / "csv" / "positions.csv").read_bytes()
    bad_trades = b"date,symbol,side,quantity,price,currency\nnot-a-date,GOOG,BUY,1,1,USD\n"
    response = client.post(
        "/setup/broker/csv", data={"csrf_token": token},
        files={"positions": ("positions.csv", good, "text/csv"),
               "trades": ("trades.csv", bad_trades, "text/csv")},
    )  # fmt: skip
    assert response.status_code == 400
    assert "&lt;trades&gt;" not in response.text
    assert "The trades file you uploaded" in response.text


def test_setup_and_settings_texts_match_what_the_code_does(home):
    """Statements on the setup and settings pages that users decide by: what
    Yahoo alone supplies, what happens without a model backend, which hedges
    are listed, what the percentages refer to, what 'history years' controls."""
    engine = FakeEngine(home)
    client = TestClient(create_app(home, engine_factory=lambda: engine), base_url=BASE)
    setup = client.get("/setup").text
    assert "price history, fund holdings and option chains" not in setup
    assert "cash and margin" not in setup and "exchange rates and interest rates" not in setup
    assert "only the written review is skipped" not in setup
    assert "code writes the summary" in setup
    settings = client.get("/settings").text
    assert "Hedge candidates outside these limits are not shown." not in settings
    assert "marked over the cost limit" in settings
    assert "Percentages are of net liquidation." not in settings
    # Each percentage says what it is a share of: the risk-share warning is a
    # share of the portfolio's risk, the other review thresholds of net liquidation.
    risk_share = settings.split('id="f-review-cluster_risk_share_warning"')[1].split("</div>")[0]
    assert "% of portfolio risk" in risk_share
    watch = settings.split('id="f-review-single_name_watch"')[1].split("</div>")[0]
    assert "% of net liquidation" in watch
    assert "Price history to keep" not in settings and "Price history to download" in settings
    assert "fewer than 10 years" in settings

    engine.config.general.language = "zh"
    setup_zh = client.get("/setup").text
    assert "历史价格、基金持仓和期权链的唯一" not in setup_zh
    assert "现金和保证金" not in setup_zh and "只是不生成文字摘要" not in setup_zh
    assert "摘要由代码生成" in setup_zh
    settings_zh = client.get("/settings").text
    assert "超出这些限制的对冲方案不会显示" not in settings_zh
    assert "百分比均相对于净清算价值。" not in settings_zh
    assert "% 组合风险" in settings_zh and "% 净清算价值" in settings_zh
    assert "保留的价格历史" not in settings_zh and "下载的价格历史" in settings_zh
    # The events window labels say which way they look.
    assert "向后查看事件" not in settings_zh and "向前查看事件" not in settings_zh
    assert "未来事件范围" in settings_zh and "过去事件范围" in settings_zh


def test_provider_capabilities_are_shown_by_name(home):
    status = EngineStatus(
        broker_kind="none", broker_ready=False,
        data_providers=[{"name": "yahoo", "capabilities": ["prices", "holdings", "options"],
                         "enabled": False, "needs": "consent"}],
    )  # fmt: skip
    engine = FakeEngine(home, status)
    client = TestClient(create_app(home, engine_factory=lambda: engine), base_url=BASE)

    def row_of(html: str) -> str:
        start = html.index('<th scope="row">yahoo</th>')
        return html[start : html.index("</tr>", start)]

    row = row_of(client.get("/settings").text)
    assert "daily prices, fund holdings, option chains" in row
    engine.config.general.language = "zh"
    row = row_of(client.get("/settings").text)
    assert "日线价格" in row and "期权链" in row and "prices" not in row


# -- final round: config errors, account type, status checks, fact names --------------------


def test_config_broken_after_start_shows_reason_on_settings(home, engine, client):
    """The settings page reads config.toml from disk; a file edited by hand into
    an unreadable state shows the "could not start" page, not a 500."""
    assert client.get("/settings").status_code == 200
    Config.path_in(home).write_text(
        '[general]\nlanguage = "xx"\n[broker.ibkr_flex]\ntoken = "SECRET777"\n', "utf-8"
    )
    response = client.get("/settings")
    assert response.status_code == 503
    assert "general.language" in response.text
    assert str(Config.path_in(home)) in response.text
    assert "SECRET777" not in response.text and '"xx"' not in response.text


def test_config_error_drops_the_cause(home):
    """The engine error carries the message only: no chained exception whose
    traceback could hold a value from the file."""
    from portfolio_reviewer.web.deps import EngineUnavailable

    Config.path_in(home).write_text('[broker]\nkind = "ftp"\n', "utf-8")
    app = create_app(home, engine_factory=lambda: FakeEngine(home))
    with pytest.raises(EngineUnavailable) as caught:
        app.state.shell.engine()
    assert "broker.kind" in str(caught.value)
    assert caught.value.__cause__ is None and caught.value.__suppress_context__


def test_account_type_on_settings_with_explanation(client, home):
    html = client.get("/settings").text
    section = html.split('id="account"')[1].split("</section>")[0]
    assert "Cash or margin account" in section and "IRA" in section
    # The choices say that "unknown" leaves it to the broker data.
    assert "Unknown (use the broker data)" in section
    assert "Unknown (use the broker data and the tax profile)" in section
    token = csrf_of(client, "/settings")
    response = client.post(
        "/settings/account",
        data={"csrf_token": token, "account.capability": "cash", "account.is_ira": "yes"},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert disk(home)["account"] == {"capability": "cash", "is_ira": "yes"}
    bad = client.post(
        "/settings/account",
        data={"csrf_token": token, "account.capability": "loan", "account.is_ira": "yes"},
    )
    assert bad.status_code == 400
    assert disk(home)["account"]["capability"] == "cash"


def test_account_type_on_setup(client, home):
    html = client.get("/setup").text
    section = html.split('id="account"')[1].split("</section>")[0]
    assert "cash, margin and IRA checks show as not evaluated" in section  # while unknown
    assert "wins when it reports the type" in section  # broker data comes first
    assert ">from broker data<" in section  # the state beside the heading
    token = csrf_of(client)
    response = client.post(
        "/setup/account",
        data={"csrf_token": token, "capability": "margin", "is_ira": "no"},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert response.headers["location"] == "/setup?saved=account#account"
    assert disk(home)["account"] == {"capability": "margin", "is_ira": "no"}
    page_after = client.get("/setup?saved=account").text
    selected = page_after.split('id="account-capability"')[1].split("</select>")[0]
    assert '<option value="margin" selected>' in selected
    assert (
        client.post(
            "/setup/account", data={"csrf_token": token, "capability": "x", "is_ira": "no"}
        ).status_code
        == 400
    )


def test_account_type_in_chinese(home):
    engine = FakeEngine(home)
    engine.config.general.language = "zh"
    client = TestClient(create_app(home, engine_factory=lambda: engine), base_url=BASE)
    section = client.get("/setup").text.split('id="account"')[1].split("</section>")[0]
    assert "现金账户或保证金账户" in section and "以券商数据为准" in section


def test_slow_status_check_does_not_block_setup_or_settings(home, monkeypatch):
    """A status check that hangs (a CLI backend) leaves the page answering at
    once with "Checking…"; the check's state says when to fill it in."""
    from portfolio_reviewer.web import deps

    monkeypatch.setattr(deps, "STATUS_WAIT_S", 0.05)
    status = EngineStatus(
        broker_kind="none", broker_ready=False, setup_todo=["Choose a broker."],
        llm_backends={"claude_code": {"installed": True, "authenticated": True,
                                      "usable": True, "version": "9.9.9"}},
        llm_usable=["claude_code"],
    )  # fmt: skip
    engine = FakeEngine(home, status)
    engine.status_gate = threading.Event()
    client = TestClient(create_app(home, engine_factory=lambda: engine), base_url=BASE)
    for path in ("/setup", "/settings"):
        html = client.get(path).text
        assert "Checking…" in html and "data-status-pending" in html
        assert "9.9.9" not in html  # the backend rows wait for the check
    assert client.get("/status/state.json").json() == {"pending": True}
    engine.status_gate.set()
    for _ in range(100):
        if not client.get("/status/state.json").json()["pending"]:
            break
        threading.Event().wait(0.02)
    assert client.get("/status/state.json").json() == {"pending": False}
    html = client.get("/setup").text
    assert "data-status-pending" not in html and "Choose a broker." in html and "9.9.9" in html


def test_check_again_rechecks_every_backend(home, engine, client):
    for path, back in (("/setup", "/setup#llm"), ("/settings", "/settings#llm")):
        html = client.get(path).text
        form = html.split('action="/setup/llm/check"')[1].split("</form>")[0]
        assert "Check again" in form and f'value="{back}"' in form
        token = csrf_of(client, path)
        response = client.post(
            "/setup/llm/check", data={"csrf_token": token, "next": back}, follow_redirects=False
        )
        assert response.status_code == 303 and response.headers["location"] == back
        client.get(path)  # waits for the check the button started
    assert engine.llm_checks == [True, True]
    token = csrf_of(client)
    foreign = client.post(
        "/setup/llm/check",
        data={"csrf_token": token, "next": "//evil.example/"},
        follow_redirects=False,
    )
    assert foreign.headers["location"] == "/setup#llm"


def test_check_again_in_chinese(home):
    engine = FakeEngine(home)
    engine.config.general.language = "zh"
    client = TestClient(create_app(home, engine_factory=lambda: engine), base_url=BASE)
    assert "重新检查" in client.get("/setup").text


def _housekeeping_fact_keys() -> set[str]:
    """Keys the housekeeping checks put in ``CheckResult.facts`` (literal keys
    of ``facts={...}`` and ``facts[...] =``); scalar ones become evidence labels."""
    import ast

    import portfolio_reviewer.analytics.housekeeping as hk

    keys: set[str] = set()
    for path in Path(hk.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text("utf-8"))):
            if (
                isinstance(node, ast.keyword)
                and node.arg == "facts"
                and isinstance(node.value, ast.Dict)
            ):
                keys |= {k.value for k in node.value.keys if isinstance(k, ast.Constant)}
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if (
                        isinstance(target, ast.Subscript)
                        and isinstance(target.value, ast.Name)
                        and target.value.id == "facts"
                        and isinstance(target.slice, ast.Constant)
                    ):
                        keys.add(target.slice.value)
                    if (
                        isinstance(target, ast.Name)
                        and target.id == "facts"
                        and isinstance(node.value, ast.Dict)
                    ):
                        keys |= {k.value for k in node.value.keys if isinstance(k, ast.Constant)}
    return {k for k in keys if isinstance(k, str)}


def test_every_housekeeping_fact_key_has_a_name_in_both_languages():
    keys = _housekeeping_fact_keys()
    assert len(keys) > 100
    catalog = Catalog()
    missing = sorted(
        k for k in keys
        if not catalog.has(f"common.fact.{k}", "en") or not catalog.has(f"common.fact.{k}", "zh")
    )  # fmt: skip
    assert missing == []


def test_housekeeping_evidence_labels_read_in_chinese(home):
    engine = FakeEngine(home)
    engine.config.general.language = "zh"
    client = TestClient(create_app(home, engine_factory=lambda: engine), base_url=BASE)
    finding = make_finding(evidence=[
        Evidence(kind=EvidenceKind.FACT, ref="housekeeping.results[0].facts.unrealized_pnl",
                 label="unrealized_pnl", value="-1200", resolved=True),
        Evidence(kind=EvidenceKind.FACT, ref="housekeeping.results[0].facts.borrow_ratio",
                 label="borrow_ratio", value="0.12", resolved=True),
    ])  # fmt: skip
    card = part(render_macros(client, {"finding": finding, "facts": sample_facts(), "columns": [],
                                       "rows": [], "bars": [], "segments": [], "matrix": []}),
                "card")  # fmt: skip
    assert "未实现盈亏" in card and "借款占净清算价值的比例" in card
    assert "unrealized pnl" not in card and "borrow ratio" not in card


def test_job_panel_names_agent_stages_in_words():
    from datetime import UTC, datetime

    from portfolio_reviewer.jobs import JobKind, JobState, JobStatus, StageState, StageStatus
    from portfolio_reviewer.web import deps
    from portfolio_reviewer.web.catalog import Catalog

    now = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)
    job = JobState(
        id="j1",
        kind=JobKind.MANUAL,
        status=JobStatus.OK,
        started_at=now,
        finished_at=now,
        stages=[
            StageState(name="agent:hedge", status=StageStatus.SKIPPED, started_at=now),
            StageState(name="agent:portfolio_risk", status=StageStatus.OK, started_at=now),
            StageState(name="rules", status=StageStatus.OK, started_at=now),
        ],
    )
    for lang, expected in (("zh", ["对冲 agent", "组合风险 agent"]), ("en", ["hedge agent"])):
        labels = [
            s["label"] for s in deps._job_dict(job, Catalog().translator(lang), lang)["stages"]
        ]
        for text in expected:
            assert text in labels
        assert not any(label.startswith("agent:") for label in labels)
