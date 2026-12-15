"""The documentation must keep matching the code: commands, options, config
keys, environment variables, data sources, glossary, links, and no local paths
or personal data."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import pytest
import typer.main

from portfolio_reviewer import config as cfg
from portfolio_reviewer.brokers.csv_import import parse_positions_csv
from portfolio_reviewer.cli import app
from portfolio_reviewer.engine import MESSAGES, Engine
from portfolio_reviewer.events import SOURCE_CATALOGUE
from portfolio_reviewer.events.service import NEXT_DATES_AHEAD_DAYS
from portfolio_reviewer.jobs import JobManager
from portfolio_reviewer.llm.agy import WORKSPACE_DIRNAME
from portfolio_reviewer.marketdata.registry import PROVIDER_FACTORIES
from portfolio_reviewer.models import AssetClass


def collect_problems() -> list[str]:
    ROOT = Path(__file__).resolve().parents[1]
    PACKAGE = ROOT / "src" / "portfolio_reviewer"
    DOCS = [
        ROOT / "README.md",
        ROOT / "README.zh-CN.md",
        ROOT / "CONTRIBUTING.md",
        *sorted((ROOT / "docs").glob("*.md")),
    ]
    problems: list[str] = []
    fail = problems.append

    text = {p: p.read_text("utf-8") for p in DOCS}
    for p in DOCS:
        if not text[p].strip() or len(text[p]) < 1500:
            fail(f"{p.name}: missing or too short")

    # 1. CLI commands and flags --------------------------------------------------------
    group = typer.main.get_command(app)
    assert hasattr(group, "commands")
    commands = {name: cmd for name, cmd in group.commands.items()}
    flags: dict[str, set[str]] = {}
    for name, cmd in commands.items():
        opts = set()
        for param in cmd.params:
            opts.update(o for o in getattr(param, "opts", []) if o.startswith("--"))
        flags[name] = opts
    global_flags = {o for p in group.params for o in p.opts if o.startswith("--")}

    for p, body in text.items():
        for m in re.finditer(r"pfr ([a-z][a-z-]*)((?:[ \t]+[^\s`|]+)*)", body):
            sub, rest = m.group(1), m.group(2)
            if sub not in commands:
                fail(f"{p.name}: unknown command 'pfr {sub}'")
                continue
            for flag in re.findall(r"--[a-z][a-z-]*", rest):
                if flag not in flags[sub] | global_flags | {"--help"}:
                    fail(f"{p.name}: 'pfr {sub}' has no option {flag}")
        for flag in re.findall(r"`(--[a-z][a-z-]*)", body):
            all_flags = set().union(*flags.values()) | global_flags | {"--help"}
            if flag not in all_flags:
                fail(f"{p.name}: option {flag} does not exist")
    for name in commands:
        if f"pfr {name}" not in text[ROOT / "README.md"] and name not in ("init",):
            fail(f"README.md: command 'pfr {name}' not mentioned")

    # 2. Config keys ---------------------------------------------------------------------
    config = cfg.Config()
    sections = set(type(config).model_fields)

    def key_exists(dotted: str) -> bool:
        obj: object = config
        for part in dotted.split("."):
            if isinstance(obj, dict):
                if part in obj:
                    obj = obj[part]
                    continue
                # free-form maps: api_keys, asset_class_overrides, agents, backends
                return True
            fields = getattr(type(obj), "model_fields", None)
            if fields is None or part not in fields:
                return False
            obj = getattr(obj, part)
        return True

    placeholder = re.compile(r"<[^>]+>")
    for p, body in text.items():
        for m in re.finditer(r"`([a-z_]+(?:\.[a-z_<>]+)+)(?: = [^`]*)?`", body):
            dotted = m.group(1)
            head = dotted.split(".")[0]
            if head not in sections:
                continue
            # A package of the same name (review.facts, events.service) is code, not config.
            if (PACKAGE / head / f"{dotted.split('.')[1]}.py").exists():
                continue
            dotted = placeholder.sub("x", dotted)
            if not key_exists(dotted):
                fail(f"{p.name}: config key `{m.group(1)}` does not exist")
        for m in re.finditer(r"`\[([a-z_.<>]+)\]`", body):
            dotted = placeholder.sub("x", m.group(1))
            if dotted.split(".")[0] in sections and not key_exists(dotted):
                fail(f"{p.name}: config section [{m.group(1)}] does not exist")

    # 3. Environment variables ------------------------------------------------------------
    known_env = set(cfg.ENV_OVERRIDES) | {cfg.ENV_HOME}
    for p, body in text.items():
        for env in re.findall(r"`((?:PFR|ANTHROPIC)_[A-Z_]+)`", body):
            if env not in known_env:
                fail(f"{p.name}: environment variable {env} is not read by the app")
    for env in known_env:
        if env not in text[ROOT / "docs" / "SETUP.md"]:
            fail(f"SETUP.md: environment variable {env} not documented")

    # 4. Registries -----------------------------------------------------------------------
    ds = text[ROOT / "docs" / "DATA_SOURCES.md"]
    for info in SOURCE_CATALOGUE:
        if f"`{info.name}`" not in ds:
            fail(f"DATA_SOURCES.md: event source {info.name} missing")
    for name in re.findall(
        r"\| `([a-z_]+)` \| (?:filings|earnings|distributions|macro|stress|news|positions) \|", ds
    ):
        if name not in {i.name for i in SOURCE_CATALOGUE}:
            fail(f"DATA_SOURCES.md: event source {name} is not in the catalogue")
    provider_labels = {
        "YahooProvider": "Yahoo",
        "FrankfurterProvider": "Frankfurter",
        "FredCsvProvider": "FRED",
        "TiingoProvider": "Tiingo",
        "AlphaVantageHoldingsProvider": "Alpha Vantage",
        "FinnhubProfileProvider": "Finnhub",
        "SpdrHoldingsProvider": "SPDR",
        "VanEckHoldingsProvider": "VanEck",
        "SecProvider": "SEC EDGAR",
    }
    for factory in PROVIDER_FACTORIES:
        cls = factory.__name__.split(".")[0]
        if cls == "from_config":
            cls = factory.__qualname__.split(".")[0]
        label = provider_labels.get(cls)
        if label is None:
            fail(f"check script: no label for provider {cls}")
        elif label not in ds:
            fail(f"DATA_SOURCES.md: provider {label} missing")

    # 5. Intended behaviour stated in the brief ----------------------------------------
    for needle, where in [
        ("news_feeds_consent", "README.md"),
        ("mid-tier", "README.md"),
        ("four months", "docs/DATA_SOURCES.md"),
    ]:
        if needle not in text[ROOT / where]:
            fail(f"{where}: does not state '{needle}'")

    # 6. No local paths, personal data or account numbers -------------------------------
    for p, body in text.items():
        for pat, what in [
            ("/" + "Users/[A-Za-z]", "local macOS path"),
            (r"/private/tmp", "local temp path"),
            ("/" + "home/[a-z]", "local Linux home path"),
            (r"\bU\d{6,8}\b", "IBKR account number"),
            (r"[A-Za-z0-9._%+-]+@(?!example\.com)[A-Za-z0-9.-]+\.[a-z]{2,}", "email address"),
        ]:
            for m in re.finditer(pat, body):
                fail(f"{p.name}: {what}: {m.group(0)}")

    # 7. Chinese glossary -----------------------------------------------------------------
    zh = text[ROOT / "README.zh-CN.md"]
    for banned in ("您", "论点", "仓位", "智能体", "发现", "结论", "打分", "成立"):
        if banned in zh:
            fail(f"README.zh-CN.md: uses '{banned}', not allowed by the glossary")
    for required in (
        "复盘",
        "每日检查",
        "提醒",
        "投资逻辑",
        "账户事务",
        "事后回看",
        "复核",
        "汇总",
        "模型后端",
        "依据",
        "验证条件",
        "权重",
        "净清算价值" if "净清算" in zh else "权重",
        "敞口",
        "情景",
        "对冲",
        "应验",
    ):
        if required not in zh:
            fail(f"README.zh-CN.md: glossary term '{required}' never used")

    # 8. Local links ----------------------------------------------------------------------
    for p, body in text.items():
        for target in re.findall(r"\]\(([^)#:\s]+)(?:#[^)]*)?\)", body):
            if not (p.parent / target).exists():
                fail(f"{p.name}: broken link {target}")
    return problems


def test_docs_match_the_code():
    assert collect_problems() == []


ROOT = Path(__file__).resolve().parents[1]


def _doc(name: str) -> str:
    return (ROOT / name).read_text("utf-8")


def _section(body: str, heading: str) -> str:
    """The text of one Markdown section, up to the next heading of any level."""
    start = body.index(heading)
    rest = body[start + len(heading) :]
    end = re.search(r"^#{1,6} ", rest, re.MULTILINE)
    return rest[: end.start()] if end else rest


def test_setup_says_schedule_changes_apply_without_a_restart():
    # The Settings page applies a new schedule by restarting the scheduler thread.
    assert hasattr(JobManager, "restart_scheduler")
    shell_src = (ROOT / "src/portfolio_reviewer/web/routes/shell.py").read_text("utf-8")
    assert "restart_scheduler(" in shell_src
    running = _section(_doc("docs/SETUP.md"), "## 6. Running on a schedule")
    flat = " ".join(running.split())
    assert "is restarted" not in flat
    assert "apply at once" in flat


def test_setup_example_bond_row_is_valued_as_a_percentage_of_par():
    positions = _section(_doc("docs/SETUP.md"), "### 3.1 Positions file")
    blocks = re.findall(r"```csv\n(.*?)```", positions, re.DOTALL)
    bond_blocks = [b for b in blocks if ",bond," in b]
    assert bond_blocks, "SETUP.md 3.1 has no example bond row"
    snapshot, _warnings = parse_positions_csv(bond_blocks[0], as_of=date(2026, 12, 11))
    bonds = [p for p in snapshot.positions if p.instrument.asset_class is AssetClass.BOND]
    assert bonds
    for bond in bonds:
        # Face value times a price quoted per 100 of face value.
        assert bond.market_value == pytest.approx(bond.quantity * bond.mark_price / 100)


def test_data_sources_names_the_events_setting_as_the_display_window():
    ds = " ".join(_doc("docs/DATA_SOURCES.md").split())
    sentence = next(s for s in ds.split(". ") if "four months" in s)
    assert "events_ahead_days" not in sentence
    assert round(NEXT_DATES_AHEAD_DAYS / 30) == 4
    default = cfg.Config().review.events_ahead_days
    assert f"`review.events_ahead_days` (default {default})" in ds


def test_architecture_lists_every_review_stage():
    stages = _section(_doc("docs/ARCHITECTURE.md"), "## Engine and jobs")
    listed = re.findall(r"^\d+\. `([a-z_]+)`", stages, re.MULTILINE)
    expected = [key.removeprefix("stage.") for key in MESSAGES if key.startswith("stage.")]
    assert listed == expected
    assert "does not start scoring jobs" not in " ".join(stages.split())


def test_architecture_says_saved_settings_apply_from_the_next_job():
    assert "next job" in (Engine.save_config.__doc__ or "")
    stages = " ".join(_section(_doc("docs/ARCHITECTURE.md"), "## Engine and jobs").split())
    assert "`Engine.save_config`" in stages
    assert "from the next job" in stages


def test_docs_that_describe_the_cli_working_folder_name_the_agy_exception():
    claims = ("empty temporary folder", "empty working directory", "空的临时文件夹")
    names = ["README.md", "README.zh-CN.md", "docs/ARCHITECTURE.md", "docs/PRIVACY.md"]
    for name in names:
        body = " ".join(_doc(name).split())
        if any(c in body for c in claims):
            assert f"{WORKSPACE_DIRNAME}" in body, f"{name}: agy exception not named"


def _flat(name: str) -> str:
    return " ".join(_doc(name).split())


def test_privacy_and_setup_list_the_yfinance_cache_folder():
    from portfolio_reviewer.marketdata.yahoo import YFINANCE_CACHE_SUBDIR, yfinance_cache_dir

    folder = "/".join(YFINANCE_CACHE_SUBDIR) + "/"
    assert yfinance_cache_dir(Path("home")) == Path("home", *YFINANCE_CACHE_SUBDIR)
    stored = _section(_doc("docs/PRIVACY.md"), "## What is stored, and where")
    assert f"| `{folder}` | Only when Yahoo Finance is on" in stored
    assert "session cookie" in stored
    settings_folder = _section(_doc("docs/SETUP.md"), "## 4. The settings folder")
    assert f"| `{folder}` |" in settings_folder


def test_architecture_lists_every_alert_status_and_superseded_alerts_stay_scored():
    from portfolio_reviewer.findings.models import FindingStatus
    from portfolio_reviewer.store.db import Store

    assert callable(getattr(Store, "supersede_older", None))
    findings = " ".join(_section(_doc("docs/ARCHITECTURE.md"), "## Findings").split())
    for status in FindingStatus:
        words = status.value.replace("_by_", " by the ").replace("_", " ")
        assert words in findings, f"status {status.value} not described"
    assert "superseded alert keeps its verification condition and is still scored" in findings
    stages = " ".join(_section(_doc("docs/ARCHITECTURE.md"), "## Engine and jobs").split())
    assert "`Store.supersede_older(run_id, agents)`" in stages
    scoring = " ".join(_section(_doc("docs/METHODOLOGY.md"), "## 11. Scoring of alerts").split())
    assert "marked superseded" in scoring and "scored like any other" in scoring
    assert 'get the status "Replaced", are still scored' in _flat("README.md")
    assert "已被取代" in _flat("README.zh-CN.md")


def test_docs_state_the_per_agent_override_rule_that_the_service_applies():
    from portfolio_reviewer.config import AgentLLMConfig
    from portfolio_reviewer.llm import agy, anthropic_api, claude_code, codex
    from portfolio_reviewer.llm.service import _overrides

    class Backend:
        def __init__(self, efforts: tuple[str, ...]):
            self.efforts = efforts

    override = AgentLLMConfig(model="m", effort="none")
    assert _overrides("a", Backend(agy.EFFORTS), "a", override) == ("m", "none")
    # A backend reached by fail-over keeps its own model ...
    assert _overrides("b", Backend(agy.EFFORTS), "a", override) == (None, "none")
    # ... and gets the effort only where the value is valid for it.
    assert _overrides("c", Backend(codex.EFFORTS), "a", override) == (None, None)
    takes_none = {
        m.__name__.rsplit(".", 1)[1]
        for m in (agy, anthropic_api, claude_code, codex)
        if "none" in m.EFFORTS
    }
    assert takes_none == {"agy"}
    for name in ("README.md", "docs/ARCHITECTURE.md", "docs/SETUP.md"):
        body = _flat(name)
        assert "first backend" in body, name
        assert "fail-over uses its own `[llm.backends.<name>]` model" in body, name
    for name in ("README.md", "docs/ARCHITECTURE.md"):
        body = _flat(name)
        assert "`none`" in body and "Antigravity" in body, name
    zh = _flat("README.zh-CN.md")
    assert "只用于其顺序中的第一个模型后端" in zh and "`none` 只有 Antigravity 支持" in zh


def test_architecture_states_run_interruption_and_token_warning_from_the_code():
    from portfolio_reviewer import engine

    stages = " ".join(_section(_doc("docs/ARCHITECTURE.md"), "## Engine and jobs").split())
    hours = int(engine.MAX_RUN_AGE.total_seconds() // 3600)
    assert engine.OWNER_PID == "owner_pid"
    assert '`Run.stats["owner_pid"]`' in stages
    assert f"older than {hours} hours" in stages
    assert f"warns {engine.TOKEN_WARNING_DAYS} days before" in stages
    assert "previous review finished" in stages
    assert "unless its severity rises" in stages


def test_docs_name_the_account_type_settings_and_flex_fields():
    from typing import get_args

    from portfolio_reviewer.brokers.ibkr_flex import flex_account_profile
    from portfolio_reviewer.models import AccountTraits, PortfolioSnapshot

    assert "account" in PortfolioSnapshot.model_fields
    profile = flex_account_profile(
        {"accountCapabilities": "Margin", "customerType": "IRA Roth New", "ibEntity": "IBLLC-US"}
    )
    assert set(profile) == set(AccountTraits.model_fields)
    assert profile["capability"] == "margin" and profile["is_ira"] is True

    row = next(
        line
        for line in _section(_doc("docs/SETUP.md"), "## 4. The settings folder").splitlines()
        if line.startswith("| `[account]` |")
    )
    for field, info in cfg.AccountConfig.model_fields.items():
        assert f"`{field}`" in row
        for value in get_args(info.annotation):
            assert f"`{value}`" in row, f"[account] {field} value {value} not listed"
    methodology = " ".join(_section(_doc("docs/METHODOLOGY.md"), "## 8.").split())
    assert "not always known" not in methodology
    for needle in ("Account Capabilities", "`account.capability`", "`account.is_ira`"):
        assert needle in methodology
    assert "Account Capabilities" in _flat("docs/SETUP.md")
    assert "Account Capabilities" in _flat("docs/DATA_SOURCES.md")
    assert "`account.capability`" in _flat("docs/DATA_SOURCES.md")


def test_limitations_say_that_foreign_currency_cash_adds_no_currency_risk():
    from portfolio_reviewer.analytics.exposure import ExposureReport
    from portfolio_reviewer.review.facts import _weights_from_exposure

    fields = ExposureReport.model_fields["positions"].annotation
    position_model = get_args_deep(fields)
    cash = position_model.model_construct(method="cash", weight=0.2, market_symbol="CASH.EUR")
    stock = position_model.model_construct(method="direct", weight=0.8, market_symbol="SAP")
    report = ExposureReport.model_construct(positions=[cash, stock])
    # Broker cash never enters the weights that risk and factors use.
    assert _weights_from_exposure(report) == {"SAP": 0.8}

    limits = " ".join(_section(_doc("README.md"), "## Limitations").split())
    assert "Foreign-currency cash adds no currency risk" in limits
    assert "外币现金不计入货币风险" in _flat("README.zh-CN.md")
    risk = " ".join(_section(_doc("docs/METHODOLOGY.md"), "## 3.").split())
    assert "adds no currency risk" in risk


def get_args_deep(annotation: object) -> type:
    """The model class inside ``list[Model]``."""
    from typing import get_args

    (inner,) = get_args(annotation)
    return inner


def test_readme_names_both_contact_email_recipients():
    from portfolio_reviewer.events.service import CONTACT_SOURCES

    assert {"sec_edgar", "macro_bls"} <= CONTACT_SOURCES
    for name in ("README.md", "README.zh-CN.md"):
        body = _flat(name)
        assert "sec.gov" in body and "bls.gov" in body, name
    assert "BLS release dates are skipped" in _flat("README.md")


def test_architecture_names_the_llm_cost_basis_values_and_the_status_refresh():
    import inspect
    from typing import get_args

    from portfolio_reviewer.store.db import LLMCallRecord

    llm = " ".join(_section(_doc("docs/ARCHITECTURE.md"), "## LLM backends").split())
    values = get_args(LLMCallRecord.model_fields["cost_basis"].annotation)
    assert set(values) == {"actual", "estimate", "none"}
    for value in values:
        assert f"`{value}`" in llm
    assert '"est." pill' in llm and "out of cost totals" in llm
    params = inspect.signature(Engine.llm_status).parameters
    assert "refresh" in params and params["refresh"].default is False
    assert "`Engine.llm_status(refresh=True)`" in llm
    assert "Check again" in _flat("README.md")


def test_data_sources_says_withdrawn_consent_hides_stored_events():
    from portfolio_reviewer.events.models import Event, EventType
    from portfolio_reviewer.events.service import visible_view

    row = Event.build(
        dedupe_key="news:test",
        type=EventType.NEWS,
        date=date(2026, 12, 1),
        title="A made-up headline",
        source="news_google_rss",
    )
    off = cfg.Config()
    assert off.events.news_feeds_consent is False
    assert visible_view(row, off) is None
    on = off.model_copy(
        update={"events": off.events.model_copy(update={"news_feeds_consent": True})}
    )
    assert visible_view(row, on) == row
    ds = _flat("docs/DATA_SOURCES.md")
    assert "Withdrawing an acknowledgement takes effect for stored data too" in ds
    arch = _flat("docs/ARCHITECTURE.md")
    assert "`events.service.visible_view`" in arch


def test_setup_says_a_bond_row_without_a_multiplier_is_read_per_100_with_a_warning():
    csv = (
        "symbol,asset_class,quantity,price,cost_basis_price,currency\n"
        "T 4 2030,bond,10000,99.50,98.75,USD\n"
    )
    snapshot, warnings = parse_positions_csv(csv, as_of=date(2026, 12, 11))
    (bond,) = snapshot.positions
    assert bond.market_value == pytest.approx(9950.0)
    assert any("T 4 2030" in w for w in warnings)
    positions = " ".join(_section(_doc("docs/SETUP.md"), "### 3.1 Positions file").split())
    assert "default 100 for options, `0.01` for bonds" in positions
    assert "A bond row without a `multiplier` is read the same way (0.01) and the import warns" in (
        positions
    )
    assert "defaults to 1" not in positions


def test_methodology_account_type_rule_matches_the_facts():
    from portfolio_reviewer.models import AccountTraits
    from portfolio_reviewer.review.facts import account_profile

    snapshot, _ = parse_positions_csv(
        "symbol,asset_class,quantity,price,cost_basis_price,currency\nGOOG,stock,1,100,90,USD\n",
        as_of=date(2026, 12, 11),
    )
    config = cfg.Config()
    config.account.capability = "cash"
    config.account.is_ira = "yes"
    # CSV data says nothing, so the settings fill it in.
    profile = account_profile(snapshot, config)
    assert (profile.capability, profile.is_ira) == ("cash", True)
    # A value the broker reports always wins.
    reported = snapshot.model_copy(
        update={"account": AccountTraits(capability="margin", is_ira=False)}
    )
    profile = account_profile(reported, config)
    assert (profile.capability, profile.is_ira) == ("margin", False)
    # The us_ira tax profile counts as an IRA whatever the others say.
    config.tax.profile = "us_ira"
    assert account_profile(reported, config).is_ira is True
    methodology = " ".join(_section(_doc("docs/METHODOLOGY.md"), "## 8.").split())
    assert "a value the broker reports always wins" in methodology
    assert '`tax.profile = "us_ira"` also makes the account count as an IRA' in methodology


def test_docs_say_the_scheduler_waits_for_setup_and_retries_hourly():
    from datetime import timedelta
    from types import SimpleNamespace

    from portfolio_reviewer import jobs

    assert jobs.SCHEDULE_RETRY == timedelta(hours=1)

    class NotSetUp:
        def status(self):
            return SimpleNamespace(broker_ready=False, last_snapshot=None)

    assert jobs.ready_to_review(NotSetUp()) is False
    arch = " ".join(_section(_doc("docs/ARCHITECTURE.md"), "## Engine and jobs").split())
    assert "starts nothing until setup is complete" in arch
    assert "retried at most once an hour" in arch and "without a traceback" in arch
    schedule = " ".join(_section(_doc("docs/SETUP.md"), "## 6. Running on a schedule").split())
    assert "the scheduler starts nothing" in schedule and "at most once an hour" in schedule
    assert "starts nothing" in _flat("README.md") and "最多每小时重试一次" in _flat(
        "README.zh-CN.md"
    )


def test_setup_says_imports_adopt_the_file_as_broker_and_bad_config_exits_1(tmp_path):
    from typer.testing import CliRunner

    runner = CliRunner()
    home = tmp_path / "home"
    positions = tmp_path / "positions.csv"
    positions.write_text(
        "symbol,asset_class,quantity,price,cost_basis_price,currency\nGOOG,stock,1,100,90,USD\n",
        "utf-8",
    )
    result = runner.invoke(
        app, ["--home", str(home), "import-csv", str(positions), "--as-of", "2026-12-11"]
    )
    assert result.exit_code == 0, result.output
    adopted = cfg.Config.load(home, apply_env=False)
    assert adopted.broker.kind == "csv"
    assert adopted.broker.csv.positions_path == str(positions.resolve())
    csv_section = " ".join(_section(_doc("docs/SETUP.md"), "## 3. CSV files").split())
    assert 'sets `broker.kind = "csv"`' in csv_section
    assert "already set up is left as it is" in csv_section
    flex_section = " ".join(_section(_doc("docs/SETUP.md"), "## 2. Importing").split())
    assert 'sets `broker.kind = "ibkr_flex_file"`' in flex_section

    (home / "config.toml").write_text("[general]\nlanguage = 'xx'\n", "utf-8")
    broken = runner.invoke(app, ["--home", str(home), "status"])
    assert broken.exit_code == 1
    assert "Traceback" not in broken.output
    assert "exit status 1" in " ".join(_section(_doc("docs/SETUP.md"), "## 4.").split())


def test_readmes_use_the_web_labels_for_superseded_alerts_check_again_and_account_type():
    import json

    def label(area: str, lang: str, dotted: str) -> str:
        path = ROOT / "src/portfolio_reviewer/web/locales" / f"{area}.{lang}.json"
        node = json.loads(path.read_text("utf-8"))
        for part in dotted.split("."):
            node = node[part]
        assert isinstance(node, str)
        return node

    en, zh = _flat("README.md"), _flat("README.zh-CN.md")
    assert f'"{label("common", "en", "common.finding_status.superseded")}"' in en
    assert f"“{label('common', 'zh', 'common.finding_status.superseded')}”" in zh
    assert f"**{label('shell', 'en', 'shell.setup.llm.check_again')}**" in en
    assert f"“{label('shell', 'zh', 'shell.setup.llm.check_again')}”" in zh
    assert f"Settings > {label('shell', 'en', 'shell.setup.account.title')}" in en
    assert f"设置 > {label('shell', 'zh', 'shell.setup.account.title')}" in zh


def test_docs_say_reviews_use_fx_rates_for_foreign_currency_returns():
    import inspect

    from portfolio_reviewer.review import facts

    assert "load_fx_rates(" in inspect.getsource(facts.load_prices)
    assert "fx_rates=inputs.fx_rates" in inspect.getsource(facts)
    for name in ("README.md", "README.zh-CN.md", "docs/DATA_SOURCES.md"):
        body = _flat(name)
        for stale in (
            "no effect on reviews today",
            "do not call it",
            "目前复盘使用券商对账单中的汇率",
        ):
            assert stale not in body, f"{name}: {stale}"
    assert "base-currency returns" in _flat("docs/DATA_SOURCES.md")
    risk = " ".join(_section(_doc("docs/METHODOLOGY.md"), "## 3.").split())
    assert "turned into base-currency returns with daily FX reference rates" in risk


def test_contributing_says_default_tests_block_yfinance():
    from portfolio_reviewer.marketdata.yahoo import YahooClient

    assert YahooClient is not None
    conftest = (ROOT / "tests" / "conftest.py").read_text("utf-8")
    assert "def block_yfinance(" in conftest and "autouse=True" in conftest
    assert 'sys.modules["yfinance"]' in conftest
    body = _flat("CONTRIBUTING.md")
    assert "`tests/conftest.py` replaces it for every test not marked `live`" in body
    assert "`tests/conftest.py` blocks its network entry points" in _flat("docs/ARCHITECTURE.md")


def test_methodology_corporate_row_lists_every_corporate_check():
    from portfolio_reviewer.analytics.housekeeping import registered_checks

    corporate = {s.check_id for s in registered_checks() if s.check_id.startswith("corporate.")}
    assert corporate == {
        "corporate.listing",
        "corporate.pending",
        "corporate.special_dividend",
        "corporate.split",
    }
    row = next(
        line
        for line in _doc("docs/METHODOLOGY.md").splitlines()
        if line.startswith("| Corporate actions |")
    )
    for words in ("pending action", "no longer listed or halted", "splits", "special dividend"):
        assert words in row, words


def test_methodology_lists_the_checks_that_depend_on_the_account_type():
    import inspect

    from portfolio_reviewer.analytics.housekeeping import options, registered_checks

    specs = {s.check_id: s for s in registered_checks()}
    listed = {
        "cash.unsettled_trading",
        "cash.negative_no_borrow",
        "cash.margin_loan",
        "options.post_expiry_margin",
        "options.moneyness",
        "margin.sma",
        "margin.day_trades",
        "dividends.payment_in_lieu",
    }

    def reads_account_type(source: str) -> bool:
        return "account_kind(" in source or "is_ira(" in source

    readers = {i for i, s in specs.items() if reads_account_type(inspect.getsource(s.func))}
    # Two options checks read it through a helper.
    assert reads_account_type(inspect.getsource(options._available_funds))
    assert reads_account_type(inspect.getsource(options._simulate_post_expiry))
    assert readers | {"options.post_expiry_margin", "options.moneyness"} == listed
    unknown = {i for i, s in specs.items() if "account_type_unknown(" in inspect.getsource(s.func)}
    assert unknown == {"cash.unsettled_trading", "cash.negative_no_borrow"}

    section = " ".join(_section(_doc("docs/METHODOLOGY.md"), "## 8.").split())
    account = section[section.index("**Account type.**") :].lower()
    for check_id in listed:
        name = specs[check_id].description["en"].lower()
        assert name in account, check_id
    first = account[account.index("these checks depend on the account type") :].split(";")[0]
    for check_id in unknown:
        assert specs[check_id].description["en"].lower() in first
    assert '"not evaluated" while cash or margin is unknown' in account


def test_methodology_describes_the_related_positions_table():
    import json

    from portfolio_reviewer.analytics.risk import RiskParams

    assert RiskParams().related_correlation == 0.50
    template = (ROOT / "src/portfolio_reviewer/web/templates/portfolio/risk.html").read_text(
        "utf-8"
    )
    assert 't("portfolio.risk.related_groups"' in template
    locale = json.loads(
        (ROOT / "src/portfolio_reviewer/web/locales/portfolio.en.json").read_text("utf-8")
    )
    title = locale["portfolio"]["risk"]["related_groups"].split(" (")[0]
    risk = " ".join(_section(_doc("docs/METHODOLOGY.md"), "## 3.").split())
    assert "a correlation of 0.50" in risk
    assert f'"{title}"' in risk


def test_architecture_says_pages_compute_no_analytics():
    web = " ".join(_section(_doc("docs/ARCHITECTURE.md"), "## Web").split())
    assert "compute no analytics" in web
    assert "never compute numbers" not in web


def test_every_area_stylesheet_is_loaded_and_documented():
    from portfolio_reviewer.web import routes

    base = (ROOT / "src/portfolio_reviewer/web/templates/base.html").read_text("utf-8")
    loop = re.search(r"\{% for area in \(([^)]*)\) %\}", base)
    assert loop is not None
    loaded = set(re.findall(r'"([a-z_]+)"', loop.group(1)))
    static = ROOT / "src/portfolio_reviewer/web/static"
    sheets = {p.stem for p in static.glob("*.css")} - {"app"}
    assert loaded == sheets
    modules = {Path(r.routes[0].endpoint.__code__.co_filename).stem for r in routes.ROUTERS}
    assert sheets == modules
    assert "``web/static/<name>.css``" in (routes.__doc__ or "")
    assert "`web/static/<area>.css`" in _flat("docs/ARCHITECTURE.md")


def test_setup_uses_the_web_labels_and_names_the_config_only_settings():
    import json

    from portfolio_reviewer.web.routes import shell

    def label(dotted: str) -> str:
        node = json.loads(
            (ROOT / "src/portfolio_reviewer/web/locales/shell.en.json").read_text("utf-8")
        )
        for part in dotted.split("."):
            node = node[part]
        return node

    body = _flat("docs/SETUP.md")
    expiry = label("shell.settings.field.broker.ibkr_flex.token_expires").split(" (")[0]
    assert f'"{expiry}" field' in body
    assert f"**{label('shell.setup.ibkr.clear_block')}**" in body

    config_only = {
        "broker.ibkr_flex.file_path",
        "broker.csv.positions_path",
        "broker.csv.trades_path",
    }
    writable = {spec.path for name in shell.SECTIONS for spec in shell.writable_fields(name)}
    assert not writable & config_only
    assert not any(path.endswith(".command") for path in writable)
    listed = " ".join(_section(_doc("docs/SETUP.md"), "## 4. The settings folder").split())
    listed = listed[listed.index("can be changed in `config.toml` only") :]
    assert "`[llm.backends.<name>]` `command`" in listed
    for path in config_only:
        assert f"`{path}`" in listed, path
