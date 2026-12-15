"""The ``pfr`` command line, with the engine built from the synthetic world of
``test_engine`` (no network, no model)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
import typer
from test_engine import AS_OF, FakeAdapter, make_engine, offline_http, write_config
from typer.testing import CliRunner

from portfolio_reviewer import cli
from portfolio_reviewer.brokers import make_adapter
from portfolio_reviewer.config import Config
from portfolio_reviewer.store.db import RunKind, RunStatus, Store

FIXTURES = Path(__file__).parent / "fixtures"
runner = CliRunner()


@pytest.fixture
def home(tmp_path, monkeypatch):
    for env in ("PFR_IBKR_FLEX_TOKEN", "PFR_IBKR_FLEX_QUERY_ID", "ANTHROPIC_API_KEY", "PFR_HOME"):
        monkeypatch.delenv(env, raising=False)
    folder = tmp_path / "pfr-home"
    monkeypatch.setattr(cli, "ENGINE_FACTORY", lambda h: make_engine(h, llm=None))
    return folder


def invoke(home: Path, *args: str):
    return runner.invoke(cli.app, ["--home", str(home), *args])


@pytest.fixture
def accept_placeholder_email(monkeypatch):
    """Let a documentation address stand in for a real contact email, so the
    tests store one without naming anybody's address."""
    monkeypatch.setattr(cli, "is_placeholder_email", lambda address: False)


def test_init_creates_config_and_prints_next_steps_in_chinese(home, accept_placeholder_email):
    result = invoke(home, "init", "--language", "zh", "--contact-email", "admin@example.com")
    assert result.exit_code == 0, result.output
    config = Config.load(home)
    assert config.general.language == "zh"
    assert config.general.contact_email == "admin@example.com"
    assert config.marketdata.yahoo_consent is False  # never accepted without the flag
    assert (home / "config.toml").stat().st_mode & 0o077 == 0
    assert "已创建" in result.output and "接下来" in result.output
    assert "1. 在设置页面选择券商" in result.output
    again = invoke(home, "init")
    assert again.exit_code == 0 and "已存在" in again.output


def test_init_accept_yahoo_terms(home):
    result = invoke(home, "init", "--accept-yahoo-terms")
    assert result.exit_code == 0, result.output
    assert Config.load(home).marketdata.yahoo_consent is True
    assert "Yahoo Finance has no official API" in result.output
    assert "forbid automated collection without permission" in result.output
    assert "presents itself to Yahoo as a Chrome browser" in result.output
    assert "at your own risk" in result.output and "personal use only" in result.output
    bad = invoke(home, "init", "--language", "fr")
    assert bad.exit_code != 0
    invoke(home, "init", "--language", "zh")
    chinese = invoke(home, "init", "--accept-yahoo-terms")
    assert "禁止未经许可的自动采集" in chinese.output and "风险由你自行承担" in chinese.output
    assert "Chrome 浏览器" in chinese.output


def test_accept_yahoo_terms_help_states_the_terms():
    option = next(p for p in _help("init").params if p.name == "accept_yahoo_terms")
    assert "no official API" in option.help
    assert "forbid automated collection without permission" in option.help
    assert "presents itself to Yahoo as a Chrome browser" in option.help
    assert "at your own risk" in option.help and "personal use only" in option.help
    assert "restrict" not in option.help


def test_status_and_sync(home):
    home.mkdir()
    write_config(home)
    result = invoke(home, "status")
    assert result.exit_code == 0, result.output
    assert "Broker: CSV files (ready)" in result.output
    assert "Last snapshot: none" in result.output
    assert "Last review: none\n" in result.output and "(-)" not in result.output
    invoke(home, "init", "--language", "zh")
    chinese = invoke(home, "status")
    assert "最近复盘：无\n" in chinese.output and "（-）" not in chinese.output
    invoke(home, "init", "--language", "en")
    sync = invoke(home, "sync")
    assert sync.exit_code == 0, sync.output
    assert f"Synced: 4 positions as of {AS_OF.isoformat()}, 1 new trades." in sync.output
    status = invoke(home, "status")
    assert f"Last snapshot: {AS_OF.isoformat()}" in status.output
    # The CSV file has no margin data, and the status says so.
    assert "no margin figures" in status.output and "not evaluated" in status.output


def test_sync_failure_exits_with_error(home, monkeypatch):
    home.mkdir()
    write_config(home)
    monkeypatch.setattr(
        cli,
        "ENGINE_FACTORY",
        lambda h: make_engine(h, adapter=FakeAdapter(error="Token expired."), llm=None),
    )
    result = invoke(home, "sync")
    assert result.exit_code == 1
    assert "Sync failed: Token expired." in result.output


def test_review_no_llm_prints_report_and_stores_run(home):
    home.mkdir()
    write_config(home)
    result = invoke(home, "review", "--weekly", "--no-llm")
    assert result.exit_code == 0, result.output
    assert "[ok] analytics" in result.output and "[--] agents" in result.output
    store = Store(Config.db_path_in(home))
    run = store.runs()[0]
    assert run.kind is RunKind.WEEKLY
    assert f"Review {run.id} finished" in result.output
    report = store.report(run.id)
    assert report["headline"] in result.output
    assert " off " in report["summary"] and "backend" not in report["summary"]
    both = invoke(home, "review", "--daily", "--weekly")
    assert both.exit_code != 0


def test_review_failure_exits_with_error(home, monkeypatch):
    home.mkdir()
    write_config(home)
    monkeypatch.setattr(
        cli,
        "ENGINE_FACTORY",
        lambda h: make_engine(h, adapter=FakeAdapter(error="No broker is set up."), llm=None),
    )
    result = invoke(home, "review")
    assert result.exit_code == 1
    assert "No broker is set up." in result.output
    run = Store(Config.db_path_in(home)).runs()[0]
    assert run.kind is RunKind.MANUAL and run.status is RunStatus.FAILED


def test_score_with_nothing_due(home):
    home.mkdir()
    write_config(home)
    result = invoke(home, "score")
    assert result.exit_code == 0, result.output
    assert "Scoring finished: 0 scored (0 hits, 0 misses, 0 inconclusive)" in result.output


def test_serve_listens_on_loopback_only(home, monkeypatch):
    # The web app answers only requests addressed to a loopback name, so any
    # other address would serve nothing but errors; the command refuses it.
    calls: list[dict] = []
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: calls.append(kw))
    refused = invoke(home, "serve", "--host", "0.0.0.0")
    assert refused.exit_code == 2 and calls == []
    assert "Refusing to listen on 0.0.0.0" in refused.output
    assert "localhost" in refused.output
    flag = invoke(home, "serve", "--host", "0.0.0.0", "--allow-remote")
    assert flag.exit_code != 0 and calls == []  # there is no such option
    local = invoke(home, "serve", "--port", "9000")
    assert local.exit_code == 0, local.output
    assert calls == [{"host": "127.0.0.1", "port": 9000, "log_level": "info"}]
    other = invoke(home, "serve", "--host", "localhost")
    assert other.exit_code == 0 and calls[-1]["host"] == "localhost"


def test_is_loopback():
    assert cli.is_loopback("127.0.0.1") and cli.is_loopback("::1")
    assert cli.is_loopback("localhost") and cli.is_loopback("127.0.0.2")
    assert not cli.is_loopback("0.0.0.0") and not cli.is_loopback("192.168.1.5")
    assert not cli.is_loopback("example.com")


def test_import_csv(home):
    result = invoke(
        home,
        "import-csv",
        str(FIXTURES / "csv" / "positions.csv"),
        "--trades",
        str(FIXTURES / "csv" / "trades.csv"),
        "--as-of",
        "2026-12-11",
    )
    assert result.exit_code == 0, result.output
    store = Store(Config.db_path_in(home))
    snap = store.latest_snapshot()
    assert snap is not None and snap.as_of == date(2026, 12, 11) and snap.account_id == "CSV"
    trades = store.trades("CSV")
    assert f"Imported {len(snap.positions)} positions as of 2026-12-11" in result.output
    assert f"and {len(trades)} trades." in result.output
    missing = invoke(home, "import-csv", str(home / "nope.csv"))
    assert missing.exit_code == 1 and "Cannot read" in missing.output
    bad = home / "bad.csv"
    bad.write_text("symbol,asset_class\nGOOG,stock\n", "utf-8")
    failed = invoke(home, "import-csv", str(bad))
    assert failed.exit_code == 1 and "Import failed" in failed.output


def test_import_flex_xml(home):
    result = invoke(home, "import-flex-xml", str(FIXTURES / "ibkr_flex" / "activity_basic.xml"))
    assert result.exit_code == 0, result.output
    snap = Store(Config.db_path_in(home)).latest_snapshot()
    assert snap is not None and snap.source == "ibkr_flex_file"
    assert f"Imported {len(snap.positions)} positions" in result.output
    junk = home / "junk.xml"
    junk.write_text("<html></html>", "utf-8")
    failed = invoke(home, "import-flex-xml", str(junk))
    assert failed.exit_code == 1 and "Import failed" in failed.output


# -- final-round requests --------------------------------------------------------


SECRET = "SYNTHETICTOKEN123456"


def broken_config(home: Path, body: str) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    path = home / "config.toml"
    path.write_text(body, "utf-8")
    return path


@pytest.mark.parametrize(
    "body",
    [
        # not TOML at all
        f'[broker.ibkr_flex]\ntoken = "{SECRET}"\nquery_id = \n',
        # TOML, but not a valid config
        f'[general]\nlanguage = "fr"\n[broker.ibkr_flex]\ntoken = "{SECRET}"\n'
        '[broker]\nkind = "schwab"\n',
    ],
)
def test_broken_config_ends_every_command_with_a_short_message(home, monkeypatch, body):
    path = broken_config(home, body)
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: pytest.fail("must not serve"))
    commands = [
        ["status"],
        ["sync"],
        ["review", "--no-llm"],
        ["score"],
        ["init"],
        ["init", "--language", "zh"],
        ["import-csv", str(FIXTURES / "csv" / "positions.csv")],
        ["import-flex-xml", str(FIXTURES / "ibkr_flex" / "activity_basic.xml")],
        ["serve"],
    ]
    for args in commands:
        result = invoke(home, *args)
        assert result.exit_code == 1, (args, result.output)
        assert isinstance(result.exception, SystemExit), (args, result.exception)
        assert str(path) in result.output, args
        assert "Traceback" not in result.output and SECRET not in result.output, args
        assert len(result.output.strip().splitlines()) == 1, (args, result.output)
    assert path.read_text("utf-8") == body  # never written over


def test_contact_email_is_checked_like_the_web_forms(home, accept_placeholder_email):
    bad = invoke(home, "init", "--language", "zh", "--contact-email", "not an address")
    assert bad.exit_code == 2
    assert "不是有效的电子邮件地址" in bad.output and "--contact-email" in bad.output
    assert not Config.path_in(home).exists()  # nothing saved
    invoke(home, "init", "--contact-email", "admin@example.com")
    again = invoke(home, "init", "--contact-email", "admin@")
    assert again.exit_code == 2 and "Not an email address: admin@" in again.output
    assert Config.load(home).general.contact_email == "admin@example.com"


@pytest.mark.parametrize(
    "address",
    [
        "you@example.com",
        "admin@EXAMPLE.ORG",
        "a@example.net",
        "a@mail.example.com",
        "a@portfolio.test",
        "a@nowhere.invalid",
        "a@site.example",
        "a@host.localhost",
        "a@example.com.",
    ],
)
def test_init_refuses_a_placeholder_contact_email(home, address):
    result = invoke(home, "init", "--contact-email", address)
    assert result.exit_code == 2
    assert f"{address} is a placeholder" in result.output
    assert "sent to sec.gov and bls.gov and must be real" in result.output
    assert not Config.path_in(home).exists()  # nothing saved
    invoke(home, "init", "--language", "zh")
    chinese = invoke(home, "init", "--contact-email", address)
    assert chinese.exit_code == 2 and "是示例地址" in chinese.output
    assert Config.load(home).general.contact_email == ""


def test_placeholder_email_domains():
    for address in ("a@example.com", "a@sub.example.org", "a@x.test", "a@x.invalid"):
        assert cli.is_placeholder_email(address), address
    # Only the reserved names themselves and their subdomains, not names that
    # merely end in the same letters.
    for address in ("a@notexample", "a@contest", "a@invalidate", "a@mylocalhost"):
        assert not cli.is_placeholder_email(address), address


def test_home_works_before_and_after_the_command(tmp_path, monkeypatch):
    for env in ("PFR_IBKR_FLEX_TOKEN", "PFR_IBKR_FLEX_QUERY_ID", "ANTHROPIC_API_KEY", "PFR_HOME"):
        monkeypatch.delenv(env, raising=False)
    seen: list[Path] = []

    def factory(h: Path):
        seen.append(h)
        return make_engine(h, llm=None)

    monkeypatch.setattr(cli, "ENGINE_FACTORY", factory)
    before, after, both = tmp_path / "before", tmp_path / "after", tmp_path / "both"
    assert runner.invoke(cli.app, ["--home", str(before), "init"]).exit_code == 0
    assert Config.path_in(before).exists()
    result = runner.invoke(cli.app, ["init", "--home", str(after), "--language", "zh"])
    assert result.exit_code == 0, result.output
    assert Config.load(after).general.language == "zh"
    # Given in both places, the one after the command is used.
    result = runner.invoke(cli.app, ["--home", str(before), "init", "--home", str(both)])
    assert result.exit_code == 0, result.output
    assert Config.path_in(both).exists() and seen[-1] == both.resolve()
    # Every command takes it after its name. The imports open the store
    # themselves; the first one also makes the CSV file the broker.
    positions = str(FIXTURES / "csv" / "positions.csv")
    flex = str(FIXTURES / "ibkr_flex" / "activity_basic.xml")
    for args in (["import-csv", positions], ["import-flex-xml", flex]):
        result = runner.invoke(cli.app, [*args, "--home", str(after)])
        assert result.exit_code == 0, (args, result.output)
        assert "已导入" in result.output, (args, result.output)
    assert len(Store(Config.db_path_in(after)).account_ids()) == 2
    for args in (["status"], ["sync"], ["review", "--no-llm"], ["score"]):
        seen.clear()
        result = runner.invoke(cli.app, [*args, "--home", str(after)])
        assert result.exit_code == 0, (args, result.output)
        assert seen and set(seen) == {after.resolve()}, (args, seen)
    apps: list[Path | None] = []
    monkeypatch.setattr("portfolio_reviewer.web.app.create_app", lambda h: apps.append(h))
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: None)
    served = runner.invoke(cli.app, ["serve", "--home", str(after)])
    assert served.exit_code == 0, served.output
    assert apps == [after.resolve()]
    # A later run without --home uses the default folder again.
    monkeypatch.setenv("PFR_HOME", str(tmp_path / "env-home"))
    runner.invoke(cli.app, ["status"])
    assert seen[-1] == (tmp_path / "env-home").resolve()


def test_help_shows_flags_without_a_value_type():
    for args in (["--help"], ["review", "--help"], ["init", "--help"], ["serve", "--help"]):
        result = runner.invoke(cli.app, args)
        assert result.exit_code == 0, result.output
        assert "<bool>" not in result.output, (args, result.output)
        assert "--help" in result.output
    review = runner.invoke(cli.app, ["review", "--help"]).output
    assert any(
        line.split() == ["--no-llm", *"Do not call any model; rule findings only.".split()]
        for line in review.splitlines()
    ), review
    # The command list shows whole sentences, never a cut-off one.
    listing = runner.invoke(cli.app, ["--help"]).output.split("Commands:")[1]
    assert "..." not in listing, listing


def _help(command: str) -> typer.core.TyperCommand:
    return typer.main.get_command(cli.app).commands[command]  # type: ignore[attr-defined]


def test_contact_email_help_names_both_recipients():
    option = next(p for p in _help("init").params if p.name == "contact_email")
    assert "sec.gov and bls.gov" in option.help
    assert "BLS release dates are skipped" in option.help
    assert "SEC EDGAR" not in option.help


def test_serve_help_is_one_sentence():
    text = _help("serve").help
    assert "\n" not in text and "  " not in text
    assert text.endswith(".") and text.count(". ") == 0
    assert "loopback" in text


def test_review_prints_localized_stage_names_and_messages_in_chinese(home):
    home.mkdir()
    config = write_config(home)
    config.general.language = "zh"
    config.save(home)
    result = invoke(home, "review", "--weekly", "--no-llm")
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    for start in ("[ok] 读取券商数据：", "[ok] 分析计算：", "[ok] 规则检查：", "[--] agent："):
        assert any(line.startswith(start) for line in lines), (start, result.output)
    for stage_id in ("sync", "analytics", "rules", "save"):
        assert f"] {stage_id}" not in result.output
    # Every finished stage line carries the message the stage finished with.
    stage_lines = [line for line in lines if line.startswith("[")]
    assert stage_lines and all("：" in line for line in stage_lines), stage_lines
    status = invoke(home, "status")
    assert "券商：CSV 文件（已就绪）" in status.output


def test_review_problems_name_the_stage_in_the_run_language(home, monkeypatch):
    home.mkdir()
    write_config(home)
    english = invoke(home, "review", "--no-llm")
    assert "[ok] broker sync: " in english.output and "[ok] rule checks: " in english.output
    config = Config.load(home, apply_env=False)
    config.general.language = "zh"
    config.save(home)
    monkeypatch.setattr(cli, "_stage_label", lambda name, lang: f"<{name}:{lang}>")
    store = Store(Config.db_path_in(home))
    run = store.runs()[0]
    run.stage_errors = {"events": "x"}
    store.save_run(run)
    monkeypatch.setattr(
        cli, "ENGINE_FACTORY", lambda h: _FixedRunEngine(make_engine(h, llm=None), run.id)
    )
    result = invoke(home, "review", "--no-llm")
    assert "  <events:zh>：x" in result.output, result.output


class _FixedRunEngine:
    """An engine whose job returns an existing run, to print its problems."""

    def __init__(self, engine, run_id: str):
        self._engine, self._run_id = engine, run_id

    def __getattr__(self, name):
        return getattr(self._engine, name)

    def run_job(self, kind, progress, *, use_llm=True):
        return self._run_id


def test_stage_label():
    assert cli._stage_label("sync", "en") == "broker sync"
    assert cli._stage_label("rules", "zh") == "规则检查"
    assert cli._stage_label("agent:critic", "zh") == "复核 agent"
    assert cli._stage_label("agent:editor", "en") == "editor agent"
    assert cli._stage_label("something_new", "zh") == "something_new"
    assert cli._broker_kind_label("ibkr_flex_file", "zh") == "Flex XML 文件"
    assert cli._broker_kind_label("none", "en") == "Not connected"


def test_home_folder_is_used_as_an_absolute_path(tmp_path, monkeypatch):
    for env in ("PFR_IBKR_FLEX_TOKEN", "PFR_IBKR_FLEX_QUERY_ID", "ANTHROPIC_API_KEY", "PFR_HOME"):
        monkeypatch.delenv(env, raising=False)
    seen: list[Path] = []

    def factory(h: Path):
        seen.append(h)
        return make_engine(h, llm=None)

    monkeypatch.setattr(cli, "ENGINE_FACTORY", factory)
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(cli.app, ["--home", "rel-home", "init"])
    assert result.exit_code == 0, result.output
    absolute = (tmp_path / "rel-home").resolve()
    assert f"Created {absolute / 'config.toml'}" in result.output
    assert seen == [absolute]
    apps: list[Path | None] = []
    monkeypatch.setattr("portfolio_reviewer.web.app.create_app", lambda h: apps.append(h))
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: None)
    served = runner.invoke(cli.app, ["--home", "rel-home", "serve"])
    assert served.exit_code == 0, served.output
    assert apps == [absolute]
    # PFR_HOME given as a relative path is made absolute as well.
    monkeypatch.setenv("PFR_HOME", "env-home")
    runner.invoke(cli.app, ["status"])
    assert seen[-1] == (tmp_path / "env-home").resolve()


def _real_adapter_engine(h: Path):
    return make_engine(h, adapter=lambda c: make_adapter(c, offline_http(), home=h), llm=None)


def test_import_csv_sets_up_the_csv_broker_so_the_next_review_syncs(home, monkeypatch):
    monkeypatch.setattr(cli, "ENGINE_FACTORY", _real_adapter_engine)
    positions = FIXTURES / "csv" / "positions.csv"
    trades = FIXTURES / "csv" / "trades.csv"
    result = invoke(home, "import-csv", str(positions), "--trades", str(trades))
    assert result.exit_code == 0, result.output
    broker = Config.load(home).broker
    assert broker.kind == "csv"
    assert broker.csv.positions_path == str(positions.resolve())
    assert broker.csv.trades_path == str(trades.resolve())
    assert broker.csv.account_id == ""  # the default label "CSV"
    assert "the broker is now CSV files" in result.output
    review = invoke(home, "review", "--no-llm")
    assert review.exit_code == 0, review.output
    assert "[ok] broker sync" in review.output
    run = Store(Config.db_path_in(home)).runs()[0]
    assert "sync" not in run.stage_errors


def test_import_keeps_a_broker_that_is_already_set_up(home):
    home.mkdir()
    before = write_config(home)
    result = invoke(home, "import-csv", str(FIXTURES / "csv" / "positions.csv"))
    assert result.exit_code == 0, result.output
    after = Config.load(home, apply_env=False)
    assert after.broker == before.broker
    assert "the broker is now" not in result.output


def test_import_csv_never_writes_environment_secrets_into_the_config(home, monkeypatch):
    monkeypatch.setenv("PFR_IBKR_FLEX_TOKEN", SECRET)
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    result = invoke(
        home, "import-csv", str(FIXTURES / "csv" / "positions.csv"), "--account", "Mine"
    )
    assert result.exit_code == 0, result.output
    text = Config.path_in(home).read_text("utf-8")
    assert SECRET not in text
    assert Config.load(home, apply_env=False).broker.csv.account_id == "Mine"


def test_import_flex_xml_sets_up_the_flex_file_broker(home):
    file = FIXTURES / "ibkr_flex" / "activity_basic.xml"
    result = invoke(home, "import-flex-xml", str(file))
    assert result.exit_code == 0, result.output
    broker = Config.load(home).broker
    assert broker.kind == "ibkr_flex_file"
    assert broker.ibkr_flex.file_path == str(file.resolve())
    assert "the broker is now Flex XML file" in result.output
