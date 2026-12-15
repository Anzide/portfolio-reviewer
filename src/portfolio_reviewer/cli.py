"""The ``pfr`` command line.

Every command works on one data folder: ``--home`` (or ``PFR_HOME``, default
``~/.portfolio-reviewer``), used as an absolute path. ``--home`` may come before
the command or after it; given in both places, the one after the command is
used. Output is written in the configured language. A ``config.toml`` that
cannot be read ends any command with a short message (the file, the field
paths, never the values) and exit code 1.

    pfr init                      create the folder and config.toml, print next steps
    pfr status                    what is set up and what is missing
    pfr sync                      read the broker once and store the statement
    pfr review [--daily|--weekly] [--no-llm]
    pfr score                     score findings whose horizon has passed
    pfr serve [--host 127.0.0.1] [--port 8321]   (loopback addresses only)
    pfr import-csv POSITIONS [--trades TRADES] [--as-of DATE] [--account LABEL]
    pfr import-flex-xml FILE [--account ID]

When no broker is set up yet, the two imports also set the broker to the file
they read, so the next review reads it again instead of failing its sync stage.

Nothing here can place, change or cancel an order.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Annotated, Any

import typer
from typer.core import TyperGroup

from .config import (
    EMAIL_RE,
    ENV_HOME,
    Config,
    ConfigError,
    default_home,
    is_placeholder_email,
)
from .i18n import Text, agent_label, tr
from .jobs import JobKind, StageStatus

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8321

MESSAGES: dict[str, Text] = {
    "init.created": {"en": "Created {path}", "zh": "已创建 {path}"},
    "init.exists": {
        "en": "{path} already exists; it was left unchanged.",
        "zh": "{path} 已存在，未作改动。",
    },
    "init.updated": {"en": "Updated {path}", "zh": "已更新 {path}"},
    "init.yahoo_notice": {
        "en": "You acknowledged that Yahoo Finance has no official API, that its terms forbid "
        "automated collection without permission and that yfinance presents itself to Yahoo "
        "as a Chrome browser; the app uses it at your own risk, for personal use only.",
        "zh": "你已确认 Yahoo Finance 没有官方 API，其条款禁止未经许可的自动采集，"
        "且 yfinance 会以 Chrome 浏览器的身份访问 Yahoo；使用风险由你自行承担，仅限个人使用。",
    },
    "init.bad_email": {
        "en": "Not an email address: {value}",
        "zh": "不是有效的电子邮件地址：{value}",
    },
    "init.placeholder_email": {
        "en": "{value} is a placeholder; the address is sent to sec.gov and bls.gov and must "
        "be real.",
        "zh": "{value} 是示例地址；该地址会发给 sec.gov 和 bls.gov，必须真实有效。",
    },
    "init.next": {"en": "Next steps:", "zh": "接下来："},
    "init.serve": {
        "en": "Or run `pfr serve` and finish the setup in the browser.",
        "zh": "也可以运行 `pfr serve`，在浏览器中完成设置。",
    },
    "status.broker": {"en": "Broker: {kind} ({state})", "zh": "券商：{kind}（{state}）"},
    "status.ready": {"en": "ready", "zh": "已就绪"},
    "status.not_ready": {"en": "not ready", "zh": "未就绪"},
    "status.snapshot": {"en": "Last snapshot: {date}", "zh": "最近快照：{date}"},
    "status.run": {"en": "Last review: {when} ({id})", "zh": "最近复盘：{when}（{id}）"},
    "status.no_run": {"en": "Last review: none", "zh": "最近复盘：无"},
    "status.none": {"en": "none", "zh": "无"},
    "status.llm": {"en": "Usable LLM backends: {names}", "zh": "可用的模型后端：{names}"},
    "status.notes": {"en": "Good to know:", "zh": "说明："},
    "status.todo": {"en": "Still to do:", "zh": "待完成："},
    "status.done": {"en": "Setup is complete.", "zh": "设置已完成。"},
    "sync.ok": {
        "en": "Synced: {positions} positions as of {date}, {trades} new trades.",
        "zh": "同步完成：{date} 的 {positions} 个持仓，新增 {trades} 笔交易。",
    },
    "sync.warning": {"en": "Warning: {text}", "zh": "警告：{text}"},
    "sync.failed": {"en": "Sync failed: {error}", "zh": "同步失败：{error}"},
    "job.failed": {"en": "Failed: {error}", "zh": "失败：{error}"},
    "review.done": {"en": "Review {id} finished: {status}.", "zh": "复盘 {id} 已完成：{status}。"},
    "review.stage_errors": {"en": "Problems:", "zh": "问题："},
    "score.done": {
        "en": "Scoring finished: {scored} scored ({hits} hits, {misses} misses, "
        "{inconclusive} inconclusive), {waiting} waiting for data, {manual} left for you.",
        "zh": "评分完成：已评分 {scored} 条（应验 {hits}，未应验 {misses}，"
        "无法判定 {inconclusive}），"
        "等待数据 {waiting} 条，需要你判断 {manual} 条。",
    },
    "serve.remote_refused": {
        "en": "Refusing to listen on {host}: the app shows your portfolio and has no login, "
        "and it answers only requests addressed to localhost, 127.0.0.1 or ::1. Use a "
        "loopback address.",
        "zh": "拒绝在 {host} 上监听：本应用会显示你的持仓且没有登录保护，"
        "并且只响应发往 localhost、127.0.0.1 或 ::1 的请求。请使用本机回环地址。",
    },
    "serve.url": {"en": "Open http://{host}:{port}/", "zh": "请打开 http://{host}:{port}/"},
    "import.ok": {
        "en": "Imported {positions} positions as of {date} and {trades} trades.",
        "zh": "已导入 {date} 的 {positions} 个持仓和 {trades} 笔交易。",
    },
    "import.unreadable": {
        "en": "Cannot read {path}: {error}",
        "zh": "无法读取 {path}：{error}",
    },
    "import.failed": {"en": "Import failed: {error}", "zh": "导入失败：{error}"},
    "import.broker_set": {
        "en": "No broker was set up, so the broker is now {kind}: {path}. Each review reads "
        "this file again; the path is in config.toml.",
        "zh": "此前未设置券商，现已将券商设为{kind}：{path}。之后每次复盘都会重新读取该文件；"
        "路径保存在 config.toml 中。",
    },
    "stage.agent": {"en": "{name} agent", "zh": "{name} agent"},
    "stage.line": {"en": "{name}: {message}", "zh": "{name}：{message}"},
    "status.label.ok": {"en": "ok", "zh": "正常"},
    "status.label.partial": {"en": "partial", "zh": "部分完成"},
    "status.label.failed": {"en": "failed", "zh": "失败"},
}

STAGE_MARK = {
    StageStatus.RUNNING: "..",
    StageStatus.OK: "ok",
    StageStatus.SKIPPED: "--",
    StageStatus.FAILED: "!!",
}


class _Group(TyperGroup):
    """Runs a command; a config.toml that cannot be read ends it with the
    error's own text (path and field paths, no values) and exit code 1."""

    def invoke(self, ctx: Any) -> Any:
        try:
            return super().invoke(ctx)
        except ConfigError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(1) from None


app = typer.Typer(
    name="pfr",
    cls=_Group,
    help="Portfolio Reviewer: a local, read-only review of the portfolio you hold.",
    no_args_is_help=True,
    add_completion=False,
    # Click's own help layout: flags are listed without a value type.
    rich_markup_mode=None,
)


class _State:
    home: Path | None = None


def _use_home(ctx: typer.Context, value: Path | None) -> None:
    """``--home`` before the command sets the data folder of this run (the
    default when it is left out); after the command it replaces that."""
    if value is not None:
        _State.home = value.expanduser().resolve()
    elif ctx.parent is None:
        _State.home = None


# The app and every command declare this option, so ``--home`` works before
# and after the command. Its value goes to ``_use_home``, not to the command.
HomeOption = Annotated[
    Path | None,
    typer.Option(
        "--home",
        help=f"Data folder (default: ${ENV_HOME} or ~/.portfolio-reviewer).",
        callback=_use_home,
        expose_value=False,
    ),
]


# Builds the engine for a data folder; tests replace it with one using fakes.
ENGINE_FACTORY: Callable[[Path], Any] | None = None


def _home() -> Path:
    return _State.home or default_home().resolve()


def _lang() -> str:
    """The configured language; a config.toml that cannot be read raises
    ``ConfigError``, which ends the command (see ``_Group``)."""
    return Config.load(_home()).general.language


def _stage_label(name: str, lang: str) -> str:
    """The user-facing name of a job stage (``agent:<role>`` for one agent)."""
    from .engine import MESSAGES as ENGINE_MESSAGES

    if name.startswith("agent:"):
        return tr(MESSAGES["stage.agent"], lang, name=agent_label(name.split(":", 1)[1], lang))
    text = ENGINE_MESSAGES.get(f"stage.{name}")
    return tr(text, lang) if text else name


def _broker_kind_label(kind: str, lang: str) -> str:
    """The broker kind as the settings page names it."""
    from .web.catalog import Catalog

    key = f"shell.settings.option.broker_kind.{kind}"
    catalog = Catalog()
    return catalog.t(lang, key) if catalog.has(key, lang) else kind


def _engine() -> Any:
    if ENGINE_FACTORY is not None:
        return ENGINE_FACTORY(_home())
    from .engine import Engine  # imported lazily: the engine pulls in every layer

    return Engine(_home())


@app.callback()
def main(home: HomeOption = None) -> None:
    pass


# -- init and status ---------------------------------------------------------------


@app.command()
def init(
    home: HomeOption = None,
    language: Annotated[str | None, typer.Option(help="Report language: en or zh.")] = None,
    contact_email: Annotated[
        str | None,
        typer.Option(
            help="Contact email sent to sec.gov and bls.gov, which ask automated clients to "
            "identify themselves; without it SEC filings, SEC-based earnings dates, "
            "N-PORT/SPDR/VanEck fund holdings and BLS release dates are skipped."
        ),
    ] = None,
    accept_yahoo_terms: Annotated[
        bool,
        typer.Option(
            "--accept-yahoo-terms",
            help="Acknowledge that Yahoo Finance has no official API, that its terms forbid "
            "automated collection without permission and that yfinance presents itself to "
            "Yahoo as a Chrome browser; use is at your own risk and for personal use only. The "
            "app then uses it for prices and classification.",
        ),
    ] = False,
) -> None:
    """Create the data folder and config.toml. Prints the next steps."""
    folder = _home()
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = Config.path_in(folder)
    existed = path.exists()
    config = Config.load(folder, apply_env=False)
    changed = False
    if language is not None:
        if language not in ("en", "zh"):
            raise typer.BadParameter("en | zh", param_hint="--language")
        config.general.language = language  # type: ignore[assignment]
        changed = True
    if contact_email is not None:
        email = contact_email.strip()
        if not EMAIL_RE.match(email):
            message = tr(MESSAGES["init.bad_email"], config.general.language, value=email)
            raise typer.BadParameter(message, param_hint="--contact-email")
        if is_placeholder_email(email):
            message = tr(MESSAGES["init.placeholder_email"], config.general.language, value=email)
            raise typer.BadParameter(message, param_hint="--contact-email")
        config.general.contact_email = email
        changed = True
    if accept_yahoo_terms:
        config.marketdata.yahoo_consent = True
        changed = True
    if not existed or changed:
        config.save(folder)
    lang = config.general.language
    if not existed:
        typer.echo(tr(MESSAGES["init.created"], lang, path=path))
    elif changed:
        typer.echo(tr(MESSAGES["init.updated"], lang, path=path))
    else:
        typer.echo(tr(MESSAGES["init.exists"], lang, path=path))
    if accept_yahoo_terms:
        typer.echo(tr(MESSAGES["init.yahoo_notice"], lang))
    status = _engine().status()
    if status.setup_todo:
        typer.echo(tr(MESSAGES["init.next"], lang))
        for i, step in enumerate(status.setup_todo, start=1):
            typer.echo(f"  {i}. {step}")
    typer.echo(tr(MESSAGES["init.serve"], lang))


@app.command()
def status(home: HomeOption = None) -> None:
    """Show what is set up and what is still missing."""
    engine = _engine()
    s = engine.status()
    lang = engine.lang
    none = tr(MESSAGES["status.none"], lang)
    state = tr(MESSAGES["status.ready" if s.broker_ready else "status.not_ready"], lang)
    kind = _broker_kind_label(s.broker_kind, lang)
    typer.echo(tr(MESSAGES["status.broker"], lang, kind=kind, state=state))
    snap = s.last_snapshot.isoformat() if s.last_snapshot else none
    typer.echo(tr(MESSAGES["status.snapshot"], lang, date=snap))
    if s.last_run_id and s.last_run_at:
        when = s.last_run_at.astimezone().strftime("%Y-%m-%d %H:%M")
        typer.echo(tr(MESSAGES["status.run"], lang, when=when, id=s.last_run_id))
    else:
        typer.echo(tr(MESSAGES["status.no_run"], lang))
    names = ", ".join(s.llm_usable) if s.llm_usable else none
    typer.echo(tr(MESSAGES["status.llm"], lang, names=names))
    notes = engine.broker_notes()
    if notes:
        typer.echo(tr(MESSAGES["status.notes"], lang))
        for note in notes:
            typer.echo(f"  - {note}")
    if s.setup_todo:
        typer.echo(tr(MESSAGES["status.todo"], lang))
        for i, step in enumerate(s.setup_todo, start=1):
            typer.echo(f"  {i}. {step}")
    else:
        typer.echo(tr(MESSAGES["status.done"], lang))


# -- jobs --------------------------------------------------------------------------


def _printer(lang: str):
    """Print each finished stage on one line: its localized name and the
    message it finished with."""

    def progress(name: str, status: StageStatus, message: str = "") -> None:
        if status is StageStatus.RUNNING:
            return
        label = _stage_label(name, lang)
        text = tr(MESSAGES["stage.line"], lang, name=label, message=message) if message else label
        typer.echo(f"[{STAGE_MARK[status]}] {text}")

    return progress


@app.command()
def sync(home: HomeOption = None) -> None:
    """Read the broker once and store the statement."""
    engine = _engine()
    report = engine.sync()
    lang = engine.lang
    if not report.ok:
        typer.echo(tr(MESSAGES["sync.failed"], lang, error=report.error or ""), err=True)
        raise typer.Exit(1)
    typer.echo(
        tr(
            MESSAGES["sync.ok"],
            lang,
            positions=report.positions,
            date=report.as_of.isoformat() if report.as_of else "-",
            trades=report.trades_new,
        )
    )
    for warning in report.warnings:
        typer.echo(tr(MESSAGES["sync.warning"], lang, text=warning))


@app.command()
def review(
    home: HomeOption = None,
    daily: Annotated[bool, typer.Option("--daily", help="Light daily check.")] = False,
    weekly: Annotated[bool, typer.Option("--weekly", help="Full weekly review.")] = False,
    no_llm: Annotated[
        bool, typer.Option("--no-llm", help="Do not call any model; rule findings only.")
    ] = False,
) -> None:
    """Run a review and store it. Syncs, computes the facts, runs the rule checks and
    the agents."""
    if daily and weekly:
        raise typer.BadParameter("--daily | --weekly")
    kind = JobKind.DAILY if daily else JobKind.WEEKLY if weekly else JobKind.MANUAL
    engine = _engine()
    lang = engine.lang
    from .engine import StageFailed

    try:
        run_id = engine.run_job(kind, _printer(lang), use_llm=not no_llm)
    except StageFailed as exc:
        typer.echo(tr(MESSAGES["job.failed"], lang, error=str(exc)), err=True)
        raise typer.Exit(1) from None
    run = engine.store.get_run(run_id)
    report = engine.store.report(run_id) or {}
    status_text = tr(MESSAGES[f"status.label.{run.status.value}"], lang)
    typer.echo("")
    if report:
        typer.echo(report.get("headline", ""))
        typer.echo("")
        typer.echo(report.get("summary", ""))
        typer.echo("")
    typer.echo(tr(MESSAGES["review.done"], lang, id=run_id, status=status_text))
    if run.stage_errors:
        typer.echo(tr(MESSAGES["review.stage_errors"], lang))
        for stage, message in run.stage_errors.items():
            label = _stage_label(stage, lang)
            typer.echo("  " + tr(MESSAGES["stage.line"], lang, name=label, message=message))


@app.command()
def score(home: HomeOption = None) -> None:
    """Score the findings whose horizon has passed."""
    engine = _engine()
    lang = engine.lang
    from .engine import StageFailed

    try:
        run_id = engine.run_job(JobKind.SCORING, _printer(lang))
    except StageFailed as exc:
        typer.echo(tr(MESSAGES["job.failed"], lang, error=str(exc)), err=True)
        raise typer.Exit(1) from None
    stats = engine.store.get_run(run_id).stats
    typer.echo(
        tr(
            MESSAGES["score.done"],
            lang,
            scored=stats.get("scored", 0),
            hits=stats.get("hits", 0),
            misses=stats.get("misses", 0),
            inconclusive=stats.get("inconclusive", 0),
            waiting=stats.get("waiting_for_data", 0),
            manual=stats.get("manual", 0),
        )
    )


# -- serve -------------------------------------------------------------------------


def is_loopback(host: str) -> bool:
    """True for ``localhost`` and loopback addresses (127.0.0.0/8, ::1)."""
    if host.strip().lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


@app.command(
    short_help="Run the local web app on this machine only.",
    help="Run the local web app on this machine only: it has no login and answers only "
    "requests addressed to a loopback name, so any other address is refused here.",
)
def serve(
    home: HomeOption = None,
    host: Annotated[
        str, typer.Option(help="Loopback address to listen on (localhost, 127.0.0.1, ::1).")
    ] = DEFAULT_HOST,
    port: Annotated[int, typer.Option(help="Port to listen on.")] = DEFAULT_PORT,
) -> None:
    lang = _lang()
    if not is_loopback(host):
        typer.echo(tr(MESSAGES["serve.remote_refused"], lang, host=host), err=True)
        raise typer.Exit(2)
    import uvicorn

    from .web.app import create_app

    typer.echo(tr(MESSAGES["serve.url"], lang, host=host, port=port))
    uvicorn.run(create_app(_State.home), host=host, port=port, log_level="info")


# -- one-off imports ---------------------------------------------------------------


def _read(path: Path, lang: str, *, binary: bool = False) -> Any:
    try:
        return path.read_bytes() if binary else path.read_text("utf-8-sig")
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        typer.echo(tr(MESSAGES["import.unreadable"], lang, path=path, error=reason), err=True)
        raise typer.Exit(1) from None


def _adopt_broker(folder: Path, kind: str, path: Path, fill: Callable[[Config], None]) -> None:
    """When no broker is set up, set it to the imported file so the next review
    reads that file again instead of failing its sync stage. The config is read
    as it is on disk (no environment overrides), so no secret from the
    environment is written into it."""
    config = Config.load(folder, apply_env=False)
    if config.broker.kind != "none":
        return
    config.broker.kind = kind  # type: ignore[assignment]
    fill(config)
    config.save(folder)
    lang = config.general.language
    label = _broker_kind_label(kind, lang)
    typer.echo(tr(MESSAGES["import.broker_set"], lang, kind=label, path=path))


@app.command("import-csv")
def import_csv(
    positions: Annotated[Path, typer.Argument(help="Positions CSV file.")],
    home: HomeOption = None,
    trades: Annotated[Path | None, typer.Option(help="Trades CSV file.")] = None,
    as_of: Annotated[
        str | None, typer.Option(help="Snapshot date YYYY-MM-DD (default: today).")
    ] = None,
    account: Annotated[str, typer.Option(help="Label stored with the snapshot.")] = "CSV",
) -> None:
    """Import a positions CSV file once. A trades file can come with it."""
    from .brokers import BrokerError, parse_positions_csv, parse_trades_csv
    from .models import BrokerStatement
    from .store.db import Store

    config = Config.load(_home())
    lang = config.general.language
    try:
        day = date.fromisoformat(as_of) if as_of else date.today()
    except ValueError:
        raise typer.BadParameter("YYYY-MM-DD", param_hint="--as-of") from None
    text = _read(positions, lang)
    try:
        snapshot, warnings = parse_positions_csv(
            text,
            as_of=day,
            base_currency=config.general.base_currency,
            account_id=account,
            path=str(positions),
            lang=lang,
        )
        trade_rows = []
        if trades is not None:
            instruments = {p.instrument.symbol.upper(): p.instrument for p in snapshot.positions}
            trade_rows, more = parse_trades_csv(
                _read(trades, lang),
                base_currency=config.general.base_currency,
                account_id=account,
                instruments=instruments,
                path=str(trades),
                lang=lang,
            )
            warnings = [*warnings, *more]
    except BrokerError as exc:
        typer.echo(tr(MESSAGES["import.failed"], lang, error=exc.message_in(lang)), err=True)
        raise typer.Exit(1) from None
    statement = BrokerStatement(snapshot=snapshot, trades=trade_rows, warnings=warnings)
    folder = _home()
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    Store(Config.db_path_in(folder)).save_statement(statement)
    _print_import(statement, lang)
    positions_path = positions.expanduser().resolve()
    trades_path = trades.expanduser().resolve() if trades is not None else None

    def fill(c: Config) -> None:
        c.broker.csv.positions_path = str(positions_path)
        c.broker.csv.trades_path = str(trades_path) if trades_path is not None else ""
        c.broker.csv.account_id = "" if account == "CSV" else account

    _adopt_broker(folder, "csv", positions_path, fill)


@app.command("import-flex-xml")
def import_flex_xml(
    file: Annotated[Path, typer.Argument(help="Activity Flex statement (XML) from IBKR.")],
    home: HomeOption = None,
    account: Annotated[
        str | None, typer.Option(help="Account to import when the file holds several.")
    ] = None,
) -> None:
    """Import an IBKR Flex XML file once. Download the file from IBKR yourself."""
    from .brokers import BrokerError, parse_flex_statement
    from .store.db import Store

    config = Config.load(_home())
    lang = config.general.language
    data = _read(file, lang, binary=True)
    try:
        statement = parse_flex_statement(
            data, lang=lang, account_id=account, source="ibkr_flex_file"
        )
    except BrokerError as exc:
        typer.echo(tr(MESSAGES["import.failed"], lang, error=exc.message_in(lang)), err=True)
        raise typer.Exit(1) from None
    folder = _home()
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    Store(Config.db_path_in(folder)).save_statement(statement)
    _print_import(statement, lang)
    file_path = file.expanduser().resolve()

    def fill(c: Config) -> None:
        c.broker.ibkr_flex.file_path = str(file_path)
        c.broker.ibkr_flex.account_id = account or ""

    _adopt_broker(folder, "ibkr_flex_file", file_path, fill)


def _print_import(statement: Any, lang: str) -> None:
    snap = statement.snapshot
    typer.echo(
        tr(
            MESSAGES["import.ok"],
            lang,
            positions=len(snap.positions),
            date=snap.as_of.isoformat(),
            trades=len(statement.trades),
        )
    )
    for warning in statement.warnings:
        typer.echo(tr(MESSAGES["sync.warning"], lang, text=warning))
