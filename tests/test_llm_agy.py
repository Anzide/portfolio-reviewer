from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from portfolio_reviewer.config import Config, LLMBackendConfig
from portfolio_reviewer.llm import make_backends
from portfolio_reviewer.llm.agy import (
    AGENT,
    AGENT_FILES,
    AGENT_WEB,
    DENY_SETTINGS,
    AgyBackend,
    conversations_in_log,
    print_timeout_s,
)
from portfolio_reviewer.llm.base import (
    BackendFailed,
    BackendMisconfigured,
    BackendNotAuthenticated,
    BackendNotInstalled,
    BackendQuotaExceeded,
    BackendTimeout,
    InvalidOutput,
    LLMBackend,
    LLMRequest,
    Vendor,
)
from portfolio_reviewer.llm.cli import CLIResult
from portfolio_reviewer.llm.codex import CodexBackend, ModelChoice
from portfolio_reviewer.models import Model

SCHEMA = {
    "type": "object",
    "properties": {"ticker": {"type": "string"}, "ok": {"type": "boolean"}},
    "required": ["ticker", "ok"],
    "additionalProperties": False,
}
CID = "0a1b2c3d-0000-4000-8000-00000000abcd"  # made up
SIGNED_IN = CLIResult(0, "someone@example.com\n", "", 0.1)
SIGNED_OUT = CLIResult(1, "", "Error: not signed in; run 'agy login' to sign in\n", 0.1)
CLEANED = CLIResult(0, f"Deleted 1 conversation(s), reclaimed 448.0 KB.\n{CID}\n", "", 0.1)


class Logged:
    """A canned result (or exception) plus the text agy writes to ``--log-file``."""

    def __init__(self, item: CLIResult | BaseException, log: str):
        self.item = item
        self.log = log


class FakeRunner:
    """Stands in for ``run_cli``: records each call, replays canned results."""

    def __init__(self, *results: CLIResult | BaseException | Logged):
        self.results = list(results)
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, argv, *, cwd, env, stdin=None, timeout_s, **kwargs):
        argv = list(argv)
        schema = None
        if "--json-schema" in argv:
            schema = Path(argv[argv.index("--json-schema") + 1]).read_text()
        item = self.results.pop(0)
        if isinstance(item, Logged):
            Path(argv[argv.index("--log-file") + 1]).write_text(item.log)
            item = item.item
        self.calls.append(
            {
                "argv": argv,
                "cwd": Path(cwd),
                "env": dict(env),
                "stdin": stdin,
                "timeout_s": timeout_s,
                "schema": schema,
            }
        )
        if isinstance(item, BaseException):
            raise item
        return item


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def ndjson(*events: dict[str, Any]) -> str:
    return "".join(json.dumps(e) + "\n" for e in events)


# Shapes of live stream-json runs (research 4.1 cross-check and a run on
# 2026-12-12); ids and numbers made up.
def init(model: str | None = None, cid: str = CID) -> dict[str, Any]:
    body: dict[str, Any] = {
        "cwd": "/x/agy-workspace",
        "agent": AGENT,
        "tools": ["finish", "run_command", "search_web"],  # not the effective set
        "permission_mode": "request-review",
    }
    if model:
        body["model"] = model
    return {"event": "init", "conversation_id": cid, "init": body}


def step(index: int, step_type: str, cid: str = CID, **extra: Any) -> dict[str, Any]:
    body = {"conversation_id": cid, "step_index": index, "state": "DONE", "step_type": step_type}
    body.update(extra)
    return {"event": "step_update", "step_update": body}


def result_event(status: str = "SUCCESS", cid: str = CID, **fields: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "conversation_id": cid,
        "status": status,
        "response": '{"ok":true,"ticker":"SPY"}\n',
        "duration_seconds": 3.6,
        "num_turns": 1,
        "structured_output": {"ok": True, "ticker": "SPY"},
        "json_schema": SCHEMA,
        "usage": {
            "input_tokens": 5187,
            "output_tokens": 177,
            "thinking_tokens": 156,
            "cache_read_tokens": 0,
            "total_tokens": 5364,
        },
    }
    body.update(fields)
    return {"event": "result", "result": body}


def success_stream(**fields: Any) -> CLIResult:
    stdout = ndjson(
        init(),
        step(0, "user_input"),
        step(1, "agent_response", text_delta='{"ok":true,"ticker":"SPY"}\n'),
        step(2, "finish"),
        result_event(**fields),
    )
    return CLIResult(0, stdout, "", 0.1)


def error_stream(rc: int, stderr: str, status: str = "ERROR", **fields: Any) -> CLIResult:
    base = {"response": "", "structured_output": None, "finished_reason": "error"}
    base.update(fields)
    payload = result_event(status, **base)
    del payload["result"]["structured_output"]
    return CLIResult(rc, ndjson(init(), payload), stderr, 0.1)


def envelope_only(rc: int, stderr: str, **fields: Any) -> CLIResult:
    """A run rejected before any conversation exists: only the result event."""
    payload = result_event("ERROR", cid="", response="", finished_reason="error", **fields)
    del payload["result"]["structured_output"]
    return CLIResult(rc, ndjson(payload), stderr, 0.1)


@pytest.fixture()
def fake_agy(tmp_path: Path) -> str:
    exe = tmp_path / "agy"
    exe.write_text("#!/bin/sh\nexit 0\n")
    exe.chmod(0o755)
    return str(exe)


@pytest.fixture()
def dirs(tmp_path: Path) -> dict[str, Path]:
    home = tmp_path / "home"
    state = home / ".gemini" / "antigravity-cli"
    (state / "brain").mkdir(parents=True)
    return {"home": home, "data": tmp_path / "pfr-home", "state": state}


ENV_EXTRA = {
    "GEMINI_API_KEY": "fake-gemini-key-000000",
    "GOOGLE_API_KEY": "fake-google-key-000000",
    "GOOGLE_CLOUD_PROJECT": "someone-project",
    "CLAUDECODE": "1",
}


def backend(runner, command: str, dirs, *, lang: str = "en", clock=None, **cfg: Any):
    return AgyBackend(
        LLMBackendConfig(command=command, **cfg),
        lang=lang,
        data_dir=dirs["data"],
        runner=runner,
        environ={"HOME": str(dirs["home"]), "PATH": "/usr/bin", "LANG": "C", **ENV_EXTRA},
        clock=clock or Clock(),
    )


def request(**kw: Any) -> LLMRequest:
    base = {
        "system_prompt": "You review portfolios.",
        "user_prompt": "SPY is an ETF.",
        "json_schema": SCHEMA,
        "timeout_s": 60.0,
    }
    base.update(kw)
    return LLMRequest(**base)


def run(coro):
    return asyncio.run(coro)


def make_brain(dirs, cid: str = CID) -> Path:
    brain = dirs["state"] / "brain" / cid
    logs = brain / ".system_generated" / "logs"
    logs.mkdir(parents=True)
    (logs / "transcript.jsonl").write_text('{"made":"up"}\n')
    return brain


def test_implements_the_protocol(fake_agy, dirs):
    assert isinstance(backend(FakeRunner(), fake_agy, dirs), LLMBackend)


def test_vendor_follows_the_model(fake_agy, dirs):
    assert backend(FakeRunner(), fake_agy, dirs).vendor is Vendor.GOOGLE
    assert backend(FakeRunner(), fake_agy, dirs, model="gemini-4-neon-high").vendor is Vendor.GOOGLE
    claude = backend(FakeRunner(), fake_agy, dirs, model="claude-sonnet-5-5-medium")
    assert claude.vendor is Vendor.ANTHROPIC


def test_registry_builds_both_cli_backends(monkeypatch, tmp_path):
    monkeypatch.setenv("PFR_HOME", str(tmp_path))
    backends = make_backends(Config())
    assert isinstance(backends["codex"], CodexBackend)
    assert isinstance(backends["agy"], AgyBackend)
    assert backends["agy"].workspace == tmp_path / "agy-workspace"
    assert not backends["agy"].workspace.exists()  # created on first use only


# -- status ---------------------------------------------------------------------


def test_status_not_installed(tmp_path, dirs):
    status = run(backend(FakeRunner(), str(tmp_path / "missing"), dirs).status())
    assert (status.installed, status.usable) == (False, False)
    assert "configured path" in status.detail


def test_status_signed_in_never_shows_the_account(fake_agy, dirs):
    runner = FakeRunner(CLIResult(0, "1.5.30\n", "", 0.1), SIGNED_IN)
    status = run(backend(runner, fake_agy, dirs).status())
    assert (status.installed, status.authenticated, status.version) == (True, True, "1.5.30")
    assert status.detail == "Signed in." and "example.com" not in status.detail
    assert [c["argv"][1:] for c in runner.calls] == [["--version"], ["login", "--status"]]
    assert "GEMINI_API_KEY" not in runner.calls[1]["env"]


def test_status_signed_out_and_chinese(fake_agy, dirs):
    runner = FakeRunner(CLIResult(0, "1.5.30", "", 0.1), SIGNED_OUT)
    status = run(backend(runner, fake_agy, dirs).status())
    assert (status.authenticated, status.usable) == (False, False)
    assert "agy login" in status.detail
    runner = FakeRunner(CLIResult(0, "1.5.30", "", 0.1), SIGNED_OUT)
    assert run(backend(runner, fake_agy, dirs, lang="zh").status()).detail.startswith("未登录")


def test_status_timeout_is_unknown(fake_agy, dirs):
    runner = FakeRunner(CLIResult(0, "1.5.30", "", 0.1), BackendTimeout("slow"))
    status = run(backend(runner, fake_agy, dirs).status())
    assert (status.installed, status.authenticated, status.usable) == (True, None, True)


def test_available_models(fake_agy, dirs):
    out = (
        "Fetching available models...\n"
        "gemini-4-neon-high\tGemini 4 Neon (High)\n"
        "claude-sonnet-5-5-low\tClaude Sonnet 5.5 (Low)\n"
    )
    runner = FakeRunner(CLIResult(0, out, "", 0.1))
    models = run(backend(runner, fake_agy, dirs).available_models())
    assert models == [
        ModelChoice("gemini-4-neon-high", "Gemini 4 Neon (High)"),
        ModelChoice("claude-sonnet-5-5-low", "Claude Sonnet 5.5 (Low)"),
    ]
    argv = runner.calls[0]["argv"]
    assert argv[1] == "--log-file" and argv[3:] == ["models"]
    assert not Path(argv[2]).parent.exists()  # the private log is gone
    failing = FakeRunner(CLIResult(1, "", "network down", 0.1))
    assert run(backend(failing, fake_agy, dirs).available_models()) == []


# -- workspace and command line ----------------------------------------------------


def test_workspace_holds_the_tool_less_agents(fake_agy, dirs):
    b = backend(FakeRunner(), fake_agy, dirs)
    workspace = b.ensure_workspace()
    assert workspace == dirs["data"] / "agy-workspace"
    agents = workspace / ".agents" / "agents"
    assert sorted(p.name for p in agents.iterdir()) == [f"{AGENT_WEB}.md", f"{AGENT}.md"]
    plain = (agents / f"{AGENT}.md").read_text()
    web = (agents / f"{AGENT_WEB}.md").read_text()
    assert f"name: {AGENT}\n" in plain and "tools: [finish]\n" in plain
    assert "search_web" not in plain
    assert "tools: [search_web, finish]\n" in web
    assert (agents / f"{AGENT}.md").stat().st_mode & 0o077 == 0
    # A changed file is put back; an unchanged one is left alone.
    (agents / f"{AGENT}.md").write_text("---\nname: pfr-structured\ntools: [run_command]\n---\n")
    before = (agents / f"{AGENT_WEB}.md").stat().st_mtime_ns
    b.ensure_workspace()
    assert (agents / f"{AGENT}.md").read_text() == AGENT_FILES[AGENT]
    assert (agents / f"{AGENT_WEB}.md").stat().st_mtime_ns == before
    assert not [p for p in agents.iterdir() if p.name.endswith(".tmp")]


def test_print_timeout_leaves_a_margin():
    assert print_timeout_s(300) == 270  # 10 %, capped at 30 s
    assert print_timeout_s(600) == 570
    assert print_timeout_s(60) == 54
    assert print_timeout_s(20) == 15  # at least 5 s
    assert print_timeout_s(3) == 1


def test_command_line_and_stdin(fake_agy, dirs):
    runner = FakeRunner(SIGNED_IN, success_stream(), CLEANED)
    b = backend(runner, fake_agy, dirs, model="gemini-4-neon", effort="low")
    run(b.run(request()))
    assert runner.calls[0]["argv"][1:] == ["login", "--status"]
    call = runner.calls[1]
    argv = call["argv"]
    schema_path = argv[argv.index("--json-schema") + 1]
    log_path = argv[argv.index("--log-file") + 1]
    assert argv == [
        fake_agy,
        "--agent",
        AGENT,
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--json-schema",
        schema_path,
        "--print-timeout",
        "54s",
        "--disable-slash-commands",
        "--settings",
        json.dumps(DENY_SETTINGS, separators=(",", ":")),
        "--log-file",
        log_path,
        "--model",
        "gemini-4-neon",
        "--effort",
        "low",
    ]
    assert not any(a.startswith("-p") for a in argv) and "--mode" not in argv
    assert "--dangerously-skip-permissions" not in argv
    assert json.loads(call["schema"]) == SCHEMA and not Path(schema_path).exists()
    # The log sits next to the schema in the private directory, gone afterwards.
    assert Path(log_path).parent == Path(schema_path).parent
    assert not Path(log_path).parent.exists()
    # One NDJSON line: the system prompt opens the message.
    assert call["stdin"].endswith("\n") and call["stdin"].count("\n") == 1
    event = json.loads(call["stdin"])
    assert event == {
        "event": "user",
        "message": {"content": "You review portfolios.\n\n---\n\nSPY is an ETF."},
    }
    # Runs in the app-owned workspace, never in a user project.
    assert call["cwd"] == dirs["data"] / "agy-workspace"
    assert call["timeout_s"] == 60.0
    assert call["env"] == {"HOME": str(dirs["home"]), "PATH": "/usr/bin", "LANG": "C"}


def test_large_prompt_stays_off_the_command_line(fake_agy, dirs):
    runner = FakeRunner(SIGNED_IN, success_stream(), CLEANED)
    big = "x" * 300_000
    run(backend(runner, fake_agy, dirs).run(request(user_prompt=big)))
    call = runner.calls[1]
    assert all(len(a) < 1000 for a in call["argv"])
    assert json.loads(call["stdin"])["message"]["content"].endswith(big)


def test_web_agent_only_when_allowed(fake_agy, dirs):
    runner = FakeRunner(SIGNED_IN, success_stream(), CLEANED)
    run(backend(runner, fake_agy, dirs).run(request(allow_web_search=True)))
    argv = runner.calls[1]["argv"]
    assert argv[argv.index("--agent") + 1] == AGENT_WEB
    assert "--model" not in argv and "--effort" not in argv


def test_bad_effort_is_a_config_error(fake_agy, dirs):
    runner = FakeRunner()
    with pytest.raises(BackendMisconfigured, match="effort"):
        run(backend(runner, fake_agy, dirs, effort="extreme").run(request()))
    assert runner.calls == []


def test_missing_cli_raises_not_installed(tmp_path, dirs):
    with pytest.raises(BackendNotInstalled):
        run(backend(FakeRunner(), str(tmp_path / "missing"), dirs).run(request()))


# -- sign-in pre-flight -------------------------------------------------------------


def test_signed_out_never_reaches_the_model(fake_agy, dirs):
    runner = FakeRunner(SIGNED_OUT)
    with pytest.raises(BackendNotAuthenticated, match="agy login"):
        run(backend(runner, fake_agy, dirs).run(request()))
    assert len(runner.calls) == 1


def test_unanswered_sign_in_check_blocks_the_call(fake_agy, dirs):
    runner = FakeRunner(BackendTimeout("slow"))
    with pytest.raises(BackendFailed, match="sign-in check"):
        run(backend(runner, fake_agy, dirs).run(request()))
    assert len(runner.calls) == 1


def test_sign_in_check_is_cached(fake_agy, dirs):
    clock = Clock()
    runner = FakeRunner(SIGNED_IN, success_stream(), CLEANED, success_stream(), CLEANED, SIGNED_OUT)
    b = backend(runner, fake_agy, dirs, clock=clock)
    run(b.run(request()))
    run(b.run(request()))
    clock.now += 601
    with pytest.raises(BackendNotAuthenticated):
        run(b.run(request()))
    kinds = [c["argv"][1] for c in runner.calls]
    assert kinds == ["login", "--agent", "conversations", "--agent", "conversations", "login"]


# -- output and clean-up -------------------------------------------------------------


def test_success_result_usage_and_cleanup(fake_agy, dirs):
    brain = make_brain(dirs)
    other = make_brain(dirs, "ffffffff-0000-4000-8000-000000000000")
    runner = FakeRunner(SIGNED_IN, success_stream(), CLEANED)
    result = run(backend(runner, fake_agy, dirs).run(request()))
    assert result.data == {"ok": True, "ticker": "SPY"}
    assert result.raw_text == '{"ok":true,"ticker":"SPY"}'
    assert (result.backend, result.vendor) == ("agy", Vendor.GOOGLE)
    assert (result.usage.input_tokens, result.usage.output_tokens) == (5187, 177)
    assert result.usage.web_search_requests == 0
    assert (result.usage.cost_usd, result.usage.cost_basis) == (None, "none")
    assert result.model is None and result.warnings == []
    # The conversation is deleted and its transcript folder removed; others stay.
    assert runner.calls[2]["argv"][1:] == ["conversations", "clean", "-y", CID]
    assert not brain.exists() and other.exists()


def test_result_validates_with_pydantic(fake_agy, dirs):
    class Out(Model):
        ticker: str
        ok: bool

    runner = FakeRunner(SIGNED_IN, success_stream(), CLEANED)
    result = run(backend(runner, fake_agy, dirs).run(request()))
    assert Out.model_validate(result.data) == Out(ticker="SPY", ok=True)


def test_model_from_init_and_claude_models_are_anthropic(fake_agy, dirs):
    stdout = ndjson(init(model="claude-sonnet-5-5-low"), step(1, "finish"), result_event())
    runner = FakeRunner(SIGNED_IN, CLIResult(0, stdout, "", 0.1), CLEANED)
    result = run(backend(runner, fake_agy, dirs).run(request()))
    assert (result.model, result.vendor) == ("claude-sonnet-5-5-low", Vendor.ANTHROPIC)


def test_missing_structured_output_is_invalid_and_still_cleaned(fake_agy, dirs):
    brain = make_brain(dirs)
    stream = success_stream(response='```json\n{"ticker": "SPY"}\n```')
    payload = stream.stdout.replace('"structured_output": {"ok": true, "ticker": "SPY"}, ', "")
    runner = FakeRunner(SIGNED_IN, CLIResult(0, payload, "", 0.1), CLEANED)
    with pytest.raises(InvalidOutput) as info:
        run(backend(runner, fake_agy, dirs).run(request()))
    assert info.value.errors == ["$: no structured output was returned"]
    assert "SPY" in info.value.raw_text
    assert runner.calls[2]["argv"][1:] == ["conversations", "clean", "-y", CID]
    assert not brain.exists()


def test_web_search_steps_and_grounding_links(fake_agy, dirs):
    link = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AAAA=="
    query = {"name": "search_web", "parameters": {"query": "SPY latest close"}}
    stdout = ndjson(
        init(),
        step(0, "user_input"),
        # Live shape (agy 1.5.30): one search, reported ACTIVE then DONE.
        step(1, "tool", state="ACTIVE", tool_name="search_web", tool_info=query),
        step(1, "tool", tool_name="search_web", tool_info=query),
        # The tool name only in tool_info, and the bare step type, count too.
        step(2, "tool", tool_info=query),
        step(3, "tool", tool_name="read_resource"),  # another tool: not a search
        step(4, "finish"),
        result_event(structured_output={"ok": True, "ticker": link}),
    )
    runner = FakeRunner(SIGNED_IN, CLIResult(0, stdout, "", 0.1), CLEANED)
    result = run(backend(runner, fake_agy, dirs).run(request(allow_web_search=True)))
    assert result.usage.web_search_requests == 2
    assert result.web_sources == []
    assert result.warnings == [
        "Antigravity gives web sources as Google redirect links, not the publishers' addresses."
    ]


def test_search_without_permission_and_denied_actions_are_flagged(fake_agy, dirs):
    stdout = ndjson(
        init(),
        step(1, "search_web"),
        result_event(denied_actions=[{"action": "command"}, {"action": "command"}]),
    )
    assert '"step_type": "search_web"' in stdout  # the bare step type is counted too
    runner = FakeRunner(SIGNED_IN, CLIResult(0, stdout, "", 0.1), CLEANED)
    result = run(backend(runner, fake_agy, dirs, lang="zh").run(request()))
    assert result.warnings == [
        "这次请求关闭了网络搜索，但 Antigravity 仍然进行了搜索。",
        "Antigravity 尝试的以下操作被拦截：command。",
    ]


def test_cleanup_failure_becomes_a_warning(fake_agy, dirs):
    runner = FakeRunner(
        SIGNED_IN, success_stream(), CLIResult(1, "", "Error: database is locked", 0.1)
    )
    result = run(backend(runner, fake_agy, dirs).run(request()))
    assert result.data == {"ok": True, "ticker": "SPY"}
    assert result.warnings == [
        f"The Antigravity conversation {CID} could not be deleted. Remove it with "
        f"'agy conversations clean -y {CID}'."
    ]


def test_already_deleted_conversation_is_fine(fake_agy, dirs):
    gone = CLIResult(1, "", f'Error: conversation "{CID}" not found', 0.1)
    runner = FakeRunner(SIGNED_IN, success_stream(), gone)
    assert run(backend(runner, fake_agy, dirs).run(request())).warnings == []


def test_unexpected_conversation_id_is_never_deleted(fake_agy, dirs):
    evil = "../../etc"
    stdout = ndjson(init(cid=evil), result_event(cid=evil))
    runner = FakeRunner(SIGNED_IN, CLIResult(0, stdout, "", 0.1))
    result = run(backend(runner, fake_agy, dirs).run(request()))
    assert result.data == {"ok": True, "ticker": "SPY"}
    assert len(runner.calls) == 2  # no clean command


def test_brain_symlink_is_unlinked_not_followed(fake_agy, dirs, tmp_path):
    target = tmp_path / "precious"
    target.mkdir()
    (target / "keep.txt").write_text("keep")
    (dirs["state"] / "brain" / CID).symlink_to(target)
    runner = FakeRunner(SIGNED_IN, success_stream(), CLEANED)
    run(backend(runner, fake_agy, dirs).run(request()))
    assert (target / "keep.txt").exists()
    assert not (dirs["state"] / "brain" / CID).exists()


# Lines as they appear in an agy 1.5.30 log; id made up.
AGY_LOG = (
    "I1213 11:48:42.208232       1 printmode.go:213] Print mode: starting (promptLength=0)\n"
    f"I1213 11:48:43.658873       1 server.go:1432] Created conversation {CID} "
    "(backend=BACKEND_TYPE_UNSPECIFIED)\n"
    f"I1213 11:48:43.661251       1 conversation_manager.go:1811] Streaming conversation {CID}\n"
    f"I1213 11:48:43.661300       1 session.go:221] Print mode: conversation={CID}, sending\n"
)
TIMED_OUT = BackendTimeout("agy: no answer within 60 s; process stopped")


def test_outer_timeout_cleans_the_conversation_named_in_the_log(fake_agy, dirs):
    brain = make_brain(dirs)
    runner = FakeRunner(SIGNED_IN, Logged(TIMED_OUT, AGY_LOG), CLEANED)
    with pytest.raises(BackendTimeout, match="conversation was deleted"):
        run(backend(runner, fake_agy, dirs).run(request()))
    assert runner.calls[2]["argv"][1:] == ["conversations", "clean", "-y", CID]
    assert not brain.exists()


def test_outer_timeout_without_a_log_says_the_conversation_is_left(fake_agy, dirs):
    runner = FakeRunner(SIGNED_IN, TIMED_OUT)
    with pytest.raises(BackendTimeout, match="could not be deleted"):
        run(backend(runner, fake_agy, dirs).run(request()))
    assert len(runner.calls) == 2
    failing = FakeRunner(
        SIGNED_IN, Logged(TIMED_OUT, AGY_LOG), CLIResult(1, "", "Error: database is locked", 0.1)
    )
    with pytest.raises(BackendTimeout, match="could not be deleted"):
        run(backend(failing, fake_agy, dirs).run(request()))


def test_conversation_only_in_the_log_is_cleaned(fake_agy, dirs):
    # agy crashed before printing any event; the log still names the conversation.
    runner = FakeRunner(SIGNED_IN, Logged(CLIResult(1, "panic: boom", "", 0.1), AGY_LOG), CLEANED)
    with pytest.raises(BackendFailed, match="panic"):
        run(backend(runner, fake_agy, dirs).run(request()))
    assert runner.calls[2]["argv"][1:] == ["conversations", "clean", "-y", CID]
    assert len(runner.calls) == 3  # the same id from stream and log is cleaned once


@pytest.mark.parametrize(
    "error",
    [
        BackendFailed("agy: output exceeded 16,777,216 bytes; process stopped"),
        asyncio.CancelledError(),
    ],
    ids=["runner-error", "cancelled"],
)
def test_any_runner_failure_still_cleans_the_logged_conversation(fake_agy, dirs, error):
    brain = make_brain(dirs)
    runner = FakeRunner(SIGNED_IN, Logged(error, AGY_LOG), CLEANED)
    with pytest.raises(type(error)):
        run(backend(runner, fake_agy, dirs).run(request()))
    assert runner.calls[2]["argv"][1:] == ["conversations", "clean", "-y", CID]
    assert not brain.exists()


def test_conversations_in_log(tmp_path):
    other = "11111111-2222-4333-8444-555555555555"
    path = tmp_path / "agy.log"
    path.write_text(AGY_LOG + f"I1213 server.go] Created conversation {other.upper()} (x)\n")
    assert conversations_in_log(path) == [CID, other]
    assert conversations_in_log(tmp_path / "missing.log") == []
    path.write_text("Created conversation ../../etc\n")
    assert conversations_in_log(path) == []


def test_cache_reads_count_as_input(fake_agy, dirs):
    usage = {
        "input_tokens": 7938,
        "output_tokens": 625,
        "thinking_tokens": 403,
        "cache_read_tokens": 3138,
        "total_tokens": 8563,
    }
    runner = FakeRunner(SIGNED_IN, success_stream(usage=usage), CLEANED)
    result = run(backend(runner, fake_agy, dirs).run(request()))
    assert (result.usage.input_tokens, result.usage.output_tokens) == (11076, 625)
    runner = FakeRunner(SIGNED_IN, success_stream(usage={}), CLEANED)
    result = run(backend(runner, fake_agy, dirs).run(request()))
    assert (result.usage.input_tokens, result.usage.output_tokens) == (None, None)


@pytest.mark.parametrize(
    ("result", "error", "fragment"),
    [
        (
            error_stream(
                3,
                "error: print timeout after 54s with the turn still in progress\n"
                'AGY_ERROR: {"short_error":"print timeout","status":"DEADLINE_EXCEEDED",'
                '"retryable":false,"reason":"print_timeout"}\n',
                error="print timeout after 54s with the turn still in progress; "
                "the response is partial",
                finished_reason="print_timeout",
            ),
            BackendTimeout,
            "DEADLINE_EXCEEDED",
        ),
        (
            error_stream(
                1,
                "Authentication required. Please visit the URL to log in:\n"
                "Error: authentication interrupted.\n",
                error="authentication failed or timed out",
            ),
            BackendNotAuthenticated,
            "authentication failed",
        ),
        (
            error_stream(
                3,
                'AGY_ERROR: {"short_error":"quota","status":"NON_RETRYABLE_QUOTA_EXCEEDED",'
                '"retryable":false}\n',
                error="quota exceeded",
            ),
            BackendQuotaExceeded,
            "NON_RETRYABLE_QUOTA_EXCEEDED",
        ),
        (
            error_stream(
                3,
                'AGY_ERROR: {"short_error":"exhausted","status":"RESOURCE_EXHAUSTED",'
                '"retryable":true}\n',
                error="model call failed",
            ),
            BackendQuotaExceeded,
            "RESOURCE_EXHAUSTED",
        ),
        (
            error_stream(1, "", error='unknown model "gemini-9"'),
            BackendMisconfigured,
            "unknown model",
        ),
        (
            error_stream(1, "", error="agent pfr-structured not found"),
            BackendMisconfigured,
            "unknown model or agent",
        ),
        (
            CLIResult(2, "", "flag needs an argument: -p\n", 0.1),
            BackendMisconfigured,
            "flag",
        ),
        (
            CLIResult(1, "", "flag provided but not defined: -input-format\n", 0.1),
            BackendMisconfigured,
            "flag",
        ),
        (
            error_stream(3, 'AGY_ERROR: {"status":"UNAVAILABLE","retryable":true}\n'),
            BackendFailed,
            "UNAVAILABLE",
        ),
        (error_stream(0, "", status="CANCELED"), BackendFailed, "status=CANCELED"),
        (CLIResult(1, "panic: something", "", 0.1), BackendFailed, "panic"),
    ],
)
def test_error_mapping(fake_agy, dirs, result, error, fragment):
    has_id = CID in result.stdout
    runner = FakeRunner(SIGNED_IN, result, CLEANED)
    with pytest.raises(error, match=fragment):
        run(backend(runner, fake_agy, dirs).run(request()))
    # A run that reported its conversation is cleaned even when it failed.
    assert (len(runner.calls) == 3) is has_id


def test_unknown_model_wording_from_the_docs_is_a_config_error(fake_agy, dirs):
    # Error text of the documented unknown-model envelope (exit 1, no conversation).
    docs_error = (
        'invalid model selection (--model "gemini-9" --effort ""): model gemini-9 is not '
        "recognized as a known model or custom model in settings\nAvailable models:\n  X"
    )
    runner = FakeRunner(SIGNED_IN, envelope_only(1, "", error=docs_error))
    with pytest.raises(BackendMisconfigured, match="unknown model"):
        run(backend(runner, fake_agy, dirs).run(request()))
    assert len(runner.calls) == 2  # no conversation to clean


def test_model_output_that_misses_the_schema_is_not_a_config_error(fake_agy, dirs):
    # A turn that ends (exit 3) because the answer did not fit the schema is a
    # failed answer from the model, not a bug in the app: it must fail over.
    result = error_stream(
        3,
        'AGY_ERROR: {"status":"INTERNAL","retryable":false}\n',
        error="final answer does not match the json schema: invalid value for field ok",
    )
    runner = FakeRunner(SIGNED_IN, result, CLEANED)
    with pytest.raises(BackendFailed) as info:
        run(backend(runner, fake_agy, dirs).run(request()))
    assert not isinstance(info.value, BackendMisconfigured)


def test_schema_rejected_before_the_turn_is_a_config_error(fake_agy, dirs):
    result = envelope_only(1, "", error="invalid json schema: root must be an object")
    runner = FakeRunner(SIGNED_IN, result)
    with pytest.raises(BackendMisconfigured, match="schema"):
        run(backend(runner, fake_agy, dirs).run(request()))


def test_prompt_too_long_fails_over(fake_agy, dirs):
    # Gemini's wording for an over-long prompt (status INVALID_ARGUMENT): another
    # backend with a larger context may still answer, so this is no config error.
    result = error_stream(
        3,
        'AGY_ERROR: {"status":"INVALID_ARGUMENT","retryable":false}\n',
        error="The input token count (2100000) exceeds the maximum number of tokens "
        "allowed (1048576).",
    )
    runner = FakeRunner(SIGNED_IN, result, CLEANED)
    with pytest.raises(BackendFailed, match="input token count") as info:
        run(backend(runner, fake_agy, dirs).run(request()))
    assert not isinstance(info.value, BackendMisconfigured)


def test_status_not_success_with_exit_zero_is_an_error(fake_agy, dirs):
    stream = success_stream(status="INTERRUPTED")
    runner = FakeRunner(SIGNED_IN, stream, CLEANED)
    with pytest.raises(BackendFailed, match="INTERRUPTED"):
        run(backend(runner, fake_agy, dirs).run(request()))


def test_auth_error_during_run_clears_the_cache(fake_agy, dirs):
    runner = FakeRunner(
        SIGNED_IN,
        error_stream(1, "", error="authentication failed or timed out"),
        CLEANED,
        SIGNED_OUT,
    )
    b = backend(runner, fake_agy, dirs)
    with pytest.raises(BackendNotAuthenticated):
        run(b.run(request()))
    with pytest.raises(BackendNotAuthenticated):
        run(b.run(request()))
    assert runner.calls[-1]["argv"][1:] == ["login", "--status"]


def test_stdin_cut_is_flagged(fake_agy, dirs):
    cut = CLIResult(0, success_stream().stdout, "", 0.1, stdin_complete=False)
    runner = FakeRunner(SIGNED_IN, cut, CLEANED)
    result = run(backend(runner, fake_agy, dirs).run(request()))
    assert result.warnings == ["Antigravity stopped reading the prompt before its end."]


# -- live -------------------------------------------------------------------------


@pytest.mark.live
def test_live_trivial_call(tmp_path):
    """One tiny real call (public ticker); needs a signed-in ``agy``. The
    conversation is deleted afterwards."""
    b = AgyBackend(LLMBackendConfig(effort="low"), data_dir=tmp_path)
    status = run(b.status())
    if not status.usable:
        pytest.skip(status.detail)
    result = run(
        b.run(
            LLMRequest(
                system_prompt="Answer from the user's message only.",
                user_prompt="Ticker GLD. Is it an ETF? Fill the fields.",
                json_schema=SCHEMA,
                timeout_s=120,
            )
        )
    )
    assert result.data["ticker"] == "GLD"
    assert result.usage.input_tokens and result.usage.web_search_requests == 0
    assert result.warnings == []
