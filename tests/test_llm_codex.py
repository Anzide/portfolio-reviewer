from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from portfolio_reviewer.config import LLMBackendConfig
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
)
from portfolio_reviewer.llm.cli import CLIResult
from portfolio_reviewer.llm.codex import (
    DISABLED_FEATURES,
    CodexBackend,
    ModelChoice,
    toml_string,
)
from portfolio_reviewer.models import Model

SCHEMA = {
    "type": "object",
    "properties": {"ticker": {"type": "string"}, "ok": {"type": "boolean"}},
    "required": ["ticker", "ok"],
    "additionalProperties": False,
}
SIGNED_IN = CLIResult(0, "", "Logged in using ChatGPT\n", 0.1)
SIGNED_OUT = CLIResult(1, "", "Not logged in\n", 0.1)


class FakeRunner:
    """Stands in for ``run_cli``: records each call (and the files the call
    points at, read while they still exist), replays canned results."""

    def __init__(self, *results: CLIResult | Exception):
        self.results = list(results)
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, argv, *, cwd, env, stdin=None, timeout_s, **kwargs):
        argv = list(argv)
        files: dict[str, str] = {}
        if "--output-schema" in argv:
            files["schema"] = Path(argv[argv.index("--output-schema") + 1]).read_text()
        for value in argv:
            if value.startswith("model_instructions_file="):
                path = json.loads(value.split("=", 1)[1])
                files["instructions"] = Path(path).read_text()
                files["instructions_path"] = path
        self.calls.append(
            {
                "argv": argv,
                "cwd": Path(cwd),
                "cwd_existed": Path(cwd).is_dir(),
                "cwd_entries": sorted(p.name for p in Path(cwd).iterdir()),
                "env": dict(env),
                "stdin": stdin,
                "timeout_s": timeout_s,
                "files": files,
            }
        )
        item = self.results.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def jsonl(*events: dict[str, Any]) -> str:
    return "".join(json.dumps(e) + "\n" for e in events)


def exec_ok(*events: dict[str, Any], rc: int = 0, stderr: str = "") -> CLIResult:
    return CLIResult(returncode=rc, stdout=jsonl(*events), stderr=stderr, duration_s=0.1)


# Shapes of live ``codex exec --json`` runs (research 3.2 and two checks on
# 2026-12-12); ids and numbers made up.
THREAD = {"type": "thread.started", "thread_id": "00000000-aaaa-7bbb-8ccc-000000000001"}
TURN = {"type": "turn.started"}


def message(text: str, item_id: str = "item_0") -> dict[str, Any]:
    return {
        "type": "item.completed",
        "item": {"id": item_id, "type": "agent_message", "text": text},
    }


def completed(inp: int = 6400, out: int = 25, cached: int = 0) -> dict[str, Any]:
    return {
        "type": "turn.completed",
        "usage": {
            "input_tokens": inp,
            "cached_input_tokens": cached,
            "cache_write_input_tokens": 0,
            "output_tokens": out,
            "reasoning_output_tokens": 0,
        },
    }


def web_search(query: str, urls: list[str], item_id: str = "item_0") -> dict[str, Any]:
    return {
        "type": "item.completed",
        "item": {
            "id": item_id,
            "type": "web_search",
            "query": query,
            "action": {"type": "search", "query": query},
            "results": [
                {"type": "text_result", "domain": "example.com", "snippet": "made up", "url": u}
                for u in urls
            ],
        },
    }


def failed(message_text: str) -> dict[str, Any]:
    return {"type": "turn.failed", "error": {"message": message_text}}


def success() -> CLIResult:
    return exec_ok(THREAD, TURN, message('{"ticker":"SPY","ok":true}'), completed())


@pytest.fixture()
def home(tmp_path: Path) -> Path:
    path = tmp_path / "home"
    (path / ".codex").mkdir(parents=True)
    return path


@pytest.fixture()
def fake_codex(tmp_path: Path) -> str:
    exe = tmp_path / "codex"
    exe.write_text("#!/bin/sh\nexit 0\n")
    exe.chmod(0o755)
    return str(exe)


def environ(home: Path, **extra: str) -> dict[str, str]:
    return {
        "HOME": str(home),
        "PATH": "/usr/bin",
        "LANG": "en_US.UTF-8",
        "OPENAI_API_KEY": "sk-proj-fake-key-000000",
        "CODEX_API_KEY": "sk-fake-codex-key-0000",
        "OPENAI_BASE_URL": "http://127.0.0.1:9",
        "CLAUDECODE": "1",
        **extra,
    }


def backend(runner, command: str, home: Path, *, lang: str = "en", clock=None, **cfg: Any):
    return CodexBackend(
        LLMBackendConfig(command=command, **cfg),
        lang=lang,
        runner=runner,
        environ=environ(home),
        clock=clock or Clock(),
    )


def request(**kw: Any) -> LLMRequest:
    base = {
        "system_prompt": 'You review portfolios. Say "no" when unsure.',
        "user_prompt": "SPY is an ETF.",
        "json_schema": SCHEMA,
        "timeout_s": 60.0,
    }
    base.update(kw)
    return LLMRequest(**base)


def write_models_cache(home: Path) -> None:
    # Shape of ``~/.codex/models_cache.json`` in codex-cli 0.172.0; values made up.
    cache = {
        "fetched_at": "2026-12-12T09:00:00Z",
        "client_version": "0.172.0",
        "models": [
            {
                "slug": "gpt-test-sol",
                "display_name": "GPT-Test-Sol",
                "default_reasoning_level": "low",
                "supported_reasoning_levels": [
                    {"effort": "low", "description": "x"},
                    {"effort": "medium", "description": "x"},
                    {"effort": "high", "description": "x"},
                ],
                "visibility": "list",
            },
            {
                "slug": "gpt-test-luna",
                "display_name": "GPT-Test-Luna",
                "supported_reasoning_levels": [{"effort": "low"}],
                "visibility": "list",
            },
            {"slug": "gpt-hidden", "display_name": "Hidden", "visibility": "hide"},
        ],
    }
    (home / ".codex" / "models_cache.json").write_text(json.dumps(cache))


def run(coro):
    return asyncio.run(coro)


def test_implements_the_protocol(fake_codex, home):
    assert isinstance(backend(FakeRunner(), fake_codex, home), LLMBackend)


# -- status ---------------------------------------------------------------------


def test_status_not_installed(tmp_path, home):
    status = run(backend(FakeRunner(), str(tmp_path / "missing"), home).status())
    assert (status.installed, status.usable) == (False, False)
    assert "configured path" in status.detail


def test_status_signed_in(fake_codex, home):
    runner = FakeRunner(CLIResult(0, "codex-cli 0.172.0\n", "", 0.1), SIGNED_IN)
    status = run(backend(runner, fake_codex, home).status())
    assert (status.installed, status.authenticated, status.version) == (True, True, "0.172.0")
    assert status.detail == "Signed in (ChatGPT)."
    assert [c["argv"][1:] for c in runner.calls] == [["--version"], ["login", "status"]]
    assert "OPENAI_API_KEY" not in runner.calls[1]["env"]


def test_status_signed_out_and_chinese(fake_codex, home):
    runner = FakeRunner(CLIResult(0, "codex-cli 0.172.0", "", 0.1), SIGNED_OUT)
    status = run(backend(runner, fake_codex, home).status())
    assert (status.authenticated, status.usable) == (False, False)
    assert "codex login" in status.detail
    runner = FakeRunner(CLIResult(0, "codex-cli 0.172.0", "", 0.1), SIGNED_OUT)
    assert run(backend(runner, fake_codex, home, lang="zh").status()).detail.startswith("未登录")


def test_status_timeout_is_unknown(fake_codex, home):
    runner = FakeRunner(CLIResult(0, "codex-cli 0.172.0", "", 0.1), BackendTimeout("slow"))
    status = run(backend(runner, fake_codex, home).status())
    assert (status.installed, status.authenticated, status.usable) == (True, None, True)


def test_status_flags_unavailable_model_and_global_instructions(fake_codex, home):
    write_models_cache(home)
    (home / ".codex" / "AGENTS.md").write_text("Always answer like a pirate.\n")
    runner = FakeRunner(CLIResult(0, "codex-cli 0.172.0", "", 0.1), SIGNED_IN)
    status = run(backend(runner, fake_codex, home, model="gpt-6.3-astra").status())
    assert status.authenticated is True
    assert "'gpt-6.3-astra' is not offered" in status.detail
    assert "gpt-test-sol, gpt-test-luna" in status.detail
    assert "AGENTS.md" in status.detail and "no option turns this off" in status.detail


def test_empty_global_instructions_file_is_ignored(fake_codex, home):
    (home / ".codex" / "AGENTS.md").write_text("")
    b = backend(FakeRunner(), fake_codex, home)
    assert b.global_instructions_file() is None
    (home / ".codex" / "AGENTS.override.md").write_text("x")
    assert b.global_instructions_file() == home / ".codex" / "AGENTS.override.md"


def test_codex_home_from_environment(fake_codex, tmp_path):
    b = CodexBackend(
        LLMBackendConfig(command=fake_codex),
        environ={"HOME": "/nowhere", "CODEX_HOME": str(tmp_path / "alt")},
    )
    assert b.codex_home() == tmp_path / "alt"


# -- models -----------------------------------------------------------------------


def test_available_models_lists_visible_ones(fake_codex, home):
    write_models_cache(home)
    models = run(backend(FakeRunner(), fake_codex, home).available_models())
    assert models == [
        ModelChoice("gpt-test-sol", "GPT-Test-Sol", ("low", "medium", "high"), "low"),
        ModelChoice("gpt-test-luna", "GPT-Test-Luna", ("low",), None),
    ]


def test_available_models_without_cache(fake_codex, home):
    assert run(backend(FakeRunner(), fake_codex, home).available_models()) == []


def test_unavailable_model_fails_before_any_call(fake_codex, home):
    write_models_cache(home)
    runner = FakeRunner()
    with pytest.raises(BackendMisconfigured, match="gpt-6.3-astra"):
        run(backend(runner, fake_codex, home, model="gpt-6.3-astra").run(request()))
    with pytest.raises(BackendMisconfigured, match="accepts effort low"):
        run(backend(runner, fake_codex, home).run(request(model="gpt-test-luna", effort="high")))
    with pytest.raises(BackendMisconfigured, match="effort must be one of"):
        run(backend(runner, fake_codex, home, effort="ultra").run(request()))
    assert runner.calls == []


def test_model_is_not_validated_without_cache(fake_codex, home):
    runner = FakeRunner(SIGNED_IN, success())
    result = run(backend(runner, fake_codex, home, model="gpt-anything").run(request()))
    assert result.model == "gpt-anything"
    argv = runner.calls[1]["argv"]
    assert argv[argv.index("-m") + 1] == "gpt-anything"


# -- command line -----------------------------------------------------------------


def test_command_line_tools_off_and_isolated(fake_codex, home):
    write_models_cache(home)
    runner = FakeRunner(SIGNED_IN, success())
    b = CodexBackend(
        LLMBackendConfig(command=fake_codex, model="gpt-test-sol", effort="low"),
        runner=runner,
        environ=environ(home, CODEX_HOME=str(home / ".codex")),
        clock=Clock(),
    )
    run(b.run(request()))
    assert runner.calls[0]["argv"][1:] == ["login", "status"]
    call = runner.calls[1]
    argv = call["argv"]
    root = call["cwd"]
    schema_path = argv[argv.index("--output-schema") + 1]
    instructions_path = call["files"]["instructions_path"]
    expected = [
        fake_codex,
        "exec",
        "--ignore-user-config",
        "--ignore-rules",
        "--ephemeral",
        "--skip-git-repo-check",
        "-s",
        "read-only",
        "-C",
        str(root),
        "-c",
        f"model_instructions_file={json.dumps(instructions_path)}",
        "-c",
        'web_search="disabled"',
        "-c",
        "skills.include_instructions=false",
        "-c",
        "include_permissions_instructions=false",
        "-c",
        "include_apps_instructions=false",
        "-c",
        "include_collaboration_mode_instructions=false",
        "-c",
        "include_environment_context=false",
    ]
    for feature in DISABLED_FEATURES:
        expected += ["--disable", feature]
    expected += [
        "--output-schema",
        schema_path,
        "--json",
        "--color",
        "never",
        "-m",
        "gpt-test-sol",
        "-c",
        'model_reasoning_effort="low"',
        "-",
    ]
    assert argv == expected
    for feature in ("shell_tool", "unified_exec", "code_mode_host", "multi_agent_v2", "apps"):
        assert feature in DISABLED_FEATURES
    assert len(set(DISABLED_FEATURES)) == len(DISABLED_FEATURES)
    # Prompt on stdin, system prompt and schema in private files outside the root.
    assert call["stdin"] == "SPY is an ETF."
    assert call["files"]["instructions"] == 'You review portfolios. Say "no" when unsure.'
    assert json.loads(call["files"]["schema"]) == SCHEMA
    assert Path(schema_path).parent != root and Path(instructions_path).parent != root
    # The working root is empty, private, and gone afterwards.
    assert call["cwd_existed"] and call["cwd_entries"] == [] and not root.exists()
    assert not Path(schema_path).exists()
    assert call["timeout_s"] == 60.0
    # Allow-listed environment: no API keys or base URL; CODEX_HOME kept.
    assert call["env"] == {
        "HOME": str(home),
        "PATH": "/usr/bin",
        "LANG": "en_US.UTF-8",
        "CODEX_HOME": str(home / ".codex"),
    }


def test_web_search_only_when_allowed(fake_codex, home):
    runner = FakeRunner(SIGNED_IN, success())
    run(backend(runner, fake_codex, home).run(request(allow_web_search=True)))
    assert 'web_search="live"' in runner.calls[1]["argv"]
    assert 'web_search="disabled"' not in runner.calls[1]["argv"]


def test_no_model_flag_when_unset(fake_codex, home):
    runner = FakeRunner(SIGNED_IN, success())
    result = run(backend(runner, fake_codex, home).run(request()))
    argv = runner.calls[1]["argv"]
    assert "-m" not in argv and not any(a.startswith("model_reasoning_effort") for a in argv)
    assert result.model is None  # Codex chose; --json does not say which


def test_missing_cli_raises_not_installed(tmp_path, home):
    with pytest.raises(BackendNotInstalled):
        run(backend(FakeRunner(), str(tmp_path / "missing"), home).run(request()))


def test_toml_string_escapes():
    assert toml_string('C:\\Users\\a "b"') == '"C:\\\\Users\\\\a \\"b\\""'
    assert toml_string("line\nnext\ttab") == '"line\\nnext\\ttab"'
    assert toml_string("bell\x07del\x7f") == '"bell\\u0007del\\u007F"'
    assert toml_string("中文 é") == '"中文 é"'


# -- sign-in pre-flight -------------------------------------------------------------


def test_signed_out_stops_before_the_model_call(fake_codex, home):
    runner = FakeRunner(SIGNED_OUT)
    with pytest.raises(BackendNotAuthenticated, match="codex login"):
        run(backend(runner, fake_codex, home).run(request()))
    assert len(runner.calls) == 1


def test_sign_in_check_is_cached_then_repeated(fake_codex, home):
    clock = Clock()
    runner = FakeRunner(SIGNED_IN, success(), success(), SIGNED_IN, success())
    b = backend(runner, fake_codex, home, clock=clock)
    run(b.run(request()))
    run(b.run(request()))  # within the cache window: no second check
    clock.now += 601
    run(b.run(request()))
    kinds = [c["argv"][1] for c in runner.calls]
    assert kinds == ["login", "exec", "exec", "login", "exec"]


def test_auth_error_during_run_clears_the_cache(fake_codex, home):
    unauthorized = (
        "unexpected status 401 Unauthorized: Missing bearer or basic authentication in "
        "header, url: https://api.example.com/v1/responses"
    )
    runner = FakeRunner(
        SIGNED_IN,
        exec_ok(
            THREAD, TURN, {"type": "error", "message": unauthorized}, failed(unauthorized), rc=1
        ),
        SIGNED_OUT,
    )
    b = backend(runner, fake_codex, home)
    with pytest.raises(BackendNotAuthenticated, match="401"):
        run(b.run(request()))
    with pytest.raises(BackendNotAuthenticated):
        run(b.run(request()))
    assert [c["argv"][1] for c in runner.calls] == ["login", "exec", "login"]


def test_failing_sign_in_check_does_not_block(fake_codex, home):
    runner = FakeRunner(BackendTimeout("slow"), success())
    result = run(backend(runner, fake_codex, home).run(request()))
    assert result.data == {"ticker": "SPY", "ok": True}


def test_unreadable_sign_in_check_is_unknown_not_signed_out(fake_codex, home):
    broken = CLIResult(1, "", "Error loading config.toml: invalid type at line 3\n", 0.1)
    status = run(
        backend(
            FakeRunner(CLIResult(0, "codex-cli 0.172.0", "", 0.1), broken), fake_codex, home
        ).status()
    )
    assert (status.authenticated, status.usable) == (None, True)
    assert "Could not read the sign-in status" in status.detail
    runner = FakeRunner(broken, success())
    assert run(backend(runner, fake_codex, home).run(request())).data["ticker"] == "SPY"


# -- output -----------------------------------------------------------------------


def test_success_result_and_usage(fake_codex, home):
    runner = FakeRunner(
        SIGNED_IN,
        exec_ok(
            THREAD,
            TURN,
            message('{"ticker":"SPY","ok":true}'),
            completed(inp=6495, out=25, cached=128),
        ),
    )
    result = run(backend(runner, fake_codex, home).run(request()))
    assert result.data == {"ticker": "SPY", "ok": True}
    assert result.raw_text == '{"ticker":"SPY","ok":true}'
    assert (result.backend, result.vendor.value) == ("codex", "openai")
    # input_tokens already includes the cached part.
    assert (result.usage.input_tokens, result.usage.output_tokens) == (6495, 25)
    assert result.usage.web_search_requests == 0
    assert (result.usage.cost_usd, result.usage.cost_basis) == (None, "none")
    assert result.warnings == [] and result.web_sources == []


def test_result_validates_with_pydantic(fake_codex, home):
    class Out(Model):
        ticker: str
        ok: bool

    result = run(backend(FakeRunner(SIGNED_IN, success()), fake_codex, home).run(request()))
    assert Out.model_validate(result.data) == Out(ticker="SPY", ok=True)


def test_last_agent_message_wins(fake_codex, home):
    out = exec_ok(
        THREAD,
        TURN,
        message('{"ticker":"OLD","ok":false}'),
        message('{"ticker":"NEW","ok":true}', "item_1"),
        completed(),
    )
    result = run(backend(FakeRunner(SIGNED_IN, out), fake_codex, home).run(request()))
    assert result.data == {"ticker": "NEW", "ok": True}


def test_web_search_items_are_counted_and_sources_kept(fake_codex, home):
    out = exec_ok(
        THREAD,
        TURN,
        {"type": "item.started", "item": {"id": "item_0", "type": "web_search", "query": ""}},
        web_search("SPY ETF", ["https://example.com/a", "https://example.org/b"]),
        web_search("SPY expense", ["https://example.com/a", "https://example.net/c"], "item_1"),
        message('{"ticker":"SPY","ok":true}', "item_2"),
        completed(inp=31000, out=61, cached=13000),
    )
    result = run(
        backend(FakeRunner(SIGNED_IN, out), fake_codex, home).run(request(allow_web_search=True))
    )
    assert result.usage.web_search_requests == 2
    assert result.web_sources == [
        "https://example.com/a",
        "https://example.org/b",
        "https://example.net/c",
    ]
    assert result.warnings == []


def test_search_without_permission_is_flagged(fake_codex, home):
    out = exec_ok(
        THREAD,
        TURN,
        web_search("SPY", ["https://example.com/a"]),
        message('{"ticker":"SPY","ok":true}', "item_1"),
        completed(),
    )
    result = run(backend(FakeRunner(SIGNED_IN, out), fake_codex, home, lang="zh").run(request()))
    assert result.warnings == ["这次请求关闭了网络搜索，但 Codex 仍然进行了搜索。"]


def test_global_instructions_are_reported_per_result(fake_codex, home):
    (home / ".codex" / "AGENTS.md").write_text("be brief")
    result = run(backend(FakeRunner(SIGNED_IN, success()), fake_codex, home).run(request()))
    assert len(result.warnings) == 1 and "AGENTS.md" in result.warnings[0]


def test_stdin_cut_is_flagged(fake_codex, home):
    cut = CLIResult(0, success().stdout, "", 0.1, stdin_complete=False)
    result = run(backend(FakeRunner(SIGNED_IN, cut), fake_codex, home).run(request()))
    assert result.warnings == ["Codex stopped reading the prompt before its end."]


def test_fenced_json_is_accepted(fake_codex, home):
    out = exec_ok(THREAD, TURN, message('```json\n{"ticker":"SPY","ok":true}\n```'), completed())
    result = run(backend(FakeRunner(SIGNED_IN, out), fake_codex, home).run(request()))
    assert result.data == {"ticker": "SPY", "ok": True}


@pytest.mark.parametrize(
    ("events", "fragment", "errors"),
    [
        (
            (THREAD, TURN, completed()),
            "without a final message",
            ["$: no final message was returned"],
        ),
        (
            (THREAD, TURN, message("I cannot help with that."), completed()),
            "not JSON",
            ["$: not valid JSON (Expecting value at line 1 column 1)"],
        ),
        (
            (THREAD, TURN, message('["SPY", true]'), completed()),
            "not an object",
            ["$: expected a JSON object"],
        ),
    ],
)
def test_invalid_output(fake_codex, home, events, fragment, errors):
    with pytest.raises(InvalidOutput, match=fragment) as info:
        run(backend(FakeRunner(SIGNED_IN, exec_ok(*events)), fake_codex, home).run(request()))
    assert info.value.errors == errors and info.value.retry_same


SCHEMA_400 = json.dumps(
    {
        "type": "error",
        "error": {
            "message": "Invalid schema for response_format 'codex_output_schema': In context=(), "
            "'required' is required to be supplied and to be an array including every key in "
            "properties. Missing 'ok'.",
            "type": "invalid_request_error",
            "param": "text.format.schema",
            "code": "invalid_json_schema",
        },
        "status": 400,
    }
)
CHATGPT_MODEL = (
    "The 'gpt-6.3-astra' model is not supported when using Codex with a ChatGPT account."
)


@pytest.mark.parametrize(
    ("events", "rc", "stderr", "error", "fragment"),
    [
        (
            (THREAD, TURN, {"type": "error", "message": SCHEMA_400}, failed(SCHEMA_400)),
            1,
            "",
            BackendMisconfigured,
            "rejected the schema: invalid_json_schema: Invalid schema",
        ),
        (
            (
                THREAD,
                {
                    "type": "item.completed",
                    "item": {
                        "id": "item_0",
                        "type": "error",
                        "message": "Model metadata for `gpt-6.3-astra` not found.",
                    },
                },
                TURN,
                {"type": "error", "message": CHATGPT_MODEL},
                failed(CHATGPT_MODEL),
            ),
            1,
            "",
            BackendMisconfigured,
            "not available to this login",
        ),
        (
            (THREAD, TURN, failed("You've hit your usage limit. Try again in 3 hours.")),
            1,
            "",
            BackendQuotaExceeded,
            "usage limit",
        ),
        (
            (
                THREAD,
                TURN,
                failed(json.dumps({"error": {"message": "Rate limited"}, "status": 429})),
            ),
            1,
            "",
            BackendQuotaExceeded,
            "Rate limited",
        ),
        (
            (THREAD, TURN, failed("stream disconnected: 500 Internal Server Error")),
            1,
            "",
            BackendFailed,
            "500 Internal Server Error",
        ),
        ((), 1, "Error: Unknown feature flag: shell_tool", BackendMisconfigured, "flag"),
        ((), 2, "error: unexpected argument '--ephemeral' found", BackendMisconfigured, "flag"),
        ((), 1, "thread 'main' panicked", BackendFailed, "panicked"),
        # A turn.failed event wins even if the exit code says 0.
        ((THREAD, TURN, failed("something broke")), 0, "", BackendFailed, "something broke"),
    ],
)
def test_error_mapping(fake_codex, home, events, rc, stderr, error, fragment):
    runner = FakeRunner(SIGNED_IN, exec_ok(*events, rc=rc, stderr=stderr))
    with pytest.raises(error, match=fragment) as info:
        run(backend(runner, fake_codex, home).run(request()))
    assert f"exit {rc}" in str(info.value)


def test_prompt_too_long_fails_over(fake_codex, home):
    # A prompt larger than the model's context window is not a bug in the app:
    # another backend with a larger window may answer, so it must fail over.
    too_long = json.dumps(
        {
            "type": "error",
            "error": {
                "message": "Your input exceeds the context window of this model. "
                "Please adjust your input and try again.",
                "type": "invalid_request_error",
                "param": "input",
                "code": "context_length_exceeded",
            },
            "status": 400,
        }
    )
    runner = FakeRunner(SIGNED_IN, exec_ok(THREAD, TURN, failed(too_long), rc=1))
    with pytest.raises(BackendFailed, match="context window") as info:
        run(backend(runner, fake_codex, home).run(request()))
    assert not isinstance(info.value, BackendMisconfigured)
    assert info.value.failover


def test_runner_timeout_propagates(fake_codex, home):
    with pytest.raises(BackendTimeout):
        run(backend(FakeRunner(SIGNED_IN, BackendTimeout("late")), fake_codex, home).run(request()))


# -- live -------------------------------------------------------------------------


@pytest.mark.live
def test_live_trivial_call():
    """One tiny real call (public ticker); needs a signed-in ``codex``."""
    b = CodexBackend(LLMBackendConfig(effort="low"))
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
