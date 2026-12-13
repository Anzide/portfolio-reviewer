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
    BackendRefused,
    BackendTimeout,
    InvalidOutput,
    LLMBackend,
    LLMRequest,
)
from portfolio_reviewer.llm.claude_code import ClaudeCodeBackend
from portfolio_reviewer.llm.cli import CLIResult
from portfolio_reviewer.models import Model

SCHEMA = {
    "type": "object",
    "properties": {"ticker": {"type": "string"}, "ok": {"type": "boolean"}},
    "required": ["ticker", "ok"],
    "additionalProperties": False,
}
ENVIRON = {
    "HOME": "/home/tester",
    "PATH": "/usr/bin",
    "LANG": "en_US.UTF-8",
    "ANTHROPIC_API_KEY": "sk-ant-api03-fake-key-0000",
    "ANTHROPIC_AUTH_TOKEN": "fake-token",
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:9",
    "CLAUDE_CODE_SIMPLE": "1",
    "CLAUDECODE": "1",
    "CLAUDE_CONFIG_DIR": "/home/tester/.claude-alt",
}


class FakeRunner:
    """Stands in for ``run_cli``: records each call, replays canned results."""

    def __init__(self, *results: CLIResult | Exception):
        self.results = list(results)
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, argv, *, cwd, env, stdin=None, timeout_s, **kwargs):
        self.calls.append(
            {
                "argv": list(argv),
                "cwd": Path(cwd),
                "cwd_existed": Path(cwd).is_dir(),
                "env": dict(env),
                "stdin": stdin,
                "timeout_s": timeout_s,
            }
        )
        item = self.results.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def ok(payload: dict[str, Any], rc: int = 0, stderr: str = "") -> CLIResult:
    return CLIResult(returncode=rc, stdout=json.dumps(payload), stderr=stderr, duration_s=0.1)


def success_payload(**overrides: Any) -> dict[str, Any]:
    # Shape of a live run (research 2.2 and a 2026-12-12 check); values made up.
    payload = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": '{"ticker":"SPY","ok":true}',
        "structured_output": {"ticker": "SPY", "ok": True},
        "num_turns": 2,
        "stop_reason": "tool_use",
        "total_cost_usd": 0.0125,
        "usage": {"input_tokens": 3, "output_tokens": 40},
        "modelUsage": {
            "claude-haiku-5-5": {
                "inputTokens": 100,
                "outputTokens": 20,
                "cacheReadInputTokens": 50,
                "cacheCreationInputTokens": 1000,
                "webSearchRequests": 0,
                "costUSD": 0.0025,
                "costBasis": "list",
            },
            "claude-sonnet-5-5": {
                "inputTokens": 200,
                "outputTokens": 300,
                "cacheReadInputTokens": 0,
                "cacheCreationInputTokens": 0,
                "webSearchRequests": 2,
                "costUSD": 0.01,
                "costBasis": "list",
            },
        },
        "permission_denials": [],
        "safety_stops": [],
        "api_error_status": None,
    }
    payload.update(overrides)
    return payload


@pytest.fixture()
def fake_claude(tmp_path: Path) -> str:
    exe = tmp_path / "claude"
    exe.write_text("#!/bin/sh\nexit 0\n")
    exe.chmod(0o755)
    return str(exe)


def backend(runner, command: str, **cfg: Any) -> ClaudeCodeBackend:
    return ClaudeCodeBackend(
        LLMBackendConfig(command=command, **cfg), runner=runner, environ=dict(ENVIRON)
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


def test_implements_the_protocol(fake_claude):
    assert isinstance(backend(FakeRunner(), fake_claude), LLMBackend)


# -- status ---------------------------------------------------------------------


def test_status_not_installed(tmp_path):
    status = run(backend(FakeRunner(), str(tmp_path / "missing")).status())
    assert (status.installed, status.usable) == (False, False)
    assert "configured path" in status.detail


def test_status_signed_in_hides_account_details(fake_claude):
    auth = {
        "loggedIn": True,
        "authMethod": "claude.ai",
        "apiProvider": "firstParty",
        "email": "someone@example.com",
        "orgId": "org-123456",
        "orgName": "Example Org",
        "subscriptionType": "max",
    }
    runner = FakeRunner(
        CLIResult(0, "2.1.346 (Claude Code)\n", "", 0.1), CLIResult(0, json.dumps(auth), "", 0.1)
    )
    status = run(backend(runner, fake_claude).status())
    assert (status.installed, status.authenticated, status.version) == (True, True, "2.1.346")
    assert status.detail == "Signed in (claude.ai, max)."
    assert "example.com" not in status.detail and "org-123456" not in status.detail
    assert [c["argv"][1:] for c in runner.calls] == [["--version"], ["auth", "status"]]
    assert "ANTHROPIC_API_KEY" not in runner.calls[1]["env"]


def test_status_signed_out(fake_claude):
    logged_out = {"loggedIn": False, "authMethod": "none", "apiProvider": "firstParty"}
    runner = FakeRunner(CLIResult(0, "2.1.346 (Claude Code)", "", 0.1), ok(logged_out, rc=1))
    status = run(backend(runner, fake_claude).status())
    assert (status.authenticated, status.usable) == (False, False)
    assert "/login" in status.detail


def test_status_in_chinese(fake_claude):
    logged_out = {"loggedIn": False}
    runner = FakeRunner(CLIResult(0, "2.1.346", "", 0.1), ok(logged_out, rc=1))
    b = ClaudeCodeBackend(
        LLMBackendConfig(command=fake_claude), lang="zh", runner=runner, environ=ENVIRON
    )
    assert run(b.status()).detail.startswith("未登录")


def test_status_timeout_is_unknown_not_logged_out(fake_claude):
    runner = FakeRunner(CLIResult(0, "2.1.346", "", 0.1), BackendTimeout("slow"))
    status = run(backend(runner, fake_claude).status())
    assert (status.installed, status.authenticated, status.usable) == (True, None, True)


# -- command line -----------------------------------------------------------------


def test_command_line_tools_off_and_isolated(fake_claude):
    runner = FakeRunner(ok(success_payload()))
    b = backend(runner, fake_claude, model="sonnet", effort="low")
    run(b.run(request()))
    call = runner.calls[0]
    argv = call["argv"]
    assert argv[0] == fake_claude
    assert argv[1:] == [
        "-p",
        "--output-format",
        "json",
        "--json-schema",
        json.dumps(SCHEMA, separators=(",", ":"), sort_keys=True),
        "--system-prompt",
        "You review portfolios.",
        "--strict-mcp-config",
        "--safe-mode",
        "--no-session-persistence",
        "--disable-slash-commands",
        "--permission-mode",
        "dontAsk",
        "--tools",
        "",
        "--model",
        "sonnet",
        "--effort",
        "low",
    ]
    assert call["stdin"] == "SPY is an ETF."
    assert call["timeout_s"] == 60.0
    # A fresh private directory that is gone afterwards.
    assert call["cwd_existed"] and not call["cwd"].exists()
    # Allow-listed environment: no keys, no base URL, no CLAUDE_CODE_* flags.
    assert call["env"] == {
        "HOME": "/home/tester",
        "PATH": "/usr/bin",
        "LANG": "en_US.UTF-8",
        "CLAUDE_CONFIG_DIR": "/home/tester/.claude-alt",
    }


def test_web_search_only_when_allowed_and_request_overrides(fake_claude):
    runner = FakeRunner(ok(success_payload()))
    b = backend(runner, fake_claude, model="sonnet", effort="low")
    run(b.run(request(allow_web_search=True, model="claude-opus-5-5", effort="high")))
    argv = runner.calls[0]["argv"]
    tools = argv.index("--tools")
    assert argv[tools : tools + 4] == ["--tools", "WebSearch", "--allowedTools", "WebSearch"]
    assert argv[argv.index("--model") + 1] == "claude-opus-5-5"
    assert argv[argv.index("--effort") + 1] == "high"


def test_default_model_is_the_mid_tier_alias_when_unset(fake_claude):
    runner = FakeRunner(ok(success_payload()))
    run(backend(runner, fake_claude).run(request()))
    argv = runner.calls[0]["argv"]
    assert argv[argv.index("--model") + 1] == "sonnet" and "--effort" not in argv


def test_long_system_prompt_moves_to_stdin(fake_claude):
    runner = FakeRunner(ok(success_payload()))
    system = "rule " * 10_000
    run(backend(runner, fake_claude).run(request(system_prompt=system)))
    call = runner.calls[0]
    assert call["stdin"].startswith(system) and call["stdin"].endswith("SPY is an ETF.")
    assert system not in call["argv"]


def test_bad_effort_is_a_config_error(fake_claude):
    runner = FakeRunner()
    with pytest.raises(BackendMisconfigured, match="effort"):
        run(backend(runner, fake_claude, effort="extreme").run(request()))
    assert runner.calls == []


def test_missing_cli_raises_not_installed(tmp_path):
    with pytest.raises(BackendNotInstalled):
        run(backend(FakeRunner(), str(tmp_path / "missing")).run(request()))


# -- output -----------------------------------------------------------------------


def test_success_usage_is_summed_over_model_usage(fake_claude):
    runner = FakeRunner(ok(success_payload()))
    result = run(backend(runner, fake_claude).run(request(allow_web_search=True)))
    assert result.data == {"ticker": "SPY", "ok": True}
    assert result.raw_text == '{"ticker":"SPY","ok":true}'
    assert (result.backend, result.vendor.value) == ("claude_code", "anthropic")
    # 100+50+1000 + 200 input, 20 + 300 output, 0 + 2 searches.
    assert result.usage.input_tokens == 1350
    assert result.usage.output_tokens == 320
    assert result.usage.web_search_requests == 2
    assert result.usage.cost_usd == pytest.approx(0.0125)
    assert result.usage.cost_basis == "estimate"
    assert result.model == "claude-sonnet-5-5"  # the model that wrote most of the output
    assert result.warnings == ["Claude Code does not report which web pages it searched."]


def test_warnings_are_localized(fake_claude):
    runner = FakeRunner(ok(success_payload()))
    b = ClaudeCodeBackend(
        LLMBackendConfig(command=fake_claude), lang="zh", runner=runner, environ=dict(ENVIRON)
    )
    result = run(b.run(request(allow_web_search=True)))
    assert result.warnings == ["Claude Code 不会报告它搜索了哪些网页。"]


def test_result_validates_with_pydantic(fake_claude):
    class Out(Model):
        ticker: str
        ok: bool

    runner = FakeRunner(ok(success_payload()))
    result = run(backend(runner, fake_claude).run(request()))
    assert Out.model_validate(result.data) == Out(ticker="SPY", ok=True)


@pytest.mark.parametrize(
    ("payload", "rc", "stderr", "error", "fragment"),
    [
        (
            {
                "type": "result",
                "subtype": "success",
                "is_error": True,
                "api_error": "no_credential",
                "result": "Not logged in · Please run /login",
            },
            1,
            "",
            BackendNotAuthenticated,
            "no_credential",
        ),
        (
            {
                "is_error": True,
                "api_error_status": 401,
                "result": "Invalid API key · Fix external API key",
            },
            1,
            "",
            BackendNotAuthenticated,
            "401",
        ),
        (
            {"is_error": True, "api_error_status": 429, "result": "rate limited"},
            1,
            "",
            BackendQuotaExceeded,
            "429",
        ),
        (
            {
                "is_error": True,
                "api_error_status": 404,
                "api_error_type": "not_found_error",
                "result": "model not found",
            },
            1,
            '[claude-code:unrecognized_model] {"model":"not-a-model"}',
            BackendMisconfigured,
            "unknown model",
        ),
        (
            {"is_error": True, "api_error_status": 529, "result": "Overloaded"},
            1,
            "",
            BackendFailed,
            "529",
        ),
        # is_error wins even when the exit code says 0 and subtype says success.
        (
            {"subtype": "success", "is_error": True, "result": "something broke"},
            0,
            "",
            BackendFailed,
            "something broke",
        ),
    ],
)
def test_error_mapping(fake_claude, payload, rc, stderr, error, fragment):
    runner = FakeRunner(ok(payload, rc=rc, stderr=stderr))
    with pytest.raises(error, match=fragment):
        run(backend(runner, fake_claude).run(request()))


def test_quota_error_does_not_retry_same():
    assert BackendQuotaExceeded.retry_same is False and InvalidOutput.retry_same is True


def test_missing_structured_output_is_invalid_output(fake_claude):
    payload = success_payload(result="I would rather write prose.")
    del payload["structured_output"]
    runner = FakeRunner(ok(payload))
    with pytest.raises(InvalidOutput) as info:
        run(backend(runner, fake_claude).run(request()))
    assert info.value.raw_text == "I would rather write prose."
    assert info.value.errors == ["$: no structured output was returned"]


def test_cli_giving_up_on_the_schema_is_invalid_output(fake_claude):
    # The CLI's own validate-and-retry loop gave up (subtype name found in the
    # 2.1.346 binary; full payload shape unverified, values made up). The service
    # must get InvalidOutput so it makes its one repair attempt.
    payload = {
        "type": "result",
        "subtype": "error_max_structured_output_retries",
        "is_error": True,
        "result": "",
        "num_turns": 6,
        "total_cost_usd": 0.004,
    }
    with pytest.raises(InvalidOutput) as info:
        run(backend(FakeRunner(ok(payload, rc=1)), fake_claude).run(request()))
    assert info.value.retry_same and info.value.errors == [
        "$: Claude Code gave up returning an object that matches the schema"
    ]


def test_refusal_and_safety_stop(fake_claude):
    refused = success_payload(stop_reason="refusal", result="I can't help with that.")
    with pytest.raises(BackendRefused):
        run(backend(FakeRunner(ok(refused)), fake_claude).run(request()))
    stopped = success_payload(safety_stops=[{"category": "made-up"}])
    del stopped["structured_output"]
    with pytest.raises(BackendRefused, match="safety stop"):
        run(backend(FakeRunner(ok(stopped)), fake_claude).run(request()))


def test_garbage_output_and_flag_errors(fake_claude):
    garbage = CLIResult(1, "not json", "boom ANTHROPIC_API_KEY=sk-ant-api03-fake-key-0000", 0.1)
    with pytest.raises(BackendFailed, match="boom") as info:
        run(backend(FakeRunner(garbage), fake_claude).run(request()))
    assert "exit 1" in str(info.value)
    bad_schema = CLIResult(1, "", "Error: --json-schema is not a valid JSON Schema", 0.1)
    with pytest.raises(BackendMisconfigured, match="schema"):
        run(backend(FakeRunner(bad_schema), fake_claude).run(request()))
    old_cli = CLIResult(1, "", "error: unknown option '--safe-mode'", 0.1)
    with pytest.raises(BackendMisconfigured, match="flag"):
        run(backend(FakeRunner(old_cli), fake_claude).run(request()))


def test_runner_timeout_propagates(fake_claude):
    with pytest.raises(BackendTimeout):
        run(backend(FakeRunner(BackendTimeout("late")), fake_claude).run(request()))


def test_text_before_the_json_line_is_tolerated(fake_claude):
    stdout = "update available\n" + json.dumps(success_payload())
    result = run(backend(FakeRunner(CLIResult(0, stdout, "", 0.1)), fake_claude).run(request()))
    assert result.data == {"ticker": "SPY", "ok": True}


# -- live -------------------------------------------------------------------------


@pytest.mark.live
def test_live_trivial_call():
    """One tiny real call (public ticker); needs a signed-in ``claude``."""
    b = ClaudeCodeBackend(LLMBackendConfig(model="haiku", effort="low"))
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
    assert result.usage.output_tokens and result.usage.cost_basis == "estimate"
