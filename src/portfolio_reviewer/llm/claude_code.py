"""Claude Code CLI backend (``claude -p``) on the user's own subscription login.

Command line, output shape and error shapes are the ones verified live in
research ``llm-backends.md`` section 2 (Claude Code 2.1.346):

* ``--tools ""`` (no tools at all), ``--safe-mode`` (no CLAUDE.md, skills,
  plugins, hooks, user MCP), ``--strict-mcp-config`` (no MCP servers) and
  ``--no-session-persistence``; the working directory is an empty private
  temp directory. Web search is the one tool that can be turned on, and only
  when the request allows it.
* The prompt goes on stdin. The system prompt replaces Claude Code's own.
* The child environment comes from the allow-list in ``llm.cli``. That drops
  ``ANTHROPIC_API_KEY`` / ``ANTHROPIC_AUTH_TOKEN`` (in ``-p`` mode a key always
  wins over the subscription login), ``ANTHROPIC_BASE_URL`` and every
  ``CLAUDE_CODE_*`` variable (``CLAUDE_CODE_SIMPLE=1`` breaks the login).
  ``CLAUDE_CONFIG_DIR`` is passed through: it locates the user's login.
* Output: one JSON object. Branch on ``is_error`` and the exit code, never on
  ``subtype`` (a logged-out run reports ``subtype: "success"``). Usage comes
  from ``modelUsage`` (the top-level ``usage`` covers only the last API
  iteration). ``total_cost_usd`` is a list-price estimate on a subscription.
"""

from __future__ import annotations

import json
import time
from typing import Any

from ..config import LLMBackendConfig
from ..i18n import tr
from .base import (
    BackendFailed,
    BackendMisconfigured,
    BackendNotAuthenticated,
    BackendNotInstalled,
    BackendQuotaExceeded,
    BackendRefused,
    BackendStatus,
    BackendTimeout,
    Capabilities,
    InvalidOutput,
    LLMRequest,
    LLMResult,
    Usage,
    Vendor,
)
from .cli import (
    CLIResult,
    CLIRunner,
    build_env,
    first_line,
    private_workdir,
    resolve_command,
    run_cli,
    run_status_command,
    tail,
)
from .schema import schema_text

# The CLI alias of the mid-tier model. A review sends several large fact sheets;
# the CLI's own default can be the most expensive model the plan offers.
DEFAULT_MODEL = "sonnet"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
# Variables copied from the parent in addition to the base allow-list.
ENV_PASSTHROUGH = ("CLAUDE_CONFIG_DIR",)
# A system prompt longer than this is sent at the top of stdin instead of as an
# argument: Linux limits one argv string to 128 KiB, Windows a whole command
# line to 32,767 characters.
MAX_SYSTEM_PROMPT_ARG_CHARS = 24_000

MESSAGES = {
    "not_found": {
        "en": "Claude Code is not installed (no 'claude' command found).",
        "zh": "未安装 Claude Code（找不到 claude 命令）。",
    },
    "not_found_path": {
        "en": "Claude Code was not found at the configured path.",
        "zh": "在设置的路径下找不到 Claude Code。",
    },
    "logged_in": {
        "en": "Signed in ({method}{plan}).",
        "zh": "已登录（{method}{plan}）。",
    },
    "logged_out": {
        "en": "Not signed in. Run 'claude' in a terminal and sign in with /login.",
        "zh": "未登录。请在终端运行 claude，并用 /login 登录。",
    },
    "status_unknown": {
        "en": "Could not read the sign-in status ({reason}).",
        "zh": "无法读取登录状态（{reason}）。",
    },
    "stdin_cut": {
        "en": "Claude Code stopped reading the prompt before its end.",
        "zh": "Claude Code 没有读完整个提示词。",
    },
    "no_web_sources": {
        "en": "Claude Code does not report which web pages it searched.",
        "zh": "Claude Code 不会报告它搜索了哪些网页。",
    },
    "api_key_mode": {
        "en": "Claude Code reports an API key login; this app runs it on the subscription "
        "login only, because it removes API keys from the environment.",
        "zh": "Claude Code 显示的是 API key 登录；本应用会从环境中去掉 API key，只使用订阅登录。",
    },
}


class ClaudeCodeBackend:
    name = "claude_code"
    efforts = EFFORTS  # values ``LLMRequest.effort`` may take here
    vendor = Vendor.ANTHROPIC
    capabilities = Capabilities(
        schema_enforcement="validated_retry",
        web_search=True,
        reports_tokens=True,
        reports_cost="estimate",
        model_selection=True,
    )
    default_command = "claude"

    def __init__(
        self,
        config: LLMBackendConfig | None = None,
        *,
        lang: str = "en",
        runner: CLIRunner = run_cli,
        environ: dict[str, str] | None = None,
    ):
        self.config = config or LLMBackendConfig()
        self.lang = lang
        self._runner = runner
        self._environ = environ  # None = os.environ; tests pass a fixed mapping

    # -- status ------------------------------------------------------------

    def _command(self) -> str | None:
        return resolve_command(self.config.command, self.default_command)

    def _env(self) -> dict[str, str]:
        return build_env(ENV_PASSTHROUGH, source=self._environ)

    async def status(self) -> BackendStatus:
        """``claude --version`` and ``claude auth status``; spends no tokens.

        ``auth status`` prints the account e-mail and organization; only
        ``loggedIn``, ``authMethod`` and ``subscriptionType`` are read from it.
        """
        cmd = self._command()
        if cmd is None:
            key = "not_found_path" if self.config.command.strip() else "not_found"
            return BackendStatus(
                installed=False, authenticated=None, detail=tr(MESSAGES[key], self.lang)
            )
        env = self._env()
        version: str | None = None
        try:
            ver = await run_status_command([cmd, "--version"], env=env, runner=self._runner)
            if ver.returncode == 0:
                version = first_line(ver.stdout).split(" ")[0] or None
            auth = await run_status_command([cmd, "auth", "status"], env=env, runner=self._runner)
        except BackendNotInstalled:
            return BackendStatus(
                installed=False, authenticated=None, detail=tr(MESSAGES["not_found"], self.lang)
            )
        except (BackendFailed, BackendTimeout) as exc:
            reason = type(exc).__name__
            return BackendStatus(
                installed=True,
                authenticated=None,
                version=version,
                detail=tr(MESSAGES["status_unknown"], self.lang, reason=reason),
            )
        return _auth_status(auth, version, self.lang)

    # -- run ---------------------------------------------------------------

    def build_argv(self, cmd: str, request: LLMRequest) -> tuple[list[str], str]:
        """Argument list and stdin text for one call."""
        model = request.model or self.config.model or DEFAULT_MODEL
        effort = request.effort or self.config.effort or None
        if effort is not None and effort not in EFFORTS:
            raise BackendMisconfigured(
                f"claude_code: effort must be one of {', '.join(EFFORTS)}, got {effort!r}"
            )
        stdin = request.user_prompt
        system = request.system_prompt
        if len(system) > MAX_SYSTEM_PROMPT_ARG_CHARS:
            stdin = f"{system}\n\n---\n\n{request.user_prompt}"
            system = "Follow the instructions at the start of the user's message."
        argv = [
            cmd,
            "-p",
            "--output-format",
            "json",
            "--json-schema",
            schema_text(request.json_schema),
            "--system-prompt",
            system,
            "--strict-mcp-config",
            "--safe-mode",
            "--no-session-persistence",
            "--disable-slash-commands",
            "--permission-mode",
            "dontAsk",
        ]
        if request.allow_web_search:
            argv += ["--tools", "WebSearch", "--allowedTools", "WebSearch"]
        else:
            argv += ["--tools", ""]
        if model:
            argv += ["--model", model]
        if effort:
            argv += ["--effort", effort]
        return argv, stdin

    async def run(self, request: LLMRequest) -> LLMResult:
        cmd = self._command()
        if cmd is None:
            raise BackendNotInstalled(tr(MESSAGES["not_found"], self.lang))
        argv, stdin = self.build_argv(cmd, request)
        started = time.monotonic()
        with private_workdir() as wd:
            result = await self._runner(
                argv,
                cwd=wd,
                env=self._env(),
                stdin=stdin,
                timeout_s=request.timeout_s,
                label="claude",
            )
        return parse_result(result, request, time.monotonic() - started, self.lang)


def _auth_status(auth: CLIResult, version: str | None, lang: str) -> BackendStatus:
    try:
        payload = json.loads(auth.stdout)
    except json.JSONDecodeError:
        payload = None
    if not isinstance(payload, dict):
        if auth.returncode != 0:
            return BackendStatus(True, False, version, tr(MESSAGES["logged_out"], lang))
        return BackendStatus(
            True, None, version, tr(MESSAGES["status_unknown"], lang, reason="unreadable output")
        )
    if auth.returncode != 0 or payload.get("loggedIn") is not True:
        return BackendStatus(True, False, version, tr(MESSAGES["logged_out"], lang))
    method = str(payload.get("authMethod") or "unknown")
    plan = payload.get("subscriptionType")
    detail = tr(MESSAGES["logged_in"], lang, method=method, plan=f", {plan}" if plan else "")
    if payload.get("apiKeySource"):
        detail += " " + tr(MESSAGES["api_key_mode"], lang)
    return BackendStatus(True, True, version, detail)


# -- output parsing ------------------------------------------------------------


def _load_json_object(stdout: str) -> dict[str, Any] | None:
    text = stdout.strip()
    if not text:
        return None
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = None
        # Defensive: if anything was printed before the result, use the last
        # line that is a JSON object.
        for line in reversed(text.splitlines()):
            try:
                candidate = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict):
                value = candidate
                break
    return value if isinstance(value, dict) else None


def _int(value: Any) -> int:
    return int(value) if isinstance(value, int | float) and not isinstance(value, bool) else 0


def _usage(payload: dict[str, Any]) -> tuple[Usage, str | None]:
    model_usage = payload.get("modelUsage")
    usage = Usage(cost_basis="none")
    model: str | None = None
    if isinstance(model_usage, dict) and model_usage:
        inp = out = searches = 0
        best = -1
        for name, entry in model_usage.items():
            if not isinstance(entry, dict):
                continue
            inp += (
                _int(entry.get("inputTokens"))
                + _int(entry.get("cacheReadInputTokens"))
                + _int(entry.get("cacheCreationInputTokens"))
            )
            produced = _int(entry.get("outputTokens"))
            out += produced
            searches += _int(entry.get("webSearchRequests"))
            if produced > best:
                best, model = produced, str(name)
        usage.input_tokens, usage.output_tokens, usage.web_search_requests = inp, out, searches
    elif isinstance(payload.get("usage"), dict):
        top = payload["usage"]
        usage.input_tokens = (
            _int(top.get("input_tokens"))
            + _int(top.get("cache_read_input_tokens"))
            + _int(top.get("cache_creation_input_tokens"))
        )
        usage.output_tokens = _int(top.get("output_tokens"))
        server = top.get("server_tool_use")
        if isinstance(server, dict):
            usage.web_search_requests = _int(server.get("web_search_requests"))
    cost = payload.get("total_cost_usd")
    if isinstance(cost, int | float) and not isinstance(cost, bool) and cost == cost and cost >= 0:
        usage.cost_usd = float(cost)
        # On a subscription the figure is a list-price estimate ("costBasis": "list"),
        # not a charge. API keys are removed from the environment, so it always is.
        usage.cost_basis = "estimate"
    return usage, model


def _error_text(payload: dict[str, Any] | None, result: CLIResult) -> str:
    parts = []
    if payload:
        for key in ("api_error", "api_error_type", "api_error_status", "subtype"):
            if payload.get(key) not in (None, ""):
                parts.append(f"{key}={payload[key]}")
        if isinstance(payload.get("result"), str) and payload["result"].strip():
            parts.append(tail(payload["result"], 300))
    if result.stderr.strip():
        parts.append("stderr: " + tail(result.stderr, 500))
    parts.append(f"exit {result.returncode}")
    return "; ".join(parts)


def _classify_error(payload: dict[str, Any] | None, result: CLIResult) -> Exception:
    """Map a failed run to an ``LLMError`` subclass."""
    detail = _error_text(payload, result)
    stderr = result.stderr
    if "--json-schema is not a valid JSON Schema" in stderr:
        return BackendMisconfigured(f"claude_code rejected the schema: {detail}")
    if "unrecognized_model" in stderr:
        return BackendMisconfigured(f"claude_code: unknown model ({detail})")
    if payload is None:
        if "unknown option" in stderr.lower() or "error: option" in stderr.lower():
            # A flag this app relies on is missing: an old or changed CLI.
            return BackendMisconfigured(f"claude_code rejected a command-line flag: {detail}")
        return BackendFailed(f"claude_code failed: {detail}")
    api_error = str(payload.get("api_error") or "")
    status = payload.get("api_error_status")
    status = status if isinstance(status, int) else None
    error_type = str(payload.get("api_error_type") or "")
    text = str(payload.get("result") or "").lower()
    if api_error in ("no_credential", "invalid_credential") or status in (401, 403):
        return BackendNotAuthenticated(f"claude_code is not signed in: {detail}")
    if status == 429 or "rate_limit" in error_type or "usage limit" in text or "rate limit" in text:
        # 429 / plan limits: shape not verified live; matched on status and wording.
        return BackendQuotaExceeded(f"claude_code hit a usage limit: {detail}")
    if status == 404 or error_type == "not_found_error":
        return BackendMisconfigured(f"claude_code: unknown model ({detail})")
    if status == 400 or error_type == "invalid_request_error":
        return BackendMisconfigured(f"claude_code: request rejected ({detail})")
    if payload.get("stop_reason") == "refusal":
        return BackendRefused(f"claude_code: the model declined to answer ({detail})")
    subtype = str(payload.get("subtype") or "")
    if "structured_output" in subtype:
        # ``error_max_structured_output_retries``: the CLI's own validate-and-retry
        # loop gave up. That is an invalid answer, which earns one repair attempt.
        raw = payload.get("result")
        return InvalidOutput(
            f"claude_code gave up on the schema ({detail})",
            raw_text=raw if isinstance(raw, str) else "",
            errors=["$: Claude Code gave up returning an object that matches the schema"],
        )
    if "budget" in subtype:
        return BackendQuotaExceeded(f"claude_code stopped at its spend cap: {detail}")
    return BackendFailed(f"claude_code failed: {detail}")


def parse_result(
    result: CLIResult, request: LLMRequest, duration_s: float, lang: str = "en"
) -> LLMResult:
    """Turn one ``claude -p --output-format json`` run into an ``LLMResult``
    (warnings in ``lang``)."""
    payload = _load_json_object(result.stdout)
    if payload is None or payload.get("is_error") is True or result.returncode != 0:
        raise _classify_error(payload, result)
    raw = payload.get("result")
    raw_text = raw if isinstance(raw, str) else ""
    if payload.get("stop_reason") == "refusal":
        raise BackendRefused(f"claude_code: the model declined to answer ({tail(raw_text, 300)})")
    data = payload.get("structured_output")
    if not isinstance(data, dict) and payload.get("safety_stops"):
        # Field seen live (empty) on 2026-12-12; its non-empty shape is not
        # verified. No object plus a recorded safety stop is treated as a refusal.
        raise BackendRefused(f"claude_code: the run ended on a safety stop ({tail(raw_text, 300)})")
    if not isinstance(data, dict):
        # The CLI gave up on the schema: the field is absent (research 2.2).
        raise InvalidOutput(
            "claude_code returned no structured_output",
            raw_text=raw_text,
            errors=["$: no structured output was returned"],
        )
    usage, model = _usage(payload)
    warnings: list[str] = []
    if not result.stdin_complete:
        warnings.append(tr(MESSAGES["stdin_cut"], lang))
    if usage.web_search_requests and request.allow_web_search:
        warnings.append(tr(MESSAGES["no_web_sources"], lang))
    return LLMResult(
        data=data,
        raw_text=json.dumps(data, ensure_ascii=False) if not raw_text else raw_text,
        backend=ClaudeCodeBackend.name,
        vendor=Vendor.ANTHROPIC,
        model=model or request.model,
        usage=usage,
        duration_s=duration_s,
        warnings=warnings,
    )
