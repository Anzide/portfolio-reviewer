"""OpenAI Codex CLI backend (``codex exec``) on the user's own Codex login.

Command line, output shape and error shapes are the ones verified live in
research ``llm-backends.md`` section 3 (codex-cli 0.172.0) and re-checked on
2026-12-12 while this module was written:

* ``--ignore-user-config`` (no ``config.toml``: no notify hook, default model,
  sandbox mode or plugins from the user's file), ``--ignore-rules``,
  ``--ephemeral`` (no session files), ``-s read-only``,
  ``--skip-git-repo-check`` and an empty private working directory.
* Every feature that gives the model a tool is turned off with ``--disable``.
  ``shell_tool`` is required: with it on, the model read a file outside the
  working directory through a login shell. What stays is decided by the
  model catalog, not by feature flags: for the current models
  (``tool_mode: code_mode_only``, ``multi_agent_version: v2``) Codex 0.172.0
  still offers the code-mode ``exec`` tool, ``wait``, the ask-the-user tools
  and the ``collaboration`` namespace (``spawn_agent`` and friends), plus two
  developer messages about working as a team of agents (``codex debug
  prompt-input``, 2026-12-13; no ``-c`` key removed them). With
  ``code_mode_host`` off a call to ``exec`` fails ("code-mode host is
  disabled", seen live), so nothing can touch the disk or the network. A
  sub-agent would get the same empty tool set and sandbox; it only costs
  tokens. A trivial call took about 8.9k input tokens (13k with only the
  first eleven features off).
* The context Codex adds by itself (the user's skill list with home-folder
  paths, shell sandbox instructions, app and collaboration instructions, an
  environment block with working directory, date and time zone) is switched
  off with ``-c`` overrides (``CONFIG_OVERRIDES``).
* Web search is ``-c web_search="disabled"`` unless the request allows it
  (``"live"``). Codex's own default is ``"cached"``, which still searches.
* The system prompt is written to a private file passed as
  ``model_instructions_file``; it replaces Codex's built-in coding-agent
  instructions. The user prompt goes on stdin (``-``).
* The schema is written to a private file for ``--output-schema``. OpenAI
  enforces it in strict mode (constrained decoding); a schema that breaks the
  strict rules fails before generation with ``invalid_json_schema``.
* Output: ``--json`` JSONL on stdout. The answer is the last ``agent_message``
  item; usage is ``turn.completed.usage`` (tokens only, no cost); web searches
  are ``web_search`` items with ``results[].url``.

Not removable by any flag (research 3.5, read from the 0.172.0 source): the
global ``$CODEX_HOME/AGENTS.override.md`` / ``AGENTS.md`` is always sent with
the request. ``status()`` and every result say so when such a file is not
empty.

The child environment comes from the allow-list in ``llm.cli``, which drops
``OPENAI_API_KEY`` and ``CODEX_API_KEY`` (either would silently switch the
call to API billing). ``CODEX_HOME`` is passed through: it locates the login.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import LLMBackendConfig
from ..i18n import Text, tr
from .base import (
    BackendFailed,
    BackendMisconfigured,
    BackendNotAuthenticated,
    BackendNotInstalled,
    BackendQuotaExceeded,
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
    write_private,
)
from .schema import schema_text

log = logging.getLogger(__name__)

# ``ultra`` exists too, but it delegates to sub-agents ("automatic task
# delegation"), which this app never wants.
EFFORTS = ("low", "medium", "high", "xhigh", "max")
ENV_PASSTHROUGH = ("CODEX_HOME",)
# Features that give the model a tool or load user state. All exist in
# codex-cli 0.172.0; an unknown name is a hard error ("Unknown feature flag"),
# which ``_classify_error`` reports as a configuration problem. On 2026-12-13,
# with only the first eleven off, the model still listed code-mode exec,
# sub-agent, goal, sleep and ask-the-user tools (13k input tokens for a
# trivial prompt); the rest of the list removes those.
DISABLED_FEATURES = (
    "shell_tool",
    "unified_exec",
    "view_image",
    "image_generation",
    "browser_use",
    "computer_use",
    "apps",
    "plugins",
    "multi_agent",
    "hooks",
    "memories",
    "multi_agent_v2",
    "code_mode_host",
    "sleep_tool",
    "goals",
    "send_message_to_user_async",
    "default_mode_request_user_input",
    "skill_search",
    "tool_suggest",
    "in_app_browser",
)
# Context Codex adds to every request on its own (checked with
# ``codex debug prompt-input``, which makes no model call): the list of the
# user's local skills with their home-folder paths, sandbox and approval
# instructions written for shell use, app and collaboration-mode instructions,
# and an environment block with the working directory, time zone and date.
# None of it helps a tool-less call and the skill list is personal, so all of
# it is switched off. With these set, the request carries the system prompt
# file, the global AGENTS.md (which cannot be removed), the prompt, and the
# tool descriptions and multi-agent messages the model catalog adds (see the
# module docstring). Checked with an empty CODEX_HOME: ``prompt-input`` loads
# the user's config.toml, and a model there that no longer exists hides
# everything but the prompt, which is what an earlier check saw.
CONFIG_OVERRIDES = (
    "skills.include_instructions=false",
    "include_permissions_instructions=false",
    "include_apps_instructions=false",
    "include_collaboration_mode_instructions=false",
    "include_environment_context=false",
)
# A positive sign-in check is trusted this long before ``run()`` checks again.
# An unauthenticated run costs about 20 s of 401 retries (research 3.4).
AUTH_CACHE_S = 600.0

MESSAGES: dict[str, Text] = {
    "not_found": {
        "en": "The Codex CLI is not installed (no 'codex' command found).",
        "zh": "未安装 Codex CLI（找不到 codex 命令）。",
    },
    "not_found_path": {
        "en": "The Codex CLI was not found at the configured path.",
        "zh": "在设置的路径下找不到 Codex CLI。",
    },
    "logged_in": {
        "en": "Signed in ({method}).",
        "zh": "已登录（{method}）。",
    },
    "logged_out": {
        "en": "Not signed in. Run 'codex login' in a terminal.",
        "zh": "未登录。请在终端运行 codex login。",
    },
    "status_unknown": {
        "en": "Could not read the sign-in status ({reason}).",
        "zh": "无法读取登录状态（{reason}）。",
    },
    "model_unavailable": {
        "en": "The configured model '{model}' is not offered to this Codex login. "
        "Choose one of: {choices}.",
        "zh": "设置的模型“{model}”不适用于当前的 Codex 登录。可选：{choices}。",
    },
    "global_instructions": {
        "en": "Codex also sends your global instructions file ({path}) with every request; "
        "no option turns this off.",
        "zh": "Codex 每次请求都会附带你的全局指令文件（{path}），无法关闭。",
    },
    "stdin_cut": {
        "en": "Codex stopped reading the prompt before its end.",
        "zh": "Codex 没有读完整个提示词。",
    },
    "searched_anyway": {
        "en": "Codex searched the web although web search was off for this request.",
        "zh": "这次请求关闭了网络搜索，但 Codex 仍然进行了搜索。",
    },
}
PRIVACY_NOTICE: Text = {
    "en": "Prompts go to OpenAI under your Codex login. Codex also adds your global "
    "~/.codex/AGENTS.md to every request.",
    "zh": "提示词会通过你的 Codex 登录发送给 OpenAI。Codex 还会在每次请求中附带全局的 "
    "~/.codex/AGENTS.md。",
}


@dataclass(frozen=True)
class ModelChoice:
    """One model a backend offers, for the settings page's model picker."""

    slug: str
    label: str
    efforts: tuple[str, ...] = ()  # reasoning levels the model accepts; empty = unknown
    default_effort: str | None = None


@dataclass
class _Stream:
    """What one ``codex exec --json`` run printed, by event type."""

    thread_id: str | None = None
    message: str | None = None
    failed: str | None = None
    errors: list[str] = field(default_factory=list)
    web_searches: int = 0
    web_sources: list[str] = field(default_factory=list)
    input_tokens: int | None = None
    output_tokens: int | None = None
    other_lines: list[str] = field(default_factory=list)


class CodexBackend:
    name = "codex"
    efforts = EFFORTS  # values ``LLMRequest.effort`` may take here
    vendor = Vendor.OPENAI
    capabilities = Capabilities(
        schema_enforcement="constrained",
        web_search=True,
        reports_tokens=True,
        reports_cost="none",
        model_selection=True,
    )
    default_command = "codex"
    privacy_notice = PRIVACY_NOTICE

    def __init__(
        self,
        config: LLMBackendConfig | None = None,
        *,
        lang: str = "en",
        runner: CLIRunner = run_cli,
        environ: Mapping[str, str] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.config = config or LLMBackendConfig()
        self.lang = lang
        self._runner = runner
        self._environ = environ  # None = os.environ; tests pass a fixed mapping
        self._clock = clock
        self._signed_in_until = float("-inf")

    # -- environment ---------------------------------------------------------

    def _command(self) -> str | None:
        return resolve_command(self.config.command, self.default_command)

    def _source_env(self) -> Mapping[str, str]:
        return os.environ if self._environ is None else self._environ

    def _env(self) -> dict[str, str]:
        return build_env(ENV_PASSTHROUGH, source=self._environ)

    def codex_home(self) -> Path:
        """``$CODEX_HOME``, default ``~/.codex`` (where the login and model list live)."""
        env = self._source_env()
        configured = env.get("CODEX_HOME", "").strip()
        if configured:
            return Path(configured).expanduser()
        home = env.get("HOME") or env.get("USERPROFILE")
        return (Path(home) if home else Path.home()) / ".codex"

    def global_instructions_file(self) -> Path | None:
        """The global instructions file Codex adds to every request, if it has content.

        Codex reads ``AGENTS.override.md`` first and falls back to ``AGENTS.md``
        (research 3.5)."""
        home = self.codex_home()
        for name in ("AGENTS.override.md", "AGENTS.md"):
            path = home / name
            try:
                if path.is_file() and path.stat().st_size > 0:
                    return path
            except OSError:
                continue
        return None

    # -- models ------------------------------------------------------------------

    async def available_models(self) -> list[ModelChoice]:
        """Models offered to this login, from Codex's own cache
        (``$CODEX_HOME/models_cache.json``, ``visibility == "list"``). Empty when
        the cache is missing or unreadable. Reads a file only; no network."""
        return self._cached_models() or []

    def _cached_models(self) -> list[ModelChoice] | None:
        """``None`` when the cache cannot be read (then nothing is validated)."""
        path = self.codex_home() / "models_cache.json"
        try:
            payload = json.loads(path.read_text("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None
        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, list):
            return None
        out: list[ModelChoice] = []
        for entry in models:
            if not isinstance(entry, dict) or entry.get("visibility") != "list":
                continue
            slug = entry.get("slug")
            if not isinstance(slug, str) or not slug:
                continue
            levels = entry.get("supported_reasoning_levels")
            efforts = tuple(
                str(level["effort"])
                for level in (levels if isinstance(levels, list) else [])
                if isinstance(level, dict) and isinstance(level.get("effort"), str)
            )
            default = entry.get("default_reasoning_level")
            out.append(
                ModelChoice(
                    slug=slug,
                    label=str(entry.get("display_name") or slug),
                    efforts=efforts,
                    default_effort=default if isinstance(default, str) else None,
                )
            )
        return out

    def _check_model(self, model: str | None, effort: str | None) -> None:
        """Raise ``BackendMisconfigured`` for a model or effort that cannot work,
        before any token is spent."""
        if effort is not None and effort not in EFFORTS:
            raise BackendMisconfigured(
                f"codex: effort must be one of {', '.join(EFFORTS)}, got {effort!r}"
            )
        if model is None:
            return
        choices = self._cached_models()
        if not choices:
            return  # no readable cache: Codex itself reports an unknown model
        by_slug = {c.slug: c for c in choices}
        choice = by_slug.get(model)
        if choice is None:
            raise BackendMisconfigured(
                tr(
                    MESSAGES["model_unavailable"],
                    self.lang,
                    model=model,
                    choices=", ".join(c.slug for c in choices),
                )
            )
        if effort is not None and choice.efforts and effort not in choice.efforts:
            raise BackendMisconfigured(
                f"codex: model {model!r} accepts effort {', '.join(choice.efforts)}, got {effort!r}"
            )

    # -- status ------------------------------------------------------------

    async def status(self) -> BackendStatus:
        """``codex --version`` and ``codex login status``; spends no tokens.

        ``login status`` prints the sign-in method on stderr (exit 0) or
        ``Not logged in`` (exit 1). Its text is never copied into ``detail``.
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
                version = _version(ver.stdout or ver.stderr)
            auth = await run_status_command([cmd, "login", "status"], env=env, runner=self._runner)
        except BackendNotInstalled:
            return BackendStatus(
                installed=False, authenticated=None, detail=tr(MESSAGES["not_found"], self.lang)
            )
        except (BackendFailed, BackendTimeout) as exc:
            return BackendStatus(
                installed=True,
                authenticated=None,
                version=version,
                detail=tr(MESSAGES["status_unknown"], self.lang, reason=type(exc).__name__),
            )
        signed_in = _login_state(auth)
        if signed_in is None:
            return BackendStatus(
                True,
                None,
                version,
                tr(MESSAGES["status_unknown"], self.lang, reason="unreadable output"),
            )
        if not signed_in:
            self._signed_in_until = float("-inf")
            return BackendStatus(True, False, version, tr(MESSAGES["logged_out"], self.lang))
        self._signed_in_until = self._clock() + AUTH_CACHE_S
        text = f"{auth.stdout}\n{auth.stderr}".lower()
        method = "API key" if "api key" in text else "ChatGPT" if "chatgpt" in text else "unknown"
        parts = [tr(MESSAGES["logged_in"], self.lang, method=method)]
        model = self.config.model.strip() or None
        if model is not None:
            try:
                self._check_model(model, None)
            except BackendMisconfigured:
                choices = ", ".join(c.slug for c in self._cached_models() or [])
                parts.append(
                    tr(MESSAGES["model_unavailable"], self.lang, model=model, choices=choices)
                )
        instructions = self.global_instructions_file()
        if instructions is not None:
            parts.append(
                tr(MESSAGES["global_instructions"], self.lang, path=_display_path(instructions))
            )
        return BackendStatus(True, True, version, " ".join(parts))

    async def _ensure_signed_in(self, cmd: str, env: Mapping[str, str]) -> None:
        """Pre-flight ``codex login status`` (no tokens), at most every
        ``AUTH_CACHE_S``. A signed-out run would retry 401s for about 20 s."""
        if self._clock() < self._signed_in_until:
            return
        try:
            auth = await run_status_command([cmd, "login", "status"], env=env, runner=self._runner)
        except (BackendFailed, BackendTimeout) as exc:
            # The check itself failed; the call may still work, and a signed-out
            # call fails with a clear 401 that ``_classify_error`` maps.
            log.warning("codex login status failed (%s); calling anyway", type(exc).__name__)
            return
        if _login_state(auth) is False:
            raise BackendNotAuthenticated(tr(MESSAGES["logged_out"], self.lang))
        if _login_state(auth) is True:
            self._signed_in_until = self._clock() + AUTH_CACHE_S

    # -- run ---------------------------------------------------------------

    def build_argv(
        self,
        cmd: str,
        request: LLMRequest,
        *,
        workdir: Path,
        schema_path: Path,
        instructions_path: Path,
    ) -> tuple[list[str], str]:
        """Argument list and stdin text for one call. The two files must already
        hold the schema and the system prompt."""
        model = request.model or self.config.model.strip() or None
        effort = request.effort or self.config.effort.strip() or None
        argv = [
            cmd,
            "exec",
            "--ignore-user-config",
            "--ignore-rules",
            "--ephemeral",
            "--skip-git-repo-check",
            "-s",
            "read-only",
            "-C",
            str(workdir),
            "-c",
            f"model_instructions_file={toml_string(str(instructions_path))}",
            "-c",
            f'web_search="{"live" if request.allow_web_search else "disabled"}"',
        ]
        for override in CONFIG_OVERRIDES:
            argv += ["-c", override]
        for feature in DISABLED_FEATURES:
            argv += ["--disable", feature]
        argv += ["--output-schema", str(schema_path), "--json", "--color", "never"]
        if model:
            argv += ["-m", model]
        if effort:
            argv += ["-c", f"model_reasoning_effort={toml_string(effort)}"]
        argv.append("-")  # the prompt comes from stdin
        return argv, request.user_prompt

    async def run(self, request: LLMRequest) -> LLMResult:
        cmd = self._command()
        if cmd is None:
            raise BackendNotInstalled(tr(MESSAGES["not_found"], self.lang))
        model = request.model or self.config.model.strip() or None
        effort = request.effort or self.config.effort.strip() or None
        self._check_model(model, effort)
        env = self._env()
        await self._ensure_signed_in(cmd, env)
        started = time.monotonic()
        with private_workdir() as wd:
            # The files sit next to the empty working root; Codex reads them
            # itself, the model has no tool that could.
            files = wd / "in"
            root = wd / "root"
            files.mkdir(mode=0o700)
            root.mkdir(mode=0o700)
            schema_path = write_private(files, "schema.json", schema_text(request.json_schema))
            instructions_path = write_private(files, "instructions.md", request.system_prompt)
            argv, stdin = self.build_argv(
                cmd,
                request,
                workdir=root,
                schema_path=schema_path,
                instructions_path=instructions_path,
            )
            result = await self._runner(
                argv,
                cwd=root,
                env=env,
                stdin=stdin,
                timeout_s=request.timeout_s,
                label="codex",
            )
        try:
            return parse_result(
                result,
                request,
                time.monotonic() - started,
                lang=self.lang,
                model=model,
                global_instructions=self.global_instructions_file(),
            )
        except BackendNotAuthenticated:
            self._signed_in_until = float("-inf")
            raise


# -- helpers -------------------------------------------------------------------


def toml_string(value: str) -> str:
    """``value`` as a TOML basic string (for ``-c key=value``)."""
    out = ['"']
    for ch in value:
        code = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\r":
            out.append("\\r")
        elif code < 0x20 or code == 0x7F:
            out.append(f"\\u{code:04X}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _version(text: str) -> str | None:
    """``codex-cli 0.172.0`` -> ``0.172.0``."""
    line = first_line(text)
    match = re.search(r"\d+(?:\.\d+)+\S*", line)
    return match.group(0) if match else (line or None)


def _login_state(auth: CLIResult) -> bool | None:
    """True / False from ``codex login status``; None when it cannot be told."""
    text = f"{auth.stdout}\n{auth.stderr}".lower()
    if "not logged in" in text:
        return False
    if auth.returncode == 0 and "logged in" in text:
        return True
    # Anything else (for example a broken config.toml, which ``login status``
    # reads) does not say whether the login is there.
    return None


def _display_path(path: Path) -> str:
    """``~/...`` form, so the user's name is not spelled out."""
    try:
        return "~/" + path.relative_to(Path.home()).as_posix()
    except ValueError:
        return str(path)


def _int(value: Any) -> int:
    return int(value) if isinstance(value, int | float) and not isinstance(value, bool) else 0


def _read_stream(stdout: str) -> _Stream:
    stream = _Stream()
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            stream.other_lines.append(line)
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kind == "thread.started" and isinstance(event.get("thread_id"), str):
            stream.thread_id = event["thread_id"]
        elif kind == "item.completed" and isinstance(event.get("item"), dict):
            item = event["item"]
            item_type = item.get("type")
            if item_type == "agent_message" and isinstance(item.get("text"), str):
                stream.message = item["text"]
            elif item_type == "web_search":
                stream.web_searches += 1
                for hit in item.get("results") or []:
                    url = hit.get("url") if isinstance(hit, dict) else None
                    if isinstance(url, str) and url and url not in stream.web_sources:
                        stream.web_sources.append(url)
            elif item_type == "error" and isinstance(item.get("message"), str):
                stream.errors.append(item["message"])
        elif kind == "error" and isinstance(event.get("message"), str):
            stream.errors.append(event["message"])
        elif kind == "turn.completed" and isinstance(event.get("usage"), dict):
            usage = event["usage"]
            # ``input_tokens`` already includes ``cached_input_tokens`` and
            # ``output_tokens`` includes reasoning tokens (OpenAI convention).
            stream.input_tokens = (stream.input_tokens or 0) + _int(usage.get("input_tokens"))
            stream.output_tokens = (stream.output_tokens or 0) + _int(usage.get("output_tokens"))
        elif kind == "turn.failed":
            error = event.get("error")
            message = error.get("message") if isinstance(error, dict) else error
            stream.failed = str(message) if message is not None else "turn failed"
    return stream


def _api_error(message: str) -> dict[str, Any] | None:
    """The OpenAI error object when ``message`` is a JSON error envelope."""
    try:
        payload = json.loads(message)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    inner = payload.get("error")
    if isinstance(inner, dict):
        return {**inner, "status": payload.get("status")}
    return payload


def _error_text(stream: _Stream, result: CLIResult) -> str:
    parts: list[str] = []
    if stream.failed:
        api = _api_error(stream.failed)
        if api and isinstance(api.get("message"), str):
            code = api.get("code") or api.get("type")
            parts.append(f"{code}: {tail(api['message'], 400)}" if code else tail(api["message"]))
        else:
            parts.append(tail(stream.failed, 400))
    elif stream.errors:
        parts.append(tail(stream.errors[-1], 400))
    if result.stderr.strip():
        parts.append("stderr: " + tail(result.stderr, 500))
    elif stream.other_lines:
        parts.append(tail("\n".join(stream.other_lines), 300))
    parts.append(f"exit {result.returncode}")
    return "; ".join(parts)


_QUOTA = re.compile(
    r"\b429\b|rate.?limit|usage limit|insufficient_quota|quota|too many requests", re.IGNORECASE
)
_CONTEXT = re.compile(
    r"context_length_exceeded|exceeds the context window|maximum context length|"
    r"ran out of room in the model's context window",
    re.IGNORECASE,
)
_AUTH = re.compile(
    r"\b401\b|unauthorized|not logged in|invalid_api_key|incorrect api key|"
    r"token (?:is )?expired|refresh token|please (?:log|sign) ?in",
    re.IGNORECASE,
)


def _classify_error(stream: _Stream, result: CLIResult) -> Exception:
    """Map a failed run to an ``LLMError`` subclass."""
    detail = _error_text(stream, result)
    texts = [m for m in (stream.failed, *stream.errors, result.stderr) if m]
    combined = "\n".join(texts)
    api = _api_error(stream.failed) if stream.failed else None
    code = str((api or {}).get("code") or "")
    status = (api or {}).get("status")
    if code == "invalid_json_schema" or "Invalid schema for response_format" in combined:
        return BackendMisconfigured(f"codex rejected the schema: {detail}")
    if "not supported when using Codex with a ChatGPT account" in combined or code in (
        "model_not_found",
        "unsupported_model",
    ):
        # Verified live for an unknown slug on a ChatGPT login: a config error,
        # never retried and never hidden by a fail-over.
        return BackendMisconfigured(f"codex: model not available to this login ({detail})")
    if "Unknown feature flag" in combined or re.search(
        r"unexpected argument|unrecognized (?:option|argument|subcommand)|"
        r"invalid value '.*' for '--",
        result.stderr,
        re.IGNORECASE,
    ):
        # A flag this app relies on is missing: an old or changed CLI.
        return BackendMisconfigured(f"codex rejected a command-line flag: {detail}")
    if code == "context_length_exceeded" or _CONTEXT.search(combined):
        # The prompt does not fit this model; a backend with a larger window
        # may still answer, so this fails over instead of stopping the review.
        return BackendFailed(f"codex: the prompt is too long for this model ({detail})")
    if status == 401 or _AUTH.search(combined):
        return BackendNotAuthenticated(f"codex is not signed in: {detail}")
    if status == 429 or _QUOTA.search(combined):
        # Shape of a plan-limit error is not verified live; matched on wording.
        return BackendQuotaExceeded(f"codex hit a usage limit: {detail}")
    if status == 400 or code == "invalid_request_error":
        return BackendMisconfigured(f"codex: request rejected ({detail})")
    return BackendFailed(f"codex failed: {detail}")


def _parse_message(text: str) -> Any:
    """The final message as JSON; tolerates one surrounding Markdown fence."""
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, re.DOTALL)
        if fenced is None:
            raise
        return json.loads(fenced.group(1))


def parse_result(
    result: CLIResult,
    request: LLMRequest,
    duration_s: float,
    *,
    lang: str = "en",
    model: str | None = None,
    global_instructions: Path | None = None,
) -> LLMResult:
    """Turn one ``codex exec --json`` run into an ``LLMResult`` (warnings in ``lang``).

    ``model`` is the slug that was requested; Codex does not report the model
    it used in ``--json`` output, so it is ``None`` when Codex chose.
    """
    stream = _read_stream(result.stdout)
    if result.returncode != 0 or stream.failed is not None:
        raise _classify_error(stream, result)
    if stream.message is None:
        raise InvalidOutput(
            "codex finished without a final message",
            raw_text="",
            errors=["$: no final message was returned"],
        )
    raw_text = stream.message
    try:
        data = _parse_message(raw_text)
    except json.JSONDecodeError as exc:
        raise InvalidOutput(
            "codex returned text that is not JSON",
            raw_text=raw_text,
            errors=[f"$: not valid JSON ({exc.msg} at line {exc.lineno} column {exc.colno})"],
        ) from None
    if not isinstance(data, dict):
        raise InvalidOutput(
            "codex returned JSON that is not an object",
            raw_text=raw_text,
            errors=["$: expected a JSON object"],
        )
    warnings: list[str] = []
    if not result.stdin_complete:
        warnings.append(tr(MESSAGES["stdin_cut"], lang))
    if stream.web_searches and not request.allow_web_search:
        warnings.append(tr(MESSAGES["searched_anyway"], lang))
    if global_instructions is not None:
        warnings.append(
            tr(MESSAGES["global_instructions"], lang, path=_display_path(global_instructions))
        )
    usage = Usage(
        input_tokens=stream.input_tokens,
        output_tokens=stream.output_tokens,
        web_search_requests=stream.web_searches,
        cost_usd=None,
        cost_basis="none",
    )
    return LLMResult(
        data=data,
        raw_text=raw_text,
        backend=CodexBackend.name,
        vendor=Vendor.OPENAI,
        model=model,
        usage=usage,
        duration_s=duration_s,
        web_sources=list(stream.web_sources),
        warnings=warnings,
    )


__all__ = [
    "DISABLED_FEATURES",
    "EFFORTS",
    "CodexBackend",
    "ModelChoice",
    "parse_result",
    "toml_string",
]
