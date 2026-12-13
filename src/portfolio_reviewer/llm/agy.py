"""Google Antigravity CLI backend (``agy``) on the user's own Antigravity login.

Command line, output shape and error shapes are the ones verified live in
research ``llm-backends.md`` section 4 (agy 1.5.29-1.5.30) and re-checked on
2026-12-12 while this module was written:

* Web search cannot be denied by a permission rule (``search_web`` is not a
  permission resource). The only verified way to remove it is a custom agent
  whose frontmatter lists ``tools: [finish]``. Two app-owned agent files live
  in ``<app data>/agy-workspace/.agents/agents/``: ``pfr-structured``
  (``finish`` only) and ``pfr-structured-web`` (``search_web`` and
  ``finish``), used only when the request allows web search. That folder is
  the working directory of every call; nothing is written to the user's
  projects.
* The prompt is one stream-json ``user`` event on stdin
  (``--input-format stream-json --output-format stream-json``), never an
  argument: argv is limited to 128 KiB per string on Linux and 32,767
  characters on Windows. agy has no system-prompt flag, so the system prompt
  opens the message and the agent body says so.
* The schema is a private file passed to ``--json-schema``. Enforcement is a
  ``finish`` tool plus reminders, not constrained decoding: a run can end with
  ``status: SUCCESS`` and no ``structured_output``, which is an invalid answer.
* ``--print-timeout`` is set a little below the request's timeout so agy
  stops itself and still reports its conversation id; the runner's timeout is
  the hard stop. ``--disable-slash-commands`` and a defensive deny list in
  ``--settings`` (shell, file writes, URL access, MCP) are always passed;
  plan mode and ``--dangerously-skip-permissions`` never are.
* Output: stream-json events. ``init`` carries the conversation id (and the
  model when one was requested), ``step_update`` events show tool steps
  (``step_type: "tool"`` with ``tool_name: "search_web"`` is counted as a web
  search), and the ``result`` event carries ``status``, ``structured_output``
  and ``usage`` (tokens only, no cost). Errors also print ``AGY_ERROR: {...}``
  on stderr. Search sources come back as opaque Google grounding redirect
  links inside the answer, so ``web_sources`` stays empty and a warning says so.
* ``--log-file`` points agy's per-run log (about 17 KB, one file per run in
  ``~/.gemini/antigravity-cli/log`` otherwise) at the call's private
  directory, which is removed afterwards.

Sign-in: an unauthenticated headless run does not fail fast. It waits about
60-80 s for a browser sign-in and ignores ``--print-timeout``. ``run()``
therefore checks ``agy login --status`` (no tokens) before every call unless a
check succeeded within ``AUTH_CACHE_S``.

Clean-up: agy keeps every headless run as a conversation and has no
ephemeral mode. After each call the conversation is deleted with
``agy conversations clean -y <id>``. That command leaves the conversation's
"brain" folder (``~/.gemini/antigravity-cli/brain/<id>``, which holds the full
transcript) behind (seen live 2026-12-12), so the backend removes that folder
too. A run stopped by the outer timeout prints no result, so its id is read
from the private log (``Created conversation <id>``) and it is cleaned the
same way; the error message says whether that worked. Any other failure of the
call (a runner error, cancellation) cleans the logged conversations too before
the error propagates.

Left behind by agy itself and not removable through its CLI: one entry for
the app workspace in ``~/.gemini/antigravity-cli/cache/last_conversations.json``
(the id of the last, already deleted, conversation) and a small binary file in
``~/.gemini/antigravity-cli/implicit`` that appeared when a new workspace was
first used (seen live 2026-12-13; a second call in the same workspace added
none; neither holds readable prompt text). Both belong to the single app
workspace, so they do not grow with the number of calls.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import LLMBackendConfig, default_home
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
from .codex import ModelChoice
from .schema import schema_text

log = logging.getLogger(__name__)

EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")
WORKSPACE_DIRNAME = "agy-workspace"
AGENT = "pfr-structured"
AGENT_WEB = "pfr-structured-web"
AUTH_CACHE_S = 600.0
# Defence in depth next to the tool-less agent. Rule syntax from the agy
# permission docs; accepted live without warnings, effect of each rule not probed.
DENY_SETTINGS = {
    "permissions": {
        "deny": [
            "command(*)",
            "write_file(*)",
            "read_url(*)",
            "execute_url(*)",
            "download_url(*)",
            "mcp(*)",
        ]
    }
}
_UUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
# "unknown model X", "model X not found", "agent pfr-structured not found" ...:
# at most a few words (a name may contain dashes or quotes) in between.
_UNKNOWN_MODEL = re.compile(
    r"\b(?:unknown|invalid|unsupported)\s+(?:model|agent)\b"
    r"|\b(?:model|agent)\b[^\n.;]{0,80}?\b(?:not found|unknown|unsupported|not supported|"
    r"does not exist|not available)"
)
# The schema file itself is unusable ("invalid json schema", "schema is not
# supported", "--json-schema: ..."), as opposed to an answer that misses it.
_SCHEMA_REJECTED = re.compile(
    r"invalid\s+(?:json[\s-]?)?schema|(?:json[\s-]?)?schema\s+(?:is\s+)?(?:invalid|rejected|"
    r"not supported)|--json-schema"
)
# Gemini's and Anthropic's wording for a prompt larger than the model's window.
_TOO_LONG = re.compile(
    r"input token count[^\n]{0,40}exceeds|exceeds the maximum number of tokens|"
    r"prompt is too long|context window|context_length_exceeded"
)
_GROUNDING_LINK = "vertexaisearch.cloud.google.com/grounding-api-redirect"

_AGENT_BODY = (
    "You are called by Portfolio Reviewer, a local app, to return one JSON object.\n"
    "The user's message starts with the instructions for this task, followed by the "
    "task data after a line with three dashes. Follow those instructions.\n"
    "{tools_rule}\n"
    "Return the answer only by calling finish with the fields of the required schema.\n"
)
AGENT_FILES: dict[str, str] = {
    AGENT: (
        "---\n"
        f"name: {AGENT}\n"
        "description: Returns one JSON object built only from the user's message.\n"
        "tools: [finish]\n"
        "---\n"
        + _AGENT_BODY.format(
            tools_rule="Answer only from the facts in the message. You have no other tools."
        )
    ),
    AGENT_WEB: (
        "---\n"
        f"name: {AGENT_WEB}\n"
        "description: Returns one JSON object; may search the web.\n"
        "tools: [search_web, finish]\n"
        "---\n"
        + _AGENT_BODY.format(
            tools_rule="You may use search_web when the instructions ask you to look "
            "something up. Use no other tool."
        )
    ),
}

MESSAGES: dict[str, Text] = {
    "not_found": {
        "en": "The Antigravity CLI is not installed (no 'agy' command found).",
        "zh": "未安装 Antigravity CLI（找不到 agy 命令）。",
    },
    "not_found_path": {
        "en": "The Antigravity CLI was not found at the configured path.",
        "zh": "在设置的路径下找不到 Antigravity CLI。",
    },
    "logged_in": {"en": "Signed in.", "zh": "已登录。"},
    "logged_out": {
        "en": "Not signed in. Run 'agy login' in a terminal.",
        "zh": "未登录。请在终端运行 agy login。",
    },
    "status_unknown": {
        "en": "Could not read the sign-in status ({reason}).",
        "zh": "无法读取登录状态（{reason}）。",
    },
    "stdin_cut": {
        "en": "Antigravity stopped reading the prompt before its end.",
        "zh": "Antigravity 没有读完整个提示词。",
    },
    "searched_anyway": {
        "en": "Antigravity searched the web although web search was off for this request.",
        "zh": "这次请求关闭了网络搜索，但 Antigravity 仍然进行了搜索。",
    },
    "grounding_links": {
        "en": "Antigravity gives web sources as Google redirect links, not the publishers' "
        "addresses.",
        "zh": "Antigravity 给出的网页来源是 Google 的跳转链接，不是原网页地址。",
    },
    "no_web_sources": {
        "en": "Antigravity does not report which web pages it searched.",
        "zh": "Antigravity 不会报告它搜索了哪些网页。",
    },
    "denied": {
        "en": "Antigravity tried actions that were blocked: {actions}.",
        "zh": "Antigravity 尝试的以下操作被拦截：{actions}。",
    },
    "cleanup_failed": {
        "en": "The Antigravity conversation {id} could not be deleted. Remove it with "
        "'agy conversations clean -y {id}'.",
        "zh": "无法删除 Antigravity 对话 {id}。请运行 agy conversations clean -y {id} 删除。",
    },
}
PRIVACY_NOTICE: Text = {
    "en": "Prompts go to Google under your Antigravity login. Google may review them "
    "unless you turn this off in Antigravity's settings.",
    "zh": "提示词会通过你的 Antigravity 登录发送给 Google。除非在 Antigravity 设置中关闭，"
    "Google 可能会查看这些内容。",
}


def vendor_of(model: str | None) -> Vendor:
    """agy also serves Anthropic models (``claude-...`` slugs in ``agy models``)."""
    return Vendor.ANTHROPIC if model and model.lower().startswith("claude") else Vendor.GOOGLE


@dataclass
class _Stream:
    """What one stream-json run printed."""

    conversation_id: str | None = None
    model: str | None = None
    result: dict[str, Any] | None = None
    search_steps: set[int] = field(default_factory=set)
    other_lines: list[str] = field(default_factory=list)


class AgyBackend:
    name = "agy"
    efforts = EFFORTS  # values ``LLMRequest.effort`` may take here
    capabilities = Capabilities(
        schema_enforcement="validated_retry",
        web_search=True,
        reports_tokens=True,
        reports_cost="none",
        model_selection=True,
    )
    default_command = "agy"
    privacy_notice = PRIVACY_NOTICE

    def __init__(
        self,
        config: LLMBackendConfig | None = None,
        *,
        lang: str = "en",
        data_dir: Path | None = None,
        runner: CLIRunner = run_cli,
        environ: Mapping[str, str] | None = None,
        state_dir: Path | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        """``data_dir`` is the app's data folder (default ``PFR_HOME``); the agent
        files live in its ``agy-workspace`` subfolder. ``state_dir`` is agy's
        own state folder (default ``~/.gemini/antigravity-cli``)."""
        self.config = config or LLMBackendConfig()
        self.lang = lang
        self.workspace = (data_dir or default_home()) / WORKSPACE_DIRNAME
        self._runner = runner
        self._environ = environ  # None = os.environ; tests pass a fixed mapping
        self._state_dir = state_dir
        self._clock = clock
        self._signed_in_until = float("-inf")

    @property
    def vendor(self) -> Vendor:
        """Google, or Anthropic when the configured model is a Claude model."""
        return vendor_of(self.config.model.strip() or None)

    # -- environment ---------------------------------------------------------

    def _command(self) -> str | None:
        return resolve_command(self.config.command, self.default_command)

    def _env(self) -> dict[str, str]:
        return build_env(source=self._environ)

    def state_dir(self) -> Path:
        if self._state_dir is not None:
            return self._state_dir
        env = os.environ if self._environ is None else self._environ
        home = env.get("HOME") or env.get("USERPROFILE")
        return (Path(home) if home else Path.home()) / ".gemini" / "antigravity-cli"

    def ensure_workspace(self) -> Path:
        """Create the app-owned workspace and (re)write the agent files when
        their content differs. Safe to call concurrently: files are replaced
        atomically."""
        agents = self.workspace / ".agents" / "agents"
        agents.mkdir(parents=True, exist_ok=True, mode=0o700)
        for name, content in AGENT_FILES.items():
            path = agents / f"{name}.md"
            if _read_text_or_none(path) == content:
                continue
            tmp = write_private(agents, f".{name}.{os.getpid()}.{id(self)}.tmp", content)
            os.replace(tmp, path)
        return self.workspace

    # -- models ------------------------------------------------------------------

    async def available_models(self) -> list[ModelChoice]:
        """Models from ``agy models`` (a network call to Google; no tokens).
        Empty when the command fails. Like a model call, ``agy models`` writes
        a log file of its own; it goes to a private directory removed afterwards."""
        cmd = self._command()
        if cmd is None:
            return []
        try:
            with private_workdir() as private:
                out = await run_status_command(
                    [cmd, "--log-file", str(private / "agy.log"), "models"],
                    env=self._env(),
                    runner=self._runner,
                )
        except (BackendNotInstalled, BackendFailed, BackendTimeout) as exc:
            log.warning("agy models failed: %s", type(exc).__name__)
            return []
        if out.returncode != 0:
            return []
        choices: list[ModelChoice] = []
        for line in out.stdout.splitlines():
            slug, sep, label = line.partition("\t")
            slug = slug.strip()
            if not sep or not slug or " " in slug:
                continue  # "Fetching available models..." and similar
            choices.append(ModelChoice(slug=slug, label=label.strip() or slug))
        return choices

    # -- status ------------------------------------------------------------

    async def status(self) -> BackendStatus:
        """``agy --version`` and ``agy login --status`` (exit 0 signed in, 1
        not); spends no tokens. ``login --status`` prints the account e-mail,
        so its output is never read beyond the exit code."""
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
                version = first_line(ver.stdout).split(" ")[-1] or None
            auth = await run_status_command(
                [cmd, "login", "--status"], env=env, runner=self._runner
            )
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
        if auth.returncode != 0:
            self._signed_in_until = float("-inf")
            return BackendStatus(True, False, version, tr(MESSAGES["logged_out"], self.lang))
        self._signed_in_until = self._clock() + AUTH_CACHE_S
        return BackendStatus(True, True, version, tr(MESSAGES["logged_in"], self.lang))

    async def _ensure_signed_in(self, cmd: str, env: Mapping[str, str]) -> None:
        """Never let an unauthenticated run reach the model call: it would wait
        about 80 s for a browser sign-in."""
        if self._clock() < self._signed_in_until:
            return
        try:
            auth = await run_status_command(
                [cmd, "login", "--status"], env=env, runner=self._runner
            )
        except BackendTimeout as exc:
            raise BackendFailed(
                "agy: the sign-in check did not answer; not calling the model"
            ) from exc
        if auth.returncode != 0:
            raise BackendNotAuthenticated(tr(MESSAGES["logged_out"], self.lang))
        self._signed_in_until = self._clock() + AUTH_CACHE_S

    # -- run ---------------------------------------------------------------

    def build_argv(
        self, cmd: str, request: LLMRequest, *, schema_path: Path, log_path: Path | None = None
    ) -> tuple[list[str], str]:
        """Argument list and stdin text (one stream-json line) for one call.

        ``log_path`` (a file in the call's private directory) replaces agy's
        own per-run log in ``~/.gemini/antigravity-cli/log``; the log names the
        conversation, which is how a run stopped by the outer timeout is
        still cleaned up."""
        model = request.model or self.config.model.strip() or None
        effort = request.effort or self.config.effort.strip() or None
        if effort is not None and effort not in EFFORTS:
            raise BackendMisconfigured(
                f"agy: effort must be one of {', '.join(EFFORTS)}, got {effort!r}"
            )
        argv = [
            cmd,
            "--agent",
            AGENT_WEB if request.allow_web_search else AGENT,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--json-schema",
            str(schema_path),
            "--print-timeout",
            f"{print_timeout_s(request.timeout_s)}s",
            "--disable-slash-commands",
            "--settings",
            json.dumps(DENY_SETTINGS, separators=(",", ":")),
        ]
        if log_path is not None:
            argv += ["--log-file", str(log_path)]
        if model:
            argv += ["--model", model]
        if effort:
            argv += ["--effort", effort]
        prompt = f"{request.system_prompt}\n\n---\n\n{request.user_prompt}"
        event = {"event": "user", "message": {"content": prompt}}
        return argv, json.dumps(event, ensure_ascii=False) + "\n"

    async def run(self, request: LLMRequest) -> LLMResult:
        cmd = self._command()
        if cmd is None:
            raise BackendNotInstalled(tr(MESSAGES["not_found"], self.lang))
        env = self._env()
        started = time.monotonic()
        with private_workdir() as private:
            schema_path = write_private(private, "schema.json", schema_text(request.json_schema))
            log_path = private / "agy.log"
            argv, stdin = self.build_argv(cmd, request, schema_path=schema_path, log_path=log_path)
            await self._ensure_signed_in(cmd, env)
            workspace = self.ensure_workspace()
            try:
                result = await self._runner(
                    argv,
                    cwd=workspace,
                    env=env,
                    stdin=stdin,
                    timeout_s=request.timeout_s,
                    label="agy",
                )
            except BackendTimeout as exc:
                # agy was killed before printing its result; its log still
                # names the conversation it created.
                logged = conversations_in_log(log_path)
                warnings = [await self.cleanup(cid, env) for cid in logged]
                if logged and not any(warnings):
                    note = "its Antigravity conversation was deleted"
                else:
                    note = (
                        "its Antigravity conversation could not be deleted and is left in "
                        "'agy conversations list'"
                    )
                raise BackendTimeout(f"{exc} ({note})") from None
            except BaseException:
                # Any other failure, cancellation included: the conversation and
                # its transcript (prompt and fact sheet) must not stay on disk.
                # ``cleanup`` never raises and logs what it could not delete.
                for cid in conversations_in_log(log_path):
                    await self.cleanup(cid, env)
                raise
            logged = conversations_in_log(log_path)
        duration = time.monotonic() - started
        stream = _read_stream(result.stdout)
        reported = [stream.conversation_id.lower()] if stream.conversation_id else []
        ids = list(dict.fromkeys([*reported, *logged]))
        cleanup_warning = " ".join(w for w in [await self.cleanup(cid, env) for cid in ids] if w)
        try:
            parsed = parse_result(
                result,
                request,
                duration,
                lang=self.lang,
                model=request.model or self.config.model.strip() or None,
                stream=stream,
            )
        except BackendNotAuthenticated:
            self._signed_in_until = float("-inf")
            raise
        if cleanup_warning:
            parsed.warnings.append(cleanup_warning)
        return parsed

    async def cleanup(
        self, conversation_id: str | None, env: Mapping[str, str] | None = None
    ) -> str:
        """Delete one conversation this backend created, and its transcript
        folder. Returns a warning for the user ("" when all went well or there
        was nothing to delete). Never raises."""
        if not conversation_id:
            return ""
        if not _UUID.fullmatch(conversation_id):
            # Never pass an unexpected value to a delete command or a path.
            log.warning("agy returned an unexpected conversation id; not deleting it")
            return ""
        ok = True
        cmd = self._command()
        if cmd is None:
            ok = False
        else:
            try:
                out = await run_status_command(
                    [cmd, "conversations", "clean", "-y", conversation_id],
                    env=env if env is not None else self._env(),
                    runner=self._runner,
                )
                if out.returncode != 0 and "not found" not in out.stderr.lower():
                    ok = False
                    log.warning("agy conversations clean exited %s", out.returncode)
            except (BackendNotInstalled, BackendFailed, BackendTimeout) as exc:
                ok = False
                log.warning("agy conversations clean failed: %s", type(exc).__name__)
        ok = self._remove_brain(conversation_id) and ok
        return "" if ok else tr(MESSAGES["cleanup_failed"], self.lang, id=conversation_id)

    def _remove_brain(self, conversation_id: str) -> bool:
        root = self.state_dir() / "brain"
        path = root / conversation_id
        try:
            if path.is_symlink():
                path.unlink()
                return True
            if not path.exists():
                return True
            if path.resolve().parent != root.resolve():
                log.warning("agy transcript folder is outside its brain folder; not deleting")
                return False
            shutil.rmtree(path)
            return True
        except OSError as exc:
            log.warning("could not remove an agy transcript folder: %s", type(exc).__name__)
            return False


# -- helpers -------------------------------------------------------------------


def _read_text_or_none(path: Path) -> str | None:
    """The file's text, or ``None`` when it is missing or unreadable."""
    try:
        return path.read_text("utf-8")
    except (OSError, UnicodeDecodeError):
        return None


_LOGGED_CONVERSATION = re.compile(
    r"(?:Created conversation|Print mode: conversation=)\s*(" + _UUID.pattern + r")"
)


def conversations_in_log(path: Path) -> list[str]:
    """Conversation ids an agy run logged as created, in order (empty when the
    log is missing). Lines seen in agy 1.5.30 logs: ``Created conversation
    <id> (backend=...)`` and ``Print mode: conversation=<id>, sending message``."""
    text = _read_text_or_none(path)
    if not text:
        return []
    return list(dict.fromkeys(m.group(1).lower() for m in _LOGGED_CONVERSATION.finditer(text)))


def print_timeout_s(timeout_s: float) -> int:
    """agy's own time limit: a margin below the runner's hard timeout (10 % of
    it, between 5 and 30 s), so agy can stop and still print its result."""
    margin = min(30.0, max(5.0, timeout_s * 0.1))
    return max(1, int(timeout_s - margin))


def _int(value: Any) -> int | None:
    return int(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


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
        kind = event.get("event")
        if isinstance(event.get("conversation_id"), str) and event["conversation_id"]:
            stream.conversation_id = event["conversation_id"]
        if kind == "init" and isinstance(event.get("init"), dict):
            model = event["init"].get("model")
            if isinstance(model, str) and model:
                stream.model = model
        elif kind == "step_update" and isinstance(event.get("step_update"), dict):
            step = event["step_update"]
            if isinstance(step.get("conversation_id"), str) and step["conversation_id"]:
                stream.conversation_id = stream.conversation_id or step["conversation_id"]
            # Seen live (agy 1.5.30): a search is ``step_type: "tool"`` with
            # ``tool_name: "search_web"``, reported once ACTIVE and once DONE under
            # the same ``step_index``. A bare ``step_type: "search_web"`` is
            # accepted too, in case the shape changes the way ``finish`` is shown.
            info = step.get("tool_info")
            tool = step.get("tool_name") or (info.get("name") if isinstance(info, dict) else None)
            if step.get("step_type") == "search_web" or (
                step.get("step_type") == "tool" and tool == "search_web"
            ):
                index = step.get("step_index")
                stream.search_steps.add(
                    index if isinstance(index, int) else len(stream.search_steps)
                )
        elif kind == "result" and isinstance(event.get("result"), dict):
            stream.result = event["result"]
        elif kind is None and "status" in event:
            # Plain ``--output-format json`` shape (defensive).
            stream.result = event
        if stream.result is not None:
            cid = stream.result.get("conversation_id")
            if isinstance(cid, str) and cid:
                stream.conversation_id = cid
    return stream


def _agy_error(stderr: str) -> dict[str, Any]:
    """The ``AGY_ERROR: {...}`` line on stderr, or ``{}``."""
    for line in reversed(stderr.splitlines()):
        line = line.strip()
        if line.startswith("AGY_ERROR:"):
            try:
                payload = json.loads(line[len("AGY_ERROR:") :].strip())
            except json.JSONDecodeError:
                return {}
            return payload if isinstance(payload, dict) else {}
    return {}


def _error_text(stream: _Stream, result: CLIResult, agy_error: dict[str, Any]) -> str:
    parts: list[str] = []
    payload = stream.result or {}
    for key in ("status", "finished_reason"):
        if payload.get(key):
            parts.append(f"{key}={payload[key]}")
    if isinstance(payload.get("error"), str) and payload["error"].strip():
        parts.append(tail(payload["error"], 300))
    for key in ("status", "reason", "retryable"):
        if agy_error.get(key) not in (None, ""):
            parts.append(f"agy_{key}={agy_error[key]}")
    stderr = "\n".join(
        line for line in result.stderr.splitlines() if not line.startswith("AGY_ERROR:")
    )
    if stderr.strip():
        parts.append("stderr: " + tail(stderr, 400))
    elif stream.other_lines:
        parts.append(tail("\n".join(stream.other_lines), 300))
    parts.append(f"exit {result.returncode}")
    return "; ".join(parts)


def _classify_error(stream: _Stream, result: CLIResult) -> Exception:
    agy_error = _agy_error(result.stderr)
    detail = _error_text(stream, result, agy_error)
    payload = stream.result or {}
    status = str(agy_error.get("status") or "")
    reason = str(agy_error.get("reason") or "")
    message = str(payload.get("error") or "")
    finished = str(payload.get("finished_reason") or "")
    every = " ".join([status, reason, message, finished, str(agy_error.get("short_error") or "")])
    upper = every.upper()
    lower = f"{every}\n{result.stderr}".lower()
    if stream.result is None:
        if result.returncode == 2 or re.search(
            r"flag provided but not defined|flag needs an argument|invalid value|"
            r"unknown flag|unknown shorthand",
            result.stderr,
            re.IGNORECASE,
        ):
            return BackendMisconfigured(f"agy rejected a command-line flag: {detail}")
    if status == "DEADLINE_EXCEEDED" or finished == "print_timeout" or reason == "print_timeout":
        return BackendTimeout(f"agy: its time limit expired ({detail})")
    if (
        status == "UNAUTHENTICATED"
        or "authentication" in lower
        or "not signed in" in lower
        or re.search(r"\b401\b", every)
    ):
        return BackendNotAuthenticated(f"agy is not signed in: {detail}")
    if status == "RESOURCE_EXHAUSTED" or "QUOTA" in upper or re.search(r"\b429\b", every):
        # Exact quota strings are not verified live; NON_RETRYABLE_QUOTA_EXCEEDED
        # is the one the changelog names.
        return BackendQuotaExceeded(f"agy hit a usage limit: {detail}")
    if status == "PERMISSION_DENIED" or re.search(r"\b403\b", every):
        return BackendNotAuthenticated(f"agy: access denied ({detail})")
    if result.returncode == 1 and _UNKNOWN_MODEL.search(lower):
        # Research 4.5: exit 1 for an unknown model or agent (wording not verified
        # live); model and API failures during the turn exit 3 and fail over.
        return BackendMisconfigured(f"agy: unknown model or agent ({detail})")
    if result.returncode == 1 and _SCHEMA_REJECTED.search(lower):
        # A schema agy cannot use is rejected before the turn, with exit 1
        # (changelog 1.5.x). An answer that misses the schema during the turn
        # is the model's failure and fails over below.
        return BackendMisconfigured(f"agy rejected the schema: {detail}")
    if _TOO_LONG.search(lower):
        # The prompt does not fit this model; a backend with a larger window may
        # still answer, so this fails over instead of stopping the review.
        return BackendFailed(f"agy: the prompt is too long for this model ({detail})")
    if status == "INVALID_ARGUMENT":
        return BackendMisconfigured(f"agy: request rejected ({detail})")
    # A safety refusal has no verified shape: it either ends as SUCCESS without
    # structured_output (InvalidOutput) or lands here and fails over.
    return BackendFailed(f"agy failed: {detail}")


def parse_result(
    result: CLIResult,
    request: LLMRequest,
    duration_s: float,
    *,
    lang: str = "en",
    model: str | None = None,
    stream: _Stream | None = None,
) -> LLMResult:
    """Turn one stream-json ``agy`` run into an ``LLMResult`` (warnings in ``lang``).
    ``model`` is the requested slug, used when agy does not name the model."""
    stream = stream or _read_stream(result.stdout)
    payload = stream.result
    if payload is None or result.returncode != 0 or payload.get("status") != "SUCCESS":
        raise _classify_error(stream, result)
    raw = payload.get("response")
    raw_text = raw if isinstance(raw, str) else ""
    data = payload.get("structured_output")
    if not isinstance(data, dict):
        # SUCCESS without structured_output: the finish tool was never called
        # (research 4.3). The text answer is not trusted even if it looks like JSON.
        raise InvalidOutput(
            "agy returned no structured_output",
            raw_text=raw_text,
            errors=["$: no structured output was returned"],
        )
    usage_in = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    searches = len(stream.search_steps)
    fresh = _int(usage_in.get("input_tokens"))
    cached = _int(usage_in.get("cache_read_tokens"))
    usage = Usage(
        # Live (agy 1.5.30): total_tokens = input_tokens + output_tokens, so
        # cache reads are on top of ``input_tokens`` and thinking tokens are
        # inside ``output_tokens``. Input here counts every prompt token read,
        # as the other backends do.
        input_tokens=None if fresh is None and cached is None else (fresh or 0) + (cached or 0),
        output_tokens=_int(usage_in.get("output_tokens")),
        web_search_requests=searches,
        cost_usd=None,
        cost_basis="none",
    )
    warnings: list[str] = []
    if not result.stdin_complete:
        warnings.append(tr(MESSAGES["stdin_cut"], lang))
    if searches and not request.allow_web_search:
        warnings.append(tr(MESSAGES["searched_anyway"], lang))
    if request.allow_web_search:
        if _GROUNDING_LINK in json.dumps(data) or _GROUNDING_LINK in raw_text:
            warnings.append(tr(MESSAGES["grounding_links"], lang))
        elif searches:
            warnings.append(tr(MESSAGES["no_web_sources"], lang))
    denied = payload.get("denied_actions")
    if isinstance(denied, list) and denied:
        names = sorted({_action_name(d) for d in denied})
        warnings.append(tr(MESSAGES["denied"], lang, actions=", ".join(names)))
    used = stream.model or model
    return LLMResult(
        data=data,
        raw_text=raw_text.strip() or json.dumps(data, ensure_ascii=False),
        backend=AgyBackend.name,
        vendor=vendor_of(used),
        model=used,
        usage=usage,
        duration_s=duration_s,
        warnings=warnings,
    )


def _action_name(entry: Any) -> str:
    """A short name for one ``denied_actions`` entry (shape unverified)."""
    if isinstance(entry, dict):
        for key in ("action", "tool", "name", "type"):
            if isinstance(entry.get(key), str):
                return entry[key][:60]
        return "unknown"
    return str(entry)[:60]


__all__ = [
    "AGENT",
    "AGENT_FILES",
    "AGENT_WEB",
    "DENY_SETTINGS",
    "EFFORTS",
    "AgyBackend",
    "conversations_in_log",
    "parse_result",
    "print_timeout_s",
    "vendor_of",
]
