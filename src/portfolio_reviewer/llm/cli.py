"""Shared subprocess runner for the CLI backends (Claude Code, Codex, agy).

Rules every CLI call follows (research ``llm-backends.md`` sections 2-4, 7 and
"Gaps found in cross-check"):

* an argument list, never a shell;
* the prompt goes on stdin where the CLI supports it, so it has no argv size
  limit and does not show in ``ps``;
* the child environment is built from an allow-list, never by copying
  ``os.environ``: inherited variables such as ``CLAUDE_CODE_SIMPLE``,
  ``ANTHROPIC_BASE_URL`` or ``ANTHROPIC_API_KEY`` silently change which
  account a CLI uses or break its login;
* a fresh private temp directory is the working directory, so no project
  file (``CLAUDE.md``, ``AGENTS.md``, ``.mcp.json``, hooks) is picked up;
* a wall-clock timeout that terminates the whole process group (SIGTERM,
  then SIGKILL after a grace period);
* an output size cap;
* secrets are redacted from anything that can end up in an error message.

Windows: ``.cmd`` / ``.ps1`` shims cannot be started without a shell, so the
settings must point at the real executable there.

The runner raises the ``llm.base`` error types for the failures it can see
itself (cannot start, timeout, output too large). Everything about what the
output means is the backend's job.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import logging
import os
import shutil
import signal
import tempfile
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..net import redact
from .base import BackendFailed, BackendNotInstalled, BackendTimeout

log = logging.getLogger(__name__)

DEFAULT_MAX_OUTPUT_BYTES = 16 * 1024 * 1024
DEFAULT_KILL_GRACE_S = 5.0
STATUS_TIMEOUT_S = 15.0  # pre-flight checks (version, login status)
PIPE_GRACE_S = 2.0  # after the CLI exits, how long its output pipes may stay open

# Variables every child gets when the parent has them. They locate the user's
# home, tools and locale; none of them selects an account or an endpoint.
BASE_ENV_ALLOWLIST: tuple[str, ...] = (
    "HOME",
    "PATH",
    "USER",
    "LOGNAME",
    "LANG",
    "LANGUAGE",
    "SHELL",
    "TERM",
    "TMPDIR",
    "TZ",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_CACHE_HOME",
    "XDG_STATE_HOME",
    "XDG_RUNTIME_DIR",
    # Windows equivalents.
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "HOMEDRIVE",
    "HOMEPATH",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
)
# Network plumbing a user behind a proxy or a corporate CA needs. These route
# traffic but do not change which vendor account is used.
NETWORK_ENV_ALLOWLIST: tuple[str, ...] = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "all_proxy",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "NODE_EXTRA_CA_CERTS",
)
ENV_PREFIX_ALLOWLIST: tuple[str, ...] = ("LC_",)


def build_env(
    extra_names: Iterable[str] = (),
    extra_values: Mapping[str, str] | None = None,
    *,
    source: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Child environment from the allow-list.

    ``extra_names`` are further variables copied from ``source`` when present
    (for example ``CLAUDE_CONFIG_DIR``, which locates the user's own login).
    ``extra_values`` are set explicitly (for example a key the user chose to
    use for this backend) and win over anything copied.
    """
    source = os.environ if source is None else source
    windows = os.name == "nt"
    wanted = {*BASE_ENV_ALLOWLIST, *NETWORK_ENV_ALLOWLIST, *extra_names}
    if windows:
        wanted = {name.upper() for name in wanted}
    env: dict[str, str] = {}
    for name, value in source.items():
        key = name.upper() if windows else name
        if key in wanted or any(key.startswith(p) for p in ENV_PREFIX_ALLOWLIST):
            env[name] = value
    if extra_values:
        env.update(extra_values)
    return env


def resolve_command(configured: str, default_name: str) -> str | None:
    """Absolute path of the executable, or ``None`` when it cannot be found.

    ``configured`` is the user's setting (a path or a command name); empty
    means look ``default_name`` up on ``PATH``.
    """
    candidate = os.path.expanduser(configured.strip()) if configured.strip() else default_name
    if os.sep in candidate or (os.altsep and os.altsep in candidate):
        path = Path(candidate)
        if path.is_file() and os.access(path, os.X_OK):
            return str(path.resolve())
        return None
    return shutil.which(candidate)


@contextlib.contextmanager
def private_workdir(prefix: str = "pfr-llm-") -> Iterator[Path]:
    """A fresh directory only this user can read (``mkdtemp`` uses mode 0700),
    removed afterwards together with anything the child wrote into it."""
    path = Path(tempfile.mkdtemp(prefix=prefix))
    try:
        yield path
    finally:
        shutil.rmtree(path, onexc=_log_cleanup_error)


def _log_cleanup_error(function: object, path: str, exc: BaseException) -> None:
    log.warning("could not remove temporary file %s: %s", path, type(exc).__name__)


def write_private(directory: Path, name: str, content: str) -> Path:
    """Write ``content`` to ``directory/name`` with owner-only permissions."""
    path = directory / name
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(content)
    return path


def tail(text: str, limit: int = 1500, secrets: tuple[str, ...] = ()) -> str:
    """The last ``limit`` characters of ``text``, redacted, for error messages."""
    text = redact(text.strip(), secrets)
    return text if len(text) <= limit else "..." + text[-limit:]


@dataclass(frozen=True)
class CLIResult:
    returncode: int
    stdout: str
    stderr: str
    duration_s: float
    stdin_complete: bool = True  # False: the child closed stdin before reading all of it


class CLIRunner(Protocol):
    """Signature of :func:`run_cli`; backends take one so tests can inject a fake."""

    async def __call__(
        self,
        argv: Sequence[str],
        *,
        cwd: Path,
        env: Mapping[str, str],
        stdin: str | None = None,
        timeout_s: float,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        kill_grace_s: float = DEFAULT_KILL_GRACE_S,
        secrets: tuple[str, ...] = (),
        label: str = "",
    ) -> CLIResult: ...


class _OutputTooLarge(Exception):
    pass


async def run_cli(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    stdin: str | None = None,
    timeout_s: float,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    kill_grace_s: float = DEFAULT_KILL_GRACE_S,
    secrets: tuple[str, ...] = (),
    label: str = "",
) -> CLIResult:
    """Run one CLI call and return its exit code and decoded output.

    Raises ``BackendNotInstalled`` when the executable cannot be started,
    ``BackendTimeout`` after ``timeout_s`` and ``BackendFailed`` when stdout
    plus stderr exceed ``max_output_bytes``. In the last two cases the whole
    process group has been terminated before the error is raised. A non-zero
    exit code is *not* an error here.
    """
    if not argv:
        raise ValueError("argv must not be empty")
    name = label or Path(argv[0]).name
    kwargs: dict[str, object] = {}
    if os.name == "nt":
        kwargs["creationflags"] = 0x00000200  # CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True  # own process group: pgid == pid
    started = time.monotonic()
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(cwd),
            env=dict(env),
            **kwargs,  # type: ignore[arg-type]
        )
    except (FileNotFoundError, PermissionError, NotADirectoryError) as exc:
        raise BackendNotInstalled(
            f"{name}: cannot start {Path(argv[0]).name} ({type(exc).__name__})"
        ) from None
    except OSError as exc:
        # E2BIG (arguments too long), ENOEXEC (not a program), ETXTBSY ...: this
        # call cannot run here, another backend may. The OS message names the
        # full path, so only the error code is kept.
        code = errno.errorcode.get(exc.errno or 0, type(exc).__name__)
        raise BackendFailed(f"{name}: cannot start {Path(argv[0]).name} ({code})") from None

    out = bytearray()
    err = bytearray()
    budget = [max_output_bytes]
    stdin_complete = [True]

    async def pump(stream: asyncio.StreamReader | None, buf: bytearray) -> None:
        if stream is None:
            return
        while chunk := await stream.read(65536):
            budget[0] -= len(chunk)
            if budget[0] < 0:
                raise _OutputTooLarge
            buf.extend(chunk)

    async def feed() -> None:
        if stdin is None or proc.stdin is None:
            return
        try:
            proc.stdin.write(stdin.encode("utf-8"))
            await proc.stdin.drain()
            proc.stdin.close()
            await proc.stdin.wait_closed()
        except (BrokenPipeError, ConnectionResetError):
            # The child exited or closed stdin early (typically a flag error).
            # Its exit code and stderr say why; record that the prompt was cut.
            stdin_complete[0] = False
            proc.stdin.close()

    too_large = False
    try:
        async with asyncio.timeout(timeout_s):
            try:
                async with asyncio.TaskGroup() as group:
                    readers = {
                        group.create_task(pump(proc.stdout, out)),
                        group.create_task(pump(proc.stderr, err)),
                    }
                    group.create_task(feed())
                    # ``proc.wait()`` also waits for the pipes to close, so watch
                    # the exit code itself: a helper the CLI left behind may hold
                    # the pipes open long after the CLI has answered.
                    pending = readers
                    while pending and proc.returncode is None:
                        _, pending = await asyncio.wait(pending, timeout=0.1)
                    if pending:
                        _, pending = await asyncio.wait(pending, timeout=PIPE_GRACE_S)
                    if pending:
                        _signal_group(proc, signal.SIGKILL if os.name != "nt" else signal.SIGTERM)
                    returncode = await proc.wait()
            except* _OutputTooLarge:
                too_large = True
            if not too_large:
                # One loop turn lets the subprocess transport run its close
                # callbacks, so it is not left open when the caller's loop ends.
                await asyncio.sleep(0)
    except TimeoutError:
        await _terminate(proc, kill_grace_s)
        raise BackendTimeout(f"{name}: no answer within {timeout_s:g} s; process stopped") from None
    except BaseException:
        # Cancellation or an unexpected error: never leave the child running.
        await _terminate(proc, kill_grace_s)
        raise
    if too_large:
        await _terminate(proc, kill_grace_s)
        raise BackendFailed(f"{name}: output exceeded {max_output_bytes:,} bytes; process stopped")
    # The leader exited; stop helpers it may have left in its group.
    _signal_group(proc, signal.SIGTERM)
    return CLIResult(
        returncode=returncode,
        stdout=_strip_secrets(_dec(out), secrets),
        stderr=_strip_secrets(_dec(err), secrets),
        duration_s=time.monotonic() - started,
        stdin_complete=stdin_complete[0],
    )


def _strip_secrets(text: str, secrets: tuple[str, ...]) -> str:
    """Replace literal secrets only: the output itself must not be rewritten."""
    for secret in secrets:
        if secret and len(secret) >= 6:
            text = text.replace(secret, "***")
    return text


def _dec(buf: bytearray) -> str:
    return buf.decode("utf-8", errors="replace")


def _signal_group(proc: asyncio.subprocess.Process, sig: int) -> None:
    if os.name == "nt":
        if proc.returncode is None:
            proc.kill()
        return
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        return  # the group is already gone
    except PermissionError:
        # Only possible if the pid was reused by another user's process group.
        log.warning("not allowed to signal process group %s", proc.pid)


async def _terminate(proc: asyncio.subprocess.Process, grace_s: float) -> None:
    """SIGTERM the process group, then SIGKILL it if the leader has not exited."""
    _signal_group(proc, signal.SIGTERM)
    try:
        await asyncio.wait_for(proc.wait(), timeout=grace_s)
    except TimeoutError:
        _signal_group(proc, signal.SIGKILL if os.name != "nt" else signal.SIGTERM)
        await proc.wait()
    else:
        # The leader is gone; make sure nothing else in its group survives.
        if os.name != "nt":
            _signal_group(proc, signal.SIGKILL)
    # Read the pipes to EOF so their transports close (a paused reader would
    # keep them open). A process that left the group could hold them open.
    for stream in (proc.stdout, proc.stderr):
        if stream is None:
            continue
        try:
            await asyncio.wait_for(_discard(stream), timeout=2.0)
        except TimeoutError:
            log.warning("output pipe of pid %s stayed open after the process was stopped", proc.pid)
    await asyncio.sleep(0)


async def _discard(stream: asyncio.StreamReader) -> None:
    while await stream.read(65536):
        pass


async def run_status_command(
    argv: Sequence[str],
    *,
    env: Mapping[str, str],
    runner: CLIRunner = run_cli,
    timeout_s: float = STATUS_TIMEOUT_S,
) -> CLIResult:
    """A short pre-flight command (``--version``, ``auth status``) in a private
    directory with a short timeout."""
    with private_workdir() as wd:
        return await runner(argv, cwd=wd, env=env, timeout_s=timeout_s, label=Path(argv[0]).name)


def first_line(text: str) -> str:
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return ""


__all__ = [
    "BASE_ENV_ALLOWLIST",
    "NETWORK_ENV_ALLOWLIST",
    "CLIResult",
    "CLIRunner",
    "build_env",
    "first_line",
    "private_workdir",
    "resolve_command",
    "run_cli",
    "run_status_command",
    "tail",
    "write_private",
]
