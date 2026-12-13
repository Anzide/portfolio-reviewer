from __future__ import annotations

import asyncio
import os
import stat
import sys
import textwrap
import time
from pathlib import Path

import pytest

from portfolio_reviewer.llm.base import BackendFailed, BackendNotInstalled, BackendTimeout
from portfolio_reviewer.llm.cli import (
    build_env,
    private_workdir,
    resolve_command,
    run_cli,
    tail,
    write_private,
)

posix_only = pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX here")


def script(tmp_path: Path, body: str) -> list[str]:
    path = tmp_path / "child.py"
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return [sys.executable, "-I", str(path)]


def run(coro):
    return asyncio.run(coro)


def child_env() -> dict[str, str]:
    return build_env()


# -- environment --------------------------------------------------------------


def test_env_is_built_from_the_allow_list():
    source = {
        "HOME": "/home/u",
        "PATH": "/usr/bin",
        "LANG": "en_US.UTF-8",
        "LC_ALL": "en_US.UTF-8",
        "HTTPS_PROXY": "http://proxy:3128",
        "ANTHROPIC_API_KEY": "sk-ant-should-not-pass",
        "ANTHROPIC_AUTH_TOKEN": "tok",
        "ANTHROPIC_BASE_URL": "http://elsewhere",
        "CLAUDE_CODE_SIMPLE": "1",
        "CLAUDECODE": "1",
        "OPENAI_API_KEY": "sk-openai",
        "CODEX_API_KEY": "sk-codex",
        "CLAUDE_CONFIG_DIR": "/home/u/.claude-work",
        "PYTHONPATH": "/somewhere",
    }
    env = build_env(source=source)
    assert env == {
        "HOME": "/home/u",
        "PATH": "/usr/bin",
        "LANG": "en_US.UTF-8",
        "LC_ALL": "en_US.UTF-8",
        "HTTPS_PROXY": "http://proxy:3128",
    }


def test_env_extra_names_and_values():
    source = {"HOME": "/h", "CLAUDE_CONFIG_DIR": "/h/.c", "CODEX_API_KEY": "inherited"}
    env = build_env(("CLAUDE_CONFIG_DIR",), {"CODEX_API_KEY": "chosen"}, source=source)
    assert env == {"HOME": "/h", "CLAUDE_CONFIG_DIR": "/h/.c", "CODEX_API_KEY": "chosen"}


# -- command lookup -------------------------------------------------------------


def test_resolve_command_by_path_and_name(tmp_path, monkeypatch):
    exe = tmp_path / "fakecli"
    exe.write_text("#!/bin/sh\nexit 0\n")
    exe.chmod(0o755)
    plain = tmp_path / "notexec"
    plain.write_text("x")
    plain.chmod(0o644)
    assert resolve_command(str(exe), "claude") == str(exe.resolve())
    assert resolve_command(str(plain), "claude") is None
    assert resolve_command(str(tmp_path / "missing"), "claude") is None
    monkeypatch.setenv("PATH", str(tmp_path))
    assert resolve_command("", "fakecli") == str(exe)
    assert resolve_command("", "claude") is None


# -- private directory ----------------------------------------------------------


def test_private_workdir_is_owner_only_and_removed():
    with private_workdir() as wd:
        mode = stat.S_IMODE(wd.stat().st_mode)
        f = write_private(wd, "schema.json", "{}")
        (wd / "sub").mkdir()
        (wd / "sub" / "left.txt").write_text("child output")
        assert mode == 0o700
        assert stat.S_IMODE(f.stat().st_mode) == 0o600
    assert not wd.exists()


def test_tail_redacts_and_truncates():
    text = "start " + "x" * 50 + " key sk-secret-123456 end"
    out = tail(text, limit=30, secrets=("sk-secret-123456",))
    assert out.startswith("...") and out.endswith("key *** end")
    assert "sk-secret" not in out


# -- running ----------------------------------------------------------------------


def test_stdin_cwd_env_and_exit_code(tmp_path):
    argv = script(
        tmp_path,
        """
        import os, sys, json
        data = sys.stdin.read()
        print(json.dumps({"stdin": data.upper(), "cwd": os.getcwd(),
                          "keys": sorted(os.environ)}))
        print("warn", file=sys.stderr)
        sys.exit(3)
        """,
    )
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path), "PFR_MARK": "1"}
    with private_workdir() as wd:
        result = run(run_cli(argv, cwd=wd, env=env, stdin="spy and nvda", timeout_s=30))
        import json

        payload = json.loads(result.stdout)
        assert Path(payload["cwd"]).resolve() == wd.resolve()
    assert result.returncode == 3  # a non-zero exit is reported, not raised
    assert payload["stdin"] == "SPY AND NVDA"
    # Exactly the given environment (Python itself may add a few variables).
    assert {"PATH", "HOME", "PFR_MARK"} <= set(payload["keys"])
    assert "ANTHROPIC_API_KEY" not in payload["keys"]
    assert result.stderr.strip() == "warn"
    assert result.stdin_complete


def test_secrets_are_removed_from_output(tmp_path):
    argv = script(tmp_path, "print('token=sk-live-abcdef123 ok')")
    with private_workdir() as wd:
        result = run(
            run_cli(argv, cwd=wd, env=child_env(), timeout_s=30, secrets=("sk-live-abcdef123",))
        )
    assert result.stdout.strip() == "token=*** ok"


def test_missing_executable_is_not_installed(tmp_path):
    with private_workdir() as wd, pytest.raises(BackendNotInstalled, match="cannot start"):
        run(run_cli([str(tmp_path / "nope")], cwd=wd, env=child_env(), timeout_s=5))


@posix_only
def test_argument_list_too_long_is_a_backend_failure(tmp_path):
    # execve fails with E2BIG; that must fail over like any other backend
    # failure, not escape as a bare OSError that aborts the whole request.
    huge = "x" * (8 * 1024 * 1024)
    with private_workdir() as wd, pytest.raises(BackendFailed, match="E2BIG"):
        run(run_cli(["/bin/echo", huge], cwd=wd, env=child_env(), timeout_s=5))


@posix_only
def test_file_that_is_not_a_program_is_a_backend_failure(tmp_path):
    exe = tmp_path / "claude"
    exe.write_bytes(b"\x00\x01\x02 not a program")
    exe.chmod(0o755)
    with private_workdir() as wd, pytest.raises(BackendFailed, match="ENOEXEC"):
        run(run_cli([str(exe)], cwd=wd, env=child_env(), timeout_s=5))


@posix_only
def test_timeout_kills_the_whole_process_group(tmp_path):
    pidfile = tmp_path / "grandchild.pid"
    argv = script(
        tmp_path,
        f"""
        import subprocess, sys, time
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        open({str(pidfile)!r}, "w").write(str(child.pid))
        time.sleep(60)
        """,
    )
    started = time.monotonic()
    with private_workdir() as wd, pytest.raises(BackendTimeout, match="within 1 s"):
        run(run_cli(argv, cwd=wd, env=child_env(), timeout_s=1.0, kill_grace_s=1.0))
    assert time.monotonic() - started < 10
    grandchild = int(pidfile.read_text())
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(grandchild, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        os.kill(grandchild, 9)
        pytest.fail("grandchild survived the timeout")


@posix_only
def test_sigterm_ignoring_child_is_killed_after_grace(tmp_path):
    argv = script(
        tmp_path,
        """
        import signal, time
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        print("ready", flush=True)
        time.sleep(60)
        """,
    )
    started = time.monotonic()
    with private_workdir() as wd, pytest.raises(BackendTimeout):
        run(run_cli(argv, cwd=wd, env=child_env(), timeout_s=1.0, kill_grace_s=0.5))
    assert time.monotonic() - started < 10


def test_output_cap(tmp_path):
    argv = script(tmp_path, "import sys; sys.stdout.write('x' * 200_000)")
    with private_workdir() as wd, pytest.raises(BackendFailed, match="exceeded 10,000 bytes"):
        run(run_cli(argv, cwd=wd, env=child_env(), timeout_s=30, max_output_bytes=10_000))


def test_child_that_ignores_stdin_does_not_break_the_runner(tmp_path):
    argv = script(tmp_path, "import sys; sys.exit(2)")
    with private_workdir() as wd:
        result = run(run_cli(argv, cwd=wd, env=child_env(), stdin="x" * 2_000_000, timeout_s=30))
    assert result.returncode == 2
    assert result.stdin_complete is False


@posix_only
def test_cancellation_stops_the_child(tmp_path):
    pidfile = tmp_path / "child.pid"
    argv = script(
        tmp_path,
        f"""
        import os, time
        open({str(pidfile)!r}, "w").write(str(os.getpid()))
        time.sleep(60)
        """,
    )

    async def main(wd):
        task = asyncio.create_task(run_cli(argv, cwd=wd, env=child_env(), timeout_s=60))
        for _ in range(200):
            if pidfile.exists() and pidfile.read_text():
                break
            await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    with private_workdir() as wd:
        run(main(wd))
    pid = int(pidfile.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@posix_only
def test_helper_holding_the_pipe_does_not_turn_success_into_timeout(tmp_path):
    argv = script(
        tmp_path,
        """
        import subprocess, sys
        # A helper that inherits stdout and outlives the CLI.
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        print("done", flush=True)
        """,
    )
    started = time.monotonic()
    with private_workdir() as wd:
        result = run(run_cli(argv, cwd=wd, env=child_env(), timeout_s=30))
    assert result.returncode == 0 and result.stdout.strip() == "done"
    assert time.monotonic() - started < 10
