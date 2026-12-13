"""Repository hygiene: nothing that must stay private or unpublished is in the files
git would publish (tracked files plus untracked files that are not ignored).

Most checks need a git checkout and are skipped without one (for example in an
sdist). The check against the local portfolio file runs only on a machine that
has ``data/dev/positions.csv``; it never prints the values it looks for.
"""

from __future__ import annotations

import csv
import getpass
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
LOCAL_POSITIONS = ROOT / "data" / "dev" / "positions.csv"

# Generated content, and this file (it must spell out the patterns it looks for).
CONTENT_EXEMPT = {"uv.lock", "tests/test_repo_hygiene.py"}
ROOT_FILES = {".gitignore", ".python-version", "LICENSE", "pyproject.toml", "uv.lock"}
# Project documents a repository root normally carries (README.md, README.zh-CN.md, ...).
ROOT_DOCS = re.compile(
    r"(?:README|CONTRIBUTING|CHANGELOG|SECURITY|CODE_OF_CONDUCT|NOTICE)(?:\.[A-Za-z-]+)?\.md"
)
ROOT_DIRS = {".github", "docs", "src", "tests"}
# Placeholder user names in fake home directories used by the CLI-backend tests.
PLACEHOLDER_HOMES = {"a", "tester", "u", "user", "runner"}
PLACEHOLDER_EMAIL_DOMAINS = re.compile(
    r"@(?:[a-z0-9-]+\.)*example\.(?:com|org|net)$|\.(?:test|invalid)$"
)


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout


def _require_git() -> None:
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")


def _publishable() -> list[str]:
    _require_git()
    out = _git("ls-files", "--cached", "--others", "--exclude-standard", "-z")
    return sorted(p for p in out.split("\0") if p and (ROOT / p).is_file())


def _texts() -> list[tuple[str, str]]:
    texts = []
    for rel in _publishable():
        if rel in CONTENT_EXEMPT:
            continue
        raw = (ROOT / rel).read_bytes()
        if b"\0" in raw[:8192]:
            continue
        texts.append((rel, raw.decode("utf-8", errors="replace")))
    return texts


def _hits(pattern: re.Pattern[str], keep=lambda m: True, skip_files=()) -> list[str]:
    found = []
    for rel, text in _texts():
        if rel in skip_files:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for m in pattern.finditer(line):
                if keep(m):
                    found.append(f"{rel}:{lineno}: {m.group(0)}")
    return found


# -- what is published ----------------------------------------------------------------------


def test_nothing_under_data_is_published():
    assert [p for p in _publishable() if p.split("/")[0] == "data"] == []


def test_gitignore_covers_local_state():
    must_ignore = [
        "data/dev/positions.csv",
        "data/dev-home/config.toml",
        "pfr.sqlite",
        "pfr.sqlite-wal",
        "pfr.sqlite-shm",
        "cache.db",
        ".env",
        ".env.local",
        "config.local.toml",
        ".venv/bin/python",
        "src/portfolio_reviewer/__pycache__/x.cpython-312.pyc",
        ".pytest_cache/v/cache/lastfailed",
        ".ruff_cache/CACHEDIR.TAG",
        ".mypy_cache/x",
        ".coverage",
        "htmlcov/index.html",
        "dist/x.whl",
        "build/x",
        ".DS_Store",
        ".idea/workspace.xml",
        ".vscode/settings.json",
    ]
    _require_git()
    not_ignored = [
        p
        for p in must_ignore
        if subprocess.run(
            ["git", "check-ignore", "-q", "--no-index", p], cwd=ROOT, capture_output=True
        ).returncode
        != 0
    ]
    assert not_ignored == []


def test_project_root_holds_only_project_files():
    tops = {p.split("/")[0] for p in _publishable()}
    unexpected = sorted(
        t for t in tops if t not in ROOT_FILES | ROOT_DIRS and not ROOT_DOCS.fullmatch(t)
    )
    assert unexpected == [], f"files in the project root that do not belong: {unexpected}"


def test_fixture_manifest_lists_every_fixture_as_synthetic():
    manifest = FIXTURES / "README.md"
    assert manifest.is_file(), "tests/fixtures/README.md must describe every fixture"
    text = manifest.read_text(encoding="utf-8")
    assert "synthetic" in text.lower()
    files = sorted(
        p.relative_to(FIXTURES).as_posix()
        for p in FIXTURES.rglob("*")
        if p.is_file() and p.name != "README.md" and "__pycache__" not in p.parts
    )
    assert files, "no fixtures found"
    missing = [f for f in files if f"`{f}`" not in text]
    assert missing == [], f"fixtures missing from tests/fixtures/README.md: {missing}"


# -- personal data and secrets --------------------------------------------------------------


def test_no_home_directory_paths():
    pattern = re.compile(r"(?:/Users/|/home/|[A-Z]:\\+Users\\+)([^/\\\s\"']+)")
    found = _hits(pattern, keep=lambda m: m.group(1).lower() not in PLACEHOLDER_HOMES)
    assert found == []


def test_only_placeholder_email_addresses():
    pattern = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    found = _hits(pattern, keep=lambda m: not PLACEHOLDER_EMAIL_DOMAINS.search(m.group(0).lower()))
    assert found == []


def test_local_user_and_git_identity_not_published():
    names = set()
    login = getpass.getuser()
    if len(login) >= 4:
        names.add(login)
    if shutil.which("git") and (ROOT / ".git").exists():
        for key in ("user.email", "user.name"):
            res = subprocess.run(
                ["git", "config", "--get", key], cwd=ROOT, capture_output=True, text=True
            )
            value = res.stdout.strip()
            if key == "user.email" and value:
                names.add(value)
                names.add(value.split("@")[0])
            elif value:
                names.update(part for part in value.split() if len(part) >= 4)
    names = {n for n in names if len(n) >= 4}
    if not names:
        pytest.skip("no local user name or git identity to check")
    pattern = re.compile(
        r"(?<![A-Za-z0-9])(?:"
        + "|".join(re.escape(n) for n in sorted(names))
        + r")(?![A-Za-z0-9])",
        re.IGNORECASE,
    )
    # LICENSE names the copyright holder on purpose.
    found = [h.split(": ")[0] for h in _hits(pattern, skip_files={"LICENSE"})]
    assert found == [], "the local user name or git identity appears in published files"


def _placeholder_digits(digits: str) -> bool:
    return (
        len(set(digits)) == 1
        or digits.startswith("0000")
        or digits in "1234567890" * 3
        or digits in "9876543210" * 3
    )


def test_broker_account_ids_are_placeholders():
    pattern = re.compile(r"(?<![A-Za-z0-9])(?:DU|U|F)(\d{5,10})(?![0-9])")
    found = _hits(pattern, keep=lambda m: not _placeholder_digits(m.group(1)))
    assert found == []


def test_no_real_looking_secrets():
    pattern = re.compile(
        r"sk-(?:ant-|proj-)?[A-Za-z0-9_-]{40,}"
        r"|gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{20,}"
        r"|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|xox[abposr]-[A-Za-z0-9-]{10,}"
        r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    )
    assert _hits(pattern) == []
    # IBKR Flex tokens are long digit strings; only obvious placeholders may appear.
    tokens = re.compile(r"(?i)token\W{0,6}(\d{18,})")
    assert _hits(tokens, keep=lambda m: not _placeholder_digits(m.group(1))) == []


# -- leftovers ------------------------------------------------------------------------------


def test_no_debug_leftovers_or_todos_in_source():
    pattern = re.compile(
        r"^\s*print\(|breakpoint\(\)|import pdb|pdb\.set_trace|\b(?:TODO|FIXME|XXX)\b"
    )
    found = [h for h in _hits(pattern) if h.startswith("src/")]
    assert found == []


def test_no_third_party_notices_outside_license():
    # A copied snippet must carry its notice; this makes adding one a deliberate step.
    pattern = re.compile(r"(?i)\bcopyright\s+(?:\(c\)|©|\d{4})|SPDX-License-Identifier")
    found = _hits(pattern, skip_files={"LICENSE"})
    assert found == []


# -- the local portfolio used for the end-to-end check ---------------------------------------


def _significant(text: str) -> int:
    return len(re.sub(r"\D", "", text).lstrip("0"))


def _number(text: str) -> float | None:
    try:
        return float((text or "").replace(",", ""))
    except ValueError:
        return None


def _private_tokens() -> dict[str, str]:
    """Distinctive numbers of the local portfolio file -> a label without the value."""
    tokens: dict[str, str] = {}
    with LOCAL_POSITIONS.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        symbol = (row.get("symbol") or "?").strip()
        values = {}
        for column in ("quantity", "price", "cost_basis_price"):
            raw = (row.get(column) or "").replace(",", "").strip()
            number = _number(raw)
            if number is None:
                continue
            values[column] = number
            if _significant(raw) >= 4:
                tokens[raw] = f"{symbol} {column}"
            rounded = f"{number:.2f}"
            if _significant(rounded) >= 5:
                tokens[rounded] = f"{symbol} {column} (rounded)"
        quantity = values.get("quantity")
        for column, label in (("price", "market value"), ("cost_basis_price", "cost")):
            if quantity is None or column not in values:
                continue
            total = quantity * values[column]
            for text in (f"{total:.2f}", f"{total:.0f}"):
                if _significant(text) >= 5:
                    tokens[text] = f"{symbol} {label}"
    return tokens


def _private_hits() -> list[str] | None:
    """Places where a local portfolio number appears, as 'file:line (field)'."""
    tokens = _private_tokens()
    if not tokens:
        return None
    found = []
    for rel, text in _texts():
        for lineno, line in enumerate(text.splitlines(), 1):
            plain = re.sub(r"(?<=\d)[,_](?=\d{3})", "", line)
            for token, label in tokens.items():
                if re.search(r"(?<![\d.])" + re.escape(token) + r"(?![\d])", plain):
                    found.append(f"{rel}:{lineno} ({label})")
    return found


def test_local_portfolio_values_not_published():
    if not LOCAL_POSITIONS.is_file():
        pytest.skip("no local portfolio file")
    # Only places and field names reach this frame, so a failure never shows a value.
    found = _private_hits()
    if found is None:
        pytest.skip("local portfolio file has no distinctive numbers")
    assert found == [], f"values from {LOCAL_POSITIONS.name} appear in published files: {found}"
