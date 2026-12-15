"""Repository hygiene: nothing that must stay private or unpublished is in the files
git would publish (tracked files plus untracked files that are not ignored).

Most checks need a git checkout and are skipped without one (for example in an
sdist). The check against the local portfolio file runs only on a machine that
has ``data/dev/positions.csv`` (a positions file in the CSV import format); it
never prints the values it looks for, nor the tickers.
"""

from __future__ import annotations

import csv
import getpass
import re
import shutil
import subprocess
from datetime import date
from pathlib import Path

import pytest

from portfolio_reviewer.brokers.csv_import import CSVImportError, parse_positions_csv
from portfolio_reviewer.models import AssetClass

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
LOCAL_POSITIONS = ROOT / "data" / "dev" / "positions.csv"
# Lists code adapted from other projects (CONTRIBUTING, repository rule 3).
NOTICES_FILE = "THIRD_PARTY_NOTICES.md"

# Generated content, and this file (it must spell out the patterns it looks for).
CONTENT_EXEMPT = {"uv.lock", "tests/test_repo_hygiene.py"}
ROOT_FILES = {".gitignore", ".python-version", "LICENSE", "pyproject.toml", "uv.lock"}
# Project documents a repository root normally carries (README.md, README.zh-CN.md, ...).
ROOT_DOCS = re.compile(
    r"(?:README|CONTRIBUTING|CHANGELOG|SECURITY|CODE_OF_CONDUCT|NOTICE|THIRD_PARTY_NOTICES)"
    r"(?:\.[A-Za-z-]+)?\.md"
)
ROOT_DIRS = {".github", "docs", "src", "tests"}
# Placeholder user names in fake home directories used by the CLI-backend tests.
PLACEHOLDER_HOMES = {"a", "tester", "u", "user", "runner"}
# Domains reserved for documentation and testing (RFC 2606, RFC 6761).
PLACEHOLDER_EMAIL_DOMAINS = re.compile(
    r"@(?:[a-z0-9-]+\.)*example\.(?:com|org|net)$|\.(?:test|invalid|example|localhost)$"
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


def _ignored(path: str) -> bool:
    return (
        subprocess.run(
            ["git", "check-ignore", "-q", "--no-index", path], cwd=ROOT, capture_output=True
        ).returncode
        == 0
    )


def test_gitignore_covers_local_state():
    must_ignore = [
        "data/dev/positions.csv",
        "data/dev-home/config.toml",
        # A settings folder (PFR_HOME) at the root of the checkout or inside it.
        "config.toml",
        "home/config.toml",
        "ibkr_flex_guard.json",
        "demo-home/ibkr_flex_guard.json",
        "imports/flex-statement.xml",
        "home/imports/positions.csv",
        "raw/ibkr_flex/statement.xml.gz",
        "home/raw/ibkr_flex/statement.xml.gz",
        "agy-workspace/AGENTS.md",
        "home/agy-workspace/AGENTS.md",
        "cache/yfinance/tkr-tz.db",
        "cache/yfinance/cookies.json",
        "home/cache/yfinance/cookies.json",
        # CSV exports kept next to the checkout.
        "positions.csv",
        "trades.csv",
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
    assert [p for p in must_ignore if not _ignored(p)] == []


def test_gitignore_keeps_fixtures_and_tracked_files():
    _require_git()
    must_track = [
        "tests/fixtures/csv/positions.csv",
        "tests/fixtures/csv/trades.csv",
        "src/portfolio_reviewer/config.py",
        ".github/workflows/ci.yml",
    ]
    assert [p for p in must_track if _ignored(p)] == []
    # No tracked file matches an ignore pattern.
    assert _git("ls-files", "--cached", "--ignored", "--exclude-standard") == ""


def test_project_root_holds_only_project_files():
    tops = {p.split("/")[0] for p in _publishable()}
    unexpected = sorted(
        t for t in tops if t not in ROOT_FILES | ROOT_DIRS and not ROOT_DOCS.fullmatch(t)
    )
    assert unexpected == [], f"files in the project root that do not belong: {unexpected}"
    assert ROOT_DOCS.fullmatch(NOTICES_FILE)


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


def test_placeholder_email_domains_are_the_reserved_names():
    reserved = ["a@example.com", "a@mail.example.org", "a@site.example", "a@host.localhost"]
    reserved += ["a@x.test", "a@x.invalid"]
    assert all(PLACEHOLDER_EMAIL_DOMAINS.search(a) for a in reserved)
    real = ["a@notexample.com", "a@example.com.au", "a@example.co", "a@mail.com"]
    assert not any(PLACEHOLDER_EMAIL_DOMAINS.search(a) for a in real)


def test_local_user_and_git_identity_not_published():
    names = set()
    login = getpass.getuser()
    # A login that is one of the placeholder names (CI runners use "runner") is not personal.
    if len(login) >= 4 and login.lower() not in PLACEHOLDER_HOMES:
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


def _named_in_notices(text: str) -> set[str]:
    """Repository paths written in backticks in the third-party notices file."""
    return {name for name in re.findall(r"`([^`\s]+)`", text) if "/" in name or "." in name}


def test_named_in_notices_reads_backticked_paths():
    text = (
        "## tinylib (MIT)\n\nCopyright (c) 2020 Someone\n\n"
        "Adapted in `src/portfolio_reviewer/analytics/stats.py` and `tests/test_stats.py`.\n"
        "Words in `code` that are not paths are ignored.\n"
    )
    assert _named_in_notices(text) == {
        "src/portfolio_reviewer/analytics/stats.py",
        "tests/test_stats.py",
    }


def test_third_party_notices_only_in_license_and_the_notices_file():
    # Adapted code keeps its notice and is named in THIRD_PARTY_NOTICES.md; a
    # notice anywhere else means code was copied without being recorded.
    pattern = re.compile(r"(?i)\bcopyright\s+(?:\(c\)|©|\d{4})|SPDX-License-Identifier")
    notices = ROOT / NOTICES_FILE
    named = _named_in_notices(notices.read_text("utf-8")) if notices.is_file() else set()
    found = _hits(pattern, skip_files={"LICENSE", NOTICES_FILE} | named)
    assert found == []


# -- continuous integration and issue templates ----------------------------------------------


def test_ci_runs_lint_and_the_default_suite_with_read_only_permissions():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text("utf-8")
    assert re.search(r"(?m)^on:\n  push:\n  pull_request:\n", ci)
    assert re.search(r"(?m)^permissions:\n  contents: read\n", ci)
    assert "ubuntu-latest" in ci and "macos-latest" in ci
    for command in (
        "uv sync --frozen",
        "ruff check src tests",
        "ruff format --check src tests",
        "pytest",
    ):
        assert command in ci, command
    # Live tests and secrets stay out of CI.
    assert "-m live" not in ci and "secrets." not in ci
    # Every action is pinned to a version tag.
    uses = re.findall(r"uses: ([\w./-]+)@(\S+)", ci)
    assert uses and all(re.fullmatch(r"v\d+(?:\.\d+){0,2}", ref) for _, ref in uses)


def test_bug_report_template_repeats_what_never_to_paste():
    template = (ROOT / ".github" / "ISSUE_TEMPLATE" / "bug_report.md").read_text("utf-8")
    assert template.startswith("---\nname: ")
    contributing = (ROOT / "CONTRIBUTING.md").read_text("utf-8")
    for item in ("Flex token", "API key", "account number"):
        assert item in template and item in contributing, item


# -- the local portfolio used for the end-to-end check ---------------------------------------


def _significant(text: str) -> int:
    return len(re.sub(r"\D", "", text).lstrip("0"))


def _number(text: str) -> float | None:
    try:
        return float((text or "").replace(",", ""))
    except ValueError:
        return None


# Matches only where a number stands on its own (not inside a longer number).
_BEFORE = r"(?<![\d.])"
# A ticker as a word of its own.
_TICKER = r"(?<![A-Za-z0-9]){}(?![A-Za-z0-9])"


class _Probe:
    """A number to look for, optionally only on lines that also name a ticker.
    The label names the row and field, never the value or the ticker."""

    def __init__(self, number: str, label: str, ticker: str | None = None) -> None:
        self.number = re.compile(number)
        self.ticker = re.compile(_TICKER.format(re.escape(ticker))) if ticker else None
        self.label = label

    def matches(self, line: str) -> bool:
        if not self.number.search(line):
            return False
        return self.ticker is None or bool(self.ticker.search(line))


def _exact(text: str) -> str:
    return _BEFORE + re.escape(text) + r"(?![\d])"


def _quantity_pattern(quantity: float) -> str | None:
    """A share count worth looking for: two or more significant digits and not a
    multiple of ten (round counts such as 50 or 100 are too common to mean
    anything). Written with or without trailing zeros after the point."""
    q = abs(quantity)
    if q == int(q):
        whole = int(q)
        if whole % 10 == 0 or _significant(str(whole)) < 2:
            return None
        return _BEFORE + str(whole) + r"(?:\.0+)?(?!\.?\d)"
    text = f"{q:.8f}".rstrip("0")
    if _significant(text) < 2:
        return None
    return _BEFORE + re.escape(text) + r"0*(?!\d)"


def _total_texts(total: float) -> list[str]:
    """The account total as it may be written: to the cent, to the unit and to
    the hundred (the last only while it keeps three leading digits)."""
    texts = [t for t in (f"{total:.2f}", f"{total:.0f}") if _significant(t) >= 4]
    hundred = f"{round(total, -2):.0f}"
    if len(hundred.lstrip("-").rstrip("0")) >= 3:
        texts.append(hundred)
    return texts


def _private_probes(path: Path) -> list[_Probe]:
    """What to look for in published files, from a positions file in the CSV
    import format."""
    text = path.read_text(encoding="utf-8")
    probes: list[_Probe] = []
    rows = list(csv.DictReader(text.splitlines()))
    for n, row in enumerate(rows, 2):
        values = {}
        for column in ("quantity", "price", "cost_basis_price"):
            raw = (row.get(column) or "").replace(",", "").strip()
            number = _number(raw)
            if number is None:
                continue
            values[column] = number
            if _significant(raw) >= 4:
                probes.append(_Probe(_exact(raw), f"row {n} {column}"))
            rounded = f"{number:.2f}"
            if _significant(rounded) >= 5:
                probes.append(_Probe(_exact(rounded), f"row {n} {column} (rounded)"))
        quantity = values.get("quantity")
        for column, label in (("price", "market value"), ("cost_basis_price", "cost")):
            if quantity is None or column not in values:
                continue
            total = quantity * values[column]
            for value in (f"{total:.2f}", f"{total:.0f}"):
                if _significant(value) >= 5:
                    probes.append(_Probe(_exact(value), f"row {n} {label}"))
    try:
        snapshot, _warnings = parse_positions_csv(text, as_of=date.today(), path=path.name)
    except CSVImportError:
        snapshot = None
    if snapshot is None:
        # The parser's message quotes the bad rows; keep it out of the report.
        pytest.fail(f"{path.name} is not a valid positions file", pytrace=False)
    for n, position in enumerate(snapshot.positions, 1):
        if position.instrument.asset_class is AssetClass.CASH:
            continue
        pattern = _quantity_pattern(position.quantity)
        if pattern is not None:
            label = f"holding {n} quantity next to its ticker"
            probes.append(_Probe(pattern, label, position.instrument.symbol))
    for value in _total_texts(snapshot.summary.net_liquidation):
        probes.append(_Probe(_exact(value), "account total"))
    # One probe per pattern: the first label wins.
    unique: dict[tuple[str, str | None], _Probe] = {}
    for probe in probes:
        key = (probe.number.pattern, probe.ticker.pattern if probe.ticker else None)
        unique.setdefault(key, probe)
    return list(unique.values())


def _private_hits(path: Path, texts: list[tuple[str, str]]) -> list[str] | None:
    """Places where a number of the positions file appears, as 'file:line (field)'."""
    probes = _private_probes(path)
    if not probes:
        return None
    found = []
    for rel, text in texts:
        for lineno, line in enumerate(text.splitlines(), 1):
            plain = re.sub(r"(?<=\d)[,_](?=\d{3})", "", line)
            found.extend(f"{rel}:{lineno} ({p.label})" for p in probes if p.matches(plain))
    return found


def test_private_hits_find_values_quantities_next_to_tickers_and_the_total(tmp_path):
    positions = tmp_path / "positions.csv"
    positions.write_text(
        "symbol,asset_class,quantity,price,cost_basis_price,currency\n"
        "ABCD,stock,371,41.25,38.00,USD\n"
        "EFGH,etf,40,20.00,,USD\n"
        "USD,cash,1000,,,USD\n",
        "utf-8",
    )
    # Total: 371 x 41.25 + 40 x 20 + 1,000 = 17,103.75.
    texts = [
        ("a.py", "ABCD: 371 shares"),
        ("b.py", "qty = 371.0  # ABCD"),
        ("c.py", "371 apples"),
        ("d.md", "EFGH 40 shares"),
        ("e.md", "ABCD 371.5 or 3710"),
        ("f.md", "Net liquidation: $17,104"),
        ("g.md", "about 17,100 in total"),
        ("h.md", "17103.75"),
        ("i.md", "ABCDE 371"),
        ("j.md", "price 41.25"),
    ]
    found = _private_hits(positions, texts)
    assert found == [
        "a.py:1 (holding 1 quantity next to its ticker)",
        "b.py:1 (holding 1 quantity next to its ticker)",
        "f.md:1 (account total)",
        "g.md:1 (account total)",
        "h.md:1 (account total)",
        "j.md:1 (row 2 price)",
    ]
    assert not any(t in "".join(found) for t in ("ABCD", "EFGH", "371", "17"))


def test_local_portfolio_values_not_published():
    if not LOCAL_POSITIONS.is_file():
        pytest.skip("no local portfolio file")
    # Only places and field names reach this frame, so a failure never shows a value.
    found = _private_hits(LOCAL_POSITIONS, _texts())
    if found is None:
        pytest.skip("local portfolio file has no distinctive numbers")
    assert found == [], f"values from {LOCAL_POSITIONS.name} appear in published files: {found}"
