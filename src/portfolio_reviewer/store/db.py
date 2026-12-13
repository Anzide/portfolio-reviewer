"""SQLite store. The only module that talks to the database.

Design notes
------------
* Rich objects (snapshots, findings, theses, events) are stored as their JSON
  form next to the few columns needed for filtering. Reads re-validate through
  the pydantic models, so a schema drift shows up as an error, not bad data.
* Every public method opens its own short-lived connection, so the store can
  be shared between the web server threads and a background review run.
  ``":memory:"`` keeps one shared connection behind a lock (used in tests).
* Schema changes go into ``MIGRATIONS`` as a new entry; never edit an old one.
* The database holds the account number, positions and trades, so its folder is
  kept at 0700 and the file at 0600. SQLite gives the -wal and -shm files the
  database file's mode; files left from an older, looser setup are tightened
  when the store opens.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import Field

from ..config import make_private
from ..events.models import Event, EventSeverity, EventType
from ..findings.models import Finding, FindingKind, FindingOutcome, FindingStatus
from ..models import BrokerStatement, CashTransaction, Model, PortfolioSnapshot, Trade
from ..thesis.models import Thesis, ThesisCheck


def utcnow() -> datetime:
    return datetime.now(UTC)


def new_id() -> str:
    return uuid.uuid4().hex[:16]


class RunKind(StrEnum):
    DAILY = "daily"  # light check: events, housekeeping, thesis conditions
    WEEKLY = "weekly"  # full review with every agent
    MANUAL = "manual"  # full review started by the user
    SCORING = "scoring"  # retrospective scoring of due findings


class RunStatus(StrEnum):
    RUNNING = "running"
    OK = "ok"
    PARTIAL = "partial"  # finished, but some stage failed (see ``stage_errors``)
    FAILED = "failed"


class Run(Model):
    id: str
    kind: RunKind
    status: RunStatus
    started_at: datetime
    finished_at: datetime | None = None
    account_id: str | None = None
    as_of: date | None = None  # snapshot date the run reviewed
    error: str | None = None
    stage_errors: dict[str, str] = Field(default_factory=dict)  # stage name -> message
    stats: dict[str, Any] = Field(default_factory=dict)


class LLMCallRecord(Model):
    id: str
    run_id: str | None = None
    agent: str
    backend: str
    model: str | None = None
    started_at: datetime
    duration_s: float
    ok: bool
    attempts: int = 1
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    # "actual": the backend reported the cost; "estimate": computed from token
    # counts and a price table; "none": no cost known. Rows written before this
    # field existed read as "none".
    cost_basis: Literal["actual", "estimate", "none"] = "none"
    error: str | None = None


MIGRATIONS: list[str] = [
    # 1 -----------------------------------------------------------------------
    """
    CREATE TABLE snapshots (
        account_id TEXT NOT NULL,
        as_of      TEXT NOT NULL,
        source     TEXT NOT NULL,
        saved_at   TEXT NOT NULL,
        json       TEXT NOT NULL,
        PRIMARY KEY (account_id, as_of)
    );
    CREATE TABLE trades (
        account_id     TEXT NOT NULL,
        trade_id       TEXT NOT NULL,
        trade_date     TEXT NOT NULL,
        instrument_key TEXT NOT NULL,
        market_symbol  TEXT NOT NULL,
        json           TEXT NOT NULL,
        PRIMARY KEY (account_id, trade_id)
    );
    CREATE INDEX trades_by_date ON trades (account_id, trade_date);
    CREATE TABLE cash_transactions (
        account_id     TEXT NOT NULL,
        transaction_id TEXT NOT NULL,
        date           TEXT NOT NULL,
        type           TEXT NOT NULL,
        json           TEXT NOT NULL,
        PRIMARY KEY (account_id, transaction_id)
    );
    CREATE TABLE prices (
        symbol    TEXT NOT NULL,
        date      TEXT NOT NULL,
        close     REAL NOT NULL,
        adj_close REAL NOT NULL,
        volume    REAL,
        source    TEXT NOT NULL,
        PRIMARY KEY (symbol, date)
    );
    CREATE TABLE price_fetches (
        symbol     TEXT PRIMARY KEY,
        fetched_at TEXT NOT NULL,
        source     TEXT NOT NULL
    );
    CREATE TABLE cache (
        namespace  TEXT NOT NULL,
        key        TEXT NOT NULL,
        fetched_at TEXT NOT NULL,
        json       TEXT NOT NULL,
        PRIMARY KEY (namespace, key)
    );
    CREATE TABLE events (
        id     TEXT PRIMARY KEY,
        type   TEXT NOT NULL,
        symbol TEXT,
        date   TEXT NOT NULL,
        json   TEXT NOT NULL
    );
    CREATE INDEX events_by_date ON events (date);
    CREATE INDEX events_by_symbol ON events (symbol, date);
    CREATE TABLE theses (
        id     TEXT PRIMARY KEY,
        symbol TEXT NOT NULL,
        active INTEGER NOT NULL,
        json   TEXT NOT NULL
    );
    CREATE TABLE thesis_checks (
        id         TEXT PRIMARY KEY,
        thesis_id  TEXT NOT NULL,
        checked_at TEXT NOT NULL,
        json       TEXT NOT NULL
    );
    CREATE INDEX thesis_checks_by_thesis ON thesis_checks (thesis_id, checked_at);
    CREATE TABLE runs (
        id         TEXT PRIMARY KEY,
        kind       TEXT NOT NULL,
        status     TEXT NOT NULL,
        started_at TEXT NOT NULL,
        json       TEXT NOT NULL,
        facts      TEXT,
        report     TEXT
    );
    CREATE INDEX runs_by_start ON runs (started_at);
    CREATE TABLE findings (
        id         TEXT PRIMARY KEY,
        run_id     TEXT NOT NULL,
        created_at TEXT NOT NULL,
        kind       TEXT NOT NULL,
        severity   TEXT NOT NULL,
        agent      TEXT NOT NULL,
        status     TEXT NOT NULL,
        due_date   TEXT,
        dedupe_key TEXT,
        json       TEXT NOT NULL
    );
    CREATE INDEX findings_by_run ON findings (run_id);
    CREATE INDEX findings_by_due ON findings (due_date);
    CREATE TABLE outcomes (
        finding_id TEXT PRIMARY KEY,
        scored_at  TEXT NOT NULL,
        result     TEXT NOT NULL,
        json       TEXT NOT NULL
    );
    CREATE TABLE llm_calls (
        id         TEXT PRIMARY KEY,
        run_id     TEXT,
        started_at TEXT NOT NULL,
        json       TEXT NOT NULL
    );
    CREATE INDEX llm_calls_by_run ON llm_calls (run_id);
    """,
]


class Store:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self._memory = self.path == ":memory:"
        self._lock = threading.RLock()
        self._shared: sqlite3.Connection | None = None
        if not self._memory:
            self._make_private()
        self._migrate()

    # -- plumbing ----------------------------------------------------------

    def _make_private(self) -> None:
        path = Path(self.path)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        make_private(path.parent, 0o700)
        # Created owner-only before SQLite opens it, so it is never readable by others.
        os.close(os.open(path, os.O_WRONLY | os.O_CREAT, 0o600))
        for side in (path, Path(f"{path}-wal"), Path(f"{path}-shm"), Path(f"{path}-journal")):
            make_private(side, 0o600)

    def _open(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        if not self._memory:
            conn.execute("PRAGMA journal_mode = WAL")
        return conn

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        if self._memory:
            with self._lock:
                if self._shared is None:
                    self._shared = self._open()
                try:
                    yield self._shared
                    self._shared.commit()
                except BaseException:
                    self._shared.rollback()
                    raise
            return
        conn = self._open()
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _migrate(self) -> None:
        with self._conn() as c:
            version = c.execute("PRAGMA user_version").fetchone()[0]
            for i, sql in enumerate(MIGRATIONS[version:], start=version + 1):
                c.executescript(sql)
                c.execute(f"PRAGMA user_version = {i}")

    @property
    def schema_version(self) -> int:
        with self._conn() as c:
            return c.execute("PRAGMA user_version").fetchone()[0]

    # -- broker data -------------------------------------------------------

    def save_statement(self, statement: BrokerStatement) -> None:
        """Store a sync result. The snapshot for (account, as_of) is replaced;
        trades and cash transactions are merged by their ids."""
        snap = statement.snapshot
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO snapshots VALUES (?, ?, ?, ?, ?)",
                (
                    snap.account_id,
                    snap.as_of.isoformat(),
                    snap.source,
                    utcnow().isoformat(),
                    snap.model_dump_json(),
                ),
            )
            c.executemany(
                "INSERT OR REPLACE INTO trades VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        t.account_id,
                        t.trade_id,
                        t.trade_date.isoformat(),
                        t.instrument.key,
                        t.instrument.market_symbol,
                        t.model_dump_json(),
                    )
                    for t in statement.trades
                ],
            )
            c.executemany(
                "INSERT OR REPLACE INTO cash_transactions VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        x.account_id,
                        x.transaction_id,
                        x.date.isoformat(),
                        x.type.value,
                        x.model_dump_json(),
                    )
                    for x in statement.cash_transactions
                ],
            )

    def account_ids(self) -> list[str]:
        with self._conn() as c:
            rows = c.execute("SELECT DISTINCT account_id FROM snapshots ORDER BY 1").fetchall()
        return [r[0] for r in rows]

    def snapshot_dates(self, account_id: str | None = None) -> list[date]:
        q = "SELECT DISTINCT as_of FROM snapshots"
        args: list[Any] = []
        if account_id:
            q += " WHERE account_id = ?"
            args.append(account_id)
        with self._conn() as c:
            rows = c.execute(q + " ORDER BY as_of", args).fetchall()
        return [date.fromisoformat(r[0]) for r in rows]

    def snapshot_on(
        self, as_of: date | None = None, account_id: str | None = None
    ) -> PortfolioSnapshot | None:
        """Latest snapshot on or before ``as_of`` (latest overall when ``None``).
        With several accounts and no ``account_id``, the first account id wins."""
        q = "SELECT json FROM snapshots WHERE 1=1"
        args: list[Any] = []
        if account_id:
            q += " AND account_id = ?"
            args.append(account_id)
        if as_of:
            q += " AND as_of <= ?"
            args.append(as_of.isoformat())
        q += " ORDER BY as_of DESC, account_id ASC LIMIT 1"
        with self._conn() as c:
            row = c.execute(q, args).fetchone()
        return PortfolioSnapshot.model_validate_json(row[0]) if row else None

    def latest_snapshot(self, account_id: str | None = None) -> PortfolioSnapshot | None:
        return self.snapshot_on(None, account_id)

    def trades(
        self,
        account_id: str | None = None,
        since: date | None = None,
        until: date | None = None,
        market_symbol: str | None = None,
    ) -> list[Trade]:
        q = "SELECT json FROM trades WHERE 1=1"
        args: list[Any] = []
        if account_id:
            q += " AND account_id = ?"
            args.append(account_id)
        if since:
            q += " AND trade_date >= ?"
            args.append(since.isoformat())
        if until:
            q += " AND trade_date <= ?"
            args.append(until.isoformat())
        if market_symbol:
            q += " AND market_symbol = ?"
            args.append(market_symbol.upper())
        with self._conn() as c:
            rows = c.execute(q + " ORDER BY trade_date, trade_id", args).fetchall()
        return [Trade.model_validate_json(r[0]) for r in rows]

    def cash_transactions(
        self, account_id: str | None = None, since: date | None = None
    ) -> list[CashTransaction]:
        q = "SELECT json FROM cash_transactions WHERE 1=1"
        args: list[Any] = []
        if account_id:
            q += " AND account_id = ?"
            args.append(account_id)
        if since:
            q += " AND date >= ?"
            args.append(since.isoformat())
        with self._conn() as c:
            rows = c.execute(q + " ORDER BY date, transaction_id", args).fetchall()
        return [CashTransaction.model_validate_json(r[0]) for r in rows]

    # -- prices ------------------------------------------------------------

    def upsert_prices(self, symbol: str, frame: pd.DataFrame, source: str) -> int:
        """``frame``: indexed by date (``datetime.date`` or Timestamp), with columns
        ``close`` and ``adj_close`` and optionally ``volume``. Rows with a missing
        close are skipped. Returns the number of rows written."""
        symbol = symbol.upper()
        rows = []
        for idx, r in frame.iterrows():
            close = r.get("close")
            adj = r.get("adj_close", close)
            if close is None or pd.isna(close):
                continue
            if adj is None or pd.isna(adj):
                adj = close
            vol = r.get("volume")
            d = idx.date() if hasattr(idx, "date") and not isinstance(idx, date) else idx
            if isinstance(d, datetime):
                d = d.date()
            rows.append(
                (
                    symbol,
                    d.isoformat(),
                    float(close),
                    float(adj),
                    None if vol is None or pd.isna(vol) else float(vol),
                    source,
                )
            )
        with self._conn() as c:
            c.executemany("INSERT OR REPLACE INTO prices VALUES (?, ?, ?, ?, ?, ?)", rows)
            c.execute(
                "INSERT OR REPLACE INTO price_fetches VALUES (?, ?, ?)",
                (symbol, utcnow().isoformat(), source),
            )
        return len(rows)

    def prices(
        self, symbol: str, start: date | None = None, end: date | None = None
    ) -> pd.DataFrame:
        """Daily bars as a frame indexed by a ``DatetimeIndex`` named ``date`` with
        float columns ``close``, ``adj_close``, ``volume``. Empty frame if none."""
        q = "SELECT date, close, adj_close, volume FROM prices WHERE symbol = ?"
        args: list[Any] = [symbol.upper()]
        if start:
            q += " AND date >= ?"
            args.append(start.isoformat())
        if end:
            q += " AND date <= ?"
            args.append(end.isoformat())
        with self._conn() as c:
            rows = c.execute(q + " ORDER BY date", args).fetchall()
        frame = pd.DataFrame(
            [tuple(r) for r in rows], columns=["date", "close", "adj_close", "volume"]
        )
        frame["date"] = pd.to_datetime(frame["date"])
        frame = frame.set_index("date")
        return frame.astype({"close": "float64", "adj_close": "float64", "volume": "float64"})

    def delete_prices(self, symbol: str) -> None:
        """Forget a symbol's history, so it can be replaced by another provider's."""
        with self._conn() as c:
            c.execute("DELETE FROM prices WHERE symbol = ?", (symbol.upper(),))
            c.execute("DELETE FROM price_fetches WHERE symbol = ?", (symbol.upper(),))

    def price_coverage(self, symbol: str) -> tuple[date, date, datetime] | None:
        """(first bar, last bar, when last fetched) or ``None`` if never fetched."""
        with self._conn() as c:
            row = c.execute(
                "SELECT MIN(p.date), MAX(p.date), f.fetched_at FROM prices p "
                "JOIN price_fetches f ON f.symbol = p.symbol WHERE p.symbol = ?",
                (symbol.upper(),),
            ).fetchone()
        if not row or row[0] is None:
            return None
        return (
            date.fromisoformat(row[0]),
            date.fromisoformat(row[1]),
            datetime.fromisoformat(row[2]),
        )

    # -- generic cache -----------------------------------------------------

    def cache_get(self, namespace: str, key: str, max_age: timedelta | None = None) -> Any | None:
        """Cached JSON value, or ``None`` when absent or older than ``max_age``."""
        with self._conn() as c:
            row = c.execute(
                "SELECT fetched_at, json FROM cache WHERE namespace = ? AND key = ?",
                (namespace, key),
            ).fetchone()
        if not row:
            return None
        if max_age is not None and utcnow() - datetime.fromisoformat(row[0]) > max_age:
            return None
        return json.loads(row[1])

    def cache_put(self, namespace: str, key: str, value: Any) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO cache VALUES (?, ?, ?, ?)",
                (namespace, key, utcnow().isoformat(), json.dumps(value, default=str)),
            )

    def cache_age(self, namespace: str, key: str) -> timedelta | None:
        with self._conn() as c:
            row = c.execute(
                "SELECT fetched_at FROM cache WHERE namespace = ? AND key = ?", (namespace, key)
            ).fetchone()
        return utcnow() - datetime.fromisoformat(row[0]) if row else None

    # -- events ------------------------------------------------------------

    def upsert_events(self, events: Iterable[Event]) -> int:
        """Insert or replace by id. This is a plain write: merging with the stored
        row (``first_seen_at``, ``revision``) is the event service's job."""
        rows = [
            (e.id, e.type.value, e.symbol, e.date.isoformat(), e.model_dump_json()) for e in events
        ]
        with self._conn() as c:
            c.executemany("INSERT OR REPLACE INTO events VALUES (?, ?, ?, ?, ?)", rows)
        return len(rows)

    def events(
        self,
        symbols: Iterable[str] | None = None,
        start: date | None = None,
        end: date | None = None,
        types: Iterable[EventType] | None = None,
        include_market_wide: bool = True,
        min_severity: EventSeverity | None = None,
    ) -> list[Event]:
        """Events ordered by date. ``symbols`` keeps events that apply to any of
        those tickers (through ``Event.symbols``), plus market-wide events unless
        ``include_market_wide`` is off. ``symbols=None`` means no symbol filter."""
        q = "SELECT json FROM events WHERE 1=1"
        args: list[Any] = []
        if start:
            q += " AND date >= ?"
            args.append(start.isoformat())
        if end:
            q += " AND date <= ?"
            args.append(end.isoformat())
        if types is not None:
            ts = [EventType(t).value for t in types]
            q += f" AND type IN ({','.join('?' * len(ts)) or 'NULL'})"
            args += ts
        with self._conn() as c:
            rows = c.execute(q + " ORDER BY date, id", args).fetchall()
        out = [Event.model_validate_json(r[0]) for r in rows]
        if symbols is not None:
            wanted = {s.upper() for s in symbols}
            out = [
                e for e in out if e.applies_to(wanted) or (include_market_wide and e.is_market_wide)
            ]
        elif not include_market_wide:
            out = [e for e in out if not e.is_market_wide]
        if min_severity is not None:
            out = [e for e in out if e.severity.rank >= min_severity.rank]
        return out

    def get_event(self, event_id: str) -> Event | None:
        with self._conn() as c:
            row = c.execute("SELECT json FROM events WHERE id = ?", (event_id,)).fetchone()
        return Event.model_validate_json(row[0]) if row else None

    # -- theses ------------------------------------------------------------

    def save_thesis(self, thesis: Thesis) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO theses VALUES (?, ?, ?, ?)",
                (thesis.id, thesis.symbol.upper(), int(thesis.active), thesis.model_dump_json()),
            )

    def get_thesis(self, thesis_id: str) -> Thesis | None:
        with self._conn() as c:
            row = c.execute("SELECT json FROM theses WHERE id = ?", (thesis_id,)).fetchone()
        return Thesis.model_validate_json(row[0]) if row else None

    def theses(self, active_only: bool = True, symbol: str | None = None) -> list[Thesis]:
        q = "SELECT json FROM theses WHERE 1=1"
        args: list[Any] = []
        if active_only:
            q += " AND active = 1"
        if symbol:
            q += " AND symbol = ?"
            args.append(symbol.upper())
        with self._conn() as c:
            rows = c.execute(q + " ORDER BY symbol, id", args).fetchall()
        return [Thesis.model_validate_json(r[0]) for r in rows]

    def delete_thesis(self, thesis_id: str) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM thesis_checks WHERE thesis_id = ?", (thesis_id,))
            c.execute("DELETE FROM theses WHERE id = ?", (thesis_id,))

    def add_thesis_check(self, check: ThesisCheck) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO thesis_checks VALUES (?, ?, ?, ?)",
                (check.id, check.thesis_id, check.checked_at.isoformat(), check.model_dump_json()),
            )

    def thesis_checks(self, thesis_id: str, limit: int = 50) -> list[ThesisCheck]:
        """Most recent first."""
        with self._conn() as c:
            rows = c.execute(
                "SELECT json FROM thesis_checks WHERE thesis_id = ? "
                "ORDER BY checked_at DESC LIMIT ?",
                (thesis_id, limit),
            ).fetchall()
        return [ThesisCheck.model_validate_json(r[0]) for r in rows]

    # -- runs --------------------------------------------------------------

    def create_run(
        self, kind: RunKind, account_id: str | None = None, as_of: date | None = None
    ) -> Run:
        run = Run(
            id=new_id(),
            kind=kind,
            status=RunStatus.RUNNING,
            started_at=utcnow(),
            account_id=account_id,
            as_of=as_of,
        )
        self.save_run(run)
        return run

    def save_run(self, run: Run) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT INTO runs (id, kind, status, started_at, json) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET kind = excluded.kind, status = excluded.status, "
                "started_at = excluded.started_at, json = excluded.json",
                (
                    run.id,
                    run.kind.value,
                    run.status.value,
                    run.started_at.isoformat(),
                    run.model_dump_json(),
                ),
            )

    def get_run(self, run_id: str) -> Run | None:
        with self._conn() as c:
            row = c.execute("SELECT json FROM runs WHERE id = ?", (run_id,)).fetchone()
        return Run.model_validate_json(row[0]) if row else None

    def runs(self, limit: int = 50, kinds: Iterable[RunKind] | None = None) -> list[Run]:
        """Most recent first."""
        q = "SELECT json FROM runs"
        args: list[Any] = []
        if kinds is not None:
            ks = [RunKind(k).value for k in kinds]
            q += f" WHERE kind IN ({','.join('?' * len(ks)) or 'NULL'})"
            args += ks
        with self._conn() as c:
            rows = c.execute(q + " ORDER BY started_at DESC LIMIT ?", [*args, limit]).fetchall()
        return [Run.model_validate_json(r[0]) for r in rows]

    def latest_run(
        self, kinds: Iterable[RunKind] | None = None, finished_only: bool = True
    ) -> Run | None:
        for run in self.runs(limit=200, kinds=kinds):
            if not finished_only or run.status in (RunStatus.OK, RunStatus.PARTIAL):
                return run
        return None

    def save_facts(self, run_id: str, facts: dict[str, Any]) -> None:
        with self._conn() as c:
            c.execute(
                "UPDATE runs SET facts = ? WHERE id = ?", (json.dumps(facts, default=str), run_id)
            )

    def facts(self, run_id: str) -> dict[str, Any] | None:
        with self._conn() as c:
            row = c.execute("SELECT facts FROM runs WHERE id = ?", (run_id,)).fetchone()
        return json.loads(row[0]) if row and row[0] else None

    def save_report(self, run_id: str, report: dict[str, Any]) -> None:
        with self._conn() as c:
            c.execute(
                "UPDATE runs SET report = ? WHERE id = ?", (json.dumps(report, default=str), run_id)
            )

    def report(self, run_id: str) -> dict[str, Any] | None:
        with self._conn() as c:
            row = c.execute("SELECT report FROM runs WHERE id = ?", (run_id,)).fetchone()
        return json.loads(row[0]) if row and row[0] else None

    # -- findings ----------------------------------------------------------

    def save_findings(self, findings: Iterable[Finding]) -> int:
        rows = [
            (
                f.id,
                f.run_id,
                f.created_at.isoformat(),
                f.kind.value,
                f.severity.value,
                f.agent,
                f.status.value,
                f.due_date.isoformat() if f.due_date else None,
                f.dedupe_key,
                f.model_dump_json(),
            )
            for f in findings
        ]
        with self._conn() as c:
            c.executemany(
                "INSERT OR REPLACE INTO findings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows
            )
        return len(rows)

    def supersede_older(
        self,
        run_id: str,
        agents: Iterable[str] = (),
        keep_kinds: Iterable[FindingKind] = (),
    ) -> int:
        """Mark OPEN findings of earlier runs as superseded when run ``run_id``
        replaces them. A row is replaced when

        * the run has a finding with the same non-empty ``dedupe_key`` (the same
          ongoing issue, reported again), or
        * its ``agent`` is in ``agents``: the names of the agents (and ``"rules"``)
          that ran to completion in this run. What such an agent reported before
          and does not report now is no longer its view, so the older row leaves
          the open list instead of piling up run after run. Rows whose kind is in
          ``keep_kinds`` are exempt from this second rule (used for alerts that
          are deliberately not repeated while they still apply).

        The engine calls it right after saving a review's findings, so every
        other run's row is earlier; a row created after this run's findings is
        never touched. Acknowledged and dismissed rows are left alone. The rows
        keep their verification and are still scored. Returns how many were
        marked."""
        agent_names = sorted({a for a in agents if a})
        with self._conn() as c:
            rows = c.execute(
                "SELECT created_at, dedupe_key FROM findings WHERE run_id = ?", (run_id,)
            ).fetchall()
            keys = sorted({r[1] for r in rows if r[1]})
            if not rows or not (keys or agent_names):
                return 0
            last = max(r[0] for r in rows)
            clauses, args = [], []
            if keys:
                clauses.append(f"dedupe_key IN ({','.join('?' * len(keys))})")
                args += keys
            if agent_names:
                clause = f"agent IN ({','.join('?' * len(agent_names))})"
                args += agent_names
                kinds = sorted({FindingKind(k).value for k in keep_kinds})
                if kinds:
                    clause = f"({clause} AND kind NOT IN ({','.join('?' * len(kinds))}))"
                    args += kinds
                clauses.append(clause)
            older = c.execute(
                "SELECT id, json FROM findings WHERE run_id != ? AND status = ? "
                f"AND created_at <= ? AND ({' OR '.join(clauses)})",
                [run_id, FindingStatus.OPEN.value, last, *args],
            ).fetchall()
            for row in older:
                finding = Finding.model_validate_json(row[1])
                finding.status = FindingStatus.SUPERSEDED
                c.execute(
                    "UPDATE findings SET status = ?, json = ? WHERE id = ?",
                    (finding.status.value, finding.model_dump_json(), row[0]),
                )
        return len(older)

    def get_finding(self, finding_id: str) -> Finding | None:
        with self._conn() as c:
            row = c.execute("SELECT json FROM findings WHERE id = ?", (finding_id,)).fetchone()
        return Finding.model_validate_json(row[0]) if row else None

    def findings(
        self,
        run_id: str | None = None,
        statuses: Iterable[FindingStatus] | None = None,
        created_since: datetime | None = None,
        due_on_or_before: date | None = None,
        unscored_only: bool = False,
        dedupe_key: str | None = None,
        limit: int | None = None,
    ) -> list[Finding]:
        """Newest first. ``due_on_or_before`` + ``unscored_only`` selects what the
        retrospective has to score."""
        q = "SELECT f.json FROM findings f"
        if unscored_only:
            q += " LEFT JOIN outcomes o ON o.finding_id = f.id"
        q += " WHERE 1=1"
        args: list[Any] = []
        if unscored_only:
            q += " AND o.finding_id IS NULL"
        if run_id:
            q += " AND f.run_id = ?"
            args.append(run_id)
        if statuses is not None:
            ss = [FindingStatus(s).value for s in statuses]
            q += f" AND f.status IN ({','.join('?' * len(ss)) or 'NULL'})"
            args += ss
        if created_since:
            q += " AND f.created_at >= ?"
            args.append(created_since.isoformat())
        if due_on_or_before:
            q += " AND f.due_date IS NOT NULL AND f.due_date <= ?"
            args.append(due_on_or_before.isoformat())
        if dedupe_key:
            q += " AND f.dedupe_key = ?"
            args.append(dedupe_key)
        q += " ORDER BY f.created_at DESC, f.id"
        if limit:
            q += f" LIMIT {int(limit)}"
        with self._conn() as c:
            rows = c.execute(q, args).fetchall()
        return [Finding.model_validate_json(r[0]) for r in rows]

    def set_finding_status(self, finding_id: str, status: FindingStatus) -> bool:
        finding = self.get_finding(finding_id)
        if finding is None:
            return False
        finding.status = status
        self.save_findings([finding])
        return True

    def save_outcome(self, outcome: FindingOutcome) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO outcomes VALUES (?, ?, ?, ?)",
                (
                    outcome.finding_id,
                    outcome.scored_at.isoformat(),
                    outcome.result.value,
                    outcome.model_dump_json(),
                ),
            )

    def get_outcome(self, finding_id: str) -> FindingOutcome | None:
        with self._conn() as c:
            row = c.execute(
                "SELECT json FROM outcomes WHERE finding_id = ?", (finding_id,)
            ).fetchone()
        return FindingOutcome.model_validate_json(row[0]) if row else None

    def outcomes(self, scored_since: datetime | None = None) -> list[FindingOutcome]:
        q = "SELECT json FROM outcomes"
        args: list[Any] = []
        if scored_since:
            q += " WHERE scored_at >= ?"
            args.append(scored_since.isoformat())
        with self._conn() as c:
            rows = c.execute(q + " ORDER BY scored_at DESC", args).fetchall()
        return [FindingOutcome.model_validate_json(r[0]) for r in rows]

    # -- LLM call log ------------------------------------------------------

    def log_llm_call(self, record: LLMCallRecord) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO llm_calls VALUES (?, ?, ?, ?)",
                (record.id, record.run_id, record.started_at.isoformat(), record.model_dump_json()),
            )

    def llm_calls(self, run_id: str | None = None, limit: int = 200) -> list[LLMCallRecord]:
        q = "SELECT json FROM llm_calls"
        args: list[Any] = []
        if run_id:
            q += " WHERE run_id = ?"
            args.append(run_id)
        with self._conn() as c:
            rows = c.execute(q + " ORDER BY started_at DESC LIMIT ?", [*args, limit]).fetchall()
        return [LLMCallRecord.model_validate_json(r[0]) for r in rows]
