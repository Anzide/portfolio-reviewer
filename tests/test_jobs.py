import logging
import threading
import time
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import pytest

from portfolio_reviewer.config import ScheduleConfig
from portfolio_reviewer.jobs import (
    JobKind,
    JobManager,
    JobStatus,
    StageStatus,
    due_job,
    sleep_until_done,
)


class FakeEngine:
    def __init__(
        self,
        behaviour="ok",
        gate: threading.Event | None = None,
        last=None,
        broker_ready=True,
        last_snapshot=None,
    ):
        self.behaviour = behaviour
        self.gate = gate
        self.last = last or {}
        self.calls = 0
        self.started = threading.Event()
        self.broker_ready = broker_ready
        self.last_snapshot = last_snapshot
        self.status_calls = 0

    def status(self):
        self.status_calls += 1
        return SimpleNamespace(broker_ready=self.broker_ready, last_snapshot=self.last_snapshot)

    def run_job(self, kind, progress):
        self.calls += 1
        progress("sync", StageStatus.RUNNING, "reading broker")
        self.started.set()
        if self.gate:
            self.gate.wait(5)
        progress("sync", StageStatus.OK, "4 positions")
        if self.behaviour == "boom":
            progress("analytics", StageStatus.RUNNING, "")
            raise RuntimeError("Broker token expired. Create a new one in the IBKR portal.")
        if self.behaviour == "partial":
            progress("events", StageStatus.FAILED, "SEC is not reachable")
        return "run123"

    def last_run_started(self, kinds):
        times = [self.last[k] for k in kinds if k in self.last]
        return max(times) if times else None


def test_job_runs_and_records_stages():
    engine = FakeEngine()
    manager = JobManager(lambda: engine)
    manager.start(JobKind.MANUAL)
    state = sleep_until_done(manager)
    assert state.status is JobStatus.OK and state.run_id == "run123"
    assert [(s.name, s.status) for s in state.stages] == [("sync", StageStatus.OK)]
    assert state.stages[0].message == "4 positions" and state.stages[0].finished_at is not None
    assert manager.current() is None


def test_single_flight_returns_the_running_job():
    gate = threading.Event()
    engine = FakeEngine(gate=gate)
    manager = JobManager(lambda: engine)
    first = manager.start(JobKind.WEEKLY)
    second = manager.start(JobKind.DAILY)
    assert second.id == first.id and second.kind is JobKind.WEEKLY
    assert engine.started.wait(5)
    assert manager.current().stages[0].status is StageStatus.RUNNING
    gate.set()
    assert manager.wait(5).status is JobStatus.OK
    assert engine.calls == 1


def test_failure_and_partial_are_reported():
    manager = JobManager(lambda: FakeEngine("boom"))
    manager.start(JobKind.SYNC)
    state = sleep_until_done(manager)
    assert state.status is JobStatus.FAILED and "token expired" in state.error
    assert state.stages[-1].name == "analytics" and state.stages[-1].status is StageStatus.FAILED

    manager = JobManager(lambda: FakeEngine("partial"))
    manager.start(JobKind.DAILY)
    assert sleep_until_done(manager).status is JobStatus.PARTIAL


def test_sleep_until_done_without_a_job():
    with pytest.raises(RuntimeError):
        sleep_until_done(JobManager(lambda: FakeEngine()))


def _local(y, m, d, hh, mm):
    return datetime(y, m, d, hh, mm)


def _utc_of_local(local: datetime) -> datetime:
    return local.astimezone().astimezone(UTC)


def test_due_job_rules():
    schedule = ScheduleConfig(daily_at="07:30", weekly_on="sat")
    # 2026-12-12 is a Saturday.
    sat_morning = _local(2026, 12, 12, 8, 0)
    assert due_job(schedule, sat_morning, FakeEngine()) is JobKind.WEEKLY

    done_weekly = FakeEngine(last={"weekly": _utc_of_local(_local(2026, 12, 12, 7, 31))})
    assert due_job(schedule, sat_morning, done_weekly) is None
    # Sunday before 07:30: Saturday's weekly also covered Saturday's daily slot.
    assert due_job(schedule, _local(2026, 12, 13, 7, 0), done_weekly) is None
    # Sunday after 07:30: the daily is due, the weekly is not.
    assert due_job(schedule, _local(2026, 12, 13, 9, 0), done_weekly) is JobKind.DAILY

    # Server was down over the weekend: on Monday the missed weekly catches up first.
    stale = FakeEngine(
        last={
            "weekly": _utc_of_local(_local(2026, 12, 5, 7, 31)),
            "daily": _utc_of_local(_local(2026, 12, 11, 7, 31)),
        }
    )
    assert due_job(schedule, _local(2026, 12, 14, 10, 0), stale) is JobKind.WEEKLY

    # A manual full review after the weekly slot counts as the weekly.
    manual = FakeEngine(last={"manual": _utc_of_local(_local(2026, 12, 12, 20, 0))})
    assert due_job(schedule, _local(2026, 12, 12, 21, 0), manual) is None


def test_scheduler_starts_nothing_on_an_app_that_is_not_set_up():
    schedule = ScheduleConfig(daily_at="07:30", weekly_on="sat")
    sat_morning = _local(2026, 12, 12, 8, 0)
    bare = FakeEngine(broker_ready=False)
    assert due_job(schedule, sat_morning, bare) is None
    # An imported snapshot is enough to review, without a broker.
    imported = FakeEngine(broker_ready=False, last_snapshot=date(2026, 12, 11))
    assert due_job(schedule, sat_morning, imported) is JobKind.WEEKLY
    # Nothing due: the status (a slower call) is not asked for at all.
    done = FakeEngine(
        broker_ready=False, last={"weekly": _utc_of_local(_local(2026, 12, 12, 7, 31))}
    )
    assert due_job(schedule, sat_morning, done) is None and done.status_calls == 0


class Clock:
    def __init__(self, start: datetime):
        self.value = start
        self.lock = threading.Lock()

    def __call__(self) -> datetime:
        with self.lock:
            return self.value

    def advance(self, delta: timedelta) -> None:
        with self.lock:
            self.value += delta


def _wait_for(condition, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


def test_failed_scheduled_job_is_retried_hourly_and_logged_in_one_line(caplog, capsys):
    engine = FakeEngine("boom")  # never records a run, so it stays due
    manager = JobManager(lambda: engine)
    clock = Clock(_local(2026, 12, 12, 8, 0))
    caplog.set_level(logging.WARNING, logger="portfolio_reviewer.jobs")
    manager.start_scheduler(ScheduleConfig(), now=clock, poll_seconds=0.01)
    try:
        assert _wait_for(lambda: manager.last() is not None)
        time.sleep(0.2)  # many polls: no second attempt within the hour
        assert engine.calls == 1
        clock.advance(timedelta(minutes=59))
        time.sleep(0.2)
        assert engine.calls == 1
        clock.advance(timedelta(minutes=2))
        assert _wait_for(lambda: engine.calls == 2)
    finally:
        manager.stop_scheduler()
    lines = [r for r in caplog.records if r.name == "portfolio_reviewer.jobs"]
    assert lines and all("\n" not in r.getMessage() and r.exc_info is None for r in lines)
    assert "token expired" in lines[0].getMessage().lower()
    assert "Traceback" not in capsys.readouterr().err


def test_scheduler_tick_failure_is_logged_once_and_held_back(caplog, capsys):
    attempts = []

    def broken_factory():
        attempts.append(1)
        raise RuntimeError("config.toml: general.language: Input should be 'en' or 'zh'")

    manager = JobManager(broken_factory)
    clock = Clock(_local(2026, 12, 12, 8, 0))
    caplog.set_level(logging.WARNING, logger="portfolio_reviewer.jobs")
    manager.start_scheduler(ScheduleConfig(), now=clock, poll_seconds=0.01)
    try:
        assert _wait_for(lambda: len(attempts) >= 1)
        time.sleep(0.2)
        assert len(attempts) == 1
        clock.advance(timedelta(hours=1))
        assert _wait_for(lambda: len(attempts) == 2)
    finally:
        manager.stop_scheduler()
    messages = [r.getMessage() for r in caplog.records if r.name == "portfolio_reviewer.jobs"]
    assert messages[0] == (
        "scheduler check failed: RuntimeError: config.toml: general.language: "
        "Input should be 'en' or 'zh'"
    )
    assert "Traceback" not in capsys.readouterr().err
