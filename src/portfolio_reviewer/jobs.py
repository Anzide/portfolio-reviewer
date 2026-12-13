"""Background jobs for the local server: one job at a time, with visible progress.

The web UI starts a job (sync, review, scoring), polls ``current()`` and shows
the stage list. The scheduler starts the daily and weekly reviews while the
server is up and catches up on start when one was missed. It starts nothing
while the app is not set up (the broker is not ready and no snapshot exists),
retries a failed scheduled job at most hourly, and logs each failure in one
line without a traceback.

The engine is reached through ``EngineLike`` so this module does not import it.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Any, Protocol

from pydantic import Field

from .config import ScheduleConfig
from .models import Model
from .store.db import new_id, utcnow

log = logging.getLogger(__name__)

# A failed scheduled job (or a scheduler tick that failed) is retried after this.
SCHEDULE_RETRY = timedelta(hours=1)


class JobKind(StrEnum):
    SYNC = "sync"  # broker sync only
    DAILY = "daily"  # sync + light review
    WEEKLY = "weekly"  # sync + full review
    MANUAL = "manual"  # sync + full review, started by the user
    SCORING = "scoring"  # score due findings


class StageStatus(StrEnum):
    RUNNING = "running"
    OK = "ok"
    SKIPPED = "skipped"
    FAILED = "failed"


class StageState(Model):
    name: str  # stable id, e.g. "sync", "prices", "events", "analytics", "agents"
    status: StageStatus
    message: str = ""  # user-facing, short
    started_at: datetime
    finished_at: datetime | None = None


class JobStatus(StrEnum):
    RUNNING = "running"
    OK = "ok"
    PARTIAL = "partial"  # finished, some stage failed
    FAILED = "failed"


class JobState(Model):
    id: str
    kind: JobKind
    status: JobStatus
    started_at: datetime
    finished_at: datetime | None = None
    stages: list[StageState] = Field(default_factory=list)
    run_id: str | None = None  # the review run this job produced
    error: str | None = None  # user-facing


# The engine reports progress as (stage name, status, message).
Progress = Callable[[str, StageStatus, str], None]


class EngineLike(Protocol):
    def run_job(self, kind: JobKind, progress: Progress) -> str | None:
        """Run the whole job synchronously, reporting stages through ``progress``.
        Returns the review run id when the job produced one. Raises on a failure
        that stops the job; the exception text must be safe to show the user."""
        ...

    def last_run_started(self, kinds: tuple[str, ...]) -> datetime | None:
        """Start time (UTC) of the most recent finished run of any of ``kinds``
        (a failed run counts for an hour after its start only)."""
        ...

    def status(self) -> Any:
        """``review.models.EngineStatus``; the scheduler reads ``broker_ready``
        and ``last_snapshot``."""
        ...


class JobManager:
    """Runs at most one job at a time on a background thread."""

    def __init__(self, engine_factory: Callable[[], EngineLike]):
        self._engine_factory = engine_factory
        self._lock = threading.Lock()
        self._current: JobState | None = None
        self._last: JobState | None = None
        self._thread: threading.Thread | None = None
        self._scheduler: threading.Thread | None = None
        self._stop = threading.Event()

    # -- jobs ----------------------------------------------------------------

    def start(self, kind: JobKind) -> JobState:
        """Start a job, or return the one already running (single flight)."""
        with self._lock:
            if self._current is not None and self._current.status is JobStatus.RUNNING:
                return self._current.model_copy(deep=True)
            job = JobState(id=new_id(), kind=kind, status=JobStatus.RUNNING, started_at=utcnow())
            self._current = job
            self._thread = threading.Thread(
                target=self._run, args=(job,), name=f"pfr-job-{kind.value}", daemon=True
            )
            self._thread.start()
            return job.model_copy(deep=True)

    def current(self) -> JobState | None:
        """The running job, if any."""
        with self._lock:
            if self._current is not None and self._current.status is JobStatus.RUNNING:
                return self._current.model_copy(deep=True)
            return None

    def last(self) -> JobState | None:
        """The most recently finished job."""
        with self._lock:
            return self._last.model_copy(deep=True) if self._last else None

    def wait(self, timeout: float | None = None) -> JobState | None:
        """Block until the running job ends (used by tests and the CLI)."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return self.last()

    def _progress(self, job: JobState) -> Progress:
        def report(name: str, status: StageStatus, message: str = "") -> None:
            with self._lock:
                now = utcnow()
                for stage in job.stages:
                    if stage.name == name:
                        stage.status = status
                        stage.message = message
                        if status is not StageStatus.RUNNING:
                            stage.finished_at = now
                        return
                job.stages.append(
                    StageState(
                        name=name,
                        status=status,
                        message=message,
                        started_at=now,
                        finished_at=None if status is StageStatus.RUNNING else now,
                    )
                )

        return report

    def _run(self, job: JobState) -> None:
        error: str | None = None
        run_id: str | None = None
        try:
            run_id = self._engine_factory().run_job(job.kind, self._progress(job))
        except Exception as exc:  # the job thread must always record how it ended
            error = str(exc) or type(exc).__name__
            log.warning("%s job failed: %s", job.kind.value, _one_line(exc))
        with self._lock:
            now = utcnow()
            for stage in job.stages:
                if stage.status is StageStatus.RUNNING:
                    stage.status = StageStatus.FAILED if error else StageStatus.OK
                    stage.finished_at = now
            job.finished_at = now
            job.run_id = run_id
            job.error = error
            if error:
                job.status = JobStatus.FAILED
            elif any(s.status is StageStatus.FAILED for s in job.stages):
                job.status = JobStatus.PARTIAL
            else:
                job.status = JobStatus.OK
            self._last = job

    # -- scheduler -----------------------------------------------------------

    def start_scheduler(
        self,
        schedule: ScheduleConfig,
        *,
        now: Callable[[], datetime] = datetime.now,
        poll_seconds: float = 60.0,
    ) -> None:
        """Start the daily / weekly reviews while the server is up. ``now`` returns
        local wall-clock time. A run that was missed while the server was down is
        started at the first poll. When a job the scheduler started fails, or a
        tick itself fails (for example the engine cannot be built from a broken
        config), nothing is started for ``SCHEDULE_RETRY``."""
        if not schedule.enabled or self._scheduler is not None:
            return
        self._stop.clear()

        def loop() -> None:
            hold_until: datetime | None = None
            started: str | None = None  # id of the job this loop started last
            while not self._stop.is_set():
                try:
                    if started is not None:
                        last = self.last()
                        if last is None or last.id != started:
                            # Still running: nothing else can start meanwhile.
                            self._stop.wait(poll_seconds)
                            continue
                        if last.status is JobStatus.FAILED:
                            hold_until = now() + SCHEDULE_RETRY
                        started = None
                    if hold_until is None or now() >= hold_until:
                        hold_until = None
                        kind = due_job(schedule, now(), self._engine_factory())
                        if kind is not None:
                            started = self.start(kind).id
                except Exception as exc:  # a scheduler tick must never kill the loop
                    log.warning("scheduler check failed: %s", _one_line(exc))
                    hold_until = now() + SCHEDULE_RETRY
                self._stop.wait(poll_seconds)

        self._scheduler = threading.Thread(target=loop, name="pfr-scheduler", daemon=True)
        self._scheduler.start()

    def stop_scheduler(self) -> None:
        thread = self._scheduler
        self._stop.set()
        self._scheduler = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5)

    def restart_scheduler(self, schedule: ScheduleConfig, **kwargs: Any) -> None:
        """Apply a changed schedule without restarting the server."""
        self.stop_scheduler()
        self.start_scheduler(schedule, **kwargs)


_WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


def _one_line(exc: BaseException) -> str:
    """``Type: message`` on one line, for the log."""
    text = " ".join(str(exc).split())
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def ready_to_review(engine: Any) -> bool:
    """Whether a scheduled review can do anything: the broker is ready or a
    snapshot exists (``engine.status()``)."""
    status = engine.status()
    return bool(status.broker_ready or status.last_snapshot is not None)


def due_job(schedule: ScheduleConfig, local_now: datetime, engine: Any) -> JobKind | None:
    """Which scheduled job should start at ``local_now``, if any.

    The weekly review is due once the configured weekday's ``daily_at`` time has
    passed and no weekly (or manual) review has started since then. On other
    days the daily review is due once ``daily_at`` has passed and no review of
    any kind has started since. A weekly review also counts as that day's daily.
    Nothing is due while the app is not set up (``ready_to_review``); a failed
    run stops counting an hour after it started (``Engine.last_run_started``),
    so a failing scheduled review is retried at most hourly.
    """
    kind = _due_kind(schedule, local_now, engine)
    if kind is None or not ready_to_review(engine):
        return None
    return kind


def _due_kind(schedule: ScheduleConfig, local_now: datetime, engine: Any) -> JobKind | None:
    hour, minute = (int(part) for part in schedule.daily_at.split(":"))
    today_slot = local_now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    last_slot = today_slot if local_now >= today_slot else today_slot - timedelta(days=1)

    def started_since(slot: datetime, kinds: tuple[str, ...]) -> bool:
        last = engine.last_run_started(kinds)
        if last is None:
            return False
        # Stored times are UTC-aware; compare in local wall-clock time.
        local_last = last.astimezone().replace(tzinfo=None) if last.tzinfo else last
        return local_last >= slot.replace(tzinfo=None)

    weekly_day = _WEEKDAYS.index(schedule.weekly_on)
    days_back = (last_slot.weekday() - weekly_day) % 7
    weekly_slot = last_slot - timedelta(days=days_back)
    if not started_since(weekly_slot, ("weekly", "manual")):
        return JobKind.WEEKLY
    if not started_since(last_slot, ("daily", "weekly", "manual")):
        return JobKind.DAILY
    return None


def sleep_until_done(manager: JobManager, poll: float = 0.2, timeout: float = 3600.0) -> JobState:
    """Convenience for the CLI: wait for the running job and return its final state."""
    deadline = time.monotonic() + timeout
    while manager.current() is not None and time.monotonic() < deadline:
        time.sleep(poll)
    state = manager.last()
    if state is None:
        raise RuntimeError("no job has run")
    return state
