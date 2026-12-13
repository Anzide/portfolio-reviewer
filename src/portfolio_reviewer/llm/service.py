"""``LLMService``: one structured answer per agent call, validated, with retry
and fail-over along the agent's backend chain.

Policy (research ``llm-backends.md`` section 8, binding):

1. The chain is ``config.llm.chain_for(agent)`` (disabled backends already
   removed). Backends that are not installed or not signed in are skipped.
   A backend's ``status()`` result is kept for ``STATUS_TTL_S`` when it is
   usable and for ``STATUS_RECHECK_S`` when it is not, so a user who installs
   or signs in and reloads the page sees it without a restart. A stale result
   from a check that took ``SLOW_STATUS_S`` or longer is served as it is while
   a background thread checks again, so a hanging CLI does not hold up page
   loads. ``status_all(refresh=True)`` re-checks everything at once.
2. Every answer is validated by the app (``llm.schema.validate_output``:
   jsonschema plus the pydantic model), whatever the backend claims.
3. ``InvalidOutput``: one repair attempt on the same backend, as a fresh call
   with the first validation errors appended to the prompt. A second failure
   fails over.
4. ``BackendTimeout`` / ``BackendQuotaExceeded`` / ``BackendFailed``: fail over.
   A quota error also rests that backend for ``quota_cooldown_s``.
5. ``BackendNotAuthenticated`` / ``BackendNotInstalled``: no retry; the backend
   is marked unavailable for ``UNAVAILABLE_TTL_S`` (see ``unavailable()``), or
   until ``status_all(refresh=True)``.
6. ``BackendRefused``: no retry on the same vendor; the remaining backends of
   that vendor are skipped.
7. ``BackendMisconfigured`` (and any error with ``failover = False``) is raised
   at once: failing over would hide a configuration or programming error.
8. At most 2 attempts per backend and 4 per request.
9. Every attempt is logged as an ``LLMCallRecord``: metadata only, never prompt
   text. The cost is stored with its basis: ``cost_basis="actual"`` for money
   the backend reports as charged (the Anthropic API), ``"estimate"`` for a
   list-price figure on a subscription, which is not money spent (shown as
   estimated and kept out of cost totals). An answer that fails validation
   still cost something and is logged with its figure. A missing or non-finite
   figure, a figure without a basis, and an attempt that returned no answer
   store ``cost_usd=None`` with ``cost_basis="none"``.

Per-agent overrides (``[llm.agents.<role>]``), as ``_overrides`` applies them:

* ``chain``, when not empty, replaces ``llm.chain`` for that agent.
* "The first backend" is the first entry of ``config.llm.chain_for(agent)``:
  that chain with the backends turned off in settings removed. It is fixed by
  the settings, not by what happens during the call. If that backend is
  skipped (not installed, not signed in, resting after a usage limit, marked
  unavailable), no backend gets the agent's model. ``avoid_vendor`` moving it
  to the end of the order does not change which backend it is.
* ``model`` goes to the first backend only. Every other backend gets
  ``LLMRequest.model = None`` and uses its own ``[llm.backends.<name>]``
  model: model names are backend-specific ("opus" means nothing to Codex).
* ``effort`` goes to the first backend as written. A value that backend does
  not accept raises ``BackendMisconfigured``, which stops the request instead
  of hiding the setting. A later backend gets the effort only when the value
  is in its ``efforts`` attribute (a backend without that attribute never gets
  it); otherwise it gets ``None`` and uses its own configured effort, so
  fail-over keeps working when an override is set.
* An empty ``model`` or ``effort`` means not set. Without an
  ``[llm.agents.<role>]`` entry every backend uses its own settings.

``avoid_vendor`` (used by the critic) moves backends of that vendor to the end
of the chain. When only that vendor is available the call still runs and the
result carries a warning; ``result.vendor`` tells the caller which vendor
answered.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import threading
import time
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel

from ..config import AgentLLMConfig, Config, LLMBackendConfig
from ..i18n import Text, agent_label, tr
from ..store.db import LLMCallRecord, Store, new_id, utcnow
from .base import (
    BackendNotAuthenticated,
    BackendNotInstalled,
    BackendQuotaExceeded,
    BackendRefused,
    BackendStatus,
    InvalidOutput,
    LLMBackend,
    LLMError,
    LLMRequest,
    LLMResult,
    Usage,
    Vendor,
)
from .schema import portable_schema, validate_output

log = logging.getLogger(__name__)

MAX_ATTEMPTS_PER_BACKEND = 2
MAX_ATTEMPTS_PER_REQUEST = 4
STATUS_TIMEOUT_S = 45.0
STATUS_TTL_S = 300.0  # a usable status is kept this long
STATUS_RECHECK_S = 5.0  # an unusable one only this long: the user may be signing in
SLOW_STATUS_S = 2.0  # checks this slow are repeated in the background when stale
UNAVAILABLE_TTL_S = 60.0  # how long a failed call's "not signed in" mark lasts
REPAIR_ERRORS_SHOWN = 5
REPAIR_TEXT_LIMIT = 2000  # characters of validation errors fed back
LOG_ERROR_LIMIT = 300

MESSAGES: dict[str, Text] = {
    "no_backend": {
        "en": "No LLM backend is available for the '{agent}' agent.",
        "zh": "没有可用于“{agent}” agent 的模型后端。",
    },
    "all_failed": {
        "en": "Every LLM backend failed for the '{agent}' agent.",
        "zh": "“{agent}” agent 的所有模型后端都失败了。",
    },
    "empty_chain": {
        "en": "Every backend in this agent's chain is turned off in settings.",
        "zh": "这个 agent 的后端列表在设置中全部被关闭。",
    },
    "not_registered": {
        "en": "not available in this version of the app",
        "zh": "当前版本的应用不支持",
    },
    "not_installed": {"en": "not installed. {hint}", "zh": "未安装。{hint}"},
    "not_signed_in": {"en": "not signed in. {hint}", "zh": "未登录。{hint}"},
    "quota_rest": {
        "en": "hit a usage limit recently; resting for {minutes} more minutes",
        "zh": "最近达到用量上限，还需等待 {minutes} 分钟",
    },
    "refused_vendor": {
        "en": "skipped: another backend from the same vendor declined",
        "zh": "已跳过：同一厂商的另一个后端拒绝了回答",
    },
    "budget": {
        "en": "skipped: the attempt limit for one request was reached",
        "zh": "已跳过：单次请求的尝试次数已用完",
    },
    "web_off_global": {
        "en": "Web search is turned off in settings, so this agent ran without it.",
        "zh": "设置中关闭了网络搜索，这个 agent 未使用网络搜索。",
    },
    "web_unsupported": {
        "en": "{backend} cannot search the web, so this answer used no web search.",
        "zh": "{backend} 不能联网搜索，这次回答未使用网络搜索。",
    },
    "same_vendor": {
        "en": "No backend from a vendor other than {vendor} was available, so {backend} "
        "(also {vendor}) was used.",
        "zh": "没有 {vendor} 以外厂商的可用后端，因此使用了同属 {vendor} 的 {backend}。",
    },
    "status_timeout": {
        "en": "The status check did not finish within {seconds} s.",
        "zh": "状态检查在 {seconds} 秒内没有完成。",
    },
    "status_failed": {
        "en": "The status check failed ({reason}).",
        "zh": "状态检查失败（{reason}）。",
    },
    "failover": {
        "en": "Answered by {backend} after other backends failed: {failed}.",
        "zh": "其他后端失败后由 {backend} 回答：{failed}。",
    },
}

# What to tell the user per backend. A backend may also carry its own
# ``setup_hints`` attribute ({"install": Text, "login": Text}); it wins.
SETUP_HINTS: dict[str, dict[str, Text]] = {
    "claude_code": {
        "install": {
            "en": "Install Claude Code (https://code.claude.com), run 'claude' and sign in "
            "with /login.",
            "zh": "请安装 Claude Code（https://code.claude.com），运行 claude 并用 /login 登录。",
        },
        "login": {
            "en": "Run 'claude' in a terminal and sign in with /login.",
            "zh": "请在终端运行 claude，并用 /login 登录。",
        },
    },
    "codex": {
        "install": {
            "en": "Install the Codex CLI (https://developers.openai.com/codex) and run "
            "'codex login'.",
            "zh": "请安装 Codex CLI（https://developers.openai.com/codex），并运行 codex login。",
        },
        "login": {
            "en": "Run 'codex login' in a terminal.",
            "zh": "请在终端运行 codex login。",
        },
    },
    "agy": {
        "install": {
            "en": "Install the Antigravity CLI (https://antigravity.google) and run 'agy login'.",
            "zh": "请安装 Antigravity CLI（https://antigravity.google），并运行 agy login。",
        },
        "login": {
            "en": "Run 'agy login' in a terminal.",
            "zh": "请在终端运行 agy login。",
        },
    },
    "anthropic_api": {
        "install": {
            "en": "Run 'ant auth login', or enter an Anthropic API key in settings "
            "(or set ANTHROPIC_API_KEY).",
            "zh": "请运行 ant auth login，或在设置中填写 Anthropic API key"
            "（也可设置 ANTHROPIC_API_KEY）。",
        },
        "login": {
            "en": "Run 'ant auth login', or enter an Anthropic API key in settings "
            "(or set ANTHROPIC_API_KEY).",
            "zh": "请运行 ant auth login，或在设置中填写 Anthropic API key"
            "（也可设置 ANTHROPIC_API_KEY）。",
        },
    },
}
_GENERIC_HINT: dict[str, Text] = {
    "install": {"en": "Install it and sign in.", "zh": "请安装并登录。"},
    "login": {"en": "Sign in to it.", "zh": "请登录。"},
}


class NoBackendAvailable(LLMError):
    """No backend in the agent's chain can be used. ``reasons`` maps backend
    name to a sentence that says what to install or sign in to."""

    failover = False

    def __init__(self, message: str, reasons: dict[str, str]):
        super().__init__(message)
        self.reasons = reasons


class AllBackendsFailed(LLMError):
    """Backends were tried and none produced a valid answer. ``errors`` maps
    backend name to its last error."""

    failover = False

    def __init__(self, message: str, errors: dict[str, str]):
        super().__init__(message)
        self.errors = errors


class LLMService:
    def __init__(
        self,
        config: Config,
        store: Store | None,
        backends: Mapping[str, LLMBackend] | None = None,
        *,
        quota_cooldown_s: float = 600.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        """``store`` may be ``None`` (no call log, for example a connection test).
        ``backends`` defaults to ``llm.make_backends(config)``."""
        if backends is None:
            from . import make_backends

            backends = make_backends(config)
        self.config = config
        self.store = store
        self.backends: dict[str, LLMBackend] = dict(backends)
        self.quota_cooldown_s = quota_cooldown_s
        self._clock = clock
        self._status: dict[str, _Checked] = {}
        self._unavailable: dict[str, tuple[str, float]] = {}  # name -> (reason, until)
        self._refresh_lock = threading.Lock()
        self._refreshing: set[str] = set()
        self._status_threads: list[threading.Thread] = []
        self._quota_until: dict[str, float] = {}
        self._loop_state: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _LoopState] = (
            weakref.WeakKeyDictionary()
        )

    @property
    def lang(self) -> str:
        return self.config.general.language

    # -- status ------------------------------------------------------------

    async def status_all(self, refresh: bool = False) -> dict[str, BackendStatus]:
        """Status of every registered backend (enabled or not), checked
        concurrently. Results are cached as the module docstring describes;
        ``refresh=True`` re-checks every backend now and clears the
        "unavailable" and quota marks set by earlier failures."""
        if refresh:
            self._status.clear()
            self._unavailable.clear()
            self._quota_until.clear()
        names = list(self.backends)
        results = await asyncio.gather(*(self._status_of(n) for n in names))
        return dict(zip(names, results, strict=True))

    def unavailable(self) -> dict[str, str]:
        """Backends a failed call marked unusable within the last
        ``UNAVAILABLE_TTL_S``, with the reason (for a banner)."""
        names = list(self._unavailable)
        reasons = {name: self._unavailable_reason(name) for name in names}
        return {name: reason for name, reason in reasons.items() if reason is not None}

    def _unavailable_reason(self, name: str) -> str | None:
        mark = self._unavailable.get(name)
        if mark is None:
            return None
        reason, until = mark
        if self._clock() < until:
            return reason
        self._unavailable.pop(name, None)
        return None

    def _mark_unavailable(self, name: str, reason: str) -> None:
        self._unavailable[name] = (reason, self._clock() + UNAVAILABLE_TTL_S)

    async def _status_of(self, name: str) -> BackendStatus:
        checked = self._status.get(name)
        if checked is not None:
            if self._fresh(checked):
                return checked.status
            if checked.took >= SLOW_STATUS_S:
                self._refresh_in_background(name)
                return checked.status
        async with self._state().lock(name):
            current = self._status.get(name)
            if current is not None and current is not checked:
                return current.status  # a concurrent caller has just checked
            return await self._probe(name)

    def _fresh(self, checked: _Checked) -> bool:
        ttl = STATUS_TTL_S if checked.status.usable else STATUS_RECHECK_S
        return self._clock() - checked.at < ttl

    async def _probe(self, name: str) -> BackendStatus:
        backend = self.backends[name]
        t0 = self._clock()
        try:
            status = await asyncio.wait_for(backend.status(), STATUS_TIMEOUT_S)
        except TimeoutError:
            detail = tr(MESSAGES["status_timeout"], self.lang, seconds=f"{STATUS_TIMEOUT_S:g}")
            status = BackendStatus(True, None, None, detail)
        except LLMError as exc:
            detail = tr(MESSAGES["status_failed"], self.lang, reason=_short(exc))
            status = BackendStatus(True, None, None, detail)
        now = self._clock()
        self._status[name] = _Checked(status, at=now, took=max(0.0, now - t0))
        return status

    def _refresh_in_background(self, name: str) -> None:
        """Check ``name`` again in a thread with its own event loop; the caller
        keeps the stale result. At most one such check per backend at a time."""
        with self._refresh_lock:
            if name in self._refreshing:
                return
            self._refreshing.add(name)
            thread = threading.Thread(
                target=self._refresh_worker, args=(name,), name=f"llm-status-{name}", daemon=True
            )
            self._status_threads = [t for t in self._status_threads if t.is_alive()]
            self._status_threads.append(thread)
        thread.start()

    def _refresh_worker(self, name: str) -> None:
        try:
            asyncio.run(self._probe(name))
        except Exception:
            # A bug in a backend's status(); the stale result stays in place.
            log.exception("background status check of %s failed", name)
        finally:
            with self._refresh_lock:
                self._refreshing.discard(name)

    # -- the one entry point ---------------------------------------------------

    async def run_structured[M: BaseModel](
        self,
        agent: str,
        system_prompt: str,
        user_prompt: str,
        output_model: type[M],
        *,
        allow_web_search: bool = False,
        avoid_vendor: Vendor | str | None = None,
        run_id: str | None = None,
    ) -> tuple[M, LLMResult]:
        """Ask the agent's backends for one ``output_model`` object.

        Returns the validated instance and the ``LLMResult`` of the attempt that
        produced it (``attempts`` counts every attempt of this request; warnings
        include fail-overs, the same-vendor fallback and web-search limits).
        Raises ``NoBackendAvailable``, ``AllBackendsFailed`` or a non-fail-over
        ``LLMError`` such as ``BackendMisconfigured``; ``schema.SchemaError`` if
        ``output_model`` is not portable.
        """
        schema = portable_schema(output_model)
        llm = self.config.llm
        agent_cfg = llm.agents.get(agent)
        warnings: list[str] = []
        web = allow_web_search and llm.allow_web_search
        if allow_web_search and not llm.allow_web_search:
            warnings.append(tr(MESSAGES["web_off_global"], self.lang))

        chain = llm.chain_for(agent)
        first = chain[0] if chain else None
        candidates, skipped = await self._candidates(chain)
        if not candidates:
            raise self._no_backend(agent, skipped)
        if avoid_vendor is not None:
            avoid = Vendor(avoid_vendor)
            others = [c for c in candidates if c[1].vendor != avoid]
            same = [c for c in candidates if c[1].vendor == avoid]
            candidates = others + same

        failures: dict[str, str] = {}
        refused: set[Vendor] = set()
        total = 0
        for name, backend in candidates:
            if backend.vendor in refused:
                failures[name] = tr(MESSAGES["refused_vendor"], self.lang)
                continue
            if total >= MAX_ATTEMPTS_PER_REQUEST:
                failures[name] = tr(MESSAGES["budget"], self.lang)
                continue
            marked = self._unavailable_reason(name)
            if marked is not None:
                # Marked by a concurrent request since the chain was built.
                failures[name] = marked
                continue
            if self._resting(name):
                minutes = max(1, round((self._quota_until[name] - self._clock()) / 60))
                failures[name] = tr(MESSAGES["quota_rest"], self.lang, minutes=minutes)
                continue
            repair: list[str] | None = None
            model, effort = _overrides(name, backend, first, agent_cfg)
            for attempt in range(1, MAX_ATTEMPTS_PER_BACKEND + 1):
                if total >= MAX_ATTEMPTS_PER_REQUEST:
                    break
                total += 1
                request = LLMRequest(
                    system_prompt=system_prompt,
                    user_prompt=_with_repair(user_prompt, repair),
                    json_schema=schema,
                    allow_web_search=web and backend.capabilities.web_search,
                    timeout_s=float(llm.timeout_s),
                    model=model,
                    effort=effort,
                    agent=agent,
                )
                outcome = await self._attempt(name, backend, request, output_model, run_id, attempt)
                if not isinstance(outcome, LLMError):
                    instance, result = outcome
                    extra = list(warnings)
                    if web and not backend.capabilities.web_search:
                        extra.append(tr(MESSAGES["web_unsupported"], self.lang, backend=name))
                    if avoid_vendor is not None and backend.vendor == Vendor(avoid_vendor):
                        extra.append(
                            tr(
                                MESSAGES["same_vendor"],
                                self.lang,
                                vendor=backend.vendor.value,
                                backend=name,
                            )
                        )
                    failures.pop(name, None)  # its own repaired first attempt
                    if failures:
                        failed = "; ".join(f"{n}: {e}" for n, e in failures.items())
                        extra.append(
                            tr(MESSAGES["failover"], self.lang, backend=name, failed=failed)
                        )
                    result.attempts = total
                    result.warnings = [*extra, *result.warnings]
                    return instance, result
                error = outcome
                if not error.failover:
                    raise error
                # Recorded now: the request budget may end this backend's turn
                # before its repair attempt.
                failures[name] = _short(error)
                if error.retry_same and attempt < MAX_ATTEMPTS_PER_BACKEND:
                    repair = error.errors if isinstance(error, InvalidOutput) else [str(error)]
                    continue
                if isinstance(error, BackendNotInstalled):
                    hint = self._hint(name, "install")
                    self._mark_unavailable(
                        name, tr(MESSAGES["not_installed"], self.lang, hint=hint)
                    )
                elif isinstance(error, BackendNotAuthenticated):
                    hint = self._hint(name, "login")
                    self._mark_unavailable(
                        name, tr(MESSAGES["not_signed_in"], self.lang, hint=hint)
                    )
                elif isinstance(error, BackendQuotaExceeded):
                    self._quota_until[name] = self._clock() + self.quota_cooldown_s
                elif isinstance(error, BackendRefused):
                    refused.add(backend.vendor)
                failures[name] = _short(error)
                break
        message = tr(MESSAGES["all_failed"], self.lang, agent=agent_label(agent, self.lang))
        details = "\n".join(f"- {n}: {e}" for n, e in failures.items())
        raise AllBackendsFailed(f"{message}\n{details}" if details else message, failures)

    # -- internals -----------------------------------------------------------

    async def _candidates(
        self, chain: list[str]
    ) -> tuple[list[tuple[str, LLMBackend]], dict[str, str]]:
        usable: list[tuple[str, LLMBackend]] = []
        skipped: dict[str, str] = {}
        registered = [n for n in chain if n in self.backends]
        for name in chain:
            if name not in self.backends:
                skipped[name] = tr(MESSAGES["not_registered"], self.lang)
        statuses = await asyncio.gather(*(self._status_of(n) for n in registered))
        for name, status in zip(registered, statuses, strict=True):
            marked = self._unavailable_reason(name)
            if marked is not None:
                skipped[name] = marked
            elif not status.installed:
                hint = self._hint(name, "install")
                skipped[name] = tr(MESSAGES["not_installed"], self.lang, hint=hint)
            elif status.authenticated is False:
                hint = self._hint(name, "login")
                skipped[name] = tr(MESSAGES["not_signed_in"], self.lang, hint=hint)
            elif self._resting(name):
                minutes = max(1, round((self._quota_until[name] - self._clock()) / 60))
                skipped[name] = tr(MESSAGES["quota_rest"], self.lang, minutes=minutes)
            else:
                usable.append((name, self.backends[name]))
        return usable, skipped

    def _resting(self, name: str) -> bool:
        until = self._quota_until.get(name)
        return until is not None and self._clock() < until

    def _hint(self, name: str, kind: str) -> str:
        own = getattr(self.backends.get(name), "setup_hints", None)
        hints = own if isinstance(own, dict) and kind in own else SETUP_HINTS.get(name)
        return tr((hints or _GENERIC_HINT)[kind], self.lang)

    def _no_backend(self, agent: str, skipped: dict[str, str]) -> NoBackendAvailable:
        message = tr(MESSAGES["no_backend"], self.lang, agent=agent_label(agent, self.lang))
        if not skipped:
            reasons = {"*": tr(MESSAGES["empty_chain"], self.lang)}
        else:
            reasons = dict(skipped)
        lines = "\n".join(f"- {n}: {r}" if n != "*" else f"- {r}" for n, r in reasons.items())
        return NoBackendAvailable(f"{message}\n{lines}", reasons)

    async def _attempt(
        self,
        name: str,
        backend: LLMBackend,
        request: LLMRequest,
        output_model: type[BaseModel],
        run_id: str | None,
        attempt: int,
    ) -> tuple[Any, LLMResult] | LLMError:
        started_at = utcnow()
        result: LLMResult | None = None
        error: BaseException | None = None
        async with self._state().semaphore(name, self.config.llm.max_parallel_per_backend):
            t0 = self._clock()
            try:
                result = await backend.run(request)
                checked = validate_output(output_model, result.data)
                if isinstance(checked, list):
                    raise InvalidOutput(
                        f"{name}: the answer does not match the schema",
                        raw_text=result.raw_text,
                        errors=checked,
                    )
            except LLMError as exc:
                error = exc
            except BaseException as exc:
                # Cancellation or a bug in a backend: log the attempt, then propagate.
                self._log(name, request, run_id, attempt, started_at, t0, None, exc)
                raise
            self._log(name, request, run_id, attempt, started_at, t0, result, error)
        if error is not None:
            assert isinstance(error, LLMError)
            return error
        assert result is not None
        return checked, result

    def _log(
        self,
        name: str,
        request: LLMRequest,
        run_id: str | None,
        attempt: int,
        started_at: Any,
        t0: float,
        result: LLMResult | None,
        error: BaseException | None,
    ) -> None:
        if self.store is None:
            return
        backend_cfg = self.config.llm.backends.get(name, LLMBackendConfig())
        model = (result.model if result else None) or request.model or backend_cfg.model or None
        usage = result.usage if result else None
        cost, basis = _cost(usage)
        record = LLMCallRecord(
            id=new_id(),
            run_id=run_id,
            agent=request.agent,
            backend=name,
            model=model,
            started_at=started_at,
            duration_s=max(0.0, self._clock() - t0),
            ok=error is None,
            attempts=attempt,
            input_tokens=usage.input_tokens if usage else None,
            output_tokens=usage.output_tokens if usage else None,
            cost_usd=cost,
            cost_basis=basis,
            error=_short(error) if error is not None else None,
        )
        try:
            self.store.log_llm_call(record)
        except sqlite3.Error as exc:
            log.warning("could not log LLM call for %s: %s", name, type(exc).__name__)

    def _state(self) -> _LoopState:
        loop = asyncio.get_running_loop()
        state = self._loop_state.get(loop)
        if state is None:
            state = self._loop_state[loop] = _LoopState()
        return state


@dataclass(frozen=True)
class _Checked:
    """One status check: the result, when it finished and how long it took
    (both on the service clock)."""

    status: BackendStatus
    at: float
    took: float


def _overrides(
    name: str, backend: LLMBackend, first: str | None, agent_cfg: AgentLLMConfig | None
) -> tuple[str | None, str | None]:
    """The agent's model and effort for one backend of its chain (see the
    module docstring): both for the chain's first backend; for the others the
    backend's own model, and the effort only where the backend lists it."""
    if agent_cfg is None:
        return None, None
    model = agent_cfg.model or None
    effort = agent_cfg.effort or None
    if name == first:
        return model, effort
    accepted = getattr(backend, "efforts", ())
    return None, effort if effort in accepted else None


class _LoopState:
    """asyncio primitives are bound to one event loop; keep one set per loop."""

    def __init__(self) -> None:
        self._semaphores: dict[str, asyncio.Semaphore] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    def semaphore(self, name: str, size: int) -> asyncio.Semaphore:
        sem = self._semaphores.get(name)
        if sem is None:
            sem = self._semaphores[name] = asyncio.Semaphore(max(1, size))
        return sem

    def lock(self, name: str) -> asyncio.Lock:
        lock = self._locks.get(name)
        if lock is None:
            lock = self._locks[name] = asyncio.Lock()
        return lock


def _with_repair(user_prompt: str, errors: list[str] | None) -> str:
    if not errors:
        return user_prompt
    shown = "\n".join(f"- {e}" for e in errors[:REPAIR_ERRORS_SHOWN])
    if len(shown) > REPAIR_TEXT_LIMIT:
        shown = shown[:REPAIR_TEXT_LIMIT] + " ..."
    return (
        f"{user_prompt}\n\n---\nYour previous answer failed validation:\n{shown}\n"
        "Return only an object matching the schema."
    )


def _short(error: BaseException | None) -> str:
    """Error summary for logs and fail-over notes; never the model's output."""
    if error is None:
        return ""
    if isinstance(error, InvalidOutput):
        paths = sorted({e.split(":", 1)[0] for e in error.errors})[:5]
        where = f" at {', '.join(paths)}" if paths else ""
        return f"InvalidOutput: {len(error.errors)} validation error(s){where}"
    text = f"{type(error).__name__}: {error}"
    return text if len(text) <= LOG_ERROR_LIMIT else text[:LOG_ERROR_LIMIT] + "..."


def _cost(usage: Usage | None) -> tuple[float | None, Literal["actual", "estimate", "none"]]:
    """The cost to log and its basis (module docstring, item 9): a finite figure
    labelled "actual" or "estimate" is kept with that label; anything else is
    stored as no cost."""
    if usage is None or usage.cost_basis == "none":
        return None, "none"
    cost = _finite(usage.cost_usd)
    return (cost, usage.cost_basis) if cost is not None else (None, "none")


def _finite(value: float | None) -> float | None:
    if value is None or value != value or value in (float("inf"), float("-inf")):
        return None
    return value


__all__ = [
    "AllBackendsFailed",
    "LLMService",
    "NoBackendAvailable",
    "SETUP_HINTS",
    "SLOW_STATUS_S",
    "STATUS_RECHECK_S",
    "STATUS_TTL_S",
    "UNAVAILABLE_TTL_S",
]
