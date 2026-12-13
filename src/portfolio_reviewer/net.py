"""The one HTTP client every provider uses.

It exists so that politeness and safety rules live in one place:

* a per-host rate budget (minimum spacing and a per-minute cap);
* a per-host User-Agent, because public data hosts filter on it in opposite
  ways (SEC wants a contact address, FRED stalls on browser-like agents);
* bounded retries with backoff on 429 / 5xx / transport errors, honouring
  ``Retry-After``;
* a circuit breaker, so a dead host costs one failed call per cool-down
  period instead of one per symbol;
* secrets never appear in an error message or a log line;
* error texts are written in the client's language (``lang``), since they
  reach the report and the CLI.

Tests pass ``transport=httpx.MockTransport(...)`` and ``sleep=lambda s: None``.
"""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx

from .i18n import Text, tr

GENERIC_USER_AGENT = "portfolio-reviewer"
_SECRET_PARAMS = re.compile(r"(?i)([?&](?:t|token|apikey|api_key|key|access_token|crumb)=)[^&#\s]+")


MAX_REDIRECTS = 5

MESSAGES: dict[str, Text] = {
    "too_many_redirects": {
        "en": "{method} {url}: too many redirects",
        "zh": "{method} {url} 重定向次数过多",
    },
    "paused": {
        "en": "{host} is paused after repeated failures",
        "zh": "{host} 连续失败，已暂停访问一段时间",
    },
    "transport": {
        "en": "{method} {url} failed: {error}",
        "zh": "{method} {url} 失败（{error}）",
    },
    "status": {
        "en": "{method} {url} returned HTTP {status}",
        "zh": "{method} {url} 返回 HTTP {status}",
    },
    "not_json": {
        "en": "Expected JSON from {url}",
        "zh": "{url} 返回的不是 JSON",
    },
}


def _site(host: str) -> str:
    """The last two labels of a host name: a coarse "same site" test. Hosts under
    a two-label public suffix (``example.co.uk``) all compare equal to each other,
    which only makes the redirect rule stricter than needed for such sites when
    the comparison says "different"."""
    return ".".join(host.lower().rstrip(".").split(".")[-2:])


def redact(text: str, secrets: tuple[str, ...] = ()) -> str:
    """Remove query-string credentials and any literal secret from ``text``."""
    text = _SECRET_PARAMS.sub(r"\1***", text)
    for secret in secrets:
        if secret and len(secret) >= 6:
            text = text.replace(secret, "***")
    return text


@dataclass(frozen=True)
class HostPolicy:
    min_interval_s: float = 0.0  # minimum spacing between requests to the host
    max_per_minute: int | None = None
    user_agent: str | None = None  # None = the client's default
    timeout_s: float = 20.0
    max_retries: int = 2  # retries after the first attempt
    breaker_threshold: int = 3  # consecutive failed calls before the host is paused
    breaker_cooldown_s: float = 3600.0
    # Hosts with the same group share one rate budget and one circuit breaker
    # (e.g. www / data / efts.sec.gov). None = the host on its own.
    rate_group: str | None = None


class HttpError(Exception):
    """A request failed for good. ``status`` is ``None`` for transport errors."""

    def __init__(self, message: str, *, status: int | None, url: str, retryable: bool):
        super().__init__(message)
        self.status = status
        self.url = url  # already redacted
        self.retryable = retryable


class HostPaused(HttpError):
    """The circuit breaker is open for this host."""


class _HostState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.last_request = 0.0
        self.recent: deque[float] = deque()
        self.failures = 0
        self.paused_until = 0.0


class Http:
    def __init__(
        self,
        *,
        user_agent: str = GENERIC_USER_AGENT,
        policies: Mapping[str, HostPolicy] | None = None,
        default_policy: HostPolicy | None = None,
        secrets: tuple[str, ...] = (),
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        lang: str = "en",
    ):
        self.lang = lang  # language of the error texts
        self._user_agent = user_agent
        self._policies = dict(policies or {})
        self._default = default_policy or HostPolicy()
        self._secrets = tuple(secrets)
        self._client = httpx.Client(transport=transport, follow_redirects=False)
        self._sleep = sleep
        self._clock = clock
        self._states: dict[str, _HostState] = {}
        self._states_lock = threading.Lock()

    # -- configuration -----------------------------------------------------

    def set_policy(self, host: str, policy: HostPolicy) -> None:
        self._policies[host.lower()] = policy

    def add_secret(self, secret: str) -> None:
        if secret:
            self._secrets = (*self._secrets, secret)

    def policy_for(self, host: str) -> HostPolicy:
        """Exact host match first, then the longest matching parent domain."""
        host = host.lower()
        if host in self._policies:
            return self._policies[host]
        parts = host.split(".")
        for i in range(1, len(parts) - 1):
            parent = ".".join(parts[i:])
            if parent in self._policies:
                return self._policies[parent]
        return self._default

    # -- requests ----------------------------------------------------------

    def get(
        self,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
        ok_statuses: tuple[int, ...] = (200,),
    ) -> httpx.Response:
        return self.request(
            "GET", url, params=params, headers=headers, timeout_s=timeout_s, ok_statuses=ok_statuses
        )

    def post_json(
        self,
        url: str,
        payload: Any,
        *,
        headers: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> httpx.Response:
        return self.request("POST", url, json=payload, headers=headers, timeout_s=timeout_s)

    def get_json(self, url: str, **kwargs: Any) -> Any:
        response = self.get(url, **kwargs)
        try:
            return response.json()
        except ValueError as exc:
            raise HttpError(
                self._t("not_json", url=self._safe(url)),
                status=response.status_code,
                url=self._safe(url),
                retryable=False,
            ) from exc

    def get_text(self, url: str, **kwargs: Any) -> str:
        return self.get(url, **kwargs).text

    def get_bytes(self, url: str, **kwargs: Any) -> bytes:
        return self.get(url, **kwargs).content

    def request(
        self,
        method: str,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        json: Any = None,
        timeout_s: float | None = None,
        ok_statuses: tuple[int, ...] = (200,),
    ) -> httpx.Response:
        """Send a request, following up to ``MAX_REDIRECTS`` redirects by hand.

        Each hop is sent under the policy of the host it goes to. When a redirect
        leaves the site (a different registrable domain), the caller's headers are
        dropped and the User-Agent is the target's own, so an identity or a
        credential meant for one site is never forwarded to another.
        """
        origin_site = _site(urlsplit(url).hostname or "")
        for _hop in range(MAX_REDIRECTS + 1):
            same_site = _site(urlsplit(url).hostname or "") == origin_site
            response = self._send(
                method,
                url,
                params=params,
                headers=headers if same_site else None,
                json=json,
                timeout_s=timeout_s,
                ok_statuses=ok_statuses,
            )
            location = response.headers.get("Location")
            if response.status_code in ok_statuses or not (response.is_redirect and location):
                return response
            url = urljoin(str(response.request.url), location)
            params = None  # already part of the URL the server redirected from
            if response.status_code == 303 or (
                response.status_code in (301, 302) and method.upper() != "GET"
            ):
                method, json = "GET", None
        raise HttpError(
            self._t("too_many_redirects", method=method, url=self._safe(url)),
            status=None,
            url=self._safe(url),
            retryable=False,
        )

    def _send(
        self,
        method: str,
        url: str,
        *,
        params: Mapping[str, Any] | None,
        headers: Mapping[str, str] | None,
        json: Any,
        timeout_s: float | None,
        ok_statuses: tuple[int, ...],
    ) -> httpx.Response:
        """One hop: rate budget, retries and the circuit breaker. A redirect
        response is returned to the caller, not followed."""
        host = (urlsplit(url).hostname or "").lower()
        policy = self.policy_for(host)
        if timeout_s is not None:
            policy = replace(policy, timeout_s=timeout_s)
        state = self._state(policy.rate_group or host)
        safe_url = self._safe(url)

        if self._clock() < state.paused_until:
            raise HostPaused(
                self._t("paused", host=host),
                status=None,
                url=safe_url,
                retryable=True,
            )

        send_headers = {"User-Agent": policy.user_agent or self._user_agent}
        send_headers.update(headers or {})
        last_error: HttpError | None = None
        for attempt in range(policy.max_retries + 1):
            self._wait_for_slot(state, policy)
            retry_after: float | None = None
            try:
                response = self._client.request(
                    method,
                    url,
                    params=params,
                    headers=send_headers,
                    json=json,
                    timeout=policy.timeout_s,
                )
            except httpx.HTTPError as exc:
                last_error = HttpError(
                    self._t("transport", method=method, url=safe_url, error=type(exc).__name__),
                    status=None,
                    url=safe_url,
                    retryable=True,
                )
            else:
                if response.status_code in ok_statuses or (
                    response.is_redirect and response.headers.get("Location")
                ):
                    state.failures = 0
                    return response
                retryable = response.status_code == 429 or response.status_code >= 500
                last_error = HttpError(
                    self._t("status", method=method, url=safe_url, status=response.status_code),
                    status=response.status_code,
                    url=safe_url,
                    retryable=retryable,
                )
                if not retryable:
                    # A 4xx is an answer, not an outage: it does not trip the breaker.
                    raise last_error
                retry_after = _retry_after_seconds(response)
            if attempt < policy.max_retries:
                self._sleep(min(retry_after if retry_after is not None else 2.0**attempt, 60.0))

        assert last_error is not None
        state.failures += 1
        if state.failures >= policy.breaker_threshold:
            state.paused_until = self._clock() + policy.breaker_cooldown_s
            state.failures = 0
        raise last_error

    def is_paused(self, host: str) -> bool:
        host = host.lower()
        key = self.policy_for(host).rate_group or host
        return self._clock() < self._state(key).paused_until

    def close(self) -> None:
        self._client.close()

    # -- internals ---------------------------------------------------------

    def _t(self, key: str, **params: object) -> str:
        return tr(MESSAGES[key], self.lang, **params)

    def _safe(self, text: str) -> str:
        return redact(text, self._secrets)

    def _state(self, host: str) -> _HostState:
        with self._states_lock:
            return self._states.setdefault(host, _HostState())

    def _wait_for_slot(self, state: _HostState, policy: HostPolicy) -> None:
        """Block until the host's rate budget allows one more request."""
        with state.lock:
            while True:
                now = self._clock()
                wait = 0.0
                if policy.min_interval_s and state.last_request:
                    wait = max(wait, state.last_request + policy.min_interval_s - now)
                if policy.max_per_minute:
                    while state.recent and now - state.recent[0] >= 60.0:
                        state.recent.popleft()
                    if len(state.recent) >= policy.max_per_minute:
                        wait = max(wait, state.recent[0] + 60.0 - now)
                if wait <= 0:
                    break
                self._sleep(wait)
            now = self._clock()
            state.last_request = now
            state.recent.append(now)


def _retry_after_seconds(response: httpx.Response) -> float | None:
    value = response.headers.get("Retry-After")
    if not value:
        return None
    try:
        return max(float(value), 0.0)
    except ValueError:
        return None
