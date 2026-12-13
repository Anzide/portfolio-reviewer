"""LLM backend contract.

The agent layer needs exactly one thing from a model: "here is a system prompt,
a user prompt and a JSON schema; give me an object that matches". Every backend
(Anthropic API, Claude Code CLI, Codex CLI, Antigravity CLI) implements that
behind ``LLMBackend``. Agents never call tools; all evidence is fetched by the
app beforehand. Web search is the one optional capability, used only by agents
that are explicitly allowed to look things up.

No backend is trusted to enforce the schema. ``llm/service.py`` validates every
result itself, retries once with the errors fed back, then fails over to the
next backend in the agent's chain.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal, Protocol, runtime_checkable


class Vendor(StrEnum):
    ANTHROPIC = "anthropic"  # both the Anthropic API and the Claude Code CLI
    OPENAI = "openai"
    GOOGLE = "google"


@dataclass(frozen=True)
class Capabilities:
    # "constrained": the vendor guarantees schema-valid output;
    # "validated_retry": the CLI validates and retries, may still return nothing;
    # "requested": best effort only.
    schema_enforcement: Literal["constrained", "validated_retry", "requested"]
    web_search: bool
    reports_tokens: bool
    reports_cost: Literal["actual", "estimate", "none"]
    model_selection: bool


@dataclass(frozen=True)
class LLMRequest:
    system_prompt: str
    user_prompt: str
    json_schema: dict[str, Any]  # portable subset; build it with ``llm.schema.portable_schema``
    allow_web_search: bool = False
    timeout_s: float = 300.0
    model: str | None = None  # None = the backend's configured default
    effort: str | None = None  # "low" | "medium" | "high"; None = backend default
    agent: str = ""  # role name, for logs


@dataclass
class Usage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    web_search_requests: int | None = None
    cost_usd: float | None = None
    cost_basis: Literal["actual", "estimate", "none"] = "none"


@dataclass
class LLMResult:
    data: dict[str, Any]  # parsed JSON object; validated by the service, not the backend
    raw_text: str  # exactly what the backend returned
    backend: str  # "anthropic_api" | "claude_code" | "codex" | "agy"
    vendor: Vendor
    model: str | None
    usage: Usage
    duration_s: float
    attempts: int = 1
    web_sources: list[str] = field(default_factory=list)  # URLs the model searched, if any
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class BackendStatus:
    installed: bool
    authenticated: bool | None  # None = cannot tell without making a call
    version: str | None = None
    detail: str = ""  # shown in settings; must not contain e-mail addresses or org ids

    @property
    def usable(self) -> bool:
        return self.installed and self.authenticated is not False


class LLMError(Exception):
    """Base class. ``failover`` says whether the service should try the next
    backend in the chain; ``retry_same`` whether one more attempt on the same
    backend is worthwhile."""

    failover = True
    retry_same = False


class BackendNotInstalled(LLMError):
    pass


class BackendNotAuthenticated(LLMError):
    pass


class BackendQuotaExceeded(LLMError):
    pass


class BackendTimeout(LLMError):
    pass


class BackendRefused(LLMError):
    """The model declined to answer."""


class InvalidOutput(LLMError):
    """The output is not JSON or does not match the schema."""

    retry_same = True

    def __init__(self, message: str, raw_text: str = "", errors: list[str] | None = None):
        super().__init__(message)
        self.raw_text = raw_text
        self.errors = errors or []


class BackendFailed(LLMError):
    """Anything else: non-zero exit, 5xx, transport error."""


class BackendMisconfigured(LLMError):
    """A programming or configuration error (schema rejected, unknown model).
    Raised straight to the caller: failing over would hide the bug."""

    failover = False


@runtime_checkable
class LLMBackend(Protocol):
    name: str
    vendor: Vendor
    capabilities: Capabilities

    async def status(self) -> BackendStatus:
        """Cheap check: is the CLI / key present and logged in? Must not spend tokens."""
        ...

    async def run(self, request: LLMRequest) -> LLMResult:
        """One attempt. Raises an ``LLMError`` subclass on failure. Must not write
        files outside a private temp directory, must not inherit the user's
        project context, and must keep web search off unless the request allows it."""
        ...
