"""LLM backends and the service the agents call.

``make_backends(config)`` builds one instance of every registered backend.
Registering a backend is one entry in ``BACKEND_FACTORIES``: a function that
takes the backend's own ``LLMBackendConfig`` and the whole ``Config`` and
returns an object implementing ``llm.base.LLMBackend``.
"""

from __future__ import annotations

from collections.abc import Callable

from ..config import Config, LLMBackendConfig, default_home
from .agy import AgyBackend
from .anthropic_api import AnthropicAPIBackend
from .base import LLMBackend
from .claude_code import ClaudeCodeBackend
from .codex import CodexBackend

BackendFactory = Callable[[LLMBackendConfig, Config], LLMBackend]

BACKEND_FACTORIES: dict[str, BackendFactory] = {
    "claude_code": lambda cfg, config: ClaudeCodeBackend(cfg, lang=config.general.language),
    "codex": lambda cfg, config: CodexBackend(cfg, lang=config.general.language),
    # The agent files live in the app's data folder (``PFR_HOME``).
    "agy": lambda cfg, config: AgyBackend(
        cfg, lang=config.general.language, data_dir=default_home()
    ),
    "anthropic_api": lambda cfg, config: AnthropicAPIBackend(cfg, lang=config.general.language),
}


def make_backends(config: Config) -> dict[str, LLMBackend]:
    """Every registered backend, keyed by its config name. Disabled backends
    are included (the settings page shows their status); the service skips
    them through ``LLMConfig.chain_for``."""
    return {
        name: factory(config.llm.backends.get(name, LLMBackendConfig()), config)
        for name, factory in BACKEND_FACTORIES.items()
    }


__all__ = ["BACKEND_FACTORIES", "BackendFactory", "make_backends"]
