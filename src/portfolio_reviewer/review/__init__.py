"""One review run: the facts contract (``models``), facts assembly (``facts``)
and the findings made by code (``rules``).

``review.models`` is imported by lower layers (the event service uses
``SourceState``), so this package must not import ``facts`` or ``rules`` at
import time: those pull in every analytics module and would create an import
cycle. The two entry points are loaded on first access instead::

    from portfolio_reviewer.review import build_facts, rule_findings
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY = {
    "FactsContext": "facts",
    "MarketInputs": "facts",
    "build_facts": "facts",
    "gather_market_inputs": "facts",
    "RuleResult": "rules",
    "rule_findings": "rules",
}


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f"{__name__}.{module}"), name)


__all__ = sorted(_LAZY)
