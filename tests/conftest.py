"""Shared test setup.

Default tests use no network (``docs/ARCHITECTURE.md``, Testing). ``net.Http``
takes a mock transport, but yfinance has its own HTTP session and bypasses it,
so a default test that switches on Yahoo with the real provider registry would
reach Yahoo without anyone noticing. ``block_yfinance`` closes that gap for
every test not marked ``live``: ``sys.modules["yfinance"]`` is replaced by a
module whose network entry points (``Ticker``, ``download``, ``Search``, ...)
raise, and a test that touched one fails even when the code under test caught
the error. The parts that make no request (``exceptions``, ``cache``,
``config``) still come from the real package.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Iterator
from typing import Any

import pytest

# yfinance attributes that make no request; everything else public is blocked.
YFINANCE_HARMLESS: frozenset[str] = frozenset(
    {"exceptions", "cache", "config", "set_tz_cache_location", "version", "__version__"}
)


class YFinanceBlocked(RuntimeError):
    """A default test used a yfinance entry point that reaches the network."""


class BlockedYFinance(types.ModuleType):
    """Stands in for ``yfinance`` in default tests (see the module docstring)."""

    def __init__(self, real: types.ModuleType | None):
        super().__init__("yfinance")
        self._real = real
        self.touched: list[str] = []

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or name in YFINANCE_HARMLESS:
            if self._real is None:
                raise AttributeError(name)
            return getattr(self._real, name)
        self.touched.append(name)
        raise YFinanceBlocked(
            f"yfinance.{name} reaches the network; a default test must inject a fake "
            "client or be marked live"
        )


def _real_yfinance() -> types.ModuleType | None:
    current = sys.modules.get("yfinance")
    if isinstance(current, BlockedYFinance):
        return current._real
    if current is not None:
        return current
    try:
        import yfinance  # importing it makes no request
    except ImportError:
        return None
    return yfinance


@pytest.fixture(autouse=True)
def block_yfinance(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    if request.node.get_closest_marker("live") is not None:
        yield
        return
    blocked = BlockedYFinance(_real_yfinance())
    monkeypatch.setitem(sys.modules, "yfinance", blocked)
    yield
    if blocked.touched:
        pytest.fail(
            "the test used yfinance ("
            + ", ".join(sorted(set(blocked.touched)))
            + "), which bypasses net.Http and reaches Yahoo; inject a fake client",
            pytrace=False,
        )
