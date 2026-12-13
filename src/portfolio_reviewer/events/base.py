"""Event source contract.

A source fetches raw material from one provider and returns normalized
``Event`` rows. It does not write to the store and does not merge with what is
already stored; the ``EventService`` (``events/service.py``) does both, applying
the dedupe and precedence rules documented in ``events/models.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from typing import Protocol, runtime_checkable

from pydantic import Field

from ..marketdata.base import SecurityInfo
from ..models import Model
from .models import Event


class EventQuery(Model):
    """What the service asks every source for."""

    symbols: list[str]  # held market symbols (underlyings for options), upper-case
    info: dict[str, SecurityInfo] = Field(default_factory=dict)  # classification per symbol
    start: date  # earliest event date wanted (look-back)
    end: date  # latest event date wanted (look-ahead)
    today: date


class SourceError(Exception):
    """The source could not be read. Never fatal for a review: the service
    records it and the UI shows the source as degraded. ``failed_symbols`` names
    the holdings that went unchecked when the failure was per symbol."""

    def __init__(
        self, message: str, *, retryable: bool = True, failed_symbols: list[str] | None = None
    ):
        super().__init__(message)
        self.retryable = retryable
        self.failed_symbols = failed_symbols or []


@runtime_checkable
class EventSource(Protocol):
    name: str  # provider id stored in ``Event.source``
    requires_consent: bool  # True for unofficial / terms-restricted providers

    def fetch(self, query: EventQuery) -> Sequence[Event]:
        """Return events dated within ``[query.start, query.end]``. Market-wide
        sources ignore ``query.symbols``. Raises ``SourceError`` on failure."""
        ...
