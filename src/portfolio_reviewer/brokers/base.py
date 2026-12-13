"""Broker adapter contract.

An adapter is read-only by construction: it turns whatever the broker exposes
into a ``BrokerStatement``. There is deliberately no method that could place,
change or cancel an order.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..models import BrokerStatement


class BrokerError(Exception):
    """The broker could not be read. ``user_message`` is safe to show in the UI
    and says what the user can do about it; ``messages`` holds the same text per
    language ("en", "zh") when the adapter provides both. ``code`` is the
    broker's own error code, if any."""

    def __init__(
        self,
        user_message: str,
        *,
        retryable: bool = False,
        detail: str = "",
        messages: dict[str, str] | None = None,
        code: int | None = None,
    ):
        super().__init__(user_message)
        self.user_message = user_message
        self.retryable = retryable
        self.detail = detail
        # Subclasses may have set ``messages`` and ``code`` before calling this initializer.
        self.messages = messages or getattr(self, "messages", None) or {"en": user_message}
        self.code = code if code is not None else getattr(self, "code", None)

    def message_in(self, lang: str) -> str:
        return self.messages.get(lang) or self.messages.get("en") or self.user_message


@runtime_checkable
class BrokerAdapter(Protocol):
    name: str

    def fetch(self) -> BrokerStatement:
        """Return the latest statement. Raises ``BrokerError`` on failure."""
        ...
