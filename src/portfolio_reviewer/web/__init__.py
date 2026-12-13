"""Local web UI: FastAPI with server-rendered Jinja2 templates.

``create_app()`` builds the application; ``web/routes/__init__.py`` explains
how a page module plugs in.
"""

from __future__ import annotations

from .app import create_app

__all__ = ["create_app"]
