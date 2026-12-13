"""The FastAPI application: middleware, templates, static files, error pages.

``create_app()`` is what ``pfr serve`` runs. The server is local by design:
see ``web/security.py`` for the host, origin and CSRF rules.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.routing import Route

from ..jobs import JobManager
from .catalog import Catalog
from .deps import EngineProtocol, EngineUnavailable, ShellState, get_lang, page
from .routes import NAV, ROUTERS
from .routes import shell as shell_routes
from .security import CSRF, SecurityMiddleware, security_headers

log = logging.getLogger(__name__)

WEB_DIR = Path(__file__).parent
TEMPLATES_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"


def make_environment() -> Environment:
    """Jinja2 with autoescape on for every template. ``StrictUndefined`` makes a
    misspelt variable an error in tests instead of an empty string on screen."""
    env = Environment(
        loader=FileSystemLoader(TEMPLATES_DIR),
        autoescape=select_autoescape(["html", "xml"], default=True, default_for_string=True),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    return env


def _static_version() -> str:
    digest = hashlib.sha256()
    for path in sorted(STATIC_DIR.glob("*")):
        if path.is_file():
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()[:10]


def _get_paths(routes: list) -> set[str]:
    """Paths served with GET by these routes (recursing into included routers)."""
    paths: set[str] = set()
    for route in routes:
        nested = getattr(route, "original_router", None)
        if nested is not None:
            paths |= _get_paths(list(nested.routes))
        elif isinstance(route, Route) and "GET" in (route.methods or set()):
            paths.add(route.path)
    return paths


def _default_engine_factory(home: Path | None) -> Callable[[], EngineProtocol]:
    def build() -> EngineProtocol:
        from ..engine import Engine  # imported lazily: the engine pulls in every layer

        return Engine(home)

    return build


def create_app(
    home: Path | None = None,
    *,
    engine_factory: Callable[[], EngineProtocol] | None = None,
    jobs: JobManager | None = None,
) -> FastAPI:
    """The web app for the data folder ``home`` (default ``PFR_HOME``).

    ``engine_factory`` builds the engine once, on first use (tests pass a
    fake; it must use the same ``home``). ``jobs`` defaults to a
    ``JobManager`` running jobs on that engine. The scheduler starts with the
    app when ``config.schedule.enabled``."""
    from ..config import default_home

    # Absolute, so paths stored in config.toml (uploaded files) still resolve
    # when a job or another command starts from a different folder.
    folder = (home or default_home()).expanduser().resolve()
    shell = ShellState(
        home=folder,
        engine_factory=engine_factory or _default_engine_factory(folder),
        jobs=None,
        catalog=Catalog(),
        env=make_environment(),
        static_version=_static_version(),
    )
    shell.jobs = jobs if jobs is not None else JobManager(shell.engine)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        manager = shell.jobs
        assert manager is not None
        try:
            schedule = shell.engine().config.schedule
        except EngineUnavailable as exc:
            log.warning("scheduler waits until the configuration can be read: %s", exc)
            shell.scheduler_deferred = True
            schedule = None
        if schedule is not None and schedule.enabled:
            manager.start_scheduler(schedule)
            shell.scheduler_started = True
        try:
            yield
        finally:
            manager.stop_scheduler()

    app = FastAPI(
        title="Portfolio Reviewer",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.shell = shell
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    for router in ROUTERS:
        app.include_router(router)
    app.include_router(shell_routes.fallback_router)

    served = _get_paths([route for router in ROUTERS for route in router.routes])
    shell.nav = [item for item in NAV if item.path in served]

    csrf = CSRF()
    app.add_middleware(SecurityMiddleware, csrf=csrf, on_reject=_render_rejection)
    _install_error_pages(app)
    return app


# -- error pages ---------------------------------------------------------------


def _error_page(request: Request, status: int, reason: str, detail: str = "") -> HTMLResponse:
    lang = get_lang(request)
    return page(
        request,
        "shell/error.html",
        {"status": status, "reason": reason, "detail": detail},
        status_code=status,
        lang=lang,
    )


def _render_rejection(request: Request, status: int, reason: str) -> Response:
    try:
        return _error_page(request, status, f"rejected_{reason}")
    except Exception:  # the plain answer is still correct if the page cannot render
        log.exception("could not render the rejection page")
        return HTMLResponse(f"{status}", status_code=status)


_KNOWN_STATUS = {400, 403, 404, 405, 413}


def _install_error_pages(app: FastAPI) -> None:
    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> Response:
        reason = f"http_{exc.status_code}" if exc.status_code in _KNOWN_STATUS else "http_other"
        response = _error_page(request, exc.status_code, reason)
        for name, value in (exc.headers or {}).items():
            response.headers[name] = value
        return response

    @app.exception_handler(RequestValidationError)
    async def bad_request(request: Request, exc: RequestValidationError) -> Response:
        return _error_page(request, 400, "http_400")

    @app.exception_handler(EngineUnavailable)
    async def engine_unavailable(request: Request, exc: EngineUnavailable) -> Response:
        return _error_page(request, 503, "engine_unavailable", str(exc))

    @app.exception_handler(Exception)
    async def server_error(request: Request, exc: Exception) -> Response:
        # This handler runs outside the middleware stack, so it adds the headers itself.
        log.exception("unhandled error on %s", request.url.path, exc_info=exc)
        try:
            response: Response = _error_page(request, 500, "http_500")
        except Exception:
            log.exception("could not render the error page")
            response = HTMLResponse("500", status_code=500)
        for name, value in security_headers().items():
            response.headers[name] = value
        return response
