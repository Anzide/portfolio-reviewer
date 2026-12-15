"""Request guards for the local server.

The server is meant to be reached only from the user's own browser on the same
machine. ``SecurityMiddleware`` enforces that on every request:

* **Host check.** The ``Host`` header must be a loopback name (``localhost``,
  ``*.localhost``, ``127.0.0.1``, ``[::1]``). This defeats DNS rebinding: a
  web page whose own domain resolves to 127.0.0.1 still sends its own name.
* **CSRF.** Every request that passes the host and fetch-metadata checks gets
  a random session id in an ``HttpOnly``, ``SameSite=Strict`` cookie. The
  token a form must send back is an HMAC of that id under a per-process
  secret, so it cannot be computed without reading one of our pages, and it
  stops working when the server restarts. Every unsafe request (POST, PUT,
  PATCH, DELETE) must carry the token, either as the form field
  ``csrf_token`` or as the ``X-CSRF-Token`` header.
* **Fetch metadata.** Any request, ``GET`` included, is refused when the
  browser's ``Sec-Fetch-Site`` header says another site or origin started it
  (anything but ``same-origin`` or ``none``). Another web page can then
  neither load a page (which may start the model backend status check) nor
  embed one. A request without the header (an older browser, a command-line
  client) passes this check.
* **Origin check.** An unsafe request is also refused when its ``Origin``
  (or, without one, its ``Referer``) is not this server.
* **Headers.** No framing, no MIME sniffing, a content security policy that
  allows only same-origin scripts, styles and images (inline SVG is part of
  the document and needs nothing), no caching of pages (they hold portfolio
  data), and no referrer sent to other sites.

Rejections are rendered by a callback the app supplies, so they appear in the
normal layout.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import re
import secrets
from collections.abc import Awaitable, Callable, MutableMapping
from http.cookies import SimpleCookie
from typing import Any
from urllib.parse import urlsplit

from starlette.requests import Request
from starlette.responses import PlainTextResponse, Response

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]

CSRF_COOKIE = "pfr_session"
CSRF_FIELD = "csrf_token"
CSRF_HEADER = "x-csrf-token"
MAX_BODY_BYTES = 25 * 1024 * 1024  # uploads: a Flex XML file or a CSV
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS", "TRACE"})

CONTENT_SECURITY_POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; font-src 'self'; form-action 'self'; frame-ancestors 'none'; "
    "base-uri 'none'; object-src 'none'"
)

SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    ("content-security-policy", CONTENT_SECURITY_POLICY),
    ("x-frame-options", "DENY"),
    ("x-content-type-options", "nosniff"),
    ("referrer-policy", "same-origin"),
    ("cross-origin-opener-policy", "same-origin"),
    ("cross-origin-resource-policy", "same-origin"),
    ("permissions-policy", "camera=(), microphone=(), geolocation=(), payment=()"),
)

_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{32,64}$")


class Rejection:
    """Why a request was refused; ``reason`` is a stable id the app translates."""

    HOST = "host"
    ORIGIN = "origin"
    CSRF = "csrf"
    TOO_LARGE = "too_large"


RejectHandler = Callable[[Request, int, str], Response]


def is_loopback_host(host_header: str | None) -> bool:
    """True for ``localhost``, ``*.localhost``, ``127.x.x.x`` and ``[::1]``, with or
    without a port."""
    if not host_header:
        return False
    host = host_header.strip().lower()
    if host.startswith("["):
        end = host.find("]")
        if end < 0:
            return False
        name, rest = host[1:end], host[end + 1 :]
        if rest and not re.fullmatch(r":\d{1,5}", rest):
            return False
    else:
        name, _, port = host.partition(":")
        if port and not port.isdigit():
            return False
    if name == "localhost" or name.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


class CSRF:
    """Session ids and the tokens bound to them."""

    def __init__(self, secret: bytes | None = None):
        self._secret = secret or secrets.token_bytes(32)

    @staticmethod
    def new_session() -> str:
        return secrets.token_urlsafe(32)

    @staticmethod
    def valid_session(value: str | None) -> bool:
        return bool(value) and bool(_SESSION_RE.match(value or ""))

    def token_for(self, session: str) -> str:
        return hmac.new(self._secret, session.encode(), hashlib.sha256).hexdigest()

    def verify(self, session: str | None, token: str | None) -> bool:
        if not session or not token or not self.valid_session(session):
            return False
        return hmac.compare_digest(self.token_for(session), token)


def _header(scope: Scope, name: bytes) -> str | None:
    for key, value in scope.get("headers", []):
        if key.lower() == name:
            return value.decode("latin-1")
    return None


def _cookie(scope: Scope, name: str) -> str | None:
    raw = _header(scope, b"cookie")
    if not raw:
        return None
    jar = SimpleCookie()
    try:
        jar.load(raw)
    except Exception:  # a malformed Cookie header is treated as no cookie
        return None
    morsel = jar.get(name)
    return morsel.value if morsel else None


def _same_origin(url: str, scope: Scope, host: str) -> bool:
    parts = urlsplit(url)
    scheme = scope.get("scheme", "http")
    return parts.scheme == scheme and parts.netloc.lower() == host.lower()


def fetch_site_allowed(scope: Scope) -> bool:
    """The fetch-metadata rule for every request (see the module docstring)."""
    fetch_site = (_header(scope, b"sec-fetch-site") or "").strip().lower()
    return fetch_site in ("", "same-origin", "none")


def origin_allowed(scope: Scope) -> bool:
    """The ``Origin`` / ``Referer`` rule for an unsafe request (see the module
    docstring); the fetch-metadata rule is checked before it."""
    host = _header(scope, b"host") or ""
    origin = _header(scope, b"origin")
    if origin is not None:
        return origin != "null" and _same_origin(origin, scope, host)
    referer = _header(scope, b"referer")
    if referer is not None:
        return _same_origin(referer, scope, host)
    return True  # neither header (non-browser client): the token still has to match


class SecurityMiddleware:
    """Pure ASGI middleware applying the host, origin and CSRF rules and the headers."""

    def __init__(
        self,
        app: Callable[[Scope, Receive, Send], Awaitable[None]],
        *,
        csrf: CSRF,
        on_reject: RejectHandler | None = None,
        max_body: int = MAX_BODY_BYTES,
    ):
        self.app = app
        self.csrf = csrf
        self.on_reject = on_reject
        self.max_body = max_body

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            if scope["type"] == "websocket":  # the app has no websockets
                await send({"type": "websocket.close", "code": 1008})
                return
            await self.app(scope, receive, send)
            return

        session = _cookie(scope, CSRF_COOKIE)
        new_cookie = not self.csrf.valid_session(session)
        if new_cookie:
            session = self.csrf.new_session()
        assert session is not None
        state = scope.setdefault("state", {})
        state["csrf_token"] = self.csrf.token_for(session)
        path = scope.get("path", "")

        # A refused request gets no session cookie, so a link on another site
        # cannot replace the session (and the form tokens) of open pages.
        if not is_loopback_host(_header(scope, b"host")):
            await self._reject(
                scope, receive, self._wrap_send(send, None, path), 400, Rejection.HOST
            )
            return
        if not fetch_site_allowed(scope):
            await self._reject(
                scope, receive, self._wrap_send(send, None, path), 403, Rejection.ORIGIN
            )
            return
        send = self._wrap_send(send, session if new_cookie else None, path)
        if scope.get("method", "GET").upper() in SAFE_METHODS:
            await self.app(scope, receive, send)
            return

        if not origin_allowed(scope):
            await self._reject(scope, receive, send, 403, Rejection.ORIGIN)
            return
        length = _header(scope, b"content-length")
        if length and length.isdigit() and int(length) > self.max_body:
            await self._reject(scope, receive, send, 413, Rejection.TOO_LARGE)
            return
        body = await self._read_body(receive)
        if body is None:
            await self._reject(scope, receive, send, 413, Rejection.TOO_LARGE)
            return
        replay = _replay(body)
        token = _header(scope, CSRF_HEADER.encode())
        if token is None:
            token = await _form_token(scope, replay)
        if new_cookie or not self.csrf.verify(session, token):
            await self._reject(scope, _replay(body), send, 403, Rejection.CSRF)
            return
        await self.app(scope, _replay(body), send)

    async def _read_body(self, receive: Receive) -> bytes | None:
        chunks: list[bytes] = []
        size = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                break
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > self.max_body:
                return None
            chunks.append(chunk)
            if not message.get("more_body", False):
                break
        return b"".join(chunks)

    def _wrap_send(self, send: Send, set_session: str | None, path: str) -> Send:
        async def wrapped(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                present = {key.lower() for key, _ in headers}
                for name, value in SECURITY_HEADERS:
                    if name.encode() not in present:
                        headers.append((name.encode(), value.encode()))
                if b"cache-control" not in present and not path.startswith("/static/"):
                    headers.append((b"cache-control", b"no-store"))
                if set_session is not None:
                    cookie = f"{CSRF_COOKIE}={set_session}; Path=/; HttpOnly; SameSite=Strict"
                    headers.append((b"set-cookie", cookie.encode()))
                message["headers"] = headers
            await send(message)

        return wrapped

    async def _reject(
        self, scope: Scope, receive: Receive, send: Send, status: int, reason: str
    ) -> None:
        response: Response
        if self.on_reject is not None:
            response = self.on_reject(Request(scope, receive), status, reason)
        else:
            response = PlainTextResponse(reason, status_code=status)
        await response(scope, receive, send)


def _replay(body: bytes) -> Receive:
    sent = False

    async def receive() -> Message:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    return receive


async def _form_token(scope: Scope, receive: Receive) -> str | None:
    content_type = (_header(scope, b"content-type") or "").lower()
    if not content_type.startswith(("application/x-www-form-urlencoded", "multipart/form-data")):
        return None
    request = Request(scope, receive)
    try:
        form = await request.form()
    except Exception:  # an unparsable body carries no token; the request is refused
        return None
    try:
        value = form.get(CSRF_FIELD)
        return value if isinstance(value, str) else None
    finally:
        await form.close()


def security_headers() -> dict[str, str]:
    """The headers above, for responses produced outside the middleware (the 500 page)."""
    return dict(SECURITY_HEADERS) | {"cache-control": "no-store"}
