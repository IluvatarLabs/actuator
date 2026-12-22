"""Canonical lazy-Starlette HTTP/ASGI relay, SSRF-pinned client pool, and Uvicorn lifecycle.

Pure stdlib at module import time; ``starlette``, ``uvicorn``, and ``httpx`` are imported
lazily only when an ASGI application or server runner is constructed or started.
"""

from __future__ import annotations

import codecs
import contextlib
import json
import os
import posixpath
import re
import socket
import threading
import time
import urllib.parse
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.net.ssrf import is_loopback_host, unwrap_ip, validate_url_target

__all__ = [
    "HOP_BY_HOP_HEADERS",
    "STRIP_RESPONSE_HEADERS",
    "AsyncClientPool",
    "Utf8LineDecoder",
    "UvicornServerRunner",
    "build_starlette_app",
    "filter_headers",
    "format_bind_url",
    "is_safe_canonical_path",
    "is_strict_loopback_host",
    "json_response",
    "make_replay_receive",
    "raw_response",
    "read_asgi_body",
    "read_bounded_prefix",
    "read_bounded_request_body",
    "read_bounded_response",
    "require_relay_deps",
    "resolve_pinned_upstream",
    "send_asgi_json",
    "streaming_response",
    "validate_bind_host",
    "validate_upstream_base_url",
]

HOP_BY_HOP_HEADERS: frozenset[str] = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)
STRIP_RESPONSE_HEADERS: frozenset[str] = HOP_BY_HOP_HEADERS | frozenset({"content-encoding"})
_ENCODED_TRAVERSAL_RE = re.compile(r"%(?:2e|2f|5c|00|3b)", re.IGNORECASE)


def filter_headers(
    headers: Mapping[str, str], *, strip: frozenset[str] = HOP_BY_HOP_HEADERS
) -> dict[str, str]:
    """Return a copy of ``headers`` dropping case-insensitive names in ``strip``."""
    return {k: v for k, v in headers.items() if k.lower() not in strip}


def format_bind_url(host: str, port: int) -> str:
    """Format an HTTP base URL, bracketing bare IPv6 literals."""
    return (
        f"http://[{host}]:{port}"
        if ":" in host and not host.startswith("[")
        else f"http://{host}:{port}"
    )


def is_strict_loopback_host(host: str) -> bool:
    """Return ``True`` strictly for ``127.0.0.1``, ``::1``, or ``localhost`` (never ``0.0.0.0``)."""
    return is_loopback_host(host, strict=True)


def validate_bind_host(
    host: str, *, allow_lan: bool = False, has_auth_token: bool = False, label: str = "Proxy"
) -> str:
    """Validate and normalize a server bind host (strict loopback unless LAN + auth enabled)."""
    raw = str(host or "").strip()
    if not raw:
        raise ActuatorRefusal(
            f"{label} host must not be empty.", code="refused", facts={"host": host}
        )
    cleaned = raw[1:-1] if (raw.startswith("[") and raw.endswith("]")) else raw
    if is_strict_loopback_host(cleaned):
        return "127.0.0.1" if cleaned.lower() == "localhost" else cleaned
    if not allow_lan:
        raise ActuatorRefusal(
            f"Refusing to bind {label} to non-loopback host {host!r}. "
            "Use 127.0.0.1/::1/localhost, or pass allow_lan=True with an auth token.",
            code="refused",
            facts={"host": host, "allow_lan": False},
        )
    if not has_auth_token:
        raise ActuatorRefusal(
            f"Refusing to bind {label} to non-loopback host {host!r} without authentication.",
            code="refused",
            facts={"host": host, "allow_lan": True, "auth_configured": False},
        )
    return cleaned


def _is_canonical_single_path(
    candidate: str, exact_paths: frozenset[str], regex_patterns: Sequence[re.Pattern[str]]
) -> bool:
    if not isinstance(candidate, str) or not candidate or not candidate.startswith("/"):
        return False
    if any(
        ord(ch) < 0x20 or ord(ch) == 0x7F or ch.isspace() or ch in "?#\\% ;" for ch in candidate
    ):
        return False
    if (
        _ENCODED_TRAVERSAL_RE.search(candidate)
        or ".." in candidate
        or "//" in candidate
        or "/./" in candidate
        or candidate.endswith("/.")
    ):
        return False
    parsed = urllib.parse.urlsplit(candidate)
    if (
        parsed.scheme
        or parsed.netloc
        or parsed.query
        or parsed.fragment
        or posixpath.normpath(candidate) != candidate
    ):
        return False
    return candidate in exact_paths or any(pat.fullmatch(candidate) for pat in regex_patterns)


def is_safe_canonical_path(
    path: str,
    raw_path: bytes | str | None = None,
    *,
    exact_paths: frozenset[str],
    regex_patterns: Sequence[re.Pattern[str]] = (),
) -> bool:
    """Default-deny path validator checking both ASGI ``raw_path`` and canonical ``path``."""
    if not _is_canonical_single_path(path, exact_paths, regex_patterns):
        return False
    if raw_path is not None:
        raw_str = (
            raw_path.decode("latin-1")
            if isinstance(raw_path, (bytes, bytearray))
            else str(raw_path)
        )
        if raw_str and (
            raw_str != path or not _is_canonical_single_path(raw_str, exact_paths, regex_patterns)
        ):
            return False
    return True


def validate_upstream_base_url(
    url: str,
    *,
    allow_loopback: bool = True,
    allow_private: bool = True,
    resolve_dns: bool = True,
    strip_suffixes: Sequence[str] = ("/v1", "/v1beta"),
) -> str:
    """Validate an upstream HTTP(S) base URL via :mod:`actuator.net.ssrf` and strip API suffixes."""
    raw = str(url or "").strip()
    validate_url_target(
        raw,
        allow_loopback=allow_loopback,
        allow_private=allow_private,
        resolve_dns=resolve_dns,
        allow_credentials=False,
        allow_query=False,
        allow_fragment=False,
    )
    parsed = urllib.parse.urlsplit(raw)
    clean_path = parsed.path.rstrip("/")
    for suffix in strip_suffixes:
        if clean_path.endswith(suffix):
            clean_path = clean_path[: -len(suffix)].rstrip("/")
            break
    return urllib.parse.urlunsplit(
        (parsed.scheme.lower(), parsed.netloc, clean_path, "", "")
    ).rstrip("/")


def resolve_pinned_upstream(
    base_url: str,
    *,
    allow_loopback: bool = True,
    allow_private: bool = True,
    resolve_dns: bool = True,
) -> tuple[list[str], str | None, str | None]:
    """Re-validate ``base_url`` and pin hostnames to resolved IPs to prevent DNS rebinding."""
    target = validate_url_target(
        base_url,
        allow_loopback=allow_loopback,
        allow_private=allow_private,
        resolve_dns=resolve_dns,
        allow_credentials=False,
        allow_query=False,
        allow_fragment=False,
    )
    bare_host = target.hostname.lower().rstrip(".")
    if unwrap_ip(bare_host) is not None or not resolve_dns or not target.pinned_ips:
        return [base_url], None, None
    parsed = urllib.parse.urlsplit(base_url)
    pinned_bases = [
        urllib.parse.urlunsplit(
            (
                target.scheme,
                (
                    f"{f'[{ip}]' if ':' in ip else ip}"
                    f"{f':{parsed.port}' if parsed.port is not None else ''}"
                ),
                parsed.path,
                "",
                "",
            )
        ).rstrip("/")
        for ip in target.pinned_ips
    ]
    return pinned_bases, parsed.netloc, (bare_host if target.scheme == "https" else None)


class Utf8LineDecoder:
    """Byte-boundary-safe incremental UTF-8 line decoder for SSE stream rewriting."""

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._buf = ""

    def feed(self, chunk: bytes) -> list[str]:
        if not chunk:
            return []
        self._buf += self._decoder.decode(chunk, final=False)
        return self._drain(final=False)

    def finish(self) -> list[str]:
        self._buf += self._decoder.decode(b"", final=True)
        return self._drain(final=True)

    def _drain(self, *, final: bool) -> list[str]:
        lines: list[str] = []
        while "\n" in self._buf:
            raw_line, self._buf = self._buf.split("\n", 1)
            lines.append(raw_line.rstrip("\r"))
        if final and self._buf:
            lines.append(self._buf.rstrip("\r"))
            self._buf = ""
        return lines


async def read_asgi_body(receive: Callable[[], Any]) -> bytes:
    """Read an entire ASGI ``http.request`` body."""
    chunks: list[bytes] = []
    while True:
        msg = await receive()
        if msg.get("type") == "http.disconnect":
            break
        chunk = msg.get("body", b"")
        if chunk:
            chunks.append(bytes(chunk))
        if not msg.get("more_body", False):
            break
    return b"".join(chunks)


def make_replay_receive(body: bytes, original_receive: Callable[[], Any]) -> Callable[[], Any]:
    """Return an ASGI ``receive`` callable replaying ``body`` once then delegating."""
    sent = False

    async def _receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return await original_receive()

    return _receive


async def send_asgi_json(
    send: Callable[[dict[str, Any]], Any],
    status: int,
    payload: Mapping[str, Any],
    *,
    no_store: bool = True,
) -> None:
    """Send a JSON response directly over raw ASGI ``send``."""
    body = json.dumps(payload).encode("utf-8")
    headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("ascii")),
    ]
    if no_store:
        headers.append((b"cache-control", b"no-store"))
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body, "more_body": False})


def require_relay_deps(
    *, addon: str = "proxy", label: str = "Proxy", need_httpx: bool = True
) -> tuple[Any, Any, Any | None]:
    """Lazily import ``(starlette, uvicorn, httpx)`` or raise a clear ``addon_missing`` refusal."""
    try:
        import starlette
        import uvicorn

        httpx_mod = None
        if need_httpx:
            import httpx

            httpx_mod = httpx
    except ImportError as exc:
        raise ActuatorRefusal(
            f"{label} requires the optional '{addon}' extra "
            f"(starlette, uvicorn{', httpx' if need_httpx else ''}). "
            f'Install with: pip install "actuator-train[{addon}]"',
            code="addon_missing",
            facts={"addon": addon},
            remedies=({"addon": addon},),
        ) from exc
    return starlette, uvicorn, httpx_mod


def json_response(
    payload: Any, *, status_code: int = 200, headers: Mapping[str, str] | None = None
) -> Any:
    from starlette.responses import JSONResponse

    return JSONResponse(
        payload, status_code=status_code, headers=dict(headers) if headers else None
    )


def raw_response(
    content: bytes,
    *,
    status_code: int = 200,
    headers: Mapping[str, str] | None = None,
    media_type: str | None = None,
) -> Any:
    from starlette.responses import Response

    return Response(
        content=content,
        status_code=status_code,
        headers=dict(headers) if headers else None,
        media_type=media_type,
    )


def streaming_response(
    iterator: AsyncIterator[bytes],
    *,
    status_code: int = 200,
    headers: Mapping[str, str] | None = None,
    media_type: str | None = "text/event-stream",
) -> Any:
    from starlette.responses import StreamingResponse

    return StreamingResponse(
        iterator,
        status_code=status_code,
        headers=dict(headers) if headers else None,
        media_type=media_type,
    )


def build_starlette_app(
    routes: Sequence[tuple[str, Callable[..., Any], Sequence[str]]],
    *,
    lifespan: Any = None,
    raw_path_guard: Callable[[dict[str, Any]], tuple[int, bytes] | None] | None = None,
    addon: str = "proxy",
    label: str = "Proxy",
) -> Any:
    """Build a Starlette ASGI app optionally wrapped with a pre-routing raw-path guard."""
    require_relay_deps(addon=addon, label=label, need_httpx=False)
    from starlette.applications import Starlette
    from starlette.routing import Route

    starlette_app = Starlette(
        routes=[Route(p, fn, methods=list(m)) for p, fn, m in routes], lifespan=lifespan
    )
    if raw_path_guard is None:
        return starlette_app

    async def guarded(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http":
            rejected = raw_path_guard(scope)
            if rejected is not None:
                status, body = rejected
                hdrs = [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ]
                await send({"type": "http.response.start", "status": status, "headers": hdrs})
                await send({"type": "http.response.body", "body": body, "more_body": False})
                return
        await starlette_app(scope, receive, send)

    return guarded


async def read_bounded_request_body(
    request: Any, max_bytes: int
) -> tuple[bytes | None, tuple[int, dict[str, Any]] | None]:
    """Read a Starlette request body strictly bounded to ``max_bytes`` (Content-Length & chunked)."""
    from starlette.requests import ClientDisconnect

    raw_cl = request.headers.get("content-length")
    if raw_cl is not None and raw_cl.strip():
        try:
            declared = int(raw_cl.strip())
        except ValueError:
            return None, (400, {"error": "invalid_content_length"})
        if declared < 0:
            return None, (400, {"error": "invalid_content_length"})
        if declared > max_bytes:
            return None, (413, {"error": "payload_too_large", "max_request_bytes": max_bytes})

    buf = bytearray()
    try:
        async for chunk in request.stream():
            if not chunk:
                continue
            if len(buf) + len(chunk) > max_bytes:
                return None, (413, {"error": "payload_too_large", "max_request_bytes": max_bytes})
            buf.extend(chunk)
    except ClientDisconnect:
        return None, (499, {"error": "client_disconnected"})
    return bytes(buf), None


async def read_bounded_response(resp: Any, max_bytes: int) -> tuple[bytes, bool]:
    """Read at most ``max_bytes`` from an ``httpx`` streaming response."""
    buf = bytearray()
    truncated = False
    async for chunk in resp.aiter_bytes():
        if not chunk:
            continue
        remaining = max_bytes - len(buf)
        if remaining <= 0:
            truncated = True
            break
        if len(chunk) > remaining:
            buf.extend(chunk[:remaining])
            truncated = True
            break
        buf.extend(chunk)
    return bytes(buf), truncated


async def read_bounded_prefix(
    resp: Any, max_bytes: int
) -> tuple[bytearray, bytes | None, AsyncIterator[bytes]]:
    """Read at most ``max_bytes`` from ``resp``; return ``(prefix, overflow_chunk, rest_iter)``."""
    buf = bytearray()
    it = resp.aiter_bytes().__aiter__()
    async for chunk in it:
        if not chunk:
            continue
        if len(buf) + len(chunk) > max_bytes:
            return buf, chunk, it
        buf.extend(chunk)
    return buf, None, it


class AsyncClientPool:
    """Lifespan-managed ``httpx.AsyncClient`` pool with ``follow_redirects=False, trust_env=False``."""

    def __init__(self, *, timeout_s: float = 600.0) -> None:
        self._timeout_s = float(timeout_s)
        self._active = False
        self._clients = {}

    def _new_client(self) -> Any:
        import httpx

        return httpx.AsyncClient(follow_redirects=False, trust_env=False, timeout=self._timeout_s)

    @contextlib.asynccontextmanager
    async def lifespan(self, on_start: Callable[[], Any] | None = None) -> AsyncIterator[None]:
        if on_start is not None:
            res = on_start()
            if hasattr(res, "__await__"):
                await res
        self._active = True
        self._clients[""] = self._new_client()
        try:
            yield
        finally:
            self._active = False
            to_close = list(self._clients.values())
            self._clients.clear()
            for client in to_close:
                with contextlib.suppress(BaseException):
                    await client.aclose()

    async def acquire(self, sni_hostname: str | None = None) -> tuple[Any, bool]:
        key = sni_hostname or ""
        if self._active:
            client = self._clients.get(key)
            if client is None:
                client = self._clients[key] = self._new_client()
            return client, False
        return self._new_client(), True

    @staticmethod
    async def open_stream(
        client: Any,
        method: str,
        candidate_urls: Sequence[str],
        *,
        content: bytes,
        headers: Mapping[str, str],
        extensions: Mapping[str, Any] | None = None,
    ) -> tuple[Any, Any]:
        import httpx

        last_exc: Exception | None = None
        for idx, url in enumerate(candidate_urls):
            cm = client.stream(method, url, content=content, headers=headers, extensions=extensions)
            try:
                return cm, await cm.__aenter__()
            except httpx.ConnectError as exc:
                last_exc = exc
                if idx + 1 >= len(candidate_urls):
                    raise
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("No candidate upstream URLs resolved")


class UvicornServerRunner:
    """Canonical Uvicorn socket binder and background/foreground server lifecycle."""

    def __init__(
        self,
        *,
        host: str,
        port: int = 0,
        thread_name: str = "actuator-relay",
        addon: str = "proxy",
        label: str = "Proxy",
        uds_path: Path | None = None,
    ) -> None:
        self.host = host
        self.requested_port = int(port)
        if not (0 <= self.requested_port <= 65535):
            raise ValueError(f"Invalid port {port!r}")
        self._thread_name = thread_name
        self._addon = addon
        self._label = label
        self._uds_path = uds_path
        self._bound_port: int | None = None
        self._sockets: list[socket.socket] = []
        self._server: Any = None
        self._thread: threading.Thread | None = None

    @property
    def bound_port(self) -> int | None:
        return self._bound_port

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def url(self) -> str:
        if self._bound_port is None:
            raise RuntimeError(f"{self._label} is not started")
        return format_bind_url(self.host, self._bound_port)

    def _bind_sockets(self) -> tuple[list[socket.socket], int]:
        sockets: list[socket.socket] = []
        try:
            tcp = socket.socket(
                socket.AF_INET6 if ":" in self.host else socket.AF_INET, socket.SOCK_STREAM
            )
            sockets.append(tcp)
            tcp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            tcp.bind((self.host, self.requested_port))
            tcp.listen(128)
            bound_port = int(tcp.getsockname()[1])
            if self._uds_path is not None:
                uds = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sockets.append(uds)
                old_umask = os.umask(0o177)
                try:
                    uds.bind(str(self._uds_path))
                finally:
                    os.umask(old_umask)
                os.chmod(self._uds_path, 0o600)
                uds.listen(128)
            return sockets, bound_port
        except BaseException:
            self._close_sockets(sockets)
            raise

    @staticmethod
    def _close_sockets(sockets: Sequence[socket.socket]) -> None:
        for sock in sockets:
            with contextlib.suppress(OSError):
                sock.close()

    def _make_server(
        self,
        app_factory: Callable[[], Any],
        on_bound: Callable[[int, str], None] | None,
        *,
        background: bool,
    ) -> tuple[Any, list[socket.socket], int, str]:
        _, uvicorn, _ = require_relay_deps(addon=self._addon, label=self._label, need_httpx=False)
        sockets, bound_port = self._bind_sockets()
        self._bound_port = bound_port
        self._sockets = sockets
        bound_url = format_bind_url(self.host, bound_port)
        if on_bound is not None:
            on_bound(bound_port, bound_url)
        cfg = uvicorn.Config(
            app_factory(), host=self.host, port=bound_port, log_level="warning", access_log=False
        )
        server = uvicorn.Server(cfg)
        if background:
            setattr(server, "install_signal_handlers", lambda: None)
        self._server = server
        return server, sockets, bound_port, bound_url

    def start(
        self,
        app_factory: Callable[[], Any],
        *,
        ready_timeout_s: float = 10.0,
        on_bound: Callable[[int, str], None] | None = None,
        readiness_probe: Callable[[str], bool] | None = None,
    ) -> str:
        """Bind socket(s) and start Uvicorn in a background daemon thread."""
        if self.is_running:
            return self.url
        sockets: list[socket.socket] = []
        started_thread = False
        try:
            server, sockets, bound_port, bound_url = self._make_server(
                app_factory, on_bound, background=True
            )

            def _serve() -> None:
                try:
                    server.run(sockets=sockets)
                finally:
                    self._close_sockets(sockets)

            thread = threading.Thread(target=_serve, name=self._thread_name, daemon=True)
            self._thread = thread
            thread.start()
            started_thread = True
            deadline = time.monotonic() + float(ready_timeout_s)
            while time.monotonic() < deadline:
                if not thread.is_alive():
                    raise RuntimeError(f"{self._label} thread exited before becoming ready")
                if readiness_probe(bound_url) if readiness_probe is not None else server.started:
                    return bound_url
                time.sleep(0.02)
            raise TimeoutError(
                (
                    f"{self._label} failed to start on {self.host}:{bound_port} within "
                    f"{ready_timeout_s:.1f}s"
                )
            )
        except BaseException:
            if started_thread:
                self.stop()
            else:
                self._close_sockets(sockets)
                self._sockets = []
                self._server = None
                self._bound_port = None
                if self._uds_path is not None:
                    with contextlib.suppress(OSError):
                        self._uds_path.unlink()
            raise

    def serve_forever(
        self,
        app_factory: Callable[[], Any],
        *,
        on_bound: Callable[[int, str], None] | None = None,
        on_listening: Callable[[str], None] | None = None,
    ) -> None:
        """Bind socket(s) and run Uvicorn in the foreground."""
        sockets: list[socket.socket] = []
        try:
            server, sockets, _port, bound_url = self._make_server(
                app_factory, on_bound, background=False
            )
            if on_listening is not None:
                on_listening(bound_url)
            server.run(sockets=sockets)
        finally:
            self._server = None
            self._sockets = []
            self._close_sockets(sockets)

    def stop(self, timeout_s: float = 5.0) -> None:
        """Stop Uvicorn cleanly, join background thread, and remove any UDS socket file."""
        server = self._server
        thread = self._thread
        sockets = self._sockets
        self._server = self._thread = None
        self._sockets = []
        if server is not None:
            server.should_exit = True
        if thread is not None and thread.is_alive():
            thread.join(timeout=float(timeout_s))
        self._close_sockets(sockets)
        if self._uds_path is not None:
            with contextlib.suppress(OSError):
                self._uds_path.unlink()
