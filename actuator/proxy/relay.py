"""Canonical lazy-Starlette HTTP/ASGI relay, SSRF-pinned client pool, and Uvicorn lifecycle."""

from __future__ import annotations

import codecs
import contextlib
import importlib.util
import os
import posixpath
import re
import socket
import threading
import time
import urllib.parse
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from wsgiref.util import is_hop_by_hop

from actuator.errors import ActuatorRefusal, addon_missing
from actuator.net.ssrf import is_loopback_host, unwrap_ip, validate_url_target


def filter_headers(headers: Mapping[str, str], *, strip: Iterable[str] = ()) -> dict[str, str]:
    """What a proxy may pass on: nothing about one connection or its framing, nor ``strip``."""
    dropped = {"host", "content-length", *strip}
    return {k: v for k, v in headers.items() if not is_hop_by_hop(k) and k.lower() not in dropped}


def validate_bind_host(
    host: str, *, allow_lan: bool = False, has_auth_token: bool = False, label: str = "Proxy"
) -> str:
    raw = str(host or "").strip()
    if not raw:
        raise ActuatorRefusal(f"{label} host must not be empty.")
    clean = raw[1:-1] if raw.startswith("[") and raw.endswith("]") else raw
    if is_loopback_host(clean, strict=True):
        return "127.0.0.1" if clean.lower() == "localhost" else clean
    if not allow_lan or not has_auth_token:
        raise ActuatorRefusal(
            f"Refusing non-loopback bind for {label} ({host!r}) without allow_lan and auth."
        )
    return clean


def is_safe_canonical_path(
    path: str,
    raw_path: bytes | str | None = None,
    *,
    exact_paths: frozenset[str],
    regex_patterns: Sequence[re.Pattern[str]] = (),
) -> bool:
    """Whether ``path`` is allowlisted and its undecoded ``raw_path`` spells the same thing."""
    if isinstance(raw_path, (bytes, bytearray)):
        raw_path = raw_path.decode("latin-1")
    if raw_path not in (None, "", path):
        return False
    if path in exact_paths:
        return True
    if ".." in path or path.startswith("//") or posixpath.normpath(path) != path:
        return False
    if any(not c.isprintable() or c.isspace() or c in "?#\\%;" for c in path):
        return False
    return any(r.fullmatch(path) for r in regex_patterns)


# An upstream may be on this computer or the local network, but its address is a bare base URL.
_UPSTREAM = {"allow_loopback": True, "allow_private": True, "allow_query": False}


def validate_upstream_url(url: str) -> str:
    """SSRF-check an upstream base URL and drop its trailing API-version path."""
    raw = str(url or "").strip()
    validate_url_target(raw, **_UPSTREAM, allow_fragment=False)
    p = urllib.parse.urlsplit(raw)
    path = re.sub(r"/v1(?:beta)?/*$", "", p.path.rstrip("/")).rstrip("/")
    return urllib.parse.urlunsplit((p.scheme.lower(), p.netloc, path, "", ""))


def resolve_pinned_upstream(base_url: str) -> tuple[list[str], str | None, str | None]:
    """Base URLs on the vetted IPs, plus the Host header and TLS name the original URL needs."""
    target = validate_url_target(base_url, **_UPSTREAM, allow_fragment=False)
    host = target.hostname.lower().rstrip(".")
    if unwrap_ip(host) is not None or not target.pinned_ips:
        return [base_url], None, None
    p = urllib.parse.urlsplit(base_url)
    port = f":{p.port}" if p.port is not None else ""
    netlocs = [f"[{ip}]{port}" if ":" in ip else f"{ip}{port}" for ip in target.pinned_ips]
    bases = [urllib.parse.urlunsplit((target.scheme, n, p.path, "", "")) for n in netlocs]
    return bases, p.netloc, (host if target.scheme == "https" else None)


class Utf8LineDecoder:
    """Split a byte stream into text lines, reading at most ``max_bytes`` of it."""

    def __init__(self, max_bytes: int | None = None) -> None:
        self._dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._buf = ""
        self._room = max_bytes
        self.truncated = False

    def feed(self, chunk: bytes, *, final: bool = False) -> list[str]:
        if self._room is not None:
            self.truncated = self.truncated or len(chunk) > self._room
            chunk = chunk[: self._room]
            self._room -= len(chunk)
        *lines, self._buf = (self._buf + self._dec.decode(chunk, final=final)).split("\n")
        if final and self._buf:
            lines.append(self._buf)
            self._buf = ""
        return [line.rstrip("\r") for line in lines]

    def finish(self) -> list[str]:
        return self.feed(b"", final=True)


def require_relay_deps(
    *, addon: str = "proxy", label: str = "Proxy", need_httpx: bool = True
) -> None:
    needed = ("starlette", "uvicorn", "httpx") if need_httpx else ("starlette", "uvicorn")
    if any(importlib.util.find_spec(name) is None for name in needed):
        raise addon_missing(f'{label} requires pip install "actuator-train[{addon}]".', addon)


def json_response(payload: Any, **options: Any) -> Any:
    from starlette.responses import JSONResponse

    return JSONResponse(payload, **options)


def raw_response(content: bytes | AsyncIterator[bytes], **options: Any) -> Any:
    from starlette.responses import Response, StreamingResponse

    return (Response if isinstance(content, bytes) else StreamingResponse)(content, **options)


def build_starlette_app(
    routes: Sequence[tuple[str, Callable[..., Any], Sequence[str]]],
    *,
    lifespan: Any,
    raw_path_guard: Callable[[dict[str, Any]], tuple[int, dict[str, Any]] | None],
) -> Any:
    """Starlette app whose ``raw_path_guard`` may refuse a request before routing decodes it."""
    from starlette.applications import Starlette
    from starlette.routing import Route

    app = Starlette(routes=[Route(p, fn, methods=m) for p, fn, m in routes], lifespan=lifespan)

    async def guarded(scope: dict[str, Any], receive: Any, send: Any) -> None:
        refusal = raw_path_guard(scope) if scope.get("type") == "http" else None
        if refusal is not None:
            status, payload = refusal
            resp = json_response(payload, status_code=status, headers={"cache-control": "no-store"})
            await resp(scope, receive, send)
        else:
            await app(scope, receive, send)

    return guarded


async def read_bounded_request_body(
    request: Any, max_bytes: int
) -> tuple[bytes | None, tuple[int, dict[str, Any]] | None]:
    from starlette.requests import ClientDisconnect

    too_large = (413, {"error": "payload_too_large", "max_request_bytes": max_bytes})
    declared = (request.headers.get("content-length") or "0").strip()
    if not declared.isdecimal():
        return None, (400, {"error": "invalid_content_length"})
    if int(declared) > max_bytes:
        return None, too_large
    buf = bytearray()
    try:
        async for chunk in request.stream():
            if len(buf) + len(chunk) > max_bytes:
                return None, too_large
            buf.extend(chunk)
    except ClientDisconnect:
        return None, (499, {"error": "client_disconnected"})
    return bytes(buf), None


async def read_bounded_prefix(reply: Any, most: int) -> tuple[bytes, AsyncIterator[bytes] | None]:
    """The whole body, and None; or if it is longer, its start and all of it as a stream."""
    start = bytearray()
    chunks = reply.aiter_bytes()

    async def everything() -> AsyncIterator[bytes]:
        yield bytes(start)
        async for chunk in chunks:
            yield chunk

    async for chunk in chunks:
        start.extend(chunk)
        if len(start) > most:
            return bytes(start[:most]), everything()
    return bytes(start), None


@dataclass
class AsyncClientPool:
    """One httpx client per TLS name, closed with the app that uses them."""

    timeout_s: float = 600.0
    _clients: dict[str, Any] = field(default_factory=dict, init=False)

    @contextlib.asynccontextmanager
    async def lifespan(self) -> AsyncIterator[None]:
        try:
            yield
        finally:
            for client in self._clients.values():
                with contextlib.suppress(Exception):
                    await client.aclose()
            self._clients.clear()

    async def open_stream(
        self, tls_name: str | None, method: str, candidate_urls: Sequence[str], **request: Any
    ) -> tuple[Any, Any]:
        """Open the first candidate that accepts a connection; returns (context, response)."""
        import httpx

        key = tls_name or ""
        if key not in self._clients:
            self._clients[key] = httpx.AsyncClient(
                follow_redirects=False, trust_env=False, timeout=self.timeout_s
            )
        client = self._clients[key]
        request["extensions"] = {"sni_hostname": tls_name} if tls_name else None
        for url in candidate_urls[:-1]:
            cm = client.stream(method, url, **request)
            with contextlib.suppress(httpx.ConnectError):
                return cm, await cm.__aenter__()
        cm = client.stream(method, candidate_urls[-1], **request)
        return cm, await cm.__aenter__()


@dataclass
class UvicornServerRunner:
    """A web app on a port of its own, and on a 0600 Unix socket if asked."""

    host: str
    port: int = 0
    thread_name: str = "actuator-relay"
    addon: str = "proxy"
    label: str = "Proxy"
    uds_path: Path | None = None
    own_signals: bool = True
    bound_port: int | None = field(default=None, init=False)
    _sockets: list[socket.socket] = field(default_factory=list, init=False)
    _server: Any = field(default=None, init=False)
    _done: threading.Event = field(default_factory=threading.Event, init=False)

    def __post_init__(self) -> None:
        if not 0 <= self.port <= 65535:
            raise ValueError(f"Invalid port {self.port!r}")
        self._done.set()

    @property
    def is_running(self) -> bool:
        return not self._done.is_set()

    @property
    def url(self) -> str:
        if self.bound_port is None:
            raise RuntimeError(f"{self.label} is not started")
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{host}:{self.bound_port}"

    def listen(self, app_factory: Callable[[], Any]) -> str:
        """Take the port, then build the app, which may read it; ``run`` starts answering."""
        require_relay_deps(addon=self.addon, label=self.label, need_httpx=False)
        import uvicorn

        family = socket.AF_INET6 if ":" in self.host else socket.AF_INET
        try:
            tcp = socket.create_server((self.host, self.port), family=family, backlog=128)
            self._sockets = [tcp]
            if self.uds_path is not None:
                uds = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                self._sockets.append(uds)
                old_umask = os.umask(0o177)
                try:
                    uds.bind(str(self.uds_path))
                finally:
                    os.umask(old_umask)
                os.chmod(self.uds_path, 0o600)
                uds.listen(128)
            self.bound_port = int(tcp.getsockname()[1])
            quiet = {"log_level": "warning", "access_log": False, "proxy_headers": False}
            config = uvicorn.Config(app_factory(), host=self.host, port=self.bound_port, **quiet)
            self._server = uvicorn.Server(config)
        except BaseException:
            self.stop()
            raise
        if not self.own_signals:
            self._server.capture_signals = contextlib.nullcontext
        return self.url

    def run(self) -> None:
        """Answer requests on this thread until ``stop``."""
        self._done.clear()
        try:
            self._server.run(sockets=self._sockets)
        finally:
            self._done.set()
            self.stop()

    def start(self, app_factory: Callable[[], Any], *, ready_timeout_s: float = 10.0) -> str:
        """Run on a thread of its own, and return the address once it answers."""
        if self.is_running:
            return self.url
        url = self.listen(app_factory)
        server = self._server
        self._done.clear()
        threading.Thread(target=self.run, name=self.thread_name, daemon=True).start()
        try:
            deadline = time.monotonic() + float(ready_timeout_s)
            while time.monotonic() < deadline:
                if not self.is_running:
                    raise RuntimeError(f"{self.label} exited before becoming ready")
                if server.started:
                    return url
                time.sleep(0.02)
            raise TimeoutError(f"{self.label} failed to start on {self.host}:{self.bound_port}")
        except BaseException:
            self.stop()
            self.bound_port = None
            raise

    def stop(self, timeout_s: float = 5.0) -> None:
        if self._server is not None:
            self._server.should_exit = True
        self._done.wait(float(timeout_s))
        for sock in self._sockets:
            with contextlib.suppress(OSError):
                sock.close()
        if self.uds_path is not None and self._sockets:
            self.uds_path.unlink(missing_ok=True)
        self._server = None
        self._sockets = []
