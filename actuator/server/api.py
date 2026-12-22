# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""FastAPI + SSE server assembly, fail-closed security middleware, and Uvicorn lifecycle.

All business logic for pipeline blocks, pre-parse ordering, ``Fix Order``, and round-trip
edits lives in Apache-2.0 Core (``actuator.recipes.planner``). Route handlers are organized
by capability under ``actuator/server/routes/``.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import secrets
import socket
import sys
import threading
import traceback
from collections.abc import AsyncIterator, Iterator
from contextlib import suppress
from http import cookies
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from actuator.errors import ActuatorRefusal, install_command, refusal_record
from actuator.net.auth import constant_time_equal
from actuator.recipes.planner import (
    build_block_catalog as _pipeline_blocks_payload,
    extract_pipeline_doc as _extract_pipeline_doc,
)
from actuator.server import download
from actuator.server.addons import AddonManager
from actuator.server.chat import ChatSessionManager, ChatThreadStore
from actuator.server.jobs import JobStore, NotFinished, ShutdownSignal
from actuator.server.learned import Learned
from actuator.server.routes import (
    CONTENT_SECURITY_POLICY,
    DOCUMENTS,
    TAURI_ORIGINS,
    ServerContext,
    _NotFound,
    _PayloadTooLarge,
    error_payload,
    finite_response,
    is_loopback as _is_loopback,
    unauthorized,
)
from actuator.server.routes.chat import register_chat_routes
from actuator.server.routes.data import register_data_routes
from actuator.server.routes.job_artifacts import register_job_artifact_routes
from actuator.server.routes.jobs import register_job_routes
from actuator.server.routes.models import (
    configure_hub_timeouts,
    learn_model_meta,
    listed_models,
    register_model_routes,
)
from actuator.server.routes.recipes import (
    preview_compatibility as _preview_compatibility,
    register_recipe_routes,
    sanitize_preview_source_text as _sanitize_preview_source_text,
    validate_in_process as _validate_in_process,
)
from actuator.server.routes.system import (
    API_GUIDE,
    DoctorCache,
    build_openapi_schema,
    register_system_routes,
)

try:
    from fastapi import Request
    from fastapi.responses import Response
except ModuleNotFoundError:
    Request = Any
    Response = Any

__all__ = [
    "API_GUIDE",
    "CONTENT_SECURITY_POLICY",
    "DOCUMENTS",
    "JobAPIServer",
    "_extract_pipeline_doc",
    "_is_loopback",
    "_pipeline_blocks_payload",
    "_preview_compatibility",
    "_sanitize_preview_source_text",
    "_validate_in_process",
    "create_app",
    "unauthorized",
]

DEFAULT_MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024


def _require_server_deps() -> tuple[Any, Any]:
    try:
        import fastapi
        import uvicorn
    except ModuleNotFoundError as exc:
        raise ActuatorRefusal(
            f"The Actuator server requires {exc.name}. Install the app extras: "
            f"{install_command('app')} (fastapi, uvicorn, python-multipart)."
        ) from None
    return fastapi, uvicorn


def _parse_cookies(header: str, cookie_name: str) -> list[str]:
    pairs = (piece.partition("=") for piece in header.split(";"))
    return [value.strip() for name, _, value in pairs if name.strip() == cookie_name]


def _make_cookie(cookie_name: str, token: str) -> str:
    jar = cookies.SimpleCookie()
    jar[cookie_name] = token
    kept = jar[cookie_name]
    kept["httponly"] = True
    kept["samesite"] = "Lax"
    kept["path"] = "/"
    return kept.OutputString()


def _is_same_origin(origin: str, host: str) -> bool:
    try:
        parsed = urlsplit(origin)
    except ValueError:
        return False
    scheme = parsed.scheme.lower()
    if (
        scheme not in ("http", "https")
        or not host
        or parsed.username is not None
        or parsed.password is not None
    ):
        return False
    netloc = parsed.netloc.lower()
    target = host.lower()
    if netloc == target:
        return True
    default_port = ":443" if scheme == "https" else ":80"
    return target.endswith(default_port) and netloc == target[: -len(default_port)]


def _request_hosts(request: Any, *, allow_remote: bool) -> tuple[str, ...]:
    host = request.headers.get("host", "").strip()
    hosts: list[str] = [host] if host else []
    if allow_remote and request.client is not None and _is_loopback(request.client.host):
        first = request.headers.get("x-forwarded-host", "").split(",", 1)[0].strip()
        if (
            first
            and not any(ch.isspace() or ch in "/\\@" for ch in first)
            and first.lower() not in {h.lower() for h in hosts}
        ):
            hosts.append(first)
    return tuple(hosts)


def _add_security_headers(response: Any, origin: str | None, *, allow_remote: bool) -> Any:
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
    if origin and (origin in TAURI_ORIGINS or allow_remote):
        response.headers["Access-Control-Allow-Origin"] = origin
        if origin in TAURI_ORIGINS:
            response.headers["Access-Control-Allow-Credentials"] = "true"
        response.headers["Access-Control-Allow-Headers"] = "Authorization, Content-Type"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, PATCH, DELETE, OPTIONS"
        response.headers["Vary"] = "Origin"
    return response


def _install_security_and_errors(app: Any, ctx: ServerContext) -> None:
    from fastapi.responses import RedirectResponse, Response

    def _matches(given: str) -> bool:
        return constant_time_equal(given, ctx.token)

    def _has_bearer(request: Request) -> bool:
        scheme, _, given = request.headers.get("authorization", "").partition(" ")
        return scheme.lower() == "bearer" and _matches(given.strip())

    def _origin_matches(request: Request, origin: str) -> bool:
        return any(
            _is_same_origin(origin, c)
            for c in _request_hosts(request, allow_remote=ctx.allow_remote)
        )

    def _is_cross_origin(request: Request) -> bool:
        origin = request.headers.get("origin")
        return (
            origin is not None
            and origin not in TAURI_ORIGINS
            and not _origin_matches(request, origin)
        )

    def _authorized(request: Request) -> bool:
        if request.method == "GET":
            wanted = download.ARTIFACT_PATH.fullmatch(request.url.path)
            ticket = request.query_params.get("ticket", "")
            if wanted and ticket and ctx.tickets.take(ticket, wanted.group(1)):
                return True
        if _has_bearer(request):
            return True
        if not _is_cross_origin(request):
            if any(
                _matches(val)
                for val in _parse_cookies(request.headers.get("cookie", ""), ctx.cookie_name)
            ):
                return True
        if request.method == "GET" and request.url.path.endswith(("/events", "/stream")):
            qtok = request.query_params.get("token", "")
            if qtok and _matches(qtok):
                return True
        return False

    @app.middleware("http")
    async def security_middleware(request: Request, call_next: Any) -> Response:
        if request.url.path == "/mcp":
            try:
                return await call_next(request)
            except Exception as exc:
                traceback.print_exc()
                return finite_response(
                    error_payload("defect", f"{type(exc).__name__}: {exc}"), status_code=500
                )

        host = request.headers.get("host", "")
        origin = request.headers.get("origin")
        hostname: str | None = None
        if host:
            try:
                ph = urlsplit(f"//{host}")
                hostname = ph.hostname
                _ = ph.port
            except ValueError:
                hostname = None

        if request.method == "OPTIONS" and origin and (origin in TAURI_ORIGINS or ctx.allow_remote):
            return _add_security_headers(
                Response(status_code=204), origin, allow_remote=ctx.allow_remote
            )
        if not ctx.allow_remote and not _is_loopback(hostname):
            return _add_security_headers(
                finite_response(
                    error_payload(
                        "refused",
                        (
                            f"Host {host!r} is not a loopback name and this server is bound "
                            "to loopback"
                        ),
                    ),
                    status_code=403,
                ),
                origin,
                allow_remote=ctx.allow_remote,
            )
        if request.method != "GET" and origin is not None:
            if (
                not _origin_matches(request, origin)
                and origin not in TAURI_ORIGINS
                and not (ctx.allow_remote and _has_bearer(request))
            ):
                return _add_security_headers(
                    finite_response(
                        error_payload(
                            "refused",
                            f"a {request.method} from another origin ({origin}) is refused",
                        ),
                        status_code=403,
                    ),
                    origin,
                    allow_remote=ctx.allow_remote,
                )
        if (
            request.method == "GET"
            and request.url.path == "/"
            and request.query_params.get("token")
            and _matches(request.query_params.get("token", ""))
        ):
            resp = RedirectResponse(url="/", status_code=303)
            resp.headers["Set-Cookie"] = _make_cookie(ctx.cookie_name, ctx.token)
            return _add_security_headers(resp, origin, allow_remote=ctx.allow_remote)
        if not _authorized(request):
            is_page = request.method == "GET" and not request.url.path.startswith("/v0/")
            has_cookie = not _is_cross_origin(request) and bool(
                _parse_cookies(request.headers.get("cookie", ""), ctx.cookie_name)
            )
            reason = unauthorized(
                app.state.open_file, app.state.info_file, browser=is_page or has_cookie
            )
            resp = finite_response(error_payload("unauthorized", reason), status_code=401)
            resp.headers["WWW-Authenticate"] = "Bearer"
            return _add_security_headers(resp, origin, allow_remote=ctx.allow_remote)
        try:
            response = await call_next(request)
        except Exception as exc:
            traceback.print_exc()
            response = finite_response(
                error_payload("defect", f"{type(exc).__name__}: {exc}"), status_code=500
            )
        return _add_security_headers(response, origin, allow_remote=ctx.allow_remote)

    @app.exception_handler(NotFinished)
    async def _handle_not_finished(_req: Request, exc: NotFinished) -> Response:
        return finite_response(error_payload("refused", str(exc)), status_code=409)

    @app.exception_handler(_PayloadTooLarge)
    async def _handle_too_large(_req: Request, exc: _PayloadTooLarge) -> Response:
        return finite_response(error_payload("refused", str(exc)), status_code=413)

    @app.exception_handler(ActuatorRefusal)
    async def _handle_refusal(_req: Request, exc: ActuatorRefusal) -> Response:
        ref = refusal_record(exc) if (exc.code or exc.remedies or exc.facts) else None
        return finite_response(
            error_payload(exc.code or "refused", str(exc), refusal=ref), status_code=400
        )

    @app.exception_handler(_NotFound)
    async def _handle_not_found(_req: Request, exc: _NotFound) -> Response:
        return finite_response(error_payload("not_found", str(exc)), status_code=404)


def create_app(
    store: JobStore,
    *,
    token: str | None = None,
    port: int = 8765,
    allow_remote: bool = False,
    enable_mcp: bool = False,
    chat_manager: ChatSessionManager | None = None,
    addon_manager: AddonManager | None = None,
) -> Any:
    """Create the FastAPI ASGI application for Actuator Studio."""
    _require_server_deps()
    from fastapi import FastAPI

    from actuator import version as actuator_version
    from actuator.server.mcp import create_mcp_router
    from actuator.server.settings import mcp_allowed

    server_token = token or secrets.token_urlsafe(32)
    cookie_name = f"actuator-token-{port}"
    chat = chat_manager or ChatSessionManager(
        store.admission_lock, store.has_active_jobs, allowed_steering_root=store.root
    )
    if getattr(chat, "allowed_steering_root", None) is None:
        chat.allowed_steering_root = store.root
    addons = addon_manager or AddonManager(store.events)
    stopping = ShutdownSignal()
    store.before_start = chat.free_for_job

    def _close_chat_in(folders: list[Path]) -> None:
        warm = chat.warm_artifact
        if warm is not None and any(Path(warm).is_relative_to(folder) for folder in folders):
            chat.unload_locked()

    configure_hub_timeouts()
    store.before_remove = _close_chat_in
    listed = Learned(
        listed_models,
        changed=lambda: store.events.publish("models.changed", {}),
        stop=stopping.flag,
    )
    model_meta = Learned(
        learn_model_meta,
        changed=lambda: store.events.publish("models.changed", {}),
        stop=stopping.flag,
        retry_if=lambda value: (
            value is None or bool(isinstance(value, dict) and value.get("retry"))
        ),
    )

    @contextlib.asynccontextmanager
    async def _lifespan(_app: Any) -> AsyncIterator[None]:
        try:
            yield
        finally:
            stopping.trigger()
            if "huggingface_hub.utils" in sys.modules:
                with suppress(Exception):
                    sys.modules["huggingface_hub.utils"].close_session()

    app = FastAPI(
        title="Actuator Job API",
        version=actuator_version() or "0.0.0",
        description=API_GUIDE,
        openapi_url="/v0/openapi.json",
        docs_url=None,
        redoc_url=None,
        lifespan=_lifespan,
    )
    setattr(app, "openapi", lambda: build_openapi_schema(app, cookie_name=cookie_name, port=port))
    app.state.store, app.state.token, app.state.port = store, server_token, port
    app.state.cookie_name, app.state.allow_remote, app.state.enable_mcp = (
        cookie_name,
        allow_remote,
        bool(enable_mcp),
    )
    app.state.chat, app.state.addons, app.state.stopping = chat, addons, stopping
    app.state.open_file, app.state.info_file = None, None

    ctx = ServerContext(
        app=app,
        store=store,
        token=server_token,
        port=port,
        cookie_name=cookie_name,
        allow_remote=allow_remote,
        enable_mcp=bool(enable_mcp),
        upload_limit=int(
            os.environ.get("ACTUATOR_MAX_UPLOAD_BYTES", str(DEFAULT_MAX_UPLOAD_BYTES))
        ),
        chat=chat,
        thread_store=ChatThreadStore(store.root),
        addons=addons,
        tickets=download.Tickets(),
        doctor_cache=DoctorCache(ttl_seconds=5.0),
        stopping=stopping,
        listed=listed,
        model_meta=model_meta,
    )

    app.include_router(
        create_mcp_router(
            lambda: app,
            get_bearer_token=lambda: app.state.token,
            is_enabled=lambda: bool(app.state.enable_mcp or mcp_allowed()),
            allow_remote=lambda: bool(app.state.allow_remote),
        )
    )
    _install_security_and_errors(app, ctx)
    register_system_routes(app, ctx)
    register_recipe_routes(app, ctx)
    register_job_routes(app, ctx)
    register_job_artifact_routes(app, ctx)
    register_data_routes(app, ctx)
    register_model_routes(app, ctx)
    register_chat_routes(app, ctx)
    return app


class JobAPIServer:
    """Uvicorn-backed HTTP server wrapping :func:`create_app` with pre-bound socket support."""

    def __init__(
        self,
        address: tuple[str, int],
        store: JobStore,
        *,
        token: str | None = None,
        allow_remote: bool = False,
        enable_mcp: bool = False,
        chat_manager: ChatSessionManager | None = None,
        addon_manager: AddonManager | None = None,
    ) -> None:
        _, uvicorn = _require_server_deps()
        host, port = address
        sock = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            sock.listen(128)
        except OSError:
            sock.close()
            raise

        self._socket = sock
        self.server_address = sock.getsockname()[:2]
        self.token = token or secrets.token_urlsafe(32)
        self.cookie_name = f"actuator-token-{self.server_address[1]}"
        self.store = store
        self.allow_remote = allow_remote
        self.enable_mcp = bool(enable_mcp)
        self.daemon_threads = True
        self.app = create_app(
            store,
            token=self.token,
            port=self.server_address[1],
            allow_remote=allow_remote,
            enable_mcp=self.enable_mcp,
            chat_manager=chat_manager,
            addon_manager=addon_manager,
        )
        config = uvicorn.Config(
            self.app,
            host=host,
            port=self.server_address[1],
            log_level="warning",
            access_log=False,
            proxy_headers=False,
        )

        class _Server(uvicorn.Server):
            @contextlib.contextmanager
            def capture_signals(self) -> Iterator[None]:
                yield

        self._uvicorn = _Server(config)
        self._started = threading.Event()
        self._done = threading.Event()

    open_file = property(
        lambda self: self.app.state.open_file,
        lambda self, v: setattr(self.app.state, "open_file", v),
    )
    info_file = property(
        lambda self: self.app.state.info_file,
        lambda self, v: setattr(self.app.state, "info_file", v),
    )

    def serve_forever(self) -> None:
        self._started.set()
        try:
            asyncio.run(self._uvicorn.serve(sockets=[self._socket]))
        finally:
            self.app.state.stopping.trigger()
            self._done.set()

    def shutdown(self) -> None:
        self.app.state.stopping.trigger()
        self._uvicorn.should_exit = True
        if self._started.is_set():
            self._done.wait(timeout=5.0)

    def server_close(self) -> None:
        self.app.state.stopping.trigger()
        self._uvicorn.should_exit = True
        if self._started.is_set():
            self._done.wait(timeout=2.0)
        with suppress(OSError):
            self._socket.close()
        self.app.state.chat.close()
