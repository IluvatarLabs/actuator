# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Studio FastAPI app: auth/CSRF/Origin/Host security, system routes, and uvicorn server."""

from __future__ import annotations

import asyncio
import contextlib
import mimetypes
import os
import re
import secrets
import sys
import threading
import time
import traceback
from collections.abc import AsyncIterator, Sequence
from contextlib import suppress
from http import cookies
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from actuator import version as actuator_version
from actuator.errors import ActuatorRefusal, refusal_record
from actuator.eval.providers import LOCAL_JUDGES as JUDGE_MODELS, detect_local_clis
from actuator.eval.providers._cli import _env_allows_unisolated_cli
from actuator.net.auth import constant_time_equal, verify_bearer_token
from actuator.net.ssrf import is_loopback_host
from actuator.proxy.relay import UvicornServerRunner
from actuator.recipes import hardware, memory
from actuator.recipes.planner import extract_pipeline_doc as _extract_pipeline_doc
from actuator.server import (
    chat,
    mcp,
    routes_data,
    routes_jobs,
    routes_models,
    routes_recipes,
    settings,
)
from actuator.server.addons import _CATALOG, AddonManager, addon
from actuator.server.download import ARTIFACT_PATH, Tickets
from actuator.server.jobs.store import JobStore, NotFinished
from actuator.server.mcp_stdio import mcp_client_setup
from actuator.server.previews import _sanitize_preview_source_text
from actuator.server.web import (
    Answer,
    Body,
    Context,
    Ctx,
    FastAPI,
    Learned,
    NotFound,
    RedirectResponse,
    Request,
    Response,
    Routes,
    ShutdownSignal,
    Stopping,
    TooLarge,
    event_stream,
    host_in,
    in_thread,
)

__all__ = ["JobAPIServer", "_extract_pipeline_doc", "_sanitize_preview_source_text", "create_app"]
JUDGE_PROVIDERS = {k: tuple(v) for k, v in _CATALOG["judge_providers"].items()}
LOCAL_JUDGES = {
    "qwen3guard-0.6b": ("Qwen3Guard 0.6B (Local)", f"local:{JUDGE_MODELS['qwen3guard-0.6b']}"),
    "qwen3guard-4b": ("Qwen3Guard 4B (Local)", f"local:{JUDGE_MODELS['qwen3guard-4b']}"),
    "gpt-oss-safeguard-20b": (
        "GPT-OSS Safeguard 20B (Local)",
        f"local:{JUDGE_MODELS['gpt-oss-safeguard-20b']}",
    ),
    "ollama": ("Ollama (Local Server)", "ollama/qwen3:8b"),
    "vllm": ("vLLM (Local Server)", "vllm/Qwen/Qwen3-8B"),
}
MAX_UPLOAD_BYTES = 2 * 1024**3
DOCUMENTS = ("receipt", "quantized", "diff", "pipeline", "search", "brief", "refusal")
FEATURES = ("sse", "multipart-uploads", "adapter-toggle-compare", "addons-installer", "projects")
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
    "font-src 'self' data:; connect-src 'self' http: https:"
)
DESKTOP_ORIGINS = frozenset(
    {"tauri://localhost", "http://tauri.localhost", "https://tauri.localhost"}
)
API_GUIDE = (
    "Local and remote-attachable API for Actuator Studio: in-process recipe preview, validation, "
    "hardware diagnostics, real-time SSE job streaming, multipart binary uploads, warm "
    "adapter-toggled Compare Chat, and 1-click add-on installation (with off-request "
    "``download_bytes`` sizing on ``GET /v0/addons`` and ``addons.changed`` SSE updates)."
)
system = Routes("System")
addons = Routes("Add-ons")
pages = Routes("Pages")
_doc_lock = threading.Lock()
_doc_cache: list[Any] = [float("-inf"), {}]


@system.get("/v0/health")
def get_health(ctx: Ctx) -> Response:
    stop = ctx.stopping.flag.is_set()
    return Answer({"status": "stopping" if stop else "ok"}, status_code=503 if stop else 200)


@system.get("/v0/version")
def get_version() -> dict[str, Any]:
    return {
        "actuator": actuator_version(),
        "api": "v0",
        "documents": [f"actuator.{n}/v1" for n in DOCUMENTS],
        "streaming": True,
        "features": list(FEATURES),
    }


def _doctor_report(root: Path, *, refresh: bool) -> dict[str, Any]:
    from actuator.cli import _main as cli_main

    with _doc_lock:
        if refresh or time.monotonic() - _doc_cache[0] >= 5.0:
            before = os.environ.get("ACTUATOR_HOME")
            os.environ["ACTUATOR_HOME"] = str(root)
            try:
                _doc_cache[1] = cli_main._doctor(models=False)
            finally:
                os.environ.pop("ACTUATOR_HOME", None)
                if before is not None:
                    os.environ["ACTUATOR_HOME"] = before
            _doc_cache[0] = time.monotonic()
        report = dict(_doc_cache[1])
    said = cli_main._doctor_plain(report)

    def explained(group: str, name: str) -> dict[str, Any]:
        plain = said[group].get(name)
        return {"reason": report[group].get(name), **({"plain": plain} if plain else {})}

    return {
        **report,
        "engines": {n: explained("engines", n) for n in report["engines"]},
        "tools": {**report["tools"], "gguf": explained("tools", "gguf")},
    }


def _listed_models(ctx: Context) -> dict[str, Any]:
    listed = ctx.listed.get(routes_models.listed_key(hardware.detect()))
    if listed is None:
        return {"models": None, "default_model": None}
    rows = [{**r, "downloaded": memory.downloaded(hardware.pinned(r))} for r in listed["models"]]
    return {"models": rows, "default_model": listed["default_model"]}


@system.get("/v0/doctor")
async def get_doctor(ctx: Ctx, refresh: bool = False) -> dict[str, Any]:
    """Machine diagnostics, listed model fits, and add-ons (without engine ``download_bytes``)."""
    report, models, listed = await asyncio.gather(
        in_thread(ctx, lambda: _doctor_report(ctx.store.root, refresh=refresh)),
        in_thread(ctx, _listed_models, ctx),
        in_thread(ctx, lambda: ctx.addons.list_addons(sized=False)),
    )
    return {**report, **models, "addons": listed, "quarantined_jobs": list(ctx.store.quarantined)}


def _flags(ctx: Context) -> dict[str, str]:
    return {"allow_mcp": "--mcp"} if ctx.enable_mcp else {}


@system.get("/v0/settings")
def get_settings(ctx: Ctx) -> dict[str, Any]:
    return settings.state(ctx.store.root, flags=_flags(ctx))


@system.post("/v0/settings")
@system.patch("/v0/settings")
def save_settings(ctx: Ctx, body: Body) -> dict[str, Any]:
    saved = settings.save(body, ctx.store.root, flags=_flags(ctx))
    if "allow_abliteration" in body:
        ctx.store.events.publish("addons.changed", {})
    return saved


@system.get("/v0/mcp/config")
def get_mcp_config(ctx: Ctx) -> dict[str, Any]:
    allowed = settings.state(ctx.store.root, flags=_flags(ctx))["allow_mcp"]
    return {
        "enabled": bool(allowed["value"]),
        "set_by": allowed["set_by"],
        "setup": mcp_client_setup(),
    }


@system.get("/v0/providers/clis")
def get_providers_clis() -> dict[str, Any]:
    allowed = _env_allows_unisolated_cli()
    note = (
        "Unisolated CLI allowed via ACTUATOR_ALLOW_UNISOLATED_CLI=1 (lacks enforceable "
        "zero-tool isolation)."
        if allowed
        else "Not isolated for untrusted model outputs; set ACTUATOR_ALLOW_UNISOLATED_CLI=1 "
        "to opt in explicitly."
    )
    return {
        "clis": [
            {
                **row,
                "path": row["command"],
                "available": row["installed"],
                "usable": row["installed"] and (row["isolated"] or allowed),
                "isolation_note": None if row["isolated"] else note,
                "spec": row["spec_prefix"],
            }
            for row in detect_local_clis()
        ],
        "api_providers": [
            {
                "id": k,
                "name": name,
                "env_var": var,
                "spec_prefix": spec.partition("/")[0] + "/",
                "spec": spec,
                "configured": bool(os.environ.get(var)),
            }
            for k, (name, var, spec) in JUDGE_PROVIDERS.items()
        ],
        "local_models": [
            {
                "id": k,
                "name": name,
                "spec": spec,
                **(
                    {}
                    if spec.startswith("local:")
                    else {"spec_prefix": f"{re.split('[:/]', spec)[0]}/"}
                ),
                "backend": re.split("[:/]", spec)[0],
            }
            for k, (name, spec) in LOCAL_JUDGES.items()
        ],
    }


@addons.get("/v0/addons")
async def get_addons(ctx: Ctx) -> dict[str, Any]:
    """Every add-on with the Training Engine first, including learned ``download_bytes``."""
    return {"addons": await in_thread(ctx, ctx.addons.list_addons)}


@addons.post("/v0/addons/{name}/install")
def post_addon_install(ctx: Ctx, name: str) -> dict[str, Any]:
    return ctx.addons.start_install(name)


@addons.get("/v0/addons/{name}/stream")
async def stream_addon_install(ctx: Ctx, name: str) -> Response:
    addon(name)
    return event_stream(ctx.addons.stream_install(name, ctx.stopping))


def _page(name: str, cache: str) -> Response:
    root = Path(str(resources.files("actuator.ui") / "static")).resolve()
    file = (root / name).resolve()
    if not file.is_relative_to(root) or not file.is_file():
        raise NotFound(f"no web app file {name!r}")
    kind = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
    return Response(file.read_bytes(), media_type=kind, headers={"Cache-Control": cache})


@pages.get("/", include_in_schema=False)
def get_index() -> Response:
    return _page("index.html", "no-cache")


@pages.get("/assets/{path:path}", include_in_schema=False)
def get_asset(path: str) -> Response:
    return _page(f"assets/{path}", "public, max-age=31536000, immutable")


def _public_host(raw: str) -> str:
    item = raw.strip().lower().removeprefix("https://").rstrip("/")
    bad = not item or any(c.isspace() or c in "/\\@?#" for c in item)
    return "" if bad or not host_in(f"https://{item}") else item.removesuffix(":443")


def _same_origin(origin: str, host: str, *, https_only: bool = False) -> bool:
    try:
        parsed = urlsplit(origin)
    except ValueError:
        return False
    default = {"http": ":80", "https": ":443"}.get(parsed.scheme.lower())
    return (
        default is not None
        and (not https_only or default == ":443")
        and bool(parsed.netloc)
        and "@" not in parsed.netloc
        and not (parsed.path or parsed.query or parsed.fragment)
        and parsed.netloc.lower().removesuffix(default) == host.lower().removesuffix(default)
    )


def _error(status: int, code: str, reason: str, refusal: Any = None) -> Answer:
    extra = {} if refusal is None else {"refusal": refusal}
    return Answer({"error": {"code": code, "reason": reason}, **extra}, status_code=status)


def _defect(exc: Exception) -> Answer:
    traceback.print_exc()
    return _error(500, "defect", f"{type(exc).__name__}: {exc}")


def _check_access(request: Request, ctx: Context) -> tuple[Response | None, str | None]:
    host = request.headers.get("host", "").strip()
    origin = request.headers.get("origin")
    hosts = [host] if host else []
    if ctx.allow_remote and request.client and is_loopback_host(request.client.host):
        proxied = request.headers.get("x-forwarded-host", "").split(",", 1)[0].strip()
        if proxied and not any(c.isspace() or c in "/\\@" for c in proxied):
            hosts.append(proxied)
    pub = ctx.public_hosts
    hosts = [h for h in hosts if h.lower().removesuffix(":80").removesuffix(":443") not in pub]
    trusted = origin in DESKTOP_ORIGINS or (
        origin is not None
        and any(_same_origin(origin, h, https_only=h in pub) for h in (*hosts, *pub))
    )
    if request.method == "OPTIONS" and (origin in DESKTOP_ORIGINS or (origin and ctx.allow_remote)):
        return Response(status_code=204), origin
    if not ctx.allow_remote and not is_loopback_host(host_in(f"http://{host}")):
        msg = f"Host {host!r} is not a loopback name and this server is bound to loopback"
        return _error(403, "refused", msg), origin
    if request.method == "GET" and request.url.path == "/v0/health":
        return None, origin
    bearer = verify_bearer_token(request.headers, ctx.token)
    if (
        request.method != "GET"
        and origin is not None
        and not trusted
        and not (ctx.allow_remote and bearer)
    ):
        return _error(
            403, "refused", f"a {request.method} from another origin ({origin}) is refused"
        ), origin
    query = request.query_params
    if (
        request.method == "GET"
        and request.url.path == "/"
        and constant_time_equal(query.get("token") or "", ctx.token)
    ):
        jar = cookies.SimpleCookie({ctx.cookie_name: ctx.token})
        proto = request.headers.get("x-forwarded-proto", "").split(",", 1)[0].strip().lower()
        secure = {"secure": True} if pub and proto == "https" else {}
        jar[ctx.cookie_name].update({"httponly": True, "samesite": "Lax", "path": "/", **secure})
        hdr = {"Set-Cookie": jar[ctx.cookie_name].OutputString()}
        return RedirectResponse("/", status_code=303, headers=hdr), origin
    pairs = (c.partition("=") for c in request.headers.get("cookie", "").split(";"))
    sent_cookies = (
        []
        if origin is not None and not trusted
        else [v.strip() for n, _, v in pairs if n.strip() == ctx.cookie_name]
    )
    path = request.url.path
    allowed = bearer or any(bool(c) and constant_time_equal(c, ctx.token) for c in sent_cookies)
    if not allowed and request.method == "GET":
        art = ARTIFACT_PATH.fullmatch(path)
        ticket = query.get("ticket")
        if art and ticket and ctx.tickets.take(ticket, art.group(1)):
            allowed = True
        elif path.endswith(("/events", "/stream")) and constant_time_equal(
            query.get("token") or "", ctx.token
        ):
            allowed = True
    if allowed:
        return None, origin
    page = request.method == "GET" and not path.startswith("/v0/")
    if page or sent_cookies:
        where = f", or open the file {ctx.open_file}," if ctx.open_file is not None else ""
        why = (
            "This page needs the key the server made when it started. Paste the address the server "
            f"printed then (it ends in ?token= and the key) into a browser on this computer{where} "
            "or stop the server and start it again with `actuator ui`."
        )
    else:
        held = (
            f": the `token` in {ctx.info_file}, which only you can read"
            if ctx.info_file is not None
            else ""
        )
        why = (
            "This needs the key the server made when it started, sent as "
            f"`Authorization: Bearer <key>`{held}."
        )
    refused = _error(401, "unauthorized", why)
    refused.headers["WWW-Authenticate"] = "Bearer"
    return refused, origin


def _guard(app: FastAPI, ctx: Context) -> None:
    @app.middleware("http")
    async def security(request: Request, call_next: Any) -> Response:
        if request.url.path == "/mcp":
            try:
                return await call_next(request)
            except Exception as exc:
                return _defect(exc)
        answer, origin = _check_access(request, ctx)
        if answer is None:
            try:
                answer = await call_next(request)
            except Exception as exc:
                answer = _defect(exc)
        answer.headers.setdefault("X-Frame-Options", "DENY")
        answer.headers.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        desktop = origin in DESKTOP_ORIGINS
        if origin and (desktop or ctx.allow_remote):
            answer.headers["Access-Control-Allow-Origin"] = origin
            if desktop:
                answer.headers["Access-Control-Allow-Credentials"] = "true"
            answer.headers["Access-Control-Allow-Headers"] = "Authorization, Content-Type"
            answer.headers["Access-Control-Allow-Methods"] = "GET, POST, PATCH, DELETE, OPTIONS"
            answer.headers["Vary"] = "Origin"
        return answer

    @app.exception_handler(ActuatorRefusal)
    async def refused(_r: Request, exc: ActuatorRefusal) -> Response:
        if isinstance(exc, NotFinished):
            return _error(409, "refused", str(exc))
        record = refusal_record(exc) if exc.code or exc.remedies or exc.facts else None
        return _error(400, exc.code or "refused", str(exc), record)

    @app.exception_handler(NotFound)
    async def not_found(_r: Request, exc: NotFound) -> Response:
        return _error(404, "not_found", str(exc))

    @app.exception_handler(TooLarge)
    async def too_large(_r: Request, exc: TooLarge) -> Response:
        return _error(413, "refused", str(exc))

    @app.exception_handler(Stopping)
    async def stopping(_r: Request, _exc: Stopping) -> Response:
        return _error(503, "refused", "the server is stopping")


def create_app(
    store: JobStore,
    *,
    token: str | None = None,
    port: int = 8765,
    allow_remote: bool = False,
    enable_mcp: bool = False,
    public_hosts: Sequence[str] | str | None = None,
) -> FastAPI:
    sessions = chat.Chat(store.admission_lock, store.has_active_jobs, store.root)
    stopping = ShutdownSignal()

    def close_chat(folders: list[Path]) -> None:
        opened = sessions.open_model
        if opened is not None and any(Path(opened.artifact).is_relative_to(f) for f in folders):
            sessions.unload_locked()

    def models_changed() -> None:
        store.events.publish("models.changed", {})

    routes_models.configure_hub_timeouts()
    store.before_start = sessions.free_for_job
    store.before_remove = close_chat

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            stopping.trigger()
            hub = sys.modules.get("huggingface_hub.utils")
            if hub is not None:
                with suppress(Exception):
                    hub.close_session()

    app = FastAPI(
        title="Actuator Job API",
        version=actuator_version() or "0.0.0",
        description=API_GUIDE,
        servers=[{"url": f"http://127.0.0.1:{port}", "description": "Local Actuator server"}],
        openapi_url="/v0/openapi.json",
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )
    raw_hosts = os.environ.get("ACTUATOR_PUBLIC_HOST") if public_hosts is None else public_hosts
    items = raw_hosts.split(",") if isinstance(raw_hosts, str) else (raw_hosts or ())
    pub_hosts = tuple(dict.fromkeys(filter(None, (_public_host(str(x)) for x in items))))
    ctx = Context(
        store=store,
        token=(token or "").strip() or secrets.token_urlsafe(32),
        cookie_name=f"actuator-token-{port}",
        allow_remote=allow_remote,
        enable_mcp=enable_mcp,
        upload_limit=int(os.environ.get("ACTUATOR_MAX_UPLOAD_BYTES", MAX_UPLOAD_BYTES)),
        chat=sessions,
        chats=chat.Chats(store.root),
        addons=AddonManager(store.events, stopping=stopping.flag),
        tickets=Tickets(),
        stopping=stopping,
        listed=Learned(routes_models.listed_models, models_changed, stopping.flag),
        model_meta=Learned(
            routes_models.learn_model_meta,
            models_changed,
            stopping.flag,
            retry_if=lambda known: known is None or known["retry"],
        ),
        public_hosts=pub_hosts if allow_remote else (),
    )
    app.state.ctx = ctx
    described = app.openapi

    def guide() -> dict[str, Any]:
        schema = described()
        schema.setdefault("components", {})["securitySchemes"] = {
            "bearerAuth": {"type": "http", "scheme": "bearer"},
            "cookieAuth": {"type": "apiKey", "in": "cookie", "name": ctx.cookie_name},
        }
        schema["security"] = [{"bearerAuth": []}, {"cookieAuth": []}]
        return schema

    setattr(app, "openapi", guide)
    _guard(app, ctx)
    for part in (mcp, routes_recipes, routes_jobs, routes_data, routes_models, chat):
        for routes in part.ROUTES:
            app.include_router(routes)
    for routes in (system, addons, pages):
        app.include_router(routes)
    return app


class JobAPIServer:
    """Studio app bound on a port when constructed."""

    def __init__(self, address: tuple[str, int], store: JobStore, **options: Any) -> None:
        self._runner = UvicornServerRunner(*address, addon="app", label="Studio", own_signals=False)
        self._runner.listen(lambda: self._build(store, options))
        self.server_address = (address[0], self._runner.bound_port)

    def _build(self, store: JobStore, options: dict[str, Any]) -> FastAPI:
        self.app = create_app(store, port=self._runner.bound_port, **options)
        self.ctx: Context = self.app.state.ctx
        return self.app

    def serve_forever(self) -> None:
        try:
            self._runner.run()
        finally:
            self.ctx.stopping.trigger()

    def shutdown(self, timeout: float = 5.0) -> None:
        self.ctx.stopping.trigger()
        self._runner.stop(timeout)

    def server_close(self) -> None:
        self.shutdown(2.0)
        self.ctx.chat.close()
