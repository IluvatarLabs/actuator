# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""System, diagnostics, settings, providers, add-ons, OpenAPI, and static UI routes."""

from __future__ import annotations

import asyncio
import logging
import mimetypes
import os
import threading
import time
from collections.abc import AsyncIterator
from importlib import resources
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.server.addons import ADDONS_BY_NAME
from actuator.server.jobs import Stopping
from actuator.server.mcp import mcp_client_setup
from actuator.server.routes import (
    DOCUMENTS,
    ServerContext,
    _NotFound,
    error_payload,
    finite_response,
    json_object,
    run_daemon,
    sse_frame,
)
from actuator.server.routes.models import listed_key

try:
    from fastapi import Request
    from fastapi.responses import Response
except ModuleNotFoundError:
    Request = Any
    Response = Any

logger = logging.getLogger(__name__)

API_GUIDE = (
    "Local and remote-attachable API for Actuator Studio: in-process recipe preview, validation, "
    "hardware diagnostics, real-time SSE job streaming, multipart binary uploads, warm "
    "adapter-toggled Compare Chat, and 1-click add-on installation."
)


class DoctorCache:
    """Short-TTL in-process cache for ``GET /v0/doctor`` (sub-50 ms responses)."""

    def __init__(self, ttl_seconds: float = 5.0) -> None:
        self._ttl = ttl_seconds
        self._lock = threading.Lock()
        self._cached_at = 0.0
        self._cached: dict[str, Any] | None = None

    def get(self, root: Path, *, refresh: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            if not refresh and self._cached is not None and (now - self._cached_at) < self._ttl:
                return dict(self._cached)
            from actuator.cli import _main as cli_main

            prev = os.environ.get("ACTUATOR_HOME")
            os.environ["ACTUATOR_HOME"] = str(root)
            try:
                report = cli_main._doctor(models=False)
            finally:
                if prev is None:
                    os.environ.pop("ACTUATOR_HOME", None)
                else:
                    os.environ["ACTUATOR_HOME"] = prev
            self._cached = dict(report)
            self._cached_at = time.monotonic()
            return dict(report)


def _static_file(relative: str) -> tuple[bytes, str]:
    root = Path(str(resources.files("actuator.ui") / "static")).resolve()
    cleaned = relative.lstrip("/") or "index.html"
    target = (root / cleaned).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise _NotFound(f"no web app file {relative!r}")
    return target.read_bytes(), (mimetypes.guess_type(target.name)[0] or "application/octet-stream")


def build_openapi_schema(app: Any, *, cookie_name: str, port: int) -> dict[str, Any]:
    """Build and cache the OpenAPI schema with security schemes and core Studio component types."""
    if app.openapi_schema is not None:
        return app.openapi_schema
    from fastapi.openapi.utils import get_openapi

    schema = get_openapi(
        title=app.title,
        version=app.version,
        openapi_version=app.openapi_version,
        description=app.description,
        routes=app.routes,
    )
    schema.setdefault("components", {})["securitySchemes"] = {
        "bearerAuth": {"type": "http", "scheme": "bearer"},
        "cookieAuth": {"type": "apiKey", "in": "cookie", "name": cookie_name},
    }
    schemas = schema["components"].setdefault("schemas", {})
    schemas.update(
        {
            "CompatFinding": {
                "type": "object",
                "required": ["code", "message", "remedy"],
                "properties": {
                    "level": {
                        "type": "string",
                        "enum": ["incompatible", "ordered", "degraded", "compatible"],
                    },
                    "state": {
                        "type": "string",
                        "enum": ["incompatible", "ordered", "degraded", "compatible"],
                    },
                    "code": {"type": "string"},
                    "block_a": {"type": "string"},
                    "block_b": {"type": "string"},
                    "stage_ids": {"type": "array", "items": {"type": "string"}},
                    "message": {"type": "string"},
                    "remedy": {"type": "string"},
                },
            },
            "CompatReport": {
                "type": "object",
                "required": ["ok", "findings"],
                "properties": {
                    "ok": {"type": "boolean"},
                    "findings": {
                        "type": "array",
                        "items": {"$ref": "#/components/schemas/CompatFinding"},
                    },
                },
            },
            "ValidateResponse": {
                "type": "object",
                "required": ["ok", "errors", "warnings"],
                "properties": {
                    "ok": {"type": "boolean"},
                    "valid": {"type": "boolean"},
                    "errors": {"type": "array", "items": {"type": "string"}},
                    "warnings": {"type": "array", "items": {"type": "string"}},
                    "compatibility": {
                        "anyOf": [{"$ref": "#/components/schemas/CompatReport"}, {"type": "null"}]
                    },
                    "pipeline": {"anyOf": [{"type": "object"}, {"type": "null"}]},
                    "suggested_order": {
                        "anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]
                    },
                    "fixed_yaml": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "source_yaml": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                },
            },
            "AddonId": {
                "type": "string",
                "enum": [
                    "engine",
                    "documents",
                    "merge",
                    "heretic",
                    "vllm-export",
                    "vllm",
                    "unsloth",
                    "rl",
                    "science",
                    "harbor",
                    "safeagents",
                    "optimize",
                    "harness",
                    "track",
                ],
            },
        }
    )
    schema["servers"] = [
        {"url": f"http://127.0.0.1:{port}", "description": "Local Actuator server"}
    ]
    schema["security"] = [{"bearerAuth": []}, {"cookieAuth": []}]
    app.openapi_schema = schema
    return schema


def _detect_provider_clis() -> dict[str, Any]:
    clis: list[dict[str, Any]] = []
    try:
        from actuator.eval.providers import detect_local_clis

        raw_clis = detect_local_clis()
    except Exception as exc:
        logger.debug("detect_local_clis unavailable: %s", exc)
        raw_clis = []

    items = (
        [{"id": k, **(v if isinstance(v, dict) else {"value": v})} for k, v in raw_clis.items()]
        if isinstance(raw_clis, dict)
        else list(raw_clis or ())
    )
    unisolated_ok = os.environ.get("ACTUATOR_ALLOW_UNISOLATED_CLI", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    for item in items:
        if isinstance(item, dict):
            row = dict(item)
        elif hasattr(item, "as_dict"):
            row = dict(item.as_dict())
        elif hasattr(item, "__dict__"):
            row = {k: v for k, v in vars(item).items() if not k.startswith("_")}
        else:
            continue
        cli_id = str(row.get("id") or row.get("name") or row.get("cli") or "").strip().lower()
        if not cli_id:
            continue
        name = str(
            row.get("display_name") or row.get("title") or row.get("name") or cli_id.capitalize()
        )
        command = (
            row.get("command") or row.get("path") or row.get("binary") or row.get("executable")
        )
        installed = (
            bool(row["installed"])
            if "installed" in row
            else bool(row.get("available", bool(command)))
        )
        isolated = bool(row.get("isolated", False))
        note = (
            None
            if isolated
            else (
                (
                    "Unisolated CLI allowed via ACTUATOR_ALLOW_UNISOLATED_CLI=1 (lacks "
                    "enforceable zero-tool isolation)."
                )
                if unisolated_ok
                else (
                    "Not isolated for untrusted model outputs; set "
                    "ACTUATOR_ALLOW_UNISOLATED_CLI=1 to opt in explicitly."
                )
            )
        )
        spec_prefix = str(row.get("spec_prefix") or row.get("spec") or f"cli:{cli_id}")
        clis.append(
            {
                "id": cli_id,
                "name": name,
                "command": str(command) if command else None,
                "path": str(command) if command else None,
                "installed": installed,
                "available": installed,
                "isolated": isolated,
                "usable": bool(installed and (isolated or unisolated_ok)),
                "isolation_note": note,
                "spec_prefix": spec_prefix,
                "spec": spec_prefix,
                "version": str(row["version"]) if row.get("version") else None,
            }
        )

    api_providers = [
        {
            "id": pid,
            "name": pname,
            "env_var": env_var,
            "configured": bool(os.environ.get(env_var)),
            "spec_prefix": prefix,
            "spec": spec,
        }
        for pid, pname, env_var, prefix, spec in (
            ("openai", "OpenAI", "OPENAI_API_KEY", "openai/", "openai/gpt-4o-mini"),
            (
                "anthropic",
                "Anthropic",
                "ANTHROPIC_API_KEY",
                "anthropic/",
                "anthropic/claude-sonnet-4-5",
            ),
            (
                "openrouter",
                "OpenRouter",
                "OPENROUTER_API_KEY",
                "openrouter/",
                "openrouter/openai/gpt-4o-mini",
            ),
            (
                "openai_compatible",
                "OpenAI-Compatible Endpoint",
                "OPENAI_BASE_URL",
                "openai/",
                "openai/gpt-4o-mini",
            ),
        )
    ]
    local_models = [
        {
            "id": "qwen3guard-0.6b",
            "name": "Qwen3Guard 0.6B (Local)",
            "spec": "local:Qwen/Qwen3Guard-Gen-0.6B",
            "backend": "local",
        },
        {
            "id": "qwen3guard-4b",
            "name": "Qwen3Guard 4B (Local)",
            "spec": "local:Qwen/Qwen3Guard-Gen-4B",
            "backend": "local",
        },
        {
            "id": "gpt-oss-safeguard-20b",
            "name": "GPT-OSS Safeguard 20B (Local)",
            "spec": "local:openai/gpt-oss-safeguard-20b",
            "backend": "local",
        },
        {
            "id": "ollama",
            "name": "Ollama (Local Server)",
            "spec": "ollama/qwen3:8b",
            "spec_prefix": "ollama/",
            "backend": "ollama",
        },
        {
            "id": "vllm",
            "name": "vLLM (Local Server)",
            "spec": "vllm/Qwen/Qwen3-8B",
            "spec_prefix": "vllm/",
            "backend": "vllm",
        },
    ]
    return {"clis": clis, "api_providers": api_providers, "local_models": local_models}


def register_system_routes(app: Any, ctx: ServerContext) -> None:
    """Register version, doctor, settings, MCP config, providers, add-ons, and static UI routes."""
    from fastapi.responses import Response, StreamingResponse

    def _setting_flags() -> dict[str, str]:
        return {"allow_mcp": "--mcp"} if app.state.enable_mcp else {}

    def _doctor_report(refresh: bool) -> dict[str, Any]:
        from actuator.cli import _main as cli_main

        report = ctx.doctor_cache.get(ctx.store.root, refresh=refresh)
        said = cli_main._doctor_plain(report)

        def entry(why: str | None, plain: str | None) -> dict[str, Any]:
            return {"reason": why, **({"plain": plain} if plain else {})}

        report["engines"] = {
            n: entry(w, said["engines"].get(n)) for n, w in report["engines"].items()
        }
        report["tools"] = {
            **report["tools"],
            "gguf": entry(report["tools"].get("gguf"), said["tools"].get("gguf")),
        }
        return report

    def _doctor_listed() -> dict[str, Any]:
        from actuator.recipes import hardware, memory

        learned = ctx.listed.get(listed_key(hardware.detect()))
        if learned is None:
            return {"models": None, "default_model": None}
        return {
            "models": [
                {**row, "downloaded": memory.downloaded(hardware._spec(row))}
                for row in learned["models"]
            ],
            "default_model": learned["default_model"],
        }

    @app.get("/v0/version", tags=["System"], response_model=None)
    def get_version():
        from actuator import version

        return finite_response(
            {
                "actuator": version(),
                "api": "v0",
                "documents": list(DOCUMENTS),
                "streaming": True,
                "features": [
                    "sse",
                    "multipart-uploads",
                    "adapter-toggle-compare",
                    "addons-installer",
                    "projects",
                ],
            }
        )

    @app.get("/v0/doctor", tags=["System"], response_model=None)
    async def get_doctor(refresh: bool = False):
        try:
            report, learned, listed_addons = await asyncio.gather(
                run_daemon(_doctor_report, refresh, stopping=ctx.stopping),
                run_daemon(_doctor_listed, stopping=ctx.stopping),
                run_daemon(lambda: ctx.addons.list_addons(sized=False), stopping=ctx.stopping),
            )
        except Stopping:
            return finite_response(
                error_payload("refused", "the server is stopping"), status_code=503
            )
        report.update(learned)
        report["addons"] = listed_addons
        report["quarantined_jobs"] = list(ctx.store.quarantined)
        return finite_response(report)

    @app.get("/v0/settings", tags=["System"], response_model=None)
    async def get_settings():
        from actuator.server import settings

        return finite_response(
            await asyncio.to_thread(settings.state, ctx.store.root, flags=_setting_flags())
        )

    async def _save_settings(request: Request) -> Response:
        from actuator.server import settings

        body = await json_object(request)
        updated = await asyncio.to_thread(
            lambda: settings.save(body, ctx.store.root, flags=_setting_flags())
        )
        if "allow_abliteration" in body:
            ctx.store.events.publish("addons.changed", {})
        return finite_response(updated)

    @app.post("/v0/settings", tags=["System"], response_model=None)
    async def post_settings(request: Request):
        return await _save_settings(request)

    @app.patch("/v0/settings", tags=["System"], response_model=None)
    async def patch_settings(request: Request):
        return await _save_settings(request)

    @app.get("/v0/mcp/config", tags=["System"], response_model=None)
    async def get_mcp_config():
        from actuator.server import settings

        shown = await asyncio.to_thread(settings.state, ctx.store.root, flags=_setting_flags())
        return finite_response(
            {
                "enabled": bool(shown["allow_mcp"]["value"]),
                "set_by": shown["allow_mcp"]["set_by"],
                "setup": mcp_client_setup(),
            }
        )

    @app.get("/v0/providers/clis", tags=["System"], response_model=None)
    async def get_providers_clis():
        return finite_response(await asyncio.to_thread(_detect_provider_clis))

    @app.get("/v0/addons", tags=["Add-ons"], response_model=None)
    async def get_addons():
        return finite_response({"addons": await asyncio.to_thread(ctx.addons.list_addons)})

    @app.post("/v0/addons/{name}/install", tags=["Add-ons"], response_model=None)
    async def post_addon_install(name: str):
        return finite_response(await asyncio.to_thread(ctx.addons.start_install, name))

    @app.get("/v0/addons/{name}/stream", tags=["Add-ons"], response_model=None)
    async def stream_addon_install(name: str):
        if name not in ADDONS_BY_NAME:
            raise ActuatorRefusal(
                f"Unknown add-on {name!r}; available add-ons are {sorted(ADDONS_BY_NAME)}"
            )

        async def _gen() -> AsyncIterator[bytes]:
            async for item in ctx.addons.stream_install(name, stopping=ctx.stopping):
                yield sse_frame(item["event"], item["data"])

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/", include_in_schema=False, response_model=None)
    def serve_index():
        data, mime = _static_file("index.html")
        return Response(content=data, media_type=mime, headers={"Cache-Control": "no-cache"})

    @app.get("/assets/{path:path}", include_in_schema=False, response_model=None)
    def serve_assets(path: str):
        data, mime = _static_file(f"assets/{path}")
        return Response(
            content=data,
            media_type=mime,
            headers={"Cache-Control": "public, max-age=31536000, immutable"},
        )
