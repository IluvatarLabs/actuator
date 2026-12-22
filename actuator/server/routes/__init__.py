# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Shared request/response utilities and context for modular Actuator Studio API routes."""

from __future__ import annotations

import asyncio
import json
import math
import threading
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.net.ssrf import is_loopback_host
from actuator.server import download
from actuator.server.addons import AddonManager
from actuator.server.chat import ChatSessionManager, ChatThreadStore
from actuator.server.jobs import JobStore, ShutdownSignal
from actuator.server.learned import Learned
from actuator.server.summary import summarize

DOCUMENTS: tuple[str, ...] = (
    "actuator.receipt/v1",
    "actuator.quantized/v1",
    "actuator.diff/v1",
    "actuator.pipeline/v1",
    "actuator.search/v1",
    "actuator.brief/v1",
    "actuator.refusal/v1",
)

CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "font-src 'self' data:; "
    "connect-src 'self' http: https:"
)

TAURI_ORIGINS: frozenset[str] = frozenset(
    {"tauri://localhost", "http://tauri.localhost", "https://tauri.localhost"}
)

MAX_VALIDATE_SOURCE_YAML_BYTES = 131_072
PROGRESS_SECONDS = 1.0


class _NotFound(Exception):
    pass


class _PayloadTooLarge(Exception):
    pass


@dataclass
class ServerContext:
    """Shared runtime services passed to every route registration module."""

    app: Any
    store: JobStore
    token: str
    port: int
    cookie_name: str
    allow_remote: bool
    enable_mcp: bool
    upload_limit: int
    chat: ChatSessionManager
    thread_store: ChatThreadStore
    addons: AddonManager
    tickets: download.Tickets
    doctor_cache: Any
    stopping: ShutdownSignal
    listed: Learned
    model_meta: Learned


def is_loopback(host: str | None) -> bool:
    """Return True iff ``host`` is localhost or a loopback IP (via canonical ``actuator.net.ssrf``)."""
    return bool(host) and is_loopback_host(host)


def unauthorized(open_file: Path | None, info_file: Path | None, *, browser: bool) -> str:
    """Actionable message when a request omits the server token."""
    if not browser:
        held = "" if info_file is None else f": the `token` in {info_file}, which only you can read"
        return (
            "This needs the key the server made when it started, sent as `Authorization: "
            f"Bearer <key>`{held}."
        )
    where = f", or open the file {open_file}," if open_file is not None else ""
    return (
        f"This page needs the key the server made when it started. Paste the address the server "
        f"printed then (it ends in ?token= and the key) into a browser on this computer{where} "
        "or stop the server and start it again with `actuator ui`."
    )


def finite(value: Any) -> Any:
    """Replace non-finite floats (NaN/Inf) with ``None`` so JSON stays RFC 8259 compliant."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    return value


def json_bytes(value: Any) -> bytes:
    return json.dumps(finite(value), allow_nan=False).encode("utf-8")


def error_payload(
    code: str, reason: str, *, refusal: dict[str, Any] | None = None
) -> dict[str, Any]:
    payload: dict[str, Any] = {"error": {"code": code, "reason": reason}}
    if refusal is not None:
        payload["refusal"] = refusal
    return payload


def finite_response(payload: Any, status_code: int = 200) -> Any:
    from fastapi.responses import Response

    return Response(
        content=json_bytes(payload), status_code=status_code, media_type="application/json"
    )


def sse_frame(event: str, data: Any) -> bytes:
    encoded = json.dumps(finite(data), allow_nan=False)
    return f"event: {event}\ndata: {encoded}\n\n".encode()


async def json_object(request: Any) -> dict[str, Any]:
    raw = await request.body()
    if not raw:
        return {}
    try:
        body = json.loads(raw)
    except ValueError as exc:
        raise ActuatorRefusal(f"the request body is not JSON: {exc}") from None
    if not isinstance(body, dict):
        raise ActuatorRefusal(
            "the request body is JSON but not an object; send this route's keys in one JSON object"
        )
    return body


def require_job(store: JobStore, job_id: str) -> dict[str, Any]:
    summary = store.get(job_id)
    if summary is None:
        raise _NotFound(f"no job {job_id}")
    return summary


def shown_job(
    store: JobStore, job: dict[str, Any] | None, job_id: str | None = None
) -> dict[str, Any]:
    if job is None:
        raise _NotFound(f"no job {job_id}")
    return summarize(job, store.refusal_path(job["id"]))


def projects_payload(store: JobStore) -> list[dict[str, Any]]:
    shown = {job["id"]: shown_job(store, job) for job in store.jobs()}
    listed = store.projects()
    for project in listed:
        project["jobs"] = [shown[i] for i in project["job_ids"] if i in shown]
    return listed


def shown_message(store: JobStore, message: Mapping[str, Any]) -> dict[str, Any]:
    job = message.get("job")
    return {**message, "job": shown_job(store, job)} if isinstance(job, dict) else dict(message)


def host_for_machine(machine: Any) -> tuple[str, str]:
    import platform

    if machine.kind == "mps":
        return "darwin", "arm64"
    sys_os = platform.system().lower()
    sys_arch = platform.machine().lower()
    if machine.kind == "cuda":
        return ("windows" if sys_os == "windows" else "linux"), "x86_64"
    if sys_os == "darwin" and sys_arch == "arm64":
        return "linux", "x86_64"
    return sys_os, sys_arch


async def run_daemon(
    fn: Any,
    *args: Any,
    stopping: ShutdownSignal,
    timeout: float | None = None,
    on_late: Any = None,
) -> Any:
    """Execute ``fn(*args)`` on a daemon thread, waking immediately on ``stopping`` or ``timeout``."""
    loop = asyncio.get_running_loop()
    fut: asyncio.Future[Any] = loop.create_future()

    def _target() -> None:
        try:
            value = fn(*args)
        except BaseException as exc:
            if not loop.is_closed():
                with suppress(RuntimeError):
                    loop.call_soon_threadsafe(
                        lambda e=exc: None if fut.done() else fut.set_exception(e)
                    )
        else:
            timed_out = fut.done()
            if not loop.is_closed() and not timed_out:
                with suppress(RuntimeError):
                    loop.call_soon_threadsafe(
                        lambda v=value: None if fut.done() else fut.set_result(v)
                    )
            elif timed_out and callable(on_late):
                with suppress(Exception):
                    on_late()

    threading.Thread(target=_target, daemon=True, name="actuator-request").start()
    return await stopping.wait(fut, timeout=timeout)
