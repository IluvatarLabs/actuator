# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Shared Studio route plumbing: context, event streams, shutdown waits, and JSON helpers."""

from __future__ import annotations

import asyncio
import importlib
import json
import math
import re
import threading
import time
import traceback
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Hashable, Mapping
from contextlib import aclosing, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Self
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from actuator.errors import ActuatorRefusal, install_command
from actuator.server.summary import summarize

try:
    import uvicorn as _uvicorn
    from fastapi import (
        APIRouter as _APIRouter,
        Depends as _Depends,
        FastAPI as _FastAPI,
        Request as _Request,
    )
    from fastapi.responses import (
        JSONResponse as _JSONResponse,
        RedirectResponse as _RedirectResponse,
        Response as _Response,
        StreamingResponse as _StreamingResponse,
    )
except ModuleNotFoundError as exc:
    raise ActuatorRefusal(
        f"The Actuator server requires {exc.name}. Install the app extras: "
        f"{install_command('app')} (fastapi, uvicorn, python-multipart)."
    ) from None

uvicorn = _uvicorn
APIRouter = _APIRouter
Depends = _Depends
FastAPI = _FastAPI
Request = _Request
JSONResponse = _JSONResponse
RedirectResponse = _RedirectResponse
Response = _Response
StreamingResponse = _StreamingResponse

MAX_YAML_BYTES = 256 * 1024
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_RESERVED = re.compile(r"(?i)con|prn|aux|nul|com[0-9]|lpt[0-9]")


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


class NotFound(Exception):
    pass


class TooLarge(Exception):
    pass


class Stopping(Exception):
    pass


class EventBus:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._kept: deque[tuple[int, dict[str, Any]]] = deque(maxlen=256)
        self._last = 0

    def publish(self, event_type: str, payload: dict[str, Any]) -> None:
        with self._lock:
            self._last += 1
            self._kept.append((self._last, {"type": event_type, "at": now(), **payload}))

    def since(self, seen: int | None) -> tuple[int, list[dict[str, Any]]]:
        with self._lock:
            return (
                (self._last, [])
                if seen is None
                else (self._last, [m for n, m in self._kept if n > seen])
            )


class ShutdownSignal:
    def __init__(self) -> None:
        self.flag = threading.Event()
        self.trigger = self.flag.set

    async def wait(self, work: Any = None, timeout: float | None = None) -> Any:
        task = asyncio.ensure_future(work if work is not None else asyncio.sleep(timeout or 0))
        ends = None if timeout is None or work is None else time.monotonic() + timeout
        try:
            while not self.flag.is_set():
                left = 0.25 if ends is None else min(0.25, ends - time.monotonic())
                if left <= 0:
                    raise TimeoutError
                done, _ = await asyncio.wait((task,), timeout=left)
                if done:
                    return task.result()
            raise Stopping
        finally:
            task.cancel()


def finite(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    return [finite(v) for v in value] if isinstance(value, (list, tuple)) else value


def to_json(value: Any) -> str:
    try:
        return json.dumps(value, allow_nan=False)
    except ValueError:
        return json.dumps(finite(value), allow_nan=False)


def host_in(url: str) -> str:
    try:
        parsed = urlsplit(url)
        plain = parsed.scheme in ("http", "https") and "@" not in parsed.netloc
        return parsed.hostname or "" if plain and parsed.port != 0 else ""
    except ValueError:
        return ""


class Answer(JSONResponse):
    def render(self, content: Any) -> bytes:
        return to_json(content).encode("utf-8")


class Routes(APIRouter):
    def __init__(self, tag: str) -> None:
        super().__init__(tags=[tag], default_response_class=Answer)

    def add_api_route(self, path: str, endpoint: Callable[..., Any], **options: Any) -> None:
        if options.get("status_code") == 204:
            options["response_class"] = Response
        super().add_api_route(path, endpoint, **{**options, "response_model": None})


def load_transformers() -> None:
    with suppress(ImportError):
        importlib.import_module("transformers")


class Learned:
    def __init__(
        self,
        learn: Callable[[Any], Any],
        changed: Callable[[], None],
        stop: threading.Event,
        *,
        retry_if: Callable[[Any], bool] | None = None,
        preload: bool = True,
    ) -> None:
        self._learn = learn
        self._changed = changed
        self._stop = stop
        self._retry_if = retry_if
        self._preload = preload
        self._lock = threading.Lock()
        self._known: dict[Hashable, tuple[float, Any]] = {}
        self._learning: set[Hashable] = set()

    def get(self, key: Hashable, *, wait: float = 2.0) -> Any:
        begun = time.monotonic()
        done: threading.Event | None = None
        with self._lock:
            at, value = self._known.get(key, (-math.inf, None))
            retry = value is None if self._retry_if is None else self._retry_if(value)
            if begun - at >= (60.0 if retry else 600.0) and key not in self._learning:
                self._learning.add(key)
                done = threading.Event()
                threading.Thread(target=self._find, args=(key, done), daemon=True).start()
        if value is not None or done is None:
            return value
        while not self._stop.is_set():
            left = begun + wait - time.monotonic()
            if left <= 0 or done.wait(min(0.05, left)):
                break
        with self._lock:
            return self._known.get(key, (0.0, None))[1]

    def forget(self) -> None:
        with self._lock:
            self._known.clear()

    def _find(self, key: Hashable, done: threading.Event) -> None:
        value = None
        try:
            if self._preload:
                load_transformers()
            value = self._learn(key)
        except Exception:
            traceback.print_exc()
        with self._lock:
            before = self._known.get(key)
            self._known[key] = (time.monotonic(), value)
            self._learning.discard(key)
        done.set()
        if before is None or before[1] != value:
            self._changed()


@dataclass
class Context:
    store: Any
    token: str
    cookie_name: str
    allow_remote: bool
    enable_mcp: bool
    upload_limit: int
    chat: Any
    chats: Any
    addons: Any
    tickets: Any
    stopping: ShutdownSignal
    listed: Learned
    model_meta: Learned
    open_file: Path | None = None
    info_file: Path | None = None
    public_hosts: tuple[str, ...] = ()
    keepalive_seconds: float = 15.0


async def _context(request: Request) -> Context:
    return request.app.state.ctx


async def _json_body(request: Request) -> dict[str, Any]:
    try:
        body = json.loads(await request.body() or b"{}")
    except ValueError as exc:
        raise ActuatorRefusal(f"the request body is not JSON: {exc}") from None
    if not isinstance(body, dict):
        raise ActuatorRefusal("the request body must be one JSON object")
    return body


def what_is_wrong(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(p) for p in err['loc'] if '[' not in str(p)) or '<root>'}: {err['msg']}"
        for err in exc.errors()
    )


class Asked(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, coerce_numbers_to_str=True)

    @model_validator(mode="before")
    @classmethod
    def _sent(cls, body: Any) -> Any:
        return {k: v for k, v in body.items() if v is not None} if isinstance(body, dict) else body

    @classmethod
    def of(cls, body: Mapping[str, Any]) -> Self:
        try:
            return cls.model_validate(body)
        except ValidationError as exc:
            raise ActuatorRefusal(f"{what_is_wrong(exc)}.") from None


def file_name(raw: Any, what: str, code: str) -> str:
    name = raw.strip() if isinstance(raw, str) else ""
    if not _NAME.fullmatch(name) or _RESERVED.fullmatch(name):
        raise ActuatorRefusal(
            f"Invalid {what} {raw!r}; use 1-64 letters, digits, - or _, and no name the system "
            "reserves.",
            code=code,
        )
    return name


def yaml_mapping(text: Any, what: str) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise ActuatorRefusal(f"{what} must be a non-empty YAML string.")
    if len(text.encode("utf-8")) > MAX_YAML_BYTES:
        raise ActuatorRefusal(
            f"{what} exceeds the {MAX_YAML_BYTES // 1024} KiB size limit.", code="payload_too_large"
        )
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ActuatorRefusal(f"Invalid YAML syntax in {what}: {exc}") from None
    if not isinstance(doc, dict):
        raise ActuatorRefusal(f"{what} must be a YAML mapping at the top level.")
    return doc


Ctx = Annotated[Context, Depends(_context)]
Body = Annotated[dict[str, Any], Depends(_json_body)]


def found(value: Any, otherwise: str) -> Any:
    if value is None:
        raise NotFound(otherwise)
    return value


def _named_job(job_id: str, ctx: Ctx) -> dict[str, Any]:
    return found(ctx.store.get(job_id), f"no job {job_id}")


Job = Annotated[dict[str, Any], Depends(_named_job)]


def shown_job(store: Any, job: dict[str, Any]) -> dict[str, Any]:
    return summarize(job, store.refusal_path(job["id"]))


def shown_projects(store: Any) -> list[dict[str, Any]]:
    shown = {j["id"]: shown_job(store, j) for j in store.jobs()}
    return [{**p, "jobs": [shown[i] for i in p["job_ids"] if i in shown]} for p in store.projects()]


Events = AsyncGenerator[tuple[str, Any], None]


def event_stream(events: Events) -> Response:
    async def frames() -> AsyncIterator[bytes]:
        async with aclosing(events):
            with suppress(Stopping):
                async for name, data in events:
                    line = (
                        ": keepalive" if data is None else f"event: {name}\ndata: {to_json(data)}"
                    )
                    yield f"{line}\n\n".encode()

    return StreamingResponse(
        frames(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def in_thread(
    ctx: Context,
    work: Callable[..., Any],
    *args: Any,
    timeout: float | None = None,
    late: Callable[[], None] | None = None,
) -> Any:
    loop = asyncio.get_running_loop()
    answer: asyncio.Future[Any] = loop.create_future()

    def give(value: Any, error: BaseException | None) -> None:
        if not answer.done():
            answer.set_exception(error) if error is not None else answer.set_result(value)
        elif error is None and late is not None:
            late()

    def run() -> None:
        value = None
        error: BaseException | None = None
        try:
            value = work(*args)
        except BaseException as exc:
            error = exc
        with suppress(RuntimeError):
            loop.call_soon_threadsafe(give, value, error)

    threading.Thread(target=run, daemon=True, name="actuator-request").start()
    return await ctx.stopping.wait(answer, timeout=timeout)
