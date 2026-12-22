# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Persistent chat threads and warm adapter-toggled / Compare Chat streaming routes."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Iterable
from contextlib import suppress
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.server.chat import (
    coded,
    context_length,
    inspect_chat_artifact,
    inspect_external_backend,
    is_external_chat_backend,
    validate_chat_steering,
    validate_thread_id,
)
from actuator.server.jobs import Stopping
from actuator.server.routes import ServerContext, _NotFound, finite_response, json_object, sse_frame

try:
    from fastapi import Request
    from fastapi.responses import Response
except ModuleNotFoundError:
    Request = Any
    Response = Any


def _iter_to_sse(
    ctx: ServerContext,
    iterator: Iterable[dict[str, Any]],
    *,
    cancel_event: threading.Event,
    request: Any = None,
) -> AsyncIterator[bytes]:
    async def _async_gen() -> AsyncIterator[bytes]:
        loop = asyncio.get_running_loop()
        max_buf = 256
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=max_buf)
        cond = threading.Condition()
        in_flight = 0
        cap = max_buf - 2

        def _enqueue(entry: tuple[str, Any]) -> bool:
            if loop.is_closed():
                return False

            def _put() -> None:
                if queue.full():
                    with suppress(asyncio.QueueEmpty):
                        queue.get_nowait()
                with suppress(asyncio.QueueFull):
                    queue.put_nowait(entry)

            try:
                loop.call_soon_threadsafe(_put)
                return True
            except RuntimeError:
                return False

        def _produce() -> None:
            nonlocal in_flight
            try:
                for item in iterator:
                    with cond:
                        while (
                            in_flight >= cap and not cancel_event.is_set() and not loop.is_closed()
                        ):
                            cond.wait(timeout=0.1)
                        if cancel_event.is_set() or loop.is_closed():
                            break
                        in_flight += 1
                    if not _enqueue(("item", item)):
                        break
            except Exception as exc:
                if not cancel_event.is_set():
                    _enqueue(("error", {"event": "error", "data": coded(exc)}))
            finally:
                close_fn = getattr(iterator, "close", None)
                if callable(close_fn):
                    with suppress(Exception):
                        close_fn()
                _enqueue(("end", None))

        threading.Thread(target=_produce, daemon=True).start()
        try:
            while True:
                if request is not None and await request.is_disconnected():
                    break
                try:
                    kind, payload = await ctx.stopping.wait(queue.get(), timeout=0.1)
                except Stopping:
                    break
                except TimeoutError:
                    continue
                if kind == "item":
                    with cond:
                        in_flight = max(0, in_flight - 1)
                        cond.notify()
                if kind == "end":
                    break
                yield sse_frame(payload["event"], payload["data"])
        finally:
            cancel_event.set()
            with cond:
                cond.notify_all()

    return _async_gen()


def register_chat_routes(app: Any, ctx: ServerContext) -> None:
    """Register /v0/chats* and /v0/chat* routes."""
    from fastapi.responses import Response, StreamingResponse

    def _resolve_artifact(
        artifact: str | None, job_id: str | None, backend: str | None = None
    ) -> str:
        if backend and str(backend).strip():
            return str(backend).strip()
        if artifact:
            return artifact
        if job_id:
            return str(ctx.store.run_model(job_id)[0])
        raise ActuatorRefusal("give backend, artifact (model directory), or job_id to chat with")

    def _parse_body(body: dict[str, Any]) -> dict[str, Any]:
        artifact = _resolve_artifact(body.get("artifact"), body.get("job_id"), body.get("backend"))
        messages = body.get("messages")
        if not messages:
            raise ActuatorRefusal(
                "give messages, the conversation so far, oldest first, ending with the user's turn"
            )
        for flag_key in ("compare", "thinking", "allow_unisolated_cli", "mask_pii"):
            if body.get(flag_key) not in (None, True, False):
                raise ActuatorRefusal(f"{flag_key} is true or false, not {body[flag_key]!r}")
        return {
            "artifact": artifact,
            "messages": messages,
            "compare": bool(body.get("compare")),
            "only": body.get("only"),
            "original_messages": body.get("original_messages"),
            "compare_model": body.get("compare_model"),
            "temperature": body.get("temperature"),
            "max_tokens": body.get("max_tokens"),
            "thinking": None if body.get("thinking") is None else bool(body["thinking"]),
            "steering": validate_chat_steering(body.get("steering"), allowed_root=ctx.store.root),
            "allow_unisolated_cli": bool(body.get("allow_unisolated_cli")),
            "mask_pii": bool(body.get("mask_pii")),
        }

    @app.get("/v0/chats", tags=["Chat"], response_model=None)
    async def get_chat_threads():
        return finite_response({"threads": await asyncio.to_thread(ctx.thread_store.list_threads)})

    @app.post("/v0/chats", tags=["Chat"], response_model=None)
    async def post_chat_thread(request: Request):
        body = await json_object(request)
        record, created = await asyncio.to_thread(ctx.thread_store.save_thread, body)
        return finite_response(record, status_code=201 if created else 200)

    @app.get("/v0/chats/{thread_id:path}", tags=["Chat"], response_model=None)
    async def get_chat_thread(thread_id: str):
        vid = validate_thread_id(thread_id)
        record = await asyncio.to_thread(ctx.thread_store.get_thread, vid)
        if record is None:
            raise _NotFound(f"no chat thread {vid}")
        return finite_response(record)

    @app.delete(
        "/v0/chats/{thread_id:path}", tags=["Chat"], status_code=204, response_class=Response
    )
    async def delete_chat_thread(thread_id: str) -> None:
        vid = validate_thread_id(thread_id)
        if not await asyncio.to_thread(ctx.thread_store.delete_thread, vid):
            raise _NotFound(f"no chat thread {vid}")

    @app.get("/v0/chat", tags=["Chat"], response_model=None)
    async def get_chat_info(
        artifact: str | None = None,
        job_id: str | None = None,
        backend: str | None = None,
        allow_unisolated_cli: bool = False,
    ):
        def _target() -> str:
            res = _resolve_artifact(artifact, job_id, backend)
            if not is_external_chat_backend(res):
                ctx.chat.refuse_without_engine()
            return res

        resolved = await asyncio.to_thread(_target)
        if is_external_chat_backend(resolved):
            info = await asyncio.to_thread(
                inspect_external_backend, resolved, allow_unisolated_cli=allow_unisolated_cli
            )
            info.update(warm=False, context_length=None)
            return finite_response(info)
        info = await asyncio.to_thread(inspect_chat_artifact, resolved)
        is_warm = ctx.chat.warm_artifact == info["artifact"]
        info.update(
            warm=is_warm,
            backend="transformers",
            external=False,
            device=ctx.chat.warm_device if is_warm else None,
            dtype=ctx.chat.warm_dtype if is_warm else None,
            context_length=await asyncio.to_thread(context_length, info["artifact"]),
        )
        return finite_response(info)

    @app.post("/v0/chat/unload", tags=["Chat"], response_model=None)
    async def post_chat_unload():
        return finite_response({"unloaded": await asyncio.to_thread(ctx.chat.unload)})

    @app.post("/v0/chat/stream", tags=["Chat"], response_model=None)
    async def post_chat_stream(request: Request):
        body = await asyncio.to_thread(_parse_body, await json_object(request))
        await asyncio.to_thread(
            ctx.chat._validate_request,
            body["artifact"],
            body["messages"],
            temperature=body["temperature"],
            max_tokens=body["max_tokens"],
            thinking=body["thinking"],
            steering=body["steering"],
            allow_unisolated_cli=body["allow_unisolated_cli"],
        )
        cancel = threading.Event()
        stream = ctx.chat.stream_reply(
            body["artifact"],
            body["messages"],
            temperature=body["temperature"],
            max_tokens=body["max_tokens"],
            thinking=body["thinking"],
            steering=body["steering"],
            allow_unisolated_cli=body["allow_unisolated_cli"],
            mask_pii=body["mask_pii"],
            cancel_event=cancel,
        )
        return StreamingResponse(
            _iter_to_sse(ctx, stream, cancel_event=cancel, request=request),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/v0/chat/compare/stream", tags=["Chat"], response_model=None)
    async def post_chat_compare_stream(request: Request):
        body = await asyncio.to_thread(_parse_body, await json_object(request))
        await asyncio.to_thread(
            ctx.chat._validate_request,
            body["artifact"],
            body["messages"],
            compare=True,
            original_messages=body["original_messages"],
            temperature=body["temperature"],
            max_tokens=body["max_tokens"],
            thinking=body["thinking"],
            steering=body["steering"],
        )
        if body["only"] not in (None, "base"):
            raise ActuatorRefusal(f'only is "base" (ask the original alone), not {body["only"]!r}')
        cancel = threading.Event()
        stream = ctx.chat.stream_compare(
            body["artifact"],
            body["messages"],
            original_messages=body["original_messages"],
            compare_model=body["compare_model"],
            temperature=body["temperature"],
            max_tokens=body["max_tokens"],
            thinking=body["thinking"],
            only=body["only"],
            steering=body["steering"],
            cancel_event=cancel,
        )
        return StreamingResponse(
            _iter_to_sse(ctx, stream, cancel_event=cancel, request=request),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
