# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""``POST /mcp``: AI coding assistants here use Actuator over the Model Context Protocol."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit

from actuator.net.auth import verify_bearer_token
from actuator.net.ssrf import is_loopback_host
from actuator.recipes.registry import STAGE_LABELS, STAGE_ORDER
from actuator.server import settings
from actuator.server.mcp_stdio import MCP_DISABLED_REASON, SCHEMA, hello, reply, said, tools
from actuator.server.web import (
    Answer,
    Context,
    Ctx,
    Request,
    Response,
    Routes,
    finite,
    host_in,
    to_json,
)

_MAX_ANSWER_BYTES = 2 * 1024 * 1024
_HEADERS = {
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-store",
}
_OPEN = [
    (method, re.compile(re.sub(r"\{\w+\}", r"[\\w-]+", path)))
    for method, path, _ in SCHEMA["routes"]
]
mcp = Routes("MCP")
ROUTES = (mcp,)


def mcp_allowed_route(method: str, path: str) -> bool:
    return any(method == allowed and shape.fullmatch(path) for allowed, shape in _OPEN)


def _sent(content: Any, status: int = 200) -> Response:
    if content is None:
        return Response(status_code=202, headers=_HEADERS)
    return Answer(content, status_code=status, headers=_HEADERS)


def _turned_away(request: Request, ctx: Context) -> Response | None:
    """The answer to anyone but a program on this computer that holds the server's key."""

    def refused(status: int, code: str, reason: str) -> Response:
        return _sent({"error": {"code": code, "reason": reason}}, status)

    if not (ctx.enable_mcp or settings.mcp_allowed()):
        return refused(404, "mcp_disabled", MCP_DISABLED_REASON)
    client = request.client.host if request.client else None
    host = request.headers.get("host", "").strip()
    origin = request.headers.get("origin")
    if not ctx.allow_remote and not is_loopback_host(client or ""):
        return refused(403, "forbidden", f"Non-loopback client {client!r} refused.")
    if not ctx.allow_remote and not is_loopback_host(host_in(f"http://{host}")):
        return refused(403, "forbidden", f"Host {host!r} refused for /mcp.")
    if origin is not None:
        page = host_in(origin)
        if not page or not (ctx.allow_remote or is_loopback_host(page)):
            return refused(403, "forbidden", f"Origin {origin!r} refused for /mcp.")
    if not verify_bearer_token(request.headers, ctx.token):
        answer = refused(401, "unauthorized", "Valid Bearer token required.")
        answer.headers["WWW-Authenticate"] = "Bearer"
        return answer
    return None


def _skill(topic: str) -> str:
    """The reference an assistant reads first: the CLI, recipes, these routes, and the catalog."""
    from actuator.cli.agent_docs import agent_docs_data, render_agent_docs
    from actuator.recipes.catalog import list_catalog

    endpoints = [dict(zip(("method", "path", "summary"), r, strict=True)) for r in SCHEMA["routes"]]
    held = {
        "reference": agent_docs_data(),
        "endpoints": endpoints,
        "recipes": [
            {
                "id": entry.get("id"),
                "category": entry.get("category"),
                "summary": entry.get("summary") or entry.get("description"),
            }
            for entry in list_catalog()
        ],
        "compat": {
            "states": ["compatible", "ordered", "degraded", "incompatible"],
            "stage_order": list(STAGE_ORDER),
            "stage_labels": dict(STAGE_LABELS),
        },
    }
    asked = {"cli": "reference", "api": "endpoints"}.get(topic, topic)
    if topic != "all":
        held = {asked: held[asked]}
    listed = json.dumps(finite(held), indent=2)
    if topic not in ("all", "cli"):
        return listed
    title = "Structured Reference (JSON)" if topic == "cli" else "Structured Overview (JSON)"
    return f"{render_agent_docs().rstrip()}\n\n## {title}\n\n```json\n{listed}\n```\n"


async def _ask(
    request: Request, ctx: Context, method: str, path: str, query: str, body: bytes
) -> tuple[int, str]:
    """This server's own answer to a request, without leaving the process."""
    status = 500
    chunks: list[bytes] = []
    sending = iter([{"type": "http.request", "body": body, "more_body": False}])

    async def receive() -> dict[str, Any]:
        return next(sending, {"type": "http.disconnect"})

    async def send(message: Mapping[str, Any]) -> None:
        nonlocal status
        status = message.get("status", status)
        chunks.append(message.get("body") or b"")

    kept = ("type", "asgi", "http_version", "scheme", "server", "client")
    scope = {
        **{key: request.scope[key] for key in kept if key in request.scope},
        "method": method,
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": query.encode(),
        "headers": [
            (b"host", b"127.0.0.1"),
            (b"authorization", f"Bearer {ctx.token}".encode()),
            (b"content-type", b"application/json"),
        ],
    }
    await request.app(scope, receive, send)
    return status, b"".join(chunks)[:_MAX_ANSWER_BYTES].decode("utf-8", "replace")


async def _call_api(request: Request, ctx: Context, asked: Mapping[str, Any]) -> dict[str, Any]:
    method = str(asked.get("method") or "GET").strip().upper()
    given = str(asked.get("path") or "").strip()
    try:
        url = urlsplit(given)
        params = dict(asked.get("params") or {})
    except (TypeError, ValueError) as exc:
        return said({"error": f"path or params cannot be read: {exc}"}, is_error=True)
    path = unquote(url.path)
    if url.scheme or url.netloc or not mcp_allowed_route(method, path):
        return said({"error": f"{method} {given} is not open to AI assistants."}, is_error=True)
    body = asked.get("body")
    if method == "GET" and body is not None:
        return said({"error": "body is not allowed on GET requests."}, is_error=True)
    query = parse_qsl(url.query, keep_blank_values=True)
    for name, value in params.items():
        values = value if isinstance(value, list) else [value]
        query += [
            (name, json.dumps(v) if isinstance(v, bool) else v) for v in values if v is not None
        ]
    sent = b"" if body is None else to_json(body).encode()
    status, answer = await _ask(request, ctx, method, path, urlencode(query), sent)
    try:
        shown = json.loads(answer) if answer else None
    except ValueError:
        shown = answer
    told = {"status": status, "method": method, "path": path, "body": shown}
    return said(finite(told), is_error=status >= 400)


async def _answer(request: Request, ctx: Context, message: Any) -> dict[str, Any] | None:
    """The reply to one JSON-RPC message; None for a notification, which gets none."""
    if not isinstance(message, dict):
        return reply(None, error=(-32600, "Invalid Request: expected a JSON object."))
    asked = message.get("id")
    method = message.get("method")
    if message.get("jsonrpc") != "2.0" or not isinstance(method, str) or not method.strip():
        return reply(asked, error=(-32600, "Invalid Request."))
    if "id" not in message:
        return None
    if method in ("ping", "notifications/initialized"):
        return reply(asked, {})
    if method == "initialize":
        return reply(asked, hello())
    if method == "tools/list":
        return reply(asked, {"tools": tools()})
    if method != "tools/call":
        return reply(asked, error=(-32601, f"Method not found: {method!r}"))
    params = message.get("params")
    if not isinstance(params, dict):
        return reply(asked, error=(-32602, "Invalid params."))
    given = params.get("arguments") or {}
    if not isinstance(given, dict):
        return reply(asked, error=(-32602, "Invalid params: arguments must be an object."))
    if params.get("name") == "call_actuator_api":
        return reply(asked, await _call_api(request, ctx, given))
    if params.get("name") != "actuator_skill":
        return reply(asked, error=(-32602, f"Unknown tool: {params.get('name')!r}"))
    topic = given.get("topic", "all")
    if topic not in SCHEMA["tools"][0]["inputSchema"]["properties"]["topic"]["enum"]:
        return reply(asked, said({"error": f"Unknown topic {topic!r}."}, is_error=True))
    return reply(asked, said(_skill(topic)))


@mcp.post("/mcp")
async def post_mcp(ctx: Ctx, request: Request) -> Response:
    refused = _turned_away(request, ctx)
    if refused is not None:
        return refused
    try:
        messages = json.loads(await request.body())
    except ValueError as exc:
        return _sent(reply(None, error=(-32700, f"Parse error: {exc}")), 400)
    if not isinstance(messages, list):
        return _sent(await _answer(request, ctx, messages))
    if not messages:
        return _sent(reply(None, error=(-32600, "Empty batch.")), 400)
    replies = [await _answer(request, ctx, message) for message in messages]
    return _sent([answer for answer in replies if answer is not None] or None)


@mcp.get("/mcp", include_in_schema=False)
@mcp.delete("/mcp", include_in_schema=False)
async def mcp_unsupported_method(ctx: Ctx, request: Request) -> Response:
    refused = _turned_away(request, ctx)
    if refused is not None:
        return refused
    said_so = {"error": {"code": "method_not_allowed", "reason": "Use POST /mcp."}}
    answer = _sent(said_so, 405)
    answer.headers["Allow"] = "POST"
    return answer
