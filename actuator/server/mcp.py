# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Embedded loopback Streamable-HTTP MCP server (``POST /mcp``) for Actuator Studio.

Lets an AI coding assistant on this computer (Claude Code, Codex) use Actuator through two MCP
tools over the existing FastAPI ``/v0/*`` Job API, without external MCP runtime dependencies (pure
FastAPI + stdlib, zero ``torch``, zero ``fastmcp``):

- ``actuator_skill``: Actuator's concise agent reference with a structured JSON overview of the
  Job API routes an assistant may call, the catalog recipes, and the compatibility stages.
- ``call_actuator_api``: calls one of those routes in-process via ASGI (no outbound socket).
  Only the routes in :data:`MCP_API_ROUTES` are callable: reading, checking a setup, starting,
  stopping and cancelling runs, reading their results, re-scoring a run, and installing the
  Training Engine. Changing settings (Refusal Removal's lock among them), the Hugging Face sign-in
  and every delete stay with the person using Actuator, whatever path spelling is sent.

An assistant reaches ``/mcp`` through ``actuator mcp`` (``actuator.server.mcp_stdio``), the
conventional stdio bridge, which finds the running server from its own record each time, so the
assistant's configuration holds no key and no port and keeps working across restarts.

Security is fail-closed:
- Disabled unless ``is_enabled()`` returns ``True``.
- Loopback client IP, loopback ``Host``, and loopback ``Origin`` (when sent) are
  enforced unless ``allow_remote=True``. ``X-Forwarded-For`` is never trusted.
- Constant-time ``Authorization: Bearer <token>`` verification is required on
  every request (including loopback). Empty or unset server tokens fail closed.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import math
import os
import posixpath
import re
import shlex
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit

from actuator.errors import ActuatorRefusal
from actuator.recipes.compat import (
    STAGE_LABELS,
    STAGE_ORDER,
    check_mcp_network_policy,
)

try:
    from fastapi import Request, Response
except ModuleNotFoundError:  # pragma: no cover - optional [app] extra
    Request = Any  # type: ignore[assignment,misc]
    Response = Any  # type: ignore[assignment,misc]

__all__ = [
    "MCP_API_ROUTES",
    "MCP_PROTOCOL_VERSION",
    "MCP_TOOL_NAMES",
    "build_actuator_skill",
    "create_mcp_router",
    "initialize_result",
    "is_loopback_client",
    "mcp_allowed_route",
    "mcp_client_setup",
    "tool_definitions",
    "validate_mcp_api_path",
    "validate_mcp_bind",
]

# Official MCP Streamable-HTTP protocol revision identifier.
MCP_PROTOCOL_VERSION = "-".join(("2025", "03", "26"))
MCP_TOOL_NAMES: tuple[str, str] = ("actuator_skill", "call_actuator_api")

_MAX_INTERNAL_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MiB cap for in-process ASGI capture

MCP_SWITCH = "Settings > For Experts > Allow AI Coding Assistants on This Computer (MCP)"
"""Where the person allows assistants, as the app names it."""

MCP_DISABLED_REASON = (
    f"Actuator is running, but AI coding assistants are not allowed to use it. Turn on {MCP_SWITCH} "
    "in the Actuator app, or start the server with actuator serve --mcp."
)

MCP_API_ROUTES: tuple[tuple[str, str, str], ...] = (
    ("GET", "/v0/version", "Actuator's version"),
    ("GET", "/v0/doctor", "This computer: graphics cards, memory, installed parts, which models fit"),
    ("GET", "/v0/settings", "The person's settings, read only"),
    ("GET", "/v0/models", "The models Actuator lists for this computer, and the recommended one"),
    ("GET", "/v0/local-models", "Models already on this computer"),
    ("GET", "/v0/hub/models", "Search Hugging Face models (?search=)"),
    ("GET", "/v0/hub/datasets", "Search Hugging Face datasets (?search=)"),
    ("GET", "/v0/recipes", "Named recipes and the recipe catalog"),
    ("GET", "/v0/train/options", "Every training option, and the built-in environments"),
    ("GET", "/v0/jobs/options", "The options of another kind of job (?kind=)"),
    ("POST", "/v0/validate", "Check a YAML recipe without running it"),
    ("POST", "/v0/train/preview", "What a training request would run, and why it would be refused"),
    ("POST", "/v0/data/preview", "How training reads a file of examples"),
    ("POST", "/v0/env/check", "Check that an environment's checker cannot be gamed"),
    ("GET", "/v0/projects", "Projects and their runs"),
    ("GET", "/v0/jobs", "Every job and how it ended"),
    ("POST", "/v0/jobs", "Start a job (a training run, a judging, an export, ...)"),
    ("GET", "/v0/jobs/{job_id}", "One job"),
    ("GET", "/v0/jobs/{job_id}/log", "What a job printed"),
    ("GET", "/v0/jobs/{job_id}/metrics", "What a job measured while it trained"),
    ("GET", "/v0/jobs/{job_id}/documents", "A run's record (receipt) and verdict"),
    ("GET", "/v0/jobs/{job_id}/explain", "A run's verdict, checked against its files, in words"),
    ("GET", "/v0/jobs/{job_id}/export/options", "The ways a run's model can be exported"),
    ("POST", "/v0/jobs/{job_id}/stop", "Stop a run after its current step, keep its model, judge it"),
    ("POST", "/v0/jobs/{job_id}/cancel", "Cancel a job"),
    ("POST", "/v0/jobs/{job_id}/regrade", "Score a finished run's held-back answers with another checker"),
    ("GET", "/v0/uploads", "Files sent to this server"),
    ("GET", "/v0/cache", "Downloaded models and free disk space"),
    ("GET", "/v0/addons", "Add-ons and whether each is installed"),
    ("POST", "/v0/addons/engine/install", "Install the Training Engine"),
)
"""Every Job API route an AI assistant may call through ``call_actuator_api``: ``(method, path,
summary)``, ``{job_id}`` one path segment. Anything else is refused, whatever its spelling: changing
settings (Refusal Removal's lock among them, which only the person may unlock, with its
confirmation), the Hugging Face sign-in, deleting runs, files or downloaded models, renaming
projects, chat, and this setup's own route."""

_ROUTE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (
        method,
        re.compile(
            "^" + re.sub(r"\\{[a-z_]+\\}", "[^/]+", re.escape(path)) + "$"
        ),
    )
    for method, path, _summary in MCP_API_ROUTES
)
_ROUTE_METHODS = frozenset(method for method, _path, _summary in MCP_API_ROUTES)


def mcp_allowed_route(method: str, path: str) -> bool:
    """Whether ``method path`` (a normalized ``/v0/...`` path, no query) is one an AI assistant
    may call (:data:`MCP_API_ROUTES`)."""
    return any(m == method and pattern.match(path) for m, pattern in _ROUTE_PATTERNS)


def mcp_client_setup() -> dict[str, Any]:
    """How an AI coding assistant on this computer connects: this environment's own ``actuator
    mcp`` (the ``actuator`` program beside this Python, else ``python -m actuator.cli``), whole
    paths, no key and no port, so it works whichever port and key the server has after a restart.
    ``{"command": [argv], "claude_code": line, "codex": line}``: each line is that assistant's own
    command that adds it (``claude mcp add``, ``codex mcp add``)."""
    python = Path(sys.executable)
    program = python.with_name("actuator.exe" if os.name == "nt" else "actuator")
    argv = [str(program), "mcp"] if program.is_file() else [str(python), "-m", "actuator.cli", "mcp"]
    joined = subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv)
    return {
        "command": argv,
        "claude_code": f"claude mcp add --scope user actuator -- {joined}",
        "codex": f"codex mcp add actuator -- {joined}",
    }


def _finite(value: Any) -> Any:
    """Replace non-finite floats with ``None`` so JSON stays RFC 8259 compliant."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    return value


def _json_bytes(value: Any) -> bytes:
    return json.dumps(_finite(value), allow_nan=False).encode("utf-8")


def _resolve_bool(flag: bool | Callable[[], bool]) -> bool:
    return bool(flag()) if callable(flag) else bool(flag)


def _resolve_token(provider: str | None | Callable[[], str | None]) -> str | None:
    value = provider() if callable(provider) else provider
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def is_loopback_client(host: str | None, *, trust_testclient: bool = False) -> bool:
    """Return ``True`` only for genuine loopback host/IP strings.

    Handles ``localhost``, IPv4 loopback (``127.0.0.0/8``), IPv6 loopback
    (``::1``), and IPv4-mapped IPv6 loopback (``::ffff:127.0.0.1``). Starlette's
    synthetic ``"testclient"`` peer name is rejected unless ``trust_testclient``
    is explicitly ``True``.
    """
    if not host or not isinstance(host, str):
        return False
    text = host.strip().lower()
    if not text:
        return False
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    if text == "localhost":
        return True
    if trust_testclient and text == "testclient":
        return True
    try:
        addr = ipaddress.ip_address(text)
    except ValueError:
        return False
    if addr.is_loopback:
        return True
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped.is_loopback
    return False


def _is_loopback_origin(origin: str, *, trust_testclient: bool = False) -> bool:
    """Return ``True`` when an HTTP ``Origin`` header points strictly to loopback."""
    try:
        parsed = urlsplit(origin)
    except ValueError:
        return False
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if not parsed.hostname:
        return False
    return is_loopback_client(parsed.hostname, trust_testclient=trust_testclient)


def validate_mcp_bind(
    host: str,
    *,
    allow_remote: bool,
    bearer_token: str | None,
) -> None:
    """Validate that binding ``/mcp`` on ``host`` satisfies the fail-closed policy.

    Delegates directly to :func:`actuator.recipes.compat.check_mcp_network_policy`
    and raises :class:`ActuatorRefusal` if ``host`` is non-loopback without both
    ``allow_remote=True`` and a non-empty ``bearer_token``.
    """
    has_key = isinstance(bearer_token, str) and bool(bearer_token.strip())
    finding = check_mcp_network_policy(
        host,
        allow_remote=allow_remote,
        has_bearer_key=has_key,
    )
    if finding is not None:
        detail = f"{finding.message} {finding.remedy}" if finding.remedy else finding.message
        raise ActuatorRefusal(
            detail,
            code="refused",
            facts={
                "rule_id": finding.rule_id,
                "host": host,
                "allow_remote": allow_remote,
                "has_bearer_key": has_key,
            },
        )


def validate_mcp_api_path(raw_path: Any) -> tuple[str, list[tuple[str, str]]]:
    """Validate and normalize an internal ``/v0/*`` Job API path for ``call_actuator_api``.

    Rejects full URLs, schemes, netlocs, backslashes, control characters,
    fragments, dot-segment traversal (raw or percent-encoded), non-``/v0/``
    routes, ``/mcp`` recursion, and infinite SSE streaming endpoints.

    Returns ``(normalized_path, embedded_query_pairs)`` or raises ``ValueError``.
    """
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("path must be a non-empty string starting with '/v0/'.")
    text = raw_path.strip()
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch.isspace() for ch in text):
        raise ValueError("path must not contain whitespace or control characters.")
    if "\\" in text or "#" in text:
        raise ValueError("path must not contain backslashes or URL fragments.")

    parsed = urlsplit(text)
    if parsed.scheme or parsed.netloc:
        raise ValueError("External URLs and host overrides are refused; pass a '/v0/...' path.")
    if not parsed.path.startswith("/") or parsed.path.startswith("//"):
        raise ValueError("path must be a relative '/v0/...' path.")

    # Inspect raw, single-decoded, and double-decoded forms to defeat encoded traversal.
    decoded_once = unquote(parsed.path)
    decoded_twice = unquote(decoded_once)
    for variant in (parsed.path, decoded_once, decoded_twice):
        if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in variant):
            raise ValueError("path contains forbidden encoded control characters.")
        if "\\" in variant or "//" in variant:
            raise ValueError("path contains forbidden separators.")
        segments = variant.split("/")
        if any(seg in (".", "..") for seg in segments):
            raise ValueError("Path traversal segments ('.' or '..') are refused.")

    normalized = posixpath.normpath(decoded_once)
    if not normalized.startswith("/v0/") or normalized == "/v0/":
        raise ValueError(f"Only '/v0/...' Job API routes are allowed (got {raw_path!r}).")
    if normalized == "/mcp" or normalized.startswith("/mcp/"):
        raise ValueError("Recursive calls to '/mcp' are refused.")
    if normalized == "/v0/events" or normalized.endswith("/stream"):
        raise ValueError(
            "Streaming SSE endpoints cannot be invoked through call_actuator_api; "
            "poll GET /v0/jobs/{job_id}, /logs, or /metrics instead."
        )

    query_pairs = parse_qsl(parsed.query, keep_blank_values=True) if parsed.query else []
    return normalized, query_pairs


def _collect_api_endpoints() -> list[dict[str, str]]:
    """The routes an assistant may call (:data:`MCP_API_ROUTES`), as the skill lists them; the
    full contract of each is ``GET /v0/openapi.json`` (``docs/api/job-api-v0.yaml``)."""
    return [
        {"method": method, "path": path, "summary": summary}
        for method, path, summary in MCP_API_ROUTES
    ]


def _collect_catalog_summary() -> list[dict[str, Any]]:
    """Return a compact list of catalog recipes without failing if the catalog is absent."""
    try:
        from actuator.recipes.catalog import list_catalog

        entries = list_catalog()
    except Exception:  # noqa: BLE001 - optional catalog lookup must never break MCP skill output
        return []
    out: list[dict[str, Any]] = []
    for entry in entries:
        out.append(
            {
                "id": entry.get("id"),
                "category": entry.get("category"),
                "summary": entry.get("summary") or entry.get("description"),
            }
        )
    return out


def build_actuator_skill() -> dict[str, Any]:
    """Assemble the concise Actuator agent reference and structured overview."""
    from actuator.cli.agent_docs import agent_docs_data, render_agent_docs

    return {
        "markdown": render_agent_docs(),
        "reference": agent_docs_data(),
        "endpoints": _collect_api_endpoints(),
        "recipes": _collect_catalog_summary(),
        "compat": {
            "states": ["compatible", "ordered", "degraded", "incompatible"],
            "stage_order": list(STAGE_ORDER),
            "stage_labels": dict(STAGE_LABELS),
        },
    }


def initialize_result() -> dict[str, Any]:
    """The answer to ``initialize`` (the stdio bridge gives the same while no server runs)."""
    from actuator import version as actuator_version

    return {
        "protocolVersion": MCP_PROTOCOL_VERSION,
        "capabilities": {"tools": {"listChanged": False}},
        "serverInfo": {"name": "actuator-studio", "version": actuator_version() or "0.0.0"},
        "instructions": (
            "Call actuator_skill first to read Actuator's CLI, YAML recipe, compatibility, and "
            "Job API reference, then call the routes it lists with call_actuator_api."
        ),
    }


def tool_definitions() -> list[dict[str, Any]]:
    """The two tools, as ``tools/list`` answers (the stdio bridge answers with these too while no
    server is running, so an assistant that starts first still connects)."""
    return [
        {
            "name": "actuator_skill",
            "description": (
                "Return Actuator's concise agent reference (CLI, YAML recipes, Python SDK, RL "
                "environments) plus a structured JSON overview of the /v0/* Job API routes "
                "call_actuator_api may call, catalog recipes, and pre-load compatibility stages."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "enum": ["all", "cli", "api", "recipes", "compat"],
                        "description": "Optional section filter (defaults to 'all').",
                    }
                },
                "additionalProperties": False,
            },
            "annotations": {
                "readOnlyHint": True,
                "openWorldHint": False,
            },
        },
        {
            "name": "call_actuator_api",
            "description": (
                "Call one Actuator Job API route (GET or POST) on this computer: read the "
                "machine, models, recipes and runs; check a recipe or a training request; start, "
                "stop or cancel a job; read a run's verdict; re-score a run; install the Training "
                "Engine. actuator_skill (topic 'api') lists every route allowed. Settings, the "
                "Hugging Face sign-in and deleting anything stay with the person using Actuator "
                "and are refused."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "method": {
                        "type": "string",
                        "enum": sorted(_ROUTE_METHODS),
                        "description": "HTTP method.",
                        "default": "GET",
                    },
                    "path": {
                        "type": "string",
                        "description": "Relative Job API path starting with '/v0/'.",
                    },
                    "params": {
                        "type": "object",
                        "description": "Optional query parameters as a key-value JSON object.",
                        "additionalProperties": True,
                    },
                    "body": {
                        "type": "object",
                        "description": "Optional JSON request body (for POST requests).",
                        "additionalProperties": True,
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            "annotations": {
                "openWorldHint": False,
            },
        },
    ]


def _render_skill_text(topic: str) -> str:
    data = build_actuator_skill()
    if topic == "cli":
        structured = {"reference": data["reference"]}
        return f"{data['markdown'].rstrip()}\n\n## Structured Reference (JSON)\n\n```json\n{json.dumps(_finite(structured), indent=2, allow_nan=False)}\n```\n"
    if topic == "api":
        return json.dumps(_finite({"endpoints": data["endpoints"]}), indent=2, allow_nan=False)
    if topic == "recipes":
        return json.dumps(_finite({"recipes": data["recipes"]}), indent=2, allow_nan=False)
    if topic == "compat":
        return json.dumps(_finite({"compat": data["compat"]}), indent=2, allow_nan=False)

    overview = {
        "reference": data["reference"],
        "endpoints": data["endpoints"],
        "recipes": data["recipes"],
        "compat": data["compat"],
    }
    return (
        f"{data['markdown'].rstrip()}\n\n"
        "## Structured Overview (JSON)\n\n"
        f"```json\n{json.dumps(_finite(overview), indent=2, allow_nan=False)}\n```\n"
    )


async def _dispatch_asgi(
    app: Any,
    *,
    method: str,
    path: str,
    query_string: bytes,
    headers: list[tuple[bytes, bytes]],
    body: bytes,
    server: tuple[str, int] = ("127.0.0.1", 8765),
) -> tuple[int, dict[str, str], bytes]:
    """Execute one HTTP request directly against an ASGI app in-process (zero sockets)."""
    body_sent = False
    status_code = 500
    response_headers: dict[str, str] = {}
    chunks: list[bytes] = []
    total_bytes = 0
    truncated = False

    async def receive() -> dict[str, Any]:
        nonlocal body_sent
        if not body_sent:
            body_sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code, total_bytes, truncated
        msg_type = message.get("type")
        if msg_type == "http.response.start":
            status_code = int(message.get("status", 500))
            for raw_k, raw_v in message.get("headers") or ():
                k = raw_k.decode("latin-1").lower()
                v = raw_v.decode("latin-1")
                response_headers[k] = v
        elif msg_type == "http.response.body":
            chunk = message.get("body") or b""
            if not chunk or truncated:
                return
            remaining = _MAX_INTERNAL_RESPONSE_BYTES - total_bytes
            if remaining <= 0:
                truncated = True
                return
            if len(chunk) > remaining:
                chunks.append(chunk[:remaining])
                total_bytes += remaining
                truncated = True
            else:
                chunks.append(chunk)
                total_bytes += len(chunk)

    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "root_path": "",
        "query_string": query_string,
        "headers": headers,
        "client": ("127.0.0.1", 0),
        "server": server,
    }
    await app(scope, receive, send)
    return status_code, response_headers, b"".join(chunks)


def _encode_query_pairs(
    embedded: list[tuple[str, str]],
    params: Any,
) -> bytes:
    pairs: list[tuple[str, str]] = list(embedded)
    if params is not None:
        if not isinstance(params, Mapping):
            raise ValueError("params must be a JSON object when provided.")
        for key, value in params.items():
            if value is None:
                continue
            if isinstance(value, bool):
                pairs.append((str(key), "true" if value else "false"))
            elif isinstance(value, (list, tuple)):
                for item in value:
                    if item is not None:
                        pairs.append(
                            (str(key), "true" if item is True else "false" if item is False else str(item))
                        )
            else:
                pairs.append((str(key), str(value)))
    return urlencode(pairs, doseq=True).encode("ascii")


def _tool_result(payload: Any, *, is_error: bool = False) -> dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(_finite(payload), allow_nan=False)
    return {
        "content": [{"type": "text", "text": text}],
        "isError": is_error,
    }


async def _run_call_actuator_api(
    app: Any,
    arguments: Mapping[str, Any],
    *,
    bearer_token: str,
    loopback_host: str,
) -> dict[str, Any]:
    raw_method = arguments.get("method", "GET")
    method = raw_method.strip().upper() if isinstance(raw_method, str) else ""

    try:
        normalized_path, embedded_query = validate_mcp_api_path(arguments.get("path"))
        query_bytes = _encode_query_pairs(embedded_query, arguments.get("params"))
    except ValueError as exc:
        return _tool_result({"error": str(exc)}, is_error=True)

    # The one gate for what an assistant may do: an exact method and route from the allowlist,
    # checked on the path as it will be dispatched (decoded once, normalized).
    if not mcp_allowed_route(method, normalized_path):
        return _tool_result(
            {
                "error": (
                    f"{method or str(raw_method)} {normalized_path} is not open to AI assistants. "
                    "Changing settings, signing in or out of Hugging Face, and deleting runs, "
                    "files or models stay with the person using Actuator. actuator_skill with "
                    "topic 'api' lists the routes an assistant can call."
                )
            },
            is_error=True,
        )

    body_arg = arguments.get("body")
    body_bytes = b""
    if body_arg is not None:
        if method == "GET":
            return _tool_result(
                {"error": "body is not allowed on GET requests; pass query parameters in params."},
                is_error=True,
            )
        try:
            body_bytes = _json_bytes(body_arg)
        except (TypeError, ValueError) as exc:
            return _tool_result({"error": f"body is not JSON-serializable: {exc}"}, is_error=True)

    headers: list[tuple[bytes, bytes]] = [
        (b"host", loopback_host.encode("latin-1")),
        (b"authorization", f"Bearer {bearer_token}".encode("utf-8")),
        (b"accept", b"application/json"),
    ]
    if body_bytes:
        headers.append((b"content-type", b"application/json"))
        headers.append((b"content-length", str(len(body_bytes)).encode("ascii")))

    try:
        parsed_host = urlsplit(f"//{loopback_host}")
        server_host = parsed_host.hostname or "127.0.0.1"
        server_port = parsed_host.port or 8765
    except ValueError:
        server_host = "127.0.0.1"
        server_port = 8765

    try:
        status, resp_headers, raw_body = await _dispatch_asgi(
            app,
            method=method,
            path=normalized_path,
            query_string=query_bytes,
            headers=headers,
            body=body_bytes,
            server=(server_host, server_port),
        )
    except Exception as exc:  # noqa: BLE001 - isolate internal route exceptions cleanly
        return _tool_result(
            {"error": f"Internal API dispatch failed ({type(exc).__name__}: {exc})."},
            is_error=True,
        )

    content_type = resp_headers.get("content-type", "")
    parsed_body: Any
    if not raw_body:
        parsed_body = None
    elif "json" in content_type.lower():
        try:
            parsed_body = json.loads(raw_body.decode("utf-8"))
        except ValueError:
            parsed_body = raw_body.decode("utf-8", errors="replace")
    else:
        parsed_body = raw_body.decode("utf-8", errors="replace")

    return _tool_result(
        {
            "status": status,
            "method": method,
            "path": normalized_path,
            "body": parsed_body,
        },
        is_error=status >= 400,
    )


def _rpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": code, "message": message},
    }


def _rpc_result(req_id: Any, result: Any) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "result": result,
    }


def create_mcp_router(
    app_provider: Any,
    *,
    get_bearer_token: Callable[[], str | None] | str | None,
    is_enabled: Callable[[], bool] | bool,
    allow_remote: bool | Callable[[], bool] = False,
    trust_testclient: bool = False,
) -> Any:
    """Create a FastAPI :class:`APIRouter` serving the fail-closed ``/mcp`` endpoint.

    Parameters
    ----------
    app_provider:
        The FastAPI/ASGI app instance (or zero-arg callable returning it) used by
        ``call_actuator_api`` for in-process ``/v0/*`` dispatch.
    get_bearer_token:
        Callable returning the server's active bearer token (or a token string).
        An empty/``None`` token fails closed with HTTP ``503``.
    is_enabled:
        Callable returning whether ``/mcp`` is currently enabled (CLI ``--mcp``
        or Studio Settings toggle). Disabled requests receive HTTP ``404``.
    allow_remote:
        Whether non-loopback clients and origins are permitted. Defaults to
        ``False`` (strictly loopback).
    trust_testclient:
        Defaults to ``False`` so Starlette's synthetic ``"testclient"`` peer
        address is never trusted in production.
    """
    from fastapi import APIRouter

    router = APIRouter(tags=["MCP"])

    def _security_headers(response: Response) -> Response:
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Cache-Control", "no-store")
        return response

    def _json_response(
        payload: Any,
        *,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
    ) -> Response:
        resp = Response(
            content=_json_bytes(payload),
            status_code=status_code,
            media_type="application/json",
            headers=headers,
        )
        return _security_headers(resp)

    def _enforce_security(request: Request) -> tuple[Response | None, str]:
        if not _resolve_bool(is_enabled):
            return (
                _json_response(
                    {
                        "error": {
                            "code": "mcp_disabled",
                            "reason": MCP_DISABLED_REASON,
                        }
                    },
                    status_code=404,
                ),
                "",
            )

        remote_allowed = _resolve_bool(allow_remote)

        # Peer IP check (never trusts X-Forwarded-For).
        client_host = request.client.host if request.client is not None else None
        if not remote_allowed and not is_loopback_client(
            client_host, trust_testclient=trust_testclient
        ):
            return (
                _json_response(
                    {
                        "error": {
                            "code": "forbidden",
                            "reason": (
                                f"Embedded /mcp refuses non-loopback client {client_host!r} "
                                "when remote access is disabled."
                            ),
                        }
                    },
                    status_code=403,
                ),
                "",
            )

        # Host header DNS-rebinding defense on loopback (fail closed on missing or malformed Host).
        host_header = request.headers.get("host", "").strip()
        if not remote_allowed:
            hostname: str | None = None
            host_valid = False
            if host_header:
                try:
                    parsed_req_host = urlsplit(f"//{host_header}")
                    hostname = parsed_req_host.hostname
                    _ = parsed_req_host.port
                    host_valid = bool(
                        hostname
                        and is_loopback_client(hostname, trust_testclient=trust_testclient)
                    )
                except ValueError:
                    host_valid = False
            if not host_valid:
                return (
                    _json_response(
                        {
                            "error": {
                                "code": "forbidden",
                                "reason": (
                                    f"Host {host_header!r} is missing, malformed, or not a "
                                    "loopback address for /mcp."
                                ),
                            }
                        },
                        status_code=403,
                    ),
                    "",
                )

        # Origin header DNS-rebinding / cross-origin browser attack defense.
        origin = request.headers.get("origin")
        if origin is not None:
            if not remote_allowed:
                if not _is_loopback_origin(origin, trust_testclient=trust_testclient):
                    return (
                        _json_response(
                            {
                                "error": {
                                    "code": "forbidden",
                                    "reason": (
                                        f"Cross-origin request from {origin!r} is refused on "
                                        "loopback /mcp."
                                    ),
                                }
                            },
                            status_code=403,
                        ),
                        "",
                    )
            else:
                origin_ok = False
                try:
                    parsed_origin = urlsplit(origin)
                    _ = parsed_origin.port
                    origin_ok = (
                        parsed_origin.scheme.lower() in ("http", "https")
                        and bool(parsed_origin.hostname)
                    )
                except ValueError:
                    origin_ok = False
                if not origin_ok:
                    return (
                        _json_response(
                            {
                                "error": {
                                    "code": "forbidden",
                                    "reason": f"Invalid Origin {origin!r} is refused on /mcp.",
                                }
                            },
                            status_code=403,
                        ),
                        "",
                    )

        # Fail-closed bearer token verification (always required, even on loopback).
        expected_token = _resolve_token(get_bearer_token)
        if expected_token is None:
            return (
                _json_response(
                    {
                        "error": {
                            "code": "mcp_unconfigured",
                            "reason": "Embedded /mcp requires a non-empty server bearer token.",
                        }
                    },
                    status_code=503,
                ),
                "",
            )

        auth_header = request.headers.get("authorization", "")
        scheme, sep, given = auth_header.partition(" ")
        candidate = given.strip() if sep and scheme.lower() == "bearer" else ""
        if not candidate or not hmac.compare_digest(
            candidate.encode("utf-8"), expected_token.encode("utf-8")
        ):
            return (
                _json_response(
                    {
                        "error": {
                            "code": "unauthorized",
                            "reason": "Valid Authorization: Bearer <token> header is required for /mcp.",
                        }
                    },
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                ),
                "",
            )

        return None, expected_token

    def _resolve_app() -> Any:
        return app_provider() if callable(app_provider) else app_provider

    def _loopback_dispatch_host(request: Request) -> str:
        host_header = request.headers.get("host", "").strip()
        if host_header:
            try:
                parsed = urlsplit(f"//{host_header}")
                hostname = parsed.hostname
                _ = parsed.port
                if is_loopback_client(hostname, trust_testclient=False):
                    return host_header
            except ValueError:
                return "127.0.0.1"
        return "127.0.0.1"

    async def _handle_rpc_message(
        message: Any,
        *,
        bearer_token: str,
        loopback_host: str,
    ) -> dict[str, Any] | None:
        if not isinstance(message, Mapping):
            return _rpc_error(None, -32600, "Invalid Request: expected a JSON object.")

        req_id = message.get("id")
        has_id = "id" in message
        if message.get("jsonrpc") != "2.0":
            return _rpc_error(req_id, -32600, "Invalid Request: jsonrpc must be '2.0'.")

        method = message.get("method")
        if not isinstance(method, str) or not method.strip():
            return _rpc_error(req_id, -32600, "Invalid Request: method must be a non-empty string.")

        # Standard MCP notifications (no id -> HTTP 202 empty body).
        if method == "notifications/initialized" or (
            method.startswith("notifications/") and not has_id
        ):
            return _rpc_result(req_id, {}) if has_id else None

        if method == "ping":
            return _rpc_result(req_id, {}) if has_id else None

        if method == "initialize":
            return _rpc_result(req_id, initialize_result())

        if method == "tools/list":
            return _rpc_result(req_id, {"tools": tool_definitions()})

        if method == "tools/call":
            params = message.get("params")
            if not isinstance(params, Mapping):
                return _rpc_error(req_id, -32602, "Invalid params: expected a JSON object.")
            tool_name = params.get("name")
            raw_args = params.get("arguments")
            if raw_args is None:
                arguments: Mapping[str, Any] = {}
            elif isinstance(raw_args, Mapping):
                arguments = raw_args
            else:
                return _rpc_error(req_id, -32602, "Invalid params: arguments must be a JSON object.")

            app = _resolve_app()
            if tool_name == "actuator_skill":
                topic = arguments.get("topic", "all")
                if not isinstance(topic, str) or topic not in ("all", "cli", "api", "recipes", "compat"):
                    return _rpc_result(
                        req_id,
                        _tool_result(
                            {
                                "error": (
                                    f"Unknown topic {topic!r}; expected one of "
                                    "'all', 'cli', 'api', 'recipes', 'compat'."
                                )
                            },
                            is_error=True,
                        ),
                    )
                return _rpc_result(req_id, _tool_result(_render_skill_text(topic), is_error=False))

            if tool_name == "call_actuator_api":
                if app is None:
                    return _rpc_result(
                        req_id,
                        _tool_result({"error": "Actuator FastAPI app is unavailable."}, is_error=True),
                    )
                result = await _run_call_actuator_api(
                    app,
                    arguments,
                    bearer_token=bearer_token,
                    loopback_host=loopback_host,
                )
                return _rpc_result(req_id, result)

            return _rpc_error(req_id, -32602, f"Unknown tool: {tool_name!r}")

        if not has_id:
            return None
        return _rpc_error(req_id, -32601, f"Method not found: {method!r}")

    @router.post("/mcp", response_model=None)
    async def post_mcp(request: Request) -> Response:
        """The Model Context Protocol endpoint AI coding assistants on this computer use
        (JSON-RPC 2.0 over Streamable HTTP; ``actuator mcp`` bridges an assistant that speaks it
        over standard input and output). Answers only while Settings ``allow_mcp`` is on or the
        server was started with ``--mcp`` (else 404, code ``mcp_disabled``), only from this
        computer with this server's key, and never to a request from a web page. Two tools:
        ``actuator_skill`` (how to use Actuator) and ``call_actuator_api``, which calls the
        routes an assistant may call (reading, checking, previewing, starting, stopping and
        cancelling runs, reading their results, re-scoring them, installing the Training
        Engine); changing settings, the Hugging Face sign-in, and deleting runs, files or models
        are refused."""
        denied, bearer_token = _enforce_security(request)
        if denied is not None:
            return denied

        raw_body = await request.body()
        if not raw_body:
            return _json_response(
                _rpc_error(None, -32700, "Parse error: empty request body."),
                status_code=400,
            )
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            return _json_response(
                _rpc_error(None, -32700, f"Parse error: {exc}"),
                status_code=400,
            )

        loopback_host = _loopback_dispatch_host(request)

        if isinstance(payload, list):
            if not payload:
                return _json_response(
                    _rpc_error(None, -32600, "Invalid Request: empty JSON-RPC batch."),
                    status_code=400,
                )
            responses: list[dict[str, Any]] = []
            for item in payload:
                reply = await _handle_rpc_message(
                    item,
                    bearer_token=bearer_token,
                    loopback_host=loopback_host,
                )
                if reply is not None:
                    responses.append(reply)
            if not responses:
                return _security_headers(Response(status_code=202))
            return _json_response(responses, status_code=200)

        reply = await _handle_rpc_message(
            payload,
            bearer_token=bearer_token,
            loopback_host=loopback_host,
        )
        if reply is None:
            return _security_headers(Response(status_code=202))
        return _json_response(reply, status_code=200)

    @router.get("/mcp", include_in_schema=False, response_model=None)
    @router.delete("/mcp", include_in_schema=False, response_model=None)
    async def mcp_unsupported_method(request: Request) -> Response:
        denied, _bearer_token = _enforce_security(request)
        if denied is not None:
            return denied
        return _json_response(
            {
                "error": {
                    "code": "method_not_allowed",
                    "reason": "Actuator's embedded /mcp endpoint accepts JSON-RPC 2.0 requests via POST /mcp.",
                }
            },
            status_code=405,
            headers={"Allow": "POST"},
        )

    return router
