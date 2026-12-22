# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""``actuator mcp``: connects an AI coding assistant on this computer (Claude Code, Codex) to the
Actuator running here, over standard input and output (MCP's stdio transport).

The assistant starts this command and writes one JSON-RPC message per line; each is sent to the
running server's ``POST /mcp`` (``actuator.server.mcp``) and its answer written back on one line.
The server is found from the record every Actuator server writes of itself in this computer's
runtime folder (``serve-<pid>.json``, ``actuator.server.cli``): the desktop app's, ``actuator ui``'s
and ``actuator serve``'s alike. That record holds the server's port and key, so the assistant's own
configuration holds neither, and a server that restarts on another port with another key is found
again on the next message. This is the conventional way to put a local server behind an assistant:
a stdio program the assistant launches, which owns finding and authenticating to the server.

While no server answers (the app is closed, or assistants are not allowed in its Settings), the
bridge still answers ``initialize`` and ``tools/list`` with the same two tools, and every tool call
returns what to do in plain words, so the assistant stays connected and works as soon as Actuator
is open. Nothing but JSON-RPC is written to standard output; the key is never printed.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import urllib.error
import urllib.request
from typing import Any

COMMAND = "mcp"
HELP = (
    "connect an AI coding assistant on this computer (Claude Code, Codex) to the running Actuator"
)

_TIMEOUT_SECONDS = 600.0
"""How long one call may take: checking an environment or re-scoring with a judge model can take
minutes; starting a run returns at once."""

NOT_RUNNING = (
    "Actuator is not running on this computer. Open the Actuator app (or run actuator ui), then "
    "try again."
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """``actuator mcp`` takes nothing: the assistant runs it as it is."""
    del parser


def _records() -> list[dict[str, Any]]:
    """Every live server's record, newest first."""
    from actuator.server.cli import _pid_alive, runtime_dir

    found: list[tuple[float, dict[str, Any]]] = []
    directory = runtime_dir()
    if not directory.is_dir():
        return []
    for path in directory.glob("serve-*.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            pid = int(record["pid"])
            port = int(record["port"])
            token = str(record["token"])
            mtime = path.stat().st_mtime
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if _pid_alive(pid) and token and 0 < port < 65536:
            found.append((mtime, {"pid": pid, "port": port, "token": token}))
    found.sort(key=lambda item: item[0], reverse=True)
    return [record for _, record in found]


class _Refused(Exception):
    """No server took the message; ``reason`` says what the person does about it."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class Bridge:
    """Sends each message to the server that answered last, else to the newest live server that
    allows assistants."""

    def __init__(self) -> None:
        self._server: dict[str, Any] | None = None
        # Straight to this computer's own server: never through a proxy the environment names.
        self._open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open

    def _post(self, server: dict[str, Any], payload: bytes) -> tuple[int, bytes]:
        request = urllib.request.Request(
            f"http://127.0.0.1:{server['port']}/mcp",
            data=payload,
            method="POST",
            headers={
                "Authorization": f"Bearer {server['token']}",
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
            },
        )
        try:
            with self._open(request, timeout=_TIMEOUT_SECONDS) as answer:
                return answer.status, answer.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()

    def forward(self, payload: bytes) -> bytes | None:
        """The server's answer to ``payload`` (``None`` for a notification it accepted)."""
        candidates = [self._server] if self._server is not None else []
        candidates += [r for r in _records() if r != self._server]
        disabled = False
        for server in candidates:
            try:
                status, body = self._post(server, payload)
            except (urllib.error.URLError, OSError):
                continue  # gone, or not yet listening: the next record, if any
            if status == 404 and b"mcp_disabled" in body:
                disabled = True
                continue
            if status in (401, 403):
                continue  # a record whose key this server no longer takes
            self._server = server
            if status == 202 or not body.strip():
                return None
            return body
        self._server = None
        if disabled:
            from actuator.server.mcp import MCP_DISABLED_REASON

            raise _Refused(MCP_DISABLED_REASON)
        raise _Refused(NOT_RUNNING)


def _offline_answer(message: Any, reason: str) -> dict[str, Any] | None:
    """The bridge's own answer while no server takes ``message``: the same handshake and tools,
    and ``reason`` for anything that needs Actuator."""
    from actuator.server.mcp import initialize_result, tool_definitions

    if not isinstance(message, dict) or "id" not in message:
        return None  # a notification: nothing to answer
    req_id = message["id"]
    method = message.get("method")
    if method == "initialize":
        return {"jsonrpc": "2.0", "id": req_id, "result": initialize_result()}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tool_definitions()}}
    if method == "tools/call":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"content": [{"type": "text", "text": reason}], "isError": True},
        }
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": reason}}


def handle(bridge: Bridge, line: bytes) -> bytes | None:
    """One line from the assistant, answered: the server's answer, else the bridge's own."""
    try:
        message = json.loads(line)
    except ValueError as exc:
        reply: Any = {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32700, "message": f"Parse error: {exc}"},
        }
        return json.dumps(reply).encode("utf-8")
    try:
        body = bridge.forward(json.dumps(message).encode("utf-8"))
    except _Refused as refused:
        if isinstance(message, list):
            answers = [
                a for a in (_offline_answer(m, refused.reason) for m in message) if a is not None
            ]
            reply = answers or None
        else:
            reply = _offline_answer(message, refused.reason)
        return None if reply is None else json.dumps(reply).encode("utf-8")
    if body is None:
        return None
    try:
        # One message per line: the answer written again without line breaks.
        return json.dumps(json.loads(body), separators=(",", ":")).encode("utf-8")
    except ValueError:
        reply = {
            "jsonrpc": "2.0",
            "id": message.get("id") if isinstance(message, dict) else None,
            "error": {
                "code": -32603,
                "message": "Actuator answered with something that is not JSON.",
            },
        }
        return json.dumps(reply).encode("utf-8")


def run(args: argparse.Namespace | None = None) -> int:
    """Read messages from standard input until it closes, each answered on its own thread (a
    long call, such as checking an environment, never holds up a ping or another call; JSON-RPC
    matches answers to requests by id). Calls still going when the input closes are answered
    before it exits."""
    del args
    bridge = Bridge()
    out = sys.stdout.buffer
    writing = threading.Lock()

    def answer(line: bytes) -> None:
        reply = handle(bridge, line)
        if reply is not None:
            with writing:
                out.write(reply + b"\n")
                out.flush()

    for raw in sys.stdin.buffer:
        line = raw.strip()
        if line:
            threading.Thread(target=answer, args=(line,), name="actuator-mcp").start()
    return 0


__all__ = ["COMMAND", "HELP", "NOT_RUNNING", "Bridge", "add_arguments", "handle", "run"]
