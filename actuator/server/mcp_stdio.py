# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""``actuator mcp``: what an AI coding assistant starts to reach the running Actuator. It passes
each message on to the server's ``/mcp``, and answers for it while no server is running."""

from __future__ import annotations

import argparse
import copy
import json
import os
import shlex
import subprocess
import sys
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator import version as actuator_version
from actuator.errors import ActuatorRefusal
from actuator.net.http import LoopbackHTTPClient
from actuator.server.cli import running_servers

COMMAND = "mcp"
HELP = (
    "connect an AI coding assistant on this computer (Claude Code, Codex) to the running Actuator"
)
NOT_RUNNING = (
    "Actuator is not running on this computer. Open the Actuator app (or run actuator ui), then "
    "try again."
)
MCP_SWITCH = "Settings > For Experts > Allow AI Coding Assistants on This Computer (MCP)"
MCP_DISABLED_REASON = (
    f"Actuator is running, but AI coding assistants are not allowed to use it. Turn on "
    f"{MCP_SWITCH} in the Actuator app, or start the server with actuator serve --mcp."
)
_TIMEOUT_SECONDS = 600.0
PROTOCOL = "-".join(("2025", "03", "26"))
SCHEMA = json.loads(Path(__file__).with_name("mcp_schema.json").read_text(encoding="utf-8"))
"""The tools, and the routes of the Job API they may call."""


def mcp_client_setup() -> dict[str, Any]:
    """The commands that connect each assistant to this Actuator."""
    python = Path(sys.executable)
    program = python.with_name("actuator.exe" if os.name == "nt" else "actuator")
    command = [str(python), "-m", "actuator.cli", "mcp"]
    if program.is_file():
        command = [str(program), "mcp"]
    typed = subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command)
    return {
        "command": command,
        "claude_code": f"claude mcp add --scope user actuator -- {typed}",
        "codex": f"codex mcp add actuator -- {typed}",
    }


def reply(
    asked: Any, result: Any = None, *, error: tuple[int, str] | None = None
) -> dict[str, Any]:
    """The JSON-RPC answer to the message whose id is ``asked``."""
    if error is None:
        return {"jsonrpc": "2.0", "id": asked, "result": result}
    code, message = error
    return {"jsonrpc": "2.0", "id": asked, "error": {"code": code, "message": message}}


def said(answer: Any, *, is_error: bool = False) -> dict[str, Any]:
    """What a tool returns to the assistant."""
    text = answer if isinstance(answer, str) else json.dumps(answer)
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


def hello() -> dict[str, Any]:
    return {
        "protocolVersion": PROTOCOL,
        "capabilities": {"tools": {"listChanged": False}},
        "serverInfo": {"name": "actuator-studio", "version": actuator_version() or "0.0.0"},
        "instructions": (
            "Call actuator_skill first to read Actuator's CLI, YAML recipe, compatibility, and "
            "Job API reference, then call the routes it lists with call_actuator_api."
        ),
    }


def tools() -> list[dict[str, Any]]:
    return copy.deepcopy(SCHEMA["tools"])


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """It takes none."""


class _Refused(Exception):
    """No running server took the message."""


class Bridge:
    def __init__(self) -> None:
        self._server: dict[str, Any] | None = None

    def forward(self, payload: bytes) -> bytes:
        """The answer of the server that answered last, else of the first one that does."""
        known = [self._server] if self._server is not None else []
        reason = NOT_RUNNING
        for server in [*known, *(found for found in running_servers() if found not in known)]:
            client = LoopbackHTTPClient(
                f"http://127.0.0.1:{server['port']}",
                timeout=_TIMEOUT_SECONDS,
                max_retries=0,
                headers={
                    "Authorization": f"Bearer {server['token']}",
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                },
            )
            try:
                answer = client.post("/mcp", body=payload, raise_for_status=False)
            except (ActuatorRefusal, OSError):
                continue
            if answer.status == 404 and b"mcp_disabled" in answer.body:
                reason = MCP_DISABLED_REASON
            elif answer.status not in (401, 403):
                self._server = server
                return answer.body.strip()
        self._server = None
        raise _Refused(reason)


def _offline(message: Any, reason: str) -> dict[str, Any] | None:
    """The answer while no server is running, so the assistant connects and says what to do."""
    if not isinstance(message, Mapping) or "id" not in message:
        return None
    known = {
        "initialize": hello,
        "ping": dict,
        "tools/list": lambda: {"tools": tools()},
        "tools/call": lambda: said(reason, is_error=True),
    }
    answer = known.get(str(message.get("method")))
    if answer is None:
        return reply(message["id"], error=(-32000, reason))
    return reply(message["id"], answer())


def handle(bridge: Bridge, line: bytes) -> bytes | None:
    """The line to write back for one read from the assistant."""
    answer: Any
    try:
        message = json.loads(line)
    except ValueError as exc:
        return json.dumps(reply(None, error=(-32700, f"Parse error: {exc}"))).encode()
    try:
        body = bridge.forward(json.dumps(message).encode())
        answer = json.loads(body) if body else None
    except _Refused as refused:
        batch = message if isinstance(message, list) else [message]
        answers = []
        for m in batch:
            found = _offline(m, str(refused))
            if found is not None:
                answers.append(found)
        answer = (answers if isinstance(message, list) else answers[0]) if answers else None
    except ValueError:
        asked = message.get("id") if isinstance(message, dict) else None
        wrong = "Actuator answered with something that is not JSON."
        answer = reply(asked, error=(-32603, wrong))
    return None if answer is None else json.dumps(answer, separators=(",", ":")).encode()


def run(args: argparse.Namespace | None = None) -> int:
    bridge = Bridge()
    out = sys.stdout.buffer
    writing = threading.Lock()

    def answer(line: bytes) -> None:
        written = handle(bridge, line)
        if written is not None:
            with writing:
                out.write(written + b"\n")
                out.flush()

    for line in filter(None, map(bytes.strip, sys.stdin.buffer)):
        threading.Thread(target=answer, args=(line,), name="actuator-mcp").start()
    return 0
