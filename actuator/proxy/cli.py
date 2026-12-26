"""Pure-Python CLI dispatcher for ``actuator proxy {start|status|export|inspect}``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from actuator.cli._render import add_flags
from actuator.errors import ActuatorRefusal
from actuator.net.http import PostSendHTTPError, pinned_request
from actuator.proxy.redact import redact_text, redact_url
from actuator.proxy.server import DEFAULT_DB_PATH, DEFAULT_HOST, DEFAULT_PORT, CaptureProxyServer
from actuator.proxy.store import DEFAULT_ACL_SCOPE, ProxyStore

COMMAND = "proxy"
HELP = "run a local capture proxy to record agent sessions across OpenAI, Anthropic, and Google"
_ON = {"action": "store_true", "default": False}
_DB = ("--db", f"SQLite capture DB path (default: {DEFAULT_DB_PATH})")
_JSON = ("--json", "print JSON output", _ON)
_LAN = "non-loopback needs --allow-lan and --token"
_PLUGINS = dict(action="append", default=[], metavar="SPEC")
_START_DEFAULTS = {
    "upstream": os.environ.get("ACTUATOR_PROXY_UPSTREAM", "http://127.0.0.1:8000"),
    "upstream_api_key": os.environ.get("ACTUATOR_UPSTREAM_API_KEY"),
    "host": DEFAULT_HOST,
    "port": DEFAULT_PORT,
    "acl_scope": DEFAULT_ACL_SCOPE,
}
_START_FLAGS = (
    ("--upstream", "default upstream inference base URL"),
    ("--openai-upstream", "dedicated upstream URL for OpenAI routes"),
    ("--anthropic-upstream", "dedicated upstream URL for Anthropic /v1/messages"),
    ("--google-upstream", "dedicated upstream URL for Google /v1beta/models/... routes"),
    ("--upstream-api-key", "optional upstream API key"),
    ("--host", f"bind address (default: {DEFAULT_HOST}; {_LAN})"),
    ("--port", f"listen port (default: {DEFAULT_PORT})", {"type": int}),
    ("--allow-lan", "allow binding non-loopback (requires --token)", _ON),
    ("--token", "bearer/HMAC auth token (auto-generated on loopback if omitted)"),
    ("--show-token", "print raw proxy token in startup snippets (TTY only)", _ON),
    _DB,
    ("--acl-scope", f"ACL scope tag (default: {DEFAULT_ACL_SCOPE})"),
    ("--weight-eligible", "mark captured turns eligible for training", _ON),
    ("--inject-token-ids", "inject return_token_ids=true and logprobs=true for vLLM", _ON),
    ("--raw-content", "preserve inline reasoning blocks in captured assistant text", _ON),
    ("--guard", "enable fail-closed tool-call guard", _ON),
    ("--guard-plugin", "custom guard plugin 'module:factory' or 'file.py:factory'", _PLUGINS),
)
_STATUS_FLAGS = (_DB, ("--url", "optional live proxy URL to probe /healthz"), _JSON)
_EXPORT_FLAGS = (
    _DB,
    ("--out", "destination file or directory path for exported traces", {"required": True}),
    ("--format", "export format (default: jsonl)", {"choices": ("jsonl", "atif")}),
    ("--session", "limit export to session_id", {"action": "append", "dest": "sessions"}),
    ("--json", "print JSON summary", _ON),
)
_INSPECT_FLAGS = (
    _DB,
    ("--session", "inspect turns and DAG lineage for one session_id"),
    ("--limit", "maximum sessions to show (default: 20)", {"type": int, "default": 20}),
    _JSON,
)
_ACTIONS = (
    ("start", "start the local 4-dialect capture proxy server", _START_FLAGS),
    ("status", "show capture database counts and optional live /healthz", _STATUS_FLAGS),
    ("export", "export captured sessions to JSONL or ATIF-v1.7", _EXPORT_FLAGS),
    ("inspect", "inspect captured sessions and message-prefix DAG lineage", _INSPECT_FLAGS),
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="proxy_action", metavar="{start,status,export,inspect}")
    sub.required = True
    for name, text, flags in _ACTIONS:
        action = sub.add_parser(name, help=text)
        add_flags(action, flags)
        own = {"start": _START_DEFAULTS, "export": {"format": "jsonl"}}.get(name, {})
        action.set_defaults(db=str(DEFAULT_DB_PATH), **own)


def _startup_text(server: CaptureProxyServer, url: str, *, show_token: bool) -> str:
    """Copy-paste settings for an agent; the token itself is only ever printed to a terminal."""
    token = server.auth.bearer_token
    reveal = show_token and sys.stdout.isatty()
    prefix = token[:7] if token.startswith("sk-act-") else token[:4]
    masked = f"{prefix}****...{token[-4:]}" if len(token) > 10 else "*" * len(token)
    why = "hidden; re-run with --show-token in an interactive TTY to print"
    if show_token:
        why = "hidden because stdout is not an interactive TTY"
    shown = token if reveal else "<your-proxy-token>"
    guard = "enabled (fail-closed)" if server.guard is not None else "off"
    return (
        f"Actuator capture proxy listening on {url}\n"
        f"Capture store: {server.store.db_path} (acl_scope={server.acl_scope}, "
        f"weight_eligible={server.weight_eligible})\n"
        f"Tool-call guard: {guard}\n"
        f"Proxy token: {token if reveal else f'{masked} ({why})'}\n"
        "\nPoint your coding agent at the proxy:\n"
        f'  export OPENAI_BASE_URL="{url}/v1"\n'
        f'  export OPENAI_API_KEY="{shown}"\n'
        f'  export ANTHROPIC_BASE_URL="{url}"\n'
        f'  export ANTHROPIC_API_KEY="{shown}"\n'
        f'  export GOOGLE_GEMINI_BASE_URL="{url}"\n'
        f'  export GEMINI_API_KEY="{shown}"'
    )


def _start(args: argparse.Namespace) -> None:
    guard = None
    if args.guard:
        from actuator.harness.guard_proxy import ToolCallGuard

        guard = ToolCallGuard(plugins=args.guard_plugin or ())
    same = ("host", "port", "allow_lan", "upstream_api_key", "acl_scope", "weight_eligible")
    vendors = ("openai", "anthropic", "google")
    server = CaptureProxyServer(
        args.upstream,
        db_path=args.db,
        auth_token=args.token,
        dialect_upstreams={name: getattr(args, f"{name}_upstream") for name in vendors},
        inject_token_ids=args.inject_token_ids,
        use_raw_content=args.raw_content,
        guard=guard,
        **{name: getattr(args, name) for name in same},
    )

    def on_listening(url: str) -> None:
        print(_startup_text(server, url, show_token=args.show_token), flush=True)

    try:
        server.serve_forever(on_listening=on_listening)
    except KeyboardInterrupt:
        pass
    except OSError as exc:
        raise ActuatorRefusal(f"Failed to bind proxy on {server.host}:{args.port}: {exc}") from exc


def _probe_healthz(base_url: str) -> dict[str, Any]:
    url = f"{base_url.strip().rstrip('/')}/healthz"
    try:
        reply = pinned_request(
            "GET", url, timeout=3.0, max_bytes=65536, allow_loopback=True, allow_private=True
        )
        body = json.loads(reply.text())
        return {
            "reachable": True,
            "status_code": int(reply.status),
            "ok": bool(body.get("ok")),
            "paused": bool(body.get("paused")),
            "in_flight": int(body.get("in_flight", 0)),
        }
    except (ActuatorRefusal, PostSendHTTPError, TimeoutError, ValueError, OSError) as exc:
        return {"reachable": False, "error": redact_text(redact_url(str(exc)))}


def _status(args: argparse.Namespace) -> tuple[dict[str, Any], str]:
    db = Path(args.db).expanduser()
    out: dict[str, Any] = {"db_path": str(db), "db_exists": db.exists()}
    lines = [f"Capture DB: {db} ({'present' if db.exists() else 'not created yet'})"]
    if db.exists():
        out["store"] = ProxyStore.open_readonly(db).stats()
        lines.append(
            "  Sessions: {sessions_count} | Turns: {turns_count} | "
            "Redacted turns: {redacted_turns_count}".format(**out["store"])
        )
    if args.url:
        live = out["live"] = _probe_healthz(args.url)
        state = f"unreachable ({live.get('error')})"
        if live["reachable"]:
            state = "ok={ok} paused={paused} in_flight={in_flight}".format(**live)
        lines.append(f"Live proxy ({redact_url(args.url)}): {state}")
    return out, "\n".join(lines)


def _open_db(raw: str) -> ProxyStore:
    path = Path(raw).expanduser()
    if not path.exists():
        raise ActuatorRefusal(f"Capture database does not exist: {path}")
    return ProxyStore.open_readonly(path)


def _export(args: argparse.Namespace) -> tuple[dict[str, Any], str]:
    store = _open_db(args.db)
    write = store.export_atif if args.format == "atif" else store.export_jsonl
    try:
        out = write(args.out, session_ids=args.sessions)
    except ValueError as exc:
        raise ActuatorRefusal(str(exc)) from None
    text = "Exported {turns} turn(s) across {sessions} session(s) to {path} ({format})"
    return out, text.format(**out)


def _inspect(args: argparse.Namespace) -> tuple[dict[str, Any], str]:
    store = _open_db(args.db)
    if args.session:
        turns = store.get_session_turns(args.session)
        lines = [f"Session {args.session}: {len(turns)} turn(s)"]
        for t in turns:
            has_ids = "yes" if t["prompt_token_ids"] or t["completion_token_ids"] else "no"
            lines.append(
                f"  #{t['seq']} {t['turn_id']} <- {t['parent_turn_id'] or 'root'} | "
                f"{t['dialect']} {t['model'] or '-'} | HTTP {t['status_code']} | "
                f"redacted={t['raw_redacted_count']} | token_ids={has_ids} | "
                f"{t['latency_ms']:.1f}ms"
            )
        return {"session_id": args.session, "turns": turns}, "\n".join(lines)
    sessions = store.query_sessions(limit=args.limit)
    lines = [
        f"{s['session_id']} | turns={s['turn_count']} | redacted={s['redacted_turns']} | "
        f"acl={s['acl_scope']} | weight_eligible={s['weight_eligible']} | "
        f"{s['dialect'] or '-'} {s['model'] or '-'}"
        for s in sessions
    ]
    return {"sessions": sessions}, "\n".join(lines) or f"No sessions recorded in {store.db_path}"


def run(args: argparse.Namespace) -> int:
    if args.proxy_action == "start":
        _start(args)
        return 0
    report = {"status": _status, "export": _export, "inspect": _inspect}[args.proxy_action]
    data, text = report(args)
    print(json.dumps(data, indent=2, ensure_ascii=False) if args.json else text)
    return 0
