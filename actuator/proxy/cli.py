"""Pure-Python CLI dispatcher for ``actuator proxy {start|status|export|inspect}``.

Zero third-party imports at module import time. ``starlette`` / ``uvicorn`` / ``httpx``
are loaded only when ``actuator proxy start`` launches the HTTP server.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.proxy.redact import redact_text, redact_url
from actuator.proxy.server import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    CaptureProxyServer,
)
from actuator.proxy.store import DEFAULT_ACL_SCOPE, ProxyStore

__all__ = [
    "COMMAND",
    "DEFAULT_DB_PATH",
    "HELP",
    "add_arguments",
    "add_proxy_subparser",
    "format_env_snippets",
    "main",
    "mask_token",
    "run",
]

COMMAND = "proxy"
HELP = "run a local capture proxy to record agent sessions across OpenAI, Anthropic, and Google"
DEFAULT_DB_PATH = Path.home() / ".actuator" / "proxy" / "captures.sqlite"


def mask_token(token: str) -> str:
    """Mask a bearer/HMAC proxy token for non-TTY or default terminal output."""
    if not token:
        return "<none>"
    if len(token) <= 10:
        return "*" * len(token)
    prefix = token[:7] if token.startswith("sk-act-") else token[:4]
    return f"{prefix}****...{token[-4:]}"


def format_env_snippets(
    *,
    base_url: str,
    token: str,
    db_path: Path,
    acl_scope: str,
    weight_eligible: bool,
    show_token: bool = False,
    is_tty: bool | None = None,
    guard_enabled: bool = False,
) -> str:
    """Format plain-English copy-paste environment snippets with TTY-gated token visibility."""
    tty = sys.stdout.isatty() if is_tty is None else bool(is_tty)
    reveal = bool(show_token and tty)
    displayed_token = token if reveal else "<your-proxy-token>"
    token_line = (
        token
        if reveal
        else (
            f"{mask_token(token)} (hidden; re-run with --show-token in an interactive TTY to print)"
            if not show_token
            else f"{mask_token(token)} (hidden because stdout is not an interactive TTY)"
        )
    )
    clean_base = base_url.rstrip("/")
    lines = [
        f"Actuator capture proxy listening on {clean_base}",
        f"Capture store: {db_path} (acl_scope={acl_scope}, weight_eligible={weight_eligible})",
        f"Tool-call guard: {'enabled (fail-closed)' if guard_enabled else 'off'}",
        f"Proxy token: {token_line}",
        "",
        "Point your coding agent at the proxy:",
        f'  export OPENAI_BASE_URL="{clean_base}/v1"',
        f'  export OPENAI_API_KEY="{displayed_token}"',
        f'  export ANTHROPIC_BASE_URL="{clean_base}"',
        f'  export ANTHROPIC_API_KEY="{displayed_token}"',
        f'  export GOOGLE_GEMINI_BASE_URL="{clean_base}"',
        f'  export GEMINI_API_KEY="{displayed_token}"',
    ]
    return "\n".join(lines)


def _add_start_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--upstream",
        default=os.environ.get("ACTUATOR_PROXY_UPSTREAM", "http://127.0.0.1:8000"),
        help="default upstream inference base URL (default: http://127.0.0.1:8000)",
    )
    parser.add_argument(
        "--openai-upstream",
        default=None,
        help="optional dedicated upstream URL for OpenAI chat/responses routes",
    )
    parser.add_argument(
        "--anthropic-upstream",
        default=None,
        help="optional dedicated upstream URL for Anthropic /v1/messages",
    )
    parser.add_argument(
        "--google-upstream",
        default=None,
        help="optional dedicated upstream URL for Google /v1beta/models/... routes",
    )
    parser.add_argument(
        "--upstream-api-key",
        default=os.environ.get("ACTUATOR_UPSTREAM_API_KEY"),
        help="optional API key sent upstream (or set ACTUATOR_UPSTREAM_API_KEY)",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"bind address (default: {DEFAULT_HOST}; non-loopback requires --allow-lan and --token)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"listen port (default: {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--allow-lan",
        action="store_true",
        default=False,
        help="allow binding to a non-loopback address (requires an explicit --token)",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="bearer/HMAC auth token (auto-generated CSPRNG token if omitted on loopback)",
    )
    parser.add_argument(
        "--show-token",
        action="store_true",
        default=False,
        help="print the raw proxy token in startup snippets (only when stdout is an interactive TTY)",
    )
    parser.add_argument(
        "--db",
        default=str(DEFAULT_DB_PATH),
        help=f"SQLite capture database path (default: {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--acl-scope",
        default=DEFAULT_ACL_SCOPE,
        help=f"ACL scope tag: public, org, tenant:<id>, or group:<id> (default: {DEFAULT_ACL_SCOPE})",
    )
    parser.add_argument(
        "--weight-eligible",
        action="store_true",
        default=False,
        help="mark captured turns as eligible for weight training (default: false)",
    )
    parser.add_argument(
        "--inject-token-ids",
        action="store_true",
        default=False,
        help="inject return_token_ids=true and logprobs=true for vLLM OpenAI-chat upstreams",
    )
    parser.add_argument(
        "--raw-content",
        action="store_true",
        default=False,
        help="preserve inline reasoning_content / <think> blocks in captured assistant text",
    )
    parser.add_argument(
        "--guard",
        action="store_true",
        default=False,
        help="enable fail-closed tool-call guard on /v1/chat/completions and /v1/messages",
    )
    parser.add_argument(
        "--guard-plugin",
        action="append",
        default=[],
        metavar="SPEC",
        help="custom guard plugin 'module:factory' or 'file.py:factory' (repeatable)",
    )


def _add_status_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--db",
        default=str(DEFAULT_DB_PATH),
        help=f"SQLite capture database path (default: {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="optional live proxy URL to probe /healthz (e.g. http://127.0.0.1:8787)",
    )
    parser.add_argument("--json", action="store_true", default=False, help="print JSON output")


def _add_export_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--db",
        default=str(DEFAULT_DB_PATH),
        help=f"SQLite capture database path (default: {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="destination file or directory path for exported traces",
    )
    parser.add_argument(
        "--format",
        choices=("jsonl", "atif"),
        default="jsonl",
        help="export format: jsonl or atif (ATIF-v1.7) (default: jsonl)",
    )
    parser.add_argument(
        "--session",
        action="append",
        default=None,
        dest="sessions",
        help="limit export to specific session_id (repeatable)",
    )
    parser.add_argument("--json", action="store_true", default=False, help="print JSON summary")


def _add_inspect_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--db",
        default=str(DEFAULT_DB_PATH),
        help=f"SQLite capture database path (default: {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--session",
        default=None,
        help="inspect turns and DAG lineage for one session_id (omit to list sessions)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="maximum sessions to show when --session is omitted (default: 20)",
    )
    parser.add_argument("--json", action="store_true", default=False, help="print JSON output")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach ``start``, ``status``, ``export``, and ``inspect`` subcommands to ``parser``."""
    sub = parser.add_subparsers(dest="proxy_action", metavar="{start,status,export,inspect}")
    sub.required = True

    _add_start_arguments(
        sub.add_parser("start", help="start the local 4-dialect capture proxy server")
    )
    _add_status_arguments(
        sub.add_parser("status", help="show capture database counts and optional live /healthz")
    )
    _add_export_arguments(
        sub.add_parser("export", help="export captured sessions to JSONL or ATIF-v1.7")
    )
    _add_inspect_arguments(
        sub.add_parser("inspect", help="inspect captured sessions and message-prefix DAG lineage")
    )


def add_proxy_subparser(subparsers: Any) -> argparse.ArgumentParser:
    """Register the ``proxy`` subcommand on a parent argparse subparsers object."""
    parser = subparsers.add_parser(COMMAND, help=HELP)
    add_arguments(parser)
    return parser


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args: Any, **_kwargs: Any) -> Any:
        return None


def _probe_healthz(base_url: str, timeout_s: float = 3.0) -> dict[str, Any]:
    cleaned = str(base_url).strip().rstrip("/")
    health_url = f"{cleaned}/healthz"
    req = urllib.request.Request(health_url, method="GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            raw = resp.read(65536).decode("utf-8", errors="replace")
            payload = json.loads(raw)
            return {
                "reachable": True,
                "status_code": int(resp.status),
                "ok": bool(payload.get("ok", False)),
                "paused": bool(payload.get("paused", False)),
                "in_flight": int(payload.get("in_flight", 0)),
            }
    except (urllib.error.URLError, ValueError, OSError) as exc:
        return {
            "reachable": False,
            "error": redact_text(redact_url(str(exc))),
        }


def _cmd_start(args: argparse.Namespace) -> int:
    dialect_upstreams: dict[str, str] = {}
    if args.openai_upstream:
        dialect_upstreams["openai"] = args.openai_upstream
    if args.anthropic_upstream:
        dialect_upstreams["anthropic"] = args.anthropic_upstream
    if args.google_upstream:
        dialect_upstreams["google"] = args.google_upstream

    server = CaptureProxyServer(
        args.upstream,
        db_path=args.db,
        host=args.host,
        port=args.port,
        allow_lan=bool(args.allow_lan),
        auth_token=args.token,
        upstream_api_key=args.upstream_api_key,
        dialect_upstreams=dialect_upstreams or None,
        acl_scope=args.acl_scope,
        weight_eligible=bool(args.weight_eligible),
        inject_token_ids=bool(args.inject_token_ids),
        use_raw_content=bool(args.raw_content),
        guard_enabled=bool(args.guard),
        guard_plugins=list(args.guard_plugin or []),
    )
    def _print_banner(bound_url: str) -> None:
        banner = format_env_snippets(
            base_url=bound_url,
            token=server.auth.bearer_token,
            db_path=server.store.db_path,
            acl_scope=server.acl_scope,
            weight_eligible=server.weight_eligible,
            show_token=bool(args.show_token),
            guard_enabled=server.guard_enabled,
        )
        print(banner, flush=True)

    try:
        server.serve_forever(on_listening=_print_banner)
    except KeyboardInterrupt:
        pass
    except OSError as exc:
        raise ActuatorRefusal(
            f"Failed to bind capture proxy on {server.host}:{args.port}: {exc}",
            code="refused",
            facts={"host": server.host, "port": args.port},
        ) from exc
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    db_path = Path(args.db).expanduser()
    exists = db_path.exists()
    result: dict[str, Any] = {
        "db_path": str(db_path),
        "db_exists": exists,
    }
    if exists:
        store = ProxyStore.open_readonly(db_path)
        result["store"] = store.stats()
    if args.url:
        result["live"] = _probe_healthz(args.url)

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    print(f"Capture DB: {db_path} ({'present' if exists else 'not created yet'})")
    if exists:
        st = result["store"]
        print(
            f"  Sessions: {st['sessions_count']} | Turns: {st['turns_count']} | "
            f"Redacted turns: {st['redacted_turns_count']}"
        )
    if args.url:
        live = result["live"]
        if live.get("reachable"):
            print(
                f"Live proxy ({redact_url(args.url)}): ok={live['ok']} "
                f"paused={live['paused']} in_flight={live['in_flight']}"
            )
        else:
            print(f"Live proxy ({redact_url(args.url)}): unreachable ({live.get('error', '')})")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    db_path = Path(args.db).expanduser()
    if not db_path.exists():
        raise ActuatorRefusal(
            f"Capture database does not exist: {db_path}",
            code="refused",
            facts={"db_path": str(db_path)},
        )
    store = ProxyStore.open_readonly(db_path)
    if args.format == "atif":
        summary = store.export_atif(args.out, session_ids=args.sessions)
    else:
        summary = store.export_jsonl(args.out, session_ids=args.sessions)

    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    print(
        f"Exported {summary['turns']} turn(s) across {summary['sessions']} session(s) "
        f"to {summary['path']} ({summary['format']})"
    )
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    db_path = Path(args.db).expanduser()
    if not db_path.exists():
        raise ActuatorRefusal(
            f"Capture database does not exist: {db_path}",
            code="refused",
            facts={"db_path": str(db_path)},
        )
    store = ProxyStore.open_readonly(db_path)

    if args.session:
        turns = store.get_session_turns(args.session)
        if args.json:
            print(json.dumps({"session_id": args.session, "turns": turns}, indent=2, ensure_ascii=False))
            return 0
        print(f"Session {args.session}: {len(turns)} turn(s)")
        for t in turns:
            parent = t["parent_turn_id"] or "root"
            has_tids = t["prompt_token_ids"] is not None or t["completion_token_ids"] is not None
            print(
                f"  #{t['seq']} {t['turn_id']} <- {parent} | {t['dialect']} {t['model'] or '-'} "
                f"| HTTP {t['status_code']} | redacted={t['raw_redacted_count']} "
                f"| token_ids={'yes' if has_tids else 'no'} | {t['latency_ms']:.1f}ms"
            )
        return 0

    sessions = store.query_sessions(limit=max(1, int(args.limit)))
    if args.json:
        print(json.dumps({"sessions": sessions}, indent=2, ensure_ascii=False))
        return 0
    if not sessions:
        print(f"No sessions recorded in {db_path}")
        return 0
    for s in sessions:
        print(
            f"{s['session_id']} | turns={s['turn_count']} | redacted={s['redacted_turns']} "
            f"| acl={s['acl_scope']} | weight_eligible={s['weight_eligible']} "
            f"| {s['dialect'] or '-'} {s['model'] or '-'}"
        )
    return 0


def run(args: argparse.Namespace) -> int:
    """Execute a parsed ``actuator proxy`` command."""
    action = getattr(args, "proxy_action", None)
    if action == "start":
        return _cmd_start(args)
    if action == "status":
        return _cmd_status(args)
    if action == "export":
        return _cmd_export(args)
    if action == "inspect":
        return _cmd_inspect(args)
    raise ActuatorRefusal(f"Unknown proxy action: {action!r}", code="refused")


def build_parser() -> argparse.ArgumentParser:
    """Build a standalone parser for ``python -m actuator.proxy.cli``."""
    parser = argparse.ArgumentParser(prog="actuator proxy", description=HELP)
    add_arguments(parser)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Standalone CLI entry point returning standard Actuator exit codes (0 ok, 2 refusal)."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return run(args)
    except ActuatorRefusal as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
