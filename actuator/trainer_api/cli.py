"""CLI surface for ``actuator trainer-api serve``.

Exposes :func:`add_trainer_api_subparser` and :func:`run_trainer_api_cli` (alongside
``COMMAND``, ``HELP``, ``add_arguments``, and ``run``) so ``actuator/cli/_main.py``
wires ``actuator trainer-api`` with zero top-level ``torch`` / ``starlette`` / ``uvicorn`` imports.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.trainer_api.server import DEFAULT_HOST, DEFAULT_PORT, TrainerApiServer

__all__ = [
    "COMMAND",
    "HELP",
    "add_arguments",
    "add_trainer_api_subparser",
    "mask_token",
    "run",
    "run_trainer_api_cli",
]

COMMAND = "trainer-api"
HELP = "run the interactive two-lane Trainer API server (train + sample)"


def mask_token(token: str | None) -> str:
    """Mask an API bearer token for terminal startup output."""
    if not token:
        return "<none>"
    if len(token) <= 8:
        return "*" * len(token)
    return f"{token[:4]}****...{token[-4:]}"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach the ``serve`` subcommand to ``actuator trainer-api``."""
    sub = parser.add_subparsers(dest="trainer_api_action", metavar="ACTION")

    p_serve = sub.add_parser(
        "serve",
        help="start the two-lane interactive Trainer API HTTP server",
    )
    p_serve.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"bind address (default: {DEFAULT_HOST}; non-loopback requires --token)",
    )
    p_serve.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"listen port (default: {DEFAULT_PORT})",
    )
    p_serve.add_argument(
        "--token",
        default=os.environ.get("ACTUATOR_TRAINER_API_TOKEN"),
        help=(
            "bearer API token (required for non-loopback binds; when omitted on loopback, "
            "a random ephemeral bearer token is generated automatically; or set ACTUATOR_TRAINER_API_TOKEN)"
        ),
    )
    p_serve.add_argument(
        "--allow-unauthenticated-loopback",
        action="store_true",
        default=False,
        help="explicitly disable bearer token auth on loopback binds (off by default)",
    )
    p_serve.add_argument(
        "--allowed-hosts",
        default=None,
        help=(
            "optional comma-separated list of allowed HTTP Host headers "
            "(default: loopback-only on loopback binds; any valid Host on 0.0.0.0/:: with bearer token)"
        ),
    )
    p_serve.add_argument(
        "--backend",
        default="torch",
        choices=("torch", "mock"),
        help="default trainer backend for new sessions (default: torch)",
    )
    p_serve.add_argument(
        "--max-cost-usd",
        type=float,
        default=None,
        help="optional default USD spend cap enforced via SpendLedger (optim_step/save_state/export always allowed)",
    )
    p_serve.add_argument(
        "--gpu-hourly-usd",
        type=float,
        default=None,
        help="optional GPU hourly USD rate for SpendLedger accounting",
    )
    p_serve.add_argument(
        "--work-dir",
        default=None,
        metavar="DIR",
        help="optional directory for session snapshots and spend ledgers",
    )
    p_serve.add_argument(
        "--drain-timeout",
        type=float,
        default=30.0,
        help="seconds to wait for in-flight requests during graceful drain (default: 30)",
    )
    p_serve.add_argument(
        "--log-level",
        default="warning",
        choices=("critical", "error", "warning", "info", "debug"),
        help="uvicorn log level (default: warning)",
    )


def add_trainer_api_subparser(subparsers: Any) -> argparse.ArgumentParser:
    """Register ``actuator trainer-api`` on a parent argparse subparsers object."""
    parser = subparsers.add_parser(COMMAND, help=HELP)
    add_arguments(parser)
    parser.set_defaults(_handler=run_trainer_api_cli)
    return parser


def _cmd_serve(args: argparse.Namespace) -> int:
    raw_allowed = getattr(args, "allowed_hosts", None)
    allowed_hosts = (
        tuple(h.strip() for h in str(raw_allowed).split(",") if h.strip())
        if raw_allowed is not None and str(raw_allowed).strip()
        else None
    )
    server = TrainerApiServer(
        host=args.host,
        port=int(args.port),
        api_token=args.token,
        allow_unauthenticated_loopback=bool(getattr(args, "allow_unauthenticated_loopback", False)),
        allowed_hosts=allowed_hosts,
        default_backend=args.backend,
        default_max_cost_usd=args.max_cost_usd,
        default_gpu_hourly_usd=args.gpu_hourly_usd,
        work_dir=args.work_dir,
        drain_timeout_s=float(args.drain_timeout),
    )

    def _on_signal(_signum: int, _frame: Any) -> None:
        if server._uvicorn_server is not None:
            server._uvicorn_server.should_exit = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _on_signal)
        except (ValueError, OSError):
            pass

    if not server.auth_required:
        token_display = "<loopback-open>"
    elif server.token_autogenerated:
        token_display = f"{server.api_token} (auto-generated loopback token)"
    else:
        token_display = mask_token(server.api_token)
    print(
        f"Actuator Trainer API listening on http://{server.host}:{server.port} "
        f"(backend={server.default_backend}, auth={token_display})",
        file=sys.stderr,
        flush=True,
    )
    server.serve_forever(log_level=args.log_level)
    return 0


def run_trainer_api_cli(args: argparse.Namespace) -> int:
    """Dispatch ``actuator trainer-api <action>``."""
    action = getattr(args, "trainer_api_action", None)
    if action == "serve":
        return _cmd_serve(args)
    raise ActuatorRefusal("Specify a trainer-api action: `actuator trainer-api serve`.")


def run(args: argparse.Namespace) -> int:
    """Alias matching Actuator's subcommand module convention."""
    return run_trainer_api_cli(args)
