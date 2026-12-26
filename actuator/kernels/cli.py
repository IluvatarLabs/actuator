"""CLI surface for ``actuator kernel-opt`` (``profile | bench | optimize | export-kit``)."""

from __future__ import annotations

import argparse
import sys
import tempfile
from dataclasses import fields
from pathlib import Path
from typing import Any

from actuator.doors import add_flags
from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_text
from actuator.kernels.run import KernelOptOptions, run
from actuator.kernels.run import resolve_kernel_backend as resolve_kernel_backend

COMMAND = "kernel-opt"
HELP = (
    "profile hotspots, run env:kernel-bench, optimize GPU kernels, and export verified serving-kits"
)
_FILE = {"metavar": "FILE"}
_DIR = {"metavar": "DIR"}
_ISOLATION = ("--isolation", {"choices": ("auto", "docker_gpu", "subprocess_local")})
_BACKEND = ("--backend", {"choices": ("auto", "cuda_torch", "mlx_metal")})
_EXTRA = {"dest": "extra_flag", "metavar": "EXTRA_FLAG", "action": "append", "default": []}
# Each action's summary and flags; defaults and types are those of KernelOptOptions.
_ACTIONS: dict[str, tuple[str, tuple[Any, ...]]] = {
    "profile": (
        "profile model hotspots with Amdahl tiers or proxy shapes",
        (
            ("--model", {"help": "Model ID or checkpoint path"}),
            ("--proxy-log", _FILE),
            ("--events-json", _FILE),
            *("--hidden-size", "--num-heads", "--head-dim", "--seq-len", "--roofline", "--device"),
            ("--out", _FILE),
        ),
    ),
    "bench": (
        "inspect or evaluate the 15-family env:kernel-bench suite",
        (
            "--families",
            ("--list", {"dest": "list_tasks", "action": "store_true"}),
            ("--candidates-dir", _DIR),
            _ISOLATION,
            _BACKEND,
            "--quick",
            ("--out", _FILE),
        ),
    ),
    "optimize": (
        "run multi-fork kernel synthesis + deterministic knob autotune",
        (
            ("--op-family", {"required": True, "default": None}),
            ("--candidate", _FILE),
            *("--model-sha", "--gpu-arch", "--driver-ver"),
            ("--out", {"required": True, **_DIR}),
            *("--max-seconds", "--num-forks", "--shape-index", "--proposer-model"),
            _ISOLATION,
            _BACKEND,
            *("--negative-control", "--roofline"),
            ("--parity-receipt", _FILE),
        ),
    ),
    "export-kit": (
        "build, verify, or dry-run preflight a GPU kernel serving-kit",
        (
            "source",
            ("--out", _DIR),
            *("--dry-run", "--mode"),
            ("--extra-flag", _EXTRA),
            ("--gpu-arch", {"default": None}),
            ("--parity-receipt", _FILE),
        ),
    ),
}


def add_kernel_opt_subparser(subparsers: Any) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(COMMAND, help=HELP)
    actions = parser.add_subparsers(dest="kernel_opt_action", metavar="ACTION")
    for name, (summary, listed) in _ACTIONS.items():
        specs = [(f, None, {}) if isinstance(f, str) else (f[0], None, f[1]) for f in listed]
        add_flags(actions.add_parser(name, help=summary), specs, KernelOptOptions)
    parser.set_defaults(_handler=run_kernel_opt_cli)
    return parser


def _options(args: argparse.Namespace) -> KernelOptOptions:
    given = vars(args)
    raw = {f.name: given[f.name] for f in fields(KernelOptOptions) if f.name in given}
    if isinstance(raw.get("families"), str):
        raw["families"] = tuple(f.strip() for f in raw["families"].split(",") if f.strip()) or None
    raw["extra_flags"] = tuple(given.get("extra_flag") or ())
    return KernelOptOptions(**raw, action=given.get("kernel_opt_action") or "")


def run_kernel_opt_cli(args: argparse.Namespace) -> int:
    """Dispatch ``actuator kernel-opt <action>``: print the action's document, return its code."""
    opts = _options(args)
    out = Path(args.out).expanduser() if getattr(args, "out", None) else None
    if opts.action == "optimize" or (opts.action == "export-kit" and not opts.dry_run):
        if out is None:
            raise ActuatorRefusal(
                "`actuator kernel-opt export-kit` requires --out DIR unless --dry-run is set."
            )
        res = run(opts, out)
        if "result" in res.files:
            print(res.files["result"].read_text(encoding="utf-8"), end="")
        return int(res.facts["exit_code"])
    out = None if opts.dry_run else out
    with tempfile.TemporaryDirectory(prefix="actuator-kernel-opt-") as tmp:
        res = run(opts, out if out is not None and out.is_dir() else Path(tmp))
        text = res.files["result"].read_text(encoding="utf-8")
    if out is not None and not out.is_dir():
        atomic_write_text(out, text)
    code = int(res.facts["exit_code"])
    print(text, end="", file=sys.stderr if "kit_verification_failed" in res.facts else sys.stdout)
    if opts.action == "profile" and code != 0:
        print(
            "Error: kernel-opt profile measured 0 hotspots. Pass --model <id> or --events-json <file>.",
            file=sys.stderr,
        )
    return code
