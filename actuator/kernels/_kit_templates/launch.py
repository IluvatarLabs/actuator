"""Preflight-checked vLLM launcher for an Actuator serving-kit."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path

_DTYPE_MAP = {
    "fp16": "float16",
    "float16": "float16",
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "fp32": "float32",
    "float32": "float32",
}


def _normalize_flags(flags: list[str]) -> list[str]:
    out: list[str] = []
    idx = 0
    while idx < len(flags):
        tok = str(flags[idx])
        if tok == "--dtype" and idx + 1 < len(flags):
            val = str(flags[idx + 1]).strip().lower()
            out.extend(["--dtype", _DTYPE_MAP.get(val, val)])
            idx += 2
        elif tok.startswith("--dtype="):
            val = tok.split("=", 1)[1].strip().lower()
            out.append(f"--dtype={_DTYPE_MAP.get(val, val)}")
            idx += 1
        else:
            out.append(tok)
            idx += 1
    return out


def _verify_manifest(kit_root: Path) -> tuple[bool, list[str]]:
    manifest_path = kit_root / "manifest.json"
    if not manifest_path.is_file():
        return False, ["missing manifest.json"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    problems: list[str] = []
    for rel, meta in sorted((manifest.get("files") or {}).items()):
        p = kit_root / rel
        if not p.is_file() or p.is_symlink():
            problems.append(f"missing or symlink file: {rel}")
        elif hashlib.sha256(p.read_bytes()).hexdigest() != meta.get("sha256"):
            problems.append(f"SHA256 mismatch for {rel}")
    return (not problems), problems


def _plugin_entry_point_installed() -> bool:
    eps = importlib.metadata.entry_points(group="vllm.general_plugins")
    return any(ep.name == "actuator_kernel_kit" for ep in eps)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Launch serving runtime with a verified serving-kit"
    )
    parser.add_argument("--mode", default=None, help="Measured mode name from modes.json")
    parser.add_argument("--model", required=True, help="Model ID or local path")
    parser.add_argument("--dry-run", action="store_true", help="Run preflight checks only")
    parser.add_argument("--extra-flag", action="append", default=[], help="Additional runtime flag")
    args = parser.parse_args(argv)

    kit_root = Path(__file__).resolve().parent.parent
    ok, problems = _verify_manifest(kit_root)
    if not ok:
        print(json.dumps({"ok": False, "problems": problems}, indent=2), file=sys.stderr)
        return 2

    modes_doc = json.loads((kit_root / "modes.json").read_text(encoding="utf-8"))
    modes = {m["name"]: m for m in modes_doc.get("modes", [])}
    mode_name = args.mode or modes_doc.get("default_mode")
    if mode_name not in modes or not modes[mode_name].get("measured"):
        print(f"Refused: serving mode {mode_name!r} is unknown or unmeasured", file=sys.stderr)
        return 2
    mode = modes[mode_name]
    flags = _normalize_flags(list(mode.get("vllm_flags") or []))
    unmeasured = [f for f in args.extra_flag if f not in set(flags)]
    if unmeasured:
        print(
            f"Refused: unmeasured flag combination {unmeasured!r} not in mode {mode_name!r}",
            file=sys.stderr,
        )
        return 2

    runtime_bin = str(mode.get("runtime") or "vllm")
    cmd = [runtime_bin, "serve", args.model, *flags]
    env = dict(os.environ)
    env.update({str(k): str(v) for k, v in (mode.get("env") or {}).items()})
    env["ACTUATOR_KERNEL_KIT_DIR"] = str(kit_root)
    env.setdefault("VLLM_PLUGINS", "actuator_kernel_kit")

    if args.dry_run:
        print(
            json.dumps(
                {
                    "ok": True,
                    "mode": mode_name,
                    "command": cmd,
                    "plugin_installed": _plugin_entry_point_installed(),
                    "plugin_package_dir": str(kit_root / "vllm"),
                },
                indent=2,
            )
        )
        return 0

    if not _plugin_entry_point_installed():
        print(
            f"Refused: vLLM plugin 'actuator_kernel_kit' is not installed. Run:\n"
            f"  pip install --no-build-isolation --no-deps -e {kit_root / 'vllm'}",
            file=sys.stderr,
        )
        return 2
    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
