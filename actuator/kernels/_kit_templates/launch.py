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


def verify_manifest(kit: Path) -> list[str]:
    manifest = kit / "manifest.json"
    if not manifest.is_file():
        return ["missing manifest.json"]
    problems = []
    for rel, sealed in sorted((json.loads(manifest.read_text("utf-8")).get("files") or {}).items()):
        path = kit / rel
        if not path.is_file() or path.is_symlink():
            problems.append(f"missing or symlink file: {rel}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != sealed.get("sha256"):
            problems.append(f"SHA256 mismatch for {rel}")
    return problems


def _refused(message: str) -> int:
    print(f"Refused: {message}", file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Launch serving runtime with a verified serving-kit")
    ap.add_argument("--mode", default=None)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--extra-flag", action="append", default=[])
    args = ap.parse_args(argv)
    kit = Path(__file__).resolve().parent.parent
    problems = verify_manifest(kit)
    if problems:
        print(json.dumps({"ok": False, "problems": problems}, indent=2), file=sys.stderr)
        return 2
    doc = json.loads((kit / "modes.json").read_text("utf-8"))
    name = args.mode or doc["default_mode"]
    mode = next((m for m in doc["modes"] if m["name"] == name), {})
    if not mode.get("measured"):
        return _refused(f"serving mode {name!r} is unknown or unmeasured")
    flags = mode["vllm_flags"]
    unmeasured = [flag for flag in args.extra_flag if flag not in flags]
    if unmeasured:
        return _refused(f"unmeasured flag(s) {unmeasured!r} not in mode {name!r}")
    command = [mode["runtime"], "serve", args.model, *flags]
    plugins = importlib.metadata.entry_points(group="vllm.general_plugins")
    installed = "actuator_kernel_kit" in plugins.names
    if args.dry_run:
        plan = {"ok": True, "mode": name, "command": command, "plugin_installed": installed}
        print(json.dumps({**plan, "plugin_package_dir": str(kit / "vllm")}, indent=2))
        return 0
    if not installed:
        install = f"pip install --no-build-isolation --no-deps -e {kit / 'vllm'}"
        return _refused(f"install plugin first: {install}")
    env = {**os.environ, **mode["env"], "ACTUATOR_KERNEL_KIT_DIR": str(kit)}
    return subprocess.call(command, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
