# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "actuator-train[cuda]",
#     "torch",
#     "torchvision",
#     "torchao; sys_platform == 'linux' and platform_machine == 'x86_64'",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# torchvision = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# torchao = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux' and platform_machine == 'x86_64'" }]
# ///
"""Run ``actuator train`` on Hugging Face Jobs via ``hf jobs uv run``.

Example:
    hf jobs uv run --flavor a10g-small --secrets HF_TOKEN -- \\
        deploy/hf_jobs_train.py [--push-repo owner/model] [--push-public] \\
        example:tiny-sft --model Qwen/Qwen3-4B --fast

All other flags forward verbatim to ``actuator train`` (default ``--out ./actuator-run``).
"""

from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_OUT_DIR = "./actuator-run"


def _parse_wrapper_args(argv: list[str]) -> tuple[list[str], str, str, bool]:
    """Split wrapper-only push flags from arguments forwarded to ``actuator train``."""
    if argv and argv[0] == "--":
        argv = argv[1:]
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--push-repo", default="")
    parser.add_argument("--push-public", action="store_true")
    parser.add_argument("--out", default="")
    known, train_args = parser.parse_known_args(argv)
    out_dir = known.out or DEFAULT_OUT_DIR
    train_args.extend(["--out", out_dir])
    return train_args, out_dir, known.push_repo, bool(known.push_public)


def _run(cmd: list[str], *, lead_newline: bool = False) -> int:
    prefix = "\n$" if lead_newline else "$"
    print(prefix, shlex.join(cmd), flush=True)
    return subprocess.run(cmd, check=False).returncode


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw or raw in (["-h"], ["--help"]):
        print(__doc__ or "")
        if shutil.which("actuator") is None:
            return 0
        return subprocess.run(["actuator", "train", "--help"], check=False).returncode

    train_args, out_dir, push_repo, push_public = _parse_wrapper_args(raw)
    rc = _run(["actuator", "train", *train_args])
    if "--dry-run" in train_args or "--plan" in train_args:
        return rc

    run_path = Path(out_dir)
    if run_path.exists():
        _run(["actuator", "explain", str(run_path), "--plain"], lead_newline=True)
    if rc != 0 or not push_repo:
        return rc

    push_cmd = ["actuator", "push", str(run_path), "--repo", push_repo]
    if push_public:
        push_cmd.append("--public")
    return _run(push_cmd, lead_newline=True)


if __name__ == "__main__":
    raise SystemExit(main())
