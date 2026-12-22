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

Examples:
    hf jobs uv run --flavor a10g-small --secrets HF_TOKEN -- \\
        deploy/hf_jobs_train.py \\
        example:tiny-sft --model Qwen/Qwen3-4B --fast

    hf jobs uv run --flavor a10g-small --secrets HF_TOKEN -- \\
        deploy/hf_jobs_train.py \\
        --push-repo your-user/qwen3-4b-tuned \\
        example:tiny-sft --model Qwen/Qwen3-4B

All arguments except ``--push-repo`` and ``--push-public`` are forwarded
verbatim to ``actuator train``. If ``--out`` is not supplied, the run writes to
``./actuator-run`` so the script can print the Verdict with ``actuator explain``
and optionally upload the finished model with ``actuator push``.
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


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw or raw in (["-h"], ["--help"]):
        print(__doc__ or "")
        if shutil.which("actuator") is None:
            return 0
        return subprocess.run(["actuator", "train", "--help"], check=False).returncode

    train_args, out_dir, push_repo, push_public = _parse_wrapper_args(raw)
    is_dry_run = "--dry-run" in train_args or "--plan" in train_args

    train_cmd = ["actuator", "train", *train_args]
    print("$", shlex.join(train_cmd), flush=True)
    train_res = subprocess.run(train_cmd, check=False)

    if is_dry_run:
        return train_res.returncode

    run_path = Path(out_dir)
    if run_path.exists():
        explain_cmd = ["actuator", "explain", str(run_path), "--plain"]
        print("\n$", shlex.join(explain_cmd), flush=True)
        subprocess.run(explain_cmd, check=False)

    if train_res.returncode != 0:
        return train_res.returncode

    if push_repo:
        push_cmd = ["actuator", "push", str(run_path), "--repo", push_repo]
        if push_public:
            push_cmd.append("--public")
        print("\n$", shlex.join(push_cmd), flush=True)
        push_res = subprocess.run(push_cmd, check=False)
        return push_res.returncode

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
