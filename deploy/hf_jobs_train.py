# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "actuator-train[cuda]",
# ]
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
    train_args: list[str] = []
    out_dir = ""
    push_repo = ""
    push_public = False

    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--push-repo":
            if i + 1 >= len(argv):
                raise SystemExit("error: --push-repo requires OWNER/REPO")
            push_repo = argv[i + 1]
            i += 2
            continue
        if arg.startswith("--push-repo="):
            push_repo = arg.split("=", 1)[1]
            i += 1
            continue
        if arg == "--push-public":
            push_public = True
            i += 1
            continue
        if arg == "--out" and i + 1 < len(argv):
            out_dir = argv[i + 1]
            train_args.extend([arg, out_dir])
            i += 2
            continue
        if arg.startswith("--out="):
            out_dir = arg.split("=", 1)[1]
            train_args.append(arg)
            i += 1
            continue
        train_args.append(arg)
        i += 1

    if not out_dir:
        out_dir = DEFAULT_OUT_DIR
        train_args.extend(["--out", out_dir])

    return train_args, out_dir, push_repo, push_public


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw or raw in (["-h"], ["--help"]):
        print(__doc__ or "")
        if shutil.which("actuator") is None:
            return 0
        return subprocess.run(["actuator", "train", "--help"], check=False).returncode

    train_args, out_dir, push_repo, push_public = _parse_wrapper_args(raw)
    is_dry_run = "--dry-run" in train_args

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
