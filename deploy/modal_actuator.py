"""Run Actuator training jobs on Modal GPUs with persistent ``/workspace`` storage.

Usage:
    modal run deploy/modal_actuator.py --data example:tiny-sft --model Qwen/Qwen3-4B --gpu A10G
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import modal

WORKSPACE_DIR = "/workspace"
VOLUME_NAME = "actuator-workspace"
DEFAULT_GPU = "A10G"
DEFAULT_TIMEOUT = 3600
TORCH_BACKEND = os.environ.get("UV_TORCH_BACKEND", "cu126")
ACTUATOR_EXTRAS = os.environ.get("ACTUATOR_EXTRAS", "cuda,documents")

app = modal.App("actuator-train")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("g++", "gcc", "libc6-dev", "libgomp1", "git", "curl", "ca-certificates")
    .uv_pip_install(
        f"actuator-train[{ACTUATOR_EXTRAS}]", extra_options=f"--torch-backend={TORCH_BACKEND}"
    )
    .env(
        {
            "DO_NOT_TRACK": "1",
            "HF_HOME": f"{WORKSPACE_DIR}/.cache/huggingface",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "XDG_CACHE_HOME": f"{WORKSPACE_DIR}/.cache",
            "UV_CACHE_DIR": f"{WORKSPACE_DIR}/.cache/uv",
            "TRITON_CACHE_DIR": f"{WORKSPACE_DIR}/.cache/triton",
            "TORCHINDUCTOR_CACHE_DIR": f"{WORKSPACE_DIR}/.cache/torchinductor",
            "FLASHINFER_WORKSPACE_DIR": f"{WORKSPACE_DIR}/.cache/flashinfer",
            "ACTUATOR_HOME": f"{WORKSPACE_DIR}/runs",
            "PYTHONUNBUFFERED": "1",
        }
    )
)


def resolve_run_dir(out: str, model: str, *, workspace_dir: str = WORKSPACE_DIR) -> Path:
    """Resolve ``--out`` under ``workspace_dir``; exit 2 if it escapes the persisted volume."""
    workspace_root = Path(workspace_dir).resolve()
    runs_root = workspace_root / "runs"
    if out:
        candidate = Path(out)
        run_dir = (candidate if candidate.is_absolute() else runs_root / candidate).resolve()
        if run_dir == workspace_root or not run_dir.is_relative_to(workspace_root):
            print(
                f"error: --out {out!r} resolves to {run_dir}, outside persistent "
                f"{workspace_root}; pass a relative path or subdirectory under {workspace_root}.",
                file=sys.stderr,
            )
            raise SystemExit(2)
        return run_dir
    safe_model = model.rsplit("/", 1)[-1].replace(":", "-")
    return runs_root / f"modal-{safe_model}-{int(time.time())}"


def _parse_extra_args(extra_args: str) -> list[str]:
    """Split ``--extra-args`` and refuse ``--out`` so volume persistence cannot be bypassed."""
    tokens = shlex.split(extra_args) if extra_args.strip() else []
    if any(tok == "--out" or tok.startswith("--out=") for tok in tokens):
        print(
            f"error: pass --out as a top-level option so outputs stay under {WORKSPACE_DIR}.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return tokens


def _check_gpu_backend(gpu: str, torch_backend: str = TORCH_BACKEND) -> None:
    """Refuse Blackwell GPUs on non-cu130 wheels before booting a billable container."""
    if gpu.strip().lower().startswith("b200") and torch_backend.strip().lower() != "cu130":
        print(
            f"error: Blackwell GPU {gpu!r} requires CUDA 13.0 wheels "
            f"(current UV_TORCH_BACKEND={torch_backend!r}); re-run with "
            "UV_TORCH_BACKEND=cu130 modal run deploy/modal_actuator.py ...",
            file=sys.stderr,
        )
        raise SystemExit(2)


def _check_local_data(data: str, *, workspace_dir: str = WORKSPACE_DIR) -> None:
    """Refuse unmounted local dataset paths with the exact ``modal volume put`` upload command."""
    prefix = workspace_dir.rstrip("/") + "/"
    if (
        data.startswith(("example:", "hf:", "env:"))
        or data == workspace_dir
        or data.startswith(prefix)
    ):
        return
    local_path = Path(data).expanduser()
    if local_path.exists():
        name = local_path.name
        print(
            f"error: --data {data!r} is a local path not mounted in the Modal container.\n"
            f"Upload it to the persistent volume first:\n"
            f"  modal volume put {VOLUME_NAME} {data} /data/{name}\n"
            f"Then re-run with:\n"
            f"  --data {workspace_dir}/data/{name}",
            file=sys.stderr,
        )
        raise SystemExit(2)


@app.function(
    image=image,
    gpu=DEFAULT_GPU,
    volumes={WORKSPACE_DIR: volume},
    timeout=DEFAULT_TIMEOUT,
)
def run_train(
    data: str = "example:tiny-sft",
    model: str = "Qwen/Qwen3-4B",
    goal: str = "auto",
    steps: int | None = None,
    out: str = "",
    extra_args: str = "",
    push_repo: str = "",
    push_public: bool = False,
) -> str:
    """Run ``actuator train`` on a Modal GPU and return the plain-English Verdict."""
    run_dir = resolve_run_dir(out, model)
    extra_tokens = _parse_extra_args(extra_args)
    for cache_dir in (
        Path(WORKSPACE_DIR) / "runs",
        Path(os.environ.get("HF_HOME", f"{WORKSPACE_DIR}/.cache/huggingface")),
        Path(os.environ.get("XDG_CACHE_HOME", f"{WORKSPACE_DIR}/.cache")),
        Path(os.environ.get("UV_CACHE_DIR", f"{WORKSPACE_DIR}/.cache/uv")),
        Path(os.environ.get("TRITON_CACHE_DIR", f"{WORKSPACE_DIR}/.cache/triton")),
        Path(os.environ.get("TORCHINDUCTOR_CACHE_DIR", f"{WORKSPACE_DIR}/.cache/torchinductor")),
        Path(os.environ.get("FLASHINFER_WORKSPACE_DIR", f"{WORKSPACE_DIR}/.cache/flashinfer")),
    ):
        cache_dir.mkdir(parents=True, exist_ok=True)

    cmd = ["actuator", "train", data, "--model", model, "--out", str(run_dir)]
    if goal and goal != "auto":
        cmd.extend(["--goal", goal])
    if steps is not None:
        cmd.extend(["--steps", str(steps)])
    cmd.extend(extra_tokens)

    is_dry_run = "--dry-run" in cmd or "--plan" in cmd
    verdict = ""
    try:
        print("$", shlex.join(cmd), flush=True)
        train_res = subprocess.run(cmd, check=False)

        if not is_dry_run and run_dir.exists():
            explain = subprocess.run(
                ["actuator", "explain", str(run_dir), "--plain"],
                check=False,
                capture_output=True,
                text=True,
            )
            verdict = explain.stdout.strip() or explain.stderr.strip()
            if verdict:
                print("\n=== Actuator Verdict ===\n" + verdict, flush=True)

        if train_res.returncode != 0:
            raise subprocess.CalledProcessError(train_res.returncode, cmd)

        if not is_dry_run and push_repo:
            push_cmd = ["actuator", "push", str(run_dir), "--repo", push_repo]
            if push_public:
                push_cmd.append("--public")
            print("$", shlex.join(push_cmd), flush=True)
            subprocess.run(push_cmd, check=True)
    finally:
        volume.commit()

    return verdict


@app.local_entrypoint()
def main(
    data: str = "example:tiny-sft",
    model: str = "Qwen/Qwen3-4B",
    goal: str = "auto",
    steps: int | None = None,
    out: str = "",
    extra_args: str = "",
    gpu: str = DEFAULT_GPU,
    timeout: int = DEFAULT_TIMEOUT,
    hf_secret: str = "",
    push_repo: str = "",
    push_public: bool = False,
) -> None:
    """Launch an Actuator training run on Modal and print its Verdict."""
    _check_gpu_backend(gpu)
    _check_local_data(data)
    if out:
        resolve_run_dir(out, model)
    _parse_extra_args(extra_args)

    options: dict[str, object] = {"gpu": gpu, "timeout": timeout}
    if hf_secret:
        options["secrets"] = [modal.Secret.from_name(hf_secret)]

    verdict = run_train.with_options(**options).remote(
        data=data,
        model=model,
        goal=goal,
        steps=steps,
        out=out,
        extra_args=extra_args,
        push_repo=push_repo,
        push_public=push_public,
    )
    if verdict:
        print("\n" + verdict)
