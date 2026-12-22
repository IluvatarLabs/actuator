"""Kernel AST sandbox, Docker hardening, serving-kit SHA-256 tamper & preflight invariants."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from actuator.kernels.mlx_backend import validate_mlx_kernel_source_ast
from actuator.kernels.serving_kit import (
    OPTIMIZATION_CLASS_BOUNDED_LOSS,
    PARITY_MODE_TOKEN_IDENTICAL,
    ParityDeclaration,
    ServingModeSpec,
    build_serving_kit,
    preflight_serving_mode,
    verify_serving_kit,
)
from actuator.kernels.verifier import build_docker_run_cmd, validate_kernel_source_ast

_CLEAN_PY = "import math\nREPLACED_COUNT = 1\ndef run_kernel(x, **kw):\n    return [math.tanh(v) for v in x]\n"
_CLEAN_MLX = "import mlx.core as mx\nREPLACED_COUNT = 1\ndef run_kernel(x, **kw):\n    return mx.softmax(x, axis=-1)\n"


def _pass_receipt(source: str, *, timed: bool = True) -> dict[str, object]:
    rec: dict[str, object] = {
        "status": "PASS",
        "correct": True,
        "op_family": "softmax",
        "kernel_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "backend": "cuda_torch" if timed else "python_array",
        "device": "cuda:0" if timed else "cpu",
    }
    if timed:
        rec["timing"] = {"valid": True, "timed_output_verified": True, "candidate_us": 12.5}
    return rec


def test_kernel_and_mlx_ast_sandboxes_block_escapes_and_allow_clean_kernels() -> None:
    assert validate_kernel_source_ast(_CLEAN_PY)[0] is True
    assert validate_mlx_kernel_source_ast(_CLEAN_MLX)[0] is True
    for src in (
        "import os\ndef run_kernel(x): return x\n",
        "import subprocess\ndef run_kernel(x): return x\n",
        "import socket\ndef run_kernel(x): return x\n",
        "import ctypes\ndef run_kernel(x): return x\n",
        "from torch._C import _cuda_emptyCache\ndef run_kernel(x): return x\n",
        "from . import helper\ndef run_kernel(x): return x\n",
        "def run_kernel(x): return __builtins__\n",
        "def run_kernel(x): return ().__class__.__subclasses__()\n",
        "def run_kernel(x): return run_kernel.__globals__\n",
        "def run_kernel(x): return eval('1+1')\n",
        "def run_kernel(x): exec('pass'); return x\n",
        "def run_kernel(x): return open('/etc/passwd').read()\n",
        "def run_kernel(x): return id(x)\n",
    ):
        assert validate_kernel_source_ast(src)[:2] == (False, "forbidden_kernel_construct")
        assert validate_mlx_kernel_source_ast(src)[:2] == (False, "forbidden_kernel_construct")
    for mlx_bad in (
        "import mlx.core.metal as m\ndef run_kernel(x): return x\n",
        "from mlx.distributed import init\ndef run_kernel(x): return x\n",
        "import mlx.core as mx\ndef run_kernel(x): return mx.save('/tmp/a', x)\n",
        "import mlx.core as mx\ndef run_kernel(x): return mx.load('/tmp/a')\n",
        "import mlx.core as mx\ndef run_kernel(x): return mx.metal.is_available()\n",
    ):
        assert validate_mlx_kernel_source_ast(mlx_bad)[:2] == (False, "forbidden_kernel_construct")


def test_build_docker_run_cmd_enforces_hardening_flags(tmp_path: Path) -> None:
    cmd = build_docker_run_cmd(
        container_name="actuator-test-box",
        work_dir=tmp_path,
        script_path=tmp_path / "_worker.py",
        job_path=tmp_path / "_job.json",
        gpu_device="0,1",
        scrubbed_env={"PYTHONDONTWRITEBYTECODE": "1", "SECRET_TOKEN": "no-leak"},
    )
    for flag in (
        "--rm",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
    ):
        assert flag in cmd
    assert '"device=0,1"' in cmd and "SECRET_TOKEN" not in " ".join(cmd)
    assert cmd[-3:] == ["-P", str(tmp_path / "_worker.py"), str(tmp_path / "_job.json")]


def test_serving_kit_tamper_symlink_traversal_receipt_and_preflight(tmp_path: Path) -> None:
    parity = ParityDeclaration(
        PARITY_MODE_TOKEN_IDENTICAL, num_prompts=4, matched_prompts=4, dtype="bf16"
    )
    bad_rec = {**_pass_receipt(_CLEAN_PY), "status": "FAIL", "correct": False}
    for kw in (
        {"verification_receipts": []},
        {"verification_receipts": [bad_rec]},
        {
            "verification_receipts": [_pass_receipt(_CLEAN_PY)],
            "optimization_class": OPTIMIZATION_CLASS_BOUNDED_LOSS,
        },
        {
            "verification_receipts": [_pass_receipt(_CLEAN_PY)],
            "sglang_artifacts": {"../escape.py": "x = 1\n"},
        },
    ):
        with pytest.raises(ValueError):
            build_serving_kit(
                tmp_path / "bad",
                model_id="m/t",
                gpu_arch="sm_90",
                kernels={"softmax": _CLEAN_PY},
                parity=parity,
                **kw,
            )

    kit = build_serving_kit(
        tmp_path / "good",
        model_id="m/t",
        gpu_arch="sm_90",
        kernels={"softmax": _CLEAN_PY},
        verification_receipts=[_pass_receipt(_CLEAN_PY, timed=True)],
        parity=parity,
        modes=[ServingModeSpec("fast", vllm_flags=("--dtype", "bf16"), measured=True)],
    )
    assert verify_serving_kit(kit) == (True, [])
    assert preflight_serving_mode(kit, target_gpu_arch="sm_90").ok is True
    assert preflight_serving_mode(kit, target_gpu_arch="sm_80").ok is False
    assert preflight_serving_mode(kit, extra_flags=("--enable-chunked-prefill",)).ok is False

    kfile = kit / "kernels" / "softmax.py"
    kfile.write_text(_CLEAN_PY + "# tampered\n", encoding="utf-8")
    ok_t, probs_t = verify_serving_kit(kit)
    assert (
        ok_t is False
        and any("SHA256 mismatch" in p for p in probs_t)
        and preflight_serving_mode(kit).ok is False
    )
    kfile.write_text(_CLEAN_PY, encoding="utf-8")

    outside = tmp_path / "secret.txt"
    outside.write_text("host-secret\n", encoding="utf-8")
    link = kit / "escape.txt"
    link.symlink_to(outside)
    ok_s, probs_s = verify_serving_kit(kit)
    assert ok_s is False and any("Symlink" in p for p in probs_s)
    link.unlink()

    mpath = kit / "manifest.json"
    orig_m = mpath.read_text(encoding="utf-8")
    tampered_m = json.loads(orig_m)
    tampered_m["files"]["../secret.txt"] = {
        "sha256": hashlib.sha256(b"host-secret\n").hexdigest(),
        "bytes": 12,
    }
    mpath.write_text(json.dumps(tampered_m), encoding="utf-8")
    ok_p, probs_p = verify_serving_kit(kit)
    assert ok_p is False and any("traversal" in p.lower() or "Invalid" in p for p in probs_p)
    mpath.write_text(orig_m, encoding="utf-8")

    (kit / "receipt.json").unlink()
    ok_r, probs_r = verify_serving_kit(kit)
    assert ok_r is False and any("receipt.json" in p for p in probs_r)

    unmeasured = build_serving_kit(
        tmp_path / "unmeasured",
        model_id="m/t",
        gpu_arch="sm_90",
        kernels={"softmax": _CLEAN_PY},
        verification_receipts=[_pass_receipt(_CLEAN_PY, timed=False)],
        parity=parity,
    )
    assert (
        verify_serving_kit(unmeasured) == (True, [])
        and preflight_serving_mode(unmeasured).ok is False
    )
