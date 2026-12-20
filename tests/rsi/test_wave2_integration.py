"""Integration tests for RSI, Trainer API, Tri-Axis, SSD-SDFT, and MLX/Metal kernels.

Verifies:
- CLI wiring & dispatch for ``actuator trainer-api`` and ``actuator triaxis`` with zero
  ``torch``, ``mlx``, or ``starlette`` imports.
- Lazy public SDK exports on ``actuator`` and ``actuator.kernels``.
- ``TransformSection.ssd_jsd_threshold`` validation (``> 0``, ``self_distill`` / ``sdft`` only)
  and forwarding through pipeline step compilation and ``methods.build_method_trainer``.
- ``mlx_metal`` backend support in ``KernelOptStage``, ``auto`` hardware resolution, and
  ``actuator kernel-opt {optimize|bench}`` routing to ``verify_mlx_kernel``.
- ``recipes/catalog/rsi/triaxis-coopt.yaml`` validation via ``load_recipe_or_pipeline`` and
  ``validate_document``, plus 97/97 catalog parity with ``recipes/catalog/index.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml

from actuator.cli._main import build_parser
from actuator.cli._main import main as cli_main
from actuator.kernels.cli import resolve_kernel_backend, run_kernel_opt_cli
from actuator.kernels.verifier import TimingResult, VerificationReceipt
from actuator.recipes import compat, sequence
from actuator.recipes.hardware import Machine
from actuator.recipes.pipeline import _compile_pipeline_step_recipe, validate_document
from actuator.recipes.schema import RecipeValidationError, load_recipe_or_pipeline, parse_recipe
from actuator.recipes.sequence import KernelOptStage, _resolve_kernel_opt_backend
from actuator.recipes.stages import parse_pipeline_recipe

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG_ROOT = REPO_ROOT / "recipes" / "catalog"


def _run_py_isolated(code: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_zero_torch_zero_mlx_zero_starlette_sdk_and_cli_help() -> None:
    """Importing Trainer API, Tri-Axis, MLX modules, lazy SDK exports, and CLI help never loads torch, mlx, or starlette."""
    script = """
import sys
import actuator
import actuator.kernels
import actuator.trainer_api
import actuator.harness.triaxis
import actuator.eval.multi_harness
import actuator.kernels.mlx_backend
import actuator.adapters.mlx.solospec
import actuator.adapters.mlx.allotrope
from actuator.cli._main import build_parser

for attr in (
    "TrainerApiClient",
    "run_triaxis_coopt",
    "evaluate_multi_harness_generalization",
    "verify_mlx_kernel",
    "AllotropeKVSlab",
    "SoloSpecDecoder",
):
    obj = getattr(actuator, attr)
    assert obj is not None, f"missing actuator.{attr}"
    assert attr in actuator.__all__, f"{attr} missing from actuator.__all__"

for k_attr in ("verify_mlx_kernel", "measure_metal_roofline"):
    k_obj = getattr(actuator.kernels, k_attr)
    assert callable(k_obj), f"actuator.kernels.{k_attr} not callable"
    assert k_attr in actuator.kernels.__all__

parser = build_parser()
top_help = parser.format_help()
assert "trainer-api" in top_help
assert "triaxis" in top_help

for argv in (
    ["trainer-api", "--help"],
    ["trainer-api", "serve", "--help"],
    ["triaxis", "--help"],
    ["triaxis", "run", "--help"],
    ["triaxis", "status", "--help"],
    ["kernel-opt", "optimize", "--help"],
    ["kernel-opt", "bench", "--help"],
):
    try:
        parser.parse_args(argv)
    except SystemExit as exc:
        assert exc.code == 0, (argv, exc.code)

assert "torch" not in sys.modules, "torch imported eagerly!"
assert "mlx" not in sys.modules, "mlx imported eagerly!"
assert "starlette" not in sys.modules, "starlette imported eagerly!"
assert "uvicorn" not in sys.modules, "uvicorn imported eagerly!"
"""
    proc = _run_py_isolated(script)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_cli_dispatch_trainer_api_and_triaxis(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``actuator trainer-api`` and ``actuator triaxis`` dispatch cleanly through ``_main.main``."""
    # Missing action refuses cleanly with exit code 2.
    assert cli_main(["trainer-api"]) == 2
    assert cli_main(["triaxis"]) == 2
    capsys.readouterr()

    # Tri-axis --validate-only runs end-to-end through top-level CLI dispatch.
    cfg_path = tmp_path / "triaxis.json"
    cfg_path.write_text(
        json.dumps(
            {
                "base_model": "Qwen/Qwen3-4B",
                "output_dir": str(tmp_path / "out"),
                "max_cycles": 2,
                "confirmation_slice_size": 2,
                "train_ids": ["t1", "t2", "t3", "t4"],
                "confirmation_pool_ids": ["c1", "c2", "c3", "c4"],
                "test_ids": ["e1", "e2"],
                "family_map": {
                    "t1": "a",
                    "t2": "a",
                    "t3": "b",
                    "t4": "b",
                    "c1": "a",
                    "c2": "b",
                    "c3": "a",
                    "c4": "b",
                    "e1": "a",
                    "e2": "b",
                },
            }
        ),
        encoding="utf-8",
    )
    rc = cli_main(["triaxis", "run", "--config", str(cfg_path), "--validate-only", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is True
    assert payload["remaining_slices_count"] == 2


def test_ssd_jsd_threshold_schema_pipeline_and_methods_forwarding(tmp_path: Path) -> None:
    """``ssd_jsd_threshold`` validates >0 on self_distill/sdft only and forwards to self_distill.build_trainer."""
    # Default is None.
    rec_default = parse_recipe(
        {
            "model": "Qwen/Qwen3-0.6B",
            "transform": {"kind": "self_distill", "dataset": "example:tiny-sft"},
            "budget": {"steps": 4},
            "eval": {"mode": "none"},
        }
    )
    assert rec_default.transform.ssd_jsd_threshold is None

    # Valid positive threshold on self_distill.
    rec_ssd = parse_recipe(
        {
            "model": "Qwen/Qwen3-0.6B",
            "transform": {
                "kind": "self_distill",
                "dataset": "example:tiny-sft",
                "ssd_jsd_threshold": 0.25,
            },
            "budget": {"steps": 4},
            "eval": {"mode": "none"},
        }
    )
    assert rec_ssd.transform.ssd_jsd_threshold == pytest.approx(0.25)

    # Invalid numeric values rejected.
    for bad in (0.0, -0.5, float("nan"), float("inf"), True, False):
        with pytest.raises(RecipeValidationError):
            parse_recipe(
                {
                    "model": "Qwen/Qwen3-0.6B",
                    "transform": {
                        "kind": "self_distill",
                        "dataset": "example:tiny-sft",
                        "ssd_jsd_threshold": bad,
                    },
                    "budget": {"steps": 4},
                    "eval": {"mode": "none"},
                }
            )

    # Rejected on non-self_distill transforms.
    for bad_kind in ("sft", "dpo", "sdpo"):
        extra: dict[str, Any] = {"dataset": "example:tiny-sft"}
        if bad_kind == "sdpo":
            extra = {"environment": "env:math-verify"}
        with pytest.raises(RecipeValidationError, match="ssd_jsd_threshold"):
            parse_recipe(
                {
                    "model": "Qwen/Qwen3-0.6B",
                    "transform": {
                        "kind": bad_kind,
                        "ssd_jsd_threshold": 0.15,
                        **extra,
                    },
                    "budget": {"steps": 4},
                    "eval": {"mode": "none"},
                }
            )

    # Pipeline sdft step forwards ssd_jsd_threshold cleanly.
    pipe = parse_pipeline_recipe(
        {
            "model": "Qwen/Qwen3-0.6B",
            "steps": [
                {
                    "id": "sdft_step",
                    "kind": "sdft",
                    "config": {
                        "dataset": "example:tiny-sft",
                        "ssd_jsd_threshold": 0.3,
                        "steps": 4,
                    },
                }
            ],
        }
    )
    compiled = _compile_pipeline_step_recipe(pipe, pipe.steps[0], parent_out=tmp_path / "run")
    assert compiled.transform.kind == "self_distill"
    assert compiled.transform.ssd_jsd_threshold == pytest.approx(0.3)

    # methods.build_method_trainer forwards ssd_jsd_threshold to self_distill.build_trainer.
    from actuator.adapters.trl import appliance, methods, self_distill

    captured: dict[str, Any] = {}

    def _fake_build_trainer(
        recipe: Any,
        model: Any,
        tokenizer: Any,
        dataset: Any,
        *,
        eval_dataset: Any,
        common: Any,
        peft_config: Any,
        ssd_jsd_threshold: float | None = None,
    ) -> Any:
        captured["ssd_jsd_threshold"] = ssd_jsd_threshold
        return types.SimpleNamespace(kind="fake_sdft_trainer")

    with (
        patch.object(appliance, "trainer_arguments", return_value={"output_dir": str(tmp_path)}),
        patch.object(appliance, "has_image_columns", return_value=False),
        patch.object(methods, "peft_config_for", return_value=None),
        patch.object(self_distill, "build_trainer", side_effect=_fake_build_trainer),
    ):
        trainer = methods.build_method_trainer(
            rec_ssd,
            model=object(),
            tokenizer=object(),
            dataset=[],
            output_dir=str(tmp_path),
            budget=4,
            eval_dataset=None,
        )
    assert trainer.kind == "fake_sdft_trainer"
    assert captured["ssd_jsd_threshold"] == pytest.approx(0.25)


def test_mlx_metal_backend_resolution_and_cli_routing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``mlx_metal`` is accepted in KernelOptStage & CLI, auto resolves cuda->mlx->python, and routes to verify_mlx_kernel."""
    stage = KernelOptStage(target_families=("rmsnorm",), backend="mlx_metal", candidate="builtin:rmsnorm")
    assert stage.backend == "mlx_metal"

    # Explicit backends pass through unchanged.
    for explicit in ("cuda_torch", "mlx_metal", "python_array"):
        assert _resolve_kernel_opt_backend(explicit) == explicit
        assert resolve_kernel_backend(explicit) == explicit

    # Auto resolution priority: cuda_torch -> mlx_metal -> python_array (without importing torch/mlx).
    cuda_hw = Machine("cuda", (24.0,), ("0",), (24.0,))
    mps_hw = Machine("mps", (36.0,), ("mps:0",), (36.0,))
    cpu_hw = Machine("cpu", (), (), ())

    def _spec_has(present: set[str]):
        return lambda name: object() if name in present else None

    with (
        patch("actuator.recipes.hardware.detect", return_value=cuda_hw),
        patch("importlib.util.find_spec", side_effect=_spec_has({"torch"})),
    ):
        assert _resolve_kernel_opt_backend("auto") == "cuda_torch"
        assert resolve_kernel_backend("auto") == "cuda_torch"

    with (
        patch("actuator.recipes.hardware.detect", return_value=mps_hw),
        patch("importlib.util.find_spec", side_effect=_spec_has({"mlx"})),
    ):
        assert _resolve_kernel_opt_backend("auto") == "mlx_metal"
        assert resolve_kernel_backend("auto") == "mlx_metal"

    with (
        patch("actuator.recipes.hardware.detect", return_value=mps_hw),
        patch("importlib.util.find_spec", side_effect=_spec_has(set())),
    ):
        assert _resolve_kernel_opt_backend("auto") == "python_array"
        assert resolve_kernel_backend("auto") == "python_array"

    with patch("actuator.recipes.hardware.detect", return_value=cpu_hw):
        assert _resolve_kernel_opt_backend("auto") == "python_array"
        assert resolve_kernel_backend("auto") == "python_array"

    # CLI argparse accepts --backend mlx_metal and --backend auto on bench and optimize.
    parser = build_parser()
    parsed_opt = parser.parse_args(
        [
            "kernel-opt",
            "optimize",
            "--op-family",
            "rmsnorm",
            "--candidate",
            "builtin:rmsnorm",
            "--out",
            str(tmp_path / "opt_run"),
            "--backend",
            "mlx_metal",
        ]
    )
    assert parsed_opt.backend == "mlx_metal"

    parsed_bench = parser.parse_args(
        ["kernel-opt", "bench", "--families", "rmsnorm", "--backend", "mlx_metal", "--list"]
    )
    assert parsed_bench.backend == "mlx_metal"

    # Optimize with backend="mlx_metal" routes to verify_mlx_kernel cleanly.
    mlx_calls: list[dict[str, Any]] = []

    def _fake_verify_mlx_kernel(op_family: str, candidate_source: str, **kwargs: Any) -> VerificationReceipt:
        mlx_calls.append({"op_family": op_family, "source_len": len(candidate_source), **kwargs})
        is_nan = "_corrupt_nan" in candidate_source or "nan" in candidate_source.lower()
        is_wrong = (
            "_corrupt_val" in candidate_source
            or "return 0.0" in candidate_source
            or "zeros_like" in candidate_source
            or "mx.zeros" in candidate_source
        )
        is_broken = is_nan or is_wrong
        err_cls = "non_finite_output" if is_nan else ("numerical_mismatch" if is_wrong else None)
        return VerificationReceipt(
            status="FAIL" if is_broken else "PASS",
            correct=not is_broken,
            compiled=True,
            isolation_mode="subprocess_local",
            worker_tier="mlx_metal",
            replaced_count=1,
            known_knobs_only=True,
            op_family=op_family,
            kernel_sha256="a" * 64,
            backend="mlx_metal",
            device="mps",
            error_class=err_cls,
            timing=TimingResult(
                valid=not is_broken,
                candidate_us=42.0 if not is_broken else None,
                baseline_us=84.0,
                speedup=2.0 if not is_broken else None,
                rounds=3,
                interleaved=True,
                timed_output_verified=not is_broken,
                reason="ok" if not is_broken else "wrong_output",
                worker_tier="mlx_metal",
            ),
        )

    import actuator.kernels.mlx_backend as mlx_backend_mod

    opt_dir = tmp_path / "mlx_opt_out"
    with patch.object(mlx_backend_mod, "verify_mlx_kernel", side_effect=_fake_verify_mlx_kernel):
        opt_args = argparse.Namespace(
            kernel_opt_action="optimize",
            op_family="rmsnorm",
            candidate="builtin:rmsnorm",
            model_sha="test-model",
            gpu_arch="apple_m4",
            driver_ver="metal",
            out=str(opt_dir),
            max_seconds=30.0,
            isolation="subprocess_local",
            backend="mlx_metal",
            negative_control=True,
            roofline=False,
            parity_receipt=None,
        )
        rc = run_kernel_opt_cli(opt_args)
    assert rc == 0
    assert len(mlx_calls) >= 2  # negative control + autotune/proposer
    assert all(call["op_family"] == "rmsnorm" for call in mlx_calls)
    res_doc = json.loads((opt_dir / "kernel_opt_result.json").read_text(encoding="utf-8"))
    assert res_doc["backend"] == "mlx_metal"
    assert res_doc["verification_receipts"][0]["backend"] == "mlx_metal"
    capsys.readouterr()

    # Bench with backend="mlx_metal" routes to verify_mlx_kernel cleanly.
    cand_dir = tmp_path / "mlx_cands"
    cand_dir.mkdir()
    (cand_dir / "rmsnorm.py").write_text(
        mlx_backend_mod.reference_mlx_source("rmsnorm"), encoding="utf-8"
    )
    bench_calls: list[dict[str, Any]] = []

    def _fake_bench_mlx(op_family: str, candidate_source: str, **kwargs: Any) -> VerificationReceipt:
        bench_calls.append({"op_family": op_family, "shape_index": kwargs.get("shape_index")})
        return _fake_verify_mlx_kernel(op_family, candidate_source, **kwargs)

    with patch.object(mlx_backend_mod, "verify_mlx_kernel", side_effect=_fake_bench_mlx):
        bench_args = argparse.Namespace(
            kernel_opt_action="bench",
            families="rmsnorm",
            list_tasks=False,
            candidates_dir=str(cand_dir),
            isolation="subprocess_local",
            backend="mlx_metal",
            quick=False,
            out=str(tmp_path / "mlx_bench.json"),
        )
        rc_bench = run_kernel_opt_cli(bench_args)
    assert rc_bench == 0
    assert len(bench_calls) == 4
    assert [c["shape_index"] for c in bench_calls] == [0, 1, 2, 3]
    bench_doc = json.loads((tmp_path / "mlx_bench.json").read_text(encoding="utf-8"))
    assert bench_doc["backend"] == "mlx_metal"
    assert bench_doc["total_tasks"] == 4
    assert bench_doc["parity_rate"] == 1.0


def test_triaxis_catalog_recipe_and_all_recipes_validate() -> None:
    """``recipes/catalog/rsi/triaxis-coopt.yaml`` validates through load_recipe_or_pipeline & validate_document, and all catalog recipes match index.json."""
    index_data = json.loads((CATALOG_ROOT / "index.json").read_text(encoding="utf-8"))
    assert index_data["count"] >= 101
    assert len(index_data["recipes"]) == index_data["count"]
    assert len(index_data["categories"]) == 12

    yaml_files = sorted(p.relative_to(CATALOG_ROOT).as_posix() for p in CATALOG_ROOT.rglob("*.yaml"))
    indexed_files = sorted(
        str(entry["path"]).removeprefix("recipes/catalog/") for entry in index_data["recipes"]
    )
    assert len(yaml_files) == index_data["count"]
    assert yaml_files == indexed_files
    assert "rsi/triaxis-coopt.yaml" in yaml_files

    for rel_path in yaml_files:
        full_path = CATALOG_ROOT / rel_path
        raw_doc = yaml.safe_load(full_path.read_text(encoding="utf-8"))
        if sequence.is_pipeline_document(raw_doc):
            assert sequence.load_pipeline_recipe(full_path) is not None
        else:
            assert load_recipe_or_pipeline(full_path) is not None

    triaxis_path = CATALOG_ROOT / "rsi" / "triaxis-coopt.yaml"
    triaxis_loaded = load_recipe_or_pipeline(triaxis_path)
    linux_cuda_hw = Machine("cuda", (48.0,), ("0",), (48.0,))
    compat_rep = compat.check_compatibility(
        triaxis_loaded, hardware=linux_cuda_hw, strict_unshipped=True
    )
    assert compat_rep.ok, [f.to_dict() for f in compat_rep.incompatible]
    with (
        patch("actuator.recipes.hardware.detect", return_value=linux_cuda_hw),
        patch("platform.system", return_value="Linux"),
    ):
        _, val_rep = validate_document(triaxis_loaded, has_reflection_lm=True)
    assert val_rep.ok is True
