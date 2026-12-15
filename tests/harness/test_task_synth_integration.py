"""Integration tests for trace-to-Harbor task synthesis (CLI, lazy SDK, PipelineRecipe, Catalog)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from actuator.cli._main import main as cli_main
from actuator.recipes.catalog import catalog_root, fetch_catalog, list_catalog
from actuator.recipes.compat import check_compatibility
from actuator.recipes.pipeline import FlowError, run_pipeline_recipe
from actuator.recipes.schema import load_recipe_or_pipeline
from actuator.recipes.stages import (
    EXECUTABLE_BLOCK_KINDS,
    UNSHIPPED_BLOCK_KINDS,
    PipelineRecipe,
    StepSpec,
    runs_agent_tasks,
)


def _write_repair_trace(path: Path) -> Path:
    """Write a canonical ATIF repair trace (buggy file -> failing test -> fix -> passing test)."""
    trace = {
        "schema_version": "ATIF-v1.7",
        "session_id": "repair-calc-001",
        "agent": {"name": "pi", "version": "0.85.1", "model_name": "local-test"},
        "steps": [
            {
                "step_id": 1,
                "source": "user",
                "message": "Fix the bug in calc.py so add(a, b) returns the sum of a and b and passes pytest.",
            },
            {
                "step_id": 2,
                "source": "agent",
                "message": "Inspecting current files.",
                "tool_calls": [
                    {
                        "tool_call_id": "c1",
                        "function_name": "write_file",
                        "arguments": {
                            "path": "calc.py",
                            "content": "def add(a: int, b: int) -> int:\n    return a - b\n",
                        },
                    },
                    {
                        "tool_call_id": "c2",
                        "function_name": "write_file",
                        "arguments": {
                            "path": "test_calc.py",
                            "content": (
                                "from calc import add\n\n"
                                "def test_add_positive() -> None:\n"
                                "    assert add(2, 3) == 5\n\n"
                                "def test_add_mixed() -> None:\n"
                                "    assert add(-1, 4) == 3\n"
                            ),
                        },
                    },
                ],
                "observation": {
                    "results": [
                        {"source_call_id": "c1", "content": "wrote calc.py"},
                        {"source_call_id": "c2", "content": "wrote test_calc.py"},
                    ]
                },
            },
            {
                "step_id": 3,
                "source": "agent",
                "message": "Running pytest to reproduce failure.",
                "tool_calls": [
                    {
                        "tool_call_id": "c3",
                        "function_name": "bash",
                        "arguments": {"command": "pytest -q test_calc.py"},
                    }
                ],
                "observation": {
                    "results": [
                        {
                            "source_call_id": "c3",
                            "content": "FF\nFAILED test_calc.py::test_add_positive - AssertionError: assert -1 == 5\n2 failed in 0.02s\n",
                            "exit_code": 1,
                        }
                    ]
                },
            },
            {
                "step_id": 4,
                "source": "agent",
                "message": "Fixing the operator bug in calc.py.",
                "tool_calls": [
                    {
                        "tool_call_id": "c4",
                        "function_name": "write_file",
                        "arguments": {
                            "path": "calc.py",
                            "content": "def add(a: int, b: int) -> int:\n    return a + b\n",
                        },
                    }
                ],
                "observation": {
                    "results": [{"source_call_id": "c4", "content": "wrote calc.py"}]
                },
            },
            {
                "step_id": 5,
                "source": "agent",
                "message": "Re-running pytest after fix.",
                "tool_calls": [
                    {
                        "tool_call_id": "c5",
                        "function_name": "bash",
                        "arguments": {"command": "pytest -q test_calc.py"},
                    }
                ],
                "observation": {
                    "results": [
                        {
                            "source_call_id": "c5",
                            "content": "..\n2 passed in 0.01s\n",
                            "exit_code": 0,
                        }
                    ]
                },
            },
            {
                "step_id": 6,
                "source": "agent",
                "message": "Fixed add() in calc.py to return a + b; all tests pass.",
            },
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(trace, indent=2), encoding="utf-8")
    return path


def test_task_synth_stage_contract_and_container_gating() -> None:
    assert "task_synth" in EXECUTABLE_BLOCK_KINDS
    assert "task_synth" not in UNSHIPPED_BLOCK_KINDS

    pipe_local = PipelineRecipe(
        steps=(
            StepSpec(
                id="synth",
                kind="task_synth",
                config={"traces": "./traces", "verify_mode": "local_python"},
            ),
        )
    )
    pipe_static = PipelineRecipe(
        steps=(
            StepSpec(
                id="synth",
                kind="task_synth",
                config={"traces": "./traces", "verify_mode": "static"},
            ),
        )
    )
    pipe_docker = PipelineRecipe(
        steps=(
            StepSpec(
                id="synth",
                kind="task_synth",
                config={"traces": "./traces", "verify_mode": "docker"},
            ),
        )
    )
    assert runs_agent_tasks(pipe_local) is False
    assert runs_agent_tasks(pipe_static) is False
    assert runs_agent_tasks(pipe_docker) is True


def test_lazy_zero_torch_sdk_exports() -> None:
    script = (
        "import sys, actuator\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'synthesize_tasks' in actuator.__all__\n"
        "assert 'verify_synthesized_task' in actuator.__all__\n"
        "fn1 = actuator.synthesize_tasks\n"
        "fn2 = actuator.verify_synthesized_task\n"
        "assert callable(fn1) and callable(fn2)\n"
        "assert 'torch' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


def test_cli_data_synth_tasks_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    trace_file = _write_repair_trace(tmp_path / "traces" / "repair_calc.json")

    # 1. Default --verify-mode is safe "static" (zero host code execution).
    static_out = tmp_path / "synth-static-out"
    orig_popen = subprocess.run

    def _forbid_exec(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Default static mode must not execute host subprocesses")

    monkeypatch.setattr("actuator.harness.task_synth.subprocess.run", _forbid_exec)
    rc_static = cli_main(
        [
            "data",
            "synth-tasks",
            str(trace_file),
            "--out",
            str(static_out),
            "--family",
            "repair",
            "--no-atif-scan",
            "--json",
        ]
    )
    monkeypatch.setattr("actuator.harness.task_synth.subprocess.run", orig_popen)
    assert rc_static == 0
    static_payload = json.loads(capsys.readouterr().out)
    assert static_payload["verify_mode"] == "static"
    assert static_payload["traces_read"] >= 1
    assert len(static_payload["passed_task_ids"]) >= 1
    assert Path(static_payload["manifest_path"]).is_file()
    assert Path(static_payload["tasks_dir"]).is_dir()

    # 2. Explicit --verify-mode local-python runs 4-control + mutants locally.
    out_dir = tmp_path / "synth-out"
    rc = cli_main(
        [
            "data",
            "synth-tasks",
            str(trace_file),
            "--out",
            str(out_dir),
            "--family",
            "repair",
            "--verify-mode",
            "local-python",
            "--no-atif-scan",
            "--json",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["verify_mode"] == "local_python"
    assert payload["traces_read"] >= 1
    assert len(payload["passed_task_ids"]) >= 1
    assert Path(payload["manifest_path"]).is_file()
    assert Path(payload["tasks_dir"]).is_dir()
    passed_tid = payload["passed_task_ids"][0]
    first_task = next(t for t in payload["results"] if t["task_id"] == passed_tid)
    assert first_task["reference_score"] == 1.0
    assert first_task["noop_score"] == 0.0
    assert first_task["wrong_score"] == 0.0
    assert first_task["mutants_total"] >= 1
    assert first_task["mutants_killed"] >= 1

    # Missing traces path refuses cleanly with exit code 2.
    rc_missing = cli_main(
        [
            "data",
            "synth-tasks",
            str(tmp_path / "does-not-exist"),
            "--out",
            str(tmp_path / "out-missing"),
        ]
    )
    assert rc_missing == 2

    # Conflicting ATIF scan flags refuse cleanly with exit code 2.
    rc_conflict = cli_main(
        [
            "data",
            "synth-tasks",
            str(trace_file),
            "--out",
            str(tmp_path / "out-conflict"),
            "--require-atif-scan",
            "--no-atif-scan",
        ]
    )
    assert rc_conflict == 2


def test_pipeline_recipe_task_synth_dry_run_live_and_handoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace_file = _write_repair_trace(tmp_path / "traces" / "repair_calc.json")

    # 1. Dry-run stays strictly read-only and succeeds without Docker or GPU.
    dry_out = tmp_path / "dry-run-out"
    pipe_only = PipelineRecipe(
        run={"id": "synth-dry"},
        steps=(
            StepSpec(
                id="synth",
                kind="task_synth",
                config={
                    "traces": str(trace_file),
                    "families": ["repair"],
                    "verify_mode": "local_python",
                    "enable_atif_scan": False,
                },
            ),
        ),
        deliver="synth",
        report=str(dry_out),
    )
    dry_res = run_pipeline_recipe(pipe_only, out_dir=dry_out, dry_run=True)
    assert dry_res.exit_code == 0
    assert dry_res.verdict == "dry_run"
    assert not dry_out.exists()

    # 2. Live execution in local_python mode writes verified tasks + receipt.json.
    live_out = tmp_path / "live-run-out"
    live_res = run_pipeline_recipe(pipe_only, out_dir=live_out, overwrite=True)
    assert live_res.exit_code == 0
    assert live_res.receipt_path is not None and live_res.receipt_path.is_file()
    assert live_res.artifact_path is not None and live_res.artifact_path.is_dir()
    synth_step_res = json.loads((live_out / "steps" / "synth" / "step_result.json").read_text())
    assert synth_step_res["status"] == "ok"
    assert synth_step_res["metrics"]["passed_count"] >= 1

    # 3. $task_synth handoff into a mocked downstream verifier_hygiene step.
    monkeypatch.setattr("actuator.harness.contracts.container_runs_refusal", lambda: None)
    monkeypatch.setattr("actuator.harness.contracts.container_runtime_refusal", lambda: None)

    seen_controls: list[tuple[str, str]] = []

    def _mock_hygiene_runner(
        task_dir: Path,
        control_kind: str,
        **kwargs: Any,
    ) -> tuple[float, str | None]:
        seen_controls.append((task_dir.name, control_kind))
        if control_kind == "reference":
            return (1.0, None)
        return (0.0, None)

    handoff_out = tmp_path / "handoff-out"
    pipe_handoff = PipelineRecipe(
        run={"id": "synth-handoff"},
        steps=(
            StepSpec(
                id="synth",
                kind="task_synth",
                config={
                    "traces": str(trace_file),
                    "families": ["repair"],
                    "verify_mode": "local_python",
                    "enable_atif_scan": False,
                },
            ),
            StepSpec(
                id="hygiene",
                kind="verifier_hygiene",
                config={
                    "dataset": "$task_synth",
                    "sandbox": "docker",
                    "cache": False,
                },
            ),
        ),
        deliver="hygiene",
        report=str(handoff_out),
    )
    handoff_res = run_pipeline_recipe(
        pipe_handoff,
        out_dir=handoff_out,
        overwrite=True,
        hygiene_runner=_mock_hygiene_runner,
    )
    assert handoff_res.exit_code == 0
    assert seen_controls, "Expected downstream verifier_hygiene to receive synthesized tasks"
    hygiene_step = json.loads((handoff_out / "steps" / "hygiene" / "step_result.json").read_text())
    assert hygiene_step["status"] == "ok"
    assert hygiene_step["metrics"]["passed_count"] >= 1

    # 4. $task_synth without a preceding task_synth step is refused pre-spend.
    bad_pipe = PipelineRecipe(
        run={"id": "bad-placeholder"},
        steps=(
            StepSpec(
                id="hygiene",
                kind="verifier_hygiene",
                config={"dataset": "$task_synth", "sandbox": "docker"},
            ),
        ),
        deliver="hygiene",
    )
    with pytest.raises(FlowError, match="task_synth"):
        run_pipeline_recipe(bad_pipe, out_dir=tmp_path / "bad-out", dry_run=True)


def test_catalog_trace_to_tasks_synth_and_index_parity() -> None:
    root = catalog_root()
    index_data = json.loads((root / "index.json").read_text(encoding="utf-8"))
    assert index_data["count"] == len(index_data["recipes"])
    assert index_data["count"] >= 72

    yaml_files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*.yaml"))
    indexed_files = sorted(
        str(entry["path"]).removeprefix("recipes/catalog/") for entry in index_data["recipes"]
    )
    assert len(yaml_files) == index_data["count"]
    assert yaml_files == indexed_files

    harness_entries = list_catalog(category="harness")
    harness_ids = {entry["id"] for entry in harness_entries}
    assert "harness/trace-to-tasks-synth" in harness_ids

    recipe_path = fetch_catalog("harness/trace-to-tasks-synth")
    assert recipe_path.is_file()
    loaded = load_recipe_or_pipeline(recipe_path)
    assert isinstance(loaded, PipelineRecipe)
    assert runs_agent_tasks(loaded) is False

    report = check_compatibility(loaded, strict_unshipped=True)
    assert report.ok, f"Unexpected incompatible findings: {report.summary_lines()}"
    assert len(report.incompatible) == 0


def _make_synth_downstream_pipeline(
    *,
    downstream_kind: str,
    traces_path: str = "./examples/traces",
    report_dir: str = "runs/test-synth-downstream",
) -> PipelineRecipe:
    """Build `[task_synth, verifier_hygiene($task_synth), qualify, harness_adapter|coopt($task_synth)]`."""
    downstream_step: StepSpec
    if downstream_kind == "harness_adapter":
        downstream_step = StepSpec(
            id="train_agent",
            kind="harness_adapter",
            inputs={"split": {"from_step": "qualify", "artifact": "qualified_split"}},
            config={"harness": "pi", "sandbox": "docker"},
            recipe={
                "lora": {"r": 16, "alpha": 16, "targets": "all-linear"},
                "transform": {"kind": "grpo", "environment": "$task_synth"},
                "budget": {"steps": 4},
                "training": {
                    "engine": "actuator",
                    "learning_rate": 5e-6,
                    "per_device_train_batch_size": 2,
                    "use_vllm": True,
                    "vllm_mode": "async",
                },
                "trainer_args": {"num_generations": 2},
                "eval": {"mode": "none", "strict_gate": False},
                "export": {"format": "adapter"},
            },
        )
    else:
        downstream_step = StepSpec(
            id="coopt_step",
            kind="coopt",
            inputs={"split": {"from_step": "qualify", "artifact": "qualified_split"}},
            config={
                "schedule": "alternating",
                "harness_engine": "gepa",
                "reflection_model": "claude-sonnet-5-5",
                "cycles": 1,
                "harness": "pi",
                "sandbox": "docker",
                "semantic_floor": True,
            },
            recipe={
                "lora": {"r": 16, "alpha": 16, "targets": "all-linear"},
                "transform": {"kind": "grpo", "environment": "$task_synth"},
                "budget": {"steps": 4},
                "training": {
                    "engine": "actuator",
                    "learning_rate": 5e-6,
                    "per_device_train_batch_size": 2,
                    "use_vllm": True,
                    "vllm_mode": "async",
                },
                "trainer_args": {"num_generations": 2},
                "eval": {"mode": "none", "strict_gate": False},
                "export": {"format": "adapter"},
            },
        )
    return PipelineRecipe(
        run={"id": f"synth-{downstream_kind}", "seed": 42},
        model="Qwen/Qwen3-4B",
        harness="pi",
        harness_versions={"pi": "0.85.1"},
        acl_scope="org",
        steps=(
            StepSpec(
                id="synth",
                kind="task_synth",
                config={
                    "traces": traces_path,
                    "families": ["repair"],
                    "verify_mode": "static",
                    "enable_atif_scan": False,
                },
            ),
            StepSpec(
                id="hygiene",
                kind="verifier_hygiene",
                config={"dataset": "$task_synth", "sandbox": "docker", "cache": False},
            ),
            StepSpec(
                id="qualify",
                kind="qualify",
                inputs={"quarantine": {"from_step": "hygiene", "artifact": "quarantine_report"}},
                config={"harness": "pi", "k_attempts": 2, "sandbox": "docker"},
            ),
            downstream_step,
        ),
        deliver=downstream_step.id,
        report=report_dir,
    )


def test_compat_native_task_synth_and_order_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import actuator
    from actuator.recipes.hardware import Machine

    cuda_hw = Machine(
        kind="cuda",
        gpu_memory_gib=(24.0, 24.0),
        gpu_ids=("GPU-0", "GPU-1"),
        card_memory_gib=(24.0, 24.0),
        card_compute_cap=((8, 9), (8, 9)),
    )

    for kind in ("harness_adapter", "coopt"):
        pipe = _make_synth_downstream_pipeline(downstream_kind=kind)
        rep = actuator.check_compatibility(pipe, hardware=cuda_hw, strict_unshipped=True)
        assert rep.ok, f"{kind} direct compat failed: {rep.summary_lines()}"
        assert len(rep.incompatible) == 0

        rep_scan = check_compatibility(
            pipe, hardware=cuda_hw, strict_unshipped=True, check_task_sets=True
        )
        assert rep_scan.ok, f"{kind} check_task_sets=True failed: {rep_scan.summary_lines()}"
        assert len(rep_scan.incompatible) == 0

    # Direct check_compatibility rejects $task_synth without a preceding enabled task_synth step.
    bad_missing = PipelineRecipe(
        run={"id": "bad-no-synth"},
        model="Qwen/Qwen3-4B",
        harness="pi",
        steps=(
            StepSpec(
                id="hygiene",
                kind="verifier_hygiene",
                config={"dataset": "$task_synth", "sandbox": "docker"},
            ),
        ),
        deliver="hygiene",
    )
    bad_rep = actuator.check_compatibility(bad_missing, hardware=cuda_hw, strict_unshipped=True)
    assert not bad_rep.ok
    assert any(f.code == "task_synth_order" for f in bad_rep.incompatible)

    # Disabled preceding task_synth also triggers task_synth_order.
    bad_disabled = PipelineRecipe(
        run={"id": "bad-disabled-synth"},
        model="Qwen/Qwen3-4B",
        harness="pi",
        steps=(
            StepSpec(
                id="synth",
                kind="task_synth",
                enabled=False,
                config={"traces": "./examples/traces", "verify_mode": "static"},
            ),
            StepSpec(
                id="hygiene",
                kind="verifier_hygiene",
                config={"dataset": "$task_synth", "sandbox": "docker"},
            ),
        ),
        deliver="hygiene",
    )
    bad_dis_rep = actuator.check_compatibility(bad_disabled, hardware=cuda_hw, strict_unshipped=True)
    assert not bad_dis_rep.ok
    assert any(f.code == "task_synth_order" for f in bad_dis_rep.incompatible)

    # Mixed pipeline: "$task_synth" is skipped, while real "harbor:" datasets ARE still scanned.
    scanned_specs: list[str] = []

    def _fake_scan(spec: str) -> Any:
        scanned_specs.append(spec)
        from actuator.errors import ActuatorRefusal

        raise ActuatorRefusal(f"forced scan check for {spec}", code="task_set_unreadable")

    monkeypatch.setattr("actuator.harness.task_sets.scan_harbor_task_set", _fake_scan)
    mixed_pipe = PipelineRecipe(
        run={"id": "mixed-synth-real"},
        model="Qwen/Qwen3-4B",
        harness="pi",
        harness_versions={"pi": "0.85.1"},
        steps=(
            StepSpec(
                id="synth",
                kind="task_synth",
                config={"traces": "./examples/traces", "verify_mode": "static"},
            ),
            StepSpec(
                id="hygiene",
                kind="verifier_hygiene",
                config={"dataset": "$task_synth", "sandbox": "docker"},
            ),
            StepSpec(
                id="qualify",
                kind="qualify",
                config={"dataset": "harbor:org/real-bench", "harness": "pi", "sandbox": "docker"},
            ),
        ),
        deliver="qualify",
    )
    mixed_rep = check_compatibility(
        mixed_pipe, hardware=cuda_hw, strict_unshipped=True, check_task_sets=True
    )
    assert scanned_specs == ["harbor:org/real-bench"]
    assert any(f.code == "task_set_unreadable" for f in mixed_rep.incompatible)


def test_task_synth_handoff_dry_run_harness_adapter_and_coopt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from actuator.recipes.hardware import Machine

    cuda_hw = Machine(
        kind="cuda",
        gpu_memory_gib=(24.0, 24.0),
        gpu_ids=("GPU-0", "GPU-1"),
        card_memory_gib=(24.0, 24.0),
        card_compute_cap=((8, 9), (8, 9)),
    )
    monkeypatch.setattr("actuator.harness.contracts.container_runs_refusal", lambda: None)
    monkeypatch.setattr("actuator.harness.contracts.container_runtime_refusal", lambda: None)
    monkeypatch.setattr("actuator.recipes.hardware.detect", lambda: cuda_hw)
    monkeypatch.setattr("actuator.recipes.pipeline.harness_runnable_refusal", lambda h, v=None: None)
    monkeypatch.setattr("actuator.recipes.pipeline._refuse_unrun_on_mac", lambda r: None)

    for kind in ("harness_adapter", "coopt"):
        out_dir = tmp_path / f"dry-{kind}"
        pipe = _make_synth_downstream_pipeline(
            downstream_kind=kind,
            traces_path=str(Path(__file__).resolve().parents[2] / "examples" / "traces"),
            report_dir=str(out_dir),
        )
        res = run_pipeline_recipe(pipe, out_dir=out_dir, dry_run=True)
        assert res.exit_code == 0, f"{kind} dry_run failed"
        assert res.verdict == "dry_run"
        assert not out_dir.exists()


def test_coopt_runtime_compiles_task_synth_placeholder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from actuator.harness.contracts import MDEEstimate, QualifiedTaskSplit
    from actuator.harness.coopt import CooptInteractionAttribution, CooptReport
    from actuator.recipes.hardware import Machine

    cuda_hw = Machine(
        kind="cuda",
        gpu_memory_gib=(24.0, 24.0),
        gpu_ids=("GPU-0", "GPU-1"),
        card_memory_gib=(24.0, 24.0),
        card_compute_cap=((8, 9), (8, 9)),
    )
    monkeypatch.setattr("actuator.harness.contracts.container_runs_refusal", lambda: None)
    monkeypatch.setattr("actuator.harness.contracts.container_runtime_refusal", lambda: None)
    monkeypatch.setattr("actuator.recipes.hardware.detect", lambda: cuda_hw)
    monkeypatch.setattr("actuator.recipes.pipeline.harness_runnable_refusal", lambda h, v=None: None)
    monkeypatch.setattr("actuator.recipes.pipeline._refuse_unrun_on_mac", lambda r: None)

    trace_file = _write_repair_trace(tmp_path / "traces" / "repair_calc.json")
    out_dir = tmp_path / "coopt-live"
    pipe = _make_synth_downstream_pipeline(
        downstream_kind="coopt",
        traces_path=str(trace_file),
        report_dir=str(out_dir),
    )

    def _mock_hygiene_runner(task_dir: Path, control_kind: str, **kwargs: Any) -> tuple[float, str | None]:
        return (1.0, None) if control_kind == "reference" else (0.0, None)

    def _fake_qualify_tasks(task_dirs: Any, **kwargs: Any) -> QualifiedTaskSplit:
        tids = [Path(d).name for d in task_dirs]
        harness_obj = kwargs["harness"]
        return QualifiedTaskSplit(
            dataset=str(harness_obj.dataset),
            harness_name=str(harness_obj.name),
            base_model="Qwen/Qwen3-4B",
            train_ids=tuple(tids),
            dev_ids=tuple(tids),
            test_ids=(),
            all_fail_ids=(),
            all_pass_ids=(),
            family_map={tid: tid for tid in tids},
            median_passing_tool_calls={},
            split_digests={"train": "a", "dev": "b", "test": "c"},
            mde=MDEEstimate(
                n_test=0,
                k_attempts=2,
                estimated_task_sd=0.0,
                mde_95=0.0,
                recommended_k=2,
                sufficient_power=True,
                note="synthetic",
            ),
        )

    coopt_called: list[str] = []

    def _fake_execute_coopt_step(**kwargs: Any) -> tuple[CooptReport, dict[str, list[Any]], int]:
        coopt_called.append(str(kwargs["target"].dataset))
        rep = CooptReport(
            schedule="alternating",
            cycles_completed=1,
            stopped_reason="max_cycles",
            arms={},
            phases=(),
            attribution=CooptInteractionAttribution(
                baseline_score=0.5,
                harness_refined_score=0.6,
                weight_trained_score=0.6,
                co_optimized_score=0.7,
                base_harness_trained_adapter_score=None,
                matched_budget_weights_score=None,
                harness_path_delta=0.1,
                weight_path_delta=0.1,
                coopt_over_weight_trained_delta=0.1,
                total_coopt_delta=0.2,
                interaction_term=None,
                synergy_over_best_single_lever=None,
            ),
            paired_vs_baseline={},
            coopt_beats_baseline=True,
            coopt_regressed_vs_baseline=False,
            adapter_path=None,
            harness_patch=None,
            test_reads=0,
        )
        return rep, {}, 1

    monkeypatch.setattr("actuator.harness.qualify.qualify_tasks", _fake_qualify_tasks)
    monkeypatch.setattr("actuator.recipes.pipeline._execute_coopt_step", _fake_execute_coopt_step)

    res = run_pipeline_recipe(
        pipe,
        out_dir=out_dir,
        overwrite=True,
        hygiene_runner=_mock_hygiene_runner,
        rollout_runner=lambda req: None,
        reflection_lm_fn=lambda prompt: "",
        llm_url="http://127.0.0.1:18000/v1",
    )
    assert res.exit_code == 0
    assert coopt_called and coopt_called[0].startswith("local:")


def test_catalog_starter_recipe_runs_out_of_the_box(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    sample_trace = repo_root / "examples" / "traces" / "repair-sample.jsonl"
    assert sample_trace.is_file()
    raw_sample = sample_trace.read_text(encoding="utf-8")
    assert ("/" + "Users/") not in raw_sample and ("/" + "home/") not in raw_sample

    recipe_path = fetch_catalog("harness/trace-to-tasks-synth")
    loaded = load_recipe_or_pipeline(recipe_path)
    assert isinstance(loaded, PipelineRecipe)
    assert loaded.steps[0].config.get("verify_mode") == "static"

    out_dir = tmp_path / "starter-out"
    res = run_pipeline_recipe(loaded, out_dir=out_dir, overwrite=True)
    assert res.exit_code == 0
    assert res.receipt_path is not None and res.receipt_path.is_file()
    assert res.artifact_path is not None and res.artifact_path.is_dir()
    step_res = json.loads((out_dir / "steps" / "synth_tasks" / "step_result.json").read_text())
    assert step_res["status"] == "ok"
    assert step_res["metrics"]["verify_mode"] == "static"
    assert step_res["metrics"]["passed_count"] >= 1

    # Also verify the bundled sample trace passes full 4-control + mutant local_python synthesis.
    from actuator.harness.task_synth import synthesize_tasks

    local_rep = synthesize_tasks(
        sample_trace,
        tmp_path / "starter-local-py",
        families=("repair",),
        verify_mode="local_python",
        enable_atif_scan=False,
    )
    assert len(local_rep.passed_task_ids) >= 1
    assert local_rep.results[0].mutants_killed >= 1


def test_verifier_hygiene_step_forwards_include_alt_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from actuator.harness.contracts import HygieneReport

    monkeypatch.setattr("actuator.harness.contracts.container_runs_refusal", lambda: None)
    monkeypatch.setattr("actuator.harness.contracts.container_runtime_refusal", lambda: None)

    trace_file = _write_repair_trace(tmp_path / "traces" / "repair_calc.json")
    captured_kwargs: dict[str, Any] = {}

    def _spy_run_verifier_hygiene(task_dirs: Any, **kwargs: Any) -> HygieneReport:
        captured_kwargs.update(kwargs)
        tids = tuple(Path(d).name for d in task_dirs)
        return HygieneReport(
            dataset=str(kwargs.get("dataset") or ""),
            passed_task_ids=tids,
            quarantined=(),
            checked_at="2026-12-14T00:00:00Z",
            unchecked=(),
            checks_total=len(tids),
        )

    monkeypatch.setattr("actuator.harness.hygiene.run_verifier_hygiene", _spy_run_verifier_hygiene)

    out_dir = tmp_path / "hygiene-alt-valid"
    pipe = PipelineRecipe(
        run={"id": "hygiene-alt-valid"},
        steps=(
            StepSpec(
                id="synth",
                kind="task_synth",
                config={
                    "traces": str(trace_file),
                    "families": ["repair"],
                    "verify_mode": "static",
                    "enable_atif_scan": False,
                },
            ),
            StepSpec(
                id="hygiene",
                kind="verifier_hygiene",
                config={
                    "dataset": "$task_synth",
                    "sandbox": "docker",
                    "cache": False,
                    "include_alt_valid": True,
                },
            ),
        ),
        deliver="hygiene",
        report=str(out_dir),
    )
    res = run_pipeline_recipe(pipe, out_dir=out_dir, overwrite=True)
    assert res.exit_code == 0
    assert captured_kwargs.get("include_alt_valid") is True
