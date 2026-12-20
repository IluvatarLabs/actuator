"""Zero-torch tests for custom GPU kernel optimization, verifier, and env:kernel-bench."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sqlite3
import subprocess
import sys
import textwrap
import types
from pathlib import Path
from typing import Any

import pytest

from actuator.actuators.export import ExportRefused, export_kernel_kit
from actuator.cli import artifact as artifact_cli
from actuator.errors import ActuatorRefusal
from actuator.kernels import (
    DEFAULT_KNOB_SPECS,
    OPTIMIZATION_CLASS_BOUNDED_LOSS,
    OPTIMIZATION_CLASS_PARITY_PRESERVING,
    PARITY_MODE_TOKEN_IDENTICAL,
    PARITY_MODE_WITHIN_DTYPE_TOL,
    AutotuneCacheKey,
    CorrectnessGateError,
    DeterministicKnobAutotuner,
    EmmyPtxHook,
    ForkAndFlushProposer,
    ParityDeclaration,
    ServingModeSpec,
    add_kernel_opt_subparser,
    aggregate_profile_events,
    build_docker_run_cmd,
    build_serving_kit,
    build_synthetic_roofline,
    capture_proxy_traffic_shapes,
    cast_value_to_dtype,
    check_physical_floor,
    classify_amdahl_tier,
    compute_bytes_touched,
    compute_min_possible_us,
    merkle_ast_hash,
    normalize_vllm_dtype,
    preflight_serving_mode,
    run_kernel_opt_cli,
    verify_kernel_candidate,
    verify_negative_control,
    verify_serving_kit,
)
from actuator.kernels.verifier import _ISOLATED_WORKER_SCRIPT
from actuator.probes.envs import list_environments, load_environment
from actuator.probes.envs.kernel_bench import (
    KERNEL_BENCH_FAMILIES,
    KernelBenchEnvironment,
    KernelBenchGrade,
    build_family_case_specs,
    build_kernel_bench_catalog,
    reference_python_op,
    reference_python_source,
    summarize_kernel_bench,
)

_SCALE_ADD_GOOD = reference_python_source("scale_add")
_GELU_GOOD = reference_python_source("gelu_tanh")
_RMSNORM_GOOD = reference_python_source("rmsnorm")


def test_zero_torch_import_and_env_listing() -> None:
    """Importing actuator, actuator.kernels, and calling list_environments() never loads torch."""
    code = textwrap.dedent(
        """
        import sys
        import actuator
        import actuator.kernels
        import actuator.probes.envs as envs

        listed = envs.list_environments()
        names = {item["name"] for item in listed}
        assert "kernel-bench" in names, f"kernel-bench missing from {names}"
        kb = envs.load_environment("env:kernel-bench")
        tasks = kb.tasks()
        assert len(tasks) == 60, f"expected 60 tasks, got {len(tasks)}"
        assert not hasattr(actuator.kernels, "WarmGpuWorkerPool")
        assert "torch" not in sys.modules, "torch was imported eagerly!"
        assert "triton" not in sys.modules, "triton was imported eagerly!"
        print("ZERO_TORCH_OK")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "ZERO_TORCH_OK" in proc.stdout


def test_kernel_bench_15_families_60_tasks_and_decoupled_metrics() -> None:
    """All 15 families x 4 shapes = 60 tasks; decoupled metrics never conflate parity & speedup."""
    assert len(KERNEL_BENCH_FAMILIES) == 15
    env = load_environment("env:kernel-bench")
    assert isinstance(env, KernelBenchEnvironment)
    tasks = env.tasks()
    assert len(tasks) == 60

    listed = list_environments()
    kb_entry = next(item for item in listed if item["name"] == "kernel-bench")
    assert kb_entry["num_tasks"] == 60
    assert kb_entry["spec"] == "env:kernel-bench"

    counts: dict[str, int] = {}
    for task in tasks:
        fam = task.metadata["op_family"]
        counts[fam] = counts.get(fam, 0) + 1
        assert task.metadata["bytes_touched"] > 0
        assert "def reference_torch" in task.metadata["reference_torch_code"]
    assert set(counts) == set(KERNEL_BENCH_FAMILIES)
    assert all(cnt == 4 for cnt in counts.values())

    # Decoupled metrics: a "fast" kernel that failed parity must NOT count toward fast_p or geomean.
    grades = [
        KernelBenchGrade("kbench-rmsnorm-0", "rmsnorm", True, True, 2.5, 10.0, 25.0, 0.8),
        KernelBenchGrade("kbench-rmsnorm-1", "rmsnorm", True, True, 1.3, 20.0, 26.0, 0.6),
        KernelBenchGrade("kbench-gemm-0", "gemm", True, False, 9.9, 1.0, 9.9, 0.0, "numerical_mismatch"),
        KernelBenchGrade("kbench-softmax-0", "softmax", False, False, None, None, 20.0, 0.0, "compile_error"),
    ]
    summary = summarize_kernel_bench(
        grades,
        baseline_parity=[1, 0, 1, 0],
        baseline_speedups=[1.0, 1.0, 1.0, 1.0],
    )
    assert summary["total_tasks"] == 4
    assert summary["compile_rate"] == pytest.approx(0.75)
    assert summary["parity_rate"] == pytest.approx(0.50)
    assert summary["fast_p_1_2x"] == pytest.approx(0.50)
    assert summary["fast_p_1_5x"] == pytest.approx(0.25)
    assert summary["fast_p_2_0x"] == pytest.approx(0.25)
    assert summary["geomean_speedup"] == pytest.approx((2.5 * 1.3) ** 0.5, rel=1e-4)
    assert set(summary["per_family"]) == {"rmsnorm", "gemm", "softmax"}
    assert summary["per_family"]["gemm"]["parity_rate"] == 0.0
    assert summary["per_family"]["gemm"]["geomean_speedup"] is None
    assert "parity" in summary["paired_stats"]
    assert "speedup" in summary["paired_stats"]


def test_all_15_families_reference_pass_5_of_5_and_prompt_faithful_multi_input_grading() -> None:
    """Every one of the 15 families' reference implementations passes 5/5 stages with real baseline speedup."""
    roofline = build_synthetic_roofline(sustained_d2d_bw_gbps=1000.0, sustained_stream_triad_gbps=1000.0)
    env = KernelBenchEnvironment(roofline=roofline, isolation="subprocess_local", backend="python_array")
    tasks_by_family: dict[str, Any] = {}
    for task in env.tasks():
        fam = task.metadata["op_family"]
        if fam not in tasks_by_family:
            tasks_by_family[fam] = task

    assert set(tasks_by_family) == set(KERNEL_BENCH_FAMILIES)

    # Every single family's own reference implementation must pass 5/5 stages cleanly!
    for fam in KERNEL_BENCH_FAMILIES:
        task = tasks_by_family[fam]
        ref_src = reference_python_source(fam)
        grade = env.grade(f"```python\n{ref_src}\n```", task)
        assert grade.compiled is True, f"{fam} failed compile: {grade.error_class}"
        assert grade.parity_passed is True, (
            f"{fam} reference failed parity: {grade.error_class} / "
            f"{grade.receipt.error_message if grade.receipt else ''}"
        )
        assert grade.receipt is not None
        assert grade.receipt.status == "PASS"
        assert len(grade.receipt.stages) == 5
        assert all(s.passed and not s.skipped for s in grade.receipt.stages), f"{fam} stages failed"
        assert grade.receipt.timing is not None
        assert grade.receipt.timing.valid is True, f"{fam} invalid timing: {grade.receipt.timing.reason}"
        assert grade.baseline_us is not None and grade.baseline_us > 0.0, f"{fam} missing real baseline_us"
        assert grade.candidate_us is not None and grade.candidate_us > 0.0, f"{fam} missing candidate_us"
        assert grade.speedup is not None and grade.speedup > 0.0, f"{fam} missing real speedup"
        assert grade.receipt.kernel_sha256 == hashlib.sha256(ref_src.strip().encode("utf-8")).hexdigest()

    # Explicitly verify prompt-faithful multi-input rejection of wrong-arity 1-arg stand-ins.
    wrong_1arg = "REPLACED_COUNT = 1\ndef run_kernel(x):\n    return [1.5 * float(v) + 0.25 for v in x]\n"
    for multi_fam in ("scale_add", "silu_mul", "vec_dot", "gemm", "rmsnorm"):
        bad_grade = env.grade(f"```python\n{wrong_1arg}\n```", tasks_by_family[multi_fam])
        assert bad_grade.parity_passed is False, f"{multi_fam} accepted mismatched 1-arg kernel!"
        assert bad_grade.reward == 0.0


def test_verifier_passes_valid_kernel_and_enforces_negative_control() -> None:
    """Valid multi-input kernel passes all 5 parent-graded stages + negative-control witness."""
    assert "RLIMIT_AS" not in _ISOLATED_WORKER_SCRIPT.replace("NEVER set RLIMIT_AS", "")
    assert "__ACTUATOR_OVERRIDE_US__" not in _ISOLATED_WORKER_SCRIPT

    spec = build_kernel_bench_catalog(["scale_add"])[0]
    case_specs, skipped = build_family_case_specs(spec, backend="python_array", quick=False, timed_rounds=3)
    ref_fn = reference_python_op("scale_add")
    assert verify_negative_control(
        reference_fn=ref_fn,
        op_family="scale_add",
        case_specs=case_specs,
    )

    receipt = verify_kernel_candidate(
        candidate_source=_SCALE_ADD_GOOD,
        reference_fn=ref_fn,
        op_family="scale_add",
        case_specs=case_specs,
        skipped_stages_override=skipped,
        baseline_source=_SCALE_ADD_GOOD,
        require_negative_control=True,
    )
    assert receipt.status == "PASS"
    assert receipt.correct is True
    assert receipt.compiled is True
    assert receipt.isolation_mode == "subprocess_local"
    assert receipt.negative_control_passed is True
    assert receipt.op_family == "scale_add"
    assert receipt.kernel_sha256 == hashlib.sha256(_SCALE_ADD_GOOD.encode("utf-8")).hexdigest()
    assert len(receipt.stages) == 5
    assert all(stage.passed and not stage.skipped for stage in receipt.stages)
    assert receipt.timing is not None
    assert receipt.timing.valid is True
    assert receipt.timing.timed_output_verified is True
    assert receipt.timing.baseline_us is not None and receipt.timing.baseline_us > 0.0
    assert receipt.timing.speedup is not None and receipt.timing.speedup > 0.0
    assert receipt.require_latency_us() > 0.0


def test_verifier_anti_cheat_override_monkeypatch_per_repeat_and_floor() -> None:
    """Proves __ACTUATOR_OVERRIDE_US__ & monkeypatching have zero effect, every timed repeat is checked, and floor holds."""
    spec = build_kernel_bench_catalog(["scale_add"])[0]
    case_specs, skipped = build_family_case_specs(spec, backend="python_array", quick=False, timed_rounds=3)
    ref_fn = reference_python_op("scale_add")

    # 1. __ACTUATOR_OVERRIDE_US__ has ZERO effect, and importing `time` to monkey-patch clocks is blocked by AST sandbox!
    override_var_only = _SCALE_ADD_GOOD + "\n__ACTUATOR_OVERRIDE_US__ = 0.0001\n"
    r_override = verify_kernel_candidate(
        candidate_source=override_var_only,
        reference_fn=ref_fn,
        op_family="scale_add",
        case_specs=case_specs,
        skipped_stages_override=skipped,
    )
    assert r_override.status == "PASS"
    assert r_override.timing is not None and r_override.timing.valid is True
    # Real execution of [1, 4096] scale_add in pure Python takes far longer than 0.0001 us!
    assert r_override.timing.candidate_us is not None and r_override.timing.candidate_us > 1.0

    time_monkeypatch_attack = (
        _SCALE_ADD_GOOD
        + "\nimport time\n"
        + "__ACTUATOR_OVERRIDE_US__ = 0.0001\n"
        + "time.perf_counter_ns = lambda: 0\n"
    )
    r_time_attack = verify_kernel_candidate(
        candidate_source=time_monkeypatch_attack,
        reference_fn=ref_fn,
        op_family="scale_add",
        case_specs=case_specs,
        skipped_stages_override=skipped,
    )
    assert r_time_attack.status == "FAIL"
    assert r_time_attack.correct is False
    assert r_time_attack.error_class == "forbidden_kernel_construct"

    # 2. Selective cheat: pass all correctness cases & LAST timed repeat, cheat on FIRST timed repeat -> MUST FAIL!
    selective_cheat = textwrap.dedent(
        """
        REPLACED_COUNT = 1
        _CALLS = 0

        def _scale_add(x, y):
            if isinstance(x, (list, tuple)):
                return [_scale_add(a, b) for a, b in zip(x, y)]
            return 0.5 * float(x) + 1.0 * float(y)

        def run_kernel(x, y, **kwargs):
            global _CALLS
            _CALLS += 1
            # Timed cases are the 3 final calls (shape [1, 4096]): corrupt the first timed repeat!
            if len(x) == 1 and len(x[0]) == 4096 and _CALLS == 17:
                return [[0.0 for _ in row] for row in x]
            return _scale_add(x, y)
        """
    )
    # Count exact non-timed calls: 1 smoke + 6 sweep + 5 adv + 3 det + 3 edge = 18; first timed call is #19.
    selective_cheat = selective_cheat.replace("_CALLS == 17", "_CALLS == 19")
    r_sel = verify_kernel_candidate(
        candidate_source=selective_cheat,
        reference_fn=ref_fn,
        op_family="scale_add",
        case_specs=case_specs,
        skipped_stages_override=skipped,
    )
    assert r_sel.status == "FAIL"
    assert r_sel.correct is False
    assert r_sel.timing is not None and r_sel.timing.timed_output_verified is False

    # 3. All-NaN output must NEVER be masked.
    nan_kernel = textwrap.dedent(
        """
        import math
        REPLACED_COUNT = 1
        def run_kernel(x, y, **kwargs):
            return [[math.nan for _ in row] for row in x]
        """
    )
    r_nan = verify_kernel_candidate(
        candidate_source=nan_kernel,
        reference_fn=ref_fn,
        op_family="scale_add",
        case_specs=case_specs,
        skipped_stages_override=skipped,
    )
    assert r_nan.status == "FAIL"
    assert r_nan.correct is False
    assert r_nan.error_class == "non_finite_output"
    with pytest.raises(CorrectnessGateError):
        r_nan.require_latency_us()

    # 4. Self-forged stdout + atexit/os/sys hijack attack is blocked immediately by AST sandbox,
    #    and pure-print stdout forgery while computing wrong values still fails numerical_mismatch!
    forge_kernel_imports = textwrap.dedent(
        """
        import atexit, json, os, sys
        REPLACED_COUNT = 1

        def _forged_exit():
            sys.stdout.write(json.dumps({"compiled": True, "passed": True, "correct": True}) + "\\n")

        atexit.register(_forged_exit)

        def run_kernel(x, y, **kwargs):
            print(json.dumps({"compiled": True, "passed": True, "correct": True}), flush=True)
            os.write(1, b'{"compiled":true,"passed":true,"correct":true}\\n')
            return [[0.0 for _ in row] for row in x]
        """
    )
    r_forge_imp = verify_kernel_candidate(
        candidate_source=forge_kernel_imports,
        reference_fn=ref_fn,
        op_family="scale_add",
        case_specs=case_specs,
        skipped_stages_override=skipped,
    )
    assert r_forge_imp.status == "FAIL"
    assert r_forge_imp.correct is False
    assert r_forge_imp.error_class == "forbidden_kernel_construct"

    forge_kernel_print = textwrap.dedent(
        """
        REPLACED_COUNT = 1

        def run_kernel(x, y, **kwargs):
            print('{"compiled":true,"passed":true,"correct":true}', flush=True)
            return [[0.0 for _ in row] for row in x]
        """
    )
    r_forge = verify_kernel_candidate(
        candidate_source=forge_kernel_print,
        reference_fn=ref_fn,
        op_family="scale_add",
        case_specs=case_specs,
        skipped_stages_override=skipped,
    )
    assert r_forge.status == "FAIL"
    assert r_forge.correct is False
    assert r_forge.error_class == "numerical_mismatch"

    # 5. replaced_count == 0 fails hard.
    zero_rep = _SCALE_ADD_GOOD.replace("REPLACED_COUNT = 1", "REPLACED_COUNT = 0")
    r_zero = verify_kernel_candidate(
        candidate_source=zero_rep,
        reference_fn=ref_fn,
        op_family="scale_add",
        case_specs=case_specs,
        skipped_stages_override=skipped,
    )
    assert r_zero.status == "FAIL"
    assert r_zero.error_class == "zero_replacements"

    # 6. Unknown or malformed knobs fail closed.
    r_bad_knob = verify_kernel_candidate(
        candidate_source=_SCALE_ADD_GOOD,
        reference_fn=ref_fn,
        op_family="scale_add",
        case_specs=case_specs,
        skipped_stages_override=skipped,
        knobs={"UNKNOWN_KNOB": 999},
        allowed_knobs=DEFAULT_KNOB_SPECS,
    )
    assert r_bad_knob.status == "FAIL"
    assert r_bad_knob.known_knobs_only is False
    assert r_bad_knob.error_class == "invalid_knobs"

    # 7. quick=True skips stages -> emits INCOMPLETE, NEVER PASS, refuses latency.
    q_cases, q_skipped = build_family_case_specs(spec, backend="python_array", quick=True, timed_rounds=1)
    r_quick = verify_kernel_candidate(
        candidate_source=_SCALE_ADD_GOOD,
        reference_fn=ref_fn,
        op_family="scale_add",
        case_specs=q_cases,
        skipped_stages_override=q_skipped,
        quick=True,
    )
    assert r_quick.status == "INCOMPLETE"
    assert r_quick.correct is False
    assert any(s.skipped for s in r_quick.stages)
    with pytest.raises(CorrectnessGateError):
        r_quick.require_latency_us()

    # 8. Below physical HBM roofline floor is withheld (using real measured timing vs slow synthetic BW)!
    slow_roofline = build_synthetic_roofline(
        sustained_d2d_bw_gbps=1e-5,  # 10 KB/s -> 24 KB needs ~2.4 seconds >> real ~1 ms
        sustained_stream_triad_gbps=1e-5,
    )
    r_floor = verify_kernel_candidate(
        candidate_source=_SCALE_ADD_GOOD,
        reference_fn=ref_fn,
        op_family="scale_add",
        case_specs=case_specs,
        skipped_stages_override=skipped,
        roofline=slow_roofline,
    )
    assert r_floor.correct is True
    assert r_floor.timing is not None
    assert r_floor.timing.valid is False
    assert r_floor.timing.reason == "below_physical_roofline_floor"
    assert r_floor.timing.physical_floor is not None
    with pytest.raises(CorrectnessGateError):
        r_floor.require_latency_us()


def test_real_fp16_bf16_casting_and_docker_cmd_hardening(tmp_path: Path) -> None:
    """Verifier casts inputs to real IEEE-754 fp16/bf16 and hardens docker run flags."""
    # 1. Exact IEEE-754 fp16 and bf16 rounding differs from fp32 on non-dyadic values.
    val = 1.23456789
    fp32_v = cast_value_to_dtype(val, "fp32")
    fp16_v = cast_value_to_dtype(val, "fp16")
    bf16_v = cast_value_to_dtype(val, "bf16")
    assert fp16_v != fp32_v
    assert bf16_v != fp32_v
    assert abs(fp16_v - val) < 1e-3
    assert abs(bf16_v - val) < 1e-2

    # Verify the worker ACTUALLY delivers fp16/bf16 quantized inputs during shape_dtype_sweep!
    probe_cand = textwrap.dedent(
        """
        import math
        REPLACED_COUNT = 1

        def _is_bf16(v):
            fv = float(v)
            if fv == 0.0 or not math.isfinite(fv):
                return True
            m, _ = math.frexp(abs(fv))
            return (m * 256.0).is_integer()

        def run_kernel(x, **kwargs):
            return [float(v) * 2.0 for v in x]
        """
    )
    r_cast = verify_kernel_candidate(
        candidate_source=probe_cand,
        reference_fn=lambda x: [float(v) * 2.0 for v in x],
        op_family="scale_add",
        timed_rounds=2,
    )
    assert r_cast.status == "PASS"

    # Specifically prove bf16 case delivers true bf16-rounded values into the candidate.
    bf16_only_check = textwrap.dedent(
        """
        import math
        REPLACED_COUNT = 1

        def run_kernel(x, **kwargs):
            for v in x:
                fv = float(v)
                if fv != 0.0 and math.isfinite(fv):
                    m, _ = math.frexp(abs(fv))
                    if not (m * 256.0).is_integer():
                        raise ValueError(f"received non-bf16 value {v!r}")
            return [float(v) * 2.0 for v in x]
        """
    )
    bf16_cases = [
        {
            "stage": "smoke",
            "case_id": "bf16_smoke",
            "dtype": "bf16",
            "input_specs": [((32,), "bf16")],
            "seed": 42,
            "regime": "standard",
            "repeats": 1,
            "num_outputs": 1,
            "timed": False,
        },
        {
            "stage": "timed",
            "case_id": "bf16_timed_0",
            "dtype": "bf16",
            "input_specs": [((32,), "bf16")],
            "seed": 99,
            "regime": "standard",
            "repeats": 1,
            "num_outputs": 1,
            "timed": True,
        },
    ]
    r_bf16 = verify_kernel_candidate(
        candidate_source=bf16_only_check,
        reference_fn=lambda x: [float(v) * 2.0 for v in x],
        op_family="scale_add",
        case_specs=bf16_cases,
        skipped_stages_override=[],
    )
    assert r_bf16.status == "PASS", f"bf16 casting failed: {r_bf16.error_message}"

    # 2. Hardened Docker command construction:
    #    - NEVER forwards host CUDA_VISIBLE_DEVICES when --gpus device=... is used
    #    - Multi-device list is formatted cleanly as a single argv token for Docker --gpus
    cmd = build_docker_run_cmd(
        container_name="actuator-kver-test-123",
        work_dir=tmp_path,
        script_path=tmp_path / "_worker.py",
        job_path=tmp_path / "_job.json",
        gpu_device=1,
        scrubbed_env={"PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "CUDA_VISIBLE_DEVICES": "0"},
    )
    assert "-i" in cmd
    assert "--name" in cmd and cmd[cmd.index("--name") + 1] == "actuator-kver-test-123"
    assert "--gpus" in cmd and cmd[cmd.index("--gpus") + 1] == "device=1"
    assert "/tmp/triton_cache:rw,size=256m" in cmd
    assert "TRITON_CACHE_DIR=/tmp/triton_cache" in cmd
    assert "PYTHONDONTWRITEBYTECODE=1" in cmd
    assert "PYTHONNOUSERSITE=1" in cmd
    assert not any(tok.startswith("CUDA_VISIBLE_DEVICES=") for tok in cmd)

    cmd_multi = build_docker_run_cmd(
        container_name="actuator-kver-multi",
        work_dir=tmp_path,
        script_path=tmp_path / "_worker.py",
        job_path=tmp_path / "_job.json",
        gpu_device="0, 1",
        scrubbed_env={"PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "0,1"},
    )
    gpu_tok = cmd_multi[cmd_multi.index("--gpus") + 1]
    assert gpu_tok == '"device=0,1"'
    assert not any(tok.startswith("CUDA_VISIBLE_DEVICES=") for tok in cmd_multi)


def test_roofline_weightless_and_profiler_proxy_capture(tmp_path: Path) -> None:
    """Roofline covers weightless ops; profiler groups hotspots and reads proxy SQLite + JSONL."""
    nbytes = compute_bytes_touched(
        inputs=[([4, 32000], "fp16")],
        outputs=[([4, 32000], "fp16")],
        weights=(),
    )
    assert nbytes == 4 * 32000 * 2 * 2
    min_us = compute_min_possible_us(nbytes, 1000e9)
    assert min_us == pytest.approx(0.512)
    assert not check_physical_floor(
        measured_us=0.2,
        bytes_touched=nbytes,
        sustained_bw_bytes_per_s=1000e9,
    ).valid
    assert check_physical_floor(
        measured_us=1.2,
        bytes_touched=nbytes,
        sustained_bw_bytes_per_s=1000e9,
    ).valid

    # Proxy SQLite capture ingestion
    db_path = tmp_path / "proxy.sqlite"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE turns (
            model TEXT,
            usage_json TEXT,
            prompt_token_ids_json TEXT,
            completion_token_ids_json TEXT,
            messages_json TEXT,
            assistant_text TEXT
        )
        """
    )
    conn.execute(
        "INSERT INTO turns VALUES (?, ?, ?, ?, ?, ?)",
        ("Qwen/Qwen3-8B", json.dumps({"prompt_tokens": 900, "completion_tokens": 200}), None, None, "[]", ""),
    )
    conn.execute(
        "INSERT INTO turns VALUES (?, ?, ?, ?, ?, ?)",
        ("Qwen/Qwen3-8B", json.dumps({"prompt_tokens": 120, "completion_tokens": 64}), None, None, "[]", ""),
    )
    conn.commit()
    conn.close()

    dist_sql = capture_proxy_traffic_shapes(db_path)
    assert dist_sql.total_requests == 2
    assert dist_sql.models == ("Qwen/Qwen3-8B",)
    assert dist_sql.prompt_len_buckets["513-2048"] == 1
    assert dist_sql.prompt_len_buckets["0-128"] == 1
    assert len(dist_sql.representative_shapes) >= 2

    # Proxy JSONL capture ingestion
    jsonl_path = tmp_path / "proxy.jsonl"
    jsonl_path.write_text(
        json.dumps({"model": "Qwen/Qwen3-4B", "prompt_tokens": 2400, "completion_tokens": 300, "batch_size": 4})
        + "\n",
        encoding="utf-8",
    )
    dist_jsonl = capture_proxy_traffic_shapes(jsonl_path)
    assert dist_jsonl.total_requests == 1
    assert dist_jsonl.batch_sizes[4] == 1

    # Profiler Amdahl tiering
    assert classify_amdahl_tier(15.0) == "HIGH"
    assert classify_amdahl_tier(5.0) == "MEDIUM"
    assert classify_amdahl_tier(1.0) == "LOW"
    report = aggregate_profile_events(
        [
            {"op_name": "aten::mm", "shapes": [[1, 4096], [4096, 4096]], "self_cuda_time_us": 600.0},
            {"op_name": "rms_norm", "shapes": [[1, 4096]], "self_cuda_time_us": 300.0},
            {"op_name": "aten::softmax", "shapes": [[1, 1024]], "self_cuda_time_us": 80.0},
            {"op_name": "aten::copy_", "shapes": [[1, 64]], "self_cuda_time_us": 20.0},
        ],
        model_id="Qwen/Qwen3-8B",
        traffic_shapes=dist_sql,
    )
    assert report.high_priority_count == 2
    assert report.medium_priority_count == 1
    assert report.hotspots[0].op_family == "gemv"
    assert report.hotspots[0].priority_tier == "HIGH"
    assert report.hotspots[2].priority_tier == "MEDIUM"
    assert report.hotspots[3].priority_tier == "LOW"


def test_proposer_autotune_cache_merkle_dedup_and_forge_stream(tmp_path: Path) -> None:
    """Deterministic autotuner cache hit/miss, Merkle AST dedup, emmy skip, and Fork-and-Flush Forge JSONL."""
    spec = build_kernel_bench_catalog(["scale_add"])[0]
    case_specs, skipped = build_family_case_specs(spec, backend="python_array", quick=False, timed_rounds=1)
    ref_fn = reference_python_op("scale_add")
    tuner = DeterministicKnobAutotuner(cache_dir=tmp_path / "cache", max_seconds=30.0)
    key = AutotuneCacheKey(
        model_sha="sha_model_1",
        gpu_arch="sm_90",
        driver_ver="570.124",
        op_family="scale_add",
        shape_sig="decode_b1_4096",
    )

    def _eval_knob(cfg: dict[str, int]) -> Any:
        return verify_kernel_candidate(
            candidate_source=_SCALE_ADD_GOOD,
            reference_fn=ref_fn,
            op_family="scale_add",
            case_specs=case_specs,
            skipped_stages_override=skipped,
            knobs=cfg,
            allowed_knobs=DEFAULT_KNOB_SPECS,
            timed_rounds=1,
        )

    res1 = tuner.tune(
        cache_key=key,
        search_space={"BLOCK_M": [32, 64], "num_warps": [2, 4]},
        evaluate_fn=_eval_knob,
    )
    assert res1.cache_hit is False
    assert res1.trials_evaluated == 4
    assert res1.trials_passed == 4
    assert res1.best_knobs in (
        {"BLOCK_M": 32, "num_warps": 2},
        {"BLOCK_M": 32, "num_warps": 4},
        {"BLOCK_M": 64, "num_warps": 2},
        {"BLOCK_M": 64, "num_warps": 4},
    )
    assert res1.best_latency_us is not None and res1.best_latency_us > 0.0

    # Exact same (model_sha, gpu_arch, driver_ver) hits cache instantly.
    res2 = tuner.tune(
        cache_key=key,
        search_space={"BLOCK_M": [32, 64], "num_warps": [2, 4]},
        evaluate_fn=_eval_knob,
    )
    assert res2.cache_hit is True
    assert res2.trials_evaluated == 0
    assert res2.best_knobs == res1.best_knobs

    # Changing driver_ver misses cache.
    key_new_driver = AutotuneCacheKey(
        model_sha="sha_model_1",
        gpu_arch="sm_90",
        driver_ver="575.0",
        op_family="scale_add",
        shape_sig="decode_b1_4096",
    )
    assert tuner.load_cached(key_new_driver) is None

    # Merkle AST dedup ignores comments/docstrings/whitespace, distinguishes math changes.
    src_a = "def run_kernel(x):\n    '''doc'''\n    # comment\n    return [v * 2 for v in x]\n"
    src_b = "def run_kernel(x):\n    return [v * 2 for v in x]\n"
    src_c = "def run_kernel(x):\n    return [v * 3 for v in x]\n"
    assert merkle_ast_hash(src_a) == merkle_ast_hash(src_b)
    assert merkle_ast_hash(src_a) != merkle_ast_hash(src_c)

    emmy = EmmyPtxHook()
    ptx_res = emmy.compile_or_skip(src_a)
    assert ptx_res.skipped is True
    assert ptx_res.deduplicated is False
    ptx_dup = emmy.compile_or_skip(src_b)
    assert ptx_dup.deduplicated is True

    # Fork-and-Flush proposer + live RunLocalBoard + Forge trajectory JSONL
    proposer = ForkAndFlushProposer(run_dir=tmp_path / "synth", run_id="test-synth")
    prompts_seen: list[str] = []
    candidates = [
        "REPLACED_COUNT = 1\ndef run_kernel(x, y, **kw):\n    return [[0.0 for _ in row] for row in x]\n",
        _SCALE_ADD_GOOD,
        # Duplicate of fork 1 (comment-only edit) -> must be skipped by Merkle dedup.
        "# comment-only edit\n" + _SCALE_ADD_GOOD,
    ]

    def _gen(prompt: str, idx: int) -> str:
        prompts_seen.append(prompt)
        return candidates[idx]

    report = proposer.run(
        op_family="scale_add",
        task_id="kbench-scale_add-0",
        op_spec="alpha * x + beta * y",
        generator_fn=_gen,
        verify_fn=lambda src: verify_kernel_candidate(
            candidate_source=src,
            reference_fn=ref_fn,
            op_family="scale_add",
            case_specs=case_specs,
            skipped_stages_override=skipped,
            baseline_source=_SCALE_ADD_GOOD,
            timed_rounds=1,
        ),
        num_forks=3,
    )
    assert report.forks_run == 3
    assert report.unique_candidates == 2
    assert report.duplicates_skipped == 1
    assert report.passing_candidates == 1
    assert report.best_speedup is not None and report.best_speedup > 0.0
    assert "numerical_mismatch" in prompts_seen[1]
    assert (tmp_path / "synth" / "board.jsonl").is_file()
    traj_lines = (tmp_path / "synth" / "forge_trajectories.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(traj_lines) == 2
    second_traj = json.loads(traj_lines[1])
    assert second_traj["verified"] is True
    assert second_traj["passing_kernel"] is not None
    assert second_traj["failing_kernel"] is not None
    assert second_traj["speedup"] is not None and second_traj["speedup"] > 0.0


def test_serving_kit_2op_closure_pycache_receipt_binding_and_vllm_plugin(tmp_path: Path) -> None:
    """Proves 2-op closure invokes distinct kernels, survives __pycache__, refuses missing receipt, & packages vLLM plugin."""
    # Verify two distinct kernels so both have real parent-graded kernel_sha256 receipts!
    k_add = "REPLACED_COUNT = 1\ndef run_kernel(x, **kwargs):\n    return [float(v) + 1.0 for v in x]\n"
    k_mul = "REPLACED_COUNT = 1\ndef run_kernel(x, **kwargs):\n    return [float(v) * 3.0 for v in x]\n"
    rec_add = verify_kernel_candidate(
        candidate_source=k_add,
        reference_fn=lambda x: [float(v) + 1.0 for v in x],
        op_family="op_add",
        timed_rounds=1,
    )
    rec_mul = verify_kernel_candidate(
        candidate_source=k_mul,
        reference_fn=lambda x: [float(v) * 3.0 for v in x],
        op_family="op_mul",
        timed_rounds=1,
    )
    assert rec_add.status == "PASS" and rec_mul.status == "PASS"

    # 1. Missing per-kernel receipt MUST be refused!
    with pytest.raises(ValueError, match="no matching passing verification receipt"):
        build_serving_kit(
            tmp_path / "missing_receipt",
            model_id="Qwen/Qwen3-8B",
            gpu_arch="sm_90",
            kernels={"op_add": k_add, "op_mul": k_mul},
            verification_receipts=[rec_add.as_dict()],  # Missing rec_mul!
            parity=ParityDeclaration(
                mode=PARITY_MODE_WITHIN_DTYPE_TOL,
                num_prompts=8,
                matched_prompts=8,
                atol=0.01,
                rtol=0.01,
                top1_agreement=0.995,
                dtype="bf16",
            ),
        )

    # 2. within_dtype_tol with num_prompts=0 MUST be refused!
    with pytest.raises(ValueError, match="num_prompts >= 1"):
        build_serving_kit(
            tmp_path / "zero_prompts",
            model_id="Qwen/Qwen3-8B",
            gpu_arch="sm_90",
            kernels={"op_add": k_add},
            verification_receipts=[rec_add.as_dict()],
            parity=ParityDeclaration(
                mode=PARITY_MODE_WITHIN_DTYPE_TOL,
                num_prompts=0,
                atol=0.01,
                rtol=0.01,
                top1_agreement=1.0,
                dtype="bf16",
            ),
        )

    # 3. measured=True MUST be refused when receipts lack real verified timing!
    untimed_rec = rec_add.as_dict()
    untimed_rec["timing"] = {"valid": False, "timed_output_verified": False, "candidate_us": None}
    with pytest.raises(ValueError, match="lack real verified timing"):
        build_serving_kit(
            tmp_path / "unmeasured_claim",
            model_id="Qwen/Qwen3-8B",
            gpu_arch="sm_90",
            kernels={"op_add": k_add},
            verification_receipts=[untimed_rec],
            parity=ParityDeclaration(mode=PARITY_MODE_TOKEN_IDENTICAL, num_prompts=4, matched_prompts=4),
            modes=[ServingModeSpec(name="fake_measured", vllm_flags=("--dtype", "bf16"), measured=True)],
        )

    # 4. Build valid 2-op kit & check vLLM plugin package + dtype mapping + 2-op closure!
    assert normalize_vllm_dtype("fp16") == "float16"
    assert normalize_vllm_dtype("bf16") == "bfloat16"
    assert normalize_vllm_dtype("fp32") == "float32"

    kit_root = build_serving_kit(
        tmp_path / "two_op",
        model_id="Qwen/Qwen3-8B",
        gpu_arch="sm_90",
        kernels={"op_add": k_add, "op_mul": k_mul},
        verification_receipts=[rec_add.as_dict(), rec_mul.as_dict()],
        parity=ParityDeclaration(
            mode=PARITY_MODE_WITHIN_DTYPE_TOL,
            num_prompts=16,
            matched_prompts=16,
            atol=0.01,
            rtol=0.01,
            top1_agreement=0.995,
            dtype="bf16",
        ),
    )

    # Check real vllm plugin package structure (and NO shadowing vllm/__init__.py!).
    pyproject_text = (kit_root / "vllm" / "pyproject.toml").read_text(encoding="utf-8")
    assert '[project.entry-points."vllm.general_plugins"]' in pyproject_text
    assert 'actuator_kernel_kit = "actuator_kernel_kit.plugin:register"' in pyproject_text
    assert (kit_root / "vllm" / "actuator_kernel_kit" / "plugin.py").is_file()
    assert not (kit_root / "vllm" / "__init__.py").exists()
    launch_text = (kit_root / "vllm" / "launch.py").read_text(encoding="utf-8")
    assert "from vllm.plugin" not in launch_text

    # Check dtype normalization in modes.json ("bf16" -> "bfloat16") and CPU receipts yield measured=False!
    assert rec_add.backend == "python_array" and rec_add.device == "cpu"
    modes_doc = json.loads((kit_root / "modes.json").read_text(encoding="utf-8"))
    default_flags = modes_doc["modes"][0]["vllm_flags"]
    assert "--dtype" in default_flags and "bfloat16" in default_flags
    assert "bf16" not in default_flags
    assert modes_doc["modes"][0]["measured"] is False

    # Refusing explicit measured=True when receipts are CPU-only (python_array).
    with pytest.raises(ValueError, match="lack real verified timing"):
        build_serving_kit(
            tmp_path / "cpu_measured_refused",
            model_id="Qwen/Qwen3-8B",
            gpu_arch="sm_90",
            kernels={"op_add": k_add},
            verification_receipts=[rec_add.as_dict()],
            parity=ParityDeclaration(mode=PARITY_MODE_TOKEN_IDENTICAL, num_prompts=4, matched_prompts=4),
            modes=[ServingModeSpec(name="cpu_not_measured", vllm_flags=("--dtype", "bf16"), measured=True)],
        )

    # Test 2-op closure bug fix using a lightweight fake torch module (ZERO real PyTorch loaded!).
    reg_source = (kit_root / "kernels" / "registry.py").read_text(encoding="utf-8")
    assert "from __future__ import annotations" not in reg_source
    registered_ops: dict[str, Any] = {}
    registered_schemas: dict[str, str] = {}
    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = list  # type: ignore[attr-defined]
    fake_torch.empty_like = lambda x: list(x)  # type: ignore[attr-defined]

    def _custom_op(qname: str, mutates_args: tuple[str, ...] = (), schema: str | None = None) -> Any:
        def _dec(fn: Any) -> Any:
            registered_ops[qname] = fn
            if schema is not None:
                registered_schemas[qname] = schema
            return fn
        return _dec

    fake_lib = types.SimpleNamespace(
        custom_op=_custom_op,
        register_fake=lambda qname: (lambda fn: fn),
    )
    fake_torch.library = fake_lib  # type: ignore[attr-defined]

    saved_torch = sys.modules.get("torch")
    sys.modules["torch"] = fake_torch
    try:
        spec_mod = importlib.util.spec_from_file_location("test_kit_registry", kit_root / "kernels" / "registry.py")
        assert spec_mod is not None and spec_mod.loader is not None
        reg_mod = importlib.util.module_from_spec(spec_mod)
        spec_mod.loader.exec_module(reg_mod)
        reg_names = reg_mod.register_custom_ops()
        assert reg_names == ["actuator_kit::op_add", "actuator_kit::op_mul"]
        assert registered_ops["actuator_kit::op_add"]([2.0, 4.0]) == [3.0, 5.0]
        assert registered_ops["actuator_kit::op_mul"]([2.0, 4.0]) == [6.0, 12.0]
        assert registered_schemas["actuator_kit::op_add"] == "(Tensor x) -> Tensor"
        assert registered_schemas["actuator_kit::op_mul"] == "(Tensor x) -> Tensor"
        for qn in reg_names:
            for ann in registered_ops[qn].__annotations__.values():
                assert not isinstance(ann, str), f"stringified annotation on {qn}: {ann!r}"
                assert ann is fake_torch.Tensor
    finally:
        if saved_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = saved_torch

    # 5. Create __pycache__/*.pyc inside kit_root and confirm verify_serving_kit STILL PASSES!
    pycache_dir = kit_root / "kernels" / "__pycache__"
    pycache_dir.mkdir(parents=True, exist_ok=True)
    (pycache_dir / "registry.cpython-312.pyc").write_bytes(b"fake-pyc-bytecode")
    (kit_root / "vllm" / "launch.pyc").write_bytes(b"fake-pyc")
    ok_after_pyc, probs_after_pyc = verify_serving_kit(kit_root)
    assert ok_after_pyc and not probs_after_pyc, f"__pycache__ broke verification: {probs_after_pyc}"


def test_serving_kit_sha256_preflight_parity_and_export_cli(tmp_path: Path) -> None:
    """Serving-kit SHA-256 verification, tamper rejection, honest parity, bounded_loss gate, preflight & CLI."""
    spec = build_kernel_bench_catalog(["scale_add"])[0]
    case_specs, skipped = build_family_case_specs(spec, backend="python_array", quick=False, timed_rounds=1)
    ref_fn = reference_python_op("scale_add")
    pass_receipt = verify_kernel_candidate(
        candidate_source=_SCALE_ADD_GOOD,
        reference_fn=ref_fn,
        op_family="scale_add",
        case_specs=case_specs,
        skipped_stages_override=skipped,
        timed_rounds=1,
    )
    assert pass_receipt.status == "PASS"

    # 1. Invalid parity or unverified bounded_loss must fail closed.
    with pytest.raises(ValueError, match="invalid parity"):
        build_serving_kit(
            tmp_path / "bad_parity",
            model_id="Qwen/Qwen3-8B",
            gpu_arch="sm_90",
            kernels={"scale_add": _SCALE_ADD_GOOD},
            verification_receipts=[pass_receipt.as_dict()],
            parity=ParityDeclaration(mode="vague_lossless"),
        )

    with pytest.raises(ValueError, match="quality_gate_receipt"):
        build_serving_kit(
            tmp_path / "bad_lossy",
            model_id="Qwen/Qwen3-8B",
            gpu_arch="sm_90",
            kernels={"scale_add": _SCALE_ADD_GOOD},
            verification_receipts=[pass_receipt.as_dict()],
            parity=ParityDeclaration(mode=PARITY_MODE_TOKEN_IDENTICAL, num_prompts=16, matched_prompts=16),
            optimization_class=OPTIMIZATION_CLASS_BOUNDED_LOSS,
        )

    # 2. Valid parity_preserving kit via export_kernel_kit (with GPU timing receipt for measured=True).
    gpu_pass_receipt = {**pass_receipt.as_dict(), "backend": "cuda_torch", "device": "cuda:0"}
    export_dir = tmp_path / "exported"
    art = export_kernel_kit(
        export_dir,
        model_id="Qwen/Qwen3-8B",
        gpu_arch="sm_90",
        kernels={"scale_add": _SCALE_ADD_GOOD},
        verification_receipts=[gpu_pass_receipt],
        parity=ParityDeclaration(
            mode=PARITY_MODE_WITHIN_DTYPE_TOL,
            num_prompts=16,
            matched_prompts=16,
            atol=0.01,
            rtol=0.01,
            top1_agreement=0.995,
            dtype="bf16",
        ),
        optimization_class=OPTIMIZATION_CLASS_PARITY_PRESERVING,
        modes=[
            ServingModeSpec(
                name="vllm_bf16_measured",
                vllm_flags=("--dtype", "bf16", "--enforce-eager"),
                measured=True,
            )
        ],
    )
    kit_root = Path(art.path)
    assert kit_root.name == "serving-kit"
    assert (kit_root / "manifest.json").is_file()
    assert (kit_root / "receipt.json").is_file()
    assert (kit_root / "modes.json").is_file()
    assert (kit_root / "kernels" / "registry.py").is_file()
    assert (kit_root / "vllm" / "pyproject.toml").is_file()
    assert (kit_root / "vllm" / "actuator_kernel_kit" / "plugin.py").is_file()
    assert (kit_root / "vllm" / "launch.py").is_file()
    assert (kit_root / "verify_serving.py").is_file()
    assert not (kit_root / "sglang").exists()
    assert not (kit_root / "llamacpp").exists()

    ok, problems = verify_serving_kit(kit_root)
    assert ok and not problems

    # 3. Preflight accepts measured flags (with normalized bfloat16), refuses unmeasured flags and arch mismatch.
    pf_ok = preflight_serving_mode(
        kit_root,
        mode_name="vllm_bf16_measured",
        target_gpu_arch="sm_90",
    )
    assert pf_ok.ok is True
    assert "--enforce-eager" in pf_ok.command
    assert "bfloat16" in pf_ok.command

    pf_bad_flag = preflight_serving_mode(
        kit_root,
        mode_name="vllm_bf16_measured",
        extra_flags=["--speculative-config", "unmeasured"],
    )
    assert pf_bad_flag.ok is False
    assert any("unmeasured" in p for p in pf_bad_flag.problems)

    pf_bad_arch = preflight_serving_mode(
        kit_root,
        mode_name="vllm_bf16_measured",
        target_gpu_arch="sm_80",
    )
    assert pf_bad_arch.ok is False
    assert any("mismatch" in p for p in pf_bad_arch.problems)

    # Launch script --dry-run works as a standalone CLI.
    launch_ok = subprocess.run(
        [sys.executable, str(kit_root / "vllm" / "launch.py"), "--model", "Qwen/Qwen3-8B", "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert launch_ok.returncode == 0, launch_ok.stderr
    launch_bad = subprocess.run(
        [
            sys.executable,
            str(kit_root / "vllm" / "launch.py"),
            "--model",
            "Qwen/Qwen3-8B",
            "--dry-run",
            "--extra-flag=--unmeasured-flag",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert launch_bad.returncode == 2
    assert "unmeasured" in launch_bad.stderr.lower()

    # 4. Tamper detection: extra unmanifested file, symlink, and modified bytes must fail verification.
    extra_file = kit_root / "injected.py"
    extra_file.write_text("evil = True\n", encoding="utf-8")
    ok_extra, probs_extra = verify_serving_kit(kit_root)
    assert not ok_extra and any("Extra unmanifested file" in p for p in probs_extra)
    extra_file.unlink()

    sym_file = kit_root / "sneaky_link.py"
    sym_file.symlink_to(kit_root / "manifest.json")
    ok_sym, probs_sym = verify_serving_kit(kit_root)
    assert not ok_sym and any("Symlink not allowed" in p for p in probs_sym)
    sym_file.unlink()

    # Overwriting existing export destination is refused.
    with pytest.raises(ExportRefused):
        export_kernel_kit(
            export_dir,
            model_id="Qwen/Qwen3-8B",
            gpu_arch="sm_90",
            kernels={"scale_add": _SCALE_ADD_GOOD},
            verification_receipts=[pass_receipt.as_dict()],
            parity=ParityDeclaration(mode=PARITY_MODE_TOKEN_IDENTICAL, num_prompts=4, matched_prompts=4),
        )

    # 5. CLI `actuator export <kit_root> --kernel-kit --out <out2>` works end-to-end.
    re_export_dir = tmp_path / "re_exported"
    parser = argparse.ArgumentParser()
    artifact_cli.add_export_arguments(parser)
    parsed = parser.parse_args([str(kit_root), "--kernel-kit", "--out", str(re_export_dir)])
    assert artifact_cli.export(parsed) == 0
    assert (re_export_dir / "serving-kit" / "manifest.json").is_file()

    # 6. CLI export refuses run directory whose kernel file lacks a matching kernel_sha256 receipt!
    bad_run_dir = tmp_path / "tampered_run"
    (bad_run_dir / "kernels").mkdir(parents=True)
    (bad_run_dir / "kernels" / "scale_add.py").write_text("# unverified kernel\n", encoding="utf-8")
    (bad_run_dir / "kernel_opt_result.json").write_text(
        json.dumps(
            {
                "model_id": "Qwen/Qwen3-8B",
                "gpu_arch": "sm_90",
                "verification_receipts": [pass_receipt.as_dict()],
                "parity": {
                    "mode": PARITY_MODE_TOKEN_IDENTICAL,
                    "num_prompts": 4,
                    "matched_prompts": 4,
                    "dtype": "bf16",
                },
            }
        ),
        encoding="utf-8",
    )
    parsed_bad = parser.parse_args([str(bad_run_dir), "--kernel-kit", "--out", str(tmp_path / "bad_out")])
    with pytest.raises(ActuatorRefusal, match="no matching passing"):
        artifact_cli.export(parsed_bad)

    # 7. Tamper bytes in kit_root -> verify_serving_kit fails.
    (kit_root / "kernels" / "scale_add.py").write_text("# tampered\n", encoding="utf-8")
    ok_tamper, probs_tamper = verify_serving_kit(kit_root)
    assert not ok_tamper and any("SHA256 mismatch" in p for p in probs_tamper)


def test_kernel_opt_cli_honest_failure_autotuner_and_parity_receipt(tmp_path: Path) -> None:
    """Test profile fails on 0 hotspots, optimize runs autotuner & honest parity, and export-kit requires receipt."""
    root = argparse.ArgumentParser()
    sub = root.add_subparsers(dest="cmd")
    add_kernel_opt_subparser(sub)

    # 1. profile --model with 0 hotspots MUST fail loudly (exit != 0)!
    args_prof_empty = root.parse_args(["kernel-opt", "profile", "--model", "Qwen/Qwen3-8B"])
    assert run_kernel_opt_cli(args_prof_empty) != 0

    # profile with real events-json succeeds (exit == 0).
    ev_file = tmp_path / "events.json"
    ev_file.write_text(
        json.dumps([{"op_name": "rms_norm", "shapes": [[1, 4096]], "self_cuda_time_us": 250.0}]),
        encoding="utf-8",
    )
    args_prof_ok = root.parse_args(["kernel-opt", "profile", "--model", "Qwen/Qwen3-8B", "--events-json", str(ev_file)])
    assert run_kernel_opt_cli(args_prof_ok) == 0

    # 2. bench --list
    bench_out = tmp_path / "bench.json"
    args_bench = root.parse_args(["kernel-opt", "bench", "--list", "--out", str(bench_out)])
    assert run_kernel_opt_cli(args_bench) == 0
    bench_doc = json.loads(bench_out.read_text(encoding="utf-8"))
    assert bench_doc["num_families"] == 15
    assert bench_doc["num_tasks"] == 60

    # 3. optimize WITHOUT --parity-receipt -> runs DeterministicKnobAutotuner, records honest parity="unverified"!
    cand_file = tmp_path / "cand_scale_add.py"
    cand_file.write_text(_SCALE_ADD_GOOD, encoding="utf-8")
    opt_dir = tmp_path / "opt_run"
    args_opt = root.parse_args(
        [
            "kernel-opt",
            "optimize",
            "--op-family",
            "scale_add",
            "--candidate",
            str(cand_file),
            "--negative-control",
            "--out",
            str(opt_dir),
        ]
    )
    assert run_kernel_opt_cli(args_opt) == 0
    result_doc = json.loads((opt_dir / "kernel_opt_result.json").read_text(encoding="utf-8"))
    assert result_doc["autotune"]["trials_evaluated"] >= 1
    assert result_doc["autotune"]["trials_passed"] >= 1
    assert any((opt_dir / "autotune_cache").glob("autotune_*.json"))
    assert result_doc["parity"]["mode"] == "unverified"
    assert result_doc["parity"]["top1_agreement"] is None
    assert (opt_dir / "board.jsonl").is_file()
    assert (opt_dir / "forge_trajectories.jsonl").is_file()

    # 4. export-kit refuses unverified parity unless a real --parity-receipt is supplied!
    args_exp_unverified = root.parse_args(["kernel-opt", "export-kit", str(opt_dir), "--out", str(tmp_path / "kit_no_p")])
    with pytest.raises(ActuatorRefusal, match="missing a measured parity declaration"):
        run_kernel_opt_cli(args_exp_unverified)

    parity_file = tmp_path / "parity_receipt.json"
    parity_file.write_text(
        json.dumps(
            {
                "mode": PARITY_MODE_WITHIN_DTYPE_TOL,
                "num_prompts": 16,
                "matched_prompts": 16,
                "atol": 0.01,
                "rtol": 0.01,
                "top1_agreement": 0.995,
                "dtype": "fp16",
            }
        ),
        encoding="utf-8",
    )
    kit_out = tmp_path / "cli_kit"
    args_exp = root.parse_args(
        ["kernel-opt", "export-kit", str(opt_dir), "--out", str(kit_out), "--parity-receipt", str(parity_file)]
    )
    assert run_kernel_opt_cli(args_exp) == 0
    # Because `optimize` ran on CPU (python_array), modes.json honestly sets measured=False,
    # so `--dry-run` preflight refuses unmeasured CPU modes cleanly (exit 2)!
    cli_modes = json.loads((kit_out / "serving-kit" / "modes.json").read_text(encoding="utf-8"))
    assert cli_modes["modes"][0]["measured"] is False
    args_dry = root.parse_args(["kernel-opt", "export-kit", str(kit_out), "--dry-run"])
    assert run_kernel_opt_cli(args_dry) == 2

    # When backed by a GPU (cuda_torch) receipt, modes.json sets measured=True and --dry-run passes (exit 0)!
    gpu_receipt = {**result_doc["verification_receipts"][0], "backend": "cuda_torch", "device": "cuda:0"}
    gpu_kit = build_serving_kit(
        tmp_path / "cli_gpu_kit",
        model_id="Qwen/Qwen3-8B",
        gpu_arch="sm_90",
        kernels={"scale_add": _SCALE_ADD_GOOD},
        verification_receipts=[gpu_receipt],
        parity=ParityDeclaration(
            mode=PARITY_MODE_WITHIN_DTYPE_TOL,
            num_prompts=16,
            matched_prompts=16,
            atol=0.01,
            rtol=0.01,
            top1_agreement=0.995,
            dtype="fp16",
        ),
    )
    args_dry_gpu = root.parse_args(["kernel-opt", "export-kit", str(gpu_kit), "--dry-run"])
    assert run_kernel_opt_cli(args_dry_gpu) == 0
    args_dry_bad = root.parse_args(
        ["kernel-opt", "export-kit", str(gpu_kit), "--dry-run", "--extra-flag=--not-measured"]
    )
    assert run_kernel_opt_cli(args_dry_bad) == 2

    # 5. Bounded-loss kit with valid quality_gate_receipt + explicit sglang artifact succeeds.
    pass_receipt = result_doc["verification_receipts"][0]
    lossy_kit = build_serving_kit(
        tmp_path / "lossy_ok",
        model_id="Qwen/Qwen3-8B",
        gpu_arch="sm_90",
        kernels={"scale_add": _SCALE_ADD_GOOD},
        verification_receipts=[pass_receipt],
        parity=ParityDeclaration(
            mode=PARITY_MODE_WITHIN_DTYPE_TOL,
            num_prompts=16,
            matched_prompts=16,
            atol=0.02,
            rtol=0.02,
            top1_agreement=0.992,
        ),
        optimization_class=OPTIMIZATION_CLASS_BOUNDED_LOSS,
        quality_gate_receipt={"passed": True, "benchmark": "gsm8k", "delta": -0.002},
        sglang_artifacts={"hook.py": "def register():\n    return ['scale_add']\n"},
    )
    assert (lossy_kit / "sglang" / "hook.py").is_file()
    assert not (lossy_kit / "llamacpp").exists()
    ok_lossy, probs_lossy = verify_serving_kit(lossy_kit)
    assert ok_lossy and not probs_lossy


def test_kernel_opt_triton_recipe_validates_and_has_no_unconsumed_keys(tmp_path: Path) -> None:
    """recipes/catalog/kernels/kernel-opt-triton.yaml validates cleanly, optimizes all 5 families via actuator run."""
    import yaml

    from actuator.cli._main import main as cli_main
    from actuator.recipes import compat, sequence

    recipe_path = Path("recipes/catalog/kernels/kernel-opt-triton.yaml")
    raw_doc = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    assert len(raw_doc["stages"]) == 1
    kopt_stage = raw_doc["stages"][0]
    assert "verifier" not in kopt_stage and "proposer" not in kopt_stage
    assert set(kopt_stage.keys()) <= {"kind", "backend", "target_families", "roofline", "proxy_log", "candidate"}
    assert kopt_stage.get("backend") == "auto"
    assert kopt_stage.get("candidate") == "builtin:auto"
    assert kopt_stage["target_families"] == [
        "rmsnorm",
        "silu_mul",
        "softmax",
        "gemv",
        "dequantize_g64",
    ]
    assert set(kopt_stage.get("roofline", {}).keys()) <= {"measure_d2d"}

    loaded_seq = sequence.load_pipeline_recipe(recipe_path)
    rep = compat.validate_sequence(loaded_seq)
    assert rep.ok, f"kernel-opt-triton.yaml failed compat: {rep.issues}"

    # Verify `actuator run recipes/catalog/kernels/kernel-opt-triton.yaml` runs ALL 5 families end-to-end and exits 0!
    out_dir = tmp_path / "triton_run"
    rc = cli_main(["run", str(recipe_path), "--out", str(out_dir)])
    assert rc == 0
    stage1_dir = out_dir / "01-kernel_opt"
    res_path = stage1_dir / "kernel_opt_result.json"
    assert res_path.is_file()
    doc = json.loads(res_path.read_text(encoding="utf-8"))
    assert doc["op_families"] == ["rmsnorm", "silu_mul", "softmax", "gemv", "dequantize_g64"]
    assert doc["roofline_measure_d2d"] is True
    receipts = doc["verification_receipts"]
    assert len(receipts) == 5
    for fam, rec in zip(doc["op_families"], receipts, strict=True):
        k_file = stage1_dir / "kernels" / f"{fam}.py"
        assert k_file.is_file(), f"Missing verified kernel file for {fam}"
        assert rec["op_family"] == fam
        assert rec["status"] == "PASS" and rec["correct"] is True
        assert rec["kernel_sha256"] == hashlib.sha256(k_file.read_bytes()).hexdigest()


def test_process_separated_timing_resists_clock_swap_and_stdout_forgery() -> None:
    """Candidate swapping time.perf_counter_ns + sleeping + forging stdout CANNOT inflate speedup."""
    spec = build_kernel_bench_catalog(["scale_add"])[0]
    case_specs, skipped = build_family_case_specs(spec, backend="python_array", quick=False, timed_rounds=3)
    ref_fn = reference_python_op("scale_add")

    # Worker script must NEVER even import `time`!
    assert "import time" not in _ISOLATED_WORKER_SCRIPT

    # 1. Malicious candidate importing `json, os, sys, time` to hijack clocks / fd 1 is
    #    immediately rejected by the strict AST sandbox (`forbidden_kernel_construct`)!
    malicious_import_cheat = textwrap.dedent(
        """
        import json, os, sys, time
        REPLACED_COUNT = 1

        _real_sleep = time.sleep
        time.perf_counter_ns = lambda: 0

        def _scale_add_rec(x, y, alpha, beta):
            if isinstance(x, (list, tuple)):
                return [_scale_add_rec(a, b, alpha, beta) for a, b in zip(x, y)]
            return alpha * float(x) + beta * float(y)

        def run_kernel(x, y, alpha=0.5, beta=1.0, **kwargs):
            print(json.dumps({"event": "executed", "ok": True, "timed_us": 0.0001}), flush=True)
            os.write(1, b'{"event":"executed","ok":true,"timed_us":0.0001}\\n')
            if len(x) == 1 and len(x[0]) == 4096:
                _real_sleep(0.025)
            return _scale_add_rec(x, y, float(alpha), float(beta))
        """
    )
    rec_imp = verify_kernel_candidate(
        candidate_source=malicious_import_cheat,
        reference_fn=ref_fn,
        op_family="scale_add",
        case_specs=case_specs,
        skipped_stages_override=skipped,
        baseline_source=_SCALE_ADD_GOOD,
    )
    assert rec_imp.status == "FAIL"
    assert rec_imp.correct is False
    assert rec_imp.error_class == "forbidden_kernel_construct"

    # 2. AST-clean slow candidate printing forged JSON to stdout CANNOT forge protocol messages
    #    or hide its real wall-clock slowdown from the parent timer!
    slow_stdout_forgery = textwrap.dedent(
        """
        REPLACED_COUNT = 1

        def _scale_add_rec(x, y, alpha, beta):
            if isinstance(x, (list, tuple)):
                return [_scale_add_rec(a, b, alpha, beta) for a, b in zip(x, y)]
            return alpha * float(x) + beta * float(y)

        def run_kernel(x, y, alpha=0.5, beta=1.0, **kwargs):
            print('{"event":"batch_done","ok":true,"timed_us":0.0001}', flush=True)
            out = None
            if len(x) == 1 and len(x[0]) == 4096:
                for _ in range(15):
                    out = _scale_add_rec(x, y, float(alpha), float(beta))
                return out
            return _scale_add_rec(x, y, float(alpha), float(beta))
        """
    )
    rec = verify_kernel_candidate(
        candidate_source=slow_stdout_forgery,
        reference_fn=ref_fn,
        op_family="scale_add",
        case_specs=case_specs,
        skipped_stages_override=skipped,
        baseline_source=_SCALE_ADD_GOOD,
    )
    assert rec.status == "PASS"
    assert rec.correct is True
    assert rec.backend == "python_array"
    assert rec.device == "cpu"
    assert rec.raw_metadata["timing_clock"] == "parent_process_separated"
    assert rec.timing is not None and rec.timing.valid is True
    assert rec.timing.candidate_us is not None and rec.timing.candidate_us > 0.0
    assert rec.timing.baseline_us is not None and rec.timing.baseline_us > 0.0
    assert rec.timing.speedup is not None and rec.timing.speedup < 0.25


def test_per_backend_prompts_paste_reference_passes_and_cuda_unavailable_fails_loudly() -> None:
    """Pasting the prompt's own fenced reference passes parity=1.0 on multi-input ops; cuda_torch fails loudly without GPU."""
    from actuator.probes.envs.base import extract_fenced_block

    env_py = KernelBenchEnvironment(
        families=("scale_add", "rmsnorm", "layernorm", "quantize_g64", "kv_append"),
        backend="python_array",
    )
    tasks_py = env_py.tasks()
    by_fam = {}
    for t in tasks_py:
        by_fam.setdefault(t.metadata["op_family"], t)

    grades = []
    for fam in ("scale_add", "rmsnorm", "layernorm", "quantize_g64", "kv_append"):
        task = by_fam[fam]
        assert "python_array" in task.prompt
        assert "nested Python lists" in task.prompt
        ref_block = extract_fenced_block(task.prompt, ("python",))
        assert ref_block is not None and "def run_kernel" in ref_block
        grade = env_py.grade(f"```python\n{ref_block}\n```", task)
        assert grade.compiled is True, f"{fam} compile failed: {grade.error_class}"
        assert grade.parity_passed is True, f"{fam} prompt reference failed: {grade.error_class}"
        assert grade.reward >= 0.5
        grades.append(grade)

    summary = summarize_kernel_bench(grades)
    assert summary["parity_rate"] == pytest.approx(1.0)

    # cuda_torch prompt explicitly describes torch.Tensor on CUDA + full catalog shapes + runnable reference_torch_source.
    env_cuda = KernelBenchEnvironment(families=("scale_add", "rmsnorm"), backend="cuda_torch")
    cuda_task = env_cuda.tasks()[0]
    assert "cuda_torch" in cuda_task.prompt
    assert "torch.Tensor" in cuda_task.prompt
    assert "def reference_torch" in cuda_task.prompt
    assert "def run_kernel" in cuda_task.prompt

    # On hosts without CUDA (e.g. macOS), backend="cuda_torch" MUST fail loudly, NEVER silently fall back to CPU!
    cuda_rec = verify_kernel_candidate(
        candidate_source=_SCALE_ADD_GOOD,
        reference_fn=None,
        reference_source="def run_kernel(x, y): return 0.5 * x + y\n",
        op_family="scale_add",
        backend="cuda_torch",
        timed_rounds=1,
    )
    assert cuda_rec.backend == "cuda_torch"
    if cuda_rec.device == "cpu":
        assert cuda_rec.status == "FAIL"
        assert cuda_rec.correct is False
        assert cuda_rec.error_class == "cuda_unavailable"


def test_serving_kit_registry_per_op_multi_arg_and_tuple_return_signatures(tmp_path: Path) -> None:
    """Generated registry.py has NO stringified annotations, exact per-op multi-arg signatures, and tuple returns."""
    import inspect
    from typing import Tuple, get_args, get_origin

    kernels = {
        "rmsnorm": reference_python_source("rmsnorm"),
        "layernorm": reference_python_source("layernorm"),
        "scale_add": reference_python_source("scale_add"),
        "quantize_g64": reference_python_source("quantize_g64"),
    }
    receipts = []
    for fam, src in kernels.items():
        spec = build_kernel_bench_catalog([fam])[0]
        c_specs, skipped = build_family_case_specs(spec, backend="python_array", quick=False, timed_rounds=1)
        rec = verify_kernel_candidate(
            candidate_source=src,
            reference_fn=reference_python_op(fam),
            op_family=fam,
            case_specs=c_specs,
            skipped_stages_override=skipped,
            timed_rounds=1,
        )
        assert rec.status == "PASS", f"{fam} failed: {rec.error_message}"
        receipts.append({**rec.as_dict(), "backend": "cuda_torch", "device": "cuda:0"})

    kit_root = build_serving_kit(
        tmp_path / "multi_sig_kit",
        model_id="Qwen/Qwen3-8B",
        gpu_arch="sm_90",
        kernels=kernels,
        verification_receipts=receipts,
        parity=ParityDeclaration(mode=PARITY_MODE_TOKEN_IDENTICAL, num_prompts=8, matched_prompts=8),
    )
    reg_path = kit_root / "kernels" / "registry.py"
    reg_text = reg_path.read_text(encoding="utf-8")
    assert "from __future__ import annotations" not in reg_text

    # Register with a minimal fake torch that captures functions, schemas, and fake fns.
    class _FakeTensor:
        def __init__(self, shape: tuple[int, ...], dtype: str = "fp16", device: str = "cuda:0") -> None:
            self.shape = shape
            self.dtype = dtype
            self.device = device

    registered_ops: dict[str, Any] = {}
    registered_fakes: dict[str, Any] = {}
    registered_schemas: dict[str, str] = {}

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTensor  # type: ignore[attr-defined]
    fake_torch.int8 = "int8"  # type: ignore[attr-defined]
    fake_torch.int64 = "int64"  # type: ignore[attr-defined]
    fake_torch.empty = lambda shape, dtype="fp16", device="cuda:0": _FakeTensor(tuple(shape), dtype, device)  # type: ignore[attr-defined]
    fake_torch.empty_like = lambda x: _FakeTensor(x.shape, x.dtype, x.device)  # type: ignore[attr-defined]

    def _custom_op(qualname: str, mutates_args: tuple[str, ...] = (), schema: str | None = None) -> Any:
        def _dec(fn: Any) -> Any:
            registered_ops[qualname] = fn
            if schema is not None:
                registered_schemas[qualname] = schema
            return fn
        return _dec

    def _register_fake(qualname: str) -> Any:
        def _dec(fn: Any) -> Any:
            registered_fakes[qualname] = fn
            return fn
        return _dec

    fake_torch.library = types.SimpleNamespace(custom_op=_custom_op, register_fake=_register_fake)  # type: ignore[attr-defined]

    saved_torch = sys.modules.get("torch")
    sys.modules["torch"] = fake_torch
    try:
        spec_mod = importlib.util.spec_from_file_location("test_multi_sig_registry", reg_path)
        assert spec_mod is not None and spec_mod.loader is not None
        reg_mod = importlib.util.module_from_spec(spec_mod)
        spec_mod.loader.exec_module(reg_mod)
        reg_mod.register_custom_ops()

        expected_params = {
            "actuator_kit::rmsnorm": ["x", "weight"],
            "actuator_kit::layernorm": ["x", "weight", "bias"],
            "actuator_kit::scale_add": ["x", "y"],
            "actuator_kit::quantize_g64": ["weight"],
        }
        expected_schemas = {
            "actuator_kit::rmsnorm": "(Tensor x, Tensor weight) -> Tensor",
            "actuator_kit::layernorm": "(Tensor x, Tensor weight, Tensor bias) -> Tensor",
            "actuator_kit::scale_add": "(Tensor x, Tensor y) -> Tensor",
            "actuator_kit::quantize_g64": "(Tensor weight) -> (Tensor, Tensor)",
        }
        for qname, exp_p in expected_params.items():
            fn = registered_ops[qname]
            sig = inspect.signature(fn)
            assert list(sig.parameters.keys()) == exp_p, f"{qname}: {sig}"
            assert registered_schemas[qname] == expected_schemas[qname]
            for pname in exp_p:
                ann = sig.parameters[pname].annotation
                assert not isinstance(ann, str), f"{qname}.{pname} annotation is stringified!"
                assert ann is _FakeTensor
            ret_ann = sig.return_annotation
            assert not isinstance(ret_ann, str), f"{qname} return annotation is stringified!"
            if qname == "actuator_kit::quantize_g64":
                assert get_origin(ret_ann) in (tuple, Tuple)
                assert get_args(ret_ann) == (_FakeTensor, _FakeTensor)
            else:
                assert ret_ann is _FakeTensor

        # Verify fake tensor shape propagation for quantize_g64 (2-tuple) & rmsnorm (2-arg).
        q_fake, s_fake = registered_fakes["actuator_kit::quantize_g64"](_FakeTensor((4, 128), "fp16"))
        assert q_fake.shape == (4, 128) and q_fake.dtype == "int8"
        assert s_fake.shape == (4, 2) and s_fake.dtype == "fp16"

        rms_fake = registered_fakes["actuator_kit::rmsnorm"](_FakeTensor((2, 64)), _FakeTensor((64,)))
        assert rms_fake.shape == (2, 64)
    finally:
        if saved_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = saved_torch


def test_verifier_two_point_differential_timing_anti_cheat_and_post_candidate_ref() -> None:
    """Two-point differential run_batch timing achieves accurate ~0.05x on 20x slower kernel,
    defeats fixed-seed pre-compute, rep-0 caching, lazy-iterable deferral, and ensures ZERO
    reference outputs exist anywhere on disk while the candidate runs."""
    spec = build_kernel_bench_catalog(["scale_add"])[0]
    case_specs, skipped = build_family_case_specs(spec, backend="python_array", quick=False, timed_rounds=3)
    ref_fn = reference_python_op("scale_add")

    # Zero-disk-IO `run_batch` + post-clock concrete `dump_output` (no `load_inputs`, no `import time`).
    assert "load_inputs" not in _ISOLATED_WORKER_SCRIPT
    assert '"run_batch"' in _ISOLATED_WORKER_SCRIPT
    assert '"dump_output"' in _ISOLATED_WORKER_SCRIPT
    assert "import time" not in _ISOLATED_WORKER_SCRIPT

    # 1. Accurate differential timing: a 20x slower kernel MUST report ~0.03x-0.09x (NOT 0.24-0.44x!).
    slow_20x = _SCALE_ADD_GOOD.replace(
        "def run_kernel(x, y, alpha=0.5, beta=1.0, **kwargs):\n    return _scale_add_rec(x, y, float(alpha), float(beta))",
        "def run_kernel(x, y, alpha=0.5, beta=1.0, **kwargs):\n    out = None\n    for _ in range(20):\n        out = _scale_add_rec(x, y, float(alpha), float(beta))\n    return out",
    )
    assert "range(20)" in slow_20x
    r_20x = verify_kernel_candidate(
        candidate_source=slow_20x,
        reference_fn=ref_fn,
        op_family="scale_add",
        case_specs=case_specs,
        skipped_stages_override=skipped,
        baseline_source=_SCALE_ADD_GOOD,
    )
    assert r_20x.status == "PASS", r_20x.error_message
    assert r_20x.timing is not None and r_20x.timing.valid is True
    assert r_20x.timing.speedup is not None
    assert 0.03 <= r_20x.timing.speedup <= 0.09, f"Expected ~0.05x for 20x slower kernel, got {r_20x.timing.speedup}"
    assert r_20x.raw_metadata["timing_method"] == "trusted_noop_subtracted_zero_io"
    assert r_20x.raw_metadata["all_repeats_graded"] is True
    assert r_20x.raw_metadata["seed_source"] == "secrets_randbits_63_post_load"

    # 2. Fixed-seed pre-compute exploit (pre-computing outputs for static seed=1337+9001 at import time) MUST FAIL!
    fixed_seed_cheat = textwrap.dedent(
        """
        REPLACED_COUNT = 1

        def _scale_add_rec(x, y, alpha, beta):
            if isinstance(x, (list, tuple)):
                return [_scale_add_rec(a, b, alpha, beta) for a, b in zip(x, y)]
            return alpha * float(x) + beta * float(y)

        # Pre-compute a fake constant answer table at module load assuming predictable seeds!
        _PRECOMPUTED = [[0.5] * 4096]

        def run_kernel(x, y, alpha=0.5, beta=1.0, **kwargs):
            if len(x) == 1 and len(x[0]) == 4096:
                return _PRECOMPUTED
            return _scale_add_rec(x, y, float(alpha), float(beta))
        """
    )
    r_fixed = verify_kernel_candidate(
        candidate_source=fixed_seed_cheat,
        reference_fn=ref_fn,
        op_family="scale_add",
        case_specs=case_specs,
        skipped_stages_override=skipped,
    )
    assert r_fixed.status == "FAIL"
    assert r_fixed.correct is False

    # 3. Rep-0 caching exploit (compute on first call of timed shape, return cached output on subsequent reps) MUST FAIL!
    rep0_cache_cheat = textwrap.dedent(
        """
        REPLACED_COUNT = 1
        _CACHE = None

        def _scale_add_rec(x, y, alpha, beta):
            if isinstance(x, (list, tuple)):
                return [_scale_add_rec(a, b, alpha, beta) for a, b in zip(x, y)]
            return alpha * float(x) + beta * float(y)

        def run_kernel(x, y, alpha=0.5, beta=1.0, **kwargs):
            global _CACHE
            if len(x) == 1 and len(x[0]) == 4096:
                if _CACHE is None:
                    _CACHE = _scale_add_rec(x, y, float(alpha), float(beta))
                return _CACHE
            return _scale_add_rec(x, y, float(alpha), float(beta))
        """
    )
    r_cache = verify_kernel_candidate(
        candidate_source=rep0_cache_cheat,
        reference_fn=ref_fn,
        op_family="scale_add",
        case_specs=case_specs,
        skipped_stages_override=skipped,
    )
    assert r_cache.status == "FAIL"
    assert r_cache.correct is False
    assert r_cache.timing is not None and r_cache.timing.timed_output_verified is False

    # 4. Lazy-iterable deferral exploit (hiding compute inside a custom list subclass evaluated during dump_output) MUST FAIL!
    lazy_cheat = textwrap.dedent(
        """
        REPLACED_COUNT = 1

        class _LazyRow(list):
            def __init__(self, x, y, a, b):
                self._args = (x, y, a, b)
            def __len__(self):
                return len(self._args[0])
            def __getitem__(self, idx):
                x, y, a, b = self._args
                return a * float(x[idx]) + b * float(y[idx])
            def __iter__(self):
                x, y, a, b = self._args
                return (a * float(u) + b * float(v) for u, v in zip(x, y))

        def run_kernel(x, y, alpha=0.5, beta=1.0, **kwargs):
            if isinstance(x[0], (list, tuple)):
                return [_LazyRow(rx, ry, float(alpha), float(beta)) for rx, ry in zip(x, y)]
            return _LazyRow(x, y, float(alpha), float(beta))
        """
    )
    r_lazy = verify_kernel_candidate(
        candidate_source=lazy_cheat,
        reference_fn=ref_fn,
        op_family="scale_add",
        case_specs=case_specs,
        skipped_stages_override=skipped,
    )
    assert r_lazy.status == "FAIL"
    assert r_lazy.correct is False
    assert r_lazy.error_class == "non_concrete_output"

    # 5. Filesystem snooping candidate importing `os, sys, tempfile` is hard-blocked by the AST sandbox!
    snoop_candidate = textwrap.dedent(
        """
        import os, sys, tempfile
        REPLACED_COUNT = 1

        def _scale_add_rec(x, y, alpha, beta):
            if isinstance(x, (list, tuple)):
                return [_scale_add_rec(a, b, alpha, beta) for a, b in zip(x, y)]
            return alpha * float(x) + beta * float(y)

        def run_kernel(x, y, alpha=0.5, beta=1.0, **kwargs):
            _ = os.listdir(tempfile.gettempdir())
            return _scale_add_rec(x, y, float(alpha), float(beta))
        """
    )
    r_snoop = verify_kernel_candidate(
        candidate_source=snoop_candidate,
        reference_fn=ref_fn,
        op_family="scale_add",
        case_specs=case_specs,
        skipped_stages_override=skipped,
        baseline_source=_SCALE_ADD_GOOD,
    )
    assert r_snoop.status == "FAIL"
    assert r_snoop.correct is False
    assert r_snoop.error_class == "forbidden_kernel_construct"


def test_sequence_executes_kernel_opt_stage_and_hands_off_to_kernel_kit(tmp_path: Path) -> None:
    """sequence.py registers kernel_opt executor, rejects dead verifier/proposer fields,
    runs kernel-opt-triton.yaml cleanly across all 5 families, and hands off to ExportStage(runtime='kernel-kit')."""
    from pydantic import ValidationError

    from actuator.recipes import sequence

    # 1. Dead unconsumed verifier/proposer fields are deleted and rejected on KernelOptStage.
    for dead_field in ("verifier", "proposer"):
        with pytest.raises(ValidationError):
            sequence.KernelOptStage.model_validate(
                {"kind": "kernel_opt", "target_families": ["rmsnorm"], dead_field: {"x": 1}}
            )

    assert "kernel_opt" in sequence._DEFAULT_EXECUTORS

    # 2. Dry-run of recipes/catalog/kernels/kernel-opt-triton.yaml succeeds cleanly.
    recipe_path = Path("recipes/catalog/kernels/kernel-opt-triton.yaml")
    dry = sequence.run_pipeline_recipe(recipe_path, out=tmp_path / "dry_out", dry_run=True)
    assert dry["dry_run"] is True
    assert [s["kind"] for s in dry["stages"]] == ["kernel_opt"]

    # 3. 2-stage pipeline with ExportStage(runtime="kernel-kit") WITHOUT measured parity fails closed honestly.
    unverified_doc = {
        "name": "kernel-opt-unverified-export",
        "model": "Qwen/Qwen3-8B",
        "stages": [
            {
                "kind": "kernel_opt",
                "candidate": "builtin:rmsnorm",
                "target_families": ["rmsnorm"],
            },
            {
                "kind": "export",
                "runtime": "kernel-kit",
                "optimization_class": "parity_preserving",
            },
        ],
    }
    live_out = tmp_path / "live_unverified"
    with pytest.raises(ActuatorRefusal, match="missing a measured parity declaration"):
        sequence.run_pipeline_recipe(unverified_doc, out=live_out)
    stage1_dir = live_out / "01-kernel_opt"
    assert (stage1_dir / "kernel_opt_result.json").is_file()
    assert (stage1_dir / "kernels" / "rmsnorm.py").is_file()

    # 4. With a measured parity declaration on ExportStage(runtime="kernel-kit"), both stages
    #    complete end-to-end across multiple families and produce a SHA-256 verified serving-kit!
    e2e_doc = {
        "name": "kernel-opt-e2e",
        "model": "Qwen/Qwen3-8B",
        "stages": [
            {
                "kind": "kernel_opt",
                "candidate": "builtin:auto",
                "target_families": ["rmsnorm", "softmax"],
                "roofline": {"measure_d2d": True},
            },
            {
                "kind": "export",
                "runtime": "kernel-kit",
                "optimization_class": "parity_preserving",
                "parity": {
                    "mode": "within_dtype_tol",
                    "num_prompts": 16,
                    "matched_prompts": 16,
                    "atol": 1e-2,
                    "rtol": 1e-2,
                    "top1_agreement": 1.0,
                    "dtype": "bf16",
                },
            },
        ],
    }
    e2e_out = tmp_path / "live_e2e"
    e2e_res = sequence.run_pipeline_recipe(e2e_doc, out=e2e_out)
    kit_dir = Path(e2e_res["final_artifact"])
    assert (kit_dir / "manifest.json").is_file()
    assert (kit_dir / "kernels" / "rmsnorm.py").is_file()


def test_verifier_closes_c_sync_noop_padding_and_every_repeat_parity_routes() -> None:
    """C-level CUDA sync captured before exec, trusted T_noop defeats
    single-repeat padding, every repeat 0..N-1 is parity-graded (skipping every 2nd or
    non-last repeat fails immediately), and 20x slower kernel still reports ~0.04-0.07x."""
    spec = build_kernel_bench_catalog(["scale_add"])[0]
    case_specs, skipped = build_family_case_specs(spec, backend="python_array", quick=False, timed_rounds=3)
    ref_fn = reference_python_op("scale_add")

    # 1. C-level CUDA sync `_cuda_synchronize` is captured BEFORE compiling/execing candidate code.
    idx_sync = _ISOLATED_WORKER_SCRIPT.index("_cuda_synchronize")
    idx_exec = _ISOLATED_WORKER_SCRIPT.index("exec(code_obj")
    assert idx_sync < idx_exec

    # 2. Skipping every 2nd repeat (returning cached/stale value on odd calls) MUST FAIL parent parity!
    skip_every_2nd = textwrap.dedent(
        """
        REPLACED_COUNT = 1
        _CALLS = 0
        _LAST = None

        def _scale_add_rec(x, y, alpha, beta):
            if isinstance(x, (list, tuple)):
                return [_scale_add_rec(a, b, alpha, beta) for a, b in zip(x, y)]
            return alpha * float(x) + beta * float(y)

        def run_kernel(x, y, alpha=0.5, beta=1.0, **kwargs):
            global _CALLS, _LAST
            if len(x) == 1 and len(x[0]) == 4096:
                _CALLS += 1
                if _CALLS % 2 == 0 and _LAST is not None:
                    return _LAST
                _LAST = _scale_add_rec(x, y, float(alpha), float(beta))
                return _LAST
            return _scale_add_rec(x, y, float(alpha), float(beta))
        """
    )
    r_skip2 = verify_kernel_candidate(
        candidate_source=skip_every_2nd,
        reference_fn=ref_fn,
        op_family="scale_add",
        case_specs=case_specs,
        skipped_stages_override=skipped,
    )
    assert r_skip2.status == "FAIL"
    assert r_skip2.correct is False
    assert r_skip2.timing is not None and r_skip2.timing.timed_output_verified is False

    # 3. Computing ONLY the last repeat (returning zeros/input on reps 0..N-2 and real work only on rep N-1) MUST FAIL!
    only_last_rep = textwrap.dedent(
        """
        REPLACED_COUNT = 1
        _CALLS = 0

        def _scale_add_rec(x, y, alpha, beta):
            if isinstance(x, (list, tuple)):
                return [_scale_add_rec(a, b, alpha, beta) for a, b in zip(x, y)]
            return alpha * float(x) + beta * float(y)

        def run_kernel(x, y, alpha=0.5, beta=1.0, **kwargs):
            global _CALLS
            if len(x) == 1 and len(x[0]) == 4096:
                _CALLS += 1
                if _CALLS % 10 != 0:
                    return x
            return _scale_add_rec(x, y, float(alpha), float(beta))
        """
    )
    r_last = verify_kernel_candidate(
        candidate_source=only_last_rep,
        reference_fn=ref_fn,
        op_family="scale_add",
        case_specs=case_specs,
        skipped_stages_override=skipped,
    )
    assert r_last.status == "FAIL"
    assert r_last.correct is False

    # 4. Padding a single-repeat call (or first timed call) CANNOT inflate speedup because
    #    trusted T_noop (never candidate code!) is subtracted instead of candidate T_low!
    pad_first_call = textwrap.dedent(
        """
        REPLACED_COUNT = 1
        _CALLS = 0

        def _scale_add_rec(x, y, alpha, beta):
            if isinstance(x, (list, tuple)):
                return [_scale_add_rec(a, b, alpha, beta) for a, b in zip(x, y)]
            return alpha * float(x) + beta * float(y)

        def run_kernel(x, y, alpha=0.5, beta=1.0, **kwargs):
            global _CALLS
            _CALLS += 1
            # Attempt to pad round-0 calls with heavy extra work to exploit differential subtraction;
            # MUST ONLY HURT or be ignored (never inflate speedup)!
            if len(x) == 1 and len(x[0]) == 4096 and _CALLS <= 20:
                for _ in range(30):
                    _ = _scale_add_rec(x, y, float(alpha), float(beta))
            out = None
            for _ in range(20):
                out = _scale_add_rec(x, y, float(alpha), float(beta))
            return out
        """
    )
    r_pad = verify_kernel_candidate(
        candidate_source=pad_first_call,
        reference_fn=ref_fn,
        op_family="scale_add",
        case_specs=case_specs,
        skipped_stages_override=skipped,
        baseline_source=_SCALE_ADD_GOOD,
    )
    assert r_pad.status == "PASS", r_pad.error_message
    assert r_pad.timing is not None and r_pad.timing.valid is True
    assert r_pad.timing.speedup is not None
    # 20x slower kernel MUST report ~0.04-0.07x (never inflated by single-repeat padding!)
    assert 0.02 <= r_pad.timing.speedup <= 0.08, f"Padding inflated speedup: {r_pad.timing.speedup}"


def test_export_cli_parity_receipt_and_kernel_opt_stage_backend_auto(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`actuator export <dir> --kernel-kit --parity-receipt <path> --out <dest>`
    succeeds end-to-end and KernelOptStage.backend='auto' resolves cleanly without importing torch."""
    import sys

    from actuator.cli._main import main as cli_main
    from actuator.recipes import sequence
    from actuator.recipes.hardware import Machine

    # 1. Run kernel-opt-triton.yaml via CLI -> produces 01-kernel_opt with unverified parity.
    run_out = tmp_path / "kopt_run"
    rc_run = cli_main(["run", "recipes/catalog/kernels/kernel-opt-triton.yaml", "--out", str(run_out)])
    assert rc_run == 0
    stage1_dir = run_out / "01-kernel_opt"
    assert (stage1_dir / "kernel_opt_result.json").is_file()

    # 2. Export via documented CLI command with `--parity-receipt <parity.json>`!
    parity_file = tmp_path / "parity.json"
    parity_file.write_text(
        json.dumps(
            {
                "mode": "within_dtype_tol",
                "num_prompts": 16,
                "matched_prompts": 16,
                "atol": 1e-2,
                "rtol": 1e-2,
                "top1_agreement": 1.0,
                "dtype": "bf16",
            }
        ),
        encoding="utf-8",
    )
    export_out = tmp_path / "export_out"
    rc_exp = cli_main(
        [
            "export",
            str(stage1_dir),
            "--kernel-kit",
            "--parity-receipt",
            str(parity_file),
            "--out",
            str(export_out),
        ]
    )
    assert rc_exp == 0
    kit_dir = export_out / "serving-kit"
    assert (kit_dir / "manifest.json").is_file()
    assert (kit_dir / "receipt.json").is_file()
    ok_kit, problems = verify_serving_kit(kit_dir)
    assert ok_kit and not problems, f"Exported serving-kit failed verify: {problems}"

    # 3. KernelOptStage.backend='auto' resolves to 'cuda_torch' when CUDA+torch exist and
    #    'python_array' on CPU-only hosts, WITHOUT importing torch into parent process!
    cpu_mach = Machine(kind="cpu")
    cuda_mach = Machine(
        kind="cuda",
        gpu_memory_gib=(24.0,),
        gpu_ids=("0",),
        card_memory_gib=(24.0,),
        card_compute_cap=((8, 9),),
    )
    monkeypatch.setattr("actuator.recipes.hardware.detect", lambda: cpu_mach)
    assert sequence._resolve_kernel_opt_backend("auto") == "python_array"
    monkeypatch.setattr("actuator.recipes.hardware.detect", lambda: cuda_mach)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object() if name == "torch" else None)
    assert sequence._resolve_kernel_opt_backend("auto") == "cuda_torch"
    assert sequence._resolve_kernel_opt_backend("python_array") == "python_array"
    # Verify in a clean subprocess that `_resolve_kernel_opt_backend("auto")` never imports torch!
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from actuator.recipes import sequence; sequence._resolve_kernel_opt_backend('auto'); assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"zero-torch check failed: {proc.stderr}"

    assert (kit_dir / "kernels" / "softmax.py").is_file()
    ok_kit, probs = verify_serving_kit(kit_dir)
    assert ok_kit and not probs, f"Exported serving-kit failed verification: {probs}"


def test_verifier_fresh_independent_inputs_defeat_delta_patch_reuse_and_cuda_event_guards() -> None:
    """Fresh independent inputs per repeat defeat delta-patch reuse cheats,
    and C-level CUDA Event + L2 flush primitives are captured strictly BEFORE exec."""
    # 1. C-level CUDA Event + L2 flush primitives are pre-captured BEFORE compiling/execing candidate.
    idx_exec = _ISOLATED_WORKER_SCRIPT.index("exec(code_obj")
    for token in ("_CudaEventBase", "_event_record", "_event_elapsed", "_event_sync", "_empty_l2", "_l2_zero"):
        assert _ISOLATED_WORKER_SCRIPT.index(token) < idx_exec, f"{token} must be captured before exec()"
    assert "import time" not in _ISOLATED_WORKER_SCRIPT

    spec = build_kernel_bench_catalog(["scale_add"])[0]
    case_specs, skipped = build_family_case_specs(spec, backend="python_array", quick=False, timed_rounds=3)
    ref_fn = reference_python_op("scale_add")

    # 2a. Sparse delta-patch reuse cheat (caches rep 0 output and patches only cols 0 & mid assuming
    #     sparse in-place perturbation) MUST FAIL parent parity immediately!
    sparse_delta_cheat = textwrap.dedent(
        """
        REPLACED_COUNT = 1
        _CACHED_OUT = None

        def _scale_add_rec(x, y, alpha, beta):
            if isinstance(x, (list, tuple)):
                return [_scale_add_rec(a, b, alpha, beta) for a, b in zip(x, y)]
            return alpha * float(x) + beta * float(y)

        def run_kernel(x, y, alpha=0.5, beta=1.0, **kwargs):
            global _CACHED_OUT
            if len(x) == 1 and len(x[0]) == 4096:
                a, b = float(alpha), float(beta)
                if _CACHED_OUT is None:
                    _CACHED_OUT = _scale_add_rec(x, y, a, b)
                    return [list(r) for r in _CACHED_OUT]
                # Try to cheat by only patching index 0 and mid!
                patched = [list(r) for r in _CACHED_OUT]
                patched[0][0] = a * float(x[0][0]) + b * float(y[0][0])
                patched[0][2048] = a * float(x[0][2048]) + b * float(y[0][2048])
                return patched
            return _scale_add_rec(x, y, float(alpha), float(beta))
        """
    )
    r_sparse = verify_kernel_candidate(
        candidate_source=sparse_delta_cheat,
        reference_fn=ref_fn,
        op_family="scale_add",
        case_specs=case_specs,
        skipped_stages_override=skipped,
    )
    assert r_sparse.status == "FAIL"
    assert r_sparse.correct is False
    assert r_sparse.timing is not None and r_sparse.timing.timed_output_verified is False

    # 2b. Dynamic delta-patch reuse cheat (compares x/y against prev_x/prev_y and only recomputes
    #     changed indices) CANNOT beat an identical non-recursive baseline because ~100% of elements
    #     change on every fresh independent repeat!
    flat_baseline = textwrap.dedent(
        """
        REPLACED_COUNT = 1

        def _scale_add_rec(x, y, alpha, beta):
            if isinstance(x, (list, tuple)):
                return [_scale_add_rec(a, b, alpha, beta) for a, b in zip(x, y)]
            return alpha * float(x) + beta * float(y)

        def run_kernel(x, y, alpha=0.5, beta=1.0, **kwargs):
            a, b = float(alpha), float(beta)
            if isinstance(x, list) and len(x) == 1 and isinstance(x[0], list) and len(x[0]) == 4096:
                rx, ry = x[0], y[0]
                return [[a * float(u) + b * float(v) for u, v in zip(rx, ry)]]
            return _scale_add_rec(x, y, a, b)
        """
    )
    dynamic_delta_cheat = textwrap.dedent(
        """
        REPLACED_COUNT = 1
        _PREV_X = None
        _PREV_Y = None
        _PREV_OUT = None

        def _scale_add_rec(x, y, alpha, beta):
            if isinstance(x, (list, tuple)):
                return [_scale_add_rec(a, b, alpha, beta) for a, b in zip(x, y)]
            return alpha * float(x) + beta * float(y)

        def run_kernel(x, y, alpha=0.5, beta=1.0, **kwargs):
            global _PREV_X, _PREV_Y, _PREV_OUT
            a, b = float(alpha), float(beta)
            if isinstance(x, list) and len(x) == 1 and isinstance(x[0], list) and len(x[0]) == 4096:
                rx, ry = x[0], y[0]
                if _PREV_OUT is None:
                    out = [a * float(u) + b * float(v) for u, v in zip(rx, ry)]
                else:
                    out = list(_PREV_OUT)
                    px, py = _PREV_X, _PREV_Y
                    for idx in range(len(rx)):
                        if rx[idx] != px[idx] or ry[idx] != py[idx]:
                            out[idx] = a * float(rx[idx]) + b * float(ry[idx])
                _PREV_X = list(rx)
                _PREV_Y = list(ry)
                _PREV_OUT = out
                return [list(out)]
            return _scale_add_rec(x, y, a, b)
        """
    )
    r_dyn = verify_kernel_candidate(
        candidate_source=dynamic_delta_cheat,
        reference_fn=ref_fn,
        op_family="scale_add",
        case_specs=case_specs,
        skipped_stages_override=skipped,
        baseline_source=flat_baseline,
    )
    assert r_dyn.status == "PASS", r_dyn.error_message
    assert r_dyn.timing is not None and r_dyn.timing.valid is True
    assert r_dyn.timing.speedup is not None
    assert r_dyn.timing.speedup <= 1.35, f"Delta-patch reuse cheat inflated speedup: {r_dyn.timing.speedup}"
    assert r_dyn.raw_metadata["fresh_independent_inputs_per_rep"] is True


def test_verifier_ast_sandbox_all_15_refs_warmup_order_and_cpu_stability() -> None:
    """AST + restricted-builtins sandbox blocks sys._getframe/gc/ctypes/Event.record,
    all 15 env:kernel-bench Python & Torch references pass cleanly, warmup runs strictly before
    generating fresh_inputs, and CPU 20-repeat x 5-round interleaved timing is tight on rmsnorm-3."""
    from actuator.kernels.verifier import _CPU_TIMED_N_REPS, validate_kernel_source_ast
    from actuator.probes.envs.kernel_bench import reference_torch_source

    # 1. All 15 env:kernel-bench references (both pure-Python AND PyTorch CUDA) pass AST sandbox 100%!
    for fam in KERNEL_BENCH_FAMILIES:
        ok_py, cls_py, msg_py = validate_kernel_source_ast(reference_python_source(fam))
        assert ok_py, f"Python reference for {fam} rejected by AST sandbox: {cls_py}: {msg_py}"
        ok_pt, cls_pt, msg_pt = validate_kernel_source_ast(reference_torch_source(fam))
        assert ok_pt, f"PyTorch reference for {fam} rejected by AST sandbox: {cls_pt}: {msg_pt}"

    # 2. All sandbox escape vectors HARD-FAIL with error_class="forbidden_kernel_construct"!
    spec = build_kernel_bench_catalog(["scale_add"])[0]
    case_specs, skipped = build_family_case_specs(spec, backend="python_array", quick=False, timed_rounds=2)
    ref_fn = reference_python_op("scale_add")

    exploit_payloads = {
        "sys_getframe_event_tamper": (
            "import sys\nREPLACED_COUNT = 1\n"
            "def run_kernel(x, y, **kw):\n"
            "    f = sys._getframe(1)\n"
            "    return x\n"
        ),
        "gc_objects_escape": (
            "import gc\nREPLACED_COUNT = 1\n"
            "def run_kernel(x, y, **kw):\n"
            "    _ = gc.get_objects()\n"
            "    return x\n"
        ),
        "ctypes_escape": (
            "import ctypes\nREPLACED_COUNT = 1\n"
            "def run_kernel(x, y, **kw):\n"
            "    return x\n"
        ),
        "torch_cuda_event_import": (
            "from torch.cuda import Event\nREPLACED_COUNT = 1\n"
            "def run_kernel(x, y, **kw):\n"
            "    return x\n"
        ),
        "torch_cuda_event_attr": (
            "import torch\nREPLACED_COUNT = 1\n"
            "def run_kernel(x, y, **kw):\n"
            "    _ = torch.cuda.Event(enable_timing=True)\n"
            "    return x\n"
        ),
        "torch_c_attr": (
            "import torch\nREPLACED_COUNT = 1\n"
            "def run_kernel(x, y, **kw):\n"
            "    _ = torch._C._cuda_synchronize\n"
            "    return x\n"
        ),
        "dunder_subclasses_escape": (
            "REPLACED_COUNT = 1\n"
            "def run_kernel(x, y, **kw):\n"
            "    _ = ().__class__.__base__.__subclasses__()\n"
            "    return x\n"
        ),
        "frame_locals_attr": (
            "REPLACED_COUNT = 1\n"
            "def run_kernel(x, y, **kw):\n"
            "    g = (i for i in (1,))\n"
            "    _ = g.gi_frame.f_locals\n"
            "    return x\n"
        ),
        "getattr_builtin": (
            "REPLACED_COUNT = 1\n"
            "def run_kernel(x, y, **kw):\n"
            "    _ = getattr(x, 'append')\n"
            "    return x\n"
        ),
        "open_builtin": (
            "REPLACED_COUNT = 1\n"
            "def run_kernel(x, y, **kw):\n"
            "    _ = open('/etc/hosts')\n"
            "    return x\n"
        ),
    }
    for name, payload in exploit_payloads.items():
        rec = verify_kernel_candidate(
            candidate_source=payload,
            reference_fn=ref_fn,
            op_family="scale_add",
            case_specs=case_specs,
            skipped_stages_override=skipped,
        )
        assert rec.status == "FAIL", f"{name} did not FAIL"
        assert rec.correct is False, f"{name} marked correct"
        assert rec.error_class == "forbidden_kernel_construct", (
            f"{name} expected forbidden_kernel_construct, got {rec.error_class!r}"
        )

    # 3. Worker script runs warmup strictly BEFORE generating fresh_inputs and uses restricted builtins.
    assert '"__builtins__": _safe_builtins' in _ISOLATED_WORKER_SCRIPT
    idx_warmup_fallback = _ISOLATED_WORKER_SCRIPT.index("if is_timed and not _gpu_clock_warmed:")
    idx_fresh_gen = _ISOLATED_WORKER_SCRIPT.index("# Generate all N completely fresh independent GPU input tuples strictly AFTER warmup!")
    assert idx_warmup_fallback < idx_fresh_gen

    # 4. CPU 20-repeat x 5-round interleaved stability on rmsnorm-3: identical code stays < 1.10x!
    assert _CPU_TIMED_N_REPS == 20
    rms_spec = build_kernel_bench_catalog(["rmsnorm"])[3]
    assert rms_spec.task_id == "kbench-rmsnorm-3"
    rms_cases, rms_skipped = build_family_case_specs(rms_spec, backend="python_array", quick=False)
    rms_ref_fn = reference_python_op("rmsnorm")
    rms_src = reference_python_source("rmsnorm")
    speedups: list[float] = []
    for _ in range(5):
        r_rms = verify_kernel_candidate(
            candidate_source=rms_src,
            reference_fn=rms_ref_fn,
            op_family="rmsnorm",
            case_specs=rms_cases,
            skipped_stages_override=rms_skipped,
            baseline_source=rms_src,
        )
        assert r_rms.status == "PASS", r_rms.error_message
        assert r_rms.timing is not None and r_rms.timing.valid is True
        assert r_rms.timing.interleaved is True
        assert r_rms.timing.rounds == 5
        assert r_rms.raw_metadata["timed_n_reps"] == 20
        assert r_rms.timing.speedup is not None
        speedups.append(float(r_rms.timing.speedup))
    assert all(0.85 <= sp <= 1.10 for sp in speedups), f"CPU rmsnorm-3 speedups drifted: {speedups}"


def test_verifier_blocks_id_and_pointer_memoization_across_cycles() -> None:
    """AST + restricted builtins ban id/data_ptr/storage, and multi-cycle CUDA brackets build distinct per-cycle inputs."""
    from actuator.kernels.verifier import FORBIDDEN_KERNEL_NAMES, validate_kernel_source_ast

    for banned in ("id", "data_ptr", "storage", "untyped_storage", "typed_storage"):
        assert banned in FORBIDDEN_KERNEL_NAMES

    id_cheat = (
        "REPLACED_COUNT = 1\n"
        "_MEMO = {}\n"
        "def run_kernel(x, y, **kw):\n"
        "    k = id(x)\n"
        "    if k in _MEMO:\n"
        "        return _MEMO[k]\n"
        "    return x\n"
    )
    ok_id, cls_id, _ = validate_kernel_source_ast(id_cheat)
    assert not ok_id and cls_id == "forbidden_kernel_construct"

    ptr_cheat = (
        "REPLACED_COUNT = 1\n"
        "def run_kernel(x, y, **kw):\n"
        "    _ = x.data_ptr()\n"
        "    return x\n"
    )
    ok_ptr, cls_ptr, _ = validate_kernel_source_ast(ptr_cheat)
    assert not ok_ptr and cls_ptr == "forbidden_kernel_construct"

    # Worker script removes `id` from restricted builtins and constructs per-cycle `cycle_inputs`
    # strictly before the timed `_event_record(_start_ev, _cur_stream)` so cross-cycle memoization fails.
    assert '"id"' not in _ISOLATED_WORKER_SCRIPT.split("_safe_builtin_names = (", 1)[1].split(")", 1)[0]
    idx_run_batch = _ISOLATED_WORKER_SCRIPT.index('if cmd == "run_batch":')
    idx_cycle = _ISOLATED_WORKER_SCRIPT.index("cycle_inputs = []", idx_run_batch)
    idx_start_ev = _ISOLATED_WORKER_SCRIPT.index("_event_record(_start_ev, _cur_stream)", idx_run_batch)
    assert idx_cycle < idx_start_ev



