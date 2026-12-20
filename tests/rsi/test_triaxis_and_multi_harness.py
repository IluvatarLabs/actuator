"""Functional tests for tri-axis co-optimization and multi-harness generalization."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from actuator.errors import ActuatorRefusal
from actuator.eval.multi_harness import (
    VERDICT_HARNESS_BOUND_OVERFIT,
    VERDICT_HARNESS_INDEPENDENT_GAIN,
    VERDICT_NO_GAIN,
    VERDICT_REGRESSED,
    HarnessEvalArm,
    evaluate_multi_harness_generalization,
)
from actuator.harness.blocks import CooptBlocksConfig
from actuator.harness.refine import BudgetLedger
from actuator.harness.triaxis import (
    ARM_BASE,
    ARM_HARNESS_ONLY,
    ARM_KERNELS_ONLY,
    ARM_TRIAXIS,
    ARM_WEIGHTS_ONLY,
    HarnessLegOutcome,
    KernelLegOutcome,
    KernelPreferencePair,
    SimLegEntry,
    SubprocessTriAxisRunner,
    TriAxisConfig,
    WeightLegOutcome,
    add_triaxis_subparser,
    extract_kernel_preference_pairs,
    load_triaxis_status,
    run_triaxis_cli,
    run_triaxis_coopt,
    verify_kernel_promotion_eligibility,
)
from actuator.kernels.proposer import ForgeTrajectoryRecord
from actuator.kernels.roofline import PhysicalFloorCheck
from actuator.kernels.verifier import TimingResult, VerificationReceipt
from actuator.recipes.schema import load_recipe_or_pipeline


def _make_receipt(
    *,
    status: str = "PASS",
    correct: bool = True,
    compiled: bool = True,
    speedup: float | None = 1.5,
    candidate_us: float | None = 100.0,
    baseline_us: float | None = 150.0,
    timed_output_verified: bool = True,
    floor_passed: bool = True,
    timing_valid_override: bool | None = None,
    op_family: str = "rmsnorm",
    error_class: str = "",
) -> VerificationReceipt:
    floor = PhysicalFloorCheck(
        bytes_touched=1_000_000,
        sustained_bw_bytes_per_s=1e12,
        min_possible_us=50.0,
        measured_us=candidate_us or 0.0,
        valid=floor_passed,
        reason="ok" if floor_passed else "below_physical_roofline_floor",
    )
    is_timing_valid = (
        timing_valid_override
        if timing_valid_override is not None
        else bool(correct and status == "PASS" and floor_passed)
    )
    timing = TimingResult(
        valid=is_timing_valid,
        candidate_us=candidate_us,
        baseline_us=baseline_us,
        speedup=speedup,
        rounds=5,
        interleaved=True,
        l2_flushed=True,
        timed_output_verified=timed_output_verified,
        physical_floor=floor,
        reason="" if floor_passed else "below_physical_roofline_floor",
    )
    return VerificationReceipt(
        status=status,
        correct=correct,
        compiled=compiled,
        isolation_mode="subprocess_local",
        worker_tier="tier_0",
        replaced_count=1 if compiled else 0,
        known_knobs_only=True,
        op_family=op_family,
        kernel_sha256=f"sha256:{op_family}-{status}-{speedup}",
        timing=timing,
        error_class=error_class,
    )


def _binary_scores(ids: Sequence[str], num_pass: int) -> dict[str, float]:
    return {tid: (1.0 if idx < num_pass else 0.0) for idx, tid in enumerate(ids)}


class _FakeTriAxisRunner:
    """Deterministic runner verifying split hygiene, pair streaming, and rollbacks."""

    def __init__(
        self,
        *,
        fail_kernel_cycle_2: bool = False,
        fail_floor_cycle_2: bool = False,
        regress_weights_cycle_2: bool = False,
        saturated_headroom_cycle_2: bool = False,
        regress_test_kernels: bool = False,
        overfit_multi_harness: bool = False,
    ) -> None:
        self.fail_kernel_cycle_2 = fail_kernel_cycle_2
        self.fail_floor_cycle_2 = fail_floor_cycle_2
        self.regress_weights_cycle_2 = regress_weights_cycle_2
        self.saturated_headroom_cycle_2 = saturated_headroom_cycle_2
        self.regress_test_kernels = regress_test_kernels
        self.overfit_multi_harness = overfit_multi_harness

        self.received_pairs_by_cycle: dict[int, list[KernelPreferencePair]] = {}
        self.received_sim_by_cycle: dict[int, list[SimLegEntry]] = {}
        self.evaluated_arms: list[str] = []
        self.weight_leg_calls: list[int] = []

    def run_kernel_leg(
        self,
        *,
        cycle: int,
        op_family: str,
        current_model: str,
        current_harness: str | None,
        current_kernel: str | None,
        num_forks: int,
        sim_memory: Sequence[SimLegEntry],
    ) -> KernelLegOutcome:
        self.received_sim_by_cycle[cycle] = list(sim_memory)
        failing_src = f"def run_kernel(x): return x / 0.0  # cycle_{cycle}_fail"
        passing_src = f"def run_kernel(x): return x * 1.0  # cycle_{cycle}_pass_{op_family}"

        if cycle == 2 and self.fail_kernel_cycle_2:
            bad_receipt = _make_receipt(
                status="FAIL",
                correct=False,
                compiled=False,
                speedup=None,
                candidate_us=None,
                op_family=op_family,
                error_class="compile_error",
            )
            fail_traj = ForgeTrajectoryRecord(
                run_id="triaxis-test",
                op_family=op_family,
                task_id=f"kern_{cycle}_fail",
                prompt=f"Optimize {op_family}",
                passing_kernel=None,
                failing_kernel=failing_src,
                error_class="compile_error",
                speedup=None,
                candidate_us=None,
                baseline_us=150.0,
                isolation_mode="subprocess_local",
                verified=False,
                merkle_hash="badhash",
            )
            return KernelLegOutcome(
                op_family=op_family,
                best_receipt=bad_receipt,
                best_source=None,
                best_speedup=None,
                artifact_path=None,
                trajectories=(fail_traj,),
                gpu_seconds=36.0,
                input_tokens=400,
                output_tokens=200,
                retry_tokens=100,
                failure_tokens=250,
            )

        if cycle == 2 and self.fail_floor_cycle_2:
            floor_receipt = _make_receipt(
                status="PASS",
                correct=True,
                compiled=True,
                speedup=9.5,
                candidate_us=15.0,
                floor_passed=False,
                op_family=op_family,
            )
            return KernelLegOutcome(
                op_family=op_family,
                best_receipt=floor_receipt,
                best_source=passing_src,
                best_speedup=9.5,
                artifact_path=f"/artifacts/kernel_cycle_{cycle}.py",
                trajectories=(),
                gpu_seconds=36.0,
                input_tokens=300,
                output_tokens=150,
            )

        speedup = 1.5 if cycle == 1 else 2.0
        receipt = _make_receipt(
            status="PASS",
            correct=True,
            compiled=True,
            speedup=speedup,
            candidate_us=150.0 / speedup,
            baseline_us=150.0,
            op_family=op_family,
        )
        traj = ForgeTrajectoryRecord(
            run_id="triaxis-test",
            op_family=op_family,
            task_id=f"kern_{cycle}_{op_family}",
            prompt=f"Optimize {op_family} kernel for cycle {cycle}",
            passing_kernel=passing_src,
            failing_kernel=failing_src,
            error_class="parity_mismatch",
            speedup=speedup,
            candidate_us=150.0 / speedup,
            baseline_us=150.0,
            isolation_mode="subprocess_local",
            verified=True,
            merkle_hash=f"okhash_{cycle}",
        )
        return KernelLegOutcome(
            op_family=op_family,
            best_receipt=receipt,
            best_source=passing_src,
            best_speedup=speedup,
            artifact_path=f"/artifacts/kernel_cycle_{cycle}.py",
            trajectories=(traj,),
            gpu_seconds=72.0,
            input_tokens=500,
            output_tokens=300,
            retry_tokens=50,
            failure_tokens=100,
        )

    def run_harness_leg(
        self,
        *,
        cycle: int,
        current_model: str,
        current_harness: str | None,
        current_kernel: str | None,
        train_ids: tuple[str, ...],
        dev_ids: tuple[str, ...],
        rollout_budget: BudgetLedger,
        blocks_config: CooptBlocksConfig,
        kernel_failures: Sequence[KernelPreferencePair],
        sim_memory: Sequence[SimLegEntry],
    ) -> HarnessLegOutcome:
        n = len(dev_ids)
        base_pass = 2
        cand_pass = min(n, base_pass + 6)
        return HarnessLegOutcome(
            candidate_patch_dir=f"/artifacts/harness_cycle_{cycle}",
            champion_dev_scores=_binary_scores(dev_ids, base_pass),
            candidate_dev_scores=_binary_scores(dev_ids, cand_pass),
            rollouts_used=12,
            gpu_seconds=36.0,
            authorship_tokens=600,
            selection_tokens=400,
            retry_tokens=80,
            cached_input_tokens=200,
            failure_tokens=60,
        )

    def measure_headroom(
        self,
        *,
        cycle: int,
        current_model: str,
        current_harness: str | None,
        current_kernel: str | None,
        slice_ids: tuple[str, ...],
    ) -> float:
        if cycle == 2 and self.saturated_headroom_cycle_2:
            return 0.98
        return 0.40

    def run_weight_leg(
        self,
        *,
        cycle: int,
        current_model: str,
        current_harness: str | None,
        current_kernel: str | None,
        current_kernel_speedup: float,
        train_ids: tuple[str, ...],
        confirmation_ids: tuple[str, ...],
        kernel_preference_pairs: Sequence[KernelPreferencePair],
        sim_memory: Sequence[SimLegEntry],
        training_mode: str,
        lora_targets: str,
    ) -> WeightLegOutcome:
        self.weight_leg_calls.append(cycle)
        self.received_pairs_by_cycle[cycle] = list(kernel_preference_pairs)
        n = len(confirmation_ids)
        champ_pass = 2
        if cycle == 2 and self.regress_weights_cycle_2:
            cand_pass = 0
        else:
            cand_pass = min(n, champ_pass + 6)
        return WeightLegOutcome(
            candidate_model=f"model-cycle-{cycle}",
            champion_confirmation_scores=_binary_scores(confirmation_ids, champ_pass),
            candidate_confirmation_scores=_binary_scores(confirmation_ids, cand_pass),
            train_signal=0.65 + 0.1 * cycle,
            gpu_seconds=180.0,
            weight_train_tokens=5000,
            input_tokens=1000,
            output_tokens=500,
            failure_tokens=200,
        )

    def evaluate_test_arm(
        self,
        *,
        arm_name: str,
        model_or_adapter: str,
        harness_patch_dir: str | None,
        kernel_artifact: str | None,
        test_ids: tuple[str, ...],
    ) -> tuple[Mapping[str, float], float]:
        self.evaluated_arms.append(arm_name)
        n = len(test_ids)
        if arm_name == ARM_BASE:
            return _binary_scores(test_ids, 2), 10.0
        if arm_name == ARM_WEIGHTS_ONLY:
            return _binary_scores(test_ids, 5), 10.0
        if arm_name == ARM_HARNESS_ONLY:
            return _binary_scores(test_ids, 4), 10.0
        if arm_name == ARM_KERNELS_ONLY:
            score_n = 0 if self.regress_test_kernels else 2
            speedup = 2.0 if kernel_artifact and "cycle_2" in kernel_artifact else (
                1.5 if kernel_artifact else 1.0
            )
            return _binary_scores(test_ids, score_n), 10.0 / speedup
        if arm_name == ARM_TRIAXIS:
            speedup = 2.0 if kernel_artifact and "cycle_2" in kernel_artifact else (
                1.5 if kernel_artifact else 1.0
            )
            return _binary_scores(test_ids, min(n, 8)), 10.0 / speedup
        raise AssertionError(f"Unexpected arm_name: {arm_name}")

    def evaluate_multi_harness(
        self,
        *,
        base_model: str,
        candidate_model: str,
        harness_names: tuple[str, ...],
        test_ids: tuple[str, ...],
    ) -> Sequence[HarnessEvalArm]:
        primary_name = harness_names[0]
        secondary_name = harness_names[1]
        if self.overfit_multi_harness:
            return (
                HarnessEvalArm(
                    harness_name=primary_name,
                    base_scores=_binary_scores(test_ids, 3),
                    candidate_scores=_binary_scores(test_ids, 9),
                    is_primary=True,
                ),
                HarnessEvalArm(
                    harness_name=secondary_name,
                    base_scores=_binary_scores(test_ids, 5),
                    candidate_scores=_binary_scores(test_ids, 5),
                    is_primary=False,
                ),
            )
        return (
            HarnessEvalArm(
                harness_name=primary_name,
                base_scores=_binary_scores(test_ids, 3),
                candidate_scores=_binary_scores(test_ids, 9),
                is_primary=True,
            ),
            HarnessEvalArm(
                harness_name=secondary_name,
                base_scores=_binary_scores(test_ids, 3),
                candidate_scores=_binary_scores(test_ids, 8),
                is_primary=False,
            ),
        )


def _base_config(
    tmp_path: Path,
    *,
    enable_multi_harness: bool = False,
) -> TriAxisConfig:
    return TriAxisConfig(
        base_model="Qwen/Qwen3-4B",
        output_dir=str(tmp_path / "triaxis-out"),
        max_cycles=2,
        op_families=("rmsnorm", "softmax"),
        kernel_forks_per_cycle=4,
        min_kernel_speedup=1.0,
        confirmation_slice_size=10,
        gpu_hourly_usd=3.60,
        train_ids=tuple(f"train_{i:02d}" for i in range(12)),
        confirmation_pool_ids=tuple(f"conf_{i:02d}" for i in range(20)),
        test_ids=tuple(f"test_{i:02d}" for i in range(10)),
        enable_multi_harness_eval=enable_multi_harness,
        eval_harnesses=("harness_alpha", "harness_beta") if enable_multi_harness else (),
        blocks={"guard": True, "rrsi": True},
    )


def test_two_cycle_triaxis_coopt_streaming_accounting_and_attribution(tmp_path: Path) -> None:
    cfg = _base_config(tmp_path, enable_multi_harness=True)
    runner = _FakeTriAxisRunner()

    report = run_triaxis_coopt(cfg, runner=runner)

    assert report.cycles_completed == 2
    assert report.stopped_reason == "completed_max_cycles"
    assert report.certified is True
    assert report.certification_failures == ()
    assert report.test_reads == 1

    # Disjoint confirmation slices across cycles, zero overlap with train/test.
    slice_1 = set(report.cycles[0].confirmation_slice_ids)
    slice_2 = set(report.cycles[1].confirmation_slice_ids)
    assert len(slice_1) == 10
    assert len(slice_2) == 10
    assert slice_1.isdisjoint(slice_2)
    assert slice_1.isdisjoint(set(cfg.test_ids))
    assert slice_2.isdisjoint(set(cfg.test_ids))

    # Kernel failure trajectories streamed directly into weight leg + persisted JSONL.
    assert report.total_kernel_pairs_streamed == 2
    assert len(runner.received_pairs_by_cycle[1]) == 1
    assert len(runner.received_pairs_by_cycle[2]) == 2
    assert runner.received_pairs_by_cycle[1][0].error_class == "parity_mismatch"
    pairs_path = Path(report.output_dir) / "kernel_preference_pairs.jsonl"
    assert pairs_path.is_file()
    assert len(pairs_path.read_text(encoding="utf-8").strip().splitlines()) == 2

    # Champion state updated cleanly across all 3 axes.
    assert report.champion_model == "model-cycle-2"
    assert report.champion_harness == "/artifacts/harness_cycle_2"
    assert report.champion_kernel == "/artifacts/kernel_cycle_2.py"
    assert report.champion_kernel_speedup == pytest.approx(2.0)
    assert report.weights_changed and report.harness_changed and report.kernel_changed

    # Unified spend + complete-task token accounting across all 3 axes (2 cycles + 5 final test arms).
    # Per cycle GPU seconds: 72 (kernels) + 36 (harness) + 180 (weights) = 288s -> 576s cycles.
    # Final test GPU seconds: base(100) + weights(100) + harness(100) + kernels(50) + triaxis(50) = 400s.
    assert report.spend["gpu_seconds"] == pytest.approx(976.0)
    # At $3.60/hr ($0.001/s), 976s = $0.976 exactly.
    assert report.spend["gpu_usd"] == pytest.approx(0.976)
    assert report.per_axis_accounting["kernels"]["legs_run"] == 2
    assert report.per_axis_accounting["harness"]["legs_run"] == 2
    assert report.per_axis_accounting["weights"]["legs_run"] == 2
    assert report.per_axis_accounting["final_test"]["arms_run"] == 5
    assert report.per_axis_accounting["final_test"]["gpu_seconds"] == pytest.approx(400.0)
    assert report.token_accounting["weight_train_tokens"] == 10_000
    assert report.token_accounting["completed_tasks"] == 8
    assert report.token_accounting["total_tokens"] > 10_000

    # 4-arm attribution on untouched test:
    # Base: 0.20 score @ 10s ($0.01/task @ $3.60/hr) -> 20 tasks / GPU-$
    # Kernels-only: 0.20 score @ 5s -> 40 tasks / GPU-$ (2.0x speedup, 0.0 accuracy delta)
    # Tri-axis: 0.80 score @ 5s -> 160 tasks / GPU-$ (8.0x = 4.0x accuracy * 2.0x speedup)
    attr = report.attribution
    assert attr is not None
    assert attr.base_score == pytest.approx(0.2)
    assert attr.weights_accuracy_delta == pytest.approx(0.3)
    assert attr.harness_accuracy_delta == pytest.approx(0.2)
    assert attr.kernels_accuracy_delta == pytest.approx(0.0)
    assert attr.triaxis_accuracy_delta == pytest.approx(0.6)
    assert attr.weights_harness_interaction == pytest.approx(0.1)
    assert attr.verified_kernel_speedup == pytest.approx(2.0)
    assert attr.base_tasks_per_gpu_dollar == pytest.approx(20.0)
    assert attr.kernels_only_tasks_per_gpu_dollar == pytest.approx(40.0)
    assert attr.triaxis_tasks_per_gpu_dollar == pytest.approx(160.0)
    assert attr.effective_tasks_per_gpu_dollar_ratio == pytest.approx(8.0)
    assert attr.regressed_axes == ()
    assert attr.paired_stats_vs_base[ARM_TRIAXIS]["test_kind"] == "mcnemar"
    assert attr.paired_stats_vs_base[ARM_TRIAXIS]["significant_improvement"] is True

    # Multi-harness report certified genuine cross-harness transfer.
    assert report.multi_harness is not None
    assert report.multi_harness.verdict == VERDICT_HARNESS_INDEPENDENT_GAIN
    assert report.multi_harness.certified is True


def test_rollback_on_unverified_kernel_and_regressed_weights_preserves_accounting(
    tmp_path: Path,
) -> None:
    cfg = _base_config(tmp_path)
    runner = _FakeTriAxisRunner(
        fail_kernel_cycle_2=True,
        regress_weights_cycle_2=True,
    )

    report = run_triaxis_coopt(cfg, runner=runner)

    # Cycle 1 promoted; cycle 2 rolled back both kernel and weight legs cleanly.
    c1, c2 = report.cycles
    assert c1.kernel_promoted is True
    assert c1.weight_promoted is True
    assert c2.kernel_promoted is False
    assert c2.kernel_rolled_back is True
    assert c2.weight_promoted is False
    assert c2.weight_rolled_back is True

    # Champions stay at cycle-1 verified artifacts (never promoted broken cycle 2).
    assert report.champion_model == "model-cycle-1"
    assert report.champion_kernel == "/artifacts/kernel_cycle_1.py"
    assert report.champion_kernel_speedup == pytest.approx(1.5)

    # Rejected legs STILL counted in unified SpendLedger & CompleteTaskTokenAccount!
    # Cycles: Kernels 72s + 36s = 108s; Harness 36s + 36s = 72s; Weights 180s + 180s = 360s -> 540s.
    # Final test: base(100) + weights(100) + harness(100) + kernels(100/1.5) + triaxis(100/1.5) = 433.3333s.
    assert report.spend["gpu_seconds"] == pytest.approx(540.0 + 300.0 + 200.0 / 1.5, rel=1e-4)
    assert report.per_axis_accounting["kernels"]["rolled_back"] == 1
    assert report.per_axis_accounting["weights"]["rolled_back"] == 1
    assert report.token_accounting["weight_train_tokens"] == 10_000
    assert report.token_accounting["failure_tokens"] >= 750

    # Rejected legs logged into SIM memory, and cross-family cycle-2 (softmax) kernel failure
    # MUST NOT pair against cycle-1's rmsnorm champion!
    assert report.sim_memory_count == 2
    assert c2.kernel_pairs_streamed == 0
    sim_path = Path(report.output_dir) / "sim_memory.json"
    sim_entries = json.loads(sim_path.read_text(encoding="utf-8"))
    assert {e["axis"] for e in sim_entries} == {"kernels", "weights"}


def test_physical_roofline_floor_violation_blocks_kernel_promotion(tmp_path: Path) -> None:
    cfg = _base_config(tmp_path)
    runner = _FakeTriAxisRunner(fail_floor_cycle_2=True)

    report = run_triaxis_coopt(cfg, runner=runner)
    c2 = report.cycles[1]
    assert c2.kernel_promoted is False
    assert c2.kernel_rolled_back is True
    assert "physical" in c2.kernel_reason.lower() or "invalid timing" in c2.kernel_reason.lower()
    assert report.champion_kernel_speedup == pytest.approx(1.5)

    # Direct unit verification of fail-closed promotion eligibility helper
    # even if timing.valid were mistakenly stamped True while physical_floor.valid is False.
    floor_bad = _make_receipt(
        status="PASS",
        correct=True,
        speedup=8.0,
        floor_passed=False,
        timing_valid_override=True,
    )
    ok, _, reason = verify_kernel_promotion_eligibility(floor_bad, current_best_speedup=1.0)
    assert ok is False
    assert "physical roofline floor" in reason


def test_measured_headroom_precheck_skips_saturated_weight_leg(tmp_path: Path) -> None:
    cfg = _base_config(tmp_path)
    runner = _FakeTriAxisRunner(saturated_headroom_cycle_2=True)

    report = run_triaxis_coopt(cfg, runner=runner)
    assert runner.weight_leg_calls == [1]
    assert report.cycles[1].weight_skipped_headroom is True
    assert report.per_axis_accounting["weights"]["skipped_headroom"] == 1
    assert report.per_axis_accounting["weights"]["legs_run"] == 1


def test_certification_refused_on_axis_regression_or_multi_harness_overfit(
    tmp_path: Path,
) -> None:
    # 1. Kernel accuracy regression on untouched test refuses certification.
    cfg_reg = _base_config(tmp_path / "reg")
    rep_reg = run_triaxis_coopt(cfg_reg, runner=_FakeTriAxisRunner(regress_test_kernels=True))
    assert rep_reg.certified is False
    assert ARM_KERNELS_ONLY in rep_reg.attribution.regressed_axes
    assert any("axis regression" in msg for msg in rep_reg.certification_failures)

    # 2. Multi-harness single-harness overfit refuses certification.
    cfg_ovf = _base_config(tmp_path / "ovf", enable_multi_harness=True)
    rep_ovf = run_triaxis_coopt(cfg_ovf, runner=_FakeTriAxisRunner(overfit_multi_harness=True))
    assert rep_ovf.multi_harness is not None
    assert rep_ovf.multi_harness.verdict == VERDICT_HARNESS_BOUND_OVERFIT
    assert rep_ovf.multi_harness.certified is False
    assert rep_ovf.certified is False
    assert any("multi-harness" in msg for msg in rep_ovf.certification_failures)


def test_split_hygiene_overlap_refused_loudly(tmp_path: Path) -> None:
    cfg = TriAxisConfig(
        base_model="Qwen/Qwen3-4B",
        output_dir=str(tmp_path / "bad-split"),
        train_ids=("task_01", "task_02"),
        confirmation_pool_ids=("task_02", "task_03"),
        test_ids=("task_04",),
        confirmation_slice_size=1,
    )
    with pytest.raises(ActuatorRefusal):
        run_triaxis_coopt(cfg, runner=_FakeTriAxisRunner())


def test_multi_harness_generalization_genuine_vs_overfit_and_continuous() -> None:
    task_ids = tuple(f"task_{i:02d}" for i in range(12))

    # 1. Genuine cross-harness transfer (>= 2 harnesses improve, zero regress).
    genuine = evaluate_multi_harness_generalization(
        [
            HarnessEvalArm(
                harness_name="harness_alpha",
                base_scores=_binary_scores(task_ids, 4),
                candidate_scores=_binary_scores(task_ids, 10),
                is_primary=True,
            ),
            HarnessEvalArm(
                harness_name="harness_beta",
                base_scores=_binary_scores(task_ids, 4),
                candidate_scores=_binary_scores(task_ids, 9),
            ),
        ],
        base_model="base-model",
        candidate_model="cand-model",
    )
    assert genuine.verdict == VERDICT_HARNESS_INDEPENDENT_GAIN
    assert genuine.certified is True
    assert genuine.primary_delta == pytest.approx(0.5)
    assert genuine.min_other_harness_delta == pytest.approx(5 / 12)
    assert genuine.transfer_ratio == pytest.approx((5 / 12) / 0.5)
    assert genuine.regressing_harnesses == ()
    assert genuine.per_harness["harness_alpha"].test_kind == "mcnemar"
    assert genuine.per_harness["harness_alpha"].ci_95 is not None

    # 2. Single-harness gain + stall on second harness -> harness_bound_overfit.
    stalled = evaluate_multi_harness_generalization(
        [
            HarnessEvalArm(
                harness_name="harness_alpha",
                base_scores=_binary_scores(task_ids, 3),
                candidate_scores=_binary_scores(task_ids, 10),
                is_primary=True,
            ),
            HarnessEvalArm(
                harness_name="harness_beta",
                base_scores=_binary_scores(task_ids, 5),
                candidate_scores=_binary_scores(task_ids, 5),
            ),
        ]
    )
    assert stalled.verdict == VERDICT_HARNESS_BOUND_OVERFIT
    assert stalled.certified is False
    assert stalled.transfer_ratio == pytest.approx(0.0)

    # 3. Single-harness gain + statistically significant regression on second -> harness_bound_overfit.
    reg_other = evaluate_multi_harness_generalization(
        [
            HarnessEvalArm(
                harness_name="harness_alpha",
                base_scores=_binary_scores(task_ids, 3),
                candidate_scores=_binary_scores(task_ids, 10),
                is_primary=True,
            ),
            HarnessEvalArm(
                harness_name="harness_beta",
                base_scores=_binary_scores(task_ids, 10),
                candidate_scores=_binary_scores(task_ids, 3),
            ),
        ]
    )
    assert reg_other.verdict == VERDICT_HARNESS_BOUND_OVERFIT
    assert reg_other.certified is False
    assert "harness_beta" in reg_other.regressing_harnesses
    assert reg_other.transfer_ratio is not None and reg_other.transfer_ratio < 0.0

    # 4. Continuous scores across 3 harnesses using Wilcoxon + paired bootstrap CI.
    cont_base = {tid: 0.30 + 0.01 * i for i, tid in enumerate(task_ids)}
    cont_cand_a = {tid: v + 0.20 for tid, v in cont_base.items()}
    cont_cand_b = {tid: v + 0.15 for tid, v in cont_base.items()}
    cont_report = evaluate_multi_harness_generalization(
        [
            HarnessEvalArm(
                harness_name="harness_alpha",
                base_scores=cont_base,
                candidate_scores=cont_cand_a,
                is_primary=True,
            ),
            HarnessEvalArm(
                harness_name="harness_beta",
                base_scores=cont_base,
                candidate_scores=cont_cand_b,
            ),
        ]
    )
    assert cont_report.verdict == VERDICT_HARNESS_INDEPENDENT_GAIN
    assert cont_report.certified is True
    assert cont_report.per_harness["harness_alpha"].test_kind == "wilcoxon"
    assert cont_report.transfer_ratio == pytest.approx(0.75)

    # 5. Pure regression and pure no-gain verdicts + <2 harness refusal.
    all_reg = evaluate_multi_harness_generalization(
        [
            HarnessEvalArm(
                harness_name="harness_alpha",
                base_scores=_binary_scores(task_ids, 10),
                candidate_scores=_binary_scores(task_ids, 2),
            ),
            HarnessEvalArm(
                harness_name="harness_beta",
                base_scores=_binary_scores(task_ids, 10),
                candidate_scores=_binary_scores(task_ids, 3),
            ),
        ]
    )
    assert all_reg.verdict == VERDICT_REGRESSED
    assert all_reg.certified is False

    flat = evaluate_multi_harness_generalization(
        [
            HarnessEvalArm(
                harness_name="harness_alpha",
                base_scores=_binary_scores(task_ids, 6),
                candidate_scores=_binary_scores(task_ids, 6),
            ),
            HarnessEvalArm(
                harness_name="harness_beta",
                base_scores=_binary_scores(task_ids, 6),
                candidate_scores=_binary_scores(task_ids, 6),
            ),
        ]
    )
    assert flat.verdict == VERDICT_NO_GAIN
    assert flat.certified is False

    with pytest.raises(ValueError, match=">= 2"):
        evaluate_multi_harness_generalization(
            [
                HarnessEvalArm(
                    harness_name="only_one",
                    base_scores=_binary_scores(task_ids, 4),
                    candidate_scores=_binary_scores(task_ids, 8),
                )
            ]
        )

    # NaN candidate triggers catastrophic regression refusal.
    nan_scores = dict(cont_cand_b)
    nan_scores[task_ids[0]] = math.nan
    nan_rep = evaluate_multi_harness_generalization(
        [
            HarnessEvalArm(
                harness_name="harness_alpha",
                base_scores=cont_base,
                candidate_scores=cont_cand_a,
                is_primary=True,
            ),
            HarnessEvalArm(
                harness_name="harness_beta",
                base_scores=cont_base,
                candidate_scores=nan_scores,
            ),
        ]
    )
    assert nan_rep.certified is False
    assert "harness_beta" in nan_rep.regressing_harnesses


def test_triaxis_cli_and_catalog_recipe_parse(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _base_config(tmp_path)
    cfg_path = tmp_path / "triaxis.json"
    cfg_path.write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

    parser = argparse.ArgumentParser(prog="actuator")
    subparsers = parser.add_subparsers(dest="command")
    add_triaxis_subparser(subparsers)

    # Validate-only CLI invocation.
    args = parser.parse_args(["triaxis", "run", "--config", str(cfg_path), "--validate-only", "--json"])
    assert run_triaxis_cli(args) == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["valid"] is True
    assert val_out["remaining_slices_count"] == 2

    # Run with injected runner + inspect via `triaxis status --json`.
    run_args = parser.parse_args(["triaxis", "run", "--config", str(cfg_path), "--json"])
    assert run_triaxis_cli(run_args, runner=_FakeTriAxisRunner()) == 0
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["certified"] is True

    status_args = parser.parse_args(
        ["triaxis", "status", "--output-dir", cfg.output_dir, "--json"]
    )
    assert run_triaxis_cli(status_args) == 0
    status_out = json.loads(capsys.readouterr().out)
    assert status_out["test_reads"] == 1
    assert load_triaxis_status(cfg.output_dir)["certified"] is True

    # Catalog recipe parses cleanly under Actuator's pipeline schema and invokes a `triaxis` step.
    recipe_path = Path(__file__).resolve().parents[2] / "recipes/catalog/rsi/triaxis-coopt.yaml"
    parsed = load_recipe_or_pipeline(recipe_path)
    step_kinds = [step.kind for step in parsed.steps]
    assert "triaxis" in step_kinds
    assert "bundle" in step_kinds


def test_honest_certification_blocks_zero_promoted_axes_and_nonsignificant_gains(
    tmp_path: Path,
) -> None:
    """0 promoted axes + 1% latency noise MUST NOT certify; +1/10 non-significant gain MUST NOT promote or certify."""

    class _NoiseAndWeakGainRunner(_FakeTriAxisRunner):
        def __init__(self, *, mode: str) -> None:
            super().__init__()
            self.mode = mode

        def run_kernel_leg(self, **kwargs: object) -> KernelLegOutcome:
            op_family = str(kwargs["op_family"])
            return KernelLegOutcome(
                op_family=op_family,
                best_receipt=_make_receipt(
                    status="FAIL",
                    correct=False,
                    compiled=False,
                    speedup=None,
                    candidate_us=None,
                    op_family=op_family,
                    error_class="compile_error",
                ),
                gpu_seconds=1.0,
            )

        def run_harness_leg(self, **kwargs: object) -> HarnessLegOutcome:
            dev_ids = kwargs["dev_ids"]
            assert isinstance(dev_ids, tuple)
            # +1/10 gain (p_imp = 0.5 >> 0.05) -> MUST NOT promote!
            return HarnessLegOutcome(
                candidate_patch_dir="/tmp/weak-harness",
                champion_dev_scores=_binary_scores(dev_ids, 4),
                candidate_dev_scores=_binary_scores(dev_ids, 5),
                gpu_seconds=1.0,
            )

        def run_weight_leg(self, **kwargs: object) -> WeightLegOutcome:
            conf_ids = kwargs["confirmation_ids"]
            assert isinstance(conf_ids, tuple)
            if self.mode in ("zero_promoted_latency_noise", "weak_gain"):
                # +1/10 gain (p_imp = 0.5 >> 0.05) -> MUST NOT promote!
                return WeightLegOutcome(
                    candidate_model="weak-cand-model",
                    champion_confirmation_scores=_binary_scores(conf_ids, 4),
                    candidate_confirmation_scores=_binary_scores(conf_ids, 5),
                    gpu_seconds=1.0,
                )
            # Promoted weights in cycles, but only +1/10 on final test (non-significant!).
            return WeightLegOutcome(
                candidate_model="promoted-in-cycle-only",
                champion_confirmation_scores=_binary_scores(conf_ids, 2),
                candidate_confirmation_scores=_binary_scores(conf_ids, 8),
                gpu_seconds=1.0,
            )

        def evaluate_test_arm(
            self,
            *,
            arm_name: str,
            model_or_adapter: str,
            harness_patch_dir: str | None,
            kernel_artifact: str | None,
            test_ids: tuple[str, ...],
        ) -> tuple[Mapping[str, float], float]:
            if self.mode == "zero_promoted_latency_noise":
                # Identical accuracy (4/10) across all arms, but 1% random latency noise on triaxis!
                lat = 9.90 if arm_name == ARM_TRIAXIS else 10.0
                return _binary_scores(test_ids, 4), lat
            if self.mode == "weak_gain":
                # +1/10 on test with 1% faster latency and 0 promoted axes.
                sc = 5 if arm_name == ARM_TRIAXIS else 4
                lat = 9.90 if arm_name == ARM_TRIAXIS else 10.0
                return _binary_scores(test_ids, sc), lat
            # Promoted weight axis, but final test shows only +1/10 (p=0.5) and 2% latency noise (no kernel promoted!).
            sc = 5 if arm_name in (ARM_WEIGHTS_ONLY, ARM_TRIAXIS) else 4
            lat = 9.80 if arm_name == ARM_TRIAXIS else 10.0
            return _binary_scores(test_ids, sc), lat

    # Case 1: 0 promoted axes + 1% faster latency noise -> NEVER certified!
    cfg1 = _base_config(tmp_path / "zero_promoted")
    rep1 = run_triaxis_coopt(cfg1, runner=_NoiseAndWeakGainRunner(mode="zero_promoted_latency_noise"))
    assert rep1.weights_changed is False
    assert rep1.harness_changed is False
    assert rep1.kernel_changed is False
    assert rep1.certified is False
    assert any("promoted_axes_count=0" in msg for msg in rep1.certification_failures)

    # Case 2: +1/10 non-significant cycle gains MUST NOT promote harness or weights, and MUST NOT certify!
    cfg2 = _base_config(tmp_path / "weak_gain")
    rep2 = run_triaxis_coopt(cfg2, runner=_NoiseAndWeakGainRunner(mode="weak_gain"))
    assert all(not c.harness_promoted for c in rep2.cycles)
    assert all(not c.weight_promoted for c in rep2.cycles)
    assert rep2.certified is False

    # Case 3: Weights promoted in cycles, but final test has only +1/10 (p=0.5) + 2% latency noise
    # (no kernel promoted) -> latency noise IGNORED, MUST NOT certify!
    cfg3 = _base_config(tmp_path / "weak_final_test")
    rep3 = run_triaxis_coopt(cfg3, runner=_NoiseAndWeakGainRunner(mode="promoted_weights_weak_test"))
    assert rep3.weights_changed is True
    assert rep3.kernel_changed is False
    assert rep3.certified is False
    assert any("statistically significant" in msg for msg in rep3.certification_failures)


def test_per_family_kernel_champions_no_cross_family_pairing_and_final_test_spend_cap(
    tmp_path: Path,
) -> None:
    """Per-family kernel champions compare only within op_family; no cross-family pairing; spend cap enforced on final test."""

    class _PerFamilyKernelRunner(_FakeTriAxisRunner):
        def run_kernel_leg(self, **kwargs: object) -> KernelLegOutcome:
            cycle = int(kwargs["cycle"])
            op_family = str(kwargs["op_family"])
            # Cycle 1: rmsnorm achieves 2.2x.
            # Cycle 2: softmax achieves 1.4x (slower than rmsnorm's 2.2x, MUST STILL promote as softmax's champion!).
            speedup = 2.2 if cycle == 1 else 1.4
            receipt = _make_receipt(
                status="PASS",
                correct=True,
                compiled=True,
                speedup=speedup,
                candidate_us=100.0 / speedup,
                baseline_us=100.0,
                op_family=op_family,
            )
            return KernelLegOutcome(
                op_family=op_family,
                best_receipt=receipt,
                best_source=f"def run_kernel(x): return x  # {op_family}_v{cycle}",
                best_speedup=speedup,
                artifact_path=f"/artifacts/{op_family}_cycle_{cycle}.py",
                gpu_seconds=10.0,
            )

    cfg = _base_config(tmp_path / "per_family")
    rep = run_triaxis_coopt(cfg, runner=_PerFamilyKernelRunner())
    assert rep.cycles[0].kernel_promoted is True
    assert rep.cycles[1].kernel_promoted is True
    assert rep.champion_speedup_by_family["rmsnorm"] == pytest.approx(2.2)
    assert rep.champion_speedup_by_family["softmax"] == pytest.approx(1.4)
    assert rep.champion_kernel_by_family["rmsnorm"] == "/artifacts/rmsnorm_cycle_1.py"
    assert rep.champion_kernel_by_family["softmax"] == "/artifacts/softmax_cycle_2.py"

    # Direct verification: extract_kernel_preference_pairs NEVER pairs across op families,
    # and DOES pair within the same op family!
    fail_softmax = KernelLegOutcome(
        op_family="softmax",
        best_receipt=_make_receipt(status="FAIL", correct=False, compiled=False, speedup=None, candidate_us=None, op_family="softmax"),
        trajectories=(
            ForgeTrajectoryRecord(
                run_id="r1",
                op_family="softmax",
                task_id="soft-1",
                prompt="Optimize softmax",
                passing_kernel=None,
                failing_kernel="def run_kernel(x): return 0",
                error_class="compile_error",
                speedup=None,
                candidate_us=None,
                baseline_us=100.0,
                isolation_mode="subprocess_local",
                verified=False,
                merkle_hash="h1",
            ),
        ),
    )
    cross_pairs = extract_kernel_preference_pairs(
        cycle=2,
        outcome=fail_softmax,
        fallback_passing_by_family={"rmsnorm": "def run_kernel(x): return rmsnorm(x)"},
    )
    assert cross_pairs == []

    same_pairs = extract_kernel_preference_pairs(
        cycle=2,
        outcome=fail_softmax,
        fallback_passing_by_family={
            "rmsnorm": "def run_kernel(x): return rmsnorm(x)",
            "softmax": "def run_kernel(x): return softmax(x)",
        },
    )
    assert len(same_pairs) == 1
    assert same_pairs[0].op_family == "softmax"
    assert "softmax" in same_pairs[0].chosen_kernel

    # Final-test spend cap enforcement: cycles cost $0.576 at $3.60/hr; setting max_cost_usd=0.65
    # allows cycles to finish, then stops final test mid-way (each 100s arm costs $0.10 > remaining $0.074).
    capped_cfg = _base_config(tmp_path / "capped_final_test").model_copy(
        update={"max_cost_usd": 0.65}
    )
    capped_runner = _FakeTriAxisRunner()
    capped_rep = run_triaxis_coopt(capped_cfg, runner=capped_runner)
    assert capped_rep.stopped_reason == "spend_limit_exceeded"
    assert capped_rep.certified is False
    assert capped_rep.attribution is None
    assert len(capped_runner.evaluated_arms) < 5
    assert capped_rep.spend["stopped_budget"] is True
    assert any("spend limit" in msg for msg in capped_rep.certification_failures)


def test_subprocess_triaxis_runner_via_cli_and_pipeline_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`actuator triaxis run` instantiates SubprocessTriAxisRunner directly (no unconditional refusal)
    and wires kernel_opt, harness skip, weight forge with streamed kernel pairs, and pipeline `triaxis` step."""
    from actuator.harness.forge import ConfirmationEvalOutput, GenerationTrainOutput
    from actuator.recipes.pipeline import load_recipe_or_pipeline, run_pipeline
    from actuator.recipes.hardware import Machine

    kernel_calls: list[str] = []
    forge_calls: list[dict[str, object]] = []

    def _fake_kernel_opt_cli(k_args: argparse.Namespace) -> int:
        op_fam = str(k_args.op_family)
        kernel_calls.append(op_fam)
        out_dir = Path(k_args.out)
        (out_dir / "kernels").mkdir(parents=True, exist_ok=True)
        pass_src = f"REPLACED_COUNT = 1\ndef run_kernel(x): return x  # {op_fam}"
        (out_dir / "kernels" / f"{op_fam}.py").write_text(pass_src, encoding="utf-8")
        receipt = _make_receipt(
            status="PASS",
            correct=True,
            compiled=True,
            speedup=1.6,
            candidate_us=62.5,
            baseline_us=100.0,
            op_family=op_fam,
        )
        (out_dir / "trajectories.jsonl").write_text(
            json.dumps(
                {
                    "run_id": "test-run",
                    "op_family": op_fam,
                    "task_id": f"{op_fam}-01",
                    "prompt": f"Optimize {op_fam}",
                    "passing_kernel": pass_src,
                    "failing_kernel": "def run_kernel(x): return 1/0",
                    "error_class": "runtime_error",
                    "speedup": 1.6,
                    "candidate_us": 62.5,
                    "baseline_us": 100.0,
                    "isolation_mode": "subprocess_local",
                    "verified": True,
                    "merkle_hash": "abc",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (out_dir / "kernel_opt_result.json").write_text(
            json.dumps({"verification_receipts": [receipt.as_dict()]}),
            encoding="utf-8",
        )
        return 0

    class _FakeSubprocessForgeRunner:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = dict(kwargs)
            forge_calls.append(self.kwargs)

        def propose_and_train(self, request: object) -> GenerationTrainOutput:
            out_dir = Path(getattr(request, "out_dir")) / "trained_adapter"
            out_dir.mkdir(parents=True, exist_ok=True)
            return GenerationTrainOutput(candidate_artifact=str(out_dir))

        def evaluate_confirmation(
            self,
            artifact: str,
            task_ids: Sequence[str],
            *,
            generation: int,
            is_champion: bool,
        ) -> ConfirmationEvalOutput:
            n_pass = 2 if (is_champion or artifact == "Qwen/Qwen3-4B") else min(len(task_ids), 8)
            return ConfirmationEvalOutput(
                per_task_scores=_binary_scores(task_ids, n_pass),
                format_validity_rate=1.0,
                mean_output_tokens=100.0,
            )

    monkeypatch.setattr("actuator.kernels.cli.run_kernel_opt_cli", _fake_kernel_opt_cli)
    monkeypatch.setattr("actuator.harness.forge.SubprocessForgeRunner", _FakeSubprocessForgeRunner)

    cfg = TriAxisConfig(
        base_model="Qwen/Qwen3-4B",
        output_dir=str(tmp_path / "cli_run"),
        max_cycles=1,
        op_families=("rmsnorm",),
        confirmation_slice_size=10,
        gpu_hourly_usd=3.60,
        train_ids=tuple(f"tr_{i:02d}" for i in range(6)),
        confirmation_pool_ids=tuple(f"co_{i:02d}" for i in range(10)),
        test_ids=tuple(f"te_{i:02d}" for i in range(10)),
        kernel_backend="python_array",
        harness_enabled=False,
        eval_env="env:kernel-bench",
    )
    cfg_path = tmp_path / "cli_triaxis.json"
    cfg_path.write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

    parser = argparse.ArgumentParser(prog="actuator")
    subparsers = parser.add_subparsers(dest="command")
    add_triaxis_subparser(subparsers)
    args = parser.parse_args(["triaxis", "run", "--config", str(cfg_path), "--json"])

    # Runs with runner=None -> instantiates SubprocessTriAxisRunner directly!
    assert isinstance(SubprocessTriAxisRunner.from_config(cfg), SubprocessTriAxisRunner)
    rc = run_triaxis_cli(args)
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["certified"] is True
    assert payload["kernel_changed"] is True
    assert payload["weights_changed"] is True
    assert payload["total_kernel_pairs_streamed"] == 1
    assert kernel_calls == ["rmsnorm"]
    # Verify streamed kernel preference pairs were written into DPO dataset passed to Forge!
    streamed_dpo_paths = [
        str(call["dpo_dataset"])
        for call in forge_calls
        if call.get("dpo_dataset") and "streamed_kernel_dpo.jsonl" in str(call["dpo_dataset"])
    ]
    assert streamed_dpo_paths and Path(streamed_dpo_paths[0]).is_file()

    # Also verify a pipeline YAML with `kind: triaxis` executes `run_triaxis_coopt` via `run_pipeline`!
    pipe_yaml = tmp_path / "triaxis_pipe.yaml"
    pipe_yaml.write_text(
        "\n".join(
            [
                "run:",
                "  id: triaxis-pipe-test",
                "  seed: 42",
                "model: Qwen/Qwen3-4B",
                "steps:",
                "  - id: tri",
                "    kind: triaxis",
                "    config:",
                "      max_cycles: 1",
                "      op_families: [rmsnorm]",
                "      kernel_backend: python_array",
                "      harness_enabled: false",
                "      confirmation_slice_size: 10",
                "      eval_env: env:kernel-bench",
                "deliver: tri",
                f"report: {tmp_path / 'pipe_out'}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    loaded_pipe = load_recipe_or_pipeline(pipe_yaml)
    cuda_hw = Machine("cuda", (24.0,), ("0",), (24.0,))
    monkeypatch.setattr("actuator.recipes.hardware.detect", lambda: cuda_hw)
    pipe_res = run_pipeline(loaded_pipe, out_dir=tmp_path / "pipe_out")
    assert pipe_res.exit_code == 0
    assert (tmp_path / "pipe_out" / "steps" / "tri" / "triaxis_report.json").is_file()


def test_triaxis_receipt_stages_forge_trajectories_baseline_sha_and_multi_harness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify StageResult reconstruction, forge_trajectories.jsonl loading, baseline SHA rejection,
    min_kernel_speedup=1.05 default, HarnessPatchArtifact field reading, and per-harness eval enforcement."""
    from actuator.harness.contracts import HarnessPatchArtifact
    from actuator.harness.triaxis import (
        SubprocessTriAxisRunner,
        _receipt_from_dict,
        _trajectories_from_kernel_dir,
    )
    from actuator.kernels.roofline import check_physical_floor
    from actuator.kernels.verifier import StageResult

    # 1. Default min_kernel_speedup is 1.05 (5% noise margin, not 1.00).
    cfg_default = TriAxisConfig(
        base_model="Qwen/Qwen3-4B",
        output_dir=str(tmp_path / "def"),
        train_ids=("tr_0",),
        confirmation_pool_ids=("co_0",),
        test_ids=("te_0",),
    )
    assert cfg_default.min_kernel_speedup == pytest.approx(1.05)

    # 2. _receipt_from_dict reconstructs real StageResult(stage=..., message=...) cleanly.
    stage_orig = StageResult(
        stage="smoke",
        passed=True,
        skipped=False,
        cases_run=2,
        max_abs_err=1e-5,
        max_rel_err=1e-4,
        tol_atol=1e-3,
        tol_rtol=1e-3,
        signal_margin=10.0,
        error_class="",
        message="ok",
    )
    rec_orig = _make_receipt(speedup=1.4, op_family="rmsnorm")
    rec_dict = rec_orig.as_dict()
    rec_dict["stages"] = [stage_orig.as_dict()]
    rebuilt = _receipt_from_dict(rec_dict)
    assert len(rebuilt.stages) == 1
    assert rebuilt.stages[0].stage == "smoke"
    assert rebuilt.stages[0].message == "ok"
    assert rebuilt.stages[0].cases_run == 2
    assert rebuilt.stages[0].passed is True

    # 3. _trajectories_from_kernel_dir prefers forge_trajectories.jsonl (with trajectories.jsonl fallback).
    run_dir = tmp_path / "krun"
    run_dir.mkdir()
    (run_dir / "forge_trajectories.jsonl").write_text(
        json.dumps(
            {
                "run_id": "r1",
                "op_family": "rmsnorm",
                "task_id": "t1",
                "prompt": "opt rmsnorm",
                "passing_kernel": "def run_kernel(x): return x",
                "failing_kernel": "def run_kernel(x): return 1/0",
                "verified": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    trajs = _trajectories_from_kernel_dir(run_dir, {}, op_family="rmsnorm")
    assert len(trajs) == 1
    assert trajs[0].task_id == "t1"
    assert trajs[0].verified is True

    # 4. Unchanged baseline SHA-256 kernel is REFUSED even with speedup > 1.05!
    same_sha_receipt = _make_receipt(speedup=1.25, op_family="rmsnorm")
    ok_same, _, reason_same = verify_kernel_promotion_eligibility(
        same_sha_receipt,
        current_best_speedup=1.0,
        min_speedup=1.05,
        baseline_kernel_sha256=same_sha_receipt.kernel_sha256,
    )
    assert ok_same is False
    assert "baseline reference" in reason_same

    # Below 1.05 noise margin is refused under default min_speedup=1.05.
    noisy_receipt = _make_receipt(speedup=1.02, op_family="rmsnorm")
    ok_noise, _, reason_noise = verify_kernel_promotion_eligibility(
        noisy_receipt,
        current_best_speedup=1.0,
    )
    assert ok_noise is False
    assert "min_kernel_speedup" in reason_noise

    # 5. Roofline physical floor: Blackwell L2 (<= 160 MiB) allows 95% theoretical HBM while rejecting 173%.
    bw_theo = 1792e9
    bw_sust = 1300e9
    nbytes_32m = 32 * 1024 * 1024
    us_95pct = (nbytes_32m / (bw_theo * 0.95)) * 1e6
    us_173pct = (nbytes_32m / (bw_theo * 1.73)) * 1e6
    fc_ok = check_physical_floor(
        measured_us=us_95pct,
        bytes_touched=nbytes_32m,
        sustained_bw_bytes_per_s=bw_sust,
        theoretical_bw_bytes_per_s=bw_theo,
    )
    assert fc_ok.valid is True
    assert fc_ok.sustained_bw_utilization_pct is not None and fc_ok.sustained_bw_utilization_pct > 100.0
    fc_cheat = check_physical_floor(
        measured_us=us_173pct,
        bytes_touched=nbytes_32m,
        sustained_bw_bytes_per_s=bw_sust,
        theoretical_bw_bytes_per_s=bw_theo,
    )
    assert fc_cheat.valid is False
    assert fc_cheat.reason == "below_physical_roofline_floor"

    # 6. Harness leg refuses loudly when harness_enabled=True without rollout runner.
    runner_no_harness = SubprocessTriAxisRunner(
        output_dir=tmp_path / "h_refuse",
        base_model="Qwen/Qwen3-4B",
        harness_enabled=True,
    )
    from actuator.harness.refine import BudgetLedger

    with pytest.raises(ActuatorRefusal, match="harness_enabled=True"):
        runner_no_harness.run_harness_leg(
            cycle=1,
            current_model="Qwen/Qwen3-4B",
            current_harness=None,
            current_kernel=None,
            train_ids=("tr_0",),
            dev_ids=("co_0",),
            rollout_budget=BudgetLedger(max_rollout_calls=5),
            blocks_config=cfg_default.to_blocks_config(),
            kernel_failures=(),
            sim_memory=(),
        )

    # Harness leg reads real HarnessPatchArtifact fields (per_task_scores_before/after, promoted, patch_dir, reason).
    patch_dir = tmp_path / "h_patch_out"
    patch_dir.mkdir()

    def _fake_refine_harness(**_kwargs: object) -> HarnessPatchArtifact:
        return HarnessPatchArtifact(
            patch_id="p1",
            engine="gepa",
            base_surface_sha256="abc",
            patch_dir=patch_dir,
            changed_files=("prompt.md",),
            diff_text="+rule",
            dev_score_before=0.25,
            dev_score_after=0.75,
            escaped_violations=0,
            guard_block_rate_before=0.0,
            guard_block_rate_after=0.0,
            promoted=True,
            reason="improved dev score",
            per_task_scores_before={"co_0": 0.0, "co_1": 0.5},
            per_task_scores_after={"co_0": 1.0, "co_1": 0.5},
        )

    monkeypatch.setattr("actuator.harness.refine.refine_harness", _fake_refine_harness)
    runner_with_harness = SubprocessTriAxisRunner(
        output_dir=tmp_path / "h_ok",
        base_model="Qwen/Qwen3-4B",
        harness_enabled=True,
        harness_surface=object(),
        harness_target=object(),
        harness_rollout_runner=object(),
        harness_semantic_floor=object(),
    )
    h_out = runner_with_harness.run_harness_leg(
        cycle=1,
        current_model="Qwen/Qwen3-4B",
        current_harness=None,
        current_kernel=None,
        train_ids=("tr_0",),
        dev_ids=("co_0", "co_1"),
        rollout_budget=BudgetLedger(max_rollout_calls=5),
        blocks_config=cfg_default.to_blocks_config(),
        kernel_failures=(),
        sim_memory=(),
    )
    assert h_out.skipped is False
    assert h_out.candidate_patch_dir == str(patch_dir)
    assert h_out.champion_dev_scores == {"co_0": 0.0, "co_1": 0.5}
    assert h_out.candidate_dev_scores == {"co_0": 1.0, "co_1": 0.5}
    assert h_out.extra["missing_per_task_scores"] is False
    assert h_out.summary == "improved dev score"
    assert h_out.extra["promoted"] is True

    # 7. Multi-harness refuses loudly without per-harness evaluators and passes harness_name when provided.
    with pytest.raises(ActuatorRefusal, match="per-harness evaluator"):
        runner_no_harness.evaluate_multi_harness(
            base_model="Qwen/Qwen3-4B",
            candidate_model="cand-model",
            harness_names=("claude-code", "codex"),
            test_ids=("te_0", "te_1"),
        )

    seen_harnesses: list[str] = []

    def _per_harness_eval(
        *,
        harness_name: str,
        base_model: str,
        candidate_model: str,
        test_ids: tuple[str, ...],
    ) -> tuple[dict[str, float], dict[str, float]]:
        _ = (base_model, candidate_model)
        seen_harnesses.append(harness_name)
        gain = 0.8 if harness_name == "claude-code" else 0.7
        return ({t: 0.2 for t in test_ids}, {t: gain for t in test_ids})

    runner_mh = SubprocessTriAxisRunner(
        output_dir=tmp_path / "mh_ok",
        base_model="Qwen/Qwen3-4B",
        multi_harness_evaluators=_per_harness_eval,
    )
    mh_arms = runner_mh.evaluate_multi_harness(
        base_model="Qwen/Qwen3-4B",
        candidate_model="cand-model",
        harness_names=("claude-code", "codex"),
        test_ids=("te_0", "te_1"),
    )
    assert seen_harnesses == ["claude-code", "codex"]
    assert mh_arms[0].candidate_scores["te_0"] == pytest.approx(0.8)
    assert mh_arms[1].candidate_scores["te_0"] == pytest.approx(0.7)


def test_triaxis_preflight_catalog_recipe_and_no_fabricated_harness_pvalue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression proofs for tri-axis preflight, catalog defaults, and paired harness statistics:
    - Catalog triaxis-coopt.yaml ships with min_kernel_speedup=1.05, harness_enabled=False,
      enable_multi_harness_eval=False, eval_harnesses=[], and passes preflight cleanly.
    - harness_enabled=True without harness runtime AND enable_multi_harness_eval=True without
      per-harness evaluators BOTH fail immediately in preflight with 0 cycles & 0 test reads.
    - Empty per_task_scores_before/after NEVER fabricates identical scores or a paired p-value.
    """
    from actuator.harness.contracts import HarnessPatchArtifact
    from actuator.harness.refine import BudgetLedger
    from actuator.recipes.hardware import Machine
    from actuator.recipes.pipeline import load_recipe_or_pipeline, run_pipeline

    # 1. Shipped catalog recipe checks.
    recipe_path = Path(__file__).resolve().parents[2] / "recipes/catalog/rsi/triaxis-coopt.yaml"
    parsed = load_recipe_or_pipeline(recipe_path)
    tri_step = next(s for s in parsed.steps if s.kind == "triaxis")
    assert tri_step.config["min_kernel_speedup"] == pytest.approx(1.05)
    assert tri_step.config["harness_enabled"] is False
    assert tri_step.config["enable_multi_harness_eval"] is False
    assert tri_step.config["eval_harnesses"] == []

    catalog_cfg = TriAxisConfig.from_dict(
        {
            **{k: v for k, v in tri_step.config.items() if k in TriAxisConfig.model_fields},
            "base_model": str(parsed.model),
            "output_dir": str(tmp_path / "catalog_ok"),
            "train_ids": [f"tr_{i}" for i in range(4)],
            "confirmation_pool_ids": [f"co_{i}" for i in range(20)],
            "test_ids": [f"te_{i}" for i in range(10)],
        }
    )
    catalog_runner = SubprocessTriAxisRunner.from_config(catalog_cfg)
    catalog_runner.preflight(catalog_cfg)

    # 2. harness_enabled=True without harness runtime fails IMMEDIATELY in preflight
    # with 0 cycles run and 0 sealed test reads.
    cfg_h = _base_config(tmp_path / "preflight_h").model_copy(update={"harness_enabled": True})
    runner_h = SubprocessTriAxisRunner.from_config(cfg_h)
    calls_h = {"kernel": 0, "weight": 0, "test": 0}
    monkeypatch.setattr(
        runner_h,
        "run_kernel_leg",
        lambda **_kw: calls_h.__setitem__("kernel", calls_h["kernel"] + 1),
    )
    monkeypatch.setattr(
        runner_h,
        "run_weight_leg",
        lambda **_kw: calls_h.__setitem__("weight", calls_h["weight"] + 1),
    )
    monkeypatch.setattr(
        runner_h,
        "evaluate_test_arm",
        lambda **_kw: calls_h.__setitem__("test", calls_h["test"] + 1),
    )
    with pytest.raises(ActuatorRefusal, match="harness_enabled=True"):
        run_triaxis_coopt(cfg_h, runner=runner_h)
    assert calls_h == {"kernel": 0, "weight": 0, "test": 0}

    # Pipeline preflight also fails BEFORE executing earlier steps (step 0 never runs).
    from actuator.recipes.pipeline import run_pipeline_recipe

    pipe_bad_yaml = tmp_path / "triaxis_bad_harness.yaml"
    pipe_bad_yaml.write_text(
        "\n".join(
            [
                "run:",
                "  id: triaxis-preflight-test",
                "  seed: 42",
                "model: Qwen/Qwen3-4B",
                "steps:",
                "  - id: pre_kernel",
                "    kind: kernel_opt",
                "    config:",
                "      op_family: rmsnorm",
                "      backend: python_array",
                "  - id: tri",
                "    kind: triaxis",
                "    config:",
                "      max_cycles: 1",
                "      op_families: [rmsnorm]",
                "      harness_enabled: true",
                "      eval_env: env:kernel-bench",
                "deliver: tri",
                f"report: {tmp_path / 'pipe_bad_out'}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    earlier_step_calls = {"count": 0}
    monkeypatch.setattr(
        "actuator.kernels.cli.run_kernel_opt_cli",
        lambda *_a, **_kw: earlier_step_calls.__setitem__("count", earlier_step_calls["count"] + 1),
    )
    cuda_hw = Machine("cuda", (24.0,), ("0",), (24.0,))
    monkeypatch.setattr("actuator.recipes.hardware.detect", lambda: cuda_hw)
    with pytest.raises(ActuatorRefusal, match="harness_enabled=True"):
        run_pipeline_recipe(load_recipe_or_pipeline(pipe_bad_yaml), out_dir=tmp_path / "pipe_bad_out")
    assert earlier_step_calls["count"] == 0

    pipe_bad_mh_yaml = tmp_path / "triaxis_bad_mh.yaml"
    pipe_bad_mh_yaml.write_text(
        "\n".join(
            [
                "run:",
                "  id: triaxis-preflight-mh-test",
                "  seed: 42",
                "model: Qwen/Qwen3-4B",
                "steps:",
                "  - id: pre_kernel",
                "    kind: kernel_opt",
                "    config:",
                "      op_family: rmsnorm",
                "      backend: python_array",
                "  - id: tri",
                "    kind: triaxis",
                "    config:",
                "      max_cycles: 1",
                "      op_families: [rmsnorm]",
                "      harness_enabled: false",
                "      enable_multi_harness_eval: true",
                "      eval_harnesses: [pi, opencode]",
                "      eval_env: env:kernel-bench",
                "deliver: tri",
                f"report: {tmp_path / 'pipe_bad_mh_out'}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ActuatorRefusal, match="per-harness evaluator"):
        run_pipeline(load_recipe_or_pipeline(pipe_bad_mh_yaml), out_dir=tmp_path / "pipe_bad_mh_out")
    assert earlier_step_calls["count"] == 0

    # 3. enable_multi_harness_eval=True without distinct per-harness evaluators fails
    # IMMEDIATELY in preflight with 0 cycles run and 0 sealed test reads.
    cfg_mh = _base_config(tmp_path / "preflight_mh", enable_multi_harness=True)
    runner_mh = SubprocessTriAxisRunner.from_config(cfg_mh)
    calls_mh = {"kernel": 0, "weight": 0, "test": 0}
    monkeypatch.setattr(
        runner_mh,
        "run_kernel_leg",
        lambda **_kw: calls_mh.__setitem__("kernel", calls_mh["kernel"] + 1),
    )
    monkeypatch.setattr(
        runner_mh,
        "run_weight_leg",
        lambda **_kw: calls_mh.__setitem__("weight", calls_mh["weight"] + 1),
    )
    monkeypatch.setattr(
        runner_mh,
        "evaluate_test_arm",
        lambda **_kw: calls_mh.__setitem__("test", calls_mh["test"] + 1),
    )
    with pytest.raises(ActuatorRefusal, match="per-harness evaluator"):
        run_triaxis_coopt(cfg_mh, runner=runner_mh)
    assert calls_mh == {"kernel": 0, "weight": 0, "test": 0}

    # 4. HarnessPatchArtifact with empty per-task scores NEVER fabricates identical
    # per-task scores or a paired p-value.
    patch_dir = tmp_path / "h_empty_patch"
    patch_dir.mkdir()

    def _refine_without_per_task(**_kwargs: object) -> HarnessPatchArtifact:
        return HarnessPatchArtifact(
            patch_id="p_empty",
            engine="gepa",
            base_surface_sha256="abc",
            patch_dir=patch_dir,
            changed_files=("prompt.md",),
            diff_text="+rule",
            dev_score_before=0.10,
            dev_score_after=0.90,
            escaped_violations=0,
            guard_block_rate_before=0.0,
            guard_block_rate_after=0.0,
            promoted=True,
            reason="aggregate-only artifact",
        )

    monkeypatch.setattr("actuator.harness.refine.refine_harness", _refine_without_per_task)
    runner_empty_pt = SubprocessTriAxisRunner(
        output_dir=tmp_path / "h_empty_pt",
        base_model="Qwen/Qwen3-4B",
        harness_enabled=True,
        harness_surface=object(),
        harness_target=object(),
        harness_rollout_runner=object(),
        harness_semantic_floor=object(),
    )
    h_empty = runner_empty_pt.run_harness_leg(
        cycle=1,
        current_model="Qwen/Qwen3-4B",
        current_harness=None,
        current_kernel=None,
        train_ids=("tr_0",),
        dev_ids=("co_0", "co_1", "co_2"),
        rollout_budget=BudgetLedger(max_rollout_calls=5),
        blocks_config=catalog_cfg.to_blocks_config(),
        kernel_failures=(),
        sim_memory=(),
    )
    assert h_empty.champion_dev_scores == {}
    assert h_empty.candidate_dev_scores == {}
    assert h_empty.extra["missing_per_task_scores"] is True

    # Inside run_triaxis_coopt: missing per-task scores rolls back with harness_p_value=None
    # instead of synthesizing a bogus paired p-value.
    class _MissingPerTaskHarnessRunner(_FakeTriAxisRunner):
        def run_harness_leg(self, **kwargs: object) -> HarnessLegOutcome:
            return HarnessLegOutcome(
                candidate_patch_dir=str(patch_dir),
                champion_dev_scores={},
                candidate_dev_scores={},
                gpu_seconds=1.0,
                extra={"promoted": True, "missing_per_task_scores": True},
            )

    cfg_empty = _base_config(tmp_path / "empty_pt_campaign")
    rep_empty = run_triaxis_coopt(cfg_empty, runner=_MissingPerTaskHarnessRunner())
    assert rep_empty.cycles
    for cyc in rep_empty.cycles:
        assert cyc.harness_promoted is False
        assert cyc.harness_rolled_back is True
        assert cyc.harness_p_value is None
        assert "missing_per_task_scores" in cyc.harness_reason

    # Real per-task scores produce an authentic paired p-value and promote cleanly.
    cfg_real = _base_config(tmp_path / "real_pt_campaign")
    rep_real = run_triaxis_coopt(cfg_real, runner=_FakeTriAxisRunner())
    assert rep_real.cycles[0].harness_promoted is True
    assert rep_real.cycles[0].harness_p_value is not None
    assert rep_real.cycles[0].harness_p_value < cfg_real.alpha


