"""Tri-axis co-optimization orchestrator: Weights <-> Harness <-> Kernels.

Coordinates Actuator's three mutually reinforcing optimization axes under a
single sealed split contract, unified spend and complete-task token accounting,
and one-shot untouched-test attribution:

1. **Kernel axis** (:mod:`actuator.kernels`): runs parent-graded kernel
   verification and synthesis against real or benchmark shapes, reducing
   rollout latency and streaming passing wins alongside compile/parity failures
   as fresh preference pairs directly into the weight axis. Unverified kernels
   or kernels failing the physical roofline floor are never promoted.
2. **Harness axis** (:mod:`actuator.harness.refine`, :mod:`actuator.harness.blocks`):
   runs regularized harness refinement seeded with rejected-attempt SIM memory
   and recent kernel/code failure diagnostics, gated on the cycle's disjoint
   confirmation slice with hard rollback on regression.
3. **Weight axis** (:mod:`actuator.harness.forge`): checks measured champion
   headroom before training, runs generational ``shared-backbone`` weight
   updates fed by mined and streamed kernel preference pairs, and enforces hard
   rollback on disjoint confirmation slices via :mod:`actuator.eval.stats`.

At the end of the campaign, the untouched ``test`` split is read **exactly
once** (``test_reads == 1``) across frozen arms (``base``, ``weights_only``,
``harness_only``, ``kernels_only``, ``triaxis``) to separate accuracy gain from
verified kernel throughput speedup and compute net effective tasks solved per
GPU-dollar.

Pure Python standard library plus Pydantic and lightweight Actuator modules
(zero ``torch`` imports at module load time).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from actuator.audit.spend import (
    SpendLedger,
    SpendLimitExceededError,
    use_spend_ledger,
)
from actuator.errors import ActuatorRefusal
from actuator.eval.multi_harness import (
    HarnessEvalArm,
    MultiHarnessReport,
    evaluate_multi_harness_generalization,
)
from actuator.eval.stats import (
    ALPHA,
    continuous_paired_test,
    continuous_significant_improvement,
    continuous_significant_regression,
    is_binary_outcomes,
    mcnemar_exact,
    paired_bootstrap_ci,
    paired_counts,
    paired_delta_ci,
    significant_improvement,
    significant_regression,
)
from actuator.harness.blocks import (
    BrightendataGateConfig,
    CoevoRouterConfig,
    CompleteTaskTokenAccount,
    CooptBlocksConfig,
    EdgConfig,
    GuardChecklistConfig,
    RrsiConfig,
)
from actuator.harness.forge import (
    ConfirmationSliceAllocation,
    GateMode,
    OutcomeType,
    SealedSplitTracker,
    TrainingMode,
)
from actuator.harness.refine import BudgetExhaustedError, BudgetLedger
from actuator.kernels.proposer import ForgeTrajectoryRecord, SynthesisReport
from actuator.kernels.verifier import CorrectnessGateError, VerificationReceipt

__all__ = [
    "ARM_BASE",
    "ARM_HARNESS_ONLY",
    "ARM_KERNELS_ONLY",
    "ARM_TRIAXIS",
    "ARM_WEIGHTS_ONLY",
    "TRIAXIS_COMMAND",
    "TRIAXIS_HELP",
    "TRIAXIS_REPORT_SCHEMA",
    "HarnessLegOutcome",
    "KernelLegOutcome",
    "KernelPreferencePair",
    "SimLegEntry",
    "SubprocessTriAxisRunner",
    "TriAxisArmMetrics",
    "TriAxisAttribution",
    "TriAxisConfig",
    "TriAxisCycleRecord",
    "TriAxisReport",
    "TriAxisRunnerProtocol",
    "WeightLegOutcome",
    "add_triaxis_subparser",
    "compute_triaxis_attribution",
    "extract_kernel_preference_pairs",
    "load_triaxis_status",
    "run_triaxis_cli",
    "run_triaxis_coopt",
    "verify_kernel_promotion_eligibility",
]

TRIAXIS_COMMAND = "triaxis"
TRIAXIS_HELP = "run tri-axis (weights <-> harness <-> kernels) co-optimization and inspect reports"
TRIAXIS_REPORT_SCHEMA = "actuator.triaxis.report/v1"

ARM_BASE = "base"
ARM_WEIGHTS_ONLY = "weights_only"
ARM_HARNESS_ONLY = "harness_only"
ARM_KERNELS_ONLY = "kernels_only"
ARM_TRIAXIS = "triaxis"

_EPS = 1e-12


def _atomic_write_text(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = text.encode("utf-8")
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return digest


def _append_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for rec in records:
            handle.write(json.dumps(dict(rec), sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _paired_gate_eval(
    *,
    champion_scores: Mapping[str, float],
    candidate_scores: Mapping[str, float],
    task_ids: Sequence[str],
    higher_is_better: bool,
    alpha: float,
) -> dict[str, Any]:
    """Evaluate candidate vs champion on exact paired ``task_ids`` via :mod:`actuator.eval.stats`."""
    expected = list(task_ids)
    if not expected:
        raise ValueError("paired gate evaluation requires non-empty task_ids")

    missing_champ = [tid for tid in expected if tid not in champion_scores]
    missing_cand = [tid for tid in expected if tid not in candidate_scores]
    if missing_champ or missing_cand:
        raise ValueError(
            f"missing paired task scores (missing_champion={missing_champ[:5]}, "
            f"missing_candidate={missing_cand[:5]})"
        )

    ref_vec = [float(champion_scores[tid]) for tid in expected]
    cand_vec = [float(candidate_scores[tid]) for tid in expected]
    if any(not math.isfinite(v) for v in ref_vec):
        raise ValueError("champion/reference scores must be finite")

    n = len(expected)
    champ_mean = math.fsum(ref_vec) / n
    non_finite_cand = sum(1 for v in cand_vec if not math.isfinite(v))

    if non_finite_cand > 0:
        cont = continuous_paired_test(
            ref_vec, cand_vec, higher_is_better=higher_is_better, alpha=alpha
        )
        return {
            "n": n,
            "champion_mean": champ_mean,
            "candidate_mean": None,
            "delta": None,
            "raw_delta": None,
            "p_regression": 0.0,
            "p_improvement": 1.0,
            "p_two_sided": 0.0,
            "ci_95": None,
            "test_kind": "wilcoxon",
            "significant_regression": True,
            "significant_improvement": False,
            "non_finite_candidate": non_finite_cand,
            "statistics": cont,
        }

    cand_mean = math.fsum(cand_vec) / n
    raw_delta = cand_mean - champ_mean
    delta = raw_delta if higher_is_better else -raw_delta

    if is_binary_outcomes(ref_vec, cand_vec):
        both_hit, ref_only, cand_only, both_miss = paired_counts(ref_vec, cand_vec)
        if higher_is_better:
            gains, losses = cand_only, ref_only
            ci_lo, ci_hi = paired_delta_ci(
                both_hit=both_hit,
                ref_only=ref_only,
                cand_only=cand_only,
                both_miss=both_miss,
                alpha=alpha,
            )
        else:
            gains, losses = ref_only, cand_only
            raw_lo, raw_hi = paired_delta_ci(
                both_hit=both_hit,
                ref_only=ref_only,
                cand_only=cand_only,
                both_miss=both_miss,
                alpha=alpha,
            )
            ci_lo, ci_hi = -raw_hi, -raw_lo
        p_reg, p_two = mcnemar_exact(gains=gains, losses=losses)
        p_imp, _ = mcnemar_exact(gains=losses, losses=gains)
        boot_lo, boot_hi = paired_bootstrap_ci(
            ref_vec, cand_vec, higher_is_better=higher_is_better, alpha=alpha
        )
        sig_reg = significant_regression(better=gains, worse=losses, alpha=alpha)
        sig_imp = significant_improvement(better=gains, worse=losses, alpha=alpha)
        return {
            "n": n,
            "champion_mean": champ_mean,
            "candidate_mean": cand_mean,
            "delta": delta,
            "raw_delta": raw_delta,
            "p_regression": p_reg,
            "p_improvement": p_imp,
            "p_two_sided": p_two,
            "ci_95": [ci_lo, ci_hi],
            "test_kind": "mcnemar",
            "significant_regression": sig_reg,
            "significant_improvement": sig_imp,
            "non_finite_candidate": 0,
            "statistics": {
                "n": n,
                "both_hit": both_hit,
                "ref_only": ref_only,
                "cand_only": cand_only,
                "both_miss": both_miss,
                "gains": gains,
                "losses": losses,
                "discordant": gains + losses,
                "p_regression": p_reg,
                "p_improvement": p_imp,
                "p_two_sided": p_two,
                "delta_ci": [ci_lo, ci_hi],
                "bootstrap_ci": (
                    [boot_lo, boot_hi] if boot_lo is not None and boot_hi is not None else None
                ),
                "alpha": alpha,
            },
        }

    cont = continuous_paired_test(
        ref_vec, cand_vec, higher_is_better=higher_is_better, alpha=alpha
    )
    wilc = cont["wilcoxon"]
    p_reg = float(wilc["p_regression"])
    p_imp = float(wilc["p_improvement"])
    p_two = float(wilc["p_two_sided"])
    raw_boot = cont.get("bootstrap_ci")
    ci_95 = (
        [float(raw_boot[0]), float(raw_boot[1])]
        if isinstance(raw_boot, (list, tuple))
        and len(raw_boot) == 2
        and raw_boot[0] is not None
        and raw_boot[1] is not None
        else None
    )
    return {
        "n": n,
        "champion_mean": champ_mean,
        "candidate_mean": cand_mean,
        "delta": delta,
        "raw_delta": raw_delta,
        "p_regression": p_reg,
        "p_improvement": p_imp,
        "p_two_sided": p_two,
        "ci_95": ci_95,
        "test_kind": "wilcoxon",
        "significant_regression": continuous_significant_regression(cont, alpha=alpha),
        "significant_improvement": continuous_significant_improvement(cont, alpha=alpha),
        "non_finite_candidate": 0,
        "statistics": cont,
    }


class TriAxisConfig(BaseModel):
    """Configuration for a tri-axis (Weights <-> Harness <-> Kernels) campaign."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_model: str = Field(min_length=1)
    output_dir: str = Field(min_length=1)
    max_cycles: int = Field(default=2, ge=1)
    op_families: tuple[str, ...] = ("rmsnorm", "softmax", "gemv")
    kernel_forks_per_cycle: int = Field(default=4, ge=1)
    min_kernel_speedup: float = Field(default=1.05, ge=1.0)
    harness_engine: Literal["gepa", "skillopt"] = "gepa"
    harness_rollout_budget_per_cycle: int = Field(default=40, ge=1)
    training_mode: TrainingMode = "sft_then_dpo"
    lora_targets: str = Field(default="shared-backbone", min_length=1)
    outcome_type: OutcomeType = "binary"
    higher_is_better: bool = True
    gate_mode: GateMode = "disjoint_slices"
    confirmation_slice_size: int = Field(default=10, ge=1)
    alpha: float = Field(default=ALPHA, gt=0.0, lt=1.0)
    min_headroom: float = Field(default=0.05, ge=0.0, le=1.0)
    regression_tolerance: float = Field(default=0.0, ge=0.0)
    harness_noise_floor: float = Field(default=0.0, ge=0.0)
    max_cost_usd: float | None = Field(default=None, ge=0.0)
    gpu_hourly_usd: float = Field(default=2.50, gt=0.0)
    seed: int = 42
    train_ids: tuple[str, ...] = ()
    confirmation_pool_ids: tuple[str, ...] = ()
    test_ids: tuple[str, ...] = ()
    family_map: dict[str, str] = Field(default_factory=dict)
    enable_multi_harness_eval: bool = False
    eval_harnesses: tuple[str, ...] = ()
    min_transfer_ratio: float = Field(default=0.25, ge=0.0)
    blocks: dict[str, bool] = Field(default_factory=dict)
    strict_gate: bool = True
    eval_env: str | None = None
    eval_command: tuple[str, ...] | None = None
    train_dataset: str | None = None
    dpo_dataset: str | None = None
    kernel_backend: Literal["auto", "cuda_torch", "mlx_metal", "python_array", "cpu_c11"] = "auto"
    kernel_isolation: str = "subprocess_local"
    kernel_candidate: str = "builtin:auto"
    kernel_max_seconds: float = Field(default=60.0, gt=0.0)
    kernel_negative_control: bool = False
    kernel_roofline: bool = False
    harness: str | None = None
    harness_enabled: bool = False
    harness_patch_dir: str | None = None
    enable_thinking: bool = False
    base_recipe_overrides: dict[str, Any] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_config(self) -> TriAxisConfig:
        if not self.op_families:
            raise ValueError("op_families must contain at least one kernel op family")
        if self.enable_multi_harness_eval and len(set(self.eval_harnesses)) < 2:
            raise ValueError(
                "enable_multi_harness_eval=True requires >= 2 distinct eval_harnesses"
            )
        if self.kernel_backend == "cpu_c11":
            iso = str(self.kernel_isolation or "").strip().lower()
            if iso != "docker_cpu":
                raise ValueError(
                    "TriAxisConfig with kernel_backend='cpu_c11' requires kernel_isolation='docker_cpu'; "
                    f"got {self.kernel_isolation!r} (untrusted LLM-written C is refused under subprocess_local)."
                )
        return self

    def to_blocks_config(self) -> CooptBlocksConfig:
        """Build a :class:`CooptBlocksConfig` from ``self.blocks`` boolean toggles."""
        flags = {str(k).strip().lower(): bool(v) for k, v in self.blocks.items()}
        return CooptBlocksConfig(
            guard=GuardChecklistConfig(enabled=flags.get("guard", False)),
            rrsi=RrsiConfig(enabled=flags.get("rrsi", False)),
            brightendata=BrightendataGateConfig(enabled=flags.get("brightendata", False)),
            coevo=CoevoRouterConfig(enabled=flags.get("coevo", False)),
            edg=EdgConfig(enabled=flags.get("edg", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> TriAxisConfig:
        return cls.model_validate(dict(raw))


@dataclass(frozen=True)
class KernelPreferencePair:
    """Preference pair streamed from the kernel axis into the weight axis."""

    cycle: int
    op_family: str
    task_id: str
    prompt: str
    chosen_kernel: str
    rejected_kernel: str
    error_class: str
    speedup: float | None
    verified_chosen: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycle": self.cycle,
            "op_family": self.op_family,
            "task_id": self.task_id,
            "prompt": self.prompt,
            "chosen": self.chosen_kernel,
            "rejected": self.rejected_kernel,
            "error_class": self.error_class,
            "speedup": self.speedup,
            "verified_chosen": self.verified_chosen,
        }


@dataclass(frozen=True)
class SimLegEntry:
    """Structured rejected-attempt memory record shared across subsequent cycles."""

    cycle: int
    axis: Literal["kernels", "harness", "weights"]
    reason: str
    error_class: str = ""
    delta: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycle": self.cycle,
            "axis": self.axis,
            "reason": self.reason,
            "error_class": self.error_class,
            "delta": None if self.delta is None else round(self.delta, 6),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class KernelLegOutcome:
    """Output returned by the kernel axis runner for one cycle."""

    op_family: str
    best_receipt: VerificationReceipt | None
    best_source: str | None = None
    best_speedup: float | None = None
    baseline_kernel_sha256: str | None = None
    artifact_path: str | None = None
    synthesis_report: SynthesisReport | None = None
    trajectories: tuple[ForgeTrajectoryRecord, ...] = ()
    gpu_seconds: float = 0.0
    cpu_seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    retry_tokens: int = 0
    failure_tokens: int = 0
    model_name: str = "local"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HarnessLegOutcome:
    """Output returned by the harness axis runner for one cycle."""

    candidate_patch_dir: str | None
    champion_dev_scores: Mapping[str, float]
    candidate_dev_scores: Mapping[str, float]
    rollouts_used: int = 0
    gpu_seconds: float = 0.0
    authorship_tokens: int = 0
    selection_tokens: int = 0
    retry_tokens: int = 0
    cached_input_tokens: int = 0
    failure_tokens: int = 0
    model_name: str = "local"
    summary: str = ""
    skipped: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class WeightLegOutcome:
    """Output returned by the weight axis runner for one cycle."""

    candidate_model: str
    champion_confirmation_scores: Mapping[str, float]
    candidate_confirmation_scores: Mapping[str, float]
    train_signal: float | None = None
    gpu_seconds: float = 0.0
    weight_train_tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    failure_tokens: int = 0
    model_name: str = "local"
    artifact_path: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TriAxisArmMetrics:
    """Untouched-test metrics for one frozen attribution arm."""

    arm_name: str
    model_or_adapter: str
    harness_patch_dir: str | None
    kernel_artifact: str | None
    mean_score: float
    per_task_scores: dict[str, float]
    mean_latency_s: float
    gpu_seconds_total: float
    gpu_cost_usd: float
    throughput_tasks_per_sec: float
    effective_tasks_per_gpu_dollar: float
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_name": self.arm_name,
            "model_or_adapter": self.model_or_adapter,
            "harness_patch_dir": self.harness_patch_dir,
            "kernel_artifact": self.kernel_artifact,
            "mean_score": round(self.mean_score, 6),
            "per_task_scores": {
                str(k): round(float(v), 6) for k, v in sorted(self.per_task_scores.items())
            },
            "mean_latency_s": round(self.mean_latency_s, 6),
            "gpu_seconds_total": round(self.gpu_seconds_total, 4),
            "gpu_cost_usd": round(self.gpu_cost_usd, 6),
            "throughput_tasks_per_sec": round(self.throughput_tasks_per_sec, 6),
            "effective_tasks_per_gpu_dollar": round(self.effective_tasks_per_gpu_dollar, 4),
            "extra": dict(self.extra),
        }


@dataclass(frozen=True)
class TriAxisCycleRecord:
    """Audit record capturing all three axes executed during one co-optimization cycle."""

    cycle: int
    confirmation_slice_ids: tuple[str, ...]
    effective_alpha: float
    kernel_op_family: str
    kernel_promoted: bool
    kernel_rolled_back: bool
    kernel_speedup_before: float
    kernel_speedup_after: float
    kernel_receipt_status: str
    kernel_reason: str
    kernel_pairs_streamed: int
    harness_promoted: bool
    harness_rolled_back: bool
    harness_delta: float | None
    harness_reason: str
    weight_skipped_headroom: bool
    weight_promoted: bool
    weight_rolled_back: bool
    weight_delta: float | None
    weight_reason: str
    champion_model_after: str
    champion_harness_after: str | None
    champion_kernel_after: str | None
    cycle_spend_usd: float
    cycle_tokens: int
    harness_p_value: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycle": self.cycle,
            "confirmation_slice_ids": list(self.confirmation_slice_ids),
            "effective_alpha": round(self.effective_alpha, 8),
            "kernel_op_family": self.kernel_op_family,
            "kernel_promoted": self.kernel_promoted,
            "kernel_rolled_back": self.kernel_rolled_back,
            "kernel_speedup_before": round(self.kernel_speedup_before, 4),
            "kernel_speedup_after": round(self.kernel_speedup_after, 4),
            "kernel_receipt_status": self.kernel_receipt_status,
            "kernel_reason": self.kernel_reason,
            "kernel_pairs_streamed": self.kernel_pairs_streamed,
            "harness_promoted": self.harness_promoted,
            "harness_rolled_back": self.harness_rolled_back,
            "harness_delta": None if self.harness_delta is None else round(self.harness_delta, 6),
            "harness_p_value": (
                None if self.harness_p_value is None else round(self.harness_p_value, 8)
            ),
            "harness_reason": self.harness_reason,
            "weight_skipped_headroom": self.weight_skipped_headroom,
            "weight_promoted": self.weight_promoted,
            "weight_rolled_back": self.weight_rolled_back,
            "weight_delta": None if self.weight_delta is None else round(self.weight_delta, 6),
            "weight_reason": self.weight_reason,
            "champion_model_after": self.champion_model_after,
            "champion_harness_after": self.champion_harness_after,
            "champion_kernel_after": self.champion_kernel_after,
            "cycle_spend_usd": round(self.cycle_spend_usd, 6),
            "cycle_tokens": self.cycle_tokens,
        }


@dataclass(frozen=True)
class TriAxisAttribution:
    """Untouched-test 4-arm attribution separating accuracy gain from kernel speedup."""

    base_score: float
    weights_only_score: float
    harness_only_score: float
    kernels_only_score: float
    triaxis_score: float
    weights_accuracy_delta: float
    harness_accuracy_delta: float
    kernels_accuracy_delta: float
    triaxis_accuracy_delta: float
    weights_harness_interaction: float
    verified_kernel_speedup: float
    triaxis_speedup: float
    base_tasks_per_gpu_dollar: float
    weights_only_tasks_per_gpu_dollar: float
    harness_only_tasks_per_gpu_dollar: float
    kernels_only_tasks_per_gpu_dollar: float
    triaxis_tasks_per_gpu_dollar: float
    effective_tasks_per_gpu_dollar_gain: float
    effective_tasks_per_gpu_dollar_ratio: float | None
    paired_stats_vs_base: dict[str, dict[str, Any]]
    regressed_axes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_score": round(self.base_score, 6),
            "weights_only_score": round(self.weights_only_score, 6),
            "harness_only_score": round(self.harness_only_score, 6),
            "kernels_only_score": round(self.kernels_only_score, 6),
            "triaxis_score": round(self.triaxis_score, 6),
            "weights_accuracy_delta": round(self.weights_accuracy_delta, 6),
            "harness_accuracy_delta": round(self.harness_accuracy_delta, 6),
            "kernels_accuracy_delta": round(self.kernels_accuracy_delta, 6),
            "triaxis_accuracy_delta": round(self.triaxis_accuracy_delta, 6),
            "weights_harness_interaction": round(self.weights_harness_interaction, 6),
            "verified_kernel_speedup": round(self.verified_kernel_speedup, 4),
            "triaxis_speedup": round(self.triaxis_speedup, 4),
            "base_tasks_per_gpu_dollar": round(self.base_tasks_per_gpu_dollar, 4),
            "weights_only_tasks_per_gpu_dollar": round(
                self.weights_only_tasks_per_gpu_dollar, 4
            ),
            "harness_only_tasks_per_gpu_dollar": round(
                self.harness_only_tasks_per_gpu_dollar, 4
            ),
            "kernels_only_tasks_per_gpu_dollar": round(
                self.kernels_only_tasks_per_gpu_dollar, 4
            ),
            "triaxis_tasks_per_gpu_dollar": round(self.triaxis_tasks_per_gpu_dollar, 4),
            "effective_tasks_per_gpu_dollar_gain": round(
                self.effective_tasks_per_gpu_dollar_gain, 4
            ),
            "effective_tasks_per_gpu_dollar_ratio": (
                None
                if self.effective_tasks_per_gpu_dollar_ratio is None
                else round(self.effective_tasks_per_gpu_dollar_ratio, 4)
            ),
            "paired_stats_vs_base": dict(self.paired_stats_vs_base),
            "regressed_axes": list(self.regressed_axes),
        }


@dataclass(frozen=True)
class TriAxisReport:
    """Complete structured report emitted by :func:`run_triaxis_coopt`."""

    schema: str
    output_dir: str
    base_model: str
    champion_model: str
    champion_harness: str | None
    champion_kernel: str | None
    champion_kernel_speedup: float
    cycles_completed: int
    stopped_reason: str
    cycles: tuple[TriAxisCycleRecord, ...]
    arms: dict[str, TriAxisArmMetrics]
    attribution: TriAxisAttribution | None
    multi_harness: MultiHarnessReport | None
    certified: bool
    certification_failures: tuple[str, ...]
    weights_changed: bool
    harness_changed: bool
    kernel_changed: bool
    total_kernel_pairs_streamed: int
    test_reads: int
    split_digests: dict[str, str]
    spend: dict[str, Any]
    token_accounting: dict[str, Any]
    per_axis_accounting: dict[str, dict[str, Any]]
    blocks_summary: dict[str, Any]
    sim_memory_count: int
    champion_speedup_by_family: dict[str, float] = field(default_factory=dict)
    champion_kernel_by_family: dict[str, str] = field(default_factory=dict)
    cpu_seconds_total: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "output_dir": self.output_dir,
            "base_model": self.base_model,
            "champion_model": self.champion_model,
            "champion_harness": self.champion_harness,
            "champion_kernel": self.champion_kernel,
            "champion_kernel_speedup": round(self.champion_kernel_speedup, 4),
            "cpu_seconds_total": round(self.cpu_seconds_total, 4),
            "champion_speedup_by_family": {
                str(k): round(float(v), 4)
                for k, v in sorted(self.champion_speedup_by_family.items())
            },
            "champion_kernel_by_family": {
                str(k): str(v) for k, v in sorted(self.champion_kernel_by_family.items())
            },
            "cycles_completed": self.cycles_completed,
            "stopped_reason": self.stopped_reason,
            "cycles": [c.to_dict() for c in self.cycles],
            "arms": {k: v.to_dict() for k, v in self.arms.items()},
            "attribution": self.attribution.to_dict() if self.attribution else None,
            "multi_harness": self.multi_harness.to_dict() if self.multi_harness else None,
            "certified": self.certified,
            "certification_failures": list(self.certification_failures),
            "weights_changed": self.weights_changed,
            "harness_changed": self.harness_changed,
            "kernel_changed": self.kernel_changed,
            "total_kernel_pairs_streamed": self.total_kernel_pairs_streamed,
            "test_reads": self.test_reads,
            "split_digests": dict(self.split_digests),
            "spend": dict(self.spend),
            "token_accounting": dict(self.token_accounting),
            "per_axis_accounting": {k: dict(v) for k, v in self.per_axis_accounting.items()},
            "blocks_summary": dict(self.blocks_summary),
            "sim_memory_count": self.sim_memory_count,
        }


@runtime_checkable
class TriAxisRunnerProtocol(Protocol):
    """Pluggable execution backend for the three axes and final one-shot test arms."""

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
    ) -> KernelLegOutcome: ...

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
    ) -> HarnessLegOutcome: ...

    def measure_headroom(
        self,
        *,
        cycle: int,
        current_model: str,
        current_harness: str | None,
        current_kernel: str | None,
        slice_ids: tuple[str, ...],
    ) -> float: ...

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
        training_mode: TrainingMode,
        lora_targets: str,
    ) -> WeightLegOutcome: ...

    def evaluate_test_arm(
        self,
        *,
        arm_name: str,
        model_or_adapter: str,
        harness_patch_dir: str | None,
        kernel_artifact: str | None,
        test_ids: tuple[str, ...],
    ) -> tuple[Mapping[str, float], float]: ...

    def evaluate_multi_harness(
        self,
        *,
        base_model: str,
        candidate_model: str,
        harness_names: tuple[str, ...],
        test_ids: tuple[str, ...],
    ) -> Sequence[HarnessEvalArm]: ...


def verify_kernel_promotion_eligibility(
    receipt: VerificationReceipt | None,
    *,
    current_best_speedup: float,
    min_speedup: float = 1.05,
    baseline_kernel_sha256: str | None = None,
) -> tuple[bool, float, str]:
    """Fail-closed parent-graded parity, physical roofline floor, baseline-SHA, and speedup gate.

    Never promotes an unverified kernel, an unchanged baseline reference kernel
    (matching ``baseline_kernel_sha256``), a kernel missing timed-output verification,
    a kernel violating the physical HBM roofline floor, or a kernel slower than
    ``max(min_speedup, current_best_speedup)``.
    """
    if receipt is None:
        return False, current_best_speedup, "rejected: no verification receipt produced"
    if not receipt.compiled:
        return (
            False,
            current_best_speedup,
            f"rejected: kernel failed compilation ({receipt.error_class or 'compile_error'})",
        )
    if not receipt.correct or receipt.status != "PASS":
        return (
            False,
            current_best_speedup,
            f"rejected: parent-graded parity failed (status={receipt.status!r}, "
            f"error_class={receipt.error_class or 'parity_failed'})",
        )
    if receipt.replaced_count <= 0:
        return (
            False,
            current_best_speedup,
            f"rejected: kernel replaced_count={receipt.replaced_count} <= 0",
        )
    if not receipt.known_knobs_only:
        return False, current_best_speedup, "rejected: unknown or disallowed tuning knobs"

    eff_baseline_sha = str(
        baseline_kernel_sha256
        or (receipt.raw_metadata.get("baseline_kernel_sha256") if isinstance(receipt.raw_metadata, Mapping) else "")
        or ""
    ).strip()
    cand_sha = str(receipt.kernel_sha256 or "").strip()
    if eff_baseline_sha and cand_sha and cand_sha == eff_baseline_sha:
        return (
            False,
            current_best_speedup,
            f"rejected: candidate kernel_sha256 ({cand_sha[:12]}...) matches baseline reference "
            "kernel SHA-256 (unchanged reference code cannot be promoted)",
        )

    try:
        latency_us = receipt.require_latency_us()
    except CorrectnessGateError as exc:
        return False, current_best_speedup, f"rejected: {exc}"

    timing = receipt.timing
    if timing is None or not timing.valid:
        reason = timing.reason if timing else "missing_timing"
        return False, current_best_speedup, f"rejected: invalid timing ({reason})"
    if not timing.timed_output_verified:
        return False, current_best_speedup, "rejected: timed output parity was not verified"
    if timing.physical_floor is not None and not timing.physical_floor.valid:
        return (
            False,
            current_best_speedup,
            f"rejected: below physical roofline floor ({timing.physical_floor.reason})",
        )

    speedup = timing.speedup
    if speedup is None or not math.isfinite(float(speedup)) or float(speedup) <= 0.0:
        return False, current_best_speedup, "rejected: missing or non-positive verified speedup"

    speedup_f = float(speedup)
    if speedup_f < float(min_speedup) - _EPS:
        return (
            False,
            current_best_speedup,
            f"rejected: verified speedup {speedup_f:.3f}x < min_kernel_speedup {min_speedup:.3f}x",
        )
    if speedup_f <= float(current_best_speedup) + _EPS:
        return (
            False,
            current_best_speedup,
            f"rejected: verified speedup {speedup_f:.3f}x did not beat champion "
            f"{current_best_speedup:.3f}x",
        )

    return (
        True,
        speedup_f,
        f"promoted verified kernel: {current_best_speedup:.3f}x -> {speedup_f:.3f}x "
        f"(latency={latency_us:.2f}us, isolation={receipt.isolation_mode})",
    )


def extract_kernel_preference_pairs(
    *,
    cycle: int,
    outcome: KernelLegOutcome,
    fallback_passing_kernel: str | None = None,
    fallback_passing_by_family: Mapping[str, str] | None = None,
    fallback_op_family: str | None = None,
) -> list[KernelPreferencePair]:
    """Stream passing wins paired against compile/parity failures within the same op family.

    Never pairs a failing kernel of one op family against a champion kernel of a different
    op family.
    """
    trajectories: list[ForgeTrajectoryRecord] = []
    if outcome.synthesis_report is not None:
        trajectories.extend(outcome.synthesis_report.trajectories)
    trajectories.extend(outcome.trajectories)

    passing_by_family: dict[str, tuple[str, bool]] = {}
    if fallback_passing_by_family:
        for fam, src in fallback_passing_by_family.items():
            fam_key = str(fam).strip()
            if fam_key and isinstance(src, str) and src.strip():
                passing_by_family[fam_key] = (src, True)
    if fallback_passing_kernel and fallback_passing_kernel.strip():
        fb_fam = (fallback_op_family or outcome.op_family or "").strip()
        if fb_fam and fb_fam not in passing_by_family:
            passing_by_family[fb_fam] = (fallback_passing_kernel, True)

    outcome_fam = (outcome.op_family or "").strip()
    if (
        outcome.best_receipt is not None
        and outcome.best_receipt.correct
        and outcome.best_source
        and outcome.best_source.strip()
        and (not outcome.best_receipt.op_family or outcome.best_receipt.op_family == outcome_fam)
    ):
        if outcome_fam:
            passing_by_family[outcome_fam] = (outcome.best_source, True)
    elif (
        outcome.synthesis_report is not None
        and outcome.synthesis_report.best_receipt is not None
        and outcome.synthesis_report.best_receipt.correct
        and outcome.synthesis_report.best_source
        and outcome.synthesis_report.best_source.strip()
        and (
            not outcome.synthesis_report.best_receipt.op_family
            or outcome.synthesis_report.best_receipt.op_family == outcome_fam
        )
    ):
        if outcome_fam:
            passing_by_family[outcome_fam] = (outcome.synthesis_report.best_source, True)

    for rec in trajectories:
        rec_fam = (rec.op_family or outcome_fam).strip()
        if rec_fam and rec.verified and rec.passing_kernel and rec.passing_kernel.strip():
            passing_by_family[rec_fam] = (rec.passing_kernel, True)

    pairs: list[KernelPreferencePair] = []
    seen_keys: set[tuple[str, str, str, str]] = set()

    for rec in trajectories:
        rec_fam = (rec.op_family or outcome_fam).strip()
        rejected = rec.failing_kernel
        if not rejected or not rejected.strip():
            continue

        chosen: str | None = None
        chosen_verified = False
        if rec.passing_kernel and rec.passing_kernel.strip():
            chosen = rec.passing_kernel
            chosen_verified = bool(rec.verified)
        else:
            same_family_entry = passing_by_family.get(rec_fam)
            if same_family_entry is not None:
                chosen, chosen_verified = same_family_entry

        if not chosen or chosen.strip() == rejected.strip():
            continue
        key = (rec_fam, rec.task_id, chosen.strip(), rejected.strip())
        if key in seen_keys:
            continue
        seen_keys.add(key)
        pairs.append(
            KernelPreferencePair(
                cycle=cycle,
                op_family=rec_fam,
                task_id=rec.task_id,
                prompt=rec.prompt,
                chosen_kernel=chosen,
                rejected_kernel=rejected,
                error_class=rec.error_class or "kernel_failure",
                speedup=rec.speedup if rec.verified else outcome.best_speedup,
                verified_chosen=chosen_verified,
            )
        )
    return pairs


def _build_arm_metrics(
    *,
    arm_name: str,
    model_or_adapter: str,
    harness_patch_dir: str | None,
    kernel_artifact: str | None,
    per_task_scores: Mapping[str, float],
    mean_latency_s: float,
    test_ids: Sequence[str],
    gpu_hourly_usd: float,
    extra: Mapping[str, Any] | None = None,
) -> TriAxisArmMetrics:
    if not math.isfinite(mean_latency_s) or mean_latency_s <= 0.0:
        raise ValueError(
            f"Arm {arm_name!r} mean_latency_s must be finite and positive, got {mean_latency_s!r}"
        )
    expected = list(test_ids)
    missing = [tid for tid in expected if tid not in per_task_scores]
    if missing:
        raise ValueError(f"Arm {arm_name!r} missing test task scores: {missing[:5]}")

    scores = {tid: float(per_task_scores[tid]) for tid in expected}
    n = len(expected)
    mean_score = math.fsum(scores.values()) / n
    gpu_seconds_total = mean_latency_s * n
    gpu_cost_usd = (gpu_seconds_total / 3600.0) * gpu_hourly_usd
    throughput = 1.0 / mean_latency_s
    # Effective tasks solved per GPU-dollar: (mean_score * n) / gpu_cost_usd
    # = (mean_score * 3600) / (mean_latency_s * gpu_hourly_usd).
    solved_tasks = max(0.0, mean_score) * n
    effective_tpgd = solved_tasks / gpu_cost_usd if gpu_cost_usd > 0.0 else 0.0

    return TriAxisArmMetrics(
        arm_name=arm_name,
        model_or_adapter=model_or_adapter,
        harness_patch_dir=harness_patch_dir,
        kernel_artifact=kernel_artifact,
        mean_score=mean_score,
        per_task_scores=scores,
        mean_latency_s=mean_latency_s,
        gpu_seconds_total=gpu_seconds_total,
        gpu_cost_usd=gpu_cost_usd,
        throughput_tasks_per_sec=throughput,
        effective_tasks_per_gpu_dollar=effective_tpgd,
        extra=dict(extra or {}),
    )


def compute_triaxis_attribution(
    *,
    arms: Mapping[str, TriAxisArmMetrics],
    test_ids: Sequence[str],
    higher_is_better: bool = True,
    alpha: float = ALPHA,
    regression_tolerance: float = 0.0,
    promoted_kernel_receipts: Sequence[VerificationReceipt] | None = None,
) -> TriAxisAttribution:
    """Compute untouched-test 4-arm attribution separating accuracy from verified kernel speedup."""
    required = (ARM_BASE, ARM_WEIGHTS_ONLY, ARM_HARNESS_ONLY, ARM_KERNELS_ONLY, ARM_TRIAXIS)
    missing = [name for name in required if name not in arms]
    if missing:
        raise ValueError(f"compute_triaxis_attribution missing required arm(s): {missing}")

    base = arms[ARM_BASE]
    weights = arms[ARM_WEIGHTS_ONLY]
    harness = arms[ARM_HARNESS_ONLY]
    kernels = arms[ARM_KERNELS_ONLY]
    triaxis = arms[ARM_TRIAXIS]

    paired_stats: dict[str, dict[str, Any]] = {}
    regressed: list[str] = []

    for arm_name, arm in (
        (ARM_WEIGHTS_ONLY, weights),
        (ARM_HARNESS_ONLY, harness),
        (ARM_KERNELS_ONLY, kernels),
        (ARM_TRIAXIS, triaxis),
    ):
        stat = _paired_gate_eval(
            champion_scores=base.per_task_scores,
            candidate_scores=arm.per_task_scores,
            task_ids=test_ids,
            higher_is_better=higher_is_better,
            alpha=alpha,
        )
        paired_stats[arm_name] = stat
        delta_val = stat["delta"]
        if (
            stat["significant_regression"]
            or stat["non_finite_candidate"] > 0
            or delta_val is None
            or delta_val < -regression_tolerance - _EPS
        ):
            regressed.append(arm_name)

    sign = 1.0 if higher_is_better else -1.0
    w_delta = sign * (weights.mean_score - base.mean_score)
    h_delta = sign * (harness.mean_score - base.mean_score)
    k_delta = sign * (kernels.mean_score - base.mean_score)
    t_delta = sign * (triaxis.mean_score - base.mean_score)
    interaction = t_delta - w_delta - h_delta

    if promoted_kernel_receipts is not None:
        valid_receipt_speedups = [
            float(r.timing.speedup)
            for r in promoted_kernel_receipts
            if r.compiled
            and r.correct
            and r.status == "PASS"
            and r.timing is not None
            and r.timing.valid
            and r.timing.timed_output_verified
            and (r.timing.physical_floor is None or r.timing.physical_floor.valid)
            and r.timing.speedup is not None
            and math.isfinite(float(r.timing.speedup))
            and float(r.timing.speedup) > 0.0
        ]
        verified_kernel_speedup = max(valid_receipt_speedups) if valid_receipt_speedups else 1.0
    else:
        verified_kernel_speedup = base.mean_latency_s / kernels.mean_latency_s
    triaxis_speedup = base.mean_latency_s / triaxis.mean_latency_s

    tpgd_gain = triaxis.effective_tasks_per_gpu_dollar - base.effective_tasks_per_gpu_dollar
    tpgd_ratio = (
        triaxis.effective_tasks_per_gpu_dollar / base.effective_tasks_per_gpu_dollar
        if base.effective_tasks_per_gpu_dollar > _EPS
        else None
    )

    return TriAxisAttribution(
        base_score=base.mean_score,
        weights_only_score=weights.mean_score,
        harness_only_score=harness.mean_score,
        kernels_only_score=kernels.mean_score,
        triaxis_score=triaxis.mean_score,
        weights_accuracy_delta=w_delta,
        harness_accuracy_delta=h_delta,
        kernels_accuracy_delta=k_delta,
        triaxis_accuracy_delta=t_delta,
        weights_harness_interaction=interaction,
        verified_kernel_speedup=verified_kernel_speedup,
        triaxis_speedup=triaxis_speedup,
        base_tasks_per_gpu_dollar=base.effective_tasks_per_gpu_dollar,
        weights_only_tasks_per_gpu_dollar=weights.effective_tasks_per_gpu_dollar,
        harness_only_tasks_per_gpu_dollar=harness.effective_tasks_per_gpu_dollar,
        kernels_only_tasks_per_gpu_dollar=kernels.effective_tasks_per_gpu_dollar,
        triaxis_tasks_per_gpu_dollar=triaxis.effective_tasks_per_gpu_dollar,
        effective_tasks_per_gpu_dollar_gain=tpgd_gain,
        effective_tasks_per_gpu_dollar_ratio=tpgd_ratio,
        paired_stats_vs_base=paired_stats,
        regressed_axes=tuple(regressed),
    )


def run_triaxis_coopt(
    config: TriAxisConfig,
    *,
    runner: TriAxisRunnerProtocol,
    spend_ledger: SpendLedger | None = None,
) -> TriAxisReport:
    """Execute a full tri-axis co-optimization campaign with unified accounting and attribution.

    Enforces:
    - Pairwise disjoint ``train``, ``confirmation_pool``, and untouched ``test`` splits.
    - Disjoint confirmation slices per cycle (or FWER alpha control) with hard rollback.
    - Strict parent-graded kernel verification + physical roofline floor before promotion.
    - Streaming of kernel wins and compile/parity failures into the weight leg.
    - Unified :class:`SpendLedger` and :class:`CompleteTaskTokenAccount` across ALL legs
      (both accepted and rejected).
    - One-shot final test evaluation (``test_reads == 1``) across ``base``, ``weights_only``,
      ``harness_only``, ``kernels_only``, and ``triaxis`` arms.
    - Optional cross-harness generalization gate (:func:`evaluate_multi_harness_generalization`).
    """
    if not config.train_ids:
        raise ActuatorRefusal(
            "Tri-axis co-optimization requires non-empty train_ids.",
            code="split_hygiene_violation",
        )
    if not config.confirmation_pool_ids:
        raise ActuatorRefusal(
            "Tri-axis co-optimization requires non-empty confirmation_pool_ids.",
            code="split_hygiene_violation",
        )
    if not config.test_ids:
        raise ActuatorRefusal(
            "Tri-axis co-optimization requires non-empty untouched test_ids.",
            code="split_hygiene_violation",
        )

    # Preflight runner readiness (harness axis + multi-harness evaluators) BEFORE creating
    # directories, spending compute on cycles, or touching the one-shot sealed test split.
    preflight_fn = getattr(runner, "preflight", None)
    if callable(preflight_fn):
        preflight_fn(config)

    out_dir = Path(config.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    split_tracker = SealedSplitTracker(
        train_ids=config.train_ids,
        confirmation_pool_ids=config.confirmation_pool_ids,
        test_ids=config.test_ids,
        family_map=config.family_map,
        gate_mode=config.gate_mode,
        confirmation_slice_size=config.confirmation_slice_size,
        max_generations=config.max_cycles,
        alpha=config.alpha,
    )

    ledger = spend_ledger or SpendLedger(
        max_cost_usd=config.max_cost_usd,
        gpu_hourly_usd=config.gpu_hourly_usd,
        ledger_path=out_dir / "spend_ledger.json",
    )
    token_account = CompleteTaskTokenAccount()
    blocks_config = config.to_blocks_config()

    per_axis_accounting: dict[str, dict[str, Any]] = {
        "kernels": {
            "legs_run": 0,
            "promoted": 0,
            "rolled_back": 0,
            "gpu_seconds": 0.0,
            "cpu_seconds": 0.0,
            "usd": 0.0,
            "tokens": 0,
        },
        "harness": {
            "legs_run": 0,
            "promoted": 0,
            "rolled_back": 0,
            "gpu_seconds": 0.0,
            "usd": 0.0,
            "tokens": 0,
        },
        "weights": {
            "legs_run": 0,
            "promoted": 0,
            "rolled_back": 0,
            "skipped_headroom": 0,
            "gpu_seconds": 0.0,
            "usd": 0.0,
            "tokens": 0,
        },
        "final_test": {
            "arms_run": 0,
            "gpu_seconds": 0.0,
            "usd": 0.0,
        },
    }

    champion_model = config.base_model
    champion_harness: str | None = config.harness_patch_dir
    champion_kernel: str | None = None
    champion_kernel_speedup: float = 1.0
    champion_speedup_by_family: dict[str, float] = {}
    champion_kernel_by_family: dict[str, str] = {}
    champion_kernel_source_by_family: dict[str, str] = {}
    champion_kernel_receipt_by_family: dict[str, VerificationReceipt] = {}

    weights_changed = False
    harness_changed = False
    kernel_changed = False
    total_cpu_seconds = 0.0

    sim_memory: list[SimLegEntry] = []
    cumulative_kernel_pairs: list[KernelPreferencePair] = []
    cycles_records: list[TriAxisCycleRecord] = []
    stopped_reason = "completed_max_cycles"

    def _record_leg_spend(
        axis: Literal["kernels", "harness", "weights"],
        *,
        model_name: str,
        input_tokens: int,
        output_tokens: int,
        gpu_seconds: float,
        token_total_for_axis: int,
    ) -> float:
        cost = ledger.reserve_and_record(
            model_name or "local",
            max(0, int(input_tokens)),
            max(0, int(output_tokens)),
            gpu_seconds=max(0.0, float(gpu_seconds)),
            is_local=(not model_name or model_name == "local"),
            gpu_hourly_usd=config.gpu_hourly_usd,
        )
        per_axis_accounting[axis]["gpu_seconds"] = round(
            per_axis_accounting[axis]["gpu_seconds"] + max(0.0, float(gpu_seconds)), 4
        )
        per_axis_accounting[axis]["usd"] = round(
            per_axis_accounting[axis]["usd"] + cost, 6
        )
        per_axis_accounting[axis]["tokens"] += max(0, int(token_total_for_axis))
        return cost

    with use_spend_ledger(ledger):
        for cycle in range(1, config.max_cycles + 1):
            alloc: ConfirmationSliceAllocation = split_tracker.allocate_confirmation_slice(cycle)
            if alloc.exhausted:
                stopped_reason = "pool_exhausted"
                break

            slice_ids = alloc.task_ids
            eff_alpha = alloc.effective_alpha
            op_family = config.op_families[(cycle - 1) % len(config.op_families)]
            cycle_spend_before = ledger.total_usd
            cycle_tokens_before = token_account.total_tokens

            # ------------------------------------------------------------------
            # Axis 3: Kernel Leg (verified kernel optimization + pair streaming)
            # ------------------------------------------------------------------
            family_speedup_before = champion_speedup_by_family.get(op_family, 1.0)
            family_kernel_before = champion_kernel_by_family.get(op_family)
            kernel_promoted = False
            kernel_rolled_back = False
            kernel_receipt_status = "NONE"
            kernel_reason = ""
            fresh_pairs: list[KernelPreferencePair] = []

            try:
                k_out = runner.run_kernel_leg(
                    cycle=cycle,
                    op_family=op_family,
                    current_model=champion_model,
                    current_harness=champion_harness,
                    current_kernel=family_kernel_before,
                    num_forks=config.kernel_forks_per_cycle,
                    sim_memory=tuple(sim_memory),
                )
            except SpendLimitExceededError:
                stopped_reason = "spend_limit_exceeded"
                break

            per_axis_accounting["kernels"]["legs_run"] += 1
            k_tokens = (
                max(0, int(k_out.input_tokens))
                + max(0, int(k_out.output_tokens))
                + max(0, int(k_out.retry_tokens))
                + max(0, int(k_out.failure_tokens))
            )
            token_account.record(
                authorship=max(0, int(k_out.output_tokens)),
                selection=max(0, int(k_out.input_tokens)),
                retries=max(0, int(k_out.retry_tokens)),
                failures=max(0, int(k_out.failure_tokens)),
            )
            try:
                k_cpu_secs = max(0.0, float(getattr(k_out, "cpu_seconds", 0.0)))
                total_cpu_seconds += k_cpu_secs
                per_axis_accounting["kernels"]["cpu_seconds"] = round(
                    per_axis_accounting["kernels"].get("cpu_seconds", 0.0) + k_cpu_secs, 4
                )
                is_cpu_c11_leg = (
                    config.kernel_backend == "cpu_c11"
                    or str((k_out.extra or {}).get("backend") or "").strip().lower() == "cpu_c11"
                    or (
                        k_out.best_receipt is not None
                        and str(k_out.best_receipt.backend or "").strip().lower() == "cpu_c11"
                    )
                )
                k_gpu_secs = 0.0 if is_cpu_c11_leg else max(0.0, float(k_out.gpu_seconds))
                _record_leg_spend(
                    "kernels",
                    model_name=k_out.model_name,
                    input_tokens=k_out.input_tokens,
                    output_tokens=k_out.output_tokens,
                    gpu_seconds=k_gpu_secs,
                    token_total_for_axis=k_tokens,
                )
            except SpendLimitExceededError:
                stopped_reason = "spend_limit_exceeded"
                break

            best_receipt = k_out.best_receipt
            if best_receipt is None and k_out.synthesis_report is not None:
                best_receipt = k_out.synthesis_report.best_receipt
            kernel_receipt_status = best_receipt.status if best_receipt is not None else "NONE"

            best_src_candidate = (
                k_out.best_source
                or (
                    k_out.synthesis_report.best_source
                    if k_out.synthesis_report is not None
                    else None
                )
            )
            if is_cpu_c11_leg and best_src_candidate:
                safe_fam_cycle = "".join(
                    ch if (ch.isalnum() or ch in ("_", "-")) else "_"
                    for ch in op_family.strip()
                ) or "tokenizer"
                cycle_c_path = (
                    out_dir / "triaxis_artifacts" / "tokenizers" / f"{safe_fam_cycle}_cycle{cycle}.c"
                )
                if not cycle_c_path.is_file():
                    _atomic_write_text(cycle_c_path, best_src_candidate)

            k_ok, new_speedup, kernel_reason = verify_kernel_promotion_eligibility(
                best_receipt,
                current_best_speedup=family_speedup_before,
                min_speedup=config.min_kernel_speedup,
                baseline_kernel_sha256=k_out.baseline_kernel_sha256,
            )

            if k_ok:
                kernel_promoted = True
                kernel_changed = True
                champion_speedup_by_family[op_family] = new_speedup
                if best_receipt is not None:
                    champion_kernel_receipt_by_family[op_family] = best_receipt
                best_src = best_src_candidate
                if best_src:
                    champion_kernel_source_by_family[op_family] = best_src
                    if is_cpu_c11_leg:
                        # Promote winning untrusted C candidate to <family>_champion.c ONLY AFTER
                        # verify_kernel_promotion_eligibility passes (NEVER host serving-kit).
                        safe_fam = "".join(
                            ch if (ch.isalnum() or ch in ("_", "-")) else "_"
                            for ch in op_family.strip()
                        ) or "tokenizer"
                        champion_c_path = (
                            out_dir / "triaxis_artifacts" / "tokenizers" / f"{safe_fam}_champion.c"
                        )
                        _atomic_write_text(champion_c_path, best_src)
                        promoted_kernel_ref = str(champion_c_path)
                    else:
                        promoted_kernel_ref = (
                            k_out.artifact_path
                            or (best_receipt.kernel_sha256 if best_receipt and best_receipt.kernel_sha256 else None)
                            or f"kernel-cycle-{cycle}-{op_family}"
                        )
                else:
                    promoted_kernel_ref = (
                        k_out.artifact_path
                        or (best_receipt.kernel_sha256 if best_receipt and best_receipt.kernel_sha256 else None)
                        or f"kernel-cycle-{cycle}-{op_family}"
                    )
                champion_kernel_by_family[op_family] = promoted_kernel_ref
                champion_kernel = promoted_kernel_ref
                champion_kernel_speedup = max(champion_speedup_by_family.values(), default=1.0)
                per_axis_accounting["kernels"]["promoted"] += 1
            else:
                kernel_rolled_back = True
                per_axis_accounting["kernels"]["rolled_back"] += 1
                sim_memory.append(
                    SimLegEntry(
                        cycle=cycle,
                        axis="kernels",
                        reason=kernel_reason,
                        error_class=(best_receipt.error_class if best_receipt else "no_receipt"),
                        metadata={"op_family": op_family},
                    )
                )

            fresh_pairs = extract_kernel_preference_pairs(
                cycle=cycle,
                outcome=k_out,
                fallback_passing_by_family=champion_kernel_source_by_family,
            )
            if fresh_pairs:
                cumulative_kernel_pairs.extend(fresh_pairs)
                pair_dicts = [p.to_dict() for p in fresh_pairs]
                _append_jsonl(
                    out_dir / f"cycle_{cycle}" / "kernel_preference_pairs.jsonl",
                    pair_dicts,
                )
                _append_jsonl(out_dir / "kernel_preference_pairs.jsonl", pair_dicts)

            # ------------------------------------------------------------------
            # Axis 2: Harness Leg (regularized refinement + SIM + dev rollback)
            # ------------------------------------------------------------------
            harness_promoted = False
            harness_rolled_back = False
            harness_delta: float | None = None
            harness_p_value: float | None = None
            harness_reason = ""
            rollout_budget = BudgetLedger(
                max_rollout_calls=config.harness_rollout_budget_per_cycle
            )

            try:
                h_out = runner.run_harness_leg(
                    cycle=cycle,
                    current_model=champion_model,
                    current_harness=champion_harness,
                    current_kernel=champion_kernel,
                    train_ids=split_tracker.train_ids,
                    dev_ids=slice_ids,
                    rollout_budget=rollout_budget,
                    blocks_config=blocks_config,
                    kernel_failures=tuple(fresh_pairs),
                    sim_memory=tuple(sim_memory),
                )
            except (BudgetExhaustedError, SpendLimitExceededError) as exc:
                if isinstance(exc, SpendLimitExceededError):
                    stopped_reason = "spend_limit_exceeded"
                    break
                h_out = None
                harness_rolled_back = True
                harness_reason = f"rolled back: harness rollout budget exhausted ({exc})"
                sim_memory.append(
                    SimLegEntry(cycle=cycle, axis="harness", reason=harness_reason)
                )

            if h_out is not None and h_out.skipped:
                harness_reason = h_out.summary or "skipped: harness optimization disabled"
            elif h_out is not None:
                per_axis_accounting["harness"]["legs_run"] += 1
                h_tokens = (
                    max(0, int(h_out.authorship_tokens))
                    + max(0, int(h_out.selection_tokens))
                    + max(0, int(h_out.retry_tokens))
                    + max(0, int(h_out.cached_input_tokens))
                    + max(0, int(h_out.failure_tokens))
                )
                token_account.record(
                    authorship=max(0, int(h_out.authorship_tokens)),
                    selection=max(0, int(h_out.selection_tokens)),
                    retries=max(0, int(h_out.retry_tokens)),
                    cached_input=max(0, int(h_out.cached_input_tokens)),
                    failures=max(0, int(h_out.failure_tokens)),
                )
                try:
                    _record_leg_spend(
                        "harness",
                        model_name=h_out.model_name,
                        input_tokens=h_out.selection_tokens + h_out.cached_input_tokens,
                        output_tokens=h_out.authorship_tokens + h_out.retry_tokens,
                        gpu_seconds=h_out.gpu_seconds,
                        token_total_for_axis=h_tokens,
                    )
                except SpendLimitExceededError:
                    stopped_reason = "spend_limit_exceeded"
                    break

                has_per_task_scores = bool(
                    h_out.champion_dev_scores
                    and h_out.candidate_dev_scores
                    and all(
                        tid in h_out.champion_dev_scores and tid in h_out.candidate_dev_scores
                        for tid in slice_ids
                    )
                )
                if not has_per_task_scores:
                    harness_p_value = None
                    harness_rolled_back = True
                    per_axis_accounting["harness"]["rolled_back"] += 1
                    harness_reason = (
                        "rolled back harness to champion: missing_per_task_scores "
                        "(refusing to synthesize a paired p-value from aggregate dev scores)"
                    )
                    sim_memory.append(
                        SimLegEntry(
                            cycle=cycle,
                            axis="harness",
                            reason=harness_reason,
                            delta=None,
                            metadata={
                                "candidate_patch_dir": h_out.candidate_patch_dir,
                                "reason_code": "missing_per_task_scores",
                            },
                        )
                    )
                else:
                    h_gate = _paired_gate_eval(
                        champion_scores=h_out.champion_dev_scores,
                        candidate_scores=h_out.candidate_dev_scores,
                        task_ids=slice_ids,
                        higher_is_better=config.higher_is_better,
                        alpha=eff_alpha,
                    )
                    harness_delta = h_gate["delta"]
                    harness_p_value = float(h_gate["p_improvement"])
                    h_sig_imp = bool(
                        h_gate["significant_improvement"]
                        and harness_p_value < eff_alpha
                    )
                    if (
                        h_out.extra.get("promoted") is False
                        or h_gate["non_finite_candidate"] > 0
                        or h_gate["significant_regression"]
                        or harness_delta is None
                        or harness_delta <= config.harness_noise_floor + _EPS
                        or not h_sig_imp
                    ):
                        harness_rolled_back = True
                        per_axis_accounting["harness"]["rolled_back"] += 1
                        harness_reason = (
                            f"rolled back harness to champion: delta={harness_delta} "
                            f"(p_imp={h_gate['p_improvement']:.4g}, p_reg={h_gate['p_regression']:.4g}, "
                            f"alpha={eff_alpha:.4g}, noise_floor={config.harness_noise_floor:.4f})"
                        )
                        sim_memory.append(
                            SimLegEntry(
                                cycle=cycle,
                                axis="harness",
                                reason=harness_reason,
                                delta=harness_delta,
                                metadata={"candidate_patch_dir": h_out.candidate_patch_dir},
                            )
                        )
                    else:
                        harness_promoted = True
                        harness_changed = True
                        champion_harness = h_out.candidate_patch_dir or f"harness-cycle-{cycle}"
                        per_axis_accounting["harness"]["promoted"] += 1
                        harness_reason = (
                            f"promoted harness patch: delta={harness_delta:+.4f} "
                            f"(p_imp={h_gate['p_improvement']:.4g}, p_reg={h_gate['p_regression']:.4g})"
                        )

            # ------------------------------------------------------------------
            # Axis 1: Weight Leg (headroom pre-check + Forge update + rollback)
            # ------------------------------------------------------------------
            weight_skipped_headroom = False
            weight_promoted = False
            weight_rolled_back = False
            weight_delta: float | None = None
            weight_reason = ""

            measured_score = float(
                runner.measure_headroom(
                    cycle=cycle,
                    current_model=champion_model,
                    current_harness=champion_harness,
                    current_kernel=champion_kernel,
                    slice_ids=slice_ids,
                )
            )
            headroom = (
                max(0.0, 1.0 - measured_score)
                if config.higher_is_better
                else max(0.0, measured_score)
            )

            if headroom < config.min_headroom - _EPS:
                weight_skipped_headroom = True
                per_axis_accounting["weights"]["skipped_headroom"] += 1
                weight_reason = (
                    f"skipped weight leg: measured headroom {headroom:.4f} < "
                    f"min_headroom {config.min_headroom:.4f} (champion_score={measured_score:.4f})"
                )
            else:
                try:
                    w_out = runner.run_weight_leg(
                        cycle=cycle,
                        current_model=champion_model,
                        current_harness=champion_harness,
                        current_kernel=champion_kernel,
                        current_kernel_speedup=champion_kernel_speedup,
                        train_ids=split_tracker.train_ids,
                        confirmation_ids=slice_ids,
                        kernel_preference_pairs=tuple(cumulative_kernel_pairs),
                        sim_memory=tuple(sim_memory),
                        training_mode=config.training_mode,
                        lora_targets=config.lora_targets,
                    )
                except SpendLimitExceededError:
                    stopped_reason = "spend_limit_exceeded"
                    break

                per_axis_accounting["weights"]["legs_run"] += 1
                w_tokens = (
                    max(0, int(w_out.weight_train_tokens))
                    + max(0, int(w_out.input_tokens))
                    + max(0, int(w_out.output_tokens))
                    + max(0, int(w_out.failure_tokens))
                )
                token_account.record(
                    weight_train=max(0, int(w_out.weight_train_tokens)),
                    selection=max(0, int(w_out.input_tokens)),
                    authorship=max(0, int(w_out.output_tokens)),
                    failures=max(0, int(w_out.failure_tokens)),
                )
                try:
                    _record_leg_spend(
                        "weights",
                        model_name=w_out.model_name,
                        input_tokens=w_out.input_tokens,
                        output_tokens=w_out.output_tokens,
                        gpu_seconds=w_out.gpu_seconds,
                        token_total_for_axis=w_tokens,
                    )
                except SpendLimitExceededError:
                    stopped_reason = "spend_limit_exceeded"
                    break

                w_gate = _paired_gate_eval(
                    champion_scores=w_out.champion_confirmation_scores,
                    candidate_scores=w_out.candidate_confirmation_scores,
                    task_ids=slice_ids,
                    higher_is_better=config.higher_is_better,
                    alpha=eff_alpha,
                )
                weight_delta = w_gate["delta"]
                w_sig_imp = bool(
                    w_gate["significant_improvement"]
                    and float(w_gate["p_improvement"]) < eff_alpha
                )
                if (
                    w_gate["non_finite_candidate"] > 0
                    or w_gate["significant_regression"]
                    or weight_delta is None
                    or weight_delta <= 0.0 + _EPS
                    or not w_sig_imp
                ):
                    weight_rolled_back = True
                    per_axis_accounting["weights"]["rolled_back"] += 1
                    weight_reason = (
                        f"rolled back weights to champion {champion_model!r}: "
                        f"delta={weight_delta} (p_imp={w_gate['p_improvement']:.4g}, "
                        f"p_reg={w_gate['p_regression']:.4g}, alpha={eff_alpha:.4g})"
                    )
                    sim_memory.append(
                        SimLegEntry(
                            cycle=cycle,
                            axis="weights",
                            reason=weight_reason,
                            delta=weight_delta,
                            metadata={"candidate_model": w_out.candidate_model},
                        )
                    )
                else:
                    weight_promoted = True
                    weights_changed = True
                    champion_model = w_out.candidate_model
                    per_axis_accounting["weights"]["promoted"] += 1
                    weight_reason = (
                        f"promoted weights -> {champion_model!r}: delta={weight_delta:+.4f} "
                        f"(p_imp={w_gate['p_improvement']:.4g}, p_reg={w_gate['p_regression']:.4g})"
                    )

            cycles_records.append(
                TriAxisCycleRecord(
                    cycle=cycle,
                    confirmation_slice_ids=slice_ids,
                    effective_alpha=eff_alpha,
                    kernel_op_family=op_family,
                    kernel_promoted=kernel_promoted,
                    kernel_rolled_back=kernel_rolled_back,
                    kernel_speedup_before=family_speedup_before,
                    kernel_speedup_after=champion_speedup_by_family.get(op_family, 1.0),
                    kernel_receipt_status=kernel_receipt_status,
                    kernel_reason=kernel_reason,
                    kernel_pairs_streamed=len(fresh_pairs),
                    harness_promoted=harness_promoted,
                    harness_rolled_back=harness_rolled_back,
                    harness_delta=harness_delta,
                    harness_p_value=harness_p_value,
                    harness_reason=harness_reason,
                    weight_skipped_headroom=weight_skipped_headroom,
                    weight_promoted=weight_promoted,
                    weight_rolled_back=weight_rolled_back,
                    weight_delta=weight_delta,
                    weight_reason=weight_reason,
                    champion_model_after=champion_model,
                    champion_harness_after=champion_harness,
                    champion_kernel_after=champion_kernel,
                    cycle_spend_usd=max(0.0, ledger.total_usd - cycle_spend_before),
                    cycle_tokens=max(0, token_account.total_tokens - cycle_tokens_before),
                )
            )

        # ----------------------------------------------------------------------
        # Untouched Final Test Evaluation (strictly test_reads == 1 & budget-gated!)
        # ----------------------------------------------------------------------
        arms: dict[str, TriAxisArmMetrics] = {}
        attribution: TriAxisAttribution | None = None
        multi_harness_report: MultiHarnessReport | None = None
        final_test_spend_exceeded = False

        if (
            stopped_reason == "spend_limit_exceeded"
            or ledger.stopped_budget
            or (ledger.max_cost_usd is not None and ledger.total_usd >= ledger.max_cost_usd - _EPS)
        ):
            stopped_reason = "spend_limit_exceeded"
            ledger.mark_stopped_budget()
            final_test_spend_exceeded = True
        else:
            test_ids = split_tracker.consume_test_split()
            arm_specs = (
                (ARM_BASE, config.base_model, None, None),
                (ARM_WEIGHTS_ONLY, champion_model, None, None),
                (ARM_HARNESS_ONLY, config.base_model, champion_harness, None),
                (ARM_KERNELS_ONLY, config.base_model, None, champion_kernel),
                (ARM_TRIAXIS, champion_model, champion_harness, champion_kernel),
            )
            for arm_name, model_ref, harness_ref, kernel_ref in arm_specs:
                if (
                    ledger.max_cost_usd is not None
                    and ledger.total_usd >= ledger.max_cost_usd - _EPS
                ):
                    stopped_reason = "spend_limit_exceeded"
                    ledger.mark_stopped_budget()
                    final_test_spend_exceeded = True
                    break
                try:
                    per_task_scores, mean_latency_s = runner.evaluate_test_arm(
                        arm_name=arm_name,
                        model_or_adapter=model_ref,
                        harness_patch_dir=harness_ref,
                        kernel_artifact=kernel_ref,
                        test_ids=test_ids,
                    )
                except SpendLimitExceededError:
                    stopped_reason = "spend_limit_exceeded"
                    ledger.mark_stopped_budget()
                    final_test_spend_exceeded = True
                    break
                arm_metrics = _build_arm_metrics(
                    arm_name=arm_name,
                    model_or_adapter=model_ref,
                    harness_patch_dir=harness_ref,
                    kernel_artifact=kernel_ref,
                    per_task_scores=per_task_scores,
                    mean_latency_s=mean_latency_s,
                    test_ids=test_ids,
                    gpu_hourly_usd=config.gpu_hourly_usd,
                )
                try:
                    arm_cost = ledger.record_gpu_seconds(
                        arm_metrics.gpu_seconds_total,
                        gpu_hourly_usd=config.gpu_hourly_usd,
                        raise_on_exceed=True,
                    )
                except SpendLimitExceededError:
                    arm_cost = ledger.record_gpu_seconds(
                        arm_metrics.gpu_seconds_total,
                        gpu_hourly_usd=config.gpu_hourly_usd,
                        raise_on_exceed=False,
                    )
                    per_axis_accounting["final_test"]["arms_run"] += 1
                    per_axis_accounting["final_test"]["gpu_seconds"] = round(
                        per_axis_accounting["final_test"]["gpu_seconds"]
                        + arm_metrics.gpu_seconds_total,
                        4,
                    )
                    per_axis_accounting["final_test"]["usd"] = round(
                        per_axis_accounting["final_test"]["usd"] + arm_cost, 6
                    )
                    stopped_reason = "spend_limit_exceeded"
                    final_test_spend_exceeded = True
                    break
                per_axis_accounting["final_test"]["arms_run"] += 1
                per_axis_accounting["final_test"]["gpu_seconds"] = round(
                    per_axis_accounting["final_test"]["gpu_seconds"]
                    + arm_metrics.gpu_seconds_total,
                    4,
                )
                per_axis_accounting["final_test"]["usd"] = round(
                    per_axis_accounting["final_test"]["usd"] + arm_cost, 6
                )
                arms[arm_name] = arm_metrics

            if not final_test_spend_exceeded and len(arms) == len(arm_specs):
                # Record completed tasks on the final tri-axis arm for complete-task token accounting.
                triaxis_solved = int(
                    round(max(0.0, arms[ARM_TRIAXIS].mean_score) * len(test_ids))
                )
                token_account.record(completed_tasks=triaxis_solved)

                attribution = compute_triaxis_attribution(
                    arms=arms,
                    test_ids=test_ids,
                    higher_is_better=config.higher_is_better,
                    alpha=config.alpha,
                    regression_tolerance=config.regression_tolerance,
                    promoted_kernel_receipts=list(champion_kernel_receipt_by_family.values()),
                )

                # Optional multi-harness generalization matrix (FineEnvs anti-overfit gate).
                if config.enable_multi_harness_eval:
                    if (
                        ledger.max_cost_usd is not None
                        and ledger.total_usd >= ledger.max_cost_usd - _EPS
                    ):
                        stopped_reason = "spend_limit_exceeded"
                        ledger.mark_stopped_budget()
                        final_test_spend_exceeded = True
                    else:
                        try:
                            mh_arms = runner.evaluate_multi_harness(
                                base_model=config.base_model,
                                candidate_model=champion_model,
                                harness_names=config.eval_harnesses,
                                test_ids=test_ids,
                            )
                            multi_harness_report = evaluate_multi_harness_generalization(
                                mh_arms,
                                base_model=config.base_model,
                                candidate_model=champion_model,
                                primary_harness=(
                                    config.eval_harnesses[0] if config.eval_harnesses else None
                                ),
                                alpha=config.alpha,
                                min_transfer_ratio=config.min_transfer_ratio,
                                max_regression_tolerance=config.regression_tolerance,
                            )
                        except SpendLimitExceededError:
                            stopped_reason = "spend_limit_exceeded"
                            ledger.mark_stopped_budget()
                            final_test_spend_exceeded = True

    # --------------------------------------------------------------------------
    # Honest Certification Gate (fail-closed across all axes & multi-harness)
    # --------------------------------------------------------------------------
    cert_failures: list[str] = []
    if not config.strict_gate:
        cert_failures.append("strict_gate is disabled")
    if final_test_spend_exceeded:
        cert_failures.append("spend limit exceeded before or during final test evaluation")
    if split_tracker.test_reads != 1:
        cert_failures.append(
            f"test split read invariant failed: test_reads={split_tracker.test_reads} != 1"
        )

    promoted_axes_count = int(weights_changed) + int(harness_changed) + int(kernel_changed)
    if promoted_axes_count < 1:
        cert_failures.append(
            "no axis was promoted during co-optimization (promoted_axes_count=0)"
        )

    if attribution is None:
        cert_failures.append("untouched final test attribution did not complete")
    else:
        if attribution.regressed_axes:
            cert_failures.append(
                f"axis regression detected on untouched test: {list(attribution.regressed_axes)}"
            )

        has_verified_promoted_kernel = False
        if kernel_changed:
            promoted_receipts = list(champion_kernel_receipt_by_family.values())
            all_receipts_valid = bool(promoted_receipts) and all(
                r.compiled
                and r.correct
                and r.status == "PASS"
                and r.timing is not None
                and r.timing.valid
                and r.timing.timed_output_verified
                and (r.timing.physical_floor is None or r.timing.physical_floor.valid)
                for r in promoted_receipts
            )
            if not all_receipts_valid:
                cert_failures.append(
                    "promoted kernel lacks a passing parent-graded verification receipt"
                )
            if attribution.verified_kernel_speedup < config.min_kernel_speedup - _EPS:
                cert_failures.append(
                    f"kernels_only speedup {attribution.verified_kernel_speedup:.3f}x < "
                    f"min_kernel_speedup {config.min_kernel_speedup:.3f}x"
                )
            has_verified_promoted_kernel = (
                all_receipts_valid
                and attribution.verified_kernel_speedup >= config.min_kernel_speedup - _EPS
            )

        triaxis_stat = attribution.paired_stats_vs_base.get(ARM_TRIAXIS) or {}
        sig_accuracy_gain = bool(
            attribution.triaxis_accuracy_delta > _EPS
            and triaxis_stat.get("significant_improvement")
            and float(triaxis_stat.get("p_improvement", 1.0)) < config.alpha
        )
        # Explicitly IGNORE latency/efficiency changes when NO kernel was promoted:
        # certification requires >= 1 promoted axis AND either statistically significant
        # paired test-set accuracy improvement (p < alpha) OR a promoted verified kernel.
        if not (sig_accuracy_gain or has_verified_promoted_kernel):
            cert_failures.append(
                "triaxis arm showed neither statistically significant paired test-set accuracy "
                "improvement (p < alpha) nor a promoted kernel with a passing verified receipt"
            )

    if multi_harness_report is not None and not multi_harness_report.certified:
        cert_failures.append(
            f"multi-harness generalization failed ({multi_harness_report.verdict}): "
            f"{multi_harness_report.reason}"
        )

    certified = len(cert_failures) == 0

    report = TriAxisReport(
        schema=TRIAXIS_REPORT_SCHEMA,
        output_dir=str(out_dir),
        base_model=config.base_model,
        champion_model=champion_model,
        champion_harness=champion_harness,
        champion_kernel=champion_kernel,
        champion_kernel_speedup=champion_kernel_speedup,
        cycles_completed=len(cycles_records),
        stopped_reason=stopped_reason,
        cycles=tuple(cycles_records),
        arms=arms,
        attribution=attribution,
        multi_harness=multi_harness_report,
        certified=certified,
        certification_failures=tuple(cert_failures),
        weights_changed=weights_changed,
        harness_changed=harness_changed,
        kernel_changed=kernel_changed,
        total_kernel_pairs_streamed=len(cumulative_kernel_pairs),
        test_reads=split_tracker.test_reads,
        split_digests=dict(split_tracker.split_digests),
        spend=ledger.snapshot(),
        token_accounting=token_account.to_dict(),
        per_axis_accounting=per_axis_accounting,
        blocks_summary=blocks_config.to_dict(),
        sim_memory_count=len(sim_memory),
        champion_speedup_by_family=dict(champion_speedup_by_family),
        champion_kernel_by_family=dict(champion_kernel_by_family),
        cpu_seconds_total=total_cpu_seconds,
    )

    _atomic_write_text(
        out_dir / "sim_memory.json",
        json.dumps([e.to_dict() for e in sim_memory], indent=2, sort_keys=True) + "\n",
    )
    _atomic_write_text(
        out_dir / "triaxis_report.json",
        json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n",
    )
    ledger.write_json(out_dir / "spend_ledger.json")
    return report


def _receipt_from_dict(raw: Mapping[str, Any]) -> VerificationReceipt:
    """Reconstruct a :class:`VerificationReceipt` from serialized ``kernel_opt_result.json``."""
    from actuator.kernels.roofline import PhysicalFloorCheck
    from actuator.kernels.verifier import StageResult, TimingResult

    timing_obj: TimingResult | None = None
    raw_timing = raw.get("timing")
    if isinstance(raw_timing, Mapping):
        floor_obj: PhysicalFloorCheck | None = None
        raw_floor = raw_timing.get("physical_floor")
        if isinstance(raw_floor, Mapping):
            floor_obj = PhysicalFloorCheck(
                bytes_touched=int(raw_floor.get("bytes_touched") or 0),
                sustained_bw_bytes_per_s=float(raw_floor.get("sustained_bw_bytes_per_s") or 0.0),
                min_possible_us=float(raw_floor.get("min_possible_us") or 0.0),
                measured_us=float(raw_floor.get("measured_us") or 0.0),
                valid=bool(raw_floor.get("valid", False)),
                reason=str(raw_floor.get("reason") or ""),
                sustained_bw_utilization_pct=(
                    float(raw_floor["sustained_bw_utilization_pct"])
                    if raw_floor.get("sustained_bw_utilization_pct") is not None
                    else None
                ),
                theoretical_bw_utilization_pct=(
                    float(raw_floor["theoretical_bw_utilization_pct"])
                    if raw_floor.get("theoretical_bw_utilization_pct") is not None
                    else None
                ),
            )
        timing_obj = TimingResult(
            valid=bool(raw_timing.get("valid", False)),
            candidate_us=(
                float(raw_timing["candidate_us"])
                if raw_timing.get("candidate_us") is not None
                else None
            ),
            baseline_us=(
                float(raw_timing["baseline_us"])
                if raw_timing.get("baseline_us") is not None
                else None
            ),
            speedup=(
                float(raw_timing["speedup"]) if raw_timing.get("speedup") is not None else None
            ),
            rounds=int(raw_timing.get("rounds") or 0),
            interleaved=bool(raw_timing.get("interleaved", False)),
            l2_flushed=bool(raw_timing.get("l2_flushed", False)),
            timed_output_verified=bool(raw_timing.get("timed_output_verified", False)),
            physical_floor=floor_obj,
            reason=str(raw_timing.get("reason") or ""),
            worker_tier=str(raw_timing.get("worker_tier") or "tier_0"),
        )

    stages: list[StageResult] = []
    for st in raw.get("stages") or ():
        if isinstance(st, Mapping):
            stages.append(
                StageResult(
                    stage=str(st.get("stage") or st.get("name") or ""),
                    passed=bool(st.get("passed", False)),
                    skipped=bool(st.get("skipped", False)),
                    cases_run=int(st.get("cases_run") or 0),
                    max_abs_err=(
                        float(st["max_abs_err"]) if st.get("max_abs_err") is not None else None
                    ),
                    max_rel_err=(
                        float(st["max_rel_err"]) if st.get("max_rel_err") is not None else None
                    ),
                    tol_atol=float(st.get("tol_atol") or 0.0),
                    tol_rtol=float(st.get("tol_rtol") or 0.0),
                    signal_margin=(
                        float(st["signal_margin"]) if st.get("signal_margin") is not None else None
                    ),
                    error_class=str(st.get("error_class") or ""),
                    message=str(st.get("message") or st.get("detail") or ""),
                )
            )

    return VerificationReceipt(
        status=str(raw.get("status") or "ERROR"),
        correct=bool(raw.get("correct", False)),
        compiled=bool(raw.get("compiled", False)),
        isolation_mode=str(raw.get("isolation_mode") or "subprocess_local"),
        worker_tier=str(raw.get("worker_tier") or "tier_0"),
        replaced_count=int(raw.get("replaced_count") or 0),
        known_knobs_only=bool(raw.get("known_knobs_only", False)),
        op_family=str(raw.get("op_family") or ""),
        kernel_sha256=str(raw.get("kernel_sha256") or ""),
        backend=str(raw.get("backend") or "python_array"),
        device=str(raw.get("device") or "cpu"),
        stages=stages,
        negative_control_passed=bool(raw.get("negative_control_passed", False)),
        timing=timing_obj,
        error_class=str(raw.get("error_class") or ""),
        error_message=str(raw.get("error_message") or ""),
        raw_metadata=dict(raw.get("raw_metadata") or {}),
    )


def _trajectories_from_kernel_dir(
    run_dir: Path,
    result_doc: Mapping[str, Any],
    *,
    op_family: str,
) -> tuple[ForgeTrajectoryRecord, ...]:
    """Load :class:`ForgeTrajectoryRecord` entries written by ``run_kernel_opt_cli``."""
    raw_rows: list[Mapping[str, Any]] = []
    traj_path = run_dir / "forge_trajectories.jsonl"
    if not traj_path.is_file():
        traj_path = run_dir / "trajectories.jsonl"
    if traj_path.is_file():
        from actuator.data.jsonl import iter_jsonl_lines

        for line in iter_jsonl_lines(traj_path.read_text(encoding="utf-8")):
            try:
                parsed = json.loads(line.strip())
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, Mapping):
                raw_rows.append(parsed)
    if not raw_rows:
        synth = result_doc.get("synthesis")
        if isinstance(synth, Mapping):
            for rec in synth.get("trajectories") or ():
                if isinstance(rec, Mapping):
                    raw_rows.append(rec)

    records: list[ForgeTrajectoryRecord] = []
    for row in raw_rows:
        records.append(
            ForgeTrajectoryRecord(
                run_id=str(row.get("run_id") or run_dir.name),
                op_family=str(row.get("op_family") or op_family),
                task_id=str(row.get("task_id") or f"{op_family}-task"),
                prompt=str(row.get("prompt") or f"Optimize {op_family} kernel"),
                passing_kernel=(
                    str(row["passing_kernel"]) if row.get("passing_kernel") is not None else None
                ),
                failing_kernel=(
                    str(row["failing_kernel"]) if row.get("failing_kernel") is not None else None
                ),
                error_class=str(row.get("error_class") or ""),
                speedup=float(row["speedup"]) if row.get("speedup") is not None else None,
                candidate_us=(
                    float(row["candidate_us"]) if row.get("candidate_us") is not None else None
                ),
                baseline_us=(
                    float(row["baseline_us"]) if row.get("baseline_us") is not None else None
                ),
                isolation_mode=str(row.get("isolation_mode") or "subprocess_local"),
                verified=bool(row.get("verified", False)),
                merkle_hash=str(row.get("merkle_hash") or ""),
            )
        )
    return tuple(records)


class SubprocessTriAxisRunner:
    """Concrete tri-axis runner wiring Actuator's shipped kernel_opt, harness refine, and Forge.

    - **Kernel leg** calls :func:`actuator.kernels.cli.run_kernel_opt_cli` and parses real
      :class:`VerificationReceipt`s + trajectories so verified kernel preference pairs stream
      directly into the weight leg.
    - **Harness leg** calls :func:`actuator.harness.refine.refine_harness` when a harness
      surface and rollout runner are configured, or cleanly skips (no-op) when disabled.
    - **Weight leg** writes streamed kernel preference pairs into a cycle DPO dataset and
      executes :func:`actuator.harness.forge.run_forge` with
      :class:`actuator.harness.forge.SubprocessForgeRunner`.
    """

    def __init__(
        self,
        *,
        output_dir: str | Path,
        base_model: str,
        eval_env: str | None = None,
        eval_command: Sequence[str] | None = None,
        train_dataset: str | Path | None = None,
        dpo_dataset: str | Path | None = None,
        kernel_backend: str = "auto",
        kernel_isolation: str = "subprocess_local",
        kernel_candidate: str = "builtin:auto",
        kernel_max_seconds: float = 60.0,
        kernel_negative_control: bool = False,
        kernel_roofline: bool = False,
        harness_enabled: bool = False,
        harness_engine: Literal["gepa", "skillopt"] = "gepa",
        harness_surface: Any = None,
        harness_target: Any = None,
        harness_split: Any = None,
        harness_task_dirs: Mapping[str, Path] | None = None,
        harness_rollout_runner: Any = None,
        harness_semantic_floor: Any = None,
        harness_config: Any = None,
        harness_llm_url: str = "http://127.0.0.1:8000/v1",
        harness_reflection_lm_fn: Any = None,
        outcome_type: OutcomeType = "binary",
        higher_is_better: bool = True,
        seed: int = 42,
        enable_thinking: bool = False,
        base_recipe_overrides: Mapping[str, Any] | None = None,
        forge_runner: Any = None,
        multi_harness_evaluators: Any = None,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.base_model = str(base_model)
        self.eval_env = str(eval_env).strip() if eval_env else None
        self.eval_command = tuple(str(x) for x in eval_command) if eval_command else None
        self.train_dataset = str(train_dataset) if train_dataset else None
        self.dpo_dataset = str(dpo_dataset) if dpo_dataset else None
        self.kernel_backend = str(kernel_backend or "auto")
        self.kernel_isolation = str(kernel_isolation or "subprocess_local")
        self.kernel_candidate = str(kernel_candidate or "builtin:auto")
        self.kernel_max_seconds = float(kernel_max_seconds)
        self.kernel_negative_control = bool(kernel_negative_control)
        self.kernel_roofline = bool(kernel_roofline)
        self.harness_enabled = bool(harness_enabled)
        self.harness_engine: Literal["gepa", "skillopt"] = harness_engine
        self.harness_surface = harness_surface
        self.harness_target = harness_target
        self.harness_split = harness_split
        self.harness_task_dirs = dict(harness_task_dirs) if harness_task_dirs else None
        self.harness_rollout_runner = harness_rollout_runner
        self.harness_semantic_floor = harness_semantic_floor
        self.harness_config = harness_config
        self.harness_llm_url = str(harness_llm_url)
        self.harness_reflection_lm_fn = harness_reflection_lm_fn
        self.outcome_type: OutcomeType = outcome_type
        self.higher_is_better = bool(higher_is_better)
        self.seed = int(seed)
        self.enable_thinking = bool(enable_thinking)
        self.base_recipe_overrides = (
            dict(base_recipe_overrides) if isinstance(base_recipe_overrides, Mapping) else {}
        )
        self._custom_forge_runner = forge_runner
        self.multi_harness_evaluators = multi_harness_evaluators
        self.extra = dict(extra or {})
        self._headroom_cache: dict[tuple[int, str, tuple[str, ...]], dict[str, float]] = {}
        self._arm_eval_cache: dict[
            tuple[str, str | None, tuple[str, ...]],
            tuple[dict[str, float], float],
        ] = {}

    @classmethod
    def from_config(
        cls,
        cfg: TriAxisConfig,
        *,
        harness_surface: Any = None,
        harness_target: Any = None,
        harness_split: Any = None,
        harness_task_dirs: Mapping[str, Path] | None = None,
        harness_rollout_runner: Any = None,
        harness_semantic_floor: Any = None,
        harness_config: Any = None,
        harness_reflection_lm_fn: Any = None,
        forge_runner: Any = None,
        multi_harness_evaluators: Any = None,
    ) -> SubprocessTriAxisRunner:
        extra = dict(cfg.extra or {})
        raw_eval_cmd = cfg.eval_command or extra.get("eval_command")
        eval_cmd: tuple[str, ...] | None = None
        if isinstance(raw_eval_cmd, str) and raw_eval_cmd.strip():
            import shlex

            eval_cmd = tuple(shlex.split(raw_eval_cmd))
        elif isinstance(raw_eval_cmd, (list, tuple)) and raw_eval_cmd:
            eval_cmd = tuple(str(x) for x in raw_eval_cmd)
        return cls(
            output_dir=cfg.output_dir,
            base_model=cfg.base_model,
            eval_env=cfg.eval_env or extra.get("eval_env"),
            eval_command=eval_cmd,
            train_dataset=cfg.train_dataset or extra.get("train_dataset"),
            dpo_dataset=cfg.dpo_dataset or extra.get("dpo_dataset"),
            kernel_backend=str(extra.get("kernel_backend") or cfg.kernel_backend),
            kernel_isolation=str(extra.get("kernel_isolation") or cfg.kernel_isolation),
            kernel_candidate=str(extra.get("kernel_candidate") or cfg.kernel_candidate),
            kernel_max_seconds=float(extra.get("kernel_max_seconds") or cfg.kernel_max_seconds),
            kernel_negative_control=bool(
                extra.get("kernel_negative_control", cfg.kernel_negative_control)
            ),
            kernel_roofline=bool(extra.get("kernel_roofline", cfg.kernel_roofline)),
            harness_enabled=bool(extra.get("harness_enabled", cfg.harness_enabled)),
            harness_engine=cfg.harness_engine,
            harness_surface=harness_surface,
            harness_target=harness_target,
            harness_split=harness_split,
            harness_task_dirs=harness_task_dirs,
            harness_rollout_runner=harness_rollout_runner,
            harness_semantic_floor=harness_semantic_floor,
            harness_config=harness_config,
            harness_llm_url=str(extra.get("harness_llm_url") or "http://127.0.0.1:8000/v1"),
            harness_reflection_lm_fn=harness_reflection_lm_fn,
            outcome_type=cfg.outcome_type,
            higher_is_better=cfg.higher_is_better,
            seed=cfg.seed,
            enable_thinking=cfg.enable_thinking,
            base_recipe_overrides=cfg.base_recipe_overrides,
            forge_runner=forge_runner,
            multi_harness_evaluators=multi_harness_evaluators,
            extra=extra,
        )

    def _has_multi_harness_evaluator(self, harness_name: str) -> bool:
        evaluators = self.multi_harness_evaluators
        if callable(evaluators):
            return True
        if isinstance(evaluators, Mapping) and harness_name in evaluators:
            ev_entry = evaluators[harness_name]
            if callable(ev_entry) or hasattr(ev_entry, "evaluate_confirmation"):
                return True
        extra_cmds = self.extra.get("harness_eval_commands")
        if isinstance(extra_cmds, Mapping) and harness_name in extra_cmds:
            raw_c = extra_cmds[harness_name]
            if (isinstance(raw_c, str) and raw_c.strip()) or (
                isinstance(raw_c, (list, tuple)) and bool(raw_c)
            ):
                return True
        if self.eval_command and any("{harness}" in tok for tok in self.eval_command):
            return True
        extra_envs = self.extra.get("harness_eval_envs")
        if isinstance(extra_envs, Mapping) and harness_name in extra_envs:
            if str(extra_envs[harness_name]).strip():
                return True
        return False

    def preflight(self, config: TriAxisConfig) -> None:
        """Fail fast before any cycle or sealed test read if requested axes lack runtime inputs."""
        if self.harness_enabled or config.harness_enabled:
            missing_parts = [
                name
                for name, obj in (
                    ("harness_surface", self.harness_surface),
                    ("harness_target", self.harness_target),
                    ("harness_rollout_runner", self.harness_rollout_runner),
                    ("harness_semantic_floor", self.harness_semantic_floor),
                )
                if obj is None
            ]
            if missing_parts:
                raise ActuatorRefusal(
                    f"harness_enabled=True requires {', '.join(missing_parts)} to be configured; "
                    "refusing to silently skip a requested harness axis.",
                    code="refused",
                    facts={"missing": missing_parts},
                )
        if config.enable_multi_harness_eval:
            missing_harnesses = [
                h_name
                for h_name in config.eval_harnesses
                if not self._has_multi_harness_evaluator(h_name)
            ]
            if missing_harnesses:
                raise ActuatorRefusal(
                    f"enable_multi_harness_eval=True requires a distinct per-harness evaluator for "
                    f"{', '.join(repr(h) for h in missing_harnesses)} "
                    "(configure multi_harness_evaluators, extra.harness_eval_commands, "
                    "extra.harness_eval_envs, or include a '{harness}' placeholder in eval_command); "
                    "refusing to duplicate one evaluation across multiple harness names.",
                    code="refused",
                    facts={
                        "missing_harnesses": missing_harnesses,
                        "harness_names": list(config.eval_harnesses),
                    },
                )

    def _build_forge_runner(
        self,
        *,
        dpo_dataset: str | None = None,
        harness_patch_dir: str | None = None,
    ) -> Any:
        if self._custom_forge_runner is not None:
            return self._custom_forge_runner
        from actuator.harness.forge import SubprocessForgeRunner

        return SubprocessForgeRunner(
            train_dataset=self.train_dataset,
            dpo_dataset=dpo_dataset if dpo_dataset is not None else self.dpo_dataset,
            eval_command=self.eval_command,
            eval_env=self.eval_env,
            outcome_type=self.outcome_type,
            seed=self.seed,
            enable_thinking=self.enable_thinking,
            base_recipe_overrides=self.base_recipe_overrides,
            harness_patch_dir=harness_patch_dir,
        )

    def _write_streamed_dpo_dataset(
        self,
        *,
        cycle_weight_dir: Path,
        kernel_preference_pairs: Sequence[KernelPreferencePair],
    ) -> str | None:
        if not kernel_preference_pairs:
            return self.dpo_dataset
        rows: list[dict[str, Any]] = []
        if self.dpo_dataset:
            base_path = Path(self.dpo_dataset).expanduser()
            if base_path.is_file():
                from actuator.data.jsonl import iter_jsonl_lines

                for line in iter_jsonl_lines(base_path.read_text(encoding="utf-8")):
                    try:
                        parsed = json.loads(line.strip())
                    except json.JSONDecodeError:
                        continue
                    if isinstance(parsed, Mapping):
                        rows.append(dict(parsed))
        for pair in kernel_preference_pairs:
            rows.append(
                {
                    "prompt": pair.prompt,
                    "chosen": pair.chosen_kernel,
                    "rejected": pair.rejected_kernel,
                    "op_family": pair.op_family,
                    "error_class": pair.error_class,
                    "cycle": pair.cycle,
                    "verified_chosen": pair.verified_chosen,
                }
            )
        out_jsonl = cycle_weight_dir / "streamed_kernel_dpo.jsonl"
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with out_jsonl.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        return str(out_jsonl)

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
        from actuator.kernels.cli import resolve_kernel_backend, run_kernel_opt_cli

        _ = (current_harness, current_kernel, num_forks, sim_memory)
        cycle_k_dir = self.output_dir / f"cycle_{cycle}" / "kernels" / op_family
        cycle_k_dir.mkdir(parents=True, exist_ok=True)
        resolved_backend = resolve_kernel_backend(self.kernel_backend)
        if resolved_backend == "cpu_c11":
            if str(self.kernel_isolation or "").strip().lower() != "docker_cpu":
                raise ActuatorRefusal(
                    "Tri-axis kernel leg with backend='cpu_c11' requires isolation='docker_cpu'; "
                    f"refusing {self.kernel_isolation!r} for untrusted C candidates.",
                    code="incompatible",
                )
        cand_arg = self.kernel_candidate
        if cand_arg in ("", "builtin", "builtin:auto"):
            cand_arg = "first_party" if resolved_backend == "cpu_c11" else f"builtin:{op_family}"

        k_args = argparse.Namespace(
            kernel_opt_action="optimize",
            op_family=op_family,
            candidate=cand_arg,
            model_sha=hashlib.sha256(current_model.encode("utf-8")).hexdigest()[:16],
            gpu_arch=str(self.extra.get("gpu_arch") or "sm_90"),
            driver_ver=str(self.extra.get("driver_ver") or "unknown"),
            out=str(cycle_k_dir),
            max_seconds=self.kernel_max_seconds,
            isolation=self.kernel_isolation,
            backend=resolved_backend,
            tokenizer=str(self.extra.get("tokenizer") or current_model),
            docker_image=str(self.extra.get("docker_image") or "actuator-cpu-c11:latest"),
            negative_control=self.kernel_negative_control,
            roofline=self.kernel_roofline,
            parity_receipt=self.extra.get("parity_receipt"),
        )
        t0 = time.perf_counter()
        rc = run_kernel_opt_cli(k_args)
        elapsed = max(0.0, time.perf_counter() - t0)

        result_path = cycle_k_dir / "kernel_opt_result.json"
        result_doc: dict[str, Any] = {}
        if result_path.is_file():
            try:
                loaded = json.loads(result_path.read_text(encoding="utf-8"))
                if isinstance(loaded, Mapping):
                    result_doc = dict(loaded)
            except (OSError, json.JSONDecodeError):
                result_doc = {}

        best_receipt: VerificationReceipt | None = None
        raw_receipts = result_doc.get("verification_receipts")
        if isinstance(raw_receipts, list) and raw_receipts and isinstance(raw_receipts[0], Mapping):
            best_receipt = _receipt_from_dict(raw_receipts[0])

        kernel_file: Path
        if resolved_backend == "cpu_c11":
            kernel_file = cycle_k_dir / "reports" / f"{op_family}_candidate.c.txt"
        else:
            kernel_file = cycle_k_dir / "kernels" / f"{op_family}.py"
        best_source: str | None = (
            kernel_file.read_text(encoding="utf-8") if kernel_file.is_file() else None
        )
        if best_source is None:
            synth = result_doc.get("synthesis")
            if isinstance(synth, Mapping) and isinstance(synth.get("best_source"), str):
                best_source = synth["best_source"]

        best_speedup: float | None = None
        if best_receipt is not None and best_receipt.timing is not None:
            best_speedup = best_receipt.timing.speedup

        baseline_sha: str | None = None
        if best_receipt is not None and isinstance(best_receipt.raw_metadata, Mapping):
            raw_bsha = best_receipt.raw_metadata.get("baseline_kernel_sha256")
            if isinstance(raw_bsha, str) and raw_bsha.strip():
                baseline_sha = raw_bsha.strip()
        if baseline_sha is None:
            raw_doc_bsha = result_doc.get("baseline_kernel_sha256")
            if isinstance(raw_doc_bsha, str) and raw_doc_bsha.strip():
                baseline_sha = raw_doc_bsha.strip()
        if baseline_sha is None:
            try:
                if resolved_backend == "cpu_c11":
                    from actuator.kernels.cpu_c11 import first_party_atok_reference_sha256

                    baseline_sha = first_party_atok_reference_sha256()
                elif resolved_backend == "mlx_metal":
                    from actuator.kernels.mlx_backend import reference_mlx_source

                    ref_src = reference_mlx_source(op_family)
                    baseline_sha = hashlib.sha256(ref_src.encode("utf-8")).hexdigest()
                elif resolved_backend == "cuda_torch":
                    from actuator.probes.envs.kernel_bench import reference_torch_source

                    ref_src = reference_torch_source(op_family)
                    baseline_sha = hashlib.sha256(ref_src.encode("utf-8")).hexdigest()
                else:
                    from actuator.probes.envs.kernel_bench import reference_python_source

                    ref_src = reference_python_source(op_family)
                    baseline_sha = hashlib.sha256(ref_src.encode("utf-8")).hexdigest()
            except Exception:
                baseline_sha = None

        trajectories = _trajectories_from_kernel_dir(cycle_k_dir, result_doc, op_family=op_family)
        if resolved_backend == "cpu_c11":
            gpu_secs = 0.0
            cpu_secs = elapsed
        elif resolved_backend == "python_array":
            gpu_secs = 0.0
            cpu_secs = elapsed
        else:
            gpu_secs = elapsed
            cpu_secs = 0.0
        artifact_path: str | None = str(kernel_file) if kernel_file.is_file() else None
        if resolved_backend == "cpu_c11" and best_source is not None:
            safe_fam = "".join(
                ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in op_family.strip()
            ) or "tokenizer"
            report_c_path = (
                self.output_dir / "triaxis_artifacts" / "tokenizers" / f"{safe_fam}_cycle{cycle}.c"
            )
            _atomic_write_text(report_c_path, best_source)
            artifact_path = str(report_c_path)
        return KernelLegOutcome(
            op_family=op_family,
            best_receipt=best_receipt,
            best_source=best_source,
            best_speedup=best_speedup,
            baseline_kernel_sha256=baseline_sha,
            artifact_path=artifact_path,
            trajectories=trajectories,
            gpu_seconds=gpu_secs,
            cpu_seconds=cpu_secs,
            extra={"exit_code": rc, "backend": resolved_backend, "run_dir": str(cycle_k_dir)},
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
        _ = (current_kernel, kernel_failures, sim_memory)
        if not self.harness_enabled:
            return HarnessLegOutcome(
                candidate_patch_dir=current_harness,
                champion_dev_scores={tid: 0.0 for tid in dev_ids},
                candidate_dev_scores={tid: 0.0 for tid in dev_ids},
                skipped=True,
                summary="skipped: harness optimization disabled",
            )
        if (
            self.harness_surface is None
            or self.harness_target is None
            or self.harness_rollout_runner is None
            or self.harness_semantic_floor is None
        ):
            missing_parts = [
                name
                for name, obj in (
                    ("harness_surface", self.harness_surface),
                    ("harness_target", self.harness_target),
                    ("harness_rollout_runner", self.harness_rollout_runner),
                    ("harness_semantic_floor", self.harness_semantic_floor),
                )
                if obj is None
            ]
            raise ActuatorRefusal(
                f"harness_enabled=True requires {', '.join(missing_parts)} to be configured; "
                "refusing to silently skip a requested harness axis.",
                code="refused",
                facts={"missing": missing_parts},
            )

        from actuator.harness.contracts import MDEEstimate, QualifiedTaskSplit
        from actuator.harness.refine import RefineConfig, refine_harness

        cycle_h_dir = self.output_dir / f"cycle_{cycle}" / "harness"
        cycle_h_dir.mkdir(parents=True, exist_ok=True)
        refine_cfg = self.harness_config or RefineConfig(
            engine=self.harness_engine,
            max_rollout_calls=rollout_budget.max_rollout_calls,
            seed=self.seed + cycle,
            blocks=blocks_config,
        )
        all_ids = tuple(dict.fromkeys((*train_ids, *dev_ids)))
        split = self.harness_split or QualifiedTaskSplit(
            dataset=str(self.extra.get("dataset") or "triaxis"),
            harness_name=str(getattr(self.harness_target, "name", "") or "triaxis"),
            base_model=current_model,
            train_ids=train_ids,
            dev_ids=dev_ids,
            test_ids=(),
            all_fail_ids=(),
            all_pass_ids=(),
            family_map={tid: tid for tid in all_ids},
            median_passing_tool_calls={},
            split_digests={
                "train": hashlib.sha256(",".join(train_ids).encode("utf-8")).hexdigest()[:16],
                "dev": hashlib.sha256(",".join(dev_ids).encode("utf-8")).hexdigest()[:16],
                "test": "",
            },
            mde=MDEEstimate(
                n_test=len(dev_ids),
                k_attempts=1,
                estimated_task_sd=0.5,
                mde_95=0.5,
                recommended_k=1,
                sufficient_power=True,
                note="triaxis cycle split",
            ),
        )
        floor = self.harness_semantic_floor
        t0 = time.perf_counter()
        patch_artifact = refine_harness(
            config=refine_cfg,
            surface=self.harness_surface,
            target=self.harness_target,
            split=split,
            task_dirs=self.harness_task_dirs or {},
            rollout_runner=self.harness_rollout_runner,
            semantic_floor=floor,
            out_dir=cycle_h_dir,
            llm_url=self.harness_llm_url,
            model_name=current_model,
            ledger=rollout_budget,
            reflection_lm_fn=self.harness_reflection_lm_fn,
        )
        elapsed = max(0.0, time.perf_counter() - t0)
        champ_scores = dict(
            getattr(patch_artifact, "per_task_scores_before", None)
            or getattr(patch_artifact, "champion_dev_scores", None)
            or {}
        )
        cand_scores = dict(
            getattr(patch_artifact, "per_task_scores_after", None)
            or getattr(patch_artifact, "candidate_dev_scores", None)
            or {}
        )
        missing_per_task = not (
            champ_scores
            and cand_scores
            and all(tid in champ_scores and tid in cand_scores for tid in dev_ids)
        )
        patch_dir_val = getattr(patch_artifact, "patch_dir", None)
        promoted_val = bool(getattr(patch_artifact, "promoted", False))
        reason_val = str(getattr(patch_artifact, "reason", "") or "")
        return HarnessLegOutcome(
            candidate_patch_dir=(
                str(patch_dir_val) if (patch_dir_val is not None and promoted_val) else current_harness
            ),
            champion_dev_scores=champ_scores,
            candidate_dev_scores=cand_scores,
            rollouts_used=int(getattr(rollout_budget, "rollout_calls_used", 0) or 0),
            gpu_seconds=elapsed,
            summary=reason_val,
            extra={
                "promoted": promoted_val,
                "patch_dir": str(patch_dir_val) if patch_dir_val is not None else None,
                "dev_score_before": float(getattr(patch_artifact, "dev_score_before", 0.0) or 0.0),
                "dev_score_after": float(getattr(patch_artifact, "dev_score_after", 0.0) or 0.0),
                "missing_per_task_scores": missing_per_task,
                "reason": reason_val,
            },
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
        _ = current_kernel
        cache_key = (cycle, current_model, tuple(slice_ids))
        cached = self._headroom_cache.get(cache_key)
        if cached is None:
            forge_runner = self._build_forge_runner(harness_patch_dir=current_harness)
            eval_out = forge_runner.evaluate_confirmation(
                current_model,
                slice_ids,
                generation=cycle,
                is_champion=True,
            )
            cached = {tid: float(eval_out.per_task_scores[tid]) for tid in slice_ids}
            self._headroom_cache[cache_key] = cached
        if not slice_ids:
            return 0.0
        return math.fsum(cached[tid] for tid in slice_ids) / float(len(slice_ids))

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
        training_mode: TrainingMode,
        lora_targets: str,
    ) -> WeightLegOutcome:
        from actuator.harness.forge import ForgeConfig, run_forge

        _ = (current_kernel, current_kernel_speedup, sim_memory)
        cycle_w_dir = self.output_dir / f"cycle_{cycle}" / "weights"
        cycle_w_dir.mkdir(parents=True, exist_ok=True)
        dpo_path = self._write_streamed_dpo_dataset(
            cycle_weight_dir=cycle_w_dir,
            kernel_preference_pairs=kernel_preference_pairs,
        )
        base_runner = self._build_forge_runner(
            dpo_dataset=dpo_path,
            harness_patch_dir=current_harness,
        )
        cache_key = (cycle, current_model, tuple(confirmation_ids))
        captured: dict[str, Any] = {
            "champion_scores": dict(self._headroom_cache.get(cache_key) or {}),
            "candidate_scores": {},
            "candidate_artifact": current_model,
        }

        class _CapturingForgeRunner:
            def propose_and_train(self, request: Any) -> Any:
                out = base_runner.propose_and_train(request)
                captured["candidate_artifact"] = out.candidate_artifact
                return out

            def evaluate_confirmation(
                self,
                artifact: str,
                task_ids: Sequence[str],
                *,
                generation: int,
                is_champion: bool,
            ) -> Any:
                if (
                    is_champion
                    and captured["champion_scores"]
                    and all(tid in captured["champion_scores"] for tid in task_ids)
                ):
                    from actuator.harness.forge import ConfirmationEvalOutput

                    return ConfirmationEvalOutput(
                        per_task_scores={
                            tid: float(captured["champion_scores"][tid]) for tid in task_ids
                        },
                        format_validity_rate=1.0,
                        mean_output_tokens=100.0,
                    )
                res = base_runner.evaluate_confirmation(
                    artifact,
                    task_ids,
                    generation=generation,
                    is_champion=is_champion,
                )
                scores = {tid: float(res.per_task_scores[tid]) for tid in task_ids}
                if is_champion:
                    captured["champion_scores"] = scores
                else:
                    captured["candidate_scores"] = scores
                return res

        forge_cfg = ForgeConfig(
            base_model=current_model,
            output_dir=str(cycle_w_dir / "forge"),
            max_generations=1,
            training_mode=training_mode,
            outcome_type=self.outcome_type,
            higher_is_better=self.higher_is_better,
            gate_mode="disjoint_slices",
            confirmation_slice_size=len(confirmation_ids),
            strict_gate=False,
            override_reason="gated_by_triaxis_outer_loop",
            lora_targets=lora_targets,
            seed=self.seed + cycle,
            train_ids=tuple(train_ids),
            confirmation_pool_ids=tuple(confirmation_ids),
            test_ids=(),
            evaluate_final_test=False,
            eval_env=self.eval_env,
            eval_command=list(self.eval_command) if self.eval_command else None,
            enable_thinking=self.enable_thinking,
            base_recipe_overrides=self.base_recipe_overrides,
            harness_patch_dir=current_harness,
        )
        t0 = time.perf_counter()
        forge_res = run_forge(forge_cfg, runner=_CapturingForgeRunner())
        elapsed = max(0.0, time.perf_counter() - t0)
        cand_artifact = str(
            captured["candidate_artifact"]
            or (forge_res.generations[-1].candidate_artifact if forge_res.generations else current_model)
        )
        return WeightLegOutcome(
            candidate_model=cand_artifact,
            champion_confirmation_scores=captured["champion_scores"],
            candidate_confirmation_scores=captured["candidate_scores"],
            gpu_seconds=elapsed,
            artifact_path=cand_artifact,
            extra={
                "streamed_dpo_dataset": dpo_path,
                "kernel_pairs_fed": len(kernel_preference_pairs),
                "forge_output_dir": str(cycle_w_dir / "forge"),
            },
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
        _ = (arm_name, kernel_artifact)
        spec_key = (model_or_adapter, harness_patch_dir, tuple(test_ids))
        cached = self._arm_eval_cache.get(spec_key)
        if cached is not None:
            return dict(cached[0]), cached[1]
        forge_runner = self._build_forge_runner(harness_patch_dir=harness_patch_dir)
        t0 = time.perf_counter()
        eval_out = forge_runner.evaluate_confirmation(
            model_or_adapter,
            test_ids,
            generation=0,
            is_champion=(model_or_adapter == self.base_model and harness_patch_dir is None),
        )
        elapsed = max(1e-6, time.perf_counter() - t0)
        scores = {tid: float(eval_out.per_task_scores[tid]) for tid in test_ids}
        mean_lat = max(1e-6, elapsed / float(max(1, len(test_ids))))
        self._arm_eval_cache[spec_key] = (scores, mean_lat)
        return scores, mean_lat

    def evaluate_multi_harness(
        self,
        *,
        base_model: str,
        candidate_model: str,
        harness_names: tuple[str, ...],
        test_ids: tuple[str, ...],
    ) -> Sequence[HarnessEvalArm]:
        from actuator.harness.forge import SubprocessForgeRunner

        evaluators = self.multi_harness_evaluators
        extra_cmds = self.extra.get("harness_eval_commands")
        extra_envs = self.extra.get("harness_eval_envs")
        has_cmd_template = bool(
            self.eval_command and any("{harness}" in tok for tok in self.eval_command)
        )

        arms: list[HarnessEvalArm] = []
        for idx, h_name in enumerate(harness_names):
            if callable(evaluators):
                ev_res = evaluators(
                    harness_name=h_name,
                    base_model=base_model,
                    candidate_model=candidate_model,
                    test_ids=test_ids,
                )
                if isinstance(ev_res, HarnessEvalArm):
                    arms.append(ev_res)
                    continue
                base_scores_raw, cand_scores_raw = ev_res
                arms.append(
                    HarnessEvalArm(
                        harness_name=h_name,
                        base_scores={tid: float(base_scores_raw[tid]) for tid in test_ids},
                        candidate_scores={tid: float(cand_scores_raw[tid]) for tid in test_ids},
                        is_primary=(idx == 0),
                    )
                )
                continue

            if isinstance(evaluators, Mapping) and h_name in evaluators:
                ev_entry = evaluators[h_name]
                if callable(ev_entry):
                    ev_res = ev_entry(
                        harness_name=h_name,
                        base_model=base_model,
                        candidate_model=candidate_model,
                        test_ids=test_ids,
                    )
                    if isinstance(ev_res, HarnessEvalArm):
                        arms.append(ev_res)
                        continue
                    base_scores_raw, cand_scores_raw = ev_res
                    arms.append(
                        HarnessEvalArm(
                            harness_name=h_name,
                            base_scores={tid: float(base_scores_raw[tid]) for tid in test_ids},
                            candidate_scores={tid: float(cand_scores_raw[tid]) for tid in test_ids},
                            is_primary=(idx == 0),
                        )
                    )
                    continue
                if hasattr(ev_entry, "evaluate_confirmation"):
                    base_eval = ev_entry.evaluate_confirmation(
                        base_model, test_ids, generation=0, is_champion=True
                    )
                    cand_eval = ev_entry.evaluate_confirmation(
                        candidate_model, test_ids, generation=0, is_champion=False
                    )
                    arms.append(
                        HarnessEvalArm(
                            harness_name=h_name,
                            base_scores={tid: float(base_eval.per_task_scores[tid]) for tid in test_ids},
                            candidate_scores={tid: float(cand_eval.per_task_scores[tid]) for tid in test_ids},
                            is_primary=(idx == 0),
                        )
                    )
                    continue

            per_cmd: tuple[str, ...] | None = None
            per_env: str | None = None
            if isinstance(extra_cmds, Mapping) and h_name in extra_cmds:
                raw_c = extra_cmds[h_name]
                if isinstance(raw_c, str) and raw_c.strip():
                    import shlex

                    per_cmd = tuple(shlex.split(raw_c))
                elif isinstance(raw_c, (list, tuple)) and raw_c:
                    per_cmd = tuple(str(x) for x in raw_c)
            elif has_cmd_template and self.eval_command is not None:
                per_cmd = tuple(tok.replace("{harness}", h_name) for tok in self.eval_command)

            if isinstance(extra_envs, Mapping) and h_name in extra_envs:
                per_env = str(extra_envs[h_name]).strip() or None

            if per_cmd is None and per_env is None:
                raise ActuatorRefusal(
                    f"enable_multi_harness_eval=True requires a distinct per-harness evaluator for "
                    f"{h_name!r} (configure multi_harness_evaluators, extra.harness_eval_commands, "
                    "extra.harness_eval_envs, or include a '{harness}' placeholder in eval_command); "
                    "refusing to duplicate one evaluation across multiple harness names.",
                    code="refused",
                    facts={"harness_name": h_name, "harness_names": list(harness_names)},
                )

            h_runner = SubprocessForgeRunner(
                train_dataset=self.train_dataset,
                dpo_dataset=self.dpo_dataset,
                eval_command=per_cmd,
                eval_env=per_env,
                outcome_type=self.outcome_type,
                seed=self.seed,
                enable_thinking=self.enable_thinking,
                base_recipe_overrides=self.base_recipe_overrides,
            )
            base_eval = h_runner.evaluate_confirmation(
                base_model, test_ids, generation=0, is_champion=True
            )
            cand_eval = h_runner.evaluate_confirmation(
                candidate_model, test_ids, generation=0, is_champion=False
            )
            arms.append(
                HarnessEvalArm(
                    harness_name=h_name,
                    base_scores={tid: float(base_eval.per_task_scores[tid]) for tid in test_ids},
                    candidate_scores={tid: float(cand_eval.per_task_scores[tid]) for tid in test_ids},
                    is_primary=(idx == 0),
                )
            )
        return tuple(arms)


def load_triaxis_status(output_dir: str | Path) -> dict[str, Any]:
    """Load the persisted ``triaxis_report.json`` summary from ``output_dir``."""
    report_path = Path(output_dir).expanduser().resolve() / "triaxis_report.json"
    if not report_path.is_file():
        raise ActuatorRefusal(f"Tri-axis report not found at {report_path}")
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ActuatorRefusal(f"Could not parse tri-axis report {report_path}: {exc}") from exc
    if not isinstance(data, Mapping):
        raise ActuatorRefusal(f"Tri-axis report must be a JSON object: {report_path}")
    return dict(data)


def _load_triaxis_config_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ActuatorRefusal(f"Tri-axis config file does not exist: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml

        loaded = yaml.safe_load(text)
    else:
        loaded = json.loads(text)
    if not isinstance(loaded, Mapping):
        raise ActuatorRefusal(f"Tri-axis config file must contain a mapping: {path}")
    return dict(loaded)


def add_triaxis_subparser(subparsers: Any) -> argparse.ArgumentParser:
    """Register ``actuator triaxis {run|status}`` on a parent argparse subparsers object."""
    parser = subparsers.add_parser(TRIAXIS_COMMAND, help=TRIAXIS_HELP)
    sub = parser.add_subparsers(dest="triaxis_command", metavar="ACTION")

    run_p = sub.add_parser(
        "run",
        help="validate a tri-axis configuration and launch tri-axis co-optimization",
    )
    run_p.add_argument("--config", required=True, metavar="FILE", help="Tri-axis JSON/YAML config")
    run_p.add_argument("--output-dir", default=None, metavar="DIR", help="Override output directory")
    run_p.add_argument("--model", default=None, metavar="MODEL", help="Override base model")
    run_p.add_argument("--cycles", type=int, default=None, help="Override max_cycles")
    run_p.add_argument("--max-cost-usd", type=float, default=None, help="Hard USD spend cap")
    run_p.add_argument("--gpu-hourly-usd", type=float, default=None, help="GPU hourly rate in USD")
    run_p.add_argument(
        "--kernel-backend",
        dest="kernel_backend",
        choices=("auto", "cuda_torch", "mlx_metal", "python_array", "cpu_c11"),
        default=None,
        help="Override kernel_backend (default from config, or 'auto')",
    )
    run_p.add_argument(
        "--isolation",
        dest="kernel_isolation",
        choices=("subprocess_local", "docker_gpu", "docker_cpu"),
        default=None,
        help="Override kernel_isolation (cpu_c11 requires docker_cpu)",
    )
    run_p.add_argument(
        "--multi-harness",
        action="store_true",
        default=False,
        help="Enable multi-harness generalization gate",
    )
    run_p.add_argument(
        "--validate-only",
        action="store_true",
        default=False,
        help="Validate configuration and split hygiene without executing training",
    )
    run_p.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")

    status_p = sub.add_parser(
        "status",
        help="inspect a completed tri-axis report, attribution, and certification status",
    )
    status_p.add_argument(
        "--output-dir", required=True, metavar="DIR", help="Tri-axis campaign output directory"
    )
    status_p.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")

    parser.set_defaults(_handler=run_triaxis_cli)
    return parser


def run_triaxis_cli(
    args: argparse.Namespace,
    *,
    runner: TriAxisRunnerProtocol | None = None,
) -> int:
    """Dispatch ``actuator triaxis {run|status}``."""
    action = getattr(args, "triaxis_command", None)
    if action == "status":
        status = load_triaxis_status(args.output_dir)
        if getattr(args, "as_json", False):
            print(json.dumps(status, indent=2, sort_keys=True))
        else:
            attr = status.get("attribution") or {}
            print(
                f"Tri-Axis campaign: {status.get('output_dir')}\n"
                f"  Champion model: {status.get('champion_model')}\n"
                f"  Champion harness: {status.get('champion_harness')}\n"
                f"  Champion kernel: {status.get('champion_kernel')} "
                f"({status.get('champion_kernel_speedup')}x)\n"
                f"  Cycles: {status.get('cycles_completed')} ({status.get('stopped_reason')})\n"
                f"  Accuracy delta (triaxis vs base): {attr.get('triaxis_accuracy_delta')}\n"
                f"  Tasks / GPU-$: {attr.get('base_tasks_per_gpu_dollar')} -> "
                f"{attr.get('triaxis_tasks_per_gpu_dollar')}\n"
                f"  Test reads: {status.get('test_reads')}/1\n"
                f"  Certified: {status.get('certified')}"
            )
        return 0 if status.get("certified") else 2

    if action == "run":
        raw_cfg = _load_triaxis_config_file(Path(args.config).expanduser().resolve())
        if getattr(args, "output_dir", None):
            raw_cfg["output_dir"] = args.output_dir
        if getattr(args, "model", None):
            raw_cfg["base_model"] = args.model
        if getattr(args, "cycles", None) is not None:
            raw_cfg["max_cycles"] = args.cycles
        if getattr(args, "max_cost_usd", None) is not None:
            raw_cfg["max_cost_usd"] = args.max_cost_usd
        if getattr(args, "gpu_hourly_usd", None) is not None:
            raw_cfg["gpu_hourly_usd"] = args.gpu_hourly_usd
        if getattr(args, "kernel_backend", None) is not None:
            raw_cfg["kernel_backend"] = args.kernel_backend
        if getattr(args, "kernel_isolation", None) is not None:
            raw_cfg["kernel_isolation"] = args.kernel_isolation
        if getattr(args, "multi_harness", False):
            raw_cfg["enable_multi_harness_eval"] = True

        cfg = TriAxisConfig.from_dict(raw_cfg)
        if getattr(args, "validate_only", False):
            tracker = SealedSplitTracker(
                train_ids=cfg.train_ids,
                confirmation_pool_ids=cfg.confirmation_pool_ids,
                test_ids=cfg.test_ids,
                family_map=cfg.family_map,
                gate_mode=cfg.gate_mode,
                confirmation_slice_size=cfg.confirmation_slice_size,
                max_generations=cfg.max_cycles,
                alpha=cfg.alpha,
            )
            payload = {
                "valid": True,
                "config": cfg.to_dict(),
                "remaining_slices_count": tracker.remaining_slices_count,
                "split_digests": dict(tracker.split_digests),
            }
            if getattr(args, "as_json", False):
                print(json.dumps(payload, indent=2, sort_keys=True))
            else:
                print(
                    f"Tri-Axis config valid: model={cfg.base_model} cycles={cfg.max_cycles} "
                    f"slices={tracker.remaining_slices_count}"
                )
            return 0

        active_runner: TriAxisRunnerProtocol = (
            runner if runner is not None else SubprocessTriAxisRunner.from_config(cfg)
        )
        report = run_triaxis_coopt(cfg, runner=active_runner)
        if getattr(args, "as_json", False):
            print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        else:
            if report.attribution is not None:
                print(
                    f"Tri-Axis finished ({report.stopped_reason}): "
                    f"certified={report.certified} "
                    f"accuracy_delta={report.attribution.triaxis_accuracy_delta:+.4f} "
                    f"kernel_speedup={report.attribution.verified_kernel_speedup:.2f}x "
                    f"tasks_per_gpu_usd={report.attribution.triaxis_tasks_per_gpu_dollar:.2f}"
                )
            else:
                print(
                    f"Tri-Axis finished ({report.stopped_reason}): "
                    f"certified={report.certified} (final test attribution skipped)"
                )
        return 0 if report.certified else 2

    raise ActuatorRefusal("Specify a triaxis action: `actuator triaxis {run|status}`.")
