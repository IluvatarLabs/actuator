"""Generational Recursive Self-Improvement (RSI) Forge orchestrator.

Pure Python standard library plus Pydantic and Actuator's exact paired
statistics (:mod:`actuator.eval.stats`), data quality engine
(:mod:`actuator.data.quality`), and proxy fidelity gate
(:mod:`actuator.audit.proxy_fidelity`). Zero ``torch`` imports at module load
time.

Core guarantees:

- **Statistically valid generational promotion gate:** partitions a sealed
  ``confirmation_pool`` into disjoint per-generation slices (refusing cleanly
  with ``pool_exhausted`` when the pool runs out) OR applies explicit
  family-wise error control (``bonferroni`` or ``alpha_spending``). Never
  re-evaluates the same confirmation slice across generations at unadjusted
  alpha.
- **Untouched final test split (``test_reads <= 1``):** enforced by
  :class:`SealedSplitTracker` with SHA-256 split digests.
- **Declared single test per outcome type:** binary pass/fail uses exact
  McNemar (:func:`actuator.eval.stats.mcnemar_exact`) plus paired difference
  standard error check; continuous scores use paired Wilcoxon signed-rank +
  seeded bootstrap CI (:func:`actuator.eval.stats.continuous_paired_test`).
- **Multi-axis safety gates:** per-family non-regression floor (preventing
  single-family catastrophic forgetting), coding canary check, ``pass^k``
  reliability tracking, base-anchored format validity & token-budget ratio,
  and optional proxy yardstick fidelity verification.
- **Hard rollback & SIM memory:** rejected generations keep the champion at
  ``gen_{k-1}``, log full diagnostics into append-only ``decision.tsv`` and
  ``sim_memory.json``, and recycle failed tasks into ``gen_{k+1}``'s targeted
  curriculum without leaking future confirmation slices or ``test``.
- **Cumulative family-stratified replay buffer:** accumulates verified passing
  examples across generations with per-family minimum quotas + near-dedup +
  PII scrubbing, ready to pass to ``--replay-mix PATH:RATIO``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from statistics import NormalDist
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from actuator.audit.provenance import config_digest
from actuator.audit.proxy_fidelity import ProxyFidelityResult, validate_proxy_fidelity
from actuator.data.quality import (
    DEFAULT_NEAR_DUP_THRESHOLD,
    deduplicate_near_duplicates,
    scrub_dataset_pii,
)
from actuator.errors import ActuatorRefusal
from actuator.eval.stats import (
    ALPHA,
    continuous_paired_test,
    continuous_significant_regression,
    mcnemar_exact,
    paired_counts,
    paired_delta_ci,
    paired_verdict_statistics,
)

__all__ = [
    "DECISION_TSV_HEADER",
    "FORGE_STATE_SCHEMA",
    "ConfirmationEvalOutput",
    "ConfirmationSliceAllocation",
    "ForgeConfig",
    "ForgeLineage",
    "ForgeResult",
    "ForgeRunnerProtocol",
    "GenerationState",
    "GenerationTrainOutput",
    "GenerationTrainRequest",
    "PromotionVerdict",
    "ReplayExample",
    "ReplayMixArtifact",
    "SealedSplitTracker",
    "SimMemoryEntry",
    "SubprocessForgeRunner",
    "add_forge_subparser",
    "build_generational_replay_mix",
    "compute_pass_pow_k",
    "derive_splits_from_eval_env",
    "evaluate_promotion_gate",
    "generate_kernel_candidates_from_model",
    "load_forge_status",
    "run_forge",
    "run_forge_cli",
]

FORGE_STATE_SCHEMA = "actuator.forge.state/v1"
DECISION_TSV_HEADER = (
    "generation",
    "status",
    "decision",
    "certified",
    "champion_before",
    "candidate",
    "champion_after",
    "gate_mode",
    "effective_alpha",
    "slice_n",
    "champion_score",
    "candidate_score",
    "delta",
    "p_value",
    "pass_pow_k",
    "regressed_families",
    "failed_gates",
    "override_reason",
)

TrainingMode = Literal["sft_then_dpo", "online_grpo", "sdft", "sdpo"]
OutcomeType = Literal["binary", "continuous"]
GateMode = Literal["disjoint_slices", "bonferroni", "alpha_spending"]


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


def _sanitize_tsv_cell(value: Any) -> str:
    text = "" if value is None else str(value)
    return text.replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()


def _append_decision_tsv(path: Path, row_values: Sequence[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    need_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        if need_header:
            handle.write("\t".join(DECISION_TSV_HEADER) + "\n")
        handle.write("\t".join(_sanitize_tsv_cell(v) for v in row_values) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _dedup_preserve_order(items: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in items:
        key = str(raw).strip()
        if key and key not in seen:
            seen.add(key)
            out.append(key)
    return tuple(out)


class ForgeConfig(BaseModel):
    """Configuration for a multi-generation RSI Forge campaign."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_model: str = Field(min_length=1)
    output_dir: str = Field(min_length=1)
    max_generations: int = Field(default=3, ge=1)
    training_mode: TrainingMode = "sft_then_dpo"
    outcome_type: OutcomeType = "binary"
    higher_is_better: bool = True
    gate_mode: GateMode = "disjoint_slices"
    confirmation_slice_size: int = Field(default=20, ge=1)
    alpha: float = Field(default=ALPHA, gt=0.0, lt=1.0)
    min_improvement_delta: float = Field(default=0.0, ge=0.0)
    non_inferiority_margin: float = Field(default=0.0, ge=0.0)
    family_regression_margin: float = Field(default=0.05, ge=0.0)
    canary_regression_margin: float = Field(default=0.02, ge=0.0)
    min_canary_score: float | None = None
    min_format_validity: float = Field(default=0.95, ge=0.0, le=1.0)
    max_token_budget_ratio: float = Field(default=2.5, gt=0.0)
    pass_k: int = Field(default=1, ge=1)
    strict_gate: bool = True
    override_reason: str = ""
    replay_mix_ratio: float = Field(default=0.2, gt=0.0, lt=1.0)
    replay_min_per_family: int = Field(default=2, ge=1)
    replay_max_examples: int = Field(default=2000, ge=1)
    replay_near_dup_threshold: float = Field(default=DEFAULT_NEAR_DUP_THRESHOLD, gt=0.0, le=1.0)
    lora_targets: str = Field(default="shared-backbone", min_length=1)
    seed: int = 42
    train_ids: tuple[str, ...] = ()
    confirmation_pool_ids: tuple[str, ...] = ()
    test_ids: tuple[str, ...] = ()
    family_map: dict[str, str] = Field(default_factory=dict)
    resume: bool = False
    evaluate_final_test: bool = True
    eval_command: list[str] | None = None
    eval_env: str | None = None
    enable_thinking: bool = False
    base_recipe_overrides: dict[str, Any] = Field(default_factory=dict)
    harness_patch_dir: str | None = None
    require_proxy_fidelity: bool = False
    extra: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_override_and_splits(self) -> ForgeConfig:
        if not self.strict_gate and not self.override_reason.strip():
            raise ValueError(
                "strict_gate=False requires a non-empty override_reason "
                "(recorded as unverified_override; certified is never stamped True)"
            )
        return self

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ForgeConfig:
        return cls.model_validate(dict(raw))


@dataclass(frozen=True)
class ConfirmationSliceAllocation:
    """Confirmation slice assigned to one generation with its effective alpha."""

    generation: int
    gate_mode: GateMode
    task_ids: tuple[str, ...]
    effective_alpha: float
    exhausted: bool = False
    reason: str = ""
    remaining_pool_size: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "gate_mode": self.gate_mode,
            "task_ids": list(self.task_ids),
            "effective_alpha": round(self.effective_alpha, 8),
            "exhausted": self.exhausted,
            "reason": self.reason,
            "remaining_pool_size": self.remaining_pool_size,
        }


class SealedSplitTracker:
    """Enforces disjoint train / confirmation-pool / untouched-test split hygiene.

    - ``train_ids``, ``confirmation_pool_ids``, and ``test_ids`` must be
      pairwise disjoint.
    - In ``disjoint_slices`` mode, ``confirmation_pool_ids`` is deterministically
      stratified across task families and partitioned into non-overlapping
      slices of ``confirmation_slice_size``; once consumed, a confirmation task
      is NEVER evaluated again by a later generation. When unused tasks drop
      below ``confirmation_slice_size``, allocation returns ``pool_exhausted``.
    - In ``bonferroni`` or ``alpha_spending`` mode, the confirmation pool may
      be re-used up to ``max_generations`` times with strict FWER control.
    - ``test_ids`` may be consumed at most once (``test_reads <= 1``).
    """

    def __init__(
        self,
        *,
        train_ids: Sequence[str],
        confirmation_pool_ids: Sequence[str],
        test_ids: Sequence[str],
        family_map: Mapping[str, str] | None = None,
        gate_mode: GateMode = "disjoint_slices",
        confirmation_slice_size: int = 20,
        max_generations: int = 3,
        alpha: float = ALPHA,
        consumed_slices: Mapping[int, Sequence[str]] | None = None,
        test_reads: int = 0,
    ) -> None:
        self.train_ids: tuple[str, ...] = _dedup_preserve_order(train_ids)
        self.confirmation_pool_ids: tuple[str, ...] = _dedup_preserve_order(confirmation_pool_ids)
        self.test_ids: tuple[str, ...] = _dedup_preserve_order(test_ids)
        self.family_map: dict[str, str] = {
            str(k): str(v) for k, v in (family_map or {}).items()
        }
        self.gate_mode: GateMode = gate_mode
        self.confirmation_slice_size = int(confirmation_slice_size)
        self.max_generations = int(max_generations)
        self.alpha = float(alpha)
        self.test_reads = int(test_reads)

        if self.confirmation_slice_size < 1:
            raise ValueError("confirmation_slice_size must be >= 1")
        if self.max_generations < 1:
            raise ValueError("max_generations must be >= 1")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must lie in (0, 1)")
        if self.test_reads < 0 or self.test_reads > 1:
            raise ActuatorRefusal(
                f"Untouched test split hygiene violated: invalid test_reads={self.test_reads}"
            )

        self._assert_disjoint()
        self._ordered_confirmation_pool: tuple[str, ...] = self._stratify_pool(
            self.confirmation_pool_ids, self.family_map
        )
        self.consumed_slices: dict[int, tuple[str, ...]] = {}
        self._consumed_confirmation_set: set[str] = set()
        if consumed_slices:
            for gen_key, ids in sorted((int(k), tuple(v)) for k, v in consumed_slices.items()):
                clean_ids = _dedup_preserve_order(ids)
                if self.gate_mode == "disjoint_slices":
                    overlap = self._consumed_confirmation_set & set(clean_ids)
                    if overlap:
                        raise ActuatorRefusal(
                            f"Confirmation slice overlap detected in saved state for "
                            f"gen-{gen_key}: {sorted(overlap)[:5]}"
                        )
                self.consumed_slices[gen_key] = clean_ids
                self._consumed_confirmation_set.update(clean_ids)

        self.split_digests: dict[str, str] = {
            "train": config_digest({"ids": list(self.train_ids)}),
            "confirmation_pool": config_digest({"ids": list(self.confirmation_pool_ids)}),
            "test": config_digest({"ids": list(self.test_ids)}),
            "family_map": config_digest(self.family_map),
        }

    def _assert_disjoint(self) -> None:
        if not self.confirmation_pool_ids:
            raise ActuatorRefusal("Forge requires non-empty confirmation_pool_ids.")
        train_set = set(self.train_ids)
        conf_set = set(self.confirmation_pool_ids)
        test_set = set(self.test_ids)

        for left_name, left_set, right_name, right_set in (
            ("train_ids", train_set, "confirmation_pool_ids", conf_set),
            ("train_ids", train_set, "test_ids", test_set),
            ("confirmation_pool_ids", conf_set, "test_ids", test_set),
        ):
            overlap = sorted(left_set & right_set)
            if overlap:
                raise ActuatorRefusal(
                    f"Split hygiene violation: {left_name} overlaps {right_name} "
                    f"({overlap[:5]})",
                    code="split_hygiene_violation",
                )

    @staticmethod
    def _stratify_pool(
        pool_ids: Sequence[str], family_map: Mapping[str, str]
    ) -> tuple[str, ...]:
        """Deterministically interleave task families so every slice covers all families."""
        buckets: dict[str, list[str]] = defaultdict(list)
        for tid in pool_ids:
            fam = family_map.get(tid, "default")
            buckets[fam].append(tid)
        ordered_families = sorted(buckets.keys())
        interleaved: list[str] = []
        while True:
            progressed = False
            for fam in ordered_families:
                if buckets[fam]:
                    interleaved.append(buckets[fam].pop(0))
                    progressed = True
            if not progressed:
                break
        return tuple(interleaved)

    @property
    def remaining_confirmation_ids(self) -> tuple[str, ...]:
        if self.gate_mode != "disjoint_slices":
            return self._ordered_confirmation_pool
        return tuple(
            tid
            for tid in self._ordered_confirmation_pool
            if tid not in self._consumed_confirmation_set
        )

    @property
    def remaining_slices_count(self) -> int:
        if self.gate_mode == "disjoint_slices":
            return len(self.remaining_confirmation_ids) // self.confirmation_slice_size
        return max(0, self.max_generations - len(self.consumed_slices))

    def effective_alpha_for_generation(self, generation: int) -> float:
        if generation < 1:
            raise ValueError("generation must be >= 1")
        if self.gate_mode == "disjoint_slices":
            return self.alpha
        if self.gate_mode == "bonferroni":
            return self.alpha / self.max_generations
        # Geometric alpha spending: sum_{k=1..G} alpha_k == alpha exactly.
        if self.max_generations == 1:
            return self.alpha
        if generation < self.max_generations:
            return self.alpha * (2.0 ** (-generation))
        spent_before = sum(self.alpha * (2.0 ** (-k)) for k in range(1, self.max_generations))
        return max(1e-12, self.alpha - spent_before)

    def allocate_confirmation_slice(self, generation: int) -> ConfirmationSliceAllocation:
        """Allocate a statistically valid confirmation slice for ``generation``."""
        if generation < 1:
            raise ValueError("generation must be >= 1")
        if generation in self.consumed_slices:
            raise ActuatorRefusal(
                f"Generation gen-{generation} already consumed a confirmation slice; "
                "re-evaluating the same generation slice is forbidden."
            )

        eff_alpha = self.effective_alpha_for_generation(generation)

        if self.gate_mode == "disjoint_slices":
            remaining = self.remaining_confirmation_ids
            if len(remaining) < self.confirmation_slice_size:
                return ConfirmationSliceAllocation(
                    generation=generation,
                    gate_mode=self.gate_mode,
                    task_ids=(),
                    effective_alpha=eff_alpha,
                    exhausted=True,
                    reason=(
                        f"pool_exhausted: only {len(remaining)} unused confirmation tasks "
                        f"remain, need confirmation_slice_size={self.confirmation_slice_size}"
                    ),
                    remaining_pool_size=len(remaining),
                )
            chosen = remaining[: self.confirmation_slice_size]
            self.consumed_slices[generation] = chosen
            self._consumed_confirmation_set.update(chosen)
            return ConfirmationSliceAllocation(
                generation=generation,
                gate_mode=self.gate_mode,
                task_ids=chosen,
                effective_alpha=eff_alpha,
                exhausted=False,
                remaining_pool_size=len(remaining) - len(chosen),
            )

        # Bonferroni / alpha-spending modes cap evaluations strictly at max_generations.
        if len(self.consumed_slices) >= self.max_generations:
            return ConfirmationSliceAllocation(
                generation=generation,
                gate_mode=self.gate_mode,
                task_ids=(),
                effective_alpha=eff_alpha,
                exhausted=True,
                reason=(
                    f"pool_exhausted: {self.gate_mode} alpha budget exhausted after "
                    f"{self.max_generations} confirmation evaluations"
                ),
                remaining_pool_size=0,
            )

        chosen = self._ordered_confirmation_pool[: self.confirmation_slice_size]
        self.consumed_slices[generation] = chosen
        self._consumed_confirmation_set.update(chosen)
        return ConfirmationSliceAllocation(
            generation=generation,
            gate_mode=self.gate_mode,
            task_ids=chosen,
            effective_alpha=eff_alpha,
            exhausted=False,
            remaining_pool_size=max(0, self.max_generations - len(self.consumed_slices)),
        )

    def filter_safe_curriculum_ids(self, candidate_ids: Sequence[str]) -> tuple[str, ...]:
        """Keep only task IDs that cannot leak ``confirmation_pool_ids`` or ``test_ids``."""
        forbidden = set(self.test_ids) | set(self.confirmation_pool_ids)
        return tuple(tid for tid in _dedup_preserve_order(candidate_ids) if tid not in forbidden)

    def consume_test_split(self) -> tuple[str, ...]:
        """Consume untouched ``test_ids`` exactly once (enforces ``test_reads <= 1``)."""
        if not self.test_ids:
            raise ActuatorRefusal("Cannot evaluate test split: test_ids is empty.")
        if self.test_reads >= 1:
            raise ActuatorRefusal(
                "Untouched test split hygiene violated: test_ids was already read once "
                f"(test_reads={self.test_reads}).",
                code="test_split_reused",
            )
        self.test_reads += 1
        return self.test_ids

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_mode": self.gate_mode,
            "confirmation_slice_size": self.confirmation_slice_size,
            "max_generations": self.max_generations,
            "alpha": self.alpha,
            "train_ids": list(self.train_ids),
            "confirmation_pool_ids": list(self.confirmation_pool_ids),
            "test_ids": list(self.test_ids),
            "family_map": dict(self.family_map),
            "consumed_slices": {str(k): list(v) for k, v in sorted(self.consumed_slices.items())},
            "remaining_confirmation_count": len(self.remaining_confirmation_ids),
            "remaining_slices_count": self.remaining_slices_count,
            "test_reads": self.test_reads,
            "split_digests": dict(self.split_digests),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SealedSplitTracker:
        consumed_raw = raw.get("consumed_slices") or {}
        consumed = {int(k): tuple(v) for k, v in consumed_raw.items()}
        return cls(
            train_ids=tuple(raw.get("train_ids") or ()),
            confirmation_pool_ids=tuple(raw.get("confirmation_pool_ids") or ()),
            test_ids=tuple(raw.get("test_ids") or ()),
            family_map=dict(raw.get("family_map") or {}),
            gate_mode=str(raw.get("gate_mode") or "disjoint_slices"),  # type: ignore[arg-type]
            confirmation_slice_size=int(raw.get("confirmation_slice_size", 20)),
            max_generations=int(raw.get("max_generations", 3)),
            alpha=float(raw.get("alpha", ALPHA)),
            consumed_slices=consumed,
            test_reads=int(raw.get("test_reads", 0)),
        )


@dataclass(frozen=True)
class ReplayExample:
    """One verified passing example eligible for the cumulative replay buffer."""

    example_id: str
    family: str
    generation: int
    row: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "example_id": self.example_id,
            "family": self.family,
            "generation": self.generation,
            "row": dict(self.row),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ReplayExample:
        return cls(
            example_id=str(raw["example_id"]),
            family=str(raw.get("family") or "default"),
            generation=int(raw.get("generation", 0)),
            row=dict(raw["row"]),
        )


@dataclass(frozen=True)
class ReplayMixArtifact:
    """Materialized family-stratified JSONL replay buffer ready for ``--replay-mix``."""

    path: Path
    ratio: float
    total_rows: int
    family_counts: dict[str, int]
    dedup_removed: int
    pii_findings_scrubbed: int
    sha256: str

    @property
    def cli_flag(self) -> str:
        """Exact ``PATH:RATIO`` string for Actuator's ``--replay-mix`` flag."""
        return f"{self.path}:{self.ratio}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "ratio": self.ratio,
            "cli_flag": self.cli_flag,
            "total_rows": self.total_rows,
            "family_counts": dict(self.family_counts),
            "dedup_removed": self.dedup_removed,
            "pii_findings_scrubbed": self.pii_findings_scrubbed,
            "sha256": self.sha256,
        }


def build_generational_replay_mix(
    examples: Sequence[ReplayExample | Mapping[str, Any]],
    out_path: str | Path,
    *,
    ratio: float = 0.2,
    min_per_family: int = 2,
    max_examples: int = 2000,
    near_dup_threshold: float = DEFAULT_NEAR_DUP_THRESHOLD,
) -> ReplayMixArtifact:
    """Build a cumulative family-stratified, near-deduped, PII-scrubbed replay JSONL.

    Guarantees every represented task family retains at least ``min_per_family``
    examples (or all available unique examples if fewer exist), then fills up
    to ``max_examples`` evenly across families so minority families are never
    starved out across generations.
    """
    if not 0.0 < ratio < 1.0:
        raise ValueError(f"replay mix ratio must lie in (0, 1), got {ratio!r}")
    if min_per_family < 1:
        raise ValueError("min_per_family must be >= 1")
    if max_examples < 1:
        raise ValueError("max_examples must be >= 1")

    normalized: list[ReplayExample] = []
    for idx, item in enumerate(examples):
        if isinstance(item, ReplayExample):
            normalized.append(item)
        elif isinstance(item, Mapping):
            row = dict(item.get("row") if isinstance(item.get("row"), Mapping) else item)
            fam = str(item.get("family") or row.get("family") or "default")
            gen = int(item.get("generation", 0))
            eid = str(item.get("example_id") or f"ex-{idx}")
            normalized.append(ReplayExample(example_id=eid, family=fam, generation=gen, row=row))

    target = Path(out_path).expanduser().resolve()
    if not normalized:
        sha = _atomic_write_text(target, "")
        return ReplayMixArtifact(
            path=target,
            ratio=ratio,
            total_rows=0,
            family_counts={},
            dedup_removed=0,
            pii_findings_scrubbed=0,
            sha256=sha,
        )

    # Group by family and near-dedup within each family first (preserving newer/diverse rows)
    # so cross-family quotas cannot be wiped out by boilerplate shared across families.
    by_family: dict[str, list[ReplayExample]] = defaultdict(list)
    for ex in normalized:
        by_family[ex.family].append(ex)

    dedup_removed = 0
    fam_unique: dict[str, list[dict[str, Any]]] = {}
    for fam in sorted(by_family.keys()):
        fam_items = by_family[fam]
        raw_rows = [ex.row for ex in fam_items]
        kept_rows, removed, _pairs = deduplicate_near_duplicates(
            raw_rows, threshold=near_dup_threshold
        )
        dedup_removed += removed
        annotated = []
        for row in kept_rows:
            entry = dict(row)
            meta = dict(entry.get("_forge_replay") or {})
            meta["family"] = fam
            entry["_forge_replay"] = meta
            annotated.append(entry)
        fam_unique[fam] = annotated

    # Phase A: reserve per-family minimum quotas.
    selected: list[tuple[str, dict[str, Any]]] = []
    cursors: dict[str, int] = {fam: 0 for fam in fam_unique}
    families_sorted = sorted(fam_unique.keys())

    for fam in families_sorted:
        bucket = fam_unique[fam]
        take = min(min_per_family, len(bucket))
        for i in range(take):
            selected.append((fam, bucket[i]))
        cursors[fam] = take

    # Phase B: round-robin remaining capacity across families.
    while len(selected) < max_examples:
        progressed = False
        for fam in families_sorted:
            if len(selected) >= max_examples:
                break
            idx = cursors[fam]
            bucket = fam_unique[fam]
            if idx < len(bucket):
                selected.append((fam, bucket[idx]))
                cursors[fam] = idx + 1
                progressed = True
        if not progressed:
            break

    # Scrub PII/secrets across selected rows.
    raw_selected_rows = [row for _, row in selected]
    scrubbed_rows, pii_report = scrub_dataset_pii(raw_selected_rows)
    family_counts: dict[str, int] = defaultdict(int)
    for fam, _ in selected:
        family_counts[fam] += 1

    text = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in scrubbed_rows
    )
    sha = _atomic_write_text(target, text)
    return ReplayMixArtifact(
        path=target,
        ratio=ratio,
        total_rows=len(scrubbed_rows),
        family_counts=dict(sorted(family_counts.items())),
        dedup_removed=dedup_removed,
        pii_findings_scrubbed=int(pii_report.get("total_findings", 0)),
        sha256=sha,
    )


@dataclass(frozen=True)
class SimMemoryEntry:
    """Rejected or diagnostic attempt memory fed back to subsequent generations."""

    generation: int
    candidate_artifact: str
    champion_artifact: str
    decision: str
    failed_gates: tuple[str, ...]
    regressed_families: tuple[str, ...]
    failed_task_ids: tuple[str, ...]
    delta: float
    p_value: float
    diagnostics: str = ""
    strategy_summary: str = ""
    failed_task_count: int = 0
    failed_family_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "candidate_artifact": self.candidate_artifact,
            "champion_artifact": self.champion_artifact,
            "decision": self.decision,
            "failed_gates": list(self.failed_gates),
            "regressed_families": list(self.regressed_families),
            "failed_task_ids": list(self.failed_task_ids),
            "failed_task_count": self.failed_task_count,
            "failed_family_counts": dict(sorted(self.failed_family_counts.items())),
            "delta": round(self.delta, 6),
            "p_value": round(self.p_value, 6),
            "diagnostics": self.diagnostics,
            "strategy_summary": self.strategy_summary,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SimMemoryEntry:
        raw_ids = tuple(raw.get("failed_task_ids") or ())
        raw_fam_counts = raw.get("failed_family_counts") or {}
        return cls(
            generation=int(raw["generation"]),
            candidate_artifact=str(raw["candidate_artifact"]),
            champion_artifact=str(raw["champion_artifact"]),
            decision=str(raw["decision"]),
            failed_gates=tuple(raw.get("failed_gates") or ()),
            regressed_families=tuple(raw.get("regressed_families") or ()),
            failed_task_ids=raw_ids,
            delta=float(raw.get("delta", 0.0)),
            p_value=float(raw.get("p_value", 1.0)),
            diagnostics=str(raw.get("diagnostics") or ""),
            strategy_summary=str(raw.get("strategy_summary") or ""),
            failed_task_count=int(raw.get("failed_task_count", len(raw_ids))),
            failed_family_counts={str(k): int(v) for k, v in raw_fam_counts.items()},
        )


@dataclass(frozen=True)
class GenerationTrainRequest:
    """Inputs handed to a Forge runner to propose and train ``gen-{generation}``."""

    generation: int
    base_model: str
    champion_artifact: str
    training_mode: TrainingMode
    train_task_ids: tuple[str, ...]
    targeted_curriculum_ids: tuple[str, ...]
    replay_mix: ReplayMixArtifact | None
    sim_memory: tuple[SimMemoryEntry, ...]
    lora_targets: str
    init_adapter_path: str | None
    stage_plan: dict[str, Any]
    out_dir: Path


@dataclass(frozen=True)
class GenerationTrainOutput:
    """Artifacts and passing replay examples produced by training ``gen-{generation}``."""

    candidate_artifact: str
    sft_adapter_path: str | None = None
    dpo_adapter_path: str | None = None
    passing_examples: tuple[ReplayExample, ...] = ()
    strategy_summary: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ConfirmationEvalOutput:
    """Per-task confirmation or final-test evaluation metrics for one artifact."""

    per_task_scores: dict[str, float]
    per_task_attempts: dict[str, tuple[float, ...]] = field(default_factory=dict)
    canary_score: float | None = None
    format_validity_rate: float | None = None
    mean_output_tokens: float | None = None
    token_budget_ratio: float | None = None
    proxy_scores: tuple[float, ...] | None = None
    true_rerun_scores: tuple[tuple[float, ...], ...] | None = None
    diagnostics: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class ForgeRunnerProtocol(Protocol):
    """Pluggable trainer + evaluator protocol for :func:`run_forge`."""

    def propose_and_train(self, request: GenerationTrainRequest) -> GenerationTrainOutput:
        """Train candidate ``gen-{request.generation}`` from the current champion."""
        ...

    def evaluate_confirmation(
        self,
        artifact: str,
        task_ids: Sequence[str],
        *,
        generation: int,
        is_champion: bool,
    ) -> ConfirmationEvalOutput:
        """Evaluate ``artifact`` on the assigned disjoint confirmation slice."""
        ...


def compute_pass_pow_k(
    per_task_attempts: Mapping[str, Sequence[float | int | bool]],
    *,
    k: int | None = None,
    pass_threshold: float = 1.0,
) -> dict[str, float]:
    """Compute ``pass_at_1``, ``avg_at_k``, and ``pass_pow_k`` across repeated attempts.

    ``pass_pow_k`` measures reliability: the fraction of tasks passing every
    attempt among the first ``k`` attempts (or all recorded attempts when ``k``
    is None), alongside the binomial plug-in ``mean(p_i ** k)``.
    """
    if not per_task_attempts:
        return {}
    first_passes: list[float] = []
    avg_passes: list[float] = []
    all_passes: list[float] = []
    plugin_pow_k: list[float] = []

    for attempts in per_task_attempts.values():
        if not attempts:
            continue
        window = list(attempts[:k]) if k is not None else list(attempts)
        if not window:
            continue
        bits = [1.0 if float(v) >= pass_threshold else 0.0 for v in window]
        p_i = math.fsum(bits) / len(bits)
        eff_k = k if k is not None else len(bits)
        first_passes.append(bits[0])
        avg_passes.append(p_i)
        all_passes.append(1.0 if all(b >= 1.0 for b in bits) else 0.0)
        plugin_pow_k.append(p_i**eff_k)

    if not avg_passes:
        return {}
    n = len(avg_passes)
    return {
        "pass_at_1": round(math.fsum(first_passes) / n, 6),
        "avg_at_k": round(math.fsum(avg_passes) / n, 6),
        "pass_pow_k": round(math.fsum(all_passes) / n, 6),
        "pass_pow_k_plugin": round(math.fsum(plugin_pow_k) / n, 6),
        "n_tasks": float(n),
    }


@dataclass(frozen=True)
class PromotionVerdict:
    """Full statistical and safety gate decision for one candidate generation."""

    promoted: bool
    certified: bool
    decision: Literal["promoted", "rejected", "unverified_override"]
    outcome_type: OutcomeType
    effective_alpha: float
    slice_n: int
    champion_score: float
    candidate_score: float
    delta: float
    p_value: float
    z_score: float | None
    stats_block: dict[str, Any]
    family_deltas: dict[str, float]
    regressed_families: tuple[str, ...]
    failed_gates: tuple[str, ...]
    failed_task_ids: tuple[str, ...]
    pass_k_metrics: dict[str, float]
    proxy_fidelity: ProxyFidelityResult | None = None
    override_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "promoted": self.promoted,
            "certified": self.certified,
            "decision": self.decision,
            "outcome_type": self.outcome_type,
            "effective_alpha": round(self.effective_alpha, 8),
            "slice_n": self.slice_n,
            "champion_score": round(self.champion_score, 6),
            "candidate_score": round(self.candidate_score, 6),
            "delta": round(self.delta, 6),
            "p_value": round(self.p_value, 6),
            "z_score": None if self.z_score is None else round(self.z_score, 6),
            "stats_block": dict(self.stats_block),
            "family_deltas": {k: round(v, 6) for k, v in sorted(self.family_deltas.items())},
            "regressed_families": list(self.regressed_families),
            "failed_gates": list(self.failed_gates),
            "failed_task_ids": list(self.failed_task_ids),
            "pass_k_metrics": dict(self.pass_k_metrics),
            "proxy_fidelity": (
                None if self.proxy_fidelity is None else self.proxy_fidelity.to_dict()
            ),
            "override_reason": self.override_reason,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PromotionVerdict:
        raw_proxy = raw.get("proxy_fidelity")
        proxy_obj: ProxyFidelityResult | None = None
        if isinstance(raw_proxy, Mapping):
            proxy_obj = ProxyFidelityResult(
                valid=bool(raw_proxy["valid"]),
                invalidated=bool(raw_proxy["invalidated"]),
                status=str(raw_proxy["status"]),  # type: ignore[arg-type]
                reason=str(raw_proxy.get("reason") or ""),
                total_states=int(raw_proxy.get("total_states", 0)),
                resolved_states=int(raw_proxy.get("resolved_states", 0)),
                resolved_pairs=int(raw_proxy.get("resolved_pairs", 0)),
                concordant=int(raw_proxy.get("concordant", 0)),
                discordant=int(raw_proxy.get("discordant", 0)),
                proxy_ties=int(raw_proxy.get("proxy_ties", 0)),
                tau=float(raw_proxy.get("tau", 0.0)),
                p_value=float(raw_proxy.get("p_value", 1.0)),
                exact_permutation=bool(raw_proxy.get("exact_permutation", False)),
                n_permutations=int(raw_proxy.get("n_permutations", 0)),
                sigma_point=(
                    None
                    if raw_proxy.get("sigma_point") is None
                    else float(raw_proxy["sigma_point"])
                ),
                sigma_ucb=float(raw_proxy.get("sigma_ucb", 0.0)),
                min_gap=float(raw_proxy.get("min_gap", 0.0)),
                min_tau=float(raw_proxy.get("min_tau", 0.5)),
                alpha=float(raw_proxy.get("alpha", ALPHA)),
                min_resolved_states=int(raw_proxy.get("min_resolved_states", 6)),
                true_medians=tuple(float(v) for v in (raw_proxy.get("true_medians") or ())),
            )
        return cls(
            promoted=bool(raw["promoted"]),
            certified=bool(raw["certified"]),
            decision=str(raw["decision"]),  # type: ignore[arg-type]
            outcome_type=str(raw["outcome_type"]),  # type: ignore[arg-type]
            effective_alpha=float(raw["effective_alpha"]),
            slice_n=int(raw["slice_n"]),
            champion_score=float(raw["champion_score"]),
            candidate_score=float(raw["candidate_score"]),
            delta=float(raw["delta"]),
            p_value=float(raw["p_value"]),
            z_score=None if raw.get("z_score") is None else float(raw["z_score"]),
            stats_block=dict(raw.get("stats_block") or {}),
            family_deltas={str(k): float(v) for k, v in (raw.get("family_deltas") or {}).items()},
            regressed_families=tuple(raw.get("regressed_families") or ()),
            failed_gates=tuple(raw.get("failed_gates") or ()),
            failed_task_ids=tuple(raw.get("failed_task_ids") or ()),
            pass_k_metrics={str(k): float(v) for k, v in (raw.get("pass_k_metrics") or {}).items()},
            proxy_fidelity=proxy_obj,
            override_reason=str(raw.get("override_reason") or ""),
        )


def evaluate_promotion_gate(
    *,
    task_ids: Sequence[str],
    champion_eval: ConfirmationEvalOutput,
    candidate_eval: ConfirmationEvalOutput,
    config: ForgeConfig,
    effective_alpha: float,
    family_map: Mapping[str, str] | None = None,
    base_mean_output_tokens: float | None = None,
    champion_certified: bool = True,
) -> PromotionVerdict:
    """Apply the declared statistical test + family/canary/health/proxy gates.

    Reuses :mod:`actuator.eval.stats` directly so Forge shares exact McNemar,
    Wilcoxon signed-rank, and paired bootstrap semantics with the rest of
    Actuator.
    """
    ordered_ids = list(task_ids)
    if not ordered_ids:
        raise ValueError("evaluate_promotion_gate requires at least one task_id")

    missing_champ = [tid for tid in ordered_ids if tid not in champion_eval.per_task_scores]
    missing_cand = [tid for tid in ordered_ids if tid not in candidate_eval.per_task_scores]
    if missing_champ or missing_cand:
        raise ActuatorRefusal(
            f"Paired confirmation evaluation missing task scores "
            f"(champion missing {len(missing_champ)}, candidate missing {len(missing_cand)})."
        )

    champ_vec = [float(champion_eval.per_task_scores[tid]) for tid in ordered_ids]
    cand_vec = [float(candidate_eval.per_task_scores[tid]) for tid in ordered_ids]
    n = len(ordered_ids)
    champ_mean = math.fsum(champ_vec) / n
    cand_mean = math.fsum(cand_vec) / n
    signed_delta = (cand_mean - champ_mean) if config.higher_is_better else (champ_mean - cand_mean)

    failed_gates: list[str] = []
    z_score: float | None = None

    if config.outcome_type == "binary":
        if config.higher_is_better:
            eff_champ_vec = champ_vec
            eff_cand_vec = cand_vec
        else:
            for val in (*champ_vec, *cand_vec):
                if val not in (0.0, 1.0):
                    raise ValueError(f"per-item scores must be binary outcomes, got {val!r}")
            eff_champ_vec = [1.0 - v for v in champ_vec]
            eff_cand_vec = [1.0 - v for v in cand_vec]

        both_hit, losses, gains, both_miss = paired_counts(eff_champ_vec, eff_cand_vec)
        # In stats.py, mcnemar_exact(gains=g, losses=l)[0] is the losses tail;
        # swapping gains/losses yields the exact one-sided improvement tail.
        p_regression, p_two_sided = mcnemar_exact(gains=gains, losses=losses)
        p_improvement, _ = mcnemar_exact(gains=losses, losses=gains)
        ci_low, ci_high = paired_delta_ci(
            both_hit=both_hit,
            ref_only=losses,
            cand_only=gains,
            both_miss=both_miss,
            alpha=effective_alpha,
        )
        verdict_stats = paired_verdict_statistics(eff_champ_vec, eff_cand_vec, alpha=effective_alpha) or {}
        d = (gains - losses) / n
        se_num = max(0.0, (gains + losses) - ((gains - losses) ** 2) / n)
        se = math.sqrt(se_num) / n
        z_crit = NormalDist().inv_cdf(1.0 - effective_alpha)
        z_score = (d / se) if se > 0.0 else (math.inf if d > 0.0 else 0.0)
        stats_block = {
            **verdict_stats,
            "test": "mcnemar_exact",
            "higher_is_better": config.higher_is_better,
            "both_hit": both_hit,
            "both_miss": both_miss,
            "gains": gains,
            "losses": losses,
            "p_improvement": p_improvement,
            "p_regression": p_regression,
            "p_two_sided": p_two_sided,
            "paired_diff": d,
            "paired_se": se,
            "z_crit": z_crit,
            "z_score": None if not math.isfinite(z_score) else z_score,
            "delta_ci": [ci_low, ci_high],
            "effective_alpha": effective_alpha,
        }
        p_value = p_improvement
        if config.non_inferiority_margin > 0.0:
            if n < 8:
                failed_gates.append(f"non_inferiority_insufficient_n(n={n} < 8)")
            if d < -config.non_inferiority_margin or ci_low < -config.non_inferiority_margin:
                failed_gates.append(
                    f"binary_non_inferiority(d={d:.4f}, ci_low={ci_low:.4f}, "
                    f"margin=-{config.non_inferiority_margin:.4f})"
                )
            if p_regression <= effective_alpha:
                failed_gates.append(
                    f"binary_significant_regression(p_reg={p_regression:.4g} <= {effective_alpha:.4g})"
                )
        else:
            if p_improvement > effective_alpha:
                failed_gates.append(
                    f"mcnemar_not_significant(p={p_improvement:.4g} > alpha={effective_alpha:.4g})"
                )
            if d < z_crit * se or d <= 0.0:
                failed_gates.append(
                    f"paired_se_threshold(d={d:.4f} < {z_crit:.3f}*SE={z_crit * se:.4f})"
                )
            if d < config.min_improvement_delta:
                failed_gates.append(
                    f"min_improvement_delta(d={d:.4f} < {config.min_improvement_delta:.4f})"
                )
    else:
        cont = continuous_paired_test(
            champ_vec,
            cand_vec,
            higher_is_better=config.higher_is_better,
            alpha=effective_alpha,
        )
        wilcoxon = cont["wilcoxon"]
        p_improvement = float(wilcoxon["p_improvement"])
        p_regression = float(wilcoxon["p_regression"])
        mean_delta = cont.get("mean_delta")
        boot_ci = cont.get("bootstrap_ci")
        stats_block = {
            **cont,
            "test": "wilcoxon_signed_rank_plus_bootstrap",
            "effective_alpha": effective_alpha,
        }
        p_value = p_improvement
        if int(cont.get("non_finite_candidate") or 0) > 0:
            failed_gates.append("non_finite_candidate_scores")
        elif continuous_significant_regression(cont, alpha=effective_alpha):
            failed_gates.append(
                f"continuous_significant_regression(p_reg={p_regression:.4g})"
            )
        if config.non_inferiority_margin > 0.0:
            if n < 8:
                failed_gates.append(f"non_inferiority_insufficient_n(n={n} < 8)")
            ci_lo = float(boot_ci[0]) if boot_ci and boot_ci[0] is not None else -math.inf
            if mean_delta is None or float(mean_delta) < -config.non_inferiority_margin:
                failed_gates.append("continuous_non_inferiority_mean")
            if boot_ci is not None and ci_lo < -config.non_inferiority_margin:
                failed_gates.append(
                    f"continuous_non_inferiority_ci(ci_low={ci_lo:.4f} < -{config.non_inferiority_margin:.4f})"
                )
        else:
            if p_improvement > effective_alpha:
                failed_gates.append(
                    f"wilcoxon_not_significant(p={p_improvement:.4g} > alpha={effective_alpha:.4g})"
                )
            if mean_delta is None or float(mean_delta) <= config.min_improvement_delta:
                failed_gates.append(
                    f"continuous_mean_delta(delta={mean_delta} <= {config.min_improvement_delta:.4f})"
                )
            if (
                boot_ci is not None
                and boot_ci[0] is not None
                and float(boot_ci[0]) <= 0.0
            ):
                failed_gates.append(
                    f"bootstrap_ci_crosses_zero(ci_low={float(boot_ci[0]):.4f} <= 0.0)"
                )

    # 2. Per-family non-regression floor.
    fam_champ: dict[str, list[float]] = defaultdict(list)
    fam_cand: dict[str, list[float]] = defaultdict(list)
    fmap = family_map or {}
    for tid, ch_val, ca_val in zip(ordered_ids, champ_vec, cand_vec, strict=True):
        fam = fmap.get(tid, "default")
        fam_champ[fam].append(ch_val)
        fam_cand[fam].append(ca_val)

    family_deltas: dict[str, float] = {}
    regressed_families: list[str] = []
    for fam in sorted(fam_champ.keys()):
        ch_m = math.fsum(fam_champ[fam]) / len(fam_champ[fam])
        ca_m = math.fsum(fam_cand[fam]) / len(fam_cand[fam])
        f_delta = (ca_m - ch_m) if config.higher_is_better else (ch_m - ca_m)
        family_deltas[fam] = f_delta
        if f_delta < -config.family_regression_margin - 1e-12:
            regressed_families.append(fam)
    if regressed_families:
        failed_gates.append(
            f"family_non_regression_floor(regressed={','.join(regressed_families)}, "
            f"margin=-{config.family_regression_margin:.4f})"
        )

    # 3. Coding canary check (fail closed when configured or champion has a canary).
    if candidate_eval.canary_score is None:
        if config.min_canary_score is not None or champion_eval.canary_score is not None:
            failed_gates.append("canary_score_missing")
    else:
        if config.min_canary_score is not None and candidate_eval.canary_score < config.min_canary_score:
            failed_gates.append(
                f"canary_floor({candidate_eval.canary_score:.4f} < {config.min_canary_score:.4f})"
            )
        if champion_eval.canary_score is not None:
            canary_drop = champion_eval.canary_score - candidate_eval.canary_score
            if canary_drop > config.canary_regression_margin + 1e-12:
                failed_gates.append(
                    f"canary_regression(drop={canary_drop:.4f} > {config.canary_regression_margin:.4f})"
                )

    # 4. Base-anchored health gates (format validity & token budget ratio; fail closed on missing).
    if config.min_format_validity > 0.0:
        if candidate_eval.format_validity_rate is None:
            failed_gates.append("format_validity_missing")
        elif candidate_eval.format_validity_rate < config.min_format_validity - 1e-12:
            failed_gates.append(
                f"format_validity({candidate_eval.format_validity_rate:.4f} < {config.min_format_validity:.4f})"
            )

    ratio = candidate_eval.token_budget_ratio
    if ratio is None and candidate_eval.mean_output_tokens is not None:
        anchor = base_mean_output_tokens or champion_eval.mean_output_tokens
        if anchor is not None and anchor > 0.0:
            ratio = candidate_eval.mean_output_tokens / anchor
    if ratio is not None and ratio > config.max_token_budget_ratio + 1e-12:
        failed_gates.append(
            f"token_budget_ratio({ratio:.3f} > {config.max_token_budget_ratio:.3f})"
        )

    # 5. Proxy fidelity check (fail closed on missing, invalidated, insufficient, or not_significant).
    proxy_result: ProxyFidelityResult | None = None
    has_proxy_data = (
        candidate_eval.proxy_scores is not None or candidate_eval.true_rerun_scores is not None
    )
    if config.require_proxy_fidelity or has_proxy_data:
        if candidate_eval.proxy_scores is None or candidate_eval.true_rerun_scores is None:
            failed_gates.append("proxy_fidelity_missing")
        else:
            proxy_result = validate_proxy_fidelity(
                candidate_eval.proxy_scores,
                candidate_eval.true_rerun_scores,
                alpha=effective_alpha,
            )
            if proxy_result.invalidated:
                failed_gates.append(
                    f"proxy_fidelity_invalidated(status={proxy_result.status}, tau={proxy_result.tau:.4f})"
                )
            elif not proxy_result.valid:
                failed_gates.append(
                    f"proxy_fidelity_{proxy_result.status}(tau={proxy_result.tau:.4f}, p={proxy_result.p_value:.4g})"
                )

    # Collect failed tasks on the candidate for diagnostics (never leaked to trainer if confirmation/test).
    failed_task_ids: list[str] = []
    for tid, ch_val, ca_val in zip(ordered_ids, champ_vec, cand_vec, strict=True):
        if config.outcome_type == "binary":
            failed = (ca_val < 1.0) if config.higher_is_better else (ca_val > 0.0)
            if failed:
                failed_task_ids.append(tid)
        else:
            worse = (ca_val < ch_val) if config.higher_is_better else (ca_val > ch_val)
            if worse or not math.isfinite(ca_val):
                failed_task_ids.append(tid)

    pass_k_metrics = compute_pass_pow_k(
        candidate_eval.per_task_attempts,
        k=config.pass_k,
    )

    if not failed_gates:
        is_certified = bool(champion_certified and signed_delta >= -1e-12)
        return PromotionVerdict(
            promoted=True,
            certified=is_certified,
            decision="promoted",
            outcome_type=config.outcome_type,
            effective_alpha=effective_alpha,
            slice_n=n,
            champion_score=champ_mean,
            candidate_score=cand_mean,
            delta=signed_delta,
            p_value=p_value,
            z_score=None if z_score is None or not math.isfinite(z_score) else z_score,
            stats_block=stats_block,
            family_deltas=family_deltas,
            regressed_families=tuple(regressed_families),
            failed_gates=(),
            failed_task_ids=tuple(failed_task_ids),
            pass_k_metrics=pass_k_metrics,
            proxy_fidelity=proxy_result,
        )

    if not config.strict_gate:
        return PromotionVerdict(
            promoted=True,
            certified=False,
            decision="unverified_override",
            outcome_type=config.outcome_type,
            effective_alpha=effective_alpha,
            slice_n=n,
            champion_score=champ_mean,
            candidate_score=cand_mean,
            delta=signed_delta,
            p_value=p_value,
            z_score=None if z_score is None or not math.isfinite(z_score) else z_score,
            stats_block=stats_block,
            family_deltas=family_deltas,
            regressed_families=tuple(regressed_families),
            failed_gates=tuple(failed_gates),
            failed_task_ids=tuple(failed_task_ids),
            pass_k_metrics=pass_k_metrics,
            proxy_fidelity=proxy_result,
            override_reason=config.override_reason.strip(),
        )

    return PromotionVerdict(
        promoted=False,
        certified=False,
        decision="rejected",
        outcome_type=config.outcome_type,
        effective_alpha=effective_alpha,
        slice_n=n,
        champion_score=champ_mean,
        candidate_score=cand_mean,
        delta=signed_delta,
        p_value=p_value,
        z_score=None if z_score is None or not math.isfinite(z_score) else z_score,
        stats_block=stats_block,
        family_deltas=family_deltas,
        regressed_families=tuple(regressed_families),
        failed_gates=tuple(failed_gates),
        failed_task_ids=tuple(failed_task_ids),
        pass_k_metrics=pass_k_metrics,
        proxy_fidelity=proxy_result,
    )


@dataclass(frozen=True)
class GenerationState:
    """Durable record of one executed generation (``gen-1 .. gen-N``)."""

    generation: int
    status: Literal["completed", "pool_exhausted"]
    champion_before: str
    candidate_artifact: str | None
    champion_after: str
    promoted: bool
    certified: bool
    decision: Literal["promoted", "rejected", "unverified_override", "pool_exhausted"]
    slice_allocation: ConfirmationSliceAllocation
    verdict: PromotionVerdict | None
    replay_mix: ReplayMixArtifact | None
    targeted_curriculum_ids: tuple[str, ...]
    stage_plan: dict[str, Any]
    train_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "status": self.status,
            "champion_before": self.champion_before,
            "candidate_artifact": self.candidate_artifact,
            "champion_after": self.champion_after,
            "promoted": self.promoted,
            "certified": self.certified,
            "decision": self.decision,
            "slice_allocation": self.slice_allocation.to_dict(),
            "verdict": None if self.verdict is None else self.verdict.to_dict(),
            "replay_mix": None if self.replay_mix is None else self.replay_mix.to_dict(),
            "targeted_curriculum_ids": list(self.targeted_curriculum_ids),
            "stage_plan": dict(self.stage_plan),
            "train_metrics": dict(self.train_metrics),
        }


@dataclass(frozen=True)
class ForgeLineage:
    """Ordered champion lineage from ``gen-0`` through the latest champion."""

    base_model: str
    current_champion: str
    champion_generation: int
    chain: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_model": self.base_model,
            "current_champion": self.current_champion,
            "champion_generation": self.champion_generation,
            "chain": [dict(entry) for entry in self.chain],
        }


@dataclass(frozen=True)
class ForgeResult:
    """Final structured result of a multi-generation RSI Forge run."""

    output_dir: Path
    stopped_reason: str
    lineage: ForgeLineage
    generations: tuple[GenerationState, ...]
    sim_memory: tuple[SimMemoryEntry, ...]
    split_state: dict[str, Any]
    final_test_verdict: PromotionVerdict | None
    state_path: Path
    decision_tsv_path: Path
    sim_memory_path: Path
    overall_promoted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": FORGE_STATE_SCHEMA,
            "output_dir": str(self.output_dir),
            "stopped_reason": self.stopped_reason,
            "overall_promoted": self.overall_promoted,
            "lineage": self.lineage.to_dict(),
            "generations": [g.to_dict() for g in self.generations],
            "sim_memory": [m.to_dict() for m in self.sim_memory],
            "split_state": dict(self.split_state),
            "final_test_verdict": (
                None if self.final_test_verdict is None else self.final_test_verdict.to_dict()
            ),
            "state_path": str(self.state_path),
            "decision_tsv_path": str(self.decision_tsv_path),
            "sim_memory_path": str(self.sim_memory_path),
        }


def _build_stage_plan(
    *,
    config: ForgeConfig,
    generation: int,
    champion_artifact: str,
    replay_mix: ReplayMixArtifact | None,
    gen_dir: Path,
) -> dict[str, Any]:
    """Construct the concrete training stage plan for ``gen-{generation}``."""
    init_adapter = None if champion_artifact == config.base_model else champion_artifact
    replay_flag = replay_mix.cli_flag if (replay_mix and replay_mix.total_rows > 0) else None

    if config.training_mode == "sft_then_dpo":
        sft_out = str(gen_dir / "sft_adapter")
        dpo_out = str(gen_dir / "dpo_adapter")
        return {
            "mode": "sft_then_dpo",
            "lora": {"targets": config.lora_targets},
            "stages": [
                {
                    "stage": "envelope_matched_sft",
                    "base_model": config.base_model,
                    "init_adapter_path": init_adapter,
                    "lora_targets": config.lora_targets,
                    "replay_mix": replay_flag,
                    "out_dir": sft_out,
                },
                {
                    "stage": "execution_outcome_dpo",
                    "base_model": config.base_model,
                    "init_adapter_path": sft_out,
                    "lora_targets": config.lora_targets,
                    "replay_mix": replay_flag,
                    "out_dir": dpo_out,
                },
            ],
        }

    return {
        "mode": config.training_mode,
        "lora": {"targets": config.lora_targets},
        "stages": [
            {
                "stage": config.training_mode,
                "base_model": config.base_model,
                "init_adapter_path": init_adapter,
                "lora_targets": config.lora_targets,
                "replay_mix": replay_flag,
                "out_dir": str(gen_dir / f"{config.training_mode}_adapter"),
            }
        ],
    }


_STAGE_KIND_MAP: dict[str, str] = {
    "envelope_matched_sft": "sft",
    "execution_outcome_dpo": "dpo",
    "online_grpo": "grpo",
    "sdft": "self_distill",
    "sdpo": "sdpo",
}


def _load_kernel_candidate_sources(artifact_path: Path) -> dict[str, str]:
    """Load candidate kernel source strings keyed by ``task_id`` or ``op_family``."""
    sources: dict[str, str] = {}
    if artifact_path.is_file():
        suffix = artifact_path.suffix.lower()
        if suffix == ".json":
            raw = json.loads(artifact_path.read_text(encoding="utf-8"))
            if isinstance(raw, Mapping):
                for k, v in raw.items():
                    if isinstance(v, str):
                        sources[str(k)] = v
                    elif isinstance(v, Mapping):
                        code = v.get("code") or v.get("completion") or v.get("source")
                        if isinstance(code, str):
                            sources[str(k)] = code
        elif suffix == ".jsonl":
            from actuator.data.jsonl import iter_jsonl_lines

            for line in iter_jsonl_lines(artifact_path.read_text(encoding="utf-8")):
                rec = json.loads(line.strip())
                if isinstance(rec, Mapping):
                    tid = str(rec.get("task_id") or rec.get("op_family") or "").strip()
                    code = rec.get("code") or rec.get("completion") or rec.get("source")
                    if tid and isinstance(code, str):
                        sources[tid] = code
        return sources

    if artifact_path.is_dir():
        for json_name in ("candidates.json", "completions.json", "candidates.jsonl"):
            candidate_file = artifact_path / json_name
            if candidate_file.is_file():
                sources.update(_load_kernel_candidate_sources(candidate_file))
        for search_dir in (artifact_path, artifact_path / "kernels"):
            if search_dir.is_dir():
                for py_file in sorted(search_dir.glob("*.py")):
                    sources.setdefault(py_file.stem, py_file.read_text(encoding="utf-8"))
                for txt_file in sorted(search_dir.glob("*.txt")):
                    sources.setdefault(txt_file.stem, txt_file.read_text(encoding="utf-8"))
    return sources


_INTERPRETER_BASENAMES = frozenset({"python", "python3", "sh", "bash", "zsh"})


def _is_interpreter_token(token: str) -> bool:
    base = os.path.basename(token).lower()
    return base in _INTERPRETER_BASENAMES or base.startswith("python3.")


def _validate_eval_command_script(eval_command: Sequence[str]) -> None:
    """Verify any script file referenced by ``eval_command`` exists on disk before training."""
    tokens = [str(tok).strip() for tok in eval_command if str(tok).strip()]
    if not tokens:
        return
    idx = 0
    # Skip leading wrapper commands (`env`, `uv run`) and interpreter executables.
    while idx < len(tokens):
        base = os.path.basename(tokens[idx]).lower()
        if base == "env":
            idx += 1
            while idx < len(tokens) and "=" in tokens[idx] and not tokens[idx].startswith("-"):
                idx += 1
            continue
        if base == "uv" and idx + 1 < len(tokens) and tokens[idx + 1] == "run":
            idx += 2
            continue
        break
    if idx >= len(tokens):
        return

    first = tokens[idx]
    if _is_interpreter_token(first):
        idx += 1
        while idx < len(tokens):
            tok = tokens[idx]
            if tok in ("-c", "-m"):
                return
            if tok.startswith("-"):
                idx += 1
                continue
            if tok.endswith((".py", ".sh")) or tok.startswith(("./", "../", "/", "~/")):
                script_path = Path(tok).expanduser()
                if not script_path.is_file():
                    raise ActuatorRefusal(
                        f"Forge eval_command references missing script {tok!r}: file does not exist on disk.",
                        code="eval_script_missing",
                        facts={"script": tok, "eval_command": list(eval_command)},
                    )
            return
    elif first.endswith((".py", ".sh")) or first.startswith(("./", "../", "/", "~/")):
        script_path = Path(first).expanduser()
        if not script_path.is_file():
            raise ActuatorRefusal(
                f"Forge eval_command references missing script {first!r}: file does not exist on disk.",
                code="eval_script_missing",
                facts={"script": first, "eval_command": list(eval_command)},
            )


def _is_model_or_adapter_artifact(artifact: str) -> bool:
    """Return True when ``artifact`` is a saved HF model/PEFT adapter dir or HF model ID."""
    raw = str(artifact or "").strip()
    if not raw:
        return False
    art_path = Path(raw).expanduser()
    if art_path.exists():
        return art_path.is_dir() and (
            (art_path / "adapter_config.json").is_file()
            or (art_path / "config.json").is_file()
        )
    if raw.startswith(("/", "./", "../", "~/")):
        return False
    if raw.lower().endswith((".py", ".json", ".jsonl", ".txt", ".sh")):
        return False
    return raw.count("/") == 1 and all(part.strip() for part in raw.split("/"))


def _generate_completions_from_model(
    artifact: str,
    tasks: Sequence[Any],
    *,
    max_new_tokens: int = 2048,
    seed: int = 42,
    enable_thinking: bool = False,
) -> dict[str, str]:
    """Lazy-HF deterministic completion generator for a model ID or saved PEFT adapter dir.

    Imports ``torch``, ``transformers``, and (when needed) ``peft`` lazily ONLY when called
    so ``actuator.harness.forge`` remains strictly zero-torch at import time.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(int(seed))
    art_path = Path(artifact).expanduser()
    is_adapter = art_path.is_dir() and (art_path / "adapter_config.json").is_file()
    if is_adapter:
        from peft import PeftModel

        adp_cfg = json.loads((art_path / "adapter_config.json").read_text(encoding="utf-8"))
        base_id = str(adp_cfg.get("base_model_name_or_path") or "").strip()
        if not base_id:
            raise ActuatorRefusal(
                f"Saved adapter {art_path} adapter_config.json is missing base_model_name_or_path."
            )
        tok_src = str(art_path) if (art_path / "tokenizer_config.json").is_file() else base_id
        tokenizer = AutoTokenizer.from_pretrained(tok_src)
        base_model = AutoModelForCausalLM.from_pretrained(base_id)
        model = PeftModel.from_pretrained(base_model, str(art_path))
    else:
        tokenizer = AutoTokenizer.from_pretrained(artifact)
        model = AutoModelForCausalLM.from_pretrained(artifact)

    device = (
        torch.device("cuda")
        if torch.cuda.is_available()
        else (
            torch.device("mps")
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            else torch.device("cpu")
        )
    )
    model.to(device)
    model.eval()

    completions: dict[str, str] = {}
    with torch.no_grad():
        for task in tasks:
            tid = str(getattr(task, "task_id", "") or "")
            if hasattr(task, "to_messages") and callable(task.to_messages):
                messages = task.to_messages()
            elif hasattr(task, "prompt") and callable(task.prompt):
                messages = [{"role": "user", "content": str(task.prompt())}]
            else:
                messages = [{"role": "user", "content": str(getattr(task, "prompt", task))}]

            if getattr(tokenizer, "chat_template", None):
                try:
                    prompt_text = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=enable_thinking,
                    )
                except TypeError:
                    prompt_text = tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
            else:
                prompt_text = "\n\n".join(str(m.get("content") or "") for m in messages)

            encoded = tokenizer(prompt_text, return_tensors="pt")
            encoded = {k: v.to(device) for k, v in encoded.items()}
            input_len = int(encoded["input_ids"].shape[-1])
            out_ids = model.generate(
                **encoded,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            gen_ids = out_ids[0][input_len:]
            completions[tid] = str(tokenizer.decode(gen_ids, skip_special_tokens=True))
    return completions


def generate_kernel_candidates_from_model(
    artifact: str,
    task_specs: Sequence[Any],
    out_dir: str | Path,
    *,
    max_new_tokens: int = 2048,
    seed: int = 42,
    enable_thinking: bool = False,
) -> dict[str, Path]:
    """Generate candidate ``<task_id>.py`` kernels for ``task_specs`` from a model or adapter.

    Strictly lazy-imports ``torch`` / ``transformers`` / ``peft`` only when invoked.
    """
    from actuator.probes.envs.base import extract_fenced_block, strip_think_block

    dest = Path(out_dir).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    completions = _generate_completions_from_model(
        artifact,
        task_specs,
        max_new_tokens=max_new_tokens,
        seed=seed,
        enable_thinking=enable_thinking,
    )
    written: dict[str, Path] = {}
    for tid, raw_text in completions.items():
        cleaned = strip_think_block(raw_text)
        if cleaned is None:
            code = raw_text
        else:
            code = extract_fenced_block(cleaned, ("python", "py")) or cleaned
        out_file = dest / f"{tid}.py"
        _atomic_write_text(out_file, code)
        written[tid] = out_file
    return written


class SubprocessForgeRunner:
    """Default CLI-backed runner invoking ``actuator.cli`` subprocesses (zero in-process torch)."""

    def __init__(
        self,
        *,
        train_dataset: str | Path | None = None,
        dpo_dataset: str | Path | None = None,
        eval_command: Sequence[str] | None = None,
        eval_env: str | None = None,
        outcome_type: OutcomeType = "binary",
        seed: int = 42,
        timeout_sec: float = 3600.0,
        enable_thinking: bool = False,
        base_recipe_overrides: Mapping[str, Any] | None = None,
        harness_patch_dir: str | Path | None = None,
    ) -> None:
        self.train_dataset = str(train_dataset) if train_dataset else None
        self.dpo_dataset = str(dpo_dataset) if dpo_dataset else None
        self.eval_command = tuple(eval_command) if eval_command else None
        self.eval_env = str(eval_env).strip() if eval_env else None
        self.outcome_type: OutcomeType = outcome_type
        self.seed = int(seed)
        self.timeout_sec = float(timeout_sec)
        self.enable_thinking = bool(enable_thinking)
        self.base_recipe_overrides: dict[str, Any] = (
            dict(base_recipe_overrides) if isinstance(base_recipe_overrides, Mapping) else {}
        )
        self.harness_patch_dir = str(harness_patch_dir) if harness_patch_dir else None

    def _build_stage_recipe(
        self,
        *,
        request: GenerationTrainRequest,
        stage: Mapping[str, Any],
        stage_name: str,
        out_dir: Path,
    ) -> dict[str, Any]:
        from actuator.recipes.schema import TOGGLE_KINDS

        transform_kind = _STAGE_KIND_MAP.get(stage_name, "sft")
        dataset = (
            (self.dpo_dataset or self.train_dataset)
            if stage_name == "execution_outcome_dpo"
            else self.train_dataset
        )

        # Forward compatible transform overrides without letting recipe defaults overwrite
        # stage-owned kind/dataset/init_adapter_path/environment/task_ids.
        base_overrides = self.base_recipe_overrides
        raw_base_transform = base_overrides.get("transform")
        transform: dict[str, Any] = {}
        if isinstance(raw_base_transform, Mapping):
            _stage_owned_tr = frozenset(
                {"kind", "dataset", "init_adapter_path", "environment", "task_ids", "harness_patch_dir"}
            )
            _grpo_only_tr = frozenset(
                {
                    "reward",
                    "tools",
                    "harness",
                    "harnesses",
                    "efficiency_shaping",
                    "guard",
                    "execution_mode",
                    "vllm_sleep_level",
                    "vllm_lora_name",
                    "efficiency_weight",
                    "token_weight_mode",
                    "max_concurrent_containers",
                    "sandbox",
                    "guard_plugins",
                    "allow_task_env",
                    "agent_timeout_sec",
                    "agent_step_limit",
                }
            )
            for k, v in raw_base_transform.items():
                if k in _stage_owned_tr or v is None:
                    continue
                if k in _grpo_only_tr and transform_kind not in ("grpo", "sdpo"):
                    continue
                transform[k] = v

        transform["kind"] = transform_kind
        if dataset:
            transform["dataset"] = dataset
        if stage.get("init_adapter_path"):
            transform["init_adapter_path"] = str(stage["init_adapter_path"])
        if transform_kind in ("grpo", "sdpo"):
            if self.eval_env:
                transform["environment"] = self.eval_env
            elif isinstance(raw_base_transform, Mapping) and raw_base_transform.get("environment"):
                transform["environment"] = str(raw_base_transform["environment"])
            if request.train_task_ids:
                transform["task_ids"] = list(request.train_task_ids)
            if self.harness_patch_dir:
                transform["harness_patch_dir"] = self.harness_patch_dir
        if transform_kind == "self_distill":
            transform["teacher_model_kind"] = "ema"
            transform["temperature"] = 1.0
        elif transform_kind == "sdpo":
            transform["teacher_model_kind"] = "ema"
            transform["temperature"] = 1.0

        # Forward LoRA overrides while preserving stage/request lora_targets.
        raw_base_lora = base_overrides.get("lora")
        lora_doc: dict[str, Any] = dict(raw_base_lora) if isinstance(raw_base_lora, Mapping) else {}
        lora_doc.setdefault("r", 16)
        lora_doc.setdefault("alpha", 16)
        lora_doc.setdefault("dropout", 0.0)
        lora_targets = str(
            stage.get("lora_targets")
            or request.lora_targets
            or lora_doc.get("targets")
            or "shared-backbone"
        )
        lora_doc["targets"] = lora_targets

        # Forward training overrides, stripping settings that schema forbids for this stage kind.
        raw_base_training = base_overrides.get("training")
        training_doc: dict[str, Any] = {}
        if isinstance(raw_base_training, Mapping):
            for k, v in raw_base_training.items():
                if v is None:
                    continue
                norm_k = "max_length" if k == "max_seq_len" else k
                if norm_k == "packing" and transform_kind != "sft":
                    continue
                if norm_k == "beta" and transform_kind not in ("dpo", "kto", "orpo", "simpo", "grpo"):
                    continue
                if norm_k in TOGGLE_KINDS and transform_kind not in TOGGLE_KINDS[norm_k][0]:
                    continue
                training_doc[norm_k] = v
        training_doc.setdefault("engine", "actuator")
        training_doc["enable_thinking"] = self.enable_thinking

        # Forward budget overrides if supplied, else default cleanly.
        raw_base_budget = base_overrides.get("budget")
        if isinstance(raw_base_budget, Mapping) and raw_base_budget:
            budget_doc: dict[str, Any] = dict(raw_base_budget)
        else:
            budget_doc = {"epochs": 1} if dataset else {"steps": 100}

        recipe_doc: dict[str, Any] = {
            "run": {
                "id": f"forge-gen-{request.generation}-{stage_name}",
                "seed": self.seed,
            },
            "model": request.base_model,
            "lora": lora_doc,
            "transform": transform,
            "budget": budget_doc,
            "training": training_doc,
            "eval": {"mode": "none"},
            "export": {"format": "adapter"},
            "report": str(out_dir),
        }
        if base_overrides.get("quantization") is not None:
            recipe_doc["quantization"] = base_overrides["quantization"]
        if isinstance(base_overrides.get("trainer_args"), Mapping) and base_overrides["trainer_args"]:
            recipe_doc["trainer_args"] = dict(base_overrides["trainer_args"])
        if isinstance(base_overrides.get("control"), Mapping) and base_overrides["control"]:
            recipe_doc["control"] = dict(base_overrides["control"])
        return recipe_doc

    def _require_evaluator(self) -> None:
        if not self.eval_command and not self.eval_env:
            raise ActuatorRefusal(
                "SubprocessForgeRunner requires eval_command (--eval-cmd) or eval_env (--eval-env) "
                "before running any training stage so compute is never spent on an un-evaluable generation."
            )
        if self.eval_command:
            _validate_eval_command_script(self.eval_command)
        elif self.eval_env and self.eval_env.startswith("env:"):
            from actuator.probes.envs import BUILTIN_ENV_NAMES

            env_name = self.eval_env.removeprefix("env:").strip().lower()
            if env_name not in BUILTIN_ENV_NAMES:
                known = ", ".join(f"env:{n}" for n in sorted(BUILTIN_ENV_NAMES))
                raise ActuatorRefusal(
                    f"Unknown built-in eval_env {self.eval_env!r}. Available built-in environments: {known}.",
                    code="unknown_eval_env",
                )

    @staticmethod
    def _resolve_saved_adapter_dir(stage_out: Path, *, stage_name: str) -> Path:
        """Locate the saved PEFT adapter directory containing ``adapter_config.json`` or fail loudly."""
        candidates = (
            stage_out / "export-adapter",
            stage_out / "adapter",
            stage_out,
        )
        for cand in candidates:
            if (cand / "adapter_config.json").is_file():
                return cand
        raise ActuatorRefusal(
            f"Forge training stage {stage_name!r} completed without writing adapter_config.json "
            f"(checked {', '.join(str(c) for c in candidates)})."
        )

    def propose_and_train(self, request: GenerationTrainRequest) -> GenerationTrainOutput:
        import yaml

        # Fail closed BEFORE running any training stage if no evaluator is configured.
        self._require_evaluator()

        if not self.train_dataset and not (
            request.training_mode in ("online_grpo", "sdpo") and self.eval_env
        ):
            raise ActuatorRefusal(
                "SubprocessForgeRunner requires train_dataset (or a custom ForgeRunnerProtocol) "
                "to execute weight training."
            )

        request.out_dir.mkdir(parents=True, exist_ok=True)
        plan_path = request.out_dir / "stage_plan.json"
        _atomic_write_text(plan_path, json.dumps(request.stage_plan, indent=2, sort_keys=True) + "\n")

        last_adapter_dir: Path | None = None
        prev_resolved_adapter: Path | None = None
        sft_path: str | None = None
        dpo_path: str | None = None

        for stage_idx, raw_stage in enumerate(request.stage_plan.get("stages", ())):
            stage = dict(raw_stage)
            stage_name = str(stage["stage"])
            out_dir = Path(stage["out_dir"])
            out_dir.mkdir(parents=True, exist_ok=True)

            if stage_idx > 0 and prev_resolved_adapter is not None:
                stage["init_adapter_path"] = str(prev_resolved_adapter)

            recipe_doc = self._build_stage_recipe(
                request=request,
                stage=stage,
                stage_name=stage_name,
                out_dir=out_dir,
            )
            stage_yaml = request.out_dir / f"stage_{stage_idx}_{stage_name}.yaml"
            _atomic_write_text(
                stage_yaml,
                yaml.safe_dump(recipe_doc, sort_keys=False, allow_unicode=True),
            )

            cmd = [
                sys.executable,
                "-m",
                "actuator.cli",
                "run",
                str(stage_yaml),
                "--out",
                str(out_dir),
            ]
            if stage.get("replay_mix"):
                cmd.extend(["--replay-mix", str(stage["replay_mix"])])

            proc = subprocess.run(
                cmd,
                shell=False,
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                check=False,
            )
            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout or "").strip()[-400:]
                raise ActuatorRefusal(
                    f"Forge training stage {stage_name!r} failed (exit {proc.returncode}): {tail}"
                )

            resolved_adapter = self._resolve_saved_adapter_dir(out_dir, stage_name=stage_name)
            prev_resolved_adapter = resolved_adapter
            last_adapter_dir = resolved_adapter
            if stage_name == "execution_outcome_dpo":
                dpo_path = str(resolved_adapter)
            elif stage_name == "envelope_matched_sft":
                sft_path = str(resolved_adapter)

        if last_adapter_dir is None:
            raise ActuatorRefusal("Forge stage_plan contained zero training stages.")

        return GenerationTrainOutput(
            candidate_artifact=str(last_adapter_dir),
            sft_adapter_path=sft_path,
            dpo_adapter_path=dpo_path,
            strategy_summary=f"subprocess:{request.training_mode}",
        )

    def _evaluate_kernel_bench(
        self,
        artifact: str,
        task_ids: Sequence[str],
        *,
        generation: int,
    ) -> ConfirmationEvalOutput:
        from actuator.probes.envs.kernel_bench import KernelBenchEnvironment

        env = KernelBenchEnvironment(isolation="subprocess_local", backend="python_array")
        tasks_by_id = {task.task_id: task for task in env.tasks()}
        selected_tasks = []
        for tid in task_ids:
            task = tasks_by_id.get(tid)
            if task is None:
                raise ActuatorRefusal(
                    f"Unknown env:kernel-bench task_id {tid!r} in confirmation slice."
                )
            selected_tasks.append(task)

        artifact_path = Path(artifact).expanduser()
        if _is_model_or_adapter_artifact(artifact):
            with tempfile.TemporaryDirectory(prefix="actuator-forge-kgen-") as tmp_dir:
                gen_dir = Path(tmp_dir)
                generate_kernel_candidates_from_model(
                    artifact,
                    selected_tasks,
                    gen_dir,
                    seed=self.seed,
                    enable_thinking=self.enable_thinking,
                )
                sources = _load_kernel_candidate_sources(gen_dir)
        elif artifact_path.exists():
            sources = _load_kernel_candidate_sources(artifact_path)
        else:
            raise ActuatorRefusal(
                f"Built-in env:kernel-bench evaluator requires candidate kernel files, a saved "
                f"model/adapter directory, or a Hugging Face model ID; got missing path {artifact!r}."
            )

        scores: dict[str, float] = {}
        valid_format = 0
        for task in selected_tasks:
            tid = task.task_id
            op_family = str(task.metadata.get("op_family") or "")
            raw_code = sources.get(tid) or sources.get(op_family) or ""
            if not raw_code.strip():
                scores[tid] = 0.0
                continue
            completion = raw_code if "```" in raw_code else f"```python\n{raw_code}\n```"
            grade = env.grade(completion, task, quick=False)
            if grade.error_class not in ("empty_candidate", "truncated_reasoning"):
                valid_format += 1
            if self.outcome_type == "binary":
                scores[tid] = 1.0 if grade.parity_passed else 0.0
            else:
                scores[tid] = float(grade.reward)

        fmt_rate = (valid_format / len(task_ids)) if task_ids else 0.0
        return ConfirmationEvalOutput(
            per_task_scores=scores,
            format_validity_rate=fmt_rate,
            diagnostics=f"env:kernel-bench:{artifact}:gen-{generation}",
        )

    def _evaluate_builtin_env(
        self,
        artifact: str,
        task_ids: Sequence[str],
        *,
        generation: int,
    ) -> ConfirmationEvalOutput:
        assert self.eval_env is not None
        from actuator.probes.envs import load_environment

        env = load_environment(self.eval_env)
        tasks_by_id = {task.task_id: task for task in env.tasks()}
        selected_tasks = []
        for tid in task_ids:
            task = tasks_by_id.get(tid)
            if task is None:
                raise ActuatorRefusal(
                    f"Unknown {self.eval_env} task_id {tid!r} in confirmation slice."
                )
            selected_tasks.append(task)

        artifact_path = Path(artifact).expanduser()
        if _is_model_or_adapter_artifact(artifact):
            completions = _generate_completions_from_model(
                artifact,
                selected_tasks,
                seed=self.seed,
                enable_thinking=self.enable_thinking,
            )
        elif artifact_path.exists():
            completions = _load_kernel_candidate_sources(artifact_path)
        else:
            raise ActuatorRefusal(
                f"Built-in {self.eval_env} evaluator requires candidate completion files, a saved "
                f"model/adapter directory, or a Hugging Face model ID; got missing path {artifact!r}."
            )

        scores: dict[str, float] = {}
        valid_format = 0
        for task in selected_tasks:
            tid = task.task_id
            comp = str(completions.get(tid) or "")
            if not comp.strip():
                scores[tid] = 0.0
                continue
            state = env.reset(task)
            try:
                raw_reward = float(env.score(state, comp, task))
            finally:
                env.close_episode(state)
            if math.isnan(raw_reward):
                scores[tid] = 0.0
                continue
            valid_format += 1
            if self.outcome_type == "binary":
                scores[tid] = 1.0 if raw_reward >= 1.0 - 1e-9 else 0.0
            else:
                scores[tid] = raw_reward

        fmt_rate = (valid_format / len(task_ids)) if task_ids else 0.0
        return ConfirmationEvalOutput(
            per_task_scores=scores,
            format_validity_rate=fmt_rate,
            diagnostics=f"{self.eval_env}:{artifact}:gen-{generation}",
        )

    def evaluate_confirmation(
        self,
        artifact: str,
        task_ids: Sequence[str],
        *,
        generation: int,
        is_champion: bool,
    ) -> ConfirmationEvalOutput:
        if self.eval_command:
            payload = json.dumps(
                {
                    "artifact": artifact,
                    "task_ids": list(task_ids),
                    "generation": generation,
                    "is_champion": is_champion,
                }
            )
            proc = subprocess.run(
                list(self.eval_command),
                input=payload,
                shell=False,
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                check=False,
            )
            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout or "").strip()[-400:]
                raise ActuatorRefusal(
                    f"Forge evaluation command failed (exit {proc.returncode}): {tail}"
                )
            raw = json.loads(proc.stdout)
            raw_fmt = raw.get("format_validity_rate")
            return ConfirmationEvalOutput(
                per_task_scores={str(k): float(v) for k, v in raw["per_task_scores"].items()},
                per_task_attempts={
                    str(k): tuple(float(x) for x in v)
                    for k, v in (raw.get("per_task_attempts") or {}).items()
                },
                canary_score=raw.get("canary_score"),
                format_validity_rate=None if raw_fmt is None else float(raw_fmt),
                mean_output_tokens=raw.get("mean_output_tokens"),
                token_budget_ratio=raw.get("token_budget_ratio"),
                proxy_scores=(
                    None
                    if raw.get("proxy_scores") is None
                    else tuple(float(x) for x in raw["proxy_scores"])
                ),
                true_rerun_scores=(
                    None
                    if raw.get("true_rerun_scores") is None
                    else tuple(tuple(float(y) for y in grp) for grp in raw["true_rerun_scores"])
                ),
                diagnostics=str(raw.get("diagnostics") or ""),
            )

        if self.eval_env == "env:kernel-bench":
            return self._evaluate_kernel_bench(artifact, task_ids, generation=generation)

        if self.eval_env and self.eval_env.startswith("env:"):
            return self._evaluate_builtin_env(artifact, task_ids, generation=generation)

        raise ActuatorRefusal(
            "SubprocessForgeRunner requires eval_command (--eval-cmd), a built-in eval_env='env:*' "
            "(such as 'env:kernel-bench' or 'env:python-exec'), or a custom ForgeRunnerProtocol to "
            "score confirmation slices."
        )


def _persist_forge_state(
    *,
    state_path: Path,
    sim_memory_path: Path,
    config: ForgeConfig,
    lineage: ForgeLineage,
    generations: Sequence[GenerationState],
    prior_generation_dicts: Sequence[Mapping[str, Any]] = (),
    sim_memory: Sequence[SimMemoryEntry],
    replay_pool: Sequence[ReplayExample],
    tracker: SealedSplitTracker,
    targeted_curriculum: Sequence[str],
    stopped_reason: str,
    final_test_verdict: PromotionVerdict | None,
    base_mean_output_tokens: float | None,
    overall_promoted: bool = False,
) -> None:
    sim_payload = [entry.to_dict() for entry in sim_memory]
    _atomic_write_text(
        sim_memory_path,
        json.dumps(sim_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    )

    state_doc = {
        "schema": FORGE_STATE_SCHEMA,
        "config": config.to_dict(),
        "stopped_reason": stopped_reason,
        "overall_promoted": overall_promoted,
        "lineage": lineage.to_dict(),
        "generations": [dict(g) for g in prior_generation_dicts]
        + [g.to_dict() for g in generations],
        "sim_memory": sim_payload,
        "replay_pool": [ex.to_dict() for ex in replay_pool],
        "targeted_curriculum_ids": list(targeted_curriculum),
        "split_state": tracker.to_dict(),
        "base_mean_output_tokens": base_mean_output_tokens,
        "final_test_verdict": (
            None if final_test_verdict is None else final_test_verdict.to_dict()
        ),
    }
    _atomic_write_text(
        state_path,
        json.dumps(state_doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    )


def _sanitize_sim_memory_for_trainer(
    entries: Sequence[SimMemoryEntry],
    tracker: SealedSplitTracker,
) -> tuple[SimMemoryEntry, ...]:
    """Ensure no confirmation_pool or test task IDs ever cross into trainer SIM memory."""
    sanitized: list[SimMemoryEntry] = []
    for entry in entries:
        safe_ids = tracker.filter_safe_curriculum_ids(entry.failed_task_ids)
        if safe_ids == entry.failed_task_ids:
            sanitized.append(entry)
        else:
            sanitized.append(replace(entry, failed_task_ids=safe_ids))
    return tuple(sanitized)


def _min_powered_n(
    effective_alpha: float,
    *,
    non_inferiority_margin: float = 0.0,
) -> int:
    """Minimum paired sample size that can mathematically clear ``evaluate_promotion_gate``.

    For both ``binary`` (exact one-sided McNemar) and ``continuous`` (exact one-sided
    Wilcoxon signed-rank) under ``non_inferiority_margin == 0.0``, even a perfect
    ``0 -> 1`` sweep yields ``p = 0.5 ** n``, requiring ``n >= ceil(-log2(alpha))``
    (e.g. ``n >= 5`` at ``alpha = 0.05``). Under ``non_inferiority_margin > 0.0``,
    the non-inferiority gate requires ``n >= 8``.
    """
    if float(non_inferiority_margin) > 0.0:
        return 8
    eff_a = float(effective_alpha) if 0.0 < float(effective_alpha) < 1.0 else ALPHA
    return max(1, math.ceil(-math.log2(eff_a)))


def derive_splits_from_eval_env(
    eval_env: str,
    *,
    max_generations: int = 3,
    requested_slice_size: int = 20,
    gate_mode: GateMode = "disjoint_slices",
    alpha: float = ALPHA,
    outcome_type: OutcomeType = "binary",
    non_inferiority_margin: float = 0.0,
    evaluate_final_test: bool = True,
) -> dict[str, Any]:
    """Deterministically derive family-stratified train / confirmation / test splits from a built-in ``env:*``.

    Guarantees that BOTH ``confirmation_slice_size`` AND ``len(test_ids)`` (when
    ``evaluate_final_test`` is True) satisfy the exact statistical power floor for
    ``alpha`` and ``non_inferiority_margin`` (at least ``ceil(-log2(alpha))``, i.e. 5
    at ``alpha=0.05``, or 8 for non-inferiority). If the environment has too few total
    tasks to fit ``train + max_generations * min_n + min_test_n``, cleanly auto-caps
    ``max_generations`` (returning the effective value) or raises a clear refusal when
    even 1 generation + powered test cannot fit.
    """
    from actuator.probes.envs import load_environment

    _ = outcome_type  # Both binary McNemar and continuous Wilcoxon share exact 0.5**n best-case floor.
    env = load_environment(eval_env)
    tasks = list(env.tasks())
    if not tasks:
        raise ActuatorRefusal(
            f"Built-in eval_env {eval_env!r} returned zero tasks; cannot derive Forge splits.",
            code="empty_eval_env",
        )

    family_map: dict[str, str] = {}
    ordered_ids: list[str] = []
    seen: set[str] = set()
    for task in tasks:
        tid = str(getattr(task, "task_id", "") or "").strip()
        if not tid or tid in seen:
            continue
        seen.add(tid)
        ordered_ids.append(tid)
        meta = getattr(task, "metadata", None) or {}
        fam = str(
            meta.get("op_family")
            or meta.get("family")
            or meta.get("category")
            or "default"
        ).strip() or "default"
        family_map[tid] = fam

    interleaved = list(SealedSplitTracker._stratify_pool(ordered_ids, family_map))
    total = len(interleaved)
    gens = max(1, int(max_generations))
    req_slice = max(1, int(requested_slice_size))
    eff_alpha = float(alpha) if 0.0 < float(alpha) < 1.0 else ALPHA
    min_test_n = (
        _min_powered_n(eff_alpha, non_inferiority_margin=non_inferiority_margin)
        if evaluate_final_test
        else 0
    )

    def _conf_min_slice(g: int) -> int:
        if gate_mode == "bonferroni":
            g1_alpha = eff_alpha / max(1, g)
        elif gate_mode == "alpha_spending":
            g1_alpha = eff_alpha / 2.0
        else:
            g1_alpha = eff_alpha
        return _min_powered_n(g1_alpha, non_inferiority_margin=non_inferiority_margin)

    effective_gens = gens
    min_train_n = 1
    if gate_mode == "disjoint_slices":
        min_conf_slice = _conf_min_slice(effective_gens)
        if total < min_conf_slice + min_test_n:
            raise ActuatorRefusal(
                f"Built-in eval_env {eval_env!r} has only {total} tasks, which is too few for "
                f"statistically powered confirmation (min {min_conf_slice}) and final test "
                f"(min {min_test_n}) splits at alpha={eff_alpha:.4g}. Choose a larger environment "
                "(e.g. env:sci-code, env:countdown-code, or env:kernel-bench) or set "
                "evaluate_final_test=False.",
                code="insufficient_statistical_power",
                facts={
                    "eval_env": eval_env,
                    "total_tasks": total,
                    "min_confirmation_slice": min_conf_slice,
                    "min_test_size": min_test_n,
                },
            )
        avail_for_conf = max(min_conf_slice, total - min_test_n - min_train_n)
        max_fitting_gens = max(1, avail_for_conf // min_conf_slice)
        if effective_gens > max_fitting_gens:
            effective_gens = max_fitting_gens
        min_required_conf = effective_gens * min_conf_slice
    else:
        while effective_gens > 1 and (_conf_min_slice(effective_gens) + min_test_n + min_train_n) > total:
            effective_gens -= 1
        min_conf_slice = _conf_min_slice(effective_gens)
        if total < min_conf_slice + min_test_n:
            raise ActuatorRefusal(
                f"Built-in eval_env {eval_env!r} has only {total} tasks, which is too few for "
                f"statistically powered confirmation (min {min_conf_slice} under {gate_mode}) "
                f"and final test (min {min_test_n}) splits at alpha={eff_alpha:.4g}.",
                code="insufficient_statistical_power",
                facts={
                    "eval_env": eval_env,
                    "total_tasks": total,
                    "min_confirmation_slice": min_conf_slice,
                    "min_test_size": min_test_n,
                },
            )
        min_required_conf = min_conf_slice

    max_conf_allowed = total - min_test_n - (1 if total > min_required_conf + min_test_n else 0)
    conf_n = int(round(total * 0.50))
    conf_n = max(min_required_conf, min(conf_n, max_conf_allowed))
    if gate_mode == "disjoint_slices" and conf_n >= effective_gens:
        rem_mod = conf_n % effective_gens
        if rem_mod != 0:
            bump = effective_gens - rem_mod
            if conf_n + bump <= max_conf_allowed:
                conf_n += bump
            elif conf_n - rem_mod >= min_required_conf:
                conf_n -= rem_mod

    rem = total - conf_n
    if evaluate_final_test:
        test_n = max(min_test_n, rem // 2)
        test_n = min(test_n, rem - 1) if rem > min_test_n else rem
    else:
        test_n = rem // 2
    train_n = rem - test_n

    train_ids = tuple(interleaved[:train_n])
    confirmation_pool_ids = tuple(interleaved[train_n : train_n + conf_n])
    test_ids = tuple(interleaved[train_n + conf_n :])

    if gate_mode == "disjoint_slices":
        max_valid_slice = max(1, len(confirmation_pool_ids) // effective_gens)
        effective_slice_size = min(req_slice, max_valid_slice)
    else:
        effective_slice_size = min(req_slice, max(1, len(confirmation_pool_ids)))

    return {
        "train_ids": train_ids,
        "confirmation_pool_ids": confirmation_pool_ids,
        "test_ids": test_ids,
        "family_map": family_map,
        "confirmation_slice_size": effective_slice_size,
        "max_generations": effective_gens,
    }


def run_forge(
    config: ForgeConfig,
    *,
    runner: ForgeRunnerProtocol | None = None,
    initial_replay_examples: Sequence[ReplayExample] = (),
) -> ForgeResult:
    """Execute a multi-generation RSI Forge loop with durable state and promotion gating."""
    active_runner: ForgeRunnerProtocol = (
        runner
        if runner is not None
        else SubprocessForgeRunner(
            eval_command=config.eval_command,
            eval_env=config.eval_env,
            outcome_type=config.outcome_type,
            seed=config.seed,
            enable_thinking=config.enable_thinking,
            base_recipe_overrides=config.base_recipe_overrides,
            harness_patch_dir=config.harness_patch_dir,
        )
    )
    if isinstance(active_runner, SubprocessForgeRunner):
        active_runner._require_evaluator()
    out_root = Path(config.output_dir).expanduser().resolve()
    state_path = out_root / "forge_state.json"
    decision_tsv_path = out_root / "decision.tsv"
    sim_memory_path = out_root / "sim_memory.json"
    replay_dir = out_root / "replay"

    if not config.resume and (state_path.exists() or decision_tsv_path.exists()):
        existing = [p.name for p in (state_path, decision_tsv_path) if p.exists()]
        raise ActuatorRefusal(
            f"Refusing to launch a fresh Forge campaign into non-empty output_dir {out_root}: "
            f"found existing {', '.join(existing)}. Pass --resume (resume=True) to continue "
            "or choose a new output_dir.",
            code="output_dir_not_empty",
        )

    out_root.mkdir(parents=True, exist_ok=True)

    # Initialize or resume durable state.
    lineage_chain: list[dict[str, Any]] = [
        {"generation": 0, "artifact": config.base_model, "certified": True, "decision": "base"}
    ]
    current_champion = config.base_model
    champion_gen = 0
    champion_certified = True
    generations_done: list[GenerationState] = []
    prior_generation_dicts: list[dict[str, Any]] = []
    sim_memory: list[SimMemoryEntry] = []
    replay_pool: list[ReplayExample] = list(initial_replay_examples)
    targeted_curriculum: tuple[str, ...] = ()
    base_mean_output_tokens: float | None = None
    final_test_verdict: PromotionVerdict | None = None
    start_gen = 1

    if config.resume and state_path.is_file():
        saved = json.loads(state_path.read_text(encoding="utf-8"))
        tracker = SealedSplitTracker.from_dict(saved["split_state"])
        if config.confirmation_pool_ids:
            expected_pool = config_digest({"ids": list(_dedup_preserve_order(config.confirmation_pool_ids))})
            if tracker.split_digests["confirmation_pool"] != expected_pool:
                raise ActuatorRefusal(
                    "Cannot resume Forge campaign: confirmation_pool_ids digest differs from saved forge_state.json."
                )
        if config.max_generations > tracker.max_generations:
            if tracker.gate_mode != "disjoint_slices":
                raise ActuatorRefusal(
                    f"Cannot increase max_generations from {tracker.max_generations} to "
                    f"{config.max_generations} under gate_mode={tracker.gate_mode!r} after "
                    "alpha budget has already been allocated."
                )
            tracker.max_generations = config.max_generations
        saved_lineage = saved["lineage"]
        current_champion = str(saved_lineage["current_champion"])
        champion_gen = int(saved_lineage["champion_generation"])
        lineage_chain = [dict(x) for x in saved_lineage.get("chain", ())]
        if lineage_chain:
            champion_certified = bool(lineage_chain[-1].get("certified", False))
        prior_generation_dicts = [dict(x) for x in saved.get("generations", ())]
        sim_memory = list(
            _sanitize_sim_memory_for_trainer(
                [SimMemoryEntry.from_dict(x) for x in saved.get("sim_memory", ())],
                tracker,
            )
        )
        replay_pool = [ReplayExample.from_dict(x) for x in saved.get("replay_pool", ())]
        targeted_curriculum = tracker.filter_safe_curriculum_ids(
            saved.get("targeted_curriculum_ids") or ()
        )
        base_mean_output_tokens = saved.get("base_mean_output_tokens")
        if saved.get("final_test_verdict") is not None:
            final_test_verdict = PromotionVerdict.from_dict(saved["final_test_verdict"])
        start_gen = len(prior_generation_dicts) + 1
    else:
        if (
            not config.confirmation_pool_ids
            and config.eval_env
            and str(config.eval_env).strip().startswith("env:")
        ):
            derived = derive_splits_from_eval_env(
                str(config.eval_env).strip(),
                max_generations=config.max_generations,
                requested_slice_size=config.confirmation_slice_size,
                gate_mode=config.gate_mode,
                alpha=config.alpha,
                outcome_type=config.outcome_type,
                non_inferiority_margin=config.non_inferiority_margin,
                evaluate_final_test=config.evaluate_final_test,
            )
            merged_fmap = dict(derived["family_map"])
            merged_fmap.update(config.family_map)
            config = config.model_copy(
                update={
                    "train_ids": config.train_ids or derived["train_ids"],
                    "confirmation_pool_ids": derived["confirmation_pool_ids"],
                    "test_ids": config.test_ids or derived["test_ids"],
                    "family_map": merged_fmap,
                    "confirmation_slice_size": derived["confirmation_slice_size"],
                    "max_generations": derived["max_generations"],
                }
            )
        tracker = SealedSplitTracker(
            train_ids=config.train_ids,
            confirmation_pool_ids=config.confirmation_pool_ids,
            test_ids=config.test_ids,
            family_map=config.family_map,
            gate_mode=config.gate_mode,
            confirmation_slice_size=config.confirmation_slice_size,
            max_generations=config.max_generations,
            alpha=config.alpha,
        )

    # Pre-training statistical power checks for BOTH binary (McNemar) AND continuous
    # (Wilcoxon signed-rank) gates, covering BOTH confirmation_slice_size AND test_ids
    # (when evaluate_final_test is True and test_ids is non-empty). Refuses loudly BEFORE
    # spending compute whenever even a perfect 0 -> 1 sweep cannot clear effective_alpha.
    test_label = "McNemar" if config.outcome_type == "binary" else "Wilcoxon signed-rank"
    if config.strict_gate:
        gen1_alpha = tracker.effective_alpha_for_generation(1)
        min_n_conf = _min_powered_n(
            gen1_alpha,
            non_inferiority_margin=config.non_inferiority_margin,
        )
        if tracker.confirmation_slice_size < min_n_conf:
            min_achievable_p = 0.5 ** tracker.confirmation_slice_size
            raise ActuatorRefusal(
                f"Forge confirmation_slice_size={tracker.confirmation_slice_size} is statistically "
                f"powerless for {config.outcome_type} strict_gate at effective alpha={gen1_alpha:.4g}: "
                f"even a perfect 0/{tracker.confirmation_slice_size} -> "
                f"{tracker.confirmation_slice_size}/{tracker.confirmation_slice_size} win yields "
                f"exact {test_label} p={min_achievable_p:.5g} (requires n >= {min_n_conf}). "
                f"Increase confirmation_slice_size to at least {min_n_conf} "
                "(or reduce max_generations / switch gate_mode).",
                code="insufficient_statistical_power",
                facts={
                    "split": "confirmation",
                    "outcome_type": config.outcome_type,
                    "confirmation_slice_size": tracker.confirmation_slice_size,
                    "effective_alpha": gen1_alpha,
                    "min_achievable_p": min_achievable_p,
                    "min_required_slice_size": min_n_conf,
                },
            )

    if config.evaluate_final_test and tracker.test_ids:
        final_alpha = config.alpha
        min_n_test = _min_powered_n(
            final_alpha,
            non_inferiority_margin=config.non_inferiority_margin,
        )
        if len(tracker.test_ids) < min_n_test:
            min_test_p = 0.5 ** len(tracker.test_ids)
            raise ActuatorRefusal(
                f"Forge final test split size={len(tracker.test_ids)} is statistically "
                f"powerless for {config.outcome_type} strict final test at alpha={final_alpha:.4g}: "
                f"even a perfect 0/{len(tracker.test_ids)} -> "
                f"{len(tracker.test_ids)}/{len(tracker.test_ids)} win yields "
                f"exact {test_label} p={min_test_p:.5g} (requires n >= {min_n_test}). "
                f"Increase test_ids to at least {min_n_test} tasks or set evaluate_final_test=False.",
                code="insufficient_statistical_power",
                facts={
                    "split": "test",
                    "outcome_type": config.outcome_type,
                    "test_size": len(tracker.test_ids),
                    "effective_alpha": final_alpha,
                    "min_achievable_p": min_test_p,
                    "min_required_test_size": min_n_test,
                },
            )

    stopped_reason = "completed_max_generations"

    for gen in range(start_gen, config.max_generations + 1):
        gen_dir = out_root / f"gen-{gen}"
        gen_dir.mkdir(parents=True, exist_ok=True)

        # Allocate disjoint confirmation slice BEFORE spending compute on gen_k!
        allocation = tracker.allocate_confirmation_slice(gen)
        if allocation.exhausted:
            stopped_reason = "pool_exhausted"
            gen_state = GenerationState(
                generation=gen,
                status="pool_exhausted",
                champion_before=current_champion,
                candidate_artifact=None,
                champion_after=current_champion,
                promoted=False,
                certified=False,
                decision="pool_exhausted",
                slice_allocation=allocation,
                verdict=None,
                replay_mix=None,
                targeted_curriculum_ids=targeted_curriculum,
                stage_plan={},
            )
            generations_done.append(gen_state)
            _append_decision_tsv(
                decision_tsv_path,
                (
                    gen,
                    "pool_exhausted",
                    "pool_exhausted",
                    False,
                    current_champion,
                    "",
                    current_champion,
                    config.gate_mode,
                    f"{allocation.effective_alpha:.6f}",
                    0,
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    allocation.reason,
                    "",
                ),
            )
            lineage = ForgeLineage(
                base_model=config.base_model,
                current_champion=current_champion,
                champion_generation=champion_gen,
                chain=tuple(lineage_chain),
            )
            _persist_forge_state(
                state_path=state_path,
                sim_memory_path=sim_memory_path,
                config=config,
                lineage=lineage,
                generations=generations_done,
                prior_generation_dicts=prior_generation_dicts,
                sim_memory=sim_memory,
                replay_pool=replay_pool,
                tracker=tracker,
                targeted_curriculum=targeted_curriculum,
                stopped_reason=stopped_reason,
                final_test_verdict=final_test_verdict,
                base_mean_output_tokens=base_mean_output_tokens,
            )
            break

        # Build cumulative family-stratified replay mix from prior verified passing examples.
        replay_artifact: ReplayMixArtifact | None = None
        if replay_pool:
            replay_artifact = build_generational_replay_mix(
                replay_pool,
                replay_dir / f"gen_{gen}_replay.jsonl",
                ratio=config.replay_mix_ratio,
                min_per_family=config.replay_min_per_family,
                max_examples=config.replay_max_examples,
                near_dup_threshold=config.replay_near_dup_threshold,
            )

        stage_plan = _build_stage_plan(
            config=config,
            generation=gen,
            champion_artifact=current_champion,
            replay_mix=replay_artifact,
            gen_dir=gen_dir,
        )

        safe_curriculum = tracker.filter_safe_curriculum_ids(targeted_curriculum)
        safe_sim_memory = _sanitize_sim_memory_for_trainer(sim_memory, tracker)
        train_req = GenerationTrainRequest(
            generation=gen,
            base_model=config.base_model,
            champion_artifact=current_champion,
            training_mode=config.training_mode,
            train_task_ids=tracker.train_ids,
            targeted_curriculum_ids=safe_curriculum,
            replay_mix=replay_artifact,
            sim_memory=safe_sim_memory,
            lora_targets=config.lora_targets,
            init_adapter_path=(
                None if current_champion == config.base_model else current_champion
            ),
            stage_plan=stage_plan,
            out_dir=gen_dir,
        )

        # Score current champion on this generation's confirmation slice BEFORE launching
        # any training stage so a misconfigured evaluator, broken champion, or saturated
        # benchmark with insufficient headroom fails at t=0 with zero wasted GPU training.
        champ_eval = active_runner.evaluate_confirmation(
            current_champion,
            allocation.task_ids,
            generation=gen,
            is_champion=True,
        )
        if (
            gen == 1
            and config.strict_gate
            and config.non_inferiority_margin == 0.0
            and config.outcome_type == "binary"
        ):
            slice_scores = [
                float(champ_eval.per_task_scores[tid])
                for tid in allocation.task_ids
                if tid in champ_eval.per_task_scores
            ]
            if len(slice_scores) == len(allocation.task_ids):
                measured_headroom = sum(
                    1
                    for v in slice_scores
                    if (v < 1.0 - 1e-9 if config.higher_is_better else v > 1e-9)
                )
                min_n = _min_powered_n(
                    allocation.effective_alpha,
                    non_inferiority_margin=config.non_inferiority_margin,
                )
                if measured_headroom < min_n:
                    n_slice = len(allocation.task_ids)
                    n_passed = n_slice - measured_headroom
                    raise ActuatorRefusal(
                        f"Champion already passes {n_passed}/{n_slice} tasks on slice "
                        f"(headroom={measured_headroom} < min_powered_n={min_n} required for "
                        f"alpha={allocation.effective_alpha:.4g}); use a harder environment or "
                        "larger confirmation slice before spending training compute.",
                        code="insufficient_measured_headroom",
                        facts={
                            "generation": gen,
                            "slice_size": n_slice,
                            "champion_passed": n_passed,
                            "measured_headroom": measured_headroom,
                            "min_powered_n": min_n,
                            "effective_alpha": allocation.effective_alpha,
                        },
                    )
        train_out = active_runner.propose_and_train(train_req)
        cand_eval = active_runner.evaluate_confirmation(
            train_out.candidate_artifact,
            allocation.task_ids,
            generation=gen,
            is_champion=False,
        )

        if base_mean_output_tokens is None and champ_eval.mean_output_tokens is not None:
            base_mean_output_tokens = champ_eval.mean_output_tokens

        verdict = evaluate_promotion_gate(
            task_ids=allocation.task_ids,
            champion_eval=champ_eval,
            candidate_eval=cand_eval,
            config=config,
            effective_alpha=allocation.effective_alpha,
            family_map=tracker.family_map,
            base_mean_output_tokens=base_mean_output_tokens,
            champion_certified=champion_certified,
        )

        champion_before = current_champion
        if verdict.promoted:
            current_champion = train_out.candidate_artifact
            champion_gen = gen
            champion_certified = verdict.certified
            lineage_chain.append(
                {
                    "generation": gen,
                    "artifact": current_champion,
                    "certified": verdict.certified,
                    "decision": verdict.decision,
                    "delta": round(verdict.delta, 6),
                    "p_value": round(verdict.p_value, 6),
                }
            )
            if train_out.passing_examples:
                replay_pool.extend(train_out.passing_examples)
        else:
            # Hard rollback: champion remains at gen_{k-1}, record leak-free SIM memory
            # (aggregate counts + safe train IDs only; NEVER leak confirmation_pool or test IDs).
            failed_family_counts: dict[str, int] = defaultdict(int)
            for tid in verdict.failed_task_ids:
                failed_family_counts[tracker.family_map.get(tid, "default")] += 1
            sim_memory.append(
                SimMemoryEntry(
                    generation=gen,
                    candidate_artifact=train_out.candidate_artifact,
                    champion_artifact=champion_before,
                    decision=verdict.decision,
                    failed_gates=verdict.failed_gates,
                    regressed_families=verdict.regressed_families,
                    failed_task_ids=tracker.filter_safe_curriculum_ids(verdict.failed_task_ids),
                    failed_task_count=len(verdict.failed_task_ids),
                    failed_family_counts=dict(sorted(failed_family_counts.items())),
                    delta=verdict.delta,
                    p_value=verdict.p_value,
                    diagnostics=cand_eval.diagnostics,
                    strategy_summary=train_out.strategy_summary,
                )
            )

        # Build next generation's targeted curriculum strictly from train_ids (never confirmation_pool or test).
        next_curriculum_candidates: list[str] = list(
            tracker.filter_safe_curriculum_ids(verdict.failed_task_ids)
        )
        if verdict.regressed_families:
            regressed_set = set(verdict.regressed_families)
            next_curriculum_candidates.extend(
                tid
                for tid in tracker.train_ids
                if tracker.family_map.get(tid, "default") in regressed_set
            )
        targeted_curriculum = tracker.filter_safe_curriculum_ids(next_curriculum_candidates)

        gen_state = GenerationState(
            generation=gen,
            status="completed",
            champion_before=champion_before,
            candidate_artifact=train_out.candidate_artifact,
            champion_after=current_champion,
            promoted=verdict.promoted,
            certified=verdict.certified,
            decision=verdict.decision,
            slice_allocation=allocation,
            verdict=verdict,
            replay_mix=replay_artifact,
            targeted_curriculum_ids=safe_curriculum,
            stage_plan=stage_plan,
            train_metrics=dict(train_out.metrics),
        )
        generations_done.append(gen_state)

        _append_decision_tsv(
            decision_tsv_path,
            (
                gen,
                "completed",
                verdict.decision,
                verdict.certified,
                champion_before,
                train_out.candidate_artifact,
                current_champion,
                config.gate_mode,
                f"{allocation.effective_alpha:.6f}",
                verdict.slice_n,
                f"{verdict.champion_score:.6f}",
                f"{verdict.candidate_score:.6f}",
                f"{verdict.delta:+.6f}",
                f"{verdict.p_value:.6g}",
                verdict.pass_k_metrics.get("pass_pow_k", ""),
                ",".join(verdict.regressed_families),
                ";".join(verdict.failed_gates),
                verdict.override_reason,
            ),
        )

        lineage = ForgeLineage(
            base_model=config.base_model,
            current_champion=current_champion,
            champion_generation=champion_gen,
            chain=tuple(lineage_chain),
        )
        _persist_forge_state(
            state_path=state_path,
            sim_memory_path=sim_memory_path,
            config=config,
            lineage=lineage,
            generations=generations_done,
            prior_generation_dicts=prior_generation_dicts,
            sim_memory=sim_memory,
            replay_pool=replay_pool,
            tracker=tracker,
            targeted_curriculum=targeted_curriculum,
            stopped_reason=stopped_reason,
            final_test_verdict=final_test_verdict,
            base_mean_output_tokens=base_mean_output_tokens,
        )

    # One-shot final untouched test evaluation (test_reads == 1) when test_ids is non-empty.
    # Never overwrite an already sealed final_test_verdict reloaded on resume.
    if (
        config.evaluate_final_test
        and tracker.test_ids
        and tracker.test_reads == 0
        and final_test_verdict is None
    ):
        test_ids = tracker.consume_test_split()
        base_test = active_runner.evaluate_confirmation(
            config.base_model,
            test_ids,
            generation=0,
            is_champion=True,
        )
        final_test = active_runner.evaluate_confirmation(
            current_champion,
            test_ids,
            generation=champion_gen,
            is_champion=False,
        )
        # Final untouched test evaluation is always strict (never overridden into promoted=True).
        strict_final_cfg = config.model_copy(update={"strict_gate": True, "override_reason": ""})
        raw_final_verdict = evaluate_promotion_gate(
            task_ids=test_ids,
            champion_eval=base_test,
            candidate_eval=final_test,
            config=strict_final_cfg,
            effective_alpha=config.alpha,
            family_map=tracker.family_map,
            base_mean_output_tokens=base_test.mean_output_tokens or base_mean_output_tokens,
            champion_certified=champion_certified,
        )
        if raw_final_verdict.delta < 0.0 or raw_final_verdict.failed_gates:
            final_test_verdict = replace(
                raw_final_verdict,
                promoted=False,
                certified=False,
                decision="rejected",
            )
        else:
            final_test_verdict = raw_final_verdict

    if final_test_verdict is not None:
        overall_promoted = bool(final_test_verdict.promoted and final_test_verdict.delta >= 0.0)
    else:
        overall_promoted = bool(champion_gen > 0)

    lineage = ForgeLineage(
        base_model=config.base_model,
        current_champion=current_champion,
        champion_generation=champion_gen,
        chain=tuple(lineage_chain),
    )
    _persist_forge_state(
        state_path=state_path,
        sim_memory_path=sim_memory_path,
        config=config,
        lineage=lineage,
        generations=generations_done,
        prior_generation_dicts=prior_generation_dicts,
        sim_memory=sim_memory,
        replay_pool=replay_pool,
        tracker=tracker,
        targeted_curriculum=targeted_curriculum,
        stopped_reason=stopped_reason,
        final_test_verdict=final_test_verdict,
        base_mean_output_tokens=base_mean_output_tokens,
        overall_promoted=overall_promoted,
    )

    return ForgeResult(
        output_dir=out_root,
        stopped_reason=stopped_reason,
        lineage=lineage,
        generations=tuple(generations_done),
        sim_memory=tuple(sim_memory),
        split_state=tracker.to_dict(),
        final_test_verdict=final_test_verdict,
        state_path=state_path,
        decision_tsv_path=decision_tsv_path,
        sim_memory_path=sim_memory_path,
        overall_promoted=overall_promoted,
    )


def load_forge_status(output_dir: str | Path) -> dict[str, Any]:
    """Read durable Forge campaign status from ``output_dir/forge_state.json`` (or a single pipeline step subdir)."""
    root = Path(output_dir).expanduser().resolve()
    state_path = root / "forge_state.json"
    state_root = root
    if not state_path.is_file():
        step_matches = sorted(root.glob("steps/*/forge_state.json"))
        if len(step_matches) == 1:
            state_path = step_matches[0]
            state_root = state_path.parent
        elif len(step_matches) > 1:
            choices = ", ".join(str(p.parent) for p in step_matches)
            raise ActuatorRefusal(
                f"Multiple Forge states found under {root}/steps/* ({choices}); "
                "pass a specific step directory to --output-dir."
            )
        else:
            raise ActuatorRefusal(f"No Forge state found at {state_path}")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    split_state = state.get("split_state") or {}
    lineage = state.get("lineage") or {}
    generations = state.get("generations") or []
    sim_memory = state.get("sim_memory") or []
    final_test_verdict = state.get("final_test_verdict")

    overrides = sum(1 for g in generations if g.get("decision") == "unverified_override")
    chain = lineage.get("chain") or []
    champ_certified = bool(chain[-1].get("certified", False)) if chain else False

    if final_test_verdict is None:
        final_test_status = "not_run"
        final_test_failed = False
    else:
        ft_promoted = bool(final_test_verdict.get("promoted", False))
        ft_delta = float(final_test_verdict.get("delta", 0.0))
        final_test_failed = (not ft_promoted) or (ft_delta < 0.0)
        final_test_status = "failed" if final_test_failed else "passed"

    certified = bool(champ_certified and not final_test_failed)
    if "overall_promoted" in state:
        overall_promoted = bool(state["overall_promoted"]) and not final_test_failed
    elif final_test_verdict is not None:
        overall_promoted = not final_test_failed
    else:
        overall_promoted = int(lineage.get("champion_generation") or 0) > 0

    return {
        "output_dir": str(state_root),
        "stopped_reason": state.get("stopped_reason"),
        "base_model": lineage.get("base_model"),
        "current_champion": lineage.get("current_champion"),
        "champion_generation": lineage.get("champion_generation"),
        "generations_recorded": len(generations),
        "promoted_generations": sum(1 for g in generations if g.get("promoted")),
        "rejected_generations": sum(1 for g in generations if g.get("decision") == "rejected"),
        "overrides": overrides,
        "certified": certified,
        "overall_promoted": overall_promoted,
        "final_test": final_test_status,
        "final_test_failed": final_test_failed,
        "final_test_verdict": final_test_verdict,
        "sim_memory_entries": len(sim_memory),
        "remaining_confirmation_count": split_state.get("remaining_confirmation_count", 0),
        "remaining_slices_count": split_state.get("remaining_slices_count", 0),
        "test_reads": split_state.get("test_reads", 0),
        "lineage": lineage,
        "decision_tsv_exists": (state_root / "decision.tsv").is_file(),
    }


def add_forge_subparser(subparsers: argparse._SubParsersAction[Any]) -> argparse.ArgumentParser:
    """Register ``actuator forge {run|mine|status}`` subcommands."""
    forge_parser = subparsers.add_parser(
        "forge",
        help="run generational recursive self-improvement (RSI) campaigns, mine PR/compiler recovery pairs, or inspect lineage",
    )
    forge_sub = forge_parser.add_subparsers(dest="forge_command", metavar="ACTION")

    # actuator forge run
    run_p = forge_sub.add_parser("run", help="run or resume a generational RSI Forge campaign")
    run_p.add_argument("--config", required=True, metavar="FILE", help="JSON/YAML ForgeConfig file")
    run_p.add_argument("--output-dir", default=None, metavar="DIR", help="override output directory")
    run_p.add_argument("--model", default=None, metavar="MODEL", help="override base model")
    run_p.add_argument("--generations", type=int, default=None, metavar="N", help="override max_generations")
    run_p.add_argument(
        "--training-mode",
        choices=("sft_then_dpo", "online_grpo", "sdft", "sdpo"),
        default=None,
        help="override per-generation training mode",
    )
    run_p.add_argument(
        "--gate-mode",
        choices=("disjoint_slices", "bonferroni", "alpha_spending"),
        default=None,
        help="override confirmation gate mode",
    )
    run_p.add_argument(
        "--strict-gate",
        dest="strict_gate",
        action="store_true",
        default=None,
        help="enforce statistical & safety promotion gates (default)",
    )
    run_p.add_argument(
        "--no-strict-gate",
        dest="strict_gate",
        action="store_false",
        help="allow unverified_override promotion (requires --override-reason; certified=False)",
    )
    run_p.add_argument(
        "--override-reason",
        default=None,
        metavar="TEXT",
        help="mandatory audit reason when --no-strict-gate is used",
    )
    run_p.add_argument("--resume", action="store_true", default=False, help="resume from forge_state.json")
    run_p.add_argument("--train-dataset", default=None, metavar="FILE", help="training JSONL for subprocess runner")
    run_p.add_argument("--dpo-dataset", default=None, metavar="FILE", help="DPO JSONL for subprocess runner")
    run_p.add_argument(
        "--eval-cmd",
        default=None,
        metavar="CMD",
        help="evaluation command (shell-split argv) accepting JSON on stdin and returning per_task_scores JSON",
    )
    run_p.add_argument(
        "--eval-env",
        default=None,
        metavar="ENV",
        help="built-in evaluation environment (e.g. env:kernel-bench)",
    )
    run_p.add_argument("--json", dest="as_json", action="store_true", help="print full JSON result")

    # actuator forge mine
    mine_p = forge_sub.add_parser(
        "mine",
        help="mine SFT recovery rows and DPO pairs from a Git repo, PR export, or agent session traces",
    )
    src_group = mine_p.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--repo", metavar="DIR", help="local Git repository path to mine fix commits from")
    src_group.add_argument("--pr-export", metavar="FILE", help="gh pr list --json or PR API JSON/JSONL export")
    src_group.add_argument("--traces", metavar="PATH", help="agent session traces (SQLite/JSONL/JSON)")
    mine_p.add_argument("--out", required=True, metavar="DIR", help="output directory for sft.jsonl, dpo.jsonl, mine_manifest.json")
    mine_p.add_argument("--max-commits", type=int, default=200, metavar="N", help="maximum commits to scan (default: 200)")
    mine_p.add_argument("--branch", default=None, metavar="REF", help="git branch or revision range")
    mine_p.add_argument("--since", default=None, metavar="DATE", help="git --since filter")
    mine_p.add_argument(
        "--include-all-commits",
        action="store_true",
        default=False,
        help="mine all non-merge commits with a parent rather than only fix/test commits",
    )
    mine_p.add_argument("--trace-format", default="auto", metavar="FMT", help="trace format (default: auto)")
    mine_p.add_argument("--json", dest="as_json", action="store_true", help="print JSON manifest summary")

    # actuator forge status
    status_p = forge_sub.add_parser("status", help="show generational Forge champion lineage and split state")
    status_p.add_argument("--output-dir", required=True, metavar="DIR", help="Forge campaign output directory")
    status_p.add_argument("--json", dest="as_json", action="store_true", help="print JSON status")

    return forge_parser


def _load_forge_config_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ActuatorRefusal(f"Forge config file does not exist: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml

        loaded = yaml.safe_load(text)
    else:
        loaded = json.loads(text)
    if not isinstance(loaded, Mapping):
        raise ActuatorRefusal(f"Forge config file must contain a mapping: {path}")
    return dict(loaded)


def run_forge_cli(args: argparse.Namespace) -> int:
    """Dispatch ``actuator forge {run|mine|status}``."""
    action = getattr(args, "forge_command", None)
    if action == "status":
        status = load_forge_status(args.output_dir)
        if getattr(args, "as_json", False):
            print(json.dumps(status, indent=2, sort_keys=True))
        else:
            print(
                f"Forge campaign: {status['output_dir']}\n"
                f"  Base model: {status['base_model']}\n"
                f"  Champion: gen-{status['champion_generation']} ({status['current_champion']})\n"
                f"  Generations: {status['generations_recorded']} "
                f"(promoted={status['promoted_generations']}, rejected={status['rejected_generations']}, "
                f"overrides={status['overrides']})\n"
                f"  Certification: certified={status['certified']} final_test={status['final_test']}\n"
                f"  Remaining confirmation slices: {status['remaining_slices_count']} "
                f"({status['remaining_confirmation_count']} tasks)\n"
                f"  Untouched test reads: {status['test_reads']}/1\n"
                f"  SIM memory entries: {status['sim_memory_entries']}"
            )
        return 2 if status["final_test_failed"] else 0

    if action == "mine":
        from actuator.harness.pr_miner import (
            mine_git_history,
            mine_pr_export,
            mine_session_traces,
            write_mine_artifacts,
        )

        if getattr(args, "repo", None):
            result = mine_git_history(
                args.repo,
                max_commits=args.max_commits,
                branch=args.branch,
                since=args.since,
                include_all_commits=bool(args.include_all_commits),
            )
        elif getattr(args, "pr_export", None):
            result = mine_pr_export(args.pr_export)
        else:
            result = mine_session_traces(
                args.traces,
                trace_format=args.trace_format,
            )
        paths = write_mine_artifacts(result, args.out)
        payload = {"summary": result.to_summary_dict(), "artifacts": paths.to_dict()}
        if getattr(args, "as_json", False):
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(
                f"Mined {paths.sft_count} SFT recovery rows and {paths.dpo_count} DPO pairs "
                f"from {result.source_mode} -> {paths.out_dir}"
            )
        return 0

    if action == "run":
        raw_cfg = _load_forge_config_file(Path(args.config).expanduser().resolve())
        if getattr(args, "output_dir", None):
            raw_cfg["output_dir"] = args.output_dir
        if getattr(args, "model", None):
            raw_cfg["base_model"] = args.model
        if getattr(args, "generations", None) is not None:
            raw_cfg["max_generations"] = args.generations
        if getattr(args, "training_mode", None):
            raw_cfg["training_mode"] = args.training_mode
        if getattr(args, "gate_mode", None):
            raw_cfg["gate_mode"] = args.gate_mode
        if getattr(args, "strict_gate", None) is not None:
            raw_cfg["strict_gate"] = args.strict_gate
        if getattr(args, "override_reason", None) is not None:
            raw_cfg["override_reason"] = args.override_reason
        if getattr(args, "resume", False):
            raw_cfg["resume"] = True
        if getattr(args, "eval_cmd", None):
            eval_cmd_val = args.eval_cmd
            raw_cfg["eval_command"] = (
                shlex.split(eval_cmd_val) if isinstance(eval_cmd_val, str) else list(eval_cmd_val)
            )
        if getattr(args, "eval_env", None):
            raw_cfg["eval_env"] = args.eval_env

        cfg = ForgeConfig.from_dict(raw_cfg)
        runner = SubprocessForgeRunner(
            train_dataset=getattr(args, "train_dataset", None),
            dpo_dataset=getattr(args, "dpo_dataset", None),
            eval_command=cfg.eval_command,
            eval_env=cfg.eval_env,
            outcome_type=cfg.outcome_type,
            seed=cfg.seed,
            enable_thinking=cfg.enable_thinking,
            base_recipe_overrides=cfg.base_recipe_overrides,
            harness_patch_dir=cfg.harness_patch_dir,
        )
        result = run_forge(cfg, runner=runner)
        status = load_forge_status(result.output_dir)
        if getattr(args, "as_json", False):
            print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
        else:
            print(
                f"Forge finished ({result.stopped_reason}): "
                f"champion gen-{result.lineage.champion_generation} -> "
                f"{result.lineage.current_champion} "
                f"(overrides={status['overrides']} certified={status['certified']} "
                f"final_test={status['final_test']})"
            )
        return 0 if result.overall_promoted else 2

    raise ActuatorRefusal("Specify a forge action: `actuator forge {run|mine|status}`.")
