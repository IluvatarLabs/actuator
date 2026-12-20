"""Modular opt-in research blocks for harness optimization and co-optimization.

Every block in this package is pure Python stdlib plus Actuator's lightweight
harness contracts and paired statistics (zero ``torch`` or heavy ML imports),
individually toggleable, and **OFF by default**:

- :mod:`.guard_checklist` — Google GUARD pre-execution checklists with
  parameter-free Directional Regret, pinning, and Soft-HURT regression gating.
- :mod:`.rrsi_pruner` — Google RRSI temporal edit-budget annealing, surface
  stall redirection, overfit/leakage critic, and dev-gated component pruning.
- :mod:`.brightendata_gate` — Brightendata 4-stage rule admission pipeline
  (static check, train-only counterexample review, train-only paired cluster
  verification, and noise-calibrated dev promotion gate).
- :mod:`.coevo_router` — CoEvo-RSI training-batch failure attribution router
  and grader-verdict leak guard adapted from ``google-research/harness2``.
- :mod:`.edg_adapter` — HarnessMinusMinus EDG minimal-harness greedy ablator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .brightendata_gate import (
    SMALL_DEV_WARNING_THRESHOLD,
    BrightendataGateConfig,
    CandidateRule,
    RuleAdmissionDecision,
    StageCheckResult,
    admit_rule,
    stage1_static_check,
    stage2_counterexample_review,
    stage3_paired_verify,
    stage4_noise_calibrated_dev_gate,
)
from .coevo_router import (
    DEFAULT_VERIFIER_SUSPECT_THRESHOLD,
    GRADER_VERDICT_PATTERNS,
    CoevoRouterConfig,
    FailureBatchAttribution,
    GraderLeakError,
    SplitLeakError,
    TraceAttribution,
    assert_no_grader_verdicts,
    assert_no_grader_verdicts_in_text,
    attribute_failure_batch,
)
from .edg_adapter import (
    AblationStepRecord,
    CompleteTaskTokenAccount,
    EdgAblationReport,
    EdgConfig,
    ScaffoldingSection,
    ablate_minimal_harness,
    parse_scaffolding_sections,
)
from .guard_checklist import (
    DEFAULT_MAX_CHECKLIST_TOKENS,
    DEFAULT_PIN_EPS,
    DISALLOWED_SELF_REVIEW_SOURCES,
    ChecklistBudgetError,
    ChecklistItem,
    CriterionObservation,
    DirectionalRegret,
    ExternalVerdictRequiredError,
    GuardChecklistConfig,
    GuardChecklistState,
    RejectionEntry,
    RejectionLedger,
    SoftHurtDecision,
    compute_directional_regret,
    evaluate_soft_hurt_gate,
    format_scoped_iff_criterion,
    is_scoped_iff_rule,
    parse_scoped_iff_rule,
    prioritized_criteria,
    render_checklist,
)
from .rrsi_pruner import (
    OVERFIT_CRITIC_PATTERNS,
    CostAdjustedCandidate,
    OverfitScreenResult,
    PruningReport,
    PruningStepRecord,
    RrsiConfig,
    SurfaceHistoryEntry,
    annealed_edit_budget,
    compute_noise_calibrated_delta,
    cost_adjusted_score,
    prune_redundant_components,
    score_with_missing_trials_zero,
    screen_overfit,
    select_cost_adjusted_candidate,
    select_next_surface,
)


@dataclass(frozen=True)
class CooptBlocksConfig:
    """Composable opt-in toggle container for all research blocks (every block OFF by default)."""

    guard: GuardChecklistConfig = field(default_factory=GuardChecklistConfig)
    rrsi: RrsiConfig = field(default_factory=RrsiConfig)
    brightendata: BrightendataGateConfig = field(default_factory=BrightendataGateConfig)
    coevo: CoevoRouterConfig = field(default_factory=CoevoRouterConfig)
    edg: EdgConfig = field(default_factory=EdgConfig)

    def enabled_blocks(self) -> tuple[str, ...]:
        active: list[str] = []
        if self.guard.enabled:
            active.append("guard_checklist")
        if self.rrsi.enabled:
            active.append("rrsi_pruner")
        if self.brightendata.enabled:
            active.append("brightendata_gate")
        if self.coevo.enabled:
            active.append("coevo_router")
        if self.edg.enabled:
            active.append("edg_adapter")
        return tuple(active)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled_blocks": list(self.enabled_blocks()),
            "guard_enabled": self.guard.enabled,
            "rrsi_enabled": self.rrsi.enabled,
            "brightendata_enabled": self.brightendata.enabled,
            "coevo_enabled": self.coevo.enabled,
            "edg_enabled": self.edg.enabled,
        }


__all__ = [
    "DEFAULT_MAX_CHECKLIST_TOKENS",
    "DEFAULT_PIN_EPS",
    "DEFAULT_VERIFIER_SUSPECT_THRESHOLD",
    "DISALLOWED_SELF_REVIEW_SOURCES",
    "GRADER_VERDICT_PATTERNS",
    "OVERFIT_CRITIC_PATTERNS",
    "SMALL_DEV_WARNING_THRESHOLD",
    "AblationStepRecord",
    "BrightendataGateConfig",
    "CandidateRule",
    "ChecklistBudgetError",
    "ChecklistItem",
    "CoevoRouterConfig",
    "CompleteTaskTokenAccount",
    "CooptBlocksConfig",
    "CostAdjustedCandidate",
    "CriterionObservation",
    "DirectionalRegret",
    "EdgAblationReport",
    "EdgConfig",
    "ExternalVerdictRequiredError",
    "FailureBatchAttribution",
    "GraderLeakError",
    "GuardChecklistConfig",
    "GuardChecklistState",
    "OverfitScreenResult",
    "PruningReport",
    "PruningStepRecord",
    "RejectionEntry",
    "RejectionLedger",
    "RrsiConfig",
    "RuleAdmissionDecision",
    "ScaffoldingSection",
    "SoftHurtDecision",
    "SplitLeakError",
    "StageCheckResult",
    "SurfaceHistoryEntry",
    "TraceAttribution",
    "ablate_minimal_harness",
    "admit_rule",
    "annealed_edit_budget",
    "assert_no_grader_verdicts",
    "assert_no_grader_verdicts_in_text",
    "attribute_failure_batch",
    "compute_directional_regret",
    "compute_noise_calibrated_delta",
    "cost_adjusted_score",
    "evaluate_soft_hurt_gate",
    "format_scoped_iff_criterion",
    "is_scoped_iff_rule",
    "parse_scaffolding_sections",
    "parse_scoped_iff_rule",
    "prioritized_criteria",
    "prune_redundant_components",
    "render_checklist",
    "score_with_missing_trials_zero",
    "screen_overfit",
    "select_cost_adjusted_candidate",
    "select_next_surface",
    "stage1_static_check",
    "stage2_counterexample_review",
    "stage3_paired_verify",
    "stage4_noise_calibrated_dev_gate",
]
