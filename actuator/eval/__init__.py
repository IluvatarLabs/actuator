"""Evaluation, paired statistics, generation sanity, canary, and pairwise judge."""

from actuator.eval.canary import (
    CANARY_PROMPTS,
    CanaryComparison,
    CanaryPrompt,
    CanaryScore,
    compare_canary,
    run_canary_in_process,
    score_canary_completions,
)
from actuator.eval.harness import (
    EvalConfig,
    EvalRefusal,
    EvalReport,
    extract_task_scalars,
    postprocess_response,
    run_lm_eval,
)
from actuator.eval.heldout import HeldoutScore, SplitRecommendation, recommend_split
from actuator.eval.judge_llm import (
    JudgeConfig,
    PairwiseJudgeItem,
    PairwiseJudgeVerdict,
    evaluate_pairwise,
    parse_judge_spec,
)
from actuator.eval.protocol import (
    ArmResources,
    EvidenceProtocolError,
    EvidenceRunProtocol,
    EvidenceVerdict,
    FixedBudgetArmResources,
    KillCriterion,
    SaturationCriterion,
    assert_matched_arms,
)
from actuator.eval.sanity import (
    GenerationSanity,
    check_generation_sanity,
    detect_repetition_loop,
)
from actuator.eval.stats import (
    continuous_paired_test,
    continuous_significant_improvement,
    continuous_significant_regression,
    paired_bootstrap_ci,
    wilcoxon_signed_rank,
)

__all__ = [
    "CANARY_PROMPTS",
    "ArmResources",
    "CanaryComparison",
    "CanaryPrompt",
    "CanaryScore",
    "EvalConfig",
    "EvalRefusal",
    "EvalReport",
    "EvidenceProtocolError",
    "EvidenceRunProtocol",
    "EvidenceVerdict",
    "FixedBudgetArmResources",
    "GenerationSanity",
    "HeldoutScore",
    "JudgeConfig",
    "KillCriterion",
    "PairwiseJudgeItem",
    "PairwiseJudgeVerdict",
    "SaturationCriterion",
    "SplitRecommendation",
    "assert_matched_arms",
    "check_generation_sanity",
    "compare_canary",
    "continuous_paired_test",
    "continuous_significant_improvement",
    "continuous_significant_regression",
    "detect_repetition_loop",
    "evaluate_pairwise",
    "extract_task_scalars",
    "paired_bootstrap_ci",
    "parse_judge_spec",
    "postprocess_response",
    "recommend_split",
    "run_canary_in_process",
    "run_lm_eval",
    "score_canary_completions",
    "wilcoxon_signed_rank",
]
