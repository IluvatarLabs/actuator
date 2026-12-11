"""Behavioral and mechanistic model-diff inspector (``actuator.diff``).

Provides four composable inspection views with zero top-level ML imports:
- Token-level forward KL, logit-shift heatmap, and EOS collapse spotlight (:mod:`actuator.diff.tokens`)
- Layer-wise residual activation drift and pure-tensor LoRA spectral / intruder-dimension profiling (:mod:`actuator.diff.layers`)
- Linear concept projection probes with paired bootstrap confidence intervals (:mod:`actuator.diff.concepts`)
- Deterministic SHA-256 digest-verified ``actuator.diff/v1`` reports and plain-English rendering (:mod:`actuator.diff.report`)
- End-to-end 1x-VRAM orchestrator (:mod:`actuator.diff.run`)
"""

from __future__ import annotations

from actuator.diff.concepts import (
    BUILTIN_CONCEPT_AXES,
    ConceptAxis,
    ConceptReferenceState,
    DirectionsFn,
    builtin_concept_axes,
    capture_concept_reference,
    compute_concept_projections,
    extract_contrast_directions,
    load_concept_axes,
    summarize_concept_shift,
)
from actuator.diff.layers import (
    DEFAULT_INTRUDER_THRESHOLD,
    DEFAULT_TOP_K,
    LayerReferenceState,
    analyze_lora_spectrum,
    assess_forgetting_risk,
    capture_layer_reference,
    compute_layer_drift,
    effective_rank,
    summarize_layer_drift,
)
from actuator.diff.report import (
    DIFF_FILENAME,
    DIFF_SCHEMA,
    compute_report_digest,
    format_diff_summary,
    read_diff_report,
    sign_diff_report,
    verify_diff_report,
    write_diff_report,
)
from actuator.diff.run import (
    DiffTarget,
    default_diff_path,
    resolve_diff_target,
    run_diff,
)
from actuator.diff.tokens import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MAX_LENGTH,
    DEFAULT_TOP_K_TOKENS,
    DEFAULT_TOP_KL_POSITIONS,
    EOS_COLLAPSE_DROP_THRESHOLD,
    EOS_COLLAPSE_MIN_BASE_PROB,
    EOS_COLLAPSE_RATIO_THRESHOLD,
    TokenReferenceState,
    adapter_disabled,
    capture_token_reference,
    classify_eos_shift,
    compute_token_diff,
    summarize_token_examples,
)

__all__ = [
    "BUILTIN_CONCEPT_AXES",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_INTRUDER_THRESHOLD",
    "DEFAULT_MAX_LENGTH",
    "DEFAULT_TOP_K",
    "DEFAULT_TOP_KL_POSITIONS",
    "DEFAULT_TOP_K_TOKENS",
    "DIFF_FILENAME",
    "DIFF_SCHEMA",
    "EOS_COLLAPSE_DROP_THRESHOLD",
    "EOS_COLLAPSE_MIN_BASE_PROB",
    "EOS_COLLAPSE_RATIO_THRESHOLD",
    "ConceptAxis",
    "ConceptReferenceState",
    "DiffTarget",
    "DirectionsFn",
    "LayerReferenceState",
    "TokenReferenceState",
    "adapter_disabled",
    "analyze_lora_spectrum",
    "assess_forgetting_risk",
    "builtin_concept_axes",
    "capture_concept_reference",
    "capture_layer_reference",
    "capture_token_reference",
    "classify_eos_shift",
    "compute_concept_projections",
    "compute_layer_drift",
    "compute_report_digest",
    "compute_token_diff",
    "default_diff_path",
    "effective_rank",
    "extract_contrast_directions",
    "format_diff_summary",
    "load_concept_axes",
    "read_diff_report",
    "resolve_diff_target",
    "run_diff",
    "sign_diff_report",
    "summarize_concept_shift",
    "summarize_layer_drift",
    "summarize_token_examples",
    "verify_diff_report",
    "write_diff_report",
]
