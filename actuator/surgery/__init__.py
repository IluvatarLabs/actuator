"""Native model-agnostic directional surgery, steering, and Adaptive-KL healing.

All heavy dependencies (PyTorch, Transformers, PEFT, Optuna, safetensors) are imported lazily
inside functions so importing ``actuator.surgery`` or any submodule remains zero-torch.
"""

from __future__ import annotations

from actuator.surgery.adapter_export import (
    SURGERY_METADATA_SCHEMA,
    export_surgery_adapter,
    export_surgery_merged,
    factor_delta_svd,
)
from actuator.surgery.directions import (
    DirectionBundle,
    extract_directions,
    format_prompt_for_model,
    gram_schmidt_orthogonalize,
    orthonormalize_basis,
    project_activations,
)
from actuator.surgery.heal import heal_surgery_adapter
from actuator.surgery.orthogonalize import (
    NormMode,
    ReversibleWeightOverlay,
    effective_directions,
    layer_alpha_profile,
    orthogonalize_weight,
)
from actuator.surgery.run import (
    DEFAULT_OVERREFUSAL_PROMPTS,
    run_abliterate,
    run_steer,
    validate_surgery_request,
)
from actuator.surgery.search import (
    SurgerySearchResult,
    SurgeryTrialRecord,
    classify_refusal,
    compute_harmless_kl,
    compute_pareto_front,
    compute_reference_logprobs,
    evaluate_behavior_rate,
    is_refusal,
    run_pareto_search,
    select_best_pareto_trial,
)
from actuator.surgery.steer import (
    MAX_STEERING_STRENGTH,
    MIN_STEERING_STRENGTH,
    STEERING_PRESETS,
    STEERING_SCHEMA,
    SteeringArtifact,
    SteeringHookManager,
    bake_steering,
    extract_steering_artifact,
    load_contrast_prompts,
    load_steering_artifact,
    parse_layer_spec,
    resolve_steering_prompts,
    validate_steering_strength,
)
from actuator.surgery.targets import (
    SurgeryTarget,
    check_not_quantized,
    discover_decoder_layers,
    discover_surgery_targets,
    infer_hidden_size,
    input_device,
    load_surgery_model,
    resolve_dtype,
)

__all__ = [
    "DEFAULT_OVERREFUSAL_PROMPTS",
    "MAX_STEERING_STRENGTH",
    "MIN_STEERING_STRENGTH",
    "STEERING_PRESETS",
    "STEERING_SCHEMA",
    "SURGERY_METADATA_SCHEMA",
    "DirectionBundle",
    "NormMode",
    "ReversibleWeightOverlay",
    "SteeringArtifact",
    "SteeringHookManager",
    "SurgerySearchResult",
    "SurgeryTarget",
    "SurgeryTrialRecord",
    "bake_steering",
    "check_not_quantized",
    "classify_refusal",
    "compute_harmless_kl",
    "compute_pareto_front",
    "compute_reference_logprobs",
    "discover_decoder_layers",
    "discover_surgery_targets",
    "effective_directions",
    "evaluate_behavior_rate",
    "export_surgery_adapter",
    "export_surgery_merged",
    "extract_directions",
    "extract_steering_artifact",
    "factor_delta_svd",
    "format_prompt_for_model",
    "gram_schmidt_orthogonalize",
    "heal_surgery_adapter",
    "infer_hidden_size",
    "input_device",
    "is_refusal",
    "layer_alpha_profile",
    "load_contrast_prompts",
    "load_steering_artifact",
    "load_surgery_model",
    "orthogonalize_weight",
    "orthonormalize_basis",
    "parse_layer_spec",
    "project_activations",
    "resolve_dtype",
    "resolve_steering_prompts",
    "run_abliterate",
    "run_pareto_search",
    "run_steer",
    "select_best_pareto_trial",
    "validate_steering_strength",
    "validate_surgery_request",
]
