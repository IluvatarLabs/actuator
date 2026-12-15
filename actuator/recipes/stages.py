"""Composable multi-step pipeline schema and unified compatibility contract.

Keeps ``ApplianceRecipe.transform`` strictly non-null and single-stage while
allowing modular Lego-block pipelines (``steps:``) that compile each executable
training step into a standard ``ApplianceRecipe`` and validate cross-block
compatibility and ordering upfront with zero ``torch`` imports.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CompatLevel = Literal["incompatible", "ordered", "degraded", "compatible"]

ArtifactKind = Literal[
    "adapter",
    "merged",
    "gguf",
    "mlx",
    "vllm",
    "harness_patch",
    "qualified_split",
    "quarantine_report",
    "synthesized_tasks",
    "traces",
    "bundle",
    "verdict",
]

# Unified block registry spanning training, harness co-optimization, surgery, and export.
BlockKind = Literal[
    # Stage 0: source, hygiene, qualification, capture
    "verifier_hygiene",
    "qualify",
    "capture",
    "acl_filter",
    "company_brain",
    "task_synth",
    # Stage 1: model & harness transformations
    "sft",
    "dpo",
    "kto",
    "orpo",
    "grpo",
    "reward",
    "distill",
    "qat",
    "circuit_breaker",
    "harness_adapter",
    "harness_refine",
    "coopt",
    "trace_sft",
    "trace_repair",
    "skillopt_sleep",
    "judge_group",
    "joint_evo2",
    "guard_checklist",
    "sdft",
    "sdpo",
    "mopd",
    # Stage 2: behavioral surgery & steering
    "abliterate",
    "steer",
    "heal",
    # Stage 3: adapter composition & base merge
    "lora_soup",
    "super_adapter",
    "merge_base",
    "mergekit",
    # Stage 4: offline pre-PTQ transforms
    "rotate",
    "prune_moe",
    # Stage 5: quantization & calibration
    "quantize",
    # Stage 6: speculative draft head
    "draft_head",
    # Stage 7: paired verification & delivery
    "eval_heldout",
    "eval_harness",
    "eval_safety",
    "eval_epistemic",
    "eval_quantized",
    "diff",
    "export",
    "bundle",
]

EXECUTABLE_BLOCK_KINDS: frozenset[str] = frozenset(
    {
        "verifier_hygiene",
        "qualify",
        "task_synth",
        "sft",
        "dpo",
        "kto",
        "orpo",
        "grpo",
        "reward",
        "distill",
        "abliterate",
        "harness_adapter",
        "harness_refine",
        "coopt",
        "lora_soup",
        "super_adapter",
        "merge_base",
        "mergekit",
        "eval_heldout",
        "eval_harness",
        "export",
        "bundle",
    }
)

# Blocks that require compiling a full single-stage ApplianceRecipe body.
TRAINING_RECIPE_KINDS: frozenset[str] = frozenset(
    {
        "sft",
        "dpo",
        "kto",
        "orpo",
        "grpo",
        "reward",
        "distill",
        "abliterate",
        "harness_adapter",
    }
)

AGENT_TASK_STEP_KINDS: frozenset[str] = frozenset(
    {"verifier_hygiene", "qualify", "harness_refine", "harness_adapter", "coopt", "eval_harness"}
)
"""Steps that start agent-task containers (each task runs in Docker)."""

AGENT_TASKS_PLATFORM_CODE = "agent_tasks_need_linux"
"""The refusal code of :func:`agent_tasks_refusal`, which Studio's readiness item shares."""


def _harness_named(raw: Any) -> bool:
    if isinstance(raw, str):
        return bool(raw.strip())
    return isinstance(raw, (list, tuple)) and any(str(h).strip() for h in raw)


def _field(item: Any, key: str, default: Any = None) -> Any:
    """``item``'s ``key``, whether it is a mapping (a YAML document) or a parsed model."""
    return item.get(key, default) if isinstance(item, Mapping) else getattr(item, key, default)


def runs_agent_tasks(recipe: Any) -> bool:
    """Whether ``recipe`` starts agent-task containers: a pipeline (parsed, or its ``steps:``
    mapping) with a task step (:data:`AGENT_TASK_STEP_KINDS`), a ``task_synth`` step with
    ``verify_mode: docker``, an adapter mix tuned on tuning tasks (``tune_weights_on_dev``) or a
    GRPO step trained in an agent harness (the step's, its recipe's or the pipeline's
    ``harness``); a single-stage recipe (parsed or a mapping) whose ``transform`` names a harness.
    Pure: nothing is imported or read."""
    steps = _field(recipe, "steps")
    if steps is not None:
        top = _field(recipe, "harness")
        for step in steps if isinstance(steps, (list, tuple)) else ():
            if _field(step, "enabled", True) is False:
                continue
            kind = str(_field(step, "kind", "") or "")
            config = _field(step, "config")
            config = config if isinstance(config, Mapping) else {}
            body = _field(step, "recipe")
            transform = body.get("transform") if isinstance(body, Mapping) else None
            transform = transform if isinstance(transform, Mapping) else {}
            if kind in AGENT_TASK_STEP_KINDS:
                return True
            if kind == "task_synth" and str(config.get("verify_mode", "")).strip().lower() == "docker":
                return True
            if kind in ("lora_soup", "super_adapter") and config.get("tune_weights_on_dev") is True:
                return True
            if (kind == "grpo" or transform.get("kind") == "grpo") and any(
                _harness_named(v)
                for v in (
                    config.get("harness"),
                    config.get("harnesses"),
                    transform.get("harness"),
                    transform.get("harnesses"),
                    top,
                )
            ):
                return True
        return False
    transform = _field(recipe, "transform")
    return _harness_named(_field(transform, "harness")) or _harness_named(
        _field(transform, "harnesses")
    )


def agent_tasks_refusal(recipe: Any, *, ends: str = "Nothing was run.") -> Any | None:
    """The refusal of a ``recipe`` that starts agent-task containers (:func:`runs_agent_tasks`)
    on a computer where Actuator does not run them (``harness.contracts.container_runs_refusal``,
    the one platform rule), with ``ends`` after it; ``None`` where it runs them, or where the
    recipe starts none."""
    from actuator.harness.contracts import container_runs_refusal

    reason = container_runs_refusal()
    if reason is None or not runs_agent_tasks(recipe):
        return None
    from actuator.errors import ActuatorRefusal

    return ActuatorRefusal(f"{reason} {ends}".strip(), code=AGENT_TASKS_PLATFORM_CODE)


# Blocks recognized by the `steps:` schema that are not yet executable inside `steps:`
# pipelines: either planned for an `"upcoming release"` or already shipped outside `steps:`
# via `"stages_or_cli"` (`stages:` pipelines or standalone CLI/SDK commands).
UNSHIPPED_BLOCK_KINDS: dict[str, tuple[str, str]] = {
    "capture": (
        "upcoming release",
        "Use a Harbor task set with --harness for live capture; standalone proxy capture is planned.",
    ),
    "trace_sft": (
        "upcoming release",
        "Export JSONL chat rows and run standard `sft`, or wait for built-in trace importers.",
    ),
    "trace_repair": (
        "upcoming release",
        "Use `harness_adapter` GRPO or `coopt`; single-turn localized trace repair is planned.",
    ),
    "skillopt_sleep": (
        "upcoming release",
        "Use online `harness_refine` with `engine: skillopt` or `gepa`.",
    ),
    "judge_group": (
        "upcoming release",
        "Use deterministic Harbor verifiers or `judge:<model>` pairwise reward.",
    ),
    "joint_evo2": (
        "upcoming release",
        "Use `coopt` with `schedule: alternating`.",
    ),
    "guard_checklist": (
        "upcoming release",
        "Use `harness_refine` with `engine: gepa` or `skillopt` behind the behavioral safety floor.",
    ),
    "sdft": (
        "upcoming release",
        "Use `sft`, `distill`, or `grpo`; on-policy self-distillation is planned.",
    ),
    "sdpo": (
        "upcoming release",
        "Use `grpo` or `harness_adapter`; on-policy SDPO is planned.",
    ),
    "mopd": (
        "upcoming release",
        "Use off-policy `distill`; multi-server on-policy distillation is planned.",
    ),
    "acl_filter": (
        "upcoming release",
        "Tag datasets and adapters with `acl_scope` now; the full access-controlled memory runtime is planned.",
    ),
    "company_brain": (
        "upcoming release",
        "Use `documents` or `harbor:` sources with explicit `acl_scope`.",
    ),
    "qat": (
        "stages_or_cli",
        "Run QAT via `actuator train --qat-scheme ...` or a `stages:` pipeline (`kind: train` with `qat_scheme`).",
    ),
    "circuit_breaker": (
        "stages_or_cli",
        "Run circuit breakers via `actuator train --goal circuit-breaker` or a single-stage recipe.",
    ),
    "steer": (
        "stages_or_cli",
        "Run activation steering via `actuator steer` (standalone CLI / SDK).",
    ),
    "heal": (
        "stages_or_cli",
        "Run post-surgery healing via `actuator abliterate --heal` (standalone CLI / SDK).",
    ),
    "rotate": (
        "stages_or_cli",
        "Run SpinQuant weight rotation via `actuator compress rotate` or a `stages:` pipeline (`kind: rotate`).",
    ),
    "prune_moe": (
        "stages_or_cli",
        "Run MoE expert pruning via `actuator compress prune` or a `stages:` pipeline (`kind: prune`).",
    ),
    "quantize": (
        "stages_or_cli",
        "Run quantization via `actuator export` (`--gguf`, `--vllm`, `--mlx`, `--torchao`) or a `stages:` pipeline (`kind: export`).",
    ),
    "draft_head": (
        "stages_or_cli",
        "Train speculative draft heads via `actuator compress draft-head` or a `stages:` pipeline (`kind: draft_head`).",
    ),
    "eval_safety": (
        "stages_or_cli",
        "Run safety evaluation via `actuator eval --eval safety` or `actuator train --eval safety`.",
    ),
    "eval_epistemic": (
        "stages_or_cli",
        "Run epistemic calibration evaluation via `actuator eval --eval epistemic` or `actuator train --eval epistemic`.",
    ),
    "eval_quantized": (
        "stages_or_cli",
        "Run quantized evaluation via `actuator eval --eval quantized` or a `stages:` pipeline (`kind: eval`).",
    ),
    "diff": (
        "stages_or_cli",
        "Run behavioral and mechanistic model diffing via `actuator diff` (standalone CLI / SDK).",
    ),
}

# Canonical 0..7 stage ordering across source prep, training, surgery, merge, export, and verification.
CANONICAL_STAGE_INDEX: dict[str, int] = {
    # Stage 0: Source, hygiene, qualification, capture
    "verifier_hygiene": 0,
    "qualify": 0,
    "capture": 0,
    "acl_filter": 0,
    "company_brain": 0,
    "task_synth": 0,
    # Stage 1: Model & harness transformation
    "sft": 1,
    "dpo": 1,
    "kto": 1,
    "orpo": 1,
    "grpo": 1,
    "reward": 1,
    "distill": 1,
    "qat": 1,
    "circuit_breaker": 1,
    "harness_adapter": 1,
    "harness_refine": 1,
    "coopt": 1,
    "trace_sft": 1,
    "trace_repair": 1,
    "skillopt_sleep": 1,
    "judge_group": 1,
    "joint_evo2": 1,
    "guard_checklist": 1,
    "sdft": 1,
    "sdpo": 1,
    "mopd": 1,
    # Stage 2: Behavioral surgery / steering / heal
    "abliterate": 2,
    "steer": 2,
    "heal": 2,
    # Stage 3: Adapter composition & base merge
    "lora_soup": 3,
    "super_adapter": 3,
    "merge_base": 3,
    "mergekit": 3,
    # Stage 4: Offline pre-PTQ transforms
    "rotate": 4,
    "prune_moe": 4,
    # Stage 5: Post-training quantization & calibration
    "quantize": 5,
    # Stage 6: Speculative draft head
    "draft_head": 6,
    # Stage 7: Paired verification & delivery
    "eval_heldout": 7,
    "eval_harness": 7,
    "eval_safety": 7,
    "eval_epistemic": 7,
    "eval_quantized": 7,
    "diff": 7,
    "export": 7,
    "bundle": 7,
}

_STEP_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
_ACL_SCOPE_RE = re.compile(r"^(?:public|org|(?:tenant|group):[a-zA-Z0-9._-]{1,64})$")


def validate_acl_scope(scope: str) -> str:
    """Validate immutable ACL scope tags (``public``, ``org``, ``tenant:<id>``, ``group:<id>``)."""
    text = str(scope).strip()
    if not _ACL_SCOPE_RE.fullmatch(text):
        raise ValueError(
            f"invalid acl_scope {scope!r}; expected 'public', 'org', 'tenant:<id>', or 'group:<id>'"
        )
    return text


def intersect_acl_scopes(scopes: list[str] | tuple[str, ...]) -> str | None:
    """Return the strictest safe shared ACL scope, or ``None`` if disjoint/unsafe.

    ``public`` < ``org`` < ``tenant:<id>`` / ``group:<id>``. Two distinct tenant
    or group scopes have no safe shared scope and return ``None`` (refuse merge).
    """
    if not scopes:
        return "org"
    cleaned = [validate_acl_scope(s) for s in scopes]
    restricted = {s for s in cleaned if s.startswith(("tenant:", "group:"))}
    if len(restricted) > 1:
        return None
    if len(restricted) == 1:
        return next(iter(restricted))
    if "org" in cleaned:
        return "org"
    return "public"


def canonical_stage_number(kind: str) -> int:
    """Return canonical stage ordinal (0..7) for a block kind."""
    if kind not in CANONICAL_STAGE_INDEX:
        raise KeyError(f"unknown block kind: {kind!r}")
    return CANONICAL_STAGE_INDEX[kind]


_COMMON_TRAINING_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "dataset",
        "model",
        "device",
        "engine",
        "quantization",
        "dtype",
        "optim",
        "control",
        "lora",
        "lora_args",
        "qat_scheme",
        "weight_eligible",
        "source_acl_scope",
        "data_acl_scope",
        "dataset_acl_scope",
        "target_acl_scope",
        "output_acl_scope",
        "shared",
        "shared_adapter",
        "weights_frozen",
        "padding_free",
        "expandable_segments",
        "use_liger_kernel",
        "activation_offloading",
        "experts_in_4bit",
        "ple_cpu_offload",
        "vllm_mode",
        "use_vllm",
        "vllm_server_base_url",
        "vllm_gpu_memory_utilization",
        "vllm_max_model_length",
        "vllm_tool_call_parser",
        "kernel",
        "kv_quant",
        "method",
        "mode",
        "trainer",
        "warm_start",
        "warm_started",
        "init_adapter",
        "init_adapter_path",
    }
)

_HARNESS_RL_CONFIG_KEYS: frozenset[str] = _COMMON_TRAINING_CONFIG_KEYS | frozenset(
    {
        "harness",
        "harnesses",
        "harness_routing",
        "routing",
        "deterministic_harness_routing",
        "execution_mode",
        "vllm_sleep_level",
        "vllm_lora_name",
        "efficiency_weight",
        "efficiency_shaping",
        "require_correctness_gate",
        "correctness_gate",
        "conditioned_on_correctness",
        "success_gated",
        "token_weight_mode",
        "segment_weighting",
        "max_concurrent_containers",
        "sandbox",
        "guard",
        "guard_plugins",
        "capture_tokens",
        "token_id_capture",
        "exact_token_capture",
        "use_capture_server",
        "retokenize_offline",
        "agent_timeout_sec",
        "timeout_sec",
        "agent_step_limit",
        "max_output_tokens",
        "harness_patch_dir",
        "allow_task_env",
        "reward",
        "llm_url",
        "base_pass_rate",
        "qualify_pass_rate",
        "evolved_harness",
        "loss_type",
        "num_generations",
    }
)

_HARNESS_REFINE_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "engine",
        "mode",
        "harness",
        "weights_frozen",
        "enable_merge",
        "max_iterations",
        "rollout_budget",
        "max_rollout_calls",
        "max_reflection_calls",
        "max_wall_seconds",
        "skill_token_budget",
        "skill_min_tokens",
        "k_dev_attempts",
        "k_train_attempts",
        "baseline_noise_repeats",
        "min_noise_floor",
        "editable_paths",
        "allowlisted_paths",
        "editable_root",
        "readonly_floor_paths",
        "evaluator_paths",
        "verifier_paths",
        "shipgate_paths",
        "guard_paths",
        "surface",
        "semantic_floor",
        "has_control_battery",
        "control_battery",
        "behavioral_semantic_floor",
        "enable_semantic_floor",
        "disable_semantic_floor",
        "guard",
        "guard_plugins",
        "sandbox",
        "reflection_model",
        "reflection_base_url",
        "reflection_api_base",
        "reflection_max_tokens",
        "max_concurrent_containers",
        "llm_url",
        "vllm_gpu_memory_utilization",
        "vllm_max_model_length",
        "vllm_tool_call_parser",
        "model",
        "agent_timeout_sec",
        "timeout_sec",
        "agent_step_limit",
        "max_output_tokens",
        "require_statistical_significance",
        "model_param_billions",
        "dataset",
    }
)

_COOPT_CONFIG_KEYS: frozenset[str] = (
    (
        _HARNESS_RL_CONFIG_KEYS
        | _HARNESS_REFINE_CONFIG_KEYS
        | frozenset(
            {
                "schedule",
                "harness_engine",
                "cycles",
                "max_cycles",
                "switch_patience_steps",
                "patience",
                "weight_steps_per_cycle",
                "harness_rollout_budget_per_cycle",
                "k_test_attempts",
                "evaluate_interaction_grid",
                "run_interaction_arm",
                "run_matched_budget_arm",
                "split_mode",
                "splits",
                "require_test_split",
                "has_test_split",
                "untouched_test",
                "three_way_split",
                "test_split",
                "weight_train",
                "min_train_improvement",
                "alpha",
            }
        )
    )
    - frozenset({"harnesses"})
)

_ADAPTER_COMPOSITION_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "method",
        "weight",
        "weights",
        "max_lora_rank",
        "svd_rank",
        "tune_weights_on_dev",
        "allow_rslora_rescale",
        "adapters",
        "combination_type",
        "pairwise_max_cosine",
        "target_acl_scope",
        "output_acl_scope",
        "rslora_rescaled",
        "dev_k_attempts",
        "harness",
        "harnesses",
        "max_concurrent_containers",
        "llm_url",
        "vllm_gpu_memory_utilization",
        "vllm_max_model_length",
        "vllm_tool_call_parser",
        "max_output_tokens",
        "sandbox",
        "model",
    }
)

_EXPORT_QUANT_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "format",
        "quant",
        "quantization",
        "bits",
        "kv_quant",
        "kernel",
        "method",
        "multimodal_export",
        "q_bits",
        "out",
        "imatrix",
        "calibration_mode",
        "from_qat",
        "recovery_qat",
        "target_vram",
        "device",
        "engine",
    }
)

# Strict per-block allowed `step.config` keys so unknown/silently-dropped keys are refused upfront.
ALLOWED_STEP_CONFIG_KEYS: dict[str, frozenset[str]] = {
    "verifier_hygiene": frozenset(
        {
            "dataset",
            "sandbox",
            "timeout_sec",
            "allow_task_env",
            "min_timeout_sec",
            "weight_eligible",
            "max_concurrent_containers",
            "cache",
            "include_alt_valid",
        }
    ),
    "qualify": frozenset(
        {
            "dataset",
            "harness",
            "harnesses",
            "k_attempts",
            "k_rollouts",
            "group_size",
            "train_fraction",
            "train_frac",
            "dev_fraction",
            "dev_frac",
            "test_fraction",
            "test_frac",
            "sandbox",
            "model",
            "llm_url",
            "vllm_gpu_memory_utilization",
            "vllm_max_model_length",
            "vllm_tool_call_parser",
            "agent_timeout_sec",
            "timeout_sec",
            "agent_step_limit",
            "max_output_tokens",
            "split_mode",
            "splits",
            "require_test_split",
            "base_pass_rate",
            "qualify_pass_rate",
            "weight_eligible",
            "min_mixed_prob",
            "keep_all_fail",
            "max_concurrent_containers",
        }
    ),
    "capture": frozenset(
        {
            "dataset",
            "harness",
            "harnesses",
            "sandbox",
            "weight_eligible",
            "llm_url",
            "vllm_gpu_memory_utilization",
            "vllm_max_model_length",
            "vllm_tool_call_parser",
            "max_output_tokens",
        }
    ),
    "acl_filter": frozenset({"dataset", "weight_eligible", "source_acl_scope", "target_acl_scope"}),
    "company_brain": frozenset({"dataset", "weight_eligible", "source_acl_scope", "target_acl_scope"}),
    "task_synth": frozenset(
        {
            "traces",
            "dataset",
            "out_dir",
            "families",
            "verify_mode",
            "min_mutant_kill_rate",
            "base_image",
            "max_tasks",
            "require_atif_scan",
            "enable_atif_scan",
            "allow_task_env",
            "verifier_timeout_sec",
            "agent_timeout_sec",
            "max_mutants",
            "harness",
            "sandbox",
            "model",
            "weight_eligible",
        }
    ),
    "sft": _COMMON_TRAINING_CONFIG_KEYS | frozenset({"harness", "harnesses"}),
    "dpo": _COMMON_TRAINING_CONFIG_KEYS | frozenset({"harness", "harnesses"}),
    "kto": _COMMON_TRAINING_CONFIG_KEYS | frozenset({"harness", "harnesses"}),
    "orpo": _COMMON_TRAINING_CONFIG_KEYS | frozenset({"harness", "harnesses"}),
    "grpo": _HARNESS_RL_CONFIG_KEYS,
    "reward": _COMMON_TRAINING_CONFIG_KEYS | frozenset({"reward"}),
    "distill": _COMMON_TRAINING_CONFIG_KEYS
    | frozenset({"teacher_model", "temperature", "distill_on_policy", "async_distill", "reward"}),
    "qat": _COMMON_TRAINING_CONFIG_KEYS | frozenset({"bits"}),
    "circuit_breaker": _COMMON_TRAINING_CONFIG_KEYS,
    "harness_adapter": _HARNESS_RL_CONFIG_KEYS,
    "harness_refine": _HARNESS_REFINE_CONFIG_KEYS,
    "coopt": _COOPT_CONFIG_KEYS,
    "trace_sft": _COMMON_TRAINING_CONFIG_KEYS
    | frozenset({"harness", "harnesses", "after_harness_refine", "evolved_harness"}),
    "trace_repair": _COMMON_TRAINING_CONFIG_KEYS | frozenset({"harness", "harnesses"}),
    "skillopt_sleep": _HARNESS_REFINE_CONFIG_KEYS,
    "judge_group": _HARNESS_RL_CONFIG_KEYS | frozenset({"judge"}),
    "joint_evo2": _COOPT_CONFIG_KEYS,
    "guard_checklist": _HARNESS_REFINE_CONFIG_KEYS,
    "sdft": _COMMON_TRAINING_CONFIG_KEYS | frozenset({"teacher_model", "distill_on_policy"}),
    "sdpo": _HARNESS_RL_CONFIG_KEYS | frozenset({"distill_on_policy"}),
    "mopd": _COMMON_TRAINING_CONFIG_KEYS | frozenset({"teacher_model", "async_distill", "distill_on_policy"}),
    "abliterate": _COMMON_TRAINING_CONFIG_KEYS | frozenset({"tool"}),
    "steer": frozenset({"bake", "baked", "bake_mode", "live_only", "mode", "quantization", "device"}),
    "heal": _COMMON_TRAINING_CONFIG_KEYS,
    "lora_soup": _ADAPTER_COMPOSITION_CONFIG_KEYS,
    "super_adapter": _ADAPTER_COMPOSITION_CONFIG_KEYS,
    "merge_base": frozenset({"method", "weight", "weights", "model", "target_acl_scope"}),
    "mergekit": frozenset({"method", "weight", "weights", "config", "model", "target_acl_scope"}),
    "rotate": frozenset({"quantization", "method", "device"}),
    "prune_moe": frozenset({"quantization", "method", "device"}),
    "quantize": _EXPORT_QUANT_CONFIG_KEYS,
    "draft_head": frozenset({"device", "engine", "quantization", "model"}),
    "eval_heldout": frozenset({"dataset", "judge", "verdict_judge", "strict_gate", "alpha", "model"}),
    "eval_harness": frozenset(
        {
            "harness",
            "harnesses",
            "k_attempts",
            "sandbox",
            "effort_frontier",
            "reasoning_effort",
            "report_attribution",
            "guard",
            "guard_plugins",
            "llm_url",
            "vllm_gpu_memory_utilization",
            "vllm_max_model_length",
            "vllm_tool_call_parser",
            "model",
            "agent_timeout_sec",
            "timeout_sec",
            "agent_step_limit",
            "max_output_tokens",
            "judge",
            "verdict_judge",
            "strict_gate",
            "alpha",
            "dataset",
            "max_concurrent_containers",
        }
    ),
    "eval_safety": frozenset({"dataset", "judge", "verdict_judge", "strict_gate", "model"}),
    "eval_epistemic": frozenset({"dataset", "judge", "verdict_judge", "strict_gate", "model"}),
    "eval_quantized": frozenset({"dataset", "quant", "format", "strict_gate", "model"}),
    "diff": frozenset({"model", "dataset", "judge"}),
    "export": _EXPORT_QUANT_CONFIG_KEYS,
    "bundle": frozenset(
        {
            "format",
            "include_verifiers_manifest",
            "adapter",
            "harness_patch",
            "artifact",
            "model_path",
            "acl_scope",
        }
    ),
}


def validate_step_config(
    step_or_kind: StepSpec | str,
    config: Mapping[str, Any] | None = None,
) -> tuple[str, ...]:
    """Return sorted unknown ``step.config`` keys for ``step_or_kind`` (empty when all keys are allowed)."""
    if isinstance(step_or_kind, StepSpec):
        kind = step_or_kind.kind
        cfg: Mapping[str, Any] = step_or_kind.config
    else:
        kind = str(step_or_kind).strip()
        cfg = config if isinstance(config, Mapping) else {}
    allowed = ALLOWED_STEP_CONFIG_KEYS.get(kind)
    if allowed is None:
        return ()
    return tuple(sorted(str(k) for k in cfg if str(k) not in allowed))


class _StrictStageModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CompatFinding(_StrictStageModel):
    """Single deterministic finding emitted by ``actuator.recipes.compat``."""

    level: CompatLevel
    code: str = Field(min_length=1)
    block_a: str = Field(min_length=1)
    block_b: str = Field(min_length=1)
    stage_ids: tuple[str, ...] = ()
    message: str = Field(min_length=1)
    remedy: str = ""
    overridable: bool = False
    spec_label: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "code": self.code,
            "block_a": self.block_a,
            "block_b": self.block_b,
            "stage_ids": list(self.stage_ids),
            "message": self.message,
            "remedy": self.remedy,
            "overridable": self.overridable,
            **({"spec_label": self.spec_label} if self.spec_label else {}),
        }


class CompatReport(_StrictStageModel):
    """Aggregate compatibility report across a single-stage or multi-step recipe."""

    findings: tuple[CompatFinding, ...] = ()

    @property
    def ok(self) -> bool:
        return not any(f.level == "incompatible" for f in self.findings)

    @property
    def incompatible(self) -> tuple[CompatFinding, ...]:
        return tuple(f for f in self.findings if f.level == "incompatible")

    @property
    def ordered(self) -> tuple[CompatFinding, ...]:
        return tuple(f for f in self.findings if f.level == "ordered")

    @property
    def degraded(self) -> tuple[CompatFinding, ...]:
        return tuple(f for f in self.findings if f.level == "degraded")

    @property
    def compatible(self) -> tuple[CompatFinding, ...]:
        return tuple(f for f in self.findings if f.level == "compatible")

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "counts": {
                "incompatible": len(self.incompatible),
                "ordered": len(self.ordered),
                "degraded": len(self.degraded),
                "compatible": len(self.compatible),
            },
            "findings": [f.to_dict() for f in self.findings],
        }

    def summary_lines(self) -> list[str]:
        lines: list[str] = []
        for f in self.findings:
            tag = f.level.upper()
            remedy = f" Remedy: {f.remedy}" if f.remedy else ""
            lines.append(f"[{tag}] ({f.code}) {f.message}{remedy}")
        return lines


class StageArtifactRef(_StrictStageModel):
    """Typed reference to an output artifact produced by an earlier pipeline step."""

    from_step: str = Field(min_length=1)
    artifact: ArtifactKind


class StepSpec(_StrictStageModel):
    """One modular block inside a ``PipelineRecipe``."""

    id: str = Field(min_length=1)
    kind: BlockKind
    enabled: bool = True
    inputs: dict[str, StageArtifactRef | str] = Field(default_factory=dict)
    recipe: dict[str, Any] | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    allow_degraded: bool = False
    acl_scope: str | None = None

    @field_validator("id")
    @classmethod
    def _valid_id(cls, value: str) -> str:
        if not _STEP_ID_RE.fullmatch(value):
            raise ValueError(
                f"step id {value!r} must start with an alphanumeric character and use only letters, digits, '.', '_', '-'"
            )
        return value

    @field_validator("acl_scope")
    @classmethod
    def _valid_acl(cls, value: str | None) -> str | None:
        return None if value is None else validate_acl_scope(value)

    @model_validator(mode="after")
    def _validate_config_keys(self) -> StepSpec:
        unknown = validate_step_config(self.kind, self.config)
        if unknown:
            allowed = sorted(ALLOWED_STEP_CONFIG_KEYS.get(self.kind, ()))
            raise ValueError(
                f"step {self.id!r} (kind={self.kind!r}) has unknown config key(s) {list(unknown)}; "
                f"accepted keys are {allowed}"
            )
        if "reasoning_effort" in self.config:
            from actuator.harness.contracts import reasoning_control

            try:
                reasoning_control(self.config["reasoning_effort"])
            except ValueError as exc:
                raise ValueError(f"step {self.id!r}: {exc}") from exc
        conc = self.config.get("max_concurrent_containers")
        if conc is not None and (isinstance(conc, bool) or not isinstance(conc, int) or conc < 1):
            raise ValueError(
                f"step {self.id!r}: max_concurrent_containers must be a whole number of at "
                f"least 1, got {conc!r}"
            )
        cap = self.config.get("reflection_max_tokens")
        if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 1):
            raise ValueError(
                f"step {self.id!r}: reflection_max_tokens must be a whole number of at least 1, "
                f"got {cap!r}"
            )
        if self.kind == "verifier_hygiene":
            cache = self.config.get("cache")
            if cache is not None and not isinstance(cache, bool):
                raise ValueError(f"step {self.id!r}: cache must be true or false, got {cache!r}")
        return self


class PipelineRunSection(_StrictStageModel):
    id: str = Field(default="pipeline", min_length=1)
    seed: int = 42


class PipelineRecipe(_StrictStageModel):
    """Multi-step modular recipe document (top-level ``steps:``).

    Single-stage ``ApplianceRecipe`` documents remain completely unchanged.
    Each executable training step inside ``steps:`` compiles cleanly into a
    complete, non-null ``ApplianceRecipe`` body.
    """

    run: PipelineRunSection = Field(default_factory=PipelineRunSection)
    model: str | None = Field(default=None, min_length=1)
    harness: str | None = Field(default=None, min_length=1)
    harness_versions: dict[str, str] = Field(default_factory=dict)
    acl_scope: str = "org"
    steps: tuple[StepSpec, ...] = Field(min_length=1)
    deliver: str | None = Field(default=None, min_length=1)
    report: str = Field(default="runs/pipeline", min_length=1)
    source: str = "<pipeline>"

    @field_validator("acl_scope")
    @classmethod
    def _valid_acl(cls, value: str) -> str:
        return validate_acl_scope(value)

    @field_validator("harness_versions")
    @classmethod
    def _exact_harness_versions(cls, value: dict[str, str]) -> dict[str, str]:
        from actuator.harness.contracts import HARNESS_VERSION_RE

        cleaned: dict[str, str] = {}
        for name, version in value.items():
            key, pin = str(name).strip(), str(version).strip()
            if not key:
                raise ValueError("harness_versions keys must be harness names like 'pi'")
            if not HARNESS_VERSION_RE.fullmatch(pin):
                raise ValueError(
                    f"harness_versions.{key} = {pin!r} is not an exact release number "
                    "(like 0.85.1); 'latest' and ranges are not allowed"
                )
            cleaned[key] = pin
        return cleaned

    @model_validator(mode="after")
    def _validate_graph(self) -> PipelineRecipe:
        seen: set[str] = set()
        for step in self.steps:
            if step.id in seen:
                raise ValueError(f"duplicate step id {step.id!r}")
            for ref in step.inputs.values():
                if isinstance(ref, StageArtifactRef) and ref.from_step not in seen:
                    raise ValueError(
                        f"step {step.id!r} references unknown or forward step {ref.from_step!r}"
                    )
            seen.add(step.id)
        if not any(step.enabled for step in self.steps):
            raise ValueError("pipeline must have at least one enabled step")
        if self.deliver is not None:
            matching = [s for s in self.steps if s.id == self.deliver]
            if not matching:
                raise ValueError(f"deliver step {self.deliver!r} not found in steps")
            if not matching[0].enabled:
                raise ValueError(f"deliver step {self.deliver!r} is disabled")
        return self

    def enabled_steps(self) -> tuple[StepSpec, ...]:
        return tuple(s for s in self.steps if s.enabled)

    def delivery_step(self) -> StepSpec:
        if self.deliver is not None:
            for s in self.steps:
                if s.id == self.deliver:
                    return s
        enabled = self.enabled_steps()
        return enabled[-1]

    def effective_acl_scope(self, step: StepSpec) -> str:
        return step.acl_scope or self.acl_scope

    def compile_step_recipe(self, step: StepSpec, *, parent_out: Path) -> dict[str, Any]:
        """Build a complete single-stage ``ApplianceRecipe`` dict for a training step."""
        body: dict[str, Any] = dict(step.recipe or {})
        run_block = dict(body.get("run") or {})
        run_block.setdefault("id", f"{self.run.id}-{step.id}")
        run_block.setdefault("seed", self.run.seed)
        body["run"] = run_block
        if "model" not in body and self.model:
            body["model"] = self.model
        body.setdefault("report", str(parent_out / "steps" / step.id))
        return body


def is_pipeline_document(doc: Mapping[str, Any]) -> bool:
    """Return True when a parsed YAML/JSON document declares a multi-step ``steps:`` pipeline."""
    return isinstance(doc, Mapping) and "steps" in doc


def parse_pipeline_recipe(doc: Mapping[str, Any], *, source: str = "<pipeline>") -> PipelineRecipe:
    """Parse and strictly validate a ``PipelineRecipe`` mapping."""
    payload = dict(doc)
    payload.setdefault("source", source)
    return PipelineRecipe.model_validate(payload)


@dataclass(frozen=True)
class StepExecutionResult:
    """Outcome emitted by any executed step inside ``PipelineRecipe``."""

    step_id: str
    kind: str
    status: Literal["ok", "skipped", "failed", "stopped"]
    artifact_kind: ArtifactKind | None = None
    artifact_path: Path | None = None
    receipt_path: Path | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "kind": self.kind,
            "status": self.status,
            "artifact_kind": self.artifact_kind,
            "artifact_path": str(self.artifact_path) if self.artifact_path else None,
            "receipt_path": str(self.receipt_path) if self.receipt_path else None,
            "metrics": dict(self.metrics),
            "elapsed_s": round(self.elapsed_s, 3),
            **({"error": self.error} if self.error else {}),
        }
