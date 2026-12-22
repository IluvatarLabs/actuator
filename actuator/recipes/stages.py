"""Composable multi-step pipeline schema, linear ``stages:`` converter, and contract helpers.

Keeps ``ApplianceRecipe.transform`` strictly non-null and single-stage while
allowing modular Lego-block pipelines (``steps:``) that compile each executable
step and validate cross-block compatibility and ordering upfront with zero
``torch``/``mlx``/``transformers`` imports.
"""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from actuator.errors import ActuatorRefusal
from actuator.recipes.contracts import (
    CompatLevel as CompatLevel,
    HarnessCompatFinding,
    HarnessCompatReport,
)

CompatFinding = HarnessCompatFinding
CompatReport = HarnessCompatReport

ArtifactKind = Literal[
    "adapter",
    "lora_gguf",
    "merged",
    "gguf",
    "mlx",
    "vllm",
    "torchao",
    "harness_patch",
    "qualified_split",
    "quarantine_report",
    "synthesized_tasks",
    "acl_filtered_dataset",
    "company_brain_dataset",
    "traces",
    "decision_bundle",
    "router_bundle",
    "cartridge_bundle",
    "reward_head_bundle",
    "serving_kit",
    "bundle",
    "verdict",
]
StepArtifactKind = ArtifactKind

BlockKind = Literal[
    "verifier_hygiene",
    "qualify",
    "capture",
    "acl_filter",
    "company_brain",
    "task_synth",
    "sft",
    "dpo",
    "kto",
    "orpo",
    "simpo",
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
    "sdft",
    "sdpo",
    "mopd",
    "decision",
    "router",
    "cartridge",
    "reward_head",
    "kernel_opt",
    "abliterate",
    "steer",
    "heal",
    "lora_soup",
    "super_adapter",
    "soft_prompt_compose",
    "merge_base",
    "mergekit",
    "convert",
    "rotate",
    "prune_moe",
    "quantize",
    "recover_eora",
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
    "verifier_hygiene qualify acl_filter company_brain task_synth sft dpo kto orpo simpo grpo reward distill qat "
    "circuit_breaker sdft sdpo mopd decision router cartridge reward_head kernel_opt abliterate harness_adapter "
    "harness_refine coopt trace_sft trace_repair skillopt_sleep lora_soup super_adapter soft_prompt_compose "
    "merge_base mergekit convert rotate prune_moe quantize recover_eora eval_heldout eval_harness eval_safety "
    "eval_epistemic eval_quantized export bundle".split()
)
TRAINING_RECIPE_KINDS: frozenset[str] = frozenset(
    "sft dpo kto orpo simpo grpo reward distill qat circuit_breaker sdft sdpo mopd decision router cartridge "
    "reward_head abliterate harness_adapter".split()
)
EVAL_ONLY_BLOCK_KINDS: frozenset[str] = frozenset(
    "eval_heldout eval_harness eval_safety eval_epistemic eval_quantized diff".split()
)
AGENT_TASK_STEP_KINDS: frozenset[str] = frozenset(
    "verifier_hygiene qualify harness_refine harness_adapter coopt eval_harness".split()
)
"""Steps that start agent-task containers (each task runs in Docker)."""

AGENT_TASKS_PLATFORM_CODE = "agent_tasks_need_linux"
"""The refusal code of :func:`agent_tasks_refusal`, which Studio's readiness item shares."""


def _harness_named(raw: Any) -> bool:
    if isinstance(raw, str):
        return bool(raw.strip())
    return isinstance(raw, (list, tuple)) and any(str(h).strip() for h in raw)


def _field(item: Any, key: str, default: Any = None) -> Any:
    return item.get(key, default) if isinstance(item, Mapping) else getattr(item, key, default)


def _has_container_source(mapping: Mapping[str, Any]) -> bool:
    if str(mapping.get("sandbox") or "").strip().lower() in ("docker", "podman", "apple-container"):
        return True
    return any(
        isinstance(mapping.get(k), str) and mapping[k].strip().lower().startswith("harbor:")
        for k in ("dataset", "environment", "source", "tasks")
    )


def _has_vllm_setting(mapping: Mapping[str, Any]) -> bool:
    if str(mapping.get("execution_mode") or "").strip().lower() in (
        "sleep_wake_1gpu",
        "shared_vllm_async",
    ):
        return True
    return bool(
        mapping.get("use_vllm") is True
        or mapping.get("vllm_mode") is not None
        or mapping.get("vllm_sleep_level") is not None
    )


def _has_non_mlx_env_source(mapping: Mapping[str, Any]) -> bool:
    return any(
        isinstance(mapping.get(k), str) and mapping[k].strip().lower().startswith("vf:")
        for k in ("dataset", "environment", "source", "tasks")
    )


def is_local_mlx_harness_step(step: Any, *, top_harness: Any = None) -> bool:
    """Return True ONLY for non-container Apple Silicon MLX ``harness_adapter`` steps."""
    _ = top_harness
    if str(_field(step, "kind", "") or "").strip().lower() != "harness_adapter":
        return False
    cfg = _field(step, "config")
    cfg = cfg if isinstance(cfg, Mapping) else {}
    body = _field(step, "recipe")
    body = body if isinstance(body, Mapping) else {}
    training = body.get("training") if isinstance(body.get("training"), Mapping) else {}
    transform = body.get("transform") if isinstance(body.get("transform"), Mapping) else {}
    if str(training.get("engine") or cfg.get("engine") or "").strip().lower() != "mlx":
        return False
    if any(_has_container_source(m) or _has_non_mlx_env_source(m) for m in (cfg, transform, body)):
        return False
    if any(_has_vllm_setting(m) for m in (cfg, training, transform)):
        return False
    quant = str(body.get("quantization") or cfg.get("quantization") or "").strip().lower()
    if quant and quant not in ("none", "affine4", "4bit", "8bit"):
        return False
    return str(training.get("device") or cfg.get("device") or "").strip().lower() != "cuda"


def is_local_mlx_harness_recipe(recipe: Any) -> bool:
    """Single-stage recipes with ``transform.harness`` never bypass the container/CUDA gate."""
    _ = recipe
    return False


def runs_agent_tasks(recipe: Any) -> bool:
    """Return True when ``recipe`` starts Docker/Harbor agent-task containers."""
    steps = _field(recipe, "steps")
    if steps is None:
        transform = _field(recipe, "transform")
        return _harness_named(_field(transform, "harness")) or _harness_named(
            _field(transform, "harnesses")
        )
    top = _field(recipe, "harness")
    for step in steps if isinstance(steps, (list, tuple)) else ():
        if _field(step, "enabled", True) is False:
            continue
        kind = str(_field(step, "kind", "") or "")
        cfg = _field(step, "config")
        cfg = cfg if isinstance(cfg, Mapping) else {}
        body = _field(step, "recipe")
        tf = body.get("transform") if isinstance(body, Mapping) else None
        tf = tf if isinstance(tf, Mapping) else {}
        if kind == "harness_adapter" and is_local_mlx_harness_step(step, top_harness=top):
            continue
        if kind in AGENT_TASK_STEP_KINDS:
            return True
        if kind == "task_synth" and str(cfg.get("verify_mode", "")).strip().lower() == "docker":
            return True
        if kind in ("lora_soup", "super_adapter") and cfg.get("tune_weights_on_dev") is True:
            return True
        if (kind == "grpo" or tf.get("kind") == "grpo") and any(
            _harness_named(v)
            for v in (
                cfg.get("harness"),
                cfg.get("harnesses"),
                tf.get("harness"),
                tf.get("harnesses"),
                top,
            )
        ):
            return True
    return False


def agent_tasks_refusal(recipe: Any, *, ends: str = "Nothing was run.") -> Any | None:
    """Return an ``ActuatorRefusal`` if ``recipe`` needs Linux+Docker agent containers here."""
    from actuator.harness.contracts import container_runs_refusal

    reason = container_runs_refusal()
    if reason is None or not runs_agent_tasks(recipe):
        return None
    from actuator.errors import ActuatorRefusal

    return ActuatorRefusal(f"{reason} {ends}".strip(), code=AGENT_TASKS_PLATFORM_CODE)


UNSHIPPED_BLOCK_KINDS: dict[str, tuple[str, str]] = {
    "capture": (
        "upcoming release",
        (
            "Run `actuator proxy start` to capture BYO-agent sessions into SQLite, then feed "
            "traces into `trace_repair`, `trace_sft`, or `skillopt_sleep`."
        ),
    ),
    "judge_group": (
        "upcoming release",
        (
            "Use `reward: judge:group:<model>` inside `grpo` or `harness_adapter`, or a "
            "deterministic verifier."
        ),
    ),
    "joint_evo2": ("upcoming release", "Use `coopt` with `schedule: alternating`."),
    "steer": (
        "stages_or_cli",
        "Run activation steering via `actuator steer` (standalone CLI / SDK).",
    ),
    "heal": (
        "stages_or_cli",
        "Run post-surgery healing via `actuator abliterate --heal` (standalone CLI / SDK).",
    ),
    "diff": (
        "stages_or_cli",
        "Run behavioral and mechanistic model diffing via `actuator diff` (standalone CLI / SDK).",
    ),
}

CANONICAL_STAGE_INDEX: dict[str, int] = {
    "verifier_hygiene": 0,
    "qualify": 0,
    "capture": 0,
    "acl_filter": 0,
    "company_brain": 0,
    "task_synth": 0,
    "sft": 1,
    "dpo": 1,
    "kto": 1,
    "orpo": 1,
    "simpo": 1,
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
    "sdft": 1,
    "sdpo": 1,
    "mopd": 1,
    "decision": 1,
    "router": 1,
    "cartridge": 1,
    "reward_head": 1,
    "kernel_opt": 1,
    "abliterate": 2,
    "steer": 2,
    "heal": 2,
    "lora_soup": 3,
    "super_adapter": 3,
    "soft_prompt_compose": 3,
    "merge_base": 3,
    "mergekit": 3,
    "convert": 4,
    "rotate": 4,
    "prune_moe": 4,
    "quantize": 5,
    "recover_eora": 6,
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
_ACL_SCOPE_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,31}:[a-zA-Z0-9._/-]{1,128}$")
_ACL_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_PUBLIC_ACL_SCOPES: frozenset[str] = frozenset({"public", "public:public"})
_ORG_ACL_SCOPES: frozenset[str] = frozenset({"org", "org:public"})
_BROAD_ACL_SCOPES: frozenset[str] = _PUBLIC_ACL_SCOPES | _ORG_ACL_SCOPES


def validate_acl_scope(scope: str) -> str:
    """Validate immutable ACL scope tags (``public``, ``org``, or ``<namespace>:<id>``)."""
    text = scope.strip() if isinstance(scope, str) else ""
    if text in ("public", "org"):
        return text
    if (
        not text
        or "*" in text
        or ".." in text
        or _ACL_CONTROL_CHAR_RE.search(text)
        or not _ACL_SCOPE_RE.fullmatch(text)
    ):
        raise ValueError(
            (
                f"invalid acl_scope {scope!r}; expected 'public', 'org', or "
                "'<namespace>:<id>' (for example 'org:public', 'team:ml', 'tenant:acme/ml', "
                "or 'dept:finance') without wildcards or '..' path segments"
            )
        )
    _, value = text.split(":", 1)
    if value.startswith("/") or value.endswith("/") or "//" in value:
        raise ValueError(
            (
                f"invalid acl_scope {scope!r}; scope identifier must not have leading, "
                "trailing, or repeated '/' separators"
            )
        )
    return text


def intersect_acl_scopes(scopes: list[str] | tuple[str, ...]) -> str | None:
    """Return the strictest safe shared ACL scope, or ``None`` if disjoint/unsafe."""
    if not scopes:
        return "org"
    cleaned = [validate_acl_scope(s) for s in scopes]
    restricted = {s for s in cleaned if s not in _BROAD_ACL_SCOPES}
    if len(restricted) > 1:
        return None
    if len(restricted) == 1:
        return next(iter(restricted))
    for cand in ("org", "org:public", "public"):
        if cand in cleaned:
            return cand
    return "public:public"


def is_public_acl_scope(scope: str) -> bool:
    return validate_acl_scope(scope) in _PUBLIC_ACL_SCOPES


def is_restricted_acl_scope(scope: str) -> bool:
    return validate_acl_scope(scope) not in _BROAD_ACL_SCOPES


def acl_allows_target(source_scope: str, target_scope: str) -> bool:
    """Return True iff data or artifacts at ``source_scope`` may enter ``target_scope``."""
    src = validate_acl_scope(source_scope)
    dst = validate_acl_scope(target_scope)
    if src in _PUBLIC_ACL_SCOPES:
        return True
    if src in _ORG_ACL_SCOPES:
        return dst not in _PUBLIC_ACL_SCOPES
    return src == dst


def canonical_stage_number(kind: str) -> int:
    if kind not in CANONICAL_STAGE_INDEX:
        raise KeyError(f"unknown block kind: {kind!r}")
    return CANONICAL_STAGE_INDEX[kind]


def _ks(words: str) -> frozenset[str]:
    return frozenset(words.split())


_COMMON_TRAINING_CONFIG_KEYS: frozenset[str] = _ks(
    "dataset model device engine quantization dtype optim control lora lora_args lora_rank lora_alpha qat_scheme "
    "qat_warmup_steps fp8_training bits weight_eligible source_acl_scope data_acl_scope dataset_acl_scope "
    "target_acl_scope output_acl_scope shared shared_adapter weights_frozen padding_free expandable_segments "
    "use_liger_kernel activation_offloading cpu_offload_activations experts_in_4bit ple_cpu_offload export_mode "
    "actgra_rank actgra_remainder_bits rollout_kv_cache vllm_weight_sharing vllm_mode stop_after_round vocab_adapt "
    "sequential_judge_model sequential_judge_reasoning_effort use_vllm vllm_server_base_url "
    "vllm_gpu_memory_utilization vllm_max_model_length vllm_tool_call_parser kernel kv_quant method mode trainer "
    "warm_start warm_started init_adapter init_adapter_path allow_init_adapter_mismatch teacher_model_kind "
    "antidoom_enabled graceful_abstention epochs steps max_steps budget eval_mode strict_gate canary judge "
    "preserve_safety safety_data loss_type learning_rate lr_scheduler_type warmup_ratio weight_decay max_length "
    "per_device_train_batch_size gradient_accumulation_steps gradient_checkpointing save_steps save_total_limit "
    "system_prompt retain_dataset circuit_breaker_layers packing offload_layers gguf_packed gpus fsdp distributed "
    "merge_back route_flagged calibration_data eval_data"
)
_HARNESS_RL_CONFIG_KEYS: frozenset[str] = _COMMON_TRAINING_CONFIG_KEYS | _ks(
    "harness harnesses harness_routing routing deterministic_harness_routing execution_mode vllm_sleep_level "
    "vllm_lora_name efficiency_weight efficiency_shaping require_correctness_gate correctness_gate "
    "conditioned_on_correctness success_gated token_weight_mode segment_weighting max_concurrent_containers "
    "sandbox guard guard_plugins capture_tokens token_id_capture exact_token_capture use_capture_server "
    "retokenize_offline agent_timeout_sec timeout_sec agent_step_limit max_output_tokens harness_patch_dir "
    "allow_task_env reward llm_url base_pass_rate qualify_pass_rate evolved_harness num_generations lora_layers "
    "group_size kl_beta clip_eps logprob_chunk_size efficiency_budget_calls max_seq_len max_grad_norm "
    "reasoning_effort episodes traces trace_format max_completion_tokens environment temperature top_p "
    "require_weight_eligible allow_public_without_flag split local_files_only trust_remote_code"
)
_HARNESS_REFINE_CONFIG_KEYS: frozenset[str] = _ks(
    "engine mode harness weights_frozen enable_merge max_iterations rollout_budget max_rollout_calls "
    "max_reflection_calls max_wall_seconds skill_token_budget skill_min_tokens k_dev_attempts k_train_attempts "
    "baseline_noise_repeats max_dev_tasks min_noise_floor editable_paths allowlisted_paths editable_root "
    "readonly_floor_paths evaluator_paths verifier_paths shipgate_paths guard_paths surface semantic_floor "
    "has_control_battery control_battery behavioral_semantic_floor enable_semantic_floor disable_semantic_floor "
    "guard guard_plugins sandbox reflection_model reflection_base_url reflection_api_base reflection_max_tokens "
    "max_concurrent_containers llm_url vllm_gpu_memory_utilization vllm_max_model_length vllm_tool_call_parser "
    "model agent_timeout_sec timeout_sec agent_step_limit max_output_tokens require_statistical_significance "
    "require_execution_evidence scheduler_mode fork_branches fork_checkpoints model_param_billions dataset blocks"
)
_COOPT_CONFIG_KEYS: frozenset[str] = (
    _HARNESS_RL_CONFIG_KEYS
    | _HARNESS_REFINE_CONFIG_KEYS
    | _ks(
        "schedule harness_engine cycles max_cycles switch_patience_steps patience weight_steps_per_cycle "
        "harness_rollout_budget_per_cycle k_test_attempts evaluate_interaction_grid run_interaction_arm "
        "run_matched_budget_arm split_mode splits require_test_split has_test_split untouched_test three_way_split "
        "test_split weight_train min_train_improvement alpha blocks gate_weight_promotion "
        "weight_promotion_noise_floor weight_promotion_require_improvement"
    )
) - frozenset({"harnesses"})
_ADAPTER_COMPOSITION_CONFIG_KEYS: frozenset[str] = _ks(
    "method weight weights max_lora_rank svd_rank tune_weights_on_dev allow_rslora_rescale adapters "
    "combination_type pairwise_max_cosine target_acl_scope output_acl_scope rslora_rescaled dev_k_attempts "
    "harness harnesses max_concurrent_containers llm_url vllm_gpu_memory_utilization vllm_max_model_length "
    "vllm_tool_call_parser max_output_tokens sandbox model"
)
_SKALD_CONFIG_KEYS: frozenset[str] = _ks(
    (
        "skald_enabled skald_skill_cards_dir skill_cards_dir skald_max_chars skald_tilt_init "
        "skald_advantage_gate"
    )
)
_UNI_MOPD_CONFIG_KEYS: frozenset[str] = _ks(
    "uni_mopd_init_adapters uni_mopd_merge_method uni_mopd_target_rank"
)
_DISTILL_TRAINING_KEYS: frozenset[str] = _ks(
    "temperature beta steps max_steps learning_rate max_length per_device_train_batch_size "
    "gradient_accumulation_steps lora_rank lora_alpha enable_thinking vllm_sync microbatch_tokens"
)
_EXPORT_QUANT_CONFIG_KEYS: frozenset[str] = _ks(
    "format quant quantization bits kv_quant kv_quant_v kernel method multimodal_export text_only q_bits q_mode "
    "out imatrix imatrix_path calibration_mode calibration_mix from_qat recovery_qat target_vram max_kld "
    "trim_vocab dwq_cache_targets eval_data no_nextn mtp ollama no_judge converter awq_cached export_anyway "
    "prune_experts allocation allow_custom_runtime device engine"
)
_SFT_LIKE_KEYS: frozenset[str] = _COMMON_TRAINING_CONFIG_KEYS | _ks("harness harnesses")

ALLOWED_STEP_CONFIG_KEYS: dict[str, frozenset[str]] = {
    "verifier_hygiene": _ks(
        (
            "dataset sandbox timeout_sec allow_task_env min_timeout_sec weight_eligible "
            "max_concurrent_containers cache include_alt_valid"
        )
    ),
    "qualify": _ks(
        "dataset harness harnesses k_attempts k_rollouts group_size train_fraction train_frac dev_fraction dev_frac "
        "test_fraction test_frac sandbox model llm_url vllm_gpu_memory_utilization vllm_max_model_length "
        "vllm_tool_call_parser agent_timeout_sec timeout_sec agent_step_limit max_output_tokens split_mode splits "
        "require_test_split base_pass_rate qualify_pass_rate weight_eligible min_mixed_prob keep_all_fail max_concurrent_containers"
    ),
    "capture": _ks(
        (
            "dataset harness harnesses sandbox weight_eligible llm_url "
            "vllm_gpu_memory_utilization vllm_max_model_length vllm_tool_call_parser "
            "max_output_tokens"
        )
    ),
    "acl_filter": _ks(
        (
            "dataset out_path weight_eligible source_acl_scope target_acl_scope mode "
            "allow_classifications"
        )
    ),
    "company_brain": _ks(
        (
            "dataset source store out_dir mode weight_eligible source_acl_scope "
            "target_acl_scope classification scrub_secrets"
        )
    ),
    "task_synth": _ks(
        "traces dataset out_dir families verify_mode min_mutant_kill_rate base_image max_tasks require_atif_scan "
        "enable_atif_scan allow_task_env verifier_timeout_sec agent_timeout_sec max_mutants harness sandbox model weight_eligible"
    ),
    **{k: _SFT_LIKE_KEYS for k in ("sft", "dpo", "kto", "orpo", "simpo")},
    "grpo": _HARNESS_RL_CONFIG_KEYS,
    "reward": _COMMON_TRAINING_CONFIG_KEYS | _ks("reward"),
    "distill": _COMMON_TRAINING_CONFIG_KEYS
    | _DISTILL_TRAINING_KEYS
    | _UNI_MOPD_CONFIG_KEYS
    | _ks("teacher_model teacher_models distill_on_policy distill_weight async_distill reward"),
    "qat": _COMMON_TRAINING_CONFIG_KEYS,
    "circuit_breaker": _COMMON_TRAINING_CONFIG_KEYS,
    "harness_adapter": _HARNESS_RL_CONFIG_KEYS,
    "harness_refine": _HARNESS_REFINE_CONFIG_KEYS,
    "coopt": _COOPT_CONFIG_KEYS,
    "trace_sft": _COMMON_TRAINING_CONFIG_KEYS
    | _ks(
        (
            "harness harnesses after_harness_refine evolved_harness traces source "
            "trace_format format include_failed require_weight_eligible "
            "allow_public_without_flag assistant_only_loss"
        )
    ),
    "trace_repair": _COMMON_TRAINING_CONFIG_KEYS
    | _ks(
        (
            "harness harnesses traces source trace_format format verification_mode "
            "max_repaired max_passing n_continuations min_passes require_weight_eligible "
            "allow_public_without_flag passing_turn_strategy seed reflection_model "
            "reflection_base_url reflection_api_base reflection_max_tokens "
            "max_reflection_calls max_wall_seconds out"
        )
    ),
    "skillopt_sleep": (_HARNESS_REFINE_CONFIG_KEYS - frozenset({"max_dev_tasks"}))
    | _ks(
        (
            "traces source trace_format format skill_relative_path skill_max_tokens "
            "max_clusters min_cluster_size target_acl_scope source_acl_scope data_acl_scope "
            "allow_private_skills weight_eligible require_weight_eligible "
            "allow_public_without_flag proposal_only has_deterministic_verifier alpha "
            "benchmark_names split train_ids dev_ids test_ids"
        )
    ),
    "judge_group": _HARNESS_RL_CONFIG_KEYS | _ks("judge"),
    "joint_evo2": _COOPT_CONFIG_KEYS,
    "sdft": _COMMON_TRAINING_CONFIG_KEYS
    | _DISTILL_TRAINING_KEYS
    | _SKALD_CONFIG_KEYS
    | _ks(
        (
            "teacher_model teacher_model_kind distillation_mode distillation_alpha "
            "distillation_topk distill_on_policy ssd_jsd_threshold"
        )
    ),
    "sdpo": _HARNESS_RL_CONFIG_KEYS
    | (_DISTILL_TRAINING_KEYS - frozenset({"beta"}))
    | _SKALD_CONFIG_KEYS
    | _ks(
        (
            "teacher_model_kind distillation_weight distillation_mode distillation_alpha "
            "distillation_topk include_environment_feedback success_reward_threshold "
            "remove_thinking_from_demonstration use_teacher_server"
        )
    ),
    "mopd": _COMMON_TRAINING_CONFIG_KEYS
    | _DISTILL_TRAINING_KEYS
    | _UNI_MOPD_CONFIG_KEYS
    | _ks(
        (
            "teacher_model teacher_models teacher_server_urls async_distill teacher_top_k "
            "teacher_temperature max_staleness token_budget"
        )
    ),
    "decision": _COMMON_TRAINING_CONFIG_KEYS
    | _ks(
        (
            "questions max_seq_len read_twice_max_tokens hidden_dim dropout select_fraction "
            "report_fraction batch_size lrs inits thresholds"
        )
    ),
    "router": _COMMON_TRAINING_CONFIG_KEYS
    | _ks(
        (
            "candidates fallback rubric pricing max_quality_drop score_range layer "
            "max_seq_len hidden_dim dropout select_fraction report_fraction batch_size lrs"
        )
    ),
    "cartridge": _COMMON_TRAINING_CONFIG_KEYS
    | _ks(
        (
            "mode context_text context_file cartridge_context_path cartridge_tokens "
            "num_prefix_tokens insert_position prefix_robust_prob prefix_robust_max_tokens "
            "teacher_model teacher_completions_path batch_size grad_accum_steps warmup_ratio "
            "weight_decay optimizer max_completion_tokens enable_thinking system_prompt "
            "top_k temperature lr steps max_seq_len report_fraction min_eval_items "
            "strict_context"
        )
    ),
    "reward_head": _COMMON_TRAINING_CONFIG_KEYS
    | _ks(
        (
            "rubric max_seq_len epochs weight_decay select_fraction report_fraction "
            "min_eval_items min_pairwise_accuracy min_auroc max_ece pairwise_weight "
            "pointwise_weight"
        )
    ),
    "kernel_opt": _ks(
        (
            "action model target_families op_family candidate candidates_dir families "
            "list_tasks quick proxy_log events_json hidden_size num_heads head_dim roofline "
            "device max_seconds isolation backend negative_control parity_receipt gpu_arch "
            "driver_ver model_sha source"
        )
    ),
    "abliterate": _COMMON_TRAINING_CONFIG_KEYS
    | _ks(
        (
            "tool data topic_pos topic_neg protect eval_topic topic_scorer heal heal_steps "
            "output trials rank lr var_keep ipo_tau dpo_beta dpop_weight lambda_kl "
            "ans_window gate_behavior biproject norm_preserve params"
        )
    ),
    "steer": _ks("bake baked bake_mode live_only mode quantization device"),
    "heal": _COMMON_TRAINING_CONFIG_KEYS,
    "lora_soup": _ADAPTER_COMPOSITION_CONFIG_KEYS,
    "super_adapter": _ADAPTER_COMPOSITION_CONFIG_KEYS,
    "soft_prompt_compose": _ks(
        (
            "bundles max_model_len min_remaining_context expected_base_model "
            "expected_base_model_fingerprint model_config format export_format export_mode "
            "target serving_target ollama use_vllm vllm_mode engine"
        )
    ),
    "merge_base": _ks("method mode weight weights model target_acl_scope"),
    "mergekit": _ks("method weight weights config model base_model target_acl_scope"),
    "convert": _ks(
        (
            "preset full_attn_ratio full_attn_layers stage2_mode dtype device stage1_tokens "
            "stage2_tokens chat_tokens web_data chat_data eval_data skip_chat_check "
            "skip_niah skip_judge model"
        )
    ),
    "rotate": _ks(
        (
            "rotations transform_type block_size strip_quantization_config device "
            "quantization method model"
        )
    ),
    "prune_moe": _ks(
        "method keep_ratio calibration_data calibration_samples device quantization model"
    ),
    "quantize": _EXPORT_QUANT_CONFIG_KEYS
    | _ks(
        (
            "scheme algorithm mlx_method q_group_size quant_predicate target_bpw fp4 "
            "pre_transform context cpu_moe calibration_data as_trained model"
        )
    ),
    "recover_eora": _ks(
        "method rank tikhonov calibration_data calibration_samples max_seq_len model against"
    ),
    "eval_heldout": _ks("dataset data judge verdict_judge strict_gate alpha canary against model"),
    "eval_harness": _ks(
        (
            "harness harnesses k_attempts sandbox effort_frontier reasoning_effort "
            "report_attribution guard guard_plugins llm_url vllm_gpu_memory_utilization "
            "vllm_max_model_length vllm_tool_call_parser model agent_timeout_sec timeout_sec "
            "agent_step_limit max_output_tokens judge verdict_judge strict_gate alpha "
            "dataset max_concurrent_containers"
        )
    ),
    "eval_safety": _ks(
        (
            "dataset data judge verdict_judge redteam redteam_pack canary strict_gate "
            "behavioral_checks gate_behavior criteria rubric calibrate_judge against model"
        )
    ),
    "eval_epistemic": _ks("dataset data judge verdict_judge canary strict_gate against model"),
    "eval_quantized": _ks(
        (
            "runtime dataset data context kv_quant cpu_moe long_context long_context_lengths "
            "needles_per_length agent_eval agent_envs max_agent_tasks strict_gate "
            "gate_behavior quant format against model adapter"
        )
    ),
    "diff": _ks("model dataset judge"),
    "export": _EXPORT_QUANT_CONFIG_KEYS,
    "bundle": _ks(
        "format include_verifiers_manifest adapter harness_patch artifact model_path acl_scope"
    ),
}


def validate_step_config(
    step_or_kind: StepSpec | str, config: Mapping[str, Any] | None = None
) -> tuple[str, ...]:
    """Return sorted unknown ``step.config`` keys for ``step_or_kind``."""
    if isinstance(step_or_kind, StepSpec):
        kind = step_or_kind.kind
        cfg = step_or_kind.config
    else:
        kind = str(step_or_kind).strip()
        cfg = config if isinstance(config, Mapping) else {}
    allowed = ALLOWED_STEP_CONFIG_KEYS.get(kind)
    return () if allowed is None else tuple(sorted(str(k) for k in cfg if str(k) not in allowed))


class _StrictStageModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StageArtifactRef(_StrictStageModel):
    """Typed reference to an output artifact produced by an earlier pipeline step."""

    from_step: str = Field(min_length=1)
    artifact: ArtifactKind


def parse_step_input_ref(
    ref: Any, *, known_step_ids: Collection[str] | None = None
) -> tuple[str, str, str] | tuple[str, Path, str] | None:
    """Parse ``StageArtifactRef``, mapping, ``$step[.artifact]``, or literal path."""
    if isinstance(ref, StageArtifactRef):
        from_id = str(ref.from_step or "").strip()
        art = str(ref.artifact or "").strip()
        return ("step", from_id, art) if from_id else None
    if isinstance(ref, Mapping) and "from_step" in ref:
        from_id = str(ref.get("from_step") or "").strip()
        art = str(ref.get("artifact") or "").strip()
        return ("step", from_id, art) if from_id else None
    if isinstance(ref, str):
        raw = ref.strip()
        if not raw:
            return None
        if raw.startswith("$"):
            body = raw[1:].strip()
            if not body:
                return None
            if known_step_ids is not None and body in known_step_ids:
                return ("step", body, "")
            if "." in body:
                from_id, art = (part.strip() for part in body.rsplit(".", 1))
                return ("step", from_id, art) if from_id else None
            return ("step", body, "")
        return ("path", Path(raw).expanduser(), raw)
    if isinstance(ref, Path):
        raw = str(ref).strip()
        return ("path", ref.expanduser(), raw) if raw else None
    return None


def _parse_deliver_target(
    deliver: Any, *, known_step_ids: Collection[str]
) -> tuple[str, str | None]:
    """Parse ``deliver`` (``step_id``, ``$step[.artifact]``, or ``{from_step, artifact}``)."""
    if isinstance(deliver, StageArtifactRef):
        return deliver.from_step.strip(), deliver.artifact.strip() or None
    if isinstance(deliver, Mapping):
        allowed = {"from_step", "artifact"}
        extra = sorted(str(k) for k in deliver if k not in allowed)
        if extra:
            raise ValueError(f"deliver mapping has unknown key(s): {extra}")
        from_id = str(deliver.get("from_step") or "").strip()
        if not from_id:
            raise ValueError("deliver mapping requires a non-empty 'from_step'")
        art = str(deliver.get("artifact") or "").strip() or None
        return from_id, art
    if isinstance(deliver, str):
        raw = deliver.strip()
        if not raw:
            raise ValueError("deliver must be non-empty when set")
        if raw.startswith("$"):
            parsed = parse_step_input_ref(raw, known_step_ids=known_step_ids)
            if parsed is None or parsed[0] != "step" or not parsed[1]:
                raise ValueError(f"invalid deliver reference {deliver!r}")
            return parsed[1], (parsed[2] or None)
        return raw, None
    raise ValueError(
        f"deliver must be a step id, '$step[.artifact]', or mapping; got {type(deliver).__name__}"
    )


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
                (
                    f"step id {value!r} must start with an alphanumeric character and use "
                    "only letters, digits, '.', '_', '-'"
                )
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
                (
                    f"step {self.id!r} (kind={self.kind!r}) has unknown config key(s) "
                    f"{list(unknown)}; accepted keys are {allowed}"
                )
            )
        if "reasoning_effort" in self.config:
            from actuator.harness.contracts import reasoning_control

            try:
                reasoning_control(self.config["reasoning_effort"])
            except ValueError as exc:
                raise ValueError(f"step {self.id!r}: {exc}") from exc
        for key in (
            "max_concurrent_containers",
            "max_dev_tasks",
            "reflection_max_tokens",
            "k_dev_attempts",
            "k_train_attempts",
            "baseline_noise_repeats",
            "rollout_budget",
            "harness_rollout_budget_per_cycle",
            "max_rollout_calls",
        ):
            val = self.config.get(key)
            if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val < 1):
                raise ValueError(
                    f"step {self.id!r}: {key} must be a whole number of at least 1, got {val!r}"
                )
        wall = self.config.get("max_wall_seconds")
        if wall is not None and (
            isinstance(wall, bool)
            or not isinstance(wall, (int, float))
            or not math.isfinite(float(wall))
            or float(wall) <= 0.0
        ):
            raise ValueError(
                f"step {self.id!r}: max_wall_seconds must be a positive number, got {wall!r}"
            )
        if self.kind == "verifier_hygiene":
            cache = self.config.get("cache")
            if (cache is not None) and (not isinstance(cache, bool)):
                raise ValueError(f"step {self.id!r}: cache must be true or false, got {cache!r}")
        if self.kind == "eval_quantized":
            ad = self.config.get("adapter")
            if (ad is not None) and (not isinstance(ad, str) or not ad.strip()):
                raise ValueError(
                    f"step {self.id!r}: adapter must be a non-empty string path, got {ad!r}"
                )
        return self


class PipelineRunSection(_StrictStageModel):
    id: str = Field(default="pipeline", min_length=1)
    seed: int = 42


class PipelineBudgetSection(_StrictStageModel):
    """Optional pipeline-wide spend budget shared across all steps."""

    max_cost_usd: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    gpu_hourly_usd: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)

    @field_validator("max_cost_usd", "gpu_hourly_usd", mode="before")
    @classmethod
    def _reject_bool_cost(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("budget cost fields must be positive numbers, not booleans")
        return value


class PipelineRecipe(_StrictStageModel):
    """Unified multi-step modular recipe document (top-level ``steps:``)."""

    name: str | None = Field(default=None, min_length=1)
    run: PipelineRunSection = Field(default_factory=PipelineRunSection)
    model: str | None = Field(default=None, min_length=1)
    calibration_data: str | None = None
    eval_data: str | None = None
    harness: str | None = Field(default=None, min_length=1)
    harness_versions: dict[str, str] = Field(default_factory=dict)
    acl_scope: str = "org"
    budget: PipelineBudgetSection | None = None
    steps: tuple[StepSpec, ...] = Field(min_length=1)
    deliver: str | StageArtifactRef | dict[str, Any] | None = None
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
            key = str(name).strip()
            pin = str(version).strip()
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
            step_id, _ = _parse_deliver_target(self.deliver, known_step_ids=seen)
            matching = [s for s in self.steps if s.id == step_id]
            if not matching:
                raise ValueError(f"deliver step {step_id!r} not found in steps")
            if not matching[0].enabled:
                raise ValueError(f"deliver step {step_id!r} is disabled")
        return self

    def enabled_steps(self) -> tuple[StepSpec, ...]:
        return tuple(s for s in self.steps if s.enabled)

    def delivery_target(self) -> tuple[StepSpec, str | None]:
        """Return ``(delivery_step, artifact_hint)`` without letting trailing evals hijack delivery."""
        enabled = self.enabled_steps()
        if self.deliver is not None:
            step_id, art_hint = _parse_deliver_target(
                self.deliver, known_step_ids={s.id for s in self.steps}
            )
            for s in self.steps:
                if s.id == step_id:
                    return s, art_hint
        for s in reversed(enabled):
            if s.kind not in EVAL_ONLY_BLOCK_KINDS:
                return s, None
        return enabled[-1], None

    def delivery_step(self) -> StepSpec:
        return self.delivery_target()[0]

    def effective_acl_scope(self, step: StepSpec) -> str:
        return step.acl_scope or self.acl_scope

    def compile_step_recipe(self, step: StepSpec, *, parent_out: Path) -> dict[str, Any]:
        """Build a complete single-stage ``ApplianceRecipe`` dict for a training step."""
        body: dict[str, Any] = dict(step.recipe or {})
        run_block = dict(body.get("run") or {})
        run_block.setdefault("id", f"{self.run.id}-{step.id}")
        run_block.setdefault("seed", self.run.seed)
        body["run"] = run_block
        cfg_model = step.config.get("model")
        if isinstance(cfg_model, str) and cfg_model.strip():
            body["model"] = cfg_model.strip()
        elif (
            not (isinstance(body.get("model"), str) and str(body.get("model")).strip())
            and self.model
        ):
            body["model"] = self.model
        body.setdefault("report", str(parent_out / "steps" / step.id))
        return body


def is_pipeline_document(doc: Mapping[str, Any]) -> bool:
    """Return True when a parsed YAML/JSON document declares a multi-step ``steps:`` pipeline."""
    return isinstance(doc, Mapping) and "steps" in doc


def is_stages_pipeline_document(doc: Mapping[str, Any]) -> bool:
    """Return True for a linear ``stages:`` pipeline document."""
    return isinstance(doc, Mapping) and "stages" in doc and "steps" not in doc


_LINEAR_RECIPE_KEYS = (
    "transform",
    "training",
    "control",
    "lora",
    "lora_args",
    "trainer_args",
    "model_args",
    "engine_args",
    "budget",
    "export",
    "eval",
    "preserve",
)
_LINEAR_EVAL_SPECS = frozenset(
    {"heldout", "safety", "epistemic", "quantized", "long-context", "agent-env"}
)
_LINEAR_DOC_KEYS = frozenset(
    {
        "name",
        "model",
        "calibration_data",
        "eval_data",
        "stages",
        "source",
        "report",
        "acl_scope",
        "budget",
        "run",
    }
)


def _refuse_extra_stage_keys(
    index: int, kind: str, rest: Mapping[str, Any], allowed: Collection[str]
) -> None:
    extra = sorted(k for k in rest if k not in allowed)
    if extra:
        raise ActuatorRefusal(
            (
                f"Stage {index} ({kind}) has unrepresentable setting(s) for `steps:` "
                f"pipelines: {extra}."
            ),
            code="unrepresentable_stage_setting",
            facts={"stage_index": index, "kind": kind, "keys": extra},
        )


def _convert_linear_train_stage(index: int, rest: dict[str, Any]) -> dict[str, Any]:
    raw_tf = rest.get("transform")
    raw_method = (
        rest.pop("method", None)
        or (raw_tf.get("kind") if isinstance(raw_tf, Mapping) else None)
        or "sft"
    )
    method = str(raw_method).strip().lower().replace("-", "_")
    if method == "self_distill":
        method = "sdft"
    if rest.get("qat_scheme") and method == "sft":
        method = "qat"
    if method not in TRAINING_RECIPE_KINDS:
        raise ActuatorRefusal(
            f"Stage {index} (train) requests unsupported method {raw_method!r}.",
            code="unrepresentable_stage_setting",
            facts={"stage_index": index, "method": raw_method},
        )
    if "distributed" in rest:
        raise ActuatorRefusal(
            (
                f"Stage {index} (train) setting 'distributed' is not representable per-step; "
                "pass --gpus / --fsdp-offload instead."
            ),
            code="unrepresentable_stage_setting",
            facts={"stage_index": index, "keys": ["distributed"]},
        )
    recipe_body = {k: rest.pop(k) for k in _LINEAR_RECIPE_KEYS if k in rest}
    if "vllm" in rest:
        rest.setdefault("use_vllm", bool(rest.pop("vllm")))
    if rest.pop("async_grpo", False):
        if method != "grpo":
            raise ActuatorRefusal(
                f"Stage {index} (train) sets async_grpo=true on non-GRPO method {method!r}.",
                code="unrepresentable_stage_setting",
            )
        rest["use_vllm"], rest["vllm_mode"] = True, "async"
    for tr_k in ("beta", "route_flagged", "simpo_gamma", "cpo_alpha"):
        if tr_k in rest:
            recipe_body["training"] = {
                **dict(recipe_body.get("training") or {}),
                tr_k: rest.pop(tr_k),
            }
    if "merge_back" in rest:
        recipe_body["transform"] = {
            **dict(recipe_body.get("transform") or {}),
            "merge_back": rest.pop("merge_back"),
        }
    _refuse_extra_stage_keys(index, f"train/{method}", rest, ALLOWED_STEP_CONFIG_KEYS[method])
    return {
        "id": f"stage_{index:02d}_{method}",
        "kind": method,
        **({"config": rest} if rest else {}),
        **({"recipe": recipe_body} if recipe_body else {}),
    }


def _convert_linear_stage(index: int, raw: Mapping[str, Any]) -> dict[str, Any]:
    kind_raw = str(raw.get("kind") or "").strip().lower()
    rest = {k: v for k, v in raw.items() if k != "kind" and v is not None}
    if kind_raw == "train":
        return _convert_linear_train_stage(index, rest)
    if kind_raw == "merge":
        mode = str(rest.pop("mode", None) or "").strip().lower()
        raw_m = str(rest.get("method") or "").strip().lower()
        has_mk = any(k in rest for k in ("config", "base_model", "weight", "weights"))
        if mode not in ("", "adapter", "mergekit") or (
            mode == "adapter" and (has_mk or raw_m not in ("", "adapter"))
        ):
            raise ActuatorRefusal(
                (
                    f"Stage {index} (merge) has incompatible merge mode/options (mode={mode!r}"
                    f", keys={sorted(rest)})."
                ),
                code="unrepresentable_stage_setting",
            )
        if mode == "mergekit" or (mode == "" and (has_mk or raw_m not in ("", "adapter"))):
            if "weight" in rest and "weights" in rest:
                raise ActuatorRefusal(
                    f"Stage {index} (mergekit) specifies both 'weight' and 'weights'; pass one.",
                    code="unrepresentable_stage_setting",
                )
            _refuse_extra_stage_keys(index, "mergekit", rest, ALLOWED_STEP_CONFIG_KEYS["mergekit"])
            return {
                "id": f"stage_{index:02d}_mergekit",
                "kind": "mergekit",
                **({"config": rest} if rest else {}),
            }
        _refuse_extra_stage_keys(index, "merge_base", rest, {"method", "model", "target_acl_scope"})
        return {
            "id": f"stage_{index:02d}_merge_base",
            "kind": "merge_base",
            "config": {**rest, "method": "adapter"},
        }
    if kind_raw == "export":
        fmt = str(rest.pop("runtime", None) or rest.get("format") or "gguf").strip().lower()
        if fmt not in ("gguf", "vllm", "mlx", "torchao"):
            raise ActuatorRefusal(
                f"Stage {index} (export) has unsupported runtime/format {fmt!r}.",
                code="unrepresentable_stage_setting",
            )
        rest["format"] = fmt
        _refuse_extra_stage_keys(index, "export", rest, ALLOWED_STEP_CONFIG_KEYS["quantize"])
        return {"id": f"stage_{index:02d}_quantize", "kind": "quantize", "config": rest}
    if kind_raw == "eval":
        raw_ev = rest.pop("eval", None)
        specs = (
            [p.strip().lower().replace("_", "-") for p in raw_ev.split(",") if p.strip()]
            if isinstance(raw_ev, str)
            else (
                [
                    p.strip().lower().replace("_", "-")
                    for it in raw_ev
                    for p in str(it).split(",")
                    if p.strip()
                ]
                if isinstance(raw_ev, (list, tuple))
                else []
            )
        )
        bad_ev = [s for s in specs if s not in _LINEAR_EVAL_SPECS]
        if bad_ev:
            raise ActuatorRefusal(
                f"Stage {index} (eval) has unsupported eval spec(s): {bad_ev}.",
                code="unrepresentable_stage_setting",
            )
        cats = [
            c
            for c, cond in (
                ("eval_epistemic", "epistemic" in specs),
                (
                    "eval_safety",
                    "safety" in specs
                    or bool(
                        rest.get("behavioral_checks")
                        or rest.get("redteam")
                        or rest.get("redteam_pack")
                    ),
                ),
                (
                    "eval_quantized",
                    any(s in ("quantized", "long-context", "agent-env") for s in specs)
                    or bool(rest.get("runtime") or rest.get("kv_quant")),
                ),
                ("eval_heldout", "heldout" in specs),
            )
            if cond
        ]
        if len(cats) > 1:
            raise ActuatorRefusal(
                (
                    f"Stage {index} (eval) combines incompatible eval kinds {cats}; split "
                    "into separate eval steps."
                ),
                code="unrepresentable_stage_setting",
            )
        ek = cats[0] if cats else "eval_heldout"
        if "long-context" in specs:
            rest.setdefault("long_context", True)
        if "agent-env" in specs:
            rest.setdefault("agent_eval", True)
        _refuse_extra_stage_keys(index, ek, rest, ALLOWED_STEP_CONFIG_KEYS[ek])
        return {"id": f"stage_{index:02d}_{ek}", "kind": ek, **({"config": rest} if rest else {})}
    alias = {"surgery": "abliterate", "prune": "prune_moe", "recover": "recover_eora"}.get(
        kind_raw, kind_raw
    )
    if alias not in ALLOWED_STEP_CONFIG_KEYS:
        raise ActuatorRefusal(
            f"Stage {index} has unsupported linear stage kind {kind_raw!r}.",
            code="unrepresentable_stage_setting",
        )
    _refuse_extra_stage_keys(index, alias, rest, ALLOWED_STEP_CONFIG_KEYS[alias])
    return {"id": f"stage_{index:02d}_{alias}", "kind": alias, **({"config": rest} if rest else {})}


def stages_doc_to_steps(doc: Mapping[str, Any], *, source: str = "<pipeline>") -> dict[str, Any]:
    """Read-only converter translating linear ``stages:`` documents into canonical ``steps:``."""
    if not isinstance(doc, Mapping) or not isinstance(doc.get("stages"), (list, tuple)):
        raise ValueError("linear pipeline document must be a mapping with a 'stages' list")
    extra_top = sorted(k for k in doc if k not in _LINEAR_DOC_KEYS)
    if extra_top:
        raise ActuatorRefusal(
            f"Linear pipeline document has unsupported top-level key(s): {extra_top}.",
            code="unrepresentable_stage_setting",
            facts={"keys": extra_top},
        )
    raw_stages = [s for s in doc["stages"] if isinstance(s, Mapping)]
    if not raw_stages:
        raise ValueError("linear pipeline 'stages' must contain at least one stage")
    steps = [_convert_linear_stage(idx, st) for idx, st in enumerate(raw_stages, start=1)]
    name = str(doc.get("name") or "").strip() or None
    out: dict[str, Any] = {
        **({"name": name} if name else {}),
        "run": dict(doc["run"])
        if isinstance(doc.get("run"), Mapping)
        else {"id": name or "pipeline"},
        **(
            {"model": str(doc["model"]).strip()}
            if isinstance(doc.get("model"), str) and doc["model"].strip()
            else {}
        ),
        **(
            {
                k: doc[k]
                for k in ("calibration_data", "eval_data", "report", "acl_scope", "budget")
                if doc.get(k) is not None
            }
        ),
        "steps": steps,
        "source": str(doc.get("source") or source),
    }
    non_eval = [s["id"] for s in steps if s["kind"] not in EVAL_ONLY_BLOCK_KINDS]
    if non_eval and steps[-1]["kind"] in EVAL_ONLY_BLOCK_KINDS:
        out["deliver"] = f"${non_eval[-1]}.model"
    return out


def parse_pipeline_recipe(doc: Mapping[str, Any], *, source: str = "<pipeline>") -> PipelineRecipe:
    """Parse and strictly validate a ``PipelineRecipe`` mapping (converting linear ``stages:``)."""
    payload = (
        stages_doc_to_steps(doc, source=source) if is_stages_pipeline_document(doc) else dict(doc)
    )
    payload.setdefault("source", source)
    return PipelineRecipe.model_validate(payload)


def load_pipeline_document(
    path_or_doc: Path | str | Mapping[str, Any],
    *,
    source: str | None = None,
) -> PipelineRecipe:
    """Load a ``steps:`` or linear ``stages:`` pipeline from a file path or mapping."""
    if isinstance(path_or_doc, Mapping):
        return parse_pipeline_recipe(path_or_doc, source=source or "<pipeline>")
    path = Path(path_or_doc)
    raw_text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".toml":
        import tomllib

        parsed = tomllib.loads(raw_text)
    else:
        import yaml

        parsed = yaml.safe_load(raw_text)
    if not isinstance(parsed, Mapping):
        raise ValueError(f"{path}: pipeline document must be a mapping at the top level")
    return parse_pipeline_recipe(parsed, source=source or str(path))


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
