# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Iluvatar Labs

"""Declarative Studio block catalog and static field descriptors derived from Core contracts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from actuator.recipes.contracts import BLOCK_SPECS
from actuator.recipes.planner._catalog_blocks import _BLOCK_DEFS
from actuator.recipes.stages import (
    AGENT_TASK_STEP_KINDS,
    ALLOWED_STEP_CONFIG_KEYS,
    CANONICAL_STAGE_INDEX,
    EXECUTABLE_BLOCK_KINDS,
    TRAINING_RECIPE_KINDS,
)

STANDALONE_ONLY_KINDS: frozenset[str] = frozenset({"eval_heldout", "mergekit"})

STAGE_CATALOG: dict[int, tuple[str, str]] = {
    0: (
        "Prep & Data",
        (
            "Task synthesis, verifier hygiene, ACL filtering, company knowledge, and split "
            "qualification."
        ),
    ),
    1: (
        "Train & Refine",
        (
            "Model training, QAT, safety hardening, distillation, specialists, trace repair, "
            "and harness optimization."
        ),
    ),
    2: (
        "Behavioral Surgery",
        "Directional refusal or topic surgery (requires expert unlock in Settings).",
    ),
    3: (
        "Compose & Merge",
        "Merge LoRA adapters into 16-bit weights or compose adapters and soft-prompt experts.",
    ),
    4: (
        "Pre-PTQ Transforms",
        (
            "Architecture conversion, offline weight rotation, and MoE expert pruning before "
            "quantization."
        ),
    ),
    5: (
        "Quantize",
        "Post-training quantization to GGUF, vLLM, Apple Silicon MLX, or TorchAO runtime formats.",
    ),
    6: (
        "Post-PTQ Recovery",
        (
            "Low-rank eigenspace recovery (EoRA) on quantized artifacts against 16-bit "
            "reference weights."
        ),
    ),
    7: (
        "Verify & Deliver",
        (
            "Paired held-back, safety, epistemic, and quantized evaluation, artifact export, "
            "and delivery bundling."
        ),
    ),
}

_BLOCK_SORT_KEY: dict[str, int] = {
    "task_synth": 0,
    "verifier_hygiene": 1,
    "qualify": 2,
    "acl_filter": 3,
    "company_brain": 4,
    "sft": 10,
    "dpo": 11,
    "kto": 12,
    "orpo": 13,
    "grpo": 14,
    "reward": 15,
    "distill": 16,
    "sdft": 17,
    "sdpo": 18,
    "mopd": 19,
    "qat": 20,
    "circuit_breaker": 21,
    "harness_adapter": 22,
    "harness_refine": 23,
    "coopt": 24,
    "trace_repair": 25,
    "trace_sft": 26,
    "skillopt_sleep": 27,
    "decision": 28,
    "router": 29,
    "cartridge": 30,
    "reward_head": 31,
    "kernel_opt": 33,
    "abliterate": 40,
    "merge_base": 50,
    "soft_prompt_compose": 51,
    "lora_soup": 52,
    "super_adapter": 53,
    "convert": 58,
    "rotate": 60,
    "prune_moe": 61,
    "quantize": 65,
    "recover_eora": 68,
    "eval_harness": 70,
    "eval_safety": 72,
    "eval_epistemic": 72,
    "eval_quantized": 73,
    "export": 74,
    "bundle": 75,
}


@dataclass(frozen=True)
class FieldDescriptor:
    """Static descriptor driving schema-based UI inspectors for one step field."""

    name: str
    label: str
    type: str = "string"  # string | number | integer | boolean | select | string_list | json
    section: str = "config"  # config | recipe | inputs
    path: str = ""
    default: Any = None
    choices: tuple[str, ...] = ()
    placeholder: str = ""
    description: str = ""
    required: bool = False
    advanced: bool = False

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["path"] = self.path or self.name
        out["choices"] = list(self.choices)
        return out


@dataclass(frozen=True)
class BlockDescriptor:
    """Authoritative metadata for one executable pipeline step block."""

    kind: str
    label: str
    description: str
    stage_index: int
    stage_label: str
    allowed_config_keys: tuple[str, ...]
    default_config: dict[str, Any] = field(default_factory=dict)
    requires_recipe: bool = False
    requires_expert_abliteration: bool = False
    requires_linux_docker: bool = False
    requires_cuda_gpus: int = 0
    inputs_hint: tuple[str, ...] = ()
    outputs_hint: tuple[str, ...] = ()
    fields: tuple[FieldDescriptor, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "label": self.label,
            "description": self.description,
            "stage_index": self.stage_index,
            "stage_label": self.stage_label,
            "allowed_config_keys": list(self.allowed_config_keys),
            "default_config": dict(self.default_config),
            "requires_recipe": self.requires_recipe,
            "requires_expert_abliteration": self.requires_expert_abliteration,
            "requires_linux_docker": self.requires_linux_docker,
            "requires_cuda_gpus": self.requires_cuda_gpus,
            "inputs_hint": list(self.inputs_hint),
            "outputs_hint": list(self.outputs_hint),
            "fields": [f.to_dict() for f in self.fields],
        }


def _f(name: str, label: str, ftype: str = "string", **kw: Any) -> FieldDescriptor:
    path = kw.pop("path", "") or name
    return FieldDescriptor(name=name, label=label, type=ftype, path=path, **kw)


_TRAIN_RECIPE_FIELDS: tuple[FieldDescriptor, ...] = (
    _f(
        "dataset",
        "Dataset",
        "string",
        section="recipe",
        path="transform.dataset",
        placeholder="example:tiny-sft or path/to/data.jsonl",
    ),
    _f("steps", "Budget steps", "integer", section="recipe", path="budget.steps", placeholder="50"),
    _f(
        "epochs",
        "Budget epochs",
        "number",
        section="recipe",
        path="budget.epochs",
        placeholder="1",
        advanced=True,
    ),
    _f(
        "engine",
        "Engine",
        "select",
        section="recipe",
        path="training.engine",
        choices=("", "actuator", "trl", "unsloth", "mlx"),
    ),
    _f(
        "quantization",
        "Quantization",
        "select",
        section="recipe",
        path="quantization",
        choices=("", "none", "nf4", "affine4"),
    ),
    _f("lora_r", "LoRA rank", "integer", section="recipe", path="lora.r", placeholder="16"),
    _f(
        "learning_rate",
        "Learning rate",
        "number",
        section="recipe",
        path="training.learning_rate",
        placeholder="2e-4",
        advanced=True,
    ),
    _f(
        "export_mode",
        "Export mode",
        "select",
        section="config",
        choices=("", "adapter", "merged", "lora-gguf"),
        advanced=True,
    ),
)

_HARNESS_CHOICES = ("pi", "opencode", "hermes", "codex")
_SANDBOX_CHOICES = ("docker", "local")

_COMMON_FIELDS_BY_KEY: dict[str, FieldDescriptor] = {
    "dataset": _f("dataset", "Dataset", "string", placeholder="path, Hub ID, or $company_brain"),
    "source": _f("source", "Source", "string", placeholder="path or URL"),
    "traces": _f("traces", "Traces", "string", placeholder="path/to/traces.jsonl"),
    "model": _f(
        "model", "Model override", "string", placeholder="Inherits pipeline model", advanced=True
    ),
    "harness": _f("harness", "Harness", "select", choices=_HARNESS_CHOICES, default="pi"),
    "sandbox": _f("sandbox", "Sandbox", "select", choices=_SANDBOX_CHOICES, default="docker"),
    "timeout_sec": _f("timeout_sec", "Timeout (s)", "integer", default=120, advanced=True),
    "verify_mode": _f(
        "verify_mode", "Verify mode", "select", choices=("static", "docker"), default="static"
    ),
    "families": _f(
        "families", "Task families", "string_list", default=["repair", "build", "extend"]
    ),
    "max_mutants": _f("max_mutants", "Max mutants", "integer", default=12, advanced=True),
    "k_attempts": _f("k_attempts", "Attempts (k)", "integer", default=3),
    "train_fraction": _f("train_fraction", "Train fraction", "number", default=0.6),
    "dev_fraction": _f("dev_fraction", "Dev fraction", "number", default=0.2),
    "test_fraction": _f("test_fraction", "Test fraction", "number", default=0.2),
    "target_acl_scope": _f("target_acl_scope", "Target ACL scope", "string", default="org"),
    "source_acl_scope": _f("source_acl_scope", "Source ACL scope", "string", advanced=True),
    "mode": _f("mode", "Mode", "string"),
    "scrub_secrets": _f("scrub_secrets", "Scrub secrets", "boolean", default=True),
    "environment": _f(
        "environment", "Environment", "string", placeholder="env:math-verify or harbor:org/tasks"
    ),
    "reward": _f("reward", "Reward / judge", "string", placeholder="verifiable or judge:..."),
    "teacher_model": _f("teacher_model", "Teacher model", "string", placeholder="Qwen/Qwen3-8B"),
    "teacher_models": _f("teacher_models", "Teacher models", "string_list"),
    "temperature": _f("temperature", "Temperature", "number", default=1.0),
    "teacher_model_kind": _f(
        "teacher_model_kind", "Teacher source", "select", choices=("base", "custom"), default="base"
    ),
    "skald_enabled": _f("skald_enabled", "Enable SKALD skills", "boolean", default=False),
    "include_environment_feedback": _f(
        "include_environment_feedback", "Environment feedback", "boolean", default=True
    ),
    "async_distill": _f("async_distill", "Async distillation", "boolean", default=True),
    "teacher_temperature": _f("teacher_temperature", "Teacher temp", "number", default=1.0),
    "qat_scheme": _f(
        "qat_scheme",
        "QAT scheme",
        "select",
        choices=("int4", "nvfp4", "mxfp4", "ste-1.58", "ste-2bit"),
        default="int4",
    ),
    "qat_warmup_steps": _f("qat_warmup_steps", "QAT warmup steps", "integer", default=0),
    "circuit_breaker_layers": _f(
        "circuit_breaker_layers", "Target layers", "string", default="auto"
    ),
    "retain_dataset": _f(
        "retain_dataset", "Retain dataset", "string", placeholder="Benign retain prompts"
    ),
    "max_quality_drop": _f("max_quality_drop", "Max quality drop", "number", default=0.02),
    "num_prefix_tokens": _f("num_prefix_tokens", "Prefix tokens", "integer", default=64),
    "context_file": _f("context_file", "Context file", "string", placeholder="path/to/context.txt"),
    "top_k": _f("top_k", "Top-k logits", "integer", default=20),
    "epochs": _f("epochs", "Epochs", "integer", default=60),
    "backend": _f("backend", "Backend", "select", choices=("auto", "cuda", "mlx"), default="auto"),
    "action": _f(
        "action", "Action", "select", choices=("profile", "verify", "export-kit"), default="profile"
    ),
    "isolation": _f(
        "isolation", "Isolation", "select", choices=("auto", "subprocess", "docker"), default="auto"
    ),
    "token_weight_mode": _f(
        "token_weight_mode",
        "Token weighting",
        "select",
        choices=("uniform", "advantage", "last_turn"),
        default="uniform",
    ),
    "engine": _f(
        "engine", "Optimizer engine", "select", choices=("gepa", "skillopt"), default="gepa"
    ),
    "weights_frozen": _f("weights_frozen", "Freeze model weights", "boolean", default=True),
    "rollout_budget": _f("rollout_budget", "Rollout budget", "integer", default=280),
    "k_dev_attempts": _f("k_dev_attempts", "Dev attempts (k)", "integer", default=2, advanced=True),
    "baseline_noise_repeats": _f(
        "baseline_noise_repeats", "Baseline repeats", "integer", default=2, advanced=True
    ),
    "max_dev_tasks": _f("max_dev_tasks", "Max dev tasks", "integer", default=20, advanced=True),
    "max_wall_seconds": _f(
        "max_wall_seconds", "Max wall seconds", "integer", default=3600, advanced=True
    ),
    "semantic_floor": _f("semantic_floor", "Semantic floor", "boolean", default=True),
    "reflection_model": _f(
        "reflection_model",
        "Reflection model",
        "string",
        placeholder="claude-sonnet-4-6 or ollama/qwen3:8b",
    ),
    "reflection_api_base": _f(
        "reflection_api_base",
        "Reflection API base",
        "string",
        placeholder="Optional OpenAI-compat URL",
        advanced=True,
    ),
    "schedule": _f(
        "schedule", "Schedule", "select", choices=("alternating",), default="alternating"
    ),
    "harness_engine": _f(
        "harness_engine",
        "Harness optimizer",
        "select",
        choices=("gepa", "skillopt"),
        default="gepa",
    ),
    "cycles": _f("cycles", "Cycles", "integer", default=2),
    "harness_rollout_budget_per_cycle": _f(
        "harness_rollout_budget_per_cycle", "Rollouts / cycle", "integer", default=280
    ),
    "run_matched_budget_arm": _f(
        "run_matched_budget_arm", "Matched-budget control", "boolean", default=True
    ),
    "trace_format": _f(
        "trace_format",
        "Trace format",
        "select",
        choices=("auto", "openai", "anthropic", "harbor", "jsonl"),
        default="auto",
    ),
    "verification_mode": _f(
        "verification_mode",
        "Verification mode",
        "select",
        choices=("unverified_offline", "docker"),
        default="unverified_offline",
    ),
    "require_weight_eligible": _f(
        "require_weight_eligible", "Require weight-eligible", "boolean", default=True
    ),
    "proposal_only": _f("proposal_only", "Proposal only", "boolean", default=True),
    "editable_paths": _f("editable_paths", "Editable paths", "string_list", default=["skills"]),
    "method": _f("method", "Method", "string"),
    "tune_weights_on_dev": _f(
        "tune_weights_on_dev", "Tune weights on dev", "boolean", default=False
    ),
    "rotations": _f("rotations", "Rotations", "string_list", default=["r1", "r2"]),
    "transform_type": _f(
        "transform_type", "Transform", "select", choices=("hadamard", "random"), default="hadamard"
    ),
    "block_size": _f("block_size", "Block size", "string", default="auto"),
    "strip_quantization_config": _f(
        "strip_quantization_config", "Strip quant config", "boolean", default=True
    ),
    "keep_ratio": _f("keep_ratio", "Expert keep ratio", "number", default=0.75),
    "calibration_samples": _f("calibration_samples", "Calibration samples", "integer", default=512),
    "calibration_data": _f(
        "calibration_data", "Calibration data", "string", placeholder="Optional calibration JSONL"
    ),
    "preset": _f(
        "preset",
        "Conversion preset",
        "select",
        choices=("qwen3-hybrid-25", "qwen3-hybrid-50", "llama-hybrid-25"),
        default="qwen3-hybrid-25",
    ),
    "format": _f(
        "format",
        "Format",
        "select",
        choices=("gguf", "vllm", "mlx", "torchao", "passthrough", "adapter", "merged", "bundle"),
        default="gguf",
    ),
    "quant": _f(
        "quant", "Quant level", "string", default="q4_k_m", placeholder="q4_k_m, q8_0, iq4_xs..."
    ),
    "scheme": _f("scheme", "Scheme", "string", placeholder="W4A16, FP8_DYNAMIC, int4..."),
    "kv_quant": _f(
        "kv_quant",
        "KV cache quant",
        "select",
        choices=("", "f16", "bf16", "q8_0", "q4_0", "fp8", "4", "8"),
    ),
    "target_vram": _f("target_vram", "Target VRAM (GB)", "number", advanced=True),
    "max_kld": _f("max_kld", "Max KLD budget", "number", advanced=True),
    "trim_vocab": _f("trim_vocab", "Trim vocab", "boolean", default=False, advanced=True),
    "rank": _f("rank", "EoRA rank", "integer", default=64),
    "tikhonov": _f("tikhonov", "Tikhonov damping", "number", default=1e-4, advanced=True),
    "effort_frontier": _f(
        "effort_frontier", "Effort frontier", "select", choices=("off", "auto"), default="off"
    ),
    "redteam": _f("redteam", "Run red-team probes", "boolean", default=False),
    "strict_gate": _f("strict_gate", "Strict ship gate", "boolean", default=False),
    "behavioral_checks": _f(
        "behavioral_checks", "Behavioral checks", "boolean", default=False, advanced=True
    ),
    "canary": _f(
        "canary", "Retention canary", "string", placeholder="Optional canary pack", advanced=True
    ),
    "runtime": _f(
        "runtime",
        "Runtime",
        "select",
        choices=("auto", "gguf", "vllm", "mlx", "torchao"),
        default="auto",
    ),
    "context": _f("context", "Context length", "integer", default=4096),
    "long_context": _f(
        "long_context", "Long-context recall", "boolean", default=False, advanced=True
    ),
    "include_verifiers_manifest": _f(
        "include_verifiers_manifest", "Include verifiers manifest", "boolean", default=True
    ),
    "acl_scope": _f("acl_scope", "ACL scope", "string", placeholder="org"),
}


def _fields_for_kind(kind: str, cfg_keys: tuple[str, ...]) -> tuple[FieldDescriptor, ...]:
    out: list[FieldDescriptor] = []
    if kind in TRAINING_RECIPE_KINDS and kind not in (
        "decision",
        "router",
        "cartridge",
        "reward_head",
        "abliterate",
    ):
        out.extend(_TRAIN_RECIPE_FIELDS)
    seen = {f.name for f in out if f.section == "config"}
    for key in cfg_keys:
        if key in seen:
            continue
        desc = _COMMON_FIELDS_BY_KEY.get(key)
        if desc is not None:
            out.append(desc)
            seen.add(key)
    return tuple(out)


def build_block_catalog() -> dict[str, Any]:
    """Build the authoritative executable block catalog and static field descriptors."""
    available = sorted(
        EXECUTABLE_BLOCK_KINDS - STANDALONE_ONLY_KINDS,
        key=lambda k: (CANONICAL_STAGE_INDEX.get(k, 99), _BLOCK_SORT_KEY.get(k, 999), k),
    )
    blocks: list[dict[str, Any]] = []
    seen_stages: set[int] = set()
    for kind in available:
        stage_idx = int(CANONICAL_STAGE_INDEX[kind])
        seen_stages.add(stage_idx)
        stage_label, _ = STAGE_CATALOG.get(stage_idx, (f"Stage {stage_idx}", ""))
        row = _BLOCK_DEFS.get(kind)
        spec = BLOCK_SPECS.get(kind)
        label = row[0] if row else kind.replace("_", " ").title()
        desc = (row[1] if row and row[1] else None) or (
            spec.summary if spec else f"Execute the {kind} pipeline step."
        )
        default_cfg = dict(row[2]) if row else {}
        cuda_gpus = row[3] if row else 0
        inputs_hint = row[4] if row else ()
        outputs_hint = row[5] if row else ()
        field_keys = row[6] if row else ()
        block = BlockDescriptor(
            kind=kind,
            label=label,
            description=desc,
            stage_index=stage_idx,
            stage_label=stage_label,
            allowed_config_keys=tuple(sorted(ALLOWED_STEP_CONFIG_KEYS.get(kind, ()))),
            default_config=default_cfg,
            requires_recipe=kind in TRAINING_RECIPE_KINDS,
            requires_expert_abliteration=kind == "abliterate",
            requires_linux_docker=kind in AGENT_TASK_STEP_KINDS,
            requires_cuda_gpus=cuda_gpus,
            inputs_hint=inputs_hint,
            outputs_hint=outputs_hint,
            fields=_fields_for_kind(kind, field_keys),
        )
        blocks.append(block.to_dict())
    stages_out = [
        {
            "index": idx,
            "label": STAGE_CATALOG.get(idx, (f"Stage {idx}", ""))[0],
            "description": STAGE_CATALOG.get(idx, (f"Stage {idx}", ""))[1],
        }
        for idx in sorted(seen_stages)
    ]
    return {
        "blocks": blocks,
        "stages": stages_out,
        "comments_policy": "leading_header_preserved",
    }
