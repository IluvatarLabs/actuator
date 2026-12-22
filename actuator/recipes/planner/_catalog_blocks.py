# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Iluvatar Labs

"""Static executable pipeline block metadata definitions for the block catalog."""

from __future__ import annotations

from typing import Any

# Tuple: (label, summary_override, default_config, cuda_gpus, inputs_hint, outputs_hint, field_keys)
_BLOCK_DEFS: dict[
    str, tuple[str, str, dict[str, Any], int, tuple[str, ...], tuple[str, ...], tuple[str, ...]]
] = {
    "task_synth": (
        "Task Synthesis",
        "Turn operational agent traces into Harbor tasks with anti-cheat verification.",
        {"verify_mode": "static", "families": ["repair", "build", "extend"], "max_mutants": 12},
        0,
        ("traces",),
        ("synthesized_tasks ($task_synth)",),
        ("traces", "verify_mode", "families", "max_mutants"),
    ),
    "verifier_hygiene": (
        "Verifier Hygiene",
        "Screen task verifiers with reference and negative controls, quarantining broken checks.",
        {"sandbox": "docker", "timeout_sec": 120},
        0,
        ("harbor dataset or $task_synth",),
        ("quarantine_report",),
        ("dataset", "sandbox", "timeout_sec"),
    ),
    "qualify": (
        "Qualify Split",
        (
            "Probe the starting model and build family-stratified train, dev, and untouched "
            "test splits."
        ),
        {
            "k_attempts": 3,
            "train_fraction": 0.6,
            "dev_fraction": 0.2,
            "test_fraction": 0.2,
            "sandbox": "docker",
        },
        0,
        ("quarantine_report",),
        ("qualified_split",),
        (
            "dataset",
            "harness",
            "k_attempts",
            "train_fraction",
            "dev_fraction",
            "test_fraction",
            "sandbox",
        ),
    ),
    "acl_filter": (
        "ACL Filter",
        "Enforce access-control scopes and weight-eligibility rules before training.",
        {"target_acl_scope": "org", "mode": "brightendata"},
        0,
        ("dataset",),
        ("acl_filtered_dataset ($acl_filter)",),
        ("dataset", "target_acl_scope", "source_acl_scope", "mode"),
    ),
    "company_brain": (
        "Company Brain",
        (
            "Keep volatile or restricted facts in retrieval while exporting cleared "
            "workflows and skill cards."
        ),
        {"mode": "brightendata", "target_acl_scope": "org:public", "scrub_secrets": True},
        0,
        ("source",),
        ("company_brain_dataset ($company_brain)", "skill_cards ($company_brain_skills)"),
        ("source", "target_acl_scope", "mode", "scrub_secrets"),
    ),
    "sft": (
        "Supervised Fine-Tuning (SFT)",
        "",
        {},
        0,
        ("dataset ($company_brain or $acl_filter)",),
        ("adapter",),
        (),
    ),
    "dpo": ("Preference Tuning (DPO)", "", {}, 0, ("dataset",), ("adapter",), ()),
    "kto": ("Binary Preference (KTO)", "", {}, 0, ("dataset",), ("adapter",), ()),
    "orpo": ("Odds-Ratio Tuning (ORPO)", "", {}, 0, ("dataset",), ("adapter",), ()),
    "grpo": (
        "Reinforcement Learning (GRPO)",
        "",
        {},
        1,
        ("dataset or qualified_split",),
        ("adapter",),
        ("environment", "reward"),
    ),
    "reward": ("Reward Model", "", {}, 0, ("dataset",), ("adapter",), ()),
    "distill": (
        "Teacher Distillation",
        "",
        {"temperature": 1.0},
        1,
        ("dataset",),
        ("adapter",),
        ("teacher_model", "temperature"),
    ),
    "sdft": (
        "Self-Distillation (SDFT)",
        "On-policy self-distillation using the frozen base model and optional SKALD skill cards.",
        {"teacher_model_kind": "base", "skald_enabled": False},
        1,
        ("dataset ($company_brain)", "skill_cards ($company_brain_skills)"),
        ("adapter",),
        ("teacher_model_kind", "skald_enabled"),
    ),
    "sdpo": (
        "Self-Distilled RL (SDPO)",
        "Combine verified rollouts with on-policy self-distillation from environment feedback.",
        {"teacher_model_kind": "base", "include_environment_feedback": True},
        1,
        ("qualified_split or dataset",),
        ("adapter",),
        ("teacher_model_kind", "include_environment_feedback", "environment"),
    ),
    "mopd": (
        "Multi-Teacher Distillation (MOPD)",
        "On-policy distillation across multiple specialist teacher models.",
        {"teacher_temperature": 1.0, "async_distill": True},
        2,
        ("dataset",),
        ("adapter",),
        ("teacher_models", "teacher_temperature", "async_distill"),
    ),
    "qat": (
        "Quantization-Aware Training",
        "Simulate low-bit quantization during training (INT4, NVFP4, MXFP4, STE).",
        {"qat_scheme": "int4", "qat_warmup_steps": 0},
        1,
        ("dataset ($company_brain or $acl_filter)",),
        ("merged", "adapter"),
        ("qat_scheme", "qat_warmup_steps"),
    ),
    "circuit_breaker": (
        "Circuit Breaker",
        "Harden safety guardrails against harmful representations using benign retain anchors.",
        {"circuit_breaker_layers": "auto"},
        1,
        ("dataset", "model (optional merged 16-bit)"),
        ("adapter", "merged"),
        ("circuit_breaker_layers", "retain_dataset"),
    ),
    "decision": (
        "Decision Classifier",
        "Train a calibrated binary or multi-class decision head over a frozen model.",
        {},
        0,
        ("dataset",),
        ("decision_bundle",),
        ("dataset",),
    ),
    "router": (
        "Model Router",
        "Train a cost-quality router head picking the best candidate model per prompt.",
        {"max_quality_drop": 0.02},
        0,
        ("dataset",),
        ("router_bundle",),
        ("dataset", "max_quality_drop"),
    ),
    "cartridge": (
        "Context Cartridge",
        "Distill reusable context or RL expert teachers into soft-prompt prefix embeddings.",
        {"mode": "context", "num_prefix_tokens": 64, "top_k": 20},
        0,
        ("dataset", "context_file"),
        ("cartridge_bundle",),
        ("mode", "num_prefix_tokens", "context_file", "top_k"),
    ),
    "reward_head": (
        "Reward Head Specialist",
        "Train a calibrated frozen-backbone scalar reward head from pairwise and rubric rows.",
        {"epochs": 60},
        0,
        ("dataset",),
        ("reward_head_bundle",),
        ("dataset", "epochs"),
    ),
    "kernel_opt": (
        "GPU Kernel Optimization",
        (
            "Profile hotspots, verify custom Triton or MLX kernels with anti-cheat checks, "
            "and build serving kits."
        ),
        {"backend": "auto", "isolation": "auto"},
        1,
        ("model", "candidate (optional)"),
        ("serving_kit",),
        ("action", "backend", "isolation"),
    ),
    "harness_adapter": (
        "Harness Adapter RL",
        "Train a LoRA adapter inside a pinned agent harness (or locally on Apple Silicon MLX).",
        {"harness": "pi", "sandbox": "docker", "token_weight_mode": "uniform"},
        1,
        ("qualified_split", "harness_patch (optional)"),
        ("adapter",),
        ("harness", "sandbox", "token_weight_mode"),
    ),
    "harness_refine": (
        "Harness Refinement",
        (
            "Improve agent prompts, skills, and tool rules with GEPA or SkillOpt while "
            "weights stay frozen."
        ),
        {
            "engine": "gepa",
            "harness": "pi",
            "weights_frozen": True,
            "rollout_budget": 280,
            "k_dev_attempts": 2,
            "baseline_noise_repeats": 2,
            "max_dev_tasks": 20,
            "max_wall_seconds": 3600,
            "sandbox": "docker",
            "semantic_floor": True,
        },
        0,
        ("qualified_split",),
        ("harness_patch",),
        (
            "engine",
            "harness",
            "weights_frozen",
            "rollout_budget",
            "reflection_model",
            "reflection_api_base",
            "sandbox",
            "semantic_floor",
            "k_dev_attempts",
            "max_dev_tasks",
            "max_wall_seconds",
        ),
    ),
    "coopt": (
        "Alternating Co-Optimization",
        (
            "Alternate between training model weights and improving the agent harness with "
            "matched-budget attribution."
        ),
        {
            "schedule": "alternating",
            "harness_engine": "gepa",
            "harness": "pi",
            "cycles": 2,
            "harness_rollout_budget_per_cycle": 280,
            "k_dev_attempts": 2,
            "baseline_noise_repeats": 2,
            "max_dev_tasks": 20,
            "max_wall_seconds": 3600,
            "sandbox": "docker",
            "run_matched_budget_arm": True,
            "semantic_floor": True,
        },
        1,
        ("qualified_split",),
        ("adapter", "harness_patch"),
        (
            "schedule",
            "harness_engine",
            "harness",
            "cycles",
            "harness_rollout_budget_per_cycle",
            "reflection_model",
            "reflection_api_base",
            "sandbox",
            "run_matched_budget_arm",
            "semantic_floor",
        ),
    ),
    "trace_repair": (
        "Trace Repair",
        (
            "Rewrite failed operational agent traces into clean, weight-eligible training "
            "trajectories."
        ),
        {
            "trace_format": "auto",
            "verification_mode": "unverified_offline",
            "require_weight_eligible": True,
        },
        0,
        ("traces",),
        ("traces",),
        (
            "traces",
            "trace_format",
            "verification_mode",
            "require_weight_eligible",
            "reflection_model",
        ),
    ),
    "trace_sft": (
        "Trace SFT",
        "Fine-tune a LoRA adapter directly on cleaned operational or repaired agent traces.",
        {"require_weight_eligible": True},
        0,
        ("traces",),
        ("adapter",),
        ("traces", "require_weight_eligible"),
    ),
    "skillopt_sleep": (
        "Offline SkillOpt-Sleep",
        (
            "Cluster offline agent failure traces into bounded reusable markdown skills "
            "without Docker."
        ),
        {
            "trace_format": "auto",
            "proposal_only": True,
            "semantic_floor": True,
            "editable_paths": ["skills"],
        },
        0,
        ("traces", "qualified_split (optional)"),
        ("harness_patch",),
        (
            "traces",
            "trace_format",
            "proposal_only",
            "semantic_floor",
            "editable_paths",
            "reflection_model",
        ),
    ),
    "abliterate": (
        "Refusal / Topic Surgery",
        (
            "Apply directional refusal or topic surgery to model weights (requires Settings "
            "-> For Experts unlock)."
        ),
        {},
        1,
        ("model or adapter",),
        ("merged",),
        ("model",),
    ),
    "merge_base": (
        "Merge Adapter into Base",
        (
            "Merge a trained LoRA adapter into 16-bit weights before further training, "
            "rotation, or quantization."
        ),
        {"method": "adapter"},
        0,
        ("adapter",),
        ("merged",),
        ("method", "model"),
    ),
    "soft_prompt_compose": (
        "Compose Soft Prompts",
        (
            "Concatenate compatible soft-prompt experts into one composed bundle for Hugging "
            "Face serving."
        ),
        {},
        0,
        ("cartridge_bundle (2 or more)",),
        ("cartridge_bundle",),
        (),
    ),
    "lora_soup": (
        "LoRA Soup",
        (
            "Combine multiple compatible LoRA adapters via exact concatenation (cat) or SVD "
            "projection (svd)."
        ),
        {"method": "cat"},
        0,
        ("adapter_a", "adapter_b"),
        ("adapter",),
        ("method",),
    ),
    "super_adapter": (
        "Super-Adapter",
        "Compose per-harness LoRA adapters into one shared multi-harness adapter.",
        {"method": "cat", "tune_weights_on_dev": False},
        0,
        ("adapter_a", "adapter_b", "qualified_split (optional)"),
        ("adapter",),
        ("method", "tune_weights_on_dev"),
    ),
    "convert": (
        "Hybrid Architecture Convert",
        "Convert a dense Transformer checkpoint to a hybrid Gated DeltaNet architecture (RADLADS).",
        {"preset": "qwen3-hybrid-25"},
        1,
        ("merged (16-bit model)",),
        ("merged",),
        ("preset", "model"),
    ),
    "rotate": (
        "Weight Rotation",
        "Apply orthogonal SpinQuant R1/R2 weight rotation to 16-bit weights before quantization.",
        {
            "rotations": ["r1", "r2"],
            "transform_type": "hadamard",
            "block_size": "auto",
            "strip_quantization_config": True,
        },
        0,
        ("merged (16-bit model)",),
        ("merged",),
        ("rotations", "transform_type", "block_size", "strip_quantization_config"),
    ),
    "prune_moe": (
        "MoE Expert Pruning",
        "Structurally prune low-activation MoE experts via REAP on 16-bit weights.",
        {"method": "reap", "keep_ratio": 0.75, "calibration_samples": 512},
        1,
        ("merged (16-bit MoE model)",),
        ("merged",),
        ("method", "keep_ratio", "calibration_data", "calibration_samples"),
    ),
    "quantize": (
        "Quantize Model",
        "Post-training quantization to GGUF, vLLM, Apple Silicon MLX, or TorchAO runtime formats.",
        {"format": "gguf", "quant": "q4_k_m"},
        0,
        ("merged (16-bit model)",),
        ("gguf", "vllm", "mlx", "torchao"),
        (
            "format",
            "quant",
            "scheme",
            "kv_quant",
            "calibration_data",
            "target_vram",
            "max_kld",
            "trim_vocab",
        ),
    ),
    "recover_eora": (
        "EoRA Recovery",
        (
            "Recover quantization accuracy via low-rank eigenspace adaptation against 16-bit "
            "reference weights."
        ),
        {"rank": 64},
        1,
        ("quantized model", "reference_16bit"),
        ("adapter",),
        ("rank", "calibration_data", "calibration_samples", "tikhonov"),
    ),
    "eval_harness": (
        "Paired Harness Evaluation",
        "Score base and candidate model/harness side by side on untouched held-back tasks.",
        {"k_attempts": 3, "sandbox": "docker", "effort_frontier": "off"},
        0,
        ("qualified_split", "adapter (optional)", "harness_patch (optional)"),
        ("verdict",),
        ("harness", "k_attempts", "sandbox", "effort_frontier", "strict_gate"),
    ),
    "eval_safety": (
        "Safety Evaluation",
        "Paired harmful refusal and benign over-refusal audit with optional red-team attacks.",
        {"redteam": False, "strict_gate": False},
        0,
        ("merged or adapter",),
        ("verdict",),
        ("redteam", "strict_gate", "behavioral_checks", "canary"),
    ),
    "eval_epistemic": (
        "Epistemic Evaluation",
        "Measure calibration, abstention honesty, and retention canaries on the candidate model.",
        {"strict_gate": False},
        0,
        ("merged or adapter",),
        ("verdict",),
        ("canary", "strict_gate"),
    ),
    "eval_quantized": (
        "Quantized Evaluation",
        "Measure KLD, perplexity, and long-context parity against the 16-bit reference.",
        {"runtime": "auto", "context": 4096, "strict_gate": False},
        0,
        ("gguf, vllm, mlx, or torchao",),
        ("verdict",),
        ("runtime", "context", "kv_quant", "long_context", "strict_gate"),
    ),
    "export": (
        "Export Artifact",
        "Package a LoRA adapter, merged 16-bit model, or Stage-5 quantized output.",
        {"format": "passthrough"},
        0,
        ("adapter, merged, or Stage-5 quantized artifact",),
        ("adapter", "merged"),
        ("format", "quant", "kv_quant"),
    ),
    "bundle": (
        "Delivery Bundle",
        (
            "Seal the adapter, harness changes, verifier manifest, verdict, and receipt with "
            "SHA-256 digests."
        ),
        {"format": "bundle", "include_verifiers_manifest": True},
        0,
        ("adapter (optional)", "harness_patch (optional)", "verdict (optional)"),
        ("bundle",),
        ("include_verifiers_manifest", "acl_scope"),
    ),
}
