"""Distillation, quantization, pre-flight, LoRA, GRAFT, and engine compatibility validators."""

from __future__ import annotations

from typing import Any

from actuator.adapters.mlx import MLX_HARD_UNSUPPORTED
from actuator.recipes.optimizers import is_custom_optimizer
from actuator.recipes.schema.constants import (
    _LORA_KINDS,
    ENGINE_KINDS,
    MANAGED_ENV_PREFIXES,
    _check_rules,
    is_gguf_source,
    offload_layers_active,
    rollout_kv_cache_mode,
    vllm_weight_sharing_active,
)
from actuator.recipes.schema.sections import TrainingSettings


def _validate_distill_quant_cuda(
    recipe: Any, settings: TrainingSettings, declared: set[str], kind: str
) -> None:
    _check_rules(
        (
            (
                "distill_on_policy" in declared and kind != "distill",
                f"training.distill_on_policy applies only to distill, not {kind!r}",
            ),
            (
                settings.distill_teacher is not None and kind != "distill",
                f"training.distill_teacher applies only to distill, not {kind!r}",
            ),
            (
                settings.qat_warmup_steps > 0 and settings.qat_scheme is None,
                "training.qat_warmup_steps requires training.qat_scheme to be set",
            ),
            (
                settings.qat_warmup_steps > 0 and settings.engine == "unsloth",
                (
                    "training.qat_warmup_steps is not supported on training.engine: unsloth; "
                    "use training.engine: actuator or trl"
                ),
            ),
            (
                settings.fp8_training is not None and settings.qat_scheme is not None,
                (
                    f"training.fp8_training ({settings.fp8_training!r}) cannot combine with "
                    f"training.qat_scheme ({settings.qat_scheme!r}); FP8 training is a "
                    "compute speed mode, not QAT"
                ),
            ),
            (
                settings.fp8_training is not None and recipe.quantization is not None,
                (
                    f"training.fp8_training ({settings.fp8_training!r}) requires 16-bit base "
                    f"weights and cannot combine with quantization: {recipe.quantization!r}"
                ),
            ),
            (
                settings.fp8_training is not None and settings.device not in (None, "cuda"),
                (
                    "training.fp8_training is CUDA-only (SM89+) and cannot run on "
                    f"training.device: {settings.device!r}"
                ),
            ),
            (
                settings.fp8_training is not None and settings.engine in ("mlx", "unsloth"),
                (
                    "training.fp8_training requires training.engine: actuator or trl, not "
                    f"{settings.engine!r}"
                ),
            ),
            (
                kind == "distill"
                and not settings.distill_on_policy
                and recipe.transform.teacher_models is not None,
                (
                    "transform.teacher_models requires training.distill_on_policy: true "
                    "(off-policy distill takes a single transform.teacher_model)"
                ),
            ),
            (
                kind == "distill"
                and not settings.distill_on_policy
                and bool(declared & {"use_vllm", "vllm_mode"}),
                "training.use_vllm on distill requires training.distill_on_policy: true",
            ),
            (
                settings.distill_on_policy and "activation_offloading" in declared,
                "training.activation_offloading is not supported with distill_on_policy",
            ),
            (
                settings.distill_on_policy
                and "distill_weight" in declared
                and bool(recipe.training and recipe.training.distill_weight is not None),
                "training.distill_weight does not apply to on-policy distillation",
            ),
            (
                settings.early_stopping_patience is not None and not settings.select_best,
                "training.early_stopping_patience requires training.select_best: true",
            ),
            (
                "save_total_limit" in declared
                and recipe.training is not None
                and recipe.training.save_steps == 0,
                "training.save_total_limit cannot be set when training.save_steps is 0",
            ),
            (
                recipe.quantization == "affine4" and settings.engine != "mlx",
                "quantization: affine4 requires training.engine: mlx (use nf4 on CUDA)",
            ),
            (
                recipe.quantization is not None and recipe.lora is None,
                f"quantization: {recipe.quantization} requires a lora: adapter (QLoRA)",
            ),
            (
                settings.experts_in_4bit is True and recipe.lora is None,
                "training.experts_in_4bit: true requires a lora: adapter",
            ),
            (
                offload_layers_active(settings.offload_layers)
                and (
                    (
                        recipe.training is not None
                        and recipe.training.gradient_checkpointing is False
                    )
                    or recipe.trainer_args.get("gradient_checkpointing") is False
                ),
                (
                    "training.offload_layers requires training.gradient_checkpointing: true "
                    "(cannot be false when streaming decoder layers)"
                ),
            ),
            (
                recipe.export_mode == "lora-gguf" and recipe.lora is None,
                "export_mode: lora-gguf requires a lora: adapter",
            ),
            (
                settings.gguf_packed is True and not is_gguf_source(recipe.model, recipe.gguf_file),
                "training.gguf_packed: true requires a .gguf model path or gguf_file to be set",
            ),
        )
    )
    if settings.device not in (None, "cuda"):
        for name, active in (
            ("expandable_segments", bool(settings.expandable_segments)),
            ("experts_in_4bit", settings.experts_in_4bit is True),
            ("ple_cpu_offload", settings.ple_cpu_offload is True),
            ("cpu_offload_activations", settings.cpu_offload_activations is True),
            ("offload_layers", offload_layers_active(settings.offload_layers)),
        ):
            if active:
                raise ValueError(
                    f"training.{name} is CUDA-only and cannot run on {settings.device!r}"
                )
        if settings.engram_offload in ("gpu", "ram", "ssd"):
            raise ValueError(
                (
                    f"training.engram_offload ({settings.engram_offload!r}) is CUDA-only and "
                    f"cannot run on {settings.device!r}"
                )
            )


def _validate_preflight_lora_graft(
    recipe: Any, settings: TrainingSettings, declared: set[str], kind: str
) -> None:
    pf = recipe.pre_flight
    reward_envs = (
        [
            e.split("=", 1)[0].strip()
            for e in str(recipe.transform.reward or "").split(",")
            if e.split("=", 1)[0].strip().startswith(MANAGED_ENV_PREFIXES)
        ]
        if (pf and pf.check_env)
        else []
    )
    _check_rules(
        (
            (
                settings.lora_merge_aware == "bf16"
                and (
                    recipe.quantization in ("nf4", "affine4")
                    or settings.experts_in_4bit is True
                    or recipe.lora is None
                ),
                (
                    "training.lora_merge_aware: merge-aware BF16 LoRA requires 16-bit base "
                    "weights with LoRA enabled; drop 4-bit quantization or disable "
                    "lora_merge_aware"
                ),
            ),
            (
                settings.lora_merge_aware == "bf16"
                and recipe.lora is not None
                and recipe.lora.dropout > 0,
                (
                    "training.lora_merge_aware: merge-aware BF16 LoRA requires lora.dropout: "
                    "0; drop lora.dropout or disable lora_merge_aware"
                ),
            ),
            (
                settings.engine == "mlx" and recipe.transform.environment is not None,
                (
                    f"transform.environment: {recipe.transform.environment} cannot run on the "
                    "Mac engine (training.engine: mlx), whose reinforcement learning answers "
                    "one turn of text and plays no environment; use training.engine: "
                    "actuator or trl"
                ),
            ),
            (
                pf is not None
                and pf.filter_pass_rate is not None
                and (kind != "grpo" or recipe.transform.dataset is None),
                (
                    "pre_flight.filter_pass_rate keeps the training prompts the model solves "
                    "at a rate inside the band, for reinforcement learning: it needs "
                    "transform.kind: grpo and a transform.dataset of prompts"
                ),
            ),
            (
                bool(recipe.integrity_audit and (kind != "grpo" or recipe.eval_mode == "none")),
                (
                    "eval.integrity_audit reads the answers a reinforcement-learning run "
                    "wrote for shortcuts around their checker, after its check: it needs "
                    "transform.kind: grpo and a check (eval.mode fast or strict)"
                ),
            ),
            (
                pf is not None
                and pf.check_env
                and recipe.transform.environment is None
                and not reward_envs,
                (
                    "pre_flight.check_env checks the environment that scores the answers, "
                    "and the recipe names none: set transform.environment (or an env: entry "
                    "in transform.reward), or remove pre_flight.check_env"
                ),
            ),
            (
                settings.padding_free
                and settings.dtype == "float32"
                and settings.engine != "actuator",
                "training.padding_free with float32 requires training.engine: actuator",
            ),
            (
                bool(
                    recipe.training is not None
                    and recipe.training.padding_free
                    and not recipe.training.packing
                    and settings.engine != "actuator"
                    and "max_length" in declared
                    and recipe.training.max_length is not None
                ),
                (
                    "training.max_length beside training.padding_free without packing "
                    "requires training.engine: actuator (or enable training.packing)"
                ),
            ),
            (
                recipe.lora is not None and kind not in _LORA_KINDS,
                f"lora is supported for {_LORA_KINDS}, not {kind!r}",
            ),
            (
                recipe.transform.init_adapter_path is not None and recipe.lora is None,
                (
                    "transform.init_adapter_path continues an existing LoRA adapter and "
                    "requires a lora: block matching the Stage-1 adapter"
                ),
            ),
            (
                recipe.lora is not None
                and recipe.lora.targets == "shared-backbone"
                and kind in ("embed", "rerank"),
                (
                    "lora.targets: shared-backbone is not supported for transform.kind: "
                    f"{kind!r} (embed and rerank do not use shared-backbone MoE LoRA); use "
                    "lora.targets: all-linear or explicit module names"
                ),
            ),
            (
                recipe.lora is not None
                and recipe.lora.targets == "shared-backbone"
                and settings.moe_router == "train",
                (
                    "lora.targets: shared-backbone freezes MoE routers and cannot combine "
                    "with training.moe_router: train"
                ),
            ),
            (
                kind == "kto" and (settings.per_device_train_batch_size or 0) < 2,
                "KTO requires per_device_train_batch_size >= 2",
            ),
            (
                "dpo_loss_type" in declared
                and bool(recipe.training and recipe.training.dpo_loss_type is not None)
                and kind != "dpo",
                f"training.dpo_loss_type applies only to dpo, not {kind!r}",
            ),
            (
                "dpo_loss_type" in declared
                and bool(recipe.training and recipe.training.dpo_loss_type is not None)
                and "loss_type" in recipe.trainer_args,
                (
                    "trainer_args.loss_type conflicts with training.dpo_loss_type; set only "
                    "training.dpo_loss_type"
                ),
            ),
        )
    )
    for simpo_key in ("simpo_gamma", "cpo_alpha"):
        if (
            simpo_key in declared
            and recipe.training is not None
            and getattr(recipe.training, simpo_key) is not None
            and kind != "simpo"
        ):
            raise ValueError(f"training.{simpo_key} applies only to simpo, not {kind!r}")
    _validate_graft(recipe, settings, declared, kind)


def _validate_graft(recipe: Any, settings: TrainingSettings, declared: set[str], kind: str) -> None:
    if settings.route_flagged is None:
        for key in ("graft_branch_width", "graft_anchor_weight", "graft_anchor_dataset"):
            if (
                key in declared
                and recipe.training is not None
                and getattr(recipe.training, key) is not None
            ):
                raise ValueError(f"training.{key} requires training.route_flagged to be set")
        return
    _check_rules(
        (
            (
                kind not in ("sft", "grpo"),
                f"training.route_flagged (GRAFT) applies only to sft or grpo, not {kind!r}",
            ),
            (
                recipe.lora is not None,
                (
                    "training.route_flagged (GRAFT) cannot combine with lora:; GRAFT uses "
                    "parallel MLP branches on base weights instead of LoRA (remove lora:)"
                ),
            ),
            (
                recipe.quantization is not None,
                (
                    "training.route_flagged (GRAFT) requires unquantized 16-bit/bf16/fp16 "
                    f"base weights, not quantization: {recipe.quantization!r}"
                ),
            ),
            (
                settings.engine in ("mlx", "unsloth"),
                (
                    "training.route_flagged (GRAFT) requires single-GPU CUDA PyTorch "
                    f"(training.engine: trl or actuator), not {settings.engine!r}"
                ),
            ),
            (
                bool(settings.use_vllm) or settings.vllm_mode is not None,
                (
                    "training.route_flagged (GRAFT) does not support vLLM or async GRPO "
                    "rollout sync; leave training.use_vllm off"
                ),
            ),
            (
                settings.device not in (None, "cuda"),
                (
                    "training.route_flagged (GRAFT) requires CUDA PyTorch, not "
                    f"training.device: {settings.device!r}"
                ),
            ),
            (
                settings.packing or bool(recipe.trainer_args.get("packing")),
                (
                    "training.route_flagged (GRAFT) cannot combine with packing: packing "
                    "mixes flagged and unflagged samples in the same sequence and drops "
                    "per-row flags"
                ),
            ),
            (
                settings.padding_free or bool(recipe.trainer_args.get("padding_free")),
                (
                    "training.route_flagged (GRAFT) cannot combine with padding_free: "
                    "flattening sequences breaks 1-to-1 per-sample flag alignment"
                ),
            ),
            (
                settings.use_liger_kernel or bool(recipe.trainer_args.get("use_liger_kernel")),
                (
                    "training.route_flagged (GRAFT) cannot combine with use_liger_kernel: "
                    "Liger dataset column pruning drops per-row GRAFT flags"
                ),
            ),
        )
    )


def validate_engine(recipe: Any, settings: TrainingSettings, declared: set[str]) -> None:
    engine = settings.engine
    kind = recipe.transform.kind
    if engine in (None, "trl", "actuator"):
        return
    for bad, label in (
        (is_custom_optimizer(settings.optim), f"training.optim: {settings.optim}"),
        (
            vllm_weight_sharing_active(settings.vllm_weight_sharing),
            f"training.vllm_weight_sharing: {settings.vllm_weight_sharing}",
        ),
        (
            rollout_kv_cache_mode(settings.rollout_kv_cache) is not None,
            f"training.rollout_kv_cache: {settings.rollout_kv_cache}",
        ),
    ):
        if bad:
            raise ValueError(
                (
                    f"{label} is not supported on training.engine: {engine}; use "
                    "training.engine: actuator or trl"
                )
            )
    kinds, why = ENGINE_KINDS[engine]
    _check_rules(
        (
            (kind not in kinds, f"training.engine: {engine} does not support {kind!r}; {why}"),
            (
                recipe.lora is None,
                (
                    f"training.engine: {engine} trains LoRA adapters; add lora: {{}} or use "
                    "training.engine: actuator for full fine-tuning"
                ),
            ),
        )
    )
    if engine == "unsloth":
        bad_u = [
            f"training.{k}"
            for k in ("experts_in_4bit", "ple_cpu_offload", "cpu_offload_activations")
            if getattr(settings, k, None) is True
        ]
        bad_u.extend(
            lbl
            for lbl, on in (
                ("training.offload_layers", offload_layers_active(settings.offload_layers)),
                ("training.engram_offload", settings.engram_offload not in (None, "none")),
                (
                    "training.gguf_packed",
                    settings.gguf_packed is True
                    or (
                        settings.gguf_packed is not False
                        and is_gguf_source(recipe.model, recipe.gguf_file)
                    ),
                ),
                (
                    (
                        "lora.targets: shared-backbone (unsloth adapts routed MoE experts "
                        "via leaf matching)"
                    ),
                    recipe.lora.targets == "shared-backbone",
                ),
                ("transform.init_adapter_path", recipe.transform.init_adapter_path is not None),
            )
            if on
        )
        if bad_u:
            raise ValueError(
                (
                    f"training.engine: unsloth cannot run with {', '.join(bad_u)}; use "
                    "training.engine: actuator or trl"
                )
            )
    if engine == "mlx":
        hard = [
            f"training.{k}"
            for k in (*MLX_HARD_UNSUPPORTED, "qat_warmup_steps", "fp8_training", "vram_limit_gb")
            if k in declared and getattr(recipe.training, k, None) not in (None, False, 0)
        ]
        hard.extend(
            lbl
            for lbl, on in (
                ("training.offload_layers", offload_layers_active(settings.offload_layers)),
                ("training.cpu_offload_activations", settings.cpu_offload_activations is True),
                ("training.engram_offload", settings.engram_offload not in (None, "none")),
                (
                    "packed GGUF training",
                    settings.gguf_packed is True or is_gguf_source(recipe.model, recipe.gguf_file),
                ),
                (
                    "quantization: nf4 (use quantization: affine4 on Apple Silicon MLX)",
                    recipe.quantization == "nf4",
                ),
                ("transform.init_adapter_path", recipe.transform.init_adapter_path is not None),
                (
                    (
                        "transform.antidoom_enabled (supported on the PyTorch/TRL engine "
                        "only, not mlx)"
                    ),
                    recipe.transform.antidoom_enabled,
                ),
                (
                    (
                        "transform.graceful_abstention (supported on the PyTorch/TRL engine "
                        "only, not mlx)"
                    ),
                    recipe.transform.graceful_abstention,
                ),
            )
            if on
        )
        if recipe.lora.targets == "shared-backbone":
            hard.append(
                (
                    "lora.targets: shared-backbone (mlx-lm adapts all-linear layers; use "
                    "training.engine: actuator or trl)"
                )
            )
        elif recipe.lora.targets != "all-linear":
            hard.append("lora.targets (mlx-lm adapts all-linear layers)")
        if hard:
            raise ValueError(
                (
                    f"training.engine: mlx cannot run with {', '.join(hard)}; drop those keys "
                    "or use training.engine: trl"
                )
            )
