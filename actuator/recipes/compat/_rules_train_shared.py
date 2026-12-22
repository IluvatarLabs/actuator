"""Single-source shared rules for GGUF training, offload_layers, sequential vLLM, FP8/QAT/MLX, specialists, and distillation."""

from __future__ import annotations

import os
from pathlib import Path

from actuator.recipes.compat._rules_train_shared_methods import (
    _SDFT_ONLY_KINDS as _SDFT_ONLY_KINDS,
    _SELF_DISTILL_KINDS as _SELF_DISTILL_KINDS,
    DistillRulesInput as DistillRulesInput,
    TrainRulesInput as TrainRulesInput,
    collect_distill_hits as collect_distill_hits,
    collect_specialist_embed_hits as collect_specialist_embed_hits,
)
from actuator.recipes.compat._rules_vllm_optim import (
    _check_sequential_judge_same_family,
    _is_colocated_vllm,
)
from actuator.recipes.contracts import STE_QAT_SCHEMES, _RuleHit
from actuator.recipes.contracts import _rule_hit as _hit
from actuator.recipes.optimizers import get_custom_optimizer
from actuator.recipes.schema import offload_layers_active, rollout_kv_cache_mode


def collect_gguf_train_hits(inp: TrainRulesInput) -> list[_RuleHit]:
    """Single canonical evaluator for packed-GGUF training and streamed packed-GGUF GRPO."""
    if not inp.is_gguf:
        return []
    hits: list[_RuleHit] = []
    sg = ("train", "grpo", "offload_layers")
    if inp.kind == "grpo" and offload_layers_active(inp.offload_layers) and not inp.use_vllm:
        if inp.per_reward_norm:
            hits.append(
                _hit(
                    "gguf_streamed_grpo_per_reward_unsupported",
                    "reward_normalization:per_reward",
                    "gguf:offload_layers",
                    (
                        "Streamed packed-GGUF GRPO does not support per-reward normalization "
                        "(`reward_normalization: per_reward` / `gdpo` / "
                        "`normalize_then_sum`)."
                    ),
                    (
                        "Use `reward_normalization: group`, or use resident packed-GGUF GRPO "
                        "(`training.offload_layers: none`)."
                    ),
                    blocks=sg,
                    remedies=(
                        {
                            "set": {"reward_normalization": "group"},
                            "label": "Score rewards together",
                        },
                        {"set": {"offload_layers": "none"}, "label": "Disable layer offloading"},
                    ),
                    facts={
                        "artifact_kind": "gguf",
                        "method": "grpo",
                        "reward_normalization": "per_reward",
                    },
                )
            )
        if inp.bad_sampling:
            ks = ", ".join(f"{k}={v!r}" for k, v in sorted(inp.bad_sampling.items()))
            hits.append(
                _hit(
                    "gguf_streamed_grpo_sampling_unsupported",
                    "gguf:offload_layers",
                    "sampling",
                    (
                        "Streamed packed-GGUF GRPO does not support non-neutral sampling "
                        f"controls ({ks}) because its rollout backend enforces "
                        "temperature-only sampling for exact off-policy logprob parity."
                    ),
                    (
                        "Remove top_k/top_p/min_p/repetition_penalty (or use neutral "
                        "values), or set `training.offload_layers: none`."
                    ),
                    blocks=sg,
                    facts={
                        "artifact_kind": "gguf",
                        "method": "grpo",
                        "sampling": dict(inp.bad_sampling),
                    },
                )
            )
        if rollout_kv_cache_mode(inp.rollout_kv_cache) is not None:
            hits.append(
                _hit(
                    "gguf_streamed_grpo_rollout_kv_incompatible",
                    "gguf",
                    "rollout_kv_cache",
                    (
                        f"`training.rollout_kv_cache: {inp.rollout_kv_cache}` applies to "
                        "Hugging Face generate() rollouts and cannot combine with streamed "
                        "packed-GGUF GRPO."
                    ),
                    "Set `training.rollout_kv_cache: none` for streamed packed-GGUF GRPO.",
                    block_issue_code="compat_conflict",
                    blocks=sg,
                    remedies=(
                        {"set": {"rollout_kv_cache": "none"}, "label": "Disable rollout KV cache"},
                    ),
                    facts={
                        "artifact_kind": "gguf",
                        "method": "grpo",
                        "rollout_kv_cache": inp.rollout_kv_cache,
                    },
                )
            )
        if inp.multiturn_env:
            hits.append(
                _hit(
                    "gguf_streamed_grpo_multiturn_unsupported",
                    "gguf",
                    "offload_layers",
                    (
                        "Streamed packed-GGUF GRPO does not support multi-turn "
                        "`environment_factory`, `harbor:`, `openenv:`, tool-calling, or "
                        "external harness recipes."
                    ),
                    (
                        "Use resident packed-GGUF GRPO (`offload_layers: none`) or "
                        "`training.vllm_mode: async` on a 16-bit HF model."
                    ),
                    block_issue_code="compat_conflict",
                    blocks=sg,
                    facts={
                        "artifact_kind": "gguf",
                        "method": "grpo",
                        "offload_layers": inp.offload_layers,
                    },
                )
            )
        if inp.probe_scores_present:
            hits.append(
                _hit(
                    "gguf_streamed_grpo_probe_scores_unsupported",
                    "gguf:offload_layers",
                    "probe_scores",
                    (
                        "Streamed packed-GGUF GRPO does not support mid-training "
                        "`probe_scores` callbacks."
                    ),
                    "Remove `probe_scores`, or set `offload_layers: none`.",
                    blocks=(*sg, "probe_scores"),
                    facts={"artifact_kind": "gguf", "method": "grpo", "probe_scores": True},
                )
            )
        if inp.eval_selection:
            hits.append(
                _hit(
                    "gguf_streamed_grpo_eval_selection_unsupported",
                    "gguf",
                    "offload_layers",
                    (
                        "Streamed packed-GGUF GRPO does not support `select_best`, "
                        "`early_stop` / `early_stopping_patience`, or "
                        "`load_best_model_at_end`."
                    ),
                    "Remove `select_best` / `early_stop` / `load_best_model_at_end`.",
                    block_issue_code="compat_conflict",
                    blocks=sg,
                    facts={"artifact_kind": "gguf", "method": "grpo"},
                )
            )
        if inp.adaptive_entropy:
            hits.append(
                _hit(
                    "gguf_streamed_grpo_adaptive_entropy_unsupported",
                    "gguf",
                    "offload_layers",
                    (
                        "Streamed packed-GGUF GRPO does not support adaptive entropy "
                        "(`use_adaptive_entropy`)."
                    ),
                    "Use fixed `trainer_args.entropy_coef`.",
                    block_issue_code="compat_conflict",
                    blocks=sg,
                    facts={"artifact_kind": "gguf", "method": "grpo", "use_adaptive_entropy": True},
                )
            )
        if inp.route_flagged is not None and inp.route_flagged is not False:
            hits.append(
                _hit(
                    "gguf_streamed_grpo_graft_unsupported",
                    "gguf",
                    "route_flagged",
                    (
                        "Streamed packed-GGUF GRPO cannot combine with "
                        "`training.route_flagged` (GRAFT)."
                    ),
                    "Remove `training.route_flagged` or set `training.offload_layers: none`.",
                    block_issue_code="compat_conflict",
                    blocks=sg,
                    facts={
                        "artifact_kind": "gguf",
                        "method": "grpo",
                        "route_flagged": inp.route_flagged,
                    },
                )
            )
    if inp.use_vllm:
        hits.append(
            _hit(
                "gguf_vllm_incompatible",
                "gguf",
                "use_vllm",
                (
                    "vLLM rollout generation (`training.use_vllm: true`) cannot combine with "
                    "a packed GGUF base model because vLLM cannot sync packed GGUF training "
                    "weights."
                ),
                (
                    "Set `training.use_vllm: false` (and omit `training.vllm_mode`), or "
                    "train a 16-bit Hugging Face model when using vLLM."
                ),
                block_issue_code="compat_conflict",
                blocks=("train", "vllm"),
                remedies=({"set": dict(inp.turn_off_vllm_set), "label": "Turn off vLLM"},),
                facts={"artifact_kind": "gguf", "use_vllm": True},
            )
        )
    if inp.is_vision:
        hits.append(
            _hit(
                "gguf_vlm_incompatible",
                "gguf",
                "vision",
                (
                    "Packed GGUF training is text-only and cannot train a vision-language "
                    "model (VLM) or image dataset."
                ),
                (
                    "Train vision tasks on a 16-bit Hugging Face VLM checkpoint, or use a "
                    "text-only model and dataset with packed GGUF."
                ),
                block_issue_code="images_unsupported",
                blocks=("train",),
                facts={"artifact_kind": "gguf", "vision": True},
            )
        )
    if inp.cast_lm_head_to_fp32:
        hits.append(
            _hit(
                "gguf_cast_lm_head_fp32_incompatible",
                "gguf",
                "cast_lm_head_to_fp32",
                (
                    "`trainer_args.cast_lm_head_to_fp32: true` cannot combine with a packed "
                    "GGUF output head."
                ),
                (
                    "Remove `trainer_args.cast_lm_head_to_fp32` (packed-GGUF chunked loss "
                    "already computes logits and log-probs in FP32)."
                ),
                block_issue_code="compat_conflict",
                blocks=("train", "gguf"),
                facts={"artifact_kind": "gguf", "cast_lm_head_to_fp32": True},
            )
        )
    if inp.include_full_gguf_checks:
        _append_gguf_base_checks(inp, hits)
    return hits


def _append_gguf_base_checks(inp: TrainRulesInput, hits: list[_RuleHit]) -> None:
    if not inp.uses_lora:
        hits.append(
            _hit(
                "gguf_requires_lora",
                "gguf",
                "lora",
                (
                    "Packed GGUF training requires a LoRA adapter; full fine-tuning is not "
                    "supported on quantized GGUF base weights."
                ),
                "Add a `lora:` block (default in `actuator train`), or train a 16-bit HF model.",
                block_issue_code="compat_conflict",
                blocks=("train",),
                facts={"artifact_kind": "gguf", "lora": False},
            )
        )
    if inp.fp8_training is not None:
        hits.append(
            _hit(
                "gguf_fp8_incompatible",
                "gguf",
                "fp8_training",
                (
                    f"FP8 linear training (`fp8_training: {inp.fp8_training}`) requires "
                    "16-bit base weights and cannot combine with a packed GGUF base."
                ),
                "Remove `training.fp8_training` when training on a packed GGUF model.",
                block_issue_code="compat_conflict",
                blocks=("train",),
                facts={"artifact_kind": "gguf", "fp8_training": inp.fp8_training},
            )
        )
    if inp.qat_scheme is not None:
        hits.append(
            _hit(
                "gguf_qat_incompatible",
                "gguf",
                "qat",
                (
                    f"Quantization-aware training (`qat_scheme: {inp.qat_scheme}`) requires "
                    "16-bit base weights and cannot combine with a packed GGUF base."
                ),
                "Remove `training.qat_scheme` when training on a packed GGUF model.",
                block_issue_code="compat_conflict",
                blocks=("train", "qat"),
                facts={"artifact_kind": "gguf", "qat_scheme": inp.qat_scheme},
            )
        )
    if inp.export_mode == "merged":
        hits.append(
            _hit(
                "gguf_merged_export_incompatible",
                "gguf",
                "export_mode",
                (
                    "`export_mode: merged` writes a 16-bit merged HF checkpoint, which is "
                    "not available when training on a packed GGUF base."
                ),
                "Use `--export lora-gguf` or `--export adapter`.",
                block_issue_code="compat_conflict",
                blocks=("train",),
                facts={"artifact_kind": "gguf", "export_mode": "merged"},
            )
        )
    init_lora = inp.lora_args.get("init_lora_weights")
    if isinstance(init_lora, str) and init_lora.strip().lower().startswith(
        ("pissa", "olora", "corda", "loftq")
    ):
        hits.append(
            _hit(
                "gguf_mutating_lora_init_incompatible",
                "gguf",
                "init_lora_weights",
                (
                    f"Base-mutating LoRA initialization (`init_lora_weights: {init_lora!r}`) "
                    "cannot run on frozen packed GGUF base weights."
                ),
                (
                    "Use standard LoRA initialization (omit `init_lora_weights` or set "
                    "`true`/`gaussian`)."
                ),
                block_issue_code="compat_conflict",
                blocks=("train",),
                facts={"artifact_kind": "gguf", "init_lora_weights": init_lora},
            )
        )
    if inp.engine == "unsloth" and inp.gguf_packed is not False:
        hits.append(
            _hit(
                "gguf_unsloth_incompatible",
                "gguf",
                "unsloth",
                "Packed GGUF training cannot run on `training.engine: unsloth`.",
                "Use `training.engine: actuator` or `training.engine: trl`.",
                block_issue_code="compat_conflict",
                blocks=("train", "unsloth"),
                facts={"artifact_kind": "gguf", "engine": "unsloth"},
            )
        )


def collect_offload_and_seq_vllm_hits(
    inp: TrainRulesInput, *, include_per_reward: bool = True, include_custom_opt_seq: bool = False
) -> list[_RuleHit]:
    """Single canonical evaluator for ``offload_layers``, ``cpu_offload_activations``, ``rollout_kv_cache``, and ``vllm_mode: sequential``."""
    from actuator.adapters.trl.vllm_placement import is_sequential_vllm

    hits: list[_RuleHit] = []
    if rollout_kv_cache_mode(inp.rollout_kv_cache) is not None and inp.use_vllm:
        hits.append(
            _hit(
                "rollout_kv_cache_vllm_incompatible",
                "rollout_kv_cache",
                "use_vllm",
                (
                    f"`training.rollout_kv_cache: {inp.rollout_kv_cache}` applies to Hugging "
                    "Face GRPO rollouts and cannot combine with `training.use_vllm: true`."
                ),
                (
                    "Set `training.use_vllm: false` to use compressed HF rollout KV cache, "
                    "or set `training.rollout_kv_cache: none` when generating with vLLM."
                ),
                block_issue_code="compat_conflict",
                blocks=("train", "vllm"),
                remedies=(
                    {"set": dict(inp.turn_off_vllm_set), "label": "Turn off vLLM"},
                    {"set": {"rollout_kv_cache": "none"}, "label": "Disable rollout KV cache"},
                ),
                facts={"rollout_kv_cache": inp.rollout_kv_cache, "use_vllm": True},
            )
        )
    offload_on = offload_layers_active(inp.offload_layers)
    seq_on = is_sequential_vllm(inp.vllm_mode, use_vllm=inp.use_vllm)
    if offload_on:
        if inp.gradient_checkpointing is False:
            hits.append(
                _hit(
                    "offload_layers_requires_grad_ckpt",
                    "offload_layers",
                    "gradient_checkpointing",
                    "`training.offload_layers` requires `training.gradient_checkpointing: true`.",
                    "Set `training.gradient_checkpointing: true` or disable `offload_layers`.",
                    block_issue_code="compat_conflict",
                    blocks=("train",),
                    facts={"offload_layers": inp.offload_layers, "gradient_checkpointing": False},
                )
            )
        if inp.gpus > 1 or inp.distributed in ("fsdp", "fsdp2") or inp.fsdp_enabled:
            hits.append(
                _hit(
                    "offload_layers_fsdp_incompatible",
                    "offload_layers",
                    "fsdp",
                    (
                        "`training.offload_layers` is single-GPU 3-tier layer streaming and "
                        "cannot combine with FSDP2 multi-GPU sharding."
                    ),
                    (
                        "Use single-GPU `--offload-layers auto` or multi-GPU "
                        "`--fsdp-offload`, not both."
                    ),
                    block_issue_code="compat_conflict",
                    blocks=("train",),
                    facts={"offload_layers": inp.offload_layers},
                )
            )
        if _is_colocated_vllm(inp.use_vllm, inp.vllm_mode):
            hits.append(
                _hit(
                    "offload_layers_vllm_colocate_incompatible",
                    "offload_layers",
                    "vllm_mode:colocate",
                    (
                        "`training.offload_layers` cannot combine with colocated vLLM "
                        "(`training.vllm_mode: colocate`) because 3-tier layer streaming and "
                        "colocated vLLM compete for the same GPU's VRAM budget."
                    ),
                    (
                        "Set `training.vllm_mode: server` or `training.vllm_mode: async` on "
                        "a separate GPU, set `training.use_vllm: false`, or disable "
                        "`training.offload_layers` (`none`)."
                    ),
                    block_issue_code="compat_conflict",
                    blocks=("train", "vllm"),
                    remedies=(
                        {"set": dict(inp.turn_off_vllm_set), "label": "Turn off vLLM"},
                        {"set": {"offload_layers": "none"}, "label": "Disable layer offloading"},
                    ),
                    facts={"offload_layers": inp.offload_layers, "vllm_mode": "colocate"},
                )
            )
        if seq_on:
            hits.append(
                _hit(
                    "offload_layers_vllm_sequential_incompatible",
                    "offload_layers",
                    "vllm_mode:sequential",
                    (
                        "`training.offload_layers` cannot combine with sequential vLLM "
                        "(`training.vllm_mode: sequential`)."
                    ),
                    (
                        "Set `training.offload_layers: none` with `training.vllm_mode: "
                        "sequential`, or set `training.use_vllm: false`."
                    ),
                    block_issue_code="compat_conflict",
                    blocks=("train", "vllm"),
                    remedies=(
                        {"set": {"offload_layers": "none"}, "label": "Disable layer offloading"},
                        {"set": dict(inp.turn_off_vllm_set), "label": "Turn off vLLM"},
                    ),
                    facts={"offload_layers": inp.offload_layers, "vllm_mode": "sequential"},
                )
            )
    if inp.cpu_offload_activations:
        if offload_on:
            hits.append(
                _hit(
                    "cpu_offload_activations_offload_layers_incompatible",
                    "cpu_offload_activations",
                    "offload_layers",
                    (
                        "`training.cpu_offload_activations` cannot combine with "
                        "`training.offload_layers`."
                    ),
                    (
                        "Disable `training.cpu_offload_activations` (`false`) or disable "
                        "`training.offload_layers` (`none`)."
                    ),
                    block_issue_code="compat_conflict",
                    blocks=("train",),
                    remedies=(
                        {
                            "set": {"cpu_offload_activations": False},
                            "label": "Disable CPU activation offloading",
                        },
                        {"set": {"offload_layers": "none"}, "label": "Disable layer offloading"},
                    ),
                    facts={"cpu_offload_activations": True, "offload_layers": inp.offload_layers},
                )
            )
        if inp.reentrant_true:
            hits.append(
                _hit(
                    "cpu_offload_activations_reentrant_incompatible",
                    "cpu_offload_activations",
                    "use_reentrant",
                    (
                        "`training.cpu_offload_activations` requires non-reentrant gradient "
                        "checkpointing (`use_reentrant: false`) and cannot combine with "
                        "explicit `use_reentrant: true`."
                    ),
                    (
                        "Remove `use_reentrant: true` (Actuator auto-forces `use_reentrant: "
                        "false`) or disable `training.cpu_offload_activations`."
                    ),
                    block_issue_code="compat_conflict",
                    blocks=("train",),
                    remedies=(
                        {
                            "set": {"cpu_offload_activations": False},
                            "label": "Disable CPU activation offloading",
                        },
                    ),
                    facts={"cpu_offload_activations": True, "use_reentrant": True},
                )
            )
    if seq_on:
        _append_seq_vllm_hits(
            inp,
            hits,
            include_per_reward=include_per_reward,
            include_custom_opt_seq=include_custom_opt_seq,
        )
    resume = inp.resume_from_checkpoint
    if (
        inp.kind == "grpo"
        and inp.has_harness
        and (resume is True or (isinstance(resume, (str, Path)) and bool(str(resume).strip())))
    ):
        em = str(inp.execution_mode or "").strip().lower()
        vm = str(inp.vllm_mode or "").strip().lower()
        known_1gpu = (inp.gpu_count == 1) if inp.gpu_count is not None else inp.explicit_single_gpu
        if (
            em == "sleep_wake_1gpu"
            or vm == "sleep"
            or os.environ.get("ACTUATOR_VLLM_SLEEP_MODE") == "1"
            or (
                em != "shared_vllm_async"
                and not inp.external_vllm_server
                and inp.gpus <= 1
                and known_1gpu
            )
        ):
            hits.append(
                _hit(
                    "harness_sleep_wake_resume_unsupported",
                    "grpo:harness_sleep_wake",
                    "resume_from_checkpoint",
                    (
                        "Single-GPU harness/sleep-wake async GRPO does not support "
                        "`resume_from_checkpoint` because optimizer, scheduler, and rollout "
                        "counter state cannot be restored across sleep/wake cycles."
                    ),
                    (
                        "Remove `training.resume_from_checkpoint`, start a fresh run with "
                        "`transform.init_adapter_path`, or use multi-GPU `execution_mode: "
                        "shared_vllm_async`."
                    ),
                    block_issue_code="compat_conflict",
                    blocks=("train", "grpo", "resume_from_checkpoint"),
                    facts={
                        "resume_from_checkpoint": str(resume),
                        "execution_mode": em or "sleep_wake_1gpu",
                    },
                )
            )
    return hits


def _append_seq_vllm_hits(
    inp: TrainRulesInput,
    hits: list[_RuleHit],
    *,
    include_per_reward: bool,
    include_custom_opt_seq: bool,
) -> None:
    if inp.gpus > 1 or inp.distributed in ("ddp", "fsdp", "fsdp2") or inp.fsdp_enabled:
        hits.append(
            _hit(
                "sequential_vllm_multi_gpu_unsupported",
                "vllm_mode:sequential",
                "distributed:multi_gpu",
                (
                    "`training.vllm_mode: sequential` is a single-GPU stop-and-swap GRPO "
                    "mode and cannot combine with multi-GPU FSDP2/DDP."
                ),
                (
                    "Run with `--gpus 1` for `vllm_mode: sequential`, or switch to "
                    "`training.vllm_mode: async` across multiple GPUs."
                ),
                blocks=("vllm_mode:sequential", "distributed"),
                facts={"vllm_mode": "sequential", "gpus": inp.gpus},
            )
        )
    same_fam, fam_name = _check_sequential_judge_same_family(inp.model, inp.sequential_judge_model)
    if same_fam:
        hits.append(
            _hit(
                "sequential_judge_same_family_as_policy",
                f"sequential_judge:{inp.sequential_judge_model}",
                f"policy:{inp.model}",
                (
                    f"`training.sequential_judge_model` ({inp.sequential_judge_model!r}) "
                    f"shares model family {fam_name!r} with policy model {inp.model!r}, "
                    "risking self-judging reward collapse."
                ),
                "Choose a non-same-family model for `training.sequential_judge_model`.",
                blocks=("vllm_mode:sequential", "sequential_judge"),
                facts={
                    "policy_model": inp.model,
                    "sequential_judge_model": inp.sequential_judge_model,
                    "family": fam_name,
                },
            )
        )
    if include_custom_opt_seq:
        copt = get_custom_optimizer(inp.optim if isinstance(inp.optim, str) else None)
        if (copt is not None) and (copt.uses_linear_hooks):
            hits.append(
                _hit(
                    "custom_optim_sequential_vllm_incompatible",
                    f"optim:{copt.name}",
                    "vllm_mode:sequential",
                    (
                        f"`training.optim: {copt.name}` uses linear autograd hooks and cannot "
                        "combine with `training.vllm_mode: sequential`."
                    ),
                    (
                        "Use `training.vllm_mode: colocate` with `training.vllm_weight_sharing: "
                        "shared`, or switch `training.optim` to `adamw_torch`."
                    ),
                    blocks=(copt.name, "vllm_mode:sequential"),
                    facts={"optim": copt.name, "vllm_mode": "sequential"},
                )
            )
    if inp.multiturn_env:
        hits.append(
            _hit(
                "sequential_vllm_multiturn_env_unsupported",
                "vllm_mode:sequential",
                "transform:environment",
                (
                    "`training.vllm_mode: sequential` does not support multi-turn "
                    "`environment_factory`, `harbor:`, `openenv:`, tool-calling, or external "
                    "harness recipes."
                ),
                "Use `training.vllm_mode: async` or `training.vllm_mode: colocate`.",
                blocks=("vllm_mode:sequential", "environment"),
                facts={"vllm_mode": "sequential"},
            )
        )
    if inp.eval_selection:
        hits.append(
            _hit(
                "sequential_vllm_eval_selection_unsupported",
                "vllm_mode:sequential",
                "training:select_best",
                (
                    "`training.vllm_mode: sequential` does not support `select_best`, "
                    "`early_stop` / `early_stopping_patience`, or `load_best_model_at_end`."
                ),
                (
                    "Remove `select_best` / `early_stop` / `load_best_model_at_end`, or "
                    "switch to `training.vllm_mode: colocate` or `server`."
                ),
                blocks=("vllm_mode:sequential", "eval"),
                facts={"vllm_mode": "sequential"},
            )
        )
    if inp.adaptive_entropy:
        hits.append(
            _hit(
                "sequential_vllm_adaptive_entropy_unsupported",
                "vllm_mode:sequential",
                "trainer_args:use_adaptive_entropy",
                (
                    "`training.vllm_mode: sequential` does not support adaptive entropy "
                    "(`use_adaptive_entropy`)."
                ),
                (
                    "Use fixed `trainer_args.entropy_coef` with `vllm_mode: sequential`, or "
                    "switch to `training.vllm_mode: colocate` or `server`."
                ),
                blocks=("vllm_mode:sequential", "entropy"),
                facts={"vllm_mode": "sequential", "use_adaptive_entropy": True},
            )
        )
    if inp.route_flagged is not None and inp.route_flagged is not False:
        hits.append(
            _hit(
                "sequential_vllm_graft_unsupported",
                "vllm_mode:sequential",
                "training:route_flagged",
                (
                    "`training.vllm_mode: sequential` cannot combine with "
                    "`training.route_flagged` (GRAFT)."
                ),
                "Set `training.use_vllm: false` when using GRAFT.",
                blocks=("vllm_mode:sequential", "graft"),
                facts={"vllm_mode": "sequential", "route_flagged": inp.route_flagged},
            )
        )
    if include_per_reward and inp.per_reward_norm:
        hits.append(
            _hit(
                "per_reward_norm_async_unsupported",
                "vllm_mode:sequential",
                "reward_normalization",
                (
                    "Per-reward normalization (`reward_normalization: per_reward` / "
                    "`normalize_then_sum`) is not supported with `training.vllm_mode: "
                    "sequential`."
                ),
                (
                    "Use `training.vllm_mode: colocate` or `server` with per-reward "
                    "normalization, or use `reward_normalization: group`."
                ),
                blocks=("vllm_mode:sequential", "reward_normalization"),
                facts={"vllm_mode": "sequential", "reward_normalization": "per_reward"},
            )
        )


def collect_fp8_qat_mlx_hits(inp: TrainRulesInput) -> list[_RuleHit]:
    """Single canonical evaluator for FP8 training, QAT/QLoRA conflicts, and MLX merge_back/prequantized."""
    hits: list[_RuleHit] = []
    uses_mlx = inp.engine == "mlx" or inp.quantization == "affine4"
    if uses_mlx and inp.has_merge_back:
        hits.append(
            _hit(
                "mlx_merge_back_unsupported",
                "transform:merge_back",
                "engine:mlx",
                (
                    "`transform.merge_back` blends merged 16-bit weights via mergekit, which "
                    "is not supported on `training.engine: mlx`."
                ),
                (
                    "Remove `transform.merge_back` (and run `actuator merge` afterwards on a "
                    "merged export), or train with `training.engine: trl`."
                ),
                blocks=("train", "merge_back"),
                remedies=({"set": {"engine": "trl"}, "label": "Use the general engine"},),
                facts={"engine": inp.engine or "mlx", "merge_back": True},
            )
        )
    if inp.prequantized_mlx_adapter_mode:
        mode = inp.prequantized_mlx_adapter_mode
        hits.append(
            _hit(
                "prequantized_mlx_adapter_incompatible",
                "train",
                "export",
                (
                    f"Pre-quantized MLX checkpoint `{inp.model or '<model>'}` cannot export a "
                    f"portable `{mode}` adapter directly."
                ),
                (
                    "Omit `export_mode` or set `export_mode: merged` to fuse and dequantize "
                    "into 16-bit weights, or train a 16-bit HF base with `quantization: "
                    "affine4`."
                ),
                blocks=("train", "export"),
                facts={"source": inp.model, "export_mode": mode},
            )
        )
    if inp.quantization in ("nf4", "affine4") and inp.qat_scheme is not None:
        hits.append(
            _hit(
                "qlora_qat_incompatible",
                "qlora",
                "qat",
                (
                    f"QLoRA (`quantization: {inp.quantization}`) cannot be combined with "
                    f"fake-quant QAT (`qat_scheme: {inp.qat_scheme}`)."
                ),
                (
                    "Remove `quantization` to run QAT on 16-bit weights, or remove "
                    "`qat_scheme` to run QLoRA."
                ),
                block_issue_code="qlora_qat_conflict",
                blocks=("qlora", "qat"),
                facts={"quantization": inp.quantization, "qat_scheme": inp.qat_scheme},
            )
        )
    if (
        inp.qat_scheme is not None
        and str(inp.qat_scheme).strip().lower() in STE_QAT_SCHEMES
        and uses_mlx
    ):
        hits.append(
            _hit(
                "ste_qat_unsupported_on_mlx",
                "qat",
                "mlx",
                (
                    f"Sub-4-bit STE recovery QAT (`qat_scheme: {inp.qat_scheme}`) runs on "
                    "PyTorch/CUDA and is incompatible with Apple Silicon MLX."
                ),
                "Use `engine: actuator` or `trl` on PyTorch/CUDA, or drop `qat_scheme` on MLX.",
                block_issue_code="engine_unavailable",
                blocks=("qat", "mlx"),
                facts={
                    "qat_scheme": str(inp.qat_scheme).strip().lower(),
                    "engine": inp.engine or "mlx",
                },
            )
        )
    if inp.fp8_training is not None:
        _append_fp8_hits(inp, uses_mlx, hits)
    return hits


def _append_fp8_hits(inp: TrainRulesInput, uses_mlx: bool, hits: list[_RuleHit]) -> None:
    fp8_mode = str(inp.fp8_training).strip().lower()
    if fp8_mode not in {"tensorwise", "rowwise"}:
        hits.append(
            _hit(
                "fp8_training_invalid_mode",
                "fp8_training",
                "mode",
                (
                    f"Unsupported `fp8_training` mode {inp.fp8_training!r}; choose "
                    "'tensorwise' or 'rowwise'."
                ),
                "Set `fp8_training` to 'tensorwise' or 'rowwise'.",
                block_issue_code="compat_conflict",
                blocks=("train",),
                facts={"field": "fp8_training", "value": inp.fp8_training},
            )
        )
    if inp.qat_scheme is not None:
        hits.append(
            _hit(
                "fp8_training_qat_incompatible",
                "fp8_training",
                "qat",
                (
                    f"FP8 linear training (`fp8_training: {fp8_mode}`) cannot be combined "
                    f"with fake-quant QAT (`qat_scheme: {inp.qat_scheme}`)."
                ),
                (
                    "Remove `fp8_training` to run QAT, or remove `qat_scheme` to train with "
                    "FP8 linear speed."
                ),
                block_issue_code="compat_conflict",
                blocks=("qat",),
                facts={"fp8_training": fp8_mode, "qat_scheme": inp.qat_scheme},
            )
        )
    if inp.quantization in ("nf4", "affine4"):
        hits.append(
            _hit(
                "fp8_training_qlora_incompatible",
                "fp8_training",
                "qlora",
                (
                    f"FP8 linear training (`fp8_training: {fp8_mode}`) requires 16-bit "
                    "weights and cannot be combined with 4-bit quantization (`quantization: "
                    f"{inp.quantization}`)."
                ),
                "Drop `quantization` to train 16-bit weights in FP8, or remove `fp8_training`.",
                block_issue_code="compat_conflict",
                blocks=("qlora",),
                facts={"fp8_training": fp8_mode, "quantization": inp.quantization},
            )
        )
    if inp.kind not in ("sft", "distill"):
        hits.append(
            _hit(
                "fp8_training_method_unsupported",
                "fp8_training",
                inp.kind,
                (
                    f"FP8 linear training (`fp8_training: {fp8_mode}`) supports sft and "
                    f"distill runs, not `{inp.kind}`."
                ),
                "Use `fp8_training` with `sft` or `distill`, or drop `fp8_training`.",
                block_issue_code="compat_conflict",
                blocks=("train",),
                facts={"fp8_training": fp8_mode, "method": inp.kind},
            )
        )
    elif inp.kind == "distill" and inp.distill_on_policy:
        hits.append(
            _hit(
                "fp8_training_distill_on_policy_incompatible",
                "fp8_training",
                "distill_on_policy",
                (
                    f"FP8 linear training (`fp8_training: {fp8_mode}`) cannot combine with "
                    "`distill_on_policy: true`."
                ),
                "Set `distill_on_policy: false` or drop `fp8_training`.",
                block_issue_code="compat_conflict",
                blocks=("train",),
                facts={"fp8_training": fp8_mode, "distill_on_policy": True},
            )
        )
    if inp.packing:
        hits.append(
            _hit(
                "fp8_training_packing_incompatible",
                "fp8_training",
                "packing",
                (
                    f"FP8 linear training (`fp8_training: {fp8_mode}`) cannot combine with "
                    "`packing: true`."
                ),
                "Set `packing: false` or drop `fp8_training`.",
                block_issue_code="compat_conflict",
                blocks=("train",),
                facts={"fp8_training": fp8_mode, "packing": True},
            )
        )
    if uses_mlx:
        hits.append(
            _hit(
                "fp8_training_requires_sm89",
                "fp8_training",
                "mlx",
                "`fp8_training` requires NVIDIA CUDA SM 89+ and is not supported on MLX.",
                "Run `fp8_training` on a CUDA SM 89+ GPU with `engine: actuator` or `trl`.",
                block_issue_code="engine_unavailable",
                blocks=("train",),
                facts={"fp8_training": fp8_mode, "engine": inp.engine},
            )
        )
    elif inp.host_kind is not None and inp.host_kind != "cuda":
        hits.append(
            _hit(
                "fp8_training_requires_sm89",
                "fp8_training",
                inp.host_kind,
                (
                    f"`fp8_training` ({fp8_mode}) requires an NVIDIA CUDA GPU with SM 89+, "
                    f"not {inp.host_kind}."
                ),
                "Run `fp8_training` on an Ada, Hopper, or Blackwell NVIDIA GPU (SM 89+).",
                block_issue_code="sm_unsupported",
                blocks=("train",),
                facts={"fp8_training": fp8_mode, "min_sm": 89, "machine_kind": inp.host_kind},
            )
        )
    elif inp.cc is not None and inp.cc < (8, 9):
        sm_int = inp.cc[0] * 10 + inp.cc[1]
        hits.append(
            _hit(
                "fp8_training_requires_sm89",
                "fp8_training",
                f"sm{sm_int}",
                (
                    f"`fp8_training` ({fp8_mode}) requires NVIDIA SM 89+, but detected "
                    f"compute capability is SM {sm_int}."
                ),
                "Run `fp8_training` on SM 89+ hardware or omit `fp8_training`.",
                block_issue_code="sm_unsupported",
                blocks=("train",),
                facts={"fp8_training": fp8_mode, "min_sm": 89, "sm": sm_int},
            )
        )
    elif inp.sm_unknown and inp.host_kind == "cuda":
        hits.append(
            _hit(
                "sm_unknown",
                "fp8_training",
                "sm_unknown",
                (
                    f"`fp8_training` ({fp8_mode}) requires NVIDIA SM 89+, but GPU compute "
                    "capability could not be verified on this host."
                ),
                "Verify every visible NVIDIA GPU supports SM 89+ before running `fp8_training`.",
                state="degraded",
                blocks=("train",),
                blocks_run=False,
                facts={"fp8_training": fp8_mode, "min_sm": 89},
            )
        )
