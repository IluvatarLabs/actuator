"""Decomposed cross-field recipe validators, passthrough checks, and epoch-to-step math."""

from __future__ import annotations

import difflib
import math
from collections.abc import Mapping
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.optimizers import get_custom_optimizer, is_actgra_optimizer
from actuator.recipes.schema._validators_rules import (
    _validate_distill_quant_cuda,
    _validate_graft as _validate_graft,
    _validate_preflight_lora_graft,
    validate_engine,
)
from actuator.recipes.schema.constants import (
    _TRL_GRPO_LOSSES,
    ASYNC_DEFAULT_LOSS,
    ASYNC_LOSSES,
    BUILTIN_ENV,
    FAST_PATH_PARTS,
    GRPO_NUM_GENERATIONS,
    GRPO_NUM_ITERATIONS,
    OWNED_ENGINE_ARGS,
    OWNED_LORA_ARGS,
    OWNED_MODEL_ARGS,
    OWNED_TRAINER_ARGS,
    SDPO_NUM_GENERATIONS,
    TOGGLE_KINDS,
    VERIFIERS,
    _check_rules,
    _valid_checkpoint_skip,
    is_gguf_source,
    offload_layers_active,
    rollout_kv_cache_mode,
    vllm_lora_rank,
    vllm_weight_sharing_active,
)
from actuator.recipes.schema.sections import TrainingSettings


def _validate_cartridge_and_export(recipe: Any, settings: TrainingSettings, kind: str) -> None:
    if kind == "cartridge":
        from actuator.adapters.specialist.cartridge import unsupported_cartridge_export_targets

        exp_extra = getattr(recipe.export, "model_extra", None) or {}
        exp_fmt = getattr(recipe.export, "format", None) if recipe.export is not None else None
        bad = unsupported_cartridge_export_targets(
            exp_fmt, recipe.export_mode, ollama=bool(exp_extra.get("ollama"))
        )
        _check_rules(
            (
                (
                    bool(bad),
                    (
                        "transform.kind: cartridge does not support export/serving target "
                        f"{bad[0] if bad else ''!r}. Soft-prompt cartridges support Hugging "
                        "Face inputs_embeds serving only (set export.format: bundle and load "
                        "via actuator.load_cartridge)."
                    ),
                ),
                (
                    bool(settings.use_vllm or settings.vllm_mode is not None),
                    (
                        "transform.kind: cartridge does not support vLLM serving or rollouts "
                        "(training.use_vllm: true). Soft-prompt cartridges support Hugging "
                        "Face inputs_embeds serving only; set training.use_vllm: false and "
                        "omit vllm_mode."
                    ),
                ),
            )
        )
    elif recipe.export_mode == "bundle" and kind not in ("decision", "router", "reward_head"):
        raise ValueError(
            (
                "export_mode: 'bundle' applies only to cartridge/specialist recipes, not "
                f"{kind!r}; use 'adapter', 'merged', or 'lora-gguf'."
            )
        )


def _validate_vllm_and_optimizers(recipe: Any, settings: TrainingSettings, kind: str) -> None:
    from actuator.adapters.trl.vllm_placement import is_non_colocated_vllm

    has_harness = bool(recipe.transform.harness and str(recipe.transform.harness).strip())
    _check_rules(
        (
            (
                settings.vllm_mode is not None and not settings.use_vllm,
                f"training.vllm_mode: {settings.vllm_mode} requires training.use_vllm: true",
            ),
            (
                rollout_kv_cache_mode(settings.rollout_kv_cache) is not None
                and bool(settings.use_vllm),
                (
                    f"training.rollout_kv_cache: {settings.rollout_kv_cache} applies to "
                    "Hugging Face GRPO rollouts and cannot combine with training.use_vllm: "
                    "true"
                ),
            ),
            (
                rollout_kv_cache_mode(settings.rollout_kv_cache) is not None and has_harness,
                (
                    f"training.rollout_kv_cache: {settings.rollout_kv_cache} is not supported "
                    "with external transform.harness runs"
                ),
            ),
        )
    )
    if vllm_weight_sharing_active(settings.vllm_weight_sharing):
        ws = settings.vllm_weight_sharing
        _check_rules(
            (
                (
                    kind == "distill" and not settings.distill_on_policy,
                    (
                        "training.vllm_weight_sharing on distill requires "
                        "training.distill_on_policy: true"
                    ),
                ),
                (
                    has_harness,
                    (
                        "training.vllm_weight_sharing is not supported with external "
                        "transform.harness runs (which use managed HTTP vLLM servers)"
                    ),
                ),
                (
                    settings.use_vllm is False,
                    (
                        f"training.vllm_weight_sharing: {ws} cannot combine with "
                        "training.use_vllm: false"
                    ),
                ),
                (
                    is_non_colocated_vllm(settings.vllm_mode, use_vllm=True),
                    (
                        f"training.vllm_weight_sharing: {ws} applies to single-GPU colocated "
                        f"vLLM, not training.vllm_mode: {settings.vllm_mode}"
                    ),
                ),
                (
                    settings.engine in ("mlx", "unsloth"),
                    (
                        f"training.vllm_weight_sharing: {ws} requires training.engine: "
                        f"actuator or trl, not {settings.engine!r}"
                    ),
                ),
                (
                    ws == "shared" and recipe.trainer_args.get("vllm_enable_sleep_mode") is True,
                    (
                        "training.vllm_weight_sharing: shared cannot combine with "
                        "trainer_args.vllm_enable_sleep_mode: true; use vllm_weight_sharing: "
                        "sleep instead"
                    ),
                ),
                (
                    ws == "shared" and recipe.trainer_args.get("cast_lm_head_to_fp32") is True,
                    (
                        "training.vllm_weight_sharing: shared cannot combine with "
                        "trainer_args.cast_lm_head_to_fp32: true (casting lm_head breaks "
                        "zero-copy vLLM weight aliasing)"
                    ),
                ),
            )
        )
    if (
        settings.actgra_rank is not None or settings.actgra_remainder_bits is not None
    ) and not is_actgra_optimizer(settings.optim):
        raise ValueError(
            "training.actgra_rank and training.actgra_remainder_bits require training.optim: actgra"
        )
    custom_opt = get_custom_optimizer(settings.optim)
    if custom_opt is not None:
        _check_rules(
            (
                (
                    kind not in custom_opt.supported_kinds,
                    (
                        f"training.optim: {custom_opt.name} supports transform.kind in "
                        f"{custom_opt.supported_kinds}, not {kind!r}"
                    ),
                ),
                (
                    has_harness,
                    (
                        f"training.optim: {custom_opt.name} is not supported with external "
                        "transform.harness runs (agent-harness GRPO uses its own trainer "
                        "loop); use training.optim: adamw_torch or train without "
                        "transform.harness"
                    ),
                ),
                (
                    settings.engine in ("mlx", "unsloth"),
                    (
                        f"training.optim: {custom_opt.name} is not supported on "
                        f"training.engine: {settings.engine}; use training.engine: actuator "
                        "or trl"
                    ),
                ),
                (
                    custom_opt.uses_linear_hooks and settings.vllm_mode == "sequential",
                    (
                        f"training.optim: {custom_opt.name} uses linear autograd hooks and "
                        "cannot combine with training.vllm_mode: sequential; use "
                        "training.vllm_mode: colocate with training.vllm_weight_sharing: "
                        "shared, or switch training.optim to adamw_torch"
                    ),
                ),
            )
        )


def _validate_sequential_mode(recipe: Any, settings: TrainingSettings) -> None:
    env_spec = str(recipe.transform.environment or "").strip()
    builtin_mt = False
    if env_spec.lower().startswith(BUILTIN_ENV):
        from actuator.probes.envs import _REGISTRY

        builtin_mt = bool(
            getattr(
                _REGISTRY.get(env_spec.lower().removeprefix(BUILTIN_ENV).strip()),
                "multi_turn",
                False,
            )
        )
    seq_ctrl = recipe.control_config()
    _check_rules(
        (
            (
                offload_layers_active(settings.offload_layers),
                (
                    "training.vllm_mode: sequential cannot combine with "
                    "training.offload_layers; set training.offload_layers: none or "
                    "disable vLLM (training.use_vllm: false)"
                ),
            ),
            (
                bool(
                    builtin_mt
                    or (env_spec and not env_spec.startswith((BUILTIN_ENV, VERIFIERS)))
                    or recipe.transform.tools
                    or (recipe.transform.harness and str(recipe.transform.harness).strip())
                ),
                (
                    "training.vllm_mode: sequential does not support multi-turn "
                    "environment_factory, harbor:, openenv:, tool-calling, or external "
                    "harness recipes; use training.vllm_mode: async or "
                    "training.vllm_mode: colocate"
                ),
            ),
            (
                bool(
                    settings.select_best
                    or settings.early_stopping_patience is not None
                    or recipe.trainer_args.get("load_best_model_at_end") is True
                ),
                (
                    "training.vllm_mode: sequential does not support "
                    "training.select_best, training.early_stopping_patience, or "
                    "trainer_args.load_best_model_at_end; remove them or switch to "
                    "training.vllm_mode: colocate or server"
                ),
            ),
            (
                recipe.trainer_args.get("use_adaptive_entropy") is True
                or recipe.trainer_args.get("adaptive_entropy") is True,
                (
                    "training.vllm_mode: sequential does not support adaptive entropy "
                    "(trainer_args.use_adaptive_entropy); set fixed "
                    "trainer_args.entropy_coef or switch to training.vllm_mode: colocate "
                    "or server"
                ),
            ),
            (
                settings.route_flagged is not None,
                (
                    "training.vllm_mode: sequential cannot combine with "
                    "training.route_flagged (GRAFT); disable vLLM (training.use_vllm: "
                    "false) to run GRAFT"
                ),
            ),
            (
                bool(
                    seq_ctrl.enabled
                    and seq_ctrl.preserve is not None
                    and seq_ctrl.preserve.project_conflicts
                ),
                (
                    "training.vllm_mode: sequential does not support A-GEM gradient "
                    "projection (control.preserve.project_conflicts); disable "
                    "project_conflicts on GRPO"
                ),
            ),
        )
    )


def _validate_sequential_and_async_vllm(recipe: Any, settings: TrainingSettings, kind: str) -> None:
    is_streamed_gguf_grpo = bool(
        kind == "grpo"
        and not settings.use_vllm
        and settings.gguf_packed is not False
        and is_gguf_source(recipe.model, recipe.gguf_file)
        and offload_layers_active(settings.offload_layers)
    )
    _check_rules(
        (
            (
                settings.vllm_mode == "async" and kind not in ("grpo", "mopd"),
                f"training.vllm_mode: async applies only to grpo or mopd, not {kind!r}",
            ),
            (
                settings.vllm_mode == "sequential" and kind != "grpo",
                f"training.vllm_mode: sequential applies only to grpo, not {kind!r}",
            ),
            (
                settings.stop_after_round is not None
                and settings.vllm_mode != "sequential"
                and not is_streamed_gguf_grpo,
                (
                    "training.stop_after_round applies only to training.vllm_mode: "
                    "sequential or streamed packed-GGUF GRPO"
                ),
            ),
            (
                settings.sequential_judge_model is not None and settings.vllm_mode != "sequential",
                "training.sequential_judge_model applies only to training.vllm_mode: sequential",
            ),
            (
                settings.sequential_judge_reasoning_effort is not None
                and not settings.sequential_judge_model,
                (
                    "training.sequential_judge_reasoning_effort requires "
                    "training.sequential_judge_model"
                ),
            ),
        )
    )
    if settings.sequential_judge_model is not None:
        from actuator.eval.providers import validate_judge_against_policy

        try:
            validate_judge_against_policy(
                settings.sequential_judge_model,
                recipe.model,
                allow_smaller_judge=True,
                context="training.sequential_judge_model",
            )
        except ActuatorRefusal as exc:
            raise ValueError(str(exc)) from exc
    if settings.vllm_mode == "sequential":
        _validate_sequential_mode(recipe, settings)
    if (
        (kind == "grpo")
        and (settings.vllm_mode in ("sequential", "async") or is_streamed_gguf_grpo)
        and ("loss_type" in recipe.trainer_args)
    ):
        unrun = async_loss_problem(recipe.trainer_args["loss_type"])
        if unrun is not None:
            raise ValueError(unrun)
    _check_rules(
        (
            (
                kind == "grpo"
                and settings.vllm_mode in ("sequential", "async")
                and not recipe.trainer_args.get("vllm_importance_sampling_correction", True),
                (
                    f"training.vllm_mode: {settings.vllm_mode} requires "
                    "vllm_importance_sampling_correction enabled"
                ),
            ),
            (
                kind == "mopd" and (not settings.use_vllm or settings.vllm_mode != "async"),
                (
                    "transform.kind: mopd requires training.use_vllm: true and "
                    "training.vllm_mode: async"
                ),
            ),
            (
                kind == "mopd" and recipe.quantization is not None,
                (
                    "transform.kind: mopd cannot combine with quantization: "
                    f"{recipe.quantization!r} (the student vLLM server loads 16-bit base "
                    "weights, so serving a quantized LoRA creates a base-weight precision "
                    "mismatch and merged sync cannot stream packed 4-bit weights). Drop "
                    "quantization for mopd, or use single-GPU on-policy distill "
                    "(transform.kind: distill with training.distill_on_policy: true)"
                ),
            ),
            (
                recipe.transform.external_agent is not None and settings.vllm_mode != "async",
                (
                    "transform.external_agent trains with training.use_vllm: true and "
                    "training.vllm_mode: async (the agent's calls go to the run's own vLLM "
                    "server)"
                ),
            ),
            (
                settings.microbatch_tokens is not None and settings.vllm_mode != "async",
                "training.microbatch_tokens applies to training.vllm_mode: async",
            ),
        )
    )
    if settings.vllm_sync == "adapter":
        _check_rules(
            (
                (
                    settings.vllm_mode != "async",
                    "training.vllm_sync: adapter applies to training.vllm_mode: async",
                ),
                (
                    recipe.lora is None,
                    (
                        "training.vllm_sync: adapter sends the LoRA adapter to the vLLM "
                        "server, and this run trains no LoRA: add a lora section or remove "
                        "vllm_sync"
                    ),
                ),
                (
                    recipe.lora is not None and vllm_lora_rank(recipe.lora.r) is None,
                    (
                        "training.vllm_sync: adapter serves LoRA ranks up to 512 (vLLM's "
                        "largest); lower lora.r or remove vllm_sync"
                    ),
                ),
                (
                    recipe.quantization is not None,
                    (
                        "training.vllm_sync: adapter has the vLLM server run the model's "
                        "full-precision weights with the LoRA beside them, and this run "
                        f"trains the LoRA on a 4-bit copy (quantization: {recipe.quantization}"
                        "), so the server's answers would not come from the model trained: "
                        "remove quantization or vllm_sync"
                    ),
                ),
            )
        )


def validate_training_settings(recipe: Any) -> None:
    """Run all cross-field validation rules for ``ApplianceRecipe`` training settings."""
    kind = recipe.transform.kind
    if kind == "abliterate":
        return
    declared = getattr(recipe.training, "model_fields_set", set())
    _check_rules(
        (
            (
                recipe.training is not None
                and (recipe.training.device is None) != (recipe.training.dtype is None),
                "training.device and training.dtype must be declared together",
            ),
            (
                kind != "sft" and "packing" in declared,
                f"training.packing applies only to sft, not {kind!r}",
            ),
            (
                recipe.budget is not None
                and recipe.budget.epochs is not None
                and getattr(recipe.training, "packing", False),
                (
                    "budget.epochs cannot combine with training.packing because packed step "
                    "counts depend on tokenized lengths; declare budget.steps instead"
                ),
            ),
            (
                kind in ("self_distill", "sdpo") and "beta" in declared,
                (
                    f"training.beta: not valid on {kind!r}; self-distillation uses "
                    "distillation divergence directly rather than a separate KL penalty "
                    "coefficient"
                ),
            ),
        )
    )
    for key, (kinds, why) in TOGGLE_KINDS.items():
        if kind not in kinds and key in declared:
            raise ValueError(f"training.{key}: not valid on {kind!r}; {why}")
    settings = recipe.trainer_settings
    _validate_cartridge_and_export(recipe, settings, kind)
    _validate_vllm_and_optimizers(recipe, settings, kind)
    _validate_sequential_and_async_vllm(recipe, settings, kind)
    _validate_distill_quant_cuda(recipe, settings, declared, kind)
    _validate_preflight_lora_graft(recipe, settings, declared, kind)
    validate_engine(recipe, settings, declared)


def validate_passthroughs(recipe: Any) -> None:
    """Validate ``lora_args``, ``model_args``, ``engine_args``, and ``trainer_args`` boundaries."""
    settings = recipe.trainer_settings
    engine = settings.engine or "trl"
    _check_rules(
        (
            (bool(recipe.lora_args) and recipe.lora is None, "lora_args requires a lora: block"),
            (
                bool(recipe.engine_args) and engine not in ("actuator", "unsloth"),
                f"engine_args is only read by engines 'actuator' and 'unsloth', not {engine!r}",
            ),
        )
    )
    if engine == "actuator":
        wrong = []
        for k, v in recipe.engine_args.items():
            if k in FAST_PATH_PARTS:
                if not isinstance(v, bool):
                    wrong.append(f"engine_args.{k}: {v!r}")
            elif k == "checkpoint_skip_layers":
                if not _valid_checkpoint_skip(v):
                    wrong.append(f"engine_args.{k}: {v!r}")
            elif k == "qsa_attn_q_chunk":
                ok_qsa = (
                    v is None
                    or v is False
                    or (isinstance(v, str) and v.strip().lower() == "auto")
                    or (isinstance(v, int) and not isinstance(v, bool) and v >= 0)
                )
                if not ok_qsa:
                    wrong.append(f"engine_args.{k}: {v!r}")
            elif k in ("actgra_refresh", "actgra_min_sketch_tokens"):
                if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                    wrong.append(f"engine_args.{k}: {v!r}")
                elif not is_actgra_optimizer(settings.optim):
                    raise ValueError(f"engine_args.{k} requires training.optim: actgra")
            else:
                wrong.append(f"engine_args.{k}: {v!r}")
        if wrong:
            raise ValueError(
                f"{', '.join(wrong)}: beside engine 'actuator', engine_args takes booleans "
                f"from {FAST_PATH_PARTS}, checkpoint_skip_layers ('auto', 'max', bool, or int >= 0), "
                "qsa_attn_q_chunk ('auto', false, 0, or int > 0), "
                "or positive integer ActGRA options ('actgra_refresh', 'actgra_min_sketch_tokens')"
            )
    owned_model = dict(OWNED_MODEL_ARGS)
    if engine == "actuator" and recipe.engine_args.get("fast_attention", True):
        owned_model["attn_implementation"] = (
            "engine_args.fast_attention (set fast_attention: false to pass attn_implementation)"
        )
    elif settings.padding_free and engine != "actuator":
        owned_model["attn_implementation"] = "training.padding_free"
    owned_engine = dict(OWNED_ENGINE_ARGS)
    if recipe.transform.kind not in ("sft", "dpo", "kto", "orpo", "simpo", "reward") or (
        settings.padding_free and not settings.packing
    ):
        owned_engine.pop("max_seq_length", None)
    if recipe.transform.kind != "reward":
        owned_engine.pop("num_labels", None)
    problems = [
        f"{block}.{key}: already controlled by {owned[key]}"
        for block, values, owned in (
            ("lora_args", recipe.lora_args, OWNED_LORA_ARGS),
            ("model_args", recipe.model_args, owned_model),
            ("engine_args", recipe.engine_args, owned_engine),
        )
        for key in values
        if key in owned
    ]
    if "vllm_gpu_memory_utilization" in recipe.trainer_args:
        gpu_util = recipe.trainer_args["vllm_gpu_memory_utilization"]
        if gpu_util is not None and (
            isinstance(gpu_util, bool)
            or not isinstance(gpu_util, (int, float))
            or not math.isfinite(gpu_util)
            or not (0.0 < float(gpu_util) <= 1.0)
        ):
            raise ValueError(
                (
                    "trainer_args.vllm_gpu_memory_utilization must be a finite number in (0, "
                    f"1], got {gpu_util!r}"
                )
            )
    if problems:
        raise ValueError("; ".join(problems))


def trainer_args_problem(
    recipe: Any, valid_fields: set[str], *, config: str = "TrainingArguments"
) -> str | None:
    """Validate ``recipe.trainer_args`` against owned keys and installed TRL config fields."""
    if not recipe.trainer_args:
        return None
    problems: list[str] = []
    for key in recipe.trainer_args:
        if key in OWNED_TRAINER_ARGS and not (
            key == "temperature"
            and recipe.transform.kind not in ("distill", "self_distill", "sdpo", "mopd")
        ):
            problems.append(
                f"trainer_args.{key}: set by {OWNED_TRAINER_ARGS[key]}; set it there instead"
            )
        elif key not in valid_fields:
            close = difflib.get_close_matches(key, sorted(valid_fields), n=3)
            hint = f"; did you mean {' or '.join(close)}?" if close else ""
            problems.append(f"trainer_args.{key}: {config} has no field of that name{hint}")
    return "; ".join(problems) or None


def async_loss_problem(value: Any, *, key: str = "trainer_args.loss_type") -> str | None:
    """Return refusal message when ``value`` is not supported by async GRPO, else ``None``."""
    name = str(value).strip().lower()
    if name in ASYNC_LOSSES:
        return None
    runs = (
        f"it runs {ASYNC_DEFAULT_LOSS} (the default, when loss_type is left out), "
        f"{', '.join(ASYNC_LOSSES[1:-1])} and {ASYNC_LOSSES[-1]}"
    )
    elsewhere = (
        (
            f" TRL's {name} is trained by the other GRPO modes (training.vllm_mode: server or "
            "colocate), which run TRL's own trainer."
        )
        if name in _TRL_GRPO_LOSSES
        else ""
    )
    return (
        f"{key}: {value!r} is not a loss the asynchronous GRPO trainer (training.vllm_mode: "
        f"async) runs; {runs}.{elsewhere} Name one of its losses, or remove loss_type."
    )


def _count(trainer_args: Mapping[str, Any] | None, key: str, default: int) -> int:
    val = (trainer_args or {}).get(key)
    return val if (isinstance(val, int) and not isinstance(val, bool) and val > 0) else default


def steps_for_epochs(
    rows: int,
    epochs: int,
    *,
    kind: str,
    batch: int,
    accumulation: int,
    processes: int = 1,
    shape: str | None = None,
    trainer_args: Mapping[str, Any] | None = None,
) -> tuple[int, str]:
    """Compile ``budget.epochs`` into a fixed optimizer step count and explanation string."""
    per_step = batch * accumulation * processes
    where = f"({batch} per device × {accumulation} accumulation × {processes} process(es))"
    if kind in ("grpo", "sdpo"):
        gens = _count(
            trainer_args,
            "num_generations",
            GRPO_NUM_GENERATIONS if kind == "grpo" else SDPO_NUM_GENERATIONS,
        )
        iters = _count(trainer_args, "num_iterations", GRPO_NUM_ITERATIONS)
        seen = rows * gens
        per_pass = seen // per_step * iters
        if per_pass < 1:
            raise ActuatorRefusal(
                f"One pass over {rows} prompts fills no whole batch of completions: {'GRPO' if kind == 'grpo' else 'SDPO'} "
                f"samples {gens} completions per prompt and trains on {per_step} at a "
                f"time, needing at least {math.ceil(per_step / gens)} prompts."
            )
        counted = f"{rows} prompts × {gens} generations"
        formula = f"floor({seen} / {where}) × {iters}"
    else:
        seen = rows * 2 if kind == "kto" and shape == "preference" else rows
        per_pass = math.ceil(seen / per_step)
        counted = f"{seen} unpaired rows (KTO)" if seen != rows else f"{rows} training rows"
        formula = f"ceil({seen} / {where})"
    steps = per_pass * epochs
    return steps, f"{epochs} epoch(s) over {counted}: {formula} × {epochs} = {steps} steps"
