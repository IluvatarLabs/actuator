"""GRPO trainer assembly, environment/reward wiring, sequential/streamed-GGUF setup, and hooks."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import os
import weakref
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.adapters.trl._methods_fetch import HF_WEIGHTS, _name_by_snapshot, pinned_snapshot
from actuator.adapters.trl._methods_lora import InitAdapterRefModelProxy, load_init_adapter
from actuator.adapters.trl._methods_rewards import (
    _apply_reward_combinator,
    _apply_reward_normalization,
    _build_grpo_teacher_guidance_reward,
    _vllm_arguments,
    apply_graceful_abstention_to_rewards,
)
from actuator.adapters.trl._methods_trainers_harness import _build_harness_grpo_trainer
from actuator.errors import ActuatorRefusal
from actuator.recipes.schema import ApplianceRecipe, hub_source

logger = logging.getLogger(__name__)


def _env_dataset(rows: Sequence[Mapping[str, Any]]) -> Any:
    """Build an HF ``Dataset`` from heterogeneous environment rows without Arrow precision loss."""
    from datasets import Dataset

    from actuator.probes.envs.base import ROW_META_JSON_COL

    if not rows:
        return Dataset.from_dict({})
    enriched = []
    for raw in rows:
        item = dict(raw)
        if ROW_META_JSON_COL not in item:
            item[ROW_META_JSON_COL] = json.dumps(
                {k: v for k, v in item.items() if k != "prompt"}, default=str
            )
        enriched.append(item)
    columns = dict.fromkeys(key for row in enriched for key in row)
    columnar = {key: [row.get(key) for row in enriched] for key in columns}
    try:
        return Dataset.from_dict(columnar, on_mixed_types="use_json")
    except TypeError:
        import pyarrow as pa

        safe: dict[str, list[Any]] = {}
        for key, vals in columnar.items():
            try:
                Dataset.from_dict({key: vals})
                safe[key] = vals
            except (TypeError, ValueError, pa.ArrowInvalid, pa.ArrowTypeError):
                safe[key] = [None if v is None else json.dumps(v, default=str) for v in vals]
        return Dataset.from_dict(safe)


def _needs_preserve_kl_reference(recipe: ApplianceRecipe) -> bool:
    ctrl = recipe.control_config()
    if not ctrl.enabled:
        return False
    return ctrl.adaptive_kl is not None or (
        ctrl.preserve is not None and float(ctrl.preserve.kl_coef or 0.0) > 0.0
    )


def _resolve_grpo_env_and_rewards(
    recipe: ApplianceRecipe,
    tokenizer: Any,
    dataset: Any,
    eval_dataset: Any,
    arguments: dict[str, Any],
    extra: dict[str, Any],
    *,
    is_vlm: bool,
) -> tuple[Any, Any, list[Any], Any]:
    from actuator.adapters.trl.environments import (
        HarborEnvironmentAdapter,
        resolve_environment,
        train_tasks,
        trains_on_builtin_env,
        trains_on_openenv,
        trains_on_tasks,
        trains_on_verifiers,
        unscored_follows_environment,
    )
    from actuator.probes.reward import reward_functions

    settings = recipe.trainer_settings
    rollout_env = None
    agent = recipe.transform.external_agent
    if agent is not None:
        from datasets import Dataset

        from actuator.adapters.trl.environments import ExternalAgentEnvironment

        rollout_env = ExternalAgentEnvironment(agent.tasks, agent.command, timeout=agent.timeout)
        return (
            Dataset.from_list(rollout_env.dataset_rows()),
            eval_dataset,
            [rollout_env.reward_func()],
            rollout_env,
        )
    if trains_on_tasks(recipe):
        spec, eval_dataset = train_tasks(recipe)
        extra["environment_factory"] = spec.environment_factory
        if settings.vllm_mode == "async":
            rollout_env = HarborEnvironmentAdapter(spec, name=str(recipe.transform.environment))
        return spec.train_dataset, eval_dataset, list(spec.reward_funcs), rollout_env
    if trains_on_builtin_env(recipe) or trains_on_verifiers(recipe) or trains_on_openenv(recipe):
        rollout_env = resolve_environment(str(recipe.transform.environment))
        bind_runtime = getattr(rollout_env, "bind_runtime", None)
        if callable(bind_runtime):
            bind_runtime(
                tokenizer=getattr(tokenizer, "tokenizer", tokenizer) if is_vlm else tokenizer,
                disable_thinking=(settings.enable_thinking is False),
            )
        if dataset is None or len(dataset) == 0:
            env_rows = rollout_env.dataset_rows()
            raw_task_ids = getattr(recipe.transform, "task_ids", None)
            if raw_task_ids:
                allowed = {str(t).strip() for t in raw_task_ids if str(t).strip()}
                env_rows = [r for r in env_rows if str(r.get("task_id") or "").strip() in allowed]
                if not env_rows:
                    raise ActuatorRefusal(
                        (
                            "transform.task_ids matched zero tasks in "
                            f"{recipe.transform.environment!r}."
                        )
                    )
            dataset = _env_dataset(env_rows)
        funcs = [rollout_env.reward_func()]
        if recipe.transform.reward:
            extra_funcs, extra_weights = reward_functions(
                str(recipe.transform.reward), dataset, training=True
            )
            funcs = unscored_follows_environment(funcs[0], extra_funcs)
            if extra_weights is not None:
                arguments["reward_weights"] = [1.0, *extra_weights]
        if settings.vllm_mode != "async":
            env_factory = rollout_env.trl_environment_factory()
            if env_factory is not None:
                extra["environment_factory"] = env_factory
        return dataset, eval_dataset, funcs, rollout_env

    funcs, weights = reward_functions(str(recipe.transform.reward), dataset, training=True)
    if weights is not None:
        arguments["reward_weights"] = weights
    return dataset, eval_dataset, list(funcs), None


def _configure_sequential_grpo(
    recipe: ApplianceRecipe, arguments: dict[str, Any], extra: dict[str, Any]
) -> type:
    from actuator.adapters.trl.sequential_grpo import (
        SequentialGRPOConfig,
        get_sequential_grpo_trainer_class,
    )
    from actuator.recipes.hardware import vram_limit_gib
    from actuator.recipes.schema import _TRL_GRPO_LOSSES, ASYNC_DEFAULT_LOSS

    if extra.get("environment_factory") is not None or extra.get("tools") is not None:
        raise ActuatorRefusal(
            "training.vllm_mode: sequential does not support multi-turn environment_factory or "
            "tool-calling recipes. Use training.vllm_mode: async or training.vllm_mode: colocate.",
            code="compat_conflict",
        )
    settings = recipe.trainer_settings
    named_loss = str(arguments.pop("loss_type", ASYNC_DEFAULT_LOSS)).strip().lower()
    if named_loss in _TRL_GRPO_LOSSES:
        arguments["loss_type"] = named_loss
    base_snapshot = str(pinned_snapshot(recipe.model, HF_WEIGHTS))
    _, base_revision = hub_source(recipe.model)
    seq_judge_raw = settings.sequential_judge_model
    seq_judge_res = str(pinned_snapshot(seq_judge_raw, HF_WEIGHTS)) if seq_judge_raw else None
    seq_judge_rev = hub_source(seq_judge_raw)[1] if seq_judge_raw else None
    max_imp = recipe.trainer_args.get(
        "vllm_importance_sampling_clip_max",
        recipe.trainer_args.get("vllm_importance_sampling_cap", 10.0),
    )
    seq_max_comp = int(arguments.get("max_completion_length") or settings.max_length or 512)
    seq_max_prompt = int(
        recipe.trainer_args.get("max_prompt_length") or arguments.get("max_prompt_length") or 0
    )
    seq_vllm_max_len = (
        int(recipe.trainer_args["vllm_max_model_length"])
        if recipe.trainer_args.get("vllm_max_model_length") is not None
        else max(
            2048,
            seq_max_comp * 2 + 1024,
            int(settings.max_length or 0),
            seq_max_prompt + seq_max_comp,
        )
    )
    extra["sequential_config"] = SequentialGRPOConfig(
        base_model=base_snapshot,
        base_revision=base_revision,
        policy_model_id=str(recipe.model),
        stop_after_round=settings.stop_after_round,
        sequential_judge_model=seq_judge_res,
        sequential_judge_model_id=seq_judge_raw,
        sequential_judge_revision=seq_judge_rev,
        sequential_judge_reasoning_effort=settings.sequential_judge_reasoning_effort,
        vllm_gpu_memory_utilization=float(
            recipe.trainer_args.get("vllm_gpu_memory_utilization", 0.85)
        ),
        vllm_max_model_len=seq_vllm_max_len,
        max_length=settings.max_length,
        cudagraph_mode="PIECEWISE",
        enforce_eager=bool(recipe.trainer_args.get("vllm_enforce_eager", False)),
        lora_r=recipe.lora.r if recipe.lora is not None else None,
        trust_remote_code=bool(recipe.model_args.get("trust_remote_code", False)),
        enable_thinking=settings.enable_thinking,
        vram_limit_gb=vram_limit_gib(settings.vram_limit_gb),
        loss_type=named_loss,
        max_importance_ratio=float(max_imp) if max_imp is not None else 10.0,
    )
    arguments.pop("vllm_mode", None)
    arguments["use_vllm"] = False
    return get_sequential_grpo_trainer_class()


def _configure_streamed_gguf_grpo(
    recipe: ApplianceRecipe,
    model: Any,
    tokenizer: Any,
    arguments: dict[str, Any],
    extra: dict[str, Any],
) -> type:
    from actuator.adapters.trl.sequential_grpo import (
        LlamaServerRolloutBackend,
        SequentialGRPOConfig,
        get_sequential_grpo_trainer_class,
        resolve_physical_gpu_identity,
    )
    from actuator.eval.quantized import resolve_complete_gguf_shards
    from actuator.recipes.hardware import vram_limit_gib
    from actuator.recipes.schema import _TRL_GRPO_LOSSES, ASYNC_DEFAULT_LOSS

    if extra.get("environment_factory") is not None or extra.get("tools") is not None:
        raise ActuatorRefusal(
            "Streamed packed-GGUF GRPO does not support multi-turn environment_factory or "
            "tool-calling recipes. Use resident packed-GGUF GRPO (offload_layers: none) or "
            "training.vllm_mode: async on a 16-bit HF model.",
            code="compat_conflict",
        )
    settings = recipe.trainer_settings
    base_for_gguf = model.get_base_model() if hasattr(model, "get_base_model") else model
    gguf_manifest = getattr(base_for_gguf, "_actuator_gguf_manifest", None) or getattr(
        model, "_actuator_gguf_manifest", None
    )
    manifest_paths = (
        tuple(gguf_manifest.base_gguf_paths)
        if gguf_manifest is not None and getattr(gguf_manifest, "base_gguf_paths", None)
        else ()
    )
    base_gguf_path: Path | None = None
    if manifest_paths:
        base_gguf_path = Path(os.path.abspath(os.path.expanduser(str(manifest_paths[0]))))
    else:
        cand = Path(os.path.abspath(os.path.expanduser(str(recipe.model))))
        if cand.is_file() and cand.suffix.lower() == ".gguf":
            base_gguf_path = cand
        elif cand.is_dir() and recipe.gguf_file:
            sub = Path(os.path.abspath(str(cand / str(recipe.gguf_file))))
            if sub.is_file():
                base_gguf_path = sub
    if base_gguf_path is None or not base_gguf_path.is_file():
        raise ActuatorRefusal(
            (
                "Streamed packed-GGUF GRPO could not locate the base .gguf file on disk for "
                "llama-server rollouts."
            ),
            code="incompatible_block",
        )
    base_gguf_path = resolve_complete_gguf_shards(
        base_gguf_path, manifest_paths=manifest_paths, check_header=True
    )[0]
    named_loss = str(arguments.pop("loss_type", ASYNC_DEFAULT_LOSS)).strip().lower()
    if named_loss in _TRL_GRPO_LOSSES:
        arguments["loss_type"] = named_loss
    max_imp = recipe.trainer_args.get(
        "vllm_importance_sampling_clip_max",
        recipe.trainer_args.get("vllm_importance_sampling_cap", 10.0),
    )
    seq_max_comp = int(arguments.get("max_completion_length") or settings.max_length or 512)
    seq_max_prompt = int(
        recipe.trainer_args.get("max_prompt_length") or arguments.get("max_prompt_length") or 0
    )
    seq_ctx = max(
        2048, seq_max_comp * 2 + 1024, int(settings.max_length or 0), seq_max_prompt + seq_max_comp
    )
    eff_vram = vram_limit_gib(settings.vram_limit_gb)
    exec_dev = getattr(base_for_gguf, "_actuator_execution_device", None)
    logical_idx = 0
    if exec_dev is not None and ":" in str(exec_dev):
        with contextlib.suppress(ValueError):
            logical_idx = int(str(exec_dev).split(":", 1)[1])
    phys_idx, phys_uuid = resolve_physical_gpu_identity(logical_idx)
    extra["rollout_backend"] = LlamaServerRolloutBackend(
        base_gguf=base_gguf_path,
        tokenizer=tokenizer,
        work_dir=Path(str(arguments.get("output_dir") or ".")) / "_sequential_work",
        gguf_manifest=gguf_manifest,
        gpu_index=phys_idx,
        gpu_uuid=phys_uuid,
        max_model_len=seq_ctx,
        vram_limit_gb=eff_vram,
        lora_dtype="f16",
        seed=int(arguments.get("seed", recipe.run.seed) or 42),
    )
    extra["sequential_config"] = SequentialGRPOConfig(
        base_model=str(base_gguf_path),
        policy_model_id=str(recipe.model),
        stop_after_round=settings.stop_after_round,
        vllm_max_model_len=seq_ctx,
        max_length=settings.max_length,
        lora_r=recipe.lora.r if recipe.lora is not None else None,
        trust_remote_code=bool(recipe.model_args.get("trust_remote_code", False)),
        enable_thinking=settings.enable_thinking,
        vram_limit_gb=eff_vram,
        loss_type=named_loss,
        max_importance_ratio=float(max_imp) if max_imp is not None else 10.0,
        rollout_backend_kind="llama_server",
    )
    arguments.pop("vllm_mode", None)
    arguments["use_vllm"] = False
    return get_sequential_grpo_trainer_class()


def _refuse_packed_gguf_fp32_cast(
    recipe: ApplianceRecipe, model: Any, arguments: Mapping[str, Any]
) -> None:
    if not (
        arguments.get("cast_lm_head_to_fp32") is True
        or recipe.trainer_args.get("cast_lm_head_to_fp32") is True
    ):
        return
    from actuator.recipes.schema import is_gguf_source

    has_packed_head = False
    try:
        from actuator.adapters.trl.fastpath.gguf_packed import is_gguf_output_head

        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        out_head = (
            base.get_output_embeddings()
            if hasattr(base, "get_output_embeddings")
            else getattr(base, "lm_head", None)
        )
        has_packed_head = out_head is not None and is_gguf_output_head(out_head)
    except ImportError:
        pass
    settings = recipe.trainer_settings
    if (
        has_packed_head
        or settings.gguf_packed is True
        or (settings.gguf_packed is not False and is_gguf_source(recipe.model, recipe.gguf_file))
    ):
        raise ActuatorRefusal(
            "trainer_args.cast_lm_head_to_fp32: true is incompatible with packed GGUF output heads "
            "(TRL replaces ActuatorGGUFOutputHead.forward with dense F.linear on packed bytes). "
            "Remove trainer_args.cast_lm_head_to_fp32 (packed-GGUF chunked loss already computes "
            "logits and log-probs in FP32).",
            code="compat_conflict",
        )


def _apply_grpo_post_hooks(trainer: Any, recipe: ApplianceRecipe) -> None:
    from actuator.adapters.trl.rl_stability import (
        freeze_moe_routers,
        install_fp32_router_guard,
        install_lora_merge_aware_bf16,
        is_moe_model,
    )

    settings = recipe.trainer_settings
    is_main = getattr(getattr(trainer, "accelerator", None), "is_main_process", True)
    if is_moe_model(trainer.model) and settings.moe_router != "train":
        frozen = freeze_moe_routers(trainer.model)
        guarded, handles = install_fp32_router_guard(trainer.model)
        trainer._actuator_moe_router_handles = handles
        if (frozen or guarded) and is_main:
            logger.info(
                (
                    "MoE RL stability active: froze %d router module(s) and guarded %d "
                    "router projection(s) in FP32."
                ),
                len(frozen),
                len(guarded),
            )
    if settings.lora_merge_aware == "bf16":
        ctx = install_lora_merge_aware_bf16(trainer.model)
        trainer._actuator_merge_aware_ctx = ctx
        trainer.model._actuator_merge_aware_ctx = ctx
        if is_main:
            logger.info(
                "Merge-aware BF16 LoRA active on %d adapted layer(s).", len(ctx.wrapped_modules)
            )


def _select_grpo_trainer_class(
    recipe: ApplianceRecipe,
    model: Any,
    tokenizer: Any,
    arguments: dict[str, Any],
    extra: dict[str, Any],
    rollout_env: Any,
) -> tuple[type, bool]:
    from trl import GRPOTrainer

    from actuator.adapters.trl.vllm_placement import is_sequential_vllm
    from actuator.recipes.schema import (
        _TRL_GRPO_LOSSES,
        ASYNC_DEFAULT_LOSS,
        is_gguf_source,
        offload_layers_active,
        rollout_kv_cache_mode,
    )

    settings = recipe.trainer_settings
    rollout_kv_mode = rollout_kv_cache_mode(settings.rollout_kv_cache)
    if settings.vllm_mode == "async":
        from actuator.adapters.trl.async_grpo import AsyncAgenticGRPOTrainer

        if rollout_env is not None:
            extra["rollout_environment"] = rollout_env
        if settings.microbatch_tokens is not None:
            extra["microbatch_tokens"] = settings.microbatch_tokens
        if settings.vllm_sync is not None:
            extra["vllm_sync"] = settings.vllm_sync
        named_loss = str(arguments.pop("loss_type", ASYNC_DEFAULT_LOSS)).strip().lower()
        extra["async_loss_type"] = named_loss
        if named_loss in _TRL_GRPO_LOSSES:
            arguments["loss_type"] = named_loss
        return AsyncAgenticGRPOTrainer, False
    if is_sequential_vllm(settings.vllm_mode, use_vllm=settings.use_vllm):
        return _configure_sequential_grpo(recipe, arguments, extra), False
    if (
        not settings.use_vllm
        and settings.gguf_packed is not False
        and is_gguf_source(recipe.model, recipe.gguf_file)
        and offload_layers_active(settings.offload_layers)
    ):
        return _configure_streamed_gguf_grpo(recipe, model, tokenizer, arguments, extra), False
    if settings.engine == "actuator" or rollout_kv_mode is not None:
        from actuator.adapters.trl.async_grpo import ActuatorGRPOTrainer

        if rollout_kv_mode is not None:
            extra["rollout_kv_cache"] = rollout_kv_mode
        return ActuatorGRPOTrainer, True
    return GRPOTrainer, False


def _build_grpo_trainer(
    recipe: ApplianceRecipe,
    model: Any,
    tokenizer: Any,
    dataset: Any,
    output_dir: str,
    *,
    eval_dataset: Any,
    common: dict[str, Any],
    peft_config: Any,
    is_vlm: bool,
    has_init_adapter: bool,
) -> Any:
    from trl import GRPOConfig

    from actuator.adapters.trl.appliance import _model_options, _normalize_vlm_image_columns
    from actuator.adapters.trl.environments import trainer_kwargs, trains_on_harness
    from actuator.adapters.trl.vllm_placement import is_colocated_vllm
    from actuator.adapters.trl.vllm_shared import (
        get_shared_vllm_handle,
        intercept_shared_vllm_generation,
        make_shared_vllm_trainer_cls,
    )
    from actuator.recipes.optimizers import is_actgra_optimizer

    if trains_on_harness(recipe):
        return _build_harness_grpo_trainer(
            recipe, model, tokenizer, dataset, output_dir, common=common, peft_config=peft_config
        )
    if is_vlm:
        dataset = _normalize_vlm_image_columns(dataset, kind="grpo")
        if eval_dataset is not None:
            eval_dataset = _normalize_vlm_image_columns(eval_dataset, kind="grpo")

    settings = recipe.trainer_settings
    arguments = {
        **common,
        "max_completion_length": settings.max_length,
        **_vllm_arguments(recipe, model=model),
    }
    ctrl_cfg = recipe.control_config()
    eff_beta = float(recipe.effective_grpo_beta())
    if eff_beta > 0.0 and (
        float(arguments.get("beta") or 0.0) <= 0.0
        or (ctrl_cfg.enabled and ctrl_cfg.adaptive_kl is not None)
    ):
        arguments["beta"] = eff_beta
    extra = trainer_kwargs(recipe, tokenizer)
    dataset, eval_dataset, funcs, rollout_env = _resolve_grpo_env_and_rewards(
        recipe, tokenizer, dataset, eval_dataset, arguments, extra, is_vlm=is_vlm
    )

    funcs, comb_weights = _apply_reward_combinator(recipe, funcs, dataset)
    funcs = apply_graceful_abstention_to_rewards(recipe, funcs)
    if comb_weights is not None:
        arguments["reward_weights"] = comb_weights
    elif "reward_weights" in arguments and len(arguments["reward_weights"]) != len(funcs):
        if len(funcs) == 1:
            arguments.pop("reward_weights", None)
        else:
            arguments["reward_weights"] = list(arguments["reward_weights"][: len(funcs)])
    _apply_reward_normalization(recipe, arguments)

    trainer_ref: list[Any] = [None]
    if recipe.transform.teacher_model and (recipe.transform.teacher_weight or 0.0) > 0.0:
        teacher_fn = _build_grpo_teacher_guidance_reward(
            recipe,
            model,
            tokenizer,
            teacher_weight=float(recipe.transform.teacher_weight),
            trainer_ref=trainer_ref,
        )
        if arguments.get("reward_weights") is not None:
            arguments["reward_weights"] = [*list(arguments["reward_weights"]), 1.0]
        funcs = [*funcs, teacher_fn]

    colocated = is_colocated_vllm(settings.use_vllm, settings.vllm_mode)
    effective_beta = float(arguments.get("beta") or settings.beta or 0.0)
    reference = recipe.lora is None and effective_beta > 0.0
    if reference:
        ref_opts = _model_options(recipe)
        if ref_opts:
            existing_init = arguments.get("model_init_kwargs")
            arguments["model_init_kwargs"] = {
                **ref_opts,
                **(dict(existing_init) if isinstance(existing_init, Mapping) else {}),
            }

    init_meta = None
    use_grpo_ref_proxy = False
    if has_init_adapter:
        need_ref = effective_beta > 0.0 or _needs_preserve_kl_reference(recipe)
        model, init_meta = load_init_adapter(
            model,
            recipe,
            tokenizer=tokenizer,
            attach_reference=need_ref,
            ref_adapter_name="reference",
        )
        if need_ref:
            valid_fields = {f.name for f in dataclasses.fields(GRPOConfig)}
            if "ref_adapter_name" in valid_fields:
                arguments["ref_adapter_name"] = "reference"
                if "model_adapter_name" in valid_fields:
                    arguments["model_adapter_name"] = "default"
                init_meta["reference_mode"] = "frozen_ref_adapter"
            else:
                use_grpo_ref_proxy = True
                init_meta["reference_mode"] = "proxy_frozen_ref_adapter"
        else:
            init_meta["reference_mode"] = "beta_zero_no_ref"
    if settings.engine != "unsloth" and (colocated or reference):
        _name_by_snapshot(recipe, model)

    shared_handle = get_shared_vllm_handle(model)
    trainer_class, is_actuator_grpo = _select_grpo_trainer_class(
        recipe, model, tokenizer, arguments, extra, rollout_env
    )
    _refuse_packed_gguf_fp32_cast(recipe, model, arguments)

    try:
        grpo_args = GRPOConfig(**arguments)
        if settings.route_flagged is not None:
            from actuator.adapters.trl.async_grpo import ActuatorGRPOTrainer as trainer_class
            from actuator.adapters.trl.graft import (
                attach_graft_branches,
                load_graft_anchor_batches,
                resolve_graft_checker,
                validate_graft_runtime,
            )

            is_actuator_grpo = True
            graft_cfg = validate_graft_runtime(recipe, model=model, args=grpo_args)
            fp16_amp = bool(
                getattr(grpo_args, "fp16", False)
                or (getattr(recipe, "trainer_args", None) or {}).get("fp16", False)
            )
            attach_graft_branches(model, branch_width=graft_cfg.branch_width, fp16=fp16_amp)
            extra["graft_config"] = graft_cfg
            extra["graft_checker"] = resolve_graft_checker(graft_cfg.checker)
            if graft_cfg.anchor_weight > 0.0:
                assert graft_cfg.anchor_dataset is not None
                extra["graft_anchor_batches"] = load_graft_anchor_batches(
                    graft_cfg.anchor_dataset,
                    tokenizer,
                    batch_size=int(grpo_args.per_device_train_batch_size),
                    max_length=int(settings.max_length or 512),
                )
        if shared_handle is not None and not is_actuator_grpo:
            trainer_class = make_shared_vllm_trainer_cls(trainer_class)
        actgra_cfg = None
        if is_actgra_optimizer(settings.optim):
            from actuator.adapters.trl.appliance import _actgra_config_for
            from actuator.adapters.trl.fastpath.actgra import make_actgra_trainer_class

            trainer_class = make_actgra_trainer_class(trainer_class)
            actgra_cfg = _actgra_config_for(recipe)
            extra["actgra_config"] = actgra_cfg
        with intercept_shared_vllm_generation(shared_handle):
            trainer = trainer_class(
                model=model,
                reward_funcs=funcs,
                args=grpo_args,
                train_dataset=dataset,
                eval_dataset=eval_dataset,
                processing_class=tokenizer,
                peft_config=peft_config,
                **extra,
            )
        if actgra_cfg is not None:
            trainer._actuator_actgra_config = actgra_cfg
            trainer.actuator_custom_optim = "actgra"
        if init_meta is not None:
            if use_grpo_ref_proxy and getattr(trainer, "ref_model", None) is None:
                trainer.ref_model = InitAdapterRefModelProxy(
                    trainer.model, ref_adapter_name="reference", active_adapter_name="default"
                )
            trainer.actuator_init_adapter = init_meta
    except BaseException:
        if rollout_env is not None and callable(getattr(rollout_env, "close", None)):
            try:
                rollout_env.close()
            except Exception as exc:
                logger.debug("Ignoring rollout_env.close() error during GRPO setup abort: %s", exc)
        raise

    trainer_ref[0] = trainer
    if rollout_env is not None and callable(getattr(rollout_env, "close", None)):
        weakref.finalize(trainer, rollout_env.close)
    _apply_grpo_post_hooks(trainer, recipe)
    return trainer
