"""Trainer argument assembly, SFT/Distill/DPO builders, build_trainer, and scratch/gather helpers."""

from __future__ import annotations

import functools
import inspect
import logging
import os
import tempfile
import traceback
import weakref
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from actuator.adapters.trl._appliance_build_trainers import (
    LIGER_KERNELS_OFF as LIGER_KERNELS_OFF,
    SFT_LIGER_KERNELS as SFT_LIGER_KERNELS,
    _STOCK as _STOCK,
    _assistant_only_loss as _assistant_only_loss,
    _distill,
    _dpo,
    _fp8_align_sft_arguments as _fp8_align_sft_arguments,
    _saving as _saving,
    _sft,
    _trl_defaults as _trl_defaults,
    trainer_arguments as trainer_arguments,
)
from actuator.adapters.trl._appliance_chat import thinking_setting
from actuator.adapters.trl._appliance_data import (
    _apply_vocab_adapt,
    _images,
    _preflight_vocab_adapt_tokenizer,
    coerce_dataclass_scalars,
    dev_dataset_for,
    load_dataset_for,
)
from actuator.adapters.trl._appliance_load import (
    _install_device_move_guard,
    _is_packed_gguf_recipe,
    _is_streamed_gguf_grpo,
    _load_model,
    _output_dir,
    _tokenizer,
)
from actuator.adapters.trl._appliance_qat import (
    _fp8_restore_callback,
    _loaded_router_config,
    _qat_convert,
    _qat_fsdp_active,
    _qat_warmup_callback,
    _spend_limit_callback,
)
from actuator.adapters.trl._appliance_runtime import (
    _actgra_config_for,
    _normalize_cpu_offload_gc_kwargs,
    appliance_device,
)
from actuator.errors import ActuatorDefect, ActuatorRefusal, plain_error
from actuator.recipes.schema import DEFAULT_MAX_LENGTH, ApplianceRecipe

logger = logging.getLogger(__name__)

CHECKPOINTS_DIR = "checkpoints"
MAX_LENGTH = DEFAULT_MAX_LENGTH


def _resolve_trainer_budget(recipe: ApplianceRecipe, dataset: Any, steps: int | None) -> int:
    """Resolve effective optimizer step budget from explicit steps or epoch count."""
    budget = recipe.budget.steps if steps is None else steps
    if budget is not None:
        return budget
    settings = recipe.trainer_settings
    epochs = recipe.budget.epochs or 1.0
    n_rows = len(dataset) if dataset is not None else 1
    eff_batch = max(
        1,
        settings.per_device_train_batch_size
        * settings.gradient_accumulation_steps
        * max(1, int(os.environ.get("WORLD_SIZE", "1"))),
    )
    return max(1, round(epochs * max(1, n_rows / eff_batch)))


def _dispatch_method_trainer(
    recipe: ApplianceRecipe,
    model: Any,
    tokenizer: Any,
    dataset: Any,
    output_dir: str,
    budget: int,
    *,
    images: bool,
    no_dev_eval: bool,
) -> Any:
    """Instantiate the method-specific TRL trainer and attach Antidoom metadata if active."""
    from actuator.adapters.trl.methods import apply_antidoom_to_dataset, build_method_trainer

    settings = recipe.trainer_settings
    kind = recipe.transform.kind
    on_policy = kind == "distill" and bool(settings.distill_on_policy)
    antidoom_meta: dict[str, Any] | None = None
    if dataset is not None and kind in ("sft", "dpo"):
        dataset, antidoom_meta = apply_antidoom_to_dataset(recipe, dataset)
    if kind == "dpo":
        trainer = _dpo(recipe, model, tokenizer, dataset, output_dir, budget, images=images)
    elif (
        kind in ("kto", "orpo", "simpo", "grpo", "reward", "self_distill", "sdpo", "mopd")
        or on_policy
    ):
        select = settings.select_best and not no_dev_eval and kind != "mopd"
        trainer = build_method_trainer(
            recipe,
            model,
            tokenizer,
            dataset,
            output_dir,
            budget,
            eval_dataset=dev_dataset_for(recipe) if select else None,
            images=images,
        )
    elif kind == "distill":
        trainer = _distill(recipe, model, tokenizer, dataset, output_dir, budget)
    elif kind == "sft":
        trainer = _sft(recipe, model, tokenizer, dataset, output_dir, budget, images=images)
    else:  # pragma: no cover - schema admits only the kinds above
        raise ActuatorDefect(f"build_trainer has no trainer for transform.kind {kind!r}")
    if antidoom_meta is not None and not hasattr(trainer, "actuator_antidoom"):
        trainer.actuator_antidoom = antidoom_meta
    return trainer


def _configure_peft_save_and_check(recipe: ApplianceRecipe, trainer: Any) -> None:
    """Bind safe PEFT ``save_pretrained`` defaults and verify trained embedding layers."""
    from peft import PeftModel

    from actuator.adapters.trl.methods import embedding_layers_problem, name_as_recipe
    from actuator.adapters.trl.vllm_shared import check_shared_vllm_alias, get_shared_vllm_handle

    name_as_recipe(recipe, trainer.model)
    if get_shared_vllm_handle(trainer.model) is not None:
        check_shared_vllm_alias(trainer.model)
    if not isinstance(trainer.model, PeftModel):
        return
    save_partial_kwargs: dict[str, Any] = {"save_embedding_layers": False}
    peft_cfgs = getattr(trainer.model, "peft_config", None)
    if isinstance(peft_cfgs, Mapping) and len(peft_cfgs) > 1:
        active_name = getattr(trainer.model, "active_adapter", None)
        selected_name: str | None = (
            active_name
            if isinstance(active_name, str) and active_name in peft_cfgs
            else ("default" if "default" in peft_cfgs else None)
        )
        if selected_name is not None:
            try:
                sig_params = inspect.signature(trainer.model.save_pretrained).parameters
            except (TypeError, ValueError):
                sig_params = {}
            if "selected_adapters" in sig_params:
                save_partial_kwargs["selected_adapters"] = [selected_name]
    trainer.model.save_pretrained = functools.partial(
        trainer.model.save_pretrained, **save_partial_kwargs
    )
    problem = embedding_layers_problem(recipe, trainer)
    if problem:
        from actuator.recipes.pipeline import FlowError

        raise FlowError(f"{problem} Nothing was trained.")


def _attach_trainer_callbacks(
    recipe: ApplianceRecipe,
    trainer: Any,
    *,
    run_dir: Path | None,
    keep_router: Callable[[Any], None],
) -> dict[str, Any] | None:
    """Attach stop, completions, shortcuts, spend-limit, QAT, FP8, and router callbacks."""
    from transformers import EarlyStoppingCallback, PrinterCallback

    from actuator.adapters.trl.progress import (
        COMPLETIONS_FILE,
        STOP_FILE,
        CompletionsCallback,
        ShortcutsCallback,
        StopFileCallback,
    )
    from actuator.audit.spend import active_spend_ledger

    settings = recipe.trainer_settings
    trainer.remove_callback(PrinterCallback)
    if settings.early_stopping_patience is not None:
        trainer.add_callback(
            EarlyStoppingCallback(early_stopping_patience=settings.early_stopping_patience)
        )
    if run_dir is not None or trainer.accelerator.num_processes > 1:
        stop = None if run_dir is None else Path(run_dir) / STOP_FILE
        trainer.add_callback(StopFileCallback(stop, trainer.accelerator))
    if run_dir is not None:
        trainer.add_callback(CompletionsCallback(trainer, Path(run_dir) / COMPLETIONS_FILE))
        if hasattr(trainer, "run_dir"):
            trainer.run_dir = Path(run_dir)
    if recipe.transform.kind == "grpo" and getattr(trainer, "actuator_shortcuts", None) is None:
        trainer.add_callback(ShortcutsCallback(trainer))
    spend_ledger = active_spend_ledger()
    if (
        spend_ledger is not None
        and spend_ledger.max_cost_usd is not None
        and spend_ledger.gpu_hourly_usd is not None
    ):
        trainer.add_callback(
            _spend_limit_callback(
                spend_ledger,
                num_processes=int(getattr(trainer.accelerator, "num_processes", 1) or 1),
            )
        )
    qat_state: dict[str, Any] | None = None
    if settings.qat_scheme is not None:
        warmup_steps = int(settings.qat_warmup_steps or 0)
        prepared_now = warmup_steps == 0
        qat_state = {
            "scheme": settings.qat_scheme,
            "warmup_steps": warmup_steps,
            "prepared": prepared_now,
            "prepared_at_step": 0 if prepared_now else None,
            "converted": False,
        }
        if warmup_steps > 0:
            if _qat_fsdp_active(recipe) or getattr(trainer, "is_fsdp_enabled", False):
                raise ActuatorRefusal(
                    (
                        "training.qat_warmup_steps > 0 cannot run with FSDP/FSDP2; set "
                        "training.qat_warmup_steps: 0 or train without FSDP."
                    ),
                    code="compat_conflict",
                    facts={"qat_warmup_steps": warmup_steps, "fsdp": True},
                )
            trainer.add_callback(_qat_warmup_callback(settings.qat_scheme, warmup_steps, qat_state))
        trainer.add_callback(_qat_convert(settings.qat_scheme, qat_state))
    if settings.fp8_training is not None:
        trainer.add_callback(_fp8_restore_callback())
    keep_router(trainer)
    return qat_state


def _populate_trainer_metadata(
    recipe: ApplianceRecipe,
    trainer: Any,
    *,
    engine: str,
    qat_state: dict[str, Any] | None,
    va_receipt_dict: dict[str, Any] | None,
    scratch_dir: str,
) -> None:
    """Stamp ``actuator_*`` receipt metadata attributes onto ``trainer``."""
    from actuator.recipes.schema import rollout_kv_cache_mode

    settings = recipe.trainer_settings
    base_for_meta = (
        trainer.model.get_base_model()
        if hasattr(trainer.model, "get_base_model")
        else trainer.model
    )
    gguf_manifest = getattr(base_for_meta, "_actuator_gguf_manifest", None)
    trainer.actuator_engine = engine
    trainer.actuator_trainer_args = tuple(recipe.trainer_args)
    trainer.actuator_lora_args = tuple(recipe.lora_args)
    trainer.actuator_qat_state = qat_state
    if va_receipt_dict is not None:
        trainer.actuator_vocab_adapt = dict(va_receipt_dict)
    trainer.actuator_loaded = {
        "model_args": dict(recipe.model_args),
        "engine_args": dict(recipe.engine_args),
        **({"vocab_adapt": dict(va_receipt_dict)} if va_receipt_dict is not None else {}),
        "qat_scheme": settings.qat_scheme,
        "qat_warmup_steps": int(settings.qat_warmup_steps or 0),
        "fp8_training": settings.fp8_training,
        "chat_template": settings.chat_template,
        "enable_thinking": thinking_setting(recipe),
        "experts_in_4bit": settings.experts_in_4bit,
        "moe_chunk_size": settings.moe_chunk_size,
        "ple_cpu_offload": settings.ple_cpu_offload,
        "gguf_packed": _is_packed_gguf_recipe(recipe),
        "offload_layers": settings.offload_layers,
        "engram_offload": settings.engram_offload,
        "vram_limit_gb": settings.vram_limit_gb,
        "rollout_kv_cache": rollout_kv_cache_mode(settings.rollout_kv_cache),
        **(
            {"init_adapter": dict(trainer.actuator_init_adapter)}
            if isinstance(getattr(trainer, "actuator_init_adapter", None), Mapping)
            else {}
        ),
        **(
            {"gguf_quant_summary": gguf_manifest.quant_summary}
            if gguf_manifest is not None and gguf_manifest.quant_summary
            else {}
        ),
        **(
            {"skald": dict(trainer.actuator_skald)}
            if isinstance(getattr(trainer, "actuator_skald", None), Mapping)
            else {}
        ),
        **(
            {"uni_mopd": dict(trainer.actuator_uni_mopd)}
            if isinstance(getattr(trainer, "actuator_uni_mopd", None), Mapping)
            else {}
        ),
    }
    trainer.actuator_train_kwargs = train_kwargs(recipe)
    trainer.actuator_scratch = scratch_dir


def _install_trainer_runtime_hooks(recipe: ApplianceRecipe, trainer: Any, *, engine: str) -> None:
    """Install MoE router freeze, chunked MoE, fastpath, packed GGUF loss, layer stream, and CPU activation offload."""
    from actuator.adapters.trl.methods import install_packed_gguf_loss
    from actuator.adapters.trl.vllm_shared import check_shared_vllm_alias, get_shared_vllm_handle
    from actuator.recipes.memory import freezes_moe_router
    from actuator.recipes.schema import offload_layers_active

    settings = recipe.trainer_settings
    if (
        freezes_moe_router(recipe)
        and getattr(trainer, "_actuator_moe_router_handles", None) is None
    ):
        from actuator.adapters.trl.rl_stability import freeze_moe_routers, is_moe_model

        if is_moe_model(trainer.model):
            freeze_moe_routers(trainer.model)
    if settings.moe_chunk_size:
        from actuator.adapters.trl.fastpath import patch_chunked_moe_mlp

        trainer.actuator_moe_chunk = patch_chunked_moe_mlp(
            trainer.model, chunk_size=int(settings.moe_chunk_size)
        )
    if engine == "actuator":
        from actuator.adapters.trl.fastpath import install

        fastpath_recipe = (
            recipe.model_copy(update={"engine_args": {**recipe.engine_args, "fused_loss": False}})
            if recipe.vocab_adapt is not None
            else recipe
        )
        install(trainer, fastpath_recipe)
    if get_shared_vllm_handle(trainer.model) is not None:
        check_shared_vllm_alias(trainer.model)
    install_packed_gguf_loss(trainer, trainer.model)
    if (
        offload_layers_active(settings.offload_layers)
        and engine != "unsloth"
        and appliance_device(recipe) == "cuda"
    ):
        import torch
        from transformers.integrations import is_fsdp_enabled

        if torch.cuda.is_available() and not is_fsdp_enabled():
            from actuator.adapters.trl.fastpath.layer_stream import install_layer_stream

            base_mod = (
                trainer.model.get_base_model()
                if hasattr(trainer.model, "get_base_model")
                else trainer.model
            )
            install_layer_stream(
                trainer.model,
                offload_layers=settings.offload_layers,
                device=getattr(
                    base_mod, "_actuator_execution_device", f"cuda:{torch.cuda.current_device()}"
                ),
                vram_limit_bytes=getattr(base_mod, "_actuator_vram_limit_bytes", None),
                tier_specs=getattr(base_mod, "_actuator_tier_specs", None),
                seq_len=int(settings.max_length or 2048),
                batch_size=int(settings.per_device_train_batch_size or 1),
                lora_params=sum(p.numel() for p in trainer.model.parameters() if p.requires_grad),
                refuse_generate=_is_streamed_gguf_grpo(recipe),
            )
            trainer.actuator_layer_stream = True
    if (
        settings.cpu_offload_activations
        and engine != "unsloth"
        and appliance_device(recipe) == "cuda"
    ):
        if offload_layers_active(settings.offload_layers):
            from actuator.recipes.pipeline import FlowError

            raise FlowError(
                "training.cpu_offload_activations cannot combine with training.offload_layers."
            )
        from actuator.adapters.trl.fastpath.checkpoint import install_cpu_offload_activations

        gc_kw = getattr(trainer.args, "gradient_checkpointing_kwargs", None)
        ac_kw = getattr(trainer.args, "activation_checkpointing_kwargs", None)
        norm_gc = _normalize_cpu_offload_gc_kwargs(gc_kw, key_name="gradient_checkpointing_kwargs")
        norm_ac = (
            _normalize_cpu_offload_gc_kwargs(ac_kw, key_name="activation_checkpointing_kwargs")
            if ac_kw is not None
            else None
        )
        trainer.actuator_cpu_offload_activations = install_cpu_offload_activations(
            trainer.model,
            gradient_checkpointing_kwargs=norm_ac if norm_ac is not None else norm_gc,
        )


def build_trainer(
    recipe: ApplianceRecipe,
    *,
    steps: int | None = None,
    run_dir: Path | None = None,
    preloaded_model: Any = None,
    preloaded_tokenizer: Any = None,
    preloaded_dataset: Any = None,
    vocab_adapt_receipt: Mapping[str, Any] | None = None,
) -> tuple[Any, Any]:
    """Return ``(trainer, tokenizer)`` configured for ``recipe``'s transform and engine."""
    from peft import PeftModel, get_peft_model
    from transformers import set_seed

    from actuator.adapters.trl.environments import (
        trains_on_harness,
        trains_on_managed_env,
        trains_on_tasks,
    )
    from actuator.adapters.trl.methods import uses_harness_sleep_wake

    set_seed(recipe.run.seed)
    if recipe.lora_args:
        from peft import LoraConfig

        coerced_lora = coerce_dataclass_scalars(recipe.lora_args, LoraConfig)
        if coerced_lora != recipe.lora_args:
            recipe = recipe.model_copy(update={"lora_args": coerced_lora})
    settings = recipe.trainer_settings
    engine = settings.engine or "trl"
    kind = recipe.transform.kind
    images = _images(recipe)
    tokenizer = (
        preloaded_tokenizer
        if preloaded_tokenizer is not None
        else _tokenizer(recipe, images=images, allow_gguf_download=True)
    )
    if preloaded_model is None and recipe.vocab_adapt is not None:
        _preflight_vocab_adapt_tokenizer(recipe, tokenizer)
    harness = kind == "grpo" and trains_on_harness(recipe)
    defer_model_load = harness and not uses_harness_sleep_wake(recipe)
    if preloaded_model is not None:
        model = preloaded_model
        keep_router = _loaded_router_config(model)
    elif defer_model_load:
        model = None
        keep_router: Callable[[Any], None] = lambda _trainer: None
    elif engine == "unsloth":
        from actuator.adapters.trl.unsloth import load

        model = load(recipe, tokenizer, images=images)
        keep_router = _loaded_router_config(model)
    else:
        model = _load_model(recipe, tokenizer, images=images)
        keep_router = _loaded_router_config(model)
    if getattr(model, "_actuator_prevent_device_move", False):
        _install_device_move_guard()
    if model is not None:
        from actuator.recipes.optimizers import is_actgra_optimizer

        if is_actgra_optimizer(settings.optim):
            from actuator.adapters.trl.fastpath.actgra import prepare_actgra_model

            prepare_actgra_model(model, _actgra_config_for(recipe))
    tasks = trains_on_tasks(recipe)
    managed_env = (trains_on_managed_env(recipe) or harness) and recipe.transform.dataset is None
    dataset = (
        preloaded_dataset
        if preloaded_dataset is not None
        else (None if (tasks or managed_env) else load_dataset_for(recipe))
    )
    va_receipt_dict: dict[str, Any] | None = (
        dict(vocab_adapt_receipt) if vocab_adapt_receipt is not None else None
    )
    if recipe.vocab_adapt is not None and va_receipt_dict is None and model is not None:
        tokenizer, va_receipt_dict = _apply_vocab_adapt(recipe, model, tokenizer, dataset=dataset)
    workdir = tempfile.TemporaryDirectory(
        prefix=f"actuator-{recipe.run.id}-", ignore_cleanup_errors=True
    )
    try:
        output_dir = _output_dir(recipe, run_dir, workdir.name)
        budget = _resolve_trainer_budget(recipe, dataset, steps)
        trainer = _dispatch_method_trainer(
            recipe,
            model,
            tokenizer,
            dataset,
            output_dir,
            budget,
            images=images,
            no_dev_eval=tasks or harness,
        )
        _configure_peft_save_and_check(recipe, trainer)
        qat_state = _attach_trainer_callbacks(
            recipe, trainer, run_dir=run_dir, keep_router=keep_router
        )
        _populate_trainer_metadata(
            recipe,
            trainer,
            engine=engine,
            qat_state=qat_state,
            va_receipt_dict=va_receipt_dict,
            scratch_dir=workdir.name,
        )
        _install_trainer_runtime_hooks(recipe, trainer, engine=engine)
    except Exception as exc:
        workdir.cleanup()
        from_pretrained_fn = getattr(
            PeftModel.from_pretrained, "__func__", PeftModel.from_pretrained
        )
        peft_codes = {get_peft_model.__code__, getattr(from_pretrained_fn, "__code__", None)}
        own = any(frame.f_code in peft_codes for frame, _ in traceback.walk_tb(exc.__traceback__))
        if not own or plain_error(exc) is not None:
            raise
        from actuator.recipes.pipeline import FlowError

        raise FlowError(
            f"PEFT cannot put this run's LoRA on {recipe.model}. The layers are named in lora.targets "
            f"(--lora-targets; all-linear takes every attention and MLP linear layer, shared-backbone "
            f"takes non-routed attention and shared-expert layers) and in lora_args (--lora-args). "
            f"Nothing was trained. PEFT's words: {' '.join(str(exc).split())}"
        ) from exc
    except BaseException:
        workdir.cleanup()
        raise
    trainer.actuator_scratch_finalizer = weakref.finalize(trainer, workdir.cleanup)
    return trainer, tokenizer


def train_kwargs(recipe: ApplianceRecipe) -> dict[str, Any]:
    """Return ``resume_from_checkpoint`` kwargs for ``trainer.train()`` when resuming."""
    path = recipe.trainer_settings.resume_from_checkpoint
    return {"resume_from_checkpoint": str(path)} if path else {}
