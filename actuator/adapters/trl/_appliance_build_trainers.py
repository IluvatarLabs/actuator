"""Shared TRL trainer argument assembly and SFT, distillation, and DPO trainer builders."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from typing import Any

from actuator.adapters.trl._appliance_chat import template_source
from actuator.adapters.trl._appliance_data import (
    _classes,
    _needs_preservation_logits,
    _normalize_vlm_image_columns,
    coerce_dataclass_scalars,
    dev_dataset_for,
    has_image_columns,
)
from actuator.adapters.trl._appliance_load import _dequantized, _model_options
from actuator.adapters.trl._appliance_runtime import (
    _actgra_config_for,
    _config_class,
    _config_fields,
    _normalize_cpu_offload_checkpoint_args,
    appliance_device,
    appliance_dtype,
    fsdp_offloaded,
)
from actuator.errors import ActuatorDefect, ActuatorRefusal
from actuator.recipes.schema import DEFAULT_DPO_BETA, ApplianceRecipe

logger = logging.getLogger(__name__)

LIGER_KERNELS_OFF = dict.fromkeys(
    (
        "rope",
        "cross_entropy",
        "fused_linear_cross_entropy",
        "rms_norm",
        "swiglu",
        "geglu",
        "layer_norm",
        "relu_squared",
    ),
    False,
)

_STOCK = ("optim", "weight_decay", "warmup_steps", "lr_scheduler_type", "logging_steps")
SFT_LIGER_KERNELS = {"cross_entropy": False, "fused_linear_cross_entropy": False}


def _saving(recipe: ApplianceRecipe) -> dict[str, Any]:
    """Resolve checkpoint and dev-eval schedule from ``select_best`` and ``save_steps``."""
    settings = recipe.trainer_settings
    if not settings.select_best and not settings.save_steps:
        return {"save_strategy": "no"}
    saving: dict[str, Any] = {}
    if settings.select_best:
        from actuator.adapters.trl.methods import best_metric

        saving = {
            "eval_strategy": "epoch",
            "save_strategy": "epoch",
            "load_best_model_at_end": True,
            "metric_for_best_model": best_metric(recipe.transform.kind),
            "save_total_limit": 1,
        }
    if settings.save_steps:
        saving.update(save_strategy="steps", save_steps=settings.save_steps)
        if settings.select_best:
            saving.update(eval_strategy="steps", eval_steps=settings.save_steps)
    if settings.save_total_limit is not None:
        saving["save_total_limit"] = settings.save_total_limit
    return saving


def _trl_defaults() -> dict[str, Any]:
    """Return TRL's ``SFTConfig`` defaults for :data:`_STOCK` keys."""
    from dataclasses import fields

    from trl import SFTConfig

    return {f.name: f.default for f in fields(SFTConfig) if f.name in _STOCK}


def trainer_arguments(recipe: ApplianceRecipe, output_dir: str, budget: int) -> dict[str, Any]:
    """Assemble shared TRL training arguments for ``recipe``."""
    from actuator.recipes.optimizers import is_actgra_optimizer, is_custom_optimizer
    from actuator.recipes.plan import resolve_effective_learning_rate

    settings = recipe.trainer_settings
    device = appliance_device(recipe)
    actgra_active = is_actgra_optimizer(settings.optim)
    vocab_adapt_active = recipe.vocab_adapt is not None
    liger_requested = bool(settings.use_liger_kernel)
    if actgra_active and liger_requested:
        logger.info(
            "Disabling use_liger_kernel for optim=%s because ActGRA freezes lm_head; "
            "Actuator fused_loss stays active.",
            settings.optim,
        )
    effective_liger = False if (actgra_active or vocab_adapt_active) else settings.use_liger_kernel
    toggles = {
        "gradient_checkpointing": settings.gradient_checkpointing,
        "use_liger_kernel": (
            False
            if (vocab_adapt_active or (actgra_active and liger_requested))
            else (effective_liger or None)
        ),
        "liger_kernel_config": (
            dict(LIGER_KERNELS_OFF) if effective_liger and settings.engine == "unsloth" else None
        ),
        "padding_free": None if settings.fp8_training else (settings.padding_free or None),
        "activation_offloading": settings.activation_offloading or None,
    }
    declared = {
        "optim": "adamw_torch" if is_custom_optimizer(settings.optim) else settings.optim,
        "weight_decay": settings.weight_decay,
        "warmup_steps": settings.warmup_ratio,
        "lr_scheduler_type": settings.lr_scheduler_type,
    }
    report_to = list(settings.report_to)
    thinking = settings.enable_thinking is not None and (
        "chat_template_kwargs" in _config_fields(recipe)
    )
    lora_ddp = recipe.lora is not None and int(os.environ.get("WORLD_SIZE", "1")) > 1
    coerced_trainer_args = (
        coerce_dataclass_scalars(recipe.trainer_args, _config_class(recipe))
        if recipe.trainer_args
        else {}
    )
    if (actgra_active or vocab_adapt_active) and coerced_trainer_args.get("use_liger_kernel"):
        logger.info(
            "Disabling trainer_args.use_liger_kernel for %s.",
            "vocab_adapt" if vocab_adapt_active else f"optim={settings.optim}",
        )
        coerced_trainer_args = {**coerced_trainer_args, "use_liger_kernel": False}
    if settings.cpu_offload_activations:
        coerced_trainer_args = _normalize_cpu_offload_checkpoint_args(coerced_trainer_args)
    cuda = device == "cuda"
    accelerate = coerced_trainer_args.get("accelerator_config")
    if cuda and isinstance(accelerate, str):
        from transformers.trainer_pt_utils import AcceleratorConfig

        accelerate = AcceleratorConfig.from_json_file(accelerate).to_dict()
    lean: dict[str, Any] = {}
    if settings.engine == "actuator":
        from actuator.adapters.trl.fastpath import lean_step_arguments

        lean = lean_step_arguments(recipe)
    resolved: dict[str, Any] = {
        **{key: value for key, value in toggles.items() if value is not None},
        **_trl_defaults(),
        **{key: value for key, value in declared.items() if value is not None},
        "output_dir": output_dir,
        "per_device_train_batch_size": settings.per_device_train_batch_size,
        "gradient_accumulation_steps": settings.gradient_accumulation_steps,
        "max_steps": budget,
        "learning_rate": resolve_effective_learning_rate(recipe),
        "disable_tqdm": True,
        **_saving(recipe),
        "report_to": report_to,
        **({"run_name": recipe.run.id} if report_to else {}),
        "use_cpu": device == "cpu",
        "seed": recipe.run.seed,
        **({"dataloader_pin_memory": False} if device == "mps" else {}),
        **({"bf16": False, "fp16": False} if appliance_dtype(recipe) is not None else {}),
        **(
            {"chat_template_kwargs": {"enable_thinking": settings.enable_thinking}}
            if thinking
            else {}
        ),
        **({"ddp_find_unused_parameters": False} if lora_ddp else {}),
        **lean,
        **coerced_trainer_args,
        **({"accelerator_config": {**(accelerate or {}), "non_blocking": True}} if cuda else {}),
    }
    if settings.cpu_offload_activations:
        resolved = _normalize_cpu_offload_checkpoint_args(resolved)
    return resolved


def _assistant_only_loss(
    recipe: ApplianceRecipe, tokenizer: Any, dataset: Any, *, refusal: str = "Nothing was trained."
) -> bool:
    """Resolve ``training.assistant_only_loss`` for TRL's ``SFTConfig``."""
    from trl.chat_template_utils import get_training_chat_template, has_generation_markers
    from trl.data_utils import is_conversational

    declared = recipe.trainer_settings.assistant_only_loss
    if declared is False:
        return False
    first_row = dataset[0]
    if (
        declared is None
        and isinstance(first_row, Mapping)
        and "prompt" in first_row
        and "completion" in first_row
    ):
        return False
    why_not = None
    template = tokenizer.chat_template
    if not is_conversational(first_row):
        why_not = (
            "the rows are not conversations (messages), and TRL masks the assistant's turns "
            "in conversations only"
        )
    elif not isinstance(template, str):
        why_not = "the tokenizer has no chat template"
    elif not has_generation_markers(template):
        try:
            get_training_chat_template(tokenizer)
        except ValueError:
            why_not = (
                "TRL has no training version of this model's chat template to mark the "
                "assistant's turns with"
            )
    if declared and why_not:
        from actuator.recipes.pipeline import FlowError

        raise FlowError(
            f"training.assistant_only_loss: true, but {why_not}. Set it to false to train on "
            f"every token, or leave it out to use it wherever TRL can. {refusal}"
        )
    return why_not is None


def _fp8_align_sft_arguments(arguments: dict[str, Any]) -> None:
    """Ensure token batches stay a multiple of 16 for torchao FP8 ``_scaled_mm``."""
    arguments.pop("padding_free", None)
    arguments.pop("packing", None)
    cur_mult = arguments.get("pad_to_multiple_of")
    if (
        isinstance(cur_mult, bool)
        or not isinstance(cur_mult, int)
        or cur_mult < 16
        or cur_mult % 16 != 0
    ):
        base_mult = (
            int(cur_mult)
            if isinstance(cur_mult, int) and not isinstance(cur_mult, bool) and cur_mult > 0
            else 16
        )
        arguments["pad_to_multiple_of"] = ((base_mult + 15) // 16) * 16


def _sft(
    recipe: ApplianceRecipe,
    model: Any,
    tokenizer: Any,
    dataset: Any,
    output_dir: str,
    budget: int,
    *,
    images: bool = False,
) -> Any:
    """Build stock TRL ``SFTTrainer`` with Actuator padding-free, GRAFT, ActGRA, and Liger wiring."""
    from trl import SFTConfig, SFTTrainer
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    from actuator.adapters.trl.methods import peft_config_for

    settings = recipe.trainer_settings
    own = settings.engine == "actuator"
    route = settings.padding_free and not settings.packing and not settings.fp8_training
    switched = route and own
    declared = recipe.training is not None and recipe.training.max_length is not None
    arguments = trainer_arguments(recipe, output_dir, budget)
    if settings.fp8_training:
        _fp8_align_sft_arguments(arguments)
    if settings.route_flagged is not None:
        for flag, msg in (
            (settings.packing or bool(arguments.get("packing")), "packing=True"),
            (
                settings.padding_free or switched or bool(arguments.get("padding_free")),
                "padding_free=True",
            ),
            (
                settings.use_liger_kernel or bool(arguments.get("use_liger_kernel")),
                "use_liger_kernel=True",
            ),
        ):
            if flag:
                raise ActuatorRefusal(
                    f"GRAFT (--route-flagged) cannot combine with {msg} in SFT.",
                    code="compat_conflict",
                )
    liger = own and bool(arguments.pop("use_liger_kernel", False))
    if recipe.vocab_adapt is not None:
        liger = False
        arguments["use_liger_kernel"] = False
        arguments["loss_type"] = "nll"
    if switched:
        arguments.pop("padding_free", None)
    if fsdp_offloaded() and arguments.get("loss_type") is None:
        arguments["loss_type"] = "nll"
    if _needs_preservation_logits(recipe):
        if arguments.get("loss_type") is None:
            arguments["loss_type"] = "nll"
        if not own and arguments.get("use_liger_kernel"):
            arguments["use_liger_kernel"] = False
    args = SFTConfig(
        **arguments,
        max_length=None if route and not (switched and declared) else settings.max_length,
        packing=settings.packing,
        assistant_only_loss=False if images else _assistant_only_loss(recipe, tokenizer, dataset),
    )
    if settings.route_flagged is not None:
        from actuator.adapters.trl.methods import build_graft_sft_trainer

        return build_graft_sft_trainer(
            recipe,
            model,
            tokenizer,
            dataset,
            args,
            eval_dataset=dev_dataset_for(recipe) if settings.select_best else None,
        )
    from actuator.adapters.trl.methods import (
        InitAdapterRefModelProxy,
        _needs_preserve_kl_reference,
        load_init_adapter,
    )
    from actuator.recipes.optimizers import is_actgra_optimizer

    init_meta: dict[str, Any] | None = None
    preserve_ref = False
    if recipe.transform.init_adapter_path is not None:
        preserve_ref = _needs_preserve_kl_reference(recipe)
        model, init_meta = load_init_adapter(
            model,
            recipe,
            tokenizer=tokenizer,
            attach_reference=preserve_ref,
            ref_adapter_name="reference",
        )
        sft_peft_config = None
    else:
        sft_peft_config = peft_config_for(recipe, model)
    sft_cls: type = SFTTrainer
    actgra_cfg = None
    sft_extra: dict[str, Any] = {}
    if is_actgra_optimizer(settings.optim):
        from actuator.adapters.trl.fastpath.actgra import make_actgra_trainer_class

        sft_cls = make_actgra_trainer_class(sft_cls)
        actgra_cfg = _actgra_config_for(recipe)
        sft_extra["actgra_config"] = actgra_cfg
    trainer = sft_cls(
        model=model,
        args=args,
        train_dataset=dataset,
        eval_dataset=dev_dataset_for(recipe) if settings.select_best else None,
        processing_class=tokenizer,
        peft_config=sft_peft_config,
        **sft_extra,
    )
    if actgra_cfg is not None:
        trainer._actuator_actgra_config = actgra_cfg
        trainer.actuator_custom_optim = "actgra"
    if init_meta is not None:
        if preserve_ref and getattr(trainer, "ref_model", None) is None:
            trainer.ref_model = InitAdapterRefModelProxy(
                trainer.model, ref_adapter_name="reference", active_adapter_name="default"
            )
            init_meta["reference_mode"] = "preserve_kl_proxy_ref_adapter"
        else:
            init_meta["reference_mode"] = "sft_no_ref"
        trainer.actuator_init_adapter = init_meta
    if switched and isinstance(trainer.data_collator, DataCollatorForLanguageModeling):
        trainer.data_collator.padding_free = True
        trainer.padding_free = trainer.args.padding_free = True
    if liger:
        trainer.actuator_liger_kernel_config = dict(SFT_LIGER_KERNELS)
    return trainer


def _distill(
    recipe: ApplianceRecipe,
    model: Any,
    tokenizer: Any,
    dataset: Any,
    output_dir: str,
    budget: int,
) -> Any:
    """Build :class:`ActuatorDistillTrainer` with frozen-teacher forward-KL distillation."""
    from trl import SFTConfig

    from actuator.adapters.loading import loaders
    from actuator.adapters.trl.distill import ActuatorDistillTrainer
    from actuator.adapters.trl.methods import peft_config_for
    from actuator.recipes.schema import hub_source, resolve_distill_teacher

    teacher_source = resolve_distill_teacher(recipe.transform.teacher_model, recipe.model)
    temperature = recipe.transform.temperature
    if teacher_source is None or temperature is None:  # pragma: no cover - schema gate
        raise ActuatorDefect(
            "a distillation trainer was requested without teacher_model and temperature"
        )
    is_self_distill = teacher_source == recipe.model or (
        str(recipe.trainer_settings.distill_teacher or "").strip().lower() == "self"
    )
    import torch

    teacher_repo, teacher_revision = hub_source(teacher_source)
    teacher_kwargs: dict[str, Any] = {}
    if is_self_distill:
        teacher_kwargs.update(
            {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
        )
    declared_dtype = recipe.trainer_settings.dtype
    if declared_dtype is not None:
        teacher_kwargs["dtype"] = getattr(torch, declared_dtype)
    elif appliance_device(recipe) == "cuda" and torch.cuda.is_available():
        teacher_kwargs["dtype"] = (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )
    teacher = loaders("distill", None)[0].from_pretrained(
        teacher_repo, revision=teacher_revision, **teacher_kwargs
    )
    arguments = trainer_arguments(recipe, output_dir, budget)
    if recipe.trainer_settings.fp8_training:
        _fp8_align_sft_arguments(arguments)
    args = SFTConfig(
        **arguments,
        max_length=recipe.trainer_settings.max_length,
        use_liger_kernel=False,
        loss_type="nll",
    )
    return ActuatorDistillTrainer(
        model=model,
        teacher_model=teacher,
        teacher_source=teacher_source,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config_for(recipe, model),
        distill_weight=recipe.trainer_settings.distill_weight,
        distill_temperature=float(temperature),
        self_distill=is_self_distill,
    )


def _dpo(
    recipe: ApplianceRecipe,
    model: Any,
    tokenizer: Any,
    dataset: Any,
    output_dir: str,
    budget: int,
    *,
    images: bool = False,
) -> Any:
    """Build stock TRL ``DPOTrainer`` with safe LoRA, init-adapter, ActGRA, and VLM handling."""
    from trl import DPOConfig, DPOTrainer

    from actuator.adapters.loading import loaders
    from actuator.adapters.trl.methods import (
        dpo_loss_type_kwargs,
        load_init_adapter,
        peft_config_for,
    )
    from actuator.recipes.optimizers import is_actgra_optimizer
    from actuator.recipes.schema import hub_source

    settings = recipe.trainer_settings
    is_vlm = bool(images or has_image_columns(dataset) or hasattr(tokenizer, "image_processor"))
    if is_vlm:
        dataset = _normalize_vlm_image_columns(dataset, kind="dpo")
    beta = DEFAULT_DPO_BETA if settings.beta is None else settings.beta
    dpo_args = {**trainer_arguments(recipe, output_dir, budget), **dpo_loss_type_kwargs(recipe)}
    eval_dataset = dev_dataset_for(recipe) if settings.select_best else None
    if is_vlm and eval_dataset is not None:
        eval_dataset = _normalize_vlm_image_columns(eval_dataset, kind="dpo")
    reference = None
    init_meta: dict[str, Any] | None = None
    if recipe.transform.init_adapter_path is not None:
        model, init_meta = load_init_adapter(
            model, recipe, tokenizer=tokenizer, attach_reference=False
        )
        peft_config = None
        init_meta["reference_mode"] = "trl_auto_ref_adapter"
    else:
        from transformers.integrations import is_fsdp_enabled

        peft_config = peft_config_for(recipe, model)
        precompute_ref = bool(dpo_args.get("precompute_ref_log_probs", False))
        if recipe.lora is None and not (precompute_ref and not is_fsdp_enabled()):
            reference_source, reference_revision = hub_source(recipe.model)
            ref_loader = _classes(recipe, images=True)[0] if is_vlm else loaders("dpo", None)[0]
            reference = ref_loader.from_pretrained(
                reference_source,
                revision=reference_revision,
                **_model_options(recipe),
                **_dequantized(recipe),
            )
            template = template_source(recipe)
            if template is not None:
                from trl import clone_chat_template

                reference, _, _ = clone_chat_template(reference, tokenizer, template)
    args = DPOConfig(**dpo_args, max_length=settings.max_length, beta=beta)
    dpo_cls: type = DPOTrainer
    actgra_cfg = None
    dpo_extra: dict[str, Any] = {}
    if is_actgra_optimizer(settings.optim):
        from actuator.adapters.trl.fastpath.actgra import make_actgra_trainer_class

        dpo_cls = make_actgra_trainer_class(dpo_cls)
        actgra_cfg = _actgra_config_for(recipe)
        dpo_extra["actgra_config"] = actgra_cfg
    trainer = dpo_cls(
        model=model,
        ref_model=reference,
        args=args,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        **dpo_extra,
    )
    if actgra_cfg is not None:
        trainer._actuator_actgra_config = actgra_cfg
        trainer.actuator_custom_optim = "actgra"
    if init_meta is not None:
        peft_cfgs = getattr(trainer.model, "peft_config", None)
        if isinstance(peft_cfgs, Mapping) and "ref" in peft_cfgs:
            from actuator.adapters.trl.methods import _freeze_named_adapter_parameters

            _freeze_named_adapter_parameters(trainer.model, "ref")
            init_meta["reference_adapter_attached"] = True
            init_meta["ref_adapter_name"] = "ref"
        trainer.actuator_init_adapter = init_meta
    return trainer
