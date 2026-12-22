"""Method-specific TRL trainer builders (KTO, ORPO, SimPO, GRPO, harness GRPO, self-distill, SDPO)."""

from __future__ import annotations

import logging
import sys
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.adapters.trl._methods_lora import (
    InitAdapterRefModelProxy,
    _freeze_named_adapter_parameters,
    load_init_adapter,
)
from actuator.adapters.trl._methods_trainers_grpo import (
    _apply_grpo_post_hooks as _apply_grpo_post_hooks,
    _build_grpo_trainer as _build_grpo_trainer,
    _configure_sequential_grpo as _configure_sequential_grpo,
    _configure_streamed_gguf_grpo as _configure_streamed_gguf_grpo,
    _env_dataset as _env_dataset,
    _needs_preserve_kl_reference,
    _refuse_packed_gguf_fp32_cast as _refuse_packed_gguf_fp32_cast,
    _resolve_grpo_env_and_rewards as _resolve_grpo_env_and_rewards,
    _select_grpo_trainer_class as _select_grpo_trainer_class,
)
from actuator.adapters.trl._methods_trainers_harness import (
    _build_harness_grpo_trainer as _build_harness_grpo_trainer,
    _build_harness_sleep_wake_trainer as _build_harness_sleep_wake_trainer,
    _resolve_async_grpo_dtype as _resolve_async_grpo_dtype,
    uses_harness_sleep_wake as uses_harness_sleep_wake,
)
from actuator.errors import ActuatorRefusal
from actuator.recipes.schema import ApplianceRecipe, hub_source

logger = logging.getLogger(__name__)


def dpo_loss_type_kwargs(recipe: ApplianceRecipe) -> dict[str, Any]:
    if recipe.transform.kind != "dpo":
        return {}
    loss_type = recipe.trainer_settings.dpo_loss_type
    return {"loss_type": str(loss_type)} if loss_type is not None else {}


def _prepare_self_distill_init_adapter(
    recipe: ApplianceRecipe, common: dict[str, Any]
) -> tuple[ApplianceRecipe, dict[str, Any], str, str]:
    declared = getattr(recipe.transform, "teacher_model_kind", None) or "ema"
    if declared == "init_adapter":
        explicit_rate = recipe.trainer_args.get("teacher_update_rate")
        if explicit_rate is not None and float(explicit_rate) != 0.0:
            raise ActuatorRefusal(
                "transform.teacher_model_kind: 'init_adapter' freezes the Stage-1 adapter as "
                f"teacher (teacher_update_rate=0.0) and conflicts with trainer_args.teacher_update_rate={explicit_rate}.",
                code="compat_conflict",
            )
        eff_recipe = recipe.model_copy(
            update={"transform": recipe.transform.model_copy(update={"teacher_model_kind": "ema"})}
        )
        return (
            eff_recipe,
            {**common, "teacher_update_rate": 0.0},
            declared,
            "frozen_init_adapter_ema",
        )
    if declared == "ema":
        return recipe, common, declared, "ema_initialized_from_init_adapter"
    if declared == "base":
        logger.info(
            "init_adapter_path active on %s with teacher_model_kind='base': teacher will score "
            "with raw adapter-disabled base weights.",
            recipe.transform.kind,
        )
        return recipe, common, declared, "raw_base_via_disable_adapter"
    return recipe, common, declared, "live_student"


def _seed_init_adapter_ema_teacher(trainer: Any, recipe: ApplianceRecipe) -> Any | None:
    """Register a callback after TRL's ``PEFTAdapterEMACallback`` seeding the EMA teacher from Stage-1 weights."""
    from actuator.adapters.trl.self_distill import EMA_FILE, _find_peft_ema_callback

    ema = _find_peft_ema_callback(
        getattr(getattr(trainer, "callback_handler", None), "callbacks", None) or ()
    )
    if ema is None:
        return None
    base_cls: type = object
    if "transformers" in sys.modules:
        try:
            from transformers import TrainerCallback

            base_cls = TrainerCallback
        except (ImportError, ValueError):
            base_cls = object

    def _on_train_begin(self: Any, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        del args, state, control, kwargs
        if self.resume is not None and (Path(self.resume) / EMA_FILE).is_file():
            return
        if not getattr(self.ema, "_initialized", False) and callable(
            getattr(self.ema, "_initialize_teacher_adapter", None)
        ):
            self.ema._initialize_teacher_adapter()
        from peft import get_peft_model_state_dict, set_peft_model_state_dict

        acc = getattr(self.ema, "accelerator", None)
        model = self.ema.model if acc is None else acc.unwrap_model(self.ema.model)
        student_adapter = getattr(model, "active_adapter", None) or "default"
        teacher_adapter = getattr(self.ema, "teacher_adapter_name", "teacher")
        student_state = (
            self.ema._get_student_state_dict()
            if callable(getattr(self.ema, "_get_student_state_dict", None))
            else get_peft_model_state_dict(model, adapter_name=student_adapter)
        )
        shadow = getattr(self.ema, "shadow_weights", None)
        if shadow is None:
            self.ema.shadow_weights = {
                k: (v.detach().clone() if hasattr(v, "detach") else v)
                for k, v in student_state.items()
            }
        else:
            for key, val in student_state.items():
                if key in shadow and hasattr(shadow[key], "copy_"):
                    src = val.detach() if hasattr(val, "detach") else val
                    if hasattr(src, "to") and hasattr(shadow[key], "device"):
                        src = src.to(device=shadow[key].device, dtype=shadow[key].dtype)
                    shadow[key].copy_(src)
                else:
                    shadow[key] = val.detach().clone() if hasattr(val, "detach") else val
        model.set_adapter(teacher_adapter)
        try:
            set_peft_model_state_dict(model, self.ema.shadow_weights, adapter_name=teacher_adapter)
        finally:
            model.set_adapter(student_adapter)
        if hasattr(model, "named_parameters"):
            _freeze_named_adapter_parameters(model, teacher_adapter)
        self.seeded = True

    def _init_cb(self: Any, ema_cb: Any, resume: str | None) -> None:
        self.ema = ema_cb
        self.resume = resume
        self.seeded = False

    cb_cls = type(
        "_SeedInitAdapterTeacherCallback",
        (base_cls,),
        {"__init__": _init_cb, "on_train_begin": _on_train_begin},
    )
    cb = cb_cls(ema, recipe.trainer_settings.resume_from_checkpoint)
    trainer.add_callback(cb)
    return cb


def _attach_init_adapter_meta(
    trainer: Any, init_meta: dict[str, Any] | None, *, preserve_ref: bool
) -> None:
    if init_meta is None:
        return
    if preserve_ref and getattr(trainer, "ref_model", None) is None:
        trainer.ref_model = InitAdapterRefModelProxy(
            trainer.model, ref_adapter_name="reference", active_adapter_name="default"
        )
        init_meta["reference_mode"] = "preserve_kl_proxy_ref_adapter"
    else:
        init_meta["reference_mode"] = "reference_free"
    trainer.actuator_init_adapter = init_meta


def _build_kto_trainer(
    recipe: ApplianceRecipe,
    model: Any,
    tokenizer: Any,
    dataset: Any,
    *,
    eval_dataset: Any,
    common: dict[str, Any],
    peft_config: Any,
    is_vlm: bool,
    has_init_adapter: bool,
) -> Any:
    from trl import KTOConfig, KTOTrainer

    from actuator.adapters.loading import loaders
    from actuator.adapters.trl.appliance import (
        _classes,
        _dequantized,
        _model_options,
        _normalize_vlm_image_columns,
        template_source,
    )

    if is_vlm:
        dataset = _normalize_vlm_image_columns(dataset, kind="kto")
        if eval_dataset is not None:
            eval_dataset = _normalize_vlm_image_columns(eval_dataset, kind="kto")
    if {"chosen", "rejected"} <= set(dataset.column_names):
        from trl.data_utils import unpair_preference_dataset

        dataset = unpair_preference_dataset(dataset).shuffle(seed=recipe.run.seed)
    reference = None
    init_meta = None
    if has_init_adapter:
        model, init_meta = load_init_adapter(
            model, recipe, tokenizer=tokenizer, attach_reference=False
        )
        init_meta["reference_mode"] = "trl_auto_ref_adapter"
    elif recipe.lora is None:
        source, revision = hub_source(recipe.model)
        ref_loader = _classes(recipe, images=True)[0] if is_vlm else loaders("kto", None)[0]
        reference = ref_loader.from_pretrained(
            source, revision=revision, **_model_options(recipe), **_dequantized(recipe)
        )
        template = template_source(recipe)
        if template is not None:
            from trl import clone_chat_template

            reference, _, _ = clone_chat_template(reference, tokenizer, template)
    trainer = KTOTrainer(
        model=model,
        ref_model=reference,
        args=KTOConfig(max_length=recipe.trainer_settings.max_length, **common),
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    if init_meta is not None:
        peft_cfgs = getattr(trainer.model, "peft_config", None)
        if isinstance(peft_cfgs, Mapping) and "ref" in peft_cfgs:
            _freeze_named_adapter_parameters(trainer.model, "ref")
            init_meta["reference_adapter_attached"] = True
            init_meta["ref_adapter_name"] = "ref"
        trainer.actuator_init_adapter = init_meta
    return trainer


def _build_orpo_trainer(
    recipe: ApplianceRecipe,
    model: Any,
    tokenizer: Any,
    dataset: Any,
    *,
    eval_dataset: Any,
    common: dict[str, Any],
    peft_config: Any,
    has_init_adapter: bool,
) -> Any:
    from trl.experimental.orpo import ORPOConfig, ORPOTrainer

    from actuator.recipes.optimizers import is_actgra_optimizer

    settings = recipe.trainer_settings
    init_meta = None
    preserve_ref = has_init_adapter and _needs_preserve_kl_reference(recipe)
    if has_init_adapter:
        model, init_meta = load_init_adapter(
            model,
            recipe,
            tokenizer=tokenizer,
            attach_reference=preserve_ref,
            ref_adapter_name="reference",
        )
    orpo_cls: type = ORPOTrainer
    actgra_cfg = None
    orpo_extra = {}
    if is_actgra_optimizer(settings.optim):
        from actuator.adapters.trl.appliance import _actgra_config_for
        from actuator.adapters.trl.fastpath.actgra import make_actgra_trainer_class

        orpo_cls = make_actgra_trainer_class(orpo_cls)
        actgra_cfg = _actgra_config_for(recipe)
        orpo_extra["actgra_config"] = actgra_cfg
    trainer = orpo_cls(
        model=model,
        args=ORPOConfig(max_length=settings.max_length, **common),
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        **orpo_extra,
    )
    if actgra_cfg is not None:
        trainer._actuator_actgra_config = actgra_cfg
        trainer.actuator_custom_optim = "actgra"
    _attach_init_adapter_meta(trainer, init_meta, preserve_ref=preserve_ref)
    return trainer


def _build_simpo_trainer(
    recipe: ApplianceRecipe,
    model: Any,
    tokenizer: Any,
    dataset: Any,
    *,
    eval_dataset: Any,
    common: dict[str, Any],
    peft_config: Any,
    has_init_adapter: bool,
) -> Any:
    from actuator.recipes.schema import (
        DEFAULT_SIMPO_BETA,
        DEFAULT_SIMPO_CPO_ALPHA,
        DEFAULT_SIMPO_GAMMA,
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*trl\.experimental.*")
        try:
            from trl.experimental.cpo import CPOConfig, CPOTrainer
        except ImportError:
            import trl

            CPOConfig = getattr(trl, "CPOConfig")
            CPOTrainer = getattr(trl, "CPOTrainer")

    settings = recipe.trainer_settings
    init_meta = None
    preserve_ref = has_init_adapter and _needs_preserve_kl_reference(recipe)
    if has_init_adapter:
        model, init_meta = load_init_adapter(
            model,
            recipe,
            tokenizer=tokenizer,
            attach_reference=preserve_ref,
            ref_adapter_name="reference",
        )
    simpo_args = {
        **common,
        "beta": float(settings.beta) if settings.beta is not None else DEFAULT_SIMPO_BETA,
        "loss_type": "simpo",
        "simpo_gamma": float(settings.simpo_gamma)
        if settings.simpo_gamma is not None
        else DEFAULT_SIMPO_GAMMA,
        "cpo_alpha": float(settings.cpo_alpha)
        if settings.cpo_alpha is not None
        else DEFAULT_SIMPO_CPO_ALPHA,
    }
    trainer = CPOTrainer(
        model=model,
        args=CPOConfig(max_length=settings.max_length, **simpo_args),
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    _attach_init_adapter_meta(trainer, init_meta, preserve_ref=preserve_ref)
    return trainer


def _build_self_distill_or_sdpo_trainer(
    recipe: ApplianceRecipe,
    model: Any,
    tokenizer: Any,
    dataset: Any,
    *,
    eval_dataset: Any,
    common: dict[str, Any],
    peft_config: Any,
    has_init_adapter: bool,
    kind: str,
) -> Any:
    init_meta = None
    eff_recipe = recipe
    eff_common = common
    if has_init_adapter:
        model, init_meta = load_init_adapter(
            model, recipe, tokenizer=tokenizer, attach_reference=False
        )
        eff_recipe, eff_common, declared_tmk, ref_mode = _prepare_self_distill_init_adapter(
            recipe, common
        )
        init_meta["teacher_model_kind"] = declared_tmk
        init_meta["reference_mode"] = ref_mode
    if kind == "self_distill":
        from actuator.adapters.trl.self_distill import build_trainer

        trainer = build_trainer(
            eff_recipe,
            model,
            tokenizer,
            dataset,
            eval_dataset=eval_dataset,
            common=eff_common,
            peft_config=peft_config,
            ssd_jsd_threshold=getattr(eff_recipe.transform, "ssd_jsd_threshold", None),
        )
    else:
        from actuator.adapters.trl.distill import build_sdpo_trainer

        trainer = build_sdpo_trainer(
            eff_recipe,
            model,
            tokenizer,
            dataset,
            eval_dataset=eval_dataset,
            common=eff_common,
            peft_config=peft_config,
        )
    if init_meta is not None:
        if init_meta.get("teacher_model_kind") in ("init_adapter", "ema"):
            _seed_init_adapter_ema_teacher(trainer, eff_recipe)
        trainer.actuator_init_adapter = init_meta
    return trainer
