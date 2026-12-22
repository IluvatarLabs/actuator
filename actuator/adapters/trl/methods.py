"""TRL method trainers (KTO, ORPO, SimPO, GRPO, reward, distillation), LoRA, and export helpers."""

from __future__ import annotations

from typing import Any

from actuator.adapters.trl._methods_fetch import (
    HF_WEIGHTS,
    LOADER_FILES,
    abort_fetch,
    drop_page_cache,
    merge_lora,
    merge_onto_base,
    merged_export,
    model_class,
    name_as_recipe,
    pinned_snapshot,
    snapshot_bytes,
    source_binding,
    trained_config,
)
from actuator.adapters.trl._methods_fetch import (
    _name_by_snapshot as _name_by_snapshot,
)
from actuator.adapters.trl._methods_gguf import install_packed_gguf_loss
from actuator.adapters.trl._methods_graft_sft import (
    apply_antidoom_to_dataset,
    build_graft_sft_trainer,
)
from actuator.adapters.trl._methods_lora import (
    _OWN_SETUP as _OWN_SETUP,
)
from actuator.adapters.trl._methods_lora import (
    InitAdapterRefModelProxy,
    embedding_layers_problem,
    load_init_adapter,
    lora_args_problem,
    lora_kwargs,
    names_embeddings,
    peft_config_for,
    refuse_new_tokens,
    template_tokens_problem,
)
from actuator.adapters.trl._methods_lora import (
    _freeze_named_adapter_parameters as _freeze_named_adapter_parameters,
)
from actuator.adapters.trl._methods_rewards import (
    _apply_reward_combinator as _apply_reward_combinator,
)
from actuator.adapters.trl._methods_rewards import (
    _vllm_arguments as _vllm_arguments,
)
from actuator.adapters.trl._methods_rewards import (
    apply_graceful_abstention_to_rewards,
    best_metric,
    group_size_problem,
    model_reward,
    trl_reward,
    vllm_unavailable,
    vllm_weights_unavailable,
)
from actuator.adapters.trl._methods_trainers import (
    _build_grpo_trainer,
    _build_kto_trainer,
    _build_orpo_trainer,
    _build_self_distill_or_sdpo_trainer,
    _build_simpo_trainer,
    dpo_loss_type_kwargs,
    uses_harness_sleep_wake,
)
from actuator.adapters.trl._methods_trainers import (
    _env_dataset as _env_dataset,
)
from actuator.adapters.trl._methods_trainers import (
    _needs_preserve_kl_reference as _needs_preserve_kl_reference,
)
from actuator.errors import ActuatorDefect
from actuator.recipes.memory import validate_init_adapter_envelope
from actuator.recipes.schema import ApplianceRecipe

__all__ = [
    "HF_WEIGHTS",
    "InitAdapterRefModelProxy",
    "LOADER_FILES",
    "abort_fetch",
    "apply_antidoom_to_dataset",
    "apply_graceful_abstention_to_rewards",
    "best_metric",
    "build_graft_sft_trainer",
    "build_method_trainer",
    "dpo_loss_type_kwargs",
    "drop_page_cache",
    "embedding_layers_problem",
    "group_size_problem",
    "install_packed_gguf_loss",
    "load_init_adapter",
    "lora_args_problem",
    "lora_kwargs",
    "merge_lora",
    "merge_onto_base",
    "merged_export",
    "model_class",
    "model_reward",
    "name_as_recipe",
    "names_embeddings",
    "peft_config_for",
    "pinned_snapshot",
    "refuse_new_tokens",
    "source_binding",
    "snapshot_bytes",
    "template_tokens_problem",
    "trained_config",
    "trl_reward",
    "uses_harness_sleep_wake",
    "validate_init_adapter_envelope",
    "vllm_unavailable",
    "vllm_weights_unavailable",
]


def build_method_trainer(
    recipe: ApplianceRecipe,
    model: Any,
    tokenizer: Any,
    dataset: Any,
    output_dir: str,
    budget: int,
    *,
    eval_dataset: Any = None,
    images: bool = False,
) -> Any:
    """Build TRL's trainer for ``kto | orpo | simpo | grpo | reward | distill | self_distill | sdpo | mopd``."""
    from actuator.adapters.trl.appliance import has_image_columns, trainer_arguments

    settings = recipe.trainer_settings
    common = {
        **trainer_arguments(recipe, output_dir, budget),
        **({"beta": settings.beta} if settings.beta is not None else {}),
    }
    kind = recipe.transform.kind
    has_init_adapter = getattr(recipe.transform, "init_adapter_path", None) is not None
    is_harness_grpo = False
    if kind == "grpo":
        from actuator.adapters.trl.environments import trains_on_harness

        is_harness_grpo = trains_on_harness(recipe)
    peft_config = (
        None if (has_init_adapter and not is_harness_grpo) else peft_config_for(recipe, model)
    )
    is_vlm = bool(images or has_image_columns(dataset) or hasattr(tokenizer, "image_processor"))
    antidoom_meta: dict[str, Any] | None = None
    if dataset is not None and kind in ("kto", "orpo", "simpo"):
        dataset, antidoom_meta = apply_antidoom_to_dataset(recipe, dataset)

    if kind == "kto":
        trainer = _build_kto_trainer(
            recipe,
            model,
            tokenizer,
            dataset,
            eval_dataset=eval_dataset,
            common=common,
            peft_config=peft_config,
            is_vlm=is_vlm,
            has_init_adapter=has_init_adapter,
        )
    elif kind == "orpo":
        trainer = _build_orpo_trainer(
            recipe,
            model,
            tokenizer,
            dataset,
            eval_dataset=eval_dataset,
            common=common,
            peft_config=peft_config,
            has_init_adapter=has_init_adapter,
        )
    elif kind == "simpo":
        trainer = _build_simpo_trainer(
            recipe,
            model,
            tokenizer,
            dataset,
            eval_dataset=eval_dataset,
            common=common,
            peft_config=peft_config,
            has_init_adapter=has_init_adapter,
        )
    elif kind == "grpo":
        return _build_grpo_trainer(
            recipe,
            model,
            tokenizer,
            dataset,
            output_dir,
            eval_dataset=eval_dataset,
            common=common,
            peft_config=peft_config,
            is_vlm=is_vlm,
            has_init_adapter=has_init_adapter,
        )
    elif kind == "reward":
        from trl import RewardConfig, RewardTrainer

        return RewardTrainer(
            model=model,
            args=RewardConfig(max_length=settings.max_length, **common),
            train_dataset=dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            peft_config=peft_config,
        )
    elif kind == "distill":
        from actuator.adapters.trl.distill import build_on_policy_distill_trainer

        return build_on_policy_distill_trainer(
            recipe,
            model,
            tokenizer,
            dataset,
            eval_dataset=eval_dataset,
            common=common,
            peft_config=peft_config,
        )
    elif kind in ("self_distill", "sdpo"):
        return _build_self_distill_or_sdpo_trainer(
            recipe,
            model,
            tokenizer,
            dataset,
            eval_dataset=eval_dataset,
            common=common,
            peft_config=peft_config,
            has_init_adapter=has_init_adapter,
            kind=kind,
        )
    elif kind == "mopd":
        from actuator.adapters.trl.distill import build_mopd_trainer

        return build_mopd_trainer(
            recipe, model, tokenizer, dataset, common=common, peft_config=peft_config
        )
    else:
        raise ActuatorDefect(f"build_method_trainer was called for transform.kind {kind!r}")

    if antidoom_meta is not None:
        trainer.actuator_antidoom = antidoom_meta
    return trainer
