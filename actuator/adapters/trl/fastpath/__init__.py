"""Actuator's fast path (``training.engine: actuator``) installed on a TRL trainer."""

from __future__ import annotations

import importlib
import importlib.util
import math
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from actuator.adapters.trl.fastpath._patch import base_of, inactive, model_and_base

__all__ = [
    "attention_implementation",
    "attention_model_problem",
    "install",
    "lean_step_arguments",
    "packs_experts",
]
_ORDER = (
    "fused_lora",
    "fused_nf4",
    "fast_attention",
    "fast_qsa",
    "fused_norm",
    "checkpoint",
    "compile_layers",
    "lean_step",
    "fused_loss",
)
_COUNTED = {
    "fast_attention": ("attention", "actuator_attention_counts"),
    "fused_lora": ("lora", "actuator_lora_counts"),
    "fused_nf4": ("nf4", "actuator_nf4_counts"),
}
FSDP2_ACTIVE_PARTS = frozenset(
    {"fused_lora", "fused_loss", "fused_norm", "fast_attention", "fast_qsa", "lean_step"}
)
_HUB_FLASH_ATTN_PREFIXES = (
    "kernels-community/flash-attn",
    "kernels-community/aiter-flash-attn",
)
_LAYERS = ("checkpoint", "compile_layers")


def _hub_kernels_active(model: Any) -> bool:
    if model is None:
        return False
    return any(getattr(each, "use_kernels", False) for each in model_and_base(model))


def _stood_aside(recipe: Any, model: Any) -> Iterator[tuple[tuple[str, ...], str]]:
    """The parts each setting of ``recipe`` takes out of the run, with the reason."""
    from actuator.adapters.trl._appliance_load import _is_packed_gguf_recipe
    from actuator.adapters.trl.fastpath.layer_stream import is_layer_streamed
    from actuator.adapters.trl.vllm_placement import is_sequential_vllm
    from actuator.recipes.optimizers import get_custom_optimizer
    from actuator.recipes.schema import offload_layers_active

    s = recipe.trainer_settings
    base = None if model is None else base_of(model)
    control = recipe.control_config()
    preserve = control.preserve if control.enabled else None
    if preserve is not None and preserve.project_conflicts:
        why = "disabled while A-GEM gradient conflict projection"
        yield ("fused_loss",), f"{why} computes separable task/retain losses"
        yield (*_LAYERS, "fused_lora"), f"{why} runs two backward passes"
    elif (
        preserve is not None
        and (preserve.kl_coef > 0.0 or control.adaptive_kl is not None)
        and not preserve.fused
    ):
        why = "disabled while preservation KL anchor computes eager logits"
        yield ("fused_loss",), f"{why} (control.preserve.fused: false)"
    if (base is not None and is_layer_streamed(model)) or offload_layers_active(s.offload_layers):
        yield _LAYERS, "disabled while training.offload_layers streams layers across memory tiers"
    if s.route_flagged:
        why = "disabled while GRAFT gradient routing wraps MLPs with split-moment backward"
        yield (*_LAYERS, "fused_lora", "fused_loss"), why
    optimizer = get_custom_optimizer(s.optim)
    if optimizer is not None and optimizer.uses_linear_hooks:
        yield (*_LAYERS, "fused_lora", "fused_nf4"), f"disabled for optimizer ({optimizer.name})"
    compiled = ("compile_layers",)
    if is_sequential_vllm(s.vllm_mode, use_vllm=s.use_vllm):
        yield compiled, "disabled while vllm_mode: sequential offloads weights between CPU and GPU"
    if s.moe_chunk_size:
        yield compiled, "disabled while training.moe_chunk_size chunked MoE MLP is active"
    if s.cpu_offload_activations:
        yield compiled, "disabled while cpu_offload_activations is active (hooks untraceable)"
    if s.qat_scheme and s.qat_warmup_steps > 0:
        yield compiled, "disabled while training.qat_warmup_steps swaps linear modules mid-training"
    if s.fp8_training:
        why = f"disabled while training.fp8_training ({s.fp8_training})"
        yield compiled, f"{why} requires 16-aligned token dimensions"
        yield ("fused_lora",), f"{why} runs FP8 linear forwards"
    if s.qat_scheme:
        yield ("fused_lora",), f"disabled while qat_scheme ({s.qat_scheme}) fake-quantizes linears"
    if s.gguf_packed is not False and (
        getattr(base, "_actuator_gguf_manifest", None) is not None or _is_packed_gguf_recipe(recipe)
    ):
        why = "disabled on packed GGUF base linears (native GGUF Triton kernels own them)"
        yield ("fused_lora", "fused_nf4"), why
    attending = ("fast_attention", "compile_layers")
    loaded = str(getattr(getattr(base, "config", None), "_attn_implementation", None) or "")
    if loaded == "tree_fa3":
        yield attending, f"disabled while TRL's prefix-trie tree attention ({loaded!r}) is active"
    if loaded.startswith(_HUB_FLASH_ATTN_PREFIXES):
        yield attending, f"disabled while Hub FlashAttention ({loaded!r}) is active"
    elif recipe.transform.kind == "mopd":
        yield compiled, "disabled while async multi-teacher distillation (mopd) is active"
        if loaded and loaded != "actuator":
            yield ("fast_attention",), f"disabled while mopd uses {loaded!r} attention"


def _why_not(recipe: Any, part: str, *, model: Any = None) -> str | None:
    """Why ``part`` is not installed for ``recipe`` in this process, or ``None``."""
    from actuator.adapters.trl.appliance import launch_engine

    if not recipe.engine_args.get(part, True):
        return f"switched off (engine_args.{part}: false)"
    for parts, why in _stood_aside(recipe, model):
        if part in parts:
            return why
    sharded = launch_engine()
    if sharded == "FSDP2" and part not in FSDP2_ACTIVE_PARTS:
        return f"not installed under FSDP2: {part} wraps whole decoder layers or packed buffers"
    if sharded not in (None, "FSDP2"):
        return f"not installed: this launch shards the model across GPUs ({sharded})"
    if part == "fast_attention":
        import torch

        if not torch.cuda.is_available():
            return "torch sees no CUDA device here"
        problem = attention_model_problem(
            recipe.model, include_sink=True, gguf_file=recipe.gguf_file, **_remote_code(recipe)
        )
        if problem is not None:
            return f"Actuator's attention is not this model's attention: {problem}; keeping transformers'"
    if part == "fused_norm":
        from actuator.adapters.trl.fastpath import norm

        asked = recipe.model_args.get("use_kernels")
        asked = recipe.model_args.get("kernel_config") is not None if asked is None else asked
        if _hub_kernels_active(model) if model is not None else asked:
            return "Hub kernels are active on the loaded model; their norm kernel is used"
        return norm.unavailable()
    return None


def _remote_code(recipe: Any) -> dict[str, Any]:
    return {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}


def attention_model_problem(
    model: str,
    *,
    include_sink: bool = False,
    read_hub: bool = True,
    gguf_file: str | None = None,
    **shared: Any,
) -> str | None:
    """Why ``model``'s attention does not take Actuator's attention function, or ``None``."""
    from actuator.adapters.trl._appliance_load import read_config
    from actuator.adapters.trl.fastpath import attention
    from actuator.adapters.trl.fastpath.families import family
    from actuator.errors import ActuatorRefusal, _diagnosis
    from actuator.recipes.schema import hub_source, is_gguf_source

    packed = is_gguf_source(model, gguf_file)
    here = Path(hub_source(model)[0]).expanduser()
    trusts = bool(shared.get("trust_remote_code", False))
    try:
        if packed:
            from actuator.adapters.trl.fastpath.gguf_archs import load_gguf_model_config
            from actuator.adapters.trl.models.deepseek_v41 import register_deepseek_v41

            register_deepseek_v41()
            config = load_gguf_model_config(
                str(here) if here.exists() else model,
                gguf_file=gguf_file,
                trust_remote_code=trusts,
                local_files_only=True,
            )
        else:
            config = read_config(model, read_hub=read_hub, trust_remote_code=trusts)
    except (OSError, ValueError, ImportError) as exc:
        if isinstance(exc, OSError) and (
            not read_hub or (packed and gguf_file and not here.exists())
        ):
            return None
        found = _diagnosis(exc, f"the model {model}")
        if found is not None:
            raise ActuatorRefusal(
                found[1], code=found[0], facts=found[2], remedies=found[3]
            ) from exc
        return f"the model's config cannot be read here ({' '.join(str(exc).split())})"
    return (
        None
        if include_sink and family(config) in attention.SINK_MODEL_TYPES
        else attention.config_problem(config)
    )


def attention_implementation(recipe: Any) -> str | None:
    """Return ``attn_implementation`` for the actuator engine, or ``None`` for transformers default."""
    from actuator.adapters.trl.fastpath import attention

    if _why_not(recipe, "fast_attention") is not None:
        return None
    problem = attention_model_problem(
        recipe.model, gguf_file=recipe.gguf_file, **_remote_code(recipe)
    )
    return attention.register() if problem is None else None


def packs_experts(recipe: Any) -> bool:
    """Whether this run's model may load with its MXFP4 expert stacks kept packed."""
    if _why_not(recipe, "fused_nf4") is not None or importlib.util.find_spec("triton") is None:
        return False
    import torch

    return torch.cuda.is_available()


def lean_step_arguments(recipe: Any) -> dict[str, Any]:
    """Return ``{"logging_nan_inf_filter": False}`` on SFT/DPO when ``lean_step`` is enabled."""
    if recipe.transform.kind not in ("sft", "dpo") or _why_not(recipe, "lean_step") is not None:
        return {}
    return {"logging_nan_inf_filter": False}


def _liger_rotary(trainer: Any) -> bool:
    cfgs = [getattr(trainer, "actuator_liger_kernel_config", None)]
    if trainer.args.use_liger_kernel:
        cfgs.append(trainer.args.liger_kernel_config or {})
    return any(c.get("rope", True) for c in cfgs if c is not None)


def _preference(trainer: Any) -> bool:
    from trl import DPOTrainer, SFTTrainer

    return isinstance(trainer, (SFTTrainer, DPOTrainer))


def _why_replay_all(trainer: Any, settings: Any) -> str | None:
    """Why no layer may keep its activations, whatever the free memory says."""
    from actuator.adapters.trl.vllm_placement import is_colocated_vllm
    from actuator.adapters.trl.vllm_shared import get_shared_vllm_handle
    from actuator.recipes.schema import vllm_weight_sharing_active

    world = max(int(os.environ.get("WORLD_SIZE") or 1), trainer.accelerator.num_processes)
    if world > 1:
        return f"distributed training (world_size={world})"
    if (
        is_colocated_vllm(settings.use_vllm, settings.vllm_mode)
        or vllm_weight_sharing_active(settings.vllm_weight_sharing)
        or get_shared_vllm_handle(trainer.model) is not None
    ):
        return "vllm_mode=colocate shares GPU VRAM with vLLM KV cache"
    return None


def _install_checkpoint(trainer: Any, recipe: Any) -> dict[str, Any]:
    """Install host-offloaded activation checkpointing and adaptive ``checkpoint_skip`` planner."""
    from actuator.adapters.trl.appliance import launch_engine
    from actuator.adapters.trl.fastpath import checkpoint
    from actuator.modeling.probes import _find_layer_lists

    model = trainer.model
    settings = recipe.trainer_settings
    sharded = launch_engine()
    if sharded is not None:
        return inactive(f"not installed under {sharded}")
    for parts, why in _stood_aside(recipe, model):
        if "checkpoint" in parts:
            return inactive(why)
    if not trainer.args.gradient_checkpointing:
        return inactive("gradient checkpointing is off")
    layers = list(dict.fromkeys(layer for stack in _find_layer_lists(model) for layer in stack))
    asked = trainer.args.gradient_checkpointing_kwargs or {}
    if settings.cpu_offload_activations:
        checkpoint.unregister(layers)
        return inactive("disabled while training.cpu_offload_activations owns activation offload")
    if checkpoint.TORCH_ONLY & set(asked) or asked.get("use_reentrant") is False:
        checkpoint.unregister(layers)
        return inactive("non-reentrant gradient_checkpointing_kwargs are active")
    if not layers:
        return inactive("no decoder layer stack was found for offloaded checkpointing")
    if next(layers[0].parameters()).device.type != "cuda":
        return inactive("the model is not on a CUDA device")
    if checkpoint.uses_kv_sharing(model):
        return inactive(
            "cross-layer KV sharing",
            checkpoint_skip=checkpoint.skip_report(len(layers), "cross-layer KV sharing"),
        )
    trainer.actuator_checkpoint_counts = checkpoint.counts()
    skip = (
        0
        if settings.qat_scheme and settings.qat_warmup_steps
        else recipe.engine_args.get("checkpoint_skip_layers", "auto")
    )
    live = checkpoint.install(
        model, layers, skip=skip, why_no_skip=_why_replay_all(trainer, settings)
    )
    return {"active": True, "modules": len(layers), "why_not": None, "checkpoint_skip": live}


def _install_compile(trainer: Any, recipe: Any, reports: dict[str, Any]) -> dict[str, Any]:
    from actuator.adapters.trl.fastpath import compile as compiling

    if reports["fast_qsa"]["active"]:
        return inactive("disabled while fast_qsa Triton sparse attention is active")
    attending = reports["fast_attention"]
    context = ("fused_lora", "fused_nf4", "fast_attention", "fused_norm")
    args = trainer.args
    planned: int | None = None
    if args.max_steps > 0:
        planned = args.max_steps * args.gradient_accumulation_steps
    else:
        try:
            batch = args.per_device_train_batch_size * trainer.accelerator.num_processes
            planned = (
                math.ceil(math.ceil(len(trainer.train_dataset) / batch) * args.num_train_epochs)
                or None
            )
        except TypeError:
            planned = None
    return compiling.install(
        trainer.model,
        packed_rows=bool(getattr(trainer.data_collator, "padding_free", False)),
        packed_lengths=attending["active"] and attending.get("varlen_why_not") is None,
        liger_rotary=_liger_rotary(trainer) and not _preference(trainer),
        checkpoint_skip=reports["checkpoint"].get("checkpoint_skip"),
        compile_context={part: bool(reports[part]["active"]) for part in context},
        planned_microbatches=planned,
        force_compile=recipe.engine_args.get("compile_layers") is True,
    )


def _install_part(
    part: str, trainer: Any, recipe: Any, reports: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    if part == "compile_layers":
        return _install_compile(trainer, recipe, reports)
    if part == "fused_nf4":
        from actuator.adapters.trl.fastpath import experts, nf4

        linears = nf4.install(trainer.model)
        packed = experts.install_mxfp4(trainer.model)
        if not (packed["active"] or packed["dense"]):
            return linears
        modules = linears["modules"] + packed["modules"] + packed["dense"]
        return {
            **linears,
            "active": True,
            "modules": modules,
            "why_not": None,
            "packed_experts": packed,
        }
    if part == "fast_qsa":
        from actuator.adapters.trl.fastpath.qwen4_qsa import patch_qwen4_qsa_fastpath

        chunk = recipe.engine_args.get("qsa_attn_q_chunk", "auto") or None
        return patch_qwen4_qsa_fastpath(trainer.model, attn_q_chunk=chunk)
    from actuator.adapters.trl.fastpath import _loss_install, attention, lora, norm, step

    if part == "fast_attention":
        return attention.install(trainer.model, trainer.args)
    if part in ("lean_step", "fused_loss"):
        return (step if part == "lean_step" else _loss_install).install(trainer)
    return (lora if part == "fused_lora" else norm).install(trainer.model)


def install(trainer: Any, recipe: Any) -> dict[str, dict[str, Any]]:
    """Install the fast path on ``trainer`` and stamp reports on ``trainer.actuator_fast_path``."""
    from actuator.recipes.schema import FAST_PATH_PARTS

    reports: dict[str, dict[str, Any]] = {}
    for part in _ORDER:
        if part == "checkpoint":
            reports[part] = _install_checkpoint(trainer, recipe)
            continue
        why = _why_not(recipe, part, model=trainer.model)
        if why is not None:
            reports[part] = inactive(why)
            continue
        if part in _COUNTED:
            module, attribute = _COUNTED[part]
            counted = importlib.import_module(f"{__name__}.{module}")
            setattr(trainer, attribute, dict(counted.counts()))
        reports[part] = _install_part(part, trainer, recipe, reports)
    _switch_liger_off(trainer, reports)
    trainer.actuator_fast_path = {part: reports[part] for part in (*FAST_PATH_PARTS, "checkpoint")}
    return trainer.actuator_fast_path


def _switch_liger_off(trainer: Any, reports: dict[str, dict[str, Any]]) -> None:
    """Take out of Liger's patches what a part of the fast path now does."""
    from actuator.adapters.trl.fastpath import compile as compiling
    from actuator.adapters.trl.fastpath import lora

    off: dict[str, bool] = {}
    if reports["fused_lora"].get("mlp", 0) > 0:
        off.update(lora.liger_switches(trainer.model))
    if reports["fused_norm"]["active"]:
        off["rms_norm"] = False
    if reports["compile_layers"]["active"] and _preference(trainer) and _liger_rotary(trainer):
        off["rope"] = False
    if off and trainer.args.use_liger_kernel:
        trainer.args.liger_kernel_config = {**(trainer.args.liger_kernel_config or {}), **off}
    kernels = getattr(trainer, "actuator_liger_kernel_config", None)
    if kernels is not None:
        from transformers.integrations.liger import apply_liger_kernel

        trainer.actuator_liger_kernel_config = {**kernels, **off}
        apply_liger_kernel(trainer.model, dict(trainer.actuator_liger_kernel_config))
    if reports["compile_layers"]["active"]:
        compiling.restore_rotary(trainer.model)
