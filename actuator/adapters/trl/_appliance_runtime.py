"""Device/dtype/launch inspection, CUDA lever checks, config classes, and passthrough validation."""

from __future__ import annotations

import importlib
import json
import logging
import os
from collections.abc import Mapping
from datetime import timedelta
from typing import Any, Literal

from actuator.adapters.trl._appliance_data import coerce_dataclass_scalars
from actuator.errors import ActuatorRefusal, install_command
from actuator.recipes.schema import ApplianceRecipe

logger = logging.getLogger(__name__)

PADDING_FREE_ATTENTION = "kernels-community/flash-attn2@7179d444e21b2879ebb36d9b6b711dfc1f2d2a25"
"""Pinned Hub FlashAttention 2 kernel used for ``training.padding_free`` on the TRL engine."""

_CONFIGS = {
    "sft": ("trl", "SFTConfig"),
    "distill": ("trl", "SFTConfig"),
    "self_distill": ("trl.experimental.sdft", "SDFTConfig"),
    "sdpo": ("trl.experimental.sdpo", "SDPOConfig"),
    "mopd": ("trl.experimental.async_distillation", "AsyncDistillationConfig"),
    "dpo": ("trl", "DPOConfig"),
    "kto": ("trl", "KTOConfig"),
    "orpo": ("trl.experimental.orpo", "ORPOConfig"),
    "simpo": ("trl.experimental.cpo", "CPOConfig"),
    "grpo": ("trl", "GRPOConfig"),
    "reward": ("trl", "RewardConfig"),
    "circuit_breaker": ("actuator.adapters.trl.circuit_breaker", "CircuitBreakerConfig"),
}

_CPU_OFFLOAD_CHECKPOINT_KWARG_KEYS: tuple[str, ...] = (
    "gradient_checkpointing_kwargs",
    "activation_checkpointing_kwargs",
)


def appliance_device(recipe: ApplianceRecipe) -> str:
    """Resolve the run's training device (explicit lane, MPS for MLX, else CUDA or CPU)."""
    import torch

    settings = recipe.trainer_settings
    if settings.device is not None:
        return settings.device
    if settings.engine == "mlx":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def appliance_dtype(recipe: ApplianceRecipe) -> str | None:
    """Resolve ``schema.run_dtype`` on :func:`appliance_device`."""
    from actuator.recipes.hardware import processor_bfloat16
    from actuator.recipes.schema import run_dtype

    return run_dtype(
        recipe.trainer_settings.dtype,
        appliance_device(recipe),
        fast_bfloat16=processor_bfloat16(),
    )


def launched_processes(recipe: ApplianceRecipe) -> tuple[int, int]:
    """Initialize accelerate ``PartialState`` with ``ddp_timeout`` and return ``(world, rank)``."""
    from accelerate import PartialState
    from transformers import TrainingArguments

    from actuator.recipes.pipeline import FlowError

    try:
        coerced_args = (
            coerce_dataclass_scalars(recipe.trainer_args, TrainingArguments)
            if recipe.trainer_args
            else {}
        )
        state = PartialState(
            cpu=appliance_device(recipe) == "cpu",
            timeout=timedelta(
                seconds=coerced_args.get("ddp_timeout", TrainingArguments.ddp_timeout)
            ),
        )
    except (ValueError, RuntimeError) as exc:
        reason = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        raise FlowError(
            f"accelerate could not read this launch: {reason}. Run it again as `actuator run "
            f"RECIPE --gpus N`, which starts the processes itself, or on one GPU (leave out "
            f"`--gpus`). Nothing was trained."
        ) from exc
    return int(state.num_processes), int(state.process_index)


def launch_engine() -> str | None:
    """Return ``"FSDP1"``, ``"FSDP2"``, ``"DEEPSPEED"``, or ``None`` from accelerate env flags."""
    from accelerate.utils import parse_flag_from_env

    if parse_flag_from_env("ACCELERATE_USE_FSDP"):
        return f"FSDP{int(os.environ.get('FSDP_VERSION', '1'))}"
    if parse_flag_from_env("ACCELERATE_USE_DEEPSPEED"):
        return "DEEPSPEED"
    return None


def fsdp_offloaded() -> bool:
    """Whether FSDP2 parameter CPU offloading (``--fsdp-offload``) is enabled."""
    from accelerate.utils import parse_flag_from_env

    return launch_engine() == "FSDP2" and parse_flag_from_env("FSDP_OFFLOAD_PARAMS")


def rank0_loading() -> bool:
    """Return transformers' FSDP rank-0 loading state."""
    from transformers.integrations import is_fsdp_enabled

    return is_fsdp_enabled()


def launch_read_back(trainer: Any) -> dict[str, Any]:
    """Extract distributed world size, type, FSDP version, GRPO health, and guard stats."""
    accelerator = trainer.accelerator
    out: dict[str, Any] = {
        "world_size": int(accelerator.num_processes),
        "distributed_type": str(accelerator.distributed_type.value),
    }
    plugin = getattr(accelerator.state, "fsdp_plugin", None)
    if plugin is not None:
        out["fsdp_version"] = int(plugin.fsdp_version)
    health_monitor = getattr(trainer, "health_monitor", None)
    if health_monitor is not None and callable(getattr(health_monitor, "summary", None)):
        out["grpo_health"] = health_monitor.summary()
    guard_stats_fn = getattr(trainer, "guard_proxy_stats", None)
    if callable(guard_stats_fn):
        stats = guard_stats_fn()
        if stats is not None:
            out["guard_proxy"] = stats
    return out


def liger_unavailable(
    model: str, *, read_hub: bool = True, gguf_file: str | None = None, **shared: Any
) -> str | None:
    """Return the reason Liger cannot run for ``model`` here, or ``None``."""
    import torch
    from transformers import AutoConfig
    from trl.import_utils import is_liger_kernel_available

    from actuator.adapters.trl._appliance_load import _register_custom_models
    from actuator.recipes.schema import hub_source, is_gguf_source

    if not torch.cuda.is_available():
        return "torch sees no CUDA device here"
    if is_gguf_source(model, gguf_file):
        return (
            "Liger kernels do not operate on packed GGUF weights "
            "(native Triton GGUF kernels run instead)"
        )
    if not is_liger_kernel_available():
        return f"liger-kernel >= 0.8.2 cannot be imported here: {install_command('cuda')}"
    from liger_kernel.transformers.monkey_patch import MODEL_TYPE_TO_APPLY_LIGER_FN

    _register_custom_models()
    source, revision = hub_source(model)
    local_only = {"local_files_only": True} if not read_hub else {}
    try:
        model_type = AutoConfig.from_pretrained(
            source, revision=revision, **local_only, **shared
        ).model_type
    except OSError as exc:
        if not read_hub:
            return None
        return f"the model's config cannot be read here ({exc})"
    if model_type not in MODEL_TYPE_TO_APPLY_LIGER_FN:
        return (
            f"Liger has no kernels for model type {model_type!r} (liger-kernel's "
            f"MODEL_TYPE_TO_APPLY_LIGER_FN), so it would apply nothing while the receipt read "
            f"the toggle as on"
        )
    return None


def padding_free_unavailable(
    *,
    model: str,
    engine: str | None = None,
    read_hub: bool = True,
    gguf_file: str | None = None,
    **shared: Any,
) -> str | None:
    """Return the reason ``training.padding_free`` cannot run here, or ``None``."""
    if engine == "actuator":
        from actuator.adapters.trl.fastpath import attention, attention_model_problem

        why_not = attention.unavailable()
        if why_not is not None:
            return (
                f"padding-free batching on the actuator engine is offered only where Actuator's "
                f"attention function can run, and it cannot run here: {why_not.rstrip('.')}."
            )
        problem = (
            attention_model_problem(model, gguf_file=gguf_file, **shared)
            if read_hub
            else attention_model_problem(model, read_hub=False, gguf_file=gguf_file, **shared)
        )
        if problem is not None:
            return (
                f"padding-free batching on the actuator engine is offered only for a model "
                f"Actuator's attention function is built for; {problem}."
            )
        return None
    import torch
    from huggingface_hub import constants
    from huggingface_hub.utils import httpx
    from transformers.integrations.hub_kernels import load_and_register_attn_kernel

    if not torch.cuda.is_available():
        return "torch sees no CUDA device here"
    if not read_hub:
        return None
    try:
        load_and_register_attn_kernel(PADDING_FREE_ATTENTION)
    except (ImportError, ValueError) as exc:
        if constants.HF_HUB_DISABLE_TELEMETRY and isinstance(
            exc.__context__, httpx.LocalProtocolError
        ):
            return (
                "padding-free batching needs the Hub's FlashAttention kernel, and with Hugging "
                "Face telemetry off (DO_NOT_TRACK=1, Actuator's default) kernels 0.16 cannot "
                "check that kernel's publisher (kernels issue #926, fixed in kernels 0.18, which "
                "transformers 5.15 does not accept yet). Set DO_NOT_TRACK=0 for the run to turn "
                "telemetry on and let it load; the unsloth engine's own padding-free batching is "
                "unaffected."
            )
        return f"FlashAttention ({PADDING_FREE_ATTENTION}) cannot be loaded here: {exc}"
    return None


def cuda_levers_unavailable(
    *,
    liger: bool,
    bitsandbytes: bool,
    model: str,
    padding_free: bool = False,
    engine: str | None = None,
    **shared: Any,
) -> str | None:
    """Return why requested CUDA levers cannot run on this machine, or ``None``."""
    import torch
    from transformers.utils import is_bitsandbytes_available

    if bitsandbytes:
        if not torch.cuda.is_available():
            return "torch sees no CUDA device here"
        if not is_bitsandbytes_available():
            return f"bitsandbytes cannot be imported here: {install_command('cuda')}"
    if padding_free:
        why_not = padding_free_unavailable(engine=engine, model=model, **shared)
        if why_not:
            return why_not
    return liger_unavailable(model, **shared) if liger else None


def resolve_vllm_weight_sharing(
    recipe: ApplianceRecipe,
    *,
    config: Any = None,
    read_hub: bool = True,
    gpus: int | None = None,
) -> Literal["shared", "sleep", "none"]:
    """Resolve ``training.vllm_weight_sharing`` without importing ``torch`` or initializing CUDA."""
    settings = recipe.trainer_settings
    raw = getattr(settings, "vllm_weight_sharing", None)
    if not settings.use_vllm or raw in (None, "none", "off", False):
        return "none"
    world_size = gpus if gpus is not None else max(1, int(os.environ.get("WORLD_SIZE", "1")))
    if raw == "shared":
        return "none" if world_size > 1 else "shared"
    if raw == "sleep":
        return "none" if world_size > 1 else "sleep"
    if raw != "auto":
        return "none"
    cfg = config
    if cfg is None:
        try:
            from actuator.recipes import memory

            cfg = memory.read_config(recipe.model, read_hub=read_hub, gguf_file=recipe.gguf_file)
        except Exception as exc:
            logger.debug("Config read fallback during vLLM weight-sharing resolution: %s", exc)
            cfg = None
    from actuator.recipes.optimizers import resolve_vllm_weight_sharing_auto

    return resolve_vllm_weight_sharing_auto(cfg, recipe, gpus=world_size)


def _actgra_config_for(recipe: ApplianceRecipe) -> Any:
    """Build a validated :class:`ActGRAConfig` carrying the recipe's seed and clip norm."""
    from actuator.adapters.trl.fastpath.actgra import ActGRAConfig

    trainer_args = recipe.trainer_args if isinstance(recipe.trainer_args, Mapping) else {}
    raw_clip = trainer_args.get("max_grad_norm")
    max_grad_norm: float | None = None
    if raw_clip is not None:
        try:
            clip_val = float(raw_clip)
            if clip_val > 0.0:
                max_grad_norm = clip_val
        except (TypeError, ValueError):
            max_grad_norm = None
    return ActGRAConfig.from_recipe(recipe, max_grad_norm=max_grad_norm, seed=recipe.run.seed)


def _config_class(recipe: ApplianceRecipe) -> Any:
    kind = recipe.transform.kind
    on_policy = kind == "distill" and recipe.trainer_settings.distill_on_policy
    module, name = ("trl", "DistillationConfig") if on_policy else _CONFIGS[kind]
    try:
        return getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError):
        if module.startswith("trl.experimental."):
            return getattr(importlib.import_module("trl"), name)
        raise


def _config_fields(recipe: ApplianceRecipe) -> set[str]:
    from dataclasses import fields

    return {f.name for f in fields(_config_class(recipe))}


def _owned_loading(recipe: ApplianceRecipe) -> dict[str, str]:
    """Return ``from_pretrained`` keys owned by Actuator for ``recipe``."""
    owned = {
        "revision": "model: (owner/repo@revision)",
        "dtype": "training.dtype",
        "torch_dtype": "training.dtype",
        "quantization_config": "quantization:",
        "device_map": "Actuator, which places the model on the device it trains on",
    }
    if recipe.trainer_settings.engine == "actuator":
        if recipe.engine_args.get("fast_attention", True):
            owned["attn_implementation"] = (
                "engine_args.fast_attention (Actuator's attention where it applies; set it to "
                "false to choose another)"
            )
    elif recipe.trainer_settings.padding_free:
        owned["attn_implementation"] = "training.padding_free (FlashAttention 2)"
    if recipe.transform.kind == "reward":
        owned["num_labels"] = "transform.kind: reward (one score per row)"
    if recipe.trainer_settings.engine == "unsloth":
        from actuator.adapters.trl.unsloth import _arguments

        loading, _adapting = _arguments(recipe)
        owned.update({key: "the unsloth engine's loader" for key in loading if key not in owned})
    return owned


def passthrough_problem(recipe: ApplianceRecipe) -> str | None:
    """Validate ``model_args`` and ``engine_args`` against owned keys."""
    from actuator.adapters.trl.unsloth import engine_args_problem

    owned = _owned_loading(recipe)
    problems = [
        f"model_args.{key}: set by {owned[key]}; set it there (each setting has one home in a "
        f"recipe)"
        for key in recipe.model_args
        if key in owned
    ]
    problem = engine_args_problem(recipe)
    if problem:
        problems.append(problem)
    return "; ".join(problems) or None


def _normalize_cpu_offload_gc_kwargs(
    raw_gc_kw: Any, *, key_name: str = "gradient_checkpointing_kwargs"
) -> dict[str, Any]:
    """Parse and validate checkpointing kwargs for ``training.cpu_offload_activations``."""
    if raw_gc_kw is None:
        parsed: dict[str, Any] = {}
    elif isinstance(raw_gc_kw, str):
        try:
            loaded = json.loads(raw_gc_kw)
        except ValueError as exc:
            msg = (
                f"training.cpu_offload_activations requires trainer_args.{key_name} "
                f"to be a valid JSON object or mapping, got invalid JSON string ({exc})."
            )
            raise ActuatorRefusal(
                msg,
                code="incompatible",
                facts={"cpu_offload_activations": True, "key": key_name, "plain": msg},
            ) from exc
        if not isinstance(loaded, Mapping):
            msg = (
                f"training.cpu_offload_activations requires trainer_args.{key_name} "
                f"to decode to a JSON object, got {type(loaded).__name__}."
            )
            raise ActuatorRefusal(
                msg,
                code="incompatible",
                facts={"cpu_offload_activations": True, "key": key_name, "plain": msg},
            )
        parsed = dict(loaded)
    elif isinstance(raw_gc_kw, Mapping):
        parsed = dict(raw_gc_kw)
    else:
        msg = (
            f"training.cpu_offload_activations requires trainer_args.{key_name} "
            f"to be a mapping or JSON object string, got {type(raw_gc_kw).__name__}."
        )
        raise ActuatorRefusal(
            msg,
            code="incompatible",
            facts={"cpu_offload_activations": True, "key": key_name, "plain": msg},
        )

    if "use_reentrant" not in parsed or parsed["use_reentrant"] is None:
        parsed["use_reentrant"] = False
    else:
        val = parsed["use_reentrant"]
        if not isinstance(val, bool) or val is True:
            msg = (
                "training.cpu_offload_activations requires non-reentrant gradient checkpointing "
                "(strict boolean use_reentrant=False) and refuses "
                f"{key_name}['use_reentrant']={val!r}. Remove use_reentrant "
                "(Actuator auto-forces use_reentrant=False) or disable "
                "training.cpu_offload_activations."
            )
            raise ActuatorRefusal(
                msg,
                code="incompatible",
                facts={
                    "cpu_offload_activations": True,
                    "key": key_name,
                    "use_reentrant": val,
                    "plain": msg,
                },
            )
    return parsed


def _normalize_cpu_offload_checkpoint_args(args_map: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize both ``gradient_checkpointing_kwargs`` and ``activation_checkpointing_kwargs``."""
    out = dict(args_map)
    out["gradient_checkpointing_kwargs"] = _normalize_cpu_offload_gc_kwargs(
        out.get("gradient_checkpointing_kwargs"), key_name="gradient_checkpointing_kwargs"
    )
    if "activation_checkpointing_kwargs" in out:
        out["activation_checkpointing_kwargs"] = _normalize_cpu_offload_gc_kwargs(
            out.get("activation_checkpointing_kwargs"),
            key_name="activation_checkpointing_kwargs",
        )
    return out
