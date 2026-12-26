"""What this process trains on: device, precision, launch, and the trainer's argument class."""

from __future__ import annotations

import dataclasses
import functools
import importlib
import importlib.util
import json
import logging
import os
from collections.abc import Callable, Mapping
from datetime import timedelta
from typing import Any

from actuator.adapters.trl._appliance_data import coerce_dataclass_scalars
from actuator.errors import ActuatorRefusal, install_command
from actuator.recipes import hardware
from actuator.recipes.compat import sharing_for
from actuator.recipes.pipeline import FlowError
from actuator.recipes.schema import ApplianceRecipe, run_dtype

logger = logging.getLogger(__name__)
PADDING_FREE_ATTENTION = "kernels-community/flash-attn2@7179d444e21b2879ebb36d9b6b711dfc1f2d2a25"
_ALLOCATOR_VARS = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
_CONFIGS = {
    "sft": ("trl", "SFTConfig"),
    "distill": ("trl", "SFTConfig"),
    "distill on policy": ("trl", "DistillationConfig"),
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


def appliance_device(recipe: ApplianceRecipe) -> str:
    """The device the run trains on: the recipe's, else this machine's best."""
    import torch

    s = recipe.trainer_settings
    if s.device is not None:
        return s.device
    if s.engine == "mlx":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def appliance_dtype(recipe: ApplianceRecipe) -> str | None:
    """The precision the weights load in, or ``None`` to keep the checkpoint's."""
    fast = hardware.processor_bfloat16()
    declared = recipe.trainer_settings.dtype
    return run_dtype(declared, appliance_device(recipe), fast_bfloat16=fast)


def default_cuda_dtype_name(explicit: str | None = None) -> str:
    """``explicit``, else the 16-bit type this card computes in (float32 without one)."""
    import torch

    if explicit is not None or not torch.cuda.is_available():
        return explicit or "float32"
    return "bfloat16" if torch.cuda.is_bf16_supported() else "float16"


def expandable_segments_on() -> bool:
    """Whether torch's CUDA allocator grows its segments."""
    import torch

    told = torch._C._accelerator_getAllocatorSettings().replace(" ", "").split(",")
    asked = [part for part in told if part.startswith("expandable_segments")]
    return bool(asked) and asked[-1] == "expandable_segments:True"


def _set_expandable_segments(on: bool) -> None:
    import torch

    now = next((os.environ[name] for name in _ALLOCATOR_VARS if name in os.environ), "")
    kept = [p for p in now.split(",") if p.strip() and not p.strip().startswith("expandable")]
    told = ",".join([*kept, f"expandable_segments:{on}"])
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = told
    if torch.cuda.is_initialized():
        torch._C._accelerator_setAllocatorSettings(told)


def launched_processes(recipe: ApplianceRecipe) -> tuple[int, int]:
    """``(processes, this one's rank)``, joining the process group when there is one."""
    from accelerate import PartialState
    from transformers import TrainingArguments

    try:
        told = coerce_dataclass_scalars(recipe.trainer_args, TrainingArguments)
        waits = timedelta(seconds=told.get("ddp_timeout", TrainingArguments.ddp_timeout))
        state = PartialState(cpu=appliance_device(recipe) == "cpu", timeout=waits)
    except (ValueError, RuntimeError) as exc:
        reason = (str(exc) or type(exc).__name__).splitlines()[0]
        raise FlowError(f"accelerate launch error: {reason}. Nothing was trained.") from exc
    return int(state.num_processes), int(state.process_index)


def launch_engine() -> str | None:
    """How ``accelerate launch`` splits the model: ``FSDP1``, ``FSDP2``, ``DEEPSPEED``."""
    from accelerate.utils import parse_flag_from_env

    if parse_flag_from_env("ACCELERATE_USE_FSDP"):
        return f"FSDP{int(os.environ.get('FSDP_VERSION', '1'))}"
    return "DEEPSPEED" if parse_flag_from_env("ACCELERATE_USE_DEEPSPEED") else None


def rank0_loading() -> bool:
    """Whether only the first process holds the weights while they load."""
    from transformers.integrations import is_fsdp_enabled

    return is_fsdp_enabled()


def launch_read_back(trainer: Any) -> dict[str, Any]:
    """How the run was launched, and the health its rollouts reported."""
    accelerator = trainer.accelerator
    record: dict[str, Any] = {
        "world_size": int(accelerator.num_processes),
        "distributed_type": str(accelerator.distributed_type.value),
    }
    plugin = getattr(accelerator.state, "fsdp_plugin", None)
    if plugin is not None:
        record["fsdp_version"] = int(plugin.fsdp_version)
    if hasattr(trainer, "harness_health"):
        health = trainer.harness_health()
        guard = health.pop("guard_proxy")
        record |= {"grpo_health": health, **({"guard_proxy": guard} if guard else {})}
    return record


def resolve_vllm_weight_sharing(recipe: ApplianceRecipe) -> str:
    """Whether vLLM runs on the trainer's own weights, sleeps between rollouts, or neither."""
    return sharing_for(recipe, gpus=int(os.environ.get("WORLD_SIZE", "1")), read_hub=True)


def _config_class(recipe: ApplianceRecipe) -> Any:
    """TRL's argument class for ``transform.kind``."""
    kind = recipe.transform.kind
    samples = kind == "distill" and recipe.trainer_settings.distill_on_policy
    module, name = _CONFIGS["distill on policy" if samples else kind]
    return getattr(importlib.import_module(module), name)


def _config_fields(recipe: ApplianceRecipe) -> set[str]:
    return {field.name for field in dataclasses.fields(_config_class(recipe))}


def _checkpoint_kwargs(told: Any, name: str) -> dict[str, Any]:
    try:
        read = json.loads(told) if isinstance(told, str) else told or {}
    except ValueError as exc:
        raise ActuatorRefusal(
            f"trainer_args.{name} must be valid JSON ({exc}).",
            code="incompatible",
            facts={"cpu_offload_activations": True, "key": name},
        ) from exc
    if not isinstance(read, Mapping) or read.get("use_reentrant") not in (None, False):
        raise ActuatorRefusal(
            f"trainer_args.{name} must be a mapping with use_reentrant=False.",
            code="incompatible",
            facts={"cpu_offload_activations": True, "key": name},
        )
    return {**read, "use_reentrant": False}


def offload_checkpoint_args(args: Mapping[str, Any]) -> dict[str, Any]:
    """``args`` with checkpointing set the way ``training.cpu_offload_activations`` needs."""
    names = ["gradient_checkpointing_kwargs"]
    if "activation_checkpointing_kwargs" in args:
        names.append("activation_checkpointing_kwargs")
    return {**args, **{name: _checkpoint_kwargs(args.get(name), name) for name in names}}


_BLACKWELL_QAT = frozenset({"nvfp4", "mxfp4", "mxfp8"})
_STE_QAT = frozenset({"ste-1.58", "ste-2bit"})
_QAT_BLOCKS = {
    "int4": 128,
    "int8": 1,
    "fp8-int4": 128,
    "fp8-fp8": 1,
    "nvfp4": 16,
    "mxfp4": 32,
    "mxfp8": 32,
}
_LORA_PARTS = frozenset(
    {"lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B", "lora_magnitude_vector"}
)
_HEADS = frozenset({"lm_head", "embed_out", "score"})
_NOT_QAT = _HEADS | {"embed_tokens", "wte", "wpe", "embed_in"}
_NOT_FP8 = ("vision", "visual", "mm_projector", "multi_modal_projector", "image_proj", "embed")


def min_cuda_sm() -> tuple[int, int] | None:
    """Lowest NVIDIA compute capability across visible GPUs, or ``None`` if unavailable/ROCm."""
    import torch

    if torch.version.hip is not None or not torch.cuda.is_available():
        return None
    count = torch.cuda.device_count()
    return min((torch.cuda.get_device_capability(i) for i in range(count)), default=None)


def _splits_model(recipe: ApplianceRecipe) -> bool:
    """Whether FSDP splits the model, which fixes its layers before training starts."""
    told = recipe.trainer_args.get("fsdp") or recipe.trainer_args.get("fsdp_config")
    return bool(told) or (launch_engine() or "").startswith("FSDP")


def _qat_fp8_problem(recipe: ApplianceRecipe) -> str | None:
    """Why this machine lacks hardware or packages for the recipe's QAT scheme or FP8 mode."""
    s = recipe.trainer_settings
    scheme = s.qat_scheme
    sm = min_cuda_sm()
    if s.fp8_training is not None:
        if appliance_device(recipe) != "cuda" or sm is None or sm < (8, 9):
            return f"training.fp8_training: {s.fp8_training} requires CUDA SM89+"
        if importlib.util.find_spec("torchao.float8") is None:
            return f"training.fp8_training needs torchao.float8: {install_command('cuda')}"
    if scheme is None:
        return None
    if s.qat_warmup_steps and _splits_model(recipe):
        return "training.qat_warmup_steps > 0 cannot run with FSDP/FSDP2"
    if scheme in _STE_QAT or s.engine == "unsloth":
        return None
    if importlib.util.find_spec("torchao") is None:
        return f"training.qat_scheme needs torchao: {install_command('cuda')}"
    if scheme in _BLACKWELL_QAT and (
        appliance_device(recipe) != "cuda" or sm is None or sm < (10, 0)
    ):
        found = f"detected SM{sm[0]}.{sm[1]}" if sm else "found no CUDA card"
        return f"training.qat_scheme: {scheme} requires Blackwell CUDA (SM100+), {found}"
    return None


def _linear_filter(
    model: Any, skipped: frozenset[str], *, inputs: int, outputs: int = 1, words: tuple = ()
) -> Callable[[Any, str], bool]:
    """Which layers torchao may swap: plain ones that divide into its blocks, never the head."""
    import torch

    head = model.get_output_embeddings()
    heads = set() if head is None else {id(head), *(id(part) for part in head.modules())}

    def swaps(module: Any, name: str) -> bool:
        parts = set(name.split("."))
        if type(module) is not torch.nn.Linear or id(module) in heads:
            return False
        if parts & _LORA_PARTS or parts & skipped or any(w in name.lower() for w in words):
            return False
        return module.in_features % inputs == 0 and module.out_features % outputs == 0

    return swaps


def _repair_blackwell_steps(model: Any) -> None:
    """Run torchao's Blackwell layers so that all their weights train.

    torchao gives a layer's bias no gradient, so the bias is added outside. Its MX step takes
    only bf16, so 32-bit weights and inputs go in as bf16 and the result comes back as it was.
    """
    import torch
    from torchao.prototype.qat import mx, nvfp4

    def mx_step(rows: Any, weight: Any, *rest: Any) -> Any:
        step = mx._MXQuantizedForwardFakeQuantizedBackward.apply
        return step(rows.to(torch.bfloat16), weight.to(torch.bfloat16), *rest).to(rows.dtype)

    def forward(module: Any, step: Any, x: Any) -> Any:
        rows = x.reshape(-1, x.shape[-1])
        made = step(rows, module.weight, None, module.activation_config, module.weight_config)
        made = made.reshape(*x.shape[:-1], made.shape[-1])
        return made if module.bias is None else made + module.bias.to(made.dtype)

    nv_step = nvfp4._NVFP4QuantizedForwardFakeQuantizedBackward.apply
    for module in model.modules():
        if isinstance(module, mx.MXFakeQuantizedLinear):
            module.forward = functools.partial(forward, module, mx_step)
        elif isinstance(module, nvfp4.NVFP4FakeQuantizedLinear) and module.bias is not None:
            module.forward = functools.partial(forward, module, nv_step)


def _fake_quantized(scheme: str) -> Any:
    """torchao's QAT config for ``scheme``."""
    import torch
    from torchao import quantization as ao
    from torchao.quantization.granularity import PerAxis
    from torchao.quantization.qat import QATConfig

    if scheme in _BLACKWELL_QAT:
        from torchao.prototype.qat import MXFakeQuantizeConfig, NVFP4FakeQuantizeConfig

        bits = torch.float4_e2m1fn_x2 if scheme == "mxfp4" else torch.float8_e4m3fn
        fake = (
            NVFP4FakeQuantizeConfig()
            if scheme == "nvfp4"
            else MXFakeQuantizeConfig(dtype=bits, block_size=32)
        )
        return QATConfig(activation_config=fake, weight_config=fake, step="prepare")
    bases = {
        "int4": lambda: ao.Int4WeightOnlyConfig(group_size=128),
        "int8": lambda: ao.IntxWeightOnlyConfig(weight_dtype=torch.int8, granularity=PerAxis(0)),
        "fp8-int4": ao.Float8DynamicActivationInt4WeightConfig,
    }
    base = (
        bases[scheme]()
        if scheme in bases
        else ao.Float8DynamicActivationFloat8WeightConfig(granularity=ao.PerRow())
    )
    return QATConfig(base, step="prepare")


def _qat_prepare(model: Any, scheme: str) -> None:
    """Swap ``model``'s linear layers for ones that train against ``scheme``'s rounding."""
    if scheme in _STE_QAT:
        from actuator.adapters.trl.fastpath.ste_qat import prepare_ste_qat

        prepare_ste_qat(model, scheme)
        return
    from torchao.quantization import quantize_

    swaps = _linear_filter(model, _NOT_QAT, inputs=_QAT_BLOCKS[scheme])
    quantize_(model, _fake_quantized(scheme), filter_fn=swaps)
    if scheme in _BLACKWELL_QAT:
        _repair_blackwell_steps(model)


def _qat_callback(recipe: ApplianceRecipe, record: dict[str, Any]) -> Any:
    """Start fake quantization after the warmup, and put plain layers back at the end."""
    from transformers import TrainerCallback

    scheme = record["scheme"]
    if record["warmup_steps"] and _splits_model(recipe):
        raise ActuatorRefusal(
            "training.qat_warmup_steps > 0 cannot run with FSDP/FSDP2.",
            code="compat_conflict",
            facts={"qat_warmup_steps": record["warmup_steps"], "fsdp": True},
        )

    class QuantizedTraining(TrainerCallback):
        def on_train_begin(self, args, state, control, model=None, **kw):
            if not record["prepared"] and state.global_step >= record["warmup_steps"]:
                _qat_prepare(model, scheme)
                record.update(prepared=True, prepared_at_step=state.global_step)

        on_step_end = on_train_begin

        def on_train_end(self, args, state, control, model=None, **kw):
            if not record["prepared"] or record["converted"]:
                return
            if scheme in _STE_QAT:
                from actuator.adapters.trl.fastpath.ste_qat import convert_ste_qat

                convert_ste_qat(model)
            else:
                from torchao.quantization import quantize_
                from torchao.quantization.qat import QATConfig

                quantize_(model, QATConfig(step="convert"))
            record["converted"] = True

    return QuantizedTraining()


def _fp8_training_prepare(model: Any, mode: str) -> None:
    """Swap ``model``'s linear layers for torchao's FP8 training ones."""
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training

    convert_to_float8_training(
        model,
        config=Float8LinearConfig.from_recipe_name(mode),
        module_filter_fn=_linear_filter(model, _HEADS, inputs=16, outputs=16, words=_NOT_FP8),
    )


def _fp8_restore_callback() -> Any:
    """Put plain linear layers back when FP8 training ends, holding the same weights."""
    import torch
    from transformers import TrainerCallback

    from actuator.adapters.trl.fastpath.ste_qat import _over

    class PlainLayers(TrainerCallback):
        def on_train_end(self, args, state, control, model=None, **kw):
            from torchao.float8.float8_linear import Float8Linear

            for name, module in list(model.named_modules()):
                if not isinstance(module, Float8Linear):
                    continue
                plain = _over(torch.nn.Linear, module)
                if hasattr(plain.weight, "_tensor"):
                    plain.weight = torch.nn.Parameter(
                        plain.weight._tensor.detach(), requires_grad=plain.weight.requires_grad
                    )
                model.set_submodule(name, plain)

    return PlainLayers()
