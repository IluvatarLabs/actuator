"""CUDA allocator tuning, quantization/dtype options, GGUF/shared-vLLM/HF model loading, and tokenizers."""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.adapters.trl._appliance_chat import template_source
from actuator.adapters.trl._appliance_data import _classes
from actuator.adapters.trl._appliance_qat import _fp8_training_prepare, _qat_prepare
from actuator.adapters.trl._appliance_runtime import (
    PADDING_FREE_ATTENTION,
    appliance_device,
    appliance_dtype,
    launched_processes,
    resolve_vllm_weight_sharing,
)
from actuator.recipes.schema import ApplianceRecipe

logger = logging.getLogger(__name__)

_ALLOCATOR_VARIABLES = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_ALLOC_CONF")


def expandable_segments_on() -> bool:
    """Whether the active PyTorch CUDA allocator enables expandable segments."""
    import torch

    asked = [
        s.replace(" ", "")
        for s in torch._C._accelerator_getAllocatorSettings().split(",")
        if s.strip().startswith("expandable_segments")
    ]
    return bool(asked) and asked[-1] == "expandable_segments:True"


def _set_expandable_segments(on: bool) -> None:
    """Configure ``PYTORCH_CUDA_ALLOC_CONF`` (and live allocator when CUDA is initialized)."""
    import torch

    current = next((os.environ[name] for name in _ALLOCATOR_VARIABLES if name in os.environ), "")
    kept = [s for s in current.split(",") if s.strip() and not s.strip().startswith("expandable")]
    value = ",".join([*kept, f"expandable_segments:{on}"])
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = value
    if torch.cuda.is_initialized():
        torch._C._accelerator_setAllocatorSettings(value)


def _nf4(recipe: ApplianceRecipe, *, cpu_offload: bool = False) -> Any:
    """Build transformers' 4-bit NF4 ``BitsAndBytesConfig`` (FSDP-safe storage dtype)."""
    import torch
    from transformers import BitsAndBytesConfig
    from transformers.integrations import is_fsdp_enabled

    dtype = recipe.trainer_settings.dtype
    compute = getattr(torch, dtype) if dtype is not None else torch.bfloat16
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute,
        **({"bnb_4bit_quant_storage": compute} if is_fsdp_enabled() else {}),
        **({"llm_int8_enable_fp32_cpu_offload": True} if cpu_offload else {}),
    )


def _model_options(recipe: ApplianceRecipe) -> dict[str, Any]:
    """Resolve ``from_pretrained`` dtype and passthrough ``model_args`` for ``recipe``."""
    import torch

    from actuator.recipes.optimizers import get_custom_optimizer

    options: dict[str, Any] = dict(recipe.model_args)
    dtype = appliance_dtype(recipe)
    if dtype is not None:
        options["dtype"] = getattr(torch, dtype)
    else:
        custom_opt = get_custom_optimizer(recipe.trainer_settings.optim)
        if custom_opt is not None and custom_opt.requires_bf16_weights:
            options["dtype"] = torch.bfloat16
        elif recipe.lora is None and recipe.trainer_settings.route_flagged is None:
            options["dtype"] = torch.float32
    return options


def merged_dtype(recipe: ApplianceRecipe) -> Any:
    """Resolve target dtype for one-process LoRA merges when CPU float32 overrode checkpoint dtype."""
    settings = recipe.trainer_settings
    if recipe.lora is None or settings.dtype is not None or appliance_dtype(recipe) is None:
        return None
    import torch
    from transformers import AutoConfig

    from actuator.recipes.schema import hub_source

    source, revision = hub_source(recipe.model)
    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    try:
        try:
            config = AutoConfig.from_pretrained(
                source, revision=revision, local_files_only=True, **shared
            )
        except OSError:
            config = AutoConfig.from_pretrained(source, revision=revision, **shared)
    except (OSError, ValueError):
        return None
    dtype = getattr(config, "dtype", None)
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype, None)
    return dtype if isinstance(dtype, torch.dtype) else None


def _is_packed_gguf_recipe(recipe: ApplianceRecipe) -> bool:
    """Whether ``recipe`` loads a packed GGUF model directly on CUDA."""
    from actuator.recipes.schema import is_gguf_source

    if recipe.trainer_settings.gguf_packed is False:
        return False
    return is_gguf_source(recipe.model, recipe.gguf_file)


def _register_custom_models() -> None:
    """Register clean-room in-tree model architectures (e.g. ``deepseek_v41``) lazily."""
    try:
        from actuator.adapters.trl.models.deepseek_v41 import register_deepseek_v41

        register_deepseek_v41()
    except ImportError:
        pass


def _resolve_gguf_local_source(
    recipe: ApplianceRecipe, *, read_hub: bool = True, allow_download: bool = False
) -> tuple[str, str | None]:
    """Return ``(local_gguf_or_dir_path, repo_id_or_None)`` for a packed-GGUF recipe."""
    from actuator.recipes.schema import hub_source

    source, _revision = hub_source(recipe.model)
    local = Path(source).expanduser()
    if local.exists():
        return str(local), None
    if recipe.gguf_file and allow_download and read_hub:
        from actuator.adapters.trl.methods import pinned_snapshot
        from actuator.compress._gguf_contracts import expand_gguf_shard_patterns

        snapshot = pinned_snapshot(
            recipe.model,
            expand_gguf_shard_patterns(recipe.gguf_file),
            gguf_file=recipe.gguf_file,
        )
        return str(snapshot), source
    return recipe.model, source


def _install_device_move_guard() -> None:
    """Prevent ``Trainer._move_model_to_device`` from moving streamed/offloaded models to CUDA."""
    from transformers import Trainer

    if getattr(Trainer, "_actuator_device_move_guarded", False):
        return
    orig_move = Trainer._move_model_to_device

    def _guarded_move(self: Any, model: Any, device: Any) -> Any:
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        if getattr(model, "_actuator_prevent_device_move", False) or getattr(
            base, "_actuator_prevent_device_move", False
        ):
            return model
        return orig_move(self, model, device)

    Trainer._move_model_to_device = _guarded_move
    Trainer._actuator_device_move_guarded = True


def _load_model_config(recipe: ApplianceRecipe, *, read_hub: bool = True) -> Any:
    """Unified GGUF-aware ``PretrainedConfig`` loader used across pre-load checks."""
    from transformers import AutoConfig

    from actuator.recipes.schema import hub_source

    _register_custom_models()
    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    if _is_packed_gguf_recipe(recipe):
        from actuator.adapters.trl.fastpath.gguf_packed import load_gguf_model_config

        gguf_src, _repo_id = _resolve_gguf_local_source(
            recipe, read_hub=read_hub, allow_download=False
        )
        return load_gguf_model_config(
            gguf_src,
            gguf_file=recipe.gguf_file,
            tokenizer=recipe.tokenizer,
            trust_remote_code=bool(shared.get("trust_remote_code", False)),
            local_files_only=True,
        )
    source, revision = hub_source(recipe.model)
    local_only = {"local_files_only": True} if not read_hub else {}
    return AutoConfig.from_pretrained(source, revision=revision, **local_only, **shared)


def _dequantized(recipe: ApplianceRecipe, *, read_hub: bool = True) -> dict[str, Any]:
    """Return ``loading.dequantized`` kwargs for MXFP4 checkpoints (empty otherwise)."""
    if _is_packed_gguf_recipe(recipe):
        return {}
    from transformers import AutoConfig

    from actuator.adapters.loading import dequantized
    from actuator.recipes.schema import hub_source

    _register_custom_models()
    source, revision = hub_source(recipe.model)
    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    local_only = {"local_files_only": True} if not read_hub else {}
    return dequantized(
        AutoConfig.from_pretrained(source, revision=revision, **local_only, **shared)
    )


def _stored_4bit(recipe: ApplianceRecipe, *, read_hub: bool = True) -> bool:
    """Whether the recipe's base checkpoint is stored in bitsandbytes 4-bit."""
    if _is_packed_gguf_recipe(recipe):
        return False
    from transformers import AutoConfig

    from actuator.adapters.loading import stored_in_4bit
    from actuator.recipes.schema import hub_source

    _register_custom_models()
    source, revision = hub_source(recipe.model)
    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    local_only = {"local_files_only": True} if not read_hub else {}
    try:
        return stored_in_4bit(
            AutoConfig.from_pretrained(source, revision=revision, **local_only, **shared)
        )
    except (OSError, ValueError):
        return False


def _expert(name: str, tensor: Any) -> bool:
    """Whether parameter ``name`` is a 3D+ MoE stacked expert tensor."""
    return "expert" in name.lower() and getattr(tensor, "ndim", 0) >= 3


@contextlib.contextmanager
def _experts_in_4bit() -> Iterator[None]:
    """Quantize stacked 3D+ MoE expert parameters to bitsandbytes NF4 on the fly during load."""
    import torch
    import transformers.core_model_loading as core_loading
    import transformers.modeling_utils as modeling
    from bitsandbytes.nn.parametrize import replace_parameter_4bit

    from actuator.adapters.trl._seams import load_hooks

    set_param, warmup = load_hooks()

    def held(model: Any, target_name: str, param_value: Any, *args: Any, **kwargs: Any) -> None:
        set_param(model, target_name, param_value, *args, **kwargs)
        if not _expert(target_name, param_value):
            return
        path, _, name = target_name.rpartition(".")
        replace_parameter_4bit(
            model.get_submodule(path) if path else model,
            name,
            compress_statistics=True,
            quant_type="nf4",
        )
        param_value.data = torch.empty(0, device="cpu")
        torch.cuda.empty_cache()

    def warm(model: Any, *args: Any, **kwargs: Any) -> None:
        if not any(_expert(name, value) for name, value in model.named_parameters()):
            warmup(model, *args, **kwargs)

    core_loading.set_param_for_module = held
    modeling.caching_allocator_warmup = warm
    try:
        yield
    finally:
        core_loading.set_param_for_module = set_param
        modeling.caching_allocator_warmup = warmup


def experts_held(model: Any) -> tuple[int, int]:
    """Return ``(4-bit held expert parameters, total expert parameters)`` on ``model``."""
    from actuator.adapters.loading import is_packed_mxfp4

    try:
        from bitsandbytes.nn.parametrize import Bnb4bitParametrization

        holding: tuple[type, ...] = (Bnb4bitParametrization,)
    except ImportError:
        holding = ()
    held = total = 0
    for path, module in model.named_modules():
        parametrized = getattr(module, "parametrizations", None) or {}
        for name, steps in parametrized.items():
            if "expert" in f"{path}.{name}".lower() and any(
                isinstance(step, holding) for step in steps
            ):
                held += 1
                total += 1
        for name, value in module.named_parameters(recurse=False):
            if _expert(f"{path}.{name}", value):
                total += 1
                held += is_packed_mxfp4(value)
    return held, total


def _quantize_streamed_nf4_layerwise(
    model: Any,
    recipe: ApplianceRecipe,
    exec_dev: Any,
    *,
    quantize_linears: bool = True,
    quantize_experts: bool = True,
) -> None:
    """Quantize decoder-layer linears and MoE experts of a CPU-loaded HF model layer by layer."""
    import bitsandbytes as bnb
    import torch

    from actuator.adapters.trl.fastpath.layer_stream import _discover_decoder_layers

    dtype = recipe.trainer_settings.dtype
    compute = getattr(torch, dtype) if dtype is not None else torch.bfloat16
    output_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    skip_ids: set[int] = {id(output_emb)} if output_emb is not None else set()
    replace_parameter_4bit = None

    for layer in _discover_decoder_layers(model):
        if quantize_linears:
            linear_targets = [
                (parent, child_name, child)
                for parent in layer.modules()
                for child_name, child in list(parent.named_children())
                if isinstance(child, torch.nn.Linear)
                and not isinstance(child, bnb.nn.Linear4bit)
                and id(child) not in skip_ids
            ]
            for parent, child_name, child in linear_targets:
                has_bias = child.bias is not None
                lin4 = bnb.nn.Linear4bit(
                    child.in_features,
                    child.out_features,
                    bias=has_bias,
                    compute_dtype=compute,
                    compress_statistics=True,
                    quant_type="nf4",
                )
                lin4.weight = bnb.nn.Params4bit(
                    child.weight.data.detach().cpu(),
                    requires_grad=False,
                    quant_type="nf4",
                    compress_statistics=True,
                )
                if has_bias and child.bias is not None:
                    lin4.bias = torch.nn.Parameter(
                        child.bias.data.detach().to(device="cpu", dtype=compute),
                        requires_grad=False,
                    )
                lin4.to(exec_dev)
                lin4.weight.data = lin4.weight.data.to("cpu")
                qstate = getattr(lin4.weight, "quant_state", None)
                if qstate is not None and hasattr(qstate, "to"):
                    qstate.to("cpu")
                if lin4.bias is not None:
                    lin4.bias.data = lin4.bias.data.to("cpu")
                setattr(parent, child_name, lin4)
                child.weight.data = torch.empty(0, device="cpu")
                if child.bias is not None:
                    child.bias.data = torch.empty(0, device="cpu")
        if quantize_experts:
            for sub_name, sub_mod in list(layer.named_modules()):
                for p_name, param in list(sub_mod.named_parameters(recurse=False)):
                    if not _expert(f"{sub_name}.{p_name}" if sub_name else p_name, param):
                        continue
                    if replace_parameter_4bit is None:
                        from bitsandbytes.nn.parametrize import replace_parameter_4bit as _rep4

                        replace_parameter_4bit = _rep4
                    param.data = param.data.to(exec_dev)
                    replace_parameter_4bit(
                        sub_mod, p_name, compress_statistics=True, quant_type="nf4"
                    )
                    for new_p in sub_mod.parameters(recurse=True):
                        if new_p.device != torch.device("cpu"):
                            new_p.data = new_p.data.to("cpu")
                        qs = getattr(new_p, "quant_state", None)
                        if qs is not None and hasattr(qs, "to"):
                            qs.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if quantize_linears:
        from transformers.quantizers import AutoHfQuantizer

        qcfg = _nf4(recipe)
        model.is_loaded_in_4bit = True
        model.is_quantized = True
        model.config.quantization_config = qcfg
        model.hf_quantizer = AutoHfQuantizer.from_config(qcfg)


@dataclass(frozen=True)
class _HFLoadFlags:
    unpack: dict[str, Any]
    stored_4bit: bool
    explicit_experts: bool | None
    experts: bool
    streamed: bool
    ple_offload_active: bool
    streamed_cpu_load: bool
    streamed_layerwise_nf4: bool
    streamed_auto_map: bool


def _load_packed_gguf_model(recipe: ApplianceRecipe, vram_limit_bytes: int | None) -> Any:
    """Load a packed GGUF checkpoint directly on CUDA with optional frozen-table offload."""
    import torch

    from actuator.adapters.trl.fastpath.frozen_tables import install_frozen_tables
    from actuator.adapters.trl.fastpath.gguf_packed import (
        install_packed_gguf_experts,
        load_packed_gguf_model,
    )

    settings = recipe.trainer_settings
    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    gguf_src, repo_id = _resolve_gguf_local_source(recipe, read_hub=True, allow_download=True)
    exec_device = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
    if settings.dtype is not None:
        compute_dtype = getattr(torch, settings.dtype)
    elif torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        compute_dtype = torch.bfloat16
    else:
        compute_dtype = torch.float16
    gguf_attn = None
    if settings.engine == "actuator":
        from actuator.adapters.trl.fastpath import attention_implementation

        gguf_attn = attention_implementation(recipe)
    model, manifest, tier_specs = load_packed_gguf_model(
        gguf_src,
        gguf_file=recipe.gguf_file,
        device=exec_device,
        compute_dtype=compute_dtype,
        offload_layers=settings.offload_layers or "none",
        engram_offload=settings.engram_offload or "auto",
        vram_limit_bytes=vram_limit_bytes,
        trust_remote_code=bool(shared.get("trust_remote_code", False)),
        repo_id=repo_id,
        attn_implementation=gguf_attn,
    )
    install_packed_gguf_experts(model)
    model._actuator_gguf_manifest = manifest
    model._actuator_tier_specs = tier_specs
    model._actuator_execution_device = exec_device
    model._actuator_vram_limit_bytes = vram_limit_bytes
    model._actuator_prevent_device_move = True
    install_frozen_tables(
        model,
        mode=settings.engram_offload or "auto",
        device=exec_device,
        tier_specs=tier_specs,
        vram_limit_bytes=vram_limit_bytes,
    )
    return model


def _load_shared_vllm_model(recipe: ApplianceRecipe, vram_limit_bytes: int | None) -> Any:
    """Load a zero-copy shared-weight colocated vLLM policy on CUDA."""
    import torch
    from transformers import AutoConfig

    from actuator.adapters.trl.methods import HF_WEIGHTS, name_as_recipe, pinned_snapshot
    from actuator.adapters.trl.vllm_shared import (
        compute_shared_vllm_return_sampling_mask,
        load_shared_vllm_policy,
    )
    from actuator.recipes.optimizers import resolve_effective_shared_lora_config

    settings = recipe.trainer_settings
    trust_remote_code = bool(recipe.model_args.get("trust_remote_code", False))
    snapshot_path = pinned_snapshot(recipe.model, HF_WEIGHTS)
    cfg = AutoConfig.from_pretrained(str(snapshot_path), trust_remote_code=trust_remote_code)
    target_dtype = _model_options(recipe).get("dtype")
    if target_dtype is None:
        cfg_dtype = getattr(cfg, "dtype", None) or getattr(cfg, "torch_dtype", None)
        if isinstance(cfg_dtype, str) and cfg_dtype in ("bfloat16", "float16"):
            target_dtype = getattr(torch, cfg_dtype)
        elif isinstance(cfg_dtype, torch.dtype) and cfg_dtype in (torch.bfloat16, torch.float16):
            target_dtype = cfg_dtype
        else:
            target_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    reserve_bytes = 0
    try:
        from actuator.recipes import memory

        cfg_dict = memory.read_config(recipe.model, read_hub=False, gguf_file=recipe.gguf_file)
        mem_settings = memory.settings_of(recipe, device="cuda", read_hub=False)
        est = memory.estimate(cfg_dict, mem_settings)
        reserve_bytes = max(0, int(est.optimizer) + int(est.gradients))
    except Exception as exc:
        logger.debug("Shared-vLLM memory reserve estimate skipped: %s", exc)
        reserve_bytes = 0

    trainer_args_map = recipe.trainer_args if isinstance(recipe.trainer_args, Mapping) else {}
    explicit_len = trainer_args_map.get("vllm_max_model_length")
    max_comp_len = trainer_args_map.get("max_completion_length") or settings.max_length
    max_model_len: int | None = (
        int(explicit_len)
        if explicit_len is not None
        else (int(max_comp_len) + 512 if max_comp_len is not None else None)
    )
    text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    cfg_max_pos = getattr(text_cfg, "max_position_embeddings", None)
    if isinstance(cfg_max_pos, int) and cfg_max_pos > 0:
        max_model_len = (
            min(max_model_len, cfg_max_pos) if max_model_len is not None else min(cfg_max_pos, 4096)
        )

    per_device_bs = int(
        trainer_args_map.get("per_device_train_batch_size")
        or settings.per_device_train_batch_size
        or 1
    )
    grad_accum = int(
        trainer_args_map.get("gradient_accumulation_steps")
        or settings.gradient_accumulation_steps
        or 1
    )
    steps_per_gen = trainer_args_map.get("steps_per_generation")
    gen_batch_size = trainer_args_map.get("generation_batch_size")
    num_gens = int(trainer_args_map.get("num_generations") or 8)
    if gen_batch_size is not None:
        max_num_seqs = max(8, int(gen_batch_size))
    elif steps_per_gen is not None:
        max_num_seqs = max(8, per_device_bs * int(steps_per_gen))
    else:
        max_num_seqs = max(8, num_gens, per_device_bs * grad_accum)

    raw_util = trainer_args_map.get("vllm_gpu_memory_utilization")
    gpu_memory_utilization = float(raw_util) if raw_util is not None else 0.85
    shared_attn: str | None = recipe.model_args.get("attn_implementation")
    if shared_attn is None and settings.engine == "actuator":
        from actuator.adapters.trl.fastpath import attention_implementation

        shared_attn = attention_implementation(recipe)
    elif shared_attn is None and settings.padding_free:
        shared_attn = PADDING_FREE_ATTENTION

    transform = recipe.transform
    shared_lora_config, _ = resolve_effective_shared_lora_config(
        recipe.lora,
        lora_args=recipe.lora_args,
        lora_merge_aware=settings.lora_merge_aware,
        init_adapter_path=getattr(transform, "init_adapter_path", None),
        uni_mopd_adapters=getattr(transform, "uni_mopd_init_adapters", ()) or (),
        uni_mopd_merge_method=getattr(transform, "uni_mopd_merge_method", "svd"),
        uni_mopd_target_rank=getattr(transform, "uni_mopd_target_rank", None),
    )
    policy, _handle = load_shared_vllm_policy(
        snapshot_path,
        config=cfg,
        dtype=target_dtype,
        max_model_len=max_model_len,
        seed=recipe.run.seed,
        gpu_memory_utilization=gpu_memory_utilization,
        reserve_bytes=reserve_bytes,
        vram_limit_bytes=vram_limit_bytes,
        trust_remote_code=trust_remote_code,
        return_sampling_mask=compute_shared_vllm_return_sampling_mask(
            recipe.transform.kind, trainer_args_map
        ),
        max_num_seqs=max_num_seqs,
        attn_implementation=shared_attn,
        lora_config=shared_lora_config,
    )
    name_as_recipe(recipe, policy)
    return policy


def _prepare_hf_load_options(
    recipe: ApplianceRecipe, *, vram_limit_bytes: int | None, is_fsdp: bool
) -> tuple[str, str | None, dict[str, Any], _HFLoadFlags]:
    """Assemble ``from_pretrained`` kwargs and streaming/quantization load flags."""
    import torch

    from actuator.recipes.schema import hub_source, offload_layers_active

    settings = recipe.trainer_settings
    unpack = _dequantized(recipe)
    options = {**_model_options(recipe), **unpack}
    stored_4bit = _stored_4bit(recipe)
    explicit_experts = settings.experts_in_4bit
    want_experts = (
        explicit_experts if explicit_experts is not None else (recipe.quantization is not None)
    )
    experts = bool(want_experts) and not stored_4bit and not is_fsdp
    cuda_live = not is_fsdp and appliance_device(recipe) == "cuda" and torch.cuda.is_available()
    streamed = offload_layers_active(settings.offload_layers) and cuda_live
    ple_offload_active = settings.ple_cpu_offload is True and cuda_live
    source, revision = hub_source(recipe.model)
    if ple_offload_active:
        from transformers import AutoConfig

        from actuator.adapters.trl.fastpath.moe import build_ple_cpu_load_kwargs

        shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
        cfg = AutoConfig.from_pretrained(source, revision=revision, **shared)
        options.update(
            build_ple_cpu_load_kwargs(
                cfg,
                target_device=torch.device("cuda", torch.cuda.current_device()),
                trust_remote_code=bool(shared.get("trust_remote_code", False)),
            )
        )
    streamed_cpu_load = False
    streamed_layerwise_nf4 = False
    streamed_auto_map = False
    if streamed and "device_map" not in options:
        if not stored_4bit and not unpack:
            options["device_map"] = {"": "cpu"}
            streamed_cpu_load = True
            streamed_layerwise_nf4 = recipe.quantization is not None
        elif stored_4bit or experts:
            from actuator.adapters.trl.fastpath.frozen_tables import _available_host_ram_bytes

            target_idx = torch.cuda.current_device()
            gpu_total_bytes = (
                vram_limit_bytes
                if vram_limit_bytes is not None
                else int(torch.cuda.mem_get_info(target_idx)[1])
            )
            max_mem: dict[int | str, str] = {
                i: "0MiB" for i in range(torch.cuda.device_count()) if i != target_idx
            }
            max_mem[target_idx] = f"{max(512, int((gpu_total_bytes * 0.75) // (1024**2)))}MiB"
            max_mem["cpu"] = f"{max(4, int((_available_host_ram_bytes() * 0.85) // (1024**3)))}GiB"
            options["device_map"] = "auto"
            options["max_memory"] = max_mem
            streamed_auto_map = True
    if recipe.quantization is not None and not stored_4bit and not streamed_layerwise_nf4:
        if "quantization_config" not in options:
            options["quantization_config"] = _nf4(recipe, cpu_offload=streamed_auto_map)
        elif experts and "device_map" not in options:
            options["device_map"] = {"": torch.cuda.current_device()}
    elif experts and "device_map" not in options and torch.cuda.is_available():
        options["device_map"] = {"": torch.cuda.current_device()}
    if settings.engine == "actuator":
        from actuator.adapters.trl.fastpath import attention_implementation

        attention = attention_implementation(recipe)
        if attention is not None:
            options["attn_implementation"] = attention
    elif settings.padding_free:
        options["attn_implementation"] = PADDING_FREE_ATTENTION
    flags = _HFLoadFlags(
        unpack=unpack,
        stored_4bit=stored_4bit,
        explicit_experts=explicit_experts,
        experts=experts,
        streamed=streamed,
        ple_offload_active=ple_offload_active,
        streamed_cpu_load=streamed_cpu_load,
        streamed_layerwise_nf4=streamed_layerwise_nf4,
        streamed_auto_map=streamed_auto_map,
    )
    return source, revision, options, flags


def _finalize_streamed_hf_model(
    model: Any, recipe: ApplianceRecipe, *, flags: _HFLoadFlags, packing_used: bool
) -> None:
    """Run layerwise NF4 quantization and strip accelerate dispatch hooks for streamed HF loads."""
    import torch

    if flags.streamed_layerwise_nf4 or (
        flags.streamed_cpu_load and flags.experts and not packing_used
    ):
        _quantize_streamed_nf4_layerwise(
            model,
            recipe,
            torch.device("cuda", torch.cuda.current_device()),
            quantize_linears=flags.streamed_layerwise_nf4,
            quantize_experts=flags.experts and not packing_used,
        )
    if not (flags.streamed_auto_map or flags.streamed_cpu_load):
        return
    try:
        from accelerate.hooks import remove_hook_from_module

        remove_hook_from_module(model, recurse=True)
    except ImportError:
        pass
    if hasattr(model, "hf_device_map"):
        try:
            delattr(model, "hf_device_map")
        except (AttributeError, TypeError) as exc:
            logger.debug("Could not remove hf_device_map on %r: %s", type(model), exc)
    from actuator.adapters.trl.fastpath.layer_stream import _discover_decoder_layers

    exec_dev = torch.device("cuda", torch.cuda.current_device())
    layer_mod_ids = {
        id(sub) for layer in _discover_decoder_layers(model) for sub in layer.modules()
    }
    for mod in model.modules():
        if id(mod) in layer_mod_ids or getattr(mod, "_actuator_frozen_table", False):
            continue
        for _p_name, param in list(mod.named_parameters(recurse=False)):
            if param is not None and not param.is_meta and param.device != exec_dev:
                param.data = param.data.to(exec_dev)
        for b_name, buf in list(mod.named_buffers(recurse=False)):
            if buf is not None and not buf.is_meta and buf.device != exec_dev:
                mod._buffers[b_name] = buf.to(exec_dev)


def _load_model(recipe: ApplianceRecipe, tokenizer: Any, *, images: bool) -> Any:
    """Load the model for TRL/Actuator engines (GGUF, shared-vLLM, or HF with QAT/FP8/streaming)."""
    import torch
    from transformers.integrations import is_fsdp_enabled

    from actuator.adapters.loading import bind_hybrid_kernels
    from actuator.recipes import hardware

    _register_custom_models()
    settings = recipe.trainer_settings
    resolved_vllm_sharing = resolve_vllm_weight_sharing(recipe, read_hub=True)
    if resolved_vllm_sharing == "sleep":
        _set_expandable_segments(False)
    vram_limit_bytes: int | None = None
    vram_cap_gib = hardware.vram_limit_gib(settings.vram_limit_gb)
    if (
        vram_cap_gib is not None
        and torch.cuda.is_available()
        and appliance_device(recipe) == "cuda"
    ):
        from actuator.adapters.trl.fastpath.layer_stream import apply_vram_limit

        vram_limit_bytes = apply_vram_limit(vram_cap_gib, device=torch.cuda.current_device())

    if _is_packed_gguf_recipe(recipe):
        return _load_packed_gguf_model(recipe, vram_limit_bytes)

    is_fsdp = is_fsdp_enabled()
    if (
        resolved_vllm_sharing == "shared"
        and not is_fsdp
        and appliance_device(recipe) == "cuda"
        and torch.cuda.is_available()
    ):
        return _load_shared_vllm_model(recipe, vram_limit_bytes)

    source, revision, options, flags = _prepare_hf_load_options(
        recipe, vram_limit_bytes=vram_limit_bytes, is_fsdp=is_fsdp
    )
    loader, _ = _classes(recipe, images=images)
    packing = None
    if flags.experts and flags.unpack and settings.engine == "actuator" and recipe.lora is not None:
        from actuator.adapters.loading import packed_mxfp4
        from actuator.adapters.trl import fastpath

        packs = getattr(fastpath, "packs_experts", None)
        packing = packed_mxfp4() if packs is not None and packs(recipe) else None
    holding = (
        _experts_in_4bit()
        if flags.experts and packing is None and not flags.streamed_cpu_load
        else contextlib.nullcontext()
    )
    with packing or holding:
        model = loader.from_pretrained(source, revision=revision, **options)
    _finalize_streamed_hf_model(model, recipe, flags=flags, packing_used=packing is not None)
    bind_hybrid_kernels(model)
    if flags.ple_offload_active:
        from actuator.adapters.trl.fastpath.moe import ensure_ple_on_cpu

        ensure_ple_on_cpu(model, execution_device=torch.device("cuda", torch.cuda.current_device()))
    if flags.unpack:
        from actuator.adapters.loading import unquantized

        model = unquantized(model)
    if (
        (recipe.quantization is not None and flags.explicit_experts is not False)
        or flags.stored_4bit
        or flags.explicit_experts is True
    ):
        held, total = experts_held(model)
        if held < total:
            why = (
                "the checkpoint is stored in bitsandbytes 4-bit, whose quantization does not "
                "reach them; its 16-bit original with quantization: nf4 holds them in 4 bits"
                if flags.stored_4bit
                else (
                    "the GPUs share the model (FSDP2), which shards no 4-bit expert parameter"
                    if is_fsdp
                    else "transformers set them by a route other than the one the 4-bit pass wraps"
                )
            )
            logger.warning(
                "%d of %d expert parameters of %s stay in 16 bits: %s.",
                total - held,
                total,
                recipe.model,
                why,
            )
    held_4bit = (
        recipe.quantization is not None
        or flags.stored_4bit
        or flags.experts
        or ("device_map" in options)
    )
    if flags.streamed:
        model._actuator_execution_device = f"cuda:{torch.cuda.current_device()}"
        model._actuator_vram_limit_bytes = vram_limit_bytes
        model._actuator_prevent_device_move = True
    elif settings.device is not None and not held_4bit and not is_fsdp:
        model.to(settings.device)
        if getattr(model, "use_kernels", False) and hasattr(model, "set_use_kernels"):
            model.set_use_kernels(True)
    if (
        settings.engram_offload not in (None, "none")
        and not is_fsdp
        and appliance_device(recipe) == "cuda"
        and torch.cuda.is_available()
    ):
        from actuator.adapters.trl.fastpath.frozen_tables import install_frozen_tables

        install_frozen_tables(
            model,
            mode=settings.engram_offload,
            device=f"cuda:{torch.cuda.current_device()}",
            vram_limit_bytes=vram_limit_bytes,
        )
    template = template_source(recipe)
    if template is not None:
        from trl import clone_chat_template

        from actuator.adapters.trl.methods import refuse_new_tokens

        refuse_new_tokens(recipe, model)
        model, _, _ = clone_chat_template(model, tokenizer, template)
    if settings.qat_scheme is not None and int(settings.qat_warmup_steps or 0) == 0:
        _qat_prepare(model, settings.qat_scheme)
    if settings.fp8_training is not None:
        _fp8_training_prepare(model, settings.fp8_training)
    return model


def _is_streamed_gguf_grpo(recipe: Any) -> bool:
    """Whether ``recipe`` routes to streamed packed-GGUF stop-and-swap GRPO."""
    from actuator.recipes.schema import is_gguf_source, offload_layers_active

    settings = getattr(recipe, "trainer_settings", None)
    transform = getattr(recipe, "transform", None)
    if settings is None or transform is None:
        return False
    return bool(
        getattr(transform, "kind", None) == "grpo"
        and not getattr(settings, "use_vllm", False)
        and getattr(settings, "gguf_packed", None) is not False
        and is_gguf_source(getattr(recipe, "model", ""), getattr(recipe, "gguf_file", None))
        and offload_layers_active(getattr(settings, "offload_layers", None))
    )


def _output_dir(recipe: ApplianceRecipe, run_dir: Path | None, scratch: str) -> str:
    """Resolve trainer checkpoint directory (broadcasting rank-0 ``run_dir`` across processes)."""
    from actuator.adapters.trl._appliance_build import CHECKPOINTS_DIR
    from actuator.adapters.trl.vllm_placement import is_sequential_vllm

    settings = recipe.trainer_settings
    is_seq_stop_swap = is_sequential_vllm(
        settings.vllm_mode, use_vllm=settings.use_vllm
    ) or _is_streamed_gguf_grpo(recipe)
    if settings.stop_after_round is None:
        if settings.save_steps == 0:
            return scratch
        if not settings.save_steps and not is_seq_stop_swap:
            return scratch
    folder = None if run_dir is None else str(Path(run_dir) / CHECKPOINTS_DIR)
    processes, _ = launched_processes(recipe)
    if processes > 1:
        from accelerate.utils import broadcast_object_list

        folder = broadcast_object_list([folder])[0]
    return folder or scratch


def _tokenizer(
    recipe: ApplianceRecipe,
    *,
    images: bool,
    read_hub: bool = True,
    allow_gguf_download: bool = False,
) -> Any:
    """Load the run's tokenizer or VLM processor with pad-token fallback and chat-template cloning."""
    from actuator.adapters.loading import loaders
    from actuator.recipes.schema import hub_source

    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    local_only = {"local_files_only": True} if not read_hub else {}
    if _is_packed_gguf_recipe(recipe):
        from actuator.adapters.trl.fastpath.gguf_packed import load_gguf_tokenizer

        gguf_src, _repo_id = _resolve_gguf_local_source(
            recipe, read_hub=read_hub, allow_download=allow_gguf_download
        )
        gguf_local_only = (not read_hub) if (allow_gguf_download or recipe.tokenizer) else True
        tokenizer = load_gguf_tokenizer(
            gguf_src,
            gguf_file=recipe.gguf_file,
            tokenizer=recipe.tokenizer,
            trust_remote_code=bool(shared.get("trust_remote_code", False)),
            local_files_only=gguf_local_only,
        )
    else:
        source, revision = hub_source(recipe.tokenizer or recipe.model)
        _, encoder = _classes(recipe, images=images, read_hub=read_hub)
        tokenizer = encoder.from_pretrained(source, revision=revision, **local_only, **shared)
    text = getattr(tokenizer, "tokenizer", tokenizer) if images else tokenizer
    if text.pad_token is None:
        text.pad_token = text.eos_token
    template = template_source(recipe) if read_hub else template_source(recipe, read_hub=False)
    if template is not None:
        cloned = loaders(None, None)[1].from_pretrained(template, **local_only).chat_template
        if cloned is None:
            from actuator.recipes.pipeline import FlowError

            raise FlowError(
                f"training.chat_template: {recipe.trainer_settings.chat_template} has no chat "
                f"template to copy. Name a chat (instruct) model's repository, whose tokenizer "
                f"has one. Nothing was run."
            )
        tokenizer.chat_template = cloned
    return tokenizer
