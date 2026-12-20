"""Model-agnostic zero-copy shared-weight colocated vLLM and KV-cache lifecycle.

Single-GPU colocated rollout generation (GRPO, on-policy distillation, SDPO) normally
loads two full copies of the model: one in the trainer and one inside vLLM. This module
eliminates that duplicate copy for dense 16-bit causal language models (both full-weight
and LoRA) by:

1. Loading vLLM first inside the trainer process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``,
   ``enforce_eager=True``, ``enable_prefix_caching=False``, ``enable_sleep_mode=False``),
   holding a temporary reservation for persistent optimizer state while vLLM profiles
   available VRAM. When a LoRA configuration is supplied, vLLM starts with
   ``enable_lora=True`` so adapter weights sync in-memory on GPU with zero disk writes.
2. Building the Hugging Face policy on the ``meta`` device and binding every parameter
   directly onto vLLM's backing CUDA storage (handling packed projections via vLLM's
   ``packed_modules_mapping``, vLLM LoRA ``base_layer`` wrappers, padded vocabulary
   tables via ``org_vocab_size``, tied embeddings, and non-persistent buffers such as
   rotary embeddings).
3. Immediately releasing vLLM's KV-cache storage to zero bytes before trainer setup,
   baseline evaluation, and backward passes, then restoring and zeroing KV storage only
   for the duration of each rollout call.

All PyTorch, vLLM, Transformers, and TRL imports stay lazy inside functions so importing
this module carries zero runtime overhead.
"""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import inspect
import json
import logging
import os
import sys
import weakref
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

logger = logging.getLogger(__name__)

__all__ = [
    "SHARED_VLLM_ATTR",
    "SharedVLLMHandle",
    "bind_hf_to_vllm",
    "check_shared_vllm_alias",
    "close_shared_vllm",
    "compute_shared_vllm_return_sampling_mask",
    "get_shared_vllm_handle",
    "install_shared_vllm_generation",
    "intercept_shared_vllm_generation",
    "is_shared_vllm_generation",
    "load_shared_vllm_policy",
    "load_shared_weights_inplace",
    "make_shared_vllm_trainer_cls",
    "save_shared_checkpoint_model",
    "validate_shared_vllm_peft_model",
]

SHARED_VLLM_ATTR = "_actuator_shared_vllm"
"""Attribute name under which a policy stores its live :class:`SharedVLLMHandle`."""

_INPROCESS_ENV_KEY = "VLLM_ENABLE_V1_MULTIPROCESSING"
_VLLM_MAX_LORA_RANKS: tuple[int, ...] = (1, 8, 16, 32, 64, 128, 256, 320, 512)
_PATCHABLE_TRAINER_MODULES: tuple[str, ...] = (
    "trl.trainer.grpo_trainer",
    "trl.trainer.distillation_trainer",
    "trl.experimental.sdpo.sdpo_trainer",
    "trl.experimental.gold.gold_trainer",
)

_SHARED_GENERATION_BASE_CLS: type | None = None
_SHARED_TRAINER_CLS_CACHE: dict[type, type] = {}


def _round_vllm_lora_rank(r: int) -> int:
    """Round LoRA rank *r* up to the smallest rank allowed by vLLM ``MaxLoRARanks``."""
    if isinstance(r, bool) or not isinstance(r, int) or r <= 0 or r > _VLLM_MAX_LORA_RANKS[-1]:
        raise ActuatorRefusal(
            f"Shared-weight colocated vLLM LoRA requires 1 <= lora.r <= "
            f"{_VLLM_MAX_LORA_RANKS[-1]}, got {r!r}. Lower lora.r or set "
            "training.vllm_weight_sharing: sleep.",
            code="incompatible",
            facts={"lora_r": r, "max_vllm_lora_rank": _VLLM_MAX_LORA_RANKS[-1]},
        )
    for allowed in _VLLM_MAX_LORA_RANKS:
        if allowed >= r:
            return allowed
    raise ActuatorRefusal(
        f"Unsupported LoRA rank {r!r} for shared-weight colocated vLLM.",
        code="incompatible",
        facts={"lora_r": r},
    )


def _normalize_shared_lora_config(lora_config: Any) -> dict[str, Any] | None:
    """Validate and normalize a recipe LoRA config (``LoRASettings``, ``LoraConfig``, or dict)."""
    if lora_config is None:
        return None

    from actuator.recipes.optimizers import lora_shared_vllm_ineligible_reasons

    reasons = lora_shared_vllm_ineligible_reasons(lora_config)
    if reasons:
        raise ActuatorRefusal(
            "Shared-weight colocated vLLM LoRA cannot use this adapter configuration "
            f"({'; '.join(reasons)}). Remove the unsupported option or set "
            "training.vllm_weight_sharing: sleep.",
            code="incompatible",
            facts={"ineligible_reasons": reasons},
            remedies=({"set": {"vllm_weight_sharing": "sleep"}},),
        )

    def _get(key: str, *aliases: str, default: Any = None) -> Any:
        for name in (key, *aliases):
            if isinstance(lora_config, Mapping):
                if name in lora_config:
                    return lora_config[name]
            else:
                sentinel = object()
                val = getattr(lora_config, name, sentinel)
                if val is not sentinel:
                    return val
        return default

    raw_r = _get("r")
    if isinstance(raw_r, bool) or not isinstance(raw_r, int):
        raise ActuatorRefusal(
            f"Shared-weight colocated vLLM LoRA requires an integer lora.r, got {raw_r!r}.",
            code="incompatible",
            facts={"lora_r": raw_r},
        )
    max_lora_rank = _round_vllm_lora_rank(raw_r)

    raw_alpha = _get("lora_alpha", "alpha", default=raw_r)
    alpha_val = float(raw_r if raw_alpha is None else raw_alpha)
    lora_alpha: int | float = int(alpha_val) if alpha_val.is_integer() else alpha_val

    raw_targets = _get("target_modules", "targets", default="all-linear")
    if isinstance(raw_targets, str):
        target_modules: str | list[str] = raw_targets
    elif raw_targets is None:
        target_modules = "all-linear"
    else:
        target_modules = [str(item) for item in raw_targets]

    return {
        "r": raw_r,
        "max_lora_rank": max_lora_rank,
        "lora_alpha": lora_alpha,
        "target_modules": target_modules,
        "use_rslora": bool(_get("use_rslora", default=False)),
        "use_dora": False,
        "bias": "none",
    }


def _next_peft_inner(cur: Any) -> Any:
    """Return the wrapped model beneath a PEFT adapter wrapper, or ``None`` for plain HF models."""
    get_base = getattr(cur, "get_base_model", None)
    if callable(get_base):
        with contextlib.suppress(Exception):
            inner = get_base()
            if inner is not None and inner is not cur:
                return inner
    is_peft_wrapper = hasattr(cur, "peft_config") or not hasattr(cur, "base_model_prefix")
    if is_peft_wrapper:
        base_mod = getattr(cur, "base_model", None)
        if base_mod is not None and base_mod is not cur:
            base_inner = getattr(base_mod, "model", None)
            if base_inner is not None and base_inner is not cur:
                return base_inner
            return base_mod
        if hasattr(cur, "peft_config"):
            inner_model = getattr(cur, "model", None)
            if inner_model is not None and inner_model is not cur:
                return inner_model
    return None


def _unwrap_compiled_or_ddp(model: Any) -> Any:
    """Unwrap ``torch.compile`` / DDP wrappers while keeping a ``PeftModel`` intact."""
    cur = model
    seen: set[int] = set()
    for _ in range(12):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        nxt = getattr(cur, "_orig_mod", None)
        if nxt is None:
            nxt = getattr(cur, "module", None)
        if nxt is None or nxt is cur:
            return cur
        cur = nxt
    return cur


def get_shared_vllm_handle(obj: Any) -> SharedVLLMHandle | None:
    """Return the :class:`SharedVLLMHandle` attached to a model, PEFT wrapper, or trainer."""
    if isinstance(obj, SharedVLLMHandle):
        return obj
    if obj is None:
        return None
    direct = getattr(obj, SHARED_VLLM_ATTR, None)
    if isinstance(direct, SharedVLLMHandle):
        return direct
    cur = getattr(obj, "model", None) if hasattr(obj, "args") and hasattr(obj, "model") else obj
    seen: set[int] = set()
    for _ in range(16):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        handle = getattr(cur, SHARED_VLLM_ATTR, None)
        if isinstance(handle, SharedVLLMHandle):
            return handle
        nxt = getattr(cur, "_orig_mod", None)
        if nxt is None:
            nxt = getattr(cur, "module", None)
        if nxt is None:
            nxt = _next_peft_inner(cur)
        cur = nxt
    return None


def compute_shared_vllm_return_sampling_mask(
    kind: str,
    trainer_args: Mapping[str, Any] | None = None,
) -> bool:
    """Match TRL 1.19 ``GRPOTrainer`` / ``VLLMGeneration`` ``return_sampling_mask`` rules."""
    args = trainer_args if isinstance(trainer_args, Mapping) else {}
    if bool(args.get("return_sampling_mask", False)):
        return True
    if str(kind or "").strip().lower() != "grpo":
        return False
    raw_is_corr = args.get("vllm_importance_sampling_correction", True)
    is_corr = True if raw_is_corr is None else bool(raw_is_corr)
    raw_top_p = args.get("top_p", 1.0)
    top_p = 1.0 if raw_top_p is None else float(raw_top_p)
    raw_top_k = args.get("top_k", 0)
    top_k = 0 if raw_top_k is None else int(raw_top_k)
    raw_min_p = args.get("min_p", 0.0)
    min_p = 0.0 if raw_min_p is None else float(raw_min_p)
    raw_temp = args.get("temperature", 1.0)
    temp = 1.0 if raw_temp is None else float(raw_temp)
    filtered = (top_p < 1.0) or (top_k > 0) or (min_p > 0.0)
    return bool(is_corr and filtered and temp > 0.0)


def is_shared_vllm_generation(generation: Any) -> bool:
    """Return ``True`` when *generation* is backed by a :class:`SharedVLLMHandle`."""
    return isinstance(getattr(generation, "_actuator_shared_handle", None), SharedVLLMHandle)


def check_shared_vllm_alias(model: Any) -> bool:
    """Verify live weight aliasing if *model* carries a shared vLLM handle.

    Returns ``True`` when an attached handle passed verification, or ``False`` when
    *model* does not use shared vLLM weights.
    """
    handle = get_shared_vllm_handle(model)
    if handle is None:
        return False
    target = _unwrap_policy(model)
    handle.check_alias(target)
    return True


def close_shared_vllm(model_or_trainer: Any) -> bool:
    """Safely close and detach any :class:`SharedVLLMHandle` held by a model or trainer."""
    handle = get_shared_vllm_handle(model_or_trainer)
    if handle is None:
        return False
    target = (
        getattr(model_or_trainer, "model", None)
        if hasattr(model_or_trainer, "args") and hasattr(model_or_trainer, "model")
        else model_or_trainer
    )
    unwrapped = _unwrap_policy(target)
    try:
        handle.close()
    finally:
        for candidate in (model_or_trainer, target, unwrapped):
            if candidate is not None and SHARED_VLLM_ATTR in getattr(candidate, "__dict__", {}):
                with contextlib.suppress(Exception):
                    setattr(candidate, SHARED_VLLM_ATTR, None)
    return True


def _unwrap_policy(model: Any) -> Any:
    """Unwrap ``torch.compile``, DDP, and PEFT wrappers to reach the base HF policy."""
    cur = model
    seen: set[int] = set()
    for _ in range(16):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        if isinstance(getattr(cur, "__dict__", {}).get(SHARED_VLLM_ATTR), SharedVLLMHandle):
            return cur
        nxt = getattr(cur, "_orig_mod", None)
        if nxt is None:
            nxt = getattr(cur, "module", None)
        if nxt is None:
            nxt = _next_peft_inner(cur)
        if nxt is None or nxt is cur:
            return cur
        cur = nxt
    return cur


def _effective_free_cuda_bytes(device: Any, vram_limit_bytes: int | None) -> int:
    """Return available CUDA bytes respecting both physical free memory and ``--vram-limit-gb``."""
    import torch

    free_bytes, _ = torch.cuda.mem_get_info(device)
    free_int = int(free_bytes)
    if vram_limit_bytes is None:
        return free_int
    reserved = int(torch.cuda.memory_reserved(device))
    cap_remaining = max(0, int(vram_limit_bytes) - reserved)
    return min(free_int, cap_remaining)


def _configure_inprocess_vllm() -> None:
    """Ensure vLLM runs in-process so trainer tensors can alias vLLM's CUDA storage."""
    existing = os.environ.get(_INPROCESS_ENV_KEY)
    if existing is not None and existing != "0":
        raise ActuatorRefusal(
            f"Shared-weight colocated vLLM requires {_INPROCESS_ENV_KEY}=0, but the "
            f"environment explicitly sets {_INPROCESS_ENV_KEY}={existing!r}. Unset it or "
            "switch training.vllm_weight_sharing to 'sleep' or 'none'.",
            code="incompatible",
            facts={"env": _INPROCESS_ENV_KEY, "value": existing},
        )
    vllm_loaded = any(name == "vllm" or name.startswith("vllm.") for name in sys.modules)
    if vllm_loaded and existing != "0":
        raise ActuatorRefusal(
            f"vLLM was imported before {_INPROCESS_ENV_KEY}=0 was configured. Set "
            f"{_INPROCESS_ENV_KEY}=0 before importing vLLM or use "
            "training.vllm_weight_sharing: sleep.",
            code="incompatible",
            facts={"env": _INPROCESS_ENV_KEY},
        )
    os.environ[_INPROCESS_ENV_KEY] = "0"


def _iter_tensors(value: Any) -> Iterator[Any]:
    import torch

    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _iter_tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_tensors(item)


def _extract_runner_and_model(llm: Any) -> tuple[Any, Any]:
    """Locate vLLM's in-process model runner and ``nn.Module`` across vLLM releases."""
    from torch import nn

    engine = getattr(llm, "llm_engine", None)
    executors: list[Any] = []
    direct_exec = getattr(engine, "model_executor", None)
    if direct_exec is not None:
        executors.append(direct_exec)
    engine_core = getattr(engine, "engine_core", None)
    if engine_core is not None:
        inner_core = getattr(engine_core, "engine_core", None)
        for core in (engine_core, inner_core):
            core_exec = getattr(core, "model_executor", None)
            if core_exec is not None and core_exec not in executors:
                executors.append(core_exec)

    for executor in executors:
        driver_worker = getattr(executor, "driver_worker", None)
        if driver_worker is None:
            continue
        candidates = (
            getattr(getattr(driver_worker, "worker", None), "model_runner", None),
            getattr(driver_worker, "model_runner", None),
        )
        for runner in candidates:
            if runner is None:
                continue
            model = getattr(runner, "model", None)
            if isinstance(model, nn.Module):
                return runner, model

    raise RuntimeError(
        "Could not locate vLLM's in-process model_runner and nn.Module. Ensure "
        f"{_INPROCESS_ENV_KEY}=0 and distributed_executor_backend='uni' are active."
    )


def _import_model_code(config: Any, *, trust_remote_code: bool = False) -> None:
    """Import concrete Transformers model modules before entering ``torch.device('meta')``.

    Lazy model imports inside a ``meta`` device context can trigger ``torch._dynamo`` setup
    on meta tensors and raise ``Tensor.item() cannot be called on meta tensors``.
    """
    import torch._dynamo  # noqa: F401
    from transformers import AutoModelForCausalLM, GenerationMixin  # noqa: F401

    if config is None:
        return
    mapping = getattr(AutoModelForCausalLM, "_model_mapping", None)
    if mapping is not None and type(config) in mapping:
        _ = mapping[type(config)]
        return
    if trust_remote_code and hasattr(config, "auto_map") and "AutoModelForCausalLM" in config.auto_map:
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        class_ref = config.auto_map["AutoModelForCausalLM"]
        repo_id = getattr(config, "_name_or_path", None)
        if "--" in class_ref:
            repo_id, class_ref = class_ref.split("--", 1)
        if repo_id:
            with contextlib.suppress(Exception):
                get_class_from_dynamic_module(class_ref, repo_id)


def _normalize_dtype(dtype: Any) -> tuple[Any, str]:
    import torch

    if isinstance(dtype, str):
        key = dtype.strip().lower()
        mapping = {
            "bfloat16": (torch.bfloat16, "bfloat16"),
            "bf16": (torch.bfloat16, "bfloat16"),
            "float16": (torch.float16, "float16"),
            "fp16": (torch.float16, "float16"),
            "half": (torch.float16, "float16"),
        }
        if key not in mapping:
            raise ActuatorRefusal(
                f"Shared-weight colocated vLLM requires bfloat16 or float16 weights, got {dtype!r}.",
                code="incompatible",
                facts={"dtype": dtype},
            )
        return mapping[key]
    if dtype == torch.bfloat16:
        return torch.bfloat16, "bfloat16"
    if dtype == torch.float16:
        return torch.float16, "float16"
    raise ActuatorRefusal(
        f"Shared-weight colocated vLLM requires bfloat16 or float16 weights, got {dtype!r}.",
        code="incompatible",
        facts={"dtype": str(dtype)},
    )


def _vllm_supported_kwargs(llm_cls: Any) -> set[str]:
    """Return known kwargs accepted by ``vllm.LLM`` and ``EngineArgs``."""
    supported: set[str] = set()
    try:
        supported.update(inspect.signature(llm_cls.__init__).parameters)
    except (TypeError, ValueError):
        pass
    try:
        from vllm.engine.arg_utils import EngineArgs

        if dataclasses.is_dataclass(EngineArgs):
            supported.update(f.name for f in dataclasses.fields(EngineArgs))
        else:
            supported.update(inspect.signature(EngineArgs.__init__).parameters)
    except Exception:  # noqa: BLE001
        pass
    return supported


def _make_alias_param(parameter: Any, tensor: Any, *, name: str) -> Any:
    """Wrap *tensor*'s CUDA storage in an ``nn.Parameter`` matching *parameter* with zero copy."""
    import torch
    from torch import nn

    data = tensor.data
    if tuple(data.shape) != tuple(parameter.shape) or data.dtype != parameter.dtype:
        raise RuntimeError(
            f"Shared vLLM weight mismatch for {name!r}: vLLM tensor is "
            f"{tuple(data.shape)} {data.dtype}, HF parameter expects "
            f"{tuple(parameter.shape)} {parameter.dtype}."
        )
    bound = torch.Tensor._make_subclass(nn.Parameter, data, bool(parameter.requires_grad))
    if int(bound.data_ptr()) != int(data.data_ptr()):
        raise RuntimeError(f"Shared vLLM binding for {name!r} copied storage instead of aliasing.")
    return bound


def _resolve_vocab_slice(hf_param: Any, vllm_tensor: Any, vllm_mod: Any, *, name: str) -> Any:
    """Narrow a 64-multiple padded ``VocabParallelEmbedding`` / ``ParallelLMHead`` weight."""
    data = vllm_tensor.data
    if tuple(data.shape) == tuple(hf_param.shape):
        return data
    if (
        data.ndim == hf_param.ndim
        and tuple(data.shape[1:]) == tuple(hf_param.shape[1:])
        and int(data.shape[0]) > int(hf_param.shape[0])
    ):
        org_vocab = getattr(vllm_mod, "org_vocab_size", None)
        if org_vocab is not None and int(org_vocab) == int(hf_param.shape[0]):
            return data.narrow(0, 0, int(hf_param.shape[0]))
    raise RuntimeError(
        f"Shared vLLM shape mismatch for {name!r}: vLLM tensor has shape "
        f"{tuple(data.shape)} (org_vocab_size={getattr(vllm_mod, 'org_vocab_size', None)!r}), "
        f"HF parameter expects {tuple(hf_param.shape)}."
    )


def _lookup_vllm_module(
    vllm_modules: Mapping[str, Any],
    parent_path: str,
    child_name: str,
) -> tuple[str, Any] | None:
    base = f"{parent_path}.{child_name}" if parent_path else child_name
    candidates = [base, f"language_model.{base}"]
    if base.startswith("language_model."):
        candidates.append(base.removeprefix("language_model."))
    for key in candidates:
        mod = vllm_modules.get(key)
        if mod is not None:
            return key, mod
    return None


def _unwrap_vllm_lora_layer(path: str, mod: Any) -> tuple[str, Any]:
    """Unwrap vLLM ``*WithLoRA`` wrappers so ``base_layer`` holds the underlying weights."""
    seen: set[int] = set()
    cur_path = path
    cur_mod = mod
    while cur_mod is not None and id(cur_mod) not in seen:
        seen.add(id(cur_mod))
        base_layer = getattr(cur_mod, "base_layer", None)
        if base_layer is None or base_layer is cur_mod:
            break
        cur_path = f"{cur_path}.base_layer" if cur_path else "base_layer"
        cur_mod = base_layer
    return cur_path, cur_mod


def _lookup_vllm_param(
    vllm_params: Mapping[str, Any],
    vllm_modules: Mapping[str, Any],
    full_name: str,
) -> tuple[str, Any, Any] | None:
    base_candidates = [full_name, f"language_model.{full_name}"]
    if full_name.startswith("language_model."):
        base_candidates.append(full_name.removeprefix("language_model."))
    candidates: list[str] = []
    for cand in base_candidates:
        candidates.append(cand)
        parent, sep, attr = cand.rpartition(".")
        if sep:
            candidates.append(f"{parent}.base_layer.{attr}")
    for key in candidates:
        param = vllm_params.get(key)
        if param is not None:
            parent_path, _, _ = key.rpartition(".")
            return key, param, vllm_modules.get(parent_path)
    return None


def _find_module_path(root: Any, target: Any) -> str | None:
    if target is None:
        return None
    for path, mod in root.named_modules():
        if mod is target:
            return path
    return None


def _materialize_meta_buffers(policy: Any, vllm_model: Any, target_device: Any) -> None:
    """Materialize every remaining ``meta`` buffer across all submodules on *target_device*."""
    import torch

    vllm_buffers = dict(vllm_model.named_buffers())
    policy_cfg = getattr(policy, "config", None)

    for mod_path, mod in list(policy.named_modules()):
        direct_meta = [
            (b_name, buf)
            for b_name, buf in mod.named_buffers(recurse=False)
            if buf is not None and buf.is_meta
        ]
        if not direct_meta:
            continue

        # 1. Reuse matching vLLM buffers when present.
        still_meta: list[tuple[str, Any]] = []
        for b_name, buf in direct_meta:
            full_bname = f"{mod_path}.{b_name}" if mod_path else b_name
            vbuf = vllm_buffers.get(full_bname)
            if vbuf is None:
                vbuf = vllm_buffers.get(f"language_model.{full_bname}")
            if (
                vbuf is not None
                and not vbuf.is_meta
                and tuple(vbuf.shape) == tuple(buf.shape)
                and vbuf.dtype == buf.dtype
            ):
                mod._buffers[b_name] = vbuf.detach().to(device=target_device)
            else:
                still_meta.append((b_name, buf))
        if not still_meta:
            continue

        # 2. Rebuild buffer-owning submodules (e.g. rotary_emb, rotary_emb_local) on device.
        rebuilt: Any = None
        mod_cls = type(mod)
        mod_cfg = getattr(mod, "config", None) or policy_cfg
        try:
            sig = inspect.signature(mod_cls.__init__)
            params = [
                p
                for name, p in sig.parameters.items()
                if name != "self"
                and p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                )
            ]
            required = [p for p in params if p.default is inspect.Parameter.empty]
        except (TypeError, ValueError):
            params, required = [], []

        with torch.device(target_device):
            if mod_cfg is not None and (
                any(p.name == "config" for p in params)
                or (len(required) == 1 and required[0].kind != inspect.Parameter.KEYWORD_ONLY)
            ):
                with contextlib.suppress(Exception):
                    rebuilt = mod_cls(mod_cfg)
            if rebuilt is None and not required:
                with contextlib.suppress(Exception):
                    rebuilt = mod_cls()

        if rebuilt is not None:
            has_meta_rebuilt = any(
                b is not None and b.is_meta for b in rebuilt.buffers()
            )
            if not has_meta_rebuilt:
                has_params = any(True for _ in mod.parameters())
                if not has_params and mod_path:
                    parent_path, _, child_attr = mod_path.rpartition(".")
                    parent = policy.get_submodule(parent_path) if parent_path else policy
                    setattr(parent, child_attr, rebuilt)
                    continue
                rebuilt_bufs = dict(rebuilt.named_buffers(recurse=False))
                for b_name, _ in still_meta:
                    rb = rebuilt_bufs.get(b_name)
                    if rb is not None and not rb.is_meta:
                        mod._buffers[b_name] = rb.to(device=target_device)


def bind_hf_to_vllm(
    policy: Any,
    vllm_model: Any,
) -> list[tuple[str, Any, Any]]:
    """Bind every parameter of *policy* directly onto *vllm_model*'s CUDA weights.

    Returns a list of alias probe specifications ``(hf_param_name, vllm_param_name, slice_spec)``
    covering 1:1 linears, QKV-narrowed projections, gate/up-narrowed projections, and 1D norms
    so :meth:`SharedVLLMHandle.check_alias` can validate live storage sharing at any point.
    """
    import torch

    with torch.no_grad():
        raw_packed = getattr(vllm_model, "packed_modules_mapping", None)
        if not raw_packed:
            raw_packed = getattr(
                getattr(vllm_model, "language_model", None), "packed_modules_mapping", None
            )
        packed_map: dict[str, tuple[str, ...]] = {}
        if isinstance(raw_packed, Mapping):
            for packed_name, sub_names in raw_packed.items():
                if isinstance(sub_names, (list, tuple)):
                    subs = tuple(str(s) for s in sub_names)
                else:
                    subs = (str(sub_names),)
                if subs:
                    packed_map[str(packed_name)] = subs

        vllm_modules = dict(vllm_model.named_modules())
        vllm_params = dict(vllm_model.named_parameters())
        policy_modules = dict(policy.named_modules())

        bound_params: set[str] = set()
        all_bindings: list[tuple[str, str, tuple[int, int] | None]] = []
        probes_by_kind: dict[str, tuple[str, str, tuple[int, int] | None]] = {}

        def _record_binding(
            hf_name: str,
            vllm_name: str,
            slice_spec: tuple[int, int] | None,
            *,
            probe_kind: str | None = None,
        ) -> None:
            spec = (hf_name, vllm_name, slice_spec)
            all_bindings.append(spec)
            if probe_kind is not None and probe_kind not in probes_by_kind:
                probes_by_kind[probe_kind] = spec

        # 1. Bind packed modules (len(subs) == 1 as 1:1 alias; len(subs) > 1 via narrow views).
        if packed_map:
            for parent_path, parent_mod in policy_modules.items():
                children = dict(parent_mod.named_children())
                if not children:
                    continue
                for packed_name, subs in packed_map.items():
                    if not all(sub in children for sub in subs):
                        continue
                    found = _lookup_vllm_module(vllm_modules, parent_path, packed_name)
                    if found is None:
                        continue
                    vllm_packed_path, vllm_packed_mod = _unwrap_vllm_lora_layer(*found)

                    if len(subs) == 1:
                        sub = subs[0]
                        hf_child = children[sub]
                        for attr, hf_param in list(hf_child.named_parameters(recurse=False)):
                            hf_full = (
                                f"{parent_path}.{sub}.{attr}" if parent_path else f"{sub}.{attr}"
                            )
                            if hf_full in bound_params:
                                continue
                            v_param = getattr(vllm_packed_mod, attr, None)
                            if v_param is None:
                                raise RuntimeError(
                                    f"Shared vLLM module {vllm_packed_path!r} is missing "
                                    f"parameter {attr!r} needed for {hf_full!r}."
                                )
                            v_full = f"{vllm_packed_path}.{attr}"
                            bound = _make_alias_param(hf_param, v_param, name=hf_full)
                            setattr(hf_child, attr, bound)
                            bound_params.add(hf_full)
                            _record_binding(
                                hf_full,
                                v_full,
                                None,
                                probe_kind="linear_1to1"
                                if (attr == "weight" and bound.ndim >= 2)
                                else None,
                            )
                        continue

                    # Multi-projection packed tensor (e.g. qkv_proj, gate_up_proj).
                    for attr, v_param in list(vllm_packed_mod.named_parameters(recurse=False)):
                        hf_sub_params = [
                            getattr(children[sub], attr, None) for sub in subs
                        ]
                        if all(p is None for p in hf_sub_params):
                            continue
                        if any(p is None for p in hf_sub_params):
                            missing = [
                                s for s, p in zip(subs, hf_sub_params, strict=True) if p is None
                            ]
                            raise RuntimeError(
                                f"Partial {attr!r} presence across packed sub-modules {subs} "
                                f"under {parent_path!r} (missing on {missing})."
                            )
                        fused = v_param.data
                        expected_rows = sum(int(p.shape[0]) for p in hf_sub_params)
                        if int(fused.shape[0]) != expected_rows:
                            raise RuntimeError(
                                f"Packed vLLM tensor {vllm_packed_path}.{attr} has "
                                f"{int(fused.shape[0])} rows, expected {expected_rows} across "
                                f"{subs} under {parent_path!r}."
                            )
                        v_full = f"{vllm_packed_path}.{attr}"
                        offset = 0
                        for idx, (sub, hf_param) in enumerate(
                            zip(subs, hf_sub_params, strict=True)
                        ):
                            rows = int(hf_param.shape[0])
                            if tuple(fused.shape[1:]) != tuple(hf_param.shape[1:]) or fused.dtype != hf_param.dtype:
                                raise RuntimeError(
                                    f"Packed vLLM tensor {v_full!r} ({tuple(fused.shape)} "
                                    f"{fused.dtype}) does not match {parent_path}.{sub}.{attr} "
                                    f"({tuple(hf_param.shape)} {hf_param.dtype})."
                                )
                            hf_full = (
                                f"{parent_path}.{sub}.{attr}" if parent_path else f"{sub}.{attr}"
                            )
                            view = fused.narrow(0, offset, rows)
                            bound = _make_alias_param(hf_param, view, name=hf_full)
                            setattr(children[sub], attr, bound)
                            bound_params.add(hf_full)
                            probe_key: str | None = None
                            if attr == "weight" and bound.ndim >= 2:
                                low_packed = packed_name.lower()
                                if "qkv" in low_packed:
                                    probe_key = "qkv_narrow" if idx == 0 else "qkv_narrow_offset"
                                elif "gate" in low_packed or "up" in low_packed:
                                    probe_key = (
                                        "gate_up_narrow" if idx == 0 else "gate_up_narrow_offset"
                                    )
                                else:
                                    probe_key = f"packed_{packed_name}_{idx}"
                            _record_binding(
                                hf_full, v_full, (offset, rows), probe_kind=probe_key
                            )
                            offset += rows

        # 2. Identify input/output embeddings for tied weights & Gemma-style omitted lm_head.
        input_emb = policy.get_input_embeddings() if hasattr(policy, "get_input_embeddings") else None
        output_emb = (
            policy.get_output_embeddings() if hasattr(policy, "get_output_embeddings") else None
        )
        input_emb_path = _find_module_path(policy, input_emb)
        output_emb_path = _find_module_path(policy, output_emb)
        input_weight_name = f"{input_emb_path}.weight" if input_emb_path else None
        output_weight_name = f"{output_emb_path}.weight" if output_emb_path else None
        tied = bool(getattr(getattr(policy, "config", None), "tie_word_embeddings", False))

        if input_emb is not None and input_weight_name is not None and input_weight_name not in bound_params:
            found_emb = _lookup_vllm_param(vllm_params, vllm_modules, input_weight_name)
            if found_emb is None:
                raise RuntimeError(
                    f"Shared vLLM binding could not find input embedding {input_weight_name!r} "
                    f"in vLLM model {type(vllm_model).__name__}."
                )
            v_emb_name, v_emb_param, v_emb_mod = found_emb
            emb_slice = _resolve_vocab_slice(
                input_emb.weight, v_emb_param, v_emb_mod, name=input_weight_name
            )
            input_emb.weight = _make_alias_param(input_emb.weight, emb_slice, name=input_weight_name)
            bound_params.add(input_weight_name)
            slice_spec = (
                (0, int(input_emb.weight.shape[0]))
                if int(v_emb_param.data.shape[0]) != int(input_emb.weight.shape[0])
                else None
            )
            _record_binding(input_weight_name, v_emb_name, slice_spec, probe_kind="embed")

        if (
            output_emb is not None
            and output_weight_name is not None
            and output_weight_name not in bound_params
        ):
            found_head = _lookup_vllm_param(vllm_params, vllm_modules, output_weight_name)
            if tied:
                if input_emb is None or input_weight_name not in bound_params:
                    raise RuntimeError(
                        f"Shared vLLM binding cannot tie {output_weight_name!r}: input "
                        "embedding weight is missing."
                    )
                if found_head is not None:
                    _, v_head_param, _ = found_head
                    head_ptr = int(v_head_param.data.untyped_storage().data_ptr())
                    emb_ptr = int(input_emb.weight.untyped_storage().data_ptr())
                    if head_ptr != emb_ptr:
                        raise RuntimeError(
                            f"tie_word_embeddings=True but vLLM {output_weight_name!r} does "
                            "not share storage with input embeddings."
                        )
                output_emb.weight = input_emb.weight
                bound_params.add(output_weight_name)
                if input_weight_name in bound_params and "embed" in probes_by_kind:
                    _, v_emb_name_tied, emb_slice_spec = probes_by_kind["embed"]
                    _record_binding(output_weight_name, v_emb_name_tied, emb_slice_spec)
            elif found_head is None:
                raise RuntimeError(
                    f"Shared vLLM binding could not find untied output head "
                    f"{output_weight_name!r} in vLLM model {type(vllm_model).__name__}."
                )
            else:
                v_head_name, v_head_param, v_head_mod = found_head
                head_slice = _resolve_vocab_slice(
                    output_emb.weight, v_head_param, v_head_mod, name=output_weight_name
                )
                output_emb.weight = _make_alias_param(
                    output_emb.weight, head_slice, name=output_weight_name
                )
                bound_params.add(output_weight_name)
                head_slice_spec = (
                    (0, int(output_emb.weight.shape[0]))
                    if int(v_head_param.data.shape[0]) != int(output_emb.weight.shape[0])
                    else None
                )
                _record_binding(output_weight_name, v_head_name, head_slice_spec)

        # 3. Bind all remaining parameters 1:1.
        for full_name, hf_param in list(policy.named_parameters()):
            if full_name in bound_params:
                continue
            found = _lookup_vllm_param(vllm_params, vllm_modules, full_name)
            if found is None:
                raise RuntimeError(
                    f"Shared vLLM binding failed: HF parameter {full_name!r} has no matching "
                    f"weight in vLLM model {type(vllm_model).__name__}."
                )
            v_name, v_param, v_mod = found
            target_tensor = _resolve_vocab_slice(hf_param, v_param, v_mod, name=full_name)
            bound = _make_alias_param(hf_param, target_tensor, name=full_name)
            parent_path, _, attr = full_name.rpartition(".")
            parent = policy.get_submodule(parent_path) if parent_path else policy
            setattr(parent, attr, bound)
            bound_params.add(full_name)

            slice_spec_1to1 = (
                (0, int(bound.shape[0]))
                if int(v_param.data.shape[0]) != int(bound.shape[0])
                else None
            )
            probe_kind_1to1: str | None = None
            if bound.ndim >= 2 and full_name not in (input_weight_name, output_weight_name):
                probe_kind_1to1 = "linear_1to1"
            elif bound.ndim == 1 and "norm" in full_name.lower():
                probe_kind_1to1 = "norm"
            _record_binding(full_name, v_name, slice_spec_1to1, probe_kind=probe_kind_1to1)

        if "norm" not in probes_by_kind:
            for full_name, hf_param in policy.named_parameters():
                if hf_param.ndim == 1:
                    found = _lookup_vllm_param(vllm_params, vllm_modules, full_name)
                    if found is not None:
                        probes_by_kind["norm"] = (full_name, found[0], None)
                        break

        # 4. Materialize every remaining meta buffer (rotary_emb, rotary_emb_local, masks, etc.).
        first_param = next(policy.parameters(), None)
        if first_param is None:
            raise RuntimeError("Policy has no parameters to bind to shared vLLM.")
        target_device = first_param.device
        _materialize_meta_buffers(policy, vllm_model, target_device)

        # 5. Hard post-binding invariants: zero meta tensors and 100% storage containment.
        meta_params = [name for name, p in policy.named_parameters() if p.is_meta]
        meta_bufs = [name for name, b in policy.named_buffers() if b is not None and b.is_meta]
        if meta_params or meta_bufs:
            raise RuntimeError(
                "Shared vLLM binding left meta tensors behind: "
                f"params={meta_params[:8]}, buffers={meta_bufs[:8]}."
            )

        vllm_storage_ptrs = {
            int(p.data.untyped_storage().data_ptr()) for p in vllm_model.parameters()
        }
        unbound = [
            name
            for name, p in policy.named_parameters()
            if int(p.untyped_storage().data_ptr()) not in vllm_storage_ptrs
        ]
        if unbound:
            raise RuntimeError(
                "Shared vLLM binding left parameters outside vLLM storage: "
                f"{unbound[:8]}."
            )

        ordered_kinds = (
            "linear_1to1",
            "qkv_narrow",
            "qkv_narrow_offset",
            "gate_up_narrow",
            "gate_up_narrow_offset",
            "norm",
            "embed",
        )
        probe_set: set[tuple[str, Any, Any]] = set()
        ordered_bindings: list[tuple[str, Any, Any]] = []
        for k in ordered_kinds:
            if k in probes_by_kind:
                spec = probes_by_kind[k]
                if spec not in probe_set:
                    probe_set.add(spec)
                    ordered_bindings.append(spec)
        for k, spec in probes_by_kind.items():
            if k not in ordered_kinds and spec not in probe_set:
                probe_set.add(spec)
                ordered_bindings.append(spec)
        for spec in all_bindings:
            if spec not in probe_set:
                probe_set.add(spec)
                ordered_bindings.append(spec)
        if not ordered_bindings:
            raise RuntimeError("Shared vLLM binding produced zero alias probes.")
        return ordered_bindings


def _resolve_hf_param(policy_params: Mapping[str, Any], hf_name: str) -> Any | None:
    """Resolve an unadapted HF parameter name across plain, PEFT ``base_layer``, and compiled layouts."""
    parent, sep, attr = hf_name.rpartition(".")
    candidates = [hf_name]
    if sep:
        candidates.append(f"{parent}.base_layer.{attr}")
    candidates.append(f"base_model.model.{hf_name}")
    if sep:
        candidates.append(f"base_model.model.{parent}.base_layer.{attr}")
    candidates.append(f"base_model.{hf_name}")
    if sep:
        candidates.append(f"base_model.{parent}.base_layer.{attr}")
    for key in candidates:
        if key in policy_params:
            return policy_params[key]
    for param_name, param in policy_params.items():
        cleaned = param_name.replace("._orig_mod.", ".").removeprefix("_orig_mod.")
        if cleaned in candidates:
            return param
    return None


def _resolve_active_adapter_name(peft_model: Any) -> str:
    """Return the single active PEFT adapter name on *peft_model*."""
    peft_cfgs = getattr(peft_model, "peft_config", None)
    if not isinstance(peft_cfgs, Mapping) or not peft_cfgs:
        raise RuntimeError(
            f"Shared-weight LoRA sync expected a PEFT model with peft_config, got "
            f"{type(peft_model).__name__}."
        )
    active = getattr(peft_model, "active_adapter", None)
    if isinstance(active, (list, tuple)):
        if len(active) != 1:
            raise RuntimeError(
                f"Shared-weight LoRA sync requires exactly 1 active adapter, got {list(active)!r}."
            )
        active = active[0]
    if isinstance(active, str) and active in peft_cfgs:
        return active
    if len(peft_cfgs) == 1:
        return str(next(iter(peft_cfgs)))
    if "default" in peft_cfgs:
        return "default"
    raise RuntimeError(
        f"Could not determine active PEFT adapter from active_adapter={active!r} and "
        f"peft_config keys={list(peft_cfgs)!r}."
    )


def _clean_module_path(path: str) -> str:
    parts = [segment for segment in path.split(".") if segment and segment != "_orig_mod"]
    return ".".join(parts)


def _adapter_container_has(container: Any, key: str, container_types: tuple[type, ...]) -> bool:
    return isinstance(container, container_types) and key in container


def _adapter_container_get(
    container: Any,
    key: str,
    container_types: tuple[type, ...],
    default: Any = None,
) -> Any:
    if isinstance(container, container_types) and key in container:
        return container[key]
    return default


def validate_shared_vllm_peft_model(
    model: Any,
    *,
    handle: SharedVLLMHandle | None = None,
) -> None:
    """Validate a live attached PEFT model against zero-copy shared vLLM adapter restrictions."""
    resolved = handle or get_shared_vllm_handle(model)
    if resolved is None:
        return
    peft_model = _unwrap_compiled_or_ddp(model)
    if not hasattr(peft_model, "peft_config"):
        return
    if not resolved.lora_enabled:
        raise ActuatorRefusal(
            "A PEFT LoRA adapter was attached to a shared-weight vLLM model whose vLLM engine "
            "was started without enable_lora=True. Set training.vllm_weight_sharing: sleep or "
            "ensure the adapter configuration is declared before model load.",
            code="incompatible",
            remedies=({"set": {"vllm_weight_sharing": "sleep"}},),
        )

    from actuator.recipes.optimizers import lora_shared_vllm_ineligible_reasons

    active_adapter = _resolve_active_adapter_name(peft_model)
    peft_cfg = peft_model.peft_config[active_adapter]
    reasons = lora_shared_vllm_ineligible_reasons(peft_cfg)
    if reasons:
        raise ActuatorRefusal(
            "Attached PEFT adapter is incompatible with zero-copy shared-weight vLLM "
            f"({'; '.join(reasons)}). Remove the unsupported option or set "
            "training.vllm_weight_sharing: sleep.",
            code="incompatible",
            facts={"active_adapter": active_adapter, "ineligible_reasons": reasons},
            remedies=({"set": {"vllm_weight_sharing": "sleep"}},),
        )

    raw_r = getattr(peft_cfg, "r", None)
    allocated_max = None
    if isinstance(resolved.lora_config, Mapping):
        allocated_max = resolved.lora_config.get("max_lora_rank")
    lora_manager = getattr(resolved.runner, "lora_manager", None)
    vllm_lora_cfg = getattr(lora_manager, "lora_config", None)
    engine_max = getattr(vllm_lora_cfg, "max_lora_rank", None)
    if isinstance(engine_max, int) and engine_max > 0:
        allocated_max = engine_max if allocated_max is None else min(int(allocated_max), engine_max)

    if (
        isinstance(raw_r, int)
        and not isinstance(raw_r, bool)
        and isinstance(allocated_max, int)
        and raw_r > allocated_max
    ):
        raise ActuatorRefusal(
            f"Attached PEFT adapter rank r={raw_r} exceeds the shared vLLM engine's allocated "
            f"max_lora_rank={allocated_max}. Increase lora.r, align the adapter rank, or set "
            "training.vllm_weight_sharing: sleep.",
            code="incompatible",
            facts={"adapter_r": raw_r, "allocated_max_lora_rank": allocated_max},
            remedies=({"set": {"vllm_weight_sharing": "sleep"}},),
        )


def _extract_active_lora_tensors(
    peft_model: Any,
    active_adapter: str,
    *,
    device: Any,
    dtype: Any,
) -> dict[str, Any]:
    """Extract the active adapter's LoRA tensors directly on GPU (cloned, zero CPU round-trip).

    Keys follow standard PEFT ``base_model.model.<path>.lora_A.weight`` / ``lora_B.weight``
    (and ``lora_embedding_A`` / ``lora_embedding_B`` when present), compatible with vLLM's
    ``parse_fine_tuned_lora_name``. Handles PEFT's ``nn.ModuleDict`` and ``nn.ParameterDict``
    containers (neither of which subclasses ``collections.abc.Mapping``) as well as plain
    mappings. Tensors are cloned on GPU because vLLM's ``LoRALayerWeights.optimize()`` scales
    ``lora_b`` in-place when ``scaling != 1``.
    """
    import torch
    from torch import nn

    container_types: tuple[type, ...] = (Mapping, nn.ModuleDict, nn.ParameterDict)
    base_model = (
        peft_model.get_base_model()
        if callable(getattr(peft_model, "get_base_model", None))
        else peft_model
    )
    tensors: dict[str, Any] = {}
    with torch.no_grad():
        for mod_path, mod in base_model.named_modules():
            mts_map = getattr(mod, "modules_to_save", None)
            if _adapter_container_has(mts_map, active_adapter, container_types):
                raise ActuatorRefusal(
                    f"Shared-weight LoRA module {mod_path!r} uses modules_to_save for "
                    f"adapter {active_adapter!r}, which vLLM LoRA does not support.",
                    code="incompatible",
                    facts={"module": mod_path, "active_adapter": active_adapter},
                    remedies=({"set": {"vllm_weight_sharing": "sleep"}},),
                )

            lora_a_map = getattr(mod, "lora_A", None)
            lora_b_map = getattr(mod, "lora_B", None)
            has_a = _adapter_container_has(lora_a_map, active_adapter, container_types)
            has_b = _adapter_container_has(lora_b_map, active_adapter, container_types)
            if has_a != has_b:
                raise RuntimeError(
                    f"Shared-weight LoRA layer {mod_path!r} has an incomplete adapter pair for "
                    f"{active_adapter!r} (lora_A={has_a}, lora_B={has_b})."
                )
            if has_a and has_b:
                if getattr(mod, "merged", False):
                    raise RuntimeError(
                        f"Shared-weight LoRA layer {mod_path!r} is already merged into base "
                        "weights; refusing to double-apply adapter in vLLM."
                    )
                if (
                    _adapter_container_get(
                        getattr(mod, "lora_variant", None), active_adapter, container_types
                    )
                    is not None
                    or _adapter_container_get(
                        getattr(mod, "lora_magnitude_vector", None),
                        active_adapter,
                        container_types,
                    )
                    is not None
                ):
                    raise ActuatorRefusal(
                        f"Shared-weight LoRA layer {mod_path!r} uses an unsupported LoRA variant "
                        "(such as DoRA).",
                        code="incompatible",
                        remedies=({"set": {"vllm_weight_sharing": "sleep"}},),
                    )
                if _adapter_container_get(
                    getattr(mod, "lora_bias", None), active_adapter, container_types, False
                ):
                    raise ActuatorRefusal(
                        f"Shared-weight LoRA layer {mod_path!r} has adapter bias enabled, which "
                        "colocated vLLM does not support.",
                        code="incompatible",
                        remedies=({"set": {"use_vllm": False}},),
                    )
                if getattr(mod, "fan_in_fan_out", False):
                    raise ActuatorRefusal(
                        f"Shared-weight LoRA layer {mod_path!r} uses fan_in_fan_out=True, which "
                        "is unsupported by zero-copy vLLM LoRA sync.",
                        code="incompatible",
                        remedies=({"set": {"vllm_weight_sharing": "sleep"}},),
                    )
                a_mod = lora_a_map[active_adapter]
                b_mod = lora_b_map[active_adapter]
                if (
                    getattr(a_mod, "bias", None) is not None
                    or getattr(b_mod, "bias", None) is not None
                ):
                    raise ActuatorRefusal(
                        f"Shared-weight LoRA layer {mod_path!r} has non-empty adapter bias "
                        "parameters, which vLLM LoRA does not support.",
                        code="incompatible",
                        remedies=({"set": {"vllm_weight_sharing": "sleep"}},),
                    )
                a_weight = getattr(a_mod, "weight", a_mod)
                b_weight = getattr(b_mod, "weight", b_mod)
                if not isinstance(a_weight, torch.Tensor) or not isinstance(
                    b_weight, torch.Tensor
                ):
                    raise RuntimeError(
                        f"Shared-weight LoRA layer {mod_path!r} returned non-tensor adapter "
                        f"weights ({type(a_weight).__name__}, {type(b_weight).__name__})."
                    )
                clean_path = _clean_module_path(mod_path)
                prefix = f"base_model.model.{clean_path}" if clean_path else "base_model.model"
                tensors[f"{prefix}.lora_A.weight"] = (
                    a_weight.detach()
                    .to(device=device, dtype=dtype, copy=True)
                    .contiguous()
                )
                tensors[f"{prefix}.lora_B.weight"] = (
                    b_weight.detach()
                    .to(device=device, dtype=dtype, copy=True)
                    .contiguous()
                )

            emb_a_map = getattr(mod, "lora_embedding_A", None)
            emb_b_map = getattr(mod, "lora_embedding_B", None)
            has_emb_a = _adapter_container_has(emb_a_map, active_adapter, container_types)
            has_emb_b = _adapter_container_has(emb_b_map, active_adapter, container_types)
            if has_emb_a != has_emb_b:
                raise RuntimeError(
                    f"Shared-weight embedding LoRA layer {mod_path!r} has an incomplete adapter "
                    f"pair for {active_adapter!r} "
                    f"(lora_embedding_A={has_emb_a}, lora_embedding_B={has_emb_b})."
                )
            if has_emb_a and has_emb_b:
                if getattr(mod, "merged", False):
                    raise RuntimeError(
                        f"Shared-weight embedding LoRA layer {mod_path!r} is already merged."
                    )
                if (
                    _adapter_container_get(
                        getattr(mod, "lora_variant", None), active_adapter, container_types
                    )
                    is not None
                ):
                    raise ActuatorRefusal(
                        f"Shared-weight embedding LoRA layer {mod_path!r} uses an unsupported "
                        "LoRA variant.",
                        code="incompatible",
                        remedies=({"set": {"vllm_weight_sharing": "sleep"}},),
                    )
                emb_a = emb_a_map[active_adapter]
                emb_b = emb_b_map[active_adapter]
                if not isinstance(emb_a, torch.Tensor) or not isinstance(emb_b, torch.Tensor):
                    raise RuntimeError(
                        f"Shared-weight embedding LoRA layer {mod_path!r} returned non-tensor "
                        f"weights ({type(emb_a).__name__}, {type(emb_b).__name__})."
                    )
                clean_path = _clean_module_path(mod_path)
                prefix = f"base_model.model.{clean_path}" if clean_path else "base_model.model"
                tensors[f"{prefix}.lora_embedding_A"] = (
                    emb_a.detach()
                    .to(device=device, dtype=dtype, copy=True)
                    .contiguous()
                )
                tensors[f"{prefix}.lora_embedding_B"] = (
                    emb_b.detach()
                    .to(device=device, dtype=dtype, copy=True)
                    .contiguous()
                )

    if not tensors:
        raise RuntimeError(
            f"Shared-weight LoRA sync extracted 0 adapter tensors for active adapter "
            f"{active_adapter!r} from {type(peft_model).__name__}."
        )
    return tensors


class SharedVLLMHandle:
    """Manages an in-process vLLM engine whose CUDA weights are aliased by the HF policy."""

    def __init__(
        self,
        *,
        llm: Any,
        runner: Any,
        rollout_model: Any,
        policy_ref: Any,
        gpu_memory_utilization: float,
        vram_limit_bytes: int | None,
        alias_probes: list[tuple[str, Any, Any]],
        lora_enabled: bool = False,
        lora_config: Any = None,
    ) -> None:
        self.llm = llm
        self.runner = runner
        self.rollout_model = rollout_model
        self.policy_ref = policy_ref
        self.released: bool = False
        self._kv: list[tuple[Any, int]] = []
        self.gpu_memory_utilization: float = float(gpu_memory_utilization)
        self.vram_limit_bytes: int | None = vram_limit_bytes
        self.alias_probes: list[tuple[str, Any, Any]] = list(alias_probes)
        self.last_released_bytes: int = 0
        self.lora_enabled: bool = bool(lora_enabled)
        self.lora_config: Any = lora_config
        self._active_lora_id: int | None = None
        self._next_lora_id: int = 1
        self._active_lora_request: Any = None
        self.lora_sync_count: int = 0

    @property
    def active_lora_request(self) -> Any:
        """Current in-memory vLLM ``LoRARequest`` when ``lora_enabled=True``, else ``None``."""
        return self._active_lora_request

    def _resolve_policy(self, policy: Any | None) -> Any:
        if policy is not None:
            return _unwrap_policy(policy)
        if callable(self.policy_ref):
            resolved = self.policy_ref()
            if resolved is not None:
                return _unwrap_policy(resolved)
        if self.policy_ref is not None and not callable(self.policy_ref):
            return _unwrap_policy(self.policy_ref)
        raise RuntimeError("SharedVLLMHandle has no live policy reference for alias verification.")

    def check_alias(self, policy: Any | None = None) -> None:
        """Verify in-place policy mutations propagate identically into vLLM's backing tensors."""
        import torch

        if self.rollout_model is None:
            raise RuntimeError("Cannot check weight alias on a closed SharedVLLMHandle.")
        if not self.alias_probes:
            raise RuntimeError("SharedVLLMHandle has no alias probes configured.")

        live_policy = self._resolve_policy(policy)
        policy_params = dict(live_policy.named_parameters(remove_duplicate=False))
        cleaned_policy_params: dict[str, Any] = {}
        for pname, pval in policy_params.items():
            cleaned = pname.replace("._orig_mod.", ".").removeprefix("_orig_mod.")
            cleaned_policy_params.setdefault(cleaned, pval)
        vllm_params = dict(self.rollout_model.named_parameters(remove_duplicate=False))

        mutation_probe_limit = min(8, len(self.alias_probes))
        with torch.no_grad():
            for probe_idx, (hf_name, vllm_name, slice_spec) in enumerate(self.alias_probes):
                trainer_param = _resolve_hf_param(cleaned_policy_params, hf_name)
                if trainer_param is None:
                    raise RuntimeError(
                        f"Shared vLLM alias check failed: policy parameter {hf_name!r} disappeared."
                    )
                if vllm_name not in vllm_params:
                    raise RuntimeError(
                        f"Shared vLLM alias check failed: vLLM parameter {vllm_name!r} disappeared."
                    )
                vllm_tensor = vllm_params[vllm_name].data
                if slice_spec is not None:
                    row_offset, row_count = slice_spec
                    rollout_view = vllm_tensor.narrow(0, int(row_offset), int(row_count))
                else:
                    rollout_view = vllm_tensor

                if int(trainer_param.data_ptr()) != int(rollout_view.data_ptr()):
                    raise RuntimeError(
                        f"Shared vLLM alias broken for {hf_name!r}: data_ptr "
                        f"{trainer_param.data_ptr()} != vLLM {rollout_view.data_ptr()}."
                    )
                if (
                    tuple(trainer_param.shape) != tuple(rollout_view.shape)
                    or trainer_param.dtype != rollout_view.dtype
                ):
                    raise RuntimeError(
                        f"Shared vLLM alias metadata mismatch for {hf_name!r}: "
                        f"policy=({tuple(trainer_param.shape)}, {trainer_param.dtype}) != "
                        f"vLLM=({tuple(rollout_view.shape)}, {rollout_view.dtype})."
                    )

                if probe_idx >= mutation_probe_limit:
                    continue

                idx: tuple[int, ...] = (0,) * max(1, int(trainer_param.ndim))
                saved = trainer_param[idx].clone()
                try:
                    trainer_param[idx] += 1.0
                    expected = trainer_param[idx].clone()
                    moved = bool(expected != saved) and bool(rollout_view[idx] == expected)
                finally:
                    trainer_param[idx] = saved
                restored = bool(rollout_view[idx] == saved)
                if not moved or not restored:
                    raise RuntimeError(
                        f"Shared vLLM round-trip alias probe failed on {hf_name!r} -> {vllm_name!r} "
                        f"(moved={moved}, restored={restored})."
                    )

    def sync_lora_weights(self, policy: Any) -> Any:
        """Inject live GPU LoRA weights from *policy* directly into vLLM's adapter manager."""
        import torch

        if not self.lora_enabled:
            raise RuntimeError(
                "sync_lora_weights() called on a SharedVLLMHandle without lora_enabled=True."
            )
        if self.llm is None or self.runner is None or self.rollout_model is None:
            raise RuntimeError("Cannot sync LoRA weights on a closed SharedVLLMHandle.")

        try:
            from vllm.lora.lora_model import LoRAModel
        except ImportError:
            from vllm.lora.models import LoRAModel  # type: ignore[no-redef]
        from vllm.lora.peft_helper import PEFTHelper
        from vllm.lora.request import LoRARequest

        lora_manager = getattr(self.runner, "lora_manager", None)
        adapter_manager = getattr(lora_manager, "_adapter_manager", None)
        if lora_manager is None or adapter_manager is None:
            raise RuntimeError(
                "Shared-weight vLLM runner has no active lora_manager._adapter_manager. "
                "Ensure vLLM started with enable_lora=True."
            )

        peft_model = _unwrap_compiled_or_ddp(policy)
        validate_shared_vllm_peft_model(peft_model, handle=self)
        active_adapter = _resolve_active_adapter_name(peft_model)
        peft_cfg = peft_model.peft_config[active_adapter]

        vllm_lora_cfg = getattr(lora_manager, "lora_config", None)
        first_param = next(self.rollout_model.parameters(), None)
        target_device = first_param.device if first_param is not None else torch.device("cuda")
        raw_vllm_dtype = getattr(vllm_lora_cfg, "lora_dtype", None)
        if isinstance(raw_vllm_dtype, torch.dtype):
            target_dtype = raw_vllm_dtype
        elif isinstance(raw_vllm_dtype, str) and raw_vllm_dtype in ("bfloat16", "float16"):
            target_dtype = getattr(torch, raw_vllm_dtype)
        elif first_param is not None:
            target_dtype = first_param.dtype
        else:
            target_dtype = torch.bfloat16

        tensors = _extract_active_lora_tensors(
            peft_model,
            active_adapter,
            device=target_device,
            dtype=target_dtype,
        )

        raw_r = int(getattr(peft_cfg, "r"))
        raw_alpha = getattr(peft_cfg, "lora_alpha", raw_r)
        alpha_float = float(raw_r if raw_alpha is None else raw_alpha)
        lora_alpha: int | float = int(alpha_float) if alpha_float.is_integer() else alpha_float
        raw_targets = getattr(peft_cfg, "target_modules", "all-linear")
        if isinstance(raw_targets, str):
            target_modules: str | list[str] = raw_targets
        elif raw_targets is None:
            target_modules = "all-linear"
        else:
            target_modules = [str(item) for item in raw_targets]

        modules_to_save = getattr(peft_cfg, "modules_to_save", None)
        helper_dict: dict[str, Any] = {
            "r": raw_r,
            "lora_alpha": lora_alpha,
            "target_modules": target_modules,
            "bias": str(getattr(peft_cfg, "bias", "none") or "none"),
            "modules_to_save": list(modules_to_save) if modules_to_save else None,
            "use_rslora": bool(getattr(peft_cfg, "use_rslora", False)),
            "use_dora": bool(getattr(peft_cfg, "use_dora", False)),
            "vllm_max_position_embeddings": getattr(
                lora_manager, "max_position_embeddings", None
            ),
        }
        peft_helper = PEFTHelper.from_dict(helper_dict)
        if vllm_lora_cfg is not None:
            peft_helper.validate_legal(vllm_lora_cfg)

        vllm_model = getattr(adapter_manager, "model", None) or self.rollout_model
        hf_to_vllm_mapper = getattr(vllm_model, "hf_to_vllm_mapper", None)
        if hf_to_vllm_mapper is not None and callable(
            getattr(hf_to_vllm_mapper, "get_rename_mapper", None)
        ):
            hf_to_vllm_mapper = hf_to_vllm_mapper.get_rename_mapper()
        vocab_size = getattr(lora_manager, "vocab_size", None) or getattr(
            getattr(peft_model, "config", None), "vocab_size", None
        )
        skip_prefixes = getattr(vllm_model, "lora_skip_prefixes", None)

        next_id = self._next_lora_id
        from_tensors_kwargs: dict[str, Any] = {
            "lora_model_id": next_id,
            "tensors": tensors,
            "peft_helper": peft_helper,
            "device": str(target_device),
            "dtype": target_dtype,
            "model_vocab_size": vocab_size,
            "weights_mapper": hf_to_vllm_mapper,
        }
        try:
            ft_params = inspect.signature(LoRAModel.from_lora_tensors).parameters
        except (TypeError, ValueError):
            ft_params = {}
        if "skip_prefixes" in ft_params and skip_prefixes is not None:
            from_tensors_kwargs["skip_prefixes"] = skip_prefixes

        lora_model = LoRAModel.from_lora_tensors(**from_tensors_kwargs)
        raw_loras = getattr(lora_model, "loras", None) or {}
        raw_embs = getattr(lora_model, "embeddings", None) or {}
        lora_names: set[str] = {str(k) for k in raw_loras}
        emb_names: set[str] = {str(k) for k in raw_embs}
        all_parsed_names: set[str] = lora_names | emb_names
        if not all_parsed_names:
            raise RuntimeError(
                f"LoRAModel.from_lora_tensors() produced 0 LoRA layers from {len(tensors)} "
                "extracted tensors."
            )
        expected_pairs = len(tensors) // 2
        if len(all_parsed_names) < expected_pairs:
            raise ActuatorRefusal(
                "Shared-weight vLLM LoRA parser dropped trained adapter module(s): "
                f"extracted {expected_pairs} module pair(s) from the trainer, but vLLM "
                f"parsed only {len(all_parsed_names)}. Restrict lora.targets or switch to "
                "training.vllm_weight_sharing: sleep.",
                code="incompatible",
                facts={
                    "extracted_pairs": expected_pairs,
                    "parsed_modules": len(all_parsed_names),
                },
                remedies=({"set": {"vllm_weight_sharing": "sleep"}},),
            )

        prev_id = self._active_lora_id
        if prev_id is not None:
            adapter_manager.remove_adapter(prev_id)
            self._active_lora_id = None
            self._active_lora_request = None

        capacity = getattr(adapter_manager, "capacity", None)
        if (
            capacity is not None
            and len(adapter_manager) >= int(capacity)
            and callable(getattr(adapter_manager, "remove_oldest_adapter", None))
        ):
            adapter_manager.remove_oldest_adapter()

        added = adapter_manager.add_adapter(lora_model)
        if not added:
            raise RuntimeError(
                f"vLLM adapter_manager.add_adapter() returned False for lora_id={next_id}."
            )

        vllm_lora_modules = getattr(adapter_manager, "modules", None)
        vllm_emb_modules = getattr(adapter_manager, "embeddings_modules", None)
        get_layer_weights = getattr(adapter_manager, "_get_lora_layer_weights", None)
        if vllm_lora_modules is None or not hasattr(vllm_lora_modules, "keys"):
            adapter_manager.remove_adapter(next_id)
            raise RuntimeError(
                "Shared-weight vLLM adapter_manager has no inspectable .modules registry; "
                "cannot verify full LoRA target coverage."
            )

        packed_modules = getattr(adapter_manager, "packed_modules", None)
        packed_mapping = getattr(adapter_manager, "packed_modules_mapping", None)
        if not isinstance(packed_mapping, Mapping):
            packed_mapping = getattr(vllm_model, "packed_modules_mapping", None)

        covered: set[str] = set()
        for mod_name_raw in vllm_lora_modules:
            mod_name = str(mod_name_raw)
            layer_weights = (
                get_layer_weights(lora_model, mod_name)
                if callable(get_layer_weights)
                else None
            )
            if mod_name in all_parsed_names and (
                not callable(get_layer_weights) or layer_weights is not None
            ):
                covered.add(mod_name)

            sub_names: list[str] = []
            if isinstance(packed_modules, Mapping) and mod_name in packed_modules:
                parent, sep, _ = mod_name.rpartition(".")
                for sub in packed_modules[mod_name]:
                    sub_str = str(sub)
                    sub_names.append(
                        sub_str if ("." in sub_str or not sep) else f"{parent}.{sub_str}"
                    )
            elif isinstance(packed_mapping, Mapping):
                parent, sep, leaf = mod_name.rpartition(".")
                if leaf in packed_mapping:
                    raw_subs = packed_mapping[leaf]
                    subs_iter = (
                        raw_subs if isinstance(raw_subs, (list, tuple)) else (raw_subs,)
                    )
                    for sub in subs_iter:
                        sub_str = str(sub)
                        sub_names.append(f"{parent}.{sub_str}" if sep else sub_str)

            if sub_names:
                present_subs = [
                    (idx, sub_full)
                    for idx, sub_full in enumerate(sub_names)
                    if sub_full in all_parsed_names
                ]
                if present_subs and (not callable(get_layer_weights) or layer_weights is not None):
                    subloras = getattr(layer_weights, "subloras", None)
                    for idx, sub_full in present_subs:
                        if isinstance(subloras, (list, tuple)) and idx < len(subloras):
                            if subloras[idx] is not None:
                                covered.add(sub_full)
                        else:
                            covered.add(sub_full)

        if vllm_emb_modules is not None and hasattr(vllm_emb_modules, "keys"):
            for mod_name_raw in vllm_emb_modules:
                mod_name = str(mod_name_raw)
                if mod_name in all_parsed_names:
                    emb_weights = (
                        get_layer_weights(lora_model, mod_name)
                        if callable(get_layer_weights)
                        else None
                    )
                    if (
                        not callable(get_layer_weights)
                        or emb_weights is not None
                        or mod_name in emb_names
                    ):
                        covered.add(mod_name)

        uncovered = sorted(all_parsed_names - covered)
        if uncovered:
            adapter_manager.remove_adapter(next_id)
            preview = ", ".join(uncovered[:8])
            suffix = f" (+{len(uncovered) - 8} more)" if len(uncovered) > 8 else ""
            raise ActuatorRefusal(
                "Shared-weight vLLM LoRA sync did not cover all trained adapter modules "
                f"({len(uncovered)}/{len(all_parsed_names)} uncovered: {preview}{suffix}). "
                "Restrict lora.targets to modules supported by vLLM LoRA or switch to "
                "training.vllm_weight_sharing: sleep.",
                code="incompatible",
                facts={
                    "uncovered_modules": uncovered[:16],
                    "uncovered_count": len(uncovered),
                    "total_lora_modules": len(all_parsed_names),
                },
                remedies=({"set": {"vllm_weight_sharing": "sleep"}},),
            )

        activated = adapter_manager.activate_adapter(lora_model.id)
        if not activated:
            adapter_manager.remove_adapter(next_id)
            raise RuntimeError(
                f"vLLM adapter_manager.activate_adapter() returned False for lora_id={next_id}."
            )

        lora_request = LoRARequest(
            lora_name=f"actuator_lora_{next_id}",
            lora_int_id=next_id,
            lora_path="in-memory://actuator",
        )
        self._next_lora_id = next_id + 1
        self._active_lora_id = next_id
        self._active_lora_request = lora_request
        self.lora_sync_count += 1
        self.llm.reset_prefix_cache()
        return lora_request

    def release(self) -> int:
        """Resize every vLLM KV-cache CUDA storage to 0 bytes and empty CUDA cache."""
        import torch

        if self.released:
            return 0
        if self.llm is None or self.runner is None or self.rollout_model is None:
            self.released = True
            return 0

        has_unfinished = getattr(self.llm.llm_engine, "has_unfinished_requests", None)
        if callable(has_unfinished) and has_unfinished():
            raise RuntimeError(
                "Cannot release shared vLLM KV cache while rollout requests are still unfinished."
            )

        self.llm.reset_prefix_cache()

        protected_ptrs = {
            int(p.data.untyped_storage().data_ptr()) for p in self.rollout_model.parameters()
        }
        protected_ptrs.update(
            int(b.untyped_storage().data_ptr())
            for b in self.rollout_model.buffers()
            if b is not None
        )
        for mod in self.rollout_model.modules():
            for attr in ("lora_a_stacked", "lora_b_stacked"):
                stacked = getattr(mod, attr, None)
                if stacked is not None:
                    for t in _iter_tensors(stacked):
                        protected_ptrs.add(int(t.untyped_storage().data_ptr()))

        kv_container = getattr(self.runner, "kv_caches", None)
        if not kv_container:
            kv_mgr = getattr(self.runner, "kv_cache_manager", None)
            kv_container = getattr(kv_mgr, "kv_caches", None) if kv_mgr is not None else None
        if not kv_container:
            kv_container = getattr(self.runner, "gpu_cache", None)

        seen: set[int] = set()
        kv_storages: list[tuple[Any, int]] = []
        total_bytes = 0
        for tensor in _iter_tensors(kv_container):
            storage = tensor.untyped_storage()
            ptr = int(storage.data_ptr())
            nbytes = int(storage.nbytes())
            if ptr in protected_ptrs:
                raise RuntimeError(
                    "Shared vLLM KV-cache storage aliases a model weight or buffer; "
                    "refusing to release."
                )
            if ptr in seen or nbytes == 0:
                continue
            seen.add(ptr)
            kv_storages.append((storage, nbytes))
            total_bytes += nbytes

        if not kv_storages or total_bytes == 0:
            raise RuntimeError(
                "Shared vLLM KV-cache release discovered 0 bytes in runner.kv_caches; "
                "refusing silent no-op release."
            )

        torch.cuda.synchronize()
        for storage, _ in kv_storages:
            storage.resize_(0)
        torch.cuda.empty_cache()

        self._kv = kv_storages
        self.released = True
        self.last_released_bytes = total_bytes
        return total_bytes

    def restore(self) -> None:
        """Re-allocate and zero-fill vLLM KV-cache storages before rollout generation."""
        import torch

        if not self.released:
            return
        if self.llm is None:
            raise RuntimeError("Cannot restore KV cache on a closed SharedVLLMHandle.")

        gc.collect()
        torch.cuda.empty_cache()

        needed = sum(size for _, size in self._kv)
        device = self._kv[0][0].device if self._kv else torch.cuda.current_device()
        effective_free = _effective_free_cuda_bytes(device, self.vram_limit_bytes)
        if needed > effective_free:
            needed_gib = needed / float(1 << 30)
            free_gib = effective_free / float(1 << 30)
            raise ActuatorRefusal(
                f"Shared vLLM KV cache requires {needed_gib:.2f} GiB to restore, but only "
                f"{free_gib:.2f} GiB is free after the training step. Lower "
                "trainer_args.vllm_gpu_memory_utilization or reduce sequence length.",
                code="out_of_memory",
                facts={
                    "kv_needed_gib": round(needed_gib, 3),
                    "free_gib": round(free_gib, 3),
                    "gpu_memory_utilization": self.gpu_memory_utilization,
                },
                remedies=(
                    {
                        "set": {
                            "trainer_args.vllm_gpu_memory_utilization": round(
                                max(0.2, self.gpu_memory_utilization * 0.75), 2
                            )
                        }
                    },
                ),
            )

        restored: list[Any] = []
        try:
            for storage, size in self._kv:
                storage.resize_(size)
                restored.append(storage)
                torch.tensor([], dtype=torch.uint8, device=storage.device).set_(storage).zero_()
        except BaseException:
            for storage in restored:
                with contextlib.suppress(Exception):
                    storage.resize_(0)
            with contextlib.suppress(Exception):
                torch.cuda.empty_cache()
            raise
        self._kv = []
        self.llm.reset_prefix_cache()
        torch.cuda.synchronize()
        self.released = False

    def close(self) -> None:
        """Release KV storage, drop vLLM references, and reclaim GPU cache."""
        import torch

        if self.llm is not None and not self.released:
            with contextlib.suppress(Exception):
                self.release()
        self._kv = []
        self.alias_probes = []
        self._active_lora_request = None
        self._active_lora_id = None
        self.rollout_model = None
        self.runner = None
        self.llm = None
        self.policy_ref = None
        self.released = True
        gc.collect()
        if torch.cuda.is_available():
            with contextlib.suppress(Exception):
                torch.cuda.empty_cache()


def load_shared_vllm_policy(
    snapshot_path: str | Path,
    *,
    config: Any,
    dtype: Any,
    max_model_len: int | None,
    seed: int = 42,
    gpu_memory_utilization: float = 0.85,
    reserve_bytes: int = 0,
    vram_limit_bytes: int | None = None,
    trust_remote_code: bool = False,
    return_sampling_mask: bool = False,
    max_num_batched_tokens: int = 4096,
    max_num_seqs: int | None = None,
    attn_implementation: str | None = None,
    lora_config: Any = None,
) -> tuple[Any, SharedVLLMHandle]:
    """Load one CUDA weight copy via in-process vLLM and return ``(policy, handle)``.

    KV cache is released to ``0 B`` before returning so trainer construction, fastpath
    installation, and baseline evaluation run with zero KV-cache overhead. When
    *lora_config* is supplied, vLLM starts with ``enable_lora=True`` so adapter weights
    sync directly into GPU memory with zero disk writes.
    """
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

    _configure_inprocess_vllm()
    if not torch.cuda.is_available():
        raise ActuatorRefusal(
            "Shared-weight colocated vLLM requires a CUDA GPU.",
            code="hardware_unsupported",
        )

    torch_dtype, dtype_str = _normalize_dtype(dtype)
    norm_lora = _normalize_shared_lora_config(lora_config)
    root = Path(snapshot_path)
    if config is None:
        config = AutoConfig.from_pretrained(str(root), trust_remote_code=bool(trust_remote_code))

    from vllm import LLM

    device_idx = torch.cuda.current_device()
    hold: Any = None
    llm: Any = None
    try:
        if reserve_bytes > 0:
            try:
                hold = torch.empty(
                    int(reserve_bytes), dtype=torch.uint8, device=f"cuda:{device_idx}"
                )
            except torch.cuda.OutOfMemoryError as exc:
                reserve_gib = int(reserve_bytes) / float(1 << 30)
                raise ActuatorRefusal(
                    f"Not enough free CUDA memory to reserve {reserve_gib:.2f} GiB for "
                    "persistent optimizer state before starting shared-weight vLLM.",
                    code="out_of_memory",
                    facts={"reserve_gib": round(reserve_gib, 3)},
                ) from exc

        _, physical_total = torch.cuda.mem_get_info(device_idx)
        effective_free = _effective_free_cuda_bytes(device_idx, vram_limit_bytes)
        usable_bytes = effective_free - (1 << 30)
        fits = usable_bytes / float(physical_total)
        budget_total = (
            min(int(physical_total), int(vram_limit_bytes))
            if vram_limit_bytes is not None
            else int(physical_total)
        )
        budget_fits = usable_bytes / float(budget_total) if budget_total > 0 else 0.0
        if fits <= 0.0 or budget_fits < 0.1:
            free_gib = effective_free / float(1 << 30)
            reserve_gib = int(reserve_bytes) / float(1 << 30)
            raise ActuatorRefusal(
                f"Only {free_gib:.2f} GiB is free after reserving {reserve_gib:.2f} GiB for "
                "persistent optimizer state; not enough VRAM remains for shared-weight colocated "
                "vLLM. Lower sequence length, use training.use_vllm: false, or choose a larger GPU.",
                code="out_of_memory",
                facts={
                    "free_gib": round(free_gib, 3),
                    "reserve_gib": round(reserve_gib, 3),
                    "fits_fraction": round(fits, 4),
                },
            )

        util = min(float(gpu_memory_utilization), fits)
        effective_batched_tokens = int(max_num_batched_tokens)
        if max_model_len is not None:
            effective_batched_tokens = max(
                effective_batched_tokens, min(int(max_model_len), 8192)
            )
        if max_num_seqs is not None and int(max_num_seqs) > 0:
            effective_batched_tokens = max(effective_batched_tokens, int(max_num_seqs))

        llm_kwargs: dict[str, Any] = {
            "model": str(root),
            "tokenizer": str(root),
            "dtype": dtype_str,
            "seed": int(seed),
            "gpu_memory_utilization": util,
            "max_num_batched_tokens": effective_batched_tokens,
            "distributed_executor_backend": "uni",
            "tensor_parallel_size": 1,
            "enforce_eager": True,
            "enable_prefix_caching": False,
            "enable_sleep_mode": False,
            "logprobs_mode": "processed_logprobs",
            "trust_remote_code": bool(trust_remote_code),
        }
        if max_model_len is not None:
            llm_kwargs["max_model_len"] = int(max_model_len)
        if max_num_seqs is not None and int(max_num_seqs) > 0:
            llm_kwargs["max_num_seqs"] = int(max_num_seqs)

        supported = _vllm_supported_kwargs(LLM)
        if "enable_extensible_kv_cache" in supported:
            llm_kwargs["enable_extensible_kv_cache"] = False
        if "return_sampling_mask" in supported:
            llm_kwargs["return_sampling_mask"] = bool(return_sampling_mask)
        if norm_lora is not None:
            llm_kwargs["enable_lora"] = True
            llm_kwargs["max_lora_rank"] = int(norm_lora["max_lora_rank"])
            llm_kwargs["max_loras"] = 1
            llm_kwargs["max_cpu_loras"] = 2
            if "lora_dtype" in supported:
                llm_kwargs["lora_dtype"] = dtype_str

        llm = LLM(**llm_kwargs)
    finally:
        if hold is not None:
            del hold
        torch.cuda.empty_cache()

    handle: SharedVLLMHandle | None = None
    try:
        runner, vllm_model = _extract_runner_and_model(llm)
        _import_model_code(config, trust_remote_code=bool(trust_remote_code))

        from_cfg_kwargs: dict[str, Any] = {
            "trust_remote_code": bool(trust_remote_code),
        }
        if hasattr(config, "dtype"):
            from_cfg_kwargs["dtype"] = torch_dtype
        else:
            from_cfg_kwargs["torch_dtype"] = torch_dtype
        if attn_implementation is not None:
            from_cfg_kwargs["attn_implementation"] = attn_implementation

        with torch.device("meta"):
            policy = AutoModelForCausalLM.from_config(config, **from_cfg_kwargs)

        if not getattr(policy, "name_or_path", None):
            policy.name_or_path = str(root)
        if (root / "generation_config.json").is_file():
            policy.generation_config = GenerationConfig.from_pretrained(str(root))

        alias_probes = bind_hf_to_vllm(policy, vllm_model)
        handle = SharedVLLMHandle(
            llm=llm,
            runner=runner,
            rollout_model=vllm_model,
            policy_ref=weakref.ref(policy),
            gpu_memory_utilization=util,
            vram_limit_bytes=vram_limit_bytes,
            alias_probes=alias_probes,
            lora_enabled=bool(norm_lora is not None),
            lora_config=norm_lora,
        )
        handle.check_alias(policy)
        handle.release()
        setattr(policy, SHARED_VLLM_ATTR, handle)
        return policy, handle
    except BaseException:
        if handle is not None:
            with contextlib.suppress(Exception):
                handle.close()
        else:
            del llm
            gc.collect()
            if torch.cuda.is_available():
                with contextlib.suppress(Exception):
                    torch.cuda.empty_cache()
        raise


class _LoRAForwardingLLM:
    """Thin proxy over ``vllm.LLM`` injecting the active in-memory ``LoRARequest``."""

    def __init__(self, handle: SharedVLLMHandle) -> None:
        self._actuator_shared_handle = handle

    def _target(self) -> Any:
        llm = self._actuator_shared_handle.llm
        if llm is None:
            raise RuntimeError("SharedVLLMHandle is already closed.")
        return llm

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("lora_request") is None:
            req = self._actuator_shared_handle.active_lora_request
            if req is None:
                raise RuntimeError(
                    "Shared-weight LoRA rollout called before LoRA weights were synced."
                )
            kwargs["lora_request"] = req
        return self._target().generate(*args, **kwargs)

    def chat(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("lora_request") is None:
            req = self._actuator_shared_handle.active_lora_request
            if req is not None:
                kwargs["lora_request"] = req
        return self._target().chat(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target(), name)


def _shared_vllm_generation_base() -> type:
    """Lazily build the :class:`_SharedWeightVLLMGeneration` subclass of TRL's ``VLLMGeneration``."""
    global _SHARED_GENERATION_BASE_CLS
    if _SHARED_GENERATION_BASE_CLS is not None:
        return _SHARED_GENERATION_BASE_CLS

    from trl.generation.vllm_generation import VLLMGeneration

    class _SharedWeightVLLMGeneration(VLLMGeneration):
        """TRL ``VLLMGeneration`` bound directly to a zero-copy :class:`SharedVLLMHandle`."""

        def __init__(
            self,
            *args: Any,
            _actuator_shared_handle: SharedVLLMHandle | None = None,
            **kwargs: Any,
        ) -> None:
            if _actuator_shared_handle is None:
                raise RuntimeError(
                    "_SharedWeightVLLMGeneration requires an active SharedVLLMHandle."
                )
            self._actuator_shared_handle: SharedVLLMHandle = _actuator_shared_handle
            super().__init__(*args, **kwargs)

        def _init_vllm(self) -> None:
            from actuator.adapters.trl.vllm_placement import is_colocated_vllm

            handle = self._actuator_shared_handle
            if handle.llm is None:
                raise RuntimeError("SharedVLLMHandle is already closed.")
            if not is_colocated_vllm(True, self.mode):
                raise ActuatorRefusal(
                    f"Shared-weight vLLM requires vllm_mode='colocate', got {self.mode!r}.",
                    code="incompatible",
                    facts={"vllm_mode": self.mode},
                )
            self.llm = _LoRAForwardingLLM(handle) if handle.lora_enabled else handle.llm
            self.enable_sleep_mode = False
            self._llm_weights_sleeping = False
            want_mask = bool(getattr(self, "return_sampling_mask", False))
            llm_engine = getattr(self.llm, "llm_engine", None)
            engine_cfg = getattr(llm_engine, "model_config", None)
            if engine_cfg is None:
                vllm_cfg = getattr(llm_engine, "vllm_config", None)
                engine_cfg = getattr(vllm_cfg, "model_config", None)
            if engine_cfg is not None and hasattr(engine_cfg, "return_sampling_mask"):
                actual_mask = bool(getattr(engine_cfg, "return_sampling_mask", False))
                if want_mask != actual_mask:
                    raise ActuatorRefusal(
                        "Shared-weight vLLM engine return_sampling_mask setting "
                        f"({actual_mask}) does not match trainer expectation ({want_mask}). "
                        "Check trainer_args sampling filters (top_p, top_k, min_p, temperature, "
                        "vllm_importance_sampling_correction).",
                        code="incompatible",
                        facts={
                            "expected_return_sampling_mask": want_mask,
                            "engine_return_sampling_mask": actual_mask,
                        },
                    )
            self.accelerator.wait_for_everyone()

        def sync_weights(self) -> None:
            handle = self._actuator_shared_handle
            if handle.lora_enabled:
                handle.sync_lora_weights(self.model)
                return
            # Full-weight trainer parameters directly alias vLLM's CUDA storage; zero copy required.
            self.llm.reset_prefix_cache()

        def generate(self, *args: Any, **kwargs: Any) -> Any:
            handle = self._actuator_shared_handle
            if handle.lora_enabled and handle.active_lora_request is None:
                handle.sync_lora_weights(self.model)
            handle.restore()
            try:
                return super().generate(*args, **kwargs)
            finally:
                handle.release()

    _SharedWeightVLLMGeneration.__module__ = __name__
    _SharedWeightVLLMGeneration.__qualname__ = "_SharedWeightVLLMGeneration"
    _SHARED_GENERATION_BASE_CLS = _SharedWeightVLLMGeneration
    return _SharedWeightVLLMGeneration


@contextlib.contextmanager
def intercept_shared_vllm_generation(
    handle: SharedVLLMHandle | None,
) -> Iterator[None]:
    """Temporarily route TRL ``VLLMGeneration`` construction to *handle* (re-entrant).

    Prevents ``GRPOTrainer``, ``DistillationTrainer``, or ``SDPOTrainer`` from constructing
    a duplicate ``vllm.LLM`` during ``__init__`` while restoring every patched binding in
    ``finally``. When *handle* is ``None``, yields immediately as a no-op.
    """
    if handle is None:
        yield
        return

    import trl.generation.vllm_generation as vllm_gen_mod

    base_cls = _shared_vllm_generation_base()

    class _BoundSharedWeightVLLMGeneration(base_cls):  # type: ignore[valid-type, misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs.setdefault("_actuator_shared_handle", handle)
            super().__init__(*args, **kwargs)

    patched: list[tuple[Any, str, Any]] = []
    try:
        patched.append((vllm_gen_mod, "VLLMGeneration", vllm_gen_mod.VLLMGeneration))
        vllm_gen_mod.VLLMGeneration = _BoundSharedWeightVLLMGeneration  # type: ignore[misc]

        for mod_name in _PATCHABLE_TRAINER_MODULES:
            mod = sys.modules.get(mod_name)
            if mod is not None and hasattr(mod, "VLLMGeneration"):
                patched.append((mod, "VLLMGeneration", mod.VLLMGeneration))
                setattr(mod, "VLLMGeneration", _BoundSharedWeightVLLMGeneration)
        yield
    finally:
        for mod, attr, original in reversed(patched):
            setattr(mod, attr, original)


def install_shared_vllm_generation(trainer: Any, handle: SharedVLLMHandle) -> Any:
    """Ensure *trainer* uses :class:`_SharedWeightVLLMGeneration` backed by *handle*."""
    generation = getattr(trainer, "vllm_generation", None)
    if is_shared_vllm_generation(generation):
        if generation._actuator_shared_handle is not handle:
            raise RuntimeError(
                "Trainer vllm_generation is already bound to a different SharedVLLMHandle."
            )
        return generation
    gen_llm = getattr(generation, "llm", None)
    gen_target_llm = (
        gen_llm._actuator_shared_handle.llm
        if isinstance(gen_llm, _LoRAForwardingLLM)
        else gen_llm
    )
    if generation is not None and gen_target_llm is not handle.llm:
        raise RuntimeError(
            "Trainer already constructed an independent vllm.LLM instance; wrap trainer "
            "construction with intercept_shared_vllm_generation(handle) instead."
        )
    if generation is not None:
        base_cls = _shared_vllm_generation_base()
        generation._actuator_shared_handle = handle
        generation.llm = _LoRAForwardingLLM(handle) if handle.lora_enabled else handle.llm
        generation.enable_sleep_mode = False
        generation._llm_weights_sleeping = False
        generation.__class__ = base_cls
        return generation
    return None


def _materialize_state_dict_mapping(raw_state: Mapping[str, Any]) -> dict[str, Any]:
    """Copy any shared-storage, offset, or non-contiguous tensors to CPU for ``safetensors``."""
    import torch

    out: dict[str, Any] = {}
    seen_ptrs: set[int] = set()
    for key, value in raw_state.items():
        if not isinstance(value, torch.Tensor):
            out[key] = value
            continue
        storage = value.untyped_storage()
        storage_ptr = int(storage.data_ptr())
        nbytes = int(storage.nbytes())
        exact_bytes = int(value.numel()) * int(value.element_size())
        needs_copy = (
            nbytes != exact_bytes
            or int(value.storage_offset()) != 0
            or not value.is_contiguous()
            or (storage_ptr != 0 and storage_ptr in seen_ptrs)
        )
        if needs_copy:
            out[key] = value.detach().to("cpu", copy=True)
        else:
            out[key] = value.detach()
            if storage_ptr != 0:
                seen_ptrs.add(storage_ptr)
    return out


def save_shared_checkpoint_model(
    trainer: Any,
    output_dir: str | Path | None = None,
    state_dict: Mapping[str, Any] | None = None,
) -> None:
    """Save a checkpoint for a shared-vLLM trainer without triggering ``safetensors`` alias errors."""
    import torch

    from actuator.recipes.pipeline import materialize_shared_state_dict

    target_dir = str(output_dir if output_dir is not None else trainer.args.output_dir)
    os.makedirs(target_dir, exist_ok=True)
    logger.info("Saving shared-vLLM model checkpoint to %s", target_dir)

    accelerator = getattr(trainer, "accelerator", None)
    if accelerator is not None:
        model = accelerator.unwrap_model(trainer.model, keep_torch_compile=False)
    else:
        model = _unwrap_compiled_or_ddp(trainer.model)

    save_pretrained = getattr(model, "save_pretrained", None)
    if hasattr(model, "peft_config") and callable(save_pretrained):
        # PEFT rolling checkpoints persist only adapter weights (zero base-weight copy).
        save_kwargs: dict[str, Any] = {"safe_serialization": True}
        if state_dict is not None:
            save_kwargs["state_dict"] = state_dict
        save_pretrained(target_dir, **save_kwargs)
    else:
        safe_state = (
            materialize_shared_state_dict(model)
            if state_dict is None
            else _materialize_state_dict_mapping(state_dict)
        )
        if callable(save_pretrained):
            save_pretrained(target_dir, state_dict=safe_state, safe_serialization=True)
        else:
            import safetensors.torch

            safetensors.torch.save_file(
                safe_state,
                os.path.join(target_dir, "model.safetensors"),
                metadata={"format": "pt"},
            )

    processing_class = getattr(trainer, "processing_class", None)
    if processing_class is not None and callable(getattr(processing_class, "save_pretrained", None)):
        processing_class.save_pretrained(target_dir)
    else:
        collator = getattr(trainer, "data_collator", None)
        tok = getattr(collator, "tokenizer", None)
        if tok is not None and callable(getattr(tok, "save_pretrained", None)):
            tok.save_pretrained(target_dir)

    torch.save(trainer.args, os.path.join(target_dir, "training_args.bin"))


def _iter_checkpoint_tensors(source: str | Path | Mapping[str, Any]) -> Iterator[tuple[str, Any]]:
    import torch

    if isinstance(source, Mapping):
        for key, value in source.items():
            yield str(key), value
        return

    ckpt = Path(source)
    single_safe = ckpt / "model.safetensors"
    if single_safe.is_file():
        import safetensors.torch

        loaded = safetensors.torch.load_file(str(single_safe), device="cpu")
        yield from loaded.items()
        return

    safe_index = ckpt / "model.safetensors.index.json"
    if safe_index.is_file():
        import safetensors.torch

        weight_map = json.loads(safe_index.read_text(encoding="utf-8"))["weight_map"]
        for shard_name in sorted(set(weight_map.values())):
            shard_path = ckpt / str(shard_name)
            loaded = safetensors.torch.load_file(str(shard_path), device="cpu")
            yield from loaded.items()
        return

    single_bin = ckpt / "pytorch_model.bin"
    if single_bin.is_file():
        loaded = torch.load(str(single_bin), map_location="cpu", weights_only=True)
        if isinstance(loaded, Mapping):
            yield from loaded.items()
            return

    bin_index = ckpt / "pytorch_model.bin.index.json"
    if bin_index.is_file():
        weight_map = json.loads(bin_index.read_text(encoding="utf-8"))["weight_map"]
        for shard_name in sorted(set(weight_map.values())):
            shard_path = ckpt / str(shard_name)
            loaded = torch.load(str(shard_path), map_location="cpu", weights_only=True)
            if isinstance(loaded, Mapping):
                yield from loaded.items()
        return

    raise FileNotFoundError(
        f"No supported checkpoint weights (model.safetensors or pytorch_model.bin) found in {ckpt}."
    )


def _load_peft_adapter_state_dict(source: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    import torch

    if isinstance(source, Mapping):
        return {str(k): v for k, v in source.items() if isinstance(v, torch.Tensor)}

    ckpt = Path(source)
    adapter_safe = ckpt / "adapter_model.safetensors"
    if adapter_safe.is_file():
        import safetensors.torch

        return dict(safetensors.torch.load_file(str(adapter_safe), device="cpu"))

    adapter_bin = ckpt / "adapter_model.bin"
    if adapter_bin.is_file():
        loaded = torch.load(str(adapter_bin), map_location="cpu", weights_only=True)
        if isinstance(loaded, Mapping):
            return {str(k): v for k, v in loaded.items() if isinstance(v, torch.Tensor)}

    raise FileNotFoundError(
        f"No supported PEFT adapter checkpoint weights (adapter_model.safetensors or "
        f"adapter_model.bin) found in {ckpt}."
    )


def load_shared_weights_inplace(
    model: Any,
    source: str | Path | Mapping[str, Any],
    *,
    handle: SharedVLLMHandle | None = None,
) -> dict[str, Any]:
    """Load checkpoint weights into *model* via in-place ``.copy_()`` to preserve vLLM aliasing."""
    import torch

    unwrapped = _unwrap_compiled_or_ddp(model)
    if hasattr(unwrapped, "peft_config"):
        from peft import set_peft_model_state_dict

        active_adapter = _resolve_active_adapter_name(unwrapped)
        adapter_state = _load_peft_adapter_state_dict(source)
        if not adapter_state:
            raise RuntimeError(
                f"Empty PEFT adapter checkpoint loaded from {source!r} for shared-vLLM model."
            )
        incompatible = set_peft_model_state_dict(
            unwrapped,
            adapter_state,
            adapter_name=active_adapter,
        )
        unexpected = list(getattr(incompatible, "unexpected_keys", ()) or ())
        missing_adapter = [
            key
            for key in (getattr(incompatible, "missing_keys", ()) or ())
            if f".{active_adapter}." in key
            and (".lora_" in key or ".lora_embedding_" in key)
        ]
        if unexpected or missing_adapter:
            raise RuntimeError(
                "Incomplete PEFT adapter reload into shared-vLLM model: "
                f"missing_adapter={missing_adapter[:8]}, unexpected={unexpected[:8]}."
            )
        resolved = handle or get_shared_vllm_handle(unwrapped)
        if resolved is not None:
            resolved.check_alias(unwrapped)
            if resolved.lora_enabled:
                resolved.sync_lora_weights(unwrapped)
            elif resolved.llm is not None:
                resolved.llm.reset_prefix_cache()
        return {"loaded": len(adapter_state), "unexpected": unexpected}

    target = _unwrap_policy(unwrapped)
    param_map = dict(target.named_parameters())
    buf_map = dict(target.named_buffers())
    loaded_ptrs: set[int] = set()
    loaded_keys: set[str] = set()
    unexpected = []

    with torch.no_grad():
        for key, tensor in _iter_checkpoint_tensors(source):
            if not isinstance(tensor, torch.Tensor):
                continue
            if key in param_map:
                param = param_map[key]
                if tuple(param.shape) != tuple(tensor.shape):
                    raise RuntimeError(
                        f"In-place checkpoint load shape mismatch for {key!r}: "
                        f"checkpoint has {tuple(tensor.shape)}, model expects {tuple(param.shape)}."
                    )
                param.data.copy_(tensor.to(device=param.device, dtype=param.dtype))
                loaded_keys.add(key)
                loaded_ptrs.add(int(param.data_ptr()))
            elif key in buf_map:
                buf = buf_map[key]
                if buf is not None and tuple(buf.shape) == tuple(tensor.shape):
                    buf.data.copy_(tensor.to(device=buf.device, dtype=buf.dtype))
                    loaded_keys.add(key)
            else:
                unexpected.append(key)

    missing = [
        name
        for name, param in param_map.items()
        if name not in loaded_keys and int(param.data_ptr()) not in loaded_ptrs
    ]
    if missing:
        raise RuntimeError(
            f"Incomplete in-place checkpoint load into shared-vLLM model; missing parameters: "
            f"{missing[:8]}."
        )

    resolved = handle or get_shared_vllm_handle(target)
    if resolved is not None:
        resolved.check_alias(target)
        if resolved.llm is not None:
            resolved.llm.reset_prefix_cache()

    return {"loaded": len(loaded_keys), "unexpected": unexpected}


def make_shared_vllm_trainer_cls(base_cls: type) -> type:
    """Return a cached subclass of *base_cls* with alias-safe checkpoint save and reload."""
    if getattr(base_cls, "_actuator_handles_shared_vllm_checkpoints", False):
        return base_cls
    cached = _SHARED_TRAINER_CLS_CACHE.get(base_cls)
    if cached is not None:
        return cached

    class _SharedVLLMTrainer(base_cls):  # type: ignore[valid-type, misc]
        _actuator_handles_shared_vllm_checkpoints = True

        def _save(self, output_dir: str | None = None, state_dict: Any = None) -> None:
            if get_shared_vllm_handle(self.model) is not None:
                save_shared_checkpoint_model(self, output_dir=output_dir, state_dict=state_dict)
                return
            super()._save(output_dir=output_dir, state_dict=state_dict)

        def _load_from_checkpoint(
            self,
            resume_from_checkpoint: str,
            model: Any = None,
        ) -> None:
            target = self.model if model is None else model
            if get_shared_vllm_handle(target) is not None:
                load_shared_weights_inplace(target, resume_from_checkpoint)
                return
            super()._load_from_checkpoint(resume_from_checkpoint, model=model)

        def _load_best_model(self) -> None:
            best_ckpt = getattr(self.state, "best_model_checkpoint", None)
            if get_shared_vllm_handle(self.model) is not None and best_ckpt:
                load_shared_weights_inplace(self.model, best_ckpt)
                return
            super()._load_best_model()

    _SharedVLLMTrainer.__name__ = f"SharedVLLM{base_cls.__name__}"
    _SharedVLLMTrainer.__qualname__ = _SharedVLLMTrainer.__name__
    _SharedVLLMTrainer.__module__ = __name__
    _SHARED_TRAINER_CLS_CACHE[base_cls] = _SharedVLLMTrainer
    return _SharedVLLMTrainer
