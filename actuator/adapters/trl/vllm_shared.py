"""Model-agnostic zero-copy shared-weight colocated vLLM and KV-cache lifecycle.

Eliminates the duplicate model copy during single-GPU colocated rollout generation (GRPO,
on-policy distillation, SDPO) for dense 16-bit causal language models (full-weight and LoRA):
vLLM loads first in-process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``), the HF policy aliases
vLLM's backing CUDA storage directly, and vLLM's KV-cache storage is resized to 0 bytes
between rollout calls. All torch/vLLM/TRL imports stay lazy.
"""

from __future__ import annotations

import contextlib
import gc
import importlib
import inspect
import json
import logging
import os
import sys
import weakref
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from actuator.adapters.trl._vllm_shared_bind import (
    _configure_inprocess_vllm,
    _effective_free_cuda_bytes,
    _extract_active_lora_tensors,
    _extract_runner_and_model,
    _import_model_code,
    _iter_tensors,
    _next_peft_inner,
    _normalize_dtype,
    _normalize_shared_lora_config,
    _resolve_active_adapter_name,
    _resolve_hf_param,
    _unwrap_compiled_or_ddp,
    _verify_vllm_lora_coverage,
    _vllm_supported_kwargs,
    bind_hf_to_vllm,
)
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
_PATCHABLE_TRAINER_MODULES: tuple[str, ...] = (
    "trl.trainer.grpo_trainer",
    "trl.trainer.distillation_trainer",
    "trl.experimental.sdpo.sdpo_trainer",
    "trl.experimental.gold.gold_trainer",
)
_SHARED_GENERATION_BASE_CLS: type | None = None
_SHARED_TRAINER_CLS_CACHE: dict[type, type] = {}


def _unwrap_policy(model: Any) -> Any:
    cur = model
    seen = set[int]()
    for _ in range(16):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        if isinstance(getattr(cur, "__dict__", {}).get(SHARED_VLLM_ATTR), SharedVLLMHandle):
            return cur
        nxt = (
            getattr(cur, "_orig_mod", None) or getattr(cur, "module", None) or _next_peft_inner(cur)
        )
        if nxt is None or nxt is cur:
            return cur
        cur = nxt
    return cur


def get_shared_vllm_handle(obj: Any) -> SharedVLLMHandle | None:
    """Return the :class:`SharedVLLMHandle` attached to a model, PEFT wrapper, or trainer."""
    if isinstance(obj, SharedVLLMHandle) or obj is None:
        return obj
    direct = getattr(obj, SHARED_VLLM_ATTR, None)
    if isinstance(direct, SharedVLLMHandle):
        return direct
    cur = getattr(obj, "model", None) if (hasattr(obj, "args") and hasattr(obj, "model")) else obj
    seen: set[int] = set()
    for _ in range(16):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        handle = getattr(cur, SHARED_VLLM_ATTR, None)
        if isinstance(handle, SharedVLLMHandle):
            return handle
        cur = (
            getattr(cur, "_orig_mod", None) or getattr(cur, "module", None) or _next_peft_inner(cur)
        )
    return None


def compute_shared_vllm_return_sampling_mask(
    kind: str, trainer_args: Mapping[str, Any] | None = None
) -> bool:
    """Match TRL ``GRPOTrainer`` / ``VLLMGeneration`` ``return_sampling_mask`` rules."""
    args = trainer_args if isinstance(trainer_args, Mapping) else {}
    if bool(args.get("return_sampling_mask", False)):
        return True
    if str(kind or "").strip().lower() != "grpo":
        return False
    is_corr = (
        True
        if args.get("vllm_importance_sampling_correction", True) is None
        else bool(args.get("vllm_importance_sampling_correction", True))
    )
    top_p = 1.0 if args.get("top_p", 1.0) is None else float(args.get("top_p", 1.0))
    top_k = 0 if args.get("top_k", 0) is None else int(args.get("top_k", 0))
    min_p = 0.0 if args.get("min_p", 0.0) is None else float(args.get("min_p", 0.0))
    temp = 1.0 if args.get("temperature", 1.0) is None else float(args.get("temperature", 1.0))
    return bool(is_corr and ((top_p < 1.0) or (top_k > 0) or (min_p > 0.0)) and temp > 0.0)


def is_shared_vllm_generation(generation: Any) -> bool:
    """Return ``True`` when *generation* is backed by a :class:`SharedVLLMHandle`."""
    return isinstance(getattr(generation, "_actuator_shared_handle", None), SharedVLLMHandle)


def check_shared_vllm_alias(model: Any) -> bool:
    """Verify live weight aliasing if *model* carries a shared vLLM handle."""
    handle = get_shared_vllm_handle(model)
    if handle is None:
        return False
    handle.check_alias(_unwrap_policy(model))
    return True


def close_shared_vllm(model_or_trainer: Any) -> bool:
    """Safely close and detach any :class:`SharedVLLMHandle` held by a model or trainer."""
    handle = get_shared_vllm_handle(model_or_trainer)
    if handle is None:
        return False
    target = (
        getattr(model_or_trainer, "model", None)
        if (hasattr(model_or_trainer, "args") and hasattr(model_or_trainer, "model"))
        else model_or_trainer
    )
    unwrapped = _unwrap_policy(target)
    try:
        handle.close()
    finally:
        for cand in (model_or_trainer, target, unwrapped):
            if cand is not None and SHARED_VLLM_ATTR in getattr(cand, "__dict__", {}):
                with contextlib.suppress(Exception):
                    setattr(cand, SHARED_VLLM_ATTR, None)
    return True


def validate_shared_vllm_peft_model(model: Any, *, handle: SharedVLLMHandle | None = None) -> None:
    """Validate a live attached PEFT model against zero-copy shared vLLM adapter restrictions."""
    resolved = handle or get_shared_vllm_handle(model)
    if resolved is None:
        return
    peft_model = _unwrap_compiled_or_ddp(model)
    if not hasattr(peft_model, "peft_config"):
        return
    if not resolved.lora_enabled:
        raise ActuatorRefusal(
            "A PEFT LoRA adapter was attached to a shared-weight vLLM model whose vLLM engine started without enable_lora=True. "
            "Set training.vllm_weight_sharing: sleep or declare the adapter configuration before model load.",
            code="incompatible",
            remedies=({"set": {"vllm_weight_sharing": "sleep"}},),
        )
    from actuator.recipes.optimizers import lora_shared_vllm_ineligible_reasons

    active_adapter = _resolve_active_adapter_name(peft_model)
    peft_cfg = peft_model.peft_config[active_adapter]
    reasons = lora_shared_vllm_ineligible_reasons(peft_cfg)
    if reasons:
        raise ActuatorRefusal(
            f"Attached PEFT adapter is incompatible with zero-copy shared-weight vLLM ({'; '.join(reasons)}). "
            "Remove the unsupported option or set training.vllm_weight_sharing: sleep.",
            code="incompatible",
            facts={"active_adapter": active_adapter, "ineligible_reasons": reasons},
            remedies=({"set": {"vllm_weight_sharing": "sleep"}},),
        )
    raw_r = getattr(peft_cfg, "r", None)
    alloc_max = (
        resolved.lora_config.get("max_lora_rank")
        if isinstance(resolved.lora_config, Mapping)
        else None
    )
    engine_max = getattr(
        getattr(getattr(resolved.runner, "lora_manager", None), "lora_config", None),
        "max_lora_rank",
        None,
    )
    if isinstance(engine_max, int) and engine_max > 0:
        alloc_max = engine_max if alloc_max is None else min(int(alloc_max), engine_max)
    if (
        isinstance(raw_r, int)
        and not isinstance(raw_r, bool)
        and isinstance(alloc_max, int)
        and raw_r > alloc_max
    ):
        raise ActuatorRefusal(
            f"Attached PEFT adapter rank r={raw_r} exceeds the shared vLLM engine's allocated max_lora_rank={alloc_max}. "
            "Align lora.r or set training.vllm_weight_sharing: sleep.",
            code="incompatible",
            facts={"adapter_r": raw_r, "allocated_max_lora_rank": alloc_max},
            remedies=({"set": {"vllm_weight_sharing": "sleep"}},),
        )


def _import_vllm_lora_model_cls() -> Any:
    try:
        return importlib.import_module("vllm.lora.lora_model").LoRAModel
    except ImportError:
        return importlib.import_module("vllm.lora.models").LoRAModel


def _build_vllm_lora_model(
    peft_model: Any,
    peft_cfg: Any,
    lora_manager: Any,
    adapter_manager: Any,
    rollout_model: Any,
    tensors: dict[str, Any],
    next_id: int,
    target_device: Any,
    target_dtype: Any,
) -> Any:
    from vllm.lora.peft_helper import PEFTHelper

    LoRAModel = _import_vllm_lora_model_cls()
    raw_r = int(getattr(peft_cfg, "r"))
    raw_alpha = getattr(peft_cfg, "lora_alpha", raw_r)
    alpha_f = float(raw_r if raw_alpha is None else raw_alpha)
    raw_targets = getattr(peft_cfg, "target_modules", "all-linear")
    targets = (
        raw_targets
        if isinstance(raw_targets, str)
        else ("all-linear" if raw_targets is None else [str(i) for i in raw_targets])
    )
    mts = getattr(peft_cfg, "modules_to_save", None)
    peft_helper = PEFTHelper.from_dict(
        {
            "r": raw_r,
            "lora_alpha": int(alpha_f) if alpha_f.is_integer() else alpha_f,
            "target_modules": targets,
            "bias": str(getattr(peft_cfg, "bias", "none") or "none"),
            "modules_to_save": list(mts) if mts else None,
            "use_rslora": bool(getattr(peft_cfg, "use_rslora", False)),
            "use_dora": bool(getattr(peft_cfg, "use_dora", False)),
            "vllm_max_position_embeddings": getattr(lora_manager, "max_position_embeddings", None),
        }
    )
    vllm_lora_cfg = getattr(lora_manager, "lora_config", None)
    if vllm_lora_cfg is not None:
        peft_helper.validate_legal(vllm_lora_cfg)

    vllm_model = getattr(adapter_manager, "model", None) or rollout_model
    mapper = getattr(vllm_model, "hf_to_vllm_mapper", None)
    if mapper is not None and callable(getattr(mapper, "get_rename_mapper", None)):
        mapper = mapper.get_rename_mapper()
    vocab_size = getattr(lora_manager, "vocab_size", None) or getattr(
        getattr(peft_model, "config", None), "vocab_size", None
    )
    kwargs: dict[str, Any] = {
        "lora_model_id": next_id,
        "tensors": tensors,
        "peft_helper": peft_helper,
        "device": str(target_device),
        "dtype": target_dtype,
        "model_vocab_size": vocab_size,
        "weights_mapper": mapper,
    }
    try:
        ft_params = inspect.signature(LoRAModel.from_lora_tensors).parameters
    except (TypeError, ValueError):
        ft_params = {}
    if "skip_prefixes" in ft_params:
        sp = getattr(vllm_model, "lora_skip_prefixes", None)
        if sp is not None:
            kwargs["skip_prefixes"] = sp
    return vllm_model, LoRAModel.from_lora_tensors(**kwargs)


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
        self.released = False
        self._kv = list[tuple[Any, int]]()
        self.gpu_memory_utilization = float(gpu_memory_utilization)
        self.vram_limit_bytes = vram_limit_bytes
        self.alias_probes = list(alias_probes)
        self.last_released_bytes = 0
        self.lora_enabled = bool(lora_enabled)
        self.lora_config = lora_config
        self._active_lora_id: int | None = None
        self._next_lora_id = 1
        self._active_lora_request = None
        self.lora_sync_count = 0

    @property
    def active_lora_request(self) -> Any:
        return self._active_lora_request

    def _resolve_policy(self, policy: Any | None) -> Any:
        if policy is not None:
            return _unwrap_policy(policy)
        resolved = self.policy_ref() if callable(self.policy_ref) else self.policy_ref
        if resolved is not None:
            return _unwrap_policy(resolved)
        raise RuntimeError("SharedVLLMHandle has no live policy reference for alias verification.")

    def check_alias(self, policy: Any | None = None) -> None:
        """Verify in-place policy mutations propagate identically into vLLM's backing tensors."""
        import torch

        if self.rollout_model is None:
            raise RuntimeError("Cannot check weight alias on a closed SharedVLLMHandle.")
        if not self.alias_probes:
            raise RuntimeError("SharedVLLMHandle has no alias probes configured.")
        live_policy = self._resolve_policy(policy)
        cleaned_params: dict[str, Any] = {}
        for pname, pval in live_policy.named_parameters(remove_duplicate=False):
            cleaned_params.setdefault(
                pname.replace("._orig_mod.", ".").removeprefix("_orig_mod."), pval
            )
        vllm_params = dict(self.rollout_model.named_parameters(remove_duplicate=False))
        probe_limit = min(8, len(self.alias_probes))

        with torch.no_grad():
            for idx, (hf_name, vllm_name, slice_spec) in enumerate(self.alias_probes):
                tp = _resolve_hf_param(cleaned_params, hf_name)
                if tp is None:
                    raise RuntimeError(
                        f"Shared vLLM alias check failed: policy parameter {hf_name!r} disappeared."
                    )
                if vllm_name not in vllm_params:
                    raise RuntimeError(
                        f"Shared vLLM alias check failed: vLLM parameter {vllm_name!r} disappeared."
                    )
                vt = vllm_params[vllm_name].data
                rv = (
                    vt.narrow(0, int(slice_spec[0]), int(slice_spec[1]))
                    if slice_spec is not None
                    else vt
                )
                if int(tp.data_ptr()) != int(rv.data_ptr()):
                    raise RuntimeError(
                        (
                            f"Shared vLLM alias broken for {hf_name!r}: data_ptr "
                            f"{tp.data_ptr()} != vLLM {rv.data_ptr()}."
                        )
                    )
                if tuple(tp.shape) != tuple(rv.shape) or tp.dtype != rv.dtype:
                    raise RuntimeError(
                        (
                            f"Shared vLLM alias metadata mismatch for {hf_name!r}: policy=("
                            f"{tuple(tp.shape)}, {tp.dtype}) != vLLM=({tuple(rv.shape)}, "
                            f"{rv.dtype})."
                        )
                    )
                if idx >= probe_limit:
                    continue
                pos = (0,) * max(1, int(tp.ndim))
                saved = tp[pos].clone()
                try:
                    tp[pos] += 1.0
                    expected = tp[pos].clone()
                    moved = bool(expected != saved) and bool(rv[pos] == expected)
                finally:
                    tp[pos] = saved
                if not moved or not bool(rv[pos] == saved):
                    raise RuntimeError(
                        (
                            f"Shared vLLM round-trip alias probe failed on {hf_name!r} -> "
                            f"{vllm_name!r}."
                        )
                    )

    def sync_lora_weights(self, policy: Any) -> Any:
        """Inject live GPU LoRA weights from *policy* directly into vLLM's adapter manager."""
        import torch
        from vllm.lora.request import LoRARequest

        if not self.lora_enabled:
            raise RuntimeError(
                "sync_lora_weights() called on a SharedVLLMHandle without lora_enabled=True."
            )
        if self.llm is None or self.runner is None or self.rollout_model is None:
            raise RuntimeError("Cannot sync LoRA weights on a closed SharedVLLMHandle.")
        lora_manager = getattr(self.runner, "lora_manager", None)
        adapter_manager = getattr(lora_manager, "_adapter_manager", None)
        if lora_manager is None or adapter_manager is None:
            raise RuntimeError(
                (
                    "Shared-weight vLLM runner has no active lora_manager._adapter_manager. "
                    "Ensure enable_lora=True."
                )
            )

        peft_model = _unwrap_compiled_or_ddp(policy)
        validate_shared_vllm_peft_model(peft_model, handle=self)
        active_adapter = _resolve_active_adapter_name(peft_model)
        peft_cfg = peft_model.peft_config[active_adapter]

        first_param = next(self.rollout_model.parameters(), None)
        target_device = first_param.device if first_param is not None else torch.device("cuda")
        raw_dt = getattr(getattr(lora_manager, "lora_config", None), "lora_dtype", None)
        if isinstance(raw_dt, torch.dtype):
            target_dtype = raw_dt
        elif isinstance(raw_dt, str) and raw_dt in ("bfloat16", "float16"):
            target_dtype = getattr(torch, raw_dt)
        else:
            target_dtype = first_param.dtype if first_param is not None else torch.bfloat16

        tensors = _extract_active_lora_tensors(
            peft_model, active_adapter, device=target_device, dtype=target_dtype
        )
        next_id = self._next_lora_id
        vllm_model, lora_model = _build_vllm_lora_model(
            peft_model,
            peft_cfg,
            lora_manager,
            adapter_manager,
            self.rollout_model,
            tensors,
            next_id,
            target_device,
            target_dtype,
        )

        emb_names = {str(k) for k in (getattr(lora_model, "embeddings", None) or {})}
        all_parsed = {str(k) for k in (getattr(lora_model, "loras", None) or {})} | emb_names
        if not all_parsed:
            raise RuntimeError(
                (
                    f"LoRAModel.from_lora_tensors() produced 0 LoRA layers from {len(tensors)}"
                    " extracted tensors."
                )
            )
        expected_pairs = len(tensors) // 2
        if len(all_parsed) < expected_pairs:
            raise ActuatorRefusal(
                f"Shared-weight vLLM LoRA parser dropped trained adapter module(s): extracted {expected_pairs} pair(s), parsed only {len(all_parsed)}. "
                "Restrict lora.targets or switch to training.vllm_weight_sharing: sleep.",
                code="incompatible",
                facts={"extracted_pairs": expected_pairs, "parsed_modules": len(all_parsed)},
                remedies=({"set": {"vllm_weight_sharing": "sleep"}},),
            )

        if self._active_lora_id is not None:
            adapter_manager.remove_adapter(self._active_lora_id)
            self._active_lora_id = self._active_lora_request = None
        cap = getattr(adapter_manager, "capacity", None)
        if (
            cap is not None
            and len(adapter_manager) >= int(cap)
            and callable(getattr(adapter_manager, "remove_oldest_adapter", None))
        ):
            adapter_manager.remove_oldest_adapter()
        if not adapter_manager.add_adapter(lora_model):
            raise RuntimeError(
                f"vLLM adapter_manager.add_adapter() returned False for lora_id={next_id}."
            )

        _verify_vllm_lora_coverage(
            adapter_manager, vllm_model, lora_model, all_parsed, emb_names, next_id
        )
        if not adapter_manager.activate_adapter(lora_model.id):
            adapter_manager.remove_adapter(next_id)
            raise RuntimeError(
                f"vLLM adapter_manager.activate_adapter() returned False for lora_id={next_id}."
            )

        lora_req = LoRARequest(
            lora_name=f"actuator_lora_{next_id}",
            lora_int_id=next_id,
            lora_path="in-memory://actuator",
        )
        self._next_lora_id = next_id + 1
        self._active_lora_id = next_id
        self._active_lora_request = lora_req
        self.lora_sync_count += 1
        self.llm.reset_prefix_cache()
        return lora_req

    def release(self) -> int:
        """Resize every vLLM KV-cache CUDA storage to 0 bytes and empty CUDA cache."""
        import torch

        if self.released:
            return 0
        if self.llm is None or self.runner is None or self.rollout_model is None:
            self.released = True
            return 0
        has_unf = getattr(self.llm.llm_engine, "has_unfinished_requests", None)
        if callable(has_unf) and has_unf():
            raise RuntimeError(
                "Cannot release shared vLLM KV cache while rollout requests are still unfinished."
            )
        self.llm.reset_prefix_cache()

        protected = {
            int(p.data.untyped_storage().data_ptr()) for p in self.rollout_model.parameters()
        }
        protected.update(
            int(b.untyped_storage().data_ptr())
            for b in self.rollout_model.buffers()
            if b is not None
        )
        for mod in self.rollout_model.modules():
            for attr in ("lora_a_stacked", "lora_b_stacked"):
                stacked = getattr(mod, attr, None)
                if stacked is not None:
                    protected.update(
                        int(t.untyped_storage().data_ptr()) for t in _iter_tensors(stacked)
                    )

        kv_container = (
            getattr(self.runner, "kv_caches", None)
            or getattr(getattr(self.runner, "kv_cache_manager", None), "kv_caches", None)
            or getattr(self.runner, "gpu_cache", None)
        )
        seen = set[int]()
        kv_storages = list[tuple[Any, int]]()
        total_bytes = 0
        for tensor in _iter_tensors(kv_container):
            storage = tensor.untyped_storage()
            ptr = int(storage.data_ptr())
            nbytes = int(storage.nbytes())
            if ptr in protected:
                raise RuntimeError(
                    (
                        "Shared vLLM KV-cache storage aliases a model weight or buffer; "
                        "refusing to release."
                    )
                )
            if ptr in seen or nbytes == 0:
                continue
            seen.add(ptr)
            kv_storages.append((storage, nbytes))
            total_bytes += nbytes
        if not kv_storages or total_bytes == 0:
            raise RuntimeError(
                (
                    "Shared vLLM KV-cache release discovered 0 bytes in runner.kv_caches; "
                    "refusing silent no-op release."
                )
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
        eff_free = _effective_free_cuda_bytes(device, self.vram_limit_bytes)
        if needed > eff_free:
            needed_gib = needed / float(1 << 30)
            free_gib = eff_free / float(1 << 30)
            raise ActuatorRefusal(
                f"Shared vLLM KV cache requires {needed_gib:.2f} GiB to restore, but only {free_gib:.2f} GiB is free. "
                "Lower trainer_args.vllm_gpu_memory_utilization or reduce sequence length.",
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
        self._active_lora_request = self._active_lora_id = self.rollout_model = self.runner = (
            self.llm
        ) = self.policy_ref = None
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
    """Load one CUDA weight copy via in-process vLLM and return ``(policy, handle)``."""
    _configure_inprocess_vllm()
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig
    from vllm import LLM

    if not torch.cuda.is_available():
        raise ActuatorRefusal(
            "Shared-weight colocated vLLM requires a CUDA GPU.", code="hardware_unsupported"
        )
    torch_dtype, dtype_str = _normalize_dtype(dtype)
    norm_lora = _normalize_shared_lora_config(lora_config)
    root = Path(snapshot_path)
    if config is None:
        config = AutoConfig.from_pretrained(str(root), trust_remote_code=bool(trust_remote_code))

    device_idx = torch.cuda.current_device()
    hold = None
    llm = None
    try:
        if reserve_bytes > 0:
            try:
                hold = torch.empty(
                    int(reserve_bytes), dtype=torch.uint8, device=f"cuda:{device_idx}"
                )
            except torch.cuda.OutOfMemoryError as exc:
                rg = int(reserve_bytes) / float(1 << 30)
                raise ActuatorRefusal(
                    (
                        f"Not enough free CUDA memory to reserve {rg:.2f} GiB for persistent "
                        "optimizer state before starting shared-weight vLLM."
                    ),
                    code="out_of_memory",
                    facts={"reserve_gib": round(rg, 3)},
                ) from exc
        _, phys_total = torch.cuda.mem_get_info(device_idx)
        eff_free = _effective_free_cuda_bytes(device_idx, vram_limit_bytes)
        usable = eff_free - (1 << 30)
        fits = usable / float(phys_total)
        budget_total = (
            min(int(phys_total), int(vram_limit_bytes))
            if vram_limit_bytes is not None
            else int(phys_total)
        )
        if fits <= 0.0 or (usable / float(budget_total) if budget_total > 0 else 0.0) < 0.1:
            fg = eff_free / float(1 << 30)
            rg = int(reserve_bytes) / float(1 << 30)
            raise ActuatorRefusal(
                (
                    f"Only {fg:.2f} GiB is free after reserving {rg:.2f} GiB for optimizer "
                    "state; not enough VRAM for shared-weight vLLM."
                ),
                code="out_of_memory",
                facts={
                    "free_gib": round(fg, 3),
                    "reserve_gib": round(rg, 3),
                    "fits_fraction": round(fits, 4),
                },
            )

        util = min(float(gpu_memory_utilization), fits)
        eff_bt = max(
            int(max_num_batched_tokens),
            min(int(max_model_len), 8192) if max_model_len is not None else 0,
            int(max_num_seqs) if (max_num_seqs is not None and int(max_num_seqs) > 0) else 0,
        )
        supported = _vllm_supported_kwargs(LLM)
        llm_kwargs: dict[str, Any] = {
            "model": str(root),
            "tokenizer": str(root),
            "dtype": dtype_str,
            "seed": int(seed),
            "gpu_memory_utilization": util,
            "max_num_batched_tokens": eff_bt,
            "distributed_executor_backend": "uni",
            "tensor_parallel_size": 1,
            "enforce_eager": True,
            "enable_prefix_caching": False,
            "enable_sleep_mode": False,
            "logprobs_mode": "processed_logprobs",
            "trust_remote_code": bool(trust_remote_code),
            **({"max_model_len": int(max_model_len)} if max_model_len is not None else {}),
            **(
                {"max_num_seqs": int(max_num_seqs)}
                if (max_num_seqs is not None and int(max_num_seqs) > 0)
                else {}
            ),
            **(
                {"enable_extensible_kv_cache": False}
                if "enable_extensible_kv_cache" in supported
                else {}
            ),
            **(
                {"return_sampling_mask": bool(return_sampling_mask)}
                if "return_sampling_mask" in supported
                else {}
            ),
        }
        if norm_lora is not None:
            llm_kwargs.update(
                {
                    "enable_lora": True,
                    "max_lora_rank": int(norm_lora["max_lora_rank"]),
                    "max_loras": 1,
                    "max_cpu_loras": 2,
                    **({"lora_dtype": dtype_str} if "lora_dtype" in supported else {}),
                }
            )
        llm = LLM(**llm_kwargs)
    finally:
        if hold is not None:
            del hold
        torch.cuda.empty_cache()

    handle: SharedVLLMHandle | None = None
    try:
        runner, vllm_model = _extract_runner_and_model(llm)
        _import_model_code(config, trust_remote_code=bool(trust_remote_code))
        from_cfg: dict[str, Any] = {
            "trust_remote_code": bool(trust_remote_code),
            ("dtype" if hasattr(config, "dtype") else "torch_dtype"): torch_dtype,
            **(
                {"attn_implementation": attn_implementation}
                if attn_implementation is not None
                else {}
            ),
        }
        with torch.device("meta"):
            policy = AutoModelForCausalLM.from_config(config, **from_cfg)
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
            lora_enabled=norm_lora is not None,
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
    global _SHARED_GENERATION_BASE_CLS
    if _SHARED_GENERATION_BASE_CLS is not None:
        return _SHARED_GENERATION_BASE_CLS
    from trl.generation.vllm_generation import VLLMGeneration

    class _SharedWeightVLLMGeneration(VLLMGeneration):
        def __init__(
            self, *args: Any, _actuator_shared_handle: SharedVLLMHandle | None = None, **kwargs: Any
        ) -> None:
            if _actuator_shared_handle is None:
                raise RuntimeError(
                    "_SharedWeightVLLMGeneration requires an active SharedVLLMHandle."
                )
            self._actuator_shared_handle = _actuator_shared_handle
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
            eng = getattr(self.llm, "llm_engine", None)
            ecfg = getattr(eng, "model_config", None) or getattr(
                getattr(eng, "vllm_config", None), "model_config", None
            )
            if (
                ecfg is not None
                and hasattr(ecfg, "return_sampling_mask")
                and want_mask != bool(getattr(ecfg, "return_sampling_mask", False))
            ):
                actual = bool(getattr(ecfg, "return_sampling_mask", False))
                raise ActuatorRefusal(
                    (
                        f"Shared-weight vLLM engine return_sampling_mask ({actual}) disagrees "
                        f"with trainer ({want_mask})."
                    ),
                    code="incompatible",
                    facts={
                        "expected_return_sampling_mask": want_mask,
                        "engine_return_sampling_mask": actual,
                    },
                )
            self.accelerator.wait_for_everyone()

        def sync_weights(self) -> None:
            handle = self._actuator_shared_handle
            if handle.lora_enabled:
                handle.sync_lora_weights(self.model)
            else:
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
def intercept_shared_vllm_generation(handle: SharedVLLMHandle | None) -> Iterator[None]:
    """Temporarily route TRL ``VLLMGeneration`` construction to *handle* (re-entrant)."""
    if handle is None:
        yield
        return
    import trl.generation.vllm_generation as vllm_gen_mod

    base_cls = _shared_vllm_generation_base()

    def _bound_init(self: Any, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("_actuator_shared_handle", handle)
        super(bound_cls, self).__init__(*args, **kwargs)

    bound_cls = type("_BoundSharedWeightVLLMGeneration", (base_cls,), {"__init__": _bound_init})
    patched: list[tuple[Any, str, Any]] = [
        (vllm_gen_mod, "VLLMGeneration", vllm_gen_mod.VLLMGeneration)
    ]
    try:
        setattr(vllm_gen_mod, "VLLMGeneration", bound_cls)
        for mod_name in _PATCHABLE_TRAINER_MODULES:
            mod = sys.modules.get(mod_name)
            if mod is not None and hasattr(mod, "VLLMGeneration"):
                patched.append((mod, "VLLMGeneration", mod.VLLMGeneration))
                setattr(mod, "VLLMGeneration", bound_cls)
        yield
    finally:
        for mod, attr, original in reversed(patched):
            setattr(mod, attr, original)


def install_shared_vllm_generation(trainer: Any, handle: SharedVLLMHandle) -> Any:
    """Ensure *trainer* uses :class:`_SharedWeightVLLMGeneration` backed by *handle*."""
    gen = getattr(trainer, "vllm_generation", None)
    if is_shared_vllm_generation(gen):
        if gen._actuator_shared_handle is not handle:
            raise RuntimeError(
                "Trainer vllm_generation is already bound to a different SharedVLLMHandle."
            )
        return gen
    gen_llm = getattr(gen, "llm", None)
    target_llm = (
        gen_llm._actuator_shared_handle.llm if isinstance(gen_llm, _LoRAForwardingLLM) else gen_llm
    )
    if gen is not None and target_llm is not handle.llm:
        raise RuntimeError(
            (
                "Trainer already constructed an independent vllm.LLM instance; wrap "
                "construction with intercept_shared_vllm_generation(handle)."
            )
        )
    if gen is not None:
        gen._actuator_shared_handle = handle
        gen.llm = _LoRAForwardingLLM(handle) if handle.lora_enabled else handle.llm
        gen.enable_sleep_mode = False
        gen._llm_weights_sleeping = False
        gen.__class__ = _shared_vllm_generation_base()
        return gen
    return None


def _materialize_state_dict_mapping(raw_state: Mapping[str, Any]) -> dict[str, Any]:
    import torch

    out = dict[str, Any]()
    seen_ptrs = set[int]()
    for key, val in raw_state.items():
        if not isinstance(val, torch.Tensor):
            out[key] = val
            continue
        st = val.untyped_storage()
        ptr = int(st.data_ptr())
        needs_copy = (
            int(st.nbytes()) != int(val.numel()) * int(val.element_size())
            or int(val.storage_offset()) != 0
            or not val.is_contiguous()
            or (ptr != 0 and ptr in seen_ptrs)
        )
        if needs_copy:
            out[key] = val.detach().to("cpu", copy=True)
        else:
            out[key] = val.detach()
            if ptr != 0:
                seen_ptrs.add(ptr)
    return out


def save_shared_checkpoint_model(
    trainer: Any, output_dir: str | Path | None = None, state_dict: Mapping[str, Any] | None = None
) -> None:
    """Save a checkpoint for a shared-vLLM trainer without triggering ``safetensors`` alias errors."""
    import torch
    from actuator.recipes.pipeline import materialize_shared_state_dict

    target_dir = str(output_dir if output_dir is not None else trainer.args.output_dir)
    os.makedirs(target_dir, exist_ok=True)
    logger.info("Saving shared-vLLM model checkpoint to %s", target_dir)
    accel = getattr(trainer, "accelerator", None)
    model = (
        accel.unwrap_model(trainer.model, keep_torch_compile=False)
        if accel is not None
        else _unwrap_compiled_or_ddp(trainer.model)
    )
    save_fn = getattr(model, "save_pretrained", None)
    if hasattr(model, "peft_config") and callable(save_fn):
        save_fn(
            target_dir,
            safe_serialization=True,
            **({"state_dict": state_dict} if state_dict is not None else {}),
        )
    else:
        safe_state = (
            materialize_shared_state_dict(model)
            if state_dict is None
            else _materialize_state_dict_mapping(state_dict)
        )
        if callable(save_fn):
            save_fn(target_dir, state_dict=safe_state, safe_serialization=True)
        else:
            import safetensors.torch

            safetensors.torch.save_file(
                safe_state, os.path.join(target_dir, "model.safetensors"), metadata={"format": "pt"}
            )
    tok = getattr(trainer, "processing_class", None) or getattr(
        getattr(trainer, "data_collator", None), "tokenizer", None
    )
    if tok is not None and callable(getattr(tok, "save_pretrained", None)):
        tok.save_pretrained(target_dir)
    torch.save(trainer.args, os.path.join(target_dir, "training_args.bin"))


def _iter_checkpoint_tensors(source: str | Path | Mapping[str, Any]) -> Iterator[tuple[str, Any]]:
    import torch

    if isinstance(source, Mapping):
        yield from ((str(k), v) for k, v in source.items())
        return
    ckpt = Path(source)
    single = ckpt / "model.safetensors"
    if single.is_file():
        import safetensors.torch

        yield from safetensors.torch.load_file(str(single), device="cpu").items()
        return
    idx_p = ckpt / "model.safetensors.index.json"
    if idx_p.is_file():
        import safetensors.torch

        for shard in sorted(
            set(json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"].values())
        ):
            yield from safetensors.torch.load_file(str(ckpt / str(shard)), device="cpu").items()
        return
    sbin = ckpt / "pytorch_model.bin"
    if sbin.is_file():
        loaded = torch.load(str(sbin), map_location="cpu", weights_only=True)
        if isinstance(loaded, Mapping):
            yield from loaded.items()
            return
    bidx = ckpt / "pytorch_model.bin.index.json"
    if bidx.is_file():
        for shard in sorted(
            set(json.loads(bidx.read_text(encoding="utf-8"))["weight_map"].values())
        ):
            loaded = torch.load(str(ckpt / str(shard)), map_location="cpu", weights_only=True)
            if isinstance(
                (loaded),
                Mapping,
            ):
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
    sf = ckpt / "adapter_model.safetensors"
    if sf.is_file():
        import safetensors.torch

        return dict(safetensors.torch.load_file(str(sf), device="cpu"))
    bf = ckpt / "adapter_model.bin"
    if bf.is_file():
        loaded = torch.load(str(bf), map_location="cpu", weights_only=True)
        if isinstance(loaded, Mapping):
            return {str(k): v for k, v in loaded.items() if isinstance(v, torch.Tensor)}
    raise FileNotFoundError(f"No supported PEFT adapter checkpoint weights found in {ckpt}.")


def load_shared_weights_inplace(
    model: Any, source: str | Path | Mapping[str, Any], *, handle: SharedVLLMHandle | None = None
) -> dict[str, Any]:
    """Load checkpoint weights into *model* via in-place ``.copy_()`` to preserve vLLM aliasing."""
    import torch

    unwrapped = _unwrap_compiled_or_ddp(model)
    if hasattr(unwrapped, "peft_config"):
        from peft import set_peft_model_state_dict

        active = _resolve_active_adapter_name(unwrapped)
        adapter_state = _load_peft_adapter_state_dict(source)
        if not adapter_state:
            raise RuntimeError(
                f"Empty PEFT adapter checkpoint loaded from {source!r} for shared-vLLM model."
            )
        incompat = set_peft_model_state_dict(unwrapped, adapter_state, adapter_name=active)
        unexpected = list(getattr(incompat, "unexpected_keys", ()) or ())
        missing_a = [
            k
            for k in (getattr(incompat, "missing_keys", ()) or ())
            if f".{active}." in k and (".lora_" in k or ".lora_embedding_" in k)
        ]
        if unexpected or missing_a:
            raise RuntimeError(
                (
                    "Incomplete PEFT adapter reload into shared-vLLM model: missing_adapter="
                    f"{missing_a[:8]}, unexpected={unexpected[:8]}."
                )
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
    loaded_ptrs = set[int]()
    loaded_keys = set[str]()
    unexpected = list[str]()
    with torch.no_grad():
        for key, tensor in _iter_checkpoint_tensors(source):
            if not isinstance(tensor, torch.Tensor):
                continue
            if key in param_map:
                param = param_map[key]
                if tuple(param.shape) != tuple(tensor.shape):
                    raise RuntimeError(
                        (
                            f"In-place checkpoint load shape mismatch for {key!r}: "
                            f"{tuple(tensor.shape)} vs {tuple(param.shape)}."
                        )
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
        n
        for n, p in param_map.items()
        if n not in loaded_keys and int(p.data_ptr()) not in loaded_ptrs
    ]
    if missing:
        raise RuntimeError(
            f"Incomplete in-place checkpoint load into shared-vLLM model; missing: {missing[:8]}."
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

    def _save(self: Any, output_dir: str | None = None, state_dict: Any = None) -> None:
        if get_shared_vllm_handle(self.model) is not None:
            save_shared_checkpoint_model(self, output_dir=output_dir, state_dict=state_dict)
            return
        super(sub_cls, self)._save(output_dir=output_dir, state_dict=state_dict)

    def _load_from_checkpoint(self: Any, resume_from_checkpoint: str, model: Any = None) -> None:
        target = self.model if model is None else model
        if get_shared_vllm_handle(target) is not None:
            load_shared_weights_inplace(target, resume_from_checkpoint)
            return
        super(sub_cls, self)._load_from_checkpoint(resume_from_checkpoint, model=model)

    def _load_best_model(self: Any) -> None:
        best_ckpt = getattr(self.state, "best_model_checkpoint", None)
        if get_shared_vllm_handle(self.model) is not None and best_ckpt:
            load_shared_weights_inplace(self.model, best_ckpt)
            return
        super(sub_cls, self)._load_best_model()

    cls_name = f"SharedVLLM{base_cls.__name__}"
    sub_cls = type(
        cls_name,
        (base_cls,),
        {
            "__module__": __name__,
            "__qualname__": cls_name,
            "_actuator_handles_shared_vllm_checkpoints": True,
            "_save": _save,
            "_load_from_checkpoint": _load_from_checkpoint,
            "_load_best_model": _load_best_model,
        },
    )
    _SHARED_TRAINER_CLS_CACHE[base_cls] = sub_cls
    return sub_cls
