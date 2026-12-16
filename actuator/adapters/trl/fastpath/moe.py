"""Model-agnostic MoE long-context memory helpers: sequence-chunked MoE MLP and PLE CPU offload.

Provides two composable, architecture-agnostic runtime utilities discovered structurally without
model-name whitelists:

1. :func:`patch_chunked_moe_mlp` / :func:`unpatch_chunked_moe_mlp`: slices sparse MoE MLP
   forwards along the sequence dimension into bounded chunks (with non-reentrant activation
   checkpointing during gradient computation) to cap grouped-GEMM backward activation spikes on
   long contexts while preserving bit-exact forward and backward outputs.
2. :func:`build_ple_cpu_load_kwargs` / :func:`ensure_ple_on_cpu`: detects large per-layer or
   n-gram/engram embedding tables (``ple_layer_ids`` / ``engram_layer_ids`` /
   ``ngram_embedding`` / ``engram_embedding`` / ``per_layer_token_embd`` /
   ``embed_tokens_per_layer``) and keeps them frozen in host CPU RAM while placing all active
   layers on the target CUDA device.

No heavy ML libraries are imported at module load time.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "build_ple_cpu_load_kwargs",
    "ensure_ple_on_cpu",
    "patch_chunked_moe_mlp",
    "unpatch_chunked_moe_mlp",
]

_MOE_CHUNK_STATE_ATTR = "_actuator_moe_chunk_state"
_PLE_OFFLOAD_NAME_TOKENS: tuple[str, ...] = (
    "ngram_embedding",
    "engram_embedding",
    "per_layer_token_embd",
    "embed_tokens_per_layer",
)


def _is_sparse_moe_mlp(module: Any) -> bool:
    """Return True for leaf sparse MoE MLP blocks owning both routing and expert submodules."""
    children = getattr(module, "_modules", None)
    if not isinstance(children, dict):
        return False
    has_experts = "experts" in children and children["experts"] is not None
    has_router = any(
        key in children and children[key] is not None for key in ("gate", "router")
    )
    return has_experts and has_router


def patch_chunked_moe_mlp(model: Any, *, chunk_size: int = 16384) -> dict[str, Any]:
    """Slice sparse MoE MLP blocks along sequence dim to bound long-context backward VRAM.

    Saves each module's original ``forward`` so :func:`unpatch_chunked_moe_mlp` restores the
    model cleanly. Calling again with a new ``chunk_size`` restores first before re-patching.
    """
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 0:
        raise ValueError(f"chunk_size must be a non-negative integer, got {chunk_size!r}")

    if getattr(model, _MOE_CHUNK_STATE_ATTR, None) is not None:
        unpatch_chunked_moe_mlp(model)

    if chunk_size == 0:
        return {
            "active": False,
            "modules": 0,
            "chunk_size": 0,
            "why_not": "disabled (moe_chunk_size: 0)",
        }

    import torch
    import torch.utils.checkpoint as torch_checkpoint

    saved: list[tuple[str, Any, bool, Any]] = []
    for mod_name, mod in model.named_modules():
        if not _is_sparse_moe_mlp(mod):
            continue
        had_attr = "forward" in mod.__dict__
        saved_attr = mod.__dict__.get("forward")
        orig_forward = mod.forward

        def _chunked_forward(
            hidden_states: Any,
            *args: Any,
            _orig: Any = orig_forward,
            _chunk: int = chunk_size,
            **kwargs: Any,
        ) -> Any:
            if (
                args
                or kwargs
                or not isinstance(hidden_states, torch.Tensor)
                or hidden_states.ndim != 3
                or int(hidden_states.shape[1]) <= _chunk
            ):
                return _orig(hidden_states, *args, **kwargs)
            batch_size = int(hidden_states.shape[0])
            seq_len = int(hidden_states.shape[1])
            use_ckpt = bool(torch.is_grad_enabled() and hidden_states.requires_grad)
            outs: list[Any] = []
            chunk_lens: list[int] = []
            for start in range(0, seq_len, _chunk):
                end = min(seq_len, start + _chunk)
                sub = hidden_states[:, start:end, :]
                chunk_lens.append(end - start)
                if batch_size > 1:
                    sub = sub.contiguous()
                if use_ckpt:
                    outs.append(torch_checkpoint.checkpoint(_orig, sub, use_reentrant=False))
                else:
                    outs.append(_orig(sub))
            if isinstance(outs[0], tuple):
                merged: list[Any] = []
                total_toks = float(sum(chunk_lens))
                for slot in range(len(outs[0])):
                    slot_vals = [o[slot] for o in outs]
                    if all(v is None for v in slot_vals):
                        merged.append(None)
                    elif isinstance(slot_vals[0], torch.Tensor):
                        if slot_vals[0].ndim == 0:
                            weighted = sum(
                                v * (clen / total_toks)
                                for v, clen in zip(slot_vals, chunk_lens, strict=True)
                            )
                            merged.append(weighted)
                        elif slot_vals[0].ndim >= 3:
                            merged.append(torch.cat(slot_vals, dim=1))
                        elif (
                            slot_vals[0].ndim == 2
                            and batch_size > 1
                            and all(v.shape[0] % batch_size == 0 for v in slot_vals)
                        ):
                            reshaped = [
                                v.reshape(batch_size, -1, v.shape[-1]) for v in slot_vals
                            ]
                            merged.append(
                                torch.cat(reshaped, dim=1).reshape(-1, slot_vals[0].shape[-1])
                            )
                        elif (
                            slot_vals[0].ndim == 1
                            and batch_size > 1
                            and all(v.shape[0] % batch_size == 0 for v in slot_vals)
                        ):
                            reshaped_1d = [v.reshape(batch_size, -1) for v in slot_vals]
                            merged.append(torch.cat(reshaped_1d, dim=1).reshape(-1))
                        else:
                            merged.append(torch.cat(slot_vals, dim=0))
                    else:
                        merged.append(slot_vals)
                return tuple(merged)
            return torch.cat(outs, dim=1)

        mod.forward = _chunked_forward
        saved.append((mod_name, mod, had_attr, saved_attr))

    if not saved:
        return {
            "active": False,
            "modules": 0,
            "chunk_size": chunk_size,
            "why_not": "no sparse MoE MLP modules discovered on this model",
        }

    setattr(model, _MOE_CHUNK_STATE_ATTR, saved)
    return {
        "active": True,
        "modules": len(saved),
        "chunk_size": chunk_size,
        "why_not": None,
    }


def unpatch_chunked_moe_mlp(model: Any) -> dict[str, Any]:
    """Restore every sparse MoE MLP module patched by :func:`patch_chunked_moe_mlp`."""
    saved = getattr(model, _MOE_CHUNK_STATE_ATTR, None)
    if not saved:
        return {"active": False, "restored": 0}
    restored = 0
    try:
        for _name, mod, had_attr, saved_attr in saved:
            if had_attr:
                mod.forward = saved_attr
            else:
                mod.__dict__.pop("forward", None)
            restored += 1
    finally:
        if hasattr(model, _MOE_CHUNK_STATE_ATTR):
            delattr(model, _MOE_CHUNK_STATE_ATTR)
    return {"active": False, "restored": restored}


def _is_ple_name(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in _PLE_OFFLOAD_NAME_TOKENS)


def _is_ple_leaf(mod_name: str) -> bool:
    low = mod_name.lower()
    return any(low.endswith(tok) for tok in _PLE_OFFLOAD_NAME_TOKENS)


def _build_explicit_ple_device_map(
    config: Any,
    target_idx: int,
    *,
    trust_remote_code: bool = False,
) -> dict[str, int | str] | None:
    import torch
    from transformers import AutoModelForCausalLM

    loaders: list[Any] = [AutoModelForCausalLM]
    try:
        from transformers import AutoModelForImageTextToText

        loaders.append(AutoModelForImageTextToText)
    except ImportError:
        pass

    meta_model = None
    last_exc: Exception | None = None
    for loader_cls in loaders:
        try:
            with torch.device("meta"):
                meta_model = loader_cls.from_config(
                    config,
                    trust_remote_code=trust_remote_code,
                )
            break
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
    if meta_model is None:
        logger.warning("Explicit PLE device_map construction failed (%s); falling back.", last_exc)
        return None

    dm: dict[str, int | str] = {}
    found_ple = False
    for mod_name, mod in meta_model.named_modules():
        if not mod_name:
            continue
        has_ple_state = any(_is_ple_name(pn) for pn, _ in mod.named_parameters()) or any(
            _is_ple_name(bn) for bn, _ in mod.named_buffers()
        )
        if has_ple_state and not _is_ple_leaf(mod_name):
            non_persistent = getattr(mod, "_non_persistent_buffers_set", set())
            for p_name, _ in mod.named_parameters(recurse=False):
                full_key = f"{mod_name}.{p_name}"
                if _is_ple_name(full_key):
                    dm[full_key] = "cpu"
                    found_ple = True
                else:
                    dm[full_key] = target_idx
            for b_name, buf in mod.named_buffers(recurse=False):
                if buf is None or b_name in non_persistent:
                    continue
                full_key = f"{mod_name}.{b_name}"
                if _is_ple_name(full_key):
                    dm[full_key] = "cpu"
                    found_ple = True
                else:
                    dm[full_key] = target_idx
            continue
        parts = mod_name.split(".")
        if any(".".join(parts[:i]) in dm for i in range(1, len(parts))):
            continue
        if _is_ple_leaf(mod_name):
            dm[mod_name] = "cpu"
            found_ple = True
        else:
            dm[mod_name] = target_idx

    if not found_ple:
        return None

    uncovered = [
        k
        for k in meta_model.state_dict()
        if k not in dm and not any(k.startswith(f"{entry}.") for entry in dm)
    ]
    if uncovered:
        logger.warning(
            "Explicit PLE device_map missed %d key(s) (e.g. %s); falling back to auto.",
            len(uncovered),
            uncovered[:4],
        )
        return None
    return dm


def build_ple_cpu_load_kwargs(
    config: Any,
    target_device: Any = "cuda:0",
    *,
    trust_remote_code: bool = False,
    max_gpu_memory_gib: int | None = None,
) -> dict[str, Any]:
    """Return ``from_pretrained`` placement kwargs keeping PLE/engram tables in CPU RAM.

    Returns an empty dict when ``config`` declares neither ``ple_layer_ids`` nor
    ``engram_layer_ids``, or when ``target_device`` is not CUDA.
    """
    import torch

    dev = torch.device(target_device)
    if dev.type != "cuda":
        return {}
    text_cfg = (
        config.get_text_config()
        if hasattr(config, "get_text_config")
        else getattr(config, "text_config", config)
    )
    ple_layer_ids = (
        getattr(text_cfg, "ple_layer_ids", None)
        or getattr(config, "ple_layer_ids", None)
        or []
    )
    engram_layer_ids = (
        getattr(text_cfg, "engram_layer_ids", None)
        or getattr(config, "engram_layer_ids", None)
        or []
    )
    if not ple_layer_ids and not engram_layer_ids:
        return {}

    target_idx = 0 if dev.index is None else int(dev.index)
    explicit = _build_explicit_ple_device_map(
        config, target_idx, trust_remote_code=trust_remote_code
    )
    if explicit is not None:
        return {"device_map": explicit}

    n_gpus = int(torch.cuda.device_count()) if torch.cuda.is_available() else target_idx + 1
    if max_gpu_memory_gib is not None:
        gpu_cap = max(1, int(max_gpu_memory_gib))
    elif torch.cuda.is_available() and target_idx < torch.cuda.device_count():
        _, total_b = torch.cuda.mem_get_info(target_idx)
        total_gib = int(total_b // (1024**3))
        gpu_cap = max(8, min(int(total_gib * 0.88), 86))
    else:
        gpu_cap = 86

    max_memory: dict[int | str, str] = {"cpu": "512GiB"}
    for idx in range(max(n_gpus, target_idx + 1)):
        max_memory[idx] = f"{gpu_cap}GiB" if idx == target_idx else "0GiB"
    return {"device_map": "auto", "max_memory": max_memory}


def ensure_ple_on_cpu(model: Any, *, execution_device: Any = None) -> list[str]:
    """Ensure every discovered PLE/n-gram embedding table stays frozen in plain CPU RAM."""
    import torch
    from torch import nn

    offloaded: list[str] = []
    moved_any = False
    exec_dev = torch.device(execution_device) if execution_device is not None else None

    try:
        from accelerate.hooks import remove_hook_from_module
    except Exception:  # noqa: BLE001
        remove_hook_from_module = None

    def _materialize_from_hook(
        mod: nn.Module,
        hook: Any,
        dest_dev: torch.device,
        *,
        only_ple_prefix: str | None = None,
    ) -> None:
        weights_map = getattr(hook, "weights_map", None)
        if weights_map is None:
            return
        for p_name, param in list(mod.named_parameters(recurse=False)):
            full = f"{only_ple_prefix}.{p_name}" if only_ple_prefix else p_name
            if only_ple_prefix is not None and not _is_ple_name(full):
                continue
            if param.is_meta and p_name in weights_map:
                mod.register_parameter(
                    p_name, nn.Parameter(weights_map[p_name].to(dest_dev), requires_grad=False)
                )
        non_persistent = getattr(mod, "_non_persistent_buffers_set", set())
        for b_name, buf in list(mod.named_buffers(recurse=False)):
            full = f"{only_ple_prefix}.{b_name}" if only_ple_prefix else b_name
            if only_ple_prefix is not None and not _is_ple_name(full):
                continue
            if buf is not None and buf.is_meta and b_name in weights_map:
                mod.register_buffer(
                    b_name,
                    weights_map[b_name].to(dest_dev),
                    persistent=(b_name not in non_persistent),
                )

    def _is_ple_path(name: str) -> bool:
        return bool(name) and _is_ple_name(name)

    kept_offload_hooks: set[str] = set()
    if remove_hook_from_module is not None:
        for mod_name, mod in model.named_modules():
            hook = getattr(mod, "_hf_hook", None)
            if hook is None:
                continue
            if _is_ple_path(mod_name):
                _materialize_from_hook(mod, hook, torch.device("cpu"))
                try:
                    remove_hook_from_module(mod)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Could not remove offload hook from %s: %s", mod_name, exc)
                continue
            has_direct_ple = any(
                _is_ple_name(f"{mod_name}.{p}" if mod_name else p)
                for p, _ in mod.named_parameters(recurse=False)
            ) or any(
                _is_ple_name(f"{mod_name}.{b}" if mod_name else b)
                for b, _ in mod.named_buffers(recurse=False)
            )
            if has_direct_ple:
                _materialize_from_hook(
                    mod, hook, torch.device("cpu"), only_ple_prefix=mod_name
                )
            hook_offloads = bool(getattr(hook, "offload", False))
            non_ple_params = [
                p
                for p_name, p in mod.named_parameters(recurse=False)
                if not _is_ple_name(f"{mod_name}.{p_name}" if mod_name else p_name)
            ]
            has_offloaded = (
                any(p.is_meta for p in non_ple_params)
                if exec_dev is None
                else (
                    exec_dev.type == "cuda"
                    and any(p.is_meta or p.device != exec_dev for p in non_ple_params)
                )
            )
            if hook_offloads and has_offloaded:
                kept_offload_hooks.add(mod_name)
                continue
            try:
                remove_hook_from_module(mod)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not remove offload hook from %s: %s", mod_name, exc)

    offloaded_set: set[str] = set()
    for mod_name, mod in model.named_modules():
        if getattr(mod, "_actuator_frozen_table", False):
            if mod_name and mod_name not in offloaded_set:
                offloaded_set.add(mod_name)
                offloaded.append(mod_name)
            continue
        if _is_ple_path(mod_name):
            for p_name, param in list(mod.named_parameters(recurse=False)):
                if param.is_meta:
                    raise RuntimeError(
                        f"PLE/n-gram parameter {mod_name}.{p_name} remained on meta device; "
                        "expected materialized CPU tensor."
                    )
                param.requires_grad_(False)
                if param.device.type != "cpu":
                    mod.register_parameter(
                        p_name, nn.Parameter(param.detach().to("cpu"), requires_grad=False)
                    )
                    moved_any = True
            non_persistent = getattr(mod, "_non_persistent_buffers_set", set())
            for b_name, buf in list(mod.named_buffers(recurse=False)):
                if buf is None:
                    continue
                if buf.is_meta:
                    raise RuntimeError(
                        f"PLE/n-gram buffer {mod_name}.{b_name} remained on meta device; "
                        "expected materialized CPU tensor."
                    )
                if buf.device.type != "cpu":
                    mod.register_buffer(
                        b_name, buf.to("cpu"), persistent=(b_name not in non_persistent)
                    )
                    moved_any = True
            parts = mod_name.split(".")
            if not any(".".join(parts[:i]) in offloaded_set for i in range(1, len(parts))):
                offloaded_set.add(mod_name)
                offloaded.append(mod_name)
            continue

        for p_name, param in list(mod.named_parameters(recurse=False)):
            full = f"{mod_name}.{p_name}" if mod_name else p_name
            if not _is_ple_name(full):
                continue
            if param.is_meta:
                raise RuntimeError(
                    f"PLE/n-gram parameter {full} remained on meta device; "
                    "expected materialized CPU tensor."
                )
            param.requires_grad_(False)
            if param.device.type != "cpu":
                mod.register_parameter(
                    p_name, nn.Parameter(param.detach().to("cpu"), requires_grad=False)
                )
                moved_any = True
            if full not in offloaded_set:
                offloaded_set.add(full)
                offloaded.append(full)
        non_persistent = getattr(mod, "_non_persistent_buffers_set", set())
        for b_name, buf in list(mod.named_buffers(recurse=False)):
            full = f"{mod_name}.{b_name}" if mod_name else b_name
            if buf is None or not _is_ple_name(full):
                continue
            if buf.is_meta:
                raise RuntimeError(
                    f"PLE/n-gram buffer {full} remained on meta device; "
                    "expected materialized CPU tensor."
                )
            if buf.device.type != "cpu":
                mod.register_buffer(
                    b_name, buf.to("cpu"), persistent=(b_name not in non_persistent)
                )
                moved_any = True
            if full not in offloaded_set:
                offloaded_set.add(full)
                offloaded.append(full)

    if exec_dev is not None and exec_dev.type == "cuda":
        for mod_name, mod in model.named_modules():
            if (
                _is_ple_path(mod_name)
                or mod_name in kept_offload_hooks
                or getattr(mod, "_actuator_frozen_table", False)
            ):
                continue
            if getattr(getattr(mod, "_hf_hook", None), "offload", False):
                continue
            for b_name, buf in list(mod.named_buffers(recurse=False)):
                full = f"{mod_name}.{b_name}" if mod_name else b_name
                if _is_ple_name(full):
                    continue
                if buf is not None and not buf.is_meta and buf.device != exec_dev:
                    non_persistent = getattr(mod, "_non_persistent_buffers_set", set())
                    mod.register_buffer(
                        b_name, buf.to(exec_dev), persistent=(b_name not in non_persistent)
                    )

    if moved_any and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return offloaded
