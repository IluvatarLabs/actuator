"""MoE MLPs run in sequence chunks, and per-layer embedding tables loaded into host memory."""

from __future__ import annotations

from typing import Any

from actuator.adapters.trl.fastpath._patch import Patches, inactive

_CHUNK_STATE = "_actuator_moe_chunk_state"
_TABLE_NAMES = (
    "ngram_embedding",
    "engram_embedding",
    "per_layer_token_embd",
    "embed_tokens_per_layer",
    "ple_embedding",
)


# --- Sequence-chunked MoE MLPs ---


def _merge(chunks: list[Any], lengths: list[int], batch: int) -> Any:
    """Join one output of an MLP's chunks along the sequence."""
    import torch

    first = chunks[0]
    if isinstance(first, tuple):
        return tuple(_merge(list(part), lengths, batch) for part in zip(*chunks, strict=True))
    if not isinstance(first, torch.Tensor):
        return None if first is None else chunks
    if first.ndim == 0:  # a mean over tokens
        weighted = (c * (n / sum(lengths)) for c, n in zip(chunks, lengths, strict=True))
        return sum(weighted)
    if first.ndim >= 3:
        return torch.cat(chunks, dim=1)
    if batch > 1 and all(c.shape[0] % batch == 0 for c in chunks):  # (batch * tokens, ...)
        rows = [c.reshape(batch, -1, *c.shape[1:]) for c in chunks]
        return torch.cat(rows, dim=1).flatten(0, 1)
    return torch.cat(chunks, dim=0)


def _chunked(run: Any, chunk_size: int) -> Any:
    import torch
    from torch.utils.checkpoint import checkpoint

    def forward(hidden_states: Any, *args: Any, **kwargs: Any) -> Any:
        if args or kwargs or hidden_states.ndim != 3 or hidden_states.shape[1] <= chunk_size:
            return run(hidden_states, *args, **kwargs)
        replay = torch.is_grad_enabled() and hidden_states.requires_grad
        pieces = hidden_states.split(chunk_size, dim=1)
        chunks = [
            checkpoint(run, piece, use_reentrant=False) if replay else run(piece)
            for piece in (p.contiguous() for p in pieces)
        ]
        return _merge(chunks, [p.shape[1] for p in pieces], hidden_states.shape[0])

    return forward


def patch_chunked_moe_mlp(model: Any, *, chunk_size: int = 16384) -> dict[str, Any]:
    """Slice sparse MoE MLP blocks along sequence dim to bound long-context backward VRAM."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 0:
        raise ValueError(f"chunk_size must be a non-negative integer, got {chunk_size!r}")
    unpatch_chunked_moe_mlp(model)
    if chunk_size == 0:
        return inactive("disabled (moe_chunk_size: 0)", chunk_size=0)
    mlps = [
        module
        for module in model.modules()
        if hasattr(module, "experts") and (hasattr(module, "gate") or hasattr(module, "router"))
    ]
    if not mlps:
        why = "no sparse MoE MLP modules discovered on this model"
        return inactive(why, chunk_size=chunk_size)
    patches = Patches()
    for mlp in mlps:
        patches.set(mlp, "forward", _chunked(mlp.forward, chunk_size))
    setattr(model, _CHUNK_STATE, (patches, len(mlps)))
    return {"active": True, "modules": len(mlps), "chunk_size": chunk_size, "why_not": None}


def unpatch_chunked_moe_mlp(model: Any) -> dict[str, Any]:
    """Restore every sparse MoE MLP module patched by :func:`patch_chunked_moe_mlp`."""
    patches, count = vars(model).pop(_CHUNK_STATE, (Patches(), 0))
    patches.undo()
    return {"active": False, "restored": count}


# --- training.ple_cpu_offload ---


def is_table_name(name: str) -> bool:
    return any(token in name.lower() for token in _TABLE_NAMES)


def _tables_on_cpu(module: Any, path: str, card: int) -> dict[str, int | str]:
    """accelerate's device map: embedding tables on the CPU, everything else on ``card``."""
    leaf = path.rpartition(".")[2]
    if leaf.lower().endswith(_TABLE_NAMES):
        return {path: "cpu"}
    below = (*module.named_parameters(), *module.named_buffers())
    if path and not any(is_table_name(name) for name, _ in below):
        return {path: card}
    prefix = f"{path}." if path else ""
    own = [prefix + n for n, _ in module.named_parameters(recurse=False)] + [
        prefix + n
        for n, _ in module.named_buffers(recurse=False)
        if n not in module._non_persistent_buffers_set
    ]
    placed = {n: "cpu" if is_table_name(n) else card for n in own}
    for name, child in module.named_children():
        placed.update(_tables_on_cpu(child, f"{path}.{name}" if path else name, card))
    return placed


def build_ple_cpu_load_kwargs(
    config: Any, target_device: Any = "cuda:0", *, trust_remote_code: bool = False
) -> dict[str, Any]:
    """``from_pretrained`` arguments that load per-layer embedding tables into host memory."""
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    card = torch.device(target_device)
    configs = (config, config.get_text_config())
    has_tables = any(
        getattr(c, name, None) for c in configs for name in ("ple_layer_ids", "engram_layer_ids")
    )
    if card.type != "cuda" or not has_tables:
        return {}
    index = card.index or 0
    for loader in (AutoModelForCausalLM, AutoModelForImageTextToText):
        if type(config) not in loader._model_mapping and not hasattr(config, "auto_map"):
            continue
        with torch.device("meta"):
            skeleton = loader.from_config(config, trust_remote_code=trust_remote_code)
        placed = _tables_on_cpu(skeleton, "", index)
        if "cpu" in placed.values():
            return {"device_map": placed}
    total = torch.cuda.mem_get_info(index)[1] // 1024**3
    room = dict.fromkeys(range(torch.cuda.device_count()), "0GiB")
    room[index] = f"{max(8, min(int(total * 0.88), 86))}GiB"
    return {"device_map": "auto", "max_memory": {"cpu": "512GiB", **room}}


def ensure_ple_on_cpu(model: Any, *, execution_device: Any = None) -> list[str]:
    """Leave the embedding tables as plain host tensors, without accelerate's hooks around them."""
    import torch
    from accelerate.hooks import remove_hook_from_module

    tables: list[str] = []
    for path, module in model.named_modules():
        if getattr(module, "_actuator_frozen_table", False):
            tables.append(path)
            continue
        own = {**module._parameters, **module._buffers}
        named = {name: f"{path}.{name}" if path else name for name in own if own[name] is not None}
        held = {name for name, full in named.items() if is_table_name(full)}
        hooked = hasattr(module, "_hf_hook")
        # A hook that brings this module's other weights to the GPU has to stay.
        if hooked and not any(own[name].is_meta for name in named.keys() - held):
            remove_hook_from_module(module)
            hooked = False
        for name, full in named.items():
            tensor = module._parameters.get(name, module._buffers.get(name))
            if name in held and tensor.is_meta:
                raise RuntimeError(f"PLE/n-gram tensor {full} remained on meta device.")
            if name in held and name in module._parameters:
                module._parameters[name] = torch.nn.Parameter(tensor.data.cpu(), False)
            elif name in held:
                module._buffers[name] = tensor.cpu()
            elif name in module._buffers and not hooked and execution_device is not None:
                module._buffers[name] = tensor.to(execution_device)
        if is_table_name(path):
            if not any(path.startswith(f"{seen}.") for seen in tables):
                tables.append(path)
        else:
            tables.extend(named[name] for name in named if name in held)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return tables
