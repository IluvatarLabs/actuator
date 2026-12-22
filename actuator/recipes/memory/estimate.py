"""Core memory estimation math: weights, activations, 3-tier offload, GRAFT, ActGRA, harness."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from actuator.recipes.memory.lora_targets import _adapted
from actuator.recipes.memory.types import (
    _BYTES,
    _GGUF_META,
    _PAIRED,
    DISTILL_BYTES,
    FULL_LOGITS,
    FUSE_SHARD,
    GIB,
    LOSS_CHUNK,
    METHOD_LOGITS,
    MLX_OVERHEAD,
    MPS_LEFT,
    MXFP4_BYTES,
    NF4_BYTES,
    OVERHEAD,
    SELF_DISTILL_BYTES,
    Estimate,
    HarnessMemoryEstimate,
    Settings,
    Share,
    Unavailable,
    _check_stored_quantization,
    _Count,
    _counted,
    _extract_shape,
    _has_counted,
    _held4,
    _layout_leaves,
    _liger_loss,
    _mlx_stored_bits,
    _mlx_stored_bytes_per_param,
    _mlx_will_fuse,
    _parted,
    _per_4bit,
    _saved,
    _Shape,
    _shape,
    _text_config,
    as_loaded,
    least_batch,
    share,
)
from actuator.recipes.optimizers import is_actgra_optimizer
from actuator.recipes.schema import offload_layers_active

_TWO_LAYER_MLP_MODEL_TYPES = frozenset(
    {
        "gpt2",
        "gpt_neo",
        "gpt_neox",
        "gptj",
        "opt",
        "bloom",
        "falcon",
        "phi",
        "mpt",
        "codegen",
        "santacoder",
    }
)
_HARNESS_MEM_OPTIONS = frozenset(
    {
        "graph_overhead_bytes",
        "trainer_settings",
        "trainer_gpu_bytes",
        "concurrent_trainers_on_gpu",
        "max_concurrent_containers",
        "container_memory_mb",
        "host_ram_reserve_bytes",
        "host_ram_bytes",
    }
)


def _base(
    shape: _Shape,
    width: int,
    quantization: str | None,
    *,
    sharded: bool = False,
    packed_mxfp4: bool = False,
    experts_4bit: bool | None = None,
) -> int:
    experts_held = (experts_4bit is True) or (experts_4bit is None and quantization is not None)
    if quantization is None:
        held = 0 if (not experts_held or shape.stored4 or sharded) else shape.expert_params
        return (
            int(held * NF4_BYTES + (shape.parameters - held) * width)
            if held
            else shape.parameters * width
        )
    if shape.mxfp4:
        held = 0 if (shape.stored4 or sharded or not experts_held) else shape.expert_params
        per = MXFP4_BYTES if packed_mxfp4 else _per_4bit(quantization)
        return int(held * per + (shape.parameters - held) * width)
    held = shape.dense_linear + (
        0 if (shape.stored4 or sharded or not experts_held) else shape.expert_params
    )
    return int(held * _per_4bit(quantization) + (shape.parameters - held) * width)


def weights(
    config: Mapping[str, Any],
    *,
    quantization: str | None = None,
    dtype: str | None = None,
    sharded: bool = False,
    experts_in_4bit: bool | None = None,
) -> int:
    """Bytes of model weights as loaded in ``dtype`` and optional 4-bit ``quantization``."""
    gguf_meta = config.get(_GGUF_META)
    if isinstance(gguf_meta, Mapping):
        return int(gguf_meta.get("total_bytes", 0))
    if _has_counted(config):
        c = _counted(config)
        width = _BYTES[dtype or c.dtype]
        if quantization is None and experts_in_4bit is not True:
            return c.parameters * width
        held = _held4(c, quantization, sharded=sharded, experts_4bit=experts_in_4bit)
        return int(held * _per_4bit(quantization) + (c.parameters - held) * width)
    shape = _shape(config)
    return _base(
        shape,
        _BYTES[dtype or shape.dtype],
        quantization,
        sharded=sharded,
        experts_4bit=experts_in_4bit,
    )


def checkpoint_dtype(config: Mapping[str, Any]) -> str:
    """Stored checkpoint precision as read by :func:`weights`."""
    return _counted(config).dtype if _has_counted(config) else _shape(config).dtype


def _activation_terms(
    shape: _Shape, s: Settings, width: int, *, quantized: bool
) -> tuple[int, int, int]:
    tokens = s.batch * (2 if s.kind in _PAIRED else 1) * s.length
    h = shape.hidden
    ple = shape.per_layer_input_hidden
    q = shape.heads * max(shape.head_dim, shape.global_head_dim)
    active_i = shape.active_intermediate
    layer = (2 * h + 10 * q + 2 * h + 8 * active_i + 12 * h + 4 * ple) * width // 2
    adapted_in = sum(a for a, _ in shape.attn_modules().values()) + (
        sum(a for a, _ in shape.mlp_modules().values()) if not shape.is_moe else 2 * h + active_i
    )
    if s.lora and not quantized and width == 2 and s.engine != "mlx":
        layer += 4 * adapted_in
    if s.lora and s.lora_merge_aware == "bf16" and s.engine != "mlx":
        layer += adapted_in * width
    working = layer * tokens
    if quantized and s.engine != "mlx":
        working += shape.max_linear_numel() * width
    if s.lora and s.lora_merge_aware == "bf16" and s.engine != "mlx":
        working += shape.max_linear_numel() * (width + 4)
    if s.kind == "reward" or _liger_loss(s):
        loss = 0
    elif s.kind == "mopd" or (s.kind == "distill" and s.on_policy):
        loss = 5 * LOSS_CHUNK * shape.vocab * 4
    elif s.kind == "distill":
        loss = DISTILL_BYTES * tokens * shape.vocab
    elif s.kind in ("self_distill", "sdpo"):
        loss = SELF_DISTILL_BYTES * tokens * shape.vocab
    elif s.kind != "sft":
        loss = int(METHOD_LOGITS.get(s.kind, FULL_LOGITS) * tokens * shape.vocab * 4)
    elif s.engine == "mlx":
        loss = min(tokens, LOSS_CHUNK) * shape.vocab * max(width, 2) * 2
    else:
        loss = 5 * LOSS_CHUNK * shape.vocab * 4
    ckpt = (
        bool(s.gradient_checkpointing)
        if s.engine == "mlx"
        else (s.gradient_checkpointing is not False)
    )
    if s.activation_offloading:
        alive = 0
        during = working
    elif ckpt:
        alive = shape.layers * tokens * (h + ple) * width
        during = working
    else:
        alive = shape.layers * layer * tokens
        during = 0
    return alive + max(during, loss), during, loss


def _apply_3tier_budget(
    *,
    base_gpu: int,
    n_layers: int,
    non_layer_bytes: int,
    layer_sizes: Sequence[int],
    frozen_table_bytes: int,
    s: Settings,
    fixed_other_gpu: int,
) -> tuple[int, int, int, int, int]:
    from actuator.recipes import hardware

    host_total = hardware.host_memory()
    gpu_cap = hardware.vram_limit_gib(s.vram_limit_gb)
    if gpu_cap is None:
        cards = hardware.training_cards(hardware.detect(), 1, vram_limit_gb=s.vram_limit_gb)
        gpu_cap = cards[0] if cards else None
    gpu_budget = int(gpu_cap * GIB) if gpu_cap is not None else None
    host_ram = 0
    ssd_mmap = 0
    gpu_frozen = frozen_table_bytes
    if frozen_table_bytes > 0:
        mode = s.engram_offload or ("auto" if s.gguf_source else "gpu")
        if mode == "ram":
            host_ram = frozen_table_bytes
            gpu_frozen = 0
        elif mode == "ssd":
            ssd_mmap = frozen_table_bytes
            gpu_frozen = 0
        elif mode == "auto":
            if gpu_budget is not None and frozen_table_bytes <= int(gpu_budget * 0.05):
                gpu_frozen = frozen_table_bytes
            elif host_total is not None and frozen_table_bytes <= int(host_total * 0.50):
                host_ram = frozen_table_bytes
                gpu_frozen = 0
            else:
                ssd_mmap = frozen_table_bytes
                gpu_frozen = 0
    if not offload_layers_active(s.offload_layers) or n_layers <= 0 or not layer_sizes:
        total_gpu = (
            non_layer_bytes + sum(layer_sizes) + gpu_frozen
            if layer_sizes
            else max(0, base_gpu - (frozen_table_bytes - gpu_frozen))
        )
        return total_gpu, host_ram, ssd_mmap, n_layers, 0
    max_layer = max(layer_sizes)
    all_layers = sum(layer_sizes)
    fixed_cost = non_layer_bytes + gpu_frozen + fixed_other_gpu
    if isinstance(s.offload_layers, int) and not isinstance(s.offload_layers, bool):
        n_offloaded = min(max(0, s.offload_layers), n_layers)
        n_resident = n_layers - n_offloaded
    elif gpu_budget is None:
        n_resident = 0
        n_offloaded = n_layers
    elif fixed_cost + all_layers <= int(gpu_budget * 0.90):
        n_resident = n_layers
        n_offloaded = 0
    else:
        avail = max(0, int(gpu_budget * 0.90) - fixed_cost - 2 * max_layer)
        used = 0
        n_resident = 0
        for sz in layer_sizes:
            if used + sz > avail:
                break
            used += sz
            n_resident += 1
        n_offloaded = n_layers - n_resident
    resident_bytes = sum(layer_sizes[:n_resident])
    pool_bytes = (2 * max_layer) if n_offloaded > 0 else 0
    offloaded_bytes = sum(layer_sizes[n_resident:])
    if offloaded_bytes > 0:
        tier2 = (
            min(offloaded_bytes, max(0, int(host_total * 0.75) - host_ram))
            if host_total is not None
            else offloaded_bytes
        )
        host_ram += tier2
        ssd_mmap += offloaded_bytes - tier2
    return (
        non_layer_bytes + gpu_frozen + resident_bytes + pool_bytes,
        host_ram,
        ssd_mmap,
        n_resident,
        n_offloaded,
    )


def _graft_branch_params(
    layers: int,
    hidden: int,
    branch_width: int,
    *,
    config: Mapping[str, Any] | None = None,
    leaves: Sequence[tuple[str, int]] | None = None,
) -> int:
    if branch_width <= 0:
        return 0
    projs = 3
    if leaves:
        leaf_names = {name.rpartition(".")[2] for name, _ in leaves}
        if not (leaf_names & {"gate_proj", "w1", "w3"}) and (
            leaf_names & {"fc1", "c_fc", "dense_h_to_4h"}
        ):
            projs = 2
    elif config is not None:
        text = _text_config(config)
        if (
            str(text.get("model_type") or config.get("model_type") or "").strip().lower()
            in _TWO_LAYER_MLP_MODEL_TYPES
        ):
            projs = 2
    return 2 * projs * layers * hidden * branch_width


def _actgra_memory_terms(shape: _Shape | None, c: _Count | None, s: Settings) -> tuple[int, int]:
    rank = max(1, int(s.actgra_rank))
    rem_bytes = 0.5 if int(s.actgra_remainder_bits) == 4 else 1.0
    if shape is not None:
        grad_proj = opt_proj = 0
        groups: list[tuple[int, Sequence[tuple[int, int]]]] = [
            (shape.layers, list(shape.attn_modules().values()))
        ]
        if shape.dense_layers > 0:
            groups.append((shape.dense_layers, list(shape.mlp_modules().values())))
        if shape.is_moe and shape.shared_experts > 0 and shape.moe_layers > 0:
            groups.append(
                (
                    shape.moe_layers * shape.shared_experts,
                    list(shape.mlp_modules(shape.moe_i).values()),
                )
            )
        for mult, mods in groups:
            for in_f, out_f in mods:
                r = min(rank, in_f, out_f)
                grad_proj += mult * out_f * r * 4
                opt_proj += mult * (out_f * r * 2 + out_f * 4 + in_f * r * 2)
        norm_1d = (2 * shape.layers + 1) * shape.hidden
        return grad_proj + norm_1d * 4, int(
            shape.dense_linear * rem_bytes
        ) + opt_proj + norm_1d * 12
    if c is not None:
        sum_in_out = sum(feat for _, feat in (c.adapted or ())) or (
            c.layers * 14 * c.hidden if (c.layers > 0 and c.hidden > 0) else 0
        )
        est_out = sum_in_out // 2
        norm_1d = (2 * c.layers + 1) * c.hidden
        return est_out * rank * 4 + norm_1d * 4, int(
            c.quantizable * rem_bytes
        ) + sum_in_out * rank * 2 + est_out * 4 + norm_1d * 12
    return 0, 0


def _outside(s: Settings, *, base: int, whole: int, largest: int, width: int) -> tuple[int, int]:
    if s.engine == "mlx":
        after = whole + (min(whole, FUSE_SHARD) if _mlx_will_fuse(s) else 0) + MLX_OVERHEAD
        if s.strict_eval:
            ratio = _BYTES["float32"] / width
            loaded = int(whole * ratio)
            after = max(after, loaded + int(largest * ratio) + OVERHEAD + int(loaded * MPS_LEFT))
        return MLX_OVERHEAD, after
    if s.device == "mps":
        overhead = OVERHEAD + int(base * MPS_LEFT)
        return overhead, base + largest + overhead
    return OVERHEAD, 0


def outside(s: Settings) -> str:
    """Plain-English subject phrase describing ``Estimate.after``."""
    if s.engine == "mlx":
        scored = (
            "in 32 bits for the strict check, each read on the CPU and moved to this Mac's GPU,"
            if s.strict_eval
            else "in 16 bits,"
        )
        if _mlx_will_fuse(s):
            return (
                "fusing the trained adapter into a 16-bit copy of the model, the result it "
                f"saves, and scoring both models {scored}"
            )
        return (
            f"scoring the original model and the PEFT adapter {scored}"
            if s.lora
            else f"scoring the original and the trained model {scored}"
        )
    return "loading the model, which is read on the CPU and moved to this Mac's GPU,"


def _est_mode(
    s: Settings,
    *,
    default_dtype: str,
    stored4: bool,
    mxfp4: bool,
    gguf_packed: bool = False,
    mlx_stored: bool = False,
) -> tuple[str, int, bool, bool | None, str | None, bool, bool, bool, int]:
    is_graft = (not s.lora) and s.graft_branch_width > 0
    is_actgra = (not s.lora) and is_actgra_optimizer(s.optim)
    dtype = "bfloat16" if (is_actgra and s.dtype is None) else (s.dtype or default_dtype)
    width = _BYTES[dtype]
    experts_4bit = s.experts_in_4bit if s.lora else False
    base4 = (s.quantization or ("nf4" if stored4 else None)) if s.lora else None
    quantized = base4 is not None or gguf_packed or mlx_stored
    packed = mxfp4 and base4 == "nf4" and s.engine == "actuator" and experts_4bit is not False
    linear4 = (base4 is not None and (stored4 or not mxfp4)) or gguf_packed
    experts_held4 = (experts_4bit is True) or (experts_4bit is None and quantized)
    unadapted = experts_held4 and not stored4 and not gguf_packed and (not packed or s.vllm)
    tw = (
        (4 if s.lora else width)
        if s.engine == "mlx"
        else (
            (2 if linear4 else 4)
            if s.lora
            else ((4 if dtype == "float16" else width) if is_graft else width)
        )
    )
    return dtype, width, is_graft, experts_4bit, base4, linear4, packed, unadapted, tw


def _grad_opt_act(
    s: Settings,
    *,
    shape: _Shape | None,
    c: _Count | None,
    trainable: int,
    trained_width: int,
    saved: int,
    width: int,
    quantized: bool,
) -> tuple[int, int, int | None, int, int]:
    is_graft = (not s.lora) and s.graft_branch_width > 0
    is_actgra = (not s.lora) and is_actgra_optimizer(s.optim)
    eight = (s.engine != "mlx") and s.optim is not None and "8bit" in s.optim
    activations, during, loss = (
        _activation_terms(shape, s, width, quantized=quantized)
        if shape is not None
        else (None, 0, 0)
    )
    if is_graft:
        return 2 * trainable * trained_width, trainable * 8, activations, during, loss
    if is_actgra:
        gradients, optimizer = _actgra_memory_terms(shape, c, s)
        return gradients, optimizer, activations, during, loss
    gradients = trainable * trained_width + saved * width
    optimizer = trainable * (2 if eight else 2 * trained_width) + saved * (
        2 if eight else 2 * width
    )
    if offload_layers_active(s.offload_layers) and activations is not None:
        activations = max(during, loss)
    return gradients, optimizer, activations, during, loss


def _build_estimate(
    s: Settings,
    dtype: str,
    gpu_base: int,
    extra_weights: int,
    goa: tuple[int, int, int | None, int, int],
    unit_head: tuple[int, int],
    scoring: tuple[int, int, int, int],
    meta: tuple[int, int, int, int, int, int],
) -> Estimate:
    gradients, optimizer, activations, during, loss = goa
    unit, head = unit_head
    overhead, after, strict_scoring, fast_scoring = scoring
    experts, saved, host_ram, ssd_mmap, resident_layers, offloaded_layers = meta
    gathered_floor = max(2 * unit, head + unit)
    gathered = (
        max(during + 2 * unit, loss + head + unit) - max(during, loss)
        if activations is not None
        else gathered_floor
    )
    return Estimate(
        dtype=dtype,
        weights=gpu_base + extra_weights,
        optimizer=optimizer,
        gradients=gradients,
        activations=activations,
        overhead=overhead,
        scoring=strict_scoring if s.strict_eval else fast_scoring,
        frozen=s.teacher + s.reward_model + (gpu_base if s.reference else 0),
        local=s.reward_model,
        gathered=gathered,
        gathered_floor=gathered_floor,
        experts=experts,
        saved=saved,
        strict_scoring=strict_scoring,
        after=after,
        host_ram_bytes=host_ram,
        ssd_mmap_bytes=ssd_mmap,
        offloaded_layers=offloaded_layers,
        resident_layers=resident_layers,
    )


def estimate(config: Mapping[str, Any], s: Settings) -> Estimate:
    """Estimate memory terms in bytes for ``config`` under ``s``."""
    _check_stored_quantization(config, engine=s.engine)
    if _has_counted(config):
        return _counted_estimate(_counted(config), s, config=config)
    shape = _shape(config, engine=s.engine)
    gguf_meta = config.get(_GGUF_META) if isinstance(config.get(_GGUF_META), Mapping) else None
    use_gguf_packed = gguf_meta is not None and s.gguf_packed is not False
    is_mlx = s.engine == "mlx"
    mlx_stored = _mlx_stored_bits(config) if is_mlx else None
    if (shape.stored4 or use_gguf_packed or mlx_stored is not None) and not s.lora:
        raise Unavailable(
            "a packed GGUF checkpoint trains LoRA adapters only (add lora: {})"
            if use_gguf_packed
            else (
                "the checkpoint is stored in MLX quantized format, where only a LoRA adapter trains"
            )
            if mlx_stored is not None
            else "the checkpoint is stored in 4 bits, where only a LoRA adapter trains"
        )
    dtype, width, is_graft, experts_4bit, base4, linear4, packed, unadapted, tw = _est_mode(
        s,
        default_dtype=shape.dtype,
        stored4=shape.stored4,
        mxfp4=shape.mxfp4,
        gguf_packed=use_gguf_packed,
        mlx_stored=mlx_stored is not None,
    )
    adapters = s.lora_r * shape.adapter_features(s, experts_held4=unadapted) if s.lora else 0
    graft_params = (
        _graft_branch_params(shape.layers, shape.hidden, s.graft_branch_width, config=config)
        if is_graft
        else 0
    )
    trainable = adapters if s.lora else (graft_params if is_graft else shape.parameters)
    if use_gguf_packed and gguf_meta is not None:
        base = base_sharded = int(gguf_meta.get("total_bytes", 0))
    elif mlx_stored is not None:
        held = shape.dense_linear + shape.expert_params
        base = base_sharded = int(
            held * _mlx_stored_bytes_per_param(*mlx_stored) + (shape.parameters - held) * width
        )
    else:
        base = _base(
            shape, width, base4, sharded=False, packed_mxfp4=packed, experts_4bit=experts_4bit
        )
        base_sharded = _base(
            shape, width, base4, sharded=True, packed_mxfp4=False, experts_4bit=experts_4bit
        )
    reward = s.kind == "reward"
    leaves = _layout_leaves(shape, reward)
    saved = _saved(leaves, s.modules_to_save) if s.lora else 0
    goa = _grad_opt_act(
        s,
        shape=shape,
        c=None,
        trainable=trainable,
        trained_width=tw,
        saved=saved,
        width=width,
        quantized=(base4 is not None or use_gguf_packed or mlx_stored is not None),
    )
    whole = base if use_gguf_packed else shape.parameters * width
    overhead, after = _outside(
        s, base=base, whole=whole, largest=max(n for _, n in leaves) * width, width=width
    )
    if use_gguf_packed and gguf_meta is not None:
        raw_lm = gguf_meta.get("layer_bytes") or {}
        layer_sizes = [int(raw_lm.get(i, 0)) for i in range(shape.layers)]
        non_layer = int(gguf_meta.get("non_layer_bytes", 0))
        frozen_tbl = int(gguf_meta.get("frozen_table_bytes", 0))
    else:
        non_layer = min(base, shape.vocab * shape.hidden * width * (1 if shape.tied else 2))
        layer_sizes = [max(0, (base - non_layer) // max(1, shape.layers))] * shape.layers
        frozen_tbl = 0
    extra_w = (adapters + graft_params) * tw + saved * width
    gpu_base, host_ram, ssd_mmap, res_l, off_l = _apply_3tier_budget(
        base_gpu=base,
        n_layers=shape.layers,
        non_layer_bytes=non_layer,
        layer_sizes=layer_sizes,
        frozen_table_bytes=frozen_tbl,
        s=s,
        fixed_other_gpu=extra_w + goa[0] + goa[1] + (goa[2] or 0) + overhead,
    )
    unit_linear = (
        max(layer_sizes, default=0)
        if use_gguf_packed
        else int(shape.dense_linear / shape.layers * (_per_4bit(base4) if linear4 else width))
        + int(shape.expert_params / shape.layers * width)
    )
    unit = unit_linear + (adapters + graft_params) // max(1, shape.layers) * tw
    head = shape.vocab * shape.hidden * width
    parted = (
        _parted(leaves, s.modules_to_save, head // width)
        if (shape.tied and not reward and not use_gguf_packed)
        else 0
    )
    strict_scoring = (
        gpu_base if use_gguf_packed else (shape.parameters + parted) * width
    ) + overhead
    return _build_estimate(
        s,
        dtype,
        gpu_base,
        extra_w,
        goa,
        (unit, head),
        (overhead, after, strict_scoring, (whole if is_mlx else gpu_base) + overhead),
        (max(base_sharded - base, 0), saved, host_ram, ssd_mmap, res_l, off_l),
    )


def _counted_estimate(
    c: _Count, s: Settings, *, config: Mapping[str, Any] | None = None
) -> Estimate:
    if c.stored4 and not s.lora:
        raise Unavailable("the checkpoint is stored in 4 bits, where only a LoRA adapter trains")
    if s.lora and c.adapted is None:
        raise Unavailable(
            "the checkpoint stores its linear layers packed in bitsandbytes' 4 "
            "bits, which hides the shapes the adapter's size is counted from"
        )
    dtype, width, is_graft, experts_4bit, base4, _lin4, packed, unadapted, tw = _est_mode(
        s, default_dtype=c.dtype, stored4=c.stored4, mxfp4=c.mxfp4
    )
    adapters = s.lora_r * _adapted(c, s, unadapted) if s.lora else 0
    graft_params = (
        _graft_branch_params(
            c.layers, c.hidden, s.graft_branch_width, config=config, leaves=c.leaves
        )
        if is_graft
        else 0
    )
    trainable = adapters if s.lora else (graft_params if is_graft else c.parameters)
    per = _per_4bit(base4)
    held = _held4(c, base4, sharded=False, experts_4bit=experts_4bit)
    sharded = _held4(c, base4, sharded=True, experts_4bit=experts_4bit)
    base = int(held * (MXFP4_BYTES if packed else per) + (c.parameters - held) * width)
    reward = s.kind == "reward"
    leaves = [(name, n) for name, n in c.leaves if not (reward and name.endswith("lm_head"))]
    saved = _saved(leaves, s.modules_to_save) if s.lora else 0
    extra_w = (adapters + graft_params) * tw + saved * width
    gpu_base = base
    host_ram = 0
    ssd_mmap = 0
    res_l = c.layers
    off_l = 0
    if offload_layers_active(s.offload_layers) and c.layers > 0:
        embed_b = min(base, c.vocab * c.hidden * width * (1 if c.tied else 2))
        gpu_base, host_ram, ssd_mmap, res_l, off_l = _apply_3tier_budget(
            base_gpu=base,
            n_layers=c.layers,
            non_layer_bytes=embed_b,
            layer_sizes=[max(0, (base - embed_b) // c.layers)] * c.layers,
            frozen_table_bytes=0,
            s=s,
            fixed_other_gpu=extra_w + OVERHEAD,
        )
    whole = c.parameters * width
    overhead, after = _outside(
        s,
        base=base,
        whole=whole,
        largest=max((n for _, n in leaves), default=0) * width,
        width=width,
    )
    shape = _extract_shape(config) if config is not None else None
    goa = _grad_opt_act(
        s,
        shape=shape,
        c=c,
        trainable=trainable,
        trained_width=tw,
        saved=saved,
        width=width,
        quantized=base4 is not None,
    )
    unit = (
        int((sharded * per + (c.quantizable - sharded) * width) / c.layers)
        + (adapters + graft_params) // c.layers * tw
    )
    head = c.vocab * c.hidden * width
    parted = _parted(leaves, s.modules_to_save, c.vocab * c.hidden) if c.tied and not reward else 0
    strict_scoring = (c.parameters + parted) * width + overhead
    return _build_estimate(
        s,
        dtype,
        gpu_base,
        extra_w,
        goa,
        (unit, head),
        (overhead, after, strict_scoring, (whole if s.engine == "mlx" else gpu_base) + overhead),
        (int((held - sharded) * (width - per)), saved, host_ram, ssd_mmap, res_l, off_l),
    )


def fit_batch(
    config: Mapping[str, Any],
    s: Settings,
    processes: int,
    card: int | None,
    room: int,
    *,
    offload: bool = False,
) -> tuple[Settings, Estimate, Share] | None:
    """Largest divisor of ``s.batch`` down to :func:`least_batch` whose share fits ``room`` bytes."""
    for batch in range(s.batch, least_batch(s.kind) - 1, -1):
        if s.batch % batch:
            continue
        fitted = replace(s, batch=batch)
        e = estimate(config, fitted)
        each = share(e, processes, card, offload=offload)
        if each.need is None:
            return None
        if each.need <= room:
            return fitted, e, each
    return None


def _recommended_1gpu_24g_context_ceiling(total_params: int) -> int:
    params_b = total_params / 1e9
    return next(
        (
            c
            for lim, c in ((2.5, 32768), (5.5, 24576), (10.0, 16384), (16.0, 8192))
            if params_b <= lim
        ),
        4096,
    )


def estimate_harness_memory(
    config: Mapping[str, Any],
    *,
    seq_len: int = 16384,
    lora_r: int = 16,
    max_loras: int = 2,
    min_concurrent_seqs: int = 2,
    quantization: str | None = None,
    dtype: str | None = None,
    **options: Any,
) -> HarnessMemoryEstimate:
    """Estimate rollout vLLM GPU, trainer GPU, and container host-RAM budgets for harness RL."""
    unknown = set(options) - _HARNESS_MEM_OPTIONS
    if unknown:
        raise TypeError(
            (
                "estimate_harness_memory() got unexpected keyword argument(s): "
                f"{', '.join(sorted(unknown))}"
            )
        )
    graph_oh = int(options.get("graph_overhead_bytes", int(1.5 * GIB)))
    trainer_settings: Settings | None = options.get("trainer_settings")
    trainer_gpu_bytes: int | None = options.get("trainer_gpu_bytes")
    conc_tr = int(options.get("concurrent_trainers_on_gpu", 1))
    max_ctrs = int(options.get("max_concurrent_containers", 4))
    ctr_mb = int(options.get("container_memory_mb", 4096))
    host_res = max(0, int(options.get("host_ram_reserve_bytes", 4 * GIB)))
    avail_host: int | None = options.get("host_ram_bytes")

    for name, val, lo in (
        ("seq_len", seq_len, 1),
        ("lora_r", lora_r, 1),
        ("max_loras", max_loras, 0),
        ("min_concurrent_seqs", min_concurrent_seqs, 1),
        ("concurrent_trainers_on_gpu", conc_tr, 1),
    ):
        if val < lo:
            raise ValueError(f"{name} must be >= {lo}, got {val}")

    _check_stored_quantization(config)
    shape = _extract_shape(config)
    if shape is None and not _has_counted(config):
        raise Unavailable(
            "the config lacks standard transformer dimensions "
            "(vocab_size, hidden_size, num_hidden_layers, num_attention_heads) or a readable dtype"
        )
    resolved_dtype = dtype or (shape.dtype if shape is not None else _counted(config).dtype)
    if resolved_dtype not in _BYTES:
        raise Unavailable(f"unsupported dtype {resolved_dtype!r} for harness memory estimation")
    width = _BYTES[resolved_dtype]
    base_w = weights(config, quantization=quantization, dtype=resolved_dtype)
    probe = Settings(
        lora=True,
        dtype=resolved_dtype,
        batch=1,
        length=seq_len,
        lora_r=lora_r,
        quantization=quantization,
        kind="grpo",
        on_policy=True,
        device="cuda",
    )
    if shape is not None:
        adapter_params = lora_r * shape.adapter_features(probe)
        kv_tok = 2 * shape.layers * shape.kv_heads * shape.head_dim * width
        total_params = _counted(config).parameters if _has_counted(config) else shape.parameters
    else:
        counted = _counted(config)
        adapter_params = lora_r * _adapted(counted, probe, False)
        kv_tok = 2 * counted.layers * counted.hidden * width
        total_params = counted.parameters
    lora_b = adapter_params * width
    lora_pool = math.ceil(max_loras * lora_b * 1.25)
    kv_cache = int(min_concurrent_seqs) * int(seq_len) * int(kv_tok)
    ts = trainer_settings or Settings(
        lora=True,
        dtype=resolved_dtype,
        batch=1,
        length=seq_len,
        lora_r=lora_r,
        quantization=quantization,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit" if quantization == "nf4" else "adamw_torch_fused",
        use_liger_kernel=True,
        kind="grpo",
        on_policy=True,
        device="cuda",
    )
    tr_single = estimate(config, as_loaded(config, ts)).peak
    per_slot = (int(trainer_gpu_bytes) // conc_tr) if trainer_gpu_bytes is not None else None
    ceiling = _recommended_1gpu_24g_context_ceiling(total_params)
    ctr_ram = max(0, max_ctrs) * max(0, ctr_mb) * (1024**2)
    total_host = ctr_ram + host_res
    if avail_host is None:
        from actuator.recipes import hardware

        avail_host = hardware.host_memory()
    return HarnessMemoryEstimate(
        dtype=resolved_dtype,
        base_weights_bytes=base_w,
        lora_bytes=lora_b,
        lora_pool_bytes=lora_pool,
        graph_overhead_bytes=graph_oh,
        kv_bytes_per_tok=int(kv_tok),
        kv_cache_bytes=kv_cache,
        vllm_total_bytes=base_w + lora_pool + graph_oh + kv_cache,
        trainer_single_bytes=tr_single,
        trainer_total_bytes=tr_single * conc_tr,
        concurrent_trainers_on_gpu=conc_tr,
        trainer_gpu_budget_per_trainer_bytes=per_slot,
        trainer_fits=(tr_single <= per_slot) if per_slot is not None else None,
        seq_len=int(seq_len),
        recommended_max_seq_len_1gpu_24g=ceiling,
        exceeds_1gpu_24g_ceiling=seq_len > ceiling,
        container_host_ram_bytes=ctr_ram,
        host_ram_reserve_bytes=host_res,
        total_host_ram_needed_bytes=total_host,
        max_concurrent_containers=max(0, max_ctrs),
        container_memory_mb=max(0, ctr_mb),
        host_ram_available_bytes=avail_host,
        host_ram_fits=(total_host <= avail_host) if avail_host is not None else None,
    )
