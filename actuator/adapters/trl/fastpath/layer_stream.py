"""Independent 3-tier single-GPU layer streaming (Tier 1 VRAM <-> Tier 2 Pinned RAM <-> Tier 3 SSD).

Clean-room Apache-2.0 implementation working identically for BOTH packed GGUF models AND
standard Hugging Face BF16 / NF4 / MXFP4 models whenever ``offload_layers != "none"``.

Key architecture invariants:
- **Zero overhead when off:** Nothing is installed unless :func:`install_layer_stream` is called.
- **Trainable LoRA weights never leave GPU:** Only frozen base weights/buffers/packed experts
  inside discovered decoder layers are streamed; every parameter with ``requires_grad=True``
  stays permanently resident on the execution device.
- **Synchronous per-layer streaming checkpoint (:class:`_StreamedLayerCheckpoint`):**
  Builds directly on :mod:`actuator.adapters.trl.fastpath.checkpoint`'s synchronous
  ``torch.autograd.Function`` pattern (never ``queue_callback``):
  - Forward waits on layer ``i``'s H2D event, prefetches ``i + depth`` on a dedicated
    ``copy_stream``, offloads layer ``i``'s input hidden state to pinned host RAM, executes
    layer ``i`` under ``torch.no_grad()``, records ``compute_done``, and releases the slot
    immediately (keeping the last ``depth`` turnaround layers resident for backward).
  - Backward restores layer ``i``'s input hidden state, waits on layer ``i``'s H2D event,
    prefetches ``i - depth`` (reverse layer order), replays layer ``i`` with grad enabled,
    runs ``torch.autograd.backward(...)`` synchronously, and in ``finally:`` records
    ``compute_done`` and immediately releases the slot (keeping the first ``depth`` turnaround
    layers resident for the next microbatch's forward).
- **Turnaround reuse & spread disk placement:** Places Tier-3 SSD layers at turnaround
  boundaries first (cutting SSD reads from 2x to 1x per microbatch) and spreads remaining
  Tier-3 layers evenly between Tier-2 RAM layers so NVMe reads overlap RAM compute.
- **Zero-copy Tier-3 direct SSD reads (:class:`DirectShardReader`):** Opens local shard files
  with ``O_DIRECT`` on Linux (gracefully falling back to normal ``O_RDONLY`` + ``preadv`` on
  macOS/Windows/SMB/tmpfs), performs 4096-byte aligned ``os.preadv`` on a dedicated I/O worker
  thread into a 2-slot aligned pinned host ring, then async H2D into the GPU slot pool.
  Zero temporary spill files.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import gc
import logging
import math
import os
import sys
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from actuator.adapters.trl.fastpath.frozen_tables import _available_host_ram_bytes
from actuator.compress._gguf_contracts import TensorTierSpec, TierKind, is_packed_expert_param
from actuator.errors import ActuatorRefusal

logger = logging.getLogger(__name__)

__all__ = [
    "DirectShardReader",
    "LayerStreamHandle",
    "LayerStreamPlan",
    "apply_vram_limit",
    "install_layer_stream",
    "is_layer_streamed",
    "offload_resident_gpu_state",
    "plan_layer_stream",
    "restore_resident_gpu_state",
    "uninstall_layer_stream",
]

_HANDLE_ATTR = "_actuator_layer_stream_handle"
_STREAM_MANAGED_ATTR = "_actuator_stream_managed"
_SLAB_ALIGN = 16
_CACHE_KWARGS = ("past_key_values", "cache", "layer_past")
_VRAM_LIMIT_BYTES: dict[int, int] = {}


def _align_up(val: int, align: int) -> int:
    if align <= 1:
        return val
    rem = val % align
    return val if rem == 0 else val + (align - rem)


def _device_index(device: Any) -> int:
    if isinstance(device, int):
        return max(0, device)
    if device is None:
        return 0
    text = str(device)
    if ":" in text:
        try:
            return int(text.split(":", 1)[1])
        except ValueError:
            return 0
    return 0


def _parse_env_vram_limit_gb() -> float | None:
    raw = os.environ.get("ACTUATOR_VRAM_LIMIT_GB", "").strip()
    if not raw or raw.lower() in {"none", "null", "off"}:
        return None
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid ACTUATOR_VRAM_LIMIT_GB={raw!r}; expected a positive number of GiB."
        ) from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(
            f"ACTUATOR_VRAM_LIMIT_GB must be finite and > 0, got {raw!r}."
        )
    return val


def apply_vram_limit(vram_limit_gb: float | None, device: Any = 0) -> int | None:
    """Enforce a hard per-process VRAM cap in GiB (or ``ACTUATOR_VRAM_LIMIT_GB`` env var).

    Calls ``torch.cuda.set_per_process_memory_fraction`` cleanly before allocations when CUDA
    is available and returns the effective byte cap (or ``None`` when uncapped).
    """
    effective_gb = vram_limit_gb
    if effective_gb is None:
        effective_gb = _parse_env_vram_limit_gb()
    if effective_gb is None:
        return None
    if isinstance(effective_gb, bool) or not isinstance(effective_gb, (int, float)):
        raise ValueError(f"vram_limit_gb must be a positive number, got {effective_gb!r}.")  # noqa: TRY004
    val = float(effective_gb)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"vram_limit_gb must be finite and > 0, got {effective_gb!r}.")

    cap_bytes = round(val * (1024**3))
    idx = _device_index(device)

    try:
        import torch

        dev = (
            torch.device(f"cuda:{device}")
            if isinstance(device, int)
            else torch.device(device if device is not None else "cuda:0")
        )
        if dev.type == "cuda" and torch.cuda.is_available() and idx < torch.cuda.device_count():
            _, total_bytes = torch.cuda.mem_get_info(idx)
            effective_cap = min(cap_bytes, int(total_bytes))
            fraction = min(1.0, max(0.01, effective_cap / float(total_bytes)))
            torch.cuda.set_per_process_memory_fraction(fraction, device=idx)
            _VRAM_LIMIT_BYTES[idx] = effective_cap
            return effective_cap
    except ImportError:
        pass

    _VRAM_LIMIT_BYTES[idx] = cap_bytes
    return cap_bytes


def _normalize_offload_layers(offload_layers: str | int | bool | None) -> str | int:
    if offload_layers is None:
        return "none"
    if isinstance(offload_layers, bool):
        if offload_layers is False:
            return "none"
        raise ValueError(
            "offload_layers cannot be boolean True; specify 'none', 'auto', or a non-negative integer."
        )
    if isinstance(offload_layers, int):
        if offload_layers < 0:
            raise ValueError(f"offload_layers must be >= 0, got {offload_layers}.")
        return "none" if offload_layers == 0 else offload_layers
    text = str(offload_layers).strip().lower()
    if text in {"none", "off", "0", ""}:
        return "none"
    if text == "auto":
        return "auto"
    try:
        parsed = int(text)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported offload_layers={offload_layers!r}; expected 'none', 'auto', or an integer."
        ) from exc
    if parsed < 0:
        raise ValueError(f"offload_layers must be >= 0, got {parsed}.")
    return "none" if parsed == 0 else parsed


def _discover_decoder_layers(model: Any) -> list[Any]:
    """Discover the primary decoder layer stack structurally with zero model-name whitelists."""
    import torch

    from actuator.adapters.trl.fastpath.compile import _find_layer_lists, _in_tower

    layer_lists = _find_layer_lists(model)
    if layer_lists:
        best = max(layer_lists, key=len)
        return list(best)

    # Structural fallback for minimal/custom decoder models without a standard text embedding sibling.
    candidates: list[list[Any]] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.ModuleList) or len(mod) == 0:
            continue
        if _in_tower(name):
            continue
        leaf = name.rsplit(".", 1)[-1].lower()
        if leaf in {"layers", "blocks", "h", "decoder_layers"}:
            candidates.append(list(mod))
    if candidates:
        return max(candidates, key=len)
    return []


def _is_frozen_table_module(mod: Any) -> bool:
    return bool(getattr(mod, "_actuator_frozen_table", False))


def _tensor_nbytes(t: Any) -> int:
    return int(t.numel() * t.element_size())


def _iter_layer_frozen_tensors(layer: Any) -> list[tuple[Any, str, str, Any, str]]:
    """Collect every frozen offloadable tensor inside ``layer``.

    Returns tuples of ``(owner_obj, attr_name, kind, tensor, rel_key)`` where ``kind`` is
    ``"param"``, ``"buffer"``, ``"param_attr"`` (``attr_name = "<param>.<comp>"``), or
    ``"attr"``. Trainable parameters (``requires_grad=True``), non-persistent buffers, and
    frozen-table modules (:mod:`.frozen_tables`) are excluded.
    """
    import torch

    entries: list[tuple[Any, str, str, Any, str]] = []
    seen_slots: set[tuple[int, str, str]] = set()

    def _add(owner: Any, attr: str, kind: str, tensor: Any, key: str) -> None:
        if not isinstance(tensor, torch.Tensor):
            return
        slot_id = (id(owner), attr, kind)
        if slot_id in seen_slots:
            return
        seen_slots.add(slot_id)
        entries.append((owner, attr, kind, tensor, key))

    for mod_name, mod in layer.named_modules():
        if _is_frozen_table_module(mod):
            continue
        prefix = f"{mod_name}." if mod_name else ""
        for p_name, param in mod.named_parameters(recurse=False):
            if param is None or param.requires_grad:
                continue
            key = f"{prefix}{p_name}"
            _add(mod, p_name, "param", param, key)
            # Companion scales for PackedMxfp4 / ActuatorGGUFExpertParam (resolved dynamically through mod).
            if is_packed_expert_param(param):
                for comp_attr in ("scales", "packed_scales", "weight_scale", "scale", "extra_scales"):
                    comp = getattr(param, comp_attr, None)
                    if isinstance(comp, torch.Tensor):
                        _add(mod, f"{p_name}.{comp_attr}", "param_attr", comp, f"{key}.{comp_attr}")
            # bitsandbytes QuantState companion tensors (Params4bit / Int8Params).
            # Keep 0-D scalar ``offset`` (4 bytes) permanently resident so
            # bitsandbytes' ``as_dict()`` (which calls ``offset.item()``) never sees an unbound 0-byte tensor.
            qstate = getattr(param, "quant_state", None)
            if qstate is not None:
                for q_attr in ("absmax", "code"):
                    qt = getattr(qstate, q_attr, None)
                    if isinstance(qt, torch.Tensor):
                        _add(qstate, q_attr, "attr", qt, f"{key}.quant_state.{q_attr}")
                state2 = getattr(qstate, "state2", None)
                if state2 is not None:
                    for q_attr in ("absmax", "code"):
                        qt = getattr(state2, q_attr, None)
                        if isinstance(qt, torch.Tensor):
                            _add(state2, q_attr, "attr", qt, f"{key}.quant_state.state2.{q_attr}")

        non_persistent = getattr(mod, "_non_persistent_buffers_set", set())
        for b_name, buf in mod.named_buffers(recurse=False):
            if buf is None or b_name in non_persistent:
                continue
            key = f"{prefix}{b_name}"
            _add(mod, b_name, "buffer", buf, key)

    return entries


def _group_tier_specs_by_layer(
    tier_specs: Sequence[TensorTierSpec] | None,
) -> dict[int, list[TensorTierSpec]]:
    by_layer: dict[int, list[TensorTierSpec]] = {}
    if not tier_specs:
        return by_layer
    for spec in tier_specs:
        if spec.is_frozen_table or spec.layer_index is None:
            continue
        by_layer.setdefault(int(spec.layer_index), []).append(spec)
    return by_layer


def _match_spec_for_entry(
    rel_key: str,
    layer_idx: int,
    specs: Sequence[TensorTierSpec],
    *,
    owner: Any = None,
    attr_name: str = "",
    kind: str = "",
    tensor: Any = None,
) -> TensorTierSpec | None:
    """Resolve the :class:`TensorTierSpec` for one frozen tensor entry.

    Checks direct ``tier_spec`` references on ``tensor`` (e.g. ``ActuatorGGUFExpertParam``)
    and on ``owner`` (for ``ActuatorGGUFLinear.weight`` — critical for fused multi-module GGUF
    tensors whose GGUF name differs from constituent HF submodule names) BEFORE falling back
    to ``rel_key`` string matching.
    """
    direct_t = getattr(tensor, "tier_spec", None)
    if isinstance(direct_t, TensorTierSpec):
        return direct_t
    if kind == "param" and attr_name == "weight":
        direct_o = getattr(owner, "tier_spec", None)
        if isinstance(direct_o, TensorTierSpec):
            return direct_o
    if not specs:
        return None
    for spec in specs:
        if spec.name == rel_key or spec.name.endswith(f".{rel_key}"):
            return spec
        if f".{layer_idx}.{rel_key}" in spec.name:
            return spec
    return None


def _is_unmaterialized_ssd(tensor: Any, spec: TensorTierSpec | None) -> bool:
    """Return True when ``tensor`` is an unmaterialized meta tensor or defensive 0-byte SSD stub."""
    if getattr(tensor, "is_meta", False):
        return True
    return bool(spec is not None and spec.tier == "ssd" and tensor.numel() == 0)


def _entry_dedup_key(
    owner: Any,
    attr_name: str,
    kind: str,
    tensor: Any,
    spec: TensorTierSpec | None,
) -> tuple[Any, ...]:
    """Build a canonical deduplication key so fused tensors & shared storages map to ONE slab slice."""
    if spec is not None:
        if spec.file_path is not None:
            return ("spec_file", str(spec.file_path), int(spec.data_offset), int(spec.nbytes), tensor.dtype)
        return ("spec_obj", id(spec), tensor.dtype)
    if not tensor.is_meta and tensor.numel() > 0:
        with contextlib.suppress(Exception):
            ptr = int(tensor.untyped_storage().data_ptr())
            if ptr != 0:
                return (
                    "storage",
                    str(tensor.device),
                    ptr,
                    int(tensor.storage_offset()),
                    _tensor_nbytes(tensor),
                    tensor.dtype,
                )
    return ("unique", id(owner), attr_name, kind)


def _measure_layer_frozen_bytes(
    layer_idx: int,
    layer: Any,
    layer_specs: Sequence[TensorTierSpec],
) -> tuple[int, int, int, bool]:
    """Return ``(total_frozen_bytes, currently_on_cuda_bytes, currently_on_cpu_bytes, has_disk_backing)`` for one layer."""
    entries = _iter_layer_frozen_tensors(layer)
    matched_spec_names: set[str] = set()
    seen_dedup: set[tuple[Any, ...]] = set()
    total = 0
    on_cuda = 0
    on_cpu = 0
    has_disk_spec = False

    for owner, attr_name, kind, tensor, rel_key in entries:
        spec = _match_spec_for_entry(
            rel_key, layer_idx, layer_specs, owner=owner, attr_name=attr_name, kind=kind, tensor=tensor
        )
        if spec is not None:
            matched_spec_names.add(spec.name)
            if spec.file_path is not None:
                has_disk_spec = True
        dkey = _entry_dedup_key(owner, attr_name, kind, tensor, spec)
        if dkey in seen_dedup:
            continue
        seen_dedup.add(dkey)
        if _is_unmaterialized_ssd(tensor, spec):
            nbytes = int(spec.nbytes) if spec is not None else _tensor_nbytes(tensor)
        else:
            nbytes = _tensor_nbytes(tensor)
            if tensor.is_cuda:
                on_cuda += nbytes
            elif not tensor.is_meta and tensor.device.type == "cpu":
                on_cpu += nbytes
        total += _align_up(nbytes, _SLAB_ALIGN)

    # Account for any unmaterialized TensorTierSpec entries not present on the module yet.
    for spec in layer_specs:
        if spec.file_path is not None:
            has_disk_spec = True
        if spec.name not in matched_spec_names:
            total += _align_up(int(spec.nbytes), _SLAB_ALIGN)

    return total, on_cuda, on_cpu, has_disk_spec


def _infer_hidden_size(model: Any, layers: Sequence[Any]) -> int:
    cfg = getattr(model, "config", None)
    if cfg is not None:
        text = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
        for attr in ("hidden_size", "d_model", "n_embd", "dim"):
            val = getattr(text, attr, None)
            if isinstance(val, int) and val > 0:
                return val
    if layers:
        for p in layers[0].parameters():
            if p.ndim == 2:
                return int(min(p.shape))
    return 4096


def _assign_ram_and_ssd(
    streamed: list[int],
    layer_bytes: Sequence[int],
    usable_ram: int,
    depth: int,
    disk_eligible: set[int],
    forced_ssd: set[int],
) -> tuple[set[int], set[int]]:
    """Split ``streamed`` layers into Tier-2 RAM and Tier-3 SSD with turnaround reuse & spread placement."""
    ssd: set[int] = set(forced_ssd & set(streamed))
    ram_bytes = sum(layer_bytes[i] for i in streamed if i not in ssd)
    if ram_bytes <= usable_ram or not disk_eligible:
        return {i for i in streamed if i not in ssd}, ssd

    need_to_spill = ram_bytes - usable_ram
    spilled = 0
    m = len(streamed)

    # 1. Place Tier-3 disk layers at turnaround indices FIRST:
    #    last `depth` (reused immediately at fwd->bwd) then first `depth` (reused at bwd->next fwd).
    turnaround_order: list[int] = []
    for k in range(1, min(depth, m) + 1):
        idx = streamed[m - k]
        if idx not in turnaround_order:
            turnaround_order.append(idx)
    for k in range(min(depth, m)):
        idx = streamed[k]
        if idx not in turnaround_order:
            turnaround_order.append(idx)

    for idx in turnaround_order:
        if spilled >= need_to_spill:
            break
        if idx in disk_eligible and idx not in ssd:
            ssd.add(idx)
            spilled += layer_bytes[idx]

    if spilled >= need_to_spill:
        return {i for i in streamed if i not in ssd}, ssd

    # 2. Spread remaining Tier-3 layers evenly between Tier-2 RAM layers so NVMe reads overlap RAM compute.
    interior = [i for i in streamed if i in disk_eligible and i not in ssd]
    if interior:
        n_int = len(interior)
        avg_b = max(1, sum(layer_bytes[i] for i in interior) // n_int)
        est_count = min(n_int, max(1, (need_to_spill - spilled + avg_b - 1) // avg_b))
        picked_pos: set[int] = set()
        for j in range(est_count):
            pos = min(n_int - 1, int(((j + 0.5) * n_int) / est_count))
            while pos in picked_pos and pos + 1 < n_int:
                pos += 1
            while pos in picked_pos and pos > 0:
                pos -= 1
            if pos not in picked_pos:
                picked_pos.add(pos)
                idx = interior[pos]
                ssd.add(idx)
                spilled += layer_bytes[idx]
                if spilled >= need_to_spill:
                    break
        while spilled < need_to_spill and len(picked_pos) < n_int:
            best_pos: int | None = None
            best_dist = -1
            for pos in range(n_int):
                if pos in picked_pos:
                    continue
                dist = min((abs(pos - p) for p in picked_pos), default=n_int)
                if dist > best_dist:
                    best_dist = dist
                    best_pos = pos
            if best_pos is None:
                break
            picked_pos.add(best_pos)
            idx = interior[best_pos]
            ssd.add(idx)
            spilled += layer_bytes[idx]

    return {i for i in streamed if i not in ssd}, ssd


@dataclass(frozen=True)
class LayerStreamPlan:
    """Resolved 3-tier memory plan for single-GPU decoder layer streaming."""

    num_layers: int
    layer_bytes: tuple[int, ...]
    layer_tiers: tuple[TierKind, ...]
    vram_layers: tuple[int, ...]
    ram_layers: tuple[int, ...]
    ssd_layers: tuple[int, ...]
    streamed_layers: tuple[int, ...]
    prefetch_depth: int
    num_slots: int
    max_layer_bytes: int
    pool_bytes: int
    reserve_bytes: int
    vram_budget_bytes: int
    ram_budget_bytes: int
    vram_bytes: int
    ram_bytes: int
    ssd_bytes: int
    can_promote_depth: bool
    turnaround_layers: tuple[int, ...]
    device: str

    @property
    def active(self) -> bool:
        return len(self.streamed_layers) > 0


def plan_layer_stream(
    model: Any,
    *,
    offload_layers: str | int = "auto",
    device: Any = "cuda:0",
    vram_limit_bytes: int | None = None,
    tier_specs: Sequence[TensorTierSpec] | None = None,
    seq_len: int = 2048,
    batch_size: int = 1,
    lora_params: int = 0,
    prefetch_depth: str | int = "auto",
    _free_vram_bytes: int | None = None,
    _avail_ram_bytes: int | None = None,
) -> LayerStreamPlan:
    """Compute a 3-tier (VRAM / pinned RAM / direct SSD) placement plan for ``model``."""
    import torch

    mode = _normalize_offload_layers(offload_layers)
    layers = _discover_decoder_layers(model)
    num_layers = len(layers)
    dev_str = str(device) if device is not None else "cuda:0"
    if num_layers == 0:
        return LayerStreamPlan(
            num_layers=0,
            layer_bytes=(),
            layer_tiers=(),
            vram_layers=(),
            ram_layers=(),
            ssd_layers=(),
            streamed_layers=(),
            prefetch_depth=0,
            num_slots=0,
            max_layer_bytes=0,
            pool_bytes=0,
            reserve_bytes=0,
            vram_budget_bytes=0,
            ram_budget_bytes=0,
            vram_bytes=0,
            ram_bytes=0,
            ssd_bytes=0,
            can_promote_depth=False,
            turnaround_layers=(),
            device=dev_str,
        )

    specs_by_layer = _group_tier_specs_by_layer(tier_specs)
    layer_bytes_list: list[int] = []
    on_cuda_total = 0
    on_cpu_total = 0
    disk_eligible: set[int] = set()
    forced_ssd: set[int] = set()

    for idx, layer in enumerate(layers):
        lspecs = specs_by_layer.get(idx, ())
        nbytes, on_cuda, on_cpu, has_disk = _measure_layer_frozen_bytes(idx, layer, lspecs)
        layer_bytes_list.append(nbytes)
        on_cuda_total += on_cuda
        on_cpu_total += on_cpu
        if has_disk:
            disk_eligible.add(idx)
        # If any tensor in the layer is currently unmaterialized (meta or 0-byte SSD stub) with a file_path spec, it starts disk-backed.
        if has_disk:
            entries = _iter_layer_frozen_tensors(layer)
            for owner, attr_name, kind, t, rel_key in entries:
                spec = _match_spec_for_entry(
                    rel_key, idx, lspecs, owner=owner, attr_name=attr_name, kind=kind, tensor=t
                )
                if (
                    spec is not None
                    and spec.tier == "ssd"
                    and spec.file_path is not None
                    and _is_unmaterialized_ssd(t, spec)
                ):
                    forced_ssd.add(idx)
                    break

    max_layer_bytes = max(layer_bytes_list) if layer_bytes_list else 0

    # Resolve effective VRAM budget available for decoder layers + slot pool.
    idx_dev = _device_index(device)
    cap_bytes = vram_limit_bytes
    if cap_bytes is None:
        cap_bytes = _VRAM_LIMIT_BYTES.get(idx_dev)
        if cap_bytes is None:
            env_gb = _parse_env_vram_limit_gb()
            if env_gb is not None:
                cap_bytes = round(env_gb * (1024**3))

    if _free_vram_bytes is not None:
        free_vram = max(0, int(_free_vram_bytes))
    else:
        dev = torch.device(dev_str)
        if dev.type == "cuda" and torch.cuda.is_available() and idx_dev < torch.cuda.device_count():
            free_b, total_b = torch.cuda.mem_get_info(idx_dev)
            if cap_bytes is not None:
                allocated = int(torch.cuda.memory_allocated(idx_dev))
                # Account for non-PyTorch CUDA driver/cuBLAS/Triton context (~0.85 GiB) omitted
                # by memory_allocated() so real NVML process VRAM stays strictly under vram_limit_gb.
                cuda_ctx_bytes = int(0.85 * 1024**3) if cap_bytes >= 12 * 1024**3 else 0
                eff_cap = min(cap_bytes - cuda_ctx_bytes, int(total_b))
                free_vram = max(0, min(int(free_b), eff_cap - allocated))
            else:
                free_vram = int(free_b)
        else:
            free_vram = int(cap_bytes) if cap_bytes is not None else 0

    # Layers already sitting on CUDA will be freed if offloaded.
    vram_budget = free_vram + on_cuda_total
    if cap_bytes is not None:
        cuda_ctx_cap = int(0.85 * 1024**3) if cap_bytes >= 12 * 1024**3 else 0
        vram_budget = min(vram_budget, max(0, int(cap_bytes) - cuda_ctx_cap))

    # Reserve bytes: single-layer activations + adamw_8bit LoRA state (~10 B/param) + scratch headroom.
    trainable_params = int(lora_params)
    if trainable_params <= 0:
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lora_state_bytes = trainable_params * 10
    hidden_size = _infer_hidden_size(model, layers)
    act_bytes = max(1, int(batch_size)) * max(1, int(seq_len)) * hidden_size * 2 * 16
    if vram_budget >= 4 * 1024**3:
        # Reserve real CUDA caching allocator + eval/generate KV-cache + MoE/GRPO scratch headroom
        # (2.25 GiB on an 8 GiB card, scaling at 28% up to 4.75 GiB on >=16 GiB cards).
        scratch_margin = min(int(4.75 * 1024**3), max(int(2.25 * 1024**3), int(vram_budget * 0.28)))
    elif vram_budget > 0:
        scratch_margin = min(256 * 1024 * 1024, max(16 * 1024 * 1024, vram_budget // 16))
    else:
        scratch_margin = 0
    reserve_bytes = lora_state_bytes + act_bytes + scratch_margin

    # Usable host RAM for pinned Tier-2 slabs (<=50% on >24 GiB hosts to absorb CUDA pin_memory()
    # CachingHostAllocator rounding without starving system RAM or triggering swap). Add back layers
    # already sitting in CPU RAM since _pack_streamed_layers() replaces them one layer at a time.
    avail_ram = (
        int(_avail_ram_bytes)
        if _avail_ram_bytes is not None
        else (_available_host_ram_bytes() + on_cpu_total)
    )
    if avail_ram > 24 * 1024**3:
        usable_ram = min(int(avail_ram * 0.50), max(0, avail_ram - 16 * 1024**3))
    else:
        usable_ram = int(avail_ram * 0.55)

    # Initial prefetch depth ("auto" starts at 1 -> 2 slots; promotes to 2 -> 3 slots dynamically).
    if prefetch_depth == "auto":
        init_depth = 1
    else:
        init_depth = max(1, min(2, int(prefetch_depth)))

    # Decide which layers stay Tier 1 (VRAM) vs streamed (Tier 2/3).
    vram_set: set[int] = set()
    streamed_list: list[int] = []

    if mode == "none":
        vram_set = set(range(num_layers))
    elif isinstance(mode, int):
        n_offload = min(num_layers, max(0, mode))
        # Ensure any forced-SSD unmaterialized layers are included in streamed set first.
        chosen_stream = set(forced_ssd)
        for i in range(num_layers - 1, -1, -1):
            if len(chosen_stream) >= n_offload:
                break
            chosen_stream.add(i)
        streamed_list = sorted(chosen_stream)
        vram_set = {i for i in range(num_layers) if i not in chosen_stream}
    else:
        # "auto": check if all layers fit without streaming.
        total_layer_bytes = sum(layer_bytes_list)
        if not forced_ssd and vram_budget > 0 and total_layer_bytes <= max(0, vram_budget - reserve_bytes):
            vram_set = set(range(num_layers))
        else:
            pool_est = (init_depth + 1) * max_layer_bytes
            resident_budget = max(0, vram_budget - pool_est - reserve_bytes)
            used_vram = 0
            for i in range(num_layers):
                if i in forced_ssd:
                    streamed_list.append(i)
                    continue
                if used_vram + layer_bytes_list[i] <= resident_budget:
                    vram_set.add(i)
                    used_vram += layer_bytes_list[i]
                else:
                    streamed_list.append(i)

    if not streamed_list:
        return LayerStreamPlan(
            num_layers=num_layers,
            layer_bytes=tuple(layer_bytes_list),
            layer_tiers=tuple("vram" for _ in range(num_layers)),
            vram_layers=tuple(range(num_layers)),
            ram_layers=(),
            ssd_layers=(),
            streamed_layers=(),
            prefetch_depth=0,
            num_slots=0,
            max_layer_bytes=max_layer_bytes,
            pool_bytes=0,
            reserve_bytes=reserve_bytes,
            vram_budget_bytes=vram_budget,
            ram_budget_bytes=usable_ram,
            vram_bytes=sum(layer_bytes_list),
            ram_bytes=0,
            ssd_bytes=0,
            can_promote_depth=False,
            turnaround_layers=(),
            device=dev_str,
        )

    eff_depth = min(init_depth, max(1, len(streamed_list) - 1)) if len(streamed_list) > 1 else 1
    num_slots = min(len(streamed_list), eff_depth + 1)
    max_streamed_bytes = max(layer_bytes_list[i] for i in streamed_list)
    pool_bytes = num_slots * max_streamed_bytes

    # Split streamed layers into Tier 2 (RAM) vs Tier 3 (SSD).
    ram_set, ssd_set = _assign_ram_and_ssd(
        streamed_list,
        layer_bytes_list,
        usable_ram,
        eff_depth,
        disk_eligible,
        forced_ssd,
    )

    tiers: list[TierKind] = []
    for i in range(num_layers):
        if i in vram_set:
            tiers.append("vram")
        elif i in ssd_set:
            tiers.append("ssd")
        else:
            tiers.append("ram")

    vram_layers = tuple(sorted(vram_set))
    ram_layers = tuple(sorted(ram_set))
    ssd_layers = tuple(sorted(ssd_set))
    streamed_tuple = tuple(sorted(streamed_list))

    # Turnaround layers: first `eff_depth` and last `eff_depth` streamed layers.
    t_set: list[int] = []
    for i in streamed_tuple[:eff_depth]:
        if i not in t_set:
            t_set.append(i)
    for i in streamed_tuple[-eff_depth:]:
        if i not in t_set:
            t_set.append(i)

    vram_used = sum(layer_bytes_list[i] for i in vram_layers)
    ram_used = sum(layer_bytes_list[i] for i in ram_layers)
    ssd_used = sum(layer_bytes_list[i] for i in ssd_layers)
    headroom = vram_budget - vram_used - pool_bytes - reserve_bytes
    can_promote = (
        prefetch_depth == "auto"
        and eff_depth < 2
        and len(streamed_tuple) >= 3
        and headroom >= max_streamed_bytes
    )

    return LayerStreamPlan(
        num_layers=num_layers,
        layer_bytes=tuple(layer_bytes_list),
        layer_tiers=tuple(tiers),
        vram_layers=vram_layers,
        ram_layers=ram_layers,
        ssd_layers=ssd_layers,
        streamed_layers=streamed_tuple,
        prefetch_depth=eff_depth,
        num_slots=num_slots,
        max_layer_bytes=max_streamed_bytes,
        pool_bytes=pool_bytes,
        reserve_bytes=reserve_bytes,
        vram_budget_bytes=vram_budget,
        ram_budget_bytes=usable_ram,
        vram_bytes=vram_used,
        ram_bytes=ram_used,
        ssd_bytes=ssd_used,
        can_promote_depth=can_promote,
        turnaround_layers=tuple(t_set),
        device=dev_str,
    )


class DirectShardReader:
    """Zero-copy Tier-3 shard reader with ``O_DIRECT`` + 4096-byte aligned ``os.preadv``.

    Opens shard files lazily with ``O_RDONLY | O_DIRECT`` on Linux (transparently falling back
    to plain ``O_RDONLY`` on macOS, Windows, SMB, or tmpfs if ``EINVAL``/``EOPNOTSUPP`` occurs).
    Runs reads on a dedicated single background I/O worker thread into a 2-slot aligned pinned
    host ring so NVMe reads overlap GPU compute with zero temporary spill files.
    """

    def __init__(
        self,
        *,
        ring_slot_bytes: int = 0,
        alignment: int = 4096,
        pin_memory: bool = False,
    ) -> None:
        self.alignment = max(512, int(alignment))
        self._pin_memory = bool(pin_memory)
        self._fds: dict[str, int] = {}
        self._direct_used: dict[str, bool] = {}
        self._lock = threading.Lock()
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="actuator-ssd-io",
        )
        self._ring_raw: list[Any] = [None, None]
        self._ring_aligned: list[Any] = [None, None]
        self._ring_h2d_events: list[Any] = [None, None]
        self._ring_cap = 0
        self._next_ring = 0
        self._scratch_raw: Any = None
        self._scratch_aligned: Any = None
        self._scratch_cap = 0
        self._closed = False
        if ring_slot_bytes > 0:
            self._ensure_ring(ring_slot_bytes)

    def _ensure_aligned_buf(self, nbytes: int, *, use_pin: bool) -> tuple[Any, Any]:
        import torch

        need = _align_up(max(self.alignment, int(nbytes)), self.alignment)
        raw = torch.empty(need + self.alignment, dtype=torch.uint8, pin_memory=use_pin)
        pad = (self.alignment - (raw.data_ptr() % self.alignment)) % self.alignment
        return raw, raw[pad : pad + need]

    def _ensure_ring(self, slot_bytes: int) -> None:
        need = _align_up(max(self.alignment, int(slot_bytes)), self.alignment)
        if self._ring_cap >= need and self._ring_aligned[0] is not None:
            return
        use_pin = self._pin_memory
        if use_pin:
            import torch

            use_pin = bool(torch.cuda.is_available())
        for idx in (0, 1):
            raw, aligned = self._ensure_aligned_buf(need, use_pin=use_pin)
            self._ring_raw[idx] = raw
            self._ring_aligned[idx] = aligned
        self._ring_cap = need

    def _ensure_scratch(self, nbytes: int) -> Any:
        need = _align_up(max(self.alignment, int(nbytes)), self.alignment)
        if self._scratch_cap < need or self._scratch_aligned is None:
            raw, aligned = self._ensure_aligned_buf(need, use_pin=False)
            self._scratch_raw = raw
            self._scratch_aligned = aligned
            self._scratch_cap = need
        return self._scratch_aligned

    def _open_fd(self, file_path: str, *, try_direct: bool = True) -> tuple[int, bool]:
        with self._lock:
            if file_path in self._fds:
                return self._fds[file_path], self._direct_used.get(file_path, False)
            o_direct = getattr(os, "O_DIRECT", 0) if (try_direct and sys.platform.startswith("linux")) else 0
            used_direct = False
            if o_direct:
                try:
                    fd = os.open(file_path, os.O_RDONLY | o_direct)
                    used_direct = True
                except OSError:
                    fd = os.open(file_path, os.O_RDONLY)
                    used_direct = False
            else:
                fd = os.open(file_path, os.O_RDONLY)
            self._fds[file_path] = fd
            self._direct_used[file_path] = used_direct
            return fd, used_direct

    def _reopen_buffered(self, file_path: str) -> int:
        with self._lock:
            old = self._fds.pop(file_path, None)
            if old is not None:
                try:
                    os.close(old)
                except OSError:
                    pass
            fd = os.open(file_path, os.O_RDONLY)
            self._fds[file_path] = fd
            self._direct_used[file_path] = False
            return fd

    @staticmethod
    def _pread_chunk(fd: int, buf_mv: memoryview, offset: int) -> int:
        if hasattr(os, "preadv"):
            return int(os.preadv(fd, [buf_mv], offset))
        data = os.pread(fd, len(buf_mv), offset)
        n = len(data)
        if n > 0:
            buf_mv[:n] = data
        return n

    def read_into_tensor(
        self,
        file_path: str | Path,
        data_offset: int,
        nbytes: int,
        dst_uint8: Any,
        *,
        alignment: int | None = None,
    ) -> None:
        """Read ``[data_offset : data_offset + nbytes]`` into ``dst_uint8`` using aligned I/O."""
        if nbytes <= 0:
            return
        path_str = str(file_path)
        align = max(512, int(alignment or self.alignment))
        aligned_start = (int(data_offset) // align) * align
        head_pad = int(data_offset) - aligned_start
        aligned_len = _align_up(head_pad + int(nbytes), align)

        fd, used_direct = self._open_fd(path_str)

        # Direct into dst if dst itself is aligned and has no head/tail padding; else aligned bounce scratch.
        can_direct_into_dst = (
            head_pad == 0
            and aligned_len == nbytes
            and dst_uint8.is_contiguous()
            and (dst_uint8.data_ptr() % align) == 0
        )
        if can_direct_into_dst:
            target_buf = dst_uint8[:aligned_len]
        else:
            target_buf = self._ensure_scratch(aligned_len)[:aligned_len]

        mv = memoryview(target_buf.numpy())
        need_min = head_pad + int(nbytes)
        read_total = 0
        while read_total < need_min:
            try:
                got = self._pread_chunk(fd, mv[read_total:aligned_len], aligned_start + read_total)
            except OSError:
                if used_direct:
                    fd = self._reopen_buffered(path_str)
                    used_direct = False
                    read_total = 0
                    continue
                raise
            if got <= 0:
                raise EOFError(
                    f"Short read on {path_str}: wanted {need_min} bytes at aligned offset "
                    f"{aligned_start}, got {read_total}."
                )
            read_total += got

        if not can_direct_into_dst:
            dst_uint8[:nbytes].copy_(target_buf[head_pad : head_pad + nbytes])

    def read_bytes(
        self,
        file_path: str | Path,
        data_offset: int,
        nbytes: int,
        *,
        alignment: int | None = None,
    ) -> bytes:
        """Synchronously read ``nbytes`` at ``data_offset`` using aligned ``preadv``."""
        import torch

        if nbytes <= 0:
            return b""
        dst = torch.empty(int(nbytes), dtype=torch.uint8)
        self.read_into_tensor(file_path, data_offset, int(nbytes), dst, alignment=alignment)
        return bytes(dst.numpy().tobytes())

    def mark_ring_h2d_done(self, ring_idx: int, event: Any) -> None:
        """Record the CUDA event signaled when async H2D from ``ring_idx`` completes."""
        self._ring_h2d_events[ring_idx] = event

    def submit_layer_read(
        self,
        slab_nbytes: int,
        disk_slices: Sequence[tuple[int, str, int, int, int]],
        ram_overlays: Sequence[tuple[int, Any]],
    ) -> concurrent.futures.Future[tuple[int, Any]]:
        """Queue an async background read of one Tier-3 layer into the 2-slot pinned host ring.

        ``disk_slices`` contains ``(slab_offset, file_path, data_offset, nbytes, alignment)``.
        ``ram_overlays`` contains ``(slab_offset, cpu_uint8_tensor)`` for small non-file metadata.
        Returns a Future resolving to ``(ring_idx, pinned_uint8_tensor)`` of length ``slab_nbytes``.
        """
        self._ensure_ring(slab_nbytes)
        ring_idx = self._next_ring
        self._next_ring = ring_idx ^ 1
        ring_buf = self._ring_aligned[ring_idx][:slab_nbytes]
        prior_event = self._ring_h2d_events[ring_idx]

        def _work() -> tuple[int, Any]:
            if prior_event is not None and hasattr(prior_event, "synchronize"):
                prior_event.synchronize()
            for slab_off, fpath, data_off, nbytes, align in disk_slices:
                self.read_into_tensor(
                    fpath,
                    data_off,
                    nbytes,
                    ring_buf[slab_off : slab_off + nbytes],
                    alignment=align,
                )
            for slab_off, overlay in ram_overlays:
                ring_buf[slab_off : slab_off + overlay.numel()].copy_(overlay)
            return ring_idx, ring_buf

        return self._executor.submit(_work)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(Exception):
            self._executor.shutdown(wait=True, cancel_futures=True)
        with self._lock:
            for fd in self._fds.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._fds.clear()
            self._direct_used.clear()
        self._ring_raw = [None, None]
        self._ring_aligned = [None, None]
        self._ring_h2d_events = [None, None]
        self._scratch_raw = None
        self._scratch_aligned = None

    def __del__(self) -> None:
        self.close()


class _NoopEvent:
    """CPU-compatible stand-in for ``torch.cuda.Event``."""

    def record(self, stream: Any = None) -> None:
        return None

    def query(self) -> bool:
        return True


@dataclass
class _TensorEntry:
    owner: Any
    attr_name: str
    kind: str  # "param" | "buffer" | "param_attr" | "attr"
    shape: tuple[int, ...]
    dtype: Any
    nbytes: int
    slab_offset: int
    orig_device: Any
    tier_spec: TensorTierSpec | None = None
    is_alias: bool = False


@dataclass
class _LayerPack:
    layer_idx: int
    layer: Any
    tier: TierKind  # "ram" | "ssd"
    entries: list[_TensorEntry]
    slab_nbytes: int
    host_slab: Any | None = None
    disk_slices: list[tuple[int, str, int, int, int]] | None = None
    ram_overlays: list[tuple[int, Any]] | None = None


@dataclass
class _GpuSlot:
    slot_id: int
    buf: Any
    h2d_done: Any
    compute_done: Any
    owner_pos: int | None = None
    in_use: bool = False
    pinned_turnaround: bool = False
    io_future: concurrent.futures.Future[Any] | None = None


def _flatten_nested(obj: Any, tensors: list[Any]) -> Any:
    import torch

    if isinstance(obj, torch.Tensor):
        idx = len(tensors)
        tensors.append(obj)
        return ("__T__", idx)
    if isinstance(obj, tuple):
        return ("__TUP__", tuple(_flatten_nested(x, tensors) for x in obj))
    if isinstance(obj, list):
        return ("__LST__", [_flatten_nested(x, tensors) for x in obj])
    if isinstance(obj, dict):
        return ("__DCT__", {k: _flatten_nested(v, tensors) for k, v in obj.items()})
    return ("__VAL__", obj)


def _unflatten_nested(template: Any, tensors: Sequence[Any]) -> Any:
    tag, payload = template
    if tag == "__T__":
        return tensors[payload]
    if tag == "__TUP__":
        return tuple(_unflatten_nested(x, tensors) for x in payload)
    if tag == "__LST__":
        return [_unflatten_nested(x, tensors) for x in payload]
    if tag == "__DCT__":
        return {k: _unflatten_nested(v, tensors) for k, v in payload.items()}
    return payload


class _LayerStreamController:
    """Manages GPU slab slots, async H2D prefetching, Tier-3 SSD I/O, and turnaround pinning."""

    def __init__(
        self,
        *,
        model: Any,
        plan: LayerStreamPlan,
        layers: list[Any],
        tier_specs: Sequence[TensorTierSpec] | None,
        target_device: Any,
    ) -> None:
        import torch

        self.model = model
        self.plan = plan
        self.layers = layers
        self.device = torch.device(target_device)
        self.is_cuda = bool(self.device.type == "cuda" and torch.cuda.is_available())
        self.depth = max(1, plan.prefetch_depth)
        self.streamed_indices = list(plan.streamed_layers)
        self.pos_by_layer = {layer_idx: pos for pos, layer_idx in enumerate(self.streamed_indices)}
        self.packs: list[_LayerPack] = []
        self.slots: list[_GpuSlot] = []
        self.copy_stream = torch.cuda.Stream(device=self.device) if self.is_cuda else None
        self.grad_anchor = torch.zeros(1, dtype=torch.float32, device=self.device, requires_grad=True)
        self.reader: DirectShardReader | None = None
        self._orig_layer_hooks: list[tuple[Any, bool, Any, bool, Any, bool, Any]] = []
        self._orig_gc_enable: tuple[bool, Any] | None = None
        self._orig_generate_hooks: list[tuple[Any, bool, Any]] = []
        self._paused: bool = False
        self._pause_state: dict[str, Any] | None = None
        self._saved_slot_count: int = 0
        self._refuse_generate: bool = False

        self.stats: dict[str, int | bool] = {
            "forward_calls": 0,
            "backward_calls": 0,
            "eval_calls": 0,
            "h2d_copies": 0,
            "ssd_reads": 0,
            "turnaround_hits": 0,
            "copy_stalls": 0,
            "promoted_depth": False,
            "slots_released": 0,
            "pauses": 0,
            "resumes": 0,
        }

        self._ensure_resident_params_on_device()
        self._pack_streamed_layers(tier_specs)
        self._init_slots()

    def _move_param_to_device(self, mod: Any, p_name: str, param: Any) -> None:
        import torch

        if param is None or param.is_meta:
            return
        if param.device != self.device:
            param.data = param.data.to(self.device)
        # Move companion bitsandbytes QuantState cleanly onto execution device.
        qstate = getattr(param, "quant_state", None)
        if qstate is not None:
            if hasattr(qstate, "to") and callable(qstate.to):
                moved_q = qstate.to(self.device)
                if moved_q is not None:
                    param.quant_state = moved_q
            else:
                for q_attr in ("absmax", "code", "offset"):
                    qt = getattr(qstate, q_attr, None)
                    if isinstance(qt, torch.Tensor) and not qt.is_meta and qt.device != self.device:
                        setattr(qstate, q_attr, qt.to(self.device))
                state2 = getattr(qstate, "state2", None)
                if state2 is not None:
                    for q_attr in ("absmax", "code", "offset"):
                        qt = getattr(state2, q_attr, None)
                        if isinstance(qt, torch.Tensor) and not qt.is_meta and qt.device != self.device:
                            setattr(state2, q_attr, qt.to(self.device))
        # Move companion packed expert scales onto execution device.
        if is_packed_expert_param(param):
            for comp_attr in ("scales", "packed_scales", "weight_scale", "scale", "extra_scales"):
                comp = getattr(param, comp_attr, None)
                if isinstance(comp, torch.Tensor) and not comp.is_meta and comp.device != self.device:
                    setattr(param, comp_attr, comp.to(self.device))

    def _ensure_resident_params_on_device(self) -> None:
        """Keep non-layer modules (embed_tokens, norm, lm_head, rotary_emb), Tier-1 resident
        layers, and all trainable LoRA params on ``self.device``."""
        if not self.is_cuda:
            return
        import torch

        streamed_mod_ids: set[int] = set()
        for layer_idx in self.streamed_indices:
            for mod in self.layers[layer_idx].modules():
                streamed_mod_ids.add(id(mod))

        for mod in self.model.modules():
            if _is_frozen_table_module(mod):
                continue
            if id(mod) in streamed_mod_ids:
                # Streamed layers keep only trainable params, tiny 0-D quant_state offsets, and non-persistent buffers resident on GPU.
                for p_name, param in list(mod.named_parameters(recurse=False)):
                    if param is not None and param.requires_grad and not param.is_meta and param.device != self.device:
                        param.data = param.data.to(self.device)
                    qstate = getattr(param, "quant_state", None)
                    if qstate is not None:
                        off = getattr(qstate, "offset", None)
                        if isinstance(off, torch.Tensor) and not off.is_meta and off.device != self.device:
                            qstate.offset = off.to(self.device)
                        state2 = getattr(qstate, "state2", None)
                        if state2 is not None:
                            off2 = getattr(state2, "offset", None)
                            if isinstance(off2, torch.Tensor) and not off2.is_meta and off2.device != self.device:
                                state2.offset = off2.to(self.device)
                non_persistent = getattr(mod, "_non_persistent_buffers_set", set())
                for b_name, buf in list(mod.named_buffers(recurse=False)):
                    if (
                        b_name in non_persistent
                        and buf is not None
                        and not buf.is_meta
                        and buf.device != self.device
                    ):
                        mod._buffers[b_name] = buf.to(self.device)
                continue

            # Tier-1 VRAM layers AND all non-layer modules (embed_tokens, norm, lm_head, rotary_emb, etc.)
            for p_name, param in list(mod.named_parameters(recurse=False)):
                self._move_param_to_device(mod, p_name, param)
            for b_name, buf in list(mod.named_buffers(recurse=False)):
                if buf is not None and not buf.is_meta and buf.device != self.device:
                    mod._buffers[b_name] = buf.to(self.device)

    def _make_event(self) -> Any:
        if self.is_cuda:
            import torch

            return torch.cuda.Event()
        return _NoopEvent()

    def _pack_streamed_layers(self, tier_specs: Sequence[TensorTierSpec] | None) -> None:
        import torch

        specs_by_layer = _group_tier_specs_by_layer(tier_specs)
        max_ssd_slab = 0

        for layer_idx in self.streamed_indices:
            layer = self.layers[layer_idx]
            tier = self.plan.layer_tiers[layer_idx]
            lspecs = specs_by_layer.get(layer_idx, ())
            raw_entries = _iter_layer_frozen_tensors(layer)

            entries: list[_TensorEntry] = []
            allocated_by_key: dict[tuple[Any, ...], int] = {}
            offset = 0
            for owner, attr_name, kind, tensor, rel_key in raw_entries:
                spec = _match_spec_for_entry(
                    rel_key, layer_idx, lspecs, owner=owner, attr_name=attr_name, kind=kind, tensor=tensor
                )
                is_unmat = _is_unmaterialized_ssd(tensor, spec)
                nbytes = (
                    int(spec.nbytes)
                    if (is_unmat and spec is not None)
                    else _tensor_nbytes(tensor)
                )
                if is_unmat and tensor.numel() == 0 and spec is not None and tensor.dtype == torch.uint8:
                    shape = (int(spec.nbytes),)
                else:
                    shape = tuple(int(d) for d in tensor.shape)
                dkey = _entry_dedup_key(owner, attr_name, kind, tensor, spec)
                if dkey in allocated_by_key:
                    entry_offset = allocated_by_key[dkey]
                    is_alias = True
                else:
                    entry_offset = offset
                    allocated_by_key[dkey] = entry_offset
                    offset = _align_up(offset + nbytes, _SLAB_ALIGN)
                    is_alias = False
                entry = _TensorEntry(
                    owner=owner,
                    attr_name=attr_name,
                    kind=kind,
                    shape=shape,
                    dtype=tensor.dtype,
                    nbytes=nbytes,
                    slab_offset=entry_offset,
                    orig_device=tensor.device,
                    tier_spec=spec,
                    is_alias=is_alias,
                )
                entries.append(entry)
            del raw_entries

            slab_nbytes = max(offset, _SLAB_ALIGN)
            if tier == "ssd":
                disk_slices: list[tuple[int, str, int, int, int]] = []
                ram_overlays: list[tuple[int, Any]] = []
                for entry in entries:
                    if entry.is_alias:
                        continue
                    spec = entry.tier_spec
                    if spec is not None and spec.file_path is not None:
                        disk_slices.append(
                            (
                                entry.slab_offset,
                                str(spec.file_path),
                                int(spec.data_offset),
                                entry.nbytes,
                                int(spec.alignment),
                            )
                        )
                    else:
                        tensor = self._get_entry_tensor(entry)
                        if _is_unmaterialized_ssd(tensor, spec):
                            raise RuntimeError(
                                f"Tier-3 SSD layer {layer_idx} tensor {entry.attr_name!r} is unmaterialized "
                                "without a backing file_path in tier_specs."
                            )
                        raw_cpu = (
                            tensor.detach()
                            .to("cpu")
                            .reshape(-1)
                            .contiguous()
                            .view(torch.uint8)
                            .clone()
                        )
                        ram_overlays.append((entry.slab_offset, raw_cpu))
                pack = _LayerPack(
                    layer_idx=layer_idx,
                    layer=layer,
                    tier="ssd",
                    entries=entries,
                    slab_nbytes=slab_nbytes,
                    disk_slices=disk_slices,
                    ram_overlays=ram_overlays,
                )
                max_ssd_slab = max(max_ssd_slab, slab_nbytes)
            else:
                host_slab = torch.empty(slab_nbytes, dtype=torch.uint8, pin_memory=self.is_cuda)
                for entry in entries:
                    if entry.is_alias:
                        continue
                    tensor = self._get_entry_tensor(entry)
                    spec = entry.tier_spec
                    if _is_unmaterialized_ssd(tensor, spec):
                        if spec is None or spec.file_path is None:
                            raise RuntimeError(
                                f"Tier-2 RAM layer {layer_idx} tensor {entry.attr_name!r} is unmaterialized "
                                "without a backing file_path."
                            )
                        if self.reader is None:
                            self.reader = DirectShardReader(pin_memory=self.is_cuda)
                        self.reader.read_into_tensor(
                            spec.file_path,
                            spec.data_offset,
                            entry.nbytes,
                            host_slab[entry.slab_offset : entry.slab_offset + entry.nbytes],
                            alignment=spec.alignment,
                        )
                    else:
                        raw_cpu = (
                            tensor.detach()
                            .to("cpu")
                            .reshape(-1)
                            .contiguous()
                            .view(torch.uint8)
                        )
                        host_slab[entry.slab_offset : entry.slab_offset + entry.nbytes].copy_(
                            raw_cpu
                        )
                        del raw_cpu, tensor
                        self._assign_entry_tensor(
                            entry, torch.empty(0, dtype=entry.dtype, device=self.device)
                        )
                pack = _LayerPack(
                    layer_idx=layer_idx,
                    layer=layer,
                    tier="ram",
                    entries=entries,
                    slab_nbytes=slab_nbytes,
                    host_slab=host_slab,
                )

            self.packs.append(pack)
            # Free original VRAM/CPU copies immediately by binding 0-byte placeholders.
            self._unbind_pack(pack)

        if max_ssd_slab > 0:
            if self.reader is None:
                self.reader = DirectShardReader(
                    ring_slot_bytes=max_ssd_slab,
                    pin_memory=self.is_cuda,
                )
            else:
                self.reader._ensure_ring(max_ssd_slab)

        if self.is_cuda:
            torch.cuda.empty_cache()

    def _init_slots(self) -> None:
        import torch

        if not self.packs:
            return
        max_slab = max(p.slab_nbytes for p in self.packs)
        n_slots = max(1, min(len(self.packs), self.depth + 1))
        for sid in range(n_slots):
            buf = torch.empty(max_slab, dtype=torch.uint8, device=self.device)
            self.slots.append(
                _GpuSlot(
                    slot_id=sid,
                    buf=buf,
                    h2d_done=self._make_event(),
                    compute_done=self._make_event(),
                )
            )

    @staticmethod
    def _get_entry_tensor(entry: _TensorEntry) -> Any:
        if entry.kind == "param":
            return entry.owner._parameters[entry.attr_name]
        if entry.kind == "buffer":
            return entry.owner._buffers[entry.attr_name]
        if entry.kind == "param_attr":
            p_name, comp_attr = entry.attr_name.split(".", 1)
            return getattr(entry.owner._parameters[p_name], comp_attr)
        return getattr(entry.owner, entry.attr_name)

    @staticmethod
    def _set_param_tensor(owner: Any, attr_name: str, tensor: Any) -> None:
        import torch

        param = owner._parameters[attr_name]
        if param is not None and not param.is_meta and param.device.type == tensor.device.type:
            param.data = tensor
            return
        if param is None or type(param) is torch.nn.Parameter:
            new_p = torch.nn.Parameter(tensor, requires_grad=False)
        else:
            new_p = torch.Tensor._make_subclass(type(param), tensor, False)
        if param is not None and getattr(param, "__dict__", None):
            new_p.__dict__.update(param.__dict__)
        owner._parameters[attr_name] = new_p

    def _bind_pack(self, pack: _LayerPack, slot_buf: Any) -> None:
        for entry in pack.entries:
            view = (
                slot_buf[entry.slab_offset : entry.slab_offset + entry.nbytes]
                .view(entry.dtype)
                .reshape(entry.shape)
            )
            self._assign_entry_tensor(entry, view)

    def _unbind_pack(self, pack: _LayerPack) -> None:
        import torch

        for entry in pack.entries:
            empty = torch.empty(0, dtype=entry.dtype, device=self.device)
            self._assign_entry_tensor(entry, empty)

    def _find_slot_for(self, pos: int) -> _GpuSlot | None:
        for slot in self.slots:
            if slot.owner_pos == pos:
                return slot
        return None

    def _acquire_free_slot(self, avoid_pos: int | None = None) -> _GpuSlot | None:
        # Prefer completely empty slots first.
        for slot in self.slots:
            if slot.owner_pos is None and not slot.in_use:
                return slot
        # Next, evict any non-in-use, non-pinned slot.
        for slot in self.slots:
            if not slot.in_use and not slot.pinned_turnaround and slot.owner_pos != avoid_pos:
                return slot
        # Finally, evict stale turnaround slots (e.g., if a forward was abandoned or eval ran).
        for slot in self.slots:
            if not slot.in_use and slot.owner_pos != avoid_pos:
                return slot
        return None

    def _start_load_into_slot(self, pos: int, slot: _GpuSlot) -> None:
        if slot.owner_pos is not None and slot.owner_pos != pos:
            self._unbind_pack(self.packs[slot.owner_pos])
        pack = self.packs[pos]
        slot.owner_pos = pos
        slot.pinned_turnaround = False
        slot.io_future = None

        if pack.tier == "ssd":
            assert self.reader is not None
            slot.io_future = self.reader.submit_layer_read(
                pack.slab_nbytes,
                pack.disk_slices or (),
                pack.ram_overlays or (),
            )
            self.stats["ssd_reads"] = int(self.stats["ssd_reads"]) + 1
            return

        # Tier-2 RAM -> async H2D on dedicated copy_stream.
        assert pack.host_slab is not None
        self._queue_h2d(slot, pack.host_slab, pack.slab_nbytes)

    def _queue_h2d(self, slot: _GpuSlot, src_slab: Any, slab_nbytes: int) -> None:
        import torch

        if self.is_cuda:
            assert self.copy_stream is not None
            self.copy_stream.wait_event(slot.compute_done)
            with torch.cuda.stream(self.copy_stream):
                slot.buf[:slab_nbytes].copy_(src_slab[:slab_nbytes], non_blocking=True)
                slot.h2d_done.record(self.copy_stream)
        else:
            slot.buf[:slab_nbytes].copy_(src_slab[:slab_nbytes])
        self.stats["h2d_copies"] = int(self.stats["h2d_copies"]) + 1

    def prefetch(self, target_pos: int) -> None:
        """Issue non-blocking prefetch (SSD I/O or async H2D) for streamed position ``target_pos``."""
        if target_pos < 0 or target_pos >= len(self.packs):
            return
        if self._find_slot_for(target_pos) is not None:
            return
        slot = self._acquire_free_slot(avoid_pos=target_pos)
        if slot is None:
            return
        self._start_load_into_slot(target_pos, slot)

    def _maybe_promote_depth(self) -> None:
        import torch

        if not self.plan.can_promote_depth or self.depth >= 2 or len(self.packs) < 3:
            return
        if int(self.stats["copy_stalls"]) < 2:
            return
        max_slab = max(p.slab_nbytes for p in self.packs)
        if self.is_cuda:
            free_b, _ = torch.cuda.mem_get_info(self.device)
            if free_b < max_slab + 128 * 1024 * 1024:
                return
        new_buf = torch.empty(max_slab, dtype=torch.uint8, device=self.device)
        self.slots.append(
            _GpuSlot(
                slot_id=len(self.slots),
                buf=new_buf,
                h2d_done=self._make_event(),
                compute_done=self._make_event(),
            )
        )
        self.depth = 2
        self.stats["promoted_depth"] = True

    def _ensure_ready(self, pos: int) -> _GpuSlot:
        import torch

        slot = self._find_slot_for(pos)
        if slot is None:
            slot = self._acquire_free_slot(avoid_pos=pos)
            if slot is None:
                raise RuntimeError(
                    f"No free GPU slot available for streamed layer {self.streamed_indices[pos]}."
                )
            self._start_load_into_slot(pos, slot)
        elif slot.pinned_turnaround:
            self.stats["turnaround_hits"] = int(self.stats["turnaround_hits"]) + 1
            slot.pinned_turnaround = False

        # If Tier-3 SSD read is in flight on I/O thread, join it and queue H2D now.
        if slot.io_future is not None:
            ring_idx, ring_slab = slot.io_future.result()
            slot.io_future = None
            self._queue_h2d(slot, ring_slab, self.packs[pos].slab_nbytes)
            if self.is_cuda and self.reader is not None:
                self.reader.mark_ring_h2d_done(ring_idx, slot.h2d_done)

        if self.is_cuda:
            if not slot.h2d_done.query():
                self.stats["copy_stalls"] = int(self.stats["copy_stalls"]) + 1
                self._maybe_promote_depth()
            torch.cuda.current_stream(self.device).wait_event(slot.h2d_done)

        slot.in_use = True
        self._bind_pack(self.packs[pos], slot.buf)
        return slot

    def _release_slot(self, pos: int, slot: _GpuSlot, *, keep_turnaround: bool) -> None:
        import torch

        if self.is_cuda:
            slot.compute_done.record(torch.cuda.current_stream(self.device))
        slot.in_use = False
        if keep_turnaround:
            slot.pinned_turnaround = True
        else:
            self._unbind_pack(self.packs[pos])
            slot.owner_pos = None
            slot.pinned_turnaround = False
            self.stats["slots_released"] = int(self.stats["slots_released"]) + 1

    def prepare_forward(self, pos: int) -> _GpuSlot:
        self.stats["forward_calls"] = int(self.stats["forward_calls"]) + 1
        slot = self._ensure_ready(pos)
        for k in range(1, self.depth + 1):
            if pos + k < len(self.packs):
                self.prefetch(pos + k)
        return slot

    def finish_forward(self, pos: int, slot: _GpuSlot) -> None:
        keep = pos >= len(self.packs) - self.depth
        self._release_slot(pos, slot, keep_turnaround=keep)

    def prepare_backward(self, pos: int) -> _GpuSlot:
        self.stats["backward_calls"] = int(self.stats["backward_calls"]) + 1
        slot = self._ensure_ready(pos)
        for k in range(1, self.depth + 1):
            if pos - k >= 0:
                self.prefetch(pos - k)
        return slot

    def finish_backward(self, pos: int, slot: _GpuSlot) -> None:
        keep = pos < self.depth
        self._release_slot(pos, slot, keep_turnaround=keep)

    def prepare_eval(self, pos: int) -> _GpuSlot:
        self.stats["eval_calls"] = int(self.stats["eval_calls"]) + 1
        slot = self._ensure_ready(pos)
        for k in range(1, self.depth + 1):
            if pos + k < len(self.packs):
                self.prefetch(pos + k)
        return slot

    def finish_eval(self, pos: int, slot: _GpuSlot) -> None:
        self._release_slot(pos, slot, keep_turnaround=False)

    def active_resident_count(self) -> int:
        return sum(1 for slot in self.slots if slot.owner_pos is not None)

    def _allocate_slots(self) -> None:
        import torch

        self.slots.clear()
        if self.packs:
            max_slab = max(p.slab_nbytes for p in self.packs)
            n_slots = max(1, min(len(self.packs), max(self.depth + 1, self._saved_slot_count)))
            for sid in range(n_slots):
                buf = torch.empty(max_slab, dtype=torch.uint8, device=self.device)
                self.slots.append(
                    _GpuSlot(
                        slot_id=sid,
                        buf=buf,
                        h2d_done=self._make_event(),
                        compute_done=self._make_event(),
                    )
                )

    def pause(self) -> dict[str, Any]:
        """Non-destructively pause layer streaming and offload all resident GPU state to CPU.

        Drains ``copy_stream`` and any in-flight Tier-3 SSD ``io_future``s, unbinds all
        currently-bound GPU packs, offloads all resident GPU tensors (preserving
        ``nn.Parameter`` identity, storage sharing, and frozen-table ``_gpu_bytes`` /
        ``_weight_scale``) with atomic rollback on any failure, and only then releases GPU
        streaming slot buffers and CUDA staging/scratch caches. Idempotent when already paused.
        """
        import torch

        if self._paused:
            return {
                "paused": True,
                "already_paused": True,
                "slots_freed": 0,
                "offloaded_params": 0,
                "offloaded_buffers": 0,
                "offloaded_bytes": 0,
            }

        # 1. Drain GPU streams and pending Tier-3 SSD I/O futures cleanly.
        if self.is_cuda:
            if self.copy_stream is not None:
                self.copy_stream.synchronize()
            torch.cuda.synchronize(self.device)

        for slot in self.slots:
            if slot.io_future is not None:
                with contextlib.suppress(Exception):
                    slot.io_future.result()
                slot.io_future = None

        if self.reader is not None:
            self.reader._ring_h2d_events = [None, None]

        # 2. Unbind every pack BEFORE resident offload so bound slot views are never copied to
        # CPU, while keeping self.slots allocated until offload succeeds cleanly.
        for pack in self.packs:
            self._unbind_pack(pack)
        for slot in self.slots:
            slot.owner_pos = None
            slot.in_use = False
            slot.pinned_turnaround = False

        # 3. Offload all resident GPU tensors atomically (CPU-backed rollback; zero CUDA tensors retained).
        pstate = offload_resident_gpu_state(self.model, grad_anchor=self.grad_anchor)

        # 4. Release GPU streaming slot buffers, scratch caches, and CUDA memory cleanly,
        # rolling back atomically on ANY exception or interruption before committing paused state.
        slots_freed = len(self.slots)
        self._saved_slot_count = max(self._saved_slot_count, slots_freed)
        try:
            self.slots.clear()
            with contextlib.suppress(ImportError):
                from actuator.adapters.trl.fastpath import checkpoint as fp_ckpt

                fp_ckpt.clear_staging()
            with contextlib.suppress(ImportError):
                from actuator.adapters.trl.fastpath import gguf_kernels

                gguf_kernels.clear_scratch_cache()

            gc.collect()
            if self.is_cuda:
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()

            result = {
                "paused": True,
                "already_paused": False,
                "slots_freed": slots_freed,
                "offloaded_params": len(pstate["params"]),
                "offloaded_buffers": len(pstate["buffers"]),
                "offloaded_bytes": int(pstate["offloaded_bytes"]),
            }
            self._pause_state = pstate
            self._paused = True
            self.stats["pauses"] = int(self.stats["pauses"]) + 1
            return result
        except BaseException:
            self._pause_state = None
            self._paused = False
            with contextlib.suppress(Exception):
                restore_resident_gpu_state(pstate, grad_anchor=self.grad_anchor)
            with contextlib.suppress(Exception):
                self._allocate_slots()
            raise

    def resume(self) -> dict[str, Any]:
        """Restore resident GPU weights, LoRA parameters, and streaming slot buffers cleanly.

        Preserves ``nn.Parameter`` object identity (keeping ``optimizer.state[param]`` keys and
        gradients 100% intact), reallocates the GPU slot pool, and resets prefetch/turnaround
        state so the very next forward/backward streams bit-identically. Idempotent when active.
        """
        import torch

        if not self._paused:
            return {
                "resumed": True,
                "already_resumed": True,
                "slots_allocated": len(self.slots),
                "restored_params": 0,
            }

        pstate = self._pause_state or {}
        restored_params = restore_resident_gpu_state(pstate, grad_anchor=self.grad_anchor)

        if self.reader is not None:
            self.reader._ring_h2d_events = [None, None]

        # Reallocate GPU slot pool cleanly with fresh events and reset prefetch state.
        self._allocate_slots()

        self._pause_state = None
        self._paused = False
        self.stats["resumes"] = int(self.stats["resumes"]) + 1

        if self.is_cuda:
            torch.cuda.synchronize(self.device)

        return {
            "resumed": True,
            "already_resumed": False,
            "slots_allocated": len(self.slots),
            "restored_params": restored_params,
        }

    def restore_and_close(self, *, restore: bool = True) -> None:
        import torch

        pstate = self._pause_state
        was_paused = self._paused
        self._pause_state = None
        self._paused = False

        if restore and was_paused and pstate is not None:
            with contextlib.suppress(Exception):
                restore_resident_gpu_state(pstate, grad_anchor=self.grad_anchor)

        if restore and self.is_cuda:
            torch.cuda.synchronize(self.device)

        # Cancel/drain any pending I/O futures first.
        for slot in self.slots:
            if slot.io_future is not None:
                with contextlib.suppress(Exception):
                    slot.io_future.result()
                slot.io_future = None

        # Restore every offloaded layer's tensors cleanly (RAM -> CPU, Tier-3 SSD -> meta placeholders
        # so uninstalling never reads 100+ GB from SSD back into host RAM!).
        for pack in self.packs:
            if pack.tier == "ram" and pack.host_slab is not None:
                restored_cache: dict[tuple[int, Any, tuple[int, ...]], Any] = {}
                for entry in pack.entries:
                    ckey = (entry.slab_offset, entry.dtype, entry.shape)
                    restored = restored_cache.get(ckey)
                    if restored is None:
                        raw = pack.host_slab[entry.slab_offset : entry.slab_offset + entry.nbytes]
                        # Zero-copy view into host_slab avoids doubling host RAM (e.g. +80 GiB) on teardown.
                        restored = raw.view(entry.dtype).reshape(entry.shape)
                        restored_cache[ckey] = restored
                    self._assign_entry_tensor(entry, restored)
                pack.host_slab = None
            elif pack.tier == "ssd":
                overlays_by_off = {off: ov for off, ov in (pack.ram_overlays or ())}
                restored_overlays: dict[tuple[int, Any, tuple[int, ...]], Any] = {}
                for entry in pack.entries:
                    spec = entry.tier_spec
                    if spec is not None and spec.file_path is not None:
                        restored = torch.empty(entry.shape, dtype=entry.dtype, device="meta")
                    elif entry.slab_offset in overlays_by_off:
                        okey = (entry.slab_offset, entry.dtype, entry.shape)
                        restored = restored_overlays.get(okey)
                        if restored is None:
                            restored = (
                                overlays_by_off[entry.slab_offset]
                                .clone()
                                .view(entry.dtype)
                                .reshape(entry.shape)
                            )
                            restored_overlays[okey] = restored
                    else:
                        restored = torch.empty(entry.shape, dtype=entry.dtype, device="meta")
                    self._assign_entry_tensor(entry, restored)

        # Restore wrapped layer methods and checkpoint hooks.
        for (
            layer,
            had_fwd,
            orig_fwd,
            had_gc,
            orig_gc,
            had_gc_fn,
            orig_gc_fn,
        ) in self._orig_layer_hooks:
            if had_fwd:
                layer.forward = orig_fwd
            else:
                layer.__dict__.pop("forward", None)
            if had_gc:
                layer.gradient_checkpointing = orig_gc
            if had_gc_fn:
                layer._gradient_checkpointing_func = orig_gc_fn
            elif "_gradient_checkpointing_func" in layer.__dict__:
                layer.__dict__.pop("_gradient_checkpointing_func", None)
            if hasattr(layer, _STREAM_MANAGED_ATTR):
                delattr(layer, _STREAM_MANAGED_ATTR)
        self._orig_layer_hooks.clear()

        if self._orig_gc_enable is not None:
            had_attr, orig_fn = self._orig_gc_enable
            if had_attr:
                self.model.gradient_checkpointing_enable = orig_fn
            else:
                self.model.__dict__.pop("gradient_checkpointing_enable", None)
            self._orig_gc_enable = None

        for target_mod, had_gen, orig_gen in self._orig_generate_hooks:
            if had_gen:
                target_mod.generate = orig_gen
            else:
                target_mod.__dict__.pop("generate", None)
        self._orig_generate_hooks.clear()

        if self.reader is not None:
            self.reader.close()
            self.reader = None

        self.slots.clear()
        self.packs.clear()
        if restore and self.is_cuda:
            torch.cuda.empty_cache()

    @classmethod
    def _assign_entry_tensor(cls, entry: _TensorEntry, tensor: Any) -> None:
        if entry.kind == "param":
            cls._set_param_tensor(entry.owner, entry.attr_name, tensor)
        elif entry.kind == "buffer":
            entry.owner._buffers[entry.attr_name] = tensor
        elif entry.kind == "param_attr":
            p_name, comp_attr = entry.attr_name.split(".", 1)
            setattr(entry.owner._parameters[p_name], comp_attr, tensor)
        else:
            setattr(entry.owner, entry.attr_name, tensor)


def _build_streamed_checkpoint_fn() -> type:
    import torch

    from actuator.adapters.trl.fastpath import checkpoint as fp_ckpt

    class _StreamedLayerCheckpoint(torch.autograd.Function):
        """Synchronous per-layer streaming checkpoint: forward offloads input + streams weights;
        backward restores input + streams weights in reverse + runs backward + releases slot in finally.
        """

        @staticmethod
        def forward(
            ctx: Any,
            controller: _LayerStreamController,
            pos: int,
            preserve_rng: bool,
            raw_fn: Any,
            in_template: Any,
            out_box: list[Any],
            has_anchor: bool,
            *flat_tensors: Any,
        ) -> Any:
            ctx.controller = controller
            ctx.pos = pos
            ctx.preserve_rng = preserve_rng
            ctx.raw_fn = raw_fn
            ctx.in_template = in_template
            ctx.has_anchor = has_anchor
            ctx.n_real_inputs = len(flat_tensors) - (1 if has_anchor else 0)
            ctx.input_req_grad = [
                bool(isinstance(t, torch.Tensor) and t.requires_grad)
                for t in flat_tensors[: ctx.n_real_inputs]
            ]

            cuda_avail = torch.cuda.is_available()
            ctx.device_autocast = {
                "enabled": torch.is_autocast_enabled("cuda") if cuda_avail else False,
                "dtype": torch.get_autocast_dtype("cuda") if cuda_avail else torch.bfloat16,
                "cache_enabled": torch.is_autocast_cache_enabled(),
            }
            ctx.cpu_autocast = {
                "enabled": torch.is_autocast_enabled("cpu"),
                "dtype": torch.get_autocast_dtype("cpu"),
                "cache_enabled": torch.is_autocast_cache_enabled(),
            }

            real_tensors = list(flat_tensors[: ctx.n_real_inputs])
            devices = sorted(
                {t.device.index for t in real_tensors if isinstance(t, torch.Tensor) and t.is_cuda}
            )
            ctx.devices = devices if preserve_rng else []
            if preserve_rng:
                ctx.cpu_state = torch.get_rng_state()
                ctx.device_states = [torch.cuda.get_rng_state(d) for d in ctx.devices]

            # Offload layer's primary input hidden state to pinned host RAM (zero inter-layer activation growth).
            ctx.host_offload = None
            ctx.host_cpu_clone = None
            is_last_streamed = pos == len(controller.packs) - 1
            to_save: list[Any] = list(real_tensors)
            if real_tensors and isinstance(real_tensors[0], torch.Tensor):
                first = real_tensors[0]
                if first.is_cuda and not is_last_streamed:
                    ctx.host_offload = fp_ckpt.HostOffload(first)
                    to_save[0] = None
                elif not first.is_cuda and not is_last_streamed:
                    ctx.host_cpu_clone = first.detach().clone()
                    to_save[0] = None

            ctx.save_for_backward(*to_save)

            args, kwargs = _unflatten_nested(in_template, real_tensors)
            slot = controller.prepare_forward(pos)
            try:
                with torch.no_grad(), fp_ckpt.forwarding_scope():
                    outputs = raw_fn(*args, **kwargs)
            finally:
                if ctx.host_offload is not None:
                    first_dev = real_tensors[0].device
                    torch.cuda.current_stream(first_dev).wait_stream(fp_ckpt._stream(first_dev))
                controller.finish_forward(pos, slot)

            out_tensors: list[torch.Tensor] = []
            out_template = _flatten_nested(outputs, out_tensors)
            non_diff = [
                t for t in out_tensors if not (t.is_floating_point() or t.is_complex())
            ]
            if non_diff:
                ctx.mark_non_differentiable(*non_diff)
            out_box.clear()
            out_box.append((len(out_tensors), out_template))
            if len(out_tensors) == 1:
                return out_tensors[0]
            return tuple(out_tensors)

        @staticmethod
        def backward(ctx: Any, *grads: Any) -> Any:
            controller: _LayerStreamController = ctx.controller
            pos: int = ctx.pos
            saved = list(ctx.saved_tensors)
            host_offload = ctx.host_offload
            ctx.host_offload = None
            staging_release = None
            if host_offload is not None:
                saved[0], staging_release = host_offload.read_back_staged()
            elif ctx.host_cpu_clone is not None:
                saved[0] = ctx.host_cpu_clone
                ctx.host_cpu_clone = None

            slot = controller.prepare_backward(pos)
            try:
                detached: list[torch.Tensor] = []
                for tensor, wants_grad in zip(saved, ctx.input_req_grad, strict=True):
                    if isinstance(tensor, torch.Tensor):
                        t = tensor.detach().requires_grad_(wants_grad)
                    else:
                        t = tensor
                    detached.append(t)

                args, kwargs = _unflatten_nested(ctx.in_template, detached)
                layer = controller.packs[pos].layer
                cuda_avail = torch.cuda.is_available()
                with torch.random.fork_rng(
                    devices=ctx.devices,
                    enabled=bool(ctx.preserve_rng),
                    device_type="cuda" if cuda_avail else "cpu",
                ):
                    if ctx.preserve_rng:
                        torch.set_rng_state(ctx.cpu_state)
                        for dev, state in zip(ctx.devices, ctx.device_states, strict=True):
                            torch.cuda.set_rng_state(state, dev)
                    with (
                        fp_ckpt.replay_scope(layer),
                        torch.enable_grad(),
                        torch.amp.autocast("cpu", **ctx.cpu_autocast),
                    ):
                        if cuda_avail:
                            with torch.amp.autocast("cuda", **ctx.device_autocast):
                                outputs = ctx.raw_fn(*args, **kwargs)
                        else:
                            outputs = ctx.raw_fn(*args, **kwargs)

                out_tensors: list[torch.Tensor] = []
                _flatten_nested(outputs, out_tensors)
                pairs = [
                    (out_t, g)
                    for out_t, g in zip(out_tensors, grads, strict=True)
                    if isinstance(out_t, torch.Tensor) and out_t.requires_grad and g is not None
                ]
                if pairs:
                    torch.autograd.backward(
                        [p[0] for p in pairs],
                        [p[1] for p in pairs],
                    )
                in_grads = tuple(
                    t.grad if (isinstance(t, torch.Tensor) and wants) else None
                    for t, wants in zip(detached, ctx.input_req_grad, strict=True)
                )
                anchor_grad = (None,) if ctx.has_anchor else ()
                return (None, None, None, None, None, None, None) + in_grads + anchor_grad
            finally:
                if staging_release is not None:
                    staging, st_slot, st_dev = staging_release
                    staging.compute_done[st_slot].record(torch.cuda.current_stream(st_dev))
                    staging.in_use[st_slot] = False
                controller.finish_backward(pos, slot)

    return _StreamedLayerCheckpoint


_STREAMED_CKPT_CLS: type | None = None


def _get_streamed_checkpoint_cls() -> type:
    global _STREAMED_CKPT_CLS
    if _STREAMED_CKPT_CLS is None:
        _STREAMED_CKPT_CLS = _build_streamed_checkpoint_fn()
    return _STREAMED_CKPT_CLS


def _cuda_tensor_dedup_key(tensor: Any) -> tuple[Any, ...] | None:
    try:
        ptr = int(tensor.untyped_storage().data_ptr())
        if ptr != 0:
            return (
                str(tensor.device),
                ptr,
                int(tensor.storage_offset()),
                tuple(int(d) for d in tensor.shape),
                tuple(int(s) for s in tensor.stride()),
                tensor.dtype,
            )
    except Exception:  # noqa: BLE001
        pass
    return None


def offload_resident_gpu_state(
    model: Any,
    *,
    grad_anchor: Any = None,
) -> dict[str, Any]:
    """Atomically offload all resident CUDA tensors on ``model`` to CPU.

    Preserves ``nn.Parameter`` object identity (keeping ``optimizer.state[param]`` keys intact),
    preserves shared-storage deduplication, and covers packed experts, BNB ``quant_state``,
    registered buffers, and frozen lookup tables (both ``_gpu_bytes`` and ``_weight_scale``).
    Never retains original CUDA tensor references in any rollback structure so GPU memory is
    freed immediately as tensors move to CPU; on any ``BaseException`` mid-offload, rolls back
    all already-moved CPU tensors onto their original devices via :func:`restore_resident_gpu_state`.
    """
    import torch

    offloaded_params: list[tuple[Any, Any, tuple[Any, ...] | None]] = []
    offloaded_grads: list[tuple[Any, Any]] = []
    offloaded_attrs: list[tuple[Any, str, Any]] = []
    offloaded_buffers: list[tuple[Any, str, Any, tuple[Any, ...] | None]] = []
    offloaded_frozen_tables: list[tuple[Any, str, Any]] = []
    cpu_by_key: dict[tuple[Any, ...], Any] = {}
    seen_mods: set[int] = set()
    seen_params: set[int] = set()
    offloaded_bytes = 0
    anchor_orig_dev: Any = None

    def _move_tensor_dedup(tensor: Any) -> tuple[Any, tuple[Any, ...] | None]:
        nonlocal offloaded_bytes
        dkey = _cuda_tensor_dedup_key(tensor)
        if dkey is not None and dkey in cpu_by_key:
            return cpu_by_key[dkey], dkey
        cpu_t = tensor.detach().to("cpu", non_blocking=False)
        offloaded_bytes += _tensor_nbytes(tensor)
        if dkey is not None:
            cpu_by_key[dkey] = cpu_t
        return cpu_t, dkey

    try:
        for mod in model.modules():
            mid = id(mod)
            if mid in seen_mods:
                continue
            seen_mods.add(mid)

            if _is_frozen_table_module(mod):
                if callable(getattr(mod, "clear_recompute_cache", None)):
                    mod.clear_recompute_cache()
                for ft_attr in ("_gpu_bytes", "_weight_scale"):
                    ft_t = getattr(mod, ft_attr, None)
                    if isinstance(ft_t, torch.Tensor) and ft_t.is_cuda and ft_t.numel() > 0:
                        orig_dev = ft_t.device
                        nbytes = _tensor_nbytes(ft_t)
                        cpu_ft = ft_t.detach().to("cpu", non_blocking=False)
                        setattr(mod, ft_attr, cpu_ft)
                        del ft_t
                        offloaded_bytes += nbytes
                        offloaded_frozen_tables.append((mod, ft_attr, orig_dev))
                    else:
                        del ft_t
                continue

            for _, param in list(mod.named_parameters(recurse=False)):
                if param is None or param.is_meta or id(param) in seen_params:
                    continue
                seen_params.add(id(param))
                if param.is_cuda and param.numel() > 0:
                    orig_dev = param.device
                    cpu_t, dkey = _move_tensor_dedup(param.data)
                    # Mutate .data in place so nn.Parameter identity (optimizer.state[param]) never breaks.
                    param.data = cpu_t
                    offloaded_params.append((param, orig_dev, dkey))
                if param.grad is not None and param.grad.is_cuda and param.grad.numel() > 0:
                    orig_gdev = param.grad.device
                    nbytes_g = _tensor_nbytes(param.grad)
                    cpu_g = param.grad.detach().to("cpu", non_blocking=False)
                    param.grad = cpu_g
                    offloaded_bytes += nbytes_g
                    offloaded_grads.append((param, orig_gdev))
                if is_packed_expert_param(param):
                    for comp_attr in (
                        "scales",
                        "packed_scales",
                        "weight_scale",
                        "scale",
                        "extra_scales",
                    ):
                        comp = getattr(param, comp_attr, None)
                        if isinstance(comp, torch.Tensor) and comp.is_cuda and comp.numel() > 0:
                            orig_cdev = comp.device
                            nbytes_c = _tensor_nbytes(comp)
                            cpu_c = comp.detach().to("cpu", non_blocking=False)
                            setattr(param, comp_attr, cpu_c)
                            del comp
                            offloaded_bytes += nbytes_c
                            offloaded_attrs.append((param, comp_attr, orig_cdev))
                        else:
                            del comp
                qstate = getattr(param, "quant_state", None)
                if qstate is not None:
                    for qobj in (qstate, getattr(qstate, "state2", None)):
                        if qobj is None:
                            continue
                        for q_attr in ("absmax", "code", "offset"):
                            qt = getattr(qobj, q_attr, None)
                            if isinstance(qt, torch.Tensor) and qt.is_cuda and qt.numel() > 0:
                                orig_qdev = qt.device
                                nbytes_q = _tensor_nbytes(qt)
                                cpu_q = qt.detach().to("cpu", non_blocking=False)
                                setattr(qobj, q_attr, cpu_q)
                                del qt
                                offloaded_bytes += nbytes_q
                                offloaded_attrs.append((qobj, q_attr, orig_qdev))
                            else:
                                del qt

            buf_dict = getattr(mod, "_buffers", None)
            if isinstance(buf_dict, dict):
                for b_name in list(buf_dict.keys()):
                    buf = buf_dict.get(b_name)
                    if buf is not None and not buf.is_meta and buf.is_cuda and buf.numel() > 0:
                        orig_bdev = buf.device
                        cpu_b, dkey = _move_tensor_dedup(buf)
                        buf_dict[b_name] = cpu_b
                        del buf
                        offloaded_buffers.append((mod, b_name, orig_bdev, dkey))
                    else:
                        del buf

        if isinstance(grad_anchor, torch.Tensor) and grad_anchor.is_cuda:
            anchor_orig_dev = grad_anchor.device
            grad_anchor.data = grad_anchor.data.detach().to("cpu", non_blocking=False)
    except BaseException:
        with contextlib.suppress(Exception):
            restore_resident_gpu_state(
                {
                    "params": offloaded_params,
                    "grads": offloaded_grads,
                    "attrs": offloaded_attrs,
                    "buffers": offloaded_buffers,
                    "frozen_tables": offloaded_frozen_tables,
                    "anchor_dev": anchor_orig_dev,
                    "offloaded_bytes": offloaded_bytes,
                },
                grad_anchor=grad_anchor,
            )
        raise

    return {
        "params": offloaded_params,
        "grads": offloaded_grads,
        "attrs": offloaded_attrs,
        "buffers": offloaded_buffers,
        "frozen_tables": offloaded_frozen_tables,
        "anchor_dev": anchor_orig_dev,
        "offloaded_bytes": offloaded_bytes,
    }


def restore_resident_gpu_state(
    pause_state: Mapping[str, Any],
    *,
    grad_anchor: Any = None,
) -> int:
    """Restore resident CUDA tensors previously offloaded by :func:`offload_resident_gpu_state`."""
    import torch

    gpu_by_key: dict[tuple[Any, ...], Any] = {}

    def _restore_tensor_dedup(
        cpu_tensor: Any, target_dev: Any, dkey: tuple[Any, ...] | None
    ) -> Any:
        if dkey is not None and dkey in gpu_by_key:
            return gpu_by_key[dkey]
        gpu_t = cpu_tensor.to(target_dev, non_blocking=False)
        if dkey is not None:
            gpu_by_key[dkey] = gpu_t
        return gpu_t

    restored_params = 0
    for param, orig_dev, dkey in pause_state.get("params", ()):
        param.data = _restore_tensor_dedup(param.data, orig_dev, dkey)
        restored_params += 1

    for param, orig_gdev in pause_state.get("grads", ()):
        if param.grad is not None:
            param.grad = param.grad.to(orig_gdev, non_blocking=False)

    for owner_obj, attr_name, orig_dev in pause_state.get("attrs", ()):
        cur_val = getattr(owner_obj, attr_name, None)
        if isinstance(cur_val, torch.Tensor):
            setattr(owner_obj, attr_name, cur_val.to(orig_dev, non_blocking=False))

    for mod, b_name, orig_bdev, dkey in pause_state.get("buffers", ()):
        cur_buf = mod._buffers.get(b_name)
        if isinstance(cur_buf, torch.Tensor):
            mod._buffers[b_name] = _restore_tensor_dedup(cur_buf, orig_bdev, dkey)

    for ft_entry in pause_state.get("frozen_tables", ()):
        if len(ft_entry) == 3:
            mod, ft_attr, orig_dev = ft_entry
        else:
            mod, orig_dev = ft_entry
            ft_attr = "_gpu_bytes"
        cur_ft = getattr(mod, ft_attr, None)
        if isinstance(cur_ft, torch.Tensor):
            setattr(mod, ft_attr, cur_ft.to(orig_dev, non_blocking=False))

    anchor_dev = pause_state.get("anchor_dev")
    if anchor_dev is not None and isinstance(grad_anchor, torch.Tensor):
        grad_anchor.data = grad_anchor.data.to(anchor_dev, non_blocking=False)

    return restored_params


def _install_generate_guards(model: Any, controller: Any) -> None:
    """Guard ``model.generate()`` (and unwrapped ``base_model.generate()``) against naive
    token-by-token HF decode during streamed GRPO or while paused."""
    gen_targets: list[Any] = [model]
    if hasattr(model, "get_base_model"):
        with contextlib.suppress(Exception):
            base_m = model.get_base_model()
            if base_m is not None and base_m is not model:
                gen_targets.append(base_m)
    for target_m in gen_targets:
        if not callable(getattr(target_m, "generate", None)):
            continue
        had_gen = "generate" in target_m.__dict__
        orig_gen = target_m.__dict__.get("generate")
        bound_gen = target_m.generate
        controller._orig_generate_hooks.append((target_m, had_gen, orig_gen))

        def _make_guarded_generate(
            _bound: Any = bound_gen,
            _ctrl: Any = controller,
        ) -> Any:
            def _guarded_generate(*args: Any, **kwargs: Any) -> Any:
                if _ctrl._paused:
                    raise RuntimeError(
                        "LayerStreamHandle is paused; call handle.resume() before running generate()."
                    )
                if _ctrl._refuse_generate:
                    raise ActuatorRefusal(
                        "Naive token-by-token Hugging Face generate() through 3-tier "
                        "layer_stream (~1.0 s/tok) is refused during streamed GRPO. "
                        "Use Actuator's stop-and-swap SequentialGRPOTrainer with "
                        "LlamaServerRolloutBackend (llama-server --lora --cpu-moe).",
                        code="compat_conflict",
                    )
                return _bound(*args, **kwargs)

            return _guarded_generate

        target_m.generate = _make_guarded_generate()


class _ResidentPauseController:
    """Lightweight pause/resume + generate-guard controller when all layers fit in VRAM.

    Installs zero decoder-layer streaming hooks or slot buffers, yet still offloads all
    resident GPU weights/LoRA/buffers/frozen tables cleanly during stop-and-swap rollouts
    and enforces ``set_refuse_generate()``.
    """

    def __init__(
        self,
        *,
        model: Any,
        target_device: Any,
        refuse_generate: bool = False,
    ) -> None:
        import torch

        self.model = model
        self.device = torch.device(target_device)
        self.is_cuda = self.device.type == "cuda"
        self._paused = False
        self._pause_state: dict[str, Any] | None = None
        self._refuse_generate = bool(refuse_generate)
        self._orig_generate_hooks: list[tuple[Any, bool, Any]] = []
        self.stats: dict[str, int | bool] = {
            "pauses": 0,
            "resumes": 0,
            "resident_only": True,
        }

    def active_resident_count(self) -> int:
        return 0

    def pause(self) -> dict[str, Any]:
        import torch

        if self._paused:
            return {
                "paused": True,
                "already_paused": True,
                "slots_freed": 0,
                "offloaded_params": 0,
                "offloaded_buffers": 0,
                "offloaded_bytes": 0,
                "resident_only": True,
            }

        if self.is_cuda:
            torch.cuda.synchronize(self.device)

        pstate = offload_resident_gpu_state(self.model)

        try:
            with contextlib.suppress(ImportError):
                from actuator.adapters.trl.fastpath import checkpoint as fp_ckpt

                fp_ckpt.clear_staging()
            with contextlib.suppress(ImportError):
                from actuator.adapters.trl.fastpath import gguf_kernels

                gguf_kernels.clear_scratch_cache()

            gc.collect()
            if self.is_cuda:
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()

            result = {
                "paused": True,
                "already_paused": False,
                "slots_freed": 0,
                "offloaded_params": len(pstate["params"]),
                "offloaded_buffers": len(pstate["buffers"]),
                "offloaded_bytes": int(pstate["offloaded_bytes"]),
                "resident_only": True,
            }
            self._pause_state = pstate
            self._paused = True
            self.stats["pauses"] = int(self.stats["pauses"]) + 1
            return result
        except BaseException:
            self._pause_state = None
            self._paused = False
            with contextlib.suppress(Exception):
                restore_resident_gpu_state(pstate)
            raise

    def resume(self) -> dict[str, Any]:
        import torch

        if not self._paused:
            return {
                "resumed": True,
                "already_resumed": True,
                "slots_allocated": 0,
                "restored_params": 0,
                "resident_only": True,
            }

        pstate = self._pause_state or {}
        restored_params = restore_resident_gpu_state(pstate)
        self._pause_state = None
        self._paused = False
        self.stats["resumes"] = int(self.stats["resumes"]) + 1

        if self.is_cuda:
            torch.cuda.synchronize(self.device)

        return {
            "resumed": True,
            "already_resumed": False,
            "slots_allocated": 0,
            "restored_params": restored_params,
            "resident_only": True,
        }

    def restore_and_close(self, *, restore: bool = True) -> None:
        if restore and self._paused and self._pause_state is not None:
            with contextlib.suppress(Exception):
                restore_resident_gpu_state(self._pause_state)
        self._pause_state = None
        self._paused = False

        for target_mod, had_gen, orig_gen in self._orig_generate_hooks:
            if had_gen:
                target_mod.generate = orig_gen
            else:
                target_mod.__dict__.pop("generate", None)
        self._orig_generate_hooks.clear()


class LayerStreamHandle:
    """Handle returned by :func:`install_layer_stream` for inspection and clean teardown."""

    def __init__(
        self,
        *,
        model: Any,
        plan: LayerStreamPlan,
        controller: _LayerStreamController | _ResidentPauseController | None,
    ) -> None:
        self._model = model
        self.plan = plan
        self._controller = controller

    @property
    def active(self) -> bool:
        return self._controller is not None and self.plan.active

    @property
    def paused(self) -> bool:
        return bool(self._controller is not None and self._controller._paused)

    @property
    def stats(self) -> dict[str, int | bool]:
        if self._controller is None:
            return {}
        return dict(self._controller.stats)

    def active_resident_slots(self) -> int:
        if self._controller is None:
            return 0
        return self._controller.active_resident_count()

    def pause(self) -> dict[str, Any]:
        """Non-destructively pause layer streaming and offload resident GPU tensors to CPU."""
        if self._controller is None:
            return {"paused": False, "active": False}
        return self._controller.pause()

    def resume(self) -> dict[str, Any]:
        """Restore resident GPU tensors and reallocate streaming slots cleanly."""
        if self._controller is None:
            return {"resumed": False, "active": False}
        return self._controller.resume()

    def set_refuse_generate(self, enabled: bool) -> bool:
        """Toggle refusal of naive token-by-token HF ``generate()`` through ``layer_stream``."""
        if self._controller is None:
            return False
        prev = bool(self._controller._refuse_generate)
        self._controller._refuse_generate = bool(enabled)
        return prev

    def uninstall(self, *, restore: bool = True) -> None:
        uninstall_layer_stream(self._model, restore=restore)

    def discard(self) -> None:
        """Detach hooks and discard pause state without moving offloaded weights back onto GPU."""
        self.uninstall(restore=False)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.uninstall()


def _noop_gc_func(function: Any, *args: Any, **kwargs: Any) -> Any:
    return function(*args)


def install_layer_stream(
    model: Any,
    *,
    offload_layers: str | int = "auto",
    device: Any = "cuda:0",
    vram_limit_bytes: int | None = None,
    tier_specs: Sequence[TensorTierSpec] | None = None,
    seq_len: int = 2048,
    batch_size: int = 1,
    lora_params: int = 0,
    prefetch_depth: str | int = "auto",
    refuse_generate: bool = False,
    _free_vram_bytes: int | None = None,
    _avail_ram_bytes: int | None = None,
) -> LayerStreamHandle:
    """Install 3-tier single-GPU layer streaming onto ``model``'s decoder layers.

    Safe to call on both packed GGUF models and standard HF BF16/NF4/MXFP4 models.
    Returns a :class:`LayerStreamHandle`; call :func:`uninstall_layer_stream` (or
    ``handle.uninstall()``) to restore original tensors and hooks cleanly.
    """
    import functools

    import torch

    from actuator.adapters.trl.fastpath.compile import _unwrapped_forward

    if getattr(model, _HANDLE_ATTR, None) is not None or is_layer_streamed(model):
        uninstall_layer_stream(model)

    target_dev = torch.device(device if device is not None else "cuda:0")
    if target_dev.type == "cuda" and not torch.cuda.is_available():
        target_dev = torch.device("cpu")

    plan = plan_layer_stream(
        model,
        offload_layers=offload_layers,
        device=target_dev,
        vram_limit_bytes=vram_limit_bytes,
        tier_specs=tier_specs,
        seq_len=seq_len,
        batch_size=batch_size,
        lora_params=lora_params,
        prefetch_depth=prefetch_depth,
        _free_vram_bytes=_free_vram_bytes,
        _avail_ram_bytes=_avail_ram_bytes,
    )
    if not plan.active:
        resident_ctrl = _ResidentPauseController(
            model=model,
            target_device=target_dev,
            refuse_generate=bool(refuse_generate),
        )
        _install_generate_guards(model, resident_ctrl)
        handle = LayerStreamHandle(model=model, plan=plan, controller=resident_ctrl)
        setattr(model, _HANDLE_ATTR, handle)
        return handle

    layers = _discover_decoder_layers(model)
    controller = _LayerStreamController(
        model=model,
        plan=plan,
        layers=layers,
        tier_specs=tier_specs,
        target_device=target_dev,
    )
    controller._refuse_generate = bool(refuse_generate)
    ckpt_cls = _get_streamed_checkpoint_cls()

    for pos, layer_idx in enumerate(controller.streamed_indices):
        layer = layers[layer_idx]
        had_fwd = "forward" in layer.__dict__
        orig_fwd_attr = layer.__dict__.get("forward")
        had_gc = hasattr(layer, "gradient_checkpointing")
        orig_gc = getattr(layer, "gradient_checkpointing", False)
        had_gc_fn = "_gradient_checkpointing_func" in layer.__dict__
        orig_gc_fn = layer.__dict__.get("_gradient_checkpointing_func")

        # Unwrap transformers 5.23+ forward_with_checkpointing so we never double-checkpoint.
        cls_fwd = type(layer).forward
        unwrapped_cls_fwd, _ = _unwrapped_forward(cls_fwd)
        if had_fwd and callable(orig_fwd_attr):
            raw_bound = orig_fwd_attr
        else:
            raw_bound = functools.partial(unwrapped_cls_fwd, layer)

        if had_gc:
            layer._gradient_checkpointing_func = _noop_gc_func
        setattr(layer, _STREAM_MANAGED_ATTR, True)
        controller._orig_layer_hooks.append(
            (layer, had_fwd, orig_fwd_attr, had_gc, orig_gc, had_gc_fn, orig_gc_fn)
        )

        def _make_streamed_forward(
            _pos: int = pos,
            _layer: Any = layer,
            _raw_fn: Any = raw_bound,
            _ctrl: _LayerStreamController = controller,
        ) -> Any:
            def _streamed_forward(*args: Any, **kwargs: Any) -> Any:
                if _ctrl._paused:
                    raise RuntimeError(
                        "LayerStreamHandle is paused; call handle.resume() before running "
                        "forward or backward passes."
                    )
                # Lightweight forward-only streaming for eval() / generate() / torch.no_grad().
                if not torch.is_grad_enabled() or not _layer.training:
                    if _ctrl._refuse_generate and (
                        kwargs.get("use_cache") is True
                        or any(kwargs.get(k) is not None for k in _CACHE_KWARGS)
                    ):
                        raise ActuatorRefusal(
                            "Naive token-by-token Hugging Face generate() through 3-tier "
                            "layer_stream (~1.0 s/tok) is refused during streamed GRPO. "
                            "Use Actuator's stop-and-swap SequentialGRPOTrainer with "
                            "LlamaServerRolloutBackend (llama-server --lora --cpu-moe).",
                            code="compat_conflict",
                            facts={"offload_layers": str(_ctrl.plan.streamed_layers[:1])},
                        )
                    slot = _ctrl.prepare_eval(_pos)
                    try:
                        return _raw_fn(*args, **kwargs)
                    finally:
                        _ctrl.finish_eval(_pos, slot)

                # Training with gradients: clear KV cache args just like transformers checkpointing.
                if kwargs:
                    kwargs = dict(kwargs)
                    if kwargs.get("use_cache"):
                        kwargs["use_cache"] = False
                    if not getattr(_layer, "_can_checkpoint_with_cache", False):
                        for cache_key in _CACHE_KWARGS:
                            if kwargs.get(cache_key) is not None:
                                kwargs[cache_key] = None

                flat_tensors: list[Any] = []
                in_template = _flatten_nested((args, kwargs), flat_tensors)
                any_req = any(t.requires_grad for t in flat_tensors)
                has_anchor = False
                if not any_req and any(p.requires_grad for p in _layer.parameters()):
                    flat_tensors.append(_ctrl.grad_anchor)
                    has_anchor = True

                out_box: list[Any] = []
                out_raw = ckpt_cls.apply(
                    _ctrl,
                    _pos,
                    True,
                    _raw_fn,
                    in_template,
                    out_box,
                    has_anchor,
                    *flat_tensors,
                )
                n_out, out_template = out_box[0]
                out_list = [out_raw] if n_out == 1 else list(out_raw)
                return _unflatten_nested(out_template, out_list)

            return _streamed_forward

        layer.forward = _make_streamed_forward()

    # Keep _noop_gc_func intact even if gradient_checkpointing_enable() is called after installation.
    if hasattr(model, "gradient_checkpointing_enable"):
        had_gce = "gradient_checkpointing_enable" in model.__dict__
        orig_gce = model.__dict__.get("gradient_checkpointing_enable")
        bound_gce = model.gradient_checkpointing_enable
        controller._orig_gc_enable = (had_gce, orig_gce)

        def _wrapped_gc_enable(*args: Any, **kwargs: Any) -> Any:
            res = bound_gce(*args, **kwargs)
            for idx in controller.streamed_indices:
                lyr = layers[idx]
                if hasattr(lyr, "gradient_checkpointing"):
                    lyr._gradient_checkpointing_func = _noop_gc_func
            return res

        model.gradient_checkpointing_enable = _wrapped_gc_enable

    # Guard model.generate() (and unwrapped base_model.generate()) against naive token-by-token
    # HF decode through layer_stream during streamed GRPO.
    _install_generate_guards(model, controller)

    handle = LayerStreamHandle(model=model, plan=plan, controller=controller)
    setattr(model, _HANDLE_ATTR, handle)
    return handle


def is_layer_streamed(model: Any) -> bool:
    """Return True when ``model`` (or its wrapped base model) has an active 3-tier layer stream."""
    return _get_active_layer_stream_handle(model) is not None


def _get_active_layer_stream_handle(model: Any) -> LayerStreamHandle | None:
    handle = getattr(model, _HANDLE_ATTR, None)
    if handle is not None and getattr(handle, "active", False):
        return handle
    if hasattr(model, "get_base_model"):
        try:
            base = model.get_base_model()
            bhandle = getattr(base, _HANDLE_ATTR, None)
            if bhandle is not None and getattr(bhandle, "active", False):
                return bhandle
        except Exception:
            pass
    return None


def has_ssd_streamed_layers(model: Any) -> bool:
    """Return True when ``model`` has active Tier-3 SSD-streamed decoder layers."""
    handle = _get_active_layer_stream_handle(model)
    return bool(handle is not None and handle.plan.ssd_layers)


def uninstall_layer_stream(model: Any, *, restore: bool = True) -> None:
    """Uninstall 3-tier layer streaming from ``model`` (and its unwrapped base model if PEFT).

    When ``restore=False`` (for example during shutdown/exit cleanup or after a failed
    stop-and-swap GPU teardown), hooks and handles are released and pause state is discarded
    WITHOUT moving offloaded weights back onto an unverified/dirty GPU.
    """
    targets: list[Any] = [model]
    if hasattr(model, "get_base_model"):
        try:
            base = model.get_base_model()
            if base is not None and base is not model:
                targets.append(base)
        except Exception:
            pass
    for target in targets:
        handle = getattr(target, _HANDLE_ATTR, None)
        if handle is None:
            continue
        try:
            ctrl = getattr(handle, "_controller", None)
            if ctrl is not None:
                ctrl.restore_and_close(restore=restore)
                handle._controller = None
        finally:
            if hasattr(target, _HANDLE_ATTR):
                delattr(target, _HANDLE_ATTR)
