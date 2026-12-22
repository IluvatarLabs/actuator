"""Independent 3-tier single-GPU layer streaming (Tier 1 VRAM <-> Tier 2 Pinned RAM <-> Tier 3 SSD).

Works identically for packed GGUF models and standard Hugging Face BF16 / NF4 / MXFP4 models
whenever ``offload_layers != "none"``. Planning & ``DirectShardReader`` live in
:mod:`._layer_stream_plan`; streamed checkpointing & resident pause/resume offload live in
:mod:`._layer_stream_pause`.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import functools
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Self

from actuator.adapters.trl.fastpath._layer_stream_pause import (
    _ResidentPauseController,
    _clear_gpu_caches,
    _flatten_nested,
    _get_streamed_checkpoint_cls,
    _install_generate_guards,
    _unflatten_nested,
    offload_resident_gpu_state,
    restore_resident_gpu_state,
)
from actuator.adapters.trl.fastpath._layer_stream_plan import (
    _SLAB_ALIGN,
    DirectShardReader,
    LayerStreamPlan,
    _align_up,
    _assign_ram_and_ssd,
    _discover_decoder_layers,
    _entry_dedup_key,
    _group_tier_specs_by_layer,
    _is_frozen_table_module,
    _is_unmaterialized_ssd,
    _iter_layer_frozen_tensors,
    _match_spec_for_entry,
    _measure_layer_frozen_bytes,
    _normalize_offload_layers,
    _resolve_stream_budgets,
    _tensor_nbytes,
    apply_vram_limit,
)
from actuator.compress._gguf_contracts import TensorTierSpec, TierKind, is_packed_expert_param
from actuator.errors import ActuatorRefusal

logger = logging.getLogger(__name__)

__all__ = [
    "DirectShardReader",
    "LayerStreamHandle",
    "LayerStreamPlan",
    "apply_vram_limit",
    "has_ssd_streamed_layers",
    "install_layer_stream",
    "is_layer_streamed",
    "offload_resident_gpu_state",
    "plan_layer_stream",
    "restore_resident_gpu_state",
    "uninstall_layer_stream",
]

_HANDLE_ATTR = "_actuator_layer_stream_handle"
_STREAM_MANAGED_ATTR = "_actuator_stream_managed"
_CACHE_KWARGS = ("past_key_values", "cache", "layer_past")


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
    on_cuda_total = on_cpu_total = 0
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
            for owner, attr_name, kind, t, rel_key in _iter_layer_frozen_tensors(layer):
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

    max_layer_bytes = max(layer_bytes_list)
    vram_budget, reserve_bytes, usable_ram = _resolve_stream_budgets(
        model,
        layers,
        device,
        dev_str,
        vram_limit_bytes,
        (on_cuda_total, on_cpu_total),
        (seq_len, batch_size, lora_params),
        (_free_vram_bytes, _avail_ram_bytes),
    )
    init_depth = 1 if prefetch_depth == "auto" else max(1, min(2, int(prefetch_depth)))

    vram_set: set[int] = set()
    streamed_list: list[int] = []
    if mode == "none":
        vram_set = set(range(num_layers))
    elif isinstance(mode, int):
        n_offload = min(num_layers, max(0, mode))
        chosen = set(forced_ssd)
        for i in range(num_layers - 1, -1, -1):
            if len(chosen) >= n_offload:
                break
            chosen.add(i)
        streamed_list = sorted(chosen)
        vram_set = {i for i in range(num_layers) if i not in chosen}
    elif (
        not forced_ssd
        and vram_budget > 0
        and sum(layer_bytes_list) <= max(0, vram_budget - reserve_bytes)
    ):
        vram_set = set(range(num_layers))
    else:
        resident_budget = max(0, vram_budget - (init_depth + 1) * max_layer_bytes - reserve_bytes)
        used_vram = 0
        for i in range(num_layers):
            if i not in forced_ssd and used_vram + layer_bytes_list[i] <= resident_budget:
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
    ram_set, ssd_set = _assign_ram_and_ssd(
        streamed_list, layer_bytes_list, usable_ram, eff_depth, disk_eligible, forced_ssd
    )
    tiers: list[TierKind] = [
        "vram" if i in vram_set else ("ssd" if i in ssd_set else "ram") for i in range(num_layers)
    ]
    vram_layers = tuple(sorted(vram_set))
    ram_layers = tuple(sorted(ram_set))
    ssd_layers = tuple(sorted(ssd_set))
    streamed_tuple = tuple(sorted(streamed_list))
    t_set: list[int] = []
    for i in (*streamed_tuple[:eff_depth], *streamed_tuple[-eff_depth:]):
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


class _NoopEvent:
    def record(self, stream: Any = None) -> None:
        return None

    def query(self) -> bool:
        return True


@dataclass
class _TensorEntry:
    owner: Any
    attr_name: str
    kind: str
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
    tier: TierKind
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
        self.grad_anchor = torch.zeros(
            1, dtype=torch.float32, device=self.device, requires_grad=True
        )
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
        self._allocate_slots()

    def _move_param_to_device(self, param: Any) -> None:
        import torch

        if param is None or param.is_meta:
            return
        if param.device != self.device:
            param.data = param.data.to(self.device)
        qstate = getattr(param, "quant_state", None)
        if qstate is not None:
            if hasattr(qstate, "to") and callable(qstate.to):
                moved_q = qstate.to(self.device)
                if moved_q is not None:
                    param.quant_state = moved_q
            else:
                for qobj in (qstate, getattr(qstate, "state2", None)):
                    if qobj is None:
                        continue
                    for q_attr in ("absmax", "code", "offset"):
                        qt = getattr(qobj, q_attr, None)
                        if (
                            isinstance(qt, torch.Tensor)
                            and not qt.is_meta
                            and qt.device != self.device
                        ):
                            setattr(qobj, q_attr, qt.to(self.device))
        if is_packed_expert_param(param):
            for comp_attr in ("scales", "packed_scales", "weight_scale", "scale", "extra_scales"):
                comp = getattr(param, comp_attr, None)
                if (
                    isinstance(comp, torch.Tensor)
                    and not comp.is_meta
                    and comp.device != self.device
                ):
                    setattr(param, comp_attr, comp.to(self.device))

    def _ensure_resident_params_on_device(self) -> None:
        if not self.is_cuda:
            return
        import torch

        streamed_mod_ids = {
            id(mod)
            for layer_idx in self.streamed_indices
            for mod in self.layers[layer_idx].modules()
        }
        for mod in self.model.modules():
            if _is_frozen_table_module(mod):
                continue
            if id(mod) in streamed_mod_ids:
                for _, param in list(mod.named_parameters(recurse=False)):
                    if (
                        param is not None
                        and param.requires_grad
                        and not param.is_meta
                        and param.device != self.device
                    ):
                        param.data = param.data.to(self.device)
                    qstate = getattr(param, "quant_state", None)
                    for qobj in (
                        qstate,
                        getattr(qstate, "state2", None) if qstate is not None else None,
                    ):
                        if qobj is not None:
                            off = getattr(qobj, "offset", None)
                            if (
                                isinstance(off, torch.Tensor)
                                and not off.is_meta
                                and off.device != self.device
                            ):
                                qobj.offset = off.to(self.device)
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
            for _, param in list(mod.named_parameters(recurse=False)):
                self._move_param_to_device(param)
            for b_name, buf in list(mod.named_buffers(recurse=False)):
                if buf is not None and not buf.is_meta and buf.device != self.device:
                    mod._buffers[b_name] = buf.to(self.device)

    def _make_event(self) -> Any:
        if self.is_cuda:
            import torch

            return torch.cuda.Event()
        return _NoopEvent()

    def _build_layer_entries(
        self, layer_idx: int, layer: Any, lspecs: Sequence[TensorTierSpec]
    ) -> tuple[list[_TensorEntry], int]:
        import torch

        entries: list[_TensorEntry] = []
        allocated_by_key: dict[tuple[Any, ...], int] = {}
        offset = 0
        for owner, attr_name, kind, tensor, rel_key in _iter_layer_frozen_tensors(layer):
            spec = _match_spec_for_entry(
                rel_key,
                layer_idx,
                lspecs,
                owner=owner,
                attr_name=attr_name,
                kind=kind,
                tensor=tensor,
            )
            is_unmat = _is_unmaterialized_ssd(tensor, spec)
            nbytes = int(spec.nbytes) if (is_unmat and spec is not None) else _tensor_nbytes(tensor)
            shape = (
                (int(spec.nbytes),)
                if (
                    is_unmat
                    and tensor.numel() == 0
                    and spec is not None
                    and tensor.dtype == torch.uint8
                )
                else tuple(int(d) for d in tensor.shape)
            )
            dkey = _entry_dedup_key(owner, attr_name, kind, tensor, spec)
            if dkey in allocated_by_key:
                entry_offset = allocated_by_key[dkey]
                is_alias = True
            else:
                entry_offset = offset
                is_alias = False
                allocated_by_key[dkey] = entry_offset
                offset = _align_up(offset + nbytes, _SLAB_ALIGN)
            entries.append(
                _TensorEntry(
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
            )
        return entries, max(offset, _SLAB_ALIGN)

    def _pack_streamed_layers(self, tier_specs: Sequence[TensorTierSpec] | None) -> None:
        import torch

        specs_by_layer = _group_tier_specs_by_layer(tier_specs)
        max_ssd_slab = 0
        for layer_idx in self.streamed_indices:
            layer = self.layers[layer_idx]
            tier = self.plan.layer_tiers[layer_idx]
            entries, slab_nbytes = self._build_layer_entries(
                layer_idx, layer, specs_by_layer.get(layer_idx, ())
            )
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
                        ram_overlays.append(
                            (
                                entry.slab_offset,
                                tensor.detach()
                                .to("cpu")
                                .reshape(-1)
                                .contiguous()
                                .view(torch.uint8)
                                .clone(),
                            )
                        )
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
                            tensor.detach().to("cpu").reshape(-1).contiguous().view(torch.uint8)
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
            self._unbind_pack(pack)

        if max_ssd_slab > 0:
            if self.reader is None:
                self.reader = DirectShardReader(
                    ring_slot_bytes=max_ssd_slab, pin_memory=self.is_cuda
                )
            else:
                self.reader._ensure_ring(max_ssd_slab)
        if self.is_cuda:
            torch.cuda.empty_cache()

    def _allocate_slots(self) -> None:
        import torch

        self.slots.clear()
        if not self.packs:
            return
        max_slab = max(p.slab_nbytes for p in self.packs)
        n_slots = max(1, min(len(self.packs), max(self.depth + 1, self._saved_slot_count)))
        for sid in range(n_slots):
            self.slots.append(
                _GpuSlot(
                    slot_id=sid,
                    buf=torch.empty(max_slab, dtype=torch.uint8, device=self.device),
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
        new_p = (
            torch.nn.Parameter(tensor, requires_grad=False)
            if (param is None or type(param) is torch.nn.Parameter)
            else torch.Tensor._make_subclass(type(param), tensor, False)
        )
        if param is not None and getattr(param, "__dict__", None):
            new_p.__dict__.update(param.__dict__)
        owner._parameters[attr_name] = new_p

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
            self._assign_entry_tensor(entry, torch.empty(0, dtype=entry.dtype, device=self.device))

    def _find_slot_for(self, pos: int) -> _GpuSlot | None:
        return next((s for s in self.slots if s.owner_pos == pos), None)

    def _acquire_free_slot(self, avoid_pos: int | None = None) -> _GpuSlot | None:
        for pred in (
            lambda s: s.owner_pos is None and not s.in_use,
            lambda s: not s.in_use and not s.pinned_turnaround and s.owner_pos != avoid_pos,
            lambda s: not s.in_use and s.owner_pos != avoid_pos,
        ):
            slot = next((s for s in self.slots if pred(s)), None)
            if slot is not None:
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
                pack.slab_nbytes, pack.disk_slices or (), pack.ram_overlays or ()
            )
            self.stats["ssd_reads"] = int(self.stats["ssd_reads"]) + 1
            return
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
        if 0 <= target_pos < len(self.packs) and self._find_slot_for(target_pos) is None:
            slot = self._acquire_free_slot(avoid_pos=target_pos)
            if slot is not None:
                self._start_load_into_slot(target_pos, slot)

    def _maybe_promote_depth(self) -> None:
        import torch

        if (
            not self.plan.can_promote_depth
            or self.depth >= 2
            or len(self.packs) < 3
            or int(self.stats["copy_stalls"]) < 2
        ):
            return
        max_slab = max(p.slab_nbytes for p in self.packs)
        if self.is_cuda:
            free_b, _ = torch.cuda.mem_get_info(self.device)
            if free_b < max_slab + 128 * 1024 * 1024:
                return
        self.slots.append(
            _GpuSlot(
                slot_id=len(self.slots),
                buf=torch.empty(max_slab, dtype=torch.uint8, device=self.device),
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
        self._release_slot(pos, slot, keep_turnaround=(pos >= len(self.packs) - self.depth))

    def prepare_backward(self, pos: int) -> _GpuSlot:
        self.stats["backward_calls"] = int(self.stats["backward_calls"]) + 1
        slot = self._ensure_ready(pos)
        for k in range(1, self.depth + 1):
            if pos - k >= 0:
                self.prefetch(pos - k)
        return slot

    def finish_backward(self, pos: int, slot: _GpuSlot) -> None:
        self._release_slot(pos, slot, keep_turnaround=(pos < self.depth))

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

    def pause(self) -> dict[str, Any]:
        """Non-destructively pause layer streaming and offload all resident GPU state to CPU."""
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
        if self.is_cuda:
            if self.copy_stream is not None:
                self.copy_stream.synchronize()
            torch.cuda.synchronize(self.device)
        for slot in self.slots:
            if slot.io_future is not None:
                with contextlib.suppress(RuntimeError, OSError, concurrent.futures.CancelledError):
                    slot.io_future.result()
                slot.io_future = None
        if self.reader is not None:
            self.reader._ring_h2d_events = [None, None]
        for pack in self.packs:
            self._unbind_pack(pack)
        for slot in self.slots:
            slot.owner_pos = None
            slot.in_use = False
            slot.pinned_turnaround = False

        pstate = offload_resident_gpu_state(self.model, grad_anchor=self.grad_anchor)
        slots_freed = len(self.slots)
        self._saved_slot_count = max(self._saved_slot_count, slots_freed)
        try:
            self.slots.clear()
            _clear_gpu_caches(self.device, self.is_cuda)
            self._pause_state = pstate
            self._paused = True
            self.stats["pauses"] = int(self.stats["pauses"]) + 1
            return {
                "paused": True,
                "already_paused": False,
                "slots_freed": slots_freed,
                "offloaded_params": len(pstate["params"]),
                "offloaded_buffers": len(pstate["buffers"]),
                "offloaded_bytes": int(pstate["offloaded_bytes"]),
            }
        except BaseException:
            self._pause_state = None
            self._paused = False
            with contextlib.suppress(RuntimeError, ValueError, TypeError):
                restore_resident_gpu_state(pstate, grad_anchor=self.grad_anchor)
            with contextlib.suppress(RuntimeError, ValueError, TypeError):
                self._allocate_slots()
            raise

    def resume(self) -> dict[str, Any]:
        """Restore resident GPU weights, LoRA parameters, and streaming slot buffers cleanly."""
        import torch

        if not self._paused:
            return {
                "resumed": True,
                "already_resumed": True,
                "slots_allocated": len(self.slots),
                "restored_params": 0,
            }
        restored_params = restore_resident_gpu_state(
            self._pause_state or {}, grad_anchor=self.grad_anchor
        )
        if self.reader is not None:
            self.reader._ring_h2d_events = [None, None]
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
            with contextlib.suppress(RuntimeError, ValueError, TypeError):
                restore_resident_gpu_state(pstate, grad_anchor=self.grad_anchor)
        if restore and self.is_cuda:
            torch.cuda.synchronize(self.device)
        for slot in self.slots:
            if slot.io_future is not None:
                with contextlib.suppress(RuntimeError, OSError, concurrent.futures.CancelledError):
                    slot.io_future.result()
                slot.io_future = None

        for pack in self.packs:
            if pack.tier == "ram" and pack.host_slab is not None:
                restored_cache: dict[tuple[int, Any, tuple[int, ...]], Any] = {}
                for entry in pack.entries:
                    ckey = (entry.slab_offset, entry.dtype, entry.shape)
                    if ckey not in restored_cache:
                        raw = pack.host_slab[entry.slab_offset : entry.slab_offset + entry.nbytes]
                        restored_cache[ckey] = raw.view(entry.dtype).reshape(entry.shape)
                    self._assign_entry_tensor(entry, restored_cache[ckey])
                pack.host_slab = None
            elif pack.tier == "ssd":
                overlays_by_off = dict(pack.ram_overlays or ())
                restored_overlays: dict[tuple[int, Any, tuple[int, ...]], Any] = {}
                for entry in pack.entries:
                    spec = entry.tier_spec
                    if spec is not None and spec.file_path is not None:
                        restored = torch.empty(entry.shape, dtype=entry.dtype, device="meta")
                    elif entry.slab_offset in overlays_by_off:
                        okey = (entry.slab_offset, entry.dtype, entry.shape)
                        if okey not in restored_overlays:
                            restored_overlays[okey] = (
                                overlays_by_off[entry.slab_offset]
                                .clone()
                                .view(entry.dtype)
                                .reshape(entry.shape)
                            )
                        restored = restored_overlays[okey]
                    else:
                        restored = torch.empty(entry.shape, dtype=entry.dtype, device="meta")
                    self._assign_entry_tensor(entry, restored)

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
            else:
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
        return dict(self._controller.stats) if self._controller is not None else {}

    def active_resident_slots(self) -> int:
        return self._controller.active_resident_count() if self._controller is not None else 0

    def pause(self) -> dict[str, Any]:
        return (
            self._controller.pause()
            if self._controller is not None
            else {"paused": False, "active": False}
        )

    def resume(self) -> dict[str, Any]:
        return (
            self._controller.resume()
            if self._controller is not None
            else {"resumed": False, "active": False}
        )

    def set_refuse_generate(self, enabled: bool) -> bool:
        if self._controller is None:
            return False
        prev = bool(self._controller._refuse_generate)
        self._controller._refuse_generate = bool(enabled)
        return prev

    def uninstall(self, *, restore: bool = True) -> None:
        uninstall_layer_stream(self._model, restore=restore)

    def discard(self) -> None:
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
    """Install 3-tier single-GPU layer streaming onto ``model``'s decoder layers."""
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
            model=model, target_device=target_dev, refuse_generate=bool(refuse_generate)
        )
        _install_generate_guards(model, resident_ctrl)
        handle = LayerStreamHandle(model=model, plan=plan, controller=resident_ctrl)
        setattr(model, _HANDLE_ATTR, handle)
        return handle

    layers = _discover_decoder_layers(model)
    controller = _LayerStreamController(
        model=model, plan=plan, layers=layers, tier_specs=tier_specs, target_device=target_dev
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
        unwrapped_cls_fwd, _ = _unwrapped_forward(type(layer).forward)
        raw_bound = (
            orig_fwd_attr
            if (had_fwd and callable(orig_fwd_attr))
            else functools.partial(unwrapped_cls_fwd, layer)
        )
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
                        (
                            "LayerStreamHandle is paused; call handle.resume() before "
                            "running forward or backward passes."
                        )
                    )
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
                has_anchor = False
                if not any(t.requires_grad for t in flat_tensors) and any(
                    p.requires_grad for p in _layer.parameters()
                ):
                    flat_tensors.append(_ctrl.grad_anchor)
                    has_anchor = True
                out_box: list[Any] = []
                out_raw = ckpt_cls.apply(
                    _ctrl, _pos, True, _raw_fn, in_template, out_box, has_anchor, *flat_tensors
                )
                n_out, out_template = out_box[0]
                return _unflatten_nested(out_template, [out_raw] if n_out == 1 else list(out_raw))

            return _streamed_forward

        layer.forward = _make_streamed_forward()

    if hasattr(model, "gradient_checkpointing_enable"):
        controller._orig_gc_enable = (
            "gradient_checkpointing_enable" in model.__dict__,
            model.__dict__.get("gradient_checkpointing_enable"),
        )
        bound_gce = model.gradient_checkpointing_enable

        def _wrapped_gc_enable(*args: Any, **kwargs: Any) -> Any:
            res = bound_gce(*args, **kwargs)
            for idx in controller.streamed_indices:
                if hasattr(layers[idx], "gradient_checkpointing"):
                    layers[idx]._gradient_checkpointing_func = _noop_gc_func
            return res

        model.gradient_checkpointing_enable = _wrapped_gc_enable

    _install_generate_guards(model, controller)
    handle = LayerStreamHandle(model=model, plan=plan, controller=controller)
    setattr(model, _HANDLE_ATTR, handle)
    return handle


def is_layer_streamed(model: Any) -> bool:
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
        except (AttributeError, TypeError, RuntimeError) as exc:
            logger.debug("Ignoring get_base_model() error while inspecting layer stream: %s", exc)
    return None


def has_ssd_streamed_layers(model: Any) -> bool:
    handle = _get_active_layer_stream_handle(model)
    return bool(handle is not None and handle.plan.ssd_layers)


def uninstall_layer_stream(model: Any, *, restore: bool = True) -> None:
    """Uninstall 3-tier layer streaming from ``model`` (and its unwrapped base model if PEFT)."""
    targets: list[Any] = [model]
    if hasattr(model, "get_base_model"):
        try:
            base = model.get_base_model()
            if base is not None and base is not model:
                targets.append(base)
        except (AttributeError, TypeError, RuntimeError) as exc:
            logger.debug("Ignoring get_base_model() error while uninstalling layer stream: %s", exc)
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
