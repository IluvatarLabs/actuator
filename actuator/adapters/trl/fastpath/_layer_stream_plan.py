"""Layer-stream memory planning, VRAM/RAM budgeting, frozen-tensor discovery, and DirectShardReader."""

from __future__ import annotations

import concurrent.futures
import contextlib
import math
import os
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.adapters.trl.fastpath.frozen_tables import _available_host_ram_bytes
from actuator.compress._gguf_contracts import TensorTierSpec, TierKind, is_packed_expert_param

_SLAB_ALIGN = 16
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
        raise ValueError(f"ACTUATOR_VRAM_LIMIT_GB must be finite and > 0, got {raw!r}.")
    return val


def apply_vram_limit(vram_limit_gb: float | None, device: Any = 0) -> int | None:
    """Enforce a hard per-process VRAM cap in GiB (or ``ACTUATOR_VRAM_LIMIT_GB`` env var)."""
    effective_gb = _parse_env_vram_limit_gb() if vram_limit_gb is None else vram_limit_gb
    if effective_gb is None:
        return None
    if isinstance(effective_gb, bool) or not isinstance(effective_gb, (int, float)):
        raise ValueError(f"vram_limit_gb must be a positive number, got {effective_gb!r}.")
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
            (
                "offload_layers cannot be boolean True; specify 'none', 'auto', or a "
                "non-negative integer."
            )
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
            (
                f"Unsupported offload_layers={offload_layers!r}; expected 'none', 'auto', or "
                "an integer."
            )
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
        return list(max(layer_lists, key=len))
    candidates = [
        list(mod)
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.ModuleList)
        and len(mod) > 0
        and not _in_tower(name)
        and name.rsplit(".", 1)[-1].lower() in {"layers", "blocks", "h", "decoder_layers"}
    ]
    return max(candidates, key=len) if candidates else []


def _is_frozen_table_module(mod: Any) -> bool:
    return bool(getattr(mod, "_actuator_frozen_table", False))


def _tensor_nbytes(t: Any) -> int:
    return int(t.numel() * t.element_size())


def _iter_layer_frozen_tensors(layer: Any) -> list[tuple[Any, str, str, Any, str]]:
    """Collect every frozen offloadable tensor inside ``layer``."""
    import torch

    entries: list[tuple[Any, str, str, Any, str]] = []
    seen_slots: set[tuple[int, str, str]] = set()

    def _add(owner: Any, attr: str, kind: str, tensor: Any, key: str) -> None:
        if not isinstance(tensor, torch.Tensor):
            return
        slot_id = (id(owner), attr, kind)
        if slot_id not in seen_slots:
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
            if is_packed_expert_param(param):
                for comp_attr in (
                    "scales",
                    "packed_scales",
                    "weight_scale",
                    "scale",
                    "extra_scales",
                ):
                    comp = getattr(param, comp_attr, None)
                    if isinstance(comp, torch.Tensor):
                        _add(mod, f"{p_name}.{comp_attr}", "param_attr", comp, f"{key}.{comp_attr}")
            qstate = getattr(param, "quant_state", None)
            if qstate is not None:
                for qobj, qpre in (
                    (qstate, "quant_state"),
                    (getattr(qstate, "state2", None), "quant_state.state2"),
                ):
                    if qobj is None:
                        continue
                    for q_attr in ("absmax", "code"):
                        qt = getattr(qobj, q_attr, None)
                        if isinstance(qt, torch.Tensor):
                            _add(qobj, q_attr, "attr", qt, f"{key}.{qpre}.{q_attr}")

        non_persistent = getattr(mod, "_non_persistent_buffers_set", set())
        for b_name, buf in mod.named_buffers(recurse=False):
            if buf is not None and b_name not in non_persistent:
                _add(mod, b_name, "buffer", buf, f"{prefix}{b_name}")

    return entries


def _group_tier_specs_by_layer(
    tier_specs: Sequence[TensorTierSpec] | None,
) -> dict[int, list[TensorTierSpec]]:
    by_layer: dict[int, list[TensorTierSpec]] = {}
    for spec in tier_specs or ():
        if not spec.is_frozen_table and spec.layer_index is not None:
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
    direct_t = getattr(tensor, "tier_spec", None)
    if isinstance(direct_t, TensorTierSpec):
        return direct_t
    if (kind == "param") and (attr_name == "weight"):
        direct_o = getattr(owner, "tier_spec", None)
        if isinstance(direct_o, TensorTierSpec):
            return direct_o
    for spec in specs or ():
        if (
            spec.name == rel_key
            or spec.name.endswith(f".{rel_key}")
            or f".{layer_idx}.{rel_key}" in spec.name
        ):
            return spec
    return None


def _is_unmaterialized_ssd(tensor: Any, spec: TensorTierSpec | None) -> bool:
    if getattr(tensor, "is_meta", False):
        return True
    return bool(spec is not None and spec.tier == "ssd" and tensor.numel() == 0)


def _entry_dedup_key(
    owner: Any, attr_name: str, kind: str, tensor: Any, spec: TensorTierSpec | None
) -> tuple[Any, ...]:
    if spec is not None:
        if spec.file_path is not None:
            return (
                "spec_file",
                str(spec.file_path),
                int(spec.data_offset),
                int(spec.nbytes),
                tensor.dtype,
            )
        return ("spec_obj", id(spec), tensor.dtype)
    if not tensor.is_meta and tensor.numel() > 0:
        with contextlib.suppress(RuntimeError, AttributeError, TypeError):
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
    layer_idx: int, layer: Any, layer_specs: Sequence[TensorTierSpec]
) -> tuple[int, int, int, bool]:
    entries = _iter_layer_frozen_tensors(layer)
    matched_spec_names: set[str] = set()
    seen_dedup: set[tuple[Any, ...]] = set()
    total = on_cuda = on_cpu = 0
    has_disk_spec = False

    for owner, attr_name, kind, tensor, rel_key in entries:
        spec = _match_spec_for_entry(
            rel_key,
            layer_idx,
            layer_specs,
            owner=owner,
            attr_name=attr_name,
            kind=kind,
            tensor=tensor,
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
    """Split ``streamed`` layers into Tier-2 RAM and Tier-3 SSD with turnaround reuse & spread."""
    ssd: set[int] = set(forced_ssd & set(streamed))
    ram_bytes = sum(layer_bytes[i] for i in streamed if i not in ssd)
    if ram_bytes <= usable_ram or not disk_eligible:
        return {i for i in streamed if i not in ssd}, ssd

    need_to_spill = ram_bytes - usable_ram
    spilled = 0
    m = len(streamed)

    turnaround_order: list[int] = []
    for idx in [streamed[m - k] for k in range(1, min(depth, m) + 1)] + [
        streamed[k] for k in range(min(depth, m))
    ]:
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
                ssd.add(interior[pos])
                spilled += layer_bytes[interior[pos]]
                if spilled >= need_to_spill:
                    break
        while spilled < need_to_spill and len(picked_pos) < n_int:
            best_pos = max(
                (p for p in range(n_int) if p not in picked_pos),
                key=lambda pos: min((abs(pos - p) for p in picked_pos), default=n_int),
                default=None,
            )
            if best_pos is None:
                break
            picked_pos.add(best_pos)
            ssd.add(interior[best_pos])
            spilled += layer_bytes[interior[best_pos]]

    return {i for i in streamed if i not in ssd}, ssd


def _resolve_stream_budgets(
    model: Any,
    layers: Sequence[Any],
    device: Any,
    dev_str: str,
    vram_limit_bytes: int | None,
    on_totals: tuple[int, int],
    shape_params: tuple[int, int, int],
    overrides: tuple[int | None, int | None],
) -> tuple[int, int, int]:
    """Compute ``(vram_budget, reserve_bytes, usable_ram)`` for :func:`plan_layer_stream`."""
    import torch

    on_cuda_total, on_cpu_total = on_totals
    seq_len, batch_size, lora_params = shape_params
    free_vram_ov, avail_ram_ov = overrides

    idx_dev = _device_index(device)
    cap_bytes = vram_limit_bytes if vram_limit_bytes is not None else _VRAM_LIMIT_BYTES.get(idx_dev)
    if cap_bytes is None:
        env_gb = _parse_env_vram_limit_gb()
        if env_gb is not None:
            cap_bytes = round(env_gb * (1024**3))

    if free_vram_ov is not None:
        free_vram = max(0, int(free_vram_ov))
    else:
        dev = torch.device(dev_str)
        if dev.type == "cuda" and torch.cuda.is_available() and idx_dev < torch.cuda.device_count():
            free_b, total_b = torch.cuda.mem_get_info(idx_dev)
            if cap_bytes is not None:
                allocated = int(torch.cuda.memory_allocated(idx_dev))
                cuda_ctx = int(0.85 * 1024**3) if cap_bytes >= 12 * 1024**3 else 0
                eff_cap = min(cap_bytes - cuda_ctx, int(total_b))
                free_vram = max(0, min(int(free_b), eff_cap - allocated))
            else:
                free_vram = int(free_b)
        else:
            free_vram = int(cap_bytes) if cap_bytes is not None else 0

    vram_budget = free_vram + on_cuda_total
    if cap_bytes is not None:
        cuda_ctx_cap = int(0.85 * 1024**3) if cap_bytes >= 12 * 1024**3 else 0
        vram_budget = min(vram_budget, max(0, int(cap_bytes) - cuda_ctx_cap))

    trainable_params = (
        int(lora_params)
        if int(lora_params) > 0
        else sum(p.numel() for p in model.parameters() if p.requires_grad)
    )
    act_bytes = (
        max(1, int(batch_size)) * max(1, int(seq_len)) * _infer_hidden_size(model, layers) * 32
    )
    if vram_budget >= 4 * 1024**3:
        scratch_margin = min(int(4.75 * 1024**3), max(int(2.25 * 1024**3), int(vram_budget * 0.28)))
    elif vram_budget > 0:
        scratch_margin = min(256 * 1024 * 1024, max(16 * 1024 * 1024, vram_budget // 16))
    else:
        scratch_margin = 0
    reserve_bytes = trainable_params * 10 + act_bytes + scratch_margin

    avail_ram = (
        int(avail_ram_ov)
        if avail_ram_ov is not None
        else (_available_host_ram_bytes() + on_cpu_total)
    )
    if avail_ram > 24 * 1024**3:
        usable_ram = min(int(avail_ram * 0.50), max(0, avail_ram - 16 * 1024**3))
    else:
        usable_ram = int(avail_ram * 0.55)
    return vram_budget, reserve_bytes, usable_ram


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


class DirectShardReader:
    """Zero-copy Tier-3 shard reader with ``O_DIRECT`` + 4096-byte aligned ``os.preadv``."""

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
            max_workers=1, thread_name_prefix="actuator-ssd-io"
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
            self._ring_raw[idx], self._ring_aligned[idx] = self._ensure_aligned_buf(
                need, use_pin=use_pin
            )
        self._ring_cap = need

    def _ensure_scratch(self, nbytes: int) -> Any:
        need = _align_up(max(self.alignment, int(nbytes)), self.alignment)
        if self._scratch_cap < need or self._scratch_aligned is None:
            self._scratch_raw, self._scratch_aligned = self._ensure_aligned_buf(need, use_pin=False)
            self._scratch_cap = need
        return self._scratch_aligned

    def _open_fd(self, file_path: str, *, try_direct: bool = True) -> tuple[int, bool]:
        with self._lock:
            if file_path in self._fds:
                return self._fds[file_path], self._direct_used.get(file_path, False)
            o_direct = (
                getattr(os, "O_DIRECT", 0)
                if (try_direct and sys.platform.startswith("linux"))
                else 0
            )
            used_direct = False
            if o_direct:
                try:
                    fd = os.open(file_path, os.O_RDONLY | o_direct)
                    used_direct = True
                except OSError:
                    fd = os.open(file_path, os.O_RDONLY)
            else:
                fd = os.open(file_path, os.O_RDONLY)
            self._fds[file_path] = fd
            self._direct_used[file_path] = used_direct
            return fd, used_direct

    def _reopen_buffered(self, file_path: str) -> int:
        with self._lock:
            old = self._fds.pop(file_path, None)
            if old is not None:
                with contextlib.suppress(OSError):
                    os.close(old)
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
        if nbytes <= 0:
            return
        path_str = str(file_path)
        align = max(512, int(alignment or self.alignment))
        aligned_start = (int(data_offset) // align) * align
        head_pad = int(data_offset) - aligned_start
        aligned_len = _align_up(head_pad + int(nbytes), align)
        fd, used_direct = self._open_fd(path_str)

        can_direct_into_dst = (
            head_pad == 0
            and aligned_len == nbytes
            and dst_uint8.is_contiguous()
            and (dst_uint8.data_ptr() % align) == 0
        )
        target_buf = (
            dst_uint8[:aligned_len]
            if can_direct_into_dst
            else self._ensure_scratch(aligned_len)[:aligned_len]
        )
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
        import torch

        if nbytes <= 0:
            return b""
        dst = torch.empty(int(nbytes), dtype=torch.uint8)
        self.read_into_tensor(file_path, data_offset, int(nbytes), dst, alignment=alignment)
        return bytes(dst.numpy().tobytes())

    def mark_ring_h2d_done(self, ring_idx: int, event: Any) -> None:
        self._ring_h2d_events[ring_idx] = event

    def submit_layer_read(
        self,
        slab_nbytes: int,
        disk_slices: Sequence[tuple[int, str, int, int, int]],
        ram_overlays: Sequence[tuple[int, Any]],
    ) -> concurrent.futures.Future[tuple[int, Any]]:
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
                    fpath, data_off, nbytes, ring_buf[slab_off : slab_off + nbytes], alignment=align
                )
            for slab_off, overlay in ram_overlays:
                ring_buf[slab_off : slab_off + overlay.numel()].copy_(overlay)
            return ring_idx, ring_buf

        return self._executor.submit(_work)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(RuntimeError, OSError):
            self._executor.shutdown(wait=True, cancel_futures=True)
        with self._lock:
            for fd in self._fds.values():
                with contextlib.suppress(OSError):
                    os.close(fd)
            self._fds.clear()
            self._direct_used.clear()
        self._ring_raw = [None, None]
        self._ring_aligned = [None, None]
        self._ring_h2d_events = [None, None]
        self._scratch_raw = None
        self._scratch_aligned = None

    def __del__(self) -> None:
        self.close()
