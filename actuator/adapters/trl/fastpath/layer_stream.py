"""Training with decoder layers that live in host memory or on disk and visit the GPU in turn."""

from __future__ import annotations

import contextlib
import functools
import gc
from collections.abc import Iterator, Sequence
from concurrent.futures import wait
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch

from actuator.adapters.trl.fastpath import _tiers, checkpoint
from actuator.adapters.trl.fastpath._layer_plan import (
    LayerLayout,
    LayerPart,
    LayerStreamPlan,
    TensorRef,
    in_file,
    is_frozen_table,
    lay_out_layers,
    plan_layer_stream,
    tensor_refs,
)
from actuator.adapters.trl.fastpath._patch import Patches, model_and_base, unwrapped_forward
from actuator.adapters.trl.fastpath._ssd_reader import ShardReader
from actuator.adapters.trl.fastpath._tiers import apply_vram_limit as apply_vram_limit
from actuator.compress._gguf_contracts import TensorTierSpec
from actuator.errors import ActuatorRefusal

_HANDLE = "_actuator_layer_stream_handle"
_CACHES = ("past_key_values", "cache", "layer_past")


def _refuse_generate() -> None:
    raise ActuatorRefusal(
        "Naive token-by-token Hugging Face generate() through 3-tier layer_stream (~1.0 s/tok) is "
        "refused during streamed GRPO. Use Actuator's stop-and-swap SequentialGRPOTrainer with "
        "LlamaServerRolloutBackend (llama-server --lora --cpu-moe).",
        code="compat_conflict",
    )


# --- Everything a paused trainer moves off the GPU ---


@dataclass
class _Moved:
    refs: list[tuple[TensorRef, torch.device, Any]] = field(default_factory=list)
    grads: list[tuple[Any, torch.device]] = field(default_factory=list)
    tables: list[tuple[Any, str, torch.device]] = field(default_factory=list)
    nbytes: int = 0


def offload_resident_gpu_state(model: Any) -> _Moved:
    """Move ``model``'s weights, gradients and frozen tables to host memory, until restored."""
    moved = _Moved()
    copies: dict[Any, torch.Tensor] = {}

    def to_host(tensor: torch.Tensor) -> torch.Tensor:
        moved.nbytes += tensor.nbytes
        return tensor.data.to("cpu")

    try:
        for table in filter(is_frozen_table, model.modules()):
            table.clear_memo()
            for name in table.placed:
                held = getattr(table, name)
                if held is not None and held.is_cuda:
                    moved.tables.append((table, name, held.device))
                    setattr(table, name, to_host(held))
        for ref in list(tensor_refs(model)):
            tensor = ref.get()
            if not tensor.is_cuda or not tensor.numel():
                continue
            key = _tiers.storage_key(tensor)
            device = tensor.device
            grad = tensor.grad if isinstance(tensor, torch.nn.Parameter) else None
            if key not in copies:
                copies[key] = to_host(tensor)
            ref.set(copies[key])
            moved.refs.append((ref, device, key))
            if grad is not None:
                tensor.grad = to_host(grad)
                moved.grads.append((tensor, device))
    except BaseException:
        restore_resident_gpu_state(moved)
        raise
    return moved


def restore_resident_gpu_state(moved: _Moved) -> int:
    """Undo :func:`offload_resident_gpu_state`; returns how many tensors went back."""
    back: dict[Any, torch.Tensor] = {}
    for table, name, device in moved.tables:
        setattr(table, name, getattr(table, name).to(device))
    for ref, device, key in moved.refs:
        if key not in back:
            back[key] = ref.get().data.to(device)
        ref.set(back[key])
    for param, device in moved.grads:
        if param.grad is not None:
            param.grad = param.grad.to(device)
    return len(moved.refs)


# --- The layers in flight ---


@dataclass
class _Slot:
    """One layer-sized buffer on the GPU."""

    buffer: torch.Tensor
    arrived: Any
    computed: Any
    holds: int | None = None  # position of the streamed layer in it
    in_use: bool = False
    turning: bool = False  # kept over the turn between forward and backward
    reading: Any = None


def _as_bytes(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.data.cpu().contiguous().view(-1).view(torch.uint8)


class _Pack:
    """One streamed layer's bytes off the GPU: pinned in host memory, or described by file ranges."""

    def __init__(self, layout: LayerLayout, tier: str, reader: ShardReader, device: Any) -> None:
        self.layout = layout
        self.tier = tier
        self.nbytes = layout.nbytes
        self.files: list[tuple[int, str, int, int]] = []
        self.held: list[tuple[int, torch.Tensor]] = []
        self._empty = functools.partial(torch.empty, 0, device=device)
        self.host = None
        if tier == "ram":
            self.host = torch.empty(self.nbytes, dtype=torch.uint8, pin_memory=True)
        for part in layout.parts:
            if part.shares:
                continue
            tensor = part.ref.get()
            path = part.spec.file_path if part.spec is not None else None
            if in_file(tensor, part.spec) and path is None:
                raise RuntimeError(
                    f"Streamed layer {layout.index} tensor {part.ref.key!r} has no file_path."
                )
            if tier == "ram" and in_file(tensor, part.spec):
                reader.read(path, part.spec.data_offset, self._of(part, self.host))
            elif tier == "ram":
                self._of(part, self.host).copy_(_as_bytes(tensor))
            elif path is not None:
                self.files.append((part.place, path, part.spec.data_offset, part.nbytes))
            else:
                self.held.append((part.place, _as_bytes(tensor).clone()))
        self.leave()

    @staticmethod
    def _of(part: LayerPart, buffer: torch.Tensor) -> torch.Tensor:
        return buffer[part.place : part.place + part.nbytes]

    def enter(self, buffer: torch.Tensor) -> None:
        """Point the layer's parameters at ``buffer``."""
        for part in self.layout.parts:
            part.ref.set(self._of(part, buffer).view(part.dtype).view(part.shape))

    def leave(self) -> None:
        for part in self.layout.parts:
            part.ref.set(self._empty(dtype=part.dtype))

    def give_back(self) -> None:
        """Leave the layer with host tensors, or on the meta device where only a file has them."""
        held = dict(self.held)
        for part in self.layout.parts:
            if self.host is not None:
                raw = self._of(part, self.host)
            else:
                raw = held.get(part.place)
            if raw is None:
                part.ref.set(torch.empty(part.shape, dtype=part.dtype, device="meta"))
            else:
                part.ref.set(raw.view(part.dtype).view(part.shape))


class LayerStream:
    """The streamed layers of one model and the GPU buffers they take turns in."""

    def __init__(
        self,
        model: Any,
        plan: LayerStreamPlan,
        layouts: Sequence[LayerLayout],
        device: torch.device,
        refuse_generate: bool,
    ) -> None:
        self.plan = plan
        self.device = device
        self.anchor = torch.zeros(1, device=device, requires_grad=True) if plan.active else None
        self.paused = False
        self._model = model
        self._refuse_generate = refuse_generate
        self._patches = Patches()
        self._ahead = 1
        self._waits = 0
        self._moved = _Moved()
        self._slots: list[_Slot] = []
        self._packs: list[_Pack] = []
        streamed = [layouts[i] for i in plan.streamed_layers]
        self._place_resident({id(m) for layout in streamed for m in layout.layer.modules()})
        if not plan.active:
            return
        self._copies = torch.cuda.Stream(device=device)
        self._reader = ShardReader()
        for layout in streamed:
            tier = plan.layer_tiers[layout.index]
            self._packs.append(_Pack(layout, tier, self._reader, device))
        torch.cuda.empty_cache()
        self._allocate(2)

    @property
    def active(self) -> bool:
        return self.plan.active

    def _place_resident(self, streamed: set[int]) -> None:
        for ref in tensor_refs(self._model):
            tensor = ref.get()
            off_card = not tensor.is_meta and tensor.device != self.device
            if off_card and (ref.stays or id(ref.module) not in streamed):
                ref.set(tensor.data.to(self.device))

    def _allocate(self, count: int) -> None:
        size = max((pack.nbytes for pack in self._packs), default=0)
        with torch.cuda.stream(self._copies):
            for _ in range(min(count, len(self._packs))):
                buffer = torch.empty(size, dtype=torch.uint8, device=self.device)
                self._slots.append(_Slot(buffer, torch.cuda.Event(), torch.cuda.Event()))

    def _free_slot(self) -> _Slot | None:
        """An unused slot: an empty one, else one no layer waits in, else one kept over a turn."""
        free = [slot for slot in self._slots if not slot.in_use]
        return min(free, key=lambda s: (s.holds is not None) + s.turning, default=None)

    def _copy_in(self, slot: _Slot, host: torch.Tensor) -> None:
        self._copies.wait_event(slot.computed)
        with torch.cuda.stream(self._copies):
            slot.buffer[: host.numel()].copy_(host, non_blocking=True)
            slot.arrived.record(self._copies)

    def _fetch(self, position: int, slot: _Slot) -> None:
        if slot.holds is not None:
            self._packs[slot.holds].leave()
        pack = self._packs[position]
        slot.holds = position
        slot.turning = False
        if pack.host is not None:
            slot.reading = None
            self._copy_in(slot, pack.host)
        else:
            slot.reading = self._reader.submit(pack.nbytes, pack.files, pack.held)

    def _acquire(self, position: int) -> _Slot:
        slot = next((s for s in self._slots if s.holds == position), None)
        if slot is None:
            slot = self._free_slot()
            if slot is None:
                raise RuntimeError(f"No free GPU buffer for streamed layer {position}.")
            self._fetch(position, slot)
        slot.turning = False
        if slot.reading is not None:
            index, host = slot.reading.result()
            slot.reading = None
            self._copy_in(slot, host)
            self._reader.sent(index, slot.arrived)
        if not slot.arrived.query():
            self._waits += 1
            self._reach_further()
        main = torch.cuda.current_stream(self.device)
        slot.buffer.record_stream(main)
        main.wait_event(slot.arrived)
        slot.in_use = True
        self._packs[position].enter(slot.buffer)
        return slot

    def _reach_further(self) -> None:
        """Fetch two layers ahead once copies were waited for, if a third buffer fits."""
        if self._ahead > 1 or self._waits < 2 or not self.plan.can_promote_depth:
            return
        size = self._slots[0].buffer.numel()
        if torch.cuda.mem_get_info(self.device)[0] >= size + 128 * _tiers.MIB:
            self._allocate(1)
            self._ahead = 2

    @contextmanager
    def on_card(self, position: int, use: str) -> Iterator[None]:
        """Hold one layer's weights on the GPU, the next ones already on their way there."""
        slot = self._acquire(position)
        step = -1 if use == "backward" else 1
        for ahead in range(1, self._ahead + 1):
            wanted = position + step * ahead
            if 0 <= wanted < len(self._packs) and all(s.holds != wanted for s in self._slots):
                free = self._free_slot()
                if free is not None:
                    self._fetch(wanted, free)
        try:
            yield
        finally:
            slot.computed.record(torch.cuda.current_stream(self.device))
            slot.in_use = False
            last = position >= len(self._packs) - self._ahead
            slot.turning = (use == "forward" and last) or (
                use == "backward" and position < self._ahead
            )
            if not slot.turning:
                self._packs[position].leave()
                slot.holds = None

    def install(self) -> None:
        checkpoint.take_over(self._model)
        for position, pack in enumerate(self._packs):
            layer = pack.layout.layer
            run = vars(layer).get("forward")
            if run is None:
                run = functools.partial(unwrapped_forward(type(layer).forward), layer)
            self._patches.set(layer, checkpoint.STREAM_MANAGED, True)
            self._patches.set(layer, "forward", self._streamed(position, layer, run))
        for module in model_and_base(self._model):
            if callable(getattr(module, "generate", None)):
                self._patches.set(module, "generate", self._guarded(module.generate))

    def _guarded(self, generate: Any) -> Any:
        def guarded(*args: Any, **kwargs: Any) -> Any:
            if self.paused:
                raise RuntimeError(
                    "LayerStreamHandle is paused; call handle.resume() before running generate()."
                )
            if self._refuse_generate:
                _refuse_generate()
            return generate(*args, **kwargs)

        return guarded

    def _streamed(self, position: int, layer: Any, run: Any) -> Any:
        placed = functools.partial(self.on_card, position)
        offload = position < len(self._packs) - 1

        def forward(*args: Any, **kwargs: Any) -> Any:
            if self.paused:
                raise RuntimeError(
                    "LayerStreamHandle is paused; call handle.resume() before running forward or "
                    "backward passes."
                )
            if not torch.is_grad_enabled() or not layer.training:
                cached = kwargs.get("use_cache") or any(kwargs.get(c) is not None for c in _CACHES)
                if self._refuse_generate and cached:
                    _refuse_generate()
                with self.on_card(position, "eval"):
                    return run(*args, **kwargs)
            if "use_cache" in kwargs:
                kwargs["use_cache"] = False
            if not getattr(layer, "_can_checkpoint_with_cache", False):
                kwargs.update((c, None) for c in _CACHES if c in kwargs)
            return checkpoint.replayed(
                run, layer, args, kwargs, offload=offload, placed=placed, anchor=self.anchor
            )

        return forward

    def set_refuse_generate(self, enabled: bool) -> bool:
        before = self._refuse_generate
        self._refuse_generate = bool(enabled)
        return before

    def _finish_reads(self) -> None:
        for slot in self._slots:
            if slot.reading is not None:
                wait([slot.reading])
                slot.reading = None

    def pause(self) -> dict[str, Any]:
        """Take the whole model off the GPU, for a server that needs the memory meanwhile."""
        if self.paused:
            return {"paused": True, "already_paused": True, "offloaded_bytes": 0}
        torch.cuda.synchronize(self.device)
        self._finish_reads()
        for pack in self._packs:
            pack.leave()
        freed = len(self._slots)
        self._slots.clear()
        if self.active:
            self._reader.forget_events()
        try:
            self._moved = offload_resident_gpu_state(self._model)
        except BaseException:
            self._allocate(freed)
            raise
        self.paused = True
        checkpoint.clear_staging()
        with contextlib.suppress(ImportError):
            from actuator.adapters.trl.fastpath import gguf_kernels

            gguf_kernels.clear_scratch_cache()
        gc.collect()
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        return {
            "paused": True,
            "already_paused": False,
            "slots_freed": freed,
            "offloaded_tensors": len(self._moved.refs),
            "offloaded_bytes": self._moved.nbytes,
        }

    def resume(self) -> dict[str, Any]:
        if not self.paused:
            return {"resumed": True, "already_resumed": True, "restored_tensors": 0}
        restored = restore_resident_gpu_state(self._moved)
        self._moved = _Moved()
        self._allocate(self._ahead + 1)
        self.paused = False
        return {
            "resumed": True,
            "already_resumed": False,
            "slots_allocated": len(self._slots),
            "restored_tensors": restored,
        }

    def close(self, *, restore: bool = True) -> None:
        """Undo every patch; with ``restore`` the weights go back where the run found them."""
        if restore:
            restore_resident_gpu_state(self._moved)
            torch.cuda.synchronize(self.device)
        self._moved = _Moved()
        self.paused = False
        self._finish_reads()
        for pack in self._packs:
            pack.give_back()
        self._patches.undo()
        self._packs.clear()
        self._slots.clear()
        if self.active:
            self._reader.close()
        if restore:
            torch.cuda.empty_cache()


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
    refuse_generate: bool = False,
) -> LayerStream:
    """Stream the decoder layers that do not fit, and return the handle that pauses them."""
    uninstall_layer_stream(model)
    card = torch.device(device)
    layouts = lay_out_layers(model, tier_specs)
    plan = plan_layer_stream(
        model,
        layouts,
        offload_layers=offload_layers,
        device=card,
        vram_limit_bytes=vram_limit_bytes,
        tokens=seq_len * batch_size,
        lora_params=lora_params,
    )
    stream = LayerStream(model, plan, layouts, card, refuse_generate)
    stream.install()
    setattr(model, _HANDLE, stream)
    return stream


def _active_stream(model: Any) -> LayerStream | None:
    held = (vars(m).get(_HANDLE) for m in model_and_base(model))
    return next((s for s in held if s is not None and s.active), None)


def is_layer_streamed(model: Any) -> bool:
    return _active_stream(model) is not None


def has_ssd_streamed_layers(model: Any) -> bool:
    stream = _active_stream(model)
    return stream is not None and bool(stream.plan.ssd_layers)


def uninstall_layer_stream(model: Any, *, restore: bool = True) -> None:
    for module in model_and_base(model):
        stream = vars(module).pop(_HANDLE, None)
        if stream is not None:
            stream.close(restore=restore)
