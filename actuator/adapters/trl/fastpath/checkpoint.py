"""Offloaded activation checkpointing and forward-scoped CPU activation offloading.

Replaces ``transformers.modeling_utils.checkpoint`` for registered decoder layers with
:class:`OffloadedCheckpoint` (pinned host offload on a side CUDA stream + alternating GPU
staging slots + adaptive skip planning in :mod:`._checkpoint_skip`), and provides
:func:`install_cpu_offload_activations` via ``torch.autograd.graph.saved_tensors_hooks``.
"""

from __future__ import annotations

import functools
import threading
import weakref
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import torch

from actuator.adapters.trl.fastpath._checkpoint_skip import (
    _SkipPlanner,
    _token_shape,
    compute_skip_budget_and_k,
    estimate_layer_bytes_per_token,
    resolve_skip_setting,
    uses_kv_sharing,
)

__all__ = [
    "DEFAULT_CPU_OFFLOAD_MIN_BYTES",
    "HostOffload",
    "OffloadedCheckpoint",
    "checkpoint",
    "clear_staging",
    "compute_skip_budget_and_k",
    "counts",
    "cpu_offload_activations_hooks",
    "estimate_layer_bytes_per_token",
    "forwarding",
    "forwarding_scope",
    "in_warmup",
    "install",
    "install_cpu_offload_activations",
    "live_summary_for",
    "register",
    "replay_scope",
    "replaying",
    "resolve_skip_setting",
    "summary_for",
    "uninstall_cpu_offload_activations",
    "uses_kv_sharing",
]

_LAYERS: weakref.WeakSet[Any] = weakref.WeakSet()
_LAST: weakref.WeakSet[Any] = weakref.WeakSet()
_PLANNERS: weakref.WeakKeyDictionary[Any, _SkipPlanner] = weakref.WeakKeyDictionary()
_LAYER_INDEX: weakref.WeakKeyDictionary[Any, int] = weakref.WeakKeyDictionary()
_LAST_PLANNER: weakref.ref[_SkipPlanner] | None = None
_STATE = threading.local()
_FORWARDING = False
_REPLACED: list[Any] = []
_POOL: list[torch.Tensor] = []
_STREAMS: dict[int, Any] = {}
_STAGING: dict[int, _DeviceStaging] = {}
_COUNTS = {"offloaded": 0, "replayed": 0, "skipped_replays": 0, "torch_checkpoint": 0}
_TORCH_ONLY = frozenset({"context_fn", "determinism_check", "debug"})


def _find_planner(model_or_layers: Any = None) -> _SkipPlanner | None:
    if model_or_layers is None:
        return _LAST_PLANNER() if _LAST_PLANNER is not None else None
    if isinstance(model_or_layers, (list, tuple)):
        for layer in model_or_layers:
            planner = _PLANNERS.get(layer)
            if planner is not None:
                return planner
    elif hasattr(model_or_layers, "modules"):
        for mod in model_or_layers.modules():
            planner = _PLANNERS.get(mod)
            if planner is not None:
                return planner
    return None


def live_summary_for(model_or_layers: Any = None) -> dict[str, Any] | None:
    """Return the live in-place telemetry dict for ``model_or_layers``, or ``None`` if unregistered."""
    planner = _find_planner(model_or_layers)
    return planner.live_summary() if planner is not None else None


def in_warmup(layer: Any) -> bool:
    """Whether ``layer`` belongs to an auto checkpoint-skip stack currently in warmup."""
    planner = _PLANNERS.get(layer)
    return planner is not None and planner.in_warmup()


def summary_for(model_or_layers: Any = None) -> dict[str, Any]:
    """Return the adaptive checkpoint-skip telemetry summary for ``model_or_layers``."""
    planner = _find_planner(model_or_layers)
    if planner is None:
        return {
            "kept_layers": 0,
            "total_layers": 0,
            "skipped_replays": int(_COUNTS["skipped_replays"]),
            "budget_mib": 0.0,
            "why_off": None,
            "mode": "off",
            "dynamic_fallbacks": 0,
        }
    return planner.summary()


def counts() -> dict[str, Any]:
    """Calls since process start plus current adaptive checkpoint-skip telemetry."""
    info = summary_for()
    return {
        **_COUNTS,
        "kept_layers": info["kept_layers"],
        "total_layers": info["total_layers"],
        "budget_mib": info["budget_mib"],
        "why_off": info["why_off"],
    }


def register(
    layers: list[Any],
    *,
    model: Any = None,
    skip_layers: Any = "auto",
    world_size: int = 1,
    vllm_colocate: bool = False,
    max_seq_len: int | None = None,
    mem_info_fn: Callable[[Any], tuple[int, int]] | None = None,
    allow_non_cuda: bool = False,
) -> _SkipPlanner | None:
    """Register decoder ``layers`` for offloaded checkpointing and adaptive skip planning."""
    global _LAST_PLANNER
    if not layers or uses_kv_sharing(layers):
        return None
    _LAYERS.update(layers)
    _LAST.add(layers[-1])
    planner = _SkipPlanner(
        list(layers),
        model=model,
        skip_layers=skip_layers,
        world_size=world_size,
        vllm_colocate=vllm_colocate,
        max_seq_len=max_seq_len,
        mem_info_fn=mem_info_fn,
        allow_non_cuda=allow_non_cuda,
    )
    for idx, layer in enumerate(layers):
        _PLANNERS[layer] = planner
        _LAYER_INDEX[layer] = idx
    _LAST_PLANNER = weakref.ref(planner)
    return planner


def unregister(layers: list[Any] | tuple[Any, ...]) -> None:
    """Remove any prior offloaded-checkpoint registration for ``layers``."""
    for layer in layers:
        _LAYERS.discard(layer)
        _LAST.discard(layer)
        _PLANNERS.pop(layer, None)
        _LAYER_INDEX.pop(layer, None)


def install(layers: list[Any] | None = None, model: Any = None) -> None:
    """Install :func:`checkpoint` on ``transformers.modeling_utils`` and rebind existing hooks."""
    from transformers import modeling_utils

    if modeling_utils.checkpoint is not checkpoint:
        _REPLACED[:] = [modeling_utils.checkpoint]
        modeling_utils.checkpoint = checkpoint
    if _REPLACED:
        orig = _REPLACED[0]
        seen: set[int] = set()
        targets: list[Any] = []
        for src in (
            layers or (),
            model.modules() if model is not None and hasattr(model, "modules") else (),
        ):
            for mod in src:
                if id(mod) not in seen:
                    seen.add(id(mod))
                    targets.append(mod)
        for mod in targets:
            fn = getattr(mod, "_gradient_checkpointing_func", None)
            if fn is orig:
                mod._gradient_checkpointing_func = checkpoint
            elif isinstance(fn, functools.partial) and fn.func is orig:
                mod._gradient_checkpointing_func = functools.partial(
                    checkpoint, *fn.args, **(fn.keywords or {})
                )


def replaying() -> Any:
    """The layer currently being replayed in backward, or ``None``."""
    return getattr(_STATE, "layer", None)


def forwarding() -> bool:
    """Whether a checkpoint no-grad forward pass is active."""
    return _FORWARDING


@contextmanager
def forwarding_scope() -> Iterator[None]:
    """Mark the current dynamic scope as a checkpoint no-grad forward pass."""
    global _FORWARDING
    previous = _FORWARDING
    _FORWARDING = True
    try:
        yield
    finally:
        _FORWARDING = previous


@contextmanager
def replay_scope(layer: Any) -> Iterator[None]:
    """Mark the current thread as replaying ``layer`` during checkpoint backward."""
    previous = replaying()
    _STATE.layer = layer
    try:
        yield
    finally:
        _STATE.layer = previous


def checkpoint(function: Any, *args: Any, **kwargs: Any) -> Any:
    """Dispatch registered decoder layers through :class:`OffloadedCheckpoint` or adaptive skip."""
    layer = getattr(getattr(function, "func", None), "__self__", None)
    if layer is None and isinstance(function, functools.partial) and function.args:
        candidate = function.args[0]
        if candidate in _LAYERS or getattr(candidate, "_actuator_stream_managed", False):
            layer = candidate
    if layer is not None and getattr(layer, "_actuator_stream_managed", False):
        return function(*args)
    if layer is None or layer not in _LAYERS or _TORCH_ONLY & set(kwargs):
        return _REPLACED[0](function, *args, **kwargs)
    if not torch.is_grad_enabled():
        return function(*args)
    if not any(isinstance(arg, torch.Tensor) and arg.requires_grad for arg in args):
        _COUNTS["torch_checkpoint"] += 1
        return _REPLACED[0](function, *args, **kwargs)
    planner = _PLANNERS.get(layer)
    if planner is not None and planner.should_skip(layer, args, function):
        _COUNTS["skipped_replays"] += 1
        return function(*args)
    preserve = kwargs.get("preserve_rng_state", True)
    return OffloadedCheckpoint.apply(function, layer, preserve, *args)


class OffloadedCheckpoint(torch.autograd.Function):
    """Reentrant layer checkpoint offloading the hidden-state input to pinned host memory."""

    @staticmethod
    def forward(ctx, run, layer, preserve, *args):
        ctx.run = run
        ctx.layer = layer
        ctx.preserve = preserve
        ctx.device_autocast = {
            "enabled": torch.is_autocast_enabled("cuda"),
            "dtype": torch.get_autocast_dtype("cuda"),
            "cache_enabled": torch.is_autocast_cache_enabled(),
        }
        ctx.cpu_autocast = {
            "enabled": torch.is_autocast_enabled("cpu"),
            "dtype": torch.get_autocast_dtype("cpu"),
            "cache_enabled": torch.is_autocast_cache_enabled(),
        }
        devices = sorted(
            {a.device.index for a in args if isinstance(a, torch.Tensor) and a.is_cuda}
        )
        ctx.devices = devices if preserve else []
        if preserve:
            ctx.cpu_state = torch.get_rng_state()
            ctx.device_states = [torch.cuda.get_rng_state(device) for device in ctx.devices]
        ctx.inputs = [None if isinstance(a, torch.Tensor) else a for a in args]
        ctx.indices = [i for i, a in enumerate(args) if isinstance(a, torch.Tensor)]
        tensors = [args[i] for i in ctx.indices]
        first = args[0] if args else None
        ctx.host = None
        if (
            isinstance(first, torch.Tensor)
            and first.is_cuda
            and first.requires_grad
            and layer not in _LAST
        ):
            ctx.host = _Host(first)
            tensors[0] = None
        ctx.save_for_backward(*tensors)
        global _FORWARDING
        previous = _FORWARDING
        _FORWARDING = True
        try:
            with torch.no_grad():
                outputs = run(*args)
        finally:
            _FORWARDING = previous
        if ctx.host is not None:
            torch.cuda.current_stream(first.device).wait_stream(_stream(first.device))
        return outputs

    @staticmethod
    def backward(ctx, *grads):
        if not torch.autograd._is_checkpoint_valid():
            raise RuntimeError(
                "When use_reentrant=True, torch.utils.checkpoint is incompatible with .grad() or "
                "passing an `inputs` parameter to .backward(). To resolve this error, you can either "
                "set use_reentrant=False, or call .backward() without passing the `inputs` argument."
            )
        inputs = list(ctx.inputs)
        for i, tensor in zip(ctx.indices, ctx.saved_tensors):
            inputs[i] = tensor
        host = ctx.host
        ctx.host = None
        offloaded = host is not None
        staging_release: tuple[_DeviceStaging, int, torch.device] | None = None
        if offloaded:
            inputs[0], staging_release = host.read_back_staged()
        try:
            with torch.random.fork_rng(
                devices=ctx.devices, enabled=ctx.preserve, device_type="cuda"
            ):
                if ctx.preserve:
                    torch.set_rng_state(ctx.cpu_state)
                    for device, state in zip(ctx.devices, ctx.device_states):
                        torch.cuda.set_rng_state(state, device)
                detached = []
                for i, value in enumerate(inputs):
                    if isinstance(value, torch.Tensor):
                        wants = True if i == 0 and offloaded else value.requires_grad
                        value = value.detach().requires_grad_(wants)
                    detached.append(value)
                previous = replaying()
                _STATE.layer = ctx.layer
                planner = _PLANNERS.get(ctx.layer)
                measure = planner is not None and planner.needs_replay_measurement()
                measure_dev: torch.device | None = None
                mem_before = 0
                replay_tokens = replay_seq = 0
                if measure:
                    first_t = (
                        detached[0] if detached and isinstance(detached[0], torch.Tensor) else None
                    )
                    replay_tokens, replay_seq, _, _ = _token_shape(first_t)
                    if first_t is not None and first_t.is_cuda:
                        measure_dev = first_t.device
                        mem_before = int(torch.cuda.memory_allocated(measure_dev))
                try:
                    with (
                        torch.enable_grad(),
                        torch.amp.autocast("cuda", **ctx.device_autocast),
                        torch.amp.autocast("cpu", **ctx.cpu_autocast),
                    ):
                        outputs = ctx.run(*detached)
                finally:
                    _STATE.layer = previous
                if measure and planner is not None:
                    if measure_dev is not None:
                        mem_after = int(torch.cuda.memory_allocated(measure_dev))
                        planner.record_replay_bytes(
                            max(0, mem_after - mem_before),
                            tokens=replay_tokens,
                            seq_len=replay_seq,
                        )
                    else:
                        planner.mark_warmup_backward_seen()
            _COUNTS["replayed"] += 1
            if isinstance(outputs, torch.Tensor):
                outputs = (outputs,)
            pairs = [
                (output, grad)
                for output, grad in zip(outputs, grads)
                if isinstance(output, torch.Tensor) and output.requires_grad
            ]
            if not pairs:
                raise RuntimeError(
                    "none of output has requires_grad=True, this checkpoint() is not necessary"
                )
            torch.autograd.backward([p[0] for p in pairs], [p[1] for p in pairs])
            return (None, None, None) + tuple(
                value.grad if isinstance(value, torch.Tensor) else None for value in detached
            )
        finally:
            if staging_release is not None:
                staging, slot, dev = staging_release
                staging.compute_done[slot].record(torch.cuda.current_stream(dev))
                staging.in_use[slot] = False


class _DeviceStaging:
    """Two alternating GPU staging buffers and CUDA events for zero-alloc H2D checkpoint reload."""

    def __init__(self, device_index: int) -> None:
        self.device_index = device_index
        self.buffers: list[torch.Tensor | None] = [None, None]
        self.copy_done: list[Any] = [torch.cuda.Event(), torch.cuda.Event()]
        self.compute_done: list[Any] = [torch.cuda.Event(), torch.cuda.Event()]
        self.in_use: list[bool] = [False, False]
        self.next_slot = 0

    def take_slot(self) -> int:
        slot = self.next_slot
        self.next_slot = slot ^ 1
        return slot

    def ensure_slot(
        self, slot: int, nbytes: int, device: torch.device, main: Any, stream: Any
    ) -> torch.Tensor:
        buf = self.buffers[slot]
        if buf is None or buf.numel() < nbytes:
            if buf is not None:
                buf.record_stream(main)
                buf.record_stream(stream)
                self.buffers[slot] = None
                del buf
            buf = torch.empty(nbytes + nbytes // 4, dtype=torch.uint8, device=device)
            stream.wait_stream(main)
            self.buffers[slot] = buf
        return buf

    def view(self, slot: int, nbytes: int, dtype: torch.dtype, shape: torch.Size) -> torch.Tensor:
        buf = self.buffers[slot]
        assert buf is not None
        return buf[:nbytes].view(dtype).view(shape)


def clear_staging() -> None:
    """Release all cached per-device GPU staging buffers."""
    for index, staging in list(_STAGING.items()):
        stream = _STREAMS.get(index)
        for i, buf in enumerate(staging.buffers):
            if buf is not None:
                if stream is not None and buf.is_cuda:
                    buf.record_stream(stream)
                staging.buffers[i] = None
    _STAGING.clear()


def _staging(device: torch.device) -> _DeviceStaging:
    index = device.index if device.index is not None else torch.cuda.current_device()
    entry = _STAGING.get(index)
    if entry is None:
        entry = _STAGING[index] = _DeviceStaging(index)
    return entry


class _Host:
    """One layer input in pinned host memory, from copy out to staged read back."""

    def __init__(self, x: torch.Tensor) -> None:
        self.buffer: torch.Tensor | None = None
        self.shape = x.shape
        self.dtype = x.dtype
        self.device = x.device
        self.nbytes = x.numel() * x.element_size()
        self.slot = _staging(x.device).take_slot()
        self.buffer = _take(self.nbytes)
        stream = _stream(x.device)
        stream.wait_stream(torch.cuda.current_stream(x.device))
        with torch.cuda.stream(stream):
            self._view().copy_(x, non_blocking=True)
        _COUNTS["offloaded"] += 1

    def _view(self) -> torch.Tensor:
        assert self.buffer is not None
        return self.buffer[: self.nbytes].view(self.dtype).view(self.shape)

    def read_back_staged(
        self,
    ) -> tuple[torch.Tensor, tuple[_DeviceStaging, int, torch.device] | None]:
        staging = _staging(self.device)
        if staging.in_use[self.slot]:
            return self.read_back(), None
        staging.in_use[self.slot] = True
        try:
            main = torch.cuda.current_stream(self.device)
            stream = _stream(self.device)
            stream.wait_event(staging.compute_done[self.slot])
            staging.ensure_slot(self.slot, self.nbytes, self.device, main, stream)
            with torch.cuda.stream(stream):
                x = staging.view(self.slot, self.nbytes, self.dtype, self.shape)
                x.copy_(self._view(), non_blocking=True)
                staging.copy_done[self.slot].record(stream)
            main.wait_event(staging.copy_done[self.slot])
            self.release()
            return x, (staging, self.slot, self.device)
        except BaseException:
            staging.in_use[self.slot] = False
            raise

    def read_back(self) -> torch.Tensor:
        stream = _stream(self.device)
        with torch.cuda.stream(stream):
            x = torch.empty(self.shape, dtype=self.dtype, device=self.device)
            x.copy_(self._view(), non_blocking=True)
        main = torch.cuda.current_stream(self.device)
        main.wait_stream(stream)
        x.record_stream(main)
        self.release()
        return x

    def release(self) -> None:
        if self.buffer is not None:
            _POOL.append(self.buffer)
            self.buffer = None

    def __del__(self) -> None:
        self.release()


HostOffload = _Host


def _take(nbytes: int) -> torch.Tensor:
    fits = [i for i, buffer in enumerate(_POOL) if buffer.numel() >= nbytes]
    if fits:
        return _POOL.pop(min(fits, key=lambda i: _POOL[i].numel()))
    return torch.empty(nbytes + nbytes // 4, dtype=torch.uint8, pin_memory=True)


def _stream(device: torch.device) -> Any:
    index = device.index if device.index is not None else torch.cuda.current_device()
    stream = _STREAMS.get(index)
    if stream is None:
        stream = _STREAMS[index] = torch.cuda.Stream(device=index)
    return stream


# ---------------------------------------------------------------------------
# Forward-Scoped Activation CPU Offloading (saved_tensors_hooks)
# ---------------------------------------------------------------------------

DEFAULT_CPU_OFFLOAD_MIN_BYTES: int = 8 * 1024 * 1024
_CPU_OFFLOAD_SENTINEL = object()
_CPU_OFFLOAD_STATE_ATTR = "_actuator_cpu_offload_activations_state"
_CPU_OFFLOAD_DEPTH = threading.local()


def _alloc_cpu_offload_buf(tensor: torch.Tensor, want_pin: bool) -> tuple[torch.Tensor, bool]:
    if want_pin:
        try:
            return (
                torch.empty(
                    tensor.shape,
                    dtype=tensor.dtype,
                    layout=tensor.layout,
                    device="cpu",
                    pin_memory=True,
                ),
                True,
            )
        except RuntimeError:
            pass
    return (
        torch.empty(
            tensor.shape,
            dtype=tensor.dtype,
            layout=tensor.layout,
            device="cpu",
            pin_memory=False,
        ),
        False,
    )


def cpu_offload_activations_hooks(
    *,
    min_bytes: int = DEFAULT_CPU_OFFLOAD_MIN_BYTES,
    pin_memory: bool = True,
    stats: dict[str, int] | None = None,
) -> Any:
    """Return ``saved_tensors_hooks`` offloading large CUDA saved tensors to pinned CPU memory."""
    threshold = max(1, int(min_bytes))
    want_pin = bool(pin_memory)

    def _pack(tensor: Any) -> Any:
        if (
            type(tensor) is not torch.Tensor
            or not tensor.is_cuda
            or tensor.is_sparse
            or (tensor._base is not None and type(tensor._base) is not torch.Tensor)
            or int(tensor.nbytes) < threshold
        ):
            return tensor.detach() if isinstance(tensor, torch.Tensor) else tensor
        host_buf, is_pinned = _alloc_cpu_offload_buf(tensor, want_pin)
        host_buf.copy_(tensor, non_blocking=is_pinned)
        if stats is not None:
            stats["offloaded_tensors"] = stats.get("offloaded_tensors", 0) + 1
            stats["offloaded_bytes"] = stats.get("offloaded_bytes", 0) + int(tensor.nbytes)
        return (_CPU_OFFLOAD_SENTINEL, tensor.device, host_buf, is_pinned)

    def _unpack(packed: Any) -> Any:
        if isinstance(packed, tuple) and len(packed) == 4 and packed[0] is _CPU_OFFLOAD_SENTINEL:
            _sentinel, device, host_buf, is_pinned = packed
            return host_buf.to(device, non_blocking=is_pinned)
        return packed

    return torch.autograd.graph.saved_tensors_hooks(_pack, _unpack)


def install_cpu_offload_activations(
    model: Any,
    *,
    min_bytes: int = DEFAULT_CPU_OFFLOAD_MIN_BYTES,
    pin_memory: bool = True,
    gradient_checkpointing_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Wrap ``model.forward`` so :func:`cpu_offload_activations_hooks` wraps ONLY training forward."""
    from actuator.errors import ActuatorRefusal

    if isinstance(gradient_checkpointing_kwargs, Mapping) and (
        gradient_checkpointing_kwargs.get("use_reentrant") is True
    ):
        msg = (
            "training.cpu_offload_activations cannot run with explicit "
            "gradient_checkpointing_kwargs={'use_reentrant': True}. Remove use_reentrant=True "
            "(Actuator auto-forces use_reentrant=False) or disable training.cpu_offload_activations."
        )
        raise ActuatorRefusal(
            msg,
            code="incompatible",
            facts={"cpu_offload_activations": True, "use_reentrant": True, "plain": msg},
        )

    existing = model.__dict__.get(_CPU_OFFLOAD_STATE_ATTR)
    if isinstance(existing, dict):
        existing["min_bytes"] = max(1, int(min_bytes))
        existing["pin_memory"] = bool(pin_memory)
        return existing["report"]

    had_instance = "forward" in model.__dict__
    orig_instance = model.__dict__.get("forward")
    orig_bound = model.forward
    stats: dict[str, int] = {"offloaded_tensors": 0, "offloaded_bytes": 0, "forward_calls": 0}
    state: dict[str, Any] = {
        "had_instance": had_instance,
        "orig_instance": orig_instance,
        "orig_bound": orig_bound,
        "min_bytes": max(1, int(min_bytes)),
        "pin_memory": bool(pin_memory),
        "stats": stats,
    }
    report: dict[str, Any] = {
        "active": True,
        "min_bytes": state["min_bytes"],
        "pin_memory": state["pin_memory"],
        "stats": stats,
    }
    state["report"] = report
    setattr(model, _CPU_OFFLOAD_STATE_ATTR, state)

    @functools.wraps(orig_bound)
    def _forward_with_cpu_offload(*args: Any, **kwargs: Any) -> Any:
        if not torch.is_grad_enabled() or not getattr(model, "training", False):
            return orig_bound(*args, **kwargs)
        depth = getattr(_CPU_OFFLOAD_DEPTH, "depth", 0)
        if depth > 0:
            return orig_bound(*args, **kwargs)
        _CPU_OFFLOAD_DEPTH.depth = depth + 1
        stats["forward_calls"] += 1
        try:
            with cpu_offload_activations_hooks(
                min_bytes=state["min_bytes"],
                pin_memory=state["pin_memory"],
                stats=stats,
            ):
                return orig_bound(*args, **kwargs)
        finally:
            _CPU_OFFLOAD_DEPTH.depth = depth

    model.forward = _forward_with_cpu_offload
    return report


def uninstall_cpu_offload_activations(model: Any) -> bool:
    """Restore ``model.forward`` wrapped by :func:`install_cpu_offload_activations`."""
    state = model.__dict__.pop(_CPU_OFFLOAD_STATE_ATTR, None)
    if not isinstance(state, dict):
        return False
    if state["had_instance"]:
        model.forward = state["orig_instance"]
    else:
        model.__dict__.pop("forward", None)
    return True
