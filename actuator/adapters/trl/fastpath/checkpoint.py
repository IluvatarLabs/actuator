"""The gradient checkpoint of the compiled decoder layers: each layer's training forward runs without
keeping anything for the backward, its input waits in pinned host memory, and the backward runs
the layer again with its MLP's down product left out. It is Unsloth's offloaded checkpoint, which
Unsloth runs with its compiled decoder blocks (unsloth_zoo 2026.11.8
``gradient_checkpointing.py``: ``UnslothCheckpointFunction`` ``:1921-2200``, ``unsloth_checkpoint``
``:2807-2887``, the patch ``:2890-2911``, the replay marker ``:808-893``; unsloth 2026.11.9
``models/_block_compile.py:2045-2066``, ``:2218-2229``, ``kernels/fast_lora.py:539-568``,
``:675-691``), written again.

**What it replaces.** transformers checkpoints a decoder layer by calling, in the layer's
``__call__``, the function ``gradient_checkpointing_enable`` built from ``checkpoint``, the name
``transformers.modeling_utils`` imports from torch (transformers 5.15.1 ``modeling_layers.py:113``,
``modeling_utils.py:3204``, ``:3239-3242``). :func:`install` puts :func:`checkpoint` under that name,
as Unsloth does; the trainer builds every layer's function from it when training starts
(``trainer.py:1400-1401``), and so does TRL each time it turns checkpointing back on (around a DPO
reference pass, ``trl/models/utils.py:388-405``, ``dpo_trainer.py:1395``). :func:`checkpoint` runs
:class:`OffloadedCheckpoint` for a layer :func:`register` was given; any other call goes to the
function it replaced, with its arguments as they came, and so does a call that asks for what this
checkpoint does not do (a ``context_fn``, ``determinism_check`` or ``debug``, which only torch's
non-reentrant checkpoint takes), and a call none of whose inputs requires a gradient: the
reentrant form gives the layer's parameters no gradient then (torch 2.13.0
``torch/utils/checkpoint.py:89-93``), while torch's non-reentrant one does.

**The forward.** :class:`OffloadedCheckpoint` is torch's reentrant checkpoint
(``torch/utils/checkpoint.py:234-337``, ``CheckpointFunction``): it records the autocast state and
the random number generators' states, keeps its inputs, and runs the layer with gradients off, so
the layer keeps nothing for the backward. As Unsloth's does,
it keeps the layer's first input, the hidden states, in pinned host memory instead of on the GPU
(``gradient_checkpointing.py:2001-2142``): a copy on a stream of its own, which waits for the stream that made the input and which the
layer's stream waits for once the layer has run, so the input's memory is not reused before the
copy has read it. The last decoder layer's input is not copied out: its backward comes first and
would read it back at once (Unsloth skips the last checkpoint's input the same way,
``:1984-2001``). Inside this forward the fused LoRA functions run as they do with gradients on
(``lora``'s route test reads :func:`forwarding`), so the layer computes here what its replay
computes, as Unsloth's LoRA functions do in both passes.

**The backward.** The hidden states come back from host memory into a tensor allocated on the copy
stream, which the layer's stream waits for; the random number generators and autocast are put back
as they were in the forward; and the layer runs again with gradients on, marked as replayed
(:func:`replaying`), then torch's backward runs through it from the output gradients, and the
inputs' gradients are returned (``checkpoint.py:280-337``). The replay's output is never read: the
backward only runs back through the graph that made it. So a compiled layer's region, replayed,
leaves out its MLP's down product and the activation product feeding it (``compile``, ``lora``),
whose backward recomputes the product from what the MLP saved, as Unsloth's compiled replay does.

**Memory.** Between the forward and the backward a checkpointed layer holds nothing on the GPU
but its output, which the next layer reads, and, for the last layer, its input; every other layer
input is in host memory. A host buffer is taken from a pool and given back when its copy has
been read back, or when the graph that holds it is freed without a backward; the pool keeps them
pinned for the next forward. The tensor read back lives until the layer's backward has run.
"""

from __future__ import annotations

import threading
import weakref
from typing import Any

import torch

__all__ = [
    "OffloadedCheckpoint",
    "checkpoint",
    "clear_staging",
    "counts",
    "forwarding",
    "install",
    "register",
    "replaying",
    "uses_kv_sharing",
]

_LAYERS: weakref.WeakSet[Any] = weakref.WeakSet()
"""The decoder layers this checkpoint runs (:func:`register`)."""

_LAST: weakref.WeakSet[Any] = weakref.WeakSet()
"""The last decoder layer of each registered model, whose input stays on the GPU."""

_STATE = threading.local()
"""``layer``: the layer whose backward replays it now. Thread-local: the backward runs on
autograd's device thread."""

_FORWARDING = False
"""Whether a forward of :class:`OffloadedCheckpoint` is running. A module global, not a
thread-local one, because traced code reads it (:func:`forwarding`) and the compiler guards on a
global; a training step's forwards and backwards run one after the other, never at once."""

_REPLACED: list[Any] = []
"""The function :func:`install` replaced under ``transformers.modeling_utils.checkpoint``."""

_POOL: list[torch.Tensor] = []
"""Pinned host buffers (bytes) free for the next copy out."""

_STREAMS: dict[int, Any] = {}
"""The copy stream of each CUDA device."""

_STAGING: dict[int, _DeviceStaging] = {}
"""Per-device double-buffered GPU staging slots and sync events for checkpoint reload."""

_COUNTS = {"offloaded": 0, "replayed": 0, "torch_checkpoint": 0}

_TORCH_ONLY = frozenset({"context_fn", "determinism_check", "debug"})
"""Arguments only torch's non-reentrant checkpoint takes."""


def counts() -> dict[str, int]:
    """Calls since the process started: layer inputs copied to host memory, layers replayed by
    :class:`OffloadedCheckpoint`'s backward, and registered layers' calls handed to the function
    :func:`install` replaced."""
    return dict(_COUNTS)


def uses_kv_sharing(model_or_layers: Any) -> bool:
    """Whether a model or list of decoder layers uses cross-layer KV sharing (e.g. Gemma 4's
    ``num_kv_shared_layers`` / ``is_kv_shared_layer``), which is incompatible with reentrant
    per-layer offloaded checkpointing."""
    if isinstance(model_or_layers, (list, tuple)):
        layers = model_or_layers
        config = None
    else:
        config = getattr(model_or_layers, "config", None)
        layers = list(model_or_layers.modules()) if hasattr(model_or_layers, "modules") else []
    if config is not None:
        text = config.get_text_config() if hasattr(config, "get_text_config") else config
        if (getattr(text, "num_kv_shared_layers", 0) or 0) > 0:
            return True
    for layer in layers:
        if getattr(layer, "is_kv_shared_layer", False):
            return True
        attn = getattr(layer, "self_attn", None) or getattr(layer, "attention", None)
        if attn is not None and getattr(attn, "is_kv_shared_layer", False):
            return True
    return False


def register(layers: list[Any]) -> None:
    """Run ``layers``, one model's decoder layers in their order, through this checkpoint wherever
    transformers checkpoints them, skipping registration if the layers use cross-layer KV
    sharing."""
    if not layers or uses_kv_sharing(layers):
        return
    _LAYERS.update(layers)
    _LAST.add(layers[-1])


def install() -> None:
    """Put :func:`checkpoint` under the name transformers builds its checkpoint function from, once
    per process (the module documentation)."""
    from transformers import modeling_utils

    if modeling_utils.checkpoint is not checkpoint:
        _REPLACED[:] = [modeling_utils.checkpoint]
        modeling_utils.checkpoint = checkpoint


def replaying() -> Any:
    """The layer the backward of :class:`OffloadedCheckpoint` is running again now, or ``None``."""
    return getattr(_STATE, "layer", None)


def forwarding() -> bool:
    """Whether a forward of :class:`OffloadedCheckpoint` is running (:data:`_FORWARDING`)."""
    return _FORWARDING


def checkpoint(function: Any, *args: Any, **kwargs: Any) -> Any:
    """transformers' checkpoint of one layer call (the module documentation): ``function`` is the
    layer's ``__call__`` with its keyword arguments bound, ``args`` its positional ones."""
    layer = getattr(getattr(function, "func", None), "__self__", None)
    if layer is None or layer not in _LAYERS or _TORCH_ONLY & set(kwargs):
        return _REPLACED[0](function, *args, **kwargs)
    if not torch.is_grad_enabled():
        return function(*args)
    if not any(isinstance(arg, torch.Tensor) and arg.requires_grad for arg in args):
        _COUNTS["torch_checkpoint"] += 1
        return _REPLACED[0](function, *args, **kwargs)
    preserve = kwargs.get("preserve_rng_state", True)
    return OffloadedCheckpoint.apply(function, layer, preserve, *args)


class OffloadedCheckpoint(torch.autograd.Function):
    """One checkpointed layer call (the module documentation): ``run`` the layer's call,
    ``layer`` the layer, ``preserve`` whether to restore the random number generators' states for
    the replay, then the call's positional arguments."""

    @staticmethod
    def forward(ctx, run, layer, preserve, *args):
        ctx.run, ctx.layer, ctx.preserve = run, layer, preserve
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
        devices = sorted({a.device.index for a in args if isinstance(a, torch.Tensor) and a.is_cuda})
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
        previous, _FORWARDING = _FORWARDING, True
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
                        # The input read back required a gradient when it was copied out.
                        wants = True if i == 0 and offloaded else value.requires_grad
                        value = value.detach().requires_grad_(wants)
                    detached.append(value)
                previous = replaying()
                _STATE.layer = ctx.layer
                try:
                    with (
                        torch.enable_grad(),
                        torch.amp.autocast("cuda", **ctx.device_autocast),
                        torch.amp.autocast("cpu", **ctx.cpu_autocast),
                    ):
                        outputs = ctx.run(*detached)
                finally:
                    _STATE.layer = previous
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
            # Ensure copy_stream waits for any prior main-stream user of the recycled block.
            stream.wait_stream(main)
            self.buffers[slot] = buf
        return buf

    def view(
        self, slot: int, nbytes: int, dtype: torch.dtype, shape: torch.Size
    ) -> torch.Tensor:
        buf = self.buffers[slot]
        assert buf is not None
        return buf[:nbytes].view(dtype).view(shape)


def clear_staging() -> None:
    """Release all cached per-device GPU staging buffers (e.g. when ``train()`` exits)."""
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
    """One layer input in pinned host memory, from its copy out to its read back."""

    def __init__(self, x: torch.Tensor) -> None:
        self.buffer: torch.Tensor | None = None
        self.shape, self.dtype, self.device = x.shape, x.dtype, x.device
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
        """Reload the offloaded input into its alternating GPU staging slot (reusing buffers across
        layers and waiting only on the prior backward that used that same slot). Falls back to a
        fresh allocation if the slot is already in use by a nested checkpoint backward."""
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
        """The input on its device, in a freshly allocated tensor."""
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
        """Give the buffer back to the pool; the copy stream orders the next copy into it after
        every copy already issued."""
        if self.buffer is not None:
            _POOL.append(self.buffer)
            self.buffer = None

    def __del__(self) -> None:
        self.release()


def _take(nbytes: int) -> torch.Tensor:
    """A pinned host buffer of at least ``nbytes``: the smallest free one that fits, or a new one
    a quarter larger, so later rows a little longer still fit."""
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
