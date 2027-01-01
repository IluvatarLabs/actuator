"""Activation checkpointing that parks layer inputs in host memory and spares layers that fit."""

from __future__ import annotations

import contextlib
import functools
import threading
import weakref
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten
from torch.utils.checkpoint import _get_autocast_kwargs, get_device_states, set_device_states

from actuator.adapters.trl.fastpath._tiers import GIB, MIB
from actuator.errors import ActuatorRefusal

STREAM_MANAGED = "_actuator_stream_managed"
TORCH_ONLY = frozenset({"context_fn", "determinism_check", "debug"})
_BUDGET_SHARE = 0.65
_SAFETY = 1.5
_RECHECK_EVERY = 32
_CPU_OFFLOAD_MIN_BYTES = 8 * MIB

LAYERS: weakref.WeakSet[Any] = weakref.WeakSet()
_LAST_LAYERS: weakref.WeakSet[Any] = weakref.WeakSet()
_PLANNERS: weakref.WeakKeyDictionary[Any, _SkipPlanner] = weakref.WeakKeyDictionary()
_STATE = threading.local()
_FORWARDING = 0
_POOL: dict[int, list[torch.Tensor]] = {}
_STREAMS: dict[int, Any] = {}
_STAGING: dict[int, _DeviceStaging] = {}
_COUNTS = {"offloaded": 0, "replayed": 0, "skipped_replays": 0, "torch_checkpoint": 0}
_REPLACED: list[Any] = []


# --- Which layers keep their activations ---


def skip_report(total_layers: int, why_off: str | None) -> dict[str, Any]:
    return {
        "kept_layers": 0,
        "total_layers": total_layers,
        "skipped_replays": 0,
        "budget_mib": 0.0,
        "why_off": why_off,
        "mode": "off",
        "dynamic_fallbacks": 0,
    }


def _bytes_per_token(model: Any) -> tuple[float, int]:
    """Estimated activation bytes one layer keeps per token, at two bytes a value.

    The second number is the attention heads whose full maps are kept too (0 unless eager).
    """
    config = model.config.get_text_config()

    def size(names: tuple[str, ...], default: int) -> int:
        for name in names:
            value = getattr(config, name, None)
            if value:
                return int(value)
        return default

    hidden = size(("hidden_size", "n_embd", "d_model"), 2048)
    heads = size(("num_attention_heads", "n_head"), 1)
    kv_heads = size(("num_key_value_heads",), heads)
    head_dim = size(("head_dim",), max(1, hidden // heads))
    if size(("num_local_experts", "num_experts", "n_routed_experts"), 0) > 1:
        mlp = size(("moe_intermediate_size", "intermediate_size"), 4 * hidden)
        mlp *= size(("num_experts_per_tok", "top_k"), 1)
        mlp += size(("shared_expert_intermediate_size",), 0)
    else:
        mlp = size(("intermediate_size", "ffn_dim", "n_inner"), 4 * hidden)
    values = 6 * hidden + (3 * heads + 2 * kv_heads) * head_dim + 3 * mlp
    attention = str(getattr(config, "_attn_implementation", None) or "sdpa").lower()
    eager = not any(name in attention for name in ("sdpa", "flash", "flex", "actuator"))
    return (2 * values + 4 * heads) * _SAFETY, heads if eager else 0


class _Batch(NamedTuple):
    tokens: int
    length: int
    rows: int
    value_bytes: int

    @classmethod
    def of(cls, hidden: torch.Tensor) -> _Batch:
        length = hidden.shape[-2] if hidden.dim() > 1 else 1
        count = hidden.shape[:-2].numel()
        return cls(count * length, length, count, hidden.element_size())


def _usable_and_total(device: torch.device) -> tuple[int, int]:
    """CUDA bytes this process can still allocate, its own cached blocks included."""
    free, total = torch.cuda.mem_get_info(device)
    allocated = torch.cuda.memory_allocated(device)
    usable = free + torch.cuda.memory_reserved(device) - allocated
    share = torch.cuda.get_per_process_memory_fraction(device)
    if 0.0 < share < 1.0:
        usable = min(usable, int(total * share) - allocated)
    return max(0, usable), total


def _margin(total: int) -> int:
    return 2 * GIB if total >= 20 * GIB else GIB


class _SkipPlanner:
    """How many of the last layers keep their activations, which spares them the replay.

    ``auto`` replays every layer in the first step and measures it. After that as many layers as fit
    in free memory keep theirs, reconsidered for a larger batch, whenever this process holds more
    than it did then, and every 32 forward passes, by when another one may have taken memory.
    """

    def __init__(self, layers: list[Any], model: Any, setting: Any, why_off: str | None) -> None:
        self._index = weakref.WeakKeyDictionary({layer: i for i, layer in enumerate(layers)})
        self._total = self._first_kept = len(layers)
        asked = setting.strip().lower() if isinstance(setting, str) else setting
        off = None
        if asked is True or asked == "auto":
            mode = "auto"
            self._approved = 0
        elif asked == "max":
            mode = "fixed"
            self._approved = self._total
        elif asked == 0:
            mode = "off"
            self._approved = 0
            off = f"disabled by engine_args.checkpoint_skip_layers={str(asked).lower()}"
        else:
            mode = "fixed"
            self._approved = min(asked, self._total)
        self.report = skip_report(self._total, off or why_off)
        if self.report["why_off"] is not None:
            return
        self.report["mode"] = mode
        self._per_token, self._heads = _bytes_per_token(model)
        self._trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self._first: _Batch | None = None
        self._planned: _Batch | None = None
        self._layer_peak: tuple[int, _Batch] | None = None
        self._forwards = 0
        if mode == "fixed":
            usable, total = _usable_and_total(next(layers[0].parameters()).device)
            self.report["kept_layers"] = self._approved
            self._set_budget(int((usable - _margin(total)) * _BUDGET_SHARE))

    def _set_budget(self, budget: int) -> None:
        self.report["budget_mib"] = round(max(0, budget) / MIB, 1)

    def in_warmup(self) -> bool:
        auto = self.report["mode"] == "auto"
        return auto and self._first is not None and self._planned is None

    def measured(self, hidden: torch.Tensor, before: int) -> None:
        """Record what one replayed layer added to the ``before`` bytes allocated."""
        grown = torch.cuda.memory_allocated(hidden.device) - before
        if self._layer_peak is None or grown > self._layer_peak[0]:
            self._layer_peak = (max(0, grown), _Batch.of(hidden))

    def _layer_bytes(self, batch: _Batch) -> float:
        estimate = self._per_token * batch.value_bytes / 2 * batch.tokens
        if self._heads:
            maps = 2 * batch.rows * self._heads * batch.length**2 * batch.value_bytes
            estimate += maps * _SAFETY
        grown, seen = self._layer_peak
        scale = batch.tokens / seen.tokens
        if self._heads:
            scale *= max(1.0, batch.length / seen.length)
        return max(estimate, grown * scale * _SAFETY)

    def _fit(self, device: torch.device, batch: _Batch, most: int) -> tuple[int, int]:
        """``(layers that fit, bytes set aside for them)`` for ``batch``."""
        usable, total = _usable_and_total(device)
        step_peak = int(self._step_peak * max(1.0, batch.tokens / self._first.tokens))
        spare = usable - _margin(total) - step_peak - self._optimizer_bytes
        budget = int(max(0, spare) * _BUDGET_SHARE)
        return min(most, int(budget // self._layer_bytes(batch))), budget

    def _plan(self, device: torch.device, batch: _Batch) -> int:
        """Settle the number of layers from what the first step used."""
        steady = torch.cuda.memory_allocated(device)
        self._step_peak = max(0, torch.cuda.max_memory_allocated(device) - steady)
        has_state = self._trainable > 0 and steady - self._at_start >= 8 * self._trainable
        self._optimizer_bytes = self._trainable * (4 if has_state else 12)
        self._watermark = steady + max(256 * MIB, self._optimizer_bytes)
        self._planned = _Batch(*map(max, self._first, batch))
        self._approved, budget = self._fit(device, self._planned, self._total)
        self._set_budget(budget)
        self.report["kept_layers"] = self._approved
        if self._approved == 0:
            self.report["why_off"] = (
                f"insufficient free VRAM headroom (budget={budget / MIB:.1f} MiB, "
                f"per_layer_est={self._layer_bytes(self._planned) / MIB:.1f} MiB)"
            )
        return self._approved

    def _keep(self, hidden: torch.Tensor) -> int:
        """How many layers keep their activations in the forward pass that starts here."""
        device = hidden.device
        if self.report["mode"] == "fixed":
            usable, total = _usable_and_total(device)
            if usable >= _margin(total):
                return self._approved
            self.report["dynamic_fallbacks"] += 1
            return 0
        batch = _Batch.of(hidden)
        if self._first is None:
            self._first = batch
            torch.cuda.reset_peak_memory_stats(device)
            self._at_start = torch.cuda.memory_allocated(device)
            return 0
        if self._layer_peak is None:
            return 0
        if self._planned is None:
            return self._plan(device, batch)
        self._forwards += 1
        longer = self._heads and batch.length > self._planned.length
        larger = batch.tokens > self._planned.tokens or longer
        more = torch.cuda.memory_allocated(device) > self._watermark
        if not (larger or more) and self._forwards % _RECHECK_EVERY:
            return self._approved
        before = self._approved
        # A longer batch keeps fewer layers this once; less free memory changes the plan itself.
        self._approved, budget = self._fit(device, self._planned, self.report["kept_layers"])
        if self._approved < before:
            self._set_budget(min(int(self.report["budget_mib"] * MIB), budget))
        kept = self._fit(device, batch, self._total)[0] if larger else self._approved
        self.report["dynamic_fallbacks"] += min(kept, self._approved) < before
        return kept

    def skips(self, layer: Any, args: tuple[Any, ...]) -> bool:
        index = self._index[layer]
        if self.report["mode"] == "off":
            return False
        if index == 0:
            hidden = next(a for a in args if isinstance(a, torch.Tensor))
            self._first_kept = self._total - self._keep(hidden)
        if index < self._first_kept:
            return False
        self.report["skipped_replays"] += 1
        return True


def summary_for(model: Any) -> dict[str, Any]:
    """The live skip report of ``model``'s layers; an empty one when nothing checkpoints them."""
    modules = model.modules() if hasattr(model, "modules") else ()
    planner = next((_PLANNERS[m] for m in modules if m in _PLANNERS), None)
    return skip_report(0, None) if planner is None else planner.report


def in_warmup(layer: Any) -> bool:
    planner = _PLANNERS.get(layer)
    return planner is not None and planner.in_warmup()


def counts() -> dict[str, int]:
    return dict(_COUNTS)


def uses_kv_sharing(model: Any) -> bool:
    config = getattr(model, "config", None)
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    if (getattr(text, "num_kv_shared_layers", 0) or 0) > 0:
        return True
    return any(getattr(m, "is_kv_shared_layer", False) for m in model.modules())


# --- Installing over transformers' checkpoint function ---


def unregister(layers: list[Any]) -> None:
    for layer in layers:
        LAYERS.discard(layer)
        _LAST_LAYERS.discard(layer)
        _PLANNERS.pop(layer, None)


def take_over(model: Any) -> None:
    """Send transformers' checkpoint calls, ``model``'s current ones included, through here."""
    from transformers import modeling_utils

    if modeling_utils.checkpoint is not checkpoint:
        _REPLACED[:] = [modeling_utils.checkpoint]
        modeling_utils.checkpoint = checkpoint
    for module in model.modules():
        held = getattr(module, "_gradient_checkpointing_func", None)
        if held is _REPLACED[0]:
            module._gradient_checkpointing_func = checkpoint
        elif isinstance(held, functools.partial) and held.func is _REPLACED[0]:
            bound = functools.partial(checkpoint, *held.args, **held.keywords)
            module._gradient_checkpointing_func = bound


def install(model: Any, layers: list[Any], *, skip: Any, why_no_skip: str | None) -> dict[str, Any]:
    """Checkpoint ``layers`` here from now on; returns their live skip report."""
    LAYERS.update(layers)
    _LAST_LAYERS.add(layers[-1])
    planner = _SkipPlanner(layers, model, skip, why_no_skip)
    for layer in layers:
        _PLANNERS[layer] = planner
    take_over(model)
    return planner.report


def replaying() -> Any:
    """The layer whose forward runs again for its backward, if any."""
    return getattr(_STATE, "layer", None)


def forwarding() -> bool:
    """Whether a checkpointed layer runs without a graph, to be replayed later."""
    return _FORWARDING > 0


@contextmanager
def _marked(name: str, value: Any) -> Iterator[None]:
    global _FORWARDING
    before = getattr(_STATE, name, None)
    setattr(_STATE, name, value)
    if name == "forwarding" and value:
        _FORWARDING += 1
    try:
        yield
    finally:
        if name == "forwarding" and value:
            _FORWARDING -= 1
        setattr(_STATE, name, before)


def clear_staging() -> None:
    for stream in _STREAMS.values():
        stream.synchronize()
    _POOL.clear()
    _STAGING.clear()


def _copy_stream(device: torch.device) -> Any:
    index = device.index or 0
    if index not in _STREAMS:
        _STREAMS[index] = torch.cuda.Stream(device=device)
    return _STREAMS[index]


class _DeviceStaging:
    """Two alternating GPU staging buffers so H2D reload overlaps without per-layer allocation."""

    def __init__(self, device: torch.device) -> None:
        self._device = device
        self._buffers: list[torch.Tensor | None] = [None, None]
        self._ready = [torch.cuda.Event(), torch.cuda.Event()]
        self._used: list[Any] = [None, None]
        self._slot = 0

    def reload(self, host: torch.Tensor, shape: Any, dtype: Any, nbytes: int) -> tuple[Any, int]:
        slot = self._slot
        self._slot ^= 1
        main = torch.cuda.current_stream(self._device)
        stream = _copy_stream(self._device)
        if self._used[slot] is not None:
            stream.wait_event(self._used[slot])
        with torch.cuda.stream(stream):
            buf = self._buffers[slot]
            if buf is None or buf.numel() < nbytes:
                buf = self._buffers[slot] = torch.empty(
                    nbytes + nbytes // 4, dtype=torch.uint8, device=self._device
                )
            view = buf[:nbytes].view(dtype).view(shape)
            view.copy_(host, non_blocking=True)
            self._ready[slot].record(stream)
        buf.record_stream(main)
        main.wait_event(self._ready[slot])
        return view, slot

    def done(self, slot: int) -> None:
        ev = self._used[slot] or torch.cuda.Event()
        ev.record(torch.cuda.current_stream(self._device))
        self._used[slot] = ev


class HostOffload:
    """A CUDA tensor copied to a pooled pinned buffer while the GPU carries on."""

    def __init__(self, x: torch.Tensor) -> None:
        self._like = (x.shape, x.dtype, x.device)
        self._nbytes = x.nbytes
        pool = _POOL.setdefault(x.device.index or 0, [])
        fits = [i for i, held in enumerate(pool) if held.numel() >= x.nbytes]
        self._buffer: torch.Tensor | None = (
            pool.pop(min(fits, key=lambda i: pool[i].numel()))
            if fits
            else torch.empty(x.nbytes + x.nbytes // 4, dtype=torch.uint8, pin_memory=True)
        )
        stream = _copy_stream(x.device)
        stream.wait_stream(torch.cuda.current_stream(x.device))
        x.record_stream(stream)
        with torch.cuda.stream(stream):
            self._host().copy_(x, non_blocking=True)
        _COUNTS["offloaded"] += 1

    def _host(self) -> torch.Tensor:
        shape, dtype, _ = self._like
        return self._buffer[: self._nbytes].view(dtype).view(shape)

    def hold_source(self) -> None:
        """Keep the source's memory from being reused before the copy has read it."""
        device = self._like[2]
        torch.cuda.current_stream(device).wait_stream(_copy_stream(device))

    def read_back(self) -> tuple[torch.Tensor, tuple[_DeviceStaging, int]]:
        shape, dtype, device = self._like
        staging = _STAGING.setdefault(device.index or 0, _DeviceStaging(device))
        x, slot = staging.reload(self._host(), shape, dtype, self._nbytes)
        return x, (staging, slot)

    def release(self) -> None:
        if self._buffer is not None:
            _POOL.setdefault(self._like[2].index or 0, []).append(self._buffer)
            self._buffer = None

    def __del__(self) -> None:
        self.release()


class _ForwardState:
    """Autocast and random state of a forward pass, to run the same layer the same way again."""

    def __init__(self, tensors: tuple[torch.Tensor, ...], preserve_rng: bool) -> None:
        self._autocast, self._cpu_autocast = _get_autocast_kwargs("cuda")
        self._cpu_rng = torch.get_rng_state() if preserve_rng else None
        self._devices, self._rng = get_device_states(*tensors[:1]) if preserve_rng else ([], [])

    @contextmanager
    def restored(self) -> Iterator[None]:
        keep = self._cpu_rng is not None
        with torch.random.fork_rng(devices=self._devices, enabled=keep):
            if keep:
                torch.set_rng_state(self._cpu_rng)
                set_device_states(self._devices, self._rng)
            with torch.enable_grad(), torch.amp.autocast("cuda", **self._autocast):
                with torch.amp.autocast("cpu", **self._cpu_autocast):
                    yield


def _in_place(direction: str) -> Any:
    del direction
    return contextlib.nullcontext()


@dataclass
class _Call:
    """One layer call, its tensors taken out so that autograd can hold them."""

    run: Any
    layer: Any
    spec: Any
    leaves: list[Any]
    where: list[int]
    offload: bool
    preserve_rng: bool
    placed: Callable[[str], Any]
    outputs: Any = None
    flat_out: bool = False

    def __call__(self, tensors: Any) -> list[Any]:
        leaves = list(self.leaves)
        for index, tensor in zip(self.where, tensors):
            leaves[index] = tensor
        if self.spec is None:
            result = self.run(*leaves)
        else:
            args, kwargs = tree_unflatten(leaves, self.spec)
            result = self.run(*args, **kwargs)
        if isinstance(result, torch.Tensor):
            self.flat_out = True
            return [result]
        self.flat_out = False
        out, self.outputs = tree_flatten(result)
        return out


class _Replayed(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, call: _Call, *tensors: torch.Tensor) -> tuple[Any, ...]:
        ctx.call = call
        ctx.state = _ForwardState(tensors, call.preserve_rng)
        ctx.wanted = [t.requires_grad for t in tensors]
        ctx.host = HostOffload(tensors[0]) if call.offload and tensors[0].is_cuda else None
        ctx.save_for_backward(*(tensors if ctx.host is None else (None, *tensors[1:])))
        with call.placed("forward"), _marked("forwarding", True), torch.no_grad():
            outputs = call(tensors)
            if ctx.host is not None:
                ctx.host.hold_source()
        return tuple(outputs)

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor) -> tuple[Any, ...]:
        if not torch.autograd._is_checkpoint_valid():
            raise RuntimeError(
                "use_reentrant=True checkpoint is incompatible with .grad() or backward(inputs=...)."
            )
        call = ctx.call
        saved = list(ctx.saved_tensors)
        staged: tuple[_DeviceStaging, int] | None = None
        host = ctx.host
        if host is not None:
            saved[0], staged = host.read_back()
            ctx.host = None
        inputs = [t.detach().requires_grad_(w) for t, w in zip(saved, ctx.wanted, strict=True)]
        planner = _PLANNERS.get(call.layer)
        measuring = planner is not None and planner.in_warmup()
        try:
            with call.placed("backward"):
                before = torch.cuda.memory_allocated(inputs[0].device) if measuring else 0
                with ctx.state.restored(), _marked("layer", call.layer):
                    outputs = call(inputs)
                if measuring:
                    planner.measured(inputs[0], before)
                _COUNTS["replayed"] += 1
                pairs = [
                    (out, grad)
                    for out, grad in zip(outputs, grads, strict=True)
                    if isinstance(out, torch.Tensor) and out.requires_grad
                ]
                if not pairs:
                    raise RuntimeError("no output of this checkpointed layer requires grad")
                torch.autograd.backward(*map(list, zip(*pairs)))
        finally:
            if staged is not None:
                staged[0].done(staged[1])
            if host is not None:
                host.release()
        return None, *(t.grad for t in inputs)


def replayed(
    run: Any,
    layer: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    offload: bool,
    preserve_rng: bool = True,
    placed: Callable[[str], Any] = _in_place,
    anchor: torch.Tensor | None = None,
) -> Any:
    """``run(*args, **kwargs)`` without a graph; its backward runs it again with one.

    ``offload`` parks the first tensor in host memory in between. ``placed(direction)`` surrounds
    each run, for a layer whose weights come and go. ``anchor`` requires grad on behalf of a
    trainable layer none of whose inputs does.
    """
    if not kwargs and not any(isinstance(a, (tuple, list, dict)) for a in args):
        leaves: list[Any] = list(args)
        spec: Any = None
    else:
        leaves, spec = tree_flatten((args, dict(kwargs)))
    where = [i for i, leaf in enumerate(leaves) if isinstance(leaf, torch.Tensor)]
    tensors = [leaves[i] for i in where]
    for i in where:
        leaves[i] = None
    if anchor is not None and not any(t.requires_grad for t in tensors):
        if any(p.requires_grad for p in layer.parameters()):
            tensors.append(anchor)
    call = _Call(run, layer, spec, leaves, where, offload, preserve_rng, placed)
    raw = _Replayed.apply(call, *tensors)
    return raw[0] if call.flat_out else tree_unflatten(list(raw), call.outputs)


def checkpoint(function: Any, *args: Any, **kwargs: Any) -> Any:
    """transformers' checkpoint call: keep the graph, replay from host memory, or ask torch."""
    layer = getattr(getattr(function, "func", None), "__self__", None)
    if layer is None and isinstance(function, functools.partial) and function.args:
        layer = function.args[0]
    if getattr(layer, STREAM_MANAGED, False):
        return function(*args)
    if layer not in LAYERS or TORCH_ONLY & set(kwargs):
        return _REPLACED[0](function, *args, **kwargs)
    if not torch.is_grad_enabled():
        return function(*args)
    if not any(isinstance(a, torch.Tensor) and a.requires_grad for a in args):
        _COUNTS["torch_checkpoint"] += 1
        return _REPLACED[0](function, *args, **kwargs)
    if _PLANNERS[layer].skips(layer, args):
        _COUNTS["skipped_replays"] += 1
        return function(*args)
    preserve = kwargs.get("preserve_rng_state", True)
    offload = layer not in _LAST_LAYERS
    return replayed(function, layer, args, {}, offload=offload, preserve_rng=preserve)


# --- training.cpu_offload_activations ---


def _to_host(tensor: torch.Tensor, stats: dict[str, int]) -> Any:
    base = tensor._base
    plain = type(tensor) is torch.Tensor and (base is None or type(base) is torch.Tensor)
    big = tensor.is_cuda and not tensor.is_sparse and tensor.nbytes >= _CPU_OFFLOAD_MIN_BYTES
    if not plain or not big:
        return tensor.detach()
    try:
        host = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
    except RuntimeError:  # the host has no more memory it can pin
        host = torch.empty(tensor.shape, dtype=tensor.dtype)
    host.copy_(tensor, non_blocking=host.is_pinned())
    stats["offloaded_tensors"] += 1
    stats["offloaded_bytes"] += tensor.nbytes
    return tensor.device, host


def _to_card(held: Any) -> torch.Tensor:
    return held[1].to(held[0], non_blocking=True) if isinstance(held, tuple) else held


def install_cpu_offload_activations(
    model: Any, *, gradient_checkpointing_kwargs: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Keep every activation of 8 MiB or more that ``model`` saves for backward in host memory."""
    if (gradient_checkpointing_kwargs or {}).get("use_reentrant") is True:
        why = (
            "training.cpu_offload_activations cannot run with explicit "
            "gradient_checkpointing_kwargs={'use_reentrant': True}. Remove use_reentrant=True "
            "(Actuator auto-forces use_reentrant=False) or disable "
            "training.cpu_offload_activations."
        )
        facts = {"cpu_offload_activations": True, "use_reentrant": True, "plain": why}
        raise ActuatorRefusal(why, code="incompatible", facts=facts)
    forward = model.forward
    stats = {"offloaded_tensors": 0, "offloaded_bytes": 0, "forward_calls": 0}
    hooks = functools.partial(
        torch.autograd.graph.saved_tensors_hooks, functools.partial(_to_host, stats=stats), _to_card
    )

    @functools.wraps(forward)
    def offloading(*args: Any, **kwargs: Any) -> Any:
        if not torch.is_grad_enabled() or not model.training:
            return forward(*args, **kwargs)
        stats["forward_calls"] += 1
        with hooks():
            return forward(*args, **kwargs)

    model.forward = offloading
    return {
        "active": True,
        "min_bytes": _CPU_OFFLOAD_MIN_BYTES,
        "pin_memory": True,
        "stats": stats,
    }
