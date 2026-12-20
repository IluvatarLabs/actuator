"""Offloaded activation checkpointing for compiled decoder layers: each layer's training forward
runs without retaining activations for backward, offloads its hidden-state input to pinned host
memory on a side stream, and replays the layer during backward (optionally omitting the MLP down
projection when unused).

**What it replaces.** transformers checkpoints a decoder layer by calling ``checkpoint`` imported
from ``transformers.modeling_utils`` (via the layer's ``__call__`` in transformers 5.15, or the
layer's wrapped ``forward`` in transformers 5.23+). :func:`install` replaces that hook with
:func:`checkpoint` so every registered layer runs through :class:`OffloadedCheckpoint`;
unregistered layers, calls with non-reentrant-only options (``context_fn``, ``determinism_check``,
``debug``), and calls whose inputs require no gradients pass through to PyTorch's original
checkpoint function.

**The forward.** :class:`OffloadedCheckpoint` follows PyTorch's reentrant checkpoint pattern: it
records autocast and RNG states, stashes the hidden-state input in pinned host memory on an
offload stream synchronized with the compute stream, and executes the layer under ``no_grad``.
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

import functools
import math
import os
import threading
import weakref
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import torch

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
"""The decoder layers this checkpoint runs (:func:`register`)."""

_LAST: weakref.WeakSet[Any] = weakref.WeakSet()
"""The last decoder layer of each registered model, whose input stays on the GPU."""

_PLANNERS: weakref.WeakKeyDictionary[Any, _SkipPlanner] = weakref.WeakKeyDictionary()
"""Each registered decoder layer to its stack's adaptive checkpoint-skip planner."""

_LAYER_INDEX: weakref.WeakKeyDictionary[Any, int] = weakref.WeakKeyDictionary()
"""Each registered decoder layer's 0-based execution index within its registered stack."""

_LAST_PLANNER: weakref.ref[_SkipPlanner] | None = None
"""Weak reference to the most recently registered skip planner for :func:`counts`."""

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

_COUNTS = {"offloaded": 0, "replayed": 0, "skipped_replays": 0, "torch_checkpoint": 0}

_TORCH_ONLY = frozenset({"context_fn", "determinism_check", "debug"})
"""Arguments only torch's non-reentrant checkpoint takes."""

_LARGE_GPU_BYTES = 20 * 1024**3
"""Threshold distinguishing 24 GB+ GPUs (e.g. RTX 3090 reports ~23.7 GiB) from <24 GB cards."""

_MARGIN_LARGE_BYTES = 2 * 1024**3
"""Hard VRAM safety margin (2.0 GiB) reserved on >=24 GB cards."""

_MARGIN_SMALL_BYTES = 1 * 1024**3
"""Hard VRAM safety margin (1.0 GiB) reserved on <24 GB consumer cards."""

_BUDGET_FRACTION = 0.65
"""Conservative fraction of post-margin VRAM headroom allocated to kept layer activations."""

_LAYER_SAFETY_MULTIPLIER = 1.5
"""Conservative multiplier on analytical and measured per-layer saved activation bytes."""

_PERIODIC_CHECK_INTERVAL = 32
"""How often (in micro-batches) layer 0 re-checks live CUDA driver free memory on steady shapes."""


def resolve_skip_setting(value: Any = "auto") -> tuple[str, int, str | None]:
    """Parse ``ACTUATOR_GC_KEEP_LAYERS`` (taking precedence when set) or
    ``engine_args.checkpoint_skip_layers`` into ``(mode, fixed_k, why_off)``.

    ``mode`` is ``"auto"``, ``"fixed"`` (``fixed_k > 0``, or ``-1`` for all layers), or ``"off"``.
    """
    env_raw = os.environ.get("ACTUATOR_GC_KEEP_LAYERS")
    if env_raw is not None and env_raw.strip() != "":
        cleaned = env_raw.strip()
        lower = cleaned.lower()
        if lower in ("0", "false", "off", "no", "none"):
            return "off", 0, f"disabled by ACTUATOR_GC_KEEP_LAYERS={cleaned!r}"
        if lower in ("auto", "true", "on", "yes"):
            return "auto", 0, None
        if lower in ("max", "all"):
            return "fixed", -1, None
        try:
            parsed = int(cleaned)
        except ValueError:
            return "off", 0, f"invalid ACTUATOR_GC_KEEP_LAYERS={cleaned!r}"
        if parsed <= 0:
            return "off", 0, f"disabled by ACTUATOR_GC_KEEP_LAYERS={cleaned!r}"
        return "fixed", parsed, None

    if value is None:
        return "auto", 0, None
    if isinstance(value, bool):
        if value:
            return "auto", 0, None
        return "off", 0, "disabled by engine_args.checkpoint_skip_layers=false"
    if isinstance(value, int):
        if value <= 0:
            return "off", 0, f"disabled by engine_args.checkpoint_skip_layers={value}"
        return "fixed", value, None
    if isinstance(value, str):
        cleaned = value.strip()
        lower = cleaned.lower()
        if lower in ("auto", "true", "on", "yes"):
            return "auto", 0, None
        if lower in ("max", "all"):
            return "fixed", -1, None
        if lower in ("0", "false", "off", "no", "none"):
            return "off", 0, f"disabled by engine_args.checkpoint_skip_layers={cleaned!r}"
        try:
            parsed = int(cleaned)
        except ValueError:
            return "off", 0, f"invalid engine_args.checkpoint_skip_layers={cleaned!r}"
        if parsed <= 0:
            return "off", 0, f"disabled by engine_args.checkpoint_skip_layers={cleaned!r}"
        return "fixed", parsed, None
    return "off", 0, f"invalid engine_args.checkpoint_skip_layers={value!r}"


def _text_config_of(model_or_config: Any) -> Any:
    if model_or_config is None:
        return None
    if hasattr(model_or_config, "get_base_model") and callable(model_or_config.get_base_model):
        try:
            model_or_config = model_or_config.get_base_model()
        except Exception:  # noqa: BLE001
            pass
    config = getattr(model_or_config, "config", model_or_config)
    if hasattr(config, "get_text_config") and callable(config.get_text_config):
        try:
            return config.get_text_config()
        except Exception:  # noqa: BLE001
            return config
    return config


def _infer_hidden_from_layers(layers: list[Any] | None) -> int | None:
    if not layers:
        return None
    for module in layers[0].modules():
        in_features = getattr(module, "in_features", None)
        if isinstance(in_features, int) and in_features > 0:
            return in_features
    return None


def estimate_layer_bytes_per_token(
    model_or_config: Any,
    layers: list[Any] | None = None,
    *,
    dtype_bytes: int = 2,
    is_eager_attention: bool | None = None,
) -> tuple[float, int, bool]:
    """Conservative analytical estimate of saved activation bytes per token for one decoder layer.

    Returns ``(bytes_per_token, num_attention_heads, is_eager_attention)``, already scaled by
    :data:`_LAYER_SAFETY_MULTIPLIER` (1.5x). Includes hidden-width norm/residual saves, attention
    Q/K/V/O projections + LSE, and gated MLP (dense or MoE) saved tensors.
    """
    cfg = _text_config_of(model_or_config)
    hidden = (
        getattr(cfg, "hidden_size", None)
        or getattr(cfg, "n_embd", None)
        or getattr(cfg, "d_model", None)
        or _infer_hidden_from_layers(layers)
        or 2048
    )
    hidden = max(1, int(hidden))

    num_heads = getattr(cfg, "num_attention_heads", None) or getattr(cfg, "n_head", None) or 1
    num_heads = max(1, int(num_heads))
    num_kv_heads = getattr(cfg, "num_key_value_heads", None) or num_heads
    num_kv_heads = max(1, int(num_kv_heads))
    head_dim = getattr(cfg, "head_dim", None) or max(1, hidden // num_heads)
    head_dim = max(1, int(head_dim))

    moe_experts = (
        getattr(cfg, "num_local_experts", None)
        or getattr(cfg, "num_experts", None)
        or getattr(cfg, "n_routed_experts", None)
        or 0
    )
    if moe_experts and int(moe_experts) > 1:
        moe_inter = (
            getattr(cfg, "moe_intermediate_size", None)
            or getattr(cfg, "intermediate_size", None)
            or hidden * 4
        )
        top_k = getattr(cfg, "num_experts_per_tok", None) or getattr(cfg, "top_k", None) or 1
        shared_inter = getattr(cfg, "shared_expert_intermediate_size", None) or 0
        inter = int(moe_inter) * max(1, int(top_k)) + int(shared_inter)
    else:
        inter = (
            getattr(cfg, "intermediate_size", None)
            or getattr(cfg, "ffn_dim", None)
            or getattr(cfg, "n_inner", None)
            or hidden * 4
        )
        inter = max(1, int(inter))

    if is_eager_attention is None:
        raw_cfg = getattr(model_or_config, "config", model_or_config)
        impl = getattr(cfg, "_attn_implementation", None) or getattr(
            raw_cfg, "_attn_implementation", None
        )
        if isinstance(impl, str):
            low = impl.lower()
            is_eager_attention = low == "eager" or not any(
                key in low for key in ("sdpa", "flash", "flex", "actuator")
            )
        else:
            is_eager_attention = False

    # Saved tensors per layer per token:
    # - Norms / residual / attention & MLP inputs / compiler temporaries: ~6 * H
    # - Attention Q/K/V/O (plus optional QK-norm headroom): (3 * n_q + 2 * n_kv) * d_h + LSE (n_q * 4B)
    # - Gated MLP saved activations (gate + up + unfused/activation headroom): 3 * I
    linear_elems = 6 * hidden + (3 * num_heads + 2 * num_kv_heads) * head_dim + 3 * inter
    per_token = (linear_elems * max(1, int(dtype_bytes)) + num_heads * 4) * _LAYER_SAFETY_MULTIPLIER
    return float(per_token), num_heads, bool(is_eager_attention)


def compute_skip_budget_and_k(
    usable_bytes: int,
    total_bytes: int,
    per_layer_bytes: float,
    total_layers: int,
    *,
    transient_peak_bytes: int = 0,
    optimizer_reserve_bytes: int = 0,
    cap_k: int | None = None,
) -> tuple[int, int, int]:
    """Compute ``(budget_bytes, reserve_bytes, kept_layers)`` conservatively from VRAM and layer cost."""
    margin = _MARGIN_LARGE_BYTES if total_bytes >= _LARGE_GPU_BYTES else _MARGIN_SMALL_BYTES
    reserve_bytes = (
        margin + max(0, int(transient_peak_bytes)) + max(0, int(optimizer_reserve_bytes))
    )
    headroom = max(0, int(usable_bytes) - reserve_bytes)
    budget_bytes = int(headroom * _BUDGET_FRACTION)
    if total_layers <= 0 or per_layer_bytes <= 0 or budget_bytes <= 0:
        return budget_bytes, reserve_bytes, 0
    kept = min(total_layers, int(budget_bytes // per_layer_bytes))
    if cap_k is not None:
        kept = min(kept, max(0, int(cap_k)))
    return budget_bytes, reserve_bytes, kept


def _extract_hidden_states(args: tuple[Any, ...], function: Any) -> torch.Tensor | None:
    if args and isinstance(args[0], torch.Tensor):
        return args[0]
    keywords = getattr(function, "keywords", None)
    if isinstance(keywords, dict):
        hidden = keywords.get("hidden_states")
        if isinstance(hidden, torch.Tensor):
            return hidden
    for arg in args:
        if isinstance(arg, torch.Tensor):
            return arg
    return None


def _token_shape(hidden: torch.Tensor | None) -> tuple[int, int, int, int]:
    """Return ``(tokens, seq_len, batch, dtype_bytes)`` for ``hidden``."""
    if hidden is None:
        return 1, 1, 1, 2
    dtype_bytes = max(1, int(hidden.element_size()))
    if hidden.dim() >= 3:
        batch = math.prod(int(d) for d in hidden.shape[:-2])
        seq_len = int(hidden.shape[-2])
        return max(1, batch * seq_len), max(1, seq_len), max(1, batch), dtype_bytes
    if hidden.dim() == 2:
        seq_len = int(hidden.shape[0])
        return max(1, seq_len), max(1, seq_len), 1, dtype_bytes
    return max(1, int(hidden.numel())), 1, 1, dtype_bytes


def _effective_world_size(world_size: int) -> int:
    env_ws = 1
    try:
        env_ws = max(1, int(os.environ.get("WORLD_SIZE", "1") or "1"))
    except ValueError:
        env_ws = 1
    dist_ws = 1
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        try:
            dist_ws = max(1, int(torch.distributed.get_world_size()))
        except Exception:  # noqa: BLE001
            dist_ws = 1
    return max(1, int(world_size or 1), env_ws, dist_ws)


def _is_sharded_launch() -> str | None:
    try:
        from actuator.adapters.trl.appliance import launch_engine

        return launch_engine()
    except Exception:  # noqa: BLE001
        return None


def _cuda_usable_and_total(device: torch.device) -> tuple[int, int]:
    """Bytes this process can allocate on ``device`` (free + unused PyTorch cache) and total."""
    free_drv, total = torch.cuda.mem_get_info(device)
    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    usable = int(free_drv) + max(0, int(reserved) - int(allocated))
    get_frac = getattr(torch.cuda, "get_per_process_memory_fraction", None)
    if callable(get_frac):
        try:
            frac = float(get_frac(device))
        except Exception:  # noqa: BLE001
            frac = 1.0
        if 0.0 < frac < 1.0:
            usable = min(usable, int(total * frac) - int(allocated))
    return max(0, usable), int(total)


def _trainable_numel_on(model: Any, layers: list[Any]) -> int:
    seen: set[int] = set()
    total = 0
    sources = (model,) if model is not None and hasattr(model, "parameters") else tuple(layers)
    for src in sources:
        for param in src.parameters():
            pid = id(param)
            if pid not in seen and param.requires_grad:
                seen.add(pid)
                total += int(param.numel())
    return total


class _SkipPlanner:
    """Adaptive activation-checkpointing skip planner bound to one registered decoder layer stack.

    Keeps the **last ``k`` decoder layers** (indices ``N - k .. N - 1``) un-checkpointed so their
    saved activations are freed first during backward — before any checkpointed layer replays —
    minimizing peak simultaneous VRAM lifetime.

    In ``"auto"`` mode, micro-batch 1 runs normal :class:`OffloadedCheckpoint` to measure the
    step's transient workspace peak and empirical per-layer activation delta. Before micro-batch 2
    starts, it calibrates ``k`` conservatively against live free VRAM, and on every subsequent
    forward checks the incoming token count and live VRAM reserve so variable-length spikes fall
    back to :class:`OffloadedCheckpoint` cleanly with zero OOM and zero recompilation.
    """

    def __init__(
        self,
        layers: list[Any],
        *,
        model: Any = None,
        skip_layers: Any = "auto",
        world_size: int = 1,
        vllm_colocate: bool = False,
        max_seq_len: int | None = None,
        mem_info_fn: Callable[[Any], tuple[int, int]] | None = None,
        allow_non_cuda: bool = False,
    ) -> None:
        self.total_layers = len(layers)
        self.max_seq_len = int(max_seq_len) if max_seq_len and int(max_seq_len) > 0 else None
        self._mem_info_fn = mem_info_fn
        self._allow_non_cuda = bool(allow_non_cuda)
        self._device_type = self._detect_device_type(layers)
        self._trainable_numel = _trainable_numel_on(model, layers)
        self._base_dtype_bytes = 2
        self._bytes_per_token, self._num_heads, self._is_eager = estimate_layer_bytes_per_token(
            model, layers, dtype_bytes=self._base_dtype_bytes
        )

        # Runtime telemetry & calibration state.
        self.mode: str = "off"
        self.why_off: str | None = None
        self.kept_layers: int = 0
        self.skipped_replays: int = 0
        self.budget_bytes: int = 0
        self.dynamic_fallbacks: int = 0
        # Shared live telemetry dict mutated in-place (mirrors compile.py ``running``) so both
        # ``trainer.actuator_fast_path`` and ``readback.py`` reflect calibrated runtime values.
        self._telemetry: dict[str, Any] = {
            "kept_layers": 0,
            "total_layers": int(self.total_layers),
            "skipped_replays": 0,
            "budget_mib": 0.0,
            "why_off": None,
            "mode": "off",
            "dynamic_fallbacks": 0,
        }

        self._cap_k: int | None = None
        self._current_keep_from: int = self.total_layers
        self._calibrated: bool = False
        self._warmup_started: bool = False
        self._warmup_backward_seen: bool = False
        self._warmup_start_allocated: int = 0
        self._warmup_tokens: int = 0
        self._warmup_seq_len: int = 0
        self._warmup_batch: int = 1
        self._warmup_dtype_bytes: int = 2
        self._measured_replay_bytes: int = 0
        self._measured_replay_tokens: int = 0
        self._measured_replay_seq_len: int = 0
        self._transient_peak_bytes: int = 0
        self._optimizer_reserve_bytes: int = self._trainable_numel * 12
        self._reserve_bytes: int = _MARGIN_SMALL_BYTES
        self._calibrated_tokens: int = 0
        self._calibrated_seq_len: int = 0
        self._calibrated_per_layer_bytes: float = 0.0
        self._safe_allocated_watermark: int = 0
        self._forward_count: int = 0
        self._approved_kept_layers: int = 0

        mode, fixed_k, why_off = resolve_skip_setting(skip_layers)
        if mode == "off":
            self.why_off = why_off
            self._sync_telemetry()
            return

        # Automatic safe opt-outs (always force kept_layers = 0).
        eff_ws = _effective_world_size(world_size)
        if eff_ws > 1:
            self.why_off = f"distributed training (world_size={eff_ws})"
            self._sync_telemetry()
            return
        sharded = _is_sharded_launch()
        if sharded is not None:
            self.why_off = f"sharded launch ({sharded})"
            self._sync_telemetry()
            return
        if vllm_colocate:
            self.why_off = "vllm_mode=colocate shares GPU VRAM with vLLM KV cache"
            self._sync_telemetry()
            return
        if uses_kv_sharing(layers) or (model is not None and uses_kv_sharing(model)):
            self.why_off = "cross-layer KV sharing"
            self._sync_telemetry()
            return
        if self._device_type != "cuda" and self._mem_info_fn is None and not self._allow_non_cuda:
            self.why_off = f"non-CUDA device ({self._device_type})"
            self._sync_telemetry()
            return

        self.mode = mode
        if mode == "fixed":
            target = self.total_layers if fixed_k < 0 else min(self.total_layers, fixed_k)
            self._cap_k = target
            self.kept_layers = target
            self._approved_kept_layers = target
            self._current_keep_from = self.total_layers - target
            self._calibrated = True
            if self._device_type == "cuda" or self._mem_info_fn is not None:
                device = self._first_cuda_device(layers)
                try:
                    usable, total = self._query_memory(device)
                    margin = (
                        _MARGIN_LARGE_BYTES if total >= _LARGE_GPU_BYTES else _MARGIN_SMALL_BYTES
                    )
                    self._reserve_bytes = margin
                    self.budget_bytes = max(0, int((usable - margin) * _BUDGET_FRACTION))
                except Exception:  # noqa: BLE001
                    pass
        self._sync_telemetry()

    def _sync_telemetry(self) -> None:
        """Mutate the shared telemetry dict in-place so live readers never observe stale snapshots."""
        t = self._telemetry
        t["kept_layers"] = int(self.kept_layers)
        t["total_layers"] = int(self.total_layers)
        t["skipped_replays"] = int(self.skipped_replays)
        t["budget_mib"] = round(self.budget_bytes / (1024**2), 1)
        t["why_off"] = self.why_off
        t["mode"] = self.mode
        t["dynamic_fallbacks"] = int(self.dynamic_fallbacks)

    def in_warmup(self) -> bool:
        """Whether this auto planner is currently running its 1-microbatch warmup calibration."""
        return self.mode == "auto" and self._warmup_started and not self._calibrated

    @staticmethod
    def _detect_device_type(layers: list[Any]) -> str:
        for layer in layers:
            param = next(layer.parameters(), None)
            if param is not None:
                return param.device.type
            buf = next(layer.buffers(), None)
            if buf is not None:
                return buf.device.type
        return "cuda" if torch.cuda.is_available() else "cpu"

    @staticmethod
    def _first_cuda_device(layers: list[Any]) -> torch.device:
        for layer in layers:
            param = next(layer.parameters(), None)
            if param is not None and param.is_cuda:
                return param.device
        return torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")

    def _query_memory(self, device: torch.device) -> tuple[int, int]:
        if self._mem_info_fn is not None:
            usable, total = self._mem_info_fn(device)
            return max(0, int(usable)), max(0, int(total))
        return _cuda_usable_and_total(device)

    def estimate_layer_bytes(
        self, tokens: int, seq_len: int, batch: int, dtype_bytes: int
    ) -> float:
        """Conservative per-layer saved activation bytes combining analytical formula & replay probe."""
        scale_dtype = max(1, dtype_bytes) / float(self._base_dtype_bytes)
        analytical = self._bytes_per_token * scale_dtype * max(1, tokens)
        if self._is_eager:
            analytical += (
                2.0
                * max(1, batch)
                * self._num_heads
                * max(1, seq_len)
                * max(1, seq_len)
                * max(1, dtype_bytes)
                * _LAYER_SAFETY_MULTIPLIER
            )
        empirical = 0.0
        if self._measured_replay_bytes > 0 and self._measured_replay_tokens > 0:
            ratio = max(1, tokens) / float(self._measured_replay_tokens)
            if self._is_eager and self._measured_replay_seq_len > 0:
                ratio *= max(1.0, seq_len / float(self._measured_replay_seq_len))
            empirical = self._measured_replay_bytes * ratio * _LAYER_SAFETY_MULTIPLIER
        return max(analytical, empirical)

    def needs_replay_measurement(self) -> bool:
        return self.mode == "auto" and not self._calibrated and self._warmup_started

    def record_replay_bytes(self, delta_bytes: int, tokens: int = 0, seq_len: int = 0) -> None:
        self._warmup_backward_seen = True
        if delta_bytes > self._measured_replay_bytes:
            self._measured_replay_bytes = int(delta_bytes)
            self._measured_replay_tokens = max(1, int(tokens or self._warmup_tokens or 1))
            self._measured_replay_seq_len = max(1, int(seq_len or self._warmup_seq_len or 1))

    def mark_warmup_backward_seen(self) -> None:
        self._warmup_backward_seen = True

    def _begin_forward(self, hidden: torch.Tensor | None) -> None:
        tokens, seq_len, batch, dtype_bytes = _token_shape(hidden)
        device = hidden.device if hidden is not None else torch.device("cpu")
        is_cuda_real = hidden is not None and hidden.is_cuda and self._mem_info_fn is None

        if self.mode == "off":
            self._current_keep_from = self.total_layers
            return

        if self.mode == "fixed":
            k_eff = self.kept_layers
            if is_cuda_real or self._mem_info_fn is not None:
                usable, total = self._query_memory(device)
                margin = _MARGIN_LARGE_BYTES if total >= _LARGE_GPU_BYTES else _MARGIN_SMALL_BYTES
                if usable < margin:
                    k_eff = 0
                    self.dynamic_fallbacks += 1
                    self._sync_telemetry()
            self._current_keep_from = self.total_layers - k_eff
            return

        # mode == "auto"
        if not self._warmup_started:
            self._warmup_started = True
            self._warmup_tokens = tokens
            self._warmup_seq_len = seq_len
            self._warmup_batch = batch
            self._warmup_dtype_bytes = dtype_bytes
            if is_cuda_real:
                torch.cuda.reset_peak_memory_stats(device)
                self._warmup_start_allocated = int(torch.cuda.memory_allocated(device))
            self._current_keep_from = self.total_layers
            return

        if not self._calibrated:
            if not self._warmup_backward_seen:
                # Stay fully checkpointed until at least one warmup backward has completed.
                self._current_keep_from = self.total_layers
                return
            self._calibrate(device, tokens, seq_len, batch, dtype_bytes, is_cuda_real)
            return

        # Calibrated steady-state forward with dynamic token-spike & live VRAM guard.
        self._forward_count += 1
        spike = (tokens > self._calibrated_tokens) or (
            self._is_eager and seq_len > self._calibrated_seq_len
        )
        need_mem_check = spike or (self._mem_info_fn is not None) or (
            self._forward_count % _PERIODIC_CHECK_INTERVAL == 0
        )
        if not need_mem_check and is_cuda_real:
            if int(torch.cuda.memory_allocated(device)) > self._safe_allocated_watermark:
                need_mem_check = True

        if not need_mem_check:
            self._current_keep_from = self.total_layers - self._approved_kept_layers
            return

        usable, total = self._query_memory(device)
        # Always refresh steady-state approved count from the fresh live memory reading
        # (even on a token spike) so unchecked normal forwards never reuse a stale count.
        prev_approved = self._approved_kept_layers
        if usable < self._reserve_bytes:
            k_live = 0
            live_budget = 0
        else:
            est_now = self._calibrated_per_layer_bytes or self.estimate_layer_bytes(
                tokens, seq_len, batch, dtype_bytes
            )
            live_budget, _, k_live = compute_skip_budget_and_k(
                usable,
                total,
                est_now,
                self.total_layers,
                transient_peak_bytes=self._transient_peak_bytes,
                optimizer_reserve_bytes=self._optimizer_reserve_bytes,
                cap_k=self.kept_layers,
            )
        self._approved_kept_layers = k_live
        if k_live < prev_approved:
            self.budget_bytes = min(self.budget_bytes, live_budget)

        if spike:
            scale = tokens / float(max(1, self._warmup_tokens))
            spike_transient = int(self._transient_peak_bytes * max(1.0, scale))
            est_spike = self.estimate_layer_bytes(tokens, seq_len, batch, dtype_bytes)
            _, spike_reserve, k_eff = compute_skip_budget_and_k(
                usable,
                total,
                est_spike,
                self.total_layers,
                transient_peak_bytes=spike_transient,
                optimizer_reserve_bytes=self._optimizer_reserve_bytes,
                cap_k=self._cap_k,
            )
            if usable < spike_reserve:
                k_eff = 0
            if k_eff < prev_approved or k_live < prev_approved:
                self.dynamic_fallbacks += 1
            self._sync_telemetry()
            self._current_keep_from = self.total_layers - k_eff
            return

        if k_live < prev_approved:
            self.dynamic_fallbacks += 1
        self._sync_telemetry()
        self._current_keep_from = self.total_layers - k_live

    def _calibrate(
        self,
        device: torch.device,
        tokens: int,
        seq_len: int,
        batch: int,
        dtype_bytes: int,
        is_cuda_real: bool,
    ) -> None:
        usable, total = self._query_memory(device)
        if is_cuda_real:
            steady = int(torch.cuda.memory_allocated(device))
            peak = int(torch.cuda.max_memory_allocated(device))
            self._transient_peak_bytes = max(0, peak - steady)
            # If AdamW states (2 * 4B/param) were already allocated during step 1, only reserve
            # the 4B/param foreach temporary buffer; otherwise reserve full 12B/param.
            if self._trainable_numel > 0 and (
                steady - self._warmup_start_allocated >= self._trainable_numel * 8
            ):
                self._optimizer_reserve_bytes = self._trainable_numel * 4
            else:
                self._optimizer_reserve_bytes = self._trainable_numel * 12
            self._safe_allocated_watermark = steady + max(
                256 * 1024**2, self._optimizer_reserve_bytes
            )
        else:
            self._transient_peak_bytes = 0
            self._optimizer_reserve_bytes = self._trainable_numel * 12

        calib_tokens = max(self._warmup_tokens, tokens)
        calib_seq = max(self._warmup_seq_len, seq_len)
        calib_batch = max(self._warmup_batch, batch)
        calib_dtype = max(self._warmup_dtype_bytes, dtype_bytes)
        if is_cuda_real and self._warmup_tokens > 0 and calib_tokens > self._warmup_tokens:
            self._transient_peak_bytes = int(
                self._transient_peak_bytes * (calib_tokens / float(self._warmup_tokens))
            )

        est_layer = self.estimate_layer_bytes(calib_tokens, calib_seq, calib_batch, calib_dtype)
        budget, reserve, kept = compute_skip_budget_and_k(
            usable,
            total,
            est_layer,
            self.total_layers,
            transient_peak_bytes=self._transient_peak_bytes,
            optimizer_reserve_bytes=self._optimizer_reserve_bytes,
            cap_k=self._cap_k,
        )
        self.budget_bytes = budget
        self._reserve_bytes = reserve
        self.kept_layers = kept
        self._approved_kept_layers = kept
        self._calibrated_tokens = calib_tokens
        self._calibrated_seq_len = calib_seq
        self._calibrated_per_layer_bytes = est_layer
        self._calibrated = True
        self._current_keep_from = self.total_layers - kept
        if kept == 0 and self.why_off is None:
            self.why_off = (
                f"insufficient free VRAM headroom (budget={budget / 1024**2:.1f} MiB, "
                f"per_layer_est={est_layer / 1024**2:.1f} MiB)"
            )
        self._sync_telemetry()

    def should_skip(self, layer: Any, args: tuple[Any, ...], function: Any) -> bool:
        if self.mode == "off":
            return False
        idx = _LAYER_INDEX.get(layer)
        if idx is None:
            return False
        if idx == 0:
            self._begin_forward(_extract_hidden_states(args, function))
        if idx >= self._current_keep_from:
            self.skipped_replays += 1
            self._telemetry["skipped_replays"] = int(self.skipped_replays)
            return True
        return False

    def live_summary(self) -> dict[str, Any]:
        """Return the shared telemetry dict mutated in-place as calibration and training advance."""
        self._sync_telemetry()
        return self._telemetry

    def summary(self) -> dict[str, Any]:
        self._sync_telemetry()
        return dict(self._telemetry)


def _find_planner(model_or_layers: Any = None) -> _SkipPlanner | None:
    if model_or_layers is None:
        return _LAST_PLANNER() if _LAST_PLANNER is not None else None
    planner: _SkipPlanner | None = None
    if isinstance(model_or_layers, (list, tuple)):
        for layer in model_or_layers:
            planner = _PLANNERS.get(layer)
            if planner is not None:
                break
    elif hasattr(model_or_layers, "modules"):
        for mod in model_or_layers.modules():
            planner = _PLANNERS.get(mod)
            if planner is not None:
                break
    return planner


def live_summary_for(model_or_layers: Any = None) -> dict[str, Any] | None:
    """Return the live in-place telemetry dict for ``model_or_layers``, or ``None`` if unregistered."""
    planner = _find_planner(model_or_layers)
    return planner.live_summary() if planner is not None else None


def in_warmup(layer: Any) -> bool:
    """Whether ``layer`` belongs to an auto checkpoint-skip stack currently in its 1-microbatch
    warmup calibration pass (before ``kept_layers`` is resolved for micro-batch 2)."""
    planner = _PLANNERS.get(layer)
    return planner is not None and planner.in_warmup()


def summary_for(model_or_layers: Any = None) -> dict[str, Any]:
    """Return the adaptive checkpoint-skip telemetry summary for ``model_or_layers``, or for the
    most recently registered stack when ``model_or_layers`` is ``None``."""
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
    """Calls since the process started plus current adaptive checkpoint-skip telemetry."""
    info = summary_for()
    return {
        **_COUNTS,
        "kept_layers": info["kept_layers"],
        "total_layers": info["total_layers"],
        "budget_mib": info["budget_mib"],
        "why_off": info["why_off"],
    }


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
    """Run ``layers``, one model's decoder layers in their execution order, through this checkpoint
    wherever transformers checkpoints them, skipping registration if the layers use cross-layer KV
    sharing. Also attaches an adaptive activation-checkpointing skip planner (:class:`_SkipPlanner`)
    to the registered stack."""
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
    """Remove any prior offloaded-checkpoint registration for ``layers`` (used when a reused model
    stands aside for explicit non-reentrant ``gradient_checkpointing_kwargs``)."""
    for layer in layers:
        _LAYERS.discard(layer)
        _LAST.discard(layer)
        _PLANNERS.pop(layer, None)
        _LAYER_INDEX.pop(layer, None)


def install(layers: list[Any] | None = None, model: Any = None) -> None:
    """Put :func:`checkpoint` under the name transformers builds its checkpoint function from, once
    per process, and rebind any already-enabled checkpoint wrapper on ``layers`` and ``model``."""
    from transformers import modeling_utils

    if modeling_utils.checkpoint is not checkpoint:
        _REPLACED[:] = [modeling_utils.checkpoint]
        modeling_utils.checkpoint = checkpoint
    if _REPLACED:
        orig = _REPLACED[0]
        seen: set[int] = set()
        targets: list[Any] = []
        if layers:
            for layer in layers:
                if id(layer) not in seen:
                    seen.add(id(layer))
                    targets.append(layer)
        if model is not None and hasattr(model, "modules"):
            for mod in model.modules():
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
    """The layer the backward of :class:`OffloadedCheckpoint` is running again now, or ``None``."""
    return getattr(_STATE, "layer", None)


def forwarding() -> bool:
    """Whether a forward of :class:`OffloadedCheckpoint` (or streamed checkpoint) is running."""
    return _FORWARDING


@contextmanager
def forwarding_scope() -> Iterator[None]:
    """Mark the current dynamic scope as a checkpoint no-grad forward pass."""
    global _FORWARDING
    previous, _FORWARDING = _FORWARDING, True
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
    """transformers' checkpoint of one layer call (the module documentation): ``function`` is the
    layer's ``__call__`` with its keyword arguments bound (transformers <= 5.20), a compiled
    layer's region bound to the layer (``compile._Regions.forward_for``), or transformers 5.23+'s
    ``partial(forward, self, **kwargs)`` when ``compile_layers`` is off. Supports both bound-method
    ``function.func.__self__`` and unbound ``partial(forward, self, ...)`` where ``self`` sits at
    ``function.args[0]`` so :class:`OffloadedCheckpoint` and ``checkpoint_skip`` operate
    independently of ``compile_layers``."""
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
                planner = _PLANNERS.get(ctx.layer)
                measure = planner is not None and planner.needs_replay_measurement()
                measure_dev: torch.device | None = None
                mem_before = 0
                replay_tokens = replay_seq = 0
                if measure:
                    first_t = detached[0] if detached and isinstance(detached[0], torch.Tensor) else None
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


HostOffload = _Host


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


# ---------------------------------------------------------------------------
# Forward-Scoped Activation CPU Offloading (saved_tensors_hooks)
# ---------------------------------------------------------------------------

DEFAULT_CPU_OFFLOAD_MIN_BYTES: int = 8 * 1024 * 1024
"""Default minimum saved-tensor size (8 MiB) offloaded to pinned host memory by
:func:`cpu_offload_activations_hooks` (targets layer-boundary activations while skipping tiny
scalars, masks, and metadata)."""

_CPU_OFFLOAD_SENTINEL = object()
_CPU_OFFLOAD_STATE_ATTR = "_actuator_cpu_offload_activations_state"
_CPU_OFFLOAD_DEPTH = threading.local()


def cpu_offload_activations_hooks(
    *,
    min_bytes: int = DEFAULT_CPU_OFFLOAD_MIN_BYTES,
    pin_memory: bool = True,
    stats: dict[str, int] | None = None,
) -> Any:
    """Return a ``torch.autograd.graph.saved_tensors_hooks`` context manager that offloads
    large non-parameter CUDA saved tensors (``>= min_bytes``) to pinned host memory.

    Copies execute on the current CUDA stream (matching ``torch.autograd.graph.save_on_cpu``)
    so there is no cross-stream view/lifetime race; falls back to pageable CPU RAM if host
    pinning is unavailable. Scope strictly around model forward so recomputed inner activations
    during non-reentrant checkpoint backward stay on GPU and optimizer steps are never hooked.
    """
    threshold = max(1, int(min_bytes))
    want_pin = bool(pin_memory)

    def _pack(tensor: Any) -> Any:
        # Require exact torch.Tensor (never torch.nn.Parameter, FSDP2 DTensor, or torchao tensor
        # subclasses) so subclass metadata is never stripped into plain CPU tensors.
        if (
            type(tensor) is not torch.Tensor
            or not tensor.is_cuda
            or tensor.is_sparse
            or (tensor._base is not None and type(tensor._base) is not torch.Tensor)
            or int(tensor.nbytes) < threshold
        ):
            # Return a detached handle per PyTorch's saved_tensors_hooks contract so pass-through
            # tensors never form autograd reference cycles that leak graphs on aborted forwards.
            return tensor.detach() if isinstance(tensor, torch.Tensor) else tensor
        is_pinned = want_pin
        if is_pinned:
            try:
                host_buf = torch.empty(
                    tensor.shape,
                    dtype=tensor.dtype,
                    layout=tensor.layout,
                    device="cpu",
                    pin_memory=True,
                )
            except RuntimeError:
                is_pinned = False
                host_buf = torch.empty(
                    tensor.shape,
                    dtype=tensor.dtype,
                    layout=tensor.layout,
                    device="cpu",
                    pin_memory=False,
                )
        else:
            host_buf = torch.empty(
                tensor.shape,
                dtype=tensor.dtype,
                layout=tensor.layout,
                device="cpu",
                pin_memory=False,
            )
        host_buf.copy_(tensor, non_blocking=is_pinned)
        if stats is not None:
            stats["offloaded_tensors"] = stats.get("offloaded_tensors", 0) + 1
            stats["offloaded_bytes"] = stats.get("offloaded_bytes", 0) + int(tensor.nbytes)
        return (_CPU_OFFLOAD_SENTINEL, tensor.device, host_buf, is_pinned)

    def _unpack(packed: Any) -> Any:
        if (
            isinstance(packed, tuple)
            and len(packed) == 4
            and packed[0] is _CPU_OFFLOAD_SENTINEL
        ):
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
    """Wrap ``model.forward`` so :func:`cpu_offload_activations_hooks` wraps ONLY training forward.

    Enforces the non-reentrant checkpointing contract at runtime: refuses explicit
    ``gradient_checkpointing_kwargs={"use_reentrant": True}`` with
    :class:`~actuator.errors.ActuatorRefusal`. Idempotent across repeated calls.
    """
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
