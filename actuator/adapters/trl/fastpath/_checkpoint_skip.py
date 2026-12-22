"""Adaptive activation-checkpoint skip planner and VRAM budget estimation."""

from __future__ import annotations

import math
import os
import weakref
from collections.abc import Callable
from typing import Any

import torch

_LARGE_GPU_BYTES = 20 * 1024**3
_MARGIN_LARGE_BYTES = 2 * 1024**3
_MARGIN_SMALL_BYTES = 1 * 1024**3
_BUDGET_FRACTION = 0.65
_LAYER_SAFETY_MULTIPLIER = 1.5
_PERIODIC_CHECK_INTERVAL = 32


def _parse_skip_str(raw: str, label: str) -> tuple[str, int, str | None]:
    cleaned = raw.strip()
    lower = cleaned.lower()
    if lower in ("0", "false", "off", "no", "none"):
        return "off", 0, f"disabled by {label}={cleaned!r}"
    if lower in ("auto", "true", "on", "yes"):
        return "auto", 0, None
    if lower in ("max", "all"):
        return "fixed", -1, None
    try:
        parsed = int(cleaned)
    except ValueError:
        return "off", 0, f"invalid {label}={cleaned!r}"
    if parsed <= 0:
        return "off", 0, f"disabled by {label}={cleaned!r}"
    return "fixed", parsed, None


def resolve_skip_setting(value: Any = "auto") -> tuple[str, int, str | None]:
    """Parse ``ACTUATOR_GC_KEEP_LAYERS`` or ``engine_args.checkpoint_skip_layers``."""
    env_raw = os.environ.get("ACTUATOR_GC_KEEP_LAYERS")
    if env_raw is not None and env_raw.strip() != "":
        return _parse_skip_str(env_raw, "ACTUATOR_GC_KEEP_LAYERS")
    if value is None:
        return "auto", 0, None
    if isinstance(value, bool):
        return (
            ("auto", 0, None)
            if value
            else ("off", 0, "disabled by engine_args.checkpoint_skip_layers=false")
        )
    if isinstance(value, int):
        if value <= 0:
            return "off", 0, f"disabled by engine_args.checkpoint_skip_layers={value}"
        return "fixed", value, None
    if isinstance(value, str):
        return _parse_skip_str(value, "engine_args.checkpoint_skip_layers")
    return "off", 0, f"invalid engine_args.checkpoint_skip_layers={value!r}"


def _text_config_of(model_or_config: Any) -> Any:
    if model_or_config is None:
        return None
    if hasattr(model_or_config, "get_base_model") and callable(model_or_config.get_base_model):
        try:
            model_or_config = model_or_config.get_base_model()
        except (AttributeError, TypeError, RuntimeError):
            model_or_config = model_or_config
    config = getattr(model_or_config, "config", model_or_config)
    if hasattr(config, "get_text_config") and callable(config.get_text_config):
        try:
            return config.get_text_config()
        except (AttributeError, TypeError, RuntimeError):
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
    """Conservative analytical estimate of saved activation bytes per token for one decoder layer."""
    cfg = _text_config_of(model_or_config)
    hidden = max(
        1,
        int(
            getattr(cfg, "hidden_size", None)
            or getattr(cfg, "n_embd", None)
            or getattr(cfg, "d_model", None)
            or _infer_hidden_from_layers(layers)
            or 2048
        ),
    )
    num_heads = max(
        1, int(getattr(cfg, "num_attention_heads", None) or getattr(cfg, "n_head", None) or 1)
    )
    num_kv_heads = max(1, int(getattr(cfg, "num_key_value_heads", None) or num_heads))
    head_dim = max(1, int(getattr(cfg, "head_dim", None) or max(1, hidden // num_heads)))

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
        inter = max(
            1,
            int(
                getattr(cfg, "intermediate_size", None)
                or getattr(cfg, "ffn_dim", None)
                or getattr(cfg, "n_inner", None)
                or hidden * 4
            ),
        )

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
    if isinstance(keywords, dict) and isinstance(keywords.get("hidden_states"), torch.Tensor):
        return keywords["hidden_states"]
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
    try:
        env_ws = max(1, int(os.environ.get("WORLD_SIZE", "1") or "1"))
    except ValueError:
        env_ws = 1
    dist_ws = 1
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        try:
            dist_ws = max(1, int(torch.distributed.get_world_size()))
        except (RuntimeError, ValueError, OSError):
            dist_ws = 1
    return max(1, int(world_size or 1), env_ws, dist_ws)


def _is_sharded_launch() -> str | None:
    try:
        from actuator.adapters.trl.appliance import launch_engine

        return launch_engine()
    except (ImportError, AttributeError, RuntimeError):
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
        except (RuntimeError, TypeError, ValueError):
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


def uses_kv_sharing(model_or_layers: Any) -> bool:
    """Whether a model or list of decoder layers uses cross-layer KV sharing."""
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


class _SkipPlanner:
    """Adaptive activation-checkpointing skip planner keeping the last ``k`` layers un-checkpointed."""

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
        self._layer_index: weakref.WeakKeyDictionary[Any, int] = weakref.WeakKeyDictionary()
        for idx, layer in enumerate(layers):
            self._layer_index[layer] = idx
        self.max_seq_len = int(max_seq_len) if max_seq_len and int(max_seq_len) > 0 else None
        self._mem_info_fn = mem_info_fn
        self._allow_non_cuda = bool(allow_non_cuda)
        self._device_type = self._detect_device_type(layers)
        self._trainable_numel = _trainable_numel_on(model, layers)
        self._base_dtype_bytes = 2
        self._bytes_per_token, self._num_heads, self._is_eager = estimate_layer_bytes_per_token(
            model, layers, dtype_bytes=self._base_dtype_bytes
        )

        self.mode: str = "off"
        self.why_off: str | None = None
        self.kept_layers: int = 0
        self.skipped_replays: int = 0
        self.budget_bytes: int = 0
        self.dynamic_fallbacks: int = 0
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

        opt_out = self._check_opt_outs(layers, model, world_size, vllm_colocate)
        if opt_out is not None:
            self.why_off = opt_out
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
                except (RuntimeError, ValueError, OSError):
                    self.budget_bytes = 0
        self._sync_telemetry()

    def _check_opt_outs(
        self, layers: list[Any], model: Any, world_size: int, vllm_colocate: bool
    ) -> str | None:
        eff_ws = _effective_world_size(world_size)
        if eff_ws > 1:
            return f"distributed training (world_size={eff_ws})"
        sharded = _is_sharded_launch()
        if sharded is not None:
            return f"sharded launch ({sharded})"
        if vllm_colocate:
            return "vllm_mode=colocate shares GPU VRAM with vLLM KV cache"
        if uses_kv_sharing(layers) or (model is not None and uses_kv_sharing(model)):
            return "cross-layer KV sharing"
        if self._device_type != "cuda" and self._mem_info_fn is None and not self._allow_non_cuda:
            return f"non-CUDA device ({self._device_type})"
        return None

    def _sync_telemetry(self) -> None:
        t = self._telemetry
        t["kept_layers"] = int(self.kept_layers)
        t["total_layers"] = int(self.total_layers)
        t["skipped_replays"] = int(self.skipped_replays)
        t["budget_mib"] = round(self.budget_bytes / (1024**2), 1)
        t["why_off"] = self.why_off
        t["mode"] = self.mode
        t["dynamic_fallbacks"] = int(self.dynamic_fallbacks)

    def in_warmup(self) -> bool:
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
        return (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )

    def _query_memory(self, device: torch.device) -> tuple[int, int]:
        if self._mem_info_fn is not None:
            usable, total = self._mem_info_fn(device)
            return max(0, int(usable)), max(0, int(total))
        return _cuda_usable_and_total(device)

    def estimate_layer_bytes(
        self, tokens: int, seq_len: int, batch: int, dtype_bytes: int
    ) -> float:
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
                self._current_keep_from = self.total_layers
                return
            self._calibrate(device, tokens, seq_len, batch, dtype_bytes, is_cuda_real)
            return

        self._forward_count += 1
        spike = (tokens > self._calibrated_tokens) or (
            self._is_eager and seq_len > self._calibrated_seq_len
        )
        need_mem_check = (
            spike
            or (self._mem_info_fn is not None)
            or (self._forward_count % _PERIODIC_CHECK_INTERVAL == 0)
            or (
                is_cuda_real
                and int(torch.cuda.memory_allocated(device)) > self._safe_allocated_watermark
            )
        )
        if not need_mem_check:
            self._current_keep_from = self.total_layers - self._approved_kept_layers
            return

        usable, total = self._query_memory(device)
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
        idx = self._layer_index.get(layer)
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
        self._sync_telemetry()
        return self._telemetry

    def summary(self) -> dict[str, Any]:
        self._sync_telemetry()
        return dict(self._telemetry)
