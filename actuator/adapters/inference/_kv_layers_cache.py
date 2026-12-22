"""Multi-layer compressed KV cache mixin and native Transformers layer inspection helpers.

Pure stdlib at import time; ``torch`` is imported lazily inside methods that allocate tensors.
"""

from __future__ import annotations

import collections
from typing import Any

from actuator.adapters.inference._kv_quant import _coerce_int
from actuator.adapters.inference._kv_triton import _SharedDecodeWorkspace


def _extract_decoder_config(config: Any) -> Any:
    if config is None:
        return None
    getter = getattr(config, "get_text_config", None)
    if callable(getter):
        try:
            return getter(decoder=True)
        except TypeError:
            return getter()
    text_cfg = getattr(config, "text_config", None)
    return text_cfg if text_cfg is not None else config


def _unique_storage_bytes(tensors: list[Any]) -> int:
    seen: set[int] = set()
    total = 0
    for t in tensors:
        if t is None or not hasattr(t, "untyped_storage"):
            continue
        storage = t.untyped_storage()
        ptr = int(storage.data_ptr())
        if ptr and ptr not in seen:
            seen.add(ptr)
            total += int(storage.nbytes())
    return total


def _collect_tensors(obj: Any, out: list[Any], seen_ids: set[int], depth: int = 0) -> None:
    if obj is None or depth > 3:
        return
    if hasattr(obj, "untyped_storage") and hasattr(obj, "ndim"):
        out.append(obj)
        return
    if isinstance(obj, (dict, list, tuple, collections.deque)):
        oid = id(obj)
        if oid in seen_ids:
            return
        seen_ids.add(oid)
        for item in obj.values() if isinstance(obj, dict) else obj:
            _collect_tensors(item, out, seen_ids, depth + 1)


def _native_layer_tensors(layer: Any) -> list[Any]:
    tensors: list[Any] = []
    layer_dict = getattr(layer, "__dict__", None)
    if isinstance(layer_dict, dict):
        seen_ids: set[int] = set()
        for val in layer_dict.values():
            _collect_tensors(val, tensors, seen_ids, depth=0)
    return tensors


def _native_layer_bytes(layer: Any) -> int:
    return _unique_storage_bytes(_native_layer_tensors(layer))


def _native_layer_has_state(layer: Any) -> bool:
    if getattr(layer, "is_initialized", False) or getattr(layer, "is_indexer_initialized", False):
        return True
    for attr in ("is_conv_states_initialized", "is_recurrent_states_initialized"):
        flags = getattr(layer, attr, None)
        if isinstance(flags, dict) and any(flags.values()):
            return True
    return any(t.ndim >= 2 and t.numel() > 0 for t in _native_layer_tensors(layer))


def _has_active_recorded_history(layer: Any) -> bool:
    if bool(getattr(layer, "record_past", False)):
        return True
    layer_dict = getattr(layer, "__dict__", None)
    if not isinstance(layer_dict, dict):
        return False
    for name, val in layer_dict.items():
        if val is None or name == "record_past":
            continue
        low = name.lower()
        if not ("history" in low or "recorded" in low or low.startswith("past_")):
            continue
        if isinstance(val, (dict, list, tuple, collections.deque)):
            if any(v is not None for v in (val.values() if isinstance(val, dict) else val)):
                return True
        elif hasattr(val, "numel"):
            if int(val.numel()) > 0:
                return True
        elif val:
            return True
    return False


def _native_layer_device_and_batch(layer: Any) -> tuple[Any, int]:
    keys = getattr(layer, "keys", None)
    if keys is not None and keys.ndim >= 2 and keys.shape[0] > 0:
        return keys.device, int(keys.shape[0])
    for t in _native_layer_tensors(layer):
        if t.ndim >= 2 and t.shape[0] > 0:
            return t.device, int(t.shape[0])
    bs = getattr(layer, "batch_size", None)
    return getattr(layer, "device", None), (int(bs) if isinstance(bs, int) and bs > 0 else 0)


def _reset_native_layer(layer: Any, dynamic_layer_cls: type) -> None:
    import torch

    if hasattr(layer, "reset"):
        layer.reset()
    if isinstance(layer, dynamic_layer_cls) and getattr(layer, "is_initialized", False):
        layer.keys = torch.tensor([], dtype=layer.dtype, device=layer.device)
        layer.values = torch.tensor([], dtype=layer.dtype, device=layer.device)
        if (
            getattr(layer, "is_indexer_initialized", False)
            and getattr(layer, "indexer_keys", None) is not None
        ):
            layer.indexer_keys = torch.tensor(
                [], dtype=layer.indexer_dtype, device=layer.indexer_device
            )


def _native_layer_ready_for_crop0(
    layer: Any, linear_attn_mixin: type | None, dynamic_layer_cls: type
) -> bool:
    if linear_attn_mixin is not None and isinstance(layer, linear_attn_mixin):
        n_states = int(getattr(layer, "number_of_states", 0))
        conv = getattr(layer, "conv_states", None)
        ksizes = getattr(layer, "conv_kernel_size", None)
        if (
            n_states <= 0
            or not isinstance(conv, dict)
            or not isinstance(ksizes, dict)
            or not all(
                conv.get(i) is not None and ksizes.get(i) is not None for i in range(n_states)
            )
        ):
            return False
        return int(layer.get_seq_length()) > 0 if isinstance(layer, dynamic_layer_cls) else True
    if isinstance(layer, dynamic_layer_cls):
        return int(layer.get_seq_length()) > 0
    return _native_layer_has_state(layer)


class _CompressedKVCacheBase:
    """Model-agnostic ``Cache`` mixin with WRHT 4-bit/3-bit compression and hybrid layer preservation."""

    _layer_cls: type
    _dynamic_cache_cls: type
    _dynamic_layer_cls: type
    _linear_attn_mixin: type | None
    _sliding_layer_cls: type | None

    def _init_compressed(
        self,
        *,
        bits: int = 4,
        config: Any = None,
        sink_tokens: int = 4,
        recent_tokens: int = 64,
        block_size: int = 64,
        whiten: bool = True,
        rotate: bool = True,
        fused: bool = False,
    ) -> list[Any]:
        self.bits = bits
        self.mode = "int4" if bits == 4 else "int3"
        self.sink_tokens = sink_tokens
        self.recent_tokens = recent_tokens
        self.block_size = block_size
        self.whiten = whiten
        self.rotate = rotate
        self.fused = fused
        self.workspace = _SharedDecodeWorkspace()
        self.stats_counter: dict[str, int] = {
            "prefill_sdpa_calls": 0,
            "fused_decode_calls": 0,
            "deq_sdpa_calls": 0,
            "passthrough_calls": 0,
        }
        self._native_cfg: Any = None
        layers: list[Any] = []
        if config is not None:
            decoder_cfg = _extract_decoder_config(config)
            has_layers = getattr(decoder_cfg, "layer_types", None) is not None or isinstance(
                getattr(decoder_cfg, "num_hidden_layers", None), int
            )
            if decoder_cfg is not None and has_layers:
                self._native_cfg = config if hasattr(config, "get_text_config") else decoder_cfg
                native_cache = self._dynamic_cache_cls(config=self._native_cfg)
                layers = [
                    self._make_compressed_layer(idx)
                    if type(layer) is self._dynamic_layer_cls
                    else layer
                    for idx, layer in enumerate(native_cache.layers)
                ]
        return layers

    def _make_compressed_layer(self, layer_idx: int) -> Any:
        return self._layer_cls(
            layer_idx=layer_idx,
            bits=self.bits,
            use_whiten=self.whiten,
            use_rht=self.rotate,
            fused=self.fused,
            sink_tokens=self.sink_tokens,
            recent_tokens=self.recent_tokens,
            block_size=self.block_size,
            workspace=self.workspace,
            stats_counter=self.stats_counter,
        )

    def update(
        self, key_states: Any, value_states: Any, layer_idx: int, *args: Any, **kwargs: Any
    ) -> tuple[Any, Any]:
        while len(self.layers) <= layer_idx:
            self.layers.append(self._make_compressed_layer(len(self.layers)))
        return self.layers[layer_idx].update(key_states, value_states, *args, **kwargs)

    def get_max_length(self, layer_idx: int | None = None) -> int:
        return -1 if not self.layers else int(super().get_max_length(layer_idx))

    @property
    def max_cache_len(self) -> int:
        return self.get_max_length()

    @property
    def is_croppable(self) -> bool:
        return False

    def reset(self) -> None:
        has_native = False
        for layer in self.layers:
            if isinstance(layer, self._layer_cls):
                layer.reset()
            else:
                has_native = True
        if not has_native:
            return
        if self._native_cfg is not None:
            fresh = self._dynamic_cache_cls(config=self._native_cfg)
            for idx, layer in enumerate(self.layers):
                if not isinstance(layer, self._layer_cls):
                    if idx < len(fresh.layers):
                        self.layers[idx] = fresh.layers[idx]
                    else:
                        _reset_native_layer(layer, self._dynamic_layer_cls)
            return
        for layer in self.layers:
            if not isinstance(layer, self._layer_cls):
                _reset_native_layer(layer, self._dynamic_layer_cls)

    def crop(self, tokens_to_remove: int | None = None, *, max_length: int | None = None) -> None:
        raw_t = None if tokens_to_remove is None else _coerce_int(tokens_to_remove)
        raw_m = None if max_length is None else _coerce_int(max_length)
        if raw_t is None and raw_m is None:
            return
        if raw_t == 0 and raw_m is None:
            for layer in self.layers:
                if (
                    not isinstance(layer, self._layer_cls)
                    and getattr(layer, "record_past", False)
                    and _native_layer_ready_for_crop0(
                        layer, self._linear_attn_mixin, self._dynamic_layer_cls
                    )
                ):
                    layer.crop(0)
            return
        if raw_t is None and raw_m == 0:
            self.reset()
            return

        allowed = {self._layer_cls, self._dynamic_layer_cls} | (
            {self._sliding_layer_cls} if self._sliding_layer_cls else set()
        )
        if any(type(layer) not in allowed for layer in self.layers):
            raise NotImplementedError(
                (
                    "Partial crop() is not supported on caches with recurrent or indexed "
                    "native layers; use reset() or crop(max_length=0)."
                )
            )

        cur_len = max(
            (
                int(layer.get_seq_length())
                for layer in self.layers
                if hasattr(layer, "get_seq_length")
            ),
            default=0,
        )
        arg = raw_t if raw_t is not None else raw_m
        assert arg is not None
        if arg >= 0 and arg >= cur_len:
            return
        new_total = max(0, cur_len + arg) if arg < 0 else arg
        if new_total == 0:
            self.reset()
            return

        for layer in self.layers:
            if isinstance(layer, self._layer_cls):
                layer._preflight_crop_to(new_total)
            elif (
                getattr(layer, "is_sliding", False)
                and hasattr(layer, "sliding_window")
                and layer.get_seq_length() >= layer.sliding_window
                and not getattr(layer, "record_past", False)
            ):
                raise RuntimeError(
                    (
                        "`crop` was called after a sliding-window layer reached its window "
                        "size without past recording enabled. Call "
                        "`activate_past_recording()` before `crop`."
                    )
                )

        delta = int(new_total - cur_len)
        for layer in self.layers:
            if isinstance(layer, self._layer_cls):
                layer._apply_crop_to(new_total)
            elif hasattr(layer, "crop"):
                layer.crop(delta)

    def _plan_native_batch_op(self, layer: Any, op_name: str) -> str:
        is_linear = self._linear_attn_mixin is not None and isinstance(
            layer, self._linear_attn_mixin
        )
        if not is_linear and (isinstance(layer, self._layer_cls) or hasattr(layer, op_name)):
            return "native"
        if not _native_layer_has_state(layer):
            return "skip"
        if hasattr(layer, "reorder_cache"):
            if _has_active_recorded_history(layer):
                raise NotImplementedError(
                    (
                        "Batch reordering/selection is not supported on native recurrent "
                        "layers with active recorded history."
                    )
                )
            return "reorder"
        raise NotImplementedError(
            f"Cache layer {type(layer).__name__} supports neither {op_name} nor reorder_cache."
        )

    def batch_repeat_interleave(self, repeats: int) -> None:
        import torch

        repeats = _coerce_int(repeats)
        if repeats == 1:
            return
        fallback_batch = self.batch_size
        plan: list[tuple[str, Any, Any]] = []
        for layer in self.layers:
            kind = self._plan_native_batch_op(layer, "batch_repeat_interleave")
            if kind == "reorder":
                dev, layer_b = _native_layer_device_and_batch(layer)
                b = layer_b if layer_b > 0 else fallback_batch
                if b <= 0:
                    raise NotImplementedError(
                        (
                            f"Cannot batch_repeat_interleave layer {type(layer).__name__}: "
                            "batch size is unknown."
                        )
                    )
                plan.append(
                    (
                        kind,
                        layer,
                        torch.arange(b, device=dev, dtype=torch.long).repeat_interleave(repeats),
                    )
                )
            else:
                plan.append((kind, layer, None))
        for kind, layer, idx in plan:
            if kind == "native":
                layer.batch_repeat_interleave(repeats)
            elif kind == "reorder":
                layer.reorder_cache(idx)

    def batch_select_indices(self, indices: Any) -> None:
        import torch

        idx_base = indices if isinstance(indices, torch.Tensor) else torch.as_tensor(indices)
        plan: list[tuple[str, Any, Any]] = []
        for layer in self.layers:
            kind = self._plan_native_batch_op(layer, "batch_select_indices")
            if kind == "native":
                dev = (
                    None
                    if isinstance(layer, self._layer_cls)
                    else _native_layer_device_and_batch(layer)[0]
                )
                plan.append((kind, layer, idx_base.to(dev) if dev is not None else idx_base))
            elif kind == "reorder":
                dev, _ = _native_layer_device_and_batch(layer)
                idx = (
                    torch.nonzero(idx_base.to(dev), as_tuple=False).squeeze(-1).to(dtype=torch.long)
                    if idx_base.dtype == torch.bool
                    else idx_base.to(device=dev, dtype=torch.long).reshape(-1)
                )
                plan.append((kind, layer, idx))
            else:
                plan.append((kind, layer, None))
        for kind, layer, idx in plan:
            if kind == "native":
                layer.batch_select_indices(idx)
            elif kind == "reorder":
                layer.reorder_cache(idx)

    def reorder_cache(self, beam_idx: Any) -> None:
        import torch

        idx = (
            beam_idx
            if isinstance(beam_idx, torch.Tensor)
            else torch.as_tensor(beam_idx, dtype=torch.long)
        )
        for layer in self.layers:
            if hasattr(layer, "reorder_cache"):
                layer.reorder_cache(idx)

    @property
    def batch_size(self) -> int:
        values: list[int] = []
        for layer in self.layers:
            if isinstance(layer, self._layer_cls):
                if layer.is_initialized and layer.batch_size > 0:
                    values.append(layer.batch_size)
            else:
                bs = getattr(layer, "batch_size", None)
                if isinstance(bs, int) and bs > 0:
                    values.append(bs)
                else:
                    keys = getattr(layer, "keys", None)
                    if keys is not None and keys.ndim >= 2 and keys.shape[0] > 0:
                        values.append(int(keys.shape[0]))
        if not values:
            return -1
        if len(set(values)) > 1:
            raise ValueError(f"The batch size is not consistent across layers: {values}")
        return values[0]

    def resident_kv_mib(self) -> float:
        return sum(
            layer.resident_bytes()
            if isinstance(layer, self._layer_cls)
            else _native_layer_bytes(layer)
            for layer in self.layers
        ) / (1024.0 * 1024.0)

    def logical_kv_mib(self) -> float:
        return sum(
            layer.logical_bytes()
            if isinstance(layer, self._layer_cls)
            else _native_layer_bytes(layer)
            for layer in self.layers
        ) / (1024.0 * 1024.0)

    def compression_ratio(self) -> float:
        resident = uncompressed = 0
        for layer in self.layers:
            if isinstance(layer, self._layer_cls):
                resident += layer.resident_bytes()
                uncompressed += layer.uncompressed_bytes()
            else:
                nb = _native_layer_bytes(layer)
                resident += nb
                uncompressed += nb
        return 1.0 if resident <= 0 else (uncompressed / float(resident))
