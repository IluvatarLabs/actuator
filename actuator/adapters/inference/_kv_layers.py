"""Lazy Transformers ``Cache`` and ``CacheLayerMixin`` implementations for compressed KV caches.

Pure stdlib at import time; ``torch`` and ``transformers`` are imported lazily inside methods
and :func:`_build_cache_classes`.
"""

from __future__ import annotations

import threading
from typing import Any

from actuator.adapters.inference._kv_layers_cache import (
    _collect_tensors as _collect_tensors,
    _CompressedKVCacheBase,
    _extract_decoder_config as _extract_decoder_config,
    _has_active_recorded_history as _has_active_recorded_history,
    _native_layer_bytes as _native_layer_bytes,
    _native_layer_device_and_batch as _native_layer_device_and_batch,
    _native_layer_has_state as _native_layer_has_state,
    _native_layer_ready_for_crop0 as _native_layer_ready_for_crop0,
    _native_layer_tensors as _native_layer_tensors,
    _reset_native_layer as _reset_native_layer,
    _unique_storage_bytes,
)

from actuator.adapters.inference._kv_quant import (
    _WHITEN_STD_FLOOR,
    _build_layer_rht_matrices,
    _coerce_int,
    _is_power_of_two,
    dequantize_unpack_int3,
    dequantize_unpack_int4,
    quantize_pack_int3,
    quantize_pack_int4,
)
from actuator.adapters.inference._kv_triton import (
    _QuantizedLayerView,
    _SharedDecodeWorkspace,
    _get_triton_kernels,
    is_compressed_kv_attention_registered,
)

_CACHE_CLASSES_LOCK = threading.Lock()
_CACHE_CLASSES: dict[str, Any] = {}

_LAYER_TENSOR_ATTRS = (
    "raw_k",
    "raw_v",
    "exact_k",
    "exact_v",
    "k_packed",
    "v_packed",
    "k_scale",
    "v_scale",
    "mu_k",
    "s_k",
    "mu_v",
    "s_v",
    "_mu_k_exp",
    "_s_k_exp",
    "_mu_v_exp",
    "_s_v_exp",
)
_BATCH_TENSOR_ATTRS = (
    "exact_k",
    "exact_v",
    "k_packed",
    "v_packed",
    "k_scale",
    "v_scale",
    "mu_k",
    "s_k",
    "mu_v",
    "s_v",
)


class _CompressedKVLayerBase:
    """Single-layer WRHT quantized KV cache with native-precision sink + recent tail."""

    is_croppable = False

    def __init__(
        self,
        layer_idx: int,
        *,
        bits: int = 4,
        use_whiten: bool = True,
        use_rht: bool = True,
        fused: bool = False,
        sink_tokens: int = 4,
        recent_tokens: int = 64,
        block_size: int = 64,
        workspace: _SharedDecodeWorkspace | None = None,
        stats_counter: dict[str, int] | None = None,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.bits = bits
        self.use_whiten = use_whiten
        self.use_rht = use_rht
        self.fused = fused
        self.sink_tokens = sink_tokens
        self.recent_tokens = recent_tokens
        self.block_size = block_size
        self.exact_cap = sink_tokens + recent_tokens + block_size
        self.workspace = workspace if workspace is not None else _SharedDecodeWorkspace()
        self.stats_counter = stats_counter
        self.device: Any = None
        self.dtype: Any = None
        self._elem_size: int = 2
        self.r_mat: Any = None
        self.r_mat_t: Any = None
        self.reset()

    def can_use_fused_triton(self) -> bool:
        return (
            self.fused
            and not self.passthrough
            and self._triton_eligible
            and self.device is not None
            and self.device.type == "cuda"
            and is_compressed_kv_attention_registered()
            and _get_triton_kernels() is not None
        )

    def _clear_expanded_whiten(self) -> None:
        self._exp_g = 0
        self._mu_k_exp = self._s_k_exp = self._mu_v_exp = self._s_v_exp = None

    def _clear_whiten_state(self) -> None:
        self.mu_k = self.s_k = self.mu_v = self.s_v = None
        self._clear_expanded_whiten()

    def lazy_initialization(self, key_states: Any, value_states: Any) -> None:
        import torch

        self.device = key_states.device
        narrow_v = (
            value_states.is_floating_point()
            and key_states.is_floating_point()
            and value_states.element_size() < key_states.element_size()
        )
        src_t = value_states if narrow_v else key_states
        self.dtype = src_t.dtype
        self._elem_size = int(src_t.element_size())
        self.total_seen = 0

        if key_states.ndim != 4 or value_states.ndim != 4 or key_states.shape != value_states.shape:
            self.passthrough = True
            self.effective_rht = False
            self._triton_eligible = False
            self.batch_size = int(key_states.shape[0]) if key_states.ndim >= 1 else 0
            self.raw_k = self.raw_v = None
            self.is_initialized = True
            return

        b, h_kv, _, d = key_states.shape
        self.batch_size = int(b)
        self.num_kv_heads = int(h_kv)
        self.head_dim = int(d)
        pack_div = 2 if self.bits == 4 else 8
        if d < pack_div or (d % pack_div) != 0:
            self.passthrough = True
            self.effective_rht = False
            self._triton_eligible = False
            self.raw_k = self.raw_v = None
            self.is_initialized = True
            return

        self.passthrough = False
        self.packed_dim = (d // 2) if self.bits == 4 else (3 * (d // 8))
        is_pow2 = _is_power_of_two(d)
        self.effective_rht = bool(self.use_rht and is_pow2)
        self._triton_eligible = bool(is_pow2 and (32 if self.bits == 4 else 16) <= d <= 512)
        self.exact_k = torch.empty(
            (self.batch_size, self.num_kv_heads, self.exact_cap, d),
            dtype=self.dtype,
            device=self.device,
        )
        self.exact_v = torch.empty(
            (self.batch_size, self.num_kv_heads, self.exact_cap, d),
            dtype=self.dtype,
            device=self.device,
        )
        self.exact_len = self.quant_len = self.quant_cap = 0
        if self.effective_rht:
            self.r_mat, self.r_mat_t = _build_layer_rht_matrices(
                d, self.layer_idx, device=self.device
            )
        self.is_initialized = True

    def _ensure_quant_capacity(self, needed: int) -> None:
        import torch

        if needed <= self.quant_cap:
            return
        if self.quant_cap == 0:
            new_cap = ((needed + 255) // 256) * 256
        else:
            step = max(256, ((self.quant_cap // 8 + 63) // 64) * 64)
            new_cap = ((max(needed, self.quant_cap + step) + 63) // 64) * 64

        new_kp = torch.empty(
            (self.batch_size, self.num_kv_heads, new_cap, self.packed_dim),
            dtype=torch.uint8,
            device=self.device,
        )
        new_vp = torch.empty(
            (self.batch_size, self.num_kv_heads, new_cap, self.packed_dim),
            dtype=torch.uint8,
            device=self.device,
        )
        new_ks = torch.empty(
            (self.batch_size, self.num_kv_heads, new_cap), dtype=torch.float16, device=self.device
        )
        new_vs = torch.empty(
            (self.batch_size, self.num_kv_heads, new_cap), dtype=torch.float16, device=self.device
        )
        if self.quant_len > 0 and self.k_packed is not None:
            new_kp[:, :, : self.quant_len, :] = self.k_packed[:, :, : self.quant_len, :]
            new_vp[:, :, : self.quant_len, :] = self.v_packed[:, :, : self.quant_len, :]
            new_ks[:, :, : self.quant_len] = self.k_scale[:, :, : self.quant_len]
            new_vs[:, :, : self.quant_len] = self.v_scale[:, :, : self.quant_len]
        self.k_packed = new_kp
        self.v_packed = new_vp
        self.k_scale = new_ks
        self.v_scale = new_vs
        self.quant_cap = new_cap

    def get_expanded_whiten(self, g: int) -> tuple[Any, Any, Any, Any]:
        if self._exp_g != g or self._mu_k_exp is None:
            b, h_kv, _, d = self.mu_k.shape
            self._mu_k_exp = self.mu_k.expand(b, h_kv, g, d).reshape(b, h_kv * g, d).contiguous()
            self._s_k_exp = self.s_k.expand(b, h_kv, g, d).reshape(b, h_kv * g, d).contiguous()
            self._mu_v_exp = self.mu_v.expand(b, h_kv, g, d).reshape(b, h_kv * g, d).contiguous()
            self._s_v_exp = self.s_v.expand(b, h_kv, g, d).reshape(b, h_kv * g, d).contiguous()
            self._exp_g = g
        return self._mu_k_exp, self._s_k_exp, self._mu_v_exp, self._s_v_exp

    def _quantize_and_append(self, k: Any, v: Any) -> None:
        import torch

        n = int(k.shape[2])
        if n == 0:
            return
        if self.use_whiten:
            k_f = k.float()
            v_f = v.float()
            if self.quant_len == 0:
                self.mu_k = k_f.mean(dim=2, keepdim=True).contiguous()
                self.s_k = (
                    (k_f - self.mu_k)
                    .pow(2)
                    .mean(dim=2, keepdim=True)
                    .sqrt()
                    .clamp_min(_WHITEN_STD_FLOOR)
                    .contiguous()
                )
                self.mu_v = v_f.mean(dim=2, keepdim=True).contiguous()
                self.s_v = (
                    (v_f - self.mu_v)
                    .pow(2)
                    .mean(dim=2, keepdim=True)
                    .sqrt()
                    .clamp_min(_WHITEN_STD_FLOOR)
                    .contiguous()
                )
                self._clear_expanded_whiten()
            k_f = (k_f - self.mu_k) / self.s_k
            v_f = (v_f - self.mu_v) / self.s_v
            k_in = torch.matmul(k_f, self.r_mat) if self.effective_rht else k_f
            v_in = torch.matmul(v_f, self.r_mat) if self.effective_rht else v_f
        elif self.effective_rht:
            k_in = torch.matmul(k.float(), self.r_mat)
            v_in = torch.matmul(v.float(), self.r_mat)
        else:
            k_in = k
            v_in = v

        q_fn = quantize_pack_int4 if self.bits == 4 else quantize_pack_int3
        kp, ks = q_fn(k_in)
        vp, vs = q_fn(v_in)
        self._ensure_quant_capacity(self.quant_len + n)
        end = self.quant_len + n
        self.k_packed[:, :, self.quant_len : end, :] = kp
        self.v_packed[:, :, self.quant_len : end, :] = vp
        self.k_scale[:, :, self.quant_len : end] = ks
        self.v_scale[:, :, self.quant_len : end] = vs
        self.quant_len = int(end)

    def _ingest_tokens(self, key_states: Any, value_states: Any) -> None:
        import torch

        q_len = int(key_states.shape[2])
        if q_len == 0:
            return
        s = self.sink_tokens
        if q_len == 1:
            if self.exact_len == self.exact_cap:
                bs = self.block_size
                self._quantize_and_append(
                    self.exact_k[:, :, s : s + bs, :], self.exact_v[:, :, s : s + bs, :]
                )
                rem = self.exact_len - (s + bs)
                if rem > 0:
                    self.exact_k[:, :, s : s + rem, :] = self.exact_k[
                        :, :, s + bs : self.exact_len, :
                    ].clone()
                    self.exact_v[:, :, s : s + rem, :] = self.exact_v[
                        :, :, s + bs : self.exact_len, :
                    ].clone()
                self.exact_len = int(s + rem)
            self.exact_k[:, :, self.exact_len, :] = key_states[:, :, 0, :]
            self.exact_v[:, :, self.exact_len, :] = value_states[:, :, 0, :]
            self.exact_len = int(self.exact_len + 1)
            self.total_seen = int(self.total_seen + 1)
            return

        if self.total_seen == 0:
            if q_len <= self.exact_cap:
                self.exact_k[:, :, :q_len, :], self.exact_v[:, :, :q_len, :] = (
                    key_states,
                    value_states,
                )
                self.exact_len = int(q_len)
            else:
                r = self.recent_tokens
                if s > 0:
                    self.exact_k[:, :, :s, :], self.exact_v[:, :, :s, :] = (
                        key_states[:, :, :s, :],
                        value_states[:, :, :s, :],
                    )
                self._quantize_and_append(
                    key_states[:, :, s : q_len - r, :], value_states[:, :, s : q_len - r, :]
                )
                if r > 0:
                    self.exact_k[:, :, s : s + r, :], self.exact_v[:, :, s : s + r, :] = (
                        key_states[:, :, q_len - r :, :],
                        value_states[:, :, q_len - r :, :],
                    )
                self.exact_len = int(s + r)
            self.total_seen = int(q_len)
            return

        if self.exact_len < s:
            take = min(s - self.exact_len, q_len)
            self.exact_k[:, :, self.exact_len : self.exact_len + take, :] = key_states[
                :, :, :take, :
            ]
            self.exact_v[:, :, self.exact_len : self.exact_len + take, :] = value_states[
                :, :, :take, :
            ]
            self.exact_len = int(self.exact_len + take)
            self.total_seen = int(self.total_seen + take)
            key_states = key_states[:, :, take:, :]
            value_states = value_states[:, :, take:, :]
            q_len = int(key_states.shape[2])
            if q_len == 0:
                return
        cur_k = self.exact_k[:, :, s : self.exact_len, :]
        cur_v = self.exact_v[:, :, s : self.exact_len, :]
        comb_k = torch.cat([cur_k, key_states.to(cur_k.dtype)], dim=2)
        comb_v = torch.cat([cur_v, value_states.to(cur_v.dtype)], dim=2)
        comb_len = int(comb_k.shape[2])
        if comb_len <= self.recent_tokens + self.block_size:
            self.exact_k[:, :, s : s + comb_len, :], self.exact_v[:, :, s : s + comb_len, :] = (
                comb_k,
                comb_v,
            )
            self.exact_len = int(s + comb_len)
        else:
            n_flush = comb_len - self.recent_tokens
            self._quantize_and_append(comb_k[:, :, :n_flush, :], comb_v[:, :, :n_flush, :])
            if self.recent_tokens > 0:
                self.exact_k[:, :, s : s + self.recent_tokens, :] = comb_k[:, :, n_flush:, :]
                self.exact_v[:, :, s : s + self.recent_tokens, :] = comb_v[:, :, n_flush:, :]
            self.exact_len = int(s + self.recent_tokens)
        self.total_seen = int(self.total_seen + q_len)

    def dequantize_full_kv(self) -> tuple[Any, Any]:
        """Materialize native-dtype K and V in exact chronological order [sink, quant, recent]."""
        import torch

        if self.passthrough:
            return self.raw_k, self.raw_v
        if self.quant_len == 0:
            return self.exact_k[:, :, : self.exact_len, :], self.exact_v[:, :, : self.exact_len, :]
        deq_fn = dequantize_unpack_int4 if self.bits == 4 else dequantize_unpack_int3
        k_deq = deq_fn(
            self.k_packed[:, :, : self.quant_len, :],
            self.k_scale[:, :, : self.quant_len],
            out_dtype=torch.float32,
        )
        v_deq = deq_fn(
            self.v_packed[:, :, : self.quant_len, :],
            self.v_scale[:, :, : self.quant_len],
            out_dtype=torch.float32,
        )
        if self.effective_rht:
            k_deq = torch.matmul(k_deq, self.r_mat_t)
            v_deq = torch.matmul(v_deq, self.r_mat_t)
        if self.use_whiten:
            k_deq = k_deq * self.s_k + self.mu_k
            v_deq = v_deq * self.s_v + self.mu_v
        k_deq = k_deq.to(self.dtype)
        v_deq = v_deq.to(self.dtype)

        s = self.sink_tokens
        k_parts = (
            ([self.exact_k[:, :, :s, :]] if s > 0 else [])
            + [k_deq]
            + ([self.exact_k[:, :, s : self.exact_len, :]] if self.exact_len > s else [])
        )
        v_parts = (
            ([self.exact_v[:, :, :s, :]] if s > 0 else [])
            + [v_deq]
            + ([self.exact_v[:, :, s : self.exact_len, :]] if self.exact_len > s else [])
        )
        return (
            (k_parts[0], v_parts[0])
            if len(k_parts) == 1
            else (torch.cat(k_parts, dim=2), torch.cat(v_parts, dim=2))
        )

    def update(
        self, key_states: Any, value_states: Any, *args: Any, **kwargs: Any
    ) -> tuple[Any, Any]:
        import torch

        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        if self.passthrough:
            seq_dim = -2 if key_states.ndim >= 2 else 0
            self.raw_k = (
                key_states
                if self.raw_k is None
                else torch.cat([self.raw_k, key_states], dim=seq_dim)
            )
            self.raw_v = (
                value_states
                if self.raw_v is None
                else torch.cat([self.raw_v, value_states], dim=seq_dim)
            )
            self.total_seen = int(self.raw_k.shape[seq_dim])
            if self.stats_counter is not None:
                self.stats_counter["passthrough_calls"] += 1
            return self.raw_k, self.raw_v

        prev_seen = self.total_seen
        q_len = int(key_states.shape[2])
        if prev_seen > 0 and q_len > 1:
            prev_k, prev_v = self.dequantize_full_kv()
            k_out = torch.cat([prev_k, key_states.to(prev_k.dtype)], dim=2)
            v_out = torch.cat([prev_v, value_states.to(prev_v.dtype)], dim=2)
            self._ingest_tokens(key_states, value_states)
            if self.stats_counter is not None:
                self.stats_counter["deq_sdpa_calls"] += 1
            return k_out, v_out

        self._ingest_tokens(key_states, value_states)
        if prev_seen == 0 and q_len > 1:
            if self.stats_counter is not None:
                self.stats_counter["prefill_sdpa_calls"] += 1
            return key_states, value_states
        if q_len == 1 and self.can_use_fused_triton():
            return _QuantizedLayerView(self), None
        if self.stats_counter is not None:
            self.stats_counter["deq_sdpa_calls"] += 1
        return self.dequantize_full_kv()

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.get_seq_length() + int(query_length), 0

    def get_seq_length(self) -> int:
        return int(self.total_seen)

    def get_max_length(self) -> int:
        return -1

    def reset(self) -> None:
        self.raw_k = self.raw_v = self.exact_k = self.exact_v = None
        self.k_packed = self.v_packed = self.k_scale = self.v_scale = None
        self._clear_whiten_state()
        self.batch_size = self.num_kv_heads = self.head_dim = self.packed_dim = 0
        self.exact_len = self.quant_len = self.quant_cap = self.total_seen = 0
        self.passthrough = self.effective_rht = self._triton_eligible = self.is_initialized = False

    def offload(self) -> None:
        if not self.is_initialized:
            return
        for attr in _LAYER_TENSOR_ATTRS:
            t = getattr(self, attr)
            if t is not None:
                setattr(self, attr, t.to("cpu", non_blocking=True))

    def prefetch(self) -> None:
        if not self.is_initialized or self.device is None:
            return
        for attr in _LAYER_TENSOR_ATTRS:
            t = getattr(self, attr)
            if t is not None and t.device != self.device:
                setattr(self, attr, t.to(self.device, non_blocking=True))

    def _preflight_crop_to(self, new_total: int) -> None:
        if (
            not self.is_initialized
            or self.total_seen == 0
            or self.passthrough
            or new_total <= 0
            or new_total >= self.total_seen
        ):
            return
        quant_end = self.sink_tokens + self.quant_len
        if self.quant_len > 0 and new_total < quant_end:
            raise ValueError(
                (
                    f"Cannot crop compressed KV cache layer {self.layer_idx} to {new_total} "
                    f"tokens: tokens up to {quant_end} are already quantized."
                )
            )

    def _apply_crop_to(self, new_total: int) -> None:
        if (not self.is_initialized) or (self.total_seen == 0):
            return
        new_total = int(new_total)
        if new_total >= self.total_seen:
            return
        if new_total <= 0:
            self.reset()
            return
        if self.passthrough:
            if self.raw_k is not None:
                sl = (
                    (Ellipsis, slice(None, new_total), slice(None))
                    if self.raw_k.ndim >= 2
                    else slice(None, new_total)
                )
                self.raw_k = self.raw_k[sl].contiguous()
                self.raw_v = self.raw_v[sl].contiguous()
            self.total_seen = new_total
            return
        sink_kept = min(self.sink_tokens, self.exact_len)
        self.exact_len = (
            new_total
            if self.quant_len == 0
            else int(sink_kept + (new_total - sink_kept - self.quant_len))
        )
        self.total_seen = new_total

    def crop(self, tokens_to_remove: int | None = None, *, max_length: int | None = None) -> None:
        if not self.is_initialized or self.total_seen == 0:
            return
        raw_t = None if tokens_to_remove is None else _coerce_int(tokens_to_remove)
        raw_m = None if max_length is None else _coerce_int(max_length)
        if raw_t is not None:
            if raw_t == 0:
                return
            new_total = max(0, self.total_seen + raw_t) if raw_t < 0 else raw_t
        elif raw_m is not None:
            new_total = max(0, self.total_seen + raw_m) if raw_m < 0 else raw_m
        else:
            return
        self._preflight_crop_to(new_total)
        self._apply_crop_to(new_total)

    def batch_repeat_interleave(self, repeats: int) -> None:
        repeats = _coerce_int(repeats)
        if not self.is_initialized or repeats == 1:
            return
        if self.passthrough:
            if self.raw_k is not None:
                self.raw_k = self.raw_k.repeat_interleave(repeats, dim=0).contiguous()
                self.raw_v = self.raw_v.repeat_interleave(repeats, dim=0).contiguous()
                self.batch_size = int(self.raw_k.shape[0])
            return
        for attr in _BATCH_TENSOR_ATTRS:
            t = getattr(self, attr)
            if t is not None:
                setattr(self, attr, t.repeat_interleave(repeats, dim=0).contiguous())
        self._clear_expanded_whiten()
        if self.exact_k is not None:
            self.batch_size = int(self.exact_k.shape[0])

    def _select_batch(self, indices: Any, *, use_index_select: bool) -> None:
        import torch

        if not self.is_initialized:
            return
        idx_t = indices if isinstance(indices, torch.Tensor) else torch.as_tensor(indices)
        if idx_t.dtype == torch.bool:
            idx = (
                torch.nonzero(idx_t.to(self.device), as_tuple=False)
                .squeeze(-1)
                .to(dtype=torch.long)
                if use_index_select
                else idx_t.to(self.device)
            )
        else:
            idx = idx_t.to(device=self.device, dtype=torch.long)
        pick = (
            (lambda t: t.index_select(0, idx).contiguous())
            if use_index_select
            else (lambda t: t[idx, ...].contiguous())
        )
        if self.passthrough:
            if self.raw_k is not None:
                self.raw_k = pick(self.raw_k)
                self.raw_v = pick(self.raw_v)
                self.batch_size = int(self.raw_k.shape[0])
            return
        for attr in _BATCH_TENSOR_ATTRS:
            t = getattr(self, attr)
            if t is not None:
                setattr(self, attr, pick(t))
        self._clear_expanded_whiten()
        if self.exact_k is not None:
            self.batch_size = int(self.exact_k.shape[0])

    def batch_select_indices(self, indices: Any) -> None:
        self._select_batch(indices, use_index_select=False)

    def reorder_cache(self, beam_idx: Any) -> None:
        if self.get_seq_length() > 0:
            self._select_batch(beam_idx, use_index_select=True)

    def resident_bytes(self) -> int:
        return _unique_storage_bytes([getattr(self, attr) for attr in _LAYER_TENSOR_ATTRS])

    def logical_bytes(self) -> int:
        if not self.is_initialized:
            return 0
        if self.passthrough:
            return _unique_storage_bytes([self.raw_k, self.raw_v])
        exact_b = (
            2
            * self.batch_size
            * self.num_kv_heads
            * self.exact_len
            * self.head_dim
            * self._elem_size
        )
        q_packed_b = 2 * self.batch_size * self.num_kv_heads * self.quant_len * self.packed_dim
        q_scale_b = 2 * self.batch_size * self.num_kv_heads * self.quant_len * 2
        return (
            exact_b
            + q_packed_b
            + q_scale_b
            + _unique_storage_bytes([self.mu_k, self.s_k, self.mu_v, self.s_v])
        )

    def uncompressed_bytes(self) -> int:
        if not self.is_initialized:
            return 0
        return (
            self.logical_bytes()
            if self.passthrough
            else (
                2
                * self.batch_size
                * self.num_kv_heads
                * self.total_seen
                * self.head_dim
                * self._elem_size
            )
        )


def _build_cache_classes() -> tuple[type, type]:
    """Lazily define and cache the ``CacheLayerMixin`` and ``Cache`` subclasses."""
    cached = _CACHE_CLASSES.get("pair")
    if cached is not None:
        return cached
    with _CACHE_CLASSES_LOCK:
        cached = _CACHE_CLASSES.get("pair")
        if cached is not None:
            return cached
        from transformers import cache_utils
        from transformers.cache_utils import Cache, CacheLayerMixin, DynamicCache, DynamicLayer

        class _CompressedKVLayer(_CompressedKVLayerBase, CacheLayerMixin):
            is_croppable = False

        class _CompressedKVCacheImpl(_CompressedKVCacheBase, Cache):
            _layer_cls = _CompressedKVLayer
            _dynamic_cache_cls = DynamicCache
            _dynamic_layer_cls = DynamicLayer
            _linear_attn_mixin = getattr(cache_utils, "LinearAttentionCacheLayerMixin", None)
            _sliding_layer_cls = getattr(cache_utils, "DynamicSlidingWindowLayer", None)

            def __init__(self, **kwargs: Any) -> None:
                layers = self._init_compressed(**kwargs)
                super().__init__(layers=layers)

        _CACHE_CLASSES["layer_cls"] = _CompressedKVLayer
        _CACHE_CLASSES["cache_cls"] = _CompressedKVCacheImpl
        _CACHE_CLASSES["pair"] = (_CompressedKVLayer, _CompressedKVCacheImpl)
        return _CompressedKVLayer, _CompressedKVCacheImpl
