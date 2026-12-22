"""Packed 3D MoE expert parameter, active-expert forward, and tiled V-head hooks for GGUF models."""

from __future__ import annotations

from collections.abc import Sequence
import types
from typing import Any, Self

import torch
import torch.nn.functional as F
from torch import nn

from actuator.adapters.trl.fastpath.gguf_formats import dequantize_tensor_torch, get_ggml_format
from actuator.adapters.trl.fastpath.gguf_kernels import gguf_grouped_mm
from actuator.compress._gguf_contracts import TensorTierSpec, is_packed_expert_param

_ZERO_CENTERED_RMSNORM_ARCHS = frozenset(
    {"qwen4exp", "qwen35", "qwen35moe", "qwen3next", "gemma", "gemma2", "gemma3"}
)
_TILED_V_HEAD_ARCHS = frozenset({"qwen4exp", "qwen35", "qwen35moe"})


def _apply_expert_scales(
    out: torch.Tensor,
    scales: Any,
    num_e: int,
    out_dim: int,
    in_dim: int,
    idx: torch.Tensor | None = None,
) -> torch.Tensor:
    if scales is None:
        return out
    sc = scales
    k_win = num_e if idx is None else int(idx.numel())
    if idx is not None and sc.ndim >= 1 and sc.shape[0] == num_e:
        sc = sc.index_select(0, idx.to(device=sc.device, dtype=torch.long))
    sc = sc.to(device=out.device, dtype=out.dtype)
    if sc.ndim == 1 and sc.shape[0] == k_win:
        sc = sc.reshape(k_win, 1, 1)
    elif sc.ndim == 2 and sc.shape[0] == k_win:
        sc = (
            sc.reshape(k_win, out_dim, 1)
            if sc.shape[1] == out_dim
            else sc.reshape(k_win, 1, in_dim)
        )
    return out * sc


class ActuatorGGUFExpertParam(nn.Parameter):
    """Frozen packed 3D MoE expert parameter implementing :class:`PackedExpertProtocol`."""

    is_packed_expert: bool = True
    logical_shape: torch.Size
    compute_dtype: torch.dtype
    ggml_type: int
    packed_scales: Any
    packed_transposed: bool
    tier_spec: TensorTierSpec | None

    def __new__(
        cls,
        data: torch.Tensor,
        *,
        ggml_type: int | str,
        logical_shape: Sequence[int],
        compute_dtype: torch.dtype = torch.bfloat16,
        packed_scales: Any = None,
        packed_transposed: bool = False,
        tier_spec: TensorTierSpec | None = None,
        requires_grad: bool = False,
    ) -> Self:
        del requires_grad
        spec = get_ggml_format(ggml_type)
        raw = data.detach()
        if raw.dtype != torch.uint8:
            raw = raw.contiguous().view(torch.uint8)
        param = torch.Tensor._make_subclass(cls, raw, False)
        param.is_packed_expert = True
        param.ggml_type = spec.type_id
        param.logical_shape = torch.Size(tuple(int(d) for d in logical_shape))
        param.compute_dtype = compute_dtype
        param.packed_scales = packed_scales
        param.packed_transposed = bool(packed_transposed)
        param.tier_spec = tier_spec
        return param

    @property
    def packed_shape(self) -> tuple[int, int, int]:
        e, d1, d2 = (int(x) for x in self.logical_shape)
        return (e, d2, d1) if self.packed_transposed else (e, d1, d2)

    def dequantize(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        dt = dtype or self.compute_dtype
        num_e, out_dim, in_dim = self.packed_shape
        out = dequantize_tensor_torch(self.data, self.ggml_type, (num_e, out_dim, in_dim), dtype=dt)
        out = _apply_expert_scales(out, self.packed_scales, num_e, out_dim, in_dim)
        return out.transpose(-1, -2).contiguous() if self.packed_transposed else out

    def dequant_expert_slice(
        self,
        expert_ids: Sequence[int] | torch.Tensor,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        dt = dtype or self.compute_dtype
        num_e, out_dim, in_dim = self.packed_shape
        spec = get_ggml_format(self.ggml_type)
        e_bytes = out_dim * (in_dim // spec.block_size) * spec.block_bytes
        flat = self.data.view(torch.uint8).reshape(num_e, e_bytes)
        idx = (
            expert_ids.to(device=flat.device, dtype=torch.long)
            if isinstance(expert_ids, torch.Tensor)
            else torch.tensor(list(expert_ids), dtype=torch.long, device=flat.device)
        )
        sliced = flat.index_select(0, idx)
        out = dequantize_tensor_torch(
            sliced, self.ggml_type, (int(idx.numel()), out_dim, in_dim), dtype=dt
        )
        out = _apply_expert_scales(out, self.packed_scales, num_e, out_dim, in_dim, idx=idx)
        return out.transpose(-1, -2).contiguous() if self.packed_transposed else out

    def _clone_with(self, data: torch.Tensor, scales: Any) -> ActuatorGGUFExpertParam:
        return ActuatorGGUFExpertParam(
            data,
            ggml_type=self.ggml_type,
            logical_shape=self.logical_shape,
            compute_dtype=self.compute_dtype,
            packed_scales=scales,
            packed_transposed=self.packed_transposed,
            tier_spec=self.tier_spec,
        )

    def to(self, *args: Any, **kwargs: Any) -> ActuatorGGUFExpertParam:
        if self.is_meta:
            return self
        device, _, non_blocking, _ = torch._C._nn._parse_to(*args, **kwargs)
        if device is None or torch.device(device) == self.device:
            return self
        scales = (
            self.packed_scales.to(device, non_blocking=non_blocking)
            if isinstance(self.packed_scales, torch.Tensor)
            else self.packed_scales
        )
        return self._clone_with(self.data.to(device, non_blocking=non_blocking), scales)

    def detach(self) -> ActuatorGGUFExpertParam:
        return self._clone_with(torch.Tensor.detach(self), self.packed_scales)

    def __deepcopy__(self, memo: Any) -> ActuatorGGUFExpertParam:
        del memo
        scales = (
            self.packed_scales.clone()
            if isinstance(self.packed_scales, torch.Tensor)
            else self.packed_scales
        )
        return self._clone_with(self.data.clone(), scales)

    def __reduce_ex__(self, protocol: Any) -> Any:
        del protocol
        return (
            _rebuild_gguf_expert_param,
            (
                self.data,
                self.ggml_type,
                tuple(self.logical_shape),
                self.compute_dtype,
                self.packed_scales,
                self.packed_transposed,
                self.tier_spec,
            ),
        )

    def __repr__(self) -> str:
        spec = get_ggml_format(self.ggml_type)
        return (
            f"ActuatorGGUFExpertParam(logical_shape={tuple(self.logical_shape)}, "
            f"ggml_type={spec.name}, device={self.device})"
        )


def _rebuild_gguf_expert_param(
    data: torch.Tensor,
    ggml_type: int,
    logical_shape: tuple[int, ...],
    compute_dtype: torch.dtype,
    packed_scales: Any,
    packed_transposed: bool,
    tier_spec: TensorTierSpec | None,
) -> ActuatorGGUFExpertParam:
    return ActuatorGGUFExpertParam(
        data,
        ggml_type=ggml_type,
        logical_shape=logical_shape,
        compute_dtype=compute_dtype,
        packed_scales=packed_scales,
        packed_transposed=packed_transposed,
        tier_spec=tier_spec,
    )


def _apply_packed_expert_proj(
    mod: Any, name: str, x_sorted: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    weight = getattr(mod, name)
    is_t = bool(getattr(weight, "packed_transposed", getattr(mod, "is_transposed", False)))
    counts_list = counts.detach().to("cpu").tolist()

    if is_packed_expert_param(weight):
        p_shape = (
            weight.packed_shape
            if hasattr(weight, "packed_shape")
            else (
                (
                    int(weight.logical_shape[0]),
                    int(weight.logical_shape[2]),
                    int(weight.logical_shape[1]),
                )
                if is_t
                else tuple(int(d) for d in weight.logical_shape)
            )
        )
        out = gguf_grouped_mm(
            x_sorted,
            weight.data,
            counts,
            weight.ggml_type,
            p_shape,
            compute_dtype=x_sorted.dtype,
            weight_scale=getattr(weight, "packed_scales", None),
        )
    else:
        out_dim = weight.shape[2] if is_t else weight.shape[1]
        out = torch.empty(
            (x_sorted.shape[0], out_dim), dtype=x_sorted.dtype, device=x_sorted.device
        )
        w_cast = weight.to(device=x_sorted.device, dtype=x_sorted.dtype)
        pos = 0
        for e_idx, cnt in enumerate(counts_list):
            c = int(cnt)
            if c > 0:
                out[pos : pos + c] = torch.mm(
                    x_sorted[pos : pos + c], w_cast[e_idx] if is_t else w_cast[e_idx].t()
                )
                pos += c

    bias_param = getattr(mod, f"{name}_bias", None)
    if isinstance(bias_param, torch.Tensor):
        b_cast = bias_param.to(device=out.device, dtype=out.dtype)
        bias_parts = [
            b_cast[e_idx].unsqueeze(0).expand(int(cnt), -1)
            for e_idx, cnt in enumerate(counts_list)
            if int(cnt) > 0
        ]
        if bias_parts:
            out = out + torch.cat(bias_parts, dim=0)

    lora = getattr(mod, f"{name}_lora", None)
    if lora is not None:
        lhs, rhs, scaling = lora
        delta_parts: list[torch.Tensor] = []
        pos = 0
        for e_idx, cnt in enumerate(counts_list):
            c = int(cnt)
            if c > 0:
                x_e = x_sorted[pos : pos + c]
                l_e = lhs[e_idx].to(device=x_e.device, dtype=x_e.dtype)
                r_e = rhs[e_idx].to(device=x_e.device, dtype=x_e.dtype)
                d_e = (
                    torch.mm(torch.mm(x_e, l_e), r_e)
                    if is_t
                    else torch.mm(torch.mm(x_e, r_e.t()), l_e.t())
                )
                delta_parts.append(d_e)
                pos += c
        if delta_parts:
            out = out + scaling * torch.cat(delta_parts, dim=0)
    return out


def _packed_experts_forward(
    self: Any, hidden_states: torch.Tensor, *args: Any, **kwargs: Any
) -> torch.Tensor:
    """Active-expert ``gguf_grouped_mm`` forward for generic HF ``*Experts`` modules."""
    top_k_index = (
        args[0]
        if len(args) >= 1
        else next(
            (
                kwargs[k]
                for k in ("top_k_index", "router_indices", "selected_experts", "topk_indices")
                if kwargs.get(k) is not None
            ),
            None,
        )
    )
    top_k_weights = (
        args[1]
        if len(args) >= 2
        else next(
            (
                kwargs[k]
                for k in ("top_k_weights", "routing_weights", "topk_weights")
                if kwargs.get(k) is not None
            ),
            None,
        )
    )
    if top_k_index is None or top_k_weights is None:
        raise ValueError(
            f"{type(self).__name__} packed forward requires routing indices and weights."
        )

    orig_shape = hidden_states.shape
    x_flat = hidden_states.reshape(-1, orig_shape[-1])
    num_tokens, hidden_dim = x_flat.shape

    ref_param = next(
        (
            getattr(self, k)
            for k in ("down_proj", "gate_up_proj", "gate_proj")
            if getattr(self, k, None) is not None
        ),
        None,
    )
    if getattr(self, "num_experts", None) is not None:
        num_experts = int(self.num_experts)
    elif ref_param is not None:
        num_experts = int(
            ref_param.logical_shape[0]
            if hasattr(ref_param, "logical_shape")
            else ref_param.shape[0]
        )
    else:
        raise ValueError(f"Could not determine num_experts on {type(self).__name__}.")

    idx_2d = top_k_index.reshape(num_tokens, -1)
    top_k = int(idx_2d.shape[-1])
    if top_k_weights.ndim >= 2 and top_k_weights.shape[-1] == num_experts and top_k != num_experts:
        w_2d = top_k_weights.reshape(num_tokens, num_experts).gather(
            1, idx_2d.clamp(0, num_experts - 1).long()
        )
    else:
        w_2d = top_k_weights.reshape(num_tokens, top_k)

    flat_ids = idx_2d.reshape(-1)
    flat_w = w_2d.reshape(-1)
    valid_mask = (flat_ids >= 0) & (flat_ids < num_experts)
    all_valid = bool(valid_mask.all().item())
    if all_valid:
        expert_ids, perm = torch.sort(flat_ids)
        tok_indices = perm // top_k
        x_sorted = x_flat[perm // top_k]
        w_sorted = flat_w[perm]
    else:
        valid_pos = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
        if valid_pos.numel() == 0:
            return torch.zeros_like(hidden_states)
        expert_ids, perm = torch.sort(flat_ids[valid_pos])
        orig_flat_pos = valid_pos[perm]
        tok_indices = orig_flat_pos // top_k
        x_sorted = x_flat[tok_indices]
        w_sorted = flat_w[orig_flat_pos]

    counts = torch.bincount(expert_ids.long(), minlength=num_experts).to(torch.int32)
    has_fused = (
        "gate_up_proj" in getattr(self, "_parameters", {})
        and getattr(self, "gate_up_proj", None) is not None
    )
    if has_fused:
        gate_up = _apply_packed_expert_proj(self, "gate_up_proj", x_sorted, counts)
        apply_gate = getattr(self, "_apply_gate", None)
        if callable(apply_gate):
            act = apply_gate(gate_up)
        elif getattr(self, "alpha", None) is not None and getattr(self, "limit", None) is not None:
            gate = gate_up[..., ::2].clamp(max=float(self.limit))
            up = gate_up[..., 1::2].clamp(min=-float(self.limit), max=float(self.limit))
            act = (up + 1.0) * (gate * torch.sigmoid(gate * float(self.alpha)))
        else:
            gate, up = gate_up.chunk(2, dim=-1)
            act = getattr(self, "act_fn", F.silu)(gate) * up
    else:
        gate = _apply_packed_expert_proj(self, "gate_proj", x_sorted, counts)
        up = _apply_packed_expert_proj(self, "up_proj", x_sorted, counts)
        apply_gate = getattr(self, "_apply_gate", None)
        if getattr(self, "alpha", None) is not None and getattr(self, "limit", None) is not None:
            gate = gate.clamp(max=float(self.limit))
            up = up.clamp(min=-float(self.limit), max=float(self.limit))
            act = (up + 1.0) * (gate * torch.sigmoid(gate * float(self.alpha)))
        elif callable(apply_gate) and getattr(apply_gate, "__name__", "") != "_default_apply_gate":
            act = apply_gate(torch.cat((gate, up), dim=-1))
        else:
            limit = float(getattr(self, "swiglu_limit", 0.0) or 0.0)
            if limit > 0.0:
                gate = gate.clamp(max=limit)
                up = up.clamp(min=-limit, max=limit)
            act = getattr(self, "act_fn", F.silu)(gate) * up

    down = _apply_packed_expert_proj(self, "down_proj", act.to(x_flat.dtype), counts)
    weighted = down * w_sorted.to(device=down.device, dtype=down.dtype).unsqueeze(-1)
    if all_valid:
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(perm.numel(), device=perm.device)
        out = weighted[inv].view(num_tokens, top_k, hidden_dim).sum(dim=1)
    else:
        out = torch.zeros((num_tokens, hidden_dim), dtype=weighted.dtype, device=weighted.device)
        out.index_add_(0, tok_indices, weighted)
    return out.to(hidden_states.dtype).reshape(orig_shape)


def _swap_v_head_dims(
    tensor: torch.Tensor, dim: int, d0: int, d1: int, head_dim: int
) -> torch.Tensor:
    shape = list(tensor.shape)
    if dim < 0:
        dim += len(shape)
    new_shape = shape[:dim] + [d0, d1, head_dim] + shape[dim + 1 :]
    perm = list(range(len(new_shape)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return tensor.reshape(*new_shape).permute(*perm).contiguous().reshape(*shape)


def _untile_v_heads(
    tensor: torch.Tensor, dim: int, num_k_heads: int, num_v_per_k: int, head_dim: int
) -> torch.Tensor:
    return _swap_v_head_dims(tensor, dim, num_v_per_k, num_k_heads, head_dim)


def _retile_v_heads(
    tensor: torch.Tensor, dim: int, num_k_heads: int, num_v_per_k: int, head_dim: int
) -> torch.Tensor:
    return _swap_v_head_dims(tensor, dim, num_k_heads, num_v_per_k, head_dim)


def _install_tiled_v_head_hooks(model: Any, arch: str, config: Any) -> int:
    """Align tiled V-head linear-attention projections with HF's grouped V-head layout."""
    if arch not in _TILED_V_HEAD_ARCHS:
        return 0
    num_k = int(getattr(config, "linear_num_key_heads", 0) or 0)
    num_v = int(getattr(config, "linear_num_value_heads", 0) or 0)
    head_k = int(getattr(config, "linear_key_head_dim", 0) or 0)
    head_v = int(getattr(config, "linear_value_head_dim", 0) or 0)
    if num_k <= 0 or num_v <= num_k or num_v % num_k != 0 or head_k <= 0 or head_v <= 0:
        return 0
    r = num_v // num_k
    qk_dim = 2 * num_k * head_k

    patched = 0
    for mod in model.modules():
        if not all(
            hasattr(mod, a)
            for a in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")
        ):
            continue
        if getattr(mod, "_actuator_tiled_v_hooked", False):
            continue

        def _make_qkv_hook(_qk: int = qk_dim, _nk: int = num_k, _r: int = r, _hv: int = head_v):
            def _hook(_m: Any, _inp: Any, out: torch.Tensor) -> torch.Tensor:
                return torch.cat(
                    (out[..., :_qk], _untile_v_heads(out[..., _qk:], -1, _nk, _r, _hv)), dim=-1
                )

            return _hook

        def _make_untile_hook(_nk: int = num_k, _r: int = r, _hd: int = 1):
            def _hook(_m: Any, _inp: Any, out: torch.Tensor) -> torch.Tensor:
                return _untile_v_heads(out, -1, _nk, _r, _hd)

            return _hook

        def _make_out_pre_hook(_nk: int = num_k, _r: int = r, _hv: int = head_v):
            def _pre(_m: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
                if not args or not isinstance(args[0], torch.Tensor):
                    return args
                return (_retile_v_heads(args[0], -1, _nk, _r, _hv), *args[1:])

            return _pre

        mod.in_proj_qkv.register_forward_hook(_make_qkv_hook())
        mod.in_proj_z.register_forward_hook(_make_untile_hook(num_k, r, head_v))
        mod.in_proj_b.register_forward_hook(_make_untile_hook(num_k, r, 1))
        mod.in_proj_a.register_forward_hook(_make_untile_hook(num_k, r, 1))
        mod.out_proj.register_forward_pre_hook(_make_out_pre_hook())
        mod._actuator_tiled_v_hooked = True
        patched += 1
    return patched


def install_packed_gguf_experts(model: Any) -> dict[str, Any]:
    """Patch generic HF ``*Experts`` modules holding ``ActuatorGGUFExpertParam``s to use ``gguf_grouped_mm``."""
    patched: list[str] = []
    skipped_native: list[str] = []
    for mod_name, mod in model.named_modules():
        if (
            getattr(mod, "_actuator_native_packed_experts", False)
            or type(mod).__name__ == "DeepseekV41Experts"
        ):
            skipped_native.append(mod_name)
            continue
        own_params = getattr(mod, "_parameters", None)
        if not isinstance(own_params, dict):
            continue
        has_gguf_expert = any(
            isinstance(own_params.get(k), ActuatorGGUFExpertParam)
            or (
                is_packed_expert_param(own_params.get(k))
                and hasattr(own_params.get(k), "ggml_type")
            )
            for k in ("gate_up_proj", "gate_proj", "up_proj", "down_proj")
        )
        if not has_gguf_expert:
            continue
        if not getattr(mod, "_actuator_packed_gguf_experts", False):
            mod.forward = types.MethodType(_packed_experts_forward, mod)
            mod._actuator_packed_gguf_experts = True
        patched.append(mod_name)
    return {
        "active": bool(patched),
        "modules": len(patched),
        "patched": patched,
        "skipped_native": skipped_native,
    }
