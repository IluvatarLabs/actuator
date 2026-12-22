"""Memory-bounded chunked PyTorch KL fallbacks for CPU, MPS, fp16, or non-Triton CUDA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


def _as_device_divisor(value: Any, device: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=torch.float32).reshape(()).clamp_min(1.0)
    return torch.tensor(float(max(value, 1)), dtype=torch.float32, device=device)


@dataclass(frozen=True)
class _KLTorchCfg:
    rows: int
    kl_coef: float
    temperature: float
    forward_kl: bool
    need_grad: bool
    softcap: float


def _resolve_kl_weights(
    h_pol: Any, h_ref: Any, weight: Any, ref_weight: Any, *, detach_ref: bool = False
) -> tuple[Any, Any, Any, Any]:
    full_w = weight.full_tensor() if hasattr(weight, "full_tensor") else weight
    if ref_weight is None:
        full_wr = None
    elif ref_weight is weight:
        full_wr = full_w.detach() if detach_ref else full_w
    else:
        if detach_ref:
            with torch.no_grad():
                full_wr = (
                    ref_weight.full_tensor() if hasattr(ref_weight, "full_tensor") else ref_weight
                ).detach()
        else:
            full_wr = ref_weight.full_tensor() if hasattr(ref_weight, "full_tensor") else ref_weight
    w_pol = full_w if full_w.dtype == h_pol.dtype else full_w.to(h_pol.dtype)
    h_ref_d = h_ref.detach()
    if full_wr is None:
        w_ref = w_pol.detach() if detach_ref else w_pol
    else:
        w_ref = full_wr if full_wr.dtype == h_ref_d.dtype else full_wr.to(h_ref_d.dtype)
    if h_ref_d.dtype != w_ref.dtype:
        h_ref_d = h_ref_d.to(w_ref.dtype)
    return full_w, w_pol, h_ref_d, w_ref


class _ChunkedTorchKL(torch.autograd.Function):
    """Memory-bounded chunked PyTorch KL fallback for CPU, MPS, fp16, or non-Triton CUDA."""

    @staticmethod
    def forward(
        ctx: Any,
        h_pol: Any,
        h_ref: Any,
        weight: Any,
        ref_weight: Any,
        mask: Any,
        kl_divisor: Any,
        cfg: _KLTorchCfg,
    ) -> Any:
        import torch.nn.functional as F

        positions = h_pol.size(0)
        if positions == 0:
            zero = h_pol.new_zeros((), dtype=torch.float32)
            zero_f32 = torch.zeros((), dtype=torch.float32, device=h_pol.device)
            if cfg.need_grad:
                ctx.save_for_backward(torch.zeros_like(h_pol))
                ctx.input_dtype = h_pol.dtype
            ctx.mark_non_differentiable(zero_f32)
            return zero, zero_f32

        full_w, w_pol, h_ref_d, w_ref = _resolve_kl_weights(h_pol, h_ref, weight, ref_weight)
        fp16_autocast = (
            torch.is_autocast_enabled(h_pol.device.type)
            and torch.get_autocast_dtype(h_pol.device.type) == torch.float16
        )
        keep_fp32_grad = cfg.need_grad and (h_pol.dtype == torch.float16 or fp16_autocast)
        grad_dtype = torch.float32 if keep_fp32_grad else h_pol.dtype
        gradient = (
            torch.empty(h_pol.shape, dtype=grad_dtype, device=h_pol.device)
            if cfg.need_grad
            else None
        )
        w_grad = full_w.float() if keep_fp32_grad else w_pol

        kl_div_f32 = _as_device_divisor(kl_divisor, h_pol.device)
        beta_t_inv_kl = kl_div_f32.reciprocal() * (float(cfg.kl_coef) * float(cfg.temperature))
        inv_t = 1.0 / float(cfg.temperature)
        do_softcap = cfg.softcap > 0.0
        chunk_limit = max(1, int(cfg.rows))
        kl_sum = torch.zeros((), dtype=torch.float32, device=h_pol.device)

        with torch.no_grad():
            for start in range(0, positions, chunk_limit):
                end = min(start + chunk_limit, positions)
                raw_p = torch.mm(h_pol[start:end], w_pol.t()).float()
                raw_r = torch.mm(h_ref_d[start:end], w_ref.t()).float()
                if do_softcap:
                    t_p = torch.tanh(raw_p / cfg.softcap)
                    z_p = cfg.softcap * t_p
                    d_cap = 1.0 - t_p * t_p
                    z_r = cfg.softcap * torch.tanh(raw_r / cfg.softcap)
                else:
                    z_p = raw_p
                    d_cap = 1.0
                    z_r = raw_r
                log_p = F.log_softmax(z_p * inv_t, dim=-1)
                log_r = F.log_softmax(z_r * inv_t, dim=-1)
                m = mask[start:end].to(dtype=torch.float32)

                if cfg.forward_kl:
                    q = log_r.exp()
                    kl_tok = (q * (log_r - log_p)).sum(dim=-1)
                    g = (
                        (log_p.exp() - q) * d_cap * (m * beta_t_inv_kl).unsqueeze(1)
                        if cfg.need_grad
                        else None
                    )
                else:
                    p = log_p.exp()
                    diff = log_p - log_r
                    kl_tok = (p * diff).sum(dim=-1)
                    g = (
                        p * (diff - kl_tok.unsqueeze(1)) * d_cap * (m * beta_t_inv_kl).unsqueeze(1)
                        if cfg.need_grad
                        else None
                    )

                kl_sum = kl_sum + (kl_tok * m).sum()
                if cfg.need_grad and g is not None and gradient is not None:
                    if keep_fp32_grad:
                        with torch.amp.autocast(device_type=h_pol.device.type, enabled=False):
                            gradient[start:end] = torch.mm(g.float(), w_grad)
                    else:
                        gradient[start:end] = torch.mm(g.to(w_grad.dtype), w_grad)
                del raw_p, raw_r, z_p, z_r, log_p, log_r

        if cfg.need_grad:
            ctx.save_for_backward(gradient)
            ctx.input_dtype = h_pol.dtype
        scale_t2 = float(cfg.temperature * cfg.temperature) if cfg.temperature != 1.0 else 1.0
        kl_sum_scaled = kl_sum * scale_t2
        loss = (kl_sum_scaled / kl_div_f32) * float(cfg.kl_coef)
        ctx.mark_non_differentiable(kl_sum_scaled)
        return loss, kl_sum_scaled

    @staticmethod
    def backward(ctx: Any, grad_loss: Any, _: Any) -> Any:
        (gradient,) = ctx.saved_tensors
        return (gradient * grad_loss).to(ctx.input_dtype), None, None, None, None, None, None


def _chunked_torch_kl_trainable_head(
    h_pol: Any,
    h_ref: Any,
    weight: Any,
    ref_weight: Any,
    mask: Any,
    kl_divisor: Any,
    cfg: _KLTorchCfg,
) -> tuple[Any, Any]:
    """Differentiable memory-bounded chunked PyTorch KL fallback when ``weight.requires_grad`` is true."""
    import torch.nn.functional as F
    import torch.utils.checkpoint as _ckpt

    full_w, w_pol, h_ref_d, w_ref = _resolve_kl_weights(
        h_pol, h_ref, weight, ref_weight, detach_ref=True
    )
    need_grad = torch.is_grad_enabled() and (h_pol.requires_grad or full_w.requires_grad)
    positions = h_pol.size(0)
    if positions == 0:
        zero = (
            (h_pol.sum().float() * 0.0 + full_w.sum().float() * 0.0)
            if need_grad
            else h_pol.new_zeros((), dtype=torch.float32)
        )
        return zero, torch.zeros((), dtype=torch.float32, device=h_pol.device)

    kl_div_f32 = _as_device_divisor(kl_divisor, h_pol.device)
    inv_t = 1.0 / float(cfg.temperature)
    do_softcap = cfg.softcap > 0.0
    chunk_limit = max(1, int(cfg.rows))

    def _chunk_kl(hp: Any, wp: Any, hr: Any, wr: Any, m_chunk: Any) -> Any:
        z_p = torch.mm(hp, wp.t()).float()
        with torch.no_grad():
            z_r = torch.mm(hr, wr.t()).float()
            if do_softcap:
                z_r = cfg.softcap * torch.tanh(z_r / cfg.softcap)
            log_r = F.log_softmax(z_r * inv_t, dim=-1)
        if do_softcap:
            z_p = cfg.softcap * torch.tanh(z_p / cfg.softcap)
        log_p = F.log_softmax(z_p * inv_t, dim=-1)
        m_f = m_chunk.to(dtype=torch.float32)
        kl_tok = (
            (log_r.exp() * (log_r - log_p)).sum(dim=-1)
            if cfg.forward_kl
            else (log_p.exp() * (log_p - log_r)).sum(dim=-1)
        )
        return (kl_tok * m_f).sum()

    kl_sum: Any = None
    for start in range(0, positions, chunk_limit):
        end = min(start + chunk_limit, positions)
        args = (h_pol[start:end], w_pol, h_ref_d[start:end], w_ref, mask[start:end])
        chunk_val = (
            _ckpt.checkpoint(_chunk_kl, *args, use_reentrant=False)
            if need_grad
            else _chunk_kl(*args)
        )
        kl_sum = chunk_val if kl_sum is None else kl_sum + chunk_val

    scale_t2 = float(cfg.temperature * cfg.temperature) if cfg.temperature != 1.0 else 1.0
    kl_sum_scaled = kl_sum * scale_t2
    return (kl_sum_scaled / kl_div_f32) * float(cfg.kl_coef), kl_sum_scaled.detach()
