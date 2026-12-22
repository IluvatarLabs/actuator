"""SFT and DPO fused cross-entropy & KL Triton kernels (``fused_loss``).

TRL installation & forward routing live in :mod:`._loss_install`; PyTorch KL fallbacks
and packed-GGUF/dense chunked causal-LM losses live in :mod:`._loss_packed`.
"""

from __future__ import annotations

import importlib.util
import math
from typing import Any

import torch

from actuator.adapters.trl.fastpath._loss_install import (
    _ROW_BYTES,
    _divisor as _divisor,
    _has_fused_forward as _has_fused_forward,
    _head_problem as _head_problem,
    _logit_scale_of as _logit_scale_of,
    _moe_aux_loss as _moe_aux_loss,
    _softcap_of as _softcap_of,
    install,
)
from actuator.adapters.trl.fastpath._loss_packed import (
    _ChunkedTorchKL,
    _KLTorchCfg,
    _PackedFusedCfg,
    _as_device_divisor,
    _chunked_torch_kl_trainable_head,
    _packed_chunked_fused_outputs_impl,
    _project_packed_head_tiled,
    packed_chunked_causal_lm_loss,
)
from actuator.errors import ActuatorDefect

__all__ = [
    "_project_packed_head_tiled",
    "fused_chunked_kl_loss",
    "fused_token_nll",
    "install",
    "packed_chunked_causal_lm_loss",
    "packed_chunked_fused_outputs",
    "packed_chunked_per_token_logps",
]

_BLOCK = 4096
_KERNEL: Any = None
_KL_KERNEL: Any = None


def fused_token_nll(
    hidden: Any,
    weight: Any,
    targets: Any,
    *,
    softcap: float = 0.0,
) -> Any:
    """Single-pass no-grad per-token NLL (float32) via the chunked Triton kernel.

    Skips gradient writes, entropy computation, and full-vocabulary logit materialization.
    Caller must supply CUDA ``hidden`` ``[positions, H]``, 2-D ``weight`` ``[V, H]`` with
    matching dtype (or convertible via ``to(hidden.dtype)``), and 1-D ``targets`` ``[positions]``.
    """
    global _KERNEL
    full_weight = weight.full_tensor() if hasattr(weight, "full_tensor") else weight
    positions = hidden.size(0)
    if positions == 0:
        return torch.empty((0,), dtype=torch.float32, device=hidden.device)
    if _KERNEL is None:
        _KERNEL = _build_kernel()
    vocab = full_weight.size(0)
    w = full_weight if full_weight.dtype == hidden.dtype else full_weight.to(hidden.dtype)
    rows = max(1, _ROW_BYTES // hidden.dtype.itemsize)
    chunks = -(-positions // rows)
    size = -(-positions // chunks)
    targets_c = targets.contiguous()
    per_row = torch.empty((1, positions), dtype=torch.float32, device=hidden.device)
    inverse = torch.ones((), dtype=torch.float32, device=hidden.device)
    do_softcap = softcap > 0.0
    cap_val = float(softcap) if do_softcap else 1.0
    kernel = _KERNEL
    with torch.no_grad(), torch.cuda.device(hidden.device):
        for start in range(0, positions, size):
            end = min(start + size, positions)
            logits = torch.mm(hidden[start:end], w.t())
            kernel[(end - start,)](
                logits,
                targets_c,
                inverse,
                per_row,
                start,
                positions,
                logits.stride(0),
                vocab,
                cap_val,
                DO_SOFTCAP=do_softcap,
                COMPUTE_GRAD=False,
                COMPUTE_ENTROPY=False,
                COMPUTE_MEAN_LOGIT=False,
                BLOCK=_BLOCK,
                num_warps=8,
            )
            del logits
    return per_row[0]


class _FusedCrossEntropy(torch.autograd.Function):
    """Chunked cross-entropy with hidden-state gradient computed in forward, supporting
    ``final_logit_softcapping`` (``cap * tanh(logits / cap)``) and FSDP2 sharded weights."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden: Any,
        weight: Any,
        targets: Any,
        divisor: Any,
        per_token: bool,
        need: bool,
        softcap: float = 0.0,
        compute_entropy: bool = True,
        compute_mean_logit: bool = False,
    ) -> Any:
        full_weight = weight.full_tensor() if hasattr(weight, "full_tensor") else weight
        positions = hidden.size(0)
        vocab = full_weight.size(0)
        dev_type = hidden.device.type
        compute_dtype = (
            torch.get_autocast_dtype(dev_type)
            if torch.is_autocast_enabled(dev_type)
            else hidden.dtype
        )
        h = hidden if hidden.dtype == compute_dtype else hidden.to(compute_dtype)
        w = full_weight if full_weight.dtype == compute_dtype else full_weight.to(compute_dtype)
        rows = max(1, _ROW_BYTES // compute_dtype.itemsize)
        gradient = torch.empty_like(h) if need else None
        nll_only = per_token and not need and not compute_entropy and not compute_mean_logit
        num_rows = 1 if nll_only else (4 if compute_mean_logit else 3)
        per_row = torch.empty((num_rows, positions), dtype=torch.float32, device=hidden.device)
        inverse = divisor.to(torch.float32).reciprocal()
        chunks = -(-positions // rows)
        size = -(-positions // chunks) if chunks else 1
        kernel = _KERNEL
        do_softcap = softcap > 0.0
        cap_val = float(softcap) if do_softcap else 1.0
        with torch.cuda.device(hidden.device):
            for start in range(0, positions, size):
                end = min(start + size, positions)
                logits = torch.mm(h[start:end], w.t())
                kernel[(end - start,)](
                    logits,
                    targets,
                    inverse,
                    per_row,
                    start,
                    positions,
                    logits.stride(0),
                    vocab,
                    cap_val,
                    DO_SOFTCAP=do_softcap,
                    COMPUTE_GRAD=need,
                    COMPUTE_ENTROPY=compute_entropy,
                    COMPUTE_MEAN_LOGIT=compute_mean_logit,
                    BLOCK=_BLOCK,
                    num_warps=8,
                )
                if need:
                    gradient[start:end] = torch.mm(logits, w)
                del logits
        ctx.per_token = per_token
        ctx.hidden_dtype = hidden.dtype
        if need:
            ctx.save_for_backward(gradient)
        if per_token:
            losses = per_row[0] if nll_only else per_row[0].clone()
            entropies = per_row[1].clone() if compute_entropy else None
            is_top1 = per_row[2].ne(0.0) if (need or compute_entropy) else None
            mean_logits = per_row[3].clone() if compute_mean_logit else None
            non_diff = tuple(x for x in (entropies, is_top1, mean_logits) if x is not None)
            if non_diff:
                ctx.mark_non_differentiable(*non_diff)
            return losses, entropies, is_top1, mean_logits
        sums = per_row.sum(dim=1)
        ctx.mark_non_differentiable(sums)
        return sums[0] / divisor, sums

    @staticmethod
    def backward(ctx: Any, grad: Any, *_: Any) -> Any:
        (gradient,) = ctx.saved_tensors
        if ctx.per_token:
            scaled = (gradient * grad.unsqueeze(1)).to(ctx.hidden_dtype)
        else:
            scaled = (gradient * grad).to(ctx.hidden_dtype)
        return scaled, None, None, None, None, None, None, None, None


def _trial(dtype: Any, vocab: int, device: Any, *, softcap: float = 0.0) -> str | None:
    """Build the kernel and run it once on one row of ``vocab`` logits in ``dtype``."""
    global _KERNEL
    do_softcap = softcap > 0.0
    cap_val = float(softcap) if do_softcap else 1.0
    try:
        if _KERNEL is None:
            _KERNEL = _build_kernel()
        with torch.cuda.device(device):
            logits = torch.zeros((1, vocab), dtype=dtype, device=device)
            per_row = torch.empty((4, 1), dtype=torch.float32, device=device)
            _KERNEL[(1,)](
                logits,
                torch.zeros(1, dtype=torch.int64, device=device),
                torch.ones((), dtype=torch.float32, device=device),
                per_row,
                0,
                1,
                logits.stride(0),
                vocab,
                cap_val,
                DO_SOFTCAP=do_softcap,
                COMPUTE_GRAD=True,
                COMPUTE_ENTROPY=True,
                COMPUTE_MEAN_LOGIT=True,
                BLOCK=_BLOCK,
                num_warps=8,
            )
            torch.cuda.synchronize(device)
    except Exception as error:  # noqa: BLE001 - a kernel that cannot run here is the reason
        lines = str(error).strip().splitlines()
        return f"{type(error).__name__}: {lines[0][:200]}" if lines else type(error).__name__
    return None


def _build_kernel() -> Any:
    """The Triton row kernel with optional compile-time ``final_logit_softcapping``,
    per-row ``mean_logits``, and single-pass no-grad / no-entropy fast path."""
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit(do_not_specialize=["first", "count"])
    def cross_entropy_rows(
        logits,
        targets,
        inverse,
        out,
        first,
        count,
        stride,
        vocab,
        softcap,
        DO_SOFTCAP: tl.constexpr,
        COMPUTE_GRAD: tl.constexpr,
        COMPUTE_ENTROPY: tl.constexpr,
        COMPUTE_MEAN_LOGIT: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        base = logits + row * stride
        position = first + row
        target = tl.load(targets + position)
        columns = tl.arange(0, BLOCK)
        if target == -100:
            if COMPUTE_GRAD:
                for start in range(0, vocab, BLOCK):
                    at = start + columns
                    tl.store(base + at, tl.zeros([BLOCK], logits.dtype.element_ty), mask=at < vocab)
            tl.store(out + position, 0.0)
            if COMPUTE_GRAD or COMPUTE_ENTROPY:
                tl.store(out + count + position, 0.0)
                tl.store(out + 2 * count + position, 0.0)
            if COMPUTE_MEAN_LOGIT:
                tl.store(out + 3 * count + position, 0.0)
        else:
            largest = float("-inf")
            total = 0.0
            best = 0
            z_sum = 0.0
            for start in range(0, vocab, BLOCK):
                at = start + columns
                inside = at < vocab
                raw = tl.load(base + at, mask=inside, other=0.0).to(tl.float32)
                if DO_SOFTCAP:
                    z_val = softcap * libdevice.tanh(raw / softcap)
                else:
                    z_val = raw
                if COMPUTE_MEAN_LOGIT:
                    z_sum += tl.sum(tl.where(inside, z_val, 0.0), 0)
                z = tl.where(inside, z_val, float("-inf"))
                if COMPUTE_GRAD or COMPUTE_ENTROPY:
                    block_largest, block_best = tl.max(z, 0, return_indices=True)
                    best = tl.where(block_largest > largest, start + block_best, best)
                else:
                    block_largest = tl.max(z, 0)
                grown = tl.maximum(largest, block_largest)
                total = total * tl.exp(largest - grown) + tl.sum(tl.exp(z - grown), 0)
                largest = grown
            lse = largest + tl.log(total)
            picked = tl.load(base + target).to(tl.float32)
            if DO_SOFTCAP:
                picked = softcap * libdevice.tanh(picked / softcap)
            tl.store(out + position, lse - picked)
            if COMPUTE_MEAN_LOGIT:
                tl.store(out + 3 * count + position, z_sum / vocab)
            if COMPUTE_GRAD or COMPUTE_ENTROPY:
                scale = tl.load(inverse)
                entropy = 0.0
                for start in range(0, vocab, BLOCK):
                    at = start + columns
                    inside = at < vocab
                    raw = tl.load(base + at, mask=inside, other=0.0).to(tl.float32)
                    if DO_SOFTCAP:
                        t = libdevice.tanh(raw / softcap)
                        z = softcap * t
                        d_cap = 1.0 - t * t
                    else:
                        z = raw
                        d_cap = 1.0
                    log_p = z - lse
                    p = tl.exp(log_p)
                    if COMPUTE_ENTROPY:
                        entropy += tl.sum(tl.where(inside & (p > 0.0), p * log_p, 0.0), 0)
                    if COMPUTE_GRAD:
                        g = tl.where(at == target, p - 1.0, p) * d_cap * scale
                        tl.store(base + at, g.to(logits.dtype.element_ty), mask=inside)
                tl.store(out + count + position, -entropy)
                tl.store(out + 2 * count + position, (best == target).to(tl.float32))

    return cross_entropy_rows


def _loss_with_kl(
    h_pol: Any,
    h_ref: Any,
    weight: Any,
    labels: Any,
    shift_labels: Any,
    attention_mask: Any,
    num_items: Any,
    rows: int,
    *,
    kl_coef: float,
    temperature: float = 1.0,
    direction: str = "forward",
    kl_ignore_index: int = -100,
    softcap: float = 0.0,
    ref_weight: Any = None,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Fused chunked ``CE + beta * T^2 * KL`` plus TRL counts and unnormalized scaled KL sum."""
    if weight.requires_grad:
        raise ActuatorDefect(
            "_loss_with_kl requires a frozen output head (weight.requires_grad=False); "
            "use fused_chunked_kl_loss for trainable output heads"
        )
    if labels is None and shift_labels is None:
        raise ValueError("_loss_with_kl requires labels or shift_labels")
    if shift_labels is None:
        targets = torch.nn.functional.pad(labels, (0, 1), value=-100)[..., 1:]
        if kl_ignore_index == -100:
            kl_mask = targets != -100
        else:
            kl_targets = torch.nn.functional.pad(labels, (0, 1), value=kl_ignore_index)[..., 1:]
            kl_mask = kl_targets != kl_ignore_index
        if attention_mask is not None and attention_mask.ndim == labels.ndim:
            shifted_attn = torch.nn.functional.pad(attention_mask, (0, 1), value=0)[..., 1:]
            kl_mask = kl_mask & shifted_attn.bool()
    else:
        targets = shift_labels
        kl_mask = targets != kl_ignore_index
        if (
            attention_mask is not None
            and attention_mask.ndim == targets.ndim
            and attention_mask.shape == kl_mask.shape
        ):
            kl_mask = kl_mask & attention_mask.bool()

    targets_flat = targets.reshape(-1).contiguous()
    kl_mask_flat = kl_mask.reshape(-1).to(torch.uint8).contiguous()
    counted = (targets_flat != -100).sum()
    kl_counted = kl_mask_flat.sum(dtype=torch.int64)
    ce_divisor = _as_device_divisor(counted if num_items is None else num_items, h_pol.device)
    kl_divisor = _as_device_divisor(kl_counted if num_items is None else num_items, h_pol.device)

    loss, sums = _FusedCrossEntropyKL.apply(
        h_pol.reshape(-1, h_pol.size(-1)),
        h_ref.detach().reshape(-1, h_ref.size(-1)),
        weight,
        ref_weight,
        targets_flat,
        kl_mask_flat,
        ce_divisor,
        kl_divisor,
        rows,
        float(kl_coef),
        float(temperature),
        direction == "forward",
        True,
        torch.is_grad_enabled() and h_pol.requires_grad,
        float(softcap),
        True,
    )
    return loss, sums[2], sums[1], counted, sums[3], kl_counted


class _FusedCrossEntropyKL(torch.autograd.Function):
    """Chunked logitless Triton ``CE + beta * T^2 * KL`` with hidden-state gradient computed in
    the forward pass (exact Forward KL in 2 passes, exact Reverse KL in 3 passes)."""

    @staticmethod
    def forward(
        ctx: Any,
        h_pol: Any,
        h_ref: Any,
        weight: Any,
        ref_weight: Any,
        targets: Any,
        kl_mask: Any,
        ce_divisor: Any,
        kl_divisor: Any,
        rows: int,
        kl_coef: float,
        temperature: float,
        forward_kl: bool,
        do_ce: bool,
        need_grad: bool,
        softcap: float,
        compute_entropy: bool,
    ) -> Any:
        global _KL_KERNEL
        full_w = weight.full_tensor() if hasattr(weight, "full_tensor") else weight
        full_wr = (
            None
            if ref_weight is None
            else (
                full_w
                if ref_weight is weight
                else (
                    ref_weight.full_tensor() if hasattr(ref_weight, "full_tensor") else ref_weight
                )
            )
        )
        positions = h_pol.size(0)
        if positions == 0:
            zero_loss = h_pol.new_zeros((), dtype=torch.float32)
            zero_sums = torch.zeros(4, dtype=torch.float32, device=h_pol.device)
            if need_grad:
                ctx.save_for_backward(torch.zeros_like(h_pol))
            ctx.mark_non_differentiable(zero_sums)
            return zero_loss, zero_sums

        if _KL_KERNEL is None:
            _KL_KERNEL = _build_kl_kernel()

        vocab = full_w.size(0)
        w_pol = full_w if full_w.dtype == h_pol.dtype else full_w.to(h_pol.dtype)
        h_ref_d = h_ref.detach()
        if full_wr is None:
            w_ref = w_pol
            if h_ref_d.dtype != w_ref.dtype:
                h_ref_d = h_ref_d.to(w_ref.dtype)
        else:
            w_ref = full_wr if full_wr.dtype == h_ref_d.dtype else full_wr.to(h_ref_d.dtype)

        gradient = torch.empty_like(h_pol) if need_grad else None
        per_row = torch.empty((4, positions), dtype=torch.float32, device=h_pol.device)
        ce_div_f32 = _as_device_divisor(ce_divisor, h_pol.device)
        kl_div_f32 = _as_device_divisor(kl_divisor, h_pol.device)
        inv_ce = ce_div_f32.reciprocal()
        beta_t_inv_kl = kl_div_f32.reciprocal() * (float(kl_coef) * float(temperature))

        targets_arg = (
            targets
            if targets is not None
            else torch.empty(1, dtype=torch.int64, device=h_pol.device)
        )
        kl_mask_c = kl_mask.contiguous()
        do_softcap = softcap > 0.0
        cap_val = float(softcap) if do_softcap else 1.0
        unit_temp = temperature == 1.0
        inv_temp = 1.0 / float(temperature)

        chunk_limit = max(1, int(rows))
        chunks = -(-positions // chunk_limit)
        size = -(-positions // chunks) if chunks else 1
        kernel = _KL_KERNEL
        with torch.cuda.device(h_pol.device):
            for start in range(0, positions, size):
                end = min(start + size, positions)
                logits_pol = torch.mm(h_pol[start:end], w_pol.t())
                logits_ref = torch.mm(h_ref_d[start:end], w_ref.t())
                kernel[(end - start,)](
                    logits_pol,
                    logits_ref,
                    targets_arg,
                    kl_mask_c,
                    inv_ce,
                    beta_t_inv_kl,
                    per_row,
                    start,
                    positions,
                    logits_pol.stride(0),
                    logits_ref.stride(0),
                    vocab,
                    inv_temp,
                    cap_val,
                    DO_CE=bool(do_ce),
                    DO_SOFTCAP=do_softcap,
                    FORWARD_KL=bool(forward_kl),
                    UNIT_TEMP=unit_temp,
                    COMPUTE_GRAD=bool(need_grad),
                    COMPUTE_ENTROPY=bool(compute_entropy),
                    BLOCK=_BLOCK,
                    num_warps=8,
                )
                del logits_ref
                if need_grad:
                    gradient[start:end] = torch.mm(logits_pol, w_pol)
                del logits_pol

        if need_grad:
            ctx.save_for_backward(gradient)

        sums = per_row.sum(dim=1)
        scale_t2 = float(temperature * temperature) if not unit_temp else 1.0
        kl_sum_scaled = sums[3] * scale_t2
        ce_loss = (sums[0] / ce_div_f32) if do_ce else sums[0].new_zeros(())
        kl_loss = (kl_sum_scaled / kl_div_f32) * float(kl_coef)
        total_loss = ce_loss + kl_loss
        out_sums = torch.stack((sums[0], sums[1], sums[2], kl_sum_scaled))
        ctx.mark_non_differentiable(out_sums)
        return total_loss, out_sums

    @staticmethod
    def backward(ctx: Any, grad_loss: Any, _: Any) -> Any:
        (gradient,) = ctx.saved_tensors
        scaled = (gradient * grad_loss).to(gradient.dtype)
        return (
            scaled,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _build_kl_kernel() -> Any:
    """Triton row kernel fusing cross-entropy and Forward/Reverse KL with optional softcapping
    and temperature scaling.

    - Forward KL (``FORWARD_KL=True``): 2 passes over logits per row; exact bounded gradient
      ``(beta * T / N_kl) * (p_pol^(T) - p_ref^(T)) * d_cap``.
    - Reverse KL (``FORWARD_KL=False``): 3 passes over logits per row (Pass 1 online LSE, Pass 2
      exact scalar ``kl_t``, Pass 3 exact gradient
      ``(beta * T / N_kl) * p_pol^(T) * ((log p_pol^(T) - log p_ref^(T)) - kl_t) * d_cap``).
    """
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit(do_not_specialize=["first", "count", "inv_temp", "softcap"])
    def cross_entropy_kl_rows(
        logits_pol,
        logits_ref,
        targets,
        kl_mask,
        inv_ce,
        beta_t_inv_kl,
        out,
        first,
        count,
        stride_pol,
        stride_ref,
        vocab,
        inv_temp,
        softcap,
        DO_CE: tl.constexpr,
        DO_SOFTCAP: tl.constexpr,
        FORWARD_KL: tl.constexpr,
        UNIT_TEMP: tl.constexpr,
        COMPUTE_GRAD: tl.constexpr,
        COMPUTE_ENTROPY: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        base_pol = logits_pol + row * stride_pol
        base_ref = logits_ref + row * stride_ref
        position = first + row
        p0 = out + position
        p1 = p0 + count
        p2 = p1 + count
        p3 = p2 + count
        columns = tl.arange(0, BLOCK)

        kl_flag = tl.load(kl_mask + position)
        is_kl = kl_flag != 0
        if DO_CE:
            target = tl.load(targets + position)
            is_ce = target != -100
            skip_row = (target == -100) & (kl_flag == 0)
        else:
            skip_row = kl_flag == 0

        if skip_row:
            if COMPUTE_GRAD:
                for start in range(0, vocab, BLOCK):
                    at = start + columns
                    tl.store(
                        base_pol + at,
                        tl.zeros([BLOCK], logits_pol.dtype.element_ty),
                        mask=at < vocab,
                    )
            tl.store(p0, 0.0)
            tl.store(p1, 0.0)
            tl.store(p2, 0.0)
            tl.store(p3, 0.0)
        else:
            zero_f32 = tl.full((), 0.0, tl.float32)
            m_pol = zero_f32 + float("-inf")
            d_pol = zero_f32
            best = 0

            m_pol_t = zero_f32 + float("-inf")
            d_pol_t = zero_f32

            m_ref_t = zero_f32 + float("-inf")
            d_ref_t = zero_f32

            for start in range(0, vocab, BLOCK):
                at = start + columns
                inside = at < vocab
                raw_p = tl.load(base_pol + at, mask=inside, other=0.0).to(tl.float32)
                if DO_SOFTCAP:
                    z_p_raw = softcap * libdevice.tanh(raw_p / softcap)
                else:
                    z_p_raw = raw_p

                if DO_CE or UNIT_TEMP:
                    z_p = tl.where(inside, z_p_raw, float("-inf"))
                    if DO_CE:
                        blk_m, blk_best = tl.max(z_p, 0, return_indices=True)
                        best = tl.where(blk_m > m_pol, start + blk_best, best)
                    else:
                        blk_m = tl.max(z_p, 0)
                    grown = tl.maximum(m_pol, blk_m)
                    d_pol = d_pol * tl.exp(m_pol - grown) + tl.sum(tl.exp(z_p - grown), 0)
                    m_pol = grown

                if not UNIT_TEMP:
                    z_p_t = tl.where(inside, z_p_raw * inv_temp, float("-inf"))
                    blk_m_pt = tl.max(z_p_t, 0)
                    grown_pt = tl.maximum(m_pol_t, blk_m_pt)
                    d_pol_t = d_pol_t * tl.exp(m_pol_t - grown_pt) + tl.sum(
                        tl.exp(z_p_t - grown_pt), 0
                    )
                    m_pol_t = grown_pt

                if is_kl:
                    raw_r = tl.load(base_ref + at, mask=inside, other=0.0).to(tl.float32)
                    if DO_SOFTCAP:
                        z_r_raw = softcap * libdevice.tanh(raw_r / softcap)
                    else:
                        z_r_raw = raw_r
                    if UNIT_TEMP:
                        z_r_t = tl.where(inside, z_r_raw, float("-inf"))
                    else:
                        z_r_t = tl.where(inside, z_r_raw * inv_temp, float("-inf"))
                    blk_m_rt = tl.max(z_r_t, 0)
                    grown_rt = tl.maximum(m_ref_t, blk_m_rt)
                    d_ref_t = d_ref_t * tl.exp(m_ref_t - grown_rt) + tl.sum(
                        tl.exp(z_r_t - grown_rt), 0
                    )
                    m_ref_t = grown_rt

            if DO_CE or UNIT_TEMP:
                lse_pol = m_pol + tl.log(d_pol)
            else:
                lse_pol = zero_f32

            if UNIT_TEMP:
                lse_pol_t = lse_pol
            else:
                lse_pol_t = m_pol_t + tl.log(d_pol_t)

            safe_d_ref = tl.where(is_kl, d_ref_t, 1.0)
            lse_ref_t = tl.where(is_kl, m_ref_t + tl.log(safe_d_ref), 0.0)

            if DO_CE:
                if is_ce:
                    picked = tl.load(base_pol + target).to(tl.float32)
                    if DO_SOFTCAP:
                        picked = softcap * libdevice.tanh(picked / softcap)
                    tl.store(p0, lse_pol - picked)
                    tl.store(p2, (best == target).to(tl.float32))
                else:
                    tl.store(p0, 0.0)
                    tl.store(p2, 0.0)
            else:
                tl.store(p0, 0.0)
                tl.store(p2, 0.0)

            kl_t = zero_f32
            if not FORWARD_KL:  # noqa: SIM102 - keep Triton constexpr guard separate from runtime tensor
                if is_kl:
                    for start in range(0, vocab, BLOCK):
                        at = start + columns
                        inside = at < vocab
                        raw_p = tl.load(base_pol + at, mask=inside, other=0.0).to(tl.float32)
                        raw_r = tl.load(base_ref + at, mask=inside, other=0.0).to(tl.float32)
                        if DO_SOFTCAP:
                            z_p_raw = softcap * libdevice.tanh(raw_p / softcap)
                            z_r_raw = softcap * libdevice.tanh(raw_r / softcap)
                        else:
                            z_p_raw = raw_p
                            z_r_raw = raw_r
                        if UNIT_TEMP:
                            log_pt = z_p_raw - lse_pol_t
                            log_qt = z_r_raw - lse_ref_t
                        else:
                            log_pt = z_p_raw * inv_temp - lse_pol_t
                            log_qt = z_r_raw * inv_temp - lse_ref_t
                        p_t = tl.exp(log_pt)
                        kl_t += tl.sum(tl.where(inside, p_t * (log_pt - log_qt), 0.0), 0)

            if DO_CE:
                ce_scale = tl.where(is_ce, tl.load(inv_ce), 0.0)
            else:
                ce_scale = zero_f32
            kl_scale = tl.where(is_kl, tl.load(beta_t_inv_kl), 0.0)
            entropy = zero_f32
            need_final = COMPUTE_GRAD or (DO_CE and COMPUTE_ENTROPY) or FORWARD_KL

            if need_final:
                for start in range(0, vocab, BLOCK):
                    at = start + columns
                    inside = at < vocab
                    raw_p = tl.load(base_pol + at, mask=inside, other=0.0).to(tl.float32)
                    if DO_SOFTCAP:
                        t_p = libdevice.tanh(raw_p / softcap)
                        z_p_raw = softcap * t_p
                        d_cap = 1.0 - t_p * t_p
                    else:
                        z_p_raw = raw_p
                        d_cap = 1.0

                    if COMPUTE_GRAD:
                        g = tl.zeros([BLOCK], tl.float32)

                    if DO_CE:
                        log_p = z_p_raw - lse_pol
                        p = tl.exp(log_p)
                        if COMPUTE_ENTROPY:  # noqa: SIM102 - Triton constexpr + runtime guard
                            if is_ce:
                                entropy += tl.sum(tl.where(inside, p * log_p, 0.0), 0)
                        if COMPUTE_GRAD:  # noqa: SIM102 - Triton constexpr + runtime guard
                            if is_ce:
                                g += tl.where(at == target, p - 1.0, p) * ce_scale

                    if is_kl:
                        raw_r = tl.load(base_ref + at, mask=inside, other=0.0).to(tl.float32)
                        if DO_SOFTCAP:
                            z_r_raw = softcap * libdevice.tanh(raw_r / softcap)
                        else:
                            z_r_raw = raw_r
                        if UNIT_TEMP:
                            log_pt = z_p_raw - lse_pol_t
                            log_qt = z_r_raw - lse_ref_t
                        else:
                            log_pt = z_p_raw * inv_temp - lse_pol_t
                            log_qt = z_r_raw * inv_temp - lse_ref_t

                        if FORWARD_KL:
                            q_t = tl.exp(log_qt)
                            kl_t += tl.sum(tl.where(inside, q_t * (log_qt - log_pt), 0.0), 0)
                            if COMPUTE_GRAD:
                                if DO_CE and UNIT_TEMP:
                                    p_t = p
                                else:
                                    p_t = tl.exp(log_pt)
                                g += (p_t - q_t) * kl_scale
                        else:
                            if COMPUTE_GRAD:
                                if DO_CE and UNIT_TEMP:
                                    p_t = p
                                else:
                                    p_t = tl.exp(log_pt)
                                g += p_t * ((log_pt - log_qt) - kl_t) * kl_scale

                    if COMPUTE_GRAD:
                        g = g * d_cap
                        tl.store(base_pol + at, g.to(logits_pol.dtype.element_ty), mask=inside)

            tl.store(p1, -entropy)
            tl.store(p3, kl_t)

    return cross_entropy_kl_rows


def fused_chunked_kl_loss(
    h_pol: Any,
    h_ref: Any,
    weight: Any,
    mask: Any = None,
    *,
    kl_coef: float = 1.0,
    temperature: float = 1.0,
    softcap: float = 0.0,
    direction: str = "forward",
    chunk_rows: int | None = None,
    ref_weight: Any = None,
    return_stats: bool = False,
) -> Any:
    """Chunked logitless KL loss ``kl_coef * T^2 * mean_masked_KL(h_pol, h_ref)``."""
    if not math.isfinite(kl_coef) or kl_coef < 0.0:
        raise ValueError(f"kl_coef must be finite and >= 0, got {kl_coef}")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    if not math.isfinite(softcap) or softcap < 0.0:
        raise ValueError(f"softcap must be finite and >= 0, got {softcap}")
    if direction not in ("forward", "reverse"):
        raise ValueError(f"direction must be 'forward' or 'reverse', got {direction!r}")
    if h_pol.shape != h_ref.shape:
        raise ValueError(
            (
                f"h_pol and h_ref must have identical shapes, got {tuple(h_pol.shape)} vs "
                f"{tuple(h_ref.shape)}"
            )
        )

    h_pol_flat = h_pol.reshape(-1, h_pol.size(-1))
    h_ref_flat = h_ref.detach().reshape(-1, h_ref.size(-1))
    positions = h_pol_flat.size(0)
    if mask is None:
        mask_flat = torch.ones((positions,), dtype=torch.uint8, device=h_pol.device)
    else:
        mask_flat = mask.reshape(-1).ne(0).to(device=h_pol.device, dtype=torch.uint8).contiguous()
        if mask_flat.numel() != positions:
            raise ValueError(
                f"mask has {mask_flat.numel()} elements, expected {positions} to match h_pol"
            )

    valid_count = mask_flat.sum(dtype=torch.int64)
    kl_divisor = _as_device_divisor(valid_count, h_pol.device)
    rows = (
        max(1, int(chunk_rows))
        if chunk_rows is not None
        else max(1, (_ROW_BYTES // 2) // max(1, h_pol.dtype.itemsize))
    )
    need_grad = torch.is_grad_enabled() and h_pol.requires_grad
    forward_kl = direction == "forward"

    if ref_weight is not None and ref_weight.size(0) != weight.size(0):
        raise ValueError(
            (
                f"weight and ref_weight must share vocab dimension, got {weight.size(0)} vs "
                f"{ref_weight.size(0)}"
            )
        )

    fp16_autocast = (
        torch.is_autocast_enabled(h_pol.device.type)
        and torch.get_autocast_dtype(h_pol.device.type) == torch.float16
    )
    can_triton = (
        h_pol.is_cuda
        and weight.device == h_pol.device
        and weight.dim() == 2
        and not weight.requires_grad
        and (
            ref_weight is None
            or (
                ref_weight.device == h_pol.device
                and ref_weight.dim() == 2
                and not ref_weight.requires_grad
            )
        )
        and not ((h_pol.dtype == torch.float16 or fp16_autocast) and need_grad)
        and importlib.util.find_spec("triton") is not None
    )

    if can_triton:
        loss, sums = _FusedCrossEntropyKL.apply(
            h_pol_flat,
            h_ref_flat,
            weight,
            ref_weight,
            None,
            mask_flat,
            kl_divisor,
            kl_divisor,
            rows,
            float(kl_coef),
            float(temperature),
            forward_kl,
            False,
            need_grad,
            float(softcap),
            False,
        )
        kl_sum_scaled = sums[3]
    else:
        torch_cfg = _KLTorchCfg(
            rows=rows,
            kl_coef=float(kl_coef),
            temperature=float(temperature),
            forward_kl=forward_kl,
            need_grad=need_grad,
            softcap=float(softcap),
        )
        if weight.requires_grad:
            loss, kl_sum_scaled = _chunked_torch_kl_trainable_head(
                h_pol_flat, h_ref_flat, weight, ref_weight, mask_flat, kl_divisor, torch_cfg
            )
        else:
            loss, kl_sum_scaled = _ChunkedTorchKL.apply(
                h_pol_flat, h_ref_flat, weight, ref_weight, mask_flat, kl_divisor, torch_cfg
            )

    return (loss, kl_sum_scaled, valid_count) if return_stats else loss


def packed_chunked_fused_outputs(
    head: Any,
    hidden_states: Any,
    targets: Any,
    *,
    softcap: float | None = None,
    temperature: float = 1.0,
    logit_scale: float = 1.0,
    chunk_size: int = 256,
    compute_entropy: bool = True,
    compute_top1: bool = True,
    compute_mean_logits: bool = False,
    differentiable_entropy: bool = False,
) -> tuple[Any, Any | None, Any | None, Any | None]:
    """Chunked per-token ``(log_probs, entropy, is_top1, mean_logits)`` for TRL 1.19 ``FusedCausalLMOutput``."""
    cfg = _PackedFusedCfg(
        chunk_size=max(1, int(chunk_size)),
        softcap=float(softcap) if softcap is not None and float(softcap) > 0.0 else 0.0,
        temperature=float(temperature),
        logit_scale=float(logit_scale),
        compute_entropy=bool(compute_entropy),
        compute_top1=bool(compute_top1),
        compute_mean_logits=bool(compute_mean_logits),
        differentiable_entropy=bool(differentiable_entropy),
        need_grad=False,
    )
    return _packed_chunked_fused_outputs_impl(head, hidden_states, targets, cfg)


def packed_chunked_per_token_logps(
    head: Any,
    hidden_states: Any,
    labels: Any,
    *,
    softcap: float | None = None,
    temperature: float = 1.0,
    logit_scale: float = 1.0,
    chunk_size: int = 256,
    compute_entropy: bool = False,
    differentiable_entropy: bool = False,
) -> tuple[Any, Any | None]:
    """Chunked per-token log-probabilities (and optional differentiable entropies) without full logits."""
    logps, ent, _, _ = packed_chunked_fused_outputs(
        head,
        hidden_states,
        labels,
        softcap=softcap,
        temperature=temperature,
        logit_scale=logit_scale,
        chunk_size=chunk_size,
        compute_entropy=compute_entropy,
        compute_top1=False,
        compute_mean_logits=False,
        differentiable_entropy=differentiable_entropy,
    )
    return logps, ent
