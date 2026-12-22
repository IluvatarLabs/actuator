"""Chunked PyTorch KL fallbacks and packed-GGUF/dense chunked causal-LM loss & log-probs."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any

import torch

from actuator.adapters.trl.fastpath._loss_packed_kl import (
    _ChunkedTorchKL as _ChunkedTorchKL,
    _KLTorchCfg as _KLTorchCfg,
    _as_device_divisor,
    _chunked_torch_kl_trainable_head as _chunked_torch_kl_trainable_head,
    _resolve_kl_weights as _resolve_kl_weights,
)

_PACKED_VOCAB_TILE = 8192


@dataclass(frozen=True)
class _FusedHeadCfg:
    softcap: float
    inv_t: float
    logit_scale: float
    out_dtype: torch.dtype
    is_packed: bool
    vocab_tile: int = _PACKED_VOCAB_TILE
    autocast_enabled: bool = False
    autocast_dtype: torch.dtype | None = None


@dataclass(frozen=True)
class _PackedCECfg:
    chunk_size: int
    ignore_index: int
    softcap: float
    need_grad: bool
    return_metrics: bool


@dataclass(frozen=True)
class _PackedFusedCfg:
    chunk_size: int
    softcap: float
    temperature: float
    logit_scale: float
    compute_entropy: bool
    compute_top1: bool
    compute_mean_logits: bool
    differentiable_entropy: bool
    need_grad: bool


def _project_packed_head_tiled(
    head: Any,
    hidden_chunk: torch.Tensor,
    *,
    softcap: float | None = None,
    vocab_tile: int = _PACKED_VOCAB_TILE,
) -> torch.Tensor:
    """Compute ``h_chunk @ W^T (+ b)`` (and optional softcapping) for ``ActuatorGGUFOutputHead``."""
    from actuator.adapters.trl.fastpath.gguf_kernels import _decode_for_linear

    vocab = int(head.out_features)
    total_out = int(getattr(head, "total_out_features", vocab))
    in_features = int(head.in_features)
    cdtype = getattr(head, "compute_dtype", None) or (
        hidden_chunk.dtype if hidden_chunk.is_floating_point() else torch.bfloat16
    )
    h_in = hidden_chunk.to(cdtype) if hidden_chunk.dtype != cdtype else hidden_chunk
    base_off = int(getattr(head, "row_offset", 0))
    bias = getattr(head, "bias", None)
    weight_scale = getattr(head, "weight_scale", None)
    cap = float(softcap) if softcap is not None and float(softcap) > 0.0 else 0.0

    out = torch.empty((h_in.shape[0], vocab), dtype=torch.float32, device=h_in.device)
    for v0 in range(0, vocab, vocab_tile):
        vc = min(vocab_tile, vocab - v0)
        w_tile = _decode_for_linear(
            head.weight,
            head.ggml_type,
            total_out,
            in_features,
            cdtype,
            row_offset=base_off + v0,
            row_count=vc,
            weight_scale=weight_scale,
            consume_recompute=False,
        )
        tile_out = torch.mm(h_in, w_tile.t()).float()
        if bias is not None:
            tile_out = tile_out + bias[v0 : v0 + vc].to(device=tile_out.device, dtype=torch.float32)
        if cap > 0.0:
            tile_out = cap * torch.tanh(tile_out / cap)
        out[:, v0 : v0 + vc] = tile_out
    return out


def _backprop_packed_head_tiled(
    head: Any,
    d_logits: torch.Tensor,
    *,
    out_dtype: torch.dtype,
    vocab_tile: int = _PACKED_VOCAB_TILE,
) -> torch.Tensor:
    from actuator.adapters.trl.fastpath.gguf_kernels import _decode_for_linear

    vocab = int(head.out_features)
    total_out = int(getattr(head, "total_out_features", vocab))
    in_features = int(head.in_features)
    cdtype = getattr(head, "compute_dtype", None) or out_dtype
    base_off = int(getattr(head, "row_offset", 0))
    weight_scale = getattr(head, "weight_scale", None)

    acc = torch.zeros((d_logits.shape[0], in_features), dtype=torch.float32, device=d_logits.device)
    for v0 in range(0, vocab, vocab_tile):
        vc = min(vocab_tile, vocab - v0)
        w_tile = _decode_for_linear(
            head.weight,
            head.ggml_type,
            total_out,
            in_features,
            cdtype,
            row_offset=base_off + v0,
            row_count=vc,
            weight_scale=weight_scale,
            consume_recompute=False,
        )
        acc = acc + torch.mm(d_logits[:, v0 : v0 + vc].to(cdtype), w_tile).float()
    return acc.to(out_dtype)


def _capture_autocast_state(device_type: str) -> tuple[bool, torch.dtype | None]:
    try:
        enabled = bool(torch.is_autocast_enabled(device_type))
        return enabled, (torch.get_autocast_dtype(device_type) if enabled else None)
    except TypeError:
        if device_type == "cuda":
            enabled = bool(torch.is_autocast_enabled())
            return enabled, (torch.get_autocast_gpu_dtype() if enabled else None)
        if device_type == "cpu":
            enabled = bool(torch.is_autocast_cpu_enabled())
            return enabled, (torch.get_autocast_cpu_dtype() if enabled else None)
        return False, None


def _replay_autocast(
    device_type: str, enabled: bool, dtype: torch.dtype | None
) -> contextlib.AbstractContextManager[Any]:
    if device_type not in ("cuda", "cpu", "xpu", "mps", "hpu"):
        return contextlib.nullcontext()
    return (
        torch.autocast(device_type=device_type, dtype=dtype, enabled=True)
        if enabled
        else torch.autocast(device_type=device_type, enabled=False)
    )


def _project_chunk_logits(
    head: Any,
    h_c: torch.Tensor,
    *,
    is_packed: bool,
    scale: float = 1.0,
    softcap: float = 0.0,
    inv_t: float = 1.0,
) -> tuple[torch.Tensor, Any]:
    raw = _project_packed_head_tiled(head, h_c) if is_packed else head(h_c).float()
    y = raw * scale if scale != 1.0 else raw
    if softcap > 0.0:
        tanh_v = torch.tanh(y / softcap)
        z = (softcap * tanh_v) * inv_t if inv_t != 1.0 else (softcap * tanh_v)
        return z, 1.0 - tanh_v * tanh_v
    return (y * inv_t if inv_t != 1.0 else y), 1.0


def _backprop_head_chunk(
    head: Any, d_z: torch.Tensor, *, is_packed: bool, out_dtype: torch.dtype
) -> torch.Tensor:
    if is_packed:
        return _backprop_packed_head_tiled(head, d_z, out_dtype=out_dtype)
    w = head.weight
    return torch.mm(d_z.to(w.dtype), w).to(out_dtype)


def _backprop_head_fused_tiled(
    head: Any,
    hidden_chunk: torch.Tensor,
    safe_targets: torch.Tensor,
    valid_mask: torch.Tensor,
    log_z_chunk: torch.Tensor,
    grad_logps_chunk: torch.Tensor | None,
    grad_ent_chunk: torch.Tensor | None,
    ent_chunk: torch.Tensor | None,
    cfg: _FusedHeadCfg,
) -> torch.Tensor:
    """Single-dequant-pass vocab-tiled backward for combined ``log_probs`` + differentiable ``entropy``."""
    import torch.nn.functional as F

    if cfg.is_packed:
        from actuator.adapters.trl.fastpath.gguf_kernels import _decode_for_linear

        vocab = int(head.out_features)
        total_out = int(getattr(head, "total_out_features", vocab))
        in_features = int(head.in_features)
        cdtype = getattr(head, "compute_dtype", None) or (
            hidden_chunk.dtype if hidden_chunk.is_floating_point() else torch.bfloat16
        )
        base_off = int(getattr(head, "row_offset", 0))
        weight_scale = getattr(head, "weight_scale", None)
        h_in = hidden_chunk.to(cdtype) if hidden_chunk.dtype != cdtype else hidden_chunk
        mm_dtype = cdtype
    else:
        w = head.weight
        vocab = int(w.shape[0])
        in_features = int(w.shape[1])
        total_out = vocab
        cdtype = w.dtype
        base_off = 0
        weight_scale = None
        h_in = (
            hidden_chunk
            if cfg.autocast_enabled or hidden_chunk.dtype == cdtype
            else hidden_chunk.to(cdtype)
        )
        mm_dtype = (
            cfg.autocast_dtype
            if (cfg.autocast_enabled and cfg.autocast_dtype is not None)
            else cdtype
        )

    bias = getattr(head, "bias", None)
    do_softcap = cfg.softcap > 0.0
    row_factor = (valid_mask.to(torch.float32) * (cfg.inv_t * cfg.logit_scale)).unsqueeze(-1)
    log_z_col = log_z_chunk.unsqueeze(-1)
    g_lp_col = None if grad_logps_chunk is None else grad_logps_chunk.unsqueeze(-1)
    g_ent_col = (
        None if (grad_ent_chunk is None or ent_chunk is None) else grad_ent_chunk.unsqueeze(-1)
    )
    ent_col = None if ent_chunk is None else ent_chunk.unsqueeze(-1)

    acc = torch.zeros((h_in.shape[0], in_features), dtype=torch.float32, device=h_in.device)
    for v0 in range(0, vocab, cfg.vocab_tile):
        vc = min(cfg.vocab_tile, vocab - v0)
        if cfg.is_packed:
            w_tile = _decode_for_linear(
                head.weight,
                head.ggml_type,
                total_out,
                in_features,
                cdtype,
                row_offset=base_off + v0,
                row_count=vc,
                weight_scale=weight_scale,
                consume_recompute=False,
            )
            raw_tile = torch.mm(h_in, w_tile.t()).float()
            if bias is not None:
                raw_tile = raw_tile + bias[v0 : v0 + vc].to(device=h_in.device, dtype=torch.float32)
        else:
            w_tile = head.weight[v0 : v0 + vc]
            if w_tile.device != h_in.device:
                w_tile = w_tile.to(device=h_in.device)
            b_tile = None
            if bias is not None:
                b_tile = bias[v0 : v0 + vc]
                if b_tile.device != h_in.device:
                    b_tile = b_tile.to(device=h_in.device)
            raw_tile = F.linear(h_in, w_tile, b_tile).float()

        y_tile = raw_tile * cfg.logit_scale if cfg.logit_scale != 1.0 else raw_tile
        if do_softcap:
            tanh_v = torch.tanh(y_tile / cfg.softcap)
            z_tile = (cfg.softcap * tanh_v) * cfg.inv_t
            d_cap: Any = 1.0 - tanh_v * tanh_v
        else:
            z_tile = y_tile * cfg.inv_t if cfg.inv_t != 1.0 else y_tile
            d_cap = None

        log_p_tile = z_tile - log_z_col
        p_tile = log_p_tile.exp()
        d_z_tile: torch.Tensor | None = None
        if g_lp_col is not None and grad_logps_chunk is not None:
            d_lp = -g_lp_col * p_tile
            in_tile = valid_mask & (safe_targets >= v0) & (safe_targets < v0 + vc)
            if bool(in_tile.any().item()):
                row_idx = torch.nonzero(in_tile, as_tuple=False).squeeze(1)
                col_idx = safe_targets.index_select(0, row_idx) - v0
                g_sel = grad_logps_chunk.index_select(0, row_idx)
                d_lp[row_idx, col_idx] = -g_sel * torch.expm1(log_p_tile[row_idx, col_idx])
            d_z_tile = d_lp

        if g_ent_col is not None and ent_col is not None:
            safe_lp = torch.where(p_tile > 0, log_p_tile, torch.zeros_like(log_p_tile))
            d_ent = -g_ent_col * (p_tile * (safe_lp + ent_col))
            d_z_tile = d_ent if d_z_tile is None else (d_z_tile + d_ent)

        if d_z_tile is not None:
            d_z_tile = d_z_tile * row_factor
            if d_cap is not None:
                d_z_tile = d_z_tile * d_cap
            w_bwd = w_tile if w_tile.dtype == mm_dtype else w_tile.to(mm_dtype)
            acc = acc + torch.mm(d_z_tile.to(mm_dtype), w_bwd).float()

    return acc.to(cfg.out_dtype)


class _PackedChunkedCE(torch.autograd.Function):
    """Token-chunked causal-LM cross-entropy over a frozen packed-GGUF or dense output head."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden_flat: torch.Tensor,
        targets_flat: torch.Tensor,
        divisor: torch.Tensor,
        head: Any,
        cfg: _PackedCECfg,
    ) -> Any:
        import torch.nn.functional as F

        positions, hidden_dim = hidden_flat.shape
        if positions == 0:
            loss_zero = hidden_flat.new_zeros((), dtype=torch.float32)
            if cfg.need_grad:
                ctx.save_for_backward(torch.zeros_like(hidden_flat))
                ctx.input_dtype = hidden_flat.dtype
            if cfg.return_metrics:
                z = hidden_flat.new_zeros((), dtype=torch.float32)
                e = hidden_flat.new_zeros((), dtype=torch.float32)
                ctx.mark_non_differentiable(z, e)
                return loss_zero, z, e
            return loss_zero

        is_packed = bool(
            getattr(head, "is_gguf_output_head", False) or getattr(head, "is_gguf_linear", False)
        )
        inv_div = _as_device_divisor(divisor, hidden_flat.device).reciprocal()
        grad_h = (
            torch.zeros((positions, hidden_dim), dtype=hidden_flat.dtype, device=hidden_flat.device)
            if cfg.need_grad
            else None
        )
        loss_sum = torch.zeros((), dtype=torch.float32, device=hidden_flat.device)
        correct_sum = (
            torch.zeros((), dtype=torch.float32, device=hidden_flat.device)
            if cfg.return_metrics
            else None
        )
        entropy_sum = (
            torch.zeros((), dtype=torch.float32, device=hidden_flat.device)
            if cfg.return_metrics
            else None
        )
        step = max(1, int(cfg.chunk_size))

        with torch.no_grad():
            for start in range(0, positions, step):
                end = min(start + step, positions)
                t_c = targets_flat[start:end]
                valid = t_c != cfg.ignore_index
                if not bool(valid.any().item()):
                    continue
                z, d_cap = _project_chunk_logits(
                    head, hidden_flat[start:end], is_packed=is_packed, softcap=cfg.softcap
                )
                log_p = F.log_softmax(z, dim=-1)
                safe_t = torch.where(valid, t_c, torch.zeros_like(t_c)).long()
                nll = -log_p.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
                loss_sum = loss_sum + torch.where(valid, nll, torch.zeros_like(nll)).sum()

                probs = log_p.exp() if (cfg.return_metrics or grad_h is not None) else None
                if (
                    cfg.return_metrics
                    and correct_sum is not None
                    and entropy_sum is not None
                    and probs is not None
                ):
                    correct_sum = (
                        correct_sum + ((z.argmax(dim=-1) == safe_t) & valid).to(torch.float32).sum()
                    )
                    ent_row = -(probs * torch.where(probs > 0, log_p, torch.zeros_like(log_p))).sum(
                        dim=-1
                    )
                    entropy_sum = (
                        entropy_sum + torch.where(valid, ent_row, torch.zeros_like(ent_row)).sum()
                    )

                if grad_h is not None and probs is not None:
                    probs = probs.clone() if cfg.return_metrics else probs
                    probs.scatter_add_(
                        -1,
                        safe_t.unsqueeze(-1),
                        torch.where(
                            valid, torch.full_like(nll, -1.0), torch.zeros_like(nll)
                        ).unsqueeze(-1),
                    )
                    d_z = probs * (valid.to(torch.float32) * inv_div).unsqueeze(-1)
                    if cfg.softcap > 0.0:
                        d_z = d_z * d_cap
                    grad_h[start:end] = _backprop_head_chunk(
                        head, d_z, is_packed=is_packed, out_dtype=hidden_flat.dtype
                    )
                del z, log_p, probs

        if grad_h is not None:
            ctx.save_for_backward(grad_h)
            ctx.input_dtype = hidden_flat.dtype
        loss = loss_sum * inv_div
        if cfg.return_metrics and correct_sum is not None and entropy_sum is not None:
            ctx.mark_non_differentiable(correct_sum, entropy_sum)
            return loss, correct_sum, entropy_sum
        return loss

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Any, ...]:
        (grad_h,) = ctx.saved_tensors
        return (
            (grad_h * grad_outputs[0].to(grad_h.device)).to(ctx.input_dtype),
            None,
            None,
            None,
            None,
        )


class _PackedChunkedFusedLogps(torch.autograd.Function):
    """Exact token-chunked per-token log-probs + TRL 1.19 fused-head stats over frozen heads."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden_flat: torch.Tensor,
        targets_flat: torch.Tensor,
        head: Any,
        cfg: _PackedFusedCfg,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        ctx.set_materialize_grads(False)
        positions, hidden_dim = hidden_flat.shape
        dev = hidden_flat.device
        logps_out = torch.zeros((positions,), dtype=torch.float32, device=dev)
        ent_out = (
            torch.zeros((positions,), dtype=torch.float32, device=dev)
            if cfg.compute_entropy
            else None
        )
        top1_out = (
            torch.zeros((positions,), dtype=torch.bool, device=dev) if cfg.compute_top1 else None
        )
        mean_out = (
            torch.zeros((positions,), dtype=torch.float32, device=dev)
            if cfg.compute_mean_logits
            else None
        )
        diff_ent = bool(cfg.differentiable_entropy and cfg.compute_entropy)
        inv_t = 1.0 / float(cfg.temperature)
        scale = float(cfg.logit_scale)

        if positions == 0:
            if cfg.need_grad:
                ctx.use_fused_bwd = False
                ctx.save_for_backward(torch.zeros_like(hidden_flat))
                ctx.input_dtype = hidden_flat.dtype
            for extra in (top1_out, mean_out):
                if extra is not None:
                    ctx.mark_non_differentiable(extra)
            if ent_out is not None and not diff_ent:
                ctx.mark_non_differentiable(ent_out)
            return logps_out, ent_out, top1_out, mean_out

        is_packed = bool(
            getattr(head, "is_gguf_output_head", False) or getattr(head, "is_gguf_linear", False)
        )
        use_fused_bwd = bool(cfg.need_grad and diff_ent)
        grad_h = (
            torch.zeros((positions, hidden_dim), dtype=hidden_flat.dtype, device=dev)
            if (cfg.need_grad and not use_fused_bwd)
            else None
        )
        log_z_all = (
            torch.zeros((positions,), dtype=torch.float32, device=dev) if use_fused_bwd else None
        )
        step = max(1, int(cfg.chunk_size))

        with torch.no_grad():
            for start in range(0, positions, step):
                end = min(start + step, positions)
                t_c = targets_flat[start:end]
                valid = t_c != -100
                if not bool(valid.any().item()):
                    continue
                z, d_cap = _project_chunk_logits(
                    head,
                    hidden_flat[start:end],
                    is_packed=is_packed,
                    scale=scale,
                    softcap=cfg.softcap,
                    inv_t=inv_t,
                )
                log_z = torch.logsumexp(z, dim=-1)
                if log_z_all is not None:
                    log_z_all[start:end] = log_z
                log_p = z - log_z.unsqueeze(-1)
                safe_t = torch.where(valid, t_c, torch.zeros_like(t_c)).long()
                gathered = log_p.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
                logps_out[start:end] = torch.where(valid, gathered, torch.zeros_like(gathered))

                if top1_out is not None:
                    top1_out[start:end] = (z.argmax(dim=-1) == safe_t) & valid
                if mean_out is not None:
                    mean_row = z.mean(dim=-1)
                    mean_out[start:end] = torch.where(valid, mean_row, torch.zeros_like(mean_row))

                probs = log_p.exp() if (ent_out is not None or grad_h is not None) else None
                if ent_out is not None and probs is not None:
                    ent_row = -(probs * torch.where(probs > 0, log_p, torch.zeros_like(log_p))).sum(
                        dim=-1
                    )
                    ent_out[start:end] = torch.where(valid, ent_row, torch.zeros_like(ent_row))

                if grad_h is not None and probs is not None:
                    d_z = -probs
                    d_z.scatter_add_(
                        -1,
                        safe_t.unsqueeze(-1),
                        torch.where(
                            valid, torch.ones_like(gathered), torch.zeros_like(gathered)
                        ).unsqueeze(-1),
                    )
                    d_z = d_z * (valid.to(torch.float32) * (inv_t * scale)).unsqueeze(-1)
                    if cfg.softcap > 0.0:
                        d_z = d_z * d_cap
                    grad_h[start:end] = _backprop_head_chunk(
                        head, d_z, is_packed=is_packed, out_dtype=hidden_flat.dtype
                    )
                del z, log_p, probs

        if cfg.need_grad:
            ctx.input_dtype = hidden_flat.dtype
            ctx.use_fused_bwd = use_fused_bwd
            if use_fused_bwd and log_z_all is not None and ent_out is not None:
                ac_enabled, ac_dtype = _capture_autocast_state(dev.type)
                ctx.head = head
                ctx.chunk_size = step
                ctx.bwd_cfg = _FusedHeadCfg(
                    softcap=cfg.softcap,
                    inv_t=inv_t,
                    logit_scale=scale,
                    out_dtype=hidden_flat.dtype,
                    is_packed=is_packed,
                    autocast_enabled=ac_enabled,
                    autocast_dtype=ac_dtype,
                )
                ctx.save_for_backward(hidden_flat, targets_flat, log_z_all, ent_out)
            elif grad_h is not None:
                ctx.save_for_backward(grad_h)
        for extra in (top1_out, mean_out):
            if extra is not None:
                ctx.mark_non_differentiable(extra)
        if ent_out is not None and not diff_ent:
            ctx.mark_non_differentiable(ent_out)
        return logps_out, ent_out, top1_out, mean_out

    @staticmethod
    def backward(
        ctx: Any,
        grad_logps: Any,
        grad_ent: Any = None,
        _grad_top1: Any = None,
        _grad_mean: Any = None,
    ) -> tuple[Any, ...]:
        if not getattr(ctx, "use_fused_bwd", False):
            (grad_h,) = ctx.saved_tensors
            if grad_logps is None:
                return torch.zeros_like(grad_h), None, None, None
            g = grad_logps.to(device=grad_h.device, dtype=torch.float32).unsqueeze(-1)
            return (grad_h * g).to(ctx.input_dtype), None, None, None

        hidden_flat, targets_flat, log_z_all, ent_all = ctx.saved_tensors
        positions = hidden_flat.shape[0]
        grad_h = torch.zeros_like(hidden_flat)
        if positions == 0 or (grad_logps is None and grad_ent is None):
            return grad_h, None, None, None

        bwd_cfg: _FusedHeadCfg = ctx.bwd_cfg
        dev = hidden_flat.device
        with (
            torch.no_grad(),
            _replay_autocast(dev.type, bwd_cfg.autocast_enabled, bwd_cfg.autocast_dtype),
        ):
            for start in range(0, positions, ctx.chunk_size):
                end = min(start + ctx.chunk_size, positions)
                t_c = targets_flat[start:end]
                valid = t_c != -100
                if not bool(valid.any().item()):
                    continue
                safe_t = torch.where(valid, t_c, torch.zeros_like(t_c)).long()
                g_lp_c = (
                    None
                    if grad_logps is None
                    else grad_logps[start:end].to(device=dev, dtype=torch.float32)
                )
                g_ent_c = (
                    None
                    if grad_ent is None
                    else grad_ent[start:end].to(device=dev, dtype=torch.float32)
                )
                grad_h[start:end] = _backprop_head_fused_tiled(
                    ctx.head,
                    hidden_flat[start:end],
                    safe_t,
                    valid,
                    log_z_all[start:end],
                    g_lp_c,
                    g_ent_c,
                    ent_all[start:end] if g_ent_c is not None else None,
                    bwd_cfg,
                )
        return grad_h, None, None, None


def packed_chunked_causal_lm_loss(
    head: Any,
    hidden_states: Any,
    labels: Any = None,
    *,
    shift_labels: Any = None,
    num_items_in_batch: Any = None,
    softcap: float | None = None,
    chunk_size: int = 256,
    return_metrics: bool = False,
    ignore_index: int = -100,
) -> Any:
    """Exact token-chunked causal-LM cross-entropy over ``ActuatorGGUFOutputHead`` (or any head)."""
    import torch.nn.functional as F
    import torch.utils.checkpoint as _ckpt

    if labels is None and shift_labels is None:
        raise ValueError("packed_chunked_causal_lm_loss requires either labels or shift_labels.")
    eff_softcap = float(softcap) if softcap is not None and float(softcap) > 0.0 else 0.0
    if shift_labels is None and hidden_states.ndim >= 3 and labels.ndim >= 2:
        h_use = hidden_states[..., :-1, :].contiguous()
        t_use = labels[..., 1:].contiguous()
    else:
        h_use = hidden_states
        t_use = labels if shift_labels is None else shift_labels

    h_flat = h_use.reshape(-1, h_use.size(-1))
    t_flat = t_use.reshape(-1).to(device=h_flat.device, dtype=torch.long)
    valid_count = (t_flat != ignore_index).sum()
    divisor = _as_device_divisor(
        valid_count if num_items_in_batch is None else num_items_in_batch, h_flat.device
    )
    head_has_trainable = any(p.requires_grad for p in head.parameters())
    need_grad = torch.is_grad_enabled() and (h_flat.requires_grad or head_has_trainable)

    if not head_has_trainable:
        cfg = _PackedCECfg(
            chunk_size=max(1, int(chunk_size)),
            ignore_index=int(ignore_index),
            softcap=eff_softcap,
            need_grad=bool(need_grad and h_flat.requires_grad),
            return_metrics=bool(return_metrics),
        )
        res = _PackedChunkedCE.apply(h_flat, t_flat, divisor, head, cfg)
        if return_metrics:
            return (*res, valid_count)
        return res

    positions = h_flat.size(0)
    if positions == 0:
        zero = h_flat.sum().float() * 0.0
        if return_metrics:
            z_m = h_flat.new_zeros((), dtype=torch.float32)
            return zero, z_m, z_m, valid_count
        return zero

    step = max(1, int(chunk_size))
    loss_sum: Any = None
    chunk_metrics: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def _chunk_nll(h_c: torch.Tensor, t_c: torch.Tensor, chunk_key: int) -> torch.Tensor:
        logits = head(h_c).float()
        if eff_softcap > 0.0:
            logits = eff_softcap * torch.tanh(logits / eff_softcap)
        if return_metrics and chunk_key not in chunk_metrics:
            with torch.no_grad():
                valid = t_c != ignore_index
                safe_t = torch.where(valid, t_c, torch.zeros_like(t_c)).long()
                log_p = F.log_softmax(logits, dim=-1)
                probs = log_p.exp()
                c_corr = ((logits.argmax(dim=-1) == safe_t) & valid).to(torch.float32).sum()
                ent_row = -(probs * torch.where(probs > 0, log_p, torch.zeros_like(log_p))).sum(
                    dim=-1
                )
                chunk_metrics[chunk_key] = (
                    c_corr,
                    torch.where(valid, ent_row, torch.zeros_like(ent_row)).sum(),
                )
        return F.cross_entropy(logits, t_c, ignore_index=ignore_index, reduction="sum")

    for start in range(0, positions, step):
        end = min(start + step, positions)
        args = (h_flat[start:end], t_flat[start:end], start)
        c_loss = (
            _ckpt.checkpoint(_chunk_nll, *args, use_reentrant=False)
            if need_grad
            else _chunk_nll(*args)
        )
        loss_sum = c_loss if loss_sum is None else (loss_sum + c_loss)
    loss = loss_sum / divisor
    if return_metrics:
        z0 = h_flat.new_zeros((), dtype=torch.float32)
        return (
            loss,
            sum((m[0] for m in chunk_metrics.values()), z0),
            sum((m[1] for m in chunk_metrics.values()), z0),
            valid_count,
        )
    return loss


def _packed_chunked_fused_outputs_impl(
    head: Any,
    hidden_states: Any,
    targets: Any,
    cfg: _PackedFusedCfg,
) -> tuple[Any, Any | None, Any | None, Any | None]:
    import torch.nn.functional as F
    import torch.utils.checkpoint as _ckpt

    if cfg.temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {cfg.temperature!r}")
    lead_shape = tuple(hidden_states.shape[:-1])
    h_flat = hidden_states.reshape(-1, hidden_states.size(-1))
    t_flat = targets.reshape(-1).to(device=h_flat.device, dtype=torch.long)
    is_packed = bool(
        getattr(head, "is_gguf_output_head", False) or getattr(head, "is_gguf_linear", False)
    )
    diff_ent = bool(cfg.differentiable_entropy and cfg.compute_entropy)
    head_has_trainable = any(p.requires_grad for p in head.parameters())
    need_grad = torch.is_grad_enabled() and (h_flat.requires_grad or head_has_trainable)

    if not head_has_trainable and (
        is_packed or (isinstance(head, torch.nn.Linear) and not diff_ent)
    ):
        run_cfg = _PackedFusedCfg(
            chunk_size=max(1, int(cfg.chunk_size)),
            softcap=cfg.softcap,
            temperature=cfg.temperature,
            logit_scale=cfg.logit_scale,
            compute_entropy=cfg.compute_entropy,
            compute_top1=cfg.compute_top1,
            compute_mean_logits=cfg.compute_mean_logits,
            differentiable_entropy=cfg.differentiable_entropy,
            need_grad=bool(need_grad and h_flat.requires_grad),
        )
        lp, ent, top1, mean = _PackedChunkedFusedLogps.apply(h_flat, t_flat, head, run_cfg)
        return (
            lp.reshape(lead_shape),
            None if ent is None else ent.reshape(lead_shape),
            None if top1 is None else top1.reshape(lead_shape),
            None if mean is None else mean.reshape(lead_shape),
        )

    positions = h_flat.size(0)
    if positions == 0:
        ef = h_flat.new_zeros(lead_shape, dtype=torch.float32)
        return (
            ef,
            ef.clone() if cfg.compute_entropy else None,
            h_flat.new_zeros(lead_shape, dtype=torch.bool) if cfg.compute_top1 else None,
            ef.clone() if cfg.compute_mean_logits else None,
        )

    step = max(1, int(cfg.chunk_size))
    inv_t = 1.0 / cfg.temperature
    logp_chunks: list[torch.Tensor] = []
    ent_grad_chunks: list[torch.Tensor] = []
    ent_chunks: dict[int, torch.Tensor] = {}
    top1_chunks: dict[int, torch.Tensor] = {}
    mean_chunks: dict[int, torch.Tensor] = {}

    def _chunk_fused(h_c: torch.Tensor, t_c: torch.Tensor, chunk_key: int) -> Any:
        logits = head(h_c).float()
        if cfg.logit_scale != 1.0:
            logits = logits * cfg.logit_scale
        if cfg.softcap > 0.0:
            logits = cfg.softcap * torch.tanh(logits / cfg.softcap)
        if inv_t != 1.0:
            logits = logits * inv_t
        log_p = F.log_softmax(logits, dim=-1)
        valid = t_c != -100
        safe_t = torch.where(valid, t_c, torch.zeros_like(t_c)).long()
        if cfg.compute_top1 and chunk_key not in top1_chunks:
            with torch.no_grad():
                top1_chunks[chunk_key] = (logits.argmax(dim=-1) == safe_t) & valid
        if cfg.compute_mean_logits and chunk_key not in mean_chunks:
            with torch.no_grad():
                mean_row = logits.mean(dim=-1)
                mean_chunks[chunk_key] = torch.where(valid, mean_row, torch.zeros_like(mean_row))
        gathered = log_p.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
        lp_masked = torch.where(valid, gathered, torch.zeros_like(gathered))
        if diff_ent:
            probs = log_p.exp()
            ent_row = -(probs * torch.where(probs > 0, log_p, torch.zeros_like(log_p))).sum(dim=-1)
            return lp_masked, torch.where(valid, ent_row, torch.zeros_like(ent_row))
        if cfg.compute_entropy and chunk_key not in ent_chunks:
            with torch.no_grad():
                probs = log_p.exp()
                ent_row = -(probs * torch.where(probs > 0, log_p, torch.zeros_like(log_p))).sum(
                    dim=-1
                )
                ent_chunks[chunk_key] = torch.where(valid, ent_row, torch.zeros_like(ent_row))
        return lp_masked

    for start in range(0, positions, step):
        end = min(start + step, positions)
        args = (h_flat[start:end], t_flat[start:end], start)
        c_res = (
            _ckpt.checkpoint(_chunk_fused, *args, use_reentrant=False)
            if need_grad
            else _chunk_fused(*args)
        )
        if diff_ent:
            logp_chunks.append(c_res[0])
            ent_grad_chunks.append(c_res[1])
        else:
            logp_chunks.append(c_res)

    def _cat_map(m: dict[int, torch.Tensor]) -> torch.Tensor:
        return torch.cat([m[k] for k in sorted(m)], dim=0).reshape(lead_shape)

    return (
        torch.cat(logp_chunks, dim=0).reshape(lead_shape),
        torch.cat(ent_grad_chunks, dim=0).reshape(lead_shape)
        if diff_ent
        else (_cat_map(ent_chunks) if cfg.compute_entropy else None),
        _cat_map(top1_chunks) if cfg.compute_top1 else None,
        _cat_map(mean_chunks) if cfg.compute_mean_logits else None,
    )
