"""Cross-entropy and KL from hidden states, a chunk of rows at a time, without the full logits."""

from __future__ import annotations

import functools
import importlib.util
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.checkpoint import checkpoint

from actuator.adapters.trl.fastpath._patch import base_of
from actuator.adapters.trl.fastpath.chunked_lm_head import _project_chunk
from actuator.errors import ActuatorDefect

_ROW_BYTES = 1024
_VOCAB_TILE = 8192
_HALF_SCALE = 1024.0
_HEAD_ROWS = 256  # a trained head gets a gradient of its own size from every chunk
_TRITON: Any = None


def _loss_triton() -> Any:
    global _TRITON
    if _TRITON is None:
        from actuator.adapters.trl.fastpath import _loss_triton as mod

        _TRITON = mod
    return _TRITON


# --- What every loss below needs ---


def _has_fused_forward(target: Any) -> bool:
    """Whether TRL's fused LM head, or ours over it, is the model's forward."""
    code = getattr(getattr(vars(target).get("forward"), "__func__", None), "__code__", None)
    if code is None:
        return False
    names = code.co_varnames[: code.co_argcount + code.co_kwonlyargcount]
    return code.co_name == "_fused_forward" or "fused_lm_head" in names


def _divisor(mask: Any, num_items_in_batch: Any) -> Any:
    if num_items_in_batch is None:
        return mask.sum().clamp(min=1)
    if isinstance(num_items_in_batch, torch.Tensor):
        return num_items_in_batch.clamp(min=1)
    return max(1, num_items_in_batch)


def _device_divisor(value: Any, device: Any) -> torch.Tensor:
    counted = torch.as_tensor(value, dtype=torch.float32, device=device)
    return counted.reshape(()).clamp_min(1.0)


def _moe_aux_loss(
    backbone_outputs: Any, text_config: Any, attention_mask: Any, coef: Any, loss: Any
) -> tuple[Any, Any]:
    """``(loss with the router loss added, router loss)`` as transformers' MoE heads compute it."""
    routed = getattr(backbone_outputs, "router_logits", None)
    routed = (routed,) if isinstance(routed, torch.Tensor) else tuple(routed or ())
    routed = tuple(r for r in routed if isinstance(r, torch.Tensor))
    top_k = getattr(text_config, "num_experts_per_tok", None)
    aux = loss.new_zeros(())
    if routed and top_k:
        from transformers.models.mixtral.modeling_mixtral import load_balancing_loss_func

        aux = load_balancing_loss_func(routed, routed[0].shape[-1], top_k, attention_mask)
    if coef is None:
        coef = getattr(text_config, "router_aux_loss_coef", 0.0) or 0.0
    return loss + coef * aux.to(loss.device), aux


def whole(weight: torch.Tensor) -> torch.Tensor:
    """The full weight of a head that FSDP2 shards."""
    return weight.full_tensor() if hasattr(weight, "full_tensor") else weight


def compute_dtype(hidden: torch.Tensor) -> torch.dtype:
    kind = hidden.device.type
    return torch.get_autocast_dtype(kind) if torch.is_autocast_enabled(kind) else hidden.dtype


def _halves(hidden: torch.Tensor) -> bool:
    return torch.float16 in (hidden.dtype, compute_dtype(hidden))


def _slices(count: int, size: int) -> list[slice]:
    return [slice(start, min(start + size, count)) for start in range(0, count, size)]


def _balanced_slices(count: int, max_rows: int) -> list[slice]:
    if count <= 0:
        return []
    chunks = -(-count // max(1, max_rows))
    step = -(-count // chunks)
    return _slices(count, step)


def kept_rows(rows: torch.Tensor, mask: Any, ignore_index: int | None) -> torch.Tensor | None:
    """Indices of the ``rows`` neither ignored nor masked out, or ``None`` when that is all."""
    counts = None if ignore_index is None else rows != ignore_index
    if mask is not None:
        given = mask.reshape(-1).to(device=rows.device, dtype=torch.bool)
        counts = given if counts is None else counts & given
    kept = None if counts is None else counts.nonzero().squeeze(-1)
    return None if kept is None or len(kept) == len(rows) else kept


def spread(values: torch.Tensor, kept: torch.Tensor | None, shape: Any) -> torch.Tensor:
    """``values`` of the kept rows at their places in ``shape``, zero elsewhere."""
    if kept is not None:
        blank = values.new_zeros(math.prod(shape))
        values = blank.index_copy(0, kept.to(values.device), values)
    return values.reshape(shape)


# --- Triton: cross-entropy ---


def _ce_rows(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    softcap: float = 0.0,
    wanted: bool = False,
    entropy: bool = False,
    mean_logit: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``(NLL, entropy, top-1 and mean logit by row; the NLL's gradient by row)``."""
    triton_mod = _loss_triton()
    count = hidden.size(0)
    weight = weight.to(hidden.dtype)
    kept = 4 if mean_logit else 3 if wanted or entropy else 1
    out = torch.empty((kept, count), dtype=torch.float32, device=hidden.device)
    unscaled = torch.ones((), dtype=torch.float32, device=hidden.device)
    gradient = torch.empty_like(hidden) if wanted else None
    with torch.cuda.device(hidden.device), torch.no_grad():
        for rows in _balanced_slices(count, _ROW_BYTES // hidden.dtype.itemsize):
            logits = torch.mm(hidden[rows], weight.t())
            triton_mod.cross_entropy_rows[(logits.size(0),)](
                logits,
                targets,
                unscaled,
                out,
                rows.start,
                count,
                logits.stride(0),
                logits.size(1),
                softcap or 1.0,
                (triton_mod.BLOCK, softcap > 0.0, wanted, entropy, mean_logit),
                num_warps=8,
            )
            if wanted:
                gradient[rows] = torch.mm(logits, weight)
            del logits
    return out, gradient


def fused_token_nll(
    hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, *, softcap: float = 0.0
) -> torch.Tensor:
    """Per-row NLL in float32, without a gradient."""
    return _ce_rows(hidden, whole(weight), targets.contiguous(), softcap=softcap)[0][0]


class FusedTokenLoss(torch.autograd.Function):
    """``(NLL, entropy, top-1, mean logit)`` by row; the NLL's gradient is computed with it."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        softcap: float,
        wanted: bool,
        mean_logit: bool,
    ) -> tuple[Any, ...]:
        out, gradient = _ce_rows(
            hidden.to(compute_dtype(hidden)),
            whole(weight),
            targets,
            softcap=softcap,
            wanted=wanted,
            entropy=True,
            mean_logit=mean_logit,
        )
        ctx.hidden_dtype = hidden.dtype
        ctx.save_for_backward(gradient)
        extras = (out[1].clone(), out[2].ne(0.0), out[3].clone() if mean_logit else None)
        ctx.mark_non_differentiable(*(e for e in extras if e is not None))
        return out[0].clone(), *extras

    @staticmethod
    def backward(ctx: Any, scale: Any, *_: Any) -> tuple[Any, ...]:
        (gradient,) = ctx.saved_tensors
        scaled = (gradient * scale.unsqueeze(1)).to(ctx.hidden_dtype)
        return scaled, None, None, None, None, None


@functools.cache
def kernel_problem(
    dtype: torch.dtype, vocab: int, device: Any, *, softcap: float = 0.0
) -> str | None:
    """Why the loss kernel cannot run here, or ``None`` once it has."""
    try:
        zeros = torch.zeros((vocab, 8), dtype=dtype, device=device)
        target = torch.zeros(1, dtype=torch.int64, device=device)
        FusedTokenLoss.apply(zeros[:1], zeros, target, softcap, True, True)
        torch.cuda.synchronize(device)
    except Exception as error:  # a missing compiler, driver or package each raise their own type
        first = (str(error).strip().splitlines() or [""])[0][:200]
        return f"{type(error).__name__}: {first}" if first else type(error).__name__
    return None


# --- Triton: KL, alone or on top of cross-entropy ---


@dataclass(frozen=True)
class KLTerm:
    coef: float = 1.0
    temperature: float = 1.0
    direction: str = "forward"
    softcap: float = 0.0


class _FusedLossKL(torch.autograd.Function):
    """``CE / items + coef * T^2 * KL / kl_items`` and its hidden-state gradient, in one pass.

    Without ``targets`` there is no cross-entropy. The second output holds the summed NLL, entropy,
    top-1 hits and ``T^2 * KL``.
    """

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        ref_hidden: torch.Tensor,
        weights: tuple[torch.Tensor, torch.Tensor],
        targets: torch.Tensor | None,
        kl_mask: torch.Tensor,
        items: tuple[torch.Tensor, torch.Tensor],
        kl: KLTerm,
        wanted: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        triton_mod = _loss_triton()
        count = hidden.size(0)
        weight = weights[0].to(hidden.dtype)
        shared = weights[1] is weights[0]
        ref_weight = weight if shared else weights[1].to(hidden.dtype)
        ref_hidden = ref_hidden.to(hidden.dtype)
        per_item, per_kl_item = (n.reciprocal() for n in items)
        gradient = torch.empty_like(hidden) if wanted else None
        out = torch.empty((4, count), dtype=torch.float32, device=hidden.device)
        with_ce = targets is not None
        marks = (targets if with_ce else kl_mask, kl_mask)
        scales = (per_item, per_kl_item * (kl.coef * kl.temperature))
        shaping = (1.0 / kl.temperature, kl.softcap or 1.0)
        forward = kl.direction == "forward"
        mode = (triton_mod.BLOCK, kl.softcap > 0.0, wanted, with_ce, forward, kl.temperature == 1.0)
        with torch.cuda.device(hidden.device):
            for rows in _balanced_slices(count, _ROW_BYTES // 2 // hidden.dtype.itemsize):
                logits = torch.mm(hidden[rows], weight.t())
                ref_logits = torch.mm(ref_hidden[rows], ref_weight.t())
                triton_mod.cross_entropy_kl_rows[(logits.size(0),)](
                    (logits, ref_logits),
                    marks,
                    scales,
                    out,
                    rows.start,
                    count,
                    (logits.stride(0), ref_logits.stride(0)),
                    logits.size(1),
                    shaping,
                    mode,
                    num_warps=8,
                )
                del ref_logits
                if wanted:
                    gradient[rows] = torch.mm(logits, weight)
                del logits
        ctx.save_for_backward(gradient)
        sums = out.sum(dim=1)
        sums[3] *= kl.temperature**2
        ctx.mark_non_differentiable(sums)
        loss = sums[3] * per_kl_item * kl.coef
        return loss if targets is None else sums[0] * per_item + loss, sums

    @staticmethod
    def backward(ctx: Any, scale: torch.Tensor, _: Any) -> tuple[Any, ...]:
        (gradient,) = ctx.saved_tensors
        return (gradient * scale).to(gradient.dtype), *(None,) * 7


def loss_with_kl(
    hidden: torch.Tensor,
    ref_hidden: torch.Tensor,
    weights: tuple[torch.Tensor, torch.Tensor],
    labels: Any,
    shift_labels: Any,
    attention_mask: Any,
    num_items: Any,
    kl: KLTerm,
    *,
    kl_ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(CE + KL, summed statistics, CE tokens, KL tokens)`` of a batch against a frozen head."""
    if weights[0].requires_grad:
        raise ActuatorDefect("loss_with_kl gives the output head no gradient, and this one trains")

    def shifted(x: torch.Tensor, fill: int) -> torch.Tensor:
        return torch.nn.functional.pad(x, (0, 1), value=fill)[..., 1:]

    if shift_labels is None:
        targets = shifted(labels, -100)
        in_kl = shifted(labels, kl_ignore_index) != kl_ignore_index
        if attention_mask is not None:
            attention_mask = shifted(attention_mask, 0)
    else:
        targets = shift_labels
        in_kl = targets != kl_ignore_index
    if attention_mask is not None and attention_mask.shape == in_kl.shape:
        in_kl = in_kl & attention_mask.bool()
    counted = (targets != -100).sum()
    kl_counted = in_kl.sum()
    items = (counted, kl_counted) if num_items is None else (num_items, num_items)
    hidden = hidden.to(compute_dtype(hidden))
    loss, sums = _FusedLossKL.apply(
        hidden.reshape(-1, hidden.size(-1)),
        ref_hidden.reshape(-1, ref_hidden.size(-1)),
        weights,
        targets.reshape(-1).contiguous(),
        in_kl.reshape(-1).to(torch.uint8).contiguous(),
        tuple(_device_divisor(n, hidden.device) for n in items),
        kl,
        torch.is_grad_enabled() and hidden.requires_grad,
    )
    return loss, sums, counted, kl_counted


def fused_kl(
    hidden: torch.Tensor,
    ref_hidden: torch.Tensor,
    weights: tuple[torch.Tensor, torch.Tensor],
    kl: KLTerm,
) -> torch.Tensor | None:
    """``coef * T^2 * mean KL`` over all rows, or ``None`` where the kernel cannot give it."""
    wanted = torch.is_grad_enabled() and hidden.requires_grad
    here = all(w.device == hidden.device and not w.requires_grad for w in weights)
    if not here or (wanted and _halves(hidden)) or not hidden.is_cuda:
        return None
    if kernel_problem(hidden.dtype, len(weights[0]), hidden.device, softcap=kl.softcap):
        return None
    items = _device_divisor(len(hidden), hidden.device)
    return _FusedLossKL.apply(
        hidden,
        ref_hidden,
        weights,
        None,
        torch.ones(len(hidden), dtype=torch.uint8, device=hidden.device),
        (items, items),
        kl,
        wanted,
    )[0]


# --- PyTorch: any head, on any device ---

# ``fn(logits, rows, wanted)`` gives values by row and yields ``(i, slope)``: the gradient of value
# ``i`` with respect to its row's logits, for the first ``wanted`` values.
RowMath = Callable[[torch.Tensor, slice, int], tuple[tuple[Any, ...], Iterator[Any]]]


def _weighted(slopes: Any, scales: Any) -> Any:
    total: Any = None
    for slope, scale in zip(slopes, scales):
        if scale is not None:
            part = slope * scale.to(slope.device).unsqueeze(1)
            total = part if total is None else total + part
    return total


class _LogitRows(torch.autograd.Function):
    """``fn`` over the logits of one chunk, for a head that needs a gradient of its own."""

    @staticmethod
    def forward(ctx: Any, logits: torch.Tensor, fn: RowMath, rows: slice, count: int) -> Any:
        ctx.set_materialize_grads(False)
        values, slopes = fn(logits, rows, count)
        by_value = dict(slopes)
        ctx.save_for_backward(*(by_value[i] for i in range(count)))
        ctx.mark_non_differentiable(*(v for v in values[count:] if v is not None))
        return values

    @staticmethod
    def backward(ctx: Any, *scales: Any) -> tuple[Any, ...]:
        return _weighted(ctx.saved_tensors, scales), None, None, None


class _RowGradients(torch.autograd.Function):
    """``fn`` over the logits of all rows, keeping each row's gradient in place of its logits.

    The gradients are kept divided by ``over``, the number the caller divides the sum of the rows
    by, so that they are rounded once. Float16 would also round small ones to zero, so there they
    are scaled up and kept in float32.
    """

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        project: Any,
        fn: RowMath,
        size: int,
        wanted: int,
        over: float,
    ) -> tuple[Any, ...]:
        ctx.set_materialize_grads(False)
        halves = _halves(hidden)
        kept = torch.float32 if halves or wanted > 1 else hidden.dtype
        lift = 2.0 ** round(math.log2(over)) * _HALF_SCALE if halves else 1.0
        gradients = [torch.empty_like(hidden, dtype=kept) for _ in range(wanted)]
        chunks = []
        for rows in _slices(hidden.size(0), size) or [slice(0, 0)]:
            piece = hidden[rows].detach().to(kept).requires_grad_(wanted > 0)
            with torch.set_grad_enabled(wanted > 0):
                logits = project(piece)
            values, slopes = fn(logits.detach(), rows, wanted)
            chunks.append(values)
            for left, (i, slope) in zip(range(wanted - 1, -1, -1), slopes):
                slope = slope if lift == over else slope.mul_(lift / over)
                part = torch.autograd.grad(logits, piece, slope, retain_graph=left > 0)[0]
                gradients[i][rows] = part.div_(lift) if halves else part
            del logits, slopes
        joined = [None if part[0] is None else torch.cat(part) for part in zip(*chunks)]
        ctx.mark_non_differentiable(*(v for v in joined[max(1, wanted) :] if v is not None))
        ctx.save_for_backward(*gradients)
        ctx.dtype = hidden.dtype
        ctx.over = over
        return tuple(joined)

    @staticmethod
    def backward(ctx: Any, *scales: Any) -> tuple[Any, ...]:
        scales = [None if scale is None else scale * ctx.over for scale in scales]
        total = _weighted(ctx.saved_tensors, scales)
        return None if total is None else total.to(ctx.dtype), *(None,) * 5


def by_rows(
    project: Callable[[torch.Tensor], torch.Tensor],
    fn: RowMath,
    hidden: torch.Tensor,
    *,
    chunk_size: int,
    count: int = 1,
    head: Any = None,
    over: float = 1.0,
) -> list[Any]:
    """Every value of ``fn`` for all rows, holding the logits of one chunk at a time.

    The first ``count`` values can be differentiated; ``over`` is what the caller divides their sum
    by. A trainable ``head`` needs its own gradient, so its chunks run again in the backward pass.
    """
    weights = head.parameters() if isinstance(head, torch.nn.Module) else head
    weights = weights if isinstance(weights, (tuple, Iterator)) else (weights,)
    trains = any(getattr(w, "requires_grad", False) for w in weights)
    if not trains or not torch.is_grad_enabled():
        wanted = count if torch.is_grad_enabled() and hidden.requires_grad else 0
        return list(_RowGradients.apply(hidden, project, fn, chunk_size, wanted, over))

    def values(chunk: torch.Tensor, rows: slice) -> Any:
        return _LogitRows.apply(project(chunk), fn, rows, count)

    size = max(chunk_size, _HEAD_ROWS)
    parts = [
        checkpoint(values, hidden[rows], rows, use_reentrant=False)
        for rows in _slices(hidden.size(0), size) or [slice(0, 0)]
    ]
    return [None if part[0] is None else torch.cat(part) for part in zip(*parts)]


def token_stats(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    project: Callable[[torch.Tensor], torch.Tensor],
    *,
    entropy: bool = False,
    top1: bool = False,
    mean_logit: bool = False,
    **chunks: Any,
) -> list[Any]:
    """``[log-probability of the target, entropy, top-1, mean logit]`` by row; see :func:`by_rows`."""

    def stats(logits: torch.Tensor, rows: slice, wanted: int) -> Any:
        log_p = logits.log_softmax(-1)
        target = targets[rows].to(logits.device).unsqueeze(-1)
        taken = log_p.gather(-1, target)
        p = log_p.exp() if entropy or wanted else log_p
        spent = -(p * log_p).sum(-1, keepdim=True) if entropy else None
        values = (
            taken.squeeze(-1),
            spent.squeeze(-1) if entropy else None,
            logits.argmax(-1) == target.squeeze(-1) if top1 else None,
            logits.mean(-1) if mean_logit else None,
        )

        def slopes() -> Iterator[Any]:
            if wanted > 1:
                yield 1, log_p.add_(spent).mul_(p).neg_()
            if wanted:
                yield 0, p.neg_().scatter_(-1, target, -torch.expm1(taken))

        return values, slopes()

    return by_rows(project, stats, hidden, **chunks)


def divergence(
    hidden: torch.Tensor,
    ref_hidden: torch.Tensor,
    project: Callable[[torch.Tensor], torch.Tensor],
    ref_project: Callable[[torch.Tensor], torch.Tensor],
    *,
    mode: str,
    **chunks: Any,
) -> torch.Tensor:
    """Forward KL, reverse KL or Jensen-Shannon divergence by row; see :func:`by_rows`."""

    def gap(logits: torch.Tensor, rows: slice, wanted: int) -> Any:
        own = logits.log_softmax(-1)
        with torch.no_grad():
            other = ref_project(ref_hidden[rows].detach()).log_softmax(-1).to(own.device)
        if mode == "forward_kl":
            q = other.exp()
            total = other.sub_(own).mul_(q).sum(-1)
            return (total,), ((0, own.exp_().sub_(q)) for _ in range(wanted))
        p = own.exp()
        if mode == "reverse_kl":
            own.sub_(other)
            total = (p * own).sum(-1, keepdim=True)
            return (total.squeeze(-1),), ((0, own.sub_(total).mul_(p)) for _ in range(wanted))
        most = math.log(2.0)
        mixed = torch.logaddexp(other, own).sub_(most)
        q = other.exp()
        total = (p * own.sub_(mixed)).sum(-1, keepdim=True)
        both = (total + other.sub_(mixed).mul_(q).sum(-1, keepdim=True)) / 2
        inside = ((both >= 0.0) & (both <= most)) / 2
        value = both.nan_to_num(nan=0.0, posinf=most).clamp(0.0, most).squeeze(-1)
        return (value,), ((0, own.sub_(total).mul_(p).mul_(inside)) for _ in range(wanted))

    return by_rows(project, gap, hidden, **chunks)[0]


# --- The output head of a packed GGUF model ---


def _decoded_tiles(head: Any, size: int) -> Iterator[tuple[slice, torch.Tensor]]:
    for start in range(0, head.out_features, size):
        count = min(size, head.out_features - start)
        yield slice(start, start + count), head.rows(start, count).decode(head.compute_dtype)


class _PackedProjection(torch.autograd.Function):
    """``hidden @ weight.T`` in float32, a slice of the vocabulary decoded at a time."""

    @staticmethod
    def forward(ctx: Any, hidden: torch.Tensor, head: Any, tile: int) -> torch.Tensor:
        ctx.head = head
        ctx.tile = tile
        ctx.dtype = hidden.dtype
        shape = (hidden.size(0), head.out_features)
        logits = torch.empty(shape, dtype=torch.float32, device=hidden.device)
        for columns, weight in _decoded_tiles(head, tile):
            logits[:, columns] = torch.mm(hidden.to(weight.dtype), weight.t()).float()
        return logits

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[Any, ...]:
        shape = (grad.size(0), ctx.head.in_features)
        total = torch.zeros(shape, dtype=torch.float32, device=grad.device)
        for columns, weight in _decoded_tiles(ctx.head, ctx.tile):
            total += torch.mm(grad[:, columns].to(weight.dtype), weight).float()
        return total.to(ctx.dtype), None, None


def _project_packed_head_tiled(
    head: Any, hidden: torch.Tensor, *, vocab_tile: int = _VOCAB_TILE
) -> torch.Tensor:
    logits = _PackedProjection.apply(hidden, head, vocab_tile)
    return logits if head.bias is None else logits + head.bias.to(logits)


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
    """Per-token ``(log_probs, entropy, is_top1, mean_logits)`` for TRL's ``FusedCausalLMOutput``."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature!r}")
    return _target_stats(
        head,
        hidden_states,
        targets,
        lambda chunk: _project_chunk(chunk, head, temperature, softcap or None, logit_scale),
        entropy=compute_entropy,
        top1=compute_top1,
        mean_logit=compute_mean_logits,
        chunk_size=chunk_size,
        count=2 if compute_entropy and differentiable_entropy else 1,
    )


def _target_stats(
    head: Any, hidden_states: Any, targets: Any, project: Any, **how: Any
) -> tuple[Any, ...]:
    """:func:`token_stats` over the tokens that have a target, laid out as ``targets``."""
    flat = targets.reshape(-1).to(device=hidden_states.device, dtype=torch.long)
    kept = kept_rows(flat, None, -100)
    rows = hidden_states.reshape(-1, hidden_states.size(-1))
    stats = token_stats(
        rows if kept is None else rows.index_select(0, kept),
        flat if kept is None else flat[kept],
        project,
        head=head,
        **how,
    )
    return tuple(None if v is None else spread(v, kept, targets.shape) for v in stats)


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
) -> Any:
    """Causal-LM cross-entropy; with ``return_metrics`` also top-1 hits, entropy and token count."""
    if labels is None and shift_labels is None:
        raise ValueError("packed_chunked_causal_lm_loss requires either labels or shift_labels.")
    targets = labels if shift_labels is None else shift_labels
    if shift_labels is None and hidden_states.ndim >= 3:
        hidden_states = hidden_states[..., :-1, :]
        targets = labels[..., 1:]
    counted = (targets != -100).sum()
    items = max(1.0, float(counted if num_items_in_batch is None else num_items_in_batch))
    log_probs, entropy, top1, _ = _target_stats(
        head,
        hidden_states,
        targets,
        lambda chunk: _project_chunk(chunk, head, 1.0, softcap or None, 1.0),
        entropy=return_metrics,
        top1=return_metrics,
        chunk_size=chunk_size,
        over=items,
    )
    loss = -log_probs.sum() / items
    return (loss, top1.float().sum(), entropy.sum(), counted) if return_metrics else loss


# --- Whether TRL's trainer may use the Triton path ---


def output_head(target: Any) -> Any:
    head = getattr(target, "lm_head", None)
    return target.get_output_embeddings() if head is None else head


def _head_problem(target: Any, done: str) -> str | None:
    """Why the fused loss cannot stand in for ``target``'s output head, or ``None``."""
    from actuator.adapters.trl.fastpath.chunked_lm_head import logit_scale_and_softcap

    if not hasattr(target, "base_model"):
        return f"the model has no base_model decoder stack; {done}"
    head = output_head(target)
    weight = getattr(head, "weight", None)
    if weight is None:
        return f"the model has no lm_head output projection; {done}"
    scale = logit_scale_and_softcap(target)[0]
    checks = (
        (
            getattr(head, "bias", None) is not None,
            "the output head carries a bias, which fused_loss does not add",
        ),
        (scale != 1.0, f"the model scales its logits by {scale}, which fused_loss does not apply"),
        (
            getattr(head, "is_gguf_linear", False),
            "the output head is a packed GGUF module (ActuatorGGUFOutputHead)",
        ),
        (
            hasattr(weight, "quant_state") or not weight.is_floating_point(),
            "the output head weight is quantized or not floating-point",
        ),
        (weight.dim() != 2, "the output head weight is not 2-dimensional"),
        (
            weight.requires_grad,
            "the output head trains and fused_loss gives the head's weight no gradient",
        ),
        (weight.device.type != "cuda", "the output head is not on a CUDA device"),
        (importlib.util.find_spec("triton") is None, "Triton is not installed"),
    )
    why = next((msg for bad, msg in checks if bad), None)
    return None if why is None else f"{why}; {done}"


def causal_lm(trainer: Any, model: Any) -> Any:
    return base_of(trainer.accelerator.unwrap_model(model))
