"""Memory-bounded QSA attention for Qwen4 architectures.

transformers gives an attention function whose name says ``flash`` the rows its indexer selected
instead of a dense mask. The function here reads those rows with a Triton kernel; the indexer,
patched to work out rows a block of queries at a time, may hand it the plan instead of the table.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from collections.abc import Iterator
from typing import Any, Literal, NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from actuator.adapters.trl.fastpath._patch import Patches, inactive

NAME = "actuator_indexed_flash"
DEFAULT_ATTN_Q_CHUNK_MAX_TABLE_BYTES: int = 256 * 1024 * 1024
_SETTINGS = "_actuator_qsa_settings"
_PATCHES = "_actuator_qsa_patches"


class _Settings(NamedTuple):
    q_chunk: int = 1024
    attn_q_chunk: int | Literal["auto"] | None = "auto"
    attn_q_chunk_max_table_bytes: int = DEFAULT_ATTN_Q_CHUNK_MAX_TABLE_BYTES


class _Table(NamedTuple):
    """Rows already worked out, ``(batch, query, row)`` with -1 for none."""

    table: torch.Tensor

    def rows(self, start: int, end: int) -> torch.Tensor:
        return self.table[:, start:end]


class _IndexPlan(NamedTuple):
    """What the indexer knows before it scores a query; the tensors come first."""

    queries: torch.Tensor
    keys: torch.Tensor
    first_group: torch.Tensor
    complete_groups: torch.Tensor
    query_counts: torch.Tensor
    counts: torch.Tensor
    group_size: int
    token_budget: int
    scale: float

    @property
    def shape(self) -> tuple[int, int, int]:
        """The table's shape: batch, queries, rows listed per query."""
        return *self.queries.shape[:2], self.token_budget + self.group_size - 1

    def table(self, chunk: int) -> torch.Tensor:
        table = torch.empty(self.shape, dtype=torch.int32, device=self.queries.device)
        for start in range(0, self.shape[1], chunk):
            table[:, start : start + chunk] = self.rows(start, start + chunk)
        return table

    @torch.no_grad()
    def rows(self, start: int, end: int) -> torch.Tensor:
        with torch.autocast(self.queries.device.type, enabled=False):
            queries = self.queries[:, start:end].float()
            # One flat product: broadcasting would copy the keys once per query.
            scores = torch.bmm(queries.flatten(1, 2), self.keys).unflatten(1, queries.shape[1:3])
            scores = scores.relu_().sum(dim=-2) / self.scale
        complete = self.complete_groups[:, start:end]
        candidates = torch.arange(scores.shape[-1], device=scores.device)
        hidden = (candidates < self.first_group[:, start:end]) | (candidates >= complete)
        scores = scores.masked_fill(hidden, float("-inf"))
        budget = min(self.token_budget // self.group_size, scores.shape[-1])
        best, groups = scores.topk(budget, dim=-1)
        groups = groups.masked_fill(best == float("-inf"), -1)
        offsets = torch.arange(self.group_size, device=scores.device)
        ranks = (groups[..., None] * self.group_size + offsets).flatten(-2).clamp_min(-1)
        ranks = F.pad(ranks, (0, self.token_budget - ranks.shape[-1]), value=-1)
        tail = complete * self.group_size + offsets[:-1]
        tail = tail.masked_fill(tail >= self.query_counts[:, start:end], -1)
        ranks = torch.cat((ranks, tail), dim=-1)
        rows = torch.searchsorted(self.counts, ranks.flatten(1), right=True, out_int32=True)
        # The counts of a static cache start below zero.
        rows = rows.view_as(ranks) - 1 + self.counts[:, :1, None].to(torch.int32)
        return rows.masked_fill(ranks < 0, -1)


def _resolve_rope_fn(module: nn.Module) -> Any:
    return sys.modules[type(module).__module__].apply_rotary_pos_emb


@torch.no_grad()
def _index_plan(
    indexer: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor,
) -> _IndexPlan:
    """The first half of transformers' ``QSAIndexer.forward``, up to scoring."""
    rotate = _resolve_rope_fn(indexer)
    group = sys.modules[type(indexer).__module__].prepare_compression_groups
    size = indexer.index_head_dim
    group_size = indexer.compress_ratio
    batch, length = hidden_states.shape[:2]
    cos, sin = position_embeddings
    projected = indexer.index_qk_proj(hidden_states).unflatten(-1, (-1, size))
    queries = indexer.q_layernorm(projected[:, :, : indexer.index_n_heads])
    queries = rotate(queries, cos=cos, sin=sin, unsqueeze_dim=2)
    keys = projected[:, :, -1]
    angles = [angle.expand(batch, -1, -1) for angle in (cos, sin)]
    groups = group(torch.cat((keys, *angles), dim=-1), attention_mask, group_size=group_size)[0]
    members, cos, sin = groups.split([size, cos.shape[-1], cos.shape[-1]], dim=-1)
    pooled = indexer.k_layernorm(members.float().mean(dim=2).to(keys.dtype))
    pooled = rotate(pooled[:, :, None], cos=cos[:, :, 0], sin=sin[:, :, 0], unsqueeze_dim=2)

    counts = torch.atleast_2d(attention_mask).contiguous()
    recent = counts[:, -(length + 1) :, None]
    steps = recent.diff(dim=1)
    query_counts = recent[:, 1:].masked_fill(steps == 0, 0)
    starts = torch.where(steps > 1, query_counts - 1, 0).cummax(dim=1)[0]
    return _IndexPlan(
        queries=queries,
        keys=pooled.squeeze(2).transpose(-1, -2).float(),
        first_group=starts // group_size,
        complete_groups=query_counts // group_size,
        query_counts=query_counts,
        counts=counts,
        group_size=group_size,
        token_budget=indexer.token_budget,
        scale=math.sqrt(size),
    )


def _pad(size: int) -> int:
    return max(16, 1 << (size - 1).bit_length())


def _kernel_takes(query: torch.Tensor, key: torch.Tensor) -> bool:
    group = query.shape[1] // key.shape[1]
    size = query.shape[-1]
    full = query.dtype == torch.float32
    return (
        query.is_cuda
        and (full or query.dtype in (torch.float16, torch.bfloat16))
        and size <= 256
        and group <= (64 if size <= 128 else 32)
        and not (full and _pad(group) * _pad(size) > 8192)
        and importlib.util.find_spec("triton") is not None
    )


def _launch(
    kernel: Any, tensors: tuple[torch.Tensor, ...], scale: float, *needs: tuple[bool, ...]
) -> None:
    query, key = tensors[:2]
    batch, heads, length, size = query.shape
    group = heads // key.shape[1]
    wide = size > 128
    full = query.dtype == torch.float32
    block = 64
    if wide and needs:
        block = 32
    if wide and (full or group > 16):
        block = 16
    with torch.cuda.device(query.device):
        kernel[(length, key.shape[1], batch)](
            tensors,
            tuple(tensor.stride()[:3] for tensor in tensors),
            (key.shape[2], tensors[3].shape[-1]),
            scale,
            (group, _pad(group), size, _pad(size), block),
            "ieee" if full else None,
            *needs,
            num_warps=8 if wide else 4,
            num_stages=1 if wide else 2,
        )


def _unit_stride(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


def _spans(indices: _Table | _IndexPlan, length: int, chunk: int) -> Iterator[tuple[Any, Any]]:
    for start in range(0, length, chunk):
        end = min(length, start + chunk)
        yield (slice(None), slice(None), slice(start, end)), _unit_stride(indices.rows(start, end))


class _IndexedAttention(torch.autograd.Function):
    """Attention of each query over its listed rows, the lists worked out ``chunk`` queries at a time."""

    @staticmethod
    def forward(
        ctx: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        scale: float,
        chunk: int,
        rebuild: Any,
        *index: torch.Tensor,
    ) -> torch.Tensor:
        from actuator.adapters.trl.fastpath._qsa_triton import attend

        q, k, v = (_unit_stride(state) for state in (query, key, value))
        batch, heads, length, size = q.shape
        out = q.new_empty((batch, length, heads, size)).transpose(1, 2)
        logsum = torch.empty((batch, heads, length), dtype=torch.float32, device=q.device)
        for at, rows in _spans(rebuild(*index), length, chunk):
            _launch(attend, (q[at], k, v, rows, out[at], logsum[at]), scale)
        ctx.save_for_backward(q, k, v, out, logsum, *index)
        ctx.facts = (scale, chunk, rebuild)
        return out

    @staticmethod
    def backward(ctx: Any, upstream: torch.Tensor) -> tuple[Any, ...]:
        from actuator.adapters.trl.fastpath._qsa_triton import attend_backward

        q, k, v, out, logsum, *index = ctx.saved_tensors
        scale, chunk, rebuild = ctx.facts
        needs = ctx.needs_input_grad[:3]
        up = _unit_stride(upstream.to(q.dtype))
        unused = q.new_empty((1, 1, 1, 1), dtype=torch.float32)
        d_q = torch.empty_like(q) if needs[0] else q
        d_k = torch.zeros_like(k, dtype=torch.float32) if needs[1] else unused
        d_v = torch.zeros_like(v, dtype=torch.float32) if needs[2] else unused
        for at, rows in _spans(rebuild(*index), q.shape[2], chunk):
            states = (q[at], k, v, rows, out[at], logsum[at], up[at], d_q[at], d_k, d_v)
            _launch(attend_backward, states, scale, needs)
        grads = (d_q, d_k.to(k.dtype), d_v.to(v.dtype))
        wanted = (grad if need else None for grad, need in zip(grads, needs, strict=True))
        return *wanted, *(None for _ in range(3 + len(index)))


def qsa_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor | _IndexPlan,
    scaling: float | None = None,
    *,
    q_chunk: int | None = None,
) -> torch.Tensor:
    """Exact attention of each query over the rows listed for it; -1 in a list is no row."""
    listed = indices if isinstance(indices, _IndexPlan) else _Table(indices)
    tensors = [field for field in listed if isinstance(field, torch.Tensor)]
    kind = type(listed)
    facts = listed[len(tensors) :]

    def rebuild(*saved: torch.Tensor) -> _Table | _IndexPlan:
        return kind(*saved, *facts)

    scale = query.shape[-1] ** -0.5 if scaling is None else float(scaling)
    chunk = q_chunk or query.shape[2]
    return _IndexedAttention.apply(query, key, value, scale, chunk, rebuild, *tensors)


def indexed_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Any,
    *,
    indices: torch.Tensor | _IndexPlan,
    scaling: float | None = None,
    dropout: float = 0.0,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """The kernel where it can run, transformers' SDPA over a dense mask where it cannot."""
    settings: _Settings = getattr(module, _SETTINGS)
    takes = _kernel_takes(query, key)
    chunk = settings.attn_q_chunk
    if isinstance(indices, _IndexPlan):
        if chunk == "auto":
            large = 4 * math.prod(indices.shape) > settings.attn_q_chunk_max_table_bytes
            chunk = settings.q_chunk if large and takes else None
        if chunk is not None and not takes and not dropout:
            raise NotImplementedError(
                "QSA chunked attention (attn_q_chunk) needs the Triton CUDA kernel: CUDA fp16/bf16/fp32 "
                f"Q/K/V with head_dim <= 256 and a supported GQA group; got Q={tuple(query.shape)} "
                f"{query.dtype} on {query.device}, K={tuple(key.shape)}. Patch with attn_q_chunk=None."
            )
        if chunk is None or dropout:
            indices = indices.table(settings.q_chunk)
    if takes and not dropout:
        by = chunk if isinstance(indices, _IndexPlan) else None
        out = qsa_sparse_attention(query, key, value, indices, scaling, q_chunk=by)
        return out.transpose(1, 2), None
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.masking_utils import build_selection_mask

    mask = build_selection_mask(indices, key.shape[2])[:, None]
    options = {**kwargs, "scaling": scaling, "dropout": dropout}
    return sdpa_attention_forward(module, query, key, value, mask, **options)


def _is_qsa_attention(module: nn.Module) -> bool:
    """Whether transformers would give this layer's attention function the rows of its indexer."""
    source = sys.modules.get(type(module).__module__)
    needed = ("build_attention_mask_from_topk", "prepare_compression_groups")
    indexer = getattr(module, "indexer", None)
    known = all(hasattr(source, name) for name in needed)
    return known and getattr(indexer, "index_kv_heads", None) == 1


def discover_qsa_attention_modules(model: nn.Module) -> list[nn.Module]:
    """Every Qwen4-style QSA attention layer in ``model``."""
    return [module for module in model.modules() if _is_qsa_attention(module)]


def _planned(indexer: nn.Module) -> Any:
    own = indexer.forward

    def forward(
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor,
        cache: Any = None,
        **kwargs: Any,
    ) -> torch.Tensor | _IndexPlan:
        if cache is None and kwargs.get("past_key_values") is None:
            return _index_plan(indexer, hidden_states, position_embeddings, attention_mask)
        return own(hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)

    return forward


def patch_qwen4_qsa_fastpath(
    model: nn.Module,
    *,
    q_chunk: int = 1024,
    attn_q_chunk: int | Literal["auto"] | None = "auto",
    attn_q_chunk_max_table_bytes: int = DEFAULT_ATTN_Q_CHUNK_MAX_TABLE_BYTES,
) -> dict[str, Any]:
    """Give every QSA attention layer of ``model`` the kernel and the chunked indexer."""
    if isinstance(attn_q_chunk, str):
        attn_q_chunk = "auto"
    unpatch_qwen4_qsa_fastpath(model)
    layers = discover_qsa_attention_modules(model)
    if not layers:
        return inactive("no QSA attention modules found on model")
    from transformers.modeling_utils import AttentionInterface

    AttentionInterface.register(NAME, indexed_attention_forward)
    settings = _Settings(q_chunk, attn_q_chunk, attn_q_chunk_max_table_bytes)
    patches = Patches()
    for layer in layers:
        patches.set(layer.indexer, "forward", _planned(layer.indexer))
        patches.set(layer, _SETTINGS, settings)
        patches.set(layer.config, "_attn_implementation_internal", NAME)
    setattr(model, _PATCHES, (patches, len(layers)))
    return {"active": True, "modules": len(layers), "why_not": None, **settings._asdict()}


def unpatch_qwen4_qsa_fastpath(model: nn.Module) -> dict[str, Any]:
    """Undo :func:`patch_qwen4_qsa_fastpath`."""
    patches, layers = vars(model).pop(_PATCHES, (Patches(), 0))
    patches.undo()
    return {"restored": layers, "restored_indexers": layers}
