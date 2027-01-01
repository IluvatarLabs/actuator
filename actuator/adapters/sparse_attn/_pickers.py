"""Published sparse-attention block masks, dynamic block routers, and 1-token decode gather."""

from __future__ import annotations

import functools
import math
from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask, create_block_mask

from actuator.adapters.inference import _kv_layers as kvl
from actuator.adapters.sparse_attn import SparseAttentionConfig as Cfg
from actuator.adapters.trl.fastpath._patch import base_of
from actuator.modeling.probes import _find_layer_lists

T = torch.Tensor


def discover_full_attention_layers(model: Any) -> list[tuple[int, Any]]:
    base = base_of(model)
    types = list(getattr(kvl._text_config(base), "layer_types", None) or ())
    for stack in _find_layer_lists(base):
        found = [
            (i, ly.self_attn)
            for i, ly in enumerate(stack)
            if getattr(ly, "self_attn", None) is not None
            and (i >= len(types) or str(types[i]) == "full_attention")
        ]
        if found:
            return found
    return []


def sdpa_bhsd(q: Any, k: Any, v: Any, scale: float, mask: Any = None, drop: float = 0.0) -> T:
    causal = mask is None and q.shape[2] > 1
    gqa = q.shape[1] != k.shape[1]
    out = F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, dropout_p=drop, is_causal=causal, scale=scale, enable_gqa=gqa
    )
    return out.transpose(1, 2).contiguous()


def apply_pad_mask(qp: Any, kp: Any, vis: Any, vlen: Any) -> Any:
    return vis if vlen is None else torch.where(qp < vlen, vis & (kp < vlen), kp == 0)


def _make_win(dims: tuple[int, ...], ret: Any, vlen: Any, dev: Any) -> Any:
    ql = dims[0]
    kl = dims[1]
    sink = dims[2]
    win = dims[3]
    blk = dims[4]
    q_off = dims[5]

    def mod(b: Any, h: Any, qi: Any, ki: Any) -> Any:
        qp = qi + q_off
        st = (ki < sink) | ((qp - ki) < win)
        vis = (ki <= qp) & (st if ret is None else (ret[h] | st))
        return apply_pad_mask(qp, ki, vis, None if vlen is None else vlen[b])

    bs = None if vlen is None else vlen.shape[0]
    nh = None if ret is None else ret.shape[0]
    return create_block_mask(mod, bs, nh, ql, kl, device=dev, BLOCK_SIZE=(blk, blk))


@functools.lru_cache(maxsize=24)
def _cached_win(dims: tuple[int, ...], bits: tuple[bool, ...] | None, dev_s: str, inf: bool) -> Any:
    return _make_win(dims, None if bits is None else torch.tensor(bits, device=dev_s), None, dev_s)


def window_block_mask(ql: int, kl: int, cfg: Cfg, dev: Any, q_off: int, ret: Any, vlen: Any) -> Any:
    dims = (ql, kl, cfg.sink_tokens, cfg.window_size, cfg.block_size, q_off)
    if vlen is None:
        bits = None if ret is None else tuple(map(bool, ret.tolist()))
        return _cached_win(dims, bits, str(dev), torch.is_inference_mode_enabled())
    return _make_win(dims, None if ret is None else ret.to(dev, dtype=torch.bool), vlen, dev)


def _pool(x: T, blk: int, minmax: bool = False) -> Any:
    bsz = x.shape[0]
    heads = x.shape[1]
    length = x.shape[2]
    dim = x.shape[3]
    pad = (blk - (length % blk)) % blk
    if pad and minmax:
        xp = torch.cat((x, x[:, :, -1:, :].expand(-1, -1, pad, -1)), 2)
    else:
        xp = F.pad(x, (0, 0, 0, pad)) if pad else x
    v = xp.reshape(bsz, heads, xp.shape[2] // blk, blk, dim)
    if minmax:
        return v.amin(3).float(), v.amax(3).float()
    out = v.mean(3).float()
    if pad:
        out[:, :, -1, :] = v[:, :, -1, : blk - pad, :].float().mean(2)
    return out


def _prune_top_p(sc: T, rem: T, top_p: float, top_k: int) -> T:
    if top_k <= 0:
        return sc.masked_fill(rem, float("-inf"))
    probs = torch.nan_to_num(F.softmax(sc.masked_fill(~rem, float("-inf")), dim=-1), 0.0)
    vals, idx = torch.topk(probs, k=min(top_k, sc.shape[-1]), dim=-1)
    keep = (vals > 0) & ((vals.cumsum(-1) - vals) < top_p)
    keep[..., 0] = vals[..., 0] > 0
    picked = torch.zeros_like(sc, dtype=torch.bool).scatter_(-1, idx, keep)
    return sc.masked_fill(rem & ~picked, float("-inf"))


@torch.no_grad()
def route_block_topk(
    q: T, k: T, cfg: Cfg, method: str, q_off: int, vlen: Any, k_off: Any = None
) -> tuple[T, T]:
    bsz = q.shape[0]
    h_q = q.shape[1]
    ql = q.shape[2]
    dim = q.shape[3]
    blk = cfg.block_size
    dev = q.device
    gqa = h_q // k.shape[1]
    qb = q[:, :, ::blk].float().mul(1.0 / math.sqrt(dim))
    is_mm = (cfg.scorer or ("quest_minmax" if method == "quest" else "mean")) == "quest_minmax"
    pooled = _pool(k, blk, is_mm)
    k_lo = pooled[0].repeat_interleave(gqa, 1).mT if is_mm else None
    k_hi = (pooled[1] if is_mm else pooled).repeat_interleave(gqa, 1).mT
    nq = qb.shape[2]
    nk = k_hi.shape[-1]
    kids = torch.arange(nk, device=dev)[None, :]
    loc_keep = max(1, cfg.local_blocks)
    max_ov = 1 if (ql > 1 and (q_off % blk) != 0) else 0
    ke = min(nk, max(1, cfg.sink_blocks + loc_keep + max_ov + cfg.top_k_blocks))
    sel = torch.full((bsz, h_q, nq, ke), -1, dtype=torch.int32, device=dev)
    kv_ok = None if vlen is None else ((kids * blk) < vlen.to(dev)[:, None]) | (kids == 0)
    sink_lo = None if k_off is None else (k_off.to(dev) // blk)[:, None]
    if sink_lo is not None:
        left_ok = kids >= sink_lo
        kv_ok = left_ok if kv_ok is None else (kv_ok & left_ok)
    sink_m = (
        kids < cfg.sink_blocks
        if sink_lo is None
        else ((kids >= sink_lo) & (kids < sink_lo + cfg.sink_blocks))
    )
    sink_b = sink_m[None, None] if sink_lo is None else sink_m[:, None, None, :]
    for qs in range(0, nq, 512):
        qe = min(nq, qs + 512)
        qc = qb[:, :, qs:qe]
        qp = F.relu(qc) if k_lo is not None else qc
        sc = torch.matmul(qp, k_hi) + (0 if k_lo is None else torch.matmul(qc - qp, k_lo))
        q_idx = torch.arange(qs, qe, device=dev)
        q_start = q_off + q_idx * blk
        q_end = q_off + ((q_idx + 1) * blk - 1).clamp(max=ql - 1)
        ok = ((kids * blk) <= q_end[:, None])[None, None]
        ok = ok if kv_ok is None else ok & kv_ok[:, None, None, :]
        first_loc = (q_start // blk).clamp(0, nk - 1)[:, None]
        last_loc = (q_end // blk).clamp(0, nk - 1)[:, None]
        loc = (kids <= last_loc) & (kids > first_loc - loc_keep)
        forced = (sink_b | loc[None, None]) & ok
        rem = ok & ~forced
        if cfg.top_k_blocks <= 0:
            sc = sc.masked_fill(rem, float("-inf"))
        elif cfg.top_p is not None:
            sc = _prune_top_p(sc, rem, cfg.top_p, cfg.top_k_blocks)
        sc = sc.clamp(max=1e20).masked_fill(~ok, float("-inf")).masked_fill(forced, 1e30)
        vals, idx = torch.topk(sc, k=ke, dim=-1, sorted=False)
        sel[:, :, qs:qe] = torch.where(torch.isfinite(vals), idx, -1).to(torch.int32)
    ordered, _ = torch.where(sel >= 0, sel, nk).sort(dim=-1)
    valid = ordered < nk
    indices = torch.zeros((bsz, h_q, nq, nk), dtype=torch.int32, device=dev)
    indices[..., :ke] = ordered.masked_fill(~valid, 0).to(torch.int32)
    return valid.sum(-1, dtype=torch.int32).clamp_min(1).contiguous(), indices.contiguous()


def blocks_to_flex_mask(cnt: T, idx: T, lens: Any, blk: int, q_off: int, vlen: Any) -> Any:
    def mod(b: Any, h: Any, qi: Any, ki: Any) -> Any:
        qp = qi + q_off
        return apply_pad_mask(qp, ki, ki <= qp, None if vlen is None else vlen[b])

    kw = {"BLOCK_SIZE": (blk, blk), "mask_mod": mod, "seq_lengths": lens}
    return BlockMask.from_kv_blocks(cnt, idx, compute_q_blocks=torch.is_grad_enabled(), **kw)


def dense_sparse_mask(
    m: str, q: T, k: T, cfg: Cfg, q_off: int, ret: Any, vlen: Any, k_off: Any = None
) -> T:
    bsz = q.shape[0]
    h_q = q.shape[1]
    ql = q.shape[2]
    kl = k.shape[2]
    dev = q.device
    qp = torch.arange(ql, device=dev)[:, None] + q_off
    kp = torch.arange(kl, device=dev)[None, :]
    causal = (kp <= qp)[None, None]
    if m in ("sliding_sink", "duo_heads"):
        if k_off is None:
            sink_m = (kp < cfg.sink_tokens)[None, None]
        else:
            ko = k_off.to(dev)[:, None, None, None]
            kp4 = kp[None, None]
            sink_m = (kp4 >= ko) & ((kp4 - ko) < cfg.sink_tokens)
        st = sink_m | ((qp - kp) < cfg.window_size)[None, None]
        vis = causal & (st if m == "sliding_sink" else (ret.to(dev)[None, :, None, None] | st))
    else:
        cnt, idx = route_block_topk(q, k, cfg, m, q_off, vlen, k_off=k_off)
        nk = idx.shape[3]
        bm = torch.zeros((bsz, h_q, cnt.shape[2], nk + 1), dtype=torch.bool, device=dev)
        valid = torch.arange(nk, device=dev) < cnt.unsqueeze(-1)
        safe = torch.where(valid, idx.long(), nk)
        bm.scatter_(3, safe, True)
        bm = bm[..., :nk]
        tm = bm.repeat_interleave(cfg.block_size, 2)[:, :, :ql]
        vis = tm.repeat_interleave(cfg.block_size, 3)[:, :, :, :kl] & causal
    lim = None if vlen is None else vlen.to(dev)[:, None, None, None]
    return apply_pad_mask(qp[None, None], kp[None, None], vis, lim)


def decode_one_token_sparse(q: T, k: T, v: T, m: str, cfg: Cfg, sc: float, ret: Any, vl: Any) -> T:
    h_q = q.shape[1]
    dim = q.shape[3]
    kl = k.shape[2]
    dev = q.device
    if m == "sliding_sink" and vl is None and kl > cfg.sink_tokens + cfg.window_size:
        ks = torch.cat((k[:, :, : cfg.sink_tokens], k[:, :, -cfg.window_size :]), 2)
        vs = torch.cat((v[:, :, : cfg.sink_tokens], v[:, :, -cfg.window_size :]), 2)
        return sdpa_bhsd(q, ks, vs, sc)
    if m in ("sliding_sink", "duo_heads"):
        return sdpa_bhsd(q, k, v, sc, dense_sparse_mask(m, q, k, cfg, kl - 1, ret, vl))
    cnt, idx = route_block_topk(q, k, cfg, m, kl - 1, vl)
    mb = int(cnt.max().item())
    offs = torch.arange(cfg.block_size, device=dev)
    tidx = (idx[:, :, 0, :mb].long().unsqueeze(-1) * cfg.block_size + offs).flatten(-2)
    lim = kl if vl is None else vl.to(dev)[:, None, None].clamp(max=kl)
    ok = (torch.arange(mb, device=dev) < cnt[:, :, 0:1]).repeat_interleave(cfg.block_size, -1)
    ok = ok & (tidx < lim)
    ok[..., 0] = True
    rep = h_q // k.shape[1]
    gi = tidx.clamp(0, kl - 1).unsqueeze(-1).expand(-1, -1, -1, dim)
    ke = k.repeat_interleave(rep, 1) if rep > 1 else k
    ve = v.repeat_interleave(rep, 1) if rep > 1 else v
    return sdpa_bhsd(q, torch.gather(ke, 2, gi), torch.gather(ve, 2, gi), sc, ok.unsqueeze(2))
