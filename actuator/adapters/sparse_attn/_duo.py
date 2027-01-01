"""DuoAttention per-head sparsity calibration and real VRAM-saving ``DuoStreamingCache``."""

from __future__ import annotations

import contextlib
import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache, DynamicCache, DynamicLayer
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
from transformers.modeling_utils import AttentionInterface

from actuator.adapters.inference import _kv_layers as kvl
from actuator.adapters.sparse_attn import ATTN_IMPL_NAME
from actuator.adapters.sparse_attn._pickers import (
    apply_pad_mask,
    discover_full_attention_layers,
    sdpa_bhsd,
)
from actuator.adapters.trl.fastpath._patch import Patches, base_of
from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_json, read_json

_DIGEST_CHUNK = 16 * 1024 * 1024


def _combine_mask(base: torch.Tensor, ext: Any) -> torch.Tensor:
    if not isinstance(ext, torch.Tensor):
        return base
    em = ext.to(base.device)
    if em.shape[-1] > base.shape[-1]:
        em = em[..., : base.shape[-1]]
    if em.dtype == torch.bool:
        return base & em
    return em.masked_fill(~base, float("-inf"))


def _normalize_ext_mask(mask: Any, qp: torch.Tensor, seen: int, dev: Any) -> Any:
    if not isinstance(mask, torch.Tensor):
        return None
    if mask.ndim == 2:
        lim = mask.bool().sum(-1)[:, None, None, None].to(dev)
        kp = torch.arange(seen, device=dev)[None, :]
        return apply_pad_mask(qp[None, None], kp[None, None], (kp <= qp)[None, None], lim)
    if mask.ndim == 4:
        em = mask.to(dev)
        return em[..., :seen] if em.shape[-1] > seen else em
    return None


def _slice_eager_kw(
    kw: Mapping[str, Any] | None,
    scale: float,
    ids: list[int],
    h_q: int,
    k_pos: torch.Tensor | None,
    seen: int,
) -> dict[str, Any]:
    gkw = dict(kw or {})
    if gkw.get("scaling") is None:
        gkw["scaling"] = scale
    s_aux = gkw.get("s_aux")
    if isinstance(s_aux, torch.Tensor):
        if s_aux.ndim in (1, 2) and s_aux.shape[0] == h_q:
            gkw["s_aux"] = s_aux[ids]
        elif s_aux.ndim >= 3 and s_aux.shape[1] == h_q:
            gkw["s_aux"] = s_aux[:, ids]
    hm = gkw.get("head_mask")
    if isinstance(hm, torch.Tensor):
        if hm.ndim in (1, 3) and hm.shape[0] == h_q:
            gkw["head_mask"] = hm[ids]
        elif hm.ndim >= 2 and hm.shape[1] == h_q:
            gkw["head_mask"] = hm[:, ids]
    pb = gkw.get("position_bias")
    if isinstance(pb, torch.Tensor):
        if pb.ndim >= 2 and pb.shape[1] == h_q:
            pb = pb[:, ids]
        if k_pos is not None and pb.shape[-1] >= seen:
            pb = pb.index_select(-1, k_pos.to(pb.device))
        gkw["position_bias"] = pb
    return gkw


def model_weights_digest(model: Any) -> str:
    h = hashlib.blake2b(digest_size=16)
    for name, p in sorted(base_of(model).named_parameters()):
        if "lora_" in name:
            continue
        clean = name.replace(".base_layer.", ".")
        h.update(f"{clean}:{tuple(p.shape)}:{p.dtype}:{p.numel()};".encode())
        if p.device.type != "meta" and p.numel():
            raw = p.detach().reshape(-1).contiguous().view(torch.uint8)
            for chunk in raw.split(_DIGEST_CHUNK):
                h.update(chunk.cpu().numpy().tobytes())
        h.update(b"\x00")
    return h.hexdigest()


def load_head_profile(path: str | Path | None, *, model: Any = None) -> dict[str, Any]:
    if not path:
        raise ActuatorRefusal("duo_heads requires profile_path.", code="duo_heads_requires_profile")
    doc = read_json(Path(path).expanduser())
    if not isinstance(doc, dict) or not isinstance(doc.get("heads"), dict):
        raise ActuatorRefusal(f"{path}: invalid profile.", code="invalid_sparse_profile")
    exp = str(doc.get("weights_digest") or "").strip()
    if model is not None and (not exp or model_weights_digest(model) != exp):
        raise ActuatorRefusal(f"{path}: digest mismatch.", code="sparse_profile_weights_mismatch")
    return doc


def calibrate_duo_heads(model: Any, tok: Any, out: Any, texts: Any = None, opts: Any = None) -> Any:
    o = opts or {}
    sink = int(o.get("sink_tokens", 16))
    win = int(o.get("window_size", 256))
    steps = int(o.get("steps", 100))
    sparsity = float(o.get("sparsity", 0.5))
    base = base_of(model)
    layers = discover_full_attention_layers(base)
    if not layers:
        raise ActuatorRefusal("No full-attention layers for DuoAttention calibration.")
    text = kvl._text_config(base)
    h_kv = int(getattr(text, "num_key_value_heads", text.num_attention_heads))
    dev = next(base.parameters()).device
    min_len = sink + win + 1
    max_len = max(int(o.get("max_seq_len", 1024)), min_len + 64)
    if texts:
        raw = list(texts)
    else:
        reps = max(24, (min_len // 10) + 12)
        tpl = "Modular scheduling balances streaming cache eviction with long-range retrieval across layers. "
        raw = [f"Calibration sample {i}: " + tpl * (reps + i) for i in range(8)]
    kw = {"return_tensors": "pt", "truncation": True, "max_length": max_len}
    enc = [tok(t, **kw)["input_ids"].to(dev) for t in raw]
    enc = [x for x in enc if x.shape[1] >= min_len]
    if not enc:
        msg = f"Calibration inputs must exceed sink+window ({sink + win} tokens) for DuoAttention."
        raise ActuatorRefusal(msg, code="calibration_too_short")
    dec = next((getattr(base, k) for k in ("model", "transformer") if hasattr(base, k)), base)
    dec = base.get_decoder() if callable(getattr(base, "get_decoder", None)) else dec
    was_train = base.training
    had_grad = [p for p in base.parameters() if p.requires_grad]
    prev_impl = getattr(text, "_attn_implementation", None)
    base.eval().requires_grad_(False)
    gates = torch.nn.Parameter(torch.ones((len(layers), h_kv), device=dev))
    patches = Patches()
    mses: list[float] = []

    def calib_attn(mod: Any, q: Any, k: Any, v: Any, mask: Any, **akw: Any) -> Any:
        eager = kvl._needs_eager_fallback(mod, akw)
        sc = float(akw["scaling"]) if akw.get("scaling") is not None else (q.shape[-1] ** -0.5)
        if eager:
            full, full_w = kvl._eager_attention_fallback(mod, q, k, v, mask, **akw)
        else:
            full_m = mask
            if isinstance(full_m, torch.Tensor):
                full_m = full_m.to(q.device)
                if full_m.is_floating_point() and full_m.dtype != v.dtype:
                    full_m = full_m.to(v.dtype)
            full = sdpa_bhsd(q.to(v.dtype), k.to(v.dtype), v, sc, full_m)
            full_w = None
        g = getattr(mod, "_actuator_duo_gate", None)
        if g is None:
            return full, full_w
        ql = q.shape[2]
        kl = k.shape[2]
        qp = torch.arange(ql, device=q.device)[:, None] + max(0, kl - ql)
        kp = torch.arange(kl, device=q.device)[None, :]
        sm = ((kp <= qp) & ((kp < sink) | ((qp - kp) < win)))[None, None]
        sm = _combine_mask(sm, mask)
        if eager:
            stream, stream_w = kvl._eager_attention_fallback(mod, q, k, v, sm, **akw)
        else:
            sm_sdpa = sm.to(v.dtype) if sm.is_floating_point() and sm.dtype != v.dtype else sm
            stream = sdpa_bhsd(q.to(v.dtype), k.to(v.dtype), v, sc, sm_sdpa)
            stream_w = None
        w = g.clamp(0, 1).to(full.dtype).repeat_interleave(q.shape[1] // k.shape[1])
        w = w.view(1, 1, -1, 1)
        out = w * full + (1.0 - w) * stream
        if full_w is not None and stream_w is not None:
            wh = w.view(1, -1, 1, 1).to(full_w.dtype)
            return out, wh * full_w + (1.0 - wh) * stream_w
        return out, None

    try:
        with torch.no_grad():
            tgts = [dec(input_ids=x, use_cache=False)[0] for x in enc]
        AttentionInterface.register("actuator_duo_calibrate", calib_attn)
        AttentionMaskInterface.register("actuator_duo_calibrate", sdpa_mask)
        for i, (_, attn) in enumerate(layers):
            patches.set(attn, "_actuator_duo_gate", gates[i])
        opt = torch.optim.Adam([gates], lr=float(o.get("lr", 0.05)))
        kvl._use_attention(base, "actuator_duo_calibrate")
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            i = step % len(enc)
            mse = F.mse_loss(dec(input_ids=enc[i], use_cache=False)[0].float(), tgts[i].float())
            (mse + float(o.get("reg_weight", 0.05)) * gates.clamp(0, 1).abs().mean()).backward()
            opt.step()
            gates.data.clamp_(0.0, 1.0)
            mses.append(float(mse.detach().item()))
    finally:
        patches.undo()
        if prev_impl is not None:
            with contextlib.suppress(Exception):
                kvl._use_attention(base, prev_impl)
        for p in had_grad:
            p.requires_grad_(True)
        base.train(was_train)
    flat = gates.detach().float().flatten()
    n_s = min(flat.numel() - 1, max(0, round(sparsity * flat.numel())))
    sids = set(flat.argsort().tolist()[:n_s])
    heads = {}
    for i, (li, _) in enumerate(layers):
        heads[str(li)] = [int((i * h_kv + h) not in sids) for h in range(h_kv)]
    ms = (round(mses[0], 6), round(mses[-1], 6)) if mses else (0.0, 0.0)
    prof = {
        "schema": "actuator.sparse_head_profile.v1",
        "method": "duo_heads",
        "weights_digest": model_weights_digest(base),
        "sink_tokens": sink,
        "window_size": win,
        "sparsity": sparsity,
        "actual_sparsity": round(n_s / max(1, flat.numel()), 4),
        "heads": heads,
        "metrics": {"initial_mse": ms[0], "final_mse": ms[1], "steps": steps},
    }
    atomic_write_json(Path(out), prof, sort_keys=True)
    return prof


class DuoStreamingLayer(DynamicLayer):
    is_croppable = False

    def __init__(self, retrieval_kv: list[int], sink: int, window: int, text_cfg: Any) -> None:
        super().__init__()
        self.ret = [i for i, f in enumerate(retrieval_kv) if f]
        self.strm = [i for i, f in enumerate(retrieval_kv) if not f]
        self.lim = (sink, window)
        self.text = text_cfg
        self._s = DynamicLayer()
        self._seen = 0
        self._step_seen = 0
        self._step_strm: tuple[torch.Tensor, torch.Tensor] | None = None
        self.evicted = False

    def update(self, k: Any, v: Any, *args: Any, **kwargs: Any) -> tuple[Any, Any]:
        self._step_strm = None
        prev_seen = self._seen
        ql = k.shape[2]
        self._step_seen = prev_seen
        self._seen += ql
        super().update(k[:, self.ret], v[:, self.ret])
        if self.strm:
            sk, sv = self._s.update(k[:, self.strm], v[:, self.strm])
            s = self.lim[0]
            w = self.lim[1]
            if sk.shape[2] > s + w:
                tail_k = sk[:, :, -w:] if w > 0 else sk[:, :, :0]
                tail_v = sv[:, :, -w:] if w > 0 else sv[:, :, :0]
                self._s.keys = torch.cat((sk[:, :, :s], tail_k), 2).contiguous()
                self._s.values = torch.cat((sv[:, :, :s], tail_v), 2).contiguous()
                self.evicted = True
                if prev_seen > 0 and ql > 1:
                    self._step_strm = (sk, sv)
        if prev_seen == 0:
            return k, v
        impl = getattr(self.text, "_attn_implementation", "")
        if impl == ATTN_IMPL_NAME:
            return self, None
        self._step_strm = None
        if self.evicted:
            raise ActuatorRefusal(
                "DuoStreamingCache cannot serve evicted KV heads outside actuator_sparse_attn.",
                code="duo_cache_requires_sparse_attn",
            )
        full_k = k.new_empty((k.shape[0], k.shape[1], self._seen, k.shape[3]))
        full_v = v.new_empty((v.shape[0], v.shape[1], self._seen, v.shape[3]))
        if self.ret:
            full_k[:, self.ret] = self.keys
            full_v[:, self.ret] = self.values
        if self.strm:
            full_k[:, self.strm] = self._s.keys
            full_v[:, self.strm] = self._s.values
        return full_k, full_v

    def _group_kv_and_mask(
        self, is_strm: bool, ql: int, qp: torch.Tensor, ext_mask: Any, dev: Any, need_pos: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, Any]:
        if not is_strm:
            gk = self.keys
            gv = self.values
            if ql == 1:
                return gk, gv, None, ext_mask
            base_m = (torch.arange(self._seen, device=dev)[None, :] <= qp)[None, None]
            return gk, gv, None, _combine_mask(base_m, ext_mask)
        if self._step_strm is not None:
            gk = self._step_strm[0]
            gv = self._step_strm[1]
        else:
            gk = self._s.keys
            gv = self._s.values
        if ql == 1 and ext_mask is None and not need_pos:
            return gk, gv, None, None
        s = self.lim[0]
        w = self.lim[1]
        sk_len = gk.shape[2]
        s_cnt = min(s, sk_len)
        tail = sk_len - s_cnt
        k_pos = torch.cat(
            (
                torch.arange(s_cnt, device=dev),
                torch.arange(self._seen - tail, self._seen, device=dev),
            )
        )
        ext_s = ext_mask.index_select(-1, k_pos) if ext_mask is not None else None
        if ql == 1:
            return gk, gv, k_pos, ext_s
        kp = k_pos[None, :]
        base_m = ((kp <= qp) & ((kp < s) | ((qp - kp) < w)))[None, None]
        return gk, gv, k_pos, _combine_mask(base_m, ext_s)

    def attend_decode(
        self,
        q: torch.Tensor,
        scale: float,
        mask: Any = None,
        mod: Any = None,
        kw: Mapping[str, Any] | None = None,
        eager: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz = q.shape[0]
        h_q = q.shape[1]
        ql = q.shape[2]
        dim = q.shape[3]
        dev = q.device
        rep = h_q // (len(self.ret) + len(self.strm))
        prev_seen = (
            self._step_seen if (self._seen - self._step_seen == ql) else max(0, self._seen - ql)
        )
        qp = torch.arange(prev_seen, self._seen, device=dev)[:, None]
        ext_mask = _normalize_ext_mask(mask, qp, self._seen, dev)
        drop = (
            float((kw or {}).get("dropout") or 0.0) if (mod is not None and mod.training) else 0.0
        )
        out: torch.Tensor | None = None
        weights: torch.Tensor | None = None
        try:
            for is_strm, heads in ((False, self.ret), (True, self.strm)):
                if not heads:
                    continue
                ids = [h * rep + r for h in heads for r in range(rep)]
                gk, gv, k_pos, gmask = self._group_kv_and_mask(
                    is_strm, ql, qp, ext_mask, dev, eager
                )
                if eager:
                    gkw = _slice_eager_kw(kw, scale, ids, h_q, k_pos, self._seen)
                    g_out, g_w = kvl._eager_attention_fallback(mod, q[:, ids], gk, gv, gmask, **gkw)
                else:
                    gm = gmask
                    if gm is not None and gm.is_floating_point() and gm.dtype != gv.dtype:
                        gm = gm.to(gv.dtype)
                    g_out = sdpa_bhsd(q[:, ids].to(gv.dtype), gk.to(gv.dtype), gv, scale, gm, drop)
                    g_w = None
                if out is None:
                    out = g_out.new_empty((bsz, ql, h_q, dim))
                out[:, :, ids] = g_out
                if g_w is not None:
                    if weights is None:
                        weights = g_w.new_zeros((bsz, h_q, ql, self._seen))
                    if k_pos is None:
                        weights[:, ids] = g_w
                    else:
                        w_full = g_w.new_zeros((bsz, len(ids), ql, self._seen))
                        w_full.scatter_(-1, k_pos.view(1, 1, 1, -1).expand_as(g_w), g_w)
                        weights[:, ids] = w_full
        finally:
            self._step_strm = None
        return (q.new_empty((bsz, ql, h_q, dim)) if out is None else out), weights

    def get_seq_length(self) -> int:
        return self._seen

    def reset(self) -> None:
        super().reset()
        self._s.reset()
        self._seen = 0
        self._step_seen = 0
        self._step_strm = None
        self.evicted = False

    def crop(self, max_length: int) -> None:
        if self.strm and self._s.get_seq_length() < self._seen:
            raise ValueError("Cannot crop DuoStreamingLayer after eviction.")
        self._step_strm = None
        super().crop(max_length)
        self._s.crop(max_length)
        self._seen = super().get_seq_length()
        self._step_seen = self._seen

    def batch_repeat_interleave(self, repeats: int) -> None:
        super().batch_repeat_interleave(repeats)
        self._s.batch_repeat_interleave(repeats)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        super().batch_select_indices(indices)
        self._s.batch_select_indices(indices)

    def reorder_cache(self, beam_idx: torch.Tensor) -> None:
        super().reorder_cache(beam_idx)
        self._s.reorder_cache(beam_idx)


class DuoStreamingCache(Cache):
    is_croppable = False

    def __init__(
        self, model: Any, profile_path: str | Path, sink_tokens: Any = None, window_size: Any = None
    ) -> None:
        base = base_of(model)
        p = load_head_profile(profile_path, model=base)
        s = int(p["sink_tokens"] if sink_tokens is None else sink_tokens)
        w = int(p["window_size"] if window_size is None else window_size)
        layers = DynamicCache(config=base.config).layers
        for i, ly in enumerate(layers):
            if type(ly) is DynamicLayer and str(i) in p["heads"]:
                layers[i] = DuoStreamingLayer(p["heads"][str(i)], s, w, kvl._text_config(base))
        super().__init__(layers=layers)

    def _bytes(self) -> tuple[int, int]:
        held = 0
        logical = 0
        for ly in self.layers:
            ex = sum(x.nbytes for x in vars(ly).values() if isinstance(x, torch.Tensor))
            sub = getattr(ly, "_s", None)
            sb = (sub.keys.nbytes + sub.values.nbytes) if sub and sub.keys is not None else 0
            held += ex + sb
            logical += ex + (sb * ly._seen // sub.get_seq_length() if sb else 0)
        return held, logical

    def resident_kv_mib(self) -> float:
        return self._bytes()[0] / 2**20

    def logical_kv_mib(self) -> float:
        return self._bytes()[1] / 2**20

    def compression_ratio(self) -> float:
        held, logical = self._bytes()
        return logical / held if held else 1.0


def maybe_duo_cache(model: Any, cfg: Any = None) -> DuoStreamingCache | None:
    if cfg is None or cfg.method != "duo_heads" or not cfg.profile_path:
        return None
    return DuoStreamingCache(model, cfg.profile_path)
