"""Unified transformers AttentionInterface + FlexAttention backend for sparse attention."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import logging
import warnings
from collections.abc import Callable, Mapping
from typing import Any

import torch
from torch.nn.attention.flex_attention import flex_attention
from transformers import masking_utils as _mu
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
from transformers.modeling_utils import AttentionInterface

from actuator.adapters import sparse_attn as sa
from actuator.adapters.inference import _kv_layers as kvl
from actuator.adapters.sparse_attn import _duo as duo, _pickers as pk
from actuator.adapters.trl.fastpath import attention as fpa, compile_cache, qwen4_qsa as qsa_mod
from actuator.adapters.trl.fastpath._patch import Patches, base_of
from actuator.errors import ActuatorRefusal

logger = logging.getLogger(__name__)
_STATE = "_actuator_sparse_state"
_HANDLE = "_actuator_sparse_handle"
_FALLBACK_REASON = "_actuator_sparse_fallback_reason"
_STAT_A = ("flex_calls", "decode_gather_calls", "dense_bypass_calls")
_STAT_B = ("eager_fallback_calls", "duo_cache_decode_calls")
_LIMS = {"recompile_limit": 64, "cache_size_limit": 64, "accumulated_cache_size_limit": 256}
_CAUSAL_MASK_FN = getattr(_mu, "causal_mask_function", None)
_FALLBACK_DESCRIPTIONS = {
    "sliding_window": "sliding window attention (sliding_window/local_size)",
    "logit_softcapping": "logit soft-capping (attn_logit_softcapping/softcap)",
    "learned_attention_sinks": "learned attention sinks (s_aux)",
    "padded_batch": "a padded batch requiring a 4D attention mask",
    "output_attentions": "output_attentions capture",
    "head_mask": "a per-head mask (head_mask)",
    "position_bias": "relative position bias (position_bias)",
    "custom_attention_mask": "a non-causal or custom attention mask",
    "kv_cache_mask": "KV-cache or offset prefill requiring a 4D mask",
    "attention_dropout": "non-zero attention dropout",
    "unsupported_device_or_arch": "a device without CUDA SM80+ FlexAttention support",
    "unsupported_dtype": "an attention dtype outside fp16/bf16",
    "eager_attention": "eager attention fallback requirements",
}


@functools.cache
def _sparse_flex_options(device: Any, block_size: int) -> dict[str, Any]:
    opts = dict(fpa._flex_options(device))
    if block_size < 128:
        caps = (("", block_size, block_size), ("1", 32, block_size), ("2", block_size, 32))
        for part, m, n in caps:
            opts[f"BLOCK_M{part}"] = min(opts.get(f"BLOCK_M{part}", m), m)
            opts[f"BLOCK_N{part}"] = min(opts.get(f"BLOCK_N{part}", n), n)
    return opts


@functools.cache
def _compiled_flex() -> Any:
    hop = getattr(getattr(torch, "_higher_order_ops", None), "flex_attention", None)
    orig = getattr(hop, "create_fw_bw_graph", None)
    if callable(orig):

        @functools.wraps(orig)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            with torch.autograd.graph.saved_tensors_hooks(lambda x: x, lambda x: x):
                return orig(*args, **kwargs)

        hop.create_fw_bw_graph = wrapped
    compile_cache.load("sparse_flex_attention", {"region": "sparse_flex", "dynamic": True})
    return torch.compile(flex_attention, dynamic=True)


def _is_zero_offset(val: Any) -> bool:
    return val is None or (isinstance(val, int) and not isinstance(val, bool) and val == 0)


def _mask_fallback_reason(
    cfg: Any,
    kw: Mapping[str, Any],
    mask: Any,
    past: Any,
    *,
    is_right_padded: Callable[[Any], bool] | None = None,
) -> str | None:
    tcfg = (
        cfg.get_text_config(decoder=True)
        if callable(getattr(cfg, "get_text_config", None))
        else cfg
    )
    if (
        getattr(cfg, "sliding_window", None) is not None
        or getattr(tcfg, "sliding_window", None) is not None
        or kw.get("sliding_window") is not None
        or kw.get("local_size") is not None
    ):
        return "sliding_window"
    if (
        getattr(cfg, "is_causal", True) is False
        or kw.get("or_mask_function") is not None
        or kw.get("and_mask_function") is not None
        or not kw.get("allow_is_causal_skip", True)
    ):
        return "custom_attention_mask"
    mask_fn = kw.get("mask_function")
    if mask_fn is not None and mask_fn is not _CAUSAL_MASK_FN:
        return "custom_attention_mask"
    if not (_is_zero_offset(kw.get("q_offset")) and _is_zero_offset(kw.get("kv_offset"))):
        return "kv_cache_mask"
    q_len = kw.get("q_length")
    kv_len = kw.get("kv_length")
    if q_len is not None and kv_len is not None and q_len != kv_len:
        return "kv_cache_mask"
    if past and past.get_seq_length():
        return "kv_cache_mask"
    if mask is None:
        return None
    if getattr(mask, "ndim", None) == 2:
        if is_right_padded is None or is_right_padded(mask):
            return None
        return "padded_batch"
    return "padded_batch"


def _eager_fallback_reason(mod: Any, kw: Mapping[str, Any]) -> str | None:
    if kvl._softcap_value(mod, kw) is not None:
        return "logit_softcapping"
    if kw.get("s_aux") is not None:
        return "learned_attention_sinks"
    if kvl._wants_output_attentions(mod, kw):
        return "output_attentions"
    if kw.get("head_mask") is not None:
        return "head_mask"
    if kw.get("position_bias") is not None:
        return "position_bias"
    return None


def _forward_fallback_reason(
    mod: Any,
    kw: Mapping[str, Any],
    mask: Any,
    *,
    eager: bool,
    is_2d: bool,
    sm80: bool,
    dtype_ok: bool,
) -> str:
    if eager:
        return _eager_fallback_reason(mod, kw) or "eager_attention"
    if mask is not None and not is_2d:
        tagged = getattr(mask, _FALLBACK_REASON, None)
        if isinstance(tagged, str) and tagged:
            return tagged
        cfg = getattr(mod, "config", None)
        if (
            kw.get("sliding_window") is not None
            or getattr(mod, "sliding_window", None) is not None
            or getattr(cfg, "sliding_window", None) is not None
        ):
            return "sliding_window"
        if getattr(mod, "is_causal", True) is False or getattr(cfg, "is_causal", True) is False:
            return "custom_attention_mask"
        return "padded_batch"
    if not sm80:
        return "unsupported_device_or_arch"
    if not dtype_ok:
        return "unsupported_dtype"
    if kw.get("dropout"):
        return "attention_dropout"
    return "eager_attention"


def _refresh_status(rep: dict[str, Any]) -> None:
    if not rep.get("fallback_active"):
        rep["status"] = "sparse_active"
        return
    stats = rep["stats"]
    fast = stats["flex_calls"] + stats["decode_gather_calls"] + stats["duo_cache_decode_calls"]
    rep["status"] = "partial_fallback" if fast > 0 else "full_attention_fallback"


def _record_fallback(rep: dict[str, Any], reason: str, method: str) -> None:
    reasons: list[str] = rep["fallback_reasons"]
    first = reason not in reasons
    if first:
        reasons.append(reason)
    if rep["fallback_reason"] is None:
        rep["fallback_reason"] = reason
    rep["fallback_active"] = True
    _refresh_status(rep)
    if first:
        detail = _FALLBACK_DESCRIPTIONS.get(reason, reason)
        msg = (
            f"Sparse attention ({method}) is falling back to full attention because of "
            f"{detail}; no sparse speed or memory reduction will occur on affected layers."
        )
        logger.warning(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=3)


def _tag_mask_reason(out: Any, reason: str) -> Any:
    if out is not None:
        with contextlib.suppress(AttributeError, TypeError):
            setattr(out, _FALLBACK_REASON, reason)
    return out


def _sparse_mask_interface(*args: Any, **kw: Any) -> Any:
    cfg = kw.get("config", args[0] if args else None)
    mask = kw.get("attention_mask", args[2] if len(args) > 2 else None)
    past = kw.get("past_key_values", args[4] if len(args) > 4 else None)

    def check_2d(m: Any) -> bool:
        if not isinstance(m, torch.Tensor):
            return False
        if bool(m.bool().all()):
            return True
        known, ver = getattr(m, fpa._HOST_RIGHT_PADDED, (None, None))
        return known if (known is not None and ver == m._version) else fpa._right_padded(m)

    reason = _mask_fallback_reason(cfg, kw, mask, past, is_right_padded=check_2d)
    if reason is not None:
        return _tag_mask_reason(sdpa_mask(*args, **kw), reason)
    if mask is None:
        return None
    if isinstance(mask, torch.Tensor) and mask.ndim == 2:
        return None if bool(mask.bool().all()) else mask
    return _tag_mask_reason(sdpa_mask(*args, **kw), "padded_batch")


def _expand_2d_mask(mask: Any, q: Any, k: Any) -> Any:
    ql = q.shape[2]
    kl = k.shape[2]
    if (isinstance(mask, torch.Tensor) and mask.ndim == 2) or (mask is None and ql > 1 and kl > ql):
        qp = (torch.arange(ql, device=q.device)[:, None] + max(0, kl - ql))[None, None]
        kp = torch.arange(kl, device=q.device)[None, :][None, None]
        lim = None if mask is None else mask.bool().sum(-1)[:, None, None, None].to(q.device)
        return pk.apply_pad_mask(qp, kp, kp <= qp, lim)
    return mask


def _dense(mod: Any, q: Any, k: Any, v: Any, mask: Any, scale: float, kw: dict[str, Any]) -> Any:
    mask = _expand_2d_mask(mask, q, k)
    if isinstance(mask, torch.Tensor):
        mask = mask.to(q.device)
        if mask.is_floating_point() and mask.dtype != v.dtype:
            mask = mask.to(v.dtype)
    drop = float(kw.get("dropout") or 0.0) if mod.training else 0.0
    return pk.sdpa_bhsd(q.to(v.dtype), k.to(v.dtype), v, scale, mask, drop)


def _sparse_attention_forward(mod: Any, q: Any, k: Any, v: Any, mask: Any, **kw: Any) -> Any:
    st = getattr(mod, _STATE, None)
    scale = float(kw["scaling"]) if kw.get("scaling") is not None else (q.shape[-1] ** -0.5)
    eager = kvl._needs_eager_fallback(mod, kw)
    if hasattr(k, "attend_decode"):
        if st is not None:
            if eager:
                key = "eager_fallback_calls"
            elif getattr(k, "evicted", True):
                key = "duo_cache_decode_calls"
            else:
                key = "dense_bypass_calls"
            st[4][key] += 1
            if eager:
                _record_fallback(st[6], _eager_fallback_reason(mod, kw) or "eager_attention", st[1])
            elif st[6].get("fallback_active"):
                _refresh_status(st[6])
        return k.attend_decode(q, scale, mask=mask, mod=mod, kw=kw, eager=eager)
    if st is None or not st[0]:
        if eager:
            return kvl._eager_attention_fallback(mod, q, k, v, _expand_2d_mask(mask, q, k), **kw)
        return _dense(mod, q, k, v, mask, scale, kw), None
    _, method, cfg, mode, stats, ret_q, rep = st
    ql = q.shape[2]
    kl = k.shape[2]
    if cfg.min_sparse_len is not None:
        cut = cfg.min_sparse_len
    elif mode == "train":
        cut = 0
    elif method in ("duo_heads", "sliding_sink"):
        cut = cfg.sink_tokens + cfg.window_size
    else:
        cut = cfg.block_size * (cfg.sink_blocks + cfg.local_blocks + cfg.top_k_blocks)
    if kl <= cut:
        stats["dense_bypass_calls"] += 1
        if eager:
            return kvl._eager_attention_fallback(mod, q, k, v, _expand_2d_mask(mask, q, k), **kw)
        return _dense(mod, q, k, v, mask, scale, kw), None
    is_2d = isinstance(mask, torch.Tensor) and mask.ndim == 2
    vlen = mask.bool().sum(-1).to(q.device) if is_2d else None
    ok_m = not eager and (mask is None or is_2d)
    qc = q.to(v.dtype)
    kc = k.to(v.dtype)
    if ql == 1 and ok_m:
        stats["decode_gather_calls"] += 1
        if rep.get("fallback_active"):
            _refresh_status(rep)
        return pk.decode_one_token_sparse(qc, kc, v, method, cfg, scale, ret_q, vlen), None
    sm80 = q.is_cuda and torch.cuda.get_device_capability(q.device) >= (8, 0)
    dtype_ok = q.dtype in (torch.bfloat16, torch.float16)
    if ok_m and sm80 and dtype_ok and not kw.get("dropout"):
        q_off = max(0, kl - ql)
        if method in ("sliding_sink", "duo_heads"):
            bm = pk.window_block_mask(ql, kl, cfg, q.device, q_off, ret_q, vlen)
        else:
            cnt, idx = pk.route_block_topk(qc, kc, cfg, method, q_off, vlen)
            bm = pk.blocks_to_flex_mask(cnt, idx, (ql, kl), cfg.block_size, q_off, vlen)
        dc = getattr(getattr(torch, "_dynamo", None), "config", None)
        can = callable(getattr(dc, "patch", None))
        upd = {n: max(getattr(dc, n), lo) for n, lo in _LIMS.items() if can and hasattr(dc, n)}
        opts = {"block_mask": bm, "enable_gqa": q.shape[1] != k.shape[1], "scale": scale}
        with dc.patch(upd) if upd else contextlib.nullcontext():
            kopts = _sparse_flex_options(q.device, cfg.block_size)
            out = _compiled_flex()(qc, kc, v, kernel_options=kopts, **opts)
        stats["flex_calls"] += 1
        if rep.get("fallback_active"):
            _refresh_status(rep)
        return out.transpose(1, 2).contiguous(), None
    stats["eager_fallback_calls"] += 1
    reason = _forward_fallback_reason(
        mod, kw, mask, eager=eager, is_2d=is_2d, sm80=sm80, dtype_ok=dtype_ok
    )
    _record_fallback(rep, reason, method)
    m4_bool = None
    k_off = None
    if isinstance(mask, torch.Tensor) and mask.ndim == 4:
        m4 = mask.to(q.device)
        if m4.shape[-1] > kl:
            m4 = m4[..., :kl]
        m4_bool = m4.bool() if m4.dtype == torch.bool else (m4 > -1e4)
        any_k = m4_bool.any(1).any(1)
        k_off = torch.where(any_k.any(dim=-1), any_k.int().argmax(dim=-1), 0)
    sm = pk.dense_sparse_mask(method, q, k, cfg, max(0, kl - ql), ret_q, vlen, k_off=k_off)
    if m4_bool is not None:
        sm = sm & m4_bool
    if eager:
        return kvl._eager_attention_fallback(mod, q, k, v, sm, **kw)
    return _dense(mod, q, k, v, sm, scale, kw), None


def enable_sparse_attention(model: Any, raw_cfg: Any, *, mode: str = "train") -> dict[str, Any]:
    req_cfg = sa.normalize_sparse_attention(raw_cfg, mode=mode)
    if req_cfg is None:
        return {"active": False, "resolved_method": None, "modules": 0}
    cfg = req_cfg
    disable_sparse_attention(model)
    base = base_of(model)
    qsa_mods = qsa_mod.discover_qsa_attention_modules(base)
    resolved = sa.resolve_sparse_method(cfg, has_qsa=bool(qsa_mods), mode=mode)
    stats = dict.fromkeys((*_STAT_A, *_STAT_B), 0)
    rep: dict[str, Any] = {
        "active": True,
        "status": "sparse_active",
        "requested_method": cfg.method,
        "resolved_method": resolved,
        "fallback_active": False,
        "fallback_reason": None,
        "fallback_reasons": [],
        "stats": stats,
    }
    if resolved == "qsa":
        if not qsa_mods:
            raise ActuatorRefusal("`qsa` requires QSAIndexer layers.")
        rep.update(modules=qsa_mod.patch_qwen4_qsa_fastpath(base)["modules"], config=cfg.as_dict())
        h_qsa = {"kind": "qsa", "report": rep, "cfg": cfg, "req_cfg": req_cfg, "mode": mode}
        setattr(base, _HANDLE, h_qsa)
        return rep
    kvl._refuse_unsupported(model, getattr(base, "config", None))
    text = kvl._text_config(base)
    if any(getattr(text, k, None) is not None for k in ("kv_lora_rank", "qk_nope_head_dim")):
        raise ActuatorRefusal("MLA needs native MLA-DSA.", code="sparse_attention_with_one_kv")
    dec = base.get_decoder() if callable(getattr(base, "get_decoder", None)) else base
    can = bool(
        getattr(dec, "_supports_attention_backend", False) or getattr(dec, "_supports_sdpa", False)
    )
    if not (can and callable(getattr(base, "set_attn_implementation", None))):
        raise ActuatorRefusal(f"{type(base).__name__} cannot swap AttentionInterface.")
    layers = pk.discover_full_attention_layers(base)
    if not layers:
        raise ActuatorRefusal("No full-attention layers.")
    profile = None
    if resolved == "duo_heads":
        profile = duo.load_head_profile(cfg.profile_path, model=base)
        sk = int(profile.get("sink_tokens", cfg.sink_tokens))
        wn = int(profile.get("window_size", cfg.window_size))
        cfg = dataclasses.replace(cfg, sink_tokens=sk, window_size=wn)
    h_q = int(text.num_attention_heads)
    gqa = h_q // int(getattr(text, "num_key_value_heads", h_q))
    dskip = 0 if resolved in ("sliding_sink", "duo_heads") else 2
    skip_n = dskip if cfg.skip_first_n_layers is None else cfg.skip_first_n_layers
    AttentionInterface.register(sa.ATTN_IMPL_NAME, _sparse_attention_forward)
    AttentionMaskInterface.register(sa.ATTN_IMPL_NAME, _sparse_mask_interface)
    if mode == "train":
        fpa._carry_host_facts()
    prev_impl = getattr(text, "_attn_implementation", None)
    patches = Patches()
    active_n = 0
    for pos, (li, attn) in enumerate(layers):
        b = None if profile is None else profile["heads"].get(str(li))
        on = (b is not None) if profile is not None else (pos >= skip_n)
        ret = torch.tensor(b, dtype=torch.bool).repeat_interleave(gqa) if b is not None else None
        active_n += int(on)
        patches.set(attn, _STATE, (on, resolved, cfg, mode, stats, ret, rep))
    kvl._use_attention(base, sa.ATTN_IMPL_NAME)
    rep.update(modules=active_n, skipped_layers=len(layers) - active_n, config=cfg.as_dict())
    h = {
        "kind": "flex",
        "patches": patches,
        "prev_impl": prev_impl,
        "report": rep,
        "cfg": cfg,
        "req_cfg": req_cfg,
        "mode": mode,
    }
    setattr(base, _HANDLE, h)
    return rep


def disable_sparse_attention(model: Any) -> dict[str, Any]:
    handle = None if model is None else vars(base_of(model)).pop(_HANDLE, None)
    if handle is None:
        return {}
    base = base_of(model)
    if handle["kind"] == "qsa":
        qsa_mod.unpatch_qwen4_qsa_fastpath(base)
    else:
        handle["patches"].undo()
        prev = handle.get("prev_impl")
        if prev and prev != sa.ATTN_IMPL_NAME:
            with contextlib.suppress(Exception):
                kvl._use_attention(base, prev)
    return dict(handle["report"]["stats"])


def active_sparse_config(model: Any) -> sa.SparseAttentionConfig | None:
    handle = None if model is None else getattr(base_of(model), _HANDLE, None)
    return None if handle is None else handle.get("cfg")


def sparse_attention_stats(model: Any) -> dict[str, Any]:
    handle = getattr(base_of(model), _HANDLE, None)
    if handle is None:
        return {}
    rep = handle["report"]
    _refresh_status(rep)
    return {**rep, **rep["stats"]}


@contextlib.contextmanager
def scoped_sparse_attention(model: Any, raw_cfg: Any, *, mode: str = "eval") -> Any:
    cfg = sa.normalize_sparse_attention(raw_cfg, mode=mode)
    existing = None if cfg is None else getattr(base_of(model), _HANDLE, None)
    same = bool(
        existing
        and existing.get("mode") == mode
        and cfg in (existing.get("cfg"), existing.get("req_cfg"))
    )
    if cfg is None or same:
        yield existing["report"] if existing else {}
        return
    prev = None if existing is None else (existing["req_cfg"], existing["mode"], existing["report"])
    try:
        yield enable_sparse_attention(model, cfg, mode=mode)
    finally:
        disable_sparse_attention(model)
        if prev is not None:
            restored = enable_sparse_attention(model, prev[0], mode=prev[1])
            restored["stats"].update(prev[2]["stats"])
            restored["fallback_active"] = bool(prev[2].get("fallback_active"))
            restored["fallback_reason"] = prev[2].get("fallback_reason")
            restored["fallback_reasons"] = list(prev[2].get("fallback_reasons") or ())
            _refresh_status(restored)
