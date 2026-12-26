"""Where a model's GPU time goes, by operator and input shape, and what traffic it serves."""

from __future__ import annotations

import json
import logging
import math
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.kernels.roofline import compute_bytes_touched

_LOG = logging.getLogger(__name__)
# (longest length, bucket label, representative length)
_BUCKETS = (
    (128, "0-128", 128),
    (512, "129-512", 512),
    (2048, "513-2048", 1024),
    (8192, "2049-8192", 4096),
    (math.inf, "8193+", 8192),
)
_MATMUL_NAMES = ("mm", "matmul", "linear")
_OP_FAMILIES = {
    "dequantize_g64": ("dequant", "unpack_int4", "int4_unpack"),
    "quantize_g64": ("quantize", "pack_int4", "g64_quant"),
    "topk8": ("topk", "moe_route"),
    "kv_append": ("kv_append", "reshape_and_cache", "paged_kv", "cache_append"),
    "causal_attn": ("scaled_dot_product_attention", "flash_attn", "sdpa", "causal_attn"),
    "rmsnorm": ("rms_norm", "rmsnorm"),
    "layernorm": ("layer_norm", "layernorm"),
    "rope": ("rotary", "rope"),
    "softmax": ("softmax",),
    "gelu_tanh": ("gelu",),
    "silu_mul": ("swiglu", "silu"),
    "scale_add": ("axpby", "scale_add", "add_", "lerp"),
    "vec_dot": ("dot",),
    "gemv": ("mv",),
}


def infer_op_family(op_name: str, shapes: Sequence[Sequence[int]] = ()) -> str:
    low = op_name.lower()
    if any(n in low for n in _MATMUL_NAMES):
        vector = bool(shapes) and len(shapes[0]) >= 2 and 1 <= shapes[0][0] <= 8
        return "gemv" if vector else "gemm"
    return next((f for f, names in _OP_FAMILIES.items() if any(n in low for n in names)), "other")


def _bytes_touched(shapes: Sequence[Sequence[int]], dtype: str) -> int | None:
    """At least these bytes: every input, and an output the size of the first."""
    try:
        return compute_bytes_touched([(s, dtype) for s in (*shapes, shapes[0])], [])
    except (IndexError, ValueError):
        return None


def aggregate_profile_events(
    events: Sequence[Mapping[str, Any]],
    *,
    model_id: str = "",
    traffic_shapes: Mapping[str, Any] | None = None,
    profile_mode: str = "events",
) -> dict[str, Any]:
    """Group raw profiler events by ``(op_name, shapes, dtype)`` and rank by Amdahl share."""
    grouped: dict[tuple[Any, ...], dict[str, Any]] = {}
    for ev in events:
        name = str(ev.get("op_name") or ev.get("name") or "unknown").strip()
        shapes = tuple(
            tuple(shape)
            for shape in ev.get("shapes") or ev.get("input_shapes") or ()
            if isinstance(shape, (list, tuple)) and shape and all(type(d) is int for d in shape)
        )
        key = (name, shapes, str(ev.get("dtype") or "fp16").strip().lower())
        self_us = max(0.0, float(ev.get("self_cuda_time_us", ev.get("cuda_time_us", 0.0)) or 0.0))
        agg = grouped.setdefault(key, {"self": 0.0, "total": 0.0, "calls": 0})
        agg.setdefault("bytes", ev.get("bytes_touched"))
        agg["self"] += self_us
        agg["total"] += max(self_us, float(ev.get("total_cuda_time_us", self_us) or 0.0))
        agg["calls"] += int(ev.get("call_count", ev.get("count", 1)) or 1)
    all_us = math.fsum(agg["self"] for agg in grouped.values())
    ranked = sorted(grouped.items(), key=lambda item: (-item[1]["self"], item[0][0], item[0][1]))
    hotspots = []
    for (name, shapes, dtype), agg in ranked:
        share = agg["self"] / all_us if all_us > 0.0 else 0.0
        touched = _bytes_touched(shapes, dtype) if agg["bytes"] is None else int(agg["bytes"])
        tier = "HIGH" if share >= 0.10 else ("MEDIUM" if share >= 0.03 else "LOW")
        hotspots.append(
            {
                "op_name": name,
                "op_family": infer_op_family(name, shapes),
                "shapes": [list(s) for s in shapes],
                "dtype": dtype,
                "call_count": agg["calls"],
                "self_cuda_time_us": round(agg["self"], 3),
                "total_cuda_time_us": round(agg["total"], 3),
                "share_pct": round(share * 100.0, 3),
                "priority_tier": tier,
                "amdahl_max_e2e_speedup": round(1.0 / (1.0 - min(share, 0.999999)), 4),
                "bytes_touched": touched,
            }
        )
    tiers = Counter(h["priority_tier"] for h in hotspots)
    return {
        "model_id": model_id,
        "profile_mode": profile_mode,
        "total_cuda_time_us": round(all_us, 3),
        "high_priority_count": tiers["HIGH"],
        "medium_priority_count": tiers["MEDIUM"],
        "hotspots": hotspots,
        "traffic_shapes": traffic_shapes,
    }


def _profile_forward(fn: Callable[[], Any], dtype: str) -> list[dict[str, Any]]:
    """Device time per operator and input shape over three CUDA runs of ``fn``, after two warm-ups."""
    import torch
    from torch.profiler import ProfilerActivity

    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities, record_shapes=True) as prof:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
    return [
        {
            "op_name": item.key,
            "shapes": item.input_shapes,
            "dtype": dtype,
            "call_count": item.count,
            "self_cuda_time_us": item.self_device_time_total,
            "total_cuda_time_us": item.device_time_total,
        }
        for item in prof.key_averages(group_by_input_shape=True)
        if item.self_device_time_total > 0.0
    ]


def _estimated_events(dims: Mapping[str, Any], seq: int) -> list[dict[str, Any]]:
    """One event per operator of a decoder forward pass, timed at 1 TB/s of memory traffic."""
    h = dims["hidden_size"]
    inter = dims["intermediate_size"]
    layers = dims["num_layers"]
    nh = dims["num_heads"]
    nkv = dims["num_kv_heads"]
    hd = dims["head_dim"]
    vocab = [1, dims["vocab_size"]]
    qkv = (nh + 2 * nkv) * hd
    q_shape = [1, nh, seq, hd]
    kv_shape = [1, nkv, seq, hd]
    act = "gelu_tanh" if "gelu" in dims["hidden_act"] else "silu_mul"
    # (operator, input shapes, output shape, calls)
    ops: list[tuple[str, list[list[int]], list[int], int]] = [
        ("aten::mm", [[seq, h], [h, qkv]], [seq, qkv], layers),
        ("aten::mm", [[seq, nh * hd], [nh * hd, h]], [seq, h], layers),
        ("aten::mm", [[seq, h], [h, inter * 2]], [seq, inter * 2], layers),
        ("aten::mm", [[seq, inter], [inter, h]], [seq, h], layers),
        ("aten::scaled_dot_product_attention", [q_shape, kv_shape, kv_shape], q_shape, layers),
        (dims["norm_kind"], [[seq, h], [h]], [seq, h], layers * 2 + 1),
        ("rotary_embedding", [q_shape, [seq, hd // 2]], q_shape, layers),
        (act, [[seq, inter], [seq, inter]], [seq, inter], layers),
        ("aten::softmax", [vocab], vocab, 1),
    ]
    if dims["num_experts"] > 1:
        ops.append(("router_topk", [[seq, dims["num_experts"]]], [seq, 8], layers))
    events = []
    for name, inputs, output, calls in ops:
        touched = compute_bytes_touched([(s, "bf16") for s in inputs], [(output, "bf16")])
        event = {"op_name": name, "shapes": inputs, "dtype": "bf16", "call_count": calls}
        us = max(0.5, touched * calls / 1e6)
        events.append({**event, "self_cuda_time_us": us, "bytes_touched": touched})
    return events


def _live_events(
    model_id: str, raw: Mapping[str, Any], dims: Mapping[str, Any], device: int, seq_len: int
) -> tuple[list[dict[str, Any]], str]:
    """Profile a real forward pass: the whole model when it fits, else one layer of its config."""
    if sys.platform == "darwin" or not raw.get("model_type"):
        return [], ""
    try:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM
    except ImportError:
        return [], ""
    if not torch.cuda.is_available():
        return [], ""
    dev = torch.device(f"cuda:{int(device)}")
    torch.cuda.set_device(dev)
    dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    h = dims["hidden_size"]
    per_layer = 4 * h * h + 3 * h * dims["intermediate_size"]
    params = dims["num_layers"] * per_layer + 2 * dims["vocab_size"] * h
    try:
        if params * 2 < torch.cuda.mem_get_info(dev)[0] * 0.55:
            mode = "live_cuda_forward"
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dt, low_cpu_mem_usage=True)
        else:
            mode = "live_cuda_1layer_config"
            settings = {k: v for k, v in raw.items() if k != "model_type"}
            one_layer = AutoConfig.for_model(
                raw["model_type"], **{**settings, "num_hidden_layers": 1}
            )
            model = AutoModelForCausalLM.from_config(one_layer).to(dtype=dt)
        model = model.to(dev).eval()
        ids = torch.randint(0, max(16, dims["vocab_size"]), (1, max(1, int(seq_len))), device=dev)
        name = "bf16" if dt == torch.bfloat16 else "fp16"
        with torch.no_grad():
            return _profile_forward(lambda: model(input_ids=ids, use_cache=False), name), mode
    except Exception as exc:
        _LOG.warning("Live CUDA model profile fell back to roofline config estimate: %s", exc)
        return [], ""
    finally:
        model = None
        torch.cuda.empty_cache()


def _bucket(tokens: int) -> str:
    return next(label for limit, label, _ in _BUCKETS if tokens <= limit)


def _shape(regime: str, batch: int, seq: int, dims: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "regime": regime,
        "batch_size": batch,
        "seq_len": seq,
        "hidden_shape": [batch * seq, dims["hidden_size"]],
        "attn_qkv_shape": [batch, dims["num_heads"], seq, dims["head_dim"]],
    }


def profile_model(
    model_id: str,
    *,
    device: int = 0,
    seq_len: int = 128,
    traffic_shapes: Mapping[str, Any] | None = None,
    hidden_size: int = 4096,
    num_heads: int = 32,
    head_dim: int = 128,
) -> dict[str, Any]:
    """Profile a model via live CUDA forward pass or real HF-config roofline analysis."""
    from actuator.recipes.traits import Unavailable, read_model_config, text_config

    try:
        raw = read_model_config(model_id)
    except Unavailable as exc:
        _LOG.debug("No config.json for %s: %s", model_id, exc)
        raw = {}
    sub = text_config(raw)

    def first(*keys: str, default: int) -> int:
        return int(next((sub[k] for k in keys if sub.get(k)), default))

    h = first("hidden_size", "d_model", default=hidden_size)
    nh = first("num_attention_heads", "n_head", default=num_heads)
    layer_norm = "layer_norm_eps" in sub and "rms_norm_eps" not in sub
    dims = {
        "hidden_size": h,
        "num_heads": nh,
        "num_kv_heads": first("num_key_value_heads", default=nh),
        "head_dim": first("head_dim", default=max(1, h // nh) if sub else head_dim),
        "intermediate_size": first("intermediate_size", "ffn_dim", default=h * 4),
        "num_layers": first("num_hidden_layers", "n_layer", default=24),
        "vocab_size": first("vocab_size", default=32000),
        "hidden_act": str(sub.get("hidden_act") or "silu").lower(),
        "num_experts": first("num_local_experts", "num_experts", default=0),
        "norm_kind": "layernorm" if layer_norm else "rmsnorm",
    }
    events, mode = _live_events(model_id, raw, dims, device, seq_len)
    return aggregate_profile_events(
        events or _estimated_events(dims, seq_len),
        model_id=model_id,
        traffic_shapes=traffic_shapes
        or {
            "source": "model_config",
            "total_requests": 1,
            "prompt_len_buckets": {_bucket(seq_len): 1},
            "decode_len_buckets": {"0-128": 1},
            "batch_sizes": {"1": 1},
            "models": [model_id],
            "representative_shapes": [
                _shape("prefill", 1, seq_len, dims),
                _shape("decode", 1, 1, dims),
            ],
        },
        profile_mode=mode or "roofline_config_estimate",
    )


def _tokens(row: Mapping[str, Any], side: str, other_name: str, text: Any) -> int:
    """Tokens on one side of a turn: its usage, else its token ids, else about 4 bytes per token."""
    usage = row.get("usage") or row
    counted = usage.get(f"{side}_tokens") or usage.get(other_name)
    said = str(text or "") if not text or isinstance(text, str) else json.dumps(text)
    return int(counted or len(row.get(f"{side}_token_ids") or ()) or (len(said) + 3) // 4 or 1)


def capture_proxy_traffic_shapes(
    source: str | Path, *, hidden_size: int = 4096, num_heads: int = 32, head_dim: int = 128
) -> dict[str, Any]:
    """The traffic in an ``actuator proxy`` database, or in the JSONL it exports."""
    path = Path(source).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Proxy capture file not found: {path}")
    if path.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
        from actuator.proxy.store import ProxyStore

        store = ProxyStore.open_readonly(path)
        sessions = store.query_sessions(limit=sys.maxsize)
        rows = (turn for s in sessions for turn in store.get_session_turns(s["session_id"]))
    else:
        from actuator.io.atomic import iter_jsonl_lines

        rows = (json.loads(line) for line in iter_jsonl_lines(path))
    prompts: Counter[str] = Counter()
    decodes: Counter[str] = Counter()
    batches: Counter[int] = Counter()
    models: set[str] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        prompts[_bucket(_tokens(row, "prompt", "input_tokens", row.get("messages")))] += 1
        said = row.get("assistant_text")
        decodes[_bucket(_tokens(row, "completion", "output_tokens", said))] += 1
        batches[max(1, int(row.get("batch_size") or 1))] += 1
        models.add(str(row.get("model") or ""))
    dims = {"hidden_size": hidden_size, "num_heads": num_heads, "head_dim": head_dim}
    typical = {label: length for _, label, length in _BUCKETS}
    shapes = []
    for batch in [b for b, _ in batches.most_common(2)] or [1]:
        for label in [p for p, _ in prompts.most_common(3)] or ["513-2048"]:
            shapes.append(_shape("prefill", batch, typical[label], dims))
        shapes.append(_shape("decode", batch, 1, dims))
    return {
        "source": str(path),
        "total_requests": batches.total(),
        "prompt_len_buckets": dict(sorted(prompts.items())),
        "decode_len_buckets": dict(sorted(decodes.items())),
        "batch_sizes": {str(size): count for size, count in sorted(batches.items())},
        "models": sorted(models - {""}),
        "representative_shapes": shapes,
    }
