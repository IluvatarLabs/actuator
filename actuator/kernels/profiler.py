"""Shape-grouped kernel profiler, Amdahl priority tiers, model profiling, and proxy shape capture.

Pure stdlib at import time; ``torch`` and ``transformers`` load lazily only when
running :func:`profile_callable` or :func:`profile_model`.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import sqlite3
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.kernels.roofline import compute_bytes_touched

__all__ = [
    "AMDAHL_HIGH_PCT",
    "AMDAHL_MEDIUM_PCT",
    "KernelHotspot",
    "ProfileReport",
    "TrafficShapeDistribution",
    "aggregate_profile_events",
    "amdahl_upper_bound",
    "capture_proxy_traffic_shapes",
    "classify_amdahl_tier",
    "infer_op_family",
    "profile_callable",
    "profile_model",
]

_LOG = logging.getLogger(__name__)
AMDAHL_HIGH_PCT = 10.0
AMDAHL_MEDIUM_PCT = 3.0

_OP_FAMILY_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("dequantize_g64", ("dequant", "unpack_int4", "int4_unpack", "g64_dequant")),
    ("quantize_g64", ("quantize", "pack_int4", "g64_quant")),
    ("topk8", ("topk", "moe_route", "router_topk")),
    ("kv_append", ("kv_append", "reshape_and_cache", "paged_kv", "cache_append")),
    ("causal_attn", ("scaled_dot_product_attention", "flash_attn", "sdpa", "causal_attn")),
    ("rmsnorm", ("rms_norm", "rmsnorm")),
    ("layernorm", ("layer_norm", "layernorm")),
    ("rope", ("rotary", "rope", "apply_rotary")),
    ("softmax", ("softmax",)),
    ("gelu_tanh", ("gelu",)),
    ("silu_mul", ("silu_and_mul", "swiglu", "silu_mul", "silu")),
    ("scale_add", ("axpby", "scale_add", "add_", "lerp")),
    ("vec_dot", ("dot", "vec_dot", "bdot")),
    ("gemv", ("gemv", "mv", "addmv")),
    ("gemm", ("gemm", "mm", "addmm", "bmm", "matmul", "linear")),
)


def classify_amdahl_tier(share_pct: float) -> str:
    return (
        "HIGH"
        if share_pct >= AMDAHL_HIGH_PCT
        else ("MEDIUM" if share_pct >= AMDAHL_MEDIUM_PCT else "LOW")
    )


def amdahl_upper_bound(share_fraction: float, kernel_speedup: float = math.inf) -> float:
    clamped = min(max(float(share_fraction), 0.0), 0.999999)
    if clamped == 0.0:
        return 1.0
    if math.isinf(kernel_speedup):
        return 1.0 / (1.0 - clamped)
    if kernel_speedup <= 0.0:
        raise ValueError(f"kernel_speedup must be positive, got {kernel_speedup}")
    return 1.0 / ((1.0 - clamped) + (clamped / kernel_speedup))


def infer_op_family(op_name: str, shapes: Sequence[Sequence[int]] = ()) -> str:
    low = op_name.strip().lower()
    if any(t in low for t in ("mm", "matmul", "linear", "gemm")):
        return (
            "gemv" if (shapes and len(shapes[0]) >= 2 and 1 <= int(shapes[0][0]) <= 8) else "gemm"
        )
    for family, needles in _OP_FAMILY_PATTERNS:
        if any(n in low for n in needles):
            return family
    return "other"


@dataclass(frozen=True)
class KernelHotspot:
    """One shape-grouped operator hotspot ranked by total CUDA execution time."""

    op_name: str
    op_family: str
    shapes: tuple[tuple[int, ...], ...]
    dtype: str
    call_count: int
    self_cuda_time_us: float
    total_cuda_time_us: float
    share_pct: float
    priority_tier: str
    amdahl_max_e2e_speedup: float
    bytes_touched: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "op_name": self.op_name,
            "op_family": self.op_family,
            "shapes": [list(s) for s in self.shapes],
            "dtype": self.dtype,
            "call_count": self.call_count,
            "self_cuda_time_us": round(self.self_cuda_time_us, 3),
            "total_cuda_time_us": round(self.total_cuda_time_us, 3),
            "share_pct": round(self.share_pct, 3),
            "priority_tier": self.priority_tier,
            "amdahl_max_e2e_speedup": round(self.amdahl_max_e2e_speedup, 4),
            "bytes_touched": self.bytes_touched,
        }


@dataclass(frozen=True)
class TrafficShapeDistribution:
    """Representative serving shapes extracted from live proxy logs or model config."""

    source: str
    total_requests: int
    prompt_len_buckets: dict[str, int]
    decode_len_buckets: dict[str, int]
    batch_sizes: dict[int, int]
    models: tuple[str, ...]
    representative_shapes: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "total_requests": self.total_requests,
            "prompt_len_buckets": dict(self.prompt_len_buckets),
            "decode_len_buckets": dict(self.decode_len_buckets),
            "batch_sizes": {str(k): v for k, v in sorted(self.batch_sizes.items())},
            "models": list(self.models),
            "representative_shapes": list(self.representative_shapes),
        }


@dataclass(frozen=True)
class ProfileReport:
    """Structured kernel profiling report ordered by descending CUDA share."""

    model_id: str
    total_cuda_time_us: float
    hotspots: list[KernelHotspot]
    traffic_shapes: TrafficShapeDistribution | None = None
    profile_mode: str = "events"

    @property
    def high_priority_count(self) -> int:
        return sum(1 for h in self.hotspots if h.priority_tier == "HIGH")

    @property
    def medium_priority_count(self) -> int:
        return sum(1 for h in self.hotspots if h.priority_tier == "MEDIUM")

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "profile_mode": self.profile_mode,
            "total_cuda_time_us": round(self.total_cuda_time_us, 3),
            "high_priority_count": self.high_priority_count,
            "medium_priority_count": self.medium_priority_count,
            "hotspots": [h.as_dict() for h in self.hotspots],
            "traffic_shapes": self.traffic_shapes.as_dict() if self.traffic_shapes else None,
        }


def _normalize_shapes(raw: Any) -> tuple[tuple[int, ...], ...]:
    if not raw:
        return ()
    return tuple(
        tuple(int(d) for d in item)
        for item in raw
        if isinstance(item, (list, tuple))
        and item
        and all(isinstance(d, int) and not isinstance(d, bool) for d in item)
    )


def aggregate_profile_events(
    events: Sequence[Mapping[str, Any]],
    *,
    model_id: str = "",
    traffic_shapes: TrafficShapeDistribution | None = None,
    profile_mode: str = "events",
) -> ProfileReport:
    """Group raw profiler events by ``(op_name, shapes, dtype)`` and rank by Amdahl share."""
    grouped: dict[tuple[str, tuple[tuple[int, ...], ...], str], dict[str, Any]] = {}
    total_us = 0.0
    for ev in events:
        op_name = str(ev.get("op_name") or ev.get("name") or "unknown").strip()
        shapes = _normalize_shapes(ev.get("shapes") or ev.get("input_shapes"))
        dtype = str(ev.get("dtype") or "fp16").strip().lower()
        s_us = max(0.0, float(ev.get("self_cuda_time_us", ev.get("cuda_time_us", 0.0)) or 0.0))
        t_us = max(s_us, float(ev.get("total_cuda_time_us", s_us) or 0.0))
        cnt = int(ev.get("call_count", ev.get("count", 1)) or 1)
        total_us += s_us
        b = grouped.setdefault(
            (op_name, shapes, dtype), {"s": 0.0, "t": 0.0, "c": 0, "b": ev.get("bytes_touched")}
        )
        b["s"], b["t"], b["c"] = b["s"] + s_us, b["t"] + t_us, b["c"] + cnt

    hotspots: list[KernelHotspot] = []
    for (op_name, shapes, dtype), agg in grouped.items():
        share = (agg["s"] / total_us * 100.0) if total_us > 0.0 else 0.0
        bt = agg["b"]
        if bt is None and shapes:
            try:
                bt = compute_bytes_touched([(s, dtype) for s in shapes], [(shapes[0], dtype)])
            except ValueError:
                bt = None
        hotspots.append(
            KernelHotspot(
                op_name,
                infer_op_family(op_name, shapes),
                shapes,
                dtype,
                int(agg["c"]),
                float(agg["s"]),
                float(agg["t"]),
                share,
                classify_amdahl_tier(share),
                amdahl_upper_bound(share / 100.0),
                int(bt) if bt is not None else None,
            )
        )
    hotspots.sort(key=lambda h: (-h.self_cuda_time_us, h.op_name, h.shapes))
    return ProfileReport(model_id, total_us, hotspots, traffic_shapes, profile_mode)


def profile_callable(
    fn: Callable[[], Any],
    *,
    model_id: str = "",
    warmup: int = 2,
    active: int = 3,
    dtype: str = "bf16",
    traffic_shapes: TrafficShapeDistribution | None = None,
    profile_mode: str = "live_cuda_forward",
) -> ProfileReport:
    """Profile a PyTorch callable with shape grouping via ``torch.profiler`` (lazy torch)."""
    import torch  # noqa: PLC0415

    for _ in range(max(0, warmup)):
        fn()
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.synchronize()
    acts = [torch.profiler.ProfilerActivity.CPU] + (
        [torch.profiler.ProfilerActivity.CUDA] if use_cuda else []
    )
    with torch.profiler.profile(
        activities=acts, record_shapes=True, profile_memory=False, with_stack=False
    ) as prof:
        for _ in range(max(1, active)):
            fn()
        if use_cuda:
            torch.cuda.synchronize()
    events = []
    for item in prof.key_averages(group_by_input_shape=True):
        s_us = float(
            getattr(item, "self_device_time_total", getattr(item, "self_cuda_time_total", 0.0))
        )
        t_us = float(getattr(item, "device_time_total", getattr(item, "cuda_time_total", s_us)))
        if not use_cuda and s_us == 0.0:
            s_us = float(getattr(item, "self_cpu_time_total", 0.0))
            t_us = float(getattr(item, "cpu_time_total", s_us))
        if s_us > 0.0:
            events.append(
                {
                    "op_name": str(item.key),
                    "shapes": getattr(item, "input_shapes", ()),
                    "dtype": dtype,
                    "call_count": int(getattr(item, "count", 1)),
                    "self_cuda_time_us": s_us,
                    "total_cuda_time_us": t_us,
                }
            )
    return aggregate_profile_events(
        events, model_id=model_id, traffic_shapes=traffic_shapes, profile_mode=profile_mode
    )


def _load_hf_config(model_id: str) -> tuple[dict[str, Any], Any | None]:
    local_cfg = Path(model_id).expanduser() / "config.json"
    if local_cfg.is_file():
        return json.loads(local_cfg.read_text(encoding="utf-8")), None
    try:
        from transformers import AutoConfig  # noqa: PLC0415

        try:
            cfg = AutoConfig.from_pretrained(model_id, local_files_only=True)
        except OSError:
            cfg = AutoConfig.from_pretrained(model_id)
        return cfg.to_dict(), cfg
    except Exception as exc:
        _LOG.debug("AutoConfig load failed for %s: %s", model_id, exc)
    try:
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        try:
            p = hf_hub_download(model_id, "config.json", local_files_only=True)
        except OSError:
            p = hf_hub_download(model_id, "config.json")
        return json.loads(Path(p).read_text(encoding="utf-8")), None
    except Exception as exc:
        _LOG.debug("hf_hub_download config.json failed for %s: %s", model_id, exc)
        return {}, None


def _extract_arch_dims(
    cfg: Mapping[str, Any], hidden: int, heads: int, head_dim: int
) -> dict[str, Any]:
    sub = cfg.get("text_config") if isinstance(cfg.get("text_config"), Mapping) else cfg
    h = int(sub.get("hidden_size") or sub.get("d_model") or hidden)
    nh = int(sub.get("num_attention_heads") or sub.get("n_head") or heads)
    return {
        "hidden_size": h,
        "num_heads": nh,
        "num_kv_heads": int(sub.get("num_key_value_heads") or nh),
        "head_dim": int(sub.get("head_dim") or max(1, h // max(1, nh)) or head_dim),
        "intermediate_size": int(sub.get("intermediate_size") or sub.get("ffn_dim") or (h * 4)),
        "num_layers": int(sub.get("num_hidden_layers") or sub.get("n_layer") or 24),
        "vocab_size": int(sub.get("vocab_size") or 32000),
        "hidden_act": str(sub.get("hidden_act") or "silu").lower(),
        "num_experts": int(sub.get("num_local_experts") or sub.get("num_experts") or 0),
        "norm_kind": "layernorm"
        if "layer_norm_eps" in sub and "rms_norm_eps" not in sub
        else "rmsnorm",
    }


def _roofline_events_from_dims(
    dims: Mapping[str, Any], *, seq_len: int = 128, dtype: str = "bf16"
) -> list[dict[str, Any]]:
    h = int(dims["hidden_size"])
    inter = int(dims["intermediate_size"])
    layers = int(dims["num_layers"])
    nh = int(dims["num_heads"])
    nkv = int(dims["num_kv_heads"])
    hd = int(dims["head_dim"])
    qkv = (nh + 2 * nkv) * hd
    act = "gelu_tanh" if "gelu" in str(dims["hidden_act"]) else "silu_mul"
    specs = [
        ("aten::mm", [[seq_len, h], [h, qkv]], [[seq_len, qkv]], layers),
        ("aten::mm", [[seq_len, nh * hd], [nh * hd, h]], [[seq_len, h]], layers),
        ("aten::mm", [[seq_len, h], [h, inter * 2]], [[seq_len, inter * 2]], layers),
        ("aten::mm", [[seq_len, inter], [inter, h]], [[seq_len, h]], layers),
        (
            "aten::scaled_dot_product_attention",
            [[1, nh, seq_len, hd], [1, nkv, seq_len, hd], [1, nkv, seq_len, hd]],
            [[1, nh, seq_len, hd]],
            layers,
        ),
        (str(dims["norm_kind"]), [[seq_len, h], [h]], [[seq_len, h]], layers * 2 + 1),
        (
            "rotary_embedding",
            [[1, nh, seq_len, hd], [seq_len, hd // 2]],
            [[1, nh, seq_len, hd]],
            layers,
        ),
        (act, [[seq_len, inter], [seq_len, inter]], [[seq_len, inter]], layers),
        ("aten::softmax", [[1, int(dims["vocab_size"])]], [[1, int(dims["vocab_size"])]], 1),
    ]
    if int(dims["num_experts"]) > 1:
        specs.append(("router_topk", [[seq_len, int(dims["num_experts"])]], [[seq_len, 8]], layers))
    events = []
    for op_name, in_s, out_s, calls in specs:
        b = compute_bytes_touched([(s, dtype) for s in in_s], [(s, dtype) for s in out_s])
        us = max(0.5, (b * calls / 1e12) * 1e6)
        events.append(
            {
                "op_name": op_name,
                "shapes": in_s,
                "dtype": dtype,
                "call_count": calls,
                "self_cuda_time_us": us,
                "total_cuda_time_us": us,
                "bytes_touched": b,
            }
        )
    return events


def _try_live_cuda_model_profile(
    model_id: str,
    cfg_obj: Any,
    dims: Mapping[str, Any],
    *,
    device: int,
    seq_len: int,
    traffic: TrafficShapeDistribution,
) -> ProfileReport | None:
    try:
        import torch  # noqa: PLC0415
        from transformers import AutoModelForCausalLM  # noqa: PLC0415
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    dev = torch.device(f"cuda:{int(device)}")
    torch.cuda.set_device(dev)
    dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    free_b, _ = torch.cuda.mem_get_info(dev)
    h = int(dims["hidden_size"])
    inter = int(dims["intermediate_size"])
    layers = int(dims["num_layers"])
    est_b = (layers * (4 * h * h + 3 * h * inter) + 2 * int(dims["vocab_size"]) * h) * 2
    model = None
    mode = "live_cuda_forward"
    try:
        if est_b < free_b * 0.55:
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    model_id, dtype=dt, local_files_only=True, low_cpu_mem_usage=True
                )
            except OSError:
                model = AutoModelForCausalLM.from_pretrained(
                    model_id, dtype=dt, low_cpu_mem_usage=True
                )
        if model is None and cfg_obj is not None:
            mini = copy.deepcopy(cfg_obj)
            if hasattr(mini, "num_hidden_layers"):
                mini.num_hidden_layers = 1
            model = AutoModelForCausalLM.from_config(mini).to(dtype=dt)
            mode = "live_cuda_1layer_config"
        if model is None:
            return None
        model = model.to(dev).eval()
        inp = torch.randint(
            0, max(16, int(dims["vocab_size"])), (1, max(1, int(seq_len))), device=dev
        )
        with torch.no_grad():
            return profile_callable(
                lambda: model(input_ids=inp, use_cache=False),
                model_id=model_id,
                warmup=2,
                active=3,
                dtype="bf16" if dt == torch.bfloat16 else "fp16",
                traffic_shapes=traffic,
                profile_mode=mode,
            )
    except Exception as exc:
        _LOG.warning("Live CUDA model profile fell back to roofline config estimate: %s", exc)
        return None
    finally:
        if model is not None:
            del model
        torch.cuda.empty_cache()


def profile_model(
    model_id: str,
    *,
    device: int = 0,
    seq_len: int = 128,
    traffic_shapes: TrafficShapeDistribution | None = None,
    hidden_size: int = 4096,
    num_heads: int = 32,
    head_dim: int = 128,
) -> ProfileReport:
    """Profile a model via live CUDA forward pass or real HF-config roofline analysis."""
    cfg_dict, cfg_obj = _load_hf_config(model_id)
    dims = _extract_arch_dims(cfg_dict, hidden_size, num_heads, head_dim)
    h = int(dims["hidden_size"])
    nh = int(dims["num_heads"])
    hd = int(dims["head_dim"])
    traffic = traffic_shapes or TrafficShapeDistribution(
        "model_config",
        1,
        {_bucket_length(seq_len): 1},
        {"0-128": 1},
        {1: 1},
        (model_id,) if model_id else (),
        [
            {
                "regime": "prefill",
                "batch_size": 1,
                "seq_len": seq_len,
                "hidden_shape": [seq_len, h],
                "attn_qkv_shape": [1, nh, seq_len, hd],
            },
            {
                "regime": "decode",
                "batch_size": 1,
                "seq_len": 1,
                "hidden_shape": [1, h],
                "attn_qkv_shape": [1, nh, 1, hd],
            },
        ],
    )
    live = _try_live_cuda_model_profile(
        model_id, cfg_obj, dims, device=device, seq_len=seq_len, traffic=traffic
    )
    if (live) and live.hotspots:
        return live
    return aggregate_profile_events(
        _roofline_events_from_dims(dims, seq_len=seq_len),
        model_id=model_id,
        traffic_shapes=traffic,
        profile_mode="roofline_config_estimate",
    )


def _bucket_length(tokens: int) -> str:
    for limit, label in ((128, "0-128"), (512, "129-512"), (2048, "513-2048"), (8192, "2049-8192")):
        if tokens <= limit:
            return label
    return "8193+"


def _bucket_midpoint(bucket: str) -> int:
    return {"0-128": 128, "129-512": 512, "513-2048": 1024, "2049-8192": 4096, "8193+": 8192}.get(
        bucket, 512
    )


def _parse_json_field(val: Any) -> Any:
    if not isinstance(val, str):
        return val
    try:
        return json.loads(val)
    except json.JSONDecodeError:
        return None


def _extract_turn_token_counts(row: Mapping[str, Any]) -> tuple[int, int, int, str]:
    usage = _parse_json_field(row.get("usage"))
    usage = usage if isinstance(usage, Mapping) else {}
    p_tok = int(
        row.get("prompt_tokens") or usage.get("prompt_tokens") or usage.get("input_tokens") or 0
    )
    c_tok = int(
        row.get("completion_tokens")
        or usage.get("completion_tokens")
        or usage.get("output_tokens")
        or 0
    )
    if p_tok <= 0:
        ids = _parse_json_field(row.get("prompt_token_ids") or row.get("prompt_token_ids_json"))
        if isinstance(
            ids,
            list,
        ):
            p_tok = len(ids)
    if c_tok <= 0:
        ids = _parse_json_field(
            row.get("completion_token_ids") or row.get("completion_token_ids_json")
        )
        if isinstance(
            (ids),
            list,
        ):
            c_tok = len(ids)
    if p_tok <= 0:
        msgs = row.get("messages") or row.get("messages_json")
        if msgs:
            txt = msgs if isinstance(msgs, str) else json.dumps(msgs)
            p_tok = max(1, (len(txt.strip()) + 3) // 4) if txt.strip() else 0
    if c_tok <= 0:
        atxt = row.get("assistant_text")
        if (isinstance(atxt, str)) and (atxt.strip()):
            c_tok = max(1, (len(atxt.strip()) + 3) // 4)
    return (
        max(1, p_tok),
        max(1, c_tok),
        max(1, int(row.get("batch_size") or 1)),
        str(row.get("model") or "").strip(),
    )


def capture_proxy_traffic_shapes(
    source: str | Path, *, hidden_size: int = 4096, num_heads: int = 32, head_dim: int = 128
) -> TrafficShapeDistribution:
    """Ingest real serving traffic shapes from ``actuator/proxy/`` SQLite or JSONL logs."""
    path = Path(source).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Proxy capture file not found: {path}")
    rows: list[dict[str, Any]] = []
    if path.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            conn.row_factory = sqlite3.Row
            for r in conn.execute(
                (
                    "SELECT model, usage_json, prompt_token_ids_json, "
                    "completion_token_ids_json, messages_json, assistant_text FROM turns"
                )
            ):
                rows.append(
                    {
                        "model": r["model"],
                        "usage": r["usage_json"],
                        "prompt_token_ids_json": r["prompt_token_ids_json"],
                        "completion_token_ids_json": r["completion_token_ids_json"],
                        "messages_json": r["messages_json"],
                        "assistant_text": r["assistant_text"],
                    }
                )
        finally:
            conn.close()
    else:
        from actuator.data.jsonl import iter_jsonl_lines  # noqa: PLC0415

        for line in iter_jsonl_lines(path.read_text(encoding="utf-8")):
            parsed = json.loads(line.strip())
            if isinstance(parsed, Mapping):
                rows.append(dict(parsed))

    p_b = Counter()
    d_b = Counter()
    b_cnt = Counter()
    models = set()
    for rec in rows:
        pt, ct, bsz, mdl = _extract_turn_token_counts(rec)
        p_b[_bucket_length(pt)] += 1
        d_b[_bucket_length(ct)] += 1
        b_cnt[bsz] += 1
        if mdl:
            models.add(mdl)

    rep_shapes = []
    for bsz in [b for b, _ in b_cnt.most_common(2)] or [1]:
        for pb in [b for b, _ in p_b.most_common(3)] or ["513-2048"]:
            sl = _bucket_midpoint(pb)
            rep_shapes.append(
                {
                    "regime": "prefill",
                    "batch_size": bsz,
                    "seq_len": sl,
                    "hidden_shape": [bsz * sl, hidden_size],
                    "attn_qkv_shape": [bsz, num_heads, sl, head_dim],
                }
            )
        rep_shapes.append(
            {
                "regime": "decode",
                "batch_size": bsz,
                "seq_len": 1,
                "hidden_shape": [bsz, hidden_size],
                "attn_qkv_shape": [bsz, num_heads, 1, head_dim],
            }
        )
    return TrafficShapeDistribution(
        str(path),
        len(rows),
        dict(sorted(p_b.items())),
        dict(sorted(d_b.items())),
        dict(sorted(b_cnt.items())),
        tuple(sorted(models)),
        rep_shapes,
    )
