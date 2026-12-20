"""Shape-grouped kernel profiler, Amdahl priority tiers, and proxy shape capture.

Aggregates GPU operator timings by ``(op_name, shapes, dtype)``, assigns Amdahl
priority tiers (``HIGH >= 10%`` of total CUDA time, ``MEDIUM >= 3%``, ``LOW``
below 3%), and optionally derives realistic serving tensor shapes from
``actuator/proxy/`` SQLite or JSONL capture logs.

Pure stdlib at import time; ``torch.profiler`` is imported lazily only when
running :func:`profile_callable`.
"""

from __future__ import annotations

import json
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
]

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
    """Assign Amdahl priority tier from percentage share of total GPU time."""
    if share_pct >= AMDAHL_HIGH_PCT:
        return "HIGH"
    if share_pct >= AMDAHL_MEDIUM_PCT:
        return "MEDIUM"
    return "LOW"


def amdahl_upper_bound(share_fraction: float, kernel_speedup: float = math.inf) -> float:
    """Compute end-to-end speedup ceiling by Amdahl's law."""
    clamped = min(max(float(share_fraction), 0.0), 0.999999)
    if clamped == 0.0:
        return 1.0
    if math.isinf(kernel_speedup):
        return 1.0 / (1.0 - clamped)
    if kernel_speedup <= 0.0:
        raise ValueError(f"kernel_speedup must be positive, got {kernel_speedup}")
    return 1.0 / ((1.0 - clamped) + (clamped / kernel_speedup))


def infer_op_family(
    op_name: str,
    shapes: Sequence[Sequence[int]] = (),
) -> str:
    """Map a profiler op name + shapes onto one of the canonical kernel families."""
    lowered = op_name.strip().lower()
    # Distinguish decode-regime GEMV (M <= 8) from prefill GEMM when shapes are known.
    if any(tok in lowered for tok in ("mm", "matmul", "linear", "gemm")):
        if shapes and len(shapes[0]) >= 2:
            m_dim = int(shapes[0][0])
            if 1 <= m_dim <= 8:
                return "gemv"
        return "gemm"
    for family, needles in _OP_FAMILY_PATTERNS:
        if any(needle in lowered for needle in needles):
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
    """Representative serving shapes extracted from live proxy logs."""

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

    @property
    def high_priority_count(self) -> int:
        return sum(1 for item in self.hotspots if item.priority_tier == "HIGH")

    @property
    def medium_priority_count(self) -> int:
        return sum(1 for item in self.hotspots if item.priority_tier == "MEDIUM")

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "total_cuda_time_us": round(self.total_cuda_time_us, 3),
            "high_priority_count": self.high_priority_count,
            "medium_priority_count": self.medium_priority_count,
            "hotspots": [item.as_dict() for item in self.hotspots],
            "traffic_shapes": self.traffic_shapes.as_dict() if self.traffic_shapes else None,
        }


def _normalize_shapes(raw_shapes: Any) -> tuple[tuple[int, ...], ...]:
    if not raw_shapes:
        return ()
    out: list[tuple[int, ...]] = []
    for item in raw_shapes:
        if isinstance(item, (list, tuple)) and item:
            if all(isinstance(dim, int) and not isinstance(dim, bool) for dim in item):
                out.append(tuple(int(dim) for dim in item))
    return tuple(out)


def aggregate_profile_events(
    events: Sequence[Mapping[str, Any]],
    *,
    model_id: str = "",
    traffic_shapes: TrafficShapeDistribution | None = None,
) -> ProfileReport:
    """Group raw profiler events by ``(op_name, shapes, dtype)`` and rank by Amdahl share."""
    grouped: dict[tuple[str, tuple[tuple[int, ...], ...], str], dict[str, Any]] = {}
    total_us = 0.0

    for event in events:
        op_name = str(event.get("op_name") or event.get("name") or "unknown").strip()
        shapes = _normalize_shapes(event.get("shapes") or event.get("input_shapes"))
        dtype = str(event.get("dtype") or "fp16").strip().lower()
        self_us = float(event.get("self_cuda_time_us", event.get("cuda_time_us", 0.0)) or 0.0)
        tot_us = float(event.get("total_cuda_time_us", self_us) or 0.0)
        count = int(event.get("call_count", event.get("count", 1)) or 1)
        if self_us < 0.0:
            self_us = 0.0
        if tot_us < self_us:
            tot_us = self_us
        total_us += self_us

        key = (op_name, shapes, dtype)
        bucket = grouped.get(key)
        if bucket is None:
            grouped[key] = {
                "self_us": self_us,
                "total_us": tot_us,
                "count": count,
                "bytes_touched": event.get("bytes_touched"),
            }
        else:
            bucket["self_us"] += self_us
            bucket["total_us"] += tot_us
            bucket["count"] += count

    hotspots: list[KernelHotspot] = []
    for (op_name, shapes, dtype), agg in grouped.items():
        share_pct = (agg["self_us"] / total_us * 100.0) if total_us > 0.0 else 0.0
        tier = classify_amdahl_tier(share_pct)
        family = infer_op_family(op_name, shapes)
        bytes_touched = agg["bytes_touched"]
        if bytes_touched is None and shapes:
            try:
                bytes_touched = compute_bytes_touched(
                    [(s, dtype) for s in shapes],
                    [(shapes[0], dtype)],
                )
            except ValueError:
                bytes_touched = None
        hotspots.append(
            KernelHotspot(
                op_name=op_name,
                op_family=family,
                shapes=shapes,
                dtype=dtype,
                call_count=int(agg["count"]),
                self_cuda_time_us=float(agg["self_us"]),
                total_cuda_time_us=float(agg["total_us"]),
                share_pct=share_pct,
                priority_tier=tier,
                amdahl_max_e2e_speedup=amdahl_upper_bound(share_pct / 100.0),
                bytes_touched=int(bytes_touched) if bytes_touched is not None else None,
            )
        )

    hotspots.sort(key=lambda item: (-item.self_cuda_time_us, item.op_name, item.shapes))
    return ProfileReport(
        model_id=model_id,
        total_cuda_time_us=total_us,
        hotspots=hotspots,
        traffic_shapes=traffic_shapes,
    )


def profile_callable(
    fn: Callable[[], Any],
    *,
    model_id: str = "",
    warmup: int = 2,
    active: int = 3,
    traffic_shapes: TrafficShapeDistribution | None = None,
) -> ProfileReport:
    """Profile a PyTorch callable with shape grouping via ``torch.profiler``.

    Imports ``torch`` lazily so importing this module has zero PyTorch overhead.
    """
    import torch  # noqa: PLC0415

    for _ in range(max(0, warmup)):
        fn()
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.synchronize()

    activities = [torch.profiler.ProfilerActivity.CPU]
    if use_cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    events: list[dict[str, Any]] = []
    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=False,
        with_stack=False,
    ) as prof:
        for _ in range(max(1, active)):
            fn()
        if use_cuda:
            torch.cuda.synchronize()

    for item in prof.key_averages(group_by_input_shape=True):
        self_cuda = float(
            getattr(item, "self_device_time_total", getattr(item, "self_cuda_time_total", 0.0))
        )
        total_cuda = float(
            getattr(item, "device_time_total", getattr(item, "cuda_time_total", self_cuda))
        )
        if not use_cuda and self_cuda == 0.0:
            self_cuda = float(getattr(item, "self_cpu_time_total", 0.0))
            total_cuda = float(getattr(item, "cpu_time_total", self_cuda))
        if self_cuda <= 0.0:
            continue
        events.append(
            {
                "op_name": str(item.key),
                "shapes": getattr(item, "input_shapes", ()),
                "dtype": "fp16",
                "call_count": int(getattr(item, "count", 1)),
                "self_cuda_time_us": self_cuda,
                "total_cuda_time_us": total_cuda,
            }
        )

    return aggregate_profile_events(events, model_id=model_id, traffic_shapes=traffic_shapes)


def _bucket_length(tokens: int) -> str:
    if tokens <= 128:
        return "0-128"
    if tokens <= 512:
        return "129-512"
    if tokens <= 2048:
        return "513-2048"
    if tokens <= 8192:
        return "2049-8192"
    return "8193+"


def _bucket_midpoint(bucket: str) -> int:
    mapping = {
        "0-128": 128,
        "129-512": 512,
        "513-2048": 1024,
        "2049-8192": 4096,
        "8193+": 8192,
    }
    return mapping.get(bucket, 512)


def _estimate_tokens_from_text(text: str) -> int:
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


def _extract_turn_token_counts(row: Mapping[str, Any]) -> tuple[int, int, int, str]:
    """Return ``(prompt_tokens, completion_tokens, batch_size, model_name)``."""
    model = str(row.get("model") or "").strip()
    batch_size = int(row.get("batch_size") or 1)
    if batch_size < 1:
        batch_size = 1

    usage = row.get("usage")
    if isinstance(usage, str):
        try:
            usage = json.loads(usage)
        except json.JSONDecodeError:
            usage = {}
    if not isinstance(usage, Mapping):
        usage = {}

    prompt_toks = int(
        row.get("prompt_tokens")
        or usage.get("prompt_tokens")
        or usage.get("input_tokens")
        or 0
    )
    comp_toks = int(
        row.get("completion_tokens")
        or usage.get("completion_tokens")
        or usage.get("output_tokens")
        or 0
    )

    if prompt_toks <= 0:
        pt_ids = row.get("prompt_token_ids") or row.get("prompt_token_ids_json")
        if isinstance(pt_ids, str):
            try:
                pt_ids = json.loads(pt_ids)
            except json.JSONDecodeError:
                pt_ids = None
        if isinstance(pt_ids, list):
            prompt_toks = len(pt_ids)
    if comp_toks <= 0:
        ct_ids = row.get("completion_token_ids") or row.get("completion_token_ids_json")
        if isinstance(ct_ids, str):
            try:
                ct_ids = json.loads(ct_ids)
            except json.JSONDecodeError:
                ct_ids = None
        if isinstance(ct_ids, list):
            comp_toks = len(ct_ids)

    if prompt_toks <= 0:
        messages = row.get("messages") or row.get("messages_json")
        if isinstance(messages, str):
            prompt_toks = _estimate_tokens_from_text(messages)
        elif isinstance(messages, list):
            prompt_toks = _estimate_tokens_from_text(json.dumps(messages))
    if comp_toks <= 0 and isinstance(row.get("assistant_text"), str):
        comp_toks = _estimate_tokens_from_text(row["assistant_text"])

    return max(1, prompt_toks), max(1, comp_toks), batch_size, model


def capture_proxy_traffic_shapes(
    source: str | Path,
    *,
    hidden_size: int = 4096,
    num_heads: int = 32,
    head_dim: int = 128,
) -> TrafficShapeDistribution:
    """Ingest real serving traffic shapes from ``actuator/proxy/`` SQLite or JSONL logs.

    Reads the ``turns`` table from a ``ProxyStore`` SQLite DB (``.db`` / ``.sqlite`` /
    ``.sqlite3``) or line-delimited JSON records (``.jsonl``), producing concrete
    prefill and decode shapes for kernel profiling and specialization.
    """
    path = Path(source).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Proxy capture file not found: {path}")

    rows: list[dict[str, Any]] = []
    if path.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            conn.row_factory = sqlite3.Row
            cur = conn.execute(
                """
                SELECT model, usage_json, prompt_token_ids_json,
                       completion_token_ids_json, messages_json, assistant_text
                FROM turns
                """
            )
            for db_row in cur.fetchall():
                rows.append(
                    {
                        "model": db_row["model"],
                        "usage": db_row["usage_json"],
                        "prompt_token_ids_json": db_row["prompt_token_ids_json"],
                        "completion_token_ids_json": db_row["completion_token_ids_json"],
                        "messages_json": db_row["messages_json"],
                        "assistant_text": db_row["assistant_text"],
                    }
                )
        finally:
            conn.close()
    else:
        from actuator.data.jsonl import iter_jsonl_lines

        for line in iter_jsonl_lines(path.read_text(encoding="utf-8")):
            parsed = json.loads(line.strip())
            if isinstance(parsed, Mapping):
                rows.append(dict(parsed))

    prompt_buckets: Counter[str] = Counter()
    decode_buckets: Counter[str] = Counter()
    batch_counts: Counter[int] = Counter()
    models: set[str] = set()

    for record in rows:
        p_tok, c_tok, bsz, model_name = _extract_turn_token_counts(record)
        prompt_buckets[_bucket_length(p_tok)] += 1
        decode_buckets[_bucket_length(c_tok)] += 1
        batch_counts[bsz] += 1
        if model_name:
            models.add(model_name)

    rep_shapes: list[dict[str, Any]] = []
    top_batches = [b for b, _ in batch_counts.most_common(2)] or [1]
    top_prompts = [b for b, _ in prompt_buckets.most_common(3)] or ["513-2048"]
    for bsz in top_batches:
        for p_bucket in top_prompts:
            seq_len = _bucket_midpoint(p_bucket)
            rep_shapes.append(
                {
                    "regime": "prefill",
                    "batch_size": bsz,
                    "seq_len": seq_len,
                    "hidden_shape": [bsz * seq_len, hidden_size],
                    "attn_qkv_shape": [bsz, num_heads, seq_len, head_dim],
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
        source=str(path),
        total_requests=len(rows),
        prompt_len_buckets=dict(sorted(prompt_buckets.items())),
        decode_len_buckets=dict(sorted(decode_buckets.items())),
        batch_sizes=dict(sorted(batch_counts.items())),
        models=tuple(sorted(models)),
        representative_shapes=rep_shapes,
    )
