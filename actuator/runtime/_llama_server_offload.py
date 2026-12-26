"""GGUF layer memory accounting, llama-server offload planning, and completion logprobs parsing."""

from __future__ import annotations

import contextlib
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.gguf_header import _pos_int, inspect_gguf_shards, resolve_gguf_shards_strict

resolve_complete_gguf_shards = resolve_gguf_shards_strict
_GIB = float(1024**3)
_GGUF_KV_BYTES_PER_ELEM: dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q5_0": 22.0 / 32.0,
    "q5_1": 24.0 / 32.0,
    "q4_0": 18.0 / 32.0,
    "q4_1": 20.0 / 32.0,
    "iq4_nl": 18.0 / 32.0,
}
GGUF_KV_TYPES = frozenset(_GGUF_KV_BYTES_PER_ELEM)
_CPU_FLAGS = frozenset(("--fit", "--load-mode", "--cpu-moe", "--n-cpu-moe"))
_LAYOUT_KEYS = {
    "embedding_length": "embedding_length",
    "full_attention_interval": "full_attention_interval",
    "head_count": "attention.head_count",
    "head_count_kv": "attention.head_count_kv",
    "key_length": "attention.key_length",
    "value_length": "attention.value_length",
    "sliding_window": "attention.sliding_window",
    "sliding_window_pattern": "attention.sliding_window_pattern",
}


def _normalize_gguf_kv(kv_quant: str | None) -> str | None:
    if kv_quant is None:
        return None
    name = str(kv_quant).strip().lower()
    if name not in GGUF_KV_TYPES:
        raise ActuatorRefusal(
            f"GGUF KV-cache quantization accepts {{{', '.join(sorted(GGUF_KV_TYPES))}}}, not {kv_quant!r}.",
            code="compat_conflict",
            facts={"runtime": "gguf", "kv_quant": kv_quant},
        )
    return name


def _scan_gguf_header_layout(shards: Sequence[Path]) -> SimpleNamespace:
    header = inspect_gguf_shards(shards)
    layers = header.kv_int(f"{header.arch}.block_count")
    if layers is None:
        layers = max({*header.dense_by_layer, *header.moe_by_layer}, default=-1) + 1
    return SimpleNamespace(
        header=header,
        n_layers=layers,
        **{k: header.kv(f"{header.arch}.{v}") for k, v in _LAYOUT_KEYS.items()},
    )


def _int_at(value: Any, layer: int, default: int) -> int:
    if not isinstance(value, (list, tuple)):
        return value if type(value) is int else default
    if 0 <= layer < len(value) and type(value[layer]) is int:
        return value[layer]
    return max((n for n in value if type(n) is int and n > 0), default=default)


def _estimate_gguf_kv_cache_bytes_by_layer(
    layout: Any, *, context: int, parallel: int, kv_quant: str | None
) -> dict[int, int]:
    header = layout.header
    element = _GGUF_KV_BYTES_PER_ELEM[_normalize_gguf_kv(kv_quant) or "f16"]
    kv_heads = layout.head_count_kv
    listed = kv_heads if isinstance(kv_heads, (list, tuple)) else ()
    width = _pos_int(layout.embedding_length) or 0
    window = layout.sliding_window
    pattern = layout.sliding_window_pattern
    every = _pos_int(layout.full_attention_interval) or 1
    ssm = header.has_ssm_meta()
    alternates = every if ssm or not window else 1
    if pattern is None and not (ssm or header.ssm_only_layers or 0 in listed):
        pattern = every
    ctx = max(1, int(context))
    found = dict.fromkeys(range(layout.n_layers), 0)
    for layer in found:
        has_kv = (
            (not listed or _int_at(listed, layer, 0) > 0)
            if layer in header.attn_layers
            else False
            if layer in header.ssm_only_layers
            else (_int_at(listed, layer, 0) > 0 if listed else (layer + 1) % alternates == 0)
        )
        if not has_kv:
            continue
        if isinstance(window, (list, tuple)):
            lim = _pos_int(window[layer]) if layer < len(window) else None
        else:
            slides = (
                layer < len(pattern) and pattern[layer] is True
                if isinstance(pattern, (list, tuple))
                else (layer + 1) % (_pos_int(pattern) or 1) > 0
            )
            lim = _pos_int(window) if slides else None
        own = _int_at(layout.head_count, layer, 0)
        size = width // own if width and own > 0 else 128
        key = _int_at(layout.key_length, layer, size) or size
        val = _int_at(layout.value_length, layer, key) or key
        per_token = (_int_at(kv_heads, layer, 0) or own) * (key + val) or 2 * width or 2048
        found[layer] = math.ceil(min(ctx, lim or ctx) * max(1, int(parallel)) * per_token * element)
    return found


def plan_llama_server_offload(
    model_file: str | Path,
    *,
    vram_limit_gb: float | None = None,
    baseline_used_gib: float | None = None,
    context: int = 2048,
    parallel: int = 1,
    gpu_free_bytes: int | None = None,
    kv_quant: str | None = None,
    manifest_paths: Sequence[str | Path] = (),
    server_bin: Path | None = None,
) -> dict[str, Any]:
    from actuator.recipes.hardware import vram_limit_gib
    from actuator.runtime.llama_server import llama_server_supported_flags

    layout = _scan_gguf_header_layout(
        resolve_complete_gguf_shards(model_file, manifest_paths=manifest_paths)
    )
    header = layout.header
    layers = layout.n_layers
    dense = header.dense_by_layer
    experts = header.moe_by_layer
    kv = _estimate_gguf_kv_cache_bytes_by_layer(
        layout, context=context, parallel=parallel, kv_quant=kv_quant
    )
    weights = header.non_layer_bytes + sum(dense.values()) + sum(experts.values())
    limit = vram_limit_gib(vram_limit_gb)
    scratch = int((1.75 if limit is None or limit >= 12.0 else 1.25) * _GIB)
    bounds = [] if gpu_free_bytes is None else [int(gpu_free_bytes)]
    if limit is not None:
        bounds.append(int(limit * _GIB) - int(max(0.6, baseline_used_gib or 0.6) * _GIB))
    budget = min(bounds) - scratch if bounds else None
    if budget is not None and budget < 0:
        raise ActuatorRefusal(
            f"Insufficient GPU VRAM for llama-server rollout at context={context} "
            f"(CUDA workspace {scratch / _GIB:.2f} GiB exceeds available budget).",
            code="oom",
            facts={"context": context, "vram_limit_gb": limit, "gpu_free_bytes": gpu_free_bytes},
        )
    knows = _CPU_FLAGS if server_bin is None else llama_server_supported_flags(server_bin)

    def on_gpu(kept_n: int, off_n: int) -> int:
        held = range(layers - kept_n, layers)
        return sum(experts.get(i, 0) for i in held if i >= off_n) + sum(
            dense.get(i, 0) + kv[i] for i in held
        )

    kept = layers
    off = 0
    if budget is not None and weights + sum(kv.values()) > budget:
        room = budget - header.non_layer_bytes
        if experts and "--cpu-moe" in knows:
            off = next(
                (
                    n
                    for n in (range(1, layers) if "--n-cpu-moe" in knows else ())
                    if on_gpu(layers, n) <= room
                ),
                layers,
            )
        kept = next((n for n in range(layers, 0, -1) if on_gpu(n, off) <= room), 0)
    uses_cpu = bool(off) or kept < layers
    flags = [
        *(["--cpu-moe"] if off >= layers and off else (["--n-cpu-moe", str(off)] if off else [])),
        "-ngl",
        "999" if kept == layers else str(kept),
        *(("--fit", "off") if "--fit" in knows and (limit is not None or uses_cpu) else ()),
        *(
            ("--load-mode", "none")
            if uses_cpu and "--load-mode" in knows
            else (("--no-mmap",) if uses_cpu and "--no-mmap" in knows else ())
        ),
    ]
    threads = None
    if uses_cpu:
        cores = set()
        with contextlib.suppress(OSError):
            for c in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/topology/core_id"):
                cores.add((c.with_name("physical_package_id").read_text(), c.read_text()))
        cnt = len(cores) or max(1, (os.cpu_count() or 8) // 2)
        threads = min(16, cnt - 1 if cnt > 4 else cnt)
    return {"flags": flags, "n_layers": layers, "cpu_moe": off or None, "cpu_threads": threads}


def parse_llama_server_completion_logprobs(
    reply: Mapping[str, Any],
) -> tuple[list[int], list[float], str, str]:
    tokens = reply.get("tokens")
    rows = reply.get("completion_probabilities")
    if not isinstance(tokens, list) or any(type(t) is not int for t in tokens):
        raise RuntimeError("llama-server /completion omitted valid integer 'tokens'.")
    if not isinstance(rows, list) or len(rows) != len(tokens):
        raise RuntimeError("llama-server completion_probabilities missing or length-mismatched.")
    text = str(reply.get("content") or "")
    if text and not tokens:
        raise RuntimeError("llama-server returned non-empty 'content' for 0 sampled tokens.")
    logprobs = []
    for at, (token, row) in enumerate(zip(tokens, rows, strict=True)):
        if not isinstance(row, Mapping) or row.get("id") != token:
            raise RuntimeError(
                f"llama-server completion_probabilities[{at}] invalid or mismatched id."
            )
        prob = row.get("prob")
        logprob = row.get("logprob")
        if isinstance(prob, (int, float)) and 0.0 < prob <= 1.0 + 1e-5:
            logprobs.append(math.log(min(prob, 1.0)))
        elif prob is None and isinstance(logprob, (int, float)) and -math.inf < logprob <= 1e-5:
            logprobs.append(min(0.0, float(logprob)))
        else:
            raise RuntimeError(f"llama-server gave token {at} no usable probability: {dict(row)}.")
    stop = str(reply.get("stop_type") or "").strip().lower()
    return (
        tokens,
        logprobs,
        text,
        {"limit": "length", "eos": "stop", "word": "stop"}.get(stop, stop),
    )
