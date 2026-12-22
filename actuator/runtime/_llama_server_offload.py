"""GGUF header/shard inspection, KV-cache sizing, offload planning, and logprob parsing."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

GGUF_KV_TYPES = frozenset({"f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"})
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
_MOE_TENSOR_RE = re.compile(r"(?:_exps\.|ffn_(?:gate|up|down|gate_up)\.\d+\.)")
_BLK_LAYER_RE = re.compile(r"^blk\.(\d+)\.(.+)$")
_ATTN_KV_TENSOR_RE = re.compile(
    r"(?:^|\.)(?:attn_k|attn_v|attn_kv|attn_kv_a|attn_k_b|attn_v_b|k_proj|v_proj)\b", re.IGNORECASE
)
_SSM_RECURRENT_TENSOR_RE = re.compile(
    r"(?:^|\.)(?:ssm_|shortconv|linear_attn|delta_net|rwkv_|wkv_|mamba_)", re.IGNORECASE
)
_CPU_FROZEN_TABLE_TOKENS = (
    "per_layer_token_embd",
    "embed_tokens_per_layer",
    "engram_embedding",
    "ngram_embedding",
    "ple_embedding",
)
_DEFAULT_SUPPORTED_FLAGS = frozenset(
    {
        "--fit",
        "--load-mode",
        "--cpu-moe",
        "--n-cpu-moe",
        "--no-webui",
        "-sm",
        "--split-mode",
        "--main-gpu",
    }
)


@dataclass(frozen=True)
class _GgufHeaderLayout:
    arch: str | None
    n_layers: int
    head_count: Any
    head_count_kv: Any
    key_length: Any
    value_length: Any
    embedding_length: Any
    full_attention_interval: Any
    sliding_window: Any
    sliding_window_pattern: Any
    has_ssm_meta: bool
    non_layer_bytes: int
    dense_by_layer: dict[int, int]
    moe_by_layer: dict[int, int]
    attn_layers: frozenset[int]
    ssm_only_layers: frozenset[int]


def _pos_int(val: Any) -> int | None:
    return int(val) if isinstance(val, int) and not isinstance(val, bool) and val > 0 else None


def _normalize_gguf_kv(kv_quant: str | None) -> str | None:
    if kv_quant is None:
        return None
    val = str(kv_quant).strip().lower()
    if val not in GGUF_KV_TYPES:
        raise ActuatorRefusal(
            (
                f"GGUF KV-cache quantization accepts {{{', '.join(sorted(GGUF_KV_TYPES))}}}, "
                f"not {kv_quant!r}."
            ),
            code="compat_conflict",
            facts={"runtime": "gguf", "kv_quant": kv_quant},
        )
    return val


def default_llama_cpu_threads() -> int:
    """Choose a contention-safe CPU thread count (``<= 16``) for CPU-offloaded MoE decode."""
    physical = 0
    try:
        cpu_root = Path("/sys/devices/system/cpu")
        if cpu_root.is_dir():
            seen: set[tuple[str, str]] = set()
            for entry in cpu_root.iterdir():
                if (entry.name.startswith("cpu")) and (entry.name[3:].isdigit()):
                    core_p = entry / "topology" / "core_id"
                    if core_p.is_file():
                        pkg_p = entry / "topology" / "physical_package_id"
                        seen.add(
                            (
                                pkg_p.read_text(encoding="utf-8", errors="replace").strip()
                                if pkg_p.is_file()
                                else "0",
                                core_p.read_text(encoding="utf-8", errors="replace").strip(),
                            )
                        )
            physical = len(seen)
    except OSError:
        physical = 0
    if physical <= 0:
        logical = os.cpu_count() or 8
        physical = max(1, logical // 2 if logical >= 4 else logical)
    return min(16, max(1, physical - 1 if physical > 4 else physical))


def _verify_expected_shard_count(shards: tuple[Path, ...], expected: int, *, source: str) -> None:
    from actuator.compress._gguf_contracts import GGUF_SHARD_RE

    if expected <= 1:
        return
    if GGUF_SHARD_RE.match(shards[0].name) is None:
        raise ActuatorRefusal(
            f"Multi-shard GGUF ({source}={expected}) cannot be served from non-numbered filename {shards[0].name!r}. "
            "Pass the logical numbered snapshot shard path (*-00001-of-0000N.gguf).",
            code="incompatible_block",
            facts={"model_file": str(shards[0]), source: expected},
        )
    if len(shards) < expected:
        raise ActuatorRefusal(
            (
                f"Multi-shard GGUF {shards[0].name} resolved only {len(shards)} shard(s), "
                f"fewer than {source}={expected}."
            ),
            code="incompatible_block",
            facts={"model_file": str(shards[0]), "resolved_shards": len(shards), source: expected},
        )


def resolve_complete_gguf_shards(
    model_file: str | Path,
    *,
    manifest_paths: Sequence[str | Path] = (),
    check_header: bool = True,
) -> tuple[Path, ...]:
    """Resolve ``model_file`` to a verified complete tuple of logical GGUF shard paths."""
    from actuator.compress._gguf_contracts import GGUF_SHARD_RE
    from actuator.compress._gguf_io import kv_get, read_gguf_header

    raw_path = Path(os.path.abspath(os.path.expanduser(str(model_file))))
    shards: tuple[Path, ...] | None = None
    if raw_path.is_dir():
        ggufs = sorted(p for p in raw_path.iterdir() if p.is_file() and p.suffix.lower() == ".gguf")
        if not ggufs:
            raise ActuatorRefusal(
                f"Base GGUF model not found at {raw_path}.",
                code="incompatible_block",
                facts={"model_file": str(raw_path)},
            )
        numbered = [p for p in ggufs if GGUF_SHARD_RE.match(p.name) is not None]
        if numbered:
            raw_path = numbered[0]
        else:
            shards = tuple(ggufs)

    if shards is None:
        match = GGUF_SHARD_RE.match(raw_path.name)
        if match is not None:
            total = int(match.group("total"))
            prefix = match.group("prefix")
            width = len(match.group("index"))
            if total <= 0:
                raise ActuatorRefusal(
                    (
                        f"Malformed multi-shard GGUF filename {raw_path.name!r} (total shards="
                        f"{total})."
                    ),
                    code="incompatible_block",
                    facts={"model_file": str(raw_path)},
                )
            expected = [
                raw_path.parent / f"{prefix}-{i:0{width}d}-of-{total:0{width}d}.gguf"
                for i in range(1, total + 1)
            ]
            missing = [p.name for p in expected if not p.is_file()]
            if missing:
                raise ActuatorRefusal(
                    (
                        f"Multi-shard GGUF {raw_path.name} is incomplete: missing shard(s) "
                        f"{', '.join(missing)} in {raw_path.parent}."
                    ),
                    code="incompatible_block",
                    facts={
                        "model_file": str(raw_path),
                        "expected_shards": total,
                        "missing_shards": missing,
                    },
                )
            shards = tuple(expected)
        elif raw_path.is_file():
            shards = (raw_path,)
        else:
            raise ActuatorRefusal(
                f"Base GGUF model not found at {raw_path}.",
                code="incompatible_block",
                facts={"model_file": str(raw_path)},
            )

    _verify_expected_shard_count(shards, len(manifest_paths), source="manifest_shards")
    if check_header:
        split_count = _pos_int(kv_get(read_gguf_header(shards[0]), "split.count"))
        if split_count is not None:
            _verify_expected_shard_count(shards, split_count, source="split_count")
    return shards


def _scan_gguf_header_layout(shards: Sequence[Path]) -> _GgufHeaderLayout:
    from actuator.compress._gguf_io import kv_get, read_gguf_header

    arch = None
    block_count = None
    has_ssm_meta = False
    non_layer_bytes = 0
    meta: dict[str, Any] = {
        k: None
        for k in (
            "head_count",
            "head_count_kv",
            "key_length",
            "value_length",
            "embedding_length",
            "full_attention_interval",
            "sliding_window",
            "sliding_window_pattern",
        )
    }
    dense_by_layer: dict[int, int] = {}
    moe_by_layer: dict[int, int] = {}
    attn_layers: set[int] = set()
    ssm_layers: set[int] = set()
    mtp_layers: set[int] = set()
    seen_tensors: set[str] = set()

    for shard in shards:
        hdr = read_gguf_header(shard)
        if arch is None:
            raw_arch = kv_get(hdr, "general.architecture")
            if (isinstance(raw_arch, str)) and (raw_arch.strip()):
                arch = raw_arch.strip()
        if arch is not None:
            block_count = (
                block_count
                if block_count is not None
                else _pos_int(kv_get(hdr, f"{arch}.block_count"))
            )
            for field_name, suffix in (
                ("head_count", "attention.head_count"),
                ("head_count_kv", "attention.head_count_kv"),
                ("key_length", "attention.key_length"),
                ("value_length", "attention.value_length"),
                ("embedding_length", "embedding_length"),
                ("full_attention_interval", "full_attention_interval"),
                ("sliding_window", "attention.sliding_window"),
                ("sliding_window_pattern", "attention.sliding_window_pattern"),
            ):
                if meta[field_name] is None:
                    meta[field_name] = kv_get(hdr, f"{arch}.{suffix}")
            if not has_ssm_meta:
                has_ssm_meta = any(
                    kv_get(hdr, f"{arch}.ssm.{s}") is not None
                    for s in (
                        "inner_size",
                        "state_size",
                        "conv_kernel",
                        "group_count",
                        "time_step_rank",
                    )
                )
        for tinfo in hdr.tensors:
            if tinfo.name in seen_tensors or any(
                tok in tinfo.name.lower() for tok in _CPU_FROZEN_TABLE_TOKENS
            ):
                seen_tensors.add(tinfo.name)
                continue
            seen_tensors.add(tinfo.name)
            m = _BLK_LAYER_RE.match(tinfo.name)
            if m is None:
                non_layer_bytes += int(tinfo.nbytes)
                continue
            lidx = int(m.group(1))
            rest = m.group(2)
            if "nextn." in rest:
                mtp_layers.add(lidx)
                continue
            if _ATTN_KV_TENSOR_RE.search(rest):
                attn_layers.add(lidx)
            elif _SSM_RECURRENT_TENSOR_RE.search(rest):
                ssm_layers.add(lidx)
            bucket = moe_by_layer if _MOE_TENSOR_RE.search(rest) else dense_by_layer
            bucket[lidx] = bucket.get(lidx, 0) + int(tinfo.nbytes)

    for mtp_idx in mtp_layers:
        dense_by_layer.pop(mtp_idx, None)
        moe_by_layer.pop(mtp_idx, None)
        attn_layers.discard(mtp_idx)
        ssm_layers.discard(mtp_idx)

    all_ids = sorted(set(dense_by_layer) | set(moe_by_layer))
    n_layers = block_count if block_count is not None else ((max(all_ids) + 1) if all_ids else 0)
    return _GgufHeaderLayout(
        arch=arch,
        n_layers=n_layers,
        has_ssm_meta=has_ssm_meta,
        non_layer_bytes=non_layer_bytes,
        dense_by_layer=dense_by_layer,
        moe_by_layer=moe_by_layer,
        attn_layers=frozenset(attn_layers),
        ssm_only_layers=frozenset(ssm_layers - attn_layers),
        **meta,
    )


def _int_at(val: Any, idx: int, default: int) -> int:
    if isinstance(val, (list, tuple)):
        if 0 <= idx < len(val) and isinstance(val[idx], int) and not isinstance(val[idx], bool):
            return int(val[idx])
        pos = [int(x) for x in val if isinstance(x, int) and not isinstance(x, bool) and x > 0]
        return max(pos) if pos else default
    return int(val) if isinstance(val, int) and not isinstance(val, bool) else default


def _estimate_gguf_kv_cache_bytes_by_layer(
    layout: _GgufHeaderLayout, *, context: int, parallel: int, kv_quant: str | None
) -> dict[int, int]:
    """Estimate per-layer KV cache bytes excluding SSM/recurrent layers and capping sliding windows."""
    if layout.n_layers <= 0:
        return {}
    elem_bytes = _GGUF_KV_BYTES_PER_ELEM.get(_normalize_gguf_kv(kv_quant) or "f16", 2.0)
    eff_ctx = max(1, int(context))
    eff_par = max(1, int(parallel))
    eff_layers = layout.n_layers
    embd = _pos_int(layout.embedding_length) or 0
    full_int = val if (val := _pos_int(layout.full_attention_interval)) and val > 1 else None
    swp = layout.sliding_window_pattern
    sw_mask = (
        tuple(bool(x) for x in swp[:eff_layers])
        if isinstance(swp, (list, tuple))
        and len(swp) >= eff_layers
        and all(isinstance(x, bool) for x in swp[:eff_layers])
        else None
    )
    sw_stride = val if (val := _pos_int(swp)) and val > 1 else None
    has_kv_list = isinstance(layout.head_count_kv, (list, tuple)) and bool(layout.head_count_kv)
    has_hybrid_kv = has_kv_list and any(
        isinstance(x, int) and not isinstance(x, bool) and x <= 0 for x in layout.head_count_kv
    )
    has_sw_list = isinstance(layout.sliding_window, (list, tuple)) and bool(layout.sliding_window)
    scalar_sw = _pos_int(layout.sliding_window)

    kv_by_layer: dict[int, int] = {}
    for lidx in range(eff_layers):
        h_kv = _int_at(layout.head_count_kv, lidx, 0)
        if (
            (has_kv_list and h_kv <= 0)
            or (lidx in layout.ssm_only_layers and lidx not in layout.attn_layers)
            or (
                not has_kv_list
                and full_int is not None
                and lidx not in layout.attn_layers
                and (layout.has_ssm_meta or (scalar_sw is None and not has_sw_list))
                and ((lidx + 1) % full_int != 0)
            )
        ):
            kv_by_layer[lidx] = 0
            continue
        hc = _int_at(layout.head_count, lidx, 0)
        default_hd = (embd // hc) if (embd > 0 and hc > 0) else 128
        key_len = _int_at(layout.key_length, lidx, default_hd) or default_hd
        val_len = _int_at(layout.value_length, lidx, key_len) or key_len
        kv_elems = (
            (h_kv * (key_len + val_len))
            if h_kv > 0
            else (
                (hc * (key_len + val_len))
                if (embd > 0 and hc > 0)
                else (2 * embd if embd > 0 else 2048)
            )
        )

        layer_ctx = eff_ctx
        if has_sw_list and 0 <= lidx < len(layout.sliding_window):
            lsw = _pos_int(layout.sliding_window[lidx])
            if lsw is not None:
                layer_ctx = min(eff_ctx, lsw)
        elif scalar_sw is not None and (
            (sw_mask is not None and sw_mask[lidx])
            or (sw_stride is not None and (lidx + 1) % sw_stride != 0)
            or (
                swp is None
                and full_int is not None
                and not (layout.has_ssm_meta or layout.ssm_only_layers or has_hybrid_kv)
                and (lidx + 1) % full_int != 0
            )
        ):
            layer_ctx = min(eff_ctx, scalar_sw)
        kv_by_layer[lidx] = math.ceil(layer_ctx * eff_par * kv_elems * elem_bytes)
    return kv_by_layer


def _fit_trailing_layers(
    layer_sizes: Mapping[int, int],
    kv_by_layer: Mapping[int, int],
    *,
    n_layers: int,
    non_layer_bytes: int,
    gpu_budget: int,
) -> tuple[int, int, int]:
    if gpu_budget < non_layer_bytes:
        return 0, 0, 0
    avail = gpu_budget - non_layer_bytes
    acc_w = 0
    acc_kv = 0
    fit = 0
    for lidx in range(n_layers - 1, -1, -1):
        lw = layer_sizes.get(lidx, 0)
        lkv = kv_by_layer.get(lidx, 0)
        if acc_w + acc_kv + lw + lkv <= avail:
            acc_w = acc_w + lw
            acc_kv = acc_kv + lkv
            fit = fit + 1
        else:
            break
    return (fit, non_layer_bytes + acc_w, acc_kv) if fit > 0 else (0, 0, 0)


def _select_llama_offload_flags(
    layout: _GgufHeaderLayout,
    kv_by_layer: Mapping[int, int],
    *,
    cpu_moe: int | bool | None,
    has_budget: bool,
    gpu_budget: int,
    supported: frozenset[str],
    server_bin: Path | None,
) -> tuple[list[str], int | bool | None, int, int, int, bool]:
    total_dense = sum(layout.dense_by_layer.values())
    total_moe = sum(layout.moe_by_layer.values())
    all_kv = sum(kv_by_layer.values())
    n_layers = layout.n_layers
    base_dense = layout.non_layer_bytes + total_dense
    total_w = layout.non_layer_bytes + total_dense + total_moe
    is_moe = total_moe > 0

    if isinstance(cpu_moe, bool):
        if cpu_moe and is_moe:
            if "--cpu-moe" not in supported:
                raise ActuatorRefusal(
                    (
                        f"llama-server ({server_bin}) does not support --cpu-moe required for "
                        "cpu_moe=True."
                    ),
                    code="incompatible_block",
                )
            if not has_budget or base_dense + all_kv <= gpu_budget:
                return ["--cpu-moe", "-ngl", "999"], True, 999, base_dense, all_kv, True
            ngl, gw, gkv = _fit_trailing_layers(
                layout.dense_by_layer,
                kv_by_layer,
                n_layers=n_layers,
                non_layer_bytes=layout.non_layer_bytes,
                gpu_budget=gpu_budget,
            )
            return ["--cpu-moe", "-ngl", str(ngl)], True, ngl, gw, gkv, True
        if has_budget and total_w + all_kv > gpu_budget:
            raise ActuatorRefusal(
                (
                    "Insufficient GPU VRAM: cpu_moe=False requires "
                    f"{(total_w + all_kv) / _GIB:.2f} GiB > {gpu_budget / _GIB:.2f} GiB."
                ),
                code="oom",
                facts={
                    "total_weight_gib": round(total_w / _GIB, 3),
                    "kv_est_gib": round(all_kv / _GIB, 3),
                    "gpu_total_budget_gib": round(gpu_budget / _GIB, 3),
                },
            )
        return ["-ngl", "999"], None, 999, total_w, all_kv, False

    if isinstance(cpu_moe, int) and cpu_moe > 0 and is_moe:
        n_off = min(n_layers, int(cpu_moe))
        if n_off >= n_layers:
            if "--cpu-moe" not in supported:
                raise ActuatorRefusal(
                    (
                        f"llama-server ({server_bin}) does not support --cpu-moe required for "
                        f"cpu_moe={cpu_moe}."
                    ),
                    code="incompatible_block",
                )
            ngl, gw, gkv = (
                _fit_trailing_layers(
                    layout.dense_by_layer,
                    kv_by_layer,
                    n_layers=n_layers,
                    non_layer_bytes=layout.non_layer_bytes,
                    gpu_budget=gpu_budget,
                )
                if (has_budget and base_dense + all_kv > gpu_budget)
                else (999, base_dense, all_kv)
            )
            return ["--cpu-moe", "-ngl", str(ngl)], n_off, ngl, gw, gkv, True
        if "--n-cpu-moe" not in supported:
            raise ActuatorRefusal(
                (
                    f"llama-server ({server_bin}) does not support --n-cpu-moe required for "
                    f"cpu_moe={cpu_moe}."
                ),
                code="incompatible_block",
            )
        gw = base_dense + sum(layout.moe_by_layer.get(i, 0) for i in range(n_off, n_layers))
        if has_budget and gw + all_kv > gpu_budget:
            raise ActuatorRefusal(
                (
                    f"Insufficient GPU VRAM: cpu_moe={cpu_moe} requires "
                    f"{(gw + all_kv) / _GIB:.2f} GiB > {gpu_budget / _GIB:.2f} GiB."
                ),
                code="oom",
                facts={
                    "cpu_moe": cpu_moe,
                    "est_gpu_weight_gib": round(gw / _GIB, 3),
                    "kv_est_gib": round(all_kv / _GIB, 3),
                    "gpu_total_budget_gib": round(gpu_budget / _GIB, 3),
                },
            )
        return ["--n-cpu-moe", str(n_off), "-ngl", "999"], n_off, 999, gw, all_kv, True

    if not has_budget or total_w + all_kv <= gpu_budget:
        return ["-ngl", "999"], None, 999, total_w, all_kv, False

    if is_moe and "--cpu-moe" in supported:
        if base_dense + all_kv <= gpu_budget:
            rem = gpu_budget - base_dense - all_kv
            gpu_moe_layers = 0
            gpu_moe_bytes = 0
            for lidx in range(n_layers - 1, -1, -1):
                mb = layout.moe_by_layer.get(lidx, 0)
                if gpu_moe_bytes + mb <= rem:
                    gpu_moe_bytes = gpu_moe_bytes + mb
                    gpu_moe_layers = gpu_moe_layers + 1
                else:
                    break
            n_cpu = max(0, n_layers - gpu_moe_layers)
            if n_cpu >= n_layers or "--n-cpu-moe" not in supported:
                return ["--cpu-moe", "-ngl", "999"], True, 999, base_dense, all_kv, True
            return (
                (["-ngl", "999"], 0, 999, total_w, all_kv, False)
                if n_cpu == 0
                else (
                    ["--n-cpu-moe", str(n_cpu), "-ngl", "999"],
                    n_cpu,
                    999,
                    base_dense + gpu_moe_bytes,
                    all_kv,
                    True,
                )
            )
        ngl, gw, gkv = _fit_trailing_layers(
            layout.dense_by_layer,
            kv_by_layer,
            n_layers=n_layers,
            non_layer_bytes=layout.non_layer_bytes,
            gpu_budget=gpu_budget,
        )
        return ["--cpu-moe", "-ngl", str(ngl)], True, ngl, gw, gkv, True

    combined = {
        i: layout.dense_by_layer.get(i, 0) + layout.moe_by_layer.get(i, 0) for i in range(n_layers)
    }
    ngl, gw, gkv = _fit_trailing_layers(
        combined,
        kv_by_layer,
        n_layers=n_layers,
        non_layer_bytes=layout.non_layer_bytes,
        gpu_budget=gpu_budget,
    )
    return ["-ngl", str(ngl)], None, ngl, gw, gkv, True


def parse_llama_server_completion_logprobs(
    resp: Mapping[str, Any],
) -> tuple[list[int], list[float], str, str]:
    """Strictly parse sampled token IDs and post-sampling log-probabilities from ``llama-server``."""
    raw_tokens = resp.get("tokens")
    if not isinstance(raw_tokens, list):
        raise RuntimeError(
            "llama-server /completion response omitted 'tokens'; refusing to re-encode text."
        )
    token_ids: list[int] = []
    for idx, tid in enumerate(raw_tokens):
        if isinstance(tid, bool) or not isinstance(tid, int):
            raise RuntimeError(
                f"llama-server returned non-integer token ID at index {idx}: {tid!r}."
            )
        token_ids.append(int(tid))

    raw_cprobs = resp.get("completion_probabilities")
    stop_raw = str(resp.get("stop_type") or "").strip().lower()
    finish = (
        "length" if stop_raw == "limit" else ("stop" if stop_raw in ("eos", "word") else stop_raw)
    )
    if not token_ids:
        if not isinstance(raw_cprobs, list) or raw_cprobs:
            raise RuntimeError(
                "llama-server returned missing or non-empty completion_probabilities for 0 tokens."
            )
        raw_content = resp.get("content")
        if raw_content is not None and (not isinstance(raw_content, str) or raw_content):
            raise RuntimeError(
                "llama-server returned non-empty or invalid 'content' for 0 sampled tokens."
            )
        return [], [], "", finish
    if not isinstance(raw_cprobs, list) or len(raw_cprobs) != len(token_ids):
        raise RuntimeError(
            "llama-server completion_probabilities missing or length-mismatched vs sampled tokens."
        )

    logprobs: list[float] = []
    for idx, (tid, entry) in enumerate(zip(token_ids, raw_cprobs, strict=True)):
        if not isinstance(entry, Mapping):
            raise RuntimeError(
                f"llama-server completion_probabilities[{idx}] is not a JSON object: {entry!r}."
            )
        eid = entry.get("id")
        if isinstance(eid, bool) or not isinstance(eid, int) or int(eid) != tid:
            raise RuntimeError(
                (
                    f"llama-server completion_probabilities[{idx}].id ({eid!r}) disagrees "
                    f"with tokens[{idx}] ({tid})."
                )
            )
        if entry.get("prob") is not None:
            rp = entry["prob"]
            if (
                isinstance(rp, bool)
                or not isinstance(rp, (int, float))
                or not math.isfinite(float(rp))
                or float(rp) <= 0.0
                or float(rp) > 1.0 + 1e-5
            ):
                raise RuntimeError(
                    f"llama-server completion_probabilities[{idx}].prob out of (0, 1]: {rp!r}."
                )
            lp = math.log(min(float(rp), 1.0))
        elif entry.get("logprob") is not None:
            rlp = entry["logprob"]
            if (
                isinstance(rlp, bool)
                or not isinstance(rlp, (int, float))
                or not math.isfinite(float(rlp))
                or float(rlp) > 1e-5
            ):
                raise RuntimeError(
                    f"llama-server completion_probabilities[{idx}].logprob invalid: {rlp!r}."
                )
            lp = min(0.0, float(rlp))
        else:
            raise RuntimeError(
                f"llama-server completion_probabilities[{idx}] missing sampled 'prob'/'logprob'."
            )
        if not math.isfinite(lp):
            raise RuntimeError(f"llama-server produced non-finite logprob at index {idx}: {lp!r}.")
        logprobs.append(lp)
    return token_ids, logprobs, str(resp.get("content") or ""), finish
