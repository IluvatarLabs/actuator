"""Frozen-Backbone QSAIndexer Per-Layer KL Attention-Mass Distillation for 4M Qwen4-35B-A3B.

Implements literature-backed native 4M context recovery for Qwen4's Query-Sparse Attention
indexer (`Qwen4MoeTextQSAIndexer`) combining:
  - Dense Warm-up KL Distillation (`arXiv:2512.02556`, Eq. 2): freeze 100% of the 35B
    backbone (GDN, MoE, MLP, embed, lm_head, PLE/Engram, and QSA Q/K/V/O projections), run
    exact dense causal attention on the frozen backbone under `torch.no_grad()`, and align each
    of the 10 `QSAIndexer` modules to its layer's true dense attention mass via per-layer KL
    divergence.
  - Uncorrupted Native-1x Teacher -> YaRN-4x PoSE Student Distillation (CRITICAL):
    The frozen backbone & teacher dense attention `P_teacher = softmax(Q_main @ K_main.T / sqrt(d))`
    ALWAYS run at **unstretched native `1x` positions (`0 .. S-1 <= 1M`)** by default — where Qwen4
    scores 100% on 3-hop chains — so we NEVER distill an already-degraded 4M teacher. Only the
    student `QSAIndexer` receives `YaRN 4x` RoPE evaluated at `PoSE`-shifted real-prose positions
    spanning `0 .. 4,194,304` (mixed with 30-40% `ShortMix` `<=1M` windows).
  - Background ReLU Noise Suppression & Hard-Negative Margin (`Context Competition`,
    `arXiv:2611.04169`): at `3.85M`, `QSAIndexer` scores ~962,500 blocks competing for top-1024
    (`0.1%`). Because `QSAIndexer` uses unnormalized `sum(ReLU(q · k))`, vanilla KL over `64K`
    can drop while positive background RoPE noise still floods top-1024 at `3.85M`. An explicit
    background-suppression + negative-margin auxiliary loss (`--bg-margin-weight`, default `0.1`)
    suppresses positive `ReLU` scores on the bottom-90% teacher-mass / distractor blocks and
    enforces a clean score margin between top teacher blocks and the hardest background distractors.
  - Configurable `QSAIndexer` `mscale` (`--indexer-mscale` / `--yarn-attention-factor`): accounts
    for Qwen4's 50%-RoPE (`rotary_dim=64 / index_head_dim=128`) vs main attention's 25%-RoPE
    (`rotary_dim=64 / head_dim=256`) `mscale^2` asymmetry while matching exact vLLM serving config.

Key systems & mathematical invariants (verified against HF `modeling_qwen4_moe.py` & vLLM
`vllm/models/qwen4_exp/nvidia/qsa_indexer.py`):
  1. Single-GPU or 2x 24 GB memory architecture: PLE/Engram `ngram_embedding` on CPU
     (`build_ple_cpu_load_kwargs` / `ensure_ple_on_cpu`) + frozen 3D MoE experts in 4-bit NF4
     (`quantize_frozen_moe_experts_4bit` or streaming `FastNF4MoEExperts`, ~20.8 GiB weights)
     + `fla-core` GDN.
  2. Streaming per-layer backward (zero `[S, S]` OOM, zero backbone backward):
     Because the 35B backbone is 100% frozen and the 10 `QSAIndexer` modules (`layers.{3,7,...,39}`)
     have disjoint parameters (~13.1M total, ~26.2 MiB BF16), a single `torch.no_grad()` forward
     pass computes each QSA layer's native-1x teacher distribution over `M` stratified queries in
     bounded `query_chunk_size` slices, computes the differentiable `QSAIndexer` scores under YaRN 4x
     PoSE positions with gradient ONLY through `self.indexer`, and calls `.backward()` per layer
     before releasing activations.
  3. Exact `Qwen4MoeTextQSAIndexer` math (`compress_ratio=4`, `index_n_heads=4`,
     `index_kv_heads=1`, `index_head_dim=128`, `rotary_dim=64` partial RoPE + 64 NoPE,
     `k_layernorm(mean(keys))`, group-start RoPE `cos[:, 4g]`/`sin[:, 4g]`,
     `ReLU(q @ k^T).sum(dim=-2) / sqrt(128)`), with PoSE chunk boundaries aligned to
     `compress_ratio=4` so no 4-token compression group ever spans a position jump.
  4. Lossless stock-vLLM export: saves ONLY the 30 `QSAIndexer` tensors (~26.2 MiB safetensors)
     and includes a symlink+shard patcher that updates only the 3 affected safetensors shards
     (`00031..00033`) of a BF16 or FP8 `Qwen4-35B-A3B` snapshot (where `index_qk_proj` is kept
     in BF16 via `modules_to_not_convert`), loading directly in stock vLLM with zero custom serving
     code.
"""

from __future__ import annotations

import argparse
import bisect
import contextlib
import errno
import hashlib
import inspect
import json
import logging
import math
import os
import random
import re
import shutil
import struct
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import torch
import torch.nn.functional as F
from torch import nn

from actuator.adapters.trl.fastpath.moe import (
    build_ple_cpu_load_kwargs,
    ensure_ple_on_cpu,
    patch_chunked_moe_mlp,
)
from actuator.adapters.trl.fastpath.qwen4_qsa import (
    _resolve_rope_fn,
    discover_qsa_attention_modules,
    patch_qwen4_qsa_fastpath,
    unpatch_qwen4_qsa_fastpath,
)
from actuator.adapters.trl.serve_consumer import FastNF4MoEExperts

logger = logging.getLogger("actuator.adapters.trl.qsa_indexer_4m")

_T = TypeVar("_T")

_INDEXER_KEY_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.self_attn\.indexer\.(.+)$")
_SKIP_DIR_FILENAMES: frozenset[str] = frozenset(
    {
        "manifest.json",
        "calib.json",
        "items.json",
        "sources_report.json",
        "sha256sums",
        "val.jsonl",
        "validation.jsonl",
        "test.jsonl",
    }
)


# ---------------------------------------------------------------------------
# Device, Memory Telemetry, Resilient I/O, and Frozen 4-bit MoE Helpers
# ---------------------------------------------------------------------------


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def cuda_memory_snapshot(device: torch.device | str | None = None) -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"cuda_available": False, "peak_gib": 0.0}
    dev = torch.device(device) if device is not None else torch.device(torch.cuda.current_device())
    if dev.type != "cuda":
        return {"cuda_available": False, "peak_gib": 0.0}
    free_b, total_b = torch.cuda.mem_get_info(dev)
    gib = 1024.0**3
    return {
        "cuda_available": True,
        "device": str(dev),
        "device_name": str(torch.cuda.get_device_name(dev)),
        "allocated_gib": round(torch.cuda.memory_allocated(dev) / gib, 3),
        "peak_gib": round(torch.cuda.max_memory_allocated(dev) / gib, 3),
        "reserved_gib": round(torch.cuda.memory_reserved(dev) / gib, 3),
        "free_gib": round(free_b / gib, 3),
        "total_gib": round(total_b / gib, 3),
    }


_TRANSIENT_IO_ERRNOS: frozenset[int] = frozenset(
    {4, 5, 11, 16, 101, 103, 104, 107, 110, 111, 112, 113, 116}
    | {
        val
        for name in (
            "EINTR",
            "EIO",
            "EAGAIN",
            "EBUSY",
            "ENETUNREACH",
            "ECONNABORTED",
            "ECONNRESET",
            "ENOTCONN",
            "ETIMEDOUT",
            "ECONNREFUSED",
            "EHOSTDOWN",
            "EHOSTUNREACH",
            "ESTALE",
        )
        if isinstance((val := getattr(errno, name, None)), int)
    }
)

_TRANSIENT_IO_MSG_HINTS: tuple[str, ...] = (
    "host is down",
    "transport endpoint is not connected",
    "stale file handle",
    "input/output error",
    "os error 112",
    "os error 107",
    "os error 116",
    "os error 5",
    "[errno 112]",
    "[errno 107]",
    "[errno 116]",
    "[errno 5]",
)


def _is_transient_io_error(exc: BaseException) -> bool:
    """Return True if ``exc`` (or its cause/context chain) is a transient network-FS I/O error."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, OSError):
            if cur.errno in _TRANSIENT_IO_ERRNOS:
                return True
            if cur.errno is None and any(hint in str(cur).lower() for hint in _TRANSIENT_IO_MSG_HINTS):
                return True
        elif any(hint in str(cur).lower() for hint in _TRANSIENT_IO_MSG_HINTS):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _same_path(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return os.path.abspath(str(a)) == os.path.abspath(str(b))


def retry_io_on_transient_error(
    op_name: str,
    fn: Callable[[], _T],
    *,
    max_retries: int = 5,
    base_delay: float = 1.0,
    max_delay: float = 15.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> _T:
    """Retry a filesystem operation with exponential backoff on transient network-FS errors."""
    retries = max(0, int(max_retries))
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            if not _is_transient_io_error(exc) or attempt >= retries:
                raise
            delay = min(float(max_delay), float(base_delay) * (2.0**attempt))
            attempt += 1
            logger.warning(
                "Transient I/O error during %s (retry %d/%d, errno=%s: %s); sleeping %.1fs...",
                op_name,
                attempt,
                retries,
                getattr(exc, "errno", None),
                exc,
                delay,
            )
            sleep_fn(delay)


def write_text_resilient(
    path: Path,
    content: str,
    *,
    local_mirror_path: Path | None = None,
    op_name: str | None = None,
    max_retries: int = 5,
    base_delay: float = 1.0,
    max_delay: float = 15.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    allow_local_fallback: bool = False,
) -> Path:
    """Write a text file (optionally local-first) with transient network-FS retry protection."""
    primary = Path(path)
    local_target: Path | None = None
    if local_mirror_path is not None:
        candidate = Path(local_mirror_path)
        if not _same_path(candidate, primary):
            candidate.parent.mkdir(parents=True, exist_ok=True)
            candidate.write_text(content, encoding="utf-8")
            local_target = candidate

    def _write_primary() -> Path:
        primary.parent.mkdir(parents=True, exist_ok=True)
        primary.write_text(content, encoding="utf-8")
        return primary

    try:
        return retry_io_on_transient_error(
            op_name or f"write:{primary.name}",
            _write_primary,
            max_retries=max_retries,
            base_delay=base_delay,
            max_delay=max_delay,
            sleep_fn=sleep_fn,
        )
    except Exception as exc:
        if local_target is not None and allow_local_fallback and _is_transient_io_error(exc):
            logger.warning(
                "Failed to mirror %s to %s after %d retries (%s); preserved locally at %s.",
                op_name or primary.name,
                primary,
                max_retries,
                exc,
                local_target,
            )
            return local_target
        raise


class ResilientMetricsWriter:
    """Append JSONL metrics durably (local-first when configured) with retry & mirroring."""

    def __init__(
        self,
        output_metrics_path: Path,
        *,
        local_log_dir: Path | None = None,
        max_retries: int = 5,
        base_delay: float = 1.0,
        max_delay: float = 15.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.output_metrics_path = Path(output_metrics_path)
        self.max_retries = max(0, int(max_retries))
        self.base_delay = float(base_delay)
        self.max_delay = float(max_delay)
        self.sleep_fn = sleep_fn
        self._pending_mirror_lines: list[str] = []

        local_candidate = Path(local_log_dir) / "metrics.jsonl" if local_log_dir is not None else None
        if local_candidate is not None and not _same_path(local_candidate, self.output_metrics_path):
            local_candidate.parent.mkdir(parents=True, exist_ok=True)
            self.local_metrics_path: Path | None = local_candidate
        else:
            self.local_metrics_path = None

    @property
    def pending_mirror_count(self) -> int:
        return len(self._pending_mirror_lines)

    def _append_lines(self, target_path: Path, lines: Sequence[str]) -> None:
        payload = "".join(lines)

        def _do_append() -> None:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with target_path.open("a", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()

        retry_io_on_transient_error(
            f"append:{target_path.name}",
            _do_append,
            max_retries=self.max_retries,
            base_delay=self.base_delay,
            max_delay=self.max_delay,
            sleep_fn=self.sleep_fn,
        )

    def append(self, record: Mapping[str, Any]) -> bool:
        """Append one JSONL record. Returns True iff mirrored to ``output_metrics_path``."""
        line = json.dumps(record) + "\n"
        if self.local_metrics_path is not None:
            self.local_metrics_path.parent.mkdir(parents=True, exist_ok=True)
            with self.local_metrics_path.open("a", encoding="utf-8") as lfh:
                lfh.write(line)
                lfh.flush()
            self._pending_mirror_lines.append(line)
            return self.flush_mirror()

        self._append_lines(self.output_metrics_path, (line,))
        return True

    def flush_mirror(self) -> bool:
        """Mirror any queued local lines to ``output_metrics_path`` with retry protection."""
        if not self._pending_mirror_lines:
            return True
        try:
            self._append_lines(self.output_metrics_path, self._pending_mirror_lines)
        except Exception as exc:
            if not _is_transient_io_error(exc):
                raise
            logger.warning(
                "Could not mirror %d metrics line(s) to %s after %d retries (%s); "
                "records remain safely persisted in %s and will retry on subsequent steps.",
                len(self._pending_mirror_lines),
                self.output_metrics_path,
                self.max_retries,
                exc,
                self.local_metrics_path,
            )
            return False
        self._pending_mirror_lines.clear()
        return True


def quantize_frozen_moe_experts_4bit(model: nn.Module) -> int:
    """Hold frozen stacked 3D MoE expert weights in 4-bit NF4 via bitsandbytes parametrization."""
    try:
        from bitsandbytes.nn.parametrize import replace_parameter_4bit
    except ImportError as exc:
        raise RuntimeError(
            "--experts-in-4bit requires `bitsandbytes` in the environment (or pass --no-experts-in-4bit)."
        ) from exc

    converted = 0
    for mod_name, mod in list(model.named_modules()):
        if "expert" not in mod_name.lower():
            continue
        if "parametrizations" in mod_name.split(".") or hasattr(mod, "parametrizations"):
            continue
        for p_name, param in list(mod.named_parameters(recurse=False)):
            if param.ndim >= 3 and param.is_cuda and not param.requires_grad:
                replace_parameter_4bit(
                    mod,
                    p_name,
                    compress_statistics=True,
                    quant_type="nf4",
                )
                converted += 1
    if converted and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return converted


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class IndexerDistillConfig:
    """Full configuration for Frozen-Backbone QSAIndexer 4M KL Distillation."""

    # Model & hardware placement
    model: str = "Qwen/Qwen4-35B-A3B"
    output_dir: Path = Path("qsa_indexer_4m_out")
    local_log_dir: Path | None = None
    device: str = "auto"
    split_layer: int | None = None
    experts_in_4bit: bool = True
    moe_chunk_size: int = 16384
    max_gpu_memory_gib: int | None = None
    trust_remote_code: bool = False
    init_indexer: Path | None = None
    indexer_fp32_weights: bool = True

    # Student YaRN / smooth-NTK 4M RoPE configuration (teacher ALWAYS runs native 1x by default!)
    rope_type: str = "yarn"  # "yarn" | "default" (use "default" + student_rope_theta for smooth NTK!)
    max_target_pos: int = 4_194_304
    original_max_position_embeddings: int = 1_048_576
    yarn_factor: float = 4.0
    yarn_beta_fast: float = 32.0
    yarn_beta_slow: float = 1.0
    # Optional student-only rope_theta override for smooth-NTK scaling (e.g. 41829366.0 = 1e7 * 4^(64/62)
    # with rope_type="default" & indexer_mscale=1.0). Teacher stays on native 1x rope_theta (10_000_000).
    student_rope_theta: float | None = None
    # Configurable QSAIndexer mscale (`attention_factor` on cos/sin) to account for QSAIndexer's
    # 50%-RoPE (64/128) vs main attention's 25%-RoPE (64/256) mscale^2 asymmetry.
    # None -> stock HF/vLLM YaRN default `0.1 * ln(factor) + 1.0` (~1.1386 at 4x), or 1.0 for default/NTK.
    indexer_mscale: float | None = None
    # Optional indexer_budget override (e.g. 8192) written to patched snapshot config.json when requested.
    export_indexer_budget: int | None = None

    # Real-prose corpus & PoSE / ShortMix schedule
    data_paths: tuple[Path, ...] = field(default_factory=tuple)
    seq_len: int = 32_768
    position_mode: str = "pose"  # "pose" | "contiguous"
    short_mix_ratio: float = 0.35
    pose_num_chunks: int = 6
    pose_anchor_tokens: int = 1024
    pose_min_span: int = 1_048_576
    pose_short_max_pos: int = 1_048_576
    compress_ratio: int = 4
    hard_distractor_mix_prob: float = 0.35

    # Distillation objective (dense warm-up KL distillation + Context-Competition bg ReLU suppression)
    backbone_attn_mode: str = "dense_sdpa"  # "dense_sdpa" | "sparse_qsa"
    # MANDATORY DEFAULT: "native_unshifted" computes teacher dense attention at unstretched 1x
    # positions (0..S-1 <= 1M, zero 4M teacher corruption!) and applies YaRN 4x PoSE 0..4M ONLY
    # to the student QSAIndexer. "same" is retained solely as an explicit ablation toggle.
    teacher_rope_mode: str = "native_unshifted"  # "native_unshifted" | "same"
    qsa_indexer_chunk_size: int = 1024  # only used when backbone_attn_mode == "sparse_qsa"
    num_sampled_queries: int = 512
    query_chunk_size: int = 128
    tail_query_fraction: float = 0.40
    priority_query_fraction: float = 0.20
    teacher_head_agg: str = "mean"  # "mean" | "max" | "mean_max"
    student_temperature: float = 1.0
    teacher_temperature: float = 1.0
    student_relu_leak: float = 0.0
    # Optional blend weight onto known causal evidence spans when provided by multi-doc QA rows.
    evidence_boost_alpha: float = 0.0

    # Background ReLU Noise Suppression + Hard-Negative Margin (Context Competition, arXiv:2611.04169)
    bg_margin_weight: float = 0.1
    bg_quantile: float = 0.90  # bottom 90% teacher-mass blocks treated as background distractors
    bg_score_floor: float = 0.0  # penalize positive ReLU background scores above this ceiling
    bg_margin: float = 1.0  # target score gap: pos_score - hard_bg_score >= bg_margin
    bg_margin_hinge_ratio: float = 0.5  # blend: bg_suppress + bg_margin_hinge_ratio * hinge_margin
    bg_top_pos: int = 32  # top-P teacher blocks treated as positives
    bg_hard_neg: int = 64  # top-N highest-scoring background blocks penalized for extreme-value tail
    recall_k: int = 512

    # Optimization & checkpointing
    steps: int = 400
    start_step: int = 0
    grad_accum: int = 4
    lr: float = 1e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 20
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    save_every: int = 50
    log_every: int = 1
    seed: int = 42

    # Optional automatic stock-vLLM snapshot patching on completion
    patch_snapshot_src: Path | None = None
    patch_snapshot_dst: Path | None = None
    write_rope_to_config: bool = False


def _git_sha() -> str:
    env_sha = (os.environ.get("ACTUATOR_GIT_SHA") or "").strip()
    if env_sha:
        return env_sha
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(Path(__file__).resolve().parent),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5.0,
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


# ---------------------------------------------------------------------------
# YaRN 4M RoPE Configuration & Standalone Rotary Embedding
# ---------------------------------------------------------------------------


def yarn_default_mscale(factor: float, mscale: float = 1.0) -> float:
    """Standard YaRN attention_factor (`0.1 * mscale * ln(factor) + 1.0`)."""
    if factor <= 1.0:
        return 1.0
    return float(0.1 * mscale * math.log(factor) + 1.0)


def compute_yarn_inv_freq(
    *,
    rotary_dim: int,
    base: float = 10_000_000.0,
    factor: float = 4.0,
    original_max_position_embeddings: int = 1_048_576,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    attention_factor: float | None = None,
    truncate: bool = True,
    rope_type: str = "yarn",
) -> tuple[torch.Tensor, float]:
    """Exact match to Hugging Face `transformers.modeling_rope_utils._compute_yarn_parameters`."""
    if rotary_dim <= 0 or rotary_dim % 2 != 0:
        raise ValueError(f"rotary_dim must be a positive even integer, got {rotary_dim}")
    half = rotary_dim // 2
    pos_freqs = float(base) ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / float(rotary_dim))
    inv_freq_extrap = 1.0 / pos_freqs

    if rope_type == "default" or factor <= 1.0:
        return inv_freq_extrap, float(attention_factor) if attention_factor is not None else 1.0
    if rope_type != "yarn":
        raise ValueError(f"Unsupported rope_type: {rope_type!r} (expected 'yarn' or 'default')")

    def _find_dim(num_rotations: float) -> float:
        return (
            float(rotary_dim)
            * math.log(float(original_max_position_embeddings) / (float(num_rotations) * 2.0 * math.pi))
            / (2.0 * math.log(float(base)))
        )

    low_f = _find_dim(beta_fast)
    high_f = _find_dim(beta_slow)
    if truncate:
        low_v: float = float(math.floor(low_f))
        high_v: float = float(math.ceil(high_f))
    else:
        low_v, high_v = low_f, high_f
    low_v = max(low_v, 0.0)
    high_v = min(high_v, float(rotary_dim - 1))
    if low_v == high_v:
        high_v += 0.001

    ramp = torch.clamp((torch.arange(half, dtype=torch.float32) - low_v) / (high_v - low_v), 0.0, 1.0)
    extrap_factor = 1.0 - ramp
    inv_freq_interp = 1.0 / (float(factor) * pos_freqs)
    inv_freq = inv_freq_interp * (1.0 - extrap_factor) + inv_freq_extrap * extrap_factor

    attn_scale = (
        float(attention_factor)
        if attention_factor is not None
        else yarn_default_mscale(float(factor))
    )
    return inv_freq, attn_scale


def build_yarn_rope_parameters(
    existing: Mapping[str, Any] | None,
    *,
    rope_type: str = "yarn",
    factor: float = 4.0,
    original_max_position_embeddings: int = 1_048_576,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    attention_factor: float | None = None,
    rope_theta: float | None = None,
) -> dict[str, Any]:
    """Construct HF `text_config.rope_parameters` dict preserving partial_rotary_factor/mrope fields."""
    rp: dict[str, Any] = dict(existing or {})
    if rope_theta is not None:
        theta_f = float(rope_theta)
        rp["rope_theta"] = int(theta_f) if theta_f.is_integer() else theta_f
    else:
        rp.setdefault("rope_theta", 10_000_000.0)
    rp.setdefault("partial_rotary_factor", 0.25)
    rp["rope_type"] = str(rope_type)
    if rope_type == "yarn":
        rp["factor"] = float(factor)
        rp["original_max_position_embeddings"] = int(original_max_position_embeddings)
        rp["beta_fast"] = float(beta_fast)
        rp["beta_slow"] = float(beta_slow)
        if attention_factor is not None:
            rp["attention_factor"] = float(attention_factor)
        else:
            rp.pop("attention_factor", None)
    else:
        for k in ("factor", "beta_fast", "beta_slow", "attention_factor", "mscale", "mscale_all_dim"):
            rp.pop(k, None)
    return rp


def configure_native_rope_on_config(config: Any) -> dict[str, Any]:
    """Ensure the frozen backbone config uses unstretched native `1x` RoPE for the teacher."""
    text_cfg = getattr(config, "text_config", config)
    existing_rp = getattr(text_cfg, "rope_parameters", None)
    if existing_rp is None:
        existing_rp = {
            "rope_theta": float(getattr(text_cfg, "rope_theta", 10_000_000.0)),
            "partial_rotary_factor": float(getattr(text_cfg, "partial_rotary_factor", 0.25)),
        }
    native_rp = build_yarn_rope_parameters(existing_rp, rope_type="default")
    text_cfg.rope_parameters = native_rp
    return native_rp


def configure_yarn_rope_on_config(config: Any, cfg: IndexerDistillConfig) -> dict[str, Any]:
    """Apply YaRN 4M RoPE settings to a HF model config in-place (handling `text_config`)."""
    text_cfg = getattr(config, "text_config", config)
    text_cfg.max_position_embeddings = max(
        int(getattr(text_cfg, "max_position_embeddings", 0) or 0),
        int(cfg.max_target_pos),
    )
    existing_rp = getattr(text_cfg, "rope_parameters", None)
    if existing_rp is None:
        existing_rp = {
            "rope_theta": float(getattr(text_cfg, "rope_theta", 10_000_000.0)),
            "partial_rotary_factor": float(getattr(text_cfg, "partial_rotary_factor", 0.25)),
        }
    new_rp = build_yarn_rope_parameters(
        existing_rp,
        rope_type=cfg.rope_type,
        factor=cfg.yarn_factor,
        original_max_position_embeddings=cfg.original_max_position_embeddings,
        beta_fast=cfg.yarn_beta_fast,
        beta_slow=cfg.yarn_beta_slow,
        attention_factor=cfg.indexer_mscale,
        rope_theta=cfg.student_rope_theta,
    )
    text_cfg.rope_parameters = new_rp
    return new_rp


class StandaloneRotaryEmbedding(nn.Module):
    """Lightweight exact 1D/text rotary embedding matching `Qwen4MoeTextRotaryEmbedding` & vLLM."""

    def __init__(
        self,
        *,
        rotary_dim: int,
        base: float = 10_000_000.0,
        rope_type: str = "yarn",
        factor: float = 4.0,
        original_max_position_embeddings: int = 1_048_576,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
        attention_factor: float | None = None,
    ) -> None:
        super().__init__()
        inv_freq, attn_scale = compute_yarn_inv_freq(
            rotary_dim=rotary_dim,
            base=base,
            factor=factor,
            original_max_position_embeddings=original_max_position_embeddings,
            beta_fast=beta_fast,
            beta_slow=beta_slow,
            attention_factor=attention_factor,
            rope_type=rope_type,
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.attention_scaling = float(attn_scale)
        self.rotary_dim = int(rotary_dim)
        self.rope_type = str(rope_type)
        self.factor = float(factor)

    @torch.no_grad()
    def forward(
        self,
        position_ids: torch.Tensor,
        *,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(cos, sin)` of shape `[B, S, rotary_dim]` for 1D `[S]` or 2D `[B, S]` positions."""
        pos = position_ids.unsqueeze(0) if position_ids.ndim == 1 else position_ids
        freqs = pos.to(device=self.inv_freq.device, dtype=torch.float32)[..., None] * self.inv_freq[
            None, None, :
        ]
        cos = torch.cos(freqs) * self.attention_scaling
        sin = torch.sin(freqs) * self.attention_scaling
        cos_full = torch.cat((cos, cos), dim=-1).to(dtype=dtype)
        sin_full = torch.cat((sin, sin), dim=-1).to(dtype=dtype)
        return cos_full, sin_full


def build_student_rotary_for_model(
    model: nn.Module,
    cfg: IndexerDistillConfig,
    *,
    device: torch.device,
) -> StandaloneRotaryEmbedding:
    """Build a StandaloneRotaryEmbedding matching the model's `rotary_dim` and `rope_theta`."""
    backbone = resolve_text_backbone(model)
    model_cfg = getattr(model, "config", None)
    text_cfg = getattr(model_cfg, "text_config", model_cfg) if model_cfg is not None else None
    rp = dict(getattr(text_cfg, "rope_parameters", {}) or {}) if text_cfg is not None else {}

    rotary_emb = getattr(backbone, "rotary_emb", None)
    if rotary_emb is not None and hasattr(rotary_emb, "inv_freq"):
        rotary_dim = int(rotary_emb.inv_freq.numel()) * 2
    else:
        head_dim = int(getattr(text_cfg, "head_dim", 256))
        prf = float(rp.get("partial_rotary_factor", getattr(text_cfg, "partial_rotary_factor", 0.25)))
        rotary_dim = int(head_dim * prf)

    model_base_theta = float(
        rp.get(
            "rope_theta",
            getattr(text_cfg, "rope_theta", 10_000_000.0) if text_cfg is not None else 10_000_000.0,
        )
    )
    student_base_theta = (
        float(cfg.student_rope_theta) if cfg.student_rope_theta is not None else model_base_theta
    )
    return StandaloneRotaryEmbedding(
        rotary_dim=rotary_dim,
        base=student_base_theta,
        rope_type=cfg.rope_type,
        factor=cfg.yarn_factor,
        original_max_position_embeddings=cfg.original_max_position_embeddings,
        beta_fast=cfg.yarn_beta_fast,
        beta_slow=cfg.yarn_beta_slow,
        attention_factor=cfg.indexer_mscale,
    ).to(device)


# ---------------------------------------------------------------------------
# PoSE Chunk-Skipped Position Sampling (0 .. 4M) & Stratified Query Sampling
# ---------------------------------------------------------------------------


def sample_pose_position_ids(
    seq_len: int,
    *,
    max_target_pos: int = 4_194_304,
    compress_ratio: int = 4,
    position_mode: str = "pose",
    is_short_mix: bool = False,
    num_chunks: int = 6,
    anchor_tokens: int = 1024,
    min_span: int = 1_048_576,
    short_max_pos: int = 1_048_576,
    tail_keep_tokens: int = 0,
    rng: random.Random | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Sample strictly monotonic, group-aligned `position_ids` spanning `[0, max_target_pos - 1]`.

    Invariants guaranteed:
      1. `pos.shape == (seq_len,)`, `pos.dtype == torch.long`, `pos[0] == 0`.
      2. Strictly increasing: `pos[t + 1] > pos[t]` for all `t` (causality preserved).
      3. Within bounds: `0 <= pos[0]` and `pos[-1] < max_target_pos`.
      4. Group purity: every complete compression group `[g*c .. g*c + c - 1]` sits strictly inside
         one contiguous chunk with contiguous positions `p, p+1, ..., p+c-1` (no jump inside a group).
    """
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    if compress_ratio < 1:
        raise ValueError(f"compress_ratio must be >= 1, got {compress_ratio}")
    if max_target_pos < seq_len:
        raise ValueError(f"max_target_pos ({max_target_pos}) must be >= seq_len ({seq_len})")

    r = rng if rng is not None else random.Random()

    # Pure contiguous native positions (`0 .. seq_len - 1`) for contiguous mode or 70% of ShortMix.
    if position_mode == "contiguous" or (is_short_mix and r.random() < 0.70):
        pos = torch.arange(seq_len, dtype=torch.long)
        return pos, {
            "mode": "contiguous" if position_mode == "contiguous" else "short_mix_native",
            "is_short_mix": bool(is_short_mix or position_mode == "contiguous"),
            "span_max": int(seq_len - 1),
            "num_chunks": 1,
            "chunk_starts": [0],
            "chunk_lengths": [seq_len],
        }
    if position_mode != "pose":
        raise ValueError(f"Unsupported position_mode: {position_mode!r} (expected 'pose' or 'contiguous')")

    total_groups = seq_len // compress_ratio
    rem_tokens = seq_len % compress_ratio
    if total_groups < 2 or max_target_pos == seq_len:
        pos = torch.arange(seq_len, dtype=torch.long)
        return pos, {
            "mode": "contiguous_fallback",
            "is_short_mix": bool(is_short_mix),
            "span_max": int(seq_len - 1),
            "num_chunks": 1,
            "chunk_starts": [0],
            "chunk_lengths": [seq_len],
        }

    # Determine target span end for this example.
    if is_short_mix:
        hi_cap = max(seq_len, min(int(short_max_pos), int(max_target_pos)))
        span_end = r.randint(seq_len, hi_cap)
        mode_tag = "short_mix_pose_le1m"
    else:
        lo_span = max(seq_len, min(int(min_span), int(max_target_pos)))
        hi_span = int(max_target_pos)
        if hi_span <= lo_span:
            span_end = hi_span
        else:
            # Multi-scale curriculum across 1M..4M so 1M, 2M, 3M, and 4M all receive dense coverage.
            u = r.random()
            delta = hi_span - lo_span
            if u < 0.20:
                span_end = r.randint(lo_span, lo_span + max(1, int(delta * 0.35)))
            elif u < 0.50:
                span_end = r.randint(
                    lo_span + int(delta * 0.35),
                    lo_span + max(1, int(delta * 0.75)),
                )
            else:
                span_end = r.randint(lo_span + int(delta * 0.75), hi_span)
        mode_tag = "pose_long"

    k_chunks = max(2, min(int(num_chunks), total_groups))

    # Optional trailing contiguous reservation (keeps Question + Final Answer inside the last chunk).
    tail_keep_groups = 0
    if int(tail_keep_tokens) > 0:
        tail_start_tok = max(0, seq_len - int(tail_keep_tokens))
        tail_start_group = tail_start_tok // compress_ratio
        tail_keep_groups = max(1, total_groups - tail_start_group)

    # Chunk 0 anchored at position 0 (keeps attention sinks intact across the initial anchor length).
    desired_g0 = max(1, int(anchor_tokens) // compress_ratio)
    max_g0 = max(1, total_groups - (k_chunks - 1))
    if tail_keep_groups > 0 and total_groups > tail_keep_groups + (k_chunks - 2):
        max_g0 = min(max_g0, max(1, total_groups - tail_keep_groups - (k_chunks - 2)))
    g0 = min(desired_g0, max_g0)

    remaining_groups = total_groups - g0
    rest_chunks = k_chunks - 1

    group_counts = [g0]
    if rest_chunks == 1:
        group_counts.append(remaining_groups)
    else:
        if remaining_groups <= rest_chunks:
            group_counts.extend([1] * rest_chunks)
        else:
            cut_upper = remaining_groups
            if tail_keep_groups > 0:
                eff_tail_groups = min(tail_keep_groups, remaining_groups - (rest_chunks - 1))
                if eff_tail_groups >= 1:
                    cut_upper = remaining_groups - eff_tail_groups + 1
            cuts = sorted(r.sample(range(1, cut_upper), rest_chunks - 1))
            prev = 0
            for c in cuts:
                group_counts.append(c - prev)
                prev = c
            group_counts.append(remaining_groups - prev)

    chunk_lengths = [g * compress_ratio for g in group_counts]
    chunk_lengths[-1] += rem_tokens
    assert sum(chunk_lengths) == seq_len

    # Sample monotonic cumulative jumps in [0 .. slack], forcing the last chunk to reach span_end.
    slack = span_end - seq_len
    if slack <= 0:
        jumps = [0] * k_chunks
    else:
        slack_aligned = (slack // compress_ratio) * compress_ratio if slack >= compress_ratio else slack
        if k_chunks == 2:
            jumps = [0, slack_aligned]
        else:
            mid_jumps = sorted(r.randint(0, slack_aligned) for _ in range(k_chunks - 2))
            if slack >= compress_ratio:
                mid_jumps = [(j // compress_ratio) * compress_ratio for j in mid_jumps]
            jumps = [0, *mid_jumps, slack_aligned]

    pos_parts: list[torch.Tensor] = []
    chunk_starts: list[int] = []
    tok_cursor = 0
    for c_idx, length in enumerate(chunk_lengths):
        chunk_starts.append(tok_cursor)
        p_start = tok_cursor + jumps[c_idx]
        pos_parts.append(torch.arange(p_start, p_start + length, dtype=torch.long))
        tok_cursor += length

    pos = torch.cat(pos_parts, dim=0)
    return pos, {
        "mode": mode_tag,
        "is_short_mix": bool(is_short_mix),
        "span_max": int(pos[-1].item()),
        "num_chunks": k_chunks,
        "chunk_starts": chunk_starts,
        "chunk_lengths": chunk_lengths,
    }


def sample_query_indices(
    seq_len: int,
    num_queries: int,
    *,
    group_size: int = 4,
    tail_fraction: float = 0.40,
    priority_fraction: float = 0.20,
    priority_ranges: Sequence[tuple[int, int]] = (),
    must_priority_ranges: Sequence[tuple[int, int]] | None = None,
    rng: random.Random | None = None,
) -> torch.Tensor:
    """Stratified query-position sampler (tail + priority/needle/post-jump + uniform strata).

    Guarantees every sampled index `t` satisfies `group_size - 1 <= t < seq_len` (so at least one
    complete causal compression group `[0 .. (t+1)//group_size - 1]` exists) and returns sorted
    unique 1D `torch.long` indices.
    """
    if seq_len < group_size:
        raise ValueError(f"seq_len ({seq_len}) must be >= group_size ({group_size})")
    if num_queries < 1:
        raise ValueError(f"num_queries must be >= 1, got {num_queries}")

    r = rng if rng is not None else random.Random()
    min_q = max(group_size - 1, min(group_size * 4, seq_len - 1))
    total_avail = seq_len - min_q
    target_m = min(int(num_queries), total_avail)

    if target_m == total_avail:
        return torch.arange(min_q, seq_len, dtype=torch.long)

    chosen: set[int] = set()

    # 1. Tail queries (question/answer suffix & longest causal spans).
    n_tail = max(1, round(target_m * float(tail_fraction)))
    tail_window = max(n_tail, min(2048, max(n_tail * 2, seq_len // 8)))
    tail_lo = max(min_q, seq_len - tail_window)
    must_tail = min(max(4, n_tail // 4), seq_len - tail_lo, n_tail)
    for t in range(seq_len - must_tail, seq_len):
        chosen.add(t)
    tail_pool = [t for t in range(tail_lo, seq_len - must_tail)]
    rem_tail = n_tail - len(chosen)
    if rem_tail > 0 and tail_pool:
        chosen.update(r.sample(tail_pool, min(rem_tail, len(tail_pool))))

    # 2. Priority ranges: sample mandatory QA/needle ranges FIRST (100% up to n_prio, zero dilution),
    #    then spend any remaining priority budget on secondary ranges (e.g. PoSE chunk tails).
    n_prio = round(target_m * float(priority_fraction)) if priority_fraction > 0.0 else 0
    if n_prio > 0 and (must_priority_ranges or priority_ranges):
        prio_added = 0
        if must_priority_ranges:
            must_pool: list[int] = []
            for lo, hi in must_priority_ranges:
                c_lo = max(min_q, int(lo))
                c_hi = min(seq_len, int(hi))
                if c_hi > c_lo:
                    step = max(1, (c_hi - c_lo) // max(1, n_prio * 8))
                    must_pool.extend(range(c_lo, c_hi, step))
            must_pool = [t for t in dict.fromkeys(must_pool) if t not in chosen]
            if must_pool:
                if len(must_pool) <= n_prio:
                    chosen.update(must_pool)
                    prio_added += len(must_pool)
                else:
                    chosen.update(r.sample(must_pool, n_prio))
                    prio_added += n_prio

        rem_prio = n_prio - prio_added
        if rem_prio > 0 and priority_ranges:
            prio_pool: list[int] = []
            for lo, hi in priority_ranges:
                c_lo = max(min_q, int(lo))
                c_hi = min(seq_len, int(hi))
                if c_hi > c_lo:
                    step = max(1, (c_hi - c_lo) // max(1, rem_prio * 4))
                    prio_pool.extend(range(c_lo, c_hi, step))
            prio_pool = [t for t in dict.fromkeys(prio_pool) if t not in chosen]
            if prio_pool:
                chosen.update(r.sample(prio_pool, min(rem_prio, len(prio_pool))))

    # 3. Stratified bins across [min_q, seq_len) for full multi-scale distance coverage.
    rem = target_m - len(chosen)
    if rem > 0:
        span = seq_len - min_q
        for b in range(rem):
            b_lo = min_q + (b * span) // rem
            b_hi = min_q + ((b + 1) * span) // rem
            if b_hi <= b_lo:
                b_hi = min(seq_len, b_lo + 1)
            cand = r.randint(b_lo, b_hi - 1)
            if cand not in chosen:
                chosen.add(cand)

    while len(chosen) < target_m:
        cand = r.randint(min_q, seq_len - 1)
        chosen.add(cand)

    return torch.tensor(sorted(chosen), dtype=torch.long)


# ---------------------------------------------------------------------------
# Real-Prose Long-Document Corpus Loader (with Rival-Distractor & Evidence Span Support)
# ---------------------------------------------------------------------------


@dataclass
class ProseDocument:
    """One real prose document or multi-doc QA prompt with optional question, answer & evidence offsets."""

    text: str
    source: str
    question_char_start: int | None = None
    evidence_char_spans: tuple[tuple[int, int], ...] = ()
    is_multi_doc_qa: bool = False
    answer_char_span: tuple[int, int] | None = None
    evidence_depths: tuple[float, ...] = ()


_DOC_HEADER_RE = re.compile(
    r"(?:^|\n)(?:===+\s*)?(?:#+\s*)?(?:\[)?(?:BEGIN\s+)?(?:Document|Passage|Source|Article|Doc)\s+\d*[^\n]*|(?:^|\n)###\s+[^\n]+",
    re.IGNORECASE,
)


def _find_body_char_end(text: str, q_char_start: int | None) -> int:
    """Locate the character end of the document bundle before the Question / footer block."""
    end = len(text)
    if q_char_start is not None and 0 < q_char_start <= end:
        end = q_char_start
    for marker in ("\nEND INPUT DOCUMENTS", "\nSTART QUESTION", "\n\nAnswer the question below"):
        pos = text.rfind(marker, 0, end)
        if pos > 0:
            end = min(end, pos)
    return max(1, end)


def _find_evidence_char_spans(
    text: str,
    obj: Mapping[str, Any],
    *,
    evidence_depths: Sequence[float] = (),
    body_char_end: int | None = None,
    max_section_chars: int = 4096,
    fallback_half_window: int = 2048,
) -> tuple[tuple[int, int], ...]:
    """Extract character spans of evidence passages from explicit metadata or `evidence_depths` anchors.

    Priority order:
      1. Explicit `evidence_char_spans` pairs.
      2. Exact substring match for `evidence_texts` / `evidence` / `supporting_passages`.
      3. Fallback from `evidence_depths` (`0.0 <= d <= 1.0`): maps each depth anchor against the
         document bundle length to the enclosing `Document ...` / `BEGIN DOCUMENT ...` / `### ...`
         section (snapping forward <=96 chars for 4-decimal depth rounding and capping giant >4096-char
         stories to a bounded `+-2048`-char window), or a bounded `+-2048`-char / paragraph window
         when no section headers exist.
    """
    spans: list[tuple[int, int]] = []
    raw_spans = obj.get("evidence_char_spans")
    if isinstance(raw_spans, list):
        for pair in raw_spans:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                lo, hi = int(pair[0]), int(pair[1])
                if 0 <= lo < hi <= len(text):
                    spans.append((lo, hi))
    if spans:
        return tuple(_merge_intervals(spans))

    # Check explicit evidence_texts / supporting_facts / metadata evidence strings if present.
    cand_texts: list[str] = []
    for key in ("evidence_texts", "evidence", "supporting_passages"):
        val = obj.get(key)
        if isinstance(val, list):
            cand_texts.extend(str(x).strip() for x in val if isinstance(x, str) and len(str(x).strip()) >= 16)
    meta = obj.get("metadata")
    if isinstance(meta, dict):
        for key in ("evidence_texts", "supporting_passages", "evidence_sentences"):
            val = meta.get(key)
            if isinstance(val, list):
                cand_texts.extend(str(x).strip() for x in val if isinstance(x, str) and len(str(x).strip()) >= 16)
    for snippet in cand_texts[:8]:
        pos = text.find(snippet)
        if pos >= 0:
            spans.append((pos, pos + len(snippet)))
    if spans:
        return tuple(_merge_intervals(spans))

    if not evidence_depths or not text:
        return ()

    body_end = _find_body_char_end(text, body_char_end)
    header_starts: list[int] = []
    for match in _DOC_HEADER_RE.finditer(text, 0, body_end):
        s_pos = match.start()
        if s_pos < body_end and text[s_pos] == "\n":
            s_pos += 1
        if not header_starts or s_pos > header_starts[-1]:
            header_starts.append(s_pos)

    half_w = max(128, int(fallback_half_window))
    max_sec = max(256, int(max_section_chars))

    for d_val in evidence_depths:
        d_f = float(d_val)
        if not (0.0 <= d_f <= 1.0):
            continue
        anchor = max(0, min(body_end - 1, round(d_f * body_end)))
        if header_starts:
            idx = bisect.bisect_right(header_starts, anchor) - 1
            # Account for 4-decimal rounding in `evidence_depths` when anchor lands just before a header.
            if idx + 1 < len(header_starts) and 0 < (header_starts[idx + 1] - anchor) <= 96:
                idx += 1
            if idx < 0:
                s_lo = 0
                s_hi = header_starts[0]
            else:
                s_lo = header_starts[idx]
                s_hi = header_starts[idx + 1] if (idx + 1) < len(header_starts) else body_end
            while s_hi > s_lo and text[s_hi - 1] in " \t\r\n":
                s_hi -= 1
            if s_hi <= s_lo:
                s_lo = max(0, anchor - half_w)
                s_hi = min(body_end, anchor + half_w)
            elif (s_hi - s_lo) > max_sec:
                # Skip giant sections (e.g. 30K-char QuALITY stories where depth=0 is title/boilerplate).
                continue
            spans.append((s_lo, s_hi))
        else:
            p_lo = text.rfind("\n\n", 0, anchor)
            p_lo = 0 if p_lo < 0 else p_lo + 2
            p_hi = text.find("\n\n", anchor, body_end)
            p_hi = body_end if p_hi < 0 else p_hi
            if 128 <= (p_hi - p_lo) <= max_sec:
                spans.append((p_lo, p_hi))
            else:
                spans.append((max(0, anchor - half_w), min(body_end, anchor + half_w)))

    return tuple(_merge_intervals(spans))


def _extract_docs_from_file(path: Path, *, max_docs_per_file: int = 8000) -> list[ProseDocument]:
    """Extract real prose documents from `.txt`, `.jsonl`, or `.json` files (never synthetic integers)."""
    docs: list[ProseDocument] = []
    suffix = path.suffix.lower()

    if suffix == ".txt":
        raw = path.read_text(encoding="utf-8", errors="replace")
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
        buf: list[str] = []
        buf_len = 0
        target_chars = 16_000
        for para in paragraphs:
            buf.append(para)
            buf_len += len(para) + 2
            if buf_len >= target_chars:
                docs.append(ProseDocument(text="\n\n".join(buf), source=path.name))
                buf = []
                buf_len = 0
                if len(docs) >= max_docs_per_file:
                    break
        if buf and len(docs) < max_docs_per_file:
            docs.append(ProseDocument(text="\n\n".join(buf), source=path.name))
        return docs

    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    continue
                text: str | None = None
                q_start: int | None = None
                for key in ("prompt", "context", "text", "content", "document"):
                    val = obj.get(key)
                    if isinstance(val, str) and len(val.strip()) >= 128:
                        text = val.strip()
                        break
                if text is None and isinstance(obj.get("messages"), list):
                    parts = [
                        str(m.get("content", "")).strip()
                        for m in obj["messages"]
                        if isinstance(m, dict) and str(m.get("content", "")).strip()
                    ]
                    if parts:
                        text = "\n\n".join(parts)
                if text is None:
                    continue
                question = obj.get("question")
                is_qa = False
                if isinstance(question, str) and question.strip():
                    is_qa = True
                    pos = text.rfind(question.strip())
                    if pos >= 0:
                        q_label = text.rfind("Question:", max(0, pos - 16), pos)
                        q_start = q_label if q_label >= 0 else pos
                    elif "context" in obj and text == str(obj["context"]).strip():
                        q_start = len(text) + 2
                        text = f"{text}\n\nQuestion: {question.strip()}"

                meta_obj = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
                raw_depths = obj.get("evidence_depths")
                if raw_depths is None:
                    raw_depths = meta_obj.get("evidence_depths")
                ev_depths: list[float] = []
                if isinstance(raw_depths, list):
                    for d_val in raw_depths:
                        try:
                            d_f = float(d_val)
                        except (TypeError, ValueError):
                            continue
                        if 0.0 <= d_f <= 1.0:
                            ev_depths.append(d_f)

                ev_spans = _find_evidence_char_spans(
                    text,
                    obj,
                    evidence_depths=ev_depths,
                    body_char_end=q_start,
                )

                raw_gold = obj.get("gold_answer")
                if raw_gold is None:
                    raw_gold = obj.get("answer")
                if raw_gold is None:
                    raw_gold = meta_obj.get("gold_answer")
                gold_str = raw_gold.strip() if isinstance(raw_gold, str) and raw_gold.strip() else None

                answer_char_span: tuple[int, int] | None = None
                if gold_str is not None:
                    is_qa = True
                    fa_idx = text.rfind("\nFinal Answer:")
                    if (
                        fa_idx >= 0
                        and "\n" not in text[fa_idx + 1 :]
                        and gold_str.lower() in text[fa_idx + 1 :].lower()
                    ):
                        fa_idx += 1
                        answer_char_span = (fa_idx, len(text))
                    else:
                        ans_suffix = f"Final Answer: {gold_str}"
                        text = f"{text}\n{ans_suffix}"
                        answer_char_span = (len(text) - len(ans_suffix), len(text))

                docs.append(
                    ProseDocument(
                        text=text,
                        source=path.name,
                        question_char_start=q_start,
                        evidence_char_spans=ev_spans,
                        is_multi_doc_qa=is_qa or ("distractor_mode" in obj),
                        answer_char_span=answer_char_span,
                        evidence_depths=tuple(ev_depths),
                    )
                )
                if len(docs) >= max_docs_per_file:
                    break
        return docs

    if suffix == ".json":
        obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(obj, list):
            for item in obj:
                if isinstance(item, str) and len(item.strip()) >= 128:
                    docs.append(ProseDocument(text=item.strip(), source=path.name))
                elif isinstance(item, dict):
                    if isinstance(item.get("context"), list):
                        passages: list[str] = []
                        for entry in item["context"]:
                            if isinstance(entry, list) and len(entry) == 2:
                                title = str(entry[0]).strip()
                                sents = entry[1]
                                body = " ".join(str(s) for s in sents) if isinstance(sents, list) else str(sents)
                                passages.append(f"{title}\n{body.strip()}")
                        if passages:
                            txt = "\n\n".join(passages)
                            q_start = None
                            is_qa = False
                            if isinstance(item.get("question"), str) and item["question"].strip():
                                q_start = len(txt) + 2
                                txt = f"{txt}\n\nQuestion: {item['question'].strip()}"
                                is_qa = True
                            docs.append(
                                ProseDocument(
                                    text=txt,
                                    source=path.name,
                                    question_char_start=q_start,
                                    is_multi_doc_qa=is_qa,
                                )
                            )
                    else:
                        for key in ("text", "content", "context", "prompt", "essay"):
                            val = item.get(key)
                            if isinstance(val, str) and len(val.strip()) >= 128:
                                docs.append(ProseDocument(text=val.strip(), source=path.name))
                                break
                if len(docs) >= max_docs_per_file:
                    break
        elif isinstance(obj, dict) and isinstance(obj.get("data"), list):
            for art in obj["data"]:
                if not isinstance(art, dict):
                    continue
                paras = [
                    str(p.get("context", "")).strip()
                    for p in (art.get("paragraphs") or [])
                    if isinstance(p, dict) and str(p.get("context", "")).strip()
                ]
                if paras:
                    title = str(art.get("title", "")).strip()
                    prefix = f"# {title}\n\n" if title else ""
                    docs.append(ProseDocument(text=prefix + "\n\n".join(paras), source=path.name))
                if len(docs) >= max_docs_per_file:
                    break
        return docs

    raise ValueError(f"Unsupported real-prose file format: {path} (expected .txt, .jsonl, or .json)")


def _merge_intervals(intervals: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sort and merge overlapping/adjacent half-open `[lo, hi)` integer intervals."""
    clean = sorted((int(lo), int(hi)) for lo, hi in intervals if int(hi) > int(lo))
    if not clean:
        return []
    merged: list[tuple[int, int]] = [clean[0]]
    for lo, hi in clean[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    return merged


def _pack_qa_doc_preserving_evidence(
    doc_ids: Sequence[int],
    *,
    seq_len: int,
    q_tok_start: int | None,
    ev_spans: Sequence[tuple[int, int]],
    ans_tok_span: tuple[int, int] | None,
    ev_depths: Sequence[float],
    evidence_window: int = 1024,
) -> tuple[list[int], int | None, list[tuple[int, int]], tuple[int, int] | None]:
    """Pack an overlong multi-doc QA sequence into `seq_len` while preserving evidence, Question, and Final Answer.

    Always preserves:
      1. The full tail `(q_tok_start .. len(doc_ids))` containing Question + `Final Answer: <gold>` at the end.
      2. A small head anchor `[0 .. 256)` plus windows around EVERY evidence anchor (`ev_spans` if present,
         else `+-evidence_window` around each `int(d * body_len)` for `d in ev_depths`) in original order.
      3. Evenly distributed distractor prose from gaps between anchors to fill any remaining budget,
         dropping ONLY excess middle non-evidence distractor tokens.
    """
    n_tok = len(doc_ids)
    if n_tok <= seq_len:
        return list(doc_ids), q_tok_start, list(ev_spans), ans_tok_span
    if seq_len <= 0:
        return [], None, [], None

    # 1. Determine the mandatory Question + Final Answer tail region.
    if q_tok_start is not None:
        tail_start = max(0, min(int(q_tok_start), n_tok - 1))
    elif ans_tok_span is not None:
        tail_start = max(0, min(int(ans_tok_span[0]), n_tok - 1))
    else:
        tail_start = max(0, n_tok - min(512, max(1, seq_len // 4)))

    # Clamp if the tail itself exceeds seq_len (preserve the very end containing the answer).
    if n_tok - tail_start > seq_len:
        tail_start = n_tok - seq_len

    body_len = tail_start
    tail_len = n_tok - tail_start
    body_budget = seq_len - tail_len

    if body_budget <= 0:
        kept_intervals = [(tail_start, n_tok)]
    else:
        # 2. Build head + evidence anchor intervals strictly inside [0, body_len).
        def _build_anchors(head_w: int, ev_w: int) -> list[tuple[int, int]]:
            raw: list[tuple[int, int]] = []
            if head_w > 0:
                raw.append((0, min(body_len, head_w)))
            if ev_spans:
                pad = min(128, max(0, ev_w // 4))
                for e_lo, e_hi in ev_spans:
                    c_lo = max(0, min(body_len, int(e_lo)))
                    c_hi = max(0, min(body_len, int(e_hi)))
                    if c_hi > c_lo:
                        raw.append((max(0, c_lo - pad), min(body_len, c_hi + pad)))
            elif ev_depths:
                for d_f in ev_depths:
                    center = max(0, min(body_len - 1, round(float(d_f) * body_len)))
                    lo = max(0, center - ev_w)
                    hi = min(body_len, center + ev_w)
                    if hi > lo:
                        raw.append((lo, hi))
            return _merge_intervals(raw)

        head_w = min(256, body_len, max(1, body_budget // 8))
        eff_ev_w = int(evidence_window)
        anchors = _build_anchors(head_w, eff_ev_w)
        anchor_total = sum(hi - lo for lo, hi in anchors)

        # If anchors exceed body_budget (e.g. tight seq_len), shrink windows proportionally while keeping every anchor.
        if anchor_total > body_budget:
            n_ev = max(1, len(ev_spans) if ev_spans else len(ev_depths))
            head_w = min(head_w, max(1, body_budget // (n_ev + 3)))
            eff_ev_w = max(8, (body_budget - head_w) // max(1, 2 * n_ev))
            anchors = _build_anchors(head_w, eff_ev_w)
            anchor_total = sum(hi - lo for lo, hi in anchors)

        # Final deterministic trim if explicit ev_spans alone still exceeded body_budget.
        while anchor_total > body_budget and anchors:
            excess = anchor_total - body_budget
            widest_i = max(range(len(anchors)), key=lambda i: anchors[i][1] - anchors[i][0])
            lo, hi = anchors[widest_i]
            width = hi - lo
            cut = min(excess, max(1, width - 1))
            if cut >= width:
                anchors.pop(widest_i)
            else:
                anchors[widest_i] = (lo, hi - cut)
            anchor_total = sum(b - a for a, b in anchors)

        # 3. Fill remaining body_budget evenly from gaps between anchors (dropping only excess middle distractors).
        slack = body_budget - anchor_total
        gap_fills: list[tuple[int, int]] = []
        if slack > 0:
            gaps: list[tuple[int, int]] = []
            cursor = 0
            for a_lo, a_hi in anchors:
                if a_lo > cursor:
                    gaps.append((cursor, a_lo))
                cursor = max(cursor, a_hi)
            if cursor < body_len:
                gaps.append((cursor, body_len))

            total_gap = sum(g_hi - g_lo for g_lo, g_hi in gaps)
            if total_gap > 0:
                allocs: list[int] = []
                for g_lo, g_hi in gaps:
                    g_len = g_hi - g_lo
                    take = min(g_len, (slack * g_len) // total_gap)
                    allocs.append(take)
                rem_slack = slack - sum(allocs)
                # Distribute rounding remainder evenly across gaps that still have spare tokens.
                for idx_g, (g_lo, g_hi) in enumerate(gaps):
                    if rem_slack <= 0:
                        break
                    spare = (g_hi - g_lo) - allocs[idx_g]
                    if spare > 0:
                        add = min(spare, rem_slack)
                        allocs[idx_g] += add
                        rem_slack -= add
                for (g_lo, _g_hi), take in zip(gaps, allocs, strict=True):
                    if take > 0:
                        gap_fills.append((g_lo, g_lo + take))

        kept_intervals = _merge_intervals([*anchors, *gap_fills, (tail_start, n_tok)])

    # 4. Assemble packed sequence and build exact coordinate map for remapping metadata spans.
    packed: list[int] = []
    seg_map: list[tuple[int, int, int]] = []  # (orig_lo, orig_hi, new_start)
    for lo, hi in kept_intervals:
        seg_map.append((lo, hi, len(packed)))
        packed.extend(doc_ids[lo:hi])

    def _remap_point(orig_idx: int) -> int:
        for o_lo, o_hi, new_s in seg_map:
            if o_lo <= orig_idx < o_hi:
                return new_s + (orig_idx - o_lo)
            if orig_idx < o_lo:
                return new_s
        return len(packed)

    new_q_start: int | None = None
    if q_tok_start is not None:
        new_q_start = min(len(packed) - 1, _remap_point(int(q_tok_start))) if packed else None

    new_ev_spans: list[tuple[int, int]] = []
    for e_lo, e_hi in ev_spans:
        for o_lo, o_hi, new_s in seg_map:
            ov_lo = max(int(e_lo), o_lo)
            ov_hi = min(int(e_hi), o_hi)
            if ov_hi > ov_lo:
                new_ev_spans.append((new_s + (ov_lo - o_lo), new_s + (ov_hi - o_lo)))
    new_ev_spans = _merge_intervals(new_ev_spans)

    new_ans_span: tuple[int, int] | None = None
    if ans_tok_span is not None:
        a_lo, a_hi = int(ans_tok_span[0]), int(ans_tok_span[1])
        if a_hi > a_lo:
            mapped_pieces: list[tuple[int, int]] = []
            for o_lo, o_hi, new_s in seg_map:
                ov_lo = max(a_lo, o_lo)
                ov_hi = min(a_hi, o_hi)
                if ov_hi > ov_lo:
                    mapped_pieces.append((new_s + (ov_lo - o_lo), new_s + (ov_hi - o_lo)))
            if mapped_pieces:
                new_ans_span = (mapped_pieces[0][0], mapped_pieces[-1][1])

    return packed, new_q_start, new_ev_spans, new_ans_span


class RealProseCorpus:
    """Real-prose sequence assembler with lazy token caching, evidence-preserving QA packing, and distractor mixing."""

    def __init__(
        self,
        paths: Sequence[Path],
        tokenizer: Any,
        *,
        max_docs_per_file: int = 8000,
        token_cache_limit: int = 2048,
        hard_distractor_mix_prob: float = 0.35,
    ) -> None:
        if not paths:
            raise ValueError("At least one --data-path pointing to real prose (.txt/.jsonl/.json) is required.")
        self.tokenizer = tokenizer
        self.token_cache_limit = max(32, int(token_cache_limit))
        self.hard_distractor_mix_prob = float(hard_distractor_mix_prob)
        self._tok_cache: dict[
            int,
            tuple[list[int], int | None, list[tuple[int, int]], tuple[int, int] | None, tuple[float, ...]],
        ] = {}
        self.last_answer_spans: list[tuple[int, int]] = []
        self.last_scoped_evidence_spans: list[tuple[int, int, int, int]] = []

        resolved_files: list[Path] = []
        for raw_p in paths:
            p = Path(raw_p)
            if p.is_file():
                resolved_files.append(p)
            elif p.is_dir():
                for child in sorted(p.rglob("*")):
                    if (
                        child.is_file()
                        and child.suffix.lower() in {".txt", ".jsonl", ".json"}
                        and child.name.lower() not in _SKIP_DIR_FILENAMES
                    ):
                        resolved_files.append(child)
            else:
                raise FileNotFoundError(f"Data path not found: {p}")

        if not resolved_files:
            raise ValueError(f"No supported .txt/.jsonl/.json files found under {[str(p) for p in paths]}")

        docs: list[ProseDocument] = []
        for fp in resolved_files:
            loaded = retry_io_on_transient_error(
                f"load_corpus:{fp.name}",
                lambda _fp=fp: _extract_docs_from_file(_fp, max_docs_per_file=max_docs_per_file),
            )
            docs.extend(loaded)
        if not docs:
            raise ValueError(f"Loaded 0 real-prose documents from {[str(p) for p in resolved_files]}")

        self.docs = docs
        self.qa_doc_indices: list[int] = [i for i, d in enumerate(docs) if d.is_multi_doc_qa]
        self.by_source: dict[str, list[int]] = {}
        for i, d in enumerate(docs):
            self.by_source.setdefault(d.source, []).append(i)
        self.sep_ids: list[int] = [int(t) for t in tokenizer.encode("\n\n---\n\n", add_special_tokens=False)]
        if not self.sep_ids:
            self.sep_ids = [int(getattr(tokenizer, "eos_token_id", 0) or 0)]
        logger.info(
            "Loaded %d real-prose document(s) (%d multi-doc QA) from %d file(s): %s",
            len(self.docs),
            len(self.qa_doc_indices),
            len(resolved_files),
            [p.name for p in resolved_files[:8]],
        )

    def _tokenize_doc(
        self,
        doc_idx: int,
    ) -> tuple[list[int], int | None, list[tuple[int, int]], tuple[int, int] | None, tuple[float, ...]]:
        cached = self._tok_cache.get(doc_idx)
        if cached is not None:
            return cached
        doc = self.docs[doc_idx]
        ids = [int(t) for t in self.tokenizer.encode(doc.text, add_special_tokens=False)]
        n_tok = len(ids)
        n_char = max(1, len(doc.text))

        ans_tok_span: tuple[int, int] | None = None
        if doc.answer_char_span is not None and n_tok > 0:
            a_lo_c, a_hi_c = doc.answer_char_span
            if 0 <= a_lo_c < a_hi_c <= len(doc.text):
                if a_hi_c == len(doc.text):
                    ans_len = len(self.tokenizer.encode(doc.text[a_lo_c:a_hi_c], add_special_tokens=False))
                    t_lo = max(0, n_tok - max(1, ans_len))
                    ans_tok_span = (t_lo, n_tok)
                else:
                    t_lo = max(0, min(n_tok - 1, int((a_lo_c / n_char) * n_tok)))
                    t_hi = max(t_lo + 1, min(n_tok, math.ceil((a_hi_c / n_char) * n_tok)))
                    ans_tok_span = (t_lo, t_hi)

        q_tok_start: int | None = None
        if doc.question_char_start is not None and 0 < doc.question_char_start < len(doc.text):
            q_tail = doc.text[doc.question_char_start :]
            q_len = len(self.tokenizer.encode(q_tail, add_special_tokens=False))
            q_tok_start = max(0, n_tok - q_len)
            if ans_tok_span is not None:
                q_tok_start = min(q_tok_start, ans_tok_span[0])

        ev_tok_spans: list[tuple[int, int]] = []
        for c_lo, c_hi in doc.evidence_char_spans:
            if not (0 <= c_lo < c_hi <= len(doc.text)) or n_tok == 0:
                continue
            est_lo = max(0, min(n_tok - 1, int((c_lo / n_char) * n_tok)))
            est_hi = max(est_lo + 1, min(n_tok, math.ceil((c_hi / n_char) * n_tok)))
            matched_span: tuple[int, int] | None = None
            snip_ids = [int(t) for t in self.tokenizer.encode(doc.text[c_lo:c_hi], add_special_tokens=False)]
            if snip_ids:
                trim = 2 if len(snip_ids) >= 8 else (1 if len(snip_ids) >= 4 else 0)
                core = snip_ids[trim : len(snip_ids) - trim] if trim > 0 else snip_ids
                probe = core[:16]
                p_len = len(probe)
                first_tok = probe[0]
                if 0 < p_len <= n_tok:
                    tail_probe = core[-min(4, len(core)) :]
                    tail_off = len(core) - len(tail_probe)
                    for win in (2048, 8192, n_tok):
                        s_lo = max(0, est_lo - win)
                        s_hi = min(n_tok - len(core), est_lo + win)
                        if s_hi < s_lo:
                            continue
                        hits: list[int] = []
                        for pos_i in range(s_lo, s_hi + 1):
                            if (
                                ids[pos_i] == first_tok
                                and ids[pos_i : pos_i + p_len] == probe
                                and ids[pos_i + tail_off : pos_i + len(core)] == tail_probe
                            ):
                                hits.append(pos_i)
                        if hits:
                            best_pos = min(hits, key=lambda p: abs(p - est_lo))
                            t_lo = max(0, best_pos - trim)
                            t_hi = min(n_tok, t_lo + len(snip_ids))
                            if t_hi > t_lo:
                                matched_span = (t_lo, t_hi)
                            break
            ev_tok_spans.append(matched_span if matched_span is not None else (est_lo, est_hi))
        ev_tok_spans = _merge_intervals(ev_tok_spans)

        entry = (ids, q_tok_start, ev_tok_spans, ans_tok_span, doc.evidence_depths)
        if len(self._tok_cache) >= self.token_cache_limit:
            self._tok_cache.pop(next(iter(self._tok_cache)))
        self._tok_cache[doc_idx] = entry
        return entry

    def sample_sequence(
        self,
        seq_len: int,
        rng: random.Random,
        *,
        return_answer_spans: bool = False,
    ) -> (
        tuple[torch.Tensor, list[tuple[int, int]], list[tuple[int, int]]]
        | tuple[torch.Tensor, list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]
    ):
        """Assemble one real-prose sequence of exact length `seq_len` preserving QA evidence & Final Answer.

        Returns `(tokens, priority_ranges, evidence_spans)` by default (backward compatible) or
        `(tokens, priority_ranges, evidence_spans, answer_spans)` when `return_answer_spans=True`.
        Also stores `self.last_answer_spans` on every call.
        """
        tokens: list[int] = []
        priority_ranges: list[tuple[int, int]] = []
        evidence_spans: list[tuple[int, int]] = []
        scoped_evidence_spans: list[tuple[int, int, int, int]] = []
        answer_spans: list[tuple[int, int]] = []
        n_docs = len(self.docs)

        def _append_ev(
            spans: Sequence[tuple[int, int]],
            *,
            base_off: int,
            q_lo: int,
            q_hi: int,
        ) -> None:
            for e_lo, e_hi in spans:
                lo = base_off + int(e_lo)
                hi = base_off + int(e_hi)
                if hi > lo:
                    evidence_spans.append((lo, hi))
                    scoped_evidence_spans.append((lo, hi, int(q_lo), int(q_hi)))

        def _finish(seq_tokens: list[int]) -> Any:
            self.last_answer_spans = list(answer_spans)
            self.last_scoped_evidence_spans = list(scoped_evidence_spans)
            seq_t = torch.tensor(seq_tokens[:seq_len], dtype=torch.long)
            if return_answer_spans:
                return seq_t, priority_ranges, evidence_spans, answer_spans
            return seq_t, priority_ranges, evidence_spans

        def _qa_pack_preserved_evidence(
            p_q_start: int | None,
            p_ev: Sequence[tuple[int, int]],
            p_ans: tuple[int, int] | None,
            orig_ev_spans: Sequence[tuple[int, int]],
        ) -> bool:
            body_survived = (p_q_start is not None and p_q_start > 0) or (
                p_q_start is None and p_ans is not None and p_ans[0] > 0
            )
            if not body_survived:
                return False
            return not orig_ev_spans or len(p_ev) > 0

        # Hard/rival distractor mode: prioritize multi-doc QA JSONL rows
        # while NEVER truncating off evidence hops, Question, or Final Answer.
        prefer_hard = rng.random() < self.hard_distractor_mix_prob
        preferred_pool: list[int] | None = None
        if prefer_hard and self.qa_doc_indices:
            qa_idx = rng.choice(self.qa_doc_indices)
            qa_ids, qa_q_start, qa_ev, qa_ans, qa_depths = self._tokenize_doc(qa_idx)
            if len(qa_ids) >= seq_len:
                packed, p_q_start, p_ev, p_ans = _pack_qa_doc_preserving_evidence(
                    qa_ids,
                    seq_len=seq_len,
                    q_tok_start=qa_q_start,
                    ev_spans=qa_ev,
                    ans_tok_span=qa_ans,
                    ev_depths=qa_depths,
                )
                if _qa_pack_preserved_evidence(p_q_start, p_ev, p_ans, qa_ev):
                    if p_q_start is not None:
                        priority_ranges.append((p_q_start, len(packed)))
                    if p_ans is not None:
                        answer_spans.append(p_ans)
                        priority_ranges.append(p_ans)
                    q_lo = p_q_start if p_q_start is not None else (p_ans[0] if p_ans is not None else 0)
                    _append_ev(p_ev, base_off=0, q_lo=q_lo, q_hi=len(packed))
                    return _finish(packed)
                return _finish(qa_ids[:seq_len])

            # QA doc fits inside seq_len: size prefix_budget strictly so QA doc sits 100% intact at the tail!
            need_sep = len(qa_ids) + len(self.sep_ids) < seq_len
            sep_len = len(self.sep_ids) if need_sep else 0
            prefix_budget = max(0, seq_len - len(qa_ids) - sep_len)
            if prefix_budget > 0:
                p_tokens: list[int] = []
                tries = 0
                max_p_tries = max(64, (prefix_budget // 64) + 64)
                while len(p_tokens) < prefix_budget and tries < max_p_tries:
                    tries += 1
                    d_ids, _, _, _, _ = self._tokenize_doc(rng.randrange(n_docs))
                    if not d_ids:
                        continue
                    need = prefix_budget - len(p_tokens)
                    if len(d_ids) >= need:
                        st = rng.randint(0, len(d_ids) - need)
                        p_tokens.extend(d_ids[st : st + need])
                    else:
                        p_tokens.extend(d_ids)
                        if len(p_tokens) + len(self.sep_ids) < prefix_budget:
                            p_tokens.extend(self.sep_ids)
                tokens.extend(p_tokens[:prefix_budget])
                if need_sep:
                    tokens.extend(self.sep_ids)

            base_off = len(tokens)
            tokens.extend(qa_ids)
            if qa_q_start is not None:
                priority_ranges.append((base_off + qa_q_start, base_off + len(qa_ids)))
            if qa_ans is not None:
                mapped_ans = (base_off + qa_ans[0], base_off + qa_ans[1])
                answer_spans.append(mapped_ans)
                priority_ranges.append(mapped_ans)
            q_lo_rel = qa_q_start if qa_q_start is not None else (qa_ans[0] if qa_ans is not None else 0)
            _append_ev(qa_ev, base_off=base_off, q_lo=base_off + q_lo_rel, q_hi=base_off + len(qa_ids))
            if len(tokens) == seq_len:
                return _finish(tokens)
        elif prefer_hard and self.by_source:
            src_name = rng.choice(list(self.by_source.keys()))
            preferred_pool = self.by_source[src_name]

        remaining_qa_min = min(seq_len, min(8192, max(1024, seq_len // 2)))
        attempts = 0
        max_attempts = max(64, (seq_len // 128) + 64)
        while len(tokens) < seq_len and attempts < max_attempts:
            attempts += 1
            idx = rng.choice(preferred_pool) if preferred_pool else rng.randrange(n_docs)
            doc_ids, q_tok_start, ev_spans, ans_tok_span, ev_depths = self._tokenize_doc(idx)
            if not doc_ids:
                continue
            remaining = seq_len - len(tokens)

            if len(doc_ids) > remaining:
                base_off = len(tokens)
                if ans_tok_span is not None or q_tok_start is not None:
                    if remaining >= remaining_qa_min:
                        seg, p_q_start, p_ev, p_ans = _pack_qa_doc_preserving_evidence(
                            doc_ids,
                            seq_len=remaining,
                            q_tok_start=q_tok_start,
                            ev_spans=ev_spans,
                            ans_tok_span=ans_tok_span,
                            ev_depths=ev_depths,
                        )
                        if _qa_pack_preserved_evidence(p_q_start, p_ev, p_ans, ev_spans):
                            if p_q_start is not None:
                                priority_ranges.append((base_off + p_q_start, base_off + len(seg)))
                            if p_ans is not None:
                                mapped_ans = (base_off + p_ans[0], base_off + p_ans[1])
                                answer_spans.append(mapped_ans)
                                priority_ranges.append(mapped_ans)
                            q_lo_rel = (
                                p_q_start if p_q_start is not None else (p_ans[0] if p_ans is not None else 0)
                            )
                            _append_ev(p_ev, base_off=base_off, q_lo=base_off + q_lo_rel, q_hi=base_off + len(seg))
                            tokens.extend(seg)
                            break
                    # Tail remainder is too small (or evidence did not survive packing): pad with pure body prefix
                    # and emit ZERO QA metadata (no evidence-less answer_spans/priority_ranges/scoped_ev).
                    tokens.extend(doc_ids[:remaining])
                    break
                else:
                    max_start = len(doc_ids) - remaining
                    slice_start = rng.randint(0, max_start) if max_start > 0 else 0
                    seg = doc_ids[slice_start : slice_start + remaining]
                    rel_ev: list[tuple[int, int]] = []
                    for e_lo, e_hi in ev_spans:
                        lo = max(0, e_lo - slice_start)
                        hi = min(len(seg), e_hi - slice_start)
                        if hi > lo:
                            rel_ev.append((lo, hi))
                    _append_ev(rel_ev, base_off=base_off, q_lo=base_off, q_hi=base_off + len(seg))
                tokens.extend(seg)
                break

            base_off = len(tokens)
            tokens.extend(doc_ids)
            if q_tok_start is not None:
                priority_ranges.append((base_off + q_tok_start, base_off + len(doc_ids)))
            if ans_tok_span is not None:
                mapped_ans = (base_off + ans_tok_span[0], base_off + ans_tok_span[1])
                answer_spans.append(mapped_ans)
                priority_ranges.append(mapped_ans)
            q_lo_rel = q_tok_start if q_tok_start is not None else (ans_tok_span[0] if ans_tok_span is not None else 0)
            _append_ev(ev_spans, base_off=base_off, q_lo=base_off + q_lo_rel, q_hi=base_off + len(doc_ids))
            if len(tokens) + len(self.sep_ids) < seq_len:
                tokens.extend(self.sep_ids)

        if len(tokens) < seq_len:
            raise RuntimeError(
                f"RealProseCorpus could not assemble {seq_len} tokens after {attempts} attempts "
                f"(only {len(tokens)} tokens available)."
            )
        return _finish(tokens)


# ---------------------------------------------------------------------------
# Freezing, Verification & Qwen4 Model Loading
# ---------------------------------------------------------------------------


def discover_named_qsa_attention_modules(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """Discover all QSA attention modules paired with their canonical `named_modules()` path."""
    found_mods = discover_qsa_attention_modules(model)
    id_set = {id(m) for m in found_mods}
    named: list[tuple[str, nn.Module]] = []
    seen: set[int] = set()
    for name, mod in model.named_modules():
        if id(mod) in id_set and id(mod) not in seen:
            seen.add(id(mod))
            named.append((name, mod))
    return named


def freeze_backbone_unfreeze_indexers(
    model: nn.Module,
    *,
    indexer_fp32_weights: bool = True,
) -> tuple[list[tuple[str, nn.Module]], dict[str, Any]]:
    """Freeze 100% of backbone parameters and unfreeze ONLY the discovered `QSAIndexer` modules."""
    for param in model.parameters():
        param.requires_grad_(False)

    qsa_modules = discover_named_qsa_attention_modules(model)
    if not qsa_modules:
        raise RuntimeError(
            "No QSA attention modules with `.indexer` discovered on model; cannot run QSAIndexer distillation."
        )

    orig_dtypes: dict[str, torch.dtype] = {}
    trainable_param_ids: set[int] = set()
    for attn_name, attn in qsa_modules:
        indexer = attn.indexer
        for p_name, param in indexer.named_parameters():
            full_name = f"{attn_name}.indexer.{p_name}" if attn_name else f"indexer.{p_name}"
            orig_dtypes[full_name] = param.dtype
        if indexer_fp32_weights:
            indexer.to(dtype=torch.float32)
        for param in indexer.parameters():
            param.requires_grad_(True)
            trainable_param_ids.add(id(param))

    stats = assert_only_indexers_trainable(model, expected_trainable_ids=trainable_param_ids)
    stats["num_qsa_layers"] = len(qsa_modules)
    stats["orig_dtypes"] = orig_dtypes

    # Keep entire backbone in eval mode; only the 10 QSAIndexer modules are in train mode.
    model.eval()
    for _, attn in qsa_modules:
        attn.indexer.train()

    return qsa_modules, stats


def assert_only_indexers_trainable(
    model: nn.Module,
    *,
    expected_trainable_ids: set[int] | None = None,
) -> dict[str, Any]:
    """Fail loudly if ANY non-indexer backbone parameter has `requires_grad=True`."""
    if expected_trainable_ids is None:
        qsa_modules = discover_named_qsa_attention_modules(model)
        expected_trainable_ids = {
            id(p) for _, attn in qsa_modules for p in attn.indexer.parameters()
        }

    trainable_params = 0
    total_params = 0
    trainable_names: list[str] = []
    offending: list[str] = []

    for name, param in model.named_parameters():
        numel = int(param.numel())
        total_params += numel
        if param.requires_grad:
            trainable_params += numel
            trainable_names.append(name)
            if id(param) not in expected_trainable_ids or "indexer" not in name.lower():
                offending.append(name)

    if offending:
        raise RuntimeError(
            f"Frozen-backbone invariant VIOLATED! {len(offending)} non-indexer parameter(s) are "
            f"trainable: {offending[:8]}"
        )
    if trainable_params <= 0:
        raise RuntimeError("No trainable QSAIndexer parameters found after freezing backbone.")

    return {
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_tensors": len(trainable_names),
        "trainable_names": trainable_names,
    }


def resolve_text_backbone(model: nn.Module) -> nn.Module:
    """Resolve the underlying transformer backbone (`.model` or `.model.language_model`) cleanly."""
    base = getattr(model, "model", model)
    if hasattr(base, "language_model") and hasattr(base.language_model, "layers"):
        return base.language_model
    return base


def build_split_layer_device_map(
    config: Any,
    split_layer: int,
    *,
    primary_device: torch.device | str = "cuda:0",
    secondary_device: torch.device | str = "cuda:1",
) -> dict[str, str]:
    """Build explicit 2-GPU pipeline device map keeping PLE/Engram `ngram_embedding` on CPU.

    Places `embed_tokens`, `rotary_emb`, and `layers[0 .. split_layer - 1]` on `primary_device`,
    `layers[split_layer .. num_hidden_layers - 1]`, `norm`, `hyper_connection_mixer`, and
    `lm_head` on `secondary_device`, and PLE `ngram_embedding` strictly on `"cpu"`.
    """
    text_cfg = getattr(config, "text_config", config)
    num_layers = int(getattr(text_cfg, "num_hidden_layers", 0) or 0)
    if num_layers < 2:
        raise ValueError(f"split_layer requires num_hidden_layers >= 2, got {num_layers}")
    if isinstance(split_layer, bool) or not isinstance(split_layer, int) or not (0 < split_layer < num_layers):
        raise ValueError(
            f"split_layer must satisfy 0 < split_layer < {num_layers}, got {split_layer!r}"
        )

    dev0 = str(torch.device(primary_device))
    dev1 = str(torch.device(secondary_device))
    dm: dict[str, str] = {
        "model.embed_tokens": dev0,
        "model.rotary_emb": dev0,
    }
    ple_layer_ids = [int(x) for x in (getattr(text_cfg, "ple_layer_ids", None) or [])]
    # Note: Qwen4 config `ple_layer_ids` uses 1-based layer numbering (e.g. `[2]` -> layer index 1).
    ple_zero_based = {max(0, lid - 1) for lid in ple_layer_ids}

    for layer_idx in range(num_layers):
        layer_dev = dev0 if layer_idx < split_layer else dev1
        dm[f"model.layers.{layer_idx}"] = layer_dev
        if layer_idx in ple_zero_based:
            dm[f"model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding"] = "cpu"

    dm["model.hyper_connection_mixer"] = dev1
    dm["model.norm"] = dev1
    dm["lm_head"] = dev1
    return dm


_FastNF4MoEExperts = FastNF4MoEExperts


def wrap_module_for_device(mod: nn.Module, target_device: torch.device | str) -> None:
    """Wrap `mod.forward` to align incoming tensor/tuple inputs to `target_device` and set active CUDA device."""
    dst = torch.device(target_device)
    orig_fwd = mod.forward

    def _aligned_fwd(*args: Any, _orig: Any = orig_fwd, _dst: torch.device = dst, **kwargs: Any) -> Any:
        new_args = tuple(
            a.to(_dst) if isinstance(a, torch.Tensor) and a.device != _dst else a for a in args
        )
        new_kwargs: dict[str, Any] = {}
        for k, v in kwargs.items():
            if k == "position_embeddings" and isinstance(v, tuple):
                new_kwargs[k] = tuple(
                    t.to(_dst) if isinstance(t, torch.Tensor) and t.device != _dst else t for t in v
                )
            elif isinstance(v, torch.Tensor) and v.device != _dst:
                new_kwargs[k] = v.to(_dst)
            else:
                new_kwargs[k] = v
        dev_ctx = torch.cuda.device(_dst) if _dst.type == "cuda" else contextlib.nullcontext()
        with dev_ctx:
            return _orig(*new_args, **new_kwargs)

    mod.forward = _aligned_fwd  # type: ignore[method-assign]


def _install_split_layer_device_guards(
    model: nn.Module,
    *,
    split_layer: int,
    secondary_device: torch.device,
) -> int:
    """Install cross-GPU alignment guards on `layers[split_layer:]`, tail norms/mixer, and `lm_head`."""
    backbone = resolve_text_backbone(model)
    layers = getattr(backbone, "layers", None)
    if layers is None:
        raise RuntimeError(f"Cannot locate `.layers` on backbone {type(backbone).__name__} for split_layer={split_layer}")
    n_layers = len(layers)
    if not (0 < split_layer < n_layers):
        raise ValueError(f"split_layer must satisfy 0 < split_layer < {n_layers}, got {split_layer}")

    wrapped = 0
    for idx in range(split_layer, n_layers):
        wrap_module_for_device(layers[idx], secondary_device)
        wrapped += 1
    for attr in ("hyper_connection_mixer", "norm"):
        sub = getattr(backbone, attr, None)
        if isinstance(sub, nn.Module):
            wrap_module_for_device(sub, secondary_device)
            wrapped += 1
    lm_head = getattr(model, "lm_head", None)
    if isinstance(lm_head, nn.Module):
        wrap_module_for_device(lm_head, secondary_device)
        wrapped += 1
    return wrapped


def _get_parent_and_leaf(root: nn.Module, dotted: str) -> tuple[nn.Module, str]:
    parts = dotted.split(".")
    cur: Any = root
    for part in parts[:-1]:
        cur = getattr(cur, part)
    return cur, parts[-1]


def _resolve_local_snapshot_dir(model_ref: str) -> Path:
    p = Path(model_ref)
    if p.is_dir() and (p / "model.safetensors.index.json").is_file():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_ref))


def _load_split_qwen4_streaming_nf4(
    cfg: IndexerDistillConfig,
    config: Any,
    *,
    primary_device: torch.device,
    secondary_device: torch.device,
) -> tuple[nn.Module, int]:
    """Stream-load Qwen4-35B-A3B across 2 GPUs with per-expert NF4 & CPU PLE (zero >24 GB peak!)."""
    from safetensors import safe_open
    from transformers.models.qwen4_moe import modeling_qwen4_moe as mq

    assert cfg.split_layer is not None
    split_layer = int(cfg.split_layer)
    text_cfg = getattr(config, "text_config", config)
    n_layers = int(text_cfg.num_hidden_layers)

    # Validate split_layer and build canonical map for logging.
    dm_plan = build_split_layer_device_map(
        config,
        split_layer,
        primary_device=primary_device,
        secondary_device=secondary_device,
    )
    logger.info(
        "Streaming split-layer load (%d entries: layers 0..%d -> %s, layers %d..%d + tail -> %s, PLE -> cpu, experts_in_4bit=%s)",
        len(dm_plan),
        split_layer - 1,
        primary_device,
        split_layer,
        n_layers - 1,
        secondary_device,
        cfg.experts_in_4bit,
    )

    snap = _resolve_local_snapshot_dir(cfg.model)

    def _layer_device(layer_idx: int) -> torch.device:
        return primary_device if layer_idx < split_layer else secondary_device

    # 1. Construct skeleton on meta device (0 bytes RAM/VRAM).
    with torch.device("meta"):
        model = mq.Qwen4MoeForCausalLM(text_cfg)

    # 2. Replace 3D MoE experts with per-expert NF4 modules when experts_in_4bit=True.
    if cfg.experts_in_4bit and primary_device.type == "cuda":
        for layer_idx in range(n_layers):
            layer = model.model.layers[layer_idx]
            old_exp = layer.mlp.experts
            layer.mlp.experts = _FastNF4MoEExperts(
                num_experts=old_exp.num_experts,
                hidden_dim=old_exp.hidden_dim,
                intermediate_dim=old_exp.intermediate_dim,
                act_fn=old_exp.act_fn,
                device=_layer_device(layer_idx),
            )

    # 3. Materialize rotary_emb (using already-configured text_cfg RoPE!) and deterministic PLE buffers.
    model.model.rotary_emb = mq.Qwen4MoeTextRotaryEmbedding(text_cfg).to(primary_device)
    ple_meta_shape: tuple[int, int] | None = None
    ple_layer_idx: int | None = None
    for layer_idx, layer in enumerate(model.model.layers):
        if getattr(layer, "ple", None) is not None:
            ple_layer_idx = layer_idx
            ple_dev = _layer_device(layer_idx)
            ple_emb = layer.ple.ple_embedding
            ple_meta_shape = tuple(int(x) for x in ple_emb.ngram_embedding.weight.shape)
            ple_emb.register_buffer(
                "ngram_heads_vocab_sizes",
                torch.tensor(ple_emb.head_vocab_sizes, dtype=torch.long, device=ple_dev),
                persistent=True,
            )
            ple_emb.register_buffer(
                "ngram_heads_offsets",
                torch.tensor(ple_emb.head_offsets, dtype=torch.long, device=ple_dev),
                persistent=True,
            )
            ple_emb.register_buffer(
                "layer_multipliers",
                mq._build_layer_multipliers(
                    ple_emb.unigram_vocab_size,
                    ple_emb.ngram_size,
                    ple_emb.ple_layer_index,
                    ple_emb.seed,
                ).to(device=ple_dev),
                persistent=True,
            )

    ple_cpu_table: torch.Tensor | None = None
    if ple_meta_shape is not None:
        logger.info(
            "Pre-allocating CPU PLE ngram_embedding %s BF16 (%.2f GiB)...",
            ple_meta_shape,
            ple_meta_shape[0] * ple_meta_shape[1] * 2 / (1024.0**3),
        )
        ple_cpu_table = torch.empty(ple_meta_shape, dtype=torch.bfloat16, device="cpu")

    # 4. Stream safetensors shards sequentially, dropping finished shards from OS page cache
    #    via POSIX_FADV_DONTNEED so Linux never swaps out the 38 GiB CPU PLE table.
    idx_data = json.loads((snap / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx_data["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for ckpt_key, shard_name in weight_map.items():
        by_shard.setdefault(shard_name, []).append(ckpt_key)

    ngram_shard_re = re.compile(r"ngram_embedding\.shard_(\d+)\.weight$")
    ngram_shard_rows: dict[int, int] = {}
    for shard_name, keys in sorted(by_shard.items()):
        if not any("ngram_embedding.shard_" in k for k in keys):
            continue
        with open(snap / shard_name, "rb") as fh:
            hlen = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hlen))
        for k in keys:
            m = ngram_shard_re.search(k)
            if m:
                ngram_shard_rows[int(m.group(1))] = int(hdr[k]["shape"][0])

    ngram_offsets: dict[int, int] = {}
    cur_row = 0
    for k_idx in sorted(ngram_shard_rows):
        ngram_offsets[k_idx] = cur_row
        cur_row += ngram_shard_rows[k_idx]
    if ple_meta_shape is not None and cur_row != ple_meta_shape[0]:
        raise RuntimeError(f"PLE shard rows {cur_row} != expected {ple_meta_shape[0]}")

    layer_re = re.compile(r"^model\.layers\.(\d+)\.")

    def _target_dev_for_key(model_key: str) -> torch.device:
        m = layer_re.match(model_key)
        if m:
            return _layer_device(int(m.group(1)))
        if model_key.startswith("model.embed_tokens"):
            return primary_device
        return secondary_device

    n_shards = len(by_shard)
    n_experts_quantized = 0
    for shard_i, (shard_name, keys) in enumerate(sorted(by_shard.items()), start=1):
        shard_path = snap / shard_name
        with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
            for ckpt_key in keys:
                if ckpt_key.startswith(("model.visual.", "mtp.")):
                    continue
                model_key = (
                    "model." + ckpt_key[len("model.language_model.") :]
                    if ckpt_key.startswith("model.language_model.")
                    else ckpt_key
                )

                m_ng = ngram_shard_re.search(model_key)
                if m_ng and ple_cpu_table is not None:
                    row0 = ngram_offsets[int(m_ng.group(1))]
                    t_cpu = sf.get_tensor(ckpt_key)
                    ple_cpu_table[row0 : row0 + t_cpu.shape[0]].copy_(t_cpu)
                    del t_cpu
                    continue

                if cfg.experts_in_4bit and primary_device.type == "cuda":
                    if model_key.endswith(".mlp.experts.gate_up_proj"):
                        m_l = layer_re.match(model_key)
                        assert m_l is not None
                        t_cpu = sf.get_tensor(ckpt_key)
                        model.model.layers[int(m_l.group(1))].mlp.experts.load_gate_up_from_bf16(t_cpu)
                        del t_cpu
                        n_experts_quantized += 1
                        continue
                    if model_key.endswith(".mlp.experts.down_proj"):
                        m_l = layer_re.match(model_key)
                        assert m_l is not None
                        t_cpu = sf.get_tensor(ckpt_key)
                        model.model.layers[int(m_l.group(1))].mlp.experts.load_down_from_bf16(t_cpu)
                        del t_cpu
                        n_experts_quantized += 1
                        continue

                parent_mod, leaf = _get_parent_and_leaf(model, model_key)
                t_cpu = sf.get_tensor(ckpt_key)
                dev = _target_dev_for_key(model_key)
                if leaf in parent_mod._parameters:
                    cur_p = parent_mod._parameters[leaf]
                    dst_dtype = (
                        torch.float32
                        if (leaf in ("A_log", "dt_bias") or t_cpu.dtype == torch.float32)
                        else torch.bfloat16
                    )
                    if cur_p is not None and tuple(cur_p.shape) != tuple(t_cpu.shape):
                        raise RuntimeError(
                            f"Shape mismatch on {model_key}: meta={tuple(cur_p.shape)} ckpt={tuple(t_cpu.shape)}"
                        )
                    parent_mod.register_parameter(
                        leaf, nn.Parameter(t_cpu.to(device=dev, dtype=dst_dtype), requires_grad=False)
                    )
                elif leaf in parent_mod._buffers:
                    non_persistent = getattr(parent_mod, "_non_persistent_buffers_set", set())
                    parent_mod.register_buffer(
                        leaf,
                        t_cpu.to(device=dev),
                        persistent=(leaf not in non_persistent),
                    )
                else:
                    raise RuntimeError(f"Unexpected checkpoint key {ckpt_key} -> {model_key}")
                del t_cpu

        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                fd = os.open(str(shard_path), os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
            except OSError:
                pass

        if shard_i % 8 == 0 or shard_i == n_shards:
            g0_gib = torch.cuda.memory_allocated(primary_device) / (1024.0**3) if primary_device.type == "cuda" else 0.0
            g1_gib = torch.cuda.memory_allocated(secondary_device) / (1024.0**3) if secondary_device.type == "cuda" else 0.0
            logger.info(
                "[split load] Shard %d/%d | %s=%.2f GiB | %s=%.2f GiB",
                shard_i,
                n_shards,
                primary_device,
                g0_gib,
                secondary_device,
                g1_gib,
            )

    if ple_cpu_table is not None and ple_layer_idx is not None:
        ple_emb_mod = model.model.layers[ple_layer_idx].ple.ple_embedding.ngram_embedding
        ple_emb_mod.register_parameter("weight", nn.Parameter(ple_cpu_table, requires_grad=False))

    meta_params = [n for n, p in model.named_parameters() if p.is_meta]
    meta_bufs = [n for n, b in model.named_buffers() if b is not None and b.is_meta]
    if meta_params or meta_bufs:
        raise RuntimeError(
            f"Unmaterialized meta tensors remain after split load! params={meta_params[:8]} bufs={meta_bufs[:8]}"
        )

    n_wrapped = _install_split_layer_device_guards(
        model,
        split_layer=split_layer,
        secondary_device=secondary_device,
    )
    logger.info(
        "Split-layer load complete: %d NF4 expert tensors, %d secondary-GPU module guards on %s "
        "(%s=%.2f GiB, %s=%.2f GiB)",
        n_experts_quantized,
        n_wrapped,
        secondary_device,
        primary_device,
        torch.cuda.memory_allocated(primary_device) / (1024.0**3) if primary_device.type == "cuda" else 0.0,
        secondary_device,
        torch.cuda.memory_allocated(secondary_device) / (1024.0**3) if secondary_device.type == "cuda" else 0.0,
    )
    return model, n_experts_quantized


def load_frozen_qwen4_for_indexer_distill(
    cfg: IndexerDistillConfig,
) -> tuple[nn.Module, Any, list[tuple[str, nn.Module]], dict[str, Any], StandaloneRotaryEmbedding | None]:
    """Load Qwen4-35B-A3B with PLE on CPU, 4-bit NF4 frozen MoE experts, native-1x teacher RoPE, and YaRN-4x student RoPE."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    device = resolve_device(cfg.device)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(device)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model, trust_remote_code=cfg.trust_remote_code)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    config = AutoConfig.from_pretrained(cfg.model, trust_remote_code=cfg.trust_remote_code)
    text_cfg = getattr(config, "text_config", config)
    for obj in (config, text_cfg):
        if hasattr(obj, "use_cache"):
            obj.use_cache = False
        if hasattr(obj, "output_router_logits"):
            obj.output_router_logits = False

    # Mandatory teacher-corruption protection:
    # By default (`native_unshifted`), the frozen backbone ALWAYS uses native unstretched 1x RoPE
    # at contiguous positions `0..S-1 <= 1M`, while StandaloneRotaryEmbedding applies YaRN 4x RoPE
    # at PoSE `0..4M` positions ONLY to the student QSAIndexer!
    student_rotary: StandaloneRotaryEmbedding | None = None
    if cfg.teacher_rope_mode == "native_unshifted":
        native_rp = configure_native_rope_on_config(config)
        logger.info("Locked frozen backbone teacher RoPE to unstretched native 1x: %s", native_rp)
    elif cfg.teacher_rope_mode == "same":
        logger.warning(
            "teacher_rope_mode='same' applies stretched YaRN 4x positions to the teacher too — "
            "use default 'native_unshifted' for uncorrupted 1x teacher distillation."
        )
        yarn_rp = configure_yarn_rope_on_config(config, cfg)
        logger.info("Configured shared model rotary_emb with YaRN: %s", yarn_rp)
    else:
        raise ValueError(
            f"Unsupported teacher_rope_mode: {cfg.teacher_rope_mode!r} (expected 'native_unshifted' or 'same')"
        )

    already_quantized_experts = 0
    if cfg.split_layer is not None:
        if device.type != "cuda" or not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            raise RuntimeError(
                f"--split-layer {cfg.split_layer} requires at least 2 CUDA GPUs "
                f"(device={device}, cuda_available={torch.cuda.is_available()}, "
                f"device_count={torch.cuda.device_count() if torch.cuda.is_available() else 0})."
            )
        primary_idx = 0 if device.index is None else int(device.index)
        secondary_idx = 1 if primary_idx == 0 else 0
        primary_dev = torch.device(f"cuda:{primary_idx}")
        secondary_dev = torch.device(f"cuda:{secondary_idx}")
        model, already_quantized_experts = _load_split_qwen4_streaming_nf4(
            cfg,
            config,
            primary_device=primary_dev,
            secondary_device=secondary_dev,
        )
        device = primary_dev
    else:
        ple_kwargs = build_ple_cpu_load_kwargs(
            config,
            target_device=device,
            trust_remote_code=cfg.trust_remote_code,
            max_gpu_memory_gib=cfg.max_gpu_memory_gib,
        )
        if "device_map" in ple_kwargs:
            device_map: str | dict[str, Any] = ple_kwargs["device_map"]
            max_memory: dict[int | str, str] | None = ple_kwargs.get("max_memory")
        else:
            device_map = {"": str(device) if device.type == "cuda" else "cpu"}
            max_memory = None

        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        load_kwargs: dict[str, Any] = {
            "config": config,
            "dtype": dtype,
            "device_map": device_map,
            "trust_remote_code": cfg.trust_remote_code,
            "use_kernels": False,
        }
        if max_memory is not None:
            load_kwargs["max_memory"] = max_memory

        logger.info(
            "Loading frozen backbone %s (dtype=%s, device_map=%s)...",
            cfg.model,
            dtype,
            f"explicit_ple_cpu({len(device_map)} entries)" if isinstance(device_map, dict) else device_map,
        )
        try:
            model = AutoModelForCausalLM.from_pretrained(cfg.model, **load_kwargs)
        except TypeError:
            if "dtype" in load_kwargs:
                load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
            load_kwargs.pop("use_kernels", None)
            model = AutoModelForCausalLM.from_pretrained(cfg.model, **load_kwargs)

        offloaded = ensure_ple_on_cpu(model, execution_device=device)
        logger.info("Verified PLE/Engram CPU offload on %d module(s): %s", len(offloaded), offloaded)

    moe_report = patch_chunked_moe_mlp(model, chunk_size=cfg.moe_chunk_size)
    n_moe = int(moe_report.get("modules", 0))
    if n_moe:
        logger.info("Patched %d sparse MoE MLP block(s) with chunk_size=%d", n_moe, cfg.moe_chunk_size)

    if cfg.teacher_rope_mode == "native_unshifted":
        student_rotary = build_student_rotary_for_model(model, cfg, device=device)
        logger.info(
            "Built student QSAIndexer RoPE (rope_type=%s, rotary_dim=%d, student_rope_theta=%s, "
            "factor=%.2f, beta_fast=%.1f, beta_slow=%.1f, indexer_mscale=%.6f)",
            cfg.rope_type,
            student_rotary.rotary_dim,
            cfg.student_rope_theta if cfg.student_rope_theta is not None else "model_default",
            cfg.yarn_factor,
            cfg.yarn_beta_fast,
            cfg.yarn_beta_slow,
            student_rotary.attention_scaling,
        )

    if cfg.init_indexer is not None:
        loaded_keys = load_indexer_checkpoint(model, cfg.init_indexer)
        logger.info("Loaded init QSAIndexer checkpoint from %s (%d tensors)", cfg.init_indexer, len(loaded_keys))

    use_fp32_idx = bool(cfg.indexer_fp32_weights and cfg.backbone_attn_mode == "dense_sdpa")
    qsa_modules, freeze_stats = freeze_backbone_unfreeze_indexers(
        model,
        indexer_fp32_weights=use_fp32_idx,
    )

    if cfg.experts_in_4bit and device.type == "cuda" and already_quantized_experts == 0:
        n_q_exp = quantize_frozen_moe_experts_4bit(model)
        logger.info(
            "Quantized %d frozen 3D MoE expert tensor(s) to 4-bit NF4 (allocated=%.2f GiB)",
            n_q_exp,
            torch.cuda.memory_allocated(device) / (1024.0**3),
        )

    assert_only_indexers_trainable(model)
    logger.info(
        "Frozen-backbone check PASSED: %d QSA layers | trainable=%s / total=%s (%.4f%%) | indexer_fp32=%s",
        freeze_stats["num_qsa_layers"],
        f"{freeze_stats['trainable_params']:,}",
        f"{freeze_stats['total_params']:,}",
        100.0 * freeze_stats["trainable_params"] / max(1, freeze_stats["total_params"]),
        use_fp32_idx,
    )
    return model, tokenizer, qsa_modules, freeze_stats, student_rotary


# ---------------------------------------------------------------------------
# Exact Native-1x Teacher Attention Mass & Differentiable YaRN-4x Student QSAIndexer Loss
# ---------------------------------------------------------------------------


def _sdpa_causal_gqa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scaling: float | None = None,
) -> torch.Tensor:
    """Memory-bounded exact causal GQA FlashAttention/SDPA (`O(S)` memory, zero `[S, S]` matrix)."""
    n_q = int(query.shape[1])
    n_kv = int(key.shape[1])
    sdpa_kwargs: dict[str, Any] = {"is_causal": True}
    if scaling is not None:
        sdpa_kwargs["scale"] = float(scaling)

    if n_q == n_kv:
        return F.scaled_dot_product_attention(query, key, value, **sdpa_kwargs)

    try:
        return F.scaled_dot_product_attention(query, key, value, enable_gqa=True, **sdpa_kwargs)
    except (TypeError, RuntimeError):
        gqa = n_q // n_kv
        k_rep = key.repeat_interleave(gqa, dim=1)
        v_rep = value.repeat_interleave(gqa, dim=1)
        return F.scaled_dot_product_attention(query, k_rep, v_rep, **sdpa_kwargs)


@torch.no_grad()
def build_causal_evidence_group_mask(
    sampled_q_idx: torch.Tensor,
    num_groups: int,
    evidence_spans: Sequence[tuple[int, int] | tuple[int, int, int, int]],
    *,
    group_size: int = 4,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build strictly causal `[M, G]` bool mask of active evidence groups per sampled query.

    Each entry in `evidence_spans` may be either:
      - `(ev_lo, ev_hi)`: applies to every causal sampled query position `q` after the span.
      - `(ev_lo, ev_hi, q_lo, q_hi)`: scoped strictly to sampled query positions `q_lo <= q < q_hi`
        (e.g., only that document's Question/Answer span, preventing distractor-body contamination
        and cross-document leakage when multiple QA docs are packed into 131K sequences).
    """
    m_q = int(sampled_q_idx.shape[0])
    dev = device if device is not None else sampled_q_idx.device
    causal_ev = torch.zeros((m_q, num_groups), dtype=torch.bool, device=dev)
    if num_groups == 0 or m_q == 0 or not evidence_spans:
        return causal_ev

    q_dev = sampled_q_idx.to(device=dev, dtype=torch.long)
    complete_groups = (q_dev + 1) // group_size
    grp_ids = torch.arange(num_groups, device=dev, dtype=torch.long)

    for span in evidence_spans:
        if len(span) == 4:
            t_lo, t_hi, q_lo, q_hi = span
            q_rows = torch.nonzero((q_dev >= int(q_lo)) & (q_dev < int(q_hi)), as_tuple=False).squeeze(-1)
            if q_rows.numel() == 0:
                continue
        else:
            t_lo, t_hi = span[0], span[1]
            q_rows = None
        g_lo = max(0, int(t_lo) // group_size)
        g_hi = min(num_groups, (max(int(t_hi) - 1, int(t_lo)) // group_size) + 1)
        if g_hi <= g_lo:
            continue
        if q_rows is None:
            causal_ev[:, g_lo:g_hi] = True
        else:
            causal_ev[q_rows, g_lo:g_hi] = True

    causal_ev &= grp_ids[None, :] < complete_groups[:, None]  # [M, G]
    return causal_ev


@torch.no_grad()
def blend_evidence_span_mass(
    p_teacher: torch.Tensor,
    sampled_q_idx: torch.Tensor,
    evidence_spans: Sequence[tuple[int, int] | tuple[int, int, int, int]],
    *,
    group_size: int = 4,
    alpha: float = 0.0,
) -> torch.Tensor:
    """Optionally blend explicit causal positive mass onto known evidence spans."""
    if alpha <= 0.0 or not evidence_spans:
        return p_teacher
    alpha_f = max(0.0, min(1.0, float(alpha)))
    _bsz, m_q, num_groups = p_teacher.shape
    if num_groups == 0 or m_q == 0:
        return p_teacher

    causal_ev = build_causal_evidence_group_mask(
        sampled_q_idx,
        num_groups,
        evidence_spans,
        group_size=group_size,
        device=p_teacher.device,
    )
    ev_counts = causal_ev.float().sum(dim=-1, keepdim=True)  # [M, 1]
    if not bool((ev_counts > 0.0).any().item()):
        return p_teacher
    has_ev = (ev_counts > 0.0)[None, :, :]  # [1, M, 1]
    p_ev = causal_ev.float() / ev_counts.clamp_min(1.0)  # [M, G]
    return torch.where(has_ev, (1.0 - alpha_f) * p_teacher + alpha_f * p_ev[None, :, :], p_teacher)


@torch.no_grad()
def compute_teacher_group_distribution_from_qk(
    query_sampled: torch.Tensor,
    key_all: torch.Tensor,
    sampled_q_idx: torch.Tensor,
    *,
    scaling: float,
    group_size: int = 4,
    query_chunk_size: int = 128,
    head_agg: str = "mean",
    teacher_temperature: float = 1.0,
    evidence_spans: Sequence[tuple[int, int] | tuple[int, int, int, int]] = (),
    evidence_boost_alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact chunked causal teacher attention mass aggregated onto complete groups.

    Args:
        query_sampled: Rotated teacher queries at `sampled_q_idx`, shape `[B, H_q, M, D]`.
        key_all: Rotated teacher keys for full sequence, shape `[B, H_kv, S, D]`.
        sampled_q_idx: 1D `long` tensor of length `M` with token indices in `[0, S)`.
        scaling: Dot-product scaling (`head_dim ** -0.5`).
        group_size: QSA compression ratio (4 on Qwen4).
        query_chunk_size: Bounds FP32 teacher logits to `[B, H_q, query_chunk_size, S]`.
        head_agg: `"mean"` (sum-normalized mean over heads, arXiv:2512.02556), `"max"`, or `"mean_max"`.
        teacher_temperature: Optional temperature dividing logits (default `1.0`).
        evidence_spans: Optional `(tok_start, tok_end)` evidence spans for positive-mass blending.
        evidence_boost_alpha: Optional blend weight in `[0, 1]` onto causal `evidence_spans`.

    Returns:
        `(p_teacher, valid_rows)` where `p_teacher` has shape `[B, M, S // group_size]` in FP32
        (summing to `1.0` over causal complete groups on every valid row) and `valid_rows` has
        shape `[B, M]` (`bool`).
    """
    if head_agg not in ("mean", "max", "mean_max"):
        raise ValueError(f"Unsupported head_agg: {head_agg!r} (expected 'mean', 'max', or 'mean_max')")
    if query_chunk_size < 1:
        raise ValueError(f"query_chunk_size must be >= 1, got {query_chunk_size}")
    if teacher_temperature <= 0.0:
        raise ValueError(f"teacher_temperature must be > 0, got {teacher_temperature}")

    bsz, h_q, m_q, head_dim = query_sampled.shape
    _, h_kv, seq_len, _ = key_all.shape
    gqa = h_q // h_kv
    device = query_sampled.device
    num_groups = seq_len // group_size
    usable_len = num_groups * group_size

    p_teacher = torch.zeros((bsz, m_q, num_groups), dtype=torch.float32, device=device)
    valid_rows = torch.zeros((bsz, m_q), dtype=torch.bool, device=device)
    if num_groups == 0 or m_q == 0:
        return p_teacher, valid_rows

    eff_scale = float(scaling) / float(teacher_temperature)
    q_idx_dev = sampled_q_idx.to(device=device, dtype=torch.long)
    k_pos = torch.arange(seq_len, device=device, dtype=torch.long)
    grp_ids = torch.arange(num_groups, device=device, dtype=torch.long)

    q_grouped = query_sampled.view(bsz, h_kv, gqa, m_q, head_dim)
    k_t = key_all.transpose(-1, -2).unsqueeze(2)  # [B, H_kv, 1, D, S]

    for qs in range(0, m_q, query_chunk_size):
        qe = min(m_q, qs + query_chunk_size)
        c_len = qe - qs
        q_c = q_grouped[:, :, :, qs:qe, :]
        logits = torch.matmul(q_c, k_t.to(dtype=q_c.dtype)).float() * eff_scale  # [B, H_kv, G, C, S]

        q_pos_c = q_idx_dev[qs:qe]
        causal_invalid = k_pos[None, :] > q_pos_c[:, None]  # [C, S]
        logits = logits.masked_fill(causal_invalid[None, None, None, :, :], float("-inf"))
        probs = torch.softmax(logits, dim=-1).reshape(bsz, h_q, c_len, seq_len)
        del logits

        if head_agg == "mean":
            p_tok = probs.mean(dim=1)
        elif head_agg == "max":
            p_tok = probs.amax(dim=1)
        else:
            p_m = probs.mean(dim=1)
            p_x = probs.amax(dim=1)
            p_x = p_x / p_x.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            p_tok = 0.5 * p_m + 0.5 * p_x
        del probs

        p_grp = p_tok[:, :, :usable_len].view(bsz, c_len, num_groups, group_size).sum(dim=-1)
        del p_tok

        complete_groups = (q_pos_c + 1) // group_size  # [C]
        valid_grp = grp_ids[None, :] < complete_groups[:, None]  # [C, num_groups]
        p_grp = p_grp.masked_fill(~valid_grp[None, :, :], 0.0)

        mass = p_grp.sum(dim=-1, keepdim=True)
        row_ok = (complete_groups[None, :] > 0) & (mass.squeeze(-1) > 1e-9)
        p_grp_norm = torch.where(
            row_ok.unsqueeze(-1),
            p_grp / mass.clamp_min(1e-12),
            torch.zeros_like(p_grp),
        )
        p_teacher[:, qs:qe, :] = p_grp_norm
        valid_rows[:, qs:qe] = row_ok

    if evidence_spans and evidence_boost_alpha > 0.0:
        p_teacher = blend_evidence_span_mass(
            p_teacher,
            q_idx_dev,
            evidence_spans,
            group_size=group_size,
            alpha=evidence_boost_alpha,
        )

    return p_teacher, valid_rows


@torch.no_grad()
def compute_teacher_group_distribution(
    attn: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    sampled_q_idx: torch.Tensor,
    *,
    group_size: int = 4,
    query_chunk_size: int = 128,
    head_agg: str = "mean",
    teacher_temperature: float = 1.0,
    evidence_spans: Sequence[tuple[int, int] | tuple[int, int, int, int]] = (),
    evidence_boost_alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute teacher group attention distribution directly from a frozen QSA attention module."""
    bsz, seq_len, _ = hidden_states.shape
    head_dim = int(attn.head_dim)
    scaling = float(getattr(attn, "scaling", head_dim**-0.5))
    rope_fn = _resolve_rope_fn(attn)
    cos, sin = position_embeddings
    q_idx_dev = sampled_q_idx.to(device=hidden_states.device, dtype=torch.long)

    h_q = hidden_states[:, q_idx_dev, :]
    q_raw, _gate = torch.chunk(
        attn.q_proj(h_q).view(bsz, q_idx_dev.shape[0], -1, head_dim * 2),
        2,
        dim=-1,
    )
    q_normed = attn.q_norm(q_raw).transpose(1, 2)
    q_rot = rope_fn(
        q_normed,
        cos=cos[:, q_idx_dev, :],
        sin=sin[:, q_idx_dev, :],
        unsqueeze_dim=1,
    )

    k_raw = attn.k_proj(hidden_states).view(bsz, seq_len, -1, head_dim)
    k_normed = attn.k_norm(k_raw).transpose(1, 2)
    k_rot = rope_fn(k_normed, cos=cos, sin=sin, unsqueeze_dim=1)

    return compute_teacher_group_distribution_from_qk(
        q_rot,
        k_rot,
        q_idx_dev,
        scaling=scaling,
        group_size=group_size,
        query_chunk_size=query_chunk_size,
        head_agg=head_agg,
        teacher_temperature=teacher_temperature,
        evidence_spans=evidence_spans,
        evidence_boost_alpha=evidence_boost_alpha,
    )


def compute_student_indexer_scores(
    indexer: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    sampled_q_idx: torch.Tensor,
    *,
    relu_leak: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Differentiable exact `Qwen4MoeTextQSAIndexer` scoring over `M` queries and all complete groups.

    Matches `modeling_qwen4_moe.py:1325-1357` and `vllm/models/qwen4_exp/nvidia/qsa_indexer.py`:
      - `index_qk_proj` split into `q` (`[B, M, H_idx, D_idx]`) and `k` (`[B, usable_len, D_idx]`)
      - `q_layernorm` + partial RoPE (`rotary_dim=64 / 128 = 50% RoPE`) at `sampled_q_idx`
      - 4-token mean-pooled `k` -> `k_layernorm` -> partial RoPE at group-start `cos[:, 4g], sin[:, 4g]`
      - `scores = ReLU(q_fp32 @ k_fp32^T).sum(dim=-2) / sqrt(index_head_dim)`

    Returns:
        `(student_scores [B, M, G] FP32, valid_grp [M, G] bool, active_head_frac float)`.
    """
    bsz, seq_len, _ = hidden_states.shape
    device = hidden_states.device
    index_n_heads = int(indexer.index_n_heads)
    index_kv_heads = int(indexer.index_kv_heads)
    index_head_dim = int(indexer.index_head_dim)
    group_size = int(indexer.compress_ratio)
    if index_kv_heads != 1:
        raise ValueError(f"QSAIndexer distillation requires index_kv_heads == 1, got {index_kv_heads}")

    num_groups = seq_len // group_size
    usable_len = num_groups * group_size
    q_idx_dev = sampled_q_idx.to(device=device, dtype=torch.long)
    m_q = int(q_idx_dev.shape[0])

    idx_dtype = next(indexer.parameters()).dtype
    h_in = hidden_states.detach().to(dtype=idx_dtype)
    cos_raw, sin_raw = position_embeddings
    cos = cos_raw.detach().to(device=device, dtype=idx_dtype)
    sin = sin_raw.detach().to(device=device, dtype=idx_dtype)
    if cos.shape[0] == 1 and bsz > 1:
        cos = cos.expand(bsz, -1, -1)
        sin = sin.expand(bsz, -1, -1)

    q_dim = index_n_heads * index_head_dim
    k_dim = index_kv_heads * index_head_dim
    proj = indexer.index_qk_proj
    if isinstance(proj, nn.Linear) and proj.out_features == q_dim + k_dim:
        w = proj.weight
        b = proj.bias
        q_raw = F.linear(h_in[:, q_idx_dev, :], w[:q_dim], None if b is None else b[:q_dim])
        k_raw = F.linear(
            h_in[:, :usable_len, :],
            w[q_dim : q_dim + k_dim],
            None if b is None else b[q_dim : q_dim + k_dim],
        )
    else:
        q_raw = proj(h_in[:, q_idx_dev, :])[..., :q_dim]
        k_raw = proj(h_in[:, :usable_len, :])[..., q_dim : q_dim + k_dim]

    rope_fn = _resolve_rope_fn(indexer)
    q = indexer.q_layernorm(q_raw.reshape(bsz, m_q, index_n_heads, index_head_dim))
    q = rope_fn(q, cos=cos[:, q_idx_dev, :], sin=sin[:, q_idx_dev, :], unsqueeze_dim=2)

    k_groups = k_raw.reshape(bsz, num_groups, group_size, index_head_dim)
    k_pooled = k_groups.float().mean(dim=2).to(dtype=k_raw.dtype)
    k_comp = indexer.k_layernorm(k_pooled)
    cos_g0 = cos[:, :usable_len:group_size, :]
    sin_g0 = sin[:, :usable_len:group_size, :]
    k_comp = rope_fn(k_comp.unsqueeze(2), cos=cos_g0, sin=sin_g0, unsqueeze_dim=2).squeeze(2)

    raw_dots = torch.matmul(q.float(), k_comp.transpose(-1, -2).float().unsqueeze(1))
    with torch.no_grad():
        active_head_frac = float((raw_dots > 0.0).float().mean().item()) if raw_dots.numel() else 0.0

    if relu_leak > 0.0:
        activated = F.leaky_relu(raw_dots, negative_slope=float(relu_leak))
    else:
        activated = F.relu(raw_dots)
    student_scores = activated.sum(dim=-2) / math.sqrt(index_head_dim)  # [B, M, G]

    complete_groups = (q_idx_dev + 1) // group_size
    grp_ids = torch.arange(num_groups, device=device, dtype=torch.long)
    valid_grp = grp_ids[None, :] < complete_groups[:, None]  # [M, G]
    return student_scores, valid_grp, active_head_frac


@torch.no_grad()
def compute_background_mask(
    p_clean: torch.Tensor,
    valid_grp_3d: torch.Tensor,
    *,
    bg_quantile: float = 0.90,
    max_fg_groups: int | None = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Identify the bottom-`bg_quantile` (default 90%) teacher-mass causally valid groups per query.

    Returns `(bg_mask, fg_mask)` both of shape `[B, M, G]` (`bool`), disjoint subsets of
    `valid_grp_3d` so that every valid row with >= 2 visible groups has at least 1 foreground
    (top-`1 - bg_quantile`, capped at `max_fg_groups` when `G > max_fg_groups`) group and the
    remaining visible groups marked as background.
    """
    q_frac = max(0.05, min(0.99, float(bg_quantile)))
    # Rank visible groups by teacher probability descending; bottom `q_frac` are background.
    # Invalid groups get `-1.0` so they sort strictly after all valid groups (`p >= 0.0`).
    n_vis = valid_grp_3d.sum(dim=-1, keepdim=True)  # [B, M, 1]
    fg_count = torch.clamp(torch.ceil(n_vis.float() * (1.0 - q_frac)).long(), min=1)
    if max_fg_groups is not None and int(max_fg_groups) > 0 and p_clean.shape[-1] > int(max_fg_groups):
        fg_count = torch.clamp(fg_count, max=int(max_fg_groups))
    # Never mark all groups as foreground when n_vis >= 2; when n_vis <= 1, bg_mask stays empty.
    fg_count = torch.where(n_vis >= 2, torch.minimum(fg_count, n_vis - 1), n_vis)

    p_for_sort = p_clean.masked_fill(~valid_grp_3d, -1.0)
    order = torch.argsort(p_for_sort, dim=-1, descending=True)  # [B, M, G]
    ranks = torch.empty_like(order)
    rank_vals = torch.arange(p_clean.shape[-1], device=p_clean.device).expand_as(order)
    ranks.scatter_(dim=-1, index=order, src=rank_vals)

    fg_mask = valid_grp_3d & (ranks < fg_count)
    bg_mask = valid_grp_3d & (ranks >= fg_count)
    return bg_mask, fg_mask


def compute_indexer_distill_loss(
    student_scores: torch.Tensor,
    p_teacher: torch.Tensor,
    valid_grp: torch.Tensor,
    valid_rows: torch.Tensor,
    *,
    student_temperature: float = 1.0,
    bg_margin_weight: float = 0.1,
    bg_quantile: float = 0.90,
    bg_score_floor: float = 0.0,
    bg_margin: float = 1.0,
    bg_margin_hinge_ratio: float = 0.5,
    bg_top_pos: int = 32,
    bg_hard_neg: int = 64,
    recall_k: int = 512,
    evidence_group_mask: torch.Tensor | None = None,
    complete_groups: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact `KL(p_teacher || softmax(student_scores / temp))` + background ReLU suppression + margin loss.

    Why both terms are required at 4M (`Context Competition`, `arXiv:2611.04169`):
      - `KL(p_teacher || softmax(s / tau))` aligns the relative probability mass of the student
        to the uncorrupted native-1x teacher attention distribution (dense warm-up KL distillation,
        `arXiv:2512.02556`, Eq. 2), but `softmax` is shift-invariant and leaves positive background
        `ReLU` noise unsuppressed.
      - `bg_margin_loss` breaks shift invariance by:
          (a) penalizing positive `QSAIndexer` `ReLU` scores above `bg_score_floor` on BOTH the
              bulk mean and the extreme-value top-`bg_hard_neg` tail of the bottom-90% teacher-mass
              blocks (preventing 962,500-block noise tails from flooding top-1024 at 3.85M), and
          (b) enforcing a positive score margin (`pos_score - hard_bg_score >= bg_margin`) between
              the top teacher-mass blocks and the highest-scoring background distractors.
    """
    if student_temperature <= 0.0:
        raise ValueError(f"student_temperature must be > 0, got {student_temperature}")

    bsz, m_q, num_groups = student_scores.shape
    valid_grp_3d = valid_grp[None, :, :].expand(bsz, m_q, num_groups)

    if not bool(valid_rows.any().item()) or num_groups == 0:
        zero = student_scores.sum() * 0.0
        return zero, {
            "kl_loss": 0.0,
            "bg_suppress_loss": 0.0,
            "bg_hinge_loss": 0.0,
            "bg_margin_loss": 0.0,
            "total_loss": 0.0,
            "bg_mean_score": 0.0,
            "bg_max_score": 0.0,
            "pos_mean_score": 0.0,
            "mass_captured_at_k": 0.0,
            "top16_recall_at_k": 0.0,
            "valid_queries": 0.0,
        }

    scaled = student_scores / float(student_temperature)
    masked_logits = scaled.masked_fill(~valid_grp_3d, float("-inf"))
    row_has_any = valid_grp_3d.any(dim=-1, keepdim=True)
    safe_logits = torch.where(row_has_any, masked_logits, torch.zeros_like(masked_logits))
    log_q = torch.log_softmax(safe_logits, dim=-1)
    safe_log_q = torch.where(valid_grp_3d, log_q, torch.zeros_like(log_q))

    p_clean = torch.where(valid_grp_3d, p_teacher, torch.zeros_like(p_teacher))
    p_log_p = torch.where(p_clean > 0.0, p_clean * p_clean.clamp_min(1e-12).log(), torch.zeros_like(p_clean))
    teacher_entropy = -p_log_p.sum(dim=-1)
    cross_entropy = -(p_clean * safe_log_q).sum(dim=-1)
    kl_per_row = (cross_entropy - teacher_entropy).clamp_min(0.0)
    kl_loss = kl_per_row[valid_rows].mean()

    # Background-suppression & negative-margin auxiliary loss on bottom-`bg_quantile` teacher-mass blocks.
    bg_mask, fg_mask = compute_background_mask(p_clean, valid_grp_3d, bg_quantile=bg_quantile)
    active_bg_mask = bg_mask & valid_rows.unsqueeze(-1)
    active_fg_mask = fg_mask & valid_rows.unsqueeze(-1)

    ev_mask_3d: torch.Tensor | None = None
    if evidence_group_mask is not None:
        ev_raw = evidence_group_mask.to(device=student_scores.device, dtype=torch.bool)
        if ev_raw.dim() == 2:
            ev_raw = ev_raw.unsqueeze(0).expand(bsz, m_q, num_groups)
        ev_mask_3d = ev_raw & valid_grp_3d & valid_rows.unsqueeze(-1)
        # Exempt causal evidence blocks from background suppression and promote them to foreground.
        active_bg_mask = active_bg_mask & (~ev_mask_3d)
        active_fg_mask = active_fg_mask | ev_mask_3d

    bg_suppress_loss = student_scores.new_zeros(())
    bg_hinge_loss = student_scores.new_zeros(())
    bg_margin_loss = student_scores.new_zeros(())

    if bool(active_bg_mask.any().item()):
        k_neg = min(int(bg_hard_neg), max(1, num_groups - 1))
        bg_scores_only = student_scores.masked_fill(~active_bg_mask, float("-inf"))
        hard_bg_scores, _ = torch.topk(bg_scores_only, k=k_neg, dim=-1)  # [B, M, k_neg]
        hard_bg_valid = torch.isfinite(hard_bg_scores) & valid_rows.unsqueeze(-1)

        if bg_margin_weight > 0.0:
            # (a) Direct ReLU background noise suppression: bulk mean + extreme-value hard tail.
            bg_excess = F.relu(student_scores - float(bg_score_floor))
            l_bg_bulk = bg_excess[active_bg_mask].pow(2).mean()
            if bool(hard_bg_valid.any().item()):
                safe_hard_bg = torch.where(hard_bg_valid, hard_bg_scores, torch.zeros_like(hard_bg_scores))
                l_bg_tail = F.relu(safe_hard_bg - float(bg_score_floor))[hard_bg_valid].pow(2).mean()
                bg_suppress_loss = 0.5 * l_bg_bulk + 0.5 * l_bg_tail
            else:
                bg_suppress_loss = l_bg_bulk

            # (b) Positive-vs-hard-background margin hinge loss (distant-only when distant region exists;
            #     prioritizes true causal evidence blocks first, never wasting margin on sinks or recency).
            if bg_margin_hinge_ratio > 0.0 and bool(hard_bg_valid.any().item()):
                k_pos = min(int(bg_top_pos), num_groups)
                if complete_groups is not None:
                    cg = complete_groups.to(device=student_scores.device, dtype=torch.long)
                    cg_3d = cg.view(1, m_q, 1).expand(bsz, m_q, 1) if cg.dim() == 1 else cg.unsqueeze(-1)
                    grp_ids_3d = torch.arange(num_groups, device=student_scores.device, dtype=torch.long).view(
                        1, 1, num_groups
                    )
                    distant_mask = valid_grp_3d & (grp_ids_3d >= 16) & (grp_ids_3d < (cg_3d - 64))
                    row_has_distant = distant_mask.any(dim=-1, keepdim=True)
                    pos_cand_mask = torch.where(row_has_distant, active_fg_mask & distant_mask, active_fg_mask)
                    ev_prio_mask = (
                        torch.where(row_has_distant, ev_mask_3d & distant_mask, ev_mask_3d)
                        if ev_mask_3d is not None
                        else None
                    )
                else:
                    pos_cand_mask = active_fg_mask
                    ev_prio_mask = ev_mask_3d

                pos_sel_score = p_clean.masked_fill(~pos_cand_mask, -1.0)
                if ev_prio_mask is not None:
                    pos_sel_score = torch.where(ev_prio_mask, 2.0 + p_clean, pos_sel_score)
                pos_sel_vals, pos_idx = torch.topk(pos_sel_score, k=k_pos, dim=-1)
                pos_mask = (pos_sel_vals > 0.0) & valid_rows.unsqueeze(-1)
                pos_scores = student_scores.gather(dim=-1, index=pos_idx)  # [B, M, k_pos]

                pair_mask = pos_mask.unsqueeze(-1) & hard_bg_valid.unsqueeze(-2)
                if bool(pair_mask.any().item()):
                    safe_pos = torch.where(pos_mask, pos_scores, torch.zeros_like(pos_scores))
                    safe_neg = torch.where(hard_bg_valid, hard_bg_scores, torch.zeros_like(hard_bg_scores))
                    hinge = F.relu(float(bg_margin) - (safe_pos.unsqueeze(-1) - safe_neg.unsqueeze(-2)))
                    bg_hinge_loss = hinge[pair_mask].mean()

            bg_margin_loss = bg_suppress_loss + float(bg_margin_hinge_ratio) * bg_hinge_loss

    total_loss = kl_loss + float(bg_margin_weight) * bg_margin_loss

    # Live retrieval recall & ReLU background-noise diagnostics (zero autograd overhead).
    with torch.no_grad():
        st_det = student_scores.detach()
        bg_mean_score = float(st_det[active_bg_mask].mean().item()) if bool(active_bg_mask.any().item()) else 0.0
        bg_max_score = float(st_det[active_bg_mask].max().item()) if bool(active_bg_mask.any().item()) else 0.0
        pos_mean_score = float(st_det[active_fg_mask].mean().item()) if bool(active_fg_mask.any().item()) else 0.0

        k_eff = min(int(recall_k), num_groups)
        st_masked = st_det.masked_fill(~valid_grp_3d, float("-inf"))
        top_st_vals, top_st_idx = torch.topk(st_masked, k=k_eff, dim=-1)
        st_sel_valid = torch.isfinite(top_st_vals)
        gathered_mass = p_clean.gather(dim=-1, index=top_st_idx).masked_fill(~st_sel_valid, 0.0).sum(dim=-1)
        mass_at_k = float(gathered_mass[valid_rows].mean().item())

        k_peak = min(16, num_groups)
        t_vals, t_idx = torch.topk(p_clean, k=k_peak, dim=-1)
        t_valid = (t_vals > 0.0) & valid_rows.unsqueeze(-1)
        st_hit_mask = torch.zeros_like(valid_grp_3d)
        st_hit_mask.scatter_(dim=-1, index=top_st_idx, src=st_sel_valid)
        hits = st_hit_mask.gather(dim=-1, index=t_idx) & t_valid
        denom = t_valid.float().sum(dim=-1).clamp_min(1.0)
        top16_recall = float((hits.float().sum(dim=-1) / denom)[valid_rows].mean().item())

    return total_loss, {
        "kl_loss": float(kl_loss.detach().item()),
        "bg_suppress_loss": float(bg_suppress_loss.detach().item()),
        "bg_hinge_loss": float(bg_hinge_loss.detach().item()),
        "bg_margin_loss": float(bg_margin_loss.detach().item()),
        "total_loss": float(total_loss.detach().item()),
        "bg_mean_score": bg_mean_score,
        "bg_max_score": bg_max_score,
        "pos_mean_score": pos_mean_score,
        "mass_captured_at_k": mass_at_k,
        "top16_recall_at_k": top16_recall,
        "valid_queries": float(valid_rows.sum().item()),
    }


# ---------------------------------------------------------------------------
# Streaming Per-Layer Distillation Micro-Step (Zero Backbone Backward!)
# ---------------------------------------------------------------------------


def _run_backbone_forward(
    backbone: nn.Module,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
) -> None:
    """Execute the frozen transformer backbone without calling `lm_head`."""
    sig = inspect.signature(backbone.forward)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: dict[str, Any] = {}
    if "position_ids" in params or has_var_kw:
        kwargs["position_ids"] = position_ids
    if "use_cache" in params or has_var_kw:
        kwargs["use_cache"] = False
    backbone(input_ids=input_ids, **kwargs)


def run_streaming_distill_microstep(
    model: nn.Module,
    qsa_modules: Sequence[tuple[str, nn.Module]],
    input_ids: torch.Tensor,
    pose_position_ids: torch.Tensor,
    sampled_q_idx: torch.Tensor,
    *,
    cfg: IndexerDistillConfig,
    backward_scale: float = 1.0,
    student_rotary_emb: StandaloneRotaryEmbedding | None = None,
    evidence_spans: Sequence[tuple[int, int] | tuple[int, int, int, int]] = (),
) -> dict[str, Any]:
    """Run one frozen-backbone forward pass with streaming per-layer QSAIndexer distillation backward.

    In default `teacher_rope_mode='native_unshifted'`:
      - Frozen backbone & teacher dense attention `P_teacher` run at unstretched native `1x`
        contiguous positions `0 .. S-1 <= 1M` (zero 4M teacher corruption!).
      - Student `QSAIndexer` receives `YaRN 4x` `(cos, sin)` evaluated at `pose_position_ids`
        spanning `0 .. 4,194,304`, and backward runs ONLY through each layer's `self.indexer`.
    """
    backbone = resolve_text_backbone(model)
    n_layers = len(qsa_modules)
    if n_layers == 0:
        raise ValueError("qsa_modules must be non-empty")

    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    if pose_position_ids.ndim == 1:
        pose_position_ids = pose_position_ids.unsqueeze(0)

    bsz, seq_len = input_ids.shape
    exec_device = next(qsa_modules[0][1].q_proj.parameters()).device
    exec_dtype = next(qsa_modules[0][1].q_proj.parameters()).dtype
    input_ids = input_ids.to(device=exec_device, dtype=torch.long)
    pose_position_ids = pose_position_ids.to(device=exec_device, dtype=torch.long)
    sampled_q_idx_dev = sampled_q_idx.to(device=exec_device, dtype=torch.long)

    if cfg.teacher_rope_mode == "native_unshifted":
        if student_rotary_emb is None:
            student_rotary_emb = build_student_rotary_for_model(model, cfg, device=exec_device)
        backbone_pos_ids = (
            torch.arange(seq_len, device=exec_device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
        )
        student_pos_emb_override: tuple[torch.Tensor, torch.Tensor] | None = student_rotary_emb(
            pose_position_ids, dtype=exec_dtype
        )
    elif cfg.teacher_rope_mode == "same":
        backbone_pos_ids = pose_position_ids
        student_pos_emb_override = None
    else:
        raise ValueError(
            f"Unsupported teacher_rope_mode: {cfg.teacher_rope_mode!r} (expected 'native_unshifted' or 'same')"
        )

    layer_metrics: dict[str, dict[str, float]] = {}
    orig_forwards: list[tuple[nn.Module, bool, Any]] = []
    qsa_fastpath_applied = False

    if cfg.backbone_attn_mode == "sparse_qsa":
        patch_qwen4_qsa_fastpath(model, q_chunk=cfg.qsa_indexer_chunk_size)
        qsa_fastpath_applied = True
    elif cfg.backbone_attn_mode != "dense_sdpa":
        raise ValueError(
            f"Unsupported backbone_attn_mode: {cfg.backbone_attn_mode!r} (expected 'dense_sdpa' or 'sparse_qsa')"
        )

    loss_divisor = float(n_layers) * float(backward_scale)

    try:
        for layer_name, attn in qsa_modules:
            had_instance = "forward" in attn.__dict__
            saved_instance = attn.__dict__.get("forward")
            orig_bound = attn.forward
            orig_forwards.append((attn, had_instance, saved_instance))

            def _make_wrapper(
                _name: str = layer_name,
                _attn: nn.Module = attn,
                _orig: Any = orig_bound,
            ) -> Callable[..., Any]:
                rope_fn = _resolve_rope_fn(_attn)

                def _wrapped_forward(
                    hidden_states: torch.Tensor,
                    position_embeddings: tuple[torch.Tensor, torch.Tensor],
                    attention_mask: torch.Tensor | None = None,
                    cache: Any = None,
                    **kwargs: Any,
                ) -> tuple[torch.Tensor, torch.Tensor | None]:
                    layer_dev = hidden_states.device
                    q_idx_layer = sampled_q_idx_dev.to(device=layer_dev, dtype=torch.long)
                    head_dim = int(_attn.head_dim)
                    scaling = float(getattr(_attn, "scaling", head_dim**-0.5))
                    group_size = int(_attn.indexer.compress_ratio)
                    input_shape = hidden_states.shape[:-1]
                    hidden_shape = (*input_shape, -1, head_dim)
                    cos, sin = position_embeddings
                    if cos.device != layer_dev:
                        cos = cos.to(layer_dev)
                    if sin.device != layer_dev:
                        sin = sin.to(layer_dev)
                    student_pos_emb = (
                        student_pos_emb_override
                        if student_pos_emb_override is not None
                        else (cos, sin)
                    )
                    complete_groups_layer = (q_idx_layer + 1) // group_size
                    num_groups_layer = int(hidden_states.shape[1]) // group_size
                    ev_grp_mask_layer = (
                        build_causal_evidence_group_mask(
                            q_idx_layer,
                            num_groups_layer,
                            evidence_spans,
                            group_size=group_size,
                            device=layer_dev,
                        )
                        if evidence_spans
                        else None
                    )
                    dev_ctx = (
                        torch.cuda.device(layer_dev)
                        if layer_dev.type == "cuda"
                        else contextlib.nullcontext()
                    )

                    with dev_ctx:
                        if cfg.backbone_attn_mode == "dense_sdpa":
                            with torch.no_grad():
                                q_raw, gate = torch.chunk(
                                    _attn.q_proj(hidden_states).view(*input_shape, -1, head_dim * 2),
                                    2,
                                    dim=-1,
                                )
                                gate = gate.reshape(*input_shape, -1)
                                q_states = _attn.q_norm(q_raw.view(hidden_shape)).transpose(1, 2)
                                k_states = _attn.k_norm(
                                    _attn.k_proj(hidden_states).view(hidden_shape)
                                ).transpose(1, 2)
                                v_states = _attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                                q_states, k_states = rope_fn(q_states, k_states, cos, sin)

                                p_teacher, valid_rows = compute_teacher_group_distribution_from_qk(
                                    q_states[:, :, q_idx_layer, :],
                                    k_states,
                                    q_idx_layer,
                                    scaling=scaling,
                                    group_size=group_size,
                                    query_chunk_size=cfg.query_chunk_size,
                                    head_agg=cfg.teacher_head_agg,
                                    teacher_temperature=cfg.teacher_temperature,
                                    evidence_spans=evidence_spans,
                                    evidence_boost_alpha=cfg.evidence_boost_alpha,
                                )

                            with torch.enable_grad():
                                student_scores, valid_grp, active_frac = compute_student_indexer_scores(
                                    _attn.indexer,
                                    hidden_states,
                                    student_pos_emb,
                                    q_idx_layer,
                                    relu_leak=cfg.student_relu_leak,
                                )
                                layer_loss, l_stats = compute_indexer_distill_loss(
                                    student_scores,
                                    p_teacher,
                                    valid_grp,
                                    valid_rows,
                                    student_temperature=cfg.student_temperature,
                                    bg_margin_weight=cfg.bg_margin_weight,
                                    bg_quantile=cfg.bg_quantile,
                                    bg_score_floor=cfg.bg_score_floor,
                                    bg_margin=cfg.bg_margin,
                                    bg_margin_hinge_ratio=cfg.bg_margin_hinge_ratio,
                                    bg_top_pos=cfg.bg_top_pos,
                                    bg_hard_neg=cfg.bg_hard_neg,
                                    recall_k=cfg.recall_k,
                                    evidence_group_mask=ev_grp_mask_layer,
                                    complete_groups=complete_groups_layer,
                                )
                                if bool(valid_rows.any().item()):
                                    (layer_loss / loss_divisor).backward()
                                del student_scores, valid_grp, layer_loss

                            l_stats["active_head_frac"] = active_frac
                            layer_metrics[_name] = l_stats
                            del p_teacher, valid_rows, ev_grp_mask_layer

                            with torch.no_grad():
                                attn_out = _sdpa_causal_gqa(q_states, k_states, v_states, scaling=scaling)
                                attn_out = attn_out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
                                attn_out = attn_out * torch.sigmoid(gate)
                                attn_out = _attn.o_proj(attn_out)
                                return attn_out, None

                        with torch.no_grad():
                            p_teacher, valid_rows = compute_teacher_group_distribution(
                                _attn,
                                hidden_states,
                                (cos, sin),
                                q_idx_layer,
                                group_size=group_size,
                                query_chunk_size=cfg.query_chunk_size,
                                head_agg=cfg.teacher_head_agg,
                                teacher_temperature=cfg.teacher_temperature,
                                evidence_spans=evidence_spans,
                                evidence_boost_alpha=cfg.evidence_boost_alpha,
                            )
                        with torch.enable_grad():
                            student_scores, valid_grp, active_frac = compute_student_indexer_scores(
                                _attn.indexer,
                                hidden_states,
                                student_pos_emb,
                                q_idx_layer,
                                relu_leak=cfg.student_relu_leak,
                            )
                            layer_loss, l_stats = compute_indexer_distill_loss(
                                student_scores,
                                p_teacher,
                                valid_grp,
                                valid_rows,
                                student_temperature=cfg.student_temperature,
                                bg_margin_weight=cfg.bg_margin_weight,
                                bg_quantile=cfg.bg_quantile,
                                bg_score_floor=cfg.bg_score_floor,
                                bg_margin=cfg.bg_margin,
                                bg_margin_hinge_ratio=cfg.bg_margin_hinge_ratio,
                                bg_top_pos=cfg.bg_top_pos,
                                bg_hard_neg=cfg.bg_hard_neg,
                                recall_k=cfg.recall_k,
                                evidence_group_mask=ev_grp_mask_layer,
                                complete_groups=complete_groups_layer,
                            )
                            if bool(valid_rows.any().item()):
                                (layer_loss / loss_divisor).backward()
                            del student_scores, valid_grp, layer_loss

                        l_stats["active_head_frac"] = active_frac
                        layer_metrics[_name] = l_stats
                        del p_teacher, valid_rows, ev_grp_mask_layer
                        with torch.no_grad():
                            return _orig(
                                hidden_states,
                                (cos, sin),
                                attention_mask=attention_mask,
                                cache=cache,
                                **kwargs,
                            )

                return _wrapped_forward

            attn.forward = _make_wrapper()  # type: ignore[method-assign]

        with torch.no_grad():
            _run_backbone_forward(backbone, input_ids, backbone_pos_ids)
    finally:
        for attn, had_instance, saved_instance in orig_forwards:
            if had_instance:
                attn.forward = saved_instance  # type: ignore[method-assign]
            else:
                attn.__dict__.pop("forward", None)
        if qsa_fastpath_applied:
            unpatch_qwen4_qsa_fastpath(model)

    if len(layer_metrics) != n_layers:
        raise RuntimeError(
            f"Expected distillation hooks to execute on all {n_layers} QSA layers, "
            f"but only {len(layer_metrics)} ran!"
        )

    def _mean(key: str) -> float:
        return sum(m[key] for m in layer_metrics.values()) / n_layers

    return {
        "kl_loss": _mean("kl_loss"),
        "bg_suppress_loss": _mean("bg_suppress_loss"),
        "bg_hinge_loss": _mean("bg_hinge_loss"),
        "bg_margin_loss": _mean("bg_margin_loss"),
        "total_loss": _mean("total_loss"),
        "bg_mean_score": _mean("bg_mean_score"),
        "bg_max_score": _mean("bg_max_score"),
        "pos_mean_score": _mean("pos_mean_score"),
        "mass_captured_at_k": _mean("mass_captured_at_k"),
        "top16_recall_at_k": _mean("top16_recall_at_k"),
        "active_head_frac": _mean("active_head_frac"),
        "per_layer": layer_metrics,
    }


# ---------------------------------------------------------------------------
# Export, Reload & Lossless Stock-vLLM HF Snapshot Patcher
# ---------------------------------------------------------------------------


def _canonical_indexer_suffix(key: str) -> tuple[bool, str | None]:
    """Return `(is_mtp, 'layers.<L>.self_attn.indexer.<param>')` if `key` is an indexer weight."""
    m = _INDEXER_KEY_RE.search(key)
    if not m:
        return False, None
    is_mtp = key.startswith("mtp.")
    return is_mtp, f"layers.{m.group(1)}.self_attn.indexer.{m.group(2)}"


def extract_indexer_state_dict(
    model: nn.Module,
    *,
    orig_dtypes: Mapping[str, torch.dtype] | None = None,
) -> dict[str, torch.Tensor]:
    """Extract ONLY the discovered `QSAIndexer` parameters to CPU in their native checkpoint dtype."""
    qsa_modules = discover_named_qsa_attention_modules(model)
    if not qsa_modules:
        raise RuntimeError("No QSA attention modules discovered; cannot extract indexer state dict.")

    state: dict[str, torch.Tensor] = {}
    for attn_name, attn in qsa_modules:
        for p_name, param in attn.indexer.named_parameters():
            full_name = f"{attn_name}.indexer.{p_name}" if attn_name else f"indexer.{p_name}"
            target_dtype = orig_dtypes.get(full_name, param.dtype) if orig_dtypes else param.dtype
            state[full_name] = param.detach().to(device="cpu", dtype=target_dtype).contiguous()
    return state


def save_indexer_checkpoint(
    model: nn.Module,
    save_dir: Path,
    *,
    cfg: IndexerDistillConfig,
    step: int,
    metrics: Mapping[str, Any],
    orig_dtypes: Mapping[str, torch.dtype] | None = None,
    local_staging_dir: Path | None = None,
) -> Path:
    """Save ONLY the updated `QSAIndexer` weights as a compact safetensors file + metadata JSON."""
    from safetensors.torch import save_file

    state = extract_indexer_state_dict(model, orig_dtypes=orig_dtypes)
    save_dir = Path(save_dir)
    weights_path = save_dir / "qsa_indexer.safetensors"
    meta_path = save_dir / "indexer_distill_meta.json"

    stage_root = Path(local_staging_dir) if local_staging_dir is not None else save_dir
    stage_root.mkdir(parents=True, exist_ok=True)
    tmp_weights = stage_root / f".qsa_indexer_step{step}_{os.getpid()}.safetensors.tmp"

    save_file(
        state,
        str(tmp_weights),
        metadata={
            "format": "pt",
            "actuator_artifact": "qwen4_qsa_indexer_4m",
            "model": str(cfg.model),
            "step": str(step),
            "yarn_factor": str(cfg.yarn_factor),
            "max_target_pos": str(cfg.max_target_pos),
            "teacher_rope_mode": str(cfg.teacher_rope_mode),
        },
    )
    sha256 = hashlib.sha256(tmp_weights.read_bytes()).hexdigest()

    def _publish_weights() -> None:
        save_dir.mkdir(parents=True, exist_ok=True)
        if tmp_weights.parent.resolve() == save_dir.resolve():
            tmp_weights.replace(weights_path)
        else:
            dest_tmp = save_dir / f".qsa_indexer_step{step}_{os.getpid()}.tmp"
            shutil.copy2(tmp_weights, dest_tmp)
            dest_tmp.replace(weights_path)
            tmp_weights.unlink(missing_ok=True)

    try:
        retry_io_on_transient_error(f"save_indexer:{weights_path.name}", _publish_weights)
    except Exception:
        tmp_weights.unlink(missing_ok=True)
        raise

    eff_mscale = (
        float(cfg.indexer_mscale)
        if cfg.indexer_mscale is not None
        else (1.0 if cfg.rope_type == "default" else yarn_default_mscale(float(cfg.yarn_factor)))
    )
    meta_payload = {
        "artifact": "qwen4_qsa_indexer_4m",
        "git_sha": _git_sha(),
        "model": str(cfg.model),
        "step": int(step),
        "sha256": sha256,
        "num_tensors": len(state),
        "total_params": sum(int(t.numel()) for t in state.values()),
        "total_bytes": sum(int(t.numel() * t.element_size()) for t in state.values()),
        "teacher_rope_mode": cfg.teacher_rope_mode,
        "rope_config": {
            "rope_type": cfg.rope_type,
            "rope_theta": cfg.student_rope_theta,
            "max_position_embeddings": int(cfg.max_target_pos),
            "original_max_position_embeddings": int(cfg.original_max_position_embeddings),
            "factor": float(cfg.yarn_factor),
            "beta_fast": float(cfg.yarn_beta_fast),
            "beta_slow": float(cfg.yarn_beta_slow),
            "attention_factor": cfg.indexer_mscale,
            "effective_indexer_mscale": round(eff_mscale, 6),
            "indexer_budget": cfg.export_indexer_budget,
        },
        "metrics": dict(metrics),
        "tensors": {
            k: {"shape": list(v.shape), "dtype": str(v.dtype)}
            for k, v in sorted(state.items())
        },
    }
    write_text_resilient(
        meta_path,
        json.dumps(meta_payload, indent=2) + "\n",
        local_mirror_path=(
            (Path(local_staging_dir) / f"step_{step:05d}_meta.json")
            if local_staging_dir is not None
            else None
        ),
        allow_local_fallback=True,
    )
    return weights_path


def load_indexer_checkpoint(
    model: nn.Module,
    checkpoint_path: str | Path,
) -> list[str]:
    """Load a saved `qsa_indexer.safetensors` back into `model`, canonicalizing key prefixes cleanly."""
    from safetensors.torch import load_file

    ckpt = Path(checkpoint_path)
    if ckpt.is_dir():
        ckpt = ckpt / "qsa_indexer.safetensors"
    if not ckpt.is_file():
        raise FileNotFoundError(f"QSAIndexer checkpoint not found: {ckpt}")

    saved = retry_io_on_transient_error(
        f"load_indexer:{ckpt.name}", lambda: load_file(str(ckpt), device="cpu")
    )
    if not saved:
        raise ValueError(f"QSAIndexer checkpoint is empty: {ckpt}")

    qsa_modules = discover_named_qsa_attention_modules(model)
    target_params: dict[str, nn.Parameter] = {}
    suffix_to_target: dict[tuple[bool, str], str] = {}
    for attn_name, attn in qsa_modules:
        for p_name, param in attn.indexer.named_parameters():
            full_name = f"{attn_name}.indexer.{p_name}" if attn_name else f"indexer.{p_name}"
            target_params[full_name] = param
            is_mtp, suf = _canonical_indexer_suffix(full_name)
            if suf is not None:
                suffix_to_target[(is_mtp, suf)] = full_name

    loaded: list[str] = []
    matched_targets: set[str] = set()
    unmatched_saved: list[str] = []

    with torch.no_grad():
        for s_key, s_tensor in saved.items():
            dest_key: str | None = None
            if s_key in target_params:
                dest_key = s_key
            else:
                is_mtp, suf = _canonical_indexer_suffix(s_key)
                if suf is not None:
                    dest_key = suffix_to_target.get((is_mtp, suf))
            if dest_key is None:
                unmatched_saved.append(s_key)
                continue
            param = target_params[dest_key]
            if tuple(s_tensor.shape) != tuple(param.shape):
                raise ValueError(
                    f"Shape mismatch loading {s_key} -> {dest_key}: "
                    f"checkpoint={tuple(s_tensor.shape)} vs model={tuple(param.shape)}"
                )
            param.copy_(s_tensor.to(device=param.device, dtype=param.dtype))
            loaded.append(dest_key)
            matched_targets.add(dest_key)

    missing = sorted(set(target_params.keys()) - matched_targets)
    if unmatched_saved or missing:
        raise RuntimeError(
            f"QSAIndexer checkpoint mismatch for {ckpt}: "
            f"missing={missing[:8]} (total {len(missing)}), "
            f"unmatched={unmatched_saved[:8]} (total {len(unmatched_saved)})"
        )
    return sorted(loaded)


def patch_hf_snapshot_with_indexer(
    src_snapshot_dir: str | Path,
    dst_snapshot_dir: str | Path,
    indexer_checkpoint_path: str | Path,
    *,
    write_rope_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a stock-vLLM-loadable HF snapshot by symlinking untouched shards & patching ONLY indexer shards.

    Works losslessly on BOTH BF16 `Qwen4-35B-A3B` AND FP8 `Qwen4-35B-A3B-FP8` snapshots because
    `QSAIndexer` weights (`index_qk_proj`, `q_layernorm`, `k_layernorm`) are stored in plain BF16
    (excluded via `modules_to_not_convert` in the FP8 checkpoint). Never modifies `src_snapshot_dir`.
    """
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    src_dir = Path(src_snapshot_dir).resolve()
    dst_dir = Path(dst_snapshot_dir).resolve()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source HF snapshot directory not found: {src_dir}")
    if src_dir == dst_dir:
        raise ValueError("dst_snapshot_dir must be different from src_snapshot_dir (never mutate source snapshot)")

    ckpt_path = Path(indexer_checkpoint_path)
    if ckpt_path.is_dir():
        ckpt_path = ckpt_path / "qsa_indexer.safetensors"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Indexer checkpoint not found: {ckpt_path}")

    new_weights = load_file(str(ckpt_path), device="cpu")
    if not new_weights:
        raise ValueError(f"Indexer checkpoint contains 0 tensors: {ckpt_path}")

    index_path = src_dir / "model.safetensors.index.json"
    single_safetensors = src_dir / "model.safetensors"
    if index_path.is_file():
        index_obj = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = dict(index_obj["weight_map"])
        sharded = True
    elif single_safetensors.is_file():
        with safe_open(str(single_safetensors), framework="pt", device="cpu") as sf:
            weight_map = {k: "model.safetensors" for k in list(sf.keys())}
        sharded = False
    else:
        raise FileNotFoundError(
            f"Source snapshot {src_dir} has neither model.safetensors.index.json nor model.safetensors"
        )

    suffix_to_target: dict[tuple[bool, str], list[str]] = {}
    for t_key in weight_map:
        is_mtp, suf = _canonical_indexer_suffix(t_key)
        if suf is not None:
            suffix_to_target.setdefault((is_mtp, suf), []).append(t_key)

    shard_updates: dict[str, dict[str, torch.Tensor]] = {}
    key_mapping: dict[str, str] = {}
    for s_key, s_tensor in new_weights.items():
        if s_key in weight_map:
            t_key = s_key
        else:
            is_mtp, suf = _canonical_indexer_suffix(s_key)
            cands = suffix_to_target.get((is_mtp, suf), []) if suf is not None else []
            if len(cands) != 1:
                raise RuntimeError(
                    f"Could not uniquely map indexer key {s_key!r} into snapshot {src_dir}: candidates={cands}"
                )
            t_key = cands[0]
        shard_name = weight_map[t_key]
        shard_updates.setdefault(shard_name, {})[t_key] = s_tensor
        key_mapping[s_key] = t_key

    dst_dir.mkdir(parents=True, exist_ok=True)
    affected_shards = set(shard_updates.keys())
    copied_real_files = {"config.json", "model.safetensors.index.json"} | affected_shards

    symlinks_created = 0
    for entry in sorted(src_dir.iterdir()):
        dst_entry = dst_dir / entry.name
        if entry.name in copied_real_files:
            continue
        if dst_entry.exists() or dst_entry.is_symlink():
            if dst_entry.is_dir() and not dst_entry.is_symlink():
                shutil.rmtree(dst_entry)
            else:
                dst_entry.unlink()
        os.symlink(str(entry.resolve()), str(dst_entry))
        symlinks_created += 1

    if sharded:
        shutil.copy2(index_path, dst_dir / "model.safetensors.index.json")

    src_cfg = src_dir / "config.json"
    if src_cfg.is_file():
        cfg_obj = json.loads(src_cfg.read_text(encoding="utf-8"))
        if write_rope_config:
            tc = cfg_obj.get("text_config", cfg_obj)
            if "max_position_embeddings" in write_rope_config and write_rope_config["max_position_embeddings"] is not None:
                tc["max_position_embeddings"] = int(write_rope_config["max_position_embeddings"])
            if "indexer_budget" in write_rope_config and write_rope_config["indexer_budget"] is not None:
                tc["indexer_budget"] = int(write_rope_config["indexer_budget"])
            new_rp = build_yarn_rope_parameters(
                tc.get("rope_parameters"),
                rope_type=str(write_rope_config.get("rope_type", "yarn")),
                factor=float(write_rope_config.get("factor", 4.0)),
                original_max_position_embeddings=int(
                    write_rope_config.get("original_max_position_embeddings", 1_048_576)
                ),
                beta_fast=float(write_rope_config.get("beta_fast", 32.0)),
                beta_slow=float(write_rope_config.get("beta_slow", 1.0)),
                attention_factor=write_rope_config.get("attention_factor"),
                rope_theta=write_rope_config.get("rope_theta"),
            )
            tc["rope_parameters"] = new_rp
            if "rope_theta" in tc and write_rope_config.get("rope_theta") is not None:
                tc["rope_theta"] = new_rp["rope_theta"]
        (dst_dir / "config.json").write_text(json.dumps(cfg_obj, indent=2) + "\n", encoding="utf-8")

    patched_tensors = 0
    for shard_name, updates in sorted(shard_updates.items()):
        src_shard = src_dir / shard_name
        dst_shard = dst_dir / shard_name
        if dst_shard.is_symlink():
            dst_shard.unlink()

        with safe_open(str(src_shard), framework="pt", device="cpu") as sf:
            orig_meta = sf.metadata() or {}
        shard_tensors = load_file(str(src_shard), device="cpu")

        for t_key, new_t in updates.items():
            if t_key not in shard_tensors:
                raise KeyError(f"Expected key {t_key!r} inside shard {src_shard}")
            orig_t = shard_tensors[t_key]
            if tuple(new_t.shape) != tuple(orig_t.shape):
                raise ValueError(
                    f"Shape mismatch patching {t_key} in {shard_name}: "
                    f"new={tuple(new_t.shape)} vs orig={tuple(orig_t.shape)}"
                )
            shard_tensors[t_key] = new_t.to(device="cpu", dtype=orig_t.dtype).contiguous()
            patched_tensors += 1

        tmp_shard = dst_dir / f".{shard_name}.{os.getpid()}.tmp"
        save_file(shard_tensors, str(tmp_shard), metadata=orig_meta)
        tmp_shard.replace(dst_shard)
        del shard_tensors

    report = {
        "src_snapshot": str(src_dir),
        "dst_snapshot": str(dst_dir),
        "indexer_checkpoint": str(ckpt_path),
        "patched_shards": sorted(affected_shards),
        "patched_tensors": patched_tensors,
        "symlinks_created": symlinks_created,
        "write_rope_config": bool(write_rope_config),
    }
    (dst_dir / "indexer_patch_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


# ---------------------------------------------------------------------------
# Cosine LR Schedule & Main Training Loop
# ---------------------------------------------------------------------------


def make_cosine_lr_lambda(
    *,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float,
) -> Callable[[int], float]:
    total = max(1, int(total_steps))
    warmup = max(0, min(int(warmup_steps), total))
    min_ratio = max(0.0, min(1.0, float(min_lr_ratio)))

    def _lr_scale(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total - warmup))
        prog = max(0.0, min(1.0, prog))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    return _lr_scale


def train_qsa_indexer_4m(
    cfg: IndexerDistillConfig,
    *,
    model: nn.Module | None = None,
    tokenizer: Any | None = None,
    corpus: RealProseCorpus | None = None,
    qsa_modules: list[tuple[str, nn.Module]] | None = None,
    orig_dtypes: Mapping[str, torch.dtype] | None = None,
    student_rotary_emb: StandaloneRotaryEmbedding | None = None,
) -> dict[str, Any]:
    """Run Frozen-Backbone QSAIndexer 4M KL Distillation and export compact + optional vLLM snapshot."""
    rng = random.Random(int(cfg.seed))
    torch.manual_seed(int(cfg.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cfg.seed))

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    if cfg.local_log_dir is not None:
        cfg.local_log_dir.mkdir(parents=True, exist_ok=True)

    metrics_writer = ResilientMetricsWriter(
        cfg.output_dir / "metrics.jsonl",
        local_log_dir=cfg.local_log_dir,
    )

    if model is None or tokenizer is None:
        model, tokenizer, qsa_modules, freeze_stats, student_rotary_emb = (
            load_frozen_qwen4_for_indexer_distill(cfg)
        )
        orig_dtypes = freeze_stats["orig_dtypes"]
    else:
        if qsa_modules is None:
            use_fp32_idx = bool(cfg.indexer_fp32_weights and cfg.backbone_attn_mode == "dense_sdpa")
            qsa_modules, freeze_stats = freeze_backbone_unfreeze_indexers(
                model, indexer_fp32_weights=use_fp32_idx
            )
            orig_dtypes = freeze_stats["orig_dtypes"]
        else:
            assert_only_indexers_trainable(model)
        if cfg.teacher_rope_mode == "native_unshifted" and student_rotary_emb is None:
            exec_dev = next(qsa_modules[0][1].q_proj.parameters()).device
            student_rotary_emb = build_student_rotary_for_model(model, cfg, device=exec_dev)

    model_compress_ratio = int(qsa_modules[0][1].indexer.compress_ratio)
    if cfg.compress_ratio != model_compress_ratio:
        logger.warning(
            "Overriding cfg.compress_ratio=%d with model indexer compress_ratio=%d",
            cfg.compress_ratio,
            model_compress_ratio,
        )
        cfg.compress_ratio = model_compress_ratio

    if corpus is None:
        corpus = RealProseCorpus(
            cfg.data_paths,
            tokenizer,
            hard_distractor_mix_prob=cfg.hard_distractor_mix_prob,
        )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(cfg.lr),
        weight_decay=float(cfg.weight_decay),
        betas=(0.9, 0.95),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        make_cosine_lr_lambda(
            total_steps=cfg.steps,
            warmup_steps=cfg.warmup_steps,
            min_lr_ratio=cfg.min_lr_ratio,
        ),
    )
    if cfg.start_step > 0:
        for _ in range(cfg.start_step):
            scheduler.step()

    exec_device = next(qsa_modules[0][1].q_proj.parameters()).device
    active_cuda_devices: list[torch.device] = []
    seen_devs: set[str] = set()
    for _, attn in qsa_modules:
        d = next(attn.q_proj.parameters()).device
        if d.type == "cuda" and str(d) not in seen_devs:
            seen_devs.add(str(d))
            active_cuda_devices.append(d)
    for d in active_cuda_devices:
        torch.cuda.reset_peak_memory_stats(d)

    run_config_dump = {
        k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, tuple) else v)
        for k, v in asdict(cfg).items()
    }
    write_text_resilient(
        cfg.output_dir / "run_config.json",
        json.dumps(run_config_dump, indent=2) + "\n",
        local_mirror_path=(cfg.local_log_dir / "run_config.json") if cfg.local_log_dir else None,
        allow_local_fallback=True,
    )

    t_train_start = time.perf_counter()
    history: list[dict[str, Any]] = []
    last_ckpt_path: Path | None = None

    for step in range(cfg.start_step, cfg.steps):
        t_step = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)

        step_kl = 0.0
        step_bg_sup = 0.0
        step_bg_hinge = 0.0
        step_bg_margin = 0.0
        step_total = 0.0
        step_bg_mean = 0.0
        step_bg_max = 0.0
        step_pos_mean = 0.0
        step_mass = 0.0
        step_top16 = 0.0
        step_active = 0.0
        span_maxes: list[int] = []
        n_short_mix = 0
        last_per_layer: dict[str, dict[str, float]] = {}

        for _ in range(cfg.grad_accum):
            seq_ids, doc_prio_ranges, ev_spans = corpus.sample_sequence(cfg.seq_len, rng)
            is_short = (cfg.position_mode == "contiguous") or (rng.random() < float(cfg.short_mix_ratio))
            if is_short:
                n_short_mix += 1

            tail_qa_starts = [
                lo for lo, hi in doc_prio_ranges if hi >= cfg.seq_len - 4 and 0 <= lo < cfg.seq_len
            ]
            tail_keep_tokens = (
                min(cfg.seq_len // 4, cfg.seq_len - min(tail_qa_starts)) if tail_qa_starts else 0
            )
            pos_ids, pos_meta = sample_pose_position_ids(
                cfg.seq_len,
                max_target_pos=cfg.max_target_pos,
                compress_ratio=cfg.compress_ratio,
                position_mode=cfg.position_mode,
                is_short_mix=is_short,
                num_chunks=cfg.pose_num_chunks,
                anchor_tokens=cfg.pose_anchor_tokens,
                min_span=cfg.pose_min_span,
                short_max_pos=cfg.pose_short_max_pos,
                tail_keep_tokens=tail_keep_tokens,
                rng=rng,
            )
            span_maxes.append(int(pos_meta["span_max"]))

            chunk_tail_ranges: list[tuple[int, int]] = []
            for c_start, c_len in zip(
                pos_meta["chunk_starts"][1:], pos_meta["chunk_lengths"][1:], strict=True
            ):
                c_end = c_start + c_len
                chunk_tail_ranges.append((max(c_start, c_end - 256), c_end))

            sampled_q = sample_query_indices(
                cfg.seq_len,
                cfg.num_sampled_queries,
                group_size=cfg.compress_ratio,
                tail_fraction=cfg.tail_query_fraction,
                priority_fraction=cfg.priority_query_fraction,
                must_priority_ranges=doc_prio_ranges,
                priority_ranges=chunk_tail_ranges,
                rng=rng,
            )

            micro = run_streaming_distill_microstep(
                model,
                qsa_modules,
                seq_ids,
                pos_ids,
                sampled_q,
                cfg=cfg,
                backward_scale=float(cfg.grad_accum),
                student_rotary_emb=student_rotary_emb,
                evidence_spans=corpus.last_scoped_evidence_spans or ev_spans,
            )
            inv_ga = 1.0 / float(cfg.grad_accum)
            step_kl += micro["kl_loss"] * inv_ga
            step_bg_sup += micro["bg_suppress_loss"] * inv_ga
            step_bg_hinge += micro["bg_hinge_loss"] * inv_ga
            step_bg_margin += micro["bg_margin_loss"] * inv_ga
            step_total += micro["total_loss"] * inv_ga
            step_bg_mean += micro["bg_mean_score"] * inv_ga
            step_bg_max += micro["bg_max_score"] * inv_ga
            step_pos_mean += micro["pos_mean_score"] * inv_ga
            step_mass += micro["mass_captured_at_k"] * inv_ga
            step_top16 += micro["top16_recall_at_k"] * inv_ga
            step_active += micro["active_head_frac"] * inv_ga
            last_per_layer = micro["per_layer"]

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(trainable_params, float(cfg.max_grad_norm)).item()
        )
        optimizer.step()
        cur_lr = float(scheduler.get_last_lr()[0])
        scheduler.step()

        step_sec = time.perf_counter() - t_step
        if len(active_cuda_devices) > 1:
            per_dev_mem = {str(d): cuda_memory_snapshot(d) for d in active_cuda_devices}
            peak_gib_val = max(float(m.get("peak_gib", 0.0)) for m in per_dev_mem.values())
        else:
            mem = cuda_memory_snapshot(exec_device)
            per_dev_mem = {str(exec_device): mem} if exec_device.type == "cuda" else {}
            peak_gib_val = float(mem.get("peak_gib", 0.0))
        record: dict[str, Any] = {
            "step": step + 1,
            "total_steps": cfg.steps,
            "kl_loss": round(step_kl, 6),
            "bg_suppress_loss": round(step_bg_sup, 6),
            "bg_hinge_loss": round(step_bg_hinge, 6),
            "bg_margin_loss": round(step_bg_margin, 6),
            "total_loss": round(step_total, 6),
            "bg_mean_score": round(step_bg_mean, 5),
            "bg_max_score": round(step_bg_max, 5),
            "pos_mean_score": round(step_pos_mean, 5),
            "mass_captured_at_k": round(step_mass, 5),
            "top16_recall_at_k": round(step_top16, 5),
            "recall_k": int(cfg.recall_k),
            "active_head_frac": round(step_active, 4),
            "grad_norm": round(grad_norm, 5),
            "lr": cur_lr,
            "seq_len": int(cfg.seq_len),
            "max_span_pos": max(span_maxes),
            "min_span_pos": min(span_maxes),
            "short_mix_frac": round(n_short_mix / max(1, cfg.grad_accum), 3),
            "step_sec": round(step_sec, 3),
            "elapsed_sec": round(time.perf_counter() - t_train_start, 2),
            "peak_gib": peak_gib_val,
            "layer_kl": {k: round(v["kl_loss"], 5) for k, v in last_per_layer.items()},
            "layer_mass_at_k": {k: round(v["mass_captured_at_k"], 4) for k, v in last_per_layer.items()},
            "layer_bg_mean": {k: round(v["bg_mean_score"], 4) for k, v in last_per_layer.items()},
        }
        if len(per_dev_mem) > 1:
            record["per_device_peak_gib"] = {k: v.get("peak_gib", 0.0) for k, v in per_dev_mem.items()}
            record["per_device_reserved_gib"] = {k: v.get("reserved_gib", 0.0) for k, v in per_dev_mem.items()}
        metrics_writer.append(record)
        history.append(record)

        if (step + 1) % max(1, cfg.log_every) == 0 or step == cfg.start_step or step + 1 == cfg.steps:
            dev_suffix = (
                " ("
                + ", ".join(f"{k}={v.get('peak_gib', 0.0):.2f}GiB" for k, v in per_dev_mem.items())
                + ")"
                if len(per_dev_mem) > 1
                else ""
            )
            logger.info(
                "[step %4d/%d] kl=%.4f bg_loss=%.4f total=%.4f bg_mean=%.3f bg_max=%.3f "
                "mass@%d=%.3f top16@%d=%.3f gnorm=%.3f lr=%.2e span=[%s..%s] %.2fs peak=%.2fGiB%s",
                step + 1,
                cfg.steps,
                step_kl,
                step_bg_margin,
                step_total,
                step_bg_mean,
                step_bg_max,
                cfg.recall_k,
                step_mass,
                cfg.recall_k,
                step_top16,
                grad_norm,
                cur_lr,
                f"{min(span_maxes):,}",
                f"{max(span_maxes):,}",
                step_sec,
                peak_gib_val,
                dev_suffix,
            )

        if cfg.save_every > 0 and ((step + 1) % cfg.save_every == 0) and (step + 1 < cfg.steps):
            last_ckpt_path = save_indexer_checkpoint(
                model,
                cfg.output_dir / f"step_{step + 1:05d}",
                cfg=cfg,
                step=step + 1,
                metrics=record,
                orig_dtypes=orig_dtypes,
                local_staging_dir=cfg.local_log_dir,
            )
            logger.info("Saved checkpoint at step %d -> %s", step + 1, last_ckpt_path)

    final_metrics = history[-1] if history else {}
    final_ckpt = save_indexer_checkpoint(
        model,
        cfg.output_dir / "final",
        cfg=cfg,
        step=cfg.steps,
        metrics=final_metrics,
        orig_dtypes=orig_dtypes,
        local_staging_dir=cfg.local_log_dir,
    )
    metrics_writer.flush_mirror()

    patch_report: dict[str, Any] | None = None
    if cfg.patch_snapshot_src is not None and cfg.patch_snapshot_dst is not None:
        rope_override = (
            {
                "rope_type": cfg.rope_type,
                "rope_theta": cfg.student_rope_theta,
                "max_position_embeddings": cfg.max_target_pos,
                "original_max_position_embeddings": cfg.original_max_position_embeddings,
                "factor": cfg.yarn_factor,
                "beta_fast": cfg.yarn_beta_fast,
                "beta_slow": cfg.yarn_beta_slow,
                "attention_factor": cfg.indexer_mscale,
                "indexer_budget": cfg.export_indexer_budget,
            }
            if cfg.write_rope_to_config
            else None
        )
        patch_report = patch_hf_snapshot_with_indexer(
            cfg.patch_snapshot_src,
            cfg.patch_snapshot_dst,
            final_ckpt,
            write_rope_config=rope_override,
        )
        logger.info("Patched stock-vLLM HF snapshot: %s", patch_report)

    final_per_device_memory = (
        {str(d): cuda_memory_snapshot(d) for d in active_cuda_devices}
        if active_cuda_devices
        else None
    )
    summary = {
        "status": "ok",
        "steps_completed": len(history),
        "elapsed_sec": round(time.perf_counter() - t_train_start, 2),
        "split_layer": cfg.split_layer,
        "per_device_memory": final_per_device_memory,
        "first_step": history[0] if history else None,
        "final_step": final_metrics,
        "final_checkpoint": str(final_ckpt),
        "patch_report": patch_report,
    }
    write_text_resilient(
        cfg.output_dir / "summary.json",
        json.dumps(summary, indent=2) + "\n",
        local_mirror_path=(cfg.local_log_dir / "summary.json") if cfg.local_log_dir else None,
        allow_local_fallback=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Recipe YAML Resolution & CLI Entrypoint
# ---------------------------------------------------------------------------

_RECIPE_FIELD_TYPES: dict[str, tuple[str, str]] = {
    "model": ("model", "str"),
    "output_dir": ("output_dir", "path"),
    "local_log_dir": ("local_log_dir", "opt_path"),
    "device": ("device", "str"),
    "placement": ("placement", "opt_str"),
    "split_layer": ("split_layer", "opt_int"),
    "experts_in_4bit": ("experts_in_4bit", "bool"),
    "moe_chunk_size": ("moe_chunk_size", "int"),
    "max_gpu_memory_gib": ("max_gpu_memory_gib", "opt_int"),
    "trust_remote_code": ("trust_remote_code", "bool"),
    "init_indexer": ("init_indexer", "opt_path"),
    "indexer_fp32_weights": ("indexer_fp32_weights", "bool"),
    "rope_type": ("rope_type", "str"),
    "max_target_pos": ("max_target_pos", "int"),
    "original_max_position_embeddings": ("orig_max_pos", "int"),
    "orig_max_pos": ("orig_max_pos", "int"),
    "yarn_factor": ("yarn_factor", "float"),
    "yarn_beta_fast": ("yarn_beta_fast", "float"),
    "yarn_beta_slow": ("yarn_beta_slow", "float"),
    "student_rope_theta": ("student_rope_theta", "opt_float"),
    "indexer_mscale": ("indexer_mscale", "opt_float"),
    "export_indexer_budget": ("export_indexer_budget", "opt_int"),
    "seq_len": ("seq_len", "int"),
    "position_mode": ("position_mode", "str"),
    "short_mix_ratio": ("short_mix_ratio", "float"),
    "pose_num_chunks": ("pose_num_chunks", "int"),
    "pose_anchor_tokens": ("pose_anchor_tokens", "int"),
    "pose_min_span": ("pose_min_span", "int"),
    "pose_short_max_pos": ("pose_short_max_pos", "int"),
    "hard_distractor_mix_prob": ("hard_distractor_mix_prob", "float"),
    "backbone_attn_mode": ("backbone_attn_mode", "str"),
    "teacher_rope_mode": ("teacher_rope_mode", "str"),
    "qsa_indexer_chunk_size": ("qsa_indexer_chunk_size", "int"),
    "num_sampled_queries": ("num_sampled_queries", "int"),
    "query_chunk_size": ("query_chunk_size", "int"),
    "tail_query_fraction": ("tail_query_fraction", "float"),
    "priority_query_fraction": ("priority_query_fraction", "float"),
    "teacher_head_agg": ("teacher_head_agg", "str"),
    "student_temperature": ("student_temperature", "float"),
    "teacher_temperature": ("teacher_temperature", "float"),
    "student_relu_leak": ("student_relu_leak", "float"),
    "evidence_boost_alpha": ("evidence_boost_alpha", "float"),
    "bg_margin_weight": ("bg_margin_weight", "float"),
    "bg_quantile": ("bg_quantile", "float"),
    "bg_score_floor": ("bg_score_floor", "float"),
    "bg_margin": ("bg_margin", "float"),
    "bg_margin_hinge_ratio": ("bg_margin_hinge_ratio", "float"),
    "bg_top_pos": ("bg_top_pos", "int"),
    "bg_hard_neg": ("bg_hard_neg", "int"),
    "recall_k": ("recall_k", "int"),
    "steps": ("steps", "int"),
    "start_step": ("start_step", "int"),
    "grad_accum": ("grad_accum", "int"),
    "lr": ("lr", "float"),
    "min_lr_ratio": ("min_lr_ratio", "float"),
    "warmup_steps": ("warmup_steps", "int"),
    "weight_decay": ("weight_decay", "float"),
    "max_grad_norm": ("max_grad_norm", "float"),
    "save_every": ("save_every", "int"),
    "log_every": ("log_every", "int"),
    "seed": ("seed", "int"),
    "patch_snapshot_src": ("patch_snapshot_src", "opt_path"),
    "patch_snapshot_dst": ("patch_snapshot_dst", "opt_path"),
    "write_rope_to_config": ("write_rope_to_config", "bool"),
}


def _coerce_recipe_value(kind: str, value: Any) -> Any:
    if kind.startswith("opt_"):
        if value is None:
            return None
        kind = kind[4:]
    if kind == "str":
        return str(value)
    if kind == "int":
        if isinstance(value, bool):
            raise ValueError(f"Expected integer, got bool {value!r}")
        return int(value)
    if kind == "float":
        if isinstance(value, bool):
            raise ValueError(f"Expected float, got bool {value!r}")
        return float(value)
    if kind == "bool":
        return bool(value)
    if kind == "path":
        return Path(str(value))
    raise ValueError(f"Unsupported recipe field coercion kind: {kind!r}")


def resolve_recipe_path(recipe_ref: str) -> Path:
    """Resolve a local YAML recipe path or catalog ID (e.g. ``distill/qwen4-4m-qsa-indexer``)."""
    candidate = Path(recipe_ref).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    from actuator.recipes.catalog import fetch_catalog

    return fetch_catalog(recipe_ref)


def load_recipe_defaults(recipe_ref: str) -> dict[str, Any]:
    """Load default CLI hyperparameter overrides from an Actuator recipe YAML file or catalog ID."""
    import yaml

    path = resolve_recipe_path(recipe_ref)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Recipe YAML at {path} must be a mapping, got {type(raw).__name__}")

    defaults: dict[str, Any] = {}

    if raw.get("model") is not None:
        defaults["model"] = str(raw["model"])

    run_sec = raw.get("run")
    if isinstance(run_sec, Mapping) and run_sec.get("seed") is not None:
        defaults["seed"] = int(run_sec["seed"])

    if raw.get("report") is not None:
        defaults["output_dir"] = Path(str(raw["report"]))

    budget_sec = raw.get("budget")
    if isinstance(budget_sec, Mapping) and budget_sec.get("steps") is not None:
        defaults["steps"] = int(budget_sec["steps"])

    transform_sec = raw.get("transform")
    if isinstance(transform_sec, Mapping):
        if transform_sec.get("temperature") is not None:
            defaults["teacher_temperature"] = float(transform_sec["temperature"])
        ds = transform_sec.get("dataset")
        if isinstance(ds, str) and ds.strip():
            ds_path = Path(ds).expanduser()
            if ds_path.exists():
                defaults["data_path"] = [ds_path]

    training_sec = raw.get("training")
    if isinstance(training_sec, Mapping):
        if training_sec.get("learning_rate") is not None:
            defaults["lr"] = float(training_sec["learning_rate"])
        if training_sec.get("weight_decay") is not None:
            defaults["weight_decay"] = float(training_sec["weight_decay"])
        if training_sec.get("max_length") is not None:
            defaults["seq_len"] = int(training_sec["max_length"])
        if training_sec.get("gradient_accumulation_steps") is not None:
            defaults["grad_accum"] = int(training_sec["gradient_accumulation_steps"])
        if training_sec.get("save_steps") is not None:
            defaults["save_every"] = int(training_sec["save_steps"])
        if training_sec.get("moe_chunk_size") is not None:
            defaults["moe_chunk_size"] = int(training_sec["moe_chunk_size"])
        if training_sec.get("experts_in_4bit") is not None:
            defaults["experts_in_4bit"] = bool(training_sec["experts_in_4bit"])
        if training_sec.get("warmup_ratio") is not None:
            steps_ref = int(defaults.get("steps", 400))
            defaults["warmup_steps"] = max(0, round(steps_ref * float(training_sec["warmup_ratio"])))

    # Apply direct flat keys (if any) and `trainer_args` (highest recipe priority).
    for container in (raw, raw.get("trainer_args")):
        if not isinstance(container, Mapping):
            continue
        for key, value in container.items():
            if key in ("data_paths", "data_path") and value is not None:
                if isinstance(value, (str, Path)):
                    defaults["data_path"] = [Path(str(value))]
                elif isinstance(value, Sequence):
                    defaults["data_path"] = [Path(str(item)) for item in value]
                continue
            spec = _RECIPE_FIELD_TYPES.get(str(key))
            if spec is not None:
                dest_name, kind = spec
                defaults[dest_name] = _coerce_recipe_value(kind, value)

    return defaults


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m actuator.adapters.trl.qsa_indexer_4m",
        description=(
            "Frozen-Backbone QSAIndexer Per-Layer KL Distillation Trainer for 4M Qwen4-35B-A3B "
            "(Native-1x Teacher -> YaRN-4x PoSE Student + Background ReLU Noise Suppression + stock vLLM export)."
        ),
    )
    p.add_argument(
        "--recipe",
        default=None,
        help=(
            "Optional Actuator YAML recipe path or catalog ID (e.g. "
            "'distill/qwen4-4m-qsa-indexer' or "
            "'recipes/catalog/distill/qwen4-4m-qsa-indexer.yaml') providing default "
            "hyperparameters; any explicit CLI flag overrides the recipe."
        ),
    )

    # Standalone export/patch mode (zero GPU usage!)
    p.add_argument(
        "--export-only",
        action="store_true",
        help="Skip training and patch a BF16/FP8 HF snapshot with an existing qsa_indexer.safetensors.",
    )
    p.add_argument("--indexer-weights", type=Path, default=None, help="Path to qsa_indexer.safetensors (for --export-only).")

    # Model & hardware
    p.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    p.add_argument("--output-dir", type=Path, default=Path("qsa_indexer_4m_out"))
    p.add_argument(
        "--local-log-dir",
        type=Path,
        default=None,
        help="Optional local directory mirror for network-filesystem I/O resilience.",
    )
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--placement",
        choices=("1gpu", "2gpu"),
        default=None,
        help=(
            "GPU placement shortcut: '2gpu' enables split-layer 2x 24 GB pipeline loading "
            "(defaults --split-layer to 20 when omitted); '1gpu' keeps single-GPU placement."
        ),
    )
    p.add_argument(
        "--split-layer",
        type=int,
        default=None,
        help=(
            "Optional 2-GPU pipeline split layer index (e.g. 20 on 2x 24 GB RTX 3090): "
            "places embed_tokens + layers[0..split_layer-1] on cuda:0, layers[split_layer..N-1] + tail on cuda:1, "
            "PLE ngram_embedding on CPU, and streams MoE experts into 4-bit NF4. Default None preserves single-GPU path."
        ),
    )
    p.add_argument("--experts-in-4bit", dest="experts_in_4bit", action="store_true", default=True)
    p.add_argument("--no-experts-in-4bit", dest="experts_in_4bit", action="store_false")
    p.add_argument("--moe-chunk-size", type=int, default=16384)
    p.add_argument("--max-gpu-memory-gib", type=int, default=None)
    p.add_argument("--trust-remote-code", action="store_true", default=False)
    p.add_argument("--init-indexer", type=Path, default=None, help="Resume from saved qsa_indexer.safetensors.")
    p.add_argument("--indexer-fp32", dest="indexer_fp32_weights", action="store_true", default=True)
    p.add_argument("--no-indexer-fp32", dest="indexer_fp32_weights", action="store_false")

    # Student YaRN / smooth-NTK 4M RoPE (and configurable QSAIndexer mscale)
    p.add_argument("--rope-type", choices=("yarn", "default"), default="yarn")
    p.add_argument("--max-target-pos", type=int, default=4_194_304)
    p.add_argument("--orig-max-pos", type=int, default=1_048_576)
    p.add_argument("--yarn-factor", type=float, default=4.0)
    p.add_argument("--yarn-beta-fast", type=float, default=32.0)
    p.add_argument("--yarn-beta-slow", type=float, default=1.0)
    p.add_argument(
        "--student-rope-theta",
        type=float,
        default=None,
        help="Override student QSAIndexer rope_theta (e.g. 41829366.0 for smooth ntk4x_ms1.0 with --rope-type default); teacher keeps native 1e7.",
    )
    p.add_argument(
        "--indexer-mscale",
        "--yarn-attention-factor",
        dest="indexer_mscale",
        type=float,
        default=None,
        help="Explicit cos/sin mscale for student QSAIndexer RoPE (None -> stock YaRN default 0.1*ln(factor)+1, or 1.0 for default/NTK).",
    )
    p.add_argument(
        "--export-indexer-budget",
        type=int,
        default=None,
        help="Optional indexer_budget (e.g. 8192) written to patched snapshot config.json when --write-rope-config is set.",
    )

    # Real-prose data & PoSE / ShortMix
    p.add_argument(
        "--data-path",
        type=Path,
        action="append",
        default=None,
        help="Real prose .txt/.jsonl/.json file or directory (repeatable; never synthetic integers).",
    )
    p.add_argument("--seq-len", type=int, default=32_768)
    p.add_argument("--position-mode", choices=("pose", "contiguous"), default="pose")
    p.add_argument("--short-mix-ratio", type=float, default=0.35)
    p.add_argument("--pose-num-chunks", type=int, default=6)
    p.add_argument("--pose-anchor-tokens", type=int, default=1024)
    p.add_argument("--pose-min-span", type=int, default=1_048_576)
    p.add_argument("--pose-short-max-pos", type=int, default=1_048_576)
    p.add_argument("--hard-distractor-mix-prob", type=float, default=0.35)

    # Distillation objective
    p.add_argument("--backbone-attn-mode", choices=("dense_sdpa", "sparse_qsa"), default="dense_sdpa")
    p.add_argument(
        "--teacher-rope-mode",
        choices=("native_unshifted", "same"),
        default="native_unshifted",
        help="'native_unshifted' (default, mandatory): unstretched 1x teacher at 0..S-1; 'same': ablation only.",
    )
    p.add_argument("--qsa-indexer-chunk-size", type=int, default=1024)
    p.add_argument("--num-sampled-queries", type=int, default=512)
    p.add_argument("--query-chunk-size", type=int, default=128)
    p.add_argument("--tail-query-fraction", type=float, default=0.40)
    p.add_argument("--priority-query-fraction", type=float, default=0.20)
    p.add_argument("--teacher-head-agg", choices=("mean", "max", "mean_max"), default="mean")
    p.add_argument("--student-temperature", type=float, default=1.0)
    p.add_argument("--teacher-temperature", type=float, default=1.0)
    p.add_argument("--student-relu-leak", type=float, default=0.0)
    p.add_argument("--evidence-boost-alpha", type=float, default=0.0)

    # Background ReLU noise suppression & hard-negative margin (Context Competition fix)
    p.add_argument("--bg-margin-weight", type=float, default=0.1)
    p.add_argument("--bg-quantile", type=float, default=0.90)
    p.add_argument("--bg-score-floor", type=float, default=0.0)
    p.add_argument("--bg-margin", type=float, default=1.0)
    p.add_argument("--bg-margin-hinge-ratio", type=float, default=0.5)
    p.add_argument("--bg-top-pos", type=int, default=32)
    p.add_argument("--bg-hard-neg", type=int, default=64)
    p.add_argument("--recall-k", type=int, default=512)

    # Optimization & schedule
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--start-step", type=int, default=0)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)

    # Stock vLLM snapshot patcher
    p.add_argument("--patch-snapshot-src", type=Path, default=None)
    p.add_argument("--patch-snapshot-dst", type=Path, default=None)
    p.add_argument(
        "--write-rope-to-config",
        "--write-rope-config",
        dest="write_rope_to_config",
        action="store_true",
        default=False,
    )
    p.add_argument(
        "--no-write-rope-to-config",
        dest="write_rope_to_config",
        action="store_false",
    )
    return p


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--recipe", default=None)
    pre.add_argument("--split-layer", type=int, default=None)
    pre_args, _ = pre.parse_known_args(argv)

    p = _build_parser()
    recipe_data_paths: list[Path] | None = None
    if pre_args.recipe:
        recipe_defaults = load_recipe_defaults(pre_args.recipe)
        recipe_data_paths = recipe_defaults.pop("data_path", None)
        p.set_defaults(**recipe_defaults)

    args = p.parse_args(argv)
    if args.data_path is None:
        args.data_path = list(recipe_data_paths) if recipe_data_paths else []

    if args.placement == "2gpu" and args.split_layer is None:
        args.split_layer = 20
    elif args.placement == "1gpu" and pre_args.split_layer is None:
        args.split_layer = None

    return args


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = parse_args(argv)

    if args.export_only:
        if args.indexer_weights is None or args.patch_snapshot_src is None or args.patch_snapshot_dst is None:
            raise SystemExit(
                "--export-only requires --indexer-weights, --patch-snapshot-src, and --patch-snapshot-dst"
            )
        rope_override = (
            {
                "rope_type": args.rope_type,
                "rope_theta": args.student_rope_theta,
                "max_position_embeddings": args.max_target_pos,
                "original_max_position_embeddings": args.orig_max_pos,
                "factor": args.yarn_factor,
                "beta_fast": args.yarn_beta_fast,
                "beta_slow": args.yarn_beta_slow,
                "attention_factor": args.indexer_mscale,
                "indexer_budget": args.export_indexer_budget,
            }
            if args.write_rope_to_config
            else None
        )
        report = patch_hf_snapshot_with_indexer(
            args.patch_snapshot_src,
            args.patch_snapshot_dst,
            args.indexer_weights,
            write_rope_config=rope_override,
        )
        print(json.dumps(report, indent=2), flush=True)
        return 0

    if not args.data_path:
        raise SystemExit("At least one --data-path pointing to real prose (.txt/.jsonl/.json) is required.")

    cfg = IndexerDistillConfig(
        model=args.model,
        output_dir=args.output_dir,
        local_log_dir=args.local_log_dir,
        device=args.device,
        split_layer=args.split_layer,
        experts_in_4bit=args.experts_in_4bit,
        moe_chunk_size=args.moe_chunk_size,
        max_gpu_memory_gib=args.max_gpu_memory_gib,
        trust_remote_code=args.trust_remote_code,
        init_indexer=args.init_indexer,
        indexer_fp32_weights=args.indexer_fp32_weights,
        rope_type=args.rope_type,
        max_target_pos=args.max_target_pos,
        original_max_position_embeddings=args.orig_max_pos,
        yarn_factor=args.yarn_factor,
        yarn_beta_fast=args.yarn_beta_fast,
        yarn_beta_slow=args.yarn_beta_slow,
        student_rope_theta=args.student_rope_theta,
        indexer_mscale=args.indexer_mscale,
        export_indexer_budget=args.export_indexer_budget,
        data_paths=tuple(args.data_path),
        seq_len=args.seq_len,
        position_mode=args.position_mode,
        short_mix_ratio=args.short_mix_ratio,
        pose_num_chunks=args.pose_num_chunks,
        pose_anchor_tokens=args.pose_anchor_tokens,
        pose_min_span=args.pose_min_span,
        pose_short_max_pos=args.pose_short_max_pos,
        hard_distractor_mix_prob=args.hard_distractor_mix_prob,
        backbone_attn_mode=args.backbone_attn_mode,
        teacher_rope_mode=args.teacher_rope_mode,
        qsa_indexer_chunk_size=args.qsa_indexer_chunk_size,
        num_sampled_queries=args.num_sampled_queries,
        query_chunk_size=args.query_chunk_size,
        tail_query_fraction=args.tail_query_fraction,
        priority_query_fraction=args.priority_query_fraction,
        teacher_head_agg=args.teacher_head_agg,
        student_temperature=args.student_temperature,
        teacher_temperature=args.teacher_temperature,
        student_relu_leak=args.student_relu_leak,
        evidence_boost_alpha=args.evidence_boost_alpha,
        bg_margin_weight=args.bg_margin_weight,
        bg_quantile=args.bg_quantile,
        bg_score_floor=args.bg_score_floor,
        bg_margin=args.bg_margin,
        bg_margin_hinge_ratio=args.bg_margin_hinge_ratio,
        bg_top_pos=args.bg_top_pos,
        bg_hard_neg=args.bg_hard_neg,
        recall_k=args.recall_k,
        steps=args.steps,
        start_step=args.start_step,
        grad_accum=args.grad_accum,
        lr=args.lr,
        min_lr_ratio=args.min_lr_ratio,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        save_every=args.save_every,
        log_every=args.log_every,
        seed=args.seed,
        patch_snapshot_src=args.patch_snapshot_src,
        patch_snapshot_dst=args.patch_snapshot_dst,
        write_rope_to_config=args.write_rope_to_config,
    )
    summary = train_qsa_indexer_4m(cfg)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
