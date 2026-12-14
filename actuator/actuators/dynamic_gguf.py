"""Open dynamic mixed-precision GGUF allocation, VRAM/KV/MoE budgeting, and KLD bracket search.

Apache-2.0, pure stdlib at import time (zero ``torch`` and zero Studio/server imports).

Builds transparently on pinned ``llama.cpp`` primitives:

* Reads 16-bit GGUF headers via bundled ``gguf-py`` (``convert/gguf-py``) with a pure-stdlib
  GGUF v2/v3 header fallback.
* Applies published structural role-protection tiers over real GGUF tensor names (protecting
  norms, MoE routers, state-space outputs, token embeddings, output head, shared experts, edge
  layers, and attention value/output projections above bulk MLP/routed-expert projections).
* Enforces exact ``ggml`` block-width divisibility (``QK_K = 256``, ``QK = 32``) on every override
  and writes anchored regex lines (``^blk\\.5\\.ffn_down\\.weight$=iq3_s``) to
  ``--tensor-type-file`` using verified ``ggml_type`` names.
* Budgets GPU weights + KV cache (``--context``, ``--kv-quant``) + runtime compute buffer reserve
  + optional hybrid ``--cpu-moe`` routed-expert RAM offload, verifying selected candidates with
  ``llama-quantize --dry-run`` and refusing infeasible budgets before quantization starts.
* Brackets the discrete dynamic tier ladder under ``--max-kld`` in at most 3 to 4 judge passes.
"""

from __future__ import annotations

import ast
import hashlib
import heapq
import json
import math
import os
import re
import shlex
import struct
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Literal

from actuator.errors import ActuatorRefusal

__all__ = [
    "ALLOCATION_SCHEMA",
    "BASELINE_GROUP",
    "DEFAULT_GENERAL_CALIBRATION_TEXTS",
    "DYNAMIC_TIERS",
    "FTYPE_TO_GGML_TYPE",
    "GGML_BLOCK_SIZES",
    "GGML_BLOCK_SPECS",
    "GGML_TYPE_NAMES",
    "IMATRIX_PRESET_ANCHORS",
    "IMATRIX_RUNGS",
    "KV_QUANT_BYTES",
    "KV_QUANT_BYTES_PER_ELEM",
    "K_RUNGS",
    "PRESET_ANCHORS",
    "PROTECTED_FLOOR",
    "PROTECTED_ROLES",
    "AllocationMask",
    "AllocationPlan",
    "DynamicTier",
    "GGUFByteModel",
    "GGUFInventory",
    "ImatrixStat",
    "KldSearchResult",
    "KldTrial",
    "TensorInfo",
    "TensorMeta",
    "TensorRole",
    "WaterFillRole",
    "allocate_imatrix",
    "allocate_kl_surrogate",
    "allocation_to_cli_flags",
    "anchor_plan",
    "build_llama_server_command",
    "build_tier_overrides",
    "canonical_ggml_type",
    "canonical_tensor_type",
    "classify_gguf_tensor",
    "classify_tensor_role",
    "estimate_kv_cache_bytes",
    "estimate_plan_bytes",
    "estimate_runtime_overhead_bytes",
    "estimate_runtime_reserve_bytes",
    "estimate_tensor_bytes",
    "format_tensor_type_line",
    "inspect_gguf_tensors",
    "layout_sha256",
    "load_allocation_mask",
    "measure_quant_size_dry_run",
    "measure_solo_group_kls",
    "parse_byte_size",
    "parse_dry_run_bytes",
    "parse_vram_budget",
    "plan_dynamic_allocation",
    "prepare_calibration_texts",
    "preset_type_maps",
    "read_gguf_inventory",
    "read_imatrix",
    "read_imatrix_importance",
    "resolve_llama_fallback_type",
    "safe_type_for_tensor",
    "save_allocation_mask",
    "search_max_kld",
    "select_by_max_kld",
    "sha256_file",
    "summarize_tier_allocation",
    "supports_mtp_flag",
    "write_tensor_type_file",
]

# Exact (block_elements, block_bytes) matching gguf-py GGML_QUANT_SIZES at llama.cpp b11669.
GGML_BLOCK_SIZES: dict[str, tuple[int, int]] = {
    "f32": (1, 4),
    "f16": (1, 2),
    "bf16": (1, 2),
    "f64": (1, 8),
    "i8": (1, 1),
    "i16": (1, 2),
    "i32": (1, 4),
    "i64": (1, 8),
    "q4_0": (32, 18),
    "q4_1": (32, 20),
    "q5_0": (32, 22),
    "q5_1": (32, 24),
    "q8_0": (32, 34),
    "q8_1": (32, 36),
    "q2_k": (256, 84),
    "q3_k": (256, 110),
    "q4_k": (256, 144),
    "q5_k": (256, 176),
    "q6_k": (256, 210),
    "q8_k": (256, 292),
    "iq2_xxs": (256, 66),
    "iq2_xs": (256, 74),
    "iq3_xxs": (256, 98),
    "iq1_s": (256, 50),
    "iq4_nl": (32, 18),
    "iq3_s": (256, 110),
    "iq2_s": (256, 82),
    "iq4_xs": (256, 136),
    "iq1_m": (256, 56),
    "tq1_0": (256, 54),
    "tq2_0": (256, 66),
    "mxfp4": (32, 17),
    "nvfp4": (64, 36),
    "q1_0": (128, 18),
    "q2_0": (64, 18),
}

# Exact GGMLQuantizationType enum values from gguf-py/gguf/constants.py at llama.cpp b11669.
_GGML_TYPE_ID_TO_NAME: dict[int, str] = {
    0: "f32",
    1: "f16",
    2: "q4_0",
    3: "q4_1",
    6: "q5_0",
    7: "q5_1",
    8: "q8_0",
    9: "q8_1",
    10: "q2_k",
    11: "q3_k",
    12: "q4_k",
    13: "q5_k",
    14: "q6_k",
    15: "q8_k",
    16: "iq2_xxs",
    17: "iq2_xs",
    18: "iq3_xxs",
    19: "iq1_s",
    20: "iq4_nl",
    21: "iq3_s",
    22: "iq2_s",
    23: "iq4_xs",
    24: "i8",
    25: "i16",
    26: "i32",
    27: "i64",
    28: "f64",
    29: "iq1_m",
    30: "bf16",
    34: "tq1_0",
    35: "tq2_0",
    39: "mxfp4",
    40: "nvfp4",
    41: "q1_0",
    42: "q2_0",
}

# Map file-level llama_ftype mix names to the exact per-tensor ggml_type accepted by
# llama-quantize --tensor-type / --tensor-type-file (ggml.c type_traits).
FTYPE_TO_GGML_TYPE: dict[str, str] = {
    "q2_k_s": "q2_k",
    "q3_k_s": "q3_k",
    "q3_k_m": "q3_k",
    "q3_k_l": "q3_k",
    "q4_k_s": "q4_k",
    "q4_k_m": "q4_k",
    "q5_k_s": "q5_k",
    "q5_k_m": "q5_k",
    "iq3_xs": "iq3_s",
    "iq3_m": "iq3_s",
    "iq2_m": "iq2_s",
    "mxfp4_moe": "mxfp4",
}

# Supported llama.cpp KV cache dtypes (-ctk / -ctv) and exact bytes per scalar element.
KV_QUANT_BYTES: dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q5_1": 24.0 / 32.0,
    "q5_0": 22.0 / 32.0,
    "q4_1": 20.0 / 32.0,
    "q4_0": 18.0 / 32.0,
    "iq4_nl": 18.0 / 32.0,
}

_MIB = 1024 * 1024
_GIB = 1024 * 1024 * 1024
_RUNTIME_RESERVE_FLOOR_BYTES = 512 * _MIB
_RUNTIME_RESERVE_FRACTION = 0.10
_RAM_RESERVE_FLOOR_BYTES = 2 * _GIB
_RAM_RESERVE_FRACTION = 0.20

_SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]*)\s*$")
_SIZE_UNITS: dict[str, int] = {
    "": 1,
    "b": 1,
    "kb": 1000,
    "mb": 1000**2,
    "gb": 1000**3,
    "tb": 1000**4,
    "k": 1024,
    "kib": 1024,
    "m": 1024**2,
    "mib": 1024**2,
    "g": 1024**3,
    "gib": 1024**3,
    "t": 1024**4,
    "tib": 1024**4,
}

_BLK_LAYER_RE = re.compile(r"^blk\.(\d+)\.")
_ROUTED_PER_EXPERT_RE = re.compile(r"^blk\.\d+\.ffn_(?:gate|up|down|gate_up)\.\d+\.weight$")
_DRY_RUN_QUANT_RE = re.compile(
    r"quant\s+size\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*(MiB|GiB|MB|GB|KiB|KB|B)\b",
    re.IGNORECASE,
)
_DRY_RUN_MODEL_RE = re.compile(
    r"model\s+size\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*(MiB|GiB|MB|GB|KiB|KB|B)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TensorInfo:
    """Header metadata for one tensor inside a GGUF file.

    ``shape`` uses GGUF/ggml dimension order where ``shape[0]`` (``ne[0]``) is the contiguous
    inner row width (``cols``) checked for block divisibility.
    """

    name: str
    shape: tuple[int, ...]
    ggml_type: str
    n_elements: int
    n_bytes: int

    @property
    def cols(self) -> int:
        return self.shape[0] if self.shape else 0

    @property
    def ndim(self) -> int:
        return len(self.shape)


@dataclass(frozen=True)
class TensorRole:
    """Structural role classification for a GGUF tensor name."""

    role: str
    layer: int | None
    edge_layer: bool
    is_routed_expert: bool
    quantizable: bool


@dataclass(frozen=True)
class DynamicTier:
    """One discrete profile in the ordered dynamic mixed-precision ladder."""

    name: str
    base_type: str
    requires_imatrix: bool
    role_types: Mapping[str, str]
    edge_attn_type: str
    edge_mlp_type: str


# Ordered from highest quality to leanest size. Every per-tensor value is a verified ggml_type.
DYNAMIC_TIERS: tuple[DynamicTier, ...] = (
    DynamicTier(
        name="dynamic_q6",
        base_type="q6_k",
        requires_imatrix=False,
        role_types={
            "token_embd": "q6_k",
            "output": "q8_0",
            "shared_expert": "q8_0",
            "ssm_out": "q8_0",
            "attn_v_or_o": "q8_0",
            "attn_qk": "q6_k",
            "mlp_down": "q6_k",
            "mlp_gate_up": "q6_k",
            "other": "q6_k",
        },
        edge_attn_type="q8_0",
        edge_mlp_type="q8_0",
    ),
    DynamicTier(
        name="dynamic_q5",
        base_type="q5_k_m",
        requires_imatrix=False,
        role_types={
            "token_embd": "q6_k",
            "output": "q6_k",
            "shared_expert": "q6_k",
            "ssm_out": "q8_0",
            "attn_v_or_o": "q6_k",
            "attn_qk": "q5_k",
            "mlp_down": "q6_k",
            "mlp_gate_up": "q5_k",
            "other": "q5_k",
        },
        edge_attn_type="q6_k",
        edge_mlp_type="q6_k",
    ),
    DynamicTier(
        name="dynamic_q4_xl",
        base_type="q4_k_m",
        requires_imatrix=False,
        role_types={
            "token_embd": "q6_k",
            "output": "q6_k",
            "shared_expert": "q6_k",
            "ssm_out": "q8_0",
            "attn_v_or_o": "q6_k",
            "attn_qk": "q5_k",
            "mlp_down": "q5_k",
            "mlp_gate_up": "q4_k",
            "other": "q5_k",
        },
        edge_attn_type="q6_k",
        edge_mlp_type="q5_k",
    ),
    DynamicTier(
        name="dynamic_q4",
        base_type="q4_k_m",
        requires_imatrix=False,
        role_types={
            "token_embd": "q6_k",
            "output": "q6_k",
            "shared_expert": "q5_k",
            "ssm_out": "q8_0",
            "attn_v_or_o": "q5_k",
            "attn_qk": "q4_k",
            "mlp_down": "q4_k",
            "mlp_gate_up": "q4_k",
            "other": "q4_k",
        },
        edge_attn_type="q6_k",
        edge_mlp_type="q5_k",
    ),
    DynamicTier(
        name="dynamic_q3_xl",
        base_type="q3_k_m",
        requires_imatrix=False,
        role_types={
            "token_embd": "q6_k",
            "output": "q6_k",
            "shared_expert": "q5_k",
            "ssm_out": "q8_0",
            "attn_v_or_o": "q5_k",
            "attn_qk": "q4_k",
            "mlp_down": "iq4_xs",
            "mlp_gate_up": "q3_k",
            "other": "q4_k",
        },
        edge_attn_type="q5_k",
        edge_mlp_type="q4_k",
    ),
    DynamicTier(
        name="dynamic_q3",
        base_type="iq3_xs",
        requires_imatrix=True,
        role_types={
            "token_embd": "q5_k",
            "output": "q6_k",
            "shared_expert": "q4_k",
            "ssm_out": "q8_0",
            "attn_v_or_o": "q4_k",
            "attn_qk": "iq3_s",
            "mlp_down": "iq3_s",
            "mlp_gate_up": "iq3_xxs",
            "other": "q4_k",
        },
        edge_attn_type="q4_k",
        edge_mlp_type="q4_k",
    ),
    DynamicTier(
        name="dynamic_q2_xl",
        base_type="q2_k",
        requires_imatrix=True,
        role_types={
            "token_embd": "q4_k",
            "output": "q5_k",
            "shared_expert": "q4_k",
            "ssm_out": "q8_0",
            "attn_v_or_o": "q4_k",
            "attn_qk": "iq3_xxs",
            "mlp_down": "q2_k",
            "mlp_gate_up": "iq2_s",
            "other": "q3_k",
        },
        edge_attn_type="q4_k",
        edge_mlp_type="q3_k",
    ),
    DynamicTier(
        name="dynamic_iq2_xs",
        base_type="iq2_xs",
        requires_imatrix=True,
        role_types={
            "token_embd": "q4_k",
            "output": "q5_k",
            "shared_expert": "iq4_xs",
            "ssm_out": "q8_0",
            "attn_v_or_o": "iq3_s",
            "attn_qk": "iq2_s",
            "mlp_down": "iq2_xs",
            "mlp_gate_up": "iq2_xxs",
            "other": "iq3_s",
        },
        edge_attn_type="iq3_s",
        edge_mlp_type="iq3_s",
    ),
)


@dataclass(frozen=True)
class AllocationPlan:
    """Resolved dynamic GGUF allocation, VRAM/RAM accounting, and serving command."""

    tier_name: str
    base_type: str
    tensor_overrides: dict[str, str]
    total_model_bytes: int
    gpu_weight_bytes: int
    cpu_offload_bytes: int
    kv_bytes: int
    runtime_reserve_bytes: int
    total_vram_bytes: int
    target_vram_bytes: int | None
    context: int
    kv_quant: str
    cpu_moe_layers: int
    ram_budget_bytes: int | None
    measured_by_dry_run: bool
    llama_server_command: str
    alloc_mode: str | None = None
    allocation_mask: AllocationMask | None = None
    selection: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        """JSON-serializable representation for ``quantized.json['allocation']``."""
        payload: dict[str, Any] = {
            "tier_name": self.tier_name,
            "base_type": self.base_type,
            "override_count": len(self.tensor_overrides),
            "total_model_bytes": self.total_model_bytes,
            "gpu_weight_bytes": self.gpu_weight_bytes,
            "cpu_offload_bytes": self.cpu_offload_bytes,
            "kv_bytes": self.kv_bytes,
            "runtime_reserve_bytes": self.runtime_reserve_bytes,
            "total_vram_bytes": self.total_vram_bytes,
            "target_vram_bytes": self.target_vram_bytes,
            "context": self.context,
            "kv_quant": self.kv_quant,
            "cpu_moe_layers": self.cpu_moe_layers,
            "ram_budget_bytes": self.ram_budget_bytes,
            "measured_by_dry_run": self.measured_by_dry_run,
            "llama_server_command": self.llama_server_command,
        }
        if self.alloc_mode is not None:
            payload["alloc_mode"] = self.alloc_mode
        if self.allocation_mask is not None and self.allocation_mask.layout_sha256 is not None:
            payload["layout_sha256"] = self.allocation_mask.layout_sha256
        if self.selection is not None:
            payload["selection"] = dict(self.selection)
        elif self.allocation_mask is not None and self.allocation_mask.selection is not None:
            payload["selection"] = dict(self.allocation_mask.selection)
        return payload


@dataclass(frozen=True)
class KldTrial:
    """One measured point from a ``--max-kld`` bracket search."""

    tier_name: str
    base_type: str
    kld_mean: float
    estimated_bytes: int
    tensor_overrides: dict[str, str]


@dataclass(frozen=True)
class KldSearchResult:
    """Outcome of a bounded ``--max-kld`` bracket search across the dynamic tier ladder."""

    selected: KldTrial
    met_target: bool
    max_kld: float
    trials: tuple[KldTrial, ...]


def parse_byte_size(spec: str | int) -> int:
    """Parse a human-readable size string into exact integer bytes.

    SI units (``KB``, ``MB``, ``GB``, ``TB``) use powers of 1000; IEC units (``KiB``, ``MiB``,
    ``GiB``, ``TiB``) and single-letter shorthands (``K``, ``M``, ``G``, ``T``) use powers of 1024.
    Refuses malformed, empty, or non-positive values with :class:`ActuatorRefusal`.
    """
    if isinstance(spec, bool):
        raise ActuatorRefusal(
            f"invalid byte size {spec!r}; pass a positive size such as '8GB', '8GiB', or '6144MB'.",
            code="refused",
            facts={"spec": spec},
        )
    if isinstance(spec, int):
        if spec <= 0:
            raise ActuatorRefusal(
                f"byte size must be positive, got {spec}.",
                code="refused",
                facts={"spec": spec},
            )
        return spec
    if not isinstance(spec, str):
        raise ActuatorRefusal(
            f"invalid byte size {spec!r}; pass a string such as '8GB' or '12GiB'.",
            code="refused",
            facts={"spec": repr(spec)},
        )
    match = _SIZE_RE.match(spec)
    if match is None:
        raise ActuatorRefusal(
            f"cannot parse byte size {spec!r}; expected a positive number with optional unit "
            f"(B, KB, MB, GB, TB, KiB, MiB, GiB, TiB, K, M, G, T).",
            code="refused",
            facts={"spec": spec},
        )
    number = float(match.group(1))
    unit = match.group(2).lower()
    multiplier = _SIZE_UNITS.get(unit)
    if multiplier is None:
        raise ActuatorRefusal(
            f"unknown size unit {match.group(2)!r} in {spec!r}; use B, KB, MB, GB, TB, "
            f"KiB, MiB, GiB, TiB, K, M, G, or T.",
            code="refused",
            facts={"spec": spec, "unit": match.group(2)},
        )
    total = int(round(number * multiplier))
    if total <= 0:
        raise ActuatorRefusal(
            f"byte size must be positive, got {spec!r}.",
            code="refused",
            facts={"spec": spec},
        )
    return total


def _meta_get(gguf_meta: Mapping[str, Any], arch: str | None, suffix: str) -> Any:
    if arch:
        key = f"{arch}.{suffix}"
        if key in gguf_meta:
            return gguf_meta[key]
    if suffix in gguf_meta:
        return gguf_meta[suffix]
    for key, value in gguf_meta.items():
        if key.endswith(f".{suffix}"):
            return value
    return None


def estimate_runtime_reserve_bytes(target_vram_bytes: int) -> int:
    """Honest runtime/CUDA/Metal compute buffer reserve (~10% of VRAM, 512 MiB floor)."""
    if target_vram_bytes <= 0:
        return _RUNTIME_RESERVE_FLOOR_BYTES
    return max(_RUNTIME_RESERVE_FLOOR_BYTES, int(target_vram_bytes * _RUNTIME_RESERVE_FRACTION))


def estimate_kv_cache_bytes(
    gguf_meta: Mapping[str, Any] | GGUFInventory,
    *,
    context: int | None = None,
    context_length: int | None = None,
    kv_quant: str = "f16",
    kv_quant_v: str | None = None,
    include_runtime_reserve: bool = False,
    target_vram_bytes: int | None = None,
) -> int:
    """Compute exact K+V cache bytes across all layers from GGUF header metadata or inventory.

    Supports uniform ``attention.head_count_kv`` as well as per-layer KV-head lists (hybrid
    models), plus optional asymmetric ``kv_quant_v`` for the V cache. Accepts either a metadata
    mapping (with ``context``) or a :class:`GGUFInventory` (with ``context`` or
    ``context_length``). Validates dtypes against the dtypes supported by ``llama.cpp``.
    """
    eff_context = 4096 if (context is None and context_length is None) else (
        int(context) if context is not None else int(context_length)  # type: ignore[arg-type]
    )
    if eff_context <= 0:
        raise ActuatorRefusal(
            f"context length must be positive, got {eff_context}.",
            code="refused",
            facts={"context": eff_context},
        )
    if isinstance(gguf_meta, GGUFInventory):
        kv_key = kv_quant.strip().lower()
        if kv_key not in KV_QUANT_BYTES_PER_ELEM:
            supported = ", ".join(sorted(KV_QUANT_BYTES_PER_ELEM))
            raise ActuatorRefusal(
                f"Unsupported --kv-quant {kv_quant!r}. Supported values: {supported}.",
                code="compat_conflict",
                facts={"kv_quant": kv_quant, "supported": sorted(KV_QUANT_BYTES_PER_ELEM)},
            )
        kv_val_key = kv_quant_v.strip().lower() if kv_quant_v is not None else kv_key
        if kv_val_key not in KV_QUANT_BYTES_PER_ELEM:
            supported = ", ".join(sorted(KV_QUANT_BYTES_PER_ELEM))
            raise ActuatorRefusal(
                f"Unsupported --kv-quant {kv_quant_v!r}. Supported values: {supported}.",
                code="compat_conflict",
                facts={"kv_quant_v": kv_quant_v, "supported": sorted(KV_QUANT_BYTES_PER_ELEM)},
            )
        n_layers = max(int(gguf_meta.n_layers), 0)
        n_head_kv = max(int(gguf_meta.n_head_kv), 0)
        head_dim = max(int(gguf_meta.head_dim), 0)
        per_cache_elems = n_layers * n_head_kv * head_dim * eff_context
        kv_bytes = int(
            math.ceil(
                per_cache_elems
                * (KV_QUANT_BYTES_PER_ELEM[kv_key] + KV_QUANT_BYTES_PER_ELEM[kv_val_key])
            )
        )
        if include_runtime_reserve:
            reserve = estimate_runtime_reserve_bytes(target_vram_bytes or 0)
            return kv_bytes + reserve
        return kv_bytes
    context = eff_context
    kv_key = kv_quant.strip().lower()
    if kv_key not in KV_QUANT_BYTES:
        raise ActuatorRefusal(
            f"unsupported llama.cpp KV cache quant {kv_quant!r}; choose one of "
            f"{', '.join(KV_QUANT_BYTES)}.",
            code="compat_conflict",
            facts={"kv_quant": kv_quant, "allowed": list(KV_QUANT_BYTES)},
        )
    kv_val_key = kv_quant_v.strip().lower() if kv_quant_v is not None else kv_key
    if kv_val_key not in KV_QUANT_BYTES:
        raise ActuatorRefusal(
            f"unsupported llama.cpp V-cache quant {kv_quant_v!r}; choose one of "
            f"{', '.join(KV_QUANT_BYTES)}.",
            code="compat_conflict",
            facts={"kv_quant_v": kv_quant_v, "allowed": list(KV_QUANT_BYTES)},
        )
    arch_raw = gguf_meta.get("general.architecture")
    arch = str(arch_raw) if arch_raw is not None else None
    block_count = _meta_get(gguf_meta, arch, "block_count")
    if block_count is None or int(block_count) <= 0:
        raise ActuatorRefusal(
            "GGUF metadata is missing a valid block_count, so KV cache size cannot be computed.",
            code="refused",
            facts={"architecture": arch},
        )
    n_layers = int(block_count)
    n_head = _meta_get(gguf_meta, arch, "attention.head_count")
    n_head_kv = _meta_get(gguf_meta, arch, "attention.head_count_kv")
    if n_head_kv is None:
        n_head_kv = n_head
    if n_head_kv is None:
        raise ActuatorRefusal(
            "GGUF metadata is missing attention.head_count_kv / attention.head_count.",
            code="refused",
            facts={"architecture": arch},
        )
    n_embd = _meta_get(gguf_meta, arch, "embedding_length")
    default_head_dim: int | None = None
    if isinstance(n_embd, (int, float)) and isinstance(n_head, (int, float)) and int(n_head) > 0:
        default_head_dim = int(n_embd) // int(n_head)
    key_len = _meta_get(gguf_meta, arch, "attention.key_length")
    val_len = _meta_get(gguf_meta, arch, "attention.value_length")
    k_dim = int(key_len) if key_len is not None else (default_head_dim or 128)
    v_dim = int(val_len) if val_len is not None else (default_head_dim or k_dim)

    bpe_k = KV_QUANT_BYTES[kv_key]
    bpe_v = KV_QUANT_BYTES[kv_val_key]
    if isinstance(n_head_kv, (list, tuple)):
        total_kv_heads = sum(int(h) for h in n_head_kv)
    else:
        total_kv_heads = n_layers * int(n_head_kv)
    kv_bytes = int(math.ceil(context * total_kv_heads * (k_dim * bpe_k + v_dim * bpe_v)))
    if include_runtime_reserve:
        reserve = estimate_runtime_reserve_bytes(target_vram_bytes or 0)
        return kv_bytes + reserve
    return kv_bytes


# ---------------------------------------------------------------------------
# GGUF header inspection (bundled gguf-py first, pure-stdlib v2/v3 fallback)
# ---------------------------------------------------------------------------

_GGUF_SCALAR_FORMATS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # uint8
    1: ("<b", 1),   # int8
    2: ("<H", 2),   # uint16
    3: ("<h", 2),   # int16
    4: ("<I", 4),   # uint32
    5: ("<i", 4),   # int32
    6: ("<f", 4),   # float32
    7: ("<?", 1),   # bool
    10: ("<Q", 8),  # uint64
    11: ("<q", 8),  # int64
    12: ("<d", 8),  # float64
}


def _read_exact(stream: BinaryIO, count: int) -> bytes:
    data = stream.read(count)
    if len(data) != count:
        raise ActuatorRefusal("unexpected end of file while reading GGUF header.")
    return data


def _read_gguf_str(stream: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(stream, 8))
    return _read_exact(stream, length).decode("utf-8", errors="replace")


def _read_gguf_value(stream: BinaryIO, value_type: int) -> Any:
    if value_type == 8:  # STRING
        return _read_gguf_str(stream)
    if value_type == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", _read_exact(stream, 12))
        return [_read_gguf_value(stream, elem_type) for _ in range(count)]
    fmt_info = _GGUF_SCALAR_FORMATS.get(value_type)
    if fmt_info is None:
        raise ActuatorRefusal(f"unsupported GGUF metadata value type {value_type}.")
    fmt, size = fmt_info
    return struct.unpack(fmt, _read_exact(stream, size))[0]


def _read_gguf_header_stdlib(gguf_path: Path) -> tuple[dict[str, Any], list[TensorInfo]]:
    with gguf_path.open("rb") as stream:
        magic = _read_exact(stream, 4)
        if magic != b"GGUF":
            raise ActuatorRefusal(
                f"{gguf_path} is not a valid GGUF file (bad magic {magic!r}).",
                code="refused",
                facts={"path": str(gguf_path)},
            )
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(stream, 20))
        if version not in (2, 3):
            raise ActuatorRefusal(
                f"{gguf_path} declares unsupported GGUF version {version}.",
                code="refused",
                facts={"path": str(gguf_path), "version": version},
            )
        meta: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_gguf_str(stream)
            (value_type,) = struct.unpack("<I", _read_exact(stream, 4))
            meta[key] = _read_gguf_value(stream, value_type)

        tensors: list[TensorInfo] = []
        for _ in range(tensor_count):
            name = _read_gguf_str(stream)
            (n_dims,) = struct.unpack("<I", _read_exact(stream, 4))
            dims = struct.unpack(f"<{n_dims}Q", _read_exact(stream, 8 * n_dims))
            type_id, _offset = struct.unpack("<IQ", _read_exact(stream, 12))
            ggml_type = _GGML_TYPE_ID_TO_NAME.get(type_id, f"type_{type_id}")
            n_elements = math.prod(dims) if dims else 0
            block_elems, block_bytes = GGML_BLOCK_SIZES.get(ggml_type, (1, 2))
            n_bytes = math.ceil(n_elements / block_elems) * block_bytes if n_elements else 0
            tensors.append(
                TensorInfo(
                    name=name,
                    shape=tuple(int(d) for d in dims),
                    ggml_type=ggml_type,
                    n_elements=n_elements,
                    n_bytes=n_bytes,
                )
            )
    return meta, tensors


def _load_gguf_py(tools_dir: str | Path | None = None) -> Any | None:
    candidates: list[Path] = []
    if tools_dir is not None:
        candidates.append(Path(tools_dir) / "convert" / "gguf-py")
    else:
        try:
            from actuator.actuators._gguf_tools import locate_tools

            candidates.append(locate_tools() / "convert" / "gguf-py")
        except Exception:
            pass
    for path in candidates:
        if path.is_dir():
            text = str(path)
            if text not in sys.path:
                sys.path.insert(0, text)
            break
    try:
        import gguf  # type: ignore[import-not-found]

        return gguf
    except Exception:
        return None


def inspect_gguf_tensors(
    gguf_path: str | Path,
    *,
    tools_dir: str | Path | None = None,
) -> tuple[dict[str, Any], list[TensorInfo]]:
    """Read GGUF metadata and tensor headers using bundled ``gguf-py`` with a stdlib fallback."""
    path = Path(gguf_path)
    if not path.is_file():
        raise ActuatorRefusal(
            f"GGUF file does not exist: {path}.",
            code="refused",
            facts={"path": str(path)},
        )
    gguf_mod = _load_gguf_py(tools_dir)
    if gguf_mod is not None:
        try:
            reader = gguf_mod.GGUFReader(str(path), mode="r")
            meta: dict[str, Any] = {}
            for key, gguf_field in reader.fields.items():
                try:
                    value = gguf_field.contents()
                    if hasattr(value, "tolist"):
                        value = value.tolist()
                    meta[key] = value
                except Exception:
                    continue
            tensors: list[TensorInfo] = []
            for t in reader.tensors:
                ggml_type = t.tensor_type.name.lower()
                shape = tuple(int(d) for d in t.shape.tolist())
                tensors.append(
                    TensorInfo(
                        name=str(t.name),
                        shape=shape,
                        ggml_type=ggml_type,
                        n_elements=int(t.n_elements),
                        n_bytes=int(t.n_bytes),
                    )
                )
            return meta, tensors
        except Exception:
            pass
    return _read_gguf_header_stdlib(path)


# ---------------------------------------------------------------------------
# Tensor role classification, block-width guard, and --tensor-type-file writer
# ---------------------------------------------------------------------------


def classify_gguf_tensor(
    name: str,
    n_layers: int,
    *,
    ndim: int | None = None,
) -> TensorRole:
    """Classify a real GGUF tensor name into its structural quantization role."""
    layer_match = _BLK_LAYER_RE.match(name)
    layer = int(layer_match.group(1)) if layer_match else None
    edge_layer = layer is not None and (layer == 0 or (n_layers > 0 and layer == n_layers - 1))

    if name in ("token_embd.weight", "token_embd_per_layer.weight") or name.startswith(
        "token_embd."
    ):
        return TensorRole("token_embd", layer, edge_layer, False, quantizable=(ndim is None or ndim >= 2))
    if name == "output.weight":
        return TensorRole("output", layer, edge_layer, False, quantizable=(ndim is None or ndim >= 2))

    # Norms and biases are never quantized.
    if (
        "norm" in name
        or name.endswith(".bias")
        or ".bias." in name
        or (ndim is not None and ndim < 2)
    ):
        # Preserve router bias / exp_probs_b as moe_router while marking non-quantizable.
        if ".ffn_gate_inp." in name or ".exp_probs_b" in name:
            return TensorRole("moe_router", layer, edge_layer, False, quantizable=False)
        if ".ssm_a" in name or ".ssm_dt" in name or ".ssm_conv1d" in name:
            return TensorRole("ssm_out", layer, edge_layer, False, quantizable=False)
        return TensorRole("norm", layer, edge_layer, False, quantizable=False)

    # MoE routers / gating weights stay high precision (never quantized).
    if ".ffn_gate_inp" in name or ".exp_probs_b" in name:
        return TensorRole("moe_router", layer, edge_layer, False, quantizable=False)

    # Shared experts (must precede generic ffn_down / ffn_gate / ffn_up checks).
    if "_shexp." in name:
        return TensorRole("shared_expert", layer, edge_layer, False, quantizable=True)

    # State-space / linear-attention layers (Mamba / hybrid SSM).
    if ".ssm_out." in name or ".ssm_a" in name or ".ssm_dt" in name or ".ssm_conv1d" in name:
        is_non_quant = ".ssm_a" in name or ".ssm_dt" in name or ".ssm_conv1d" in name
        return TensorRole("ssm_out", layer, edge_layer, False, quantizable=not is_non_quant)

    # Attention value & output projections.
    if (
        name.endswith(".attn_v.weight")
        or name.endswith(".attn_output.weight")
        or name.endswith(".attn_kv_b.weight")
        or name.endswith(".attn_v_b.weight")
    ):
        return TensorRole("attn_v_or_o", layer, edge_layer, False, quantizable=True)

    # Attention query / key / fused QKV projections.
    if (
        name.endswith(".attn_q.weight")
        or name.endswith(".attn_k.weight")
        or name.endswith(".attn_qkv.weight")
        or name.endswith(".attn_q_a.weight")
        or name.endswith(".attn_q_b.weight")
        or name.endswith(".attn_kv_a_mqa.weight")
    ):
        return TensorRole("attn_qk", layer, edge_layer, False, quantizable=True)

    # Routed & dense MLP down projections.
    if (
        name.endswith(".ffn_down.weight")
        or name.endswith(".ffn_down_exps.weight")
        or (".ffn_down." in name and _ROUTED_PER_EXPERT_RE.match(name) is not None)
    ):
        routed = "_exps." in name or _ROUTED_PER_EXPERT_RE.match(name) is not None
        return TensorRole("mlp_down", layer, edge_layer, routed, quantizable=True)

    # Routed & dense MLP gate / up / fused gate_up projections.
    if (
        name.endswith(".ffn_gate.weight")
        or name.endswith(".ffn_up.weight")
        or name.endswith(".ffn_gate_exps.weight")
        or name.endswith(".ffn_up_exps.weight")
        or ".ffn_gate_up" in name
        or _ROUTED_PER_EXPERT_RE.match(name) is not None
    ):
        routed = "_exps." in name or _ROUTED_PER_EXPERT_RE.match(name) is not None
        return TensorRole("mlp_gate_up", layer, edge_layer, routed, quantizable=True)

    return TensorRole("other", layer, edge_layer, False, quantizable=True)


def canonical_ggml_type(name: str) -> str:
    """Resolve a GGUF type or file-level mix alias into a valid per-tensor ``ggml_type``."""
    lowered = name.strip().lower()
    resolved = FTYPE_TO_GGML_TYPE.get(lowered, lowered)
    if resolved not in GGML_BLOCK_SIZES:
        raise ActuatorRefusal(
            f"unknown GGUF tensor type {name!r}; expected a valid ggml type such as q4_k, q5_k, "
            f"q6_k, q8_0, iq3_s, iq4_xs, or f16.",
            code="refused",
            facts={"ggml_type": name},
        )
    return resolved


def safe_type_for_tensor(ggml_type: str, cols: int, *, orig_type: str = "f16") -> str:
    """Enforce ``cols % block_elements == 0`` divisibility, falling back cleanly if needed.

    Mirrors ``llama.cpp``'s ``tensor_type_fallback`` so every override written to
    ``--tensor-type-file`` is valid for ``llama-quantize`` and matches the byte budget.
    """
    target = canonical_ggml_type(ggml_type)
    block_elems, _ = GGML_BLOCK_SIZES[target]
    if block_elems == 1 or (cols > 0 and cols % block_elems == 0):
        return target
    if target in ("iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq4_xs"):
        fallback = "iq4_nl"
    elif target in ("q2_0", "q2_k", "q3_k", "tq1_0", "tq2_0", "q1_0"):
        fallback = "q4_0"
    elif target == "q4_k":
        fallback = "q5_0"
    elif target == "q5_k":
        fallback = "q5_1"
    elif target == "q6_k":
        fallback = "q8_0"
    else:
        fallback = "q8_0"
    fb_block, _ = GGML_BLOCK_SIZES[fallback]
    if cols > 0 and cols % fb_block == 0:
        return fallback
    if cols > 0 and cols % 32 == 0:
        return "q8_0"
    return orig_type if orig_type in ("f16", "bf16", "f32") else "f16"


def build_tier_overrides(
    tier: DynamicTier,
    tensors: Sequence[TensorInfo],
    gguf_meta: Mapping[str, Any],
) -> dict[str, str]:
    """Compute per-tensor ``ggml_type`` overrides for one dynamic tier with divisibility guards."""
    arch = gguf_meta.get("general.architecture")
    block_count = _meta_get(gguf_meta, str(arch) if arch else None, "block_count")
    if block_count is not None:
        n_layers = int(block_count)
    else:
        layer_ids = [
            int(m.group(1))
            for t in tensors
            if (m := _BLK_LAYER_RE.match(t.name)) is not None
        ]
        n_layers = (max(layer_ids) + 1) if layer_ids else 0

    overrides: dict[str, str] = {}
    for tensor in tensors:
        role = classify_gguf_tensor(tensor.name, n_layers, ndim=tensor.ndim)
        if not role.quantizable:
            continue
        wanted = tier.role_types.get(role.role, tier.role_types["other"])
        if role.edge_layer:
            if role.role in ("attn_v_or_o", "attn_qk"):
                wanted = tier.edge_attn_type
            elif role.role in ("mlp_down", "mlp_gate_up") and not role.is_routed_expert:
                wanted = tier.edge_mlp_type
        overrides[tensor.name] = safe_type_for_tensor(
            wanted, tensor.cols, orig_type=tensor.ggml_type
        )
    return overrides


def format_tensor_type_line(tensor_name: str, ggml_type: str) -> str:
    """Format one anchored ``--tensor-type-file`` line: ``^<escaped_name>$=<ggml_type>``."""
    if not tensor_name or any(ch.isspace() for ch in tensor_name):
        raise ActuatorRefusal(
            f"tensor name {tensor_name!r} is empty or contains whitespace, which "
            f"llama-quantize --tensor-type-file cannot parse.",
            code="refused",
            facts={"tensor_name": tensor_name},
        )
    resolved = canonical_ggml_type(ggml_type)
    anchored = f"^{re.escape(tensor_name)}$"
    return f"{anchored}={resolved}"


def write_tensor_type_file(overrides: Mapping[str, str], out_path: str | Path) -> Path:
    """Write anchored regex overrides to a ``--tensor-type-file`` consumed by ``llama-quantize``."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [format_tensor_type_line(name, overrides[name]) for name in sorted(overrides)]
    target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return target


# ---------------------------------------------------------------------------
# Exact dry-run sizing and fast analytical pre-screening
# ---------------------------------------------------------------------------


def _tensor_quant_bytes(tensor: TensorInfo, ggml_type: str) -> int:
    block_elems, block_bytes = GGML_BLOCK_SIZES[canonical_ggml_type(ggml_type)]
    if tensor.n_elements <= 0:
        return 0
    return math.ceil(tensor.n_elements / block_elems) * block_bytes


def estimate_plan_bytes(
    tensors: Sequence[TensorInfo],
    overrides: Mapping[str, str],
    *,
    header_bytes: int = 0,
) -> int:
    """Fast analytical byte estimate across all tensors (pre-screen before ``--dry-run``)."""
    total = max(0, int(header_bytes))
    for tensor in tensors:
        target = overrides.get(tensor.name, tensor.ggml_type)
        if target in GGML_BLOCK_SIZES:
            total += _tensor_quant_bytes(tensor, target)
        else:
            total += tensor.n_bytes
    return total


def parse_dry_run_bytes(output: str) -> int | None:
    """Parse ``llama-quantize --dry-run`` output into exact integer bytes."""
    for pattern in (_DRY_RUN_QUANT_RE, _DRY_RUN_MODEL_RE):
        matches = list(pattern.finditer(output))
        if matches:
            last = matches[-1]
            value = float(last.group(1))
            unit = last.group(2).lower()
            mult = _SIZE_UNITS.get(unit)
            if mult is not None:
                return int(round(value * mult))
    return None


def measure_quant_size_dry_run(
    quantize_bin: str | Path,
    base_gguf: str | Path,
    base_type: str,
    *,
    tensor_type_file: str | Path | None = None,
    imatrix_path: str | Path | None = None,
    cwd: str | Path | None = None,
) -> int:
    """Run ``llama-quantize --dry-run`` to measure exact quantized output bytes.

    Defaults to an isolated empty temporary working directory so llama.cpp never loads
    untrusted ``libggml-*`` backend libraries from the caller's working directory.
    """
    cmd = [str(Path(quantize_bin).expanduser().resolve())]
    if imatrix_path is not None:
        cmd.extend(["--imatrix", str(Path(imatrix_path).expanduser().resolve())])
    if tensor_type_file is not None:
        cmd.extend(["--tensor-type-file", str(Path(tensor_type_file).expanduser().resolve())])
    cmd.extend(["--dry-run", str(Path(base_gguf).expanduser().resolve()), base_type.upper()])
    if cwd is not None:
        done = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
            cwd=cwd,
        )
    else:
        with tempfile.TemporaryDirectory(prefix=".actuator-dryrun-cwd-") as empty_dir:
            done = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                errors="replace",
                check=False,
                cwd=empty_dir,
            )
    combined = f"{done.stdout}\n{done.stderr}"
    if done.returncode != 0:
        tail = "\n".join(combined.strip().splitlines()[-10:])
        raise ActuatorRefusal(
            f"llama-quantize --dry-run exited {done.returncode} for {base_type}: {tail}",
            facts={"returncode": done.returncode, "base_type": base_type},
        )
    measured = parse_dry_run_bytes(combined)
    if measured is None:
        raise ActuatorRefusal(
            f"could not parse quantized size from llama-quantize --dry-run output for {base_type}.",
            facts={"base_type": base_type},
        )
    return measured


# ---------------------------------------------------------------------------
# Hybrid --cpu-moe accounting, VRAM budget planning, and llama-server command
# ---------------------------------------------------------------------------


def build_llama_server_command(
    model_path: str | Path = "model.gguf",
    *,
    context: int = 4096,
    kv_quant: str = "f16",
    kv_quant_v: str | None = None,
    cpu_moe_layers: int = 0,
) -> str:
    """Build a ready-to-paste ``llama-server`` launch command matching the allocation plan."""
    kv = kv_quant.strip().lower()
    kv_v = kv_quant_v.strip().lower() if kv_quant_v is not None else kv
    parts = [
        "llama-server",
        "-m",
        str(model_path),
        "-c",
        str(int(context)),
        "-fa",
        "on",
        "-ctk",
        kv,
        "-ctv",
        kv_v,
    ]
    if cpu_moe_layers > 0:
        parts.extend(["--n-cpu-moe", str(int(cpu_moe_layers))])
    return shlex.join(parts)


def _split_gpu_and_moe_bytes(
    tensors: Sequence[TensorInfo],
    overrides: Mapping[str, str],
    n_layers: int,
    *,
    header_bytes: int,
    total_override_bytes: int | None = None,
) -> tuple[int, list[tuple[int, int]]]:
    """Return ``(total_bytes, [(layer_idx, routed_expert_bytes), ...])`` sorted by layer."""
    layer_expert_bytes: dict[int, int] = {}
    analytical_total = max(0, int(header_bytes))
    for tensor in tensors:
        role = classify_gguf_tensor(tensor.name, n_layers, ndim=tensor.ndim)
        target = overrides.get(tensor.name, tensor.ggml_type)
        size = _tensor_quant_bytes(tensor, target) if target in GGML_BLOCK_SIZES else tensor.n_bytes
        analytical_total += size
        if role.is_routed_expert and role.layer is not None:
            layer_expert_bytes[role.layer] = layer_expert_bytes.get(role.layer, 0) + size

    total_bytes = total_override_bytes if total_override_bytes is not None else analytical_total
    if (
        total_override_bytes is not None
        and analytical_total > 0
        and total_override_bytes != analytical_total
    ):
        scale = total_override_bytes / analytical_total
        per_layer = [
            (layer, int(round(b * scale))) for layer, b in sorted(layer_expert_bytes.items())
        ]
    else:
        per_layer = sorted(layer_expert_bytes.items())
    return total_bytes, per_layer


def _resolve_cpu_moe_offload(
    total_model_bytes: int,
    moe_layer_bytes: Sequence[tuple[int, int]],
    *,
    cpu_moe: str | int | None,
    available_gpu_bytes: int,
    available_ram_bytes: int | None,
) -> tuple[int, int, int, bool]:
    """Return ``(cpu_moe_layers, gpu_weight_bytes, cpu_offload_bytes, fits_all)``."""
    if cpu_moe is None or cpu_moe == 0 or not moe_layer_bytes:
        fits = total_model_bytes <= available_gpu_bytes
        return 0, total_model_bytes, 0, fits

    n_moe = len(moe_layer_bytes)
    if isinstance(cpu_moe, str):
        if cpu_moe.strip().lower() != "auto":
            raise ActuatorRefusal(
                f"invalid --cpu-moe value {cpu_moe!r}; use 'auto' or a non-negative integer.",
                code="refused",
                facts={"cpu_moe": cpu_moe},
            )
        # Pick the minimum number of offloaded MoE layers that fits GPU VRAM while respecting RAM.
        cumulative = 0
        for count in range(0, n_moe + 1):
            if count > 0:
                cumulative += moe_layer_bytes[count - 1][1]
            gpu_bytes = total_model_bytes - cumulative
            ram_ok = available_ram_bytes is None or cumulative <= available_ram_bytes
            if gpu_bytes <= available_gpu_bytes and ram_ok:
                return count, gpu_bytes, cumulative, True
        all_offload = sum(b for _, b in moe_layer_bytes)
        return n_moe, total_model_bytes - all_offload, all_offload, False

    if isinstance(cpu_moe, bool) or not isinstance(cpu_moe, int) or cpu_moe < 0:
        raise ActuatorRefusal(
            f"invalid --cpu-moe value {cpu_moe!r}; use 'auto' or a non-negative integer.",
            code="refused",
            facts={"cpu_moe": cpu_moe},
        )
    offload_count = min(cpu_moe, n_moe)
    offload_bytes = sum(b for _, b in moe_layer_bytes[:offload_count])
    gpu_bytes = total_model_bytes - offload_bytes
    gpu_ok = gpu_bytes <= available_gpu_bytes
    ram_ok = available_ram_bytes is None or offload_bytes <= available_ram_bytes
    return offload_count, gpu_bytes, offload_bytes, (gpu_ok and ram_ok)


def _format_gib(n_bytes: int) -> str:
    return f"{n_bytes / _GIB:.2f} GiB"


def summarize_tier_allocation(
    gguf_meta: Mapping[str, Any],
    tensors: Sequence[TensorInfo],
    *,
    tier_name: str,
    base_type: str,
    tensor_overrides: Mapping[str, str],
    target_vram: str | int | None = None,
    context: int = 4096,
    kv_quant: str = "f16",
    kv_quant_v: str | None = None,
    cpu_moe: str | int | None = None,
    system_ram_bytes: int | None = None,
    runtime_reserve_bytes: int | None = None,
    header_bytes: int = 0,
    actual_total_bytes: int | None = None,
    model_filename: str | Path = "model.gguf",
) -> AllocationPlan:
    """Compute an exact :class:`AllocationPlan` for a chosen dynamic tier (e.g. after KLD search).

    Enforces both VRAM and system RAM constraints and raises :class:`ActuatorRefusal` with
    ``code="budget_infeasible"`` if the selected tier violates either limit.
    """
    target_bytes = parse_byte_size(target_vram) if target_vram is not None else None
    kv_bytes = estimate_kv_cache_bytes(
        gguf_meta, context=context, kv_quant=kv_quant, kv_quant_v=kv_quant_v
    )
    reserve_bytes = (
        int(runtime_reserve_bytes)
        if runtime_reserve_bytes is not None
        else estimate_runtime_reserve_bytes(target_bytes or 0)
    )
    available_gpu_bytes = (
        target_bytes - kv_bytes - reserve_bytes
        if target_bytes is not None
        else sys.maxsize
    )
    available_ram_bytes: int | None = None
    if system_ram_bytes is not None:
        ram_reserve = max(_RAM_RESERVE_FLOOR_BYTES, int(system_ram_bytes * _RAM_RESERVE_FRACTION))
        available_ram_bytes = max(0, int(system_ram_bytes) - ram_reserve)

    arch = gguf_meta.get("general.architecture")
    block_count = _meta_get(gguf_meta, str(arch) if arch else None, "block_count")
    n_layers = int(block_count) if block_count is not None else 0

    total_bytes, moe_layers = _split_gpu_and_moe_bytes(
        tensors,
        tensor_overrides,
        n_layers,
        header_bytes=header_bytes,
        total_override_bytes=actual_total_bytes,
    )
    offload_n, gpu_bytes, offload_bytes, fits = _resolve_cpu_moe_offload(
        total_bytes,
        moe_layers,
        cpu_moe=cpu_moe,
        available_gpu_bytes=available_gpu_bytes,
        available_ram_bytes=available_ram_bytes,
    )
    total_vram = gpu_bytes + kv_bytes + reserve_bytes
    if not fits:
        gpu_exceeded = target_bytes is not None and gpu_bytes > available_gpu_bytes
        ram_exceeded = available_ram_bytes is not None and offload_bytes > available_ram_bytes
        reasons: list[str] = []
        if gpu_exceeded and target_bytes is not None:
            reasons.append(
                f"needs {_format_gib(total_vram)} total VRAM ({_format_gib(gpu_bytes)} weights + "
                f"{_format_gib(kv_bytes)} KV cache + {_format_gib(reserve_bytes)} reserve), "
                f"exceeding --target-vram {_format_gib(target_bytes)}"
            )
        if ram_exceeded and available_ram_bytes is not None:
            reasons.append(
                f"offloaded MoE experts need {_format_gib(offload_bytes)} of system RAM, "
                f"exceeding {_format_gib(available_ram_bytes)} available"
            )
        detail = "; and ".join(reasons) if reasons else "exceeds the memory budget"
        raise ActuatorRefusal(
            f"selected dynamic tier {tier_name!r} ({base_type}) cannot fit: {detail}. "
            f"Lower --context, quantize KV cache (--kv-quant q8_0), adjust --cpu-moe, or relax "
            f"--max-kld. Nothing was exported.",
            code="budget_infeasible",
            facts={
                "tier_name": tier_name,
                "base_type": base_type,
                "total_model_bytes": total_bytes,
                "gpu_weight_bytes": gpu_bytes,
                "total_vram_bytes": total_vram,
                "target_vram_bytes": target_bytes,
                "cpu_offload_bytes": offload_bytes,
                "available_ram_bytes": available_ram_bytes,
                "gpu_exceeded": gpu_exceeded,
                "ram_exceeded": ram_exceeded,
            },
        )
    server_cmd = build_llama_server_command(
        model_filename,
        context=context,
        kv_quant=kv_quant,
        kv_quant_v=kv_quant_v,
        cpu_moe_layers=offload_n,
    )
    return AllocationPlan(
        tier_name=tier_name,
        base_type=base_type,
        tensor_overrides=dict(tensor_overrides),
        total_model_bytes=total_bytes,
        gpu_weight_bytes=gpu_bytes,
        cpu_offload_bytes=offload_bytes,
        kv_bytes=kv_bytes,
        runtime_reserve_bytes=reserve_bytes,
        total_vram_bytes=total_vram,
        target_vram_bytes=target_bytes,
        context=context,
        kv_quant=kv_quant.strip().lower(),
        cpu_moe_layers=offload_n,
        ram_budget_bytes=system_ram_bytes,
        measured_by_dry_run=actual_total_bytes is not None,
        llama_server_command=server_cmd,
    )


def plan_dynamic_allocation(
    gguf_meta: Mapping[str, Any],
    tensors: Sequence[TensorInfo],
    *,
    target_vram: str | int,
    context: int = 4096,
    kv_quant: str = "f16",
    kv_quant_v: str | None = None,
    cpu_moe: str | int | None = None,
    has_imatrix: bool = True,
    system_ram_bytes: int | None = None,
    runtime_reserve_bytes: int | None = None,
    header_bytes: int = 0,
    quantize_bin: str | Path | None = None,
    base_gguf: str | Path | None = None,
    imatrix_path: str | Path | None = None,
    model_filename: str | Path = "model.gguf",
    tiers: Sequence[DynamicTier] = DYNAMIC_TIERS,
    alloc_mode: str = "imatrix",
    calibration_mode: str = "full",
    preset_maps: Mapping[str, Mapping[str, str]] | None = None,
    solo_kl: Mapping[tuple[str, str], float] | None = None,
    tensor_groups: Mapping[str, Sequence[str]] | None = None,
) -> AllocationPlan:
    """Select the highest-quality dynamic GGUF allocation fitting VRAM, KV cache, and optional RAM.

    When ``base_gguf`` (on disk) and ``quantize_bin`` (or precomputed ``preset_maps``) are
    available alongside an importance matrix (or ``alloc_mode='kl-surrogate'``), runs convex
    rate-distortion water-filling (:func:`allocate_imatrix` / :func:`allocate_kl_surrogate`) and
    verifies the resulting per-tensor overrides through ``--tensor-type-file`` and
    ``llama-quantize --dry-run`` (falling back to the published tier ladder when MoE CPU offload
    is needed or no on-disk GGUF is supplied). Refuses honestly with ``code="budget_infeasible"``
    before quantization starts when even the leanest eligible profile cannot fit.
    """
    target_bytes = parse_byte_size(target_vram)
    kv_bytes = estimate_kv_cache_bytes(
        gguf_meta, context=context, kv_quant=kv_quant, kv_quant_v=kv_quant_v
    )
    reserve_bytes = (
        int(runtime_reserve_bytes)
        if runtime_reserve_bytes is not None
        else estimate_runtime_reserve_bytes(target_bytes)
    )
    available_gpu_bytes = target_bytes - kv_bytes - reserve_bytes
    available_ram_bytes: int | None = None
    if system_ram_bytes is not None:
        ram_reserve = max(_RAM_RESERVE_FLOOR_BYTES, int(system_ram_bytes * _RAM_RESERVE_FRACTION))
        available_ram_bytes = max(0, int(system_ram_bytes) - ram_reserve)

    arch = gguf_meta.get("general.architecture")
    block_count = _meta_get(gguf_meta, str(arch) if arch else None, "block_count")
    n_layers = int(block_count) if block_count is not None else 0

    is_moe = any(
        classify_gguf_tensor(t.name, n_layers, ndim=t.ndim).is_routed_expert for t in tensors
    )

    # Convex rate-distortion water-filling when an on-disk GGUF and preset listings are available.
    mode_norm = str(alloc_mode).strip().lower()
    base_file = Path(base_gguf) if base_gguf is not None else None
    can_water_fill = (
        base_file is not None
        and base_file.is_file()
        and (preset_maps is not None or quantize_bin is not None)
        and (has_imatrix or imatrix_path is not None or mode_norm == "kl-surrogate")
    )
    if can_water_fill and base_file is not None:
        try:
            inventory = read_gguf_inventory(base_file, compute_sha256=False)
            imatrix_stats = (
                read_imatrix_importance(imatrix_path)
                if imatrix_path is not None and Path(imatrix_path).is_file()
                else None
            )
            eff_presets = preset_maps
            if eff_presets is None and quantize_bin is not None:
                preset_list = (
                    *PRESET_ANCHORS,
                    *(IMATRIX_PRESET_ANCHORS if imatrix_stats else ()),
                )
                eff_presets = preset_type_maps(
                    base_file,
                    preset_list,
                    quantize_bin=quantize_bin,
                    imatrix_path=imatrix_path,
                    inventory=inventory,
                )
            if eff_presets is not None:
                wf_budget = target_bytes
                for _attempt in range(2):
                    if mode_norm == "kl-surrogate" and solo_kl is not None and tensor_groups is not None:
                        wf_mask = allocate_kl_surrogate(
                            inventory,
                            solo_kl,
                            target_vram=wf_budget,
                            preset_maps=eff_presets,
                            tensor_groups=tensor_groups,
                            imatrix=imatrix_stats,
                            context_length=context,
                            kv_quant=kv_quant,
                            calibration_mode=calibration_mode,
                            runtime_overhead_bytes=reserve_bytes,
                        )
                    else:
                        wf_mask = allocate_imatrix(
                            inventory,
                            imatrix_stats,
                            target_vram=wf_budget,
                            preset_maps=eff_presets,
                            context_length=context,
                            kv_quant=kv_quant,
                            calibration_mode=calibration_mode,
                            runtime_overhead_bytes=reserve_bytes,
                        )
                    wf_overrides = {
                        name: canonical_tensor_type(qtype)
                        for name, qtype in wf_mask.tensor_type_overrides.items()
                    }
                    wf_full_types = {
                        name: canonical_tensor_type(qtype)
                        for name, qtype in wf_mask.tensor_types.items()
                    }
                    measured_by_dry_run = False
                    final_total = wf_mask.estimated_file_bytes
                    if quantize_bin is not None:
                        with tempfile.TemporaryDirectory(prefix=".actuator-dryrun-") as tmp:
                            tt_file = write_tensor_type_file(
                                wf_overrides, Path(tmp) / "tensor_types.txt"
                            )
                            final_total = measure_quant_size_dry_run(
                                quantize_bin,
                                base_file,
                                wf_mask.base_quant,
                                tensor_type_file=tt_file,
                                imatrix_path=imatrix_path,
                            )
                        measured_by_dry_run = True
                    final_total, moe_layers = _split_gpu_and_moe_bytes(
                        tensors,
                        wf_full_types,
                        n_layers,
                        header_bytes=header_bytes,
                        total_override_bytes=final_total,
                    )
                    offload_n, gpu_bytes, offload_bytes, fits = _resolve_cpu_moe_offload(
                        final_total,
                        moe_layers,
                        cpu_moe=cpu_moe,
                        available_gpu_bytes=available_gpu_bytes,
                        available_ram_bytes=available_ram_bytes,
                    )
                    if fits:
                        total_vram = gpu_bytes + kv_bytes + reserve_bytes
                        server_cmd = build_llama_server_command(
                            model_filename,
                            context=context,
                            kv_quant=kv_quant,
                            kv_quant_v=kv_quant_v,
                            cpu_moe_layers=offload_n,
                        )
                        return AllocationPlan(
                            tier_name=f"water_fill_{wf_mask.alloc_mode}",
                            base_type=wf_mask.base_quant,
                            tensor_overrides=wf_overrides,
                            total_model_bytes=final_total,
                            gpu_weight_bytes=gpu_bytes,
                            cpu_offload_bytes=offload_bytes,
                            kv_bytes=kv_bytes,
                            runtime_reserve_bytes=reserve_bytes,
                            total_vram_bytes=total_vram,
                            target_vram_bytes=target_bytes,
                            context=context,
                            kv_quant=kv_quant.strip().lower(),
                            cpu_moe_layers=offload_n,
                            ram_budget_bytes=system_ram_bytes,
                            measured_by_dry_run=measured_by_dry_run,
                            llama_server_command=server_cmd,
                            alloc_mode=wf_mask.alloc_mode,
                            allocation_mask=wf_mask,
                            selection=wf_mask.selection,
                        )
                    overshoot = gpu_bytes - available_gpu_bytes
                    if overshoot <= 0 or wf_budget - overshoot - 4 * _MIB <= 0:
                        break
                    wf_budget = wf_budget - overshoot - 4 * _MIB
        except ActuatorRefusal as exc:
            # Fall through to the tier ladder when the budget is infeasible (so MoE CPU offload or
            # the full remedy-rich refusal runs); re-raise any tool/data refusal immediately.
            if exc.code != "budget_infeasible":
                raise

    eligible = [t for t in tiers if has_imatrix or not t.requires_imatrix]
    if not eligible:
        raise ActuatorRefusal(
            "no dynamic GGUF tiers are eligible without an importance matrix; pass --imatrix.",
            code="budget_infeasible",
            facts={"has_imatrix": has_imatrix},
            remedies=({"set": {"imatrix": True}},),
        )

    leanest_plan_info: dict[str, Any] = {}
    for tier in eligible:
        overrides = build_tier_overrides(tier, tensors, gguf_meta)
        est_total, moe_layers = _split_gpu_and_moe_bytes(
            tensors, overrides, n_layers, header_bytes=header_bytes
        )
        offload_n, gpu_bytes, offload_bytes, fits = _resolve_cpu_moe_offload(
            est_total,
            moe_layers,
            cpu_moe=cpu_moe,
            available_gpu_bytes=available_gpu_bytes,
            available_ram_bytes=available_ram_bytes,
        )
        leanest_plan_info = {
            "tier": tier.name,
            "total_model_bytes": est_total,
            "gpu_weight_bytes": gpu_bytes,
            "cpu_offload_bytes": offload_bytes,
            "cpu_moe_layers": offload_n,
        }
        if not fits:
            continue

        measured_by_dry_run = False
        final_total = est_total
        if quantize_bin is not None and base_gguf is not None:
            with tempfile.TemporaryDirectory(prefix=".actuator-dryrun-") as tmp:
                tt_file = write_tensor_type_file(overrides, Path(tmp) / "tensor_types.txt")
                final_total = measure_quant_size_dry_run(
                    quantize_bin,
                    base_gguf,
                    tier.base_type,
                    tensor_type_file=tt_file,
                    imatrix_path=imatrix_path,
                )
            measured_by_dry_run = True
            final_total, moe_layers = _split_gpu_and_moe_bytes(
                tensors,
                overrides,
                n_layers,
                header_bytes=header_bytes,
                total_override_bytes=final_total,
            )
            offload_n, gpu_bytes, offload_bytes, fits = _resolve_cpu_moe_offload(
                final_total,
                moe_layers,
                cpu_moe=cpu_moe,
                available_gpu_bytes=available_gpu_bytes,
                available_ram_bytes=available_ram_bytes,
            )
            leanest_plan_info = {
                "tier": tier.name,
                "total_model_bytes": final_total,
                "gpu_weight_bytes": gpu_bytes,
                "cpu_offload_bytes": offload_bytes,
                "cpu_moe_layers": offload_n,
            }
            if not fits:
                continue

        total_vram = gpu_bytes + kv_bytes + reserve_bytes
        server_cmd = build_llama_server_command(
            model_filename,
            context=context,
            kv_quant=kv_quant,
            kv_quant_v=kv_quant_v,
            cpu_moe_layers=offload_n,
        )
        return AllocationPlan(
            tier_name=tier.name,
            base_type=tier.base_type,
            tensor_overrides=overrides,
            total_model_bytes=final_total,
            gpu_weight_bytes=gpu_bytes,
            cpu_offload_bytes=offload_bytes,
            kv_bytes=kv_bytes,
            runtime_reserve_bytes=reserve_bytes,
            total_vram_bytes=total_vram,
            target_vram_bytes=target_bytes,
            context=context,
            kv_quant=kv_quant.strip().lower(),
            cpu_moe_layers=offload_n,
            ram_budget_bytes=system_ram_bytes,
            measured_by_dry_run=measured_by_dry_run,
            llama_server_command=server_cmd,
        )

    # Even the leanest eligible tier cannot fit the target VRAM / RAM budget.
    min_gpu_weights = int(leanest_plan_info.get("gpu_weight_bytes", 0))
    min_bytes = min_gpu_weights + kv_bytes + reserve_bytes
    offload_bytes = int(leanest_plan_info.get("cpu_offload_bytes", 0))
    ram_exceeded = available_ram_bytes is not None and offload_bytes > available_ram_bytes

    hints: list[str] = []
    remedies: list[dict[str, Any]] = []
    if context > 2048:
        hints.append("--context 2048")
        remedies.append({"set": {"context": 2048}})
    if kv_quant.strip().lower() in ("f32", "f16", "bf16"):
        hints.append("--kv-quant q8_0")
        remedies.append({"set": {"kv_quant": "q8_0"}})
    if is_moe and (cpu_moe is None or cpu_moe == 0):
        hints.append("--cpu-moe auto")
        remedies.append({"set": {"cpu_moe": "auto"}})
    if not has_imatrix:
        hints.append("--imatrix")
        remedies.append({"set": {"imatrix": True}})
    hints.append("a smaller model")

    ram_note = (
        f" (and offloaded MoE experts need {_format_gib(offload_bytes)} of system RAM, above "
        f"{_format_gib(available_ram_bytes)} available)"
        if ram_exceeded and available_ram_bytes is not None
        else ""
    )
    raise ActuatorRefusal(
        f"cannot fit this model within --target-vram {_format_gib(target_bytes)}: even the "
        f"leanest eligible profile ({leanest_plan_info.get('tier', 'unknown')}) needs "
        f"{_format_gib(min_bytes)} total VRAM ({_format_gib(min_gpu_weights)} weights + "
        f"{_format_gib(kv_bytes)} KV cache at context={context} {kv_quant} + "
        f"{_format_gib(reserve_bytes)} runtime reserve){ram_note}. Try {', '.join(hints)}. "
        f"Nothing was quantized.",
        code="budget_infeasible",
        facts={
            "min_bytes": min_bytes,
            "target_bytes": target_bytes,
            "kv_bytes": kv_bytes,
            "runtime_reserve_bytes": reserve_bytes,
            "min_weight_bytes": min_gpu_weights,
            "cpu_offload_bytes": offload_bytes,
            "cpu_moe_layers": int(leanest_plan_info.get("cpu_moe_layers", 0)),
            "ram_budget_bytes": system_ram_bytes,
            "ram_exceeded": ram_exceeded,
            "leanest_tier": leanest_plan_info.get("tier"),
            "is_moe": is_moe,
            "has_imatrix": has_imatrix,
        },
        remedies=remedies,
    )


# ---------------------------------------------------------------------------
# Bounded --max-kld bracket search
# ---------------------------------------------------------------------------


def select_by_max_kld(
    tensors: Sequence[TensorInfo],
    gguf_meta: Mapping[str, Any],
    *,
    max_kld: float,
    judge_fn: Callable[[str, dict[str, str]], float],
    has_imatrix: bool = True,
    max_passes: int = 4,
    refuse_if_unmet: bool = True,
    header_bytes: int = 0,
    tiers: Sequence[DynamicTier] = DYNAMIC_TIERS,
) -> KldSearchResult:
    """Bracket-search the ordered dynamic tier ladder for the smallest tier with KLD <= ``max_kld``.

    Evaluates at most ``max_passes`` (default 4) candidate tiers via binary search over the
    quality-ordered ladder, returning the leanest (smallest) passing tier.
    """
    if max_kld <= 0.0:
        raise ActuatorRefusal(
            f"max_kld must be positive, got {max_kld}.",
            code="refused",
            facts={"max_kld": max_kld},
        )
    if max_passes < 1:
        raise ActuatorRefusal(
            f"max_passes must be at least 1, got {max_passes}.",
            code="refused",
            facts={"max_passes": max_passes},
        )
    eligible = [t for t in tiers if has_imatrix or not t.requires_imatrix]
    if not eligible:
        raise ActuatorRefusal(
            "no dynamic GGUF tiers are eligible without --imatrix.",
            code="refused",
            facts={"has_imatrix": has_imatrix},
        )

    trials: list[KldTrial] = []
    tested: dict[int, KldTrial] = {}
    lo = 0
    hi = len(eligible) - 1
    best_passing: KldTrial | None = None

    while lo <= hi and len(trials) < max_passes:
        mid = (lo + hi) // 2
        if mid in tested:
            break
        tier = eligible[mid]
        overrides = build_tier_overrides(tier, tensors, gguf_meta)
        est_bytes = estimate_plan_bytes(tensors, overrides, header_bytes=header_bytes)
        kld = float(judge_fn(tier.base_type, overrides))
        trial = KldTrial(
            tier_name=tier.name,
            base_type=tier.base_type,
            kld_mean=kld,
            estimated_bytes=est_bytes,
            tensor_overrides=overrides,
        )
        trials.append(trial)
        tested[mid] = trial
        if kld <= max_kld:
            best_passing = trial
            lo = mid + 1  # try leaner tier
        else:
            hi = mid - 1  # need higher quality

    if best_passing is not None:
        return KldSearchResult(
            selected=best_passing,
            met_target=True,
            max_kld=max_kld,
            trials=tuple(trials),
        )

    best_achieved = min(trials, key=lambda t: t.kld_mean)
    if refuse_if_unmet:
        raise ActuatorRefusal(
            f"no dynamic GGUF tier achieved mean KLD <= {max_kld:.4f} within {len(trials)} "
            f"trial(s); best achieved was {best_achieved.tier_name} ({best_achieved.base_type}) "
            f"at KLD={best_achieved.kld_mean:.4f}. Raise --max-kld or export --quant f16.",
            code="max_kld_unmet",
            facts={
                "max_kld": max_kld,
                "best_tier": best_achieved.tier_name,
                "best_base_type": best_achieved.base_type,
                "best_kld": best_achieved.kld_mean,
                "trials": [
                    {
                        "tier_name": t.tier_name,
                        "base_type": t.base_type,
                        "kld_mean": t.kld_mean,
                        "estimated_bytes": t.estimated_bytes,
                    }
                    for t in trials
                ],
            },
        )
    return KldSearchResult(
        selected=best_achieved,
        met_target=False,
        max_kld=max_kld,
        trials=tuple(trials),
    )


# ---------------------------------------------------------------------------
# MTP (--no-nextn / --mtp) converter preflight helper
# ---------------------------------------------------------------------------


def _converter_mtp_architectures(converter_path: Path) -> set[str]:
    """Statically inspect converter sources via AST to find architectures with MTP export."""
    script_text = converter_path.read_text(encoding="utf-8", errors="replace")
    if "--no-nextn" not in script_text and "--mtp" not in script_text:
        return set()

    sources: list[Path] = []
    conv_pkg = converter_path.parent / "conversion"
    if conv_pkg.is_dir():
        sources.extend(sorted(conv_pkg.glob("*.py")))
    else:
        sources.append(converter_path)

    class_bases: dict[str, list[str]] = {}
    class_mtp: dict[str, bool] = {}
    arch_to_class: dict[str, str] = {}

    for src_path in sources:
        try:
            tree = ast.parse(src_path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError):
            continue
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            bases: list[str] = []
            for base in node.bases:
                if isinstance(base, ast.Name):
                    bases.append(base.id)
                elif isinstance(base, ast.Attribute):
                    bases.append(base.attr)
            class_bases[node.name] = bases

            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr == "register"
                ):
                    for arg in dec.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            arch_to_class[arg.value] = node.name

            for stmt in node.body:
                if isinstance(stmt, ast.Assign):
                    for target in stmt.targets:
                        if (
                            isinstance(target, ast.Name)
                            and target.id == "supports_mtp_export"
                            and isinstance(stmt.value, ast.Constant)
                            and isinstance(stmt.value.value, bool)
                        ):
                            class_mtp[node.name] = stmt.value.value
                elif (
                    isinstance(stmt, ast.AnnAssign)
                    and isinstance(stmt.target, ast.Name)
                    and stmt.target.id == "supports_mtp_export"
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, bool)
                ):
                    class_mtp[node.name] = stmt.value.value

    def _resolves_mtp(cls_name: str, seen: set[str]) -> bool:
        if cls_name in class_mtp:
            return class_mtp[cls_name]
        if cls_name in seen:
            return False
        seen.add(cls_name)
        for base in class_bases.get(cls_name, ()):
            if _resolves_mtp(base, seen):
                return True
        return False

    supported: set[str] = set()
    for arch, cls_name in arch_to_class.items():
        if _resolves_mtp(cls_name, set()):
            supported.add(arch)
    return supported


def supports_mtp_flag(
    model_dir: str | Path,
    converter_path: str | Path | None = None,
    *,
    tools_dir: str | Path | None = None,
) -> bool:
    """Return True iff the model declares NextN/MTP layers AND the converter supports them.

    Prevents blindly passing ``--no-nextn`` or ``--mtp`` to architectures whose converter class
    leaves ``supports_mtp_export = False``.
    """
    folder = Path(model_dir)
    config_file = folder / "config.json"
    if not config_file.is_file():
        return False
    try:
        config = json.loads(config_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(config, dict):
        return False
    merged = (
        {**config, **config["text_config"]}
        if isinstance(config.get("text_config"), dict)
        else config
    )
    nextn = merged.get("num_nextn_predict_layers")
    if not isinstance(nextn, int) or nextn <= 0:
        return False
    architectures = config.get("architectures")
    if not isinstance(architectures, list) or not architectures:
        return False
    arch_name = str(architectures[0])

    if converter_path is not None:
        conv = Path(converter_path)
    else:
        if tools_dir is not None:
            conv = Path(tools_dir) / "convert" / "convert_hf_to_gguf.py"
        else:
            from actuator.actuators._gguf_tools import locate_tools

            conv = locate_tools() / "convert" / "convert_hf_to_gguf.py"
    if not conv.is_file():
        return False
    return arch_name in _converter_mtp_architectures(conv)

# ---------------------------------------------------------------------------
# Convex rate-distortion water-filling allocator & portable allocation masks
# ---------------------------------------------------------------------------

ALLOCATION_SCHEMA = "actuator.allocation/v1"
"""Schema identifier for portable mixed-precision GGUF allocation masks."""

# Exact (block_size, type_bytes) pairs matching llama.cpp b11669 ggml type traits for every
# lowercase name in quantize.GGUF_TYPES plus internal scalar/tensor types seen in GGUF headers.
GGML_BLOCK_SPECS: dict[str, tuple[int, int]] = {
    "f32": (1, 4),
    "f16": (1, 2),
    "bf16": (1, 2),
    "f64": (1, 8),
    "i8": (1, 1),
    "i16": (1, 2),
    "i32": (1, 4),
    "i64": (1, 8),
    "f8_e4m3": (1, 1),
    "q8_0": (32, 34),
    "q8_1": (32, 36),
    "q8_k": (256, 292),
    "q6_k": (256, 210),
    "q5_k_m": (256, 176),
    "q5_k_s": (256, 176),
    "q5_k": (256, 176),
    "q5_1": (32, 24),
    "q5_0": (32, 22),
    "q4_k_m": (256, 144),
    "q4_k_s": (256, 144),
    "q4_k": (256, 144),
    "q4_1": (32, 20),
    "q4_0": (32, 18),
    "iq4_nl": (32, 18),
    "iq4_xs": (256, 136),
    "mxfp4_moe": (32, 17),
    "mxfp4": (32, 17),
    "nvfp4": (64, 36),
    "q3_k_l": (256, 110),
    "q3_k_m": (256, 110),
    "q3_k_s": (256, 110),
    "q3_k": (256, 110),
    "iq3_m": (256, 110),
    "iq3_s": (256, 110),
    "iq3_xs": (256, 98),
    "iq3_xxs": (256, 98),
    "q2_k": (256, 84),
    "q2_k_s": (256, 84),
    "q2_0": (64, 18),
    "iq2_m": (256, 82),
    "iq2_s": (256, 82),
    "iq2_xs": (256, 74),
    "iq2_xxs": (256, 66),
    "tq2_0": (256, 66),
    "iq1_m": (256, 56),
    "tq1_0": (256, 54),
    "iq1_s": (256, 50),
    "q1_0": (128, 18),
}

# Mapping from ggml_type numeric enum id (ggml.h at llama.cpp b11669) to lowercase name.
GGML_TYPE_NAMES: dict[int, str] = {
    0: "f32",
    1: "f16",
    2: "q4_0",
    3: "q4_1",
    6: "q5_0",
    7: "q5_1",
    8: "q8_0",
    9: "q8_1",
    10: "q2_k",
    11: "q3_k",
    12: "q4_k",
    13: "q5_k",
    14: "q6_k",
    15: "q8_k",
    16: "iq2_xxs",
    17: "iq2_xs",
    18: "iq3_xxs",
    19: "iq1_s",
    20: "iq4_nl",
    21: "iq3_s",
    22: "iq2_s",
    23: "iq4_xs",
    24: "i8",
    25: "i16",
    26: "i32",
    27: "i64",
    28: "f64",
    29: "iq1_m",
    30: "bf16",
    34: "tq1_0",
    35: "tq2_0",
    39: "mxfp4",
    40: "nvfp4",
    41: "q1_0",
    42: "q2_0",
    43: "f8_e4m3",
}

# File-level llama-quantize presets mapped to their underlying per-tensor ggml_type for
# --tensor-type flags (llama-quantize parses ggml_type names for per-tensor overrides).
_TENSOR_TYPE_ALIAS: dict[str, str] = {
    "q5_k_m": "q5_k",
    "q5_k_s": "q5_k",
    "q4_k_m": "q4_k",
    "q4_k_s": "q4_k",
    "q3_k_l": "q3_k",
    "q3_k_m": "q3_k",
    "q3_k_s": "q3_k",
    "q2_k_s": "q2_k",
    "iq3_m": "iq3_s",
    "iq3_xs": "iq3_xxs",
    "iq2_m": "iq2_s",
    "mxfp4_moe": "mxfp4",
}

# Mirror of llama-quantize's tensor_type_fallback when ncols (ne[0]) is not divisible by block_size.
_FALLBACK_NEXT: dict[str, str] = {
    "q2_k": "q4_0",
    "q2_k_s": "q4_0",
    "q3_k": "q4_0",
    "q3_k_s": "q4_0",
    "q3_k_m": "q4_0",
    "q3_k_l": "q4_0",
    "q4_k": "q5_0",
    "q4_k_s": "q5_0",
    "q4_k_m": "q5_0",
    "q5_k": "q5_1",
    "q5_k_s": "q5_1",
    "q5_k_m": "q5_1",
    "q6_k": "q8_0",
    "q8_k": "q8_0",
    "iq1_s": "iq4_nl",
    "iq1_m": "iq4_nl",
    "iq2_xxs": "iq4_nl",
    "iq2_xs": "iq4_nl",
    "iq2_s": "iq4_nl",
    "iq2_m": "iq4_nl",
    "iq3_xxs": "iq4_nl",
    "iq3_xs": "iq4_nl",
    "iq3_s": "iq4_nl",
    "iq3_m": "iq4_nl",
    "iq4_xs": "iq4_nl",
    "tq1_0": "q4_0",
    "tq2_0": "q4_0",
    "q1_0": "q4_0",
    "q2_0": "q4_0",
    "nvfp4": "q4_0",
    "mxfp4_moe": "f16",
    "mxfp4": "f16",
    "q4_0": "f16",
    "q4_1": "f16",
    "q5_0": "f16",
    "q5_1": "f16",
    "q8_0": "f16",
    "q8_1": "f16",
    "iq4_nl": "f16",
}

KV_QUANT_BYTES_PER_ELEM: dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34.0 / 32.0,
    "fp8": 1.0,
    "q5_1": 24.0 / 32.0,
    "q5_0": 22.0 / 32.0,
    "q4_1": 20.0 / 32.0,
    "q4_0": 18.0 / 32.0,
    "iq4_nl": 18.0 / 32.0,
}
"""Exact bytes per KV-cache element for supported llama.cpp KV-cache formats."""

PRESET_ANCHORS: tuple[str, ...] = (
    "q2_k",
    "q3_k_s",
    "q3_k_m",
    "q3_k_l",
    "q4_k_s",
    "q4_k_m",
    "q5_k_s",
    "q5_k_m",
    "q6_k",
    "q8_0",
)
"""llama-quantize's own k-quant mixtures (``tools/quantize/quantize.cpp`` QUANT_OPTIONS, b11669):
the uniform files a dynamic allocation is compared with. Their exact per-tensor types come from
``llama-quantize --dry-run`` (:func:`preset_type_maps`), never from a copy of its rules."""

IMATRIX_PRESET_ANCHORS: tuple[str, ...] = ("iq2_xs", "iq2_s", "iq2_m")
"""llama-quantize's 2-bit mixtures smaller than ``q2_k``; anchors only with an importance matrix,
which their tensors need (``tensor_requires_imatrix``, llama.cpp b11669)."""

K_RUNGS: tuple[str, ...] = ("q2_k", "q3_k", "q4_k", "q5_k", "q6_k", "q8_0")
"""The per-tensor types a dynamic allocation chooses among without an importance matrix: the
k-quant family llama.cpp's own mixtures are made of, plus ``q8_0``."""

IMATRIX_RUNGS: tuple[str, ...] = ("iq2_xs", "q2_k", "iq3_s", "q4_k", "q5_k", "q6_k", "q8_0")
"""The per-tensor types with an importance matrix: ``iq3_s`` takes ``q3_k``'s place (the same
110 bytes per 256 weights, closer to the 16-bit model when written with an importance matrix),
and ``iq2_xs`` is the 2-bit floor, which llama-quantize writes only with one."""

PROTECTED_FLOOR = "q4_k"
"""The lowest type a protected tensor (:data:`PROTECTED_ROLES`: embeddings, output head, MoE
routers and shared experts, first and last blocks) is given."""

_RATE_DISTORTION_BASE = 4.0
"""Mean squared quantization error per weight falls by this factor per added bit (high-rate
scalar quantization, ``MSE ~ 2^(-2 b)``)."""

WaterFillRole = Literal[
    "token_embd",
    "output",
    "moe_router",
    "shared_expert",
    "edge_layer",
    "attn_qkv",
    "attn_out",
    "ssm",
    "mlp_gate_up",
    "mlp_down",
    "norm_or_fixed",
]

PROTECTED_ROLES: frozenset[str] = frozenset(
    {"token_embd", "output", "moe_router", "shared_expert", "edge_layer"}
)
"""Roles never given less than :data:`PROTECTED_FLOOR`."""

DEFAULT_GENERAL_CALIBRATION_TEXTS: tuple[str, ...] = (
    (
        "Explain the difference between a process and a thread in an operating system, focusing on "
        "virtual memory isolation, context-switch overhead, and synchronization primitives."
    ),
    (
        "Write a concise Python function that merges overlapping closed intervals [(start, end), ...] "
        "in O(n log n) time and handles empty input cleanly."
    ),
    (
        "A tank holds 120 liters of a 15% saline solution. How many liters of pure water must be "
        "added to reduce the concentration to 10%? Show each algebraic step clearly."
    ),
    (
        "Summarize the core trade-offs between B-trees and LSM-trees for write-heavy storage engines, "
        "including write amplification, read amplification, and compaction overhead."
    ),
    (
        "Convert the following informal note into a crisp engineering status update: 'We migrated the "
        "billing worker off polling yesterday, latency dropped from 4s to 180ms, no errors overnight.'"
    ),
    (
        "Describe why floating-point addition is not associative in IEEE 754 binary64 arithmetic and "
        "give a small numerical example where (a + b) + c differs from a + (b + c)."
    ),
    (
        "Outline a three-step incident response checklist for a sudden spike in database connection "
        "pool exhaustion in a stateless HTTP service."
    ),
    (
        "Compare precision, recall, and area under the precision-recall curve when evaluating a "
        "classifier on a dataset where positive events occur in 0.5% of cases."
    ),
    (
        "Produce a valid JSON object representing a book catalog entry with fields title, authors, "
        "year, isbn, and tags, containing no trailing commas or comments."
    ),
    (
        "Explain how TCP congestion control transitions from slow start to congestion avoidance and "
        "why packet loss reduces the congestion window."
    ),
    (
        "Given two sorted arrays of integers, describe an O(m + n) algorithm to compute their "
        "intersection without duplicates."
    ),
    (
        "What causes Simpson's paradox in observational studies, and how does stratification by a "
        "confounding variable resolve the apparent contradiction?"
    ),
    (
        "Draft a short SQL query that returns the top three customers by total order amount in the "
        "last 30 days, excluding cancelled orders."
    ),
    (
        "Explain the physical intuition behind Bayes' theorem using a diagnostic medical test with "
        "99% sensitivity, 95% specificity, and 1% disease prevalence."
    ),
    (
        "Describe the role of attention masking in autoregressive transformer decoding and how KV "
        "caching avoids recomputing earlier key and value projections."
    ),
    (
        "Provide a clear git workflow for rebasing a feature branch onto an updated main branch while "
        "resolving merge conflicts safely."
    ),
)
"""Built-in general-domain calibration anchors blended during assistant-only calibration."""

# GGUF metadata type ids (gguf.h)
_GGUF_MAGIC = b"GGUF"
_INV_GGUF_SCALAR_FMTS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),  # uint8
    1: ("<b", 1),  # int8
    2: ("<H", 2),  # uint16
    3: ("<h", 2),  # int16
    4: ("<I", 4),  # uint32
    5: ("<i", 4),  # int32
    6: ("<f", 4),  # float32
    7: ("<?", 1),  # bool
    10: ("<Q", 8),  # uint64
    11: ("<q", 8),  # int64
    12: ("<d", 8),  # float64
}
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9

_VRAM_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([a-zA-Z]*)\s*$")
_VRAM_UNITS: dict[str, int] = {
    "": 1,
    "b": 1,
    "byte": 1,
    "bytes": 1,
    "k": 1024,
    "kb": 1024,
    "kib": 1024,
    "m": 1024**2,
    "mb": 1024**2,
    "mib": 1024**2,
    "g": 1024**3,
    "gb": 1024**3,
    "gib": 1024**3,
    "t": 1024**4,
    "tb": 1024**4,
    "tib": 1024**4,
}

_BLK_INDEX_RE = re.compile(r"(?:^|\.)(?:blk|layers?)\.(\d+)\.")
_BLK_SPLIT_RE = re.compile(r"^blk\.(\d+)\.(.+)$")

_ASSISTANT_TAG_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"<\|im_start\|>\s*assistant\b[^\n]*\n(.*?)(?=<\|im_end\|>|<\|im_start\|>|\Z)",
        re.DOTALL | re.IGNORECASE,
    ),
    re.compile(
        r"<\|start_header_id\|>\s*assistant\s*<\|end_header_id\|>\s*(.*?)(?=<\|eot_id\|>|<\|start_header_id\|>|\Z)",
        re.DOTALL | re.IGNORECASE,
    ),
    re.compile(
        r"<start_of_turn>\s*model\b[^\n]*\n(.*?)(?=<end_of_turn>|<start_of_turn>|\Z)",
        re.DOTALL | re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|\n)(?:###\s*)?Assistant:\s*(.*?)(?=\n(?:###\s*)?(?:User|Human|System|Tool):|\Z)",
        re.DOTALL | re.IGNORECASE,
    ),
)
_TOOL_RESPONSE_STRIP_RE = re.compile(
    r"<tool_response>.*?</tool_response>|<\|im_start\|>\s*tool\b.*?(?=<\|im_end\|>|\Z)",
    re.DOTALL | re.IGNORECASE,
)


@dataclass(frozen=True)
class TensorMeta:
    """Metadata for a single tensor read from a GGUF header without loading its weights."""

    name: str
    dims: tuple[int, ...]
    ggml_type: str
    n_elements: int
    n_bytes: int
    offset: int


@dataclass(frozen=True)
class GGUFInventory:
    """Structural inventory of a GGUF checkpoint parsed from its binary header."""

    path: str
    version: int
    arch: str
    alignment: int
    kv_end: int
    data_offset: int
    n_layers: int
    n_head: int
    n_head_kv: int
    head_dim: int
    n_embd: int
    vocab_size: int
    expert_count: int
    expert_used_count: int
    tensors: list[TensorMeta]
    metadata: dict[str, Any] = field(default_factory=dict)
    source_sha256: str | None = None


@dataclass(frozen=True)
class ImatrixStat:
    """Per-tensor activation importance statistics read from ``imatrix.gguf`` or binary imatrix."""

    name: str
    n_entries: int
    n_calls: int
    mean_energy: float
    peak_energy: float
    peak_to_mean: float
    kurtosis: float
    sensitivity: float


@dataclass
class AllocationMask:
    """Complete per-tensor mixed-precision quantization plan and portable allocation mask."""

    target_vram_bytes: int
    context_length: int
    kv_quant: str
    estimated_kv_bytes: int
    estimated_file_bytes: int
    estimated_total_vram_bytes: int
    calibration_mode: str
    alloc_mode: str
    base_quant: str
    source_sha256: str | None
    tensor_types: dict[str, str]
    tensor_type_overrides: dict[str, str]
    role_summary: dict[str, dict[str, int]]
    measured_kld: float | None = None
    layout_sha256: str | None = None
    schema: str = ALLOCATION_SCHEMA
    selection: dict[str, Any] | None = None
    """How the plan was chosen, when it was measured against the uniform file of the same budget:
    ``anchor`` (the largest llama.cpp mixture that fits), ``probe`` (the text and windows
    measured), ``candidates`` (each plan's ``label``, ``estimated_file_bytes`` and ``probe_kld``)
    and ``chosen`` (the label kept). Optional: a mask without it applies the same way."""

    def as_dict(self) -> dict[str, Any]:
        """Serialize the allocation plan to a deterministic JSON-compatible mapping."""
        payload: dict[str, Any] = {
            "schema": self.schema,
            "target_vram_bytes": int(self.target_vram_bytes),
            "context_length": int(self.context_length),
            "kv_quant": str(self.kv_quant),
            "estimated_kv_bytes": int(self.estimated_kv_bytes),
            "estimated_file_bytes": int(self.estimated_file_bytes),
            "estimated_total_vram_bytes": int(self.estimated_total_vram_bytes),
            "calibration_mode": str(self.calibration_mode),
            "alloc_mode": str(self.alloc_mode),
            "base_quant": str(self.base_quant),
            "source_sha256": self.source_sha256,
            "tensor_types": dict(sorted(self.tensor_types.items())),
            "tensor_type_overrides": dict(sorted(self.tensor_type_overrides.items())),
            "role_summary": {
                role: dict(sorted(counts.items()))
                for role, counts in sorted(self.role_summary.items())
            },
            "measured_kld": self.measured_kld,
        }
        if self.layout_sha256 is not None:
            payload["layout_sha256"] = self.layout_sha256
        if self.selection is not None:
            payload["selection"] = json.loads(json.dumps(self.selection, sort_keys=True))
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AllocationMask:
        """Validate and construct an :class:`AllocationMask` from a parsed JSON mapping."""
        if not isinstance(data, Mapping):
            raise ActuatorRefusal("Allocation mask must be a JSON object.")
        schema = data.get("schema")
        if schema != ALLOCATION_SCHEMA:
            raise ActuatorRefusal(
                f"Unsupported allocation mask schema {schema!r}; expected {ALLOCATION_SCHEMA!r}.",
                facts={"schema": schema, "expected": ALLOCATION_SCHEMA},
            )
        required = (
            "target_vram_bytes",
            "context_length",
            "kv_quant",
            "estimated_kv_bytes",
            "estimated_file_bytes",
            "estimated_total_vram_bytes",
            "calibration_mode",
            "alloc_mode",
            "base_quant",
            "tensor_types",
            "tensor_type_overrides",
            "role_summary",
        )
        missing = [key for key in required if key not in data]
        if missing:
            raise ActuatorRefusal(
                f"Allocation mask is missing required field(s): {', '.join(missing)}.",
                facts={"missing": missing},
            )
        base_quant = str(data["base_quant"]).lower()
        if base_quant not in GGML_BLOCK_SPECS:
            raise ActuatorRefusal(
                f"Allocation mask names unknown base_quant {base_quant!r}.",
                facts={"base_quant": base_quant},
            )
        raw_types = data["tensor_types"]
        raw_overrides = data["tensor_type_overrides"]
        raw_roles = data["role_summary"]
        if (
            not isinstance(raw_types, Mapping)
            or not isinstance(raw_overrides, Mapping)
            or not isinstance(raw_roles, Mapping)
        ):
            raise ActuatorRefusal(
                "Allocation mask tensor_types, tensor_type_overrides, and role_summary must be "
                "JSON objects."
            )
        tensor_types: dict[str, str] = {}
        for name, qtype in raw_types.items():
            q = str(qtype).lower()
            if q not in GGML_BLOCK_SPECS:
                raise ActuatorRefusal(
                    f"Allocation mask tensor {name!r} uses unknown quant type {qtype!r}.",
                    facts={"tensor": str(name), "quant_type": str(qtype)},
                )
            tensor_types[str(name)] = q
        tensor_type_overrides: dict[str, str] = {}
        for name, qtype in raw_overrides.items():
            q = str(qtype).lower()
            if q not in GGML_BLOCK_SPECS:
                raise ActuatorRefusal(
                    f"Allocation mask override {name!r} uses unknown quant type {qtype!r}.",
                    facts={"tensor": str(name), "quant_type": str(qtype)},
                )
            tensor_type_overrides[str(name)] = q
        role_summary: dict[str, dict[str, int]] = {}
        for role, counts in raw_roles.items():
            if not isinstance(counts, Mapping):
                raise ActuatorRefusal(
                    f"Allocation mask role_summary[{role!r}] must be an object."
                )
            role_summary[str(role)] = {str(k).lower(): int(v) for k, v in counts.items()}
        measured = data.get("measured_kld")
        selection = data.get("selection")
        if selection is not None and not isinstance(selection, Mapping):
            raise ActuatorRefusal("Allocation mask selection must be a JSON object.")
        return cls(
            schema=ALLOCATION_SCHEMA,
            target_vram_bytes=int(data["target_vram_bytes"]),
            context_length=int(data["context_length"]),
            kv_quant=str(data["kv_quant"]).lower(),
            estimated_kv_bytes=int(data["estimated_kv_bytes"]),
            estimated_file_bytes=int(data["estimated_file_bytes"]),
            estimated_total_vram_bytes=int(data["estimated_total_vram_bytes"]),
            calibration_mode=str(data["calibration_mode"]),
            alloc_mode=str(data["alloc_mode"]),
            base_quant=base_quant,
            source_sha256=(
                None if data.get("source_sha256") is None else str(data["source_sha256"])
            ),
            tensor_types=tensor_types,
            tensor_type_overrides=tensor_type_overrides,
            role_summary=role_summary,
            measured_kld=None if measured is None else float(measured),
            layout_sha256=(
                None if data.get("layout_sha256") is None else str(data["layout_sha256"])
            ),
            selection=None if selection is None else dict(selection),
        )


def layout_sha256(inventory: GGUFInventory) -> str:
    """Deterministic SHA256 digest of a GGUF's architecture, tensor names, and tensor shapes.

    Unlike raw file hashing, this stays invariant across repeated 16-bit GGUF conversions of the
    same checkpoint whose temporary directory basename changes ``general.name`` metadata.
    """
    canonical = [
        inventory.arch,
        [[t.name, list(t.dims)] for t in sorted(inventory.tensors, key=lambda item: item.name)],
    ]
    digest = hashlib.sha256(
        json.dumps(canonical, separators=(",", ":"), sort_keys=False).encode("utf-8")
    ).hexdigest()
    return f"layout-sha256:{digest}"


def _align_up(value: int, alignment: int) -> int:
    if alignment <= 1:
        return value
    rem = value % alignment
    return value if rem == 0 else value + (alignment - rem)


def sha256_file(path: str | Path) -> str:
    """Compute streaming ``sha256:<hex>`` digest of a file in 1 MiB chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def canonical_tensor_type(quant_type: str) -> str:
    """Map any lowercase GGUF quant name to its underlying ``ggml_type`` tensor name."""
    lower = quant_type.strip().lower()
    if lower not in GGML_BLOCK_SPECS:
        raise ActuatorRefusal(
            f"Unknown GGUF quantization type {quant_type!r}.",
            facts={"quant_type": quant_type},
        )
    return _TENSOR_TYPE_ALIAS.get(lower, lower)


def resolve_llama_fallback_type(ncols: int, quant_type: str) -> str:
    """Mirror llama-quantize's ``tensor_type_fallback`` for non-block-divisible row widths.

    When ``ncols`` (GGUF ``ne[0]``) is divisible by ``quant_type``'s block size, returns
    ``quant_type`` (lowercased) unchanged; otherwise follows llama.cpp's fallback chain
    (e.g., ``iq2_xs -> iq4_nl -> f16``, ``q4_k -> q5_0 -> f16``, ``q6_k -> q8_0 -> f16``)
    until a block-compatible type is reached.
    """
    if ncols <= 0:
        raise ActuatorRefusal(
            f"Tensor row width ncols must be positive, got {ncols}.",
            facts={"ncols": ncols, "quant_type": quant_type},
        )
    current = quant_type.strip().lower()
    if current not in GGML_BLOCK_SPECS:
        raise ActuatorRefusal(
            f"Unknown GGUF quantization type {quant_type!r}.",
            facts={"quant_type": quant_type},
        )
    seen: set[str] = set()
    while current not in seen:
        seen.add(current)
        block_size, _ = GGML_BLOCK_SPECS[current]
        if ncols % block_size == 0:
            return current
        nxt = _FALLBACK_NEXT.get(current)
        if nxt is None:
            return "f16"
        current = nxt
    return "f16"


def estimate_tensor_bytes(
    dims: Sequence[int], quant_type: str, *, alignment: int = 32
) -> int:
    """Exact padded byte size of a tensor after llama-quantize fallback resolution."""
    if not dims:
        return 0
    ncols = int(dims[0])
    if ncols <= 0:
        return 0
    nrows = math.prod(int(d) for d in dims[1:]) if len(dims) > 1 else 1
    if nrows <= 0:
        return 0
    resolved = resolve_llama_fallback_type(ncols, quant_type)
    block_size, type_bytes = GGML_BLOCK_SPECS[resolved]
    raw_bytes = (ncols // block_size) * type_bytes * nrows
    return _align_up(raw_bytes, max(int(alignment), 1))


def estimate_runtime_overhead_bytes(
    inventory: GGUFInventory, *, context_length: int = 4096
) -> int:
    """Estimate llama.cpp compute-graph, activation ubatch, logits, and allocator scratch bytes."""
    ubatch = min(max(int(context_length), 1), 512)
    logits_buf = max(int(inventory.vocab_size), 0) * 4
    act_buf = max(int(inventory.n_embd), 0) * ubatch * 4 * 6
    graph_buf = max(int(inventory.n_layers), 1) * 65536
    f16_weight_bytes = sum(t.n_elements * 2 for t in inventory.tensors)
    backend_ctx = min(256 * 1024 * 1024, max(64 * 1024, f16_weight_bytes // 32))
    return int(logits_buf + act_buf + graph_buf + backend_ctx)


def parse_vram_budget(spec: str | int) -> int:
    """Parse a VRAM budget string (``"6GB"``, ``"8 GiB"``, ``"12G"``, ``"6144MB"``) or raw int."""
    if isinstance(spec, bool):
        raise ActuatorRefusal(
            f"Invalid VRAM budget {spec!r}: expected a size like '8GB' or positive byte count.",
            facts={"spec": spec},
        )
    if isinstance(spec, int):
        if spec <= 0:
            raise ActuatorRefusal(
                f"VRAM budget must be positive, got {spec}.",
                facts={"spec": spec},
            )
        return spec
    if isinstance(spec, float):
        if not math.isfinite(spec) or spec <= 0:
            raise ActuatorRefusal(
                f"VRAM budget must be finite and positive, got {spec}.",
                facts={"spec": spec},
            )
        return int(spec)
    if not isinstance(spec, str):
        raise ActuatorRefusal(
            f"Invalid VRAM budget {spec!r}: expected a string like '8GB' or integer bytes.",
            facts={"spec": str(spec)},
        )
    match = _VRAM_RE.match(spec)
    if not match:
        raise ActuatorRefusal(
            f"Could not parse VRAM budget {spec!r}. Use values like '6GB', '8 GiB', '12G', "
            f"'6144MB', or an integer byte count.",
            facts={"spec": spec},
        )
    amount = float(match.group(1))
    unit = match.group(2).lower()
    multiplier = _VRAM_UNITS.get(unit)
    if multiplier is None:
        raise ActuatorRefusal(
            f"Unknown VRAM unit {match.group(2)!r} in {spec!r}. Use B, KB, MB, GB, GiB, or TB.",
            facts={"spec": spec, "unit": match.group(2)},
        )
    total = round(amount * multiplier)
    if total <= 0:
        raise ActuatorRefusal(
            f"VRAM budget must be positive, got {spec!r}.",
            facts={"spec": spec},
        )
    return total


def classify_tensor_role(tensor_name: str, n_layers: int) -> WaterFillRole:
    """Model-agnostic structural role classification across Llama, Qwen, Gemma, MoE, and GDN."""
    lower = tensor_name.lower()
    if (
        lower.endswith((".bias", ".norm", ".ssm_a", ".ssm_d", ".ssm_dt.bias"))
        or "_norm" in lower
        or ".norm." in lower
        or "rope_freqs" in lower
        or "attn_sinks" in lower
        or "exp_probs_b" in lower
    ):
        return "norm_or_fixed"
    if "token_embd" in lower or "tok_embeddings" in lower or "pos_embd" in lower:
        return "token_embd"
    if (
        lower in ("output.weight", "lm_head.weight")
        or lower.endswith((".lm_head.weight", ".output.weight"))
    ):
        return "output"
    if "_shexp" in lower or "shared_expert" in lower:
        return "shared_expert"
    if "ffn_gate_inp" in lower or "router" in lower or "gate_inp" in lower:
        return "moe_router"
    blk_match = _BLK_INDEX_RE.search(lower)
    if blk_match is not None and n_layers > 0:
        layer_idx = int(blk_match.group(1))
        if layer_idx == 0 or layer_idx == n_layers - 1:
            return "edge_layer"
    if any(
        tok in lower
        for tok in ("ssm_", "gdn_", "shortconv", "time_mix", "channel_mix", "rwkv")
    ):
        return "ssm"
    if any(tok in lower for tok in ("attn_output", "attn_out", ".attn_o.", ".o_proj.")):
        return "attn_out"
    if any(
        tok in lower
        for tok in (
            "attn_qkv",
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_kv_",
            ".q_proj.",
            ".k_proj.",
            ".v_proj.",
        )
    ):
        return "attn_qkv"
    if "ffn_down" in lower or ".down_proj." in lower:
        return "mlp_down"
    if any(
        tok in lower
        for tok in ("ffn_gate", "ffn_up", ".gate_proj.", ".up_proj.", "ffn_gate_up")
    ):
        return "mlp_gate_up"
    return "mlp_gate_up"


class GGUFByteModel:
    """Exact GGUF file-size and runtime VRAM estimator with fallback & KV-cache accounting."""

    def __init__(
        self,
        inventory: GGUFInventory,
        *,
        context_length: int = 4096,
        kv_quant: str = "f16",
        runtime_overhead_bytes: int | None = None,
    ) -> None:
        self.inventory = inventory
        self.context_length = int(context_length)
        self.kv_quant = kv_quant.strip().lower()
        self.header_bytes = int(inventory.data_offset)
        self.kv_cache_bytes = estimate_kv_cache_bytes(
            inventory, context_length=self.context_length, kv_quant=self.kv_quant
        )
        self.runtime_overhead_bytes = (
            int(runtime_overhead_bytes)
            if runtime_overhead_bytes is not None
            else estimate_runtime_overhead_bytes(inventory, context_length=self.context_length)
        )
        self._roles: dict[str, WaterFillRole] = {
            t.name: (
                "norm_or_fixed"
                if len(t.dims) <= 1
                else classify_tensor_role(t.name, inventory.n_layers)
            )
            for t in inventory.tensors
        }
        self._total_elements = sum(t.n_elements for t in inventory.tensors)

    def role_of(self, tensor_name: str) -> WaterFillRole:
        """Return the classified :data:`WaterFillRole` for ``tensor_name``."""
        if tensor_name in self._roles:
            return self._roles[tensor_name]
        return classify_tensor_role(tensor_name, self.inventory.n_layers)

    def tensor_bytes(self, tensor: TensorMeta, quant_type: str) -> int:
        """Exact aligned bytes for ``tensor`` when stored as ``quant_type``."""
        role = self._roles.get(tensor.name, "mlp_gate_up")
        if role == "norm_or_fixed" or len(tensor.dims) <= 1:
            fixed_type = tensor.ggml_type if tensor.ggml_type in GGML_BLOCK_SPECS else "f32"
            return estimate_tensor_bytes(
                tensor.dims, fixed_type, alignment=self.inventory.alignment
            )
        return estimate_tensor_bytes(
            tensor.dims, quant_type, alignment=self.inventory.alignment
        )

    def estimate_weights_bytes(
        self, assignment: Mapping[str, str], *, default_type: str = "q4_k_m"
    ) -> int:
        """Total aligned weight bytes across every tensor under ``assignment``."""
        return sum(
            self.tensor_bytes(tensor, assignment.get(tensor.name, default_type))
            for tensor in self.inventory.tensors
        )

    def estimate_file_bytes(
        self, assignment: Mapping[str, str], *, default_type: str = "q4_k_m"
    ) -> int:
        """Total GGUF file bytes (header + metadata + aligned tensor weights)."""
        return self.header_bytes + self.estimate_weights_bytes(
            assignment, default_type=default_type
        )

    def estimate_total_vram_bytes(
        self, assignment: Mapping[str, str], *, default_type: str = "q4_k_m"
    ) -> int:
        """Total runtime VRAM bytes (quantized weights + KV cache + runtime scratch)."""
        return (
            self.estimate_weights_bytes(assignment, default_type=default_type)
            + self.kv_cache_bytes
            + self.runtime_overhead_bytes
        )

    def effective_bpw(
        self, assignment: Mapping[str, str], *, default_type: str = "q4_k_m"
    ) -> float:
        """Effective average bits per weight across all model parameters."""
        weights = self.estimate_weights_bytes(assignment, default_type=default_type)
        return (weights * 8.0) / max(self._total_elements, 1)


def _inv_read_exact(stream: Any, n: int, path: Path) -> bytes:
    data = stream.read(n)
    if len(data) != n:
        raise ActuatorRefusal(
            f"Truncated GGUF file {path}: expected {n} bytes, read {len(data)}.",
            facts={"path": str(path), "expected_bytes": n, "read_bytes": len(data)},
        )
    return data


def _read_gguf_string(stream: Any, path: Path) -> str:
    (length,) = struct.unpack("<Q", _inv_read_exact(stream, 8, path))
    if length > 64 * 1024 * 1024:
        raise ActuatorRefusal(
            f"Invalid GGUF string length {length} in {path}.",
            facts={"path": str(path), "length": length},
        )
    return _inv_read_exact(stream, length, path).decode("utf-8", errors="replace")


def _skip_gguf_string(stream: Any, path: Path) -> None:
    (length,) = struct.unpack("<Q", _inv_read_exact(stream, 8, path))
    if length > 64 * 1024 * 1024:
        raise ActuatorRefusal(
            f"Invalid GGUF string length {length} in {path}.",
            facts={"path": str(path), "length": length},
        )
    stream.seek(length, os.SEEK_CUR)


def _inv_read_gguf_value(
    stream: Any, value_type: int, path: Path, *, keep_array: bool = False
) -> Any:
    if value_type in _INV_GGUF_SCALAR_FMTS:
        fmt, size = _INV_GGUF_SCALAR_FMTS[value_type]
        return struct.unpack(fmt, _inv_read_exact(stream, size, path))[0]
    if value_type == _GGUF_TYPE_STRING:
        return _read_gguf_string(stream, path)
    if value_type == _GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _inv_read_exact(stream, 12, path))
        if elem_type in _INV_GGUF_SCALAR_FMTS:
            fmt, size = _INV_GGUF_SCALAR_FMTS[elem_type]
            if keep_array and count <= 4096:
                raw = _inv_read_exact(stream, size * count, path)
                return list(struct.unpack(f"<{count}{fmt[1]}", raw))
            stream.seek(size * count, os.SEEK_CUR)
            return {"_array_len": int(count), "_elem_type": elem_type}
        if elem_type == _GGUF_TYPE_STRING:
            if keep_array and count <= 256:
                return [_read_gguf_string(stream, path) for _ in range(count)]
            for _ in range(count):
                _skip_gguf_string(stream, path)
            return {"_array_len": int(count), "_elem_type": elem_type}
        if elem_type == _GGUF_TYPE_ARRAY:
            for _ in range(count):
                _inv_read_gguf_value(stream, elem_type, path, keep_array=False)
            return {"_array_len": int(count), "_elem_type": elem_type}
        raise ActuatorRefusal(
            f"Unsupported GGUF array element type {elem_type} in {path}.",
            facts={"path": str(path), "elem_type": elem_type},
        )
    raise ActuatorRefusal(
        f"Unsupported GGUF metadata value type {value_type} in {path}.",
        facts={"path": str(path), "value_type": value_type},
    )


def _meta_int(meta: Mapping[str, Any], key: str, default: int = 0) -> int:
    value = meta.get(key)
    if isinstance(value, bool) or value is None:
        return default
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, list) and value:
        nums = [int(x) for x in value if isinstance(x, (int, float)) and not isinstance(x, bool)]
        if nums:
            return max(nums)
    return default


def read_gguf_inventory(
    path: str | Path, *, compute_sha256: bool = False
) -> GGUFInventory:
    """Parse a GGUF v2 or v3 binary header into a :class:`GGUFInventory` without loading weights."""
    file_path = Path(path)
    if not file_path.is_file():
        raise ActuatorRefusal(
            f"GGUF file does not exist: {file_path}.",
            facts={"path": str(file_path)},
        )
    with file_path.open("rb") as stream:
        magic = _inv_read_exact(stream, 4, file_path)
        if magic != _GGUF_MAGIC:
            raise ActuatorRefusal(
                f"{file_path} is not a GGUF file (bad header magic {magic!r}).",
                facts={"path": str(file_path)},
            )
        version, tensor_count, kv_count = struct.unpack("<IQQ", _inv_read_exact(stream, 20, file_path))
        if version not in (2, 3):
            raise ActuatorRefusal(
                f"Unsupported GGUF version {version} in {file_path}; expected 2 or 3.",
                facts={"path": str(file_path), "version": version},
            )
        metadata: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_gguf_string(stream, file_path)
            (value_type,) = struct.unpack("<I", _inv_read_exact(stream, 4, file_path))
            keep_small = key.endswith(
                (".attention.head_count_kv", ".attention.head_count", ".feed_forward_length")
            )
            value = _inv_read_gguf_value(stream, value_type, file_path, keep_array=keep_small)
            if not isinstance(value, dict) or key == "tokenizer.ggml.tokens":
                metadata[key] = value

        kv_end = stream.tell()
        alignment = max(_meta_int(metadata, "general.alignment", 32), 1)
        raw_tensors: list[tuple[str, tuple[int, ...], str, int]] = []
        for _ in range(tensor_count):
            tname = _read_gguf_string(stream, file_path)
            (n_dims,) = struct.unpack("<I", _inv_read_exact(stream, 4, file_path))
            dims = (
                tuple(
                    struct.unpack(f"<{n_dims}Q", _inv_read_exact(stream, 8 * n_dims, file_path))
                )
                if n_dims > 0
                else ()
            )
            type_id, offset = struct.unpack("<IQ", _inv_read_exact(stream, 12, file_path))
            gtype = GGML_TYPE_NAMES.get(type_id, f"unknown_{type_id}")
            raw_tensors.append((tname, dims, gtype, offset))
        data_offset = _align_up(stream.tell(), alignment)

    tensors: list[TensorMeta] = []
    max_blk_index = -1
    embd_vocab = 0
    for tname, dims, gtype, offset in raw_tensors:
        n_elements = math.prod(dims) if dims else 0
        if gtype in GGML_BLOCK_SPECS and dims:
            ncols = int(dims[0])
            nrows = math.prod(dims[1:]) if len(dims) > 1 else 1
            block_size, type_bytes = GGML_BLOCK_SPECS[gtype]
            if ncols % block_size == 0:
                n_bytes = (ncols // block_size) * type_bytes * nrows
            else:
                n_bytes = math.ceil(n_elements / block_size) * type_bytes
        else:
            n_bytes = 0
        tensors.append(
            TensorMeta(
                name=tname,
                dims=dims,
                ggml_type=gtype,
                n_elements=n_elements,
                n_bytes=n_bytes,
                offset=offset,
            )
        )
        blk_match = _BLK_INDEX_RE.search(tname.lower())
        if blk_match is not None:
            max_blk_index = max(max_blk_index, int(blk_match.group(1)))
        if "token_embd" in tname.lower() and len(dims) >= 2:
            embd_vocab = int(dims[1])

    arch = str(metadata.get("general.architecture", "unknown"))
    n_layers = _meta_int(metadata, f"{arch}.block_count", 0)
    if n_layers == 0 and max_blk_index >= 0:
        n_layers = max_blk_index + 1
    n_head = _meta_int(metadata, f"{arch}.attention.head_count", 0)
    n_head_kv = _meta_int(metadata, f"{arch}.attention.head_count_kv", n_head)
    n_embd = _meta_int(metadata, f"{arch}.embedding_length", 0)
    head_dim = _meta_int(metadata, f"{arch}.attention.key_length", 0)
    if head_dim == 0 and n_head > 0 and n_embd > 0:
        head_dim = n_embd // n_head
    vocab_size = _meta_int(metadata, f"{arch}.vocab_size", 0)
    if vocab_size == 0:
        tok_meta = metadata.get("tokenizer.ggml.tokens")
        if isinstance(tok_meta, dict) and "_array_len" in tok_meta:
            vocab_size = int(tok_meta["_array_len"])
        elif isinstance(tok_meta, list):
            vocab_size = len(tok_meta)
    if vocab_size == 0:
        vocab_size = embd_vocab
    expert_count = _meta_int(metadata, f"{arch}.expert_count", 0)
    expert_used_count = _meta_int(metadata, f"{arch}.expert_used_count", 0)

    clean_meta = {k: v for k, v in metadata.items() if not isinstance(v, dict)}
    digest = sha256_file(file_path) if compute_sha256 else None
    return GGUFInventory(
        path=str(file_path),
        version=version,
        arch=arch,
        alignment=alignment,
        kv_end=kv_end,
        data_offset=data_offset,
        n_layers=n_layers,
        n_head=n_head,
        n_head_kv=n_head_kv,
        head_dim=head_dim,
        n_embd=n_embd,
        vocab_size=vocab_size,
        expert_count=expert_count,
        expert_used_count=expert_used_count,
        tensors=tensors,
        metadata=clean_meta,
        source_sha256=digest,
    )


def _unpack_numeric_tensor(stream: Any, data_offset: int, tensor: TensorMeta, path: Path) -> list[float]:
    """Read a small 1D/2D imatrix numeric tensor into Python floats."""
    stream.seek(data_offset + tensor.offset)
    count = tensor.n_elements
    if count <= 0:
        return []
    gtype = tensor.ggml_type
    if gtype == "f32":
        raw = _inv_read_exact(stream, count * 4, path)
        return list(struct.unpack(f"<{count}f", raw))
    if gtype == "f16":
        raw = _inv_read_exact(stream, count * 2, path)
        return list(struct.unpack(f"<{count}e", raw))
    if gtype == "f64":
        raw = _inv_read_exact(stream, count * 8, path)
        return list(struct.unpack(f"<{count}d", raw))
    if gtype == "i32":
        raw = _inv_read_exact(stream, count * 4, path)
        return [float(v) for v in struct.unpack(f"<{count}i", raw)]
    if gtype == "i64":
        raw = _inv_read_exact(stream, count * 8, path)
        return [float(v) for v in struct.unpack(f"<{count}q", raw)]
    raise ActuatorRefusal(
        f"Unsupported imatrix tensor type {gtype!r} for {tensor.name} in {path}.",
        facts={"path": str(path), "tensor": tensor.name, "ggml_type": gtype},
    )


def _summarize_energies(name: str, energies: Sequence[float], n_calls: int) -> ImatrixStat:
    n = len(energies)
    if n == 0:
        return ImatrixStat(
            name=name,
            n_entries=0,
            n_calls=max(int(n_calls), 0),
            mean_energy=0.0,
            peak_energy=0.0,
            peak_to_mean=1.0,
            kurtosis=0.0,
            sensitivity=1e-12,
        )
    finite = [float(x) if math.isfinite(x) and x >= 0.0 else 0.0 for x in energies]
    mean_e = sum(finite) / n
    peak_e = max(finite)
    peak_to_mean = peak_e / max(mean_e, 1e-12) if peak_e > 0.0 else 1.0
    m2 = sum((x - mean_e) ** 2 for x in finite) / n
    if m2 > 1e-24:
        m4 = sum((x - mean_e) ** 4 for x in finite) / n
        kurtosis = (m4 / (m2 * m2)) - 3.0
    else:
        kurtosis = 0.0
    sensitivity = max(mean_e, 1e-12) * (1.0 + 0.15 * math.log1p(max(peak_to_mean - 1.0, 0.0)))
    return ImatrixStat(
        name=name,
        n_entries=n,
        n_calls=max(int(n_calls), 0),
        mean_energy=mean_e,
        peak_energy=peak_e,
        peak_to_mean=peak_to_mean,
        kurtosis=kurtosis,
        sensitivity=sensitivity,
    )


def _read_binary_imatrix(path: Path) -> dict[str, ImatrixStat]:
    """Read llama-imatrix's flat binary imatrix format (non-GGUF header)."""
    size = path.stat().st_size
    stats: dict[str, ImatrixStat] = {}
    with path.open("rb") as stream:
        if size < 4:
            raise ActuatorRefusal(
                f"Imatrix file {path} is too small ({size} bytes).",
                facts={"path": str(path), "size": size},
            )
        (n_entries,) = struct.unpack("<i", _inv_read_exact(stream, 4, path))
        if n_entries <= 0 or n_entries > 200_000:
            raise ActuatorRefusal(
                f"Invalid binary imatrix entry count {n_entries} in {path}.",
                facts={"path": str(path), "n_entries": n_entries},
            )
        for _ in range(n_entries):
            (name_len,) = struct.unpack("<i", _inv_read_exact(stream, 4, path))
            if name_len <= 0 or name_len > 4096:
                raise ActuatorRefusal(
                    f"Invalid binary imatrix tensor name length {name_len} in {path}.",
                    facts={"path": str(path), "name_len": name_len},
                )
            name = _inv_read_exact(stream, name_len, path).decode("utf-8", errors="replace")
            ncall, nval = struct.unpack("<ii", _inv_read_exact(stream, 8, path))
            if nval < 0 or nval > 10_000_000:
                raise ActuatorRefusal(
                    f"Invalid binary imatrix value count {nval} for {name} in {path}.",
                    facts={"path": str(path), "tensor": name, "nval": nval},
                )
            vals = (
                list(struct.unpack(f"<{nval}f", _inv_read_exact(stream, 4 * nval, path)))
                if nval > 0
                else []
            )
            denom = float(max(ncall, 1))
            energies = [v / denom for v in vals]
            stats[name] = _summarize_energies(name, energies, ncall)
    return stats


def read_imatrix_importance(imatrix_path: str | Path) -> dict[str, ImatrixStat]:
    """Read per-tensor activation energy and outlier kurtosis from ``imatrix.gguf`` or binary dat.

    Supports GGUF-formatted importance matrices (``*.in_sum2`` and ``*.counts`` tensors produced
    by llama.cpp b11669+) as well as flat binary imatrix files.
    """
    path = Path(imatrix_path)
    if not path.is_file():
        raise ActuatorRefusal(
            f"Importance matrix file does not exist: {path}.",
            facts={"path": str(path)},
        )
    with path.open("rb") as probe:
        magic = probe.read(4)
    if magic != _GGUF_MAGIC:
        return _read_binary_imatrix(path)

    inv = read_gguf_inventory(path, compute_sha256=False)
    sum2_tensors: dict[str, TensorMeta] = {}
    count_tensors: dict[str, TensorMeta] = {}
    for tensor in inv.tensors:
        if tensor.name.endswith(".in_sum2"):
            base = tensor.name[: -len(".in_sum2")]
            sum2_tensors[base] = tensor
        elif tensor.name.endswith(".counts"):
            base = tensor.name[: -len(".counts")]
            count_tensors[base] = tensor

    stats: dict[str, ImatrixStat] = {}
    with path.open("rb") as stream:
        for base_name, s_tensor in sum2_tensors.items():
            in_sum2 = _unpack_numeric_tensor(stream, inv.data_offset, s_tensor, path)
            c_tensor = count_tensors.get(base_name)
            counts = (
                _unpack_numeric_tensor(stream, inv.data_offset, c_tensor, path)
                if c_tensor is not None
                else [1.0]
            )
            if not counts:
                counts = [1.0]
            n_sum = len(in_sum2)
            n_cnt = len(counts)
            if n_cnt == 1:
                denom = max(counts[0], 1.0)
                energies = [v / denom for v in in_sum2]
                n_calls = round(counts[0])
            elif n_cnt == n_sum:
                energies = [v / max(c, 1.0) for v, c in zip(in_sum2, counts, strict=True)]
                n_calls = round(sum(counts) / max(n_cnt, 1))
            elif n_cnt > 0 and n_sum % n_cnt == 0:
                stride = n_sum // n_cnt
                energies = [
                    in_sum2[idx] / max(counts[idx // stride], 1.0) for idx in range(n_sum)
                ]
                n_calls = round(sum(counts))
            else:
                denom = max(sum(counts) / max(n_cnt, 1), 1.0)
                energies = [v / denom for v in in_sum2]
                n_calls = round(denom)
            stats[base_name] = _summarize_energies(base_name, energies, n_calls)
    return stats


read_imatrix = read_imatrix_importance


def _format_tool_calls(tool_calls: Any) -> str:
    if not tool_calls:
        return ""
    try:
        return json.dumps(tool_calls, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(tool_calls)


def _message_text(msg: Mapping[str, Any]) -> str:
    parts: list[str] = []
    content = msg.get("content")
    if isinstance(content, str) and content.strip():
        parts.append(content.strip())
    elif isinstance(content, list):
        text_bits = [
            str(block.get("text", "")).strip()
            for block in content
            if isinstance(block, Mapping) and block.get("text")
        ]
        if text_bits:
            parts.append("\n".join(text_bits))
    if msg.get("tool_calls"):
        parts.append(f"<tool_call>{_format_tool_calls(msg['tool_calls'])}</tool_call>")
    if msg.get("function_call"):
        parts.append(f"<tool_call>{_format_tool_calls(msg['function_call'])}</tool_call>")
    return "\n".join(parts).strip()


def _extract_row_text(row: Any, *, assistant_only: bool) -> str:
    if isinstance(row, str):
        cleaned = _TOOL_RESPONSE_STRIP_RE.sub("", row) if assistant_only else row
        if not assistant_only:
            return cleaned.strip()
        for pattern in _ASSISTANT_TAG_PATTERNS:
            found = [m.group(1).strip() for m in pattern.finditer(cleaned) if m.group(1).strip()]
            if found:
                return "\n\n".join(found)
        return cleaned.strip()

    if not isinstance(row, Mapping):
        return str(row).strip()

    if "messages" in row and isinstance(row["messages"], Sequence):
        msgs = [m for m in row["messages"] if isinstance(m, Mapping)]
        if assistant_only:
            kept = [
                _message_text(m)
                for m in msgs
                if str(m.get("role", "")).strip().lower() in ("assistant", "model")
            ]
            return "\n\n".join(bit for bit in kept if bit)
        lines = []
        for m in msgs:
            role = str(m.get("role", "")).strip()
            body = _message_text(m)
            if body:
                lines.append(f"{role}: {body}" if role else body)
        return "\n".join(lines).strip()

    if "prompt" in row and ("completion" in row or "chosen" in row):
        reply = row["completion"] if "completion" in row else row["chosen"]
        if isinstance(reply, Sequence) and not isinstance(reply, str):
            reply_msgs = [m for m in reply if isinstance(m, Mapping)]
            reply_text = "\n\n".join(
                _message_text(m)
                for m in reply_msgs
                if not assistant_only
                or str(m.get("role", "")).strip().lower() in ("assistant", "model")
            )
        else:
            reply_text = str(reply or "").strip()
        if assistant_only:
            return reply_text.strip()
        prompt = row["prompt"]
        if isinstance(prompt, Sequence) and not isinstance(prompt, str):
            prompt_text = "\n".join(
                f"{m.get('role', '')}: {_message_text(m)}".strip(": ")
                for m in prompt
                if isinstance(m, Mapping) and _message_text(m)
            )
        else:
            prompt_text = str(prompt or "").strip()
        return "\n".join(bit for bit in (prompt_text, reply_text) if bit).strip()

    if "text" in row:
        return _extract_row_text(str(row["text"]), assistant_only=assistant_only)

    if "output" in row:
        output_text = str(row["output"] or "").strip()
        if assistant_only:
            return output_text
        bits = [
            str(row.get("instruction", "")).strip(),
            str(row.get("input", "")).strip(),
            output_text,
        ]
        return "\n".join(b for b in bits if b).strip()

    return json.dumps(dict(row), sort_keys=True, ensure_ascii=False)


def prepare_calibration_texts(
    rows: Sequence[Any],
    *,
    mode: str = "full",
    mix_ratio: float = 0.3,
    general_texts: Sequence[str] | None = None,
    max_rows: int = 512,
) -> list[str]:
    """Prepare calibration texts for ``llama-imatrix`` or PTQ calibrators.

    * ``mode="full"`` formats complete training rows (blending ``general_texts`` only when
      explicitly supplied with ``mix_ratio > 0``).
    * ``mode="assistant-only"`` extracts strictly assistant turns / completions / tool-call spans
      (excluding noisy tool outputs, file dumps, and system boilerplate) and blends ``mix_ratio``
      of general-domain calibration anchors (:data:`DEFAULT_GENERAL_CALIBRATION_TEXTS` when
      ``general_texts`` is ``None``) so tool-use precision holds without losing general fluency.
    """
    mode_norm = mode.strip().lower()
    if mode_norm not in ("full", "assistant-only"):
        raise ActuatorRefusal(
            f"Unsupported --calibration-mode {mode!r}; choose 'full' or 'assistant-only'.",
            facts={"calibration_mode": mode},
        )
    if not (0.0 <= mix_ratio <= 1.0):
        raise ActuatorRefusal(
            f"--calibration-mix must be between 0.0 and 1.0, got {mix_ratio}.",
            facts={"mix_ratio": mix_ratio},
        )
    if max_rows <= 0:
        raise ActuatorRefusal(
            f"max_rows must be positive, got {max_rows}.",
            facts={"max_rows": max_rows},
        )

    assistant_only = mode_norm == "assistant-only"
    task_texts: list[str] = []
    for row in rows:
        extracted = _extract_row_text(row, assistant_only=assistant_only)
        if extracted:
            task_texts.append(extracted)
        if len(task_texts) >= max_rows:
            break

    want_mix = mix_ratio > 0.0 and (assistant_only or general_texts is not None)
    if not want_mix:
        return task_texts[:max_rows]

    anchor_pool = [
        str(t).strip()
        for t in (general_texts if general_texts is not None else DEFAULT_GENERAL_CALIBRATION_TEXTS)
        if str(t).strip()
    ]
    if not anchor_pool:
        return task_texts[:max_rows]

    if not task_texts:
        return anchor_pool[:max_rows]

    if mix_ratio >= 1.0:
        return anchor_pool[:max_rows]

    # Compute balanced target counts honoring mix_ratio without exceeding max_rows.
    min_with_anchor = min(max_rows, len(task_texts) + 1)
    desired_total = min(
        max_rows,
        max(min_with_anchor, round(len(task_texts) / max(1.0 - mix_ratio, 1e-6))),
    )
    n_general = max(1, round(desired_total * mix_ratio))
    n_general = min(n_general, max(1, desired_total - 1) if desired_total > 1 else desired_total)
    n_task = min(len(task_texts), desired_total - n_general)
    selected_task = task_texts[:n_task]
    selected_general = [anchor_pool[i % len(anchor_pool)] for i in range(n_general)]

    # Deterministically interleave general anchors evenly through task spans.
    blended: list[str] = []
    total = len(selected_task) + len(selected_general)
    t_idx = 0
    g_idx = 0
    for pos in range(total):
        target_g = round((pos + 1) * len(selected_general) / total)
        if g_idx < target_g and g_idx < len(selected_general):
            blended.append(selected_general[g_idx])
            g_idx += 1
        elif t_idx < len(selected_task):
            blended.append(selected_task[t_idx])
            t_idx += 1
        elif g_idx < len(selected_general):
            blended.append(selected_general[g_idx])
            g_idx += 1
    return blended[:max_rows]


def _budget_infeasible_refusal(
    *,
    target_bytes: int,
    min_bytes: int,
    kv_bytes: int,
    context_length: int,
    kv_quant: str,
    floor: str,
) -> ActuatorRefusal:
    target_gib = target_bytes / (1024**3)
    min_gib = min_bytes / (1024**3)
    kv_gib = kv_bytes / (1024**3)
    remedies: list[dict[str, Any]] = []
    hints: list[str] = []
    if context_length > 2048:
        remedies.append({"set": {"context": 2048}})
        hints.append("--context 2048")
    if kv_quant.lower() in ("f16", "bf16", "f32"):
        remedies.append({"set": {"kv_quant": "q8_0"}})
        hints.append("--kv-quant q8_0")
    remedies.append({"choose": "model"})
    hints.append("a smaller base model")
    remedy_text = ", ".join(hints)
    return ActuatorRefusal(
        f"Target VRAM budget ({target_gib:.2f} GiB) is infeasible: even at the lowest safe "
        f"mixed-precision floor ({floor} + {kv_gib:.2f} GiB KV cache at context "
        f"{context_length}), the model needs at least {min_gib:.2f} GiB. Try {remedy_text}.",
        code="budget_infeasible",
        facts={
            "target_bytes": int(target_bytes),
            "min_bytes": int(min_bytes),
            "kv_bytes": int(kv_bytes),
            "context": int(context_length),
            "kv_quant": kv_quant,
        },
        remedies=remedies,
    )


_DRY_RUN_LINE = re.compile(
    r"^\[\s*\d+/\s*\d+\]\s+(?P<name>\S+)\s+-\s+\[[^\]]*\],\s+type\s+=\s+(?P<cur>\S+),\s+"
    r"size\s+=\s+[\d.]+\s+MiB(?:\s+->\s+[\d.]+\s+MiB\s+\((?P<new>[^)\s]+)\))?"
)
"""One tensor's line in ``llama-quantize --dry-run``'s listing (``llama_model_quantize_impl``,
llama.cpp b11669): its name, its type now and, when it is quantized, its new type."""


def preset_type_maps(
    base_gguf: str | Path,
    presets: Sequence[str],
    *,
    quantize_bin: str | Path,
    imatrix_path: str | Path | None = None,
    cwd: str | Path | None = None,
    inventory: GGUFInventory | None = None,
) -> dict[str, dict[str, str]]:
    """The type llama-quantize gives every tensor of ``base_gguf`` under each preset in
    ``presets``, read from its own ``--dry-run`` listing: the same type selection the real run
    makes (``llama_tensor_get_type``), with nothing written. ``imatrix_path`` is passed as the
    export passes it, since a few mixtures choose differently with one. ``cwd`` is the folder the
    tool starts in (llama.cpp loads backend libraries from it). Refuses when the tool fails or its
    listing does not name every tensor of the file with a type this module knows."""
    base = Path(base_gguf).absolute()
    tool = Path(quantize_bin).absolute()
    inv = inventory if inventory is not None else read_gguf_inventory(base)
    names = [t.name for t in inv.tensors]
    maps: dict[str, dict[str, str]] = {}
    for preset in presets:
        key = str(preset).strip().lower()
        command = [str(tool), "--dry-run"]
        if imatrix_path is not None:
            command += ["--imatrix", str(Path(imatrix_path).absolute())]
        command += [str(base), key.upper()]
        done = subprocess.run(
            command,
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
            cwd=None if cwd is None else str(cwd),
        )
        if done.returncode != 0:
            raise ActuatorRefusal(
                f"llama-quantize --dry-run {key.upper()} failed (exit {done.returncode}), so the "
                f"types llama.cpp's own {key} mixture gives each tensor are unknown and no "
                f"mixed-precision allocation was made.",
                facts={"preset": key, "exit": done.returncode, "stderr": done.stderr[-2000:]},
            )
        listed: dict[str, str] = {}
        for line in (done.stdout + "\n" + done.stderr).splitlines():
            match = _DRY_RUN_LINE.match(line.strip())
            if match is not None:
                listed[match.group("name")] = (match.group("new") or match.group("cur")).lower()
        missing = [name for name in names if name not in listed]
        unknown = sorted(
            {listed[n] for n in names if n in listed and listed[n] not in GGML_BLOCK_SPECS}
        )
        if missing or unknown:
            raise ActuatorRefusal(
                f"llama-quantize --dry-run {key.upper()} did not list a known type for every "
                f"tensor of {base.name} ({len(missing)} missing, unknown types: "
                f"{', '.join(unknown) or 'none'}), so no mixed-precision allocation was made.",
                facts={"preset": key, "missing": missing[:20], "unknown_types": unknown},
            )
        maps[key] = {name: listed[name] for name in names}
    return maps


_UNIFORM_BASE_QUANTS: frozenset[str] = frozenset(
    {"q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "f16", "bf16", "f32"}
)
"""Strictly uniform llama-quantize base types that never silently promote un-overridden tensors."""


def _build_plan(
    *,
    inventory: GGUFInventory,
    byte_model: GGUFByteModel,
    tensor_types: dict[str, str],
    target_vram_bytes: int,
    calibration_mode: str,
    alloc_mode: str,
    quantizable: frozenset[str] | None = None,
    measured_kld: float | None = None,
) -> AllocationMask:
    role_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for tensor in inventory.tensors:
        role = byte_model.role_of(tensor.name)
        qtype = tensor_types[tensor.name]
        role_counts[role][qtype] += 1

    # Always use strictly uniform q8_0 as the llama-quantize base type, with every other tensor
    # named: a mixture base (q4_k_m, q3_k_m, ...) would re-run llama.cpp's own type choice for
    # the tensors left unnamed, whose counters shift when others are named.
    base_quant = "q8_0"
    base_canonical = canonical_tensor_type(base_quant)
    overrides: dict[str, str] = {}
    for tensor in inventory.tensors:
        if quantizable is not None:
            if tensor.name not in quantizable:
                continue
        elif byte_model.role_of(tensor.name) == "norm_or_fixed" or len(tensor.dims) <= 1:
            continue
        qtype = tensor_types[tensor.name]
        if canonical_tensor_type(qtype) != base_canonical:
            overrides[tensor.name] = qtype

    est_file = byte_model.estimate_file_bytes(tensor_types, default_type=base_quant)
    est_vram = byte_model.estimate_total_vram_bytes(tensor_types, default_type=base_quant)
    return AllocationMask(
        target_vram_bytes=target_vram_bytes,
        context_length=byte_model.context_length,
        kv_quant=byte_model.kv_quant,
        estimated_kv_bytes=byte_model.kv_cache_bytes,
        estimated_file_bytes=est_file,
        estimated_total_vram_bytes=est_vram,
        calibration_mode=calibration_mode,
        alloc_mode=alloc_mode,
        base_quant=base_quant,
        source_sha256=inventory.source_sha256,
        tensor_types=dict(tensor_types),
        tensor_type_overrides=overrides,
        role_summary={role: dict(counts) for role, counts in role_counts.items()},
        measured_kld=measured_kld,
        layout_sha256=layout_sha256(inventory),
    )


def _split_fixed(
    inventory: GGUFInventory, preset_maps: Mapping[str, Mapping[str, str]]
) -> tuple[frozenset[str], dict[str, str]]:
    """The tensors llama-quantize quantizes (a block type in some preset's listing), and every
    other tensor with the type it keeps (norms, biases, tensors llama.cpp never quantizes)."""
    if not preset_maps:
        raise ActuatorRefusal("A mixed-precision allocation needs llama.cpp's preset listings.")
    quantizable: set[str] = set()
    fixed: dict[str, str] = {}
    for tensor in inventory.tensors:
        listed = [m.get(tensor.name) for m in preset_maps.values()]
        if any(q is None for q in listed):
            raise ActuatorRefusal(
                f"llama.cpp's preset listings do not name tensor {tensor.name!r} of this model.",
                facts={"tensor": tensor.name},
            )
        if any(GGML_BLOCK_SPECS[str(q)][0] > 1 for q in listed):
            quantizable.add(tensor.name)
        else:
            fixed[tensor.name] = str(listed[0])
    return frozenset(quantizable), fixed


def _bits_per_weight(ncols: int, quant_type: str) -> float:
    block, nbytes = GGML_BLOCK_SPECS[resolve_llama_fallback_type(ncols, quant_type)]
    return nbytes * 8.0 / block


def _frontier(
    byte_model: GGUFByteModel, tensor: TensorMeta, rungs: Sequence[str], weight: float
) -> list[tuple[str, int, float]]:
    """``[(type, bytes, modelled error), ...]`` cheapest first: the lower convex hull of the
    tensor's rungs, each named by the type llama-quantize really writes (its fallback for a row
    width a type cannot hold, :func:`resolve_llama_fallback_type`), where a type's modelled error
    is ``weight * n_weights * 4^(-bits per weight)``."""
    points: dict[int, tuple[str, float]] = {}
    ncols = int(tensor.dims[0])
    for rung in rungs:
        qtype = resolve_llama_fallback_type(ncols, rung)
        n_bytes = byte_model.tensor_bytes(tensor, qtype)
        bpw = _bits_per_weight(ncols, qtype)
        err = weight * tensor.n_elements * _RATE_DISTORTION_BASE ** (-bpw)
        if n_bytes not in points or err < points[n_bytes][1]:
            points[n_bytes] = (qtype, err)
    hull: list[tuple[int, str, float]] = []
    for n_bytes, (qtype, err) in sorted(points.items()):
        if hull and err >= hull[-1][2]:
            continue  # more bytes for no less error
        while len(hull) >= 2:
            b1, _, e1 = hull[-2]
            b2, _, e2 = hull[-1]
            # Drop the middle point when it lies on or above the chord: returns must diminish.
            if (e1 - e2) * (n_bytes - b2) <= (e2 - err) * (b2 - b1):
                hull.pop()
            else:
                break
        hull.append((n_bytes, qtype, err))
    return [(qtype, n_bytes, err) for n_bytes, qtype, err in hull]


def _water_fill(
    frontiers: Mapping[str, Sequence[tuple[str, int, float]]],
    budget_bytes: int,
    priority: Mapping[str, float] | None = None,
) -> dict[str, str] | None:
    """Marginal-return greedy bit allocation over convex per-tensor curves (Shoham and Gersho,
    1988): every tensor starts at its cheapest type, then the upgrade that removes the most
    modelled error per byte is bought while it fits ``budget_bytes``. Upgrades equal to nine
    significant digits go first to the tensor with the higher ``priority``, then by name.
    ``None`` when even the cheapest types do not fit."""
    chosen = {name: 0 for name in frontiers}
    spent = sum(curve[0][1] for curve in frontiers.values())
    if spent > budget_bytes:
        return None
    heap: list[tuple[float, float, str, int]] = []
    rank = priority or {}

    def push(name: str, idx: int) -> None:
        curve = frontiers[name]
        if idx + 1 < len(curve):
            gain = (curve[idx][2] - curve[idx + 1][2]) / (curve[idx + 1][1] - curve[idx][1])
            heapq.heappush(heap, (-float(f"{gain:.9g}"), -rank.get(name, 0.0), name, idx))

    for name in sorted(frontiers):
        push(name, 0)
    while heap:
        _, _, name, idx = heapq.heappop(heap)
        curve = frontiers[name]
        cost = curve[idx + 1][1] - curve[idx][1]
        if spent + cost > budget_bytes:
            continue  # this tensor stays where it is; cheaper upgrades elsewhere may still fit
        spent += cost
        chosen[name] = idx + 1
        push(name, idx + 1)
    return {name: frontiers[name][idx][0] for name, idx in chosen.items()}


def _allocation_frontiers(
    inventory: GGUFInventory,
    byte_model: GGUFByteModel,
    quantizable: frozenset[str],
    *,
    imatrix_names: frozenset[str],
    weights: Mapping[str, float],
) -> dict[str, list[tuple[str, int, float]]]:
    """Each quantizable tensor's convex curve: :data:`IMATRIX_RUNGS` where the importance matrix
    holds the tensor's activations, :data:`K_RUNGS` otherwise, never below
    :data:`PROTECTED_FLOOR` for a protected role."""
    frontiers: dict[str, list[tuple[str, int, float]]] = {}
    for tensor in inventory.tensors:
        if tensor.name not in quantizable:
            continue
        rungs = IMATRIX_RUNGS if tensor.name in imatrix_names else K_RUNGS
        if byte_model.role_of(tensor.name) in PROTECTED_ROLES:
            rungs = rungs[rungs.index(PROTECTED_FLOOR) :]
        weight = max(float(weights.get(tensor.name, 1.0)), 1e-30)
        frontiers[tensor.name] = _frontier(byte_model, tensor, rungs, weight)
    return frontiers


def _floor_label(imatrix_names: frozenset[str]) -> str:
    return f"{'iq2_xs' if imatrix_names else 'q2_k'} bulk + {PROTECTED_FLOOR} core"


def _allocate(
    inventory: GGUFInventory,
    *,
    target_vram: str | int,
    preset_maps: Mapping[str, Mapping[str, str]],
    imatrix_names: frozenset[str],
    weights: Mapping[str, float],
    context_length: int,
    kv_quant: str,
    calibration_mode: str,
    alloc_mode: str,
    runtime_overhead_bytes: int | None,
) -> AllocationMask:
    target_vram_bytes = parse_vram_budget(target_vram)
    byte_model = GGUFByteModel(
        inventory,
        context_length=context_length,
        kv_quant=kv_quant,
        runtime_overhead_bytes=runtime_overhead_bytes,
    )
    quantizable, fixed = _split_fixed(inventory, preset_maps)
    tensor_by_name = {t.name: t for t in inventory.tensors}
    fixed_bytes = sum(byte_model.tensor_bytes(tensor_by_name[n], q) for n, q in fixed.items())
    frontiers = _allocation_frontiers(
        inventory, byte_model, quantizable, imatrix_names=imatrix_names, weights=weights
    )
    budget = (
        target_vram_bytes
        - byte_model.kv_cache_bytes
        - byte_model.runtime_overhead_bytes
        - fixed_bytes
    )
    # Equal upgrades (every same-shaped tensor under one weight) go first where llama.cpp's own
    # mixtures spend more bits (attn_v, ffn_down of its "more bits" layers, the output head).
    priority = {
        name: sum(
            _bits_per_weight(int(tensor_by_name[name].dims[0]), str(tmap[name]))
            for tmap in preset_maps.values()
        )
        for name in frontiers
    }
    chosen = _water_fill(frontiers, budget, priority)
    if chosen is None:
        floor_bytes = sum(curve[0][1] for curve in frontiers.values())
        raise _budget_infeasible_refusal(
            target_bytes=target_vram_bytes,
            min_bytes=fixed_bytes
            + floor_bytes
            + byte_model.kv_cache_bytes
            + byte_model.runtime_overhead_bytes,
            kv_bytes=byte_model.kv_cache_bytes,
            context_length=context_length,
            kv_quant=kv_quant,
            floor=_floor_label(imatrix_names),
        )
    return _build_plan(
        inventory=inventory,
        byte_model=byte_model,
        tensor_types={**fixed, **chosen},
        target_vram_bytes=target_vram_bytes,
        calibration_mode=calibration_mode,
        alloc_mode=alloc_mode,
        quantizable=quantizable,
    )


_NEEDS_IMATRIX: frozenset[str] = frozenset(
    {"iq3_xxs", "iq2_xxs", "iq2_xs", "iq2_s", "iq1_m", "iq1_s"}
)
"""Types llama-quantize refuses to write without a tensor's importance data
(``tensor_requires_imatrix``, llama.cpp b11669; the embedding and output head
excepted)."""


def anchor_plan(
    inventory: GGUFInventory,
    *,
    target_vram: str | int,
    preset_maps: Mapping[str, Mapping[str, str]],
    imatrix: Mapping[str, ImatrixStat] | None = None,
    context_length: int = 4096,
    kv_quant: str = "f16",
    calibration_mode: str = "full",
    alloc_mode: str = "imatrix",
    runtime_overhead_bytes: int | None = None,
) -> tuple[str, AllocationMask] | None:
    """The uniform file a dynamic allocation competes with: the largest of llama.cpp's own
    mixtures in ``preset_maps`` (:func:`preset_type_maps`) that fits ``target_vram`` (weights +
    KV cache + runtime scratch) and that llama-quantize can write with ``imatrix``, as
    ``(preset, plan)``, the plan carrying llama.cpp's exact per-tensor types; ``None`` when none
    fits."""
    target_vram_bytes = parse_vram_budget(target_vram)
    byte_model = GGUFByteModel(
        inventory,
        context_length=context_length,
        kv_quant=kv_quant,
        runtime_overhead_bytes=runtime_overhead_bytes,
    )
    quantizable, _ = _split_fixed(inventory, preset_maps)
    covered = frozenset(imatrix or {})
    best: tuple[int, str] | None = None
    for preset, tmap in preset_maps.items():
        if any(
            qtype in _NEEDS_IMATRIX
            and name not in covered
            and name not in ("token_embd.weight", "per_layer_token_embd.weight", "output.weight")
            for name, qtype in tmap.items()
        ):
            continue  # llama-quantize would refuse this mixture here
        vram = byte_model.estimate_total_vram_bytes(tmap)
        if vram <= target_vram_bytes and (best is None or vram > best[0]):
            best = (vram, preset)
    if best is None:
        return None
    preset = best[1]
    plan = _build_plan(
        inventory=inventory,
        byte_model=byte_model,
        tensor_types=dict(preset_maps[preset]),
        target_vram_bytes=target_vram_bytes,
        calibration_mode=calibration_mode,
        alloc_mode=alloc_mode,
        quantizable=quantizable,
    )
    return preset, plan


def allocate_imatrix(
    inventory: GGUFInventory,
    imatrix: Mapping[str, ImatrixStat] | None = None,
    *,
    target_vram: str | int,
    preset_maps: Mapping[str, Mapping[str, str]],
    context_length: int = 4096,
    kv_quant: str = "f16",
    calibration_mode: str = "full",
    runtime_overhead_bytes: int | None = None,
) -> AllocationMask:
    """Mixed-precision allocation under an exact VRAM budget (weights + KV cache + runtime
    scratch), with no measurement: the bits of every tensor llama-quantize quantizes are spent by
    marginal-return greedy allocation (:func:`_water_fill`) against the textbook rate-distortion
    curve ``n_weights * 4^(-bits per weight)``, every weight counted alike. The importance
    matrix's energies are not used as weights (they are not comparable between roles); with one
    (``imatrix``, :func:`read_imatrix_importance`) the tensors it covers may also take ``iq3_s``
    and the ``iq2_xs`` floor, which llama-quantize writes well only with it. Protected roles never
    go below ``q4_k``. ``preset_maps`` (:func:`preset_type_maps`) say which tensors llama.cpp
    quantizes. Refuses with ``code="budget_infeasible"`` when even the floor does not fit."""
    return _allocate(
        inventory,
        target_vram=target_vram,
        preset_maps=preset_maps,
        imatrix_names=frozenset(imatrix or {}),
        weights={},
        context_length=context_length,
        kv_quant=kv_quant,
        calibration_mode=calibration_mode,
        alloc_mode="imatrix",
        runtime_overhead_bytes=runtime_overhead_bytes,
    )


BASELINE_GROUP = ""
"""The group id :func:`measure_solo_group_kls` gives the probe with no group changed (every
quantizable tensor at the base type): the KL every other probe's excess is measured from."""


def allocate_kl_surrogate(
    inventory: GGUFInventory,
    solo_kl: Mapping[tuple[str, str], float],
    *,
    target_vram: str | int,
    preset_maps: Mapping[str, Mapping[str, str]],
    tensor_groups: Mapping[str, Sequence[str]],
    imatrix: Mapping[str, ImatrixStat] | None = None,
    context_length: int = 4096,
    kv_quant: str = "f16",
    calibration_mode: str = "full",
    runtime_overhead_bytes: int | None = None,
) -> AllocationMask:
    """Mixed-precision allocation weighted by measured sensitivity. ``solo_kl[(group, tier)]``
    (:func:`measure_solo_group_kls`) is the KL divergence measured with only ``group``'s tensors
    at ``tier`` and every other tensor at the base type; ``solo_kl[(BASELINE_GROUP, base)]`` is
    the probe with none changed. Each group's sensitivity is the least-squares scale ``w`` of
    ``excess KL ~ w * sum(n_weights * 4^(-bits per weight))`` over its tiers, so its tensors'
    curves weigh what they were measured to cost; groups never measured take the median scale.
    Then the same greedy allocation as :func:`allocate_imatrix` runs on those curves."""
    normalized = {(str(g), str(t).lower()): float(v) for (g, t), v in solo_kl.items()}
    baseline = min(
        (v for (g, _), v in normalized.items() if g == BASELINE_GROUP), default=0.0
    )
    tensor_by_name = {t.name: t for t in inventory.tensors}
    scales: dict[str, float] = {}
    for group_id, names in tensor_groups.items():
        members = [tensor_by_name[n] for n in names if n in tensor_by_name]
        sxx = sxy = 0.0
        for (gid, tier), value in normalized.items():
            if gid != str(group_id) or tier not in GGML_BLOCK_SPECS or not members:
                continue
            x = sum(
                m.n_elements * _RATE_DISTORTION_BASE ** (-_bits_per_weight(int(m.dims[0]), tier))
                for m in members
                if m.dims
            )
            y = max(value - baseline, 0.0)
            sxx += x * x
            sxy += x * y
        if sxx > 0.0:
            scales[str(group_id)] = max(sxy / sxx, 0.0)
    positive = sorted(v for v in scales.values() if v > 0.0)
    if not positive:
        raise ActuatorRefusal(
            "The measured KL shifts give no group a positive sensitivity, so no measured "
            "allocation can be made.",
            facts={"groups": len(tensor_groups), "baseline_kl": baseline},
        )
    median = positive[len(positive) // 2]
    weights: dict[str, float] = {}
    for group_id, names in tensor_groups.items():
        scale = scales.get(str(group_id), median)
        for name in names:
            weights[name] = scale
    for tensor in inventory.tensors:
        weights.setdefault(tensor.name, median)
    return _allocate(
        inventory,
        target_vram=target_vram,
        preset_maps=preset_maps,
        imatrix_names=frozenset(imatrix or {}),
        weights=weights,
        context_length=context_length,
        kv_quant=kv_quant,
        calibration_mode=calibration_mode,
        alloc_mode="kl-surrogate",
        runtime_overhead_bytes=runtime_overhead_bytes,
    )


def measure_solo_group_kls(
    inventory: GGUFInventory,
    groups: Mapping[str, Sequence[str]],
    tiers: Sequence[str],
    *,
    probe_scorer: Callable[[Mapping[str, str]], float] | None = None,
    base_gguf: str | Path | None = None,
    calibration_file: str | Path | None = None,
    imatrix_path: str | Path | None = None,
    tools_dir: str | Path | None = None,
    base_quant: str = "q8_0",
    context_length: int = 512,
    chunks: int = 4,
    work_dir: str | Path | None = None,
) -> dict[tuple[str, str], float]:
    """Measure solo per-group KL shifts for :func:`allocate_kl_surrogate`.

    Each ``(group_id, tier)`` probe quantizes only ``group_id``'s tensors to ``tier`` and every
    other quantizable tensor to ``base_quant``; one more probe, ``(BASELINE_GROUP, base_quant)``,
    changes none, so each group's excess over it is its own. When ``probe_scorer`` is supplied it
    scores each probe's ``tensor_types`` directly; otherwise pinned ``llama-quantize`` and
    ``llama-perplexity --kl-divergence`` run against ``base_gguf`` on ``calibration_file``, the
    probe files written in ``work_dir`` (a temporary folder beside nothing else when ``None``).
    """
    base_q = base_quant.strip().lower()
    if base_q not in GGML_BLOCK_SPECS:
        raise ActuatorRefusal(
            f"Unknown base_quant {base_quant!r}.",
            facts={"base_quant": base_quant},
        )
    tier_list = [str(t).strip().lower() for t in tiers]
    for t in tier_list:
        if t not in GGML_BLOCK_SPECS:
            raise ActuatorRefusal(
                f"Unknown quant tier {t!r}.",
                facts={"tier": t},
            )

    baseline_map: dict[str, str] = {}
    for tensor in inventory.tensors:
        role = (
            "norm_or_fixed"
            if len(tensor.dims) <= 1
            else classify_tensor_role(tensor.name, inventory.n_layers)
        )
        baseline_map[tensor.name] = (
            tensor.ggml_type if role == "norm_or_fixed" else base_q
        )
    probes: list[tuple[str, str, Sequence[str]]] = [(BASELINE_GROUP, base_q, ())]
    for group_id, member_names in groups.items():
        for tier in tier_list:
            probes.append((str(group_id), tier, member_names))

    if probe_scorer is not None:
        results: dict[tuple[str, str], float] = {}
        for group_id, tier, member_names in probes:
            perturbed = dict(baseline_map)
            for name in member_names:
                if name in perturbed:
                    perturbed[name] = tier
            results[(group_id, tier)] = float(probe_scorer(perturbed))
        return results

    if base_gguf is None or calibration_file is None:
        raise ActuatorRefusal(
            "measure_solo_group_kls requires either probe_scorer or both base_gguf and "
            "calibration_file."
        )

    from actuator.actuators._gguf_tools import locate_tools

    base_path = Path(base_gguf).absolute()
    cal_path = Path(calibration_file).absolute()
    if not base_path.is_file():
        raise ActuatorRefusal(f"Base GGUF file does not exist: {base_path}.")
    if not cal_path.is_file():
        raise ActuatorRefusal(f"Calibration text file does not exist: {cal_path}.")

    exe = ".exe" if os.name == "nt" else ""
    root = (
        Path(tools_dir).absolute()
        if tools_dir is not None
        else locate_tools(need_quantize=True, need_perplexity=True).absolute()
    )
    quantize_bin = root / "bin" / f"llama-quantize{exe}"
    perplexity_bin = root / "bin" / f"llama-perplexity{exe}"
    if not quantize_bin.is_file() or not perplexity_bin.is_file():
        raise ActuatorRefusal(
            f"llama-quantize and llama-perplexity are required under {root / 'bin'} to measure "
            f"empirical solo KL shifts.",
            code="export_tools_missing",
            facts={"tool": "llama.cpp", "path": str(root / "bin")},
        )

    kld_re = re.compile(r"Mean\s+KLD:\s*(-?[\d.]+)")
    results = {}
    with tempfile.TemporaryDirectory(
        prefix=".actuator-kl-probe-", dir=None if work_dir is None else str(work_dir)
    ) as work:
        workdir = Path(work)
        cwd = workdir / "run"
        cwd.mkdir()
        logits_file = workdir / "base.kld"
        base_cmd = [
            str(perplexity_bin),
            "-m",
            str(base_path),
            "-f",
            str(cal_path),
            "-c",
            str(context_length),
            *(["--chunks", str(int(chunks))] if chunks and int(chunks) > 0 else []),
            "--kl-divergence-base",
            str(logits_file),
        ]
        done = subprocess.run(
            base_cmd, capture_output=True, text=True, errors="replace", check=False, cwd=cwd
        )
        if done.returncode != 0 or not logits_file.is_file() or logits_file.stat().st_size <= 12:
            raise ActuatorRefusal(
                f"llama-perplexity failed while saving reference logits (exit {done.returncode})."
            )

        imatrix_flags = (
            ["--imatrix", str(Path(imatrix_path).absolute())]
            if imatrix_path is not None
            else []
        )
        for probe_idx, (group_id, tier, member_names) in enumerate(probes, start=1):
            probe_gguf = workdir / f"probe-{probe_idx}.gguf"
            override_flags: list[str] = []
            canon = canonical_tensor_type(tier).upper()
            for name in member_names:
                override_flags.extend(["--tensor-type", f"^{re.escape(name)}$={canon}"])
            q_cmd = [
                str(quantize_bin),
                *imatrix_flags,
                *override_flags,
                str(base_path),
                str(probe_gguf),
                base_q.upper(),
            ]
            q_done = subprocess.run(
                q_cmd, capture_output=True, text=True, errors="replace", check=False, cwd=cwd
            )
            if q_done.returncode != 0:
                raise ActuatorRefusal(
                    f"llama-quantize failed while probing group {group_id!r} at {tier!r} "
                    f"(exit {q_done.returncode})."
                )
            p_cmd = [
                str(perplexity_bin),
                "-m",
                str(probe_gguf),
                "--kl-divergence-base",
                str(logits_file),
                "--kl-divergence",
            ]
            p_done = subprocess.run(
                p_cmd, capture_output=True, text=True, errors="replace", check=False, cwd=cwd
            )
            probe_gguf.unlink(missing_ok=True)
            if p_done.returncode != 0:
                raise ActuatorRefusal(
                    f"llama-perplexity failed while scoring group {group_id!r} at {tier!r} "
                    f"(exit {p_done.returncode})."
                )
            match = kld_re.search(p_done.stdout + "\n" + p_done.stderr)
            if match is None:
                raise ActuatorRefusal(
                    f"llama-perplexity reported no Mean KLD for group {group_id!r} at {tier!r}."
                )
            results[(group_id, tier)] = float(match.group(1))
    return results


def search_max_kld(
    inventory: GGUFInventory,
    imatrix: Mapping[str, ImatrixStat] | None,
    *,
    max_kld: float,
    evaluate_plan_kld: Callable[[AllocationMask], float],
    preset_maps: Mapping[str, Mapping[str, str]],
    target_vram: str | int | None = None,
    context_length: int = 4096,
    kv_quant: str = "f16",
    calibration_mode: str = "full",
    max_steps: int = 3,
    runtime_overhead_bytes: int | None = None,
) -> AllocationMask:
    """Bounded binary search over VRAM targets to find the smallest plan with ``kld <= max_kld``:
    each candidate budget is allocated by :func:`allocate_imatrix` and measured by
    ``evaluate_plan_kld``."""
    if not math.isfinite(max_kld) or max_kld <= 0.0:
        raise ActuatorRefusal(
            f"--max-kld must be a positive finite number, got {max_kld}.",
            facts={"max_kld": max_kld},
        )
    if max_steps <= 0:
        raise ActuatorRefusal(
            f"max_steps must be positive, got {max_steps}.",
            facts={"max_steps": max_steps},
        )

    byte_model = GGUFByteModel(
        inventory,
        context_length=context_length,
        kv_quant=kv_quant,
        runtime_overhead_bytes=runtime_overhead_bytes,
    )
    imatrix_names = frozenset(imatrix or {})
    quantizable, fixed = _split_fixed(inventory, preset_maps)
    tensor_by_name = {t.name: t for t in inventory.tensors}
    frontiers = _allocation_frontiers(
        inventory, byte_model, quantizable, imatrix_names=imatrix_names, weights={}
    )
    around = (
        sum(byte_model.tensor_bytes(tensor_by_name[n], q) for n, q in fixed.items())
        + byte_model.kv_cache_bytes
        + byte_model.runtime_overhead_bytes
    )
    lo = around + sum(curve[0][1] for curve in frontiers.values())
    hi = around + sum(curve[-1][1] for curve in frontiers.values())
    if target_vram is not None:
        cap = parse_vram_budget(target_vram)
        if cap < lo:
            raise _budget_infeasible_refusal(
                target_bytes=cap,
                min_bytes=lo,
                kv_bytes=byte_model.kv_cache_bytes,
                context_length=context_length,
                kv_quant=kv_quant,
                floor=_floor_label(imatrix_names),
            )
        hi = min(hi, cap)

    best_plan: AllocationMask | None = None
    lowest_kld: float | None = None
    evaluated_budgets: set[int] = set()

    def _probe(budget: int) -> tuple[AllocationMask, float]:
        nonlocal best_plan, lowest_kld
        plan = allocate_imatrix(
            inventory,
            imatrix,
            target_vram=budget,
            preset_maps=preset_maps,
            context_length=context_length,
            kv_quant=kv_quant,
            calibration_mode=calibration_mode,
            runtime_overhead_bytes=runtime_overhead_bytes,
        )
        kld = float(evaluate_plan_kld(plan))
        plan.measured_kld = kld
        evaluated_budgets.add(budget)
        if lowest_kld is None or kld < lowest_kld:
            lowest_kld = kld
        if kld <= max_kld and (
            best_plan is None
            or plan.estimated_total_vram_bytes < best_plan.estimated_total_vram_bytes
        ):
            best_plan = plan
        return plan, kld

    low_bound, high_bound = lo, hi
    for _ in range(max_steps):
        mid = (low_bound + high_bound) // 2
        if mid in evaluated_budgets:
            break
        _, kld = _probe(mid)
        if kld <= max_kld:
            high_bound = mid
        else:
            low_bound = mid + 1
        if low_bound > high_bound:
            break

    if best_plan is None and hi not in evaluated_budgets:
        _probe(hi)

    if best_plan is None:
        raise ActuatorRefusal(
            f"No mixed-precision allocation within {hi / (1024**3):.2f} GiB met --max-kld "
            f"{max_kld:.4f} (lowest measured KLD: {lowest_kld:.4f}).",
            code="kld_target_unmet",
            facts={
                "max_kld": max_kld,
                "best_kld": lowest_kld,
                "target_vram_bytes": hi,
            },
            remedies=({"set": {"max_kld": round(max(max_kld * 1.5, (lowest_kld or max_kld) * 1.1), 4)}},),
        )
    return best_plan


def save_allocation_mask(plan: AllocationMask | AllocationPlan, path: str | Path) -> Path:
    """Save an :class:`AllocationMask` (or :class:`AllocationPlan`) as a portable JSON mask
    (``actuator.allocation/v1``)."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(plan, AllocationPlan):
        if plan.allocation_mask is not None:
            data = plan.allocation_mask.as_dict()
        else:
            synth = AllocationMask(
                target_vram_bytes=int(plan.target_vram_bytes or plan.total_vram_bytes),
                context_length=int(plan.context),
                kv_quant=str(plan.kv_quant),
                estimated_kv_bytes=int(plan.kv_bytes),
                estimated_file_bytes=int(plan.total_model_bytes),
                estimated_total_vram_bytes=int(plan.total_vram_bytes),
                calibration_mode="full",
                alloc_mode=str(plan.alloc_mode or "imatrix"),
                base_quant=str(plan.base_type),
                source_sha256=None,
                tensor_types=dict(plan.tensor_overrides),
                tensor_type_overrides=dict(plan.tensor_overrides),
                role_summary={},
                selection=plan.selection,
            )
            data = synth.as_dict()
    else:
        data = plan.as_dict()
    payload = json.dumps(data, indent=2, sort_keys=True) + "\n"
    dest.write_text(payload, encoding="utf-8")
    return dest


def load_allocation_mask(
    path: str | Path, *, expected_source_sha256: str | None = None
) -> AllocationMask:
    """Load and validate an :class:`AllocationMask` from a portable JSON mask file."""
    src = Path(path)
    if not src.is_file():
        raise ActuatorRefusal(
            f"Allocation mask file does not exist: {src}.",
            facts={"path": str(src)},
        )
    try:
        data = json.loads(src.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ActuatorRefusal(
            f"Could not read allocation mask {src}: {exc}.",
            facts={"path": str(src)},
        ) from exc
    plan = AllocationMask.from_dict(data)
    if (
        expected_source_sha256 is not None
        and plan.source_sha256 is not None
        and plan.source_sha256 != expected_source_sha256
    ):
        raise ActuatorRefusal(
            f"Allocation mask {src} was built for source checkpoint {plan.source_sha256}, "
            f"which does not match this checkpoint ({expected_source_sha256}).",
            code="allocation_source_mismatch",
            facts={
                "path": str(src),
                "expected_source_sha256": expected_source_sha256,
                "mask_source_sha256": plan.source_sha256,
            },
        )
    return plan


def allocation_to_cli_flags(
    plan: AllocationMask, *, compress_regex: bool = True
) -> list[str]:
    """Emit exact ``llama-quantize --tensor-type <regex>=<TYPE>`` flags for ``plan``.

    Compresses identical per-block overrides into safe anchored patterns only when every matching
    tensor in ``plan.tensor_types`` shares that exact canonical type; otherwise falls back to
    exact anchored ``^<escaped_name>$=<TYPE>`` entries so regex over-matching cannot occur.
    """
    uniform_base = plan.base_quant.strip().lower() in _UNIFORM_BASE_QUANTS
    base_canonical = canonical_tensor_type(plan.base_quant)
    expected_canonical: dict[str, str] = {
        name: canonical_tensor_type(qtype) for name, qtype in plan.tensor_types.items()
    }
    override_canonical: dict[str, str] = {
        name: canonical_tensor_type(qtype)
        for name, qtype in plan.tensor_type_overrides.items()
        if (not uniform_base) or canonical_tensor_type(qtype) != base_canonical
    }
    if not uniform_base:
        # Guard imported masks with non-uniform base_quant so llama-quantize cannot promote
        # quantizable tensors omitted from tensor_type_overrides.
        for name, qtype in plan.tensor_types.items():
            if name in override_canonical:
                continue
            canon = canonical_tensor_type(qtype)
            if canon in ("f32", "f16", "bf16") or classify_tensor_role(name, 0) == "norm_or_fixed":
                continue
            override_canonical[name] = canon
    if not override_canonical:
        return []

    # Exact anchored fallback helper.
    def _exact_flags() -> list[str]:
        flags: list[str] = []
        for name in sorted(override_canonical):
            flags.extend(
                ["--tensor-type", f"^{re.escape(name)}$={override_canonical[name].upper()}"]
            )
        return flags

    if not compress_regex:
        return _exact_flags()

    # Group blk.<idx>.<suffix> overrides by (suffix, canonical_type).
    grouped: dict[tuple[str, str], list[tuple[int, str]]] = defaultdict(list)
    singles: list[tuple[str, str]] = []
    for name, canon in sorted(override_canonical.items()):
        m = _BLK_SPLIT_RE.match(name)
        if m is not None:
            grouped[(m.group(2), canon)].append((int(m.group(1)), name))
        else:
            singles.append((name, canon))

    rules: list[tuple[str, str]] = []
    for name, canon in singles:
        rules.append((f"^{re.escape(name)}$", canon.upper()))

    for (suffix, canon), items in sorted(grouped.items()):
        if len(items) == 1:
            _, name = items[0]
            rules.append((f"^{re.escape(name)}$", canon.upper()))
            continue
        indices = sorted(idx for idx, _ in items)
        idx_group = "|".join(str(i) for i in indices)
        pattern = rf"^blk\.(?:{idx_group})\.{re.escape(suffix)}$"
        compiled = re.compile(pattern)
        # Verify zero collision against every tensor in plan.tensor_types.
        collision = any(
            compiled.search(tname) is not None and tcanon != canon
            for tname, tcanon in expected_canonical.items()
        )
        if collision:
            for _, name in sorted(items):
                rules.append((f"^{re.escape(name)}$", canon.upper()))
        else:
            rules.append((pattern, canon.upper()))

    # Final safety verification that emitted rules reproduce every override with zero false hits.
    compiled_rules = [(re.compile(pat), typ.lower()) for pat, typ in rules]
    for name, expected in expected_canonical.items():
        matched: str | None = None
        for regex, typ in compiled_rules:
            if regex.search(name) is not None:
                matched = typ
                break
        if name in override_canonical:
            if matched != override_canonical[name]:
                return _exact_flags()
        elif matched is not None and matched != expected:
            return _exact_flags()

    flags: list[str] = []
    for pat, typ in rules:
        flags.extend(["--tensor-type", f"{pat}={typ}"])
    return flags
