"""Unified dynamic mixed-precision GGUF planner, VRAM/KV/MoE budgeting, and KLD bracket search.

Apache-2.0, pure stdlib at import time. GGUF binary header parsing, KV-cache estimation,
imatrix loading, and dry-run parsing live in :mod:`actuator.actuators._gguf_model` (backed by
:mod:`actuator.compress._gguf_io` and :mod:`actuator.runtime.llama_server`).
"""

from __future__ import annotations

import heapq
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.actuators._calibration import (
    DEFAULT_GENERAL_CALIBRATION_TEXTS,
    prepare_calibration_rows as prepare_calibration_texts,
)
from actuator.actuators._gguf_model import (
    FTYPE_TO_GGML_TYPE,
    GGML_BLOCK_SIZES,
    GGML_BLOCK_SPECS,
    GGML_TYPE_NAMES,
    KV_QUANT_BYTES,
    KV_QUANT_BYTES_PER_ELEM,
    PROTECTED_ROLES,
    GGUFByteModel,
    GGUFInventory,
    ImatrixStat,
    TensorInfo,
    TensorMeta,
    TensorRole,
    WaterFillRole,
    _BLK_LAYER_RE,
    _GIB,
    _MIB,
    _RAM_RESERVE_FLOOR_BYTES,
    _RAM_RESERVE_FRACTION,
    _meta_get,
    build_llama_server_command,
    canonical_ggml_type,
    canonical_tensor_type,
    classify_gguf_tensor,
    classify_tensor_role,
    estimate_kv_cache_bytes,
    estimate_plan_bytes,
    estimate_runtime_overhead_bytes,
    estimate_runtime_reserve_bytes,
    estimate_tensor_bytes,
    format_tensor_type_line,
    inspect_gguf_tensors,
    layout_sha256,
    measure_quant_size_dry_run,
    parse_byte_size,
    parse_dry_run_bytes,
    parse_vram_budget,
    preset_type_maps,
    read_gguf_inventory,
    read_imatrix,
    read_imatrix_importance,
    resolve_llama_fallback_type,
    safe_type_for_tensor,
    sha256_file,
    supports_mtp_flag,
    write_tensor_type_file,
)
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
    "select_by_max_kld",
    "sha256_file",
    "summarize_tier_allocation",
    "supports_mtp_flag",
    "write_tensor_type_file",
]

ALLOCATION_SCHEMA = "actuator.allocation/v1"
BASELINE_GROUP = ""
PROTECTED_FLOOR = "q4_k"
_RATE_DISTORTION_BASE = 4.0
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
IMATRIX_PRESET_ANCHORS: tuple[str, ...] = ("iq2_xs", "iq2_s", "iq2_m")
K_RUNGS: tuple[str, ...] = ("q2_k", "q3_k", "q4_k", "q5_k", "q6_k", "q8_0")
IMATRIX_RUNGS: tuple[str, ...] = ("iq2_xs", "q2_k", "iq3_s", "q4_k", "q5_k", "q6_k", "q8_0")
_NEEDS_IMATRIX: frozenset[str] = frozenset(
    {"iq3_xxs", "iq2_xxs", "iq2_xs", "iq2_s", "iq1_m", "iq1_s"}
)
_UNIFORM_BASE_QUANTS: frozenset[str] = frozenset(
    {"q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "f16", "bf16", "f32"}
)


@dataclass(frozen=True)
class DynamicTier:
    name: str
    base_type: str
    requires_imatrix: bool
    role_types: Mapping[str, str]
    edge_attn_type: str
    edge_mlp_type: str


DYNAMIC_TIERS: tuple[DynamicTier, ...] = (
    DynamicTier(
        "dynamic_q6",
        "q6_k",
        False,
        {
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
        "q8_0",
        "q8_0",
    ),
    DynamicTier(
        "dynamic_q5",
        "q5_k_m",
        False,
        {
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
        "q6_k",
        "q6_k",
    ),
    DynamicTier(
        "dynamic_q4_xl",
        "q4_k_m",
        False,
        {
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
        "q6_k",
        "q5_k",
    ),
    DynamicTier(
        "dynamic_q4",
        "q4_k_m",
        False,
        {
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
        "q6_k",
        "q5_k",
    ),
    DynamicTier(
        "dynamic_q3_xl",
        "q3_k_m",
        False,
        {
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
        "q5_k",
        "q4_k",
    ),
    DynamicTier(
        "dynamic_q3",
        "iq3_xs",
        True,
        {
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
        "q4_k",
        "q4_k",
    ),
    DynamicTier(
        "dynamic_q2_xl",
        "q2_k",
        True,
        {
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
        "q4_k",
        "q3_k",
    ),
    DynamicTier(
        "dynamic_iq2_xs",
        "iq2_xs",
        True,
        {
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
        "iq3_s",
        "iq3_s",
    ),
)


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
    kv_quant_v: str | None = None
    cpu_moe_layers: int = 0

    def as_dict(self) -> dict[str, Any]:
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
                r: dict(sorted(c.items())) for r, c in sorted(self.role_summary.items())
            },
            "measured_kld": self.measured_kld,
        }
        if self.kv_quant_v is not None:
            payload["kv_quant_v"] = str(self.kv_quant_v)
        if self.cpu_moe_layers > 0:
            payload["cpu_moe_layers"] = int(self.cpu_moe_layers)
        if self.layout_sha256 is not None:
            payload["layout_sha256"] = self.layout_sha256
        if self.selection is not None:
            payload["selection"] = json.loads(json.dumps(self.selection, sort_keys=True))
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AllocationMask:
        if not isinstance(data, Mapping):
            raise ActuatorRefusal("Allocation mask must be a JSON object.")
        schema = data.get("schema")
        if schema != ALLOCATION_SCHEMA:
            raise ActuatorRefusal(
                f"Unsupported allocation mask schema {schema!r}; expected {ALLOCATION_SCHEMA!r}.",
                facts={"schema": schema, "expected": ALLOCATION_SCHEMA},
            )
        req = (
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
        missing = [k for k in req if k not in data]
        if missing:
            raise ActuatorRefusal(
                f"Allocation mask is missing required field(s): {', '.join(missing)}.",
                facts={"missing": missing},
            )
        base_q = str(data["base_quant"]).lower()
        if base_q not in GGML_BLOCK_SPECS:
            raise ActuatorRefusal(
                f"Allocation mask names unknown base_quant {base_q!r}.",
                facts={"base_quant": base_q},
            )
        raw_t = data["tensor_types"]
        raw_o = data["tensor_type_overrides"]
        raw_r = data["role_summary"]
        if not (
            isinstance(raw_t, Mapping) and isinstance(raw_o, Mapping) and isinstance(raw_r, Mapping)
        ):
            raise ActuatorRefusal(
                (
                    "Allocation mask tensor_types, tensor_type_overrides, and role_summary "
                    "must be JSON objects."
                )
            )
        tensor_types = _validate_quant_map(raw_t, "tensor")
        overrides = _validate_quant_map(raw_o, "override")
        role_summary: dict[str, dict[str, int]] = {}
        for role, counts in raw_r.items():
            if not isinstance(counts, Mapping):
                raise ActuatorRefusal(f"Allocation mask role_summary[{role!r}] must be an object.")
            role_summary[str(role)] = {str(k).lower(): int(v) for k, v in counts.items()}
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
            base_quant=base_q,
            source_sha256=None if data.get("source_sha256") is None else str(data["source_sha256"]),
            tensor_types=tensor_types,
            tensor_type_overrides=overrides,
            role_summary=role_summary,
            measured_kld=None if data.get("measured_kld") is None else float(data["measured_kld"]),
            layout_sha256=None if data.get("layout_sha256") is None else str(data["layout_sha256"]),
            selection=None if selection is None else dict(selection),
            kv_quant_v=None if data.get("kv_quant_v") is None else str(data["kv_quant_v"]).lower(),
            cpu_moe_layers=int(data.get("cpu_moe_layers") or 0),
        )


def _validate_quant_map(raw: Mapping[Any, Any], label: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for name, qt in raw.items():
        q = str(qt).lower()
        if q not in GGML_BLOCK_SPECS:
            raise ActuatorRefusal(
                f"Allocation mask {label} {name!r} uses unknown quant type {qt!r}.",
                facts={"tensor": str(name), "quant_type": str(qt)},
            )
        out[str(name)] = q
    return out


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
    kv_quant_v: str | None = None

    def as_dict(self) -> dict[str, Any]:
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
        if self.kv_quant_v is not None:
            payload["kv_quant_v"] = self.kv_quant_v
        if self.alloc_mode is not None:
            payload["alloc_mode"] = self.alloc_mode
        if self.allocation_mask is not None and self.allocation_mask.layout_sha256 is not None:
            payload["layout_sha256"] = self.allocation_mask.layout_sha256
        sel = (
            self.selection
            if self.selection is not None
            else (self.allocation_mask.selection if self.allocation_mask is not None else None)
        )
        if sel is not None:
            payload["selection"] = dict(sel)
        return payload


@dataclass(frozen=True)
class KldTrial:
    tier_name: str
    base_type: str
    kld_mean: float
    estimated_bytes: int
    tensor_overrides: dict[str, str]


@dataclass(frozen=True)
class KldSearchResult:
    selected: KldTrial
    met_target: bool
    max_kld: float
    trials: tuple[KldTrial, ...]


def build_tier_overrides(
    tier: DynamicTier, tensors: Sequence[TensorInfo], gguf_meta: Mapping[str, Any]
) -> dict[str, str]:
    arch = gguf_meta.get("general.architecture")
    bc = _meta_get(gguf_meta, str(arch) if arch else None, "block_count")
    n_layers = (
        int(bc)
        if bc is not None
        else max(
            (int(m.group(1)) + 1 for t in tensors if (m := _BLK_LAYER_RE.match(t.name))), default=0
        )
    )
    overrides: dict[str, str] = {}
    for t in tensors:
        role = classify_gguf_tensor(t.name, n_layers, ndim=t.ndim)
        if not role.quantizable:
            continue
        wanted = tier.role_types.get(role.role, tier.role_types["other"])
        if role.edge_layer:
            if role.role in ("attn_v_or_o", "attn_qk"):
                wanted = tier.edge_attn_type
            elif role.role in ("mlp_down", "mlp_gate_up") and not role.is_routed_expert:
                wanted = tier.edge_mlp_type
        overrides[t.name] = safe_type_for_tensor(wanted, t.cols, orig_type=t.ggml_type)
    return overrides


def _split_gpu_and_moe_bytes(
    tensors: Sequence[TensorInfo],
    overrides: Mapping[str, str],
    n_layers: int,
    *,
    header_bytes: int,
    total_override_bytes: int | None = None,
) -> tuple[int, list[tuple[int, int]]]:
    layer_expert: dict[int, int] = {}
    analytical = max(0, int(header_bytes))
    for t in tensors:
        role = classify_gguf_tensor(t.name, n_layers, ndim=t.ndim)
        target = overrides.get(t.name, t.ggml_type)
        size = (
            math.ceil(t.n_elements / GGML_BLOCK_SPECS[target][0]) * GGML_BLOCK_SPECS[target][1]
            if (target in GGML_BLOCK_SPECS and t.n_elements > 0)
            else t.n_bytes
        )
        analytical += size
        if role.is_routed_expert and role.layer is not None:
            layer_expert[role.layer] = layer_expert.get(role.layer, 0) + size
    total = total_override_bytes if total_override_bytes is not None else analytical
    if total_override_bytes is not None and analytical > 0 and total_override_bytes != analytical:
        scale = total_override_bytes / analytical
        return total, [(lidx, int(round(b * scale))) for lidx, b in sorted(layer_expert.items())]
    return total, sorted(layer_expert.items())


def _resolve_cpu_moe_offload(
    total_model_bytes: int,
    moe_layer_bytes: Sequence[tuple[int, int]],
    *,
    cpu_moe: str | int | None,
    available_gpu_bytes: int,
    available_ram_bytes: int | None,
) -> tuple[int, int, int, bool]:
    if cpu_moe is None or cpu_moe == 0 or not moe_layer_bytes:
        return 0, total_model_bytes, 0, total_model_bytes <= available_gpu_bytes
    ordered = sorted(moe_layer_bytes)
    if isinstance(cpu_moe, str):
        if cpu_moe.strip().lower() != "auto":
            raise ActuatorRefusal(
                f"invalid --cpu-moe value {cpu_moe!r}; use 'auto' or a non-negative integer.",
                code="refused",
                facts={"cpu_moe": cpu_moe},
            )
        if total_model_bytes <= available_gpu_bytes:
            return 0, total_model_bytes, 0, True
        cum = 0
        for lidx, b in ordered:
            cum += b
            gpu_b = total_model_bytes - cum
            if gpu_b <= available_gpu_bytes and (
                available_ram_bytes is None or cum <= available_ram_bytes
            ):
                return lidx + 1, gpu_b, cum, True
        return ordered[-1][0] + 1, total_model_bytes - cum, cum, False
    if isinstance(cpu_moe, bool) or not isinstance(cpu_moe, int) or cpu_moe < 0:
        raise ActuatorRefusal(
            f"invalid --cpu-moe value {cpu_moe!r}; use 'auto' or a non-negative integer.",
            code="refused",
            facts={"cpu_moe": cpu_moe},
        )
    off_layers = [(lidx, b) for lidx, b in ordered if lidx < cpu_moe]
    off = sum(b for _, b in off_layers)
    gpu_b = total_model_bytes - off
    return (
        (off_layers[-1][0] + 1 if off_layers else 0),
        gpu_b,
        off,
        (
            gpu_b <= available_gpu_bytes
            and (available_ram_bytes is None or off <= available_ram_bytes)
        ),
    )


def _split_fixed(
    inventory: GGUFInventory, preset_maps: Mapping[str, Mapping[str, str]]
) -> tuple[frozenset[str], dict[str, str]]:
    if not preset_maps:
        raise ActuatorRefusal("A mixed-precision allocation needs llama.cpp's preset listings.")
    quantizable = set()
    fixed = {}
    for t in inventory.tensors:
        listed = [m.get(t.name) for m in preset_maps.values()]
        if any(q is None for q in listed):
            raise ActuatorRefusal(
                f"llama.cpp's preset listings do not name tensor {t.name!r}.",
                facts={"tensor": t.name},
            )
        if any(GGML_BLOCK_SPECS[str(q)][0] > 1 for q in listed):
            quantizable.add(t.name)
        else:
            fixed[t.name] = str(listed[0])
    return frozenset(quantizable), fixed


def _bits_per_weight(ncols: int, quant_type: str) -> float:
    blk, nbytes = GGML_BLOCK_SPECS[resolve_llama_fallback_type(ncols, quant_type)]
    return nbytes * 8.0 / blk


def _frontier(
    byte_model: GGUFByteModel, tensor: TensorMeta, rungs: Sequence[str], weight: float
) -> list[tuple[str, int, float]]:
    pts: dict[int, tuple[str, float]] = {}
    ncols = int(tensor.dims[0])
    for rung in rungs:
        q = resolve_llama_fallback_type(ncols, rung)
        nb = byte_model.tensor_bytes(tensor, q)
        err = weight * tensor.n_elements * _RATE_DISTORTION_BASE ** (-_bits_per_weight(ncols, q))
        if nb not in pts or err < pts[nb][1]:
            pts[nb] = (q, err)
    hull: list[tuple[int, str, float]] = []
    for nb, (q, err) in sorted(pts.items()):
        if hull and err >= hull[-1][2]:
            continue
        while len(hull) >= 2 and (hull[-2][2] - hull[-1][2]) * (nb - hull[-1][0]) <= (
            hull[-1][2] - err
        ) * (hull[-1][0] - hull[-2][0]):
            hull.pop()
        hull.append((nb, q, err))
    return [(q, nb, err) for nb, q, err in hull]


def _water_fill(
    frontiers: Mapping[str, Sequence[tuple[str, int, float]]],
    budget_bytes: int,
    priority: Mapping[str, float] | None = None,
) -> dict[str, str] | None:
    chosen = {name: 0 for name in frontiers}
    spent = sum(c[0][1] for c in frontiers.values())
    if spent > budget_bytes:
        return None
    heap: list[tuple[float, float, str, int]] = []
    rank = priority or {}

    def push(name: str, idx: int) -> None:
        c = frontiers[name]
        if idx + 1 < len(c):
            gain = (c[idx][2] - c[idx + 1][2]) / (c[idx + 1][1] - c[idx][1])
            heapq.heappush(heap, (-float(f"{gain:.9g}"), -rank.get(name, 0.0), name, idx))

    for name in sorted(frontiers):
        push(name, 0)
    while heap:
        _, _, name, idx = heapq.heappop(heap)
        cost = frontiers[name][idx + 1][1] - frontiers[name][idx][1]
        if spent + cost > budget_bytes:
            continue
        spent += cost
        chosen[name] = idx + 1
        push(name, idx + 1)
    return {name: frontiers[name][idx][0] for name, idx in chosen.items()}


def _build_plan(
    inventory: GGUFInventory,
    byte_model: GGUFByteModel,
    tensor_types: dict[str, str],
    *,
    target_vram_bytes: int,
    calibration_mode: str,
    alloc_mode: str,
    quantizable: frozenset[str] | None = None,
    measured_kld: float | None = None,
) -> AllocationMask:
    role_counts: dict[str, Counter[str]] = defaultdict(Counter)
    overrides: dict[str, str] = {}
    base_q = "q8_0"
    for t in inventory.tensors:
        q = tensor_types[t.name]
        role_counts[byte_model.role_of(t.name)][q] += 1
        is_q = (
            (t.name in quantizable)
            if quantizable is not None
            else (byte_model.role_of(t.name) != "norm_or_fixed" and len(t.dims) > 1)
        )
        if is_q and canonical_tensor_type(q) != base_q:
            overrides[t.name] = q
    return AllocationMask(
        target_vram_bytes=target_vram_bytes,
        context_length=byte_model.context_length,
        kv_quant=byte_model.kv_quant,
        kv_quant_v=byte_model.kv_quant_v,
        estimated_kv_bytes=byte_model.kv_cache_bytes,
        estimated_file_bytes=byte_model.estimate_file_bytes(tensor_types, default_type=base_q),
        estimated_total_vram_bytes=byte_model.estimate_total_vram_bytes(
            tensor_types, default_type=base_q
        ),
        calibration_mode=calibration_mode,
        alloc_mode=alloc_mode,
        base_quant=base_q,
        source_sha256=inventory.source_sha256,
        tensor_types=dict(tensor_types),
        tensor_type_overrides=overrides,
        role_summary={r: dict(c) for r, c in role_counts.items()},
        measured_kld=measured_kld,
        layout_sha256=layout_sha256(inventory),
    )


def _water_fill_with_cpu_moe(
    inventory: GGUFInventory,
    frontiers: Mapping[str, list[tuple[str, int, float]]],
    by_name: Mapping[str, TensorMeta],
    priority: Mapping[str, float],
    *,
    gpu_budget: int,
    cpu_moe: str | int | None,
    avail_ram: int | None,
) -> tuple[dict[str, str] | None, int, set[str]]:
    if (
        isinstance(cpu_moe, bool)
        or (isinstance(cpu_moe, int) and cpu_moe < 0)
        or (isinstance(cpu_moe, str) and cpu_moe.strip().lower() != "auto")
    ):
        raise ActuatorRefusal(
            f"invalid --cpu-moe value {cpu_moe!r}; use 'auto' or a non-negative integer.",
            code="refused",
            facts={"cpu_moe": cpu_moe},
        )
    moe_by_layer: dict[int, list[str]] = defaultdict(list)
    for t in inventory.tensors:
        if t.name in frontiers:
            role = classify_gguf_tensor(t.name, inventory.n_layers, ndim=len(t.dims))
            if role.is_routed_expert and role.layer is not None:
                moe_by_layer[role.layer].append(t.name)
    if cpu_moe in (None, 0) or not moe_by_layer:
        return _water_fill(frontiers, gpu_budget, priority), 0, set()
    min_layers = [
        (lidx, sum(frontiers[n][0][1] for n in names))
        for lidx, names in sorted(moe_by_layer.items())
    ]
    off_n, _, _, min_fits = _resolve_cpu_moe_offload(
        sum(c[0][1] for c in frontiers.values()),
        min_layers,
        cpu_moe=cpu_moe,
        available_gpu_bytes=gpu_budget,
        available_ram_bytes=avail_ram,
    )
    if not min_fits:
        return None, off_n, set()
    if off_n == 0:
        return _water_fill(frontiers, gpu_budget, priority), 0, set()
    off_names = {n for lidx, _ in min_layers if lidx < off_n for n in moe_by_layer[lidx]}
    gpu_chosen = _water_fill(
        {n: f for n, f in frontiers.items() if n not in off_names}, gpu_budget, priority
    )
    if gpu_chosen is None:
        return None, off_n, off_names
    cpu_f = {n: f for n, f in frontiers.items() if n in off_names}
    cpu_min = sum(f[0][1] for f in cpu_f.values())
    cpu_max = sum(f[-1][1] for f in cpu_f.values())
    cpu_budget = (
        min(int(avail_ram), cpu_max)
        if avail_ram is not None
        else sum(
            next(
                (nb for q, nb, _ in f if _bits_per_weight(int(by_name[n].dims[0]), q) >= 4.5),
                f[-1][1],
            )
            for n, f in cpu_f.items()
        )
    )
    cpu_chosen = _water_fill(cpu_f, max(cpu_min, cpu_budget), priority)
    return (
        ({**gpu_chosen, **cpu_chosen}, off_n, off_names)
        if cpu_chosen is not None
        else (None, off_n, off_names)
    )


def _allocate(
    inventory: GGUFInventory,
    *,
    target_vram: str | int,
    preset_maps: Mapping[str, Mapping[str, str]],
    imatrix_names: frozenset[str],
    weights: Mapping[str, float],
    cfg: Mapping[str, Any],
) -> AllocationMask:
    context_length = int(cfg["context_length"])
    kv_quant = str(cfg["kv_quant"])
    kv_quant_v = cfg.get("kv_quant_v")
    calibration_mode = str(cfg["calibration_mode"])
    alloc_mode = str(cfg["alloc_mode"])
    runtime_overhead_bytes = cfg.get("runtime_overhead_bytes")
    cpu_moe = cfg.get("cpu_moe")
    avail_ram = cfg.get("available_ram_bytes")
    target_b = parse_byte_size(target_vram)
    bm = GGUFByteModel(
        inventory,
        context_length=context_length,
        kv_quant=kv_quant,
        kv_quant_v=kv_quant_v,
        runtime_overhead_bytes=runtime_overhead_bytes,
    )
    quantizable, fixed = _split_fixed(inventory, preset_maps)
    by_name = {t.name: t for t in inventory.tensors}
    fixed_b = sum(bm.tensor_bytes(by_name[n], q) for n, q in fixed.items())
    frontiers: dict[str, list[tuple[str, int, float]]] = {}
    for t in inventory.tensors:
        if t.name not in quantizable:
            continue
        rungs = IMATRIX_RUNGS if t.name in imatrix_names else K_RUNGS
        if bm.role_of(t.name) in PROTECTED_ROLES:
            rungs = rungs[rungs.index(PROTECTED_FLOOR) :]
        frontiers[t.name] = _frontier(bm, t, rungs, max(float(weights.get(t.name, 1.0)), 1e-30))
    budget = target_b - bm.kv_cache_bytes - bm.runtime_overhead_bytes - fixed_b
    priority = {
        n: sum(_bits_per_weight(int(by_name[n].dims[0]), str(tm[n])) for tm in preset_maps.values())
        for n in frontiers
    }
    chosen, off_n, off_names = _water_fill_with_cpu_moe(
        inventory,
        frontiers,
        by_name,
        priority,
        gpu_budget=budget,
        cpu_moe=cpu_moe,
        avail_ram=avail_ram,
    )
    if chosen is None:
        min_b = (
            fixed_b
            + sum(c[0][1] for c in frontiers.values())
            + bm.kv_cache_bytes
            + bm.runtime_overhead_bytes
        )
        hints = (
            (["--context 2048"] if context_length > 2048 else [])
            + (["--kv-quant q8_0"] if kv_quant.lower() in ("f16", "bf16", "f32") else [])
            + ["a smaller base model"]
        )
        rems = (
            ([{"set": {"context": 2048}}] if context_length > 2048 else [])
            + (
                [{"set": {"kv_quant": "q8_0"}}]
                if kv_quant.lower() in ("f16", "bf16", "f32")
                else []
            )
            + [{"choose": "model"}]
        )
        raise ActuatorRefusal(
            (
                f"Target VRAM budget ({target_b / _GIB:.2f} GiB) is infeasible: needs at "
                f"least {min_b / _GIB:.2f} GiB (incl. {bm.kv_cache_bytes / _GIB:.2f} GiB KV). "
                f"Try {', '.join(hints)}."
            ),
            code="budget_infeasible",
            facts={
                "target_bytes": target_b,
                "min_bytes": min_b,
                "kv_bytes": bm.kv_cache_bytes,
                "context": context_length,
                "kv_quant": kv_quant,
            },
            remedies=rems,
        )
    mask = _build_plan(
        inventory,
        bm,
        {**fixed, **chosen},
        target_vram_bytes=target_b,
        calibration_mode=calibration_mode,
        alloc_mode=alloc_mode,
        quantizable=quantizable,
    )
    if off_n > 0:
        mask.cpu_moe_layers = off_n
        gpu_w = fixed_b + sum(
            bm.tensor_bytes(by_name[n], chosen[n]) for n in chosen if n not in off_names
        )
        mask.estimated_total_vram_bytes = gpu_w + bm.kv_cache_bytes + bm.runtime_overhead_bytes
    return mask


def anchor_plan(
    inventory: GGUFInventory,
    *,
    target_vram: str | int,
    preset_maps: Mapping[str, Mapping[str, str]],
    imatrix: Mapping[str, ImatrixStat] | None = None,
    context_length: int = 4096,
    kv_quant: str = "f16",
    kv_quant_v: str | None = None,
    calibration_mode: str = "full",
    alloc_mode: str = "imatrix",
    runtime_overhead_bytes: int | None = None,
) -> tuple[str, AllocationMask] | None:
    target_b = parse_byte_size(target_vram)
    bm = GGUFByteModel(
        inventory,
        context_length=context_length,
        kv_quant=kv_quant,
        kv_quant_v=kv_quant_v,
        runtime_overhead_bytes=runtime_overhead_bytes,
    )
    quantizable, _ = _split_fixed(inventory, preset_maps)
    covered = frozenset(imatrix or {})
    exempt = {"token_embd.weight", "per_layer_token_embd.weight", "output.weight"}
    best: tuple[int, str] | None = None
    for preset, tmap in preset_maps.items():
        if any(
            q in _NEEDS_IMATRIX and n not in covered and n not in exempt for n, q in tmap.items()
        ):
            continue
        vram = bm.estimate_total_vram_bytes(tmap)
        if vram <= target_b and (best is None or vram > best[0]):
            best = (vram, preset)
    if best is None:
        return None
    preset = best[1]
    return preset, _build_plan(
        inventory,
        bm,
        dict(preset_maps[preset]),
        target_vram_bytes=target_b,
        calibration_mode=calibration_mode,
        alloc_mode=alloc_mode,
        quantizable=quantizable,
    )


_ALLOC_OPTS = frozenset(
    {
        "context_length",
        "kv_quant",
        "kv_quant_v",
        "calibration_mode",
        "runtime_overhead_bytes",
        "cpu_moe",
        "available_ram_bytes",
    }
)
_KL_ALLOC_OPTS = _ALLOC_OPTS | frozenset({"imatrix"})


def allocate_imatrix(
    inventory: GGUFInventory,
    imatrix: Mapping[str, ImatrixStat] | None = None,
    *,
    target_vram: str | int,
    preset_maps: Mapping[str, Mapping[str, str]],
    **options: Any,
) -> AllocationMask:
    bad = sorted(set(options) - _ALLOC_OPTS)
    if bad:
        raise TypeError(f"allocate_imatrix() got unexpected keyword argument(s): {', '.join(bad)}")
    return _allocate(
        inventory,
        target_vram=target_vram,
        preset_maps=preset_maps,
        imatrix_names=frozenset(imatrix or {}),
        weights={},
        cfg={
            "context_length": int(options.get("context_length", 4096)),
            "kv_quant": str(options.get("kv_quant", "f16")),
            "kv_quant_v": options.get("kv_quant_v"),
            "calibration_mode": str(options.get("calibration_mode", "full")),
            "alloc_mode": "imatrix",
            "runtime_overhead_bytes": options.get("runtime_overhead_bytes"),
            "cpu_moe": options.get("cpu_moe"),
            "available_ram_bytes": options.get("available_ram_bytes"),
        },
    )


def allocate_kl_surrogate(
    inventory: GGUFInventory,
    solo_kl: Mapping[tuple[str, str], float],
    *,
    target_vram: str | int,
    preset_maps: Mapping[str, Mapping[str, str]],
    tensor_groups: Mapping[str, Sequence[str]],
    **options: Any,
) -> AllocationMask:
    bad = sorted(set(options) - _KL_ALLOC_OPTS)
    if bad:
        raise TypeError(
            f"allocate_kl_surrogate() got unexpected keyword argument(s): {', '.join(bad)}"
        )
    norm = {(str(g), str(t).lower()): float(v) for (g, t), v in solo_kl.items()}
    baseline = min((v for (g, _), v in norm.items() if g == BASELINE_GROUP), default=0.0)
    by_name = {t.name: t for t in inventory.tensors}
    scales: dict[str, float] = {}
    for gid, names in tensor_groups.items():
        members = [by_name[n] for n in names if n in by_name]
        sxx = sxy = 0.0
        for (g, tier), val in norm.items():
            if g != str(gid) or tier not in GGML_BLOCK_SPECS or not members:
                continue
            x = sum(
                m.n_elements * _RATE_DISTORTION_BASE ** (-_bits_per_weight(int(m.dims[0]), tier))
                for m in members
                if m.dims
            )
            y = max(val - baseline, 0.0)
            sxx = sxx + x * x
            sxy = sxy + x * y
        if sxx > 0.0:
            scales[str(gid)] = max(sxy / sxx, 0.0)
    pos = sorted(v for v in scales.values() if v > 0.0)
    if not pos:
        raise ActuatorRefusal(
            "The measured KL shifts give no group a positive sensitivity.",
            facts={"groups": len(tensor_groups), "baseline_kl": baseline},
        )
    med = pos[len(pos) // 2]
    weights = {n: scales.get(str(gid), med) for gid, names in tensor_groups.items() for n in names}
    for t in inventory.tensors:
        weights.setdefault(t.name, med)
    return _allocate(
        inventory,
        target_vram=target_vram,
        preset_maps=preset_maps,
        imatrix_names=frozenset(options.get("imatrix") or {}),
        weights=weights,
        cfg={
            "context_length": int(options.get("context_length", 4096)),
            "kv_quant": str(options.get("kv_quant", "f16")),
            "kv_quant_v": options.get("kv_quant_v"),
            "calibration_mode": str(options.get("calibration_mode", "full")),
            "alloc_mode": "kl-surrogate",
            "runtime_overhead_bytes": options.get("runtime_overhead_bytes"),
            "cpu_moe": options.get("cpu_moe"),
            "available_ram_bytes": options.get("available_ram_bytes"),
        },
    )


_SOLO_KL_OPTS = frozenset(
    {
        "probe_scorer",
        "base_gguf",
        "calibration_file",
        "imatrix_path",
        "tools_dir",
        "base_quant",
        "context_length",
        "chunks",
        "work_dir",
    }
)


def measure_solo_group_kls(
    inventory: GGUFInventory,
    groups: Mapping[str, Sequence[str]],
    tiers: Sequence[str],
    **options: Any,
) -> dict[tuple[str, str], float]:
    bad = sorted(set(options) - _SOLO_KL_OPTS)
    if bad:
        raise TypeError(
            f"measure_solo_group_kls() got unexpected keyword argument(s): {', '.join(bad)}"
        )
    base_q = str(options.get("base_quant", "q8_0")).strip().lower()
    if base_q not in GGML_BLOCK_SPECS:
        raise ActuatorRefusal(f"Unknown base_quant {base_q!r}.", facts={"base_quant": base_q})
    tier_list = [str(t).strip().lower() for t in tiers]
    for t in tier_list:
        if t not in GGML_BLOCK_SPECS:
            raise ActuatorRefusal(f"Unknown quant tier {t!r}.", facts={"tier": t})
    base_map = {
        t.name: (
            t.ggml_type
            if (
                len(t.dims) <= 1
                or classify_tensor_role(t.name, inventory.n_layers) == "norm_or_fixed"
            )
            else base_q
        )
        for t in inventory.tensors
    }
    probes: list[tuple[str, str, Sequence[str]]] = [
        (BASELINE_GROUP, base_q, ()),
        *((str(g), t, m) for g, m in groups.items() for t in tier_list),
    ]
    scorer = options.get("probe_scorer")
    if scorer is not None:
        return {
            (g, t): float(scorer({**base_map, **{n: t for n in m if n in base_map}}))
            for g, t, m in probes
        }
    base_gguf = options.get("base_gguf")
    cal_file = options.get("calibration_file")
    if base_gguf is None or cal_file is None:
        raise ActuatorRefusal(
            (
                "measure_solo_group_kls requires either probe_scorer or both base_gguf and "
                "calibration_file."
            )
        )
    from actuator.actuators._gguf_tools import locate_tools

    base_p = Path(base_gguf).absolute()
    cal_p = Path(cal_file).absolute()
    if not base_p.is_file() or not cal_p.is_file():
        raise ActuatorRefusal(f"Missing base_gguf or calibration_file ({base_p}, {cal_p}).")
    exe = ".exe" if os.name == "nt" else ""
    root = (
        Path(options["tools_dir"]).absolute()
        if options.get("tools_dir") is not None
        else locate_tools(need_quantize=True, need_perplexity=True).absolute()
    )
    q_bin = root / "bin" / f"llama-quantize{exe}"
    p_bin = root / "bin" / f"llama-perplexity{exe}"
    if not (q_bin.is_file() and p_bin.is_file()):
        raise ActuatorRefusal(
            f"llama-quantize and llama-perplexity are required under {root / 'bin'}.",
            code="export_tools_missing",
            facts={"tool": "llama.cpp", "path": str(root / "bin")},
        )
    kld_re = re.compile(r"Mean\s+KLD:\s*(-?[\d.]+)")
    ctx = int(options.get("context_length", 512))
    chunks = int(options.get("chunks", 4))
    imat = options.get("imatrix_path")
    wdir = options.get("work_dir")
    results: dict[tuple[str, str], float] = {}
    with tempfile.TemporaryDirectory(
        prefix=".actuator-kl-probe-", dir=None if wdir is None else str(wdir)
    ) as work:
        wd = Path(work)
        cwd = wd / "run"
        cwd.mkdir()
        logits_f = wd / "base.kld"
        done = subprocess.run(
            [
                str(p_bin),
                "-m",
                str(base_p),
                "-f",
                str(cal_p),
                "-c",
                str(ctx),
                *(["--chunks", str(chunks)] if chunks > 0 else []),
                "--kl-divergence-base",
                str(logits_f),
            ],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
            cwd=cwd,
        )
        if done.returncode != 0 or not logits_f.is_file() or logits_f.stat().st_size <= 12:
            raise ActuatorRefusal(
                f"llama-perplexity failed while saving reference logits (exit {done.returncode})."
            )
        im_flags = ["--imatrix", str(Path(imat).absolute())] if imat is not None else []
        for idx, (gid, tier, members) in enumerate(probes, 1):
            pg = wd / f"probe-{idx}.gguf"
            canon = canonical_tensor_type(tier).upper()
            ov = [x for n in members for x in ("--tensor-type", f"^{re.escape(n)}$={canon}")]
            qd = subprocess.run(
                [str(q_bin), *im_flags, *ov, str(base_p), str(pg), base_q.upper()],
                capture_output=True,
                text=True,
                errors="replace",
                check=False,
                cwd=cwd,
            )
            if (qd).returncode != 0:
                raise ActuatorRefusal(
                    f"llama-quantize failed probing {gid!r}@{tier!r} (exit {qd.returncode})."
                )
            pd = subprocess.run(
                [
                    str(p_bin),
                    "-m",
                    str(pg),
                    "--kl-divergence-base",
                    str(logits_f),
                    "--kl-divergence",
                ],
                capture_output=True,
                text=True,
                errors="replace",
                check=False,
                cwd=cwd,
            )
            pg.unlink(missing_ok=True)
            if pd.returncode != 0 or (m := kld_re.search(f"{pd.stdout}\n{pd.stderr}")) is None:
                raise ActuatorRefusal(
                    f"llama-perplexity failed scoring {gid!r}@{tier!r} (exit {pd.returncode})."
                )
            results[(gid, tier)] = float(m.group(1))
    return results


_SUMMARY_OPTS = frozenset(
    {
        "target_vram",
        "context",
        "kv_quant",
        "kv_quant_v",
        "cpu_moe",
        "system_ram_bytes",
        "runtime_reserve_bytes",
        "header_bytes",
        "actual_total_bytes",
        "model_filename",
    }
)


def summarize_tier_allocation(
    gguf_meta: Mapping[str, Any],
    tensors: Sequence[TensorInfo],
    *,
    tier_name: str,
    base_type: str,
    tensor_overrides: Mapping[str, str],
    **options: Any,
) -> AllocationPlan:
    """Compute an exact :class:`AllocationPlan` enforcing VRAM, KV (incl. ``kv_quant_v``), and MoE RAM limits."""
    bad = sorted(set(options) - _SUMMARY_OPTS)
    if bad:
        raise TypeError(
            f"summarize_tier_allocation() got unexpected keyword argument(s): {', '.join(bad)}"
        )
    target_vram = options.get("target_vram")
    ctx = int(options.get("context", 4096))
    kv_q = str(options.get("kv_quant", "f16"))
    kv_qv = options.get("kv_quant_v")
    cpu_moe = options.get("cpu_moe")
    sys_ram = options.get("system_ram_bytes")
    target_b = parse_byte_size(target_vram) if target_vram is not None else None
    kv_b = estimate_kv_cache_bytes(gguf_meta, context=ctx, kv_quant=kv_q, kv_quant_v=kv_qv)
    res_b = (
        int(options["runtime_reserve_bytes"])
        if options.get("runtime_reserve_bytes") is not None
        else estimate_runtime_reserve_bytes(target_b or 0)
    )
    avail_gpu = (target_b - kv_b - res_b) if target_b is not None else sys.maxsize
    avail_ram = (
        max(0, int(sys_ram) - max(_RAM_RESERVE_FLOOR_BYTES, int(sys_ram * _RAM_RESERVE_FRACTION)))
        if sys_ram is not None
        else None
    )
    arch = gguf_meta.get("general.architecture")
    bc = _meta_get(gguf_meta, str(arch) if arch else None, "block_count")
    total_b, moe_layers = _split_gpu_and_moe_bytes(
        tensors,
        tensor_overrides,
        int(bc) if bc is not None else 0,
        header_bytes=int(options.get("header_bytes", 0)),
        total_override_bytes=options.get("actual_total_bytes"),
    )
    off_n, gpu_b, off_b, fits = _resolve_cpu_moe_offload(
        total_b,
        moe_layers,
        cpu_moe=cpu_moe,
        available_gpu_bytes=avail_gpu,
        available_ram_bytes=avail_ram,
    )
    total_vram = gpu_b + kv_b + res_b
    if not fits:
        gpu_ex = target_b is not None and gpu_b > avail_gpu
        ram_ex = avail_ram is not None and off_b > avail_ram
        reasons = (
            [
                (
                    f"needs {total_vram / _GIB:.2f} GiB total VRAM, exceeding --target-vram "
                    f"{target_b / _GIB:.2f} GiB"
                )
            ]
            if gpu_ex and target_b is not None
            else []
        ) + (
            [f"offloaded MoE experts need {off_b / _GIB:.2f} GiB RAM > {avail_ram / _GIB:.2f} GiB"]
            if ram_ex and avail_ram is not None
            else []
        )
        raise ActuatorRefusal(
            (
                f"selected dynamic tier {tier_name!r} ({base_type}) cannot fit: "
                f"{'; and '.join(reasons) or 'exceeds memory budget'}. Lower --context, "
                "quantize KV cache (--kv-quant q8_0), adjust --cpu-moe, or relax --max-kld. "
                "Nothing was exported."
            ),
            code="budget_infeasible",
            facts={
                "tier_name": tier_name,
                "base_type": base_type,
                "total_model_bytes": total_b,
                "gpu_weight_bytes": gpu_b,
                "total_vram_bytes": total_vram,
                "target_vram_bytes": target_b,
                "cpu_offload_bytes": off_b,
                "available_ram_bytes": avail_ram,
                "gpu_exceeded": gpu_ex,
                "ram_exceeded": ram_ex,
            },
        )
    cmd = build_llama_server_command(
        options.get("model_filename", "model.gguf"),
        context=ctx,
        kv_quant=kv_q,
        kv_quant_v=kv_qv,
        cpu_moe_layers=off_n,
    )
    return AllocationPlan(
        tier_name=tier_name,
        base_type=base_type,
        tensor_overrides=dict(tensor_overrides),
        total_model_bytes=total_b,
        gpu_weight_bytes=gpu_b,
        cpu_offload_bytes=off_b,
        kv_bytes=kv_b,
        runtime_reserve_bytes=res_b,
        total_vram_bytes=total_vram,
        target_vram_bytes=target_b,
        context=ctx,
        kv_quant=kv_q.strip().lower(),
        kv_quant_v=kv_qv.strip().lower() if kv_qv else None,
        cpu_moe_layers=off_n,
        ram_budget_bytes=sys_ram,
        measured_by_dry_run=options.get("actual_total_bytes") is not None,
        llama_server_command=cmd,
    )


def _try_water_fill_plan(
    base_file: Path,
    tensors: Sequence[TensorInfo],
    n_layers: int,
    *,
    target_b: int,
    kv_b: int,
    res_b: int,
    avail_gpu: int,
    avail_ram: int | None,
    opts: Mapping[str, Any],
) -> AllocationPlan | None:
    ctx = int(opts.get("context", 4096))
    kv_q = str(opts.get("kv_quant", "f16"))
    kv_qv = opts.get("kv_quant_v")
    q_bin = opts.get("quantize_bin")
    imat_p = opts.get("imatrix_path")
    cpu_moe = opts.get("cpu_moe")
    mode_norm = str(opts.get("alloc_mode", "imatrix")).strip().lower()
    cal_mode = str(opts.get("calibration_mode", "full"))
    inv = read_gguf_inventory(base_file, compute_sha256=False)
    imat_stats = (
        read_imatrix_importance(imat_p) if (imat_p is not None and Path(imat_p).is_file()) else None
    )
    eff_presets = opts.get("preset_maps")
    if eff_presets is None and q_bin is not None:
        eff_presets = preset_type_maps(
            base_file,
            (*PRESET_ANCHORS, *(IMATRIX_PRESET_ANCHORS if imat_stats else ())),
            quantize_bin=q_bin,
            imatrix_path=imat_p,
            inventory=inv,
        )
    if eff_presets is None:
        return None
    wf_budget = target_b
    wf_ram = avail_ram
    for _ in range(2):
        common_wf = {
            "context_length": ctx,
            "kv_quant": kv_q,
            "kv_quant_v": kv_qv,
            "calibration_mode": cal_mode,
            "runtime_overhead_bytes": res_b,
            "cpu_moe": cpu_moe,
            "available_ram_bytes": wf_ram,
        }
        if (
            mode_norm == "kl-surrogate"
            and opts.get("solo_kl") is not None
            and opts.get("tensor_groups") is not None
        ):
            mask = allocate_kl_surrogate(
                inv,
                opts["solo_kl"],
                target_vram=wf_budget,
                preset_maps=eff_presets,
                tensor_groups=opts["tensor_groups"],
                imatrix=imat_stats,
                **common_wf,
            )
        else:
            mask = allocate_imatrix(
                inv, imat_stats, target_vram=wf_budget, preset_maps=eff_presets, **common_wf
            )
        wf_ov = {n: canonical_tensor_type(q) for n, q in mask.tensor_type_overrides.items()}
        wf_full = {n: canonical_tensor_type(q) for n, q in mask.tensor_types.items()}
        measured = False
        final_total = mask.estimated_file_bytes
        if q_bin is not None:
            with tempfile.TemporaryDirectory(prefix=".actuator-dryrun-") as tmp:
                final_total = measure_quant_size_dry_run(
                    q_bin,
                    base_file,
                    mask.base_quant,
                    tensor_type_file=write_tensor_type_file(wf_ov, Path(tmp) / "tensor_types.txt"),
                    imatrix_path=imat_p,
                )
            measured = True
        final_total, moe_layers = _split_gpu_and_moe_bytes(
            tensors,
            wf_full,
            n_layers,
            header_bytes=int(opts.get("header_bytes", 0)),
            total_override_bytes=final_total,
        )
        off_n, gpu_b, off_b, fits = _resolve_cpu_moe_offload(
            final_total,
            moe_layers,
            cpu_moe=cpu_moe,
            available_gpu_bytes=avail_gpu,
            available_ram_bytes=avail_ram,
        )
        if fits:
            mask.cpu_moe_layers = off_n
            return AllocationPlan(
                tier_name=f"water_fill_{mask.alloc_mode}",
                base_type=mask.base_quant,
                tensor_overrides=wf_ov,
                total_model_bytes=final_total,
                gpu_weight_bytes=gpu_b,
                cpu_offload_bytes=off_b,
                kv_bytes=kv_b,
                runtime_reserve_bytes=res_b,
                total_vram_bytes=gpu_b + kv_b + res_b,
                target_vram_bytes=target_b,
                context=ctx,
                kv_quant=kv_q.strip().lower(),
                kv_quant_v=kv_qv.strip().lower() if kv_qv else None,
                cpu_moe_layers=off_n,
                ram_budget_bytes=opts.get("system_ram_bytes"),
                measured_by_dry_run=measured,
                llama_server_command=build_llama_server_command(
                    opts.get("model_filename", "model.gguf"),
                    context=ctx,
                    kv_quant=kv_q,
                    kv_quant_v=kv_qv,
                    cpu_moe_layers=off_n,
                ),
                alloc_mode=mask.alloc_mode,
                allocation_mask=mask,
                selection=mask.selection,
            )
        gpu_over = gpu_b - avail_gpu
        ram_over = (off_b - avail_ram) if avail_ram is not None else 0
        step_pad = min(4 * _MIB, max(gpu_over, ram_over, 64 * 1024))
        if (
            (gpu_over <= 0 and ram_over <= 0)
            or (gpu_over > 0 and wf_budget - gpu_over - step_pad <= 0)
            or (ram_over > 0 and wf_ram is not None and wf_ram - ram_over - step_pad <= 0)
        ):
            break
        if gpu_over > 0:
            wf_budget -= gpu_over + step_pad
        if ram_over > 0 and wf_ram is not None:
            wf_ram -= ram_over + step_pad
    return None


_PLAN_OPTS = frozenset(
    {
        "context",
        "kv_quant",
        "kv_quant_v",
        "cpu_moe",
        "has_imatrix",
        "system_ram_bytes",
        "runtime_reserve_bytes",
        "header_bytes",
        "quantize_bin",
        "base_gguf",
        "imatrix_path",
        "model_filename",
        "tiers",
        "alloc_mode",
        "calibration_mode",
        "preset_maps",
        "solo_kl",
        "tensor_groups",
    }
)


def plan_dynamic_allocation(
    gguf_meta: Mapping[str, Any],
    tensors: Sequence[TensorInfo],
    *,
    target_vram: str | int,
    **options: Any,
) -> AllocationPlan:
    """Unified Dynamic GGUF planner: convex water-filling with ``cpu_moe`` & ``kv_quant_v``, falling back to tier ladder."""
    bad = sorted(set(options) - _PLAN_OPTS)
    if bad:
        raise TypeError(
            f"plan_dynamic_allocation() got unexpected keyword argument(s): {', '.join(bad)}"
        )
    ctx = int(options.get("context", 4096))
    kv_q = str(options.get("kv_quant", "f16"))
    kv_qv = options.get("kv_quant_v")
    cpu_moe = options.get("cpu_moe")
    has_imat = bool(options.get("has_imatrix", True))
    sys_ram = options.get("system_ram_bytes")
    target_b = parse_byte_size(target_vram)
    kv_b = estimate_kv_cache_bytes(gguf_meta, context=ctx, kv_quant=kv_q, kv_quant_v=kv_qv)
    res_b = (
        int(options["runtime_reserve_bytes"])
        if options.get("runtime_reserve_bytes") is not None
        else estimate_runtime_reserve_bytes(target_b)
    )
    avail_gpu = target_b - kv_b - res_b
    avail_ram = (
        max(0, int(sys_ram) - max(_RAM_RESERVE_FLOOR_BYTES, int(sys_ram * _RAM_RESERVE_FRACTION)))
        if sys_ram is not None
        else None
    )
    arch = gguf_meta.get("general.architecture")
    bc = _meta_get(gguf_meta, str(arch) if arch else None, "block_count")
    n_layers = int(bc) if bc is not None else 0
    is_moe = any(
        classify_gguf_tensor(t.name, n_layers, ndim=t.ndim).is_routed_expert for t in tensors
    )

    base_file = Path(options["base_gguf"]) if options.get("base_gguf") is not None else None
    if (
        base_file is not None
        and base_file.is_file()
        and (options.get("preset_maps") is not None or options.get("quantize_bin") is not None)
        and (
            has_imat
            or options.get("imatrix_path") is not None
            or str(options.get("alloc_mode", "imatrix")).strip().lower() == "kl-surrogate"
        )
    ):
        try:
            wf = _try_water_fill_plan(
                base_file,
                tensors,
                n_layers,
                target_b=target_b,
                kv_b=kv_b,
                res_b=res_b,
                avail_gpu=avail_gpu,
                avail_ram=avail_ram,
                opts=options,
            )
            if (wf) is not None:
                return wf
        except ActuatorRefusal as exc:
            if exc.code != "budget_infeasible":
                raise

    eligible = [
        t for t in options.get("tiers", DYNAMIC_TIERS) if has_imat or not t.requires_imatrix
    ]
    if not eligible:
        raise ActuatorRefusal(
            "no dynamic GGUF tiers are eligible without an importance matrix; pass --imatrix.",
            code="budget_infeasible",
            facts={"has_imatrix": has_imat},
            remedies=({"set": {"imatrix": True}},),
        )
    leanest: dict[str, Any] = {}
    q_bin = options.get("quantize_bin")
    imat_p = options.get("imatrix_path")
    hdr_b = int(options.get("header_bytes", 0))
    for tier in eligible:
        ov = build_tier_overrides(tier, tensors, gguf_meta)
        est_tot, moe_l = _split_gpu_and_moe_bytes(tensors, ov, n_layers, header_bytes=hdr_b)
        off_n, gpu_b, off_b, fits = _resolve_cpu_moe_offload(
            est_tot,
            moe_l,
            cpu_moe=cpu_moe,
            available_gpu_bytes=avail_gpu,
            available_ram_bytes=avail_ram,
        )
        leanest = {
            "tier": tier.name,
            "total_model_bytes": est_tot,
            "gpu_weight_bytes": gpu_b,
            "cpu_offload_bytes": off_b,
            "cpu_moe_layers": off_n,
        }
        if not fits:
            continue
        measured = False
        final_tot = est_tot
        if q_bin is not None and base_file is not None:
            with tempfile.TemporaryDirectory(prefix=".actuator-dryrun-") as tmp:
                final_tot = measure_quant_size_dry_run(
                    q_bin,
                    base_file,
                    tier.base_type,
                    tensor_type_file=write_tensor_type_file(ov, Path(tmp) / "tensor_types.txt"),
                    imatrix_path=imat_p,
                )
            measured = True
            final_tot, moe_l = _split_gpu_and_moe_bytes(
                tensors, ov, n_layers, header_bytes=hdr_b, total_override_bytes=final_tot
            )
            off_n, gpu_b, off_b, fits = _resolve_cpu_moe_offload(
                final_tot,
                moe_l,
                cpu_moe=cpu_moe,
                available_gpu_bytes=avail_gpu,
                available_ram_bytes=avail_ram,
            )
            leanest = {
                "tier": tier.name,
                "total_model_bytes": final_tot,
                "gpu_weight_bytes": gpu_b,
                "cpu_offload_bytes": off_b,
                "cpu_moe_layers": off_n,
            }
            if not fits:
                continue
        return AllocationPlan(
            tier_name=tier.name,
            base_type=tier.base_type,
            tensor_overrides=ov,
            total_model_bytes=final_tot,
            gpu_weight_bytes=gpu_b,
            cpu_offload_bytes=off_b,
            kv_bytes=kv_b,
            runtime_reserve_bytes=res_b,
            total_vram_bytes=gpu_b + kv_b + res_b,
            target_vram_bytes=target_b,
            context=ctx,
            kv_quant=kv_q.strip().lower(),
            kv_quant_v=kv_qv.strip().lower() if kv_qv else None,
            cpu_moe_layers=off_n,
            ram_budget_bytes=sys_ram,
            measured_by_dry_run=measured,
            llama_server_command=build_llama_server_command(
                options.get("model_filename", "model.gguf"),
                context=ctx,
                kv_quant=kv_q,
                kv_quant_v=kv_qv,
                cpu_moe_layers=off_n,
            ),
        )

    min_w = int(leanest.get("gpu_weight_bytes", 0))
    off_b = int(leanest.get("cpu_offload_bytes", 0))
    min_b = min_w + kv_b + res_b
    ram_ex = avail_ram is not None and off_b > avail_ram
    hints = []
    rems = []
    for cond, h, r in (
        (ctx > 2048, "--context 2048", {"set": {"context": 2048}}),
        (
            kv_q.strip().lower() in ("f32", "f16", "bf16"),
            "--kv-quant q8_0",
            {"set": {"kv_quant": "q8_0"}},
        ),
        (is_moe and cpu_moe in (None, 0), "--cpu-moe auto", {"set": {"cpu_moe": "auto"}}),
        (not has_imat, "--imatrix", {"set": {"imatrix": True}}),
    ):
        if cond:
            hints.append(h)
            rems.append(r)
    hints.append("a smaller model")
    ram_note = (
        (
            f" (and offloaded MoE experts need {off_b / _GIB:.2f} GiB RAM > "
            f"{avail_ram / _GIB:.2f} GiB available)"
        )
        if ram_ex and avail_ram is not None
        else ""
    )
    raise ActuatorRefusal(
        f"cannot fit this model within --target-vram {target_b / _GIB:.2f} GiB: even {leanest.get('tier', 'unknown')} needs "
        f"{min_b / _GIB:.2f} GiB total VRAM ({min_w / _GIB:.2f} GiB weights + {kv_b / _GIB:.2f} GiB KV + {res_b / _GIB:.2f} GiB reserve){ram_note}. Try {', '.join(hints)}. Nothing was quantized.",
        code="budget_infeasible",
        facts={
            "min_bytes": min_b,
            "target_bytes": target_b,
            "kv_bytes": kv_b,
            "runtime_reserve_bytes": res_b,
            "min_weight_bytes": min_w,
            "cpu_offload_bytes": off_b,
            "cpu_moe_layers": int(leanest.get("cpu_moe_layers", 0)),
            "ram_budget_bytes": sys_ram,
            "ram_exceeded": ram_ex,
            "leanest_tier": leanest.get("tier"),
            "is_moe": is_moe,
            "has_imatrix": has_imat,
        },
        remedies=rems,
    )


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
    """Bracket-search the dynamic tier ladder for the smallest tier with KLD <= ``max_kld``."""
    if max_kld <= 0.0:
        raise ActuatorRefusal(
            f"max_kld must be positive, got {max_kld}.", code="refused", facts={"max_kld": max_kld}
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
    trials = []
    tested = {}
    lo = 0
    hi = len(eligible) - 1
    best = None
    while lo <= hi and len(trials) < max_passes:
        mid = (lo + hi) // 2
        if mid in tested:
            break
        tier = eligible[mid]
        ov = build_tier_overrides(tier, tensors, gguf_meta)
        trial = KldTrial(
            tier.name,
            tier.base_type,
            float(judge_fn(tier.base_type, ov)),
            estimate_plan_bytes(tensors, ov, header_bytes=header_bytes),
            ov,
        )
        trials.append(trial)
        tested[mid] = trial
        if trial.kld_mean <= max_kld:
            best = trial
            lo = mid + 1
        else:
            hi = mid - 1
    if best is not None:
        return KldSearchResult(best, True, max_kld, tuple(trials))
    achieved = min(trials, key=lambda t: t.kld_mean)
    if refuse_if_unmet:
        raise ActuatorRefusal(
            (
                f"no dynamic GGUF tier achieved mean KLD <= {max_kld:.4f} within {len(trials)}"
                f" trial(s); best was {achieved.tier_name} ({achieved.base_type}) at KLD="
                f"{achieved.kld_mean:.4f}. Raise --max-kld or export --quant f16."
            ),
            code="max_kld_unmet",
            facts={
                "max_kld": max_kld,
                "best_tier": achieved.tier_name,
                "best_base_type": achieved.base_type,
                "best_kld": achieved.kld_mean,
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
    return KldSearchResult(achieved, False, max_kld, tuple(trials))


def save_allocation_mask(plan: AllocationMask | AllocationPlan, path: str | Path) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(plan, AllocationPlan):
        data = (
            plan.allocation_mask.as_dict()
            if plan.allocation_mask is not None
            else AllocationMask(
                target_vram_bytes=int(plan.target_vram_bytes or plan.total_vram_bytes),
                context_length=int(plan.context),
                kv_quant=str(plan.kv_quant),
                kv_quant_v=plan.kv_quant_v,
                cpu_moe_layers=plan.cpu_moe_layers,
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
            ).as_dict()
        )
    else:
        data = plan.as_dict()
    dest.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return dest


def load_allocation_mask(
    path: str | Path, *, expected_source_sha256: str | None = None
) -> AllocationMask:
    src = Path(path)
    if not src.is_file():
        raise ActuatorRefusal(
            f"Allocation mask file does not exist: {src}.", facts={"path": str(src)}
        )
    try:
        data = json.loads(src.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ActuatorRefusal(
            f"Could not read allocation mask {src}: {exc}.", facts={"path": str(src)}
        ) from exc
    plan = AllocationMask.from_dict(data)
    if (
        expected_source_sha256 is not None
        and plan.source_sha256 is not None
        and plan.source_sha256 != expected_source_sha256
    ):
        raise ActuatorRefusal(
            (
                f"Allocation mask {src} was built for source checkpoint {plan.source_sha256}, "
                f"which does not match this checkpoint ({expected_source_sha256})."
            ),
            code="allocation_source_mismatch",
            facts={
                "path": str(src),
                "expected_source_sha256": expected_source_sha256,
                "mask_source_sha256": plan.source_sha256,
            },
        )
    return plan
