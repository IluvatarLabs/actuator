"""GGUF inventory, hybrid KV-cache sizing, tensor classification, imatrix, and dry-run helpers.

Pure stdlib at import time (zero ``torch`` / ``mlx`` / Studio imports). Routes all GGUF
binary header reading through :mod:`actuator.compress._gguf_io` and ``llama-server`` command
formatting through :mod:`actuator.runtime.llama_server`.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from actuator.actuators._gguf_model_ops import (
    _DRY_RUN_LINE as _DRY_RUN_LINE,
    GGUFByteModel as GGUFByteModel,
    ImatrixStat as ImatrixStat,
    _converter_mtp_architectures as _converter_mtp_architectures,
    _read_binary_imatrix as _read_binary_imatrix,
    _summarize_energies as _summarize_energies,
    _unpack_numeric_tensor as _unpack_numeric_tensor,
    measure_quant_size_dry_run as measure_quant_size_dry_run,
    preset_type_maps as preset_type_maps,
    read_imatrix as read_imatrix,
    read_imatrix_importance as read_imatrix_importance,
    supports_mtp_flag as supports_mtp_flag,
)
from actuator.compress._gguf_io import (
    GGML_TYPE_BY_NAME,
    GGML_TYPE_INFO,
    align_up,
    read_gguf_header,
    sha256_file as _raw_sha256_file,
)
from actuator.errors import ActuatorRefusal
from actuator.runtime.llama_server import GGUF_KV_TYPES, format_llama_server_command

_MIB = 1024**2
_GIB = 1024**3
_RUNTIME_RESERVE_FLOOR_BYTES = 512 * _MIB
_RUNTIME_RESERVE_FRACTION = 0.10
_RAM_RESERVE_FLOOR_BYTES = 2 * _GIB
_RAM_RESERVE_FRACTION = 0.20

GGML_BLOCK_SIZES: dict[str, tuple[int, int]] = {
    name: (spec.block_size, spec.block_bytes) for name, spec in GGML_TYPE_BY_NAME.items()
}
GGML_TYPE_NAMES: dict[int, str] = {tid: spec.name for tid, spec in GGML_TYPE_INFO.items()}

FTYPE_TO_GGML_TYPE: dict[str, str] = {
    "q2_k_s": "q2_k",
    "q3_k_s": "q3_k",
    "q3_k_m": "q3_k",
    "q3_k_l": "q3_k",
    "q4_k_s": "q4_k",
    "q4_k_m": "q4_k",
    "q5_k_s": "q5_k",
    "q5_k_m": "q5_k",
    "iq3_xs": "iq3_xxs",
    "iq3_m": "iq3_s",
    "iq2_m": "iq2_s",
    "mxfp4_moe": "mxfp4",
}
GGML_BLOCK_SPECS: dict[str, tuple[int, int]] = {
    **GGML_BLOCK_SIZES,
    **{a: GGML_BLOCK_SIZES[t] for a, t in FTYPE_TO_GGML_TYPE.items() if t in GGML_BLOCK_SIZES},
}

# Canonical llama.cpp KV-cache dtypes only (matches GGUF_KV_TYPES; excludes unsupported "fp8").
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
KV_QUANT_BYTES_PER_ELEM: dict[str, float] = KV_QUANT_BYTES

_FALLBACK_NEXT: dict[str, str] = {
    **{
        k: "q4_0"
        for k in (
            "q2_k",
            "q2_k_s",
            "q3_k",
            "q3_k_s",
            "q3_k_m",
            "q3_k_l",
            "tq1_0",
            "tq2_0",
            "q1_0",
            "q2_0",
            "nvfp4",
        )
    },
    **{k: "q5_0" for k in ("q4_k", "q4_k_s", "q4_k_m")},
    **{k: "q5_1" for k in ("q5_k", "q5_k_s", "q5_k_m")},
    **{k: "q8_0" for k in ("q6_k", "q8_k")},
    **{
        k: "iq4_nl"
        for k in (
            "iq1_s",
            "iq1_m",
            "iq2_xxs",
            "iq2_xs",
            "iq2_s",
            "iq2_m",
            "iq3_xxs",
            "iq3_xs",
            "iq3_s",
            "iq3_m",
            "iq4_xs",
        )
    },
    **{
        k: "f16"
        for k in ("mxfp4_moe", "mxfp4", "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q8_1", "iq4_nl")
    },
}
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

# Consistent IEC binary powers (matching hardware.py, memory.py, llama_server.py).
_SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]*)\s*$")
_IEC_UNITS: dict[str, int] = {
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
_BLK_LAYER_RE = re.compile(r"^blk\.(\d+)\.(.+)$")
_ROUTED_PER_EXPERT_RE = re.compile(r"^blk\.\d+\.ffn_(?:gate|up|down|gate_up)\.\d+\.weight$")
_ATTN_KV_TENSOR_RE = re.compile(
    r"(?:^|\.)(?:attn_k|attn_v|attn_kv|attn_kv_a|attn_k_b|attn_v_b|k_proj|v_proj)\b", re.IGNORECASE
)
_SSM_RECURRENT_TENSOR_RE = re.compile(
    r"(?:^|\.)(?:ssm_|shortconv|linear_attn|delta_net|rwkv_|wkv_|mamba_|gdn_)", re.IGNORECASE
)
_DRY_RUN_QUANT_RE = re.compile(
    r"quant\s+size\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*(MiB|GiB|MB|GB|KiB|KB|B)\b", re.IGNORECASE
)
_DRY_RUN_MODEL_RE = re.compile(
    r"model\s+size\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*(MiB|GiB|MB|GB|KiB|KB|B)\b", re.IGNORECASE
)


@dataclass(frozen=True)
class TensorMeta:
    """Header metadata for one tensor inside a GGUF file (aliased as :class:`TensorInfo`)."""

    name: str
    dims: tuple[int, ...]
    ggml_type: str
    n_elements: int
    n_bytes: int
    offset: int = 0

    @property
    def shape(self) -> tuple[int, ...]:
        return self.dims

    @property
    def cols(self) -> int:
        return self.dims[0] if self.dims else 0

    @property
    def ndim(self) -> int:
        return len(self.dims)


TensorInfo = TensorMeta


@dataclass(frozen=True)
class TensorRole:
    role: str
    layer: int | None
    edge_layer: bool
    is_routed_expert: bool
    quantizable: bool


@dataclass(frozen=True)
class GGUFInventory:
    """Structural inventory of a GGUF checkpoint parsed via :mod:`actuator.compress._gguf_io`."""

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
    attn_layers: frozenset[int] = frozenset()
    ssm_only_layers: frozenset[int] = frozenset()


def parse_byte_size(spec: str | int | float) -> int:
    """Parse a human-readable size string (``'8GB'``, ``'8GiB'``) or numeric bytes using IEC powers of 1024."""
    if isinstance(spec, bool):
        raise ActuatorRefusal(
            f"invalid byte size {spec!r}; pass a positive size such as '8GB' or '8GiB'.",
            code="refused",
            facts={"spec": spec},
        )
    if isinstance(spec, (int, float)):
        if not math.isfinite(float(spec)) or spec <= 0:
            raise ActuatorRefusal(
                f"byte size must be positive, got {spec}.", code="refused", facts={"spec": spec}
            )
        return int(spec)
    if not isinstance(spec, str):
        raise ActuatorRefusal(
            f"invalid byte size {spec!r}; pass a string such as '8GB' or '12GiB'.",
            code="refused",
            facts={"spec": repr(spec)},
        )
    match = _SIZE_RE.match(spec)
    if match is None:
        raise ActuatorRefusal(
            f"cannot parse byte size {spec!r}; expected a positive number with optional unit.",
            code="refused",
            facts={"spec": spec},
        )
    mult = _IEC_UNITS.get(match.group(2).lower())
    if mult is None:
        raise ActuatorRefusal(
            f"unknown size unit {match.group(2)!r} in {spec!r}.",
            code="refused",
            facts={"spec": spec, "unit": match.group(2)},
        )
    total = int(round(float(match.group(1)) * mult))
    if total <= 0:
        raise ActuatorRefusal(
            f"byte size must be positive, got {spec!r}.", code="refused", facts={"spec": spec}
        )
    return total


parse_vram_budget = parse_byte_size


def sha256_file(path: str | Path) -> str:
    return "sha256:" + _raw_sha256_file(path)


def layout_sha256(inventory: GGUFInventory) -> str:
    canonical = [
        inventory.arch,
        [[t.name, list(t.dims)] for t in sorted(inventory.tensors, key=lambda x: x.name)],
    ]
    return (
        "layout-sha256:"
        + hashlib.sha256(json.dumps(canonical, separators=(",", ":")).encode("utf-8")).hexdigest()
    )


def _meta_get(gguf_meta: Mapping[str, Any], arch: str | None, suffix: str) -> Any:
    if arch and f"{arch}.{suffix}" in gguf_meta:
        return gguf_meta[f"{arch}.{suffix}"]
    if suffix in gguf_meta:
        return gguf_meta[suffix]
    return next((v for k, v in gguf_meta.items() if k.endswith(f".{suffix}")), None)


def _pos_int(val: Any) -> int | None:
    return int(val) if isinstance(val, int) and not isinstance(val, bool) and val > 0 else None


def _int_at(val: Any, idx: int, default: int) -> int:
    if isinstance(val, (list, tuple)):
        if 0 <= idx < len(val) and isinstance(val[idx], int) and not isinstance(val[idx], bool):
            return int(val[idx])
        pos = [int(x) for x in val if isinstance(x, int) and not isinstance(x, bool) and x > 0]
        return max(pos) if pos else default
    return int(val) if isinstance(val, int) and not isinstance(val, bool) else default


def _validate_kv_dtype(kv_quant: str, *, field_name: str = "kv_quant") -> str:
    key = kv_quant.strip().lower()
    if key not in KV_QUANT_BYTES:
        allowed = ", ".join(sorted(GGUF_KV_TYPES))
        raise ActuatorRefusal(
            f"unsupported llama.cpp KV cache quant {kv_quant!r}; choose one of {allowed}.",
            code="compat_conflict",
            facts={field_name: kv_quant, "allowed": sorted(GGUF_KV_TYPES)},
        )
    return key


def estimate_runtime_reserve_bytes(target_vram_bytes: int) -> int:
    return (
        _RUNTIME_RESERVE_FLOOR_BYTES
        if target_vram_bytes <= 0
        else max(_RUNTIME_RESERVE_FLOOR_BYTES, int(target_vram_bytes * _RUNTIME_RESERVE_FRACTION))
    )


def estimate_runtime_overhead_bytes(inventory: GGUFInventory, *, context_length: int = 4096) -> int:
    ubatch = min(max(int(context_length), 1), 512)
    f16_w = sum(t.n_elements * 2 for t in inventory.tensors)
    return int(
        max(inventory.vocab_size, 0) * 4
        + max(inventory.n_embd, 0) * ubatch * 24
        + max(inventory.n_layers, 1) * 65536
        + min(256 * _MIB, max(64 * 1024, f16_w // 32))
    )


def _extract_kv_inputs(
    gguf_meta: Mapping[str, Any] | GGUFInventory,
) -> tuple[
    Mapping[str, Any], str | None, int, frozenset[int], frozenset[int], Any, Any, int, Any, Any
]:
    if isinstance(gguf_meta, GGUFInventory):
        meta = gguf_meta.metadata
        arch = gguf_meta.arch
        raw_hkv = _meta_get(meta, arch, "attention.head_count_kv")
        raw_hkv = gguf_meta.n_head_kv if raw_hkv is None else raw_hkv
        raw_hc = _meta_get(meta, arch, "attention.head_count") or gguf_meta.n_head
        n_embd = _pos_int(_meta_get(meta, arch, "embedding_length")) or gguf_meta.n_embd
        raw_klen = _meta_get(meta, arch, "attention.key_length") or gguf_meta.head_dim
        raw_vlen = _meta_get(meta, arch, "attention.value_length") or raw_klen
        return (
            meta,
            arch,
            max(int(gguf_meta.n_layers), 0),
            gguf_meta.attn_layers,
            gguf_meta.ssm_only_layers,
            raw_hc,
            raw_hkv,
            n_embd,
            raw_klen,
            raw_vlen,
        )
    meta = gguf_meta
    arch = (
        str(meta["general.architecture"]) if meta.get("general.architecture") is not None else None
    )
    bc = _meta_get(meta, arch, "block_count")
    if bc is None or int(bc) <= 0:
        raise ActuatorRefusal(
            "GGUF metadata is missing a valid block_count, so KV cache size cannot be computed.",
            code="refused",
            facts={"architecture": arch},
        )
    raw_hc = _meta_get(meta, arch, "attention.head_count")
    raw_hkv = _meta_get(meta, arch, "attention.head_count_kv")
    raw_hkv = raw_hc if raw_hkv is None else raw_hkv
    if raw_hkv is None:
        raise ActuatorRefusal(
            "GGUF metadata is missing attention.head_count_kv / attention.head_count.",
            code="refused",
            facts={"architecture": arch},
        )
    return (
        meta,
        arch,
        int(bc),
        frozenset(),
        frozenset(),
        raw_hc,
        raw_hkv,
        _pos_int(_meta_get(meta, arch, "embedding_length")) or 0,
        _meta_get(meta, arch, "attention.key_length"),
        _meta_get(meta, arch, "attention.value_length"),
    )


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
    """Compute exact K+V cache bytes excluding SSM/Mamba layers and capping sliding windows."""
    raw_ctx = context if context is not None else context_length
    eff_ctx = 4096 if raw_ctx is None else int(raw_ctx)
    if eff_ctx <= 0:
        raise ActuatorRefusal(
            f"context length must be positive, got {eff_ctx}.",
            code="refused",
            facts={"context": eff_ctx},
        )
    bpe_k = KV_QUANT_BYTES[_validate_kv_dtype(kv_quant, field_name="kv_quant")]
    bpe_v = KV_QUANT_BYTES[
        _validate_kv_dtype(
            kv_quant_v if kv_quant_v is not None else kv_quant, field_name="kv_quant_v"
        )
    ]
    meta, arch, n_layers, attn_layers, ssm_only, raw_hc, raw_hkv, n_embd, raw_klen, raw_vlen = (
        _extract_kv_inputs(gguf_meta)
    )

    full_int = (
        val
        if (val := _pos_int(_meta_get(meta, arch, "full_attention_interval"))) and val > 1
        else None
    )
    raw_sw = _meta_get(meta, arch, "attention.sliding_window")
    swp = _meta_get(meta, arch, "attention.sliding_window_pattern")
    has_ssm_meta = any(
        _meta_get(meta, arch, f"ssm.{s}") is not None
        for s in ("inner_size", "state_size", "conv_kernel", "group_count", "time_step_rank")
    )
    has_kv_list = isinstance(raw_hkv, (list, tuple)) and bool(raw_hkv)
    has_hybrid_kv = has_kv_list and any(
        isinstance(x, int) and not isinstance(x, bool) and x <= 0 for x in raw_hkv
    )
    has_sw_list = isinstance(raw_sw, (list, tuple)) and bool(raw_sw)
    scalar_sw = _pos_int(raw_sw)
    sw_mask = (
        tuple(bool(x) for x in swp[:n_layers])
        if isinstance(swp, (list, tuple))
        and len(swp) >= n_layers
        and all(isinstance(x, bool) for x in swp[:n_layers])
        else None
    )
    sw_stride = val if (val := _pos_int(swp)) and val > 1 else None

    total_kv = 0
    for lidx in range(n_layers):
        h_kv = _int_at(raw_hkv, lidx, 0)
        is_ssm = (
            (has_kv_list and h_kv <= 0)
            or (lidx in ssm_only and lidx not in attn_layers)
            or (
                not has_kv_list
                and full_int is not None
                and lidx not in attn_layers
                and (has_ssm_meta or (scalar_sw is None and not has_sw_list))
                and ((lidx + 1) % full_int != 0)
            )
        )
        if is_ssm or h_kv <= 0:
            continue
        hc = _int_at(raw_hc, lidx, 0)
        def_hd = (n_embd // hc) if (n_embd > 0 and hc > 0) else 128
        k_dim = _int_at(raw_klen, lidx, def_hd) or def_hd
        v_dim = _int_at(raw_vlen, lidx, k_dim) or k_dim
        l_ctx = eff_ctx
        if has_sw_list and 0 <= lidx < len(raw_sw) and (lsw := _pos_int(raw_sw[lidx])) is not None:
            l_ctx = min(eff_ctx, lsw)
        elif scalar_sw is not None and (
            (sw_mask is not None and sw_mask[lidx])
            or (sw_stride is not None and (lidx + 1) % sw_stride != 0)
            or (
                swp is None
                and full_int is not None
                and not (has_ssm_meta or ssm_only or has_hybrid_kv)
                and (lidx + 1) % full_int != 0
            )
        ):
            l_ctx = min(eff_ctx, scalar_sw)
        total_kv += int(math.ceil(l_ctx * h_kv * (k_dim * bpe_k + v_dim * bpe_v)))
    return (
        total_kv + estimate_runtime_reserve_bytes(target_vram_bytes or 0)
        if include_runtime_reserve
        else total_kv
    )


def read_gguf_inventory(path: str | Path, *, compute_sha256: bool = False) -> GGUFInventory:
    """Parse a GGUF header into :class:`GGUFInventory` via :mod:`actuator.compress._gguf_io`."""
    file_path = Path(path)
    if not file_path.is_file():
        raise ActuatorRefusal(
            f"GGUF file does not exist: {file_path}.", facts={"path": str(file_path)}
        )
    hdr = read_gguf_header(file_path)
    meta: dict[str, Any] = {}
    vocab_from_tokens = 0
    for entry in hdr.kv_entries:
        if entry.key == "tokenizer.ggml.tokens":
            if len(entry.raw_value) >= 12:
                _, vocab_from_tokens = struct.unpack_from("<IQ", entry.raw_value, 0)
            continue
        if entry.key.startswith("tokenizer.ggml.") and entry.key != "tokenizer.ggml.model":
            continue
        meta[entry.key] = entry.decode()

    tensors = []
    attn_layers = set()
    ssm_layers = set()
    max_blk = -1
    embd_vocab = 0
    for ti in hdr.tensors:
        tensors.append(
            TensorMeta(
                ti.name,
                ti.dims,
                ti.type_name,
                math.prod(ti.dims) if ti.dims else 0,
                ti.nbytes,
                ti.offset,
            )
        )
        m = _BLK_LAYER_RE.match(ti.name)
        if m:
            lidx = int(m.group(1))
            rest = m.group(2)
            max_blk = max(max_blk, lidx)
            if _ATTN_KV_TENSOR_RE.search(rest):
                attn_layers.add(lidx)
            elif _SSM_RECURRENT_TENSOR_RE.search(rest):
                ssm_layers.add(lidx)
        else:
            m2 = _BLK_INDEX_RE.search(ti.name.lower())
            if m2:
                max_blk = max(max_blk, int(m2.group(1)))
        if "token_embd" in ti.name.lower() and len(ti.dims) >= 2:
            embd_vocab = int(ti.dims[1])

    arch = str(meta.get("general.architecture") or "unknown")
    n_layers = _int_at(meta.get(f"{arch}.block_count"), 0, 0) or (
        max_blk + 1 if max_blk >= 0 else 0
    )
    n_head = _int_at(meta.get(f"{arch}.attention.head_count"), 0, 0)
    raw_hkv = meta.get(f"{arch}.attention.head_count_kv")
    n_head_kv = _int_at(raw_hkv, 0, n_head) if raw_hkv is not None else n_head
    n_embd = _int_at(meta.get(f"{arch}.embedding_length"), 0, 0)
    head_dim = _int_at(meta.get(f"{arch}.attention.key_length"), 0, 0) or (
        n_embd // n_head if (n_head > 0 and n_embd > 0) else 0
    )
    vocab_size = _int_at(meta.get(f"{arch}.vocab_size"), 0, 0) or vocab_from_tokens or embd_vocab
    return GGUFInventory(
        path=str(file_path),
        version=hdr.version,
        arch=arch,
        alignment=hdr.alignment,
        kv_end=hdr.data_offset,
        data_offset=hdr.data_offset,
        n_layers=n_layers,
        n_head=n_head,
        n_head_kv=n_head_kv,
        head_dim=head_dim,
        n_embd=n_embd,
        vocab_size=vocab_size,
        expert_count=_int_at(meta.get(f"{arch}.expert_count"), 0, 0),
        expert_used_count=_int_at(meta.get(f"{arch}.expert_used_count"), 0, 0),
        tensors=tensors,
        metadata=meta,
        source_sha256=sha256_file(file_path) if compute_sha256 else None,
        attn_layers=frozenset(attn_layers),
        ssm_only_layers=frozenset(ssm_layers - attn_layers),
    )


def inspect_gguf_tensors(
    gguf_path: str | Path, *, tools_dir: str | Path | None = None
) -> tuple[dict[str, Any], list[TensorInfo]]:
    del tools_dir
    inv = read_gguf_inventory(gguf_path, compute_sha256=False)
    return dict(inv.metadata), list(inv.tensors)


def canonical_ggml_type(name: str) -> str:
    resolved = FTYPE_TO_GGML_TYPE.get(name.strip().lower(), name.strip().lower())
    if resolved not in GGML_BLOCK_SIZES:
        raise ActuatorRefusal(
            f"unknown GGUF tensor type {name!r}.", code="refused", facts={"ggml_type": name}
        )
    return resolved


canonical_tensor_type = canonical_ggml_type


def resolve_llama_fallback_type(ncols: int, quant_type: str) -> str:
    if ncols <= 0:
        raise ActuatorRefusal(
            f"Tensor row width ncols must be positive, got {ncols}.",
            facts={"ncols": ncols, "quant_type": quant_type},
        )
    cur = quant_type.strip().lower()
    if cur not in GGML_BLOCK_SPECS:
        raise ActuatorRefusal(
            f"Unknown GGUF quantization type {quant_type!r}.", facts={"quant_type": quant_type}
        )
    seen: set[str] = set()
    while cur not in seen:
        seen.add(cur)
        if ncols % GGML_BLOCK_SPECS[cur][0] == 0:
            return cur
        nxt = _FALLBACK_NEXT.get(cur)
        if nxt is None:
            return "f16"
        cur = nxt
    return "f16"


def safe_type_for_tensor(ggml_type: str, cols: int, *, orig_type: str = "f16") -> str:
    target = canonical_ggml_type(ggml_type)
    if GGML_BLOCK_SIZES[target][0] == 1 or (cols > 0 and cols % GGML_BLOCK_SIZES[target][0] == 0):
        return target
    fb = resolve_llama_fallback_type(cols, target) if cols > 0 else "f16"
    if fb == "f16" and cols > 0 and cols % 32 == 0:
        return "q8_0"
    if fb == "f16":
        return orig_type if orig_type in ("f16", "bf16", "f32") else "f16"
    return canonical_ggml_type(fb)


def estimate_tensor_bytes(dims: Sequence[int], quant_type: str, *, alignment: int = 32) -> int:
    if not dims or int(dims[0]) <= 0:
        return 0
    ncols = int(dims[0])
    nrows = math.prod(int(d) for d in dims[1:]) if len(dims) > 1 else 1
    if nrows <= 0:
        return 0
    block_size, type_bytes = GGML_BLOCK_SPECS[resolve_llama_fallback_type(ncols, quant_type)]
    return align_up((ncols // block_size) * type_bytes * nrows, max(int(alignment), 1))


def classify_gguf_tensor(name: str, n_layers: int, *, ndim: int | None = None) -> TensorRole:
    m = _BLK_LAYER_RE.match(name)
    layer = int(m.group(1)) if m else None
    edge = layer is not None and (layer == 0 or (n_layers > 0 and layer == n_layers - 1))
    if name in ("token_embd.weight", "token_embd_per_layer.weight") or name.startswith(
        "token_embd."
    ):
        return TensorRole("token_embd", layer, edge, False, quantizable=(ndim is None or ndim >= 2))
    if name == "output.weight":
        return TensorRole("output", layer, edge, False, quantizable=(ndim is None or ndim >= 2))
    if (
        "norm" in name
        or name.endswith(".bias")
        or ".bias." in name
        or (ndim is not None and ndim < 2)
    ):
        if ".ffn_gate_inp." in name or ".exp_probs_b" in name:
            return TensorRole("moe_router", layer, edge, False, quantizable=False)
        if ".ssm_a" in name or ".ssm_dt" in name or ".ssm_conv1d" in name:
            return TensorRole("ssm_out", layer, edge, False, quantizable=False)
        return TensorRole("norm", layer, edge, False, quantizable=False)
    if ".ffn_gate_inp" in name or ".exp_probs_b" in name:
        return TensorRole("moe_router", layer, edge, False, quantizable=False)
    if "_shexp." in name:
        return TensorRole("shared_expert", layer, edge, False, quantizable=True)
    if any(t in name for t in (".ssm_out.", ".ssm_a", ".ssm_dt", ".ssm_conv1d")):
        return TensorRole(
            "ssm_out",
            layer,
            edge,
            False,
            quantizable=not any(t in name for t in (".ssm_a", ".ssm_dt", ".ssm_conv1d")),
        )
    if name.endswith(
        (".attn_v.weight", ".attn_output.weight", ".attn_kv_b.weight", ".attn_v_b.weight")
    ):
        return TensorRole("attn_v_or_o", layer, edge, False, quantizable=True)
    if name.endswith(
        (
            ".attn_q.weight",
            ".attn_k.weight",
            ".attn_qkv.weight",
            ".attn_q_a.weight",
            ".attn_q_b.weight",
            ".attn_kv_a_mqa.weight",
        )
    ):
        return TensorRole("attn_qk", layer, edge, False, quantizable=True)
    routed = "_exps." in name or _ROUTED_PER_EXPERT_RE.match(name) is not None
    if name.endswith((".ffn_down.weight", ".ffn_down_exps.weight")) or (
        ".ffn_down." in name and routed
    ):
        return TensorRole("mlp_down", layer, edge, routed, quantizable=True)
    if (
        name.endswith(
            (".ffn_gate.weight", ".ffn_up.weight", ".ffn_gate_exps.weight", ".ffn_up_exps.weight")
        )
        or ".ffn_gate_up" in name
        or routed
    ):
        return TensorRole("mlp_gate_up", layer, edge, routed, quantizable=True)
    return TensorRole("other", layer, edge, False, quantizable=True)


def classify_tensor_role(tensor_name: str, n_layers: int) -> WaterFillRole:
    low = tensor_name.lower()
    if low.endswith((".bias", ".norm", ".ssm_a", ".ssm_d", ".ssm_dt.bias")) or any(
        t in low for t in ("_norm", ".norm.", "rope_freqs", "attn_sinks", "exp_probs_b")
    ):
        return "norm_or_fixed"
    if any(t in low for t in ("token_embd", "tok_embeddings", "pos_embd")):
        return "token_embd"
    if low in ("output.weight", "lm_head.weight") or low.endswith(
        (".lm_head.weight", ".output.weight")
    ):
        return "output"
    if "_shexp" in low or "shared_expert" in low:
        return "shared_expert"
    if any(t in low for t in ("ffn_gate_inp", "router", "gate_inp")):
        return "moe_router"
    m = _BLK_INDEX_RE.search(low)
    if m is not None and n_layers > 0 and int(m.group(1)) in (0, n_layers - 1):
        return "edge_layer"
    if any(t in low for t in ("ssm_", "gdn_", "shortconv", "time_mix", "channel_mix", "rwkv")):
        return "ssm"
    if any(t in low for t in ("attn_output", "attn_out", ".attn_o.", ".o_proj.")):
        return "attn_out"
    if any(
        t in low
        for t in (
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
    if "ffn_down" in low or ".down_proj." in low:
        return "mlp_down"
    return "mlp_gate_up"


def format_tensor_type_line(tensor_name: str, ggml_type: str) -> str:
    if not tensor_name or any(ch.isspace() for ch in tensor_name):
        raise ActuatorRefusal(
            f"tensor name {tensor_name!r} is empty or contains whitespace.",
            code="refused",
            facts={"tensor_name": tensor_name},
        )
    return f"^{re.escape(tensor_name)}$={canonical_ggml_type(ggml_type)}"


def write_tensor_type_file(overrides: Mapping[str, str], out_path: str | Path) -> Path:
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [format_tensor_type_line(n, overrides[n]) for n in sorted(overrides)]
    target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return target


def estimate_plan_bytes(
    tensors: Sequence[TensorInfo], overrides: Mapping[str, str], *, header_bytes: int = 0
) -> int:
    total = max(0, int(header_bytes))
    for t in tensors:
        target = overrides.get(t.name, t.ggml_type)
        if target in GGML_BLOCK_SPECS and t.n_elements > 0:
            be, bb = GGML_BLOCK_SPECS[target]
            total += math.ceil(t.n_elements / be) * bb
        else:
            total += t.n_bytes
    return total


def parse_dry_run_bytes(output: str) -> int | None:
    for pat in (_DRY_RUN_QUANT_RE, _DRY_RUN_MODEL_RE):
        matches = list(pat.finditer(output))
        if matches:
            m = matches[-1]
            mult = _IEC_UNITS.get(m.group(2).lower())
            if mult is not None:
                return int(round(float(m.group(1)) * mult))
    return None


def build_llama_server_command(
    model_path: str | Path = "model.gguf",
    *,
    context: int = 4096,
    kv_quant: str = "f16",
    kv_quant_v: str | None = None,
    cpu_moe_layers: int = 0,
) -> str:
    return format_llama_server_command(
        model_path,
        context=context,
        kv_quant=kv_quant,
        kv_quant_v=kv_quant_v,
        cpu_moe_layers=cpu_moe_layers,
    )
