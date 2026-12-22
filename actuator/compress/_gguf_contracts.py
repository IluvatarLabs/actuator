"""Zero-torch shared contracts for packed-GGUF training, 3-tier streaming, and LoRA GGUF export.

Shared cross-module interface consumed by:
- Packed GGUF loader & kernels (``fastpath/gguf_packed.py``, ``gguf_archs.py``, ``gguf_kernels.py``)
- 3-tier layer streamer & frozen tables (``fastpath/layer_stream.py``, ``frozen_tables.py``)
- Direct GGUF LoRA exporter & quantized eval (``compress/lora_gguf.py``, ``cli/artifact.py``, ``eval/quantized.py``)
- Recipe schema, memory, compat & trainer wiring (``recipes/schema.py``, ``memory.py``, ``compat.py``, ``adapters/trl/methods.py``)

Pure Python stdlib only (no torch, no server imports; Apache-2.0 core).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

__all__ = [
    "FUSED_GGUF_SPLITS",
    "GGUF_BASE_MANIFEST",
    "GGUF_SHARD_RE",
    "FusedSliceSpec",
    "GgufBaseManifest",
    "PackedExpertProtocol",
    "TensorTierSpec",
    "TierKind",
    "expand_gguf_shard_patterns",
    "is_packed_expert_param",
    "packed_expert_compute_dtype",
    "packed_expert_logical_shape",
    "read_gguf_base_manifest",
    "resolve_gguf_shard_paths",
    "write_gguf_base_manifest",
]

GGUF_BASE_MANIFEST = "actuator_gguf_base.json"
"""Provenance and HF<->GGUF tensor map saved alongside PEFT adapters trained on a packed GGUF."""

GGUF_SHARD_RE = re.compile(
    r"^(?P<prefix>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE
)
"""Standard llama.cpp multi-shard GGUF filename pattern."""

TierKind = Literal["vram", "ram", "ssd"]


@dataclass(frozen=True)
class FusedSliceSpec:
    """Describes how one fused GGUF tensor maps to multiple logical HF submodule weights.

    During loading, a fused GGUF tensor such as ``blk.{i}.attn_qkv_gate.weight`` is exposed
    as zero-copy row-sliced virtual views for each HF submodule. During direct GGUF LoRA export,
    the corresponding per-submodule LoRA pairs ``(A_k, B_k)`` are merged back into a single
    block-diagonal ``<fused_gguf_name>.lora_a`` / ``.lora_b`` (zero-padding any unadapted slices).
    """

    gguf_tensor: str
    hf_modules: tuple[str, ...]
    row_offsets: tuple[int, ...]
    row_counts: tuple[int, ...]
    total_rows: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "gguf_tensor": self.gguf_tensor,
            "hf_modules": list(self.hf_modules),
            "row_offsets": list(self.row_offsets),
            "row_counts": list(self.row_counts),
            "total_rows": self.total_rows,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> FusedSliceSpec:
        return cls(
            gguf_tensor=str(raw["gguf_tensor"]),
            hf_modules=tuple(str(m) for m in raw["hf_modules"]),
            row_offsets=tuple(int(x) for x in raw["row_offsets"]),
            row_counts=tuple(int(x) for x in raw["row_counts"]),
            total_rows=int(raw["total_rows"]),
        )


FUSED_GGUF_SPLITS: dict[str, tuple[str, ...]] = {
    "attn_qkv_gate.weight": ("in_proj_qkv", "in_proj_z"),
    "ssm_beta_alpha.weight": ("in_proj_b", "in_proj_a"),
    "attn_qkv.weight": ("q_proj", "k_proj", "v_proj"),
    "ffn_gate_up.weight": ("gate_proj", "up_proj"),
    "hc_attn_down_inject.weight": (
        "attn_hyper_connection.input_mix_weight_down",
        "attn_hyper_connection.block_inject_weight",
    ),
    "hc_ffn_down_inject.weight": (
        "mlp_hyper_connection.input_mix_weight_down",
        "mlp_hyper_connection.block_inject_weight",
    ),
}
"""Canonical llama.cpp fused base GGUF tensor suffixes -> ordered constituent HF projection names."""


@dataclass(frozen=True)
class TensorTierSpec:
    """Storage descriptor handed from the packed GGUF loader to the 3-tier layer streamer.

    For ``tier == "ssd"``, ``file_path``, ``data_offset``, and ``nbytes`` pinpoint the exact
    in-place byte range inside the source ``.gguf`` (or ``.safetensors``) shard so Tier 3 streams
    directly via ``O_DIRECT`` + ``os.preadv`` (or aligned/mmap fallback) with zero temp spill files.
    """

    name: str
    layer_index: int | None
    tier: TierKind
    nbytes: int
    ggml_type: int | None = None
    logical_shape: tuple[int, ...] = ()
    file_path: str | None = None
    data_offset: int = 0
    alignment: int = 4096
    is_frozen_table: bool = False
    weight_scale_path: str | None = None
    weight_scale_offset: int = 0
    weight_scale_nbytes: int = 0
    weight_scale_ggml_type: int | None = None


@dataclass(frozen=True)
class GgufBaseManifest:
    """Metadata saved in ``export-adapter/actuator_gguf_base.json`` after packed-GGUF training.

    Enables standalone ``actuator export <run_or_adapter> --lora-gguf`` with zero 16-bit base model.
    """

    schema_version: int = 1
    architecture: str = ""
    base_gguf_paths: tuple[str, ...] = ()
    base_gguf_repo: str | None = None
    base_gguf_file: str | None = None
    base_gguf_sha256: str | None = None
    base_gguf_size: int = 0
    quant_summary: str = ""
    hf_to_gguf: dict[str, str] = field(default_factory=dict)
    fused_slices: tuple[FusedSliceSpec, ...] = ()
    transposed_lora_a: tuple[str, ...] = ("token_embd.weight",)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "architecture": self.architecture,
            "base_gguf_paths": list(self.base_gguf_paths),
            "base_gguf_repo": self.base_gguf_repo,
            "base_gguf_file": self.base_gguf_file,
            "base_gguf_sha256": self.base_gguf_sha256,
            "base_gguf_size": self.base_gguf_size,
            "quant_summary": self.quant_summary,
            "hf_to_gguf": dict(self.hf_to_gguf),
            "fused_slices": [item.as_dict() for item in self.fused_slices],
            "transposed_lora_a": list(self.transposed_lora_a),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> GgufBaseManifest:
        return cls(
            schema_version=int(raw.get("schema_version", 1)),
            architecture=str(raw.get("architecture", "")),
            base_gguf_paths=tuple(str(p) for p in raw.get("base_gguf_paths", ())),
            base_gguf_repo=raw.get("base_gguf_repo"),
            base_gguf_file=raw.get("base_gguf_file"),
            base_gguf_sha256=raw.get("base_gguf_sha256"),
            base_gguf_size=int(raw.get("base_gguf_size", 0)),
            quant_summary=str(raw.get("quant_summary", "")),
            hf_to_gguf={str(k): str(v) for k, v in dict(raw.get("hf_to_gguf", {})).items()},
            fused_slices=tuple(
                FusedSliceSpec.from_dict(item) for item in raw.get("fused_slices", ())
            ),
            transposed_lora_a=tuple(
                str(x) for x in raw.get("transposed_lora_a", ("token_embd.weight",))
            ),
        )


def write_gguf_base_manifest(directory: str | Path, manifest: GgufBaseManifest) -> Path:
    """Atomically write ``actuator_gguf_base.json`` inside ``directory``."""
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / GGUF_BASE_MANIFEST
    tmp = out_dir / f".{GGUF_BASE_MANIFEST}.tmp"
    tmp.write_text(
        json.dumps(manifest.as_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    tmp.replace(target)
    return target


def read_gguf_base_manifest(path: str | Path) -> GgufBaseManifest | None:
    """Read ``actuator_gguf_base.json`` from a file path or adapter/run directory, or ``None``."""
    p = Path(path)
    candidate = p if p.is_file() and p.name == GGUF_BASE_MANIFEST else (p / GGUF_BASE_MANIFEST)
    if not candidate.is_file():
        return None
    raw = json.loads(candidate.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        return None
    return GgufBaseManifest.from_dict(raw)


def expand_gguf_shard_patterns(gguf_file: str) -> tuple[str, ...]:
    """Return Hub download allow_patterns covering ``gguf_file`` and all its multi-shard siblings.

    For ``UD-Q4_K_XL/Model-00001-of-00002.gguf``, returns
    ``("UD-Q4_K_XL/Model-?????-of-00002.gguf",)`` so Hub downloads pull strictly the requested
    quant variant's shards without downloading sibling quants in the same repository.
    """
    normalized = gguf_file.strip().lstrip("/")
    if not normalized:
        return ()
    posix_parent, _, name = normalized.rpartition("/")
    match = GGUF_SHARD_RE.match(name)
    if match is None:
        return (normalized,)
    pattern_name = f"{match.group('prefix')}-?????-of-{match.group('total')}.gguf"
    full = f"{posix_parent}/{pattern_name}" if posix_parent else pattern_name
    return (full,)


def resolve_gguf_shard_paths(first_shard: str | Path) -> tuple[Path, ...]:
    """Resolve a local single or multi-shard GGUF path to an ordered tuple of existing shard Paths."""
    path = Path(first_shard)
    if path.is_dir():
        ggufs = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".gguf")
        return tuple(ggufs)
    match = GGUF_SHARD_RE.match(path.name)
    if match is None:
        return (path,) if path.is_file() else ()
    total = int(match.group("total"))
    prefix = match.group("prefix")
    width = len(match.group("index"))
    shards: list[Path] = []
    for idx in range(1, total + 1):
        candidate = path.parent / f"{prefix}-{idx:0{width}d}-of-{total:0{width}d}.gguf"
        if candidate.is_file():
            shards.append(candidate)
    return tuple(shards)


class PackedExpertProtocol:
    """Structural marker/contract for frozen packed 3D MoE expert parameters.

    Both :class:`actuator.adapters.loading.PackedMxfp4` and
    :class:`actuator.adapters.trl.fastpath.gguf_packed.ActuatorGGUFExpertParam` satisfy this
    duck-typed protocol:
    - ``logical_shape``: ``tuple[int, int, int]`` (``(E, dim0, dim1)`` as seen by the model)
    - ``dequantize(dtype=None) -> Tensor``: unpacks into a floating-point 3D tensor
    - optional ``is_packed_expert: bool = True`` attribute
    - optional ``compute_dtype`` attribute (defaults to ``bfloat16``)
    """


def is_packed_expert_param(value: Any) -> bool:
    """Return True for any frozen packed 3D MoE expert parameter (MXFP4 or packed GGUF)."""
    if value is None:
        return False
    if getattr(value, "is_packed_expert", False):
        return True
    # Duck-type match for PackedMxfp4 (loading.py) without importing torch.
    return (
        hasattr(value, "logical_shape")
        and callable(getattr(value, "dequantize", None))
        and hasattr(value, "scales")
    )


def packed_expert_logical_shape(value: Any) -> tuple[int, ...] | None:
    """Return the logical unpacked shape of a packed expert parameter, or ``None``."""
    shape = getattr(value, "logical_shape", None)
    if shape is None:
        return None
    return tuple(int(x) for x in shape)


def packed_expert_compute_dtype(value: Any, default: Any = None) -> Any:
    """Return the floating-point compute dtype associated with a packed expert parameter."""
    return getattr(value, "compute_dtype", None) or default


# Convenience re-export for JSON serialization checks.
def tier_specs_as_dicts(specs: Sequence[TensorTierSpec]) -> list[dict[str, Any]]:
    return [asdict(s) for s in specs]
