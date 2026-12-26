"""What packed-GGUF training, layer streaming and LoRA GGUF export agree on, without PyTorch."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from actuator.io.atomic import atomic_write_json

GGUF_BASE_MANIFEST = "actuator_gguf_base.json"
GGUF_SHARD_RE = re.compile(
    r"^(?P<prefix>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE
)
TierKind = Literal["vram", "ram", "ssd"]


def _tuples(raw: Mapping[str, Any]) -> dict[str, Any]:
    """A JSON object's values with its lists as tuples, as the frozen records here keep them."""
    return {key: tuple(value) if isinstance(value, list) else value for key, value in raw.items()}


@dataclass(frozen=True)
class FusedSliceSpec:
    """The rows several Hugging Face modules take in the one tensor llama.cpp keeps them in."""

    gguf_tensor: str
    hf_modules: tuple[str, ...]
    row_offsets: tuple[int, ...]
    row_counts: tuple[int, ...]
    total_rows: int


@dataclass(frozen=True)
class TensorTierSpec:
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
    """The packed GGUF a run trained on, and where each module's weight sits in it."""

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


def write_gguf_base_manifest(directory: str | Path, manifest: GgufBaseManifest) -> Path:
    file = Path(directory) / GGUF_BASE_MANIFEST
    return atomic_write_json(file, asdict(manifest), sort_keys=True, mode=0o644)


def read_gguf_base_manifest(path: str | Path) -> GgufBaseManifest | None:
    """The manifest at ``path`` or in that folder."""
    file = Path(path)
    file = file if file.name == GGUF_BASE_MANIFEST else file / GGUF_BASE_MANIFEST
    if not file.is_file():
        return None
    raw = _tuples(json.loads(file.read_text(encoding="utf-8")))
    slices = tuple(FusedSliceSpec(**_tuples(item)) for item in raw.pop("fused_slices", ()))
    return GgufBaseManifest(**raw, fused_slices=slices)


def expand_gguf_shard_patterns(gguf_file: str) -> tuple[str, ...]:
    """The pattern matching every shard of a repo's GGUF, given any one of them."""
    file = gguf_file.strip().lstrip("/")
    (folder, slash, name) = file.rpartition("/")
    shard = GGUF_SHARD_RE.match(name)
    if shard:
        file = f"{folder}{slash}{shard['prefix']}-?????-of-{shard['total']}.gguf"
    return (file,) if file else ()


def resolve_gguf_shard_paths(first_shard: str | Path) -> tuple[Path, ...]:
    """The files of the GGUF a shard belongs to, or of a folder of GGUFs, that exist."""
    path = Path(first_shard)
    if path.is_dir():
        return tuple(sorted(p for p in path.iterdir() if p.suffix.lower() == ".gguf"))
    files = [path]
    shard = GGUF_SHARD_RE.match(path.name)
    if shard:
        (prefix, total) = shard.group("prefix", "total")
        files = [
            path.with_name(f"{prefix}-{i:05d}-of-{total}.gguf") for i in range(1, int(total) + 1)
        ]
    return tuple(file for file in files if file.is_file())


def is_packed_expert_param(value: Any) -> bool:
    return value is not None and (
        bool(getattr(value, "is_packed_expert", False))
        or (
            hasattr(value, "logical_shape")
            and callable(getattr(value, "dequantize", None))
            and hasattr(value, "scales")
        )
    )


def packed_expert_logical_shape(value: Any) -> tuple[int, ...] | None:
    shape = getattr(value, "logical_shape", None)
    return None if shape is None else tuple(int(x) for x in shape)


def packed_expert_compute_dtype(value: Any, default: Any = None) -> Any:
    return getattr(value, "compute_dtype", None) or default
