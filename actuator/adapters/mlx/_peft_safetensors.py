"""Raw safetensors I/O, finiteness verification, and adapter tokenizer helpers for MLX PEFT."""

from __future__ import annotations

import json
import re
import shutil
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

_DTYPE_ELEMENT_BYTES: dict[str, int] = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8}
_FLOAT_DTYPE_BYTES: dict[str, int] = {
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "F64": 8,
}
_LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_FINITE_CHUNK_BYTES = 32 * 1024 * 1024

TOKENIZER_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "spiece.model",
    "chat_template.jinja",
    "chat_template.json",
    "sentencepiece.bpe.model",
)


def is_peft_adapter_dir(path: Path) -> bool:
    """Return True when ``path`` holds a standard PEFT LoRA adapter (no ``config.json``)."""
    cfg_p = path / "adapter_config.json"
    if (
        not path.is_dir()
        or not cfg_p.is_file()
        or (path / "config.json").is_file()
        or not (path / "adapter_model.safetensors").is_file()
    ):
        return False
    try:
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(cfg, dict) and isinstance(cfg.get("peft_type"), str)


def is_mlx_adapter_dir(path: Path) -> bool:
    """Return True when ``path`` holds an MLX-native LoRA adapter."""
    cfg_p = path / "adapter_config.json"
    if not path.is_dir() or not cfg_p.is_file() or not (path / "adapters.safetensors").is_file():
        return False
    try:
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(cfg, dict) and "peft_type" not in cfg


def _valid_int_list(val: Any, *, exact_len: int | None = None, non_neg: bool = False) -> bool:
    return (
        isinstance(val, list)
        and (exact_len is None or len(val) == exact_len)
        and all(
            isinstance(x, int) and not isinstance(x, bool) and (not non_neg or x >= 0) for x in val
        )
    )


def _read_safetensors_raw(
    path: Path,
) -> tuple[dict[str, tuple[str, tuple[int, ...], bytes]], dict[str, Any]]:
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ActuatorRefusal(f"Adapter weights file {path} is truncated (fewer than 8 bytes).")
    (header_len,) = struct.unpack("<Q", raw[:8])
    data_start = 8 + header_len
    if header_len <= 0 or data_start > len(raw):
        raise ActuatorRefusal(
            f"Adapter weights file {path} has an invalid safetensors header length ({header_len})."
        )
    try:
        header = json.loads(raw[8:data_start].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ActuatorRefusal(
            f"Adapter weights file {path} has unreadable JSON header: {exc}"
        ) from None
    if not isinstance(header, dict):
        raise ActuatorRefusal(f"Adapter weights file {path} has a non-object safetensors header.")
    meta = dict(header["__metadata__"]) if isinstance(header.get("__metadata__"), dict) else {}
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    data_len = len(raw) - data_start
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise ActuatorRefusal(f"Malformed tensor entry {name!r} in {path}.")
        shape_raw = info.get("shape")
        offsets = info.get("data_offsets")
        if not _valid_int_list(shape_raw, non_neg=True) or not _valid_int_list(
            offsets, exact_len=2
        ):
            raise ActuatorRefusal(f"Malformed shape/offsets for tensor {name!r} in {path}.")
        start = int(offsets[0])
        end = int(offsets[1])
        if start < 0 or end < start or end > data_len:
            raise ActuatorRefusal(
                f"Out-of-bounds tensor offsets [{start}, {end}] for {name!r} in {path}."
            )
        tensors[name] = (
            str(info.get("dtype") or ""),
            tuple(int(d) for d in shape_raw),
            raw[data_start + start : data_start + end],
        )
    return tensors, meta


def _write_safetensors_raw(
    path: Path,
    tensors: Mapping[str, tuple[str, tuple[int, ...], bytes]],
    *,
    metadata: Mapping[str, str] | None = None,
) -> None:
    header: dict[str, Any] = (
        {"__metadata__": {str(k): str(v) for k, v in metadata.items()}} if metadata else {}
    )
    chunks = []
    offset = 0
    for name in sorted(tensors):
        dtype_code, shape, payload = tensors[name]
        end = offset + len(payload)
        header[name] = {"dtype": dtype_code, "shape": list(shape), "data_offsets": [offset, end]}
        chunks.append(payload)
        offset = end
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((-len(hb)) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(struct.pack("<Q", len(hb)))
        stream.write(hb)
        for chunk in chunks:
            stream.write(chunk)


def _transpose_2d_raw(
    name: str, dtype_code: str, shape: tuple[int, ...], payload: bytes
) -> tuple[tuple[int, int], bytes]:
    import numpy as np

    if len(shape) != 2:
        raise ActuatorRefusal(f"Expected 2D LoRA matrix for {name!r}, got shape {shape}.")
    elem_bytes = _DTYPE_ELEMENT_BYTES.get(dtype_code)
    if elem_bytes is None:
        raise ActuatorRefusal(
            (
                f"Unsupported LoRA tensor dtype {dtype_code!r} for {name!r} (supported: "
                f"{', '.join(sorted(_DTYPE_ELEMENT_BYTES))})."
            )
        )
    rows, cols = shape
    if len(payload) != rows * cols * elem_bytes:
        raise ActuatorRefusal(
            (
                f"Tensor {name!r} byte length ({len(payload)}) does not match shape {shape} "
                f"and dtype {dtype_code}."
            )
        )
    arr = np.frombuffer(
        payload, dtype={2: np.uint16, 4: np.uint32, 8: np.uint64}[elem_bytes]
    ).reshape(rows, cols)
    return (cols, rows), np.ascontiguousarray(arr.T).tobytes()


def _collect_safetensors_shards(directory: Path) -> list[Path]:
    shards: list[Path] = []
    idx_p = directory / "model.safetensors.index.json"
    if idx_p.is_file():
        try:
            doc = json.loads(idx_p.read_text(encoding="utf-8"))
            wmap = doc.get("weight_map") if isinstance(doc, dict) else None
            if isinstance(wmap, dict):
                seen: set[str] = set()
                for rel in wmap.values():
                    if (isinstance(rel, str)) and (rel not in seen):
                        cand = directory / rel
                        if cand.is_file():
                            seen.add(rel)
                            shards.append(cand)
        except (OSError, ValueError):
            shards = []
    if not shards:
        shards = sorted(directory.glob("model*.safetensors"))
    return shards or sorted(
        p for p in directory.glob("*.safetensors") if p.name != "adapters.safetensors"
    )


def _read_safetensors_header(file: Path) -> tuple[dict[str, Any], int, int]:
    try:
        file_size = file.stat().st_size
    except OSError as exc:
        raise ActuatorRefusal(f"Weight shard {file} cannot be read: {exc}") from None
    if file_size < 8:
        raise ActuatorRefusal(f"Weight shard {file} is truncated (fewer than 8 bytes).")
    try:
        with file.open("rb") as stream:
            raw_len = stream.read(8)
            if len(raw_len) < 8:
                raise ActuatorRefusal(f"Weight shard {file} is truncated.")
            (size,) = struct.unpack("<Q", raw_len)
            data_start = 8 + size
            if size <= 0 or data_start > file_size:
                raise ActuatorRefusal(
                    f"Weight shard {file} has invalid safetensors header length ({size} bytes)."
                )
            raw_header = stream.read(size)
    except OSError as exc:
        raise ActuatorRefusal(f"Weight shard {file} cannot be read: {exc}") from None
    if len(raw_header) != size:
        raise ActuatorRefusal(f"Weight shard {file} has a truncated safetensors header.")
    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ActuatorRefusal(
            f"Weight shard {file} has a corrupt safetensors JSON header: {exc}"
        ) from None
    if not isinstance(header, dict):
        raise ActuatorRefusal(f"Weight shard {file} has a non-object safetensors header.")
    return header, data_start, file_size


def base_tensor_shapes(directory: Path) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {}
    for file in _collect_safetensors_shards(directory):
        header, _, _ = _read_safetensors_header(file)
        for key, info in header.items():
            if (
                key != "__metadata__"
                and isinstance(info, dict)
                and _valid_int_list(info.get("shape"))
            ):
                shapes[key] = tuple(int(d) for d in info["shape"])
    return shapes


def _chunk_has_non_finite(dtype_code: str, chunk: bytes) -> bool:
    import numpy as np

    if not chunk:
        return False
    masks = {
        "BF16": ("<u2", np.uint16(0x7F80)),
        "F16": ("<u2", np.uint16(0x7C00)),
        "F32": ("<u4", np.uint32(0x7F800000)),
        "F64": ("<u8", np.uint64(0x7FF0000000000000)),
        "F8_E5M2": (np.uint8, np.uint8(0x7C)),
        "F8_E4M3": (np.uint8, np.uint8(0x7F)),
    }
    spec = masks.get(dtype_code)
    if spec is None:
        return False
    arr = np.frombuffer(chunk, dtype=spec[0])
    return bool(np.any((arr & spec[1]) == spec[1]))


def _check_shard_finite(file: Path, bad: list[str]) -> None:
    header, data_start, file_size = _read_safetensors_header(file)
    data_len = file_size - data_start
    with file.open("rb") as stream:
        for name, info in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(info, dict):
                raise ActuatorRefusal(f"Malformed tensor entry {name!r} in {file}.")
            dtype_code = str(info.get("dtype") or "")
            eb = _FLOAT_DTYPE_BYTES.get(dtype_code)
            if eb is None:
                continue
            offsets = info.get("data_offsets")
            if not _valid_int_list(offsets, exact_len=2):
                raise ActuatorRefusal(f"Malformed data_offsets for tensor {name!r} in {file}.")
            start = int(offsets[0])
            end = int(offsets[1])
            if start < 0 or end < start or end > data_len or (end - start) % eb != 0:
                raise ActuatorRefusal(
                    (
                        f"Invalid tensor offsets [{start}, {end}] for {name!r} ({dtype_code}) "
                        f"in {file}."
                    )
                )
            rem = end - start
            stream.seek(data_start + start)
            while rem > 0:
                to_read = min(rem, _FINITE_CHUNK_BYTES)
                chunk = stream.read(to_read)
                if len(chunk) != to_read:
                    raise ActuatorRefusal(
                        f"Unexpected EOF while verifying tensor {name!r} in {file}."
                    )
                if _chunk_has_non_finite(dtype_code, chunk):
                    bad.append(f"{name} ({dtype_code} in {file.name})")
                    break
                rem -= to_read
            if len(bad) >= 4:
                return


def verify_safetensors_finite(directory: Path) -> None:
    """Verify every floating-point tensor across all safetensors shards is finite."""
    shards = _collect_safetensors_shards(Path(directory))
    if not shards:
        raise ActuatorRefusal(
            (
                f"Fused checkpoint directory {directory} contains no safetensors weight "
                "shards. Nothing was exported."
            )
        )
    bad: list[str] = []
    for file in shards:
        _check_shard_finite(file, bad)
        if len(bad) >= 4:
            break
    if bad:
        raise ActuatorRefusal(
            (
                "Fused checkpoint contains non-finite (NaN or Inf) weights in "
                f"{', '.join(bad[:4])}. Refusing to publish corrupted weights. Nothing was "
                "exported."
            ),
            code="non_finite_weights",
            facts={"tensors": bad},
        )


def _base_num_layers(base_dir: Path, base_shapes: Mapping[str, tuple[int, ...]]) -> int | None:
    cfg_p = base_dir / "config.json"
    if cfg_p.is_file():
        try:
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cfg = {}
        if isinstance(cfg, dict):
            for sec in (cfg.get("text_config"), cfg):
                if isinstance(sec, dict):
                    v = sec.get("num_hidden_layers")
                    if (isinstance(v, int)) and (not isinstance(v, bool)) and (v > 0):
                        return v
    idxs = [int(m.group(1)) for n in base_shapes if (m := _LAYER_INDEX_RE.search(n))]
    return max(idxs) + 1 if idxs else None


def _copy_tokenizer_files(src_dir: Path, dst_dir: Path) -> list[str]:
    copied: list[str] = []
    for fname in TOKENIZER_FILES:
        src = src_dir / fname
        if src.is_file():
            dst = dst_dir / fname
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            shutil.copyfile(src, dst)
            copied.append(fname)
    return copied


def overlay_adapter_tokenizer(adapter_dir: Path, target_dir: Path) -> list[str]:
    """Copy adapter tokenizer files onto ``target_dir`` without letting base jinja shadow custom templates."""
    copied = _copy_tokenizer_files(adapter_dir, target_dir)
    adp_cfg = adapter_dir / "tokenizer_config.json"
    if (
        adp_cfg.is_file()
        and not (adapter_dir / "chat_template.jinja").is_file()
        and (target_dir / "chat_template.jinja").is_file()
    ):
        try:
            cfg = json.loads(adp_cfg.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cfg = {}
        if isinstance(cfg, dict) and cfg.get("chat_template"):
            (target_dir / "chat_template.jinja").unlink(missing_ok=True)
    return copied


def has_non_mlx_quantization(config: Any) -> str | None:
    if not isinstance(config, Mapping):
        return None
    secs = [config, *(s for s in (config.get("text_config"),) if isinstance(s, Mapping))]
    for sec in secs:
        qc = sec.get("quantization_config")
        if not isinstance(qc, Mapping):
            continue
        if qc.get("quant_method"):
            return str(qc["quant_method"])
        if qc.get("load_in_4bit") or qc.get("load_in_8bit"):
            return "bitsandbytes"
    return None


def _strip_peft_prefix(key: str) -> str:
    cur = key
    while cur.startswith("base_model.model."):
        cur = cur.removeprefix("base_model.model.")
    return cur.removeprefix("base_model.")
