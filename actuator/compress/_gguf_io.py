"""Pure-stdlib streaming GGUF v2/v3 reader, KV splicer, and atomic writer.

Supports inspecting and rewriting multi-gigabyte GGUF model files and importance
matrix (``imatrix.gguf``) files without loading untouched tensor payloads into
memory. All ggml quantization type names are canonical lowercase strings
(``"f32"``, ``"f16"``, ``"bf16"``, ``"q4_k"``, ``"q8_0"``, ``"iq1_s"``, ...).
"""

from __future__ import annotations

import hashlib
import math
import os
import struct
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from actuator.errors import ActuatorRefusal

__all__ = [
    "DEFAULT_ALIGNMENT",
    "GGMLTypeSpec",
    "GGML_TYPE_BY_NAME",
    "GGML_TYPE_INFO",
    "GGUFHeader",
    "GGUFKVEntry",
    "GGUFTensorInfo",
    "GGUF_MAGIC",
    "GGUF_VALUE_ARRAY",
    "GGUF_VALUE_BOOL",
    "GGUF_VALUE_FLOAT_32",
    "GGUF_VALUE_FLOAT_64",
    "GGUF_VALUE_SIGNED_16",
    "GGUF_VALUE_SIGNED_32",
    "GGUF_VALUE_SIGNED_64",
    "GGUF_VALUE_SIGNED_8",
    "GGUF_VALUE_STRING",
    "GGUF_VALUE_UNSIGNED_16",
    "GGUF_VALUE_UNSIGNED_32",
    "GGUF_VALUE_UNSIGNED_64",
    "GGUF_VALUE_UNSIGNED_8",
    "TensorSliceSource",
    "UNQUANTIZED_TYPES",
    "align_up",
    "decode_kv_value",
    "encode_kv_value",
    "ggml_type_spec",
    "kv_get",
    "read_gguf_header",
    "sha256_file",
    "splice_kv_entries",
    "splice_u32_kvs",
    "tensor_nbytes",
    "tensor_row_bytes",
    "write_gguf_atomic",
]

GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32
_STREAM_CHUNK = 8 * 1024 * 1024

# GGUF metadata value type tags (gguf specification v2/v3).
GGUF_VALUE_UNSIGNED_8 = 0
GGUF_VALUE_SIGNED_8 = 1
GGUF_VALUE_UNSIGNED_16 = 2
GGUF_VALUE_SIGNED_16 = 3
GGUF_VALUE_UNSIGNED_32 = 4
GGUF_VALUE_SIGNED_32 = 5
GGUF_VALUE_FLOAT_32 = 6
GGUF_VALUE_BOOL = 7
GGUF_VALUE_STRING = 8
GGUF_VALUE_ARRAY = 9
GGUF_VALUE_UNSIGNED_64 = 10
GGUF_VALUE_SIGNED_64 = 11
GGUF_VALUE_FLOAT_64 = 12

_SCALAR_FMT: dict[int, tuple[str, int]] = {
    GGUF_VALUE_UNSIGNED_8: ("<B", 1),
    GGUF_VALUE_SIGNED_8: ("<b", 1),
    GGUF_VALUE_UNSIGNED_16: ("<H", 2),
    GGUF_VALUE_SIGNED_16: ("<h", 2),
    GGUF_VALUE_UNSIGNED_32: ("<I", 4),
    GGUF_VALUE_SIGNED_32: ("<i", 4),
    GGUF_VALUE_FLOAT_32: ("<f", 4),
    GGUF_VALUE_BOOL: ("<?", 1),
    GGUF_VALUE_UNSIGNED_64: ("<Q", 8),
    GGUF_VALUE_SIGNED_64: ("<q", 8),
    GGUF_VALUE_FLOAT_64: ("<d", 8),
}


@dataclass(frozen=True)
class GGMLTypeSpec:
    """Layout metadata for a ggml tensor storage type."""

    type_id: int
    name: str
    block_size: int
    block_bytes: int


# Canonical ggml tensor types (ggml.h / llama.cpp b11669).
GGML_TYPE_INFO: dict[int, GGMLTypeSpec] = {
    spec.type_id: spec
    for spec in (
        GGMLTypeSpec(0, "f32", 1, 4),
        GGMLTypeSpec(1, "f16", 1, 2),
        GGMLTypeSpec(2, "q4_0", 32, 18),
        GGMLTypeSpec(3, "q4_1", 32, 20),
        GGMLTypeSpec(6, "q5_0", 32, 22),
        GGMLTypeSpec(7, "q5_1", 32, 24),
        GGMLTypeSpec(8, "q8_0", 32, 34),
        GGMLTypeSpec(9, "q8_1", 32, 36),
        GGMLTypeSpec(10, "q2_k", 256, 84),
        GGMLTypeSpec(11, "q3_k", 256, 110),
        GGMLTypeSpec(12, "q4_k", 256, 144),
        GGMLTypeSpec(13, "q5_k", 256, 176),
        GGMLTypeSpec(14, "q6_k", 256, 210),
        GGMLTypeSpec(15, "q8_k", 256, 292),
        GGMLTypeSpec(16, "iq2_xxs", 256, 66),
        GGMLTypeSpec(17, "iq2_xs", 256, 74),
        GGMLTypeSpec(18, "iq3_xxs", 256, 98),
        GGMLTypeSpec(19, "iq1_s", 256, 50),
        GGMLTypeSpec(20, "iq4_nl", 32, 18),
        GGMLTypeSpec(21, "iq3_s", 256, 110),
        GGMLTypeSpec(22, "iq2_s", 256, 82),
        GGMLTypeSpec(23, "iq4_xs", 256, 136),
        GGMLTypeSpec(24, "i8", 1, 1),
        GGMLTypeSpec(25, "i16", 1, 2),
        GGMLTypeSpec(26, "i32", 1, 4),
        GGMLTypeSpec(27, "i64", 1, 8),
        GGMLTypeSpec(28, "f64", 1, 8),
        GGMLTypeSpec(29, "iq1_m", 256, 56),
        GGMLTypeSpec(30, "bf16", 1, 2),
        GGMLTypeSpec(34, "tq1_0", 256, 54),
        GGMLTypeSpec(35, "tq2_0", 256, 66),
        GGMLTypeSpec(39, "mxfp4", 32, 17),
        GGMLTypeSpec(40, "nvfp4", 64, 36),
        GGMLTypeSpec(41, "q1_0", 128, 18),
        GGMLTypeSpec(42, "q2_0", 64, 18),
        GGMLTypeSpec(43, "f8_e4m3", 1, 1),
        GGMLTypeSpec(143, "ptq1_0", 128, 28),
    )
}

GGML_TYPE_BY_NAME: dict[str, GGMLTypeSpec] = {
    spec.name: spec for spec in GGML_TYPE_INFO.values()
}

UNQUANTIZED_TYPES: frozenset[int] = frozenset({0, 1, 30})
"""ggml type IDs representing unquantized floating-point tensors (``f32``, ``f16``, ``bf16``)."""


def align_up(offset: int, alignment: int = DEFAULT_ALIGNMENT) -> int:
    """Round ``offset`` up to the next multiple of ``alignment``."""
    if alignment <= 1:
        return offset
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def ggml_type_spec(ggml_type: int | str) -> GGMLTypeSpec:
    """Resolve a ggml type ID or lowercase type name to its :class:`GGMLTypeSpec`."""
    if isinstance(ggml_type, int):
        spec = GGML_TYPE_INFO.get(ggml_type)
        if spec is None:
            raise ActuatorRefusal(
                f"Unsupported ggml tensor type id {ggml_type}.",
                code="incompatible_block",
                facts={"ggml_type": ggml_type},
            )
        return spec
    key = str(ggml_type).strip().lower()
    spec = GGML_TYPE_BY_NAME.get(key)
    if spec is None:
        raise ActuatorRefusal(
            f"Unsupported ggml tensor type {ggml_type!r}.",
            code="incompatible_block",
            facts={"ggml_type": key},
        )
    return spec


def tensor_row_bytes(cols: int, ggml_type: int | str) -> int:
    """Return byte length of one contiguous row of ``cols`` elements."""
    spec = ggml_type_spec(ggml_type)
    if cols < 0 or cols % spec.block_size != 0:
        raise ActuatorRefusal(
            f"Row width {cols} is not divisible by {spec.name} block size {spec.block_size}.",
            code="incompatible_block",
            facts={"cols": cols, "ggml_type": spec.name, "block_size": spec.block_size},
        )
    return (cols // spec.block_size) * spec.block_bytes


def tensor_nbytes(dims: Sequence[int], ggml_type: int | str) -> int:
    """Return total byte size of a tensor with GGUF dimensions ``dims``."""
    if not dims:
        return 0
    row_bytes = tensor_row_bytes(int(dims[0]), ggml_type)
    n_rows = math.prod(int(d) for d in dims[1:]) if len(dims) > 1 else 1
    return row_bytes * n_rows


@dataclass(frozen=True)
class GGUFKVEntry:
    """Raw GGUF metadata key-value entry preserving exact serialized value bytes."""

    key: str
    value_type: int
    raw_value: bytes

    def decode(self) -> Any:
        """Decode ``raw_value`` into a native Python object."""
        return decode_kv_value(self.value_type, self.raw_value)


@dataclass(frozen=True)
class GGUFTensorInfo:
    """Metadata for one tensor inside a GGUF file."""

    name: str
    dims: tuple[int, ...]
    ggml_type: int
    offset: int
    nbytes: int

    @property
    def type_name(self) -> str:
        spec = GGML_TYPE_INFO.get(self.ggml_type)
        return spec.name if spec is not None else f"unknown_{self.ggml_type}"


@dataclass(frozen=True)
class GGUFHeader:
    """Parsed GGUF v2/v3 header, KV entries, and tensor directory."""

    path: Path
    version: int
    tensor_count: int
    kv_count: int
    alignment: int
    data_offset: int
    kv_entries: tuple[GGUFKVEntry, ...]
    tensors: tuple[GGUFTensorInfo, ...]
    kv_map: Mapping[str, GGUFKVEntry]
    tensor_map: Mapping[str, GGUFTensorInfo]

    def tensor_abs_offset(self, tensor: GGUFTensorInfo | str) -> int:
        """Return absolute file byte offset of ``tensor``."""
        info = self.tensor_map[tensor] if isinstance(tensor, str) else tensor
        return self.data_offset + info.offset


@dataclass(frozen=True)
class TensorSliceSource:
    """Reference to an existing file byte range streamed without full buffering."""

    path: Path
    abs_offset: int
    nbytes: int


TensorPayload = TensorSliceSource | bytes | bytearray | memoryview | Callable[[BinaryIO], int]


def _read_exact(stream: BinaryIO, n: int) -> bytes:
    buf = stream.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected end of GGUF file (wanted {n} bytes, got {len(buf)}).")
    return buf


def _read_string(stream: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(stream, 8))
    return _read_exact(stream, length).decode("utf-8")


def _read_raw_value(stream: BinaryIO, value_type: int) -> bytes:
    scalar = _SCALAR_FMT.get(value_type)
    if scalar is not None:
        return _read_exact(stream, scalar[1])
    if value_type == GGUF_VALUE_STRING:
        len_bytes = _read_exact(stream, 8)
        (length,) = struct.unpack("<Q", len_bytes)
        return len_bytes + _read_exact(stream, length)
    if value_type == GGUF_VALUE_ARRAY:
        head = _read_exact(stream, 12)
        elem_type, count = struct.unpack("<IQ", head)
        elem_scalar = _SCALAR_FMT.get(elem_type)
        if elem_scalar is not None:
            return head + _read_exact(stream, count * elem_scalar[1])
        parts = [head]
        for _ in range(count):
            parts.append(_read_raw_value(stream, elem_type))
        return b"".join(parts)
    raise ValueError(f"Unsupported GGUF metadata value type {value_type}.")


def _decode_from_view(value_type: int, data: memoryview, pos: int) -> tuple[Any, int]:
    scalar = _SCALAR_FMT.get(value_type)
    if scalar is not None:
        fmt, size = scalar
        return struct.unpack_from(fmt, data, pos)[0], pos + size
    if value_type == GGUF_VALUE_STRING:
        (length,) = struct.unpack_from("<Q", data, pos)
        start = pos + 8
        end = start + length
        return bytes(data[start:end]).decode("utf-8"), end
    if value_type == GGUF_VALUE_ARRAY:
        elem_type, count = struct.unpack_from("<IQ", data, pos)
        cur = pos + 12
        elem_scalar = _SCALAR_FMT.get(elem_type)
        if elem_scalar is not None:
            fmt, size = elem_scalar
            if count == 0:
                return [], cur
            bulk_fmt = f"<{count}{fmt[1:]}"
            vals = list(struct.unpack_from(bulk_fmt, data, cur))
            return vals, cur + count * size
        items = []
        for _ in range(count):
            item, cur = _decode_from_view(elem_type, data, cur)
            items.append(item)
        return items, cur
    raise ValueError(f"Unsupported GGUF metadata value type {value_type}.")


def decode_kv_value(value_type: int, raw_value: bytes) -> Any:
    """Decode raw serialized GGUF KV bytes into a Python value."""
    val, _ = _decode_from_view(value_type, memoryview(raw_value), 0)
    return val


def encode_kv_value(value_type: int, value: Any) -> bytes:
    """Serialize a Python value into raw GGUF KV value bytes."""
    scalar = _SCALAR_FMT.get(value_type)
    if scalar is not None:
        return struct.pack(scalar[0], value)
    if value_type == GGUF_VALUE_STRING:
        encoded = str(value).encode("utf-8")
        return struct.pack("<Q", len(encoded)) + encoded
    if value_type == GGUF_VALUE_ARRAY:
        if not isinstance(value, tuple) or len(value) != 2:
            raise TypeError(
                "Array encoding requires a (elem_type, sequence) tuple."
            )
        elem_type, items = value
        items_list = list(items)
        head = struct.pack("<IQ", elem_type, len(items_list))
        elem_scalar = _SCALAR_FMT.get(elem_type)
        if elem_scalar is not None:
            if not items_list:
                return head
            return head + struct.pack(f"<{len(items_list)}{elem_scalar[0][1:]}", *items_list)
        return head + b"".join(encode_kv_value(elem_type, item) for item in items_list)
    raise ValueError(f"Unsupported GGUF metadata value type {value_type}.")


def read_gguf_header(path: str | Path) -> GGUFHeader:
    """Parse a GGUF v2/v3 file header, KV entries, and tensor directory."""
    file_path = Path(path)
    with file_path.open("rb") as fh:
        magic = _read_exact(fh, 4)
        if magic != GGUF_MAGIC:
            raise ActuatorRefusal(
                f"{file_path} is not a GGUF file (bad magic {magic!r}).",
                code="incompatible_block",
                facts={"path": str(file_path)},
            )
        (version,) = struct.unpack("<I", _read_exact(fh, 4))
        if version not in (2, 3):
            raise ActuatorRefusal(
                f"Unsupported GGUF version {version} in {file_path} (expected 2 or 3).",
                code="incompatible_block",
                facts={"path": str(file_path), "version": version},
            )
        tensor_count, kv_count = struct.unpack("<QQ", _read_exact(fh, 16))

        kv_entries: list[GGUFKVEntry] = []
        kv_map: dict[str, GGUFKVEntry] = {}
        for _ in range(kv_count):
            key = _read_string(fh)
            (value_type,) = struct.unpack("<I", _read_exact(fh, 4))
            raw_val = _read_raw_value(fh, value_type)
            entry = GGUFKVEntry(key=key, value_type=value_type, raw_value=raw_val)
            kv_entries.append(entry)
            kv_map[key] = entry

        alignment = DEFAULT_ALIGNMENT
        if "general.alignment" in kv_map:
            alignment = int(kv_map["general.alignment"].decode())
            if alignment <= 0:
                alignment = DEFAULT_ALIGNMENT

        tensors: list[GGUFTensorInfo] = []
        tensor_map: dict[str, GGUFTensorInfo] = {}
        for _ in range(tensor_count):
            name = _read_string(fh)
            (n_dims,) = struct.unpack("<I", _read_exact(fh, 4))
            dims = struct.unpack(f"<{n_dims}Q", _read_exact(fh, 8 * n_dims))
            ggml_type, rel_offset = struct.unpack("<IQ", _read_exact(fh, 12))
            nbytes = tensor_nbytes(dims, ggml_type)
            info = GGUFTensorInfo(
                name=name,
                dims=tuple(int(d) for d in dims),
                ggml_type=int(ggml_type),
                offset=int(rel_offset),
                nbytes=nbytes,
            )
            tensors.append(info)
            tensor_map[name] = info

        data_offset = align_up(fh.tell(), alignment)

    return GGUFHeader(
        path=file_path,
        version=version,
        tensor_count=tensor_count,
        kv_count=kv_count,
        alignment=alignment,
        data_offset=data_offset,
        kv_entries=tuple(kv_entries),
        tensors=tuple(tensors),
        kv_map=kv_map,
        tensor_map=tensor_map,
    )


def kv_get(header: GGUFHeader, key: str, default: Any = None) -> Any:
    """Return decoded metadata value for ``key``, or ``default`` when absent."""
    entry = header.kv_map.get(key)
    return default if entry is None else entry.decode()


def splice_u32_kvs(
    kv_entries: Sequence[GGUFKVEntry],
    updates: Mapping[str, int | Sequence[int]],
) -> list[GGUFKVEntry]:
    """Replace or append ``uint32`` scalar or array KV entries in order."""
    encoded: dict[str, GGUFKVEntry] = {}
    for key, val in updates.items():
        if isinstance(val, int) and not isinstance(val, bool):
            encoded[key] = GGUFKVEntry(
                key=key,
                value_type=GGUF_VALUE_UNSIGNED_32,
                raw_value=encode_kv_value(GGUF_VALUE_UNSIGNED_32, int(val)),
            )
        else:
            seq = [int(x) for x in val]  # type: ignore[union-attr]
            encoded[key] = GGUFKVEntry(
                key=key,
                value_type=GGUF_VALUE_ARRAY,
                raw_value=encode_kv_value(
                    GGUF_VALUE_ARRAY, (GGUF_VALUE_UNSIGNED_32, seq)
                ),
            )

    seen: set[str] = set()
    out: list[GGUFKVEntry] = []
    for entry in kv_entries:
        if entry.key in encoded:
            out.append(encoded[entry.key])
            seen.add(entry.key)
        else:
            out.append(entry)
    for key, entry in encoded.items():
        if key not in seen:
            out.append(entry)
    return out


def splice_kv_entries(
    kv_entries: Sequence[GGUFKVEntry],
    updates: Mapping[str, GGUFKVEntry | None],
) -> list[GGUFKVEntry]:
    """Replace, delete (when ``None``), or append arbitrary KV entries in order."""
    seen: set[str] = set()
    out: list[GGUFKVEntry] = []
    for entry in kv_entries:
        if entry.key in updates:
            seen.add(entry.key)
            replacement = updates[entry.key]
            if replacement is not None:
                out.append(replacement)
        else:
            out.append(entry)
    for key, replacement in updates.items():
        if key not in seen and replacement is not None:
            out.append(replacement)
    return out


def _stream_slice(out: BinaryIO, src: TensorSliceSource) -> int:
    remaining = src.nbytes
    written = 0
    with src.path.open("rb") as fh:
        fh.seek(src.abs_offset)
        while remaining > 0:
            chunk = fh.read(min(_STREAM_CHUNK, remaining))
            if not chunk:
                raise EOFError(
                    f"Short read streaming {src.path} at offset {src.abs_offset + written}."
                )
            out.write(chunk)
            written += len(chunk)
            remaining -= len(chunk)
    return written


def write_gguf_atomic(
    dst_path: str | Path,
    *,
    version: int,
    kv_entries: Sequence[GGUFKVEntry],
    tensors: Sequence[tuple[str, Sequence[int], int, TensorPayload]],
    alignment: int = DEFAULT_ALIGNMENT,
) -> Path:
    """Stream a complete GGUF file to ``dst_path`` atomically via ``.part`` + ``os.replace``.

    Each element of ``tensors`` is ``(name, dims, ggml_type, payload)``, where
    ``payload`` is a :class:`TensorSliceSource`, bytes-like buffer, or callable
    ``fn(stream) -> bytes_written``.
    """
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.parent / f".{dst.name}.{os.getpid()}.part"

    planned: list[tuple[str, tuple[int, ...], int, int, int, TensorPayload]] = []
    cur_offset = 0
    for name, dims, ggml_type, payload in tensors:
        dim_tuple = tuple(int(d) for d in dims)
        nbytes = tensor_nbytes(dim_tuple, ggml_type)
        rel_offset = align_up(cur_offset, alignment)
        planned.append((name, dim_tuple, int(ggml_type), rel_offset, nbytes, payload))
        cur_offset = rel_offset + nbytes

    try:
        with part.open("wb") as out:
            out.write(GGUF_MAGIC)
            out.write(struct.pack("<IQQ", int(version), len(planned), len(kv_entries)))

            for entry in kv_entries:
                key_bytes = entry.key.encode("utf-8")
                out.write(struct.pack("<Q", len(key_bytes)))
                out.write(key_bytes)
                out.write(struct.pack("<I", int(entry.value_type)))
                out.write(entry.raw_value)

            for name, dim_tuple, ggml_type, rel_offset, _nbytes, _payload in planned:
                name_bytes = name.encode("utf-8")
                out.write(struct.pack("<Q", len(name_bytes)))
                out.write(name_bytes)
                out.write(struct.pack("<I", len(dim_tuple)))
                out.write(struct.pack(f"<{len(dim_tuple)}Q", *dim_tuple))
                out.write(struct.pack("<IQ", ggml_type, rel_offset))

            header_end = out.tell()
            data_start = align_up(header_end, alignment)
            if data_start > header_end:
                out.write(b"\x00" * (data_start - header_end))

            for name, _dims, _ggml_type, rel_offset, expected_nbytes, payload in planned:
                target_pos = data_start + rel_offset
                cur_pos = out.tell()
                if target_pos > cur_pos:
                    out.write(b"\x00" * (target_pos - cur_pos))
                elif target_pos < cur_pos:
                    raise RuntimeError(
                        f"GGUF tensor {name!r} offset overlap ({cur_pos} > {target_pos})."
                    )

                if isinstance(payload, TensorSliceSource):
                    written = _stream_slice(out, payload)
                elif isinstance(payload, (bytes, bytearray, memoryview)):
                    out.write(payload)
                    written = len(payload)
                elif callable(payload):
                    written = int(payload(out))
                else:
                    raise TypeError(f"Unsupported tensor payload for {name!r}: {type(payload)}")

                if written != expected_nbytes:
                    raise RuntimeError(
                        f"Tensor {name!r} wrote {written} bytes, expected {expected_nbytes}."
                    )

            # The data section ends padded to the alignment, the last tensor included, as
            # gguf-py writes it: ggml's reader sums every tensor's padded size and, wherever it
            # loads tensor data (llama-quantize loading an imatrix), reads that many bytes.
            data_len = out.tell() - data_start
            if planned and align_up(data_len, alignment) > data_len:
                out.write(b"\x00" * (align_up(data_len, alignment) - data_len))

            out.flush()
            os.fsync(out.fileno())
        os.replace(part, dst)
    except BaseException:
        try:
            part.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return dst


def sha256_file(path: str | Path, *, chunk_size: int = _STREAM_CHUNK) -> str:
    """Compute hex SHA256 digest of ``path`` without loading it into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()
