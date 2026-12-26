"""Read a GGUF file's metadata and tensor table, and write a changed copy of it."""

from __future__ import annotations

import math
import os
import struct
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from actuator.errors import ActuatorRefusal
from actuator.io.safe_tree import sha256_file as sha256_file

GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32
_STREAM_CHUNK = 8 * 1024 * 1024
GGUF_VALUE_UNSIGNED_32 = 4
GGUF_VALUE_SIGNED_32 = 5
GGUF_VALUE_FLOAT_32 = 6
GGUF_VALUE_STRING = 8
GGUF_VALUE_ARRAY = 9
GGUF_VALUE_UNSIGNED_64 = 10
_SCALARS = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}


@dataclass(frozen=True)
class GGMLTypeSpec:
    type_id: int
    name: str
    block_size: int
    block_bytes: int


_RAW_GGML_SPECS = (
    (0, "f32", 1, 4),
    (1, "f16", 1, 2),
    (2, "q4_0", 32, 18),
    (3, "q4_1", 32, 20),
    (6, "q5_0", 32, 22),
    (7, "q5_1", 32, 24),
    (8, "q8_0", 32, 34),
    (9, "q8_1", 32, 36),
    (10, "q2_k", 256, 84),
    (11, "q3_k", 256, 110),
    (12, "q4_k", 256, 144),
    (13, "q5_k", 256, 176),
    (14, "q6_k", 256, 210),
    (15, "q8_k", 256, 292),
    (16, "iq2_xxs", 256, 66),
    (17, "iq2_xs", 256, 74),
    (18, "iq3_xxs", 256, 98),
    (19, "iq1_s", 256, 50),
    (20, "iq4_nl", 32, 18),
    (21, "iq3_s", 256, 110),
    (22, "iq2_s", 256, 82),
    (23, "iq4_xs", 256, 136),
    (24, "i8", 1, 1),
    (25, "i16", 1, 2),
    (26, "i32", 1, 4),
    (27, "i64", 1, 8),
    (28, "f64", 1, 8),
    (29, "iq1_m", 256, 56),
    (30, "bf16", 1, 2),
    (34, "tq1_0", 256, 54),
    (35, "tq2_0", 256, 66),
    (39, "mxfp4", 32, 17),
    (40, "nvfp4", 64, 36),
    (41, "q1_0", 128, 18),
    (42, "q2_0", 64, 18),
    (43, "f8_e4m3", 1, 1),
    (143, "ptq1_0", 128, 28),
)
GGML_TYPE_INFO = {row[0]: GGMLTypeSpec(*row) for row in _RAW_GGML_SPECS}
GGML_TYPE_BY_NAME = {spec.name: spec for spec in GGML_TYPE_INFO.values()}
UNQUANTIZED_TYPES = frozenset({0, 1, 30})


def align_up(offset: int, alignment: int = DEFAULT_ALIGNMENT) -> int:
    return -(-offset // max(alignment, 1)) * max(alignment, 1)


def tensor_nbytes(dims: Sequence[int], ggml_type: int | str) -> int:
    """A tensor's size, for a type's id or name; ``dims`` starts with the row width, as GGUF does."""
    known = GGML_TYPE_INFO if isinstance(ggml_type, int) else GGML_TYPE_BY_NAME
    spec = known.get(ggml_type)
    if spec is None:
        raise ActuatorRefusal(f"Unsupported ggml type {ggml_type!r}.", code="incompatible_block")
    if not dims:
        return 0
    if dims[0] % spec.block_size:
        raise ActuatorRefusal(
            f"Row width {dims[0]} not divisible by {spec.name} block size {spec.block_size}.",
            code="incompatible_block",
        )
    return math.prod(dims) // spec.block_size * spec.block_bytes


@dataclass(frozen=True)
class GGUFKVEntry:
    key: str
    value_type: int
    raw_value: bytes

    def decode(self) -> Any:
        return _decode(self.value_type, self.raw_value, 0)[0]


@dataclass(frozen=True)
class GGUFTensorInfo:
    name: str
    dims: tuple[int, ...]
    ggml_type: int
    offset: int
    nbytes: int

    @property
    def type_name(self) -> str:
        return GGML_TYPE_INFO[self.ggml_type].name


def as_floats(values: Any) -> Any:
    """``GGUFHeader.array``'s values as float32."""
    import numpy as np

    if values.dtype.kind == "u":
        return (values.astype(np.uint32) << 16).view(np.float32)
    return values.astype(np.float32)


@dataclass(frozen=True)
class GGUFHeader:
    path: Path
    version: int
    alignment: int
    data_offset: int
    kv_map: Mapping[str, GGUFKVEntry]
    tensor_map: Mapping[str, GGUFTensorInfo]

    @property
    def tensors(self) -> tuple[GGUFTensorInfo, ...]:
        return tuple(self.tensor_map.values())

    @property
    def tensor_count(self) -> int:
        return len(self.tensor_map)

    @property
    def kv_entries(self) -> tuple[GGUFKVEntry, ...]:
        return tuple(self.kv_map.values())

    def tensor_abs_offset(self, tensor: GGUFTensorInfo | str) -> int:
        info = self.tensor_map[tensor] if isinstance(tensor, str) else tensor
        return self.data_offset + info.offset

    def array(self, tensor: GGUFTensorInfo) -> Any:
        """An unquantized tensor's values, mapped from the file; bf16 stays as its raw bits."""
        import numpy as np

        dtype = {"f32": "<f4", "f16": "<f2", "bf16": "<u2"}[tensor.type_name]
        start = self.tensor_abs_offset(tensor)
        return np.memmap(self.path, dtype, mode="r", offset=start, shape=tensor.dims[::-1])


# What a tensor is written from: its bytes, or a function that writes them.
TensorPayload = bytes | Callable[[BinaryIO], None]
NewTensor = tuple[str, Sequence[int], int, TensorPayload]


def _take(fh: BinaryIO, size: int) -> bytes:
    data = fh.read(size)
    if len(data) != size:
        raise EOFError(f"Unexpected EOF in GGUF (wanted {size}B, got {len(data)}B).")
    return data


def _unpack(fh: BinaryIO, fmt: str) -> tuple[Any, ...]:
    return struct.unpack(f"<{fmt}", _take(fh, struct.calcsize(f"<{fmt}")))


def _read_str(fh: BinaryIO) -> str:
    return _take(fh, *_unpack(fh, "Q")).decode("utf-8")


def _raw_value(fh: BinaryIO, kind: int) -> bytes:
    """One metadata value as it stands in the file."""
    if kind in _SCALARS:
        return _take(fh, struct.calcsize(_SCALARS[kind]))
    if kind == GGUF_VALUE_STRING:
        size = _take(fh, 8)
        return size + _take(fh, *struct.unpack("<Q", size))
    if kind != GGUF_VALUE_ARRAY:
        raise ValueError(f"Unsupported GGUF KV value type {kind}.")
    head = _take(fh, 12)
    (of, count) = struct.unpack("<IQ", head)
    if of in _SCALARS:
        return head + _take(fh, count * struct.calcsize(_SCALARS[of]))
    return head + b"".join(_raw_value(fh, of) for _ in range(count))


def _decode(kind: int, data: bytes, at: int) -> tuple[Any, int]:
    """The value at ``at``, and where the next one starts."""
    if kind in _SCALARS:
        (value,) = struct.unpack_from(f"<{_SCALARS[kind]}", data, at)
        return value, at + struct.calcsize(_SCALARS[kind])
    if kind == GGUF_VALUE_STRING:
        end = at + 8 + struct.unpack_from("<Q", data, at)[0]
        return data[at + 8 : end].decode("utf-8"), end
    (of, count) = struct.unpack_from("<IQ", data, at)
    at += 12
    if of in _SCALARS:
        fmt = f"<{count}{_SCALARS[of]}"
        return list(struct.unpack_from(fmt, data, at)), at + struct.calcsize(fmt)
    items: list[Any] = []
    for _ in range(count):
        (item, at) = _decode(of, data, at)
        items.append(item)
    return items, at


def _encode(kind: int, value: Any) -> bytes:
    if kind in _SCALARS:
        return struct.pack(f"<{_SCALARS[kind]}", value)
    if kind == GGUF_VALUE_STRING:
        text = str(value).encode("utf-8")
        return struct.pack("<Q", len(text)) + text
    (of, items) = value
    head = struct.pack("<IQ", of, len(items))
    if of in _SCALARS:
        return head + struct.pack(f"<{len(items)}{_SCALARS[of]}", *items)
    return head + b"".join(_encode(of, item) for item in items)


def kv_entry(key: str, kind: int, value: Any) -> GGUFKVEntry:
    """A metadata entry; an array's value is its element type and its items."""
    return GGUFKVEntry(key, kind, _encode(kind, value))


def read_gguf_header(path: str | Path) -> GGUFHeader:
    path = Path(path)
    with path.open("rb") as fh:
        magic = _take(fh, 4)
        if magic != GGUF_MAGIC:
            raise ActuatorRefusal(
                f"{path} is not a GGUF file (bad magic {magic!r}).", code="incompatible_block"
            )
        (version, tensor_count, kv_count) = _unpack(fh, "IQQ")
        if version not in (2, 3):
            raise ActuatorRefusal(
                f"Unsupported GGUF version {version} in {path}.", code="incompatible_block"
            )
        kvs: dict[str, GGUFKVEntry] = {}
        for _ in range(kv_count):
            key = _read_str(fh)
            (kind,) = _unpack(fh, "I")
            kvs[key] = GGUFKVEntry(key, kind, _raw_value(fh, kind))
        tensors: dict[str, GGUFTensorInfo] = {}
        for _ in range(tensor_count):
            name = _read_str(fh)
            dims = _unpack(fh, "{}Q".format(*_unpack(fh, "I")))
            (kind, offset) = _unpack(fh, "IQ")
            tensors[name] = GGUFTensorInfo(name, dims, kind, offset, tensor_nbytes(dims, kind))
        aligned = kvs.get("general.alignment")
        alignment = (aligned.decode() if aligned else 0) or DEFAULT_ALIGNMENT
        return GGUFHeader(path, version, alignment, align_up(fh.tell(), alignment), kvs, tensors)


def kv_get(header: GGUFHeader, key: str, default: Any = None) -> Any:
    entry = header.kv_map.get(key)
    return default if entry is None else entry.decode()


def _copy(path: Path, start: int, size: int, picks: Sequence[int] = (0,)) -> TensorPayload:
    """Writes the ``size``-byte pieces numbered ``picks``, counted from ``start`` in ``path``."""

    def write(out: BinaryIO) -> None:
        with path.open("rb") as fh:
            for pick in picks:
                fh.seek(start + pick * size)
                left = size
                while left:
                    left -= out.write(_take(fh, min(_STREAM_CHUNK, left)))

    return write


def _kept(hdr: GGUFHeader, info: GGUFTensorInfo, axes: Mapping[int, Sequence[int]]) -> NewTensor:
    """``info`` with only the listed entries of each axis; 0 is GGUF's first, innermost, axis."""
    start = hdr.tensor_abs_offset(info)
    dims = tuple(len(axes[i]) if i in axes else size for i, size in enumerate(info.dims))
    if not axes:
        return info.name, dims, info.ggml_type, _copy(hdr.path, start, info.nbytes)
    outer = len(dims) - 1
    if set(axes) == {outer}:
        payload = _copy(hdr.path, start, info.nbytes // info.dims[outer], axes[outer])
        return info.name, dims, info.ggml_type, payload

    def write(out: BinaryIO) -> None:
        values = hdr.array(info)
        for axis, picks in axes.items():
            values = values.take(picks, axis=outer - axis)
        out.write(values.tobytes())

    return info.name, dims, info.ggml_type, write


def rewrite_gguf(
    hdr: GGUFHeader,
    dst: str | Path,
    *,
    kv: Mapping[str, tuple[int, Any]] | None = None,
    keep: Mapping[str, Mapping[int, Sequence[int]]] | None = None,
    drop: Collection[str] = (),
    replace: Mapping[str, GGUFHeader] | None = None,
) -> Path:
    """Copy ``hdr``'s file with ``kv`` set, tensors in ``keep`` cut down, ``replace`` swapped from
    another GGUF, and those in ``drop`` gone. Everything else is copied byte for byte."""
    changed = {key: kv_entry(key, *value) for key, value in (kv or {}).items()}
    tensors = [
        _kept(replace[t.name], replace[t.name].tensor_map[t.name], {})
        if replace and t.name in replace
        else _kept(hdr, t, (keep or {}).get(t.name, {}))
        for t in hdr.tensors
        if t.name not in drop
    ]
    return write_gguf_atomic(
        dst,
        version=hdr.version,
        kv_entries=[*{**hdr.kv_map, **changed}.values()],
        tensors=tensors,
        alignment=hdr.alignment,
    )


def write_gguf_atomic(
    dst_path: str | Path,
    *,
    kv_entries: Sequence[GGUFKVEntry],
    tensors: Sequence[NewTensor],
    version: int = 3,
    alignment: int = DEFAULT_ALIGNMENT,
) -> Path:
    """Write a GGUF file beside ``dst_path`` and move it into place once it is whole."""
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(f".{dst.name}.{os.getpid()}.part")

    def text(value: str) -> bytes:
        return _encode(GGUF_VALUE_STRING, value)

    try:
        with part.open("wb") as out:
            out.write(GGUF_MAGIC + struct.pack("<IQQ", version, len(tensors), len(kv_entries)))
            for entry in kv_entries:
                out.write(text(entry.key) + struct.pack("<I", entry.value_type) + entry.raw_value)
            end = 0
            for name, dims, kind, _ in tensors:
                start = align_up(end, alignment)
                shape = struct.pack(f"<I{len(dims)}Q", len(dims), *dims)
                out.write(text(name) + shape + struct.pack("<IQ", kind, start))
                end = start + tensor_nbytes(dims, kind)
            for name, dims, kind, payload in tensors:
                out.write(bytes(align_up(out.tell(), alignment) - out.tell()))
                start = out.tell()
                if callable(payload):
                    payload(out)
                else:
                    out.write(payload)
                size = tensor_nbytes(dims, kind)
                if out.tell() - start != size:
                    raise RuntimeError(
                        f"Tensor {name!r} wrote {out.tell() - start}B, expected {size}B."
                    )
            out.write(bytes(align_up(out.tell(), alignment) - out.tell()))
            out.flush()
            os.fsync(out.fileno())
        os.replace(part, dst)
    finally:
        part.unlink(missing_ok=True)
    return dst
