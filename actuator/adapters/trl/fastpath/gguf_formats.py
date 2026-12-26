"""GGML block formats: their sizes, lookup tables and PyTorch decoders."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from actuator.compress._gguf_io import GGML_TYPE_INFO
from actuator.errors import ActuatorRefusal

GGML_TYPE_F8_E4M3_B32 = 1043
_SCALAR_DTYPES: dict[int, torch.dtype] = {
    0: torch.float32,
    1: torch.float16,
    24: torch.int8,
    25: torch.int16,
    26: torch.int32,
    27: torch.int64,
    28: torch.float64,
    30: torch.bfloat16,
}


@dataclass(frozen=True)
class GGMLFormatSpec:
    type_id: int
    name: str
    block_size: int
    block_bytes: int

    @property
    def is_quantized(self) -> bool:
        return self.type_id not in _SCALAR_DTYPES


GGML_FORMATS: dict[int, GGMLFormatSpec] = {
    s.type_id: GGMLFormatSpec(s.type_id, s.name, s.block_size, s.block_bytes)
    for s in GGML_TYPE_INFO.values()
}
GGML_FORMATS[GGML_TYPE_F8_E4M3_B32] = GGMLFormatSpec(GGML_TYPE_F8_E4M3_B32, "f8_e4m3_b32", 32, 33)
_BY_NAME = {s.name: s for s in GGML_FORMATS.values()}


def get_ggml_format(ggml_type: int | str) -> GGMLFormatSpec:
    known = isinstance(ggml_type, int)
    key = ggml_type if known else str(ggml_type).strip().lower()
    spec = GGML_FORMATS.get(key) if known else _BY_NAME.get(key)
    if spec is None:
        what = f"type id {ggml_type}" if known else repr(ggml_type)
        raise ActuatorRefusal(
            f"Unsupported GGML format {what}.",
            code="incompatible_block",
            facts={"ggml_type": key},
        )
    return spec


def is_quantized_ggml_type(ggml_type: int | str) -> bool:
    return get_ggml_format(ggml_type).is_quantized


def packed_byte_shape(logical_shape: tuple[int, ...], ggml_type: int | str) -> tuple[int, ...]:
    spec = get_ggml_format(ggml_type)
    if not logical_shape:
        return ()
    *outer, last = (int(d) for d in logical_shape)
    if last % spec.block_size != 0:
        raise ActuatorRefusal(
            f"Logical inner dim {last} is not divisible by {spec.name} block size "
            f"{spec.block_size}.",
            code="incompatible_block",
            facts={"inner_dim": last, "ggml_type": spec.name, "block_size": spec.block_size},
        )
    return (*outer, last // spec.block_size * spec.block_bytes)


# --- Lookup tables ---

_IQ4_NL_KVALUES = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
_MXFP4_KVALUES = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)
# name -> (offset, length) in iq_grids.hex, shape, and the value of each packed index
_GRIDS: dict[str, tuple[int, int, tuple[int, int], tuple[int, ...]]] = {
    "iq2_xxs_grid": (0, 512, (256, 8), (0x08, 0x19, 0x2B)),
    "iq2_xs_grid": (512, 1024, (512, 8), (0x08, 0x19, 0x2B)),
    "iq2_s_grid": (1536, 2048, (1024, 8), (0x08, 0x19, 0x2B)),
    "iq3_xxs_grid": (3584, 512, (256, 4), (0x04, 0x0C, 0x14, 0x1C, 0x24, 0x2C, 0x34, 0x3E)),
    "iq3_s_grid": (4096, 1024, (512, 4), (0x01, 0x03, 0x05, 0x07, 0x09, 0x0B, 0x0D, 0x0F)),
    "iq1_s_grid": (5120, 4096, (2048, 8), (-1, 0, 1)),
}


def _decode_grid(name: str) -> torch.Tensor:
    # iq_grids.hex: the MIT-licensed ggml-org/llama.cpp IQ grid tables, 2-bit/3-bit packed.
    offset, length, shape, values = _GRIDS[name]
    raw = bytes.fromhex(Path(__file__).with_name("iq_grids.hex").read_text())
    packed = torch.tensor(list(raw[offset : offset + length]), dtype=torch.int64)
    bits = math.ceil(math.log2(len(values)))
    shifts = torch.arange(0, 8, 8 // (8 // bits))
    index = (packed[:, None] >> shifts) & ((1 << bits) - 1)
    return torch.tensor(values, dtype=torch.float32)[index.reshape(-1)].reshape(shape).contiguous()


def _build_fp8_lut(*, unsigned_half: bool) -> torch.Tensor:
    codes = torch.arange(256)
    size = codes if unsigned_half else codes & 0x7F
    exponent = (size >> 3) & 0x0F
    mantissa = (size & 0x07).float()
    normal = (1.0 + mantissa / 8.0) * torch.pow(2.0, exponent.float() - 7.0)
    values = torch.where(exponent == 0, mantissa * 2.0**-9, normal)
    if unsigned_half:
        return torch.where((codes == 0) | (codes == 0x7F), 0.0, values * 0.5)
    values = torch.where(codes >= 0x80, -values, values)
    return torch.where(size == 0x7F, float("nan"), values)


def get_iq_lut(name: str, device: torch.device | str = "cpu") -> torch.Tensor:
    return _lut(name, str(torch.device(device)))


@functools.cache
def _lut(name: str, device: str) -> torch.Tensor:
    if device != "cpu":
        return _lut(name, "cpu").to(device, non_blocking=True)
    if name == "iq4_nl_kvalues":
        return torch.tensor(_IQ4_NL_KVALUES, dtype=torch.float32)
    if name == "mxfp4_kvalues":
        return torch.tensor(_MXFP4_KVALUES, dtype=torch.float32)
    if name == "ksigns_iq2xs":
        signs = [i | (0x80 if i.bit_count() & 1 else 0) for i in range(128)]
        return torch.tensor(signs, dtype=torch.uint8)
    if name in ("e4m3_lut", "ue4m3_half_lut"):
        return _build_fp8_lut(unsigned_half=name == "ue4m3_half_lut")
    if name in _GRIDS:
        return _decode_grid(name)
    raise KeyError(f"Unknown GGML LUT name: {name!r}")


# --- Reading fields out of a block; ``b`` is ``(blocks, bytes)`` ---


def _f16(b: torch.Tensor) -> torch.Tensor:
    return b.contiguous().view(torch.float16).float()


def _i8(b: torch.Tensor) -> torch.Tensor:
    return b.contiguous().view(torch.int8).float()


def _nibbles(b: torch.Tensor) -> torch.Tensor:
    """All low nibbles of the last dimension, then all high ones."""
    return torch.cat([b & 0x0F, b >> 4], dim=-1).long()


def _fields(x: torch.Tensor, shifts: Sequence[int], mask: int, *, dim: int = -1) -> torch.Tensor:
    """Bit fields of each number, along a new dimension ``dim``."""
    return torch.stack([(x.int() >> s) & mask for s in shifts], dim=dim)


def _signs(b: torch.Tensor) -> torch.Tensor:
    return 1.0 - 2.0 * _fields(b, range(8), 1).float()


def _e8m0(e: torch.Tensor, *, half: bool = False) -> torch.Tensor:
    e = e.int()
    if half:
        bits = torch.where(e < 2, 0x00200000 << e.clamp(max=1), (e - 1).clamp(min=0) << 23)
    else:
        bits = torch.where(e == 0, 0x00400000, e << 23)
    return torch.where(e == 255, 0x7FC00000, bits).int().view(torch.float32)


# --- One decoder per block layout transformers has none for ---

_DECODERS: dict[int, Callable[[torch.Tensor, int], torch.Tensor]] = {}


def _decodes(*type_ids: int) -> Callable[[Any], Any]:
    def add(fn: Any) -> Any:
        _DECODERS.update(dict.fromkeys(type_ids, fn))
        return fn

    return add


@_decodes(*_SCALAR_DTYPES)
def _scalar(b: torch.Tensor, tid: int) -> torch.Tensor:
    return b.contiguous().view(_SCALAR_DTYPES[tid]).float()


@_decodes(43, GGML_TYPE_F8_E4M3_B32)
def _fp8(b: torch.Tensor, tid: int) -> torch.Tensor:
    lut = get_iq_lut("e4m3_lut", b.device)
    return lut[b.long()] if tid == 43 else _e8m0(b[:, :1]) * lut[b[:, 1:].long()]


@_decodes(6, 7)
def _q5(b: torch.Tensor, tid: int) -> torch.Tensor:
    at = 2 if tid == 6 else 4
    high = _fields(b[:, at : at + 4], range(8), 1).reshape(len(b), 32)
    q = _nibbles(b[:, at + 4 :]) | (high << 4)
    if tid == 6:
        return _f16(b[:, :2]) * (q - 16).float()
    return _f16(b[:, :2]) * q.float() + _f16(b[:, 2:4])


@_decodes(9)
def _q8_1(b: torch.Tensor, _: int) -> torch.Tensor:
    return _f16(b[:, :2]) * _i8(b[:, 4:])


@_decodes(15)
def _q8_k(b: torch.Tensor, _: int) -> torch.Tensor:
    return b[:, :4].contiguous().view(torch.float32) * _i8(b[:, 4:260])


@_decodes(39)
def _mxfp4(b: torch.Tensor, _: int) -> torch.Tensor:
    lut = get_iq_lut("mxfp4_kvalues", b.device)
    return _e8m0(b[:, :1], half=True) * lut[_nibbles(b[:, 1:])]


@_decodes(34, 143)
def _ternary_base3(b: torch.Tensor, tid: int) -> torch.Tensor:
    split, body, tail = (16, 24, 26) if tid == 143 else (32, 48, 52)
    parts = ((b[:, :split], 5), (b[:, split:body], 5), (b[:, body:tail], 4))
    trits = [
        torch.stack([(part.int() * 3**i) & 0xFF for i in range(count)], 1).reshape(len(b), -1)
        for part, count in parts
    ]
    return _f16(b[:, tail : tail + 2]) * (((torch.cat(trits, dim=-1) * 3) >> 8) - 1).float()


@_decodes(35)
def _tq2_0(b: torch.Tensor, _: int) -> torch.Tensor:
    q = _fields(b[:, :64].reshape(-1, 2, 32), (0, 2, 4, 6), 3, dim=2).reshape(len(b), -1)
    return _f16(b[:, 64:66]) * (q - 1).float()


@_decodes(40)
def _nvfp4(b: torch.Tensor, _: int) -> torch.Tensor:
    step = get_iq_lut("ue4m3_half_lut", b.device)[b[:, :4].long()].unsqueeze(-1)
    return step * get_iq_lut("mxfp4_kvalues", b.device)[_nibbles(b[:, 4:36].reshape(-1, 4, 8))]


@_decodes(41)
def _q1_0(b: torch.Tensor, _: int) -> torch.Tensor:
    return _f16(b[:, :2]) * -_signs(b[:, 2:18]).reshape(len(b), -1)


@_decodes(42)
def _q2_0(b: torch.Tensor, _: int) -> torch.Tensor:
    q = _fields(b[:, 2:18], (0, 2, 4, 6), 3).reshape(len(b), -1)
    return _f16(b[:, :2]) * (q - 1).float()


def dequantize_blocks_torch(
    blocks: torch.Tensor, ggml_type: int | str, *, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    spec = get_ggml_format(ggml_type)
    raw = blocks.contiguous().view(torch.uint8).reshape(-1, spec.block_bytes)
    decoder = _DECODERS.get(spec.type_id)
    if decoder is None:
        try:
            from transformers.integrations.gguf import dequant
        except (ImportError, ModuleNotFoundError) as exc:
            raise ActuatorRefusal(
                f"Dequantizing GGML format {spec.name} requires transformers>=5.18 "
                "(transformers.integrations.gguf.dequant is unavailable in this environment).",
                code="incompatible_block",
                facts={"ggml_type": spec.name, "type_id": spec.type_id},
            ) from exc

        decoder = dequant.dequantize if spec.type_id in dequant.GGML_BLOCK else None
    if decoder is None:
        raise ActuatorRefusal(
            f"No dequantizer implemented for GGML type {spec.name} (id={spec.type_id}).",
            code="incompatible_block",
            facts={"ggml_type": spec.name, "type_id": spec.type_id},
        )
    if not len(raw):
        return torch.empty((0, spec.block_size), dtype=dtype, device=blocks.device)
    return decoder(raw, spec.type_id).reshape(len(raw), spec.block_size).to(dtype)


def dequantize_tensor_torch(
    packed: torch.Tensor,
    ggml_type: int | str,
    logical_shape: tuple[int, ...],
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    return dequantize_blocks_torch(packed, ggml_type, dtype=dtype).reshape(logical_shape)
