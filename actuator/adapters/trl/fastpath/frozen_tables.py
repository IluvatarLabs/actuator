"""Automatic SSD-mmapped / RAM / GPU frozen embedding tables (Engram & PLE).

Clean-room Apache-2.0 implementation generalizing :mod:`actuator.adapters.trl.fastpath.moe`'s
PLE CPU offload to 3-tier automatic placement (``gpu`` -> ``ram`` -> ``ssd``) for massive
frozen n-gram / engram / per-layer embedding tables (such as per-layer token and engram
tables in sparse MoE architectures).

Key invariants:
- :class:`MmapFrozenTableEmbedding` is **parameter-free** (zero ``nn.Parameter``s, zero
  persistent buffers moved by ``.to(cuda)``), making it invisible to ``named_parameters()``,
  optimizers, PEFT, and Trainer device moves.
- Deduplicates token/n-gram IDs on CPU (``torch.unique(..., return_inverse=True)``), gathers
  strictly unique rows into a reusable pinned host staging buffer, transfers async H2D,
  decodes quantized/float blocks on target device, and scatters via ``index_select(0, inv)``.
- Race-free per-microbatch checkpoint-recompute memo: completely bypassed under
  ``torch.no_grad()`` / ``eval()`` / ``generate()``; written strictly during checkpoint
  no-grad forward passes (overwriting any previous microbatch entry) and popped immediately
  on its matching backward recompute hit so ``gradient_accumulation_steps > 1`` never reads
  stale rows.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import mmap
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.compress._gguf_contracts import TensorTierSpec
from actuator.compress._gguf_io import GGML_TYPE_BY_NAME, GGML_TYPE_INFO

logger = logging.getLogger(__name__)

__all__ = [
    "FROZEN_TABLE_NAME_TOKENS",
    "MmapFrozenTableEmbedding",  # noqa: F822 - lazily constructed via __getattr__
    "decode_frozen_rows",
    "install_frozen_tables",
    "resolve_frozen_table_mode",
]

FROZEN_TABLE_NAME_TOKENS: tuple[str, ...] = (
    "ngram_embedding",
    "engram_embedding",
    "per_layer_token_embd",
    "embed_tokens_per_layer",
    "ple_embedding",
)

# Extra block formats beyond core _gguf_io.GGML_TYPE_INFO (such as 33-byte e8m0+e4m3 blocks).
_EXTRA_FORMAT_SPECS: dict[str, tuple[int, int]] = {
    "f8_e4m3_b32": (32, 33),
}

# MIT-licensed ggml non-linear 4-bit quantization grid (kvalues_iq4nl).
_KVALUES_IQ4NL: tuple[int, ...] = (
    -127,
    -104,
    -83,
    -65,
    -49,
    -35,
    -22,
    -10,
    1,
    13,
    25,
    38,
    53,
    69,
    89,
    113,
)

_VALID_MODES = frozenset({"auto", "gpu", "ram", "ssd", "none"})


def _normalize_mode(mode: Any) -> str:
    if mode is None:
        return "auto"
    if isinstance(mode, bool):
        if mode is False:
            return "none"
        raise ValueError(
            (
                "engram_offload cannot be boolean True; specify one of 'auto', 'gpu', 'ram', "
                "'ssd', or 'none'."
            )
        )
    text = str(mode).strip().lower()
    if text == "off":
        return "none"
    if text not in _VALID_MODES:
        raise ValueError(
            (
                f"Unsupported frozen table offload mode {mode!r}; expected one of "
                f"{sorted(_VALID_MODES)}."
            )
        )
    return text


def _available_host_ram_bytes() -> int:
    """Return usable available host RAM in bytes, respecting Linux cgroup v1/v2 limits."""
    candidates: list[int] = []
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            candidates.append(int(parts[1]) * 1024)
                            break
        except OSError:
            pass
        # cgroup v2 limit
        try:
            max_txt = Path("/sys/fs/cgroup/memory.max").read_text(encoding="utf-8").strip()
            cur_txt = Path("/sys/fs/cgroup/memory.current").read_text(encoding="utf-8").strip()
            if max_txt.isdigit() and cur_txt.isdigit():
                candidates.append(max(0, int(max_txt) - int(cur_txt)))
        except OSError:
            pass
        # cgroup v1 limit
        try:
            lim_txt = (
                Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
                .read_text(encoding="utf-8")
                .strip()
            )
            use_txt = (
                Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")
                .read_text(encoding="utf-8")
                .strip()
            )
            if lim_txt.isdigit() and use_txt.isdigit():
                lim = int(lim_txt)
                if 0 < lim < (1 << 60):
                    candidates.append(max(0, lim - int(use_txt)))
        except OSError:
            pass

    if not candidates:
        with contextlib.suppress(Exception):
            import psutil  # type: ignore[import-untyped]

            candidates.append(int(psutil.virtual_memory().available))

    if not candidates:
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            phys_pages = os.sysconf("SC_PHYS_PAGES")
            if page_size > 0 and phys_pages > 0:
                candidates.append(int(page_size * phys_pages))
        except (AttributeError, OSError, ValueError):
            pass

    return min(candidates) if candidates else 0


def _effective_free_vram_bytes(
    device: Any,
    vram_limit_bytes: int | None = None,
) -> int:
    try:
        import torch
    except ImportError:
        return 0

    dev = torch.device(device) if device is not None else torch.device("cpu")
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 0
    idx = 0 if dev.index is None else int(dev.index)
    if idx >= torch.cuda.device_count():
        return 0
    free_b, total_b = torch.cuda.mem_get_info(idx)
    cap = vram_limit_bytes
    if cap is None:
        env_raw = os.environ.get("ACTUATOR_VRAM_LIMIT_GB", "").strip()
        if env_raw and env_raw.lower() not in {"none", "null", "off"}:
            try:
                cap = round(float(env_raw) * (1024**3))
            except ValueError:
                cap = None
    if cap is not None and cap > 0:
        allocated = int(torch.cuda.memory_allocated(idx))
        cap_rem = max(0, min(cap, total_b) - allocated)
        return min(int(free_b), cap_rem)
    return int(free_b)


def resolve_frozen_table_mode(
    nbytes: int,
    *,
    mode: str = "auto",
    device: Any = "cuda:0",
    vram_limit_bytes: int | None = None,
    _free_vram_bytes: int | None = None,
    _avail_ram_bytes: int | None = None,
) -> str:
    """Resolve placement tier for a frozen table of ``nbytes`` bytes.

    Under ``mode="auto"``:
    - ``"gpu"`` if ``nbytes < 5%`` of effective free VRAM;
    - ``"ram"`` if ``nbytes < 50%`` of available host RAM;
    - ``"ssd"`` otherwise.
    """
    norm = _normalize_mode(mode)
    if norm != "auto":
        return norm
    size = max(0, int(nbytes))
    free_vram = (
        int(_free_vram_bytes)
        if _free_vram_bytes is not None
        else _effective_free_vram_bytes(device, vram_limit_bytes=vram_limit_bytes)
    )
    if free_vram > 0 and size < int(free_vram * 0.05):
        return "gpu"
    avail_ram = (
        int(_avail_ram_bytes) if _avail_ram_bytes is not None else _available_host_ram_bytes()
    )
    if avail_ram > 0 and size < int(avail_ram * 0.50):
        return "ram"
    return "ssd"


def _resolve_format(ggml_type: int | str) -> tuple[str, int, int]:
    """Return ``(canonical_name, block_size, block_bytes)`` for ``ggml_type``."""
    if isinstance(ggml_type, int):
        spec = GGML_TYPE_INFO.get(ggml_type)
        if spec is not None:
            return spec.name, spec.block_size, spec.block_bytes
        with contextlib.suppress(Exception):
            from actuator.adapters.trl.fastpath import gguf_formats

            extra = getattr(gguf_formats, "GGML_FORMATS", {}).get(ggml_type)
            if extra is not None:
                return str(extra.name).lower(), int(extra.block_size), int(extra.block_bytes)
        raise ValueError(f"Unsupported ggml type id for frozen table: {ggml_type!r}")
    name = str(ggml_type).strip().lower()
    if name in _EXTRA_FORMAT_SPECS:
        qk, bs = _EXTRA_FORMAT_SPECS[name]
        return name, qk, bs
    spec = GGML_TYPE_BY_NAME.get(name)
    if spec is not None:
        return spec.name, spec.block_size, spec.block_bytes
    with contextlib.suppress(Exception):
        from actuator.adapters.trl.fastpath import gguf_formats

        extra = getattr(gguf_formats, "GGML_FORMAT_BY_NAME", {}).get(name)
        if extra is not None:
            return str(extra.name).lower(), int(extra.block_size), int(extra.block_bytes)
    raise ValueError(f"Unsupported ggml type name for frozen table: {ggml_type!r}")


def _row_bytes_for(embedding_dim: int, ggml_type: int | str) -> tuple[str, int]:
    name, qk, bs = _resolve_format(ggml_type)
    if embedding_dim <= 0 or embedding_dim % qk != 0:
        raise ValueError(
            f"embedding_dim={embedding_dim} is not divisible by {name} block size {qk}."
        )
    return name, (embedding_dim // qk) * bs


def _dtype_to_ggml_name(dtype: Any) -> str:
    import torch

    if dtype == torch.float32:
        return "f32"
    if dtype == torch.float16:
        return "f16"
    if dtype == torch.bfloat16:
        return "bf16"
    if hasattr(torch, "float8_e4m3fn") and dtype == torch.float8_e4m3fn:
        return "f8_e4m3"
    raise ValueError(f"Unsupported unquantized frozen table dtype: {dtype!r}")


def decode_frozen_rows(
    raw_bytes: Any,
    ggml_type: int | str,
    num_rows: int,
    embedding_dim: int,
    *,
    out_dtype: Any = None,
) -> Any:
    """Decode ``num_rows`` packed/float rows of ``embedding_dim`` elements into a float tensor.

    Supports ``bf16``, ``f16``, ``f32``, ``q8_0``, ``q5_1``, ``iq4_nl``, ``q4_k``, ``q6_k``,
    ``f8_e4m3``, and ``f8_e4m3_b32`` (33-byte ``[e8m0, 32*e4m3]`` block) on both CPU and CUDA.
    """
    import torch

    name, row_bytes = _row_bytes_for(embedding_dim, ggml_type)
    target_dtype = out_dtype if out_dtype is not None else torch.float32
    if num_rows == 0:
        return torch.empty((0, embedding_dim), dtype=target_dtype, device=raw_bytes.device)

    expected = num_rows * row_bytes
    flat = raw_bytes.reshape(-1)
    if flat.dtype != torch.uint8:
        flat = flat.view(torch.uint8)
    if flat.numel() != expected:
        raise ValueError(
            (
                f"Expected {expected} bytes for {num_rows}x{embedding_dim} ({name}), got "
                f"{flat.numel()}."
            )
        )
    flat = flat.contiguous()

    # Optional CUDA kernel delegation via gguf_kernels.dequantize_gguf_triton.
    if flat.is_cuda and name not in {"f32", "f16", "bf16"}:
        with contextlib.suppress(Exception):
            from actuator.adapters.trl.fastpath import gguf_kernels

            dequant_fn = getattr(gguf_kernels, "dequantize_gguf_triton", None)
            if callable(dequant_fn):
                decoded = dequant_fn(
                    flat,
                    name,
                    (num_rows, embedding_dim),
                    dtype=target_dtype,
                )
                if decoded is not None:
                    return decoded

    if name == "f32":
        out = flat.view(torch.float32).reshape(num_rows, embedding_dim)
    elif name == "f16":
        out = flat.view(torch.float16).reshape(num_rows, embedding_dim)
    elif name == "bf16":
        out = flat.view(torch.bfloat16).reshape(num_rows, embedding_dim)
    elif name == "f8_e4m3":
        out = flat.view(torch.float8_e4m3fn).to(torch.float32).reshape(num_rows, embedding_dim)
    elif name == "q8_0":
        blocks = flat.reshape(-1, 34)
        d = blocks[:, :2].contiguous().view(torch.float16).to(torch.float32)
        qs = blocks[:, 2:34].view(torch.int8).to(torch.float32)
        out = (d * qs).reshape(num_rows, embedding_dim)
    elif name == "q5_1":
        blocks = flat.reshape(-1, 24)
        d = blocks[:, 0:2].contiguous().view(torch.float16).to(torch.float32)
        m = blocks[:, 2:4].contiguous().view(torch.float16).to(torch.float32)
        qh = blocks[:, 4:8].contiguous().view(torch.int32)
        qs = blocks[:, 8:24].to(torch.int32)
        shifts = torch.arange(16, device=flat.device, dtype=torch.int32)
        xh0 = ((qh >> shifts) & 1) << 4
        xh1 = ((qh >> (shifts + 16)) & 1) << 4
        x0 = ((qs & 0x0F) | xh0).to(torch.float32) * d + m
        x1 = ((qs >> 4) | xh1).to(torch.float32) * d + m
        out = torch.cat((x0, x1), dim=-1).reshape(num_rows, embedding_dim)
    elif name == "iq4_nl":
        from actuator.adapters.trl.fastpath.gguf_formats import get_iq_lut

        blocks = flat.reshape(-1, 18)
        d = blocks[:, 0:2].contiguous().view(torch.float16).to(torch.float32)
        qs = blocks[:, 2:18]
        lut = get_iq_lut("iq4_nl_kvalues", flat.device)
        lo = lut[(qs & 0x0F).to(torch.long)]
        hi = lut[(qs >> 4).to(torch.long)]
        out = (torch.cat((lo, hi), dim=-1) * d).reshape(num_rows, embedding_dim)
    elif name == "q4_k":
        blocks = flat.reshape(-1, 144)
        n_blocks = blocks.shape[0]
        d = blocks[:, 0:2].contiguous().view(torch.float16).to(torch.float32)
        dmin = blocks[:, 2:4].contiguous().view(torch.float16).to(torch.float32)
        sc_raw = blocks[:, 4:16].to(torch.int32)
        sc_lo = sc_raw[:, 0:4] & 63
        m_lo = sc_raw[:, 4:8] & 63
        sc_hi = (sc_raw[:, 8:12] & 0x0F) | ((sc_raw[:, 0:4] >> 6) << 4)
        m_hi = (sc_raw[:, 8:12] >> 4) | ((sc_raw[:, 4:8] >> 6) << 4)
        scales = torch.cat((sc_lo, sc_hi), dim=1).to(torch.float32) * d
        mins = torch.cat((m_lo, m_hi), dim=1).to(torch.float32) * dmin
        qs = blocks[:, 16:144].reshape(n_blocks, 4, 32)
        lo = (qs & 0x0F).to(torch.float32) * scales[:, 0::2].unsqueeze(-1) - mins[
            :, 0::2
        ].unsqueeze(-1)
        hi = (qs >> 4).to(torch.float32) * scales[:, 1::2].unsqueeze(-1) - mins[:, 1::2].unsqueeze(
            -1
        )
        out = torch.cat((lo, hi), dim=2).reshape(num_rows, embedding_dim)
    elif name == "q6_k":
        blocks = flat.reshape(-1, 210)
        n_blocks = blocks.shape[0]
        ql = blocks[:, 0:128].reshape(n_blocks, 2, 64).to(torch.int32)
        qh = blocks[:, 128:192].reshape(n_blocks, 2, 32).to(torch.int32)
        sc = blocks[:, 192:208].view(torch.int8).to(torch.float32).reshape(n_blocks, 2, 8)
        d = blocks[:, 208:210].contiguous().view(torch.float16).to(torch.float32)
        q1 = (((ql[:, :, 0:32] & 0x0F) | (((qh >> 0) & 3) << 4)) - 32).reshape(n_blocks, 2, 2, 16)
        q2 = (((ql[:, :, 32:64] & 0x0F) | (((qh >> 2) & 3) << 4)) - 32).reshape(n_blocks, 2, 2, 16)
        q3 = (((ql[:, :, 0:32] >> 4) | (((qh >> 4) & 3) << 4)) - 32).reshape(n_blocks, 2, 2, 16)
        q4 = (((ql[:, :, 32:64] >> 4) | (((qh >> 6) & 3) << 4)) - 32).reshape(n_blocks, 2, 2, 16)
        y1 = (q1.to(torch.float32) * sc[:, :, 0:2].unsqueeze(-1)).reshape(n_blocks, 2, 32)
        y2 = (q2.to(torch.float32) * sc[:, :, 2:4].unsqueeze(-1)).reshape(n_blocks, 2, 32)
        y3 = (q3.to(torch.float32) * sc[:, :, 4:6].unsqueeze(-1)).reshape(n_blocks, 2, 32)
        y4 = (q4.to(torch.float32) * sc[:, :, 6:8].unsqueeze(-1)).reshape(n_blocks, 2, 32)
        out = (torch.cat((y1, y2, y3, y4), dim=2).reshape(n_blocks, 256) * d).reshape(
            num_rows, embedding_dim
        )
    elif name == "f8_e4m3_b32":
        blocks = flat.reshape(-1, 33)
        e8m0 = blocks[:, 0:1].to(torch.int32)
        # Standard OCP UE8M0: e==0 -> 2^-127 (0x00400000), e==255 -> NaN (0x7FC00000), else 2^(e-127)
        scale_bits = torch.where(
            e8m0 == 0,
            torch.full_like(e8m0, 0x00400000),
            torch.where(e8m0 == 255, torch.full_like(e8m0, 0x7FC00000), e8m0 << 23),
        )
        scale = scale_bits.view(torch.float32)
        vals = blocks[:, 1:33].contiguous().view(torch.float8_e4m3fn).to(torch.float32)
        out = (vals * scale).reshape(num_rows, embedding_dim)
    else:
        raise ValueError(f"No frozen-table decoder implemented for ggml type {name!r}.")

    if out.dtype != target_dtype:
        out = out.to(target_dtype)
    return out


def _ids_signature(ids_cpu: Any) -> bytes:
    """Compute a collision-resistant signature of ``ids_cpu`` shape, dtype, and exact values."""
    arr = ids_cpu.contiguous()
    h = hashlib.blake2b(digest_size=16)
    h.update(str(tuple(arr.shape)).encode("ascii"))
    h.update(b":")
    h.update(str(arr.dtype).encode("ascii"))
    h.update(b":")
    h.update(arr.numpy().tobytes())
    return h.digest()


@dataclass(frozen=True)
class _FrozenWeightProxy:
    """Lightweight non-Tensor proxy for HF modules inspecting ``ngram_embedding.weight.device``."""

    device: Any
    dtype: Any
    shape: tuple[int, int]


def _build_mmap_frozen_table_class() -> type:
    import torch
    from torch import nn

    class MmapFrozenTableEmbedding(nn.Module):
        """Parameter-free SSD/RAM/GPU frozen embedding table with unique gather & safe memo.

        Completely invisible to ``named_parameters()``, optimizers, PEFT, and ``.to(cuda)``.
        """

        _actuator_frozen_table: bool = True

        def __init__(
            self,
            *,
            num_embeddings: int,
            embedding_dim: int,
            ggml_type: int | str | None = None,
            file_path: str | Path | None = None,
            data_offset: int = 0,
            nbytes: int | None = None,
            tensor: Any | None = None,
            mode: str = "auto",
            device: Any = "cuda:0",
            out_dtype: Any = None,
            padding_idx: int | None = None,
            vram_limit_bytes: int | None = None,
            weight_scale: Any | None = None,
            weight_scale_path: str | Path | None = None,
            weight_scale_offset: int = 0,
            weight_scale_nbytes: int = 0,
            weight_scale_ggml_type: int | str | None = None,
        ) -> None:
            super().__init__()
            if file_path is None and tensor is None:
                raise ValueError(
                    "MmapFrozenTableEmbedding requires either `file_path` or `tensor`."
                )
            self.num_embeddings = int(num_embeddings)
            self.embedding_dim = int(embedding_dim)
            self.padding_idx = padding_idx
            self._target_device = (
                torch.device(device)
                if device is not None
                else (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
            )
            if self._target_device.type == "cuda" and not torch.cuda.is_available():
                self._target_device = torch.device("cpu")

            if ggml_type is None:
                if tensor is None:
                    raise ValueError("`ggml_type` is required when backing from `file_path`.")
                ggml_type = _dtype_to_ggml_name(tensor.dtype)
            self.ggml_type_name, self.row_bytes = _row_bytes_for(self.embedding_dim, ggml_type)
            expected_nbytes = self.num_embeddings * self.row_bytes
            self.nbytes = int(nbytes) if nbytes is not None else expected_nbytes
            if self.nbytes < expected_nbytes:
                raise ValueError(
                    f"Frozen table byte size {self.nbytes} < expected {expected_nbytes} "
                    f"({self.num_embeddings}x{self.row_bytes})."
                )
            self.out_dtype = (
                out_dtype
                if out_dtype is not None
                else (
                    tensor.dtype
                    if tensor is not None and tensor.is_floating_point()
                    else torch.bfloat16
                )
            )
            self.mode = resolve_frozen_table_mode(
                self.nbytes,
                mode=mode,
                device=self._target_device,
                vram_limit_bytes=vram_limit_bytes,
            )
            if self.mode == "none":
                self.mode = "ram"

            # Plain Python attributes (never registered parameters or buffers!).
            self._file_path: Path | None = Path(file_path) if file_path is not None else None
            self._data_offset = int(data_offset)
            self._fd: int | None = None
            self._mmap: mmap.mmap | None = None
            self._host_bytes: torch.Tensor | None = None
            self._gpu_bytes: torch.Tensor | None = None
            self._staging_buf: torch.Tensor | None = None
            self._recompute_memo: tuple[bytes, torch.Tensor] | None = None
            self._weight_scale: torch.Tensor | None = None
            self._weight_scale_per_row: bool = False
            self._scale_fd: int | None = None
            self._scale_mmap: mmap.mmap | None = None
            self._scale_offset: int = 0
            self._scale_elem_bytes: int = 0
            self._scale_ggml_type: str = "f32"

            # Observability counters for testing & diagnostics.
            self.stats: dict[str, int] = {
                "memo_writes": 0,
                "memo_hits": 0,
                "memo_misses": 0,
                "memo_bypasses": 0,
                "unique_rows_loaded": 0,
                "total_rows_requested": 0,
            }

            self._init_backing(tensor)
            self._init_weight_scale(
                weight_scale=weight_scale,
                weight_scale_path=weight_scale_path,
                weight_scale_offset=int(weight_scale_offset),
                weight_scale_nbytes=int(weight_scale_nbytes),
                weight_scale_ggml_type=weight_scale_ggml_type,
            )

        def _init_weight_scale(
            self,
            *,
            weight_scale: Any | None,
            weight_scale_path: str | Path | None,
            weight_scale_offset: int,
            weight_scale_nbytes: int,
            weight_scale_ggml_type: int | str | None,
        ) -> None:
            if weight_scale is not None:
                ws = weight_scale.detach().to(dtype=torch.float32)
                if ws.ndim >= 1 and ws.shape[0] == self.num_embeddings:
                    self._weight_scale_per_row = True
                    self._weight_scale = ws.to(self._target_device if self.mode == "gpu" else "cpu")
                else:
                    self._weight_scale = ws.to(self._target_device)
                return

            if weight_scale_path is None or weight_scale_nbytes <= 0:
                return
            sc_type = weight_scale_ggml_type if weight_scale_ggml_type is not None else 0
            sc_name, sc_qk, sc_bs = _resolve_format(sc_type)
            if sc_qk != 1 or sc_bs <= 0 or weight_scale_nbytes % sc_bs != 0:
                return
            n_elems = weight_scale_nbytes // sc_bs
            is_per_row = n_elems == self.num_embeddings and self.num_embeddings != 1

            # For huge per-row scale tables in SSD mode (>64 MiB), mmap and gather unique rows on demand.
            if is_per_row and self.mode == "ssd" and weight_scale_nbytes > 64 * 1024 * 1024:
                sfd = os.open(str(weight_scale_path), os.O_RDONLY)
                try:
                    smm = mmap.mmap(sfd, 0, access=mmap.ACCESS_READ)
                except BaseException:
                    os.close(sfd)
                    raise
                self._scale_fd = sfd
                self._scale_mmap = smm
                self._scale_offset = weight_scale_offset
                self._scale_elem_bytes = sc_bs
                self._scale_ggml_type = sc_name
                self._weight_scale_per_row = True
                self._advise_mmap(smm, "ssd")
                return

            with open(str(weight_scale_path), "rb") as fh:
                fh.seek(weight_scale_offset)
                raw = fh.read(weight_scale_nbytes)
            if len(raw) != weight_scale_nbytes:
                raise EOFError(
                    f"Short read for frozen table scale {weight_scale_path}: "
                    f"got {len(raw)} of {weight_scale_nbytes} bytes."
                )
            u8 = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
            decoded_sc = decode_frozen_rows(u8, sc_name, n_elems, 1, out_dtype=torch.float32)
            if is_per_row:
                self._weight_scale_per_row = True
                self._weight_scale = decoded_sc.to(
                    self._target_device if self.mode == "gpu" else "cpu"
                )
            elif n_elems == self.embedding_dim:
                self._weight_scale = decoded_sc.reshape(1, self.embedding_dim).to(
                    self._target_device
                )
            elif n_elems == 1:
                self._weight_scale = decoded_sc.reshape(()).to(self._target_device)
            else:
                self._weight_scale = decoded_sc.reshape(-1).to(self._target_device)

        def _apply_weight_scale(
            self,
            decoded: torch.Tensor,
            unique_ids: torch.Tensor,
        ) -> torch.Tensor:
            if self._weight_scale is not None:
                if self._weight_scale_per_row:
                    idx = unique_ids.to(device=self._weight_scale.device, dtype=torch.long)
                    sc = self._weight_scale.index_select(0, idx)
                    if sc.ndim == 1:
                        sc = sc.unsqueeze(-1)
                    return decoded * sc.to(device=decoded.device, dtype=decoded.dtype)
                return decoded * self._weight_scale.to(device=decoded.device, dtype=decoded.dtype)
            if self._scale_mmap is not None:
                ids_cpu = unique_ids.detach().to("cpu", dtype=torch.long)
                n_u = int(ids_cpu.numel())
                eb = self._scale_elem_bytes
                buf = bytearray(n_u * eb)
                smm = self._scale_mmap
                base = self._scale_offset
                for i, row_id in enumerate(ids_cpu.tolist()):
                    s0 = base + row_id * eb
                    buf[i * eb : (i + 1) * eb] = smm[s0 : s0 + eb]
                u8 = torch.frombuffer(buf, dtype=torch.uint8)
                sc = decode_frozen_rows(u8, self._scale_ggml_type, n_u, 1, out_dtype=decoded.dtype)
                return decoded * sc.to(
                    device=decoded.device, non_blocking=(decoded.device.type == "cuda")
                )
            return decoded

        def _init_backing(self, tensor: Any | None) -> None:
            if self._file_path is not None:
                fd = os.open(str(self._file_path), os.O_RDONLY)
                try:
                    mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
                except BaseException:
                    os.close(fd)
                    raise
                if self._data_offset + self.nbytes > len(mm):
                    mm.close()
                    os.close(fd)
                    raise ValueError(
                        f"Frozen table slice [{self._data_offset}:{self._data_offset + self.nbytes}] "
                        f"exceeds file size {len(mm)} of {self._file_path}."
                    )
                if self.mode == "gpu":
                    raw = bytes(mm[self._data_offset : self._data_offset + self.nbytes])
                    mm.close()
                    os.close(fd)
                    buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(
                        self.num_embeddings, self.row_bytes
                    )
                    self._gpu_bytes = buf.to(self._target_device)
                else:
                    self._fd = fd
                    self._mmap = mm
                    self._advise_mmap(mm, self.mode)
            else:
                assert tensor is not None
                raw_cpu = (
                    tensor.detach()
                    .to("cpu")
                    .contiguous()
                    .view(torch.uint8)
                    .reshape(self.num_embeddings, self.row_bytes)
                )
                if self.mode == "gpu":
                    self._gpu_bytes = raw_cpu.to(self._target_device)
                else:
                    self._host_bytes = raw_cpu

        @staticmethod
        def _advise_mmap(mm: mmap.mmap, mode: str) -> None:
            if not hasattr(mm, "madvise"):
                return
            advice = None
            if mode == "ssd" and hasattr(mmap, "MADV_RANDOM"):
                advice = mmap.MADV_RANDOM
            elif mode == "ram" and hasattr(mmap, "MADV_WILLNEED"):
                advice = mmap.MADV_WILLNEED
            if advice is not None:
                try:
                    mm.madvise(advice)
                except OSError:
                    pass

        @property
        def weight(self) -> _FrozenWeightProxy:
            """Non-Tensor metadata proxy (invisible to ``named_parameters()`` and PEFT)."""
            return _FrozenWeightProxy(
                device=torch.device("meta"),
                dtype=self.out_dtype,
                shape=(self.num_embeddings, self.embedding_dim),
            )

        def _apply(self, fn: Any, recurse: bool = True) -> MmapFrozenTableEmbedding:
            # Parameter-free & immune to model.to("cuda") / model.to(dtype) moves!
            return self

        def clear_memo(self) -> None:
            """Explicitly drop any cached checkpoint-recompute entry."""
            self._recompute_memo = None

        def close(self) -> None:
            """Release mmap handle, file descriptor, and staging/memo buffers."""
            self._recompute_memo = None
            self._staging_buf = None
            mm = self._mmap
            self._mmap = None
            if mm is not None:
                with contextlib.suppress(Exception):
                    mm.close()
            fd = self._fd
            self._fd = None
            if fd is not None:
                with contextlib.suppress(OSError):
                    os.close(fd)
            smm = self._scale_mmap
            self._scale_mmap = None
            if smm is not None:
                with contextlib.suppress(Exception):
                    smm.close()
            sfd = self._scale_fd
            self._scale_fd = None
            if sfd is not None:
                with contextlib.suppress(OSError):
                    os.close(sfd)

        def __del__(self) -> None:
            self.close()

        def _ensure_staging(self, nbytes: int, *, use_pin: bool) -> torch.Tensor:
            buf = self._staging_buf
            if buf is None or buf.numel() < nbytes or (use_pin and not buf.is_pinned()):
                cap = max(nbytes + nbytes // 4, 4096)
                buf = torch.empty(cap, dtype=torch.uint8, pin_memory=use_pin)
                self._staging_buf = buf
            return buf

        def _gather_and_decode(
            self,
            flat_ids: torch.Tensor,
            out_shape: tuple[int, ...],
            out_device: torch.device,
        ) -> torch.Tensor:
            n_total = int(flat_ids.numel())
            self.stats["total_rows_requested"] += n_total
            if n_total == 0:
                return torch.empty(
                    (*out_shape, self.embedding_dim),
                    dtype=self.out_dtype,
                    device=out_device,
                )

            # Fast GPU-resident path (no CPU round-trip).
            if self._gpu_bytes is not None:
                ids_dev = flat_ids.to(self._gpu_bytes.device, dtype=torch.long)
                if (
                    int(ids_dev.min().item()) < 0
                    or int(ids_dev.max().item()) >= self.num_embeddings
                ):
                    raise IndexError(f"Embedding id out of range [0, {self.num_embeddings}).")
                unique_ids, inv = torch.unique(ids_dev, return_inverse=True)
                self.stats["unique_rows_loaded"] += int(unique_ids.numel())
                packed = self._gpu_bytes.index_select(0, unique_ids)
                decoded = decode_frozen_rows(
                    packed,
                    self.ggml_type_name,
                    int(unique_ids.numel()),
                    self.embedding_dim,
                    out_dtype=self.out_dtype,
                )
                decoded = self._apply_weight_scale(decoded, unique_ids)
                if self.padding_idx is not None:
                    pad_mask = unique_ids == self.padding_idx
                    if bool(pad_mask.any()):
                        decoded = decoded.masked_fill(pad_mask.unsqueeze(-1), 0)
                gathered = decoded.index_select(0, inv)
                if gathered.device != out_device:
                    gathered = gathered.to(out_device, non_blocking=True)
                return gathered.reshape(*out_shape, self.embedding_dim)

            # Tier-2 (RAM) / Tier-3 (SSD mmap) path: deduplicate on CPU -> pinned staging -> H2D -> decode -> scatter.
            ids_cpu = flat_ids.detach().to("cpu", dtype=torch.long)
            unique_ids, inv = torch.unique(ids_cpu, return_inverse=True)
            n_unique = int(unique_ids.numel())
            self.stats["unique_rows_loaded"] += n_unique
            min_id = int(unique_ids[0].item())
            max_id = int(unique_ids[-1].item())
            if min_id < 0 or max_id >= self.num_embeddings:
                raise IndexError(
                    (
                        f"Embedding id out of range [0, {self.num_embeddings}): got [{min_id}"
                        f", {max_id}]."
                    )
                )

            need_bytes = n_unique * self.row_bytes
            use_pin = out_device.type == "cuda" and torch.cuda.is_available()
            staging = self._ensure_staging(need_bytes, use_pin=use_pin)
            dst_slice = staging[:need_bytes]

            if self._host_bytes is not None:
                selected = self._host_bytes.index_select(0, unique_ids).reshape(-1)
                dst_slice.copy_(selected)
            elif self._mmap is not None:
                mm = self._mmap
                base_off = self._data_offset
                rb = self.row_bytes
                dst_mv = memoryview(dst_slice.numpy())
                pos = 0
                for row_id in unique_ids.tolist():
                    start = base_off + row_id * rb
                    dst_mv[pos : pos + rb] = mm[start : start + rb]
                    pos += rb
            else:
                raise RuntimeError("MmapFrozenTableEmbedding has been closed.")

            packed_dev = (
                dst_slice.to(out_device, non_blocking=use_pin)
                if out_device.type != "cpu"
                else dst_slice
            )
            decoded = decode_frozen_rows(
                packed_dev,
                self.ggml_type_name,
                n_unique,
                self.embedding_dim,
                out_dtype=self.out_dtype,
            )
            decoded = self._apply_weight_scale(decoded, unique_ids)
            if self.padding_idx is not None:
                pad_mask = (unique_ids == self.padding_idx).to(out_device, non_blocking=use_pin)
                if bool(pad_mask.any()):
                    decoded = decoded.masked_fill(pad_mask.unsqueeze(-1), 0)
            inv_dev = inv.to(out_device, non_blocking=use_pin) if out_device.type != "cpu" else inv
            return decoded.index_select(0, inv_dev).reshape(*out_shape, self.embedding_dim)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            from actuator.adapters.trl.fastpath import checkpoint as fp_ckpt

            out_shape = tuple(input_ids.shape)
            flat_ids = input_ids.reshape(-1)
            out_device = (
                input_ids.device if input_ids.device.type == "cuda" else self._target_device
            )

            in_ckpt_fwd = bool(self.training and fp_ckpt.forwarding())
            grad_on = bool(torch.is_grad_enabled())

            # Eval / generate() / standalone torch.no_grad(): bypass memo completely.
            if not self.training or (not grad_on and not in_ckpt_fwd):
                self.stats["memo_bypasses"] += 1
                return self._gather_and_decode(flat_ids, out_shape, out_device)

            # Checkpoint no-grad forward: compute fresh and store single-slot memo (overwriting any prior microbatch).
            if in_ckpt_fwd:
                ids_cpu = flat_ids.detach().to("cpu", dtype=torch.long)
                sig = _ids_signature(ids_cpu)
                out = self._gather_and_decode(ids_cpu, out_shape, out_device)
                self._recompute_memo = (sig, out.detach())
                self.stats["memo_writes"] += 1
                return out

            # Training grad-enabled pass (checkpoint backward recompute OR normal training):
            # Pop immediately on match; discard stale entry on mismatch.
            memo = self._recompute_memo
            if memo is not None:
                self._recompute_memo = None
                ids_cpu = flat_ids.detach().to("cpu", dtype=torch.long)
                sig = _ids_signature(ids_cpu)
                if memo[0] == sig:
                    self.stats["memo_hits"] += 1
                    cached = memo[1]
                    if cached.device != out_device:
                        cached = cached.to(out_device, non_blocking=True)
                    return cached
                self.stats["memo_misses"] += 1
                return self._gather_and_decode(ids_cpu, out_shape, out_device)

            return self._gather_and_decode(flat_ids, out_shape, out_device)

        def extra_repr(self) -> str:
            return (
                f"num_embeddings={self.num_embeddings}, embedding_dim={self.embedding_dim}, "
                f"type={self.ggml_type_name}, mode={self.mode}, nbytes={self.nbytes}"
            )

    return MmapFrozenTableEmbedding


_MMAP_FROZEN_TABLE_CLS: type | None = None


def _get_mmap_frozen_table_cls() -> type:
    global _MMAP_FROZEN_TABLE_CLS
    if _MMAP_FROZEN_TABLE_CLS is None:
        _MMAP_FROZEN_TABLE_CLS = _build_mmap_frozen_table_class()
    return _MMAP_FROZEN_TABLE_CLS


def __getattr__(name: str) -> Any:
    if name == "MmapFrozenTableEmbedding":
        return _get_mmap_frozen_table_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _is_frozen_table_name(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in FROZEN_TABLE_NAME_TOKENS)


def _set_submodule(root: Any, dotted_path: str, replacement: Any) -> None:
    if "." in dotted_path:
        parent_path, child_name = dotted_path.rsplit(".", 1)
        parent = root.get_submodule(parent_path)
    else:
        parent = root
        child_name = dotted_path
    setattr(parent, child_name, replacement)


def _match_tier_spec(
    mod_name: str,
    frozen_specs: Mapping[str, TensorTierSpec],
) -> TensorTierSpec | None:
    for candidate in (mod_name, f"{mod_name}.weight"):
        if candidate in frozen_specs:
            return frozen_specs[candidate]
    for spec_name, spec in frozen_specs.items():
        if spec_name.endswith((f".{mod_name}", f".{mod_name}.weight")):
            return spec
    return None


def _resolve_attach_root(model: Any, target_path: str) -> tuple[Any, str] | None:
    """Resolve ``(root_module, relative_target_path)`` whose parent exists on ``model``."""
    roots: list[Any] = [model]
    if hasattr(model, "get_base_model"):
        with contextlib.suppress(Exception):
            base = model.get_base_model()
            if base is not None and base is not model:
                roots.append(base)

    for root in roots:
        if "." not in target_path:
            return root, target_path
        parent_path, _ = target_path.rsplit(".", 1)
        try:
            root.get_submodule(parent_path)
            return root, target_path
        except AttributeError:
            pass
    return None


def install_frozen_tables(
    model: Any,
    *,
    mode: str = "auto",
    device: Any = "cuda:0",
    tier_specs: Sequence[TensorTierSpec] | None = None,
    vram_limit_bytes: int | None = None,
) -> dict[str, Any]:
    """Discover and replace frozen PLE / Engram embedding tables with :class:`MmapFrozenTableEmbedding`.

    Handles materialized ``nn.Embedding`` modules, unmaterialized meta modules, AND ``None``
    placeholder attributes backed by :class:`TensorTierSpec` entries with ``is_frozen_table=True``.
    """
    norm_mode = _normalize_mode(mode)
    frozen_specs: dict[str, TensorTierSpec] = {
        spec.name: spec for spec in (tier_specs or ()) if spec.is_frozen_table
    }
    has_file_backed_specs = any(spec.file_path is not None for spec in frozen_specs.values())
    if norm_mode == "none" and not has_file_backed_specs:
        return {
            "active": False,
            "modules": 0,
            "tables": [],
            "modes": {},
            "total_bytes": 0,
            "why_not": "disabled (engram_offload: none)",
        }

    import torch
    from torch import nn

    table_cls = _get_mmap_frozen_table_cls()
    target_dev = torch.device(device if device is not None else "cuda:0")
    if target_dev.type == "cuda" and not torch.cuda.is_available():
        target_dev = torch.device("cpu")
    default_out_dtype = getattr(model, "_actuator_compute_dtype", None) or (
        torch.bfloat16 if target_dev.type == "cuda" else torch.float32
    )

    installed_tables: list[str] = []
    modes: dict[str, str] = {}
    total_bytes = 0
    matched_spec_names: set[str] = set()

    def _effective_mode_for_spec(spec: TensorTierSpec) -> str:
        if norm_mode != "none":
            return norm_mode
        if spec.tier == "vram" and target_dev.type == "cuda":
            return "gpu"
        return "ram"

    candidates: list[tuple[str, nn.Module, TensorTierSpec | None]] = []
    for mod_name, mod in list(model.named_modules()):
        if not mod_name:
            continue
        if isinstance(mod, table_cls) or getattr(mod, "_actuator_frozen_table", False):
            installed_tables.append(mod_name)
            modes[mod_name] = str(getattr(mod, "mode", norm_mode))
            total_bytes += int(getattr(mod, "nbytes", 0))
            spec_existing = _match_tier_spec(mod_name, frozen_specs)
            if spec_existing is not None:
                matched_spec_names.add(spec_existing.name)
            continue
        spec = _match_tier_spec(mod_name, frozen_specs)
        if spec is not None:
            matched_spec_names.add(spec.name)
            if norm_mode == "none" and spec.file_path is None:
                continue
            candidates.append((mod_name, mod, spec))
            continue
        if norm_mode == "none":
            continue
        is_emb = isinstance(mod, nn.Embedding) or (
            hasattr(mod, "weight")
            and isinstance(getattr(mod, "weight", None), torch.Tensor)
            and mod.weight.ndim == 2
            and _is_frozen_table_name(mod_name)
        )
        if is_emb and _is_frozen_table_name(mod_name):
            candidates.append((mod_name, mod, None))

    unmatched_specs = [
        spec
        for spec in frozen_specs.values()
        if spec.name not in matched_spec_names and spec.file_path is not None
    ]

    if not candidates and not unmatched_specs and not installed_tables:
        return {
            "active": False,
            "modules": 0,
            "tables": [],
            "modes": {},
            "total_bytes": 0,
            "why_not": "no frozen PLE or engram embedding tables discovered on this model",
        }

    for mod_name, mod, spec in candidates:
        weight = getattr(mod, "weight", None)
        padding_idx = getattr(mod, "padding_idx", None)
        if spec is not None and spec.file_path is not None:
            if len(spec.logical_shape) >= 2:
                num_emb = int(spec.logical_shape[0])
                emb_dim = int(spec.logical_shape[1])
            elif weight is not None and weight.ndim == 2:
                num_emb = int(weight.shape[0])
                emb_dim = int(weight.shape[1])
            else:
                raise ValueError(
                    (
                        "Cannot determine (num_embeddings, embedding_dim) for frozen table "
                        f"{mod_name!r}."
                    )
                )
            out_dtype = (
                default_out_dtype
                if (
                    (isinstance(weight, torch.Tensor) and weight.is_meta)
                    or getattr(model, "_actuator_compute_dtype", None) is not None
                )
                else (
                    weight.dtype
                    if isinstance(weight, torch.Tensor) and weight.is_floating_point()
                    else default_out_dtype
                )
            )
            replacement = table_cls(
                num_embeddings=num_emb,
                embedding_dim=emb_dim,
                ggml_type=spec.ggml_type
                if spec.ggml_type is not None
                else _dtype_to_ggml_name(out_dtype),
                file_path=spec.file_path,
                data_offset=spec.data_offset,
                nbytes=spec.nbytes,
                mode=_effective_mode_for_spec(spec),
                device=target_dev,
                out_dtype=out_dtype,
                padding_idx=padding_idx,
                vram_limit_bytes=vram_limit_bytes,
                weight_scale_path=spec.weight_scale_path,
                weight_scale_offset=spec.weight_scale_offset,
                weight_scale_nbytes=spec.weight_scale_nbytes,
                weight_scale_ggml_type=spec.weight_scale_ggml_type,
            )
        else:
            if not isinstance(weight, torch.Tensor) or weight.ndim != 2 or weight.is_meta:
                continue
            num_emb = int(weight.shape[0])
            emb_dim = int(weight.shape[1])
            replacement = table_cls(
                num_embeddings=num_emb,
                embedding_dim=emb_dim,
                tensor=weight,
                mode=norm_mode,
                device=target_dev,
                out_dtype=weight.dtype if weight.is_floating_point() else default_out_dtype,
                padding_idx=padding_idx,
                vram_limit_bytes=vram_limit_bytes,
            )
        _set_submodule(model, mod_name, replacement)
        installed_tables.append(mod_name)
        modes[mod_name] = replacement.mode
        total_bytes += replacement.nbytes

    # Attach unmatched file-backed frozen specs directly at their dotted parent path
    # (e.g. `model.per_layer_token_embd` on DeepseekV41Model where the attribute starts as None).
    for spec in unmatched_specs:
        target_path = spec.name.removesuffix(".weight")
        resolved = _resolve_attach_root(model, target_path)
        if resolved is None:
            continue
        if len(spec.logical_shape) < 2:
            raise ValueError(
                f"Cannot determine (num_embeddings, embedding_dim) for frozen table {spec.name!r}."
            )
        root_mod, rel_path = resolved
        num_emb = int(spec.logical_shape[0])
        emb_dim = int(spec.logical_shape[1])
        replacement = table_cls(
            num_embeddings=num_emb,
            embedding_dim=emb_dim,
            ggml_type=spec.ggml_type
            if spec.ggml_type is not None
            else _dtype_to_ggml_name(default_out_dtype),
            file_path=spec.file_path,
            data_offset=spec.data_offset,
            nbytes=spec.nbytes,
            mode=_effective_mode_for_spec(spec),
            device=target_dev,
            out_dtype=default_out_dtype,
            vram_limit_bytes=vram_limit_bytes,
            weight_scale_path=spec.weight_scale_path,
            weight_scale_offset=spec.weight_scale_offset,
            weight_scale_nbytes=spec.weight_scale_nbytes,
            weight_scale_ggml_type=spec.weight_scale_ggml_type,
        )
        _set_submodule(root_mod, rel_path, replacement)
        installed_tables.append(rel_path)
        modes[rel_path] = replacement.mode
        total_bytes += replacement.nbytes

    return {
        "active": bool(installed_tables),
        "modules": len(installed_tables),
        "tables": installed_tables,
        "modes": modes,
        "total_bytes": total_bytes,
        "why_not": None if installed_tables else "no eligible frozen tables materialized",
    }
