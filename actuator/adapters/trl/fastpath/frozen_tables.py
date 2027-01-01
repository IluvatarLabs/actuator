"""Frozen embedding tables kept packed on the GPU, in host memory or in their weight file."""

from __future__ import annotations

import contextlib
import mmap
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

from actuator.adapters.trl.fastpath import _tiers, checkpoint
from actuator.adapters.trl.fastpath._patch import inactive, model_and_base
from actuator.adapters.trl.fastpath._tiers import available_host_ram as _available_host_ram_bytes
from actuator.adapters.trl.fastpath.gguf_formats import get_ggml_format, packed_byte_shape
from actuator.adapters.trl.fastpath.gguf_kernels import decode
from actuator.adapters.trl.fastpath.moe import is_table_name
from actuator.compress._gguf_contracts import TensorTierSpec

_DTYPE_FORMATS = {
    torch.float32: "f32",
    torch.float16: "f16",
    torch.bfloat16: "bf16",
    torch.float8_e4m3fn: "f8_e4m3",
}


def table_mode(asked: str | bool | None) -> str:
    """``training.engram_offload`` as ``auto``, ``gpu``, ``ram``, ``ssd`` or ``none``."""
    mode = "auto" if asked is None else str(asked).strip().lower()
    mode = "none" if mode in ("off", "false") else mode
    if mode not in ("auto", "gpu", "ram", "ssd", "none"):
        raise ValueError(
            f"Unsupported frozen table offload mode {asked!r}; expected one of auto, gpu, ram, "
            "ssd, none."
        )
    return mode


def place_table(nbytes: int, mode: str, device: Any, vram_limit_bytes: int | None) -> str:
    """Where a table of ``nbytes`` lives: under ``auto`` the GPU if small, else RAM, else its file."""
    if mode != "auto":
        return mode
    vram = _tiers.free_vram(device, _tiers.vram_cap(device, vram_limit_bytes))
    if nbytes < int(vram * 0.05):
        return "gpu"
    return "ram" if nbytes < int(_available_host_ram_bytes() * 0.50) else "ssd"


def _map_file(path: str | Path, offset: int, nbytes: int, *, whole: bool) -> torch.Tensor:
    """Bytes of ``path`` as a tensor over the page cache, read ahead when all of them are wanted."""
    with open(path, "rb") as fh:
        view = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_COPY)
    if offset + nbytes > len(view):
        raise ValueError(f"Frozen table slice exceeds file size of {path}.")
    with contextlib.suppress(OSError, AttributeError):
        view.madvise(mmap.MADV_WILLNEED if whole else mmap.MADV_RANDOM)
    return torch.frombuffer(view, dtype=torch.uint8, count=nbytes, offset=offset)


class MmapFrozenTableEmbedding(nn.Module):
    """A parameter-free embedding that gathers and decodes only the rows a batch asks for."""

    _actuator_frozen_table = True
    placed = ("_rows", "_scale")

    def __init__(
        self,
        shape: Sequence[int],
        source: torch.Tensor | TensorTierSpec,
        *,
        mode: str = "auto",
        device: Any = "cuda:0",
        out_dtype: torch.dtype = torch.bfloat16,
        padding_idx: int | None = None,
        embed_scale: float | None = None,
        vram_limit_bytes: int | None = None,
    ) -> None:
        super().__init__()
        self.num_embeddings, self.embedding_dim = (int(size) for size in shape)
        self.padding_idx = padding_idx
        self.out_dtype = out_dtype
        self.embed_scale = (
            None if embed_scale is None or float(embed_scale) == 1.0 else float(embed_scale)
        )
        self._embed_scale = (
            None
            if self.embed_scale is None
            else float(torch.tensor(self.embed_scale, dtype=out_dtype).item())
        )
        self._device = _tiers.run_device(device)
        stored = isinstance(source, TensorTierSpec)
        if stored and source.ggml_type is not None:
            self._format = get_ggml_format(source.ggml_type).name
        else:
            self._format = _DTYPE_FORMATS[out_dtype if stored else source.dtype]
        row_bytes = packed_byte_shape((self.embedding_dim,), self._format)[0]
        self.nbytes = source.nbytes if stored else self.num_embeddings * row_bytes
        if self.nbytes < self.num_embeddings * row_bytes:
            raise ValueError(f"Frozen table holds {self.nbytes} bytes, too few for its shape.")
        self.mode = place_table(self.nbytes, mode, self._device, vram_limit_bytes)
        self.mode = "ram" if self.mode == "none" else self.mode
        used = self.num_embeddings * row_bytes
        if stored:
            whole = self.mode != "ssd"
            rows = _map_file(source.file_path, source.data_offset, used, whole=whole)
        else:
            rows = source.detach().cpu().contiguous().view(torch.uint8)
        self._rows = self._settle(rows.view(self.num_embeddings, row_bytes))
        self._scale: torch.Tensor | None = None
        if stored and source.weight_scale_path is not None and source.weight_scale_nbytes > 0:
            self._read_scale(source)
        self._staging = torch.empty(0, dtype=torch.uint8)
        self._memo: tuple[torch.Tensor, torch.Tensor] | None = None

    def _settle(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.to(self._device) if self.mode == "gpu" else tensor

    def _read_scale(self, spec: TensorTierSpec) -> None:
        """The table's scale: one value per row, gathered like the rows, or one for all of them."""
        self._scale_format = get_ggml_format(spec.weight_scale_ggml_type or 0).name
        size = packed_byte_shape((1,), self._scale_format)[0]
        packed = _map_file(
            spec.weight_scale_path, spec.weight_scale_offset, spec.weight_scale_nbytes, whole=False
        ).view(-1, size)
        self._scale_per_row = 1 < packed.shape[0] == self.num_embeddings
        self._scale = self._settle(packed) if self._scale_per_row else packed.to(self._device)

    @property
    def weight(self) -> SimpleNamespace:
        """What transformers asks of an embedding's weight; there is no such tensor."""
        shape = torch.Size((self.num_embeddings, self.embedding_dim))
        return SimpleNamespace(device=torch.device("meta"), dtype=self.out_dtype, shape=shape)

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        return self  # the table stays where it was placed

    def clear_memo(self) -> None:
        self._memo = None

    def _gather(self, packed: torch.Tensor, ids: torch.Tensor, device: Any) -> torch.Tensor:
        """Rows ``ids`` of ``packed`` on ``device``, through pinned memory when they are on the host."""
        if packed.is_cuda or device.type != "cuda":
            return packed.index_select(0, ids.to(packed.device)).to(device)
        need = ids.numel() * packed.shape[1]
        if self._staging.numel() < need:
            size = need + need // 4
            self._staging = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        chosen = self._staging[:need].view(ids.numel(), packed.shape[1])
        torch.index_select(packed, 0, ids, out=chosen)
        return chosen.to(device)

    def _look_up(self, ids: torch.Tensor, device: torch.device) -> torch.Tensor:
        if ids.numel() == 0:
            shape = (*ids.shape, self.embedding_dim)
            return torch.empty(shape, dtype=self.out_dtype, device=device)
        rows, where = torch.unique(ids.to(self._rows.device), return_inverse=True)
        low, high = rows[[0, -1]].tolist()
        if low < 0 or high >= self.num_embeddings:
            raise IndexError(
                f"Embedding id out of range [0, {self.num_embeddings}): got [{low}, {high}]."
            )
        count = rows.numel()
        packed = self._gather(self._rows, rows, device)
        out = decode(packed, self._format, (count, self.embedding_dim), dtype=self.out_dtype)
        if self._scale is not None:
            scale = self._scale
            if self._scale_per_row:
                scale = self._gather(scale, rows, device)
            values = (scale.numel() // scale.shape[1], 1)
            scale = decode(scale, self._scale_format, values, dtype=self.out_dtype)
            out = out * (scale if self._scale_per_row else scale.view(1, -1))
        if self.padding_idx is not None:
            out = out.masked_fill((rows == self.padding_idx).to(device).unsqueeze(-1), 0)
        if self._embed_scale is not None:
            out = out * self._embed_scale
        return out[where.to(device)]

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        device = input_ids.device if input_ids.is_cuda else self._device
        memo = self._memo
        self._memo = None
        if not self.training:
            return self._look_up(input_ids, device)
        if checkpoint.forwarding():  # the replay of this layer asks for the same rows again
            asked = input_ids.cpu()
            out = self._look_up(asked, device)
            self._memo = (asked, out)
            return out
        if memo is not None and torch.is_grad_enabled() and torch.equal(memo[0], input_ids.cpu()):
            return memo[1].to(device)
        return self._look_up(input_ids, device)

    def extra_repr(self) -> str:
        scale = "" if self.embed_scale is None else f", embed_scale={self.embed_scale:g}"
        return (
            f"num_embeddings={self.num_embeddings}, embedding_dim={self.embedding_dim}, "
            f"type={self._format}, mode={self.mode}, nbytes={self.nbytes}{scale}"
        )


def _module_embed_scale(module: Any) -> float | None:
    """Read a scaled word embedding's multiplier (e.g., Gemma 3n / Gemma 4 PLE ``embed_scale``)."""
    raw = getattr(module, "embed_scale", None)
    if isinstance(raw, torch.Tensor):
        if not raw.is_meta and raw.numel() == 1:
            value = float(raw.item())
            return None if value == 1.0 else value
        raw = getattr(module, "scalar_embed_scale", None)
    elif raw is None:
        raw = getattr(module, "scalar_embed_scale", None)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        value = float(raw)
        return None if value == 1.0 else value
    return None


def _spec_for(name: str, specs: Mapping[str, TensorTierSpec]) -> TensorTierSpec | None:
    ends = (f".{name}", f".{name}.weight")
    found = specs.get(name) or specs.get(f"{name}.weight")
    return found or next((spec for key, spec in specs.items() if key.endswith(ends)), None)


def _absent_tables(
    model: Any, specs: Sequence[TensorTierSpec]
) -> Iterator[tuple[Any, str, TensorTierSpec]]:
    """``(root, path, spec)`` for tables of the weight file that the model has no module for yet."""
    for spec in specs:
        path = spec.name.removesuffix(".weight")
        for root in model_and_base(model):
            with contextlib.suppress(AttributeError):
                root.get_submodule(path.rpartition(".")[0])
                yield root, path, spec
                break


def install_frozen_tables(
    model: Any,
    *,
    mode: str = "auto",
    device: Any = "cuda:0",
    tier_specs: Sequence[TensorTierSpec] | None = None,
    vram_limit_bytes: int | None = None,
) -> dict[str, Any]:
    """Replace ``model``'s n-gram and per-layer embedding tables by packed ones."""
    asked = table_mode(mode)
    specs = {s.name: s for s in tier_specs or () if s.is_frozen_table}
    if asked == "none" and not any(s.file_path for s in specs.values()):
        why = "disabled (engram_offload: none)"
        return inactive(why, tables=[], modes={}, total_bytes=0)
    card = _tiers.run_device(device)
    compute = getattr(model, "_actuator_compute_dtype", None)
    default = compute or (torch.bfloat16 if card.type == "cuda" else torch.float32)
    tables: dict[str, MmapFrozenTableEmbedding] = {}

    def build(
        shape: Any,
        source: Any,
        dtype: torch.dtype,
        padding_idx: int | None,
        embed_scale: float | None = None,
    ) -> Any:
        where = asked
        if asked == "none" and isinstance(source, TensorTierSpec):
            where = "gpu" if source.tier == "vram" and card.type == "cuda" else "ram"
        return MmapFrozenTableEmbedding(
            shape,
            source,
            mode=where,
            device=card,
            out_dtype=dtype,
            padding_idx=padding_idx,
            embed_scale=embed_scale,
            vram_limit_bytes=vram_limit_bytes,
        )

    unmatched = {name: spec for name, spec in specs.items() if spec.file_path is not None}
    for name, module in list(model.named_modules()):
        spec = _spec_for(name, specs) if name else None
        if spec is not None:
            unmatched.pop(spec.name, None)
        if isinstance(module, MmapFrozenTableEmbedding):
            tables[name] = module
            continue
        weight = getattr(module, "weight", None)
        dense = isinstance(weight, torch.Tensor) and weight.ndim == 2
        padding_idx = getattr(module, "padding_idx", None)
        embed_scale = _module_embed_scale(module)
        if spec is not None and spec.file_path is not None:
            keep = compute is None and dense and not weight.is_meta and weight.is_floating_point()
            shape = spec.logical_shape or weight.shape
            table = build(shape, spec, weight.dtype if keep else default, padding_idx, embed_scale)
        elif asked != "none" and dense and not weight.is_meta and is_table_name(name):
            dtype = weight.dtype if weight.is_floating_point() else default
            table = build(weight.shape, weight, dtype, padding_idx, embed_scale)
        else:
            continue
        model.set_submodule(name, table)
        tables[name] = table
    for root, path, spec in _absent_tables(model, list(unmatched.values())):
        tables[path] = build(spec.logical_shape, spec, default, None)
        (parent, _, name) = path.rpartition(".")
        setattr(root.get_submodule(parent), name, tables[path])  # which may hold None so far
    if not tables:
        why = "no frozen PLE or engram embedding tables discovered on this model"
        return inactive(why, tables=[], modes={}, total_bytes=0)
    return {
        "active": True,
        "modules": len(tables),
        "tables": list(tables),
        "modes": {name: table.mode for name, table in tables.items()},
        "total_bytes": sum(table.nbytes for table in tables.values()),
        "why_not": None,
    }
