"""Stock-safe physical MoE expert pruning and optional Wanda MLP width slicing.

All operations run on unquantized floating-point GGUF checkpoints (``f32``,
``f16``, ``bf16``) prior to quantization, slicing physical weight tensors without
requantization, updating GGUF architecture metadata, and subsetting any
companion ``imatrix.gguf`` file so downstream quantization uses aligned
calibration statistics.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from actuator.compress._gguf_io import (
    GGUFHeader,
    GGUFTensorInfo,
    TensorPayload,
    TensorSliceSource,
    UNQUANTIZED_TYPES,
    kv_get,
    read_gguf_header,
    splice_u32_kvs,
    tensor_row_bytes,
    write_gguf_atomic,
)
from actuator.errors import ActuatorRefusal

try:
    from actuator.recipes.compat import STOCK_ARRAY_FFN_ARCHS
except ImportError:
    STOCK_ARRAY_FFN_ARCHS: frozenset[str] = frozenset(
        {"llama", "llama4", "deci", "gemma3n", "hunyuan_dense"}
    )

__all__ = [
    "MLPSliceResult",
    "MoEPruneResult",
    "STOCK_ARRAY_FFN_ARCHS",
    "prune_moe_experts",
    "rank_mlp_neurons_wanda",
    "rank_moe_experts",
    "slice_mlp_widths",
    "subset_imatrix_gguf",
]

_BLK_TENSOR_RE = re.compile(r"^blk\.(\d+)\.(.+)$")
_EXPS_WEIGHT_NAMES = frozenset(
    {
        "ffn_gate_exps.weight",
        "ffn_up_exps.weight",
        "ffn_down_exps.weight",
        "ffn_gate_up_exps.weight",
    }
)
_EXPS_BIAS_NAMES = frozenset(
    {
        "ffn_gate_exps.bias",
        "ffn_up_exps.bias",
        "ffn_down_exps.bias",
        "ffn_gate_up_exps.bias",
    }
)
_ROUTER_WEIGHT_NAMES = frozenset({"ffn_gate_inp.weight"})
_ROUTER_1D_NAMES = frozenset({"exp_probs_b", "exp_probs_b.bias", "ffn_gate_inp.bias"})


@dataclass(frozen=True)
class MoEPruneResult:
    """Summary returned by :func:`prune_moe_experts`."""

    src_gguf: Path
    dst_gguf: Path
    architecture: str
    original_expert_count: int
    kept_expert_counts: dict[int, int]
    kept_experts: dict[int, tuple[int, ...]]
    tensors_sliced: tuple[str, ...]
    src_bytes: int
    dst_bytes: int
    imatrix_dst: Path | None = None


@dataclass(frozen=True)
class MLPSliceResult:
    """Summary returned by :func:`slice_mlp_widths`."""

    src_gguf: Path
    dst_gguf: Path
    architecture: str
    layer_widths: tuple[int, ...]
    kept_neurons: dict[int, tuple[int, ...]]
    tensors_sliced: tuple[str, ...]
    src_bytes: int
    dst_bytes: int
    imatrix_dst: Path | None = None


def _decode_float32(raw: bytes, ggml_type: int) -> Any:
    """Decode raw unquantized ``f32``/``f16``/``bf16`` bytes to a 1D float32 numpy array."""
    import numpy as np

    if ggml_type == 0:
        return np.frombuffer(raw, dtype="<f4").copy()
    if ggml_type == 1:
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if ggml_type == 30:
        u16 = np.frombuffer(raw, dtype="<u2")
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32)
    raise ActuatorRefusal(
        f"Tensor type id {ggml_type} is quantized; unquantized f32/f16/bf16 is required.",
        code="incompatible_block",
        facts={"ggml_type": ggml_type},
    )


def _raw_elem_dtype(ggml_type: int) -> Any:
    """Return a byte-preserving numpy dtype for slicing unquantized tensors losslessly."""
    import numpy as np

    if ggml_type == 0:
        return np.dtype("<u4")
    if ggml_type in (1, 30):
        return np.dtype("<u2")
    raise ActuatorRefusal(
        f"Tensor type id {ggml_type} is quantized; unquantized f32/f16/bf16 is required.",
        code="incompatible_block",
        facts={"ggml_type": ggml_type},
    )


def _read_tensor_bytes(header: GGUFHeader, info: GGUFTensorInfo) -> bytes:
    with header.path.open("rb") as fh:
        fh.seek(header.tensor_abs_offset(info))
        data = fh.read(info.nbytes)
    if len(data) != info.nbytes:
        raise EOFError(f"Short read for tensor {info.name!r} in {header.path}.")
    return data


def _find_moe_layers(header: GGUFHeader) -> dict[int, GGUFTensorInfo]:
    layers: dict[int, GGUFTensorInfo] = {}
    for tensor in header.tensors:
        match = _BLK_TENSOR_RE.match(tensor.name)
        if match and match.group(2) == "ffn_down_exps.weight":
            layers[int(match.group(1))] = tensor
    return dict(sorted(layers.items()))


def _require_unquantized(info: GGUFTensorInfo, context: str) -> None:
    if info.ggml_type not in UNQUANTIZED_TYPES:
        raise ActuatorRefusal(
            f"{context} requires unquantized f16/bf16/f32 tensors, but {info.name!r} is "
            f"{info.type_name!r}. Run structural pruning before quantization.",
            code="incompatible_block",
            facts={"tensor": info.name, "ggml_type": info.type_name},
        )


def _load_imatrix_vector(
    im_header: GGUFHeader | None,
    tensor_name: str,
) -> Any | None:
    if im_header is None:
        return None
    info = im_header.tensor_map.get(tensor_name)
    if info is None:
        return None
    raw = _read_tensor_bytes(im_header, info)
    return _decode_float32(raw, info.ggml_type)


def rank_moe_experts(
    src_gguf: str | Path,
    imatrix_gguf: str | Path | None = None,
) -> dict[int, list[int]]:
    """Rank routed experts per layer in descending activation-weighted Frobenius energy.

    Computes ``(W^2 * ffn_down_exps.in_sum2).sum()`` per expert when ``imatrix_gguf``
    provides ``blk.{L}.ffn_down_exps.weight.in_sum2``, falling back to plain Frobenius
    weight energy ``(W^2).sum()`` otherwise.
    """
    import numpy as np

    header = read_gguf_header(src_gguf)
    moe_layers = _find_moe_layers(header)
    if not moe_layers:
        raise ActuatorRefusal(
            f"{header.path} has no routed MoE expert tensors (ffn_down_exps.weight).",
            code="incompatible_block",
            facts={"path": str(header.path)},
        )

    im_header = read_gguf_header(imatrix_gguf) if imatrix_gguf is not None else None
    rankings: dict[int, list[int]] = {}

    with header.path.open("rb") as fh:
        for layer_idx, info in moe_layers.items():
            _require_unquantized(info, "MoE expert ranking")
            if len(info.dims) != 3:
                raise ActuatorRefusal(
                    f"Expected 3D ffn_down_exps tensor in layer {layer_idx}, got dims {info.dims}.",
                    code="incompatible_block",
                    facts={"tensor": info.name, "dims": list(info.dims)},
                )
            n_ff_exp, n_embd, n_exp = info.dims
            im_vec = _load_imatrix_vector(im_header, f"{info.name}.in_sum2")
            in_sum2 = None
            if im_vec is not None and im_vec.size == n_exp * n_ff_exp:
                in_sum2 = im_vec.reshape(n_exp, n_ff_exp).astype(np.float64)

            expert_nbytes = tensor_row_bytes(n_ff_exp, info.ggml_type) * n_embd
            base_off = header.tensor_abs_offset(info)
            scores: list[tuple[float, int]] = []
            for exp_idx in range(n_exp):
                fh.seek(base_off + exp_idx * expert_nbytes)
                raw = fh.read(expert_nbytes)
                if len(raw) != expert_nbytes:
                    raise EOFError(f"Short read for {info.name!r} expert {exp_idx}.")
                arr = _decode_float32(raw, info.ggml_type).reshape(n_embd, n_ff_exp)
                col_energy = np.einsum("ij,ij->j", arr, arr, dtype=np.float64)
                if in_sum2 is not None:
                    energy = float(np.dot(col_energy, in_sum2[exp_idx]))
                else:
                    energy = float(col_energy.sum())
                scores.append((energy, exp_idx))

            scores.sort(key=lambda pair: (-pair[0], pair[1]))
            rankings[layer_idx] = [exp_idx for _, exp_idx in scores]

    return rankings


def _make_outer_slice_writer(
    src_path: Path,
    abs_offset: int,
    slice_bytes: int,
    indices: Sequence[int],
) -> TensorPayload:
    """Stream selected outermost slices (GGUF highest axis) without loading whole tensor."""

    def _writer(out: BinaryIO) -> int:
        written = 0
        with src_path.open("rb") as fh:
            for idx in indices:
                fh.seek(abs_offset + idx * slice_bytes)
                remaining = slice_bytes
                while remaining > 0:
                    chunk = fh.read(min(8 * 1024 * 1024, remaining))
                    if not chunk:
                        raise EOFError(f"Short read slicing {src_path} index {idx}.")
                    out.write(chunk)
                    written += len(chunk)
                    remaining -= len(chunk)
        return written

    return _writer


def subset_imatrix_gguf(
    imatrix_src: str | Path,
    imatrix_dst: str | Path,
    *,
    kept_experts: Mapping[int, Sequence[int]] | None = None,
    kept_neurons: Mapping[int, Sequence[int]] | None = None,
) -> Path:
    """Subset an ``imatrix.gguf`` file to match pruned MoE experts and/or MLP widths."""
    import numpy as np

    header = read_gguf_header(imatrix_src)
    exp_map = {int(k): [int(i) for i in v] for k, v in (kept_experts or {}).items()}
    neu_map = {int(k): [int(i) for i in v] for k, v in (kept_neurons or {}).items()}

    out_tensors: list[tuple[str, Sequence[int], int, TensorPayload]] = []
    for info in header.tensors:
        match = _BLK_TENSOR_RE.match(info.name)
        layer_idx = int(match.group(1)) if match else None
        suffix = match.group(2) if match else ""

        new_dims: tuple[int, ...] = info.dims
        payload: TensorPayload = TensorSliceSource(
            path=header.path,
            abs_offset=header.tensor_abs_offset(info),
            nbytes=info.nbytes,
        )

        is_exps_stat = (
            layer_idx is not None
            and "_exps." in suffix
            and suffix.endswith((".in_sum2", ".in_sum", ".counts"))
        )
        is_dense_down_stat = (
            layer_idx is not None
            and suffix in ("ffn_down.weight.in_sum2", "ffn_down.weight.in_sum")
        )

        if is_exps_stat and layer_idx is not None and (
            layer_idx in exp_map or (layer_idx in neu_map and "ffn_down_exps." in suffix)
        ):
            _require_unquantized(info, "imatrix subsetting")
            raw = _read_tensor_bytes(header, info)
            dtype = _raw_elem_dtype(info.ggml_type)
            arr = np.frombuffer(raw, dtype=dtype)
            is_counts = suffix.endswith(".counts")

            if is_counts and layer_idx in exp_map:
                sel_e = exp_map[layer_idx]
                if len(info.dims) == 1 and info.dims[0] > 1:
                    sliced = arr[sel_e]
                    new_dims = (len(sel_e),)
                    payload = np.ascontiguousarray(sliced).tobytes()
                elif len(info.dims) == 2 and info.dims[1] > 1:
                    mat = arr.reshape(info.dims[1], info.dims[0])
                    sliced = mat[sel_e, :]
                    new_dims = (info.dims[0], len(sel_e))
                    payload = np.ascontiguousarray(sliced).tobytes()
            elif not is_counts:
                if len(info.dims) == 2:
                    n_in, n_exp = info.dims
                    mat = arr.reshape(n_exp, n_in)
                    if layer_idx in exp_map:
                        mat = mat[exp_map[layer_idx], :]
                    if layer_idx in neu_map and "ffn_down_exps." in suffix:
                        mat = mat[:, neu_map[layer_idx]]
                    new_dims = (mat.shape[1], mat.shape[0])
                    payload = np.ascontiguousarray(mat).tobytes()
                elif len(info.dims) == 1 and layer_idx in exp_map:
                    total = info.dims[0]
                    # Infer original expert count from sibling counts tensor if available.
                    counts_name = suffix.rsplit(".", 1)[0] + ".counts"
                    counts_info = header.tensor_map.get(f"blk.{layer_idx}.{counts_name}")
                    orig_exp = (
                        counts_info.dims[-1]
                        if counts_info is not None and counts_info.dims[-1] > 1
                        else None
                    )
                    if orig_exp is not None and total % orig_exp == 0:
                        n_in = total // orig_exp
                        mat = arr.reshape(orig_exp, n_in)[exp_map[layer_idx], :]
                        if layer_idx in neu_map and "ffn_down_exps." in suffix:
                            mat = mat[:, neu_map[layer_idx]]
                        new_dims = (mat.size,)
                        payload = np.ascontiguousarray(mat).tobytes()
        elif is_dense_down_stat and layer_idx is not None and layer_idx in neu_map:
            _require_unquantized(info, "imatrix subsetting")
            raw = _read_tensor_bytes(header, info)
            dtype = _raw_elem_dtype(info.ggml_type)
            arr = np.frombuffer(raw, dtype=dtype)
            sel_n = neu_map[layer_idx]
            if len(info.dims) == 1:
                sliced = arr[sel_n]
                new_dims = (len(sel_n),)
            elif len(info.dims) == 2:
                mat = arr.reshape(info.dims[1], info.dims[0])
                sliced = mat[:, sel_n]
                new_dims = (len(sel_n), info.dims[1])
            else:
                raise ActuatorRefusal(
                    f"Unexpected imatrix dims {info.dims} for {info.name!r}.",
                    code="incompatible_block",
                    facts={"tensor": info.name, "dims": list(info.dims)},
                )
            payload = np.ascontiguousarray(sliced).tobytes()

        out_tensors.append((info.name, new_dims, info.ggml_type, payload))

    return write_gguf_atomic(
        imatrix_dst,
        version=header.version,
        kv_entries=header.kv_entries,
        tensors=out_tensors,
        alignment=header.alignment,
    )


def prune_moe_experts(
    src_gguf: str | Path,
    dst_gguf: str | Path,
    *,
    keep_experts: int | Mapping[int, Sequence[int]],
    imatrix_src: str | Path | None = None,
    imatrix_dst: str | Path | None = None,
    allow_non_uniform: bool = False,
) -> MoEPruneResult:
    """Physically prune routed MoE experts from an unquantized GGUF model.

    Slices ``ffn_gate_exps``, ``ffn_up_exps``, ``ffn_down_exps``,
    ``ffn_gate_up_exps`` (GGUF axis 2), ``ffn_gate_inp`` (GGUF axis 1), and
    ``exp_probs_b`` / router bias (GGUF axis 0), updates ``{arch}.expert_count``,
    writes atomically, and optionally subsets ``imatrix_src`` to ``imatrix_dst``.
    """
    header = read_gguf_header(src_gguf)
    moe_layers = _find_moe_layers(header)
    if not moe_layers:
        raise ActuatorRefusal(
            f"{header.path} is a dense model (no ffn_down_exps.weight tensors); "
            "MoE expert pruning cannot run on it.",
            code="incompatible_block",
            facts={"path": str(header.path)},
        )

    arch = str(kv_get(header, "general.architecture", "") or "")
    first_down = next(iter(moe_layers.values()))
    _require_unquantized(first_down, "MoE expert pruning")
    orig_expert_count = int(
        kv_get(header, f"{arch}.expert_count", first_down.dims[2])
        if arch
        else first_down.dims[2]
    )
    expert_used_count = int(
        kv_get(header, f"{arch}.expert_used_count", 1) if arch else 1
    )

    kept_by_layer: dict[int, tuple[int, ...]] = {}
    if isinstance(keep_experts, int) and not isinstance(keep_experts, bool):
        if keep_experts < expert_used_count:
            raise ActuatorRefusal(
                f"Cannot keep {keep_experts} experts when {arch or 'model'} routes "
                f"expert_used_count={expert_used_count} experts per token.",
                code="incompatible_block",
                facts={
                    "keep_experts": keep_experts,
                    "expert_used_count": expert_used_count,
                },
            )
        if keep_experts <= 0 or keep_experts > orig_expert_count:
            raise ActuatorRefusal(
                f"keep_experts={keep_experts} must be between 1 and {orig_expert_count}.",
                code="incompatible_block",
                facts={
                    "keep_experts": keep_experts,
                    "original_expert_count": orig_expert_count,
                },
            )
        rankings = rank_moe_experts(src_gguf, imatrix_gguf=imatrix_src)
        for layer_idx, ranked in rankings.items():
            kept_by_layer[layer_idx] = tuple(sorted(ranked[:keep_experts]))
    else:
        for layer_idx, down_info in moe_layers.items():
            if layer_idx not in keep_experts:
                raise ActuatorRefusal(
                    f"Missing kept expert list for MoE layer {layer_idx}.",
                    code="incompatible_block",
                    facts={"layer": layer_idx},
                )
            layer_exp_total = down_info.dims[2]
            raw_ids = [int(i) for i in keep_experts[layer_idx]]
            if len(set(raw_ids)) != len(raw_ids):
                raise ActuatorRefusal(
                    f"Duplicate expert indices provided for layer {layer_idx}.",
                    code="incompatible_block",
                    facts={"layer": layer_idx},
                )
            if any(i < 0 or i >= layer_exp_total for i in raw_ids):
                raise ActuatorRefusal(
                    f"Expert index out of range [0, {layer_exp_total}) for layer {layer_idx}.",
                    code="incompatible_block",
                    facts={"layer": layer_idx, "expert_count": layer_exp_total},
                )
            if len(raw_ids) < expert_used_count:
                raise ActuatorRefusal(
                    f"Layer {layer_idx} keeps {len(raw_ids)} experts, fewer than "
                    f"expert_used_count={expert_used_count}.",
                    code="incompatible_block",
                    facts={
                        "layer": layer_idx,
                        "kept": len(raw_ids),
                        "expert_used_count": expert_used_count,
                    },
                )
            kept_by_layer[layer_idx] = tuple(raw_ids)

    unique_counts = {len(ids) for ids in kept_by_layer.values()}
    if len(unique_counts) > 1 and not allow_non_uniform:
        raise ActuatorRefusal(
            "Non-uniform per-layer expert counts are not supported by stock llama.cpp "
            "(all MoE layers must keep the same expert_count unless allow_non_uniform=True).",
            code="incompatible_block",
            facts={"counts": {str(k): len(v) for k, v in kept_by_layer.items()}},
        )

    out_tensors: list[tuple[str, Sequence[int], int, TensorPayload]] = []
    sliced_names: list[str] = []

    for info in header.tensors:
        match = _BLK_TENSOR_RE.match(info.name)
        layer_idx = int(match.group(1)) if match else None
        suffix = match.group(2) if match else ""

        if layer_idx is None or layer_idx not in kept_by_layer:
            out_tensors.append(
                (
                    info.name,
                    info.dims,
                    info.ggml_type,
                    TensorSliceSource(
                        header.path, header.tensor_abs_offset(info), info.nbytes
                    ),
                )
            )
            continue

        kept = kept_by_layer[layer_idx]
        abs_off = header.tensor_abs_offset(info)

        if suffix in _EXPS_WEIGHT_NAMES:
            _require_unquantized(info, "MoE expert pruning")
            if len(info.dims) != 3:
                raise ActuatorRefusal(
                    f"Expected 3D expert tensor {info.name!r}, got dims {info.dims}.",
                    code="incompatible_block",
                    facts={"tensor": info.name, "dims": list(info.dims)},
                )
            ne0, ne1, _ne2 = info.dims
            slice_bytes = tensor_row_bytes(ne0, info.ggml_type) * ne1
            new_dims = (ne0, ne1, len(kept))
            payload = _make_outer_slice_writer(header.path, abs_off, slice_bytes, kept)
            out_tensors.append((info.name, new_dims, info.ggml_type, payload))
            sliced_names.append(info.name)
        elif suffix in _ROUTER_WEIGHT_NAMES or suffix in _EXPS_BIAS_NAMES:
            _require_unquantized(info, "MoE expert pruning")
            if len(info.dims) != 2:
                raise ActuatorRefusal(
                    f"Expected 2D tensor {info.name!r}, got dims {info.dims}.",
                    code="incompatible_block",
                    facts={"tensor": info.name, "dims": list(info.dims)},
                )
            ne0, _ne1 = info.dims
            slice_bytes = tensor_row_bytes(ne0, info.ggml_type)
            new_dims = (ne0, len(kept))
            payload = _make_outer_slice_writer(header.path, abs_off, slice_bytes, kept)
            out_tensors.append((info.name, new_dims, info.ggml_type, payload))
            sliced_names.append(info.name)
        elif suffix in _ROUTER_1D_NAMES:
            _require_unquantized(info, "MoE expert pruning")
            if len(info.dims) != 1:
                raise ActuatorRefusal(
                    f"Expected 1D tensor {info.name!r}, got dims {info.dims}.",
                    code="incompatible_block",
                    facts={"tensor": info.name, "dims": list(info.dims)},
                )
            elem_bytes = tensor_row_bytes(1, info.ggml_type)
            new_dims = (len(kept),)
            payload = _make_outer_slice_writer(header.path, abs_off, elem_bytes, kept)
            out_tensors.append((info.name, new_dims, info.ggml_type, payload))
            sliced_names.append(info.name)
        else:
            out_tensors.append(
                (
                    info.name,
                    info.dims,
                    info.ggml_type,
                    TensorSliceSource(header.path, abs_off, info.nbytes),
                )
            )

    kv_updates: dict[str, int | Sequence[int]] = {}
    if arch:
        if len(unique_counts) == 1:
            kv_updates[f"{arch}.expert_count"] = next(iter(unique_counts))
        else:
            block_count = int(
                kv_get(header, f"{arch}.block_count", max(kept_by_layer) + 1)
            )
            kv_updates[f"{arch}.expert_count"] = [
                len(kept_by_layer.get(layer_i, ())) for layer_i in range(block_count)
            ]
    new_kvs = splice_u32_kvs(header.kv_entries, kv_updates)

    dst_path = write_gguf_atomic(
        dst_gguf,
        version=header.version,
        kv_entries=new_kvs,
        tensors=out_tensors,
        alignment=header.alignment,
    )

    out_im_path: Path | None = None
    if imatrix_src is not None and imatrix_dst is not None:
        out_im_path = subset_imatrix_gguf(
            imatrix_src, imatrix_dst, kept_experts=kept_by_layer
        )

    return MoEPruneResult(
        src_gguf=header.path,
        dst_gguf=dst_path,
        architecture=arch,
        original_expert_count=orig_expert_count,
        kept_expert_counts={k: len(v) for k, v in kept_by_layer.items()},
        kept_experts=kept_by_layer,
        tensors_sliced=tuple(sliced_names),
        src_bytes=header.path.stat().st_size,
        dst_bytes=dst_path.stat().st_size,
        imatrix_dst=out_im_path,
    )


def rank_mlp_neurons_wanda(
    src_gguf: str | Path,
    imatrix_gguf: str | Path | None = None,
) -> dict[int, list[int]]:
    """Rank dense MLP hidden neurons per layer by Wanda score ``sum_o |W_down[o, j]| * ||X_j||_2``.

    Uses ``blk.{L}.ffn_down.weight.in_sum2`` from ``imatrix_gguf`` when supplied,
    falling back to column absolute-value sum of ``ffn_down.weight`` otherwise.
    """
    import numpy as np

    header = read_gguf_header(src_gguf)
    im_header = read_gguf_header(imatrix_gguf) if imatrix_gguf is not None else None

    dense_layers: dict[int, GGUFTensorInfo] = {}
    for tensor in header.tensors:
        match = _BLK_TENSOR_RE.match(tensor.name)
        if match and match.group(2) == "ffn_down.weight":
            dense_layers[int(match.group(1))] = tensor

    if not dense_layers:
        raise ActuatorRefusal(
            f"{header.path} has no dense MLP tensors (ffn_down.weight).",
            code="incompatible_block",
            facts={"path": str(header.path)},
        )

    rankings: dict[int, list[int]] = {}
    for layer_idx, info in sorted(dense_layers.items()):
        _require_unquantized(info, "Wanda MLP neuron ranking")
        if len(info.dims) != 2:
            raise ActuatorRefusal(
                f"Expected 2D ffn_down.weight in layer {layer_idx}, got dims {info.dims}.",
                code="incompatible_block",
                facts={"tensor": info.name, "dims": list(info.dims)},
            )
        n_ff, n_embd = info.dims
        raw = _read_tensor_bytes(header, info)
        mat = _decode_float32(raw, info.ggml_type).reshape(n_embd, n_ff)
        col_abs = np.abs(mat).sum(axis=0, dtype=np.float64)
        im_vec = _load_imatrix_vector(im_header, f"{info.name}.in_sum2")
        if im_vec is not None and im_vec.size == n_ff:
            act_norm = np.sqrt(np.maximum(im_vec.astype(np.float64), 0.0))
            scores = col_abs * act_norm
        else:
            scores = col_abs
        order = sorted(range(n_ff), key=lambda j: (-float(scores[j]), j))
        rankings[layer_idx] = order

    return rankings


def slice_mlp_widths(
    src_gguf: str | Path,
    dst_gguf: str | Path,
    *,
    widths: Mapping[int, int] | Mapping[int, Sequence[int]],
    imatrix_src: str | Path | None = None,
    imatrix_dst: str | Path | None = None,
    allow_custom_runtime: bool = False,
) -> MLPSliceResult:
    """Physically slice MLP hidden widths per layer and write array ``feed_forward_length``.

    Refuses architectures without native stock ``llama.cpp`` array-FFN support
    unless ``allow_custom_runtime=True``.
    """
    import numpy as np

    header = read_gguf_header(src_gguf)
    arch = str(kv_get(header, "general.architecture", "") or "")
    if arch not in STOCK_ARRAY_FFN_ARCHS and not allow_custom_runtime:
        raise ActuatorRefusal(
            f"Architecture {arch!r} does not support per-layer array feed_forward_length "
            f"in stock llama.cpp (supported: {', '.join(sorted(STOCK_ARRAY_FFN_ARCHS))}). "
            "Pass allow_custom_runtime=True only for custom runtimes.",
            code="incompatible_block",
            facts={
                "architecture": arch,
                "supported_archs": sorted(STOCK_ARRAY_FFN_ARCHS),
            },
        )

    layer_downs: dict[int, GGUFTensorInfo] = {}
    moe_mlp_layers: set[int] = set()
    layer_suffixes: dict[int, set[str]] = {}
    for tensor in header.tensors:
        match = _BLK_TENSOR_RE.match(tensor.name)
        if not match:
            continue
        l_idx = int(match.group(1))
        suffix = match.group(2)
        layer_suffixes.setdefault(l_idx, set()).add(suffix)
        if suffix == "ffn_down.weight":
            layer_downs[l_idx] = tensor
        elif suffix == "ffn_down_exps.weight":
            moe_mlp_layers.add(l_idx)

    if not layer_downs:
        if moe_mlp_layers:
            raise ActuatorRefusal(
                f"{header.path} only contains MoE expert MLP tensors (ffn_down_exps.weight); "
                "slice_mlp_widths supports dense ffn_down.weight layers only "
                "(use prune_moe_experts for MoE layers).",
                code="incompatible_block",
                facts={"path": str(header.path), "moe_layers": sorted(moe_mlp_layers)},
            )
        raise ActuatorRefusal(
            f"{header.path} has no dense MLP ffn_down.weight tensors to slice.",
            code="incompatible_block",
            facts={"path": str(header.path)},
        )

    requested_layers = sorted({int(raw_layer) for raw_layer in widths})
    for layer_idx in requested_layers:
        suffixes = layer_suffixes.get(layer_idx, set())
        if layer_idx in moe_mlp_layers:
            raise ActuatorRefusal(
                f"Layer {layer_idx} contains MoE expert MLP tensors (ffn_down_exps.weight); "
                "slice_mlp_widths supports dense ffn_down.weight layers only "
                "(use prune_moe_experts for MoE layers).",
                code="incompatible_block",
                facts={"layer": layer_idx, "path": str(header.path)},
            )
        fused = sorted(s for s in suffixes if s.startswith("ffn_gate_up"))
        if fused:
            raise ActuatorRefusal(
                f"Layer {layer_idx} uses fused MLP tensor(s) ({', '.join(fused)}); "
                "slice_mlp_widths supports unfused dense ffn_gate/ffn_up/ffn_down weights only.",
                code="incompatible_block",
                facts={"layer": layer_idx, "tensors": fused},
            )
        mlp_biases = sorted(s for s in suffixes if s in ("ffn_gate.bias", "ffn_up.bias"))
        if mlp_biases:
            raise ActuatorRefusal(
                f"Layer {layer_idx} contains MLP bias tensor(s) ({', '.join(mlp_biases)}); "
                "slice_mlp_widths refuses layers with ffn_gate.bias or ffn_up.bias.",
                code="incompatible_block",
                facts={"layer": layer_idx, "tensors": mlp_biases},
            )
        if layer_idx not in layer_downs:
            raise ActuatorRefusal(
                f"Layer {layer_idx} has no dense ffn_down.weight tensor in {header.path}.",
                code="incompatible_block",
                facts={"layer": layer_idx},
            )

    need_rank = any(
        isinstance(val, int) and not isinstance(val, bool) for val in widths.values()
    )
    rankings = rank_mlp_neurons_wanda(src_gguf, imatrix_src) if need_rank else {}

    kept_neurons: dict[int, tuple[int, ...]] = {}
    for raw_layer, spec in widths.items():
        layer_idx = int(raw_layer)
        down_info = layer_downs[layer_idx]
        orig_ff = down_info.dims[0]
        if isinstance(spec, int) and not isinstance(spec, bool):
            if spec <= 0 or spec > orig_ff:
                raise ActuatorRefusal(
                    f"Target width {spec} for layer {layer_idx} must be in [1, {orig_ff}].",
                    code="incompatible_block",
                    facts={"layer": layer_idx, "width": spec, "original_width": orig_ff},
                )
            kept_neurons[layer_idx] = tuple(sorted(rankings[layer_idx][:spec]))
        else:
            ids = [int(i) for i in spec]
            if not ids or len(set(ids)) != len(ids) or any(i < 0 or i >= orig_ff for i in ids):
                raise ActuatorRefusal(
                    f"Invalid kept neuron indices for layer {layer_idx} (original width {orig_ff}).",
                    code="incompatible_block",
                    facts={"layer": layer_idx, "original_width": orig_ff},
                )
            kept_neurons[layer_idx] = tuple(ids)

    out_tensors: list[tuple[str, Sequence[int], int, TensorPayload]] = []
    sliced_names: list[str] = []

    for info in header.tensors:
        match = _BLK_TENSOR_RE.match(info.name)
        layer_idx = int(match.group(1)) if match else None
        suffix = match.group(2) if match else ""

        if layer_idx is None or layer_idx not in kept_neurons:
            out_tensors.append(
                (
                    info.name,
                    info.dims,
                    info.ggml_type,
                    TensorSliceSource(
                        header.path, header.tensor_abs_offset(info), info.nbytes
                    ),
                )
            )
            continue

        sel = list(kept_neurons[layer_idx])
        abs_off = header.tensor_abs_offset(info)

        if suffix in ("ffn_gate.weight", "ffn_up.weight"):
            _require_unquantized(info, "MLP width slicing")
            ne0, _ne1 = info.dims
            row_bytes = tensor_row_bytes(ne0, info.ggml_type)
            payload = _make_outer_slice_writer(header.path, abs_off, row_bytes, sel)
            out_tensors.append((info.name, (ne0, len(sel)), info.ggml_type, payload))
            sliced_names.append(info.name)
        elif suffix == "ffn_down.weight":
            _require_unquantized(info, "MLP width slicing")
            n_ff, n_embd = info.dims
            raw = _read_tensor_bytes(header, info)
            mat = np.frombuffer(raw, dtype=_raw_elem_dtype(info.ggml_type)).reshape(n_embd, n_ff)
            sliced = np.ascontiguousarray(mat[:, sel])
            out_tensors.append(
                (info.name, (len(sel), n_embd), info.ggml_type, sliced.tobytes())
            )
            sliced_names.append(info.name)
        else:
            out_tensors.append(
                (
                    info.name,
                    info.dims,
                    info.ggml_type,
                    TensorSliceSource(header.path, abs_off, info.nbytes),
                )
            )

    block_count = int(
        kv_get(header, f"{arch}.block_count", max(layer_downs) + 1)
        if arch
        else max(layer_downs) + 1
    )
    orig_ff_kv = kv_get(header, f"{arch}.feed_forward_length") if arch else None
    layer_widths: list[int] = []
    for layer_i in range(block_count):
        if layer_i in kept_neurons:
            layer_widths.append(len(kept_neurons[layer_i]))
        elif layer_i in layer_downs:
            layer_widths.append(int(layer_downs[layer_i].dims[0]))
        elif isinstance(orig_ff_kv, list) and layer_i < len(orig_ff_kv):
            layer_widths.append(int(orig_ff_kv[layer_i]))
        elif isinstance(orig_ff_kv, int):
            layer_widths.append(int(orig_ff_kv))
        else:
            layer_widths.append(0)

    kv_updates: dict[str, int | Sequence[int]] = {}
    if arch:
        kv_updates[f"{arch}.feed_forward_length"] = layer_widths
    new_kvs = splice_u32_kvs(header.kv_entries, kv_updates)

    dst_path = write_gguf_atomic(
        dst_gguf,
        version=header.version,
        kv_entries=new_kvs,
        tensors=out_tensors,
        alignment=header.alignment,
    )

    out_im_path: Path | None = None
    if imatrix_src is not None and imatrix_dst is not None:
        out_im_path = subset_imatrix_gguf(
            imatrix_src, imatrix_dst, kept_neurons=kept_neurons
        )

    return MLPSliceResult(
        src_gguf=header.path,
        dst_gguf=dst_path,
        architecture=arch,
        layer_widths=tuple(layer_widths),
        kept_neurons=kept_neurons,
        tensors_sliced=tuple(sliced_names),
        src_bytes=header.path.stat().st_size,
        dst_bytes=dst_path.stat().st_size,
        imatrix_dst=out_im_path,
    )
