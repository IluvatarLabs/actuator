"""Remove whole experts, or MLP neurons, from an unquantized GGUF and its importance matrix."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

from actuator.compress._gguf_io import (
    GGUF_VALUE_ARRAY,
    GGUF_VALUE_UNSIGNED_32,
    UNQUANTIZED_TYPES,
    GGUFHeader,
    GGUFTensorInfo,
    as_floats,
    kv_get,
    read_gguf_header,
    rewrite_gguf,
)
from actuator.errors import ActuatorRefusal
from actuator.recipes.contracts import STOCK_ARRAY_FFN_ARCHS, CompatFinding, refuse
from actuator.recipes.schema.fields import setting
from actuator.recipes.schema.options import Options

_EXPERT_AXES = {
    "ffn_gate_exps.weight": 3,
    "ffn_up_exps.weight": 3,
    "ffn_down_exps.weight": 3,
    "ffn_gate_up_exps.weight": 3,
    "ffn_gate_inp.weight": 2,
    "ffn_gate_exps.bias": 2,
    "ffn_up_exps.bias": 2,
    "ffn_down_exps.bias": 2,
    "ffn_gate_up_exps.bias": 2,
    "exp_probs_b": 1,
    "exp_probs_b.bias": 1,
    "ffn_gate_inp.bias": 1,
}
Kept = dict[int, list[int]]


class Cuts(Options):
    """The cuts that are commands of their own."""

    slice_mlp: Any = setting(None, "Share of each feed-forward layer to keep.")
    drop_subblocks: Any = setting(None, "Parts of layers to leave out.")


@dataclass(frozen=True)
class PruneResult:
    dst_gguf: Path
    src_bytes: int
    dst_bytes: int
    imatrix_dst: Path | None
    original_expert_count: int = 0
    kept_expert_counts: Mapping[int, int] | None = None
    layer_widths: tuple[int, ...] = ()


def problems(step: Any) -> Iterator[CompatFinding]:
    """The cuts that a model, or llama.cpp as it is, does not allow."""
    o = step.options
    model = step.model
    keep = o.prune_experts
    used = model.expert_used_count or 1
    total = model.expert_count
    if step.is_moe is False and (keep or step.kind == "prune_experts"):
        yield refuse(
            "moe_prune_dense_model",
            f"`prune_experts` removes experts, and `{model.source}` is a dense model.",
            "Remove `prune_experts`. A smaller `quant` makes a dense model smaller.",
        )
    elif keep and not used <= keep <= (total or keep):
        yield refuse(
            "moe_prune_below_active" if keep < used else "moe_prune_exceeds_total",
            f"`prune_experts: {keep}` does not fit a model with {total} experts in each layer that "
            f"asks {used} of them about each word.",
            f"Keep between {used} and {total}.",
        )
    if o.allow_custom_runtime:
        return
    own = "or set `allow_custom_runtime: true` if yours can."
    if (o.slice_mlp or step.kind == "slice_mlp") and model.model_type not in (
        None,
        *STOCK_ARRAY_FFN_ARCHS,
    ):
        archs = ", ".join(sorted(STOCK_ARRAY_FFN_ARCHS))
        yield refuse(
            "mlp_slice_unsupported_arch",
            f"llama.cpp runs layers of different widths for {archs} only, not for "
            f"{model.model_type}.",
            f"Leave out `slice_mlp`, {own}",
        )
    if o.drop_subblocks or step.kind == "drop_subblocks":
        yield refuse(
            "custom_runtime_required",
            "No llama.cpp, Ollama, vLLM or MLX runs a model whose layers have lost a part.",
            f"Leave out `drop_subblocks`, {own}",
        )


def _refuse(msg: str, **facts: Any) -> NoReturn:
    raise ActuatorRefusal(msg, code="incompatible_block", facts=facts)


def _in_layer(name: str) -> tuple[int, str]:
    found = re.match(r"blk\.(\d+)\.(.+)$", name)
    return (int(found[1]), found[2]) if found else (-1, name)


def _find_layers(hdr: GGUFHeader, suffix: str) -> dict[int, GGUFTensorInfo]:
    named = ((_in_layer(t.name), t) for t in hdr.tensors)
    return dict(sorted((layer, t) for (layer, rest), t in named if layer >= 0 and rest == suffix))


def _unquantized(info: GGUFTensorInfo, what: str) -> None:
    if info.ggml_type not in UNQUANTIZED_TYPES:
        _refuse(
            f"{what} requires unquantized tensors; {info.name!r} is {info.type_name!r}.",
            tensor=info.name,
        )


def _usage(imatrix: GGUFHeader | None, tensor: str, size: int) -> Any:
    import numpy as np

    info = imatrix.tensor_map.get(f"{tensor}.in_sum2") if imatrix else None
    if info is None:
        return None
    values = as_floats(imatrix.array(info)).astype(np.float64).ravel()
    return values if values.size == size else None


def _rank(
    layers: Mapping[int, GGUFTensorInfo],
    axes: int,
    what: str,
    scores: Callable[[GGUFTensorInfo], Any],
) -> Kept:
    ranks: Kept = {}
    for layer, info in layers.items():
        _unquantized(info, what)
        if len(info.dims) != axes:
            _refuse(f"Expected {axes}D {info.name!r}, got {info.dims}.")
        ranks[layer] = (-scores(info)).argsort(kind="stable").tolist()
    return ranks


def rank_moe_experts(hdr: GGUFHeader, imatrix: GGUFHeader | None = None) -> Kept:
    """Experts by the energy of what they write, weighted by their inputs when those were measured."""
    import numpy as np

    def scores(info: GGUFTensorInfo) -> Any:
        width, _, experts = info.dims
        used = _usage(imatrix, info.name, experts * width)
        out = np.empty(experts)
        for expert, stored in enumerate(hdr.array(info)):
            vals = as_floats(stored)
            energy = np.einsum("ij,ij->j", vals, vals, dtype=np.float64)
            out[expert] = (
                energy.sum()
                if used is None
                else energy @ used[expert * width : (expert + 1) * width]
            )
        return out

    return _rank(_find_layers(hdr, "ffn_down_exps.weight"), 3, "MoE expert ranking", scores)


def rank_mlp_neurons_wanda(hdr: GGUFHeader, imatrix: GGUFHeader | None = None) -> Kept:
    """Neurons by Wanda's score: total weight size times the norm of the inputs."""
    import numpy as np

    def scores(info: GGUFTensorInfo) -> Any:
        size = np.abs(as_floats(hdr.array(info))).sum(axis=0, dtype=np.float64)
        used = _usage(imatrix, info.name, size.size)
        return size if used is None else size * np.sqrt(np.maximum(used, 0.0))

    return _rank(_find_layers(hdr, "ffn_down.weight"), 2, "Wanda MLP ranking", scores)


def _finish_cut(
    hdr: GGUFHeader,
    dst_gguf: str | Path,
    kv: Mapping[str, Any],
    keep: Mapping[str, Any],
    imatrix: GGUFHeader | None,
    imatrix_dst: str | Path | None,
    kept: Kept,
    experts: bool,
    **extra: Any,
) -> PruneResult:
    dst = rewrite_gguf(hdr, dst_gguf, kv=kv, keep=keep)
    im_out = None
    if imatrix and imatrix_dst:
        im_keep = {}
        for info in imatrix.tensors:
            layer, rest = _in_layer(info.name)
            weight, _, stat = rest.rpartition(".")
            if layer not in kept:
                continue
            _unquantized(info, "imatrix subsetting")
            if experts and weight.endswith("_exps.weight") and len(info.dims) == 2:
                im_keep[info.name] = {1: kept[layer]}
            if not experts and weight == "ffn_down.weight" and stat != "counts":
                im_keep[info.name] = {0: kept[layer]}
        im_out = rewrite_gguf(imatrix, imatrix_dst, keep=im_keep)
    return PruneResult(dst, hdr.path.stat().st_size, dst.stat().st_size, im_out, **extra)


def prune_moe_experts(
    src_gguf: str | Path,
    dst_gguf: str | Path,
    *,
    keep_experts: int,
    imatrix_src: str | Path | None = None,
    imatrix_dst: str | Path | None = None,
) -> PruneResult:
    """Keep the ``keep_experts`` most important experts of each layer."""
    hdr = read_gguf_header(src_gguf)
    imatrix = read_gguf_header(imatrix_src) if imatrix_src else None
    layers = _find_layers(hdr, "ffn_down_exps.weight")
    if not layers:
        _refuse(f"{hdr.path} is dense (no ffn_down_exps.weight).")
    arch = str(kv_get(hdr, "general.architecture", ""))
    total = int(kv_get(hdr, f"{arch}.expert_count", next(iter(layers.values())).dims[-1]))
    used = int(kv_get(hdr, f"{arch}.expert_used_count", 1))
    if not used <= keep_experts <= total:
        _refuse(f"keep_experts={keep_experts} must be in [{used}, {total}].")
    kept = {k: sorted(r[:keep_experts]) for k, r in rank_moe_experts(hdr, imatrix).items()}
    keep = {}
    for info in hdr.tensors:
        layer, rest = _in_layer(info.name)
        if layer in kept and rest in _EXPERT_AXES:
            _unquantized(info, "MoE expert pruning")
            if len(info.dims) != _EXPERT_AXES[rest]:
                _refuse(f"Expected {_EXPERT_AXES[rest]}D tensor {info.name!r}, got {info.dims}.")
            keep[info.name] = {len(info.dims) - 1: kept[layer]}
    kv = {f"{arch}.expert_count": (GGUF_VALUE_UNSIGNED_32, keep_experts)}
    counts = dict.fromkeys(kept, keep_experts)
    return _finish_cut(
        hdr,
        dst_gguf,
        kv,
        keep,
        imatrix,
        imatrix_dst,
        kept,
        True,
        original_expert_count=total,
        kept_expert_counts=counts,
    )


def slice_mlp_widths(
    src_gguf: str | Path,
    dst_gguf: str | Path,
    *,
    widths: Mapping[int, int | Sequence[int]],
    imatrix_src: str | Path | None = None,
    imatrix_dst: str | Path | None = None,
    allow_custom_runtime: bool = False,
) -> PruneResult:
    """Narrow each listed layer's MLP to a number of neurons, or to the neurons listed."""
    hdr = read_gguf_header(src_gguf)
    imatrix = read_gguf_header(imatrix_src) if imatrix_src else None
    arch = str(kv_get(hdr, "general.architecture", ""))
    if arch not in STOCK_ARRAY_FFN_ARCHS and not allow_custom_runtime:
        _refuse(
            f"Architecture {arch!r} lacks stock array feed_forward_length support.",
            architecture=arch,
        )
    downs = _find_layers(hdr, "ffn_down.weight")
    if not downs:
        _refuse(f"{hdr.path} has no sliceable dense ffn_down.weight tensors.")
    uncut = r"blk\.(\d+)\.(ffn_gate_up.*|ffn_(gate|up)\.bias|ffn_down_exps\.weight)"
    fixed = {int(m[1]) for m in (re.fullmatch(uncut, t.name) for t in hdr.tensors) if m}
    for layer in widths:
        if layer in fixed or layer not in downs:
            _refuse(f"Layer {layer} cannot be MLP-sliced.")
    ranks = (
        rank_mlp_neurons_wanda(hdr, imatrix)
        if any(isinstance(w, int) for w in widths.values())
        else {}
    )
    kept: Kept = {}
    for layer, width in widths.items():
        full = downs[layer].dims[0]
        if isinstance(width, int):
            if not 1 <= width <= full:
                _refuse(f"Target width {width} outside [1, {full}] for layer {layer}.")
            kept[layer] = sorted(ranks[layer][:width])
        else:
            kept[layer] = [int(i) for i in width]
            if len({*kept[layer]} & {*range(full)}) != max(len(width), 1):
                _refuse(f"Invalid neuron layer {layer} indices.")
    keep = {}
    axes = {"ffn_gate.weight": 1, "ffn_up.weight": 1, "ffn_down.weight": 0}
    for info in hdr.tensors:
        layer, rest = _in_layer(info.name)
        if layer in kept and rest in axes:
            _unquantized(info, "MLP width slicing")
            keep[info.name] = {axes[rest]: kept[layer]}
    stated = kv_get(hdr, f"{arch}.feed_forward_length", 0)
    layers = int(kv_get(hdr, f"{arch}.block_count", max(downs) + 1))
    layer_widths = (
        [*stated, *[0] * layers][:layers] if isinstance(stated, list) else [stated] * layers
    )
    for layer, info in downs.items():
        layer_widths[layer] = len(kept[layer]) if layer in kept else info.dims[0]
    kv = {f"{arch}.feed_forward_length": (GGUF_VALUE_ARRAY, (GGUF_VALUE_UNSIGNED_32, layer_widths))}
    return _finish_cut(
        hdr, dst_gguf, kv, keep, imatrix, imatrix_dst, kept, False, layer_widths=tuple(layer_widths)
    )
