"""Finding the weights directional surgery edits, and loading a model it can edit."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from actuator.errors import ActuatorRefusal
from actuator.modeling.probes import discover_decoder_layers
from actuator.recipes.traits import _read_json_dict

# Which half of a decoder layer a module path belongs to, by its first telling segment.
_MLP_PATH = re.compile(r"mlp|ffn|expert|moe|feed_?forward")
_ATTN_PATH = re.compile(r"attn|attention|mixer|mha|gqa|ssm")
# Projections that read the residual stream, write it, or only gate it, by their own name.
_ATTN_INPUT = re.compile(
    r"([qkv]|qkv|[qk]v?_[ab]|[abgx]|dt)_proj(_with_mqa)?|qkv|c_attn|query|key|value"
    r"|query_key_value|w_?(q|k|v|qkv)|in_proj\w*"
)
_MLP_INPUT = re.compile(
    r"(gate|up|gate_up|in)_proj|(linear_)?fc1|c_fc|dense_h_to_4h|w[13i]|wi_[01]|lin1"
)
_ATTN_OUTPUT = re.compile(r"((o|c|out|output)_)?proj|dense|w_?o")
_MLP_OUTPUT = re.compile(r"((down|c|out)_)?proj|(linear_)?fc2|dense_4h_to_h|w[2o]|lin2")
_ATTN_GATE = re.compile(r"(gate|g|dt|a|b)_proj|gate_attn|in_proj_(z|a|b|ba)")
_ROUTER = re.compile(r"router|gate|shared_expert_gate|top_k_router|moe_gate")


@dataclass(frozen=True)
class SurgeryTarget:
    layer_idx: int
    qualified_name: str
    module: Any
    component: Literal["attn", "mlp"]
    transposed: bool = False


def _quantized(detail: str, model: str) -> ActuatorRefusal:
    return ActuatorRefusal(
        f"Directional surgery cannot run on pre-quantized weights on {model} ({detail}). "
        "Use a full-precision checkpoint.",
        code="model_unsupported",
        facts={"cause": "quantized_checkpoint", "detail": detail, "model": model},
        remedies=({"set": {"dtype": "bfloat16"}},),
    )


def _refuse_quantized_config(config: Mapping[str, Any], model: str) -> None:
    stored = config.get("quantization_config")
    if stored:
        how = stored.get("quant_method") or stored.get("bits") or "4/8-bit"
        raise _quantized(f"quantization_config ({how})", model)
    mlx = config.get("quantization")
    if isinstance(mlx, Mapping) and ("bits" in mlx or "group_size" in mlx):
        raise _quantized(f"MLX {mlx.get('bits')}-bit checkpoint", model)


def check_held(
    targets: Sequence[SurgeryTarget] | Any,
    name: str,
    *,
    cause: str = "offloaded_surgery_targets",
    hint: str = "Run where the model fits on the GPUs.",
) -> None:
    """Refuse before any work when weights surgery edits or merges wait in memory or on disk."""
    from actuator.diff.models import is_offloaded

    modules = [t.module for t in targets] if isinstance(targets, Sequence) else [targets]
    if any(is_offloaded(m) for m in modules):
        raise ActuatorRefusal(
            f"{name} does not fit the GPUs here, so layers surgery edits wait in memory or in "
            f"the model's files, where it cannot edit them. {hint} Nothing was changed.",
            code="hardware_unsupported",
            facts={"cause": cause, "model": name},
        )


def check_not_quantized(model: Any, name: str = "this model") -> None:
    """Refuse a loaded model whose weights are packed or not floating point."""
    import torch

    if getattr(model, "hf_quantizer", None) is not None:
        raise _quantized("model loaded quantized", name)
    for path, module in model.named_modules():
        weight = getattr(module, "weight", None)
        if not isinstance(weight, torch.Tensor) or weight.ndim < 2:
            continue
        if type(weight.data) is not torch.Tensor or not weight.is_floating_point():
            kind = type(weight).__name__
            raise _quantized(f"module {path!r} has quantized/non-float weight {kind}", name)


def with_surgery_model(use: Callable[[Any, Any], Any], model: str | Path) -> Any:
    """``use(model, tokenizer)`` on a full-precision copy of ``model``, freed before returning."""
    from actuator.adapters.trl.measure import _device
    from actuator.diff.models import with_model
    from actuator.recipes.schema import hub_source

    name = str(model)
    _refuse_quantized_config(_read_json_dict(Path(name).expanduser() / "config.json") or {}, name)

    import torch

    device = _device()
    dtype = torch.float32
    if device.startswith("cuda"):
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    def checked(loaded: Any, tokenizer: Any) -> Any:
        _refuse_quantized_config(loaded.config.to_dict(), name)
        check_not_quantized(loaded, name)
        return use(loaded, tokenizer)

    return with_model(checked, *hub_source(name), device, model_args={"dtype": dtype})


def _text_config(model: Any) -> Any:
    config = getattr(model, "config", None)
    return config.get_text_config() if hasattr(config, "get_text_config") else config


def infer_hidden_size(model: Any) -> int:
    size = getattr(_text_config(model), "hidden_size", None)
    if isinstance(size, int) and size > 0:
        return size
    weight = getattr(model.get_input_embeddings(), "weight", None)
    if weight is not None and weight.ndim == 2:
        return int(weight.shape[-1])
    raise ActuatorRefusal(
        "Could not determine hidden_size from model.",
        code="model_unsupported",
        facts={"cause": "unknown_hidden_size"},
    )


def _component(path: Sequence[str]) -> Literal["attn", "mlp"] | None:
    for segment in path[:-1]:
        if _MLP_PATH.search(segment):
            return "mlp"
        if _ATTN_PATH.search(segment):
            return "attn"
    is_mlp = bool(_MLP_OUTPUT.fullmatch(path[-1]))
    is_attn = bool(_ATTN_OUTPUT.fullmatch(path[-1]))
    if is_mlp == is_attn:
        return None
    return "mlp" if is_mlp else "attn"


def _layer_linears(
    model: Any, layers: Sequence[int] | None
) -> Iterator[tuple[SurgeryTarget, list[str], int]]:
    """Every attention or MLP linear map: ``(target, lower-case path in its layer, out size)``."""
    import torch

    config = _text_config(model)
    names = ("num_local_experts", "num_experts", "n_routed_experts")
    experts = next((n for n in (getattr(config, a, None) for a in names) if n), None)
    for index, prefix, layer in discover_decoder_layers(model, require=True):
        if layers is not None and index not in layers:
            continue
        for name, module in layer.named_modules():
            weight = getattr(module, "weight", None)
            out = getattr(module, "out_features", None) or getattr(module, "nf", None)
            is_map = isinstance(weight, torch.Tensor) and weight.ndim == 2 and out is not None
            path = name.lower().split(".")
            component = _component(path) if is_map else None
            routes = _ROUTER.fullmatch(path[-1]) or "router" in path
            if experts is not None and out == experts:
                routes = routes or "gate" in path[-1] or "route" in path[-1]
            if component is None or routes or hasattr(module, "lora_A"):
                continue
            # A Conv1D (GPT-2) stores [in, out].
            transposed = hasattr(module, "nf") or weight.shape[0] != out
            yield (
                SurgeryTarget(index, f"{prefix}.{name}", module, component, transposed),
                path,
                int(out),
            )


def discover_surgery_targets(
    model: Any, *, layers: Sequence[int] | None = None
) -> list[SurgeryTarget]:
    """The linear maps that write each decoder layer's attention and MLP output."""
    hidden = infer_hidden_size(model)
    by_parent: dict[tuple[int, str, str], list[tuple[SurgeryTarget, str]]] = {}
    for target, path, out in _layer_linears(model, layers):
        reads = _ATTN_INPUT if target.component == "attn" else _MLP_INPUT
        if out == hidden and not reads.fullmatch(path[-1]):
            parent = (target.layer_idx, target.component, ".".join(path[:-1]))
            by_parent.setdefault(parent, []).append((target, path[-1]))
    chosen: list[SurgeryTarget] = []
    for (_, component, _), found in by_parent.items():
        writes = _ATTN_OUTPUT if component == "attn" else _MLP_OUTPUT
        named = [target for target, leaf in found if writes.fullmatch(leaf)]
        chosen += [found[0][0]] if len(found) == 1 else named or [found[-1][0]]
    if not chosen:
        raise ActuatorRefusal(
            "No residual-writing projections matching hidden_size found.",
            code="model_unsupported",
            facts={"cause": "no_surgery_targets", "hidden_size": hidden},
        )
    return chosen


def discover_attention_projections(model: Any) -> list[SurgeryTarget]:
    """Every attention ``nn.Linear`` of the text decoder, gates left out."""
    from torch import nn

    found = [
        target
        for target, path, _ in _layer_linears(model, None)
        if target.component == "attn"
        and isinstance(target.module, nn.Linear)
        and not any(_ATTN_GATE.fullmatch(s) or _MLP_PATH.search(s) for s in path)
    ]
    if not found:
        raise ActuatorRefusal(
            "No floating-point decoder attention nn.Linear projections found.",
            code="model_unsupported",
            facts={"cause": "no_attention_targets"},
        )
    return found
