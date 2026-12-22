"""Model-agnostic discovery of residual-writing linear projections for directional surgery.

Rides :func:`actuator.adapters.trl.fastpath.compile._find_layer_lists` so text decoder stacks
are discovered structurally across dense, MoE, hybrid linear-attention, and multimodal text
backbones with zero per-family name whitelists. Refuses pre-quantized 4-bit/8-bit or MLX
quantized checkpoints loudly before modifying any weights.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import random
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from actuator.errors import ActuatorRefusal

__all__ = [
    "SurgeryTarget",
    "check_not_quantized",
    "discover_attention_projections",
    "discover_decoder_layers",
    "discover_surgery_targets",
    "infer_hidden_size",
    "input_device",
    "load_surgery_model",
    "resolve_dtype",
]

ComponentKind = Literal["attn", "mlp"]

_ATTN_SEGMENTS = frozenset(
    {
        "attn",
        "attention",
        "self_attn",
        "self_attention",
        "linear_attn",
        "mixer",
        "mha",
        "gqa",
        "ssm",
    }
)
_MLP_SEGMENTS = frozenset(
    {
        "mlp",
        "feed_forward",
        "feedforward",
        "ffn",
        "moe",
        "experts",
        "shared_expert",
        "shared_experts",
        "block_sparse_moe",
        "sparse_moe",
    }
)
_ATTN_INPUT_ROLES = frozenset(
    {
        "q_proj",
        "k_proj",
        "v_proj",
        "qkv_proj",
        "qkv",
        "c_attn",
        "query",
        "key",
        "value",
        "query_key_value",
        "wq",
        "wk",
        "wv",
        "wqkv",
        "w_q",
        "w_k",
        "w_v",
        "in_proj",
        "in_proj_qkv",
        "in_proj_qkvz",
        "in_proj_z",
        "in_proj_a",
        "in_proj_b",
        "in_proj_ba",
        "q_a_proj",
        "q_b_proj",
        "kv_a_proj",
        "kv_a_proj_with_mqa",
        "kv_b_proj",
        "x_proj",
        "dt_proj",
        "a_proj",
        "b_proj",
        "g_proj",
    }
)
_MLP_INPUT_ROLES = frozenset(
    {
        "gate_proj",
        "up_proj",
        "gate_up_proj",
        "fc1",
        "c_fc",
        "dense_h_to_4h",
        "w1",
        "w3",
        "wi",
        "wi_0",
        "wi_1",
        "lin1",
        "in_proj",
        "linear_fc1",
    }
)
_ROUTER_ROLES = frozenset({"router", "gate", "shared_expert_gate", "top_k_router", "moe_gate"})
_ATTN_GATE_ROLES = frozenset(
    {
        "gate_proj",
        "gate_attn",
        "g_proj",
        "in_proj_z",
        "in_proj_a",
        "in_proj_b",
        "in_proj_ba",
        "dt_proj",
        "a_proj",
        "b_proj",
    }
)
_NON_DECODER_SEGMENTS = frozenset(
    {
        "vision",
        "visual",
        "vision_tower",
        "vision_model",
        "vision_encoder",
        "audio",
        "audio_tower",
        "audio_model",
        "mm_projector",
        "multi_modal_projector",
        "embed_tokens",
        "lm_head",
        "mtp",
        "draft",
    }
)
_ATTN_OUTPUT_HINTS = frozenset(
    {"o_proj", "out_proj", "c_proj", "dense", "wo", "w_o", "proj", "output_proj"}
)
_MLP_OUTPUT_HINTS = frozenset(
    {
        "down_proj",
        "c_proj",
        "fc2",
        "dense_4h_to_h",
        "w2",
        "wo",
        "lin2",
        "out_proj",
        "linear_fc2",
        "proj",
    }
)
_QUANTIZED_CLASS_FRAGMENTS = (
    "Linear4bit",
    "Linear8bitLt",
    "QuantLinear",
    "HQQLinear",
    "QuantizedLinear",
    "AWQ",
    "GPTQ",
    "FP8Linear",
    "EetqLinear",
    "AqlmLinear",
    "PackedMxfp4",
)
_QUANTIZED_METHODS = frozenset(
    {
        "bitsandbytes",
        "gptq",
        "awq",
        "aqlm",
        "eetq",
        "hqq",
        "fp8",
        "fbgemm_fp8",
        "mxfp4",
        "compressed-tensors",
        "torchao",
        "mlx",
        "quanto",
    }
)
_LOGIT_SCALE_ATTRS = ("logit_scale", "logits_scaling", "output_multiplier")


@dataclass(frozen=True)
class SurgeryTarget:
    """One residual-writing linear projection inside a text decoder layer."""

    layer_idx: int
    qualified_name: str
    module: Any
    component: ComponentKind
    shape: tuple[int, int]
    transposed: bool = False


def _validate_options(
    fn_name: str,
    options: Mapping[str, Any],
    defaults: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate ``**options`` against ``defaults``, raising ``TypeError`` on unknown kwargs."""
    for key in options:
        if key not in defaults:
            raise TypeError(f"{fn_name}() got an unexpected keyword argument {key!r}")
    return {**defaults, **options}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _detach_model_hooks(model: Any) -> None:
    """Detach accelerate hooks (when present) so model submodules have no hook cycles."""
    if model is None:
        return
    with contextlib.suppress(ImportError, AttributeError, RuntimeError):
        from accelerate.hooks import remove_hook_from_module

        remove_hook_from_module(model, recurse=True)


def _release_gpu_memory() -> None:
    """Collect cyclic references and release cached GPU memory without importing torch."""
    gc.collect()
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    if torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()
        if hasattr(torch_mod.cuda, "ipc_collect"):
            torch_mod.cuda.ipc_collect()
    elif hasattr(torch_mod, "mps") and hasattr(torch_mod.mps, "empty_cache"):
        torch_mod.mps.empty_cache()


@contextlib.contextmanager
def _tokenizer_padding(
    tokenizer: Any,
    *,
    side: Literal["left", "right"] = "right",
    model: Any = None,
) -> Iterator[None]:
    """Temporarily set tokenizer padding side/pad_token (and eval mode on ``model``)."""
    orig_side = getattr(tokenizer, "padding_side", "right")
    orig_pad_tok = getattr(tokenizer, "pad_token", None)
    orig_pad_id = getattr(tokenizer, "pad_token_id", None)
    if orig_pad_id is None:
        if getattr(tokenizer, "eos_token", None) is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif getattr(tokenizer, "unk_token", None) is not None:
            tokenizer.pad_token = tokenizer.unk_token
    tokenizer.padding_side = side
    was_training = bool(getattr(model, "training", False)) if model is not None else False
    if model is not None:
        model.eval()
    try:
        yield
    finally:
        tokenizer.padding_side = orig_side
        if orig_pad_tok is None and orig_pad_id is None:
            tokenizer.pad_token = None
        if model is not None and was_training:
            model.train()


def _next_pool_indices(
    rng: random.Random,
    pool: list[int],
    source: Sequence[int],
    count: int,
) -> list[int]:
    """Draw ``count`` indices without replacement per shuffled epoch from ``source``."""
    picked: list[int] = []
    while len(picked) < count:
        if not pool:
            fresh = list(source)
            rng.shuffle(fresh)
            pool.extend(fresh)
        picked.append(pool.pop())
    return picked


def _has_real_forward(mod: Any) -> bool:
    import torch.nn as nn

    return isinstance(mod, nn.Module) and type(mod).forward is not nn.Module.forward


def _output_head(model: Any) -> Any:
    head = getattr(model, "lm_head", None)
    if head is not None:
        return head
    getter = getattr(model, "get_output_embeddings", None)
    if callable(getter):
        return getter()
    inner = getattr(model, "language_model", None)
    return getattr(inner, "lm_head", None) if inner is not None else None


def _resolve_backbone_and_head(model: Any) -> tuple[Any | None, Any | None]:
    """Locate ``(text_backbone, lm_head)`` generically across causal LMs and VLMs."""
    head = _output_head(model)
    if head is None or not callable(head):
        return None, None
    inner_m = getattr(model, "model", None)
    candidates = (
        getattr(inner_m, "language_model", None) if inner_m is not None else None,
        getattr(model, "language_model", None),
        inner_m,
        getattr(model, "base_model", None),
    )
    for cand in candidates:
        if cand is not None and cand is not model and _has_real_forward(cand):
            if cand is getattr(model, "language_model", None):
                nested = getattr(cand, "model", None)
                if nested is not None and _has_real_forward(nested):
                    return nested, head
            return cand, head
    return None, None


def _softcap_of(model: Any) -> float:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return 0.0
    text = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    cap = getattr(text, "final_logit_softcapping", None)
    return float(cap) if isinstance(cap, (int, float)) and cap > 0 else 0.0


def _has_non_unit_logit_scale(model: Any) -> bool:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return False
    text = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    for attr in _LOGIT_SCALE_ATTRS:
        val = getattr(text, attr, None)
        if not isinstance(val, bool) and isinstance(val, (int, float)) and float(val) != 1.0:
            return True
    return False


def _can_use_logitless_kl(model: Any) -> tuple[bool, Any | None, Any | None, float]:
    """Return ``(eligible, backbone, lm_head_weight, softcap)`` for chunked logitless KL."""
    backbone, head = _resolve_backbone_and_head(model)
    if backbone is None or head is None:
        return False, None, None, 0.0
    weight = getattr(head, "weight", None)
    if (
        weight is None
        or getattr(weight, "ndim", 0) != 2
        or getattr(head, "bias", None) is not None
        or _has_non_unit_logit_scale(model)
    ):
        return False, None, None, 0.0
    return True, backbone, weight, _softcap_of(model)


def _quantized_refusal(detail: str, *, model_id: str | None = None) -> ActuatorRefusal:
    subject = model_id or "this model"
    return ActuatorRefusal(
        f"Directional surgery cannot orthogonalize pre-quantized weights in place on {subject} "
        f"({detail}). Load a full-precision checkpoint with --dtype bfloat16 (or float16), or "
        f"merge and dequantize the checkpoint before running surgery. Nothing was modified.",
        code="model_unsupported",
        facts={"cause": "quantized_checkpoint", "detail": detail, "model": model_id},
        remedies=({"set": {"dtype": "bfloat16"}},),
    )


def _check_config_dict_not_quantized(
    config_data: Mapping[str, Any], *, model_id: str | None = None
) -> None:
    qcfg = config_data.get("quantization_config")
    if isinstance(qcfg, Mapping) and qcfg:
        if qcfg.get("load_in_4bit") or qcfg.get("load_in_8bit"):
            bits = "4-bit" if qcfg.get("load_in_4bit") else "8-bit"
            raise _quantized_refusal(f"quantization_config declares {bits}", model_id=model_id)
        method = str(qcfg.get("quant_method") or "").strip().lower()
        if method in _QUANTIZED_METHODS or qcfg.get("bits") in (2, 3, 4, 6, 8):
            desc = method or f"{qcfg.get('bits')}-bit"
            raise _quantized_refusal(f"quantization_config uses {desc}", model_id=model_id)

    mlx_q = config_data.get("quantization")
    if isinstance(mlx_q, Mapping) and ("bits" in mlx_q or "group_size" in mlx_q):
        raise _quantized_refusal(
            f"MLX quantized checkpoint ({mlx_q.get('bits', 'quantized')}-bit)", model_id=model_id
        )


def check_not_quantized(model_or_source: Any, *, model_id: str | None = None) -> None:
    """Refuse pre-quantized 4-bit/8-bit or MLX quantized checkpoints loudly."""
    if isinstance(model_or_source, (str, Path)):
        path = Path(str(model_or_source)).expanduser()
        cfg_file = path / "config.json" if path.is_dir() else None
        if cfg_file is not None and cfg_file.is_file():
            try:
                data = json.loads(cfg_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return
            if isinstance(data, Mapping):
                _check_config_dict_not_quantized(data, model_id=model_id or str(model_or_source))
        return
    if isinstance(model_or_source, Mapping):
        _check_config_dict_not_quantized(model_or_source, model_id=model_id)
        return
    if getattr(model_or_source, "is_loaded_in_4bit", False):
        raise _quantized_refusal("model is loaded in 4-bit quantization", model_id=model_id)
    if getattr(model_or_source, "is_loaded_in_8bit", False):
        raise _quantized_refusal("model is loaded in 8-bit quantization", model_id=model_id)
    if getattr(model_or_source, "hf_quantizer", None) is not None:
        raise _quantized_refusal(
            f"active hf_quantizer ({type(model_or_source.hf_quantizer).__name__})",
            model_id=model_id,
        )

    cfg = getattr(model_or_source, "config", model_or_source)
    if hasattr(cfg, "to_dict"):
        try:
            cfg_dict = cfg.to_dict()
        except (TypeError, ValueError, AttributeError, RuntimeError):
            cfg_dict = None
        if isinstance(cfg_dict, Mapping):
            _check_config_dict_not_quantized(cfg_dict, model_id=model_id)
    elif hasattr(cfg, "quantization_config") and getattr(cfg, "quantization_config", None):
        qobj = cfg.quantization_config
        qdict = qobj.to_dict() if hasattr(qobj, "to_dict") else qobj
        if isinstance(qdict, Mapping):
            _check_config_dict_not_quantized({"quantization_config": qdict}, model_id=model_id)

    if hasattr(model_or_source, "named_modules"):
        _check_live_modules_not_quantized(model_or_source, model_id=model_id)


def _check_live_modules_not_quantized(model: Any, *, model_id: str | None = None) -> None:
    import torch

    float_dtypes = {torch.float16, torch.bfloat16, torch.float32, torch.float64}
    for name, module in model.named_modules():
        cls_name = type(module).__name__
        if any(fragment in cls_name for fragment in _QUANTIZED_CLASS_FRAGMENTS):
            raise _quantized_refusal(
                f"module {name or cls_name!r} uses quantized layer {cls_name}", model_id=model_id
            )
        weight = getattr(module, "weight", None)
        if weight is None:
            continue
        w_cls = type(weight).__name__
        if any(tag in w_cls for tag in ("Params4bit", "Int8Params", "PackedMxfp4")):
            raise _quantized_refusal(
                f"module {name!r} stores quantized parameter {w_cls}", model_id=model_id
            )
        if getattr(weight, "quant_state", None) is not None:
            raise _quantized_refusal(
                f"module {name!r} holds quantized weight state", model_id=model_id
            )
        w_dtype = getattr(weight, "dtype", None)
        if w_dtype is not None and w_dtype not in float_dtypes and getattr(weight, "ndim", 0) >= 2:
            raise _quantized_refusal(
                f"module {name!r} weight has non-floating dtype {w_dtype}", model_id=model_id
            )


def discover_decoder_layers(model: Any) -> list[tuple[int, str, Any]]:
    """Return ordered ``(layer_idx, qualified_name, module)`` entries for text decoder layers."""
    from actuator.adapters.trl.fastpath.compile import _find_layer_lists

    layer_lists = _find_layer_lists(model)
    if not layer_lists:
        raise ActuatorRefusal(
            "Could not discover a text decoder layer stack on this model for directional surgery. "
            "Provide a standard causal language model or VLM with a text decoder stack.",
            code="model_unsupported",
            facts={"cause": "no_decoder_layers"},
        )
    id_to_name = {id(mod): name for name, mod in model.named_modules()}
    ordered: list[tuple[int, str, Any]] = []
    idx = 0
    for stack in layer_lists:
        stack_name = id_to_name.get(id(stack), "")
        for pos, layer in enumerate(stack):
            qname = id_to_name.get(id(layer)) or (f"{stack_name}.{pos}" if stack_name else str(pos))
            ordered.append((idx, qname, layer))
            idx += 1
    return ordered


def infer_hidden_size(model: Any, layers: Sequence[Any] | None = None) -> int:
    """Infer text decoder hidden dimension generically from config, embeddings, or layer norms."""
    cfg = getattr(model, "config", None)
    if cfg is not None:
        text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
        for attr in ("hidden_size", "n_embd", "d_model", "dim"):
            val = getattr(text_cfg, attr, None)
            if isinstance(val, int) and val > 0:
                return val
    if hasattr(model, "get_input_embeddings"):
        emb = model.get_input_embeddings()
        weight = getattr(emb, "weight", None)
        if weight is not None and getattr(weight, "ndim", 0) == 2:
            return int(weight.shape[-1])
    if layers:
        for mod in layers[0].modules():
            weight = getattr(mod, "weight", None)
            if (
                "norm" in type(mod).__name__.lower()
                and weight is not None
                and getattr(weight, "ndim", 0) == 1
            ):
                return int(weight.shape[0])
    raise ActuatorRefusal(
        "Could not determine hidden_size from this model's config, embeddings, or norms.",
        code="model_unsupported",
        facts={"cause": "unknown_hidden_size"},
    )


def _num_experts(model: Any) -> int | None:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    for attr in ("num_local_experts", "num_experts", "n_routed_experts"):
        val = getattr(text_cfg, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    return None


def _linear_geometry(module: Any) -> tuple[int, int, bool] | None:
    """Return ``(out_features, in_features, transposed)`` for linear-like leaf modules."""
    from torch import nn

    weight = getattr(module, "weight", None)
    if weight is None or getattr(weight, "ndim", 0) != 2:
        return None
    if isinstance(module, nn.Linear):
        return int(weight.shape[0]), int(weight.shape[1]), False
    if type(module).__name__ == "Conv1D" and hasattr(module, "nf"):
        out_f = int(module.nf)
        in_f = int(weight.shape[0])
        return (out_f, in_f, True) if int(weight.shape[1]) == out_f else None
    if isinstance(module, nn.Embedding) or hasattr(module, "lora_A"):
        return None
    in_f = getattr(module, "in_features", None)
    out_f = getattr(module, "out_features", None)
    if isinstance(in_f, int) and isinstance(out_f, int) and in_f > 0 and out_f > 0:
        if tuple(weight.shape) == (out_f, in_f):
            return out_f, in_f, False
        if tuple(weight.shape) == (in_f, out_f):
            return out_f, in_f, True
    return None


def _classify_component(rel_path: str) -> ComponentKind | None:
    parts = [p.lower() for p in rel_path.split(".") if p]
    for part in parts[:-1]:
        if part in _MLP_SEGMENTS or "mlp" in part or "ffn" in part or "expert" in part:
            return "mlp"
        if part in _ATTN_SEGMENTS or "attn" in part or "attention" in part:
            return "attn"
    leaf = parts[-1] if parts else ""
    if leaf in _MLP_OUTPUT_HINTS and leaf not in _ATTN_OUTPUT_HINTS:
        return "mlp"
    if leaf in _ATTN_OUTPUT_HINTS and leaf not in _MLP_OUTPUT_HINTS:
        return "attn"
    return None


def _is_excluded_role(
    rel_path: str, component: ComponentKind, num_experts: int | None, out_f: int
) -> bool:
    parts = [p.lower() for p in rel_path.split(".") if p]
    leaf = parts[-1] if parts else ""
    if "lora_a" in parts or "lora_b" in parts or leaf in _ROUTER_ROLES or "router" in parts:
        return True
    if num_experts is not None and out_f == num_experts and ("gate" in leaf or "route" in leaf):
        return True
    if component == "attn" and (leaf in _ATTN_INPUT_ROLES or leaf.startswith("in_proj")):
        return True
    return bool(component == "mlp" and leaf in _MLP_INPUT_ROLES)


def discover_surgery_targets(
    model: Any,
    *,
    layer_indices: Sequence[int] | None = None,
    components: Sequence[ComponentKind] = ("attn", "mlp"),
) -> list[SurgeryTarget]:
    """Discover residual-writing linear projections structurally across decoder layers."""
    check_not_quantized(model)
    wanted_components = set(components)
    unknown = wanted_components - {"attn", "mlp"}
    if unknown:
        raise ValueError(f"unknown surgery components: {sorted(unknown)}")

    layers = discover_decoder_layers(model)
    hidden_size = infer_hidden_size(model, [mod for _, _, mod in layers])
    n_experts = _num_experts(model)
    wanted_layers = None if layer_indices is None else {int(i) for i in layer_indices}

    targets: list[SurgeryTarget] = []
    for layer_idx, layer_prefix, layer_mod in layers:
        if wanted_layers is not None and layer_idx not in wanted_layers:
            continue
        per_parent: dict[
            tuple[ComponentKind, str], list[tuple[str, Any, tuple[int, int], bool]]
        ] = {}
        for rel_name, mod in layer_mod.named_modules():
            if not rel_name:
                continue
            geom = _linear_geometry(mod)
            if geom is None:
                continue
            out_f, in_f, transposed = geom
            if out_f != hidden_size:
                continue
            comp = _classify_component(rel_name)
            if (
                comp is None
                or comp not in wanted_components
                or _is_excluded_role(rel_name, comp, n_experts, out_f)
            ):
                continue
            parent_rel = rel_name.rsplit(".", 1)[0] if "." in rel_name else ""
            full_name = f"{layer_prefix}.{rel_name}" if layer_prefix else rel_name
            per_parent.setdefault((comp, parent_rel), []).append(
                (full_name, mod, (out_f, in_f), transposed)
            )

        for (comp, _parent_rel), candidates in per_parent.items():
            if len(candidates) == 1:
                chosen = candidates
            else:
                hints = _ATTN_OUTPUT_HINTS if comp == "attn" else _MLP_OUTPUT_HINTS
                chosen = [c for c in candidates if c[0].rsplit(".", 1)[-1].lower() in hints] or [
                    candidates[-1]
                ]
            for full_name, mod, shape, transposed in chosen:
                targets.append(SurgeryTarget(layer_idx, full_name, mod, comp, shape, transposed))

    if not targets:
        raise ActuatorRefusal(
            "No residual-writing linear projections matching hidden_size were discovered in "
            "this model's decoder layers.",
            code="model_unsupported",
            facts={"cause": "no_surgery_targets", "hidden_size": hidden_size},
        )
    return targets


def discover_attention_projections(
    model: Any,
    *,
    layer_indices: Sequence[int] | None = None,
    exclude_gate: bool = True,
) -> list[SurgeryTarget]:
    """Discover floating-point decoder attention linear projections structurally."""
    import torch
    from torch import nn

    check_not_quantized(model)
    layers = discover_decoder_layers(model)
    n_experts = _num_experts(model)
    wanted_layers = None if layer_indices is None else {int(i) for i in layer_indices}
    float_dtypes = (torch.bfloat16, torch.float16, torch.float32)

    targets: list[SurgeryTarget] = []
    for layer_idx, layer_prefix, layer_mod in layers:
        if wanted_layers is not None and layer_idx not in wanted_layers:
            continue
        for rel_name, mod in layer_mod.named_modules():
            if not rel_name or not isinstance(mod, nn.Linear) or hasattr(mod, "lora_A"):
                continue
            weight = getattr(mod, "weight", None)
            if (
                weight is None
                or getattr(weight, "ndim", 0) != 2
                or weight.dtype not in float_dtypes
            ):
                continue
            parts = [p.lower() for p in rel_name.split(".") if p]
            if not parts:
                continue
            leaf = parts[-1]
            if any(
                seg in _MLP_SEGMENTS
                or seg in _NON_DECODER_SEGMENTS
                or seg in ("lora_a", "lora_b")
                or "mlp" in seg
                or "ffn" in seg
                or "expert" in seg
                or "router" in seg
                for seg in parts
            ):
                continue
            if _classify_component(rel_name) != "attn" or leaf in _ROUTER_ROLES:
                continue
            out_f = int(weight.shape[0])
            in_f = int(weight.shape[1])
            if n_experts is not None and out_f == n_experts and ("gate" in leaf or "route" in leaf):
                continue
            if exclude_gate and any(seg in _ATTN_GATE_ROLES for seg in parts):
                continue
            full_name = f"{layer_prefix}.{rel_name}" if layer_prefix else rel_name
            targets.append(SurgeryTarget(layer_idx, full_name, mod, "attn", (out_f, in_f), False))

    if not targets:
        raise ActuatorRefusal(
            "No floating-point decoder attention nn.Linear projections were discovered in this "
            "model. Ensure the checkpoint is a 16-bit/32-bit causal language model with standard "
            "attention layers.",
            code="model_unsupported",
            facts={"cause": "no_attention_targets"},
        )
    return targets


def input_device(model: Any) -> Any:
    """Return the torch device holding the model's input embeddings (safe under device_map)."""
    emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if emb is not None and getattr(emb, "weight", None) is not None:
        return emb.weight.device
    for param in model.parameters():
        return param.device
    return "cpu"


def resolve_dtype(dtype: str | Any = None, *, device: str | None = None) -> Any:
    """Resolve a torch floating dtype suitable for full-precision directional surgery."""
    import torch

    if dtype is not None and not isinstance(dtype, str):
        return dtype
    if dtype:
        mapping = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }
        normalized = str(dtype).strip().lower()
        if normalized not in mapping:
            raise ActuatorRefusal(
                f"Unsupported surgery dtype {dtype!r}; choose bfloat16, float16, or float32."
            )
        return mapping[normalized]
    dev = device or (
        "cuda"
        if torch.cuda.is_available()
        else (
            "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"
        )
    )
    if dev.startswith("cuda"):
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def load_surgery_model(
    model_id_or_path: str | Path,
    *,
    dtype: str | None = None,
    device: str | None = None,
    trust_remote_code: bool = False,
) -> tuple[Any, Any, str]:
    """Load a full-precision model and tokenizer for directional surgery."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from actuator.adapters.loading import loaders
    from actuator.recipes.schema import hub_source

    model_str = str(model_id_or_path)
    check_not_quantized(model_str, model_id=model_str)
    source, revision = hub_source(model_str)
    shared: dict[str, Any] = {"trust_remote_code": trust_remote_code} if trust_remote_code else {}
    config = AutoConfig.from_pretrained(source, revision=revision, **shared)
    check_not_quantized(config, model_id=model_str)

    resolved_device = device or (
        "cuda"
        if torch.cuda.is_available()
        else (
            "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"
        )
    )
    torch_dtype = resolve_dtype(dtype, device=resolved_device)
    model_cls, tok_cls = loaders(None, config)
    tokenizer = (tok_cls or AutoTokenizer).from_pretrained(source, revision=revision, **shared)
    load_kwargs: dict[str, Any] = {"revision": revision, "dtype": torch_dtype, **shared}
    if resolved_device.startswith("cuda"):
        load_kwargs["device_map"] = "auto"

    model = (model_cls or AutoModelForCausalLM).from_pretrained(source, **load_kwargs)
    if not resolved_device.startswith("cuda"):
        model = model.to(resolved_device)
    model.eval()
    check_not_quantized(model, model_id=model_str)
    return model, tokenizer, model_str
