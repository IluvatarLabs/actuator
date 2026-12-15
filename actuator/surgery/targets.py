"""Model-agnostic discovery of residual-writing linear projections for directional surgery.

Rides :func:`actuator.adapters.trl.fastpath.compile._find_layer_lists` so text decoder stacks
are discovered structurally across dense, MoE, hybrid linear-attention, and multimodal text
backbones with zero per-family name whitelists. Refuses pre-quantized 4-bit/8-bit or MLX
quantized checkpoints loudly before modifying any weights.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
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
_ROUTER_ROLES = frozenset(
    {
        "router",
        "gate",
        "shared_expert_gate",
        "top_k_router",
        "moe_gate",
    }
)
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


@dataclass(frozen=True)
class SurgeryTarget:
    """One residual-writing linear projection inside a text decoder layer."""

    layer_idx: int
    qualified_name: str
    module: Any
    component: ComponentKind
    shape: tuple[int, int]
    transposed: bool = False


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
        bits = mlx_q.get("bits", "quantized")
        raise _quantized_refusal(f"MLX quantized checkpoint ({bits}-bit)", model_id=model_id)


def check_not_quantized(model_or_source: Any, *, model_id: str | None = None) -> None:
    """Refuse pre-quantized 4-bit/8-bit or MLX quantized checkpoints loudly.

    Accepts a local checkpoint path, a plain ``config.json`` dict, a Hugging Face config object,
    or a live ``nn.Module``. Never imports PyTorch unless inspecting a live module.
    """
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
        qname = type(model_or_source.hf_quantizer).__name__
        raise _quantized_refusal(f"active hf_quantizer ({qname})", model_id=model_id)

    cfg = getattr(model_or_source, "config", model_or_source)
    if hasattr(cfg, "to_dict"):
        try:
            cfg_dict = cfg.to_dict()
        except Exception:  # noqa: BLE001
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
                f"module {name or cls_name!r} uses quantized layer {cls_name}",
                model_id=model_id,
            )
        weight = getattr(module, "weight", None)
        if weight is None:
            continue
        w_cls = type(weight).__name__
        if "Params4bit" in w_cls or "Int8Params" in w_cls or "PackedMxfp4" in w_cls:
            raise _quantized_refusal(
                f"module {name!r} stores quantized parameter {w_cls}",
                model_id=model_id,
            )
        if getattr(weight, "quant_state", None) is not None:
            raise _quantized_refusal(
                f"module {name!r} holds quantized weight state",
                model_id=model_id,
            )
        w_dtype = getattr(weight, "dtype", None)
        if w_dtype is not None and w_dtype not in float_dtypes and getattr(weight, "ndim", 0) >= 2:
            raise _quantized_refusal(
                f"module {name!r} weight has non-floating dtype {w_dtype}",
                model_id=model_id,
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
            qname = id_to_name.get(id(layer))
            if not qname:
                qname = f"{stack_name}.{pos}" if stack_name else str(pos)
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
            cls_name = type(mod).__name__.lower()
            weight = getattr(mod, "weight", None)
            if "norm" in cls_name and weight is not None and getattr(weight, "ndim", 0) == 1:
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

    if isinstance(module, nn.Linear):
        weight = getattr(module, "weight", None)
        if weight is None or weight.ndim != 2:
            return None
        return int(weight.shape[0]), int(weight.shape[1]), False

    cls_name = type(module).__name__
    weight = getattr(module, "weight", None)
    if weight is None or getattr(weight, "ndim", 0) != 2:
        return None

    # Hugging Face GPT-2 / Falcon Conv1D stores weight as [in_features, out_features].
    if cls_name == "Conv1D" and hasattr(module, "nf"):
        out_f = int(module.nf)
        in_f = int(weight.shape[0])
        if int(weight.shape[1]) == out_f:
            return out_f, in_f, True

    # Generic linear-like wrappers (excluding embeddings, norms, and PEFT LoRA containers).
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


def _is_excluded_role(rel_path: str, component: ComponentKind, num_experts: int | None, out_f: int) -> bool:
    parts = [p.lower() for p in rel_path.split(".") if p]
    leaf = parts[-1] if parts else ""
    # Skip PEFT LoRA adapter leaves to avoid targeting adapter factors instead of base projections.
    if "lora_a" in parts or "lora_b" in parts:
        return True
    if leaf in _ROUTER_ROLES or "router" in parts:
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
    """Discover residual-writing linear projections structurally across decoder layers.

    Selects every linear / Conv1D projection inside attention output or MLP/expert
    down-projection paths whose output dimension matches ``hidden_size``, excluding norms,
    MoE routers, and non-residual input projections (``q/k/v/gate/up``).
    """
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

        # Group candidate residual-writing projections by their immediate parent container
        # so novel/custom modules with unknown names still pick the output projection cleanly.
        per_parent: dict[tuple[ComponentKind, str], list[tuple[str, Any, tuple[int, int], bool]]] = {}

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
            if comp is None or comp not in wanted_components:
                continue
            if _is_excluded_role(rel_name, comp, n_experts, out_f):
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
                hinted = [c for c in candidates if c[0].rsplit(".", 1)[-1].lower() in hints]
                chosen = hinted if hinted else [candidates[-1]]

            for full_name, mod, shape, transposed in chosen:
                targets.append(
                    SurgeryTarget(
                        layer_idx=layer_idx,
                        qualified_name=full_name,
                        module=mod,
                        component=comp,
                        shape=shape,
                        transposed=transposed,
                    )
                )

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
    """Discover floating-point decoder attention linear projections structurally.

    Selects every floating-point ``nn.Linear`` projection inside each text decoder layer's
    attention block (such as ``q_proj``, ``k_proj``, ``v_proj``, ``o_proj``, ``qkv_proj``,
    MLA latent projections, or hybrid linear-attention ``in_proj_qkv``/``out_proj``), strictly
    freezing MLPs, MoE experts and routers, embeddings, norms, ``lm_head``, and non-decoder
    towers. When ``exclude_gate=True`` (default), attention gating projections (``gate_proj``,
    ``g_proj``, ``gate_attn``, ``in_proj_z``, and scalar decay gates) are also kept frozen to
    preserve reasoning depth and reduce KL drift.
    """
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
            if not rel_name or not isinstance(mod, nn.Linear):
                continue
            if hasattr(mod, "lora_A"):
                continue
            weight = getattr(mod, "weight", None)
            if weight is None or getattr(weight, "ndim", 0) != 2:
                continue
            if weight.dtype not in float_dtypes:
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
            if _classify_component(rel_name) != "attn":
                continue
            if leaf in _ROUTER_ROLES:
                continue
            out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
            if n_experts is not None and out_f == n_experts and ("gate" in leaf or "route" in leaf):
                continue
            if exclude_gate and any(seg in _ATTN_GATE_ROLES for seg in parts):
                continue

            full_name = f"{layer_prefix}.{rel_name}" if layer_prefix else rel_name
            targets.append(
                SurgeryTarget(
                    layer_idx=layer_idx,
                    qualified_name=full_name,
                    module=mod,
                    component="attn",
                    shape=(out_f, in_f),
                    transposed=False,
                )
            )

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
    if emb is not None and hasattr(emb, "weight") and emb.weight is not None:
        return emb.weight.device
    for param in model.parameters():
        return param.device
    return "cpu"


def resolve_dtype(dtype: str | None = None, *, device: str | None = None) -> Any:
    """Resolve a torch floating dtype suitable for full-precision directional surgery."""
    import torch

    if dtype:
        normalized = str(dtype).strip().lower()
        mapping = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }
        if normalized not in mapping:
            raise ActuatorRefusal(
                f"Unsupported surgery dtype {dtype!r}; choose bfloat16, float16, or float32."
            )
        return mapping[normalized]

    dev = device or ("cuda" if torch.cuda.is_available() else (
        "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"
    ))
    if dev.startswith("cuda"):
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if dev == "mps":
        return torch.float32
    return torch.float32


def load_surgery_model(
    model_id_or_path: str | Path,
    *,
    dtype: str | None = None,
    device: str | None = None,
    trust_remote_code: bool = False,
) -> tuple[Any, Any, str]:
    """Load a full-precision model and tokenizer for directional surgery.

    Checks for quantized checkpoints before and after loading, refusing loudly if 4-bit/8-bit
    or MLX quantized weights are encountered.
    """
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
            "mps"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            else "cpu"
        )
    )
    torch_dtype = resolve_dtype(dtype, device=resolved_device)

    model_cls, tok_cls = loaders(None, config)
    if model_cls is None:
        model_cls = AutoModelForCausalLM
    if tok_cls is None:
        tok_cls = AutoTokenizer

    tokenizer = tok_cls.from_pretrained(source, revision=revision, **shared)
    load_kwargs: dict[str, Any] = {
        "revision": revision,
        "dtype": torch_dtype,
        **shared,
    }
    if resolved_device.startswith("cuda"):
        load_kwargs["device_map"] = "auto"

    model = model_cls.from_pretrained(source, **load_kwargs)
    if not resolved_device.startswith("cuda"):
        model = model.to(resolved_device)
    model.eval()
    check_not_quantized(model, model_id=model_str)
    return model, tokenizer, model_str
