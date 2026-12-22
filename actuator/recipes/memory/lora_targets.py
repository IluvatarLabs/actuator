"""Canonical LoRA target-module classification and MoE router/shared-backbone filtering."""

from __future__ import annotations

import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from actuator.recipes.memory.types import Settings, _Count

_PARTS = "vision|image|visual|patch|language|text"
_BLOCKS = "self_attn|attention|attn|mixer|mlp|feed_forward|ffn|dense"
_GEMMA_EXTRAS = (
    r".*?(?:\baudio_tower\.(?:.*\.)?(?:q_proj|k_proj|v_proj|relative_k_proj|pos_proj|post"
    r"|ffw_layer_1|ffw_layer_2|linear_start|linear_end|input_proj_linear|output_proj)"
    r"|\bembed_audio\.embedding_projection|\bembed_vision\.embedding_projection"
    r"|\bvision_embedder\.patch_dense|\bvision_tower\.patch_embedder\.input_proj)(?:\.linear)?"
)
MLP_NAMES = frozenset(("gate_proj", "up_proj", "down_proj", "gate_up_proj"))
_MOE_ROUTER_SEGMENTS = frozenset(("router", "moe_router", "expert_router"))
_MOE_GATE_PARENTS = frozenset(
    (
        "mlp",
        "moe",
        "moe_block",
        "moe_layer",
        "block_sparse_moe",
        "sparse_moe",
        "sparse_moe_block",
        "feed_forward",
        "ffn",
        "switch_mlp",
    )
)
_ROUTER_LEAF_WRAPPERS = frozenset(("wg", "linear", "layer", "classifier", "proj"))
_ALWAYS_EXCLUDED_SEGMENTS = frozenset(
    ("shared_expert_gate", "indexer", "qsa_indexer", "sparse_indexer", "mtp")
)
_ALWAYS_EXCLUDED_LEAVES = frozenset(("shared_expert_gate", "index_qk_proj"))
SHARED_BACKBONE_TARGET = "shared-backbone"
_ROUTED_EXPERT_SEGMENTS = frozenset(("experts", "routed_experts", "local_experts", "routed_expert"))
_SHARED_BACKBONE_EXTRA_SEGMENTS = frozenset(
    (
        "shared_expert",
        "shared_experts",
        "shared_mlp",
        "shared_ffn",
        "linear_attn",
        "deltanet",
        "delta_net",
        "gated_delta_net",
        "gated_delta",
        "ssm",
        "mamba",
        "gla",
        "rwkv",
        "retnet",
        "input_mix",
        "block_inject",
        "residual_mix",
    )
)
_SHARED_BACKBONE_LEAF_PREFIXES = ("in_proj_", "input_mix_", "block_inject_")
_SHARED_BACKBONE_EXTRA_LEAVES = frozenset(
    (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "qkv_proj",
        "out_proj",
        "in_proj",
        "key_proj",
        "value_proj",
        "query_proj",
        "input_mix",
        "block_inject",
        "residual_mix",
    )
)
_CODEC_EXCLUDED_SEGMENTS = frozenset(
    ("codec_model", "audio_tokenizer", "acoustic_tokenizer", "semantic_tokenizer")
)


def _strip_base_layer(name: str) -> list[str]:
    parts = [p for p in name.strip().lower().split(".") if p]
    return parts[:-1] if (parts and parts[-1] == "base_layer") else parts


def is_shared_backbone_targets(targets: Any) -> bool:
    """Return True when ``targets`` requests canonical ``shared-backbone`` MoE LoRA targeting."""
    return isinstance(targets, str) and targets == SHARED_BACKBONE_TARGET


def is_routed_expert_name(name: str) -> bool:
    """Return True when ``name`` identifies a routed MoE expert subtree."""
    parts = _strip_base_layer(name)
    if not parts:
        return False
    if any(p in _ROUTED_EXPERT_SEGMENTS for p in parts):
        return True
    return any(
        p == "expert"
        and idx + 1 < len(parts)
        and (
            parts[idx + 1].isdigit()
            or parts[idx + 1] in MLP_NAMES
            or parts[idx + 1] in ("w1", "w2", "w3")
        )
        for idx, p in enumerate(parts)
    )


def is_moe_router_name(name: str) -> bool:
    """Return True when ``name`` identifies an MoE router linear module."""
    parts = _strip_base_layer(name)
    if not parts:
        return False
    return (
        any(p in _MOE_ROUTER_SEGMENTS for p in parts)
        or (len(parts) >= 2 and parts[-1] == "gate" and parts[-2] in _MOE_GATE_PARENTS)
        or (
            len(parts) >= 3
            and parts[-1] in _ROUTER_LEAF_WRAPPERS
            and parts[-2] == "gate"
            and parts[-3] in _MOE_GATE_PARENTS
        )
    )


def freezes_moe_router(recipe: Any) -> bool:
    """Whether ``recipe`` keeps MoE routers frozen and excluded from LoRA."""
    lora = getattr(recipe, "lora", None)
    if lora is not None and is_shared_backbone_targets(getattr(lora, "targets", None)):
        return True
    return recipe.transform.kind == "grpo" and recipe.trainer_settings.moe_router != "train"


def is_excluded_lora_target_name(name: str, *, freeze_moe_router: bool = True) -> bool:
    """Return True when ``name`` must be excluded from ``all-linear`` LoRA targeting."""
    parts = _strip_base_layer(name)
    if not parts:
        return False
    if parts[-1] in _ALWAYS_EXCLUDED_LEAVES or any(p in _ALWAYS_EXCLUDED_SEGMENTS for p in parts):
        return True
    return freeze_moe_router and is_moe_router_name(name)


def shared_backbone_linear(names: Iterable[str], kind: str = "", built: str = "") -> set[str]:
    """Select non-routed linear modules (attention, linear-attn, shared experts) for ``shared-backbone``."""
    eligible = {
        name
        for name in names
        if name
        and (parts := [p for p in name.strip().lower().split(".") if p])
        and parts[-1] != "lm_head"
        and not is_excluded_lora_target_name(name, freeze_moe_router=True)
        and not is_routed_expert_name(name)
    }
    if not eligible:
        return set()
    chosen = all_linear(eligible, kind, built, exclude_moe_router=True)
    for name in eligible - chosen:
        parts = [p for p in name.strip().lower().split(".") if p]
        if any(p in _CODEC_EXCLUDED_SEGMENTS for p in parts):
            continue
        leaf = parts[-1]
        if (
            any(p in _SHARED_BACKBONE_EXTRA_SEGMENTS for p in parts)
            or any(leaf.startswith(pref) for pref in _SHARED_BACKBONE_LEAF_PREFIXES)
            or (leaf in _SHARED_BACKBONE_EXTRA_LEAVES and re.search(r"\.\d+\.", name))
        ):
            chosen.add(name)
    return chosen


def _is_linear_like_module(module: Any) -> bool:
    cls_name = type(module).__name__
    if cls_name == "ActuatorGGUFOutputHead" or getattr(module, "_actuator_gguf_output_head", False):
        return False
    if cls_name == "ActuatorGGUFLinear" or getattr(module, "_actuator_gguf_linear", False):
        return True
    gguf_mod = sys.modules.get("actuator.adapters.trl.fastpath.gguf_packed")
    if gguf_mod is not None:
        is_out = getattr(gguf_mod, "is_gguf_output_head", None)
        if callable(is_out) and is_out(module):
            return False
        is_lin = getattr(gguf_mod, "is_gguf_linear", None)
        if callable(is_lin) and is_lin(module):
            return True
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        nn = getattr(torch_mod, "nn", None)
        if (nn is not None) and (isinstance(module, nn.Linear)):
            return True
    if (
        cls_name == "Conv1D"
        and hasattr(module, "weight")
        and getattr(module, "nf", None) is not None
    ):
        return True
    if (
        cls_name != "Gemma4ClippableLinear"
        and hasattr(module, "in_features")
        and hasattr(module, "out_features")
    ):
        nc = getattr(module, "named_children", None)
        return not callable(nc) or not any(True for _ in nc())
    return False


def _matches_exclude_modules(exclude_modules: Any, name: str) -> bool:
    if not exclude_modules:
        return False
    if isinstance(exclude_modules, str):
        return bool(re.fullmatch(exclude_modules, name))
    return any(name == str(ex) or name.endswith(f".{ex}") for ex in exclude_modules)


def resolve_shared_backbone_modules(model: Any, *, exclude_modules: Any = None) -> set[str]:
    """Resolve full dotted module paths for ``lora.targets: 'shared-backbone'`` on ``model``."""
    out_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    candidates = [
        name
        for name, mod in model.named_modules()
        if name
        and mod is not out_emb
        and not _matches_exclude_modules(exclude_modules, name)
        and _is_linear_like_module(mod)
    ]
    cfg = getattr(model, "config", None)
    return shared_backbone_linear(
        candidates,
        str(getattr(cfg, "model_type", "") or ""),
        " ".join(getattr(cfg, "architectures", None) or []),
    )


def all_linear(
    names: Iterable[str], kind: str, built: str, *, exclude_moe_router: bool = False
) -> set[str]:
    """Select linear modules PEFT's ``all-linear`` adapts across attention and MLP blocks."""
    every = {
        n
        for n in names
        if not is_excluded_lora_target_name(n, freeze_moe_router=exclude_moe_router)
    }
    if not every:
        return set()
    counts = Counter(n.rpartition(".")[2] for n in every)
    stacked = {n.rpartition(".")[2] for n in every if re.search(r"\.\d+\.", n)}
    leaves = "|".join(re.escape(x) for x in sorted(counts) if counts[x] != 1 or x in stacked)
    if not leaves:
        return every
    inside = rf".*?(?:{_PARTS}).*?(?:{_BLOCKS}).*?\.(?:{leaves})|model\.layers\.\d+(?!.*\.experts\.\d)\..*?(?:{_BLOCKS}).*?\.(?:{leaves})"
    kind = kind.lower()
    built = built.lower()
    if (
        any(n in kind or n in built for n in ("gemma4", "gemma3n"))
        or "embedding_gemma2" in kind
        or "embeddinggemma2" in built
    ):
        inside += f"|{_GEMMA_EXTRAS}"
    chosen = {n for n in every if re.fullmatch(inside, n)}
    if not chosen:
        unnamed = rf"(?!(?:.*\.)?(?:codec_model|audio_tokenizer|acoustic_tokenizer|semantic_tokenizer)\.).*?(?:{_BLOCKS}).*?\.(?:{leaves})"
        chosen = {n for n in every if re.fullmatch(unnamed, n)}
    return chosen or every


def experts_adapted(targets: str | Sequence[str], dropout: float, args: Mapping[str, Any]) -> bool:
    """Whether a LoRA adapter adapts a mixture of experts' fused expert weights."""
    if is_shared_backbone_targets(targets):
        return False
    wanted = targets == "all-linear" or (
        not isinstance(targets, str) and any(t in MLP_NAMES for t in targets)
    )
    init = args.get("init_lora_weights", True)
    return bool(
        wanted
        and not dropout
        and "target_parameters" not in args
        and args.get("layers_to_transform") is None
        and not any(
            args.get(k)
            for k in ("use_dora", "lora_bias", "fan_in_fan_out", "velora_config", "kasa_config")
        )
        and (isinstance(init, bool) or init == "gaussian")
    )


def _targeted(name: str, targets: Sequence[str]) -> bool:
    names = (name, name.removesuffix(".linear")) if name.endswith(".linear") else (name,)
    return any(n == t or n.endswith(f".{t}") for n in names for t in targets)


def _adapted(c: _Count, s: Settings, experts_held: bool) -> int:
    if c.adapted is None:
        return 0
    names = {name for name, _ in c.adapted}
    is_shared_bb = is_shared_backbone_targets(s.lora_targets)
    kind, _, built = c.kind.partition(" ")
    if is_shared_bb:
        taken = shared_backbone_linear(names, kind, built)
    elif s.lora_targets == "all-linear":
        taken = all_linear(
            names, kind, built, exclude_moe_router=(s.kind == "grpo" and s.moe_router != "train")
        )
    else:
        taken = {name for name in names if _targeted(name, s.lora_targets)}
    total = sum(features for name, features in c.adapted if name in taken)
    if s.lora_experts and not experts_held and not is_shared_bb:
        wanted = MLP_NAMES if s.lora_targets == "all-linear" else MLP_NAMES & set(s.lora_targets)
        for leaf, features in c.expert_features:
            if leaf == "down_proj":
                total += features if "down_proj" in wanted else 0
            elif leaf == "gate_up_proj":
                total += features if wanted - {"down_proj"} else 0
            else:
                total += features if wanted & {leaf, "gate_up_proj"} else 0
    return total
