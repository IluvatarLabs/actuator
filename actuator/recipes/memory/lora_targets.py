"""Which modules a LoRA adapter trains: the names it never takes, routed experts and routers."""

from __future__ import annotations

import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

MLP_NAMES = frozenset(("gate_proj", "up_proj", "down_proj", "gate_up_proj"))
SHARED_BACKBONE_TARGET = "shared-backbone"
_PARTS = "vision|image|visual|patch|language|text"
_BLOCKS = "self_attn|attention|attn|mixer|mlp|feed_forward|ffn|dense"
_CODECS = "codec_model|audio_tokenizer|acoustic_tokenizer|semantic_tokenizer"
_GEMMA_EXTRAS = (
    r".*?(?:\baudio_tower\.(?:.*\.)?(?:q_proj|k_proj|v_proj|relative_k_proj|pos_proj|post"
    r"|ffw_layer_1|ffw_layer_2|linear_start|linear_end|input_proj_linear|output_proj)"
    r"|\bembed_audio\.embedding_projection|\bembed_vision\.embedding_projection"
    r"|\bvision_embedder\.patch_dense|\bvision_tower\.patch_embedder\.input_proj)(?:\.linear)?"
)
_ROUTED_EXPERT = re.compile(
    r"(?:^|\.)(?:experts|routed_experts|local_experts|routed_expert"
    r"|expert\.(?:\d+|gate_proj|up_proj|down_proj|gate_up_proj|w[123]))(?:\.|$)"
)
_ROUTER = re.compile(
    r"(?:^|\.)(?:(?:moe_|expert_)?router(?:\.|$)"
    r"|(?:mlp|moe|moe_block|moe_layer|block_sparse_moe|sparse_moe|sparse_moe_block|feed_forward"
    r"|ffn|switch_mlp)\.gate(?:\.(?:wg|linear|layer|classifier|proj))?$)"
)
_NEVER_ADAPTED = re.compile(
    r"(?:^|\.)(?:(?:shared_expert_gate|indexer|qsa_indexer|sparse_indexer|mtp)(?:\.|$)"
    r"|index_qk_proj$)"
)
_IN_BACKBONE = re.compile(
    r"(?:^|\.)(?:shared_experts?|shared_mlp|shared_ffn|linear_attn|deltanet|delta_net"
    r"|gated_delta_net|gated_delta|ssm|mamba|gla|rwkv|retnet|input_mix|block_inject|residual_mix)"
    r"(?:\.|$)"
    r"|(?:^|\.)(?:in_proj_|input_mix_|block_inject_)[^.]*$"
    r"|\.\d+\.(?:.*\.)?(?:[qkvo]_proj|qkv_proj|out_proj|in_proj|(?:key|value|query)_proj)$"
)


def _module(name: str) -> str:
    return name.strip().lower().strip(".").removesuffix(".base_layer")


def is_shared_backbone_targets(targets: Any) -> bool:
    return isinstance(targets, str) and targets == SHARED_BACKBONE_TARGET


def is_routed_expert_name(name: str) -> bool:
    return bool(_ROUTED_EXPERT.search(_module(name)))


def is_moe_router_name(name: str) -> bool:
    return bool(_ROUTER.search(_module(name)))


def is_excluded_lora_target_name(name: str, *, freeze_moe_router: bool = True) -> bool:
    return bool(_NEVER_ADAPTED.search(_module(name))) or (
        freeze_moe_router and is_moe_router_name(name)
    )


def freezes_moe_router(recipe: Any) -> bool:
    lora = getattr(recipe, "lora", None)
    return is_shared_backbone_targets(getattr(lora, "targets", None)) or (
        recipe.transform.kind == "grpo" and recipe.trainer_settings.moe_router != "train"
    )


def all_linear(
    names: Iterable[str], kind: str, built: str, *, exclude_moe_router: bool = False
) -> set[str]:
    """The modules Unsloth's "all-linear" takes: every repeated layer of a known block."""
    every = {
        n
        for n in names
        if not is_excluded_lora_target_name(n, freeze_moe_router=exclude_moe_router)
    }
    counts = Counter(n.rpartition(".")[2] for n in every)
    stacked = {n.rpartition(".")[2] for n in every if re.search(r"\.\d+\.", n)}
    leaves = "|".join(re.escape(x) for x in sorted(counts) if counts[x] != 1 or x in stacked)
    if not leaves:
        return every
    inside = (
        rf".*?(?:{_PARTS}).*?(?:{_BLOCKS}).*?\.(?:{leaves})"
        rf"|model\.layers\.\d+(?!.*\.experts\.\d)\..*?(?:{_BLOCKS}).*?\.(?:{leaves})"
    )
    kind = kind.lower()
    built = built.lower()
    if (
        any(n in kind or n in built for n in ("gemma4", "gemma3n"))
        or "embedding_gemma2" in kind
        or "embeddinggemma2" in built
    ):
        inside += f"|{_GEMMA_EXTRAS}"
    unnamed = rf"(?!(?:.*\.)?(?:{_CODECS})\.).*?(?:{_BLOCKS}).*?\.(?:{leaves})"
    for pattern in (inside, unnamed):
        chosen = {n for n in every if re.fullmatch(pattern, n)}
        if chosen:
            return chosen
    return every


def shared_backbone_linear(names: Iterable[str], kind: str = "", built: str = "") -> set[str]:
    """Every linear layer all tokens share: no routed expert, router or output head."""
    eligible = {
        n
        for n in names
        if _module(n)
        and _module(n).rpartition(".")[2] != "lm_head"
        and not is_excluded_lora_target_name(n)
        and not is_routed_expert_name(n)
    }
    if not eligible:
        return set()
    codec = re.compile(rf"(?:^|\.)(?:{_CODECS})(?:\.|$)")
    return all_linear(eligible, kind, built, exclude_moe_router=True) | {
        n
        for n in eligible
        if _IN_BACKBONE.search(n.strip().lower()) and not codec.search(n.strip().lower())
    }


def _is_linear_like_module(module: Any) -> bool:
    kind = type(module).__name__
    if kind == "ActuatorGGUFOutputHead" or getattr(module, "_actuator_gguf_output_head", False):
        return False
    if kind == "ActuatorGGUFLinear" or getattr(module, "_actuator_gguf_linear", False):
        return True
    packed = sys.modules.get("actuator.adapters.trl.fastpath.gguf_packed")
    if packed is not None:
        if packed.is_gguf_output_head(module):
            return False
        if packed.is_gguf_linear(module):
            return True
    nn = getattr(sys.modules.get("torch"), "nn", None)
    if nn is not None and isinstance(module, nn.Linear):
        return True
    if kind == "Conv1D" and hasattr(module, "weight") and getattr(module, "nf", None) is not None:
        return True
    if kind == "Gemma4ClippableLinear" or not (
        hasattr(module, "in_features") and hasattr(module, "out_features")
    ):
        return False
    children = getattr(module, "named_children", None)
    return not callable(children) or next(iter(children()), None) is None


def _matches_exclude_modules(exclude_modules: Any, name: str) -> bool:
    if isinstance(exclude_modules, str):
        return bool(exclude_modules and re.fullmatch(exclude_modules, name))
    return any(name == str(ex) or name.endswith(f".{ex}") for ex in exclude_modules or ())


def resolve_shared_backbone_modules(model: Any, *, exclude_modules: Any = None) -> set[str]:
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    config = getattr(model, "config", None)
    return shared_backbone_linear(
        [
            name
            for name, module in model.named_modules()
            if name
            and module is not head
            and not _matches_exclude_modules(exclude_modules, name)
            and _is_linear_like_module(module)
        ],
        str(getattr(config, "model_type", "") or ""),
        " ".join(getattr(config, "architectures", None) or []),
    )


def experts_adapted(targets: str | Sequence[str], dropout: float, args: Mapping[str, Any]) -> bool:
    """Whether PEFT can train a mixture's stacked expert weights under these settings."""
    if is_shared_backbone_targets(targets) or dropout or "target_parameters" in args:
        return False
    if targets != "all-linear" and not (MLP_NAMES & set(targets if targets else ())):
        return False
    blocked = ("use_dora", "lora_bias", "fan_in_fan_out", "velora_config", "kasa_config")
    init = args.get("init_lora_weights", True)
    return (
        args.get("layers_to_transform") is None
        and not any(args.get(k) for k in blocked)
        and (isinstance(init, bool) or init == "gaussian")
    )


def lora_targets(
    names: Iterable[str], targets: str | Sequence[str], kind: str, built: str, *, router: bool
) -> set[str]:
    """The modules ``targets`` names among ``names``; ``router`` keeps the router frozen."""
    if is_shared_backbone_targets(targets):
        return shared_backbone_linear(names, kind, built)
    if targets == "all-linear":
        return all_linear(names, kind, built, exclude_moe_router=router)
    ends = tuple(f".{t}{wrapped}" for t in targets for wrapped in ("", ".linear"))
    return {n for n in names if f".{n}".endswith(ends)}
