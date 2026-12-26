"""The optimizers of our own, and the adapters vLLM can serve from the training GPU (no torch)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.modeling.probes import match_lora_pattern
from actuator.recipes.traits import _as_mapping, _read_json_dict
from actuator.runtime.vllm_server import VLLM_SUPPORTED_MAX_LORA_RANKS

# The settings of a PEFT adapter that vLLM applies, or that change nothing once it is made.
# ``lora_bias`` is a clash with any vLLM on the training GPU.
_VLLM_READS = frozenset(
    {"r", "alpha", "lora_alpha", "dropout", "lora_dropout", "targets", "target_modules"}
    | {"exclude_modules", "bias", "lora_bias", "layers_to_transform", "layers_pattern"}
    | {"use_rslora", "init_lora_weights", "peft_type", "task_type", "revision"}
    | {"base_model_name_or_path", "inference_mode", "peft_version", "auto_mapping"}
    | {"runtime_config", "megatron_core", "qalora_group_size"}
)


@dataclass(frozen=True)
class CustomOptimizerSpec:
    """An optimizer of our own, and what a run has to be for it."""

    name: str
    supported_kinds: tuple[str, ...]
    default_export_mode: str
    min_compute_capability: tuple[int, int] = (0, 0)
    requires_bf16_weights: bool = False
    requires_full_weights: bool = False
    uses_linear_hooks: bool = False


CUSTOM_OPTIMIZERS: dict[str, CustomOptimizerSpec] = {
    "actgra": CustomOptimizerSpec(
        "actgra",
        supported_kinds=("sft", "grpo", "orpo", "dpo"),
        default_export_mode="merged",
        min_compute_capability=(8, 0),
        requires_bf16_weights=True,
        requires_full_weights=True,
        uses_linear_hooks=True,
    )
}


def get_custom_optimizer(name: str | None) -> CustomOptimizerSpec | None:
    return CUSTOM_OPTIMIZERS.get(name.strip().lower()) if isinstance(name, str) else None


def is_actgra_optimizer(name: str | None) -> bool:
    return get_custom_optimizer(name) is CUSTOM_OPTIMIZERS["actgra"]


def given_adapters(
    lora: Any,
    lora_args: Any = None,
    init_adapter_path: Any = None,
    uni_mopd_adapters: Sequence[Any] | None = None,
) -> dict[str, dict[str, Any] | None]:
    """The LoRA settings a run starts from, by name; ``None`` where a file cannot be read."""
    several = enumerate(uni_mopd_adapters or ())
    paths = {f"transform.uni_mopd_init_adapters[{at}]": path for at, path in several}
    if not paths and str(init_adapter_path or "").strip():
        paths = {"transform.init_adapter_path": init_adapter_path}
    if paths:
        folders = {name: Path(str(path).strip()).expanduser() for name, path in paths.items()}
        return {name: _read_json_dict(at / "adapter_config.json") for name, at in folders.items()}
    if lora is None:
        return {}
    said = {**_as_mapping(lora), **_as_mapping(lora_args)}
    for ours, theirs in (("alpha", "lora_alpha"), ("targets", "target_modules")):
        if ours in said:
            said.setdefault(theirs, said[ours])
    return {"lora": said}


def _lora_problems(name: str, config: Mapping[str, Any]) -> list[str]:
    """The settings of an adapter that vLLM would not apply."""
    problems = []
    kind = config.get("peft_type")
    kind = str(getattr(kind, "value", kind) or "LORA").strip().upper()
    if kind != "LORA":
        problems.append(f"peft_type ({kind!r}) is not supported by vLLM LoRA")
    rank = config.get("r")
    if rank is not None and not _rank(rank):
        problems.append(f"r ({rank!r}) must be a positive integer")
    elif _rank(rank) > VLLM_SUPPORTED_MAX_LORA_RANKS[-1]:
        problems.append(
            f"r ({rank}) exceeds vLLM max_lora_rank ({VLLM_SUPPORTED_MAX_LORA_RANKS[-1]})"
        )
    bias = config.get("bias")
    if str(bias or "none").strip().lower() != "none":
        problems.append(f"bias ({bias!r}) is not supported by vLLM LoRA")
    start = config.get("init_lora_weights")
    if isinstance(start, str) and start.strip().lower() not in ("gaussian", "kaiming"):
        problems.append(f"init_lora_weights ({start!r}) may break vLLM weight aliasing")
    for key, value in sorted(config.items()):
        # PEFT reads an empty ``*_config`` as switched on.
        empty = value == {} and key.endswith("_config") and key != "loftq_config"
        if key == "layer_replication" and value:
            problems.append("layer_replication breaks vLLM weight aliasing")
        elif key not in _VLLM_READS and (value or empty):
            problems.append(f"{key} is not supported by vLLM LoRA")
    return [f"{name}.{problem}" for problem in problems]


def _rank(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def stacked_rank(adapters: Sequence[Mapping[str, Any]]) -> int:
    """The rank of adapters set side by side: the most ranks that add up in any one layer."""
    own = [_as_mapping(one.get("rank_pattern")) for one in adapters]

    def without(one: Mapping[str, Any], layer: str) -> bool:
        listed = one.get("target_modules")
        if not isinstance(listed, (list, tuple)) or not re.fullmatch(r"[\w.]+", layer):
            return False  # a pattern, whose layers only the model knows
        ends = ((f".{layer}", f".{name}") for name in listed)
        return not any(a.endswith(b) or b.endswith(a) for a, b in ends)

    def held(layer: str) -> int:
        return sum(
            _rank(match_lora_pattern(layer, ranks)) or _rank(one.get("r"))
            for one, ranks in zip(adapters, own, strict=True)
            if not without(one, layer)
        )

    return max(map(held, {"", *(layer for ranks in own for layer in ranks)}))


def resolve_effective_shared_lora_config(
    lora: Any,
    *,
    lora_args: Any = None,
    lora_merge_aware: Any = None,
    init_adapter_path: Any = None,
    uni_mopd_adapters: Sequence[Any] | None = None,
    uni_mopd_merge_method: str | None = "svd",
    uni_mopd_target_rank: int | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """The one adapter vLLM serves from the training GPU's own weights, and what stops it."""
    given = given_adapters(lora, lora_args, init_adapter_path, uni_mopd_adapters)
    if not given:
        return None, []
    problems = []
    if str(lora_merge_aware or "none").strip().lower() not in ("none", "off", "false"):
        problems.append(
            f"training.lora_merge_aware ({lora_merge_aware!r}) conflicts with vLLM adapter injection"
        )
    unread = [name for name, config in given.items() if config is None]
    if unread:
        problems += [f"{name}: adapter_config.json cannot be read" for name in unread]
        return None, problems
    configs = [config for config in given.values() if config is not None]
    config = configs[0]
    name = next(iter(given))
    if uni_mopd_adapters:
        name = "uni_mopd composed adapter"
        if str(uni_mopd_merge_method or "svd").strip().lower() == "cat":
            rank = stacked_rank(configs) if all(_rank(one.get("r")) for one in configs) else 0
        else:
            rank = uni_mopd_target_rank or _rank(_as_mapping(lora).get("r"))
            rank = rank or max(_rank(one.get("r")) for one in configs)
        config = {**config, "r": rank, "lora_alpha": rank, "use_rslora": False}
        config.update(alpha_pattern={}, rank_pattern={})
        for key in ("use_dora", "modules_to_save"):
            config[key] = next((one[key] for one in configs if one.get(key)), None)
    return config, [*problems, *_lora_problems(name, config)]
