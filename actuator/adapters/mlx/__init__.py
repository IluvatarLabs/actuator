"""The Mac engine (``training.engine: mlx``): what it can run, and how it runs its children.

``train`` fine-tunes with mlx-lm (SFT) and mlx-lm-lora (DPO, ORPO, GRPO), ``eval`` scores and
generates, ``_peft`` converts LoRA adapters and ``harness_rl`` learns from agent episodes. Nothing
here imports PyTorch, and MLX itself is loaded only in child processes.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from actuator.adapters.mlx._peft import (
    _read_base_bytes,
    base_tensor_shapes,
    fuse_peft_adapter_mlx as fuse_peft_adapter_mlx,
    is_mlx_adapter_dir as is_mlx_adapter_dir,
    is_peft_adapter_dir as is_peft_adapter_dir,
    mlx_to_peft_adapter as mlx_to_peft_adapter,
    verify_safetensors_finite,
)
from actuator.errors import (
    ActuatorRefusal,
    install_command,
)
from actuator.recipes.traits import _EXPERT_COUNT_KEYS, stored_as, text_config
from actuator.runtime._process import run_module

if TYPE_CHECKING:
    from actuator.recipes.schema import ApplianceRecipe

_LAZY = {
    "train_to_artifact": "train",
    "_resolved_model_spec": "train",
    "evaluate_heldout": "eval",
    "evaluate_pair": "eval",
}
LORA_KINDS = ("dpo", "orpo", "grpo")
OPTIMIZERS = {
    "adamw": "adamw",
    "adamw_torch": "adamw",
    "adamw_torch_fused": "adamw",
    "adamw_hf": "adamw",
    "paged_adamw_8bit": "adamw",
    "adamw_bnb_8bit": "adamw",
    "paged_adamw_32bit": "adamw",
    "sgd": "sgd",
    "adafactor": "adafactor",
}
SCHEDULES = ("linear", "cosine", "cosine_with_restarts", "constant", "constant_with_warmup")
MLX_WEIGHTS = ("model*.safetensors",)
_PARTS = {"vision_config": "vision", "audio_config": "audio"}
MLX_IGNORED_KEYS = {
    "use_liger_kernel": "CUDA-only Triton kernels; ignored on Apple Silicon MLX",
    "expandable_segments": "CUDA allocator setting; ignored on Apple Silicon unified memory",
    "activation_offloading": "CUDA host-offload setting; Apple Silicon uses unified memory",
    "packing": "ignored on mlx-lm (trains un-packed sequences natively)",
    "padding_free": "CUDA FlashAttention varlen setting; ignored on mlx-lm",
    "report_to": "external loggers ignored by mlx-lm (metrics.jsonl is still written)",
    "enable_thinking": "template thinking toggle left to the model's chat template on mlx-lm",
    "chat_template": "custom chat template cloning left to the tokenizer on mlx-lm",
    "experts_in_4bit": "CUDA bitsandbytes MoE quantization; ignored on Apple Silicon MLX",
    "moe_chunk_size": "CUDA MoE MLP chunking; ignored on Apple Silicon MLX",
    "ple_cpu_offload": "CUDA host-offload setting; Apple Silicon uses unified memory",
}


def __getattr__(name: str) -> Any:
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f"{__name__}.{_LAZY[name]}"), name)


def is_commit(revision: str | None) -> bool:
    return revision is not None and len(revision) == 40 and not revision.strip("0123456789abcdef")


def encode_raw(tokenizer: Any, text: str) -> list[int]:
    """Encode plain or pre-templated text without duplicating a leading BOS token."""
    start = getattr(tokenizer, "bos_token", None)
    return list(tokenizer.encode(text, add_special_tokens=not (start and text.startswith(start))))


def common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def truncate_preference_pair(
    prompt: Sequence[int], chosen: Sequence[int], rejected: Sequence[int], limit: int | None
) -> tuple[list[int], list[int], int] | None:
    """Both answers behind the same prompt tokens, within ``limit`` tokens, and the prompt's length.

    A long prompt loses its start before an answer loses its end. None when an answer has no
    tokens left to score.
    """
    shared = min(common_prefix(prompt, chosen), common_prefix(prompt, rejected))
    kept = list(chosen[:shared])
    good = list(chosen[shared:])
    bad = list(rejected[shared:])
    longest = max(len(good), len(bad))
    if limit and shared + longest > limit:
        room = limit - min(longest, max(1, limit // 2))
        kept = kept[-room:] if room > 0 else []
        good = good[: limit - len(kept)]
        bad = bad[: limit - len(kept)]
    if not good or not bad or min(len(good), len(bad)) + len(kept) < 2:
        return None
    return kept + good, kept + bad, len(kept)


def mlx_key_notes(recipe: ApplianceRecipe) -> list[str]:
    """What the Mac engine does differently with the recipe's training settings."""
    settings = recipe.trainer_settings
    notes: list[str] = []
    optim = getattr(settings, "optim", None)
    if optim and optim != "adamw":
        notes.append(f"training.optim={optim!r} mapped to MLX {OPTIMIZERS.get(optim, 'adamw')!r}")
    if getattr(settings, "lr_scheduler_type", None) == "cosine_with_restarts":
        notes.append("training.lr_scheduler_type='cosine_with_restarts' mapped to MLX 'cosine'")
    for key, note in MLX_IGNORED_KEYS.items():
        value = getattr(settings, key, None)
        if key == "report_to" and isinstance(value, (tuple, list)):
            value = [name for name in value if str(name).strip().lower() not in ("", "none")]
        if value not in (None, False, "", "none", (), []):
            notes.append(f"training.{key}: {note}")
    return notes


def _config(model: str, *, read_hub: bool = True) -> dict[str, Any] | None:
    raw, _ = _read_base_bytes(model, "config.json", read_hub=read_hub)
    return None if raw is None else json.loads(raw)


def is_prequantized_mlx_base(model: str, *, read_hub: bool = True) -> bool:
    try:
        return stored_as(_config(model, read_hub=read_hub) or {}).method == "mlx"
    except OSError:
        return False


def _explicit_adapter_export_mode(recipe: ApplianceRecipe) -> str | None:
    return next((name for name in recipe.formats if name in ("adapter", "lora-gguf")), None)


def effective_mlx_export_mode(recipe: ApplianceRecipe) -> str:
    whole = recipe.saved_as == "merged" or is_prequantized_mlx_base(recipe.model)
    return "merged" if whole else "adapter"


def parts_refusal(
    model: str, *, read_hub: bool = True, config: Mapping[str, Any] | None = None
) -> ActuatorRefusal | None:
    """Refuse a model with vision or audio parts, which mlx-lm would silently drop."""
    found: set[str] = set()
    stack: list[Any] = [_config(model, read_hub=read_hub) if config is None else config]
    while stack:
        node = stack.pop()
        if isinstance(node, Mapping):
            found |= {part for key, part in _PARTS.items() if node.get(key) is not None}
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    if not found:
        return None
    parts = [part for part in _PARTS.values() if part in found]
    return ActuatorRefusal(
        f"{model} has {' and '.join(parts)} parts beside its language model, unsupported by mlx. "
        "The model was not downloaded.",
        code="model_parts_unsupported",
        facts={"model": model, "parts": parts},
        remedies=({"choose": "model"},),
    )


def mlx_lm_reads(kind: str) -> bool | None:
    """Whether mlx-lm has a model file for ``kind``; ``None`` where that cannot be told. A yes is
    read from its files, because importing it loads MLX and transformers; a no is its own word."""
    package = importlib.util.find_spec("mlx_lm")
    if package is None or not package.origin:
        return None
    home = Path(package.origin).parent

    def known(name: str) -> bool:
        return any((home / "models" / f"{name}{end}").is_file() for end in (".py", "/__init__.py"))

    source = (home / "utils.py").read_text(encoding="utf-8")
    table = re.search(r"^MODEL_REMAPPING = \{[^{}]*\}", source, re.MULTILINE)
    renamed = dict(re.findall(r'"([^"]+)": *"([^"]+)"', table[0])) if table else {}
    if known(renamed.get(kind, kind)):
        return True
    try:
        from mlx_lm.utils import MODEL_REMAPPING
    except ImportError:
        return None
    return known(MODEL_REMAPPING.get(kind, kind))


def batches(recipe: ApplianceRecipe) -> tuple[int, int]:
    """The batch size and the gradient accumulation the Mac engine trains the recipe with."""
    from actuator.recipes.schema import GRPO_GENERATIONS

    s = recipe.trainer_settings
    if recipe.transform.kind == "grpo":
        replies = s.per_device_train_batch_size * s.gradient_accumulation_steps
        return replies // GRPO_GENERATIONS, 1
    return s.per_device_train_batch_size, s.gradient_accumulation_steps


def mlx_missing(recipe: ApplianceRecipe | None = None) -> ActuatorRefusal | None:
    from actuator import engine

    refused = engine.unavailable("mlx")
    if refused is not None or recipe is None or recipe.transform.kind not in LORA_KINDS:
        return refused
    if importlib.util.find_spec("mlx_lm_lora") is not None:
        return None
    said = "training.engine: mlx trains DPO/ORPO/GRPO with mlx-lm-lora, which is not installed"
    return engine.missing(said, "mlx", engine="mlx")


def model_mlx_ineligible(
    model: str,
    *,
    read_hub: bool = True,
    config: Mapping[str, Any] | None = None,
    raise_parts: bool = False,
) -> str | None:
    """Why ``model`` cannot run on mlx-lm (vision/audio parts, MoE, or unsupported model_type)."""
    cfg = (_config(model, read_hub=read_hub) if config is None else config) or {}
    refused = parts_refusal(model, read_hub=read_hub, config=cfg)
    if refused:
        if raise_parts:
            raise refused
        return str(refused)
    flat = text_config(cfg)
    for key in _EXPERT_COUNT_KEYS:
        if isinstance(flat.get(key), int) and flat[key] > 0:
            return f"training.engine: mlx cannot train MoE model {model} ({key}: {flat[key]}). Use trl."
    kind = cfg.get("model_type")
    if isinstance(kind, str) and kind and mlx_lm_reads(kind) is False:
        return f"training.engine: mlx does not support model_type {kind!r} in {model}. Use trl."
    return None


def mlx_unavailable(recipe: ApplianceRecipe | None = None, *, read_hub: bool = True) -> str | None:
    """Why the Mac engine cannot train here, or cannot train ``recipe``; None when it can."""
    missing = mlx_missing(recipe)
    if missing is not None or recipe is None:
        return None if missing is None else str(missing)
    model = recipe.model
    if recipe.eval.mode == "strict" and importlib.util.find_spec("torch") is None:
        return (
            "eval.mode: strict scores the finished weights with PyTorch, which is not installed "
            f"({install_command('mlx')}); --eval fast needs only mlx-lm."
        )
    if recipe.trainer_settings.resume_from_checkpoint is not None:
        from actuator.adapters.mlx.train import resume_point

        resume_point(recipe, model)
    problem = model_mlx_ineligible(model, read_hub=read_hub, raise_parts=True)
    if problem:
        return problem
    from actuator.data.rows import split_parts, validate

    parts = split_parts(recipe.transform.dataset)
    if parts is None:
        return None
    train = validate(parts["train"])
    dev = validate(parts["dev"]) if "dev" in parts else None
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import RemoteEntryNotFoundError

    from actuator.adapters.mlx.train import lora_row
    from actuator.adapters.trl.appliance import _kept_as_written, has_chat_template
    from actuator.data.rows import clean_chat_template_kwargs
    from actuator.recipes.schema import GRPO_GENERATIONS, hub_source

    kind = recipe.transform.kind
    splits = [("training", train), *([("development", dev)] if dev else [])]
    if any(
        clean_chat_template_kwargs(r.get("chat_template_kwargs")) for _, s in splits for r in s.rows
    ):
        return "training.engine: mlx does not consume per-row chat_template_kwargs. Use trl or actuator."
    if train.images:
        return "training.engine: mlx trains text only, and these rows carry images. Use trl or actuator."
    size = batches(recipe)[0]
    if size < 1:
        return (
            f"training.per_device_train_batch_size times gradient_accumulation_steps is below the "
            f"{GRPO_GENERATIONS} replies GRPO compares for one prompt; raise it to at least {GRPO_GENERATIONS}."
        )
    if len(train.rows) < size:
        return f"Training split has {len(train.rows)} examples (< batch size {size}); mlx trains whole batches."
    schedule = recipe.trainer_settings.lr_scheduler_type or "linear"
    if schedule not in SCHEDULES:
        return f"training.lr_scheduler_type: {schedule} is unsupported on mlx-lm (use {', '.join(SCHEDULES)})."
    if kind in LORA_KINDS:
        bad = next(
            (
                (name, i)
                for name, s in splits
                for i, row in enumerate(s.rows, start=1)
                if lora_row(row, s.shape, kind) is None
            ),
            None,
        )
        if bad:
            return (
                f"Example {bad[1]} of {bad[0]} is invalid for mlx-lm-lora {kind.upper()}. Use trl."
            )
    if train.shape == "text":
        return None
    try:
        templated = has_chat_template(recipe, read_hub=read_hub)
        source, revision = hub_source(recipe.tokenizer or recipe.model)
        if not templated and not Path(source).expanduser().is_dir():
            with contextlib.suppress(RemoteEntryNotFoundError):
                hf_hub_download(
                    source,
                    "tokenizer_config.json",
                    revision=revision,
                    local_files_only=not read_hub,
                )
    except OSError:
        if not read_hub:
            return None
        raise
    if not templated:
        return f"training.engine: mlx needs a chat template, and {recipe.model} has none. Use trl or an instruct model."
    if kind in LORA_KINDS and _kept_as_written(recipe, read_hub=read_hub):
        return f"Prompts already have {recipe.model}'s chat markup; mlx-lm-lora {kind.upper()} would double-wrap."
    return None


def reward_names(spec: str) -> list[str]:
    return [f"actuator_reward_{i}" for i in range(spec.count(",") + 1)]


def grpo_rewards(spec: str) -> list[tuple[str, Any]]:
    built: list[tuple[Any, float]] = []

    def _entry(number: int, name: str) -> Any:
        def reward(completions: list[str], types: list[dict[str, Any]], **_: Any) -> list[Any]:
            rows = list(types)
            if not built:
                from actuator.probes.reward import reward_functions

                funcs, weights = reward_functions(spec, rows, training=True)
                built.extend(zip(funcs, weights or [1.0] * len(funcs), strict=True))
            func, weight = built[number]
            skip = ("prompt", "completion", "completion_ids")
            cols = {
                k: [r.get(k) for r in rows]
                for k in dict.fromkeys(k for r in rows for k in r)
                if k not in skip
            }
            vals = func(
                prompts=[r["prompt"] for r in rows],
                completions=[[{"role": "assistant", "content": t}] for t in completions],
                **cols,
            )
            return [None if v is None else v * weight for v in vals]

        reward.__name__ = name
        return reward

    return [(n, _entry(i, n)) for i, n in enumerate(reward_names(spec))]


NOT_EXPORTED = "{why} Nothing was exported."


def run_mlx_lm(command: str, **options: str | Path | int | bool) -> None:
    """Run an ``mlx_lm`` command, such as ``fuse``, in a child process."""
    args = [
        tok
        for k, v in options.items()
        for tok in ([f"--{k.replace('_', '-')}"] + ([] if v is True else [str(v)]))
    ]
    run_module(
        f"{__name__}.train", command, *args, doing=f"mlx-lm's {command}", refusal=NOT_EXPORTED
    )


def fuse_adapter(base: Path, adapter: Path, out: Path, *, spec: str) -> None:
    """Merge an MLX adapter into its 16-bit base model, in a layout transformers can load."""
    run_mlx_lm("fuse", model=base, adapter_path=adapter, save_path=out, dequantize=True)
    foreign = sorted(base_tensor_shapes(out).keys() - base_tensor_shapes(base).keys())
    if foreign:
        more = f" and {len(foreign) - 1} more" if len(foreign) > 1 else ""
        raise ActuatorRefusal(
            f"mlx-lm saved {spec} under weight names transformers does not load "
            f"({foreign[0]}{more}). Train with trl. Nothing was exported."
        )
    verify_safetensors_finite(out)
