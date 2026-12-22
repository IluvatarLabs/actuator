"""The Mac engine (``training.engine: mlx``): mlx-lm's LoRA trainer/fuser and mlx-lm-lora's
preference/GRPO trainers executed as isolated child processes via
``python -m actuator.adapters.mlx._train_worker``.

Nothing imports ``mlx``, ``mlx_lm``, or ``mlx_lm_lora`` in this process.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

from actuator.adapters.mlx._checkpoints import (
    _CHECKPOINT_DIR as _CHECKPOINT_DIR,
    _MLX_CKPT_FILE as _MLX_CKPT_FILE,
    _OPTIM_MAP,
    _collect_scratch_checkpoints,
    _models_compatible as _models_compatible,
    _promote_checkpoint as _promote_checkpoint,
    _prune_checkpoints as _prune_checkpoints,
    _resolve_hub_revision as _resolve_hub_revision,
    _resolve_resume_checkpoint,
    _resolved_model_spec,
    _valid_safetensors as _valid_safetensors,
)
from actuator.adapters.mlx._peft import (
    fuse_peft_adapter_mlx,
    is_mlx_adapter_dir,
    is_peft_adapter_dir,
    mlx_to_peft_adapter,
    peft_to_mlx_adapter,
    verify_safetensors_finite,
)
from actuator.adapters.mlx.eval import evaluate_heldout, evaluate_pair
from actuator.errors import ActuatorDefect, ActuatorRefusal, install_command

if TYPE_CHECKING:
    from actuator.data.rows import Validated
    from actuator.recipes.schema import ApplianceRecipe

__all__ = [
    "CHECKPOINTS_DIR",
    "MLX_CANNOT",
    "MLX_HARD_UNSUPPORTED",
    "MLX_IGNORED_KEYS",
    "STOP_FILE",
    "effective_mlx_export_mode",
    "evaluate_heldout",
    "evaluate_pair",
    "fuse_peft_adapter_mlx",
    "grpo_rewards",
    "is_mlx_adapter_dir",
    "is_peft_adapter_dir",
    "is_prequantized_mlx_base",
    "is_prequantized_mlx_config",
    "joined",
    "mlx_cannot_check",
    "mlx_key_notes",
    "mlx_missing",
    "mlx_refusal",
    "mlx_to_peft_adapter",
    "mlx_unavailable",
    "parts_refusal",
    "peft_to_mlx_adapter",
    "train_to_artifact",
]

CHECKPOINTS_DIR = "checkpoints"
STOP_FILE = "stop"
_TRAIN_WORKER = "actuator.adapters.mlx._train_worker"

MLX_IGNORED_KEYS: dict[str, str] = {
    "use_liger_kernel": "CUDA-only Triton kernels; ignored on Apple Silicon MLX",
    "expandable_segments": "CUDA memory allocator setting; ignored on Apple Silicon unified memory",
    "activation_offloading": "CUDA host-offload setting; Apple Silicon uses unified memory",
    "packing": "ignored on mlx-lm (trains un-packed sequences natively)",
    "padding_free": "CUDA FlashAttention varlen setting; ignored on mlx-lm",
    "report_to": "external logger integrations are ignored by mlx-lm (metrics.jsonl is still written)",
    "enable_thinking": "template thinking toggle is left to the model's chat template on mlx-lm",
    "chat_template": "custom chat template cloning is left to the tokenizer on mlx-lm",
    "experts_in_4bit": "CUDA bitsandbytes MoE expert quantization; ignored on Apple Silicon MLX",
    "moe_chunk_size": "CUDA MoE MLP sequence chunking; ignored on Apple Silicon MLX",
    "ple_cpu_offload": "CUDA host-offload setting; Apple Silicon uses unified memory",
}
MLX_HARD_UNSUPPORTED: tuple[str, ...] = (
    "use_vllm",
    "vllm_mode",
    "qat_scheme",
    "moe_router",
    "lora_merge_aware",
)
MLX_CANNOT: dict[str, str] = {
    "canary": "run the general-skills check",
    "safety": "guard training against broken or spiking gradients",
    "preserve": "keep the model close to what it already knew",
    "preserve_kl": "keep the model close to what it already knew",
    "replay_mix": "mix general examples into training",
    "adaptive_kl": "adjust how closely the model keeps to what it already knew",
    "control": "run the training controls",
    "probe_scores": "score the checks while training runs",
    "select_best": "keep the best checkpoint",
    "early_stopping_patience": "stop training early when the model stops improving",
    "early_stop": "stop training early when the model stops improving",
}

REPORT_EVERY = 10
EVAL_EVERY = 200
VAL_BATCHES = 25
LORA_KINDS = ("dpo", "orpo", "grpo")
QUANTIZE = ("--quantize", "--q-bits", "4", "--q-mode", "affine")
SCHEDULES = ("linear", "cosine", "cosine_with_restarts", "constant", "constant_with_warmup")
MLX_WEIGHTS = ("model*.safetensors",)
_PARTS = {"vision_config": "vision", "audio_config": "audio"}
_EXPERT_KEYS = ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts")
GIB = 1024**3

_REWARDS = (
    "from mlx_lm_lora.trainer.grpo_reward_functions import register_reward_function\n"
    "from actuator.adapters.mlx import grpo_rewards\n"
    "for name, reward in grpo_rewards({spec!r}):\n"
    "    register_reward_function(name)(reward)\n"
)

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_TRAIN = re.compile(r"^\s*(\d+)\s+(\d+\.\d+)\s*[▼▲]\s+([\d,]+)\s+\d+\.\d+k\s*$")
_VAL = re.compile(r"^\s*(\d+)\s+val\s+(\d+\.\d+)\s+\d+\.\d+s\s*$")
_NUMBER = r"(-?\d+\.\d+(?:e[-+]\d+)?)"
_LORA_VAL = re.compile(rf"^Iter (\d+): Val loss {_NUMBER},")
_LORA_TRAIN = re.compile(
    rf"^Iter (\d+): loss {_NUMBER}, .*\blr {_NUMBER}, .*\bpeak_mem {_NUMBER}GB$"
)
_GRPO_ITER = re.compile(r"^Iter (\d+):$")
_GRPO_LINES = {
    "loss": re.compile(rf"^Loss: {_NUMBER}$"),
    "reward": re.compile(rf"^Total Rewards:\s+μ={_NUMBER},"),
    "learning_rate": re.compile(rf"^Learning Rate: {_NUMBER}$"),
    "memory": re.compile(rf"^Memory: {_NUMBER}GB$"),
}
_ROW = dict.fromkeys(
    (
        "step",
        "max_steps",
        "epoch",
        "loss",
        "learning_rate",
        "grad_norm",
        "tokens_per_second",
        "elapsed_s",
        "eta_s",
        "memory_gib",
        "eval_loss",
        "reward",
    )
)


def mlx_cannot_check(pack: str) -> str:
    return f"run the {pack} check"


def joined(items: list[str], last: str) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} {last} {items[-1]}"


def mlx_refusal(asked: list[tuple[str, str, str, str]], *, engine: str, ends: str) -> str:
    shown: dict[str, list[str]] = {}
    ways: dict[str, list[str]] = {}
    for what, written, verb, name in asked:
        shown.setdefault(what, [])
        ways.setdefault(verb, [])
        if written not in shown[what]:
            shown[what].append(written)
        if name not in ways[verb]:
            ways[verb].append(name)
    cannot = joined([f"{what} ({', '.join(forms)})" for what, forms in shown.items()], "or")
    keep = " and ".join(f"{verb} {joined(names, 'and')}" for verb, names in ways.items())
    return (
        f"The Mac engine cannot {cannot}. {engine} to train with the general engine, or {keep}"
        f" to keep the Mac engine. {ends}"
    )


def mlx_key_notes(recipe: ApplianceRecipe) -> list[str]:
    settings = recipe.trainer_settings
    notes: list[str] = []
    optim = getattr(settings, "optim", None)
    if optim and optim not in ("adamw",):
        notes.append(
            (
                f"training.optim={optim!r} mapped to MLX native optimizer "
                f"{_OPTIM_MAP.get(optim, 'adamw')!r} on unified memory"
            )
        )
    if getattr(settings, "lr_scheduler_type", None) == "cosine_with_restarts":
        notes.append("training.lr_scheduler_type='cosine_with_restarts' mapped to MLX 'cosine'")
    for key, note in MLX_IGNORED_KEYS.items():
        val = getattr(settings, key, None)
        if val in (None, False, "", "none", (), []):
            continue
        if (
            key == "report_to"
            and isinstance(val, (tuple, list))
            and all(str(x).strip().lower() in ("", "none") for x in val)
        ):
            continue
        notes.append(f"training.{key}: {note}")
    return notes


def _common_prefix_len_ids(a: list[int], b: list[int]) -> int:
    idx = 0
    lim = min(len(a), len(b))
    while idx < lim and a[idx] == b[idx]:
        idx += 1
    return idx


def _truncate_preference_pair(
    prompt_ids: list[int],
    chosen_ids: list[int],
    rejected_ids: list[int],
    max_seq_length: int | None,
) -> tuple[list[int], list[int], int] | None:
    """Truncate a DPO/ORPO preference pair while preserving ONE shared conditioning prompt."""
    shared_plen = min(
        _common_prefix_len_ids(prompt_ids, chosen_ids),
        _common_prefix_len_ids(prompt_ids, rejected_ids),
    )
    shared_prompt = chosen_ids[:shared_plen]
    c_ans = chosen_ids[shared_plen:]
    r_ans = rejected_ids[shared_plen:]
    if not c_ans or not r_ans:
        return None
    if not max_seq_length:
        kp = list(shared_prompt)
        kc = list(c_ans)
        kr = list(r_ans)
    else:
        if max_seq_length < 2:
            return None
        max_ans = max(len(c_ans), len(r_ans))
        if shared_plen + max_ans <= max_seq_length:
            kp = list(shared_prompt)
            kc = list(c_ans)
            kr = list(r_ans)
        else:
            max_prompt = max_seq_length - min(max_ans, max(1, max_seq_length // 2))
            kp = (
                []
                if max_prompt <= 0
                else list(
                    shared_prompt[-max_prompt:] if shared_plen > max_prompt else shared_prompt
                )
            )
            ans_budget = max_seq_length - len(kp)
            if ans_budget < 1:
                return None
            kc = list(c_ans[:ans_budget])
            kr = list(r_ans[:ans_budget])
    out_c = kp + kc
    out_r = kp + kr
    plen = len(kp)
    return (
        None
        if (len(out_c) < 2 or len(out_r) < 2 or plen >= len(out_c) or plen >= len(out_r))
        else (out_c, out_r, plen)
    )


def _filter_sft_example(
    full_ids: list[int], offset: int, *, mask_prompt: bool, max_seq_length: int | None
) -> tuple[list[int], int] | None:
    if len(full_ids) < 2:
        return None
    eff_len = min(len(full_ids), max_seq_length) if max_seq_length else len(full_ids)
    if eff_len < 2:
        return None
    clean_off = max(0, int(offset)) if mask_prompt else 0
    return None if (mask_prompt and clean_off >= eff_len) else (full_ids, clean_off)


def _pack_sft_batch_arrays(
    batch_items: list[tuple[list[int], int]], max_seq_length: int
) -> tuple[Any, list[tuple[int, int]]]:
    import numpy as np

    batch = [item[0] for item in batch_items]
    offsets = [int(item[1]) for item in batch_items]
    lengths = [len(x) for x in batch]
    pad_to = 32
    max_len = min(1 + pad_to * ((max(lengths) + pad_to - 1) // pad_to), max_seq_length)
    arr = np.zeros((len(batch_items), max_len), np.int32)
    bounds: list[tuple[int, int]] = []
    for j, seq in enumerate(batch):
        trunc = min(lengths[j], max_seq_length)
        arr[j, :trunc] = seq[:trunc]
        end = max(1, trunc - 1)
        off = max(0, offsets[j])
        bounds.append((off if off < trunc else (end + 1), end))
    return arr, bounds


def mlx_missing(recipe: ApplianceRecipe | None = None) -> ActuatorRefusal | None:
    from actuator import engine

    refused = engine.unavailable("mlx")
    if refused is not None:
        return refused
    if (
        recipe is not None
        and recipe.transform.kind in LORA_KINDS
        and importlib.util.find_spec("mlx_lm_lora") is None
    ):
        return ActuatorRefusal(
            (
                "The Mac engine (training.engine: mlx) trains DPO, ORPO and GRPO with "
                "mlx-lm-lora, which is not installed. Install it with: "
                f"{install_command('mlx')}. Nothing was run."
            ),
            code="engine_missing",
            facts={"engine": "mlx", "for": engine.for_words(), "part": True},
            remedies=({"addon": engine.ADDON}, {"command": engine.command()}),
        )
    return None


def _check_dataset_for_mlx(recipe: ApplianceRecipe, kind: str, *, read_hub: bool) -> str | None:
    from actuator.data.rows import clean_chat_template_kwargs, split_parts, validate

    parts = split_parts(recipe.transform.dataset)
    if parts is None:
        return None
    settings = recipe.trainer_settings
    train, (batch, _) = validate(parts["train"]), _batches(recipe)
    dev_read = validate(parts["dev"]) if "dev" in parts else None
    for read in (train, *((dev_read,) if dev_read is not None else ())):
        if any(clean_chat_template_kwargs(r.get("chat_template_kwargs")) for r in read.rows):
            return (
                "The Mac engine (training.engine: mlx) does not consume per-row "
                "chat_template_kwargs during training, so training and held-out evaluation "
                "would disagree. Remove the chat_template_kwargs column from your dataset or "
                "train with training.engine: actuator or trl."
            )
    if train.images:
        return (
            "The Mac engine (training.engine: mlx) trains text with mlx-lm, and these rows "
            "carry images. Train them with training.engine: actuator or trl, which train an "
            "image-text model on them."
        )
    if len(train.rows) < batch:
        from actuator.recipes.schema import GRPO_NUM_GENERATIONS

        what = (
            (
                f"{batch} prompts: training.per_device_train_batch_size × "
                f"training.gradient_accumulation_steps answers, {GRPO_NUM_GENERATIONS} to "
                "each prompt"
            )
            if kind == "grpo"
            else f"training.per_device_train_batch_size: {batch}"
        )
        return (
            f"Your training part has {len(train.rows)} examples, fewer than one batch ({what}"
            "), and the Mac engine trains on whole batches only. Add examples, lower the "
            "batch size, or train with training.engine: trl."
        )
    schedule = settings.lr_scheduler_type or "linear"
    if schedule not in SCHEDULES:
        return (
            f"training.lr_scheduler_type: {schedule} has no counterpart in mlx-lm, so the Mac "
            f"engine cannot train with it. Use {', '.join(SCHEDULES)}, or train with "
            "training.engine: trl."
        )
    if kind in LORA_KINDS:
        for part_name, read in [
            ("training", train),
            *(("development", dev_read) for _ in (1,) if dev_read is not None),
        ]:
            for num, row in enumerate(read.rows, start=1):
                if _lora_row(row, read.shape, kind=kind) is None:
                    if kind == "grpo":
                        return (
                            "The Mac engine (training.engine: mlx) trains GRPO with "
                            "mlx-lm-lora, which reads each example as one user message after "
                            f"an optional system message, without tools. Example {num} of "
                            f"your {part_name} part is not one of those. Train it with "
                            "training.engine: trl."
                        )
                    return (
                        f"The Mac engine (training.engine: mlx) trains {kind.upper()} on text "
                        "messages with non-empty prompt, chosen, and rejected turns. Example "
                        f"{num} of your {part_name} part is not one of those. Train it with "
                        "training.engine: trl."
                    )
    if train.shape == "text":
        return None
    from actuator.adapters.trl.appliance import _kept_as_written, has_chat_template

    try:
        templated = has_chat_template(recipe, read_hub=read_hub)
    except OSError:
        if not read_hub:
            return None
        raise
    if templated:
        if kind in LORA_KINDS and (
            _kept_as_written(recipe) if read_hub else _kept_as_written(recipe, read_hub=False)
        ):
            return (
                f"The prompts in your examples are already written with {recipe.model}'s chat "
                f"markup, and the Mac engine's {kind.upper()} trainer (mlx-lm-lora) always "
                "wraps prompts in the chat template a second time. Train them as written "
                "with training.engine: trl."
            )
        return None
    other = (
        (
            ", or train on the TRL engine (training.engine: trl), which trains prompt and "
            "completion rows as plain text"
        )
        if train.shape == "prompt-completion"
        else ""
    )
    return (
        "The Mac engine (training.engine: mlx) lays each example out with the model's chat "
        f"template, and {recipe.model} has none (a base model rather than a chat one). Choose "
        f"a chat (instruct) model{other}."
    )


def mlx_unavailable(recipe: ApplianceRecipe | None = None, *, read_hub: bool = True) -> str | None:
    """Return plain-English reason why the Mac engine cannot train here, or ``None``."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return (
            "The Mac engine (training.engine: mlx) runs on Apple Silicon Macs only, and this "
            f"machine is {platform.system()} on {platform.machine()}. Train with "
            "training.engine: actuator or trl."
        )
    if importlib.util.find_spec("mlx_lm") is None:
        return (
            "The Mac engine (training.engine: mlx) needs mlx-lm, which is not installed. "
            f"Install it with: {install_command('mlx')}"
        )
    if recipe is None:
        return None
    kind = recipe.transform.kind
    if kind in LORA_KINDS and importlib.util.find_spec("mlx_lm_lora") is None:
        return (
            "The Mac engine (training.engine: mlx) trains DPO, ORPO and GRPO with "
            f"mlx-lm-lora, which is not installed. Install it with: {install_command('mlx')}"
        )
    refused = parts_refusal(recipe.model, read_hub=read_hub)
    if refused is not None:
        raise refused
    effective_mlx_export_mode(recipe, read_hub=read_hub)
    resume_spec = getattr(recipe.trainer_settings, "resume_from_checkpoint", None)
    if (resume_spec) is not None:
        _resolve_resume_checkpoint(
            resume_spec, recipe=recipe, accumulate=_batches(recipe)[1], read_hub=read_hub
        )
    experts = _experts(recipe.model, read_hub=read_hub)
    if experts is not None:
        return (
            f"The Mac engine (training.engine: mlx) cannot train {recipe.model}: it is a "
            f"mixture-of-experts model ({experts} in its config.json), which mlx-lm saves in "
            "a layout transformers cannot load, so the trained model could not be checked or "
            "exported. Train it with training.engine: trl."
        )
    bad_type = _unsupported_model_type(recipe.model, read_hub=read_hub)
    if bad_type is not None:
        return (
            f"The Mac engine (training.engine: mlx) does not support model_type {bad_type!r} "
            f"in {recipe.model}. Train it with training.engine: trl."
        )
    return _check_dataset_for_mlx(recipe, kind, read_hub=read_hub)


def _config(model: str, *, read_hub: bool = True) -> dict[str, Any] | None:
    from actuator.recipes.schema import hub_source

    source, revision = hub_source(model)
    local = Path(source).expanduser()
    if local.exists():
        path = local / "config.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    cached = try_to_load_from_cache(source, "config.json", revision=revision)
    if isinstance(cached, str):
        return json.loads(Path(cached).read_text(encoding="utf-8"))
    if not read_hub:
        return None
    return json.loads(
        Path(hf_hub_download(source, "config.json", revision=revision)).read_text(encoding="utf-8")
    )


def is_prequantized_mlx_config(config: Any) -> bool:
    if not isinstance(config, dict):
        return False
    for key, forbid_qm in (("quantization", False), ("quantization_config", True)):
        block = config.get(key)
        if not isinstance(block, dict) or not block or (forbid_qm and block.get("quant_method")):
            continue
        if any(k in block for k in ("bits", "group_size", "mode")) or any(
            isinstance(v, dict) and ("bits" in v or "group_size" in v) for v in block.values()
        ):
            return True
    return False


def is_prequantized_mlx_base(model: str, *, read_hub: bool = True) -> bool:
    try:
        cfg = _config(model, read_hub=read_hub)
    except OSError:
        return False
    return is_prequantized_mlx_config(cfg)


def _explicit_adapter_export_mode(recipe: ApplianceRecipe) -> str | None:
    fields_set = getattr(recipe, "model_fields_set", set())
    if "export_mode" in fields_set and recipe.export_mode in ("adapter", "lora-gguf"):
        return str(recipe.export_mode)
    exp = getattr(recipe, "export", None)
    if exp is not None:
        if (
            hasattr(exp, "model_fields_set")
            and "format" in exp.model_fields_set
            and exp.format in ("adapter", "lora-gguf")
        ):
            return str(exp.format)
        if isinstance(exp, Mapping) and exp.get("format") in ("adapter", "lora-gguf"):
            return str(exp["format"])
    return None


def _explicit_adapter_export(recipe: ApplianceRecipe) -> bool:
    return _explicit_adapter_export_mode(recipe) is not None


def effective_mlx_export_mode(recipe: ApplianceRecipe, *, read_hub: bool = True) -> str:
    """Resolve effective MLX export format (``'adapter'`` or ``'merged'``) with 4-bit guard."""
    if recipe.transform.merge_back is not None:
        raise ActuatorRefusal(
            (
                "transform.merge_back blends merged 16-bit weights back toward the base via "
                "mergekit, which the Mac engine (training.engine: mlx) does not run. Remove "
                "transform.merge_back (and run `actuator merge` afterwards on a merged "
                "export), or train with training.engine: trl (with the [merge] extra "
                "installed). Nothing was trained."
            ),
            code="mlx_merge_back_unsupported",
            facts={
                "engine": "mlx",
                "merge_back_method": recipe.transform.merge_back.method,
                "merge_back_weight": recipe.transform.merge_back.weight,
            },
            remedies=(
                {"note": "Remove transform.merge_back and blend afterwards with `actuator merge`"},
                {"flag": "--engine trl"},
            ),
        )
    if is_prequantized_mlx_base(recipe.model, read_hub=read_hub):
        explicit = _explicit_adapter_export_mode(recipe)
        if explicit is not None:
            raise ActuatorRefusal(
                (
                    f"model: {recipe.model} is a pre-quantized MLX checkpoint (config.json "
                    f"declares MLX quantization), so --export {explicit} (export_mode: "
                    f"{explicit}) cannot produce a portable PEFT or GGUF LoRA adapter. Use "
                    "--export merged (export_mode: merged) to fuse and dequantize into "
                    "export-native/, or train a 16-bit Hugging Face base model with "
                    "quantization: affine4. Nothing was exported."
                ),
                code="compat_conflict",
                facts={"model": recipe.model, "export_mode": explicit, "prequantized_mlx": True},
                remedies=(
                    {"flag": "--export merged"},
                    {"note": "or use a 16-bit Hugging Face base model with quantization: affine4"},
                ),
            )
        return "merged"
    return "merged" if recipe.export_mode == "merged" else "adapter"


def parts_refusal(model: str, *, read_hub: bool = True) -> ActuatorRefusal | None:
    config = _config(model, read_hub=read_hub)
    if config is None:
        return None
    found: list[tuple[str, str]] = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if k in _PARTS and v is not None:
                    found.append((path + k, _PARTS[k]))
                walk(v, f"{path}{k}.")
        elif isinstance(node, list):
            for v in node:
                walk(v, path)

    walk(config, "")
    if not found:
        return None
    parts = [p for p in _PARTS.values() if any(p == s for _, s in found)]
    keys = " and ".join(k for k, _ in found)
    return ActuatorRefusal(
        (
            f"{model} has {' and '.join(parts)} parts beside its language model ({keys} in "
            "its config.json), and the Mac engine (training.engine: mlx) trains the language "
            "model alone, so the trained model could not be scored or exported. Choose a "
            "text model, train this one on a computer with an NVIDIA GPU, or train it on "
            "this Mac with --engine trl (training.engine: trl). The model was not downloaded."
        ),
        code="model_parts_unsupported",
        facts={"model": model, "parts": parts},
        remedies=({"choose": "model"},),
    )


def _mlx_lm_remapping(roots: list[str]) -> dict[str, str]:
    for loc in roots:
        utils_path = Path(loc) / "utils.py"
        if not utils_path.is_file():
            continue
        try:
            tree = ast.parse(utils_path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError):
            continue
        for node in tree.body:
            val = (
                node.value
                if (
                    isinstance(node, ast.Assign)
                    and any(
                        isinstance(t, ast.Name) and t.id == "MODEL_REMAPPING" for t in node.targets
                    )
                )
                else node.value
                if (
                    isinstance(node, ast.AnnAssign)
                    and isinstance(node.target, ast.Name)
                    and node.target.id == "MODEL_REMAPPING"
                )
                else None
            )
            if val is not None:
                try:
                    parsed = ast.literal_eval(val)
                except (ValueError, TypeError):
                    parsed = None
                return (
                    {k: v for k, v in parsed.items() if isinstance(k, str) and isinstance(v, str)}
                    if isinstance(parsed, dict)
                    else {}
                )
    return {}


def _mlx_lm_has_module(roots: list[str], name: str) -> bool:
    return name.isidentifier() and any(
        (Path(loc) / "models" / f"{name}.py").is_file()
        or (Path(loc) / "models" / name / "__init__.py").is_file()
        for loc in roots
    )


def _unsupported_model_type(model: str, *, read_hub: bool = True) -> str | None:
    config = _config(model, read_hub=read_hub)
    mtype = config.get("model_type") if isinstance(config, dict) else None
    if not isinstance(mtype, str) or not mtype:
        return None
    spec = importlib.util.find_spec("mlx_lm")
    if spec is None or not spec.submodule_search_locations:
        return None
    roots = list(spec.submodule_search_locations)
    if _mlx_lm_has_module(roots, mtype) or _mlx_lm_has_module(
        roots, _mlx_lm_remapping(roots).get(mtype, mtype)
    ):
        return None
    return mtype


def _experts(model: str, *, read_hub: bool = True) -> str | None:
    config = _config(model, read_hub=read_hub)
    if config is None:
        return None
    for block in (config, config.get("text_config") or {}):
        for key in _EXPERT_KEYS:
            if isinstance(block.get(key), int) and block[key] > 0:
                return f"{key}: {block[key]}"
    return None


def _build_mlx_train_config(
    recipe: ApplianceRecipe, ctx: dict[str, Any]
) -> tuple[dict[str, Any], list[str] | None, bool | None, float | None, dict[str, Any] | None]:
    from actuator.recipes.schema import GRPO_NUM_GENERATIONS, training_defaults

    kind = recipe.transform.kind
    settings = recipe.trainer_settings
    lora = recipe.lora
    weight_decay = settings.weight_decay or 0.0
    optim_name = _OPTIM_MAP.get(settings.optim or "adamw", "adamw")
    optim_cfg = (
        {
            "adamw": {
                "betas": [0.9, 0.999],
                "eps": 1e-8,
                "weight_decay": weight_decay,
                "bias_correction": True,
            }
        }
        if optim_name == "adamw"
        else ({"sgd": {"weight_decay": weight_decay}} if optim_name == "sgd" else {})
    )
    config: dict[str, Any] = {
        "model": str(ctx["base"]),
        "train": True,
        "test": False,
        "data": str(ctx["data"]),
        "num_layers": -1,
        "lora_parameters": {"rank": lora.r, "scale": lora.alpha / lora.r, "dropout": lora.dropout},
        "batch_size": ctx["batch"],
        "iters": ctx["remaining_iters"],
        "learning_rate": settings.learning_rate,
        "lr_schedule": ctx["schedule"],
        "optimizer": optim_name,
        "optimizer_config": optim_cfg,
        "grad_checkpoint": bool(settings.gradient_checkpointing),
        "seed": recipe.run.seed,
        "adapter_path": str(ctx["adapters"]),
        "save_every": ctx["save_every"],
        "steps_per_report": REPORT_EVERY * ctx["accumulate"],
        "steps_per_eval": EVAL_EVERY * ctx["accumulate"],
        "val_batches": VAL_BATCHES,
        "resume_adapter_file": ctx["resume_file"],
    }
    if kind == "sft":
        mask_prompt = ctx["train_shape"] == "prompt-completion" or (
            ctx["train_shape"] == "messages" and settings.assistant_only_loss is not False
        )
        sft_tkw = (
            {"enable_thinking": bool(settings.enable_thinking)}
            if settings.enable_thinking is not None
            else None
        )
        config.update(
            fine_tune_type="lora",
            mask_prompt=mask_prompt,
            max_seq_length=settings.max_length,
            grad_accumulation_steps=ctx["accumulate"],
            report_to=None,
            project_name=None,
        )
        return config, None, mask_prompt, None, sft_tkw
    beta = (
        settings.beta
        if settings.beta is not None
        else training_defaults(kind, lora=True)["training.beta"][0]
    )
    config.update(train_type="lora", train_mode=kind, beta=beta, fuse=False)
    if ctx["resume_spec"] is not None and ctx["resumed_step"] > 0:
        config["seed"] = recipe.run.seed + ctx["resumed_step"]
    command = [
        "mlx_lm_lora.train",
        "--config",
        str(ctx["config_path"]),
        "--gradient-accumulation-steps",
        str(ctx["accumulate"]),
    ]
    if kind == "grpo":
        rewards = ctx["work"] / "rewards.py"
        spec = str(recipe.transform.reward)
        rewards.write_text(_REWARDS.format(spec=spec), encoding="utf-8")
        config.update(
            reward_functions=",".join(_reward_names(spec)), reward_functions_file=str(rewards)
        )
        command += [
            "--group-size",
            str(GRPO_NUM_GENERATIONS),
            "--temperature",
            "1.0",
            "--max-completion-length",
            str(settings.max_length),
            "--grpo-loss-type",
            "bnpo",
        ]
    else:
        config["max_seq_length"] = settings.max_length
    return config, command, None, beta, None


def _build_mlx_readback(recipe: ApplianceRecipe, ctx: dict[str, Any]) -> dict[str, Any]:
    from actuator.recipes.schema import GRPO_NUM_GENERATIONS

    kind = recipe.transform.kind
    settings = recipe.trainer_settings
    lora = recipe.lora
    trainer = "mlx-lm" if kind == "sft" else "mlx-lm-lora"
    unmeasured = {
        "tokens_seen": (
            "mlx-lm counts only the tokens its loss is taken on, and prints them rounded to "
            "hundreds (cli_ui.py:215)"
        )
        if kind == "sft"
        else "mlx-lm-lora prints no running count of the tokens it trained on"
    }
    if ctx["last"] is None:
        unmeasured["steps"] = f"no line of {trainer}'s output matched its loss report"
    versions = {
        "mlx": version("mlx"),
        "mlx-lm": version("mlx-lm"),
        **({"mlx-lm-lora": version("mlx-lm-lora")} if kind != "sft" else {}),
    }
    optim_name = _OPTIM_MAP.get(settings.optim or "adamw", "adamw")
    rb: dict[str, Any] = {
        "training_engine": "mlx",
        "export_mode": ctx["eff_export"],
        "base_model": ctx["pinned_model_spec"],
        **(
            {"base_model_revision": ctx["resolved_revision"]}
            if ctx["resolved_revision"] is not None
            else {}
        ),
        "versions": versions,
        "method": kind,
        "learning_rate": settings.learning_rate,
        "lr_scheduler_type": settings.lr_scheduler_type or "linear",
        "warmup_ratio": settings.warmup_ratio or 0.0,
        "warmup_steps": ctx["warmup"],
        "weight_decay": settings.weight_decay or 0.0,
        "max_length": settings.max_length,
        "per_device_train_batch_size": settings.per_device_train_batch_size,
        "gradient_accumulation_steps": settings.gradient_accumulation_steps,
        "steps": None
        if ctx["last"] is None
        else ctx["resumed_step"] + ctx["last"] // ctx["accumulate"],
        "max_steps": ctx["total_steps"],
        "iters": ctx["total_iters"],
        "seed": recipe.run.seed,
        "optim": optim_name,
        "optimizer_class": (
            f"mlx.optimizers.{optim_name.upper() if optim_name == 'sgd' else optim_name.title()}"
        ),
        "gradient_checkpointing": bool(settings.gradient_checkpointing),
        "quantization": ctx["quantization"],
        "save_steps": ctx["save_steps"] if ctx["has_checkpoints"] else None,
        "save_total_limit": ctx["save_total_limit"],
        "resume_from_checkpoint": ctx["resume_spec"],
        "stopped": {"by": "stop_request", "step": ctx["stopped_at"]}
        if ctx["stopped_at"] is not None
        else None,
        "notes": mlx_key_notes(recipe),
        "device": "mps",
        "lora": {
            "r": lora.r,
            "alpha": lora.alpha,
            "dropout": lora.dropout,
            "targets": lora.targets,
            "scale": lora.alpha / lora.r,
            "num_layers": -1,
        },
        "tokens_seen": None,
        "train_runtime_s": round(ctx["runtime"], 3),
        "unmeasured": unmeasured,
    }
    if ctx["resume_spec"] is not None and ctx["optimizer_state"] is not None:
        rb["optimizer_state"] = ctx["optimizer_state"]
    if ctx["resume_spec"] is not None and ctx["batch_order"] is not None:
        rb["batch_order"] = ctx["batch_order"]
    if kind == "sft":
        rb["mask_prompt"] = ctx["mask_prompt"]
    else:
        rb["beta"] = ctx["beta"]
    if kind == "grpo":
        rb["num_generations"] = GRPO_NUM_GENERATIONS
    return rb


def train_to_artifact(recipe: ApplianceRecipe, out_dir: Path) -> tuple[Path, dict[str, Any]]:
    """Train ``recipe`` with mlx-lm (SFT) or mlx-lm-lora (DPO, ORPO, GRPO) and export."""
    from actuator.adapters.trl.methods import pinned_snapshot
    from actuator.data.rows import split_parts, validate
    from actuator.recipes.pipeline import ADAPTER_DIR, SCORED_EXPORT
    from actuator.recipes.plan import resolve_auto_lr_recipe

    caller_recipe = recipe
    recipe = resolve_auto_lr_recipe(recipe, gpus=1)
    reason = mlx_unavailable(recipe)
    if reason is not None:
        raise ActuatorRefusal(f"{reason} Nothing was trained.")
    eff_export = effective_mlx_export_mode(recipe)
    prequant = is_prequantized_mlx_base(recipe.model)
    parts = split_parts(recipe.transform.dataset)
    if parts is None:
        raise ActuatorDefect(
            (
                f"the mlx engine was started on {recipe.transform.dataset}, which is not a "
                "data-step split"
            )
        )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kind = recipe.transform.kind
    settings = recipe.trainer_settings
    batch, accumulate = _batches(recipe)
    train = validate(parts["train"], kind)
    dev = validate(parts["dev"], kind) if "dev" in parts else None
    schedule, warmup = _schedule(recipe)
    existing_eff = (
        (caller_recipe.original_sources.get("model") or {}).get("effective")
        if getattr(caller_recipe, "original_sources", None)
        else None
    )
    model = pinned_snapshot(existing_eff or recipe.model, MLX_WEIGHTS)
    pinned_spec, resolved_rev = _resolved_model_spec(recipe.model, model)
    if (
        resolved_rev is not None
        and not getattr(caller_recipe, "original_sources", None)
        and isinstance(getattr(caller_recipe, "_original_sources", None), dict)
    ):
        from actuator.recipes.schema import hub_source

        src_repo, _ = hub_source(caller_recipe.model)
        rec = {
            "declared": caller_recipe.model,
            "effective": pinned_spec,
            "identity": f"hub:{src_repo}@{resolved_rev}",
            "kind": "hub",
            "revision": resolved_rev,
        }
        caller_recipe._original_sources["model"] = rec
        if caller_recipe.tokenizer is None:
            caller_recipe._original_sources.setdefault("tokenizer", dict(rec))
    resume_spec = getattr(settings, "resume_from_checkpoint", None)
    resume_file, resumed_step, resumed_iter, resume_opt = _resolve_resume_checkpoint(
        resume_spec,
        recipe=recipe,
        accumulate=accumulate,
        model_snapshot=model,
        model_spec_override=pinned_spec,
        read_hub=True,
    )
    total_steps = recipe.budget.steps
    total_iters = recipe.budget.steps * accumulate
    remaining_steps = max(0, total_steps - resumed_step)
    remaining_iters = remaining_steps * accumulate
    trainer = "mlx-lm" if kind == "sft" else "mlx-lm-lora"
    as_written_fn = None
    if kind == "sft" and train.shape == "prompt-completion":
        from actuator.adapters.trl.appliance import _kept_as_written, _say_templated, as_written

        _say_templated(recipe)
        if _kept_as_written(recipe):
            as_written_fn = lambda prompt: as_written(recipe, prompt)

    save_steps = getattr(settings, "save_steps", None)
    has_ckpts = isinstance(save_steps, int) and save_steps > 0
    ckpt_dir = out_dir / CHECKPOINTS_DIR if has_ckpts else None
    save_limit = getattr(settings, "save_total_limit", None) if has_ckpts else None
    stopped_at = optimizer_state = batch_order = None
    artifact = out_dir / (ADAPTER_DIR if eff_export == "adapter" else SCORED_EXPORT)

    try:
        with tempfile.TemporaryDirectory(prefix=f"actuator-{recipe.run.id}-mlx-") as scratch:
            work = Path(scratch)
            data = work / "data"
            adapters = work / "adapters"
            data.mkdir()
            _write_rows(data / "train.jsonl", train, kind, as_written=as_written_fn)
            if dev is not None and len(dev.rows) >= batch:
                _write_rows(data / "valid.jsonl", dev, kind, as_written=as_written_fn)
            base = model
            quantization = None
            if prequant:
                base_cfg = _config(str(model), read_hub=False) or {}
                quantization = base_cfg.get("quantization") or base_cfg.get("quantization_config")
            elif recipe.quantization == "affine4" and remaining_steps > 0:
                base = work / "base-4bit"
                _run(
                    "mlx-lm's convert",
                    [
                        "mlx_lm.cli",
                        "convert",
                        "--hf-path",
                        str(model),
                        "--mlx-path",
                        str(base),
                        *QUANTIZE,
                    ],
                )
                quantization = json.loads((base / "config.json").read_text(encoding="utf-8"))[
                    "quantization"
                ]
            cfg_path = work / "lora_config.yaml"
            cfg, command, mask_prompt, beta, sft_tkw = _build_mlx_train_config(
                recipe,
                {
                    "base": base,
                    "data": data,
                    "adapters": adapters,
                    "work": work,
                    "config_path": cfg_path,
                    "batch": batch,
                    "accumulate": accumulate,
                    "remaining_iters": remaining_iters,
                    "schedule": schedule,
                    "save_every": int(save_steps) * accumulate
                    if has_ckpts
                    else remaining_iters + 1,
                    "resume_file": resume_file,
                    "resume_spec": resume_spec,
                    "resumed_step": resumed_step,
                    "train_shape": train.shape,
                },
            )
            cfg_path.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
            if remaining_steps == 0 and resume_file is not None:
                adapters.mkdir(parents=True, exist_ok=True)
                rp = Path(resume_file)
                shutil.copy2(rp, adapters / "adapters.safetensors")
                shutil.copy2(rp.parent / "adapter_config.json", adapters / "adapter_config.json")
                last = 0
                runtime = 0.0
                stopped_at = None
                optimizer_state = "not_used"
            elif kind == "sft":
                status_p = work / "train_status.json"
                spec_p = work / "sft_spec.json"
                spec_p.write_text(
                    json.dumps(
                        {
                            "config_path": str(cfg_path),
                            "stop_file": str(out_dir / STOP_FILE),
                            "checkpoints_dir": str(ckpt_dir) if ckpt_dir else None,
                            "save_total_limit": save_limit,
                            "accumulate": accumulate,
                            "step_offset": resumed_step,
                            "iter_offset": resumed_iter,
                            "max_steps": total_steps,
                            "model_spec": pinned_spec,
                            "optimizer_state_path": str(resume_opt) if resume_opt else None,
                            "status_path": str(status_p),
                            "template_kwargs": sft_tkw,
                        },
                        indent=1,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                last, runtime, stopped_at, optimizer_state = _train(
                    [str(spec_p)],
                    out_dir / "metrics.jsonl",
                    trainer=trainer,
                    iters=remaining_iters,
                    accumulate=accumulate,
                    per_epoch=len(train.rows) // batch,
                    worker_mode="sft",
                    step_offset=resumed_step,
                    iter_offset=resumed_iter,
                    total_iters=total_iters,
                    status_path=status_p,
                )
            else:
                last, runtime, stopped_at, _ = _train(
                    command or [],
                    out_dir / "metrics.jsonl",
                    trainer=trainer,
                    iters=remaining_iters,
                    accumulate=accumulate,
                    per_epoch=len(train.rows) // batch,
                    worker_mode="module",
                    step_offset=resumed_step,
                    iter_offset=resumed_iter,
                    total_iters=total_iters,
                    adapters_dir=adapters,
                    checkpoints_dir=ckpt_dir,
                    save_total_limit=save_limit,
                    kind=kind,
                    model_spec=pinned_spec,
                    optimizer_name=_OPTIM_MAP.get(settings.optim or "adamw", "adamw"),
                    multiturn_pref=(kind in ("dpo", "orpo")),
                    enable_thinking=settings.enable_thinking,
                )
                if resume_spec is not None:
                    optimizer_state = "restarted"
                    batch_order = "reseeded" if resumed_step > 0 else None
            if eff_export == "adapter":
                mlx_to_peft_adapter(
                    adapters,
                    model,
                    artifact,
                    base_model_id=pinned_spec,
                    lora_r=recipe.lora.r,
                    lora_alpha=recipe.lora.alpha,
                    lora_dropout=recipe.lora.dropout,
                    num_layers=int(cfg.get("num_layers", -1)),
                    spec=pinned_spec,
                )
            else:
                _run(
                    "mlx-lm's fuse",
                    [
                        "mlx_lm.cli",
                        "fuse",
                        "--model",
                        str(model),
                        "--adapter-path",
                        str(adapters),
                        "--save-path",
                        str(artifact),
                        "--dequantize",
                    ],
                )
        if eff_export == "merged":
            foreign = _foreign_layout(model, artifact, pinned_spec)
            if foreign is not None:
                raise ActuatorRefusal(foreign)
            verify_safetensors_finite(artifact)
    except BaseException:
        shutil.rmtree(artifact, ignore_errors=True)
        raise

    return artifact, _build_mlx_readback(
        recipe,
        {
            "eff_export": eff_export,
            "pinned_model_spec": pinned_spec,
            "resolved_revision": resolved_rev,
            "warmup": warmup,
            "last": last,
            "resumed_step": resumed_step,
            "accumulate": accumulate,
            "total_steps": total_steps,
            "total_iters": total_iters,
            "quantization": quantization,
            "save_steps": save_steps,
            "has_checkpoints": has_ckpts,
            "save_total_limit": save_limit,
            "resume_spec": resume_spec,
            "stopped_at": stopped_at,
            "runtime": runtime,
            "optimizer_state": optimizer_state,
            "batch_order": batch_order,
            "mask_prompt": mask_prompt,
            "beta": beta,
        },
    )


def _batches(recipe: ApplianceRecipe) -> tuple[int, int]:
    s = recipe.trainer_settings
    batch = s.per_device_train_batch_size
    acc = s.gradient_accumulation_steps
    if recipe.transform.kind == "grpo":
        from actuator.recipes.schema import GRPO_NUM_GENERATIONS

        return batch * acc // GRPO_NUM_GENERATIONS, 1
    return batch, acc


def _schedule(recipe: ApplianceRecipe) -> tuple[dict[str, Any] | None, int]:
    from actuator.recipes.plan import resolve_auto_lr_recipe

    recipe = resolve_auto_lr_recipe(recipe, gpus=1)
    s = recipe.trainer_settings
    steps = recipe.budget.steps
    name = (
        "cosine"
        if (s.lr_scheduler_type or "linear") == "cosine_with_restarts"
        else (s.lr_scheduler_type or "linear")
    )
    warmup = math.ceil(steps * (s.warmup_ratio or 0.0))
    lr = s.learning_rate
    if name == "constant" or (name == "constant_with_warmup" and not warmup):
        return None, 0
    decay = max(1, steps - warmup - 1) if warmup else steps
    fn, args = {
        "linear": ("linear_schedule", [lr, 0.0, decay]),
        "cosine": ("cosine_decay", [lr, decay, 0.0]),
        "constant_with_warmup": ("linear_schedule", [lr, lr, 1]),
    }[name]
    return {
        "name": fn,
        "arguments": args,
        **({"warmup": warmup, "warmup_init": 0.0} if warmup else {}),
    }, warmup


def _write_rows(path: Path, read: Validated, kind: str, *, as_written: Any = None) -> None:
    from actuator.data.rows import conversational

    with path.open("w", encoding="utf-8") as stream:
        for row in read.rows:
            if kind != "sft":
                row = _lora_row(row, read.shape, kind=kind)
            elif (
                as_written is not None
                and isinstance(row.get("prompt"), str)
                and isinstance(row.get("completion"), str)
            ):
                row = {
                    "_actuator_raw_prompt": as_written(row["prompt"]),
                    "_actuator_raw_completion": row["completion"],
                }
            else:
                row = conversational(row, read.shape)
                if isinstance(row.get("prompt"), list) and isinstance(row.get("completion"), list):
                    row = {
                        **{k: v for k, v in row.items() if k not in ("prompt", "completion")},
                        "messages": [*row["prompt"], *row["completion"]],
                    }
            stream.write(json.dumps(row) + "\n")


def _text_turns(turns: Any) -> list[dict[str, Any]] | None:
    if not isinstance(turns, list) or not turns:
        return None
    cleaned: list[dict[str, Any]] = []
    for msg in turns:
        if not isinstance(msg, dict) or not isinstance(msg.get("role"), str) or not msg["role"]:
            return None
        if any(k in msg for k in ("images", "image", "audio", "videos", "video")):
            return None
        content = msg.get("content")
        has_extra = bool(msg.get("tool_calls")) or (
            isinstance(msg.get("reasoning_content"), str) and bool(msg["reasoning_content"])
        )
        if (content is None and not has_extra) or (
            content is not None and not isinstance(content, str)
        ):
            return None
        cleaned.append(dict(msg))
    return cleaned


def _lora_row(row: dict[str, Any], shape: str, *, kind: str | None = None) -> dict[str, Any] | None:
    from actuator.data.rows import conversational

    row = conversational(row, shape)
    if shape == "prompt-only" or kind == "grpo":
        turns = list(row.get("prompt") or ())
        system = turns.pop(0).get("content") if turns and turns[0].get("role") == "system" else None
        if (
            row.get("tools")
            or len(turns) != 1
            or turns[0].get("role") != "user"
            or not isinstance(turns[0].get("content"), str)
            or not isinstance(system, (str, type(None)))
        ):
            return None
        return {"prompt": turns[0]["content"], "system": system or "", "answer": "", "type": row}
    p_t = _text_turns(list(row.get("prompt") or ()))
    c_t = _text_turns(row.get("chosen"))
    r_t = _text_turns(row.get("rejected"))
    if p_t is None or c_t is None or r_t is None:
        return None
    out: dict[str, Any] = {"prompt_messages": p_t, "chosen_messages": c_t, "rejected_messages": r_t}
    if row.get("tools"):
        out["tools"] = row["tools"]
    if isinstance(row.get("preference_score"), (int, float)) and not isinstance(
        row.get("preference_score"), bool
    ):
        out["preference_score"] = float(row["preference_score"])
    return out


def grpo_rewards(spec: str) -> list[tuple[str, Any]]:
    built: list[tuple[Any, float]] = []

    def entry(number: int, name: str) -> Any:
        def reward(completions: list[str], types: list[dict[str, Any]], **_: Any) -> list[Any]:
            rows = list(types)
            if not built:
                from actuator.probes.reward import reward_functions

                funcs, weights = reward_functions(spec, rows, training=True)
                built.extend(zip(funcs, weights or [1.0] * len(funcs), strict=True))
            func, weight = built[number]
            keys = dict.fromkeys(k for r in rows for k in r)
            cols = {
                k: [r.get(k) for r in rows]
                for k in keys
                if k not in ("prompt", "completion", "completion_ids")
            }
            vals = func(
                prompts=[r["prompt"] for r in rows],
                completions=[[{"role": "assistant", "content": t}] for t in completions],
                **cols,
            )
            return [None if v is None else v * weight for v in vals]

        reward.__name__ = name
        return reward

    return [(n, entry(i, n)) for i, n in enumerate(_reward_names(spec))]


def _reward_names(spec: str) -> list[str]:
    return [f"actuator_reward_{i}" for i in range(spec.count(",") + 1)]


def _train(
    command: list[str],
    metrics: Path,
    *,
    trainer: str,
    iters: int,
    accumulate: int,
    per_epoch: int,
    **opts: Any,
) -> tuple[int | None, float, int | None, str | None]:
    """Run the MLX trainer worker, streaming ``metrics.jsonl`` rows and collecting checkpoints."""
    from actuator.adapters._time_left import TimeLeft

    worker_mode = str(opts.get("worker_mode") or "module")
    step_offset = int(opts.get("step_offset") or 0)
    iter_offset = int(opts.get("iter_offset") or 0)
    total = iters if opts.get("total_iters") is None else int(opts["total_iters"])
    max_steps = total // accumulate
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    if worker_mode == "module" and step_offset > 0:
        env["ACTUATOR_MLX_STEP_OFFSET"] = str(step_offset)
    if worker_mode == "module" and opts.get("multiturn_pref"):
        env["ACTUATOR_MLX_PREF_MULTITURN"] = "1"
    if worker_mode == "module" and opts.get("enable_thinking") is not None:
        env["ACTUATOR_MLX_ENABLE_THINKING"] = "1" if opts["enable_thinking"] else "0"
    full_cmd = [sys.executable, "-m", _TRAIN_WORKER, worker_mode, *command]
    started = time.monotonic()
    last = None
    block = {}
    promoted = set()
    reported = None
    left = TimeLeft(iter_offset, started)
    adp_dir = opts.get("adapters_dir")
    ckpt_dir = opts.get("checkpoints_dir")
    parent_collect = worker_mode == "module" and adp_dir is not None and ckpt_dir is not None

    with (
        tempfile.TemporaryFile() as stderr,
        metrics.open("a", encoding="utf-8", buffering=1) as out,
        subprocess.Popen(
            full_cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=stderr,
            encoding="utf-8",
            errors="replace",
            env=env,
        ) as proc,
    ):
        try:
            for line in proc.stdout:
                report = _report(line, block)
                if report is None:
                    continue
                done, values = report
                if values.get("loss") is not None:
                    last = done
                    reported = done if reported is None else max(reported, done)
                    if parent_collect:
                        _collect_scratch_checkpoints(
                            adp_dir,
                            ckpt_dir,
                            accumulate=accumulate,
                            step_offset=step_offset,
                            iter_offset=iter_offset,
                            max_steps=max_steps,
                            kind=opts.get("kind", "sft"),
                            model_spec=opts.get("model_spec"),
                            optimizer_name=opts.get("optimizer_name"),
                            save_total_limit=opts.get("save_total_limit"),
                            promoted=promoted,
                            max_ready_iter=reported,
                        )
                now = time.monotonic()
                total_done = iter_offset + done
                left.update(total_done, now)
                out.write(
                    json.dumps(
                        {
                            **_ROW,
                            "step": step_offset + done // accumulate,
                            "max_steps": max_steps,
                            "epoch": round(total_done / per_epoch, 4),
                            "elapsed_s": round(now - started, 1),
                            "eta_s": left.eta(total_done, total, now),
                            **values,
                        }
                    )
                    + "\n"
                )
        except BaseException:
            proc.kill()
            raise
        if proc.wait() != 0:
            stderr.seek(0)
            raise _child_failure(
                f"{trainer}'s training", proc.returncode, stderr.read().decode("utf-8", "replace")
            )
        if parent_collect:
            _collect_scratch_checkpoints(
                adp_dir,
                ckpt_dir,
                accumulate=accumulate,
                step_offset=step_offset,
                iter_offset=iter_offset,
                max_steps=max_steps,
                kind=opts.get("kind", "sft"),
                model_spec=opts.get("model_spec"),
                optimizer_name=opts.get("optimizer_name"),
                save_total_limit=opts.get("save_total_limit"),
                promoted=promoted,
                max_ready_iter=None,
            )
        runtime = time.monotonic() - started
        stopped_at = None
        opt_state = None
        status_p: Path | None = opts.get("status_path")
        if status_p is not None and status_p.is_file():
            try:
                status = json.loads(status_p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                status = {}
            if isinstance(status.get("optimizer_state"), str):
                opt_state = status["optimizer_state"]
            completed = status.get("completed_iters")
            if status.get("stopped_early") and isinstance(completed, int):
                stopped_at = int(
                    status.get("stopped_at_step") or (step_offset + completed // accumulate)
                )
                if last != completed:
                    out.write(
                        json.dumps(
                            {
                                **_ROW,
                                "step": stopped_at,
                                "max_steps": max_steps,
                                "epoch": round((iter_offset + completed) / per_epoch, 4),
                                "elapsed_s": round(runtime, 1),
                                "eta_s": None,
                            }
                        )
                        + "\n"
                    )
                last = completed
            elif last is None and isinstance(completed, int) and completed > 0:
                last = completed
    return last, runtime, stopped_at, opt_state


def _report(line: str, block: dict[str, float]) -> tuple[int, dict[str, Any]] | None:
    line = _ANSI.sub("", line).strip()
    m = _TRAIN.match(line)
    if m:
        return int(m[1]), {"loss": float(m[2])}
    m = _VAL.match(line) or _LORA_VAL.match(line)
    if m:
        return int(m[1]) - 1, {"eval_loss": float(m[2])}
    m = _LORA_TRAIN.match(line)
    if m:
        loss, rate, peak = (float(v) for v in m.groups()[1:])
        return int(m[1]), {
            "loss": loss,
            "learning_rate": rate,
            "memory_gib": round(peak * 1e9 / GIB, 2),
        }
    m = _GRPO_ITER.match(line)
    if m:
        block.clear()
        block["iteration"] = int(m[1])
        return None
    for key, pat in _GRPO_LINES.items():
        if "iteration" in block:
            m = pat.match(line)
            if m:
                block[key] = float(m[1])
                if key != "memory":
                    return None
                vals = {
                    "loss": block.get("loss"),
                    "learning_rate": block.get("learning_rate"),
                    "memory_gib": round(block["memory"] * 1e9 / GIB, 2),
                    "reward": block.get("reward"),
                }
                it = int(block["iteration"])
                block.clear()
                return it, vals
    return None


def _run(what: str, arguments: list[str]) -> None:
    done = subprocess.run(
        [sys.executable, "-m", _TRAIN_WORKER, "module", *arguments],
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        raise _child_failure(what, done.returncode, done.stderr)


def _child_failure(what: str, code: int, text: str) -> Exception:
    from actuator.errors import plain_error, refusal_record

    lines = text.strip().splitlines()
    try:
        sent = json.loads(lines[-1]) if lines else {}
        sentence = sent["refused"]
        record = sent.get("refusal") or {}
    except (ValueError, TypeError, KeyError, AttributeError):
        sentence = None
        record = {}
    if sentence is None:
        failure = RuntimeError(text)
        sentence = plain_error(failure)
        record = refusal_record(failure) if sentence is not None else {}
    if sentence is not None:
        return ActuatorRefusal(
            f"{sentence} Nothing was exported.",
            code=record.get("code"),
            facts=record.get("facts"),
            remedies=record.get("remedies", ()),
        )
    return ActuatorDefect(f"{what} exited {code}; its stderr ends: {text[-2000:]}")


def _tensor_names(directory: Path) -> set[str]:
    names: set[str] = set()
    for file in directory.glob("model*.safetensors"):
        with file.open("rb") as stream:
            (size,) = struct.unpack("<Q", stream.read(8))
            names.update(json.loads(stream.read(size)))
    names.discard("__metadata__")
    return names


def _foreign_layout(model: Path, artifact: Path, spec: str) -> str | None:
    foreign = sorted(_tensor_names(artifact) - _tensor_names(model))
    if not foreign:
        return None
    more = f" and {len(foreign) - 1} more" if len(foreign) > 1 else ""
    return (
        f"mlx-lm saved the trained {spec} under weight names transformers does not load ("
        f"{foreign[0]}{more}), so the trained model cannot be scored or exported as it "
        "trained. Train this model with training.engine: trl. Nothing was exported."
    )
