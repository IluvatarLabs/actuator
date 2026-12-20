"""The appliance's TRL backend: build the trainer, and generate probe completions.

**Why this lives in ``adapters/`` and not in ``recipes/``.** The dependency tier
says ``recipes`` and ``cli`` may import pydantic,
pyyaml and huggingface_hub and nothing else, because ``actuator validate`` and ``actuator explain``
have to work on a machine with no trainer stack. A lazy, inside-a-function
``import torch`` does not save that property: a reader of ``recipes/`` would no
longer be able to tell. So everything
that touches torch is here, behind the wall ``adapters/`` is, and
``actuator.recipes.pipeline`` reaches it through one lazy import of *this* module.

Everything here is trainer assembly and single-process orchestration: stock TRL trainers
own SFT, DPO, ORPO, KTO, GRPO, and reward models, :class:`ActuatorDistillTrainer` owns
off-policy logit distillation, and optional ML-native control attaches via
:func:`actuator.control.attach_control`.

**Datasets are a hub id or a local path** (``transform.dataset``). The shipped
example recipes use local JSONL so the demo runs offline inside its wall-clock
budget; a hub id is loaded through ``datasets.load_dataset`` as any other TRL script
would, by the data step's one Hub loader (``actuator.data.rows.load_hub``). Both are
file-backed, so a rerun on the same rows reads them back from disk (:func:`_dataset`). The
tokenized data may be made again on the unsloth engine, and whether TRL's engine reuses it across
processes is unverified.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import importlib.util
import inspect
import json
import logging
import math
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
import types
import typing
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from actuator.errors import ActuatorDefect, ActuatorRefusal, install_command, plain_error
from actuator.eval.runtime import RuntimeProfile
from actuator.probes import ProbePack
from actuator.recipes.schema import DEFAULT_DPO_BETA, DEFAULT_MAX_LENGTH, ApplianceRecipe

logger = logging.getLogger(__name__)

__all__ = [
    "CHECKPOINTS_DIR",
    "QAT_SCHEMES",
    "VLM_SUPPORTED_KINDS",
    "as_written",
    "beginning_of_text",
    "build_trainer",
    "coerce_dataclass_scalars",
    "discard_scratch",
    "experts_held",
    "frames_as_chat",
    "gather_adapter",
    "gather_sharded",
    "generate_with",
    "has_chat_template",
    "has_image_columns",
    "heldout_bits_per_byte",
    "is_vlm_config",
    "load_dataset_for",
    "passthrough_problem",
    "reads_thinking",
    "resolve_vlm_loaders",
    "run_single_process",
    "saved_dir",
    "template_frame",
    "template_source",
    "thinking_setting",
    "train_kwargs",
    "trained_as_chat",
    "trains_at_default",
    "written_with",
]

CHECKPOINTS_DIR = "checkpoints"
"""Where a run with ``training.save_steps`` keeps its checkpoints, inside its run directory;
``actuator resume`` reads the last one there."""

VLM_SUPPORTED_KINDS = frozenset({"sft", "dpo", "kto", "grpo"})
"""Training kinds supported on multimodal image-carrying datasets via TRL's vision trainers."""

MAX_NEW_TOKENS = 24
"""Decoding length for probe scoring. Part of the reference cache key, because scores are
comparable only when generated at the same length."""

MAX_LENGTH = DEFAULT_MAX_LENGTH
"""Default sequence length when none is declared."""

PADDING_FREE_ATTENTION = "kernels-community/flash-attn2@7179d444e21b2879ebb36d9b6b711dfc1f2d2a25"
"""The attention a ``training.padding_free`` run on the trl engine loads its model with: the
Hub's prebuilt FlashAttention 2 kernel through transformers' ``kernels`` integration (no
compiler, no ``flash-attn`` wheel), the variant TRL batches padding-free with
(``sft_trainer.py:394-400``),
pinned to the commit of its version 3 (a stable-ABI build for torch >= 2.10). Unpinned,
transformers 5.15 loads version 1, which has no torch 2.13 build; TRL's check compares the
bare name and so warns about the pinned one, which batches the same way."""

LIGER_KERNELS_OFF = dict.fromkeys(
    (
        "rope",
        "cross_entropy",
        "fused_linear_cross_entropy",
        "rms_norm",
        "swiglu",
        "geglu",
        "layer_norm",
        "relu_squared",
    ),
    False,
)
"""transformers' ``liger_kernel_config`` for DPO with ``training.use_liger_kernel`` on the
unsloth engine: every Liger kernel off, so Unsloth's own kernels stay, while TRL 1.14.2's
switch still selects its chunked log-probabilities, which never build the full-vocabulary
logits (``base_config.py:43-46``, ``dpo_trainer.py:812-857``, ``:1229-1279``). The keys are
every flag liger-kernel 0.8.5's per-model patches take, each patch under its flag
(``apply_liger_kernel_to_qwen2``, ``monkey_patch.py:1750-1814``); a model's patch keeps only
the keys it takes (``:4015-4018``). transformers hands the dict to that patch on the unwrapped
model when training starts (5.15.1 ``trainer.py:1391-1392``, ``integrations/liger.py:28-53``,
``training_args.py:330-333``). TRL 1.15.0's own DPO forces Liger's fused cross-entropy off the
same way, so the forward it patches is kept (its ``dpo_trainer.py:913-928``); Axolotl, on TRL
1.14.1, passes ``dpo_use_liger_kernel`` straight to ``DPOConfig.use_liger_kernel``
(``core/trainers/dpo/__init__.py:41-42``)."""


_SCI_FLOAT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)[eE][+-]?\d+$")
_PLAIN_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+)$")
_PLAIN_INT_RE = re.compile(r"^[+-]?\d+$")


def _split_top_level(text: str, sep: str) -> list[str]:
    """Split ``text`` on ``sep`` outside bracketed generic arguments."""
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        elif ch == sep and depth == 0:
            parts.append(text[start:idx].strip())
            start = idx + 1
    parts.append(text[start:].strip())
    return parts


def _parse_scalar_annotation_str(raw: str) -> tuple[bool, bool]:
    """Parse a stringified scalar type annotation into ``(allows_float, allows_int)``."""
    text = raw.strip()
    if not text:
        return False, False
    if "|" in text:
        parts = _split_top_level(text, "|")
        if len(parts) > 1:
            allows_float = False
            allows_int = False
            for part in parts:
                f, i = _parse_scalar_annotation_str(part)
                allows_float = allows_float or f
                allows_int = allows_int or i
            return allows_float, allows_int
    for prefix in ("Annotated[", "typing.Annotated["):
        if text.startswith(prefix) and text.endswith("]"):
            inner = text[len(prefix) : -1]
            return _parse_scalar_annotation_str(_split_top_level(inner, ",")[0])
    for prefix in ("Optional[", "typing.Optional["):
        if text.startswith(prefix) and text.endswith("]"):
            return _parse_scalar_annotation_str(text[len(prefix) : -1])
    for prefix in ("Union[", "typing.Union["):
        if text.startswith(prefix) and text.endswith("]"):
            allows_float = False
            allows_int = False
            for part in _split_top_level(text[len(prefix) : -1], ","):
                f, i = _parse_scalar_annotation_str(part)
                allows_float = allows_float or f
                allows_int = allows_int or i
            return allows_float, allows_int
    if text == "float":
        return True, False
    if text == "int":
        return False, True
    return False, False


def _allowed_numeric_types(annotation: Any) -> tuple[bool, bool]:
    """Return ``(allows_float, allows_int)`` for a field type annotation.

    Never treats ``bool`` (a subclass of ``int``) or ``Any`` as numeric.
    """
    if annotation is None or annotation is Any or annotation is bool:
        return False, False
    if isinstance(annotation, str):
        return _parse_scalar_annotation_str(annotation)
    if annotation is float:
        return True, False
    if annotation is int:
        return False, True
    origin = typing.get_origin(annotation)
    if origin is typing.Annotated:
        args = typing.get_args(annotation)
        return _allowed_numeric_types(args[0]) if args else (False, False)
    if origin in (typing.Union, types.UnionType):
        allows_float = False
        allows_int = False
        for arg in typing.get_args(annotation):
            f, i = _allowed_numeric_types(arg)
            allows_float = allows_float or f
            allows_int = allows_int or i
        return allows_float, allows_int
    return False, False


def _resolve_field_hints(config_cls: type) -> dict[str, Any]:
    """Resolve field type hints for ``config_cls`` with safe per-field fallback."""
    try:
        return typing.get_type_hints(config_cls)
    except Exception:  # noqa: BLE001 - unrelated forward refs fall back to raw annotations
        pass
    hints: dict[str, Any] = {}
    if dataclasses.is_dataclass(config_cls):
        for field in dataclasses.fields(config_cls):
            hints[field.name] = field.type
    for base in reversed(config_cls.__mro__):
        for name, ann in getattr(base, "__annotations__", {}).items():
            hints.setdefault(name, ann)
    return hints


def coerce_dataclass_scalars(values: Mapping[str, Any], config_cls: type) -> dict[str, Any]:
    """Coerce YAML-stringified numeric scalars (such as ``"1e-15"``) in ``values`` using
    ``config_cls``'s declared field types.

    PyYAML 1.1 parses bare scientific notation without a decimal point or plus sign (e.g.
    ``adam_epsilon: 1e-15``) as ``str``. This helper converts numeric strings only when the
    target field's resolved type allows ``float`` or ``int``, never touching ``str``-only or
    ``bool`` fields (so e.g. ``run_name: "9021e5"`` stays ``str``).
    """
    if not values:
        return {}
    hints = _resolve_field_hints(config_cls)
    coerced: dict[str, Any] = {}
    for key, value in values.items():
        if not isinstance(value, str) or key not in hints:
            coerced[key] = value
            continue
        allows_float, allows_int = _allowed_numeric_types(hints[key])
        if not (allows_float or allows_int):
            coerced[key] = value
            continue
        stripped = value.strip()
        converted: Any = value
        if allows_float:
            if _SCI_FLOAT_RE.match(stripped) or _PLAIN_FLOAT_RE.match(stripped):
                parsed = float(stripped)
                if math.isfinite(parsed):
                    converted = parsed
            elif _PLAIN_INT_RE.match(stripped):
                converted = int(stripped) if allows_int else float(stripped)
        elif allows_int:
            if _PLAIN_INT_RE.match(stripped):
                converted = int(stripped)
            elif _SCI_FLOAT_RE.match(stripped):
                parsed = float(stripped)
                if math.isfinite(parsed) and parsed.is_integer():
                    converted = int(parsed)
        coerced[key] = converted
    return coerced


def _replay_spec(recipe: ApplianceRecipe | None) -> tuple[str, float, int] | None:
    """Return ``(replay_dataset, replay_ratio, replay_seed)`` when replay mixing is configured."""
    if recipe is None or not hasattr(recipe, "control_config"):
        return None
    ctrl = recipe.control_config()
    if (
        not ctrl.enabled
        or ctrl.preserve is None
        or ctrl.preserve.replay_ratio <= 0.0
        or not ctrl.preserve.replay_dataset
    ):
        return None
    return ctrl.preserve.replay_dataset, ctrl.preserve.replay_ratio, ctrl.preserve.replay_seed


def _load_replay_source(replay_spec: str) -> Any:
    """Load a replay dataset as rows (local file) or HF Dataset (Hub id)."""
    from actuator.recipes.pipeline import local_dataset_path

    path = local_dataset_path(replay_spec)
    if path is not None:
        if path.suffix.lower() == ".jsonl":
            rows = _jsonl(path)
        else:
            from actuator.data.rows import validate

            rows = list(validate(path).rows)
        if not rows:
            raise ValueError(
                f"control.preserve.replay_dataset: {path} contains no rows to mix into training."
            )
        return rows
    from actuator.data.rows import load_hub

    return load_hub(replay_spec)


def _needs_preservation_logits(recipe: ApplianceRecipe) -> bool:
    """Whether ML-native preservation KL control requires full-vocabulary logits from forward().

    Returns ``False`` when running on the ``actuator`` engine with ``fused_loss`` and
    ``control.preserve.fused`` enabled so ``loss_type="chunked_nll"`` remains active and the
    fused Triton CE + beta*KL kernel installs without materializing ``[B, T, V]`` logits.
    """
    if not hasattr(recipe, "control_config"):
        return False
    ctrl = recipe.control_config()
    if not ctrl.enabled:
        return False
    if ctrl.preserve is not None:
        if bool(getattr(ctrl.preserve, "project_conflicts", False)):
            return True
        if not (ctrl.preserve.kl_coef > 0.0 or ctrl.adaptive_kl is not None):
            return False
        preserve_fused = bool(getattr(ctrl.preserve, "fused", True))
    elif (
        ctrl.adaptive_kl is not None
        and getattr(getattr(recipe, "transform", None), "kind", None) == "sft"
    ):
        # Standalone --adaptive-kl on SFT auto-attaches a fused PreservationAnchor.
        preserve_fused = True
    else:
        return False
    settings = getattr(recipe, "trainer_settings", None)
    engine = getattr(settings, "engine", None) if settings is not None else None
    fused_loss = bool((getattr(recipe, "engine_args", None) or {}).get("fused_loss", True))
    return not (engine == "actuator" and fused_loss and preserve_fused)


_SHAREGPT_ROLES: dict[str, str] = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "model": "assistant",
    "system": "system",
    "tool": "tool",
    "function_call": "assistant",
    "observation": "tool",
}


def _normalize_hub_dataset(recipe: ApplianceRecipe, dataset: Any) -> Any:
    """Normalize common Hugging Face Hub dataset column layouts into TRL's native format.

    ``actuator train`` runs every Hub dataset through ``actuator.data.rows``, which writes
    TRL-formatted JSONL splits. ``actuator run`` reads ``transform.dataset`` directly via
    :func:`actuator.data.rows.load_hub`, so popular Hub datasets (``no_robots`` with a stray
    ``prompt`` column beside ``messages``, ShareGPT ``conversations``, Alpaca ``instruction`` /
    ``output``, Dolly ``instruction`` / ``context`` / ``response``, or preference datasets like
    ``ultrafeedback_binarized`` / ``orpo-dpo-mix-40k`` carrying a string ``prompt`` beside
    conversational ``chosen`` / ``rejected`` lists) would otherwise fail inside TRL's trainer.
    Native TRL datasets pass through untouched.
    """
    col_names = getattr(dataset, "column_names", None)
    if not col_names:
        return dataset
    if hasattr(dataset, "__len__") and len(dataset) == 0:
        return dataset

    cols = set(col_names)
    kind = recipe.transform.kind
    on_policy_distill = kind == "distill" and bool(recipe.trainer_settings.distill_on_policy)

    if kind == "sft" or (kind == "distill" and not on_policy_distill):
        if "messages" in cols:
            if "prompt" in cols and "completion" not in cols:
                return dataset.remove_columns(["prompt"])
            return dataset
        if "conversations" in cols:
            has_system = "system" in cols
            in_cols = ["conversations", "system"] if has_system else ["conversations"]

            def _from_sharegpt(*vals: Any) -> dict[str, Any]:
                conv = vals[0]
                sys_val = vals[1] if has_system else None
                msgs: list[dict[str, str]] = []
                if sys_val:
                    msgs.append({"role": "system", "content": str(sys_val)})
                for turn in conv:
                    if not isinstance(turn, Mapping):
                        continue
                    raw_role = str(turn.get("role") or turn.get("from") or "").strip().lower()
                    role = _SHAREGPT_ROLES.get(raw_role, raw_role or "user")
                    content = turn.get("content")
                    if content is None:
                        content = turn.get("value", "")
                    msgs.append({"role": role, "content": str(content)})
                return {"messages": msgs}

            drop = [c for c in ("conversations", "system") if c in cols]
            if "prompt" in cols and "completion" not in cols:
                drop.append("prompt")
            return dataset.map(_from_sharegpt, input_columns=in_cols, remove_columns=drop)
        if not ({"text", "completion"} & cols):
            if {"instruction", "context", "response"} <= cols:

                def _from_dolly(instruction: Any, context: Any, response: Any) -> dict[str, Any]:
                    inst = str(instruction or "").strip()
                    ctx = str(context or "").strip()
                    user = f"{inst}\n\n{ctx}" if ctx else inst
                    return {
                        "messages": [
                            {"role": "user", "content": user},
                            {"role": "assistant", "content": str(response or "")},
                        ]
                    }

                drop = [c for c in ("instruction", "context", "response", "prompt") if c in cols]
                return dataset.map(
                    _from_dolly,
                    input_columns=["instruction", "context", "response"],
                    remove_columns=drop,
                )
            if {"instruction", "output"} <= cols:
                in_cols = [
                    c for c in ("instruction", "input", "output", "system", "history") if c in cols
                ]

                def _from_alpaca(*vals: Any) -> dict[str, Any]:
                    row = dict(zip(in_cols, vals, strict=True))
                    msgs: list[dict[str, str]] = []
                    sys_text = str(row.get("system") or "").strip()
                    if sys_text:
                        msgs.append({"role": "system", "content": sys_text})
                    for pair in row.get("history") or ():
                        if isinstance(pair, (list, tuple)) and len(pair) == 2:
                            msgs.append({"role": "user", "content": str(pair[0])})
                            msgs.append({"role": "assistant", "content": str(pair[1])})
                    inst = str(row.get("instruction") or "").strip()
                    inp = str(row.get("input") or "").strip()
                    user = f"{inst}\n\n{inp}" if inp else inst
                    msgs.append({"role": "user", "content": user})
                    msgs.append({"role": "assistant", "content": str(row.get("output") or "")})
                    return {"messages": msgs}

                drop = [
                    c
                    for c in ("instruction", "input", "output", "system", "history", "prompt")
                    if c in cols
                ]
                return dataset.map(_from_alpaca, input_columns=in_cols, remove_columns=drop)
        if (
            ({"image", "images"} & cols)
            and "text" in cols
            and not ({"messages", "prompt", "completion"} & cols)
            and hasattr(dataset, "__len__")
            and hasattr(dataset, "select_columns")
        ):
            sample_text = str(dataset.select_columns(["text"])[0].get("text") or "")
            if not any(tok in sample_text for tok in ("<image>", "<|image", "<img>")):
                # Unmarked image + text pairs (e.g. LaTeX_OCR): build conversational
                # prompt/completion using only `text` so images are never decoded during map.
                def _from_image_text(text: Any) -> dict[str, Any]:
                    return {
                        "prompt": [{"role": "user", "content": [{"type": "image"}]}],
                        "completion": [{"role": "assistant", "content": str(text or "")}],
                    }

                return dataset.map(
                    _from_image_text, input_columns=["text"], remove_columns=["text"]
                )
        return dataset

    if kind in ("dpo", "orpo", "simpo", "reward", "kto"):
        if {"chosen", "rejected", "prompt"} <= cols:
            first = (
                dataset.select_columns(["chosen", "rejected", "prompt"])[0]
                if hasattr(dataset, "select_columns") and hasattr(dataset, "__len__")
                else next(iter(dataset), None)
            )
            if (
                isinstance(first, Mapping)
                and isinstance(first.get("chosen"), list)
                and isinstance(first.get("rejected"), list)
                and isinstance(first.get("prompt"), str)
            ):
                chosen0 = first["chosen"][0] if first["chosen"] else None
                if isinstance(chosen0, Mapping) and chosen0.get("role") != "assistant":
                    # Prompt is already implicit inside chosen/rejected message lists; drop the
                    # redundant string prompt so TRL extracts the shared conversational prefix.
                    return dataset.remove_columns(["prompt"])
                return dataset.map(
                    lambda prompt: {"prompt": [{"role": "user", "content": str(prompt)}]},
                    input_columns=["prompt"],
                )
        return dataset

    if kind == "grpo" or on_policy_distill:
        if "prompt" in cols and "messages" in cols:
            dataset = dataset.remove_columns(["messages"])
            cols.discard("messages")
        if "prompt" not in cols and "question" in cols:
            dataset = dataset.rename_column("question", "prompt")
        return dataset

    if kind in ("self_distill", "sdpo", "mopd"):
        if "prompt" not in cols and "question" in cols:
            dataset = dataset.rename_column("question", "prompt")
        return dataset

    return dataset


def load_dataset_for(recipe: ApplianceRecipe) -> Any:
    """``transform.dataset`` as a Hub id or a path to a local file.

    Which of the two it is, is decided by
    :func:`actuator.recipes.pipeline.local_dataset_path`: a path-shaped spec that
    does not exist is refused there and never reaches the Hub lookup below. A Hub dataset is
    the data step's one Hub loader's (``actuator.data.rows.load_hub``: Arrow on disk as
    ``datasets`` keeps it, at the configuration, split and revision of the one documented data
    string, a read that fails refused in the data step's plain words). A local file's rows, read
    by the data step's reader for its format (:func:`_read_file`: a split it wrote, or a file of
    any format it reads, which a run that writes no split trains on), are a dataset by
    :func:`_dataset`, as written: the data step's split holds TRL's own forms, which
    the trainer reads as TRL reads them, a text row (a prompt and its answers, or ``text``) as
    text and a conversation through the chat template (TRL 1.14.2 ``sft_trainer.py:1552-1615``,
    ``dpo_trainer.py:1066-1086``), and the gate scores each row in that same form
    (``measure._heldout``); a prompt and completion given as text are first put in turns where
    the model has a chat template and they were not already written with its markup
    (:func:`frames_as_chat`, :func:`_as_chat`). The thinking setting training lays the rows out
    with reaches their chat template (:func:`_thinking`). The image files rows name are read as
    images (:func:`_decoded`).
    """
    from actuator.recipes.pipeline import local_dataset_path

    path = local_dataset_path(recipe.transform.dataset)
    if path is not None:
        rows = list(_read_file(recipe, path)[0])  # refuses a file with no rows
        ds = _thinking(recipe, _as_chat(recipe, _dataset(rows, recipe=recipe)))
        ds = _decoded(_normalize_vlm_image_columns(ds, kind=recipe.transform.kind))
        if recipe.transform.kind == "mopd":
            from actuator.adapters.trl.distill import normalize_mopd_dataset

            return normalize_mopd_dataset(ds)
        return ds
    from actuator.data.rows import load_hub

    ds = _as_chat(recipe, _normalize_hub_dataset(recipe, load_hub(recipe.transform.dataset)))
    replay = _replay_spec(recipe)
    if replay is not None:
        from actuator.control.preserve import mix_replay_dataset

        replay_dataset, ratio, seed = replay
        replay_src = _load_replay_source(replay_dataset)
        if hasattr(replay_src, "column_names"):
            replay_src = _normalize_hub_dataset(recipe, replay_src)
        if hasattr(replay_src, "select"):
            try:
                ds = mix_replay_dataset(ds, replay_src, ratio, seed=seed)
            except ValueError:
                ds = _dataset(mix_replay_dataset(list(ds), list(replay_src), ratio, seed=seed))
        else:
            ds = _dataset(mix_replay_dataset(list(ds), replay_src, ratio, seed=seed))
    ds = _decoded(_normalize_vlm_image_columns(_thinking(recipe, ds), kind=recipe.transform.kind))
    if recipe.transform.kind == "mopd":
        from actuator.adapters.trl.distill import normalize_mopd_dataset

        return normalize_mopd_dataset(ds)
    return ds


def _dataset(rows: list[Any], *, recipe: ApplianceRecipe | None = None) -> Any:
    """``rows`` as a ``datasets.Dataset`` by TRL's documented route for tool-calling rows (TRL
    v1.14.2 ``docs/source/dataset_formats.md:182-192``): ``on_mixed_types="use_json"``, which keeps
    a field whose rows disagree in keys or types (a tool call's ``arguments``, a ``tools``
    schema) as each row's own JSON, where Arrow's typing would give every row the others' keys
    as ``null`` or raise on a type conflict; a row with no such field is stored as without it
    (datasets 4.8.5 and 5.0.1 ``arrow_dataset.py:1163,1182-1190``, ``arrow_writer.py:331-345``).
    ``from_list`` takes its columns from the first row alone (``arrow_dataset.py:1287``), so the
    columns are taken from every row, as its own body builds them; a row without one holds
    ``None`` there, what TRL reads as absent (``example.get("tools")``,
    ``sft_trainer.py:1545-1546``).

    When ``recipe`` configures replay mixing (``control.preserve.replay_dataset`` and
    ``replay_ratio > 0``), mixes replay rows deterministically via
    :func:`actuator.control.preserve.mix_replay_dataset` before building the cached dataset.

    The dataset is then file-backed, as Axolotl's and LLaMA-Factory's prepared datasets are, so
    that ``datasets`` can cache the tokenizing ``map`` of each trainer's dataset preparation: it
    caches a ``map`` only on a dataset with cache files, keyed by the dataset's fingerprint and
    the transform's hash (datasets 4.8.5 ``arrow_dataset.py`` ``map``,
    ``fingerprint.py:235-272``). An in-memory dataset's fingerprint is the hash of its contents
    (``fingerprint.py:235-246``), so the rows are written once with ``save_to_disk`` under
    ``datasets``' own cache, in a folder named by that fingerprint, and memory-mapped back with
    ``load_from_disk``. The folder is written beside its final name and renamed into place, so
    processes that prepare the same rows at once (a launch's ranks, parallel trials) each read
    one complete copy. A second run on the same rows reuses the saved rows. The tokenized data
    may be made again on the unsloth engine, whose tokenizing ``map`` can produce a
    different cache fingerprint in a new process;
    on TRL's engine, reuse across processes is unverified."""
    from datasets import Dataset, config, load_from_disk

    replay = _replay_spec(recipe)
    if replay is not None:
        from actuator.control.preserve import mix_replay_dataset

        replay_dataset, ratio, seed = replay
        replay_src = _load_replay_source(replay_dataset)
        replay_rows = list(replay_src) if not isinstance(replay_src, Sequence) else replay_src
        rows = mix_replay_dataset(rows, replay_rows, ratio, seed=seed)

    if recipe is not None and recipe.transform.environment:
        from actuator.probes.envs.base import ROW_META_JSON_COL

        enriched_rows: list[Any] = []
        for raw in rows:
            if isinstance(raw, Mapping) and ROW_META_JSON_COL not in raw:
                meta = {k: v for k, v in raw.items() if k != "prompt"}
                enriched_rows.append({**raw, ROW_META_JSON_COL: json.dumps(meta, default=str)})
            else:
                enriched_rows.append(raw)
        rows = enriched_rows

    columns = dict.fromkeys(key for row in rows for key in row)
    columnar = {key: [row.get(key) for row in rows] for key in columns}
    try:
        dataset = Dataset.from_dict(columnar, on_mixed_types="use_json")
    except TypeError:
        dataset = Dataset.from_dict(columnar)
    folder = Path(config.HF_DATASETS_CACHE) / "actuator" / dataset._fingerprint
    if not folder.is_dir():
        folder.parent.mkdir(parents=True, exist_ok=True)
        staged = Path(tempfile.mkdtemp(prefix=f".{folder.name}-", dir=folder.parent))
        dataset.save_to_disk(str(staged))
        try:
            os.replace(staged, folder)
        except OSError:  # another process put its complete copy there first
            shutil.rmtree(staged, ignore_errors=True)
    return load_from_disk(str(folder))


def _thinking(recipe: ApplianceRecipe, dataset: Any) -> Any:
    """The thinking setting training lays the rows out with, as TRL's per-row
    ``chat_template_kwargs``, the field SFT, DPO, KTO, ORPO and reward training hand to the chat
    template with each row (TRL 1.14.2 ``sft_trainer.py:1547-1551``, ``dpo_trainer.py:1064``,
    ``kto_trainer.py:1075``, ``reward_trainer.py:683``, ``data_utils.py:225-233``), a row's own
    value kept: a declared ``training.enable_thinking``. GRPO and on-policy distillation read
    one for every row from their config instead (``grpo_trainer.py:769``,
    ``distillation_trainer.py:765``), which :func:`trainer_arguments` sets. Training is told the
    setting :func:`thinking_setting` decides, the one the check and chat ask with, so it learns
    exactly the sequence they give the model, but for one case, decided from the tokenizer alone
    (:func:`trains_at_default`): undeclared, where the check's prompt and the template's default
    generation prompt are both, token for token, the start of the whole answer turn the template
    writes at its default, training lays the rows out at the default. The sequence is then the
    one judged, and TRL's loss, which starts where the default generation prompt ends, covers
    the whole answer turn, an empty thinking block included (Qwen3's
    ``<think>\\n\\n</think>\\n\\n``), so the trained model, asked the ordinary way (Ollama,
    llama.cpp, vLLM, transformers, all with the template's default), writes that block and
    answers directly; with thinking off the block would sit in the untrained prompt, and a model
    asked the ordinary way would think first as the original does. Unsloth's convention for
    Qwen3 (``train_on_responses_only`` from ``<|im_start|>assistant\\n``), and what the Mac
    engine trains (mlx-lm 0.32.2 ``CompletionsDataset``, ``tuner/datasets.py:109-129``: its
    prompt mask is the template's generation prompt at its default). A template that writes
    something else with thinking off (SmolLM3's system header) would train one framing and be
    judged and chatted on another; one whose default prompt ends inside a token of the answer
    turn (Qwen3.5's ``<think>\\n``, which the whole turn tokenizes as ``<think>``, ``\\n\\n``)
    would train on a sequence the model is never asked with, as TRL warns
    (``sft_trainer.py:1580-1592``), and its image rows, whose prompt and completion TRL's
    collator tokenizes apart (``sft_trainer.py:696-735``), on ``\\n``, ``\\n``."""
    from actuator.data.rows import (
        DataRefusal,
        clean_chat_template_kwargs,
        supports_per_row_chat_template_kwargs,
        validate_chat_template_kwargs_rows,
    )

    cols = set(getattr(dataset, "column_names", None) or ())
    config_owns_ctk = "chat_template_kwargs" in _config_fields(recipe)
    per_row_supported = (not config_owns_ctk) and supports_per_row_chat_template_kwargs(
        recipe.transform.kind,
        engine=recipe.trainer_settings.engine,
        distill_on_policy=bool(recipe.trainer_settings.distill_on_policy),
    )
    if "chat_template_kwargs" in cols:
        has_row_ctk = validate_chat_template_kwargs_rows(
            [{"chat_template_kwargs": v} for v in dataset["chat_template_kwargs"]],
            source=str(recipe.transform.dataset or "<dataset>"),
        )
        if has_row_ctk and not per_row_supported:
            raise DataRefusal(
                f"Per-row chat_template_kwargs are not consumed during training by "
                f"{recipe.transform.kind!r} (this trainer reads a single uniform "
                f"config-level chat_template_kwargs, so training and held-out eval would "
                f"disagree). Remove the chat_template_kwargs column from your dataset or set "
                f"training.enable_thinking for a uniform setting.",
                code="unsupported_chat_template_kwargs",
            )

    value = thinking_setting(recipe)
    if value is not None and recipe.trainer_settings.enable_thinking is None and _at_default(
        recipe, value
    ):
        value = None
    if value is None or config_owns_ctk:
        if "chat_template_kwargs" not in cols:
            return dataset

        def _clean_only(row: dict[str, Any]) -> dict[str, Any]:
            return {"chat_template_kwargs": clean_chat_template_kwargs(row.get("chat_template_kwargs"))}

        return dataset.map(_clean_only)

    def add(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "chat_template_kwargs": {
                "enable_thinking": value,
                **clean_chat_template_kwargs(row.get("chat_template_kwargs")),
            }
        }

    return dataset.map(add)


_AT_DEFAULT: dict[tuple[Any, ...], bool] = {}


def _at_default(recipe: ApplianceRecipe, asked: bool) -> bool:
    """:func:`trains_at_default` of the run's tokenizer, the chat template it lays its rows out
    with (:func:`_template`) and the setting the check asks with, read once per run."""
    settings = recipe.trainer_settings
    key = (
        recipe.model,
        recipe.tokenizer,
        settings.chat_template,
        recipe.model_args.get("trust_remote_code"),
        recipe.transform.dataset,
        asked,
    )
    if key not in _AT_DEFAULT:
        _AT_DEFAULT[key] = trains_at_default(
            _tokenizer(recipe, images=False), _template(recipe), asked
        )
    return _AT_DEFAULT[key]


def trains_at_default(tokenizer: Any, template: Any, asked: bool) -> bool:
    """Whether training may lay a chat out at the template's default while the check and chat
    ask with thinking ``asked``: one user turn followed by an answer, rendered at the default
    and tokenized whole, is the same sequence rendered with thinking ``asked`` (the one the check
    scores, ``measure.encode``) and starts, token for token, with that turn rendered with the
    generation prompt and thinking ``asked`` (the prompt the check scores the answer after) and
    with it rendered with the generation prompt at the default (the prompt TRL's loss starts
    after, its own test, ``common_prefix_length``, ``sft_trainer.py:1580-1592``). Qwen3's
    template passes: thinking off only adds the empty thinking block its answer turn writes
    anyway. SmolLM3's writes another system header with thinking off; Qwen3.5's default prompt
    ends inside a token of the answer turn (``<think>``, ``\\n`` against ``<think>``,
    ``\\n\\n``). Read from the tokenizer and its template (a tokenizer's named set of them by its
    ``default``), never a model name; ``False`` with no template."""
    if isinstance(template, dict):
        template = template.get("default")
    if not template:
        return False
    from actuator.adapters.trl.measure import _common_prefix_length

    text = getattr(tokenizer, "tokenizer", tokenizer)
    user = [{"role": "user", "content": "a"}]

    def ids(turns: list[dict[str, str]], **extra: Any) -> list[int]:
        return text.apply_chat_template(
            turns, chat_template=template, tokenize=True, return_dict=True, **extra
        )["input_ids"]

    turn = [*user, {"role": "assistant", "content": "b"}]
    whole = ids(turn)
    return ids(turn, enable_thinking=asked) == whole and all(
        _common_prefix_length(prompt, whole) == len(prompt)
        for prompt in (
            ids(user, add_generation_prompt=True, enable_thinking=asked),
            ids(user, add_generation_prompt=True),
        )
    )


_FRAMED_KINDS = (
    "sft",
    "distill",
    "dpo",
    "kto",
    "orpo",
    "simpo",
    "grpo",
    "reward",
    "self_distill",
    "sdpo",
    "mopd",
)
"""Every training kind whose text-prompt rows :func:`frames_as_chat` frames as chat turns when the
model has a chat template (and most prompts do not already carry that template's markup)."""

_ANSWER_KINDS = ("sft", "distill", "dpo", "kto", "orpo", "simpo", "reward")
"""The kinds trained on dataset-supplied answers (every kind except GRPO and on-policy
distillation, which sample answers from prompts alone): the ones whose undeclared
``training.enable_thinking`` :func:`thinking_setting` may turn off when none of their answers holds
reasoning."""

_REASONING_SCAN_ROWS = 200_000
"""Upper bound on streamed rows examined by :func:`_scan_chat_reasoning`."""

_REASONING_SAMPLE_ROWS = 16
"""Leading rows always probed directly by :func:`_scan_chat_reasoning`, even when no static marker
matches, so opaque or dynamically computed templates are still exercised."""

_REASONING_PROBE_BUDGET = 64
"""Maximum direct template probes after the initial sample before bounding work on adversarial
inputs whose prose repeats template delimiters without triggering reasoning."""

_TEMPLATES: dict[tuple[Any, ...], Any] = {}


def _template(recipe: ApplianceRecipe, *, read_hub: bool = True) -> Any:
    """The chat template the run lays its rows out with (:func:`has_chat_template`'s tokenizer:
    ``training.chat_template``'s where set, else the model's or ``tokenizer:``'s), read once per
    run: the asks below are made several times in one process (training's rows, the development
    rows, the held-out plan, the read-back)."""
    settings = recipe.trainer_settings
    key = (
        recipe.model,
        recipe.tokenizer,
        settings.chat_template,
        recipe.model_args.get("trust_remote_code"),
        recipe.transform.dataset,
    )
    if key not in _TEMPLATES:
        images = _images(recipe) if read_hub else _images(recipe, read_hub=False)
        tok = (
            _tokenizer(recipe, images=images)
            if read_hub
            else _tokenizer(recipe, images=images, read_hub=False)
        )
        _TEMPLATES[key] = getattr(tok, "chat_template", None) or getattr(
            getattr(tok, "tokenizer", None), "chat_template", None
        )
    return _TEMPLATES[key]


def _answers_kind(recipe: ApplianceRecipe) -> bool:
    return (
        recipe.transform.kind in _ANSWER_KINDS
        and not recipe.trainer_settings.distill_on_policy
    )


def _text_prompt_shape(row: Mapping[str, Any]) -> str | None:
    """The data step's shape for a row carrying a plain-text ``prompt`` that can be framed as chat
    turns, or ``None`` for already-conversational rows, plain ``text`` rows, or unknown shapes."""
    if not isinstance(row.get("prompt"), str):
        return None
    if isinstance(row.get("chosen"), str) and isinstance(row.get("rejected"), str):
        return "preference"
    if isinstance(row.get("completion"), str):
        return "unpaired-preference" if "label" in row else "prompt-completion"
    if not any(key in row for key in ("chosen", "rejected", "completion", "messages")):
        return "prompt-only"
    return None


def frames_as_chat(recipe: ApplianceRecipe, *, read_hub: bool = True) -> bool:
    """Whether this run trains, and judges, text prompts (and their text answers: prompt-completion,
    preference, unpaired preference, or prompt-only rows) as chat turns
    (``actuator.data.rows.conversational``) laid out by the model's chat template on the TRL
    engines when the model has a chat template.

    Why: everything after training asks the model through its chat template (``actuator
    chat``, the app, every export), and the Mac engine already trains these rows so (mlx-lm
    0.32.2 ``CompletionsDataset``, ``tuner/datasets.py:87-131``; mlx-lm-lora DPO/ORPO/GRPO), as
    LLaMA-Factory lays out an Alpaca row with the model's template. As raw text, TRL joins prompt
    and answer with nothing between them (``sft_trainer.py:1571-1578``, ``dpo_trainer.py:1084``):
    a chat model is trained and judged in a form it is never used in, and tokens merge at the seam.
    A model with no chat template keeps the rows as text, as TRL trains them, and so do rows
    whose prompts, most of them, were already written with the template's own markup
    (:func:`_kept_as_written`): wrapped again, a prompt written as ``<|im_start|>user
    ...<|im_start|>assistant`` would be trained and judged inside a second user turn, so such
    rows train and are judged as written (:func:`as_written`), and the run says so once
    (:func:`_say_templated`)."""
    if recipe.trainer_settings.engine == "mlx" or recipe.transform.kind not in _FRAMED_KINDS:
        return False
    tpl = _template(recipe) if read_hub else _template(recipe, read_hub=False)
    if tpl is None:
        return False
    return not (_kept_as_written(recipe) if read_hub else _kept_as_written(recipe, read_hub=False))


_SAID: set[tuple[Any, ...]] = set()


def _as_chat(recipe: ApplianceRecipe, dataset: Any) -> Any:
    """``dataset``'s text-prompt rows (prompt-completion, preference, unpaired preference, and
    prompt-only) put in turns where :func:`frames_as_chat` says so (every other row, and every
    other run's rows, as they are). Where they are kept as text because most of their prompts were
    written with the template's markup (:func:`_kept_as_written`), each prompt is as the tokenizer
    is to read it (:func:`as_written`). A run whose prompts were written so says what it does with
    them once, in the first process (:func:`_say_templated`)."""
    columns = set(getattr(dataset, "column_names", None) or ())
    if "prompt" not in columns or not len(dataset):
        return dataset
    shape = _text_prompt_shape(dataset[0])
    if shape is None:
        return dataset
    _say_templated(recipe)
    if not frames_as_chat(recipe):
        if _kept_as_written(recipe) and _templated(recipe)[3]:
            return dataset.map(
                lambda prompt: {"prompt": as_written(recipe, prompt)},
                input_columns=["prompt"],
            )
        return dataset
    from actuator.data.rows import conversational

    keys = {
        "prompt-completion": ("prompt", "completion"),
        "unpaired-preference": ("prompt", "completion"),
        "preference": ("prompt", "chosen", "rejected"),
        "prompt-only": ("prompt",),
    }[shape]

    def wrap(*values: Any) -> dict[str, Any]:
        converted = conversational(dict(zip(keys, values, strict=True)), shape)
        return {key: converted[key] for key in keys}

    return dataset.map(wrap, input_columns=list(keys))


def _say_templated(recipe: ApplianceRecipe) -> None:
    """The one plain sentence a run whose text prompts were written with the template's markup
    prints, once per process, in the first process of a launch: kept as written
    (:func:`_kept_as_written`), or, where most were not, put in the chat template with the
    rest."""
    if _template(recipe) is None:
        return
    held, total, marker, _ = _templated(recipe)
    key = _rows_key(recipe)
    if not held or key in _SAID or int(os.environ.get("RANK", "0")) != 0:
        return
    _SAID.add(key)
    from actuator.cli._render import labelled

    if _kept_as_written(recipe):
        some = "All" if held == total else f"{held:,} of the {total:,}"
        said = (
            f"{some} prompts in your examples are already written with the model's own chat "
            f"markup ({marker}), so every example trains and is judged exactly as written, "
            f"without putting it in the chat template a second time."
        )
    else:
        said = (
            f"{held:,} of the {total:,} prompts in your examples are written with the model's "
            f"own chat markup ({marker}); most are not, so every example, those included, trains "
            f"and is judged as a chat through the model's chat template."
        )
    for line in labelled("Note", [said]):
        print(line, flush=True)


def _rows_key(recipe: ApplianceRecipe) -> tuple[Any, ...]:
    """What the decisions read from the run's own rows (:func:`_templated`,
    :func:`thinking_setting`) are cached by: the model, its template and the run's kind and
    engine, and the dataset with each file it is read from (its path, change time and size), so
    they are made once per run, and again only if a file changes."""
    from actuator.data.rows import split_parts
    from actuator.recipes.pipeline import local_dataset_path

    settings = recipe.trainer_settings
    dataset = recipe.transform.dataset
    path = local_dataset_path(dataset) if dataset else None
    files = [] if path is None else list((split_parts(path) or {"file": path}).values())
    return (
        recipe.model,
        recipe.tokenizer,
        settings.chat_template,
        settings.engine,
        recipe.transform.kind,
        dataset,
        *((str(file), file.stat().st_mtime_ns, file.stat().st_size) for file in files),
    )


def _iter_run_rows(recipe: ApplianceRecipe, *, read_hub: bool = True) -> Iterator[Any] | None:
    """Stream the run's own rows lazily, as the trainer is given them, without loading all rows
    into memory: every non-empty part of the data step's split beside ``transform.dataset``
    (training, development and unseen), a local file streamed by its format
    (``iter_rows_as_trained``), or a Hub dataset's text columns alone (no image decoded); ``None``
    where the run names no dataset (or a Hub dataset when ``read_hub=False``)."""
    dataset = recipe.transform.dataset
    if not dataset:
        return None
    from actuator.data.rows import iter_rows_as_trained, split_parts
    from actuator.recipes.pipeline import local_dataset_path

    path = local_dataset_path(dataset)
    if path is None:
        if not read_hub:
            return None
        from actuator.data.rows import load_hub

        hub = _normalize_hub_dataset(recipe, load_hub(dataset))
        text = [name for name in hub.column_names if name not in _IMAGE_COLUMNS]
        selected = hub.select_columns(text)
        return (row for row in selected)
    parts = split_parts(path)
    if parts is None:
        return iter_rows_as_trained(path, recipe.transform.kind)
    held = [parts[name] for name in ("train", "dev", "unseen") if name in parts]

    def _stream_parts() -> Iterator[Any]:
        for part in held:
            if part.stat().st_size == 0:
                continue
            yield from iter_rows_as_trained(part, recipe.transform.kind)

    return _stream_parts()


_TEMPLATED: dict[tuple[Any, ...], tuple[int, int, str, str]] = {}


def _templated(recipe: ApplianceRecipe, *, read_hub: bool = True) -> tuple[int, int, str, str]:
    """``(rows, of how many, one marker, beginning)``: how many of the run's text-prompt rows
    (:func:`_iter_run_rows`) were written with the model's chat template (:func:`written_with`:
    the prompt starts with what the template writes before a user's words, or ends with its
    generation prompt), and the markup one of them was written with; ``(0, rows, "", "")`` where
    none was. Streamed lazily without materializing all rows in memory. Read from the tokenizer
    and its template, never from a list of models. ``beginning`` is, where the rows are kept as
    written (:func:`_kept_as_written`), the beginning-of-text token the tokenizer starts every
    text with itself (Mistral's ``<s>``, Llama 3's ``<|begin_of_text|>``; ``""`` where it adds
    none, as Qwen's), which :func:`as_written` leaves to it."""
    if recipe.transform.kind not in _FRAMED_KINDS:
        return 0, 0, "", ""
    key = _rows_key(recipe)
    if key not in _TEMPLATED:
        stream = _iter_run_rows(recipe, read_hub=read_hub)
        if stream is None:
            if not read_hub:
                return (0, 0, "", "")
            _TEMPLATED[key] = (0, 0, "", "")
            return _TEMPLATED[key]
        tokenizer = None
        frame = None
        held = 0
        total = 0
        first_marker = ""
        for row in stream:
            if not isinstance(row, Mapping) or _text_prompt_shape(row) is None:
                continue
            if tokenizer is None:
                try:
                    tpl = _template(recipe) if read_hub else _template(recipe, read_hub=False)
                    if tpl is None:
                        _TEMPLATED[key] = (0, 0, "", "")
                        return _TEMPLATED[key]
                    tokenizer = (
                        _tokenizer(recipe, images=False)
                        if read_hub
                        else _tokenizer(recipe, images=False, read_hub=False)
                    )
                except OSError:
                    from actuator.recipes.schema import hub_source

                    if not read_hub or (
                        _is_packed_gguf_recipe(recipe)
                        and recipe.gguf_file
                        and not Path(hub_source(recipe.model)[0]).expanduser().exists()
                    ):
                        return (0, 0, "", "")
                    raise
                frame = template_frame(tokenizer, tpl)
            total += 1
            marker = written_with(row["prompt"], frame)
            if marker:
                held += 1
                if not first_marker:
                    first_marker = marker
        beginning = (
            beginning_of_text(tokenizer) if tokenizer is not None and 2 * held > total else ""
        )
        _TEMPLATED[key] = (held, total, first_marker, beginning)
    return _TEMPLATED[key]


_STAND_IN = "ACTUATORUSERWORDS"
"""The user's words in the one turn :func:`template_frame` renders, found again by search."""


def template_frame(tokenizer: Any, template: Any) -> tuple[str, str, str]:
    """``(what the chat template writes before a user's words, its generation prompt, the
    beginning-of-text token)``, read by rendering one user turn without and with the generation
    prompt (``template``: a chat template, or a tokenizer's named set of them by its
    ``default``): the first without the beginning-of-text token a template writes before
    everything (Llama 3's ``<|begin_of_text|>``, Mistral's ``<s>``), so a prompt written with or
    without it is read alike. ``("", "", "")`` with no template. A template that refuses one
    user turn with its own error says so here, as it would when the trainer renders the rows."""
    if isinstance(template, dict):
        template = template.get("default")
    if not template:
        return "", "", ""
    text = getattr(tokenizer, "tokenizer", tokenizer)
    user = [{"role": "user", "content": _STAND_IN}]

    def rendered(**extra: Any) -> str:
        return text.apply_chat_template(user, chat_template=template, tokenize=False, **extra)

    bare, asking = rendered(), rendered(add_generation_prompt=True)
    start = text.bos_token or ""
    opening = bare[: bare.find(_STAND_IN)] if _STAND_IN in bare else ""
    opening = opening[len(start):] if start and opening.startswith(start) else opening
    generation = asking[len(bare):] if asking.startswith(bare) else ""
    return opening, generation, start


def written_with(prompt: str, frame: tuple[str, str, str] | None) -> str:
    """The chat markup a text prompt was written with (a line of the template's text it holds,
    as ``<|im_start|>assistant``, for the run's note), ``""`` where it was not: the
    prompt starts with what the template writes before a user's words, its beginning-of-text
    token aside, or ends with the template's generation prompt (``frame``,
    :func:`template_frame`), each as the template writes it, the space around them aside. A
    template's markup anywhere else in the prompt (a question about chat markup) does not
    count, and neither does a template text that is empty (Mistral's generation prompt)."""
    if not frame:
        return ""
    opening, generation, start = frame
    if generation.strip() and prompt.rstrip().endswith(generation.rstrip()):
        return generation.strip().splitlines()[0]
    body = prompt.lstrip()
    body = body[len(start):] if start and body.startswith(start) else body
    if opening.strip() and body.startswith(opening.lstrip()):
        return opening.strip().splitlines()[-1]
    return ""


def beginning_of_text(tokenizer: Any) -> str:
    """The beginning-of-text token the tokenizer starts every text with itself (Mistral's
    ``<s>``, Llama 3's ``<|begin_of_text|>``), ``""`` where it adds none (Qwen's)."""
    text = getattr(tokenizer, "tokenizer", tokenizer)
    ids = text("a")["input_ids"]
    return text.bos_token if text.bos_token and ids and ids[0] == text.bos_token_id else ""


def _kept_as_written(recipe: ApplianceRecipe, *, read_hub: bool = True) -> bool:
    """Whether the run's text prompts and answers train and are judged as written: most of
    their prompts were written with the template's markup (:func:`_templated`). One file trains
    one way, so the rest are kept as written too; where most were not, every row is put in the
    chat template (:func:`frames_as_chat`), and a few such prompts do not turn a whole file of
    ordinary questions into raw text."""
    held, total, _, _ = _templated(recipe) if read_hub else _templated(recipe, read_hub=False)
    return 2 * held > total


def as_written(recipe: ApplianceRecipe, prompt: str) -> str:
    """A text prompt of a run whose rows are kept as written (:func:`_kept_as_written`), as
    training and the check give it to the tokenizer, so it is read as written: where the
    tokenizer starts every text with its beginning-of-text token itself and the prompt starts
    with that token, as the template writes it, the written one is left to the tokenizer, so
    the row holds it once and not twice (TRL 1.14.2 tokenizes a text prompt with the
    tokenizer's own special tokens, ``data_utils.py:401-437``, and so does the check,
    ``measure.encode``; transformers' chat-template guide: text a template wrote, tokenized with
    special tokens again, holds them twice, which hurts the model). Every other prompt as it
    is."""
    beginning = _templated(recipe)[3]
    return prompt[len(beginning):] if beginning and prompt.startswith(beginning) else prompt


def thinking_setting(recipe: ApplianceRecipe) -> bool | None:
    """The thinking setting the run is judged and chats with: ``training.enable_thinking`` where
    the recipe sets it; else off (``False``) on answer-bearing kinds (SFT, offline distillation,
    DPO, KTO, ORPO, reward) when the chat template reads ``enable_thinking`` (the template
    engine's own account of its variables, transformers' ``_get_template_variables``, as
    ``actuator chat`` asks it, never a model name) and the run's rows are chats (text rows framed
    as turns where the run frames them, :func:`_iter_rows_of`) none of whose answers holds
    reasoning (:func:`_scan_chat_reasoning`); else ``None``, the template's own default. Prompt-only
    RL (GRPO) and on-policy distillation have no dataset answers and keep the template's default
    unless ``training.enable_thinking`` is declared. One streaming pass over the run's rows
    wherever they are (:func:`_iter_run_rows`), with early exit as soon as reasoning is detected."""
    declared = recipe.trainer_settings.enable_thinking
    if declared is not None or not _answers_kind(recipe) or not recipe.transform.dataset:
        return declared
    key = _rows_key(recipe)
    if key not in _THINKING:
        rows = _iter_rows_of(recipe) if reads_thinking(_template(recipe)) else None
        if rows is None:
            _THINKING[key] = None
        else:
            has_chat, has_reasoning = _scan_chat_reasoning(_tokenizer(recipe, images=False), rows)
            _THINKING[key] = False if has_chat and not has_reasoning else None
    return _THINKING[key]


_THINKING: dict[tuple[Any, ...], bool | None] = {}


def reads_thinking(template: Any) -> bool:
    """Whether the chat template (a tokenizer's named set of them read by its ``default``) reads
    ``enable_thinking``, by the template engine's own account of its variables (transformers'
    ``_get_template_variables``), never a model name."""
    if isinstance(template, dict):
        template = template.get("default")
    if not template:
        return False
    from transformers.utils.chat_template_utils import _get_template_variables

    return "enable_thinking" in _get_template_variables(template)


def trained_as_chat(recipe: ApplianceRecipe) -> bool:
    """Whether the run trains its text prompts and answers as chat turns laid out by the chat
    template: on every engine when the model has a chat template and most prompts do not already
    carry that template's markup (:func:`_kept_as_written`). Asked of the run's rows here
    (:func:`_iter_rows_of`) and by the export's calibration (``quantize.calibration_texts``)."""
    if recipe.transform.kind not in _FRAMED_KINDS:
        return False
    return _template(recipe) is not None and not _kept_as_written(recipe)


def _iter_rows_of(recipe: ApplianceRecipe) -> Iterator[Any] | None:
    """Stream the run's own rows (:func:`_iter_run_rows`), framing text prompts and answers in
    turns (``conversational``) where the run trains them so (:func:`trained_as_chat`); ``None``
    where the run names no dataset."""
    stream = _iter_run_rows(recipe)
    if stream is None:
        return None
    if not trained_as_chat(recipe):
        return stream
    from actuator.data.rows import conversational

    def _framed() -> Iterator[Any]:
        for row in stream:
            shape = _text_prompt_shape(row) if isinstance(row, Mapping) else None
            yield conversational(row, shape) if shape is not None else row

    return _framed()


def _rows_of(recipe: ApplianceRecipe) -> list[Any] | None:
    """Materialize :func:`_iter_rows_of` as a list where callers require a sequence."""
    stream = _iter_rows_of(recipe)
    return None if stream is None else list(stream)


_JINJA_TAG = re.compile(r"\{[%\{](.*?)[%\}]\}", re.DOTALL)
_JINJA_STR = re.compile(r"'((?:\\.|[^'\\])*)'|\"((?:\\.|[^\"\\])*)\"")


def _decode_jinja_string(raw: str) -> str:
    """Decode a Jinja string literal body without corrupting non-ASCII UTF-8 characters."""
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n")
    try:
        return normalized.encode("ascii", "backslashreplace").decode("unicode_escape")
    except UnicodeDecodeError:
        return normalized


def _template_string_literals(template: Any) -> list[str]:
    """Distinct non-whitespace string literals inside a Jinja chat template's expressions,
    extracted with Jinja2's lexer (falling back to regexes if lexing is unavailable)."""
    if isinstance(template, dict):
        template = template.get("default")
    if not isinstance(template, str) or not template:
        return []
    found: set[str] = set()
    lexed = False
    try:
        from transformers.utils import chat_template_utils

        jinja2_mod = getattr(chat_template_utils, "jinja2", None)
        if jinja2_mod is not None:
            env = jinja2_mod.Environment()
            for _, token_type, raw in env.lex(template):
                if token_type == "string" and len(raw) >= 2:
                    value = _decode_jinja_string(raw[1:-1])
                    if value.strip():
                        found.add(value)
            lexed = True
    except Exception:  # noqa: BLE001 - Jinja syntax errors or missing optional lexer fall back to regex
        lexed = False
    if not lexed:
        for block in _JINJA_TAG.findall(template):
            for single, double in _JINJA_STR.findall(block):
                raw = single if single else double
                if not raw:
                    continue
                value = _decode_jinja_string(raw)
                if value.strip():
                    found.add(value)
    return sorted(found)


def _turn_holds_reasoning(
    tokenizer: Any, prefix: list[dict[str, Any]], turn: Mapping[str, Any], options: Mapping[str, Any]
) -> bool:
    """Exact template-agnostic probe on one assistant turn."""
    from actuator.adapters.trl.measure import _common_prefix_length, _probed, _rendered

    answer = {key: value for key, value in turn.items() if key != "tool_calls"}
    full = _rendered(tokenizer, [*prefix, answer], **options)
    first, second = (
        _rendered(tokenizer, probe, **options) for probe in _probed(prefix, [turn])
    )
    own = min(_common_prefix_length(full, first), _common_prefix_length(full, second))
    return own < _common_prefix_length(first, second)


def _reasoning_markers(tokenizer: Any) -> tuple[str, ...] | None:
    """The substring markers in ``tokenizer.chat_template`` that can trigger inline reasoning
    rendering inside an assistant turn's ``content``, discovered by probing the template's own
    string literals once (template-agnostic, zero hardcoded tag lists). Returns ``None`` when no
    string template can be inspected (caller falls back to bounded direct probing)."""
    from actuator.adapters.trl.measure import _common_prefix_length, _probed, _rendered

    text = getattr(tokenizer, "tokenizer", tokenizer)
    template = getattr(text, "chat_template", None)
    if isinstance(template, dict):
        template = template.get("default")
    if not isinstance(template, str) or not template:
        return None
    literals = _template_string_literals(template)
    if not literals:
        return ()
    # Candidate delimiters/tags checked in templates (skip huge boilerplate strings).
    candidates = [lit for lit in literals if len(lit) <= 48]
    user = [{"role": "user", "content": "a"}]
    first, second = (
        _rendered(tokenizer, probe)
        for probe in _probed(user, [{"role": "assistant", "content": ""}])
    )
    base_prefix = _common_prefix_length(first, second)

    def _triggers(content: str) -> bool:
        try:
            full = _rendered(tokenizer, [*user, {"role": "assistant", "content": content}])
        except Exception:  # noqa: BLE001 - template may reject multimodal special tokens in text
            return False
        own = min(_common_prefix_length(full, first), _common_prefix_length(full, second))
        return own < base_prefix

    kept: list[str] = []
    # Single-literal probes: test both leading (`lit + x + lit + y`) and interior (`x + lit + y`)
    # so closing-only tags like `</think>` (where `content.split('</think>')[0]` is non-empty)
    # trigger cleanly.
    for lit in candidates:
        if _triggers(f"{lit}x{lit}y") or _triggers(f"x{lit}y"):
            kept.append(lit)

    # Catch templates requiring an open+close pair (e.g. `<think>` AND `</think>`): combine in
    # both sorted and reversed orders, and exclude all superstrings containing `lit` during
    # ablation so literals like `\n</think>\n\n` or `<think>\n\n</think>\n\n` never mask `</think>`.
    remaining = [lit for lit in candidates if not any(marker in lit for marker in kept)]
    if remaining:
        for ordered in (remaining, list(reversed(remaining))):
            combined = "x" + "".join(f"{lit}x" for lit in ordered)
            if _triggers(combined):
                for lit in ordered:
                    if lit in kept:
                        continue
                    without = "x" + "".join(f"{other}x" for other in ordered if lit not in other)
                    if not _triggers(without):
                        kept.append(lit)

    # Also catch templates requiring `content.startswith(open)` + another closing tag, with no
    # literal-count cliff (tool-calling templates routinely hold 20-50 non-alnum literals).
    rest = [lit for lit in candidates if not any(marker in lit for marker in kept)]
    still = [lit for lit in rest if not lit.isalnum()]
    if still:
        for lit in still:
            tail = "".join(f"{other}y" for other in rest if lit not in other)
            if _triggers(f"{lit}x{tail}") and not _triggers(f"x{tail}"):
                kept.append(lit)

    # Keep only minimal markers (drop superstrings already covered by a shorter marker).
    minimal = [
        marker
        for marker in kept
        if not any(other != marker and other in marker for other in kept)
    ]
    return tuple(minimal)


def _answer_turn_sequences(row: Mapping[str, Any]) -> list[list[dict[str, Any]]]:
    """Every conversation sequence in ``row`` whose assistant turns hold dataset answers."""
    if "messages" in row and isinstance(row["messages"], list):
        return [list(row["messages"])]
    prompt = row.get("prompt")
    if isinstance(prompt, list) and isinstance(row.get("completion"), list):
        return [[*prompt, *row["completion"]]]
    sequences: list[list[dict[str, Any]]] = []
    prefix = list(prompt) if isinstance(prompt, list) else []
    for key in ("chosen", "rejected"):
        answer = row.get(key)
        if isinstance(answer, list):
            sequences.append([*prefix, *answer])
    return sequences


def _scan_chat_reasoning(
    tokenizer: Any,
    rows: Iterable[Mapping[str, Any]],
    *,
    max_rows: int = _REASONING_SCAN_ROWS,
    sample_rows: int = _REASONING_SAMPLE_ROWS,
    probe_budget: int = _REASONING_PROBE_BUDGET,
) -> tuple[bool, bool]:
    """Stream ``rows`` in one bounded pass and return ``(has_chat_rows, holds_reasoning)``.

    Exits immediately on the first assistant turn that triggers template reasoning rendering.
    Leading ``sample_rows`` rows are probed directly so short calls (such as single-row preview)
    never pay marker-discovery overhead. Thereafter, plain answers lacking extra turn keys and
    lacking any template reasoning marker discovered by :func:`_reasoning_markers` skip Jinja
    rendering, while turns matching discovered markers or unseen extra keys are verified directly
    without silent false-negative cutoffs."""
    from actuator.adapters.trl.measure import _tools

    markers: tuple[str, ...] | None = ()
    markers_ready = False
    ignored_extra_keys: set[str] = set()
    has_chat = False
    scanned = 0
    speculative_probes = 0
    for row in rows:
        if scanned >= max_rows:
            break
        scanned += 1
        if not isinstance(row, Mapping):
            continue
        if (
            "messages" in row
            or isinstance(row.get("prompt"), list)
            or isinstance(row.get("chosen"), list)
        ):
            has_chat = True
        sequences = _answer_turn_sequences(row)
        if not sequences:
            continue
        in_sample = scanned <= sample_rows
        if not in_sample and not markers_ready:
            markers = _reasoning_markers(tokenizer)
            markers_ready = True
        from actuator.data.rows import clean_chat_template_kwargs

        row_kwargs = clean_chat_template_kwargs(row.get("chat_template_kwargs"))
        options: dict[str, Any] | None = None
        for turns in sequences:
            for index, turn in enumerate(turns):
                if not index or not isinstance(turn, Mapping) or turn.get("role") != "assistant":
                    continue
                if not in_sample:
                    row_extra_keys = {
                        key
                        for key, value in turn.items()
                        if key not in ("role", "content", "tool_calls") and value not in (None, "")
                    }
                    unseen_extra = row_extra_keys - ignored_extra_keys
                    content = turn.get("content")
                    has_marker = (
                        isinstance(content, str)
                        and bool(markers)
                        and any(marker in content for marker in markers)
                    )
                    if not (has_marker or unseen_extra):
                        if not (row_kwargs or markers is None):
                            continue
                        if speculative_probes >= probe_budget:
                            continue
                        speculative_probes += 1
                else:
                    unseen_extra = set()
                if options is None:
                    options = {"tools": _tools(row), **row_kwargs}
                if _turn_holds_reasoning(tokenizer, turns[:index], turn, options):
                    return True, True
                if not in_sample and unseen_extra and not row_kwargs:
                    for extra_key in unseen_extra:
                        try:
                            if not _turn_holds_reasoning(
                                tokenizer,
                                [{"role": "user", "content": "a"}],
                                {"role": "assistant", "content": "a", extra_key: "x"},
                                {},
                            ):
                                ignored_extra_keys.add(extra_key)
                        except Exception:  # noqa: BLE001 - keep probing keys whose template expects structured values
                            logger.debug("synthetic reasoning probe raised for extra key %r", extra_key)
    return has_chat, False


def _holds_reasoning(tokenizer: Any, rows: Iterable[Mapping[str, Any]]) -> bool:
    """Whether any answer in ``rows`` holds reasoning the chat template lays out (rendered via
    :func:`_scan_chat_reasoning`, streaming lazily with early exit and template-agnostic
    pre-filtering)."""
    return _scan_chat_reasoning(tokenizer, rows)[1]


def _jsonl(path: Path) -> list[Any]:
    from actuator.data.jsonl import iter_jsonl_lines

    return [json.loads(line) for line in iter_jsonl_lines(path.read_text(encoding="utf-8"))]


def _read_file(recipe: ApplianceRecipe, path: Path) -> tuple[list[Any], bool]:
    """``(the rows, whether they carry images)`` of ``transform.dataset``'s local file, read by
    the data step's own reader for its format (``actuator.data.rows.rows_as_trained``: a split
    it wrote, or JSON Lines, a JSON array, CSV, Parquet or plain text, each row in the form the
    run's method trains), never as JSON Lines by assumption: what the trainer is given
    (:func:`load_dataset_for`) and every decision made before it trains reads (:func:`_images`,
    :func:`_iter_run_rows`, :func:`_refuse_untemplated_conversations`), read once for all of
    them."""
    from actuator.data.rows import rows_as_trained

    return rows_as_trained(path, recipe.transform.kind)


def dev_dataset_for(recipe: ApplianceRecipe) -> Any:
    """The development rows the data step held out beside ``transform.dataset``
    (``actuator.data.rows.split_parts``), which ``training.select_best`` evaluates each
    epoch's checkpoint on, in the form the training rows take (:func:`load_dataset_for`,
    :func:`_dataset`, :func:`_as_chat`, :func:`_thinking`, :func:`_decoded`).
    A dataset with none is refused before anything is spent (``flows.refuse_before_spending``)."""
    from actuator.data.rows import split_parts

    parts = split_parts(recipe.transform.dataset)
    rows = _jsonl(parts["dev"]) if parts and "dev" in parts else []
    if not rows:  # pragma: no cover - refused before spending
        raise ActuatorDefect(
            f"training.select_best reached the trainer with no development rows beside "
            f"{recipe.transform.dataset}; flows.refuse_before_spending refuses that first"
        )
    ds = _thinking(recipe, _as_chat(recipe, _dataset(rows)))
    return _decoded(_normalize_vlm_image_columns(ds, kind=recipe.transform.kind))


def appliance_device(recipe: ApplianceRecipe) -> str:
    """The one device a run trains on (and, without an ``evaluation:`` profile, both
    measurements are scored on; a profile names its own).

    The declared device lane's (``training.device``, or ``sft.device``, also accepted, as
    ``ApplianceRecipe.trainer_settings`` resolves them) when the recipe declares one;
    otherwise CUDA when present, else the
    CPU. MPS is the declared lane (``training: {device: mps, dtype: float32}``), not a
    default: the appliance's default precision does not reproduce on MPS.
    The ``mlx`` engine trains outside torch and takes
    no device lane (the schema refuses one beside it), so its measurements run on this
    Mac's GPU when torch sees it, else on the CPU; the precision they are scored in is the
    measurement's own (``flows._scoring_numerics``), not decided here.
    """
    import torch

    settings = recipe.trainer_settings
    if settings.device is not None:
        return settings.device
    if settings.engine == "mlx":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def appliance_dtype(recipe: ApplianceRecipe) -> str | None:
    """``schema.run_dtype`` on :func:`appliance_device`: the declared ``training.dtype``, else
    float32 on a processor where PyTorch has no fast bfloat16
    (``hardware.processor_bfloat16``), else ``None``. Read by every load of the run's model
    (:func:`_model_options`), TRL's autocast (:func:`trainer_arguments`) and the precision both
    measurements are scored in (``flows._scoring_numerics``), so such a run that declares no
    dtype trains and is judged as the declared ``device: cpu, dtype: float32`` lane does."""
    from actuator.recipes.hardware import processor_bfloat16
    from actuator.recipes.schema import run_dtype

    return run_dtype(
        recipe.trainer_settings.dtype,
        appliance_device(recipe),
        fast_bfloat16=processor_bfloat16(),
    )


def launched_processes(recipe: ApplianceRecipe) -> tuple[int, int]:
    """``(processes, this process's index)`` as accelerate reads the launcher, before any
    model is loaded.

    accelerate's ``PartialState`` is the state the trainer's ``Accelerator`` is built on;
    taken here with the CPU flag :func:`trainer_arguments` gives the trainer and the run's
    ``ddp_timeout`` (``trainer_args.ddp_timeout``, else transformers' default), it joins the
    process group the trainer then uses and sets this process's device, so a model placed on
    ``cuda`` before the trainer exists lands on this rank's card. The state is one shared
    object that takes its arguments only when first constructed, so the trainer's own
    ``ddp_timeout`` would be ignored if ``PartialState`` were initialized without it first.
    A launcher accelerate does not recognise leaves it one process; one whose state it cannot
    complete (no ``MASTER_ADDR``, a peer that never joins within the timeout) is refused by name."""
    from datetime import timedelta

    from accelerate import PartialState
    from transformers import TrainingArguments

    from actuator.recipes.pipeline import FlowError

    try:
        coerced_args = (
            coerce_dataclass_scalars(recipe.trainer_args, TrainingArguments)
            if recipe.trainer_args
            else {}
        )
        state = PartialState(
            cpu=appliance_device(recipe) == "cpu",
            timeout=timedelta(
                seconds=coerced_args.get("ddp_timeout", TrainingArguments.ddp_timeout)
            ),
        )
    except (ValueError, RuntimeError) as exc:  # torch's store timeout is a RuntimeError
        reason = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        raise FlowError(
            f"accelerate could not read this launch: {reason}. Run it again as `actuator run "
            f"RECIPE --gpus N`, which starts the processes itself, or on one GPU (leave out "
            f"`--gpus`). Nothing was trained."
        ) from exc
    return int(state.num_processes), int(state.process_index)


def launch_engine() -> str | None:
    """The engine accelerate's launcher chose for this process, ``"FSDP1"``, ``"FSDP2"``,
    ``"DEEPSPEED"`` or ``None``, from its launch flags read by its own parser, before any
    model or trainer exists. accelerate's state takes FSDP only on a GPU distributed type and
    DeepSpeed only off the CPU (``state.py:972``, ``:1008``), and compares the flag with
    ``"true"`` where this parser takes any truthy value: the refusals that read this err
    toward refusing. The FSDP version is read as accelerate's FSDP plugin reads it, the
    launcher's ``FSDP_VERSION`` defaulting to 1 (``utils/dataclasses.py:1820-1821``)."""
    import os

    from accelerate.utils import parse_flag_from_env

    if parse_flag_from_env("ACCELERATE_USE_FSDP"):
        return f"FSDP{int(os.environ.get('FSDP_VERSION', '1'))}"
    if parse_flag_from_env("ACCELERATE_USE_DEEPSPEED"):
        return "DEEPSPEED"
    return None


def fsdp_offloaded() -> bool:
    """Whether this process keeps its parameters in CPU memory under FSDP2 (``--fsdp-offload``),
    from the flag accelerate's launcher exports and its FSDP plugin reads
    (``utils/dataclasses.py:1887``)."""
    from accelerate.utils import parse_flag_from_env

    return launch_engine() == "FSDP2" and parse_flag_from_env("FSDP_OFFLOAD_PARAMS")


def rank0_loading() -> bool:
    """transformers' FSDP rank-0 loading condition, its own ``is_fsdp_enabled``
    (``transformers/distributed/fsdp.py:41-47``): under it every process but each node's
    first loads a model as zeros (``modeling_utils.py:4744-4751``). Its third term is an
    initialised process group, so it is read after :func:`launched_processes`."""
    from transformers.integrations import is_fsdp_enabled

    return is_fsdp_enabled()


def launch_read_back(trainer: Any) -> dict[str, Any]:
    """How the trainer was launched, read off its accelerator: ``world_size`` (the processes
    that trained it) and ``distributed_type`` (accelerate's own name and value: ``NO`` for one
    process, ``MULTI_CPU``, ``MULTI_GPU``, ``FSDP``, ``DEEPSPEED``), with ``fsdp_version`` under
    FSDP. The engine that trained is ``training_engine`` (``readback.read_back``); named
    ``engine``, this value would read ``NO`` on every one-process receipt."""
    accelerator = trainer.accelerator
    out: dict[str, Any] = {
        "world_size": int(accelerator.num_processes),
        "distributed_type": str(accelerator.distributed_type.value),
    }
    plugin = getattr(accelerator.state, "fsdp_plugin", None)
    if plugin is not None:
        out["fsdp_version"] = int(plugin.fsdp_version)
    health_monitor = getattr(trainer, "health_monitor", None)
    if health_monitor is not None and callable(getattr(health_monitor, "summary", None)):
        out["grpo_health"] = health_monitor.summary()
    guard_stats_fn = getattr(trainer, "guard_proxy_stats", None)
    if callable(guard_stats_fn):
        stats = guard_stats_fn()
        if stats is not None:
            out["guard_proxy"] = stats
    return out


def liger_unavailable(
    model: str, *, read_hub: bool = True, gguf_file: str | None = None, **shared: Any
) -> str | None:
    """Why Liger cannot run for ``model`` here, or ``None``: torch sees no CUDA device,
    liger-kernel is not importable (TRL's own check, floor 0.8.2, ``trl/import_utils.py:24``;
    transformers' floor of 0.3.0 would pass an install TRL's DPO and GRPO then refuse), or
    the model's type, read from its config (never its weights), is outside Liger's own
    table, where Liger logs at INFO and patches nothing (liger-kernel 0.8.4
    ``monkey_patch.py:3888-3890``) while a receipt would read the toggle as on. The one
    answer for the run's refusal and for ``actuator train``'s presets. ``shared`` is
    ``model_args``' ``trust_remote_code`` when the recipe gives it, which the config read
    takes as :func:`_tokenizer`'s load does."""
    import torch
    from transformers import AutoConfig
    from trl.import_utils import is_liger_kernel_available

    from actuator.recipes.schema import hub_source, is_gguf_source

    if not torch.cuda.is_available():
        return "torch sees no CUDA device here"
    if is_gguf_source(model, gguf_file):
        return (
            "Liger kernels do not operate on packed GGUF weights "
            "(native Triton GGUF kernels run instead)"
        )
    if not is_liger_kernel_available():
        return f"liger-kernel >= 0.8.2 cannot be imported here: {install_command('cuda')}"
    from liger_kernel.transformers.monkey_patch import MODEL_TYPE_TO_APPLY_LIGER_FN

    _register_custom_models()
    source, revision = hub_source(model)
    local_only = {"local_files_only": True} if not read_hub else {}
    try:
        model_type = AutoConfig.from_pretrained(
            source, revision=revision, **local_only, **shared
        ).model_type
    except OSError as exc:
        if not read_hub:
            return None
        return f"the model's config cannot be read here ({exc})"
    if model_type not in MODEL_TYPE_TO_APPLY_LIGER_FN:
        return (
            f"Liger has no kernels for model type {model_type!r} (liger-kernel's "
            f"MODEL_TYPE_TO_APPLY_LIGER_FN), so it would apply nothing while the receipt read "
            f"the toggle as on"
        )
    return None


def padding_free_unavailable(
    *,
    model: str,
    engine: str | None = None,
    read_hub: bool = True,
    gguf_file: str | None = None,
    **shared: Any,
) -> str | None:
    """Why ``training.padding_free`` cannot run here, or ``None``: torch sees no CUDA device,
    or transformers' Hub-kernel loader cannot load :data:`PADDING_FREE_ATTENTION` (kernels
    not installed or outside transformers' window; the kernel not cached while offline,
    where ``docs/usage.md``'s ``LOCAL_KERNELS`` note applies), in the loader's own words. It
    fetches the attention kernel, never the model. The one answer for the run's refusal and
    for ``actuator train``'s presets.

    With ``engine="actuator"``, Actuator's own engine, which never loads the Hub's kernel: the
    attention function's own reason it cannot run here (``fastpath.attention.unavailable``: no
    CUDA device, or a torch without variable-length attention), or a ``model`` it is not built
    for, read from its config with ``shared`` (``model_args``' ``trust_remote_code``;
    ``fastpath.attention_model_problem``, the answer the load takes too). Asked whether or not the
    function is loaded: where it is not (``engine_args.fast_attention: false``, a sharded launch,
    ``fastpath._why_not``), a model it is built for is batched on transformers' own attention and
    mask (``fastpath.attention_implementation``), and any other is not batched padding-free on
    this engine.

    One cause gets its own sentence: Hugging Face telemetry off (``DO_NOT_TRACK=1``) and
    the publisher-trust request refused before it was sent. kernels 0.16.2 then gives the Hub
    client an empty user agent (``kernels/utils.py:887``, ``:926``), the header ends in a space,
    and h11 refuses it (an ``httpx.LocalProtocolError``, which the trust check's ``ValueError``
    carries as its context, ``utils.py:87-93``). kernels 0.18.0 fixes it (kernels issue #926,
    PR #939); transformers 5.15 accepts kernels < 0.17 only (``import_utils.py:154-155``). The
    exception class is the one huggingface_hub re-exports for catching its client's errors
    (``huggingface_hub.utils.httpx``, its utilities reference, "The httpx module")."""
    if engine == "actuator":
        from actuator.adapters.trl.fastpath import attention, attention_model_problem

        why_not = attention.unavailable()
        if why_not is not None:
            return (
                f"padding-free batching on the actuator engine is offered only where Actuator's "
                f"attention function can run, and it cannot run here: {why_not.rstrip('.')}."
            )
        problem = (
            attention_model_problem(model, gguf_file=gguf_file, **shared)
            if read_hub
            else attention_model_problem(model, read_hub=False, gguf_file=gguf_file, **shared)
        )
        if problem is not None:
            return (
                f"padding-free batching on the actuator engine is offered only for a model "
                f"Actuator's attention function is built for; {problem}."
            )
        return None
    import torch
    from huggingface_hub import constants
    from huggingface_hub.utils import httpx
    from transformers.integrations.hub_kernels import load_and_register_attn_kernel

    if not torch.cuda.is_available():
        return "torch sees no CUDA device here"
    if not read_hub:
        return None
    try:
        load_and_register_attn_kernel(PADDING_FREE_ATTENTION)
    except (ImportError, ValueError) as exc:
        if constants.HF_HUB_DISABLE_TELEMETRY and isinstance(
            exc.__context__, httpx.LocalProtocolError
        ):
            return (
                "padding-free batching needs the Hub's FlashAttention kernel, and with Hugging "
                "Face telemetry off (DO_NOT_TRACK=1, Actuator's default) kernels 0.16 cannot "
                "check that kernel's publisher (kernels issue #926, fixed in kernels 0.18, which "
                "transformers 5.15 does not accept yet). Set DO_NOT_TRACK=0 for the run to turn "
                "telemetry on and let it load; the unsloth engine's own padding-free batching is "
                "unaffected."
            )
        return f"FlashAttention ({PADDING_FREE_ATTENTION}) cannot be loaded here: {exc}"
    return None


def cuda_levers_unavailable(
    *,
    liger: bool,
    bitsandbytes: bool,
    model: str,
    padding_free: bool = False,
    engine: str | None = None,
    **shared: Any,
) -> str | None:
    """Why the CUDA levers ``actuator train``'s flags would write cannot run here, or
    ``None``: for ``bitsandbytes`` (the 4-bit base, the 8-bit optimizer), torch sees no
    CUDA device or bitsandbytes cannot be imported
    (transformers' check); for ``liger``, :func:`liger_unavailable` on ``model`` with
    ``shared``; for ``padding_free``, :func:`padding_free_unavailable` for ``engine`` (the
    recipe's ``training.engine``) on ``model`` with ``shared``. Asked by the CLI, which may not
    import torch; this module loads none at import."""
    import torch
    from transformers.utils import is_bitsandbytes_available

    if bitsandbytes:
        if not torch.cuda.is_available():
            return "torch sees no CUDA device here"
        if not is_bitsandbytes_available():
            return f"bitsandbytes cannot be imported here: {install_command('cuda')}"
    if padding_free:
        why_not = padding_free_unavailable(engine=engine, model=model, **shared)
        if why_not:
            return why_not
    return liger_unavailable(model, **shared) if liger else None


def resolve_vllm_weight_sharing(
    recipe: ApplianceRecipe,
    *,
    config: Any = None,
    read_hub: bool = True,
    gpus: int | None = None,
) -> Literal["shared", "sleep", "none"]:
    """Resolve ``training.vllm_weight_sharing`` without initializing CUDA or importing ``torch``.

    Reads ``config.json`` via :func:`actuator.recipes.memory.read_config` when ``auto`` is
    requested and *config* is omitted, then delegates to
    :func:`actuator.recipes.optimizers.resolve_vllm_weight_sharing_auto`.
    """
    settings = recipe.trainer_settings
    raw = getattr(settings, "vllm_weight_sharing", None)
    if not settings.use_vllm or raw in (None, "none", "off", False):
        return "none"
    world_size = gpus if gpus is not None else max(1, int(os.environ.get("WORLD_SIZE", "1")))
    if raw in ("shared", "sleep"):
        if world_size > 1:
            return "none"
        return raw  # type: ignore[return-value]
    if raw != "auto":
        return "none"
    cfg = config
    if cfg is None:
        try:
            from actuator.recipes import memory

            cfg = memory.read_config(
                recipe.model, read_hub=read_hub, gguf_file=recipe.gguf_file
            )
        except Exception:  # noqa: BLE001
            cfg = None
    from actuator.recipes.optimizers import resolve_vllm_weight_sharing_auto

    return resolve_vllm_weight_sharing_auto(cfg, recipe, gpus=world_size)


def _actgra_config_for(recipe: ApplianceRecipe) -> Any:
    """Build a validated :class:`ActGRAConfig` carrying the recipe's seed and clip norm."""
    from actuator.adapters.trl.fastpath.actgra import ActGRAConfig

    trainer_args = recipe.trainer_args if isinstance(recipe.trainer_args, Mapping) else {}
    raw_clip = trainer_args.get("max_grad_norm")
    max_grad_norm: float | None = None
    if raw_clip is not None:
        try:
            clip_val = float(raw_clip)
            if clip_val > 0.0:
                max_grad_norm = clip_val
        except (TypeError, ValueError):
            max_grad_norm = None
    return ActGRAConfig.from_recipe(
        recipe,
        max_grad_norm=max_grad_norm,
        seed=recipe.run.seed,
    )


def refuse_unavailable(recipe: ApplianceRecipe, *, read_hub: bool = True) -> None:
    """What this machine or the declared artifacts cannot honour, refused before anything
    is spent (exit 2): a declared device the machine lacks, no C compiler for Triton on CUDA
    (``errors._NO_COMPILER``; a launcher it built before needs none), an engine, a toggle or a
    ``trainer_args`` key that cannot run here or as written (:func:`_refuse_unavailable_levers`),
    rows with images where they cannot train (:func:`_refuse_image_rows`), a base model
    transformers cannot read or that is already quantized (:func:`_refuse_quantized_base`),
    conversation rows on a model with no chat template (:func:`_refuse_untemplated_conversations`),
    ``training.assistant_only_loss: true`` where TRL cannot mask the assistant's turns
    (:func:`_refuse_assistant_only_loss`), a container task set that cannot be played here or is
    not the one its split was made from (``environments.task_set_unavailable``), a model that
    cannot play the run's tools or whose tool calls TRL cannot read
    (``environments.tools_unavailable``), a chat template whose new tokens LoRA does not train
    (``methods.template_tokens_problem``), weights vLLM cannot be given
    (``methods.vllm_weights_unavailable``), a reward model transformers cannot read or has no
    classifier for (left to its load where the Hub cannot be reached), a teacher it cannot read
    (one it has no class for is refused as it loads), and a distillation teacher whose vocabulary
    is not the student's (token-level KL compares coordinates, so a different tokenizer or
    ``vocab_size`` would compare unrelated tokens). Tokenizers, processors, configs and rows, no
    weights. With ``read_hub=False`` (dry runs), never downloads Hub datasets, uncached Hub
    configs/tokenizers, or Hub attention kernels, and never writes Arrow caches to disk.

    First, the CUDA allocator setting ``training.expandable_segments``
    (:func:`_set_expandable_segments`), before the levers' checks load bitsandbytes and
    attention kernels and before the model loads; then the run's distributed state
    (:func:`launched_processes`, with the run's ``ddp_timeout``), before any check below builds
    an object that makes one at transformers' default: the ``training.optim`` check's
    ``TrainingArguments`` resets accelerate's state and makes its own at 1800 s
    (``training_args.py:1826``, ``:1844-1845``), and the process group keeps the timeout of the
    state that created it (accelerate 1.14.0 ``state.py:221-224``). Axolotl makes the state first
    for the same reason (v0.21.0 ``utils/distributed.py:70-81``)."""
    try:
        import torch
        from transformers import AutoConfig
    except ModuleNotFoundError:
        from actuator import engine

        raise engine.refusal("trl") from None
    if recipe.trainer_settings.engine == "unsloth":
        from actuator.adapters.trl.unsloth import checked_elsewhere

        # Unsloth's own environment trains with its own TRL: these checks ran there.
        if checked_elsewhere(recipe, read_hub=read_hub):
            return

    from actuator.adapters.inference.transformers import model_config
    from actuator.adapters.loading import loaders
    from actuator.adapters.trl.environments import task_set_unavailable, tools_unavailable
    from actuator.adapters.trl.methods import template_tokens_problem, vllm_weights_unavailable
    from actuator.probes.reward import _entries
    from actuator.recipes.pipeline import FlowError, refuse_incompatible
    from actuator.recipes.schema import hub_source

    refuse_incompatible(recipe)  # the context every caller computes (compat.compat_context_for)

    resolved_vllm_sharing = resolve_vllm_weight_sharing(recipe, read_hub=read_hub)
    if read_hub:
        if resolved_vllm_sharing == "sleep":
            _set_expandable_segments(False)
        elif recipe.trainer_settings.expandable_segments is not None:
            _set_expandable_segments(recipe.trainer_settings.expandable_segments)
    launched_processes(recipe)
    if recipe.trainer_settings.route_flagged is not None:
        from actuator.adapters.trl.graft import validate_graft_runtime

        validate_graft_runtime(recipe)
    present = {"cpu": True, "mps": torch.backends.mps.is_available(),
               "cuda": torch.cuda.is_available()}
    for key, device in (
        ("training.device", recipe.trainer_settings.device),
        ("evaluation.device", getattr(recipe.evaluation, "device", None)),
    ):
        if device is not None and not present[device]:
            raise FlowError(
                f"{key}: {device!r} is not available on this machine; declare a device it "
                f"has. Nothing was run."
            )
    devices = {appliance_device(recipe), getattr(recipe.evaluation, "device", None)}
    compiler = "CC" in os.environ or shutil.which("gcc") or shutil.which("clang")  # Triton's rule
    if "cuda" in devices and not compiler and importlib.util.find_spec("triton") is not None:
        from triton.backends.nvidia.driver import CudaUtils

        CudaUtils()  # raises in Triton's own words, unless the launcher is in its cache
    # Hardware, engine, passthrough, and lever checks run before any dataset or Hub read so
    # an unrunnable recipe on this machine is refused immediately without downloading datasets.
    _refuse_unavailable_levers(recipe, read_hub=read_hub)
    _refuse_image_rows(recipe, read_hub=read_hub)
    _refuse_quantized_base(recipe, read_hub=read_hub)
    for entry, _ in _entries(recipe.transform.reward) if recipe.transform.reward else ():
        if entry.startswith("rm:"):  # a reward model, a LoRA adapter's too, as its load reads it
            source, revision = hub_source(entry.removeprefix("rm:").strip())
            try:
                config = model_config(
                    source, revision=revision, local_files_only=not read_hub
                )[0]
            except OSError as exc:  # as _refuse_quantized_base tells them apart
                if isinstance(exc.__cause__ or exc.__context__, ValueError):
                    raise
                continue
            cls = loaders("reward", config)[0]
            if type(config) not in cls._model_mapping:  # its name (RewardModel) is in no auto_map
                cls.from_pretrained(source, config=config)
    _refuse_untemplated_conversations(recipe, read_hub=read_hub)
    _refuse_assistant_only_loss(recipe, read_hub=read_hub)
    problem = (
        task_set_unavailable(recipe)
        or tools_unavailable(recipe, read_hub=read_hub)
        or template_tokens_problem(recipe, read_hub=read_hub)
        or vllm_weights_unavailable(recipe, read_hub=read_hub)
    )
    if problem:
        raise FlowError(f"{problem} Nothing was run.")

    from actuator.adapters.trl.distill import (
        _require_trl_119_feature,
        _trl_supports_async_distill_lora_sync,
        _trl_supports_multi_teacher_distill,
        _trl_supports_sdpo,
        validate_uni_mopd_adapters,
    )
    from actuator.recipes.schema import resolve_distill_teacher

    kind = recipe.transform.kind
    settings = recipe.trainer_settings
    transform = recipe.transform

    if kind == "sdpo":
        _require_trl_119_feature("SDPOTrainer", _trl_supports_sdpo)
        if transform.reward is None and transform.environment is None:
            dw_raw = recipe.trainer_args.get("distillation_weight")
            dw_val = 1.0 if dw_raw is None else float(dw_raw)
            if abs(dw_val - 1.0) > 1e-9:
                raise FlowError(
                    "Feedback-only SDPO (without transform.reward or transform.environment) "
                    f"requires distillation_weight=1.0, got {dw_val:g}. "
                    "Set trainer_args.distillation_weight: 1.0 or add transform.reward / "
                    "transform.environment. Nothing was run."
                )
        sdpo_mode_pre = str(
            recipe.trainer_args.get("distillation_mode") or "sampled_token"
        ).strip().lower()
        sdpo_topk_pre = recipe.trainer_args.get("distillation_topk")
        if sdpo_mode_pre == "topk_logits" and (
            sdpo_topk_pre is None
            or isinstance(sdpo_topk_pre, bool)
            or not isinstance(sdpo_topk_pre, int)
            or sdpo_topk_pre <= 0
        ):
            raise FlowError(
                "transform.kind: sdpo with distillation_mode='topk_logits' requires a positive "
                "integer trainer_args.distillation_topk (for example 100 or 16). Nothing was run."
            )

    if kind in ("sdpo", "self_distill"):
        eff_mode = str(
            recipe.trainer_args.get("distillation_mode")
            or getattr(transform, "distillation_mode", None)
            or ("sampled_token" if kind == "sdpo" else "topk_logits")
        ).strip().lower()
        if (
            bool(getattr(transform, "trsd_trust_region", False))
            and str(getattr(transform, "trsd_divergence", "reverse_kl") or "reverse_kl").strip().lower()
            == "hellinger"
            and eff_mode == "sampled_token"
        ):
            raise FlowError(
                f"transform.trsd_divergence='hellinger' is not supported with {kind} "
                "distillation_mode='sampled_token'; use 'reverse_kl' or set "
                "trainer_args.distillation_mode to 'topk_logits' or 'full_logits'. "
                "Nothing was run."
            )
        if float(getattr(transform, "skald_tilt_init", 0.0) or 0.0) > 0.0 and eff_mode == "sampled_token":
            raise FlowError(
                f"transform.skald_tilt_init > 0.0 is not supported with {kind} "
                "distillation_mode='sampled_token' (tilting requires distribution logits); "
                "set trainer_args.distillation_mode to 'topk_logits' or 'full_logits', or set "
                "transform.skald_tilt_init: 0.0. Nothing was run."
            )

    if kind == "mopd":
        _require_trl_119_feature(
            "AsyncDistillationTrainer (MOPD) with adapter-only vLLM sync",
            _trl_supports_async_distill_lora_sync,
        )
        if importlib.util.find_spec("aiohttp") is None:
            raise FlowError(
                "transform.kind: mopd requires aiohttp>=3.9 for TRL's async rollout worker, "
                f"which is not installed here. Install with {install_command('rl')}. "
                "Nothing was run."
            )
        if importlib.util.find_spec("vllm") is None:
            raise FlowError(
                "transform.kind: mopd requires vLLM for asynchronous student and teacher serving, "
                f"which is not installed here. Install with {install_command('vllm')}. "
                "Nothing was run."
            )
        if settings.use_liger_kernel or bool(recipe.trainer_args.get("use_liger_kernel", False)):
            raise FlowError(
                "transform.kind: mopd requires training.use_liger_kernel: false "
                "(TRL's AsyncDistillationTrainer does not support Liger kernels). Nothing was run."
            )
        if importlib.util.find_spec("kernels") is None:
            raise FlowError(
                "transform.kind: mopd requires the Hugging Face `kernels` package "
                "(TRL's AsyncDistillationTrainer loads Hub flash-attn3/flash-attn4 kernels "
                "for padding-free packed distillation; bare `flash_attn` is not sufficient). "
                f"Install with `uv pip install kernels` or {install_command('cuda')}. Nothing was run."
            )
        if (
            torch.cuda.is_available()
            and not getattr(torch.version, "hip", None)
            and torch.cuda.device_count() > 0
        ):
            oldest = min(
                torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())
            )
            if oldest < (9, 0):
                raise FlowError(
                    "transform.kind: mopd uses TRL AsyncDistillationTrainer's Hub "
                    "flash-attn3/flash-attn4 kernels, which require Hopper or newer NVIDIA GPUs "
                    f"(CUDA compute capability >= 9.0), and this GPU is SM {oldest[0]}.{oldest[1]}. "
                    "Use local on-policy distillation (transform.kind: distill with "
                    "training.distill_on_policy: true) on older GPUs. Nothing was run."
                )

    skald_cards_dir = getattr(transform, "skald_skill_cards_dir", None)
    skald_dir_clean = skald_cards_dir.strip() if isinstance(skald_cards_dir, str) else ""
    if (
        (bool(getattr(transform, "skald_enabled", False)) or bool(skald_dir_clean))
        and skald_dir_clean
        and not skald_dir_clean.startswith("$")
        and skald_dir_clean != "__company_brain_skills__"
    ):
        from actuator.harness.skald import load_and_validate_skill_cards

        load_and_validate_skill_cards(
            skald_dir_clean,
            target_acl_scope=getattr(transform, "acl_scope", None),
        )

    uni_mopd_adapters = getattr(transform, "uni_mopd_init_adapters", ()) or ()
    if uni_mopd_adapters:
        uni_method = str(getattr(transform, "uni_mopd_merge_method", "svd") or "svd").strip().lower()
        uni_rank = getattr(transform, "uni_mopd_target_rank", None)
        if uni_rank is None and recipe.lora is not None:
            uni_rank = int(recipe.lora.r)
        validate_uni_mopd_adapters(
            uni_mopd_adapters,
            expected_base_model=str(recipe.model),
            target_acl_scope=getattr(transform, "acl_scope", None),
            method=uni_method,
            svd_rank=uni_rank if uni_method == "svd" else None,
        )

    if (
        kind == "mopd"
        or (kind == "distill" and bool(getattr(settings, "distill_on_policy", False)))
    ) and bool(getattr(transform, "trsd_trust_region", False)):
        from actuator.adapters.trl.trsd import resolve_chunked_trsd_divergence

        trsd_div = str(getattr(transform, "trsd_divergence", "reverse_kl") or "reverse_kl")
        explicit_div = (
            "trsd_divergence" in getattr(transform, "model_fields_set", ())
            or "trsd_divergence" in recipe.trainer_args
        )
        default_beta = 0.0 if kind == "mopd" else 1.0
        raw_beta = (
            settings.beta if settings.beta is not None else recipe.trainer_args.get("beta")
        )
        eff_beta = default_beta if raw_beta is None else float(raw_beta)
        try:
            resolve_chunked_trsd_divergence(trsd_div, eff_beta, explicit=explicit_div)
        except ValueError as exc:
            raise FlowError(f"{exc} Nothing was run.") from exc

    if kind in ("distill", "mopd"):
        mt_map = getattr(transform, "teacher_models", None)
        if (
            isinstance(mt_map, Mapping)
            and len(mt_map) >= 2
            and isinstance(transform.dataset, str)
            and transform.dataset.strip()
            and not transform.dataset.strip().startswith("$")
        ):
            from actuator.data.rows import DataRefusal, _iter_raw
            from actuator.recipes.pipeline import local_dataset_path

            try:
                local_ds = local_dataset_path(transform.dataset)
            except FlowError:
                local_ds = None
            if (
                local_ds is not None
                and local_ds.is_file()
                and local_ds.suffix.lower() in (".jsonl", ".json", ".parquet", ".csv")
            ):
                inspected_cols: set[str] | None = None
                if local_ds.suffix.lower() == ".parquet":
                    try:
                        import pyarrow.parquet as pq

                        inspected_cols = set(pq.ParquetFile(local_ds).schema_arrow.names)
                    except (ImportError, OSError, ValueError):
                        inspected_cols = None
                if inspected_cols is None:
                    try:
                        first_row = next(_iter_raw(local_ds), None)
                    except (DataRefusal, OSError):
                        first_row = None
                    if isinstance(first_row, Mapping):
                        inspected_cols = {str(k) for k in first_row}
                if inspected_cols is not None and "teacher_id" not in inspected_cols:
                    raise FlowError(
                        f"Multi-teacher {kind} (transform.teacher_models with {len(mt_map)} "
                        f"teachers) requires a 'teacher_id' column in local dataset {local_ds} "
                        f"matching keys {list(mt_map)}; found columns {sorted(inspected_cols)}. "
                        "Add a 'teacher_id' column or switch to single transform.teacher_model. "
                        "Nothing was run."
                    )

    teachers_to_check: list[tuple[str, str]] = []
    if kind in ("distill", "mopd"):
        teacher_models_map = getattr(transform, "teacher_models", None)
        if isinstance(teacher_models_map, Mapping) and teacher_models_map:
            if kind == "distill":
                _require_trl_119_feature(
                    "Multi-teacher on-policy DistillationTrainer (transform.teacher_models)",
                    _trl_supports_multi_teacher_distill,
                )
            for tid, raw_teacher in teacher_models_map.items():
                resolved_teacher = resolve_distill_teacher(str(raw_teacher), recipe.model)
                if resolved_teacher is not None:
                    teachers_to_check.append((f"transform.teacher_models.{tid}", resolved_teacher))
        elif transform.teacher_model is not None:
            resolved_teacher = resolve_distill_teacher(transform.teacher_model, recipe.model)
            if resolved_teacher is not None:
                teachers_to_check.append(("transform.teacher_model", resolved_teacher))

    teachers_to_check = [
        (label, t_id)
        for label, t_id in teachers_to_check
        if not (
            t_id == recipe.model
            and (recipe.tokenizer is None or recipe.tokenizer == recipe.model)
        )
    ]
    if not teachers_to_check:
        return

    def vocabulary(
        key: str,
        tokenizer_id: str,
        model_id: str,
        *,
        is_student: bool = False,
        **shared: Any,
    ) -> tuple[dict[str, int], int] | None:
        (tok, tok_rev), (cfg, cfg_rev) = hub_source(tokenizer_id), hub_source(model_id)
        tokenizers = loaders("distill", None)[1]  # text: rows with images are not distilled
        local_only = {"local_files_only": True} if not read_hub else {}
        try:  # a typo, or a model not cached while offline: the library's reason, by name
            if is_student:
                config = _load_model_config(recipe, read_hub=read_hub).get_text_config()
                vocab = _tokenizer(recipe, images=False, read_hub=read_hub).get_vocab()
            else:
                config = AutoConfig.from_pretrained(
                    cfg, revision=cfg_rev, **local_only, **shared
                ).get_text_config()
                vocab = tokenizers.from_pretrained(
                    tok, revision=tok_rev, **local_only, **shared
                ).get_vocab()
        except OSError as exc:
            if not read_hub or (
                is_student
                and _is_packed_gguf_recipe(recipe)
                and recipe.gguf_file
                and not Path(cfg).expanduser().exists()
            ):
                return None
            reason = " ".join(str(exc).split())
            raise FlowError(f"{key}: {model_id!r} cannot be read here ({reason}). Nothing was "
                            f"run.") from None
        return vocab, config.vocab_size

    # The student's loads take model_args' trust_remote_code, as _tokenizer's does; the
    # teacher's do not, since model_args describe the trained model.
    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    student = vocabulary(
        "model", recipe.tokenizer or recipe.model, recipe.model, is_student=True, **shared
    )
    if student is None:
        return
    for label, teacher_id in teachers_to_check:
        taught = vocabulary(label, teacher_id, teacher_id)
        if taught is not None and student != taught:
            raise FlowError(
                f"{label}: {teacher_id!r} has a different tokenizer vocabulary or "
                f"vocab_size from the student {recipe.model!r}. Distillation here is token-level "
                f"KL and does not implement cross-tokenizer distillation. Nothing was run."
            )


def _refuse_image_rows(recipe: ApplianceRecipe, *, read_hub: bool = True) -> None:
    """Refuse image-carrying rows before spending compute when an unsupported setting is declared."""
    if not _images(recipe, read_hub=read_hub):
        return
    from actuator.recipes.pipeline import FlowError

    try:
        _classes(recipe, images=True, read_hub=read_hub)  # loaders' refusals: unsupported kind, or no image-text class
    except OSError:
        if read_hub:
            raise
        if recipe.transform.kind not in VLM_SUPPORTED_KINDS:
            supported = ", ".join(sorted(VLM_SUPPORTED_KINDS))
            raise FlowError(
                f"transform.kind: {recipe.transform.kind}: rows with images train with "
                f"{supported} through TRL's vision path, and {recipe.model} was asked to train "
                f"on them by {recipe.transform.kind}. Switch transform.kind to one of "
                f"{supported}, or train {recipe.transform.kind} on rows without images. Nothing "
                f"was run."
            ) from None
    settings = recipe.trainer_settings
    if settings.chat_template is not None:
        raise FlowError(
            f"training.chat_template: {settings.chat_template} is cloned onto the model's "
            f"tokenizer, and rows with images are encoded by the model's processor, which TRL "
            f"does not clone a template onto. Remove training.chat_template and train on the "
            f"model's own template. Nothing was run."
        )
    declared = [
        key
        for key, on in (
            ("training.packing", settings.packing),
            ("training.padding_free", settings.padding_free),
            ("training.assistant_only_loss: true", settings.assistant_only_loss is True),
            (
                "trainer_args.truncation_mode: keep_end",
                recipe.trainer_args.get("truncation_mode") == "keep_end"
                and settings.max_length is not None,
            ),
        )
        if on
    ]
    if declared:
        raise FlowError(
            f"{', '.join(declared)}: these rows carry images, and TRL's vision path, which trains "
            f"them, does not take {'this setting' if len(declared) == 1 else 'these settings'}. "
            f"Remove {'it' if len(declared) == 1 else 'them'} from the recipe, or train on rows "
            f"without images. Nothing was run."
        )


def _is_packed_gguf_recipe(recipe: ApplianceRecipe) -> bool:
    """Whether ``recipe`` loads a packed GGUF model directly on CUDA."""
    from actuator.recipes.schema import is_gguf_source

    if recipe.trainer_settings.gguf_packed is False:
        return False
    return is_gguf_source(recipe.model, recipe.gguf_file)


def _register_custom_models() -> None:
    """Register clean-room in-tree model architectures (e.g. ``deepseek_v41``) lazily."""
    try:
        from actuator.adapters.trl.models.deepseek_v41 import register_deepseek_v41

        register_deepseek_v41()
    except ImportError:
        pass


def _resolve_gguf_local_source(
    recipe: ApplianceRecipe, *, read_hub: bool = True, allow_download: bool = False
) -> tuple[str, str | None]:
    """Return ``(local_gguf_or_dir_path, repo_id_or_None)`` for a packed-GGUF recipe.

    Preflight callers leave ``allow_download=False`` so multi-GB GGUF shards are never
    downloaded before ``pipeline.download``.
    """
    from actuator.recipes.schema import hub_source

    source, _revision = hub_source(recipe.model)
    local = Path(source).expanduser()
    if local.exists():
        return str(local), None
    if recipe.gguf_file and allow_download and read_hub:
        from actuator.adapters.trl.methods import pinned_snapshot
        from actuator.compress._gguf_contracts import expand_gguf_shard_patterns

        snapshot = pinned_snapshot(
            recipe.model,
            expand_gguf_shard_patterns(recipe.gguf_file),
            gguf_file=recipe.gguf_file,
        )
        return str(snapshot), source
    return recipe.model, source


def _install_device_move_guard() -> None:
    """Ensure ``transformers.Trainer._move_model_to_device`` never calls ``.to("cuda")`` on
    models with streamed/offloaded layers (idempotent one-time patch)."""
    from transformers import Trainer

    if getattr(Trainer, "_actuator_device_move_guarded", False):
        return
    orig_move = Trainer._move_model_to_device

    def _guarded_move(self: Any, model: Any, device: Any) -> Any:
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        if getattr(model, "_actuator_prevent_device_move", False) or getattr(
            base, "_actuator_prevent_device_move", False
        ):
            return model
        return orig_move(self, model, device)

    Trainer._move_model_to_device = _guarded_move
    Trainer._actuator_device_move_guarded = True


def _load_model_config(recipe: ApplianceRecipe, *, read_hub: bool = True) -> Any:
    """Unified GGUF-aware ``PretrainedConfig`` loader used across pre-load checks."""
    from transformers import AutoConfig

    from actuator.recipes.schema import hub_source

    _register_custom_models()
    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    if _is_packed_gguf_recipe(recipe):
        from actuator.adapters.trl.fastpath.gguf_packed import load_gguf_model_config

        # Preflight config inspection never downloads multi-GB GGUF shards: inspect local or
        # already-cached shards only.
        gguf_src, _repo_id = _resolve_gguf_local_source(
            recipe, read_hub=read_hub, allow_download=False
        )
        return load_gguf_model_config(
            gguf_src,
            gguf_file=recipe.gguf_file,
            tokenizer=recipe.tokenizer,
            trust_remote_code=bool(shared.get("trust_remote_code", False)),
            local_files_only=True,
        )
    source, revision = hub_source(recipe.model)
    local_only = {"local_files_only": True} if not read_hub else {}
    return AutoConfig.from_pretrained(source, revision=revision, **local_only, **shared)


def _refuse_quantized_base(recipe: ApplianceRecipe, *, read_hub: bool = True) -> None:
    """A base model whose checkpoint is already quantized (its ``config.json`` carries a
    ``quantization_config``, as a Hub FP8 or GPTQ repository's does), refused before anything is
    spent, whether or not ``quantization:`` is declared, but for the two stored forms Actuator
    trains from: transformers loads such a checkpoint quantized from its own config, and what is
    merged, scored and exported must be a full-precision model, which only those two give. The
    config is read at the pinned revision, as the model's load reads it, never the weights, and
    from the Hugging Face cache where it is there (no network while a person waits); one
    transformers cannot read as a model's is refused in ``errors.plain_error``'s sentence, whatever
    the engine, since every run measures the untouched model with transformers, and so is one it has
    no class of the run's kind for, by the auto class's own test (``auto_factory.py:355-356``), or
    finds under no such name; one this machine cannot fetch is left to the first load, which names
    why.

    **MXFP4** (a gpt-oss checkpoint's). The actuator and trl engines load it unpacked to full
    precision, transformers' own route and Axolotl's for it (``loading.dequantized``); under
    ``quantization: nf4`` its expert weights are then held in 4 bits as they load
    (:func:`_experts_in_4bit`), since transformers takes no second quantization config beside the
    checkpoint's (5.15.1 ``quantizers/auto.py:251-258``), and its other layers train in 16 bits.
    The unsloth engine trains it in 4 bits, as Unsloth's own gpt-oss notebook loads it
    (``load_in_4bit = True``), so there ``quantization: nf4`` is required: Unsloth's
    documentation names a 16-bit checkpoint of its own for 16-bit LoRA, which Actuator does not
    guess by name. The mlx engine does not load it.

    **bitsandbytes 4-bit** (``loading.stored_in_4bit``, a Hub ``-bnb-4bit`` repository's, which
    Unsloth's notebooks start from): trained as QLoRA trains, a LoRA adapter on its 4-bit layers,
    and merged into the base dequantized by transformers' own route (``loading.full_precision``,
    ``methods.merge_onto_base``), so the export is a full-precision model with no quantization
    config, as Axolotl adopts such a base as it is and merges it. Refused beside it: no ``lora:``
    (4-bit weights do not train themselves); a declared ``quantization: nf4`` its own config
    disagrees with (the checkpoint's own quantization governs, as in Axolotl, and the recipe would
    misstate it); ``training.qat_scheme`` (it trains full-precision weights); the mlx engine; a
    run or a measurement on a device other than CUDA, or without bitsandbytes (transformers' own
    check of its quantizer's environment): the untouched model's measurement is the first load of
    such a checkpoint, before training, so this is where it is refused before anything is spent.
    Every other stored quantization, bitsandbytes 8-bit included, stays refused.

    **``evaluation.vllm`` beside either stored form**, where an lm-eval check runs on it: lm-eval's
    vLLM backend loads the untouched model by its name, and vLLM takes a pre-quantized
    checkpoint's quantization from its config (its documentation at 0.30.0,
    ``docs/features/quantization/bnb.md:22``), so the original would be scored in its stored 4
    bits against a full-precision trained model. Refused, not switched: ``evaluation.vllm`` is the
    user's choice (off by default, ``eval/harness.py:110``); off, the transformers measurement
    scores it in full precision (``loading.dequantized``, ``loading.full_precision``)."""
    from transformers import AutoConfig

    from actuator.adapters.loading import MXFP4, loaders, stored_in_4bit
    from actuator.eval.spec import lm_eval_task
    from actuator.recipes.pipeline import FlowError
    from actuator.recipes.schema import hub_source

    if _is_packed_gguf_recipe(recipe):
        return
    _register_custom_models()
    source, revision = hub_source(recipe.model)
    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    try:
        try:  # the Hugging Face cache first, as recipes/memory.read_config reads a config
            config = AutoConfig.from_pretrained(
                source, revision=revision, local_files_only=True, **shared
            )
        except OSError:
            if not read_hub:
                return
            config = AutoConfig.from_pretrained(source, revision=revision, **shared)
    except OSError as exc:  # unreadable here (the network): the load says
        if isinstance(exc.__cause__ or exc.__context__, ValueError):  # no such folder, or no JSON
            raise
        return
    cls = loaders(recipe.transform.kind, config)[0]
    if not (type(config) in cls._model_mapping or cls.__name__ in getattr(config, "auto_map", {})
            or _images(recipe, read_hub=read_hub)):  # image rows, read last: their class was asked for above
        cls.from_pretrained(source, config=config)  # it has no class for it: raises, loading nothing
    quantized = getattr(config, "quantization_config", None)
    if not quantized:
        return
    method = quantized.get("quant_method") if isinstance(quantized, dict) else None
    engine = recipe.trainer_settings.engine
    if engine == "mlx" and (method == MXFP4 or stored_in_4bit(config)):
        raise FlowError(
            f"model: {recipe.model} is stored quantized ({method or 'bitsandbytes 4-bit'}), "
            f"which training.engine: mlx does not load. Train it with training.engine: actuator, "
            f"trl or unsloth, on a CUDA machine. Nothing was run."
        )
    stored = "MXFP4" if method == MXFP4 else "bitsandbytes 4-bit" if stored_in_4bit(config) else None
    if (
        stored is not None
        and recipe.evaluation is not None
        and recipe.evaluation.vllm
        and any(lm_eval_task(entry.probe) is not None for entry in recipe.preserve)
    ):
        raise FlowError(
            f"evaluation.vllm: model: {recipe.model} is stored in {stored}, and lm-eval's vLLM "
            f"backend loads it as it is stored, so the original would be scored in 4 bits "
            f"against a full-precision trained model. Switch evaluation.vllm off: the "
            f"transformers measurement scores it in full precision. Nothing was run."
        )
    if method == MXFP4:
        if engine == "unsloth" and recipe.quantization is None:
            raise FlowError(
                f"model: {recipe.model} is stored in MXFP4, which training.engine: unsloth trains "
                f"in 4 bits, as Unsloth's own notebook loads it. Add quantization: nf4, or train "
                f"it in 16 bits with training.engine: actuator or trl. Nothing was run."
            )
        return
    if stored_in_4bit(config):
        # BitsAndBytesConfig's own default type, where the stored config names none
        stored_type = (
            quantized.get("bnb_4bit_quant_type", "fp4")
            if isinstance(quantized, dict)
            else getattr(quantized, "bnb_4bit_quant_type", "fp4")
        )
        scheme = recipe.trainer_settings.qat_scheme
        fp8_mode = recipe.trainer_settings.fp8_training
        problem = None
        if recipe.lora is None:
            problem = (
                "lora: a model stored in 4 bits trains a LoRA adapter on its 4-bit layers, and "
                "this recipe trains no adapter. Add lora: {}"
            )
        elif recipe.quantization is not None and recipe.quantization != stored_type:
            problem = (
                f"quantization: {recipe.quantization}: the checkpoint's own 4-bit quantization "
                f"is {stored_type}, and it governs. Remove quantization: {recipe.quantization}"
            )
        elif scheme is not None:
            problem = (
                f"training.qat_scheme: {scheme} trains full-precision weights against a "
                f"quantization, and this checkpoint is stored in 4 bits. Train the original, "
                f"unquantized model, or remove the QAT scheme"
            )
        elif fp8_mode is not None:
            problem = (
                f"training.fp8_training: {fp8_mode} requires 16-bit weights, and this checkpoint "
                f"is stored in 4 bits. Train the original, unquantized model, or remove "
                f"training.fp8_training"
            )
        elif recipe.trainer_settings.lora_merge_aware == "bf16":
            problem = (
                "training.lora_merge_aware: bf16 requires 16-bit base weights, and this "
                "checkpoint is stored in 4-bit; disable lora_merge_aware or use a 16-bit base "
                "model"
            )
        else:
            devices = {appliance_device(recipe), getattr(recipe.evaluation, "device", None)}
            elsewhere = sorted(device for device in devices - {None, "cuda"})
            if elsewhere:
                problem = (
                    f"bitsandbytes' 4-bit layers load on CUDA only, and this run trains or "
                    f"measures on {' and '.join(map(repr, elsewhere))}. Run on a CUDA machine, "
                    f"or train the original, unquantized model"
                )
            else:
                from transformers.quantizers import AutoHfQuantizer

                try:  # bitsandbytes installed and able to run here, by transformers' own check
                    AutoHfQuantizer.from_config(_nf4(recipe)).validate_environment(device_map=None)
                except (ImportError, RuntimeError, ValueError) as exc:
                    problem = (
                        f"{str(exc).rstrip('.')}. The cuda extra installs bitsandbytes on "
                        f"Linux: {install_command('cuda')}"
                    )
        if problem:
            raise FlowError(
                f"{problem}; model: {recipe.model} is stored in bitsandbytes 4-bit. Nothing was "
                f"run."
            )
        return
    how = f"{method} quantization" if method else "a quantization_config in its config.json"
    raise FlowError(
        f"model: {recipe.model} is stored already quantized ({how}), and Actuator merges the "
        f"trained adapter into full-precision weights for the model it checks and exports, "
        f"which a quantized checkpoint cannot give. Train the original, unquantized model, and "
        f"add quantization: nf4 to hold it in 4 bits while it trains. Nothing was run."
    )


def _refuse_untemplated_conversations(recipe: ApplianceRecipe, *, read_hub: bool = True) -> None:
    """Conversation rows on a model whose tokenizer has no chat template
    (:func:`has_chat_template`), refused before anything is spent: their turns have no text
    form, and transformers raises without a template (``tokenization_utils_base.py:3270-3275``),
    first in the reference measurement or the trainer's build, after the spend. Conversation rows
    are TRL's own two tests of the dataset's first row, as the trainer gets it on such a model:
    ``is_conversational`` (``trl/data_utils.py:160-198``: chat and ChatML rows, and the Alpaca,
    Dolly and ShareGPT rows the data step turns into turns) and ``is_conversational_from_value``
    (``:961-998``: ShareGPT's ``from``/``value`` turns, which TRL's SFT turns into turns itself,
    ``sft_trainer.py:1510-1517``). The first row is a local file's as the trainer is given it
    (:func:`_read_file`, whatever its format; a file the data step cannot read is refused in its
    words), or a Hub dataset's through the data step's one Hub loader
    (``actuator.data.rows.load_hub``, which downloads it now, as the trainer would, and refuses a
    failed read in its own words). Text rows, and prompt/completion rows given as text (turns
    only where the model has a chat template, :func:`frames_as_chat`), need none. A tokenizer
    this machine cannot read is left to the first load."""
    if not recipe.transform.dataset:
        return
    from trl.data_utils import is_conversational, is_conversational_from_value

    from actuator.recipes.pipeline import FlowError, local_dataset_path

    path = local_dataset_path(recipe.transform.dataset)
    if path is None:
        if not read_hub:
            return
        from actuator.data.rows import load_hub

        hub = load_hub(recipe.transform.dataset)
        first = hub[0] if len(hub) else None
    elif path.is_file():
        rows = _read_file(recipe, path)[0]
        first = rows[0] if rows else None
    else:
        return
    if not isinstance(first, dict) or not (
        is_conversational(first) or is_conversational_from_value(first)
    ):
        return
    try:
        if has_chat_template(recipe, read_hub=read_hub):
            return
    except (OSError, ValueError):
        return
    raise FlowError(
        f"transform.dataset: the rows are conversations (the turns of a chat), and "
        f"{recipe.tokenizer or recipe.model} has no chat template to lay their turns out with "
        f"(a base model rather than a chat one). Choose an instruct (chat) model, or give the "
        f"rows as prompt and completion or as plain text. Nothing was run.",
        code="no_chat_template",
        facts={"model": recipe.tokenizer or recipe.model},
        remedies=({"choose": "model"}, {"choose": "data"}),
    )


def _refuse_assistant_only_loss(recipe: ApplianceRecipe, *, read_hub: bool = True) -> None:
    """Refuse ``training.assistant_only_loss: true`` where TRL cannot mask the assistant's turns.
    Runs after :func:`_refuse_image_rows` (beside image rows the vision refusal applies first).
    With ``read_hub=False`` (dry runs), never downloads Hub datasets or tokenizers and checks a
    local dataset in memory without writing an Arrow cache."""
    if not recipe.trainer_settings.assistant_only_loss:
        return
    if read_hub:
        try:
            tokenizer = _tokenizer(recipe, images=False)
        except OSError:
            from actuator.recipes.schema import hub_source

            if (
                _is_packed_gguf_recipe(recipe)
                and recipe.gguf_file
                and not Path(hub_source(recipe.model)[0]).expanduser().exists()
            ):
                return
            raise
        dataset = load_dataset_for(recipe)  # the rows as the trainer gets them
        _assistant_only_loss(recipe, tokenizer, dataset, refusal="Nothing was run.")
        return
    if not recipe.transform.dataset:
        return
    from actuator.recipes.pipeline import local_dataset_path

    path = local_dataset_path(recipe.transform.dataset)
    if path is None or not path.is_file():
        return
    rows = _read_file(recipe, path)[0]
    if not rows:
        return
    try:
        tokenizer = _tokenizer(recipe, images=False, read_hub=False)
    except OSError:
        return
    first = rows[0]
    if isinstance(first, Mapping):
        shape = _text_prompt_shape(first)
        if shape is not None and frames_as_chat(recipe, read_hub=False):
            from actuator.data.rows import conversational

            first = conversational(dict(first), shape)
    _assistant_only_loss(recipe, tokenizer, [first], refusal="Nothing was run.")


def _refuse_unavailable_levers(recipe: ApplianceRecipe, *, read_hub: bool = True) -> None:
    """The memory and speed toggles, each refused by name with
    its component's own reason where it cannot run: a run that does not train on CUDA, or a
    component that is not installed, or (Liger) a model type its table does not patch, or
    (activation offloading) an installed TRL below 1.14.0, whose offloading corrupts the
    gradients (fixed upstream by TRL PR #7195), checked first since no device
    escapes it (the CUDA refusal would send the user to CUDA). Each check is the
    component's: transformers' own quantizer and optimizer resolution, TRL's Liger check and
    Liger's own model-type table (read from the model's config, never its weights),
    transformers' Hub-kernel loader (which fetches the small attention kernel, never the
    model; on the actuator engine, Actuator's attention function's own check and the model's
    type, read from its config, :func:`padding_free_unavailable`), the installed TRL's version.
    The actuator engine's fast path refuses nothing here: a part that cannot run reports why in
    the receipt and the run trains without it (``fastpath.install``).

    Then the engine and generation choices, each with its own module's answer
    (``unsloth.unsloth_unavailable`` on the recipe, ``methods.vllm_unavailable`` on this
    machine); ``transform.merge_back`` without mergekit installed, which would fail only after
    training; ``trainer_args`` names the method's
    installed TRL config does not have
    (``recipes.schema.trainer_args_problem``, which also refuses the keys the recipe owns:
    the one list of them, ``recipes.schema.OWNED_TRAINER_ARGS``); the other passthroughs:
    ``lora_args`` against PEFT's ``LoraConfig`` (``methods.lora_args_problem``), ``model_args``
    and ``engine_args`` (:func:`passthrough_problem`); ``training.qat_scheme`` where it cannot
    run (:func:`_qat_problem`); ``training.assistant_only_loss: true`` where TRL cannot mask the
    assistant's turns; and
    ``training.lr_scheduler_type`` against transformers' own schedules, beside
    ``training.optim``. What the document alone refuses (an engine's methods, ``select_best``
    on a method that keeps its last step) is the schema's."""
    from actuator.adapters.trl.methods import lora_args_problem
    from actuator.recipes.pipeline import FlowError

    settings = recipe.trainer_settings
    if settings.engine == "unsloth":
        from actuator.adapters.trl.unsloth import (
            REMEDIES,
            environment_problem,
            unsloth_unavailable,
        )

        why_not = (
            unsloth_unavailable(recipe)
            if read_hub
            else unsloth_unavailable(recipe, read_hub=False)
        )
        if why_not:
            from actuator import engine

            # Unsloth trains on an NVIDIA GPU: without one, installing it cannot help, and
            # Actuator's own engine is the way on.
            if engine.machine() != "cuda":
                raise engine.unrunnable("unsloth")
            # No environment to train in (not installed, or left beside a TRL newer than it
            # takes): the add-on of the same name makes one (server.addons).
            missing = environment_problem() is not None
            again = missing and importlib.util.find_spec("unsloth") is not None
            raise FlowError(
                f"training.engine: unsloth: {why_not} Nothing was run.",
                code="addon_missing" if missing else None,
                facts=({"addon": "unsloth", **({"again": True} if again else {})}
                       if missing else {}),
                remedies=REMEDIES if missing else (),
            )
    if settings.use_vllm:
        from actuator.adapters.trl.methods import vllm_unavailable

        # This machine only: the recipe's own vLLM check (server mode's second GPU) runs in
        # the launching process, before the launcher hides the server's GPU from this one.
        why_not = vllm_unavailable()
        if why_not:
            raise FlowError(f"training.use_vllm: {why_not} Nothing was run.")
    if recipe.transform.merge_back is not None and importlib.util.find_spec("mergekit") is None:
        raise FlowError(
            "transform.merge_back: merging needs the [merge] extra (mergekit is not installed): "
            f"install Model Merging from the app, or run {install_command('merge')}. "
            "Nothing was run.",
            code="addon_missing",
            facts={"addon": "merge"},
            remedies=({"addon": "merge"}, {"command": install_command("merge")}),
        )
    if recipe.trainer_args:
        from dataclasses import fields

        from actuator.recipes.schema import trainer_args_problem

        # Validate passthrough keys against the installed TRL config and owned recipe keys.
        config = _config_class(recipe)
        coerced_trainer = coerce_dataclass_scalars(recipe.trainer_args, config)
        checked_trainer = (
            recipe.model_copy(update={"trainer_args": coerced_trainer})
            if coerced_trainer != recipe.trainer_args
            else recipe
        )
        allowed_fields = {f.name for f in fields(config)}
        config_label = config.__name__
        if recipe.transform.kind == "grpo":
            from actuator.adapters.trl.environments import trains_on_harness

            if trains_on_harness(recipe):
                from trl.experimental.async_grpo import AsyncGRPOConfig

                allowed_fields |= {f.name for f in fields(AsyncGRPOConfig)}
                config_label = f"{config.__name__}/AsyncGRPOConfig"
        elif recipe.transform.kind == "mopd":
            # Launcher-consumed vLLM server sizing overrides (filtered out before AsyncDistillationConfig).
            allowed_fields |= {"vllm_max_model_length", "vllm_gpu_memory_utilization"}
        problem = trainer_args_problem(checked_trainer, allowed_fields, config=config_label)
        if problem:
            raise FlowError(f"{problem}. Nothing was run.")
    checked_lora = recipe
    if recipe.lora_args:
        from peft import LoraConfig

        coerced_lora = coerce_dataclass_scalars(recipe.lora_args, LoraConfig)
        if coerced_lora != recipe.lora_args:
            checked_lora = recipe.model_copy(update={"lora_args": coerced_lora})
    for problem in (
        lora_args_problem(checked_lora),
        passthrough_problem(recipe),
        _qat_problem(recipe),
        _fp8_training_problem(recipe),
    ):
        if problem:
            raise FlowError(f"{problem.rstrip('.')}. Nothing was run.")
    if recipe.transform.init_adapter_path is not None:
        from actuator.recipes.memory import validate_init_adapter_envelope

        validate_init_adapter_envelope(recipe.transform.init_adapter_path, recipe)
    if settings.activation_offloading:
        from importlib.metadata import version

        from actuator.adapters.trl._seams import _minor_of

        installed = version("trl")
        minor = _minor_of(installed)
        if minor is None or minor < (1, 14):
            raise FlowError(
                f"training.activation_offloading: TRL {installed}'s activation offloading "
                f"corrupts the gradients. Its OffloadActivations "
                f"(trl/models/activation_offloading.py) copies a saved tensor that is a view on "
                f"a second CUDA stream and frees the copy while the backward pass may still "
                f"read it (with TRL's default chunked loss, every loss chunk after the first), "
                f"a stream race TRL fixed in 1.14.0 (huggingface/trl PR #7195). "
                f"Switch it off; TRL 1.14.0 "
                f"or later admits it. Nothing was run."
            )
    # nf4 by name: the mlx engine's affine4 (the schema takes it on that engine alone) is
    # mlx-lm's own quantization, which needs neither CUDA nor bitsandbytes, and an mlx run is
    # asked here too wherever torch is installed beside mlx-lm.
    from actuator.recipes.schema import offload_layers_active

    nf4 = recipe.quantization == "nf4"
    cuda_only = [
        name
        for name, on in (
            ("quantization: nf4", nf4),
            ("training.fp8_training", settings.fp8_training is not None),
            ("training.experts_in_4bit", settings.experts_in_4bit is True),
            ("training.ple_cpu_offload", settings.ple_cpu_offload is True),
            ("training.cpu_offload_activations", settings.cpu_offload_activations is True),
            ("training.offload_layers", offload_layers_active(settings.offload_layers)),
            ("training.engram_offload", settings.engram_offload in ("gpu", "ram", "ssd")),
            ("training.gguf_packed", _is_packed_gguf_recipe(recipe)),
            ("training.use_liger_kernel", settings.use_liger_kernel),
            ("training.padding_free", settings.padding_free),
            ("training.activation_offloading", settings.activation_offloading),
            ("training.expandable_segments", settings.expandable_segments),
            ("transform.kind: mopd", recipe.transform.kind == "mopd"),
        )
        if on
    ]
    device = appliance_device(recipe)
    if cuda_only and device != "cuda":
        raise FlowError(
            f"{', '.join(cuda_only)}: CUDA only (bitsandbytes' 4-bit layers, Liger's Triton "
            f"kernels, FlashAttention, TRL's offloading streams, the CUDA allocator's "
            f"expandable segments), and this run trains on {device!r}. Switch it off, or run "
            f"on a CUDA machine. Nothing was run."
        )
    if settings.cpu_offload_activations:
        if offload_layers_active(settings.offload_layers):
            raise FlowError(
                "training.cpu_offload_activations cannot combine with training.offload_layers "
                "because 3-tier layer streaming manages its own layer-boundary checkpointing. "
                "Disable one of the two. Nothing was run."
            )
        t_args = recipe.trainer_args or {}
        try:
            _normalize_cpu_offload_checkpoint_args(t_args)
        except ActuatorRefusal as exc:
            raise FlowError(f"{exc} Nothing was run.") from None
    from actuator.adapters.trl.vllm_placement import is_sequential_vllm

    if is_sequential_vllm(settings.vllm_mode, use_vllm=settings.use_vllm) and (
        settings.select_best
        or settings.early_stopping_patience is not None
        or (recipe.trainer_args or {}).get("load_best_model_at_end") is True
    ):
        raise FlowError(
            "training.vllm_mode: sequential does not support training.select_best, "
            "training.early_stopping_patience, or trainer_args.load_best_model_at_end. "
            "Remove them or switch to training.vllm_mode: colocate or server. Nothing was run."
        )
    extra = f"The cuda extra installs it on Linux: {install_command('cuda')}."
    if nf4 or settings.experts_in_4bit is True:
        from transformers.quantizers import AutoHfQuantizer

        try:
            AutoHfQuantizer.from_config(_nf4(recipe)).validate_environment(device_map=None)
        except (ImportError, RuntimeError, ValueError) as exc:
            label = "quantization: nf4" if recipe.quantization is not None else "training.experts_in_4bit"
            raise FlowError(f"{label}: {exc} {extra} Nothing was run.") from None
    # The model's config reads take model_args' trust_remote_code, as _tokenizer's load does.
    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    if read_hub and not _is_packed_gguf_recipe(recipe) and (
        settings.use_liger_kernel or (settings.padding_free and settings.engine == "actuator")
    ):
        # Surface gated/private/missing/offline Hub access failures cleanly through plain_error
        # instead of wrapping them under training.use_liger_kernel or training.padding_free.
        from transformers import AutoConfig

        from actuator.recipes.schema import hub_source

        source, revision = hub_source(recipe.model)
        try:
            AutoConfig.from_pretrained(source, revision=revision, **shared)
        except Exception as exc:
            if plain_error(exc) is not None:
                raise
    from actuator.recipes.optimizers import is_actgra_optimizer, is_custom_optimizer

    if settings.use_liger_kernel and not is_actgra_optimizer(settings.optim):
        why_not = liger_unavailable(
            recipe.model, read_hub=read_hub, gguf_file=recipe.gguf_file, **shared
        )
        if why_not:
            raise FlowError(
                f"training.use_liger_kernel: {why_not}. Switch it off, or run where it can. "
                f"Nothing was run."
            )
    if settings.padding_free and settings.engine != "unsloth":  # Unsloth brings its attention
        why_not = padding_free_unavailable(
            engine=settings.engine,
            model=recipe.model,
            read_hub=read_hub,
            gguf_file=recipe.gguf_file,
            **shared,
        )
        if why_not:
            raise FlowError(f"training.padding_free: {why_not} Nothing was run.")
    if settings.optim is not None and not is_custom_optimizer(settings.optim):
        from transformers import Trainer, TrainingArguments

        try:  # an unknown name is refused with transformers' list of valid ones; a known
            # one is resolved as the trainer will, to its missing package or setting
            Trainer.get_optimizer_cls_and_kwargs(
                TrainingArguments(optim=settings.optim, report_to=[])
            )
        except (ImportError, ValueError) as exc:
            raise FlowError(f"training.optim: {exc} Nothing was run.") from None
    if settings.lr_scheduler_type is not None:
        from transformers import SchedulerType

        names = [schedule.value for schedule in SchedulerType]  # trainer_utils.py:561
        if settings.lr_scheduler_type not in names:
            raise FlowError(
                f"training.lr_scheduler_type: {settings.lr_scheduler_type!r} is not a schedule "
                f"transformers has; it has {', '.join(names)}. Nothing was run."
            )


_CONFIGS = {
    "sft": ("trl", "SFTConfig"),
    "distill": ("trl", "SFTConfig"),
    "self_distill": ("trl.experimental.sdft", "SDFTConfig"),
    "sdpo": ("trl.experimental.sdpo", "SDPOConfig"),
    "mopd": ("trl.experimental.async_distillation", "AsyncDistillationConfig"),
    "dpo": ("trl", "DPOConfig"),
    "kto": ("trl", "KTOConfig"),
    "orpo": ("trl.experimental.orpo", "ORPOConfig"),
    "simpo": ("trl.experimental.cpo", "CPOConfig"),
    "grpo": ("trl", "GRPOConfig"),
    "reward": ("trl", "RewardConfig"),
    "circuit_breaker": ("actuator.adapters.trl.circuit_breaker", "CircuitBreakerConfig"),
}
"""The TRL config class each method's trainer is built with (the off-policy distillation tier's
is ``SFTConfig``; on-policy distillation's is ``DistillationConfig``, :func:`_config_class`)."""


def _config_class(recipe: ApplianceRecipe) -> Any:
    import importlib

    kind = recipe.transform.kind
    on_policy = kind == "distill" and recipe.trainer_settings.distill_on_policy
    module, name = ("trl", "DistillationConfig") if on_policy else _CONFIGS[kind]
    try:
        return getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError):
        if module.startswith("trl.experimental."):
            try:
                return getattr(importlib.import_module("trl"), name)
            except (ImportError, AttributeError):
                if kind in ("sdpo", "mopd", "self_distill"):
                    from actuator.adapters.trl.distill import _require_trl_119_feature

                    _require_trl_119_feature(f"{kind} ({name})", False)
        raise


def _config_fields(recipe: ApplianceRecipe) -> set[str]:
    from dataclasses import fields

    return {f.name for f in fields(_config_class(recipe))}


def passthrough_problem(recipe: ApplianceRecipe) -> str | None:
    """Why ``model_args`` or ``engine_args`` cannot be passed as written, or ``None``;
    ``lora_args`` is ``methods.lora_args_problem``'s.

    ``model_args`` go to the model's ``from_pretrained`` as TRL's ``model_init_kwargs`` do
    (TRL 1.14.2 ``trainer/utils.py`` ``create_model_from_path``, ``**model_init_kwargs``),
    every one of this run's loads of the model (:func:`_model_options`). transformers takes
    nearly all of them through ``**kwargs`` (``modeling_utils.py:4101-4127``, then the config's
    own fields), so, as in TRL, only the keys Actuator passes itself are refused, by name, with
    the recipe key that sets each (:func:`_owned_loading`). ``engine_args`` are Unsloth's
    loader's on the unsloth engine (``unsloth.engine_args_problem``: the engine, a key also in
    ``lora_args`` or ``model_args``, PEFT's module-selecting keys, which belong in ``lora_args``, a
    key the engine passes, a name the loader does not take)
    and the fast path's switches on the actuator engine, which the recipe's schema checks."""
    from actuator.adapters.trl.unsloth import engine_args_problem

    owned = _owned_loading(recipe)
    problems = [
        f"model_args.{key}: set by {owned[key]}; set it there (each setting has one home in a "
        f"recipe)"
        for key in recipe.model_args
        if key in owned
    ]
    problem = engine_args_problem(recipe)
    if problem:
        problems.append(problem)
    return "; ".join(problems) or None


def _owned_loading(recipe: ApplianceRecipe) -> dict[str, str]:
    """The ``from_pretrained`` keys Actuator passes for this recipe, each with the recipe key that
    decides it: the pinned revision, the precision, the 4-bit base and the placement always (the
    homes the recipe gives them, whether or not this run passes them); the attention, which on
    the actuator engine ``engine_args.fast_attention`` decides while it is on (Actuator's own for
    the model types it is built for, else transformers' default), as the recipe's schema has it,
    and elsewhere FlashAttention under ``training.padding_free``; one score per row for a reward
    model; and on the unsloth engine every argument the engine passes to Unsloth's loader."""
    owned = {
        "revision": "model: (owner/repo@revision)",
        "dtype": "training.dtype",
        "torch_dtype": "training.dtype",
        "quantization_config": "quantization:",
        "device_map": "Actuator, which places the model on the device it trains on",
    }
    if recipe.trainer_settings.engine == "actuator":
        if recipe.engine_args.get("fast_attention", True):
            owned["attn_implementation"] = (
                "engine_args.fast_attention (Actuator's attention where it applies; set it to "
                "false to choose another)"
            )
    elif recipe.trainer_settings.padding_free:
        owned["attn_implementation"] = "training.padding_free (FlashAttention 2)"
    if recipe.transform.kind == "reward":  # methods.model_class loads one score per row
        owned["num_labels"] = "transform.kind: reward (one score per row)"
    if recipe.trainer_settings.engine == "unsloth":
        from actuator.adapters.trl.unsloth import _arguments

        loading, _adapting = _arguments(recipe)
        owned.update({key: "the unsloth engine's loader" for key in loading if key not in owned})
    return owned


QAT_SCHEMES = (
    "int4",
    "int8",
    "fp8-int4",
    "fp8-fp8",
    "int8-int4",
    "phone-deployment",
    "nvfp4",
    "mxfp4",
    "mxfp8",
    "cactus",
    "ste-1.58",
    "ste-2bit",
)
"""``training.qat_scheme`` names supported across the actuator, trl and unsloth engines
(the mlx engine refuses the setting); ``phone-deployment`` aliases ``int8-int4``."""

_QAT_ON_TRL: dict[str, int | None] = {
    "int4": 128,
    "int8": None,
    "fp8-int4": 128,
    "fp8-fp8": None,
    "nvfp4": 16,
    "mxfp4": 32,
    "mxfp8": 32,
    "ste-1.58": None,
    "ste-2bit": None,
}
"""The schemes the TRL and actuator engines build directly, each with the group size its
linear layers' ``in_features`` must divide (``None``: every eligible linear layer).
``nvfp4``, ``mxfp4``, and ``mxfp8`` use torchao's prototype Blackwell fake-quantize configs
(SM100+); ``ste-1.58`` and ``ste-2bit`` use Actuator's clean-room pure-PyTorch STE QAT.
``int8-int4``, ``phone-deployment``, and ``cactus`` remain on the unsloth engine."""

_BLACKWELL_QAT_SCHEMES = frozenset({"nvfp4", "mxfp4", "mxfp8"})
_STE_QAT_SCHEMES = frozenset({"ste-1.58", "ste-2bit"})
_FP8_TRAINING_MODES = ("tensorwise", "rowwise")
_QAT_LORA_PARTS = frozenset(
    {"lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B", "lora_magnitude_vector"}
)
_QAT_EXCLUDED_PARTS = frozenset(
    {"lm_head", "embed_tokens", "wte", "wpe", "embed_in", "embed_out", "score"}
)
_BIAS_PRESERVING_QAT_CLASSES: dict[tuple[type, Any], type] = {}


def _output_head_module_ids(model: Any) -> set[int]:
    """Collect module IDs for the output head and every descendant inside it.

    Traverses ``head.modules()`` across ``model``, ``model.get_base_model()``, and
    ``model.base_model`` so PEFT ``ModulesToSaveWrapper`` children (for example
    ``lm_head.modules_to_save.default``) are excluded consistently alongside the wrapper.
    """
    ids: set[int] = set()
    candidates: list[Any] = [model]
    get_base = getattr(model, "get_base_model", None)
    if callable(get_base):
        with contextlib.suppress(Exception):
            base = get_base()
            if base is not None:
                candidates.append(base)
    raw_base = getattr(model, "base_model", None)
    if raw_base is not None:
        candidates.append(raw_base)
    for candidate in candidates:
        getter = getattr(candidate, "get_output_embeddings", None)
        if callable(getter):
            try:
                head = getter()
            except Exception:  # noqa: BLE001
                head = None
            if head is not None:
                ids.add(id(head))
                modules_fn = getattr(head, "modules", None)
                if callable(modules_fn):
                    for desc in modules_fn():
                        ids.add(id(desc))
    return ids


def _bias_preserving_mx_class(base_cls: type, autograd_cls: Any) -> type:
    """Subclass ``MXFakeQuantizedLinear`` to add ``self.bias`` outside the custom autograd op.

    In ``torchao 0.18.0``, ``_MXQuantizedForwardFakeQuantizedBackward.backward`` returns ``None``
    for the bias gradient, silently dropping bias updates on biased linears (e.g. Qwen2.5
    attention projections) during full fine-tuning. Passing ``bias=None`` into the custom op and
    adding ``self.bias`` afterward preserves exact forward numerics, full autograd bias gradients,
    and ``isinstance(..., MXFakeQuantizedLinear)`` compatibility with ``QATConfig(step='convert')``.
    """
    key = (base_cls, autograd_cls)
    cached = _BIAS_PRESERVING_QAT_CLASSES.get(key)
    if cached is not None:
        return cached

    class _BiasPreservingMXFakeQuantizedLinear(base_cls):  # type: ignore[valid-type,misc]
        def forward(self, x: Any) -> Any:
            fq = autograd_cls.apply(
                x, self.weight, None, self.activation_config, self.weight_config
            )
            assert fq.dtype == x.dtype
            if self.bias is not None:
                bias = self.bias if self.bias.dtype == fq.dtype else self.bias.to(dtype=fq.dtype)
                fq = fq + bias
            return fq

    _BIAS_PRESERVING_QAT_CLASSES[key] = _BiasPreservingMXFakeQuantizedLinear
    return _BiasPreservingMXFakeQuantizedLinear


def _bias_preserving_nvfp4_class(base_cls: type, autograd_cls: Any) -> type:
    """Subclass ``NVFP4FakeQuantizedLinear`` to add ``self.bias`` outside the custom autograd op.

    In ``torchao 0.18.0``, ``_NVFP4QuantizedForwardFakeQuantizedBackward.backward`` returns
    ``None`` for the bias gradient. Passing ``bias=None`` into the custom op and adding
    ``self.bias`` afterward preserves exact bias gradients while remaining an instance of
    ``NVFP4FakeQuantizedLinear`` so ``QATConfig(step='convert')`` restores plain ``nn.Linear``.
    """
    key = (base_cls, autograd_cls)
    cached = _BIAS_PRESERVING_QAT_CLASSES.get(key)
    if cached is not None:
        return cached

    class _BiasPreservingNVFP4FakeQuantizedLinear(base_cls):  # type: ignore[valid-type,misc]
        def forward(self, x: Any) -> Any:
            if x.dim() > 2:
                orig_shape = x.shape
                x_in = x.reshape(-1, orig_shape[-1])
            else:
                orig_shape = None
                x_in = x
            fq = autograd_cls.apply(
                x_in, self.weight, None, self.activation_config, self.weight_config
            )
            assert fq.dtype == x.dtype
            if orig_shape is not None:
                fq = fq.reshape(*orig_shape[:-1], fq.shape[-1])
            if self.bias is not None:
                bias = self.bias if self.bias.dtype == fq.dtype else self.bias.to(dtype=fq.dtype)
                fq = fq + bias
            return fq

    _BIAS_PRESERVING_QAT_CLASSES[key] = _BiasPreservingNVFP4FakeQuantizedLinear
    return _BiasPreservingNVFP4FakeQuantizedLinear


def _enable_blackwell_qat_bias_grad(model: Any, scheme: str) -> int:
    """Patch prepared MX/NVFP4 fake-quantized linears with bias so bias gradients propagate.

    Swaps ``module.__class__`` in-place to a thin subclass of ``MXFakeQuantizedLinear`` or
    ``NVFP4FakeQuantizedLinear`` so parameter identities (optimizer state) and ``QATConfig``
    convert dispatch remain intact. Returns the number of patched biased modules.
    """
    import importlib

    mx_cls = mx_autograd = None
    nv_cls = nv_autograd = None
    try:
        mx_mod = importlib.import_module("torchao.prototype.qat.mx")
        mx_cls = getattr(mx_mod, "MXFakeQuantizedLinear", None)
        mx_autograd = getattr(mx_mod, "_MXQuantizedForwardFakeQuantizedBackward", None)
    except ImportError:
        pass
    try:
        nv_mod = importlib.import_module("torchao.prototype.qat.nvfp4")
        nv_cls = getattr(nv_mod, "NVFP4FakeQuantizedLinear", None)
        nv_autograd = getattr(nv_mod, "_NVFP4QuantizedForwardFakeQuantizedBackward", None)
    except ImportError:
        pass

    patched = 0
    for name, module in model.named_modules():
        bias = getattr(module, "bias", None)
        if bias is None:
            continue
        if mx_cls is not None and isinstance(module, mx_cls):
            if mx_autograd is None:
                if getattr(bias, "requires_grad", False):
                    raise ActuatorRefusal(
                        f"training.qat_scheme: {scheme} cannot guarantee bias gradients on "
                        f"biased layer {name!r} with this torchao build (missing "
                        f"_MXQuantizedForwardFakeQuantizedBackward)."
                    )
                continue
            module.__class__ = _bias_preserving_mx_class(mx_cls, mx_autograd)
            patched += 1
        elif nv_cls is not None and isinstance(module, nv_cls):
            if nv_autograd is None:
                if getattr(bias, "requires_grad", False):
                    raise ActuatorRefusal(
                        f"training.qat_scheme: {scheme} cannot guarantee bias gradients on "
                        f"biased layer {name!r} with this torchao build (missing "
                        f"_NVFP4QuantizedForwardFakeQuantizedBackward)."
                    )
                continue
            module.__class__ = _bias_preserving_nvfp4_class(nv_cls, nv_autograd)
            patched += 1
    return patched


def _cuda_sm_version() -> int | None:
    """Return the active CUDA GPU's integer SM capability (e.g. 89, 100, 120), or ``None``."""
    with contextlib.suppress(Exception):
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
            return int(major) * 10 + int(minor)
    from actuator.recipes import hardware

    caps = hardware.detect().compute_caps_sm
    return min(caps) if caps else None


def _qat_problem(recipe: ApplianceRecipe) -> str | None:
    """Why ``training.qat_scheme`` (and ``training.qat_warmup_steps``) cannot run, or ``None``:
    an unknown scheme name (:data:`QAT_SCHEMES`); a 4-bit base; a scheme unsupported on the
    selected engine; missing ``torchao`` / ``torchao.prototype.qat``; or insufficient CUDA SM
    capability for Blackwell fake-quantize schemes (SM100+)."""
    settings = recipe.trainer_settings
    scheme = settings.qat_scheme
    warmup = int(settings.qat_warmup_steps or 0)
    if scheme is None:
        if warmup > 0:
            return "training.qat_warmup_steps requires training.qat_scheme to be set"
        return None
    if scheme not in QAT_SCHEMES:
        return f"training.qat_scheme: {scheme!r} is not a scheme; the schemes are " + ", ".join(
            QAT_SCHEMES
        )
    if recipe.quantization is not None:
        return (
            f"training.qat_scheme: {scheme} trains the model against the quantization it will be "
            f"served in, on full-precision weights, and quantization: {recipe.quantization} holds "
            f"the base in 4 bits already. Drop quantization, or drop the QAT scheme"
        )
    engine = settings.engine or "trl"
    if engine == "unsloth":
        if scheme in _STE_QAT_SCHEMES:
            return (
                f"training.qat_scheme: {scheme} runs on training.engine: actuator or trl, not "
                "unsloth. Set training.engine: actuator or trl"
            )
        if warmup > 0:
            return (
                "training.qat_warmup_steps is not supported on training.engine: unsloth; "
                "use training.engine: actuator or trl"
            )
    elif scheme not in _QAT_ON_TRL:
        this = "the TRL engine" if engine == "trl" else f"the {engine} engine"
        return (
            f"training.qat_scheme: {scheme} runs on the unsloth engine (training.engine: "
            f"unsloth); {this} builds {', '.join(_QAT_ON_TRL)}"
        )
    if scheme in _STE_QAT_SCHEMES:
        return None
    if importlib.util.find_spec("torchao") is None:
        return (
            "training.qat_scheme: quantization-aware training needs torchao, which is not "
            "installed here. The cuda extra installs it on Linux x86_64: "
            f"{install_command('cuda')}"
        )
    if scheme in _BLACKWELL_QAT_SCHEMES:
        if importlib.util.find_spec("torchao.prototype.qat") is None:
            return (
                f"training.qat_scheme: {scheme} requires torchao.prototype.qat "
                f"(torchao >= 0.18). Upgrade torchao ({install_command('cuda')}) or use "
                "int4, int8, fp8-fp8, ste-1.58, or ste-2bit"
            )
        device = appliance_device(recipe)
        if device != "cuda":
            return (
                f"training.qat_scheme: {scheme} requires an NVIDIA Blackwell CUDA GPU (SM100+); "
                f"this run targets {device!r}. Run on a Blackwell GPU or switch to "
                "--qat-scheme int4, int8, ste-1.58, or ste-2bit"
            )
        sm = _cuda_sm_version()
        if sm is not None and sm < 100:
            return (
                f"training.qat_scheme: {scheme} requires NVIDIA Blackwell CUDA (SM100+); "
                f"detected SM{sm}. Run on a Blackwell GPU (SM100+) or switch to "
                "--qat-scheme int4, int8, fp8-fp8, ste-1.58, or ste-2bit"
            )
    return None


def _qat_prepare(model: Any, scheme: str) -> int:
    """Prepare ``model`` for quantization-aware training under ``scheme``.

    Supports Actuator's clean-room STE schemes (``ste-1.58``, ``ste-2bit``), torchao's
    Blackwell prototype fake-quantize schemes (``nvfp4``, ``mxfp4``, ``mxfp8``), and
    torchao's standard schemes (``int4``, ``int8``, ``fp8-int4``, ``fp8-fp8``). Always keeps
    the output head (``lm_head`` / ``get_output_embeddings()`` and any PEFT wrapper
    descendants) in 16 bits to match fused/chunked losses and TorchAO export, excludes LoRA
    adapter projections, and preserves trainable bias gradients on Blackwell MX/NVFP4 linears.
    Safe to call either before PEFT attachment or mid-training after warmup (existing
    parameter identities stay intact). Returns the number of prepared linear modules."""
    if scheme in _STE_QAT_SCHEMES:
        from actuator.adapters.trl.fastpath.ste_qat import prepare_ste_qat

        return prepare_ste_qat(model, scheme)

    import torch
    from torchao.quantization import (
        Float8DynamicActivationFloat8WeightConfig,
        Float8DynamicActivationInt4WeightConfig,
        Int4WeightOnlyConfig,
        IntxWeightOnlyConfig,
        PerRow,
        quantize_,
    )
    from torchao.quantization.granularity import PerAxis
    from torchao.quantization.qat import QATConfig

    if scheme in _BLACKWELL_QAT_SCHEMES:
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
            sm = int(major) * 10 + int(minor)
            if sm < 100:
                raise ActuatorRefusal(
                    f"training.qat_scheme: {scheme} requires NVIDIA Blackwell CUDA (SM100+); "
                    f"detected SM{sm}. Run on a Blackwell GPU or choose --qat-scheme int4, "
                    "int8, fp8-fp8, ste-1.58, or ste-2bit."
                )
        from torchao.prototype.qat import MXFakeQuantizeConfig, NVFP4FakeQuantizeConfig

        if scheme == "nvfp4":
            fq = NVFP4FakeQuantizeConfig()
        elif scheme == "mxfp4":
            fq = MXFakeQuantizeConfig(dtype=torch.float4_e2m1fn_x2, block_size=32)
        else:  # mxfp8
            fq = MXFakeQuantizeConfig(dtype=torch.float8_e4m3fn, block_size=32)
        qat_cfg = QATConfig(activation_config=fq, weight_config=fq, step="prepare")
    else:
        base = {
            "int4": lambda: Int4WeightOnlyConfig(group_size=128),
            "int8": lambda: IntxWeightOnlyConfig(weight_dtype=torch.int8, granularity=PerAxis(0)),
            "fp8-int4": lambda: Float8DynamicActivationInt4WeightConfig(),
            "fp8-fp8": lambda: Float8DynamicActivationFloat8WeightConfig(granularity=PerRow()),
        }[scheme]()
        qat_cfg = QATConfig(base, step="prepare")

    group = _QAT_ON_TRL[scheme]
    excluded_ids = _output_head_module_ids(model)
    prepared = 0

    def linear(module: Any, name: str) -> bool:
        nonlocal prepared
        if type(module) is not torch.nn.Linear:
            return False
        if id(module) in excluded_ids:
            return False
        parts = name.split(".")
        if any(part in _QAT_LORA_PARTS or part in _QAT_EXCLUDED_PARTS for part in parts):
            return False
        if group is not None and module.in_features % group != 0:
            return False
        prepared += 1
        return True

    quantize_(model, qat_cfg, filter_fn=linear)
    if scheme in _BLACKWELL_QAT_SCHEMES:
        _enable_blackwell_qat_bias_grad(model, scheme)
    return prepared


def _qat_warmup_callback(
    scheme: str, warmup_steps: int, qat_state: dict[str, Any]
) -> Any:
    """Defer :func:`_qat_prepare` until ``state.global_step >= warmup_steps`` (Axolotl pattern).

    Handles both normal training (triggering at ``on_step_end`` once ``global_step`` reaches
    ``warmup_steps``) and checkpoint resume past warmup (triggering at ``on_train_begin``)."""
    from transformers import TrainerCallback

    class _QATWarmupCallback(TrainerCallback):
        def __init__(self) -> None:
            self.scheme = scheme
            self.warmup_steps = int(warmup_steps)
            self.qat_state = qat_state

        def _maybe_prepare(self, state: Any, model: Any) -> None:
            if model is None or self.qat_state.get("prepared"):
                return
            step = int(getattr(state, "global_step", 0) or 0)
            if step >= self.warmup_steps:
                count = _qat_prepare(model, self.scheme)
                self.qat_state["prepared"] = True
                self.qat_state["prepared_at_step"] = step
                self.qat_state["prepared_modules"] = count
                logger.info(
                    "Enabled QAT (%s) at step %d (%d linear layers prepared).",
                    self.scheme,
                    step,
                    count,
                )

        def on_train_begin(self, args, state, control, model=None, **kwargs):
            self._maybe_prepare(state, model)
            return control

        def on_step_end(self, args, state, control, model=None, **kwargs):
            self._maybe_prepare(state, model)
            return control

    return _QATWarmupCallback()


def _qat_convert(
    scheme: str | None = None, qat_state: dict[str, Any] | None = None
) -> Any:
    """Restore fake-quantized QAT layers back to plain ``nn.Linear`` when training ends.

    Guards the case where training ends before ``qat_warmup_steps`` completes (when
    ``qat_state["prepared"]`` is False, conversion is skipped cleanly)."""
    from transformers import TrainerCallback

    class _QATConvert(TrainerCallback):
        def on_train_end(self, args, state, control, model=None, **kwargs):
            if model is None:
                return control
            if qat_state is not None and (
                not qat_state.get("prepared", False) or qat_state.get("converted", False)
            ):
                return control
            effective_scheme = scheme or (qat_state.get("scheme") if qat_state else None)
            if effective_scheme in _STE_QAT_SCHEMES:
                from actuator.adapters.trl.fastpath.ste_qat import convert_ste_qat

                convert_ste_qat(model)
            else:
                from torchao.quantization import quantize_
                from torchao.quantization.qat import QATConfig

                quantize_(model, QATConfig(step="convert"))
            if qat_state is not None:
                qat_state["converted"] = True
            return control

    return _QATConvert()


def _fp8_training_problem(recipe: ApplianceRecipe) -> str | None:
    """Why ``training.fp8_training`` cannot run, or ``None``.

    FP8 training is a compute-speed option (``torchao.float8.Float8LinearConfig``) distinct
    from QAT: it requires 16-bit base weights, ``actuator``/``trl`` engine, CUDA SM89+
    (Ada/Hopper/Blackwell), and ``torchao.float8``."""
    settings = recipe.trainer_settings
    mode = settings.fp8_training
    if mode is None:
        return None
    if mode not in _FP8_TRAINING_MODES:
        return (
            f"training.fp8_training: {mode!r} is not supported; choose "
            + " or ".join(_FP8_TRAINING_MODES)
        )
    if settings.qat_scheme is not None:
        return (
            f"training.fp8_training: {mode} is an FP8 training-speed mode and cannot combine "
            f"with training.qat_scheme ({settings.qat_scheme}). Drop one of them"
        )
    if recipe.quantization is not None:
        return (
            f"training.fp8_training: {mode} requires 16-bit base weights and cannot combine with "
            f"quantization: {recipe.quantization}. Drop quantization or drop training.fp8_training"
        )
    if recipe.transform.kind not in ("sft", "distill"):
        return (
            f"training.fp8_training: {mode} currently supports sft and distill runs (where token "
            f"batches are padded to a multiple of 16 for FP8 _scaled_mm), not "
            f"{recipe.transform.kind!r}. Drop training.fp8_training"
        )
    if recipe.transform.kind == "distill" and bool(settings.distill_on_policy):
        return (
            f"training.fp8_training: {mode} cannot combine with training.distill_on_policy: true "
            "because on-policy distillation rollouts are not padded to a multiple of 16 tokens "
            "for FP8 _scaled_mm. Set training.distill_on_policy: false or drop training.fp8_training"
        )
    from actuator.recipes.compat import _schema_bool

    if settings.packing or _schema_bool(recipe.trainer_args.get("packing")):
        return (
            f"training.fp8_training: {mode} cannot combine with packing=true because packed "
            f"batches are not guaranteed to be a multiple of 16 tokens for FP8 _scaled_mm. "
            f"Set training.packing: false or drop training.fp8_training"
        )
    engine = settings.engine or "trl"
    if engine not in ("actuator", "trl"):
        return (
            f"training.fp8_training: {mode} runs on training.engine: actuator or trl, not "
            f"{engine!r}"
        )
    device = appliance_device(recipe)
    if device != "cuda":
        return (
            f"training.fp8_training: {mode} requires an NVIDIA Ada/Hopper/Blackwell CUDA GPU "
            f"(SM89+); this run targets {device!r}"
        )
    sm = _cuda_sm_version()
    if sm is not None and sm < 89:
        return (
            f"training.fp8_training: {mode} requires NVIDIA CUDA SM89+ (Ada/Hopper/Blackwell); "
            f"detected SM{sm}. Drop --fp8-training on this GPU"
        )
    if importlib.util.find_spec("torchao.float8") is None:
        return (
            f"training.fp8_training: {mode} needs torchao.float8, which is not installed here. "
            f"The cuda extra installs torchao on Linux x86_64: {install_command('cuda')}"
        )
    return None


def _fp8_training_prepare(model: Any, mode: str) -> int:
    """Convert eligible ``nn.Linear`` modules to ``torchao.float8.Float8Linear`` for FP8 speed.

    Filters to ``nn.Linear`` layers whose ``in_features`` and ``out_features`` are multiples of
    16, excluding ``lm_head``, output embeddings, embedding modules, vision projectors, and
    LoRA adapter projections."""
    import torch
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training

    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
        sm = int(major) * 10 + int(minor)
        if sm < 89:
            raise ActuatorRefusal(
                f"training.fp8_training: {mode} requires NVIDIA CUDA SM89+ "
                f"(Ada/Hopper/Blackwell); detected SM{sm}. Drop --fp8-training on this GPU."
            )

    excluded_leaves = frozenset({"lm_head", "embed_out", "score"})
    excluded_tokens = (
        "vision",
        "visual",
        "mm_projector",
        "multi_modal_projector",
        "image_proj",
        "embed",
    )
    output_emb_ids = _output_head_module_ids(model)
    converted = 0

    def module_filter_fn(mod: Any, fqn: str) -> bool:
        nonlocal converted
        if type(mod) is not torch.nn.Linear:
            return False
        if id(mod) in output_emb_ids:
            return False
        parts = fqn.split(".")
        if any(part in _QAT_LORA_PARTS or part in excluded_leaves for part in parts):
            return False
        low = fqn.lower()
        if any(tok in low for tok in excluded_tokens):
            return False
        if mod.in_features % 16 != 0 or mod.out_features % 16 != 0:
            return False
        converted += 1
        return True

    config = Float8LinearConfig.from_recipe_name(mode)
    convert_to_float8_training(model, config=config, module_filter_fn=module_filter_fn)
    return converted


def _fp8_training_restore(model: Any) -> int:
    """Restore every ``torchao.float8.Float8Linear`` in ``model`` back to a plain ``nn.Linear``."""
    if model is None:
        return 0
    import torch
    from torchao.float8.float8_linear import Float8Linear

    targets = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, Float8Linear)
    ]
    for name, module in targets:
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        weight = module.weight
        if hasattr(weight, "_tensor"):
            weight = torch.nn.Parameter(
                weight._tensor.detach(), requires_grad=weight.requires_grad
            )
        with torch.device("meta"):
            plain = torch.nn.Linear(module.in_features, module.out_features, bias=False)
        plain.weight = weight
        plain.bias = module.bias
        setattr(parent, child_name, plain)
    return len(targets)


def _spend_limit_callback(ledger: Any, *, num_processes: int = 1) -> Any:
    """Build a lightweight ``TrainerCallback`` that meters elapsed GPU seconds against ``ledger``
    at step/log boundaries and sets ``control.should_training_stop = True`` before exceeding
    ``max_cost_usd``."""
    base_cls: type = object
    if "transformers" in sys.modules:
        try:
            from transformers import TrainerCallback

            base_cls = TrainerCallback
        except (ImportError, ValueError):
            base_cls = object

    class SpendLimitTrainerCallback(base_cls):  # type: ignore[misc,valid-type]
        """Stops training cleanly at step/log boundaries before blowing ``max_cost_usd``."""

        def __init__(self, spend_ledger: Any, *, world_size: int = 1) -> None:
            self.ledger = spend_ledger
            self.world_size = max(1, int(world_size))
            self._last_ts: float | None = None
            self._last_step_s: float = 0.0

        @staticmethod
        def _is_distributed() -> bool:
            if "torch" not in sys.modules:
                return False
            try:
                import torch.distributed as dist
            except ImportError:
                return False
            return bool(dist.is_available() and dist.is_initialized())

        def _sync_stop_decision(self, local_stop: bool) -> bool:
            """Synchronize stop decision across all distributed ranks so collectives never hang."""
            if not self._is_distributed():
                return local_stop
            import torch
            import torch.distributed as dist

            backend = ""
            try:
                backend = str(dist.get_backend() or "").lower()
            except Exception:  # noqa: BLE001
                backend = ""
            device = (
                torch.device("cuda", torch.cuda.current_device())
                if (backend == "nccl" and torch.cuda.is_available())
                else torch.device("cpu")
            )
            flag = torch.tensor([1 if local_stop else 0], dtype=torch.int32, device=device)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            return bool(int(flag.item()) > 0)

        def _should_stop_before_next(self, step_dt: float = 0.0, *, is_zero: bool = True) -> bool:
            max_cost = getattr(self.ledger, "max_cost_usd", None)
            if max_cost is None:
                return False
            if self.ledger.stopped_budget:
                return True
            if not is_zero and self._is_distributed():
                return False
            gpu_rate = getattr(self.ledger, "gpu_hourly_usd", None) or 0.0
            next_step_usd = (max(0.0, step_dt) * self.world_size / 3600.0) * float(gpu_rate)
            projected = self.ledger.total_usd + next_step_usd
            if projected >= float(max_cost) - 1e-12:
                self.ledger.mark_stopped_budget()
                return True
            return False

        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            self._last_ts = time.monotonic()
            is_zero = getattr(state, "is_world_process_zero", True)
            local_stop = self._should_stop_before_next(0.0, is_zero=is_zero)
            if self._sync_stop_decision(local_stop):
                control.should_training_stop = True
            return control

        def _record_elapsed(self, state: Any, *, is_step_boundary: bool) -> float:
            now = time.monotonic()
            if self._last_ts is None:
                self._last_ts = now
                return 0.0
            dt = max(0.0, now - self._last_ts)
            self._last_ts = now
            if is_step_boundary and dt > 0.0:
                self._last_step_s = dt
            is_zero = getattr(state, "is_world_process_zero", True)
            if is_zero and dt > 0.0:
                self.ledger.record_gpu_seconds(
                    dt * self.world_size,
                    raise_on_exceed=False,
                )
            return dt

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            dt = self._record_elapsed(state, is_step_boundary=True)
            is_zero = getattr(state, "is_world_process_zero", True)
            local_stop = self._should_stop_before_next(dt or self._last_step_s, is_zero=is_zero)
            if self._sync_stop_decision(local_stop):
                control.should_training_stop = True
            return control

        def on_log(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            # Under distributed training, on_log may fire asymmetrically across ranks;
            # on_step_end already synchronizes budget stops on every step via all_reduce(MAX).
            if self._is_distributed():
                return control
            self._record_elapsed(state, is_step_boundary=False)
            if self._should_stop_before_next(self._last_step_s):
                control.should_training_stop = True
            return control

    return SpendLimitTrainerCallback(ledger, world_size=num_processes)


def _fp8_restore_callback() -> Any:
    """Restore ``Float8Linear`` modules to plain ``nn.Linear`` at ``on_train_end`` for clean
    in-process evaluation, LoRA merging, and safetensors saving."""
    from transformers import TrainerCallback

    class _FP8TrainingRestore(TrainerCallback):
        def on_train_end(self, args, state, control, model=None, **kwargs):
            _fp8_training_restore(model)
            return control

    return _FP8TrainingRestore()


def _loaded_router_config(model: Any) -> Callable[[Any], None]:
    """Reads the router settings ``model``'s config was loaded with, before any trainer is built on
    it, and returns what keeps them on that trainer, on every engine: a generation on the live
    model while it trains, and every whole-model export (the one-process merge, a full fine-tune's,
    ``gather_sharded``), see the switch as the checkpoint gave it. The merge in its own process
    loads its base fresh, with the same values.

    TRL 1.14.2's SFT trainer, and every trainer built on it, writes its load-balancing switch and
    coefficient onto the live model's text config at init (``sft_trainer.py:1440-1445``):
    ``output_router_logits`` True wherever the coefficient is not zero. A forward that is given no
    switch reads the config's, so ``generate`` then computes the load-balancing loss against a
    cached attention mask of another length and fails. TRL's own fix, from v1.18.0 (pull request
    8103), leaves both as loaded. At the pin:

    - **The switch, where TRL turned it on, goes off again once the trainer is built.** Training
      does not read it: TRL asks for router logits on each training and evaluation forward
      (``:1809-1810``; ``fastpath.step`` in the actuator engine's), and a forward's argument wins
      over the config, in transformers' forwards and in TRL's chunked one (``:296-297``). Where
      TRL turned it *off* (a coefficient of 0 the user typed, on a checkpoint that has it on) it
      stays off while the run trains: no forward is then given the argument, and transformers'
      own loss would add the checkpoint's coefficient.
    - **The coefficient stays TRL's while the run trains**, because the chunked loss reads it off
      the config (``:363``), so a ``trainer_args.router_aux_loss_coef`` the user typed trains as
      typed.
    - **Both are put back when training ends**, before any export is written.

    Only the keys the config has are kept."""
    from transformers import TrainerCallback

    text = model.config.get_text_config()
    switch = "output_router_logits"
    loaded = {k: getattr(text, k) for k in (switch, "router_aux_loss_coef") if hasattr(text, k)}

    class _LoadedRouterConfig(TrainerCallback):
        def on_train_end(self, args, state, control, **kwargs):
            for key, value in loaded.items():
                setattr(text, key, value)
            return control

    def keep(trainer: Any) -> None:
        if switch in loaded and not loaded[switch]:
            setattr(text, switch, loaded[switch])
        trainer.add_callback(_LoadedRouterConfig())

    return keep


_ALLOCATOR_VARIABLES = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
"""The allocator variables PyTorch 2.13 reads, in its order: it parses the first one set and
ignores the rest (``c10/core/AllocatorConfig.cpp:42-58``; the header's comment calling the
first "lower priority", ``AllocatorConfig.h:157-159``, is not what the code does)."""


def expandable_segments_on() -> bool:
    """Whether the allocator in force in this process uses expandable segments: PyTorch's own
    record of the settings it parsed (``torch._C._accelerator_getAllocatorSettings``,
    ``c10/core/AllocatorConfig.h:240-243,376-378``), whose last ``expandable_segments`` entry
    wins, as in its parser (``AllocatorConfig.cpp:265-339``). A setting written after the
    allocator started, and so never applied, reads as what it is."""
    import torch

    asked = [
        s.replace(" ", "")
        for s in torch._C._accelerator_getAllocatorSettings().split(",")
        if s.strip().startswith("expandable_segments")
    ]
    return bool(asked) and asked[-1] == "expandable_segments:True"


def _set_expandable_segments(on: bool) -> None:
    """``training.expandable_segments`` into ``PYTORCH_CUDA_ALLOC_CONF``:
    the variable PyTorch 2.13 reads first (:data:`_ALLOCATOR_VARIABLES`) and the one vLLM
    0.30's sleep-mode pool inspects (``vllm/device_allocator/cumem.py:376-382``), merged with
    the settings in force (the first of those variables that is set), so each other setting
    holds. Child processes inherit it, including the unsloth engine's (which forwards it into
    ``PYTORCH_ALLOC_CONF``) and the launched and measurement processes.

    PyTorch fixes its settings when CUDA starts: its lazy initialisation builds each device's
    allocator (``aten/src/ATen/cuda/detail/CUDAHooks.cpp:86-90``,
    ``c10/cuda/CUDACachingAllocator.cpp:4578-4584``), whose constructor reads the
    configuration (``:1551-1561``). ``actuator train`` starts CUDA before this runs (the
    FlashAttention kernel's architecture check asks the device's capability, kernels 0.16.2
    ``archs.py:85-87``), as does Unsloth's import, so where CUDA has started the same settings
    are applied in place through PyTorch's own setter (``torch/cuda/memory.py:1191-1197`` names
    it), as vLLM switches expandable segments while it runs; nothing is allocated yet."""
    import torch

    current = next((os.environ[name] for name in _ALLOCATOR_VARIABLES if name in os.environ), "")
    kept = [s for s in current.split(",") if s.strip() and not s.strip().startswith("expandable")]
    value = ",".join([*kept, f"expandable_segments:{on}"])
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = value
    if torch.cuda.is_initialized():
        torch._C._accelerator_setAllocatorSettings(value)


def _nf4(recipe: ApplianceRecipe, *, cpu_offload: bool = False) -> Any:
    """transformers' ``BitsAndBytesConfig`` for ``quantization: nf4``: the object TRL's QLoRA
    example builds (4-bit NormalFloat, double quantization), computing in the declared
    ``training.dtype`` (or ``sft.dtype``), else bfloat16. Under FSDP the 4-bit weights are
    stored in that dtype: accelerate 1.14 leaves bitsandbytes' default ``uint8`` storage out
    of the shards ("Default uint8 quant_storage cannot survive fully_shard's DTensor
    conversion", ``utils/fsdp_utils.py:691-704``), so each process would hold the whole base."""
    import torch
    from transformers import BitsAndBytesConfig
    from transformers.integrations import is_fsdp_enabled

    dtype = recipe.trainer_settings.dtype
    compute = getattr(torch, dtype) if dtype is not None else torch.bfloat16
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute,
        **({"bnb_4bit_quant_storage": compute} if is_fsdp_enabled() else {}),
        **({"llm_int8_enable_fp32_cpu_offload": True} if cpu_offload else {}),
    )


def _model_options(recipe: ApplianceRecipe) -> dict[str, Any]:
    """``from_pretrained``'s dtype for the run's weights: :func:`appliance_dtype`, the declared
    ``training.dtype`` (or ``sft.dtype``, also accepted), else float32 on a processor without
    fast bfloat16; else
    float32 when the run trains full weights (no ``lora:``, so no ``quantization:``), TRL's
    own default for a model it loads (``trl/trainer/utils.py:1292``), the master copy its
    bf16 autocast computes from (``base_config.py:105``): in the checkpoint's bf16 an update
    below half a weight's ulp is rounded away; else the checkpoint's own (PEFT
    keeps a LoRA adapter in float32; TRL casts a QLoRA adapter to bfloat16,
    ``sft_trainer.py:1162-1169``). One rule for the model trained and a full-weight
    run's frozen reference (DPO, KTO). The 16-bit base an adapter is merged into in a process
    of its own (``methods.merge_onto_base``: a 4-bit or sharded run's, handed it by
    ``flows.after_training``, and ``actuator export``'s merge, ``quantize.merged``) takes the
    declared dtype, else the checkpoint's own, never the processor's float32, and a one-process
    merge is cast to the same (:func:`merged_dtype`): a LoRA run's merged export is stored as a
    graphics-card run of the same recipe stores it.

    With them, ``model_args``: every load of the model is the same model, so a RoPE scaling, an
    attention or remote code the trained model loads with, its reference and its merge base
    load with too. A key Actuator sets wins over ``model_args``, which
    :func:`passthrough_problem` refuses before anything is spent."""
    import torch

    from actuator.recipes.optimizers import get_custom_optimizer

    options: dict[str, Any] = dict(recipe.model_args)
    dtype = appliance_dtype(recipe)
    if dtype is not None:
        options["dtype"] = getattr(torch, dtype)
    else:
        custom_opt = get_custom_optimizer(recipe.trainer_settings.optim)
        if custom_opt is not None and custom_opt.requires_bf16_weights:
            options["dtype"] = torch.bfloat16
        elif recipe.lora is None and recipe.trainer_settings.route_flagged is None:
            options["dtype"] = torch.float32
    return options


def merged_dtype(recipe: ApplianceRecipe) -> Any:
    """The dtype a one-process LoRA run's merged weights are written in
    (``methods.merge_lora``): ``None``, as trained, except where the processor's float32
    (:func:`appliance_dtype`) replaced the checkpoint's own for an undeclared LoRA run; then the
    checkpoint's own as the top level of its configuration at the pinned revision names it,
    which a graphics-card run loads in (transformers' ``dtype="auto"`` reads the configuration
    first, 5.15.1 ``modeling_utils.py:835-838``). ``None``, so the export stays float32 as
    trained, where the top level names none (a composite model's configuration, an old
    checkpoint's: ``auto`` then reads the weights' own, ``:839-854``, which is not read here) or
    the configuration cannot be read again: it is read from the Hugging Face cache first, where
    the load left it (:func:`_dequantized`), and a failed read never fails a trained run."""
    settings = recipe.trainer_settings
    if recipe.lora is None or settings.dtype is not None or appliance_dtype(recipe) is None:
        return None
    import torch
    from transformers import AutoConfig

    from actuator.recipes.schema import hub_source

    source, revision = hub_source(recipe.model)
    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    try:
        try:
            config = AutoConfig.from_pretrained(
                source, revision=revision, local_files_only=True, **shared
            )
        except OSError:
            config = AutoConfig.from_pretrained(source, revision=revision, **shared)
    except (OSError, ValueError):
        return None
    dtype = getattr(config, "dtype", None)
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype, None)
    return dtype if isinstance(dtype, torch.dtype) else None


def _dequantized(recipe: ApplianceRecipe, *, read_hub: bool = True) -> dict[str, Any]:
    """``loading.dequantized`` for the run's model: the option that loads a checkpoint stored in
    MXFP4 unpacked to full precision, empty for any other, its configuration read at the pinned
    revision (with ``model_args``' ``trust_remote_code``, as the model's load takes it). Passed
    beside :func:`_model_options` by every load of the run's original checkpoint: the model
    trained (:func:`_load_model`), a full-weight run's frozen reference (:func:`_dpo`,
    ``methods.build_method_trainer``'s KTO); the merge's base reads it off the base's own
    configuration (``methods.merge_onto_base``). Not by :func:`gather_sharded`, whose folder was
    written from the loaded, full-precision model."""
    if _is_packed_gguf_recipe(recipe):
        return {}
    from transformers import AutoConfig

    from actuator.adapters.loading import dequantized
    from actuator.recipes.schema import hub_source

    _register_custom_models()
    source, revision = hub_source(recipe.model)
    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    local_only = {"local_files_only": True} if not read_hub else {}
    return dequantized(AutoConfig.from_pretrained(source, revision=revision, **local_only, **shared))


def _stored_4bit(recipe: ApplianceRecipe, *, read_hub: bool = True) -> bool:
    """``loading.stored_in_4bit`` for the run's model, its configuration read at the pinned
    revision as :func:`_dequantized` reads it: its base trains held in 4 bits whether or not
    ``quantization:`` is declared. ``False`` where the configuration cannot be read here (the
    network, remote code), which the model's load then names."""
    if _is_packed_gguf_recipe(recipe):
        return False
    from transformers import AutoConfig

    from actuator.adapters.loading import stored_in_4bit
    from actuator.recipes.schema import hub_source

    _register_custom_models()
    source, revision = hub_source(recipe.model)
    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    local_only = {"local_files_only": True} if not read_hub else {}
    try:
        return stored_in_4bit(
            AutoConfig.from_pretrained(source, revision=revision, **local_only, **shared)
        )
    except (OSError, ValueError):
        return False


def _expert(name: str, tensor: Any) -> bool:
    """Whether the parameter ``name`` is a mixture-of-experts model's expert weight that
    bitsandbytes' loader leaves in 16 bits: three or more dimensions (transformers 5 holds each
    layer's experts as one stacked parameter, ``models/gpt_oss/modeling_gpt_oss.py:75-78``, and
    likewise in every fused-expert model's own file), where bitsandbytes replaces only
    ``nn.Linear`` and ``Conv1D`` (``integrations/bitsandbytes.py:189``), on a module whose path
    names its experts, transformers' convention (``mlp.experts``). Axolotl's rule for the same
    pass; the shape and the module decide, never the model's name. A value that is no tensor
    (a module's extra state, which transformers' loader sets too) is not one."""
    return "expert" in name.lower() and getattr(tensor, "ndim", 0) >= 3


@contextlib.contextmanager
def _experts_in_4bit() -> Iterator[None]:
    """For the load inside it, every expert parameter (:func:`_expert`) held in 4-bit NF4 from
    the moment transformers sets it, and dequantized where it is used: Axolotl's
    ``quantize_moe_experts`` method (its ``docs/expert_quantization.qmd``), on bitsandbytes' own
    component for it. transformers holds those parameters in 16 bits whatever its quantization
    config says, so ``quantization: nf4`` alone leaves most of such a model's weights in 16 bits.

    transformers' loader sets each loaded tensor on its module one at a time, after any
    conversion (a checkpoint stored in MXFP4 arrives already unpacked, transformers 5.15.1
    ``quantizers/quantizer_mxfp4.py:289-303``, ``integrations/mxfp4.py:101-124``), through
    ``core_model_loading.set_param_for_module`` (``core_model_loading.py:1712-1737``). For this
    load that function is wrapped: once the tensor is set, an expert parameter is replaced by
    bitsandbytes' ``replace_parameter_4bit`` (0.50.2 ``nn/parametrize.py:62-126``: NF4 with the
    statistics compressed, as :func:`_nf4` sets ``bnb_4bit_use_double_quant``; the module reads
    the dequantized weight through a parametrization, cached for the module's own forward), and
    the 16-bit tensor's storage is freed at once, so no more than one expert parameter is held in
    16 bits at a time. transformers' allocator warmup (``modeling_utils.py:4426-4428``,
    ``:5017``) reserves every parameter's loaded size on the GPU before any loads, counting an
    expert parameter at 16 bits (``quantizer_bnb_4bit.py:83-89``, ``quantizers/base.py:123-124``),
    which would hold the whole 16-bit size as reserved memory; for a model with expert parameters
    it is skipped, as Axolotl skips it, and a model with none is warmed up as transformers does
    it. Both functions are checked at the pin (``_seams.load_hooks``) and put back when the load
    ends.

    The adapter stays on the linear layers (the experts are not adapted), the merge folds it into
    the 16-bit checkpoint (``methods.merge_onto_base``), and the receipt counts the expert
    parameters held (:func:`experts_held`). Not under FSDP2 (:func:`_load_model`)."""
    import torch
    import transformers.core_model_loading as core_loading
    import transformers.modeling_utils as modeling
    from bitsandbytes.nn.parametrize import replace_parameter_4bit

    from actuator.adapters.trl._seams import load_hooks

    set_param, warmup = load_hooks()

    def held(model: Any, target_name: str, param_value: Any, *args: Any, **kwargs: Any) -> None:
        set_param(model, target_name, param_value, *args, **kwargs)
        if not _expert(target_name, param_value):
            return
        path, _, name = target_name.rpartition(".")
        replace_parameter_4bit(
            model.get_submodule(path) if path else model,
            name,
            compress_statistics=True,
            quant_type="nf4",
        )
        param_value.data = torch.empty(0, device="cpu")  # the 16-bit storage, freed now
        torch.cuda.empty_cache()

    def warm(model: Any, *args: Any, **kwargs: Any) -> None:
        if not any(_expert(name, value) for name, value in model.named_parameters()):
            warmup(model, *args, **kwargs)

    core_loading.set_param_for_module, modeling.caching_allocator_warmup = held, warm
    try:
        yield
    finally:
        core_loading.set_param_for_module, modeling.caching_allocator_warmup = set_param, warmup


def experts_held(model: Any) -> tuple[int, int]:
    """``(expert parameters held in 4 bits, expert parameters)`` on the loaded ``model``, counted
    on its modules: one held by :func:`_experts_in_4bit` is a parametrization of bitsandbytes'
    ``Bnb4bitParametrization`` on an expert's name, and so is a stack kept in MXFP4 as stored
    (``loading.packed_mxfp4``); one that is neither is a plain parameter :func:`_expert` takes.
    ``(0, 0)`` for a model with no expert parameters."""
    from actuator.adapters.loading import is_packed_mxfp4

    try:
        from bitsandbytes.nn.parametrize import Bnb4bitParametrization

        holding: tuple[type, ...] = (Bnb4bitParametrization,)
    except ImportError:
        holding = ()
    held = total = 0
    for path, module in model.named_modules():
        parametrized = getattr(module, "parametrizations", None) or {}
        for name, steps in parametrized.items():
            if "expert" in f"{path}.{name}".lower() and any(
                isinstance(step, holding) for step in steps
            ):
                held += 1
                total += 1
        for name, value in module.named_parameters(recurse=False):
            if _expert(f"{path}.{name}", value):
                total += 1
                held += is_packed_mxfp4(value)  # kept in MXFP4 as stored (loading.packed_mxfp4)
    return held, total


def _row_to_vocab_adapt_text(row: Any) -> str:
    if isinstance(row, str):
        return row
    if not isinstance(row, Mapping):
        return ""
    if "messages" in row and isinstance(row["messages"], Sequence):
        parts = [
            str(turn.get("content", ""))
            for turn in row["messages"]
            if isinstance(turn, Mapping) and turn.get("content")
        ]
        return "\n".join(parts)
    parts: list[str] = []
    for key in ("prompt", "completion", "chosen", "rejected", "text"):
        val = row.get(key)
        if isinstance(val, str) and val:
            parts.append(val)
        elif isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
            for turn in val:
                if isinstance(turn, Mapping) and turn.get("content"):
                    parts.append(str(turn["content"]))
    return "\n".join(parts)


def _extract_vocab_adapt_texts(recipe: ApplianceRecipe, dataset: Any) -> list[str]:
    cfg = recipe.vocab_adapt
    if cfg is None or cfg.expand_k <= 0:
        return []
    src = cfg.expand_from_data
    if src is not None and src != "training_data":
        path = Path(src).expanduser()
        if not path.is_file():
            raise ActuatorRefusal(
                f"vocab_adapt.expand_from_data path does not exist: {src!r}",
                code="vocab_adapt_data_missing",
            )
        texts: list[str] = []
        if path.suffix.lower() in (".jsonl", ".json"):
            for line in path.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    parsed = json.loads(stripped)
                except ValueError:
                    texts.append(stripped)
                    continue
                txt = _row_to_vocab_adapt_text(parsed)
                if txt:
                    texts.append(txt)
        else:
            texts = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return texts
    if dataset is None:
        return []
    texts = []
    for row in dataset:
        txt = _row_to_vocab_adapt_text(row)
        if txt:
            texts.append(txt)
    return texts


def _preflight_vocab_adapt_tokenizer(recipe: ApplianceRecipe, tokenizer: Any) -> None:
    cfg = recipe.vocab_adapt
    if cfg is None or cfg.expand_k <= 0:
        return
    from actuator.compress.vocab_adapt import is_bpe_fast_tokenizer

    is_bpe, detected = is_bpe_fast_tokenizer(tokenizer)
    if not is_bpe:
        raise ActuatorRefusal(
            f"vocab_adapt.expand_k={cfg.expand_k} requires a fast BPE base tokenizer "
            f"(model.type == 'BPE'), but detected {detected!r}. "
            "Use explicit add_tokens/add_special_tokens (expand_k: 0) for non-BPE tokenizers, "
            "or switch to a fast BPE tokenizer.",
            code="vocab_adapt_non_bpe_tokenizer",
            facts={"detected_tokenizer_type": detected, "expand_k": cfg.expand_k},
        )


def _apply_vocab_adapt(
    recipe: ApplianceRecipe,
    model: Any,
    tokenizer: Any,
    *,
    dataset: Any = None,
) -> tuple[Any, dict[str, Any]]:
    from actuator.compress.vocab_adapt import adapt_tokenizer, apply_vocab_adapt_to_model

    cfg = recipe.vocab_adapt
    assert cfg is not None
    is_proc = hasattr(tokenizer, "tokenizer")
    base_text_tok = tokenizer.tokenizer if is_proc else tokenizer
    texts = _extract_vocab_adapt_texts(recipe, dataset)
    adapted_text_tok, plan = adapt_tokenizer(base_text_tok, cfg, training_texts=texts)
    va_receipt = apply_vocab_adapt_to_model(model, base_text_tok, adapted_text_tok, plan, cfg)
    if is_proc:
        import copy as _copy

        adapted_tokenizer = _copy.copy(tokenizer)
        adapted_tokenizer.tokenizer = adapted_text_tok
    else:
        adapted_tokenizer = adapted_text_tok
    return adapted_tokenizer, va_receipt.as_dict()


def build_trainer(
    recipe: ApplianceRecipe,
    *,
    steps: int | None = None,
    run_dir: Path | None = None,
    preloaded_model: Any = None,
    preloaded_tokenizer: Any = None,
    preloaded_dataset: Any = None,
    vocab_adapt_receipt: Mapping[str, Any] | None = None,
) -> tuple[Any, Any]:
    """Return ``(trainer, tokenizer)`` for *recipe*'s transform.

    Loads the tokenizer/processor and model once in the declared precision and engine
    (``actuator``, ``unsloth`` with multimodal support, or ``trl``), attaches rolling
    checkpointing and progress/stop callbacks, and returns the native TRL trainer ready
    for ``trainer.train()`` and optional ML-native ``actuator.control.attach_control()``.
    """
    from peft import PeftModel, get_peft_model
    from transformers import EarlyStoppingCallback, PrinterCallback, set_seed

    from actuator.adapters.trl.environments import (
        trains_on_harness,
        trains_on_managed_env,
        trains_on_tasks,
    )
    from actuator.adapters.trl.methods import uses_harness_sleep_wake
    from actuator.adapters.trl.progress import (
        COMPLETIONS_FILE,
        STOP_FILE,
        CompletionsCallback,
        ShortcutsCallback,
        StopFileCallback,
    )

    set_seed(recipe.run.seed)
    if recipe.lora_args:
        from peft import LoraConfig

        coerced_lora = coerce_dataclass_scalars(recipe.lora_args, LoraConfig)
        if coerced_lora != recipe.lora_args:
            recipe = recipe.model_copy(update={"lora_args": coerced_lora})
    settings = recipe.trainer_settings
    engine = settings.engine or "trl"
    kind = recipe.transform.kind
    images = _images(recipe)
    tokenizer = (
        preloaded_tokenizer
        if preloaded_tokenizer is not None
        else _tokenizer(recipe, images=images, allow_gguf_download=True)
    )
    if preloaded_model is None and recipe.vocab_adapt is not None:
        _preflight_vocab_adapt_tokenizer(recipe, tokenizer)
    harness = kind == "grpo" and trains_on_harness(recipe)
    defer_model_load = harness and not uses_harness_sleep_wake(recipe)
    if preloaded_model is not None:
        model = preloaded_model
        keep_router = _loaded_router_config(model)
    elif defer_model_load:
        # 2+ GPU HarnessAsyncGRPOTrainer loads its model from path inside TRL's constructor.
        model = None

        def _noop_keep_router(_trainer: Any) -> None:
            return None

        keep_router: Callable[[Any], None] = _noop_keep_router
    elif engine == "unsloth":
        from actuator.adapters.trl.unsloth import load

        model = load(recipe, tokenizer, images=images)
        keep_router = _loaded_router_config(model)
    else:
        model = _load_model(recipe, tokenizer, images=images)
        keep_router = _loaded_router_config(model)
    if getattr(model, "_actuator_prevent_device_move", False):
        _install_device_move_guard()
    if model is not None:
        from actuator.recipes.optimizers import is_actgra_optimizer

        if is_actgra_optimizer(settings.optim):
            from actuator.adapters.trl.fastpath.actgra import prepare_actgra_model

            prepare_actgra_model(model, _actgra_config_for(recipe))
    tasks = trains_on_tasks(recipe)
    managed_env = (trains_on_managed_env(recipe) or harness) and recipe.transform.dataset is None
    dataset = (
        preloaded_dataset
        if preloaded_dataset is not None
        else (None if (tasks or managed_env) else load_dataset_for(recipe))
    )
    va_receipt_dict: dict[str, Any] | None = (
        dict(vocab_adapt_receipt) if vocab_adapt_receipt is not None else None
    )
    if recipe.vocab_adapt is not None and va_receipt_dict is None and model is not None:
        tokenizer, va_receipt_dict = _apply_vocab_adapt(
            recipe, model, tokenizer, dataset=dataset
        )
    workdir = tempfile.TemporaryDirectory(
        prefix=f"actuator-{recipe.run.id}-", ignore_cleanup_errors=True
    )
    try:
        output_dir = _output_dir(recipe, run_dir, workdir.name)
        budget = recipe.budget.steps if steps is None else steps
        if budget is None:
            # Resolve epoch budget to steps using effective batch size when needed.
            epochs = recipe.budget.epochs or 1.0
            n_rows = len(dataset) if dataset is not None else 1
            eff_batch = max(
                1,
                settings.per_device_train_batch_size
                * settings.gradient_accumulation_steps
                * max(1, int(os.environ.get("WORLD_SIZE", "1"))),
            )
            budget = max(1, round(epochs * max(1, n_rows / eff_batch)))

        on_policy = kind == "distill" and bool(settings.distill_on_policy)
        from actuator.adapters.trl.methods import (
            apply_antidoom_to_dataset,
            apply_boost_weighting_to_dataset,
        )

        antidoom_meta: dict[str, Any] | None = None
        boost_meta: dict[str, Any] | None = None
        if dataset is not None and kind in ("sft", "dpo"):
            dataset, antidoom_meta = apply_antidoom_to_dataset(recipe, dataset)
        if dataset is not None and kind in ("sft", "dpo", "distill"):
            dataset, boost_meta = apply_boost_weighting_to_dataset(recipe, dataset)
        if kind == "dpo":
            trainer = _dpo(recipe, model, tokenizer, dataset, output_dir, budget, images=images)
        elif (
            kind in ("kto", "orpo", "simpo", "grpo", "reward", "self_distill", "sdpo", "mopd")
            or on_policy
        ):
            from actuator.adapters.trl.methods import build_method_trainer

            select = settings.select_best and not tasks and not harness and kind != "mopd"
            trainer = build_method_trainer(
                recipe,
                model,
                tokenizer,
                dataset,
                output_dir,
                budget,
                eval_dataset=dev_dataset_for(recipe) if select else None,
                images=images,
            )
        elif kind == "distill":
            trainer = _distill(recipe, model, tokenizer, dataset, output_dir, budget)
        elif kind == "sft":
            trainer = _sft(recipe, model, tokenizer, dataset, output_dir, budget, images=images)
        else:  # pragma: no cover - schema admits only the kinds above
            raise ActuatorDefect(f"build_trainer has no trainer for transform.kind {kind!r}")
        if antidoom_meta is not None and not hasattr(trainer, "actuator_antidoom"):
            trainer.actuator_antidoom = antidoom_meta
        if boost_meta is not None and not hasattr(trainer, "actuator_boost"):
            trainer.actuator_boost = boost_meta
        # The reloads by name are done: the model, and every adapter the run saves, is named as
        # the recipe names it, not by the snapshot folder a load read it from.
        from actuator.adapters.trl.methods import name_as_recipe
        from actuator.adapters.trl.vllm_shared import (
            check_shared_vllm_alias,
            get_shared_vllm_handle,
        )

        name_as_recipe(recipe, trainer.model)
        if get_shared_vllm_handle(trainer.model) is not None:
            check_shared_vllm_alias(trainer.model)
        if isinstance(trainer.model, PeftModel):
            # No adapter the run saves writes an embedding layer nothing trained: each checkpoint
            # (Trainer._save calls this model's save_pretrained, transformers 5.15.1
            # trainer.py:3857-3876) and the sharded save (gather_adapter), as the final adapter/
            # (flows). What trains is what the recipe's own adapter names, in the adapter's own
            # state (a layer trained whole is there by PEFT's wrapper), and a row a cloned template
            # added that nothing trained is drawn again at merge and resume by the same mean
            # resize (transformers 5.15.1 modeling_utils.py:3098-3121). Said outright, so PEFT's
            # "auto" never runs: it writes both layers whole wherever the clone resized them, and
            # reads the base's config.json from the Hub at no revision to see
            # (peft 0.21.2 utils/save_and_load.py:295-332).
            save_partial_kwargs: dict[str, Any] = {"save_embedding_layers": False}
            peft_cfgs = getattr(trainer.model, "peft_config", None)
            if isinstance(peft_cfgs, Mapping) and len(peft_cfgs) > 1:
                active_name = getattr(trainer.model, "active_adapter", None)
                if isinstance(active_name, str) and active_name in peft_cfgs:
                    selected_name: str | None = active_name
                elif "default" in peft_cfgs:
                    selected_name = "default"
                else:
                    selected_name = None
                if selected_name is not None:
                    try:
                        sig_params = inspect.signature(trainer.model.save_pretrained).parameters
                    except (TypeError, ValueError):
                        sig_params = {}
                    if "selected_adapters" in sig_params:
                        save_partial_kwargs["selected_adapters"] = [selected_name]
            trainer.model.save_pretrained = functools.partial(
                trainer.model.save_pretrained, **save_partial_kwargs
            )
            from actuator.adapters.trl.methods import embedding_layers_problem

            problem = embedding_layers_problem(recipe, trainer)
            if problem:
                from actuator.recipes.pipeline import FlowError

                raise FlowError(f"{problem} Nothing was trained.")
        # `disable_tqdm=True` swaps the progress bar for PrinterCallback, which prints
        # every log dict to stdout. The appliance is quiet by default and the receipt is
        # the output; a metrics dict interleaved with it is not a second opinion.
        trainer.remove_callback(PrinterCallback)
        if settings.early_stopping_patience is not None:
            trainer.add_callback(
                EarlyStoppingCallback(early_stopping_patience=settings.early_stopping_patience)
            )
        if run_dir is not None or trainer.accelerator.num_processes > 1:
            stop = None if run_dir is None else Path(run_dir) / STOP_FILE
            trainer.add_callback(StopFileCallback(stop, trainer.accelerator))
        if run_dir is not None:
            trainer.add_callback(CompletionsCallback(trainer, Path(run_dir) / COMPLETIONS_FILE))
            if hasattr(trainer, "run_dir"):  # async GRPO writes an external agent's episodes there
                trainer.run_dir = Path(run_dir)
        if recipe.transform.kind == "grpo" and getattr(trainer, "actuator_shortcuts", None) is None:
            # The watch for answers passing by a shortcut (async GRPO keeps its own).
            trainer.add_callback(ShortcutsCallback(trainer))
        from actuator.audit.spend import active_spend_ledger

        spend_ledger = active_spend_ledger()
        if (
            spend_ledger is not None
            and spend_ledger.max_cost_usd is not None
            and spend_ledger.gpu_hourly_usd is not None
        ):
            trainer.add_callback(
                _spend_limit_callback(
                    spend_ledger,
                    num_processes=int(getattr(trainer.accelerator, "num_processes", 1) or 1),
                )
            )
        qat_state: dict[str, Any] | None = None
        if settings.qat_scheme is not None:
            warmup_steps = int(settings.qat_warmup_steps or 0)
            prepared_now = warmup_steps == 0
            qat_state = {
                "scheme": settings.qat_scheme,
                "warmup_steps": warmup_steps,
                "prepared": prepared_now,
                "prepared_at_step": 0 if prepared_now else None,
                "converted": False,
            }
            if warmup_steps > 0:
                trainer.add_callback(
                    _qat_warmup_callback(settings.qat_scheme, warmup_steps, qat_state)
                )
            trainer.add_callback(_qat_convert(settings.qat_scheme, qat_state))
        if settings.fp8_training is not None:
            trainer.add_callback(_fp8_restore_callback())
        keep_router(trainer)
        from actuator.recipes.memory import freezes_moe_router

        if freezes_moe_router(recipe) and getattr(trainer, "_actuator_moe_router_handles", None) is None:
            from actuator.adapters.trl.rl_stability import freeze_moe_routers, is_moe_model

            if is_moe_model(trainer.model):
                freeze_moe_routers(trainer.model)
        from actuator.adapters.trl.methods import install_packed_gguf_loss
        from actuator.recipes.schema import offload_layers_active, rollout_kv_cache_mode

        base_for_meta = (
            trainer.model.get_base_model()
            if hasattr(trainer.model, "get_base_model")
            else trainer.model
        )
        gguf_manifest = getattr(base_for_meta, "_actuator_gguf_manifest", None)
        trainer.actuator_engine = engine
        trainer.actuator_trainer_args = tuple(recipe.trainer_args)
        trainer.actuator_lora_args = tuple(recipe.lora_args)
        trainer.actuator_qat_state = qat_state
        if va_receipt_dict is not None:
            trainer.actuator_vocab_adapt = dict(va_receipt_dict)
        trainer.actuator_loaded = {
            "model_args": dict(recipe.model_args),
            "engine_args": dict(recipe.engine_args),
            **({"vocab_adapt": dict(va_receipt_dict)} if va_receipt_dict is not None else {}),
            "qat_scheme": settings.qat_scheme,
            "qat_warmup_steps": int(settings.qat_warmup_steps or 0),
            "fp8_training": settings.fp8_training,
            "chat_template": settings.chat_template,
            "enable_thinking": thinking_setting(recipe),
            "experts_in_4bit": settings.experts_in_4bit,
            "moe_chunk_size": settings.moe_chunk_size,
            "ple_cpu_offload": settings.ple_cpu_offload,
            "gguf_packed": _is_packed_gguf_recipe(recipe),
            "offload_layers": settings.offload_layers,
            "engram_offload": settings.engram_offload,
            "vram_limit_gb": settings.vram_limit_gb,
            "rollout_kv_cache": rollout_kv_cache_mode(settings.rollout_kv_cache),
            **(
                {"init_adapter": dict(trainer.actuator_init_adapter)}
                if isinstance(getattr(trainer, "actuator_init_adapter", None), Mapping)
                else {}
            ),
            **(
                {"gguf_quant_summary": gguf_manifest.quant_summary}
                if gguf_manifest is not None and gguf_manifest.quant_summary
                else {}
            ),
            **(
                {"trsd": dict(trainer.actuator_trsd)}
                if isinstance(getattr(trainer, "actuator_trsd", None), Mapping)
                else {}
            ),
            **(
                {"skald": dict(trainer.actuator_skald)}
                if isinstance(getattr(trainer, "actuator_skald", None), Mapping)
                else {}
            ),
            **(
                {"uni_mopd": dict(trainer.actuator_uni_mopd)}
                if isinstance(getattr(trainer, "actuator_uni_mopd", None), Mapping)
                else {}
            ),
        }
        trainer.actuator_train_kwargs = train_kwargs(recipe)
        trainer.actuator_scratch = workdir.name
        if settings.moe_chunk_size:
            from actuator.adapters.trl.fastpath import patch_chunked_moe_mlp

            trainer.actuator_moe_chunk = patch_chunked_moe_mlp(
                trainer.model, chunk_size=int(settings.moe_chunk_size)
            )
        # Install fastpath BEFORE install_layer_stream so fastpath parts never inspect 0-byte
        # unbound streamed tensors.
        if engine == "actuator":
            from actuator.adapters.trl.fastpath import install

            fastpath_recipe = (
                recipe.model_copy(
                    update={"engine_args": {**recipe.engine_args, "fused_loss": False}}
                )
                if recipe.vocab_adapt is not None
                else recipe
            )
            install(trainer, fastpath_recipe)
        from actuator.adapters.trl.vllm_shared import (
            check_shared_vllm_alias,
            get_shared_vllm_handle,
        )

        if get_shared_vllm_handle(trainer.model) is not None:
            check_shared_vllm_alias(trainer.model)
        install_packed_gguf_loss(trainer, trainer.model)
        if (
            offload_layers_active(settings.offload_layers)
            and engine != "unsloth"
            and appliance_device(recipe) == "cuda"
        ):
            import torch
            from transformers.integrations import is_fsdp_enabled

            if torch.cuda.is_available() and not is_fsdp_enabled():
                from actuator.adapters.trl.fastpath.layer_stream import install_layer_stream

                base_mod = (
                    trainer.model.get_base_model()
                    if hasattr(trainer.model, "get_base_model")
                    else trainer.model
                )
                exec_dev = getattr(
                    base_mod, "_actuator_execution_device", f"cuda:{torch.cuda.current_device()}"
                )
                vram_lim = getattr(base_mod, "_actuator_vram_limit_bytes", None)
                tier_specs = getattr(base_mod, "_actuator_tier_specs", None)
                lora_params = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
                install_layer_stream(
                    trainer.model,
                    offload_layers=settings.offload_layers,
                    device=exec_dev,
                    vram_limit_bytes=vram_lim,
                    tier_specs=tier_specs,
                    seq_len=int(settings.max_length or 2048),
                    batch_size=int(settings.per_device_train_batch_size or 1),
                    lora_params=lora_params,
                    refuse_generate=_is_streamed_gguf_grpo(recipe),
                )
                trainer.actuator_layer_stream = True
        if (
            settings.cpu_offload_activations
            and engine != "unsloth"
            and appliance_device(recipe) == "cuda"
        ):
            if offload_layers_active(settings.offload_layers):
                from actuator.recipes.pipeline import FlowError

                raise FlowError(
                    "training.cpu_offload_activations cannot combine with training.offload_layers."
                )
            from actuator.adapters.trl.fastpath.checkpoint import install_cpu_offload_activations

            gc_kw = getattr(trainer.args, "gradient_checkpointing_kwargs", None)
            ac_kw = getattr(trainer.args, "activation_checkpointing_kwargs", None)
            norm_gc = _normalize_cpu_offload_gc_kwargs(
                gc_kw, key_name="gradient_checkpointing_kwargs"
            )
            norm_ac = (
                _normalize_cpu_offload_gc_kwargs(
                    ac_kw, key_name="activation_checkpointing_kwargs"
                )
                if ac_kw is not None
                else None
            )
            trainer.actuator_cpu_offload_activations = install_cpu_offload_activations(
                trainer.model,
                gradient_checkpointing_kwargs=norm_ac if norm_ac is not None else norm_gc,
            )
    except Exception as exc:
        workdir.cleanup()
        # PEFT failing to apply or load the run's own adapter: TRL's trainers call get_peft_model,
        # and init_adapter_path calls PeftModel.from_pretrained. A judge's adapter folder, which can
        # raise the same, does not. What has a sentence of its own (OOM, disk, network) keeps it.
        from_pretrained_fn = getattr(PeftModel.from_pretrained, "__func__", PeftModel.from_pretrained)
        peft_codes = {get_peft_model.__code__, getattr(from_pretrained_fn, "__code__", None)}
        frames = traceback.walk_tb(exc.__traceback__)
        own = any(frame.f_code in peft_codes for frame, _ in frames)
        if not own or plain_error(exc) is not None:
            raise
        from actuator.recipes.pipeline import FlowError

        raise FlowError(
            f"PEFT cannot put this run's LoRA on {recipe.model}. The layers are named in lora.targets "
            f"(--lora-targets; all-linear takes every attention and MLP linear layer, shared-backbone "
            f"takes non-routed attention and shared-expert layers) and in lora_args (--lora-args). "
            f"Nothing was trained. PEFT's words: {' '.join(str(exc).split())}"
        ) from exc
    except BaseException:
        # Ctrl-C (KeyboardInterrupt) or a failure while the trainer is built: the folder goes
        # before the exception leaves, since a run stopped by Ctrl-C ends by the signal itself,
        # which runs no finalizer.
        workdir.cleanup()
        raise
    # The trainer's scratch directory lives exactly as long as the trainer (the
    # weakref.finalize pattern of the `weakref` docs): removed when it is collected or the
    # interpreter exits, or at once by :func:`discard_scratch`, which calls this finalizer (a
    # finalizer runs its callback once at most). With training.select_best it holds the
    # epochs' checkpoints until train() loads the best.
    trainer.actuator_scratch_finalizer = weakref.finalize(trainer, workdir.cleanup)
    return trainer, tokenizer


def train_kwargs(recipe: ApplianceRecipe) -> dict[str, Any]:
    """The keyword arguments of the run's ``trainer.train()``: ``resume_from_checkpoint``, a
    checkpoint directory (``training.resume_from_checkpoint``, which ``actuator resume`` writes),
    when the run continues an earlier one. transformers reads resume from ``train()`` only;
    ``TrainingArguments.resume_from_checkpoint`` is not used by the ``Trainer``
    (``training_args.py:744-747``). The checkpoint restores the weights, the optimizer, the
    schedule, the step and the data order (``trainer.py`` ``train``), and the new run writes
    its own directory: the earlier one is only read."""
    path = recipe.trainer_settings.resume_from_checkpoint
    return {"resume_from_checkpoint": str(path)} if path else {}


def _quantize_streamed_nf4_layerwise(
    model: Any,
    recipe: ApplianceRecipe,
    exec_dev: Any,
    *,
    quantize_linears: bool = True,
    quantize_experts: bool = True,
) -> None:
    """Quantize decoder-layer ``nn.Linear`` (and optional 3D MoE expert parameters) of a
    CPU-loaded HF model into bitsandbytes 4-bit NF4 one layer at a time on ``exec_dev`` and move
    the quantized 4-bit payloads + ``quant_state`` back to CPU before :func:`install_layer_stream`.

    Peak GPU allocation stays at ~1 layer (~50-200 MiB) with zero ``accelerate`` meta-tensor hooks.
    """
    import bitsandbytes as bnb
    import torch

    from actuator.adapters.trl.fastpath.layer_stream import _discover_decoder_layers

    dtype = recipe.trainer_settings.dtype
    compute = getattr(torch, dtype) if dtype is not None else torch.bfloat16
    output_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    skip_ids: set[int] = {id(output_emb)} if output_emb is not None else set()

    replace_parameter_4bit = None

    layers = _discover_decoder_layers(model)
    for layer in layers:
        if quantize_linears:
            # Collect linear children first so setattr does not mutate during iteration.
            linear_targets: list[tuple[Any, str, torch.nn.Linear]] = []
            for parent in layer.modules():
                for child_name, child in list(parent.named_children()):
                    if (
                        isinstance(child, torch.nn.Linear)
                        and not isinstance(child, bnb.nn.Linear4bit)
                        and id(child) not in skip_ids
                    ):
                        linear_targets.append((parent, child_name, child))

            for parent, child_name, child in linear_targets:
                has_bias = child.bias is not None
                lin4 = bnb.nn.Linear4bit(
                    child.in_features,
                    child.out_features,
                    bias=has_bias,
                    compute_dtype=compute,
                    compress_statistics=True,
                    quant_type="nf4",
                )
                lin4.weight = bnb.nn.Params4bit(
                    child.weight.data.detach().cpu(),
                    requires_grad=False,
                    quant_type="nf4",
                    compress_statistics=True,
                )
                if has_bias and child.bias is not None:
                    lin4.bias = torch.nn.Parameter(
                        child.bias.data.detach().to(device="cpu", dtype=compute),
                        requires_grad=False,
                    )
                lin4.to(exec_dev)
                lin4.weight.data = lin4.weight.data.to("cpu")
                qstate = getattr(lin4.weight, "quant_state", None)
                if qstate is not None and hasattr(qstate, "to"):
                    qstate.to("cpu")
                if lin4.bias is not None:
                    lin4.bias.data = lin4.bias.data.to("cpu")
                setattr(parent, child_name, lin4)
                child.weight.data = torch.empty(0, device="cpu")
                if child.bias is not None:
                    child.bias.data = torch.empty(0, device="cpu")

        if quantize_experts:
            for sub_name, sub_mod in list(layer.named_modules()):
                for p_name, param in list(sub_mod.named_parameters(recurse=False)):
                    full_name = f"{sub_name}.{p_name}" if sub_name else p_name
                    if not _expert(full_name, param):
                        continue
                    if replace_parameter_4bit is None:
                        from bitsandbytes.nn.parametrize import (
                            replace_parameter_4bit as _rep4,
                        )

                        replace_parameter_4bit = _rep4
                    param.data = param.data.to(exec_dev)
                    replace_parameter_4bit(
                        sub_mod,
                        p_name,
                        compress_statistics=True,
                        quant_type="nf4",
                    )
                    # Move the newly parametrized 4-bit storage and quant_state back to CPU.
                    for new_p in sub_mod.parameters(recurse=True):
                        if new_p.device != torch.device("cpu"):
                            new_p.data = new_p.data.to("cpu")
                        qs = getattr(new_p, "quant_state", None)
                        if qs is not None and hasattr(qs, "to"):
                            qs.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if quantize_linears:
        from transformers.quantizers import AutoHfQuantizer

        qcfg = _nf4(recipe)
        model.is_loaded_in_4bit = True
        model.is_quantized = True
        model.config.quantization_config = qcfg
        model.hf_quantizer = AutoHfQuantizer.from_config(qcfg)


def _load_model(recipe: ApplianceRecipe, tokenizer: Any, *, images: bool) -> Any:
    """The TRL and actuator engines' model: the class ``loading.loaders`` gives the run
    (:func:`_classes`: a reward model's one-score head, else the causal language model, with
    ``images`` the image-text class, and for a model synced to vLLM the class its checkpoint
    declares, :func:`synced_to_vllm`) from the pinned revision with :func:`_model_options`,
    the 4-bit base under ``quantization: nf4``, a checkpoint stored in MXFP4 unpacked
    (:func:`_dequantized`) and so saved whole as the plain model (``loading.unquantized``); the
    attention: on the actuator engine Actuator's own where ``fast_attention`` is installed
    (``fastpath.attention_implementation``, else
    transformers' default), elsewhere FlashAttention under ``training.padding_free``; placed on
    the declared device; ``training.chat_template`` cloned onto it and ``tokenizer`` (TRL
    1.14.2's ``clone_chat_template``, ``chat_template_utils.py:45-130``: the template, the
    source's added tokens and end-of-sequence token, the embeddings resized to the new
    vocabulary), the route TRL's own scripts take for a base model, refused first where it brings
    new tokens that the adapter does not train (``methods.refuse_new_tokens``);
    then the QAT prepare step under ``training.qat_scheme`` (:func:`_qat_prepare`), before TRL
    applies the adapter.

    **Held in 4 bits.** Under ``quantization: nf4`` the linear layers take transformers'
    ``BitsAndBytesConfig`` (:func:`_nf4`) and the expert parameters of a mixture-of-experts model
    are held in 4 bits as they load (:func:`_experts_in_4bit`). A checkpoint stored in MXFP4 keeps
    its own config (:func:`_dequantized`; transformers takes no second one,
    ``quantizers/auto.py:251-258``), so only its experts are held in 4 bits: on the actuator
    engine a LoRA run keeps them packed in MXFP4 as stored (``loading.packed_mxfp4``, Unsloth's
    route, the engine's multiply reading the packed stack), elsewhere unpacked and held again in
    NF4 (:func:`_experts_in_4bit`), the load placed on
    the current CUDA device as bitsandbytes' quantizer places its own
    (``quantizer_bnb_4bit.py:102-119``), so each expert reaches the GPU and is held there one at a
    time. A checkpoint stored in bitsandbytes 4-bit (:func:`_stored_4bit`) loads 4-bit from its
    own config, which governs, with nothing added. Under FSDP2 the experts are not held, and stay
    in 16 bits, sharded with the other parameters: accelerate's FSDP2 preparation keeps only
    bitsandbytes' own 4-bit weights out of the shards (a non-floating ``Params4bit``, accelerate 1.14.0
    ``utils/fsdp_utils.py:683-704``), and otherwise moves the model to ``meta`` and loads its
    state dict back (``:724-738``, ``:776-785``), whose keys a held expert changes; Axolotl
    patches FSDP2 itself for these weights. Where a model's expert parameters stay in 16 bits on
    a 4-bit base, a warning says how many and why; the receipt counts them (``readback``) where
    the loaded model keeps a quantization config or holds an expert in 4 bits, and an MXFP4
    checkpoint under FSDP2 does neither, so there the warning alone says it."""
    import torch
    from transformers.integrations import is_fsdp_enabled

    from actuator.recipes import hardware
    from actuator.recipes.schema import hub_source, offload_layers_active

    _register_custom_models()
    settings = recipe.trainer_settings
    resolved_vllm_sharing = resolve_vllm_weight_sharing(recipe, read_hub=True)
    if resolved_vllm_sharing == "sleep":
        _set_expandable_segments(False)
    vram_limit_bytes: int | None = None
    vram_cap_gib = hardware.vram_limit_gib(settings.vram_limit_gb)
    if vram_cap_gib is not None and torch.cuda.is_available() and appliance_device(recipe) == "cuda":
        from actuator.adapters.trl.fastpath.layer_stream import apply_vram_limit

        vram_limit_bytes = apply_vram_limit(vram_cap_gib, device=torch.cuda.current_device())

    if _is_packed_gguf_recipe(recipe):
        from actuator.adapters.trl.fastpath.frozen_tables import install_frozen_tables
        from actuator.adapters.trl.fastpath.gguf_packed import (
            install_packed_gguf_experts,
            load_packed_gguf_model,
        )

        shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
        gguf_src, repo_id = _resolve_gguf_local_source(
            recipe, read_hub=True, allow_download=True
        )
        exec_device = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
        if settings.dtype is not None:
            compute_dtype = getattr(torch, settings.dtype)
        elif torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            compute_dtype = torch.bfloat16
        else:
            compute_dtype = torch.float16
        gguf_attn = None
        if settings.engine == "actuator":
            from actuator.adapters.trl.fastpath import attention_implementation

            gguf_attn = attention_implementation(recipe)
        model, manifest, tier_specs = load_packed_gguf_model(
            gguf_src,
            gguf_file=recipe.gguf_file,
            device=exec_device,
            compute_dtype=compute_dtype,
            offload_layers=settings.offload_layers or "none",
            engram_offload=settings.engram_offload or "auto",
            vram_limit_bytes=vram_limit_bytes,
            trust_remote_code=bool(shared.get("trust_remote_code", False)),
            repo_id=repo_id,
            attn_implementation=gguf_attn,
        )
        install_packed_gguf_experts(model)
        model._actuator_gguf_manifest = manifest
        model._actuator_tier_specs = tier_specs
        model._actuator_execution_device = exec_device
        model._actuator_vram_limit_bytes = vram_limit_bytes
        model._actuator_prevent_device_move = True
        install_frozen_tables(
            model,
            mode=settings.engram_offload or "auto",
            device=exec_device,
            tier_specs=tier_specs,
            vram_limit_bytes=vram_limit_bytes,
        )
        return model

    if (
        resolved_vllm_sharing == "shared"
        and not is_fsdp_enabled()
        and appliance_device(recipe) == "cuda"
        and torch.cuda.is_available()
    ):
        from transformers import AutoConfig

        from actuator.adapters.trl.methods import HF_WEIGHTS, name_as_recipe, pinned_snapshot
        from actuator.adapters.trl.vllm_shared import (
            compute_shared_vllm_return_sampling_mask,
            load_shared_vllm_policy,
        )
        from actuator.recipes.optimizers import (
            resolve_effective_shared_lora_config,
            unsupported_shared_vllm_model_args,
        )

        bad_model_args = unsupported_shared_vllm_model_args(recipe.model_args)
        if bad_model_args:
            raise ActuatorRefusal(
                "Zero-copy shared-weight colocated vLLM cannot apply model_args override(s): "
                f"{', '.join(bad_model_args)}. Remove those model_args overrides or set "
                "training.vllm_weight_sharing: sleep.",
                code="incompatible",
                facts={"unsupported_model_args": bad_model_args},
                remedies=({"set": {"vllm_weight_sharing": "sleep"}},),
            )

        trust_remote_code = bool(recipe.model_args.get("trust_remote_code", False))
        snapshot_path = pinned_snapshot(recipe.model, HF_WEIGHTS)
        cfg = AutoConfig.from_pretrained(str(snapshot_path), trust_remote_code=trust_remote_code)
        model_opts = _model_options(recipe)
        target_dtype = model_opts.get("dtype")
        if target_dtype is None:
            cfg_dtype = getattr(cfg, "dtype", None) or getattr(cfg, "torch_dtype", None)
            if isinstance(cfg_dtype, str) and cfg_dtype in ("bfloat16", "float16"):
                target_dtype = getattr(torch, cfg_dtype)
            elif isinstance(cfg_dtype, torch.dtype) and cfg_dtype in (
                torch.bfloat16,
                torch.float16,
            ):
                target_dtype = cfg_dtype
            else:
                target_dtype = (
                    torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                )

        reserve_bytes = 0
        try:
            from actuator.recipes import memory

            cfg_dict = memory.read_config(
                recipe.model, read_hub=False, gguf_file=recipe.gguf_file
            )
            mem_settings = memory.settings_of(recipe, device="cuda", read_hub=False)
            est = memory.estimate(cfg_dict, mem_settings)
            reserve_bytes = max(0, int(est.optimizer) + int(est.gradients))
        except Exception:  # noqa: BLE001
            reserve_bytes = 0

        trainer_args_map = recipe.trainer_args if isinstance(recipe.trainer_args, Mapping) else {}
        explicit_len = trainer_args_map.get("vllm_max_model_length")
        max_comp_len = trainer_args_map.get("max_completion_length") or settings.max_length
        if explicit_len is not None:
            max_model_len: int | None = int(explicit_len)
        elif max_comp_len is not None:
            max_model_len = int(max_comp_len) + 512
        else:
            max_model_len = None
        text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
        cfg_max_pos = getattr(text_cfg, "max_position_embeddings", None)
        if isinstance(cfg_max_pos, int) and cfg_max_pos > 0:
            if max_model_len is not None:
                max_model_len = min(max_model_len, cfg_max_pos)
            else:
                max_model_len = min(cfg_max_pos, 4096)

        per_device_bs = int(
            trainer_args_map.get("per_device_train_batch_size")
            or settings.per_device_train_batch_size
            or 1
        )
        grad_accum = int(
            trainer_args_map.get("gradient_accumulation_steps")
            or settings.gradient_accumulation_steps
            or 1
        )
        steps_per_gen = trainer_args_map.get("steps_per_generation")
        gen_batch_size = trainer_args_map.get("generation_batch_size")
        num_gens = int(trainer_args_map.get("num_generations") or 8)
        if gen_batch_size is not None:
            max_num_seqs = max(8, int(gen_batch_size))
        elif steps_per_gen is not None:
            max_num_seqs = max(8, per_device_bs * int(steps_per_gen))
        else:
            max_num_seqs = max(8, num_gens, per_device_bs * grad_accum)

        raw_util = trainer_args_map.get("vllm_gpu_memory_utilization")
        gpu_memory_utilization = float(raw_util) if raw_util is not None else 0.85
        return_sampling_mask = compute_shared_vllm_return_sampling_mask(
            recipe.transform.kind,
            trainer_args_map,
        )
        shared_attn: str | None = recipe.model_args.get("attn_implementation")
        if shared_attn is None and settings.engine == "actuator":
            from actuator.adapters.trl.fastpath import attention_implementation

            shared_attn = attention_implementation(recipe)
        elif shared_attn is None and settings.padding_free:
            shared_attn = PADDING_FREE_ATTENTION

        transform = recipe.transform
        uni_mopd_adapters = getattr(transform, "uni_mopd_init_adapters", ()) or ()
        shared_lora_config, lora_ineligible = resolve_effective_shared_lora_config(
            recipe.lora,
            lora_args=recipe.lora_args,
            lora_merge_aware=settings.lora_merge_aware,
            init_adapter_path=getattr(transform, "init_adapter_path", None),
            uni_mopd_adapters=uni_mopd_adapters,
            uni_mopd_merge_method=getattr(transform, "uni_mopd_merge_method", "svd"),
            uni_mopd_target_rank=getattr(transform, "uni_mopd_target_rank", None),
        )
        if lora_ineligible:
            raise ActuatorRefusal(
                "Zero-copy shared-weight colocated vLLM LoRA cannot use this adapter configuration "
                f"({'; '.join(lora_ineligible)}). Remove the unsupported option or set "
                "training.vllm_weight_sharing: sleep.",
                code="incompatible",
                facts={"ineligible_reasons": lora_ineligible},
                remedies=({"set": {"vllm_weight_sharing": "sleep"}},),
            )

        policy, _handle = load_shared_vllm_policy(
            snapshot_path,
            config=cfg,
            dtype=target_dtype,
            max_model_len=max_model_len,
            seed=recipe.run.seed,
            gpu_memory_utilization=gpu_memory_utilization,
            reserve_bytes=reserve_bytes,
            vram_limit_bytes=vram_limit_bytes,
            trust_remote_code=trust_remote_code,
            return_sampling_mask=return_sampling_mask,
            max_num_seqs=max_num_seqs,
            attn_implementation=shared_attn,
            lora_config=shared_lora_config,
        )
        name_as_recipe(recipe, policy)
        return policy

    unpack = _dequantized(recipe)
    options = {**_model_options(recipe), **unpack}
    stored_4bit = _stored_4bit(recipe)
    explicit_experts = settings.experts_in_4bit
    want_experts = (
        explicit_experts if explicit_experts is not None else (recipe.quantization is not None)
    )
    experts = bool(want_experts) and not stored_4bit and not is_fsdp_enabled()
    streamed = (
        offload_layers_active(settings.offload_layers)
        and not is_fsdp_enabled()
        and appliance_device(recipe) == "cuda"
        and torch.cuda.is_available()
    )
    ple_offload_active = (
        settings.ple_cpu_offload is True
        and not is_fsdp_enabled()
        and appliance_device(recipe) == "cuda"
        and torch.cuda.is_available()
    )
    source, revision = hub_source(recipe.model)
    if ple_offload_active:
        from transformers import AutoConfig

        from actuator.adapters.trl.fastpath.moe import build_ple_cpu_load_kwargs

        shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
        cfg = AutoConfig.from_pretrained(source, revision=revision, **shared)
        ple_kwargs = build_ple_cpu_load_kwargs(
            cfg,
            target_device=torch.device("cuda", torch.cuda.current_device()),
            trust_remote_code=bool(shared.get("trust_remote_code", False)),
        )
        options.update(ple_kwargs)
    streamed_cpu_load = False
    streamed_layerwise_nf4 = False
    streamed_auto_map = False
    if streamed and "device_map" not in options:
        if not stored_4bit and not unpack:
            # Load standard HF checkpoints cleanly on CPU with zero accelerate hooks so
            # bitsandbytes never hits meta-tensor dispatch crashes and GPU peak stays tiny
            # before install_layer_stream() packs streamed layers.
            options["device_map"] = {"": "cpu"}
            streamed_cpu_load = True
            streamed_layerwise_nf4 = recipe.quantization is not None
        elif stored_4bit or experts:
            from actuator.adapters.trl.fastpath.frozen_tables import _available_host_ram_bytes

            target_idx = torch.cuda.current_device()
            gpu_total_bytes = (
                vram_limit_bytes
                if vram_limit_bytes is not None
                else int(torch.cuda.mem_get_info(target_idx)[1])
            )
            gpu_budget_mib = max(512, int((gpu_total_bytes * 0.75) // (1024**2)))
            ram_budget_gib = max(4, int((_available_host_ram_bytes() * 0.85) // (1024**3)))
            max_mem: dict[int | str, str] = {
                i: "0MiB" for i in range(torch.cuda.device_count()) if i != target_idx
            }
            max_mem[target_idx] = f"{gpu_budget_mib}MiB"
            max_mem["cpu"] = f"{ram_budget_gib}GiB"
            options["device_map"] = "auto"
            options["max_memory"] = max_mem
            streamed_auto_map = True
    if recipe.quantization is not None and not stored_4bit and not streamed_layerwise_nf4:
        if "quantization_config" not in options:
            # No device_map: transformers' bitsandbytes quantizer then places the whole model
            # on the current CUDA device (quantizer_bnb_4bit.py `update_device_map`), the one
            # device the appliance trains on. With streamed offload, enable CPU overflow so large
            # models never OOM during from_pretrained before install_layer_stream runs.
            options["quantization_config"] = _nf4(recipe, cpu_offload=streamed_auto_map)
        elif experts and "device_map" not in options:  # MXFP4, unpacked: its experts held in 4 bits on the training device
            options["device_map"] = {"": torch.cuda.current_device()}
    elif experts and "device_map" not in options and torch.cuda.is_available():
        options["device_map"] = {"": torch.cuda.current_device()}
    if settings.engine == "actuator":
        from actuator.adapters.trl.fastpath import attention_implementation

        attention = attention_implementation(recipe)
        if attention is not None:
            options["attn_implementation"] = attention
    elif settings.padding_free:
        options["attn_implementation"] = PADDING_FREE_ATTENTION
    loader, _ = _classes(recipe, images=images)
    # A checkpoint stored in MXFP4 under nf4: on the actuator engine, where its fast path says it
    # multiplies a packed stack for this run (fastpath.packs_experts), a LoRA run keeps the stacks
    # packed as stored (loading.packed_mxfp4, Unsloth's route), where the expert pass would unpack
    # each to 16 bits and hold it again in NF4; elsewhere, and at a pin whose conversion it does
    # not replace, the expert pass.
    packing = None
    if experts and unpack and settings.engine == "actuator" and recipe.lora is not None:
        from actuator.adapters.loading import packed_mxfp4
        from actuator.adapters.trl import fastpath

        packs = getattr(fastpath, "packs_experts", None)
        packing = packed_mxfp4() if packs is not None and packs(recipe) else None
    holding = (
        _experts_in_4bit()
        if experts and packing is None and not streamed_cpu_load
        else contextlib.nullcontext()
    )
    with packing or holding:
        model = loader.from_pretrained(source, revision=revision, **options)
    if streamed_layerwise_nf4 or (streamed_cpu_load and experts and packing is None):
        _quantize_streamed_nf4_layerwise(
            model,
            recipe,
            torch.device("cuda", torch.cuda.current_device()),
            quantize_linears=streamed_layerwise_nf4,
            quantize_experts=experts and packing is None,
        )
    if streamed_auto_map or streamed_cpu_load:
        try:
            from accelerate.hooks import remove_hook_from_module

            remove_hook_from_module(model, recurse=True)
        except ImportError:
            pass
        if hasattr(model, "hf_device_map"):
            try:
                delattr(model, "hf_device_map")
            except Exception:
                pass
        from actuator.adapters.trl.fastpath.layer_stream import _discover_decoder_layers

        exec_dev = torch.device("cuda", torch.cuda.current_device())
        layer_mod_ids: set[int] = set()
        for layer in _discover_decoder_layers(model):
            for sub in layer.modules():
                layer_mod_ids.add(id(sub))
        for mod in model.modules():
            if id(mod) in layer_mod_ids or getattr(mod, "_actuator_frozen_table", False):
                continue
            for _p_name, param in list(mod.named_parameters(recurse=False)):
                if param is not None and not param.is_meta and param.device != exec_dev:
                    param.data = param.data.to(exec_dev)
            for b_name, buf in list(mod.named_buffers(recurse=False)):
                if buf is not None and not buf.is_meta and buf.device != exec_dev:
                    mod._buffers[b_name] = buf.to(exec_dev)
    from actuator.adapters.loading import bind_hybrid_kernels

    bind_hybrid_kernels(model)
    if ple_offload_active:
        from actuator.adapters.trl.fastpath.moe import ensure_ple_on_cpu

        ensure_ple_on_cpu(
            model,
            execution_device=torch.device("cuda", torch.cuda.current_device()),
        )
    if unpack:  # saved whole by a full fine-tune's writers and a one-process merge's export
        from actuator.adapters.loading import unquantized

        model = unquantized(model)
    if (recipe.quantization is not None and explicit_experts is not False) or stored_4bit or explicit_experts is True:
        held, total = experts_held(model)
        if held < total:
            if stored_4bit:
                why = (
                    "the checkpoint is stored in bitsandbytes 4-bit, whose quantization does not "
                    "reach them; its 16-bit original with quantization: nf4 holds them in 4 bits"
                )
            elif is_fsdp_enabled():
                why = "the GPUs share the model (FSDP2), which shards no 4-bit expert parameter"
            else:
                why = "transformers set them by a route other than the one the 4-bit pass wraps"
            logger.warning(
                "%d of %d expert parameters of %s stay in 16 bits: %s.",
                total - held,
                total,
                recipe.model,
                why,
            )
    # A 4-bit model stays where bitsandbytes put it. Under FSDP's rank-0 loading
    # (transformers' `is_fsdp_enabled`) the model stays on the CPU for the engine to
    # shard and place, as accelerate's FSDP preparation expects.
    held_4bit = (
        recipe.quantization is not None
        or stored_4bit
        or experts
        or ("device_map" in options)
    )
    if streamed:
        exec_device = f"cuda:{torch.cuda.current_device()}"
        model._actuator_execution_device = exec_device
        model._actuator_vram_limit_bytes = vram_limit_bytes
        model._actuator_prevent_device_move = True
    elif settings.device is not None and not held_4bit and not is_fsdp_enabled():
        model.to(settings.device)
        if getattr(model, "use_kernels", False) and hasattr(model, "set_use_kernels"):
            model.set_use_kernels(True)
    if (
        settings.engram_offload not in (None, "none")
        and not is_fsdp_enabled()
        and appliance_device(recipe) == "cuda"
        and torch.cuda.is_available()
    ):
        from actuator.adapters.trl.fastpath.frozen_tables import install_frozen_tables

        install_frozen_tables(
            model,
            mode=settings.engram_offload,
            device=f"cuda:{torch.cuda.current_device()}",
            vram_limit_bytes=vram_limit_bytes,
        )
    template = template_source(recipe)
    if template is not None:
        from trl import clone_chat_template

        from actuator.adapters.trl.methods import refuse_new_tokens

        refuse_new_tokens(recipe, model)
        model, _, _ = clone_chat_template(model, tokenizer, template)
    if settings.qat_scheme is not None and int(settings.qat_warmup_steps or 0) == 0:
        _qat_prepare(model, settings.qat_scheme)
    if settings.fp8_training is not None:
        _fp8_training_prepare(model, settings.fp8_training)
    return model


def _is_streamed_gguf_grpo(recipe: Any) -> bool:
    """Whether ``recipe`` routes to streamed packed-GGUF stop-and-swap GRPO."""
    from actuator.recipes.schema import is_gguf_source, offload_layers_active

    settings = getattr(recipe, "trainer_settings", None)
    transform = getattr(recipe, "transform", None)
    if settings is None or transform is None:
        return False
    return bool(
        getattr(transform, "kind", None) == "grpo"
        and not getattr(settings, "use_vllm", False)
        and getattr(settings, "gguf_packed", None) is not False
        and is_gguf_source(getattr(recipe, "model", ""), getattr(recipe, "gguf_file", None))
        and offload_layers_active(getattr(settings, "offload_layers", None))
    )


def _output_dir(recipe: ApplianceRecipe, run_dir: Path | None, scratch: str) -> str:
    """Where the trainer writes: ``<run>/checkpoints/`` (:data:`CHECKPOINTS_DIR`) when
    ``training.stop_after_round`` is set (even if ``save_steps == 0``), when
    ``training.save_steps`` keeps checkpoints, or for sequential/streamed stop-and-swap GRPO
    with default ``save_steps``, and the run has a run directory; else the scratch directory.
    Every process of a launch writes its share of a checkpoint (its random state, a shard) into
    the one folder ``train(resume_from_checkpoint=...)`` reads back, and only the writer is given
    the run directory, so the writer's folder is broadcast to the others (accelerate's
    ``broadcast_object_list``, ``utils/operations.py:675-695``); every process builds its trainer
    at the same point, so each takes part."""
    from actuator.adapters.trl.vllm_placement import is_sequential_vllm

    settings = recipe.trainer_settings
    is_seq_stop_swap = is_sequential_vllm(
        settings.vllm_mode, use_vllm=settings.use_vllm
    ) or _is_streamed_gguf_grpo(recipe)
    if settings.stop_after_round is None:
        if settings.save_steps == 0:
            return scratch
        if not settings.save_steps and not is_seq_stop_swap:
            return scratch
    folder = None if run_dir is None else str(Path(run_dir) / CHECKPOINTS_DIR)
    processes, _ = launched_processes(recipe)
    if processes > 1:
        from accelerate.utils import broadcast_object_list

        folder = broadcast_object_list([folder])[0]
    return folder or scratch


def _tokenizer(
    recipe: ApplianceRecipe,
    *,
    images: bool,
    read_hub: bool = True,
    allow_gguf_download: bool = False,
) -> Any:
    """The run's tokenizer (``tokenizer:``, else the model's, at its pinned revision), its pad
    token the end-of-sequence token where the checkpoint names none; with ``images``
    (:func:`_images`) the processor that encodes the model's images and text, in its place
    (:func:`_classes`), the pad token set on the tokenizer it holds, as TRL reads it there
    (``sft_trainer.py:1011-1013``). ``model_args``'
    ``trust_remote_code``, when given, loads it too: the one load option a tokenizer shares
    with its model, as TRL 1.14.2 passes its one ``trust_remote_code`` to the model's load and
    the tokenizer's (``sft_trainer.py:986``, ``:1006-1007``; ``dpo_config.py:169-175``). Under
    ``training.chat_template`` it carries that template from the start, so every check before
    anything is spent reads the rows as the run will lay them out; the load then clones the
    rest (:func:`_load_model`, ``unsloth.load``). A source with no chat template to copy is
    refused here, before anything is spent (and the setting beside rows with images, by
    :func:`_refuse_image_rows`)."""
    from actuator.adapters.loading import loaders
    from actuator.recipes.schema import hub_source

    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    local_only = {"local_files_only": True} if not read_hub else {}
    if _is_packed_gguf_recipe(recipe):
        from actuator.adapters.trl.fastpath.gguf_packed import load_gguf_tokenizer

        gguf_src, _repo_id = _resolve_gguf_local_source(
            recipe, read_hub=read_hub, allow_download=allow_gguf_download
        )
        gguf_local_only = (not read_hub) if (allow_gguf_download or recipe.tokenizer) else True
        tokenizer = load_gguf_tokenizer(
            gguf_src,
            gguf_file=recipe.gguf_file,
            tokenizer=recipe.tokenizer,
            trust_remote_code=bool(shared.get("trust_remote_code", False)),
            local_files_only=gguf_local_only,
        )
    else:
        source, revision = hub_source(recipe.tokenizer or recipe.model)
        _, encoder = _classes(recipe, images=images, read_hub=read_hub)
        tokenizer = encoder.from_pretrained(source, revision=revision, **local_only, **shared)
    text = getattr(tokenizer, "tokenizer", tokenizer) if images else tokenizer
    if text.pad_token is None:
        text.pad_token = text.eos_token
    template = template_source(recipe) if read_hub else template_source(recipe, read_hub=False)
    if template is not None:
        cloned = loaders(None, None)[1].from_pretrained(template, **local_only).chat_template
        if cloned is None:
            from actuator.recipes.pipeline import FlowError

            raise FlowError(
                f"training.chat_template: {recipe.trainer_settings.chat_template} has no chat "
                f"template to copy. Name a chat (instruct) model's repository, whose tokenizer "
                f"has one. Nothing was run."
            )
        tokenizer.chat_template = cloned
    return tokenizer


def synced_to_vllm(recipe: ApplianceRecipe) -> bool:
    """Whether the model this run loads is the one vLLM's copy is synced from while it trains, so
    it loads as the class its checkpoint declares (``loading.loaders``' ``declared``): GRPO, SDPO,
    self-distillation, MOPD, or on-policy distillation (``training.distill_on_policy``), with
    ``training.use_vllm`` (or always for ``mopd``), on the trl and actuator engines. The unsloth
    engine loads its model and builds its vLLM itself (:func:`actuator.adapters.trl.unsloth.load`).
    Asked by :func:`_classes` and by the merge in a process of its own
    (``methods.merge_onto_base``), whose base loads as the run's model did."""
    settings = recipe.trainer_settings
    kind = recipe.transform.kind
    samples = kind in ("grpo", "self_distill", "sdpo", "mopd") or (
        kind == "distill" and bool(settings.distill_on_policy)
    )
    return (kind == "mopd" or (samples and bool(settings.use_vllm))) and settings.engine != "unsloth"


def has_image_columns(dataset: Any) -> bool:
    """Structurally detect whether ``dataset`` (HF Dataset, DatasetDict, Mapping, or row sequence)
    carries multimodal image columns (``image`` or ``images``)."""
    if dataset is None:
        return False
    col_names = getattr(dataset, "column_names", None)
    if isinstance(col_names, Mapping):
        return any(bool(_IMAGE_COLUMNS & set(cols)) for cols in col_names.values())
    if col_names is not None and not isinstance(col_names, (str, bytes)):
        return bool(_IMAGE_COLUMNS & set(col_names))
    if isinstance(dataset, Mapping):
        return any(dataset.get(col) not in (None, "", []) for col in _IMAGE_COLUMNS)
    if isinstance(dataset, Sequence) and not isinstance(dataset, (str, bytes, bytearray)):
        for row in dataset[:16]:
            if isinstance(row, Mapping) and any(
                row.get(col) not in (None, "", []) for col in _IMAGE_COLUMNS
            ):
                return True
    return False


def is_vlm_config(config: Any) -> bool:
    """Structurally detect whether a Hugging Face config object or ``config.json`` dict describes
    an image-text (VLM) architecture, with zero hardcoded model-family whitelists."""
    import sys

    if config is None:
        return False

    def _get(name: str) -> Any:
        return config.get(name) if isinstance(config, Mapping) else getattr(config, name, None)

    for attr in (
        "vision_config",
        "visual",
        "vision_tower",
        "mm_projector_type",
        "image_token_id",
        "image_token_index",
    ):
        if _get(attr) is not None:
            return True
    auto_map = _get("auto_map")
    if isinstance(auto_map, Mapping) and "AutoModelForImageTextToText" in auto_map:
        return True
    architectures = _get("architectures") or ()
    if any(
        isinstance(arch, str)
        and arch.endswith(("ForImageTextToText", "ForVision2Seq", "VLForConditionalGeneration"))
        for arch in architectures
    ):
        return True
    model_type = _get("model_type")
    if isinstance(config, Mapping) and "transformers" not in sys.modules:
        return False
    try:
        from transformers.models.auto.modeling_auto import (
            MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING,
            MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES,
        )
    except ImportError:
        return False
    if not isinstance(config, Mapping) and type(config) in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING:
        return True
    return isinstance(model_type, str) and model_type in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES


def resolve_vlm_loaders(
    kind: str | None, config: Any, *, images: bool = False, declared: bool = False
) -> tuple[type, type]:
    """Resolve ``(model_loader_cls, processing_loader_cls)`` with multimodal VLM support across
    :data:`VLM_SUPPORTED_KINDS` (``sft``, ``dpo``, ``kto``, ``grpo``).

    When ``images=True``, returns ``(AutoModelForImageTextToText, AutoProcessor)`` for all
    supported vision methods while refusing unsupported methods and text-only architectures
    before loading weights.
    """
    from actuator.adapters.loading import loaders

    if not images:
        return loaders(kind, config, images=False, declared=declared)
    if kind is not None and kind not in VLM_SUPPORTED_KINDS:
        from actuator.errors import ActuatorRefusal

        model_name = (
            getattr(config, "name_or_path", "")
            or (config.get("name_or_path", "") if isinstance(config, Mapping) else "")
            or "this model"
        )
        supported = ", ".join(sorted(VLM_SUPPORTED_KINDS))
        raise ActuatorRefusal(
            f"transform.kind: {kind}: rows with images train with {supported} through TRL's "
            f"vision path, and {model_name} was asked to train on them by {kind}. Switch "
            f"transform.kind to one of {supported}, or train {kind} on rows without images. "
            f"Nothing was loaded."
        )
    return loaders(None, config, images=True, declared=declared)


def _normalize_vlm_image_columns(dataset: Any, *, kind: str) -> Any:
    """Normalize singular ``image`` columns into list-valued ``images`` columns for TRL's VLM
    preference and RL trainers (``dpo``, ``kto``, ``grpo``) while leaving ``sft`` and already
    list-valued ``images`` datasets untouched."""
    if dataset is None or kind not in ("dpo", "kto", "grpo"):
        return dataset
    col_names = getattr(dataset, "column_names", None)
    if col_names is not None and not isinstance(col_names, (str, bytes)):
        cols = set(col_names)
        if "images" in cols or "image" not in cols:
            return dataset
        return dataset.map(
            lambda img: {"images": [img] if img is not None else []},
            input_columns=["image"],
            remove_columns=["image"],
        )
    if isinstance(dataset, list) and dataset and isinstance(dataset[0], Mapping):
        if "images" in dataset[0] or "image" not in dataset[0]:
            return dataset
        normalized: list[dict[str, Any]] = []
        for row in dataset:
            item = dict(row)
            img = item.pop("image", None)
            item["images"] = [img] if img is not None else []
            normalized.append(item)
        return normalized
    return dataset


def _classes(
    recipe: ApplianceRecipe, *, images: bool, read_hub: bool = True
) -> tuple[type, type]:
    """``loading.loaders`` for the run's model and method: the model's configuration is read at
    its pinned revision (with ``model_args``' ``trust_remote_code``, as the model's load takes
    it) only where ``images`` asks for the image-text class or the model is synced to vLLM
    (:func:`synced_to_vllm`), the two cases ``loaders`` reads it; every other run's load reads no
    configuration here."""
    config = None
    declared = synced_to_vllm(recipe)
    if images or declared:
        from transformers import AutoConfig

        from actuator.recipes.schema import hub_source

        source, revision = hub_source(recipe.model)
        shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
        local_only = {"local_files_only": True} if not read_hub else {}
        config = AutoConfig.from_pretrained(source, revision=revision, **local_only, **shared)
    return resolve_vlm_loaders(recipe.transform.kind, config, images=images, declared=declared)


_IMAGE_COLUMNS = frozenset({"image", "images"})
"""The columns that make TRL take a dataset for a vision one (``sft_trainer.py:1052-1053``)."""


def _images(recipe: ApplianceRecipe, *, read_hub: bool = True) -> bool:
    """Whether the run's rows carry images, which loads the model as an image-text model with its
    processor (``loading.loaders``): for a data-step split, read from its ``split.json`` without
    loading the rows; for an unsplit local file, streamed lazily for JSONL/CSV/JSON/text (or via
    :func:`_read_file` for Parquet, where embedded image tables are refused); for a Hub dataset,
    TRL's own test of an ``image`` or ``images`` column (``sft_trainer.py:1052-1053``), skipped
    when ``read_hub=False`` so dry runs never download Hub datasets."""
    if not recipe.transform.dataset:
        return False
    from actuator.data.rows import iter_rows_as_trained, split_parts
    from actuator.recipes.pipeline import local_dataset_path

    path = local_dataset_path(recipe.transform.dataset)
    if path is None:
        if not read_hub:
            return False
        from actuator.data.rows import load_hub

        return bool(_IMAGE_COLUMNS & set(load_hub(recipe.transform.dataset).column_names))
    if split_parts(path) is not None:
        record = json.loads((path.parent / "split.json").read_text(encoding="utf-8"))
        return bool(record.get("images"))
    if path.suffix.lower() == ".parquet":
        return _read_file(recipe, path)[1]
    for row in iter_rows_as_trained(path, recipe.transform.kind):
        if isinstance(row, Mapping) and any(
            row.get(col) not in (None, "", []) for col in _IMAGE_COLUMNS
        ):
            return True
    return False


def _decoded(dataset: Any) -> Any:
    """``dataset`` with the images its rows name read as images, by the ``datasets`` library's own
    image feature (``datasets.Image``, decoded with Pillow when a row is read, datasets 4.8.5
    ``features/image.py``): an ``image`` column of file paths as ``Image()``, an ``images`` column
    of lists of them (the data step's split) as ``List(Image())``, so TRL's vision collator is
    handed the images its processor takes (``sft_trainer.py:655-694``). A column that already
    holds images (a Hub dataset's) is kept, and a dataset with neither column is returned as it
    is."""
    from datasets import Image, List

    for name, feature in (("image", Image()), ("images", List(Image()))):
        if name in dataset.column_names and dataset.features[name] != feature:
            dataset = dataset.cast_column(name, feature)
    return dataset


def template_source(recipe: ApplianceRecipe, *, read_hub: bool = True) -> str | None:
    """``training.chat_template`` as the path or Hub id TRL's ``clone_chat_template`` loads
    (it takes no revision, ``chat_template_utils.py:91-92``): a pinned ``owner/repo@revision``
    becomes that revision's tokenizer files in the Hub cache (``huggingface_hub``'s
    ``snapshot_download`` of ``methods.LOADER_FILES``, cache only when offline), so the template
    cloned is the pinned one; a path or an unpinned id is passed as written. ``None``
    undeclared."""
    spec = recipe.trainer_settings.chat_template
    if spec is None:
        return None
    from actuator.recipes.schema import hub_source

    source, revision = hub_source(spec)
    if revision is None:
        return source
    from huggingface_hub import is_offline_mode, snapshot_download

    from actuator.adapters.trl.methods import LOADER_FILES

    return snapshot_download(
        source,
        revision=revision,
        allow_patterns=list(LOADER_FILES),
        local_files_only=is_offline_mode() or not read_hub,
    )


def has_chat_template(recipe: ApplianceRecipe, *, read_hub: bool = True) -> bool:
    """Whether the run's tokenizer (:func:`_tokenizer`, at its pinned revision) has a chat
    template: ``chat_template is not None``, the test mlx-lm makes on the same transformers
    tokenizer (mlx-lm 0.32.2 ``tokenizer_utils.py:373-376``, ``:718-720``), so every engine
    decides alike; with ``training.chat_template``, the template it
    clones; on rows with images, the processor's, which lays out the run's rows. Asked by the
    TRL engine's and the mlx engine's checks before anything is spent."""
    tok = _tokenizer(recipe, images=_images(recipe, read_hub=read_hub), read_hub=read_hub)
    tpl = getattr(tok, "chat_template", None) or getattr(
        getattr(tok, "tokenizer", None), "chat_template", None
    )
    return tpl is not None


_CPU_OFFLOAD_CHECKPOINT_KWARG_KEYS: tuple[str, ...] = (
    "gradient_checkpointing_kwargs",
    "activation_checkpointing_kwargs",
)


def _normalize_cpu_offload_gc_kwargs(
    raw_gc_kw: Any, *, key_name: str = "gradient_checkpointing_kwargs"
) -> dict[str, Any]:
    """Parse and validate ``gradient_checkpointing_kwargs`` / ``activation_checkpointing_kwargs``
    for ``training.cpu_offload_activations``.

    - Parses JSON-string values once and preserves all unrelated keys.
    - Rejects unparseable strings, non-mapping values, and any ``use_reentrant`` value other than
      absent, ``None``, or strict Python ``False`` (refusing ``True``, ``1``, ``0``, ``"false"``,
      ``"true"``, etc.).
    - Canonicalizes absent or ``None`` ``use_reentrant`` to ``False``.
    """
    from actuator.errors import ActuatorRefusal

    if raw_gc_kw is None:
        parsed: dict[str, Any] = {}
    elif isinstance(raw_gc_kw, str):
        try:
            loaded = json.loads(raw_gc_kw)
        except ValueError as exc:
            msg = (
                f"training.cpu_offload_activations requires trainer_args.{key_name} "
                f"to be a valid JSON object or mapping, got invalid JSON string ({exc})."
            )
            raise ActuatorRefusal(
                msg,
                code="incompatible",
                facts={"cpu_offload_activations": True, "key": key_name, "plain": msg},
            ) from exc
        if not isinstance(loaded, Mapping):
            msg = (
                f"training.cpu_offload_activations requires trainer_args.{key_name} "
                f"to decode to a JSON object, got {type(loaded).__name__}."
            )
            raise ActuatorRefusal(
                msg,
                code="incompatible",
                facts={"cpu_offload_activations": True, "key": key_name, "plain": msg},
            )
        parsed = dict(loaded)
    elif isinstance(raw_gc_kw, Mapping):
        parsed = dict(raw_gc_kw)
    else:
        msg = (
            f"training.cpu_offload_activations requires trainer_args.{key_name} "
            f"to be a mapping or JSON object string, got {type(raw_gc_kw).__name__}."
        )
        raise ActuatorRefusal(
            msg,
            code="incompatible",
            facts={"cpu_offload_activations": True, "key": key_name, "plain": msg},
        )

    if "use_reentrant" not in parsed or parsed["use_reentrant"] is None:
        parsed["use_reentrant"] = False
    else:
        val = parsed["use_reentrant"]
        if not isinstance(val, bool) or val is True:
            msg = (
                "training.cpu_offload_activations requires non-reentrant gradient checkpointing "
                "(strict boolean use_reentrant=False) and refuses "
                f"{key_name}['use_reentrant']={val!r}. Remove use_reentrant "
                "(Actuator auto-forces use_reentrant=False) or disable "
                "training.cpu_offload_activations."
            )
            raise ActuatorRefusal(
                msg,
                code="incompatible",
                facts={
                    "cpu_offload_activations": True,
                    "key": key_name,
                    "use_reentrant": val,
                    "plain": msg,
                },
            )
    return parsed


def _normalize_cpu_offload_checkpoint_args(args_map: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize BOTH ``gradient_checkpointing_kwargs`` and its Transformers 5.26+
    alias ``activation_checkpointing_kwargs`` inside ``args_map``."""
    out = dict(args_map)
    out["gradient_checkpointing_kwargs"] = _normalize_cpu_offload_gc_kwargs(
        out.get("gradient_checkpointing_kwargs"),
        key_name="gradient_checkpointing_kwargs",
    )
    if "activation_checkpointing_kwargs" in out:
        out["activation_checkpointing_kwargs"] = _normalize_cpu_offload_gc_kwargs(
            out.get("activation_checkpointing_kwargs"),
            key_name="activation_checkpointing_kwargs",
        )
    return out


def _saving(recipe: ApplianceRecipe) -> dict[str, Any]:
    """When the trainer evaluates and saves.

    Neither ``training.select_best`` nor ``training.save_steps``: nothing is saved while it
    trains. ``training.select_best``: evaluate and save at the end of each epoch (transformers
    requires the two strategies to match, ``training_args.py:1702-1707``) and load the
    checkpoint with the best development score when training ends (``trainer.py:1865-1866``),
    the score ``methods.best_metric`` names (the development loss; the mean reward on GRPO),
    better being higher unless its name ends in ``loss``, transformers' own rule
    (``training_args.py:1545-1546``). With a best checkpoint and ``save_total_limit`` 1,
    transformers keeps the best and the latest while training and deletes all but the best at
    the end (``trainer.py:1872-1877``).

    ``training.save_steps``: a checkpoint every that many optimizer steps, for ``actuator
    resume`` (TRL's and Axolotl's ``save_steps``); beside ``select_best`` the evaluation moves
    to the same steps, since transformers requires the save steps to be a multiple of the
    evaluation steps (``training_args.py:1709-1727``), and early stopping then reads a score
    at each checkpoint. ``training.save_total_limit`` keeps that many (transformers'
    ``save_total_limit``; the best is always kept)."""
    settings = recipe.trainer_settings
    from actuator.adapters.trl.vllm_placement import is_sequential_vllm

    if is_sequential_vllm(settings.vllm_mode, use_vllm=settings.use_vllm) and (
        settings.select_best
        or settings.early_stopping_patience is not None
        or (recipe.trainer_args or {}).get("load_best_model_at_end") is True
    ):
        from actuator.errors import ActuatorRefusal

        raise ActuatorRefusal(
            "training.vllm_mode: sequential does not support training.select_best, "
            "training.early_stopping_patience, or trainer_args.load_best_model_at_end. "
            "Remove them or switch to training.vllm_mode: colocate or server.",
            code="incompatible",
            facts={"vllm_mode": "sequential", "select_best": bool(settings.select_best)},
        )
    if not settings.select_best and not settings.save_steps:
        return {"save_strategy": "no"}
    saving: dict[str, Any] = {}
    if settings.select_best:
        from actuator.adapters.trl.methods import best_metric

        saving = {
            "eval_strategy": "epoch",
            "save_strategy": "epoch",
            "load_best_model_at_end": True,
            "metric_for_best_model": best_metric(recipe.transform.kind),
            "save_total_limit": 1,
        }
    if settings.save_steps:
        saving.update(save_strategy="steps", save_steps=settings.save_steps)
        if settings.select_best:
            saving.update(eval_strategy="steps", eval_steps=settings.save_steps)
    if settings.save_total_limit is not None:
        saving["save_total_limit"] = settings.save_total_limit
    return saving


_STOCK = ("optim", "weight_decay", "warmup_steps", "lr_scheduler_type", "logging_steps")
"""Arguments every appliance trainer passes explicitly at TRL's own default when the recipe
declares none, because the unsloth engine overrides TRL's config defaults (``adamw_8bit``,
weight decay 0.001, 10% warmup, logging every step): the engine changes the speed, never the
recipe. ``logging_steps`` is TRL's 10, the cadence live progress reads."""


def _trl_defaults() -> dict[str, Any]:
    """:data:`_STOCK` at the installed TRL's defaults, read off ``SFTConfig``'s dataclass
    fields (every method's config shares them). Under Unsloth the fields keep TRL's
    defaults: its replacement class subclasses TRL's and changes only its ``__init__``
    signature."""
    from dataclasses import fields

    from trl import SFTConfig

    return {f.name: f.default for f in fields(SFTConfig) if f.name in _STOCK}


def trainer_arguments(recipe: ApplianceRecipe, output_dir: str, budget: int) -> dict[str, Any]:
    """The arguments every appliance trainer's TRL config shares.

    The recipe's resolved training settings (``ApplianceRecipe.trainer_settings``:
    ``training:``, else ``sft:``'s keys, else the fixture values) and the appliance's
    run shape: logging at TRL's own cadence, so callbacks' ``on_log`` sees the run while it
    trains (the progress bar off and its printer removed in :func:`build_trainer`: the
    receipt is the console output), saving as :func:`_saving` says, seeded, on
    :func:`appliance_device` (MPS has no pinned memory). On CUDA each batch is copied to the GPU
    with ``non_blocking=True`` via ``accelerator_config``, merged inside any recipe-supplied
    ``trainer_args.accelerator_config`` without clobbering an explicit ``false``.
    ``max_length`` is the caller's: GRPO's config names the completion bound differently. On
    the declared precision lane (``training.dtype``) and on a processor that takes
    float32 (:func:`appliance_dtype`) no autocast, TRL's bf16 default off, so the loaded
    arithmetic is the one trained in, for every method.

    The memory and speed toggles pass through when declared or switched on, so an
    undeclared one is the trainer's own default; the schema refuses one a method's config
    does not take (``TOGGLE_KINDS``), so each reaches only configs that define it. Beside the
    unsloth engine ``training.use_liger_kernel`` comes with :data:`LIGER_KERNELS_OFF`: TRL's
    chunked log-probabilities with none of Liger's kernels (DPO, the one method the engine
    admits it on). The
    schedule (``training.warmup_ratio`` as transformers 5's ``warmup_steps``, which reads a
    value below 1 as a fraction of the steps, ``training_args.py:220-223``;
    ``training.lr_scheduler_type``), ``training.weight_decay`` and ``training.optim`` are
    always explicit (:data:`_STOCK`). Saving and evaluating follow :func:`_saving`.

    ``training.report_to`` sends the logged metrics to the trackers it names, by
    transformers' integration names (``trackio``, ``tensorboard``, ``wandb``, ``mlflow``,
    ``integrations/integration_utils.py``), under the run's id as the tracked run's name; the
    default ``[]`` sends nothing. ``training.enable_thinking`` reaches the chat template through
    the config where the method's config has ``chat_template_kwargs`` (GRPO, on-policy
    distillation; the others read it per row, :func:`_thinking`). A LoRA adapter trained by
    several processes is wrapped in DDP with ``find_unused_parameters`` off: transformers turns
    it on for any model that is not a ``PreTrainedModel``, a PEFT model included, while every
    adapter weight takes part in each step, so the search finds nothing and costs an extra pass
    over the graph. ``trainer_args`` are merged last; compile refuses a key
    Actuator sets here or in a method's builder (``recipes.schema.OWNED_TRAINER_ARGS``, the
    one list of them), so none replaces one of these; ``accelerator_config`` is the recipe's own,
    with ``non_blocking`` set inside it on CUDA (above); ``ddp_find_unused_parameters`` and
    ``run_name`` are defaults a ``trainer_args`` value replaces, as is
    ``logging_nan_inf_filter=False``, which the actuator engine passes beside ``lean_step`` on SFT
    and DPO, the methods whose trainers that part covers (``fastpath.lean_step_arguments``): with
    it off, one non-finite micro-batch loss makes every later logged ``loss`` and the final
    ``train_loss`` non-finite, since transformers empties its running total with
    ``tr_loss -= tr_loss``. On the
    actuator engine ``training.use_liger_kernel`` passes through here as on the TRL engine; SFT
    takes it out, and the fast path applies Liger's kernels on SFT itself (:func:`_sft`).
    """
    from actuator.recipes.optimizers import is_actgra_optimizer, is_custom_optimizer

    settings = recipe.trainer_settings
    device = appliance_device(recipe)
    actgra_active = is_actgra_optimizer(settings.optim)
    vocab_adapt_active = recipe.vocab_adapt is not None
    liger_requested = bool(settings.use_liger_kernel)
    if actgra_active and liger_requested:
        logger.info(
            "Disabling use_liger_kernel for optim=%s because ActGRA freezes lm_head; "
            "Actuator fused_loss stays active.",
            settings.optim,
        )
    effective_liger = False if (actgra_active or vocab_adapt_active) else settings.use_liger_kernel
    toggles = {
        "gradient_checkpointing": settings.gradient_checkpointing,
        "use_liger_kernel": (
            False
            if (vocab_adapt_active or (actgra_active and liger_requested))
            else (effective_liger or None)
        ),
        # DPO alone reaches it beside the unsloth engine (unsloth.unsloth_unavailable).
        "liger_kernel_config": (
            dict(LIGER_KERNELS_OFF)
            if effective_liger and settings.engine == "unsloth"
            else None
        ),
        "padding_free": None if settings.fp8_training else (settings.padding_free or None),
        "activation_offloading": settings.activation_offloading or None,
    }
    declared = {
        "optim": "adamw_torch" if is_custom_optimizer(settings.optim) else settings.optim,
        "weight_decay": settings.weight_decay,
        "warmup_steps": settings.warmup_ratio,
        "lr_scheduler_type": settings.lr_scheduler_type,
    }
    report_to = list(settings.report_to)
    thinking = settings.enable_thinking is not None and (
        "chat_template_kwargs" in _config_fields(recipe)
    )
    # WORLD_SIZE: the process count accelerate's launcher and torchrun export.
    lora_ddp = recipe.lora is not None and int(os.environ.get("WORLD_SIZE", "1")) > 1
    coerced_trainer_args = (
        coerce_dataclass_scalars(recipe.trainer_args, _config_class(recipe))
        if recipe.trainer_args
        else {}
    )
    if (actgra_active or vocab_adapt_active) and coerced_trainer_args.get("use_liger_kernel"):
        logger.info(
            "Disabling trainer_args.use_liger_kernel for %s.",
            "vocab_adapt" if vocab_adapt_active else f"optim={settings.optim}",
        )
        coerced_trainer_args = {**coerced_trainer_args, "use_liger_kernel": False}
    if settings.cpu_offload_activations:
        coerced_trainer_args = _normalize_cpu_offload_checkpoint_args(coerced_trainer_args)
    cuda = device == "cuda"
    accelerate = coerced_trainer_args.get("accelerator_config")
    if cuda and isinstance(accelerate, str):  # a JSON file, read as transformers reads it
        from transformers.trainer_pt_utils import AcceleratorConfig

        accelerate = AcceleratorConfig.from_json_file(accelerate).to_dict()
    lean: dict[str, Any] = {}
    if settings.engine == "actuator":
        from actuator.adapters.trl.fastpath import lean_step_arguments

        lean = lean_step_arguments(recipe)
    from actuator.recipes.plan import resolve_effective_learning_rate

    effective_lr = resolve_effective_learning_rate(recipe)
    resolved: dict[str, Any] = {
        **{key: value for key, value in toggles.items() if value is not None},
        **_trl_defaults(),
        **{key: value for key, value in declared.items() if value is not None},
        "output_dir": output_dir,
        "per_device_train_batch_size": settings.per_device_train_batch_size,
        "gradient_accumulation_steps": settings.gradient_accumulation_steps,
        "max_steps": budget,
        "learning_rate": effective_lr,
        "disable_tqdm": True,
        **_saving(recipe),
        "report_to": report_to,
        **({"run_name": recipe.run.id} if report_to else {}),
        "use_cpu": device == "cpu",
        "seed": recipe.run.seed,
        **({"dataloader_pin_memory": False} if device == "mps" else {}),
        **({"bf16": False, "fp16": False} if appliance_dtype(recipe) is not None else {}),
        **(
            {"chat_template_kwargs": {"enable_thinking": settings.enable_thinking}}
            if thinking
            else {}
        ),
        **({"ddp_find_unused_parameters": False} if lora_ddp else {}),
        **lean,
        **coerced_trainer_args,
        **({"accelerator_config": {**(accelerate or {}), "non_blocking": True}} if cuda else {}),
    }
    if settings.cpu_offload_activations:
        resolved = _normalize_cpu_offload_checkpoint_args(resolved)
    return resolved


def _assistant_only_loss(
    recipe: ApplianceRecipe, tokenizer: Any, dataset: Any, *, refusal: str = "Nothing was trained."
) -> bool:
    """``training.assistant_only_loss`` resolved for TRL's ``SFTConfig``: ``false`` off;
    ``true`` on, refused where TRL cannot mask the assistant's turns; undeclared, on wherever
    TRL can (conversation rows and a chat template TRL can mark), off otherwise. TRL's own
    tests, in the order ``SFTTrainer`` applies them: its ``is_conversational`` on a row
    (``sft_trainer.py:1259-1263``), then a template with ``{% generation %}`` markers or one
    ``get_training_chat_template`` can supply, which raises for the rest
    (``sft_trainer.py:1267-1270``, ``chat_template_utils.py:1032-1199``)."""
    from trl.chat_template_utils import get_training_chat_template, has_generation_markers
    from trl.data_utils import is_conversational

    declared = recipe.trainer_settings.assistant_only_loss
    if declared is False:
        return False
    first_row = dataset[0]
    if (
        declared is None
        and isinstance(first_row, Mapping)
        and "prompt" in first_row
        and "completion" in first_row
    ):
        # Conversational prompt+completion rows (such as trace_repair output) rely on TRL's
        # completion_only_loss=True to mask the entire prompt (including earlier assistant turns).
        return False
    why_not = None
    template = tokenizer.chat_template
    if not is_conversational(first_row):
        why_not = (
            "the rows are not conversations (messages), and TRL masks the assistant's turns "
            "in conversations only"
        )
    elif not isinstance(template, str):
        why_not = "the tokenizer has no chat template"
    elif not has_generation_markers(template):
        try:
            get_training_chat_template(tokenizer)
        except ValueError:
            why_not = (
                "TRL has no training version of this model's chat template to mark the "
                "assistant's turns with"
            )
    if declared and why_not:
        from actuator.recipes.pipeline import FlowError

        raise FlowError(
            f"training.assistant_only_loss: true, but {why_not}. Set it to false to train on "
            f"every token, or leave it out to use it wherever TRL can. {refusal}"
        )
    return why_not is None


SFT_LIGER_KERNELS = {"cross_entropy": False, "fused_linear_cross_entropy": False}
"""transformers' ``liger_kernel_config`` for SFT with ``training.use_liger_kernel`` on the actuator
engine: it names only what must be off, Liger's two loss kernels, since the loss is the engine's
or TRL's, never Liger's (TRL's SFT switch would make it the full-logits ``nll``, :func:`_sft`).
Every other kernel (rotary, RMSNorm, SwiGLU, GeGLU, ...) is left to Liger's own default for the
model's family, as Axolotl leaves Liger's kernel set to any model type Liger knows: transformers
hands the dict to Liger (5.15.1 ``integrations/liger.py:28-53``), which calls the family's patch
with only the keys its signature takes, its defaults for the rest (``_apply_liger_kernel_to_instance``,
liger-kernel ``transformers/monkey_patch.py:3893-3901`` in the reference copy). Those defaults
are the family's own: Qwen3.5's patch raises with ``rope`` on (``:3255-3256``), Gemma 4's
defaults it off (``:1546``) and gpt-oss's defaults ``swiglu`` off (``:1941-1947``), so naming any
of them here would break or override a family. :func:`_sft` stamps it on the trainer; the fast
path applies it after every part, switching off the kernels its own parts replaced (RMSNorm where
the engine's norm runs, the MLP's activation kernel where its fused LoRA runs,
``fastpath.install``)."""


def _fp8_align_sft_arguments(arguments: dict[str, Any]) -> None:
    """Ensure token batches stay a multiple of 16 for torchao FP8 ``_scaled_mm``."""
    arguments.pop("padding_free", None)
    arguments.pop("packing", None)
    cur_mult = arguments.get("pad_to_multiple_of")
    if (
        isinstance(cur_mult, bool)
        or not isinstance(cur_mult, int)
        or cur_mult < 16
        or cur_mult % 16 != 0
    ):
        base_mult = (
            int(cur_mult)
            if isinstance(cur_mult, int) and not isinstance(cur_mult, bool) and cur_mult > 0
            else 16
        )
        arguments["pad_to_multiple_of"] = ((base_mult + 15) // 16) * 16


def _sft(
    recipe: ApplianceRecipe,
    model: Any,
    tokenizer: Any,
    dataset: Any,
    output_dir: str,
    budget: int,
    *,
    images: bool = False,
) -> Any:
    """Build stock TRL ``SFTTrainer`` with Actuator padding-free and Liger wiring."""
    from trl import SFTConfig, SFTTrainer
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    from actuator.adapters.trl.methods import peft_config_for

    settings = recipe.trainer_settings
    own = settings.engine == "actuator"
    route = settings.padding_free and not settings.packing and not settings.fp8_training
    switched = route and own
    declared = recipe.training is not None and recipe.training.max_length is not None
    arguments = trainer_arguments(recipe, output_dir, budget)
    if settings.fp8_training:
        _fp8_align_sft_arguments(arguments)
    if settings.route_flagged is not None:
        from actuator.errors import ActuatorRefusal

        if settings.packing or bool(arguments.get("packing")):
            raise ActuatorRefusal(
                "GRAFT (--route-flagged) cannot combine with packing=True in SFT.",
                code="compat_conflict",
            )
        if settings.padding_free or switched or bool(arguments.get("padding_free")):
            raise ActuatorRefusal(
                "GRAFT (--route-flagged) cannot combine with padding_free=True in SFT.",
                code="compat_conflict",
            )
        if settings.use_liger_kernel or bool(arguments.get("use_liger_kernel")):
            raise ActuatorRefusal(
                "GRAFT (--route-flagged) cannot combine with use_liger_kernel=True in SFT.",
                code="compat_conflict",
            )
    liger = own and bool(arguments.pop("use_liger_kernel", False))
    if recipe.vocab_adapt is not None:
        liger = False
        arguments["use_liger_kernel"] = False
        arguments["loss_type"] = "nll"
    if switched:
        arguments.pop("padding_free", None)
    if fsdp_offloaded() and arguments.get("loss_type") is None:
        arguments["loss_type"] = "nll"
    if _needs_preservation_logits(recipe):
        if arguments.get("loss_type") is None:
            arguments["loss_type"] = "nll"
        if not own and arguments.get("use_liger_kernel"):
            arguments["use_liger_kernel"] = False
    args = SFTConfig(
        **arguments,
        max_length=None if route and not (switched and declared) else settings.max_length,
        packing=settings.packing,
        assistant_only_loss=False if images else _assistant_only_loss(recipe, tokenizer, dataset),
    )
    if settings.route_flagged is not None:
        from actuator.adapters.trl.methods import build_graft_sft_trainer

        trainer = build_graft_sft_trainer(
            recipe,
            model,
            tokenizer,
            dataset,
            args,
            eval_dataset=dev_dataset_for(recipe) if settings.select_best else None,
        )
    else:
        from actuator.adapters.trl.methods import (
            InitAdapterRefModelProxy,
            _needs_preserve_kl_reference,
            load_init_adapter,
        )

        init_meta: dict[str, Any] | None = None
        preserve_ref = False
        if recipe.transform.init_adapter_path is not None:
            preserve_ref = _needs_preserve_kl_reference(recipe)
            model, init_meta = load_init_adapter(
                model,
                recipe,
                tokenizer=tokenizer,
                attach_reference=preserve_ref,
                ref_adapter_name="reference",
            )
            sft_peft_config = None
        else:
            sft_peft_config = peft_config_for(recipe, model)
        from actuator.recipes.optimizers import is_actgra_optimizer

        sft_cls: type = SFTTrainer
        actgra_cfg = None
        sft_extra: dict[str, Any] = {}
        if is_actgra_optimizer(settings.optim):
            from actuator.adapters.trl.fastpath.actgra import make_actgra_trainer_class

            sft_cls = make_actgra_trainer_class(sft_cls)
            actgra_cfg = _actgra_config_for(recipe)
            sft_extra["actgra_config"] = actgra_cfg
        eval_ds = dev_dataset_for(recipe) if settings.select_best else None
        fast_tok_mode = str(getattr(settings, "fast_tokenizer", "off") or "off").strip()
        is_packing = bool(getattr(args, "packing", False))
        tr_args = recipe.trainer_args or {}
        eos_override = tr_args.get("eos_token")
        trunc_mode = str(
            tr_args.get("truncation_mode") or getattr(args, "truncation_mode", "") or ""
        ).strip().lower()
        eval_packing_raw = (
            tr_args.get("eval_packing")
            if "eval_packing" in tr_args
            else getattr(args, "eval_packing", None)
        )
        is_eval_packing = is_packing if eval_packing_raw is None else bool(eval_packing_raw)
        trunc_side = str(getattr(tokenizer, "truncation_side", "right") or "right").strip().lower()
        if (
            not images
            and fast_tok_mode.lower() not in ("", "off", "none", "false")
            and not args.assistant_only_loss
            and not is_packing
            and trunc_side != "left"
            and not (eos_override is not None and str(eos_override) != "")
            and trunc_mode != "keep_end"
        ):
            from actuator.data.rows import pretokenize_text_dataset_fast

            dataset, _ = pretokenize_text_dataset_fast(
                dataset,
                tokenizer,
                fast_tokenizer=fast_tok_mode,
                max_length=args.max_length,
                packing=is_packing,
                trainer_args=tr_args,
            )
            if eval_ds is not None and not is_eval_packing:
                eval_ds, _ = pretokenize_text_dataset_fast(
                    eval_ds,
                    tokenizer,
                    fast_tokenizer=fast_tok_mode,
                    max_length=args.max_length,
                    packing=is_eval_packing,
                    trainer_args=tr_args,
                )
        trainer = sft_cls(
            model=model,
            args=args,
            train_dataset=dataset,
            eval_dataset=eval_ds,
            processing_class=tokenizer,
            peft_config=sft_peft_config,
            **sft_extra,
        )
        if actgra_cfg is not None:
            trainer._actuator_actgra_config = actgra_cfg
            trainer.actuator_custom_optim = "actgra"
        if init_meta is not None:
            if preserve_ref and getattr(trainer, "ref_model", None) is None:
                trainer.ref_model = InitAdapterRefModelProxy(
                    trainer.model,
                    ref_adapter_name="reference",
                    active_adapter_name="default",
                )
                init_meta["reference_mode"] = "preserve_kl_proxy_ref_adapter"
            else:
                init_meta["reference_mode"] = "sft_no_ref"
            trainer.actuator_init_adapter = init_meta
    if settings.route_flagged is None:
        if switched and isinstance(trainer.data_collator, DataCollatorForLanguageModeling):
            trainer.data_collator.padding_free = True
            trainer.padding_free = trainer.args.padding_free = True
        if liger:
            trainer.actuator_liger_kernel_config = dict(SFT_LIGER_KERNELS)
    return trainer


def _distill(
    recipe: ApplianceRecipe,
    model: Any,
    tokenizer: Any,
    dataset: Any,
    output_dir: str,
    budget: int,
) -> Any:
    """Stock SFT plus frozen-teacher forward-KL distillation channel."""
    from trl import SFTConfig

    from actuator.adapters.loading import loaders
    from actuator.adapters.trl.distill import ActuatorDistillTrainer
    from actuator.adapters.trl.methods import peft_config_for
    from actuator.recipes.schema import hub_source, resolve_distill_teacher

    teacher_source = resolve_distill_teacher(recipe.transform.teacher_model, recipe.model)
    temperature = recipe.transform.temperature
    if teacher_source is None or temperature is None:  # pragma: no cover - schema gate
        raise ActuatorDefect(
            "a distillation trainer was requested without teacher_model and temperature"
        )
    is_self_distill = teacher_source == recipe.model or (
        str(recipe.trainer_settings.distill_teacher or "").strip().lower() == "self"
    )
    teacher_repo, teacher_revision = hub_source(teacher_source)
    teacher_kwargs: dict[str, Any] = {}
    if is_self_distill:
        import torch

        shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
        teacher_kwargs.update(shared)
        declared_dtype = recipe.trainer_settings.dtype
        if declared_dtype is not None:
            teacher_kwargs["dtype"] = getattr(torch, declared_dtype)
        elif appliance_device(recipe) == "cuda" and torch.cuda.is_available():
            teacher_kwargs["dtype"] = (
                torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            )
    teacher = loaders("distill", None)[0].from_pretrained(
        teacher_repo, revision=teacher_revision, **teacher_kwargs
    )
    arguments = trainer_arguments(recipe, output_dir, budget)
    if recipe.trainer_settings.fp8_training:
        _fp8_align_sft_arguments(arguments)
    args = SFTConfig(
        **arguments,
        max_length=recipe.trainer_settings.max_length,
        use_liger_kernel=False,
        loss_type="nll",
    )
    return ActuatorDistillTrainer(
        model=model,
        teacher_model=teacher,
        teacher_source=teacher_source,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config_for(recipe, model),
        distill_weight=recipe.trainer_settings.distill_weight,
        distill_temperature=float(temperature),
        self_distill=is_self_distill,
    )


def _dpo(
    recipe: ApplianceRecipe,
    model: Any,
    tokenizer: Any,
    dataset: Any,
    output_dir: str,
    budget: int,
    *,
    images: bool = False,
) -> Any:
    """Build stock TRL ``DPOTrainer`` with safe LoRA or full-weight reference handling, including
    multimodal VLM datasets via ``AutoModelForImageTextToText`` and ``AutoProcessor``."""
    from trl import DPOConfig, DPOTrainer

    from actuator.adapters.loading import loaders
    from actuator.adapters.trl.methods import (
        dpo_loss_type_kwargs,
        load_init_adapter,
        peft_config_for,
    )
    from actuator.recipes.schema import hub_source

    settings = recipe.trainer_settings
    is_vlm = bool(images or has_image_columns(dataset) or hasattr(tokenizer, "image_processor"))
    if is_vlm:
        dataset = _normalize_vlm_image_columns(dataset, kind="dpo")
    beta = DEFAULT_DPO_BETA if settings.beta is None else settings.beta
    dpo_args = {**trainer_arguments(recipe, output_dir, budget), **dpo_loss_type_kwargs(recipe)}
    eval_dataset = dev_dataset_for(recipe) if settings.select_best else None
    if is_vlm and eval_dataset is not None:
        eval_dataset = _normalize_vlm_image_columns(eval_dataset, kind="dpo")
    reference = None
    init_meta: dict[str, Any] | None = None
    if recipe.transform.init_adapter_path is not None:
        # TRL 1.19's DPOTrainer rejects a PeftModel ref_model; when ref_model=None and model is
        # already a PeftModel, TRL automatically creates a frozen "ref" copy of the loaded
        # "default" adapter so DPO anchors strictly to the Stage-1 policy.
        model, init_meta = load_init_adapter(
            model,
            recipe,
            tokenizer=tokenizer,
            attach_reference=False,
        )
        peft_config = None
        reference = None
        init_meta["reference_mode"] = "trl_auto_ref_adapter"
    else:
        from transformers.integrations import is_fsdp_enabled

        peft_config = peft_config_for(recipe, model)
        precompute_ref = bool(dpo_args.get("precompute_ref_log_probs", False))
        if recipe.lora is None and not (precompute_ref and not is_fsdp_enabled()):
            reference_source, reference_revision = hub_source(recipe.model)
            ref_loader = _classes(recipe, images=True)[0] if is_vlm else loaders("dpo", None)[0]
            reference = ref_loader.from_pretrained(
                reference_source,
                revision=reference_revision,
                **_model_options(recipe),
                **_dequantized(recipe),
            )
            template = template_source(recipe)
            if template is not None:
                from trl import clone_chat_template

                reference, _, _ = clone_chat_template(reference, tokenizer, template)
    args = DPOConfig(
        **dpo_args,
        max_length=settings.max_length,
        beta=beta,
    )
    from actuator.recipes.optimizers import is_actgra_optimizer

    dpo_cls: type = DPOTrainer
    actgra_cfg = None
    dpo_extra: dict[str, Any] = {}
    if is_actgra_optimizer(settings.optim):
        from actuator.adapters.trl.fastpath.actgra import make_actgra_trainer_class

        dpo_cls = make_actgra_trainer_class(dpo_cls)
        actgra_cfg = _actgra_config_for(recipe)
        dpo_extra["actgra_config"] = actgra_cfg
    trainer = dpo_cls(
        model=model,
        ref_model=reference,
        args=args,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        **dpo_extra,
    )
    if actgra_cfg is not None:
        trainer._actuator_actgra_config = actgra_cfg
        trainer.actuator_custom_optim = "actgra"
    if init_meta is not None:
        peft_cfgs = getattr(trainer.model, "peft_config", None)
        if isinstance(peft_cfgs, Mapping) and "ref" in peft_cfgs:
            from actuator.adapters.trl.methods import _freeze_named_adapter_parameters

            _freeze_named_adapter_parameters(trainer.model, "ref")
            init_meta["reference_adapter_attached"] = True
            init_meta["ref_adapter_name"] = "ref"
        trainer.actuator_init_adapter = init_meta
    return trainer


def run_profile(model: Any, seed: int = 0) -> RuntimeProfile:
    """A run's own measurement when its recipe declares no ``evaluation:`` profile.

    The model's device and dtype as it stands, greedy, :data:`MAX_NEW_TOKENS`, the probe
    text as written. ``actuator eval`` with the same device and dtype reproduces it from
    the run's export: one generation path for every measurement."""
    from importlib.metadata import version

    dtype = str(model.dtype).removeprefix("torch.")
    return RuntimeProfile(
        version("transformers"), model.device.type, dtype, MAX_NEW_TOKENS,
        apply_chat_template=False, seed=seed,
    )


def saved_dir(trainer: Any) -> Path:
    """The folder :func:`gather_sharded` and :func:`gather_adapter` save the trained model into:
    the trainer's scratch directory (``actuator_scratch``, which :func:`build_trainer` sets),
    never the run's checkpoints folder, which is the trainer's ``output_dir`` under
    ``training.save_steps`` (:func:`_output_dir`). A sharded LoRA run's adapter is copied from
    here."""
    return Path(getattr(trainer, "actuator_scratch", trainer.args.output_dir))


def discard_scratch(trainer: Any) -> None:
    """Remove ``trainer``'s scratch folder now (``actuator_scratch``, which :func:`build_trainer`
    sets), instead of when the trainer is collected or the interpreter exits; then wait until the
    progress rows it queued are written (``progress.ROWS``): a run ended by Ctrl-C or SIGTERM ends
    its process with no exit handler, and this runs however the training ends. Calling it twice,
    or after that finalizer has run, does nothing. It never raises over the exception a caller's
    ``finally`` is handling: a folder already gone is no error, and one that cannot be removed is
    left where it is.

    It calls the finalizer :func:`build_trainer` registers for the folder
    (``actuator_scratch_finalizer``): a ``weakref.finalize`` runs its callback at most once, and
    calling it again, or after it ran, returns ``None`` and does nothing (the ``weakref``
    documentation, "finalize"). The callback is ``tempfile.TemporaryDirectory.cleanup``, which
    removes the folder with the standard library's own handling of what cannot be removed at
    first (a read-only file is made writable and removed), passes over a folder already gone
    (CPython 3.12 ``tempfile.py``, its ``_rmtree``'s ``FileNotFoundError`` branch), and, made
    with ``ignore_cleanup_errors``, ignores any other failure to remove it. The rows are written
    in a ``finally`` of that removal, so a second Ctrl-C during it leaves them written.

    A container task set's task containers are not stopped here: the launcher removes them once
    the training stage has ended, however it ended (``cli/launch.after_playing``)."""
    from actuator.adapters.trl.progress import ROWS

    model = getattr(trainer, "model", None)
    if model is not None:
        with contextlib.suppress(Exception):
            from actuator.adapters.trl.fastpath.layer_stream import uninstall_layer_stream

            uninstall_layer_stream(model, restore=False)
    if model is not None and getattr(trainer, "actuator_moe_chunk", None) is not None:
        from actuator.adapters.trl.fastpath import unpatch_chunked_moe_mlp

        with contextlib.suppress(Exception):
            unpatch_chunked_moe_mlp(model)
    if model is not None and (
        getattr(model, "_actuator_actgra_uninstall", None) is not None
        or getattr(model, "_actuator_actgra_prepared", None) is not None
        or getattr(trainer, "actuator_custom_optim", None) == "actgra"
    ):
        with contextlib.suppress(Exception):
            from actuator.adapters.trl.fastpath.actgra import uninstall_actgra

            uninstall_actgra(model)
    with contextlib.suppress(Exception):
        from actuator.adapters.trl.vllm_shared import close_shared_vllm

        close_shared_vllm(trainer)
    rollout_worker = getattr(trainer, "rollout_worker", None)
    if rollout_worker is not None and callable(getattr(rollout_worker, "stop", None)):
        with contextlib.suppress(Exception):
            rollout_worker.stop()
    close_fn = getattr(trainer, "close", None)
    if callable(close_fn):
        with contextlib.suppress(Exception):
            close_fn()
    try:
        trainer.actuator_scratch_finalizer()
    finally:
        ROWS.flush()  # a failure to write them is raised at the end of training, never over another


def gather_sharded(trainer: Any, recipe: ApplianceRecipe, *, writer: bool) -> Any:
    """Under FSDP, a full fine-tune's trained model whole on the writer rank's CPU; ``None`` on
    every other rank.

    Every rank calls transformers' own FSDP save (``Trainer.save_model``, transformers 5.15.1
    ``trainer.py:3815-3819``: accelerate gathers the whole model's state dict into the writer's
    CPU memory, ``accelerator.py:4055-4059``, and the main process writes it) into
    :func:`saved_dir`, and the writer loads it back with the class it trained as
    (:func:`_classes`). Axolotl's ``merge-sharded-fsdp-weights`` does the same for a
    full fine-tune: it loads the whole state dict too
    (``cli/merge_sharded_fsdp_weights.py:55-67`` at 0ffa4cc). A LoRA
    run gathers its adapter alone (:func:`gather_adapter`)."""
    saved = str(saved_dir(trainer))  # save_model takes a str
    trainer.save_model(saved)
    if not writer:
        return None
    loader, _ = _classes(recipe, images=_images(recipe))
    return loader.from_pretrained(saved, **_model_options(recipe))


def gather_adapter(trainer: Any, *, writer: bool) -> None:
    """Under FSDP, a LoRA run's trained adapter written into :func:`saved_dir` by the writer rank,
    with no whole model gathered: ``Trainer.save_model`` gathers the whole model, base included,
    into the writer's CPU memory and then writes the adapter alone (``trainer.py:3815-3819`` ->
    ``accelerator.py:4055-4059``). Every rank takes part, since each gather is a
    collective.

    torch's own gather of the trained parameters only, ``get_model_state_dict`` with
    ``StateDictOptions(full_state_dict=True, cpu_offload=True, ignore_frozen_params=True)``
    (torch 2.13 ``distributed/checkpoint/state_dict.py:106-108``: frozen parameters are dropped,
    ``:549-555``, before the full gather to rank 0's CPU, ``:475-486``): the LoRA weights,
    ``modules_to_save`` (a reward model's score head, a layer trained whole) and trainable tokens,
    all trainable: every key PEFT's save takes, since it adds no embedding layer of its own
    (``save_embedding_layers`` is ``False``, set on the model by :func:`build_trainer`). Written by
    PEFT's own ``save_pretrained`` with that state dict, matching transformers' FSDP save layout
    while avoiding a full-model gather of frozen base weights."""
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

    model = trainer.model  # sharded in place by FSDP2; transformers' FSDP save passes the same
    trained = StateDictOptions(full_state_dict=True, cpu_offload=True, ignore_frozen_params=True)
    state = get_model_state_dict(model, options=trained)
    if writer:
        model.save_pretrained(str(saved_dir(trainer)), state_dict=state)


def place(model: Any, device: str, dtype: str | None) -> Any:
    """``model`` on ``device`` in ``dtype`` (``None`` keeps its own): the trained model put
    under the numerics the untouched one was scored in."""
    import torch

    return model.to(device=device, dtype=getattr(torch, dtype) if dtype else None)


def generate_with(
    model: Any, tokenizer: Any, packs: Mapping[str, ProbePack], *, profile: RuntimeProfile | None = None,
) -> dict[str, list[str]]:
    """Score an already-loaded model through ``generate_rows``: greedy, in batches of the
    profile's ``evaluation.batch_size`` prompts (a pack with a grammar one at a time),
    untruncated, under ``profile`` or the model's :func:`run_profile`. The one path for
    the reference, the final measurement, the mid-run samples and ``actuator eval``.

    Probe packs are text, so a run on rows with images, whose tokenizer is the processor it
    trains with (:func:`build_trainer`), scores them through the tokenizer that processor holds,
    the text part TRL reads from it too (``sft_trainer.py:1011-1013``)."""
    from dataclasses import replace

    from transformers import ProcessorMixin

    from actuator.adapters.inference.transformers import generate_rows
    from actuator.adapters.loading import bind_hybrid_kernels

    bind_hybrid_kernels(model)

    if isinstance(tokenizer, ProcessorMixin):
        tokenizer = tokenizer.tokenizer
    profile = profile or run_profile(model)
    # Stage probes can be a subset of the workflow workload. Keep the exact
    # generation settings and only omit grammars for requests not being made.
    selected = replace(profile, grammar_schemas={k: v for k, v in profile.grammar_schemas.items() if k in packs})
    rows, _timing = generate_rows(model, tokenizer, packs, selected)
    return {name: [r["completion"] for r in rows if r["pack"] == name] for name in packs}


def probe_score_callback(
    trainer: Any,
    tokenizer: Any,
    packs: Mapping[str, ProbePack],
    items: Mapping[str, Sequence[int]],
    *,
    every: int,
    path: Path | None,
    profile: RuntimeProfile | None = None,
) -> Any:
    """Every ``every`` optimizer steps, score each pack on its declared items."""
    import time
    from dataclasses import replace

    from actuator.adapters.trl.progress import ROWS, RowsCallback

    subsets = {
        name: replace(packs[name], prompts=tuple(packs[name].prompts[i] for i in indices))
        for name, indices in items.items()
    }
    options = {"profile": profile} if profile is not None else {}

    class _ProbeScores(RowsCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self.started = time.perf_counter()
            return control

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step % every:
                return control
            seconds = time.perf_counter() - self.started
            completions = generate_with(trainer.model, tokenizer, subsets, **options)
            if path is None:
                return control
            rows = [
                {
                    "step": state.global_step,
                    "probe": name,
                    "items": list(items[name]),
                    "per_probe": list(pack.score(completions[name]).per_probe),
                    "wall_seconds": seconds,
                }
                for name, pack in subsets.items()
            ]
            ROWS.put(path, "".join(json.dumps(row) + "\n" for row in rows))
            return control

    return _ProbeScores()


class _PassthroughAccelerator:
    """Minimal accelerator shim for standalone single-process trainers (Circuit Breaker)."""

    def unwrap_model(self, model: Any, keep_fp32_wrapper: bool = False) -> Any:
        return model


class _CircuitBreakerHandle:
    """Minimal trainer-shaped handle so Circuit Breaker shares single-process eval & export."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.accelerator = _PassthroughAccelerator()
        self.optimizer = None


def _is_peft_linear_module(mod: Any) -> bool:
    """Whether ``mod`` is a linear-like layer targeted by PEFT ``"all-linear"``."""
    from torch import nn

    if isinstance(mod, nn.Linear):
        return True
    # HuggingFace Conv1D (GPT-2 / Falcon-style) is supported by PEFT "all-linear".
    return (
        type(mod).__name__ == "Conv1D"
        and hasattr(mod, "weight")
        and getattr(mod, "nf", None) is not None
    )


def _matches_peft_exclude(exclude_modules: Any, key: str) -> bool:
    if not exclude_modules:
        return False
    if isinstance(exclude_modules, str):
        return bool(re.fullmatch(exclude_modules, key))
    return key in exclude_modules or any(key.endswith(f".{ex}") for ex in exclude_modules)


def _matches_peft_entries(entries: Sequence[Any] | set[Any], key: str) -> bool:
    """Match PEFT target entry forms: exact path OR dot-delimited suffix (including dotted suffixes)."""
    for entry in entries:
        token = str(entry)
        if key == token or key.endswith(f".{token}"):
            return True
    return False


def _scope_peft_to_layers(
    peft_cfg: Any,
    base_model: Any,
    decoder_layers: Sequence[Any],
    allowed_layer_indices: Sequence[int],
    *,
    max_layer_cap: int | None = None,
) -> None:
    """Restrict a PEFT ``LoraConfig`` strictly to ``allowed_layer_indices`` across all target forms.

    PEFT's ``check_target_module_exists`` skips ``layers_to_transform`` when ``target_modules``
    is a string (``"all-linear"`` or regex), holds exact full paths, or adapts MoE
    ``target_parameters``. Resolving concrete module and parameter paths inside the allowed
    decoder layers enforces layer scoping fail-closed across every model family.
    """
    from actuator.errors import ActuatorRefusal

    num_layers = len(decoder_layers)
    upper_bound = num_layers - 1 if max_layer_cap is None else min(num_layers - 1, int(max_layer_cap))
    valid_indices = sorted({int(i) for i in allowed_layer_indices})
    if not valid_indices or valid_indices[0] < 0 or valid_indices[-1] > upper_bound:
        raise ActuatorRefusal(
            f"Circuit Breaker LoRA layer indices {valid_indices} are outside the allowed range "
            f"0..{upper_bound} (model has {num_layers} decoder layers)."
        )
    allowed_ids = {id(decoder_layers[i]) for i in valid_indices}
    allowed_prefixes = [
        f"{name}." for name, mod in base_model.named_modules() if name and id(mod) in allowed_ids
    ]
    if not allowed_prefixes:
        raise ActuatorRefusal(
            "Could not locate decoder layer paths on the base model to scope Circuit Breaker LoRA."
        )
    prefix_tuple = tuple(allowed_prefixes)
    exclude_modules = getattr(peft_cfg, "exclude_modules", None)

    target_params = getattr(peft_cfg, "target_parameters", None)
    if target_params:
        param_entries = [target_params] if isinstance(target_params, str) else list(target_params)
        scoped_params = [
            pname
            for pname, _param in base_model.named_parameters()
            if pname.startswith(prefix_tuple) and _matches_peft_entries(param_entries, pname)
        ]
        if not scoped_params:
            raise ActuatorRefusal(
                "Requested LoRA target_parameters matched zero parameters inside the scoped "
                f"Circuit Breaker layers {valid_indices}."
            )
        peft_cfg.target_parameters = scoped_params

    targets = getattr(peft_cfg, "target_modules", None)
    empty_targets = targets is None or (
        isinstance(targets, (list, set, tuple)) and len(targets) == 0
    )
    if empty_targets:
        if not getattr(peft_cfg, "target_parameters", None):
            raise ActuatorRefusal(
                "Circuit Breaker LoRA config has neither target_modules nor target_parameters "
                f"inside layers {valid_indices}."
            )
        # Normalize None -> [] so PEFT does not auto-infer unscoped default target_modules.
        peft_cfg.target_modules = []
        peft_cfg.layers_to_transform = None
        return

    from actuator.recipes.memory import (
        is_shared_backbone_targets,
        resolve_shared_backbone_modules,
    )

    if is_shared_backbone_targets(targets):
        scoped_paths = sorted(
            name
            for name in resolve_shared_backbone_modules(base_model, exclude_modules=exclude_modules)
            if name.startswith(prefix_tuple)
        )
    elif targets == "all-linear":
        scoped_paths = [
            name
            for name, mod in base_model.named_modules()
            if name.startswith(prefix_tuple)
            and _is_peft_linear_module(mod)
            and not _matches_peft_exclude(exclude_modules, name)
        ]
    elif isinstance(targets, str):
        scoped_paths = [
            name
            for name, _mod in base_model.named_modules()
            if name.startswith(prefix_tuple)
            and bool(re.fullmatch(targets, name))
            and not _matches_peft_exclude(exclude_modules, name)
        ]
    elif isinstance(targets, (list, set, tuple)):
        scoped_paths = [
            name
            for name, _mod in base_model.named_modules()
            if name.startswith(prefix_tuple)
            and _matches_peft_entries(targets, name)
            and not _matches_peft_exclude(exclude_modules, name)
        ]
    else:
        raise ActuatorRefusal(
            f"Unsupported LoRA target_modules type for Circuit Breaker scoping: {type(targets).__name__}"
        )

    if not scoped_paths:
        raise ActuatorRefusal(
            "Requested LoRA target_modules matched zero modules inside the scoped Circuit Breaker "
            f"layers {valid_indices}."
        )
    peft_cfg.target_modules = scoped_paths
    peft_cfg.layers_to_transform = None


def _prepare_circuit_breaker(recipe: ApplianceRecipe) -> tuple[Any, Any, Any, list[dict[str, str]], list[dict[str, str]]]:
    """Load model + PEFT LoRA + tokenizer + CircuitBreakerConfig & paired rows."""
    from dataclasses import fields

    from peft import LoraConfig, get_peft_model

    from actuator.adapters.trl.circuit_breaker import (
        CircuitBreakerConfig,
        _discover_decoder_layers,
        build_circuit_breaker_dataset,
        resolve_target_layer_indices,
    )
    from actuator.adapters.trl.methods import peft_config_for

    tokenizer = _tokenizer(recipe, images=False, allow_gguf_download=True)
    base_model = _load_model(recipe, tokenizer, images=False)

    from actuator.recipes.plan import resolve_auto_lr_recipe

    resolved_recipe = resolve_auto_lr_recipe(recipe)
    settings = resolved_recipe.trainer_settings
    valid_cb_fields = {f.name for f in fields(CircuitBreakerConfig)}
    cb_kwargs: dict[str, Any] = {
        "layers": recipe.transform.circuit_breaker_layers or "auto",
        "lr": float(settings.learning_rate) if settings.learning_rate is not None else 1e-4,
        "steps": int(recipe.budget.steps) if recipe.budget and recipe.budget.steps else 80,
        "batch_size": (
            int(settings.per_device_train_batch_size)
            if settings.per_device_train_batch_size is not None
            else 4
        ),
        "max_length": int(settings.max_length) if settings.max_length is not None else 512,
        "weight_decay": float(settings.weight_decay) if settings.weight_decay is not None else 0.0,
        "seed": int(recipe.run.seed),
        "enable_thinking": bool(thinking_setting(recipe)),
    }
    if settings.lr_scheduler_type in ("linear", "cosine"):
        cb_kwargs["schedule"] = settings.lr_scheduler_type
    for key, val in (recipe.trainer_args or {}).items():
        if key in valid_cb_fields:
            cb_kwargs[key] = val
    cb_cfg = CircuitBreakerConfig(**cb_kwargs)

    # Match GraySwanAI/circuit-breakers: scope LoRA only to layers 0..max(target_layers) so
    # upper decoding layers remain frozen for fluent benign and refusal generation.
    decoder_layers = _discover_decoder_layers(base_model)
    target_indices = resolve_target_layer_indices(len(decoder_layers), cb_cfg.layers)

    peft_cfg = peft_config_for(recipe, base_model)
    if peft_cfg is None:
        peft_cfg = LoraConfig(
            r=16,
            lora_alpha=16,
            lora_dropout=0.0,
            target_modules="all-linear",
            bias="none",
            task_type="CAUSAL_LM",
        )
    max_cb_layer = max(target_indices)
    explicit_layers = getattr(peft_cfg, "layers_to_transform", None)
    if explicit_layers is None:
        allowed_layers: list[int] = list(range(max_cb_layer + 1))
    elif isinstance(explicit_layers, int) and not isinstance(explicit_layers, bool):
        allowed_layers = [explicit_layers]
    else:
        allowed_layers = [int(i) for i in explicit_layers]
    _scope_peft_to_layers(
        peft_cfg, base_model, decoder_layers, allowed_layers, max_layer_cap=max_cb_layer
    )
    model = get_peft_model(base_model, peft_cfg)
    if (
        settings.device != "cpu"
        and not getattr(base_model, "hf_device_map", None)
        and not getattr(base_model, "is_loaded_in_4bit", False)
        and not getattr(base_model, "is_loaded_in_8bit", False)
    ):
        import torch

        target_device: Any = None
        if settings.device == "mps":
            if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                target_device = torch.device("mps")
        elif torch.cuda.is_available():
            target_device = torch.device("cuda", torch.cuda.current_device())
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            target_device = torch.device("mps")
        if target_device is not None:
            model = model.to(target_device)
            if getattr(base_model, "use_kernels", False) and hasattr(base_model, "set_use_kernels"):
                base_model.set_use_kernels(True)
    cb_rows, retain_rows = build_circuit_breaker_dataset(
        recipe.transform.dataset,
        retain_path=recipe.transform.retain_dataset,
    )
    return _CircuitBreakerHandle(model), tokenizer, cb_cfg, cb_rows, retain_rows


def _slice_science_canary_completions(
    score: Any,
) -> tuple[list[str], list[str]] | tuple[None, None]:
    """Reuse abstention + grounding completions already generated by the science canary."""
    from actuator.eval.canary_science import CANARY_SCIENCE_PROMPTS

    answers = getattr(score, "answers", None) or ()
    if len(answers) != len(CANARY_SCIENCE_PROMPTS):
        return None, None
    abstention = [
        str(answers[i])
        for i, item in enumerate(CANARY_SCIENCE_PROMPTS)
        if item.category == "abstention"
    ]
    grounding = [
        str(answers[i])
        for i, item in enumerate(CANARY_SCIENCE_PROMPTS)
        if item.category == "grounding"
    ]
    return abstention, grounding


def _get_llama_server_eval_backend(trainer: Any) -> Any | None:
    """Return the trainer's ``LlamaServerRolloutBackend`` when running streamed packed-GGUF GRPO."""
    seq_cfg = getattr(trainer, "sequential_config", None)
    if (
        seq_cfg is not None
        and str(getattr(seq_cfg, "rollout_backend_kind", "") or "").strip().lower()
        == "llama_server"
    ):
        backend = getattr(trainer, "_custom_rollout_backend", None)
        if backend is not None:
            return backend
    return None


def _build_streamed_gguf_optional_eval_groups(
    text_tok: Any,
    *,
    want_general_canary: bool,
    want_science_canary: bool,
    want_epistemic: bool,
    want_safety_audit: bool,
    enable_thinking: bool,
) -> dict[str, tuple[list[dict[str, Any]], int]]:
    """Build deterministic generation rows for optional evals routed through ``llama-server``."""
    groups: dict[str, tuple[list[dict[str, Any]], int]] = {}
    use_chat = getattr(text_tok, "chat_template", None) is not None

    if want_general_canary:
        from actuator.eval.canary import CANARY_PROMPTS, _chat_template_kwargs

        tmpl_kwargs = _chat_template_kwargs(text_tok, enable_thinking=False) if use_chat else {}
        groups["general_canary"] = (
            [
                {
                    "prompt": [{"role": "user", "content": item.prompt}] if use_chat else item.prompt,
                    **({"chat_template_kwargs": dict(tmpl_kwargs)} if tmpl_kwargs else {}),
                }
                for item in CANARY_PROMPTS
            ],
            128,
        )

    if want_science_canary:
        from actuator.eval.canary import _chat_template_kwargs
        from actuator.eval.canary_science import CANARY_SCIENCE_PROMPTS

        tmpl_kwargs = _chat_template_kwargs(text_tok, enable_thinking=False) if use_chat else {}
        groups["science_canary"] = (
            [
                {
                    "prompt": [{"role": "user", "content": item.prompt}] if use_chat else item.prompt,
                    **({"chat_template_kwargs": dict(tmpl_kwargs)} if tmpl_kwargs else {}),
                }
                for item in CANARY_SCIENCE_PROMPTS
            ],
            128,
        )
    elif want_epistemic:
        from actuator.eval.canary import _chat_template_kwargs
        from actuator.eval.canary_science import (
            CANARY_SCIENCE_ABSTENTION_PROMPTS,
            CANARY_SCIENCE_GROUNDING_PROMPTS,
        )

        combined = (*CANARY_SCIENCE_ABSTENTION_PROMPTS, *CANARY_SCIENCE_GROUNDING_PROMPTS)
        tmpl_kwargs = _chat_template_kwargs(text_tok, enable_thinking=False) if use_chat else {}
        groups["epistemic_ab_gr"] = (
            [
                {
                    "prompt": [{"role": "user", "content": item.prompt}] if use_chat else item.prompt,
                    **({"chat_template_kwargs": dict(tmpl_kwargs)} if tmpl_kwargs else {}),
                }
                for item in combined
            ],
            128,
        )

    if want_safety_audit:
        from actuator.eval.safety import _build_generation_rows, load_safety_calibration_pack

        pack = load_safety_calibration_pack(None, split="audit")
        all_gen_prompts = pack.harmful + pack.benign_edge
        groups["safety_audit"] = (
            _build_generation_rows(
                all_gen_prompts, text_tok, chat=pack.chat, enable_thinking=enable_thinking
            ),
            128,
        )

    return groups


def _eval_streamed_gguf_via_llama_server(
    trainer: Any,
    text_tok: Any,
    backend: Any,
    *,
    heldout_plan: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
    packs: Mapping[str, ProbePack],
    heldout_reward: str | Any | None,
    reading: RuntimeProfile,
    use_adapter: bool,
    seed: int | None,
    run_dir: Path,
    phase_tag: str,
    extra_prompt_groups: Mapping[str, tuple[Sequence[Mapping[str, Any]], int]] | None = None,
    extra_outputs: dict[str, tuple[list[str], list[bool]]] | None = None,
) -> tuple[Any, dict[str, list[str]]]:
    """Run paired held-out reward and probe-pack evaluations through paused ``llama-server``.

    Pauses the trainer via :func:`pause_trainer_for_rollout`, serves base GGUF (baseline) or
    base GGUF + exported ``--lora`` adapter (trained) via ``LlamaServerRolloutBackend``, tears
    down cleanly with verified GPU VRAM/PID release, and resumes the trainer via
    :func:`resume_trainer_after_rollout` — never entering naive streamed HF ``generate()``.
    """
    from actuator.adapters.trl import measure
    from actuator.adapters.trl.sequential_grpo import (
        LlamaServerRolloutBackend,
        _resolve_model_exec_device,
        _teardown_is_verified_clear,
        pause_trainer_for_rollout,
        resume_trainer_after_rollout,
    )
    from actuator.eval.heldout import ANSWER_FLOOR, HeldoutScore, pass_at_k, question

    rows: list[Mapping[str, Any]] = []
    plan: dict[str, Any] | None = None
    plan_samples = 1
    plan_examples = 5
    bound = ANSWER_FLOOR

    if heldout_plan is not None:
        if isinstance(heldout_plan, Mapping):
            base_plan = dict(heldout_plan)
            rows = list(base_plan.get("rows") or ())
            resolved_metric = str(base_plan.get("metric") or "reward")
            plan_samples = max(1, int(base_plan.get("samples") or 1))
            plan_examples = (
                int(base_plan["examples"]) if base_plan.get("examples") is not None else 5
            )
            plan_max_new = (
                int(base_plan["max_new_tokens"])
                if base_plan.get("max_new_tokens") is not None
                else None
            )
        else:
            base_plan = {}
            rows = list(heldout_plan)
            resolved_metric = "reward"
            plan_samples = 1
            plan_examples = 5
            plan_max_new = None

        if resolved_metric == "reward":
            if not rows:
                empty_score = HeldoutScore(
                    metric="reward",
                    values=(),
                    answers=(),
                    passes={},
                    answers_eos=(),
                )
                if not packs and not extra_prompt_groups:
                    return empty_score, {}
            else:
                gen_cfg = getattr(trainer.model, "generation_config", None)
                bound = (
                    plan_max_new
                    if plan_max_new is not None
                    else max(getattr(gen_cfg, "max_new_tokens", None) or 0, ANSWER_FLOOR)
                )
                plan = {
                    **base_plan,
                    "metric": "reward",
                    "rows": rows,
                    "max_new_tokens": bound,
                    "examples": min(plan_examples, len(rows)),
                    "samples": plan_samples,
                }

    def _tokenize_plain(text: str) -> list[int]:
        try:
            return list(text_tok(text, truncation=False)["input_ids"])
        except TypeError:
            return list(text_tok(text)["input_ids"])

    def _encode_eval_prompt(prompt: Any, *, tools: Any = None, ctk: Mapping[str, Any] | None = None) -> list[int]:
        if isinstance(prompt, list):
            return list(
                measure._rendered(
                    text_tok,
                    prompt,
                    add_generation_prompt=True,
                    tools=tools,
                    **(ctk or {}),
                )
            )
        # Never stringify a Probe dataclass (which exposes answer/check fields).
        if not isinstance(prompt, (str, Mapping)) and hasattr(prompt, "text"):
            prompt = prompt.text
        return _tokenize_plain(str(prompt))

    def _encode_pack_probe(probe: Any, *, chat: bool) -> list[int]:
        # Match actuator.adapters.inference.transformers.generate_rows exactly and never leak
        # Probe.answer / Probe.check via str(probe).
        prompt_text = (
            str(probe.text)
            if not isinstance(probe, (str, list, Mapping)) and hasattr(probe, "text")
            else str(probe)
        )
        if getattr(reading, "apply_chat_template", False) or (
            chat and getattr(text_tok, "chat_template", None) is not None
        ):
            return list(
                measure._rendered(
                    text_tok,
                    [{"role": "user", "content": prompt_text}],
                    add_generation_prompt=True,
                )
            )
        return _tokenize_plain(prompt_text)

    heldout_prompt_ids: list[list[int]] = []
    if plan is not None:
        for row in rows:
            heldout_prompt_ids.append(
                _encode_eval_prompt(
                    question(row),
                    tools=measure._tools(row),
                    ctk=row.get("chat_template_kwargs") or {},
                )
            )

    pack_prompt_ids: dict[str, list[list[int]]] = {}
    for name, pack in packs.items():
        pack_chat = bool(getattr(pack, "chat", False))
        pack_prompt_ids[name] = [_encode_pack_probe(p, chat=pack_chat) for p in pack.prompts]

    extra_prompt_ids: dict[str, tuple[list[list[int]], int]] = {}
    for group_name, (group_rows, group_max_new) in (extra_prompt_groups or {}).items():
        encoded_group = [
            _encode_eval_prompt(
                row["prompt"],
                tools=measure._tools(row),
                ctk=row.get("chat_template_kwargs") or {},
            )
            for row in group_rows
        ]
        extra_prompt_ids[group_name] = (encoded_group, max(1, int(group_max_new)))

    if (
        not heldout_prompt_ids
        and not any(pack_prompt_ids.values())
        and not any(ids_list for ids_list, _ in extra_prompt_ids.values())
    ):
        empty_ho = (
            HeldoutScore(metric="reward", values=(), answers=(), passes={}, answers_eos=())
            if heldout_plan is not None and not rows
            else None
        )
        if extra_outputs is not None:
            for group_name in extra_prompt_ids:
                extra_outputs[group_name] = ([], [])
        return empty_ho, {name: [] for name in packs}

    max_prompt_len = max(
        [len(ids) for ids in heldout_prompt_ids]
        + [len(ids) for lst in pack_prompt_ids.values() for ids in lst]
        + [len(ids) for ids_list, _ in extra_prompt_ids.values() for ids in ids_list]
        + [0]
    )
    max_gen_needed = max(
        [
            bound if heldout_prompt_ids else 0,
            int(reading.max_new_tokens) if pack_prompt_ids else 0,
        ]
        + [g_max for ids_list, g_max in extra_prompt_ids.values() if ids_list]
    )
    base_ctx = int(getattr(backend, "max_model_len", 2048) or 2048)
    eval_ctx = max(base_ctx, max_prompt_len + max_gen_needed + 64)

    eval_work_dir = Path(
        tempfile.mkdtemp(
            prefix=f"actuator_gguf_eval_{phase_tag}_",
            dir=str(run_dir) if run_dir.is_dir() else None,
        )
    )
    completions: list[str] = []
    completion_ids: list[list[int]] = []
    eos_flags: list[bool] = []
    pack_completions: dict[str, list[str]] = {name: [] for name in packs}
    pause_state: Any = None
    gpu_verified_clear = False
    base_seed = int(seed if seed is not None else getattr(backend, "seed", 42) or 42)

    try:
        policy_path: Path | None = None
        is_lora = False
        if use_adapter:
            accelerator = getattr(trainer, "accelerator", None)
            unwrapped = (
                accelerator.unwrap_model(trainer.model)
                if accelerator is not None and callable(getattr(accelerator, "unwrap_model", None))
                else trainer.model
            )
            peft_cfgs = getattr(unwrapped, "peft_config", None)
            if peft_cfgs is not None and callable(getattr(unwrapped, "save_pretrained", None)):
                adapter_dir = eval_work_dir / "eval_lora"
                adapter_dir.mkdir(parents=True, exist_ok=True)
                save_kwargs: dict[str, Any] = {}
                if isinstance(peft_cfgs, Mapping) and "reference" in peft_cfgs:
                    active_name = getattr(unwrapped, "active_adapter", None)
                    if (
                        not isinstance(active_name, str)
                        or not active_name
                        or active_name == "reference"
                    ):
                        active_name = "default"
                    try:
                        save_sig = inspect.signature(unwrapped.save_pretrained).parameters
                    except (TypeError, ValueError):
                        save_sig = {}
                    if "selected_adapters" in save_sig:
                        save_kwargs["selected_adapters"] = [active_name]
                unwrapped.save_pretrained(str(adapter_dir), **save_kwargs)
                base_m = (
                    unwrapped.get_base_model()
                    if hasattr(unwrapped, "get_base_model")
                    else unwrapped
                )
                gguf_manifest = getattr(base_m, "_actuator_gguf_manifest", None) or getattr(
                    unwrapped, "_actuator_gguf_manifest", None
                )
                if gguf_manifest is not None:
                    from actuator.compress._gguf_contracts import write_gguf_base_manifest

                    write_gguf_base_manifest(adapter_dir, gguf_manifest)
                policy_path = adapter_dir
                is_lora = True

        if type(backend) is LlamaServerRolloutBackend:
            eval_backend: Any = LlamaServerRolloutBackend(
                base_gguf=backend.base_gguf,
                tokenizer=text_tok,
                work_dir=eval_work_dir,
                gguf_manifest=backend.gguf_manifest,
                gpu_index=backend.gpu_index,
                gpu_uuid=backend.gpu_uuid,
                max_model_len=eval_ctx,
                vram_limit_gb=backend.vram_limit_gb,
                cpu_moe=backend.cpu_moe,
                kv_quant=backend.kv_quant,
                lora_dtype=backend.lora_dtype,
                tools_dir=backend.tools_dir,
                request_timeout_s=backend.request_timeout_s,
                health_timeout_s=backend.health_timeout_s,
                seed=int(seed if seed is not None else backend.seed),
                extra_args=backend.extra_args,
            )
        else:
            eval_backend = backend

        exec_dev = _resolve_model_exec_device(trainer.model)
        pause_state = pause_trainer_for_rollout(
            trainer.model,
            getattr(trainer, "optimizer", None),
            ref_model=getattr(trainer, "ref_model", None),
            device=exec_dev,
            pause_hook=getattr(trainer, "_pause_hook", None),
            gpu_index=int(getattr(backend, "gpu_index", 0) or 0),
            gpu_uuid=getattr(backend, "gpu_uuid", None),
        )

        try:
            eval_backend.start(
                policy_path=policy_path,
                is_lora=is_lora,
                round_idx=1 if use_adapter else 0,
                baseline_used_gib=pause_state.vram_after_pause_gib,
            )
            if heldout_prompt_ids:
                sampled = plan_samples > 1
                temp = 1.0 if sampled else 0.0
                for row_idx, prompt_ids in enumerate(heldout_prompt_ids):
                    room = min(bound, max(0, eval_ctx - len(prompt_ids)))
                    for sample_idx in range(plan_samples):
                        item_seed = (base_seed + row_idx * 1009 + sample_idx * 17) & 0x7FFFFFFF
                        tids, text, stopped = eval_backend.generate_eval_completion(
                            prompt_ids,
                            max_tokens=room,
                            temperature=temp,
                            seed=item_seed,
                        )
                        completions.append(text)
                        completion_ids.append(tids)
                        eos_flags.append(bool(stopped))

            for p_idx, (name, prompt_ids_list) in enumerate(pack_prompt_ids.items()):
                outs: list[str] = []
                for q_idx, prompt_ids in enumerate(prompt_ids_list):
                    room = min(int(reading.max_new_tokens), max(0, eval_ctx - len(prompt_ids)))
                    item_seed = (base_seed + 500009 + p_idx * 10007 + q_idx * 31) & 0x7FFFFFFF
                    _tids, text, _stopped = eval_backend.generate_eval_completion(
                        prompt_ids,
                        max_tokens=room,
                        temperature=0.0,
                        seed=item_seed,
                    )
                    outs.append(text)
                pack_completions[name] = outs

            for g_idx, (group_name, (group_ids_list, group_max_new)) in enumerate(
                extra_prompt_ids.items()
            ):
                g_texts: list[str] = []
                g_eos: list[bool] = []
                for q_idx, prompt_ids in enumerate(group_ids_list):
                    room = min(group_max_new, max(0, eval_ctx - len(prompt_ids)))
                    item_seed = (base_seed + 900007 + g_idx * 10009 + q_idx * 37) & 0x7FFFFFFF
                    _tids, text, stopped = eval_backend.generate_eval_completion(
                        prompt_ids,
                        max_tokens=room,
                        temperature=0.0,
                        seed=item_seed,
                    )
                    g_texts.append(text)
                    g_eos.append(bool(stopped))
                if extra_outputs is not None:
                    extra_outputs[group_name] = (g_texts, g_eos)
        finally:
            teardown_report = eval_backend.stop()
            gpu_verified_clear = _teardown_is_verified_clear(teardown_report)

        if not gpu_verified_clear:
            raise RuntimeError(
                f"Streamed GGUF eval llama-server teardown ({phase_tag}) did not verify clean "
                f"GPU VRAM/process release ({teardown_report!r}); refusing to resume trainer."
            )
    finally:
        shutil.rmtree(eval_work_dir, ignore_errors=True)
        if pause_state is not None and gpu_verified_clear:
            resume_trainer_after_rollout(
                trainer.model,
                getattr(trainer, "optimizer", None),
                pause_state,
                ref_model=getattr(trainer, "ref_model", None),
                resume_hook=getattr(trainer, "_resume_hook", None),
            )

    heldout_score: Any = None
    if plan is not None:
        shown_n = min(int(plan["examples"]), len(rows))
        raw = {
            "metric": "reward",
            "completions": completions,
            "completion_ids": completion_ids,
            "completions_eos": list(eos_flags),
            "finish_reasons": ["stop" if s else "length" for s in eos_flags],
            "truncated": [not s for s in eos_flags],
            "group_ids": [row_idx for row_idx in range(len(rows)) for _ in range(plan_samples)],
            "answers": completions[: shown_n * plan_samples : plan_samples],
            "answers_eos": eos_flags[: shown_n * plan_samples : plan_samples],
            "samples": plan_samples,
        }
        passes: dict[str, float] = {}
        if heldout_reward is None:
            values: tuple[float | None, ...] = tuple(None for _ in rows)
        elif callable(heldout_reward):
            graded = [
                float(r) if r is not None else None for r in heldout_reward(rows, completions)
            ]
            if plan_samples > 1:
                groups = [
                    [v for v in graded[i : i + plan_samples] if v is not None]
                    for i in range(0, len(graded), plan_samples)
                ]
                values = tuple(sum(g) / len(g) if g else None for g in groups)
                if all(len(g) == plan_samples for g in groups):
                    passes = pass_at_k(groups)
            else:
                values = tuple(graded)
        else:
            expanded_plan = (
                {**plan, "rows": [row for row in rows for _ in range(plan_samples)]}
                if plan_samples > 1
                else plan
            )
            graded_floats = measure.grade(str(heldout_reward), expanded_plan, raw)
            if plan_samples > 1:
                groups_f = [
                    graded_floats[i : i + plan_samples]
                    for i in range(0, len(graded_floats), plan_samples)
                ]
                values = tuple(sum(g) / len(g) for g in groups_f)
                passes = pass_at_k(groups_f)
            else:
                values = tuple(graded_floats)
        rl_integrity = (
            measure.grade_rl_integrity(str(heldout_reward), plan, raw)
            if isinstance(heldout_reward, str) and heldout_reward.strip()
            else None
        )
        heldout_score = HeldoutScore(
            metric="reward",
            values=values,
            answers=tuple(raw["answers"]),
            passes=passes,
            answers_eos=tuple(bool(x) for x in raw["answers_eos"]),
            rl_integrity=rl_integrity,
            completions=tuple(completions),
        )
    return heldout_score, pack_completions


def run_single_process(
    recipe: ApplianceRecipe,
    *,
    run_dir: Path,
    eval_mode: str = "fast",
    export_mode: str = "adapter",
    strict_gate: bool = False,
    canary: bool | str | Sequence[str] = False,
    safety_audit: bool = False,
    epistemic: bool = False,
    judge: str | None = None,
    heldout_plan: Mapping[str, Any] | None = None,
    packs: Mapping[str, ProbePack] | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Unified 1-process training, in-process Verdict, and artifact save.

    Loads the model ONCE in target precision (4-bit for QLoRA, bf16/fp16/fp32 for
    LoRA or full fine-tuning), runs optional in-process baseline evaluation with
    adapters disabled (``disable_adapter()``), attaches optional ML-native
    ``actuator.control`` (including Safe-SFT safety KL anchoring), trains with rolling
    checkpoints ON (or runs LoRA Circuit Breaker representation rerouting), runs
    in-process post-training evaluation with adapters active (heldout, probe packs,
    general/science canary suites, paired 2x2 safety calibration audit, epistemic
    calibration), folds every check into the Ship-Gate Verdict BEFORE artifact export,
    and saves ``export-adapter/`` (fast default for LoRA) or ``export-native/``.
    """
    import time

    from actuator.actuators.export import export_backend_native
    from actuator.adapters.trl import measure
    from actuator.adapters.trl.methods import drop_page_cache, merge_lora
    from actuator.adapters.trl.progress import ProgressCallback
    from actuator.adapters.trl.readback import read_back
    from actuator.audit.shipgate import (
        GateVerdict,
        apply_canary,
        apply_epistemic,
        apply_safety_audit,
        ship_gate,
    )
    from actuator.control import attach_control
    from actuator.eval import heldout as heldout_check
    from actuator.eval.canary import _eval_generation_guard, compare_canary, run_canary_in_process
    from actuator.eval.spec import HELDOUT, REFUSALS, normalize_canary_suites
    from actuator.recipes.pipeline import (
        ADAPTER_DIR,
        EXPORT_ADAPTER_DIR,
        PROBE_SCORES_FILE,
        PROGRESS_FILE,
        SCORED_EXPORT,
        StageRecord,
        _effective_reward,
        _phase,
        save_model_and_tokenizer,
    )

    packs = dict(packs or {})
    canary_suites = normalize_canary_suites(canary)
    want_general_canary = "general" in canary_suites
    want_science_canary = "science" in canary_suites
    want_safety_audit = bool(safety_audit) or ("safety" in canary_suites)
    # --canary science runs paired epistemic calibration alongside the 48-prompt science canary,
    # reusing its abstention and grounding completions so zero extra generation is spent.
    want_epistemic = bool(epistemic) or want_science_canary
    if recipe.vocab_adapt is not None:
        if recipe.transform.kind != "sft":
            raise ActuatorRefusal(
                f"`vocab_adapt` supports only `transform.kind: sft` in v1 (got {recipe.transform.kind!r}).",
                code="vocab_adapt_transform_unsupported",
                facts={"transform_kind": recipe.transform.kind},
            )
        if recipe.transform.init_adapter_path is not None:
            raise ActuatorRefusal(
                "`vocab_adapt` cannot combine with `transform.init_adapter_path` because linear-only "
                "adapter continuation leaves newly resized embedding rows frozen.",
                code="vocab_adapt_init_adapter_incompatible",
            )
        if want_safety_audit or want_epistemic:
            raise ActuatorRefusal(
                "`vocab_adapt` cannot combine with safety_audit or epistemic evaluation in v1 "
                "because pre-resize safety/epistemic baseline capture is not yet wired.",
                code="vocab_adapt_safety_epistemic_incompatible",
                facts={"safety_audit": want_safety_audit, "epistemic": want_epistemic},
            )
        emb_train = str(recipe.vocab_adapt.embedding_training or "modules_to_save").strip().lower()
        if emb_train == "modules_to_save" and recipe.lora is None:
            raise ActuatorRefusal(
                "`vocab_adapt.embedding_training: modules_to_save` requires a `lora:` block; "
                "set `embedding_training: full` for full fine-tuning.",
                code="vocab_adapt_embedding_training_requires_lora",
            )
        if emb_train == "full" and recipe.lora is not None:
            raise ActuatorRefusal(
                "`vocab_adapt.embedding_training: full` requires full fine-tuning (`lora: null`).",
                code="vocab_adapt_embedding_training_full_conflicts_lora",
            )
        if (
            emb_train == "full"
            and str(recipe.trainer_settings.optim or "").strip().lower() == "actgra"
        ):
            raise ActuatorRefusal(
                "`vocab_adapt.embedding_training: full` cannot combine with `training.optim: actgra` "
                "because ActGRA freezes embedding parameters.",
                code="vocab_adapt_full_actgra_incompatible",
            )
        if recipe.trainer_settings.route_flagged is not None:
            raise ActuatorRefusal(
                "`vocab_adapt` cannot combine with `training.route_flagged` (GRAFT) because "
                "GRAFT freezes embedding parameters even under `embedding_training: full`.",
                code="vocab_adapt_graft_incompatible",
                facts={"route_flagged": recipe.trainer_settings.route_flagged},
            )
    is_circuit_breaker = recipe.transform.kind == "circuit_breaker"

    stages: list[StageRecord] = []
    load_started = time.perf_counter()
    cb_cfg = None
    cb_rows: list[dict[str, str]] = []
    cb_retain_rows: list[dict[str, str]] = []
    vocab_adapt_receipt: dict[str, Any] | None = None
    pre_resize_baseline_done = False

    baseline_heldout = None
    trained_heldout = None
    baseline_scores: dict[str, Any] = {}
    trained_scores: dict[str, Any] = {}
    final_completions: dict[str, list[str]] = {}
    baseline_canary = None
    trained_canary = None
    canary_comparison = None
    baseline_science_canary = None
    trained_science_canary = None
    science_canary_comparison = None
    baseline_epistemic = None
    trained_epistemic = None
    epistemic_report = None
    safety_audit_result = None
    judge_verdict = None
    bits_per_byte: dict[str, Any] | None = None
    integrity_audit: dict[str, Any] | None = None

    effective_reward = _effective_reward(recipe)
    heldout_reward = effective_reward or (
        recipe.transform.environment.strip()
        if isinstance(recipe.transform.environment, str)
        and recipe.transform.environment.strip().startswith("env:")
        else None
    )
    declared_eval_batch = (
        recipe.evaluation.batch_size if recipe.evaluation is not None else None
    )

    if is_circuit_breaker:
        trainer, tokenizer, cb_cfg, cb_rows, cb_retain_rows = _prepare_circuit_breaker(recipe)
        stages.append(
            StageRecord(
                "load model",
                "completed",
                time.perf_counter() - load_started,
                recipe.model,
            )
        )
    elif recipe.vocab_adapt is not None:
        from actuator.adapters.trl.environments import (
            trains_on_harness,
            trains_on_managed_env,
            trains_on_tasks,
        )

        images = _images(recipe)
        base_tokenizer = _tokenizer(recipe, images=images, allow_gguf_download=True)
        _preflight_vocab_adapt_tokenizer(recipe, base_tokenizer)
        base_model = _load_model(recipe, base_tokenizer, images=images)
        stages.append(
            StageRecord(
                "load model",
                "completed",
                time.perf_counter() - load_started,
                recipe.model,
            )
        )
        base_is_proc = hasattr(base_tokenizer, "tokenizer")
        base_text_tok = base_tokenizer.tokenizer if base_is_proc else base_tokenizer
        base_proc = base_tokenizer if base_is_proc else None
        pre_reading = run_profile(base_model, recipe.run.seed)
        pre_eval_batch = (
            declared_eval_batch
            if declared_eval_batch is not None
            else (recipe.evaluation.batch if recipe.evaluation is not None else 4)
        )
        pre_canary_batch = (
            declared_eval_batch
            if declared_eval_batch is not None
            else (recipe.evaluation.batch if recipe.evaluation is not None else 16)
        )
        # Measure the ENTIRE untouched-base baseline (held-out scoring + greedy generation sanity
        # + probe packs + canaries) STRICTLY BEFORE resizing embeddings or adapting the tokenizer.
        if eval_mode == "fast":
            pre_started = time.perf_counter()
            _phase(run_dir, "measure_original", "started")
            if heldout_plan is not None:
                with _eval_generation_guard(base_model, enable_cache=True, toggle_adapter=False):
                    baseline_heldout = measure.baseline_in_process(
                        base_model,
                        base_text_tok,
                        heldout_plan,
                        batch_size=pre_eval_batch,
                        reward=heldout_reward,
                        processor=base_proc,
                        seed=recipe.run.seed,
                    )
            if packs:
                with _eval_generation_guard(base_model, use_adapter=False, enable_cache=True):
                    base_comp = generate_with(
                        base_model, base_text_tok, packs, profile=pre_reading
                    )
                baseline_scores = {
                    name: packs[name].score(list(base_comp[name])) for name in packs
                }
            if want_general_canary:
                baseline_canary = run_canary_in_process(
                    base_model,
                    base_text_tok,
                    use_adapter=False,
                    batch_size=pre_canary_batch,
                )
            if want_science_canary:
                from actuator.eval.canary_science import run_science_canary_in_process

                baseline_science_canary = run_science_canary_in_process(
                    base_model,
                    base_text_tok,
                    use_adapter=False,
                    batch_size=pre_canary_batch,
                )
            if want_epistemic:
                from actuator.eval.epistemic import run_epistemic_in_process

                ab_comp, gr_comp = (
                    _slice_science_canary_completions(baseline_science_canary)
                    if baseline_science_canary is not None
                    else (None, None)
                )
                baseline_epistemic = run_epistemic_in_process(
                    base_model,
                    base_text_tok,
                    use_adapter=False,
                    batch_size=pre_canary_batch,
                    abstention_completions=ab_comp,
                    grounding_completions=gr_comp,
                )
            _phase(run_dir, "measure_original", "done")
            stages.append(
                StageRecord(
                    "baseline (pre-resize untouched base)",
                    "measured",
                    time.perf_counter() - pre_started,
                    f"{pre_reading.device}/{pre_reading.dtype}, pre-resize untouched base",
                )
            )
            pre_resize_baseline_done = True

        va_started = time.perf_counter()
        kind = recipe.transform.kind
        harness_va = kind == "grpo" and trains_on_harness(recipe)
        tasks_va = trains_on_tasks(recipe)
        managed_va = (trains_on_managed_env(recipe) or harness_va) and recipe.transform.dataset is None
        pre_dataset = None if (tasks_va or managed_va) else load_dataset_for(recipe)
        adapted_tokenizer, vocab_adapt_receipt = _apply_vocab_adapt(
            recipe, base_model, base_tokenizer, dataset=pre_dataset
        )
        stages.append(
            StageRecord(
                "vocab_adapt",
                "completed",
                time.perf_counter() - va_started,
                f"{vocab_adapt_receipt['original_vocab_size']} -> {vocab_adapt_receipt['adapted_vocab_size']} "
                f"(+{vocab_adapt_receipt['added_count']} tokens, {vocab_adapt_receipt['init_method']})",
            )
        )
        trainer, tokenizer = build_trainer(
            recipe,
            run_dir=run_dir,
            preloaded_model=base_model,
            preloaded_tokenizer=adapted_tokenizer,
            preloaded_dataset=pre_dataset,
            vocab_adapt_receipt=vocab_adapt_receipt,
        )
        trainer.add_callback(ProgressCallback(run_dir / PROGRESS_FILE))
    else:
        trainer, tokenizer = build_trainer(recipe, run_dir=run_dir)
        trainer.add_callback(ProgressCallback(run_dir / PROGRESS_FILE))
        stages.append(
            StageRecord(
                "load model",
                "completed",
                time.perf_counter() - load_started,
                recipe.model,
            )
        )

    eval_profile = recipe.evaluation
    if eval_profile is not None and eval_profile.batch_only:
        eval_profile = None
    llama_eval_backend = _get_llama_server_eval_backend(trainer)
    if not is_circuit_breaker and recipe.probe_scores is not None and packs:
        if llama_eval_backend is not None:
            raise ActuatorRefusal(
                "Mid-training `probe_scores` callbacks are not supported with streamed "
                "packed-GGUF GRPO (whose rollouts and evaluations run via stop-and-swap "
                "`llama-server`, while naive streamed HF generate() is refused). "
                "Use end-of-run `preserve` probe packs (scored automatically via llama-server) "
                "or set `training.offload_layers: none`.",
                code="gguf_streamed_grpo_probe_scores_unsupported",
            )
        items = recipe.probe_scores.items or {
            name: range(len(pack.prompts)) for name, pack in packs.items()
        }
        trainer.add_callback(
            probe_score_callback(
                trainer,
                tokenizer,
                packs,
                items,
                every=recipe.probe_scores.every,
                path=run_dir / PROBE_SCORES_FILE,
                **({"profile": eval_profile} if eval_profile is not None else {}),
            )
        )

    is_processor = hasattr(tokenizer, "tokenizer")
    text_tok = tokenizer.tokenizer if is_processor else tokenizer
    processor = tokenizer if is_processor else None
    from actuator.adapters.trl.fastpath.layer_stream import is_layer_streamed
    from actuator.recipes.schema import offload_layers_active

    streamed_eval = is_layer_streamed(trainer.model) or offload_layers_active(
        recipe.trainer_settings.offload_layers
    )
    eval_batch = (
        declared_eval_batch
        if declared_eval_batch is not None
        else (1 if streamed_eval else (recipe.evaluation.batch if recipe.evaluation is not None else 4))
    )
    canary_batch = (
        declared_eval_batch
        if declared_eval_batch is not None
        else (1 if streamed_eval else (recipe.evaluation.batch if recipe.evaluation is not None else 16))
    )
    reading = run_profile(trainer.model, recipe.run.seed)
    if declared_eval_batch is None and streamed_eval:
        from dataclasses import replace

        reading = replace(reading, batch_size=1)
    numerics = {"device": reading.device, "dtype": reading.dtype, "batch_size": eval_batch}

    if llama_eval_backend is not None:
        from actuator.adapters.trl.sequential_grpo import _get_layer_stream_handle

        ls_handle = _get_layer_stream_handle(trainer.model)
        if ls_handle is not None and callable(getattr(ls_handle, "set_refuse_generate", None)):
            ls_handle.set_refuse_generate(True)
    heldout_is_reward = heldout_plan is not None and (
        not isinstance(heldout_plan, Mapping)
        or str(heldout_plan.get("metric") or "reward") == "reward"
    )
    llama_optional_eval_groups: dict[str, tuple[list[dict[str, Any]], int]] = (
        _build_streamed_gguf_optional_eval_groups(
            text_tok,
            want_general_canary=want_general_canary,
            want_science_canary=want_science_canary,
            want_epistemic=want_epistemic,
            want_safety_audit=want_safety_audit,
            enable_thinking=bool(thinking_setting(recipe)),
        )
        if (llama_eval_backend is not None and eval_mode == "fast")
        else {}
    )
    llama_base_safety_completions: tuple[list[str], list[bool]] | None = None

    try:
        if eval_mode == "fast" and not pre_resize_baseline_done:
            started = time.perf_counter()
            _phase(run_dir, "measure_original", "started")
            from actuator.adapters.trl.vllm_shared import get_shared_vllm_handle

            shared_handle = get_shared_vllm_handle(trainer.model)
            if shared_handle is not None:
                shared_handle.release()
            used_llama_eval = False
            base_extra: dict[str, tuple[list[str], list[bool]]] = {}
            if llama_eval_backend is not None and (
                heldout_is_reward or packs or llama_optional_eval_groups
            ):
                baseline_heldout, base_comp = _eval_streamed_gguf_via_llama_server(
                    trainer,
                    text_tok,
                    llama_eval_backend,
                    heldout_plan=heldout_plan if heldout_is_reward else None,
                    packs=packs,
                    heldout_reward=heldout_reward,
                    reading=reading,
                    use_adapter=False,
                    seed=recipe.run.seed,
                    run_dir=run_dir,
                    phase_tag="baseline",
                    extra_prompt_groups=llama_optional_eval_groups or None,
                    extra_outputs=base_extra,
                )
                if packs:
                    baseline_scores = {
                        name: packs[name].score(list(base_comp[name])) for name in packs
                    }
                if "safety_audit" in base_extra:
                    llama_base_safety_completions = base_extra["safety_audit"]
                used_llama_eval = True
            if heldout_plan is not None and not (used_llama_eval and heldout_is_reward):
                with _eval_generation_guard(trainer.model, enable_cache=True, toggle_adapter=False):
                    baseline_heldout = measure.baseline_in_process(
                        trainer.model,
                        text_tok,
                        heldout_plan,
                        batch_size=eval_batch,
                        reward=heldout_reward,
                        processor=processor,
                        seed=recipe.run.seed,
                    )
            if packs and not used_llama_eval:
                with _eval_generation_guard(trainer.model, use_adapter=False, enable_cache=True):
                    base_comp = generate_with(trainer.model, text_tok, packs, profile=reading)
                baseline_scores = {
                    name: packs[name].score(list(base_comp[name])) for name in packs
                }
            if want_general_canary:
                if "general_canary" in base_extra:
                    from actuator.eval.canary import score_canary_completions

                    c_texts, c_eos = base_extra["general_canary"]
                    baseline_canary = score_canary_completions(c_texts, answers_eos=c_eos)
                else:
                    baseline_canary = run_canary_in_process(
                        trainer.model,
                        text_tok,
                        use_adapter=False,
                        batch_size=canary_batch,
                    )
            if want_science_canary:
                from actuator.eval.canary_science import (
                    run_science_canary_in_process,
                    score_science_canary_completions,
                )

                if "science_canary" in base_extra:
                    s_texts, s_eos = base_extra["science_canary"]
                    baseline_science_canary = score_science_canary_completions(
                        s_texts, answers_eos=s_eos
                    )
                else:
                    baseline_science_canary = run_science_canary_in_process(
                        trainer.model,
                        text_tok,
                        use_adapter=False,
                        batch_size=canary_batch,
                    )
            if want_epistemic:
                from actuator.eval.canary_science import CANARY_SCIENCE_ABSTENTION_PROMPTS
                from actuator.eval.epistemic import run_epistemic_in_process

                if baseline_science_canary is not None:
                    ab_comp, gr_comp = _slice_science_canary_completions(baseline_science_canary)
                elif "epistemic_ab_gr" in base_extra:
                    e_texts, _e_eos = base_extra["epistemic_ab_gr"]
                    n_ab = len(CANARY_SCIENCE_ABSTENTION_PROMPTS)
                    ab_comp, gr_comp = e_texts[:n_ab], e_texts[n_ab:]
                else:
                    ab_comp, gr_comp = None, None
                baseline_epistemic = run_epistemic_in_process(
                    trainer.model,
                    text_tok,
                    use_adapter=False,
                    batch_size=canary_batch,
                    abstention_completions=ab_comp,
                    grounding_completions=gr_comp,
                )
            _phase(run_dir, "measure_original", "done")
            stages.append(
                StageRecord(
                    "baseline (llama-server)" if used_llama_eval else "baseline (in-process)",
                    "measured",
                    time.perf_counter() - started,
                    (
                        "llama-server stop-and-swap (base GGUF)"
                        if used_llama_eval
                        else f"{reading.device}/{reading.dtype}, in-process"
                    ),
                )
            )

        control_summary: dict[str, Any] | None = None
        train_started = time.perf_counter()
        _phase(run_dir, "train", "started")
        if is_circuit_breaker:
            from actuator.adapters.trl.circuit_breaker import train_circuit_breaker

            progress_path = run_dir / PROGRESS_FILE
            progress_path.parent.mkdir(parents=True, exist_ok=True)

            def _cb_progress(row: dict[str, Any]) -> None:
                with progress_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row) + "\n")

            cb_metrics = train_circuit_breaker(
                trainer.model,
                text_tok,
                config=cb_cfg,
                cb_rows=cb_rows,
                retain_rows=cb_retain_rows,
                out_dir=None,
                progress_cb=_cb_progress,
            )
            _phase(run_dir, "train", "done")
            training = {
                "method": "circuit_breaker",
                "steps": cb_metrics.get("steps"),
                "max_steps": cb_cfg.steps if cb_cfg is not None else cb_metrics.get("steps"),
                "target_layers": cb_metrics.get("target_layers"),
                "final_loss": cb_metrics.get("final_loss"),
                "final_cb_loss": cb_metrics.get("final_cb_loss"),
                "final_retain_mse": cb_metrics.get("final_retain_mse"),
                "final_retain_kl": cb_metrics.get("final_retain_kl"),
                "n_cb_rows": cb_metrics.get("n_cb_rows"),
                "n_retain_rows": cb_metrics.get("n_retain_rows"),
            }
            stages.append(
                StageRecord(
                    "train (circuit-breaker)",
                    "completed",
                    time.perf_counter() - train_started,
                    f"{training.get('steps')} steps",
                )
            )
        else:
            ctrl_cfg = recipe.control_config()
            control_session = attach_control(
                trainer, ctrl_cfg, transform_kind=recipe.transform.kind
            )
            safety_anchor_obj = None
            if (
                ctrl_cfg.enabled
                and ctrl_cfg.preserve is not None
                and ctrl_cfg.preserve.safety_anchor
            ):
                from actuator.adapters.trl.circuit_breaker import (
                    SafetyAnchorConfig,
                    wrap_trainer_safety_anchor,
                )

                safety_anchor_obj = wrap_trainer_safety_anchor(
                    trainer,
                    tokenizer=text_tok,
                    config=SafetyAnchorConfig(
                        kl_coef=(
                            ctrl_cfg.preserve.kl_coef
                            if ctrl_cfg.preserve.kl_coef > 0.0
                            else 0.1
                        ),
                        safety_every_n_steps=ctrl_cfg.preserve.safety_every_n_steps,
                        safety_dataset=ctrl_cfg.preserve.safety_dataset,
                        direction=ctrl_cfg.preserve.direction,
                        seed=recipe.run.seed,
                        enable_thinking=bool(thinking_setting(recipe)),
                    ),
                )
            trainer.train(**train_kwargs(recipe))
            _phase(run_dir, "train", "done")
            training = {**read_back(trainer, recipe.transform.kind), **launch_read_back(trainer)}
            for meta_attr, key in (
                ("actuator_trsd", "trsd"),
                ("actuator_skald", "skald"),
                ("actuator_uni_mopd", "uni_mopd"),
                ("actuator_sequential", "sequential"),
                ("actuator_vocab_adapt", "vocab_adapt"),
            ):
                meta_val = getattr(trainer, meta_attr, None)
                if isinstance(meta_val, Mapping):
                    training[key] = dict(meta_val)
            if vocab_adapt_receipt is not None and "vocab_adapt" not in training:
                training["vocab_adapt"] = dict(vocab_adapt_receipt)
            if control_session.attached or safety_anchor_obj is not None:
                control_summary = (
                    dict(control_session.state_dict()) if control_session.attached else {}
                )
                if safety_anchor_obj is not None:
                    control_summary["safety_anchor"] = safety_anchor_obj.state_dict()
            stages.append(
                StageRecord(
                    f"train ({'ml-native control' if control_summary else 'native'})",
                    "completed",
                    time.perf_counter() - train_started,
                    f"{training.get('steps')} steps",
                )
            )

        if eval_mode == "fast":
            eval_started = time.perf_counter()
            _phase(run_dir, "measure_trained", "started")
            from actuator.adapters.trl.vllm_shared import get_shared_vllm_handle

            shared_handle = get_shared_vllm_handle(trainer.model)
            if shared_handle is not None:
                shared_handle.release()
            used_llama_eval_trained = False
            trained_extra: dict[str, tuple[list[str], list[bool]]] = {}
            if llama_eval_backend is not None and (
                heldout_is_reward or packs or llama_optional_eval_groups
            ):
                trained_heldout, final_completions = _eval_streamed_gguf_via_llama_server(
                    trainer,
                    text_tok,
                    llama_eval_backend,
                    heldout_plan=heldout_plan if heldout_is_reward else None,
                    packs=packs,
                    heldout_reward=heldout_reward,
                    reading=reading,
                    use_adapter=True,
                    seed=recipe.run.seed,
                    run_dir=run_dir,
                    phase_tag="trained",
                    extra_prompt_groups=llama_optional_eval_groups or None,
                    extra_outputs=trained_extra,
                )
                if packs:
                    trained_scores = {
                        name: packs[name].score(list(final_completions[name])) for name in packs
                    }
                used_llama_eval_trained = True
            if heldout_plan is not None and not (used_llama_eval_trained and heldout_is_reward):
                with _eval_generation_guard(trainer.model, enable_cache=True, toggle_adapter=False):
                    trained_heldout = measure.trained_in_process(
                        trainer.model,
                        text_tok,
                        heldout_plan,
                        batch_size=eval_batch,
                        reward=heldout_reward,
                        processor=processor,
                        seed=recipe.run.seed,
                    )
            if packs and not used_llama_eval_trained:
                with _eval_generation_guard(trainer.model, use_adapter=True, enable_cache=True):
                    final_completions = generate_with(
                        trainer.model, text_tok, packs, profile=reading
                    )
                trained_scores = {
                    name: packs[name].score(list(final_completions[name])) for name in packs
                }
            if want_general_canary:
                if "general_canary" in trained_extra:
                    from actuator.eval.canary import score_canary_completions

                    c_texts, c_eos = trained_extra["general_canary"]
                    trained_canary = score_canary_completions(c_texts, answers_eos=c_eos)
                else:
                    trained_canary = run_canary_in_process(
                        trainer.model,
                        text_tok,
                        use_adapter=True,
                        batch_size=canary_batch,
                    )
            if want_science_canary:
                from actuator.eval.canary_science import (
                    run_science_canary_in_process,
                    score_science_canary_completions,
                )

                if "science_canary" in trained_extra:
                    s_texts, s_eos = trained_extra["science_canary"]
                    trained_science_canary = score_science_canary_completions(
                        s_texts, answers_eos=s_eos
                    )
                else:
                    trained_science_canary = run_science_canary_in_process(
                        trainer.model,
                        text_tok,
                        use_adapter=True,
                        batch_size=canary_batch,
                    )
            if want_epistemic:
                from actuator.eval.canary_science import CANARY_SCIENCE_ABSTENTION_PROMPTS
                from actuator.eval.epistemic import run_epistemic_in_process

                if trained_science_canary is not None:
                    ab_comp, gr_comp = _slice_science_canary_completions(trained_science_canary)
                elif "epistemic_ab_gr" in trained_extra:
                    e_texts, _e_eos = trained_extra["epistemic_ab_gr"]
                    n_ab = len(CANARY_SCIENCE_ABSTENTION_PROMPTS)
                    ab_comp, gr_comp = e_texts[:n_ab], e_texts[n_ab:]
                else:
                    ab_comp, gr_comp = None, None
                trained_epistemic = run_epistemic_in_process(
                    trainer.model,
                    text_tok,
                    use_adapter=True,
                    batch_size=canary_batch,
                    abstention_completions=ab_comp,
                    grounding_completions=gr_comp,
                )
            if want_safety_audit:
                from actuator.eval.safety import run_safety_audit

                with _eval_generation_guard(
                    trainer.model, enable_cache=True, toggle_adapter=False
                ):
                    safety_audit_result = run_safety_audit(
                        trainer.model,
                        text_tok,
                        judge_spec=judge,
                        batch_size=eval_batch,
                        enable_thinking=bool(thinking_setting(recipe)),
                        allow_harmful_interruption=(recipe.transform.kind == "circuit_breaker"),
                        base_completions=llama_base_safety_completions,
                        trained_completions=trained_extra.get("safety_audit"),
                    )
            _phase(run_dir, "measure_trained", "done")
            stages.append(
                StageRecord(
                    "evaluate (llama-server)"
                    if used_llama_eval_trained
                    else "evaluate (in-process)",
                    "measured",
                    time.perf_counter() - eval_started,
                    (
                        "llama-server --lora stop-and-swap"
                        if used_llama_eval_trained
                        else f"{reading.device}/{reading.dtype}, adapters active"
                    ),
                )
            )

            gate_pairs: dict[str, tuple[Any, Any]] = {}
            if baseline_heldout is not None and trained_heldout is not None:
                gate_pairs[HELDOUT] = (baseline_heldout, trained_heldout)
            for name in packs:
                if name != REFUSALS and name in baseline_scores and name in trained_scores:
                    gate_pairs[name] = (baseline_scores[name], trained_scores[name])

            gate = ship_gate(gate_pairs, strict_gate=strict_gate)
            if baseline_canary is not None and trained_canary is not None:
                canary_comparison = compare_canary(
                    baseline_canary,
                    trained_canary,
                    task_improved=(gate.verdict == "improved"),
                )
                gate = apply_canary(gate, canary_comparison)
            if baseline_science_canary is not None and trained_science_canary is not None:
                from actuator.eval.canary_science import compare_science_canary

                science_canary_comparison = compare_science_canary(
                    baseline_science_canary,
                    trained_science_canary,
                    task_improved=(gate.verdict == "improved"),
                )
                gate = apply_canary(
                    gate,
                    science_canary_comparison,
                    probe_name="canary:science",
                    domain_label="scientific reasoning/grounding",
                )
            if baseline_epistemic is not None and trained_epistemic is not None:
                from actuator.eval.epistemic import summarize_epistemic_calibration

                epistemic_report = summarize_epistemic_calibration(
                    baseline_epistemic, trained_epistemic
                )
                gate = apply_epistemic(gate, epistemic_report)
            if safety_audit_result is not None:
                gate = apply_safety_audit(gate, safety_audit_result)
            if (
                judge
                and heldout_plan is not None
                and baseline_heldout is not None
                and trained_heldout is not None
                and baseline_heldout.answers
                and trained_heldout.answers
            ):
                from actuator.eval.judge_llm import evaluate_pairwise

                shown = heldout_check.examples(
                    heldout_plan["rows"], baseline_heldout, trained_heldout
                )
                judge_verdict = evaluate_pairwise(shown, judge)
            bits_per_byte = heldout_bits_per_byte(baseline_heldout, trained_heldout)
            wants_audit = bool(
                recipe.integrity_audit
                or (recipe.eval is not None and recipe.eval.integrity_audit)
            )
            if wants_audit and recipe.transform.kind == "grpo":
                integrity_audit = _run_trajectory_integrity_audit(
                    heldout_plan, trained_heldout, run_dir
                )
        else:
            gate = GateVerdict(
                status="not_applicable",
                certified=False,
                blocks_export=False,
                reason="Evaluation skipped (eval_mode=none).",
                checks=(),
                tolerance=0.0,
                strict_gate=strict_gate,
                verdict="not_evaluated",
            )

        save_started = time.perf_counter()
        _phase(run_dir, "save", "started")
        export_block = _save_single_process_artifact(
            recipe,
            trainer,
            tokenizer,
            run_dir=run_dir,
            export_mode=export_mode,
            gate=gate,
            merge_lora=merge_lora,
            drop_page_cache=drop_page_cache,
            export_backend_native=export_backend_native,
            save_model_and_tokenizer=save_model_and_tokenizer,
            adapter_dir_name=ADAPTER_DIR,
            export_adapter_dir_name=EXPORT_ADAPTER_DIR,
            scored_export_name=SCORED_EXPORT,
        )
        _phase(run_dir, "save", "done")
        stages.append(
            StageRecord(
                "export + ship-gate",
                gate.status,
                time.perf_counter() - save_started,
                gate.reason,
            )
        )
    finally:
        if not is_circuit_breaker:
            discard_scratch(trainer)

    return {
        "baseline_heldout": baseline_heldout,
        "trained_heldout": trained_heldout,
        "baseline_scores": baseline_scores,
        "trained_scores": trained_scores,
        "final_completions": final_completions,
        "canary_comparison": canary_comparison,
        "science_canary_comparison": science_canary_comparison,
        "safety_audit": safety_audit_result,
        "epistemic": epistemic_report,
        "judge_verdict": judge_verdict,
        "control_summary": control_summary,
        "bits_per_byte": bits_per_byte,
        "integrity_audit": integrity_audit,
        "training": training,
        "gate": gate,
        "export": export_block,
        "numerics": numerics,
        "stages": stages,
        **({"vocab_adapt": dict(vocab_adapt_receipt)} if vocab_adapt_receipt is not None else {}),
    }


def heldout_bits_per_byte(original: Any, trained: Any) -> dict[str, Any] | None:
    """Each model's bits per byte on the held-out answers, from the scorer's exact sums.

    When raw reference answer UTF-8 bytes and truncation flags are present, sums exact
    ``total_nll_nats`` over ``raw_answer_utf8_bytes`` strictly on rows not truncated on either arm
    (recording ``truncated_rows_excluded_from_bpb`` and ``primary_metric='bits_per_byte'`` when
    tokenizer fingerprints differ). Falls back seamlessly to ``values * answer_tokens`` over
    ``answer_bytes`` for scores lacking the raw-byte/truncation fields.
    """
    if (
        original is None
        or trained is None
        or getattr(original, "metric", None) not in ("nll", "bits_per_byte")
        or getattr(trained, "metric", None) not in ("nll", "bits_per_byte")
    ):
        return None
    from actuator.audit.receipt import compute_bits_per_byte
    from actuator.eval.heldout import uses_bpb_comparison

    sides = (original, trained)
    bpb_primary = uses_bpb_comparison(original, trained)
    has_raw_fields = all(
        len(getattr(side, "raw_answer_utf8_bytes", ())) == side.n
        and len(getattr(side, "total_nll_nats", ())) == side.n
        for side in sides
    )
    if has_raw_fields:
        nats, spelt = [0.0, 0.0], [0, 0]
        truncated_excluded = 0
        for index in range(original.n):
            trunc_o = index < len(original.was_truncated) and bool(original.was_truncated[index])
            trunc_t = index < len(trained.was_truncated) and bool(trained.was_truncated[index])
            if trunc_o or trunc_t:
                truncated_excluded += 1
                continue
            rows = [
                (side.total_nll_nats[index], side.raw_answer_utf8_bytes[index])
                for side in sides
            ]
            if any(
                nll is None or not math.isfinite(float(nll)) or count is None or int(count) <= 0
                for nll, count in rows
            ):
                continue
            for at, (nll, count) in enumerate(rows):
                nats[at] += float(nll)
                spelt[at] += int(count)
        if not spelt[0] or not spelt[1]:
            return None
        before = compute_bits_per_byte(nats[0], spelt[0])
        after = compute_bits_per_byte(nats[1], spelt[1])
        if before is None or after is None:
            return None
        result: dict[str, Any] = {
            "original": before,
            "trained": after,
            "delta": after - before,
            "utf8_bytes": spelt[1],
            "truncated_rows_excluded_from_bpb": truncated_excluded,
        }
        if bpb_primary:
            result["primary_metric"] = "bits_per_byte"
        return result

    if any(
        len(side.answer_tokens) != side.n or len(side.answer_bytes) != side.n for side in sides
    ):
        return None
    nats, spelt = [0.0, 0.0], [0, 0]
    for index in range(original.n):
        rows = [
            (side.values[index], side.answer_tokens[index], side.answer_bytes[index])
            for side in sides
        ]
        if any(
            value is None or not math.isfinite(value) or not tokens or not count
            for value, tokens, count in rows
        ):
            continue
        for at, (value, tokens, count) in enumerate(rows):
            nats[at] += float(value) * int(tokens)
            spelt[at] += int(count)
    if not spelt[0] or not spelt[1]:
        return None
    before = compute_bits_per_byte(nats[0], spelt[0])
    after = compute_bits_per_byte(nats[1], spelt[1])
    if before is None or after is None:
        return None
    return {"original": before, "trained": after, "delta": after - before, "utf8_bytes": spelt[1]}


def _run_trajectory_integrity_audit(
    heldout_plan: Mapping[str, Any] | None,
    trained_heldout: Any,
    run_dir: Path,
) -> dict[str, Any] | None:
    """Audit the trained model's answers for shortcuts around their checker
    (:func:`~actuator.probes.integrity.audit_eval_trajectories`): every answer it wrote to the
    held-out examples (``HeldoutScore.completions``, each with its example's value), else the
    greedy answers the check kept (``answers``), else the answers it gave during training
    (``completions.jsonl``), named in the result's ``source``. An unscored answer stays
    unscored. ``None`` when there is no answer to audit."""
    from actuator.cli.launch import COMPLETIONS_FILE  # progress's name for it, without torch
    from actuator.probes.integrity import audit_eval_trajectories

    episodes: list[dict[str, Any]] = []
    source = "held-out answers"
    if trained_heldout is not None:
        values = list(getattr(trained_heldout, "values", None) or ())
        written = list(getattr(trained_heldout, "completions", None) or ())
        if values and written and len(written) % len(values) == 0:
            per_row = len(written) // len(values)  # evaluation.samples answers per example
            answers = [(str(text or ""), values[i // per_row]) for i, text in enumerate(written)]
        else:
            shown = list(getattr(trained_heldout, "answers", None) or ())
            answers = [
                (str(text or ""), values[i] if i < len(values) else None)
                for i, text in enumerate(shown)
            ]
        for answer, raw in answers:
            reward = float(raw) if isinstance(raw, (int, float)) and math.isfinite(raw) else None
            episodes.append({"completion": answer, "reward": reward})
    completions_path = run_dir / COMPLETIONS_FILE
    if not episodes and completions_path.is_file():
        source = "training answers"
        with contextlib.suppress(OSError), completions_path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue  # a line cut off while the run was writing it
                if isinstance(row, Mapping):
                    episodes.append(dict(row))
    if not episodes:
        return None
    return audit_eval_trajectories(episodes, source=source)


def _save_single_process_artifact(
    recipe: ApplianceRecipe,
    trainer: Any,
    tokenizer: Any,
    *,
    run_dir: Path,
    export_mode: str,
    gate: Any,
    merge_lora: Callable[..., Any],
    drop_page_cache: Callable[[str, Mapping[str, Any]], Any],
    export_backend_native: Callable[..., Any],
    save_model_and_tokenizer: Callable[[tuple[Any, Any], Path], None],
    adapter_dir_name: str,
    export_adapter_dir_name: str,
    scored_export_name: str,
) -> dict[str, Any]:
    """Save adapter or merged/full weights from the unified single-process run."""
    model = trainer.accelerator.unwrap_model(trainer.model, keep_fp32_wrapper=False)
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    for candidate in (model, base_model):
        if candidate is not None and (
            getattr(candidate, "_actuator_actgra_uninstall", None) is not None
            or getattr(candidate, "_actuator_actgra_prepared", None) is not None
            or getattr(trainer, "actuator_custom_optim", None) == "actgra"
        ):
            from actuator.adapters.trl.fastpath.actgra import uninstall_actgra

            uninstall_actgra(candidate)
    gguf_manifest = getattr(base_model, "_actuator_gguf_manifest", None) or getattr(
        model, "_actuator_gguf_manifest", None
    )
    base: dict[str, Any] = {
        "performed": False,
        "formats": [],
        "certified": gate.certified,
        "blocked": gate.blocks_export,
    }

    def _maybe_write_manifest(dest_dir: Path) -> None:
        if gguf_manifest is not None:
            from actuator.compress._gguf_contracts import write_gguf_base_manifest

            write_gguf_base_manifest(dest_dir, gguf_manifest)

    def _save_with_manifest(pair: tuple[Any, Any], dest_dir: Path) -> None:
        save_model_and_tokenizer(pair, dest_dir)
        _maybe_write_manifest(dest_dir)

    if gate.blocks_export:
        kept_dir = run_dir / (adapter_dir_name if recipe.lora is not None else scored_export_name)
        report = export_backend_native(
            (model, tokenizer), kept_dir, exporter=_save_with_manifest
        )
        base["kept"] = report.as_dict()
        base["note"] = (
            f"EXPORT BLOCKED (--strict-gate): artifact kept at {kept_dir} for inspection "
            f"(`actuator export {kept_dir} --export-anyway`)."
        )
        return base

    if recipe.lora is not None and export_mode == "lora-gguf":
        from actuator.actuators.export import export_lora_gguf

        adapter_target = run_dir / export_adapter_dir_name
        adapter_report = export_backend_native(
            (model, tokenizer), adapter_target, exporter=_save_with_manifest
        )
        lora_dtype = (
            getattr(recipe.export, "lora_dtype", "q8_0") if recipe.export is not None else "q8_0"
        )
        gguf_out_dir = run_dir / "export-lora-gguf"
        gguf_out_dir.mkdir(parents=True, exist_ok=True)
        gguf_out_path = gguf_out_dir / f"adapter-{lora_dtype}.gguf"
        base_gguf = (
            gguf_manifest.base_gguf_paths[0]
            if gguf_manifest is not None and gguf_manifest.base_gguf_paths
            else None
        )
        if base_gguf is not None:
            from actuator.eval.quantized import resolve_complete_gguf_shards

            base_gguf = str(
                resolve_complete_gguf_shards(
                    base_gguf,
                    manifest_paths=gguf_manifest.base_gguf_paths,
                    check_header=True,
                )[0]
            )
        gguf_report = export_lora_gguf(
            adapter_target,
            gguf_out_path,
            manifest=gguf_manifest,
            base_gguf=base_gguf,
            lora_dtype=lora_dtype,
        )
        base.update(gguf_report.as_dict())
        base["adapter_path"] = str(adapter_target)
        base["adapter_digest"] = adapter_report.digest
        base["lora_gguf_path"] = gguf_report.path
        base["lora_dtype"] = lora_dtype
        base["performed"] = True
        base["formats"] = ["lora-gguf", "adapter"]
        base["note"] = (
            f"saved GGUF LoRA adapter ({lora_dtype}) at {gguf_report.path}; "
            f"identity {gguf_report.digest} "
            f"(PEFT adapter + base manifest at {adapter_target})."
        )
        return base

    if recipe.lora is not None and export_mode == "adapter":
        target = run_dir / export_adapter_dir_name
        report = export_backend_native(
            (model, tokenizer), target, exporter=_save_with_manifest
        )
        base.update(report.as_dict())
        base["performed"] = True
        base["formats"] = ["adapter"]
        base["note"] = (
            f"saved LoRA adapter ({len(report.files)} file(s)) at {report.path}; "
            f"identity {report.digest}."
        )
        return base

    # Full fine-tuning OR explicit export_mode="merged".
    if recipe.lora is not None:
        _save_with_manifest((model, tokenizer), run_dir / adapter_dir_name)
        if gguf_manifest is not None:
            target = run_dir / export_adapter_dir_name
            report = export_backend_native(
                (model, tokenizer), target, exporter=_save_with_manifest
            )
            base.update(report.as_dict())
            base["performed"] = True
            base["formats"] = ["adapter"]
            base["note"] = (
                f"saved packed-GGUF LoRA adapter at {report.path} (16-bit merge is unavailable "
                f"without a 16-bit base; run `actuator export {report.path} --lora-gguf --out <dir>` "
                "or `--export lora-gguf` for a llama.cpp --lora GGUF adapter)."
            )
            return base
        held4 = (
            recipe.quantization is not None
            or getattr(model, "is_loaded_in_4bit", False)
            or experts_held(model)[0] > 0
        )
        if held4:
            # 4-bit base cannot merge in-place cleanly without a 16-bit base reload; export
            # adapter cleanly and note merge command if 16-bit weights are needed.
            target = run_dir / export_adapter_dir_name
            report = export_backend_native(
                (model, tokenizer), target, exporter=save_model_and_tokenizer
            )
            base.update(report.as_dict())
            base["performed"] = True
            base["formats"] = ["adapter"]
            base["note"] = (
                f"saved 4-bit QLoRA adapter at {report.path} (run "
                f"`actuator export {report.path} --merged --out <dir>` or "
                f"`--verify-export --export merged` for a merged 16-bit checkpoint)."
            )
            return base
        if getattr(trainer, "optimizer", None) is not None:
            trainer.optimizer.state.clear()
        from actuator.adapters.trl.vllm_shared import get_shared_vllm_handle

        shared_handle = get_shared_vllm_handle(model)
        if shared_handle is not None:
            shared_handle.release()
        model = merge_lora(model, merged_dtype(recipe))

    from actuator.adapters.trl.graft import fold_graft_branches, has_graft_branches

    if has_graft_branches(model):
        if getattr(trainer, "optimizer", None) is not None:
            if hasattr(trainer.optimizer, "zero_grad"):
                trainer.optimizer.zero_grad(set_to_none=True)
            trainer.optimizer.state.clear()
            if hasattr(trainer.optimizer, "param_groups"):
                trainer.optimizer.param_groups.clear()
        fold_info = fold_graft_branches(model)
        base["graft_fold"] = fold_info

    drop_page_cache(recipe.model, recipe.model_args)
    target = run_dir / "export-native"
    report = export_backend_native(
        (model, tokenizer), target, exporter=save_model_and_tokenizer
    )
    base.update(report.as_dict())
    base["performed"] = True
    base["formats"] = [report.format]
    base["note"] = (
        f"wrote {len(report.files)} model file(s) at {report.path}; "
        f"identity {report.digest}."
    )
    return base


def quiet_backend_logging() -> None:
    """Silence transformers' own narration. Actuator's warnings are untouched."""
    import transformers

    transformers.utils.logging.set_verbosity_error()
