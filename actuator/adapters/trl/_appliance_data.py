"""Dataset loading, Hub normalization, VLM column helpers, scalar coercion, and vocab adaptation."""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
import math
import re
import shutil
import sys
import tempfile
import types
import typing
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorDefect, ActuatorRefusal
from actuator.recipes.schema import ApplianceRecipe

logger = logging.getLogger(__name__)

VLM_SUPPORTED_KINDS = frozenset({"sft", "dpo", "kto", "grpo"})
"""Training kinds supported on multimodal image-carrying datasets via TRL's vision trainers."""

_IMAGE_COLUMNS = frozenset({"image", "images"})
"""Dataset columns that route TRL through its vision path."""

_SCI_FLOAT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)[eE][+-]?\d+$")
_PLAIN_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+)$")
_PLAIN_INT_RE = re.compile(r"^[+-]?\d+$")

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
    """Return ``(allows_float, allows_int)`` for a field type annotation (excluding ``bool``/``Any``)."""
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
    except Exception as exc:
        logger.debug("Falling back to raw annotations for %r: %s", config_cls, exc)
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
    ``config_cls``'s declared field types without touching ``str``-only or ``bool`` fields."""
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
    """Whether ML-native preservation KL control requires full-vocabulary logits from forward()."""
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
        preserve_fused = True
    else:
        return False
    settings = getattr(recipe, "trainer_settings", None)
    engine = getattr(settings, "engine", None) if settings is not None else None
    fused_loss = bool((getattr(recipe, "engine_args", None) or {}).get("fused_loss", True))
    return not (engine == "actuator" and fused_loss and preserve_fused)


def _convert_sharegpt_dataset(dataset: Any, cols: set[str]) -> Any:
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


def _convert_dolly_dataset(dataset: Any, cols: set[str]) -> Any:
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


def _convert_alpaca_dataset(dataset: Any, cols: set[str]) -> Any:
    in_cols = [c for c in ("instruction", "input", "output", "system", "history") if c in cols]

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
        c for c in ("instruction", "input", "output", "system", "history", "prompt") if c in cols
    ]
    return dataset.map(_from_alpaca, input_columns=in_cols, remove_columns=drop)


def _normalize_preference_hub_dataset(dataset: Any, cols: set[str]) -> Any:
    if not ({"chosen", "rejected", "prompt"} <= cols):
        return dataset
    first = (
        dataset.select_columns(["chosen", "rejected", "prompt"])[0]
        if hasattr(dataset, "select_columns") and hasattr(dataset, "__len__")
        else next(iter(dataset), None)
    )
    if not (
        isinstance(first, Mapping)
        and isinstance(first.get("chosen"), list)
        and isinstance(first.get("rejected"), list)
        and isinstance(first.get("prompt"), str)
    ):
        return dataset
    chosen0 = first["chosen"][0] if first["chosen"] else None
    if isinstance(chosen0, Mapping) and chosen0.get("role") != "assistant":
        return dataset.remove_columns(["prompt"])
    return dataset.map(
        lambda prompt: {"prompt": [{"role": "user", "content": str(prompt)}]},
        input_columns=["prompt"],
    )


def _normalize_hub_dataset(recipe: ApplianceRecipe, dataset: Any) -> Any:
    """Normalize common Hugging Face Hub dataset column layouts into TRL's native format."""
    col_names = getattr(dataset, "column_names", None)
    if not col_names or (hasattr(dataset, "__len__") and len(dataset) == 0):
        return dataset
    cols = set(col_names)
    kind = recipe.transform.kind
    on_policy_distill = kind == "distill" and bool(recipe.trainer_settings.distill_on_policy)

    if kind == "sft" or (kind == "distill" and not on_policy_distill):
        if "messages" in cols:
            return (
                dataset.remove_columns(["prompt"])
                if "prompt" in cols and "completion" not in cols
                else dataset
            )
        if "conversations" in cols:
            return _convert_sharegpt_dataset(dataset, cols)
        if not ({"text", "completion"} & cols):
            if {"instruction", "context", "response"} <= cols:
                return _convert_dolly_dataset(dataset, cols)
            if {"instruction", "output"} <= cols:
                return _convert_alpaca_dataset(dataset, cols)
        if (
            ({"image", "images"} & cols)
            and "text" in cols
            and not ({"messages", "prompt", "completion"} & cols)
            and hasattr(dataset, "__len__")
            and hasattr(dataset, "select_columns")
        ):
            sample_text = str(dataset.select_columns(["text"])[0].get("text") or "")
            if not any(tok in sample_text for tok in ("<image>", "<|image", "<img>")):
                return dataset.map(
                    lambda text: {
                        "prompt": [{"role": "user", "content": [{"type": "image"}]}],
                        "completion": [{"role": "assistant", "content": str(text or "")}],
                    },
                    input_columns=["text"],
                    remove_columns=["text"],
                )
        return dataset

    if kind in ("dpo", "orpo", "simpo", "reward", "kto"):
        return _normalize_preference_hub_dataset(dataset, cols)
    if kind == "grpo" or on_policy_distill:
        if "prompt" in cols and "messages" in cols:
            dataset = dataset.remove_columns(["messages"])
            cols.discard("messages")
        if "prompt" not in cols and "question" in cols:
            dataset = dataset.rename_column("question", "prompt")
        return dataset
    if kind in ("self_distill", "sdpo", "mopd") and "prompt" not in cols and "question" in cols:
        return dataset.rename_column("question", "prompt")
    return dataset


def load_dataset_for(recipe: ApplianceRecipe) -> Any:
    """Load ``transform.dataset`` from a local file or Hub id in TRL's trained format."""
    from actuator.adapters.trl._appliance_chat import _as_chat, _thinking
    from actuator.recipes.pipeline import local_dataset_path

    path = local_dataset_path(recipe.transform.dataset)
    if path is not None:
        rows = list(_read_file(recipe, path)[0])
        ds = _thinking(recipe, _as_chat(recipe, _dataset(rows, recipe=recipe)))
        ds = _decoded(_normalize_vlm_image_columns(ds, kind=recipe.transform.kind))
    else:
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
        ds = _decoded(
            _normalize_vlm_image_columns(_thinking(recipe, ds), kind=recipe.transform.kind)
        )
    if recipe.transform.kind == "mopd":
        from actuator.adapters.trl.distill import normalize_mopd_dataset

        return normalize_mopd_dataset(ds)
    return ds


def _dataset(rows: list[Any], *, recipe: ApplianceRecipe | None = None) -> Any:
    """Build a file-backed ``datasets.Dataset`` (preserving mixed-type tool-call JSON fields)
    cached under ``HF_DATASETS_CACHE/actuator/<fingerprint>`` via atomic directory staging."""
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
            staged.replace(folder)
        except OSError:
            shutil.rmtree(staged, ignore_errors=True)
    return load_from_disk(str(folder))


def _jsonl(path: Path) -> list[Any]:
    from actuator.data.jsonl import iter_jsonl_lines

    return [json.loads(line) for line in iter_jsonl_lines(path.read_text(encoding="utf-8"))]


def _read_file(recipe: ApplianceRecipe, path: Path) -> tuple[list[Any], bool]:
    """Read local dataset rows and whether they carry images via ``actuator.data.rows``."""
    from actuator.data.rows import rows_as_trained

    return rows_as_trained(path, recipe.transform.kind)


def dev_dataset_for(recipe: ApplianceRecipe) -> Any:
    """Load the held-out development split beside ``transform.dataset`` for ``select_best``."""
    from actuator.adapters.trl._appliance_chat import _as_chat, _thinking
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


def synced_to_vllm(recipe: ApplianceRecipe) -> bool:
    """Whether the trained model is synced directly into vLLM while training."""
    settings = recipe.trainer_settings
    kind = recipe.transform.kind
    samples = kind in ("grpo", "self_distill", "sdpo", "mopd") or (
        kind == "distill" and bool(settings.distill_on_policy)
    )
    return (
        kind == "mopd" or (samples and bool(settings.use_vllm))
    ) and settings.engine != "unsloth"


def has_image_columns(dataset: Any) -> bool:
    """Structurally detect whether ``dataset`` carries multimodal ``image`` or ``images`` columns."""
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
    """Structurally detect whether a HF config object or ``config.json`` dict describes a VLM."""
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
    """Resolve ``(model_loader_cls, processing_loader_cls)`` with multimodal VLM support."""
    from actuator.adapters.loading import loaders

    if not images:
        return loaders(kind, config, images=False, declared=declared)
    if kind is not None and kind not in VLM_SUPPORTED_KINDS:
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
    """Normalize singular ``image`` columns into list-valued ``images`` for TRL's VLM preference/RL."""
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


def _classes(recipe: ApplianceRecipe, *, images: bool, read_hub: bool = True) -> tuple[type, type]:
    """Resolve ``loading.loaders`` for the run's model and method."""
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


def _images(recipe: ApplianceRecipe, *, read_hub: bool = True) -> bool:
    """Whether the run's dataset carries image rows."""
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
    """Cast ``image`` / ``images`` path columns to HF ``datasets.Image`` features."""
    from datasets import Image, List

    for name, feature in (("image", Image()), ("images", List(Image()))):
        if name in dataset.column_names and dataset.features[name] != feature:
            dataset = dataset.cast_column(name, feature)
    return dataset


def _row_to_vocab_adapt_text(row: Any) -> str:
    if isinstance(row, str):
        return row
    if not isinstance(row, Mapping):
        return ""
    if "messages" in row and isinstance(row["messages"], Sequence):
        return "\n".join(
            str(turn.get("content", ""))
            for turn in row["messages"]
            if isinstance(turn, Mapping) and turn.get("content")
        )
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


def _parse_jsonl_vocab_texts(raw_text: str) -> list[str]:
    from actuator.data.jsonl import iter_jsonl_lines

    texts: list[str] = []
    for line in iter_jsonl_lines(raw_text):
        stripped = line.strip()
        try:
            parsed = json.loads(stripped)
        except ValueError:
            texts.append(stripped)
            continue
        txt = _row_to_vocab_adapt_text(parsed)
        if txt:
            texts.append(txt)
    return texts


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
        raw_text = path.read_text(encoding="utf-8")
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            return _parse_jsonl_vocab_texts(raw_text)
        if suffix == ".json":
            try:
                parsed_doc = json.loads(raw_text)
            except ValueError:
                return _parse_jsonl_vocab_texts(raw_text)
            items = parsed_doc if isinstance(parsed_doc, list) else [parsed_doc]
            return [txt for item in items if (txt := _row_to_vocab_adapt_text(item))]
        return [line for line in raw_text.splitlines() if line.strip()]
    if dataset is None:
        return []
    return [txt for row in dataset if (txt := _row_to_vocab_adapt_text(row))]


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
        adapted_tokenizer = copy.copy(tokenizer)
        adapted_tokenizer.tokenizer = adapted_text_tok
    else:
        adapted_tokenizer = adapted_text_tok
    return adapted_tokenizer, va_receipt.as_dict()
