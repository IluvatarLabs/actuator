"""Training rows as TRL takes them: loading, Hub layouts, replay, images, chat framing, thinking."""

from __future__ import annotations

import functools
import itertools
import json
import logging
import math
import os
import shutil
import tempfile
import types
import typing
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

from actuator.adapters.loading import loaders
from actuator.data.rows import (
    DataRefusal,
    clean_chat_template_kwargs,
    conversational,
    iter_rows_as_trained,
    load_hub,
    row_as_trained,
    rows_as_trained,
    split_parts,
    supports_per_row_chat_template_kwargs,
    table_row,
    validate_chat_template_kwargs_rows,
)
from actuator.data.rows.images import shown_first
from actuator.errors import ActuatorDefect, ActuatorRefusal
from actuator.io.atomic import iter_jsonl_lines
from actuator.modeling.probes import reads_thinking as reads_thinking
from actuator.recipes.pipeline import local_dataset_path
from actuator.recipes.schema import ApplianceRecipe, hub_source
from actuator.text.thinking import split_thinking

logger = logging.getLogger(__name__)

VLM_SUPPORTED_KINDS = frozenset({"sft", "dpo", "kto", "grpo"})
_IMAGE_COLUMNS = frozenset({"image", "images"})
_ANSWER_KINDS = frozenset({"sft", "distill", "dpo", "kto", "orpo", "simpo", "reward"})
_SAMPLED_KINDS = frozenset({"grpo", "self_distill", "sdpo", "mopd"})
_FRAMED_KINDS = _ANSWER_KINDS | _SAMPLED_KINDS
_STAND_IN = "ACTUATORUSERWORDS"
_RENDERED_ROWS = 16
_MOST_ROWS = 200_000
_SAID: set[tuple[Any, ...]] = set()


def coerce_dataclass_scalars(values: Mapping[str, Any], config_cls: type) -> dict[str, Any]:
    """Read numbers YAML leaves as strings (``1e-4``) the way ``config_cls`` types them."""
    hints = typing.get_type_hints(config_cls) if values else {}
    out = dict(values)
    for name, value in values.items():
        hint = hints.get(name)
        union = typing.get_origin(hint) in (typing.Union, types.UnionType)
        numeric = {int, float} & (set(typing.get_args(hint)) if union else {hint})
        if not numeric or not isinstance(value, str):
            continue
        with suppress(ValueError):
            number = float(value)
            if int in numeric and number.is_integer() and "." not in value:
                out[name] = int(number)
            elif float in numeric and math.isfinite(number):
                out[name] = number
    return out


def _samples_answers(recipe: ApplianceRecipe) -> bool:
    """Whether the run asks the model for the answers it trains on."""
    s = recipe.trainer_settings
    kind = recipe.transform.kind
    return kind in _SAMPLED_KINDS or (kind == "distill" and bool(s.distill_on_policy))


def synced_to_vllm(recipe: ApplianceRecipe) -> bool:
    """Whether the trained model is synced directly into vLLM while training."""
    s = recipe.trainer_settings
    served = recipe.transform.kind == "mopd" or (_samples_answers(recipe) and bool(s.use_vllm))
    return served and s.engine != "unsloth"


# --- Rows ---


def _msg(role: str, content: Any) -> dict[str, Any]:
    return {"role": role, "content": content}


def _hub_table(recipe: ApplianceRecipe, name: str) -> Any:
    """A Hub dataset, its rows read as the data step reads a file's."""
    dataset = load_hub(name)
    asked = [column for column in dataset.column_names if column not in _IMAGE_COLUMNS]
    if not len(dataset) or not asked:
        return dataset
    kind = recipe.transform.kind
    # a row may have none, and the table takes its columns from its first row
    optional = {name: None for name in ("chat_template_kwargs", "tools") if name in asked}

    def read(*told: Any) -> dict[str, Any]:
        *values, at = told
        row = table_row(dict(zip(asked, values, strict=True)))
        for part in {"instruction", "context", "input"} & row.keys():
            row[part] = str(row[part] or "").strip()
        mapped = row_as_trained(row, kind, where=f"{name}: row {at + 1}")[1]
        return {**optional, **mapped}

    first = dataset.select_columns(asked)[0]
    try:
        as_is = read(*first.values(), 0) == first
    except DataRefusal as exc:
        if not exc.columns:  # a format of ours, with something in it that cannot be read
            raise
        as_is = True  # in no format of ours; the trainer says what it needs
    if not as_is:
        return dataset.map(read, with_indices=True, input_columns=asked, remove_columns=asked)
    pictures = len(asked) < len(dataset.column_names) and kind in ("sft", "distill")
    marks = ("<image>", "<|image", "<img>")
    if not pictures or "text" not in asked or {"messages", "prompt", "completion"} & set(asked):
        return dataset
    if any(mark in str(first["text"]) for mark in marks):
        return dataset
    return dataset.map(
        lambda text: shown_first({"text": str(text or "")}, count=1),
        input_columns=["text"],
        remove_columns=["text"],
    )


def _with_replay(recipe: ApplianceRecipe, data: Any) -> Any:
    """Mix ``control.preserve.replay_dataset`` into ``data``, a list of rows or a Hub table."""
    control = recipe.control_config()
    keep = control.preserve if control.enabled else None
    if keep is None or keep.replay_ratio <= 0.0 or not keep.replay_dataset:
        return data
    from actuator.control.preserve import mix_replay_dataset

    path = local_dataset_path(keep.replay_dataset)
    old = (
        _hub_table(recipe, keep.replay_dataset)
        if path is None
        else list(iter_rows_as_trained(path, recipe.transform.kind))
    )
    if not len(old):
        raise ValueError(f"control.preserve.replay_dataset: {path} contains no rows to mix.")
    mix = functools.partial(mix_replay_dataset, ratio=keep.replay_ratio, seed=keep.replay_seed)
    if isinstance(data, list):
        return mix(data, list(old))
    if path is None:
        with suppress(ValueError):
            return mix(data, old)
    return _on_disk(mix(list(data), list(old)))


def rows_to_dataset(rows: Sequence[Mapping[str, Any]]) -> Any:
    """Build an HF ``Dataset`` from rows whose fields may differ in type."""
    from datasets import Dataset

    names = dict.fromkeys(name for row in rows for name in row)
    columns = {name: [row.get(name) for row in rows] for name in names}
    return Dataset.from_dict(columns, on_mixed_types="use_json" if columns else None)


def with_row_meta(rows: Iterable[Any]) -> list[Any]:
    """Keep each environment row's own fields as JSON, which Arrow cannot retype."""
    from actuator.probes.envs.base import ROW_META_JSON_COL

    def kept(row: Any) -> Any:
        if not isinstance(row, Mapping) or ROW_META_JSON_COL in row:
            return row
        own = {name: value for name, value in row.items() if name != "prompt"}
        return {**row, ROW_META_JSON_COL: json.dumps(own, default=str)}

    return [kept(row) for row in rows]


def _on_disk(rows: Sequence[Any]) -> Any:
    """``rows`` as a memory-mapped table in the datasets cache, written once per content."""
    from datasets import config, load_from_disk

    table = rows_to_dataset(rows)
    folder = Path(config.HF_DATASETS_CACHE) / "actuator" / table._fingerprint
    if not folder.is_dir():
        folder.parent.mkdir(parents=True, exist_ok=True)
        staged = Path(tempfile.mkdtemp(prefix=f".{folder.name}-", dir=folder.parent))
        table.save_to_disk(str(staged))
        try:
            staged.replace(folder)
        except OSError:  # another process wrote it first
            shutil.rmtree(staged, ignore_errors=True)
    return load_from_disk(str(folder))


def _with_images(dataset: Any, kind: str) -> Any:
    """Decode image columns, in the plural form TRL's paired and sampling trainers read."""
    from datasets import Image, List

    cols = dataset.column_names
    if kind in ("dpo", "kto", "grpo") and "image" in cols and "images" not in cols:
        dataset = dataset.map(
            lambda image: {"images": [] if image is None else [image]},
            input_columns=["image"],
            remove_columns=["image"],
        )
    for name, feature in (("image", Image()), ("images", List(Image()))):
        if name in dataset.column_names and dataset.features[name] != feature:
            dataset = dataset.cast_column(name, feature)
    return dataset


def _sampled_prompts(recipe: ApplianceRecipe, table: Any) -> Any:
    kind = recipe.transform.kind
    if kind == "mopd":
        from actuator.adapters.trl.self_distill import chat_prompts

        return chat_prompts(table)
    if (
        kind == "distill"
        and recipe.trainer_settings.distill_on_policy
        and "prompt" not in table.column_names
    ):
        from actuator.adapters.trl.self_distill import chat_prompts

        return chat_prompts(table, label="On-policy distillation")
    return table


def load_dataset_for(recipe: ApplianceRecipe) -> Any:
    """Load ``transform.dataset`` from a local file or Hub id in TRL's trained format."""
    kind = recipe.transform.kind
    path = local_dataset_path(recipe.transform.dataset)
    if path is None:
        table = _as_chat(recipe, _hub_table(recipe, recipe.transform.dataset))
        table = _with_replay(recipe, table)
    else:
        rows = _with_replay(recipe, list(rows_as_trained(path, kind)[0]))
        rows = with_row_meta(rows) if recipe.transform.environment else rows
        table = _as_chat(recipe, _on_disk(rows))
    return _with_images(_sampled_prompts(recipe, _thinking(recipe, table)), kind)


def dev_dataset_for(recipe: ApplianceRecipe) -> Any:
    """Load the held-out development split beside ``transform.dataset`` for ``select_best``."""
    dev = (split_parts(recipe.transform.dataset) or {}).get("dev")
    rows = [json.loads(line) for line in iter_jsonl_lines(dev)] if dev else []
    if not rows:
        raise ActuatorDefect(
            f"training.select_best has no dev rows beside {recipe.transform.dataset}"
        )
    table = _thinking(recipe, _as_chat(recipe, _on_disk(rows)))
    return _with_images(_sampled_prompts(recipe, table), recipe.transform.kind)


# --- Images ---


def has_image_columns(dataset: Any) -> bool:
    """Whether ``dataset`` carries ``image`` or ``images`` columns."""
    return bool(_IMAGE_COLUMNS & set(getattr(dataset, "column_names", None) or ()))


def resolve_vlm_loaders(
    kind: str | None, config: Any, *, images: bool = False, declared: bool = False
) -> tuple[type, type]:
    """Resolve ``(model_loader_cls, processing_loader_cls)`` with multimodal VLM support."""
    if images and kind is not None and kind not in VLM_SUPPORTED_KINDS:
        name = getattr(config, "name_or_path", "") or "this model"
        kinds = ", ".join(sorted(VLM_SUPPORTED_KINDS))
        raise ActuatorRefusal(
            f"transform.kind: {kind}: image rows require {kinds}, not {kind} ({name})."
        )
    return loaders(None if images else kind, config, images=images, declared=declared)


def _classes(recipe: ApplianceRecipe, *, images: bool, read_hub: bool = True) -> tuple[type, type]:
    from actuator.adapters.trl._appliance_load import hub_config

    declared = synced_to_vllm(recipe)
    config = hub_config(recipe, read_hub=read_hub) if images or declared else None
    return resolve_vlm_loaders(recipe.transform.kind, config, images=images, declared=declared)


def _images(recipe: ApplianceRecipe, *, read_hub: bool = True) -> bool:
    """Whether the training rows carry images."""
    name = recipe.transform.dataset
    if not name:
        return False
    path = local_dataset_path(name)
    if path is None:
        return read_hub and has_image_columns(load_hub(name))
    if split_parts(path) is not None:
        record = json.loads((path.parent / "split.json").read_text(encoding="utf-8"))
        return bool(record.get("images"))
    if path.suffix.lower() == ".parquet":
        return rows_as_trained(path, recipe.transform.kind, allow_embedded_images=True)[1]
    return any(
        isinstance(row, Mapping) and any(row.get(c) not in (None, "", []) for c in _IMAGE_COLUMNS)
        for row in iter_rows_as_trained(path, recipe.transform.kind)
    )


# --- Chat template and prompt framing ---


def _remembered(read: Any) -> Any:
    """Keep ``read``'s answer for each model, tokenizer, template and state of the data files."""
    kept: dict[tuple[Any, ...], Any] = {}

    @functools.wraps(read)
    def reading(recipe: ApplianceRecipe, *, read_hub: bool = True) -> Any:
        key = (*_run_key(recipe), read_hub)
        if key not in kept:
            kept[key] = read(recipe, read_hub=read_hub)
        return kept[key]

    return reading


def _run_key(recipe: ApplianceRecipe) -> tuple[Any, ...]:
    s = recipe.trainer_settings
    data = recipe.transform.dataset
    path = local_dataset_path(data) if data else None
    files = [] if path is None else list((split_parts(path) or {"file": path}).values())
    stats = [(str(file), file.stat()) for file in files]
    told = (recipe.model, recipe.tokenizer, s.chat_template, s.engine, s.enable_thinking)
    told += (recipe.model_args.get("trust_remote_code"), recipe.transform.kind, data)
    return (*told, *((name, stat.st_mtime_ns, stat.st_size) for name, stat in stats))


@_remembered
def _template(recipe: ApplianceRecipe, *, read_hub: bool = True) -> Any:
    from actuator.adapters.trl._appliance_load import _tokenizer

    images = _images(recipe, read_hub=read_hub)
    tok = _tokenizer(recipe, images=images, read_hub=read_hub)
    own = getattr(tok, "chat_template", None)
    return own or getattr(getattr(tok, "tokenizer", None), "chat_template", None)


def has_chat_template(recipe: ApplianceRecipe, *, read_hub: bool = True) -> bool:
    """Whether the run's tokenizer carries a chat template, as is taken where it has none to read."""
    try:
        return _template(recipe, read_hub=read_hub) is not None
    except ValueError:  # the model's folder holds no tokenizer, which loading it says
        return True


def template_source(recipe: ApplianceRecipe, *, read_hub: bool = True) -> str | None:
    """Resolve ``training.chat_template`` (including pinned ``repo@rev`` snapshots)."""
    if recipe.trainer_settings.chat_template is None:
        return None
    source, revision = hub_source(recipe.trainer_settings.chat_template)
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


def _text_prompt_shape(row: Mapping[str, Any]) -> str | None:
    if not isinstance(row.get("prompt"), str):
        return None
    if isinstance(row.get("chosen"), str) and isinstance(row.get("rejected"), str):
        return "preference"
    if isinstance(row.get("completion"), str):
        return "unpaired-preference" if "label" in row else "prompt-completion"
    return None if {"chosen", "rejected", "completion", "messages"} & row.keys() else "prompt-only"


def template_frame(tokenizer: Any, template: Any) -> tuple[str, str, str]:
    """Return ``(opening_before_user, generation_prompt, bos_token)`` for ``template``."""
    template = template.get("default") if isinstance(template, dict) else template
    if not template:
        return "", "", ""
    text = getattr(tokenizer, "tokenizer", tokenizer)
    render = functools.partial(
        text.apply_chat_template, [_msg("user", _STAND_IN)], chat_template=template, tokenize=False
    )
    bare = render()
    asking = render(add_generation_prompt=True)
    start = text.bos_token or ""
    opening = bare[: bare.find(_STAND_IN)] if _STAND_IN in bare else ""
    asked = asking[len(bare) :] if asking.startswith(bare) else ""
    return opening.removeprefix(start), asked, start


def written_with(prompt: str, frame: tuple[str, str, str] | None) -> str:
    """Return a chat-markup line if ``prompt`` starts or ends with ``frame``, else ``""``."""
    if not frame:
        return ""
    opening, asked, start = frame
    if asked.strip() and prompt.rstrip().endswith(asked.rstrip()):
        return asked.strip().splitlines()[0]
    if opening.strip() and prompt.lstrip().removeprefix(start).startswith(opening.lstrip()):
        return opening.strip().splitlines()[-1]
    return ""


def beginning_of_text(tokenizer: Any) -> str:
    """Return the BOS token prepended automatically by ``tokenizer``, or ``""``."""
    text = getattr(tokenizer, "tokenizer", tokenizer)
    ids = text("a")["input_ids"]
    return text.bos_token if text.bos_token and ids and ids[0] == text.bos_token_id else ""


def _iter_run_rows(recipe: ApplianceRecipe, *, read_hub: bool = True) -> Iterator[Any] | None:
    """Every row of the run, the held-out ones too; ``None`` when they cannot be read here."""
    data = recipe.transform.dataset
    path = local_dataset_path(data) if data else None
    if path is None:
        if not (data and read_hub):
            return None
        table = _hub_table(recipe, data)
        return iter(
            table.select_columns([c for c in table.column_names if c not in _IMAGE_COLUMNS])
        )
    parts = split_parts(path)
    files = [path] if parts is None else [p for p in parts.values() if p.stat().st_size > 0]
    return itertools.chain.from_iterable(
        iter_rows_as_trained(file, recipe.transform.kind) for file in files
    )


@_remembered
def _templated(recipe: ApplianceRecipe, *, read_hub: bool = True) -> tuple[int, int, str, str]:
    """``(prompts carrying chat markup, text prompts, the first markup, a doubled BOS)``."""
    from actuator.adapters.trl._appliance_load import _is_remote_gguf, _tokenizer

    none = (0, 0, "", "")
    rows = None
    if recipe.transform.kind in _FRAMED_KINDS:
        rows = _iter_run_rows(recipe, read_hub=read_hub)
    prompts = (r["prompt"] for r in rows or () if isinstance(r, Mapping) and _text_prompt_shape(r))
    first = next(prompts, None)
    if first is None:
        return none
    try:
        template = _template(recipe, read_hub=read_hub)
        if template is None:
            return none
        tok = _tokenizer(recipe, images=False, read_hub=read_hub)
    except (OSError, ValueError) as exc:
        if isinstance(exc, ValueError) or not read_hub or _is_remote_gguf(recipe):
            return none
        raise
    frame = template_frame(tok, template)
    marks = [written_with(prompt, frame) for prompt in itertools.chain([first], prompts)]
    held = [mark for mark in marks if mark]
    doubled = beginning_of_text(tok) if 2 * len(held) > len(marks) else ""
    return len(held), len(marks), held[0] if held else "", doubled


def _kept_as_written(recipe: ApplianceRecipe, *, read_hub: bool = True) -> bool:
    held, total, _, _ = _templated(recipe, read_hub=read_hub)
    return 2 * held > total


def as_written(recipe: ApplianceRecipe, prompt: str) -> str:
    """Strip a duplicated leading BOS token when the tokenizer prepends BOS automatically."""
    return prompt.removeprefix(_templated(recipe)[3])


def trained_as_chat(recipe: ApplianceRecipe, *, read_hub: bool = True) -> bool:
    """Whether text prompts are trained as chat turns across any engine."""
    if recipe.transform.kind not in _FRAMED_KINDS:
        return False
    has_template = has_chat_template(recipe, read_hub=read_hub)
    return has_template and not _kept_as_written(recipe, read_hub=read_hub)


def frames_as_chat(recipe: ApplianceRecipe, *, read_hub: bool = True) -> bool:
    """Whether TRL engines frame plain-text prompts as chat turns through the model's template."""
    return recipe.trainer_settings.engine != "mlx" and trained_as_chat(recipe, read_hub=read_hub)


def _say_templated(recipe: ApplianceRecipe) -> None:
    held, total, mark, _ = _templated(recipe)
    key = _run_key(recipe)
    if not held or key in _SAID or int(os.environ.get("RANK", "0")) != 0:
        return
    _SAID.add(key)
    from actuator.cli._render import labelled

    kept = _kept_as_written(recipe)
    some = "All" if kept and held == total else f"{held:,} of the {total:,}"
    how = "training as written." if kept else "framing via chat template."
    for line in labelled("Note", [f"{some} prompts carry chat markup ({mark}); {how}"]):
        print(line, flush=True)


def _as_chat(recipe: ApplianceRecipe, dataset: Any) -> Any:
    if "prompt" not in dataset.column_names or not len(dataset):
        return dataset
    shape = _text_prompt_shape(dataset[0])
    if shape is None:
        return dataset
    _say_templated(recipe)
    if frames_as_chat(recipe):
        spoken = ("prompt", "completion", "chosen", "rejected")
        keys = [k for k in spoken if k in dataset.column_names]
        return dataset.map(
            lambda *values: conversational(dict(zip(keys, values, strict=True)), shape),
            input_columns=keys,
        )
    if _templated(recipe)[3]:
        return dataset.map(lambda p: {"prompt": as_written(recipe, p)}, input_columns=["prompt"])
    return dataset


# --- Thinking ---


def trains_at_default(tokenizer: Any, template: Any, asked: bool) -> bool:
    """Whether training at template default matches eval asking with ``enable_thinking=asked``."""
    template = template.get("default") if isinstance(template, dict) else template
    if not template:
        return False
    text = getattr(tokenizer, "tokenizer", tokenizer)
    ids = functools.partial(
        text.apply_chat_template, chat_template=template, tokenize=True, return_dict=True
    )
    user = [_msg("user", "a")]
    turn = [*user, _msg("assistant", "b")]
    whole = ids(turn)["input_ids"]
    prompts = [ids(user, add_generation_prompt=True, enable_thinking=asked)["input_ids"]]
    prompts.append(ids(user, add_generation_prompt=True)["input_ids"])
    opens = all(whole[: len(prompt)] == prompt for prompt in prompts)
    return opens and ids(turn, enable_thinking=asked)["input_ids"] == whole


def _assistant_turns(row: Mapping[str, Any]) -> Iterator[tuple[list[dict[str, Any]], Any]]:
    """Each reply a row trains, with the turns before it."""
    prompt = row["prompt"] if isinstance(row.get("prompt"), list) else []
    if isinstance(row.get("messages"), list):
        talks = [row["messages"]]
    else:
        answers = [row.get(k) for k in ("completion", "chosen", "rejected")]
        talks = [[*prompt, *answer] for answer in answers if isinstance(answer, list)]
    for turns in talks:
        for at, turn in enumerate(turns):
            if at and isinstance(turn, Mapping) and turn.get("role") == "assistant":
                yield list(turns[:at]), turn


def _scan_chat_reasoning(tokenizer: Any, rows: Iterable[Any]) -> tuple[bool, bool]:
    """Stream ``rows`` and return ``(has_chat_rows, holds_reasoning)``."""
    from actuator.adapters.trl.measure import _tools

    chat = False
    rendered: set[tuple[Any, ...]] = set()
    for number, row in enumerate(itertools.islice(rows, _MOST_ROWS)):
        if not isinstance(row, Mapping):
            continue
        lists = (row.get("prompt"), row.get("chosen"))
        chat = chat or "messages" in row or any(isinstance(v, list) for v in lists)
        settings = clean_chat_template_kwargs(row.get("chat_template_kwargs"))
        for before, turn in _assistant_turns(row):
            content = turn.get("content")
            if isinstance(content, str) and content:
                thought, _, unclosed = split_thinking(content)
                if thought or unclosed:
                    return True, True
            plain = ("role", "content", "tool_calls")
            fields = [k for k, v in turn.items() if k not in plain and v and not str(v).isspace()]
            kind = (*sorted(fields), *map(str, sorted(settings.items())))
            if number >= _RENDERED_ROWS and (not kind or kind in rendered):
                continue
            opts = {"tokenize": True, "return_dict": True, "tools": _tools(row), **settings}
            full = tokenizer.apply_chat_template(
                [*before, {k: v for k, v in turn.items() if k != "tool_calls"}], **opts
            )["input_ids"]
            role = turn.get("role", "assistant")
            pair = [
                tokenizer.apply_chat_template([*before, _msg(role, text)], **opts)["input_ids"]
                for text in ("A", "B")
            ]
            both = os.path.commonprefix(pair)
            if full[: len(both)] != both:
                return True, True
            rendered.add(kind)
    return chat, False


def thinking_setting(recipe: ApplianceRecipe) -> bool | None:
    """Resolve effective ``enable_thinking`` setting for eval and chat alignment."""
    s = recipe.trainer_settings
    tf = recipe.transform
    if s.enable_thinking is not None or s.distill_on_policy:
        return s.enable_thinking
    return _shown_thinking(recipe) if tf.kind in _ANSWER_KINDS and tf.dataset else None


@_remembered
def _shown_thinking(recipe: ApplianceRecipe, *, read_hub: bool = True) -> bool | None:
    """``False`` for conversations that hold no reasoning on a model whose template can think."""
    from actuator.adapters.trl._appliance_load import _tokenizer

    rows = _iter_run_rows(recipe, read_hub=read_hub)
    if rows is None or not reads_thinking(_template(recipe, read_hub=read_hub)):
        return None
    if trained_as_chat(recipe, read_hub=read_hub):
        rows = (_framed(row) for row in rows)
    chat, reasons = _scan_chat_reasoning(_tokenizer(recipe, images=False), rows)
    return False if chat and not reasons else None


def _framed(row: Any) -> Any:
    shape = _text_prompt_shape(row) if isinstance(row, Mapping) else None
    return conversational(dict(row), shape) if shape else row


@_remembered
def _same_at_default(recipe: ApplianceRecipe, *, read_hub: bool = True) -> bool:
    from actuator.adapters.trl._appliance_load import _tokenizer

    tok = _tokenizer(recipe, images=False, read_hub=read_hub)
    return trains_at_default(tok, _template(recipe), bool(_shown_thinking(recipe)))


def _thinking(recipe: ApplianceRecipe, dataset: Any) -> Any:
    """Write the run's thinking setting into each row, where the trainer reads it from there."""
    from actuator.adapters.trl._appliance_runtime import _config_fields

    column = "chat_template_kwargs"
    s = recipe.trainer_settings
    kind = recipe.transform.kind
    on_config = column in _config_fields(recipe)
    per_row = column in dataset.column_names
    if per_row:
        rows = [{column: value} for value in dataset[column]]
        used = validate_chat_template_kwargs_rows(rows, source=str(recipe.transform.dataset))
        reads = supports_per_row_chat_template_kwargs(
            kind, engine=s.engine, distill_on_policy=bool(s.distill_on_policy)
        )
        if used and (on_config or not reads):
            raise DataRefusal(
                f"Per-row {column} unsupported by {kind!r}; set training.enable_thinking.",
                code=f"unsupported_{column}",
            )
    asked = None if on_config else thinking_setting(recipe)
    if asked is not None and s.enable_thinking is None and _same_at_default(recipe):
        asked = None
    if asked is None and not per_row:
        return dataset
    base = {} if asked is None else {"enable_thinking": asked}
    return dataset.map(
        lambda row: {column: {**base, **clean_chat_template_kwargs(row.get(column))}}
    )
