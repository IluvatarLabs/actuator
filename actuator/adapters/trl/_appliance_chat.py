"""Chat template detection, text-prompt framing, thinking toggles, and reasoning scanning."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from actuator.adapters.trl._appliance_data import (
    _IMAGE_COLUMNS,
    _images,
    _normalize_hub_dataset,
)
from actuator.recipes.schema import ApplianceRecipe

logger = logging.getLogger(__name__)

_AT_DEFAULT: dict[tuple[Any, ...], bool] = {}
_TEMPLATES: dict[tuple[Any, ...], Any] = {}
_SAID: set[tuple[Any, ...]] = set()
_TEMPLATED: dict[tuple[Any, ...], tuple[int, int, str, str]] = {}
_THINKING: dict[tuple[Any, ...], bool | None] = {}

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
_ANSWER_KINDS = ("sft", "distill", "dpo", "kto", "orpo", "simpo", "reward")
_REASONING_SCAN_ROWS = 200_000
_REASONING_SAMPLE_ROWS = 16
_REASONING_PROBE_BUDGET = 64
_STAND_IN = "ACTUATORUSERWORDS"
_JINJA_TAG = re.compile(r"\{[%\{](.*?)[%\}]\}", re.DOTALL)
_JINJA_STR = re.compile(r"'((?:\\.|[^'\\])*)'|\"((?:\\.|[^\"\\])*)\"")


def _thinking(recipe: ApplianceRecipe, dataset: Any) -> Any:
    """Attach per-row ``chat_template_kwargs`` for thinking alignment where the trainer reads it."""
    from actuator.adapters.trl._appliance_runtime import _config_fields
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
    if (
        value is not None
        and recipe.trainer_settings.enable_thinking is None
        and _at_default(recipe, value)
    ):
        value = None
    if value is None or config_owns_ctk:
        if "chat_template_kwargs" not in cols:
            return dataset
        return dataset.map(
            lambda row: {
                "chat_template_kwargs": clean_chat_template_kwargs(row.get("chat_template_kwargs"))
            }
        )

    def _add(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "chat_template_kwargs": {
                "enable_thinking": value,
                **clean_chat_template_kwargs(row.get("chat_template_kwargs")),
            }
        }

    return dataset.map(_add)


def _at_default(recipe: ApplianceRecipe, asked: bool) -> bool:
    """Cached :func:`trains_at_default` lookup for ``recipe`` and ``asked``."""
    from actuator.adapters.trl._appliance_load import _tokenizer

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
    """Whether training may lay a chat out at the template's default while eval asks with ``asked``."""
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


def _template(recipe: ApplianceRecipe, *, read_hub: bool = True) -> Any:
    """Cached chat template string/dict for ``recipe``."""
    from actuator.adapters.trl._appliance_load import _tokenizer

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
    return recipe.transform.kind in _ANSWER_KINDS and not recipe.trainer_settings.distill_on_policy


def _text_prompt_shape(row: Mapping[str, Any]) -> str | None:
    """Row shape for a plain-text ``prompt`` eligible for chat framing, or ``None``."""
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
    """Whether TRL engines frame plain-text prompts as chat turns through the model's template."""
    if recipe.trainer_settings.engine == "mlx" or recipe.transform.kind not in _FRAMED_KINDS:
        return False
    tpl = _template(recipe) if read_hub else _template(recipe, read_hub=False)
    if tpl is None:
        return False
    return not (_kept_as_written(recipe) if read_hub else _kept_as_written(recipe, read_hub=False))


def _as_chat(recipe: ApplianceRecipe, dataset: Any) -> Any:
    """Frame text-prompt rows as chat turns when :func:`frames_as_chat` applies."""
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
    """Print one rank-0 note when text prompts already contain the model's chat markup."""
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
    """Cache key for row-derived decisions (:func:`_templated`, :func:`thinking_setting`)."""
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
    """Lazily stream the run's rows across train/dev/unseen splits or Hub text columns."""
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
        return (row for row in hub.select_columns(text))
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


def _templated(recipe: ApplianceRecipe, *, read_hub: bool = True) -> tuple[int, int, str, str]:
    """Return ``(templated_rows, total_rows, first_marker, bos_token_if_kept)``."""
    if recipe.transform.kind not in _FRAMED_KINDS:
        return 0, 0, "", ""
    key = _rows_key(recipe)
    if key in _TEMPLATED:
        return _TEMPLATED[key]
    stream = _iter_run_rows(recipe, read_hub=read_hub)
    if stream is None:
        if read_hub:
            _TEMPLATED[key] = (0, 0, "", "")
        return (0, 0, "", "")
    from actuator.adapters.trl._appliance_load import _is_packed_gguf_recipe, _tokenizer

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
    beginning = beginning_of_text(tokenizer) if tokenizer is not None and 2 * held > total else ""
    _TEMPLATED[key] = (held, total, first_marker, beginning)
    return _TEMPLATED[key]


def template_frame(tokenizer: Any, template: Any) -> tuple[str, str, str]:
    """Return ``(opening_before_user, generation_prompt, bos_token)`` for ``template``."""
    if isinstance(template, dict):
        template = template.get("default")
    if not template:
        return "", "", ""
    text = getattr(tokenizer, "tokenizer", tokenizer)
    user = [{"role": "user", "content": _STAND_IN}]

    def rendered(**extra: Any) -> str:
        return text.apply_chat_template(user, chat_template=template, tokenize=False, **extra)

    bare = rendered()
    asking = rendered(add_generation_prompt=True)
    start = text.bos_token or ""
    opening = bare[: bare.find(_STAND_IN)] if _STAND_IN in bare else ""
    opening = opening[len(start) :] if start and opening.startswith(start) else opening
    generation = asking[len(bare) :] if asking.startswith(bare) else ""
    return opening, generation, start


def written_with(prompt: str, frame: tuple[str, str, str] | None) -> str:
    """Return a chat-markup line if ``prompt`` starts or ends with ``frame``, else ``""``."""
    if not frame:
        return ""
    opening, generation, start = frame
    if generation.strip() and prompt.rstrip().endswith(generation.rstrip()):
        return generation.strip().splitlines()[0]
    body = prompt.lstrip()
    body = body[len(start) :] if start and body.startswith(start) else body
    if opening.strip() and body.startswith(opening.lstrip()):
        return opening.strip().splitlines()[-1]
    return ""


def beginning_of_text(tokenizer: Any) -> str:
    """Return the BOS token prepended automatically by ``tokenizer``, or ``""``."""
    text = getattr(tokenizer, "tokenizer", tokenizer)
    ids = text("a")["input_ids"]
    return text.bos_token if text.bos_token and ids and ids[0] == text.bos_token_id else ""


def _kept_as_written(recipe: ApplianceRecipe, *, read_hub: bool = True) -> bool:
    """Whether majority of text prompts already carry chat markup and stay raw text."""
    held, total, _, _ = _templated(recipe) if read_hub else _templated(recipe, read_hub=False)
    return 2 * held > total


def as_written(recipe: ApplianceRecipe, prompt: str) -> str:
    """Strip a duplicated leading BOS token when the tokenizer prepends BOS automatically."""
    beginning = _templated(recipe)[3]
    return prompt[len(beginning) :] if beginning and prompt.startswith(beginning) else prompt


def thinking_setting(recipe: ApplianceRecipe) -> bool | None:
    """Resolve effective ``enable_thinking`` setting for eval and chat alignment."""
    declared = recipe.trainer_settings.enable_thinking
    if declared is not None or not _answers_kind(recipe) or not recipe.transform.dataset:
        return declared
    key = _rows_key(recipe)
    if key not in _THINKING:
        rows = _iter_rows_of(recipe) if reads_thinking(_template(recipe)) else None
        if rows is None:
            _THINKING[key] = None
        else:
            from actuator.adapters.trl._appliance_load import _tokenizer

            has_chat, has_reasoning = _scan_chat_reasoning(_tokenizer(recipe, images=False), rows)
            _THINKING[key] = False if has_chat and not has_reasoning else None
    return _THINKING[key]


def reads_thinking(template: Any) -> bool:
    """Whether the chat template references ``enable_thinking``."""
    if isinstance(template, dict):
        template = template.get("default")
    if not template:
        return False
    from transformers.utils.chat_template_utils import _get_template_variables

    return "enable_thinking" in _get_template_variables(template)


def trained_as_chat(recipe: ApplianceRecipe) -> bool:
    """Whether text prompts are trained as chat turns across any engine."""
    if recipe.transform.kind not in _FRAMED_KINDS:
        return False
    return _template(recipe) is not None and not _kept_as_written(recipe)


def _iter_rows_of(recipe: ApplianceRecipe) -> Iterator[Any] | None:
    """Stream rows framed as chat turns whenever :func:`trained_as_chat` is True."""
    stream = _iter_run_rows(recipe)
    if stream is None or not trained_as_chat(recipe):
        return stream
    from actuator.data.rows import conversational

    def _framed() -> Iterator[Any]:
        for row in stream:
            shape = _text_prompt_shape(row) if isinstance(row, Mapping) else None
            yield conversational(row, shape) if shape is not None else row

    return _framed()


def _rows_of(recipe: ApplianceRecipe) -> list[Any] | None:
    """Materialize :func:`_iter_rows_of` as a list."""
    stream = _iter_rows_of(recipe)
    return None if stream is None else list(stream)


def _decode_jinja_string(raw: str) -> str:
    """Decode a Jinja string literal body without corrupting non-ASCII UTF-8 characters."""
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n")
    try:
        return normalized.encode("ascii", "backslashreplace").decode("unicode_escape")
    except UnicodeDecodeError:
        return normalized


def _template_string_literals(template: Any) -> list[str]:
    """Distinct non-whitespace string literals inside a Jinja chat template's expressions."""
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
    except Exception as exc:
        logger.debug("Jinja lexer unavailable for chat template; falling back to regex: %s", exc)
        lexed = False
    if not lexed:
        for block in _JINJA_TAG.findall(template):
            for single, double in _JINJA_STR.findall(block):
                raw = single if single else double
                if raw:
                    value = _decode_jinja_string(raw)
                    if value.strip():
                        found.add(value)
    return sorted(found)


def _turn_holds_reasoning(
    tokenizer: Any,
    prefix: list[dict[str, Any]],
    turn: Mapping[str, Any],
    options: Mapping[str, Any],
) -> bool:
    """Template-agnostic probe checking whether one assistant turn triggers reasoning rendering."""
    from actuator.adapters.trl.measure import _common_prefix_length, _probed, _rendered

    answer = {key: value for key, value in turn.items() if key != "tool_calls"}
    full = _rendered(tokenizer, [*prefix, answer], **options)
    first, second = (_rendered(tokenizer, probe, **options) for probe in _probed(prefix, [turn]))
    own = min(_common_prefix_length(full, first), _common_prefix_length(full, second))
    return own < _common_prefix_length(first, second)


def _reasoning_markers(tokenizer: Any) -> tuple[str, ...] | None:
    """Discover minimal substring markers in ``tokenizer.chat_template`` that trigger inline
    reasoning rendering inside an assistant turn's ``content``."""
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
        except Exception as exc:
            logger.debug("Template rejected synthetic reasoning probe content: %s", exc)
            return False
        own = min(_common_prefix_length(full, first), _common_prefix_length(full, second))
        return own < base_prefix

    kept = [lit for lit in candidates if _triggers(f"{lit}x{lit}y") or _triggers(f"x{lit}y")]
    remaining = [lit for lit in candidates if not any(marker in lit for marker in kept)]
    if remaining:
        for ordered in (remaining, list(reversed(remaining))):
            if _triggers("x" + "".join(f"{lit}x" for lit in ordered)):
                for lit in ordered:
                    if lit not in kept and not _triggers(
                        "x" + "".join(f"{other}x" for other in ordered if lit not in other)
                    ):
                        kept.append(lit)
    rest = [lit for lit in candidates if not any(marker in lit for marker in kept)]
    for lit in (lit for lit in rest if not lit.isalnum()):
        tail = "".join(f"{other}y" for other in rest if lit not in other)
        if _triggers(f"{lit}x{tail}") and not _triggers(f"x{tail}"):
            kept.append(lit)
    return tuple(
        marker for marker in kept if not any(other != marker and other in marker for other in kept)
    )


def _answer_turn_sequences(row: Mapping[str, Any]) -> list[list[dict[str, Any]]]:
    """Conversation sequences in ``row`` whose assistant turns hold dataset answers."""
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


def _should_probe_turn(
    turn: Mapping[str, Any],
    *,
    markers: tuple[str, ...] | None,
    ignored_extra_keys: set[str],
    row_kwargs: Mapping[str, Any],
    speculative_budget_left: bool,
) -> tuple[bool, set[str], bool]:
    """Decide whether a post-sample assistant turn needs direct template probing."""
    row_extra_keys = {
        key
        for key, value in turn.items()
        if key not in ("role", "content", "tool_calls") and value not in (None, "")
    }
    unseen_extra = row_extra_keys - ignored_extra_keys
    content = turn.get("content")
    has_marker = (
        isinstance(content, str) and bool(markers) and any(marker in content for marker in markers)
    )
    if has_marker or unseen_extra:
        return True, unseen_extra, False
    if (row_kwargs or markers is None) and speculative_budget_left:
        return True, unseen_extra, True
    return False, unseen_extra, False


def _probe_unseen_extra_keys(
    tokenizer: Any, unseen_extra: set[str], ignored_extra_keys: set[str]
) -> None:
    """Cache extra turn keys that do not affect template reasoning output."""
    for extra_key in unseen_extra:
        try:
            if not _turn_holds_reasoning(
                tokenizer,
                [{"role": "user", "content": "a"}],
                {"role": "assistant", "content": "a", extra_key: "x"},
                {},
            ):
                ignored_extra_keys.add(extra_key)
        except Exception as exc:
            logger.debug("Synthetic reasoning probe raised for extra key %r: %s", extra_key, exc)


def _scan_chat_reasoning(
    tokenizer: Any,
    rows: Iterable[Mapping[str, Any]],
    *,
    max_rows: int = _REASONING_SCAN_ROWS,
    sample_rows: int = _REASONING_SAMPLE_ROWS,
    probe_budget: int = _REASONING_PROBE_BUDGET,
) -> tuple[bool, bool]:
    """Stream ``rows`` in one bounded pass and return ``(has_chat_rows, holds_reasoning)``."""
    from actuator.adapters.trl.measure import _tools
    from actuator.data.rows import clean_chat_template_kwargs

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
        row_kwargs = clean_chat_template_kwargs(row.get("chat_template_kwargs"))
        options: dict[str, Any] | None = None
        for turns in sequences:
            for index, turn in enumerate(turns):
                if not index or not isinstance(turn, Mapping) or turn.get("role") != "assistant":
                    continue
                unseen_extra: set[str] = set()
                if not in_sample:
                    should_probe, unseen_extra, used_spec = _should_probe_turn(
                        turn,
                        markers=markers,
                        ignored_extra_keys=ignored_extra_keys,
                        row_kwargs=row_kwargs,
                        speculative_budget_left=speculative_probes < probe_budget,
                    )
                    if not should_probe:
                        continue
                    if used_spec:
                        speculative_probes += 1
                if options is None:
                    options = {"tools": _tools(row), **row_kwargs}
                if _turn_holds_reasoning(tokenizer, turns[:index], turn, options):
                    return True, True
                if not in_sample and unseen_extra and not row_kwargs:
                    _probe_unseen_extra_keys(tokenizer, unseen_extra, ignored_extra_keys)
    return has_chat, False


def _holds_reasoning(tokenizer: Any, rows: Iterable[Mapping[str, Any]]) -> bool:
    """Whether any answer in ``rows`` triggers chat-template reasoning rendering."""
    return _scan_chat_reasoning(tokenizer, rows)[1]


def template_source(recipe: ApplianceRecipe, *, read_hub: bool = True) -> str | None:
    """Resolve ``training.chat_template`` (including pinned ``repo@rev`` snapshots)."""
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
    """Whether the run's tokenizer/processor carries a chat template."""
    from actuator.adapters.trl._appliance_load import _tokenizer

    tok = _tokenizer(recipe, images=_images(recipe, read_hub=read_hub), read_hub=read_hub)
    tpl = getattr(tok, "chat_template", None) or getattr(
        getattr(tok, "tokenizer", None), "chat_template", None
    )
    return tpl is not None
