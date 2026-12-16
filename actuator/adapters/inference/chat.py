"""A conversation with a saved model, for ``actuator chat`` and the web app.

``load_chat`` is transformers' own text-generation pipeline over the model directory's exact
files (or a Hub model at a pinned revision, the model ``actuator chat --compare`` puts beside
it): it renders a list of messages with the tokenizer's chat template, generates with the
model's own settings unless told otherwise, and returns the assistant's message. The terminal's
``actuator chat`` loads it once per conversation. The model and what encodes its input are
loaded with the classes :func:`~actuator.adapters.loading.loaders` gives, the one choice every
load in Actuator asks. A model loaded for images (:func:`chat_images`) answers through
transformers' image-text-to-text pipeline instead, over its processor, which renders a
message's picture (:func:`image_part`) and its text with the processor's chat template.

Replies answer as the model was trained by default: with its own generation config (its
sampling, and its longest reply, never shorter than :data:`MAX_NEW_TOKENS_FLOOR`), and with
the thinking setting its run trained with (:func:`thinking_of`), else its chat template's own
default. Where the model's context has an end (``inference.transformers.context``), replies
are capped to what the conversation leaves of it (:func:`_left`). Three settings override
those: temperature (0 decodes greedily, as evaluation does), max tokens, and thinking on or
off, checked by :func:`require_settings`. ``torch`` and ``transformers`` are imported inside
the functions, so importing this module loads no ML stack.
"""

from __future__ import annotations

import copy
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from actuator.errors import ActuatorRefusal

if TYPE_CHECKING:
    from actuator.adapters.inference.episodic_memory import EpisodicMemory

__all__ = [
    "MAX_NEW_TOKENS_FLOOR",
    "THINKING",
    "chat_images",
    "chosen_thinking",
    "image_part",
    "load_chat",
    "load_chat_adapter_compare",
    "mps_available",
    "prepare_memory_messages",
    "require_settings",
    "thinking_of",
]

MAX_NEW_TOKENS_FLOOR = 1024
"""The longest reply, in tokens, when the model's own generation config gives a shorter one or
none and the caller asks for no other (``--max-tokens``); a reply with less than that left of
the model's context stops where the context ends (:func:`_left`)."""

THINKING = "enable_thinking"
"""The chat template variable that turns a reasoning model's thinking on or off: the one
``training.enable_thinking`` gives the template in training (TRL's ``chat_template_kwargs``)
and the verdict gives it when both models answer."""


def mps_available() -> bool:
    """Whether torch can use this Mac's GPU. ``actuator train`` asks it when it decides the
    SFT lane on Apple Silicon (``actuator/cli`` may not import torch, and this module loads
    none at import); chat itself leaves the device to the pipeline."""
    import torch

    return bool(torch.backends.mps.is_available())


def _require_tokenizer(model_dir: str | Path) -> None:
    if not (Path(model_dir) / "tokenizer_config.json").is_file():
        # Transformers 5.15 builds a one-token tokenizer from a directory without one
        # instead of raising (the shared loader's condition, inference/transformers.py).
        raise ActuatorRefusal(
            f"{model_dir} holds no tokenizer (no tokenizer_config.json), so nothing can turn "
            f"a message into the model's input. Give a run's export-native directory, which "
            f"saves the tokenizer beside the weights."
        )


def require_settings(
    temperature: Any = None,
    max_tokens: Any = None,
    thinking: Any = None,
    kv_cache: Any = None,
) -> None:
    """Refuse a reply's settings before any model is asked with them: a temperature that is not
    a number of 0 or more, a longest reply that is not a whole number of tokens, 1 or more, a
    thinking setting that is neither on nor off, and a KV cache mode that is neither ``int4``
    nor ``int3``. Each may be left out (``None``): the model's own (full precision for KV cache).
    Checked before any model loads. The words name ``actuator chat``'s flags; the Job API's
    ``temperature``, ``max_tokens`` and ``thinking`` are the same settings."""
    if temperature is not None and (
        isinstance(temperature, bool) or not isinstance(temperature, int | float) or temperature < 0
    ):
        raise ActuatorRefusal(
            f"--temperature {temperature}: give 0 for the most likely reply, or a number "
            f"above 0 (0.7, say) for varied ones; leave it out for the model's own."
        )
    if max_tokens is not None and (
        isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1
    ):
        raise ActuatorRefusal(
            f"--max-tokens {max_tokens}: give the longest reply as a number of tokens, 1 "
            f"or more; leave it out for the model's own (at least {MAX_NEW_TOKENS_FLOOR} where its "
            f"context has room)."
        )
    if thinking is not None and not isinstance(thinking, bool):
        raise ActuatorRefusal(
            f"thinking {thinking!r}: thinking is on (--thinking) or off (--no-thinking); leave "
            f"it out for the model's own."
        )
    if kv_cache is not None:
        from actuator.adapters.inference.kv_cache import normalize_kv_cache_mode

        normalize_kv_cache_mode(kv_cache)


def _no_chat_template(model_dir: str | Path) -> ActuatorRefusal:
    return ActuatorRefusal(
        f"{model_dir}'s tokenizer has no chat template, so a conversation has no "
        f"defined format for this model (a base model, not an instruction-tuned one).",
        code="no_chat_template",
        remedies=({"choose": "model"},),
    )


def shared_options(model_args: Mapping[str, Any] | None) -> dict[str, Any]:
    """The load option of ``model_args`` that the configuration and the tokenizer take beside the
    model (``trust_remote_code``), as the run's measurement passes it (``adapters/trl/measure.py``
    ``shared``, TRL 1.14.2 ``sft_trainer.py:1006-1007``)."""
    return {key: model_args[key] for key in ("trust_remote_code",) if key in (model_args or {})}


def chat_images(
    model: str | Path,
    *,
    revision: str | None = None,
    image: bool = False,
    model_args: Mapping[str, Any] | None = None,
) -> bool:
    """Whether a chat loads ``model`` for images (:func:`load_chat`'s ``images``). A model
    folder: exactly when it holds a saved processor
    (:func:`~actuator.adapters.loading.holds_processor`), the mark of the export of a run on
    rows with images; never from its configuration, which can be an image-text one for a model
    trained on text alone. A Hub model (owner/name at ``revision``): only when
    ``image``, an image is given in this chat; it loads as a text model otherwise, because a
    Hub checkpoint of an image-text family ships a processor whatever its user wants of it.
    With ``image``, :func:`~actuator.adapters.loading.loaders` is asked for the Hub model's
    image-text classes here, so a model that has none is refused before any weights load.
    Raises ``OSError`` when the Hub model's configuration cannot be fetched (a LoRA adapter's
    is its base's, :func:`~actuator.adapters.inference.transformers.model_config`), read with
    ``model_args``' :func:`shared_options`."""
    from actuator.adapters.inference.transformers import model_config
    from actuator.adapters.loading import holds_processor, loaders

    if Path(model).is_dir():
        return holds_processor(model)
    if not image:
        return False
    config = model_config(str(model), revision=revision, **shared_options(model_args))[0]
    loaders(None, config, images=True)
    return True


def image_part(path: str | Path) -> dict[str, Any]:
    """The part of a message that shows the model the picture at ``path``, in transformers'
    form for an image in a chat, ``{"type": "image", "image": ...}``, which the processor's
    ``apply_chat_template`` collects (transformers 5.15.1 ``processing_utils.py:2137-2143``)
    when the image-text pipeline renders the turn (``pipelines/image_text_to_text.py:326-358``).
    The picture is opened here, once, by transformers' own ``load_image``
    (``image_utils.py:470-512``: Pillow, turned upright by its EXIF tag, in RGB), and every
    image processor takes an opened picture as it is (``image_processing_base.py:484-485``,
    ``image_processing_backends.py:111-112``), so what is checked is what the model is shown:
    given as a path instead, the torchvision backend would decode it with a reader of its own
    (``image_utils.py:539-540``). Refused here, before any model loads, when ``path`` is no
    file, or a file ``load_image`` cannot open as a picture (Pillow's ``UnidentifiedImageError``
    and a truncated file are both ``OSError``)."""
    file = Path(path).expanduser()
    if not file.is_file():
        raise ActuatorRefusal(
            f"--image {path}: there is no file there. Give the path of a picture file (a .jpg "
            f"or a .png, say). Nothing was loaded."
        )
    from transformers.image_utils import load_image

    try:
        picture = load_image(str(file.resolve()))
    except OSError as exc:
        raise ActuatorRefusal(
            f"--image {path} is not a picture a model can be shown ({exc}). Give a picture file "
            f"(a .jpg or a .png, say). Nothing was loaded."
        ) from exc
    return {"type": "image", "image": picture}


_IMPORTING = threading.Lock()
"""Held while :func:`_encoder` imports transformers, and only then. The server answers each request
on a thread of its own, and a thread that imports a name of transformers while another thread's
first import of the package is still running fails (``cannot import name``); once the package is
imported, threads import its names at once and none fails. The folder is read after, outside the
lock, so a read that hangs (a lost network mount) holds its own request alone."""


def _encoder(model: Path) -> Any:
    """What renders a conversation for the model folder ``model``, loaded: its processor when it
    holds one (:func:`chat_images`' rule for a folder), its tokenizer otherwise, the class
    :func:`~actuator.adapters.loading.loaders` gives. It is what ``transformers serve`` renders
    with (it loads ``AutoProcessor``, which is the tokenizer for a text model,
    ``cli/serving/model_manager.py:225-234``, and renders with it, ``chat_completion.py:139``) and
    what :func:`load_chat` renders with for the same folder. A LoRA adapter's folder is read
    through the model it goes onto (the one rule,
    :func:`~actuator.adapters.inference.transformers.adapter_base`): that model's configuration
    names the class, and the adapter's own tokenizer, where its run saved one beside it, is what
    loads. The server's chat routes reach transformers here first (:data:`_IMPORTING`)."""
    with _IMPORTING:
        import transformers  # noqa: F401 - the whole package, before any name of it

    from actuator.adapters.inference.transformers import adapter_base, model_config
    from actuator.adapters.loading import holds_processor, loaders

    config, _ = model_config(str(model))
    _, encoder = loaders(None, config, images=holds_processor(model))
    if (model / "tokenizer_config.json").is_file():
        return encoder.from_pretrained(str(model))
    base_info = adapter_base(str(model))
    if base_info is not None:
        return encoder.from_pretrained(base_info[0], revision=base_info[1])
    return encoder.from_pretrained(str(model))


def _reads_thinking(encoder: Any) -> bool:
    """Whether ``encoder``'s chat template reads :data:`THINKING`, by the template engine's own
    account of the variables a template uses: jinja2's ``find_undeclared_variables`` on the
    template as transformers compiles it, which is transformers' ``_get_template_variables``
    (5.15.1 ``utils/chat_template_utils.py:386-398``), the function its processor asks which
    keyword arguments a template reads before it renders (``processing_utils.py:2042-2049``).
    The template is the one rendered for a conversation with no tools: a single template as it
    is, of several the one named ``default`` (``processing_utils.py:2019-2026``,
    ``tokenization_utils_base.py:3252-3256``). No template reads nothing."""
    from transformers.utils.chat_template_utils import _get_template_variables

    template = encoder.chat_template
    if isinstance(template, dict):
        template = template.get("default")
    return THINKING in _get_template_variables(template)


def _trained_thinking(model: Path) -> bool | None:
    """The thinking setting the run whose export ``model`` is trained with:
    ``training.enable_thinking`` in the receipt beside the folder (a run's ``export-native`` sits
    beside its ``receipt.json``), as the trainer read back the recipe's value
    (``adapters/trl/readback.py``); ``None`` when no receipt is there, when the run's trainer
    recorded nothing, or when the run left the setting to the template."""
    from actuator.audit.receipt import RECEIPT_FILENAME, read_receipt

    receipt = model.parent / RECEIPT_FILENAME
    if not receipt.is_file():
        return None
    return (read_receipt(receipt).get("training") or {}).get("enable_thinking")


def thinking_of(artifact_dir: str | Path) -> tuple[bool, bool | None]:
    """``(offered, trained)`` for the model folder ``artifact_dir``: ``offered``, whether its chat
    template reads :data:`THINKING`, so thinking can be turned on or off for it (the template
    engine's own account, never the model's name); ``trained``, the setting its run trained with
    when it is a run's export whose run recorded one, else ``None``. The web app offers its
    Thinking switch from these, and both doors start from them (:func:`chosen_thinking`).
    Raises ``OSError`` when no model can be read there."""
    model = Path(artifact_dir)
    return _reads_thinking(_encoder(model)), _trained_thinking(model)


def chosen_thinking(
    model: str | Path, thinking: bool | None, offered: bool, trained: bool | None
) -> bool | None:
    """What a turn gives its chat template's :data:`THINKING`, or ``None`` for nothing (the
    template's own default): ``thinking`` when given, else ``trained``, the run's own setting, as
    training and the verdict gave it to the same template (:func:`thinking_of`); nothing where
    the template has no such switch (``offered`` false). A given ``thinking`` is refused there,
    since there is nothing for it to turn on or off: a template renders as if a variable it does
    not read were absent, so the reply would come back as if it had not been asked, without a
    word."""
    if thinking is not None and not offered:
        raise ActuatorRefusal(
            f"--{'' if thinking else 'no-'}thinking: {model}'s chat template has no thinking "
            f"switch (it reads no {THINKING}), so its thinking cannot be turned on or off. Chat "
            f"without --thinking or --no-thinking."
        )
    if not offered:
        return None
    return trained if thinking is None else thinking


def _set_longest(settings: Any, max_tokens: int | None) -> None:
    """Set the generation config ``settings``' longest reply: ``max_tokens`` when given, else the
    model's own raised to :data:`MAX_NEW_TOKENS_FLOOR` when it is shorter or unset, the floor
    transformers serve puts on the model's config (``cli/serving/utils.py:1150-1152``)."""
    if max_tokens is not None:
        settings.max_new_tokens = max_tokens
    elif settings.max_new_tokens is None or settings.max_new_tokens < MAX_NEW_TOKENS_FLOOR:
        settings.max_new_tokens = MAX_NEW_TOKENS_FLOOR


def _left(model: str | Path, config: Any, prompt: int, asked: int) -> int:
    """The longest reply ``model`` is asked for after a conversation that renders to ``prompt``
    tokens: ``asked``, or what is left of its context where that is less (``room``, the one rule of
    every generation here, which keeps the prompt whole). A conversation that fills the context is
    refused, before the model is asked."""
    from actuator.adapters.inference.transformers import NoRoom, room

    left = room(config, prompt, asked)
    if left < 1:
        then = "start a new one, or send a shorter message"
        raise NoRoom(model, config, "This conversation", prompt, then)
    return left


def _require_memory_window(memory_window_turns: Any) -> None:
    if (
        isinstance(memory_window_turns, bool)
        or not isinstance(memory_window_turns, int)
        or memory_window_turns < 1
    ):
        raise ActuatorRefusal(
            f"--memory-window {memory_window_turns}: give the recent turn window as a whole "
            f"number, 1 or more."
        )


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part["text"]
            for part in content
            if isinstance(part, Mapping)
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
        )
    return ""


def prepare_memory_messages(
    messages: list[dict[str, Any]],
    memory: EpisodicMemory,
    memory_window_turns: int,
) -> tuple[list[dict[str, Any]], str | None]:
    """Build a shallow-copied bounded prompt with recalled episodic memories.

    Leaves ``messages`` and ``memory`` untouched. Returns ``(model_messages, latest_user_text)``
    where ``latest_user_text`` is ``None`` when no user message exists in ``messages`` and ``""``
    when the latest user message has no text (for example, an empty or image-only turn).
    """
    _require_memory_window(memory_window_turns)
    idx = 0
    while idx < len(messages) and messages[idx].get("role") == "system":
        idx += 1
    system_msgs = [dict(m) for m in messages[:idx]]
    conv_msgs = [dict(m) for m in messages[idx:]]

    last_user_idx: int | None = None
    for pos in range(len(conv_msgs) - 1, -1, -1):
        if conv_msgs[pos].get("role") == "user":
            last_user_idx = pos
            break
    if last_user_idx is None:
        return [*system_msgs, *conv_msgs], None

    prior_msgs = conv_msgs[:last_user_idx]
    current_tail = conv_msgs[last_user_idx:]
    user_text = _extract_message_text(conv_msgs[last_user_idx].get("content"))

    user_positions = [i for i, m in enumerate(prior_msgs) if m.get("role") == "user"]
    if len(user_positions) > memory_window_turns:
        recent_prior = prior_msgs[user_positions[-memory_window_turns] :]
    else:
        recent_prior = prior_msgs

    recalled = (
        memory.recall(
            user_text,
            exclude_recent_turns=min(memory_window_turns, len(user_positions)),
        )
        if user_text.strip()
        else []
    )
    if recalled:
        formatted = memory.format_recalled(recalled)
        recalled_block = (
            "Recalled memory from prior turns (chronological; prefer CURRENT facts "
            "unless the user asks about prior values):\n"
            f"{formatted}"
        )
        if system_msgs:
            target_sys = dict(system_msgs[-1])
            existing_content = target_sys.get("content")
            if isinstance(existing_content, list):
                target_sys["content"] = [
                    *existing_content,
                    {"type": "text", "text": f"\n\n{recalled_block}"},
                ]
            elif isinstance(existing_content, str) and existing_content.strip():
                target_sys["content"] = f"{existing_content.rstrip()}\n\n{recalled_block}"
            else:
                target_sys["content"] = recalled_block
            system_msgs[-1] = target_sys
        else:
            system_msgs = [{"role": "system", "content": recalled_block}]

    return [*system_msgs, *recent_prior, *current_tail], user_text


def _make_answer_fn(
    model: Any,
    encoder: Any,
    model_dir: str | Path,
    *,
    images: bool,
    temperature: float | None,
    max_tokens: int | None,
    thinking: bool | None,
    adapter_active: bool | None = None,
    memory: EpisodicMemory | None = None,
    memory_window_turns: int = 6,
    kv_cache: str | None = None,
) -> Callable[[list[dict[str, Any]]], dict[str, Any]]:
    """Build an ``answer(messages)`` callable over ``model`` and ``encoder``."""
    if memory is not None:
        _require_memory_window(memory_window_turns)
    kv_mode: str | None = None
    if kv_cache is not None:
        from actuator.adapters.inference.kv_cache import (
            enable_compressed_kv_attention,
            normalize_kv_cache_mode,
        )

        kv_mode = normalize_kv_cache_mode(kv_cache)
        enable_compressed_kv_attention(model)

    from transformers import pipeline
    from transformers.utils.chat_template_utils import Chat

    from actuator.adapters.inference.transformers import context

    settings = copy.deepcopy(model.generation_config)
    if kv_mode is not None:
        settings.cache_implementation = None
        if hasattr(settings, "cache_config"):
            settings.cache_config = None
        settings.use_cache = True
    _set_longest(settings, max_tokens)
    if temperature == 0:
        # A temperature beside do_sample=False only draws generation's warning that it is unused.
        settings.do_sample = False
    elif temperature is not None:
        settings.do_sample, settings.temperature = True, temperature
    template = {THINKING: thinking} if thinking is not None and _reads_thinking(encoder) else {}
    if images:
        reply = pipeline("image-text-to-text", model=model, processor=encoder)
        rendering: dict[str, Any] = template
    else:
        reply = pipeline("text-generation", model=model, tokenizer=encoder)
        rendering = {"tokenizer_encode_kwargs": template}

    ends = context(model.config) < float("inf")

    def answer(messages: list[dict[str, Any]]) -> dict[str, Any]:
        prompt_messages = messages
        pending_user_text: str | None = None
        if memory is not None:
            prompt_messages, pending_user_text = prepare_memory_messages(
                messages, memory, memory_window_turns
            )
        turn = settings
        if ends:
            prompt = reply.preprocess(Chat(prompt_messages), **rendering)["input_ids"].shape[-1]
            left = _left(model_dir, model.config, prompt, settings.max_new_tokens)
            if left < settings.max_new_tokens:
                turn = copy.deepcopy(settings)
                turn.max_new_tokens = left
        toggle_off = adapter_active is False and hasattr(model, "disable_adapters")
        if adapter_active is True and hasattr(model, "enable_adapters"):
            model.enable_adapters()
        elif toggle_off:
            model.disable_adapters()
        try:
            # generate copies the config it is given (generation/utils.py:1798), so one serves every
            # turn; a new dict each turn, which the pipeline adds to (image_text_to_text.py:390-392).
            extra_gen: dict[str, Any] = {}
            if kv_mode is not None:
                from actuator.adapters.inference.kv_cache import (
                    CompressedKVCache,
                    cache_generate_kwarg,
                )

                extra_gen[cache_generate_kwarg(model)] = CompressedKVCache(
                    mode=kv_mode, model=model
                )
                extra_gen["cache_implementation"] = None
                extra_gen["use_cache"] = True
            if images:
                out = reply(
                    text=prompt_messages,
                    generate_kwargs={"generation_config": turn, **extra_gen},
                    **rendering,
                )
            else:
                out = reply(prompt_messages, generation_config=turn, **extra_gen, **rendering)
            msg = dict(out[0]["generated_text"][-1])
            limit = getattr(turn, "max_new_tokens", None)
            tok = getattr(encoder, "tokenizer", encoder)
            content = msg.get("content")
            if isinstance(limit, int) and limit > 0 and isinstance(content, str) and hasattr(tok, "encode"):
                try:
                    n_tok = len(tok.encode(content, add_special_tokens=False))
                except Exception:  # noqa: BLE001
                    n_tok = 0
                answer.last_truncated = limit if n_tok >= limit else None  # type: ignore[attr-defined]
            else:
                answer.last_truncated = None  # type: ignore[attr-defined]
            if memory is not None and pending_user_text is not None:
                memory.ingest_turn(pending_user_text, role="user")
            return msg
        finally:
            if toggle_off and hasattr(model, "enable_adapters"):
                model.enable_adapters()

    answer.last_truncated = None  # type: ignore[attr-defined]
    return answer


def load_chat(
    model_dir: str | Path,
    *,
    revision: str | None = None,
    base_revision: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    thinking: bool | None = None,
    images: bool = False,
    tokenizer: str | None = None,
    chat_template: str | None = None,
    model_args: Mapping[str, Any] | None = None,
    memory: EpisodicMemory | None = None,
    memory_window_turns: int = 6,
    kv_cache: str | None = None,
) -> Callable[[list[dict[str, Any]]], dict[str, Any]]:
    """``answer(messages) -> {"role": "assistant", "content": ...}`` for the model at
    ``model_dir``, or the Hub model it names at ``revision``. Raises ``OSError`` when no
    loadable model is there, and refuses a directory with no tokenizer or a tokenizer with no
    chat template, before the model's weights load.

    ``tokenizer``: where what renders a conversation loads from instead of the model's own place
    (``owner/repo@revision`` or a path, split by ``recipes.schema.hub_source``), as the run's
    measurement loads it (``adapters/trl/measure.py`` ``hub_source(spec["tokenizer"] or
    spec["model"])``).

    ``model_args``: a run's load options for the model's ``from_pretrained``, as the run's
    measurement passes them (``adapters/trl/measure._load``: they, with the dtype chat sets over
    them, as the measurement's dtype is set over them), and :func:`shared_options` of them to the
    configuration and the tokenizer.

    ``chat_template``: a run's chat template, as its receipt names the source preparation
    resolved (``owner/repo@commit`` or a path), cloned onto the model and its tokenizer once the
    model loads, as the run's measurement clones it onto the model the run started from before it
    scores it: that template's files resolved as the measurement resolves them
    (``adapters/trl/methods.pinned_snapshot``, the call ``appliance.template_source`` makes), and
    cloned by the measurement's own ``adapters/trl/measure._cloned`` (TRL's
    ``clone_chat_template``: the template, its tokens and end token, the embeddings resized). So
    ``actuator chat --compare`` talks to the original in the format its verdict scored it in.

    Generated with the model's own generation config, copied, its longest reply raised to
    :data:`MAX_NEW_TOKENS_FLOOR` when it gives a shorter one or none; ``max_tokens`` sets the
    longest reply; where the model's context has an end, either is cut to what the conversation, rendered as the pipeline renders it, leaves
    of it, and one that fills it is refused (:func:`_left`); ``temperature`` 0 decodes
    greedily, and above it the reply is sampled at that temperature (transformers'
    ``do_sample``). That config is handed to every turn, so the pipeline's own generation
    defaults (sampling at 0.7, 256 tokens: ``_default_generation_config`` of each pipeline, merged
    in ``pipelines/base.py:886-898``) never apply: a config given with the call is the one
    generation uses (``text_generation.py:399-401``, ``image_text_to_text.py:389-391``), its unset
    values filled from the model's own (``generation/utils.py:1806-1808``). ``thinking`` on or off
    is given to the chat template as :data:`THINKING` where the template reads it
    (:func:`chosen_thinking` decides what the caller passes): to the tokenizer's
    ``apply_chat_template`` through the text pipeline's ``tokenizer_encode_kwargs``
    (``text_generation.py:284-286``, ``:324``, ``:332-341``), and to the processor's through the
    image-text pipeline's own keyword arguments (``image_text_to_text.py:151``, ``:337-356``),
    each a variable of the template (``tokenization_utils_base.py:3107``,
    ``processing_utils.py:2173``). Where the template does not read it, it is not given: the
    processor would hand a variable its template does not read to the processor itself
    (``processing_utils.py:2044-2049``). ``None`` leaves the template's own default.

    The model and what encodes its input load with the classes
    :func:`~actuator.adapters.loading.loaders` gives for a load that belongs to no run, with the
    arguments transformers' pipeline gives them when it loads a model by name (``revision`` and
    ``dtype="auto"``, ``pipelines/__init__.py:1004-1040`` and ``pipelines/base.py:221-241``; the
    tokenizer with ``revision``, ``pipelines/__init__.py:507-516``), and the pipeline places the
    model as it places one it loads itself (``pipelines/base.py`` ``Pipeline.__init__``).
    Without ``images``: the text-generation pipeline over the model and its tokenizer, the
    classes that pipeline loads by name. With ``images`` (:func:`chat_images`): the
    image-text class and its processor, answering through the image-text-to-text pipeline,
    transformers' documented chat with such a model, where a user message's content may hold
    :func:`image_part` beside its text (``pipelines/image_text_to_text.py:74-104``); it hands
    the same generation settings over as ``generate_kwargs`` (``:159-179``) and returns the
    assistant's message in the same place (``:443-481``).

    A model named by its LoRA adapter alone (no ``config.json`` of its own) goes onto its
    original by the one rule (:func:`~actuator.adapters.inference.transformers.adapter_base`: a
    run's adapter onto the model its run started from, at the revision its receipt pinned, which
    the adapter configuration does not record; any other onto the base its configuration names),
    ``base_revision`` where that names none: its configuration and what encodes its input are the
    original's (the adapter's own tokenizer where its run saved one beside it), the original
    loads, the run's chat template is cloned onto it, and the adapter goes on as transformers
    puts it on once it has resolved the base (``load_adapter``, ``modeling_utils.py:4376-4383``).

    The returned ``answer`` sets ``answer.last_truncated`` after each reply: the longest reply it
    was allowed, where the reply reached it (``actuator chat`` says so), else ``None``.

    When ``memory`` (an :class:`~actuator.adapters.inference.episodic_memory.EpisodicMemory`) is
    supplied, each turn recalls relevant prior facts outside the last ``memory_window_turns``
    turns, passes a shallow-copied bounded prompt (keeping the caller's list untouched and letting
    :func:`_left` size against the bounded prompt), and ingests the user turn after generation.
    When ``kv_cache`` is ``"int4"`` or ``"int3"``, enables compressed KV attention on the loaded
    model and passes a fresh :class:`~actuator.adapters.inference.kv_cache.CompressedKVCache`
    into each turn's generation. When omitted (``None``), nothing changes and zero overhead is
    added."""
    if memory is not None:
        _require_memory_window(memory_window_turns)
    kv_mode: str | None = None
    if kv_cache is not None:
        from actuator.adapters.inference.kv_cache import normalize_kv_cache_mode

        kv_mode = normalize_kv_cache_mode(kv_cache)

    from actuator.adapters.inference.transformers import adapter_base, model_config
    from actuator.recipes.schema import hub_source

    source = str(model_dir)
    base_info = adapter_base(source, revision=revision)
    if tokenizer is not None:
        words, words_revision = hub_source(tokenizer)
    elif Path(source).is_dir() and (Path(source) / "tokenizer_config.json").is_file():
        words, words_revision = source, None
    elif base_info is not None:
        words, words_revision = base_info[0], base_info[1] or base_revision
    else:
        words, words_revision = source, revision
    if Path(words).is_dir():
        _require_tokenizer(words)

    from transformers import logging

    from actuator.adapters.loading import loaders

    logging.set_verbosity_error()  # load and generation notices are not replies
    logging.disable_progress_bar()
    shared = shared_options(model_args)
    if base_info is not None:
        config, _ = model_config(
            base_info[0],
            revision=base_info[1] if base_info[1] is not None else base_revision,
            **shared,
        )
    else:
        config, _ = model_config(source, revision=revision, **shared)
    model_class, encoder_class = loaders(None, config, images=images)
    encoder = encoder_class.from_pretrained(words, revision=words_revision, **shared)
    if encoder.chat_template is None and chat_template is None:
        raise _no_chat_template(model_dir)
    if base_info is not None:
        base_name, resolved_base_rev = base_info
        effective_base_rev = resolved_base_rev if resolved_base_rev is not None else base_revision
        model = model_class.from_pretrained(
            base_name, revision=effective_base_rev, **{**(model_args or {}), "dtype": "auto"}
        )
        if chat_template is not None:
            from actuator.adapters.trl.measure import _cloned
            from actuator.adapters.trl.methods import pinned_snapshot

            model = _cloned(model, encoder, str(pinned_snapshot(chat_template, ())))
        adapter_kw = {"revision": revision} if revision is not None else None
        model.load_adapter(source, adapter_kwargs=adapter_kw)
    else:
        model = model_class.from_pretrained(
            source, revision=revision, **{**(model_args or {}), "dtype": "auto"}
        )
        if chat_template is not None:
            from actuator.adapters.trl.measure import _cloned
            from actuator.adapters.trl.methods import pinned_snapshot

            model = _cloned(model, encoder, str(pinned_snapshot(chat_template, ())))
    model.eval()
    return _make_answer_fn(
        model,
        encoder,
        model_dir,
        images=images,
        temperature=temperature,
        max_tokens=max_tokens,
        thinking=thinking,
        memory=memory,
        memory_window_turns=memory_window_turns,
        kv_cache=kv_mode,
    )


def load_chat_adapter_compare(
    adapter_dir: str | Path,
    *,
    base_model: str,
    base_revision: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    thinking: bool | None = None,
    images: bool = False,
    original_tokenizer: str | None = None,
    chat_template: str | None = None,
    model_args: Mapping[str, Any] | None = None,
    kv_cache: str | None = None,
) -> tuple[
    Callable[[list[dict[str, Any]]], dict[str, Any]],
    Callable[[list[dict[str, Any]]], dict[str, Any]],
]:
    """Load a base model + LoRA adapter ONCE and return ``(answer_trained, answer_original)``.

    ``answer_trained`` runs with the adapter enabled and ``answer_original`` toggles it off via
    ``disable_adapters()``/``enable_adapters()``, avoiding a second copy of the base weights.
    """
    kv_mode: str | None = None
    if kv_cache is not None:
        from actuator.adapters.inference.kv_cache import normalize_kv_cache_mode

        kv_mode = normalize_kv_cache_mode(kv_cache)

    from actuator.adapters.inference.transformers import model_config
    from actuator.recipes.schema import hub_source

    source = str(adapter_dir)
    if Path(source).is_dir() and (Path(source) / "tokenizer_config.json").is_file():
        trained_words, trained_rev = source, None
    else:
        trained_words, trained_rev = base_model, base_revision
    if original_tokenizer is not None:
        orig_words, orig_rev = hub_source(original_tokenizer)
    else:
        orig_words, orig_rev = base_model, base_revision
    for path_candidate in (trained_words, orig_words):
        if Path(path_candidate).is_dir():
            _require_tokenizer(path_candidate)

    from transformers import logging

    from actuator.adapters.loading import loaders

    logging.set_verbosity_error()
    logging.disable_progress_bar()
    shared = shared_options(model_args)
    config, _ = model_config(base_model, revision=base_revision, **shared)
    model_class, encoder_class = loaders(None, config, images=images)
    trained_encoder = encoder_class.from_pretrained(trained_words, revision=trained_rev, **shared)
    orig_encoder = (
        trained_encoder
        if (orig_words, orig_rev) == (trained_words, trained_rev) and chat_template is None
        else encoder_class.from_pretrained(orig_words, revision=orig_rev, **shared)
    )
    if trained_encoder.chat_template is None and chat_template is None:
        raise _no_chat_template(adapter_dir)
    if orig_encoder.chat_template is None and chat_template is None:
        raise _no_chat_template(base_model)
    model = model_class.from_pretrained(
        base_model, revision=base_revision, **{**(model_args or {}), "dtype": "auto"}
    )
    if chat_template is not None:
        from actuator.adapters.trl.measure import _cloned
        from actuator.adapters.trl.methods import pinned_snapshot

        snap = str(pinned_snapshot(chat_template, ()))
        model = _cloned(model, orig_encoder, snap)
        if trained_encoder is not orig_encoder and trained_encoder.chat_template is None:
            trained_encoder.chat_template = orig_encoder.chat_template
    model.load_adapter(source)
    model.eval()
    answer = _make_answer_fn(
        model,
        trained_encoder,
        adapter_dir,
        images=images,
        temperature=temperature,
        max_tokens=max_tokens,
        thinking=thinking,
        adapter_active=True,
        kv_cache=kv_mode,
    )
    compare = _make_answer_fn(
        model,
        orig_encoder,
        base_model,
        images=images,
        temperature=temperature,
        max_tokens=max_tokens,
        thinking=thinking,
        adapter_active=False,
        kv_cache=kv_mode,
    )
    return answer, compare
