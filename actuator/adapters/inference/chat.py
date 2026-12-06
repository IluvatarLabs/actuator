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

``ChatServer`` keeps one model warm for a caller that answers turn after turn (the web app):
one ``transformers serve`` child per artifact, transformers' own OpenAI-compatible server.
Neither is a serving engine of Actuator's own. Both answer as the model was trained, by
default: with its own generation config (its sampling, and its longest reply, never shorter
than ``transformers serve``'s own floor, :data:`MAX_NEW_TOKENS_FLOOR`), and with the thinking
setting its run trained with (:func:`thinking_of`), else its chat template's own default. Where
the model's context has an end (``inference.transformers.context``), neither asks for a reply
longer than the conversation leaves of it (:func:`_left`); every other model is asked as
``transformers serve`` asks it, with no length measured first. Three settings override those: a
temperature (0 decodes greedily, as the appliance's evaluation does), a longest reply and
thinking on or off, which :func:`require_settings` checks for ``actuator chat`` and for
``ChatServer.reply`` alike. torch and transformers are imported inside the
functions, so importing this module loads no ML stack.
"""

from __future__ import annotations

import copy
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, install_command

__all__ = [
    "MAX_NEW_TOKENS_FLOOR",
    "THINKING",
    "ChatServer",
    "chat_images",
    "chosen_thinking",
    "image_part",
    "load_chat",
    "load_chat_adapter_compare",
    "mps_available",
    "require_settings",
    "thinking_of",
]

MAX_NEW_TOKENS_FLOOR = 1024
"""The longest reply, in tokens, when the model's own generation config gives a shorter one or
none and the caller asks for no other (``--max-tokens``): ``transformers serve``'s own floor,
which it applies to a copy of the model's generation config for every turn (transformers 5.15.1
``cli/serving/utils.py:1150-1152``), so both doors stop a reply at one length; a reply with less
than that left of the model's context stops where the context ends (:func:`_left`)."""

THINKING = "enable_thinking"
"""The chat template variable that turns a reasoning model's thinking on or off: the one
``training.enable_thinking`` gives the template in training (TRL's ``chat_template_kwargs``)
and the verdict gives it when both models answer."""

START_TIMEOUT = 600
"""Seconds a ``ChatServer`` child has to load the model and answer its health route: vLLM's own
wait for an engine to come up (``VLLM_ENGINE_READY_TIMEOUT_S``, 600 by default; vLLM 0.30.0
``envs.py:798-800``)."""

# The child listens on loopback only; a proxy from the environment must not carry those requests.
_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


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


def require_settings(temperature: Any = None, max_tokens: Any = None, thinking: Any = None) -> None:
    """Refuse a reply's settings before any model is asked with them: a temperature that is not
    a number of 0 or more, a longest reply that is not a whole number of tokens, 1 or more, and a
    thinking setting that is neither on nor off. Each may be left out (``None``): the model's
    own. The one check of both doors: ``actuator chat`` makes it before it loads a model, and
    :meth:`ChatServer.reply` before it asks its model server. The words name ``actuator chat``'s
    flags; the Job API's ``temperature``, ``max_tokens`` and ``thinking`` are the same three
    settings."""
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
    word. Both doors ask it: ``actuator chat``, before any model loads, and
    :meth:`ChatServer.reply`."""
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
) -> Callable[[list[dict[str, Any]]], dict[str, Any]]:
    """Build an ``answer(messages)`` callable over ``model`` and ``encoder``."""
    from transformers import pipeline
    from transformers.utils.chat_template_utils import Chat

    from actuator.adapters.inference.transformers import context

    settings = copy.deepcopy(model.generation_config)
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
        turn = settings
        if ends:
            prompt = reply.preprocess(Chat(messages), **rendering)["input_ids"].shape[-1]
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
            if images:
                out = reply(text=messages, generate_kwargs={"generation_config": turn}, **rendering)
            else:
                out = reply(messages, generation_config=turn, **rendering)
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

    Generated as ``transformers serve`` generates a turn for :class:`ChatServer`
    (``cli/serving/utils.py:1149-1157``, ``chat_completion.py:347-348``): with the model's own
    generation config, copied, its longest reply raised to :data:`MAX_NEW_TOKENS_FLOOR` when it
    gives a shorter one or none; ``max_tokens`` sets the longest reply; where the model's context
    has an end, either is cut to what the conversation, rendered as the pipeline renders it, leaves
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
    was allowed, where the reply reached it (``actuator chat`` says so), else ``None``."""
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
) -> tuple[
    Callable[[list[dict[str, Any]]], dict[str, Any]],
    Callable[[list[dict[str, Any]]], dict[str, Any]],
]:
    """Load a base model + LoRA adapter ONCE and return ``(answer_trained, answer_original)``.

    ``answer_trained`` runs with the adapter enabled and ``answer_original`` toggles it off via
    ``disable_adapters()``/``enable_adapters()``, avoiding a second copy of the base weights.
    """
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
    )
    return answer, compare


class ChatServer:
    """One warm ``transformers serve`` child for the model at ``artifact_dir``.

    The constructor reads the model folder (its tokenizer or processor, its configuration and
    generation config, its run's thinking setting) and starts nothing; :meth:`start` starts the
    child on a free loopback port and returns once its health route answers, so a caller that
    starts it under a lock others wait on reads the folder, which can hang (a lost network
    mount), outside it. ``transformers serve MODEL`` loads the model before it listens, so the
    model is loaded once, in :meth:`start` (a child still loading after :data:`START_TIMEOUT` is
    stopped).
    ``reply(messages)`` returns what ``actuator chat --json`` prints,
    ``{"message": {"role": "assistant", "content": ...}}``, and refuses a turn the child fails
    with the child's own reason. ``close()`` stops the child.
    """

    def __init__(self, artifact_dir: str | Path) -> None:
        model = Path(artifact_dir).resolve()
        _require_tokenizer(model)
        if "@" in model.name:
            raise ActuatorRefusal(
                f"{model} cannot be opened for chat: the model server reads what follows an @ in "
                f"a model's name as a version on the Hugging Face Hub. Rename the folder without "
                f"the @, then chat again."
            )
        from transformers import GenerationConfig, logging
        from transformers.utils import is_serve_available

        from actuator.adapters.inference.transformers import model_config

        if not is_serve_available():
            raise ActuatorRefusal(
                "chat needs the packages transformers serve runs on (fastapi, uvicorn, openai), "
                f"which the [trl] extra installs: {install_command('trl')}"
            )
        logging.set_verbosity_error()
        encoder = _encoder(model)  # what the model server renders with
        if encoder.chat_template is None:
            raise _no_chat_template(model)
        self._model = model
        # What a turn is measured with before the model server is asked (_prompt), where the
        # model's context has an end.
        self._encoder, self._config = encoder, model_config(str(model))[0]
        # (offered, trained), as thinking_of reads them, for each turn's chosen_thinking.
        self._thinking = (_reads_thinking(encoder), _trained_thinking(model))
        # The generation config the model server's model holds, read as transformers' own load
        # reads it (generation/utils.py:420-442): generation_config.json, else the generation
        # settings of config.json. reply sends it where a temperature must turn sampling on.
        try:
            self._generation = GenerationConfig.from_pretrained(str(model))
        except OSError:
            self._generation = GenerationConfig.from_pretrained(
                str(model), config_file_name="config.json", _from_model_config=True
            )

    def start(self) -> None:
        """Start the model server for the folder the constructor read, and return once it
        answers its health route; refused, with its reason, when it stops or is still loading
        after :data:`START_TIMEOUT`."""
        model = self._model
        with socket.socket() as probe:  # a port the system says is free; the child binds it
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        # The child's log (uvicorn prints a line per request) goes to a file, not a pipe that
        # would fill and stall it; its last line is the reason when it fails to start.
        self._log = tempfile.TemporaryFile()  # noqa: SIM115 - the child's until close()
        # transformers serve reads what follows an @ in its model argument as a Hub revision
        # (serving/model_manager.py process_model_name, then split("@", 1)), and a cloud drive's
        # folder holds one (GoogleDrive-<email>), so the child runs in the model's parent folder
        # and is given the model folder's own name, which the check above keeps free of @.
        self._child = subprocess.Popen(
            [sys.executable, "-m", "transformers.cli.transformers", "serve", model.name,
             "--host", "127.0.0.1", "--port", str(port)],
            cwd=model.parent, stdout=self._log, stderr=subprocess.STDOUT,
            # The transformers CLI otherwise asks PyPI for a newer release once a day.
            env={**os.environ, "HF_HUB_DISABLE_UPDATE_CHECK": "1"},
        )
        deadline = time.monotonic() + START_TIMEOUT
        while True:
            if self._child.poll() is not None:
                reason = self._last_line() or f"exit {self._child.returncode}"
                self.close()
                raise ActuatorRefusal(
                    f"{model} could not be loaded for chat; the model server stopped: {reason}"
                )
            if time.monotonic() > deadline:
                ends = self._last_line()
                self.close()
                raise ActuatorRefusal(
                    f"{model} was still loading for chat after {START_TIMEOUT} seconds, so its "
                    f"model server was stopped{f' (its log ends: {ends})' if ends else ''}. "
                    f"Chat again to retry."
                )
            try:
                with _LOCAL.open(f"{self.url}/health", timeout=5):
                    break
            except OSError:  # not listening yet (refused), or not healthy yet (an HTTP error)
                time.sleep(0.5)

    def reply(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        thinking: bool | None = None,
    ) -> dict[str, dict[str, str]]:
        """The model's next turn after ``messages``, with the settings ``load_chat`` takes. ``None``
        is the model's own: a setting left out is not sent, and transformers serve then uses the
        model's generation config, its longest reply raised to its floor
        (``cli/serving/utils.py:1149-1152``), as ``load_chat`` does; ``temperature`` 0 turns
        sampling off (``:1154-1157``); ``max_tokens`` sets the longest reply
        (``chat_completion.py:347-348``). Where the model's context has an end, at which
        transformers serve does not look, and the conversation leaves less than that reply of it,
        what is left is sent as ``max_tokens``; a conversation that fills it is refused
        (:func:`_left`). A temperature above 0 samples at it, as ``load_chat`` does: transformers
        serve sets only the temperature (``:1154-1157``), which a model's
        config that does not sample leaves unused (greedy unless ``do_sample`` is true,
        ``generation/configuration_utils.py:550-561``), so for such a model the turn also sends
        the request's ``generation_config``, which serve takes in place of the model's config
        (``utils.py:1147-1148``): the model's own config with ``do_sample`` on, and serve's floor,
        which it puts only on the model's config, when no longest reply is given.
        Thinking is :func:`chosen_thinking`'s, on this model's template and its run's setting,
        sent as the template's :data:`THINKING` in the request's ``chat_template_kwargs``, which
        transformers serve gives the template (``chat_completion.py:134-148``). Settings
        :func:`require_settings` or :func:`chosen_thinking` refuses are refused before the model
        server is asked; a turn the model server fails is refused with the server's own reason."""
        require_settings(temperature, max_tokens, thinking)
        body: dict[str, Any] = {"messages": messages}
        if temperature is not None:
            body["temperature"] = temperature
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if temperature is not None and temperature > 0 and self._generation.do_sample is not True:
            sampling = copy.deepcopy(self._generation)
            sampling.do_sample = True
            _set_longest(sampling, max_tokens)
            body["generation_config"] = sampling.to_json_string(ignore_metadata=True)
        chosen = chosen_thinking(self._model, thinking, *self._thinking)
        if chosen is not None:
            body["chat_template_kwargs"] = {THINKING: chosen}
        prompt = self._prompt(messages, body.get("chat_template_kwargs", {}))
        if prompt is not None:
            own = copy.deepcopy(self._generation)
            _set_longest(own, max_tokens)
            left = _left(self._model, self._config, prompt, own.max_new_tokens)
            if left < own.max_new_tokens:
                body["max_tokens"] = left
        request = urllib.request.Request(
            f"{self.url}/v1/chat/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with _LOCAL.open(request) as response:
                completion = json.load(response)
        except OSError as exc:  # an error answer (HTTPError), or no answer (URLError)
            raise ActuatorRefusal(
                f"the model did not reply: {self._failure(exc)}. Send the message again to "
                f"start the model afresh."
            ) from exc
        content = completion["choices"][0]["message"]["content"]
        return {"message": {"role": "assistant", "content": content}}

    def _prompt(self, messages: list[dict[str, str]], template: dict[str, Any]) -> int | None:
        """How many tokens the model server renders ``messages`` to: its own reading of them
        (``cli/serving/utils.py:1176-1248``; for a text model, or for one with a processor) through
        the same template (``chat_completion.py:139-148``). ``None`` where the model's context has
        no end, with nothing rendered, and where they do not render: the model server renders them
        the same way, and its reason is the one a turn is refused with."""
        from actuator.adapters.inference.transformers import context

        if context(self._config) == float("inf"):
            return None
        from transformers import PreTrainedTokenizerBase
        from transformers.cli.serving.utils import BaseHandler, Modality

        text = isinstance(self._encoder, PreTrainedTokenizerBase)
        try:
            turns = BaseHandler.get_processor_inputs_from_messages(
                messages, Modality.LLM if text else Modality.VLM
            )
            rendered = self._encoder.apply_chat_template(
                turns, add_generation_prompt=True, tokenize=True, return_dict=True,
                return_tensors="pt", **template,
            )
        except Exception:  # noqa: BLE001 - the model server's to refuse, above
            return None
        return int(rendered["input_ids"].shape[-1])

    def _failure(self, exc: OSError) -> str:
        """The model server's own reason for a failed turn: FastAPI's ``detail`` for a request
        it refused, else the last line of its log."""
        if isinstance(exc, urllib.error.HTTPError):
            try:
                return str(json.load(exc)["detail"])
            except (ValueError, KeyError, TypeError):
                # A generation that raises (out of memory, say) is answered with a bare 500
                # before its exception is logged (starlette 1.9.0 middleware/errors.py:180-186,
                # then uvicorn 0.54.0 protocols/http/httptools_impl.py:426), so wait for the log.
                time.sleep(0.5)
        return self._last_line() or str(exc)

    def _last_line(self) -> str:
        self._log.seek(0)
        lines = self._log.read().decode(errors="replace").strip().splitlines()
        return lines[-1] if lines else ""

    def close(self) -> None:
        """Stop the child: terminate, wait, kill if it does not exit."""
        if self._child.poll() is None:
            self._child.terminate()
            try:
                self._child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._child.kill()
                self._child.wait()
        self._log.close()
