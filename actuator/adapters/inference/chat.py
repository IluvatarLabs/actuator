"""A conversation with a saved model, for ``actuator chat`` and the web app.

``torch`` and ``transformers`` are imported inside functions so importing this module
loads no ML stack.
"""

from __future__ import annotations

import copy
import importlib
import logging
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = [
    "MAX_NEW_TOKENS_FLOOR",
    "THINKING",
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
THINKING = "enable_thinking"
_LOGGER = logging.getLogger(__name__)
_IMPORTING = threading.Lock()

_LOAD_CHAT_OPT_DEFAULTS: dict[str, Any] = {
    "tokenizer": None,
    "chat_template": None,
    "model_args": None,
    "kv_cache": None,
}
_COMPARE_OPT_DEFAULTS: dict[str, Any] = {
    "original_tokenizer": None,
    "chat_template": None,
    "model_args": None,
    "kv_cache": None,
}


def _parse_options(
    fn_name: str, defaults: Mapping[str, Any], options: Mapping[str, Any]
) -> dict[str, Any]:
    unknown = sorted(set(options) - set(defaults))
    if unknown:
        raise TypeError(f"{fn_name}() got unexpected keyword argument(s): {', '.join(unknown)}")
    return {**defaults, **options}


def mps_available() -> bool:
    """Whether torch can use this Mac's GPU."""
    import torch

    return bool(torch.backends.mps.is_available())


def _require_tokenizer(model_dir: str | Path) -> None:
    if not (Path(model_dir) / "tokenizer_config.json").is_file():
        raise ActuatorRefusal(
            f"{model_dir} holds no tokenizer (no tokenizer_config.json), so nothing can turn "
            "a message into the model's input. Give a run's export-native directory, which "
            "saves the tokenizer beside the weights."
        )


def require_settings(
    temperature: Any = None, max_tokens: Any = None, thinking: Any = None, kv_cache: Any = None
) -> None:
    """Refuse invalid reply settings before any model loads."""
    if temperature is not None and (
        isinstance(temperature, bool) or not isinstance(temperature, int | float) or temperature < 0
    ):
        raise ActuatorRefusal(
            f"--temperature {temperature}: give 0 for the most likely reply, or a number "
            "above 0 (0.7, say) for varied ones; leave it out for the model's own."
        )
    if max_tokens is not None and (
        isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1
    ):
        raise ActuatorRefusal(
            f"--max-tokens {max_tokens}: give the longest reply as a number of tokens, 1 "
            f"or more; leave it out for the model's own (at least {MAX_NEW_TOKENS_FLOOR} where its "
            "context has room)."
        )
    if thinking is not None and not isinstance(thinking, bool):
        raise ActuatorRefusal(
            f"thinking {thinking!r}: thinking is on (--thinking) or off (--no-thinking); leave "
            "it out for the model's own."
        )
    if kv_cache is not None:
        from actuator.adapters.inference.kv_cache import normalize_kv_cache_mode

        normalize_kv_cache_mode(kv_cache)


def _no_chat_template(model_dir: str | Path) -> ActuatorRefusal:
    return ActuatorRefusal(
        f"{model_dir}'s tokenizer has no chat template, so a conversation has no "
        "defined format for this model (a base model, not an instruction-tuned one).",
        code="no_chat_template",
        remedies=({"choose": "model"},),
    )


def shared_options(model_args: Mapping[str, Any] | None) -> dict[str, Any]:
    """Extract load options shared by config and tokenizer (``trust_remote_code``)."""
    return {key: model_args[key] for key in ("trust_remote_code",) if key in (model_args or {})}


def chat_images(
    model: str | Path,
    *,
    revision: str | None = None,
    image: bool = False,
    model_args: Mapping[str, Any] | None = None,
) -> bool:
    """Whether a chat loads ``model`` for images."""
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
    """Open and validate an image file as a Transformers multimodal chat message part."""
    file = Path(path).expanduser()
    if not file.is_file():
        raise ActuatorRefusal(
            f"--image {path}: there is no file there. Give the path of a picture file (a .jpg "
            "or a .png, say). Nothing was loaded."
        )
    from transformers.image_utils import load_image

    try:
        picture = load_image(str(file.resolve()))
    except OSError as exc:
        raise ActuatorRefusal(
            f"--image {path} is not a picture a model can be shown ({exc}). Give a picture file "
            "(a .jpg or a .png, say). Nothing was loaded."
        ) from exc
    return {"type": "image", "image": picture}


def _encoder(model: Path) -> Any:
    """Load the processor or tokenizer for local model folder ``model``."""
    with _IMPORTING:
        importlib.import_module("transformers")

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
    from transformers.utils.chat_template_utils import _get_template_variables

    template = encoder.chat_template
    if isinstance(template, dict):
        template = template.get("default")
    return THINKING in _get_template_variables(template)


def _trained_thinking(model: Path) -> bool | None:
    from actuator.audit.receipt import RECEIPT_FILENAME, read_receipt

    receipt = model.parent / RECEIPT_FILENAME
    if not receipt.is_file():
        return None
    return (read_receipt(receipt).get("training") or {}).get("enable_thinking")


def thinking_of(artifact_dir: str | Path) -> tuple[bool, bool | None]:
    """Return ``(offered, trained)`` thinking capabilities for ``artifact_dir``."""
    model = Path(artifact_dir)
    return _reads_thinking(_encoder(model)), _trained_thinking(model)


def chosen_thinking(
    model: str | Path, thinking: bool | None, offered: bool, trained: bool | None
) -> bool | None:
    """Resolve the ``enable_thinking`` template argument or refuse unsupported overrides."""
    if thinking is not None and not offered:
        raise ActuatorRefusal(
            f"--{'' if thinking else 'no-'}thinking: {model}'s chat template has no thinking "
            f"switch (it reads no {THINKING}), so its thinking cannot be turned on or off. Chat "
            "without --thinking or --no-thinking."
        )
    if not offered:
        return None
    return trained if thinking is None else thinking


def _set_longest(settings: Any, max_tokens: int | None) -> None:
    if max_tokens is not None:
        settings.max_new_tokens = max_tokens
    elif settings.max_new_tokens is None or settings.max_new_tokens < MAX_NEW_TOKENS_FLOOR:
        settings.max_new_tokens = MAX_NEW_TOKENS_FLOOR


def _left(model: str | Path, config: Any, prompt: int, asked: int) -> int:
    from actuator.adapters.inference.transformers import NoRoom, room

    left = room(config, prompt, asked)
    if left < 1:
        raise NoRoom(
            model, config, "This conversation", prompt, "start a new one, or send a shorter message"
        )
    return left


def _clone_chat_template(model: Any, encoder: Any, chat_template: str) -> Any:
    from actuator.adapters.trl.measure import _cloned
    from actuator.adapters.trl.methods import pinned_snapshot

    return _cloned(model, encoder, str(pinned_snapshot(chat_template, ())))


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
    kv_cache: str | None = None,
) -> Callable[[list[dict[str, Any]]], dict[str, Any]]:
    """Build an ``answer(messages)`` callable over ``model`` and ``encoder``."""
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
        settings.do_sample = False
    elif temperature is not None:
        settings.do_sample = True
        settings.temperature = temperature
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
                    text=messages,
                    generate_kwargs={"generation_config": turn, **extra_gen},
                    **rendering,
                )
            else:
                out = reply(messages, generation_config=turn, **extra_gen, **rendering)
            msg = dict(out[0]["generated_text"][-1])
            limit = getattr(turn, "max_new_tokens", None)
            tok = getattr(encoder, "tokenizer", encoder)
            content = msg.get("content")
            if (
                isinstance(limit, int)
                and limit > 0
                and isinstance(content, str)
                and hasattr(tok, "encode")
            ):
                try:
                    n_tok = len(tok.encode(content, add_special_tokens=False))
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    _LOGGER.debug("Truncation token count failed: %s", exc)
                    n_tok = 0
                setattr(answer, "last_truncated", limit if n_tok >= limit else None)
            else:
                setattr(answer, "last_truncated", None)
            return msg
        finally:
            if toggle_off and hasattr(model, "enable_adapters"):
                model.enable_adapters()

    setattr(answer, "last_truncated", None)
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
    **options: Any,
) -> Callable[[list[dict[str, Any]]], dict[str, Any]]:
    """Return ``answer(messages) -> {"role": "assistant", "content": ...}`` for ``model_dir``.

    Supported keyword options: ``tokenizer``, ``chat_template``, ``model_args``, ``kv_cache``.
    """
    opts = _parse_options("load_chat", _LOAD_CHAT_OPT_DEFAULTS, options)
    tokenizer = opts["tokenizer"]
    chat_template = opts["chat_template"]
    model_args = opts["model_args"]
    kv_cache = opts["kv_cache"]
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
        words = source
        words_revision = None
    elif base_info is not None:
        words = base_info[0]
        words_revision = base_info[1] or base_revision
    else:
        words = source
        words_revision = revision
    if Path(words).is_dir():
        _require_tokenizer(words)

    from transformers import logging as hf_logging

    from actuator.adapters.loading import loaders

    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
    shared = shared_options(model_args)
    if base_info is not None:
        effective_base_rev = base_info[1] if base_info[1] is not None else base_revision
        config, _ = model_config(base_info[0], revision=effective_base_rev, **shared)
    else:
        effective_base_rev = None
        config, _ = model_config(source, revision=revision, **shared)
    model_class, encoder_class = loaders(None, config, images=images)
    encoder = encoder_class.from_pretrained(words, revision=words_revision, **shared)
    if encoder.chat_template is None and chat_template is None:
        raise _no_chat_template(model_dir)

    load_src = base_info[0] if base_info is not None else source
    load_rev = effective_base_rev if base_info is not None else revision
    model = model_class.from_pretrained(
        load_src, revision=load_rev, **{**(model_args or {}), "dtype": "auto"}
    )
    if chat_template is not None:
        model = _clone_chat_template(model, encoder, chat_template)
    if base_info is not None:
        model.load_adapter(
            source, adapter_kwargs={"revision": revision} if revision is not None else None
        )
    model.eval()
    return _make_answer_fn(
        model,
        encoder,
        model_dir,
        images=images,
        temperature=temperature,
        max_tokens=max_tokens,
        thinking=thinking,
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
    **options: Any,
) -> tuple[
    Callable[[list[dict[str, Any]]], dict[str, Any]],
    Callable[[list[dict[str, Any]]], dict[str, Any]],
]:
    """Load a base model + LoRA adapter once and return ``(answer_trained, answer_original)``.

    Supported keyword options: ``original_tokenizer``, ``chat_template``, ``model_args``, ``kv_cache``.
    """
    opts = _parse_options("load_chat_adapter_compare", _COMPARE_OPT_DEFAULTS, options)
    original_tokenizer = opts["original_tokenizer"]
    chat_template = opts["chat_template"]
    model_args = opts["model_args"]
    kv_cache = opts["kv_cache"]
    kv_mode: str | None = None
    if kv_cache is not None:
        from actuator.adapters.inference.kv_cache import normalize_kv_cache_mode

        kv_mode = normalize_kv_cache_mode(kv_cache)

    from actuator.adapters.inference.transformers import model_config
    from actuator.recipes.schema import hub_source

    source = str(adapter_dir)
    if Path(source).is_dir() and (Path(source) / "tokenizer_config.json").is_file():
        trained_words = source
        trained_rev = None
    else:
        trained_words = base_model
        trained_rev = base_revision
    orig_words, orig_rev = (
        hub_source(original_tokenizer)
        if original_tokenizer is not None
        else (base_model, base_revision)
    )
    for path_candidate in (trained_words, orig_words):
        if Path(path_candidate).is_dir():
            _require_tokenizer(path_candidate)

    from transformers import logging as hf_logging

    from actuator.adapters.loading import loaders

    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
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
        model = _clone_chat_template(model, orig_encoder, chat_template)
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
