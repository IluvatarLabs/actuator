"""A conversation with a saved model, for ``actuator chat`` and the web app (zero-torch import)."""

from __future__ import annotations

import contextlib
import copy
import importlib
import sys
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from actuator.adapters import sparse_attn as sa
from actuator.adapters.inference import kv_cache as kvc
from actuator.adapters.inference.transformers import NoRoom, _gen_cache, adapter_base, named, room
from actuator.adapters.loading import (
    LoadSpec,
    holds_processor,
    load,
    load_config,
    load_tokenizer,
    loaders,
    without_adapter,
)
from actuator.adapters.mlx._peft import (
    is_mlx_adapter_dir,
    is_peft_adapter_dir,
    mlx_adapter_refusal,
    mlx_peft_ineligible_reason,
)
from actuator.errors import ActuatorRefusal
from actuator.modeling.probes import reads_thinking, render_chat

MAX_NEW_TOKENS_FLOOR = 1024
THINKING = "enable_thinking"
Source = tuple[str, str | None]  # a folder or Hub name, and its revision
_IMPORTING = threading.Lock()  # two first imports of transformers at once break each other


def require_settings(
    temperature: Any = None,
    max_tokens: Any = None,
    thinking: Any = None,
    kv_cache: Any = None,
    sparse_attention: Any = None,
) -> None:
    if temperature is not None and (
        isinstance(temperature, bool) or not isinstance(temperature, int | float) or temperature < 0
    ):
        raise ActuatorRefusal(f"--temperature {temperature}: give 0 or a positive number.")
    if max_tokens is not None and (type(max_tokens) is not int or max_tokens < 1):
        raise ActuatorRefusal(
            f"--max-tokens {max_tokens}: give an integer >= 1 (floor {MAX_NEW_TOKENS_FLOOR})."
        )
    if thinking is not None and not isinstance(thinking, bool):
        raise ActuatorRefusal(f"thinking {thinking!r}: pass --thinking, --no-thinking, or omit.")
    sa.normalize_sparse_attention(sparse_attention, kv_cache=kvc.normalize_kv_cache_mode(kv_cache))


def chat_images(
    model: str | Path,
    *,
    revision: str | None = None,
    image: bool = False,
    model_args: Mapping[str, Any] | None = None,
) -> bool:
    """Whether the chat takes pictures; asking for one of a text-only Hub model is refused."""
    if Path(model).is_dir():
        return holds_processor(model)
    if image:
        spec = LoadSpec(
            str(model),
            revision=revision,
            trust_remote_code=bool((model_args or {}).get("trust_remote_code", False)),
        )
        loaders(None, load_config(spec), images=True)
    return image


def image_part(path: str | Path) -> dict[str, Any]:
    file = Path(path).expanduser()
    if not file.is_file():
        raise ActuatorRefusal(f"--image {path}: file not found. Give a picture file (.jpg, .png).")
    from transformers.image_utils import load_image

    try:
        return {"type": "image", "image": load_image(str(file.resolve()))}
    except OSError as exc:
        raise ActuatorRefusal(f"--image {path} is not a readable picture ({exc}).") from exc


def thinking_of(artifact_dir: str | Path) -> tuple[bool, bool | None]:
    """``(whether the template has a thinking switch, how the run that made the model set it)``."""
    with _IMPORTING:
        importlib.import_module("transformers")
    from actuator.audit.receipt import RECEIPT_FILENAME, read_receipt

    model = Path(artifact_dir)
    encoder = load_tokenizer(LoadSpec(str(model), images=holds_processor(model)))
    receipt = model.parent / RECEIPT_FILENAME
    training = read_receipt(receipt).get("training") if receipt.is_file() else None
    return reads_thinking(encoder), (training or {}).get("enable_thinking")


def chosen_thinking(
    model: str | Path, thinking: bool | None, offered: bool, trained: bool | None
) -> bool | None:
    if thinking is not None and not offered:
        flag = "--thinking" if thinking else "--no-thinking"
        raise ActuatorRefusal(f"{flag}: {model}'s template has no {THINKING} switch.")
    return None if not offered else (trained if thinking is None else thinking)


@dataclass
class ChatSession:
    """One loaded chat model (PyTorch or MLX): streams replies with adapter on/off/default."""

    model: Any
    encoder: Any
    source: str | Path
    images: bool = False
    temperature: float | None = None
    max_tokens: int | None = None
    thinking: bool | None = None
    kv_cache: str | None = None
    sparse_attention: Any = None
    adapter: bool | None = None
    mlx: bool = False
    context_limit: int | None = None
    last_message: dict[str, Any] | None = None
    last_usage: dict[str, Any] | None = None
    last_truncated: int | None = None

    def __post_init__(self) -> None:
        self.kv_cache = kvc.normalize_kv_cache_mode(self.kv_cache)
        s = self.sparse_attention
        self.sparse_attention = sa.normalize_sparse_attention(s, kv_cache=self.kv_cache)

    def _adapter_ctx(self, on: bool | None) -> contextlib.AbstractContextManager[Any]:
        if on is not False or (
            not self.mlx and not getattr(self.model, "_hf_peft_config_loaded", False)
        ):
            return contextlib.nullcontext()
        if self.mlx:
            from actuator.adapters.mlx.harness_rl import BaseReferenceContext

            return BaseReferenceContext(self.model)
        return without_adapter(self.model)

    def _room_limit(self, prompt_len: int, asked: int) -> int:
        cfg = self.context_limit if self.mlx else self.model.config
        left = room(cfg, prompt_len, asked)
        if left < 1:
            raise NoRoom(
                self.source,
                cfg,
                "This conversation",
                prompt_len,
                "start a new one, or send a shorter message",
            )
        return left

    def stream(
        self,
        messages: list[dict[str, Any]],
        *,
        adapter: bool | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        thinking: bool | None = None,
        contexts: Sequence[Any] = (),
        cancel: threading.Event | None = None,
    ) -> Iterator[str]:
        """Stream the reply's text; ``contexts`` wrap generation and ``cancel`` stops it."""
        self.last_message = self.last_usage = self.last_truncated = None
        cancel = cancel or threading.Event()
        if cancel.is_set():
            return
        on = self.adapter if adapter is None else adapter
        heat = self.temperature if temperature is None else temperature
        asked = self.max_tokens if max_tokens is None else max_tokens
        think = self.thinking if thinking is None else thinking
        prefill = messages[-1].get("role") == "assistant"
        tokenizer = getattr(self.encoder, "tokenizer", self.encoder)
        started = time.monotonic()
        pieces: list[str] = []
        steps: list[float] = []
        ids: list[int] = []
        stopped = False
        if self.mlx:
            import mlx.core as mx
            from mlx_lm.generate import stream_generate
            from mlx_lm.sample_utils import make_sampler

            prompt = render_chat(
                self.encoder,
                messages,
                add_generation_prompt=not prefill,
                tokenize=True,
                thinking=think,
                template_kwargs={"continue_final_message": True} if prefill else None,
            )
            limit = self._room_limit(len(prompt), asked or MAX_NEW_TOKENS_FLOOR)
            sampler = make_sampler(temp=0.0 if heat is None else float(heat))
            with contextlib.ExitStack() as stack:
                try:
                    for ctx in (self._adapter_ctx(on), *contexts):
                        stack.enter_context(ctx)
                except ValueError as exc:
                    raise ActuatorRefusal(str(exc), code="mlx_adapter_format") from None
                for reply in stream_generate(
                    self.model, self.encoder, prompt, max_tokens=limit, sampler=sampler
                ):
                    if cancel.is_set():
                        break
                    steps.append(time.monotonic())
                    if reply.finish_reason == "stop":
                        stopped = True
                        continue
                    ids.append(int(reply.token))
                    if reply.text:
                        pieces.append(reply.text)
                        yield reply.text
            mx.clear_cache()
        else:
            import torch
            from transformers import StoppingCriteriaList, TextIteratorStreamer

            switch = {THINKING: think} if think is not None and reads_thinking(self.encoder) else {}
            inputs = self.encoder.apply_chat_template(
                messages,
                add_generation_prompt=not prefill,
                continue_final_message=prefill,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                **switch,
            ).to(self.model.device)
            if self.images:
                inputs = inputs.to(dtype=self.model.dtype)
            prompt = inputs["input_ids"][0].tolist()
            turn = copy.deepcopy(self.model.generation_config)
            cache: dict[str, Any] = {}
            built = _gen_cache(self.model, self.kv_cache, self.sparse_attention)
            if built is not None:
                turn.cache_implementation = turn.cache_config = None
                turn.use_cache = True
                cache[kvc.cache_generate_kwarg(self.model)] = built
            limit = self._room_limit(
                len(prompt), asked or max(turn.max_new_tokens or 0, MAX_NEW_TOKENS_FLOOR)
            )
            turn.max_new_tokens = limit
            if heat is not None:
                turn.do_sample = heat > 0
                turn.temperature = heat or turn.temperature
            streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
            dropped = threading.Event()
            errors: list[BaseException] = []

            def ends(_ids: Any, _scores: Any, **_kw: Any) -> bool:
                steps.append(time.monotonic())
                return dropped.is_set() or cancel.is_set()

            def work() -> None:
                try:
                    with torch.inference_mode(), contextlib.ExitStack() as stack:
                        for ctx in (self._adapter_ctx(on), *contexts):
                            stack.enter_context(ctx)
                        out = self.model.generate(
                            **inputs,
                            generation_config=turn,
                            streamer=streamer,
                            stopping_criteria=StoppingCriteriaList([ends]),
                            **cache,
                        )
                        ids.extend(out[0, len(prompt) :].tolist())
                except Exception as exc:
                    errors.append(exc)
                    streamer.end()

            worker = threading.Thread(target=work, daemon=True)
            worker.start()
            try:
                for piece in filter(None, streamer):
                    pieces.append(piece)
                    yield piece
            finally:
                dropped.set()
                worker.join()
            if errors and not cancel.is_set():
                raise errors[0]
            eos = turn.eos_token_id
            stopped = bool(ids) and ids[-1] in ({eos} if isinstance(eos, int) else set(eos or ()))
        spent = steps[-1] - steps[0] if len(steps) > 1 else 0.0
        self.last_usage = {
            "prompt_tokens": len(prompt),
            "completion_tokens": len(ids),
            "tokens_per_second": (len(ids) - 1) / spent if spent > 0 else None,
            "first_token_seconds": steps[0] - started if steps else None,
        }
        if limit and len(ids) >= limit and not stopped:
            self.last_truncated = limit
        text = "".join(pieces)
        if prefill:
            said = messages[-1]["content"]
            said = (
                said + text
                if isinstance(said, str)
                else [*said[:-1], {**said[-1], "text": said[-1]["text"] + text}]
            )
            self.last_message = {"role": "assistant", "content": said}
        elif not self.mlx and getattr(tokenizer, "response_template", None) is not None:
            self.last_message = tokenizer.parse_response(ids, prefix=prompt)
        else:
            self.last_message = {"role": "assistant", "content": text}

    def answer(self, messages: list[dict[str, Any]], **turn: Any) -> dict[str, Any]:
        for _ in self.stream(messages, **turn):
            pass
        return self.last_message or {"role": "assistant", "content": ""}

    __call__ = answer

    def close(self) -> None:
        self.model = self.encoder = None


def _tokenizer(asked: str | None, folder: str, model: Source) -> Source:
    from actuator.recipes.schema import hub_source

    if asked is not None:
        return hub_source(asked)
    return (folder, None) if (Path(folder) / "tokenizer_config.json").is_file() else model


def _require_template(session: ChatSession) -> None:
    if getattr(session.encoder, "chat_template", None) is None:
        raise ActuatorRefusal(
            f"{session.source}'s tokenizer has no chat template.",
            code="no_chat_template",
            remedies=({"choose": "model"},),
        )


def _open_mlx(
    sessions: Sequence[ChatSession],
    base: Source,
    adapter_dir: Path | None,
    *,
    chat_template: str | None,
) -> None:
    """Load one MLX base (+ optional MLX/PEFT adapter) for ``chat`` and 1-load ``--compare``."""
    first = sessions[0]
    checks = (
        (first.images, "MLX chat is text-only and cannot take --image"),
        (first.kv_cache is not None, "PyTorch --kv-cache is unavailable on MLX"),
        (first.sparse_attention is not None, "PyTorch --sparse-attention is unavailable on MLX"),
        (chat_template is not None, "custom chat_template cloning requires PEFT"),
        (find_spec("mlx_lm") is None, "mlx-lm is not installed"),
    )
    why = next((msg for bad, msg in checks if bad), "")
    if why:
        raise mlx_adapter_refusal(adapter_dir or named(base), why=why)
    from actuator.adapters.mlx.eval import _resolve_mlx_model, load_mlx_with_adapter

    model, base_tok, trained_tok, limit = load_mlx_with_adapter(
        Path(_resolve_mlx_model(named(base), adapter_path=adapter_dir)), adapter_dir
    )
    for session, tok in zip(sessions, (trained_tok, base_tok)):
        session.model = model
        session.encoder = tok
        session.mlx = True
        session.context_limit = limit
        _require_template(session)


def _use_mlx_fallback(
    first: ChatSession, model: Source, adapter_dir: Path | None, chat_template: str | None
) -> bool:
    if (
        sys.platform != "darwin"
        or find_spec("torch") is not None
        or find_spec("mlx_lm") is None
        or first.images
        or first.kv_cache is not None
        or first.sparse_attention is not None
        or chat_template is not None
    ):
        return False
    return adapter_dir is None or (
        is_peft_adapter_dir(adapter_dir)
        and mlx_peft_ineligible_reason(
            named(model), adapter_dir, read_hub=True, check_platform=True
        )
        is None
    )


def _open(
    sessions: Sequence[ChatSession],
    model: Source,
    tokenizers: Sequence[Source],
    *,
    adapter: Source | None,
    chat_template: str | None,
    model_args: Mapping[str, Any] | None,
) -> None:
    """Load ``model`` once, with its adapter, and each session's tokenizer."""
    adapter_dir = Path(adapter[0]) if adapter is not None else None
    if (adapter_dir is not None and is_mlx_adapter_dir(adapter_dir)) or _use_mlx_fallback(
        sessions[0], model, adapter_dir, chat_template
    ):
        _open_mlx(sessions, model, adapter_dir, chat_template=chat_template)
        return
    from transformers import logging as hf_logging

    for name, _ in tokenizers:
        if Path(name).is_dir() and not (Path(name) / "tokenizer_config.json").is_file():
            raise ActuatorRefusal(f"{name} holds no tokenizer (no tokenizer_config.json).")
    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
    args = dict(model_args or {})
    spec = LoadSpec(
        model[0],
        revision=model[1],
        images=sessions[0].images,
        device="auto",
        adapter=adapter and adapter[0],
        adapter_revision=adapter and adapter[1],
        trust_remote_code=bool(args.pop("trust_remote_code", False)),
        pad_to_eos=False,
        options={**args, "dtype": "auto"},
    )
    for session, (name, revision) in zip(sessions, tokenizers, strict=True):
        session.encoder = load_tokenizer(replace(spec, tokenizer=name, tokenizer_revision=revision))
        if chat_template is None:
            _require_template(session)
    encoder = sessions[-1].encoder

    def dress(loaded_model: Any, tokenizer: Any) -> Any:
        from actuator.adapters.trl.measure import _cloned
        from actuator.adapters.trl.methods import pinned_snapshot

        return _cloned(loaded_model, tokenizer, str(pinned_snapshot(str(chat_template), ())))

    dressed = None if chat_template is None else dress
    loaded = load(spec, tokenizer=encoder, spread="disk", dress=dressed).model
    if sessions[0].kv_cache is not None:
        kvc.enable_compressed_kv_attention(loaded)
    if sessions[0].sparse_attention is not None:
        sa.enable_sparse_attention(loaded, sessions[0].sparse_attention, mode="eval")
    for session in sessions:
        session.model = loaded.eval()
        session.encoder.chat_template = session.encoder.chat_template or encoder.chat_template


def load_chat(
    model_dir: str | Path,
    *,
    revision: str | None = None,
    base_revision: str | None = None,
    tokenizer: str | None = None,
    chat_template: str | None = None,
    model_args: Mapping[str, Any] | None = None,
    **settings: Any,
) -> ChatSession:
    """A session on a saved model or adapter; ``settings`` are :class:`ChatSession`'s own."""
    source = str(model_dir)
    base = adapter_base(source, revision=revision)
    if base is None and is_mlx_adapter_dir(Path(source)):
        raise mlx_adapter_refusal(source, why="base model could not be determined")
    session = ChatSession(None, None, model_dir, **settings)
    model = (source, revision) if base is None else (base[0], base[1] or base_revision)
    _open(
        [session],
        model,
        [_tokenizer(tokenizer, source, model)],
        adapter=None if base is None else (source, revision),
        chat_template=chat_template,
        model_args=model_args,
    )
    return session


def load_chat_adapter_compare(
    adapter_dir: str | Path,
    *,
    base_model: str,
    base_revision: str | None = None,
    original_tokenizer: str | None = None,
    chat_template: str | None = None,
    model_args: Mapping[str, Any] | None = None,
    **settings: Any,
) -> tuple[ChatSession, ChatSession]:
    """``(trained, original)`` sessions over one loaded base: adapter on in the first, off in the
    second."""
    folder = str(adapter_dir)
    base = (base_model, base_revision)
    trained = ChatSession(None, None, adapter_dir, adapter=True, **settings)
    original = replace(trained, source=base_model, adapter=False)
    _open(
        [trained, original],
        base,
        [_tokenizer(None, folder, base), _tokenizer(original_tokenizer, base_model, base)],
        adapter=(folder, None),
        chat_template=chat_template,
        model_args=model_args,
    )
    return trained, original
