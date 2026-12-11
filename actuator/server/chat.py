# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Warm in-process streaming chat and instant adapter-toggled Compare Chat.

Maintains a single warm base model in memory. When comparing a LoRA run against its base
model, toggles the adapter off (``disable_adapter()``) and on (``enable_adapter()``) on
the SAME loaded model — instant 0-second side-by-side comparison in 1x VRAM without
cold-reloading both models from disk on every turn.

Never locks users out of chatting with advisory or regressed runs so they can always
inspect behavior directly.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, as_refusal, plain_error

_IMAGE_PARTS = ("image_url", "input_image", "image")
USAGE_KEYS = ("prompt_tokens", "completion_tokens", "tokens_per_second", "first_token_seconds")
"""A reply's ``usage`` in the done event of both chat streams, per side: the prompt's tokens,
the reply's, the reply's tokens per second after its first (Ollama's ``eval_count /
eval_duration``), and the seconds until its first token; each ``None`` where not measured."""


def _carries_image(messages: Any) -> bool:
    if not isinstance(messages, list):
        return False
    return any(
        isinstance(part, dict) and part.get("type") in _IMAGE_PARTS
        for message in messages
        if isinstance(message, dict) and isinstance(message.get("content"), list)
        for part in message["content"]
    )


def _no_usage() -> dict[str, Any]:
    return dict.fromkeys(USAGE_KEYS)


def context_length(artifact: str | Path) -> int | None:
    """The context the model at ``artifact`` declares (its text configuration's
    ``max_position_embeddings``, else ``max_seq_len``: the length transformers' generation and
    vLLM read, ``adapters.inference.transformers.context``; an adapter's is its base's), or
    ``None`` where it declares none or cannot be read here (no transformers). A rotary model
    generates past it, so it is the length the model was made for, not a hard end."""
    try:
        from actuator.adapters.inference.transformers import model_config

        text = model_config(str(artifact))[0].get_text_config()
    except Exception:  # noqa: BLE001 - unreadable here is unknown, never a number
        return None
    declared = getattr(text, "max_position_embeddings", None) or getattr(text, "max_seq_len", None)
    return declared if isinstance(declared, int) and declared > 0 else None


def coded(exc: BaseException) -> dict[str, Any]:
    """A chat failure as the stream's ``error`` event carries it, ``{"code", "reason"}`` and,
    where the code has one, ``plain`` (``errors.plain``, the refusal record's sentence, said of a
    chat: its facts carry ``during``: ``chat``): a refusal's own code (``conversation_full`` for a
    conversation that fills the context), the code of a failure ``errors.plain_error`` names (out
    of memory, ...), else ``defect``."""
    from actuator.adapters.inference.transformers import NoRoom
    from actuator.errors import plain, refusal_record

    if isinstance(exc, NoRoom):
        code, reason, facts = "conversation_full", str(exc), {}
    elif isinstance(exc, ActuatorRefusal):
        code, reason, facts = exc.code or "refused", str(exc), dict(exc.facts or {})
    else:
        said = plain_error(exc)
        if said is None:
            return {"code": "defect", "reason": f"{type(exc).__name__}: {exc}"}
        record = refusal_record(exc)
        code, reason, facts = record["code"], said, dict(record.get("facts") or {})
    sentence = plain(code, {**facts, "during": "chat"})
    return {"code": code, "reason": reason, **({"plain": sentence} if sentence else {})}


def _refused(exc: ActuatorRefusal, code: str) -> ActuatorRefusal:
    return ActuatorRefusal(str(exc), code=code, facts=exc.facts, remedies=exc.remedies)


def _shown_pictures(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``messages`` with each picture part (``image_url``'s or ``input_image``'s ``data:`` URL)
    opened as the picture ``actuator chat --image`` shows a model (``image_part``'s form,
    ``{"type": "image", "image": ...}``, opened by transformers' ``load_image``). Only a ``data:``
    URL is read: a web address is not fetched for the model."""
    from transformers.image_utils import load_image

    shown = []
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            shown.append(message)
            continue
        parts = []
        for part in content:
            kind = part.get("type") if isinstance(part, dict) else None
            if kind == "image":
                raise ActuatorRefusal(
                    'A picture is sent as an "image_url" part holding a data: URL '
                    "(data:image/png;base64,...).",
                    code="image_unreadable",
                )
            if kind in ("image_url", "input_image"):
                given = part.get("image_url")
                url = given.get("url") if isinstance(given, dict) else given
                if not isinstance(url, str) or not url.startswith("data:image/"):
                    raise ActuatorRefusal(
                        "A picture is sent as a data: URL (data:image/png;base64,...); a web "
                        "address is not fetched.",
                        code="image_unreadable",
                    )
                try:
                    part = {"type": "image", "image": load_image(url)}
                except (OSError, ValueError) as exc:
                    raise ActuatorRefusal(
                        f"The picture could not be read ({' '.join(str(exc).split())[:200]}).",
                        code="image_unreadable",
                    ) from None
            parts.append(part)
        shown.append({**message, "content": parts})
    return shown


def _is_adapter_dir(path: Path) -> bool:
    return path.is_dir() and (path / "adapter_config.json").is_file()


def _is_steering_dir(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "steering.json").is_file()
        and (path / "steering.safetensors").is_file()
    )


def _is_reversible_surgery_dir(path: Path) -> bool:
    return _is_adapter_dir(path) and (
        (path / "surgery.json").is_file() or (path.parent / "surgery_summary.json").is_file()
    )


def _is_model_dir(path: Path) -> bool:
    return path.is_dir() and (
        (path / "config.json").is_file()
        or (path / "adapter_config.json").is_file()
        or _is_steering_dir(path)
    )


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _steering_info(path: Path) -> dict[str, Any] | None:
    """Return steering artifact metadata for ``path`` (or its parent run folder) if present."""
    from actuator.surgery.steer import STEERING_SCHEMA

    candidates = [path]
    if path.name in ("adapter", "export-adapter", "model", "export-native", "merged"):
        candidates.append(path.parent)
    for folder in candidates:
        if not _is_steering_dir(folder):
            continue
        meta = _read_json(folder / "steering.json")
        if meta is None or meta.get("schema") != STEERING_SCHEMA:
            continue
        raw_default = meta.get("default_strength", 1.0)
        default_strength = (
            float(raw_default)
            if isinstance(raw_default, (int, float)) and not isinstance(raw_default, bool)
            else 1.0
        )
        raw_layers = meta.get("layers")
        layers = [int(x) for x in raw_layers if isinstance(x, int) and not isinstance(x, bool)] if isinstance(raw_layers, list) else []
        return {
            "artifact": str(folder.resolve()),
            "preset": meta.get("preset") if isinstance(meta.get("preset"), str) else None,
            "default_strength": default_strength,
            "layers": layers,
            "model": meta.get("model") if isinstance(meta.get("model"), str) else None,
        }
    return None


def validate_chat_steering(raw: Any, *, allowed_root: Path) -> dict[str, Any] | None:
    """Validate optional chat ``steering`` payload and strictly confine ``artifact`` inside ``allowed_root``.

    Rejects non-finite/out-of-bounds strengths (outside ``[-3.0, 3.0]``), boolean strengths,
    relative ``..`` escapes, symlinks pointing outside ``allowed_root``, and paths that do not
    point to a real ``actuator.steering/v1`` artifact (``steering.safetensors`` + ``steering.json``).
    """
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ActuatorRefusal(
            "steering must be an object with 'artifact' and 'strength' in [-3.0, 3.0].",
            code="steering_invalid",
        )

    from actuator.surgery.steer import STEERING_SCHEMA, validate_steering_strength

    raw_strength = raw.get("strength", 1.0)
    if raw_strength is None:
        raw_strength = 1.0
    if isinstance(raw_strength, bool):
        raise ActuatorRefusal(
            "Steering strength must be a finite number in [-3.0, 3.0], not a boolean.",
            code="steering_invalid",
            facts={"strength": raw_strength},
        )
    strength = validate_steering_strength(raw_strength)

    raw_artifact = raw.get("artifact")
    if (
        not isinstance(raw_artifact, str)
        or not raw_artifact.strip()
        or any(ch in raw_artifact for ch in ("\x00", "\n", "\r"))
    ):
        raise ActuatorRefusal(
            "steering.artifact must be a non-empty path inside the server's runs directory.",
            code="steering_invalid",
        )

    root = Path(allowed_root).resolve()
    given = Path(raw_artifact.strip()).expanduser()
    candidate = given if given.is_absolute() else (root / given)
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        raise ActuatorRefusal(
            "Steering artifact was not found inside the server's runs directory.",
            code="steering_invalid",
        ) from None

    if not resolved.is_relative_to(root):
        raise ActuatorRefusal(
            "Steering artifact path must stay inside the server's runs directory.",
            code="steering_invalid",
        )

    if resolved.is_dir():
        artifact_dir = resolved
    elif resolved.is_file() and resolved.name in ("steering.safetensors", "steering.json"):
        artifact_dir = resolved.parent
    else:
        raise ActuatorRefusal(
            "steering.artifact must point to a steering directory or a steering.safetensors file.",
            code="steering_invalid",
        )

    try:
        resolved_dir = artifact_dir.resolve(strict=True)
        weights_file = (resolved_dir / "steering.safetensors").resolve(strict=True)
        meta_file = (resolved_dir / "steering.json").resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        raise ActuatorRefusal(
            "Steering artifact directory must contain both steering.safetensors and steering.json.",
            code="steering_invalid",
        ) from None

    if (
        not resolved_dir.is_relative_to(root)
        or not weights_file.is_relative_to(root)
        or not meta_file.is_relative_to(root)
    ):
        raise ActuatorRefusal(
            "Steering artifact files must stay inside the server's runs directory.",
            code="steering_invalid",
        )

    if not weights_file.is_file() or not meta_file.is_file():
        raise ActuatorRefusal(
            "Steering artifact directory must contain regular steering.safetensors and steering.json files.",
            code="steering_invalid",
        )

    meta = _read_json(meta_file)
    if meta is None or meta.get("schema") != STEERING_SCHEMA:
        raise ActuatorRefusal(
            f"steering.json must declare schema {STEERING_SCHEMA!r}.",
            code="steering_invalid",
        )

    return {"artifact": str(resolved_dir), "strength": strength}


def inspect_chat_artifact(artifact: str | Path) -> dict[str, Any]:
    """Inspect a model or LoRA adapter directory without loading weights."""
    resolved = Path(str(artifact)).expanduser().resolve()
    if not _is_model_dir(resolved):
        raise ActuatorRefusal(
            f"{artifact} is not a model directory (no config.json or adapter_config.json). "
            "Give a run's saved adapter or export directory, or any Hugging Face model directory.",
            code="no_model",
            facts={"why": "not_a_model"},
        )

    is_adapter = _is_adapter_dir(resolved)
    base_model = _resolve_base_model(resolved)
    steering_meta = _steering_info(resolved)
    reversible_surgery = _is_reversible_surgery_dir(resolved)
    steering_only = _is_steering_dir(resolved) and not (resolved / "config.json").is_file() and not is_adapter

    # What the model can do is read through an adapter's original (thinking_of,
    # inference.transformers.adapter_base); a processor is saved beside the weights or the
    # adapter alike.
    images = False
    if not steering_only:
        with suppress(Exception):
            from actuator.adapters.loading import holds_processor

            images = holds_processor(str(resolved))

    offered, trained = False, None
    thinking_target: str | Path | None = (
        base_model if steering_only else (resolved if ((resolved / "config.json").is_file() or base_model is not None) else None)
    )
    if thinking_target is not None:
        try:
            from actuator.adapters.inference.chat import thinking_of

            offered, trained = thinking_of(thinking_target)
        except OSError as exc:
            raise ActuatorRefusal(
                f"{artifact} holds no model chat can load ({' '.join(str(exc).split())})."
            ) from None
        except ValueError as exc:
            refused = as_refusal(exc)
            if refused is None:
                raise
            raise refused from None
        except Exception:
            offered, trained = False, None

    return {
        "artifact": str(resolved),
        "is_adapter": is_adapter,
        "base_model": base_model,
        "images": images,
        "thinking": {"offered": offered, "trained": trained},
        "steering": steering_meta,
        "reversible_surgery": reversible_surgery,
    }


def _resolve_base_model(artifact: Path) -> str | None:
    """The original of the model in ``artifact``, as a model is named (``owner/repo@revision``
    where its run pinned it): an adapter's by the one rule
    (``inference.transformers.adapter_base``); a steering artifact's by its ``steering.json``;
    a whole model's by the receipt beside it or in it."""
    if _is_adapter_dir(artifact) and not (artifact / "config.json").is_file():
        from actuator.adapters.inference.transformers import adapter_base, named

        base = adapter_base(str(artifact))
        return None if base is None else named(base)
    if _is_steering_dir(artifact) and not (artifact / "config.json").is_file():
        meta = _read_json(artifact / "steering.json")
        model = meta.get("model") if isinstance(meta, dict) else None
        if isinstance(model, str) and model:
            return model
    # A conversion's model (``actuator convert``, ``DIR/model``): the model it was converted from.
    manifest = _read_json(artifact.parent / "convert_manifest.json")
    if manifest and isinstance(manifest.get("source_model"), str) and manifest["source_model"]:
        return manifest["source_model"]
    for candidate in (artifact.parent / "receipt.json", artifact / "receipt.json"):
        receipt = _read_json(candidate)
        if receipt:
            for path in (
                ("model", "base_model"),
                ("model", "id"),
                ("run", "model"),
                ("provenance", "base_model"),
            ):
                cur: Any = receipt
                for key in path:
                    cur = cur.get(key) if isinstance(cur, dict) else None
                if isinstance(cur, str) and cur:
                    return cur
    return None


@contextmanager
def _closing_iter(iterator: Iterator[str]) -> Iterator[Iterator[str]]:
    try:
        yield iterator
    finally:
        close_fn = getattr(iterator, "close", None)
        if callable(close_fn):
            close_fn()


def _longest(session: Any, prompt: int, max_tokens: int | None) -> int:
    """The longest reply, by ``actuator chat``'s rule (``adapters.inference.chat``): ``max_tokens``
    when given, else the model's own generation config raised to ``MAX_NEW_TOKENS_FLOOR``; cut to
    what the conversation leaves of a context that ends, and refused where it fills it."""
    import copy

    from actuator.adapters.inference.chat import _left, _set_longest
    from actuator.adapters.inference.transformers import context

    settings = copy.deepcopy(getattr(session.model, "generation_config", None))
    if settings is None:
        from transformers import GenerationConfig

        settings = GenerationConfig()
    _set_longest(settings, max_tokens)
    config = getattr(session.model, "config", None)
    if config is not None and context(config) < float("inf"):
        return _left(session.artifact, config, prompt, settings.max_new_tokens)
    return settings.max_new_tokens


def _make_cancel_stopping_criteria(*events: threading.Event) -> Any:
    """Create a Hugging Face ``StoppingCriteriaList`` that aborts generation when any event is set."""
    from transformers import StoppingCriteria, StoppingCriteriaList

    class _CancelStoppingCriteria(StoppingCriteria):
        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
            return any(event.is_set() for event in events)

    return StoppingCriteriaList([_CancelStoppingCriteria()])


@dataclass
class _LoadedModel:
    """In-process loaded Hugging Face / PEFT model supporting adapter toggling and streaming."""

    key: str
    artifact: str
    is_adapter: bool
    base_model: str | None
    model: Any
    tokenizer: Any
    is_steering_only: bool = False
    steering_root: Path | None = None
    last_usage: dict[str, Any] | None = None
    """The usage of the last reply :meth:`stream_tokens` finished (:data:`USAGE_KEYS`)."""

    def _adapter_context(self, use_adapter: bool):
        if not self.is_adapter or use_adapter:
            return nullcontext()
        if hasattr(self.model, "disable_adapter"):
            return self.model.disable_adapter()

        class _Toggle:
            def __enter__(_self) -> None:
                if hasattr(self.model, "disable_adapter_layers"):
                    self.model.disable_adapter_layers()

            def __exit__(_self, *args: Any) -> None:
                if hasattr(self.model, "enable_adapter_layers"):
                    self.model.enable_adapter_layers()

        return _Toggle()

    def _steering_context(self, steering: dict[str, Any] | None):
        if steering is None:
            return nullcontext()
        if self.steering_root is not None:
            # Re-verify confinement right before opening steering.safetensors to close any
            # TOCTOU symlink-swap window between request validation and tensor load.
            steering = validate_chat_steering(steering, allowed_root=self.steering_root)
            assert steering is not None
            root = self.steering_root.resolve()
            try:
                weights = (Path(steering["artifact"]) / "steering.safetensors").resolve(strict=True)
            except (OSError, RuntimeError, ValueError):
                raise ActuatorRefusal(
                    "Steering artifact files must stay inside the server's runs directory.",
                    code="steering_invalid",
                ) from None
            if not weights.is_relative_to(root) or not weights.is_file():
                raise ActuatorRefusal(
                    "Steering artifact files must stay inside the server's runs directory.",
                    code="steering_invalid",
                )
        from actuator.surgery.steer import SteeringHookManager

        return SteeringHookManager(
            self.model,
            steering["artifact"],
            strength=float(steering["strength"]),
        )

    def stream_tokens(
        self,
        messages: list[dict[str, Any]],
        *,
        use_adapter: bool = True,
        temperature: float | None = None,
        max_tokens: int | None = None,
        thinking: bool | None = None,
        steering: dict[str, Any] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[str]:
        import torch
        from transformers import TextIteratorStreamer

        if cancel_event is not None and cancel_event.is_set():
            return

        template_kwargs: dict[str, Any] = {"add_generation_prompt": True, "tokenize": False}
        if thinking is not None:
            template_kwargs["enable_thinking"] = thinking
        try:
            prompt = self.tokenizer.apply_chat_template(messages, **template_kwargs)
        except Exception:
            prompt = "\n".join(
                f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages
            ) + "\nassistant: "

        inputs = self.tokenizer(prompt, return_tensors="pt")
        prompt_tokens = int(inputs["input_ids"].shape[-1])
        device = getattr(self.model, "device", None)
        if device is not None:
            inputs = {k: v.to(device) for k, v in inputs.items()}

        local_stop = threading.Event()
        stop_events = (local_stop, cancel_event) if cancel_event is not None else (local_stop,)
        counted = {"tokens": 0, "first": None, "last": None}

        class _Counting(TextIteratorStreamer):
            """The streamer, counting the reply's tokens and when they came (``put`` is
            given the prompt once, then each new token)."""

            def put(self, value: Any) -> None:
                if not (self.skip_prompt and self.next_tokens_are_prompt):
                    now = time.monotonic()
                    counted["tokens"] += int(value.numel())
                    counted["first"] = counted["first"] or now
                    counted["last"] = now
                super().put(value)

        streamer = _Counting(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        self.last_usage = None
        gen_kwargs: dict[str, Any] = {
            **inputs,
            "streamer": streamer,
            "max_new_tokens": _longest(self, prompt_tokens, max_tokens),
            "stopping_criteria": _make_cancel_stopping_criteria(*stop_events),
        }
        if temperature is not None:
            if temperature == 0:
                gen_kwargs["do_sample"] = False
            else:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = float(temperature)

        errors: list[Exception] = []

        def _worker() -> None:
            try:
                with (
                    torch.inference_mode(),
                    self._adapter_context(use_adapter),
                    self._steering_context(steering),
                ):
                    self.model.generate(**gen_kwargs)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
            finally:
                with suppress(Exception):
                    streamer.end()

        thread = threading.Thread(target=_worker, daemon=True)
        started = time.monotonic()
        thread.start()
        completed = False
        try:
            for chunk in streamer:
                if cancel_event is not None and cancel_event.is_set():
                    break
                if chunk:
                    yield chunk
            completed = True
        finally:
            if not completed:
                local_stop.set()
            thread.join()
        if errors and not (cancel_event is not None and cancel_event.is_set()):
            raise errors[0]
        tokens, first, last = counted["tokens"], counted["first"], counted["last"]
        self.last_usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": tokens,
            "tokens_per_second": (tokens - 1) / (last - first)
            if tokens > 1 and first is not None and last > first
            else None,
            "first_token_seconds": None if first is None else first - started,
        }

    def close(self) -> None:
        self.model = None
        self.tokenizer = None
        with suppress(Exception):
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch, "mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()


@dataclass
class _ImageSession:
    """A model that takes pictures, answering through the core's image-text chat
    (``adapters.inference.chat.load_chat(images=True)``, what ``actuator chat --image`` loads),
    one whole reply per turn; kept warm for the settings it was loaded with."""

    artifact: str
    settings: tuple[Any, ...]
    answer: Any
    is_adapter: bool = False
    base_model: str | None = None
    last_usage: dict[str, Any] | None = None

    def stream_tokens(self, messages: list[dict[str, Any]], **_: Any) -> Iterator[str]:
        started = time.monotonic()
        reply = self.answer(messages)
        self.last_usage = {**_no_usage(), "first_token_seconds": time.monotonic() - started}
        content = reply.get("content") if isinstance(reply, dict) else None
        if content:
            yield str(content)

    def close(self) -> None:
        self.answer = None
        with suppress(Exception):
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch, "mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()


def _image_loader(artifact: str, settings: tuple[Any, ...]) -> _ImageSession:
    from actuator.adapters.inference.chat import load_chat

    temperature, max_tokens, thinking = settings
    answer = load_chat(
        artifact, temperature=temperature, max_tokens=max_tokens, thinking=thinking, images=True
    )
    path = Path(artifact)
    return _ImageSession(
        artifact=artifact,
        settings=settings,
        answer=answer,
        is_adapter=_is_adapter_dir(path),
        base_model=_resolve_base_model(path),
    )


_KERNELS_BOUND: dict[str, Any] = {}
"""The fast linear-attention kernels bound in this process, by device (``kernels.bind``'s report)."""


def _bind_hybrid_kernels(model: str) -> bool:
    """Before a Gated DeltaNet hybrid is built in this process (an ``actuator convert`` model, a
    LoRA adapter's original that is one, or a Qwen3.5 model on this computer): bind the fast
    linear-attention kernels (``doors/convert/kernels.bind``, once per process and device, which
    on CUDA with flash-linear-attention installed proves them by a real generation and refuses
    loudly where they are not bound). Any other model loads as before. Whether ``model`` is one."""
    from actuator.doors.convert import CONVERT_BLOCK_SPEC

    folder = Path(model)
    config = _read_json(folder / "config.json") if folder.is_dir() else None
    hybrids = (CONVERT_BLOCK_SPEC["output_model_type"], "qwen3_5")
    if not config or config.get("model_type") not in hybrids:
        return False
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in _KERNELS_BOUND:
        from actuator.doors.convert import kernels

        _KERNELS_BOUND[device] = kernels.bind(device)
    return True


def _default_loader(artifact: str, *, base_model: str | None = None) -> _LoadedModel:
    """Load an adapter (base + PEFT) or full model once into memory."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from actuator.recipes.schema import hub_source

    path = Path(artifact)
    is_adapter = _is_adapter_dir(path)
    steering_only = _is_steering_dir(path) and not (path / "config.json").is_file() and not is_adapter
    load_base = base_model or _resolve_base_model(path) if (is_adapter or steering_only) else artifact
    if is_adapter and not load_base:
        raise ActuatorRefusal(
            f"{artifact} is a LoRA adapter without base_model_name_or_path in adapter_config.json."
        )
    if steering_only and not load_base:
        raise ActuatorRefusal(
            f"{artifact} is a steering artifact without a base model recorded in steering.json.",
            code="steering_invalid",
        )
    # A model named owner/repo@revision (a run's pinned original) loads at that revision.
    source, revision = hub_source(str(load_base))

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else (
        torch.float16 if torch.cuda.is_available() else torch.float32
    )
    device_map = "auto" if torch.cuda.is_available() else None
    hybrid = _bind_hybrid_kernels(str(load_base))
    place = None
    if not is_adapter and hybrid and device_map is None and torch.backends.mps.is_available():
        # A hybrid on a Mac's graphics, in bfloat16: as the conversion's own checks run it. On
        # the processor in float32 its linear-attention layers write a reply many times slower
        # than a dense model's (seen: a 0.6B one at a fraction of a token a second against
        # 30 for the model it was made from), which is no way to see how it turned out.
        dtype, place = torch.bfloat16, "mps"
    if not steering_only and (path / "tokenizer_config.json").is_file():
        tokenizer = AutoTokenizer.from_pretrained(artifact)
    else:
        tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        source,
        revision=revision,
        torch_dtype=dtype,
        device_map=device_map,
    )
    if place is not None:
        model.to(place)
    if is_adapter:
        try:
            from peft import PeftModel
        except ModuleNotFoundError:
            raise ActuatorRefusal(
                "peft is required to load a LoRA adapter for instant adapter-toggled chat."
            ) from None
        model = PeftModel.from_pretrained(model, artifact)
    model.eval()
    return _LoadedModel(
        key=artifact,
        artifact=artifact,
        is_adapter=is_adapter,
        base_model=load_base if (is_adapter or steering_only) else _resolve_base_model(path),
        model=model,
        tokenizer=tokenizer,
        is_steering_only=steering_only,
    )


class ChatSessionManager:
    """Manages one warm model session with 0-second adapter-toggled Compare Chat."""

    def __init__(
        self,
        admission_lock: Any,
        has_active_jobs: Callable[[], bool],
        *,
        loader: Callable[..., Any] | None = None,
        allowed_steering_root: Path | str | None = None,
    ) -> None:
        self._lock = admission_lock
        self._has_active_jobs = has_active_jobs
        self._loader = loader or _default_loader
        self._images = _image_loader if loader is None else None
        self.allowed_steering_root: Path | None = (
            Path(allowed_steering_root).resolve() if allowed_steering_root is not None else None
        )
        self._warm: Any | None = None
        self._closed = False

    @property
    def warm_artifact(self) -> str | None:
        return None if self._warm is None else getattr(self._warm, "artifact", None)

    def _validate_request(
        self,
        artifact: str,
        messages: Any,
        *,
        compare: bool = False,
        original_messages: Any = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        thinking: bool | None = None,
        steering: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.refuse_without_engine()
        from actuator.adapters.inference.chat import chosen_thinking, require_settings

        require_settings(temperature=temperature, max_tokens=max_tokens, thinking=thinking)
        if not isinstance(messages, list) or not messages:
            raise ActuatorRefusal(
                "give messages, the conversation so far, oldest first, ending with the user's turn"
            )
        info = inspect_chat_artifact(artifact)
        try:
            info["thinking_chosen"] = chosen_thinking(
                info["artifact"],
                thinking,
                info["thinking"]["offered"],
                info["thinking"]["trained"],
            )
        except ActuatorRefusal as exc:
            raise _refused(exc, "thinking_unsupported") from None
        if compare and (_carries_image(messages) or _carries_image(original_messages)):
            raise ActuatorRefusal(
                "Image messages are not supported in side-by-side compare yet; send without the image.",
                code="images_in_compare",
            )
        if _carries_image(messages) and not info["images"]:
            raise ActuatorRefusal(
                f"{artifact} reads text only (no saved image processor); send text without an image.",
                code="images_unsupported",
            )
        if steering is not None and _carries_image(messages):
            raise ActuatorRefusal(
                "Live steering is not supported on image messages yet; send text without an image.",
                code="steering_invalid",
            )
        return info

    def refuse_without_engine(self) -> None:
        """The engine's refusal (``engine.refusal``) where this server's chat loads models with
        transformers and the engine is not installed."""
        if self._loader is _default_loader:
            from actuator.engine import unavailable

            refused = unavailable("trl")
            if refused is not None:
                raise refused

    def _admit_locked(self) -> None:
        if self._closed:
            raise ActuatorRefusal(
                "the server is stopping; start it again to chat",
                code="chat_busy",
                facts={"stopping": True},
            )
        if self._has_active_jobs():
            raise ActuatorRefusal(
                "Chat is paused while a training or export job runs so the job gets full GPU memory. "
                "Chat again when it finishes.",
                code="chat_busy",
            )

    def _ensure_loaded(self, artifact: str, base_model: str | None = None) -> Any:
        # Caller holds self._lock
        self._admit_locked()
        warm = self._warm
        if not isinstance(warm, _ImageSession) and getattr(warm, "artifact", None) == artifact:
            if isinstance(warm, _LoadedModel) and self.allowed_steering_root is not None:
                warm.steering_root = self.allowed_steering_root
            return warm
        self._close_locked()
        self._warm = self._loader(artifact, base_model=base_model)
        if isinstance(self._warm, _LoadedModel) and self.allowed_steering_root is not None:
            self._warm.steering_root = self.allowed_steering_root
        return self._warm

    def _ensure_images(self, artifact: str, settings: tuple[Any, ...]) -> Any:
        # Caller holds self._lock. The model that takes the picture, warm for these settings.
        if self._images is None:
            raise ActuatorRefusal(
                "this server's chat answers text only", code="images_unsupported"
            )
        self._admit_locked()
        warm = self._warm
        if isinstance(warm, _ImageSession) and (warm.artifact, warm.settings) == (artifact, settings):
            return warm
        self._close_locked()
        self._warm = self._images(artifact, settings)
        return self._warm

    def _answer(
        self,
        session: Any,
        messages: list[dict[str, Any]],
        side: str,
        chunks: list[str],
        *,
        use_adapter: bool,
        settings: dict[str, Any],
        steering: dict[str, Any] | None = None,
        cancel_event: threading.Event | None,
    ) -> Iterator[dict[str, Any]]:
        """One side's reply as ``delta`` events, its text gathered in ``chunks``."""
        call_settings = {**settings, **({"steering": steering} if steering is not None else {})}
        with _closing_iter(
            session.stream_tokens(
                messages, use_adapter=use_adapter, cancel_event=cancel_event, **call_settings
            )
        ) as tokens:
            for token in tokens:
                if cancel_event is not None and cancel_event.is_set():
                    return
                chunks.append(token)
                yield {"event": "delta", "data": {"side": side, "delta": token}}

    def stream_reply(
        self,
        artifact: str,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        thinking: bool | None = None,
        steering: dict[str, Any] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield SSE event dicts for a single streaming turn: ``meta``, ``delta`` (side
        ``trained``), then ``done`` with the ``message`` and its flat ``usage``; or ``error``
        with its ``code`` and ``reason``. A conversation with a picture is answered by the
        model's image-text chat, as ``actuator chat --image`` answers it."""
        info = self._validate_request(
            artifact,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            thinking=thinking,
            steering=steering,
        )
        resolved = info["artifact"]
        chosen = info["thinking_chosen"]
        settings = {"temperature": temperature, "max_tokens": max_tokens, "thinking": chosen}
        with self._lock:
            if cancel_event is not None and cancel_event.is_set():
                return
            try:
                if _carries_image(messages):
                    messages = _shown_pictures(messages)
                    session = self._ensure_images(resolved, (temperature, max_tokens, chosen))
                else:
                    session = self._ensure_loaded(resolved, base_model=info["base_model"])
            except Exception as exc:  # noqa: BLE001 - said as the stream's error, with its code
                yield {"event": "error", "data": coded(exc)}
                return
            meta_data: dict[str, Any] = {
                "artifact": resolved,
                "is_adapter": bool(getattr(session, "is_adapter", info["is_adapter"])),
                "base_model": info["base_model"],
                "mode": "single",
            }
            if steering is not None:
                meta_data["steering"] = steering
            yield {"event": "meta", "data": meta_data}
            chunks: list[str] = []
            try:
                yield from self._answer(
                    session, messages, "trained", chunks, use_adapter=True, settings=settings,
                    steering=steering, cancel_event=cancel_event,
                )
            except Exception as exc:  # noqa: BLE001
                if not isinstance(exc, ActuatorRefusal):
                    self._close_locked()
                yield {"event": "error", "data": coded(exc)}
                return
            if cancel_event is not None and cancel_event.is_set():
                return
            yield {
                "event": "done",
                "data": {
                    "message": {"role": "assistant", "content": "".join(chunks)},
                    "usage": getattr(session, "last_usage", None) or _no_usage(),
                },
            }

    def stream_compare(
        self,
        artifact: str,
        messages: list[dict[str, Any]],
        *,
        original_messages: list[dict[str, Any]] | None = None,
        compare_model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        thinking: bool | None = None,
        only: str | None = None,
        steering: dict[str, Any] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield SSE events for side-by-side Compare Chat: ``delta`` events of side ``base`` and
        ``trained``, then ``done`` with the trained ``message``, the ``original_reply`` and
        ``usage`` per side. ``only="base"`` asks the original alone: its deltas, and ``done``
        with ``original_reply`` and ``usage.base``, no ``message``.

        For LoRA adapters, toggles ``disable_adapter()`` / ``enable_adapter()`` on the
        single warm base model in 1x VRAM with 0-second switching latency! When live ``steering``
        is requested, the base column runs with no steering hook (strength 0) while the steered
        column runs with the requested strength on the same warm weights.
        """
        if only not in (None, "base"):
            raise ActuatorRefusal(f'only is "base" (ask the original alone), not {only!r}')
        info = self._validate_request(
            artifact,
            messages,
            compare=True,
            original_messages=original_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            thinking=thinking,
            steering=steering,
        )
        resolved = info["artifact"]
        base_msgs = original_messages if original_messages is not None else messages
        base_id = compare_model or info["base_model"]
        settings = {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "thinking": info["thinking_chosen"],
        }

        with self._lock:
            if cancel_event is not None and cancel_event.is_set():
                return
            try:
                session = self._ensure_loaded(resolved, base_model=base_id)
            except Exception as exc:  # noqa: BLE001
                yield {"event": "error", "data": coded(exc)}
                return
            is_steering_only = bool(getattr(session, "is_steering_only", False))
            same_base = compare_model is None or compare_model == getattr(session, "base_model", None)
            same_as_loaded = False
            if base_id is not None:
                if resolved == base_id:
                    same_as_loaded = True
                else:
                    with suppress(OSError, RuntimeError, ValueError):
                        cand = Path(base_id).expanduser()
                        if cand.exists() and str(cand.resolve()) == resolved:
                            same_as_loaded = True
            adapter_toggle = bool(getattr(session, "is_adapter", False)) and same_base
            # Only reuse warm weights as the "base" column when the loaded weights ARE the base
            # model (a steering-only session or the base checkpoint itself), never a merged/tuned
            # checkpoint. Allow only="base" to reuse warm base weights for steering-only sessions.
            steering_toggle = (
                not adapter_toggle
                and not bool(getattr(session, "is_adapter", False))
                and ((is_steering_only and same_base) or same_as_loaded)
                and (steering is not None or only == "base")
            )
            instant_toggle = adapter_toggle or steering_toggle
            mode_label = (
                "adapter_toggle"
                if adapter_toggle
                else ("steering_toggle" if steering_toggle else "sequential")
            )
            meta_data: dict[str, Any] = {
                "artifact": resolved,
                "base_model": base_id,
                "mode": mode_label,
                "instant_toggle": instant_toggle,
            }
            if steering is not None:
                meta_data["steering"] = steering
            yield {"event": "meta", "data": meta_data}

            trained_chunks: list[str] = []
            base_chunks: list[str] = []
            usage = {"trained": _no_usage(), "base": _no_usage()}
            asked = {"settings": settings, "cancel_event": cancel_event}
            failing_side = "base" if (instant_toggle or only == "base") else "trained"
            try:
                if instant_toggle:
                    # 1. Base model answer with adapter & steering disabled — 0s switch, 1x VRAM!
                    failing_side = "base"
                    yield from self._answer(
                        session, base_msgs, "base", base_chunks, use_adapter=False, steering=None,
                        **asked,
                    )
                    usage["base"] = getattr(session, "last_usage", None) or _no_usage()
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    yield {
                        "event": "side_done",
                        "data": {
                            "side": "base",
                            "content": "".join(base_chunks),
                            "usage": usage["base"],
                        },
                    }
                    if only is None:
                        # 2. Trained / steered answer on the same warm weights!
                        failing_side = "trained"
                        yield from self._answer(
                            session, messages, "trained", trained_chunks, use_adapter=True,
                            steering=steering, **asked,
                        )
                        usage["trained"] = getattr(session, "last_usage", None) or _no_usage()
                        if cancel_event is not None and cancel_event.is_set():
                            return
                        yield {
                            "event": "side_done",
                            "data": {
                                "side": "trained",
                                "content": "".join(trained_chunks),
                                "usage": usage["trained"],
                            },
                        }
                else:
                    # Merged/full checkpoint: stream trained from warm session, then base model.
                    if only is None:
                        failing_side = "trained"
                        yield from self._answer(
                            session, messages, "trained", trained_chunks, use_adapter=True,
                            steering=steering, **asked,
                        )
                        usage["trained"] = getattr(session, "last_usage", None) or _no_usage()
                        if cancel_event is not None and cancel_event.is_set():
                            return
                        yield {
                            "event": "side_done",
                            "data": {
                                "side": "trained",
                                "content": "".join(trained_chunks),
                                "usage": usage["trained"],
                            },
                        }
                    failing_side = "base"
                    if not base_id:
                        raise ActuatorRefusal(
                            "No original base model was recorded for this merged checkpoint; "
                            "pass compare_model to choose a baseline model.",
                            code="no_original_model",
                        )
                    base_session = self._loader(base_id)
                    try:
                        yield from self._answer(
                            base_session, base_msgs, "base", base_chunks, use_adapter=True,
                            steering=None, **asked,
                        )
                        usage["base"] = getattr(base_session, "last_usage", None) or _no_usage()
                        if cancel_event is not None and cancel_event.is_set():
                            return
                        yield {
                            "event": "side_done",
                            "data": {
                                "side": "base",
                                "content": "".join(base_chunks),
                                "usage": usage["base"],
                            },
                        }
                    finally:
                        with suppress(Exception):
                            base_session.close()
            except Exception as exc:  # noqa: BLE001
                error = coded(exc)
                if not isinstance(exc, ActuatorRefusal) and (
                    instant_toggle or failing_side == "trained" or error["code"] == "out_of_memory"
                ):
                    self._close_locked()
                yield {"event": "error", "data": {**error, "side": failing_side}}
                return

            if cancel_event is not None and cancel_event.is_set():
                return
            done: dict[str, Any] = {
                "original_reply": "".join(base_chunks),
                "instant_toggle": instant_toggle,
            }
            if only is None:
                done = {
                    "message": {"role": "assistant", "content": "".join(trained_chunks)},
                    **done,
                    "usage": usage,
                }
            else:
                done["usage"] = {"base": usage["base"]}
            yield {"event": "done", "data": done}

    def free_for_job(self) -> str | None:
        with self._lock:
            if self._warm is None:
                return None
            self._close_locked()
        return (
            "Closed the warm chat model to free GPU memory for this job; "
            "you can chat again when it finishes."
        )

    def unload_locked(self) -> bool:
        """Unload the warm model when the caller already holds ``admission_lock``."""
        if self._warm is None:
            return False
        self._close_locked()
        return True

    def unload(self) -> bool:
        with self._lock:
            return self.unload_locked()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._close_locked()

    def _close_locked(self) -> None:
        if self._warm is not None:
            session, self._warm = self._warm, None
            with suppress(Exception):
                session.close()


def detect_local_models(*, ollama_endpoint: str = "http://127.0.0.1:11434") -> dict[str, Any]:
    """Auto-detect installed Ollama models and locally cached Hugging Face models."""
    ollama_models: list[dict[str, Any]] = []
    ollama_reachable = False
    try:
        req = urllib.request.Request(f"{ollama_endpoint.rstrip('/')}/api/tags")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=0.8) as resp:
            payload = json.loads(resp.read().decode("utf-8", "replace"))
            ollama_reachable = True
            for item in payload.get("models", []):
                name = item.get("name") or item.get("model")
                if name:
                    ollama_models.append(
                        {
                            "id": name,
                            "backend": "ollama",
                            "endpoint": ollama_endpoint,
                            "size_bytes": item.get("size"),
                        }
                    )
    except (OSError, urllib.error.URLError, ValueError):
        pass

    cached_hf: list[dict[str, Any]] = []
    with suppress(Exception):
        import huggingface_hub

        info = huggingface_hub.scan_cache_dir()
        for repo in sorted(
            (r for r in info.repos if r.repo_type == "model"),
            key=lambda r: r.size_on_disk,
            reverse=True,
        ):
            revisions = sorted(repo.revisions, key=lambda r: r.last_modified, reverse=True)
            rev = revisions[0].commit_hash if revisions else None
            cached_hf.append(
                {
                    "id": repo.repo_id,
                    "revision": rev,
                    "spec": f"{repo.repo_id}@{rev}" if rev else repo.repo_id,
                    "backend": "transformers",
                    "size_bytes": repo.size_on_disk,
                }
            )

    recommended = (
        ollama_models[0]
        if ollama_models
        else (cached_hf[0] if cached_hf else None)
    )
    return {
        "ollama_reachable": ollama_reachable,
        "ollama": ollama_models,
        "cached_hf": cached_hf,
        "recommended": recommended,
    }
