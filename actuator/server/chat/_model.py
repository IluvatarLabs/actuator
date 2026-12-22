# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Local HF/PEFT chat model loader, streaming sessions, steering confinement, and external backends."""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, as_refusal, plain_error

_LOG = logging.getLogger(__name__)
_IMAGE_PARTS = ("image_url", "input_image", "image")
USAGE_KEYS = ("prompt_tokens", "completion_tokens", "tokens_per_second", "first_token_seconds")
_EXTERNAL_PREFIXES = (
    "ollama:",
    "ollama/",
    "ollama://",
    "cli:",
    "openai:",
    "openai/",
    "anthropic:",
    "anthropic/",
    "openrouter:",
    "openrouter/",
    "vllm:",
    "vllm/",
    "vllm://",
    "http://",
    "https://",
)
_KERNELS_BOUND: dict[str, Any] = {}


def is_external_chat_backend(spec: str | None) -> bool:
    """Return True when ``spec`` names a non-transformers chat backend (Ollama, CLI, or HTTP API)."""
    if not isinstance(spec, str):
        return False
    cleaned = spec.strip()
    if not cleaned:
        return False
    lower = cleaned.lower()
    return lower.startswith(_EXTERNAL_PREFIXES) or "@http://" in lower or "@https://" in lower


def normalize_chat_backend_spec(spec: str) -> str:
    """Normalize colon-prefixed API specs (``openai:<model>``, etc.) to provider syntax."""
    cleaned = spec.strip()
    lower = cleaned.lower()
    for prefix in ("openai:", "anthropic:", "openrouter:", "vllm:"):
        if lower.startswith(prefix):
            return f"{prefix[:-1]}/{cleaned[len(prefix) :].strip()}"
    return cleaned


def inspect_external_backend(spec: str, *, allow_unisolated_cli: bool = False) -> dict[str, Any]:
    """Validate and describe an external chat backend without touching PyTorch or the GPU."""
    from actuator.eval.providers import (
        parse_provider_spec,
        require_capability,
        require_cli_isolation,
        validate_provider_url,
    )

    parsed = parse_provider_spec(normalize_chat_backend_spec(spec))
    if parsed.kind == "local_hf":
        raise ActuatorRefusal(
            f"{spec!r} resolves to a local model rather than an external chat backend.",
            code="refused",
        )
    if parsed.kind in ("ollama", "vllm", "anthropic", "openai_compat"):
        validate_provider_url(parsed.base_url, allow_loopback=True)
    require_capability(parsed.raw_spec, "generation", context="chat")
    if parsed.kind == "cli":
        require_cli_isolation(parsed, allow_unisolated_cli=allow_unisolated_cli, context="chat")
    return {
        "artifact": spec.strip(),
        "backend": parsed.kind,
        "provider": parsed.as_dict(),
        "is_adapter": False,
        "base_model": None,
        "images": False,
        "thinking": {"offered": False, "trained": None},
        "steering": None,
        "reversible_surgery": False,
        "external": True,
        "device": "external",
        "dtype": None,
    }


def _extract_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(item.get("text") or "")
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        return "\n".join(p for p in parts if p)
    return str(content or "")


def _messages_to_system_and_prompt(messages: list[dict[str, Any]]) -> tuple[str | None, str]:
    """Collapse multi-turn chat messages into ``(system_prompt, prompt_text)`` for text providers."""
    system_parts: list[str] = []
    convo: list[tuple[str, str]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").strip().lower()
        text = _extract_text_content(msg.get("content"))
        if role == "system" and text.strip():
            system_parts.append(text.strip())
        elif role in ("user", "assistant"):
            convo.append((role, text))
    system_prompt = "\n\n".join(system_parts) if system_parts else None
    if len(convo) == 1 and convo[0][0] == "user":
        return system_prompt, convo[0][1]
    return system_prompt, "\n\n".join(
        f"{'User' if role == 'user' else 'Assistant'}: {text}" for role, text in convo
    )


def _ollama_chat_endpoint(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    if cleaned.endswith("/v1"):
        cleaned = cleaned[:-3].rstrip("/")
    return f"{cleaned}/api/chat"


def _no_usage() -> dict[str, Any]:
    return dict.fromkeys(USAGE_KEYS)


def _stream_ollama_loopback(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float | None = None,
    max_tokens: int | None = None,
    cancel_event: threading.Event | None = None,
    timeout: float = 120.0,
) -> tuple[Iterator[str], dict[str, Any]]:
    """Stream tokens from a loopback Ollama server via ``/api/chat`` (proxies bypassed)."""
    from actuator.eval.providers import _NoRedirectHandler, validate_provider_url

    url = _ollama_chat_endpoint(base_url)
    validate_provider_url(url, allow_loopback=True, require_dns=True)
    wire_messages = [
        {"role": str(m.get("role") or "user"), "content": _extract_text_content(m.get("content"))}
        for m in messages
        if isinstance(m, dict)
    ]
    options: dict[str, Any] = {}
    if temperature is not None:
        options["temperature"] = float(temperature)
    if max_tokens is not None:
        options["num_predict"] = int(max_tokens)
    payload: dict[str, Any] = {"model": model, "messages": wire_messages, "stream": True}
    if options:
        payload["options"] = options

    usage_box: dict[str, Any] = _no_usage()

    def _gen() -> Iterator[str]:
        validate_provider_url(url, allow_loopback=True, require_dns=True)
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/x-ndjson"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())
        started = time.monotonic()
        first_at: float | None = None
        try:
            with opener.open(req, timeout=timeout) as resp:
                for raw_line in resp:
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    line = raw_line.decode("utf-8", "replace").strip()
                    if not line:
                        continue
                    chunk = json.loads(line)
                    if isinstance(chunk, dict) and chunk.get("error"):
                        raise RuntimeError(f"Ollama error: {chunk['error']}")
                    msg = chunk.get("message") if isinstance(chunk, dict) else None
                    if isinstance(msg, dict):
                        delta = str(msg.get("content") or "")
                        if delta:
                            first_at = first_at or time.monotonic()
                            yield delta
                    if isinstance(chunk, dict) and chunk.get("done"):
                        p_tok = chunk.get("prompt_eval_count")
                        c_tok = chunk.get("eval_count")
                        eval_ns = chunk.get("eval_duration")
                        tps = (
                            float(c_tok) / (float(eval_ns) / 1e9)
                            if isinstance(c_tok, int) and isinstance(eval_ns, int) and eval_ns > 0
                            else None
                        )
                        usage_box.update(
                            {
                                "prompt_tokens": p_tok if isinstance(p_tok, int) else None,
                                "completion_tokens": c_tok if isinstance(c_tok, int) else None,
                                "tokens_per_second": tps,
                                "first_token_seconds": None
                                if first_at is None
                                else first_at - started,
                            }
                        )
        except urllib.error.HTTPError as exc:
            raise RuntimeError(
                f"Ollama HTTP {exc.code} from {url}: {exc.read().decode('utf-8', 'replace')[:300]}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            raise RuntimeError(f"Could not reach Ollama at {url}: {exc}") from exc

    return _gen(), usage_box


def _carries_image(messages: Any) -> bool:
    if not isinstance(messages, list):
        return False
    return any(
        isinstance(part, dict) and part.get("type") in _IMAGE_PARTS
        for message in messages
        if isinstance(message, dict) and isinstance(message.get("content"), list)
        for part in message["content"]
    )


def context_length(artifact: str | Path) -> int | None:
    """Declared context length for ``artifact``, or ``None`` if unavailable."""
    try:
        from actuator.adapters.inference.transformers import model_config

        text = model_config(str(artifact))[0].get_text_config()
    except Exception as exc:
        _LOG.debug("context_length unavailable for %s: %s", artifact, exc)
        return None
    declared = getattr(text, "max_position_embeddings", None) or getattr(text, "max_seq_len", None)
    return declared if isinstance(declared, int) and declared > 0 else None


def coded(exc: BaseException) -> dict[str, Any]:
    """Format a chat failure as ``{"code", "reason", "plain"?}`` for SSE ``error`` events."""
    from actuator.adapters.inference.transformers import NoRoom
    from actuator.errors import plain, refusal_record

    if isinstance(exc, NoRoom):
        code = "conversation_full"
        reason = str(exc)
        facts = {}
    elif isinstance(exc, ActuatorRefusal):
        code = exc.code or "refused"
        reason = str(exc)
        facts = dict(exc.facts or {})
    else:
        said = plain_error(exc)
        if said is None:
            return {"code": "defect", "reason": f"{type(exc).__name__}: {exc}"}
        record = refusal_record(exc)
        code = record["code"]
        reason = said
        facts = dict(record.get("facts") or {})
    sentence = plain(code, {**facts, "during": "chat"})
    return {"code": code, "reason": reason, **({"plain": sentence} if sentence else {})}


def _refused(exc: ActuatorRefusal, code: str) -> ActuatorRefusal:
    return ActuatorRefusal(str(exc), code=code, facts=exc.facts, remedies=exc.remedies)


def _shown_pictures(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Decode ``data:image/...`` parts into PIL images via transformers' ``load_image``."""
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
                    (
                        'A picture is sent as an "image_url" part holding a data: URL '
                        "(data:image/png;base64,...)."
                    ),
                    code="image_unreadable",
                )
            if kind in ("image_url", "input_image"):
                given = part.get("image_url")
                url = given.get("url") if isinstance(given, dict) else given
                if not isinstance(url, str) or not url.startswith("data:image/"):
                    raise ActuatorRefusal(
                        (
                            "A picture is sent as a data: URL (data:image/png;base64,...); a "
                            "web address is not fetched."
                        ),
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
        layers = (
            [int(x) for x in raw_layers if isinstance(x, int) and not isinstance(x, bool)]
            if isinstance(raw_layers, list)
            else []
        )
        return {
            "artifact": str(folder.resolve()),
            "preset": meta.get("preset") if isinstance(meta.get("preset"), str) else None,
            "default_strength": default_strength,
            "layers": layers,
            "model": meta.get("model") if isinstance(meta.get("model"), str) else None,
        }
    return None


def validate_chat_steering(raw: Any, *, allowed_root: Path) -> dict[str, Any] | None:
    """Validate chat ``steering`` payload and strictly confine ``artifact`` inside ``allowed_root`` (zero PyTorch)."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ActuatorRefusal(
            "steering must be an object with 'artifact' and 'strength' in [-3.0, 3.0].",
            code="steering_invalid",
        )

    from actuator.surgery.steer import STEERING_SCHEMA, validate_steering_strength

    raw_strength = 1.0 if raw.get("strength", 1.0) is None else raw.get("strength", 1.0)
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

    if not (
        resolved_dir.is_relative_to(root)
        and weights_file.is_relative_to(root)
        and meta_file.is_relative_to(root)
    ):
        raise ActuatorRefusal(
            "Steering artifact files must stay inside the server's runs directory.",
            code="steering_invalid",
        )
    if not weights_file.is_file() or not meta_file.is_file():
        raise ActuatorRefusal(
            (
                "Steering artifact directory must contain regular steering.safetensors and "
                "steering.json files."
            ),
            code="steering_invalid",
        )
    meta = _read_json(meta_file)
    if meta is None or meta.get("schema") != STEERING_SCHEMA:
        raise ActuatorRefusal(
            f"steering.json must declare schema {STEERING_SCHEMA!r}.", code="steering_invalid"
        )
    return {"artifact": str(resolved_dir), "strength": strength}


def _resolve_base_model(artifact: Path) -> str | None:
    """Resolve the original base model for an adapter, steering artifact, conversion, or receipt."""
    if _is_adapter_dir(artifact) and not (artifact / "config.json").is_file():
        from actuator.adapters.inference.transformers import adapter_base, named

        base = adapter_base(str(artifact))
        return None if base is None else named(base)
    if _is_steering_dir(artifact) and not (artifact / "config.json").is_file():
        meta = _read_json(artifact / "steering.json")
        if isinstance(meta, dict) and isinstance(meta.get("model"), str) and meta["model"]:
            return meta["model"]
    manifest = _read_json(artifact.parent / "convert_manifest.json")
    if manifest and isinstance(manifest.get("source_model"), str) and manifest["source_model"]:
        return manifest["source_model"]
    for candidate in (artifact.parent / "receipt.json", artifact / "receipt.json"):
        receipt = _read_json(candidate)
        if not receipt:
            continue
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
    steering_only = (
        _is_steering_dir(resolved) and not (resolved / "config.json").is_file() and not is_adapter
    )

    images = False
    if not steering_only:
        with suppress(ImportError, OSError, ValueError, RuntimeError):
            from actuator.adapters.loading import holds_processor

            images = holds_processor(str(resolved))

    offered = False
    trained = None
    thinking_target: str | Path | None = (
        base_model
        if steering_only
        else (
            resolved if ((resolved / "config.json").is_file() or base_model is not None) else None
        )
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
        except Exception as exc:
            _LOG.debug("thinking_of fallback for %s: %s", thinking_target, exc)
            offered = False
            trained = None

    return {
        "artifact": str(resolved),
        "is_adapter": is_adapter,
        "base_model": base_model,
        "images": images,
        "thinking": {"offered": offered, "trained": trained},
        "steering": steering_meta,
        "reversible_surgery": reversible_surgery,
    }


@contextmanager
def _closing_iter(iterator: Iterator[str]) -> Iterator[Iterator[str]]:
    try:
        yield iterator
    finally:
        close_fn = getattr(iterator, "close", None)
        if callable(close_fn):
            close_fn()


def _release_gpu_memory() -> None:
    with suppress(ImportError, RuntimeError, OSError):
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()


def _longest(session: Any, prompt: int, max_tokens: int | None) -> int:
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
    device: str | None = None
    dtype: str | None = None
    last_usage: dict[str, Any] | None = None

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
            self.model, steering["artifact"], strength=float(steering["strength"])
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
        except Exception as exc:
            _LOG.debug("chat template fallback: %s", exc)
            prompt = (
                "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)
                + "\nassistant: "
            )

        inputs = self.tokenizer(prompt, return_tensors="pt")
        prompt_tokens = int(inputs["input_ids"].shape[-1])
        device = getattr(self.model, "device", None)
        if device is not None:
            inputs = {k: v.to(device) for k, v in inputs.items()}

        local_stop = threading.Event()
        stop_events = (local_stop, cancel_event) if cancel_event is not None else (local_stop,)
        counted: dict[str, Any] = {"tokens": 0, "first": None, "last": None}

        class _Counting(TextIteratorStreamer):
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
            gen_kwargs["do_sample"] = temperature != 0
            if temperature != 0:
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
            except Exception as exc:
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
        tokens = counted["tokens"]
        first = counted["first"]
        last = counted["last"]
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
        _release_gpu_memory()


@dataclass
class _ImageSession:
    """Warm image-text chat session backed by ``adapters.inference.chat.load_chat(images=True)``."""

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
        _release_gpu_memory()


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


def _bind_hybrid_kernels(model: str) -> bool:
    from actuator.doors.convert import CONVERT_BLOCK_SPEC

    folder = Path(model)
    config = _read_json(folder / "config.json") if folder.is_dir() else None
    if not config or config.get("model_type") not in (
        CONVERT_BLOCK_SPEC["output_model_type"],
        "qwen3_5",
    ):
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
    steering_only = (
        _is_steering_dir(path) and not (path / "config.json").is_file() and not is_adapter
    )
    load_base = (
        base_model or _resolve_base_model(path) if (is_adapter or steering_only) else artifact
    )
    if is_adapter and not load_base:
        raise ActuatorRefusal(
            f"{artifact} is a LoRA adapter without base_model_name_or_path in adapter_config.json."
        )
    if steering_only and not load_base:
        raise ActuatorRefusal(
            f"{artifact} is a steering artifact without a base model recorded in steering.json.",
            code="steering_invalid",
        )
    source, revision = hub_source(str(load_base))

    cuda_ok = torch.cuda.is_available()
    mps_ok = (
        not cuda_ok
        and getattr(torch.backends, "mps", None) is not None
        and torch.backends.mps.is_available()
    )
    if cuda_ok:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        device_map: str | None = "auto"
        place: str | None = None
        _bind_hybrid_kernels(str(load_base))
    elif mps_ok:
        hybrid = _bind_hybrid_kernels(str(load_base))
        dtype = torch.bfloat16 if hybrid else torch.float16
        device_map = None
        place = "mps"
    else:
        _bind_hybrid_kernels(str(load_base))
        dtype = torch.float32
        device_map = None
        place = None

    if not steering_only and (path / "tokenizer_config.json").is_file():
        tokenizer = AutoTokenizer.from_pretrained(artifact)
    else:
        tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)

    def _load_weights(target_dtype: Any, target_place: str | None) -> Any:
        loaded = AutoModelForCausalLM.from_pretrained(
            source, revision=revision, torch_dtype=target_dtype, device_map=device_map
        )
        if target_place is not None:
            loaded = loaded.to(target_place)
        if is_adapter:
            try:
                from peft import PeftModel
            except ModuleNotFoundError:
                raise ActuatorRefusal(
                    "peft is required to load a LoRA adapter for instant adapter-toggled chat."
                ) from None
            loaded = PeftModel.from_pretrained(loaded, artifact)
            if target_place is not None:
                loaded = loaded.to(target_place)
        return loaded

    resolved_dtype = dtype
    resolved_place = place
    if place == "mps":
        try:
            model = _load_weights(dtype, "mps")
        except (RuntimeError, ValueError, TypeError, OSError):
            alt_dtype = torch.float16 if dtype == torch.bfloat16 else torch.bfloat16
            try:
                model = _load_weights(alt_dtype, "mps")
                resolved_dtype = alt_dtype
            except (RuntimeError, ValueError, TypeError, OSError):
                resolved_dtype = torch.float32
                resolved_place = "cpu"
                model = _load_weights(torch.float32, None)
    else:
        model = _load_weights(dtype, place)

    model.eval()
    actual_device = str(
        getattr(model, "device", None) or resolved_place or ("cuda" if cuda_ok else "cpu")
    )
    actual_dtype = str(getattr(model, "dtype", None) or resolved_dtype).removeprefix("torch.")
    return _LoadedModel(
        key=artifact,
        artifact=artifact,
        is_adapter=is_adapter,
        base_model=load_base if (is_adapter or steering_only) else _resolve_base_model(path),
        model=model,
        tokenizer=tokenizer,
        is_steering_only=steering_only,
        device=actual_device,
        dtype=actual_dtype,
    )
