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
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, plain_error

_IMAGE_PARTS = ("image_url", "input_image")


def _carries_image(messages: Any) -> bool:
    if not isinstance(messages, list):
        return False
    return any(
        isinstance(part, dict) and part.get("type") in _IMAGE_PARTS
        for message in messages
        if isinstance(message, dict) and isinstance(message.get("content"), list)
        for part in message["content"]
    )


def _is_adapter_dir(path: Path) -> bool:
    return path.is_dir() and (path / "adapter_config.json").is_file()


def _is_model_dir(path: Path) -> bool:
    return path.is_dir() and (
        (path / "config.json").is_file() or (path / "adapter_config.json").is_file()
    )


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def inspect_chat_artifact(artifact: str | Path) -> dict[str, Any]:
    """Inspect a model or LoRA adapter directory without loading weights."""
    resolved = Path(str(artifact)).expanduser().resolve()
    if not _is_model_dir(resolved):
        raise ActuatorRefusal(
            f"{artifact} is not a model directory (no config.json or adapter_config.json). "
            "Give a run's saved adapter or export directory, or any Hugging Face model directory."
        )

    is_adapter = _is_adapter_dir(resolved)
    base_model: str | None = None
    if is_adapter:
        adapter_cfg = _read_json(resolved / "adapter_config.json") or {}
        base_model = adapter_cfg.get("base_model_name_or_path")

    # Also check sibling/parent receipt.json for base model provenance (used for merged runs).
    for candidate in (resolved.parent / "receipt.json", resolved / "receipt.json"):
        receipt = _read_json(candidate)
        if receipt:
            if not base_model:
                model_block = receipt.get("model") or receipt.get("run") or {}
                base_model = (
                    model_block.get("base_model")
                    or model_block.get("id")
                    or model_block.get("model")
                    or (receipt.get("provenance") or {}).get("base_model")
                )
            break

    images = False
    with suppress(Exception):
        from actuator.adapters.loading import holds_processor

        if (resolved / "config.json").is_file():
            images = holds_processor(str(resolved))

    offered, trained = False, None
    if (resolved / "config.json").is_file():
        try:
            from actuator.adapters.inference.chat import thinking_of

            offered, trained = thinking_of(resolved)
        except OSError as exc:
            raise ActuatorRefusal(
                f"{artifact} holds no model chat can load ({' '.join(str(exc).split())})."
            ) from None
        except ValueError as exc:
            plain = plain_error(exc)
            if plain is None:
                raise
            raise ActuatorRefusal(plain) from None
        except Exception:
            offered, trained = False, None

    return {
        "artifact": str(resolved),
        "is_adapter": is_adapter,
        "base_model": base_model,
        "images": images,
        "thinking": {"offered": offered, "trained": trained},
    }


def _resolve_base_model(artifact: Path) -> str | None:
    if _is_adapter_dir(artifact):
        cfg = _read_json(artifact / "adapter_config.json") or {}
        if cfg.get("base_model_name_or_path"):
            return str(cfg["base_model_name_or_path"])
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
    adapter_enabled: bool = True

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

    def stream_tokens(
        self,
        messages: list[dict[str, Any]],
        *,
        use_adapter: bool = True,
        temperature: float | None = None,
        max_tokens: int | None = None,
        thinking: bool | None = None,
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
        device = getattr(self.model, "device", None)
        if device is not None:
            inputs = {k: v.to(device) for k, v in inputs.items()}

        local_stop = threading.Event()
        stop_events = (local_stop, cancel_event) if cancel_event is not None else (local_stop,)
        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        gen_kwargs: dict[str, Any] = {
            **inputs,
            "streamer": streamer,
            "max_new_tokens": max_tokens or 512,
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
                with torch.inference_mode(), self._adapter_context(use_adapter):
                    self.model.generate(**gen_kwargs)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
            finally:
                with suppress(Exception):
                    streamer.end()

        thread = threading.Thread(target=_worker, daemon=True)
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


def _default_loader(artifact: str, *, base_model: str | None = None) -> _LoadedModel:
    """Load an adapter (base + PEFT) or full model once into memory."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = Path(artifact)
    is_adapter = _is_adapter_dir(path)
    load_base = base_model or _resolve_base_model(path) if is_adapter else artifact
    if is_adapter and not load_base:
        raise ActuatorRefusal(
            f"{artifact} is a LoRA adapter without base_model_name_or_path in adapter_config.json."
        )

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else (
        torch.float16 if torch.cuda.is_available() else torch.float32
    )
    device_map = "auto" if torch.cuda.is_available() else None
    tok_source = artifact if (path / "tokenizer_config.json").is_file() else str(load_base)
    tokenizer = AutoTokenizer.from_pretrained(tok_source)
    model = AutoModelForCausalLM.from_pretrained(
        str(load_base),
        torch_dtype=dtype,
        device_map=device_map,
    )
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
        base_model=load_base if is_adapter else _resolve_base_model(path),
        model=model,
        tokenizer=tokenizer,
    )


class ChatSessionManager:
    """Manages one warm model session with 0-second adapter-toggled Compare Chat."""

    def __init__(
        self,
        admission_lock: Any,
        has_active_jobs: Callable[[], bool],
        *,
        loader: Callable[..., Any] | None = None,
    ) -> None:
        self._lock = admission_lock
        self._has_active_jobs = has_active_jobs
        self._loader = loader or _default_loader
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
    ) -> dict[str, Any]:
        from actuator.adapters.inference.chat import chosen_thinking, require_settings

        require_settings(temperature=temperature, max_tokens=max_tokens, thinking=thinking)
        if not isinstance(messages, list) or not messages:
            raise ActuatorRefusal(
                "give messages, the conversation so far, oldest first, ending with the user's turn"
            )
        info = inspect_chat_artifact(artifact)
        if thinking is not None:
            chosen_thinking(
                info["artifact"],
                thinking,
                info["thinking"]["offered"],
                info["thinking"]["trained"],
            )
        if compare and (_carries_image(messages) or _carries_image(original_messages)):
            raise ActuatorRefusal(
                "Image messages are not supported in side-by-side compare yet; send without the image."
            )
        if _carries_image(messages) and not info["images"]:
            raise ActuatorRefusal(
                f"{artifact} reads text only (no saved image processor); send text without an image."
            )
        return info

    def _ensure_loaded(self, artifact: str, base_model: str | None = None) -> Any:
        # Caller holds self._lock
        if self._closed:
            raise ActuatorRefusal("the server is stopping; start it again to chat")
        if self._has_active_jobs():
            raise ActuatorRefusal(
                "Chat is paused while a training or export job runs so the job gets full GPU memory. "
                "Chat again when it finishes."
            )
        if self._warm is not None and getattr(self._warm, "artifact", None) == artifact:
            return self._warm
        self._close_locked()
        self._warm = self._loader(artifact, base_model=base_model)
        return self._warm

    def stream_reply(
        self,
        artifact: str,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        thinking: bool | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield SSE event dicts for a single streaming turn."""
        info = self._validate_request(
            artifact,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            thinking=thinking,
        )
        resolved = info["artifact"]
        with self._lock:
            if cancel_event is not None and cancel_event.is_set():
                return
            session = self._ensure_loaded(resolved, base_model=info["base_model"])
            yield {
                "event": "meta",
                "data": {
                    "artifact": resolved,
                    "is_adapter": bool(getattr(session, "is_adapter", info["is_adapter"])),
                    "base_model": info["base_model"],
                    "mode": "single",
                },
            }
            chunks: list[str] = []
            try:
                with _closing_iter(
                    session.stream_tokens(
                        messages,
                        use_adapter=True,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        thinking=thinking,
                        cancel_event=cancel_event,
                    )
                ) as tokens:
                    for token in tokens:
                        if cancel_event is not None and cancel_event.is_set():
                            return
                        chunks.append(token)
                        yield {"event": "delta", "data": {"side": "trained", "delta": token}}
            except ActuatorRefusal as exc:
                yield {"event": "error", "data": {"reason": str(exc)}}
                return
            except Exception as exc:  # noqa: BLE001
                self._close_locked()
                plain = plain_error(exc) or str(exc)
                yield {"event": "error", "data": {"reason": plain}}
                return
            if cancel_event is not None and cancel_event.is_set():
                return
            yield {
                "event": "done",
                "data": {
                    "message": {"role": "assistant", "content": "".join(chunks)},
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
        cancel_event: threading.Event | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield SSE events for side-by-side Compare Chat.

        For LoRA adapters, toggles ``disable_adapter()`` / ``enable_adapter()`` on the
        single warm base model in 1x VRAM with 0-second switching latency!
        """
        info = self._validate_request(
            artifact,
            messages,
            compare=True,
            original_messages=original_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            thinking=thinking,
        )
        resolved = info["artifact"]
        base_msgs = original_messages if original_messages is not None else messages
        base_id = compare_model or info["base_model"]

        with self._lock:
            if cancel_event is not None and cancel_event.is_set():
                return
            session = self._ensure_loaded(resolved, base_model=base_id)
            adapter_toggle = bool(getattr(session, "is_adapter", False)) and (
                compare_model is None or compare_model == getattr(session, "base_model", None)
            )
            yield {
                "event": "meta",
                "data": {
                    "artifact": resolved,
                    "base_model": base_id,
                    "mode": "adapter_toggle" if adapter_toggle else "sequential",
                    "instant_toggle": adapter_toggle,
                },
            }

            trained_chunks: list[str] = []
            base_chunks: list[str] = []
            try:
                if adapter_toggle:
                    # 1. Base model answer with LoRA adapter disabled — 0s switch, 1x VRAM!
                    with _closing_iter(
                        session.stream_tokens(
                            base_msgs,
                            use_adapter=False,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            thinking=thinking,
                            cancel_event=cancel_event,
                        )
                    ) as tokens:
                        for token in tokens:
                            if cancel_event is not None and cancel_event.is_set():
                                return
                            base_chunks.append(token)
                            yield {"event": "delta", "data": {"side": "base", "delta": token}}
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    # 2. Trained answer with LoRA adapter enabled — same warm weights!
                    with _closing_iter(
                        session.stream_tokens(
                            messages,
                            use_adapter=True,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            thinking=thinking,
                            cancel_event=cancel_event,
                        )
                    ) as tokens:
                        for token in tokens:
                            if cancel_event is not None and cancel_event.is_set():
                                return
                            trained_chunks.append(token)
                            yield {"event": "delta", "data": {"side": "trained", "delta": token}}
                else:
                    # Merged/full checkpoint: stream trained from warm session, then base model.
                    with _closing_iter(
                        session.stream_tokens(
                            messages,
                            use_adapter=True,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            thinking=thinking,
                            cancel_event=cancel_event,
                        )
                    ) as tokens:
                        for token in tokens:
                            if cancel_event is not None and cancel_event.is_set():
                                return
                            trained_chunks.append(token)
                            yield {"event": "delta", "data": {"side": "trained", "delta": token}}
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    if not base_id:
                        raise ActuatorRefusal(
                            "No original base model was recorded for this merged checkpoint; "
                            "pass compare_model to choose a baseline model."
                        )
                    base_session = self._loader(base_id)
                    try:
                        with _closing_iter(
                            base_session.stream_tokens(
                                base_msgs,
                                use_adapter=True,
                                temperature=temperature,
                                max_tokens=max_tokens,
                                thinking=thinking,
                                cancel_event=cancel_event,
                            )
                        ) as tokens:
                            for token in tokens:
                                if cancel_event is not None and cancel_event.is_set():
                                    return
                                base_chunks.append(token)
                                yield {"event": "delta", "data": {"side": "base", "delta": token}}
                    finally:
                        with suppress(Exception):
                            base_session.close()
            except ActuatorRefusal as exc:
                yield {"event": "error", "data": {"reason": str(exc)}}
                return
            except Exception as exc:  # noqa: BLE001
                self._close_locked()
                plain = plain_error(exc) or str(exc)
                yield {"event": "error", "data": {"reason": plain}}
                return

            if cancel_event is not None and cancel_event.is_set():
                return
            yield {
                "event": "done",
                "data": {
                    "message": {"role": "assistant", "content": "".join(trained_chunks)},
                    "original_reply": "".join(base_chunks),
                    "instant_toggle": adapter_toggle,
                },
            }

    def reply(
        self,
        artifact: str,
        messages: list[dict[str, Any]],
        *,
        compare: bool = False,
        original_messages: list[dict[str, Any]] | None = None,
        compare_model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        thinking: bool | None = None,
    ) -> dict[str, Any]:
        """Synchronous JSON turn (compatible with POST /v0/chat)."""
        stream = (
            self.stream_compare(
                artifact,
                messages,
                original_messages=original_messages,
                compare_model=compare_model,
                temperature=temperature,
                max_tokens=max_tokens,
                thinking=thinking,
            )
            if compare
            else self.stream_reply(
                artifact,
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                thinking=thinking,
            )
        )
        result: dict[str, Any] | None = None
        for event in stream:
            if event["event"] == "error":
                raise ActuatorRefusal(event["data"]["reason"])
            if event["event"] == "done":
                result = event["data"]
        if result is None:
            raise ActuatorRefusal("Chat finished without producing a reply.")
        return result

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
