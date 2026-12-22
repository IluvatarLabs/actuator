# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Warm chat session manager, local model discovery, and persistent chat thread store."""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_text
from actuator.server.chat._model import (
    _carries_image,
    _closing_iter,
    _default_loader,
    _extract_text_content,
    _image_loader,
    _ImageSession,
    _LoadedModel,
    _messages_to_system_and_prompt,
    _no_usage,
    _refused,
    _shown_pictures,
    _stream_ollama_loopback,
    coded,
    inspect_chat_artifact,
    inspect_external_backend,
    is_external_chat_backend,
    normalize_chat_backend_spec,
)

_THREAD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
MAX_THREAD_BYTES = 4 * 1024 * 1024
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


class ChatSessionManager:
    """Manages one warm model session with 0-second adapter-toggled Compare Chat."""

    def __init__(
        self,
        admission_lock: Any,
        has_active_jobs: Callable[[], bool],
        *,
        loader: Callable[..., Any] | None = None,
        external_completer: Callable[..., tuple[str, dict[str, int]]] | None = None,
        allowed_steering_root: Path | str | None = None,
    ) -> None:
        self._lock = admission_lock
        self._has_active_jobs = has_active_jobs
        self._loader = loader or _default_loader
        self._external_completer = external_completer
        self._images = _image_loader if loader is None else None
        self.allowed_steering_root: Path | None = (
            Path(allowed_steering_root).resolve() if allowed_steering_root is not None else None
        )
        self._warm: Any | None = None
        self._closed = False

    @property
    def warm_artifact(self) -> str | None:
        return None if self._warm is None else getattr(self._warm, "artifact", None)

    @property
    def warm_device(self) -> str | None:
        return None if self._warm is None else getattr(self._warm, "device", None)

    @property
    def warm_dtype(self) -> str | None:
        return None if self._warm is None else getattr(self._warm, "dtype", None)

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
        allow_unisolated_cli: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(messages, list) or not messages:
            raise ActuatorRefusal(
                "give messages, the conversation so far, oldest first, ending with the user's turn"
            )
        if is_external_chat_backend(artifact):
            if temperature is not None and (
                isinstance(temperature, bool)
                or not isinstance(temperature, (int, float))
                or temperature < 0
            ):
                raise ActuatorRefusal("temperature must be a non-negative number")
            if max_tokens is not None and (
                isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0
            ):
                raise ActuatorRefusal("max_tokens must be a positive integer")
            if compare:
                raise ActuatorRefusal(
                    "Side-by-side adapter Compare Chat requires a local model or trained run; "
                    "turn off Compare to chat with an external backend.",
                    code="compare_unsupported",
                )
            if _carries_image(messages):
                raise ActuatorRefusal(
                    f"{artifact} accepts text messages only; send without an image.",
                    code="images_unsupported",
                )
            if steering is not None:
                raise ActuatorRefusal(
                    (
                        "Live steering vectors require a local transformers model, not an "
                        "external backend."
                    ),
                    code="steering_invalid",
                )
            info = inspect_external_backend(artifact, allow_unisolated_cli=allow_unisolated_cli)
            info["thinking_chosen"] = None
            return info

        self.refuse_without_engine()
        from actuator.adapters.inference.chat import chosen_thinking, require_settings

        require_settings(temperature=temperature, max_tokens=max_tokens, thinking=thinking)
        info = inspect_chat_artifact(artifact)
        try:
            info["thinking_chosen"] = chosen_thinking(
                info["artifact"], thinking, info["thinking"]["offered"], info["thinking"]["trained"]
            )
        except ActuatorRefusal as exc:
            raise _refused(exc, "thinking_unsupported") from None
        if compare and (_carries_image(messages) or _carries_image(original_messages)):
            raise ActuatorRefusal(
                (
                    "Image messages are not supported in side-by-side compare yet; send "
                    "without the image."
                ),
                code="images_in_compare",
            )
        if _carries_image(messages) and not info["images"]:
            raise ActuatorRefusal(
                (
                    f"{artifact} reads text only (no saved image processor); send text "
                    "without an image."
                ),
                code="images_unsupported",
            )
        if steering is not None and _carries_image(messages):
            raise ActuatorRefusal(
                "Live steering is not supported on image messages yet; send text without an image.",
                code="steering_invalid",
            )
        return info

    def refuse_without_engine(self) -> None:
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
                (
                    "Chat is paused while a training or export job runs so the job gets full "
                    "GPU memory. Chat again when it finishes."
                ),
                code="chat_busy",
            )

    def _ensure_loaded(self, artifact: str, base_model: str | None = None) -> Any:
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
        if self._images is None:
            raise ActuatorRefusal("this server's chat answers text only", code="images_unsupported")
        self._admit_locked()
        warm = self._warm
        if isinstance(warm, _ImageSession) and (warm.artifact, warm.settings) == (
            artifact,
            settings,
        ):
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

    def _stream_external_reply(
        self,
        info: dict[str, Any],
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        allow_unisolated_cli: bool = False,
        mask_pii: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[dict[str, Any]]:
        if self._closed:
            yield {
                "event": "error",
                "data": coded(
                    ActuatorRefusal(
                        "the server is stopping; start it again to chat",
                        code="chat_busy",
                        facts={"stopping": True},
                    )
                ),
            }
            return
        if cancel_event is not None and cancel_event.is_set():
            return

        provider_info = info["provider"]
        backend_kind = str(info.get("backend") or provider_info.get("kind") or "external")
        yield {
            "event": "meta",
            "data": {
                "artifact": info["artifact"],
                "backend": backend_kind,
                "external": True,
                "is_adapter": False,
                "base_model": None,
                "device": "external",
                "dtype": None,
                "mode": "single",
            },
        }
        chunks: list[str] = []
        usage: dict[str, Any] = _no_usage()
        try:
            use_ollama = (
                self._external_completer is None
                and backend_kind == "ollama"
                and not bool(provider_info.get("is_remote", False))
                and not mask_pii
                and bool(provider_info.get("model"))
            )
            if use_ollama:
                token_iter, usage_box = _stream_ollama_loopback(
                    base_url=str(provider_info.get("base_url") or "http://127.0.0.1:11434/v1"),
                    model=str(provider_info["model"]),
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    cancel_event=cancel_event,
                )
                with _closing_iter(token_iter) as tokens:
                    for token in tokens:
                        if cancel_event is not None and cancel_event.is_set():
                            return
                        chunks.append(token)
                        yield {"event": "delta", "data": {"side": "trained", "delta": token}}
                usage = usage_box
            else:
                from actuator.eval.providers import complete_text_with_usage

                system_prompt, prompt_text = _messages_to_system_and_prompt(messages)
                completer = self._external_completer or complete_text_with_usage
                started = time.monotonic()
                text, raw_usage = completer(
                    normalize_chat_backend_spec(str(info["artifact"])),
                    prompt_text,
                    system_prompt=system_prompt,
                    temperature=0.0 if temperature is None else float(temperature),
                    max_tokens=1024 if max_tokens is None else int(max_tokens),
                    mask_pii=mask_pii,
                    emit_notice=False,
                    required_capability="generation",
                    allow_unisolated_cli=allow_unisolated_cli,
                )
                elapsed = time.monotonic() - started
                if cancel_event is not None and cancel_event.is_set():
                    return
                if text:
                    chunks.append(text)
                    yield {"event": "delta", "data": {"side": "trained", "delta": text}}
                p_tok = raw_usage.get("prompt_tokens") if isinstance(raw_usage, Mapping) else None
                c_tok = (
                    raw_usage.get("completion_tokens") if isinstance(raw_usage, Mapping) else None
                )
                usage = {
                    "prompt_tokens": p_tok if isinstance(p_tok, int) and p_tok > 0 else None,
                    "completion_tokens": c_tok if isinstance(c_tok, int) and c_tok > 0 else None,
                    "tokens_per_second": float(c_tok) / elapsed
                    if isinstance(c_tok, int) and c_tok > 0 and elapsed > 0
                    else None,
                    "first_token_seconds": elapsed,
                }
        except Exception as exc:
            yield {"event": "error", "data": coded(exc)}
            return
        if cancel_event is not None and cancel_event.is_set():
            return
        yield {
            "event": "done",
            "data": {"message": {"role": "assistant", "content": "".join(chunks)}, "usage": usage},
        }

    def stream_reply(
        self,
        artifact: str,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        thinking: bool | None = None,
        steering: dict[str, Any] | None = None,
        allow_unisolated_cli: bool = False,
        mask_pii: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield SSE events (``meta``, ``delta``, ``done`` / ``error``) for a single chat turn."""
        info = self._validate_request(
            artifact,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            thinking=thinking,
            steering=steering,
            allow_unisolated_cli=allow_unisolated_cli,
        )
        if info.get("external"):
            yield from self._stream_external_reply(
                info,
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                allow_unisolated_cli=allow_unisolated_cli,
                mask_pii=mask_pii,
                cancel_event=cancel_event,
            )
            return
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
            except Exception as exc:
                yield {"event": "error", "data": coded(exc)}
                return
            meta_data: dict[str, Any] = {
                "artifact": resolved,
                "backend": "transformers",
                "external": False,
                "is_adapter": bool(getattr(session, "is_adapter", info["is_adapter"])),
                "base_model": info["base_model"],
                "device": getattr(session, "device", None),
                "dtype": getattr(session, "dtype", None),
                "mode": "single",
                **({"steering": steering} if steering is not None else {}),
            }
            yield {"event": "meta", "data": meta_data}
            chunks: list[str] = []
            try:
                yield from self._answer(
                    session,
                    messages,
                    "trained",
                    chunks,
                    use_adapter=True,
                    settings=settings,
                    steering=steering,
                    cancel_event=cancel_event,
                )
            except Exception as exc:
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

    @staticmethod
    def _compare_mode(
        session: Any,
        resolved: str,
        base_id: str | None,
        compare_model: str | None,
        steering: dict[str, Any] | None,
        only: str | None,
    ) -> tuple[str, bool]:
        is_steering_only = bool(getattr(session, "is_steering_only", False))
        same_base = compare_model is None or compare_model == getattr(session, "base_model", None)
        same_as_loaded = False
        if base_id is not None:
            if resolved == base_id:
                same_as_loaded = True
            else:
                with suppress(OSError, RuntimeError, ValueError):
                    cand = Path(base_id).expanduser()
                    same_as_loaded = cand.exists() and str(cand.resolve()) == resolved
        adapter_toggle = bool(getattr(session, "is_adapter", False)) and same_base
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
        return mode_label, instant_toggle

    def _run_compare_side(
        self,
        session: Any,
        side: str,
        msgs: list[dict[str, Any]],
        state: dict[str, Any],
        *,
        use_adapter: bool,
        steering: dict[str, Any] | None,
    ) -> Iterator[dict[str, Any]]:
        state["failing_side"] = side
        chunks: list[str] = state["base_chunks"] if side == "base" else state["trained_chunks"]
        cancel_event = state["cancel_event"]
        yield from self._answer(
            session,
            msgs,
            side,
            chunks,
            use_adapter=use_adapter,
            settings=state["settings"],
            steering=steering,
            cancel_event=cancel_event,
        )
        state["usage"][side] = getattr(session, "last_usage", None) or _no_usage()
        if cancel_event is not None and cancel_event.is_set():
            return
        yield {
            "event": "side_done",
            "data": {"side": side, "content": "".join(chunks), "usage": state["usage"][side]},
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
        """Yield SSE events for side-by-side Compare Chat (instant toggle or sequential)."""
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
            except Exception as exc:
                yield {"event": "error", "data": coded(exc)}
                return
            mode_label, instant_toggle = self._compare_mode(
                session, resolved, base_id, compare_model, steering, only
            )
            yield {
                "event": "meta",
                "data": {
                    "artifact": resolved,
                    "backend": "transformers",
                    "external": False,
                    "base_model": base_id,
                    "device": getattr(session, "device", None),
                    "dtype": getattr(session, "dtype", None),
                    "mode": mode_label,
                    "instant_toggle": instant_toggle,
                    **({"steering": steering} if steering is not None else {}),
                },
            }
            state: dict[str, Any] = {
                "trained_chunks": [],
                "base_chunks": [],
                "usage": {"trained": _no_usage(), "base": _no_usage()},
                "settings": settings,
                "cancel_event": cancel_event,
                "failing_side": "base" if (instant_toggle or only == "base") else "trained",
            }
            try:
                if instant_toggle:
                    yield from self._run_compare_side(
                        session, "base", base_msgs, state, use_adapter=False, steering=None
                    )
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    if only is None:
                        yield from self._run_compare_side(
                            session, "trained", messages, state, use_adapter=True, steering=steering
                        )
                else:
                    if only is None:
                        yield from self._run_compare_side(
                            session, "trained", messages, state, use_adapter=True, steering=steering
                        )
                        if cancel_event is not None and cancel_event.is_set():
                            return
                    state["failing_side"] = "base"
                    if not base_id:
                        raise ActuatorRefusal(
                            (
                                "No original base model was recorded for this merged "
                                "checkpoint; pass compare_model to choose a baseline model."
                            ),
                            code="no_original_model",
                        )
                    base_session = self._loader(base_id)
                    try:
                        yield from self._run_compare_side(
                            base_session, "base", base_msgs, state, use_adapter=True, steering=None
                        )
                    finally:
                        with suppress(Exception):
                            base_session.close()
            except Exception as exc:
                error = coded(exc)
                if not isinstance(exc, ActuatorRefusal) and (
                    instant_toggle
                    or state["failing_side"] == "trained"
                    or error["code"] == "out_of_memory"
                ):
                    self._close_locked()
                yield {"event": "error", "data": {**error, "side": state["failing_side"]}}
                return

            if cancel_event is not None and cancel_event.is_set():
                return
            done: dict[str, Any] = {
                "original_reply": "".join(state["base_chunks"]),
                "instant_toggle": instant_toggle,
            }
            if only is None:
                done = {
                    "message": {"role": "assistant", "content": "".join(state["trained_chunks"])},
                    **done,
                    "usage": state["usage"],
                }
            else:
                done["usage"] = {"base": state["usage"]["base"]}
            yield {"event": "done", "data": done}

    def free_for_job(self) -> str | None:
        with self._lock:
            if self._warm is None:
                return None
            self._close_locked()
        return (
            "Closed the warm chat model to free GPU memory for this job; you can chat again "
            "when it finishes."
        )

    def unload_locked(self) -> bool:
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
            session = self._warm
            self._warm = None
            with suppress(Exception):
                session.close()


def detect_local_models(*, ollama_endpoint: str = "http://127.0.0.1:11434") -> dict[str, Any]:
    """Auto-detect installed Ollama models and locally cached Hugging Face models."""
    ollama_models: list[dict[str, Any]] = []
    ollama_reachable = False
    try:
        from actuator.eval.providers import _NoRedirectHandler, validate_provider_url

        tags_url = f"{ollama_endpoint.rstrip('/')}/api/tags"
        validate_provider_url(tags_url, allow_loopback=True, require_dns=True)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())
        with opener.open(urllib.request.Request(tags_url), timeout=0.8) as resp:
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
    with suppress(ImportError, OSError, ValueError):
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

    return {
        "ollama_reachable": ollama_reachable,
        "ollama": ollama_models,
        "cached_hf": cached_hf,
        "recommended": ollama_models[0] if ollama_models else (cached_hf[0] if cached_hf else None),
    }


def validate_thread_id(raw: Any) -> str:
    """Validate a persistent chat thread id (alphanumeric/hyphen/underscore, zero path traversal)."""
    if not isinstance(raw, str):
        raise ActuatorRefusal(
            "thread_id must be a string made of letters, digits, hyphens, or underscores.",
            code="invalid_thread_id",
        )
    cleaned = raw.strip()
    if (
        not cleaned
        or ".." in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or "\x00" in cleaned
        or not _THREAD_ID_RE.fullmatch(cleaned)
        or cleaned.split(".", 1)[0].upper() in _WINDOWS_RESERVED_NAMES
    ):
        raise ActuatorRefusal(
            f"Invalid thread_id {raw!r}; only letters, digits, hyphens, and underscores (1-64 chars, "
            "excluding reserved system names) are allowed.",
            code="invalid_thread_id",
        )
    return cleaned


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ChatThreadStore:
    """Persistent disk store for chat threads under ``<root>/chats/<thread_id>.json``."""

    def __init__(self, root: Path | str) -> None:
        self._root = Path(root).resolve()
        self._chats_dir = self._root / "chats"
        self._lock = threading.Lock()

    @property
    def chats_dir(self) -> Path:
        return self._chats_dir

    def _ensure_dir(self) -> Path:
        if self._chats_dir.is_symlink():
            raise ActuatorRefusal(
                "Chats folder cannot be a symbolic link.", code="invalid_thread_id"
            )
        self._chats_dir.mkdir(parents=True, exist_ok=True)
        resolved = self._chats_dir.resolve()
        if not resolved.is_relative_to(self._root):
            raise ActuatorRefusal(
                "Chats folder must stay inside the server's data directory.",
                code="invalid_thread_id",
            )
        return resolved

    def _thread_path(self, thread_id: str) -> Path:
        valid_id = validate_thread_id(thread_id)
        base = self._ensure_dir()
        candidate = base / f"{valid_id}.json"
        if candidate.is_symlink():
            raise ActuatorRefusal(
                f"Chat thread {valid_id!r} cannot be a symbolic link.", code="invalid_thread_id"
            )
        resolved = candidate.resolve(strict=False)
        if not resolved.is_relative_to(base) or resolved.parent != base:
            raise ActuatorRefusal(
                f"Chat thread path for {valid_id!r} escaped the chats directory.",
                code="invalid_thread_id",
            )
        return resolved

    def _read_thread_file(self, path: Path) -> dict[str, Any] | None:
        if path.is_symlink() or not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    @staticmethod
    def _summary(thread: Mapping[str, Any]) -> dict[str, Any]:
        messages = thread.get("messages")
        turns = thread.get("turns")
        count = (
            len(turns)
            if isinstance(turns, list) and turns
            else (len(messages) if isinstance(messages, list) else 0)
        )
        return {
            "id": str(thread.get("id") or ""),
            "title": str(thread.get("title") or "Untitled chat"),
            "backend": thread.get("backend"),
            "artifact": thread.get("artifact"),
            "job_id": thread.get("job_id"),
            "message_count": count,
            "created_at": thread.get("created_at"),
            "updated_at": thread.get("updated_at"),
        }

    def list_threads(self) -> list[dict[str, Any]]:
        with self._lock:
            if not self._chats_dir.is_dir() or self._chats_dir.is_symlink():
                return []
            base = self._chats_dir.resolve()
            if not base.is_relative_to(self._root):
                return []
            items: list[dict[str, Any]] = []
            for entry in base.glob("*.json"):
                if entry.is_symlink() or not _THREAD_ID_RE.fullmatch(entry.stem):
                    continue
                data = self._read_thread_file(entry)
                if data is None:
                    continue
                data.setdefault("id", entry.stem)
                items.append(self._summary(data))
            items.sort(key=lambda item: str(item.get("updated_at") or ""), reverse=True)
            return items

    def get_thread(self, thread_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._read_thread_file(self._thread_path(thread_id))

    @staticmethod
    def _derive_title(
        title_raw: str | None,
        turns: list[Any] | None,
        messages: list[Any] | None,
        existing: dict[str, Any] | None,
    ) -> str:
        derived = (title_raw or "").strip()
        if (
            not derived
            and isinstance(turns, list)
            and turns
            and isinstance(turns[0], dict)
            and isinstance(turns[0].get("text"), str)
        ):
            derived = turns[0]["text"].strip()[:64]
        if not derived and isinstance(messages, list):
            for msg in messages:
                if isinstance(msg, dict) and msg.get("role") == "user":
                    text = _extract_text_content(msg.get("content")).strip()
                    if text:
                        derived = text[:64]
                        break
        if not derived:
            derived = (
                str(existing.get("title"))
                if isinstance(existing, dict) and existing.get("title")
                else "Untitled chat"
            )
        return derived[:120]

    def save_thread(self, body: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
        if not isinstance(body, Mapping):
            raise ActuatorRefusal("Chat thread payload must be a JSON object.")
        raw_id = body.get("id")
        thread_id = (
            f"chat-{uuid.uuid4().hex[:12]}"
            if (raw_id is None or (isinstance(raw_id, str) and not raw_id.strip()))
            else validate_thread_id(raw_id)
        )
        title_raw = body.get("title")
        messages = body.get("messages")
        turns = body.get("turns")
        settings = body.get("settings")
        if title_raw is not None and not isinstance(title_raw, str):
            raise ActuatorRefusal("title must be a string")
        if messages is not None and not isinstance(messages, list):
            raise ActuatorRefusal("messages must be a list")
        if turns is not None and not isinstance(turns, list):
            raise ActuatorRefusal("turns must be a list")
        if settings is not None and not isinstance(settings, dict):
            raise ActuatorRefusal("settings must be an object")

        with self._lock:
            path = self._thread_path(thread_id)
            existing = self._read_thread_file(path)
            created = existing is None
            now = _utc_now_iso()
            created_at = (
                existing["created_at"]
                if isinstance(existing, dict) and isinstance(existing.get("created_at"), str)
                else now
            )
            record: dict[str, Any] = {
                "id": thread_id,
                "title": self._derive_title(title_raw, turns, messages, existing),
                "backend": body.get("backend", existing.get("backend") if existing else None),
                "artifact": body.get("artifact", existing.get("artifact") if existing else None),
                "job_id": body.get("job_id", existing.get("job_id") if existing else None),
                "messages": list(messages)
                if messages is not None
                else (list(existing.get("messages", [])) if existing else []),
                "turns": list(turns)
                if turns is not None
                else (list(existing.get("turns", [])) if existing else []),
                "settings": dict(settings)
                if settings is not None
                else (dict(existing.get("settings", {})) if existing else {}),
                "created_at": created_at,
                "updated_at": now,
            }
            encoded = json.dumps(record, indent=2, ensure_ascii=False) + "\n"
            if len(encoded.encode("utf-8")) > MAX_THREAD_BYTES:
                raise ActuatorRefusal(
                    f"Chat thread exceeds the {MAX_THREAD_BYTES // (1024 * 1024)} MiB size limit.",
                    code="payload_too_large",
                )
            atomic_write_text(path, encoded)
            return record, created

    def delete_thread(self, thread_id: str) -> bool:
        with self._lock:
            path = self._thread_path(thread_id)
            if not path.is_file():
                return False
            path.unlink()
            return True
