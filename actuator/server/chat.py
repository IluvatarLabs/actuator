# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Chat: with a trained run, a model on this computer or a provider, and the chats kept."""

from __future__ import annotations

import asyncio
import copy
import gc
import json
import logging
import re
import sqlite3
import sys
import threading
import time
import uuid
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import closing, suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, StrictBool

from actuator import engine
from actuator.adapters.inference.chat import (
    ChatSession as ChatSession,
    chat_images,
    chosen_thinking,
    load_chat,
    require_settings,
    thinking_of,
)
from actuator.adapters.inference.transformers import (
    NoRoom,
    model_config,
)
from actuator.adapters.mlx._peft import is_mlx_adapter_dir
from actuator.errors import ActuatorRefusal, as_refusal, plain, refusal_record
from actuator.eval import providers
from actuator.harness._traces_records import content_text
from actuator.io.safe_tree import check_regular_dir, check_regular_file
from actuator.io.sqlite import open_sqlite
from actuator.net.http import LoopbackHTTPClient, PostSendHTTPError
from actuator.recipes.pipeline.types import started_from
from actuator.recipes.schema import hub_source
from actuator.server.jobs.store import DB_NAME
from actuator.server.summary import Payload, part, read_json
from actuator.server.web import (
    Answer,
    Asked,
    Body,
    Context,
    Ctx,
    Events,
    NotFound,
    Request,
    Response,
    Routes,
    event_stream,
    file_name,
    found,
)
from actuator.surgery.steer import (
    STEERING_SCHEMA,
    SteeringHookManager,
    validate_steering_strength,
)

logger = logging.getLogger(__name__)
MAX_CHAT_BYTES = 4 * 1024 * 1024
_EXTERNAL = re.compile(r"(?i)(cli:|https?://|(ollama|openai|anthropic|openrouter|vllm)[:/])")
_SAVED_AS = ("adapter", "export-adapter", "model", "export-native", "merged")
_PICTURES = ("image_url", "input_image", "image")
_NO_USAGE = dict.fromkeys(
    ("prompt_tokens", "completion_tokens", "tokens_per_second", "first_token_seconds")
)
_BAD_ID = "invalid_thread_id"
_KIND_WORDS = {str: "string", list: "list", dict: "object"}
_CHAT_WITH = ("backend", "artifact", "job_id")
Event = tuple[str, Payload]
ReplyStream = Generator[Event, None, tuple[str, Payload]]
chat = Routes("Chat")
ROUTES = (chat,)


def _unsteerable(said: str, **facts: Any) -> ActuatorRefusal:
    return ActuatorRefusal(said, code="steering_invalid", facts=facts or None)


def _free_card() -> None:
    if "torch" in sys.modules:
        from actuator.adapters.trl.measure import _device, _release

        _release(_device())
    else:
        gc.collect()
        if "mlx.core" in sys.modules:
            sys.modules["mlx.core"].clear_cache()


def _is_adapter(folder: Path) -> bool:
    return (folder / "adapter_config.json").is_file() or is_mlx_adapter_dir(folder)


def _is_steering(folder: Path) -> bool:
    return all((folder / f"steering.{kind}").is_file() for kind in ("json", "safetensors"))


def _is_external(spec: str) -> bool:
    return bool(_EXTERNAL.match(spec.strip()) or re.search(r"(?i)@https?://", spec))


def _pictures(messages: Any) -> list[Payload]:
    held = [m.get("content") for m in messages or () if isinstance(m, dict)]
    parts = [p for content in held if isinstance(content, list) for p in content]
    return [p for p in parts if isinstance(p, dict) and p.get("type") in _PICTURES]


def _with_pictures(messages: list[Payload]) -> list[Payload]:
    """The messages with each picture read, for the model's image processor."""
    from transformers.image_utils import load_image

    said = copy.deepcopy(messages)
    for piece in _pictures(said):
        given = piece.get("image_url")
        url = given.get("url") if isinstance(given, dict) else given
        why = "it must be a data: URL (data:image/...); remote URLs are not fetched"
        if isinstance(url, str) and url.startswith("data:image/"):
            try:
                image = load_image(url)
            except (OSError, ValueError) as exc:
                why = " ".join(str(exc).split())[:200]
            else:
                piece.clear()
                piece.update(type="image", image=image)
                continue
        raise ActuatorRefusal(f"The picture could not be read ({why}).", code="image_unreadable")
    return said


def _error(exc: BaseException) -> Payload:
    """A failed reply as the chat shows it: a code, the reason, and a plain sentence for it."""
    if as_refusal(exc) is None:
        return {"code": "defect", "reason": f"{type(exc).__name__}: {exc}"}
    record = refusal_record(exc)
    code = "conversation_full" if isinstance(exc, NoRoom) else record["code"]
    said = plain(code, {**record["facts"], "during": "chat"})
    return {"code": code, "reason": record["message"], **({"plain": said} if said else {})}


def validate_chat_steering(raw: Any, *, allowed_root: Path) -> Payload | None:
    """The steering a chat asks for, whose files must be inside the runs folder."""
    if raw is None:
        return None
    given = raw.get("artifact") if isinstance(raw, dict) else None
    if not isinstance(given, str) or not given.strip() or any(c in given for c in "\x00\n\r"):
        raise _unsteerable("steering must name an artifact, a path inside the runs directory.")
    strength = 1.0 if raw.get("strength") is None else raw["strength"]
    if isinstance(strength, bool):
        said = "Steering strength must be a finite number in [-3.0, 3.0], not a boolean."
        raise _unsteerable(said, strength=strength)
    strength = validate_steering_strength(strength)
    folder = allowed_root.resolve() / Path(given.strip()).expanduser()
    if folder.name in ("steering.json", "steering.safetensors") and not folder.is_dir():
        folder = folder.parent
    inside = {"label": "steering", "within_root": allowed_root}
    files = [folder / "steering.json", folder / "steering.safetensors"]
    checked = [check_regular_dir(folder, **inside)]
    checked += [check_regular_file(file, **inside) for file in files]
    if any(why is not None for _, why in checked):
        raise _unsteerable("Steering artifact files must stay inside the runs directory.")
    if read_json(files[0]).get("schema") != STEERING_SCHEMA:
        raise _unsteerable(f"steering.json must declare schema {STEERING_SCHEMA!r}.")
    return {"artifact": str(folder.resolve()), "strength": strength}


def original_model(folder: Path) -> str | None:
    """The model that the one in ``folder`` was made from, as its files record it."""
    alone = not (_is_adapter(folder) or (folder / "config.json").is_file())
    steered = read_json(folder / "steering.json").get("model") if alone else None
    return steered or started_from(folder)["model"]


def _steering_of(folder: Path) -> Payload | None:
    """The steering saved with a model, beside or inside its folder."""
    for place in (folder, folder.parent) if folder.name in _SAVED_AS else (folder,):
        saved = read_json(place / "steering.json") if _is_steering(place) else {}
        if saved.get("schema") == STEERING_SCHEMA:
            return {
                "artifact": str(place),
                "preset": saved.get("preset"),
                "default_strength": float(saved.get("default_strength", 1.0)),
                "layers": list(saved.get("layers") or ()),
                "model": saved.get("model"),
            }
    return None


def _model_info(artifact: str) -> Payload:
    """What a saved model can do in a chat, found without loading it."""
    folder = Path(artifact).expanduser().resolve()
    adapter = _is_adapter(folder)
    whole = (folder / "config.json").is_file()
    steering_only = not (adapter or whole) and _is_steering(folder)
    if not (adapter or whole or steering_only):
        raise ActuatorRefusal(
            f"{artifact} is not a model directory (no config.json or adapter_config.json).",
            code="no_model",
            facts={"why": "not_a_model"},
        )
    base = original_model(folder)
    images = False
    offered: tuple[bool, bool | None] = (False, None)
    if not steering_only:
        with suppress(ImportError, OSError, ValueError, RuntimeError):
            images = chat_images(folder)
    try:
        if whole or base is not None:
            offered = thinking_of(base if steering_only else folder)
    except OSError as exc:
        why = " ".join(str(exc).split())
        raise ActuatorRefusal(f"{artifact} holds no model chat can load ({why}).") from None
    except ValueError:
        raise
    except Exception as exc:
        logger.debug("whether %s offers thinking is unknown: %s", artifact, exc)
    surgery = (folder / "surgery.json", folder.parent / "surgery_summary.json")
    return {
        "artifact": str(folder),
        "is_adapter": adapter,
        "base_model": base,
        "images": images,
        "thinking": {"offered": offered[0], "trained": offered[1]},
        "steering": _steering_of(folder),
        "reversible_surgery": adapter and any(path.is_file() for path in surgery),
    }


def _provider_info(spec: str, unisolated: bool) -> Payload:
    """What a provider can do in a chat, without a request to it."""
    service = re.compile(r"(?i)^(openai|anthropic|openrouter|vllm|ollama):(//)?\s*")
    named = service.sub(lambda at: at[1].lower() + ("://" if at[2] else "/"), spec.strip())
    provider = providers.parse_provider_spec(named)
    if provider.kind == "local_hf":
        raise ActuatorRefusal(f"{spec!r} is a local model, not an external backend.")
    local_cli = provider.kind == "cli"
    if not local_cli:
        providers.validate_provider_url(provider.base_url, allow_loopback=True)
    providers.require_capability(provider.raw_spec, "generation", context="chat")
    if local_cli:
        providers.require_cli_isolation(provider, allow_unisolated_cli=unisolated, context="chat")
    return {
        "artifact": spec.strip(),
        "backend": provider.kind,
        "provider": provider.as_dict(),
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


def _context_length(artifact: str) -> int | None:
    try:
        text = model_config(artifact)[0].get_text_config()
    except Exception as exc:
        logger.debug("how much %s can read at once is unknown: %s", artifact, exc)
        return None
    length = getattr(text, "max_position_embeddings", None) or getattr(text, "max_seq_len", None)
    return length if isinstance(length, int) and length > 0 else None


class Turn(Asked):
    """One message to a model, and how it is to be answered."""

    model: str
    messages: list[Payload] = Field(min_length=1)
    compare: bool = False
    only: Literal["base"] | None = None
    original_messages: list[Payload] | None = None
    compare_model: str | None = None
    temperature: Any = None
    max_tokens: Any = None
    thinking: StrictBool | None = None
    steering: Payload | None = None
    allow_unisolated_cli: StrictBool = False
    mask_pii: StrictBool = False

    def check(self) -> Payload:
        """What the model can do, refusing a turn it cannot take."""
        external = _is_external(self.model)
        require_settings(self.temperature, self.max_tokens, None if external else self.thinking)
        pictures = _pictures(self.messages)
        if external:
            if self.compare:
                said = "Compare Chat requires a local model or trained run."
                raise ActuatorRefusal(said, code="compare_unsupported")
            if pictures:
                said = f"{self.model} accepts text messages only."
                raise ActuatorRefusal(said, code="images_unsupported")
            if self.steering is not None:
                raise _unsteerable("Live steering requires a local transformers model.")
            return _provider_info(self.model, self.allow_unisolated_cli)
        info = _model_info(self.model)
        offered = info["thinking"]["offered"]
        trained = info["thinking"]["trained"]
        try:
            asked = chosen_thinking(info["artifact"], self.thinking, offered, trained)
        except ActuatorRefusal as exc:
            raise ActuatorRefusal(str(exc), code="thinking_unsupported") from None
        self.thinking = asked
        if self.compare and (pictures or _pictures(self.original_messages)):
            said = "Image messages are not supported in side-by-side compare yet."
            raise ActuatorRefusal(said, code="images_in_compare")
        if pictures and not info["images"]:
            said = f"{self.model} reads text only (no saved image processor)."
            raise ActuatorRefusal(said, code="images_unsupported")
        if pictures and self.steering is not None:
            raise _unsteerable("Live steering is not supported on image messages.")
        return info


@dataclass
class _LoadedModel:
    """The model a server keeps open between turns."""

    session: ChatSession
    artifact: str
    is_adapter: bool
    base_model: str | None
    steering_root: Path
    is_steering_only: bool

    def _steering_context(self, steering: Payload) -> Any:
        """Steers the model while entered. Its files may have changed since they were checked."""
        steering = validate_chat_steering(steering, allowed_root=self.steering_root)
        return SteeringHookManager(
            self.session.model, steering["artifact"], strength=steering["strength"]
        )

    def shown(self) -> Payload:
        return (
            {"backend": "mlx", "external": False, "device": "mps", "dtype": "mlx"}
            if self.session.mlx
            else {
                "backend": "transformers",
                "external": False,
                "device": str(self.session.model.device),
                "dtype": str(self.session.model.dtype).removeprefix("torch."),
            }
        )

    def answer(
        self,
        side: str,
        messages: list[Payload],
        turn: Turn,
        stop: threading.Event,
        *,
        adapter: bool = True,
        steering: Payload | None = None,
    ) -> ReplyStream:
        """Send a reply as it is written; its whole text and what it used are returned."""
        reply = ""
        for piece in self.session.stream(
            messages,
            adapter=adapter if self.is_adapter else None,
            temperature=turn.temperature,
            max_tokens=turn.max_tokens,
            thinking=turn.thinking,
            contexts=() if steering is None else (self._steering_context(steering),),
            cancel=stop,
        ):
            reply += piece
            yield "delta", {"side": side, "delta": piece}
        return reply, self.session.last_usage or _NO_USAGE


def _read_with(folder: str, *names: str) -> Payload:
    """What the run that made ``folder`` read its model with, where a run's receipt is beside it."""
    started = started_from(Path(folder).expanduser().resolve())
    return {name: started[name] for name in names if started.get(name)}


def _load(
    artifact: str, base: str | None, runs: Path, *, images: bool = False, **read_with: Any
) -> _LoadedModel:
    folder = Path(artifact)
    adapter = _is_adapter(folder)
    steering_only = not (adapter or (folder / "config.json").is_file()) and _is_steering(folder)
    if adapter and not base:
        said = f"{artifact} is a LoRA adapter without base_model_name_or_path."
        raise ActuatorRefusal(said)
    if steering_only and not base:
        raise _unsteerable(f"{artifact} has no base model recorded in steering.json.")
    if adapter and not read_with:
        read_with = _read_with(artifact, "model_args", "chat_template")
    name, revision = hub_source(str(base) if steering_only else artifact)
    session = load_chat(name, revision=revision, images=images, **read_with)
    return _LoadedModel(session, artifact, adapter, base, runs, steering_only)


def _ollama(provider: Mapping[str, Any], turn: Turn, stop: threading.Event) -> ReplyStream:
    """Send Ollama's reply as it is written."""
    origin = str(provider["base_url"]).rstrip("/").removesuffix("/v1")
    asked = {"temperature": turn.temperature, "num_predict": turn.max_tokens}
    body = {
        "model": provider["model"],
        "messages": [{**m, "content": content_text(m.get("content"))} for m in turn.messages],
        "stream": True,
        "options": {key: value for key, value in asked.items() if value is not None},
    }
    reply = ""
    usage = dict(_NO_USAGE)
    client = LoopbackHTTPClient(origin, timeout=120.0, max_retries=0)
    try:
        with client.stream("POST", "/api/chat", json_body=body) as answer:
            if answer.status >= 400:
                said = answer.read().decode("utf-8", "replace")[:300]
                raise RuntimeError(f"Ollama HTTP {answer.status} from {answer.safe_url}: {said}")
            for arrived, line in answer.lines():
                if stop.is_set():
                    break
                heard = json.loads(line) if line.strip() else {}
                if heard.get("error"):
                    raise RuntimeError(f"Ollama error: {heard['error']}")
                piece = part(heard, "message").get("content")
                if piece:
                    if usage["first_token_seconds"] is None:
                        usage["first_token_seconds"] = arrived - answer.started
                    reply += piece
                    yield "delta", {"side": "trained", "delta": piece}
                if heard.get("done"):
                    count = heard.get("eval_count")
                    spent = heard.get("eval_duration")
                    usage["prompt_tokens"] = heard.get("prompt_eval_count")
                    usage["completion_tokens"] = count
                    if count and spent:
                        usage["tokens_per_second"] = count / (spent / 1e9)
    except ActuatorRefusal:
        raise
    except (PostSendHTTPError, OSError, ValueError) as exc:
        raise RuntimeError(f"Could not reach Ollama at {origin}/api/chat: {exc}") from exc
    return reply, usage


def _provider_answer(info: Mapping[str, Any], turn: Turn) -> ReplyStream:
    """Send a provider's reply once it is whole."""
    begun = time.monotonic()
    reply = providers.complete(
        info["provider"]["raw_spec"],
        [{**m, "content": content_text(m.get("content"))} for m in turn.messages],
        temperature=turn.temperature or 0.0,
        max_tokens=turn.max_tokens or 1024,
        mask_pii=turn.mask_pii,
        emit_notice=False,
        required_capability="generation",
        allow_unisolated_cli=turn.allow_unisolated_cli,
    )
    spent = time.monotonic() - begun
    if reply.text:
        yield "delta", {"side": "trained", "delta": reply.text}
    count = reply.usage.get("completion_tokens") or None
    return reply.text, {
        "prompt_tokens": reply.usage.get("prompt_tokens") or None,
        "completion_tokens": count,
        "tokens_per_second": count / spent if count else None,
        "first_token_seconds": spent,
    }


class Chat:
    """The one model a server keeps open. ``lock`` is held while it answers, so no job starts."""

    def __init__(self, lock: Any, busy: Callable[[], bool], runs: Path) -> None:
        self._lock = lock
        self._busy = busy
        self._runs = runs
        self._open: _LoadedModel | None = None
        self._closed = False

    @property
    def open_model(self) -> _LoadedModel | None:
        return self._open

    def _ready(self, info: Mapping[str, Any], base: str | None, images: bool) -> _LoadedModel:
        if self._closed:
            said = "the server is stopping; start it again to chat"
            raise ActuatorRefusal(said, code="chat_busy", facts={"stopping": True})
        if self._busy():
            said = "Chat is paused while a training or export job runs."
            raise ActuatorRefusal(said, code="chat_busy")
        artifact = info["artifact"]
        at = self._open
        if at is None or (at.artifact, at.session.images) != (artifact, images):
            self.unload_locked()
            self._open = _load(artifact, base, self._runs, images=images)
        return self._open

    def external(self, turn: Turn, info: Payload, stop: threading.Event) -> Iterator[Event]:
        """Answer one turn from a provider."""
        shown = ("artifact", "base_model", "backend", "external", "device", "dtype", "is_adapter")
        yield "meta", {**{key: info[key] for key in shown}, "mode": "single"}
        provider = info["provider"]
        live = provider["kind"] == "ollama" and not (provider["is_remote"] or turn.mask_pii)
        try:
            saying = _ollama(provider, turn, stop) if live else _provider_answer(info, turn)
            reply, usage = yield from saying
            yield "done", {"message": {"role": "assistant", "content": reply}, "usage": usage}
        except Exception as exc:
            yield "error", _error(exc)

    def answer(self, turn: Turn, info: Payload, stop: threading.Event) -> Iterator[Event]:
        """Answer one turn with a model and, in a comparison, with the one it was made from."""
        artifact = info["artifact"]
        base = turn.compare_model or info["base_model"]
        pictures = bool(_pictures(turn.messages))
        replies: dict[str, str] = {}
        usage: Payload = {}
        side = ""
        instant = False
        with self._lock:
            try:
                opened = self._ready(info, base, pictures)
                recorded = turn.compare_model in (None, opened.base_model)
                itself = base is not None and str(Path(base).expanduser().resolve()) == artifact
                toggled = opened.is_adapter and recorded
                unsteered = (opened.is_steering_only and recorded) or itself
                asked = turn.steering is not None or turn.only == "base"
                instant = toggled or (unsteered and asked)
                changed = "steering_toggle" if instant else "sequential"
                compared = {
                    "mode": "adapter_toggle" if toggled else changed,
                    "instant_toggle": instant,
                }
                yield (
                    "meta",
                    {
                        "artifact": artifact,
                        "base_model": base,
                        **opened.shown(),
                        "is_adapter": opened.is_adapter,
                        **({"steering": turn.steering} if turn.steering else {}),
                        **(compared if turn.compare else {"mode": "single"}),
                    },
                )
                messages = _with_pictures(turn.messages) if pictures else turn.messages
                sides = ["trained"]
                if turn.compare:
                    sides = ["base", "trained"] if instant else ["trained", "base"]
                for side in sides if turn.only is None else ["base"]:
                    if side == "trained":
                        saying = opened.answer(side, messages, turn, stop, steering=turn.steering)
                    else:
                        saying = self._original(opened if instant else None, base, turn, stop)
                    replies[side], usage[side] = yield from saying
                    if stop.is_set():
                        return
                    if turn.compare:
                        said = {"side": side, "content": replies[side], "usage": usage[side]}
                        yield "side_done", said
            except Exception as exc:
                failed = _error(exc)
                ours = side != "base" or instant or failed["code"] == "out_of_memory"
                if ours and not isinstance(exc, ActuatorRefusal):
                    self.unload_locked()
                yield "error", {**failed, **({"side": side} if side and turn.compare else {})}
                return
        done: Payload = {"usage": usage if turn.compare else usage["trained"]}
        if "trained" in replies:
            done["message"] = {"role": "assistant", "content": replies["trained"]}
        if turn.compare:
            done |= {"original_reply": replies["base"], "instant_toggle": instant}
        yield "done", done

    def _original(
        self, opened: _LoadedModel | None, base: str | None, turn: Turn, stop: threading.Event
    ) -> ReplyStream:
        """The original's reply: from the open model without its changes, or loaded for this."""
        messages = turn.messages if turn.original_messages is None else turn.original_messages
        if opened is not None:
            return (yield from opened.answer("base", messages, turn, stop, adapter=False))
        if base is None:
            raise ActuatorRefusal(
                "No original base model recorded; pass compare_model for a baseline.",
                code="no_original_model",
            )
        read_with = (
            {}
            if turn.compare_model
            else _read_with(turn.model, "tokenizer", "chat_template", "model_args")
        )
        original = _load(base, original_model(Path(base)), self._runs, **read_with)
        try:
            return (yield from original.answer("base", messages, turn, stop))
        finally:
            del original
            _free_card()

    def free_for_job(self) -> str | None:
        return (
            "Closed the warm chat model to free GPU memory for this job." if self.unload() else None
        )

    def unload_locked(self) -> bool:
        """Let the open model go; the caller holds the lock."""
        if self._open is None:
            return False
        self._open = None
        _free_card()
        return True

    def unload(self) -> bool:
        with self._lock:
            return self.unload_locked()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self.unload_locked()


class Chats:
    """Saved conversations stored in Studio's SQLite database with one-time JSON import."""

    def __init__(self, root: Path) -> None:
        self._root = root.resolve()
        self._db = self._root / DB_NAME
        self._lock = threading.Lock()
        self._imported = False

    def _connect(self) -> sqlite3.Connection:
        conn = open_sqlite(self._db)[0]
        if self._imported:
            return conn
        conn.execute(
            "CREATE TABLE IF NOT EXISTS chats "
            "(id TEXT PRIMARY KEY, updated_at TEXT NOT NULL, record_json TEXT NOT NULL)"
        )
        folder = self._root / "chats"
        if folder.is_dir() and not folder.is_symlink():
            rows: list[tuple[str, str, str]] = []
            files: list[Path] = []
            for p in folder.glob("*.json"):
                if p.is_symlink():
                    continue
                one = read_json(p)
                if one:
                    files.append(p)
                    rows.append(
                        (
                            str(one.get("id") or p.stem),
                            str(one.get("updated_at") or ""),
                            json.dumps(one, ensure_ascii=False),
                        )
                    )
            if rows:
                conn.executemany("INSERT OR IGNORE INTO chats VALUES (?, ?, ?)", rows)
                conn.commit()
                for p in files:
                    with suppress(OSError):
                        p.unlink()
        self._imported = True
        return conn

    def every(self) -> list[Payload]:
        """Each chat without its messages, latest first."""
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT id, record_json FROM chats ORDER BY updated_at DESC"
            ).fetchall()
        out = []
        for cid, raw in rows:
            with suppress(ValueError):
                one = json.loads(raw)
                out.append(
                    {
                        "id": str(one.get("id") or cid),
                        "title": str(one.get("title") or "Untitled chat"),
                        **{key: one.get(key) for key in _CHAT_WITH},
                        "message_count": len(one.get("turns") or one.get("messages") or ()),
                        **{key: one.get(key) for key in ("created_at", "updated_at")},
                    }
                )
        return out

    def get(self, chat_id: str) -> Payload | None:
        cid = file_name(chat_id, "thread_id", _BAD_ID)
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute("SELECT record_json FROM chats WHERE id = ?", (cid,)).fetchone()
        return json.loads(row[0]) if row else None

    def save(self, given: Mapping[str, Any]) -> tuple[Payload, bool]:
        """Keep what is ``given`` of a chat over what was kept; also whether it is a new one."""
        raw_id = str(given.get("id") or "").strip() or f"chat-{uuid.uuid4().hex[:12]}"
        chat_id = file_name(raw_id, "thread_id", _BAD_ID)
        for key, kind in (("title", str), ("messages", list), ("turns", list), ("settings", dict)):
            if not isinstance(given.get(key), kind | None):
                raise ActuatorRefusal(f"{key} must be a {_KIND_WORDS[kind]}")
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute("SELECT record_json FROM chats WHERE id = ?", (chat_id,)).fetchone()
            before = json.loads(row[0]) if row else {}
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            record = {"messages": [], "turns": [], "settings": {}, **dict.fromkeys(_CHAT_WITH)}
            record |= before
            record |= {k: given[k] for k in record if k in given and given[k] is not None}
            record |= {
                "id": chat_id,
                "title": (_title(given) or before.get("title") or "Untitled chat")[:120],
                "created_at": before.get("created_at") or now,
                "updated_at": now,
            }
            encoded = json.dumps(record, ensure_ascii=False)
            if len(encoded.encode("utf-8")) > MAX_CHAT_BYTES:
                raise ActuatorRefusal(
                    f"Chat thread exceeds the {MAX_CHAT_BYTES >> 20} MiB size limit.",
                    code="payload_too_large",
                )
            conn.execute("INSERT OR REPLACE INTO chats VALUES (?, ?, ?)", (chat_id, now, encoded))
            conn.commit()
        return record, not before

    def remove(self, chat_id: str) -> bool:
        cid = file_name(chat_id, "thread_id", _BAD_ID)
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM chats WHERE id = ?", (cid,))
            conn.commit()
            saved = self._root / "chats" / f"{cid}.json"
            if not saved.is_symlink():
                with suppress(OSError):
                    saved.unlink()
            return cur.rowcount > 0


def _title(given: Mapping[str, Any]) -> str:
    """A chat's title: the one given, else how its first message begins."""
    turns = [t.get("text") for t in given.get("turns") or () if isinstance(t, dict)][:1]
    asked = [
        content_text(message.get("content"))
        for message in given.get("messages") or ()
        if isinstance(message, dict) and message.get("role") == "user"
    ]
    first = next((str(t).strip()[:64] for t in [*turns, *asked] if str(t or "").strip()), "")
    return str(given.get("title") or "").strip() or first


async def _sent(
    ctx: Context, saying: Iterator[Event], stop: threading.Event, request: Request
) -> Events:
    """The events one thread makes, sent until it ends, the reader leaves or the server stops."""
    loop = asyncio.get_running_loop()
    waiting: asyncio.Queue[Event | None] = asyncio.Queue()

    def give(item: Event | None) -> None:
        with suppress(RuntimeError):  # The loop is gone: the server has stopped.
            loop.call_soon_threadsafe(waiting.put_nowait, item)

    def say() -> None:
        try:
            for item in saying:
                give(item)
                if stop.is_set():
                    break
        except Exception as exc:
            give(("error", _error(exc)))
        finally:
            saying.close()
            give(None)

    threading.Thread(target=say, daemon=True, name="actuator-chat").start()
    try:
        last_sent = time.monotonic()
        while not await request.is_disconnected():
            try:
                item = await ctx.stopping.wait(waiting.get(), timeout=0.1)
            except TimeoutError:
                if time.monotonic() - last_sent >= ctx.keepalive_seconds:
                    last_sent = time.monotonic()
                    yield "ping", None
                continue
            if item is None:
                return
            last_sent = time.monotonic()
            yield item
    finally:
        stop.set()


def _model_of(ctx: Context, given: Mapping[str, Any]) -> str:
    """The model a chat is with: a provider, a folder, or what a job made."""
    named = str(given.get("backend") or "").strip() or given.get("artifact")
    if named:
        return str(named)
    if given.get("job_id"):
        return str(ctx.store.run_model(given["job_id"])[0])
    raise ActuatorRefusal("give backend, artifact (model directory), or job_id to chat with")


def _turn(ctx: Context, body: Mapping[str, Any], *, compare: bool = False) -> Turn:
    comparing = () if compare else ("only", "original_messages", "compare_model")
    asked = {key: value for key, value in body.items() if key not in comparing}
    asked["model"] = _model_of(ctx, body)
    asked["steering"] = validate_chat_steering(body.get("steering"), allowed_root=ctx.store.root)
    return Turn.of({**asked, "compare": compare})


@chat.get("/v0/chats")
def list_chats(ctx: Ctx) -> Payload:
    return {"threads": ctx.chats.every()}


@chat.post("/v0/chats")
def save_chat(ctx: Ctx, body: Body) -> Response:
    record, new = ctx.chats.save(body)
    return Answer(record, status_code=201 if new else 200)


@chat.get("/v0/chats/{thread_id:path}")
def get_chat(ctx: Ctx, thread_id: str) -> Payload:
    return found(ctx.chats.get(thread_id), f"no chat thread {thread_id}")


@chat.delete("/v0/chats/{thread_id:path}", status_code=204)
def delete_chat(ctx: Ctx, thread_id: str) -> None:
    if not ctx.chats.remove(thread_id):
        raise NotFound(f"no chat thread {thread_id}")


def _closed_backend(folder: Path) -> str:
    """Which local chat backend ``load_chat`` will open for ``folder``."""
    if is_mlx_adapter_dir(folder):
        return "mlx"
    if sys.platform == "darwin" and find_spec("torch") is None and find_spec("mlx_lm") is not None:
        return "mlx"
    return "transformers"


@chat.get("/v0/chat")
def chat_info(
    ctx: Ctx,
    artifact: str | None = None,
    job_id: str | None = None,
    backend: str | None = None,
    allow_unisolated_cli: bool = False,
) -> Payload:
    """What a model can do in a chat, and whether it is open already."""
    model = _model_of(ctx, {"artifact": artifact, "job_id": job_id, "backend": backend})
    if _is_external(model):
        info = _provider_info(model, allow_unisolated_cli)
        return {**info, "warm": False, "context_length": None}
    _need_engine()
    info = _model_info(model)
    opened = ctx.chat.open_model
    warm = opened is not None and opened.artifact == info["artifact"]
    closed = {
        "backend": _closed_backend(Path(info["artifact"])),
        "external": False,
        "device": None,
        "dtype": None,
    }
    return {
        **info,
        "warm": warm,
        **(opened.shown() if warm else closed),
        "context_length": _context_length(info["artifact"]),
    }


@chat.post("/v0/chat/unload")
def unload_chat(ctx: Ctx) -> Payload:
    return {"unloaded": ctx.chat.unload()}


@chat.post("/v0/chat/stream")
def stream_chat(ctx: Ctx, body: Body, request: Request) -> Response:
    return _stream(ctx, request, _turn(ctx, body))


@chat.post("/v0/chat/compare/stream")
def stream_comparison(ctx: Ctx, body: Body, request: Request) -> Response:
    return _stream(ctx, request, _turn(ctx, body, compare=True))


def _need_engine() -> None:
    missing = engine.unavailable()
    if missing is not None:
        raise missing


def _stream(ctx: Context, request: Request, turn: Turn) -> Response:
    if not _is_external(turn.model):
        _need_engine()
    info = turn.check()
    stop = threading.Event()
    saying = (ctx.chat.external if info.get("external") else ctx.chat.answer)(turn, info, stop)
    return event_stream(_sent(ctx, saying, stop, request))
