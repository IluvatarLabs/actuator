"""What a conversion distils on: rows streamed from the Hub or read from a file, rendered as the
model's chats, and packed into blocks of tokens it can resume from."""

from __future__ import annotations

import copy
import itertools
import re
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.modeling.probes import reads_thinking, render_chat
from actuator.text.thinking import THINK_CLOSE_MARKERS, THINK_OPEN_MARKERS, split_thinking

WEB_RESERVE = 256
CHAT_RESERVE = 128
_ANSWER_TAGS = re.compile(r"</?answer>")
_SEPARATORS = ("<|endoftext|>", "<|end_of_text|>", "</s>", "<eos>")
_TEXT_KEYS = ("text", "content", "document", "body", "article")


def parse_messages(row: dict[str, Any]) -> list[dict[str, Any]] | None:
    """A chat row up to its first answer, as ``[{role, content, reasoning?}]``; ``None`` for text."""
    from actuator.data.rows import DataRefusal, conversational, row_as_trained, table_row

    try:
        shape, read = row_as_trained(table_row(row), "sft")
    except DataRefusal:
        return None
    if shape not in ("messages", "prompt-completion"):
        return None
    read = conversational(read, shape)
    turns = read.get("messages") or [*read["prompt"], *read["completion"]]
    if not all(isinstance(turn.get("content"), str) for turn in turns):
        return None
    out = [{"role": t["role"], "content": t["content"]} for t in turns]
    system = row.get("system")
    if isinstance(system, str) and system.strip():  # a system column, unless it asks for <answer>
        sys_turn = {"role": "system", "content": system}
        out = [t for t in out if t != sys_turn]
        out = out if "<answer>" in system else [sys_turn, *out]
    for index, turn in enumerate(out):
        if turn["role"] == "assistant":
            turn["reasoning"], answer, _ = split_thinking(turn["content"])
            turn["content"] = _ANSWER_TAGS.sub("", answer).strip()
            asked = any(t["role"] == "user" for t in out[:index])
            return out[: index + 1] if turn["content"] and asked else None
    return None


def prompt_text(tok: Any, msgs: list[dict[str, Any]], think: bool) -> str:
    """The turns before the answer, ready for the model to answer."""
    before = [{"role": m["role"], "content": m["content"]} for m in msgs[:-1]]
    if getattr(tok, "chat_template", None):
        return str(render_chat(tok, before, add_generation_prompt=True, thinking=think))
    return "\n\n".join(m["content"] for m in before) + "\n\n"


def _encode_row(
    tok: Any, sep: int, row: dict[str, Any], think: bool, masked: bool
) -> tuple[Any, bool]:
    """``(tokens, whether it was a chat)``; ``masked`` gives ``(tokens, answer mask)`` for chats."""
    msgs = parse_messages(row)
    if msgs is None:
        text = next(
            (row[k].strip() for k in _TEXT_KEYS if isinstance(row.get(k), str) and row[k].strip()),
            None,
        )
        if masked or text is None:
            return (None if masked else []), False
        return [*tok.encode(text, add_special_tokens=False), sep], False
    template = getattr(tok, "chat_template", None)
    turns = []
    for msg in msgs:
        turn = {"role": msg["role"], "content": msg["content"]}
        if msg["role"] == "assistant" and think and msg.get("reasoning"):
            if "reasoning_content" in str(template or ""):
                turn["reasoning_content"] = msg["reasoning"]
            else:
                opened = f"{THINK_OPEN_MARKERS[0]}\n{msg['reasoning']}\n{THINK_CLOSE_MARKERS[0]}"
                turn["content"] = f"{opened}\n\n{turn['content']}"
        turns.append(turn)
    if template:
        text = str(render_chat(tok, turns, add_generation_prompt=False, thinking=think))
    else:
        text = "\n\n".join(t["content"] for t in turns)
    whole = tok.encode(text, add_special_tokens=not template)
    if not masked:
        return [*whole, sep], True
    asked = tok.encode(prompt_text(tok, msgs, think), add_special_tokens=not template)
    if len(whole) > len(asked) and whole[: len(asked)] == asked:
        return (whole, [0] * len(asked) + [1] * (len(whole) - len(asked))), True
    return None, True


class RowStream:
    """Rows of a Hub dataset (``hf:repo[:subset][:split]``, streamed) or a local file, past the
    first ``reserve`` rows, which are held out; ``state`` and ``restore`` resume where it was."""

    def __init__(self, spec: str, *, reserve: int = 0) -> None:
        self.spec = spec
        self.reserve = reserve
        self.pos = 0
        self._hf: Any = None
        self._loaded: Any = None  # where ``restore`` put ``_hf``, which says so only after a row
        self._rows: list[dict[str, Any]] | None = None
        self._iter: Any = None
        if spec.startswith("hf:"):
            if not spec[3:].split(":", 2)[0]:
                raise ActuatorRefusal(f"convert: {spec!r} names no HF dataset.")
            return
        from actuator.data.rows import SUFFIXES, iter_rows

        path = Path(spec)
        if not path.is_file() or path.suffix.lower() not in SUFFIXES:
            raise ActuatorRefusal(f"convert: {spec!r} must be a local data file or hf:...")
        self._rows = [row for row in iter_rows(path.resolve()) if isinstance(row, dict)]
        self.reserve = min(reserve, len(self._rows) // 10)
        if len(self._rows) - self.reserve < 1:
            raise ActuatorRefusal(f"convert: {spec!r} needs >= 2 rows.")

    def _open(self) -> Any:
        from datasets import load_dataset

        name, subset, split = (self.spec[3:].split(":", 2) + ["", ""])[:3]
        try:
            return load_dataset(name, subset or None, split=split or "train", streaming=True)
        except Exception as exc:
            raise ActuatorRefusal(f"convert: could not stream {self.spec!r}: {exc}") from exc

    def heldout(self) -> list[dict[str, Any]]:
        return list(
            itertools.islice(self._rows if self._rows is not None else self._open(), self.reserve)
        )

    def next(self) -> dict[str, Any]:
        if self._rows is not None:
            kept = self._rows[self.reserve :]
            self.pos += 1
            return kept[(self.pos - 1) % len(kept)]
        for _ in range(2):
            if self._iter is None:
                self._hf = self._hf or self._open()
                self._iter = iter(self._hf)
                if len(list(itertools.islice(self._iter, self.reserve))) < self.reserve:
                    raise ActuatorRefusal(f"convert: {self.spec!r} has <= {self.reserve} rows.")
            row = next(self._iter, None)
            if row is not None:
                self._loaded = None
                self.pos += 1
                return row
            self._iter = self._hf = None
        raise ActuatorRefusal(f"convert: {self.spec!r} yielded no rows.")

    def state(self) -> dict[str, Any]:
        state: dict[str, Any] = {"spec": self.spec, "pos": self.pos}
        at = self._loaded or (self._hf and self._hf.state_dict())
        return {**state, "hf": at} if at else state

    def restore(self, state: dict[str, Any]) -> None:
        if state.get("spec") != self.spec:
            raise ActuatorRefusal(
                f"convert: checkpoint read {state.get('spec')!r}, not {self.spec!r}."
            )
        self.pos = int(state.get("pos", 0))
        if self._rows is None and "hf" in state:
            self._loaded = state["hf"]
            self._hf = self._open()
            self._hf.load_state_dict(copy.deepcopy(self._loaded))
            self._iter = iter(self._hf)


class DataFeeder:
    """Blocks of ``seq_len`` tokens: web text and chats mixed at ``share`` and packed end to end
    (stages 1 and 2), or whole chats with only their answers counted (the chat stage)."""

    def __init__(
        self, tok: Any, web: RowStream | None, chat: RowStream | None, share: float
    ) -> None:
        vocab = tok.get_vocab()
        sep = next((s for s in _SEPARATORS if s in vocab), None)
        if sep is None and tok.eos_token_id is None:
            raise ActuatorRefusal("convert: tokenizer names no end-of-document token.")
        self.tok = tok
        self.sep = int(vocab[sep]) if sep is not None else int(tok.eos_token_id)
        self.thinking = bool(getattr(tok, "chat_template", None)) and reads_thinking(tok)
        self.web = web
        self.chat = chat
        self.share = share if web and chat else (1.0 if web is None else 0.0)
        self.wt = self.ct = self.cr = 0
        self.buf: list[int] = []
        self.pending: tuple[list[int], list[int]] | None = None

    def next_block(self, seq_len: int, *, chat_only: bool = False) -> Any:
        if not chat_only:
            while len(self.buf) < seq_len:
                doc = self._next(False, seq_len)
                if doc is None:
                    return None
                self.buf.extend(doc)
            block = self.buf[:seq_len]
            self.buf = self.buf[seq_len:]
            return block
        ids: list[int] = []
        mask: list[int] = []
        while True:
            chat = self.pending or self._next(True, seq_len)
            if chat is None:
                break
            self.pending = None
            if len(ids) + len(chat[0]) > seq_len:
                self.pending = chat
                break
            ids.extend(chat[0])
            mask.extend(chat[1])
        pad = seq_len - len(ids)
        return (ids + [self.sep] * pad, mask + [0] * pad) if ids else None

    def _next(self, chat_only: bool, seq_len: int) -> Any:
        for _ in range(10_000):
            wants_chat = self.chat is not None and (
                self.web is None or self.ct < self.share * max(1, self.wt + self.ct)
            )
            source = self.chat if chat_only or wants_chat else self.web
            if source is None:
                return None
            think = self.thinking and self.cr % 2 == 0
            got, is_chat = _encode_row(self.tok, self.sep, source.next(), think, chat_only)
            self.cr += int(is_chat or chat_only)
            if chat_only:
                if got is not None and sum(got[1][:seq_len]) > 0:
                    return got[0][:seq_len], got[1][:seq_len]
            elif (source is self.web or is_chat) and len(got) >= 2:
                if source is self.chat:
                    self.ct += len(got)
                else:
                    self.wt += len(got)
                return got
        raise ActuatorRefusal("convert: 10,000 consecutive rows held no usable text.")

    def state(self) -> dict[str, Any]:
        return {
            "wt": self.wt,
            "ct": self.ct,
            "cr": self.cr,
            "buf": list(self.buf),
            "pending": list(self.pending) if self.pending else None,
            "web": self.web.state() if self.web else None,
            "chat": self.chat.state() if self.chat else None,
        }

    def restore(self, state: dict[str, Any]) -> None:
        for attr in ("wt", "ct", "cr"):
            setattr(self, attr, int(state.get(attr, 0)))
        self.buf = list(state.get("buf", ()))
        pending = state.get("pending")
        self.pending = (list(pending[0]), list(pending[1])) if pending else None
        for key, stream in (("web", self.web), ("chat", self.chat)):
            if state.get(key) and stream is not None:
                stream.restore(state[key])
