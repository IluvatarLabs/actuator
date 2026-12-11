"""The distillation corpus: streamed rows, rendered through the source model's chat template,
mixed by token share, packed into blocks, and resumable to the row.

- **Sources.** ``hf:<repo>[:<subset>][:<split>]`` streams from the Hugging Face Hub (nothing is
  downloaded up front; ``datasets``' ``IterableDataset.state_dict`` records the position); a
  local ``.jsonl``/``.json``/``.csv``/``.parquet``/``.txt`` file is read whole. The first rows
  of each source are held out, never trained on: they give the validation blocks and the chat
  check's prompts.
- **Rendering.** A row with ``messages`` or ``conversations`` (or a prompt/answer pair) is a
  conversation and goes through the tokenizer's own chat template; where the template has a
  thinking switch, conversations alternate between thinking on (the reply's reasoning kept)
  and thinking off (the reply alone), so both modes the model is used in are distilled (MambaInLlama
  distils instruct teachers on chat-template data only, ``llama3.2_3B/*.yaml``: ``chat_template``,
  ``kl_weight: 1.0``). Any other row is plain text.
- **Separators.** Each document is encoded without special tokens and followed by the
  tokenizer's document separator, ``<|endoftext|>`` for Qwen, never the chat turn's end token
  (RADLADS ``make_data_hf.py:145`` appends its Qwen tokenizer's ``eos_token``, ``<|endoftext|>``).
- **Mixing.** The chat share of tokens is held at ``share`` (RADLADS section 6: 90% DCLM, 10%
  OpenThoughts) by drawing the next document from whichever source is behind its share.
- **Completion-only blocks** for the closing chat stage: whole conversations packed without
  straddling a block boundary, with a mask over the reply tokens and the end token ("Stuck on
  A", arXiv 2608.02689, Eq. 5 and section 5; GenDistill, arXiv 2603.26556, Table 8 Stage 3b).
"""

from __future__ import annotations

import copy
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = [
    "ChatBlocks",
    "Mixture",
    "Packer",
    "Renderer",
    "RowStream",
    "describe_source",
    "parse_source",
]

WEB_RESERVE = 256
"""Leading rows of the general-text source held out for validation blocks."""
CHAT_RESERVE = 128
"""Leading rows of the chat source held out: the chat check's prompts first, then validation."""

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_ANSWER_RE = re.compile(r"</?answer>")
_SEPARATORS = ("<|endoftext|>", "<|end_of_text|>", "</s>", "<eos>")
_LOCAL_BUILDERS = {
    ".jsonl": "json",
    ".json": "json",
    ".csv": "csv",
    ".parquet": "parquet",
    ".txt": "text",
    ".md": "text",
}


def parse_source(spec: str) -> dict[str, Any]:
    """``hf:<repo>[:<subset>][:<split>]`` or a local file, refused before anything loads."""
    if spec.startswith("hf:"):
        parts = spec[3:].split(":", 2)
        if not parts[0]:
            raise ActuatorRefusal(f"convert: {spec!r} names no Hugging Face dataset.")
        return {
            "kind": "hf",
            "repo": parts[0],
            "subset": parts[1] if len(parts) >= 2 and parts[1] else None,
            "split": parts[2] if len(parts) >= 3 and parts[2] else "train",
        }
    path = Path(spec)
    if not path.is_file():
        raise ActuatorRefusal(
            f"convert: distillation data {spec!r} not found. Pass a local .jsonl/.json/.csv/"
            f".parquet/.txt file or a Hugging Face dataset as `hf:<repo>[:<subset>][:<split>]`."
        )
    builder = _LOCAL_BUILDERS.get(path.suffix.lower())
    if builder is None:
        raise ActuatorRefusal(f"convert: {spec!r} is not a .jsonl/.json/.csv/.parquet/.txt file.")
    return {"kind": "file", "path": str(path.resolve()), "builder": builder}


def describe_source(spec: str) -> str:
    return spec[3:] if spec.startswith("hf:") else spec


class RowStream:
    """Rows of one source, its first ``reserve`` rows held out, the rest yielded in order and
    again from the start when they run out (``epoch`` counts the passes)."""

    def __init__(self, spec: str, *, reserve: int) -> None:
        self.spec = spec
        self.source = parse_source(spec)
        self.reserve = reserve
        self.epoch = 0
        self.rows = 0  # training rows yielded in this epoch
        self._iter: Iterator[dict[str, Any]] | None = None
        self._hf: Any = None
        self._pending_hf: dict[str, Any] | None = None
        self._ds: Any = None
        self._local: Any = None
        if self.source["kind"] == "file":
            from datasets import load_dataset

            kwargs = {"sample_by": "paragraph"} if self.source["builder"] == "text" else {}
            self._local = load_dataset(
                self.source["builder"], data_files=self.source["path"], split="train", **kwargs
            )
            n = len(self._local)
            # A small local file keeps nine tenths of its rows for training.
            self.reserve = min(reserve, n // 10)
            if n - self.reserve < 1:
                raise ActuatorRefusal(f"convert: {spec!r} holds {n} rows; it needs at least 2.")

    def _open_hf(self, *, fresh: bool = False) -> Any:
        """The streaming dataset; listing a large repository's files takes minutes (DCLM:
        about two), so one object serves the held-out read and the first pass, and only a new
        pass over the data opens another."""
        if self._ds is not None and not fresh:
            return self._ds
        from datasets import load_dataset

        src = self.source
        try:
            self._ds = load_dataset(src["repo"], src["subset"], split=src["split"], streaming=True)
            return self._ds
        except Exception as exc:  # noqa: BLE001 - any load failure is the user's to act on
            raise ActuatorRefusal(
                f"convert: could not stream the Hugging Face dataset {self.spec!r}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    def heldout(self) -> list[dict[str, Any]]:
        """The held-out rows, read fresh each time (never the training position)."""
        if self._local is not None:
            return [self._local[i] for i in range(self.reserve)]
        out = []
        for row in self._open_hf():
            if len(out) >= self.reserve:
                break
            out.append(row)
        return out

    def _start_epoch(self, hf_state: dict[str, Any] | None = None) -> None:
        if self._local is not None:
            self._iter = None
            return
        self._hf = self._open_hf(fresh=self.epoch > 0)
        if hf_state is not None:
            self._pending_hf = copy.deepcopy(hf_state)
            self._hf.load_state_dict(copy.deepcopy(hf_state))
            self._iter = iter(self._hf)
            return
        self._pending_hf = None
        self._iter = iter(self._hf)
        for _ in range(self.reserve):
            if next(self._iter, None) is None:
                raise ActuatorRefusal(
                    f"convert: {self.spec!r} holds no more than the {self.reserve} rows held out."
                )

    def next(self) -> dict[str, Any]:
        if self._local is not None:
            index = self.reserve + self.rows
            if index >= len(self._local):
                self.epoch += 1
                self.rows = 0
                index = self.reserve
            self.rows += 1
            return self._local[index]
        if self._iter is None:
            self._start_epoch()
        assert self._iter is not None
        row = next(self._iter, None)
        if row is None:
            self.epoch += 1
            self.rows = 0
            self._start_epoch()
            row = next(self._iter, None)
            if row is None:
                raise ActuatorRefusal(f"convert: {self.spec!r} yielded no rows on a new pass.")
        self._pending_hf = None
        self.rows += 1
        return row

    def state(self) -> dict[str, Any]:
        state: dict[str, Any] = {"spec": self.spec, "epoch": self.epoch, "rows": self.rows}
        if self._pending_hf is not None:
            state["hf"] = copy.deepcopy(self._pending_hf)
        elif self._hf is not None:
            state["hf"] = self._hf.state_dict()
        return state

    def restore(self, state: dict[str, Any]) -> None:
        if state.get("spec") != self.spec:
            raise ActuatorRefusal(
                f"convert: the checkpoint read {state.get('spec')!r}, this run reads {self.spec!r}."
            )
        self.epoch, self.rows = int(state["epoch"]), int(state["rows"])
        if self._local is None:
            if "hf" in state:
                self._start_epoch(state["hf"])
            else:
                self._iter = None  # nothing was read yet
                self._hf = None
                self._pending_hf = None


class ListStream:
    """The same interface over a fixed list of rows (the held-out rows), read once."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows, self._i = rows, 0

    def next(self) -> dict[str, Any] | None:
        if self._i >= len(self._rows):
            return None
        self._i += 1
        return self._rows[self._i - 1]


def _messages(row: dict[str, Any]) -> list[dict[str, Any]] | None:
    """A row as chat messages (``role``/``content``, the reply's reasoning split out as
    ``reasoning``), or ``None`` for a plain-text row."""
    raw = row.get("messages") or row.get("conversations")
    out: list[dict[str, Any]] = []
    if isinstance(raw, list) and raw:
        roles = {
            "human": "user",
            "user": "user",
            "gpt": "assistant",
            "assistant": "assistant",
            "model": "assistant",
            "system": "system",
            "bot": "assistant",
        }
        for turn in raw:
            if not isinstance(turn, dict):
                return None
            role = roles.get(str(turn.get("role") or turn.get("from") or "").lower())
            content = turn.get("content", turn.get("value"))
            if role is None or not isinstance(content, str):
                return None
            out.append({"role": role, "content": content})
        system = row.get("system")
        # A system prompt that only states the <think>/<answer> tag format goes with the tags.
        if isinstance(system, str) and system.strip() and "<answer>" not in system:
            out.insert(0, {"role": "system", "content": system})
    else:
        prompt = row.get("prompt") or row.get("instruction") or row.get("question")
        reply = (
            row.get("completion") or row.get("response") or row.get("output") or row.get("answer")
        )
        if not (
            isinstance(prompt, str) and isinstance(reply, str) and prompt.strip() and reply.strip()
        ):
            return None
        out = [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply}]
    for msg in out:
        if msg["role"] == "assistant":
            text = msg["content"]
            found = _THINK_RE.search(text)
            reasoning = found.group(1).strip() if found else ""
            answer = _THINK_RE.sub("", text) if found else text
            msg["content"] = _ANSWER_RE.sub("", answer).strip()
            msg["reasoning"] = reasoning
    # The first exchange: system (if any), user turns, up to and including the first reply.
    for i, msg in enumerate(out):
        if msg["role"] == "assistant":
            first = out[: i + 1]
            return first if any(m["role"] == "user" for m in first) and msg["content"] else None
    return None


def _text(row: dict[str, Any]) -> str:
    for key in ("text", "content", "document", "body", "article"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


class Renderer:
    """Rows to token ids for one tokenizer: its chat template, thinking switch, document
    separator and beginning-of-sequence rule."""

    def __init__(self, tokenizer: Any) -> None:
        self.tok = tokenizer
        self.has_template = bool(getattr(tokenizer, "chat_template", None))
        self.thinking = self.has_template and self._thinking_switch()
        vocab = tokenizer.get_vocab()
        name = next((s for s in _SEPARATORS if s in vocab), None)
        if name is not None:
            self.separator, self.separator_id = name, int(vocab[name])
        elif tokenizer.eos_token_id is not None:
            self.separator, self.separator_id = (
                str(tokenizer.eos_token),
                int(tokenizer.eos_token_id),
            )
        else:
            raise ActuatorRefusal("convert: the tokenizer names no end-of-document token.")

    def _render(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        return self.tok.apply_chat_template(messages, tokenize=False, **kwargs)

    def _thinking_switch(self) -> bool:
        probe = [{"role": "user", "content": "Hello."}]
        try:
            on = self._render(probe, add_generation_prompt=True, enable_thinking=True)
            off = self._render(probe, add_generation_prompt=True, enable_thinking=False)
        except Exception:  # noqa: BLE001 - a template without the switch
            return False
        return on != off

    def _template_messages(
        self, messages: list[dict[str, Any]], think: bool
    ) -> list[dict[str, Any]]:
        out = []
        for msg in messages:
            item = {"role": msg["role"], "content": msg["content"]}
            if msg["role"] == "assistant" and think and msg.get("reasoning"):
                item["reasoning_content"] = msg["reasoning"]
            out.append(item)
        return out

    def _render_think(
        self, messages: list[dict[str, Any]], think: bool, **kwargs: Any
    ) -> str:
        if not self.thinking:
            return self._render(messages, **kwargs)
        try:
            return self._render(messages, enable_thinking=think, **kwargs)
        except TypeError:
            return self._render(messages, **kwargs)

    def chat_text(self, messages: list[dict[str, Any]], think: bool) -> str:
        msgs = self._template_messages(messages, think)
        if not self.has_template:
            return "\n\n".join(m["content"] for m in msgs)
        text = self._render_think(msgs, think)
        reasoning = next(
            (m.get("reasoning_content") for m in msgs if m.get("reasoning_content")), ""
        )
        if reasoning and reasoning[:64] not in text:
            # The template ignores `reasoning_content`: give it the reasoning inside the reply.
            for m in msgs:
                if m.get("reasoning_content"):
                    m["content"] = (
                        f"<think>\n{m.pop('reasoning_content')}\n</think>\n\n{m['content']}"
                    )
            text = self._render_think(msgs, think)
        return text

    def prompt_text(self, messages: list[dict[str, Any]], think: bool) -> str:
        """The conversation up to its reply, ending with the template's generation prompt."""
        prefix = self._template_messages(messages[:-1], think)
        if not self.has_template:
            return "\n\n".join(m["content"] for m in prefix) + "\n\n"
        return self._render_think(prefix, think, add_generation_prompt=True)

    def text_ids(self, text: str) -> list[int]:
        return [*self.tok.encode(text, add_special_tokens=False), self.separator_id]

    def chat_ids(self, messages: list[dict[str, Any]], think: bool) -> list[int]:
        add = not self.has_template  # a template writes its own beginning-of-sequence token
        return [
            *self.tok.encode(self.chat_text(messages, think), add_special_tokens=add),
            self.separator_id,
        ]

    def chat_ids_masked(
        self, messages: list[dict[str, Any]], think: bool
    ) -> tuple[list[int], list[int]] | None:
        """``(ids, mask)``: the mask is 1 on the reply and the end token (``Stuck on A`` Eq. 5:
        ``m_t = 1[t in completion or EOS]``), 0 on the prompt; ``None`` when the prompt's
        tokens are not a prefix of the whole conversation's."""
        add = not self.has_template
        prompt = self.tok.encode(self.prompt_text(messages, think), add_special_tokens=add)
        full = self.tok.encode(self.chat_text(messages, think), add_special_tokens=add)
        if len(full) <= len(prompt) or full[: len(prompt)] != prompt:
            return None
        return full, [0] * len(prompt) + [1] * (len(full) - len(prompt))

    def row_ids(self, row: dict[str, Any], think: bool) -> tuple[list[int], bool]:
        """A row's ids for the mixed corpus, and whether it was a conversation."""
        messages = _messages(row)
        if messages is not None:
            return self.chat_ids(messages, think), True
        text = _text(row)
        return (self.text_ids(text) if text else []), False


class Mixture:
    """Documents from the general-text and chat streams, the chat stream's share of tokens
    held at ``share`` (RADLADS section 6). Either stream may be absent."""

    def __init__(self, renderer: Renderer, web: Any, chat: Any, *, share: float) -> None:
        if web is None and chat is None:
            raise ActuatorRefusal("convert: no distillation data source.")
        self.r, self.web, self.chat = renderer, web, chat
        self.share = (
            share if (web is not None and chat is not None) else (1.0 if web is None else 0.0)
        )
        self.tokens = {"web": 0, "chat": 0}
        self.chat_rows = 0
        self.skipped = 0

    def next_doc(self) -> list[int] | None:
        for _ in range(10_000):
            total = self.tokens["web"] + self.tokens["chat"]
            use_chat = self.chat is not None and (
                self.web is None or self.tokens["chat"] < self.share * max(1, total)
            )
            stream = self.chat if use_chat else self.web
            row = stream.next()
            if row is None:  # a held-out list ran out
                return None
            think = self.r.thinking and self.chat_rows % 2 == 0
            ids, was_chat = self.r.row_ids(row, think)
            if was_chat:
                self.chat_rows += 1
            elif use_chat:
                # A row of the chat source that is no conversation is not trained as plain text
                # under the chat share: the share stays conversations, as the run says it is.
                self.skipped += 1
                continue
            if len(ids) < 2:
                self.skipped += 1
                continue
            self.tokens["chat" if use_chat else "web"] += len(ids)
            return ids
        raise ActuatorRefusal("convert: 10,000 rows in a row held no usable text.")

    def state(self) -> dict[str, Any]:
        return {
            "tokens": dict(self.tokens),
            "chat_rows": self.chat_rows,
            "skipped": self.skipped,
            "web": self.web.state() if isinstance(self.web, RowStream) else None,
            "chat": self.chat.state() if isinstance(self.chat, RowStream) else None,
        }

    def restore(self, state: dict[str, Any]) -> None:
        self.tokens = dict(state["tokens"])
        self.chat_rows, self.skipped = int(state["chat_rows"]), int(state["skipped"])
        if state.get("web") is not None and isinstance(self.web, RowStream):
            self.web.restore(state["web"])
        if state.get("chat") is not None and isinstance(self.chat, RowStream):
            self.chat.restore(state["chat"])


class Packer:
    """Fixed-length blocks cut from the document stream; documents run across block edges, as
    RADLADS packs its binidx data (``src/dataset.py``)."""

    def __init__(self, next_doc: Callable[[], list[int] | None], seq_len: int) -> None:
        self.next_doc, self.seq_len = next_doc, seq_len
        self.buf: list[int] = []

    def block(self) -> list[int] | None:
        while len(self.buf) < self.seq_len:
            doc = self.next_doc()
            if doc is None:
                return None
            self.buf.extend(doc)
        out, self.buf = self.buf[: self.seq_len], self.buf[self.seq_len :]
        return out

    def state(self) -> dict[str, Any]:
        return {"buf": list(self.buf)}

    def restore(self, state: dict[str, Any]) -> None:
        self.buf = list(state["buf"])


class ChatBlocks:
    """Completion-masked blocks of whole conversations, none straddling a block edge ("Stuck on
    A" section 5: "no question straddles a pack boundary"); the rest of a block is the document
    separator, masked out. A conversation longer than a block is cut to it."""

    def __init__(self, renderer: Renderer, stream: Any, seq_len: int) -> None:
        self.r, self.stream, self.seq_len = renderer, stream, seq_len
        self.pending: tuple[list[int], list[int]] | None = None
        self.rows = 0
        self.skipped = 0

    def _next(self) -> tuple[list[int], list[int]] | None:
        for _ in range(10_000):
            row = self.stream.next()
            if row is None:
                return None
            messages = _messages(row)
            think = self.r.thinking and self.rows % 2 == 0
            self.rows += 1
            got = self.r.chat_ids_masked(messages, think) if messages is not None else None
            if got is None:
                self.skipped += 1
                continue
            ids, mask = got
            ids, mask = ids[: self.seq_len], mask[: self.seq_len]
            if sum(mask) == 0:
                self.skipped += 1
                continue
            return ids, mask
        raise ActuatorRefusal("convert: 10,000 chat rows in a row could not be rendered.")

    def block(self) -> tuple[list[int], list[int]] | None:
        ids: list[int] = []
        mask: list[int] = []
        while True:
            conv = self.pending if self.pending is not None else self._next()
            self.pending = None
            if conv is None:
                break
            if len(ids) + len(conv[0]) > self.seq_len:
                self.pending = conv
                break
            ids.extend(conv[0])
            mask.extend(conv[1])
        if not ids:
            return None
        pad = self.seq_len - len(ids)
        return ids + [self.r.separator_id] * pad, mask + [0] * pad

    def state(self) -> dict[str, Any]:
        return {
            "pending": [list(self.pending[0]), list(self.pending[1])] if self.pending else None,
            "rows": self.rows,
            "skipped": self.skipped,
        }

    def restore(self, state: dict[str, Any]) -> None:
        pending = state.get("pending")
        self.pending = (list(pending[0]), list(pending[1])) if pending else None
        self.rows, self.skipped = int(state["rows"]), int(state["skipped"])


def gate_prompts(
    renderer: Renderer, rows: list[dict[str, Any]], count: int
) -> list[list[dict[str, Any]]]:
    """The first ``count`` held-out conversations, each as its messages (reply last)."""
    out = []
    for row in rows:
        messages = _messages(row)
        if messages is not None:
            out.append(messages)
        if len(out) >= count:
            break
    return out


def heldout_chat_rows(
    rows: list[dict[str, Any]], count: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Held-out chat rows split into the chat check's rows and the validation rows."""
    usable = [row for row in rows if _messages(row) is not None]
    return usable[:count], usable[count:]
