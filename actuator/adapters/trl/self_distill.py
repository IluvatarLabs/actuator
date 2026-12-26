"""The rows self-distillation and multi-teacher distillation read: prompts, and hints beside them."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from actuator.recipes.pipeline import FlowError

HINT_COLUMNS: tuple[str, ...] = ("hint", "reference", "demonstration", "solution")
ANSWER_COLUMNS: tuple[str, ...] = ("completion", "answer")
TEACHER_PROMPT = (
    "{prompt}\n\nThis is an example for a response to the question:\n{privileged_context}\n\n"
    "Now answer with a response of your own."
)


def _text(value: Any) -> str:
    """The words of a hint: a string, a chat turn, or a list of either."""
    if isinstance(value, Mapping):
        return _text(value.get("content", value.get("text")))
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return "\n".join(filter(None, map(_text, value)))
    return "" if value is None else str(value).strip()


def _prompt_of(row: Mapping[str, Any]) -> tuple[Any, list[Any]]:
    """``row``'s prompt up to its last user turn (or as text), and the turns that follow it."""
    for said in (row.get("prompt"), row.get("messages")):
        if isinstance(said, str) and said.strip():
            return said, []
        if not isinstance(said, list) or not said:
            continue
        if all(isinstance(turn, Mapping) and "role" in turn for turn in said):
            asked = [at for at, turn in enumerate(said, 1) if turn["role"] == "user"]
            end = asked[-1] if asked else 0
            return [dict(turn) for turn in said[:end]] or None, said[end:]
    return None, []


def hint_rows(dataset: Any, *, what: str = "training rows") -> Any:
    """``dataset`` as the ``prompt`` and ``privileged_context`` columns TRL's SDFT reads."""
    from datasets import Dataset

    cols = (*HINT_COLUMNS, *ANSWER_COLUMNS)
    found = []
    for row in dataset:
        prompt, after = _prompt_of(row)
        hint = next(filter(None, (_text(row.get(n)) for n in cols)), "") or _text(after)
        found.append((prompt, hint))
    kept = [pair for pair in found if pair[0] and pair[1]]
    if len(kept) < len(found):
        columns = ", ".join((*HINT_COLUMNS, *ANSWER_COLUMNS))
        missing = len(found) - len(kept)
        raise FlowError(f"{missing}/{len(found)} {what} lack a prompt or hint ({columns}).")
    prompts, hints = (list(column) for column in zip(*kept, strict=True))
    return Dataset.from_dict({"prompt": prompts, "privileged_context": hints})


def chat_prompts(dataset: Any, *, label: str = "MOPD") -> Any:
    """``dataset`` with every prompt as the conversation its teachers and student continue."""
    from actuator.adapters.trl._appliance_data import rows_to_dataset

    made = []
    for number, row in enumerate(dataset):
        prompt = _prompt_of(row)[0] or row.get("question")
        if isinstance(prompt, str) and prompt.strip():
            prompt = [{"role": "user", "content": prompt.strip()}]
        if not isinstance(prompt, list):
            raise FlowError(
                f"{label} row {number} has no usable 'prompt', 'messages' or 'question'."
            )
        made.append({**{k: v for k, v in row.items() if k != "messages"}, "prompt": prompt})
    if not made:
        raise FlowError(f"{label} received an empty training dataset.")
    return rows_to_dataset(made)
