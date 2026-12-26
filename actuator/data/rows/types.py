"""The shapes a dataset's rows can take, what each trains, and the refusal every reader raises."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

_PLAIN_KINDS = ("sft", "distill")
_CHAT_KINDS = (*_PLAIN_KINDS, "self_distill", "sdpo", "mopd")
SHAPES: dict[str, tuple[str, ...]] = {
    "text": _PLAIN_KINDS,
    "messages": _CHAT_KINDS,
    "prompt-completion": _CHAT_KINDS,
    "preference": ("dpo", "orpo", "simpo", "kto", "reward"),
    "unpaired-preference": ("kto",),
    "prompt-only": ("grpo", "self_distill", "sdpo", "mopd"),
    "tasks": ("grpo", "sdpo"),
    "retrieval-pairs": ("embed", "rerank"),
    "scored-pairs": ("embed", "rerank"),
    "decision": ("decision",),
    "router-traces": ("router",),
}
"""Each shape, and the training kinds that take it."""
GOAL_KINDS = {
    "sft": "sft",
    "preference": "dpo",
    "distill": "distill",
    "reward": "reward",
    "embed": "embed",
    "rerank": "rerank",
    "decision": "decision",
    "classifier": "decision",
    "router": "router",
    "self-distill": "self_distill",
    "sdft": "self_distill",
    "opsd": "self_distill",
}
_TRAINED = {
    "text": {"text"},
    "messages": {"messages", "tools"},
    "prompt-completion": {"prompt", "completion", "tools"},
    "preference": {"prompt", "chosen", "rejected", "tools"},
    "unpaired-preference": {"prompt", "completion", "label", "tools"},
    "prompt-only": {"prompt"},
    "tasks": {"task_index"},
    "retrieval-pairs": {"query", "positive", "negative", "negatives"},
    "scored-pairs": {"query", "document", "label"},
    "decision": {"state", "expected_output", "questions"},
    "router-traces": {"messages", "prompt", "scores", "metadata"},
}
"""The columns training reads; rows alike in these are copies of each other."""
_SHAREGPT_ROLES = {
    "human": "user",
    "gpt": "assistant",
    "model": "assistant",
    "system": "system",
    "observation": "tool",
    "user": "user",
    "assistant": "assistant",
    "tool": "tool",
}
_IMAGE_COLUMNS = ("image", "images")
SUFFIXES = (".jsonl", ".json", ".csv", ".parquet", ".txt", ".md")
SPLIT_SCHEMA = "actuator.data-split/v1"


class DataRefusal(ActuatorRefusal, ValueError):
    """The rows cannot be used as declared; the message names the file and the row."""

    def __init__(
        self,
        message: str,
        *,
        columns: Sequence[str] = (),
        code: str | None = None,
        facts: Mapping[str, Any] | None = None,
        remedies: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        if columns:
            code = "columns_unknown"
            facts = {"columns": list(columns)}
            remedies = ({"choose": "data"},)
        super().__init__(message, code=code, facts=facts, remedies=remedies)
        self.columns = tuple(columns)


def engine_missing(what: str, needs: str) -> DataRefusal:
    from actuator import engine

    return DataRefusal(
        f"{what} needs {needs}, which the training engine installs: install the training engine "
        f"for {engine.for_words()} from the app, or run {engine.command()}.",
        code="engine_missing",
        facts={"engine": None, "for": engine.for_words(), "part": True},
        remedies=({"addon": engine.ADDON}, {"command": engine.command()}),
    )


@dataclass(frozen=True)
class Validated:
    """A dataset whose rows all have one shape."""

    path: Path
    sha256: str
    shape: str
    rows: list[dict[str, Any]]
    unused_columns: tuple[str, ...] = ()
    read: Mapping[str, str] = field(default_factory=dict)
    """Each column training reads, and the column of the file it came from."""
    revision_verified: bool = True
    images: int = 0
    tasks: str | None = None
    content: str | None = None
    """A digest of the images, or of a task set's files."""
    digests: tuple[tuple[str, ...], ...] = ()
    """The SHA-256 of each row's images."""
    tables: tuple[tuple[Any, frozenset[str]], ...] = ()
    """The tables that hold the images' bytes, and the columns they are in."""
    auto_mapped: Mapping[str, str] = field(default_factory=dict)

    @property
    def methods(self) -> tuple[str, ...]:
        return SHAPES[self.shape]
