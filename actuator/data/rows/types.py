"""Core dataset row types, schemas, column mapping, and Q/A text parsing (pure stdlib)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

_SFT = ("sft", "distill")
SHAPES: dict[str, tuple[str, ...]] = {
    "text": _SFT,
    "messages": (*_SFT, "self_distill", "sdpo", "mopd"),
    "prompt-completion": (*_SFT, "self_distill", "sdpo", "mopd"),
    "preference": ("dpo", "orpo", "simpo", "kto", "reward"),
    "unpaired-preference": ("kto",),
    "prompt-only": ("grpo", "self_distill", "sdpo", "mopd"),
    "tasks": ("grpo", "sdpo"),
    "retrieval-pairs": ("embed", "rerank"),
    "scored-pairs": ("embed", "rerank"),
    "decision": ("decision",),
    "router-traces": ("router",),
}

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

_FORMATS: tuple[tuple[str, str, frozenset[str], frozenset[str]], ...] = (
    (
        "preference",
        "preference",
        frozenset({"chosen", "rejected"}),
        frozenset({"prompt", "input", "tools"}),
    ),
    (
        "unpaired preference",
        "unpaired-preference",
        frozenset({"prompt", "completion", "label"}),
        frozenset({"input", "tools"}),
    ),
    (
        "decision",
        "decision",
        frozenset({"state", "expected_output"}),
        frozenset({"questions", "session_id", "metadata"}),
    ),
    (
        "router-traces",
        "router-traces",
        frozenset({"messages", "scores"}),
        frozenset({"metadata", "metrics", "costs", "group_id", "session_id", "routing"}),
    ),
    (
        "router-traces-prompt",
        "router-traces",
        frozenset({"prompt", "scores"}),
        frozenset({"metadata", "metrics", "costs", "group_id", "session_id", "routing"}),
    ),
    ("chat messages", "messages", frozenset({"messages"}), frozenset({"tools"})),
    ("sharegpt", "messages", frozenset({"conversations"}), frozenset({"system", "tools"})),
    ("dolly", "messages", frozenset({"instruction", "context", "response"}), frozenset()),
    (
        "alpaca",
        "messages",
        frozenset({"instruction", "output"}),
        frozenset({"input", "system", "history"}),
    ),
    (
        "prompt-completion",
        "prompt-completion",
        frozenset({"prompt", "completion"}),
        frozenset({"input", "tools"}),
    ),
    ("prompt-only", "prompt-only", frozenset({"prompt"}), frozenset({"input"})),
    (
        "retrieval-pairs",
        "retrieval-pairs",
        frozenset({"query", "positive"}),
        frozenset({"negative", "negatives"}),
    ),
    (
        "anchor-positive",
        "retrieval-pairs",
        frozenset({"anchor", "positive"}),
        frozenset({"negative", "negatives"}),
    ),
    (
        "scored-query-doc",
        "scored-pairs",
        frozenset({"query", "document", "label"}),
        frozenset({"score"}),
    ),
    (
        "scored-query-doc-score",
        "scored-pairs",
        frozenset({"query", "document", "score"}),
        frozenset({"label"}),
    ),
    (
        "scored-sentences",
        "scored-pairs",
        frozenset({"sentence1", "sentence2", "score"}),
        frozenset({"label"}),
    ),
    (
        "scored-sentences-label",
        "scored-pairs",
        frozenset({"sentence1", "sentence2", "label"}),
        frozenset({"score"}),
    ),
    ("text", "text", frozenset({"text"}), frozenset()),
)

_TRL_KEYS = frozenset(
    {"prompt", "completion", "chosen", "rejected", "label", "messages", "text", "conversations"}
    | {"input_ids", "attention_mask", "labels", "completion_mask", "assistant_masks"}
    | {"seq_lengths", "image", "images", "chat_template_kwargs"}
    | {"ref_chosen_logps", "ref_rejected_logps", "ref_logps", "ref_KL_logps"}
)

_TRAINED = {
    "text": frozenset({"text"}),
    "messages": frozenset({"messages", "tools"}),
    "prompt-completion": frozenset({"prompt", "completion", "tools"}),
    "preference": frozenset({"prompt", "chosen", "rejected", "tools"}),
    "unpaired-preference": frozenset({"prompt", "completion", "label", "tools"}),
    "prompt-only": frozenset({"prompt"}),
    "tasks": frozenset({"task_index"}),
    "retrieval-pairs": frozenset({"query", "positive", "negative", "negatives"}),
    "scored-pairs": frozenset({"query", "document", "label"}),
    "decision": frozenset({"state", "expected_output", "questions"}),
    "router-traces": frozenset({"messages", "prompt", "scores", "metadata"}),
}

_SHAREGPT_ROLES = {
    "human": "user",
    "gpt": "assistant",
    "system": "system",
    "observation": "tool",
    "user": "user",
    "assistant": "assistant",
    "tool": "tool",
}
_TOOL_CALL = "function_call"

TARGETS = (
    "prompt",
    "completion",
    "messages",
    "chosen",
    "rejected",
    "label",
    "text",
    "input",
    "instruction",
    "output",
    "system",
    "history",
    "context",
    "response",
    "conversations",
    "tools",
    "chat_template_kwargs",
    "answer",
    "check",
    "solution",
    "hint",
    "reference",
    "demonstration",
    "image",
    "images",
    "query",
    "positive",
    "negative",
    "negatives",
    "document",
    "score",
    "anchor",
    "sentence1",
    "sentence2",
    "state",
    "expected_output",
    "questions",
    "scores",
    "metadata",
    "metrics",
    "group_id",
    "session_id",
)

_NOT_JOINED = frozenset(
    {
        "messages",
        "conversations",
        "tools",
        "chat_template_kwargs",
        "history",
        "label",
        "image",
        "images",
        "expected_output",
        "questions",
        "scores",
        "metadata",
        "metrics",
    }
)

SPLIT_SCHEMA = "actuator.data-split/v1"
SUFFIXES = (".jsonl", ".json", ".csv", ".parquet", ".txt", ".md")
_IMAGE_COLUMNS = ("image", "images")
_IMAGE_TOKEN = re.compile(
    r"[<\[][^<>\[\]\s\\{}]*(?:image|img|vision|media)[^<>\[\]\s\\{}]*[>\]]", re.IGNORECASE
)
_ROWS_AT_ONCE = 1000
_ANSWERS = {
    "prompt-completion": ("completion",),
    "preference": ("chosen", "rejected"),
    "unpaired-preference": ("completion",),
    "prompt-only": (),
}

RESERVED_CHAT_TEMPLATE_KWARGS: frozenset[str] = frozenset(
    {
        "tokenize",
        "add_generation_prompt",
        "tools",
        "return_tensors",
        "return_dict",
        "chat_template",
        "continue_final_message",
        "return_assistant_tokens_mask",
    }
)
PER_ROW_CHAT_TEMPLATE_KWARGS_KINDS: frozenset[str] = frozenset(
    {"sft", "dpo", "kto", "orpo", "simpo", "reward", "distill"}
)
CONTAMINATION_NGRAM = 8
CONTAMINATION_THRESHOLD = 0.5

_QA_QUESTION_RE = re.compile(
    r"^\s*(?:[#>*\-]+\s*)?(?:\*\*|__)?(?:Q|Question)(?:\s*\d+)?(?:\*\*|__)?\s*:\s*(?:\*\*|__)?\s*(.*)$",
    re.IGNORECASE,
)
_QA_ANSWER_RE = re.compile(
    r"^\s*(?:[#>*\-]+\s*)?(?:\*\*|__)?(?:A|Answer)(?:\s*\d+)?(?:\*\*|__)?\s*:\s*(?:\*\*|__)?\s*(.*)$",
    re.IGNORECASE,
)
_MD_HEADING_RE = re.compile(r"^\s*#{1,6}\s+\S")

_PREFERENCE_ALIAS_PAIRS = (
    ("chosen_response", "rejected_response"),
    ("accepted", "rejected"),
    ("preferred", "dispreferred"),
    ("better", "worse"),
    ("good_response", "bad_response"),
)
_QA_ALIAS_PAIRS = (
    ("question", "answer"),
    ("query", "response"),
    ("instruction", "output"),
    ("input", "output"),
    ("user", "assistant"),
    ("prompt", "response"),
    ("question", "response"),
    ("query", "answer"),
    ("instruction", "response"),
    ("human", "assistant"),
    ("input", "target"),
    ("source", "target"),
)
_PROMPT_ALIAS_NAMES = ("prompt", "question", "query", "instruction", "input", "user")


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


@dataclass(frozen=True)
class Validated:
    path: Path
    sha256: str
    shape: str
    rows: list[dict[str, Any]]
    unused_columns: tuple[str, ...] = ()
    read: Mapping[str, str] = field(default_factory=dict)
    revision_verified: bool = True
    images: int = 0
    tasks: str | None = None
    content: str | None = None
    digests: tuple[tuple[str, ...], ...] = ()
    tables: tuple[tuple[Any, frozenset[str]], ...] = ()
    quality: Mapping[str, Any] = field(default_factory=dict)
    auto_mapped: Mapping[str, str] = field(default_factory=dict)

    @property
    def methods(self) -> tuple[str, ...]:
        return SHAPES[self.shape]


def parse_qa_text(text: str) -> list[dict[str, str]]:
    """Split ``Q:/A:`` or ``Question:/Answer:`` plain-text or Markdown blocks into rows."""
    rows: list[dict[str, str]] = []
    state: str | None = None
    q_lines: list[str] = []
    a_lines: list[str] = []
    total_nonblank = 0
    saw_non_qa_heading = False
    a_saw_blank = False
    a_lines_after_blank = 0

    def _flush() -> None:
        nonlocal q_lines, a_lines
        p = "\n".join(q_lines).strip()
        c = "\n".join(a_lines).strip()
        if p and c:
            rows.append({"prompt": p, "completion": c})
        q_lines = []
        a_lines = []

    for raw_line in text.split("\n"):
        if raw_line.endswith("\r"):
            raw_line = raw_line[:-1]
        stripped = raw_line.strip()
        if stripped:
            total_nonblank += 1
        q_match = _QA_QUESTION_RE.match(raw_line)
        if q_match:
            if state == "a":
                _flush()
            else:
                q_lines = []
                a_lines = []
            state = "q"
            a_saw_blank = False
            a_lines_after_blank = 0
            first = q_match.group(1).strip()
            if first:
                q_lines.append(first)
            continue
        a_match = _QA_ANSWER_RE.match(raw_line)
        if a_match and state == "q":
            state = "a"
            a_saw_blank = False
            a_lines_after_blank = 0
            first = a_match.group(1).strip()
            if first:
                a_lines.append(first)
            continue
        if state is None:
            if stripped and not _MD_HEADING_RE.match(raw_line):
                return []
            continue
        if state == "q":
            q_lines.append(raw_line.rstrip())
        elif state == "a":
            if not stripped:
                a_saw_blank = a_saw_blank or bool(a_lines)
                a_lines.append("")
            else:
                saw_non_qa_heading = saw_non_qa_heading or bool(_MD_HEADING_RE.match(raw_line))
                a_lines_after_blank += int(a_saw_blank)
                a_lines.append(raw_line.rstrip())

    if state == "a":
        _flush()
    if not rows:
        return []
    if len(rows) == 1 and (
        saw_non_qa_heading
        or (a_lines_after_blank >= 4 and a_lines_after_blank > total_nonblank * 0.5)
    ):
        return []
    return rows


def _find_prompt_alias(
    by_lower: Mapping[str, str], existing: set[str], excluded: tuple[str, str]
) -> str | None:
    if "prompt" in existing:
        return None
    for alias in _PROMPT_ALIAS_NAMES:
        col = by_lower.get(alias)
        if col and col not in excluded and (col == "prompt" or "prompt" not in existing):
            return col if col != "prompt" else None
    return None


def auto_map_columns(columns: Sequence[str], *, prefer: str | None = None) -> dict[str, str]:
    """Infer a column mapping from common alias names when standard TRL names are absent."""
    existing = set(columns)
    by_lower: dict[str, str] = {}
    for col in columns:
        lower = col.strip().lower()
        if lower not in by_lower or col == lower:
            by_lower[lower] = col

    def _can_map(src: str, target: str) -> bool:
        return src == target or target not in existing

    def _match_preference() -> dict[str, str]:
        for c_alias, r_alias in _PREFERENCE_ALIAS_PAIRS:
            c_col = by_lower.get(c_alias)
            r_col = by_lower.get(r_alias)
            if not (c_col and r_col and _can_map(c_col, "chosen") and _can_map(r_col, "rejected")):
                continue
            mapping = {
                **({c_col: "chosen"} if c_col != "chosen" else {}),
                **({r_col: "rejected"} if r_col != "rejected" else {}),
            }
            p_col = _find_prompt_alias(by_lower, existing, (c_col, r_col))
            if p_col:
                mapping[p_col] = "prompt"
            if mapping:
                return mapping
        return {}

    def _match_qa() -> dict[str, str]:
        for p_alias, c_alias in _QA_ALIAS_PAIRS:
            p_col = by_lower.get(p_alias)
            c_col = by_lower.get(c_alias)
            if not (
                p_col and c_col and _can_map(p_col, "prompt") and _can_map(c_col, "completion")
            ):
                continue
            mapping = {
                **({p_col: "prompt"} if p_col != "prompt" else {}),
                **({c_col: "completion"} if c_col != "completion" else {}),
            }
            if mapping:
                return mapping
        return {}

    if prefer in ("sft", "distill"):
        return _match_qa() or _match_preference()
    return _match_preference() or _match_qa()


def parse_columns(text: str) -> dict[str, str]:
    """``--columns instruction=prompt,output=completion`` as ``{"instruction": "prompt", ...}``."""
    mapping: dict[str, str] = {}
    for pair in text.split(","):
        source, equals, target = (part.strip() for part in pair.partition("="))
        if not (source and equals and target):
            raise DataRefusal(
                f"--columns {text!r}: write each column as YOUR_COLUMN=NAME, separated by commas, "
                "for example --columns question=prompt,answer=completion"
            )
        if source in mapping:
            raise DataRefusal(f"--columns {text!r}: {source!r} is named twice")
        mapping[source] = target
    return mapping


def _checked_columns(columns: Mapping[str, str], path: Path) -> dict[str, str]:
    unknown = sorted(t for s, t in columns.items() if t not in (*TARGETS, s))
    if unknown:
        raise DataRefusal(
            f"{path}: a column can be named one of {', '.join(TARGETS)}, or named as itself; "
            f"{', '.join(unknown)} is not one of them"
        )
    unjoinable = sorted(f"{s}={t}" for s, t in columns.items() if "+" in s and t in _NOT_JOINED)
    if unjoinable:
        raise DataRefusal(
            f"{path}: {', '.join(unjoinable)} joins several columns into a field that is not text "
            f"({', '.join(sorted(_NOT_JOINED))}); join columns into a text field such as prompt or completion"
        )
    twice = sorted({t for t in columns.values() if list(columns.values()).count(t) > 1})
    if twice:
        raise DataRefusal(f"{path}: two of your columns are named {', '.join(twice)}")
    return dict(columns)
