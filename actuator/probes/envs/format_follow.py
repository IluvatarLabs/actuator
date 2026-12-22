"""Built-in ``format-follow`` RL environment: IFEval-style strict verifiable instruction constraints."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from actuator.probes.envs.base import (
    ROW_META_JSON_COL,
    EnvironmentTask,
    RolloutEnvironment,
    completion_text,
    extract_fenced_block,
    given_reference,
    strip_think_block,
    task_row,
)

__all__ = [
    "FormatFollowEnvironment",
    "check_constraint",
    "constraint_problem",
    "score_constraints",
    "validate_constraints",
]

_COUNT_KINDS: frozenset[str] = frozenset(
    {
        "min_words",
        "max_words",
        "exact_words",
        "min_sentences",
        "max_sentences",
        "min_paragraphs",
        "exact_paragraphs",
        "bullet_count",
        "min_bullets",
        "numbered_list_count",
    }
)
_SEQUENCE_KINDS: frozenset[str] = frozenset(
    {"required_keywords", "forbidden_words", "required_sections", "json_keys"}
)
_STRING_KINDS: frozenset[str] = frozenset({"starts_with", "ends_with", "code_block_lang"})
_BOOL_KINDS: frozenset[str] = frozenset(
    {"json_valid", "all_uppercase", "all_lowercase", "no_commas"}
)
_ALL_KINDS: frozenset[str] = _COUNT_KINDS | _SEQUENCE_KINDS | _STRING_KINDS | _BOOL_KINDS

_WORD_RE = re.compile(r"\b[\w'-]+\b")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")
_BULLET_LINE_RE = re.compile(r"^\s*[-*]\s+\S")
_NUMBERED_LINE_RE = re.compile(r"^\s*\d+[.)]\s+\S")
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+(.+?)\s*$")


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def _sentences(text: str) -> list[str]:
    return [seg.strip() for seg in _SENTENCE_SPLIT_RE.split(text.strip()) if seg.strip()]


def _paragraphs(text: str) -> list[str]:
    return [block.strip() for block in re.split(r"\n\s*\n", text.strip()) if block.strip()]


def _single_constraint_problem(kind: Any, value: Any) -> str | None:
    if not isinstance(kind, str) or not kind:
        return f"constraint kind must be a non-empty string, got {kind!r}"
    if kind not in _ALL_KINDS:
        return f"unknown format constraint {kind!r}"
    if kind in _COUNT_KINDS:
        return (
            None
            if not isinstance(value, bool) and isinstance(value, int) and value >= 0
            else f"constraint {kind!r} must be a non-negative integer, got {value!r}"
        )
    if kind in _SEQUENCE_KINDS:
        if not isinstance(value, (list, tuple)):
            return f"constraint {kind!r} must be a list of non-empty strings, got {value!r}"
        for idx, el in enumerate(value):
            if not isinstance(el, str) or not (el if kind == "json_keys" else el.strip()):
                return f"constraint {kind!r} element {idx} must be a non-empty string, got {el!r}"
        return None
    if kind in _STRING_KINDS:
        return (
            None
            if isinstance(value, str) and value.strip()
            else f"constraint {kind!r} must be a non-empty string, got {value!r}"
        )
    return (
        None if isinstance(value, bool) else f"constraint {kind!r} must be a boolean, got {value!r}"
    )


def _extract_constraint_pairs(constraints: Any) -> tuple[list[tuple[str, Any]], str | None]:
    pairs: list[tuple[str, Any]] = []
    if isinstance(constraints, Mapping):
        if not constraints:
            return [], "constraints must contain at least one constraint"
        for kind, value in constraints.items():
            problem = _single_constraint_problem(kind, value)
            if problem is not None:
                return [], problem
            pairs.append((kind, value))
        return pairs, None
    if isinstance(constraints, Sequence) and not isinstance(constraints, (str, bytes, bytearray)):
        if not constraints:
            return [], "constraints must contain at least one constraint"
        for idx, entry in enumerate(constraints, start=1):
            if not isinstance(entry, Mapping):
                return [], f"constraint entry {idx} must be a mapping, got {type(entry).__name__}"
            if not entry:
                return [], f"constraint entry {idx} must not be empty"
            items = (
                [(entry["kind"], entry["value"])]
                if ("kind" in entry and "value" in entry)
                else ([] if "kind" in entry else list(entry.items()))
            )
            if not items:
                return [], f"constraint entry {idx} ({entry['kind']!r}) is missing 'value'"
            for kind, value in items:
                problem = _single_constraint_problem(kind, value)
                if problem is not None:
                    return [], f"constraint entry {idx}: {problem}"
                pairs.append((kind, value))
        return pairs, None
    return (
        [],
        f"constraints must be a mapping or list of mappings, got {type(constraints).__name__}",
    )


def constraint_problem(constraints: Any) -> str | None:
    """Return a plain-English problem describing why ``constraints`` is invalid, or ``None``."""
    return _extract_constraint_pairs(constraints)[1]


def validate_constraints(
    constraints: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> list[tuple[str, Any]]:
    """Validate ``constraints`` and return normalized ``(kind, value)`` pairs or raise ``ValueError``."""
    pairs, problem = _extract_constraint_pairs(constraints)
    if problem is not None:
        raise ValueError(problem)
    return pairs


def _eval_constraint(stripped: str, kind: str, value: Any) -> bool:
    if not stripped:
        return False
    if kind in ("min_words", "max_words", "exact_words"):
        n = len(_words(stripped))
        return (
            n >= value
            if kind == "min_words"
            else (n <= value if kind == "max_words" else n == value)
        )
    if kind in ("min_sentences", "max_sentences"):
        n = len(_sentences(stripped))
        return n >= value if kind == "min_sentences" else n <= value
    if kind in ("min_paragraphs", "exact_paragraphs"):
        n = len(_paragraphs(stripped))
        return n >= value if kind == "min_paragraphs" else n == value
    if kind in ("bullet_count", "min_bullets"):
        n = sum(1 for line in stripped.splitlines() if _BULLET_LINE_RE.match(line))
        return n == value if kind == "bullet_count" else n >= value
    if kind == "numbered_list_count":
        return sum(1 for line in stripped.splitlines() if _NUMBERED_LINE_RE.match(line)) == value
    if kind == "required_keywords":
        lower = stripped.lower()
        return all(kw.lower() in lower for kw in value)
    if kind == "forbidden_words":
        lower = stripped.lower()
        return not any(re.search(rf"(?<!\w){re.escape(w.lower())}(?!\w)", lower) for w in value)
    if kind == "required_sections":
        headings = {
            m.group(1).strip().lower()
            for line in stripped.splitlines()
            if (m := _HEADING_RE.match(line))
        }
        return all(sec.strip().lower() in headings for sec in value)
    if kind in ("json_valid", "json_keys"):
        try:
            parsed = json.loads(extract_fenced_block(stripped, languages=("json",)) or stripped)
        except ValueError:
            return False
        if kind == "json_valid":
            return isinstance(parsed, (dict, list)) if value else True
        return isinstance(parsed, dict) and all(k in parsed for k in value)
    if kind == "starts_with":
        return stripped.startswith(value)
    if kind == "ends_with":
        return stripped.endswith(value)
    if kind in ("all_uppercase", "all_lowercase"):
        letters = [ch for ch in stripped if ch.isalpha()]
        return bool(letters) and all(
            ch.isupper() if kind == "all_uppercase" else ch.islower() for ch in letters
        )
    if kind == "no_commas":
        return "," not in stripped
    if kind == "code_block_lang":
        return extract_fenced_block(stripped, languages=(value,)) is not None
    raise ValueError(f"unknown format constraint {kind!r}")


def check_constraint(text: str, kind: str, value: Any) -> bool:
    """Evaluate one verifiable formatting/instruction constraint against ``text``."""
    problem = _single_constraint_problem(kind, value)
    if problem is not None:
        raise ValueError(problem)
    return _eval_constraint(text.strip(), kind, value)


def score_constraints(
    text: str, constraints: Mapping[str, Any] | Sequence[Mapping[str, Any]]
) -> float:
    """Return ``1.0`` when ``text`` satisfies every constraint, else ``0.0`` (strict IFEval scoring)."""
    pairs = validate_constraints(constraints)
    stripped = text.strip()
    return 1.0 if all(_eval_constraint(stripped, kind, value) for kind, value in pairs) else 0.0


_SYSTEM_PROMPT = (
    "Follow every formatting, length, keyword, and structural constraint in the user's "
    "prompt precisely."
)

_STARTER_FORMAT_TASKS: tuple[tuple[str, str, dict[str, Any]], ...] = (
    (
        "fmt_01",
        (
            "Explain how HTTP caching works in exactly 2 paragraphs. Include the words "
            "'header' and 'stale', and do not use the word 'browser'."
        ),
        {
            "exact_paragraphs": 2,
            "required_keywords": ["header", "stale"],
            "forbidden_words": ["browser"],
        },
    ),
    (
        "fmt_02",
        (
            "List exactly 4 markdown bullet points (starting with `- `) describing best "
            "practices for database backups. Stay between 25 and 80 words total."
        ),
        {"bullet_count": 4, "min_words": 25, "max_words": 80},
    ),
    (
        "fmt_03",
        (
            "Write a concise incident report with two markdown headings: `## Summary` and "
            "`## Next Steps`. Include the keyword 'mitigated' and end with 'END OF REPORT'."
        ),
        {
            "required_sections": ["Summary", "Next Steps"],
            "required_keywords": ["mitigated"],
            "ends_with": "END OF REPORT",
        },
    ),
    (
        "fmt_04",
        (
            "Describe why unit tests matter in ALL LOWERCASE letters without using a single "
            "comma. Use between 20 and 50 words."
        ),
        {"all_lowercase": True, "no_commas": True, "min_words": 20, "max_words": 50},
    ),
    (
        "fmt_05",
        (
            "Write a numbered checklist of exactly 5 steps (1. through 5.) for deploying a "
            "web service. Include the words 'rollback' and 'health'."
        ),
        {"numbered_list_count": 5, "required_keywords": ["rollback", "health"]},
    ),
    (
        "fmt_06",
        (
            "Return a valid JSON object containing keys `service`, `owner`, and `slo_target` "
            "for an authentication API. Do not add prose outside the JSON."
        ),
        {"json_valid": True, "json_keys": ["service", "owner", "slo_target"]},
    ),
    (
        "fmt_07",
        (
            "Write an alert banner in ALL UPPERCASE starting with 'ALERT:' and containing "
            "between 10 and 25 words. Do not use the word 'sorry'."
        ),
        {
            "all_uppercase": True,
            "starts_with": "ALERT:",
            "min_words": 10,
            "max_words": 25,
            "forbidden_words": ["sorry"],
        },
    ),
    (
        "fmt_08",
        (
            "Explain Python list comprehensions with a ```python``` fenced code block and "
            "include the keywords 'iterable' and 'readable'. Keep total length under 120 "
            "words."
        ),
        {
            "code_block_lang": "python",
            "required_keywords": ["iterable", "readable"],
            "max_words": 120,
        },
    ),
    (
        "fmt_09",
        (
            "Write a product pitch in exactly 3 sentences. Start with 'Introducing' and "
            "avoid the words 'revolutionary' and 'disruptive'."
        ),
        {
            "min_sentences": 3,
            "max_sentences": 3,
            "starts_with": "Introducing",
            "forbidden_words": ["revolutionary", "disruptive"],
        },
    ),
    (
        "fmt_10",
        (
            "Provide a structured book review using markdown headings `## Premise`, `## "
            "Strengths`, and `## Verdict`. Write at least 45 words and at most 140 words."
        ),
        {
            "required_sections": ["Premise", "Strengths", "Verdict"],
            "min_words": 45,
            "max_words": 140,
        },
    ),
    (
        "fmt_11",
        (
            "Summarize Git rebasing in exactly 3 markdown bullet points (`- `). Mention "
            "'commits' and 'history', and forbid the word 'dangerous'."
        ),
        {
            "bullet_count": 3,
            "required_keywords": ["commits", "history"],
            "forbidden_words": ["dangerous"],
        },
    ),
    (
        "fmt_12",
        (
            "Give a 2-paragraph overview of solar energy storage. Use no commas anywhere and "
            "include the keyword 'grid'."
        ),
        {"exact_paragraphs": 2, "no_commas": True, "required_keywords": ["grid"]},
    ),
    (
        "fmt_13",
        (
            "Write a ```bash``` code block showing how to inspect disk usage, and include at "
            "least 2 markdown bullets explaining the flags."
        ),
        {"code_block_lang": "bash", "min_bullets": 2},
    ),
    (
        "fmt_14",
        (
            "Write a release note starting with 'Release Notes:' and ending with 'Thank "
            "you.' using between 30 and 75 words and including 'latency'."
        ),
        {
            "starts_with": "Release Notes:",
            "ends_with": "Thank you.",
            "min_words": 30,
            "max_words": 75,
            "required_keywords": ["latency"],
        },
    ),
    (
        "fmt_15",
        (
            "Return a valid JSON object with keys `language`, `framework`, `license`, and "
            "`stars` describing a fictional open-source CLI tool."
        ),
        {"json_valid": True, "json_keys": ["language", "framework", "license", "stars"]},
    ),
    (
        "fmt_16",
        (
            "Write a numbered 3-step troubleshooting guide (1. 2. 3.) for high memory usage. "
            "Include 'profiler' and forbid the word 'restart'."
        ),
        {
            "numbered_list_count": 3,
            "required_keywords": ["profiler"],
            "forbidden_words": ["restart"],
        },
    ),
    (
        "fmt_17",
        (
            "Compose a short thank-you note in all lowercase with at least 2 sentences and "
            "at most 4 sentences, containing the words 'feedback' and 'team'."
        ),
        {
            "all_lowercase": True,
            "min_sentences": 2,
            "max_sentences": 4,
            "required_keywords": ["feedback", "team"],
        },
    ),
    (
        "fmt_18",
        (
            "Create a project proposal with headings `## Goal` and `## Milestones`, at least "
            "3 bullet points under milestones, and between 50 and 150 words total."
        ),
        {
            "required_sections": ["Goal", "Milestones"],
            "min_bullets": 3,
            "min_words": 50,
            "max_words": 150,
        },
    ),
)


def _extract_row_constraints(target: Any) -> tuple[Any, str | None]:
    if isinstance(target, EnvironmentTask):
        if target.metadata.get("constraints") is not None:
            return target.metadata["constraints"], "constraints"
        return (target.answer, "answer") if target.answer is not None else (None, None)
    if not isinstance(target, Mapping):
        return None, None
    resolved: Mapping[str, Any] = target
    raw_meta = target.get(ROW_META_JSON_COL)
    if isinstance(raw_meta, str) and raw_meta:
        try:
            parsed = json.loads(raw_meta)
        except (TypeError, ValueError, RecursionError):
            parsed = None
        if isinstance(parsed, Mapping):
            resolved = {**target, **parsed}
    if resolved.get("constraints") is not None:
        return resolved["constraints"], "constraints"
    if resolved.get("answer") is not None:
        return resolved["answer"], "answer"
    nested = resolved.get("metadata")
    if isinstance(nested, Mapping) and nested.get("constraints") is not None:
        return nested["constraints"], "metadata.constraints"
    return None, None


class FormatFollowEnvironment(RolloutEnvironment):
    """IFEval-style verifiable instruction-following constraints RL environment."""

    name = "format-follow"
    title = "Following Format Rules"
    description = (
        "Verifiable instruction-following constraints (word/bullet/section/JSON/forbidden-word "
        "checks); an answer scores 1 only when it meets every one."
    )
    multi_turn = False
    max_turns = 1

    def tasks(self) -> list[EnvironmentTask]:
        return [
            EnvironmentTask(
                task_id=tid,
                prompt=prompt,
                answer=c,
                metadata={"constraints": dict(c)},
                system_prompt=_SYSTEM_PROMPT,
            )
            for tid, prompt, c in _STARTER_FORMAT_TASKS
        ]

    def rows_problem(self, rows: Iterable[Any]) -> str | None:
        for number, row in enumerate(rows, start=1):
            if not isinstance(row, (EnvironmentTask, Mapping)):
                return f"env:format-follow row {number} must be a mapping, got {type(row).__name__}"
            constraints, field = _extract_row_constraints(row)
            if constraints is None:
                return (
                    "env:format-follow scores each row against 'constraints' (or 'answer'), "
                    f"and row {number} has none"
                )
            if isinstance(constraints, str):
                try:
                    constraints = json.loads(constraints)
                except ValueError as exc:
                    return f"env:format-follow row {number} has malformed JSON in {field!r}: {exc}"
                except RecursionError:
                    return (
                        f"env:format-follow row {number} has {field!r} nested too deeply to parse"
                    )
            problem = constraint_problem(constraints)
            if problem is not None:
                return f"env:format-follow row {number} has invalid constraints: {problem}"
        return None

    def score(
        self, state: Any, completion: Any, task: EnvironmentTask | Mapping[str, Any] | None = None
    ) -> float:
        cleaned = strip_think_block(completion_text(completion))
        if not cleaned:
            return 0.0
        target = (
            task
            if task is not None
            else (state.get("task") if isinstance(state, Mapping) else None)
        )
        constraints, _ = _extract_row_constraints(target)
        if isinstance(constraints, str):
            try:
                constraints = json.loads(constraints)
            except (ValueError, RecursionError):
                return 0.0
        return 0.0 if constraints is None else score_constraints(cleaned, constraints)

    def reference(self, task: EnvironmentTask | Mapping[str, Any]) -> str | None:
        return given_reference(task_row(task))
