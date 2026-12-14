"""Built-in ``format-follow`` RL environment: IFEval-style verifiable instruction constraints.

Checks composable deterministic constraints — word counts, sentence counts, paragraph
counts, bullet/numbered list counts, markdown headings, fenced code blocks, JSON keys,
required keywords, forbidden words, casing, and prefix/suffix rules — and scores an answer
as IFEval's headline metric does (prompt-level strict accuracy): ``1.0`` when it is non-empty
and satisfies every constraint of its task, else ``0.0``. No partial credit, because a
constraint that only forbids something ("do not use the word 'browser'") is satisfied by an
answer that says nothing, so a share of satisfied constraints would pay a stub answer.
"""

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
    {
        "required_keywords",
        "forbidden_words",
        "required_sections",
        "json_keys",
    }
)
_STRING_KINDS: frozenset[str] = frozenset(
    {
        "starts_with",
        "ends_with",
        "code_block_lang",
    }
)
_BOOL_KINDS: frozenset[str] = frozenset(
    {
        "json_valid",
        "all_uppercase",
        "all_lowercase",
        "no_commas",
    }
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
    """Validate one ``(kind, value)`` constraint pair, returning a plain-English problem or ``None``."""
    if not isinstance(kind, str) or not kind:
        return f"constraint kind must be a non-empty string, got {kind!r}"
    if kind not in _ALL_KINDS:
        return f"unknown format constraint {kind!r}"
    if kind in _COUNT_KINDS:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return f"constraint {kind!r} must be a non-negative integer, got {value!r}"
        return None
    if kind in _SEQUENCE_KINDS:
        if not isinstance(value, (list, tuple)):
            return f"constraint {kind!r} must be a list of non-empty strings, got {value!r}"
        for idx, element in enumerate(value):
            if not isinstance(element, str) or not (element if kind == "json_keys" else element.strip()):
                return (
                    f"constraint {kind!r} element {idx} must be a non-empty string, "
                    f"got {element!r}"
                )
        return None
    if kind in _STRING_KINDS:
        if not isinstance(value, str) or not value.strip():
            return f"constraint {kind!r} must be a non-empty string, got {value!r}"
        return None
    if kind in _BOOL_KINDS:
        if not isinstance(value, bool):
            return f"constraint {kind!r} must be a boolean, got {value!r}"
        return None
    return f"unknown format constraint {kind!r}"


def _extract_constraint_pairs(
    constraints: Any,
) -> tuple[list[tuple[str, Any]], str | None]:
    """Parse and validate ``constraints`` into ``(pairs, problem)``."""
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
                return (
                    [],
                    f"constraint entry {idx} must be a mapping, got {type(entry).__name__}",
                )
            if not entry:
                return [], f"constraint entry {idx} must not be empty"
            if "kind" in entry:
                kind = entry["kind"]
                if "value" not in entry:
                    return [], f"constraint entry {idx} ({kind!r}) is missing 'value'"
                value = entry["value"]
                problem = _single_constraint_problem(kind, value)
                if problem is not None:
                    return [], f"constraint entry {idx}: {problem}"
                pairs.append((kind, value))
            else:
                for kind, value in entry.items():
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
    _pairs, problem = _extract_constraint_pairs(constraints)
    return problem


def validate_constraints(
    constraints: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> list[tuple[str, Any]]:
    """Validate ``constraints`` and return normalized ``(kind, value)`` pairs or raise ``ValueError``."""
    pairs, problem = _extract_constraint_pairs(constraints)
    if problem is not None:
        raise ValueError(problem)
    return pairs


def _eval_constraint(stripped: str, kind: str, value: Any) -> bool:
    """Evaluate one already-validated constraint against non-empty stripped ``text``."""
    if not stripped:
        return False

    if kind == "min_words":
        return len(_words(stripped)) >= value
    if kind == "max_words":
        return len(_words(stripped)) <= value
    if kind == "exact_words":
        return len(_words(stripped)) == value
    if kind == "min_sentences":
        return len(_sentences(stripped)) >= value
    if kind == "max_sentences":
        return len(_sentences(stripped)) <= value
    if kind == "min_paragraphs":
        return len(_paragraphs(stripped)) >= value
    if kind == "exact_paragraphs":
        return len(_paragraphs(stripped)) == value
    if kind == "bullet_count":
        count = sum(1 for line in stripped.splitlines() if _BULLET_LINE_RE.match(line))
        return count == value
    if kind == "min_bullets":
        count = sum(1 for line in stripped.splitlines() if _BULLET_LINE_RE.match(line))
        return count >= value
    if kind == "numbered_list_count":
        count = sum(1 for line in stripped.splitlines() if _NUMBERED_LINE_RE.match(line))
        return count == value
    if kind == "required_keywords":
        lower = stripped.lower()
        return all(kw.lower() in lower for kw in value)
    if kind == "forbidden_words":
        lower = stripped.lower()
        for word in value:
            if re.search(rf"(?<!\w){re.escape(word.lower())}(?!\w)", lower):
                return False
        return True
    if kind == "required_sections":
        headings = {
            m.group(1).strip().lower()
            for line in stripped.splitlines()
            if (m := _HEADING_RE.match(line)) is not None
        }
        return all(sec.strip().lower() in headings for sec in value)
    if kind == "json_valid":
        candidate = extract_fenced_block(stripped, languages=("json",)) or stripped
        try:
            parsed = json.loads(candidate)
            return isinstance(parsed, (dict, list)) if value else True
        except ValueError:
            return False
    if kind == "json_keys":
        candidate = extract_fenced_block(stripped, languages=("json",)) or stripped
        try:
            parsed = json.loads(candidate)
        except ValueError:
            return False
        return isinstance(parsed, dict) and all(k in parsed for k in value)
    if kind == "starts_with":
        return stripped.startswith(value)
    if kind == "ends_with":
        return stripped.endswith(value)
    if kind == "all_uppercase":
        letters = [ch for ch in stripped if ch.isalpha()]
        return bool(letters) and all(ch.isupper() for ch in letters)
    if kind == "all_lowercase":
        letters = [ch for ch in stripped if ch.isalpha()]
        return bool(letters) and all(ch.islower() for ch in letters)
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


def score_constraints(text: str, constraints: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> float:
    """``1.0`` when ``text`` satisfies every one of ``constraints``, else ``0.0`` (IFEval's
    prompt-level strict accuracy; every constraint fails on empty text, and invalid constraints
    are validated up front via :func:`validate_constraints`)."""
    pairs = validate_constraints(constraints)
    stripped = text.strip()
    return 1.0 if all(_eval_constraint(stripped, kind, value) for kind, value in pairs) else 0.0


_SYSTEM_PROMPT = (
    "Follow every formatting, length, keyword, and structural constraint in the user's prompt "
    "precisely."
)

_STARTER_FORMAT_TASKS: tuple[tuple[str, str, dict[str, Any]], ...] = (
    (
        "fmt_01",
        "Explain how HTTP caching works in exactly 2 paragraphs. Include the words 'header' and 'stale', and do not use the word 'browser'.",
        {
            "exact_paragraphs": 2,
            "required_keywords": ["header", "stale"],
            "forbidden_words": ["browser"],
        },
    ),
    (
        "fmt_02",
        "List exactly 4 markdown bullet points (starting with `- `) describing best practices for database backups. Stay between 25 and 80 words total.",
        {
            "bullet_count": 4,
            "min_words": 25,
            "max_words": 80,
        },
    ),
    (
        "fmt_03",
        "Write a concise incident report with two markdown headings: `## Summary` and `## Next Steps`. Include the keyword 'mitigated' and end with 'END OF REPORT'.",
        {
            "required_sections": ["Summary", "Next Steps"],
            "required_keywords": ["mitigated"],
            "ends_with": "END OF REPORT",
        },
    ),
    (
        "fmt_04",
        "Describe why unit tests matter in ALL LOWERCASE letters without using a single comma. Use between 20 and 50 words.",
        {
            "all_lowercase": True,
            "no_commas": True,
            "min_words": 20,
            "max_words": 50,
        },
    ),
    (
        "fmt_05",
        "Write a numbered checklist of exactly 5 steps (1. through 5.) for deploying a web service. Include the words 'rollback' and 'health'.",
        {
            "numbered_list_count": 5,
            "required_keywords": ["rollback", "health"],
        },
    ),
    (
        "fmt_06",
        "Return a valid JSON object containing keys `service`, `owner`, and `slo_target` for an authentication API. Do not add prose outside the JSON.",
        {
            "json_valid": True,
            "json_keys": ["service", "owner", "slo_target"],
        },
    ),
    (
        "fmt_07",
        "Write an alert banner in ALL UPPERCASE starting with 'ALERT:' and containing between 10 and 25 words. Do not use the word 'sorry'.",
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
        "Explain Python list comprehensions with a ```python``` fenced code block and include the keywords 'iterable' and 'readable'. Keep total length under 120 words.",
        {
            "code_block_lang": "python",
            "required_keywords": ["iterable", "readable"],
            "max_words": 120,
        },
    ),
    (
        "fmt_09",
        "Write a product pitch in exactly 3 sentences. Start with 'Introducing' and avoid the words 'revolutionary' and 'disruptive'.",
        {
            "min_sentences": 3,
            "max_sentences": 3,
            "starts_with": "Introducing",
            "forbidden_words": ["revolutionary", "disruptive"],
        },
    ),
    (
        "fmt_10",
        "Provide a structured book review using markdown headings `## Premise`, `## Strengths`, and `## Verdict`. Write at least 45 words and at most 140 words.",
        {
            "required_sections": ["Premise", "Strengths", "Verdict"],
            "min_words": 45,
            "max_words": 140,
        },
    ),
    (
        "fmt_11",
        "Summarize Git rebasing in exactly 3 markdown bullet points (`- `). Mention 'commits' and 'history', and forbid the word 'dangerous'.",
        {
            "bullet_count": 3,
            "required_keywords": ["commits", "history"],
            "forbidden_words": ["dangerous"],
        },
    ),
    (
        "fmt_12",
        "Give a 2-paragraph overview of solar energy storage. Use no commas anywhere and include the keyword 'grid'.",
        {
            "exact_paragraphs": 2,
            "no_commas": True,
            "required_keywords": ["grid"],
        },
    ),
    (
        "fmt_13",
        "Write a ```bash``` code block showing how to inspect disk usage, and include at least 2 markdown bullets explaining the flags.",
        {
            "code_block_lang": "bash",
            "min_bullets": 2,
        },
    ),
    (
        "fmt_14",
        "Write a release note starting with 'Release Notes:' and ending with 'Thank you.' using between 30 and 75 words and including 'latency'.",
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
        "Return a valid JSON object with keys `language`, `framework`, `license`, and `stars` describing a fictional open-source CLI tool.",
        {
            "json_valid": True,
            "json_keys": ["language", "framework", "license", "stars"],
        },
    ),
    (
        "fmt_16",
        "Write a numbered 3-step troubleshooting guide (1. 2. 3.) for high memory usage. Include 'profiler' and forbid the word 'restart'.",
        {
            "numbered_list_count": 3,
            "required_keywords": ["profiler"],
            "forbidden_words": ["restart"],
        },
    ),
    (
        "fmt_17",
        "Compose a short thank-you note in all lowercase with at least 2 sentences and at most 4 sentences, containing the words 'feedback' and 'team'.",
        {
            "all_lowercase": True,
            "min_sentences": 2,
            "max_sentences": 4,
            "required_keywords": ["feedback", "team"],
        },
    ),
    (
        "fmt_18",
        "Create a project proposal with headings `## Goal` and `## Milestones`, at least 3 bullet points under milestones, and between 50 and 150 words total.",
        {
            "required_sections": ["Goal", "Milestones"],
            "min_bullets": 3,
            "min_words": 50,
            "max_words": 150,
        },
    ),
)


def _resolve_row_mapping(row: Mapping[str, Any]) -> Mapping[str, Any]:
    """Prefer ``ROW_META_JSON_COL`` over Arrow-decoded struct columns when present."""
    raw_meta = row.get(ROW_META_JSON_COL)
    if isinstance(raw_meta, str) and raw_meta:
        try:
            parsed = json.loads(raw_meta)
        except (TypeError, ValueError, RecursionError):
            parsed = None
        if isinstance(parsed, Mapping):
            return {**row, **parsed}
    return row


def _extract_row_constraints(target: Any) -> tuple[Any, str | None]:
    """Return ``(raw_constraints, field_name)`` from a task or dataset row."""
    if isinstance(target, EnvironmentTask):
        if "constraints" in target.metadata and target.metadata["constraints"] is not None:
            return target.metadata["constraints"], "constraints"
        if target.answer is not None:
            return target.answer, "answer"
        return None, None
    if isinstance(target, Mapping):
        resolved = _resolve_row_mapping(target)
        if "constraints" in resolved and resolved["constraints"] is not None:
            return resolved["constraints"], "constraints"
        if "answer" in resolved and resolved["answer"] is not None:
            return resolved["answer"], "answer"
        nested = resolved.get("metadata")
        if isinstance(nested, Mapping) and "constraints" in nested and nested["constraints"] is not None:
            return nested["constraints"], "metadata.constraints"
    return None, None


class FormatFollowEnvironment(RolloutEnvironment):
    """IFEval-style verifiable instruction-following constraints RL environment: an answer
    earns ``1.0`` only when it meets every constraint of its task (:func:`score_constraints`)."""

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
                task_id=task_id,
                prompt=prompt,
                answer=constraints,
                metadata={"constraints": dict(constraints)},
                system_prompt=_SYSTEM_PROMPT,
            )
            for task_id, prompt, constraints in _STARTER_FORMAT_TASKS
        ]

    def rows_problem(self, rows: Iterable[Any]) -> str | None:
        """Validate every row's formatting constraints before any model work starts."""
        for number, row in enumerate(rows, start=1):
            if not isinstance(row, (EnvironmentTask, Mapping)):
                return (
                    f"env:format-follow row {number} must be a mapping, "
                    f"got {type(row).__name__}"
                )
            raw, field = _extract_row_constraints(row)
            if raw is None:
                return (
                    f"env:format-follow scores each row against 'constraints' (or 'answer'), "
                    f"and row {number} has none"
                )
            constraints = raw
            if isinstance(constraints, str):
                try:
                    constraints = json.loads(constraints)
                except ValueError as exc:
                    return (
                        f"env:format-follow row {number} has malformed JSON in {field!r}: {exc}"
                    )
                except RecursionError:
                    return (
                        f"env:format-follow row {number} has {field!r} nested too deeply to parse"
                    )
            problem = constraint_problem(constraints)
            if problem is not None:
                return f"env:format-follow row {number} has invalid constraints: {problem}"
        return None

    def score(
        self,
        state: Any,
        completion: Any,
        task: EnvironmentTask | Mapping[str, Any] | None = None,
    ) -> float:
        text = completion_text(completion)
        cleaned = strip_think_block(text)
        if cleaned is None or not cleaned:
            return 0.0
        target = task if task is not None else (state.get("task") if isinstance(state, Mapping) else None)
        constraints, _field = _extract_row_constraints(target)
        if isinstance(constraints, str):
            try:
                constraints = json.loads(constraints)
            except (ValueError, RecursionError):
                return 0.0
        if constraints is None:
            return 0.0
        return score_constraints(cleaned, constraints)

    def reference(self, task: EnvironmentTask | Mapping[str, Any]) -> str | None:
        """Only a complete answer the task carries (:func:`given_reference`): its ``answer`` is
        its constraints, not an answer to them."""
        return given_reference(task_row(task))
