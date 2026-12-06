"""Built-in ``format-follow`` RL environment: IFEval-style verifiable instruction constraints.

Checks composable deterministic constraints — word counts, sentence counts, paragraph
counts, bullet/numbered list counts, markdown headings, fenced code blocks, JSON keys,
required keywords, forbidden words, casing, and prefix/suffix rules — returning the
fraction of satisfied constraints in ``[0.0, 1.0]``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from actuator.probes.envs.base import (
    EnvironmentTask,
    RolloutEnvironment,
    completion_text,
    extract_fenced_block,
    strip_think_block,
)

__all__ = [
    "FormatFollowEnvironment",
    "check_constraint",
    "score_constraints",
]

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


def check_constraint(text: str, kind: str, value: Any) -> bool:
    """Evaluate one verifiable formatting/instruction constraint against ``text``."""
    stripped = text.strip()
    if not stripped:
        return False

    if kind == "min_words":
        return len(_words(stripped)) >= int(value)
    if kind == "max_words":
        return len(_words(stripped)) <= int(value)
    if kind == "exact_words":
        return len(_words(stripped)) == int(value)
    if kind == "min_sentences":
        return len(_sentences(stripped)) >= int(value)
    if kind == "max_sentences":
        return len(_sentences(stripped)) <= int(value)
    if kind == "min_paragraphs":
        return len(_paragraphs(stripped)) >= int(value)
    if kind == "exact_paragraphs":
        return len(_paragraphs(stripped)) == int(value)
    if kind == "bullet_count":
        count = sum(1 for line in stripped.splitlines() if _BULLET_LINE_RE.match(line))
        return count == int(value)
    if kind == "min_bullets":
        count = sum(1 for line in stripped.splitlines() if _BULLET_LINE_RE.match(line))
        return count >= int(value)
    if kind == "numbered_list_count":
        count = sum(1 for line in stripped.splitlines() if _NUMBERED_LINE_RE.match(line))
        return count == int(value)
    if kind == "required_keywords":
        lower = stripped.lower()
        return all(str(kw).lower() in lower for kw in value)
    if kind == "forbidden_words":
        lower = stripped.lower()
        for word in value:
            if re.search(rf"(?<!\w){re.escape(str(word).lower())}(?!\w)", lower):
                return False
        return True
    if kind == "required_sections":
        headings = {
            m.group(1).strip().lower()
            for line in stripped.splitlines()
            if (m := _HEADING_RE.match(line)) is not None
        }
        return all(str(sec).strip().lower() in headings for sec in value)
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
        return stripped.startswith(str(value))
    if kind == "ends_with":
        return stripped.endswith(str(value))
    if kind == "all_uppercase":
        letters = [ch for ch in stripped if ch.isalpha()]
        return bool(letters) and all(ch.isupper() for ch in letters)
    if kind == "all_lowercase":
        letters = [ch for ch in stripped if ch.isalpha()]
        return bool(letters) and all(ch.islower() for ch in letters)
    if kind == "no_commas":
        return "," not in stripped
    if kind == "code_block_lang":
        return extract_fenced_block(stripped, languages=(str(value),)) is not None
    raise ValueError(f"unknown format constraint {kind!r}")


def score_constraints(text: str, constraints: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> float:
    """Return the fraction of constraints satisfied by ``text`` in ``[0.0, 1.0]``."""
    pairs: list[tuple[str, Any]] = []
    if isinstance(constraints, Mapping):
        pairs = list(constraints.items())
    else:
        for item in constraints:
            if "kind" in item:
                pairs.append((str(item["kind"]), item.get("value")))
            else:
                pairs.extend(item.items())
    if not pairs:
        return 0.0
    passed = sum(1 for kind, value in pairs if check_constraint(text, kind, value))
    return round(passed / len(pairs), 6)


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


class FormatFollowEnvironment(RolloutEnvironment):
    """IFEval-style verifiable instruction-following constraints RL environment."""

    name = "format-follow"
    title = "Following Format Rules"
    description = "Verifiable instruction-following constraints (word/bullet/section/JSON/forbidden-word checks)."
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
        constraints: Any = None
        if isinstance(target, EnvironmentTask):
            constraints = target.metadata.get("constraints") or target.answer
        elif isinstance(target, Mapping):
            constraints = target.get("constraints") or target.get("answer")
        if isinstance(constraints, str):
            try:
                constraints = json.loads(constraints)
            except ValueError:
                return 0.0
        if not isinstance(constraints, (Mapping, Sequence)):
            return 0.0
        return score_constraints(cleaned, constraints)
