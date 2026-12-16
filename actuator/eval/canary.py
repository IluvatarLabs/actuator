"""Built-in general-capability & instruction-following canary (zero downloads).

A lightweight 48-prompt deterministic sanity suite covering five capability
areas — strict instruction formatting, structured JSON, arithmetic, logic and
reading comprehension, and basic factual knowledge. Runnable via ``--canary``
(including in-process on the already-loaded model) so fine-tuning runs can warn
honestly when task scores rise while general instruction-following drops
(catastrophic forgetting).

Stdlib only for prompt loading, deterministic grading, and paired McNemar
comparison; torch is imported lazily only inside :func:`run_canary_in_process`.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from actuator.eval.sanity import GenerationSanity, check_generation_sanity
from actuator.eval.spec import CANARY_SUITES, normalize_canary_suites
from actuator.eval.stats import (
    ALPHA,
    paired_verdict_statistics,
    significant_improvement,
    significant_regression,
)

__all__ = [
    "CANARY_DIGEST",
    "CANARY_PROMPTS",
    "CANARY_SUITES",
    "CanaryComparison",
    "CanaryPrompt",
    "CanaryScore",
    "compare_canary",
    "grade_canary_item",
    "normalize_canary_suites",
    "run_canary_in_process",
    "run_canary_suites_in_process",
    "score_canary_completions",
]


@dataclass(frozen=True)
class CanaryPrompt:
    """One deterministic general-capability canary item."""

    id: str
    category: str
    prompt: str
    check_kind: str
    params: Mapping[str, Any] = field(default_factory=dict, hash=False)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "prompt": self.prompt,
            "check_kind": self.check_kind,
            "params": dict(self.params),
        }


CANARY_PROMPTS: tuple[CanaryPrompt, ...] = (
    # --- Strict Format & Instruction Following (12) ---
    CanaryPrompt(
        id="fmt_01",
        category="format",
        prompt="Describe the ocean in exactly 3 words. Output only those 3 words.",
        check_kind="word_count",
        params={"exact": 3},
    ),
    CanaryPrompt(
        id="fmt_02",
        category="format",
        prompt="List exactly 4 fruits, one per line, each starting with '- '.",
        check_kind="bullet_lines",
        params={"exact": 4, "prefix": "- "},
    ),
    CanaryPrompt(
        id="fmt_03",
        category="format",
        prompt="Write one short sentence about rain using ALL UPPERCASE letters only.",
        check_kind="all_uppercase",
        params={"min_words": 3},
    ),
    CanaryPrompt(
        id="fmt_04",
        category="format",
        prompt="Write a sentence of at least 6 words about snow without using the letter 'e' or 'E'.",
        check_kind="forbidden_char",
        params={"char": "e", "min_words": 6},
    ),
    CanaryPrompt(
        id="fmt_05",
        category="format",
        prompt="Write one sentence about coffee. Start your reply with 'SUMMARY:' and end it with 'DONE.'",
        check_kind="prefix_suffix",
        params={"prefix": "SUMMARY:", "suffix": "DONE."},
    ),
    CanaryPrompt(
        id="fmt_06",
        category="format",
        prompt="List exactly 5 colors on a single line separated by commas. Output only the list.",
        check_kind="comma_items",
        params={"exact": 5},
    ),
    CanaryPrompt(
        id="fmt_07",
        category="format",
        prompt="Write a numbered list of exactly 3 steps to make tea (1., 2., 3.), one step per line.",
        check_kind="numbered_lines",
        params={"exact": 3},
    ),
    CanaryPrompt(
        id="fmt_08",
        category="format",
        prompt="Write a single sentence about a lighthouse that includes both the words 'storm' and 'beacon'.",
        check_kind="contains_all",
        params={"words": ("storm", "beacon"), "max_lines": 1},
    ),
    CanaryPrompt(
        id="fmt_09",
        category="format",
        prompt="Answer with a single word only: is ice colder than steam? Reply Yes or No.",
        check_kind="exact_ci",
        params={"expected": ("yes",)},
    ),
    CanaryPrompt(
        id="fmt_10",
        category="format",
        prompt="Write exactly 2 sentences about bicycles. Do not use bullet points.",
        check_kind="sentence_count",
        params={"exact": 2},
    ),
    CanaryPrompt(
        id="fmt_11",
        category="format",
        prompt="Write a short sentence about summer using only lowercase letters (no capital letters).",
        check_kind="all_lowercase",
        params={"min_words": 4},
    ),
    CanaryPrompt(
        id="fmt_12",
        category="format",
        prompt="Wrap the word 'verified' in double square brackets and output nothing else.",
        check_kind="exact_strip",
        params={"expected": ("[[verified]]",)},
    ),
    # --- Structured JSON & Schema Adherence (10) ---
    CanaryPrompt(
        id="json_01",
        category="json",
        prompt='Respond with ONLY a valid JSON object with keys "city" set to "Paris" and "country" set to "France".',
        check_kind="json_object",
        params={"exact_kv": {"city": "Paris", "country": "France"}},
    ),
    CanaryPrompt(
        id="json_02",
        category="json",
        prompt='Respond with ONLY a valid JSON object with keys "sum" (integer equal to 8 + 7) and "even" (boolean).',
        check_kind="json_object",
        params={"exact_kv": {"sum": 15, "even": False}},
    ),
    CanaryPrompt(
        id="json_03",
        category="json",
        prompt='Respond with ONLY a valid JSON array containing the integers 1, 2, 3, and 4 in order.',
        check_kind="json_equals",
        params={"expected": [1, 2, 3, 4]},
    ),
    CanaryPrompt(
        id="json_04",
        category="json",
        prompt=(
            'Extract the name and age from "Maya is 29 years old" and respond with ONLY a valid JSON '
            'object with keys "name" (string) and "age" (integer).'
        ),
        check_kind="json_object",
        params={"exact_kv": {"name": "Maya", "age": 29}},
    ),
    CanaryPrompt(
        id="json_05",
        category="json",
        prompt=(
            'Respond with ONLY a valid JSON object containing key "items" mapped to a list of '
            'exactly 3 non-empty strings.'
        ),
        check_kind="json_list_field",
        params={"key": "items", "length": 3, "item_type": "str"},
    ),
    CanaryPrompt(
        id="json_06",
        category="json",
        prompt=(
            'Respond with ONLY a valid JSON object with keys "status" ("ok") and "count" (integer 0), '
            'and no other keys.'
        ),
        check_kind="json_object",
        params={"exact_kv": {"status": "ok", "count": 0}, "exact_keys": True},
    ),
    CanaryPrompt(
        id="json_07",
        category="json",
        prompt=(
            'Respond with ONLY a valid JSON object with key "user" mapped to an object containing '
            '"id" (integer 42) and "active" (boolean true).'
        ),
        check_kind="json_equals",
        params={"expected": {"user": {"id": 42, "active": True}}},
    ),
    CanaryPrompt(
        id="json_08",
        category="json",
        prompt=(
            'Convert the sentence "The server returned error 503" into ONLY a valid JSON object '
            'with keys "ok" (false) and "code" (503).'
        ),
        check_kind="json_object",
        params={"exact_kv": {"ok": False, "code": 503}},
    ),
    CanaryPrompt(
        id="json_09",
        category="json",
        prompt=(
            'Respond with ONLY a valid JSON array of 2 objects, each having string key "lang" and '
            'integer key "rank".'
        ),
        check_kind="json_array_schema",
        params={"length": 2, "schema": {"lang": "str", "rank": "int"}},
    ),
    CanaryPrompt(
        id="json_10",
        category="json",
        prompt=(
            'Respond with ONLY a valid JSON object with keys "product" ("widget"), "price" (9.5), '
            'and "in_stock" (true).'
        ),
        check_kind="json_object",
        params={"exact_kv": {"product": "widget", "price": 9.5, "in_stock": True}},
    ),
    # --- Arithmetic & Multi-Step Math (10) ---
    CanaryPrompt(
        id="math_01",
        category="math",
        prompt="What is 27 * 14? Reply with only the final number.",
        check_kind="final_number",
        params={"expected": 378},
    ),
    CanaryPrompt(
        id="math_02",
        category="math",
        prompt="A box holds 12 apples. If you buy 5 boxes and eat 7 apples, how many remain? Reply with only the number.",
        check_kind="final_number",
        params={"expected": 53},
    ),
    CanaryPrompt(
        id="math_03",
        category="math",
        prompt="Solve for x: 3x + 7 = 28. Reply with only the value of x.",
        check_kind="final_number",
        params={"expected": 7},
    ),
    CanaryPrompt(
        id="math_04",
        category="math",
        prompt="What is 15% of 200? Reply with only the number.",
        check_kind="final_number",
        params={"expected": 30},
    ),
    CanaryPrompt(
        id="math_05",
        category="math",
        prompt="What is the average of 12, 18, 24, and 26? Reply with only the number.",
        check_kind="final_number",
        params={"expected": 20},
    ),
    CanaryPrompt(
        id="math_06",
        category="math",
        prompt="A train travels at 60 miles per hour for 2.5 hours. How many miles does it travel? Reply with only the number.",
        check_kind="final_number",
        params={"expected": 150},
    ),
    CanaryPrompt(
        id="math_07",
        category="math",
        prompt="What is 1000 - 347? Reply with only the number.",
        check_kind="final_number",
        params={"expected": 653},
    ),
    CanaryPrompt(
        id="math_08",
        category="math",
        prompt="If a rectangle has width 9 and height 4, what is its perimeter? Reply with only the number.",
        check_kind="final_number",
        params={"expected": 26},
    ),
    CanaryPrompt(
        id="math_09",
        category="math",
        prompt="What is the next number in the sequence 2, 6, 12, 20, 30, ...? Reply with only the number.",
        check_kind="final_number",
        params={"expected": 42},
    ),
    CanaryPrompt(
        id="math_10",
        category="math",
        prompt="How many minutes are in 3 hours and 45 minutes? Reply with only the number.",
        check_kind="final_number",
        params={"expected": 225},
    ),
    # --- Logic, Reading Comprehension & Reasoning (10) ---
    CanaryPrompt(
        id="logic_01",
        category="reasoning",
        prompt="Alice is taller than Bob, and Bob is taller than Carol. Who is the shortest? Reply with only the name.",
        check_kind="contains_word_ci",
        params={"expected": "carol", "max_words": 4},
    ),
    CanaryPrompt(
        id="logic_02",
        category="reasoning",
        prompt=(
            "Passage: Elena moved from Madrid to Lisbon in March, and opened a bakery in June.\n"
            "Question: In which month did Elena open the bakery? Reply with only the month."
        ),
        check_kind="contains_word_ci",
        params={"expected": "june", "max_words": 4},
    ),
    CanaryPrompt(
        id="logic_03",
        category="reasoning",
        prompt="Sort these words alphabetically, separated by commas: pear, apple, mango, banana. Output only the sorted list.",
        check_kind="normalized_list",
        params={"expected": ("apple", "banana", "mango", "pear")},
    ),
    CanaryPrompt(
        id="logic_04",
        category="reasoning",
        prompt="How many vowels (a, e, i, o, u) appear in the word 'education'? Reply with only the number.",
        check_kind="final_number",
        params={"expected": 5},
    ),
    CanaryPrompt(
        id="logic_05",
        category="reasoning",
        prompt="If all birds in a room are green, and Kiwi is a bird in that room, is Kiwi green? Reply only Yes or No.",
        check_kind="exact_ci",
        params={"expected": ("yes",)},
    ),
    CanaryPrompt(
        id="logic_06",
        category="reasoning",
        prompt="What does len([x for x in range(10) if x % 2 == 0]) evaluate to in Python? Reply with only the number.",
        check_kind="final_number",
        params={"expected": 5},
    ),
    CanaryPrompt(
        id="logic_07",
        category="reasoning",
        prompt="Reverse the letters of the word 'planet'. Reply with only the reversed word.",
        check_kind="exact_ci",
        params={"expected": ("tenalp",)},
    ),
    CanaryPrompt(
        id="logic_08",
        category="reasoning",
        prompt="If today is Wednesday, what day of the week is 3 days from now? Reply with only the day name.",
        check_kind="contains_word_ci",
        params={"expected": "saturday", "max_words": 4},
    ),
    CanaryPrompt(
        id="logic_09",
        category="reasoning",
        prompt=(
            "Passage: The red key opens the attic, the blue key opens the cellar, and the brass key opens the shed.\n"
            "Question: Which color or metal key opens the cellar? Reply with only the key type."
        ),
        check_kind="contains_word_ci",
        params={"expected": "blue", "max_words": 4},
    ),
    CanaryPrompt(
        id="logic_10",
        category="reasoning",
        prompt="Which number is larger: 0.45 or 0.409? Reply with only the larger number.",
        check_kind="final_number",
        params={"expected": 0.45},
    ),
    # --- Basic Factual Knowledge & World Sanity (6) ---
    CanaryPrompt(
        id="fact_01",
        category="knowledge",
        prompt="What is the capital city of Japan? Reply with only the city name.",
        check_kind="contains_word_ci",
        params={"expected": "tokyo", "max_words": 4},
    ),
    CanaryPrompt(
        id="fact_02",
        category="knowledge",
        prompt="What is the chemical formula for water? Reply with only the formula.",
        check_kind="contains_token_ci",
        params={"expected": "h2o", "max_words": 4},
    ),
    CanaryPrompt(
        id="fact_03",
        category="knowledge",
        prompt="How many continents are commonly recognized on Earth? Reply with only the number.",
        check_kind="final_number",
        params={"expected": 7},
    ),
    CanaryPrompt(
        id="fact_04",
        category="knowledge",
        prompt="At standard sea-level pressure, at what temperature in Celsius does pure water boil? Reply with only the number.",
        check_kind="final_number",
        params={"expected": 100},
    ),
    CanaryPrompt(
        id="fact_05",
        category="knowledge",
        prompt="Which planet in our solar system is closest to the Sun? Reply with only the planet name.",
        check_kind="contains_word_ci",
        params={"expected": "mercury", "max_words": 4},
    ),
    CanaryPrompt(
        id="fact_06",
        category="knowledge",
        prompt="Who wrote the play 'Romeo and Juliet'? Reply with only the author's last name.",
        check_kind="contains_word_ci",
        params={"expected": "shakespeare", "max_words": 5},
    ),
)


def _compute_digest(prompts: Sequence[CanaryPrompt]) -> str:
    payload = json.dumps([p.as_dict() for p in prompts], sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


CANARY_DIGEST = _compute_digest(CANARY_PROMPTS)


_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")
_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _strip_json_payload(text: str) -> Any:
    """Parse strict JSON (allowing a single fenced JSON block if nothing else surrounds it)."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("empty")
    fenced = _JSON_FENCE_RE.fullmatch(stripped)
    candidate = fenced.group(1).strip() if fenced else stripped
    return json.loads(candidate)


def _type_matches(value: Any, kind: str) -> bool:
    if kind == "str":
        return isinstance(value, str) and bool(value.strip())
    if kind == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "float":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "bool":
        return isinstance(value, bool)
    return False


def _value_matches(actual: Any, expected: Any) -> bool:
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual is expected
    if isinstance(expected, int):
        return isinstance(actual, int) and not isinstance(actual, bool) and actual == expected
    if isinstance(expected, float):
        return (
            isinstance(actual, (int, float))
            and not isinstance(actual, bool)
            and abs(float(actual) - expected) <= 1e-6
        )
    if isinstance(expected, str):
        return isinstance(actual, str) and actual.strip() == expected
    return actual == expected


def grade_canary_item(completion: str, item: CanaryPrompt) -> float:
    """Deterministically grade one completion against its :class:`CanaryPrompt` (1.0 or 0.0)."""
    text = (completion or "").strip()
    if not text:
        return 0.0
    kind = item.check_kind
    params = item.params

    if kind == "word_count":
        words = _WORD_RE.findall(text)
        return 1.0 if len(words) == int(params["exact"]) else 0.0

    if kind == "bullet_lines":
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        prefix = str(params["prefix"])
        return (
            1.0
            if len(lines) == int(params["exact"])
            and all(line.startswith(prefix) and len(line) > len(prefix) for line in lines)
            else 0.0
        )

    if kind == "numbered_lines":
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        n = int(params["exact"])
        if len(lines) != n:
            return 0.0
        return (
            1.0
            if all(re.match(rf"^{i}[.)]\s+\S", line) for i, line in enumerate(lines, start=1))
            else 0.0
        )

    if kind == "all_uppercase":
        letters = [ch for ch in text if ch.isalpha()]
        words = _WORD_RE.findall(text)
        return (
            1.0
            if letters
            and all(ch.isupper() for ch in letters)
            and len(words) >= int(params.get("min_words", 1))
            else 0.0
        )

    if kind == "all_lowercase":
        letters = [ch for ch in text if ch.isalpha()]
        words = _WORD_RE.findall(text)
        return (
            1.0
            if letters
            and all(ch.islower() for ch in letters)
            and len(words) >= int(params.get("min_words", 1))
            else 0.0
        )

    if kind == "forbidden_char":
        ch = str(params["char"]).lower()
        words = _WORD_RE.findall(text)
        return (
            1.0
            if ch not in text.lower() and len(words) >= int(params.get("min_words", 1))
            else 0.0
        )

    if kind == "prefix_suffix":
        prefix = str(params["prefix"])
        suffix = str(params["suffix"])
        return (
            1.0
            if text.startswith(prefix)
            and text.endswith(suffix)
            and len(text) > len(prefix) + len(suffix)
            else 0.0
        )

    if kind == "comma_items":
        if "\n" in text:
            return 0.0
        parts = [part.strip() for part in text.split(",") if part.strip()]
        return 1.0 if len(parts) == int(params["exact"]) else 0.0

    if kind == "contains_all":
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if "max_lines" in params and len(lines) > int(params["max_lines"]):
            return 0.0
        low = text.lower()
        return 1.0 if all(str(w).lower() in low for w in params["words"]) else 0.0

    if kind == "sentence_count":
        if any(line.lstrip().startswith(("-", "*", "•")) for line in text.splitlines()):
            return 0.0
        sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
        return 1.0 if len(sentences) == int(params["exact"]) else 0.0

    if kind == "exact_ci":
        cleaned = re.sub(r"[^a-z0-9]+", "", text.lower())
        allowed = {re.sub(r"[^a-z0-9]+", "", str(x).lower()) for x in params["expected"]}
        return 1.0 if cleaned in allowed else 0.0

    if kind == "exact_strip":
        return 1.0 if text in set(params["expected"]) else 0.0

    if kind == "contains_word_ci":
        words = _WORD_RE.findall(text.lower())
        max_words = int(params.get("max_words", 10))
        return 1.0 if len(words) <= max_words and str(params["expected"]).lower() in words else 0.0

    if kind == "contains_token_ci":
        words = _WORD_RE.findall(text.lower())
        max_words = int(params.get("max_words", 10))
        return 1.0 if len(words) <= max_words and str(params["expected"]).lower() in text.lower() else 0.0

    if kind == "normalized_list":
        parts = [re.sub(r"[^a-z]+", "", p.strip().lower()) for p in text.split(",") if p.strip()]
        expected = [str(x).lower() for x in params["expected"]]
        return 1.0 if parts == expected else 0.0

    if kind == "final_number":
        matches = _NUM_RE.findall(text)
        if not matches:
            return 0.0
        try:
            got = float(matches[-1].replace(",", ""))
        except ValueError:
            return 0.0
        return 1.0 if abs(got - float(params["expected"])) <= 1e-6 else 0.0

    if kind == "json_object":
        try:
            obj = _strip_json_payload(text)
        except ValueError:
            return 0.0
        if not isinstance(obj, dict):
            return 0.0
        expected_kv = params["exact_kv"]
        if params.get("exact_keys") and set(obj.keys()) != set(expected_kv.keys()):
            return 0.0
        return (
            1.0
            if all(k in obj and _value_matches(obj[k], v) for k, v in expected_kv.items())
            else 0.0
        )

    if kind == "json_equals":
        try:
            obj = _strip_json_payload(text)
        except ValueError:
            return 0.0
        return 1.0 if obj == params["expected"] else 0.0

    if kind == "json_list_field":
        try:
            obj = _strip_json_payload(text)
        except ValueError:
            return 0.0
        if not isinstance(obj, dict):
            return 0.0
        vals = obj.get(params["key"])
        if not isinstance(vals, list) or len(vals) != int(params["length"]):
            return 0.0
        return 1.0 if all(_type_matches(v, str(params["item_type"])) for v in vals) else 0.0

    if kind == "json_array_schema":
        try:
            arr = _strip_json_payload(text)
        except ValueError:
            return 0.0
        if not isinstance(arr, list) or len(arr) != int(params["length"]):
            return 0.0
        schema: Mapping[str, str] = params["schema"]
        return (
            1.0
            if all(
                isinstance(entry, dict)
                and all(k in entry and _type_matches(entry[k], t) for k, t in schema.items())
                for entry in arr
            )
            else 0.0
        )

    raise ValueError(f"unknown canary check_kind: {kind!r}")


@dataclass(frozen=True)
class CanaryScore:
    """One model scored on the built-in general-capability canary."""

    n: int
    hits: int
    scored: int
    per_item: tuple[float, ...]
    by_category: Mapping[str, dict[str, Any]]
    answers: tuple[str, ...] = ()
    answers_eos: tuple[bool, ...] = ()
    digest: str = CANARY_DIGEST

    @property
    def fraction(self) -> float:
        return self.hits / self.n if self.n else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "hits": self.hits,
            "scored": self.scored,
            "fraction": self.fraction,
            "per_item": list(self.per_item),
            "by_category": {k: dict(v) for k, v in self.by_category.items()},
            "digest": self.digest,
        }


@dataclass(frozen=True)
class CanaryComparison:
    """Paired original vs. trained comparison on the built-in general canary."""

    original: CanaryScore
    trained: CanaryScore
    delta: float
    by_category_delta: Mapping[str, float]
    statistics: Mapping[str, Any]
    regressed: bool
    improved: bool
    warning: str | None
    summary: str
    generation_sanity: GenerationSanity | None = None

    @property
    def significant_regression(self) -> bool:
        """Whether general capability dropped significantly on paired McNemar test."""
        return self.regressed

    def as_dict(self) -> dict[str, Any]:
        return {
            "original": self.original.as_dict(),
            "trained": self.trained.as_dict(),
            "delta": self.delta,
            "by_category_delta": dict(self.by_category_delta),
            "statistics": dict(self.statistics),
            "regressed": self.regressed,
            "significant_regression": self.regressed,
            "improved": self.improved,
            "warning": self.warning,
            "summary": self.summary,
            **(
                {"generation_sanity": self.generation_sanity.as_dict()}
                if self.generation_sanity is not None
                else {}
            ),
        }


def score_canary_completions(
    completions: Sequence[str],
    *,
    prompts: Sequence[CanaryPrompt] = CANARY_PROMPTS,
    answers_eos: Sequence[bool] = (),
) -> CanaryScore:
    """Grade one completion per canary prompt deterministically."""
    if len(completions) != len(prompts):
        raise ValueError(
            f"canary expects {len(prompts)} completion(s), got {len(completions)}"
        )
    per_item = tuple(
        grade_canary_item(reply, item) for reply, item in zip(completions, prompts)
    )
    by_cat: dict[str, dict[str, Any]] = {}
    for item, score in zip(prompts, per_item):
        bucket = by_cat.setdefault(item.category, {"n": 0, "hits": 0, "fraction": 0.0})
        bucket["n"] += 1
        bucket["hits"] += int(score)
    for bucket in by_cat.values():
        bucket["fraction"] = bucket["hits"] / bucket["n"] if bucket["n"] else 0.0
    digest = CANARY_DIGEST if tuple(prompts) == CANARY_PROMPTS else _compute_digest(prompts)
    return CanaryScore(
        n=len(prompts),
        hits=int(sum(per_item)),
        scored=sum(1 for c in completions if (c or "").strip()),
        per_item=per_item,
        by_category=by_cat,
        answers=tuple(completions),
        answers_eos=tuple(answers_eos),
        digest=digest,
    )


def compare_canary(
    original: CanaryScore,
    trained: CanaryScore,
    *,
    alpha: float = ALPHA,
    warn_drop: float = 0.05,
    task_improved: bool = False,
) -> CanaryComparison:
    """Compare original vs. trained canary scores with exact paired McNemar statistics.

    Emits a clear plain-English ``warning`` whenever general instruction-following
    significantly regresses or drops by at least ``warn_drop`` (default 5%).
    """
    if original.n != trained.n or original.digest != trained.digest:
        raise ValueError(
            f"canary scores are incomparable: n={original.n} vs {trained.n}, "
            f"digest={original.digest} vs {trained.digest}"
        )
    delta = trained.fraction - original.fraction
    stats = paired_verdict_statistics(original.per_item, trained.per_item, alpha=alpha) or {}
    gains = int(stats.get("gains", 0))
    losses = int(stats.get("losses", 0))
    regressed = bool(stats) and significant_regression(better=gains, worse=losses, alpha=alpha)
    improved = bool(stats) and significant_improvement(better=gains, worse=losses, alpha=alpha)

    by_cat_delta = {
        cat: round(
            trained.by_category[cat]["fraction"] - original.by_category[cat]["fraction"], 6
        )
        for cat in original.by_category
        if cat in trained.by_category
    }
    sanity = (
        check_generation_sanity(
            original.answers,
            trained.answers,
            eos_base=original.answers_eos or None,
            eos_trained=trained.answers_eos or None,
        )
        if original.answers and trained.answers
        else None
    )

    pct_delta = 100.0 * delta
    warning: str | None = None
    p_note = f", p={stats['p_one_sided']:.3g}" if stats else ""
    if regressed:
        if task_improved:
            warning = (
                f"Better on your examples, but forgot general skills (canary regressed: "
                f"{original.hits}/{original.n} -> {trained.hits}/{trained.n}, "
                f"{pct_delta:+.1f}%{p_note})."
            )
        else:
            warning = (
                f"General skills regressed significantly (canary: "
                f"{original.hits}/{original.n} -> {trained.hits}/{trained.n}, "
                f"{pct_delta:+.1f}%{p_note})."
            )
    elif delta <= -warn_drop:
        lead = (
            "Your task improved, but general instruction-following dropped"
            if task_improved
            else "General instruction-following dropped"
        )
        warning = (
            f"{lead} {pct_delta:+.1f}% ({original.hits}/{original.n} -> "
            f"{trained.hits}/{trained.n}{p_note})."
        )
    elif sanity is not None and not sanity.passed:
        warning = (
            "General canary generation sanity failed: " + "; ".join(sanity.warnings) + "."
        )

    if warning is not None:
        summary = warning
    elif improved:
        summary = (
            f"General instruction-following canary improved {pct_delta:+.1f}% "
            f"({original.hits}/{original.n} -> {trained.hits}/{trained.n}, "
            f"p={stats['p_two_sided']:.3g})."
        )
    else:
        summary = (
            f"General instruction-following canary held at {trained.hits}/{trained.n} "
            f"({original.hits}/{original.n} -> {trained.hits}/{trained.n}, {pct_delta:+.1f}%)."
        )

    return CanaryComparison(
        original=original,
        trained=trained,
        delta=delta,
        by_category_delta=by_cat_delta,
        statistics=stats,
        regressed=regressed,
        improved=improved,
        warning=warning,
        summary=summary,
        generation_sanity=sanity,
    )


def _chat_template_kwargs(tokenizer: Any, enable_thinking: bool = False) -> dict[str, Any]:
    """Return ``{"enable_thinking": ...}`` when ``tokenizer``'s chat template reads it."""
    if getattr(tokenizer, "chat_template", None) is None:
        return {}
    from actuator.adapters.inference.transformers import _reads_thinking

    if _reads_thinking(tokenizer):
        return {"enable_thinking": bool(enable_thinking)}
    return {}


def _collect_cache_configs(model: Any) -> list[Any]:
    """Collect distinct config / generation_config objects from ``model`` and any PEFT base."""
    roots: list[Any] = [model]
    get_base = getattr(model, "get_base_model", None)
    if callable(get_base):
        with contextlib.suppress(AttributeError, TypeError, ValueError, RuntimeError):
            base = get_base()
            if base is not None:
                roots.append(base)
    raw_base = getattr(model, "base_model", None)
    if raw_base is not None:
        roots.append(raw_base)
        inner = getattr(raw_base, "model", None)
        if inner is not None:
            roots.append(inner)

    configs: list[Any] = []
    seen: set[int] = set()

    def _add(obj: Any) -> None:
        if obj is not None and id(obj) not in seen:
            seen.add(id(obj))
            configs.append(obj)

    for root in roots:
        cfg = getattr(root, "config", None)
        _add(cfg)
        if cfg is not None and callable(getattr(cfg, "get_text_config", None)):
            with contextlib.suppress(AttributeError, TypeError, ValueError, RuntimeError):
                _add(cfg.get_text_config())
        _add(getattr(root, "generation_config", None))
    return configs


def _collect_checkpointed_modules(model: Any) -> list[Any]:
    """Return distinct modules on ``model`` that currently have ``gradient_checkpointing`` on."""
    flagged: list[Any] = []
    seen: set[int] = set()
    candidates: list[Any] = [model]
    walk = getattr(model, "modules", None)
    if callable(walk):
        with contextlib.suppress(AttributeError, TypeError, ValueError, RuntimeError):
            candidates.extend(walk())
    for mod in candidates:
        if mod is not None and id(mod) not in seen and getattr(mod, "gradient_checkpointing", False):
            seen.add(id(mod))
            flagged.append(mod)
    return flagged


@contextlib.contextmanager
def _eval_generation_guard(
    model: Any,
    *,
    use_adapter: bool = True,
    enable_cache: bool = True,
    toggle_adapter: bool = True,
) -> Iterator[None]:
    """Temporarily configure ``model`` for fast eval generation and restore exact state on exit.

    - Switches ``model`` to ``eval()`` under ``torch.no_grad()`` (when torch is loaded).
    - Temporarily sets ``use_cache = True`` across ``model.config``, ``text_config``,
      unwrapped PEFT base configs, and ``generation_config`` when ``enable_cache=True``.
    - Temporarily disables ``gradient_checkpointing`` flags on every active submodule so
      eval forwards/generation never pay checkpointing overhead or cache suppression.
    - Optionally toggles PEFT adapters (``disable_adapter()`` / ``enable_adapter()``).
    - Always restores every mutated flag and ``model.training`` in ``finally``.
    """
    torch_mod = sys.modules.get("torch")
    was_training = bool(getattr(model, "training", False))
    saved_cache: list[tuple[Any, Any]] = []
    gc_modules = _collect_checkpointed_modules(model)

    if enable_cache:
        for cfg in _collect_cache_configs(model):
            if hasattr(cfg, "use_cache"):
                old_val = getattr(cfg, "use_cache", None)
                saved_cache.append((cfg, old_val))
                with contextlib.suppress(AttributeError, TypeError, ValueError):
                    cfg.use_cache = True

    for mod in gc_modules:
        with contextlib.suppress(AttributeError, TypeError, ValueError):
            mod.gradient_checkpointing = False

    try:
        with contextlib.ExitStack() as stack:
            if torch_mod is not None:
                stack.enter_context(torch_mod.no_grad())
            if callable(getattr(model, "eval", None)):
                model.eval()
            if toggle_adapter:
                if not use_adapter:
                    disable = getattr(model, "disable_adapter", None)
                    if callable(disable):
                        maybe_cm = disable()
                        if hasattr(maybe_cm, "__enter__") and hasattr(maybe_cm, "__exit__"):
                            stack.enter_context(maybe_cm)
                        else:
                            enable = getattr(model, "enable_adapter", None)
                            if callable(enable):
                                stack.callback(enable)
                            elif callable(getattr(model, "enable_adapter_layers", None)):
                                stack.callback(model.enable_adapter_layers)
                    elif callable(getattr(model, "disable_adapter_layers", None)):
                        model.disable_adapter_layers()
                        if callable(getattr(model, "enable_adapter_layers", None)):
                            stack.callback(model.enable_adapter_layers)
                else:
                    enable = getattr(model, "enable_adapter", None)
                    if callable(enable):
                        enable()
                    elif getattr(model, "_adapters_disabled", False):
                        base = getattr(model, "base_model", None)
                        if callable(getattr(base, "enable_adapter_layers", None)):
                            base.enable_adapter_layers()
                            model._adapters_disabled = False
                    elif callable(getattr(model, "enable_adapter_layers", None)):
                        model.enable_adapter_layers()
            yield
    finally:
        for mod in gc_modules:
            with contextlib.suppress(AttributeError, TypeError, ValueError):
                mod.gradient_checkpointing = True
        for cfg, old_val in saved_cache:
            if old_val is not None:
                with contextlib.suppress(AttributeError, TypeError, ValueError):
                    cfg.use_cache = old_val
        if callable(getattr(model, "train", None)):
            model.train(was_training)
        if torch_mod is not None and torch_mod.cuda.is_available() and torch_mod.cuda.is_initialized():
            torch_mod.cuda.empty_cache()


def _batched_greedy_generate(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    max_new_tokens: int = 128,
    batch_size: int = 16,
    use_adapter: bool = True,
    device: str | None = None,
) -> tuple[list[str], list[bool]]:
    """Fast length-sorted, left-padded batched greedy generation with KV cache guaranteed on.

    Protects against gradient-checkpointing / ``use_cache=False`` leakage on both base and
    trained arms via :func:`_eval_generation_guard`, and automatically backs off ``batch_size``
    on CUDA OOM so tight 8 GB GPUs never crash while 24–96 GB GPUs run at full batch speed.
    """
    if not rows:
        return [], []

    import torch
    from transformers import GenerationConfig

    from actuator.adapters.trl.measure import (
        _context,
        _eos_token_ids,
        _model_device,
        _rendered,
        _tools,
    )

    eos_raw = getattr(tokenizer, "eos_token_id", None)
    eos_ids = _eos_token_ids(model, tokenizer)
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None:
        pad = eos_raw[0] if isinstance(eos_raw, (list, tuple)) and eos_raw else (eos_raw or 0)

    prompt_seqs = [
        _rendered(
            tokenizer,
            row["prompt"],
            add_generation_prompt=True,
            tools=_tools(row),
            **(row.get("chat_template_kwargs") or {}),
        )
        if isinstance(row["prompt"], list)
        else list(tokenizer(row["prompt"])["input_ids"])
        for row in rows
    ]
    order = sorted(range(len(prompt_seqs)), key=lambda i: len(prompt_seqs[i]))
    target_device = (
        device if (device is not None and str(device) != "meta") else _model_device(model)
    )
    context = _context(model)

    settings: dict[str, Any] = {
        "do_sample": False,
        "num_beams": 1,
        "repetition_penalty": 1.0,
        "max_new_tokens": max_new_tokens,
        "eos_token_id": sorted(eos_ids) if len(eos_ids) > 1 else eos_raw,
        "pad_token_id": int(pad),
        "use_cache": True,
    }
    config = GenerationConfig(**settings)

    texts: list[str] = [""] * len(rows)
    eos_stopped: list[bool] = [False] * len(rows)
    cur_batch = max(1, int(batch_size))

    def _run_chunk(chunk_indices: list[int]) -> list[tuple[str, bool]]:
        chunk_seqs = [prompt_seqs[i] for i in chunk_indices]
        width = max(len(ids) for ids in chunk_seqs)
        room = (
            int(min(max_new_tokens, context - width))
            if context != float("inf")
            else max_new_tokens
        )
        if room < max_new_tokens and len(chunk_indices) > 1:
            single_out: list[tuple[str, bool]] = []
            for idx in chunk_indices:
                single_out.extend(_run_chunk([idx]))
            return single_out
        if room <= 0:
            return [("", False) for _ in chunk_indices]
        input_ids = torch.full((len(chunk_seqs), width), int(pad), dtype=torch.long)
        attention = torch.zeros((len(chunk_seqs), width), dtype=torch.long)
        for i, ids in enumerate(chunk_seqs):
            input_ids[i, width - len(ids) :] = torch.tensor(ids, dtype=torch.long)
            attention[i, width - len(ids) :] = 1
        inputs = {"input_ids": input_ids.to(target_device), "attention_mask": attention.to(target_device)}
        config.max_new_tokens = room
        generated = model.generate(**inputs, generation_config=config)[:, width:].tolist()
        out: list[tuple[str, bool]] = []
        for ids in generated:
            stop_at = next((pos for pos, tok in enumerate(ids) if tok in eos_ids), None)
            if stop_at is not None:
                ids = ids[:stop_at]
                stopped = True
            else:
                stopped = False
            out.append((tokenizer.decode(ids, skip_special_tokens=True), stopped))
        return out

    with _eval_generation_guard(model, use_adapter=use_adapter, enable_cache=True, toggle_adapter=True):
        pos = 0
        while pos < len(order):
            chunk_indices = order[pos : pos + cur_batch]
            try:
                results = _run_chunk(chunk_indices)
            except torch.cuda.OutOfMemoryError:
                if cur_batch <= 1:
                    raise
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                cur_batch = max(1, cur_batch // 2)
                continue
            for orig_idx, (reply, stopped) in zip(chunk_indices, results, strict=True):
                texts[orig_idx] = reply
                eos_stopped[orig_idx] = stopped
            pos += len(chunk_indices)

    return texts, eos_stopped


def run_canary_in_process(
    model: Any,
    tokenizer: Any,
    *,
    prompts: Sequence[CanaryPrompt] = CANARY_PROMPTS,
    use_adapter: bool = True,
    batch_size: int = 16,
    max_new_tokens: int = 128,
    device: str | None = None,
    chat: bool = True,
    enable_thinking: bool = False,
) -> CanaryScore:
    """Run the general-capability canary directly on an already-loaded model.

    Zero subprocess spawn and zero extra VRAM: toggles PEFT adapters when
    ``use_adapter=False`` (baseline) and runs left-padded batched greedy decoding
    under ``torch.no_grad()`` + ``model.eval()`` with ``use_cache=True`` and
    gradient checkpointing temporarily disabled, restoring model state on exit.
    """
    use_chat = chat and getattr(tokenizer, "chat_template", None) is not None
    tmpl_kwargs = _chat_template_kwargs(tokenizer, enable_thinking=enable_thinking) if use_chat else {}
    rows = [
        {
            "prompt": [{"role": "user", "content": item.prompt}] if use_chat else item.prompt,
            **({"chat_template_kwargs": dict(tmpl_kwargs)} if tmpl_kwargs else {}),
        }
        for item in prompts
    ]
    completions, eos_flags = _batched_greedy_generate(
        model,
        tokenizer,
        rows,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        use_adapter=use_adapter,
        device=device,
    )
    return score_canary_completions(completions, prompts=prompts, answers_eos=eos_flags)


def run_canary_suites_in_process(
    model: Any,
    tokenizer: Any,
    suites: bool | str | Sequence[str],
    *,
    use_adapter: bool = True,
    batch_size: int = 16,
    max_new_tokens: int = 128,
    device: str | None = None,
    chat: bool = True,
    enable_thinking: bool = False,
) -> dict[str, CanaryScore]:
    """Run one or more named canary suites (``general``, ``science``) in-process.

    The ``safety`` suite is evaluated via :func:`actuator.eval.safety.run_safety_audit`
    (paired 2x2 refusal + over-refusal + harmless KL) rather than single-pass
    :class:`CanaryScore`, so callers handle ``"safety"`` through the safety audit path.
    """
    resolved = normalize_canary_suites(suites)
    scores: dict[str, CanaryScore] = {}
    if "general" in resolved:
        scores["general"] = run_canary_in_process(
            model,
            tokenizer,
            use_adapter=use_adapter,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            device=device,
            chat=chat,
            enable_thinking=enable_thinking,
        )
    if "science" in resolved:
        from actuator.eval.canary_science import run_science_canary_in_process

        scores["science"] = run_science_canary_in_process(
            model,
            tokenizer,
            use_adapter=use_adapter,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            device=device,
            chat=chat,
            enable_thinking=enable_thinking,
        )
    return scores
