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

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from actuator.eval.sanity import GenerationSanity, check_generation_sanity
from actuator.eval.stats import (
    ALPHA,
    paired_verdict_statistics,
    significant_improvement,
    significant_regression,
)
from actuator.probes.pack import PackScore

__all__ = [
    "CANARY_CATEGORIES",
    "CANARY_DIGEST",
    "CANARY_PROMPTS",
    "CanaryComparison",
    "CanaryPrompt",
    "CanaryScore",
    "canary_prompts",
    "compare_canary",
    "grade_canary_item",
    "run_canary_in_process",
    "score_canary_completions",
]

CANARY_CATEGORIES = ("format", "json", "math", "reasoning", "knowledge")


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


def canary_prompts(limit: int | None = None) -> tuple[CanaryPrompt, ...]:
    """Return the built-in canary prompts (optionally sliced to ``limit``)."""
    if limit is None:
        return CANARY_PROMPTS
    if limit < 1:
        raise ValueError(f"limit must be positive, got {limit}")
    return CANARY_PROMPTS[:limit]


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

    def to_pack_score(self) -> PackScore:
        """Convert to :class:`PackScore` for interoperability with :func:`ship_gate`."""
        return PackScore(
            pack="canary",
            n=self.n,
            scored=self.scored,
            hits=self.hits,
            per_probe=self.per_item,
            digest=self.digest,
        )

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

    def as_dict(self) -> dict[str, Any]:
        return {
            "original": self.original.as_dict(),
            "trained": self.trained.as_dict(),
            "delta": self.delta,
            "by_category_delta": dict(self.by_category_delta),
            "statistics": dict(self.statistics),
            "regressed": self.regressed,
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
    if regressed or delta <= -warn_drop:
        lead = (
            "Your task improved, but general instruction-following dropped"
            if task_improved
            else "General instruction-following dropped"
        )
        p_note = f", p={stats['p_one_sided']:.3g}" if stats else ""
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


def run_canary_in_process(
    model: Any,
    tokenizer: Any,
    *,
    prompts: Sequence[CanaryPrompt] = CANARY_PROMPTS,
    use_adapter: bool = True,
    batch_size: int = 8,
    max_new_tokens: int = 128,
    device: str | None = None,
    chat: bool = True,
) -> CanaryScore:
    """Run the general-capability canary directly on an already-loaded model.

    Zero subprocess spawn and zero extra VRAM: toggles PEFT adapters when
    ``use_adapter=False`` (baseline) and runs greedy decoding under
    ``torch.no_grad()`` + ``model.eval()``, restoring model state on exit.
    """
    from actuator.adapters.trl.measure import generate_in_process

    use_chat = chat and getattr(tokenizer, "chat_template", None) is not None
    rows = [
        {"prompt": [{"role": "user", "content": item.prompt}] if use_chat else item.prompt}
        for item in prompts
    ]
    completions, eos_flags = generate_in_process(
        model,
        tokenizer,
        rows,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        use_adapter=use_adapter,
        device=device,
    )
    return score_canary_completions(completions, prompts=prompts, answers_eos=eos_flags)
