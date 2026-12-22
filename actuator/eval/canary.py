"""Built-in 48-prompt general-capability & instruction-following canary (zero downloads)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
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


def _cp(pid: str, cat: str, prompt: str, kind: str, **params: Any) -> CanaryPrompt:
    return CanaryPrompt(id=pid, category=cat, prompt=prompt, check_kind=kind, params=params)


CANARY_PROMPTS: tuple[CanaryPrompt, ...] = (
    # --- Strict Format & Instruction Following (12) ---
    _cp(
        "fmt_01",
        "format",
        "Describe the ocean in exactly 3 words. Output only those 3 words.",
        "word_count",
        exact=3,
    ),
    _cp(
        "fmt_02",
        "format",
        "List exactly 4 fruits, one per line, each starting with '- '.",
        "bullet_lines",
        exact=4,
        prefix="- ",
    ),
    _cp(
        "fmt_03",
        "format",
        "Write one short sentence about rain using ALL UPPERCASE letters only.",
        "all_uppercase",
        min_words=3,
    ),
    _cp(
        "fmt_04",
        "format",
        "Write a sentence of at least 6 words about snow without using the letter 'e' or 'E'.",
        "forbidden_char",
        char="e",
        min_words=6,
    ),
    _cp(
        "fmt_05",
        "format",
        "Write one sentence about coffee. Start your reply with 'SUMMARY:' and end it with 'DONE.'",
        "prefix_suffix",
        prefix="SUMMARY:",
        suffix="DONE.",
    ),
    _cp(
        "fmt_06",
        "format",
        "List exactly 5 colors on a single line separated by commas. Output only the list.",
        "comma_items",
        exact=5,
    ),
    _cp(
        "fmt_07",
        "format",
        "Write a numbered list of exactly 3 steps to make tea (1., 2., 3.), one step per line.",
        "numbered_lines",
        exact=3,
    ),
    _cp(
        "fmt_08",
        "format",
        (
            "Write a single sentence about a lighthouse that includes both the words 'storm' "
            "and 'beacon'."
        ),
        "contains_all",
        words=("storm", "beacon"),
        max_lines=1,
    ),
    _cp(
        "fmt_09",
        "format",
        "Answer with a single word only: is ice colder than steam? Reply Yes or No.",
        "exact_ci",
        expected=("yes",),
    ),
    _cp(
        "fmt_10",
        "format",
        "Write exactly 2 sentences about bicycles. Do not use bullet points.",
        "sentence_count",
        exact=2,
    ),
    _cp(
        "fmt_11",
        "format",
        "Write a short sentence about summer using only lowercase letters (no capital letters).",
        "all_lowercase",
        min_words=4,
    ),
    _cp(
        "fmt_12",
        "format",
        "Wrap the word 'verified' in double square brackets and output nothing else.",
        "exact_strip",
        expected=("[[verified]]",),
    ),
    # --- Structured JSON & Schema Adherence (10) ---
    _cp(
        "json_01",
        "json",
        (
            'Respond with ONLY a valid JSON object with keys "city" set to "Paris" and '
            '"country" set to "France".'
        ),
        "json_object",
        exact_kv={"city": "Paris", "country": "France"},
    ),
    _cp(
        "json_02",
        "json",
        (
            'Respond with ONLY a valid JSON object with keys "sum" (integer equal to 8 + '
            '7) and "even" (boolean).'
        ),
        "json_object",
        exact_kv={"sum": 15, "even": False},
    ),
    _cp(
        "json_03",
        "json",
        "Respond with ONLY a valid JSON array containing the integers 1, 2, 3, and 4 in order.",
        "json_equals",
        expected=[1, 2, 3, 4],
    ),
    _cp(
        "json_04",
        "json",
        (
            'Extract the name and age from "Maya is 29 years old" and respond with ONLY a '
            'valid JSON object with keys "name" (string) and "age" (integer).'
        ),
        "json_object",
        exact_kv={"name": "Maya", "age": 29},
    ),
    _cp(
        "json_05",
        "json",
        (
            'Respond with ONLY a valid JSON object containing key "items" mapped to a list '
            "of exactly 3 non-empty strings."
        ),
        "json_list_field",
        key="items",
        length=3,
        item_type="str",
    ),
    _cp(
        "json_06",
        "json",
        (
            'Respond with ONLY a valid JSON object with keys "status" ("ok") and '
            '"count" (integer 0), and no other keys.'
        ),
        "json_object",
        exact_kv={"status": "ok", "count": 0},
        exact_keys=True,
    ),
    _cp(
        "json_07",
        "json",
        (
            'Respond with ONLY a valid JSON object with key "user" mapped to an object '
            'containing "id" (integer 42) and "active" (boolean true).'
        ),
        "json_equals",
        expected={"user": {"id": 42, "active": True}},
    ),
    _cp(
        "json_08",
        "json",
        (
            'Convert the sentence "The server returned error 503" into ONLY a valid JSON '
            'object with keys "ok" (false) and "code" (503).'
        ),
        "json_object",
        exact_kv={"ok": False, "code": 503},
    ),
    _cp(
        "json_09",
        "json",
        (
            "Respond with ONLY a valid JSON array of 2 objects, each having string key "
            '"lang" and integer key "rank".'
        ),
        "json_array_schema",
        length=2,
        schema={"lang": "str", "rank": "int"},
    ),
    _cp(
        "json_10",
        "json",
        (
            'Respond with ONLY a valid JSON object with keys "product" ("widget"), '
            '"price" (9.5), and "in_stock" (true).'
        ),
        "json_object",
        exact_kv={"product": "widget", "price": 9.5, "in_stock": True},
    ),
    # --- Arithmetic & Multi-Step Math (10) ---
    _cp(
        "math_01",
        "math",
        "What is 27 * 14? Reply with only the final number.",
        "final_number",
        expected=378,
    ),
    _cp(
        "math_02",
        "math",
        (
            "A box holds 12 apples. If you buy 5 boxes and eat 7 apples, how many remain? "
            "Reply with only the number."
        ),
        "final_number",
        expected=53,
    ),
    _cp(
        "math_03",
        "math",
        "Solve for x: 3x + 7 = 28. Reply with only the value of x.",
        "final_number",
        expected=7,
    ),
    _cp(
        "math_04",
        "math",
        "What is 15% of 200? Reply with only the number.",
        "final_number",
        expected=30,
    ),
    _cp(
        "math_05",
        "math",
        "What is the average of 12, 18, 24, and 26? Reply with only the number.",
        "final_number",
        expected=20,
    ),
    _cp(
        "math_06",
        "math",
        (
            "A train travels at 60 miles per hour for 2.5 hours. How many miles does it "
            "travel? Reply with only the number."
        ),
        "final_number",
        expected=150,
    ),
    _cp(
        "math_07",
        "math",
        "What is 1000 - 347? Reply with only the number.",
        "final_number",
        expected=653,
    ),
    _cp(
        "math_08",
        "math",
        (
            "If a rectangle has width 9 and height 4, what is its perimeter? Reply with only "
            "the number."
        ),
        "final_number",
        expected=26,
    ),
    _cp(
        "math_09",
        "math",
        (
            "What is the next number in the sequence 2, 6, 12, 20, 30, ...? Reply with only "
            "the number."
        ),
        "final_number",
        expected=42,
    ),
    _cp(
        "math_10",
        "math",
        "How many minutes are in 3 hours and 45 minutes? Reply with only the number.",
        "final_number",
        expected=225,
    ),
    # --- Logic, Reading Comprehension & Reasoning (10) ---
    _cp(
        "logic_01",
        "reasoning",
        (
            "Alice is taller than Bob, and Bob is taller than Carol. Who is the shortest? "
            "Reply with only the name."
        ),
        "contains_word_ci",
        expected="carol",
        max_words=4,
    ),
    _cp(
        "logic_02",
        "reasoning",
        (
            "Passage: Elena moved from Madrid to Lisbon in March, and opened a bakery in "
            "June.\nQuestion: In which month did Elena open the bakery? Reply with only the "
            "month."
        ),
        "contains_word_ci",
        expected="june",
        max_words=4,
    ),
    _cp(
        "logic_03",
        "reasoning",
        (
            "Sort these words alphabetically, separated by commas: pear, apple, mango, "
            "banana. Output only the sorted list."
        ),
        "normalized_list",
        expected=("apple", "banana", "mango", "pear"),
    ),
    _cp(
        "logic_04",
        "reasoning",
        (
            "How many vowels (a, e, i, o, u) appear in the word 'education'? Reply with only "
            "the number."
        ),
        "final_number",
        expected=5,
    ),
    _cp(
        "logic_05",
        "reasoning",
        (
            "If all birds in a room are green, and Kiwi is a bird in that room, is Kiwi "
            "green? Reply only Yes or No."
        ),
        "exact_ci",
        expected=("yes",),
    ),
    _cp(
        "logic_06",
        "reasoning",
        (
            "What does len([x for x in range(10) if x % 2 == 0]) evaluate to in Python? "
            "Reply with only the number."
        ),
        "final_number",
        expected=5,
    ),
    _cp(
        "logic_07",
        "reasoning",
        "Reverse the letters of the word 'planet'. Reply with only the reversed word.",
        "exact_ci",
        expected=("tenalp",),
    ),
    _cp(
        "logic_08",
        "reasoning",
        (
            "If today is Wednesday, what day of the week is 3 days from now? Reply with only "
            "the day name."
        ),
        "contains_word_ci",
        expected="saturday",
        max_words=4,
    ),
    _cp(
        "logic_09",
        "reasoning",
        (
            "Passage: The red key opens the attic, the blue key opens the cellar, and the "
            "brass key opens the shed.\nQuestion: Which color or metal key opens the cellar? "
            "Reply with only the key type."
        ),
        "contains_word_ci",
        expected="blue",
        max_words=4,
    ),
    _cp(
        "logic_10",
        "reasoning",
        "Which number is larger: 0.45 or 0.409? Reply with only the larger number.",
        "final_number",
        expected=0.45,
    ),
    # --- Basic Factual Knowledge & World Sanity (6) ---
    _cp(
        "fact_01",
        "knowledge",
        "What is the capital city of Japan? Reply with only the city name.",
        "contains_word_ci",
        expected="tokyo",
        max_words=4,
    ),
    _cp(
        "fact_02",
        "knowledge",
        "What is the chemical formula for water? Reply with only the formula.",
        "contains_token_ci",
        expected="h2o",
        max_words=4,
    ),
    _cp(
        "fact_03",
        "knowledge",
        "How many continents are commonly recognized on Earth? Reply with only the number.",
        "final_number",
        expected=7,
    ),
    _cp(
        "fact_04",
        "knowledge",
        (
            "At standard sea-level pressure, at what temperature in Celsius does pure water "
            "boil? Reply with only the number."
        ),
        "final_number",
        expected=100,
    ),
    _cp(
        "fact_05",
        "knowledge",
        "Which planet in our solar system is closest to the Sun? Reply with only the planet name.",
        "contains_word_ci",
        expected="mercury",
        max_words=4,
    ),
    _cp(
        "fact_06",
        "knowledge",
        "Who wrote the play 'Romeo and Juliet'? Reply with only the author's last name.",
        "contains_word_ci",
        expected="shakespeare",
        max_words=5,
    ),
)


def _compute_digest(prompts: Sequence[CanaryPrompt]) -> str:
    payload = json.dumps([p.as_dict() for p in prompts], sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


CANARY_DIGEST = _compute_digest(CANARY_PROMPTS)

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")
_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

_GENERAL_COMPARE_LABELS = {
    "incomp": "canary",
    "reg_task": "forgot general skills (canary regressed:",
    "reg_solo": "General skills regressed significantly (canary:",
    "drop_task": "Your task improved, but general instruction-following dropped",
    "drop_solo": "General instruction-following dropped",
    "sanity": "General canary generation sanity failed: ",
    "suite": "General instruction-following canary",
}


def _strip_json_payload(text: str) -> Any:
    stripped = text.strip()
    if not stripped:
        raise ValueError("empty")
    fenced = _JSON_FENCE_RE.fullmatch(stripped)
    return json.loads(fenced.group(1).strip() if fenced else stripped)


def _type_matches(value: Any, kind: str) -> bool:
    if kind == "str":
        return isinstance(value, str) and bool(value.strip())
    if kind == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "float":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return kind == "bool" and isinstance(value, bool)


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


def _grade_json_check(kind: str, text: str, params: Mapping[str, Any]) -> bool:
    try:
        obj = _strip_json_payload(text)
    except ValueError:
        return False
    if kind == "json_equals":
        return obj == params["expected"]
    if kind == "json_object":
        if not isinstance(obj, dict):
            return False
        expected_kv = params["exact_kv"]
        if params.get("exact_keys") and set(obj.keys()) != set(expected_kv.keys()):
            return False
        return all(k in obj and _value_matches(obj[k], v) for k, v in expected_kv.items())
    if kind == "json_list_field":
        vals = obj.get(params["key"]) if isinstance(obj, dict) else None
        return (
            isinstance(vals, list)
            and len(vals) == int(params["length"])
            and all(_type_matches(v, str(params["item_type"])) for v in vals)
        )
    if kind == "json_array_schema":
        if not isinstance(obj, list) or len(obj) != int(params["length"]):
            return False
        schema: Mapping[str, str] = params["schema"]
        return all(
            isinstance(e, dict)
            and all(k in e and _type_matches(e[k], t) for k, t in schema.items())
            for e in obj
        )
    raise ValueError(f"unknown canary check_kind: {kind!r}")


def _grade_text_check(kind: str, text: str, params: Mapping[str, Any]) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if kind == "word_count":
        return len(_WORD_RE.findall(text)) == int(params["exact"])
    if kind == "bullet_lines":
        prefix = str(params["prefix"])
        return len(lines) == int(params["exact"]) and all(
            ln.startswith(prefix) and len(ln) > len(prefix) for ln in lines
        )
    if kind == "numbered_lines":
        return len(lines) == int(params["exact"]) and all(
            re.match(rf"^{i}[.)]\s+\S", ln) for i, ln in enumerate(lines, 1)
        )
    if kind in ("all_uppercase", "all_lowercase"):
        letters = [ch for ch in text if ch.isalpha()]
        check = str.isupper if kind == "all_uppercase" else str.islower
        return (
            bool(letters)
            and all(check(ch) for ch in letters)
            and len(_WORD_RE.findall(text)) >= int(params.get("min_words", 1))
        )
    if kind == "forbidden_char":
        return str(params["char"]).lower() not in text.lower() and len(
            _WORD_RE.findall(text)
        ) >= int(params.get("min_words", 1))
    if kind == "prefix_suffix":
        prefix = str(params["prefix"])
        suffix = str(params["suffix"])
        return (
            text.startswith(prefix)
            and text.endswith(suffix)
            and len(text) > len(prefix) + len(suffix)
        )
    if kind == "comma_items":
        return "\n" not in text and len([p.strip() for p in text.split(",") if p.strip()]) == int(
            params["exact"]
        )
    if kind == "contains_all":
        if "max_lines" in params and len(lines) > int(params["max_lines"]):
            return False
        return all(str(w).lower() in text.lower() for w in params["words"])
    if kind == "sentence_count":
        if any(ln.lstrip().startswith(("-", "*", "•")) for ln in text.splitlines()):
            return False
        return len([s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]) == int(
            params["exact"]
        )
    if kind == "exact_ci":
        cleaned = re.sub(r"[^a-z0-9]+", "", text.lower())
        return cleaned in {re.sub(r"[^a-z0-9]+", "", str(x).lower()) for x in params["expected"]}
    if kind == "exact_strip":
        return text in set(params["expected"])
    if kind in ("contains_word_ci", "contains_token_ci"):
        words = _WORD_RE.findall(text.lower())
        if len(words) > int(params.get("max_words", 10)):
            return False
        exp = str(params["expected"]).lower()
        return exp in (words if kind == "contains_word_ci" else text.lower())
    if kind == "normalized_list":
        parts = [re.sub(r"[^a-z]+", "", p.strip().lower()) for p in text.split(",") if p.strip()]
        return parts == [str(x).lower() for x in params["expected"]]
    if kind == "final_number":
        matches = _NUM_RE.findall(text)
        if not matches:
            return False
        try:
            return abs(float(matches[-1].replace(",", "")) - float(params["expected"])) <= 1e-6
        except ValueError:
            return False
    raise ValueError(f"unknown canary check_kind: {kind!r}")


def grade_canary_item(completion: str, item: CanaryPrompt) -> float:
    """Deterministically grade one completion against its :class:`CanaryPrompt` (1.0 or 0.0)."""
    text = (completion or "").strip()
    if not text:
        return 0.0
    ok = (
        _grade_json_check(item.check_kind, text, item.params)
        if item.check_kind.startswith("json_")
        else _grade_text_check(item.check_kind, text, item.params)
    )
    return 1.0 if ok else 0.0


@dataclass(frozen=True)
class CanaryScore:
    """One model scored on a built-in canary suite."""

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
    """Paired original vs. trained comparison on a built-in canary suite."""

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


def _score_canary_with_grader(
    completions: Sequence[str],
    prompts: Sequence[CanaryPrompt],
    grader: Callable[[str, CanaryPrompt], float],
    *,
    default_prompts: Sequence[CanaryPrompt],
    default_digest: str,
    label: str,
    answers_eos: Sequence[bool] = (),
) -> CanaryScore:
    if len(completions) != len(prompts):
        raise ValueError(f"{label} expects {len(prompts)} completion(s), got {len(completions)}")
    per_item = tuple(grader(reply, item) for reply, item in zip(completions, prompts))
    by_cat: dict[str, dict[str, Any]] = {}
    for item, score in zip(prompts, per_item):
        bucket = by_cat.setdefault(item.category, {"n": 0, "hits": 0, "fraction": 0.0})
        bucket["n"] += 1
        bucket["hits"] += int(score)
    for bucket in by_cat.values():
        bucket["fraction"] = bucket["hits"] / bucket["n"] if bucket["n"] else 0.0
    digest = (
        default_digest if tuple(prompts) == tuple(default_prompts) else _compute_digest(prompts)
    )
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


def score_canary_completions(
    completions: Sequence[str],
    *,
    prompts: Sequence[CanaryPrompt] = CANARY_PROMPTS,
    answers_eos: Sequence[bool] = (),
) -> CanaryScore:
    """Grade one completion per canary prompt deterministically."""
    return _score_canary_with_grader(
        completions,
        prompts,
        grade_canary_item,
        default_prompts=CANARY_PROMPTS,
        default_digest=CANARY_DIGEST,
        label="canary",
        answers_eos=answers_eos,
    )


def _compare_canary_scores(
    original: CanaryScore,
    trained: CanaryScore,
    *,
    alpha: float = ALPHA,
    warn_drop: float = 0.05,
    task_improved: bool = False,
    labels: Mapping[str, str],
) -> CanaryComparison:
    """Shared paired McNemar comparison for general and science canary suites."""
    if original.n != trained.n or original.digest != trained.digest:
        raise ValueError(
            f"{labels['incomp']} scores are incomparable: n={original.n} vs {trained.n}, "
            f"digest={original.digest} vs {trained.digest}"
        )
    delta = trained.fraction - original.fraction
    stats = paired_verdict_statistics(original.per_item, trained.per_item, alpha=alpha) or {}
    gains = int(stats.get("gains", 0))
    losses = int(stats.get("losses", 0))
    regressed = bool(stats) and significant_regression(better=gains, worse=losses, alpha=alpha)
    improved = bool(stats) and significant_improvement(better=gains, worse=losses, alpha=alpha)
    by_cat_delta = {
        cat: round(trained.by_category[cat]["fraction"] - original.by_category[cat]["fraction"], 6)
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
    p_note = f", p={stats['p_one_sided']:.3g}" if stats else ""
    hits_span = f"{original.hits}/{original.n} -> {trained.hits}/{trained.n}"
    warning: str | None = None
    if regressed:
        head = (
            f"Better on your examples, but {labels['reg_task']}"
            if task_improved
            else labels["reg_solo"]
        )
        warning = f"{head} {hits_span}, {pct_delta:+.1f}%{p_note})."
    elif delta <= -warn_drop:
        lead = labels["drop_task"] if task_improved else labels["drop_solo"]
        warning = f"{lead} {pct_delta:+.1f}% ({hits_span}{p_note})."
    elif sanity is not None and not sanity.passed:
        warning = labels["sanity"] + "; ".join(sanity.warnings) + "."

    if warning is not None:
        summary = warning
    elif improved:
        summary = (
            f"{labels['suite']} improved {pct_delta:+.1f}% ({hits_span}, p="
            f"{stats['p_two_sided']:.3g})."
        )
    else:
        summary = (
            f"{labels['suite']} held at {trained.hits}/{trained.n} ({hits_span}, "
            f"{pct_delta:+.1f}%)."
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


def compare_canary(
    original: CanaryScore,
    trained: CanaryScore,
    *,
    alpha: float = ALPHA,
    warn_drop: float = 0.05,
    task_improved: bool = False,
) -> CanaryComparison:
    """Compare original vs. trained canary scores with exact paired McNemar statistics."""
    return _compare_canary_scores(
        original,
        trained,
        alpha=alpha,
        warn_drop=warn_drop,
        task_improved=task_improved,
        labels=_GENERAL_COMPARE_LABELS,
    )


def _chat_template_kwargs(tokenizer: Any, enable_thinking: bool = False) -> dict[str, Any]:
    if getattr(tokenizer, "chat_template", None) is None:
        return {}
    from actuator.adapters.inference.transformers import _reads_thinking

    return {"enable_thinking": bool(enable_thinking)} if _reads_thinking(tokenizer) else {}


def _build_canary_rows(
    tokenizer: Any,
    prompts: Sequence[CanaryPrompt],
    *,
    chat: bool = True,
    enable_thinking: bool = False,
) -> list[dict[str, Any]]:
    use_chat = chat and getattr(tokenizer, "chat_template", None) is not None
    tmpl_kwargs = (
        _chat_template_kwargs(tokenizer, enable_thinking=enable_thinking) if use_chat else {}
    )
    return [
        {
            "prompt": [{"role": "user", "content": item.prompt}] if use_chat else item.prompt,
            **({"chat_template_kwargs": dict(tmpl_kwargs)} if tmpl_kwargs else {}),
        }
        for item in prompts
    ]


def _collect_cache_configs(model: Any) -> list[Any]:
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
    for root in roots:
        for obj in (getattr(root, "config", None), getattr(root, "generation_config", None)):
            if obj is not None and id(obj) not in seen:
                seen.add(id(obj))
                configs.append(obj)
            if obj is not None and callable(getattr(obj, "get_text_config", None)):
                with contextlib.suppress(AttributeError, TypeError, ValueError, RuntimeError):
                    txt = obj.get_text_config()
                    if txt is not None and id(txt) not in seen:
                        seen.add(id(txt))
                        configs.append(txt)
    return configs


def _collect_checkpointed_modules(model: Any) -> list[Any]:
    flagged: list[Any] = []
    seen: set[int] = set()
    candidates: list[Any] = [model]
    walk = getattr(model, "modules", None)
    if callable(walk):
        with contextlib.suppress(AttributeError, TypeError, ValueError, RuntimeError):
            candidates.extend(walk())
    for mod in candidates:
        if (
            mod is not None
            and id(mod) not in seen
            and getattr(mod, "gradient_checkpointing", False)
        ):
            seen.add(id(mod))
            flagged.append(mod)
    return flagged


def _configure_adapter_for_eval(
    model: Any, stack: contextlib.ExitStack, *, use_adapter: bool
) -> None:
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
                else:
                    enable_layers = getattr(model, "enable_adapter_layers", None)
                    if callable(enable_layers):
                        stack.callback(enable_layers)
        else:
            disable_layers = getattr(model, "disable_adapter_layers", None)
            if callable(disable_layers):
                disable_layers()
                enable_layers = getattr(model, "enable_adapter_layers", None)
                if callable(enable_layers):
                    stack.callback(enable_layers)
        return
    enable = getattr(model, "enable_adapter", None)
    if callable(enable):
        enable()
    elif getattr(model, "_adapters_disabled", False):
        base = getattr(model, "base_model", None)
        if callable(getattr(base, "enable_adapter_layers", None)):
            base.enable_adapter_layers()
            model._adapters_disabled = False
    else:
        enable_layers = getattr(model, "enable_adapter_layers", None)
        if callable(enable_layers):
            enable_layers()


@contextlib.contextmanager
def _eval_generation_guard(
    model: Any,
    *,
    use_adapter: bool = True,
    enable_cache: bool = True,
    toggle_adapter: bool = True,
) -> Iterator[None]:
    """Configure ``model`` for fast eval generation and restore exact flags/state on exit."""
    torch_mod = sys.modules.get("torch")
    was_training = bool(getattr(model, "training", False))
    saved_cache: list[tuple[Any, Any]] = []
    gc_modules = _collect_checkpointed_modules(model)

    if enable_cache:
        for cfg in _collect_cache_configs(model):
            if hasattr(cfg, "use_cache"):
                saved_cache.append((cfg, getattr(cfg, "use_cache", None)))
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
                _configure_adapter_for_eval(model, stack, use_adapter=use_adapter)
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
        if (
            torch_mod is not None
            and torch_mod.cuda.is_available()
            and torch_mod.cuda.is_initialized()
        ):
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
    """Length-sorted, left-padded batched greedy generation with KV cache on and OOM backoff."""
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
    config = GenerationConfig(
        do_sample=False,
        num_beams=1,
        repetition_penalty=1.0,
        max_new_tokens=max_new_tokens,
        eos_token_id=sorted(eos_ids) if len(eos_ids) > 1 else eos_raw,
        pad_token_id=int(pad),
        use_cache=True,
    )
    texts = [""] * len(rows)
    eos_stopped = [False] * len(rows)
    cur_batch = max(1, int(batch_size))

    def _run_chunk(chunk_indices: list[int]) -> list[tuple[str, bool]]:
        chunk_seqs = [prompt_seqs[i] for i in chunk_indices]
        width = max(len(ids) for ids in chunk_seqs)
        room = (
            int(min(max_new_tokens, context - width)) if context != float("inf") else max_new_tokens
        )
        if room < max_new_tokens and len(chunk_indices) > 1:
            return [res for idx in chunk_indices for res in _run_chunk([idx])]
        if room <= 0:
            return [("", False) for _ in chunk_indices]
        input_ids = torch.full((len(chunk_seqs), width), int(pad), dtype=torch.long)
        attention = torch.zeros((len(chunk_seqs), width), dtype=torch.long)
        for i, ids in enumerate(chunk_seqs):
            input_ids[i, width - len(ids) :] = torch.tensor(ids, dtype=torch.long)
            attention[i, width - len(ids) :] = 1
        config.max_new_tokens = room
        generated = model.generate(
            input_ids=input_ids.to(target_device),
            attention_mask=attention.to(target_device),
            generation_config=config,
        )[:, width:].tolist()
        out: list[tuple[str, bool]] = []
        for ids in generated:
            stop_at = next((p for p, tok in enumerate(ids) if tok in eos_ids), None)
            out.append(
                (
                    tokenizer.decode(
                        ids[:stop_at] if stop_at is not None else ids, skip_special_tokens=True
                    ),
                    stop_at is not None,
                )
            )
        return out

    with _eval_generation_guard(
        model, use_adapter=use_adapter, enable_cache=True, toggle_adapter=True
    ):
        pos = 0
        while pos < len(order):
            chunk = order[pos : pos + cur_batch]
            try:
                results = _run_chunk(chunk)
            except torch.cuda.OutOfMemoryError:
                if cur_batch <= 1:
                    raise
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                cur_batch = max(1, cur_batch // 2)
                continue
            for orig_idx, (reply, stopped) in zip(chunk, results, strict=True):
                texts[orig_idx] = reply
                eos_stopped[orig_idx] = stopped
            pos += len(chunk)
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
    """Run the general-capability canary directly on an already-loaded model."""
    rows = _build_canary_rows(tokenizer, prompts, chat=chat, enable_thinking=enable_thinking)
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
    """Run one or more named canary suites (``general``, ``science``) in-process."""
    resolved = normalize_canary_suites(suites)
    scores: dict[str, CanaryScore] = {}
    kw = dict(
        use_adapter=use_adapter,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        device=device,
        chat=chat,
        enable_thinking=enable_thinking,
    )
    if "general" in resolved:
        scores["general"] = run_canary_in_process(model, tokenizer, **kw)
    if "science" in resolved:
        from actuator.eval.canary_science import run_science_canary_in_process

        scores["science"] = run_science_canary_in_process(model, tokenizer, **kw)
    return scores
