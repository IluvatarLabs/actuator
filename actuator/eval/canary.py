"""The general-skills canary: 48 built-in prompts with rule-checked answers that show whether
training cost the model abilities it had before."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from actuator.eval.packs._loader import load_eval_pack
from actuator.eval.sanity import check_generation_sanity
from actuator.eval.spec import AuditDocument, _sha256_json, normalize_canary_suites
from actuator.eval.stats import paired_axis
from actuator.text.thinking import split_thinking

_WARN_DROP = 0.05
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")
_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.I)


@dataclass(frozen=True)
class CanaryPrompt:
    id: str
    category: str
    prompt: str
    check_kind: str
    params: Mapping[str, Any] = field(default_factory=dict, hash=False)


@dataclass(frozen=True)
class CanaryScore:
    n: int
    hits: int
    scored: int
    per_item: tuple[float | None, ...]
    by_category: Mapping[str, dict[str, Any]]
    answers: tuple[str, ...]
    answers_eos: tuple[bool, ...]
    digest: str

    @property
    def fraction(self) -> float:
        denom = sum(v is not None for v in self.per_item) if self.per_item else self.n
        return self.hits / denom if denom else 0.0

    def as_dict(self) -> dict[str, Any]:
        doc = asdict(self)
        del doc["answers"], doc["answers_eos"]
        return {**doc, "per_item": list(self.per_item), "fraction": self.fraction}


@dataclass(frozen=True)
class CanarySuite:
    """A fixed set of prompts, the rule that checks each answer, and the words for its verdict."""

    pack: str
    grade: Callable[[str, CanaryPrompt], float | None]
    title: str
    regressed: str
    regressed_task: str
    dropped: str
    sanity: str
    prompts: tuple[CanaryPrompt, ...] = field(init=False)
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        rows = load_eval_pack(self.pack)
        object.__setattr__(self, "prompts", tuple(CanaryPrompt(**row) for row in rows))
        object.__setattr__(self, "digest", _sha256_json(rows))

    def score(self, completions: Sequence[str], answers_eos: Sequence[bool] = ()) -> CanaryScore:
        if len(completions) != len(self.prompts):
            raise ValueError(
                f"{self.pack} expects {len(self.prompts)} completion(s), got {len(completions)}"
            )
        grades = [self.grade(text, item) for text, item in zip(completions, self.prompts)]
        by_category: dict[str, dict[str, Any]] = {}
        for item, got in zip(self.prompts, grades):
            row = by_category.setdefault(item.category, {"n": 0, "hits": 0, "fraction": 0.0})
            if got is not None:
                row["n"] += 1
                row["hits"] += int(got)
                row["fraction"] = row["hits"] / row["n"]
        return CanaryScore(
            n=len(grades),
            hits=int(sum(g for g in grades if g is not None)),
            scored=sum(
                g is not None and bool((text or "").strip()) for g, text in zip(grades, completions)
            ),
            per_item=tuple(grades),
            by_category=by_category,
            answers=tuple(completions),
            answers_eos=tuple(answers_eos),
            digest=self.digest,
        )

    def run(
        self,
        model: Any,
        tokenizer: Any,
        *,
        use_adapter: bool = True,
        batch_size: int = 16,
        device: str | None = None,
        **generation: Any,
    ) -> CanaryScore:
        """Ask a loaded model every prompt, with its adapter on or off."""
        from actuator.adapters.trl.model_pair import ModelPair

        prompts = [item.prompt for item in self.prompts]
        pair = ModelPair(model, tokenizer, device=device)
        replies = pair.generate(prompts, trained=use_adapter, batch_size=batch_size, **generation)
        return self.score(*replies)

    def compare(
        self, original: CanaryScore, trained: CanaryScore, *, task_improved: bool = False
    ) -> AuditDocument:
        if original.digest != trained.digest:
            raise ValueError(f"{self.pack} scores incomparable: they answer different prompts")
        axis = paired_axis(original.per_item, trained.per_item)
        orig_completed = [int(v is not None) for v in original.per_item]
        tr_completed = [int(v is not None) for v in trained.per_item]
        completion_axis = paired_axis(orig_completed, tr_completed)
        unscored_orig = original.n - sum(orig_completed)
        unscored_trained = trained.n - sum(tr_completed)
        thinking_collapse = completion_axis.significant_regression or (
            axis.n_paired == 0 and sum(orig_completed) > 0
        )
        delta = axis.delta if axis.delta is not None else 0.0
        sanity = check_generation_sanity(
            original.answers,
            trained.answers,
            eos_base=original.answers_eos or None,
            eos_trained=trained.answers_eos or None,
        )
        change = f"{100.0 * delta:+.1f}%"
        p = f"p={axis.p_regression:.3g}"
        unscored = original.n - axis.n_paired
        hits = (
            f"{axis.base_hits}/{axis.n_paired} -> {axis.trained_hits}/{axis.n_paired} "
            f"({unscored} unscored)"
            if unscored and axis.n_paired
            else f"{original.hits}/{original.n} -> {trained.hits}/{trained.n}"
        )
        warning = None
        if axis.significant_regression:
            lead = self.regressed
            if task_improved:
                lead = f"Better on your examples, but {self.regressed_task}"
            warning = f"{lead} {hits}, {change}, {p})."
        elif thinking_collapse:
            warning = (
                f"{self.title} collapsed into unclosed thinking "
                f"({unscored_trained}/{trained.n} cut off mid-thought vs "
                f"{unscored_orig}/{original.n} original, p={completion_axis.p_regression:.3g})."
            )
        elif axis.n_paired == 0:
            warning = (
                f"{self.title}: 0/{original.n} paired answers could be scored "
                "(cut off mid-thinking)."
            )
        elif delta <= -_WARN_DROP:
            lead = self.dropped
            if task_improved:
                lead = f"Your task improved, but {lead[0].lower()}{lead[1:]}"
            warning = f"{lead} {change} ({hits}, {p})."
        elif not sanity.passed:
            warning = f"{self.sanity} generation sanity failed: {'; '.join(sanity.warnings)}."
        summary = f"{self.title} held at {trained.hits}/{trained.n} ({hits}, {change})."
        if axis.significant_improvement and not thinking_collapse:
            summary = f"{self.title} improved {change} ({hits}, p={axis.p_two_sided:.3g})."
        axis_doc = axis.as_dict()
        kept_stats = ("gains", "losses", "discordant", "p_two_sided", "delta_ci", "alpha")
        stats = (
            {**{name: axis_doc[name] for name in kept_stats}, "p_one_sided": axis.p_regression}
            if axis.n_paired > 0
            else None
        )
        return AuditDocument(
            {
                "original": original.as_dict(),
                "trained": trained.as_dict(),
                "delta": delta,
                "n_paired": axis.n_paired,
                "unscored_original": unscored_orig,
                "unscored_trained": unscored_trained,
                "by_category_delta": {
                    name: round(trained.by_category[name]["fraction"] - row["fraction"], 6)
                    for name, row in original.by_category.items()
                },
                "statistics": stats,
                "regressed": axis.significant_regression,
                "significant_regression": axis.significant_regression,
                "thinking_collapse": thinking_collapse,
                "generation_warning": thinking_collapse or not sanity.passed,
                "improved": axis.significant_improvement and not thinking_collapse,
                "warning": warning,
                "summary": warning or summary,
                "generation_sanity": sanity.as_dict(),
            }
        )


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _bare(text: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())


def _is_type(value: Any, kind: str) -> bool:
    if kind == "str":
        return isinstance(value, str) and bool(value.strip())
    if kind == "bool" or isinstance(value, bool):
        return kind == "bool" and isinstance(value, bool)
    return isinstance(value, int if kind == "int" else (int, float))


def _same(value: Any, expected: Any) -> bool:
    if isinstance(value, str):
        value = value.strip()
    if isinstance(expected, float) and _is_type(value, "number"):
        return abs(value - expected) <= 1e-6
    return type(value) is type(expected) and value == expected


def _bullets(text: str, p: Mapping[str, Any]) -> bool:
    prefix = p["prefix"]
    lines = _lines(text)
    return len(lines) == p["exact"] and all(
        line.startswith(prefix) and len(line) > len(prefix) for line in lines
    )


def _numbered(text: str, p: Mapping[str, Any]) -> bool:
    lines = _lines(text)
    return len(lines) == p["exact"] and all(
        re.match(rf"^{number}[.)]\s+\S", line) for number, line in enumerate(lines, 1)
    )


def _sentences(text: str, p: Mapping[str, Any]) -> bool:
    if any(line.startswith(("-", "*", "•")) for line in _lines(text)):
        return False
    return sum(bool(part.strip()) for part in re.split(r"[.!?]+", text)) == p["exact"]


def _wrapped(text: str, p: Mapping[str, Any]) -> bool:
    ends = p["prefix"], p["suffix"]
    return text.startswith(ends[0]) and text.endswith(ends[1]) and len(text) > len("".join(ends))


def _final_number(text: str, p: Mapping[str, Any]) -> bool:
    found = _NUM_RE.findall(text)
    return bool(found) and abs(float(found[-1].replace(",", "")) - p["expected"]) <= 1e-6


def _items(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def _json_object(doc: Any, p: Mapping[str, Any]) -> bool:
    expected = p["exact_kv"]
    if not isinstance(doc, dict) or (p.get("exact_keys") and set(doc) != set(expected)):
        return False
    return all(key in doc and _same(doc[key], value) for key, value in expected.items())


def _json_list_field(doc: Any, p: Mapping[str, Any]) -> bool:
    values = doc.get(p["key"]) if isinstance(doc, dict) else None
    return (
        isinstance(values, list)
        and len(values) == p["length"]
        and all(_is_type(value, p["item_type"]) for value in values)
    )


def _json_array_schema(doc: Any, p: Mapping[str, Any]) -> bool:
    return (
        isinstance(doc, list)
        and len(doc) == p["length"]
        and all(
            isinstance(row, dict)
            and all(key in row and _is_type(row[key], kind) for key, kind in p["schema"].items())
            for row in doc
        )
    )


_TEXT_CHECKS: dict[str, Callable[[str, Mapping[str, Any]], bool]] = {
    "word_count": lambda text, p: len(_words(text)) == p["exact"],
    "bullet_lines": _bullets,
    "numbered_lines": _numbered,
    "all_uppercase": lambda text, p: text.isupper() and len(_words(text)) >= p["min_words"],
    "all_lowercase": lambda text, p: text.islower() and len(_words(text)) >= p["min_words"],
    "forbidden_char": lambda text, p: (
        p["char"] not in text.lower() and len(_words(text)) >= p["min_words"]
    ),
    "prefix_suffix": _wrapped,
    "comma_items": lambda text, p: "\n" not in text and len(_items(text)) == p["exact"],
    "contains_all": lambda text, p: (
        len(_lines(text)) <= p["max_lines"] and all(word in text.lower() for word in p["words"])
    ),
    "sentence_count": _sentences,
    "exact_ci": lambda text, p: _bare(text) in map(_bare, p["expected"]),
    "exact_strip": lambda text, p: text in p["expected"],
    "contains_word_ci": lambda text, p: (
        len(_words(text)) <= p["max_words"] and p["expected"] in _words(text.lower())
    ),
    "contains_token_ci": lambda text, p: (
        len(_words(text)) <= p["max_words"] and p["expected"] in text.lower()
    ),
    "normalized_list": lambda text, p: (
        [re.sub(r"[^a-z]+", "", item.lower()) for item in _items(text)] == list(p["expected"])
    ),
    "final_number": _final_number,
}
_JSON_CHECKS: dict[str, Callable[[Any, Mapping[str, Any]], bool]] = {
    "json_equals": lambda doc, p: doc == p["expected"],
    "json_object": _json_object,
    "json_list_field": _json_list_field,
    "json_array_schema": _json_array_schema,
}


def grade_canary_item(completion: str, item: CanaryPrompt) -> float | None:
    _, text, unclosed = split_thinking(completion or "")
    if unclosed and not text:
        return None
    if not text:
        return 0.0
    if item.check_kind in _TEXT_CHECKS:
        return float(_TEXT_CHECKS[item.check_kind](text, item.params))
    fenced = _JSON_FENCE_RE.fullmatch(text)
    try:
        doc = json.loads(fenced[1] if fenced else text)
    except ValueError:
        return 0.0
    return float(_JSON_CHECKS[item.check_kind](doc, item.params))


GENERAL = CanarySuite(
    "canary",
    grade_canary_item,
    title="General instruction-following canary",
    regressed="General skills regressed significantly (canary:",
    regressed_task="forgot general skills (canary regressed:",
    dropped="General instruction-following dropped",
    sanity="General canary",
)
CANARY_PROMPTS = GENERAL.prompts
score_canary_completions = GENERAL.score
run_canary_in_process = GENERAL.run
compare_canary = GENERAL.compare


def run_canary_suites_in_process(
    model: Any, tokenizer: Any, suites: bool | str | Sequence[str], **options: Any
) -> dict[str, CanaryScore]:
    """Every named suite's score; ``options`` are those of :meth:`CanarySuite.run`."""
    from actuator.eval.canary_science import SCIENCE

    known = {"general": GENERAL, "science": SCIENCE}
    return {
        name: known[name].run(model, tokenizer, **options)
        for name in normalize_canary_suites(suites)
    }
