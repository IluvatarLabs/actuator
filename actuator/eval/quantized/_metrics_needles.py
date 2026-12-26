"""Long-context recall: hide a passkey in archive notes of a set length and ask for it back."""

from __future__ import annotations

import math
import random
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.eval.packs._loader import load_eval_pack
from actuator.eval.quantized._sessions import Reply, positive
from actuator.text.thinking import strip_thinking

MIN_LONG_CONTEXT_LENGTH = 512
MAX_LONG_CONTEXT_LENGTH = 262144
DEFAULT_LONG_CONTEXT_LENGTHS = (4096, 8192, 16384, 32768)
DEFAULT_NEEDLES_PER_LENGTH = 3
_NEEDLE_MAX_TOKENS = 64
_CHARS_PER_TOKEN = 3.8
_FILLER_PARAGRAPHS: tuple[str, ...] = tuple(load_eval_pack("needle_filler"))
_SPEEDS = ("prompt_tok_s", "gen_tok_s", "end_to_end_tok_s")
TextCounter = Callable[[str], int]
MessageCounter = Callable[[Sequence[Mapping[str, Any]]], int]


@dataclass(frozen=True)
class NeedleCase:
    context_length: int
    needle_index: int
    passkey: str
    messages: tuple[dict[str, str], ...]
    actual_prompt_tokens: int | None = None

    @property
    def prompt(self) -> str:
        return self.messages[-1]["content"]


def _whole(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def resolve_long_context_lengths(
    lengths: Sequence[int] | None = None, *, max_context: int | None = None
) -> tuple[int, ...]:
    if max_context is not None and not _whole(max_context):
        raise ActuatorRefusal(f"context must be a positive integer, got {max_context!r}.")
    if lengths is None:
        return (
            tuple(n for n in DEFAULT_LONG_CONTEXT_LENGTHS if n <= (max_context or n))
            or DEFAULT_LONG_CONTEXT_LENGTHS
        )
    for n in lengths:
        if not _whole(n) or not MIN_LONG_CONTEXT_LENGTH <= n <= MAX_LONG_CONTEXT_LENGTH:
            raise ActuatorRefusal(
                f"long-context length {n!r} must be an integer in "
                f"[{MIN_LONG_CONTEXT_LENGTH}, {MAX_LONG_CONTEXT_LENGTH}]."
            )
    ordered = tuple(sorted(set(lengths)))
    if not ordered:
        raise ActuatorRefusal("Pass at least one positive length for --long-context-lengths.")
    if ordered[-1] > max(DEFAULT_LONG_CONTEXT_LENGTHS[-1], max_context or 0):
        raise ActuatorRefusal(
            f"Requested long-context length {ordered[-1]:,} exceeds --context {max_context}.",
            code="compat_conflict",
            facts={"requested_length": ordered[-1], "context": max_context},
        )
    return ordered


def _ask(notes: Sequence[str]) -> tuple[dict[str, str], ...]:
    haystack = "\n".join(notes)
    return (
        {
            "role": "user",
            "content": (
                "Read the following archive notes carefully and answer the single question at the "
                f"end.\n\n{haystack}\n\nQuestion: What is the 7-digit archive passkey mentioned in "
                "the notes above? Reply with only the 7-digit number."
            ),
        },
    )


def _note(number: int, index: int) -> str:
    other = _FILLER_PARAGRAPHS[(index + 5) % len(_FILLER_PARAGRAPHS)]
    return f"[Note {number:05d}] {_FILLER_PARAGRAPHS[index]} {other}"


def _safe_count(fn: Callable[[Any], int] | None, value: Any) -> int | None:
    if fn is None:
        return None
    try:
        return fn(value) or None
    except (ActuatorRefusal, OSError, ValueError, TypeError, RuntimeError):
        return None


def generate_needle_cases(
    context_lengths: Sequence[int] | None = None,
    *,
    needles_per_length: int = DEFAULT_NEEDLES_PER_LENGTH,
    depths: Sequence[float] | None = None,
    seed: int = 1337,
    token_counter: TextCounter | None = None,
    message_token_counter: MessageCounter | None = None,
    max_context: int | None = None,
) -> list[NeedleCase]:
    lengths = resolve_long_context_lengths(context_lengths, max_context=max_context)
    n_needles = int(needles_per_length)
    if n_needles <= 0:
        raise ActuatorRefusal(f"needles_per_length must be positive, got {needles_per_length!r}.")
    places = (
        depths
        if depths is not None
        else (
            [0.5]
            if n_needles == 1
            else [round(0.15 + i * 0.70 / (n_needles - 1), 4) for i in range(n_needles)]
        )
    )

    def measure(msgs: Sequence[Mapping[str, str]]) -> int | None:
        if message_token_counter:
            return _safe_count(message_token_counter, msgs)
        return _safe_count(token_counter, msgs[-1]["content"])

    empty = _ask(["Archive record notice: the 7-digit archive passkey is 4829103."])
    counted = measure(empty)
    frame = counted or max(32, round(len(empty[0]["content"]) / _CHARS_PER_TOKEN))
    notes = [_note(i + 1, i) for i in range(len(_FILLER_PARAGRAPHS))]
    measured = [_safe_count(token_counter, note) for note in notes]
    sizes = [
        max(16, n)
        for n in (measured if all(measured) else [round(len(x) / _CHARS_PER_TOKEN) for x in notes])
    ]
    avg_size = sum(sizes) / len(sizes)
    spare = 96 if counted is None else (4 if message_token_counter else 24)
    used: set[str] = set()
    cases: list[NeedleCase] = []
    for length in lengths:
        target = max(256, length - _NEEDLE_MAX_TOKENS - spare)
        for number, depth in enumerate(places):
            rng = random.Random(int(seed) ^ (length * 1009) ^ ((number + 1) * 9176))
            passkey = str(rng.randint(1_000_000, 9_999_999))
            while passkey in used:
                passkey = str(rng.randint(1_000_000, 9_999_999))
            used.add(passkey)
            pile: list[str] = []
            filled = 0
            while filled < max(128, target - frame):
                idx = rng.randrange(len(notes))
                pile.append(_note(len(pile) + 1, idx))
                filled += sizes[idx] + 1
            needle = f"Archive record notice: the 7-digit archive passkey is {passkey}."
            actual: int | None = None
            for _ in range(10):
                place = round(depth * len(pile))
                messages = _ask([*pile[:place], needle, *pile[place:]])
                actual = measure(messages)
                if actual is None or target - 16 <= actual <= target:
                    break
                if actual > target:
                    drop = math.ceil(
                        (actual - target) * len(messages[0]["content"].split()) / actual
                    )
                    while len(pile) > 1 and drop >= len(pile[-1].split()):
                        drop -= len(pile.pop().split())
                    words = pile[-1].split()
                    pile[-1] = " ".join(words[: max(1, len(words) - drop)])
                else:
                    pile.extend(
                        _note(len(pile) + j + 1, rng.randrange(len(notes)))
                        for j in range(math.ceil((target - actual) / avg_size))
                    )
            cases.append(NeedleCase(length, number, passkey, messages, actual))
    return cases


def grade_passkey_reply(reply: str, passkey: str) -> bool:
    said = strip_thinking(str(reply or ""))
    return bool(passkey and re.search(rf"(?<!\d){re.escape(str(passkey))}(?!\d)", said))


def summarize_recall(
    cases: Sequence[NeedleCase], replies: Sequence[Reply], reference: Sequence[Reply] | None
) -> dict[str, Any]:
    ours = [grade_passkey_reply(r.text, c.passkey) for c, r in zip(cases, replies, strict=True)]
    theirs = (
        None
        if reference is None
        else [grade_passkey_reply(r.text, c.passkey) for c, r in zip(cases, reference, strict=True)]
    )
    rows = []
    for length in sorted({c.context_length for c in cases}):
        at = [i for i, c in enumerate(cases) if c.context_length == length]
        counts = [replies[i].prompt_tokens for i in at]
        if not all(counts):
            counts = [cases[i].actual_prompt_tokens for i in at]
        measured = all(counts)
        passed = sum(ours[i] for i in at)
        speeds: dict[str, float | None] = {}
        for k in _SPEEDS:
            vals = [v for v in (positive(getattr(replies[i], k)) for i in at) if v is not None]
            speeds[k] = round(math.fsum(vals) / len(vals), 3) if vals else None
        row: dict[str, Any] = {
            "context": length,
            "actual_prompt_tokens": round(sum(counts) / len(at)) if measured else None,
            "tokens_measured": measured,
            "passed": passed,
            "total": len(at),
            "recall": round(passed / len(at), 6),
            **speeds,
            **({"estimated_tokens": True} if not measured else {}),
        }
        if theirs is not None:
            ref_p = sum(theirs[i] for i in at)
            row |= {"reference_passed": ref_p, "reference_recall": round(ref_p / len(at), 6)}
        rows.append(row)
    summary: dict[str, Any] = {
        "lengths": rows,
        "overall_recall": round(sum(ours) / len(cases), 6),
        "overall_passed": sum(ours),
        "overall_total": len(cases),
    }
    if theirs is not None:
        summary |= {
            "reference_overall_recall": round(sum(theirs) / len(cases), 6),
            "reference_overall_passed": sum(theirs),
        }
    return summary


def recall_problems(recall: Any, *, required: bool) -> tuple[list[str], list[str]]:
    if not recall:
        msg = "long-context recall was requested but produced no long_context_recall output"
        return [], ([msg] if required else [])
    passed = recall["overall_passed"]
    total = recall["overall_total"]
    rate = recall["overall_recall"]
    reference = recall.get("reference_overall_recall")
    if not total:
        return [], ["long-context recall evaluated 0 needles (unjudged)"]
    if reference is None:
        if not passed:
            return [f"long-context recall failed completely (0/{total})"], []
        return [], [
            f"long-context recall ({passed}/{total}, {rate:.3f}) has no paired reference (unjudged)"
        ]
    sides = [("overall recall", reference, rate)] + [
        (f"recall at {r['context']}", r["reference_recall"], r["recall"]) for r in recall["lengths"]
    ]
    return [
        f"long-context {w} regressed ({b:.3f} -> {a:.3f})" for w, b, a in sides if a < b - 1e-9
    ], []
