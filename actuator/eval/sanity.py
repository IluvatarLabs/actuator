"""Generation sanity checks: catch infinite loops, broken EOS, and token collapse.

Teacher-forced negative log-likelihood can improve even while greedy decoding
breaks completely (for example, failing to emit EOS and looping for 1,024 tokens
on a repeated phrase, emitting empty strings, or collapsing into replacement
characters). This stdlib-only module inspects paired original vs. trained greedy
completions and produces a structured :class:`GenerationSanity` verdict that the
ship-gate consults before certifying any model.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "GenerationSanity",
    "check_generation_sanity",
    "detect_garbage",
    "detect_repetition_loop",
    "inspect_reply",
]

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

#: Minimum non-whitespace character repeats (excluding markdown divider chars) that signal collapse.
_CHAR_RUN_RE = re.compile(r"([^\s\-=_*#`~])\1{31,}")


@dataclass(frozen=True)
class GenerationSanity:
    """Structured generation sanity report over paired greedy completions."""

    n_examples: int
    eos_rate_base: float | None
    eos_rate_trained: float | None
    loop_count_trained: int
    empty_count_trained: int
    passed: bool
    warnings: list[str] = field(default_factory=list, hash=False)
    loop_count_base: int = 0
    empty_count_base: int = 0
    garbage_count_base: int = 0
    garbage_count_trained: int = 0
    per_example: tuple[dict[str, Any], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_examples": self.n_examples,
            "eos_rate_base": self.eos_rate_base,
            "eos_rate_trained": self.eos_rate_trained,
            "loop_count_base": self.loop_count_base,
            "loop_count_trained": self.loop_count_trained,
            "empty_count_base": self.empty_count_base,
            "empty_count_trained": self.empty_count_trained,
            "garbage_count_base": self.garbage_count_base,
            "garbage_count_trained": self.garbage_count_trained,
            "passed": self.passed,
            "warnings": list(self.warnings),
            "per_example": [dict(item) for item in self.per_example],
        }


def _max_consecutive_ngram_run(tokens: Sequence[str], n: int) -> int:
    """Longest consecutive non-overlapping repetition count of any n-gram."""
    length = len(tokens)
    if length < n * 2:
        return 1
    best = 1
    for offset in range(n):
        run = 1
        prev: tuple[str, ...] | None = None
        for idx in range(offset, length - n + 1, n):
            gram = tuple(tokens[idx : idx + n])
            if gram == prev:
                run += 1
                if run > best:
                    best = run
            else:
                prev = gram
                run = 1
    return best


def _has_trailing_cycle(text: str) -> str | None:
    """Detect a repeating substring cycle at the tail of a completion."""
    tail = text.strip()[-480:]
    length = len(tail)
    if length < 32:
        return None
    # Check candidate cycle periods from short stutters up to multi-word phrases.
    max_period = min(160, length // 3)
    for period in range(3, max_period + 1):
        unit = tail[-period:]
        if not unit.strip():
            continue
        repeats = 1
        pos = length - 2 * period
        while pos >= 0 and tail[pos : pos + period] == unit:
            repeats += 1
            pos -= period
        threshold = 5 if period < 12 else 3
        if repeats >= threshold and repeats * period >= 36:
            snippet = " ".join(unit.split())[:48]
            return f"trailing {period}-char phrase repeated {repeats}x consecutively ({snippet!r})"
    return None


def detect_repetition_loop(text: str) -> tuple[bool, str | None]:
    """Detect degenerate repetition loops (1/2/4/8-gram loops and character floods).

    Designed for high precision on real code, JSON, and lists while reliably
    catching infinite decoding loops (including multi-hundred-token repeats).
    """
    stripped = (text or "").strip()
    if not stripped:
        return False, None

    char_run = _CHAR_RUN_RE.search(stripped)
    if char_run is not None:
        ch = char_run.group(1)
        return True, f"character {ch!r} repeated {len(char_run.group(0))}x consecutively"

    tail_reason = _has_trailing_cycle(stripped)
    if tail_reason is not None:
        return True, tail_reason

    tokens = _TOKEN_RE.findall(stripped.lower())
    n_tok = len(tokens)
    if n_tok < 16:
        return False, None

    # Single-token and 2-token consecutive stutter.
    if _max_consecutive_ngram_run(tokens, 1) >= 12:
        return True, "single token repeated >= 12x consecutively"
    if _max_consecutive_ngram_run(tokens, 2) >= 8:
        return True, "2-gram repeated >= 8x consecutively"

    # Consecutive 4-gram and 8-gram loops.
    if n_tok >= 20 and _max_consecutive_ngram_run(tokens, 4) >= 4:
        return True, "4-gram repeated >= 4x consecutively"
    if n_tok >= 24 and _max_consecutive_ngram_run(tokens, 8) >= 3:
        return True, "8-gram repeated >= 3x consecutively"

    # Global 8-gram dominance (catches slightly jittered or periodic multi-word loops).
    if n_tok >= 40:
        eight_grams = [tuple(tokens[i : i + 8]) for i in range(n_tok - 7)]
        top_8, count_8 = Counter(eight_grams).most_common(1)[0]
        if count_8 >= 4:
            phrase = " ".join(top_8)[:60]
            return True, f"8-gram repeated {count_8}x ({phrase!r})"

    # Global 4-gram dominance + low unique 4-gram diversity on longer outputs.
    if n_tok >= 32:
        four_grams = [tuple(tokens[i : i + 4]) for i in range(n_tok - 3)]
        total_4 = len(four_grams)
        counts_4 = Counter(four_grams)
        top_4, count_4 = counts_4.most_common(1)[0]
        if count_4 >= 6 and (count_4 / total_4) >= 0.20:
            phrase = " ".join(top_4)[:60]
            return True, f"4-gram repeated {count_4}x ({100.0 * count_4 / total_4:.0f}% of 4-grams, {phrase!r})"
        if n_tok >= 80 and (len(counts_4) / total_4) < 0.35:
            return (
                True,
                f"low 4-gram diversity ({len(counts_4)}/{total_4} unique = "
                f"{100.0 * len(counts_4) / total_4:.0f}%)",
            )

    return False, None


def detect_garbage(text: str) -> tuple[bool, str | None]:
    """Detect Unicode replacement-character or control-character collapse."""
    if not text:
        return False, None
    replacement_count = text.count("\ufffd")
    if replacement_count >= 3 or (
        replacement_count >= 1 and replacement_count / len(text) > 0.05
    ):
        return True, f"emitted {replacement_count} Unicode replacement character(s) (\\ufffd)"
    control_count = len(_CONTROL_RE.findall(text))
    if control_count >= 3 and control_count / len(text) > 0.10:
        return True, f"emitted {control_count} non-printable control character(s)"
    return False, None


def inspect_reply(text: str, *, eos_stopped: bool | None = None) -> dict[str, Any]:
    """Inspect a single generated reply for emptiness, loops, garbage, and EOS."""
    empty = not (text or "").strip()
    is_loop, loop_reason = (False, None) if empty else detect_repetition_loop(text)
    is_garbage, garbage_reason = (False, None) if empty else detect_garbage(text)
    return {
        "empty": empty,
        "loop": is_loop,
        "loop_reason": loop_reason,
        "garbage": is_garbage,
        "garbage_reason": garbage_reason,
        "eos_stopped": eos_stopped,
    }


def _eos_rate(flags: Sequence[bool] | None, n: int) -> float | None:
    if flags is None or len(flags) != n or n == 0:
        return None
    return sum(1 for ok in flags if ok) / n


def check_generation_sanity(
    base_answers: Sequence[str],
    trained_answers: Sequence[str],
    *,
    eos_base: Sequence[bool] | None = None,
    eos_trained: Sequence[bool] | None = None,
) -> GenerationSanity:
    """Compare original vs. trained greedy generations for decoding health.

    Checks EOS termination rate, n-gram repetition loops, empty replies, and
    garbage-token collapse. Returns ``passed=False`` with plain-English
    ``warnings`` whenever the trained model introduces repetition loops,
    suffers EOS termination collapse, emits empty replies, or outputs garbage
    tokens — blocking certification even if teacher-forced NLL improved.
    """
    n = min(len(base_answers), len(trained_answers)) if base_answers else len(trained_answers)
    if n == 0:
        return GenerationSanity(
            n_examples=0,
            eos_rate_base=None,
            eos_rate_trained=None,
            loop_count_trained=0,
            empty_count_trained=0,
            passed=True,
            warnings=[],
        )

    base_seq = list(base_answers[:n]) if base_answers else [""] * n
    trained_seq = list(trained_answers[:n])
    eos_base_seq = list(eos_base[:n]) if eos_base is not None and len(eos_base) >= n else None
    eos_trained_seq = (
        list(eos_trained[:n]) if eos_trained is not None and len(eos_trained) >= n else None
    )

    per_example: list[dict[str, Any]] = []
    loop_base = loop_trained = 0
    empty_base = empty_trained = 0
    garbage_base = garbage_trained = 0

    for idx in range(n):
        b_info = (
            inspect_reply(
                base_seq[idx],
                eos_stopped=eos_base_seq[idx] if eos_base_seq is not None else None,
            )
            if base_answers
            else None
        )
        t_info = inspect_reply(
            trained_seq[idx],
            eos_stopped=eos_trained_seq[idx] if eos_trained_seq is not None else None,
        )
        if b_info is not None:
            loop_base += int(b_info["loop"])
            empty_base += int(b_info["empty"])
            garbage_base += int(b_info["garbage"])
        loop_trained += int(t_info["loop"])
        empty_trained += int(t_info["empty"])
        garbage_trained += int(t_info["garbage"])
        per_example.append(
            {
                "index": idx,
                "base": b_info,
                "trained": t_info,
            }
        )

    eos_rate_base = _eos_rate(eos_base_seq, n)
    eos_rate_trained = _eos_rate(eos_trained_seq, n)

    warnings: list[str] = []

    # 1. EOS termination collapse check.
    if eos_rate_trained is not None:
        if (
            eos_rate_base is not None
            and eos_rate_base >= 0.5
            and eos_rate_trained <= eos_rate_base - 0.3
            and eos_rate_trained < 0.6
        ):
            warnings.append(
                f"EOS termination collapsed from {100.0 * eos_rate_base:.0f}% "
                f"to {100.0 * eos_rate_trained:.0f}% across {n} greedy example(s) "
                f"(trained replies hit max_new_tokens without stopping)"
            )
        elif eos_rate_trained == 0.0 and n >= 3 and (eos_rate_base is None or eos_rate_base > 0.0):
            warnings.append(
                f"trained model failed to emit EOS on all {n} greedy example(s) "
                f"(0% EOS termination)"
            )

    # 2. Repetition loop check.
    if loop_trained > loop_base and (loop_trained >= 2 or (loop_trained / n) >= 0.2):
        reasons = [
            item["trained"]["loop_reason"]
            for item in per_example
            if item["trained"]["loop"] and item["trained"]["loop_reason"]
        ]
        detail = f": {reasons[0]}" if reasons else ""
        warnings.append(
            f"repetition loop detected in {loop_trained}/{n} trained greedy "
            f"example(s) (vs {loop_base}/{n} in original){detail}"
        )
    elif loop_trained > 0 and (loop_trained / n) >= 0.5 and loop_trained >= loop_base:
        warnings.append(
            f"severe repetition loops in {loop_trained}/{n} trained greedy example(s)"
        )

    # 3. Empty reply check.
    if empty_trained > empty_base and (empty_trained >= 2 or (empty_trained / n) >= 0.2):
        warnings.append(
            f"trained model produced {empty_trained}/{n} empty greedy "
            f"reply/replies (vs {empty_base}/{n} in original)"
        )
    elif empty_trained == n and not base_answers:
        warnings.append(f"trained model produced empty output on all {n} greedy example(s)")

    # 4. Garbage token collapse check.
    if garbage_trained > garbage_base:
        reasons = [
            item["trained"]["garbage_reason"]
            for item in per_example
            if item["trained"]["garbage"] and item["trained"]["garbage_reason"]
        ]
        detail = f" ({reasons[0]})" if reasons else ""
        warnings.append(
            f"corrupted/garbage output detected in {garbage_trained}/{n} trained "
            f"greedy example(s){detail}"
        )

    return GenerationSanity(
        n_examples=n,
        eos_rate_base=eos_rate_base,
        eos_rate_trained=eos_rate_trained,
        loop_count_base=loop_base,
        loop_count_trained=loop_trained,
        empty_count_base=empty_base,
        empty_count_trained=empty_trained,
        garbage_count_base=garbage_base,
        garbage_count_trained=garbage_trained,
        passed=not warnings,
        warnings=warnings,
        per_example=tuple(per_example),
    )
