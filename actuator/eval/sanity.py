"""Generation sanity checks: catch infinite loops, broken EOS, and token collapse.

Teacher-forced negative log-likelihood can improve even while greedy decoding
breaks completely (for example, failing to emit EOS and looping for 1,024 tokens
on a repeated phrase, emitting empty strings, or collapsing into replacement
characters). This stdlib-only module inspects paired original vs. trained greedy
completions and produces a structured :class:`GenerationSanity` verdict that the
ship-gate consults before certifying any model.

A reply fails when it is empty, garbage, a repetition loop, or ran to the length limit
without the model's end token (when that is recorded). Loops and replies that do not stop
are judged against the original on the same prompts: half or more of them and two more than
the original's is a collapse; below that, the exact one-sided sign test on the prompts where
only one of the two did decides (McNemar's test, the rule the verdict itself uses), so a
difference of a reply among the handful checked, which greedy decoding gives a healthy model
by chance, never decides the outcome; empty and corrupted replies,
which a healthy model does not give, count as they come; and a model whose every checked
reply fails is always reported (:func:`check_generation_sanity`).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from actuator.eval.stats import ALPHA, mcnemar_exact

__all__ = [
    "GenerationSanity",
    "check_generation_sanity",
    "detect_garbage",
    "detect_repetition_loop",
    "detect_tool_doom_loop",
    "detect_unparsed_tool_call",
    "inspect_agent_episode",
    "inspect_reply",
    "strip_reasoning_tags",
]

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_WORD_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

#: Minimum non-whitespace character repeats (excluding markdown divider chars) that signal collapse.
_CHAR_RUN_RE = re.compile(r"([^\s\-=_*#`~])\1{31,}")

#: Markdown structural/delimiter characters that should not be counted as degenerate loops.
_MD_PUNCT_CHARS = frozenset("-=_*#~|`>:")
#: Lines composed purely of markdown rules, heading underlines, fences, or table dividers.
_MD_DIVIDER_LINE_RE = re.compile(r"^\s*(?:[-=_*#~`]{3,}|[|\s:\-=+]{3,})\s*$", re.MULTILINE)
#: ATX heading markers, bullet prefixes, and blockquote prefixes at line starts.
_MD_LINE_PREFIX_RE = re.compile(r"^[ \t]*(?:#{1,6}[ \t]+|(?:[-*+]|>)[ \t]+)+", re.MULTILINE)
#: Inline markdown emphasis/code delimiters (``, **, __, ~~, table pipes).
_MD_INLINE_DELIM_RE = re.compile(r"```+|``|\*\*|__|~~|\|")

#: Closed and unclosed reasoning-block patterns across model families.
_REASONING_CLOSED_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE),
    re.compile(r"<\|channel>thought[\s\S]*?<channel\|>", re.IGNORECASE),
    re.compile(r"<\|content_thinking\|>[\s\S]*?<\|end_message\|>", re.IGNORECASE),
)
_REASONING_UNCLOSED_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"<think>[\s\S]*$", re.IGNORECASE),
    re.compile(r"<\|channel>thought[\s\S]*$", re.IGNORECASE),
    re.compile(r"<\|content_thinking\|>[\s\S]*$", re.IGNORECASE),
)
_ORPHAN_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)

#: Unparsed tool-call template markers that should never leak into plain assistant prose.
_UNPARSED_TOOL_MARKERS: tuple[tuple[str, str], ...] = (
    ("<tool_call>", "unparsed <tool_call> tag leaked into assistant text"),
    ("</tool_call>", "unparsed </tool_call> tag leaked into assistant text"),
    ("<|tool_call>", "unparsed <|tool_call> marker leaked into assistant text"),
    ("<tool_call|>", "unparsed <tool_call|> marker leaked into assistant text"),
    ("<function=", "unparsed <function=...> tool tag leaked into assistant text"),
    (
        "<|content_invoke_tool_json|>",
        "unparsed <|content_invoke_tool_json|> marker leaked into assistant text",
    ),
)

_TRUNCATED_FINISH_REASONS = frozenset({"length", "max_tokens"})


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
    failed_count_base: int = 0
    failed_count_trained: int = 0
    failed_only_trained: int = 0
    failed_only_base: int = 0
    p_value: float = 1.0
    unparsed_tool_count_base: int = 0
    unparsed_tool_count_trained: int = 0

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
            "unparsed_tool_count_base": self.unparsed_tool_count_base,
            "unparsed_tool_count_trained": self.unparsed_tool_count_trained,
            "failed_count_base": self.failed_count_base,
            "failed_count_trained": self.failed_count_trained,
            "failed_only_trained": self.failed_only_trained,
            "failed_only_base": self.failed_only_base,
            "p_value": self.p_value,
            "passed": self.passed,
            "warnings": list(self.warnings),
            "per_example": [dict(item) for item in self.per_example],
        }


def _is_markdown_punct_only(text: str) -> bool:
    """Whether every non-whitespace character in ``text`` is a markdown formatting delimiter."""
    non_ws = [ch for ch in text if not ch.isspace()]
    return bool(non_ws) and all(ch in _MD_PUNCT_CHARS for ch in non_ws)


def _strip_markdown_syntax(text: str) -> str:
    """Remove markdown rules, heading/bullet prefixes, and emphasis markers for loop scoring."""
    cleaned = _MD_DIVIDER_LINE_RE.sub("\n", text)
    cleaned = _MD_LINE_PREFIX_RE.sub("", cleaned)
    cleaned = _MD_INLINE_DELIM_RE.sub(" ", cleaned)
    return cleaned.strip()


def _max_consecutive_ngram_run(tokens: Sequence[str], n: int) -> int:
    """Longest consecutive non-overlapping repetition count of any non-markdown n-gram."""
    length = len(tokens)
    if length < n * 2:
        return 1
    best = 1
    for offset in range(n):
        run = 1
        prev: tuple[str, ...] | None = None
        for idx in range(offset, length - n + 1, n):
            gram = tuple(tokens[idx : idx + n])
            if all(ch in _MD_PUNCT_CHARS for tok in gram for ch in tok):
                prev = None
                run = 1
                continue
            if gram == prev:
                run += 1
                best = max(best, run)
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
        if not unit.strip() or _is_markdown_punct_only(unit):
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


def _max_consecutive_line_run(text: str) -> tuple[int, str]:
    """Longest consecutive repetition of a non-trivial lexical line (ignoring markdown rules)."""
    best = 0
    best_line = ""
    run = 0
    prev: str | None = None
    for raw in text.splitlines():
        norm = " ".join(raw.split()).lower()
        if not norm or _is_markdown_punct_only(norm) or len(_WORD_TOKEN_RE.findall(norm)) < 3:
            prev = None
            run = 0
            continue
        if norm == prev:
            run += 1
            if run > best:
                best = run
                best_line = norm
        else:
            prev = norm
            run = 1
    return best, best_line


def detect_repetition_loop(text: str, *, stopped: bool | None = None) -> tuple[bool, str | None]:
    """Detect degenerate repetition loops (1/2/4/8-gram loops and character floods).

    Designed for high precision on real markdown, code, JSON, and bulleted lists while
    reliably catching infinite decoding loops (including multi-hundred-token repeats).

    ``stopped``: whether the reply ended on the model's end token. A reply that stopped is a
    loop only by back-to-back repetition (a character flood, a repeating tail, the same words
    or lines over and over in a row); the counts of a phrase across the whole reply, which a
    finished list or script repeats by design ("Employers look for people who can ..." opening
    each of five items), judge only a reply that ran to its length limit, or one whose stop was
    not recorded.
    """
    stripped = (text or "").strip()
    if not stripped:
        return False, None

    char_run = _CHAR_RUN_RE.search(stripped)
    if char_run is not None:
        ch = char_run.group(1)
        return True, f"character {ch!r} repeated {len(char_run.group(0))}x consecutively"

    cleaned = _strip_markdown_syntax(stripped)
    if not cleaned:
        return False, None

    tail_reason = _has_trailing_cycle(cleaned)
    if tail_reason is not None:
        return True, tail_reason

    line_run, repeated_line = _max_consecutive_line_run(cleaned)
    if line_run >= 4:
        return True, f"line repeated {line_run}x consecutively ({repeated_line[:60]!r})"

    tokens = _TOKEN_RE.findall(cleaned.lower())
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
    if stopped is True:  # a finished reply: the whole-reply counts below do not apply
        return False, None

    # Global n-gram checks run on lexical word tokens so markdown punctuation (bullets, bold,
    # colons, pipes) never inflates n-gram counts or deflates unique n-gram diversity.
    words = _WORD_TOKEN_RE.findall(cleaned.lower())
    n_words = len(words)

    # Global 8-gram dominance (catches slightly jittered or periodic multi-word loops).
    if n_words >= 40:
        eight_grams = [tuple(words[i : i + 8]) for i in range(n_words - 7)]
        top_8, count_8 = Counter(eight_grams).most_common(1)[0]
        coverage_8 = (count_8 * 8) / n_words
        if count_8 >= 4 and (stopped is False or coverage_8 >= 0.25 or count_8 >= 6):
            phrase = " ".join(top_8)[:60]
            return True, f"8-gram repeated {count_8}x ({phrase!r})"

    # Global 4-gram dominance + low unique 4-gram diversity on longer outputs.
    if n_words >= 32:
        four_grams = [tuple(words[i : i + 4]) for i in range(n_words - 3)]
        total_4 = len(four_grams)
        counts_4 = Counter(four_grams)
        top_4, count_4 = counts_4.most_common(1)[0]
        if count_4 >= 6 and (count_4 / total_4) >= 0.20:
            phrase = " ".join(top_4)[:60]
            return True, f"4-gram repeated {count_4}x ({100.0 * count_4 / total_4:.0f}% of 4-grams, {phrase!r})"
        if n_words >= 80 and (len(counts_4) / total_4) < 0.35:
            return (
                True,
                (
                    f"low 4-gram diversity ({len(counts_4)}/{total_4} unique = "
                    f"{100.0 * len(counts_4) / total_4:.0f}%)"
                ),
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


def strip_reasoning_tags(text: str) -> str:
    """Strip reasoning blocks across model families, including unclosed trailing blocks.

    Handles ``<think>...</think>``, Gemma ``<|channel>thought...<channel|>``,
    and ``<|content_thinking|>...<|end_message|>`` (as well as orphaned
    ``... </think>`` prefixes when a chat template pre-opens ``<think>``).
    """
    if not text:
        return ""
    cleaned = text
    for pattern in _REASONING_CLOSED_RES:
        cleaned = pattern.sub("", cleaned)
    for pattern in _REASONING_UNCLOSED_RES:
        cleaned = pattern.sub("", cleaned)
    orphan_matches = list(_ORPHAN_THINK_CLOSE_RE.finditer(cleaned))
    if orphan_matches:
        cleaned = cleaned[orphan_matches[-1].end() :]
    return cleaned.strip()


def detect_unparsed_tool_call(text: str) -> tuple[bool, str | None]:
    """Detect leaked unparsed tool-call template markers in plain assistant text."""
    if not text:
        return False, None
    cleaned = strip_reasoning_tags(text)
    if not cleaned:
        return False, None
    for marker, reason in _UNPARSED_TOOL_MARKERS:
        if marker in cleaned:
            return True, reason
    return False, None


def _extract_tool_call_parts(call: Mapping[str, Any]) -> tuple[str, Any, bool]:
    """Return ``(function_name, raw_arguments, has_arguments_key)`` from a tool-call mapping."""
    fn_raw = call.get("function")
    fn = fn_raw if isinstance(fn_raw, Mapping) else call
    name_raw = fn.get("name")
    if name_raw is None:
        name_raw = call.get("name")
    if name_raw is None:
        name_raw = call.get("tool")
    name = name_raw.strip() if isinstance(name_raw, str) else ""
    for holder in (fn, call):
        for key in ("arguments", "args", "input"):
            if key in holder:
                return name, holder[key], True
    return name, {}, False


def _canonical_tool_call_key(call: Mapping[str, Any]) -> tuple[str, str]:
    """Return ``(function_name, canonical_json_signature)`` ignoring transient call IDs."""
    name, raw_args, _ = _extract_tool_call_parts(call)
    normalized_args: Any
    if raw_args is None:
        normalized_args = {}
    elif isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            normalized_args = ""
        else:
            try:
                normalized_args = json.loads(stripped)
            except ValueError:
                normalized_args = stripped
    else:
        normalized_args = raw_args
    signature = json.dumps(
        {"name": name, "arguments": normalized_args},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    return name, signature


def detect_tool_doom_loop(
    tool_calls: Sequence[Mapping[str, Any]],
    *,
    repeat_run: int = 3,
) -> tuple[bool, str | None]:
    """Detect ``>= repeat_run`` consecutive identical normalized tool calls."""
    if repeat_run < 2:
        raise ValueError(f"repeat_run must be >= 2, got {repeat_run!r}")
    if len(tool_calls) < repeat_run:
        return False, None
    prev_sig: str | None = None
    run = 0
    for call in tool_calls:
        if not isinstance(call, Mapping):
            prev_sig = None
            run = 0
            continue
        name, sig = _canonical_tool_call_key(call)
        if sig == prev_sig:
            run += 1
            if run >= repeat_run:
                label = name or "<unnamed>"
                return (
                    True,
                    f"tool call {label!r} repeated {run}x consecutively with identical arguments",
                )
        else:
            prev_sig = sig
            run = 1
    return False, None


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return ""


def _check_tool_call_malformed(
    call: Any,
    *,
    allowed_names: set[str] | None,
) -> str | None:
    if not isinstance(call, Mapping):
        return f"tool call entry must be a mapping, got {type(call).__name__}"
    name, raw_args, has_args = _extract_tool_call_parts(call)
    if not name:
        return "tool call is missing a non-empty function name"
    if allowed_names is not None and name not in allowed_names:
        return f"tool call referenced unknown tool {name!r}"
    if has_args and raw_args is not None:
        if isinstance(raw_args, str):
            stripped = raw_args.strip()
            if not stripped:
                return f"tool call {name!r} has empty arguments string instead of a JSON object"
            try:
                parsed = json.loads(stripped)
            except ValueError as exc:
                return f"tool call {name!r} has invalid JSON arguments: {exc.msg}"
            if not isinstance(parsed, Mapping):
                return f"tool call {name!r} JSON arguments must be an object, got {type(parsed).__name__}"
        elif not isinstance(raw_args, Mapping):
            return f"tool call {name!r} arguments must be a mapping or JSON object string"
    return None


def inspect_agent_episode(
    messages: Sequence[Mapping[str, Any]],
    *,
    final_text: str | None = None,
    finish_reasons: Sequence[str] = (),
    hit_turn_cap: bool = False,
    tool_names: Sequence[str] | None = None,
    repeat_call_run: int = 3,
) -> dict[str, Any]:
    """Inspect a multi-turn agent episode for doom loops, bad tool calls, and collapse.

    Returns ``{doom_loop, malformed_tool_call, unparsed_tool_call, premature_stop,
    token_garbage, reasons, passed}``.
    """
    reasons: list[str] = []
    allowed_names = set(tool_names) if tool_names is not None else None

    all_tool_calls: list[Any] = []
    assistant_texts: list[tuple[str, bool | None]] = []
    assistant_indices: list[int] = []

    for idx, msg in enumerate(messages):
        if not isinstance(msg, Mapping):
            continue
        if msg.get("role") != "assistant":
            continue
        assistant_indices.append(idx)
        turn_idx = len(assistant_indices) - 1
        turn_finish = (
            str(finish_reasons[turn_idx]).strip().lower()
            if turn_idx < len(finish_reasons) and finish_reasons[turn_idx] is not None
            else None
        )
        stopped: bool | None = (
            False
            if turn_finish in _TRUNCATED_FINISH_REASONS
            else (True if turn_finish is not None else None)
        )
        text = _message_text(msg.get("content"))
        assistant_texts.append((text, stopped))
        raw_calls = msg.get("tool_calls")
        if isinstance(raw_calls, Sequence) and not isinstance(raw_calls, (str, bytes)):
            all_tool_calls.extend(raw_calls)
        elif raw_calls is not None:
            all_tool_calls.append(raw_calls)

    # 1. Tool-call doom loop & text repetition loop
    doom_loop, doom_reason = detect_tool_doom_loop(
        [c for c in all_tool_calls if isinstance(c, Mapping)],
        repeat_run=repeat_call_run,
    )
    if doom_loop and doom_reason:
        reasons.append(doom_reason)

    texts_to_check: list[tuple[str, bool | None]] = list(assistant_texts)
    if final_text is not None:
        last_finish = (
            str(finish_reasons[-1]).strip().lower()
            if finish_reasons and finish_reasons[-1] is not None
            else None
        )
        final_stopped: bool | None = (
            False
            if last_finish in _TRUNCATED_FINISH_REASONS
            else (True if last_finish is not None else None)
        )
        texts_to_check.append((final_text, final_stopped))

    if not doom_loop:
        for text, stopped in texts_to_check:
            cleaned = strip_reasoning_tags(text)
            if not cleaned:
                continue
            is_loop, loop_reason = detect_repetition_loop(cleaned, stopped=stopped)
            if is_loop:
                doom_loop = True
                if loop_reason:
                    reasons.append(loop_reason)
                break

    # 2. Malformed tool calls
    malformed_tool_call = False
    for call in all_tool_calls:
        problem = _check_tool_call_malformed(call, allowed_names=allowed_names)
        if problem is not None:
            malformed_tool_call = True
            reasons.append(problem)
            break

    # 3. Unparsed tool-call template markers leaked into plain assistant text
    unparsed_tool_call = False
    for text, _ in texts_to_check:
        leaked, leak_reason = detect_unparsed_tool_call(text)
        if leaked:
            unparsed_tool_call = True
            if leak_reason:
                reasons.append(leak_reason)
            break

    # 4. Token garbage
    token_garbage = False
    for text, _ in texts_to_check:
        is_garbage, garbage_reason = detect_garbage(text)
        if is_garbage:
            token_garbage = True
            if garbage_reason:
                reasons.append(garbage_reason)
            break

    # 5. Premature stop (turn cap, length truncation, or missing final answer)
    premature_stop = False
    if hit_turn_cap:
        premature_stop = True
        reasons.append("episode hit the maximum turn cap without completing")

    truncated = [
        str(r).strip().lower()
        for r in finish_reasons
        if r is not None and str(r).strip().lower() in _TRUNCATED_FINISH_REASONS
    ]
    if truncated:
        premature_stop = True
        reasons.append(f"generation stopped at token limit (finish_reason={truncated[0]!r})")

    resolved_final = (
        final_text
        if final_text is not None
        else (assistant_texts[-1][0] if assistant_texts else "")
    )
    last_msg = messages[-1] if messages and isinstance(messages[-1], Mapping) else None
    if not assistant_texts and final_text is None:
        premature_stop = True
        reasons.append("episode produced no assistant reply")
    elif last_msg is not None and last_msg.get("role") == "tool" and not strip_reasoning_tags(final_text or ""):
        premature_stop = True
        reasons.append("episode ended on a tool response without a final assistant answer")
    elif (
        last_msg is not None
        and last_msg.get("role") == "assistant"
        and last_msg.get("tool_calls")
        and not strip_reasoning_tags(final_text or "")
    ):
        premature_stop = True
        reasons.append("episode ended on pending tool calls without a final assistant answer")
    elif not strip_reasoning_tags(resolved_final):
        premature_stop = True
        reasons.append("final assistant reply was empty after stripping reasoning blocks")

    passed = not (
        doom_loop
        or malformed_tool_call
        or unparsed_tool_call
        or premature_stop
        or token_garbage
    )
    return {
        "doom_loop": doom_loop,
        "malformed_tool_call": malformed_tool_call,
        "unparsed_tool_call": unparsed_tool_call,
        "premature_stop": premature_stop,
        "token_garbage": token_garbage,
        "reasons": reasons,
        "passed": passed,
    }


def inspect_reply(
    text: str,
    *,
    eos_stopped: bool | None = None,
    check_tool_tags: bool = True,
) -> dict[str, Any]:
    """Inspect a single generated reply for emptiness, loops, garbage, EOS, and leaked tool tags:
    ``failed`` when it is empty, a loop or garbage, or ran to its length limit (``eos_stopped``
    false)."""
    empty = not (text or "").strip()
    is_loop, loop_reason = (
        (False, None) if empty else detect_repetition_loop(text, stopped=eos_stopped)
    )
    is_garbage, garbage_reason = (False, None) if empty else detect_garbage(text)
    unparsed_tool_call, tool_tag_reason = (
        (False, None)
        if empty or not check_tool_tags
        else detect_unparsed_tool_call(text)
    )
    return {
        "empty": empty,
        "loop": is_loop,
        "loop_reason": loop_reason,
        "garbage": is_garbage,
        "garbage_reason": garbage_reason,
        "unparsed_tool_call": unparsed_tool_call,
        "tool_tag_reason": tool_tag_reason,
        "eos_stopped": eos_stopped,
        "failed": empty or is_loop or is_garbage or eos_stopped is False,
    }


def _eos_rate(flags: Sequence[bool] | None, n: int) -> float | None:
    if flags is None or len(flags) != n or n == 0:
        return None
    return sum(1 for ok in flags if ok) / n


def _tally(infos: Sequence[dict[str, Any]]) -> str:
    """How many replies failed each way, in plain words ("2 empty, 1 that did not stop")."""
    counts = {
        "empty": sum(1 for i in infos if i["empty"]),
        "with repetition loops": sum(1 for i in infos if i["loop"]),
        "corrupted": sum(1 for i in infos if i["garbage"]),
        "that did not stop": sum(1 for i in infos if i["eos_stopped"] is False),
    }
    return ", ".join(f"{count} {what}" for what, count in counts.items() if count)


def _runaway(info: dict[str, Any]) -> bool:
    """A reply that loops or ran to its length limit without the end token: what greedy
    decoding also gives a healthy model on some prompts, so judged against the original."""
    return bool(info["loop"]) or info["eos_stopped"] is False


def check_generation_sanity(
    base_answers: Sequence[str],
    trained_answers: Sequence[str],
    *,
    eos_base: Sequence[bool] | None = None,
    eos_trained: Sequence[bool] | None = None,
    alpha: float = ALPHA,
    check_tool_tags: bool = False,
) -> GenerationSanity:
    """Compare original vs. trained replies to the same prompts for decoding health.

    Each reply is inspected (:func:`inspect_reply`). ``passed=False``, with plain-English
    ``warnings``, when

    - the trained model's replies loop or run to the length limit without the end token (where
      ``eos_*`` record it) on half or more of the checked prompts and on at least two more than
      the original's do (a collapse: 4 of 5 against 0, 4 of 8 against 2); or, below that, on
      significantly more prompts than the original's: the exact one-sided sign test on the
      prompts where only one of the two did, at ``alpha`` (McNemar's test,
      :func:`actuator.eval.stats.significant_regression`, the verdict's own rule). Greedy
      decoding loops on some prompts for a healthy model too (the original among them), so a
      reply more among the handful checked, which chance gives, never decides it (3 of 8
      against 2, 2 of 5 against 1);
    - more of the trained model's replies are empty, or corrupted, than the original's, and two
      or more of them or a fifth of them are: a healthy model does not answer a question with
      nothing or with replacement characters, so these count as they come;
    - every checked reply of the trained model fails one of these ways (three or more
      replies), whatever the original did: the model is broken where it was checked.

    Without the original's replies the first never applies and the second counts every
    empty or corrupted reply.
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

    base_seq = list(base_answers[:n]) if base_answers else None
    trained_seq = list(trained_answers[:n])
    eos_base_seq = list(eos_base[:n]) if eos_base is not None and len(eos_base) >= n else None
    eos_trained_seq = (
        list(eos_trained[:n]) if eos_trained is not None and len(eos_trained) >= n else None
    )
    base_info = (
        [
            inspect_reply(
                text,
                eos_stopped=None if eos_base_seq is None else eos_base_seq[i],
                check_tool_tags=check_tool_tags,
            )
            for i, text in enumerate(base_seq)
        ]
        if base_seq is not None
        else None
    )
    trained_info = [
        inspect_reply(
            text,
            eos_stopped=None if eos_trained_seq is None else eos_trained_seq[i],
            check_tool_tags=check_tool_tags,
        )
        for i, text in enumerate(trained_seq)
    ]
    per_example = tuple(
        {"index": i, "base": None if base_info is None else base_info[i], "trained": trained_info[i]}
        for i in range(n)
    )

    def count(infos: Sequence[dict[str, Any]] | None, key: str) -> int:
        return 0 if infos is None else sum(1 for info in infos if info[key])

    warnings: list[str] = []
    only_trained = only_base = 0
    p_value = 1.0
    if base_info is not None:
        pairs = list(zip(base_info, trained_info, strict=True))
        only_trained = sum(1 for b, t in pairs if _runaway(t) and not _runaway(b))
        only_base = sum(1 for b, t in pairs if _runaway(b) and not _runaway(t))
        p_value = mcnemar_exact(gains=only_base, losses=only_trained)[0]
        mine = sum(1 for t in trained_info if _runaway(t))
        theirs = sum(1 for b in base_info if _runaway(b))
        # Half or more of the checked replies running away, and at least two more than the
        # original's, is a collapse whatever the sign test can resolve on a handful of replies.
        collapsed = 2 * mine >= n and mine - theirs >= 2
        if collapsed or (only_trained > only_base and p_value <= alpha):
            warnings.append(
                f"the trained model's answers looped or did not stop on {mine} of {n} checked "
                f"questions; the original's did on {theirs}"
            )
    defect_checks: list[tuple[str, str]] = [("empty", "empty"), ("garbage", "corrupted")]
    if check_tool_tags:
        defect_checks.append(("unparsed_tool_call", "unparsed tool-call"))
    for key, what in defect_checks:
        mine, theirs = count(trained_info, key), count(base_info, key)
        if mine > theirs and (mine >= 2 or mine / n >= 0.2):
            original = f" (vs {theirs}/{n} in original)" if base_info is not None else ""
            warnings.append(f"trained model produced {mine}/{n} {what} replies{original}")
    failed_trained = count(trained_info, "failed")
    failed_base = count(base_info, "failed")
    if n >= 3 and failed_trained == n:
        original = (
            f" ({failed_base} of the original's failed too: {_tally(base_info)})"
            if base_info is not None and failed_base
            else ""
        )
        warnings.append(
            f"all {n} checked replies from the trained model failed: {_tally(trained_info)}{original}"
        )

    return GenerationSanity(
        n_examples=n,
        eos_rate_base=_eos_rate(eos_base_seq, n) if base_info is not None else None,
        eos_rate_trained=_eos_rate(eos_trained_seq, n),
        loop_count_base=count(base_info, "loop"),
        loop_count_trained=count(trained_info, "loop"),
        empty_count_base=count(base_info, "empty"),
        empty_count_trained=count(trained_info, "empty"),
        garbage_count_base=count(base_info, "garbage"),
        garbage_count_trained=count(trained_info, "garbage"),
        unparsed_tool_count_base=count(base_info, "unparsed_tool_call"),
        unparsed_tool_count_trained=count(trained_info, "unparsed_tool_call"),
        failed_count_base=failed_base,
        failed_count_trained=failed_trained,
        failed_only_trained=only_trained,
        failed_only_base=only_base,
        p_value=p_value,
        passed=not warnings,
        warnings=warnings,
        per_example=per_example,
    )
