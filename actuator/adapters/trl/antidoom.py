"""Antidoom: find answers that loop, and turn them into rows that teach a model not to."""

from __future__ import annotations

import dataclasses
import logging
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import pairwise, zip_longest
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.eval.sanity import _DIVIDER_RE
from actuator.probes.envs.base import completion_text

logger = logging.getLogger(__name__)
_LONGEST_UNIT = 256
_WORD = re.compile(r"\S+")
_PIECE = re.compile(r"[A-Za-z0-9_]+|[^A-Za-z0-9_\s]")
_REPLIES = ("token_ids", "completion", "response", "text", "output")
_BETTER = ("clean_completion", "chosen", "reference")
_ANSWERS = ("chosen", "rejected", "label", *_REPLIES)


@dataclasses.dataclass(frozen=True)
class DoomLoopDetection:
    """Where an answer starts repeating itself (``onset_index``: its second time around)."""

    detected: bool
    onset_index: int | None = None
    first_occurrence_index: int | None = None
    loop_end_index: int | None = None
    repeating_span: tuple[Any, ...] | str = ()
    repeat_count: int = 0
    loop_ratio: float = 0.0
    total_tokens: int = 0
    loop_mask: tuple[bool, ...] = ()
    onset_char_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        told = dataclasses.asdict(self)
        del told["loop_mask"]
        span = self.repeating_span
        return {**told, "repeating_span": span if isinstance(span, str) else list(span)}


@dataclasses.dataclass(frozen=True)
class AntidoomPair:
    prompt: Any
    chosen: Any
    rejected: Any
    loop_onset_continuation: Any
    onset_index: int
    loop_ratio: float
    repeating_span: tuple[Any, ...] | str
    source: str


def _back_to_back(tokens: tuple[Any, ...], shortest: int, repeats: int) -> list[range] | None:
    """The first unit that follows itself ``repeats`` times: each time it comes."""
    for start in range(len(tokens) - shortest * repeats + 1):
        most = min(_LONGEST_UNIT, (len(tokens) - start) // repeats)
        for size in (*range(shortest, most + 1), *range(1, min(shortest, most + 1))):
            unit = tokens[start : start + size]
            end = start + size
            while end + size <= len(tokens) and tokens[end : end + size] == unit:
                end += size
            count = (end - start) // size
            if count >= repeats and (size >= shortest or end - start >= shortest * repeats):
                return [range(at, at + size) for at in range(start, end, size)]
    return None


def _with_gaps(
    tokens: tuple[Any, ...], size: int, repeats: int, max_gap: int, least: float
) -> list[range] | None:
    """The earliest span of ``size`` that keeps coming back, a few changing tokens in between."""
    seen: dict[tuple[Any, ...], list[int]] = {}
    for at in range(len(tokens) - size + 1):
        places = seen.setdefault(tokens[at : at + size], [])
        if not places or at >= places[-1] + size:
            places.append(at)
    chains = []
    for places in seen.values():
        runs = [[places[0]]]
        for before, at in pairwise(places):
            near = at - before - size <= max_gap
            if near:
                runs[-1].append(at)
            else:
                runs.append([at])
        chains += [run for run in runs if len(run) >= repeats]
    kept = []
    for run in chains:
        end = run[-1] + size
        if (end - run[1]) / (len(tokens) - run[1]) < least:
            continue
        gaps = [tokens[a + size : b] for a, b in pairwise(run)]
        columns = [Counter(t for t in column if t is not None) for column in zip_longest(*gaps)]
        alike = sum(top for top in (max(c.values(), default=0) for c in columns) if top >= 2)
        if (len(run) * size + alike) / (end - run[0]) >= 0.75:
            kept.append(run)
    if not kept:
        return None
    first = min(kept, key=lambda run: (run[1], -len(run)))
    return [range(at, at + size) for at in first]


def detect_doom_loop(
    token_ids_or_text: str | Sequence[Any],
    *,
    min_ngram: int = 4,
    min_repeats: int = 3,
    max_gap: int = 8,
    min_trailing_ratio: float = 0.25,
) -> DoomLoopDetection:
    """Find where token ids or a text start going around in circles."""
    if min_ngram < 1 or min_repeats < 2 or max_gap < 0 or not 0.0 <= min_trailing_ratio <= 1.0:
        raise ValueError("Invalid doom-loop detection parameters.")
    text = token_ids_or_text if isinstance(token_ids_or_text, str) else None
    words = []
    if text is not None:
        bare = _DIVIDER_RE.sub(lambda line: " " * len(line[0]), text)  # a table repeats | --- |
        words = list(_WORD.finditer(bare))
        words = list(_PIECE.finditer(bare)) if len(words) == 1 else words
    tokens = tuple(token_ids_or_text) if text is None else tuple(m.group() for m in words)
    times = _back_to_back(tokens, min_ngram, min_repeats)
    if times and len(times) < 3:  # twice may be on purpose, unless the answer ends in it
        lasts = times[-1].stop - times[1].start
        times = times if lasts / (len(tokens) - times[1].start) >= min_trailing_ratio else None
    if times is None:
        times = _with_gaps(tokens, min_ngram, min_repeats, max_gap, min_trailing_ratio)
    total = len(tokens)
    if times is None:
        span = () if text is None else ""
        none = (False,) * total
        return DoomLoopDetection(False, repeating_span=span, total_tokens=total, loop_mask=none)
    first = times[0]
    again = {at for time in times[1:] for at in time}
    if text is None:
        span = tokens[first.start : first.stop]
    else:
        span = text[words[first.start].start() : words[first.stop - 1].end()]
    return DoomLoopDetection(
        True,
        times[1].start,
        first.start,
        times[-1].stop,
        span,
        len(times),
        len(again) / total,
        total,
        tuple(at in again for at in range(total)),
        None if text is None else words[times[1].start].start(),
    )


def build_antidoom_pairs(
    trajectories: Sequence[Any], *, min_ngram: int = 4, min_repeats: int = 3, eos_suffix: str = ""
) -> list[AntidoomPair]:
    """Pair each answer that loops with one that does not, or with itself up to the loop."""
    read = []
    clean: dict[str, Any] = {}
    for held in trajectories:
        row = {"completion": held} if isinstance(held, str) else held
        reply = next((row[k] for k in _REPLIES if row.get(k) is not None), "")
        better = next((row[k] for k in _BETTER if row.get(k) is not None), None)
        loop = detect_doom_loop(reply, min_ngram=min_ngram, min_repeats=min_repeats)
        read.append((row.get("prompt", ""), reply, better, loop))
        if not loop.detected and (reply.strip() if isinstance(reply, str) else len(reply)):
            clean.setdefault(repr(row.get("prompt", "")), reply)
    pairs = []
    for prompt, reply, better, loop in read:
        if not loop.detected:
            continue
        written = isinstance(reply, str)
        reply = reply if written else tuple(reply)
        cut = loop.onset_char_index if written else loop.onset_index
        before = reply[:cut].rstrip() + eos_suffix if written else reply[:cut]
        better = clean.get(repr(prompt)) if better is None else better
        pairs.append(
            AntidoomPair(
                prompt,
                before if better is None else better,
                reply,
                reply[cut:],
                loop.onset_index,
                loop.loop_ratio,
                loop.repeating_span,
                "preloop_prefix" if better is None else "clean_termination",
            )
        )
    return pairs


# --- A run's rows ---


def _mined_rows(rows: Sequence[Mapping[str, Any]], *, labelled: bool) -> list[dict[str, Any]]:
    """Preference rows without looping answers, plus the pairs the looping ones are worth."""
    column = "completion" if labelled else "chosen"
    out = []
    answers: list[dict[str, Any]] = []
    asks: dict[str, dict[str, Any]] = {}
    for row in rows:
        rest = {name: value for name, value in row.items() if name not in _ANSWERS}
        asks.setdefault(repr(row.get("prompt")), rest)
        if labelled and not row["label"]:
            out.append(dict(row))
            continue
        value = row[column]
        text = completion_text(value)
        loop = detect_doom_loop(text)
        if loop.detected:
            kept: Any = text[: loop.onset_char_index].rstrip()
            if not isinstance(value, str):
                said = max(i for i, turn in enumerate(value) if turn.get("role") == "assistant")
                kept = [*value[:said], {**value[said], "content": kept}, *value[said + 1 :]]
            clean = {**row, column: kept}
        else:
            clean = dict(row)
        out.append(clean)
        asked = {"prompt": row.get("prompt")}
        if loop.detected or labelled:
            answers.append({**asked, "completion": text})
        if labelled:
            continue
        good = completion_text(clean["chosen"])
        bad = completion_text(row["rejected"])
        if detect_doom_loop(bad).detected:
            answers.append({**asked, "completion": bad, "chosen": good})
        reply = next((row[key] for key in _REPLIES[1:] if row.get(key) is not None), None)
        if reply is not None:
            answers.append({**asked, "completion": completion_text(reply), "chosen": good})
    chat = any(not isinstance(row[column], str) for row in rows)
    for pair in build_antidoom_pairs(answers):
        good, bad = (
            [{"role": "assistant", "content": text}] if chat else text
            for text in (pair.chosen, pair.rejected)
        )
        asked = asks[repr(pair.prompt)]
        if labelled:
            out.append({**asked, "completion": good, "label": True})
            out.append({**asked, "completion": bad, "label": False})
        else:
            out.append({**asked, "chosen": good, "rejected": bad})
    names = ("prompt", "completion", "label") if labelled else ("prompt", "chosen", "rejected")
    seen = set()
    kept = []
    for at, row in enumerate(out):
        told = repr([row.get(name) for name in names])
        if at < len(rows) or told not in seen:
            kept.append(row)
        seen.add(told)
    return kept


def without_doom_loops(recipe: Any, dataset: Any) -> Any:
    """``dataset`` as ``transform.antidoom_enabled`` asks: no answer in it teaches a loop."""
    if dataset is None or not recipe.transform.antidoom_enabled:
        return dataset
    kind = recipe.transform.kind
    rows = list(dataset)
    if kind == "sft":
        made = [
            row
            for row in rows
            if not detect_doom_loop(
                completion_text(row.get("messages") or row.get("completion") or row.get("text"))
            ).detected
        ]
    elif kind in ("dpo", "simpo", "orpo", "kto"):
        made = _mined_rows(rows, labelled=bool(rows) and "chosen" not in rows[0])
    else:
        raise ActuatorRefusal(f"antidoom is not supported on {kind!r}.", facts={"kind": kind})
    if rows and not made:
        raise ActuatorRefusal(
            "transform.antidoom_enabled: every row's answer loops, so none is left to train on.",
            facts={"rows_before": len(rows)},
        )
    logger.warning("antidoom: training on %d rows made from %d.", len(made), len(rows))
    return dataset.from_list(made)
