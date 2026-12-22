"""Opt-in Antidoom / FTPO doom-loop detection, pair mining, and token-masked suppression.

Trace-SFT and reasoning RL runs frequently suffer from repetitive generation loops where a model
gets stuck repeating an n-gram span until timeout. This module provides modular, zero-torch-at-import
building blocks to detect exact loop onset, mine preference pairs, suppress only the loop-onset
tokens without disturbing non-looping capabilities, and measure paired McNemar loop-rate reduction:

- :func:`detect_doom_loop`: pure-stdlib exact onset, repeating span, loop mask, and loop-ratio
  detector for token ID sequences or text completions.
- :func:`build_antidoom_pairs`: mines ``(chosen, rejected)`` preference pairs combining either
  a clean sibling termination or the pre-loop prefix against the loop-onset continuation.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "AntidoomPair",
    "DoomLoopDetection",
    "build_antidoom_pairs",
    "detect_doom_loop",
]

_WS_TOKEN_RE = re.compile(r"\S+")
_WORD_PUNCT_RE = re.compile(r"[A-Za-z0-9_]+|[^A-Za-z0-9_\s]")
_MAX_PERIOD_SCAN = 256
DEFAULT_MAX_GAP = 8
DEFAULT_MIN_TRAILING_RATIO = 0.25
_MIN_NONCONTIGUOUS_TEMPLATE_RATIO = 0.75


@dataclass(frozen=True)
class DoomLoopDetection:
    """Result of scanning a token sequence or completion text for a doom loop."""

    detected: bool
    onset_index: int | None
    first_occurrence_index: int | None
    loop_end_index: int | None
    repeating_span: tuple[Any, ...] | str
    repeat_count: int
    loop_ratio: float
    total_tokens: int
    loop_mask: tuple[bool, ...]
    onset_char_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "detected": self.detected,
            "onset_index": self.onset_index,
            "first_occurrence_index": self.first_occurrence_index,
            "loop_end_index": self.loop_end_index,
            "repeating_span": (
                list(self.repeating_span)
                if isinstance(self.repeating_span, tuple)
                else self.repeating_span
            ),
            "repeat_count": self.repeat_count,
            "loop_ratio": self.loop_ratio,
            "total_tokens": self.total_tokens,
            "onset_char_index": self.onset_char_index,
        }


@dataclass(frozen=True)
class AntidoomPair:
    """Preference pair mined from looping trajectories for FTPO / DPO loop suppression."""

    prompt: Any
    chosen: Any
    rejected: Any
    loop_onset_continuation: Any
    onset_index: int
    loop_ratio: float
    repeating_span: tuple[Any, ...] | str
    source: str


def _tokenize_input(
    token_ids_or_text: str | Sequence[Any],
) -> tuple[tuple[Any, ...], tuple[tuple[int, int], ...] | None, bool]:
    """Normalize text or token sequence into a tuple of tokens and optional char spans."""
    if isinstance(token_ids_or_text, str):
        matches = list(_WS_TOKEN_RE.finditer(token_ids_or_text))
        if len(matches) <= 1 and len(token_ids_or_text.strip()) > 0:
            wp_matches = list(_WORD_PUNCT_RE.finditer(token_ids_or_text))
            if len(wp_matches) > len(matches):
                matches = wp_matches
        tokens = tuple(m.group(0) for m in matches)
        spans = tuple((m.start(), m.end()) for m in matches)
        return tokens, spans, True
    if isinstance(token_ids_or_text, (bytes, bytearray)):
        raise TypeError("token_ids_or_text must be a str or sequence of tokens, not bytes.")
    tokens = tuple(token_ids_or_text)
    return tokens, None, False


def _find_contiguous_loop(
    tokens: tuple[Any, ...],
    *,
    min_ngram: int,
    min_repeats: int,
) -> tuple[int, int, int, int, int] | None:
    """Return ``(first_idx, onset_idx, end_idx, period, repeats)`` for earliest contiguous loop."""
    n = len(tokens)
    min_total_span = min_ngram * min_repeats
    if n < min_total_span:
        return None

    for start in range(n - min_total_span + 1):
        max_period = min(_MAX_PERIOD_SCAN, (n - start) // min_repeats)
        # First check periods >= min_ngram (standard n-gram loops).
        for period in range(min_ngram, max_period + 1):
            unit = tokens[start : start + period]
            repeats = 1
            pos = start + period
            while pos + period <= n and tokens[pos : pos + period] == unit:
                repeats += 1
                pos += period
            if repeats >= min_repeats:
                return start, start + period, pos, period, repeats
        # Also catch short-period stuck repetitions whose total span reaches min_ngram * min_repeats.
        for period in range(1, min(min_ngram, max_period + 1)):
            unit = tokens[start : start + period]
            repeats = 1
            pos = start + period
            while pos + period <= n and tokens[pos : pos + period] == unit:
                repeats += 1
                pos += period
            if repeats >= min_repeats and (pos - start) >= min_total_span:
                return start, start + period, pos, period, repeats
    return None


def _find_noncontiguous_loop(
    tokens: tuple[Any, ...],
    *,
    min_ngram: int,
    min_repeats: int,
    max_gap: int = DEFAULT_MAX_GAP,
    min_trailing_ratio: float = DEFAULT_MIN_TRAILING_RATIO,
) -> tuple[int, int, int, int, int, tuple[int, ...]] | None:
    """Detect near-adjacent repeating n-grams (e.g. drifting retry templates).

    Requires:
    - Consecutive occurrences separated by at most ``max_gap`` tokens (default ``8``).
    - At least ``min_repeats`` occurrences in the near-adjacent chain.
    - The repeated loop span covers at least ``min_trailing_ratio`` (default ``25%``) of the
      trailing completion from ``onset_idx`` to the end.
    - High template consistency across the chain (>= 75% matched n-gram + positionally identical
      gap tokens) so ordinary Python code (e.g. multiple ``for`` loops), plain prose, and
      distinct tool calls are never falsely flagged.
    """
    n = len(tokens)
    if n < min_ngram * min_repeats:
        return None

    occurrences: dict[tuple[Any, ...], list[int]] = {}
    for idx in range(n - min_ngram + 1):
        gram = tokens[idx : idx + min_ngram]
        positions = occurrences.setdefault(gram, [])
        if not positions or idx >= positions[-1] + min_ngram:
            positions.append(idx)

    best: tuple[int, int, int, int, int, tuple[int, ...]] | None = None
    for _gram, positions in occurrences.items():
        if len(positions) < min_repeats:
            continue

        # Partition positions into maximal near-adjacent chains (gap <= max_gap).
        chains: list[list[int]] = [[positions[0]]]
        for pos in positions[1:]:
            prev = chains[-1][-1]
            gap = pos - (prev + min_ngram)
            if gap <= max_gap:
                chains[-1].append(pos)
            else:
                chains.append([pos])

        for chain in chains:
            if len(chain) < min_repeats:
                continue
            first_idx = chain[0]
            onset_idx = chain[1]
            end_idx = chain[-1] + min_ngram
            trailing_len = max(1, n - onset_idx)
            if float(end_idx - onset_idx) / float(trailing_len) < min_trailing_ratio:
                continue

            span_len = max(1, end_idx - first_idx)
            matched_tokens = len(chain) * min_ngram
            gaps = [tokens[chain[i] + min_ngram : chain[i + 1]] for i in range(len(chain) - 1)]
            shared_gap_tokens = 0
            if len(gaps) >= 2:
                max_g_len = max((len(g) for g in gaps), default=0)
                for offset in range(max_g_len):
                    col = [g[offset] for g in gaps if offset < len(g)]
                    if len(col) >= 2:
                        # Count tokens at this exact gap offset that repeat across >= 2 gaps.
                        counts: dict[Any, int] = {}
                        for tok in col:
                            counts[tok] = counts.get(tok, 0) + 1
                        top_cnt = max(counts.values())
                        if top_cnt >= 2:
                            shared_gap_tokens += top_cnt

            template_ratio = float(matched_tokens + shared_gap_tokens) / float(span_len)
            if template_ratio < _MIN_NONCONTIGUOUS_TEMPLATE_RATIO:
                continue

            cand = (first_idx, onset_idx, end_idx, min_ngram, len(chain), tuple(chain))
            if best is None or cand[1] < best[1] or (cand[1] == best[1] and cand[4] > best[4]):
                best = cand
    return best


def detect_doom_loop(
    token_ids_or_text: str | Sequence[Any],
    *,
    min_ngram: int = 4,
    min_repeats: int = 3,
    max_gap: int = DEFAULT_MAX_GAP,
    min_trailing_ratio: float = DEFAULT_MIN_TRAILING_RATIO,
) -> DoomLoopDetection:
    """Detect a repetitive doom loop in token IDs or text, pinpointing exact loop onset.

    The first occurrence of the repeating unit is preserved as legitimate generation;
    ``onset_index`` marks the exact token position where the first *repetition* begins so
    downstream suppression and pair mining leave pre-loop reasoning intact.
    """
    if isinstance(min_ngram, bool) or not isinstance(min_ngram, int) or min_ngram < 1:
        raise ValueError(f"min_ngram must be a positive integer, got {min_ngram!r}.")
    if isinstance(min_repeats, bool) or not isinstance(min_repeats, int) or min_repeats < 2:
        raise ValueError(f"min_repeats must be an integer >= 2, got {min_repeats!r}.")
    if isinstance(max_gap, bool) or not isinstance(max_gap, int) or max_gap < 0:
        raise ValueError(f"max_gap must be a non-negative integer, got {max_gap!r}.")
    if not math.isfinite(float(min_trailing_ratio)) or not (
        0.0 <= float(min_trailing_ratio) <= 1.0
    ):
        raise ValueError(f"min_trailing_ratio must be in [0.0, 1.0], got {min_trailing_ratio!r}.")

    tokens, spans, is_text = _tokenize_input(token_ids_or_text)
    total = len(tokens)
    if total == 0:
        return DoomLoopDetection(
            detected=False,
            onset_index=None,
            first_occurrence_index=None,
            loop_end_index=None,
            repeating_span="" if is_text else (),
            repeat_count=0,
            loop_ratio=0.0,
            total_tokens=0,
            loop_mask=(),
            onset_char_index=None,
        )

    chain_positions: tuple[int, ...] | None = None
    found_contig = _find_contiguous_loop(tokens, min_ngram=min_ngram, min_repeats=min_repeats)
    if found_contig is not None:
        first_idx, onset_idx, end_idx, period, repeats = found_contig
        trailing_len = max(1, total - onset_idx)
        trailing_coverage = float(end_idx - onset_idx) / float(trailing_len)
        if repeats < 3 and trailing_coverage < float(min_trailing_ratio):
            found_contig = None

    if found_contig is not None:
        first_idx, onset_idx, end_idx, period, repeats = found_contig
    else:
        found_noncontig = _find_noncontiguous_loop(
            tokens,
            min_ngram=min_ngram,
            min_repeats=min_repeats,
            max_gap=max_gap,
            min_trailing_ratio=float(min_trailing_ratio),
        )
        if found_noncontig is None:
            return DoomLoopDetection(
                detected=False,
                onset_index=None,
                first_occurrence_index=None,
                loop_end_index=None,
                repeating_span="" if is_text else (),
                repeat_count=0,
                loop_ratio=0.0,
                total_tokens=total,
                loop_mask=(False,) * total,
                onset_char_index=None,
            )
        first_idx, onset_idx, end_idx, period, repeats, chain_positions = found_noncontig

    if chain_positions is None:
        loop_mask = tuple(onset_idx <= idx < end_idx for idx in range(total))
        loop_tokens = max(0, end_idx - onset_idx)
    else:
        mask_list = [False] * total
        for pos in chain_positions[1:]:
            for idx in range(pos, min(total, pos + period)):
                mask_list[idx] = True
        loop_mask = tuple(mask_list)
        loop_tokens = sum(1 for flag in mask_list if flag)
    loop_ratio = min(1.0, float(loop_tokens) / float(total))

    if is_text and spans is not None and isinstance(token_ids_or_text, str):
        span_start = spans[first_idx][0]
        span_end = spans[first_idx + period - 1][1]
        repeating_span: tuple[Any, ...] | str = token_ids_or_text[span_start:span_end]
        onset_char_index: int | None = spans[onset_idx][0]
    else:
        repeating_span = tokens[first_idx : first_idx + period]
        onset_char_index = None

    return DoomLoopDetection(
        detected=True,
        onset_index=onset_idx,
        first_occurrence_index=first_idx,
        loop_end_index=end_idx,
        repeating_span=repeating_span,
        repeat_count=repeats,
        loop_ratio=loop_ratio,
        total_tokens=total,
        loop_mask=loop_mask,
        onset_char_index=onset_char_index,
    )


def _extract_trajectory_fields(traj: Any) -> tuple[Any, str | Sequence[Any], Any | None]:
    if isinstance(traj, Mapping):
        prompt = traj.get("prompt", "")
        content = traj.get("token_ids")
        if content is None:
            for key in ("completion", "response", "text", "output"):
                if key in traj and traj[key] is not None:
                    content = traj[key]
                    break
        if content is None:
            content = ""
        clean = None
        for key in ("clean_completion", "chosen", "reference"):
            if key in traj and traj[key] is not None:
                clean = traj[key]
                break
        return prompt, content, clean
    if isinstance(traj, str):
        return "", traj, None
    raise TypeError(f"Unsupported trajectory entry type: {type(traj).__name__}")


def _prompt_key(prompt: Any) -> str:
    return repr(prompt)


def build_antidoom_pairs(
    trajectories: Sequence[Any],
    *,
    min_ngram: int = 4,
    min_repeats: int = 3,
    eos_suffix: str = "",
) -> list[AntidoomPair]:
    """Mine ``(chosen, rejected)`` preference pairs from looping trajectories.

    When a prompt has a clean (non-looping) sibling trajectory in ``trajectories`` or an explicit
    ``clean_completion`` / ``chosen`` / ``reference`` field, pairs ``chosen=clean_termination``
    against the looping trajectory. Otherwise pairs ``chosen=preloop_prefix`` (truncated cleanly
    right before ``onset_index``, plus optional ``eos_suffix``) against ``rejected`` carrying the
    loop-onset continuation.
    """
    parsed: list[tuple[Any, str | Sequence[Any], Any | None, DoomLoopDetection]] = []
    clean_by_prompt: dict[str, Any] = {}

    for traj in trajectories:
        prompt, content, explicit_clean = _extract_trajectory_fields(traj)
        det = detect_doom_loop(content, min_ngram=min_ngram, min_repeats=min_repeats)
        parsed.append((prompt, content, explicit_clean, det))
        pkey = _prompt_key(prompt)
        if not det.detected and pkey not in clean_by_prompt:
            if isinstance(content, str) and content.strip():
                clean_by_prompt[pkey] = content
            elif not isinstance(content, str) and len(content) > 0:
                clean_by_prompt[pkey] = tuple(content)

    pairs: list[AntidoomPair] = []
    for prompt, content, explicit_clean, det in parsed:
        if not det.detected or det.onset_index is None:
            continue

        if isinstance(content, str):
            char_cut = det.onset_char_index if det.onset_char_index is not None else len(content)
            preloop_prefix: Any = content[:char_cut].rstrip() + eos_suffix
            loop_continuation: Any = content[char_cut:]
            rejected_val: Any = content
        else:
            seq = tuple(content)
            preloop_prefix = seq[: det.onset_index]
            loop_continuation = seq[det.onset_index :]
            rejected_val = seq

        sibling_clean = (
            explicit_clean
            if explicit_clean is not None
            else clean_by_prompt.get(_prompt_key(prompt))
        )
        if sibling_clean is not None:
            chosen_val = sibling_clean
            source = "clean_termination"
        else:
            chosen_val = preloop_prefix
            source = "preloop_prefix"

        pairs.append(
            AntidoomPair(
                prompt=prompt,
                chosen=chosen_val,
                rejected=rejected_val,
                loop_onset_continuation=loop_continuation,
                onset_index=det.onset_index,
                loop_ratio=det.loop_ratio,
                repeating_span=det.repeating_span,
                source=source,
            )
        )
    return pairs
