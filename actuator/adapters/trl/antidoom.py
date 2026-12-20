"""Opt-in Antidoom / FTPO doom-loop detection, pair mining, and token-masked suppression.

Trace-SFT and reasoning RL runs frequently suffer from repetitive generation loops where a model
gets stuck repeating an n-gram span until timeout. This module provides modular, zero-torch-at-import
building blocks to detect exact loop onset, mine preference pairs, suppress only the loop-onset
tokens without disturbing non-looping capabilities, and measure paired McNemar loop-rate reduction:

- :func:`detect_doom_loop`: pure-stdlib exact onset, repeating span, loop mask, and loop-ratio
  detector for token ID sequences or text completions.
- :func:`build_antidoom_pairs`: mines ``(chosen, rejected)`` preference pairs combining either
  a clean sibling termination or the pre-loop prefix against the loop-onset continuation.
- :func:`compute_loop_suppression_loss`: lazy-PyTorch (plus pure-Python reference
  :func:`compute_loop_suppression_loss_ref`) token-masked loop suppression loss that applies
  gradient strictly to loop-onset tokens (``loop_mask == True``) and exact zero gradient to
  non-looping tokens.
- :func:`measure_loop_rate`: single-arm or paired before/after loop-rate report using exact
  conditional McNemar statistics from :mod:`actuator.eval.stats`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from actuator.eval.stats import ALPHA, mcnemar_exact, paired_counts, paired_delta_ci

if TYPE_CHECKING:
    import torch

__all__ = [
    "AntidoomPair",
    "DoomLoopDetection",
    "LoopRateReport",
    "build_antidoom_pairs",
    "compute_loop_suppression_loss",
    "compute_loop_suppression_loss_ref",
    "detect_doom_loop",
    "measure_loop_rate",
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


@dataclass(frozen=True)
class LoopRateReport:
    """Loop-rate measurement for a single set of completions or a paired before/after comparison."""

    total: int
    loop_count: int
    loop_rate: float
    mean_loop_ratio: float
    after_loop_count: int | None = None
    after_loop_rate: float | None = None
    after_mean_loop_ratio: float | None = None
    loop_rate_delta: float | None = None
    loops_eliminated: int | None = None
    loops_introduced: int | None = None
    mcnemar_p_one_sided: float | None = None
    mcnemar_p_two_sided: float | None = None
    delta_ci: tuple[float, float] | None = None
    alpha: float = ALPHA
    significant_reduction: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "loop_count": self.loop_count,
            "loop_rate": self.loop_rate,
            "mean_loop_ratio": self.mean_loop_ratio,
            "after_loop_count": self.after_loop_count,
            "after_loop_rate": self.after_loop_rate,
            "after_mean_loop_ratio": self.after_mean_loop_ratio,
            "loop_rate_delta": self.loop_rate_delta,
            "loops_eliminated": self.loops_eliminated,
            "loops_introduced": self.loops_introduced,
            "mcnemar_p_one_sided": self.mcnemar_p_one_sided,
            "mcnemar_p_two_sided": self.mcnemar_p_two_sided,
            "delta_ci": list(self.delta_ci) if self.delta_ci is not None else None,
            "alpha": self.alpha,
            "significant_reduction": self.significant_reduction,
        }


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
            gaps = [
                tokens[chain[i] + min_ngram : chain[i + 1]]
                for i in range(len(chain) - 1)
            ]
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
    if not math.isfinite(float(min_trailing_ratio)) or not (0.0 <= float(min_trailing_ratio) <= 1.0):
        raise ValueError(
            f"min_trailing_ratio must be in [0.0, 1.0], got {min_trailing_ratio!r}."
        )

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

        sibling_clean = explicit_clean if explicit_clean is not None else clean_by_prompt.get(_prompt_key(prompt))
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


def compute_loop_suppression_loss_ref(
    logprobs: Sequence[float],
    loop_mask: Sequence[bool | int | float],
    *,
    beta: float = 0.1,
    ref_logprobs: Sequence[float] | None = None,
) -> tuple[float, list[float]]:
    """Pure-Python reference for token-masked loop suppression loss and exact token gradients.

    Returns ``(loss, dloss_dlogprobs)`` where every position with ``loop_mask[i] == 0`` receives
    strictly ``0.0`` gradient and every active loop-onset position receives a positive gradient
    pushing its log-probability down.
    """
    if not math.isfinite(float(beta)) or float(beta) <= 0.0:
        raise ValueError(f"beta must be a positive finite float, got {beta!r}.")
    if len(logprobs) != len(loop_mask):
        raise ValueError(
            f"logprobs and loop_mask must have the same length, got {len(logprobs)} and {len(loop_mask)}."
        )
    if ref_logprobs is not None and len(ref_logprobs) != len(logprobs):
        raise ValueError(
            f"ref_logprobs must match logprobs length, got {len(ref_logprobs)} and {len(logprobs)}."
        )

    b = float(beta)
    active_indices = [i for i, m in enumerate(loop_mask) if bool(m)]
    grads = [0.0] * len(logprobs)
    if not active_indices:
        return 0.0, grads

    total_loss = 0.0
    eps = 1e-6
    denom = float(len(active_indices))
    for i in active_indices:
        lp = float(logprobs[i])
        if ref_logprobs is not None:
            delta = b * (lp - float(ref_logprobs[i]))
            if delta > 30.0:
                tok_loss = delta
                sig = 1.0
            elif delta < -30.0:
                tok_loss = math.exp(delta)
                sig = tok_loss
            else:
                tok_loss = math.log1p(math.exp(delta))
                sig = 1.0 / (1.0 + math.exp(-delta))
            total_loss += tok_loss
            grads[i] = (b * sig) / denom
        else:
            clamped_lp = min(lp, -eps)
            prob = min(1.0 - eps, max(0.0, math.exp(clamped_lp)))
            tok_loss = -b * math.log(max(eps, 1.0 - prob))
            total_loss += tok_loss
            grads[i] = (b * prob / max(eps, 1.0 - prob)) / denom

    return total_loss / denom, grads


def compute_loop_suppression_loss(
    logprobs: torch.Tensor,
    loop_mask: torch.Tensor,
    *,
    beta: float = 0.1,
    ref_logprobs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Lazy-PyTorch FTPO / Antidoom token-masked loop suppression loss.

    Applies suppression loss strictly to tokens where ``loop_mask`` is truthy (loop-onset tokens),
    leaving non-looping tokens untouched with exact zero gradient (even if non-loop tokens hold
    extreme log-probabilities).

    - When ``ref_logprobs`` is provided: computes anchored negative preference loss
      ``softplus(beta * (logprobs - ref_logprobs.detach()))`` over masked loop tokens.
    - When ``ref_logprobs`` is ``None``: computes bounded unlikelihood suppression loss
      ``-beta * log(1 - clamp(exp(logprobs), max=1 - 1e-6))`` over masked loop tokens.
    """
    import torch
    import torch.nn.functional as F

    if not math.isfinite(float(beta)) or float(beta) <= 0.0:
        raise ValueError(f"beta must be a positive finite float, got {beta!r}.")

    b = float(beta)
    mask_bool = loop_mask.to(device=logprobs.device, dtype=torch.bool)
    mask_f = mask_bool.to(dtype=logprobs.dtype)
    active_count = mask_f.sum()

    # Keep non-loop tokens completely out of exp/log ops so 0 * inf never poisons gradients.
    safe_lp = torch.where(mask_bool, logprobs, torch.full_like(logprobs, -10.0))

    if ref_logprobs is not None:
        safe_ref = torch.where(
            mask_bool,
            ref_logprobs.detach().to(device=logprobs.device, dtype=logprobs.dtype),
            torch.full_like(logprobs, -10.0),
        )
        per_token = F.softplus(b * (safe_lp - safe_ref))
    else:
        eps = 1e-6
        probs = torch.exp(safe_lp.clamp(max=-eps)).clamp(max=1.0 - eps)
        per_token = -b * torch.log((1.0 - probs).clamp(min=eps))

    zero_loss = logprobs.sum() * 0.0
    masked_sum = (per_token * mask_f).sum()
    return torch.where(
        active_count > 0,
        masked_sum / active_count.clamp(min=1.0),
        zero_loss,
    )


def measure_loop_rate(
    completions: Sequence[str | Sequence[Any]],
    *,
    after_completions: Sequence[str | Sequence[Any]] | None = None,
    min_ngram: int = 4,
    min_repeats: int = 3,
    alpha: float = ALPHA,
) -> LoopRateReport:
    """Measure doom-loop rate and optional paired McNemar reduction via :mod:`actuator.eval.stats`."""
    if not completions:
        raise ValueError("completions must contain at least one item.")
    before_dets = [
        detect_doom_loop(item, min_ngram=min_ngram, min_repeats=min_repeats)
        for item in completions
    ]
    total = len(before_dets)
    before_flags = [det.detected for det in before_dets]
    before_count = sum(before_flags)
    before_rate = before_count / total
    before_mean_ratio = sum(det.loop_ratio for det in before_dets) / total

    if after_completions is None:
        return LoopRateReport(
            total=total,
            loop_count=before_count,
            loop_rate=before_rate,
            mean_loop_ratio=before_mean_ratio,
            alpha=alpha,
        )

    if len(after_completions) != total:
        raise ValueError(
            f"Paired loop-rate evaluation requires equal lengths, got {total} and {len(after_completions)}."
        )

    after_dets = [
        detect_doom_loop(item, min_ngram=min_ngram, min_repeats=min_repeats)
        for item in after_completions
    ]
    after_flags = [det.detected for det in after_dets]
    after_count = sum(after_flags)
    after_rate = after_count / total
    after_mean_ratio = sum(det.loop_ratio for det in after_dets) / total

    # Encode clean (no loop) = 1, looped = 0 so paired_counts tracks clean-rate gains/losses.
    ref_clean = [0 if looped else 1 for looped in before_flags]
    cand_clean = [0 if looped else 1 for looped in after_flags]
    both_clean, loops_introduced, loops_eliminated, both_looped = paired_counts(
        ref_clean, cand_clean
    )
    # mcnemar_exact's one-sided p-value tests the upper tail of its `losses` argument;
    # passing losses=loops_eliminated gives exact P(Binomial(d, 0.5) >= loops_eliminated).
    p_reduction_one_sided, p_two_sided = mcnemar_exact(
        gains=loops_introduced,
        losses=loops_eliminated,
    )
    clean_ci_low, clean_ci_high = paired_delta_ci(
        both_hit=both_clean,
        ref_only=loops_introduced,
        cand_only=loops_eliminated,
        both_miss=both_looped,
        alpha=alpha,
    )
    # loop_rate_delta = after_loop_rate - before_loop_rate = -(after_clean - before_clean)
    delta = after_rate - before_rate
    delta_ci = (-clean_ci_high, -clean_ci_low)
    sig_reduction = bool(delta < 0.0 and p_reduction_one_sided <= alpha)

    return LoopRateReport(
        total=total,
        loop_count=before_count,
        loop_rate=before_rate,
        mean_loop_ratio=before_mean_ratio,
        after_loop_count=after_count,
        after_loop_rate=after_rate,
        after_mean_loop_ratio=after_mean_ratio,
        loop_rate_delta=delta,
        loops_eliminated=loops_eliminated,
        loops_introduced=loops_introduced,
        mcnemar_p_one_sided=p_reduction_one_sided,
        mcnemar_p_two_sided=p_two_sided,
        delta_ci=delta_ci,
        alpha=alpha,
        significant_reduction=sig_reduction,
    )
