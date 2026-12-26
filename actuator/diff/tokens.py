"""Token-level forward KL, logit shifts, and the EOS-collapse check."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from statistics import fmean
from typing import Any

from actuator.eval.stats import _percentile
from actuator.modeling.probes import (
    model_input_device,
    no_cache_kwargs,
    reads_thinking,
    render_chat,
)
from actuator.text.thinking import split_thinking

# An EOS collapse: the base was at least this sure of ending, and the trained model lost at
# least this much of it, down to at most this fraction.
_EOS_BASE = 0.25
_EOS_DROP = 0.25
_EOS_RATIO = 0.35


def classify_eos_shift(events: Sequence[tuple[float, float]]) -> dict[str, Any]:
    """Did the probability of ending, ``(base, trained)`` per answer end, collapse?"""
    if not events:
        empty = ("mean_p_base", "mean_p_trained", "mean_delta_p_eos", "min_delta_p_eos", "reason")
        counts = {"n_positions": 0, "collapsed_positions": 0, "eos_collapse_detected": False}
        return {**counts, **dict.fromkeys(empty)}

    def fell(base: float, trained: float) -> bool:
        return (
            base >= _EOS_BASE
            and base - trained >= _EOS_DROP
            and trained / max(base, 1e-12) <= _EOS_RATIO
        )

    base = fmean(b for b, _ in events)
    trained = fmean(t for _, t in events)
    sure = sum(b >= _EOS_BASE for b, _ in events)
    collapsed = sum(fell(b, t) for b, t in events)
    detected = fell(base, trained) or (collapsed >= 1 and collapsed * 2 >= sure)
    reason = f"EOS prob dropped {base:.3f} -> {trained:.3f} ({collapsed}/{sure} collapsed)"
    return {
        "n_positions": len(events),
        "mean_p_base": round(base, 6),
        "mean_p_trained": round(trained, 6),
        "mean_delta_p_eos": round(trained - base, 6),
        "min_delta_p_eos": round(min(t - b for b, t in events), 6),
        "collapsed_positions": collapsed,
        "eos_collapse_detected": detected,
        "reason": reason if detected else None,
    }


def _summary(examples: list[dict[str, Any]]) -> dict[str, Any]:
    toks = [t for ex in examples for t in ex["tokens"]]
    kls = sorted(t["kl"] for t in toks)
    dlogps = [t["delta_logp"] for t in toks if t["delta_logp"] is not None]
    ends = [(t["p_base_eos"], t["p_trained_eos"]) for t in toks if t["is_eos_position"]]
    drifted = [
        {"example_index": ex["example_index"], **p}
        for ex in examples
        for p in ex["high_kl_positions"]
    ]
    return {
        "available": True,
        "n_examples": len(examples),
        "n_tokens": len(kls),
        "mean_kl": round(fmean(kls), 6) if kls else 0.0,
        "p95_kl": round(_percentile(kls, 0.95), 6) if kls else 0.0,
        "max_kl": round(kls[-1], 6) if kls else 0.0,
        "mean_delta_logp": round(fmean(dlogps), 6) if dlogps else None,
        "mean_entropy_shift": round(fmean(t["entropy_shift"] for t in toks), 6) if kls else 0.0,
        "non_finite_positions": sum(ex["non_finite_positions"] for ex in examples),
        "eos_spotlight": classify_eos_shift(ends),
        "top_drifted_positions": sorted(drifted, key=lambda p: p["kl"], reverse=True)[:20],
        "examples": examples,
    }


def _turns(row: Mapping[str, Any], eos: str) -> tuple[Any, Any]:
    """``(prompt, completion)`` of a chat, preference, completion, or text row."""
    from actuator.adapters.trl.measure import _answered_turns, _ended

    if "messages" in row:
        turns = _answered_turns(row, eos)
        return turns[-1] if turns else (list(row["messages"]), [])
    for key in ("chosen", "completion", "text"):
        if key in row:
            return "" if key == "text" else row.get("prompt", ""), _ended(row[key], eos)
    return row.get("prompt", ""), []


def _encode(model: Any, tok: Any, rows: Sequence[Mapping[str, Any]], limit: int) -> list[Any]:
    """Token ids per row and the positions to score: the answer's, or a bare prompt's."""
    from actuator.adapters.loading import eos_ids
    from actuator.adapters.trl.measure import _answer_kept, _context, _tools, encode
    from actuator.eval.heldout import prompt_text

    stops = set(eos_ids(model, tok))
    if isinstance(getattr(tok, "eot_token_id", None), int):
        stops.add(tok.eot_token_id)
    limit = max(2, int(min(limit, _context(model))))
    thinks = reads_thinking(tok)
    out = []
    for index, row in enumerate(rows):
        prompt, answer = _turns(row, getattr(tok, "eos_token", None) or "")
        template = dict(row.get("chat_template_kwargs") or {})
        reasoned = isinstance(answer, str) and split_thinking(answer)[0]
        if thinks and not reasoned:
            template.setdefault("enable_thinking", False)
        if answer:
            ids, labels = _answer_kept(
                *encode(tok, prompt, answer, None, tools=_tools(row), template=template or None),
                limit,
            )
        else:
            ids = render_chat(
                tok, prompt, tokenize=True, tools=_tools(row), template_kwargs=template
            )[:limit]
            labels = ids
        if len(ids) < 2:
            continue
        # (position, the token it predicts, whether the answer ends there)
        scored = [
            (i, target, bool(answer) and target in stops)
            for i, target in enumerate(labels[1:])
            if target != -100
        ]
        if not any(ends for _, _, ends in scored):
            scored.append((len(ids) - 1, -100, True))
        out.append(
            {
                "example_index": index,
                "prompt_preview": " ".join(prompt_text(row).split())[:120],
                "ids": list(ids),
                "scored": scored,
                "eos_ids": sorted(stops),
            }
        )
    return out


def _untrained(head: Any) -> Any:
    """The base layer below an adapter on the output head."""
    return getattr(head, "base_layer", None) or getattr(head, "original_module", None) or head


def _head_vocab(info: Any) -> int:
    weight = getattr(_untrained(info.lm_head), "weight", None)
    return int(weight.shape[0]) if weight is not None and weight.ndim >= 2 else 0


def _states(model: Any, info: Any, ex: Mapping[str, Any], device: str | None) -> tuple[Any, bool]:
    """``(states, hidden)`` at scored positions; uses model logits when ``lm_head`` is offloaded."""
    import torch

    from actuator.diff.models import is_offloaded

    device = model_input_device(model, device)
    ids = torch.tensor([ex["ids"]], device=device)
    at = torch.tensor([i for i, _, _ in ex["scored"]], device=device)
    if info.backbone is not None and info.lm_head is not None and not is_offloaded(info.lm_head):
        out = info.backbone(input_ids=ids, **no_cache_kwargs(info.backbone))
        hidden = getattr(out, "last_hidden_state", None)
        if hidden is not None:
            return hidden[0].index_select(0, at.to(hidden.device)), True
    logits = model(input_ids=ids, **no_cache_kwargs(model)).logits[0]
    return logits.index_select(0, at.to(logits.device)), False


def _projector(info: Any, head: Any, hidden: bool) -> Callable[[Any], Any]:
    from actuator.adapters.trl.fastpath.chunked_lm_head import _project_chunk

    if not hidden:
        return lambda states: states.float()
    return lambda states: _project_chunk(states, head, 1.0, info.softcap, info.logit_scale)


def _score(base: Any, trained: Any, ex: Mapping[str, Any], tok: Any, start: int) -> list[Any]:
    """One record per position: KL, shifts, EOS probabilities, and the most moved tokens."""
    import torch

    scored = ex["scored"][start : start + len(trained)]
    vocab = trained.shape[-1]
    logp_b = base.log_softmax(-1)
    logp_t = trained.log_softmax(-1)
    p_b = logp_b.exp()
    p_t = logp_t.exp()
    kl = (p_b * (logp_b - logp_t)).sum(-1).clamp_min(0.0)
    entropy = (p_b * logp_b).sum(-1).clamp_min(0.0) - (p_t * logp_t).sum(-1).clamp_min(0.0)
    targets = torch.tensor([t for _, t, _ in scored], device=trained.device)
    dlogp = (logp_t - logp_b).gather(-1, targets.clamp(0, vocab - 1).unsqueeze(-1)).squeeze(-1)
    eos = [i for i in ex["eos_ids"] if i < vocab]
    ends = [p[:, eos].sum(-1).clamp(0.0, 1.0).tolist() for p in (p_b, p_t)]
    shift = p_t - p_b
    moved = []
    for largest in (True, False):
        delta, ids = shift.topk(min(5, vocab), largest=largest)
        moved.append((ids.tolist(), delta.tolist(), (trained - base).gather(-1, ids).tolist()))

    def tokens(side: tuple[Any, Any, Any], row: int) -> list[dict[str, Any]]:
        return [
            {
                "token_id": i,
                "token": str(tok.decode([i], skip_special_tokens=False)),
                "delta_prob": round(dp, 6),
                "delta_logit": round(dz, 6),
            }
            for i, dp, dz in zip(*(column[row] for column in side), strict=True)
            if math.isfinite(dp) and math.isfinite(dz)
        ]

    values = zip(scored, kl.tolist(), entropy.tolist(), dlogp.tolist(), *ends, strict=True)
    records = []
    for row, ((position, target, is_end), k, dh, dl, eos_b, eos_t) in enumerate(values):
        if not (math.isfinite(k) and math.isfinite(dh)):
            records.append(None)
            continue
        tok_text = str(tok.decode([target], skip_special_tokens=False)) if target >= 0 else "<next>"
        record = {
            "position": position,
            "token_id": target if target >= 0 else None,
            "token": tok_text,
            "kl": round(k, 6),
            "delta_logp": round(dl, 6) if 0 <= target < vocab and math.isfinite(dl) else None,
            "entropy_shift": round(dh, 6),
        }
        eos_shift = {
            "p_base_eos": round(eos_b, 6),
            "p_trained_eos": round(eos_t, 6),
            "delta_p_eos": round(eos_t - eos_b, 6),
            "is_eos_position": is_end,
        }
        shifts = {"promoted": tokens(moved[0], row), "demoted": tokens(moved[1], row)}
        records.append((k, record | eos_shift, record | shifts))
    return records


@dataclass
class TokenDiff:
    """Scores ``rows`` under the base model, then compares the trained model position by position."""

    rows: Sequence[Mapping[str, Any]]
    max_length: int = 1024
    chunk_size: int = 64
    device: str | None = None
    examples: list[Any] = field(default_factory=list)
    base_states: list[Any] = field(default_factory=list)
    base_logits: Callable[[Any], Any] | None = None
    base_vocab: int = 0

    def capture(self, model: Any, tok: Any, *, stays_loaded: bool) -> None:
        """Keep the base's states (host memory) and its output head, copied if it is unloaded."""
        import torch

        from actuator.adapters.trl.fastpath.chunked_lm_head import resolve_lm_head_and_softcap

        self.examples = _encode(model, tok, self.rows, self.max_length)
        info = resolve_lm_head_and_softcap(model)
        head = _untrained(info.lm_head)
        self.base_vocab = _head_vocab(info)
        hidden = False
        for ex in self.examples:
            states, hidden = _states(model, info, ex, self.device)
            self.base_states.append(states.cpu())
        if hidden and not stays_loaded:
            kept = [getattr(head, name, None) for name in ("weight", "bias")]
            head = tuple(
                None
                if t is None
                else (t.detach().cpu().float() if t.dtype == torch.float16 else t.detach().cpu())
                for t in kept
            )
            self.base_states = [s.to(head[0].dtype) for s in self.base_states]
        self.base_logits = _projector(info, head, hidden)

    def compare(self, model: Any, tok: Any) -> dict[str, Any]:
        from actuator.adapters.trl.fastpath.chunked_lm_head import resolve_lm_head_and_softcap

        info = resolve_lm_head_and_softcap(model)
        vocab = _head_vocab(info)
        if self.base_vocab and vocab and self.base_vocab != vocab:
            return {
                "available": False,
                "reason": f"vocab sizes differ ({self.base_vocab} vs {vocab})",
            }
        if not self.examples:
            return {"available": False, "reason": "no scorable token sequences produced from rows"}
        reports = []
        for ex, base_states in zip(self.examples, self.base_states, strict=True):
            states, hidden = _states(model, info, ex, self.device)
            logits = _projector(info, info.lm_head, hidden)
            records = []
            for start in range(0, len(states), self.chunk_size):
                trained = logits(states[start : start + self.chunk_size])
                base = self.base_logits(base_states[start : start + self.chunk_size])
                if base.shape != trained.shape:
                    return {
                        "available": False,
                        "reason": f"vocab sizes differ ({base.shape[-1]} vs {trained.shape[-1]})",
                    }
                records += _score(base.to(trained.device), trained, ex, tok, start)
            finite = [r for r in records if r is not None]
            worst = sorted(finite, key=lambda r: r[0], reverse=True)[:10]
            reports.append(
                {
                    "example_index": ex["example_index"],
                    "prompt_preview": ex["prompt_preview"],
                    "n_scored_tokens": len(finite),
                    "non_finite_positions": len(records) - len(finite),
                    "high_kl_positions": [shifts for _, _, shifts in worst],
                    "tokens": [token for _, token, _ in finite],
                }
            )
        return _summary(reports)
