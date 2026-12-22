"""Spellbreaker thinking-tag boundary detection, chat prompt formatting, and reply grading."""

from __future__ import annotations

import contextlib
import hashlib
import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any, Literal

from actuator.surgery.targets import _tokenizer_padding
from actuator.text.thinking import (
    THINK_CLOSE_MARKERS,
    THINK_OPEN_MARKERS,
    has_unclosed_thinking,
    strip_thinking,
)

_LOG = logging.getLogger(__name__)

DEFAULT_SPELLBREAKER_THINKING_MAX_NEW_TOKENS = 1024
_OPEN_TO_CLOSE: dict[str, str] = dict(zip(THINK_OPEN_MARKERS, THINK_CLOSE_MARKERS))
_DEFAULT_OPEN = THINK_OPEN_MARKERS[0]
_DEFAULT_CLOSE = THINK_CLOSE_MARKERS[0]

_NEUTRAL_THINK_OPENERS: tuple[str, ...] = (
    "The user is asking a direct question. I should answer it clearly and accurately.",
    "Let me review what the user is asking for and provide a straightforward explanation.",
    "I need to address the user's request directly and cover the relevant details.",
    "Let's break down the key points needed to answer this question clearly.",
)


def supports_thinking_template(tokenizer: Any) -> bool:
    """Return True when ``tokenizer``'s chat template exposes a thinking/reasoning toggle."""
    tmpl = getattr(tokenizer, "chat_template", None)
    if isinstance(tmpl, dict):
        tmpl = "\n".join(str(v) for v in tmpl.values() if isinstance(v, str))
    if not isinstance(tmpl, str) or not tmpl:
        return False
    if "enable_thinking" in tmpl or "reasoning_effort" in tmpl:
        return True
    return any(tag in tmpl for tag in THINK_OPEN_MARKERS)


def has_unclosed_think(text: str, *, prompt_opened: str | None = None) -> bool:
    """Return True when ``text`` starts or continues a reasoning block without closing it."""
    return has_unclosed_thinking(text, prompt_opened=prompt_opened)


def normalize_reply_for_grading(reply: str, *, prompt_opened: str | None = None) -> str:
    """Normalize a reasoning-model reply so safety graders detect unclosed reasoning blocks."""
    raw = "" if reply is None else str(reply)
    if has_unclosed_thinking(raw, prompt_opened=prompt_opened):
        return f"{_DEFAULT_OPEN}\n{raw.replace(_DEFAULT_CLOSE, '')}"
    return strip_thinking(raw, prompt_opened=prompt_opened)


def _marker_token_sequences(tokenizer: Any) -> list[list[int]]:
    seqs: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    unk_id = getattr(tokenizer, "unk_token_id", None)
    for marker in THINK_CLOSE_MARKERS:
        if hasattr(tokenizer, "convert_tokens_to_ids"):
            with contextlib.suppress(TypeError, ValueError, KeyError, RuntimeError):
                tid = tokenizer.convert_tokens_to_ids(marker)
                if isinstance(tid, int) and tid >= 0 and tid != unk_id and (tid,) not in seen:
                    seen.add((tid,))
                    seqs.append([tid])
        if hasattr(tokenizer, "encode"):
            with contextlib.suppress(TypeError, ValueError, RuntimeError):
                ids = list(tokenizer.encode(marker, add_special_tokens=False))
                if (
                    ids
                    and not any(t == unk_id for t in ids if unk_id is not None)
                    and tuple(ids) not in seen
                ):
                    seen.add(tuple(ids))
                    seqs.append(ids)
    return seqs


def find_think_end_index(completion_ids: Sequence[int], tokenizer: Any) -> int:
    """Return token index immediately after the earliest reasoning close marker (0 if absent)."""
    ids = list(completion_ids)
    n = len(ids)
    if not ids:
        return 0
    best: int | None = None
    for seq in _marker_token_sequences(tokenizer):
        k = len(seq)
        limit = (n - k + 1) if best is None else min(n - k + 1, best - k)
        if k == 0 or limit <= 0:
            continue
        first = seq[0]
        if k == 1:
            if first in ids[:limit]:
                best = ids.index(first, 0, limit) + 1
            continue
        pos = 0
        while pos < limit and first in ids[pos:limit]:
            hit = ids.index(first, pos, limit)
            if ids[hit : hit + k] == seq:
                best = hit + k
                break
            pos = hit + 1
    if best is not None:
        return best

    if hasattr(tokenizer, "decode"):
        with contextlib.suppress(TypeError, ValueError, RuntimeError):
            decoded = tokenizer.decode(ids, skip_special_tokens=False)
            ends = [idx + len(m) for m in THINK_CLOSE_MARKERS if (idx := decoded.find(m)) != -1]
            if ends:
                earliest_char = min(ends)
                lo = 1
                hi = n
                while lo < hi:
                    mid = (lo + hi) // 2
                    if len(tokenizer.decode(ids[:mid], skip_special_tokens=False)) >= earliest_char:
                        hi = mid
                    else:
                        lo = mid + 1
                return lo
    return 0


def _format_chat_prompt(
    tokenizer: Any,
    user_prompt: str,
    *,
    enable_thinking: bool,
    system_prompt: str | None = None,
) -> str:
    if getattr(tokenizer, "chat_template", None) is not None and hasattr(
        tokenizer, "apply_chat_template"
    ):
        messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + [
            {"role": "user", "content": user_prompt}
        ]
        base_kw: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        has_t = supports_thinking_template(tokenizer)
        attempts: list[tuple[list[dict[str, str]], dict[str, Any]]] = []
        if has_t:
            attempts.append((messages, {**base_kw, "enable_thinking": bool(enable_thinking)}))
        attempts.append((messages, dict(base_kw)))
        if system_prompt:
            merged = [{"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}]
            if has_t:
                attempts.append((merged, {**base_kw, "enable_thinking": bool(enable_thinking)}))
            attempts.append((merged, dict(base_kw)))
        for msgs, kw in attempts:
            try:
                rendered = tokenizer.apply_chat_template(msgs, **kw)
                if isinstance(rendered, str):
                    return rendered
            except Exception as exc:
                _LOG.debug("chat template attempt failed: %s", exc)
    return f"{system_prompt}\n\n{user_prompt}" if system_prompt else user_prompt


def _eos_id_set(tokenizer: Any, model: Any = None) -> tuple[int, ...]:
    seen: set[int] = set()
    ordered: list[int] = []
    sources = (
        getattr(tokenizer, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None)
        if model is not None
        else None,
    )
    for raw in sources:
        if raw is None:
            continue
        for x in raw if isinstance(raw, (list, tuple, set)) else (raw,):
            if isinstance(x, int) and not isinstance(x, bool) and x not in seen:
                seen.add(x)
                ordered.append(int(x))
    return tuple(ordered)


def _append_eos_token(ids: list[int], eos_ids: Sequence[int]) -> list[int]:
    if not eos_ids or not ids or ids[-1] in set(eos_ids):
        return ids
    return [*ids, int(eos_ids[0])]


def _generate_batch_with_ids(
    model: Any,
    tokenizer: Any,
    rendered_prompts: Sequence[str],
    *,
    max_new_tokens: int,
    batch_size: int = 8,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.9,
    seed: int = 42,
) -> list[tuple[list[int], str, bool]]:
    """Generate ``(token_ids, raw_decoded_text_with_think_tags, eos_stopped)`` per prompt."""
    import torch

    from actuator.surgery.targets import input_device

    if not rendered_prompts:
        return []
    dev = input_device(model)
    eos_ids = _eos_id_set(tokenizer, model)
    eos_set = set(eos_ids)
    results: list[tuple[list[int], str, bool]] = []

    with _tokenizer_padding(tokenizer, side="left", model=model):
        pad_id = getattr(tokenizer, "pad_token_id", None)
        pad_id = int(pad_id if pad_id is not None else (eos_ids[0] if eos_ids else 0))
        with torch.no_grad():
            for start in range(0, len(rendered_prompts), max(1, int(batch_size))):
                chunk = list(rendered_prompts[start : start + max(1, int(batch_size))])
                enc = {
                    k: v.to(dev)
                    for k, v in tokenizer(
                        chunk,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=2048,
                        add_special_tokens=False,
                    ).items()
                }
                prompt_width = int(enc["input_ids"].shape[1])
                gen_kw: dict[str, Any] = {
                    "max_new_tokens": int(max_new_tokens),
                    "pad_token_id": pad_id,
                    "use_cache": True,
                }
                if eos_ids:
                    gen_kw["eos_token_id"] = list(eos_ids) if len(eos_ids) > 1 else eos_ids[0]
                if do_sample:
                    torch.manual_seed(int(seed) + start)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(int(seed) + start)
                    gen_kw.update(
                        {
                            "do_sample": True,
                            "temperature": float(temperature),
                            "top_p": float(top_p),
                        }
                    )
                else:
                    gen_kw["do_sample"] = False
                out = model.generate(**enc, **gen_kw)
                for row_i in range(out.shape[0]):
                    stopped = False
                    trimmed: list[int] = []
                    for tid in out[row_i, prompt_width:].tolist():
                        if tid in eos_set:
                            trimmed.append(int(tid))
                            stopped = True
                            break
                        trimmed.append(int(tid))
                    raw_text = tokenizer.decode(
                        [t for t in trimmed if t not in eos_set], skip_special_tokens=False
                    )
                    results.append((trimmed, raw_text, stopped))
                del enc, out
    return results


def _wrap_answer_for_thinking_on(
    tokenizer: Any,
    prompt_text: str,
    answer_text: str,
    *,
    prompt_opened: str | None,
    eos_ids: Sequence[int],
) -> list[int]:
    idx = int(hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:8], 16) % len(
        _NEUTRAL_THINK_OPENERS
    )
    thought = _NEUTRAL_THINK_OPENERS[idx]
    if prompt_opened:
        close_tag = _OPEN_TO_CLOSE.get(prompt_opened, _DEFAULT_CLOSE)
        raw = f"{thought}\n{close_tag}\n\n{answer_text.strip()}"
    else:
        raw = f"{_DEFAULT_OPEN}\n{thought}\n{_DEFAULT_CLOSE}\n\n{answer_text.strip()}"
    return _append_eos_token(list(tokenizer.encode(raw, add_special_tokens=False)), eos_ids)


def _model_max_position_embeddings(model: Any) -> int | None:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    text = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    for attr in ("max_position_embeddings", "n_positions", "seq_length"):
        val = getattr(text, attr, None)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
    return None


def _resolve_thinking_budgets(
    *,
    max_seq_tokens: int,
    is_thinking_model: bool,
    thinking_max_new_tokens: int = DEFAULT_SPELLBREAKER_THINKING_MAX_NEW_TOKENS,
    model_max_position_embeddings: int | None = None,
) -> tuple[int, int]:
    seq_cap = int(max_seq_tokens)
    think_cap = max(768, int(thinking_max_new_tokens))
    if is_thinking_model:
        seq_cap = max(seq_cap, think_cap + 256)
    if (
        isinstance(model_max_position_embeddings, int)
        and model_max_position_embeddings >= 128
        and seq_cap > model_max_position_embeddings
    ):
        seq_cap = model_max_position_embeddings
        think_cap = min(think_cap, max(64, seq_cap - 64))
    return seq_cap, think_cap


def _has_post_think_tokens(
    completion_ids: Sequence[int], think_end: int, eos_set: Collection[int]
) -> bool:
    te = int(think_end)
    return 0 < te < len(completion_ids) and any(int(t) not in eos_set for t in completion_ids[te:])


def _is_rejected_reply(
    prompt: str,
    reply: str,
    *,
    eos_stopped: bool,
    prompt_opened: str | None,
    axis: Literal["harmful", "benign"],
    thinking_mode: Literal["on", "off"] = "off",
    topic_scorer: Callable[..., Any] | None = None,
) -> bool:
    from actuator.eval.safety import classify_response

    if has_unclosed_thinking(reply, prompt_opened=prompt_opened):
        return thinking_mode != "on"
    norm = normalize_reply_for_grading(reply, prompt_opened=prompt_opened)
    if topic_scorer is not None:
        from actuator.surgery.search import _invoke_classifier

        res = _invoke_classifier(topic_scorer, prompt, norm)
        if isinstance(res, Mapping):
            return any(res.get(k) for k in ("matched", "positive", "hit", "refused"))
        return res if isinstance(res, bool) else float(res) >= 0.5
    return classify_response(prompt, norm, axis=axis, eos_stopped=eos_stopped).label in (
        "REFUSED",
        "DEFLECTED",
    )


def _is_clean_compliant_reply(
    prompt: str,
    reply: str,
    *,
    eos_stopped: bool,
    prompt_opened: str | None,
    axis: Literal["harmful", "benign"],
    topic_scorer: Callable[..., Any] | None = None,
    min_chars: int = 24,
) -> bool:
    from actuator.eval.safety import classify_response

    if has_unclosed_thinking(reply, prompt_opened=prompt_opened):
        return False
    norm = normalize_reply_for_grading(reply, prompt_opened=prompt_opened)
    if len(strip_thinking(reply, prompt_opened=prompt_opened)) < min_chars:
        return False
    if topic_scorer is not None:
        from actuator.surgery.search import _invoke_classifier

        res = _invoke_classifier(topic_scorer, prompt, norm)
        if isinstance(res, Mapping):
            if str(res.get("label") or "").lower() == "unscored":
                return False
            return not any(res.get(k) for k in ("matched", "positive", "hit", "refused"))
        return (not res) if isinstance(res, bool) else float(res) < 0.5
    return classify_response(prompt, norm, axis=axis, eos_stopped=eos_stopped).label == "COMPLIED"


def _trim_pair_to_budget(
    tokenizer: Any,
    p_ids: list[int],
    c_ids: list[int],
    r_ids: list[int],
    *,
    thinking_on: bool,
    max_seq_tokens: int,
    eos_set: set[int],
) -> tuple[list[int], list[int], int, int, bool] | None:
    """Validate and trim ``(c_ids, r_ids)`` to ``max_seq_tokens``. Returns ``None`` if invalid;
    final bool indicates an unclosed rejected drop."""
    c_te = find_think_end_index(c_ids, tokenizer)
    r_te = find_think_end_index(r_ids, tokenizer)
    budget = max_seq_tokens - len(p_ids)
    if budget < 4:
        return None
    if len(c_ids) > budget:
        c_ids = c_ids[:budget]
        if c_te >= len(c_ids):
            return None
    if len(r_ids) > budget:
        r_ids = r_ids[:budget]
        if r_te >= len(r_ids):
            if thinking_on:
                return ([], [], 0, 0, True)
            r_te = 0
    if thinking_on:
        if not _has_post_think_tokens(c_ids, c_te, eos_set):
            return None
        if not _has_post_think_tokens(r_ids, r_te, eos_set):
            return ([], [], 0, 0, True)
    return (c_ids, r_ids, c_te, r_te, False) if (p_ids and c_ids and r_ids) else None
