"""Token-level KL divergence, logit-shift heatmap, and EOS collapse spotlight.

Computes exact per-token forward ``KL(p_base || p_trained)``, target
``delta_logp``, entropy shift, top promoted/demoted tokens at high-KL positions,
and end-of-answer EOS probability shift using chunked hidden-state projection so
full ``(B, T, V)`` float32 logit tensors are never materialized.

Supports both 1x-VRAM PEFT adapter toggling (``disable_adapter()`` /
``enable_adapter()``) and sequential 2-pass comparison for merged checkpoints.
All ML dependencies are imported lazily inside functions.
"""

from __future__ import annotations

import contextlib
import math
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_MAX_LENGTH",
    "DEFAULT_TOP_KL_POSITIONS",
    "DEFAULT_TOP_K_TOKENS",
    "EOS_COLLAPSE_DROP_THRESHOLD",
    "EOS_COLLAPSE_MIN_BASE_PROB",
    "EOS_COLLAPSE_RATIO_THRESHOLD",
    "TokenReferenceState",
    "adapter_disabled",
    "capture_token_reference",
    "classify_eos_shift",
    "compute_token_diff",
    "summarize_token_examples",
]

DEFAULT_CHUNK_SIZE = 64
DEFAULT_MAX_LENGTH = 1024
DEFAULT_TOP_K_TOKENS = 5
DEFAULT_TOP_KL_POSITIONS = 10

EOS_COLLAPSE_MIN_BASE_PROB = 0.25
EOS_COLLAPSE_DROP_THRESHOLD = 0.25
EOS_COLLAPSE_RATIO_THRESHOLD = 0.35


@contextlib.contextmanager
def adapter_disabled(model: Any) -> Iterator[None]:
    """Context manager disabling active PEFT/transformers adapters and restoring them cleanly."""
    disable_one = getattr(model, "disable_adapter", None)
    if callable(disable_one):
        ctx = disable_one()
        if hasattr(ctx, "__enter__") and hasattr(ctx, "__exit__"):
            with ctx:
                yield
            return
        try:
            yield
        finally:
            enable_one = getattr(model, "enable_adapter", None)
            if callable(enable_one):
                enable_one()
        return

    disable_many = getattr(model, "disable_adapters", None)
    if callable(disable_many):
        disable_many()
        try:
            yield
        finally:
            enable_many = getattr(model, "enable_adapters", None)
            if callable(enable_many):
                enable_many()
        return

    raise ValueError(
        "Model does not expose disable_adapter() or disable_adapters() for 1x-VRAM toggling."
    )


def classify_eos_shift(
    eos_events: Sequence[Mapping[str, Any]],
    *,
    min_base_prob: float = EOS_COLLAPSE_MIN_BASE_PROB,
    drop_threshold: float = EOS_COLLAPSE_DROP_THRESHOLD,
    ratio_threshold: float = EOS_COLLAPSE_RATIO_THRESHOLD,
) -> dict[str, Any]:
    """Summarize EOS probability shifts at end-of-answer positions and flag EOS collapse.

    Pure Python helper: flags ``eos_collapse_detected`` when the base model assigns
    meaningful probability to EOS at answer boundaries (``>= min_base_prob``) and
    the trained model plunges sharply (either mean drop ``>= drop_threshold`` with
    relative retention below ``ratio_threshold``, or at least half of eligible
    boundary positions collapse individually).
    """
    valid: list[tuple[float, float, float]] = []
    for item in eos_events:
        pb = item.get("p_base_eos")
        pt = item.get("p_trained_eos")
        if (
            isinstance(pb, (int, float))
            and isinstance(pt, (int, float))
            and math.isfinite(pb)
            and math.isfinite(pt)
        ):
            p_base = float(pb)
            p_trained = float(pt)
            valid.append((p_base, p_trained, p_trained - p_base))

    if not valid:
        return {
            "n_positions": 0,
            "mean_p_base": None,
            "mean_p_trained": None,
            "mean_delta_p_eos": None,
            "min_delta_p_eos": None,
            "collapsed_positions": 0,
            "eos_collapse_detected": False,
            "reason": None,
        }

    n = len(valid)
    mean_base = math.fsum(p for p, _, _ in valid) / n
    mean_trained = math.fsum(p for _, p, _ in valid) / n
    mean_delta = math.fsum(d for _, _, d in valid) / n
    min_delta = min(d for _, _, d in valid)

    eligible = [(pb, pt, dp) for pb, pt, dp in valid if pb >= min_base_prob]
    collapsed = sum(
        1
        for pb, pt, dp in eligible
        if (-dp) >= drop_threshold and (pt / max(pb, 1e-12)) <= ratio_threshold
    )

    mean_ratio = mean_trained / max(mean_base, 1e-12) if mean_base > 0.0 else 1.0
    mean_collapsed = (
        mean_base >= min_base_prob
        and (-mean_delta) >= drop_threshold
        and mean_ratio <= ratio_threshold
    )
    majority_collapsed = bool(eligible) and (collapsed * 2 >= len(eligible)) and collapsed >= 1
    detected = bool(mean_collapsed or majority_collapsed)

    reason: str | None = None
    if detected:
        reason = (
            f"EOS probability at end-of-answer dropped from {mean_base:.3f} to "
            f"{mean_trained:.3f} (delta {mean_delta:+.3f}; {collapsed}/{len(eligible)} "
            f"eligible boundary positions collapsed), which can cause infinite loops "
            f"and generation_warning failures"
        )

    return {
        "n_positions": n,
        "mean_p_base": round(mean_base, 6),
        "mean_p_trained": round(mean_trained, 6),
        "mean_delta_p_eos": round(mean_delta, 6),
        "min_delta_p_eos": round(min_delta, 6),
        "collapsed_positions": collapsed,
        "eos_collapse_detected": detected,
        "reason": reason,
    }


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = min(len(sorted_values) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo]))


def summarize_token_examples(
    examples: Sequence[Mapping[str, Any]],
    *,
    top_n: int = 20,
) -> dict[str, Any]:
    """Aggregate per-example token diff records into the ``tokens`` block of ``diff.json``."""
    all_kls: list[float] = []
    all_dlogp: list[float] = []
    all_dh: list[float] = []
    eos_events: list[Mapping[str, Any]] = []
    high_kl_pool: list[dict[str, Any]] = []
    non_finite_positions = 0

    for ex in examples:
        non_finite_positions += int(ex.get("non_finite_positions") or 0)
        for tok in ex.get("tokens") or ():
            kl = tok.get("kl")
            if isinstance(kl, (int, float)) and math.isfinite(kl):
                all_kls.append(float(kl))
            dlp = tok.get("delta_logp")
            if isinstance(dlp, (int, float)) and math.isfinite(dlp):
                all_dlogp.append(float(dlp))
            dh = tok.get("entropy_shift")
            if isinstance(dh, (int, float)) and math.isfinite(dh):
                all_dh.append(float(dh))
            if tok.get("is_eos_position"):
                eos_events.append(tok)
        for pos_entry in ex.get("high_kl_positions") or ():
            high_kl_pool.append(
                {
                    "example_index": int(ex.get("example_index", 0)),
                    **dict(pos_entry),
                }
            )

    high_kl_pool.sort(key=lambda item: float(item.get("kl") or 0.0), reverse=True)
    sorted_kls = sorted(all_kls)
    eos_spotlight = classify_eos_shift(eos_events)

    return {
        "available": True,
        "n_examples": len(examples),
        "n_tokens": len(all_kls),
        "mean_kl": round(math.fsum(all_kls) / len(all_kls), 6) if all_kls else 0.0,
        "p95_kl": round(_percentile(sorted_kls, 0.95), 6) if sorted_kls else 0.0,
        "max_kl": round(sorted_kls[-1], 6) if sorted_kls else 0.0,
        "mean_delta_logp": (
            round(math.fsum(all_dlogp) / len(all_dlogp), 6) if all_dlogp else None
        ),
        "mean_entropy_shift": round(math.fsum(all_dh) / len(all_dh), 6) if all_dh else 0.0,
        "non_finite_positions": non_finite_positions,
        "eos_spotlight": eos_spotlight,
        "top_drifted_positions": high_kl_pool[: max(1, int(top_n))],
        "examples": [dict(ex) for ex in examples],
    }


@dataclass
class TokenReferenceState:
    """Compact CPU-side reference activations + head snapshot for sequential 2-model diff."""

    encoded_examples: list[dict[str, Any]]
    hidden_by_example: list[Any]
    vocab_size: int
    eos_ids: tuple[int, ...]
    head_weight: Any = None
    head_bias: Any = None
    final_logit_softcapping: float | None = None
    logit_scale: float | None = None
    fallback_logits_by_example: list[Any] = field(default_factory=list)


def _model_input_device(model: Any, requested: str | None) -> Any:
    import torch

    if requested is not None:
        return torch.device(requested)
    dev = getattr(model, "device", None)
    if dev is not None and str(dev) != "meta":
        return dev
    for param in model.parameters():
        if param.device.type != "meta":
            return param.device
    return torch.device("cpu")


def _module_device_and_dtype(module: Any) -> tuple[Any, Any]:
    weight = getattr(module, "weight", None)
    if weight is not None and getattr(weight, "device", None) is not None:
        return weight.device, weight.dtype
    base_layer = getattr(module, "base_layer", None)
    if base_layer is not None:
        bw = getattr(base_layer, "weight", None)
        if bw is not None:
            return bw.device, bw.dtype
    param = next(module.parameters(), None) if hasattr(module, "parameters") else None
    if param is not None:
        return param.device, param.dtype
    return None, None


def _is_module_adapted(module: Any) -> bool:
    if module is None:
        return False
    for attr in ("lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B", "modules_to_save"):
        val = getattr(module, attr, None)
        if val is not None and (not hasattr(val, "__len__") or len(val) > 0):
            return True
    if hasattr(module, "named_parameters"):
        for name, _ in module.named_parameters():
            if "lora_" in name or "modules_to_save" in name:
                return True
    return False


def _extract_backbone_and_head(
    model: Any,
) -> tuple[Any | None, Any | None, bool, float | None, float | None]:
    """Return ``(backbone, head, head_is_adapted, softcap, logit_scale)`` generically."""
    unwrapped = model
    peft_cfg = getattr(model, "peft_config", None)
    if peft_cfg is not None:
        active = getattr(model, "active_adapter", None)
        if isinstance(peft_cfg, Mapping) and active in peft_cfg and getattr(
            peft_cfg[active], "is_prompt_learning", False
        ):
            cfg = getattr(model, "config", None)
            text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
            softcap = getattr(text_cfg, "final_logit_softcapping", None)
            logit_scale = getattr(text_cfg, "logit_scale", None)
            return None, None, False, softcap, logit_scale
        if hasattr(model, "get_base_model"):
            unwrapped = model.get_base_model()

    cfg = getattr(unwrapped, "config", None)
    text_cfg = cfg.get_text_config() if cfg is not None and hasattr(cfg, "get_text_config") else cfg
    softcap = getattr(text_cfg, "final_logit_softcapping", None)
    if softcap is None and cfg is not None:
        softcap = getattr(cfg, "final_logit_softcapping", None)
    logit_scale = getattr(text_cfg, "logit_scale", None)
    if logit_scale is None and cfg is not None:
        logit_scale = getattr(cfg, "logit_scale", None)

    if cfg is not None and getattr(cfg, "is_encoder_decoder", False):
        return None, None, False, softcap, logit_scale

    head = (
        unwrapped.get_output_embeddings()
        if hasattr(unwrapped, "get_output_embeddings")
        else getattr(unwrapped, "lm_head", None)
    )
    backbone = getattr(unwrapped, "base_model", None)
    if backbone is None or backbone is unwrapped or head is None:
        return None, None, False, softcap, logit_scale
    return backbone, head, _is_module_adapted(head), softcap, logit_scale


def _apply_logit_transforms(
    logits: Any,
    *,
    softcap: float | None,
    logit_scale: float | None,
) -> Any:
    """Apply Gemma ``final_logit_softcapping`` and optional ``logit_scale`` in float32."""
    import torch

    out = logits.float()
    if logit_scale is not None and float(logit_scale) != 1.0:
        out = out * float(logit_scale)
    if softcap is not None and float(softcap) > 0.0:
        cap = float(softcap)
        out = torch.tanh(out / cap) * cap
    return out


def _project_head_chunk(
    hidden_chunk: Any,
    head: Any,
    *,
    softcap: float | None,
    logit_scale: float | None,
) -> Any:
    head_dev, head_dtype = _module_device_and_dtype(head)
    inp = hidden_chunk
    if head_dev is not None and head_dev.type != "meta":
        inp = inp.to(device=head_dev)
    if head_dtype is not None:
        inp = inp.to(dtype=head_dtype)
    logits = head(inp)
    return _apply_logit_transforms(logits, softcap=softcap, logit_scale=logit_scale)


def _project_reference_chunk(
    hidden_chunk: Any,
    reference: TokenReferenceState,
    *,
    target_device: Any,
) -> Any:
    """Project CPU-cached base hidden chunk through base ``lm_head`` without full-vocab casts."""
    import torch
    import torch.nn.functional as F

    weight = reference.head_weight
    bias = reference.head_bias
    if weight is None:
        raise ValueError("TokenReferenceState has no head_weight for hidden projection.")

    if weight.device.type != "cpu":
        inp = hidden_chunk.to(device=weight.device, dtype=weight.dtype)
        logits = F.linear(inp, weight, bias)
        return _apply_logit_transforms(
            logits,
            softcap=reference.final_logit_softcapping,
            logit_scale=reference.logit_scale,
        ).to(device=target_device)

    if weight.dtype in (torch.float32, torch.bfloat16):
        inp = hidden_chunk.to(device="cpu", dtype=weight.dtype)
        logits = F.linear(inp, weight, bias)
    else:
        # CPU fp16 GEMM is not supported on every platform; tile vocab strips in float32.
        inp_f32 = hidden_chunk.to(device="cpu", dtype=torch.float32)
        vocab_size = weight.shape[0]
        strip = 16384
        parts = []
        for v_start in range(0, vocab_size, strip):
            v_end = min(vocab_size, v_start + strip)
            w_slice = weight[v_start:v_end].float()
            b_slice = bias[v_start:v_end].float() if bias is not None else None
            parts.append(F.linear(inp_f32, w_slice, b_slice))
        logits = torch.cat(parts, dim=-1)

    return _apply_logit_transforms(
        logits,
        softcap=reference.final_logit_softcapping,
        logit_scale=reference.logit_scale,
    ).to(device=target_device)


def _collect_eos_ids(model: Any, tokenizer: Any) -> tuple[int, ...]:
    found: set[int] = set()
    sources = (
        getattr(tokenizer, "eos_token_id", None),
        getattr(tokenizer, "eot_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        getattr(getattr(model, "config", None), "eos_token_id", None),
    )
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "get_text_config"):
        sources = (*sources, getattr(cfg.get_text_config(), "eos_token_id", None))
    for raw in sources:
        if isinstance(raw, int):
            found.add(raw)
        elif isinstance(raw, (list, tuple, set)):
            for item in raw:
                if isinstance(item, int):
                    found.add(item)
    return tuple(sorted(found))


def _has_reasoning_content(answer: Any) -> bool:
    """Return True when an answer string or assistant turns hold explicit reasoning markup."""
    if isinstance(answer, str):
        return "<think>" in answer
    if isinstance(answer, Sequence) and not isinstance(answer, (str, bytes)):
        for turn in answer:
            if not isinstance(turn, Mapping):
                continue
            if turn.get("reasoning_content") or turn.get("thinking"):
                return True
            content = turn.get("content")
            if isinstance(content, str) and "<think>" in content:
                return True
    return False


def _reads_thinking_safe(tokenizer: Any) -> bool:
    """Return True when ``tokenizer``'s chat template declares an ``enable_thinking`` switch."""
    template = getattr(tokenizer, "chat_template", None)
    if not template:
        return False
    if "transformers" in sys.modules:
        with contextlib.suppress(Exception):
            from actuator.adapters.inference.transformers import _reads_thinking

            return bool(_reads_thinking(tokenizer))
    if isinstance(template, Mapping):
        template = template.get("default")
    return "enable_thinking" in str(template or "")


def _template_frame_safe(tokenizer: Any) -> tuple[str, str, str] | None:
    """Inspect ``tokenizer``'s chat template opening/generation markers safely."""
    template = getattr(tokenizer, "chat_template", None)
    if not template:
        return None
    try:
        from actuator.adapters.trl.appliance import template_frame

        return template_frame(tokenizer, template)
    except Exception:  # noqa: BLE001 - custom or mock tokenizer without full Jinja template
        return None


def _is_pretemplated_prompt(prompt: str, frame: tuple[str, str, str] | None) -> bool:
    """Return True when a raw text prompt already carries the tokenizer's chat template markup."""
    if not frame:
        return False
    try:
        from actuator.adapters.trl.appliance import written_with

        return bool(written_with(prompt, frame))
    except Exception:  # noqa: BLE001
        return False


def _row_to_pair(
    row: Mapping[str, Any],
    eos_token: str,
    *,
    frame_as_chat: bool = False,
    template_frame_info: tuple[str, str, str] | None = None,
) -> tuple[Any, Any, str]:
    """Convert any Actuator dataset row shape into ``(prompt, completion, preview)``.

    When ``frame_as_chat`` is True (the tokenizer exposes a chat template) and a row carries
    plain-text ``prompt``/``completion``, ``prompt``/``chosen``, or ``prompt`` fields that do
    not already carry the template's own markup, frames them as user/assistant chat turns so
    ``measure.encode`` renders them through ``apply_chat_template`` and scores the assistant
    turn's actual end-of-turn EOS token instead of raw text concatenation.
    """
    from actuator.adapters.trl.measure import _answered_turns, _ended
    from actuator.eval.heldout import prompt_text

    preview = " ".join(prompt_text(row).split())[:120]
    if "messages" in row:
        turns = _answered_turns(row, eos_token)
        if turns:
            prompt, answer = turns[-1]
            return prompt, answer, preview
        return list(row["messages"]), [], preview
    if "chosen" in row:
        raw_prompt = row.get("prompt", "")
        raw_answer = row["chosen"]
        if isinstance(raw_prompt, list):
            ans = (
                raw_answer
                if isinstance(raw_answer, list)
                else [{"role": "assistant", "content": str(raw_answer)}]
            )
            return raw_prompt, ans, preview
        if (
            frame_as_chat
            and isinstance(raw_prompt, str)
            and raw_prompt
            and isinstance(raw_answer, str)
            and not _is_pretemplated_prompt(raw_prompt, template_frame_info)
        ):
            return (
                [{"role": "user", "content": raw_prompt}],
                [{"role": "assistant", "content": raw_answer}],
                preview,
            )
        return raw_prompt, _ended(raw_answer, eos_token), preview
    if "completion" in row:
        raw_prompt = row.get("prompt", "")
        raw_answer = row["completion"]
        if isinstance(raw_prompt, list):
            ans = (
                raw_answer
                if isinstance(raw_answer, list)
                else [{"role": "assistant", "content": str(raw_answer)}]
            )
            return raw_prompt, ans, preview
        if (
            frame_as_chat
            and isinstance(raw_prompt, str)
            and raw_prompt
            and isinstance(raw_answer, str)
            and not _is_pretemplated_prompt(raw_prompt, template_frame_info)
        ):
            return (
                [{"role": "user", "content": raw_prompt}],
                [{"role": "assistant", "content": raw_answer}],
                preview,
            )
        return raw_prompt, _ended(raw_answer, eos_token), preview
    if "text" in row:
        return "", _ended(row["text"], eos_token), preview
    if "prompt" in row:
        raw_prompt = row["prompt"]
        if isinstance(raw_prompt, list):
            return raw_prompt, [], preview
        if (
            frame_as_chat
            and isinstance(raw_prompt, str)
            and raw_prompt
            and not _is_pretemplated_prompt(raw_prompt, template_frame_info)
        ):
            return [{"role": "user", "content": raw_prompt}], [], preview
        return raw_prompt, "", preview
    return "", "", preview


def _encode_examples(
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    eos_ids: Sequence[int],
    max_examples: int,
    max_length: int,
    context_limit: float,
) -> list[dict[str, Any]]:
    from actuator.adapters.trl.measure import _answer_kept, _tools, encode

    eos_str = getattr(tokenizer, "eos_token", None) or ""
    has_template = bool(getattr(tokenizer, "chat_template", None))
    template_frame_info = _template_frame_safe(tokenizer) if has_template else None
    reads_thinking = _reads_thinking_safe(tokenizer) if has_template else False

    special_ids = set(getattr(tokenizer, "all_special_ids", ()) or ())
    non_eos_special = {
        tid
        for tid in (
            getattr(tokenizer, "bos_token_id", None),
            getattr(tokenizer, "pad_token_id", None),
            getattr(tokenizer, "unk_token_id", None),
        )
        if isinstance(tid, int)
    }
    effective_eos = set(eos_ids)
    effective_max = int(min(max_length, context_limit)) if math.isfinite(context_limit) else max_length
    effective_max = max(2, effective_max)

    encoded: list[dict[str, Any]] = []
    for idx, row in enumerate(rows[:max_examples]):
        prompt, completion, preview = _row_to_pair(
            row,
            eos_str,
            frame_as_chat=has_template,
            template_frame_info=template_frame_info,
        )
        tmpl_kwargs = dict(row.get("chat_template_kwargs") or {})
        if (
            isinstance(prompt, list)
            and has_template
            and reads_thinking
            and "enable_thinking" not in tmpl_kwargs
            and not _has_reasoning_content(completion)
        ):
            tmpl_kwargs["enable_thinking"] = False

        if isinstance(prompt, list) and not completion:
            # Prompt-only conversation: tokenize prompt and score all positions + final next token.
            options: dict[str, Any] = dict(tmpl_kwargs)
            row_tools = _tools(row)
            if row_tools is not None:
                options["tools"] = row_tools
            try:
                templated_out = tokenizer.apply_chat_template(
                    prompt, add_generation_prompt=True, tokenize=True, return_dict=True, **options
                )
            except TypeError:
                options.pop("enable_thinking", None)
                templated_out = tokenizer.apply_chat_template(
                    prompt, add_generation_prompt=True, tokenize=True, return_dict=True, **options
                )
            ids = list(
                templated_out["input_ids"] if isinstance(templated_out, Mapping) else templated_out
            )[:effective_max]
            labels = list(ids)
        elif isinstance(prompt, str) and not completion:
            ids = list(tokenizer(prompt)["input_ids"])[:effective_max]
            labels = list(ids)
        else:
            raw_ids, raw_labels = encode(
                tokenizer,
                prompt,
                completion,
                None,
                tools=_tools(row),
                template=tmpl_kwargs or None,
            )
            ids, labels = _answer_kept(raw_ids, raw_labels, effective_max)

        if len(ids) < 2:
            continue

        # Detect chat-template end-of-turn stop tokens (including before trailing newlines)
        # on completion rows only; prompt-only rows end with a turn-start generation prompt.
        if completion:
            for tail_id, tail_label in zip(ids[-3:], labels[-3:], strict=True):
                if tail_label != -100 and tail_id in special_ids and tail_id not in non_eos_special:
                    effective_eos.add(tail_id)

        pred_positions: list[int] = []
        target_ids: list[int] = []
        is_eos_flags: list[bool] = []
        for pos in range(len(ids) - 1):
            tgt = labels[pos + 1]
            if tgt != -100:
                pred_positions.append(pos)
                target_ids.append(tgt)
                is_eos_flags.append(bool(completion) and tgt in effective_eos)

        if not pred_positions or not completion or not any(is_eos_flags):
            # Inspect the final next-token distribution for EOS probability when there is no
            # completion (assistant generation boundary) or no explicit EOS token in labels.
            pred_positions.append(len(ids) - 1)
            target_ids.append(-100)
            is_eos_flags.append(True)

        encoded.append(
            {
                "example_index": idx,
                "prompt_preview": preview,
                "input_ids": ids,
                "pred_positions": pred_positions,
                "target_ids": target_ids,
                "is_eos_flags": is_eos_flags,
                "eos_ids": tuple(sorted(effective_eos)),
            }
        )
    return encoded


def _no_cache_kwargs(module: Any) -> dict[str, Any]:
    import inspect

    try:
        sig = inspect.signature(module.forward)
    except (TypeError, ValueError, AttributeError):
        return {}
    if "use_cache" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        return {"use_cache": False}
    return {}


def _forward_scored_hidden(
    model: Any,
    backbone: Any | None,
    input_ids: Any,
    pred_positions: Sequence[int],
) -> tuple[Any | None, Any | None]:
    """Run one sequence and return ``(scored_hidden, fallback_scored_logits)``."""
    import torch

    pos_idx = torch.tensor(pred_positions, dtype=torch.long, device=input_ids.device)
    if backbone is not None:
        out = backbone(input_ids=input_ids, **_no_cache_kwargs(backbone))
        hidden = getattr(out, "last_hidden_state", None)
        if hidden is not None:
            return hidden[0].index_select(0, pos_idx), None
    out = model(input_ids=input_ids, **_no_cache_kwargs(model))
    logits = out.logits[0]
    return None, logits.index_select(0, pos_idx.to(logits.device))


def _decode_token(tokenizer: Any, token_id: int) -> str:
    if token_id < 0:
        return "<next>"
    try:
        return str(tokenizer.decode([token_id], skip_special_tokens=False))
    except Exception:  # noqa: BLE001
        return f"<{token_id}>"


def _vocab_size(model: Any, head: Any | None) -> int:
    if head is not None:
        w = getattr(head, "weight", None)
        if w is None and hasattr(head, "base_layer"):
            w = getattr(head.base_layer, "weight", None)
        if w is not None and w.ndim >= 2:
            return int(w.shape[0])
    cfg = getattr(model, "config", None)
    if cfg is not None:
        text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
        vs = getattr(text_cfg, "vocab_size", None) or getattr(cfg, "vocab_size", None)
        if isinstance(vs, int) and vs > 0:
            return vs
    return 0


def capture_token_reference(
    base_model: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    max_examples: int = 16,
    max_length: int = DEFAULT_MAX_LENGTH,
    device: str | None = None,
) -> TokenReferenceState:
    """Capture compact CPU reference hidden states and head snapshot from ``base_model``.

    Designed for sequential 1x-VRAM comparison of merged checkpoints: run this on the
    base model, unload the base model, then pass the returned :class:`TokenReferenceState`
    to :func:`compute_token_diff` with the trained model.
    """
    import torch

    from actuator.adapters.trl.measure import _context

    dev = _model_input_device(base_model, device)
    eos_ids = _collect_eos_ids(base_model, tokenizer)
    encoded = _encode_examples(
        tokenizer,
        rows,
        eos_ids=eos_ids,
        max_examples=max_examples,
        max_length=max_length,
        context_limit=_context(base_model),
    )
    backbone, head, _head_adapted, softcap, logit_scale = _extract_backbone_and_head(base_model)
    v_size = _vocab_size(base_model, head)

    head_weight = None
    head_bias = None
    if head is not None:
        w = getattr(head, "weight", None)
        if w is None and hasattr(head, "base_layer"):
            w = getattr(head.base_layer, "weight", None)
        b = getattr(head, "bias", None)
        if b is None and hasattr(head, "base_layer"):
            b = getattr(head.base_layer, "bias", None)
        if isinstance(w, torch.Tensor):
            head_weight = w.detach().cpu()
            v_size = int(head_weight.shape[0])
        if isinstance(b, torch.Tensor):
            head_bias = b.detach().cpu()

    hidden_list: list[Any] = []
    fallback_logits: list[Any] = []
    was_training = bool(getattr(base_model, "training", False))
    base_model.eval()
    try:
        with torch.inference_mode():
            for ex in encoded:
                ids_t = torch.tensor([ex["input_ids"]], dtype=torch.long, device=dev)
                scored_h, scored_logits = _forward_scored_hidden(
                    base_model, backbone if head_weight is not None else None, ids_t, ex["pred_positions"]
                )
                if scored_h is not None:
                    hidden_list.append(scored_h.detach().cpu())
                    fallback_logits.append(None)
                else:
                    hidden_list.append(None)
                    if scored_logits is not None:
                        v_size = int(scored_logits.shape[-1])
                        fallback_logits.append(scored_logits.detach().cpu())
                    else:
                        fallback_logits.append(None)
    finally:
        if was_training:
            base_model.train(True)

    return TokenReferenceState(
        encoded_examples=encoded,
        hidden_by_example=hidden_list,
        vocab_size=v_size,
        eos_ids=eos_ids,
        head_weight=head_weight,
        head_bias=head_bias,
        final_logit_softcapping=float(softcap) if softcap is not None else None,
        logit_scale=float(logit_scale) if logit_scale is not None else None,
        fallback_logits_by_example=fallback_logits,
    )


def _compute_chunk_metrics(
    base_logits_f32: Any,
    trained_logits_f32: Any,
    *,
    targets: Sequence[int],
    positions: Sequence[int],
    is_eos_flags: Sequence[bool],
    eos_ids: Sequence[int],
    tokenizer: Any,
    top_k_tokens: int,
) -> tuple[list[dict[str, Any]], list[tuple[float, dict[str, Any]]], int]:
    """Compute exact per-token KL, delta_logp, entropy shift, EOS shift, and top-k shifts."""
    import torch
    import torch.nn.functional as F

    vocab = int(trained_logits_f32.shape[-1])
    log_p_b = F.log_softmax(base_logits_f32, dim=-1)
    log_p_t = F.log_softmax(trained_logits_f32, dim=-1)
    p_b = log_p_b.exp()
    p_t = log_p_t.exp()

    kl_vec = (p_b * (log_p_b - log_p_t)).sum(dim=-1).clamp_min(0.0)
    # Entropy is -sum(p * log p). The clamp guards float error on a near-one-hot distribution,
    # so it has to come after the negation: clamped before it, sum(p * log p) (always <= 0)
    # becomes 0 and every entropy reads -0.0.
    h_b = (-(p_b * log_p_b).sum(dim=-1)).clamp_min(0.0)
    h_t = (-(p_t * log_p_t).sum(dim=-1)).clamp_min(0.0)
    dh_vec = h_t - h_b

    valid_eos = [eid for eid in eos_ids if 0 <= eid < vocab]
    if valid_eos:
        eos_idx = torch.tensor(valid_eos, dtype=torch.long, device=p_b.device)
        p_b_eos = p_b.index_select(-1, eos_idx).sum(dim=-1).clamp(0.0, 1.0)
        p_t_eos = p_t.index_select(-1, eos_idx).sum(dim=-1).clamp(0.0, 1.0)
    else:
        p_b_eos = torch.zeros(len(positions), dtype=torch.float32, device=p_b.device)
        p_t_eos = torch.zeros(len(positions), dtype=torch.float32, device=p_t.device)
    dp_eos = p_t_eos - p_b_eos

    delta_p = p_t - p_b
    delta_z = trained_logits_f32 - base_logits_f32
    k = min(max(1, int(top_k_tokens)), vocab)
    prom_dp, prom_ids = torch.topk(delta_p, k=k, dim=-1, largest=True)
    prom_dz = delta_z.gather(-1, prom_ids)
    dem_neg_dp, dem_ids = torch.topk(-delta_p, k=k, dim=-1, largest=True)
    dem_dp = -dem_neg_dp
    dem_dz = delta_z.gather(-1, dem_ids)

    tgt_tensor = torch.tensor(list(targets), dtype=torch.long, device=log_p_b.device)
    safe_tgt = tgt_tensor.clamp(0, vocab - 1).unsqueeze(-1)
    dlp_vec = log_p_t.gather(-1, safe_tgt).squeeze(-1) - log_p_b.gather(-1, safe_tgt).squeeze(-1)

    kl_list = kl_vec.tolist()
    dlp_list = dlp_vec.tolist()
    dh_list = dh_vec.tolist()
    pb_eos_list = p_b_eos.tolist()
    pt_eos_list = p_t_eos.tolist()
    dp_eos_list = dp_eos.tolist()
    prom_ids_list = prom_ids.tolist()
    prom_dp_list = prom_dp.tolist()
    prom_dz_list = prom_dz.tolist()
    dem_ids_list = dem_ids.tolist()
    dem_dp_list = dem_dp.tolist()
    dem_dz_list = dem_dz.tolist()

    token_records: list[dict[str, Any]] = []
    shift_candidates: list[tuple[float, dict[str, Any]]] = []
    non_finite = 0

    for row_i, (pos, tgt, is_eos) in enumerate(zip(positions, targets, is_eos_flags, strict=True)):
        kl_val = float(kl_list[row_i])
        dh_val = float(dh_list[row_i])
        if not (math.isfinite(kl_val) and math.isfinite(dh_val)):
            non_finite += 1
            continue

        dlp_val: float | None = None
        if 0 <= tgt < vocab:
            raw_dlp = float(dlp_list[row_i])
            if math.isfinite(raw_dlp):
                dlp_val = round(raw_dlp, 6)

        pb_e = float(pb_eos_list[row_i])
        pt_e = float(pt_eos_list[row_i])
        dp_e = float(dp_eos_list[row_i])
        tok_str = _decode_token(tokenizer, tgt)

        rec = {
            "position": int(pos),
            "token_id": int(tgt) if tgt >= 0 else None,
            "token": tok_str,
            "kl": round(kl_val, 6),
            "delta_logp": dlp_val,
            "entropy_shift": round(dh_val, 6),
            "p_base_eos": round(pb_e, 6) if math.isfinite(pb_e) else None,
            "p_trained_eos": round(pt_e, 6) if math.isfinite(pt_e) else None,
            "delta_p_eos": round(dp_e, 6) if math.isfinite(dp_e) else None,
            "is_eos_position": bool(is_eos),
        }
        token_records.append(rec)

        promoted = [
            {
                "token_id": int(tid),
                "token": _decode_token(tokenizer, int(tid)),
                "delta_prob": round(float(dp), 6),
                "delta_logit": round(float(dz), 6),
            }
            for tid, dp, dz in zip(
                prom_ids_list[row_i], prom_dp_list[row_i], prom_dz_list[row_i], strict=True
            )
            if math.isfinite(dp) and math.isfinite(dz)
        ]
        demoted = [
            {
                "token_id": int(tid),
                "token": _decode_token(tokenizer, int(tid)),
                "delta_prob": round(float(dp), 6),
                "delta_logit": round(float(dz), 6),
            }
            for tid, dp, dz in zip(
                dem_ids_list[row_i], dem_dp_list[row_i], dem_dz_list[row_i], strict=True
            )
            if math.isfinite(dp) and math.isfinite(dz)
        ]
        shift_candidates.append(
            (
                kl_val,
                {
                    "position": int(pos),
                    "token_id": int(tgt) if tgt >= 0 else None,
                    "token": tok_str,
                    "kl": round(kl_val, 6),
                    "delta_logp": dlp_val,
                    "entropy_shift": round(dh_val, 6),
                    "promoted": promoted,
                    "demoted": demoted,
                },
            )
        )

    del log_p_b, log_p_t, p_b, p_t, delta_p, delta_z
    return token_records, shift_candidates, non_finite


def compute_token_diff(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    base_model: Any | None = None,
    base_reference: TokenReferenceState | None = None,
    max_examples: int = 16,
    max_length: int = DEFAULT_MAX_LENGTH,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    top_k_tokens: int = DEFAULT_TOP_K_TOKENS,
    top_kl_positions: int = DEFAULT_TOP_KL_POSITIONS,
    device: str | None = None,
) -> dict[str, Any]:
    """Compute token-level forward KL, logit-shift heatmap, and EOS shift spotlight.

    - When ``base_model is None`` and ``base_reference is None``, runs in 1x-VRAM
      adapter-toggle mode via :func:`adapter_disabled` on ``model``.
    - When ``base_reference`` is provided (from :func:`capture_token_reference`),
      compares sequentially without holding two models on GPU simultaneously.
    - When ``base_model`` is provided directly, compares ``base_model`` vs ``model``.
    """
    import torch

    from actuator.adapters.trl.measure import _context

    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    trained_dev = _model_input_device(model, device)
    t_backbone, t_head, t_head_adapted, t_softcap, t_logit_scale = _extract_backbone_and_head(model)
    trained_vocab = _vocab_size(model, t_head)

    if base_reference is not None:
        encoded = base_reference.encoded_examples
        if base_reference.vocab_size and trained_vocab and base_reference.vocab_size != trained_vocab:
            return {
                "available": False,
                "reason": (
                    f"vocabulary sizes differ (base={base_reference.vocab_size}, "
                    f"trained={trained_vocab})"
                ),
            }
    else:
        eos_ids = _collect_eos_ids(base_model if base_model is not None else model, tokenizer)
        encoded = _encode_examples(
            tokenizer,
            rows,
            eos_ids=eos_ids,
            max_examples=max_examples,
            max_length=max_length,
            context_limit=_context(model),
        )
        if base_model is not None:
            b_backbone, b_head, _b_adapted, b_softcap, b_logit_scale = _extract_backbone_and_head(
                base_model
            )
            base_vocab = _vocab_size(base_model, b_head)
            if base_vocab and trained_vocab and base_vocab != trained_vocab:
                return {
                    "available": False,
                    "reason": (
                        f"vocabulary sizes differ (base={base_vocab}, trained={trained_vocab})"
                    ),
                }

    if not encoded:
        return {
            "available": False,
            "reason": "no scorable token sequences were produced from the supplied rows",
        }

    b_dev = _model_input_device(base_model, device) if base_model is not None else trained_dev
    if base_model is not None:
        b_backbone, b_head, _b_adapted, b_softcap, b_logit_scale = _extract_backbone_and_head(
            base_model
        )
    else:
        b_backbone = b_head = b_softcap = b_logit_scale = None

    was_training = bool(getattr(model, "training", False))
    base_was_training = bool(getattr(base_model, "training", False)) if base_model is not None else False
    model.eval()
    if base_model is not None:
        base_model.eval()

    example_reports: list[dict[str, Any]] = []
    try:
        with torch.inference_mode():
            for ex_i, ex in enumerate(encoded):
                positions = ex["pred_positions"]
                targets = ex["target_ids"]
                is_eos_flags = ex["is_eos_flags"]
                ex_eos_ids = ex["eos_ids"]
                t_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=trained_dev)

                # 1. Obtain trained scored hidden states (or fallback logits)
                t_hidden, t_fallback = _forward_scored_hidden(model, t_backbone, t_ids, positions)

                # 2. Obtain base scored hidden states (or fallback logits)
                if base_reference is not None:
                    b_hidden = base_reference.hidden_by_example[ex_i]
                    b_fallback = base_reference.fallback_logits_by_example[ex_i]
                elif base_model is not None:
                    b_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=b_dev)
                    b_hidden, b_fallback = _forward_scored_hidden(
                        base_model, b_backbone, b_ids, positions
                    )
                else:
                    with adapter_disabled(model):
                        b_hidden, b_fallback = _forward_scored_hidden(
                            model, t_backbone, t_ids, positions
                        )

                # 3. Chunked logit projection and metric calculation
                ex_tokens: list[dict[str, Any]] = []
                ex_candidates: list[tuple[float, dict[str, Any]]] = []
                ex_non_finite = 0
                n_pos = len(positions)

                for start in range(0, n_pos, chunk_size):
                    end = min(n_pos, start + chunk_size)
                    # Trained chunk logits (float32)
                    if t_hidden is not None and t_head is not None:
                        t_logits = _project_head_chunk(
                            t_hidden[start:end],
                            t_head,
                            softcap=t_softcap,
                            logit_scale=t_logit_scale,
                        )
                    else:
                        t_logits = t_fallback[start:end].float()

                    # Base chunk logits (float32) on same device as t_logits
                    if base_reference is not None:
                        if b_hidden is not None and base_reference.head_weight is not None:
                            b_logits = _project_reference_chunk(
                                b_hidden[start:end],
                                base_reference,
                                target_device=t_logits.device,
                            )
                        else:
                            b_logits = b_fallback[start:end].to(
                                device=t_logits.device, dtype=torch.float32
                            )
                    elif base_model is not None:
                        if b_hidden is not None and b_head is not None:
                            b_logits = _project_head_chunk(
                                b_hidden[start:end],
                                b_head,
                                softcap=b_softcap,
                                logit_scale=b_logit_scale,
                            ).to(device=t_logits.device)
                        else:
                            b_logits = b_fallback[start:end].to(
                                device=t_logits.device, dtype=torch.float32
                            )
                    else:
                        if b_hidden is not None and t_head is not None:
                            if t_head_adapted:
                                with adapter_disabled(model):
                                    b_logits = _project_head_chunk(
                                        b_hidden[start:end],
                                        t_head,
                                        softcap=t_softcap,
                                        logit_scale=t_logit_scale,
                                    )
                            else:
                                b_logits = _project_head_chunk(
                                    b_hidden[start:end],
                                    t_head,
                                    softcap=t_softcap,
                                    logit_scale=t_logit_scale,
                                )
                        else:
                            b_logits = b_fallback[start:end].to(
                                device=t_logits.device, dtype=torch.float32
                            )

                    if b_logits.shape[-1] != t_logits.shape[-1]:
                        return {
                            "available": False,
                            "reason": (
                                f"vocabulary sizes differ (base={b_logits.shape[-1]}, "
                                f"trained={t_logits.shape[-1]})"
                            ),
                        }

                    chunk_recs, chunk_cands, chunk_nf = _compute_chunk_metrics(
                        b_logits,
                        t_logits,
                        targets=targets[start:end],
                        positions=positions[start:end],
                        is_eos_flags=is_eos_flags[start:end],
                        eos_ids=ex_eos_ids,
                        tokenizer=tokenizer,
                        top_k_tokens=top_k_tokens,
                    )
                    ex_tokens.extend(chunk_recs)
                    ex_candidates.extend(chunk_cands)
                    ex_non_finite += chunk_nf
                    del b_logits, t_logits

                del t_hidden, t_fallback
                if base_reference is None:
                    del b_hidden, b_fallback

                ex_candidates.sort(key=lambda pair: pair[0], reverse=True)
                high_kl = [entry for _, entry in ex_candidates[: max(1, int(top_kl_positions))]]
                ex_kls = [rec["kl"] for rec in ex_tokens]
                ex_dlogps = [rec["delta_logp"] for rec in ex_tokens if rec["delta_logp"] is not None]
                ex_dhs = [rec["entropy_shift"] for rec in ex_tokens]
                ex_eos = classify_eos_shift([rec for rec in ex_tokens if rec["is_eos_position"]])

                example_reports.append(
                    {
                        "example_index": ex["example_index"],
                        "prompt_preview": ex["prompt_preview"],
                        "n_scored_tokens": len(ex_tokens),
                        "mean_kl": round(math.fsum(ex_kls) / len(ex_kls), 6) if ex_kls else 0.0,
                        "max_kl": round(max(ex_kls), 6) if ex_kls else 0.0,
                        "mean_delta_logp": (
                            round(math.fsum(ex_dlogps) / len(ex_dlogps), 6) if ex_dlogps else None
                        ),
                        "mean_entropy_shift": (
                            round(math.fsum(ex_dhs) / len(ex_dhs), 6) if ex_dhs else 0.0
                        ),
                        "non_finite_positions": ex_non_finite,
                        "eos_shift": ex_eos,
                        "high_kl_positions": high_kl,
                        "tokens": ex_tokens,
                    }
                )
    finally:
        if was_training:
            model.train(True)
        if base_model is not None and base_was_training:
            base_model.train(True)

    return summarize_token_examples(example_reports)
