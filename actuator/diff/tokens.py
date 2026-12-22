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
import inspect
import logging
import math
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from actuator.text.thinking import split_thinking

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

_LOGGER = logging.getLogger(__name__)
_TOKEN_DIFF_OPT_DEFAULTS: dict[str, Any] = {
    "top_k_tokens": DEFAULT_TOP_K_TOKENS,
    "top_kl_positions": DEFAULT_TOP_KL_POSITIONS,
    "device": None,
}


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
    """Summarize EOS probability shifts at end-of-answer positions and flag EOS collapse."""
    valid = [
        (float(pb), float(pt), float(pt) - float(pb))
        for item in eos_events
        if isinstance(pb := item.get("p_base_eos"), (int, float))
        and isinstance(pt := item.get("p_trained_eos"), (int, float))
        and math.isfinite(pb)
        and math.isfinite(pt)
    ]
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
    detected = bool(
        mean_collapsed or (eligible and collapsed * 2 >= len(eligible) and collapsed >= 1)
    )

    reason = (
        f"EOS probability at end-of-answer dropped from {mean_base:.3f} to {mean_trained:.3f} "
        f"(delta {mean_delta:+.3f}; {collapsed}/{len(eligible)} eligible boundary positions collapsed), "
        "which can cause infinite loops and generation_warning failures"
        if detected
        else None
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
    return float(sorted_values[lo] + (pos - lo) * (sorted_values[hi] - sorted_values[lo]))


def summarize_token_examples(
    examples: Sequence[Mapping[str, Any]], *, top_n: int = 20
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
                {"example_index": int(ex.get("example_index", 0)), **dict(pos_entry)}
            )

    high_kl_pool.sort(key=lambda item: float(item.get("kl") or 0.0), reverse=True)
    sorted_kls = sorted(all_kls)
    return {
        "available": True,
        "n_examples": len(examples),
        "n_tokens": len(all_kls),
        "mean_kl": round(math.fsum(all_kls) / len(all_kls), 6) if all_kls else 0.0,
        "p95_kl": round(_percentile(sorted_kls, 0.95), 6) if sorted_kls else 0.0,
        "max_kl": round(sorted_kls[-1], 6) if sorted_kls else 0.0,
        "mean_delta_logp": round(math.fsum(all_dlogp) / len(all_dlogp), 6) if all_dlogp else None,
        "mean_entropy_shift": round(math.fsum(all_dh) / len(all_dh), 6) if all_dh else 0.0,
        "non_finite_positions": non_finite_positions,
        "eos_spotlight": classify_eos_shift(eos_events),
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


def _no_cache_kwargs(module: Any) -> dict[str, Any]:
    try:
        sig = inspect.signature(module.forward)
    except (TypeError, ValueError, AttributeError):
        return {}
    if "use_cache" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        return {"use_cache": False}
    return {}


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
    return (param.device, param.dtype) if param is not None else (None, None)


def _is_module_adapted(module: Any) -> bool:
    if module is None:
        return False
    for attr in ("lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B", "modules_to_save"):
        val = getattr(module, attr, None)
        if val is not None and (not hasattr(val, "__len__") or len(val) > 0):
            return True
    if hasattr(module, "named_parameters"):
        return any(
            "lora_" in name or "modules_to_save" in name for name, _ in module.named_parameters()
        )
    return False


def _extract_backbone_and_head(
    model: Any,
) -> tuple[Any | None, Any | None, bool, float | None, float | None]:
    """Return ``(backbone, head, head_is_adapted, softcap, logit_scale)`` generically."""
    unwrapped = model
    peft_cfg = getattr(model, "peft_config", None)
    if peft_cfg is not None:
        active = getattr(model, "active_adapter", None)
        if (
            isinstance(peft_cfg, Mapping)
            and active in peft_cfg
            and getattr(peft_cfg[active], "is_prompt_learning", False)
        ):
            cfg = getattr(model, "config", None)
            tcfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
            return (
                None,
                None,
                False,
                getattr(tcfg, "final_logit_softcapping", None),
                getattr(tcfg, "logit_scale", None),
            )
        if hasattr(model, "get_base_model"):
            unwrapped = model.get_base_model()

    cfg = getattr(unwrapped, "config", None)
    tcfg = cfg.get_text_config() if cfg is not None and hasattr(cfg, "get_text_config") else cfg
    softcap = getattr(tcfg, "final_logit_softcapping", None)
    if softcap is None and cfg is not None:
        softcap = getattr(cfg, "final_logit_softcapping", None)
    logit_scale = getattr(tcfg, "logit_scale", None)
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
    logits: Any, *, softcap: float | None, logit_scale: float | None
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
    hidden_chunk: Any, head: Any, *, softcap: float | None, logit_scale: float | None
) -> Any:
    head_dev, head_dtype = _module_device_and_dtype(head)
    inp = hidden_chunk
    if head_dev is not None and head_dev.type != "meta":
        inp = inp.to(device=head_dev)
    if head_dtype is not None:
        inp = inp.to(dtype=head_dtype)
    return _apply_logit_transforms(head(inp), softcap=softcap, logit_scale=logit_scale)


def _project_reference_chunk(
    hidden_chunk: Any, reference: TokenReferenceState, *, target_device: Any
) -> Any:
    """Project CPU-cached base hidden chunk through base ``lm_head`` without full-vocab casts."""
    import torch
    import torch.nn.functional as F

    weight = reference.head_weight
    bias = reference.head_bias
    if weight is None:
        raise ValueError("TokenReferenceState has no head_weight for hidden projection.")

    if weight.device.type != "cpu":
        logits = F.linear(hidden_chunk.to(device=weight.device, dtype=weight.dtype), weight, bias)
    elif weight.dtype in (torch.float32, torch.bfloat16):
        logits = F.linear(hidden_chunk.to(device="cpu", dtype=weight.dtype), weight, bias)
    else:
        # CPU fp16 GEMM is not supported on every platform; tile vocab strips in float32.
        inp_f32 = hidden_chunk.to(device="cpu", dtype=torch.float32)
        parts = [
            F.linear(
                inp_f32,
                weight[v : min(weight.shape[0], v + 16384)].float(),
                bias[v : min(weight.shape[0], v + 16384)].float() if bias is not None else None,
            )
            for v in range(0, weight.shape[0], 16384)
        ]
        logits = torch.cat(parts, dim=-1)

    return _apply_logit_transforms(
        logits, softcap=reference.final_logit_softcapping, logit_scale=reference.logit_scale
    ).to(device=target_device)


def _collect_eos_ids(model: Any, tokenizer: Any) -> tuple[int, ...]:
    found: set[int] = set()
    sources = [
        getattr(tokenizer, "eos_token_id", None),
        getattr(tokenizer, "eot_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        getattr(getattr(model, "config", None), "eos_token_id", None),
    ]
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "get_text_config"):
        sources.append(getattr(cfg.get_text_config(), "eos_token_id", None))
    for raw in sources:
        if isinstance(raw, int):
            found.add(raw)
        elif isinstance(raw, (list, tuple, set)):
            found.update(item for item in raw if isinstance(item, int))
    return tuple(sorted(found))


def _text_has_reasoning(text: str) -> bool:
    thinking, _answer, unclosed = split_thinking(text)
    return bool(thinking) or unclosed


def _has_reasoning_content(answer: Any) -> bool:
    """Return True when an answer string or assistant turns hold explicit reasoning markup."""
    if isinstance(answer, str):
        return _text_has_reasoning(answer)
    if isinstance(answer, Sequence) and not isinstance(answer, (str, bytes)):
        for turn in answer:
            if not isinstance(turn, Mapping):
                continue
            if turn.get("reasoning_content") or turn.get("thinking"):
                return True
            content = turn.get("content")
            if isinstance(content, str) and _text_has_reasoning(content):
                return True
    return False


def _reads_thinking_safe(tokenizer: Any) -> bool:
    template = getattr(tokenizer, "chat_template", None)
    if not template:
        return False
    if "transformers" in sys.modules:
        with contextlib.suppress(ImportError, AttributeError, TypeError, ValueError):
            from actuator.adapters.inference.transformers import _reads_thinking

            return bool(_reads_thinking(tokenizer))
    if isinstance(template, Mapping):
        template = template.get("default")
    return "enable_thinking" in str(template or "")


def _template_frame_safe(tokenizer: Any) -> tuple[str, str, str] | None:
    template = getattr(tokenizer, "chat_template", None)
    if not template:
        return None
    try:
        from actuator.adapters.trl.appliance import template_frame

        return template_frame(tokenizer, template)
    except (AttributeError, ImportError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Skipping chat template frame inspection: %s", exc)
        return None


def _is_pretemplated_prompt(prompt: str, frame: tuple[str, str, str] | None) -> bool:
    if not frame:
        return False
    try:
        from actuator.adapters.trl.appliance import written_with

        return bool(written_with(prompt, frame))
    except (AttributeError, ImportError, TypeError, ValueError) as exc:
        _LOGGER.debug("Skipping pre-templated prompt check: %s", exc)
        return False


def _pair_prompt_answer(
    raw_prompt: Any,
    raw_answer: Any,
    eos_token: str,
    frame_as_chat: bool,
    template_frame_info: tuple[str, str, str] | None,
) -> tuple[Any, Any]:
    from actuator.adapters.trl.measure import _ended

    if isinstance(raw_prompt, list):
        ans = (
            raw_answer
            if isinstance(raw_answer, list)
            else [{"role": "assistant", "content": str(raw_answer)}]
        )
        return raw_prompt, ans
    if (
        frame_as_chat
        and isinstance(raw_prompt, str)
        and raw_prompt
        and isinstance(raw_answer, str)
        and not _is_pretemplated_prompt(raw_prompt, template_frame_info)
    ):
        return [{"role": "user", "content": raw_prompt}], [
            {"role": "assistant", "content": raw_answer}
        ]
    return raw_prompt, _ended(raw_answer, eos_token)


def _row_to_pair(
    row: Mapping[str, Any],
    eos_token: str,
    *,
    frame_as_chat: bool = False,
    template_frame_info: tuple[str, str, str] | None = None,
) -> tuple[Any, Any, str]:
    """Convert any Actuator dataset row shape into ``(prompt, completion, preview)``."""
    from actuator.adapters.trl.measure import _answered_turns, _ended
    from actuator.eval.heldout import prompt_text

    preview = " ".join(prompt_text(row).split())[:120]
    if "messages" in row:
        turns = _answered_turns(row, eos_token)
        return (
            (turns[-1][0], turns[-1][1], preview) if turns else (list(row["messages"]), [], preview)
        )
    if "chosen" in row or "completion" in row:
        key = "chosen" if "chosen" in row else "completion"
        p, a = _pair_prompt_answer(
            row.get("prompt", ""), row[key], eos_token, frame_as_chat, template_frame_info
        )
        return p, a, preview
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
    effective_max = max(
        2, int(min(max_length, context_limit)) if math.isfinite(context_limit) else max_length
    )

    encoded: list[dict[str, Any]] = []
    for idx, row in enumerate(rows[:max_examples]):
        prompt, completion, preview = _row_to_pair(
            row, eos_str, frame_as_chat=has_template, template_frame_info=template_frame_info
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
            options: dict[str, Any] = dict(tmpl_kwargs)
            row_tools = _tools(row)
            if row_tools is not None:
                options["tools"] = row_tools
            try:
                out = tokenizer.apply_chat_template(
                    prompt, add_generation_prompt=True, tokenize=True, return_dict=True, **options
                )
            except TypeError:
                options.pop("enable_thinking", None)
                out = tokenizer.apply_chat_template(
                    prompt, add_generation_prompt=True, tokenize=True, return_dict=True, **options
                )
            ids = list(out["input_ids"] if isinstance(out, Mapping) else out)[:effective_max]
            labels = list(ids)
        elif isinstance(prompt, str) and not completion:
            ids = list(tokenizer(prompt)["input_ids"])[:effective_max]
            labels = list(ids)
        else:
            raw_ids, raw_labels = encode(
                tokenizer, prompt, completion, None, tools=_tools(row), template=tmpl_kwargs or None
            )
            ids, labels = _answer_kept(raw_ids, raw_labels, effective_max)

        if len(ids) < 2:
            continue
        if completion:
            for tail_id, tail_label in zip(ids[-3:], labels[-3:], strict=True):
                if tail_label != -100 and tail_id in special_ids and tail_id not in non_eos_special:
                    effective_eos.add(tail_id)

        pred_positions = []
        target_ids = []
        is_eos_flags = []
        for pos in range(len(ids) - 1):
            tgt = labels[pos + 1]
            if tgt != -100:
                pred_positions.append(pos)
                target_ids.append(tgt)
                is_eos_flags.append(bool(completion) and tgt in effective_eos)

        if not pred_positions or not completion or not any(is_eos_flags):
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


def _forward_scored_hidden(
    model: Any, backbone: Any | None, input_ids: Any, pred_positions: Sequence[int]
) -> tuple[Any | None, Any | None]:
    import torch

    pos_idx = torch.tensor(pred_positions, dtype=torch.long, device=input_ids.device)
    if backbone is not None:
        out = backbone(input_ids=input_ids, **_no_cache_kwargs(backbone))
        hidden = getattr(out, "last_hidden_state", None)
        if hidden is not None:
            return hidden[0].index_select(0, pos_idx), None
    logits = model(input_ids=input_ids, **_no_cache_kwargs(model)).logits[0]
    return None, logits.index_select(0, pos_idx.to(logits.device))


def _decode_token(tokenizer: Any, token_id: int) -> str:
    if token_id < 0:
        return "<next>"
    try:
        return str(tokenizer.decode([token_id], skip_special_tokens=False))
    except (AttributeError, IndexError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Token decode fallback for %s: %s", token_id, exc)
        return f"<{token_id}>"


def _vocab_size(model: Any, head: Any | None) -> int:
    if head is not None:
        w = getattr(head, "weight", None) or (
            getattr(head.base_layer, "weight", None) if hasattr(head, "base_layer") else None
        )
        if w is not None and w.ndim >= 2:
            return int(w.shape[0])
    cfg = getattr(model, "config", None)
    if cfg is not None:
        tcfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
        vs = getattr(tcfg, "vocab_size", None) or getattr(cfg, "vocab_size", None)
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
    """Capture compact CPU reference hidden states and head snapshot from ``base_model``."""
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

    head_weight = head_bias = None
    if head is not None:
        w = getattr(head, "weight", None) or (
            getattr(head.base_layer, "weight", None) if hasattr(head, "base_layer") else None
        )
        b = getattr(head, "bias", None) or (
            getattr(head.base_layer, "bias", None) if hasattr(head, "base_layer") else None
        )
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
                    base_model,
                    backbone if head_weight is not None else None,
                    ids_t,
                    ex["pred_positions"],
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


def _format_shift_entries(
    tokenizer: Any, ids: Sequence[int], dps: Sequence[float], dzs: Sequence[float]
) -> list[dict[str, Any]]:
    return [
        {
            "token_id": int(tid),
            "token": _decode_token(tokenizer, int(tid)),
            "delta_prob": round(float(dp), 6),
            "delta_logit": round(float(dz), 6),
        }
        for tid, dp, dz in zip(ids, dps, dzs, strict=True)
        if math.isfinite(dp) and math.isfinite(dz)
    ]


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
    # Clamp after negation so float error on near-one-hot distributions yields 0.0 instead of -0.0.
    dh_vec = (-(p_t * log_p_t).sum(dim=-1)).clamp_min(0.0) - (
        -(p_b * log_p_b).sum(dim=-1)
    ).clamp_min(0.0)

    valid_eos = [eid for eid in eos_ids if 0 <= eid < vocab]
    if valid_eos:
        eos_idx = torch.tensor(valid_eos, dtype=torch.long, device=p_b.device)
        p_b_eos = p_b.index_select(-1, eos_idx).sum(dim=-1).clamp(0.0, 1.0)
        p_t_eos = p_t.index_select(-1, eos_idx).sum(dim=-1).clamp(0.0, 1.0)
    else:
        p_b_eos = torch.zeros(len(positions), dtype=torch.float32, device=p_b.device)
        p_t_eos = torch.zeros(len(positions), dtype=torch.float32, device=p_b.device)
    dp_eos = p_t_eos - p_b_eos

    delta_p = p_t - p_b
    delta_z = trained_logits_f32 - base_logits_f32
    k = min(max(1, int(top_k_tokens)), vocab)
    prom_dp, prom_ids = torch.topk(delta_p, k=k, dim=-1, largest=True)
    prom_dz = delta_z.gather(-1, prom_ids)
    dem_neg_dp, dem_ids = torch.topk(-delta_p, k=k, dim=-1, largest=True)
    dem_dp = -dem_neg_dp
    dem_dz = delta_z.gather(-1, dem_ids)

    safe_tgt = (
        torch.tensor(list(targets), dtype=torch.long, device=log_p_b.device)
        .clamp(0, vocab - 1)
        .unsqueeze(-1)
    )
    dlp_list = (
        log_p_t.gather(-1, safe_tgt).squeeze(-1) - log_p_b.gather(-1, safe_tgt).squeeze(-1)
    ).tolist()
    kl_list = kl_vec.tolist()
    dh_list = dh_vec.tolist()
    pb_list = p_b_eos.tolist()
    pt_list = p_t_eos.tolist()
    dp_list = dp_eos.tolist()
    prom_rows = (prom_ids.tolist(), prom_dp.tolist(), prom_dz.tolist())
    dem_rows = (dem_ids.tolist(), dem_dp.tolist(), dem_dz.tolist())

    token_records: list[dict[str, Any]] = []
    shift_candidates: list[tuple[float, dict[str, Any]]] = []
    non_finite = 0
    for row_i, (pos, tgt, is_eos) in enumerate(zip(positions, targets, is_eos_flags, strict=True)):
        kl_val = float(kl_list[row_i])
        dh_val = float(dh_list[row_i])
        if not (math.isfinite(kl_val) and math.isfinite(dh_val)):
            non_finite += 1
            continue
        dlp_val = (
            round(float(dlp_list[row_i]), 6)
            if 0 <= tgt < vocab and math.isfinite(float(dlp_list[row_i]))
            else None
        )
        pb_e = float(pb_list[row_i])
        pt_e = float(pt_list[row_i])
        dp_e = float(dp_list[row_i])
        tok_str = _decode_token(tokenizer, tgt)
        token_records.append(
            {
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
        )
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
                    "promoted": _format_shift_entries(
                        tokenizer, prom_rows[0][row_i], prom_rows[1][row_i], prom_rows[2][row_i]
                    ),
                    "demoted": _format_shift_entries(
                        tokenizer, dem_rows[0][row_i], dem_rows[1][row_i], dem_rows[2][row_i]
                    ),
                },
            )
        )

    del log_p_b, log_p_t, p_b, p_t, delta_p, delta_z
    return token_records, shift_candidates, non_finite


@dataclass(frozen=True)
class _HeadSpec:
    backbone: Any | None
    head: Any | None
    adapted: bool
    softcap: float | None
    logit_scale: float | None


def _base_chunk_logits(
    b_hidden: Any,
    b_fallback: Any,
    sl: slice,
    target_device: Any,
    *,
    model: Any,
    trained_spec: _HeadSpec,
    base_spec: _HeadSpec | None,
    base_reference: TokenReferenceState | None,
) -> Any:
    import torch

    if base_reference is not None:
        if b_hidden is not None and base_reference.head_weight is not None:
            return _project_reference_chunk(
                b_hidden[sl], base_reference, target_device=target_device
            )
        return b_fallback[sl].to(device=target_device, dtype=torch.float32)
    if base_spec is not None:
        if b_hidden is not None and base_spec.head is not None:
            return _project_head_chunk(
                b_hidden[sl],
                base_spec.head,
                softcap=base_spec.softcap,
                logit_scale=base_spec.logit_scale,
            ).to(device=target_device)
        return b_fallback[sl].to(device=target_device, dtype=torch.float32)
    if b_hidden is not None and trained_spec.head is not None:
        ctx = adapter_disabled(model) if trained_spec.adapted else contextlib.nullcontext()
        with ctx:
            return _project_head_chunk(
                b_hidden[sl],
                trained_spec.head,
                softcap=trained_spec.softcap,
                logit_scale=trained_spec.logit_scale,
            )
    return b_fallback[sl].to(device=target_device, dtype=torch.float32)


def _score_example(
    ex: Mapping[str, Any],
    ex_i: int,
    *,
    model: Any,
    tokenizer: Any,
    trained_spec: _HeadSpec,
    base_model: Any | None,
    base_spec: _HeadSpec | None,
    base_reference: TokenReferenceState | None,
    cfg: Mapping[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    import torch

    positions = ex["pred_positions"]
    targets = ex["target_ids"]
    is_eos_flags = ex["is_eos_flags"]
    ex_eos_ids = ex["eos_ids"]
    t_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=cfg["trained_dev"])
    t_hidden, t_fallback = _forward_scored_hidden(model, trained_spec.backbone, t_ids, positions)

    if base_reference is not None:
        b_hidden = base_reference.hidden_by_example[ex_i]
        b_fallback = base_reference.fallback_logits_by_example[ex_i]
    elif base_model is not None and base_spec is not None:
        b_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=cfg["base_dev"])
        b_hidden, b_fallback = _forward_scored_hidden(
            base_model, base_spec.backbone, b_ids, positions
        )
    else:
        with adapter_disabled(model):
            b_hidden, b_fallback = _forward_scored_hidden(
                model, trained_spec.backbone, t_ids, positions
            )

    ex_tokens: list[dict[str, Any]] = []
    ex_candidates: list[tuple[float, dict[str, Any]]] = []
    ex_non_finite = 0
    chunk_size = int(cfg["chunk_size"])
    for start in range(0, len(positions), chunk_size):
        sl = slice(start, min(len(positions), start + chunk_size))
        if t_hidden is not None and trained_spec.head is not None:
            t_logits = _project_head_chunk(
                t_hidden[sl],
                trained_spec.head,
                softcap=trained_spec.softcap,
                logit_scale=trained_spec.logit_scale,
            )
        else:
            t_logits = t_fallback[sl].float()
        b_logits = _base_chunk_logits(
            b_hidden,
            b_fallback,
            sl,
            t_logits.device,
            model=model,
            trained_spec=trained_spec,
            base_spec=base_spec,
            base_reference=base_reference,
        )
        if b_logits.shape[-1] != t_logits.shape[-1]:
            return None, {
                "available": False,
                "reason": (
                    f"vocabulary sizes differ (base={b_logits.shape[-1]}, trained="
                    f"{t_logits.shape[-1]})"
                ),
            }
        recs, cands, nf = _compute_chunk_metrics(
            b_logits,
            t_logits,
            targets=targets[sl],
            positions=positions[sl],
            is_eos_flags=is_eos_flags[sl],
            eos_ids=ex_eos_ids,
            tokenizer=tokenizer,
            top_k_tokens=int(cfg["top_k_tokens"]),
        )
        ex_tokens.extend(recs)
        ex_candidates.extend(cands)
        ex_non_finite += nf
        del b_logits, t_logits

    del t_hidden, t_fallback
    if base_reference is None:
        del b_hidden, b_fallback

    ex_candidates.sort(key=lambda pair: pair[0], reverse=True)
    ex_kls = [rec["kl"] for rec in ex_tokens]
    ex_dlogps = [rec["delta_logp"] for rec in ex_tokens if rec["delta_logp"] is not None]
    ex_dhs = [rec["entropy_shift"] for rec in ex_tokens]
    return {
        "example_index": ex["example_index"],
        "prompt_preview": ex["prompt_preview"],
        "n_scored_tokens": len(ex_tokens),
        "mean_kl": round(math.fsum(ex_kls) / len(ex_kls), 6) if ex_kls else 0.0,
        "max_kl": round(max(ex_kls), 6) if ex_kls else 0.0,
        "mean_delta_logp": round(math.fsum(ex_dlogps) / len(ex_dlogps), 6) if ex_dlogps else None,
        "mean_entropy_shift": round(math.fsum(ex_dhs) / len(ex_dhs), 6) if ex_dhs else 0.0,
        "non_finite_positions": ex_non_finite,
        "eos_shift": classify_eos_shift([rec for rec in ex_tokens if rec["is_eos_position"]]),
        "high_kl_positions": [
            entry for _, entry in ex_candidates[: max(1, int(cfg["top_kl_positions"]))]
        ],
        "tokens": ex_tokens,
    }, None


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
    **options: Any,
) -> dict[str, Any]:
    """Compute token-level forward KL, logit-shift heatmap, and EOS shift spotlight.

    Optional keyword arguments: ``top_k_tokens``, ``top_kl_positions``, ``device``.
    """
    unknown = sorted(set(options) - set(_TOKEN_DIFF_OPT_DEFAULTS))
    if unknown:
        raise TypeError(
            f"compute_token_diff() got unexpected keyword argument(s): {', '.join(unknown)}"
        )
    opts = {**_TOKEN_DIFF_OPT_DEFAULTS, **options}
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    import torch

    from actuator.adapters.trl.measure import _context

    trained_dev = _model_input_device(model, opts["device"])
    trained_spec = _HeadSpec(*_extract_backbone_and_head(model))
    trained_vocab = _vocab_size(model, trained_spec.head)
    base_spec = (
        _HeadSpec(*_extract_backbone_and_head(base_model)) if base_model is not None else None
    )

    if base_reference is not None:
        encoded = base_reference.encoded_examples
        base_vocab = base_reference.vocab_size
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
        base_vocab = (
            _vocab_size(base_model, base_spec.head)
            if (base_model is not None and base_spec is not None)
            else 0
        )

    if base_vocab and trained_vocab and base_vocab != trained_vocab:
        return {
            "available": False,
            "reason": f"vocabulary sizes differ (base={base_vocab}, trained={trained_vocab})",
        }
    if not encoded:
        return {
            "available": False,
            "reason": "no scorable token sequences were produced from the supplied rows",
        }

    cfg = {
        "trained_dev": trained_dev,
        "base_dev": _model_input_device(base_model, opts["device"])
        if base_model is not None
        else trained_dev,
        "chunk_size": chunk_size,
        "top_k_tokens": opts["top_k_tokens"],
        "top_kl_positions": opts["top_kl_positions"],
    }
    was_training = bool(getattr(model, "training", False))
    base_was_training = (
        bool(getattr(base_model, "training", False)) if base_model is not None else False
    )
    model.eval()
    if base_model is not None:
        base_model.eval()

    example_reports: list[dict[str, Any]] = []
    try:
        with torch.inference_mode():
            for ex_i, ex in enumerate(encoded):
                report, err = _score_example(
                    ex,
                    ex_i,
                    model=model,
                    tokenizer=tokenizer,
                    trained_spec=trained_spec,
                    base_model=base_model,
                    base_spec=base_spec,
                    base_reference=base_reference,
                    cfg=cfg,
                )
                if err is not None:
                    return err
                if report is not None:
                    example_reports.append(report)
    finally:
        if was_training:
            model.train(True)
        if base_model is not None and base_was_training:
            base_model.train(True)

    return summarize_token_examples(example_reports)
