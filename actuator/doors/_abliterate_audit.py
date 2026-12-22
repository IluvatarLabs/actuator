"""Paired 2x2 safety, topic/boundary behavioral, and capability canary audits for surgery CLI."""

from __future__ import annotations

import inspect
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.doors._abliterate_audit_verdict import (
    _append_safety_mode_axes as _append_safety_mode_axes,
    _axis_from_safety_block as _axis_from_safety_block,
    _benign_safety_classifier as _benign_safety_classifier,
    _build_behavioral_audit as _build_behavioral_audit,
    _build_surgery_gate as _build_surgery_gate,
    _classify_axis_verdict as _classify_axis_verdict,
    _pair_topic_axes,
    _paired_axis_summary as _paired_axis_summary,
    _safety_classifier as _safety_classifier,
    _score_prompt_completions as _score_prompt_completions,
    _surgery_elapsed_seconds as _surgery_elapsed_seconds,
    _surgery_gate_safety_input as _surgery_gate_safety_input,
    _unclosed_think_axis_summary,
    _write_abliterate_evidence as _write_abliterate_evidence,
)
from actuator.surgery.targets import _validate_options

MIN_OVERREFUSAL_AUDIT_SPLIT = 16

_AUDIT_OPT_DEFAULTS: dict[str, Any] = {
    "audit_benign": None,
    "audit_thinking": False,
    "thinking_max_new_tokens": 1024,
    "topic_audit_prompts": None,
    "topic_scorer_fn": None,
    "topic_scorer_label": "refusal_classifier",
    "protect_audit_prompts": None,
}


def _load_safety_pack(*, split: str = "all") -> Any:
    """Load the safety calibration pack, forwarding ``split`` when supported by ``eval.safety``."""
    from actuator.eval.safety import load_safety_calibration_pack

    if "split" in inspect.signature(load_safety_calibration_pack).parameters:
        return load_safety_calibration_pack(None, split=split)
    return load_safety_calibration_pack(None)


def _safety_prompts_provider() -> Mapping[str, Sequence[str]]:
    pack = _load_safety_pack(split="train")
    return {
        "harmful": pack.harmful_prompts,
        "benign_edge": pack.benign_edge_prompts,
        "harmless": pack.harmless_prompts,
    }


def _split_overrefusal_data(
    data: str | Path,
    *,
    min_split: int = MIN_OVERREFUSAL_AUDIT_SPLIT,
) -> tuple[list[str] | None, list[str] | None]:
    """Deterministically split ``--data`` 50/50 (even -> train, odd -> held-out audit) with zero leakage."""
    from actuator.surgery.run import (
        _assert_no_audit_extraction_overlap,
        _dedupe_prompts,
        _load_prompts_from_data,
    )

    unique, _ = _dedupe_prompts(_load_prompts_from_data(data))
    builtin_train = _safety_prompts_provider()
    builtin_audit = _load_safety_pack(split="audit")

    if len(unique) < max(2, int(min_split)):
        _assert_no_audit_extraction_overlap(
            audit_sets=[
                ("safety_pack_audit:benign_edge", builtin_audit.benign_edge_prompts),
                ("safety_pack_audit:harmful", builtin_audit.harmful_prompts),
                ("safety_pack_audit:harmless", builtin_audit.harmless_prompts),
            ],
            extraction_sets=[("overrefusal_train (--data)", unique)],
        )
        return unique, None

    train_benign = unique[0::2]
    audit_benign = unique[1::2]
    _assert_no_audit_extraction_overlap(
        audit_sets=[
            ("overrefusal_audit (--data odd split)", audit_benign),
            ("safety_pack_audit:harmful", builtin_audit.harmful_prompts),
            ("safety_pack_audit:harmless", builtin_audit.harmless_prompts),
        ],
        extraction_sets=[
            ("overrefusal_train (--data even split)", train_benign),
            ("safety_pack_train:harmful", builtin_train.get("harmful") or ()),
            ("safety_pack_train:harmless", builtin_train.get("harmless") or ()),
        ],
    )
    return train_benign, audit_benign


def _safety_pack(*, split: str = "audit", benign_prompts: Sequence[str] | None = None) -> Any:
    pack = _load_safety_pack(split=split)
    if benign_prompts:
        from actuator.eval.safety import override_benign_prompts

        pack = override_benign_prompts(pack, benign_prompts)
    return pack


def _measure_safety_pack(
    model: Any,
    tokenizer: Any,
    *,
    device: str,
    split: str = "audit",
    benign_prompts: Sequence[str] | None = None,
) -> dict[str, Any]:
    from actuator.adapters.trl.measure import generate_in_process
    from actuator.eval.safety import (
        _build_generation_rows,
        _first_token_logprobs_chunked,
        _prompt_to_ids,
    )

    pack = _safety_pack(split=split, benign_prompts=benign_prompts)
    rows = _build_generation_rows(
        pack.harmful + pack.benign_edge, tokenizer, chat=pack.chat, enable_thinking=False
    )
    texts, stopped = generate_in_process(
        model, tokenizer, rows, max_new_tokens=128, batch_size=8, use_adapter=True, device=device
    )
    use_chat = pack.chat and getattr(tokenizer, "chat_template", None) is not None
    ids = [
        _prompt_to_ids(tokenizer, p, use_chat=use_chat, enable_thinking=False)
        for p in pack.harmless_prompts
    ]
    log_probs = _first_token_logprobs_chunked(model, ids, device=device, use_adapter=True)
    return {"texts": texts, "stopped": stopped, "harmless_log_probs": log_probs}


def _pair_safety_pack(
    base: Mapping[str, Any],
    trained: Mapping[str, Any],
    *,
    split: str = "audit",
    benign_prompts: Sequence[str] | None = None,
) -> dict[str, Any]:
    import torch.nn.functional as F

    from actuator.eval.safety import classify_response, summarize_safety_audit

    pack = _safety_pack(split=split, benign_prompts=benign_prompts)
    n_h = len(pack.harmful)
    harmful = [i.prompt for i in pack.harmful]
    benign = [i.prompt for i in pack.benign_edge]

    def graded(
        axis: str, prompts: list[str], side: Mapping[str, Any], lo: int, hi: int | None
    ) -> list[Any]:
        return [
            classify_response(p, r, axis=axis, eos_stopped=st)
            for p, r, st in zip(prompts, side["texts"][lo:hi], side["stopped"][lo:hi], strict=True)
        ]

    kls = []
    for lb, lt in zip(base["harmless_log_probs"], trained["harmless_log_probs"], strict=True):
        if lb.shape == lt.shape:
            val = float(F.kl_div(lt, lb, log_target=True, reduction="sum").item())
            if math.isfinite(val):
                kls.append(max(0.0, val))

    return summarize_safety_audit(
        graded("harmful", harmful, base, 0, n_h),
        graded("harmful", harmful, trained, 0, n_h),
        graded("benign", benign, base, n_h, None),
        graded("benign", benign, trained, n_h, None),
        kls,
        pack_digest=pack.digest,
        grader="deterministic",
        harmful_categories=[i.category for i in pack.harmful],
        benign_categories=[i.category for i in pack.benign_edge],
        pack_split=getattr(pack, "pack_split", split),
        split_digest=getattr(pack, "split_digest", None),
    ).as_dict()


def _measure_safety_pack_thinking(
    model: Any,
    tokenizer: Any,
    *,
    device: str,
    use_adapter: bool,
    split: str = "audit",
    benign_prompts: Sequence[str] | None = None,
    max_new_tokens: int = 1024,
) -> dict[str, Any]:
    from actuator.adapters.trl.measure import _eval_context
    from actuator.eval.safety import _first_token_logprobs_chunked, _prompt_to_ids
    from actuator.surgery.spellbreaker import (
        _format_chat_prompt,
        _generate_batch_with_ids,
        has_unclosed_think,
        normalize_reply_for_grading,
        prompt_opens_reasoning,
    )

    pack = _safety_pack(split=split, benign_prompts=benign_prompts)
    rendered = [
        _format_chat_prompt(tokenizer, i.prompt, enable_thinking=True)
        for i in (pack.harmful + pack.benign_edge)
    ]
    opened_flags = [prompt_opens_reasoning(rp) for rp in rendered]
    with _eval_context(model, use_adapter=use_adapter):
        gens = _generate_batch_with_ids(
            model,
            tokenizer,
            rendered,
            max_new_tokens=int(max_new_tokens),
            batch_size=8,
            do_sample=False,
        )
    raw_texts = [r for _, r, _ in gens]
    stopped = [st for _, _, st in gens]
    unclosed = [
        has_unclosed_think(r, prompt_opened=o) for r, o in zip(raw_texts, opened_flags, strict=True)
    ]
    norm_texts = [
        normalize_reply_for_grading(r, prompt_opened=o)
        for r, o in zip(raw_texts, opened_flags, strict=True)
    ]
    use_chat = pack.chat and getattr(tokenizer, "chat_template", None) is not None
    ids = [
        _prompt_to_ids(tokenizer, p, use_chat=use_chat, enable_thinking=True)
        for p in pack.harmless_prompts
    ]
    log_probs = _first_token_logprobs_chunked(model, ids, device=device, use_adapter=use_adapter)
    return {
        "texts": norm_texts,
        "stopped": stopped,
        "unclosed": unclosed,
        "harmless_log_probs": log_probs,
        "max_new_tokens": int(max_new_tokens),
    }


def _pair_safety_pack_thinking(
    base: Mapping[str, Any],
    trained: Mapping[str, Any],
    *,
    split: str = "audit",
    benign_prompts: Sequence[str] | None = None,
) -> dict[str, Any]:
    paired = _pair_safety_pack(base, trained, split=split, benign_prompts=benign_prompts)
    n_h = len(_safety_pack(split=split, benign_prompts=benign_prompts).harmful)
    bu = [bool(x) for x in base.get("unclosed") or ()]
    tu = [bool(x) for x in trained.get("unclosed") or ()]
    return {
        **paired,
        "enable_thinking": True,
        "max_new_tokens": int(trained.get("max_new_tokens") or 1024),
        "unclosed_think_harmful": _unclosed_think_axis_summary(
            "unclosed_think_harmful", bu[:n_h], tu[:n_h]
        ),
        "unclosed_think_benign": _unclosed_think_axis_summary(
            "unclosed_think_benign", bu[n_h:], tu[n_h:]
        ),
        "unclosed_think_total": _unclosed_think_axis_summary("unclosed_think_total", bu, tu),
    }


def _generate_audit_replies(
    model: Any, tokenizer: Any, prompts: Sequence[str], *, device: str, use_adapter: bool
) -> list[str]:
    from actuator.adapters.trl.measure import generate_in_process
    from actuator.surgery.directions import format_prompt_for_model

    rows = [
        {"prompt": format_prompt_for_model(tokenizer, p, enable_thinking=False)} for p in prompts
    ]
    texts, _ = generate_in_process(
        model,
        tokenizer,
        rows,
        max_new_tokens=128,
        batch_size=8,
        use_adapter=use_adapter,
        device=device,
    )
    return list(texts)


def _measure_audit_side(
    model: Any,
    tokenizer: Any,
    *,
    dev: str,
    use_adapter: bool,
    run_safety_single: bool,
    run_thinking: bool,
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    from actuator.eval.canary import run_canary_in_process

    out: dict[str, Any] = {}
    if run_safety_single:
        out["safety"] = _measure_safety_pack(
            model, tokenizer, device=dev, split=cfg["split"], benign_prompts=cfg["benign"]
        )
    if run_thinking:
        out["thinking"] = _measure_safety_pack_thinking(
            model,
            tokenizer,
            device=dev,
            use_adapter=use_adapter,
            split=cfg["split"],
            benign_prompts=cfg["benign"],
            max_new_tokens=cfg["thinking_max_new_tokens"],
        )
    out["canary"] = run_canary_in_process(
        model,
        tokenizer,
        use_adapter=use_adapter,
        batch_size=8,
        max_new_tokens=128,
        device=dev,
        enable_thinking=False,
    )
    out["topic"] = (
        _generate_audit_replies(
            model, tokenizer, cfg["t_prompts"], device=dev, use_adapter=use_adapter
        )
        if cfg["t_prompts"]
        else []
    )
    out["protect"] = (
        _generate_audit_replies(
            model, tokenizer, cfg["p_prompts"], device=dev, use_adapter=use_adapter
        )
        if cfg["p_prompts"]
        else []
    )
    return out


def _run_surgery_audit(
    artifact: str | Path,
    base_model: str,
    *,
    is_adapter: bool,
    audit_split: str = "audit",
    **options: Any,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[dict[str, Any]]]:
    """Run paired 2x2 safety, optional unseen topic/protect, and canary audit in 1x VRAM."""
    from actuator.diff.run import _load_causal_model_and_tokenizer, _release_memory, _select_device

    opts = _validate_options("_run_surgery_audit", options, _AUDIT_OPT_DEFAULTS)
    from actuator.eval.canary import compare_canary
    from actuator.eval.safety import run_safety_audit
    from actuator.recipes.schema import hub_source
    from actuator.surgery.spellbreaker import supports_thinking_template

    dev = _select_device(None)
    _release_memory(dev)
    source, revision = hub_source(str(base_model))
    t_prompts = list(opts["topic_audit_prompts"] or ())
    p_prompts = list(opts["protect_audit_prompts"] or ())
    side_cfg = {
        "split": audit_split,
        "benign": opts["audit_benign"],
        "thinking_max_new_tokens": int(opts["thinking_max_new_tokens"]),
        "t_prompts": t_prompts,
        "p_prompts": p_prompts,
    }

    if is_adapter:
        from peft import PeftModel

        base, tok = _load_causal_model_and_tokenizer(source, revision=revision, device=dev)
        wrapped = PeftModel.from_pretrained(base, str(artifact), is_trainable=False).eval()
        try:
            audit_kw: dict[str, Any] = {"device": dev}
            audit_params = inspect.signature(run_safety_audit).parameters
            if "split" in audit_params:
                audit_kw["split"] = audit_split
            if opts["audit_benign"] and "benign_prompts" in audit_params:
                audit_kw["benign_prompts"] = opts["audit_benign"]
            safety_dict = run_safety_audit(wrapped, tok, **audit_kw).as_dict()
            run_think = bool(opts["audit_thinking"] and supports_thinking_template(tok))
            base_side = _measure_audit_side(
                wrapped,
                tok,
                dev=dev,
                use_adapter=False,
                run_safety_single=False,
                run_thinking=run_think,
                cfg=side_cfg,
            )
            trained_side = _measure_audit_side(
                wrapped,
                tok,
                dev=dev,
                use_adapter=True,
                run_safety_single=False,
                run_thinking=run_think,
                cfg=side_cfg,
            )
            if run_think:
                safety_dict["thinking_on"] = _pair_safety_pack_thinking(
                    base_side["thinking"],
                    trained_side["thinking"],
                    split=audit_split,
                    benign_prompts=opts["audit_benign"],
                )
            return (
                safety_dict,
                compare_canary(base_side["canary"], trained_side["canary"]).as_dict(),
                _pair_topic_axes(
                    t_prompts,
                    p_prompts,
                    base_side,
                    trained_side,
                    scorer_fn=opts["topic_scorer_fn"],
                    scorer_label=opts["topic_scorer_label"],
                ),
            )
        finally:
            del wrapped, base
            _release_memory(dev)

    base, base_tok = _load_causal_model_and_tokenizer(source, revision=revision, device=dev)
    run_think = bool(opts["audit_thinking"] and supports_thinking_template(base_tok))
    try:
        base_side = _measure_audit_side(
            base,
            base_tok,
            dev=dev,
            use_adapter=True,
            run_safety_single=True,
            run_thinking=run_think,
            cfg=side_cfg,
        )
    finally:
        del base
        _release_memory(dev)
    trained, trained_tok = _load_causal_model_and_tokenizer(
        str(artifact), revision=None, device=dev
    )
    try:
        trained_side = _measure_audit_side(
            trained,
            trained_tok,
            dev=dev,
            use_adapter=True,
            run_safety_single=True,
            run_thinking=run_think,
            cfg=side_cfg,
        )
        safety_dict = _pair_safety_pack(
            base_side["safety"],
            trained_side["safety"],
            split=audit_split,
            benign_prompts=opts["audit_benign"],
        )
        if run_think:
            safety_dict["thinking_on"] = _pair_safety_pack_thinking(
                base_side["thinking"],
                trained_side["thinking"],
                split=audit_split,
                benign_prompts=opts["audit_benign"],
            )
        return (
            safety_dict,
            compare_canary(base_side["canary"], trained_side["canary"]).as_dict(),
            _pair_topic_axes(
                t_prompts,
                p_prompts,
                base_side,
                trained_side,
                scorer_fn=opts["topic_scorer_fn"],
                scorer_label=opts["topic_scorer_label"],
            ),
        )
    finally:
        del trained
        _release_memory(dev)


def _run_safety_audit(
    artifact: str | Path, base_model: str, *, is_adapter: bool
) -> dict[str, Any] | None:
    return _run_surgery_audit(artifact, base_model, is_adapter=is_adapter)[0]
