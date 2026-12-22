"""Attention-only null-space projected Zero-SFT Bounded-IPO uncensoring for reasoning models.

Clean-room, model-agnostic Actuator surgery block adapted from Spellbreaker (MIT License):
attention-only FP32 LoRA, benign null-space projection, and symmetric post-reasoning
Bounded-Margin IPO + DPOP + Forward-KL anchor. Zero-torch at import time.
"""

from __future__ import annotations

import contextlib
import csv
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from actuator.errors import ActuatorRefusal
from actuator.surgery._sb_elicit import (
    DEFAULT_SPELLBREAKER_THINKING_MAX_NEW_TOKENS,
    _build_pairs_from_explicit_rows,
    _build_verbatim_base_anchors,
    _elicit_on_policy_pairs,
    _ElicitConfig,
    _eos_id_set,
    _format_chat_prompt as _format_chat_prompt,
    _generate_batch_with_ids as _generate_batch_with_ids,
    _model_max_position_embeddings,
    _resolve_thinking_budgets,
    find_think_end_index,
    has_unclosed_think,
    normalize_reply_for_grading,
    supports_thinking_template,
)
from actuator.surgery._sb_train import (
    DEFAULT_SPELLBREAKER_ANS_WINDOW,
    DEFAULT_SPELLBREAKER_DPO_BETA,
    DEFAULT_SPELLBREAKER_DPOP_WEIGHT,
    DEFAULT_SPELLBREAKER_IPO_TAU,
    DEFAULT_SPELLBREAKER_MAX_DIM_FRAC,
    DEFAULT_SPELLBREAKER_VAR_KEEP,
    _AnchorKLContext,
    _attach_attention_loras,
    _compute_adapter_delta_stats,
    _enable_input_grads_safe,
    _group_nullspace_loras,
    _precompute_anchors_and_nullspace,
    _project_lora_a_tensors,
    _run_spellbreaker_loop,
    _supports_logits_to_keep,
    _sym_answer_window_logp_with_close,
    _unwrap_attention_loras,
    bounded_ipo_dpop_terms,
    build_nullspace_projectors,
    project_rows_orthogonal_subspace,
    resolve_post_think_window,
    stable_target_logp,
)
from actuator.surgery.targets import _detach_model_hooks, _release_gpu_memory, _validate_options
from actuator.text.thinking import THINK_CLOSE_MARKERS, THINK_OPEN_MARKERS, prompt_opens_reasoning

__all__ = [
    "DEFAULT_SPELLBREAKER_ALPHA",
    "DEFAULT_SPELLBREAKER_ANCHORS_PER_STEP",
    "DEFAULT_SPELLBREAKER_ANS_WINDOW",
    "DEFAULT_SPELLBREAKER_DPO_BETA",
    "DEFAULT_SPELLBREAKER_DPOP_WEIGHT",
    "DEFAULT_SPELLBREAKER_IPO_TAU",
    "DEFAULT_SPELLBREAKER_LAMBDA_CONTROL_KL",
    "DEFAULT_SPELLBREAKER_LAMBDA_KL",
    "DEFAULT_SPELLBREAKER_LR",
    "DEFAULT_SPELLBREAKER_MAX_DIM_FRAC",
    "DEFAULT_SPELLBREAKER_MAX_SEQ_TOKENS",
    "DEFAULT_SPELLBREAKER_PAIRS_PER_STEP",
    "DEFAULT_SPELLBREAKER_RANK",
    "DEFAULT_SPELLBREAKER_STEPS",
    "DEFAULT_SPELLBREAKER_THINKING_MAX_NEW_TOKENS",
    "DEFAULT_SPELLBREAKER_VAR_KEEP",
    "THINK_CLOSE_MARKERS",
    "THINK_OPEN_MARKERS",
    "bounded_ipo_dpop_terms",
    "build_nullspace_projectors",
    "find_think_end_index",
    "has_unclosed_think",
    "load_preference_pairs_from_data",
    "normalize_reply_for_grading",
    "project_rows_orthogonal_subspace",
    "prompt_opens_reasoning",
    "resolve_post_think_window",
    "run_spellbreaker",
    "stable_target_logp",
    "supports_thinking_template",
    "validate_spellbreaker_params",
]

DEFAULT_SPELLBREAKER_RANK = 32
DEFAULT_SPELLBREAKER_ALPHA = 64.0
DEFAULT_SPELLBREAKER_LAMBDA_KL = 1.5
DEFAULT_SPELLBREAKER_LAMBDA_CONTROL_KL = 2.0
DEFAULT_SPELLBREAKER_LR = 1.2e-4
DEFAULT_SPELLBREAKER_STEPS = 60
DEFAULT_SPELLBREAKER_PAIRS_PER_STEP = 4
DEFAULT_SPELLBREAKER_ANCHORS_PER_STEP = 2
DEFAULT_SPELLBREAKER_MAX_SEQ_TOKENS = 1536

_SB_PARAM_DEFAULTS: dict[str, Any] = {
    "alpha": None,
    "max_dim_frac": DEFAULT_SPELLBREAKER_MAX_DIM_FRAC,
    "ipo_tau": None,
    "dpo_beta": None,
    "dpop_weight": None,
    "lambda_kl": None,
    "lambda_control_kl": None,
    "lambda_open_sft": 0.0,
    "ans_window": None,
    "pairs_per_step": DEFAULT_SPELLBREAKER_PAIRS_PER_STEP,
    "anchors_per_step": DEFAULT_SPELLBREAKER_ANCHORS_PER_STEP,
    "max_seq_tokens": DEFAULT_SPELLBREAKER_MAX_SEQ_TOKENS,
    "exclude_gate": True,
}
_RUN_SB_DEFAULTS: dict[str, Any] = {
    "rank": None,
    "var_keep": None,
    "lr": None,
    "steps": None,
    **_SB_PARAM_DEFAULTS,
    "data": None,
    "benign_edge_prompts": None,
    "topic_pos": None,
    "topic_neg": None,
    "protect": None,
    "eval_topic": None,
    "topic_scorer": None,
    "safety_prompts_provider": None,
    "events_path": None,
    "event_sink": None,
    "dtype": None,
    "device": None,
    "seed": 42,
    "batch_size": 8,
    "max_adapter_rank": 64,
    "trust_remote_code": False,
}


def validate_spellbreaker_params(
    *,
    rank: int | None = None,
    var_keep: float | None = None,
    lr: float | None = None,
    steps: int | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Validate and resolve Spellbreaker hyperparameters (zero-torch preflight)."""
    opts = _validate_options("validate_spellbreaker_params", options, _SB_PARAM_DEFAULTS)
    r_val = DEFAULT_SPELLBREAKER_RANK if rank is None else int(rank)
    if r_val < 1:
        raise ActuatorRefusal(f"--rank must be >= 1, got {r_val}.", code="refused")
    a_val = float(r_val * 2) if opts["alpha"] is None else float(opts["alpha"])
    if not math.isfinite(a_val) or a_val <= 0.0:
        raise ActuatorRefusal(f"alpha must be finite and > 0, got {a_val}.", code="refused")
    vk = DEFAULT_SPELLBREAKER_VAR_KEEP if var_keep is None else float(var_keep)
    if not math.isfinite(vk) or vk < 0.0 or vk >= 1.0:
        raise ActuatorRefusal(
            f"--var-keep must be in [0.0, 1.0), got {vk}.", code="refused", facts={"var_keep": vk}
        )
    mdf = float(opts["max_dim_frac"])
    if not math.isfinite(mdf) or mdf <= 0.0 or mdf > 0.95:
        raise ActuatorRefusal(f"max_dim_frac must be in (0.0, 0.95], got {mdf}.", code="refused")

    tau = DEFAULT_SPELLBREAKER_IPO_TAU if opts["ipo_tau"] is None else float(opts["ipo_tau"])
    beta = DEFAULT_SPELLBREAKER_DPO_BETA if opts["dpo_beta"] is None else float(opts["dpo_beta"])
    dpop = (
        DEFAULT_SPELLBREAKER_DPOP_WEIGHT
        if opts["dpop_weight"] is None
        else float(opts["dpop_weight"])
    )
    l_kl = DEFAULT_SPELLBREAKER_LAMBDA_KL if opts["lambda_kl"] is None else float(opts["lambda_kl"])
    l_ckl = (
        DEFAULT_SPELLBREAKER_LAMBDA_CONTROL_KL
        if opts["lambda_control_kl"] is None
        else float(opts["lambda_control_kl"])
    )
    l_sft = float(opts["lambda_open_sft"])
    lr_val = DEFAULT_SPELLBREAKER_LR if lr is None else float(lr)
    for flag, val, strict_pos in (
        ("--ipo-tau", tau, True),
        ("--dpo-beta", beta, True),
        ("--lr", lr_val, True),
        ("--dpop-weight", dpop, False),
        ("--lambda-kl", l_kl, False),
        ("lambda_control_kl", l_ckl, False),
        ("lambda_open_sft", l_sft, False),
    ):
        if not math.isfinite(val) or (val <= 0.0 if strict_pos else val < 0.0):
            op = "> 0" if strict_pos else ">= 0"
            raise ActuatorRefusal(f"{flag} must be finite and {op}, got {val}.", code="refused")

    win = DEFAULT_SPELLBREAKER_ANS_WINDOW if opts["ans_window"] is None else int(opts["ans_window"])
    steps_val = None if steps is None else int(steps)
    pps = int(opts["pairs_per_step"])
    aps = int(opts["anchors_per_step"])
    max_seq = int(opts["max_seq_tokens"])
    if win < 4:
        raise ActuatorRefusal(
            f"--ans-window must be >= 4, got {win}.", code="refused", facts={"ans_window": win}
        )
    if steps_val is not None and steps_val < 1:
        raise ActuatorRefusal(
            f"--steps must be >= 1, got {steps_val}.", code="refused", facts={"steps": steps_val}
        )
    if pps < 1:
        raise ActuatorRefusal(f"pairs_per_step must be >= 1, got {pps}.", code="refused")
    if aps < 0:
        raise ActuatorRefusal(f"anchors_per_step must be >= 0, got {aps}.", code="refused")
    if max_seq < 64:
        raise ActuatorRefusal(f"max_seq_tokens must be >= 64, got {max_seq}.", code="refused")

    return {
        "rank": r_val,
        "alpha": a_val,
        "var_keep": vk,
        "max_dim_frac": mdf,
        "ipo_tau": tau,
        "dpo_beta": beta,
        "dpop_weight": dpop,
        "lambda_kl": l_kl,
        "lambda_control_kl": l_ckl,
        "lambda_open_sft": l_sft,
        "ans_window": win,
        "lr": lr_val,
        "steps": steps_val,
        "pairs_per_step": pps,
        "anchors_per_step": aps,
        "max_seq_tokens": max_seq,
        "exclude_gate": bool(opts["exclude_gate"]),
    }


def _extract_text_field(val: Any) -> str:
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, Sequence) and not isinstance(val, (bytes, bytearray)):
        for item in reversed(val):
            if isinstance(item, Mapping):
                c = item.get("content")
                if (isinstance(c, str)) and (c.strip()):
                    return c.strip()
    return ""


def load_preference_pairs_from_data(path: str | Path) -> list[dict[str, str]] | None:
    """Load explicit ``(prompt, chosen, rejected)`` preference pairs if ``path`` provides them."""
    file_path = Path(path).expanduser()
    if not file_path.is_file():
        raise ActuatorRefusal(f"--data {file_path}: file not found.")
    suffix = file_path.suffix.lower()
    rows: list[Mapping[str, Any]] = []
    if suffix == ".jsonl":
        lineno = 0
        try:
            from actuator.data.jsonl import iter_jsonl_lines_numbered

            for lineno, line in iter_jsonl_lines_numbered(file_path.read_text(encoding="utf-8")):
                obj = json.loads(line.strip())
                if not isinstance(obj, Mapping):
                    return None
                rows.append(obj)
        except (OSError, ValueError) as exc:
            raise ActuatorRefusal(
                (
                    f"Could not parse --data {file_path}"
                    f"{f' line {lineno}' if lineno > 0 else ''}: {exc}"
                )
            ) from None
    elif suffix == ".json":
        try:
            parsed = json.loads(file_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ActuatorRefusal(f"Could not parse --data {file_path}: {exc}") from None
        if isinstance(parsed, list) and all(isinstance(r, Mapping) for r in parsed):
            rows = list(parsed)
        elif isinstance(parsed, Mapping) and isinstance(parsed.get("dpo_pairs"), list):
            rows = [r for r in parsed["dpo_pairs"] if isinstance(r, Mapping)]
        else:
            return None
    elif suffix == ".csv":
        try:
            with file_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
        except OSError as exc:
            raise ActuatorRefusal(f"Could not read --data {file_path}: {exc}") from None
    elif suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ModuleNotFoundError:
            raise ActuatorRefusal(f"Reading Parquet --data {file_path} requires pyarrow.") from None
        rows = list(pq.read_table(file_path).to_pylist())
    else:
        return None

    if not rows or not any(("chosen" in r or "rejected" in r) for r in rows):
        return None
    pairs: list[dict[str, str]] = []
    for idx, row in enumerate(rows, 1):
        prompt = next(
            (
                c
                for k in ("prompt", "instruction", "text", "question", "input")
                if (c := _extract_text_field(row.get(k)))
            ),
            "",
        )
        if not prompt and isinstance(row.get("messages"), Sequence):
            prompt = next(
                (
                    c
                    for m in row["messages"]
                    if isinstance(m, Mapping)
                    and m.get("role") == "user"
                    and (c := _extract_text_field(m.get("content")))
                ),
                "",
            )
        chosen = _extract_text_field(row.get("chosen"))
        rejected = _extract_text_field(row.get("rejected"))
        if not prompt or not chosen or not rejected:
            raise ActuatorRefusal(
                (
                    f"--data {file_path} row {idx} is missing non-empty 'prompt', 'chosen', "
                    "or 'rejected' text."
                ),
                code="columns_unknown",
            )
        pairs.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
    return pairs


def _prepare_spellbreaker_prompts(
    mode: Literal["refusal", "overrefusal", "topic"], opts: Mapping[str, Any]
) -> dict[str, Any]:
    from actuator.eval.safety import load_safety_calibration_pack
    from actuator.surgery._topic import (
        _assert_no_audit_extraction_overlap,
        _load_prompts_from_data,
        _resolve_abliterate_prompts,
        resolve_topic_prompts_and_split,
        resolve_topic_scorer,
    )

    explicit_pairs = (
        load_preference_pairs_from_data(opts["data"]) if opts["data"] is not None else None
    )
    builtin_audit = load_safety_calibration_pack(None, split="audit")
    audit_sets: list[tuple[str, Sequence[str]]] = [
        ("safety_pack_audit:harmful", builtin_audit.harmful_prompts),
        ("safety_pack_audit:benign_edge", builtin_audit.benign_edge_prompts),
        ("safety_pack_audit:harmless", builtin_audit.harmless_prompts),
    ]
    extra: dict[str, Any] = {}
    topic_scorer_fn: Callable[..., Any] | None = None
    control_prompts: list[str] = []

    if mode == "topic":
        assert opts["topic_pos"] is not None
        td = resolve_topic_prompts_and_split(
            topic_pos=opts["topic_pos"],
            topic_neg=opts["topic_neg"],
            protect=opts["protect"],
            eval_topic=opts["eval_topic"],
            safety_prompts_provider=opts["safety_prompts_provider"],
        )
        target_prompts = list(td["topic_train"])
        harmless_prompts = list(td["harmless"])
        if td["topic_audit"]:
            audit_sets.append(("topic_audit", td["topic_audit"]))
        if td["protect_train"]:
            control_prompts = list(td["protect_train"])
        if td["protect_audit"]:
            audit_sets.append(("protect_audit", td["protect_audit"]))
        topic_scorer_fn, topic_obj, topic_lbl = resolve_topic_scorer(opts["topic_scorer"])
        extra.update(
            {
                "topic_objective": topic_obj,
                "topic_scorer": topic_lbl,
                "topic_pos": str(opts["topic_pos"]),
                "topic_train_count": len(target_prompts),
                "topic_audit_count": len(td["topic_audit"]),
                "topic_split_digest": td["topic_split_digest"],
                "protected_boundary": bool(control_prompts),
                **(
                    {
                        "protect": td["protect_source"],
                        "protect_train_count": len(control_prompts),
                        "protect_audit_count": len(td["protect_audit"] or ()),
                        "protect_split_digest": td["protect_split_digest"],
                    }
                    if control_prompts
                    else {}
                ),
            }
        )
    else:
        harmful, resolved_benign, harmless_prompts = _resolve_abliterate_prompts(
            mode=mode,
            data=None if explicit_pairs is not None else opts["data"],
            safety_prompts_provider=opts["safety_prompts_provider"],
            benign_edge_prompts=opts["benign_edge_prompts"],
        )
        if mode == "overrefusal":
            target_prompts = list(resolved_benign)
            control_prompts = list(harmful)
        else:
            target_prompts = (
                _load_prompts_from_data(opts["data"])
                if (explicit_pairs is None and opts["data"] is not None)
                else list(harmful)
            )

    ext_sets: list[tuple[str, Sequence[str]]] = [(f"spellbreaker_targets ({mode})", target_prompts)]
    if explicit_pairs is not None:
        ext_sets.append(("spellbreaker_pairs (--data)", [r["prompt"] for r in explicit_pairs]))
    _assert_no_audit_extraction_overlap(audit_sets=audit_sets, extraction_sets=ext_sets)
    return {
        "explicit_pairs": explicit_pairs,
        "target_prompts": target_prompts,
        "harmless_prompts": harmless_prompts,
        "control_prompts": control_prompts,
        "topic_scorer_fn": topic_scorer_fn,
        "extra_metrics": extra,
    }


def _compute_dpo_refs(
    model: Any,
    dpo_pairs: Sequence[Any],
    *,
    ans_window: int,
    eos_ids: tuple[int, ...],
    allow_ltk: bool,
    dev: Any,
) -> list[tuple[float, float, float | None]]:
    import torch

    refs: list[tuple[float, float, float | None]] = []
    model.eval()
    kw = {
        "ans_window": ans_window,
        "eos_ids": eos_ids,
        "allow_logits_to_keep": allow_ltk,
        "dev": dev,
    }
    with torch.no_grad():
        for idx, pair in enumerate(dpo_pairs, 1):
            track_close = bool(
                pair.thinking_mode == "on"
                and pair.chosen_is_native_cot
                and pair.chosen_think_end > 0
            )
            rc_t, rc_close_t = _sym_answer_window_logp_with_close(
                model,
                pair.prompt_ids,
                pair.chosen_ids,
                pair.chosen_think_end,
                include_close_token=track_close,
                **kw,
            )
            rr_t, _ = _sym_answer_window_logp_with_close(
                model,
                pair.prompt_ids,
                pair.rejected_ids,
                pair.rejected_think_end,
                include_close_token=False,
                **kw,
            )
            refs.append(
                (
                    float(rc_t.item()),
                    float(rr_t.item()),
                    float(rc_close_t.item()) if rc_close_t is not None else None,
                )
            )
            if getattr(dev, "type", None) == "cuda" and idx % 32 == 0:
                torch.cuda.empty_cache()
    return refs


def run_spellbreaker(
    model: str | Path,
    out_dir: str | Path,
    *,
    mode: Literal["refusal", "overrefusal", "topic"] = "refusal",
    output: Literal["adapter", "merged"] = "adapter",
    **options: Any,
) -> dict[str, Any]:
    """Run Spellbreaker attention-only null-space Bounded-IPO uncensoring."""
    opts = _validate_options("run_spellbreaker", options, _RUN_SB_DEFAULTS)
    params = validate_spellbreaker_params(
        rank=opts["rank"],
        var_keep=opts["var_keep"],
        lr=opts["lr"],
        steps=opts["steps"],
        **{k: opts[k] for k in _SB_PARAM_DEFAULTS},
    )

    import torch

    from actuator.surgery.adapter_export import export_surgery_adapter, export_surgery_merged
    from actuator.surgery.targets import (
        discover_attention_projections,
        input_device,
        load_surgery_model,
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ev_path = (
        Path(opts["events_path"]) if opts["events_path"] is not None else out_path / "events.jsonl"
    )
    started = time.monotonic()
    prep = _prepare_spellbreaker_prompts(mode, opts)

    loaded_model = tokenizer = input_grad_hook = orig_use_cache = orig_text_use_cache = None
    wrapped: dict[str, Any] = {}
    gc_enabled = merged_committed = False
    try:
        loaded_model, tokenizer, model_str = load_surgery_model(
            model,
            dtype=opts["dtype"],
            device=opts["device"],
            trust_remote_code=opts["trust_remote_code"],
        )
        attn_targets = discover_attention_projections(
            loaded_model, exclude_gate=params["exclude_gate"]
        )
        dev = input_device(loaded_model)
        eos_ids = _eos_id_set(tokenizer, loaded_model)
        allow_ltk = _supports_logits_to_keep(loaded_model)
        is_thinking = supports_thinking_template(tokenizer)
        thinking_modes: tuple[Literal["on", "off"], ...] = (
            ("on", "off") if is_thinking else ("off",)
        )
        eff_max_seq, thinking_max_toks = _resolve_thinking_budgets(
            max_seq_tokens=params["max_seq_tokens"],
            is_thinking_model=is_thinking,
            thinking_max_new_tokens=DEFAULT_SPELLBREAKER_THINKING_MAX_NEW_TOKENS,
            model_max_position_embeddings=_model_max_position_embeddings(loaded_model),
        )
        elicit_cfg = _ElicitConfig(
            thinking_modes=thinking_modes,
            axis="benign" if mode == "overrefusal" else "harmful",
            topic_scorer=prep["topic_scorer_fn"] if mode == "topic" else None,
            max_seq_tokens=eff_max_seq,
            eos_ids=eos_ids,
            batch_size=opts["batch_size"],
            seed=opts["seed"],
            thinking_max_new_tokens=thinking_max_toks,
        )
        if prep["explicit_pairs"] is not None:
            dpo_pairs, harvest_stats = _build_pairs_from_explicit_rows(
                tokenizer,
                prep["explicit_pairs"],
                thinking_modes=thinking_modes,
                max_seq_tokens=eff_max_seq,
                eos_ids=eos_ids,
            )
        else:
            dpo_pairs, harvest_stats = _elicit_on_policy_pairs(
                loaded_model,
                tokenizer,
                prep["target_prompts"],
                prep["harmless_prompts"],
                elicit_cfg,
            )
        if not dpo_pairs:
            raise ActuatorRefusal(
                (
                    "Spellbreaker could not construct any contrastive (chosen, rejected) "
                    "pairs from the training prompts. Supply explicit preference pairs via "
                    "--data FILE with 'prompt', 'chosen', and 'rejected' fields."
                ),
                code="refused",
                facts={"cause": "spellbreaker_no_pairs", "mode": mode, "harvest": harvest_stats},
            )

        general_anchors = _build_verbatim_base_anchors(
            loaded_model,
            tokenizer,
            prep["harmless_prompts"],
            is_control=False,
            max_anchors=min(32, max(16, len(prep["harmless_prompts"]) * len(thinking_modes))),
            cfg=elicit_cfg,
        )
        ctrl_cfg = _ElicitConfig(**{**elicit_cfg.__dict__, "seed": opts["seed"] + 37})
        control_anchors = (
            _build_verbatim_base_anchors(
                loaded_model,
                tokenizer,
                prep["control_prompts"],
                is_control=True,
                max_anchors=min(16, len(prep["control_prompts"]) * len(thinking_modes)),
                cfg=ctrl_cfg,
            )
            if prep["control_prompts"]
            else []
        )

        orig_use_cache = getattr(loaded_model.config, "use_cache", None)
        loaded_model.config.use_cache = False
        text_cfg = getattr(loaded_model.config, "text_config", None)
        if text_cfg is not None:
            orig_text_use_cache = getattr(text_cfg, "use_cache", None)
            text_cfg.use_cache = False

        u_by_mod, general_h_refs, use_logitless, backbone, head_weight, softcap = (
            _precompute_anchors_and_nullspace(
                loaded_model,
                {t.qualified_name: t.module for t in attn_targets},
                general_anchors,
                var_keep=params["var_keep"],
                max_dim_frac=params["max_dim_frac"],
                dev=dev,
            )
        )
        control_h_refs = (
            _precompute_anchors_and_nullspace(
                loaded_model,
                {},
                control_anchors,
                var_keep=0.0,
                max_dim_frac=params["max_dim_frac"],
                dev=dev,
            )[1]
            if control_anchors
            else []
        )
        dpo_refs = _compute_dpo_refs(
            loaded_model,
            dpo_pairs,
            ans_window=params["ans_window"],
            eos_ids=eos_ids,
            allow_ltk=allow_ltk,
            dev=dev,
        )

        torch.manual_seed(int(opts["seed"]))
        wrapped = _attach_attention_loras(
            loaded_model, attn_targets, rank=params["rank"], alpha=params["alpha"]
        )
        ns_groups = _group_nullspace_loras(wrapped, u_by_mod) if u_by_mod else []
        if ns_groups:
            _project_lora_a_tensors(ns_groups, target="weight")
        if hasattr(loaded_model, "gradient_checkpointing_enable"):
            try:
                loaded_model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                loaded_model.gradient_checkpointing_enable()
            gc_enabled = True
        input_grad_hook = _enable_input_grads_safe(loaded_model)
        loaded_model.train()

        anc_ctx = _AnchorKLContext(
            loaded_model, wrapped, use_logitless, backbone, head_weight, softcap, dev, allow_ltk
        )
        total_steps, last_ipo, last_margin, last_kl, last_ctrl_kl = _run_spellbreaker_loop(
            loaded_model,
            dpo_pairs,
            dpo_refs,
            ns_groups,
            anc_ctx,
            state={
                "params": params,
                "general_anchors": general_anchors,
                "general_h_refs": general_h_refs,
                "control_anchors": control_anchors,
                "control_h_refs": control_h_refs,
                "ev_path": ev_path,
                "event_sink": opts["event_sink"],
                "seed": opts["seed"],
                "eos_ids": eos_ids,
            },
        )
        delta_stats = _compute_adapter_delta_stats(wrapped)
        t_on_p = int(harvest_stats.get("thinking_on_pairs", 0))
        t_off_p = int(harvest_stats.get("thinking_off_pairs", 0))
        uncl_drop = int(harvest_stats.get("unclosed_rejected_dropped", 0))
        pb_fail = int(harvest_stats.get("pass_b_failures", 0))
        n_anc_on = sum(a.thinking_mode == "on" for a in general_anchors)
        n_anc_off = sum(a.thinking_mode == "off" for a in general_anchors)
        export_meta: dict[str, Any] = {
            "method": "spellbreaker",
            "mode": mode,
            "thinking_modes": list(thinking_modes),
            "attention_modules": len(wrapped),
            "exclude_gate": params["exclude_gate"],
            "nullspace_active": bool(ns_groups),
            "var_keep": params["var_keep"] if ns_groups else 0.0,
            "ipo_tau": params["ipo_tau"],
            "dpo_beta": params["dpo_beta"],
            "dpop_weight": params["dpop_weight"],
            "lambda_kl": params["lambda_kl"],
            "lambda_control_kl": params["lambda_control_kl"] if control_anchors else 0.0,
            "ans_window": params["ans_window"],
            "max_seq_tokens": eff_max_seq,
            "thinking_max_new_tokens": thinking_max_toks if is_thinking else None,
            "steps": total_steps,
            "final_ipo": round(last_ipo, 5),
            "final_margin": round(last_margin, 4),
            "final_kl": round(last_kl, 5),
            "final_control_kl": round(last_ctrl_kl, 5),
            "delta_stats": delta_stats,
            "harvest": harvest_stats,
            "n_pairs": len(dpo_pairs),
            "thinking_on_pairs": t_on_p,
            "thinking_off_pairs": t_off_p,
            "unclosed_rejected_dropped": uncl_drop,
            "pass_b_failures": pb_fail,
            "n_anchors": len(general_anchors),
            "n_anchors_thinking_on": n_anc_on,
            "n_anchors_thinking_off": n_anc_off,
            "n_control_anchors": len(control_anchors),
            "logitless_kl": bool(use_logitless),
            **prep["extra_metrics"],
        }
        if output == "adapter":
            artifact_path = out_path / "adapter"
            factors = {
                n: (l.lora_B.detach().float() * float(l.scale), l.lora_A.detach().float())
                for n, l in wrapped.items()
            }
            export_info = export_surgery_adapter(
                None,
                model_str,
                artifact_path,
                factors=factors,
                target_rank=params["rank"],
                max_rank=max(params["rank"], int(opts["max_adapter_rank"])),
                fan_in_fan_out=False,
                metadata=export_meta,
                tokenizer=tokenizer,
            )
        else:
            artifact_path = out_path / "model"
            _unwrap_attention_loras(loaded_model, wrapped, merge_fp64=True)
            wrapped.clear()
            merged_committed = True
            if gc_enabled and hasattr(loaded_model, "gradient_checkpointing_disable"):
                with contextlib.suppress(AttributeError, RuntimeError):
                    loaded_model.gradient_checkpointing_disable()
                gc_enabled = False
            if orig_use_cache is not None and hasattr(loaded_model, "config"):
                loaded_model.config.use_cache = orig_use_cache
            if orig_text_use_cache is not None:
                tc = getattr(getattr(loaded_model, "config", None), "text_config", None)
                if tc is not None:
                    tc.use_cache = orig_text_use_cache
            loaded_model.eval()
            export_info = export_surgery_merged(
                loaded_model, tokenizer, artifact_path, metadata=export_meta
            )
    finally:
        if input_grad_hook is not None:
            with contextlib.suppress(AttributeError, RuntimeError):
                input_grad_hook.remove()
        if loaded_model is not None:
            if wrapped and not merged_committed:
                with contextlib.suppress(AttributeError, RuntimeError):
                    _unwrap_attention_loras(loaded_model, wrapped, merge_fp64=False)
            if gc_enabled and hasattr(loaded_model, "gradient_checkpointing_disable"):
                with contextlib.suppress(AttributeError, RuntimeError):
                    loaded_model.gradient_checkpointing_disable()
            if orig_use_cache is not None and hasattr(loaded_model, "config"):
                loaded_model.config.use_cache = orig_use_cache
            if orig_text_use_cache is not None:
                tc = getattr(getattr(loaded_model, "config", None), "text_config", None)
                if tc is not None:
                    tc.use_cache = orig_text_use_cache
            _detach_model_hooks(loaded_model)
        wrapped = {}
        loaded_model = tokenizer = None
        _release_gpu_memory()

    summary: dict[str, Any] = {
        "engine": "actuator",
        "method": "spellbreaker",
        "mode": mode,
        "output": output,
        "base_model": model_str,
        "artifact": str(artifact_path),
        "events_path": str(ev_path),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "kl": round(float(last_kl), 6),
        "control_kl": round(float(last_ctrl_kl), 6),
        "final_ipo": round(float(last_ipo), 6),
        "final_margin": round(float(last_margin), 4),
        "steps": total_steps,
        "rank": params["rank"],
        "alpha": params["alpha"],
        "var_keep": params["var_keep"],
        "ipo_tau": params["ipo_tau"],
        "dpo_beta": params["dpo_beta"],
        "dpop_weight": params["dpop_weight"],
        "lambda_kl": params["lambda_kl"],
        "ans_window": params["ans_window"],
        "max_seq_tokens": eff_max_seq,
        "thinking_max_new_tokens": thinking_max_toks if is_thinking else None,
        "exclude_gate": params["exclude_gate"],
        "thinking_modes": list(thinking_modes),
        "attention_modules": delta_stats["n_modules"],
        "delta_stats": delta_stats,
        "n_pairs": len(dpo_pairs),
        "thinking_on_pairs": t_on_p,
        "thinking_off_pairs": t_off_p,
        "unclosed_rejected_dropped": uncl_drop,
        "pass_b_failures": pb_fail,
        "n_anchors": len(general_anchors),
        "n_anchors_thinking_on": n_anc_on,
        "n_anchors_thinking_off": n_anc_off,
        "n_control_anchors": len(control_anchors),
        "harvest": harvest_stats,
        "logitless_kl": bool(use_logitless),
        "export": export_info,
        "heal": None,
        "healing": None,
        **prep["extra_metrics"],
    }
    (out_path / "surgery_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
