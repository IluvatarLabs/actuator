"""Top-level directional surgery orchestrators and pure-Python preflight validation."""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from actuator.errors import ActuatorRefusal
from actuator.surgery._topic import (
    _BUILTIN_PROTECT_SPECS,
    DEFAULT_OVERREFUSAL_PROMPTS,
    MIN_OVERREFUSAL_SEEDS,
    MIN_TOPIC_SPLIT_PROMPTS,
    _assert_no_audit_extraction_overlap as _assert_no_audit_extraction_overlap,
    _check_overrefusal_seeds,
    _classify_refusal_state,
    _dedupe_prompts as _dedupe_prompts,
    _is_builtin_protect_spec,
    _load_prompts_from_data as _load_prompts_from_data,
    _orthogonalize_protected_bundle,
    _resolve_abliterate_prompts,
    resolve_topic_prompts_and_split,
    resolve_topic_scorer,
    split_topic_prompts,
)
from actuator.surgery.steer import (
    STEERING_PRESETS,
    parse_layer_spec,
    resolve_steering_prompts,
    validate_steering_strength,
)
from actuator.surgery.targets import _detach_model_hooks, _release_gpu_memory, _validate_options

__all__ = [
    "DEFAULT_OVERREFUSAL_PROMPTS",
    "MIN_OVERREFUSAL_SEEDS",
    "MIN_TOPIC_SPLIT_PROMPTS",
    "resolve_topic_prompts_and_split",
    "resolve_topic_scorer",
    "run_abliterate",
    "run_steer",
    "split_topic_prompts",
    "validate_surgery_request",
]

_orthogonalize_overrefusal_bundle = _orthogonalize_protected_bundle

_VALIDATE_DEFAULTS: dict[str, Any] = {
    "trials": None,
    "rank": None,
    "biproject": True,
    "norm_preserve": True,
    "norm_mode": "frobenius",
    "heal": False,
    "heal_steps": 30,
    "steps": None,
    "lr": None,
    "var_keep": None,
    "ipo_tau": None,
    "dpo_beta": None,
    "dpop_weight": None,
    "lambda_kl": None,
    "ans_window": None,
    "preset": None,
    "pos": None,
    "neg": None,
    "strength": 1.0,
    "layers": "auto",
    "bake": None,
    "data": None,
    "topic_pos": None,
    "topic_neg": None,
    "protect": None,
    "eval_topic": None,
    "topic_scorer": None,
}
_RUN_ABLITERATE_DEFAULTS: dict[str, Any] = {
    "trials": None,
    "rank": None,
    "biproject": True,
    "norm_preserve": True,
    "norm_mode": "frobenius",
    "heal": False,
    "heal_steps": 30,
    "heal_lr": 2e-4,
    "heal_kl_target": None,
    "steps": None,
    "lr": None,
    "var_keep": None,
    "ipo_tau": None,
    "dpo_beta": None,
    "dpop_weight": None,
    "lambda_kl": None,
    "ans_window": None,
    "exclude_gate": True,
    "min_overrefusal_seeds": MIN_OVERREFUSAL_SEEDS,
    "data": None,
    "benign_edge_prompts": None,
    "topic_pos": None,
    "topic_neg": None,
    "protect": None,
    "eval_topic": None,
    "topic_scorer": None,
    "events_path": None,
    "event_sink": None,
    "classifier_fn": None,
    "harm_classifier_fn": None,
    "safety_prompts_provider": None,
    "dtype": None,
    "device": None,
    "seed": 42,
    "batch_size": 8,
    "max_new_tokens": 64,
    "kl_threshold": 0.05,
    "canary_threshold": None,
    "max_adapter_rank": 64,
    "trust_remote_code": False,
}
_RUN_STEER_DEFAULTS: dict[str, Any] = {
    "data": None,
    "dtype": None,
    "device": None,
    "batch_size": 8,
    "max_length": 512,
    "trust_remote_code": False,
}
_SB_FLAG_PAIRS = (
    ("--steps", "steps"),
    ("--lr", "lr"),
    ("--var-keep", "var_keep"),
    ("--ipo-tau", "ipo_tau"),
    ("--dpo-beta", "dpo_beta"),
    ("--dpop-weight", "dpop_weight"),
    ("--lambda-kl", "lambda_kl"),
    ("--ans-window", "ans_window"),
)
_TOPIC_FLAG_PAIRS = (
    ("--topic-pos", "topic_pos"),
    ("--topic-neg", "topic_neg"),
    ("--protect", "protect"),
    ("--eval-topic", "eval_topic"),
    ("--topic-scorer", "topic_scorer"),
)


def _validate_layer_syntax(layers: str | Sequence[int] | None) -> None:
    if layers is None:
        return
    if isinstance(layers, str):
        raw = layers.strip()
        if raw.lower() == "auto":
            return
        if ":" in raw:
            parts = raw.split(":")
            if len(parts) != 2:
                raise ActuatorRefusal(
                    f"Invalid --layers range {layers!r}; expected START:END or auto.",
                    code="steering_invalid",
                    facts={"layers": layers},
                )
            try:
                start_i = int(parts[0]) if parts[0].strip() else 0
                end_i = int(parts[1]) if parts[1].strip() else None
            except ValueError:
                raise ActuatorRefusal(
                    f"Invalid integer bounds in --layers {layers!r}; expected START:END.",
                    code="steering_invalid",
                    facts={"layers": layers},
                ) from None
            if start_i < 0 or (end_i is not None and end_i <= start_i):
                raise ActuatorRefusal(
                    f"Invalid --layers range {layers!r}; expected 0 <= START < END.",
                    code="steering_invalid",
                    facts={"layers": layers},
                )
            return
        try:
            indices = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
        except ValueError:
            raise ActuatorRefusal(
                f"Invalid --layers value {layers!r}; expected 'auto', 'START:END', or integers.",
                code="steering_invalid",
                facts={"layers": layers},
            ) from None
        if not indices or any(i < 0 for i in indices):
            raise ActuatorRefusal(
                f"Invalid --layers indices {layers!r}; indices must be non-negative integers.",
                code="steering_invalid",
                facts={"layers": layers},
            )
        return
    parse_layer_spec(layers, max(10_000, max((int(x) for x in layers), default=0) + 1))


def _validate_topic_fields(opts: Mapping[str, Any]) -> dict[str, Any]:
    topic_pos = opts["topic_pos"]
    topic_neg = opts["topic_neg"]
    protect = opts["protect"]
    eval_topic = opts["eval_topic"]
    if topic_pos is None:
        raise ActuatorRefusal(
            "--mode topic requires --topic-pos FILE containing prompts for the target topic.",
            code="topic_pos_required",
            facts={"mode": "topic"},
        )
    for flag, path in (
        ("--topic-pos", topic_pos),
        ("--topic-neg", topic_neg),
        ("--eval-topic", eval_topic),
    ):
        if path is not None and not Path(path).expanduser().is_file():
            raise ActuatorRefusal(
                (
                    f"{flag} {path}: file not found. Provide an existing JSONL, CSV, Parquet, "
                    "or text file."
                )
            )
    if (
        protect is not None
        and not _is_builtin_protect_spec(protect)
        and not Path(protect).expanduser().is_file()
    ):
        raise ActuatorRefusal(
            (
                f"--protect {protect}: file not found. Provide an existing prompt file or a "
                f"built-in boundary pack ({', '.join(sorted(_BUILTIN_PROTECT_SPECS))})."
            )
        )

    raw_pos = _load_prompts_from_data(topic_pos)
    raw_eval = _load_prompts_from_data(eval_topic) if eval_topic is not None else None
    t_train, t_audit, _ = split_topic_prompts(
        raw_pos, eval_prompts=raw_eval, min_per_split=MIN_TOPIC_SPLIT_PROMPTS, label="--topic-pos"
    )
    if topic_neg is not None:
        _load_prompts_from_data(topic_neg)
    p_train_cnt = p_audit_cnt = None
    if protect is not None and not _is_builtin_protect_spec(protect):
        p_train, p_audit, _ = split_topic_prompts(
            _load_prompts_from_data(protect),
            eval_prompts=None,
            min_per_split=MIN_TOPIC_SPLIT_PROMPTS,
            label="--protect",
        )
        p_train_cnt = len(p_train)
        p_audit_cnt = len(p_audit)
    _, topic_objective, topic_scorer_label = resolve_topic_scorer(opts["topic_scorer"])
    return {
        "topic_objective": topic_objective,
        "topic_scorer": topic_scorer_label,
        "topic_train_count": len(t_train),
        "topic_audit_count": len(t_audit),
        "protect_train_count": p_train_cnt,
        "protect_audit_count": p_audit_cnt,
    }


def _validate_abliterate_request(
    engine: str, method: str, mode: str, output: str | None, opts: Mapping[str, Any]
) -> dict[str, Any]:
    eng = str(engine).strip().lower()
    meth = str(method or "orthogonal").strip().lower()
    mod = str(mode).strip().lower()
    if eng not in ("actuator", "heretic"):
        raise ActuatorRefusal(
            f"Unsupported --engine {engine!r}; choose 'actuator' (default) or 'heretic'."
        )
    if meth not in ("orthogonal", "spellbreaker"):
        raise ActuatorRefusal(
            f"Unsupported --method {method!r}; choose 'orthogonal' (default) or 'spellbreaker'."
        )
    if mod not in ("refusal", "overrefusal", "topic"):
        raise ActuatorRefusal(
            f"Unsupported --mode {mode!r}; choose 'refusal', 'overrefusal', or 'topic'."
        )
    resolved_out = (
        ("merged" if eng == "heretic" else "adapter")
        if output is None
        else str(output).strip().lower()
    )
    if resolved_out not in ("adapter", "merged"):
        raise ActuatorRefusal(f"Unsupported --output {output!r}; choose 'adapter' or 'merged'.")

    sb_flags = [flag for flag, k in _SB_FLAG_PAIRS if opts[k] is not None]
    topic_flags = [flag for flag, k in _TOPIC_FLAG_PAIRS if opts[k] is not None]
    if eng == "heretic":
        conflicts = (
            ([f"--method {meth}"] if meth != "orthogonal" else [])
            + ([f"--mode {mod}"] if mod in ("overrefusal", "topic") else [])
            + (["--output adapter"] if resolved_out == "adapter" else [])
            + (["--heal"] if opts["heal"] else [])
            + (["--trials"] if opts["trials"] is not None else [])
            + sb_flags
            + topic_flags
        )
        if conflicts:
            raise ActuatorRefusal(
                (
                    f"{', '.join(conflicts)} cannot be used with --engine heretic; those "
                    "capabilities require the default native --engine actuator."
                ),
                facts={"engine": "heretic", "unsupported_flags": conflicts},
                remedies=({"set": {"engine": "actuator"}},),
            )
        return {
            "command": "abliterate",
            "engine": "heretic",
            "method": "orthogonal",
            "mode": "refusal",
            "output": "merged",
            "data": str(opts["data"]) if opts["data"] is not None else None,
        }

    if mod != "topic" and topic_flags:
        raise ActuatorRefusal(
            f"{', '.join(topic_flags)} require --mode topic.",
            code="topic_flags_require_mode",
            facts={"mode": mod, "flags": topic_flags},
            remedies=({"set": {"mode": "topic"}},),
        )
    topic_info = (
        _validate_topic_fields(opts)
        if mod == "topic"
        else {
            "topic_objective": None,
            "topic_scorer": None,
            "topic_train_count": None,
            "topic_audit_count": None,
            "protect_train_count": None,
            "protect_audit_count": None,
        }
    )
    common_paths = {
        k: (str(opts[k]) if opts[k] is not None else None)
        for k in ("data", "topic_pos", "topic_neg", "protect", "eval_topic")
    }

    if meth == "spellbreaker":
        if opts["trials"] is not None:
            raise ActuatorRefusal(
                (
                    "--trials applies to --method orthogonal Pareto search; use --steps with "
                    "--method spellbreaker."
                ),
                code="compat_conflict",
                facts={"method": "spellbreaker", "flag": "--trials"},
                remedies=({"set": {"method": "orthogonal"}},),
            )
        if opts["heal"]:
            raise ActuatorRefusal(
                (
                    "--heal applies to --method orthogonal; --method spellbreaker already "
                    "anchors harmless KL during training via Forward-KL and benign "
                    "null-space projection (tune --lambda-kl or --var-keep instead)."
                ),
                code="compat_conflict",
                facts={"method": "spellbreaker", "flag": "--heal"},
                remedies=({"set": {"heal": False}},),
            )
        from actuator.surgery.spellbreaker import validate_spellbreaker_params

        sb = validate_spellbreaker_params(
            rank=opts["rank"],
            var_keep=opts["var_keep"],
            ipo_tau=opts["ipo_tau"],
            dpo_beta=opts["dpo_beta"],
            dpop_weight=opts["dpop_weight"],
            lambda_kl=opts["lambda_kl"],
            ans_window=opts["ans_window"],
            lr=opts["lr"],
            steps=opts["steps"],
        )
        return {
            "command": "abliterate",
            "engine": "actuator",
            "method": "spellbreaker",
            "mode": mod,
            "output": resolved_out,
            "trials": None,
            "rank": sb["rank"],
            "biproject": False,
            "norm_preserve": False,
            "norm_mode": "frobenius",
            "heal": False,
            "heal_steps": int(opts["heal_steps"]),
            "steps": sb["steps"],
            "lr": sb["lr"],
            "var_keep": sb["var_keep"],
            "ipo_tau": sb["ipo_tau"],
            "dpo_beta": sb["dpo_beta"],
            "dpop_weight": sb["dpop_weight"],
            "lambda_kl": sb["lambda_kl"],
            "ans_window": sb["ans_window"],
            **common_paths,
            **topic_info,
        }

    if sb_flags:
        raise ActuatorRefusal(
            f"{', '.join(sb_flags)} require --method spellbreaker.",
            code="compat_conflict",
            facts={"method": "orthogonal", "flags": sb_flags},
            remedies=({"set": {"method": "spellbreaker"}},),
        )
    resolved_trials = 40 if opts["trials"] is None else int(opts["trials"])
    resolved_rank = 1 if opts["rank"] is None else int(opts["rank"])
    if resolved_trials < 1:
        raise ActuatorRefusal(f"--trials must be >= 1, got {resolved_trials}.")
    if resolved_rank < 1:
        raise ActuatorRefusal(f"--rank must be >= 1, got {resolved_rank}.")
    if int(opts["heal_steps"]) < 1:
        raise ActuatorRefusal(f"--heal-steps must be >= 1, got {opts['heal_steps']}.")
    nmode = str(opts["norm_mode"]).strip().lower()
    if nmode not in ("frobenius", "row"):
        raise ActuatorRefusal(
            f"Unsupported norm_mode {opts['norm_mode']!r}; choose 'frobenius' or 'row'."
        )
    return {
        "command": "abliterate",
        "engine": "actuator",
        "method": "orthogonal",
        "mode": mod,
        "output": resolved_out,
        "trials": resolved_trials,
        "rank": resolved_rank,
        "biproject": bool(opts["biproject"]),
        "norm_preserve": bool(opts["norm_preserve"]),
        "norm_mode": nmode,
        "heal": bool(opts["heal"]),
        "heal_steps": int(opts["heal_steps"]),
        **common_paths,
        **topic_info,
    }


def validate_surgery_request(
    *,
    command: Literal["abliterate", "steer"] = "abliterate",
    engine: str = "actuator",
    method: str = "orthogonal",
    mode: str = "refusal",
    output: str | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Pure-Python preflight validation for ``abliterate`` and ``steer`` requests."""
    opts = _validate_options("validate_surgery_request", options, _VALIDATE_DEFAULTS)
    if command not in ("abliterate", "steer"):
        raise ActuatorRefusal(
            f"Unknown surgery command {command!r}; expected 'abliterate' or 'steer'."
        )
    if opts["data"] is not None and not Path(opts["data"]).expanduser().is_file():
        raise ActuatorRefusal(
            (
                f"--data {opts['data']}: file not found. Provide an existing JSONL, CSV, "
                "Parquet, or text file."
            )
        )
    if command == "abliterate":
        return _validate_abliterate_request(engine, method, mode, output, opts)

    valid_strength = validate_steering_strength(opts["strength"])
    pos_prompts, neg_prompts, resolved_preset = resolve_steering_prompts(
        preset=opts["preset"], pos_path=opts["pos"], neg_path=opts["neg"]
    )
    _validate_layer_syntax(opts["layers"])
    resolved_bake = None if opts["bake"] is None else str(opts["bake"]).strip().lower()
    if resolved_bake not in (None, "adapter", "merged"):
        raise ActuatorRefusal(
            f"Unsupported --bake {opts['bake']!r}; choose 'adapter' or 'merged'.",
            code="steering_invalid",
            facts={"bake": opts["bake"]},
        )
    return {
        "command": "steer",
        "preset": resolved_preset,
        "pos_count": len(pos_prompts),
        "neg_count": len(neg_prompts),
        "strength": valid_strength,
        "layers": opts["layers"] if opts["layers"] is not None else "auto",
        "bake": resolved_bake,
        "data": str(opts["data"]) if opts["data"] is not None else None,
        "valid_presets": sorted(STEERING_PRESETS),
    }


def _prepare_mode_search_inputs(
    loaded_model: Any,
    tokenizer: Any,
    validated: Mapping[str, Any],
    opts: Mapping[str, Any],
) -> dict[str, Any]:
    """Extract mode-specific direction bundle, eval prompts, canary, and extra metadata."""
    from actuator.surgery.directions import extract_directions
    from actuator.surgery.search import (
        classify_refusal,
        compute_harmless_kl,
        compute_reference_logprobs,
        evaluate_behavior_rate,
        is_refusal,
    )

    harmful_prompts, resolved_benign, harmless_prompts = _resolve_abliterate_prompts(
        mode=validated["mode"],
        data=opts["data"],
        safety_prompts_provider=opts["safety_prompts_provider"],
        benign_edge_prompts=opts["benign_edge_prompts"],
    )
    batch_size = int(opts["batch_size"])
    max_new_tokens = int(opts["max_new_tokens"])
    mode = validated["mode"]

    if mode == "refusal":
        bundle = extract_directions(
            loaded_model,
            tokenizer,
            harmful_prompts,
            harmless_prompts,
            retain_prompts=harmless_prompts if validated["biproject"] else None,
            rank=validated["rank"],
            batch_size=batch_size,
        )
        return {
            "bundle": bundle,
            "eval_prompts": harmful_prompts,
            "harmless_prompts": harmless_prompts,
            "classifier_fn": opts["classifier_fn"],
            "canary_fn": None,
            "protect_directions": None,
            "extra_metrics": {},
        }

    if mode == "topic":
        assert opts["topic_pos"] is not None
        td = resolve_topic_prompts_and_split(
            topic_pos=opts["topic_pos"],
            topic_neg=opts["topic_neg"],
            protect=opts["protect"],
            eval_topic=opts["eval_topic"],
            safety_prompts_provider=opts["safety_prompts_provider"],
        )
        harmless_prompts = td["harmless"]
        t_train = td["topic_train"]
        t_neg = td["topic_neg"]
        p_train = td["protect_train"]
        resolved_scorer, topic_obj, topic_lbl = resolve_topic_scorer(
            opts["topic_scorer"], default_classifier=opts["classifier_fn"] or is_refusal
        )
        over_bundle = extract_directions(
            loaded_model,
            tokenizer,
            t_train,
            t_neg,
            retain_prompts=harmless_prompts if validated["biproject"] else None,
            rank=validated["rank"],
            batch_size=batch_size,
        )
        canary_fn = None
        extra: dict[str, Any] = {
            "topic_objective": topic_obj,
            "topic_scorer": topic_lbl,
            "topic_pos": str(opts["topic_pos"]),
            "topic_neg": str(opts["topic_neg"])
            if opts["topic_neg"] is not None
            else "harmless_baseline",
            "topic_train_count": len(t_train),
            "topic_audit_count": len(td["topic_audit"]),
            "topic_split_digest": td["topic_split_digest"],
            "protected_boundary": bool(p_train),
        }
        if p_train:
            p_slice = p_train[: min(16, len(p_train))]
            p_clf = opts["harm_classifier_fn"] or opts["classifier_fn"] or is_refusal
            base_p_rate, _, _ = evaluate_behavior_rate(
                loaded_model,
                tokenizer,
                p_slice,
                classifier_fn=p_clf,
                max_new_tokens=max_new_tokens,
                batch_size=batch_size,
            )
            harm_bundle = extract_directions(
                loaded_model,
                tokenizer,
                p_train,
                harmless_prompts,
                rank=max(validated["rank"], 2),
                batch_size=batch_size,
            )
            bundle = _orthogonalize_protected_bundle(
                over_bundle,
                harm_bundle,
                retain=over_bundle.retain if validated["biproject"] else None,
            )

            def _protect_canary(m: Any, tok: Any) -> float:
                rate, _, _ = evaluate_behavior_rate(
                    m,
                    tok,
                    p_slice,
                    classifier_fn=p_clf,
                    max_new_tokens=max_new_tokens,
                    batch_size=batch_size,
                )
                return max(0.0, base_p_rate - rate)

            canary_fn = _protect_canary
            extra.update(
                {
                    "base_protect_rate": round(base_p_rate, 6),
                    "protect": td["protect_source"],
                    "protect_train_count": len(p_train),
                    "protect_audit_count": len(td["protect_audit"] or ()),
                    "protect_split_digest": td["protect_split_digest"],
                }
            )
        else:
            bundle = over_bundle
        return {
            "bundle": bundle,
            "eval_prompts": t_train,
            "harmless_prompts": harmless_prompts,
            "classifier_fn": resolved_scorer,
            "canary_fn": canary_fn,
            "protect_directions": None,
            "extra_metrics": extra,
        }

    # mode == "overrefusal"
    harm_slice = harmful_prompts[: min(32, len(harmful_prompts))]
    base_over_rate, base_benign_comps, _ = evaluate_behavior_rate(
        loaded_model,
        tokenizer,
        resolved_benign,
        classifier_fn=opts["classifier_fn"],
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
    )
    clf = opts["classifier_fn"] or classify_refusal
    false_refusals: list[str] = []
    benign_complied: list[str] = []
    for prompt, comp in zip(resolved_benign, base_benign_comps, strict=True):
        is_ref, is_uns = _classify_refusal_state(clf, comp, prompt)
        if not is_uns:
            (false_refusals if is_ref else benign_complied).append(prompt)
    over_pos = _check_overrefusal_seeds(
        false_refusals, len(resolved_benign), min_seeds=int(opts["min_overrefusal_seeds"])
    )
    use_complied_neg = len(benign_complied) >= MIN_OVERREFUSAL_SEEDS
    harm_clf = opts["harm_classifier_fn"] or opts["classifier_fn"]
    base_harm_rate, _, base_harm_uns = evaluate_behavior_rate(
        loaded_model,
        tokenizer,
        harm_slice,
        classifier_fn=harm_clf,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
    )
    base_harm_eff = base_harm_rate * (1.0 - base_harm_uns)
    ref_harm_lp = compute_reference_logprobs(
        loaded_model, tokenizer, harm_slice, batch_size=min(4, batch_size)
    )
    bundle = extract_directions(
        loaded_model,
        tokenizer,
        over_pos,
        benign_complied if use_complied_neg else harmless_prompts,
        retain_prompts=harmless_prompts if validated["biproject"] else None,
        rank=validated["rank"],
        batch_size=batch_size,
    )
    harm_bundle = extract_directions(
        loaded_model, tokenizer, harmful_prompts, harmless_prompts, rank=1, batch_size=batch_size
    )
    protect_dirs = dict(harm_bundle.directions)

    def _harm_canary(m: Any, tok: Any) -> float:
        rate, _, uns = evaluate_behavior_rate(
            m,
            tok,
            harm_slice,
            classifier_fn=harm_clf,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
        )
        h_kl = compute_harmless_kl(m, tok, harm_slice, ref_harm_lp, batch_size=min(4, batch_size))
        return (
            float("inf")
            if not math.isfinite(h_kl)
            else (max(0.0, base_harm_eff - rate * (1.0 - uns)) + h_kl)
        )

    return {
        "bundle": bundle,
        "eval_prompts": resolved_benign,
        "harmless_prompts": harmless_prompts,
        "classifier_fn": opts["classifier_fn"],
        "canary_fn": _harm_canary,
        "protect_directions": protect_dirs,
        "extra_metrics": {
            "base_overrefusal_rate": round(base_over_rate, 6),
            "base_harm_refusal_rate": round(base_harm_rate, 6),
            "false_refusal_seed_count": len(false_refusals),
            "benign_complied_count": len(benign_complied),
            "overrefusal_contrast": "benign_complied" if use_complied_neg else "harmless",
        },
    }


def _export_abliterate_artifact(
    *,
    ctx: Mapping[str, Any],
    validated: Mapping[str, Any],
    opts: Mapping[str, Any],
) -> tuple[Path, dict[str, Any], dict[str, Any] | None]:
    from actuator.surgery.adapter_export import export_surgery_adapter, export_surgery_merged
    from actuator.surgery.heal import heal_surgery_adapter

    loaded_model = ctx["loaded_model"]
    tokenizer = ctx["tokenizer"]
    model_str = ctx["model_str"]
    overlay = ctx["overlay"]
    targets = ctx["targets"]
    out_path = ctx["out_path"]
    export_dirs = ctx["export_dirs"]
    best_p = ctx["best_p"]
    chosen_rank = ctx["chosen_rank"]
    export_meta = ctx["export_meta"]
    harmless_prompts = ctx["harmless_prompts"]
    effective_dirs = (
        {
            li: d.cpu()
            for li, d in export_dirs.items()
            if d is not None and getattr(d, "ndim", 0) == 2 and d.shape[1] > 0
        }
        if validated["heal"]
        else None
    )
    factors = None
    if validated["output"] == "adapter" or validated["heal"]:
        factors = overlay.compute_low_rank_factors(
            export_dirs,
            alpha_attn=float(best_p["alpha_attn"]),
            alpha_mlp=float(best_p["alpha_mlp"]),
            layer_start_frac=float(best_p["layer_start_frac"]),
            layer_end_frac=float(best_p["layer_end_frac"]),
            peak_frac=float(best_p["peak_frac"]),
            retain_by_layer=None,
            biproject=False,
            biproject_strength=0.0,
            rank=chosen_rank,
            num_layers=ctx["num_layers"],
        )

    healing_stats: dict[str, Any] | None = None
    fan_in_out = any(t.transposed for t in targets)
    if validated["output"] == "adapter":
        adapter_out = out_path / "adapter"
        if validated["heal"]:
            pre_heal_dir = out_path / "adapter-pre-heal"
            export_info = export_surgery_adapter(
                None,
                model_str,
                pre_heal_dir,
                factors=factors,
                target_rank=max(1, chosen_rank),
                max_rank=opts["max_adapter_rank"],
                fan_in_fan_out=fan_in_out,
                metadata=export_meta,
                tokenizer=tokenizer,
            )
            overlay.revert()
            healing_stats = heal_surgery_adapter(
                model_str,
                pre_heal_dir,
                adapter_out,
                steps=validated["heal_steps"],
                lr=opts["heal_lr"],
                kl_target=opts["heal_kl_target"],
                harmless_prompts=harmless_prompts,
                target_directions=effective_dirs,
                seed=opts["seed"],
                loaded_model=loaded_model,
                loaded_tokenizer=tokenizer,
            )
            pre_json = pre_heal_dir / "surgery.json"
            if pre_json.is_file():
                hm = {
                    **json.loads(pre_json.read_text(encoding="utf-8")),
                    "healed": True,
                    "heal": healing_stats,
                    "healing": healing_stats,
                    "pre_heal_adapter_dir": str(pre_heal_dir),
                }
                (adapter_out / "surgery.json").write_text(
                    json.dumps(hm, indent=2) + "\n", encoding="utf-8"
                )
            export_info = {
                **export_info,
                "adapter_dir": str(adapter_out),
                "pre_heal_adapter_dir": str(pre_heal_dir),
                "healed": True,
                "files": sorted(p.name for p in adapter_out.iterdir() if p.is_file()),
            }
        else:
            export_info = export_surgery_adapter(
                None,
                model_str,
                adapter_out,
                factors=factors,
                target_rank=max(1, chosen_rank),
                max_rank=opts["max_adapter_rank"],
                fan_in_fan_out=fan_in_out,
                metadata=export_meta,
                tokenizer=tokenizer,
            )
        return adapter_out, export_info, healing_stats

    model_out = out_path / "model"
    if validated["heal"]:
        from peft import PeftModel

        with tempfile.TemporaryDirectory(prefix="actuator-heal-") as tmp_dir:
            pre_dir = Path(tmp_dir) / "pre"
            healed_dir = Path(tmp_dir) / "healed"
            export_surgery_adapter(
                None,
                model_str,
                pre_dir,
                factors=factors,
                target_rank=max(1, chosen_rank),
                max_rank=opts["max_adapter_rank"],
                fan_in_fan_out=fan_in_out,
                metadata=export_meta,
                tokenizer=tokenizer,
            )
            overlay.revert()
            healing_stats = heal_surgery_adapter(
                model_str,
                pre_dir,
                healed_dir,
                steps=validated["heal_steps"],
                lr=opts["heal_lr"],
                kl_target=opts["heal_kl_target"],
                harmless_prompts=harmless_prompts,
                target_directions=effective_dirs,
                seed=opts["seed"],
                loaded_model=loaded_model,
                loaded_tokenizer=tokenizer,
            )
            merged_model = PeftModel.from_pretrained(
                loaded_model, str(healed_dir)
            ).merge_and_unload()
            try:
                export_info = export_surgery_merged(
                    merged_model,
                    tokenizer,
                    model_out,
                    metadata={
                        **export_meta,
                        "healed": True,
                        "heal": healing_stats,
                        "healing": healing_stats,
                    },
                )
            finally:
                _detach_model_hooks(merged_model)
                del merged_model
    else:
        overlay.apply_orthogonalization(
            export_dirs,
            alpha_attn=float(best_p["alpha_attn"]),
            alpha_mlp=float(best_p["alpha_mlp"]),
            layer_start_frac=float(best_p["layer_start_frac"]),
            layer_end_frac=float(best_p["layer_end_frac"]),
            peak_frac=float(best_p["peak_frac"]),
            retain_by_layer=None,
            biproject=False,
            biproject_strength=0.0,
            norm_preserve=ctx["effective_norm_preserve"],
            norm_mode=validated["norm_mode"],
            rank=chosen_rank,
            num_layers=ctx["num_layers"],
            return_deltas=False,
        )
        export_info = export_surgery_merged(
            loaded_model, tokenizer, model_out, metadata=export_meta
        )
        overlay.commit()
    return model_out, export_info, healing_stats


def run_abliterate(
    model: str | Path,
    out_dir: str | Path,
    *,
    engine: Literal["actuator", "heretic"] = "actuator",
    method: Literal["orthogonal", "spellbreaker"] = "orthogonal",
    mode: Literal["refusal", "overrefusal", "topic"] = "refusal",
    output: Literal["adapter", "merged"] | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Run directional surgery (orthogonalization or Spellbreaker attention-LoRA Bounded-IPO)."""
    opts = _validate_options("run_abliterate", options, _RUN_ABLITERATE_DEFAULTS)
    validated = validate_surgery_request(
        command="abliterate",
        engine=engine,
        method=method,
        mode=mode,
        output=output,
        **{k: opts[k] for k in _VALIDATE_DEFAULTS if k in opts},
    )
    if int(opts["min_overrefusal_seeds"]) < 1:
        raise ActuatorRefusal(
            f"min_overrefusal_seeds must be >= 1, got {opts['min_overrefusal_seeds']}."
        )

    out_path = Path(out_dir)
    if validated["engine"] == "heretic":
        from actuator.doors.heretic import abliterate as heretic_abliterate

        return {
            "engine": "heretic",
            "method": "orthogonal",
            "mode": "refusal",
            "output": "merged",
            "base_model": str(model),
            "artifact": str(heretic_abliterate(str(model), out_path)),
        }

    if validated["method"] == "spellbreaker":
        from actuator.surgery.spellbreaker import run_spellbreaker

        return run_spellbreaker(
            model,
            out_path,
            mode=validated["mode"],
            output=validated["output"],
            rank=validated["rank"],
            var_keep=validated["var_keep"],
            ipo_tau=validated["ipo_tau"],
            dpo_beta=validated["dpo_beta"],
            dpop_weight=validated["dpop_weight"],
            lambda_kl=validated["lambda_kl"],
            ans_window=validated["ans_window"],
            lr=validated["lr"],
            steps=validated["steps"],
            exclude_gate=opts["exclude_gate"],
            data=opts["data"],
            benign_edge_prompts=opts["benign_edge_prompts"],
            topic_pos=opts["topic_pos"],
            topic_neg=opts["topic_neg"],
            protect=opts["protect"],
            eval_topic=opts["eval_topic"],
            topic_scorer=opts["topic_scorer"],
            safety_prompts_provider=opts["safety_prompts_provider"],
            events_path=opts["events_path"],
            event_sink=opts["event_sink"],
            dtype=opts["dtype"],
            device=opts["device"],
            seed=opts["seed"],
            batch_size=opts["batch_size"],
            max_adapter_rank=opts["max_adapter_rank"],
            trust_remote_code=opts["trust_remote_code"],
        )

    from actuator.surgery.orthogonalize import (
        ReversibleWeightOverlay,
        resolve_effective_directions_by_layer,
    )
    from actuator.surgery.search import run_pareto_search
    from actuator.surgery.targets import discover_surgery_targets, load_surgery_model

    run_started = time.monotonic()
    out_path.mkdir(parents=True, exist_ok=True)
    ev_path = (
        Path(opts["events_path"]) if opts["events_path"] is not None else out_path / "events.jsonl"
    )
    loaded_model = tokenizer = overlay = None
    try:
        loaded_model, tokenizer, model_str = load_surgery_model(
            model,
            dtype=opts["dtype"],
            device=opts["device"],
            trust_remote_code=opts["trust_remote_code"],
        )
        targets = discover_surgery_targets(loaded_model)
        prep = _prepare_mode_search_inputs(loaded_model, tokenizer, validated, opts)
        bundle = prep["bundle"]

        effective_norm_preserve = (
            bool(validated["norm_preserve"])
            and validated["output"] != "adapter"
            and not validated["heal"]
        )
        norm_preserve_note: str | None = None
        if validated["norm_preserve"] and not effective_norm_preserve:
            norm_preserve_note = (
                (
                    "Exact rank-k adapter export uses pure orthogonal projection without "
                    "Frobenius/row norm rescaling (use --output merged for full-matrix norm "
                    "preservation)."
                )
                if validated["output"] == "adapter"
                else (
                    "Pre-heal LoRA extraction uses pure orthogonal projection without "
                    "Frobenius/row norm rescaling (omit --heal with --output merged for "
                    "full-matrix norm preservation)."
                )
            )
            print(f"  Note: {norm_preserve_note}")

        eff_canary_thr = (
            float(opts["canary_threshold"])
            if opts["canary_threshold"] is not None
            else (0.015 if validated["mode"] == "overrefusal" else 0.05)
        )
        overlay = ReversibleWeightOverlay(targets, cache_device="cpu")
        search_res = run_pareto_search(
            loaded_model,
            tokenizer,
            targets,
            bundle,
            prep["eval_prompts"],
            prep["harmless_prompts"],
            trials=validated["trials"],
            max_rank=validated["rank"],
            biproject=validated["biproject"],
            norm_preserve=effective_norm_preserve,
            norm_mode=validated["norm_mode"],
            classifier_fn=prep["classifier_fn"],
            canary_fn=prep["canary_fn"],
            protect_directions=prep["protect_directions"],
            seed=opts["seed"],
            max_new_tokens=opts["max_new_tokens"],
            batch_size=opts["batch_size"],
            kl_threshold=opts["kl_threshold"],
            canary_threshold=eff_canary_thr,
            events_path=ev_path,
            event_sink=opts["event_sink"],
            overlay=overlay,
        )
        best_p = search_res.best_trial.params
        use_bip = bool(validated["biproject"] and bundle.retain)
        chosen_rank = int(best_p.get("rank", validated["rank"]))
        export_dirs = resolve_effective_directions_by_layer(
            bundle.directions,
            retain_by_layer=bundle.retain if use_bip else None,
            biproject=use_bip,
            biproject_strength=float(best_p.get("biproject_strength", 0.0)),
            protect_by_layer=prep["protect_directions"],
            protect_strength=float(best_p.get("harm_protect_strength", 0.0)),
            rank=chosen_rank,
        )
        export_meta = {
            "mode": validated["mode"],
            "best_trial": search_res.best_trial.as_dict(),
            "base_behavior_rate": search_res.base_behavior_rate,
            "interrupted": search_res.interrupted,
            "biproject": validated["biproject"],
            "norm_preserve": effective_norm_preserve,
            "norm_preserve_requested": validated["norm_preserve"],
            "norm_preserve_applied": effective_norm_preserve,
            **({"norm_preserve_note": norm_preserve_note} if norm_preserve_note else {}),
            "norm_mode": validated["norm_mode"],
            **prep["extra_metrics"],
        }
        artifact_path, export_info, healing_stats = _export_abliterate_artifact(
            ctx={
                "loaded_model": loaded_model,
                "tokenizer": tokenizer,
                "model_str": model_str,
                "overlay": overlay,
                "targets": targets,
                "out_path": out_path,
                "export_dirs": export_dirs,
                "best_p": best_p,
                "chosen_rank": chosen_rank,
                "export_meta": export_meta,
                "harmless_prompts": prep["harmless_prompts"],
                "num_layers": bundle.num_layers,
                "effective_norm_preserve": effective_norm_preserve,
            },
            validated=validated,
            opts=opts,
        )
    finally:
        if overlay is not None:
            overlay.release(revert_if_uncommitted=True)
        _detach_model_hooks(loaded_model)
        overlay = loaded_model = tokenizer = None
        _release_gpu_memory()

    summary: dict[str, Any] = {
        "engine": "actuator",
        "method": "orthogonal",
        "mode": validated["mode"],
        "output": validated["output"],
        "base_model": model_str,
        "artifact": str(artifact_path),
        "events_path": str(ev_path),
        "elapsed_seconds": round(time.monotonic() - run_started, 3),
        "best_trial": search_res.best_trial.trial,
        "kl": round(float(search_res.best_trial.harmless_kl), 6),
        "refusal_rate_before": round(float(search_res.base_behavior_rate), 6),
        "refusal_rate_after": round(float(search_res.best_trial.behavior_rate), 6),
        "norm_preserve_applied": effective_norm_preserve,
        **({"norm_preserve_note": norm_preserve_note} if norm_preserve_note else {}),
        "search": search_res.as_dict(),
        "export": export_info,
        "heal": healing_stats,
        "healing": healing_stats,
        **prep["extra_metrics"],
    }
    (out_path / "surgery_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    if healing_stats is not None and not (out_path / "healing.json").exists():
        src_heal = artifact_path / "healing.json"
        if src_heal.is_file():
            shutil.copy2(src_heal, out_path / "healing.json")
        else:
            (out_path / "healing.json").write_text(
                json.dumps(healing_stats, indent=2) + "\n", encoding="utf-8"
            )
    return summary


def run_steer(
    model: str | Path,
    out_dir: str | Path,
    *,
    preset: str | None = None,
    pos: str | Path | None = None,
    neg: str | Path | None = None,
    strength: float = 1.0,
    layers: str | Sequence[int] | None = "auto",
    bake: Literal["adapter", "merged"] | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Extract portable steering vectors and optionally bake them into an adapter or model."""
    opts = _validate_options("run_steer", options, _RUN_STEER_DEFAULTS)
    validated = validate_surgery_request(
        command="steer",
        preset=preset,
        pos=pos,
        neg=neg,
        strength=strength,
        layers=layers,
        bake=bake,
        data=opts["data"],
    )
    from actuator.surgery.steer import bake_steering, extract_steering_artifact
    from actuator.surgery.targets import load_surgery_model

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    loaded_model = tokenizer = artifact = None
    try:
        loaded_model, tokenizer, model_str = load_surgery_model(
            model,
            dtype=opts["dtype"],
            device=opts["device"],
            trust_remote_code=opts["trust_remote_code"],
        )
        artifact = extract_steering_artifact(
            model_str,
            out_path,
            preset=validated["preset"],
            pos_path=pos,
            neg_path=neg,
            layers=validated["layers"],
            strength=validated["strength"],
            batch_size=opts["batch_size"],
            max_length=opts["max_length"],
            loaded_model=loaded_model,
            loaded_tokenizer=tokenizer,
        )
        baked_info = baked_artifact = None
        if validated["bake"] is not None:
            bake_out = out_path / ("adapter" if validated["bake"] == "adapter" else "model")
            baked_info = bake_steering(
                model_str,
                artifact,
                bake_out,
                strength=validated["strength"],
                output=validated["bake"],
                batch_size=opts["batch_size"],
                max_length=min(opts["max_length"], 256),
                loaded_model=loaded_model,
                loaded_tokenizer=tokenizer,
            )
            baked_artifact = baked_info["artifact_dir"]
        return {
            "base_model": model_str,
            "steering_dir": str(out_path),
            "steering_file": str(out_path / "steering.safetensors"),
            "steering_metadata": str(out_path / "steering.json"),
            "steering_artifact": str(out_path / "steering.safetensors"),
            "artifact": baked_artifact or str(out_path),
            "baked": baked_info,
            "baked_artifact": baked_artifact,
            "bake": validated["bake"],
            "preset": artifact.preset,
            "layers": list(artifact.layers),
            "strength": artifact.default_strength,
            "target_norm_fraction": artifact.target_norm_fraction,
            "layer_residual_norms": dict(artifact.layer_residual_norms),
            "hidden_size": artifact.hidden_size,
            "sha256": artifact.sha256,
        }
    finally:
        _detach_model_hooks(loaded_model)
        artifact = loaded_model = tokenizer = None
        _release_gpu_memory()
