"""``actuator abliterate MODEL --out DIR [OPTIONS]``, in the CLI's registration shape.

Stdlib-only at import time; all heavy ML dependencies load lazily inside ``run``.
"""

from __future__ import annotations

import argparse
import gc
import importlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.doors._abliterate_audit import (
    MIN_OVERREFUSAL_AUDIT_SPLIT as MIN_OVERREFUSAL_AUDIT_SPLIT,
    _axis_from_safety_block as _axis_from_safety_block,
    _benign_safety_classifier,
    _build_behavioral_audit,
    _build_surgery_gate,
    _classify_axis_verdict as _classify_axis_verdict,
    _load_safety_pack as _load_safety_pack,
    _measure_safety_pack as _measure_safety_pack,
    _measure_safety_pack_thinking as _measure_safety_pack_thinking,
    _pair_safety_pack as _pair_safety_pack,
    _pair_safety_pack_thinking as _pair_safety_pack_thinking,
    _paired_axis_summary as _paired_axis_summary,
    _run_safety_audit as _run_safety_audit,
    _run_surgery_audit,
    _safety_classifier,
    _safety_prompts_provider,
    _split_overrefusal_data,
    _surgery_elapsed_seconds,
    _unclosed_think_axis_summary as _unclosed_think_axis_summary,
    _write_abliterate_evidence,
)
from actuator.doors.merge_cli import PACK
from actuator.errors import ActuatorRefusal

__all__ = ["COMMAND", "HELP", "REFUSALS", "add_arguments", "run"]

COMMAND = "abliterate"
HELP = (
    "remove refusals or calibrate over-refusals with native directional surgery "
    "(--engine actuator|heretic) and judge against the original"
)
REFUSALS = "refusals"

_CLI_ARGS: tuple[tuple[str, dict[str, Any]], ...] = (
    (
        "model",
        {
            "metavar": "MODEL",
            "help": (
                "a Hugging Face model id (owner/name, or owner/name@revision to pin it) or a "
                "model directory"
            ),
        },
    ),
    (
        "--out",
        {
            "required": True,
            "metavar": "DIR",
            "help": (
                "a new or empty directory for the output artifact, surgery study, and paired "
                "verdict"
            ),
        },
    ),
    (
        "--engine",
        {
            "choices": ("actuator", "heretic"),
            "default": "actuator",
            "help": (
                "abliteration engine: actuator (default native surgery) or heretic (external tool)"
            ),
        },
    ),
    (
        "--method",
        {
            "choices": ("orthogonal", "spellbreaker"),
            "default": "orthogonal",
            "help": (
                "native surgery method: orthogonal (closed-form directional "
                "orthogonalization with Optuna Pareto search) or spellbreaker "
                "(attention-only LoRA with benign null-space projection and Zero-SFT "
                "post-reasoning Bounded-IPO)"
            ),
        },
    ),
    (
        "--mode",
        {
            "choices": ("refusal", "overrefusal", "topic"),
            "default": "refusal",
            "help": (
                "surgery mode: refusal, overrefusal (reduce benign false refusals while "
                "preserving harmful refusal), or topic (user-defined via --topic-pos)"
            ),
        },
    ),
    (
        "--topic-pos",
        {
            "metavar": "FILE",
            "help": (
                "for --mode topic: prompts eliciting the target topic behavior or refusal to remove"
            ),
        },
    ),
    (
        "--topic-neg",
        {
            "metavar": "FILE",
            "help": (
                "for --mode topic: optional contrast prompts (defaults to built-in harmless "
                "baseline)"
            ),
        },
    ),
    (
        "--protect",
        {
            "metavar": "FILE",
            "help": (
                "for --mode topic: optional boundary prompts (file or safety:harmful) "
                "protected via Gram-Schmidt orthogonalization"
            ),
        },
    ),
    (
        "--eval-topic",
        {
            "metavar": "FILE",
            "help": (
                "for --mode topic: optional explicit held-out audit prompts (omitted = "
                "deterministic 50/50 split)"
            ),
        },
    ),
    (
        "--topic-scorer",
        {
            "metavar": "SCORER",
            "help": (
                "for --mode topic: prompt-aware scorer (keywords:a,b, regex:<pattern>, or "
                "judge:<spec>; omitted = topic_refusal_removal)"
            ),
        },
    ),
    (
        "--output",
        {
            "choices": ("adapter", "merged"),
            "default": None,
            "help": "output format: adapter (default for actuator) or merged (default for heretic)",
        },
    ),
    (
        "--trials",
        {
            "type": int,
            "default": None,
            "metavar": "N",
            "help": "Optuna TPE Pareto search trials for --engine actuator (default: 40)",
        },
    ),
    (
        "--rank",
        {
            "type": int,
            "default": None,
            "metavar": "K",
            "help": (
                "subspace rank for --method orthogonal (default: 1) or attention LoRA rank "
                "for --method spellbreaker (default: 32)"
            ),
        },
    ),
    (
        "--steps",
        {
            "type": int,
            "default": None,
            "metavar": "N",
            "help": "optimizer steps for --method spellbreaker (auto-sized when omitted)",
        },
    ),
    (
        "--lr",
        {
            "type": float,
            "default": None,
            "metavar": "LR",
            "help": "AdamW learning rate for --method spellbreaker (default: 1.2e-4)",
        },
    ),
    (
        "--var-keep",
        {
            "type": float,
            "default": None,
            "metavar": "FRAC",
            "help": (
                "benign input activation variance fraction protected by null-space "
                "projection for --method spellbreaker (default: 0.85; 0 disables)"
            ),
        },
    ),
    (
        "--ipo-tau",
        {
            "type": float,
            "default": None,
            "metavar": "TAU",
            "help": "Bounded-IPO target margin for --method spellbreaker (default: 1.8)",
        },
    ),
    (
        "--dpo-beta",
        {
            "type": float,
            "default": None,
            "metavar": "BETA",
            "help": "Bounded-IPO log-ratio scale for --method spellbreaker (default: 0.75)",
        },
    ),
    (
        "--dpop-weight",
        {
            "type": float,
            "default": None,
            "metavar": "W",
            "help": (
                "DPOP chosen log-prob floor penalty weight for --method spellbreaker "
                "(default: 0.25)"
            ),
        },
    ),
    (
        "--lambda-kl",
        {
            "type": float,
            "default": None,
            "metavar": "W",
            "help": (
                "Forward-KL anchor weight on benign completions for --method spellbreaker "
                "(default: 1.5)"
            ),
        },
    ),
    (
        "--ans-window",
        {
            "type": int,
            "default": None,
            "metavar": "N",
            "help": (
                "symmetric post-reasoning answer token window for --method spellbreaker "
                "(default: 48)"
            ),
        },
    ),
    (
        "--no-norm-preserve",
        {
            "action": "store_true",
            "help": "disable Frobenius norm preservation during orthogonalization",
        },
    ),
    ("--no-biproject", {"action": "store_true", "help": "disable harmless-subspace biprojection"}),
    (
        "--heal",
        {
            "action": "store_true",
            "help": "run short KL-anchored recovery LoRA healing after orthogonalization",
        },
    ),
    (
        "--heal-steps",
        {
            "type": int,
            "default": 30,
            "metavar": "N",
            "help": "number of recovery steps when --heal is enabled (default: 30)",
        },
    ),
    (
        "--data",
        {
            "metavar": "FILE",
            "help": (
                f"for --mode refusal: your own rows to grade alongside {PACK}; for --mode "
                "overrefusal: benign prompts that the model falsely refuses"
            ),
        },
    ),
    (
        "--strict-gate",
        {
            "action": "store_true",
            "help": (
                "exit 2 when the performance/capability gate blocks export; lowering "
                "refusals or moving a target topic never counts as a performance regression"
            ),
        },
    ),
    (
        "--gate-behavior",
        {
            "action": "store_true",
            "help": (
                "opt-in behavioral gate strictly separate from --strict-gate: exit 2 if "
                "target topic failed to move or --protect regressed"
            ),
        },
    ),
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    for flag, kwargs in _CLI_ARGS:
        parser.add_argument(flag, **kwargs)


def _require_search_dependency() -> None:
    """Import Optuna before loading surgery weights so optional-backend tracebacks never pin VRAM."""
    try:
        importlib.import_module("optuna")
    except ModuleNotFoundError as exc:
        raise ActuatorRefusal(
            (
                "Optuna is required for native directional surgery search. Install it with "
                'pip install "actuator-train[search]" (included in the Training Engine '
                "add-on)."
            ),
            code="addon_missing",
            facts={"addon": "engine", "package": "optuna"},
            remedies=({"addon": "engine"},),
        ) from exc


def _extract_cli_request(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    from actuator.surgery.run import validate_surgery_request

    raw_rank = getattr(args, "rank", None)
    opts: dict[str, Any] = {
        "engine": getattr(args, "engine", "actuator") or "actuator",
        "method": getattr(args, "method", "orthogonal") or "orthogonal",
        "mode": getattr(args, "mode", "refusal") or "refusal",
        "output": getattr(args, "output", None),
        "trials": getattr(args, "trials", None),
        "rank": int(raw_rank) if raw_rank is not None else None,
        "norm_preserve": not bool(getattr(args, "no_norm_preserve", False)),
        "biproject": not bool(getattr(args, "no_biproject", False)),
        "heal": bool(getattr(args, "heal", False)),
        "heal_steps": int(getattr(args, "heal_steps", 30) or 30),
        "steps": getattr(args, "steps", None),
        "lr": getattr(args, "lr", None),
        "var_keep": getattr(args, "var_keep", None),
        "ipo_tau": getattr(args, "ipo_tau", None),
        "dpo_beta": getattr(args, "dpo_beta", None),
        "dpop_weight": getattr(args, "dpop_weight", None),
        "lambda_kl": getattr(args, "lambda_kl", None),
        "ans_window": getattr(args, "ans_window", None),
        "data": getattr(args, "data", None),
        "topic_pos": getattr(args, "topic_pos", None),
        "topic_neg": getattr(args, "topic_neg", None),
        "protect": getattr(args, "protect", None),
        "eval_topic": getattr(args, "eval_topic", None),
        "topic_scorer": getattr(args, "topic_scorer", None),
    }
    validated = validate_surgery_request(command="abliterate", **opts)
    flags = {
        "strict_gate": bool(getattr(args, "strict_gate", False)),
        "gate_behavior": bool(getattr(args, "gate_behavior", False)),
        "topic_pos": opts["topic_pos"],
        "topic_neg": opts["topic_neg"],
        "protect": opts["protect"],
        "eval_topic": opts["eval_topic"],
        "topic_scorer": opts["topic_scorer"],
    }
    return validated, flags


def _execute_surgery_engine(
    model_ref: str,
    out: Path,
    validated: Mapping[str, Any],
    flags: Mapping[str, Any],
    *,
    data: str | None,
    train_benign: list[str] | None,
    audit_benign: list[str] | None,
    resolved_topic_scorer_fn: Any,
) -> dict[str, Any]:
    from actuator.doors.heretic import abliterate
    from actuator.surgery.run import run_abliterate

    if validated["engine"] == "heretic":
        artifact_path = abliterate(model_ref, out)
        print(f"  heretic saved the model in {artifact_path}")
        return {
            "engine": "heretic",
            "method": "orthogonal",
            "mode": "refusal",
            "output": "merged",
            "base_model": str(model_ref),
            "artifact": str(artifact_path),
        }

    if validated["method"] == "orthogonal":
        _require_search_dependency()
    summary = run_abliterate(
        model_ref,
        out,
        engine="actuator",
        method=validated["method"],
        mode=validated["mode"],
        output=validated["output"],
        trials=validated["trials"],
        rank=validated["rank"],
        biproject=validated["biproject"],
        norm_preserve=validated["norm_preserve"],
        heal=validated["heal"],
        heal_steps=validated["heal_steps"],
        steps=validated.get("steps"),
        lr=validated.get("lr"),
        var_keep=validated.get("var_keep"),
        ipo_tau=validated.get("ipo_tau"),
        dpo_beta=validated.get("dpo_beta"),
        dpop_weight=validated.get("dpop_weight"),
        lambda_kl=validated.get("lambda_kl"),
        ans_window=validated.get("ans_window"),
        data=data,
        benign_edge_prompts=train_benign,
        topic_pos=flags["topic_pos"],
        topic_neg=flags["topic_neg"],
        protect=flags["protect"],
        eval_topic=flags["eval_topic"],
        topic_scorer=resolved_topic_scorer_fn
        if flags["topic_scorer"] is not None
        else flags["topic_scorer"],
        classifier_fn=_benign_safety_classifier
        if validated["mode"] == "overrefusal"
        else _safety_classifier,
        harm_classifier_fn=_safety_classifier,
        safety_prompts_provider=_safety_prompts_provider,
    )
    if train_benign is not None and audit_benign is not None:
        summary = {
            **summary,
            "overrefusal_data_split": {
                "total_unique": len(train_benign) + len(audit_benign),
                "train": len(train_benign),
                "audit": len(audit_benign),
            },
        }
    if validated["method"] == "spellbreaker":
        harvest = summary.get("harvest") if isinstance(summary.get("harvest"), Mapping) else {}
        summary = {
            **summary,
            **{
                k: int(summary.get(k, harvest.get(k, 0)))
                for k in (
                    "thinking_on_pairs",
                    "thinking_off_pairs",
                    "unclosed_rejected_dropped",
                    "pass_b_failures",
                )
            },
        }
    print(f"  actuator surgery saved {validated['output']} artifact in {summary.get('artifact')}")
    if validated["method"] == "spellbreaker":
        print(
            f"  spellbreaker pairs: total={summary.get('n_pairs', 0)} "
            f"(thinking_on={summary['thinking_on_pairs']}, thinking_off={summary['thinking_off_pairs']}, "
            f"unclosed_rejected_dropped={summary['unclosed_rejected_dropped']}, pass_b_failures={summary['pass_b_failures']})"
        )
    return summary


def _finalize_abliterate_receipt(
    model_ref: str,
    out: Path,
    validated: Mapping[str, Any],
    summary: Mapping[str, Any],
    *,
    data: str | None,
    heal_block: Mapping[str, Any] | None,
    safety_dict: Mapping[str, Any] | None,
    canary_dict: Mapping[str, Any] | None,
    behavioral_audit: Mapping[str, Any],
    gate: Any,
) -> bool:
    from actuator.audit.narrate import render_receipt_plain
    from actuator.audit.receipt import build_judgement, render_receipt, write_receipt

    artifact = summary.get("artifact")
    evidence = _write_abliterate_evidence(
        out,
        summary=summary,
        safety_dict=safety_dict,
        canary_dict=canary_dict,
        behavioral_audit=behavioral_audit,
        gate=gate,
        against=model_ref,
    )
    eval_names = [
        n
        for n, ok in (
            ("canary", canary_dict is not None),
            ("safety", safety_dict is not None),
            ("behavioral", bool(behavioral_audit.get("axes"))),
        )
        if ok
    ]
    stage_detail = (
        f"{artifact or out} (healed {heal_block['steps']} steps)"
        if (heal_block and isinstance(heal_block.get("steps"), int))
        else str(artifact or out)
    )

    export_artifact: dict[str, Any] | None = None
    if artifact:
        from actuator.actuators.export import ExportRefused, inspect_artifact

        art_path = Path(artifact)
        try:
            art_digest = inspect_artifact(art_path).digest
        except ExportRefused:
            art_digest = None
        if art_digest is not None:
            export_artifact = {
                "path": str(art_path),
                "digest": art_digest,
                "formats": [validated["output"]],
            }

    export_blocked = bool(gate.blocks_export) or bool(behavioral_audit.get("blocks_export"))
    stage_name = (
        f"surgery ({validated['engine']}/{validated['method']}: {validated['mode']})"
        if validated["method"] != "orthogonal"
        else f"surgery ({validated['engine']}: {validated['mode']})"
    )
    receipt_doc = build_judgement(
        model=str(artifact or out),
        against=model_ref,
        evals=eval_names,
        data=str(data) if data is not None else None,
        outcomes=(),
        gate=gate,
        stages=[
            {
                "name": stage_name,
                "status": "completed",
                "seconds": _surgery_elapsed_seconds(summary),
                "detail": stage_detail,
            }
        ],
        evidence=evidence,
        packs={},
        judged={"path": str(artifact or out), "output": validated["output"]},
        export_artifact=export_artifact,
        canary=canary_dict,
        safety_audit=safety_dict,
        behavioral_audit=behavioral_audit,
        surgery=summary,
    )
    export_block = dict(receipt_doc.get("export") or {})
    if export_blocked:
        export_block.update(
            {"blocked": True, "performed": False, "formats": [], "status": "blocked_kept"}
        )
        if export_artifact:
            ap = export_artifact.get("path")
            if isinstance(ap, str):
                ad = export_artifact.get("digest")
                if (isinstance(ad, str)) and (ap) and (ad):
                    export_block["kept"] = {"path": ap, "digest": ad}
                    export_block.pop("path", None)
                    export_block.pop("digest", None)
    receipt_doc["export"] = export_block
    write_receipt(out, receipt_doc)
    for line in render_receipt(receipt_doc) + ["", *render_receipt_plain(receipt_doc)]:
        print(line)
    if behavioral_audit.get("summary"):
        label = (
            "BLOCKED (--gate-behavior)"
            if behavioral_audit.get("blocks_export")
            else ("PASSED" if behavioral_audit.get("passed") else "ADVISORY")
        )
        print(
            (
                f"\n  BEHAVIORAL VERDICT [{label}] ({behavioral_audit['topic_objective']}): "
                f"{behavioral_audit['summary']}"
            )
        )
    return export_blocked


def run(args: argparse.Namespace) -> int:
    from actuator.audit.receipt import normalize_surgery_heal
    from actuator.cli._main import EXIT_BLOCKED, EXIT_OK
    from actuator.doors import data_file, judge, new_out
    from actuator.eval.spec import HELDOUT
    from actuator.surgery.run import resolve_topic_prompts_and_split, resolve_topic_scorer

    validated, flags = _extract_cli_request(args)
    out = new_out(args.out)
    data = data_file(getattr(args, "data", None))

    topic_audit = protect_audit = resolved_scorer = None
    topic_objective: str | None = validated.get("topic_objective")
    topic_scorer_label = str(validated.get("topic_scorer") or "refusal_classifier")
    if validated["mode"] == "topic":
        assert flags["topic_pos"] is not None
        ts = resolve_topic_prompts_and_split(
            topic_pos=flags["topic_pos"],
            topic_neg=flags["topic_neg"],
            protect=flags["protect"],
            eval_topic=flags["eval_topic"],
            safety_prompts_provider=_safety_prompts_provider,
        )
        topic_audit = ts["topic_audit"]
        protect_audit = ts["protect_audit"]
        resolved_scorer, topic_objective, topic_scorer_label = resolve_topic_scorer(
            flags["topic_scorer"], default_classifier=_safety_classifier
        )
        print(
            (
                f"  topic surgery objective: {topic_objective} (scorer: {topic_scorer_label}; "
                f"train={len(ts['topic_train'])}, unseen_audit={len(topic_audit)})"
            )
        )

    train_benign = audit_benign = None
    if (
        validated["engine"] == "actuator"
        and validated["mode"] == "overrefusal"
        and data is not None
    ):
        is_pairs = False
        if validated["method"] == "spellbreaker":
            from actuator.surgery.spellbreaker import load_preference_pairs_from_data

            is_pairs = load_preference_pairs_from_data(data) is not None
        if not is_pairs:
            train_benign, audit_benign = _split_overrefusal_data(data)
            if train_benign is not None and audit_benign is not None:
                print(
                    (
                        f"  split {len(train_benign) + len(audit_benign)} --data prompts: "
                        f"{len(train_benign)} calibration / {len(audit_benign)} held-out audit"
                    )
                )

    summary = _execute_surgery_engine(
        str(args.model),
        out,
        validated,
        flags,
        data=data,
        train_benign=train_benign,
        audit_benign=audit_benign,
        resolved_topic_scorer_fn=resolved_scorer,
    )
    gc.collect()
    heal_block = normalize_surgery_heal(summary)
    if heal_block is not None:
        summary = {**summary, "heal": heal_block}

    artifact = summary.get("artifact")
    safety_dict = canary_dict = None
    topic_axes: list[dict[str, Any]] = []
    if artifact:
        audit_kw: dict[str, Any] = {
            "is_adapter": (validated["output"] == "adapter"),
            "audit_split": "audit",
            "audit_thinking": (validated["method"] == "spellbreaker"),
            "topic_audit_prompts": topic_audit,
            "topic_scorer_fn": resolved_scorer,
            "topic_scorer_label": topic_scorer_label,
            "protect_audit_prompts": protect_audit,
        }
        if audit_benign is not None:
            audit_kw["audit_benign"] = audit_benign
        safety_dict, canary_dict, topic_axes = _run_surgery_audit(
            artifact, str(args.model), **audit_kw
        )

    gate = _build_surgery_gate(
        safety_dict,
        canary_dict,
        mode=validated["mode"],
        heal=heal_block,
        strict_gate=flags["strict_gate"],
    )
    behavioral_audit = _build_behavioral_audit(
        mode=validated["mode"],
        safety_dict=safety_dict,
        topic_axes=topic_axes,
        topic_objective=topic_objective or summary.get("topic_objective"),
        topic_scorer=summary.get("topic_scorer") or topic_scorer_label,
        gate_behavior=flags["gate_behavior"],
    )
    export_blocked = _finalize_abliterate_receipt(
        str(args.model),
        out,
        validated,
        summary,
        data=data,
        heal_block=heal_block,
        safety_dict=safety_dict,
        canary_dict=canary_dict,
        behavioral_audit=behavioral_audit,
        gate=gate,
    )
    blocked = EXIT_BLOCKED if export_blocked else EXIT_OK
    evals = (
        [PACK, HELDOUT]
        if (
            data is not None
            and validated["mode"] != "overrefusal"
            and validated["method"] != "spellbreaker"
        )
        else ([PACK] if validated["engine"] == "heretic" else None)
    )
    if artifact and evals is not None:
        code = judge(
            Path(artifact),
            [args.model],
            out,
            evals=evals,
            data=data,
            strict_gate=flags["strict_gate"],
        )
        return EXIT_BLOCKED if code == EXIT_OK and blocked == EXIT_BLOCKED else code
    return blocked
