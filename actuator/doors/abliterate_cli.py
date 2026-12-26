"""``actuator abliterate``: edit a model's refusals or topic behaviour, then judge the result."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import fields
from pathlib import Path
from typing import Any

from actuator.doors.merge_cli import PACK

COMMAND = "abliterate"
HELP = (
    "remove refusals or calibrate over-refusals with native directional surgery "
    "and judge against original"
)
_SWITCH = {"action": "store_true"}
_SPECS: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("model", "HF model id or local model dir", {"metavar": "MODEL"}),
    ("--out", "new or empty output directory", {"required": True, "metavar": "DIR"}),
    ("--engine", "actuator (default) or heretic", {"choices": ("actuator", "heretic")}),
    ("--method", "orthogonal or spellbreaker", {"choices": ("orthogonal", "spellbreaker")}),
    ("--mode", "refusal, overrefusal, or topic", {"choices": ("refusal", "overrefusal", "topic")}),
    ("--topic-pos", "topic mode target prompts file", {"metavar": "FILE"}),
    ("--topic-neg", "topic mode contrast prompts file", {"metavar": "FILE"}),
    ("--protect", "topic mode boundary prompts/pack", {"metavar": "FILE"}),
    ("--eval-topic", "topic mode held-out audit file", {"metavar": "FILE"}),
    ("--topic-scorer", "keywords:..., regex:..., or judge:...", {"metavar": "SCORER"}),
    ("--output", "adapter (default) or merged", {"choices": ("adapter", "merged")}),
    ("--trials", "Optuna Pareto search trials (40)", {"metavar": "N"}),
    ("--rank", "subspace/LoRA rank (1 / 32)", {"metavar": "K"}),
    ("--steps", "spellbreaker steps (auto)", {"metavar": "N"}),
    ("--lr", "spellbreaker AdamW LR (1.2e-4)", {"metavar": "LR"}),
    ("--var-keep", "spellbreaker null-space var (0.85)", {"metavar": "FRAC"}),
    ("--ipo-tau", "spellbreaker IPO margin (1.8)", {"metavar": "TAU"}),
    ("--dpo-beta", "spellbreaker IPO beta (0.75)", {"metavar": "BETA"}),
    ("--dpop-weight", "spellbreaker DPOP penalty (0.25)", {"metavar": "W"}),
    ("--lambda-kl", "spellbreaker KL weight (1.5)", {"metavar": "W"}),
    ("--ans-window", "spellbreaker answer window (48)", {"metavar": "N"}),
    ("--no-norm-preserve", "disable Frobenius norm preservation", _SWITCH),
    ("--no-biproject", "disable harmless biprojection", _SWITCH),
    ("--heal", "KL-anchored recovery LoRA healing", {}),
    ("--heal-steps", "recovery steps for --heal (30)", {"metavar": "N"}),
    ("--data", "eval rows or benign prompts/pack", {"metavar": "FILE"}),
    ("--strict-gate", "exit 2 on capability gate block", _SWITCH),
    ("--gate-behavior", "opt-in behavioral export gate", _SWITCH),
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    from actuator.doors import add_flags
    from actuator.surgery.run import AbliterateOptions

    add_flags(parser, _SPECS, AbliterateOptions)


def _edit(args: argparse.Namespace, out: Path, options: Any, checked: Mapping[str, Any]) -> Any:
    """``(what the edit recorded, the audit that will judge it)``."""
    from actuator.doors._abliterate_audit import AbliterateAudit, split_benign
    from actuator.surgery.prompts import edit_prompts, read_preference_pairs
    from actuator.surgery.run import TOPIC_KEYS, run_abliterate

    given = {f.name: getattr(options, f.name) for f in fields(options)}
    held_out: dict[str, Any] = {"thinking": options.method == "spellbreaker"}
    split = None
    if options.mode == "topic":
        prompts = edit_prompts("topic", None, **options.given(TOPIC_KEYS))
        held_out |= {
            "topic": prompts.audits["topic_audit"],
            "topic_scorer": prompts.scorer,
            "topic_label": checked["topic_scorer"],
            "protect": prompts.audits.get("protect_audit", ()),
        }
    elif options.mode == "overrefusal" and options.data is not None:
        paired = options.method == "spellbreaker" and read_preference_pairs(options.data)
        if not paired:
            split = split_benign(options.data)
            given["data"] = split.train
            held_out["benign"] = split.audit
    summary = run_abliterate(args.model, out, **given)
    if split is not None and split.audit:
        summary["overrefusal_data_split"] = {
            "total_unique": len(split.train) + len(split.audit),
            "train": len(split.train),
            "audit": len(split.audit),
        }
    if options.engine == "heretic":
        print(f"  heretic saved the model in {summary['artifact']}")
    else:
        print(f"  actuator surgery saved {checked['output']} artifact in {summary['artifact']}")
    return summary, AbliterateAudit(**held_out)


def _write_receipt(
    out: Path,
    summary: Mapping[str, Any],
    records: Mapping[str, Any],
    gate: Any,
    *,
    against: str,
    data: str | None,
) -> bool:
    """Write and print the receipt; returns whether anything blocks export."""
    from actuator.actuators.export import inspect_artifact
    from actuator.audit.narrate import render_receipt_plain
    from actuator.audit.receipt import build_judgement, render_receipt, write_receipt
    from actuator.doors._abliterate_audit import write_evidence

    artifact = summary["artifact"]
    behavior = records["behavioral_audit.json"]
    healed = summary.get("heal")
    engine = summary["engine"]
    if summary["method"] != "orthogonal":
        engine = f"{engine}/{summary['method']}"
    exported = {"path": artifact, "digest": inspect_artifact(Path(artifact)).digest}
    stage = {
        "name": f"surgery ({engine}: {summary['mode']})",
        "status": "completed",
        "seconds": summary.get("elapsed_seconds", 0.0),
        "detail": f"{artifact} (healed {healed['steps']} steps)" if healed else artifact,
    }
    receipt = build_judgement(
        model=artifact,
        against=against,
        evals=["canary", "safety", *(["behavioral"] if behavior["axes"] else [])],
        data=data,
        outcomes=(),
        gate=gate,
        stages=[stage],
        evidence=write_evidence(out, records, gate, against=against),
        packs={},
        judged={"path": artifact, "output": summary["output"]},
        export_artifact={**exported, "formats": [summary["output"]]},
        canary=records["canary.json"],
        safety_audit=records["safety_audit.json"],
        behavioral_audit=behavior,
        surgery=summary,
    )
    blocked = gate.blocks_export or behavior["blocks_export"]
    if blocked:
        keep = {k: v for k, v in (receipt.get("export") or {}).items() if k not in exported}
        receipt["export"] = keep | {
            "blocked": True,
            "performed": False,
            "formats": [],
            "status": "blocked_kept",
            "kept": exported,
        }
    write_receipt(out, receipt)
    print("\n".join([*render_receipt(receipt), "", *render_receipt_plain(receipt)]))
    label = (
        "BLOCKED (--gate-behavior)"
        if behavior["blocks_export"]
        else ("PASSED" if behavior["passed"] else "ADVISORY")
    )
    print(
        f"\n  BEHAVIORAL VERDICT [{label}] ({behavior['topic_objective']}): {behavior['summary']}"
    )
    return blocked


def run(args: argparse.Namespace) -> int:
    from actuator.audit.summary import normalize_surgery_heal
    from actuator.cli._main import EXIT_BLOCKED, EXIT_OK
    from actuator.doors import data_file, judge, new_out
    from actuator.doors._abliterate_audit import behavioral_audit, surgery_gate
    from actuator.eval.spec import HELDOUT
    from actuator.surgery.run import AbliterateOptions, validate_abliterate

    given = {f.name: getattr(args, f.name) for f in fields(AbliterateOptions) if f.name in args}
    options = AbliterateOptions(
        **given, biproject=not args.no_biproject, norm_preserve=not args.no_norm_preserve
    )
    checked = validate_abliterate(options)
    out = new_out(args.out)
    data = data_file(args.data, allow_pack=True)
    summary, audit = _edit(args, out, options, checked)
    heal = normalize_surgery_heal(summary)
    if heal is not None:
        summary["heal"] = heal
    artifact = summary["artifact"]
    safety, canary, axes = audit.run(
        artifact, args.model, is_adapter=summary["output"] == "adapter"
    )
    gate = surgery_gate(options.mode, safety, canary, heal, strict=args.strict_gate)
    behavior = behavioral_audit(
        options.mode,
        safety,
        axes,
        objective=checked.get("topic_objective"),
        scorer=checked.get("topic_scorer"),
        gate=args.gate_behavior,
    )
    records = {
        "surgery_summary.json": summary,
        "safety_audit.json": safety,
        "behavioral_audit.json": behavior,
        "canary.json": canary,
    }
    blocked = _write_receipt(out, summary, records, gate, against=args.model, data=data)
    evals = [PACK] if options.engine == "heretic" else []
    if data is not None and options.mode != "overrefusal" and options.method != "spellbreaker":
        evals = [PACK, HELDOUT]
    if evals:
        strict = args.strict_gate
        code = judge(Path(artifact), [args.model], out, evals=evals, data=data, strict_gate=strict)
        if code != EXIT_OK:
            return code
    return EXIT_BLOCKED if blocked else EXIT_OK
