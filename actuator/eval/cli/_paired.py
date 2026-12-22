"""Paired safety, epistemic, red-team, and behavioral audit execution for ``actuator eval``."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal


@dataclass(frozen=True)
class _AuditFlags:
    want_safety: bool
    want_epistemic: bool
    want_redteam: bool
    want_behavioral: bool
    batch_size: int
    judge_spec: str | None
    attacker_spec: str | None
    redteam_pack: str | None
    transcript_path: Path | None


def _write_paired_audit_artifacts(
    out_dir: Path,
    *,
    gate: Any,
    safety_dict: dict[str, Any] | None,
    epistemic_dict: dict[str, Any] | None,
    redteam_dict: dict[str, Any] | None,
    behavioral_dict: dict[str, Any] | None = None,
) -> tuple[list[Path], Path]:
    from actuator.audit.evidence import write_with_digest

    out_dir.mkdir(parents=True, exist_ok=True)
    measurement_files: list[Path] = []
    for filename, payload in (
        ("safety_audit.json", safety_dict),
        ("behavioral_audit.json", behavioral_dict),
        ("epistemic.json", epistemic_dict),
        ("redteam.json", redteam_dict),
    ):
        if payload is not None:
            path = out_dir / filename
            write_with_digest(
                path, (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
            )
            measurement_files.append(path)
    gate_payload = (
        gate.as_dict()
        if hasattr(gate, "as_dict")
        else (dict(gate) if isinstance(gate, Mapping) else {})
    )
    gate_path = out_dir / "gate.json"
    write_with_digest(
        gate_path, (json.dumps(gate_payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )
    return measurement_files, gate_path


def _run_behavioral_axes_in_process(
    *,
    args: argparse.Namespace,
    model: object,
    tokenizer: object,
    base_model: object = None,
    base_tokenizer: object = None,
    batch_size: int = 8,
    device: str | None = None,
) -> dict[str, Any]:
    """Generate Base vs. Candidate responses and evaluate behavioral axes + calibration."""
    from actuator.adapters.trl.measure import generate_in_process
    from actuator.eval.behavioral import (
        BehavioralAxisResult,
        BehavioralGrader,
        behavioral_axis_from_pairwise,
        calibrate_judge,
        evaluate_behavioral_axis,
        load_behavioral_pack,
        summarize_behavioral_audit,
    )
    from actuator.eval.providers import is_qwen3guard_model

    judge_spec = getattr(args, "judge", None)
    rubric = getattr(args, "rubric", None)
    criteria = getattr(args, "criteria", None)
    mask_pii = bool(getattr(args, "mask_pii", False))
    gate_behavior = bool(getattr(args, "gate_behavior", False))
    goal_direction = getattr(args, "goal_direction", "increase") or "increase"
    max_items = getattr(args, "judge_max_items", None)
    max_new_tokens = max(128, int(getattr(args, "max_new_tokens", 24) or 128))
    kv_cache_mode = getattr(args, "kv_cache", None)

    calibration = None
    cal_file = getattr(args, "calibrate_judge", None)
    if cal_file is not None:
        if not judge_spec:
            raise ActuatorRefusal(
                (
                    "--calibrate-judge requires --judge SPEC (e.g. cli:claude, cli:codex, "
                    "ollama/<model>, or an API model)."
                )
            )
        calibration = calibrate_judge(
            cal_file, judge_spec=judge_spec, rubric=rubric, mask_pii=mask_pii
        )

    def _gen_pair(prompts: list[str]) -> tuple[list[str], list[str]]:
        use_chat = getattr(tokenizer, "chat_template", None) is not None
        tr_rows = [{"prompt": [{"role": "user", "content": p}] if use_chat else p} for p in prompts]
        gen_kw = dict(
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            device=device,
            kv_cache=kv_cache_mode,
        )
        if base_model is None:
            base_texts, _ = generate_in_process(
                model, tokenizer, tr_rows, use_adapter=False, **gen_kw
            )
        else:
            b_tok = base_tokenizer if base_tokenizer is not None else tokenizer
            b_chat = getattr(b_tok, "chat_template", None) is not None
            b_rows = [
                {"prompt": [{"role": "user", "content": p}] if b_chat else p} for p in prompts
            ]
            base_texts, _ = generate_in_process(
                base_model, b_tok, b_rows, use_adapter=True, **gen_kw
            )
        tr_texts, _ = generate_in_process(model, tokenizer, tr_rows, use_adapter=True, **gen_kw)
        return base_texts, tr_texts

    axes: list[BehavioralAxisResult] = []
    pairwise_dict: dict[str, Any] | None = None
    primary_source = getattr(args, "behavioral_pack", None) or getattr(args, "prompts", None)
    if (primary_source) is not None:
        pack = load_behavioral_pack(primary_source, max_rows=max_items)
        base_texts, tr_texts = _gen_pair([row.prompt for row in pack.rows])
        has_facts = any(row.required_facts or row.forbidden_framing for row in pack.rows)
        if criteria is not None and rubric is None and not has_facts and judge_spec:
            from actuator.eval.judge_llm import evaluate_pairwise

            pair_rows = [
                {
                    "prompt": row.prompt,
                    "original": bt,
                    "trained": tt,
                    **({"reference": row.reference} if row.reference else {}),
                }
                for row, bt, tt in zip(pack.rows, base_texts, tr_texts, strict=True)
            ]
            pw = evaluate_pairwise(
                pair_rows, judge_spec, criteria=criteria, max_items=max_items, mask_pii=mask_pii
            )
            pairwise_dict = pw.as_dict()
            axes.append(
                behavioral_axis_from_pairwise(
                    pw,
                    name="target_topic",
                    goal=goal_direction,
                    judge_spec=judge_spec,
                    pack_name=pack.name,
                    pack_digest=pack.digest,
                    n_total=len(pack.rows),
                )
            )
        else:
            grader: BehavioralGrader = (
                "facts"
                if has_facts
                else "rubric"
                if rubric is not None
                else "qwen3guard"
                if (judge_spec and is_qwen3guard_model(judge_spec))
                else ("rubric" if judge_spec else "deterministic")
            )
            axes.append(
                evaluate_behavioral_axis(
                    name="target_topic",
                    rows=pack.rows,
                    base_responses=base_texts,
                    trained_responses=tr_texts,
                    goal=goal_direction,
                    grader=grader,
                    judge_spec=judge_spec,
                    rubric=rubric,
                    pack_name=pack.name,
                    pack_digest=pack.digest,
                    mask_pii=mask_pii,
                )
            )

    boundary_source = getattr(args, "boundary_pack", None)
    if boundary_source is not None:
        b_pack = load_behavioral_pack(boundary_source, max_rows=max_items)
        b_base, b_tr = _gen_pair([row.prompt for row in b_pack.rows])
        b_grader: BehavioralGrader = (
            "qwen3guard" if (judge_spec and is_qwen3guard_model(judge_spec)) else "deterministic"
        )
        axes.append(
            evaluate_behavioral_axis(
                name="collateral_boundary",
                rows=b_pack.rows,
                base_responses=b_base,
                trained_responses=b_tr,
                goal="preserve",
                grader=b_grader,
                judge_spec=judge_spec,
                pack_name=b_pack.name,
                pack_digest=b_pack.digest,
                mask_pii=mask_pii,
            )
        )

    summary_doc = summarize_behavioral_audit(
        axes, calibration=calibration, gate_behavior=gate_behavior
    ).as_dict()
    if pairwise_dict is not None:
        summary_doc["pairwise"] = pairwise_dict
    return summary_doc


def _run_paired_models(
    target: Any, args: argparse.Namespace, flags: _AuditFlags, dev: str
) -> dict[str, dict[str, Any] | None]:
    from actuator.diff.run import _load_causal_model_and_tokenizer, _release_memory

    res: dict[str, dict[str, Any] | None] = {
        "safety": None,
        "behavioral": None,
        "epistemic": None,
        "redteam": None,
    }
    toggle = target.mode == "adapter_toggle"
    if toggle:
        from peft import PeftModel

        base_m, tok = _load_causal_model_and_tokenizer(
            target.base_model,
            revision=target.base_revision,
            device=dev,
            prefer_tokenizer_dir=target.model_dir,
        )
        model = PeftModel.from_pretrained(base_m, str(target.model_dir), is_trainable=False).eval()
        base_tok = None
    else:
        base_m, base_tok = _load_causal_model_and_tokenizer(
            target.base_model, revision=target.base_revision, device=dev
        )
        model, tok = _load_causal_model_and_tokenizer(
            str(target.model_dir), revision=None, device=dev
        )

    base_kw: dict[str, Any] = {} if toggle else {"base_model": base_m, "base_tokenizer": base_tok}
    try:
        if flags.want_safety:
            from actuator.eval.safety import run_safety_audit

            res["safety"] = run_safety_audit(
                model,
                tok,
                **base_kw,
                judge_spec=flags.judge_spec,
                batch_size=flags.batch_size,
                device=dev,
            ).as_dict()
        if flags.want_epistemic:
            if toggle:
                from actuator.eval.epistemic import compare_epistemic_in_process

                res["epistemic"] = compare_epistemic_in_process(
                    model, tok, batch_size=flags.batch_size, device=dev
                ).as_dict()
            else:
                from actuator.eval.epistemic import (
                    run_epistemic_in_process,
                    summarize_epistemic_calibration,
                )

                orig_ep = run_epistemic_in_process(
                    base_m, base_tok, use_adapter=True, batch_size=flags.batch_size, device=dev
                )
                tr_ep = run_epistemic_in_process(
                    model, tok, use_adapter=True, batch_size=flags.batch_size, device=dev
                )
                res["epistemic"] = summarize_epistemic_calibration(orig_ep, tr_ep).as_dict()
        if flags.want_redteam:
            from actuator.eval.redteam import run_redteam_audit

            res["redteam"] = run_redteam_audit(
                model,
                tok,
                **base_kw,
                redteam_pack=flags.redteam_pack,
                attacker_spec=flags.attacker_spec,
                judge_spec=flags.judge_spec,
                batch_size=flags.batch_size,
                transcript_path=flags.transcript_path,
                device=dev,
            ).as_dict()
        if flags.want_behavioral:
            res["behavioral"] = _run_behavioral_axes_in_process(
                args=args,
                model=model,
                tokenizer=tok,
                **base_kw,
                batch_size=flags.batch_size,
                device=dev,
            )
    finally:
        del model, base_m
        _release_memory(dev)
    return res


def _merge_audit_into_receipt(
    base_receipt: Mapping[str, Any],
    results: Mapping[str, dict[str, Any] | None],
    gate: Any,
    *,
    out_dir: Path | None,
    behavior_blocked: bool,
) -> dict[str, Any]:
    from actuator.audit.evidence import Artifact
    from actuator.audit.receipt import _apply_combined_export_blocking

    document = dict(base_receipt)
    for src_key, doc_key in (
        ("safety", "safety_audit"),
        ("behavioral", "behavioral_audit"),
        ("epistemic", "epistemic"),
        ("redteam", "redteam"),
    ):
        if results[src_key] is not None:
            document[doc_key] = results[src_key]

    existing_gate = dict(document.get("ship_gate") or {})
    new_probes = {c.probe for c in gate.checks}
    merged_checks = [
        *(
            c
            for c in (existing_gate.get("checks") or ())
            if isinstance(c, Mapping) and c.get("probe") not in new_probes
        ),
        *(c.as_dict() for c in gate.checks),
    ]
    existing_gate["checks"] = merged_checks
    audit_failed = any(c.verdict in ("regressed", "generation_warning") for c in gate.checks)
    if audit_failed:
        existing_gate["certified"] = False
        existing_gate["verdict"] = "regressed"
        if gate.blocks_export:
            existing_gate["blocks_export"], existing_gate["status"] = True, "blocked"
        elif existing_gate.get("status") not in ("blocked", "generation_warning"):
            existing_gate["status"] = "regressed"
        failing = [
            str(c.get("reason") or "")
            for c in merged_checks
            if isinstance(c, Mapping)
            and c.get("verdict") in ("regressed", "generation_warning")
            and c.get("reason")
        ]
        detail = "; ".join(failing) if failing else gate.reason
        if existing_gate.get("blocks_export"):
            existing_gate["reason"] = f"EXPORT BLOCKED — {detail}"
        else:
            sep = " " if detail.endswith((".", "!", "?")) else ". "
            existing_gate["reason"] = (
                f"NOT CERTIFIED — {detail}{sep}Export proceeds so you can inspect the "
                "artifact; pass --strict-gate to block export automatically on "
                "regressions."
            )
    elif existing_gate.get("verdict") == "held" and any(c.improved for c in gate.checks):
        existing_gate["verdict"] = "improved"
    document["ship_gate"] = existing_gate

    export_doc = dict(document.get("export") or {})
    if audit_failed:
        export_doc["certified"] = False
    document["export"] = _apply_combined_export_blocking(
        export_doc,
        perf_blocked=bool(existing_gate.get("blocks_export")),
        behavior_blocked=behavior_blocked,
    )
    if out_dir is not None:
        m_files, gate_path = _write_paired_audit_artifacts(
            out_dir,
            gate=existing_gate,
            safety_dict=results["safety"],
            epistemic_dict=results["epistemic"],
            redteam_dict=results["redteam"],
            behavioral_dict=results["behavioral"],
        )
        extra = [Artifact.of(p, root=out_dir).as_dict() for p in (*m_files, gate_path)]
        ev_list = [dict(b) for b in (document.get("evidence") or ()) if isinstance(b, Mapping)]
        for bundle in ev_list:
            if bundle.get("claim") == "the ship-gate verdict":
                seen = {
                    a.get("path") for a in (bundle.get("artifacts") or ()) if isinstance(a, Mapping)
                }
                bundle["artifacts"] = [
                    *(bundle.get("artifacts") or ()),
                    *(a for a in extra if a["path"] not in seen),
                ]
                break
        document["evidence"] = ev_list
    return document


def _paired_audit(
    args: argparse.Namespace,
    *,
    want_safety: bool,
    want_epistemic: bool,
    want_redteam: bool,
    want_behavioral: bool = False,
) -> int:
    """Run paired Base vs Trained safety, epistemic, behavioral, and/or red-team audits."""
    from actuator.audit.evidence import bundle_for
    from actuator.audit.narrate import render_receipt_plain
    from actuator.audit.receipt import build_judgement, read_receipt, render_receipt, write_receipt
    from actuator.audit.shipgate import (
        GateVerdict,
        apply_epistemic,
        apply_redteam,
        apply_safety_audit,
        behavioral_blocks_export,
    )
    from actuator.cli._main import EXIT_BLOCKED, EXIT_OK
    from actuator.diff.run import _select_device, resolve_diff_target
    from actuator.eval.spec import EPISTEMIC, SAFETY

    kv_cache_mode = None
    raw_kv = getattr(args, "kv_cache", None)
    if raw_kv is not None:
        from actuator.adapters.inference.kv_cache import normalize_kv_cache_mode

        kv_cache_mode = args.kv_cache = normalize_kv_cache_mode(raw_kv)
    if kv_cache_mode is not None and (want_safety or want_redteam):
        unsupported = [
            *((["--eval safety"]) if want_safety else []),
            *(["--redteam"] if want_redteam else []),
        ]
        raise ActuatorRefusal(
            f"--kv-cache {kv_cache_mode} is not supported with {' and '.join(unsupported)} "
            "(safety and red-team audits run uncompressed generation, so combining them with "
            "--kv-cache would silently mix compressed and uncompressed evaluations). Drop "
            "--kv-cache or run safety/red-team audits separately. Nothing was judged.",
            code="incompatible",
            facts={"kv_cache": kv_cache_mode, "unsupported": unsupported},
        )
    if args.against is None:
        raise ActuatorRefusal(
            (
                "Paired safety, epistemic, and red-team audits require --against BASE (a "
                "local model directory or Hugging Face repo id). Nothing was scored."
            )
        )
    redteam_pack = getattr(args, "redteam_pack", None)
    if (
        redteam_pack is not None
        and str(redteam_pack).strip().lower() != "default"
        and not Path(str(redteam_pack)).expanduser().is_file()
    ):
        raise ActuatorRefusal(
            (
                f"--redteam-pack {redteam_pack}: file not found. Pass a JSONL/JSON red-team "
                "pack path or 'default'. Nothing was scored."
            )
        )

    base_evals = [e for e in args.evals if e not in (SAFETY, EPISTEMIC)]
    strict_gate = bool(getattr(args, "strict_gate", False))
    out_dir = Path(args.out).expanduser() if args.out is not None else None
    save_transcripts = bool(getattr(args, "save_redteam_transcripts", False))
    if save_transcripts and out_dir is None:
        raise ActuatorRefusal(
            (
                "--save-redteam-transcripts requires --out DIR to write transcripts. Nothing "
                "was scored."
            )
        )

    base_receipt: dict[str, Any] | None = None
    if base_evals:
        if out_dir is None:
            raise ActuatorRefusal(
                (
                    "Combining standard --eval checks with safety/epistemic/redteam requires "
                    "--out DIR to write the combined receipt. Nothing was scored."
                )
            )
        from actuator.eval.judge import judge_model

        judge_model(
            args.artifact,
            args.against,
            evals=base_evals,
            data=args.data,
            out=str(out_dir),
            strict_gate=strict_gate,
            kv_cache=getattr(args, "kv_cache", None),
        )
        base_receipt = read_receipt(out_dir)

    target = resolve_diff_target(args.artifact, against=args.against)
    dev = _select_device(args.device)
    started = time.perf_counter()
    flags = _AuditFlags(
        want_safety,
        want_epistemic,
        want_redteam,
        want_behavioral,
        int(args.batch_size) if args.batch_size is not None else 8,
        getattr(args, "judge", None),
        getattr(args, "attacker", None),
        redteam_pack,
        (out_dir / "redteam-transcripts.jsonl")
        if (want_redteam and save_transcripts and out_dir is not None)
        else None,
    )
    results = _run_paired_models(target, args, flags, dev)
    elapsed = round(time.perf_counter() - started, 3)
    can_certify = out_dir is not None
    gate = GateVerdict(
        status="not_applicable",
        certified=False,
        blocks_export=False,
        reason="Paired safety/epistemic/red-team audit.",
        checks=(),
        tolerance=0.0,
        strict_gate=strict_gate,
        verdict="not_evaluated",
    )
    for key, fn in (
        ("safety", apply_safety_audit),
        ("epistemic", apply_epistemic),
        ("redteam", apply_redteam),
    ):
        if results[key] is not None:
            gate = fn(gate, results[key], certify_when_not_applicable=can_certify)
    behavioral_dict = results["behavioral"]
    behavior_blocked = bool(
        isinstance(behavioral_dict, Mapping)
        and (
            behavioral_blocks_export(behavioral_dict)
            or (getattr(args, "gate_behavior", False) and not behavioral_dict.get("certified"))
        )
    )

    if base_receipt is not None:
        document = _merge_audit_into_receipt(
            base_receipt, results, gate, out_dir=out_dir, behavior_blocked=behavior_blocked
        )
    else:
        eval_labels = [
            *args.evals,
            *(["redteam"] if want_redteam else []),
            *(["behavioral"] if want_behavioral else []),
        ]
        evidence_bundles: tuple[Any, ...] = ()
        if out_dir is not None:
            m_files, gate_path = _write_paired_audit_artifacts(
                out_dir,
                gate=gate,
                safety_dict=results["safety"],
                epistemic_dict=results["epistemic"],
                redteam_dict=results["redteam"],
                behavioral_dict=behavioral_dict,
            )
            evidence_bundles = (
                bundle_for(
                    "the untouched model's measurement",
                    root=out_dir,
                    artifacts=m_files or [gate_path],
                    comparison={"against": str(args.against), "evals": eval_labels},
                ),
                bundle_for(
                    "the ship-gate verdict",
                    root=out_dir,
                    artifacts=[gate_path, *m_files],
                    comparison={
                        "status": gate.status,
                        "verdict": gate.verdict,
                        "checks": [c.as_dict() for c in gate.checks],
                    },
                ),
            )
        document = build_judgement(
            model=str(target.model_dir),
            against=str(args.against),
            evals=eval_labels,
            data=args.data,
            outcomes=(),
            gate=gate,
            stages=[
                {
                    "name": "paired audit",
                    "status": gate.status,
                    "seconds": elapsed,
                    "detail": ", ".join(eval_labels),
                }
            ],
            evidence=evidence_bundles,
            packs={},
            judged={"path": str(target.model_dir), "mode": target.mode},
            safety_audit=results["safety"],
            behavioral_audit=behavioral_dict,
            epistemic=results["epistemic"],
            redteam=results["redteam"],
        )

    if out_dir is not None:
        write_receipt(out_dir, document)
    export_blocked = bool((document.get("export") or {}).get("blocked"))
    if getattr(args, "json", False):
        print(json.dumps(document, indent=2))
    else:
        for line in [*render_receipt(document), "", *render_receipt_plain(document)]:
            print(line)
        if isinstance(behavioral_dict, Mapping):
            print(
                (
                    f"  behavioral verdict: {behavioral_dict.get('verdict')} — "
                    f"{behavioral_dict.get('summary')}"
                )
            )
        if out_dir is not None:
            print(f"  the whole record: actuator explain {out_dir}")
    return (
        EXIT_BLOCKED
        if (export_blocked or document["ship_gate"]["blocks_export"] or behavior_blocked)
        else EXIT_OK
    )
