"""Paired model audits (safety, epistemic, red-team, behavioral, canary) + shared generation."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

from actuator.audit.evidence import Artifact, bundle_for, write_with_digest
from actuator.audit.receipt import BASELINE_CLAIM, GATE_CLAIM, build_judgement, settle_export
from actuator.audit.shipgate import (
    GateCheck,
    GateVerdict,
    apply_epistemic,
    apply_redteam,
    apply_safety_audit,
    behavioral_blocks_export,
)
from actuator.errors import ActuatorRefusal
from actuator.eval import epistemic, providers
from actuator.eval.safety import run_safety_audit
from actuator.eval.spec import EvalProgress, vllm_spec

if TYPE_CHECKING:
    from actuator.adapters.trl.model_pair import ModelPair
    from actuator.diff.models import DiffTarget
    from actuator.eval.behavioral import BehavioralCheck

SECTIONS = {
    "safety": "safety_audit",
    "behavioral": "behavioral_audit",
    "epistemic": "epistemic",
    "redteam": "redteam",
}
_FOLDS = {"safety": apply_safety_audit, "epistemic": apply_epistemic, "redteam": apply_redteam}
DEFAULT_EVAL_BATCH_SIZE = 32


@dataclass(frozen=True)
class AuditRequest:
    safety: bool = False
    epistemic: bool = False
    redteam: bool = False
    behavioral: Sequence[BehavioralCheck] | None = None
    judge: str | None = None
    rubric: str | None = None
    calibration_rows: str | Path | None = None
    mask_pii: bool = False
    gate_behavior: bool = False
    redteam_pack: str | None = None
    attacker: str | None = None
    transcripts: Path | None = None
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE
    max_new_tokens: int = 128
    kv_cache: str | None = None
    vllm_url: str | None = None
    base_served_model: str | None = None
    trained_served_model: str | None = None
    safety_opts: Mapping[str, Any] = ()


def generate_prompts(
    pair: ModelPair | None,
    prompts: Sequence[Any],
    *,
    trained: bool,
    max_new_tokens: int = 128,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    vllm_url: str | None = None,
    label: str = "",
    **options: Any,
) -> tuple[list[str], list[bool]]:
    """Generate replies via live vLLM endpoint when given, else chunked local ``ModelPair``."""
    if not prompts:
        return [], []
    chat = bool(options.get("chat", True))
    thinking = bool(options.get("enable_thinking", False))
    interval_s = float(options.get("progress_interval_s", 10.0))
    if vllm_url:
        return providers.complete_batch(
            vllm_spec(vllm_url, options.get("served_model")),
            prompts,
            max_tokens=max_new_tokens,
            max_concurrency=min(16, len(prompts)),
            enable_thinking=thinking,
            label=label,
            progress_interval_s=interval_s,
            transport=options.get("transport"),
        )
    if pair is None:
        raise ActuatorRefusal("Evaluation generation requires a loaded model pair or a vllm_url.")
    chunk = max(1, int(batch_size or DEFAULT_EVAL_BATCH_SIZE))
    progress = EvalProgress(label, len(prompts), interval_s=interval_s)
    kv_cache = options.get("kv_cache")
    texts: list[str] = []
    stopped: list[bool] = []
    for at in range(0, len(prompts), chunk):
        part = prompts[at : at + chunk]
        if kv_cache is None:
            got = pair.generate(
                part,
                trained=trained,
                chat=chat,
                enable_thinking=thinking,
                max_new_tokens=max_new_tokens,
                batch_size=chunk,
            )
        else:
            from actuator.adapters.trl.measure import generate_in_process
            from actuator.adapters.trl.model_pair import chat_rows

            model, tok, use_ad, dev = pair.side(trained)
            rows = chat_rows(tok, part, chat=chat, enable_thinking=thinking)
            got = generate_in_process(
                model,
                tok,
                rows,
                max_new_tokens=max_new_tokens,
                batch_size=chunk,
                use_adapter=use_ad,
                device=dev,
                kv_cache=kv_cache,
            )
        texts.extend(got[0])
        stopped.extend(got[1])
        progress.update(len(texts))
    return texts, stopped


@contextlib.contextmanager
def open_pair(target: DiffTarget, device: str | None = None) -> Iterator[ModelPair]:
    from actuator.adapters.trl.measure import _device, _release
    from actuator.adapters.trl.model_pair import ModelPair
    from actuator.diff.models import load_model

    device = device or _device()
    toggles = target.mode == "adapter_toggle"
    ad_dir = target.model_dir if toggles else None
    original, tok = load_model(target.base_model, target.base_revision, device, adapter_dir=ad_dir)
    if toggles:
        pair = ModelPair(original, tok, device=device)
    else:
        pair = ModelPair(*load_model(str(target.model_dir), None, device), original, tok, device)
    try:
        yield pair
    finally:
        del original, pair
        _release(device)


def run_suite_checks(
    pair: ModelPair,
    suites: Sequence[str],
    judge: str | None,
    *,
    vllm_url: str | None = None,
    **asked: Any,
) -> dict[str, Any]:
    from actuator.eval.canary import compare_canary, run_canary_suites_in_process
    from actuator.eval.canary_science import compare_science_canary

    found: dict[str, Any] = {}
    if "safety" in suites:
        found["safety_audit"] = run_safety_audit(
            pair.model,
            pair.tokenizer,
            base_model=pair.base_model,
            base_tokenizer=pair.base_tokenizer,
            device=pair.device,
            judge_spec=judge,
            vllm_url=vllm_url,
            **asked,
        )
    skills = {
        "general": ("canary", compare_canary),
        "science": ("science_canary", compare_science_canary),
    }
    for skill in suites:
        if skill in skills:
            name, compare_fn = skills[skill]
            scores = [
                run_canary_suites_in_process(
                    m, tok, skill, use_adapter=ad, batch_size=16, device=dev
                )[skill]
                for m, tok, ad, dev in map(pair.side, (False, True))
            ]
            found[name] = compare_fn(*scores).as_dict()
    return found


def run_audits(pair: ModelPair, req: AuditRequest) -> dict[str, dict[str, Any]]:
    shared = {
        "base_model": pair.base_model,
        "base_tokenizer": pair.base_tokenizer,
        "device": pair.device,
        "batch_size": req.batch_size,
        "vllm_url": req.vllm_url,
        "base_served_model": req.base_served_model,
        "trained_served_model": req.trained_served_model,
    }
    found: dict[str, dict[str, Any]] = {}
    if req.safety:
        found["safety"] = run_safety_audit(
            pair.model, pair.tokenizer, judge_spec=req.judge, **shared, **dict(req.safety_opts)
        )
    if req.epistemic:
        scores = [
            epistemic.run_epistemic_in_process(
                m, tok, use_adapter=on, batch_size=req.batch_size, device=dev
            )
            for m, tok, on, dev in map(pair.side, (False, True))
        ]
        found["epistemic"] = epistemic.summarize_epistemic_calibration(*scores)
    if req.redteam:
        from actuator.eval.redteam import run_redteam_audit

        found["redteam"] = run_redteam_audit(
            pair.model,
            pair.tokenizer,
            redteam_pack=req.redteam_pack,
            attacker_spec=req.attacker,
            judge_spec=req.judge,
            transcript_path=req.transcripts,
            **shared,
        )
    if req.behavioral is not None:
        from actuator.eval.behavioral import (
            calibrate_judge,
            run_behavioral_check,
            summarize_behavioral_audit,
        )

        cal = None
        if req.calibration_rows is not None:
            if not req.judge:
                raise ActuatorRefusal("--calibrate-judge requires --judge SPEC.")
            cal = calibrate_judge(
                req.calibration_rows, judge_spec=req.judge, rubric=req.rubric, mask_pii=req.mask_pii
            )
        checks = req.behavioral or ()
        gen_opts = {
            "max_new_tokens": req.max_new_tokens,
            "batch_size": req.batch_size,
            "kv_cache": req.kv_cache,
            "vllm_url": req.vllm_url,
        }
        graded = [
            run_behavioral_check(
                c,
                lambda ps, tr, nm=c.name: generate_prompts(
                    pair,
                    ps,
                    trained=tr,
                    served_model=req.trained_served_model if tr else req.base_served_model,
                    label=f"Behavioral {nm!r} ({'trained' if tr else 'original'})",
                    **gen_opts,
                )[0],
            )
            for c in checks
        ]
        audit = dict(
            summarize_behavioral_audit(
                [a for a, _ in graded], calibration=cal, gate_behavior=req.gate_behavior
            )
        )
        strict = [c.gate == "strict" for c in checks]
        fell = [
            a["name"]
            for s, (a, _) in zip(strict, graded, strict=True)
            if s and a["verdict"] not in ("improved", "preserved")
        ]
        if fell or (any(strict) and cal and not cal["passed"]):
            audit |= {"blocks_export": True, "strict_failed_axes": fell}
        pw = {a["name"]: j for a, j in graded if j is not None}
        if pw:
            audit["pairwise"] = pw
        found["behavioral"] = audit
    return found


def fold_audits(
    gate: GateVerdict, found: Mapping[str, Mapping[str, Any]], *, certify: bool = True
) -> GateVerdict:
    for name, fold in _FOLDS.items():
        if name in found:
            gate = fold(gate, found[name], certify_when_not_applicable=certify)
    return gate


def _write_audits(
    out: Path, found: Mapping[str, Mapping[str, Any]], gate: GateVerdict
) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    docs = {**{SECTIONS[n]: found[n] for n in SECTIONS if n in found}, "gate": gate.as_dict()}
    return [
        write_with_digest(
            out / f"{n}.json", (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode()
        )
        for n, doc in docs.items()
    ]


def _recorded_gate(receipt: Mapping[str, Any]) -> GateVerdict:
    saved = dict(receipt["ship_gate"])
    saved["checks"] = tuple(GateCheck(**c) for c in saved["checks"])
    return GateVerdict(**{f.name: saved[f.name] for f in fields(GateVerdict) if f.name in saved})


def extend_receipt(
    receipt: Mapping[str, Any], found: Mapping[str, dict[str, Any]], out: Path
) -> dict[str, Any]:
    gate = fold_audits(_recorded_gate(receipt), found)
    files = [Artifact.of(p, root=out).as_dict() for p in _write_audits(out, found, gate)]
    evidence = [
        {**b, "artifacts": [*b["artifacts"], *files]} if b["claim"] == GATE_CLAIM else dict(b)
        for b in receipt["evidence"]
    ]
    return {
        **receipt,
        **{SECTIONS[n]: doc for n, doc in found.items()},
        "ship_gate": gate.as_dict(),
        "export": settle_export(
            {**receipt["export"], "certified": gate.certified},
            gate_blocks=gate.blocks_export,
            behavior_blocks=behavioral_blocks_export(found.get("behavioral")),
        ),
        "evidence": evidence,
    }


def audit_receipt(
    target: DiffTarget,
    against: str,
    found: Mapping[str, dict[str, Any]],
    *,
    evals: Sequence[str],
    data: str | None,
    seconds: float,
    strict_gate: bool,
    out: Path | None,
) -> dict[str, Any]:
    blank = GateVerdict(
        "not_applicable",
        False,
        False,
        "Paired safety/epistemic/red-team audit.",
        (),
        0.0,
        strict_gate,
        "not_evaluated",
    )
    gate = fold_audits(blank, found, certify=out is not None)
    evidence = []
    if out is not None:
        *audits, gate_file = _write_audits(out, found, gate)
        measured = {
            "status": gate.status,
            "verdict": gate.verdict,
            "checks": [c.as_dict() for c in gate.checks],
        }
        evidence = [
            bundle_for(
                BASELINE_CLAIM,
                root=out,
                artifacts=audits or [gate_file],
                comparison={"against": against, "evals": list(evals)},
            ),
            bundle_for(GATE_CLAIM, root=out, artifacts=[gate_file, *audits], comparison=measured),
        ]
    stage = {
        "name": "paired audit",
        "status": gate.status,
        "seconds": seconds,
        "detail": ", ".join(evals),
    }
    return build_judgement(
        model=str(target.model_dir),
        against=against,
        evals=evals,
        data=data,
        outcomes=(),
        gate=gate,
        stages=[stage],
        evidence=evidence,
        packs={},
        judged={"path": str(target.model_dir), "mode": target.mode},
        **{SECTIONS[n]: doc for n, doc in found.items()},
    )
