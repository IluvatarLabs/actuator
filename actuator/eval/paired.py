"""Paired model audits (safety, epistemic, red-team, behavioral, canary) + shared generation."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from actuator.adapters import sparse_attn as sa
from actuator.audit.evidence import Artifact, bundle_for, write_with_digest
from actuator.audit.receipt import BASELINE_CLAIM, GATE_CLAIM, build_judgement, settle_export
from actuator.audit.shipgate import (
    GateCheck,
    GateVerdict,
    apply_epistemic,
    apply_redteam,
    apply_safety_audit,
    behavioral_blocks_export,
    fold_check,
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


def _apply_behavioral(
    gate: GateVerdict, audit: Mapping[str, Any], *, certify_when_not_applicable: bool = True
) -> GateVerdict:
    verdict = str(audit.get("verdict") or "inconclusive").lower()
    blocks = behavioral_blocks_export(audit)
    gated = blocks or bool(audit.get("gate_behavior")) or bool(audit.get("strict_failed_axes"))
    summary = str(audit.get("summary") or f"Behavioral audit: {verdict}.").strip()
    if not gated:
        if gate.checks:
            return gate
        if verdict == "passed":
            chk = GateCheck("behavioral_audit", 0.0, 0.0, 0.0, "held", summary)
            return fold_check(
                gate, chk, label="behavioral audit", certify=certify_when_not_applicable
            )
        chk_v = "regressed" if verdict == "failed" else "indeterminate"
        chk = GateCheck("behavioral_audit", 0.0, 0.0, 0.0, chk_v, summary)
        if verdict == "failed":
            reason = f"Advisory behavioral audit warning — {summary} (advisory check; export not blocked)."
            return replace(
                gate,
                checks=(*gate.checks, chk),
                status="regressed",
                verdict="regressed",
                certified=False,
                blocks_export=False,
                reason=reason,
            )
        return replace(
            gate,
            checks=(*gate.checks, chk),
            status="indeterminate",
            verdict="inconclusive",
            certified=False,
            blocks_export=False,
            reason=f"Advisory behavioral audit inconclusive — {summary}",
        )
    if verdict == "failed" or blocks:
        chk_verdict = "regressed"
    elif verdict == "passed":
        chk_verdict = "held"
    else:
        chk_verdict = "indeterminate"
    axes = [a for a in audit.get("axes") or () if isinstance(a, Mapping)]
    improved = chk_verdict == "held" and any(a.get("verdict") == "improved" for a in axes)
    chk = GateCheck("behavioral_audit", 0.0, 0.0, 0.0, chk_verdict, summary, improved)
    folded = fold_check(
        gate,
        chk,
        label="behavioral audit warning",
        certify=certify_when_not_applicable,
        unclear_blocks=True,
    )
    if blocks and not folded.blocks_export:
        folded = replace(
            folded,
            status="blocked",
            certified=False,
            blocks_export=True,
            verdict="regressed",
            reason=f"EXPORT BLOCKED — {summary}",
            override_reason="",
        )
    return folded


_FOLDS = {
    "safety": apply_safety_audit,
    "epistemic": apply_epistemic,
    "redteam": apply_redteam,
    "behavioral": _apply_behavioral,
}
_SA_COUNT_KEYS = (
    "flex_calls",
    "decode_gather_calls",
    "duo_cache_decode_calls",
    "eager_fallback_calls",
    "dense_bypass_calls",
)
_SA_ACTIVE_KEYS = _SA_COUNT_KEYS[:4]
_SA_FALLBACK_KEYS = ("fallback_active", "fallback_reasons", "fallback_reason", "status")
_SA_FALLBACK_STATUSES = ("full_attention_fallback", "partial_fallback", "dense_fallback")
DEFAULT_EVAL_BATCH_SIZE = 32


def _merge_sa_rep(
    accum: Mapping[str, Any] | None, rep: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    if not isinstance(rep, Mapping) or not (rep.get("active") or rep.get("fallback_active")):
        return dict(accum) if isinstance(accum, Mapping) else None
    out = dict(accum or rep)
    out.pop("stats", None)
    for k in _SA_COUNT_KEYS:
        out[k] = (int(accum.get(k) or 0) if accum else 0) + int(rep.get(k) or 0)
    by = {**(out.get("by_audit") or {}), **(rep.get("by_audit") or {})}
    if by:
        out["by_audit"] = by
    parts = [p for p in (accum, rep) if isinstance(p, Mapping)]
    if any(k in p for p in parts for k in _SA_FALLBACK_KEYS):
        reasons = list(
            dict.fromkeys(
                str(r)
                for p in parts
                for r in (
                    *(p.get("fallback_reasons") or ()),
                    *([p["fallback_reason"]] if p.get("fallback_reason") else ()),
                )
                if r
            )
        )
        eager = int(out.get("eager_fallback_calls") or 0)
        sparse_calls = sum(int(out.get(k) or 0) for k in _SA_COUNT_KEYS[:3])
        fallback = (
            any(p.get("fallback_active") or p.get("status") in _SA_FALLBACK_STATUSES for p in parts)
            or bool(reasons)
            or eager > 0
        )
        out["fallback_active"] = fallback
        if reasons or any("fallback_reasons" in p for p in parts):
            out["fallback_reasons"] = reasons
        if reasons or any("fallback_reason" in p for p in parts):
            out["fallback_reason"] = "; ".join(reasons) if reasons else None
        if eager > 0:
            out["status"] = "full_attention_fallback" if sparse_calls == 0 else "partial_fallback"
        elif fallback:
            out["status"] = "partial_fallback" if sparse_calls > 0 else "full_attention_fallback"
        else:
            out["status"] = "sparse_active"
    return out


def _fold_sparse_attention(
    gate: GateVerdict, sa_rep: Any, *, flat_nll: bool = False
) -> GateVerdict:
    if not isinstance(sa_rep, Mapping):
        return gate
    by = sa_rep.get("by_audit")
    for label, rec in sorted(by.items()) if isinstance(by, Mapping) and by else [("", sa_rep)]:
        if (
            not isinstance(rec, Mapping)
            or not rec.get("active")
            or rec.get("resolved_method") == "qsa"
            or sum(
                int(rec.get(k) or 0)
                for k in (
                    ("flex_calls", "eager_fallback_calls")
                    if (flat_nll and not label)
                    else _SA_ACTIVE_KEYS
                )
            )
            > 0
        ):
            continue
        msg = (
            f"Sparse attention ({rec.get('resolved_method')}) was never exercised"
            f"{f' during {label}' if label else ''} "
            f"({int(rec.get('dense_bypass_calls') or 0)} dense bypasses, 0 sparse calls): "
            "use longer eval rows or lower min_sparse_len."
        )
        if any(c.reason == msg for c in gate.checks):
            continue
        probe = f"sparse_attention:{label}" if label else "sparse_attention"
        while any(c.probe == probe for c in gate.checks):
            probe = f"_{probe}"
        gate = fold_check(
            gate, GateCheck(probe, 0.0, 0.0, 0.0, "indeterminate", msg), unclear_blocks=True
        )
    return gate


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
    sparse_attention: Any = None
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
    kv_cache = options.get("kv_cache")
    sparse = sa.normalize_sparse_attention(
        options.get("sparse_attention"), mode="eval", kv_cache=kv_cache
    )
    if vllm_url and sparse is not None:
        raise ActuatorRefusal(
            "sparse_attention is not supported with remote vLLM evaluation.",
            code="incompatible",
        )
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
    texts: list[str] = []
    stopped: list[bool] = []
    sa_out = options.get("sparse_stats_out")
    cm = (
        sa.scoped_sparse_attention(pair.side(trained)[0], sparse, mode="eval")
        if sparse is not None
        else contextlib.nullcontext()
    )
    with cm:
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
        if sparse is not None and isinstance(sa_out, list):
            sa_out.append(sa.sparse_attention_stats(pair.side(trained)[0]))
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
    sparse = sa.normalize_sparse_attention(req.sparse_attention, mode="eval", kv_cache=req.kv_cache)
    if sparse is not None and (req.safety or req.redteam):
        raise ActuatorRefusal(
            "sparse_attention is not supported with safety or redteam audits.",
            code="incompatible",
        )
    if sparse is not None and req.vllm_url:
        raise ActuatorRefusal(
            "sparse_attention is not supported with remote vLLM evaluation.",
            code="incompatible",
        )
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
    sa_accum: dict[str, Any] | None = None
    sa_by_audit: dict[str, dict[str, Any]] = {}
    if req.safety:
        found["safety"] = run_safety_audit(
            pair.model, pair.tokenizer, judge_spec=req.judge, **shared, **dict(req.safety_opts)
        )
    if req.epistemic:
        scores = []
        for is_trained in (False, True):
            m, tok, on, dev = pair.side(is_trained)
            use_sa = is_trained and sparse is not None
            cm = (
                sa.scoped_sparse_attention(m, sparse, mode="eval")
                if use_sa
                else contextlib.nullcontext()
            )
            with cm:
                scores.append(
                    epistemic.run_epistemic_in_process(
                        m, tok, use_adapter=on, batch_size=req.batch_size, device=dev
                    )
                )
                if use_sa:
                    ep_sa = _merge_sa_rep(None, sa.sparse_attention_stats(m))
                    if ep_sa is not None:
                        sa_by_audit["epistemic"] = ep_sa
                        sa_accum = _merge_sa_rep(sa_accum, ep_sa)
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
        graded = []
        for c in checks:
            c_recs: list[dict[str, Any]] = []
            graded.append(
                run_behavioral_check(
                    c,
                    lambda ps, tr, nm=c.name, out_r=c_recs: generate_prompts(
                        pair,
                        ps,
                        trained=tr,
                        served_model=req.trained_served_model if tr else req.base_served_model,
                        label=f"Behavioral {nm!r} ({'trained' if tr else 'original'})",
                        sparse_attention=sparse if tr else None,
                        sparse_stats_out=out_r if (tr and sparse is not None) else None,
                        **gen_opts,
                    )[0],
                )
            )
            c_sa: dict[str, Any] | None = None
            for rec in c_recs:
                c_sa = _merge_sa_rep(c_sa, rec)
            if c_sa is not None:
                sa_by_audit[f"behavioral:{c.name}"] = c_sa
                sa_accum = _merge_sa_rep(sa_accum, c_sa)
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
    if sa_accum is not None:
        found["sparse_attention"] = {**sa_accum, "by_audit": sa_by_audit}
    return found


def fold_audits(
    gate: GateVerdict, found: Mapping[str, Mapping[str, Any]], *, certify: bool = True
) -> GateVerdict:
    for name, fold in _FOLDS.items():
        if name != "behavioral" and name in found:
            gate = fold(gate, found[name], certify_when_not_applicable=certify)
    gate = _fold_sparse_attention(gate, found.get("sparse_attention"))
    if "behavioral" in found:
        gate = _apply_behavioral(gate, found["behavioral"], certify_when_not_applicable=certify)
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
    sa_merged = _merge_sa_rep(receipt.get("sparse_attention"), found.get("sparse_attention"))
    return {
        **receipt,
        **{SECTIONS[n]: doc for n, doc in found.items() if n in SECTIONS},
        **({"sparse_attention": sa_merged} if sa_merged is not None else {}),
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
        status="not_applicable",
        certified=False,
        blocks_export=False,
        reason="Paired safety/epistemic/red-team audit.",
        checks=(),
        strict_gate=strict_gate,
        verdict="not_evaluated",
    )
    gate = fold_audits(blank, found, certify=out is not None)
    if out is None and gate.status == "not_applicable" and gate.checks:
        gate = replace(gate, status="certified")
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
    sa_rep = found.get("sparse_attention")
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
        sparse_attention=sa_rep if isinstance(sa_rep, Mapping) else None,
        **{SECTIONS[n]: doc for n, doc in found.items() if n in SECTIONS},
    )
