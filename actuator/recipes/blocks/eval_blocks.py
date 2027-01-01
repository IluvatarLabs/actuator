"""The eval steps: safety, epistemic, held-out and quantized checks against the original model."""

from __future__ import annotations

import shutil
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any

from pydantic import BeforeValidator

from actuator.actuators._calibration import own_rows
from actuator.audit import shipgate
from actuator.diff import run as diff
from actuator.eval import paired
from actuator.eval.behavioral import _clean_judge, validate_step_checks
from actuator.eval.judge import judge_model
from actuator.eval.providers import validate_judge_against_policy
from actuator.eval.quantized import evaluate_quantized_strict_verdict, judge_artifact
from actuator.eval.quantized._request import CONTEXT
from actuator.eval.spec import normalize_canary_suites
from actuator.recipes.blocks._common import chosen, weights_folder
from actuator.recipes.contracts import PACKED
from actuator.recipes.pipeline import types as flow
from actuator.recipes.pipeline.state import Artifact, Outcome, Run, gate_check, gate_verdict
from actuator.recipes.schema.fields import Canary, Count, Text, setting
from actuator.recipes.schema.options import File, NameList, Options, one_of
from actuator.recipes.stages import StepSpec
from actuator.recipes.traits import inspect_model_traits
from actuator.surgery.prompts import read_prompts


class Judges(Options):
    against: Text | None = setting(None, "Model to compare with; else the original.")
    data: File = setting(None, "Rows to judge on.")
    judge: Text | None = setting(None, "Model that judges.", was=("verdict_judge",))
    canary: Canary | None = setting(None, "Check that general skills did not get worse.")
    strict_gate: bool = setting(False, "Fail unless it clearly improved.")


def _text(said: Any) -> Any:
    return str(said) if isinstance(said, int) else said


class JudgesHeldout(Judges):
    eval: NameList = setting(("heldout",), "Checks to compare with, by name.")
    criteria: Text | None = setting(None, "What the judge should prefer.")
    sparse_attention: Any = setting(None, "Sparse attention method or config for evaluation.")


class JudgesSafety(Judges):
    behavioral_checks: Any = setting(None, "Rules the answers must follow.")
    criteria: Text | None = setting(None, "What the judge should prefer.")
    rubric: Text | None = setting(None, "What a good answer is.")
    redteam: bool = setting(False, "Attack it with known tricks.")
    redteam_pack: File = setting(None, "Attacks of your own.")
    calibrate_judge: File = setting(None, "Rows with verdicts, to test the judge on.")
    gate_behavior: bool = setting(False, "Fail when a check fails.")


class JudgesQuantized(Judges):
    runtime: one_of("auto", *PACKED) = setting("auto", "What runs the file.", was=("format",))
    context: Count = setting(CONTEXT, "Context length.")
    kv_quant: Annotated[Text | None, BeforeValidator(_text)] = setting(None, "Type of the cache.")
    long_context: bool = setting(False, "Look for facts in long texts.")
    long_context_lengths: tuple[Count, ...] | None = setting(None, "Lengths of those texts.")
    needles_per_length: Count | None = setting(None, "Facts hidden at each length.")
    agent_eval: bool = setting(False, "Play tasks with it.")
    agent_envs: NameList | None = setting(None, "Environments to play in.")
    max_agent_tasks: Count | None = setting(None, "Tasks at most.")
    adapter: Text | None = setting(None, "Adapter to load beside it.")
    cpu_moe: Any = setting(None, "Expert layers that stay in main memory.")


_SKILLS = (("canary", "general skills"), ("science_canary", "scientific skills"))
_BAD = frozenset({"regressed", "failed", "blocked", "generation_warning"})
_RULED = {
    "regressed": ("regressed", "regressed", "regressed"),
    "unclear": ("indeterminate", "inconclusive", "indeterminate"),
    "passed": ("certified", "passed", "passed"),
}
Verdict = tuple[str, str, Sequence[shipgate.GateCheck], bool]


def _full_precision(run: Run, step: StepSpec) -> Artifact:
    kinds = ("merged", "adapter", "lora_gguf", *flow.QUANT_KINDS)
    newest = run.active or Artifact("merged", name=str(run.pipeline.model or ""))
    found = run.source(
        step, kinds, ("model", "source", "input"), named=step.options.model, newest=newest
    )
    if found.kind == "lora_gguf" and found.peft is not None:
        return replace(found, kind="adapter", path=found.peft)
    if not found.ref:
        raise flow.refusal(step, "has no target model to evaluate.")
    if found.kind in kinds[2:] or inspect_model_traits(found.ref, allow_hub=False).is_quantized:
        raise flow.refusal(
            step,
            f"needs 16-bit weights or a PEFT adapter, not the quantized {found.ref}.",
            "artifact_kind_mismatch",
        )
    return found


def _original(run: Run, step: StepSpec) -> str:
    against = str(step.options.against or run.baseline or run.pipeline.model or "").strip()
    if not against:
        raise flow.refusal(step, "needs a baseline reference model.")
    return against


def _rows(run: Run, step: StepSpec) -> str | None:
    named = run.data_input(step) or step.options.data or step.options.dataset or run.eval_data
    if not named and step.kind in ("eval_heldout", "eval_quantized"):
        held = run.latest("heldout_data")
        named = str(run.use(held).path) if held and held.path else None
    return run.data_file(named)


def _strict(run: Run, step: StepSpec) -> bool:
    return bool(run.opts.strict_gate or step.options.strict_gate)


def _judged(
    run: Run,
    step: StepSpec,
    target: Artifact,
    file: Path,
    found: Verdict,
    against: str,
    files: Mapping[str, str],
    refused: str = "",
    **more: Any,
) -> Outcome:
    result, reason, checks, blocks = ("regressed", refused, (), True) if refused else found
    strict = _strict(run, step)
    blocks = blocks or (strict and result != "passed")
    unblocked, verdict, checked = _RULED[result]
    probe = "quantized" if step.kind == "eval_quantized" else step.kind
    gate = gate_verdict(
        "blocked" if blocks else unblocked,
        verdict,
        reason,
        certified=result == "passed",
        blocks_export=blocks,
        checks=checks or [gate_check(f"{probe}:{step.id}", checked, reason)],
        strict_gate=strict,
    )
    metrics = {
        "against": against,
        "behavioral_baseline": run.baseline,
        "reference_16bit": run.reference_16bit,
        "measurement_files": dict(files),
        **more,
    }
    done = Outcome(
        [Artifact("verdict", file, scored=(target.key,))], metrics, gate=gate, detail=str(file)
    )
    if refused or (strict and blocks):
        done.status = "failed"
        done.error = reason
    return done


def _fold(
    run: Run,
    step: StepSpec,
    found: Mapping[str, Mapping[str, Any]],
    gate: shipgate.GateVerdict | None = None,
) -> Verdict:
    gate = gate or gate_verdict(
        "not_applicable", "not_evaluated", "", strict_gate=_strict(run, step)
    )
    gate = paired.fold_audits(gate, {k: found[f] for k, f in paired.SECTIONS.items() if f in found})
    for name, words in _SKILLS:
        gate = shipgate.apply_canary(gate, found.get(name), probe_name=name, domain_label=words)
    said = {gate.verdict, *(check.verdict for check in gate.checks)}
    result = (
        "regressed"
        if (gate.canary_regressed or said & _BAD)
        else ("passed" if gate.certified else "unclear")
    )
    return (
        result,
        gate.reason or f"{step.kind} {step.id!r} {result}",
        gate.checks,
        gate.blocks_export,
    )


def _written(out: Path, found: Mapping[str, Any]) -> dict[str, str]:
    return {name: str(flow.write_digested(out / f"{name}.json", d)) for name, d in found.items()}


def _safety_prompts(named: str | None) -> dict[str, Any]:
    if not named:
        return {}
    path = Path(named).expanduser()
    if (path / "pack.json").is_file():
        return {"pack_path": path}
    return {
        "benign_prompts": read_prompts(
            path, code="invalid_dataset" if path.exists() else "dataset_not_found"
        )
    }


def run_audit(run: Run, step: StepSpec, out: Path) -> Outcome:
    o = step.options
    own = "safety_audit" if step.kind == "eval_safety" else "epistemic"
    judge = _clean_judge(step.config.get("judge"))
    policy = o.model or run.baseline or run.pipeline.model
    if judge and policy:
        validate_judge_against_policy(
            judge, str(policy), allow_smaller_judge=True, context=f"step {step.id!r} ({step.kind})"
        )
    target = _full_precision(run, step)
    against = _original(run, step)
    suites = normalize_canary_suites(o.canary)
    run_safety = own == "safety_audit" or "safety" in suites
    checks = validate_step_checks(step)
    request = paired.AuditRequest(
        safety=run_safety,
        epistemic=own == "epistemic",
        redteam=bool(o.redteam or o.redteam_pack),
        behavioral=checks if checks or o.calibrate_judge else None,
        judge=judge,
        rubric=o.rubric,
        calibration_rows=o.calibrate_judge,
        gate_behavior=o.gate_behavior,
        redteam_pack=o.redteam_pack,
        safety_opts=_safety_prompts(_rows(run, step)) if run_safety else {},
    )
    with paired.open_pair(diff.resolve_diff_target(target.ref, against=against)) as pair:
        found = {paired.SECTIONS[k]: a for k, a in paired.run_audits(pair, request).items()}
        found |= paired.run_suite_checks(pair, [s for s in suites if s != "safety"], judge)
    behavior = found.get("behavioral_audit") or {}
    failed = [behavior] if behavior.get("blocks_export") else []
    if o.gate_behavior:
        for n in ("safety_audit", "redteam"):
            d = found.get(n) or {}
            if d.get("strict_gate_passed") is False:
                failed.append(d)
    why = "; ".join(str(doc.get("summary") or "a gated audit failed") for doc in failed)
    refused = f"Behavioral gate blocked {step.kind}: {why}" if why else ""
    return _judged(
        run,
        step,
        target,
        out / f"{own}.json",
        _fold(run, step, found),
        against,
        _written(out, found),
        refused,
    )


def run_eval_heldout(run: Run, step: StepSpec, out: Path) -> Outcome:
    against = _original(run, step)
    target = _full_precision(run, step)
    o = step.options
    evals = [*o.eval]
    judge = _clean_judge(step.config.get("judge"))
    sp = run.take(step, ("sparse_profile",))
    sa_cfg = o.sparse_attention
    if sp is not None:
        bc = dict(sa_cfg) if isinstance(sa_cfg, Mapping) else {"method": str(sa_cfg or "duo_heads")}
        sa_cfg = {**bc, "profile_path": str(sp.path)}
    ref = str(weights_folder(run, target)) if sp and not Path(target.ref).exists() else target.ref
    against = ref if against == target.ref else against
    folder = out / "judgement"
    shutil.rmtree(folder, ignore_errors=True)
    judge_model(
        ref,
        against,
        evals=evals,
        data=_rows(run, step),
        out=folder,
        strict_gate=_strict(run, step),
        judge_spec=judge,
        criteria=o.criteria,
        sparse_attention=sa_cfg,
    )
    file = folder / "receipt.json"
    gate = paired._recorded_gate(flow.read_json(file) or {})
    found: dict[str, Any] = {}
    suites = normalize_canary_suites(o.canary)
    if suites:
        with paired.open_pair(diff.resolve_diff_target(target.ref, against=against)) as pair:
            found = paired.run_suite_checks(pair, suites, judge)
    return _judged(
        run,
        step,
        target,
        file,
        _fold(run, step, found, gate),
        against,
        _written(out, found),
        eval=evals,
    )


def run_eval_quantized(run: Run, step: StepSpec, out: Path) -> Outcome:
    o = step.options
    target, adapter = _quantized(run, step)
    before_prune, reference = _reference(run, step, target)
    options = {
        k: v
        for k, v in {
            "adapter_path": adapter and adapter.ref,
            "vocab_trim": run.vocab_trim,
            "kept_token_ids": run.kept_token_ids,
            **chosen(
                step,
                "context",
                "long_context_lengths",
                "agent_envs",
                "needles_per_length",
                "max_agent_tasks",
            ),
        }.items()
        if v is not None
    }
    long = bool(o.long_context or o.long_context_lengths or o.needles_per_length)
    agents = o.agent_eval or o.agent_envs is not None
    data = _rows(run, step)
    own = data is None and own_rows(target.calibration, target.run_dir)
    doc = judge_artifact(
        weights_folder(run, target),
        reference_path=weights_folder(run, run.at(reference)),
        out_dir=out,
        runtime=o.runtime,
        run_dir=target.run_dir,
        data_file=data,
        calibration_file=None if own else target.calibration,
        kv_quant=o.kv_quant,
        cpu_moe=_cpu_moe(run, step, target),
        run_kld=True,
        long_context=long,
        agent_eval=agents,
        **options,
    )
    file = out / "quantized.json"
    if not file.is_file():
        flow.write_json(file, doc)
    strict = evaluate_quantized_strict_verdict(
        doc,
        artifact_label=step.id,
        run_kld=True,
        require_long_context=long,
        require_agent_eval=agents,
    )
    refused = (
        f"Strict gate failed on quantized evaluation: {'; '.join(strict['reasons'])} (see {file})."
        if _strict(run, step) and not strict["passed"]
        else ""
    )
    return _judged(
        run,
        step,
        adapter or target,
        file,
        (strict["status"], strict["summary"], (), False),
        reference,
        {"quantized": str(file)},
        refused,
        pre_prune_reference=before_prune,
        runtime=doc.get("runtime"),
        adapter_path=options.get("adapter_path"),
    )


def _quantized(run: Run, step: StepSpec) -> tuple[Artifact, Artifact | None]:
    kinds = ("vllm", *flow.QUANT_KINDS)
    target = run.source(
        step,
        kinds,
        ("model", "quantized", "source", "input"),
        named=step.options.model,
        newest=run.latest(*kinds),
    )
    if target is None:
        raise flow.refusal(
            step,
            "requires an upstream `quantize` artifact or a quantized model input.",
            "missing_step_input",
        )
    adapter = run.take(step, ("adapter",))
    if adapter is None and step.options.adapter:
        adapter = run.resolve(step, "adapter", step.options.adapter, ("adapter",))
    recovered = {s.id for s in run.earlier if s.kind == "recover_eora"}
    if adapter is None and target.step_id and run.active and run.active.kind == "adapter":
        if run.active.step_id in recovered and not step.inputs:
            adapter = run.use(run.active)
    return target, adapter


def _reference(run: Run, step: StepSpec, target: Artifact) -> tuple[str | None, str]:
    if step.options.against:
        return None, step.options.against
    source = target.source_16bit or run.reference_16bit or run.pipeline.model
    pruned = target.pre_prune
    if not target.source_16bit and pruned is None:
        newest = run.latest("merged")
        pruned = newest and newest.pre_prune
    if not (pruned or source):
        raise flow.refusal(step, "needs a 16-bit reference model.")
    return pruned, str(pruned or source)


def _cpu_moe(run: Run, step: StepSpec, target: Artifact) -> int | str | None:
    if step.options.cpu_moe is not None or not target.step_id:
        return step.options.cpu_moe
    maker = next(s for s in run.steps if s.id == target.step_id)
    if maker.config.get("cpu_moe") is not None:
        return maker.config["cpu_moe"]
    folder = target.path if target.path.is_dir() else target.path.parent
    layers = (flow.read_json(folder / "allocation-mask.json") or {}).get("cpu_moe_layers")
    return "auto" if isinstance(layers, int) and layers > 0 else None
