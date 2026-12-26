"""Single-recipe training execution: fast in-process (TRL/MLX/embed/specialist) and strict."""

from __future__ import annotations

import math
import os
import shutil
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from actuator.actuators.export import ExportArtifact, export_backend_native, inspect_artifact
from actuator.adapters import mlx
from actuator.audit.evidence import EvidenceBundle
from actuator.audit.receipt import heldout_outcome, outcome_for, write_receipt
from actuator.audit.shipgate import GateVerdict, append_decision_tsv, ship_gate
from actuator.audit.spend import spend_scope
from actuator.compress._gguf_contracts import read_gguf_base_manifest
from actuator.data.rows import hub_validated, iter_rows, rows_as_trained, split_parts, validate
from actuator.errors import ActuatorDefect, ActuatorRefusal, plain_error, write_refusal
from actuator.eval import heldout as heldout_check
from actuator.eval.heldout import heldout_score
from actuator.eval.judge_llm import evaluate_pairwise
from actuator.eval.spec import HELDOUT, REFUSALS
from actuator.probes.integrity import audit_run_answers
from actuator.recipes import schema
from actuator.recipes.blocks import measure, weights
from actuator.recipes.blocks._common import stamp_bundle_acl
from actuator.recipes.pipeline import heldout as splits, types as flow, validate as _check
from actuator.recipes.pipeline.state import evidence_bundles, gate_check, gate_verdict, seal_receipt
from actuator.recipes.plan import resolve_auto_lr_recipe
from actuator.recipes.schema import MANAGED_ENV_PREFIXES, ApplianceRecipe, load_recipe
from actuator.recipes.stages import runs_agent_tasks
from actuator.runtime.llama_server import resolve_llama_server_bin

EMBED_KINDS = ("embed", "rerank")
_RAW_ROWS = ("cartridge", "reward_head")
_SHOWN_IF_SET = ("split_advisory", "system_prompt", "copies_set_aside", "split_note")
_SPLIT_FACTS = (*_SHOWN_IF_SET[1:], "revision_verified", "unused_columns", "mix")
_UNPLANNED: Any = object()


def _prepare(recipe: ApplianceRecipe) -> ApplianceRecipe:
    recipe = resolve_auto_lr_recipe(_check.validate_document(recipe)[0])
    flow.refuse_unavailable_engine(recipe)
    kind = recipe.transform.kind
    if kind in EMBED_KINDS:
        from actuator.adapters.embed import refuse_unavailable_embed as refuse
    elif kind in flow.HEADS:
        from actuator.adapters.specialist import refuse_unavailable_specialist as refuse
    elif recipe.trainer_settings.engine != "mlx":
        from actuator.adapters.trl.appliance import refuse_unavailable as refuse
    else:
        return recipe
    refuse(recipe)
    return recipe


def is_packed_gguf(recipe: ApplianceRecipe) -> bool:
    return schema.is_gguf_source(recipe.model, recipe.gguf_file)


def run_pipeline(
    recipe: ApplianceRecipe,
    *,
    out_dir: str | Path,
    overwrite: bool = False,
    verbose: bool = False,
    use_cache: bool = True,
    held: Any = _UNPLANNED,
) -> flow.PipelineResult:
    """Run one training recipe end to end in this process."""
    recipe = _prepare(recipe)
    folder = Path(out_dir)
    if held is _UNPLANNED:
        held = splits.plan_held_out(recipe)
    if runs_agent_tasks(recipe):
        _check.refuse_without_docker()
    strict = recipe.eval.mode == "strict"
    packed = is_packed_gguf(recipe)
    if strict and packed:
        resolve_llama_server_bin()
    with flow.using(folder):
        flow.refuse_claimed(folder, overwrite=overwrite, recipe=recipe)
        recipe, advisory = splits.write_held_out(recipe, held, folder)
        flow.claim_run_dir(folder, overwrite=overwrite)
        (folder / flow.PHASES_FILE).write_text("", encoding="utf-8")
        if strict and packed and recipe.lora is not None:
            recipe = recipe.having({"export.format": "lora-gguf"})
        job = flow.Job(recipe, folder, folder, advisory, verbose)
        with spend_scope(recipe, folder) as ledger:
            if strict and not packed:
                job.recipe = measure.measure_reference(
                    recipe, folder, use_cache=use_cache, verbose=verbose
                )
                _train_and_save(job)
                result = _finish(job)
            else:
                result = _train_and_judge(job)
                if strict:
                    _judge_as_gguf(job, result)
        if ledger is not None:
            result.receipt["spend"] = ledger.snapshot()
            write_receipt(folder, result.receipt)
        return result


def run_recipe(args: Any) -> int:
    """One launched worker process for ``actuator run``."""
    stage = os.environ.get(flow.TRAINING_STAGE_ENV)
    try:
        if not stage:
            w = os.environ.get("WORLD_SIZE", "1")
            raise flow.not_run(f"Start the processes with `actuator run {args.recipe} --gpus {w}`.")
        loaded = splits.with_handed_split(measure.with_handed_sources(load_recipe(args.recipe)))
        recipe = _prepare(loaded)
        root = Path(args.out or recipe.report)
        folder = None
        if _writes_the_record(recipe):
            folder = flow.claim_run_dir(
                root, new_run_id=args.new_run_id, overwrite=args.overwrite, recipe=recipe
            )
        _train_and_save(flow.Job(recipe, folder, root, verbose=args.verbose))
        return flow.EXIT_OK
    except Exception as exc:
        said = str(exc) if isinstance(exc, ActuatorRefusal) else plain_error(exc)
        if stage and said is not None and os.environ.get("RANK", "0") == "0":
            flow.write_run_refused(Path(stage), said)
            write_refusal(exc)
        raise


def after_training(
    recipe: ApplianceRecipe, run_dir: Path, args: Any, log: Path | None = None
) -> int:
    root = Path(getattr(args, "out", None) or recipe.report)
    advisory = flow._ADVISED.pop() if flow._ADVISED else None
    verbose = bool(getattr(args, "verbose", False))
    return _finish(flow.Job(recipe, Path(run_dir), root, advisory, verbose, log)).exit_code


def _train_and_judge(job: flow.Job) -> flow.PipelineResult:
    t = job.recipe.transform
    plan = measure.heldout_plan(job.recipe) if job.judges and t.dataset is not None else None
    if not job.judges:
        job.advisory = None
    elif (
        t.dataset is None
        and str(t.environment or "").startswith(MANAGED_ENV_PREFIXES)
        and not job.advisory
    ):
        job.advisory = (
            f"{t.environment} holds no examples back; name a dataset of prompts to judge."
        )
    measure.download_phase(job.recipe, job.dir)
    if t.kind in EMBED_KINDS:
        return _run_embedding(job, plan)
    if t.kind in flow.HEADS:
        return _run_specialist(job)
    if job.recipe.trainer_settings.engine == "mlx":
        return _run_mlx(job, plan)
    return _run_trl(job, plan)


def _run_trl(job: flow.Job, plan: dict[str, Any] | None) -> flow.PipelineResult:
    from actuator.adapters.trl.appliance import quiet_backend_logging, run_single_process

    quiet_backend_logging()
    job.recipe = measure.with_sources(job.recipe)
    packs = measure.probe_packs(job.recipe) if job.judges else {}
    gate, export, found = run_single_process(job, plan, packs)
    if job.judged is None:
        return seal_training(job, gate, export)
    said = _precision_facts(job, export)
    dtype = (
        said["judged_precision"]
        if is_packed_gguf(job.recipe)
        else ("4-bit nf4" if job.recipe.quantization else job.judged.numerics["dtype"])
    )
    if job.recipe.lora is not None:
        job.judged.loaded = {
            "original": f"{job.recipe.model} as it trains ({dtype}), with the adapter off",
            "trained": f"the same model with the trained adapter on ({dtype})",
        }
    else:
        job.judged.loaded = {
            "original": f"{job.recipe.model} ({dtype}), before training",
            "trained": f"trained model ({dtype})",
        }
    job.judged.said = said
    return seal_training(job, gate, export, **found, **said)


def _precision_facts(job: flow.Job, export: Mapping[str, Any]) -> dict[str, Any]:
    recipe = job.recipe
    numerics = job.judged.numerics
    formats = export.get("formats") or ()
    dtype = numerics.get("dtype")
    named = f" ({dtype})" if dtype in ("bfloat16", "float16") else ""
    exported: str | None = f"LoRA adapter (merges to 16-bit{named})"
    if is_packed_gguf(recipe):
        quant = job.training.get("gguf_quant_summary") or numerics.get("gguf_quant")
        judged = f"packed GGUF ({quant or Path(str(recipe.gguf_file or recipe.model)).stem})"
        if "lora-gguf" in formats or recipe.saved_as == "lora-gguf":
            exported = f"GGUF LoRA adapter ({weights.lora_gguf_dtype(recipe)})"
    else:
        q = job.training.get("quantization")
        loaded = q if isinstance(q, Mapping) else {}
        in_4bit = (
            loaded.get("load_in_4bit")
            or loaded.get("bnb_4bit_quant_type")
            or loaded.get("bits") == 4
        )
        experts = recipe.trainer_settings.experts_in_4bit is True
        if not (recipe.quantization == "nf4" or experts or in_4bit):
            return {}
        judged = "4-bit nf4" if recipe.quantization == "nf4" else f"4-bit{' experts' * experts}"
        if "adapter" not in formats:
            exported = f"16-bit merged{named}" if export.get("performed") else None
    adapter = " with the adapter on" * (recipe.lora is not None)
    tail = f"; delivered as {exported}." if exported else "."
    note = (
        f"Judged in memory on {judged} weights{adapter}{tail} "
        "Pass --eval strict to judge the delivered weights."
    )
    return {"judged_precision": judged, "export_precision": exported, "judged_model_note": note}


def _run_mlx(job: flow.Job, plan: dict[str, Any] | None) -> flow.PipelineResult:
    trained = train_mlx(job)
    job.weights = weights.merged_back(job, trained)
    job.is_adapter = job.is_adapter and job.weights is trained
    if job.judges:
        from actuator.adapters.trl.appliance import thinking_setting

        job.training = {**job.training, "enable_thinking": thinking_setting(job.recipe)}
        numerics: Mapping[str, Any] = {"device": "mps", "dtype": "mlx"}
        if plan is None:
            job.judged = flow.Judged(numerics=numerics)
        else:
            base = weights.trained_base(job)
            kw = {"adapter_path" if job.is_adapter else "trained_model": job.weights.path}
            with job.stage("measure_trained", "evaluate (mlx native)") as said:
                docs = mlx.evaluate_pair(base, plan, **kw)
                reward = splits.effective_reward(job.recipe)
                before = heldout_score(plan, reward, docs[0].get("heldout") or {}, integrity=False)
                after = heldout_score(plan, reward, docs[1].get("heldout") or {}, integrity=False)
                said.update(status="measured", detail=f"{before.n} unseen rows scored in mlx_lm")
            d0 = (docs[0].get("numerics") or {}).get("dtype")
            d1 = (docs[1].get("numerics") or {}).get("dtype")
            loaded = {
                "original": f"{base}, as stored ({d0})",
                "trained": f"{Path(job.weights.path).name} ({d1})",
            }
            num = docs[1].get("numerics") or numerics
            job.judged = flow.Judged(
                plan, before, after, numerics=num, loaded=loaded, measured=docs
            )
    return hand_over(job)


def _rows(path: Path | None, kind: str) -> list[dict[str, Any]]:
    if path is None or not path.is_file() or not path.read_text(encoding="utf-8").strip():
        return []
    raw = kind in _RAW_ROWS and path.suffix.lower() in (".jsonl", ".ndjson", ".json")
    found = iter_rows(path) if raw else rows_as_trained(path, kind)[0]
    return [dict(r) for r in found if isinstance(r, Mapping)]


def _training_rows(job: flow.Job) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    dataset = job.recipe.transform.dataset
    kind = job.recipe.transform.kind
    if dataset is None:
        return [], None
    parts = split_parts(dataset)
    if parts is None:
        local = flow.local_dataset_path(dataset)
        if local is not None and local.is_file():
            return _rows(local, kind), None
        found = hub_validated(dataset, prefer=kind).rows
        return [dict(r) for r in found if isinstance(r, Mapping)], None
    train = _rows(parts["train"], kind)
    if kind in EMBED_KINDS:
        cands = (parts[n] for n in ("unseen", "dev") if n in parts and parts[n].is_file())
        kept = next((p for p in cands if p.read_text(encoding="utf-8").strip()), None)
        return train, [dict(r) for r in validate(kept, prefer=kind).rows] if kept else None
    unseen = _rows(parts.get("unseen"), kind) if job.judges else None
    if kind == "cartridge":
        return train, unseen
    return [*train, *_rows(parts.get("dev"), kind), *(unseen or ())], None


def _train_alone(job: flow.Job, name: str, train_fn: Any, **options: Any) -> Any:
    phases = ("measure_original", "train", "measure_trained") if job.judges else ("train",)
    for phase in phases[:-1] or phases:
        flow.emit_progress(job.dir, phase, "started")
    began = time.perf_counter()
    mode = "fast" if job.judges else "none"
    made = train_fn(job.recipe, run_dir=job.dir, eval_mode=mode, verbose=job.verbose, **options)
    for phase in phases:
        flow.emit_progress(job.dir, phase, "done")
    loss = f", loss {made.train_loss:.4g}" if made.train_loss is not None else ""
    detail = f"{made.steps_completed} steps{', eval skipped' if not job.judges else loss}"
    dt = time.perf_counter() - began
    job.stages.append(flow.StageRecord(name.format(made=made), "completed", dt, detail))
    job.training = made.training_summary
    return made


def _run_embedding(job: flow.Job, plan: dict[str, Any] | None) -> flow.PipelineResult:
    from actuator.adapters.embed import run_embed_recipe

    rows, unseen = _training_rows(job)
    unseen = list(plan["rows"]) if plan and plan.get("rows") else unseen
    as_adapter = job.recipe.lora is not None and job.recipe.saved_as == "adapter"
    out = job.dir / (flow.ADAPTER_DIR if as_adapter else flow.SCORED_EXPORT)
    made = _train_alone(
        job,
        "train ({made.kind}/{made.loss_name})",
        run_embed_recipe,
        train_rows=rows,
        eval_rows=unseen,
        output_dir=out,
    )
    job.training = {**job.training, "matryoshka_summary": made.matryoshka_summary}
    job.is_adapter = made.artifact_kind == "peft_adapter"
    fmt = "adapter" if job.is_adapter else "backend-native"
    job.weights = inspect_artifact(made.output_dir, format_name=fmt)
    if job.judges:
        m = {
            "before": made.baseline_metrics,
            "after": made.trained_metrics,
            "matryoshka": made.matryoshka_summary,
        }
        job.judged = flow.Judged(
            {"rows": unseen or []},
            made.baseline_heldout,
            made.trained_heldout,
            numerics={"method": made.kind, "loss": made.loss_name},
            said={"embed_metrics": m},
            answers=False,
            measured=({"metrics": m["before"]}, {**m, "metrics": m["after"]}),
        )
    return hand_over(job)


def _run_specialist(job: flow.Job) -> flow.PipelineResult:
    from actuator.adapters.specialist import run_specialist_recipe

    kind = job.recipe.transform.kind
    rows, unseen = _training_rows(job)
    made = _train_alone(
        job,
        "train ({made.kind})",
        run_specialist_recipe,
        rows=rows,
        heldout_rows=unseen,
        output_dir=job.dir / f"{kind}_bundle",
    )
    bundle = Path(made.bundle_dir)
    digest = made.bundle_manifest_sha256
    identity = {"kind": kind, "bundle_manifest_sha256": digest}
    if job.judges:
        job.judged = flow.Judged(
            {"rows": []},
            made.baseline_heldout,
            made.trained_heldout,
            numerics={"method": kind, "bundle_manifest_sha256": digest},
            said={"decision_metrics": made.eval_report},
            answers=False,
            measured=(identity, {**identity, "eval_report": made.eval_report}),
        )
    heldout = None
    if job.judges and kind != "decision":
        gate, heldout = _own_verdict(job.recipe, made)
    else:
        gate = gate_scores(job)
        if job.judges and job.recipe.eval.strict_gate and not gate.certified:
            gate = replace(gate, status="blocked", blocks_export=True)
    if job.judges:
        job.stages.append(flow.StageRecord("export + ship-gate", gate.status, 0.0, gate.reason))
    scope = job.recipe.transform.acl_scope
    if scope and not (flow.read_json(bundle / "bundle_manifest.json") or {}).get("acl_scope"):
        digest = stamp_bundle_acl(bundle, scope)
    held = gate.blocks_export
    found = None if held else inspect_artifact(bundle, format_name=made.artifact_kind)
    note = (
        f"EXPORT BLOCKED (--strict-gate): {gate.reason} The bundle is in {bundle.name}/."
        if held
        else f"saved {made.artifact_kind} at {found.path}; bundle_manifest_sha256 {digest}."
    )
    export = {
        "artifact_kind": made.artifact_kind,
        "bundle_manifest_sha256": digest,
        "certified": gate.certified,
        "blocked": held,
        "performed": not held,
        "formats": [] if held else [made.artifact_kind],
        **(found.as_dict() if found else {}),
        "note": note,
    }
    files = (bundle / "bundle_manifest.json", bundle / "eval_report.json")
    comp = {"artifact_kind": made.artifact_kind, **identity}
    ev = evidence_bundles([(f"the {kind} specialist bundle manifest", job.dir, files, comp)])
    sec = {"bundle_manifest_sha256": digest, "acl_scope": scope}
    return seal_training(job, gate, export, heldout=heldout, evidence=ev, sections=sec)


def _own_verdict(recipe: ApplianceRecipe, made: Any) -> tuple[GateVerdict, dict[str, Any]]:
    said = dict(made.ship_gate_summary)
    report = made.eval_report
    limit = 0.0
    if made.kind == "router":
        fold = report.get("report_fold") or {}
        limit = float(report.get("max_quality_drop") or 0.02)
        metric = "router_quality_cost"
        before = (fold.get("fallback") or {}).get("quality") or 0.0
        after = (fold.get("router") or {}).get("quality") or 0.0
    elif made.kind == "cartridge":
        u = "nll" if said.get("base_nll") is not None else "kl"
        is_nll = said.get("metric") == "length_normalized_nll"
        metric = "cartridge_length_normalized_nll" if is_nll else "cartridge_top_k_kl"
        before = said.get(f"base_{u}")
        after = said.get(f"cartridge_{u}")
    else:
        metric = "reward_head_metrics"
        before = 0.5
        after = said.get("pairwise_accuracy")
        if after is None:
            after = said.get("auroc")
    verdict = said["verdict"]
    reason = said["reason"]
    checks = []
    if all(isinstance(v, (int, float)) and math.isfinite(v) for v in (before, after)):
        ruled = {"improved": "held", "regressed": "regressed"}.get(verdict, "indeterminate")
        scores = {"reference": before, "final": after, "delta": after - before}
        chk = gate_check(f"{made.kind}_report_fold", ruled, reason, **scores)
        checks = [replace(chk, improved=verdict == "improved", statistics=said)]
    gate_kw = {
        "certified": said["certified"],
        "blocks_export": said["blocks_export"],
        "checks": checks,
        "tolerance": limit,
        "strict_gate": recipe.eval.strict_gate,
    }
    gate = gate_verdict(said["status"], verdict, reason, **gate_kw)
    keys = (("n", "n_items"), ("better", "improved_count"), ("worse", "regressed_count"))
    counts = {k: said[src] for k, src in (*keys, ("ties", "ties_count")) if src in said}
    ho = {"metric": metric, "verdict": verdict, "reason": reason, **counts}
    return gate, {**ho, f"{made.kind}_metrics": report}


def gate_scores(job: flow.Job) -> GateVerdict:
    strict = job.recipe.eval.strict_gate
    judged = job.judged
    if judged is None:
        why = "Evaluation skipped (eval_mode=none)."
        return gate_verdict("not_applicable", "not_evaluated", why, strict_gate=strict)
    before = {**judged.before_scores, HELDOUT: judged.before}
    after = {**judged.after_scores, HELDOUT: judged.after}
    counted = judged.before is not None and judged.after is not None and judged.before.n > 0
    asked = [e.probe for e in job.recipe.eval.checks if e.probe not in (REFUSALS, HELDOUT)]
    names = [*([HELDOUT] if counted else []), *(n for n in asked if n in before and n in after)]
    return ship_gate({name: (before[name], after[name]) for name in names}, strict_gate=strict)


def hand_over(job: flow.Job) -> flow.PipelineResult:
    with job.stage("export", "export + ship-gate") as said:
        gate, export = weights.deliver(job, gate_scores(job))
        said.update(status=gate.status, detail=gate.reason)
    return seal_training(job, gate, export)


def seal_training(
    job: flow.Job,
    gate: GateVerdict,
    export: Mapping[str, Any],
    *,
    heldout: Mapping[str, Any] | None = None,
    evidence: Sequence[EvidenceBundle] = (),
    sections: Mapping[str, Any] | None = None,
    **facts: Any,
) -> flow.PipelineResult:
    recipe = job.recipe
    judged = job.judged
    parts = split_parts(recipe.transform.dataset) if recipe.transform.dataset else None
    outcomes: list[Any] = []
    mode = "none"
    if judged is not None:
        append_decision_tsv(job.dir / "decision.tsv", gate, run_id=recipe.run.id or job.dir.name)
        mode = "fast" if judged.reference is None else "strict"
        if judged.reference is None:
            m0, m1 = judged.measured
            for name, scores, ho, more in (
                (flow.BASELINE_MEASUREMENTS, judged.before_scores, judged.before, m0),
                (flow.FINAL_MEASUREMENTS, judged.after_scores, judged.after, m1),
            ):
                doc: dict[str, Any] = {"eval_mode": "fast", "numerics": judged.numerics, **more}
                if scores:
                    doc["scores"] = {p: s.as_dict() for p, s in scores.items()}
                if ho is not None:
                    ans = {"answers": ho.answers, "answers_eos": ho.answers_eos}
                    doc["heldout"] = {
                        "metric": ho.metric,
                        "values": ho.values,
                        **(ans if judged.answers else {}),
                    }
                flow.write_json(job.dir / name, doc)
        if heldout is None:
            check = next((c for c in gate.checks if c.probe == HELDOUT), None)
            if check is not None and judged.plan is not None:
                rows = judged.plan["rows"]
                b = judged.before
                a = judged.after
                shown = heldout_check.examples(rows, b, a) if judged.answers else ()
                block = heldout_check.block(
                    b, a, verdict=check.verdict, shown=shown, rows=rows, alpha=gate.alpha
                )
                if judged.answers:
                    heldout_check.save_heldout_traces(job.dir, judged.plan, b, a)
                if judged.loaded:
                    block["scored"] = dict(judged.loaded)
                heldout = {**block, **judged.said}
        asked = {e.probe: e.setpoint for e in recipe.eval.checks}
        for c in gate.checks:
            g = asked.get(c.probe)
            if c.probe == HELDOUT:
                decl = g.text if g else "no-regression"
                outcomes.append(heldout_outcome(declared=decl, kind="no_regression", check=c))
            elif g:
                b_s = judged.before_scores[c.probe]
                a_s = judged.after_scores[c.probe]
                outcomes.append(
                    outcome_for(
                        probe=c.probe,
                        declared=g.text,
                        kind=g.kind,
                        reference=b_s,
                        final=a_s,
                        target=None,
                        tolerance=g.alpha,
                    )
                )
        facts["packs"] = {name: pack.as_dict() for name, pack in judged.packs.items()}
        facts["refusals"] = measure._refusals_block(judged.before_scores, judged.after_scores)
        facts["kl"] = judged.kl
        evidence = [*_evidence(job, gate, heldout, parts), *evidence]
        judge = splits.comparing_judge(recipe)
        if judge and heldout and heldout.get("examples"):
            pair = evaluate_pairwise(heldout["examples"], judge, criteria=recipe.eval.criteria)
            facts["judge"] = pair.as_dict()
        if judged.answers:
            facts["bits_per_byte"] = heldout_check.bits_per_byte(judged.before, judged.after)
            if recipe.eval.integrity_audit:
                from actuator.runtime.launch import COMPLETIONS_FILE

                facts["integrity_audit"] = audit_run_answers(
                    judged.after, job.dir / COMPLETIONS_FILE
                )
    split = (flow.read_json(parts["train"].parent / "split.json") if parts else None) or {}
    raw_data = {"split_advisory": job.advisory, **{k: split.get(k) for k in _SPLIT_FACTS}}
    data_facts = {
        k: v for k, v in raw_data.items() if v or (v is not None and k not in _SHOWN_IF_SET)
    }
    if isinstance(split.get("unseen"), list):
        data_facts["held_back"] = len(split["unseen"])
    art = Path(export["path"]) if export.get("performed") and export.get("path") else None
    pf = flow.read_json(job.dir / splits.PRE_FLIGHT_FILE) if splits.has_pre_flight(recipe) else None
    return seal_receipt(
        job.dir,
        gate=gate,
        stages=job.stages,
        artifact=art,
        sections={"eval_mode": mode, **(sections or {})},
        verbose=job.verbose,
        recipe=recipe,
        config=schema.recipe_config_dict(recipe),
        outcomes=outcomes,
        evidence=evidence,
        export=export,
        training=job.training,
        control_summary=job.control,
        data=data_facts or None,
        pre_flight=pf,
        heldout=heldout,
        **facts,
    )


def _evidence(
    job: flow.Job,
    gate: GateVerdict,
    heldout: Mapping[str, Any] | None,
    parts: Mapping[str, Path] | None,
) -> list[EvidenceBundle]:
    judged = job.judged
    numerics = dict(judged.numerics)
    ref = judged.reference
    if ref is not None:
        orig_files = [job.root / f"reference-{ref.key}.json"]
        orig = (job.root, orig_files, {"key": ref.key, "cached": ref.cached})
    else:
        orig_files = [job.dir / flow.BASELINE_MEASUREMENTS]
        orig = (job.dir, orig_files, {"eval_mode": "fast", "numerics": numerics})
    compared = {
        "status": gate.status,
        "verdict": gate.verdict,
        "checks": [c.as_dict() for c in gate.checks],
        "final": {n: s.as_dict() for n, s in judged.after_scores.items()},
        "numerics": numerics,
        **({"heldout": dict(heldout)} if heldout is not None else {}),
        **judged.compared,
    }
    finals = [job.dir / "final-completions.json", job.dir / flow.FINAL_MEASUREMENTS]
    claims: list[tuple[str, Path, Sequence[Path], Mapping[str, Any]]] = [
        ("the untouched model's measurement", *orig),
        ("the ship-gate verdict", job.dir, finals, compared),
    ]
    if parts:
        files = [parts["train"].parent / "split.json", *parts.values()]
        if all(p.resolve().is_relative_to(job.dir.resolve()) for p in files):
            claims.append(
                ("the data split the run trained on and was judged on", job.dir, files, {})
            )
    return evidence_bundles(claims)


def _writes_the_record(recipe: ApplianceRecipe) -> bool:
    from actuator.adapters.trl.appliance import launch_engine, launched_processes, rank0_loading

    if int(os.environ.get("WORLD_SIZE", "1")) == 1:
        return True
    _, rank = launched_processes(recipe)
    sharded = launch_engine() in ("FSDP1", "FSDP2")
    kind = recipe.transform.kind
    compares = kind in ("dpo", "kto") or (kind == "grpo" and recipe.effective_grpo_beta() > 0.0)
    if sharded and kind == "distill":
        msg = "`transform.kind: distill` cannot share the model between GPUs (FSDP)."
        raise flow.FlowError(f"{msg} Nothing was trained.")
    if compares and recipe.lora is None and rank0_loading():
        msg = f"Full-weight `{kind}` cannot load its reference model under FSDP. Use LoRA."
        raise flow.FlowError(f"{msg} Nothing was trained.")
    if sharded and recipe.probe_scores is not None:
        msg = "`probe_scores` can hang when GPUs share the model (FSDP). Remove it."
        raise flow.FlowError(f"{msg} Nothing was trained.")
    return rank == 0


def _train_and_save(job: flow.Job) -> None:
    try:
        if job.recipe.trainer_settings.engine == "mlx":
            found = train_mlx(job)
            staged = None if job.is_adapter else found
            merge = None
        else:
            staged, merge = _train_trl(job)
    except BaseException:
        if job.dir is not None:
            weights.discard_scored(job.dir)
        raise
    if job.dir is None:
        return
    if job.verbose:
        print("\n".join(f"{s.name}: {s.detail}" for s in job.stages))
    doc = {
        "training": job.training,
        "staged": staged and staged.as_dict(),
        "merge": merge,
        "control_summary": job.control,
        "stages": [s.as_dict() for s in job.stages],
    }
    flow.write_json(job.dir / flow.TRAINED_FILE, doc)


def train_mlx(job: flow.Job) -> Any:
    with job.stage("train", "train (mlx)") as said:
        path, training = mlx.train_to_artifact(job.recipe, job.dir)
        said["detail"] = f"{training.get('steps')} steps"
    job.training = {**training, "mlx_notes": mlx.mlx_key_notes(job.recipe)}
    job.is_adapter = mlx.is_peft_adapter_dir(path)
    return inspect_artifact(path, format_name="adapter" if job.is_adapter else "backend-native")


def _train_trl(job: flow.Job) -> tuple[Any, dict[str, Any] | None]:
    from actuator.adapters.trl import appliance

    appliance.quiet_backend_logging()
    with job.stage("train") as said:
        trainer, tokenizer = appliance.build_trainer(job.recipe, run_dir=job.dir)
        try:
            appliance.run_training(job, trainer, tokenizer)
        except BaseException:
            appliance.discard_scratch(trainer)
            raise
        ctrl = "ml-native control" if job.control else "control omitted"
        said.update(name=f"train ({ctrl})", detail=f"{job.training.get('steps')} steps")
    try:
        with job.stage("save") as said:
            staged, merge = _save_trained(job, trainer, tokenizer)
            if staged or merge:
                said.update(
                    name="scored export (merge, write)" if staged else "adapter for merge",
                    status="written",
                    detail=flow.SCORED_EXPORT if staged else flow.ADAPTER_DIR,
                )
    finally:
        appliance.discard_scratch(trainer)
    return staged, merge


def score_probes_midway(job: flow.Job, trainer: Any, tokenizer: Any) -> None:
    from actuator.adapters.trl.appliance import probe_score_callback

    asked = job.recipe.probe_scores
    packs = measure.probe_packs(job.recipe)
    items = asked.items or {
        e.probe: range(len(packs[e.probe].prompts))
        for e in job.recipe.eval.checks
        if e.probe in packs
    }
    if items:
        path = None if job.dir is None else job.dir / flow.PROBE_SCORES_FILE
        prof = job.recipe.eval if job.recipe.eval.whole else None
        trainer.add_callback(
            probe_score_callback(
                trainer, tokenizer, packs, items, every=asked.every, path=path, profile=prof
            )
        )


def _save_trained(job: flow.Job, trainer: Any, tokenizer: Any) -> tuple[Any, dict[str, Any] | None]:
    from actuator.adapters.trl import appliance, methods

    recipe = job.recipe
    writes = job.dir is not None
    if trainer.is_fsdp_enabled and recipe.lora is not None:
        appliance.gather_adapter(trainer, writer=writes)
        if not writes:
            return None, None
        target = job.dir / flow.ADAPTER_DIR
        target.mkdir(parents=True)
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copy2(appliance.saved_dir(trainer) / name, target / name)
        tokenizer.save_pretrained(target)
        return None, methods.trained_config(trainer.model)
    if trainer.is_fsdp_enabled:
        model = appliance.gather_sharded(trainer, recipe, writer=writes)
    elif writes:
        model = trainer.accelerator.unwrap_model(trainer.model, keep_fp32_wrapper=False)
    else:
        return None, None
    if not writes:
        return None, None
    if recipe.lora is not None:
        weights.save_model_and_tokenizer((model, tokenizer), job.dir / flow.ADAPTER_DIR)
        in_4bit = recipe.quantization is not None or getattr(model, "is_loaded_in_4bit", False)
        keep = (
            recipe.eval.mode == "none"
            and recipe.saved_as == "adapter"
            and recipe.transform.merge_back is None
        )
        if in_4bit or keep:
            return None, methods.trained_config(model)
        if getattr(trainer, "optimizer", None) is not None:
            trainer.optimizer.state.clear()
        model = methods.merge_lora(model)
    model = appliance.as_stored(model, recipe)
    methods.drop_page_cache(recipe.model, recipe.model_args)
    out = job.dir / flow.SCORED_EXPORT
    return export_backend_native(
        (model, tokenizer), out, exporter=weights.save_model_and_tokenizer, hashed=False
    ), None


def _finish(job: flow.Job) -> flow.PipelineResult:
    recipe = job.recipe
    trained = flow.read_json(job.dir / flow.TRAINED_FILE)
    if trained is None:
        raise ActuatorDefect(f"training stage ended without readable {job.dir / flow.TRAINED_FILE}")
    job.stages = [*measure._PREPARED, *(flow.StageRecord(**s) for s in trained["stages"])]
    measure._PREPARED.clear()
    job.training = trained["training"]
    job.control = trained["control_summary"]
    adapter = job.dir / flow.ADAPTER_DIR
    delivered = recipe.saved_as in ("lora-gguf", *(() if job.judges else ("adapter",)))
    job.is_adapter = delivered and recipe.transform.merge_back is None and adapter.is_dir()
    try:
        if job.judges or not job.is_adapter:
            job.weights = _full_weights(job, trained["staged"], trained["merge"])
        else:
            weights.discard_scored(job.dir)
        if job.judges:
            _score_saved(job)
        if job.is_adapter:
            job.scored = job.weights
            job.weights = inspect_artifact(adapter, format_name="adapter")
        return hand_over(job)
    except BaseException:
        weights.discard_scored(job.dir)
        raise


def _full_weights(
    job: flow.Job, staged: Mapping[str, Any] | None, merge: Mapping[str, Any] | None
) -> Any:
    from actuator.adapters.trl.appliance import synced_to_vllm, template_source

    recipe = job.recipe
    if staged is None:
        merge_spec = {
            "kind": recipe.transform.kind,
            "vllm": synced_to_vllm(recipe),
            "adapter": str(job.dir / flow.ADAPTER_DIR),
            "trained": merge,
            "export": str(job.dir / flow.SCORED_EXPORT),
        }
        spec = {
            "model": recipe.model,
            "tokenizer": recipe.tokenizer,
            "dtype": recipe.trainer_settings.dtype,
            "model_args": dict(recipe.model_args),
            "chat_template": template_source(recipe),
            "merge": merge_spec,
        }
        with job.stage("save", f"merge + {'scored ' * job.judges}export") as said:
            got = measure.run_measurement(spec, "the trained adapter", doing="Merging", log=job.log)
            staged = got["staged"]
            said.update(status="written", detail=flow.SCORED_EXPORT)
    found = weights.merged_back(job, ExportArtifact(**{**staged, "files": tuple(staged["files"])}))
    if found.digest is None and not job.judges:
        return replace(found, digest=inspect_artifact(found.path).digest)
    return found


def _score_saved(job: flow.Job) -> None:
    recipe = job.recipe
    staged = job.weights
    packs = measure.probe_packs(recipe)
    scorers = measure.scorers_for(recipe, packs)
    before = measure.original_scores(recipe, packs, scorers, job.root, log=job.log)
    numerics = measure._scoring_numerics(recipe, before)
    asks: dict[str, Any] = {} if before.batch is None else {"batch": before.batch}
    harmless = [name for name, pack in packs.items() if pack.harmless]
    if harmless:
        asks["kl"] = {"against": recipe.model, "packs": harmless}
    if staged.digest is None:
        asks["digest"] = True
    with job.stage("measure_trained", "final measurement") as said:
        m = str(staged.path)
        after = measure.measure(
            recipe, scorers, "the trained model", model=m, numerics=numerics, log=job.log, **asks
        )
        said.update(status="measured", detail="exact exported weights scored in a fresh process")
    if staged.digest is None:
        job.weights = replace(staged, digest=after["digest"])
    flow.write_json(job.dir / "final-completions.json", after["completions"])
    kl = after.get("kl")
    kept = {"heldout": after["heldout"], "lm_eval": after["lm_eval"], **({"kl": kl} if kl else {})}
    if any(kept.values()):
        flow.write_json(job.dir / flow.FINAL_MEASUREMENTS, kept)
    scores, heldout = measure._scored(splits.effective_reward(recipe), packs, scorers, after)
    docs = (("original", before.measured), ("trained", after))
    scorer = {who: (doc.get("heldout") or {}).get("scorer") for who, doc in docs}
    compared: dict[str, Any] = {"placement": {who: doc.get("placement") for who, doc in docs}}
    if any(scorer.values()):
        compared["scorer"] = scorer
    device, dtype = numerics
    loaded = {
        "original": f"{recipe.model}, loaded on its own ({dtype})",
        "trained": f"{Path(staged.path).name}, the exported weights, loaded on its own ({dtype})",
    }
    num = {"device": device, "dtype": dtype, "batch_size": after["batch"]}
    job.judged = flow.Judged(
        scorers["heldout"],
        before.heldout,
        heldout,
        before.scores,
        scores,
        packs,
        kl and {**kl, "against": before.measured["model"]},
        num,
        loaded,
        reference=before,
        compared=compared,
    )


def _judge_as_gguf(job: flow.Job, result: flow.PipelineResult) -> None:
    from actuator.eval.quantized import judge_lora_gguf

    made = sorted((job.dir / "export-lora-gguf").glob("*.gguf"))
    dirs = (job.dir / flow.EXPORT_ADAPTER_DIR, job.dir / flow.ADAPTER_DIR)
    manifest = next(filter(None, map(read_gguf_base_manifest, dirs)), None)
    local = Path(job.recipe.model).expanduser()
    cands = [
        *(manifest.base_gguf_paths[:1] if manifest else ()),
        local,
        *([local / job.recipe.gguf_file] if job.recipe.gguf_file else ()),
    ]
    base = next((Path(p) for p in cands if Path(p).is_file()), None)
    if base is None or not made:
        return
    examples = (result.receipt.get("heldout") or {}).get("examples") or ()
    prompts = [str(ex["prompt"]) for ex in examples if ex.get("prompt")] or None
    verdict = judge_lora_gguf(base, made[0], prompts=prompts, output_dir=job.dir / "eval-lora-gguf")
    result.receipt.update(eval_mode="strict", quantized_lora_verdict=verdict)
    write_receipt(job.dir, result.receipt)
