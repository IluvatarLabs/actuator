"""Fast-mode, no-eval, and MLX single-recipe execution plus shared evidence/receipt helpers."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from actuator.audit.evidence import EvidenceBundle, bundle_for
from actuator.audit.receipt import (
    build_receipt,
    heldout_outcome,
    outcome_for,
    render_receipt,
    write_receipt,
)
from actuator.audit.shipgate import GateVerdict, ship_gate
from actuator.data.rows import split_parts
from actuator.errors import ActuatorRefusal
from actuator.eval import heldout as heldout_check
from actuator.eval.spec import HELDOUT, REFUSALS, is_pack
from actuator.probes import load_pack
from actuator.probes.pack import PackScore
from actuator.recipes.pipeline.eval_prep import (
    PRE_FLIGHT_FILE,
    _bind_original_sources,
    _effective_reward,
    _framed_heldout_plan,
    _refusals_block,
    download_phase,
)
from actuator.recipes.pipeline.export_ops import (
    _maybe_export_recipe_gguf,
    _merge_back,
    _mlx_heldout_score,
    _promote_mlx_artifact,
)
from actuator.recipes.pipeline.single_specialists import (
    _run_embed_no_eval,
    _run_fast_embed,
    _run_fast_specialist,
    _run_specialist_no_eval,
)
from actuator.recipes.pipeline.types import (
    _ADVISED,
    BASELINE_MEASUREMENTS,
    EXIT_BLOCKED,
    EXIT_OK,
    FINAL_MEASUREMENTS,
    PipelineResult,
    StageRecord,
    _combine_model_and_revision,
    _engine,
    _phase,
)
from actuator.recipes.schema import MANAGED_ENV_PREFIXES, ApplianceRecipe, recipe_config_dict


def _refuse_recipe_deps(recipe: ApplianceRecipe) -> None:
    if recipe.transform.kind in ("embed", "rerank"):
        from actuator.adapters.embed import refuse_unavailable_embed

        refuse_unavailable_embed(recipe)
    elif recipe.transform.kind in ("decision", "router", "cartridge", "reward_head"):
        from actuator.adapters.specialist import refuse_unavailable_specialist

        refuse_unavailable_specialist(recipe)
    elif recipe.transform.backend == "trl" and _engine(recipe) != "mlx":
        from actuator.adapters.trl.appliance import refuse_unavailable

        refuse_unavailable(recipe)


def _pre_flight_record(recipe: ApplianceRecipe, run_dir: Path) -> dict[str, Any] | None:
    sec = recipe.pre_flight
    if sec is None or (not sec.check_env and sec.filter_pass_rate is None):
        return None
    try:
        rec = json.loads((Path(run_dir) / PRE_FLIGHT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) else None


def _data_block(recipe: ApplianceRecipe, *, advisory: str | None = None) -> dict[str, Any] | None:
    block: dict[str, Any] = {"split_advisory": advisory} if advisory else {}
    if recipe.transform.dataset:
        parts = split_parts(recipe.transform.dataset)
        if parts is not None:
            try:
                rec = json.loads((parts["train"].parent / "split.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                rec = None
            if isinstance(rec, dict):
                for k, fn in (("system_prompt", str), ("copies_set_aside", int)):
                    if rec.get(k):
                        block[k] = fn(rec[k])
                if rec.get("unused_columns") is not None:
                    block["unused_columns"] = [str(n) for n in rec["unused_columns"]]
                if "revision_verified" in rec:
                    block["revision_verified"] = bool(rec["revision_verified"])
                if rec.get("mix") is not None:
                    block["mix"] = rec["mix"]
                if isinstance(rec.get("unseen"), list):
                    block["held_back"] = len(rec["unseen"])
    return block or None


def _split_artifacts(run_dir: Path, dataset: str | None) -> list[Path]:
    if not dataset:
        return []
    parts = split_parts(dataset)
    if parts is None:
        return []
    files = [parts["train"].parent / "split.json", *parts.values()]
    root = run_dir.resolve()
    return files if all(p.resolve().is_relative_to(root) for p in files) else []


def _collect_outcomes(
    recipe: ApplianceRecipe,
    checks: Mapping[str, Any],
    b_sc: Mapping[str, PackScore],
    t_sc: Mapping[str, PackScore],
) -> list[Any]:
    outcomes = (
        [
            heldout_outcome(
                declared=next(
                    (e.setpoint.text for e in recipe.preserve if e.probe == HELDOUT),
                    "no-regression",
                ),
                kind="no_regression",
                check=checks[HELDOUT],
            )
        ]
        if HELDOUT in checks
        else []
    )
    for e in recipe.preserve:
        if e.probe not in (REFUSALS, HELDOUT) and e.probe in b_sc and e.probe in t_sc:
            outcomes.append(
                outcome_for(
                    probe=e.probe,
                    declared=e.setpoint.text,
                    kind=e.setpoint.kind,
                    reference=b_sc[e.probe],
                    final=t_sc[e.probe],
                    target=None,
                    tolerance=e.setpoint.alpha,
                    regulated=False,
                )
            )
    return outcomes


def _fast_evidence(
    run_dir: Path,
    *,
    gate: GateVerdict,
    numerics: Mapping[str, Any],
    heldout: Mapping[str, Any] | None = None,
    final_scores: Mapping[str, PackScore] | None = None,
    dataset: str | None = None,
) -> list[EvidenceBundle]:
    bundles: list[EvidenceBundle] = []
    bf = run_dir / BASELINE_MEASUREMENTS
    if bf.is_file():
        bundles.append(
            bundle_for(
                "the untouched model's measurement",
                root=run_dir,
                artifacts=[bf],
                comparison={"eval_mode": "fast", "numerics": dict(numerics)},
            )
        )
    ga = [
        p for p in (run_dir / FINAL_MEASUREMENTS, run_dir / "final-completions.json") if p.is_file()
    ]
    if ga:
        bundles.append(
            bundle_for(
                "the ship-gate verdict",
                root=run_dir,
                artifacts=ga,
                comparison={
                    "status": gate.status,
                    "verdict": gate.verdict,
                    "checks": [c.as_dict() for c in gate.checks],
                    "final": {n: s.as_dict() for n, s in (final_scores or {}).items()},
                    "numerics": dict(numerics),
                    **({"heldout": dict(heldout)} if heldout is not None else {}),
                },
            )
        )
    sf = _split_artifacts(run_dir, dataset)
    if sf:
        bundles.append(
            bundle_for(
                "the data split the run trained on and was judged on",
                root=run_dir,
                artifacts=sf,
                comparison={},
            )
        )
    return bundles


def _run_no_eval_pipeline(
    recipe: ApplianceRecipe, *, run_dir: Path, verbose: bool
) -> PipelineResult:
    if recipe.transform.kind in ("embed", "rerank"):
        return _run_embed_no_eval(recipe, run_dir=run_dir, verbose=verbose)
    if recipe.transform.kind in ("decision", "router", "cartridge", "reward_head"):
        return _run_specialist_no_eval(recipe, run_dir=run_dir, verbose=verbose)
    stages: list[StageRecord] = []
    download_phase(recipe, run_dir)
    t0 = time.perf_counter()
    _phase(run_dir, "train", "started")
    if _engine(recipe) == "mlx":
        from actuator.actuators.export import inspect_artifact
        from actuator.adapters.mlx import is_peft_adapter_dir, mlx_key_notes, train_to_artifact

        art_p, training = train_to_artifact(recipe, run_dir)
        is_peft = is_peft_adapter_dir(art_p)
        staged = inspect_artifact(art_p, format_name="adapter" if is_peft else "backend-native")
        _phase(run_dir, "train", "done")
        stages.append(
            StageRecord("train (mlx)", "completed", time.perf_counter() - t0, "eval skipped")
        )
        if recipe.transform.merge_back is not None and not (
            training.get("merge_back_applied") or isinstance(training.get("merge_back"), Mapping)
        ):
            mb0 = time.perf_counter()
            _phase(run_dir, "save", "started")
            staged = _merge_back(
                recipe,
                staged,
                run_dir,
                base_model=_combine_model_and_revision(
                    training.get("base_model") or recipe.model, training.get("base_model_revision")
                ),
            )
            is_peft = False
            _phase(run_dir, "save", "done")
            stages.append(
                StageRecord("merge back", "merged", time.perf_counter() - mb0, staged.exporter)
            )
        gate = GateVerdict(
            status="not_applicable",
            certified=False,
            blocks_export=False,
            reason="Evaluation skipped (eval_mode=none).",
            checks=(),
            tolerance=0.0,
            strict_gate=recipe.strict_gate,
            verdict="not_evaluated",
        )
        export = _promote_mlx_artifact(
            recipe, gate, run_dir, staged, is_peft=is_peft, training=training
        )
        training = {**training, "mlx_notes": mlx_key_notes(recipe)}
        ctrl_sum = None
    else:
        from actuator.adapters.trl.appliance import quiet_backend_logging, run_single_process

        quiet_backend_logging()
        recipe = _bind_original_sources(recipe)
        out = run_single_process(
            recipe,
            run_dir=run_dir,
            eval_mode="none",
            export_mode=recipe.export_mode,
            strict_gate=recipe.strict_gate,
            canary=False,
            judge=None,
            heldout_plan=None,
            packs={},
            verbose=verbose,
        )
        _phase(run_dir, "train", "done")
        stages.extend(out["stages"])
        gate = out["gate"]
        training = out["training"]
        ctrl_sum = out.get("control_summary")
        export = _maybe_export_recipe_gguf(recipe, gate, run_dir, dict(out["export"]))
    doc = build_receipt(
        recipe=recipe,
        config=recipe_config_dict(recipe),
        outcomes=(),
        gate=gate,
        stages=[s.as_dict() for s in stages],
        evidence=(),
        export=export,
        training=training,
        data=_data_block(recipe),
        pre_flight=_pre_flight_record(recipe, run_dir),
        control_summary=ctrl_sum,
    )
    doc["eval_mode"] = "none"
    rpath = write_receipt(run_dir, doc)
    if verbose:
        for ln in render_receipt(doc, verbose=True):
            print(ln)
    return PipelineResult(
        run_dir=run_dir,
        verdict="not_evaluated",
        receipt_path=rpath,
        artifact_path=Path(export["path"])
        if (export.get("performed") and export.get("path"))
        else None,
        exit_code=EXIT_OK,
        receipt=doc,
    )


def _run_fast_mlx(
    recipe: ApplianceRecipe,
    *,
    run_dir: Path,
    heldout_plan: dict[str, Any] | None,
    split_advisory: str | None,
    verbose: bool,
) -> PipelineResult:
    from actuator.actuators.export import inspect_artifact
    from actuator.adapters.mlx import (
        evaluate_pair,
        is_peft_adapter_dir,
        is_prequantized_mlx_base,
        mlx_key_notes,
        train_to_artifact,
    )
    from actuator.adapters.trl.appliance import (
        _run_trajectory_integrity_audit,
        heldout_bits_per_byte,
        thinking_setting,
    )

    if recipe.export_mode == "lora-gguf" and is_prequantized_mlx_base(recipe.model, read_hub=True):
        raise ActuatorRefusal(
            (
                f"model: {recipe.model} is a pre-quantized MLX checkpoint, so "
                "export_mode='lora-gguf' cannot emit a portable GGUF LoRA adapter directly. "
                "Use export_mode='merged'. Nothing was trained."
            ),
            code="compat_conflict",
            facts={"model": recipe.model, "export_mode": "lora-gguf", "prequantized_mlx": True},
        )
    stages: list[StageRecord] = []
    t0 = time.perf_counter()
    _phase(run_dir, "train", "started")
    art_p, training = train_to_artifact(recipe, run_dir)
    is_peft = is_peft_adapter_dir(art_p)
    staged = inspect_artifact(art_p, format_name="adapter" if is_peft else "backend-native")
    _phase(run_dir, "train", "done")
    stages.append(
        StageRecord("train (mlx)", "completed", time.perf_counter() - t0, str(staged.path))
    )
    training = {
        **training,
        "mlx_notes": mlx_key_notes(recipe),
        "enable_thinking": thinking_setting(recipe),
    }
    eval_base = (
        _combine_model_and_revision(
            training.get("base_model") or recipe.model, training.get("base_model_revision")
        )
        or recipe.model
    )
    if recipe.transform.merge_back is not None and not (
        training.get("merge_back_applied") or isinstance(training.get("merge_back"), Mapping)
    ):
        mb0 = time.perf_counter()
        _phase(run_dir, "save", "started")
        staged = _merge_back(recipe, staged, run_dir, base_model=eval_base)
        is_peft = False
        _phase(run_dir, "save", "done")
        stages.append(
            StageRecord("merge back", "merged", time.perf_counter() - mb0, staged.exporter)
        )
    b_ho = t_ho = base_raw = tr_raw = None
    pairs: dict[str, tuple[Any, Any]] = {}
    numerics: dict[str, Any] = {"device": "mps", "dtype": "mlx"}
    if heldout_plan is not None:
        et0 = time.perf_counter()
        _phase(run_dir, "measure_trained", "started")
        base_raw, tr_raw = (
            evaluate_pair(eval_base, heldout_plan, adapter_path=staged.path)
            if is_peft
            else evaluate_pair(eval_base, heldout_plan, trained_model=staged.path)
        )
        _phase(run_dir, "measure_trained", "done")
        rew = _effective_reward(recipe)
        b_ho = _mlx_heldout_score(rew, heldout_plan, base_raw)
        t_ho = _mlx_heldout_score(rew, heldout_plan, tr_raw)
        pairs[HELDOUT], numerics = (b_ho, t_ho), dict(tr_raw.get("numerics") or numerics)
        stages.append(
            StageRecord(
                "evaluate (mlx native)",
                "measured",
                time.perf_counter() - et0,
                f"{b_ho.n} unseen rows scored natively in mlx_lm",
            )
        )
        (run_dir / BASELINE_MEASUREMENTS).write_text(
            json.dumps(base_raw, indent=1), encoding="utf-8"
        )
        (run_dir / FINAL_MEASUREMENTS).write_text(json.dumps(tr_raw, indent=1), encoding="utf-8")
    gate = ship_gate(
        pairs,
        strict_gate=recipe.strict_gate,
        decision_log_path=run_dir / "decision.tsv",
        run_id=str(getattr(getattr(recipe, "run", None), "id", "") or run_dir.name),
    )
    checks = {c.probe: c for c in gate.checks}
    hb = (
        None
        if (b_ho is None or t_ho is None or heldout_plan is None)
        else heldout_check.block(
            b_ho,
            t_ho,
            verdict=checks[HELDOUT].verdict,
            shown=heldout_check.examples(heldout_plan["rows"], b_ho, t_ho),
            rows=heldout_plan["rows"],
            alpha=gate.alpha,
        )
    )
    if hb is not None:
        heldout_check.save_heldout_traces(run_dir, heldout_plan, b_ho, t_ho)
    _phase(run_dir, "export", "started")
    export = _promote_mlx_artifact(
        recipe, gate, run_dir, staged, is_peft=is_peft, training=training
    )
    if export.get("scored_artifact_matches_delivery") is False and gate.certified:
        gate = replace(
            gate,
            status="indeterminate" if gate.status == "certified" else gate.status,
            certified=False,
            reason=(
                f"{gate.reason} Delivered GGUF LoRA bytes were not directly evaluated; MLX "
                f"evaluation measured {export.get('scored_artifact')}."
            ),
        )
    _phase(run_dir, "export", "done")
    stages.append(StageRecord("export + ship-gate", gate.status, 0.0, gate.reason))
    if hb is not None and base_raw is not None and tr_raw is not None:
        fs = str(export.get("scored_artifact") or export.get("path") or staged.path)
        hb["scored_artifact"], hb["scored_artifact_sha256"] = fs, staged.digest
        hb["scored"] = {
            "original": f"{eval_base}, as stored ({(base_raw.get('numerics') or {}).get('dtype')})",
            "trained": (
                f"{Path(fs).name}, the "
                f"{'exported PEFT LoRA adapter' if is_peft else ('adapter fused' if recipe.lora is not None else 'trained model')}"
                f" ({(tr_raw.get('numerics') or {}).get('dtype')})"
            ),
            "artifact": fs,
            "sha256": staged.digest,
        }
    judge_block = None
    if recipe.judge and hb and hb.get("examples"):
        from actuator.eval.judge_llm import evaluate_pairwise

        judge_block = evaluate_pairwise(hb["examples"], recipe.judge).as_dict()
    outcomes = (
        [
            heldout_outcome(
                declared=next(
                    (e.setpoint.text for e in recipe.preserve if e.probe == HELDOUT),
                    "no-regression",
                ),
                kind="no_regression",
                check=checks[HELDOUT],
            )
        ]
        if HELDOUT in checks
        else []
    )
    wants_audit = bool(
        recipe.integrity_audit or (recipe.eval is not None and recipe.eval.integrity_audit)
    )
    doc = build_receipt(
        recipe=recipe,
        config=recipe_config_dict(recipe),
        outcomes=outcomes,
        gate=gate,
        stages=[s.as_dict() for s in stages],
        evidence=_fast_evidence(
            run_dir, gate=gate, numerics=numerics, heldout=hb, dataset=recipe.transform.dataset
        ),
        export=export,
        training=training,
        heldout=hb,
        data=_data_block(recipe, advisory=split_advisory),
        pre_flight=_pre_flight_record(recipe, run_dir),
        judge=judge_block,
        bits_per_byte=heldout_bits_per_byte(b_ho, t_ho),
        integrity_audit=_run_trajectory_integrity_audit(heldout_plan, t_ho, run_dir)
        if (wants_audit and recipe.transform.kind == "grpo")
        else None,
    )
    doc["eval_mode"] = "fast"
    rpath = write_receipt(run_dir, doc)
    if verbose:
        for ln in render_receipt(doc, verbose=True):
            print(ln)
    return PipelineResult(
        run_dir=run_dir,
        verdict=gate.verdict,
        receipt_path=rpath,
        artifact_path=Path(export["path"])
        if (export.get("performed") and export.get("path"))
        else None,
        exit_code=EXIT_BLOCKED if gate.blocks_export else EXIT_OK,
        receipt=doc,
    )


def _fast_precision_notes(
    recipe: ApplianceRecipe,
    outcome: Mapping[str, Any],
    export: Mapping[str, Any],
    numerics: Mapping[str, Any],
) -> tuple[str | None, str | None, str | None, bool, bool]:
    from actuator.recipes.schema import is_gguf_source

    tq = (outcome.get("training") or {}).get("quantization")
    preq_4 = isinstance(tq, Mapping) and bool(
        tq.get("load_in_4bit")
        or str(tq.get("bnb_4bit_quant_type") or "").strip()
        or str(tq.get("bits") or "") == "4"
    )
    is_4bit = bool(
        recipe.quantization == "nf4" or recipe.trainer_settings.experts_in_4bit is True or preq_4
    )
    is_gguf = is_gguf_source(recipe.model, recipe.gguf_file) and (
        recipe.trainer_settings.gguf_packed is not False
    )
    if is_gguf:
        gq = str(
            (outcome.get("training") or {}).get("gguf_quant_summary")
            or numerics.get("gguf_quant")
            or (
                Path(str(recipe.gguf_file)).stem
                if recipe.gguf_file
                else Path(str(recipe.model)).stem
            )
        )
        jp = f"packed GGUF ({gq})"
        if "lora-gguf" in (export.get("formats") or []) or recipe.export_mode == "lora-gguf":
            ldt = (
                getattr(recipe.export, "lora_dtype", "q8_0")
                if recipe.export is not None
                else "q8_0"
            )
            return (
                jp,
                f"GGUF LoRA adapter ({ldt})",
                (
                    f"Judged in memory on {jp} + LoRA adapter; exported as a llama.cpp --lora "
                    f"GGUF adapter ({ldt})."
                ),
                is_4bit,
                True,
            )
        return (
            jp,
            "PEFT LoRA adapter",
            (
                f"Judged in memory on {jp} + LoRA adapter. Export with `--export lora-gguf` "
                "for llama.cpp."
            ),
            is_4bit,
            True,
        )
    if not is_4bit:
        return None, None, None, False, False
    jp = (
        "4-bit nf4"
        if recipe.quantization == "nf4"
        else ("4-bit experts" if recipe.trainer_settings.experts_in_4bit is True else "4-bit")
    )
    bd = str(numerics.get("dtype") or "").strip()
    mdt = bd if bd in ("bfloat16", "float16") else "16-bit"
    if bool(export.get("performed")) and "adapter" not in (export.get("formats") or []):
        ep = f"16-bit merged ({bd})" if bd in ("bfloat16", "float16") else "16-bit merged"
        return (
            jp,
            ep,
            (
                "Judged in memory on "
                f"{'the 4-bit loaded model + adapter' if recipe.lora is not None else 'the 4-bit loaded model'}"
                f", exported as {ep}; pass --eval strict to judge merged weights directly."
            ),
            True,
            False,
        )
    if recipe.lora is not None:
        return (
            jp,
            f"adapter (merges to {mdt} on export)",
            (
                f"Judged in memory on the 4-bit loaded model + adapter; merging to {mdt} can "
                "shift outputs slightly."
            ),
            True,
            False,
        )
    return (
        jp,
        None,
        (
            "Judged in memory on the 4-bit loaded model; pass --eval strict to judge the "
            "serialized export directly."
        ),
        True,
        False,
    )


def _run_fast_pipeline(recipe: ApplianceRecipe, *, run_dir: Path, verbose: bool) -> PipelineResult:
    split_advisory = _ADVISED.pop() if _ADVISED else None
    heldout_plan = _framed_heldout_plan(recipe) if recipe.transform.dataset is not None else None
    if (
        heldout_plan is None
        and recipe.transform.dataset is None
        and bool(recipe.transform.environment)
        and str(recipe.transform.environment).startswith(MANAGED_ENV_PREFIXES)
        and not split_advisory
    ):
        split_advisory = (
            f"Managed RL environment ({recipe.transform.environment}) has no separate "
            "held-out dataset split; pass a prompt dataset or probe pack to score held-out "
            "metrics."
        )
    packs = {n: load_pack(n) for n in dict.fromkeys(recipe.probes) if is_pack(n)}
    download_phase(recipe, run_dir)
    if recipe.transform.kind in ("embed", "rerank"):
        return _run_fast_embed(
            recipe,
            run_dir=run_dir,
            heldout_plan=heldout_plan,
            split_advisory=split_advisory,
            verbose=verbose,
        )
    if recipe.transform.kind in ("decision", "router", "cartridge", "reward_head"):
        return _run_fast_specialist(
            recipe, run_dir=run_dir, split_advisory=split_advisory, verbose=verbose
        )
    if _engine(recipe) == "mlx":
        return _run_fast_mlx(
            recipe,
            run_dir=run_dir,
            heldout_plan=heldout_plan,
            split_advisory=split_advisory,
            verbose=verbose,
        )
    from actuator.adapters.trl.appliance import quiet_backend_logging, run_single_process

    quiet_backend_logging()
    recipe = _bind_original_sources(recipe)
    out = run_single_process(
        recipe,
        run_dir=run_dir,
        eval_mode="fast",
        export_mode=recipe.export_mode,
        strict_gate=recipe.strict_gate,
        canary=recipe.canary,
        safety_audit=recipe.safety_audit,
        epistemic=recipe.epistemic,
        judge=recipe.judge,
        heldout_plan=heldout_plan,
        packs=packs,
        verbose=verbose,
    )
    b_ho = out.get("baseline_heldout")
    t_ho = out.get("trained_heldout")
    b_sc = out.get("baseline_scores") or {}
    t_sc = out.get("trained_scores") or {}
    gate = out["gate"]
    export = dict(out["export"])
    stages = list(out["stages"])
    numerics = out.get("numerics") or {}
    if not gate.certified:
        export["certified"] = False
        stages = [
            replace(s, status=gate.status, detail=gate.reason)
            if s.name == "export + ship-gate"
            else s
            for s in stages
        ]
    export = _maybe_export_recipe_gguf(recipe, gate, run_dir, export)
    for fname, sc, ho in ((BASELINE_MEASUREMENTS, b_sc, b_ho), (FINAL_MEASUREMENTS, t_sc, t_ho)):
        (run_dir / fname).write_text(
            json.dumps(
                {
                    "eval_mode": "fast",
                    "numerics": numerics,
                    "scores": {n: s.as_dict() for n, s in sc.items()},
                    "heldout": None
                    if ho is None
                    else {
                        "metric": ho.metric,
                        "values": list(ho.values),
                        "answers": list(ho.answers),
                        "answers_eos": list(ho.answers_eos),
                    },
                },
                indent=1,
            ),
            encoding="utf-8",
        )
    (run_dir / "final-completions.json").write_text(
        json.dumps(out.get("final_completions") or {}, indent=1), encoding="utf-8"
    )
    checks = {c.probe: c for c in gate.checks}
    hb = (
        None
        if (b_ho is None or t_ho is None or heldout_plan is None)
        else heldout_check.block(
            b_ho,
            t_ho,
            verdict=checks[HELDOUT].verdict,
            shown=heldout_check.examples(heldout_plan["rows"], b_ho, t_ho),
            rows=heldout_plan["rows"],
            alpha=gate.alpha,
        )
    )
    if hb is not None:
        heldout_check.save_heldout_traces(run_dir, heldout_plan, b_ho, t_ho)
    jp, ep, jn, is_4bit, is_gguf = _fast_precision_notes(recipe, out, export, numerics)
    if hb is not None:
        held_lbl = (
            jp
            if (is_gguf and jp)
            else ("4-bit nf4" if recipe.quantization else numerics.get("dtype"))
        )
        hb["scored"] = (
            {
                "original": f"{recipe.model} as it trains ({held_lbl}), with the adapter off",
                "trained": f"the same model with the trained adapter on ({held_lbl})",
            }
            if recipe.lora is not None
            else {
                "original": f"{recipe.model} as loaded for training ({held_lbl}), before training",
                "trained": f"the trained model ({held_lbl})",
            }
        )
        if is_4bit or is_gguf:
            hb["judged_precision"], hb["export_precision"], hb["judged_model_note"] = jp, ep, jn
    outcomes = _collect_outcomes(recipe, checks, b_sc, t_sc)
    _as_d = lambda obj: (
        obj.as_dict()
        if hasattr(obj, "as_dict")
        else (dict(obj) if isinstance(obj, Mapping) else None)
    )
    doc = build_receipt(
        recipe=recipe,
        config=recipe_config_dict(recipe),
        outcomes=outcomes,
        gate=gate,
        stages=[s.as_dict() for s in stages],
        evidence=_fast_evidence(
            run_dir,
            gate=gate,
            numerics=numerics,
            heldout=hb,
            final_scores=t_sc,
            dataset=recipe.transform.dataset,
        ),
        packs={n: p.as_dict() for n, p in packs.items()},
        export=export,
        training=out.get("training"),
        heldout=hb,
        data=_data_block(recipe, advisory=split_advisory),
        pre_flight=_pre_flight_record(recipe, run_dir),
        refusals=_refusals_block(b_sc, t_sc),
        control_summary=out.get("control_summary"),
        canary=_as_d(out.get("canary_comparison")),
        science_canary=_as_d(out.get("science_canary_comparison")),
        safety_audit=_as_d(out.get("safety_audit")),
        epistemic=_as_d(out.get("epistemic")),
        judge=_as_d(out.get("judge_verdict")),
        judged_precision=jp,
        export_precision=ep,
        judged_model_note=jn,
        bits_per_byte=out.get("bits_per_byte"),
        integrity_audit=out.get("integrity_audit"),
    )
    doc["eval_mode"] = "fast"
    rpath = write_receipt(run_dir, doc)
    if verbose:
        for ln in render_receipt(doc, verbose=True):
            print(ln)
    return PipelineResult(
        run_dir=run_dir,
        verdict=gate.verdict,
        receipt_path=rpath,
        artifact_path=Path(export["path"])
        if (export.get("performed") and export.get("path"))
        else None,
        exit_code=EXIT_BLOCKED if gate.blocks_export else EXIT_OK,
        receipt=doc,
    )
