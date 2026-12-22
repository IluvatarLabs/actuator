"""Strict subprocess training, adapter merge, after-training ship-gate, and receipt assembly."""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from actuator.audit.evidence import EvidenceBundle, bundle_for
from actuator.audit.receipt import build_receipt, render_receipt, write_receipt
from actuator.audit.shipgate import GateVerdict, ship_gate
from actuator.errors import ActuatorDefect
from actuator.eval import heldout as heldout_check
from actuator.eval.spec import HELDOUT, REFUSALS, is_pack
from actuator.probes import load_pack
from actuator.probes.pack import PackScore
from actuator.recipes.pipeline._single_run_fast import (
    _collect_outcomes,
    _data_block,
    _pre_flight_record,
    _split_artifacts,
)
from actuator.recipes.pipeline.eval_prep import (
    _declared_source,
    _effective_reward,
    _final_measurement,
    _refusals_block,
    _scored,
    _scorers,
    _scoring_numerics,
    baseline,
    run_measurement,
)
from actuator.recipes.pipeline.export_ops import (
    _maybe_export_recipe_gguf,
    _merge_back,
    export_peft_adapter_to_lora_gguf,
    export_stage,
)
from actuator.recipes.pipeline.types import (
    _ADVISED,
    _BLEND,
    _PREPARED,
    ADAPTER_DIR,
    EXIT_BLOCKED,
    EXIT_OK,
    EXPORT_ADAPTER_DIR,
    FINAL_MEASUREMENTS,
    SCORED_EXPORT,
    TRAINED_FILE,
    Reference,
    StageRecord,
    _combine_model_and_revision,
    _phase,
    reference_cache_dir,
)
from actuator.recipes.schema import ApplianceRecipe, recipe_config_dict

logger = logging.getLogger(__name__)


def after_training(
    recipe: ApplianceRecipe, run_dir: Path, args: Any, log: Path | None = None
) -> int:
    try:
        return _after_training(recipe, Path(run_dir), args, log)
    except BaseException:
        _discard_scored_export(Path(run_dir))
        raise


def _discard_scored_export(run_dir: Path) -> None:
    for name in (SCORED_EXPORT, SCORED_EXPORT + _BLEND):
        folder = run_dir / name
        try:
            if folder.is_dir():
                shutil.rmtree(folder)
        except OSError as exc:
            logger.warning("could not remove %s (%s)", folder, exc.strerror or exc)


def _merge_adapter_subprocess(
    recipe: ApplianceRecipe, run_dir: Path, trained: Mapping[str, Any], log: Path | None
) -> dict[str, Any]:
    from actuator.adapters.trl.appliance import synced_to_vllm, template_source

    _phase(run_dir, "save", "started")
    merged = run_measurement(
        {
            "model": recipe.model,
            "tokenizer": recipe.tokenizer,
            "dtype": recipe.trainer_settings.dtype,
            "model_args": dict(recipe.model_args),
            "chat_template": template_source(recipe),
            "merge": {
                "kind": recipe.transform.kind,
                "vllm": synced_to_vllm(recipe),
                "adapter": str(run_dir / ADAPTER_DIR),
                "trained": trained["merge"],
                "export": str(run_dir / SCORED_EXPORT),
            },
        },
        "the trained adapter",
        doing="Merging",
        log=log,
    )
    _phase(run_dir, "save", "done")
    return merged


def _after_training_no_eval(
    recipe: ApplianceRecipe,
    run_dir: Path,
    args: Any,
    trained: Mapping[str, Any],
    stages: list[StageRecord],
    advisory: str | None,
    log: Path | None,
) -> int:
    from actuator.actuators.export import ExportArtifact, inspect_artifact

    gate = GateVerdict(
        status="not_applicable",
        certified=False,
        blocks_export=False,
        reason="Evaluation skipped (eval_mode=none).",
        checks=(),
        tolerance=0.0,
        strict_gate=bool(recipe.strict_gate or getattr(args, "strict_gate", False)),
        verdict="not_evaluated",
    )
    emode = getattr(args, "export_mode", None) or recipe.export_mode
    t0 = time.perf_counter()
    training = trained["training"]
    staged_rec = trained["staged"]
    _phase(run_dir, "export", "started")
    if (
        emode in ("adapter", "lora-gguf")
        and recipe.transform.merge_back is None
        and (run_dir / ADAPTER_DIR).is_dir()
    ):
        _discard_scored_export(run_dir)
        target = run_dir / EXPORT_ADAPTER_DIR
        if not target.exists():
            shutil.copytree(run_dir / ADAPTER_DIR, target)
        rep = inspect_artifact(target, format_name="adapter")
        if emode == "lora-gguf":
            ldt = (
                getattr(recipe.export, "lora_dtype", "q8_0")
                if recipe.export is not None
                else "q8_0"
            )
            gdir = run_dir / "export-lora-gguf"
            gdir.mkdir(parents=True, exist_ok=True)
            rev = (
                str(recipe.model_args.get("revision"))
                if (isinstance(recipe.model_args, Mapping) and recipe.model_args.get("revision"))
                else None
            )
            gr = export_peft_adapter_to_lora_gguf(
                target,
                gdir / f"adapter-{ldt}.gguf",
                lora_dtype=ldt,
                model_hint=recipe.model,
                revision_hint=rev,
                training=training,
            )
            export = {
                "performed": True,
                "formats": ["lora-gguf", "adapter"],
                "certified": False,
                "blocked": False,
                **gr.as_dict(),
                "adapter_path": str(target),
                "adapter_digest": rep.digest,
                "lora_gguf_path": gr.path,
                "lora_gguf_sha256": gr.digest,
                "lora_dtype": ldt,
                "scored_artifact_matches_delivery": False,
                "note": f"saved GGUF LoRA adapter ({ldt}) at {gr.path}; eval_mode=none.",
            }
        else:
            export = _maybe_export_recipe_gguf(
                recipe,
                gate,
                run_dir,
                {
                    "performed": True,
                    "formats": ["adapter"],
                    "certified": False,
                    "blocked": False,
                    **rep.as_dict(),
                    "note": (
                        f"saved LoRA adapter ({len(rep.files)} file(s)) at {rep.path}; "
                        f"identity {rep.digest}."
                    ),
                },
            )
    else:
        if staged_rec is None and (run_dir / ADAPTER_DIR).is_dir():
            merged = _merge_adapter_subprocess(recipe, run_dir, trained, log)
            staged_rec = merged["staged"]
            stages.append(
                StageRecord(
                    "merge + export", "written", float(merged["seconds"]), str(staged_rec["path"])
                )
            )
        staged = (
            ExportArtifact(**{**staged_rec, "files": tuple(staged_rec["files"])})
            if staged_rec is not None
            else None
        )
        if (
            staged is not None
            and recipe.transform.merge_back is not None
            and not (
                training.get("merge_back_applied")
                or isinstance(training.get("merge_back"), Mapping)
            )
        ):
            staged = _merge_back(
                recipe,
                staged,
                run_dir,
                base_model=_combine_model_and_revision(
                    training.get("base_model") or recipe.model, training.get("base_model_revision")
                ),
            )
        if staged is not None and staged.digest is None:
            staged = replace(staged, digest=inspect_artifact(staged.path).digest)
        export = export_stage(recipe, gate, run_dir, None, staged)
    _phase(run_dir, "export", "done")
    stages.append(
        StageRecord("export + ship-gate", gate.status, time.perf_counter() - t0, gate.reason)
    )
    doc = build_receipt(
        recipe=recipe,
        config=recipe_config_dict(recipe),
        outcomes=(),
        gate=gate,
        stages=[s.as_dict() for s in stages],
        evidence=(),
        export=export,
        training=training,
        data=_data_block(recipe, advisory=advisory),
        pre_flight=_pre_flight_record(recipe, run_dir),
        control_summary=trained.get("control_summary"),
    )
    doc["eval_mode"] = "none"
    write_receipt(run_dir, doc)
    if getattr(args, "verbose", False):
        for ln in render_receipt(doc, verbose=True):
            print(ln)
    return EXIT_OK


def _strict_lora_gguf_export(
    recipe: ApplianceRecipe,
    gate: GateVerdict,
    run_dir: Path,
    staged: Any,
    training: Mapping[str, Any],
    *,
    strict_flag: bool,
) -> tuple[GateVerdict, dict[str, Any], Any]:
    from actuator.actuators.export import inspect_artifact

    if gate.blocks_export:
        return gate, export_stage(recipe, gate, run_dir, None, staged), staged
    scored_dir = run_dir / "export-native"
    if Path(staged.path).exists() and Path(staged.path).resolve() != scored_dir.resolve():
        if scored_dir.exists():
            shutil.rmtree(scored_dir)
        os.replace(staged.path, scored_dir)
    retained = replace(staged, path=str(scored_dir))
    m_cert = bool(gate.certified)
    if strict_flag:
        ad_rep = inspect_artifact(run_dir / ADAPTER_DIR, format_name="adapter")
        reason = (
            "EXPORT BLOCKED (--strict-gate): strict evaluation scored merged 16-bit weights "
            f"at {scored_dir} (sha256={retained.digest}), not GGUF LoRA bytes."
        )
        gate = replace(gate, status="blocked", certified=False, blocks_export=True, reason=reason)
        return (
            gate,
            {
                "performed": False,
                "formats": [],
                "certified": False,
                "blocked": True,
                "merged_eval_certified": m_cert,
                "merged_path": str(scored_dir),
                "merged_digest": retained.digest,
                "adapter_path": str(run_dir / ADAPTER_DIR),
                "adapter_digest": ad_rep.digest,
                "scored_artifact": str(scored_dir),
                "scored_artifact_sha256": retained.digest,
                "scored_artifact_matches_delivery": False,
                "kept": retained.as_dict(),
                "note": reason,
            },
            retained,
        )
    target_ad = run_dir / EXPORT_ADAPTER_DIR
    if not target_ad.exists():
        shutil.copytree(run_dir / ADAPTER_DIR, target_ad)
    ad_rep = inspect_artifact(target_ad, format_name="adapter")
    ldt = getattr(recipe.export, "lora_dtype", "q8_0") if recipe.export is not None else "q8_0"
    gdir = run_dir / "export-lora-gguf"
    gdir.mkdir(parents=True, exist_ok=True)
    rev = (
        str(recipe.model_args.get("revision"))
        if (isinstance(recipe.model_args, Mapping) and recipe.model_args.get("revision"))
        else None
    )
    gr = export_peft_adapter_to_lora_gguf(
        target_ad,
        gdir / f"adapter-{ldt}.gguf",
        lora_dtype=ldt,
        model_hint=recipe.model,
        revision_hint=rev,
        training=training,
    )
    if gate.certified or gate.status == "certified":
        gate = replace(
            gate,
            status="indeterminate",
            certified=False,
            reason=(
                f"{gate.reason} Delivered GGUF LoRA bytes ({gr.digest}) were not directly "
                "evaluated; strict evaluation measured merged 16-bit weights retained at "
                f"{scored_dir}."
            ),
        )
    return (
        gate,
        {
            "performed": True,
            "formats": ["lora-gguf", "adapter"],
            "certified": False,
            "blocked": False,
            "merged_eval_certified": m_cert,
            **gr.as_dict(),
            "merged_path": str(scored_dir),
            "merged_digest": retained.digest,
            "adapter_path": str(target_ad),
            "adapter_digest": ad_rep.digest,
            "lora_gguf_path": gr.path,
            "lora_gguf_sha256": gr.digest,
            "lora_dtype": ldt,
            "scored_artifact": str(scored_dir),
            "scored_artifact_sha256": retained.digest,
            "scored_artifact_matches_delivery": False,
            "note": f"saved uncertified GGUF LoRA adapter ({ldt}) at {gr.path}.",
        },
        retained,
    )


def _write_strict_receipt(
    recipe: ApplianceRecipe,
    run_dir: Path,
    args: Any,
    *,
    ctx: Mapping[str, Any],
    gate: GateVerdict,
    export: Mapping[str, Any],
    staged: Any,
    stages: list[StageRecord],
) -> int:
    from actuator.adapters.trl.appliance import (
        _run_trajectory_integrity_audit,
        heldout_bits_per_byte,
    )

    packs = ctx["packs"]
    scorers = ctx["scorers"]
    cache_dir = ctx["cache_dir"]
    reference = ctx["reference"]
    measured = ctx["measured"]
    final_scores = ctx["final_scores"]
    final_ho = ctx["final_ho"]
    checks = {c.probe: c for c in gate.checks}
    outcomes = _collect_outcomes(recipe, checks, reference.scores, final_scores)
    hb = (
        None
        if (final_ho is None or reference.heldout is None or HELDOUT not in checks)
        else heldout_check.block(
            reference.heldout,
            final_ho,
            verdict=checks[HELDOUT].verdict,
            shown=heldout_check.examples(scorers["heldout"]["rows"], reference.heldout, final_ho),
            rows=scorers["heldout"]["rows"],
            alpha=gate.alpha,
        )
    )
    if hb is not None:
        heldout_check.save_heldout_traces(run_dir, scorers["heldout"], reference.heldout, final_ho)
        dt = _scoring_numerics(recipe, reference)[1]
        hb = {
            **hb,
            "scored": {
                "original": f"{recipe.model}, loaded on its own ({dt})",
                "trained": f"{Path(staged.path).name}, the exported weights, loaded on its own ({dt})",
            },
        }
    judge_block = None
    jm = getattr(args, "judge", None) or recipe.judge
    if jm and hb and hb.get("examples"):
        from actuator.eval.judge_llm import evaluate_pairwise

        judge_block = evaluate_pairwise(hb["examples"], jm).as_dict()
    scored_by = {
        "original": (reference.measured.get("heldout") or {}).get("scorer"),
        "trained": (measured.get("heldout") or {}).get("scorer"),
    }
    wants_audit = bool(
        recipe.integrity_audit or (recipe.eval is not None and recipe.eval.integrity_audit)
    )
    doc = build_receipt(
        recipe=recipe,
        config=recipe_config_dict(recipe),
        outcomes=outcomes,
        gate=gate,
        stages=[s.as_dict() for s in stages],
        evidence=_strict_evidence(
            run_dir,
            cache_dir,
            reference,
            final_scores,
            gate,
            _scoring_numerics(recipe, reference),
            batch_size=measured["batch"],
            heldout=hb,
            placement={"original": reference.placement, "trained": measured.get("placement")},
            scorer=scored_by if any(scored_by.values()) else None,
            dataset=recipe.transform.dataset,
        ),
        packs={n: p.as_dict() for n, p in packs.items()},
        export=export,
        training=ctx["training"],
        heldout=hb,
        data=_data_block(recipe, advisory=ctx["advisory"]),
        pre_flight=_pre_flight_record(recipe, run_dir),
        kl=None
        if not measured.get("kl")
        else {**measured["kl"], "against": _declared_source(recipe, "model")},
        refusals=_refusals_block(reference.scores, final_scores),
        control_summary=ctx["control_summary"],
        judge=judge_block,
        bits_per_byte=heldout_bits_per_byte(reference.heldout, final_ho),
        integrity_audit=_run_trajectory_integrity_audit(scorers.get("heldout"), final_ho, run_dir)
        if (wants_audit and recipe.transform.kind == "grpo")
        else None,
    )
    doc["eval_mode"] = "strict"
    write_receipt(run_dir, doc)
    if getattr(args, "verbose", False):
        for ln in render_receipt(doc, verbose=True):
            print(ln)
    return EXIT_BLOCKED if gate.blocks_export else EXIT_OK


def _after_training(recipe: ApplianceRecipe, run_dir: Path, args: Any, log: Path | None) -> int:
    from actuator.actuators.export import ExportArtifact

    try:
        trained = json.loads((run_dir / TRAINED_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ActuatorDefect(
            f"training stage ended without readable {run_dir / TRAINED_FILE} ({exc})"
        ) from exc
    training = trained["training"]
    staged_rec = trained["staged"]
    stages = [*_PREPARED, *(StageRecord(**s) for s in trained["stages"])]
    _PREPARED.clear()
    advisory = _ADVISED.pop() if _ADVISED else None
    eff_eval = (
        "none"
        if getattr(args, "no_eval", False)
        else (
            getattr(args, "eval_mode", None)
            if getattr(args, "eval_mode", None) in ("fast", "strict", "none")
            else recipe.eval_mode
        )
    )
    if eff_eval == "none":
        return _after_training_no_eval(recipe, run_dir, args, trained, stages, advisory, log)
    packs = {n: load_pack(n) for n in dict.fromkeys(recipe.probes) if is_pack(n)}
    scorers = _scorers(recipe, packs)
    cache_dir = reference_cache_dir(Path(getattr(args, "out", None) or recipe.report))
    reference = baseline(recipe, packs, cache_dir, scorers=scorers, log=log)
    if staged_rec is None:
        merged = _merge_adapter_subprocess(recipe, run_dir, trained, log)
        staged_rec = merged["staged"]
        stages.append(
            StageRecord(
                "merge + scored export",
                "written",
                float(merged["seconds"]),
                str(staged_rec["path"]),
            )
        )
    staged = ExportArtifact(**{**staged_rec, "files": tuple(staged_rec["files"])})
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
        _phase(run_dir, "save", "done")
        stages.append(
            StageRecord("merge back", "merged", time.perf_counter() - mb0, staged.exporter)
        )
    unhashed = staged.digest is None
    _phase(run_dir, "measure_trained", "started")
    measured = _final_measurement(
        recipe,
        scorers,
        Path(staged.path),
        _scoring_numerics(recipe, reference),
        reference.batch,
        log=log,
        digest=unhashed,
    )
    _phase(run_dir, "measure_trained", "done")
    if unhashed:
        staged = replace(staged, digest=measured["digest"])
    stages.append(
        StageRecord(
            "final measurement",
            "measured",
            float(measured.get("seconds") or 0.0),
            "exact exported weights scored in a fresh process",
        )
    )
    final_scores, final_ho = _scored(_effective_reward(recipe), packs, scorers, measured)
    (run_dir / "final-completions.json").write_text(
        json.dumps(measured["completions"], indent=1), encoding="utf-8"
    )
    if measured["heldout"] is not None or measured["lm_eval"] or measured.get("kl"):
        (run_dir / FINAL_MEASUREMENTS).write_text(
            json.dumps(
                {
                    "heldout": measured["heldout"],
                    "lm_eval": measured["lm_eval"],
                    **({"kl": measured["kl"]} if measured.get("kl") else {}),
                },
                indent=1,
            ),
            encoding="utf-8",
        )
    t0 = time.perf_counter()
    _phase(run_dir, "export", "started")
    strict_flag = bool(recipe.strict_gate or getattr(args, "strict_gate", False))
    pairs = {
        **(
            {HELDOUT: (reference.heldout, final_ho)}
            if (reference.heldout is not None and final_ho is not None)
            else {}
        ),
        **{
            e.probe: (reference.scores[e.probe], final_scores[e.probe])
            for e in recipe.preserve
            if e.probe not in (REFUSALS, HELDOUT)
            and e.probe in reference.scores
            and e.probe in final_scores
        },
    }
    gate = ship_gate(
        pairs,
        strict_gate=strict_flag,
        decision_log_path=run_dir / "decision.tsv",
        run_id=str(getattr(getattr(recipe, "run", None), "id", "") or run_dir.name),
    )
    if (
        (getattr(args, "export_mode", None) or recipe.export_mode) == "lora-gguf"
        and recipe.transform.merge_back is None
        and (run_dir / ADAPTER_DIR).is_dir()
    ):
        gate, export, staged = _strict_lora_gguf_export(
            recipe, gate, run_dir, staged, training, strict_flag=strict_flag
        )
    else:
        export = export_stage(recipe, gate, run_dir, None, staged)
    _phase(run_dir, "export", "done")
    stages.append(
        StageRecord("export + ship-gate", gate.status, time.perf_counter() - t0, gate.reason)
    )
    return _write_strict_receipt(
        recipe,
        run_dir,
        args,
        ctx={
            "packs": packs,
            "scorers": scorers,
            "cache_dir": cache_dir,
            "reference": reference,
            "measured": measured,
            "final_scores": final_scores,
            "final_ho": final_ho,
            "training": training,
            "advisory": advisory,
            "control_summary": trained.get("control_summary"),
        },
        gate=gate,
        export=export,
        staged=staged,
        stages=stages,
    )


def _strict_evidence(
    run_dir: Path,
    cache_dir: Path,
    reference: Reference,
    final_scores: Mapping[str, PackScore],
    gate: Any,
    numerics: tuple[str, str | None],
    **extra: Any,
) -> list[EvidenceBundle]:
    bundles = [
        bundle_for(
            "the untouched model's measurement",
            root=run_dir,
            artifacts=[cache_dir / f"reference-{reference.key}.json"],
            comparison={n: s.as_dict() for n, s in reference.scores.items()},
        ),
        bundle_for(
            "the ship-gate verdict",
            root=run_dir,
            artifacts=[
                run_dir / "final-completions.json",
                *[p for p in (run_dir / FINAL_MEASUREMENTS,) if p.is_file()],
            ],
            comparison={
                "status": gate.status,
                "verdict": gate.verdict,
                "checks": [c.as_dict() for c in gate.checks],
                "final": {n: s.as_dict() for n, s in final_scores.items()},
                "numerics": {
                    "device": numerics[0],
                    "dtype": numerics[1],
                    "batch_size": extra.get("batch_size"),
                },
                **(
                    {"placement": dict(extra["placement"])}
                    if extra.get("placement") is not None
                    else {}
                ),
                **({"scorer": dict(extra["scorer"])} if extra.get("scorer") is not None else {}),
                **({"heldout": dict(extra["heldout"])} if extra.get("heldout") is not None else {}),
            },
        ),
    ]
    sf = _split_artifacts(run_dir, extra.get("dataset"))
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
