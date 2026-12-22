"""Single-stage runners for ``embed``, ``rerank``, and specialist (``decision``/``router``/``cartridge``/``reward_head``) recipes."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from actuator.audit.evidence import EvidenceBundle, bundle_for
from actuator.audit.receipt import build_receipt, heldout_outcome, render_receipt, write_receipt
from actuator.audit.shipgate import GateCheck, GateVerdict, ship_gate
from actuator.data.rows import split_parts
from actuator.eval import heldout as heldout_check
from actuator.eval.spec import HELDOUT
from actuator.io.atomic import atomic_write_bytes
from actuator.recipes.pipeline.eval_prep import download_phase
from actuator.recipes.pipeline.export_ops import export_stage
from actuator.recipes.pipeline.types import (
    ADAPTER_DIR,
    BASELINE_MEASUREMENTS,
    EXIT_BLOCKED,
    EXIT_OK,
    EXPORT_ADAPTER_DIR,
    FINAL_MEASUREMENTS,
    SCORED_EXPORT,
    PipelineResult,
    StageRecord,
    _phase,
    local_dataset_path,
)
from actuator.recipes.schema import ApplianceRecipe, recipe_config_dict


def _load_embed_rows(
    recipe: ApplianceRecipe,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    from actuator.data.rows import hub_validated, rows_as_trained
    from actuator.data.rows import validate as validate_rows

    dataset = recipe.transform.dataset
    kind = recipe.transform.kind
    if dataset is None:
        return [], None
    parts = split_parts(dataset)
    if parts is not None:
        train_rows = [
            dict(r) for r in rows_as_trained(parts["train"], kind)[0] if isinstance(r, Mapping)
        ]
        eval_rows: list[dict[str, Any]] | None = None
        for pname in ("unseen", "dev"):
            pf = parts.get(pname)
            if pf is not None and pf.is_file() and pf.read_text(encoding="utf-8").strip():
                eval_rows = [
                    dict(r) for r in validate_rows(pf, prefer=kind).rows if isinstance(r, Mapping)
                ]
                break
        return train_rows, eval_rows
    local = local_dataset_path(dataset)
    raw = (
        rows_as_trained(local, kind)[0]
        if (local is not None and local.is_file())
        else hub_validated(dataset, prefer=kind).rows
    )
    return [dict(r) for r in raw if isinstance(r, Mapping)], None


def _export_embed_artifact(
    recipe: ApplianceRecipe, gate: GateVerdict, run_dir: Path, res: Any
) -> dict[str, Any]:
    from actuator.actuators.export import inspect_artifact

    out_path = Path(res.output_dir)
    if gate.blocks_export:
        return {
            "performed": False,
            "formats": [],
            "certified": gate.certified,
            "blocked": True,
            "note": (
                "EXPORT BLOCKED (--strict-gate): the held-out embedding/reranker check "
                f"regressed. Kept trained weights in {out_path.name}/."
            ),
        }
    if res.artifact_kind == "peft_adapter":
        target = run_dir / EXPORT_ADAPTER_DIR
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(out_path, target)
        report = inspect_artifact(target, format_name="adapter")
        return {
            "performed": True,
            "formats": ["adapter"],
            "certified": gate.certified,
            "blocked": False,
            **report.as_dict(),
            "note": (
                f"saved {res.kind} LoRA adapter ({len(report.files)} file(s)) at {report.path}"
                f"; identity {report.digest}."
            ),
        }
    return export_stage(recipe, gate, run_dir, None, inspect_artifact(out_path))


def _run_embed_no_eval(recipe: ApplianceRecipe, *, run_dir: Path, verbose: bool) -> PipelineResult:
    from actuator.adapters.embed import run_embed_recipe
    from actuator.recipes.pipeline.single_run import _data_block, _pre_flight_record

    download_phase(recipe, run_dir)
    out_dir = run_dir / (
        ADAPTER_DIR
        if (recipe.lora is not None and recipe.export_mode == "adapter")
        else SCORED_EXPORT
    )
    train_rows, _ = _load_embed_rows(recipe)
    t0 = time.perf_counter()
    _phase(run_dir, "train", "started")
    res = run_embed_recipe(
        recipe,
        train_rows=train_rows,
        eval_rows=None,
        run_dir=run_dir,
        output_dir=out_dir,
        eval_mode="none",
        verbose=verbose,
    )
    _phase(run_dir, "train", "done")
    stages = [
        StageRecord(
            f"train ({res.kind}/{res.loss_name})",
            "completed",
            time.perf_counter() - t0,
            f"{res.steps_completed} steps, eval skipped",
        )
    ]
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
    export = _export_embed_artifact(recipe, gate, run_dir, res)
    doc = build_receipt(
        recipe=recipe,
        config=recipe_config_dict(recipe),
        outcomes=(),
        gate=gate,
        stages=[s.as_dict() for s in stages],
        evidence=(),
        export=export,
        training=res.training_summary,
        data=_data_block(recipe),
        pre_flight=_pre_flight_record(recipe, run_dir),
    )
    doc["eval_mode"] = "none"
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


def _run_fast_embed(
    recipe: ApplianceRecipe,
    *,
    run_dir: Path,
    heldout_plan: dict[str, Any] | None,
    split_advisory: str | None,
    verbose: bool,
) -> PipelineResult:
    from actuator.adapters.embed import run_embed_recipe
    from actuator.recipes.pipeline.single_run import _data_block, _fast_evidence, _pre_flight_record

    out_dir = run_dir / (
        ADAPTER_DIR
        if (recipe.lora is not None and recipe.export_mode == "adapter")
        else SCORED_EXPORT
    )
    train_rows, split_eval = _load_embed_rows(recipe)
    eval_rows = (
        list(heldout_plan["rows"])
        if (heldout_plan is not None and heldout_plan.get("rows"))
        else split_eval
    )
    t0 = time.perf_counter()
    _phase(run_dir, "measure_original", "started")
    _phase(run_dir, "train", "started")
    res = run_embed_recipe(
        recipe,
        train_rows=train_rows,
        eval_rows=eval_rows,
        run_dir=run_dir,
        output_dir=out_dir,
        eval_mode="fast",
        verbose=verbose,
    )
    for ph in ("measure_original", "train", "measure_trained"):
        _phase(run_dir, ph, "done")
    loss_note = f", loss {res.train_loss:.4g}" if res.train_loss is not None else ""
    stages = [
        StageRecord(
            f"train ({res.kind}/{res.loss_name})",
            "completed",
            time.perf_counter() - t0,
            f"{res.steps_completed} steps{loss_note}",
        )
    ]
    pairs = (
        {HELDOUT: (res.baseline_heldout, res.trained_heldout)}
        if (
            res.baseline_heldout is not None
            and res.trained_heldout is not None
            and res.baseline_heldout.n > 0
        )
        else {}
    )
    gate = ship_gate(
        pairs,
        strict_gate=recipe.strict_gate,
        decision_log_path=run_dir / "decision.tsv",
        run_id=str(getattr(getattr(recipe, "run", None), "id", "") or run_dir.name),
    )
    (run_dir / BASELINE_MEASUREMENTS).write_text(
        json.dumps(
            {
                "eval_mode": "fast",
                "metrics": res.baseline_metrics,
                "heldout": None
                if res.baseline_heldout is None
                else {
                    "metric": res.baseline_heldout.metric,
                    "values": list(res.baseline_heldout.values),
                    "answers": list(res.baseline_heldout.answers),
                },
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    (run_dir / FINAL_MEASUREMENTS).write_text(
        json.dumps(
            {
                "eval_mode": "fast",
                "metrics": res.trained_metrics,
                "heldout": None
                if res.trained_heldout is None
                else {
                    "metric": res.trained_heldout.metric,
                    "values": list(res.trained_heldout.values),
                    "answers": list(res.trained_heldout.answers),
                },
                "matryoshka": res.matryoshka_summary,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    checks = {c.probe: c for c in gate.checks}
    heldout_block = None
    if res.baseline_heldout is not None and res.trained_heldout is not None and HELDOUT in checks:
        heldout_block = heldout_check.block(
            res.baseline_heldout,
            res.trained_heldout,
            verdict=checks[HELDOUT].verdict,
            shown=(),
            rows=eval_rows or [],
        )
        heldout_block["embed_metrics"] = {
            "before": res.baseline_metrics,
            "after": res.trained_metrics,
            "matryoshka": res.matryoshka_summary,
        }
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
    export = _export_embed_artifact(recipe, gate, run_dir, res)
    stages.append(StageRecord("export + ship-gate", gate.status, 0.0, gate.reason))
    training_block = {
        **dict(res.training_summary),
        **({"matryoshka_summary": res.matryoshka_summary} if res.matryoshka_summary else {}),
    }
    doc = build_receipt(
        recipe=recipe,
        config=recipe_config_dict(recipe),
        outcomes=outcomes,
        gate=gate,
        stages=[s.as_dict() for s in stages],
        evidence=_fast_evidence(
            run_dir,
            gate=gate,
            numerics={"method": res.kind, "loss": res.loss_name},
            heldout=heldout_block,
            final_scores={},
            dataset=recipe.transform.dataset,
        ),
        export=export,
        training=training_block,
        heldout=heldout_block,
        data=_data_block(recipe, advisory=split_advisory),
        pre_flight=_pre_flight_record(recipe, run_dir),
    )
    doc["eval_mode"] = "fast"
    if split_advisory is not None:
        doc["split_advisory"] = split_advisory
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


def _read_raw_rows_for_specialist(path: Path) -> list[dict[str, Any]] | None:
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        from actuator.data.jsonl import iter_jsonl_lines

        return [
            dict(obj)
            for ln in iter_jsonl_lines(path.read_text(encoding="utf-8"))
            if isinstance((obj := json.loads(ln.strip())), Mapping)
        ]
    if suffix == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, list):
            return [dict(r) for r in obj if isinstance(r, Mapping)]
    return None


def _load_specialist_split_rows(
    recipe: ApplianceRecipe, *, load_heldout: bool = True
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    from actuator.data.rows import hub_validated, rows_as_trained

    dataset = recipe.transform.dataset
    kind = recipe.transform.kind
    if dataset is None:
        return [], None

    def _read_part(pf: Path) -> list[dict[str, Any]]:
        if not (pf.is_file() and pf.read_text(encoding="utf-8").strip()):
            return []
        if kind in ("cartridge", "reward_head"):
            raw = _read_raw_rows_for_specialist(pf)
            if raw is not None:
                return raw
        return [dict(r) for r in rows_as_trained(pf, kind)[0] if isinstance(r, Mapping)]

    parts = split_parts(dataset)
    if parts is not None:
        if kind == "cartridge":
            train_rows = _read_part(parts["train"]) if parts.get("train") else []
            if not load_heldout:
                return train_rows, None
            return train_rows, _read_part(parts["unseen"]) if parts.get("unseen") else []
        combined: list[dict[str, Any]] = []
        for pname in ("train", "dev", "unseen") if load_heldout else ("train", "dev"):
            if parts.get(pname) is not None:
                combined.extend(_read_part(parts[pname]))
        return combined, None
    local = local_dataset_path(dataset)
    if local is not None and local.is_file():
        if kind in ("cartridge", "reward_head"):
            raw = _read_raw_rows_for_specialist(local)
            if raw is not None:
                return raw, None
        return [dict(r) for r in rows_as_trained(local, kind)[0] if isinstance(r, Mapping)], None
    return [
        dict(r) for r in hub_validated(dataset, prefer=kind).rows if isinstance(r, Mapping)
    ], None


def _load_specialist_rows(recipe: ApplianceRecipe) -> list[dict[str, Any]]:
    rows, heldout = _load_specialist_split_rows(recipe)
    return [*rows, *heldout] if heldout is not None else rows


def _export_specialist_artifact(
    recipe: ApplianceRecipe, gate: GateVerdict, run_dir: Path, res: Any
) -> dict[str, Any]:
    from actuator.actuators.export import inspect_artifact
    from actuator.adapters.specialist.policy import IntegrityError, verify_bundle_manifest

    _ = run_dir
    out_path = Path(res.bundle_dir)
    verified = verify_bundle_manifest(out_path, expected_kind=res.kind)
    vsha = str(verified["manifest_sha256"])
    esha = str(res.bundle_manifest_sha256 or "")
    if not esha or vsha != esha:
        raise IntegrityError(
            (
                f"Specialist bundle manifest SHA-256 mismatch at export for {out_path}: "
                f"expected {esha!r}, verified {vsha!r}."
            ),
            facts={"expected": esha, "actual": vsha, "bundle_dir": str(out_path)},
        )
    recipe_acl = str(getattr(recipe.transform, "acl_scope", "") or "").strip()
    if recipe_acl and not verified.get("acl_scope"):
        mf_path = out_path / "bundle_manifest.json"
        if mf_path.is_file() and not mf_path.is_symlink():
            mf_doc = json.loads(mf_path.read_text(encoding="utf-8"))
            if isinstance(mf_doc, dict) and not mf_doc.get("acl_scope"):
                mf_doc["acl_scope"] = recipe_acl
                encoded = (json.dumps(mf_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
                atomic_write_bytes(mf_path, encoded, mode=0o644)
                vsha = hashlib.sha256(encoded).hexdigest()
    if gate.blocks_export:
        return {
            "performed": False,
            "formats": [],
            "artifact_kind": res.artifact_kind,
            "bundle_manifest_sha256": vsha,
            "certified": gate.certified,
            "blocked": True,
            "note": (
                "EXPORT BLOCKED (--strict-gate): the untouched report_fold check for "
                f"{res.kind} was {gate.verdict}. Kept bundle in {out_path.name}/."
            ),
        }
    report = inspect_artifact(out_path, format_name=res.artifact_kind)
    return {
        "performed": True,
        "formats": [res.artifact_kind],
        "artifact_kind": res.artifact_kind,
        "bundle_manifest_sha256": vsha,
        "certified": gate.certified,
        "blocked": False,
        **report.as_dict(),
        "note": (
            f"saved {res.artifact_kind} ({len(report.files)} file(s)) at {report.path}; "
            f"bundle_manifest_sha256 {vsha}."
        ),
    }


def _specialist_bundle_evidence(run_dir: Path, res: Any) -> list[EvidenceBundle]:
    artifacts = [
        p
        for p in (
            Path(res.bundle_dir) / "bundle_manifest.json",
            Path(res.bundle_dir) / "eval_report.json",
        )
        if p.is_file()
    ]
    return (
        [
            bundle_for(
                f"the {res.kind} specialist bundle manifest",
                root=run_dir,
                artifacts=artifacts,
                comparison={
                    "artifact_kind": res.artifact_kind,
                    "bundle_manifest_sha256": res.bundle_manifest_sha256,
                },
            )
        ]
        if artifacts
        else []
    )


def _run_specialist_no_eval(
    recipe: ApplianceRecipe, *, run_dir: Path, verbose: bool
) -> PipelineResult:
    from actuator.adapters.specialist import run_specialist_recipe
    from actuator.recipes.pipeline.single_run import _data_block, _pre_flight_record

    download_phase(recipe, run_dir)
    kind = str(recipe.transform.kind)
    rows, heldout_rows = _load_specialist_split_rows(recipe, load_heldout=False)
    t0 = time.perf_counter()
    _phase(run_dir, "train", "started")
    kw: dict[str, Any] = {
        "rows": rows,
        "run_dir": run_dir,
        "output_dir": run_dir / f"{kind}_bundle",
        "eval_mode": "none",
        "verbose": verbose,
        **({"heldout_rows": heldout_rows} if heldout_rows is not None else {}),
    }
    res = run_specialist_recipe(recipe, **kw)
    _phase(run_dir, "train", "done")
    stages = [
        StageRecord(
            f"train ({res.kind})",
            "completed",
            time.perf_counter() - t0,
            f"{res.steps_completed} steps, eval skipped",
        )
    ]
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
    export = _export_specialist_artifact(recipe, gate, run_dir, res)
    doc = build_receipt(
        recipe=recipe,
        config=recipe_config_dict(recipe),
        outcomes=(),
        gate=gate,
        stages=[s.as_dict() for s in stages],
        evidence=_specialist_bundle_evidence(run_dir, res),
        export=export,
        training=res.training_summary,
        data=_data_block(recipe),
        pre_flight=_pre_flight_record(recipe, run_dir),
    )
    doc["eval_mode"] = "none"
    doc["bundle_manifest_sha256"] = (
        export.get("bundle_manifest_sha256") or res.bundle_manifest_sha256
    )
    if getattr(recipe.transform, "acl_scope", None):
        doc["acl_scope"] = str(recipe.transform.acl_scope)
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


def _build_specialist_gate(
    recipe: ApplianceRecipe, kind: str, run_dir: Path, res: Any
) -> tuple[GateVerdict, dict[str, Any] | None, list[Any]]:
    if kind == "decision":
        pairs = (
            {HELDOUT: (res.baseline_heldout, res.trained_heldout)}
            if (
                res.baseline_heldout is not None
                and res.trained_heldout is not None
                and res.baseline_heldout.n > 0
            )
            else {}
        )
        gate = ship_gate(
            pairs,
            strict_gate=recipe.strict_gate,
            decision_log_path=run_dir / "decision.tsv",
            run_id=str(getattr(getattr(recipe, "run", None), "id", "") or run_dir.name),
        )
        if recipe.strict_gate and (
            gate.status in ("indeterminate", "not_applicable")
            or gate.verdict in ("inconclusive", "indeterminate")
        ):
            gate = replace(gate, status="blocked", blocks_export=True)
        checks = {c.probe: c for c in gate.checks}
        if (
            res.baseline_heldout is not None
            and res.trained_heldout is not None
            and HELDOUT in checks
        ):
            hb = heldout_check.block(
                res.baseline_heldout,
                res.trained_heldout,
                verdict=checks[HELDOUT].verdict,
                shown=(),
                rows=[],
            )
            hb["decision_metrics"] = res.eval_report
            decl = next(
                (e.setpoint.text for e in recipe.preserve if e.probe == HELDOUT), "no-regression"
            )
            return (
                gate,
                hb,
                [heldout_outcome(declared=decl, kind="no_regression", check=checks[HELDOUT])],
            )
        return gate, None, []
    if not isinstance(res.ship_gate_summary, Mapping) or not res.ship_gate_summary.get("verdict"):
        raise RuntimeError(
            (
                f"{kind} specialist run returned no ship_gate_summary; refusing to proceed "
                "with an unverified gate."
            )
        )
    sg = dict(res.ship_gate_summary)
    sg_verdict = str(sg["verdict"])
    sg_status = str(sg.get("status") or "indeterminate")
    blocks = bool(sg.get("blocks_export", False))
    if recipe.strict_gate and (
        sg_verdict in ("inconclusive", "indeterminate", "regressed")
        or sg_status in ("indeterminate", "blocked", "regressed")
    ):
        blocks = True
        if sg_status == "indeterminate":
            sg_status = "blocked"
    c_verd = (
        "regressed"
        if sg_verdict == "regressed"
        else ("held" if sg_verdict == "improved" else "indeterminate")
    )
    if kind in ("cartridge", "reward_head"):
        raw_ref = (
            (sg.get("base_nll") if sg.get("base_nll") is not None else sg.get("base_kl"))
            if kind == "cartridge"
            else 0.5
        )
        raw_fin = (
            (
                sg.get("cartridge_nll")
                if sg.get("cartridge_nll") is not None
                else sg.get("cartridge_kl")
            )
            if kind == "cartridge"
            else (
                sg.get("pairwise_accuracy")
                if sg.get("pairwise_accuracy") is not None
                else sg.get("auroc")
            )
        )
        has_num = all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
            for v in (raw_ref, raw_fin)
        )
        checks_t: tuple[GateCheck, ...] = (
            (
                GateCheck(
                    probe=f"{kind}_report_fold",
                    reference=float(raw_ref),
                    final=float(raw_fin),
                    delta=float(raw_fin) - float(raw_ref),
                    verdict=c_verd,
                    reason=str(sg.get("reason") or ""),
                    improved=sg_verdict == "improved",
                    statistics=dict(sg),
                ),
            )
            if has_num
            else ()
        )
        gate = GateVerdict(
            status=sg_status,
            certified=bool(sg.get("certified", False)),
            blocks_export=blocks,
            reason=str(sg.get("reason") or ""),
            checks=checks_t,
            tolerance=0.0,
            strict_gate=recipe.strict_gate,
            verdict=sg_verdict,
        )
        metric = (
            (
                "cartridge_length_normalized_nll"
                if sg.get("metric") == "length_normalized_nll"
                else "cartridge_top_k_kl"
            )
            if kind == "cartridge"
            else "reward_head_metrics"
        )
        return (
            gate,
            {"metric": metric, "verdict": sg_verdict, f"{kind}_metrics": res.eval_report},
            [],
        )
    rep_fold = dict(res.eval_report.get("report_fold") or {})
    fb_q = float((rep_fold.get("fallback") or {}).get("quality") or 0.0)
    rt_q = float((rep_fold.get("router") or {}).get("quality") or 0.0)
    rchk = GateCheck(
        probe="router_report_fold",
        reference=fb_q,
        final=rt_q,
        delta=rt_q - fb_q,
        verdict=c_verd,
        reason=str(sg.get("reason") or ""),
        improved=sg_verdict == "improved",
        statistics={
            k: rep_fold.get(k)
            for k in (
                "complete_groups_count",
                "quality_drop",
                "quality_drop_ci",
                "cost_savings_pct",
                "offload_rate",
                "ece",
            )
        }
        | {
            "max_quality_drop": res.eval_report.get("max_quality_drop"),
            "candidate_coverage": res.eval_report.get("candidate_coverage"),
        },
    )
    gate = GateVerdict(
        status=sg_status,
        certified=bool(sg.get("certified", False)),
        blocks_export=blocks,
        reason=str(sg.get("reason") or ""),
        checks=(rchk,),
        tolerance=float(res.eval_report.get("max_quality_drop") or 0.02),
        strict_gate=recipe.strict_gate,
        verdict=sg_verdict,
    )
    return (
        gate,
        {"metric": "router_quality_cost", "verdict": sg_verdict, "router_metrics": res.eval_report},
        [],
    )


def _run_fast_specialist(
    recipe: ApplianceRecipe, *, run_dir: Path, split_advisory: str | None, verbose: bool
) -> PipelineResult:
    from actuator.adapters.specialist import run_specialist_recipe
    from actuator.recipes.pipeline.single_run import _data_block, _fast_evidence, _pre_flight_record

    kind = str(recipe.transform.kind)
    rows, heldout_rows = _load_specialist_split_rows(recipe)
    t0 = time.perf_counter()
    _phase(run_dir, "measure_original", "started")
    _phase(run_dir, "train", "started")
    kw: dict[str, Any] = {
        "rows": rows,
        "run_dir": run_dir,
        "output_dir": run_dir / f"{kind}_bundle",
        "eval_mode": "fast",
        "verbose": verbose,
        **({"heldout_rows": heldout_rows} if heldout_rows is not None else {}),
    }
    res = run_specialist_recipe(recipe, **kw)
    for ph in ("measure_original", "train", "measure_trained"):
        _phase(run_dir, ph, "done")
    loss_note = f", loss {res.train_loss:.4g}" if res.train_loss is not None else ""
    stages = [
        StageRecord(
            f"train ({res.kind})",
            "completed",
            time.perf_counter() - t0,
            f"{res.steps_completed} steps{loss_note}",
        )
    ]
    gate, heldout_block, outcomes = _build_specialist_gate(recipe, kind, run_dir, res)
    (run_dir / BASELINE_MEASUREMENTS).write_text(
        json.dumps(
            {
                "eval_mode": "fast",
                "kind": kind,
                "bundle_manifest_sha256": res.bundle_manifest_sha256,
                "heldout": None
                if res.baseline_heldout is None
                else {
                    "metric": res.baseline_heldout.metric,
                    "values": list(res.baseline_heldout.values),
                },
                "report_fold": res.eval_report.get("report_fold") if kind == "router" else None,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    (run_dir / FINAL_MEASUREMENTS).write_text(
        json.dumps(
            {
                "eval_mode": "fast",
                "kind": kind,
                "bundle_manifest_sha256": res.bundle_manifest_sha256,
                "eval_report": res.eval_report,
                "heldout": None
                if res.trained_heldout is None
                else {
                    "metric": res.trained_heldout.metric,
                    "values": list(res.trained_heldout.values),
                },
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    export = _export_specialist_artifact(recipe, gate, run_dir, res)
    stages.append(StageRecord("export + ship-gate", gate.status, 0.0, gate.reason))
    ev = _fast_evidence(
        run_dir,
        gate=gate,
        numerics={"method": res.kind, "bundle_manifest_sha256": res.bundle_manifest_sha256},
        heldout=heldout_block,
        final_scores={},
        dataset=recipe.transform.dataset,
    ) + _specialist_bundle_evidence(run_dir, res)
    doc = build_receipt(
        recipe=recipe,
        config=recipe_config_dict(recipe),
        outcomes=outcomes,
        gate=gate,
        stages=[s.as_dict() for s in stages],
        evidence=ev,
        export=export,
        training=res.training_summary,
        heldout=heldout_block,
        data=_data_block(recipe, advisory=split_advisory),
        pre_flight=_pre_flight_record(recipe, run_dir),
    )
    doc["eval_mode"] = "fast"
    doc["bundle_manifest_sha256"] = (
        export.get("bundle_manifest_sha256") or res.bundle_manifest_sha256
    )
    if getattr(recipe.transform, "acl_scope", None):
        doc["acl_scope"] = str(recipe.transform.acl_scope)
    if split_advisory is not None:
        doc["split_advisory"] = split_advisory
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
