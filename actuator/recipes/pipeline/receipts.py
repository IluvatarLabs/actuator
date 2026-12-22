"""Pipeline delivery promotion, promoted-eval gate aggregation, and parent receipt sealing."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import shutil
import sys
import types
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.audit.evidence import EvidenceBundle, bundle_for, digest_file
from actuator.audit.receipt import build_receipt
from actuator.errors import ActuatorRefusal
from actuator.recipes.pipeline._receipts_gates import (
    _coerce_pos_int,
    _collect_receipt_artifacts,
    _evaluate_promoted_eval_gate as _evaluate_promoted_eval_gate,
    _read_json_mapping,
    _resolve_pipeline_gate,
)
from actuator.recipes.pipeline._receipts_provenance import (
    _PERSISTED_RUN_OPTIONS as _PERSISTED_RUN_OPTIONS,
    _PIPELINE_OPTIONS_FILE as _PIPELINE_OPTIONS_FILE,
    _build_coopt_eval_state as _build_coopt_eval_state,
    _canonicalize_pctx_paths as _canonicalize_pctx_paths,
    _canonicalize_run_path as _canonicalize_run_path,
    _resolved_endpoint_identity as _resolved_endpoint_identity,
    _stage_resumed_step_evidence as _stage_resumed_step_evidence,
    _step_config_digest as _step_config_digest,
    _step_provenance_entry as _step_provenance_entry,
    is_verified_unchanged_coopt_patch as is_verified_unchanged_coopt_patch,
    load_effective_pipeline_options as load_effective_pipeline_options,
)
from actuator.recipes.pipeline._receipts_resume import (
    _apply_typed_step_state as _apply_typed_step_state,
    _eval_measurement_resume_fields as _eval_measurement_resume_fields,
    _load_hygiene_report as _load_hygiene_report,
    _verify_completed_step as _verify_completed_step,
)
from actuator.recipes.pipeline.types import (
    EXIT_BLOCKED,
    EXIT_OK,
    EXPORT_ADAPTER_DIR,
    StageRecord,
    _write_json_atomic,
)
from actuator.recipes.pipeline.validate import (
    _compile_pipeline_step_recipe,
    _step_uses_acl_filter_placeholder,
    _step_uses_company_brain_placeholder,
    _step_uses_company_brain_skills_placeholder,
    _step_uses_task_synth_placeholder,
)
from actuator.recipes.pipeline.vllm_client import harness_runnable_refusal
from actuator.recipes.stages import (
    TRAINING_RECIPE_KINDS,
    PipelineRecipe,
    StepExecutionResult,
    StepSpec,
)


def _normalize_brain_scope(raw: str) -> str:
    cleaned = str(raw).strip()
    return (
        "org:public" if cleaned == "org" else ("public:public" if cleaned == "public" else cleaned)
    )


def _attach_receipt_to_bundle(bundle_dir: Path, receipt_path: Path) -> None:
    manifest_path = bundle_dir / "bundle_manifest.json"
    if not (bundle_dir.is_dir() and manifest_path.is_file() and receipt_path.is_file()):
        return
    shutil.copyfile(receipt_path, bundle_dir / "receipt.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        return
    from actuator.adapters.specialist.policy import BUNDLE_MANIFEST_SCHEMA

    existing = manifest.get("files")
    is_spec = (
        manifest.get("schema") == BUNDLE_MANIFEST_SCHEMA
        or manifest.get("kind") in ("cartridge", "decision", "router", "reward_head")
        or (
            isinstance(existing, Mapping)
            and bool(existing)
            and all(isinstance(v, str) for v in existing.values())
        )
    )
    hashed = {
        p.relative_to(bundle_dir).as_posix(): (
            digest_file(p).removeprefix("sha256:"),
            p.stat().st_size,
        )
        for p in sorted(x for x in bundle_dir.rglob("*") if x.is_file() and x != manifest_path)
    }
    if is_spec:
        manifest.update(
            has_receipt=True,
            receipt_file="receipt.json",
            files={k: sha for k, (sha, _) in hashed.items()},
        )
        _write_json_atomic(manifest_path, manifest)
        if manifest.get("kind") == "cartridge":
            from actuator.adapters.specialist.cartridge import verify_cartridge_bundle

            verify_cartridge_bundle(bundle_dir)
        return
    digests = {k: {"sha256": sha, "bytes": sz} for k, (sha, sz) in hashed.items()}
    manifest.update(
        has_receipt=True,
        files=digests,
        bundle_sha256=hashlib.sha256(
            json.dumps(digests, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    )
    _write_json_atomic(manifest_path, manifest)


def _promote_pipeline_delivery(
    delivery: StepSpec, result: StepExecutionResult | None, run_dir: Path
) -> tuple[Path | None, str]:
    if result is None or result.status != "ok" or result.artifact_path is None:
        return None, result.artifact_kind if (result and result.artifact_kind) else "bundle"
    src = Path(result.artifact_path)
    kind = str(result.artifact_kind or delivery.kind)
    if not src.exists():
        return None, kind

    def _copy_dir(dst: Path) -> Path:
        if src.resolve() != dst.resolve():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        return dst

    if kind == "cartridge_bundle" and src.is_dir():
        from actuator.adapters.specialist.cartridge import verify_cartridge_bundle

        dst = _copy_dir(run_dir / "cartridge_bundle")
        verify_cartridge_bundle(dst)
        return dst, "cartridge_bundle"
    if kind == "bundle" and src.is_dir():
        dst = _copy_dir(run_dir / "bundle")
        mf = _read_json_mapping(dst / "bundle_manifest.json")
        if mf is not None and mf.get("artifact_kind"):
            kind = str(mf["artifact_kind"])
        return dst, kind
    if kind == "harness_patch":
        if not src.is_dir():
            return None, "harness_patch"
        dst = run_dir / "harness_patch"
        if src.resolve() != dst.resolve():
            from actuator.eval.harness_verdict import copy_tree_resolved_safe

            if dst.exists():
                shutil.rmtree(dst)
            copy_tree_resolved_safe(src, dst)
        return dst, "harness_patch"
    if kind == "adapter" and src.is_dir():
        return _copy_dir(run_dir / EXPORT_ADAPTER_DIR), "adapter"
    if kind == "merged" and src.is_dir():
        if (src / "adapter_config.json").is_file() and not (src / "config.json").is_file():
            raise ActuatorRefusal(
                (
                    f"Refusing to promote unmerged LoRA adapter directory {src} as 'merged' "
                    "16-bit weights into export-native/. Merge the adapter first."
                ),
                code="compat_conflict",
                facts={"artifact_path": str(src), "artifact_kind": "adapter"},
            )
        return _copy_dir(run_dir / "export-native"), "merged"
    if (
        kind in ("decision_bundle", "router_bundle", "reward_head_bundle", "serving_kit")
        and src.is_dir()
    ):
        return _copy_dir(run_dir / kind), kind

    def _copy_file(dst: Path) -> Path:
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)
        return dst

    if kind in ("gguf", "vllm", "mlx", "torchao"):
        return (
            (_copy_file(run_dir / src.name), kind)
            if src.is_file()
            else ((_copy_dir(run_dir / f"export-{kind}"), kind) if src.is_dir() else (src, kind))
        )
    if kind in ("verdict", "traces") and src.is_file():
        return _copy_file(run_dir / ("verdict.json" if kind == "verdict" else src.name)), kind
    return (src, kind) if src.exists() else (None, kind)


def _build_pipeline_receipt(
    *,
    pipeline: PipelineRecipe,
    run_dir: Path,
    step_results: Sequence[StepExecutionResult],
    stage_records: Sequence[StageRecord],
    **opts: Any,
) -> tuple[dict[str, Any], int]:
    """Assemble a canonical parent ``receipt.json`` via ``actuator.audit.receipt.build_receipt``."""
    from actuator.adapters.specialist.cartridge import resolve_effective_cartridge_steps

    promoted = opts.get("promoted_artifact")
    art_kind = str(opts.get("artifact_kind") or "bundle")
    split_digests = opts.get("split_digests") or {}
    test_reads = int(opts.get("test_reads", 0))
    wall_s = float(opts.get("wall_seconds", 0.0))
    acl = opts.get("effective_acl_scope") or pipeline.acl_scope
    run_root = run_dir.resolve()
    dedup_base, dedup_gate = _collect_receipt_artifacts(step_results, promoted, run_root)
    gate = _resolve_pipeline_gate(pipeline, run_dir, step_results, dedup_base, dedup_gate, opts)
    ev: list[EvidenceBundle] = [
        *(
            [
                bundle_for(
                    "the untouched model's measurement",
                    root=run_dir,
                    artifacts=dedup_base,
                    comparison={"split_digests": dict(split_digests), "test_reads": test_reads},
                )
            ]
            if dedup_base
            else []
        ),
        *(
            [
                bundle_for(
                    "the ship-gate verdict",
                    root=run_dir,
                    artifacts=dedup_gate,
                    comparison={
                        "status": gate.status,
                        "verdict": gate.verdict,
                        "artifact_kind": art_kind,
                        "acl_scope": acl,
                        "test_reads": test_reads,
                    },
                )
            ]
            if dedup_gate
            else []
        ),
    ]
    by_step = {r.step_id: r for r in step_results}
    delivery = pipeline.delivery_step()
    tot_steps = 0
    ds_lbl = None
    env_lbl = None
    for s in pipeline.enabled_steps():
        if ds_lbl is None:
            raw = str(
                s.config.get("dataset") or s.config.get("traces") or s.config.get("source") or ""
            ).strip()
            if raw:
                if raw.startswith(("harbor:", "vf:", "env:")):
                    env_lbl = env_lbl or raw
                else:
                    ds_lbl = raw
        rm = s.recipe if isinstance(s.recipe, Mapping) else {}
        rtf = rm.get("transform") if isinstance(rm.get("transform"), Mapping) else {}
        rb = rm.get("budget") if isinstance(rm.get("budget"), Mapping) else {}
        sm = (
            by_step[s.id].metrics
            if (s.id in by_step and isinstance(by_step[s.id].metrics, Mapping))
            else {}
        )
        if s.kind == "coopt":
            tot_steps += max(
                0,
                (
                    _coerce_pos_int(
                        s.config.get("cycles")
                        if s.config.get("cycles") is not None
                        else s.config.get("max_cycles")
                    )
                    or 2
                )
                * (_coerce_pos_int(s.config.get("weight_steps_per_cycle")) or 50),
            )
        elif str(rtf.get("kind") or s.kind).strip().lower() == "cartridge":
            tot_steps += resolve_effective_cartridge_steps(
                rm, step_config=s.config, steps_completed=sm.get("steps_completed")
            )
        elif rb.get("steps") is not None or s.kind in TRAINING_RECIPE_KINDS:
            tot_steps += (
                _coerce_pos_int(rb.get("steps"))
                or _coerce_pos_int(s.config.get("steps"))
                or _coerce_pos_int(s.config.get("max_steps"))
                or _coerce_pos_int(sm.get("steps_completed"))
                or 0
            )
    proxy = types.SimpleNamespace(
        run=pipeline.run,
        model=pipeline.model or "-",
        transform=types.SimpleNamespace(
            kind=f"pipeline:{delivery.kind}",
            dataset=ds_lbl,
            backend="pipeline",
            reward=None,
            tools=None,
            environment=env_lbl,
        ),
        budget=types.SimpleNamespace(steps=tot_steps),
        compute="local",
        source=pipeline.source,
        named_recipes=None,
        preserve=(),
        evaluation=None,
        objective_leverage=None,
        original_sources={},
        source_sha256=None,
    )
    exp_perf = promoted is not None and promoted.exists() and not gate.blocks_export
    exp_pay: dict[str, Any] = {
        "performed": exp_perf,
        "blocked": bool(gate.blocks_export),
        "path": str(promoted) if exp_perf else None,
        "mode": art_kind,
        "delivery_step": delivery.id,
    }
    if (
        promoted is not None
        and promoted.exists()
        and not (promoted.is_dir() and (promoted / "bundle_manifest.json").is_file())
    ):
        from actuator.actuators.export import inspect_artifact

        if promoted.is_file() or any(p.is_file() for p in promoted.rglob("*")):
            prep = inspect_artifact(promoted, format_name=art_kind)
            if (prep).digest:
                prel = (
                    promoted.resolve().relative_to(run_root).as_posix()
                    if promoted.resolve().is_relative_to(run_root)
                    else promoted.name
                )
                is_ad = art_kind == "adapter" or (
                    promoted.is_dir()
                    and (promoted / "adapter_config.json").is_file()
                    and not (promoted / "config.json").is_file()
                )
                is_mg = not is_ad and (
                    art_kind == "merged"
                    or (promoted.is_dir() and (promoted / "config.json").is_file())
                )
                rk = "adapter" if is_ad else ("merged" if is_mg else art_kind)
                exp_pay.update(
                    artifact_digest=prep.digest,
                    retained_artifacts={
                        prel: {
                            "path": str(promoted),
                            "kind": rk,
                            "sha256": prep.digest,
                            "digest": prep.digest,
                            "held": bool(gate.blocks_export),
                            "blocked": bool(gate.blocks_export),
                        }
                    },
                )
                exp_pay.update(
                    {"digest": prep.digest, "files": list(prep.files)}
                    if exp_perf
                    else {"kept": {"path": str(promoted), "digest": prep.digest}}
                )
                if is_ad:
                    exp_pay.update(adapter_path=str(promoted), adapter_digest=prep.digest)
                elif is_mg:
                    exp_pay.update(merged_path=str(promoted), merged_digest=prep.digest)
    doc = build_receipt(
        recipe=proxy,
        config=pipeline.model_dump(mode="json", exclude_none=True),
        outcomes=(),
        gate=gate,
        stages=[s.as_dict() for s in stage_records],
        evidence=ev,
        export=exp_pay,
        pipeline_steps=step_results,
        harness_verdict=opts.get("verdict"),
        split_digests=split_digests,
        test_reads=test_reads,
        acl_scope=acl,
        artifact_kind=art_kind,
        trained_reasoning=opts.get("trained_reasoning"),
    )
    rw = round(wall_s, 3)
    tb = dict(doc.get("traded") or {})
    tb.update(
        measured=False,
        knobs=list(tb.get("knobs") or []),
        verbs_applied=dict(tb.get("verbs_applied") or {}),
        steps_run=tb.get("steps_run"),
        budget_steps=tot_steps,
        wall_clock_seconds=rw,
        wall_seconds=rw,
        stage_seconds={s.name: round(s.seconds, 3) for s in stage_records},
        artifact_kind=art_kind,
        acl_scope=acl,
    )
    doc["traded"] = tb
    if opts.get("coopt_report") is not None:
        doc["coopt_report"] = opts["coopt_report"].to_dict()
    for opt_k in ("harness_runtime", "company_brain"):
        if opts.get(opt_k):
            doc[opt_k] = dict(opts[opt_k])
    return doc, (
        EXIT_BLOCKED
        if (any(r.status == "failed" for r in step_results) or gate.blocks_export)
        else EXIT_OK
    )


def _pipeline_harness_names(loaded: PipelineRecipe, enabled_steps: Sequence[StepSpec]) -> list[str]:
    from actuator.recipes.stages import is_local_mlx_harness_step

    names: list[str] = []
    for step in enabled_steps:
        if step.kind not in {
            "qualify",
            "harness_refine",
            "coopt",
            "eval_harness",
            "harness_adapter",
        }:
            continue
        raw = step.config.get("harnesses")
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and raw:
            names.extend(str(h).strip() for h in raw if str(h).strip())
        elif step.kind == "harness_adapter" and is_local_mlx_harness_step(
            step, top_harness=loaded.harness
        ):
            exp = step.config.get("harness") or loaded.harness
            if exp and str(exp).strip():
                names.append(str(exp).strip())
        else:
            names.append(str(step.config.get("harness") or loaded.harness or "pi").strip())
    return list(dict.fromkeys(names))


def _refuse_unpinned_harnesses(loaded: PipelineRecipe, enabled_steps: Sequence[StepSpec]) -> None:
    for name in _pipeline_harness_names(loaded, enabled_steps):
        reason = harness_runnable_refusal(name, loaded.harness_versions.get(name))
        if (reason) is not None:
            raise ActuatorRefusal(
                f"{reason} Nothing was run.", code="refused", facts={"harness": name}
            )


def _harness_runtime_record(
    loaded: PipelineRecipe, harnesses: set[str], bridges: Sequence[Any]
) -> dict[str, Any]:
    from actuator.harness.contracts import resolve_harness_version

    versions: dict[str, str] = {}
    for name in sorted(harnesses):
        with contextlib.suppress(ValueError):
            pin = resolve_harness_version(name, loaded.harness_versions.get(name))
            if (pin) is not None:
                versions[name] = pin
    images: dict[str, dict[str, Any]] = {}
    for bridge in bridges:
        for rec in getattr(bridge, "harness_images", ()) or ():
            images.setdefault(str(rec.get("image")), dict(rec))
    return (
        {"versions": versions, "images": [images[k] for k in sorted(images)]}
        if (versions or images)
        else {}
    )


def _pool_multi_harness_splits(
    per_harness: Mapping[str, Any], *, dataset: str, base_model: str, k_attempts: int = 3
) -> Any:
    from actuator.harness.contracts import MDEEstimate, QualifiedTaskSplit
    from actuator.harness.qualify import compute_split_digest

    names = list(per_harness.keys())
    first = next(iter(per_harness.values()))
    test_ids = tuple(first.test_ids)
    train_ids = tuple(sorted({t for s in per_harness.values() for t in s.train_ids}))
    dev_ids = tuple(sorted({t for s in per_harness.values() for t in s.dev_ids}))
    mixed_ids = tuple(sorted({t for s in per_harness.values() for t in s.mixed_ids}))
    af = (
        tuple(sorted(set.intersection(*(set(s.all_fail_ids) for s in per_harness.values()))))
        if per_harness
        else ()
    )
    ap = (
        tuple(sorted(set.intersection(*(set(s.all_pass_ids) for s in per_harness.values()))))
        if per_harness
        else ()
    )
    fmap: dict[str, str] = {}
    tc_acc: dict[str, list[float]] = {}
    for s in per_harness.values():
        fmap.update(s.family_map)
        for fam, med in s.median_passing_tool_calls.items():
            tc_acc.setdefault(fam, []).append(float(med))
    wn, ws = max(
        per_harness.items(),
        key=lambda it: (float(it[1].mde.mde_95), float(it[1].mde.estimated_task_sd)),
    )
    wm = ws.mde
    mde = MDEEstimate(
        n_test=len(test_ids),
        k_attempts=int(wm.k_attempts) if int(wm.k_attempts) > 0 else max(1, k_attempts),
        estimated_task_sd=float(wm.estimated_task_sd),
        mde_95=float(wm.mde_95),
        recommended_k=max(int(s.mde.recommended_k) for s in per_harness.values()),
        sufficient_power=all(bool(s.mde.sufficient_power) for s in per_harness.values()),
        note=f"{wm.note} (conservative max across harnesses: {', '.join(names)}; governing={wn})",
    )
    return QualifiedTaskSplit(
        dataset=dataset,
        harness_name=",".join(names),
        base_model=base_model,
        train_ids=train_ids,
        dev_ids=dev_ids,
        test_ids=test_ids,
        all_fail_ids=af,
        all_pass_ids=ap,
        family_map=dict(sorted(fmap.items())),
        median_passing_tool_calls={
            f: math.fsum(v) / len(v) for f, v in sorted(tc_acc.items()) if v
        },
        split_digests={
            "train": compute_split_digest(train_ids),
            "dev": compute_split_digest(dev_ids),
            "test": compute_split_digest(test_ids),
        },
        mde=mde,
        test_reads=0,
        family_key=str(getattr(first, "family_key", "") or ""),
        mixed_ids=mixed_ids,
    )


def _pipeline_training_effort(
    loaded: PipelineRecipe, enabled_steps: Sequence[StepSpec], run_dir: Path
) -> str | None:
    from actuator.harness.contracts import harness_training_reasoning_effort

    found: dict[str, str | None] = {}
    seen = {"ts": False, "af": False, "cb": False}
    for step in enabled_steps:
        if step.kind in ("task_synth", "acl_filter", "company_brain"):
            seen[{"task_synth": "ts", "acl_filter": "af", "company_brain": "cb"}[step.kind]] = True
            continue
        if not step.recipe or (step.kind != "coopt" and step.kind not in TRAINING_RECIPE_KINDS):
            continue
        compiled = _compile_pipeline_step_recipe(
            loaded,
            step,
            parent_out=run_dir,
            synthesized_tasks_dir=Path("__task_synth__")
            if (seen["ts"] and _step_uses_task_synth_placeholder(step))
            else None,
            acl_filtered_path=Path("__acl_filter__")
            if (seen["af"] and _step_uses_acl_filter_placeholder(step))
            else None,
            company_brain_dataset_path=Path("__company_brain__")
            if (seen["cb"] and _step_uses_company_brain_placeholder(step))
            else None,
            company_brain_skill_cards_dir=Path("__company_brain_skills__")
            if (seen["cb"] and _step_uses_company_brain_skills_placeholder(step))
            else None,
        )
        if step.kind != "coopt" and not (
            compiled.transform.kind == "grpo"
            and (compiled.transform.harness or compiled.transform.harnesses)
        ):
            continue
        found[step.id] = harness_training_reasoning_effort(compiled)
    settings = set(found.values())
    if len(settings) == 1:
        return settings.pop()
    if len(settings) > 1:
        said = ", ".join(f"{sid}: {eff or 'the server default'}" for sid, eff in found.items())
        print(
            (
                f"[actuator] note: the training steps reason at different settings ({said}), "
                "so task selection and harness refinement run at the model server's default."
            ),
            file=sys.stderr,
            flush=True,
        )
    return None
