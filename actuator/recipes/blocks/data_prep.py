"""Stage 0 data preparation blocks: acl_filter, company_brain, task_synth, verifier_hygiene, qualify."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from actuator.recipes.pipeline.receipts import (
    _load_hygiene_report,
    _normalize_brain_scope,
    _pool_multi_harness_splits,
)
from actuator.recipes.pipeline.runtime import StepRunState
from actuator.recipes.pipeline.types import FlowError, _write_json_atomic
from actuator.recipes.pipeline.validate import (
    _step_uses_acl_filter_placeholder,
    _step_uses_company_brain_placeholder,
    _step_uses_task_synth_placeholder,
)
from actuator.recipes.pipeline.vllm_client import (
    _hygiene_unchecked_lines,
    _hygiene_unchecked_refusal,
    _wake_vllm_server,
)
from actuator.recipes.stages import TRAINING_RECIPE_KINDS, StageArtifactRef, StepSpec


def _merge_brain_provenance(
    state: StepRunState,
    *,
    shas: list[str],
    mode: str,
    target_acl: str,
    out_dir_str: str,
    manifest_path: Path,
    store_dir_str: str | None = None,
    overwrite: bool = False,
) -> None:
    prov = state.company_brain_provenance
    state.has_company_brain_provenance = True
    prov["source_doc_shas"] = list(dict.fromkeys([*prov["source_doc_shas"], *shas]))
    if overwrite or prov["mode"] is None:
        prov["mode"] = mode
    if overwrite or prov["target_acl_scope"] is None:
        prov["target_acl_scope"] = target_acl
    if overwrite or prov["out_dir"] is None:
        prov["out_dir"] = out_dir_str
    if store_dir_str is not None:
        prov["store_dir"] = store_dir_str
    resolved = str(manifest_path.resolve())
    if resolved not in prov["manifest_paths"]:
        prov["manifest_paths"].append(resolved)


def run_acl_filter(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    from actuator.company_brain import filter_dataset_by_acl, validate_mode

    dataset_spec = state.resolve_data_file_spec(
        step.config.get("dataset"), step_id=step.id, field_name="dataset"
    )
    if not dataset_spec:
        raise FlowError(f"Step {step.id!r} (acl_filter) requires config.dataset.")
    out_path = (
        Path(str(step.config["out_path"])).expanduser()
        if step.config.get("out_path")
        else step_dir / "acl_filtered.jsonl"
    )
    target_acl = _normalize_brain_scope(
        str(
            step.config.get("target_acl_scope")
            or state.pipeline.effective_acl_scope(step)
            or "org:public"
        )
    )
    raw_src = step.config.get("source_acl_scope")
    src_acl = (
        _normalize_brain_scope(str(raw_src))
        if raw_src is not None and str(raw_src).strip()
        else None
    )
    mode = validate_mode(
        step.config["mode"]
        if ("mode" in step.config and step.config["mode"] is not None)
        else "brightendata"
    )
    raw_cls = step.config.get("allow_classifications")
    allow_cls = (
        tuple(c.strip() for c in raw_cls.split(",") if c.strip())
        if isinstance(raw_cls, str)
        else tuple(str(c).strip() for c in raw_cls if str(c).strip())
        if isinstance(raw_cls, Sequence) and not isinstance(raw_cls, (str, bytes))
        else None
    )
    res = filter_dataset_by_acl(
        dataset_spec,
        out_path,
        target_acl_scope=target_acl,
        source_acl_scope=src_acl,
        mode=mode,
        require_weight_eligible=bool(step.config.get("weight_eligible", True)),
        allow_classifications=allow_cls,
    )
    filtered = Path(str(res.get("out_path") or out_path))
    report = Path(str(res.get("report_path") or (step_dir / "acl_filter_report.json")))
    if not report.is_file():
        report = step_dir / "acl_filter_report.json"
        _write_json_atomic(report, dict(res))
    state.acl_filtered_path = filtered
    state.artifacts[(step.id, "acl_filtered_dataset")] = filtered
    state.objects[(step.id, "acl_filtered_dataset")] = res
    has_consumer = any(
        _step_uses_acl_filter_placeholder(r)
        or any(
            isinstance(ref, StageArtifactRef) and ref.from_step == step.id
            for ref in r.inputs.values()
        )
        for r in state.enabled_steps[state.step_idx + 1 :]
    )
    kept = int(res.get("kept", res.get("kept_rows", 0)))
    dropped = int(res.get("dropped", res.get("dropped_rows", 0)))
    if kept == 0 and has_consumer:
        raise FlowError(
            (
                f"Step {step.id!r} (acl_filter) kept 0 rows for target_acl_scope="
                f"{target_acl!r} (dropped={dropped}); inspect {report}."
            )
        )
    shas = list(
        dict.fromkeys(
            str(s).strip().lower()
            for s in (res.get("source_doc_shas") or ())
            if isinstance(s, str) and s.strip()
        )
    )
    out_dir_str = str(filtered.parent.resolve())
    _merge_brain_provenance(
        state,
        shas=shas,
        mode=mode,
        target_acl=target_acl,
        out_dir_str=out_dir_str,
        manifest_path=report,
    )
    state.step_acl_scopes[step.id] = target_acl
    state.latest_acl_filter_acl = target_acl
    metrics: dict[str, Any] = {
        "kept": kept,
        "dropped": dropped,
        "target_acl_scope": target_acl,
        "mode": mode,
        "source_doc_shas": list(shas),
        "store_dir": None,
        "out_dir": out_dir_str,
        **({"source_acl_scope": src_acl} if src_acl is not None else {}),
    }
    state.complete_step(
        step,
        step_dir,
        artifact_kind="acl_filtered_dataset",
        artifact_path=filtered,
        receipt_path=report,
        metrics=metrics,
        detail=f"kept {kept} row(s), dropped {dropped} for {target_acl}",
    )


def run_company_brain(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    from actuator.company_brain import (
        company_brain_consolidate,
        company_brain_ingest,
        validate_mode,
    )

    store = (
        Path(str(step.config["store"])).expanduser()
        if step.config.get("store")
        else step_dir / "brain_store"
    )
    out_step = (
        Path(str(step.config["out_dir"])).expanduser()
        if step.config.get("out_dir")
        else step_dir / "consolidated"
    )
    mode = validate_mode(
        step.config["mode"]
        if ("mode" in step.config and step.config["mode"] is not None)
        else "brightendata"
    )
    target_acl = _normalize_brain_scope(
        str(
            step.config.get("target_acl_scope")
            or state.pipeline.effective_acl_scope(step)
            or "org:public"
        )
    )
    raw_src = step.config.get("source_acl_scope")
    src_acl = (
        _normalize_brain_scope(str(raw_src))
        if raw_src is not None and str(raw_src).strip()
        else None
    )
    ingest_res = None
    source_spec = step.config.get("source") or step.config.get("dataset")
    if source_spec:
        ingest_res = company_brain_ingest(
            store,
            state.resolve_dataset_spec(source_spec),
            acl_scope=src_acl,
            classification=step.config.get("classification"),
            weight_eligible=step.config.get("weight_eligible"),
            scrub_secrets=bool(step.config.get("scrub_secrets", True)),
        )
    cons = company_brain_consolidate(
        store, out_step, mode=mode, target_acl_scope=target_acl, dry_run=False
    )
    rows_p = Path(
        str(
            cons.get("rows_path")
            or cons.get("consolidation_rows_path")
            or (out_step / "consolidation_rows.jsonl")
        )
    )
    mf_p = Path(str(cons.get("manifest_path") or (out_step / "consolidation_manifest.json")))
    if not mf_p.is_file():
        mf_p = step_dir / "consolidation_manifest.json"
        _write_json_atomic(mf_p, dict(cons))
    state.company_brain_dataset_path = rows_p
    state.company_brain_skill_cards_dir = (
        Path(str(cons["skill_cards_dir"])).expanduser() if cons.get("skill_cards_dir") else None
    )
    state.artifacts[(step.id, "company_brain_dataset")] = rows_p
    state.objects[(step.id, "company_brain_dataset")] = cons
    state.step_acl_scopes[step.id] = target_acl
    state.latest_company_brain_acl = target_acl
    has_consumer = any(
        _step_uses_company_brain_placeholder(r)
        or any(
            isinstance(ref, StageArtifactRef) and ref.from_step == step.id
            for ref in r.inputs.values()
        )
        for r in state.enabled_steps[state.step_idx + 1 :]
    )
    eligible = int(
        cons.get(
            "eligible_doc_count",
            cons.get("eligible_rows", cons.get("rows_written", cons.get("eligible_docs", 0))),
        )
    )
    if eligible == 0 and has_consumer:
        raise FlowError(
            (
                f"Step {step.id!r} (company_brain) produced 0 eligible rows for "
                f"target_acl_scope={target_acl!r} (mode={mode!r}); inspect {mf_p}."
            )
        )
    shas = list(
        dict.fromkeys(
            str(s).strip().lower()
            for s in (cons.get("source_doc_shas") or cons.get("eligible_doc_shas") or ())
            if isinstance(s, str) and s.strip()
        )
    )
    store_str = str(Path(str(cons.get("store_dir") or store)).expanduser().resolve())
    out_str = str(Path(str(cons.get("out_dir") or out_step)).expanduser().resolve())
    _merge_brain_provenance(
        state,
        shas=shas,
        mode=mode,
        target_acl=target_acl,
        out_dir_str=out_str,
        store_dir_str=store_str,
        manifest_path=mf_p,
        overwrite=True,
    )
    metrics: dict[str, Any] = {
        "mode": mode,
        "target_acl_scope": target_acl,
        "eligible_doc_count": eligible,
        "store_dir": store_str,
        "out_dir": out_str,
        "source_doc_shas": list(shas),
        **({"source_acl_scope": src_acl} if src_acl is not None else {}),
        **(
            {"ingested": ingest_res.get("ingested", ingest_res.get("docs_ingested", 0))}
            if ingest_res is not None
            else {}
        ),
        **({k: cons[k] for k in ("excluded_doc_count", "estimated_write_tokens") if k in cons}),
    }
    state.complete_step(
        step,
        step_dir,
        artifact_kind="company_brain_dataset",
        artifact_path=rows_p,
        receipt_path=mf_p,
        metrics=metrics,
        detail=f"{eligible} eligible row(s) consolidated ({mode}, {target_acl})",
    )


def run_task_synth(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    from actuator.harness.task_synth import synthesize_tasks

    traces_spec = str(step.config.get("traces") or step.config.get("dataset") or "").strip()
    if not traces_spec:
        raise FlowError(
            f"Step {step.id!r} (task_synth) requires config.traces (or config.dataset)."
        )
    step_out = (
        Path(str(step.config["out_dir"])).expanduser() if step.config.get("out_dir") else step_dir
    )
    raw_fam = step.config.get("families")
    if raw_fam is None:
        families: tuple[str, ...] = ("repair", "build", "extend")
    elif isinstance(raw_fam, str):
        families = (
            ("repair", "build", "extend")
            if raw_fam.strip().lower() == "all"
            else tuple(f.strip() for f in raw_fam.split(",") if f.strip())
        )
    elif isinstance(raw_fam, Sequence):
        families = tuple(str(f).strip() for f in raw_fam if str(f).strip())
    else:
        raise FlowError(f"Step {step.id!r} (task_synth) config.families must be a string or list.")
    verify_mode = str(step.config.get("verify_mode", "static")).strip().lower().replace("-", "_")
    raw_max = step.config.get("max_tasks")
    report = synthesize_tasks(
        traces_spec,
        step_out,
        families=families,
        verify_mode=verify_mode,
        min_mutant_kill_rate=float(step.config.get("min_mutant_kill_rate", 0.5)),
        base_image=str(step.config.get("base_image", "python:3.12-slim")),
        max_tasks=int(raw_max) if raw_max is not None else None,
        require_atif_scan=bool(step.config.get("require_atif_scan", False)),
        enable_atif_scan=bool(step.config.get("enable_atif_scan", True)),
        runner=state.hygiene_runner if verify_mode == "docker" else None,
        allow_task_env=tuple(step.config.get("allow_task_env") or ()),
        verifier_timeout_sec=float(step.config.get("verifier_timeout_sec", 60.0)),
        agent_timeout_sec=float(step.config.get("agent_timeout_sec", 300.0)),
        max_mutants=int(step.config.get("max_mutants", 12)),
    )
    state.synthesized_tasks_dir = Path(report.tasks_dir)
    manifest_p = Path(report.manifest_path)
    state.artifacts[(step.id, "synthesized_tasks")] = state.synthesized_tasks_dir
    state.objects[(step.id, "synthesized_tasks")] = report
    has_consumer = any(
        _step_uses_task_synth_placeholder(r)
        or (
            r.kind in ("verifier_hygiene", "qualify")
            and not str(r.config.get("dataset") or "").strip()
        )
        or any(
            isinstance(ref, StageArtifactRef) and ref.from_step == step.id
            for ref in r.inputs.values()
        )
        for r in state.enabled_steps[state.step_idx + 1 :]
    )
    if len(report.passed_task_ids) == 0 and has_consumer:
        raise FlowError(
            f"Step {step.id!r} (task_synth) produced 0 verified tasks; inspect {manifest_p}."
        )
    metrics = {
        "traces_read": report.traces_read,
        "traces_quarantined": report.traces_quarantined,
        "candidates_built": report.candidates_built,
        "passed_count": len(report.passed_task_ids),
        "quarantined_count": len(report.quarantined_tasks),
        "verify_mode": report.verify_mode,
    }
    state.complete_step(
        step,
        step_dir,
        artifact_kind="synthesized_tasks",
        artifact_path=state.synthesized_tasks_dir,
        receipt_path=manifest_p,
        metrics=metrics,
        detail=(
            f"{len(report.passed_task_ids)} verified of {report.candidates_built} "
            f"candidate(s) ({report.verify_mode})"
        ),
    )


def run_verifier_hygiene(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    from actuator.harness.hygiene import run_verifier_hygiene as _run_hygiene

    dataset_spec = state.resolve_dataset_spec(step.config.get("dataset"))
    if not dataset_spec:
        raise FlowError(f"Step {step.id!r} (verifier_hygiene) requires config.dataset.")
    tdirs = state.get_task_dirs(dataset_spec)
    report = _run_hygiene(
        list(tdirs.values()),
        dataset=dataset_spec,
        runner=state.hygiene_runner,
        out_dir=step_dir,
        allow_task_env=tuple(step.config.get("allow_task_env") or ()),
        min_timeout_sec=float(step.config.get("min_timeout_sec", 10.0)),
        max_concurrent_containers=step.config.get("max_concurrent_containers"),
        use_cache=step.config.get("cache") is not False,
        include_alt_valid=bool(step.config.get("include_alt_valid", False)),
    )
    if report.unchecked:
        for line in _hygiene_unchecked_lines(report):
            print(line, file=sys.stderr, flush=True)
        too_few = _hygiene_unchecked_refusal(report, tdirs)
        if too_few is not None:
            raise too_few
    state.hygiene_report = report
    q_path = step_dir / "quarantined.json"
    state.artifacts[(step.id, "quarantine_report")] = q_path
    state.objects[(step.id, "quarantine_report")] = report
    metrics = {
        "passed_count": len(report.passed_task_ids),
        "quarantined_count": len(report.quarantined),
        "reference_unavailable_count": len(report.reference_unavailable_ids),
        "unchecked_count": len(report.unchecked),
        "checks_total": report.checks_total,
        "checks_cached": report.checks_cached,
        "checks_infra_failed": report.checks_infra_failed,
        "max_concurrent_containers": report.max_concurrent_containers,
    }
    detail = f"{len(report.passed_task_ids)} passed, {len(report.quarantined)} quarantined"
    if report.unchecked:
        detail += f", {len(report.unchecked)} unchecked"
    if report.checks_cached:
        detail += f"; {report.checks_cached}/{report.checks_total} cached"
    state.complete_step(
        step,
        step_dir,
        artifact_kind="quarantine_report",
        artifact_path=q_path,
        metrics=metrics,
        detail=detail,
    )


def _qualify_split_params(
    state: StepRunState, step: StepSpec, k_attempts: int
) -> tuple[int, bool, float, float]:
    raw_gs = step.config.get("group_size")
    if raw_gs is not None:
        group_size = max(2, int(raw_gs))
    else:
        gens = [
            int(
                ((s.recipe or {}).get("trainer_args") or {}).get("num_generations")
                or s.config.get("num_generations")
                or 0
            )
            for s in state.enabled_steps[state.step_idx + 1 :]
            if s.kind in TRAINING_RECIPE_KINDS or s.kind == "coopt"
        ]
        group_size = max(2, max([4, k_attempts, *gens]))
    if step.config.get("keep_all_fail") is not None:
        keep_all_fail = bool(step.config["keep_all_fail"])
    else:
        keep_all_fail = any(
            s.kind in ("harness_refine", "coopt")
            and (
                (
                    isinstance(s.inputs.get("split"), StageArtifactRef)
                    and s.inputs["split"].from_step == step.id
                    and s.inputs["split"].artifact == "qualified_split"
                )
                or "split" not in s.inputs
            )
            for s in state.enabled_steps[state.step_idx + 1 :]
        )
    train_frac = float(step.config.get("train_fraction", step.config.get("train_frac", 0.60)))
    dev_frac = float(step.config.get("dev_fraction", step.config.get("dev_frac", 0.20)))
    raw_tf = step.config.get("test_fraction", step.config.get("test_frac"))
    if raw_tf is not None:
        test_frac = float(raw_tf)
        if test_frac <= 0.0:
            raise FlowError(f"Step {step.id!r} (qualify) requires test_fraction > 0.")
        if abs((train_frac + dev_frac + test_frac) - 1.0) > 1e-3:
            raise FlowError(
                (
                    f"Step {step.id!r} (qualify) split fractions must sum to 1.0 (got "
                    f"{train_frac}, {dev_frac}, {test_frac})."
                )
            )
    return group_size, keep_all_fail, train_frac, dev_frac


def run_qualify(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    from actuator.harness.qualify import qualify_tasks

    q_in = state.resolve_input(step, "quarantine", "quarantine_report") or state.hygiene_report
    if isinstance(q_in, Path):
        q_in = _load_hygiene_report(q_in)
        if q_in is None:
            raise FlowError(
                f"Step {step.id!r} (qualify) received unreadable or invalid quarantine_report."
            )
    q_fb = str(getattr(q_in, "dataset", None) or "").strip() if q_in is not None else ""
    dataset_spec = state.resolve_dataset_spec(step.config.get("dataset"), fallback=q_fb)
    if not dataset_spec:
        raise FlowError(f"Step {step.id!r} (qualify) requires config.dataset.")
    tdirs = state.get_task_dirs(dataset_spec)
    selected = (
        [tdirs[tid] for tid in q_in.passed_task_ids if tid in tdirs]
        if (q_in is not None and hasattr(q_in, "passed_task_ids"))
        else list(tdirs.values())
    )
    if not selected:
        raise FlowError(
            f"Step {step.id!r} (qualify) received 0 passing tasks after verifier hygiene."
        )
    targets = state.harness_targets_for(step, dataset_spec, reasoning_effort=state.pipeline_effort)
    k_attempts = int(step.config.get("k_attempts", step.config.get("k_rollouts", 4)))
    group_size, keep_all_fail, train_frac, dev_frac = _qualify_split_params(state, step, k_attempts)
    runner = state.runner_for(step, step_dir, selected)
    eff_url = state.llm_url_for(step)
    base_model = str(state.pipeline.model or targets[0].model or "base")
    min_mixed = float(step.config.get("min_mixed_prob", 0.25))
    if state.managed_vllm_base is not None:
        _wake_vllm_server(state.managed_vllm_base, sleep_level=state.pipeline_sleep_level)
    q_kw = {
        "base_model": base_model,
        "rollout_runner": runner,
        "llm_url": eff_url,
        "k_rollouts": k_attempts,
        "group_size": group_size,
        "seed": state.pipeline.run.seed,
        "train_frac": train_frac,
        "dev_frac": dev_frac,
        "min_mixed_prob": min_mixed,
        "keep_all_fail": keep_all_fail,
    }
    if len(targets) == 1:
        split = qualify_tasks(selected, harness=targets[0], out_dir=step_dir, **q_kw)
        per_h = {
            targets[0].name: {
                "n_train": len(split.train_ids),
                "n_dev": len(split.dev_ids),
                "n_test": len(split.test_ids),
            }
        }
    else:
        by_h = {}
        for ht in targets:
            sub = step_dir / f"qualify_{ht.name}"
            sub.mkdir(parents=True, exist_ok=True)
            by_h[ht.name] = qualify_tasks(selected, harness=ht, out_dir=sub, **q_kw)
        split = _pool_multi_harness_splits(
            by_h, dataset=dataset_spec, base_model=base_model, k_attempts=k_attempts
        )
        _write_json_atomic(step_dir / "qualified_tasks.json", split.to_dict())
        _write_json_atomic(
            step_dir / "qualified_tasks_by_harness.json", {n: s.to_dict() for n, s in by_h.items()}
        )
        per_h = {
            n: {"n_train": len(s.train_ids), "n_dev": len(s.dev_ids), "n_test": len(s.test_ids)}
            for n, s in by_h.items()
        }
    state.split_obj = split
    state.split_digests = dict(split.split_digests)
    state.test_reads = max(state.test_reads, int(split.test_reads))
    q_path = step_dir / "qualified_tasks.json"
    state.artifacts[(step.id, "qualified_split")] = q_path
    state.objects[(step.id, "qualified_split")] = split
    metrics = {
        "harnesses": [t.name for t in targets],
        "per_harness": per_h,
        "n_train": len(split.train_ids),
        "n_dev": len(split.dev_ids),
        "n_test": len(split.test_ids),
        "n_mixed": len(split.mixed_ids),
        "n_all_fail": len(split.all_fail_ids),
        "n_all_pass": len(split.all_pass_ids),
        "keep_all_fail": keep_all_fail,
        "mde_95": split.mde.mde_95,
        "sufficient_power": split.mde.sufficient_power,
        "family_key": split.family_key,
        "n_families": len(set(split.family_map.values())),
        "max_concurrent_containers": state.rollout_concurrency.get(step.id),
        "reasoning_effort": state.pipeline_effort,
    }
    state.complete_step(
        step,
        step_dir,
        artifact_kind="qualified_split",
        artifact_path=q_path,
        metrics=metrics,
        detail=f"train={len(split.train_ids)} dev={len(split.dev_ids)} test={len(split.test_ids)}",
    )
