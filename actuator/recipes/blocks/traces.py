"""Trace processing and sleep-distillation blocks: trace_repair, trace_sft, skillopt_sleep."""

from __future__ import annotations

import contextlib
import importlib.util
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.blocks.train_step import (
    execute_training_step,
    finalize_weight_training_artifact,
)
from actuator.recipes.pipeline.runtime import StepRunState
from actuator.recipes.pipeline.types import EXIT_OK, _extract_pinned_base_ref, _write_json_atomic
from actuator.recipes.pipeline.validate import _compile_pipeline_step_recipe
from actuator.recipes.pipeline.vllm_client import (
    _bootstrap_editable_surface,
    _resolve_reflection_lm_config,
)
from actuator.recipes.stages import (
    StepSpec,
    acl_allows_target,
    intersect_acl_scopes,
    is_public_acl_scope,
    validate_acl_scope,
)


def _is_prompt_completion_jsonl(path: Path) -> bool:
    if not path.is_file() or path.suffix.lower() != ".jsonl":
        return False
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    row = json.loads(s)
                    return (
                        isinstance(row, Mapping)
                        and "prompt" in row
                        and "completion" in row
                        and "messages" not in row
                    )
    except (OSError, ValueError):
        return False
    return False


def _enforce_jsonl_acl_and_eligibility(
    path: Path, *, require_weight_eligible: bool = True, allow_public_without_flag: bool = True
) -> str | None:
    scopes: list[str] = []
    ineligible = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            if not isinstance(row, Mapping):
                continue
            scope: str | None = None
            raw_scope = row.get("acl_scope")
            if raw_scope is not None:
                try:
                    scope = validate_acl_scope(str(raw_scope))
                except ValueError as exc:
                    raise ActuatorRefusal(str(exc), code="refused") from None
                scopes.append(scope)
            if require_weight_eligible and not bool(row.get("weight_eligible", False)):
                if not (
                    allow_public_without_flag and scope is not None and is_public_acl_scope(scope)
                ):
                    ineligible += 1
    if ineligible:
        raise ActuatorRefusal(
            (
                f"Refusing trace_sft on {ineligible} non-public row(s) in {path} missing "
                "weight_eligible=True."
            ),
            code="refused",
            facts={"ineligible_count": ineligible, "path": str(path)},
        )
    if scopes:
        shared = intersect_acl_scopes(scopes)
        if shared is None:
            raise ActuatorRefusal(
                (
                    "Refusing trace_sft on mixed incompatible ACL scopes ("
                    f"{', '.join(sorted(set(scopes)))}) in {path}."
                ),
                code="refused",
                facts={"acl_scopes": sorted(set(scopes)), "path": str(path)},
            )
        return shared
    return None


def _validated_target_acl(state: StepRunState, step: StepSpec) -> str:
    try:
        return validate_acl_scope(
            str(
                step.config.get("target_acl_scope")
                or step.config.get("output_acl_scope")
                or state.pipeline.effective_acl_scope(step)
            )
        )
    except ValueError as exc:
        raise ActuatorRefusal(str(exc), code="refused") from None


def run_trace_repair(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    from actuator.harness.trace_repair import (
        DEFAULT_CONTINUATIONS,
        DEFAULT_MIN_PASSES,
        MAX_PASSING_CAP,
        MAX_REPAIRED_CAP,
        TraceRepairConfig,
        build_trace_repair_dataset,
    )
    from actuator.harness.traces import load_traces

    trace_src = (
        state.resolve_artifact_path(step, "traces", "traces")
        or step.config.get("traces")
        or step.config.get("dataset")
        or step.config.get("source")
    )
    if trace_src is None or not str(trace_src).strip():
        raise ActuatorRefusal(
            (
                f"Step {step.id!r} (trace_repair) requires a trace source via inputs.traces "
                "or config.traces."
            ),
            code="refused",
        )
    trace_fmt = str(step.config.get("trace_format") or step.config.get("format") or "auto")
    default_acl = str(
        step.config.get("source_acl_scope")
        or step.config.get("data_acl_scope")
        or step.config.get("dataset_acl_scope")
        or state.pipeline.effective_acl_scope(step)
    )
    loaded = load_traces(
        Path(str(trace_src)).expanduser(),
        format=trace_fmt,
        acl_scope=default_acl,
        weight_eligible=bool(step.config.get("weight_eligible", False)),
    )
    target_acl = _validated_target_acl(state, step)
    if loaded:
        try:
            acls = [validate_acl_scope(t.acl_scope) for t in loaded]
        except ValueError as exc:
            raise ActuatorRefusal(str(exc), code="refused") from None
        pre_acl = intersect_acl_scopes(acls)
        if pre_acl is None:
            raise ActuatorRefusal(
                (
                    f"Refusing trace_repair step {step.id!r}: incompatible ACL scopes ("
                    f"{', '.join(sorted(set(acls)))})."
                ),
                code="refused",
                facts={"acl_scopes": sorted(set(acls))},
            )
        if not acl_allows_target(pre_acl, target_acl):
            raise ActuatorRefusal(
                (
                    f"Refusing trace_repair step {step.id!r}: trace ACL {pre_acl!r} cannot be "
                    f"widened to {target_acl!r}."
                ),
                code="refused",
                facts={"data_acl_scope": pre_acl, "target_acl_scope": target_acl},
            )
    refl_cfg = _resolve_reflection_lm_config(
        step.config,
        reflection_model=state.reflection_model,
        reflection_api_base=state.reflection_api_base,
    )
    vm_raw = str(step.config.get("verification_mode") or "verified").strip()
    ps_raw = str(step.config.get("passing_turn_strategy") or "last").strip()
    repair_cfg = TraceRepairConfig(
        max_repaired=int(step.config.get("max_repaired", MAX_REPAIRED_CAP)),
        max_passing=int(step.config.get("max_passing", MAX_PASSING_CAP)),
        n_continuations=int(step.config.get("n_continuations", DEFAULT_CONTINUATIONS)),
        min_passes=int(step.config.get("min_passes", DEFAULT_MIN_PASSES)),
        verification_mode="unverified_offline" if vm_raw == "unverified_offline" else vm_raw,
        require_weight_eligible=bool(step.config.get("require_weight_eligible", True)),
        allow_public_without_flag=bool(step.config.get("allow_public_without_flag", True)),
        passing_turn_strategy="random" if ps_raw == "random" else ps_raw,
        seed=int(step.config.get("seed", state.pipeline.run.seed)),
        reflection_lm=refl_cfg,
        max_reflection_calls=int(step.config["max_reflection_calls"])
        if step.config.get("max_reflection_calls") is not None
        else None,
        max_wall_seconds=float(step.config["max_wall_seconds"])
        if step.config.get("max_wall_seconds") is not None
        else None,
    )
    out_jsonl = (
        Path(str(step.config["out"])).expanduser()
        if step.config.get("out")
        else step_dir / "trace_repair.jsonl"
    )
    summary = build_trace_repair_dataset(
        loaded,
        out_jsonl,
        config=repair_cfg,
        continuation_verifier=state.continuation_verifier,
        rewriter_fn=state.rewriter_fn,
        reflection_lm_fn=state.reflection_lm_fn,
    )
    eff_acl = validate_acl_scope(summary.effective_acl_scope)
    if not acl_allows_target(eff_acl, target_acl):
        with contextlib.suppress(OSError):
            summary.out_path.unlink()
        raise ActuatorRefusal(
            (
                f"Refusing trace_repair step {step.id!r}: repaired dataset ACL {eff_acl!r} "
                f"cannot be widened to {target_acl!r}."
            ),
            code="refused",
            facts={"data_acl_scope": eff_acl, "target_acl_scope": target_acl},
        )
    manifest = {
        **summary.to_dict(),
        "step_id": step.id,
        "source": str(trace_src),
        "trace_format": trace_fmt,
        "input_trace_count": len(loaded),
    }
    _write_json_atomic(step_dir / "trace_repair_manifest.json", manifest)
    state.artifacts[(step.id, "traces")] = summary.out_path
    state.objects[(step.id, "traces")] = summary
    state.complete_step(
        step,
        step_dir,
        artifact_kind="traces",
        artifact_path=summary.out_path,
        metrics=manifest,
        detail=f"repaired={summary.repaired_count} passing={summary.passing_count}",
    )


def _prepare_trace_sft_jsonl(
    state: StepRunState, step: StepSpec, step_dir: Path, target_acl: str
) -> tuple[Path, str, str, dict[str, Any]]:
    from actuator.data import rows as data_rows
    from actuator.harness.traces import export_trace_sft_jsonl, load_traces

    up_obj = state.resolve_input(step, "traces", "traces")
    raw_src = (
        state.resolve_artifact_path(step, "traces", "traces")
        or step.config.get("traces")
        or step.config.get("dataset")
        or step.config.get("source")
        or ((step.recipe or {}).get("transform") or {}).get("dataset")
    )
    if raw_src is None or not str(raw_src).strip():
        raise ActuatorRefusal(
            f"Step {step.id!r} (trace_sft) requires a trace or repaired JSONL dataset.",
            code="refused",
        )
    src_path = Path(str(raw_src)).expanduser()
    req_elig = bool(step.config.get("require_weight_eligible", True))
    allow_pub = bool(step.config.get("allow_public_without_flag", True))
    is_pc = (
        hasattr(up_obj, "repaired_count") and hasattr(up_obj, "out_path")
    ) or _is_prompt_completion_jsonl(src_path)
    if is_pc:
        sft_p = Path(up_obj.out_path) if hasattr(up_obj, "out_path") else src_path
        validated = data_rows.validate(sft_p, kind="sft")
        if validated.shape != "prompt-completion":
            raise ActuatorRefusal(
                (
                    f"Step {step.id!r} (trace_sft) expected prompt-completion rows in {sft_p}"
                    f", got {validated.shape!r}."
                ),
                code="refused",
            )
        shared = _enforce_jsonl_acl_and_eligibility(
            sft_p, require_weight_eligible=req_elig, allow_public_without_flag=allow_pub
        )
        raw_eff = (
            shared
            or getattr(up_obj, "effective_acl_scope", None)
            or step.config.get("source_acl_scope")
            or step.config.get("data_acl_scope")
            or step.config.get("dataset_acl_scope")
            or target_acl
        )
        try:
            eff_acl = validate_acl_scope(str(raw_eff))
        except ValueError as exc:
            raise ActuatorRefusal(str(exc), code="refused") from None
        if not acl_allows_target(eff_acl, target_acl):
            raise ActuatorRefusal(
                (
                    f"Refusing trace_sft step {step.id!r}: ACL {eff_acl!r} cannot be widened "
                    f"to {target_acl!r}."
                ),
                code="refused",
                facts={"data_acl_scope": eff_acl, "target_acl_scope": target_acl},
            )
        return (
            sft_p,
            validated.shape,
            eff_acl,
            {
                "dataset_shape": validated.shape,
                "row_count": len(validated.rows),
                "effective_acl_scope": eff_acl,
            },
        )
    fmt = str(step.config.get("trace_format") or step.config.get("format") or "auto")
    def_acl = str(
        step.config.get("source_acl_scope")
        or step.config.get("data_acl_scope")
        or step.config.get("dataset_acl_scope")
        or target_acl
    )
    raw_traces = load_traces(
        src_path,
        format=fmt,
        acl_scope=def_acl,
        weight_eligible=bool(step.config.get("weight_eligible", False)),
    )
    exp = export_trace_sft_jsonl(
        raw_traces,
        step_dir / "trace_sft.jsonl",
        include_failed=bool(step.config.get("include_failed", False)),
        require_weight_eligible=req_elig,
        allow_public_without_flag=allow_pub,
    )
    try:
        eff_acl = validate_acl_scope(exp.effective_acl_scope)
    except ValueError as exc:
        raise ActuatorRefusal(str(exc), code="refused") from None
    if not acl_allows_target(eff_acl, target_acl):
        with contextlib.suppress(OSError):
            exp.out_path.unlink()
        raise ActuatorRefusal(
            (
                f"Refusing trace_sft step {step.id!r}: trace ACL {eff_acl!r} cannot be "
                f"widened to {target_acl!r}."
            ),
            code="refused",
            facts={"data_acl_scope": eff_acl, "target_acl_scope": target_acl},
        )
    validated = data_rows.validate(exp.out_path, kind="sft")
    return (
        exp.out_path,
        validated.shape,
        eff_acl,
        {
            **exp.to_dict(),
            "dataset_shape": validated.shape,
            "row_count": len(validated.rows),
            "effective_acl_scope": eff_acl,
        },
    )


def run_trace_sft(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    from actuator.recipes.hardware import detect as detect_hw

    target_acl = _validated_target_acl(state, step)
    sft_jsonl, shape, eff_data_acl, export_meta = _prepare_trace_sft_jsonl(
        state, step, step_dir, target_acl
    )
    body = dict(step.recipe or {})
    tf = {
        **dict(body.get("transform") or {}),
        "kind": "sft",
        "dataset": str(sft_jsonl),
        "acl_scope": eff_data_acl,
    }
    tr = dict(body.get("training") or {})
    if shape == "prompt-completion":
        tr["assistant_only_loss"] = False
    if (
        "engine" not in tr
        and not step.config.get("engine")
        and detect_hw().kind == "mps"
        and importlib.util.find_spec("mlx_lm") is not None
        and not body.get("control")
        and not bool((body.get("eval") or {}).get("canary"))
        and not tr.get("select_best")
    ):
        tr["engine"] = "mlx"
    body["transform"] = tf
    if tr:
        body["training"] = tr
    body.setdefault("budget", {"epochs": 1})
    sft_step = step.model_copy(update={"recipe": body})
    prev_ids = state.prev_step_ids()
    state.assert_training_inputs_consumed(step, prev_ids)
    init_ad = state.resolve_artifact_path(step, "adapter", "adapter")
    m_ov, used_ext = state.resolve_training_model_override(sft_step)
    acls = state.collect_input_acl_sources(step, prev_ids)
    if not used_ext and m_ov is not None and state.latest_16bit_acl:
        acls.append(("latest_16bit", state.latest_16bit_acl))
    eff_acl = state.enforce_consumed_acls(step, target_acl, acls)
    compiled = _compile_pipeline_step_recipe(
        state.pipeline,
        sft_step,
        parent_out=state.run_dir,
        init_adapter_path=str(init_ad) if init_ad else None,
        model_override=m_ov,
    )
    rev = (
        str(compiled.model_args.get("revision"))
        if isinstance(compiled.model_args, Mapping) and compiled.model_args.get("revision")
        else None
    )
    state.pipeline_ctx.capture_initial_baseline(compiled.model, revision=rev)
    sub = execute_training_step(
        compiled,
        step_dir,
        step_executor=state.step_executor,
        shared_vllm_url=None,
        gpus=state.gpus,
        verbose=state.verbose,
    )
    final_p, art_kind, retained = finalize_weight_training_artifact(
        compiled, sft_step, step_dir, sub
    )
    state.pipeline_ctx.pin_initial_baseline(
        _extract_pinned_base_ref(
            adapter_dir=retained,
            receipt=sub.receipt,
            fallback_model=compiled.model,
            fallback_revision=rev,
        )
    )
    if sub.exit_code == EXIT_OK and final_p is not None:
        state.record_weight_artifact(
            step,
            final_p,
            art_kind,
            acl_scope=eff_acl,
            training_run_dir=step_dir,
            retained_peft=retained,
        )
    metrics = {"verdict": sub.verdict, "exit_code": sub.exit_code, **export_meta}
    if sub.exit_code != EXIT_OK:
        state.fail_and_skip_remaining(
            step,
            step_dir,
            error=f"Training step {step.id!r} exited with code {sub.exit_code}.",
            artifact_kind=art_kind,
            artifact_path=final_p,
            receipt_path=sub.receipt_path,
            metrics=metrics,
            stage_status=sub.verdict,
        )
        return
    state.complete_step(
        step,
        step_dir,
        artifact_kind=art_kind,
        artifact_path=final_p,
        receipt_path=sub.receipt_path,
        metrics=metrics,
        stage_status=sub.verdict,
    )


def _resolve_sleep_split(
    state: StepRunState, step: StepSpec, trace_src: Any, traces: list[Any], proposal_only: bool
) -> Any:
    from actuator.harness.contracts import MDEEstimate, QualifiedTaskSplit
    from actuator.harness.qualify import compute_split_digest

    split_in = state.resolve_split_input(step) or state.split_obj
    if isinstance(split_in, Path) and split_in.is_file():
        return QualifiedTaskSplit.from_dict(json.loads(split_in.read_text(encoding="utf-8")))
    if split_in is not None:
        return split_in
    if step.config.get("split"):
        sp = Path(str(step.config["split"])).expanduser()
        if sp.is_file():
            return QualifiedTaskSplit.from_dict(json.loads(sp.read_text(encoding="utf-8")))
    if any(step.config.get(k) is not None for k in ("train_ids", "dev_ids", "test_ids")):
        tr, dv, te = (
            tuple(str(x) for x in (step.config.get(k) or ()))
            for k in ("train_ids", "dev_ids", "test_ids")
        )
        return QualifiedTaskSplit(
            dataset=str(trace_src),
            harness_name=str(step.config.get("harness") or state.pipeline.harness or "offline"),
            base_model=str(step.config.get("model") or state.pipeline.model or "offline"),
            train_ids=tr,
            dev_ids=dv,
            test_ids=te,
            all_fail_ids=(),
            all_pass_ids=(),
            family_map={},
            median_passing_tool_calls={},
            split_digests={
                "train": compute_split_digest(tr),
                "dev": compute_split_digest(dv),
                "test": compute_split_digest(te),
            },
            mde=MDEEstimate(
                n_test=len(te),
                k_attempts=1,
                estimated_task_sd=0.0,
                mde_95=1.0,
                recommended_k=3,
                sufficient_power=False,
                note="offline SkillOpt-Sleep split",
            ),
        )
    if proposal_only:
        tr = tuple(sorted({t.task_id for t in traces if t.task_id}))
        return QualifiedTaskSplit(
            dataset=str(trace_src),
            harness_name=str(step.config.get("harness") or state.pipeline.harness or "offline"),
            base_model=str(step.config.get("model") or state.pipeline.model or "offline"),
            train_ids=tr,
            dev_ids=(),
            test_ids=(),
            all_fail_ids=(),
            all_pass_ids=(),
            family_map={},
            median_passing_tool_calls={},
            split_digests={
                "train": compute_split_digest(tr),
                "dev": compute_split_digest(()),
                "test": compute_split_digest(()),
            },
            mde=MDEEstimate(
                n_test=0,
                k_attempts=1,
                estimated_task_sd=0.0,
                mde_95=1.0,
                recommended_k=3,
                sufficient_power=False,
                note="proposal-only offline SkillOpt-Sleep split",
            ),
        )
    raise ActuatorRefusal(
        (
            f"Step {step.id!r} (skillopt_sleep) requires a qualified_split input (or "
            "proposal_only=True)."
        ),
        code="refused",
    )


def run_skillopt_sleep(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    from actuator.eval.stats import ALPHA
    from actuator.harness.contracts import HarnessSurface
    from actuator.harness.refine import DEFAULT_SKILL_MAX_TOKENS, DEFAULT_SKILL_MIN_TOKENS
    from actuator.harness.skillopt_sleep import (
        SkillOptSleepConfig,
        run_skillopt_sleep as _run_sleep,
    )
    from actuator.harness.traces import load_traces

    trace_src = (
        state.resolve_artifact_path(step, "traces", "traces")
        or step.config.get("traces")
        or step.config.get("dataset")
        or step.config.get("source")
    )
    if trace_src is None or not str(trace_src).strip():
        raise ActuatorRefusal(
            (
                f"Step {step.id!r} (skillopt_sleep) requires a trace source via inputs.traces "
                "or config.traces."
            ),
            code="refused",
        )
    traces = load_traces(
        Path(str(trace_src)).expanduser(),
        format=str(step.config.get("trace_format") or step.config.get("format") or "auto"),
        acl_scope=str(
            step.config.get("source_acl_scope")
            or step.config.get("data_acl_scope")
            or state.pipeline.effective_acl_scope(step)
        ),
        weight_eligible=bool(step.config.get("weight_eligible", False)),
    )
    proposal_only = bool(step.config.get("proposal_only", False))
    split_in = _resolve_sleep_split(state, step, trace_src, traces, proposal_only)
    allowlisted = tuple(
        step.config.get("editable_paths") or step.config.get("allowlisted_paths") or ("skills",)
    )
    if step.config.get("editable_root"):
        ed_root = Path(str(step.config["editable_root"])).expanduser().resolve()
    else:
        ed_root = _bootstrap_editable_surface(step_dir, allowlisted)
        (ed_root / "skills").mkdir(parents=True, exist_ok=True)
    if step.config.get("readonly_floor_paths"):
        floor_paths = tuple(str(p) for p in step.config["readonly_floor_paths"])
    else:
        floor_split = step_dir / "floor_split.json"
        _write_json_atomic(floor_split, split_in.to_dict())
        floor_paths = (str(floor_split),)
    surface = HarnessSurface(
        editable_root=ed_root, allowlisted_paths=allowlisted, readonly_floor_paths=floor_paths
    )
    raw_bench = step.config.get("benchmark_names") or ()
    cfg = SkillOptSleepConfig(
        skill_relative_path=str(
            step.config.get("skill_relative_path") or "skills/harness_skill.md"
        ),
        skill_min_tokens=int(step.config.get("skill_min_tokens", DEFAULT_SKILL_MIN_TOKENS)),
        skill_max_tokens=int(
            step.config.get(
                "skill_max_tokens", step.config.get("skill_token_budget", DEFAULT_SKILL_MAX_TOKENS)
            )
        ),
        max_clusters=int(step.config.get("max_clusters", 8)),
        min_cluster_size=int(step.config.get("min_cluster_size", 1)),
        max_iterations=int(step.config.get("max_iterations", 3)),
        max_reflection_calls=int(step.config.get("max_reflection_calls", 10)),
        max_wall_seconds=float(step.config.get("max_wall_seconds", 600.0)),
        baseline_noise_repeats=int(step.config.get("baseline_noise_repeats", 1)),
        min_noise_floor=float(step.config.get("min_noise_floor", 0.0)),
        target_acl_scope=str(
            step.config.get("target_acl_scope") or state.pipeline.effective_acl_scope(step)
        ),
        allow_private_skills=bool(step.config.get("allow_private_skills", False)),
        require_weight_eligible=bool(step.config.get("require_weight_eligible", False)),
        allow_public_without_flag=bool(step.config.get("allow_public_without_flag", True)),
        proposal_only=proposal_only,
        require_statistical_significance=bool(
            step.config.get("require_statistical_significance", True)
        ),
        has_deterministic_verifier=bool(step.config.get("has_deterministic_verifier", True)),
        alpha=float(step.config.get("alpha", ALPHA)),
        reflection_lm=_resolve_reflection_lm_config(
            step.config,
            reflection_model=state.reflection_model,
            reflection_api_base=state.reflection_api_base,
        ),
        benchmark_names=(str(raw_bench),)
        if isinstance(raw_bench, str)
        else tuple(str(b) for b in raw_bench),
    )
    res = _run_sleep(
        traces=traces,
        surface=surface,
        split=split_in,
        out_dir=step_dir,
        config=cfg,
        semantic_floor_guard=state.semantic_floor_guard,
        dev_evaluator=state.dev_evaluator,
        proposer_fn=state.proposer_fn,
        reflection_lm_fn=state.reflection_lm_fn,
    )
    report_p = step_dir / "sleep_report.json"
    _write_json_atomic(report_p, res.to_dict())
    patch = res.artifact
    state.objects[(step.id, "harness_patch")] = patch
    if res.promoted and patch.patch_dir.is_dir():
        state.latest_harness_patch = patch
        state.artifacts[(step.id, "harness_patch")] = patch.patch_dir
        art_p = patch.patch_dir
    else:
        art_p = report_p
    stage_st = "promoted" if res.promoted else ("proposal_only" if proposal_only else "unchanged")
    state.complete_step(
        step,
        step_dir,
        artifact_kind="harness_patch",
        artifact_path=art_p,
        metrics=res.to_dict(),
        stage_status=stage_st,
        detail=patch.reason,
    )
