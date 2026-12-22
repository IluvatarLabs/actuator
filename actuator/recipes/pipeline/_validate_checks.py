"""Compatibility, platform, check-measurability, and dataset-row pre-spend refusal helpers."""

from __future__ import annotations

import importlib.util
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.data.rows import split_parts
from actuator.errors import ActuatorRefusal
from actuator.eval.spec import (
    CANARY,
    HELDOUT,
    canary_as_check,
    canary_unscored,
    eval_unscored,
    is_pack,
    lm_eval_task,
)
from actuator.recipes.compat import compat_context_for
from actuator.recipes.pipeline.types import (
    _PAIR_KINDS,
    _SFT_ROW_KINDS,
    FlowError,
    _engine,
    refuse_unresumable,
)
from actuator.recipes.schema import ApplianceRecipe
from actuator.recipes.stages import CompatReport, PipelineRecipe


def refuse_incompatible(
    recipe: ApplianceRecipe, *, processes: int | None = None, context: Any = None
) -> Any:
    """Run single-recipe compatibility checks and raise ``FlowError`` on blocking findings."""
    from actuator.recipes.compat import check_recipe_compatibility

    ctx = context if context is not None else compat_context_for(recipe, processes=processes)
    report = check_recipe_compatibility(recipe, context=ctx)
    parts = report.refusal_parts()
    if parts is not None:
        raise FlowError(parts[0], code="incompatible", facts=parts[1], remedies=parts[2])
    return report


def _compat_refusal_from_report(report: CompatReport) -> ActuatorRefusal:
    incompatible = report.incompatible
    lines = ["Recipe compatibility check failed before spending compute:"]
    remedies: list[dict[str, Any]] = []
    for f in incompatible:
        lines.append(f"- [{f.code}] {f.message}{f' Remedy: {f.remedy}' if f.remedy else ''}")
        if f.remedy:
            remedies.append({"code": f.code, "action": f.remedy})
    lines.append("Nothing was run.")
    return ActuatorRefusal(
        "\n".join(lines),
        code=incompatible[0].code if incompatible else "incompatible_recipe",
        facts={"findings": [f.to_dict() for f in incompatible]},
        remedies=tuple(remedies),
    )


def _compat_advisory_lines(report: CompatReport) -> list[str]:
    return [
        f"[{f.level.upper()}] ({f.code}) {f.message}{f' Remedy: {f.remedy}' if f.remedy else ''}"
        for f in (*report.degraded, *report.ordered)
    ]


def _check_compat_and_refuse(
    recipe: ApplianceRecipe | PipelineRecipe,
    *,
    has_reflection_lm: bool = False,
    export_mode: str | None = None,
) -> CompatReport:
    from actuator.recipes.compat import check_compatibility
    from actuator.recipes.hardware import detect

    report = check_compatibility(
        recipe,
        hardware=detect(),
        strict_unshipped=True,
        has_reflection_lm=has_reflection_lm,
        check_task_sets=True,
        export_mode=export_mode,
    )
    if not report.ok:
        raise _compat_refusal_from_report(report)
    return report


def _extract_reward_entries(spec: str | None) -> list[tuple[str, float | None]]:
    if not isinstance(spec, str) or not spec.strip():
        return []
    from actuator.probes.reward import _entries

    try:
        return _entries(spec)
    except ValueError:
        return []


def _run_group_judge_check(
    entry: str,
    *,
    eff_w: float,
    vj: str | None,
    policy_model: str | None,
    has_det: bool,
    advisories: list[str],
) -> None:
    from actuator.probes.group_judge import check_group_judge_compatibility

    report = check_group_judge_compatibility(
        entry,
        efficiency_weight=eff_w,
        verdict_judge_model=vj,
        policy_model=policy_model,
        has_deterministic_verifier=has_det,
    )
    if report.incompatible:
        lines = ["Group judge compatibility check failed before spending compute:"]
        remedies = []
        for f in report.incompatible:
            lines.append(f"- [{f.code}] {f.message}{f' Remedy: {f.remedy}' if f.remedy else ''}")
            if f.remedy:
                remedies.append({"code": f.code, "action": f.remedy})
        lines.append("Nothing was run.")
        raise ActuatorRefusal(
            "\n".join(lines),
            code="incompatible_block",
            facts={"findings": [f.to_dict() for f in report.incompatible]},
            remedies=tuple(remedies),
        )
    advisories.extend(_compat_advisory_lines(report))


def _check_group_judge_refusals(recipe: ApplianceRecipe | PipelineRecipe) -> list[str]:
    advisories: list[str] = []
    if isinstance(recipe, PipelineRecipe):
        vjs: list[str] = []
        for st in recipe.enabled_steps():
            if st.kind in ("eval_harness", "eval_heldout", "eval_safety", "eval_epistemic"):
                vjs.extend(
                    st.config[k].strip()
                    for k in ("judge", "verdict_judge", "judge_model")
                    if isinstance(st.config.get(k), str) and st.config[k].strip()
                )
            if isinstance(st.recipe, Mapping):
                ev = st.recipe.get("eval") if isinstance(st.recipe.get("eval"), Mapping) else {}
                for val in (ev.get("judge"), st.recipe.get("judge")):
                    if isinstance(val, str) and val.strip():
                        vjs.append(val.strip())
                if isinstance(ev.get("mode"), str) and ev["mode"].strip().startswith("judge:"):
                    vjs.append(ev["mode"].strip())
        targets = list(dict.fromkeys(vjs)) or [None]
        for step in recipe.enabled_steps():
            body = step.recipe if isinstance(step.recipe, Mapping) else {}
            tr = body.get("transform") if isinstance(body.get("transform"), Mapping) else {}
            raw_r = step.config.get("reward") or tr.get("reward")
            if not isinstance(raw_r, str) or "judge:group:" not in raw_r:
                continue
            entries = _extract_reward_entries(raw_r)
            g_entries = [e for e, _ in entries if e.startswith("judge:group:")]
            if not g_entries:
                continue
            raw_ew = step.config.get("efficiency_weight", tr.get("efficiency_weight"))
            eff_w = (
                0.1
                if (
                    raw_ew is None
                    and (
                        step.config.get("efficiency_shaping") is True
                        or tr.get("efficiency_shaping") is True
                    )
                )
                else float(raw_ew or 0.0)
            )
            pm = (
                str(step.config.get("model") or body.get("model") or recipe.model or "").strip()
                or None
            )
            raw_env = str(
                step.config.get("environment")
                or step.config.get("dataset")
                or tr.get("environment")
                or ""
            ).strip()
            has_det = raw_env.startswith(("harbor:", "vf:", "env:")) or any(
                e.startswith(("env:", "verifier:", "trl:")) for e, _ in entries
            )
            for entry in g_entries:
                for vj in targets:
                    _run_group_judge_check(
                        entry,
                        eff_w=eff_w,
                        vj=vj,
                        policy_model=pm,
                        has_det=has_det,
                        advisories=advisories,
                    )
        return list(dict.fromkeys(advisories))

    raw_r = recipe.transform.reward
    if not isinstance(raw_r, str) or "judge:group:" not in raw_r:
        return []
    entries = _extract_reward_entries(raw_r)
    g_entries = [e for e, _ in entries if e.startswith("judge:group:")]
    if not g_entries:
        return []
    eff_w = float(recipe.transform.efficiency_weight or 0.0) or (
        0.1 if getattr(recipe.transform, "efficiency_shaping", False) else 0.0
    )
    vjs = [
        *([str(recipe.judge).strip()] if recipe.judge else []),
        *(
            [recipe.eval_mode.strip()]
            if isinstance(recipe.eval_mode, str) and recipe.eval_mode.strip().startswith("judge:")
            else []
        ),
        *(
            p.strip()
            for p in recipe.probes
            if isinstance(p, str) and p.strip().startswith("judge:")
        ),
    ]
    has_det = str(recipe.transform.environment or "").strip().startswith(
        ("harbor:", "vf:", "env:")
    ) or any(e.startswith(("env:", "verifier:", "trl:")) for e, _ in entries)
    for entry in g_entries:
        for vj in list(dict.fromkeys(vjs)) or [None]:
            _run_group_judge_check(
                entry,
                eff_w=eff_w,
                vj=vj,
                policy_model=recipe.model,
                has_det=has_det,
                advisories=advisories,
            )
    return list(dict.fromkeys(advisories))


def _check_recipe_compat(recipe: ApplianceRecipe) -> list[str]:
    from actuator.recipes import compat, hardware

    traits = compat.inspect_model_traits(recipe.model, gguf_file=recipe.gguf_file)
    warnings: list[str] = []
    validate_blk = getattr(compat, "validate_block", None)
    if validate_blk is not None:
        s = recipe.trainer_settings
        if recipe.transform.kind == "abliterate":
            surg = recipe.transform.surgery
            blk_report = validate_blk(
                "surgery",
                traits,
                options={
                    **(surg.model_dump(exclude_none=True, exclude_unset=True) if surg else {}),
                    "method": str(recipe.transform.tool or (surg.engine if surg else "actuator"))
                    .strip()
                    .lower(),
                    "mode": surg.mode if surg else "refusal",
                    "output": surg.output
                    if (surg and "output" in surg.model_fields_set)
                    else recipe.export_mode,
                },
            )
        else:
            blk_report = validate_blk(
                "train",
                traits,
                options={
                    "quantization": recipe.quantization,
                    "qat_scheme": s.qat_scheme,
                    "qat_warmup_steps": s.qat_warmup_steps,
                    "fp8_training": s.fp8_training,
                    "offload_layers": s.offload_layers,
                    "gradient_checkpointing": recipe.training.gradient_checkpointing
                    if recipe.training
                    else None,
                    "engine": s.engine,
                    "method": recipe.transform.kind,
                    "kind": recipe.transform.kind,
                    "lora": recipe.lora is not None,
                    "lora_args": dict(recipe.lora_args),
                    "trainer_args": dict(recipe.trainer_args),
                    "engine_args": dict(recipe.engine_args),
                    "export_mode": recipe.export_mode,
                    "packing": s.packing,
                    "distill_on_policy": s.distill_on_policy,
                    "route_flagged": s.route_flagged,
                    "use_vllm": s.use_vllm,
                    "vllm": bool(s.use_vllm),
                    "vllm_mode": s.vllm_mode,
                    "training": recipe.training.model_dump(exclude_none=True)
                    if recipe.training
                    else {},
                    "transform": recipe.transform.model_dump(exclude_none=True),
                    "control": dict(recipe.control or {}),
                    "export": recipe.export.model_dump(exclude_none=True) if recipe.export else {},
                },
            )
        if blk_report.state == "incompatible":
            blk_report.raise_if_incompatible()
        warnings.extend(iss.message for iss in blk_report.issues if iss.state == "degraded")
    fn = getattr(compat, "validate_recipe_compatibility", None)
    if fn is not None:
        cr = fn(
            recipe,
            host_kind=hardware.detect().kind,
            model_traits=traits,
            allow_custom_runtime=bool(getattr(recipe.export, "allow_custom_runtime", False)),
        )
        cr.raise_if_blocked()
        warnings.extend(f.message for f in cr.warnings)
        return list(dict.fromkeys(warnings))
    return warnings


def mac_cannot(recipe: ApplianceRecipe) -> list[tuple[str, str, str, str]]:
    from actuator.adapters.mlx import MLX_CANNOT, mlx_cannot_check

    asked: list[tuple[str, str, str, str]] = []
    if recipe.canary_suites and recipe.eval_mode == "fast":
        lbl = (
            "canary: true"
            if recipe.canary_suites == ("general",)
            else f"canary: {','.join(recipe.canary_suites)}"
        )
        asked.append((MLX_CANNOT["canary"], lbl, "remove", "canary"))
    if recipe.safety_audit and recipe.eval_mode == "fast":
        asked.append(
            ("run the safety calibration check", "safety_audit: true", "remove", "safety_audit")
        )
    if recipe.epistemic and recipe.eval_mode == "fast":
        asked.append(
            ("run the epistemic calibration check", "epistemic: true", "remove", "epistemic")
        )
    ctrl = recipe.control_config()
    for part in ("safety", "preserve", "adaptive_kl"):
        if ctrl.enabled and getattr(ctrl, part) is not None:
            asked.append((MLX_CANNOT[part], f"control.{part}", "remove", f"control.{part}"))
    if recipe.eval_mode == "fast":
        asked += [
            (mlx_cannot_check(p), p, "remove", p)
            for p in dict.fromkeys(recipe.probes)
            if is_pack(p)
        ]
    if recipe.probe_scores is not None:
        asked.append((MLX_CANNOT["probe_scores"], "probe_scores", "remove", "probe_scores"))
    s = recipe.trainer_settings
    if s.select_best:
        asked.append(
            (
                MLX_CANNOT["select_best"],
                "training.select_best: true",
                "remove",
                "training.select_best",
            )
        )
    if s.early_stopping_patience is not None:
        asked.append(
            (
                MLX_CANNOT["early_stopping_patience"],
                f"training.early_stopping_patience: {s.early_stopping_patience}",
                "remove",
                "training.early_stopping_patience",
            )
        )
    tf = recipe.transform
    if tf.kind == "grpo":
        if tf.reward_combinator:
            asked.append(
                (
                    "combine the scores the way you chose",
                    "transform.reward_combinator",
                    "remove",
                    "transform.reward_combinator",
                )
            )
        if tf.rubric_mode == "veto":
            asked.append(
                (
                    "let a judge only take points away",
                    "transform.rubric_mode: veto",
                    "remove",
                    "transform.rubric_mode",
                )
            )
        if tf.reward_normalization not in (None, "group"):
            asked.append(
                (
                    "scale the rewards other than within each group",
                    f"transform.reward_normalization: {tf.reward_normalization}",
                    "remove",
                    "transform.reward_normalization",
                )
            )
        if tf.teacher_model and (tf.teacher_weight or 0.0) > 0.0:
            asked.append(
                (
                    "take guidance from a teacher model",
                    "transform.teacher_model",
                    "remove",
                    "transform.teacher_model",
                )
            )
    return asked


def _refuse_unrun_on_mac(recipe: ApplianceRecipe) -> None:
    if _engine(recipe) != "mlx":
        return
    from actuator.adapters.mlx import mlx_refusal

    asked = mac_cannot(recipe)
    if asked:
        raise FlowError(
            mlx_refusal(asked, engine="Remove training.engine: mlx", ends="Nothing was run.")
        )


def unmade_check(
    recipe: ApplianceRecipe,
    *,
    canary_as: str | None = None,
    mode_as: str | None = None,
    safety_as: str | None = None,
    epistemic_as: str | None = None,
) -> str | None:
    probes = list(dict.fromkeys(recipe.probes))
    checks = recipe.eval.checks if recipe.eval is not None else ()
    if CANARY in probes:
        where = "eval.checks" if CANARY in checks else "preserve"
        return canary_as_check(
            where, "remove it, and set canary: true to have the default check make it"
        )
    mode = recipe.eval_mode
    lm_fast = f"Pass --eval fast in place of {mode_as}" if mode_as else "Set eval_mode: fast"
    if recipe.canary_suites:
        cw = canary_as or (
            "canary: true"
            if recipe.canary_suites == ("general",)
            else f"canary: {','.join(recipe.canary_suites)}"
        )
        ref = canary_unscored(
            cw,
            mode,
            mode_as or f"eval_mode: {mode}",
            leave_mode="Pass --eval fast" if (canary_as and not mode_as) else lm_fast,
            leave_canary="leave out --canary" if canary_as else f"remove {cw}",
        )
        if (ref) is not None:
            return ref
    if recipe.safety_audit:
        sw = safety_as or "safety_audit: true"
        ref = eval_unscored(
            "safety calibration check",
            sw,
            mode,
            mode_as or f"eval_mode: {mode}",
            leave_mode="Pass --eval fast" if (safety_as and not mode_as) else lm_fast,
            leave_check=f"leave out {safety_as}" if safety_as else "remove safety_audit: true",
        )
        if (ref) is not None:
            return ref
    if recipe.epistemic:
        ew = epistemic_as or "epistemic: true"
        ref = eval_unscored(
            "epistemic calibration check",
            ew,
            mode,
            mode_as or f"eval_mode: {mode}",
            leave_mode="Pass --eval fast" if (epistemic_as and not mode_as) else lm_fast,
            leave_check=f"leave out {epistemic_as}" if epistemic_as else "remove epistemic: true",
        )
        if (ref) is not None:
            return ref
    tasks = [p for p in probes if lm_eval_task(p) is not None]
    if tasks and mode == "fast":
        from actuator.adapters.mlx import joined

        where = "eval.checks" if set(tasks) <= set(checks) else "preserve"
        one = len(tasks) == 1
        return (
            f"The check on the saved model (eval_mode: strict) alone makes {'an lm-eval task' if one else 'lm-eval tasks'} "
            f"({joined(tasks, 'and')}, in {where}), and {f'{mode_as} asks for' if mode_as else 'this recipe makes'} "
            f"the default check (eval_mode: fast), which scores held-back examples and probe packs. "
            f"{f'Pass --eval strict in place of {mode_as}' if mode_as else 'Set eval_mode: strict'} "
            f"to have {'it' if one else 'them'} made, or remove {'it' if one else 'them'} from {where}."
        )
    return None


def _refuse_unmeasurable_checks(recipe: ApplianceRecipe) -> None:
    from actuator.recipes.pipeline.eval_prep import _builtin_env_is_splittable, asked_check

    unmade = unmade_check(recipe)
    if unmade is not None:
        is_unscored = recipe.eval_mode != "fast" and (
            bool(recipe.canary_suites) or recipe.safety_audit or recipe.epistemic
        )
        raise FlowError(
            f"{unmade} Nothing was run.", code="canary_unscored" if is_unscored else None
        )
    probes = set(recipe.probes)
    if recipe.transform.kind == "reward":
        others = sorted(p for p in probes if p != HELDOUT)
        if others:
            raise FlowError(
                (
                    f"preserve: a reward model scores answers and writes none, so {others} cannot "
                    "judge it; judge it with heldout alone. Nothing was run."
                )
            )
    for entry in recipe.preserve:
        if entry.probe == HELDOUT and not entry.setpoint.is_invariant:
            raise FlowError(
                (
                    f"preserve: heldout uses no-regression checks; {entry.setpoint.text!r} "
                    "asks for a tolerance its per-row scores cannot take. Declare setpoint: "
                    "no-regression for it. Nothing was run."
                )
            )
    if recipe.probe_scores is not None:
        named = [p for p in (recipe.probe_scores.items or ()) if not is_pack(p)]
        if named:
            raise FlowError(
                (
                    f"probe_scores.items: {named} are end-of-run checks; probe_scores runs "
                    "probe packs during training. Name packs there or drop probe_scores. "
                    "Nothing was run."
                )
            )
        if not any(is_pack(e.probe) for e in recipe.preserve):
            raise FlowError(
                (
                    "probe_scores scores the probe packs declared in preserve during "
                    "training, and preserve has none. Add a pack to preserve or drop "
                    "probe_scores. Nothing was run."
                )
            )
    asked = asked_check(recipe)
    if (
        asked is not None
        and recipe.transform.dataset is None
        and recipe.transform.kind != "circuit_breaker"
        and not _builtin_env_is_splittable(recipe)
    ):
        raise FlowError(
            (
                f"{asked} judges the trained model on examples held back from its data, and "
                f"this run trains in {recipe.transform.environment} with no examples of its "
                "own to hold back. Name a dataset of prompts beside it (transform.dataset), "
                "or remove that check. Nothing was run."
            )
        )
    tasks = sorted(t for t in map(lm_eval_task, probes) if t is not None)
    if tasks and recipe.eval_mode != "none":
        from actuator.eval.harness import task_problem

        for t in tasks:
            problem = task_problem(t)
            if problem is not None:
                raise FlowError(f"{problem} Nothing was run.")


def _refuse_unrunnable_document(
    recipe: ApplianceRecipe, processes: int | None, *, _allow_pipeline_abliterate: bool = False
) -> None:
    count = processes if processes is not None else int(os.environ.get("WORLD_SIZE", "1"))
    if (
        recipe.transform.kind == "grpo"
        and importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("trl") is not None
    ):
        from actuator.adapters.trl.methods import group_size_problem

        problem = group_size_problem(recipe, count)
        if problem is not None:
            raise FlowError(problem)
    if recipe.transform.kind == "abliterate" and not _allow_pipeline_abliterate:
        raise FlowError(
            (
                "transform.kind: abliterate removes refusals via `actuator abliterate "
                f"{recipe.model} --out DIR`; a recipe run trains and has no step that runs "
                "refusal surgery. Run that command instead. Nothing was run."
            )
        )
    if recipe.transform.kind == "circuit_breaker":
        if recipe.eval_mode == "strict":
            raise FlowError(
                (
                    "transform.kind: circuit_breaker cannot run with eval_mode: strict; set "
                    "eval_mode: fast or eval_mode: none. Nothing was run."
                )
            )
        if count > 1:
            raise FlowError(
                (
                    "transform.kind: circuit_breaker runs in a single process and cannot run "
                    f"across {count} GPUs. Run with --gpus 1. Nothing was run."
                )
            )
    if recipe.export_mode == "lora-gguf" and _engine(recipe) == "mlx":
        from actuator.adapters.mlx import is_prequantized_mlx_base

        if is_prequantized_mlx_base(recipe.model, read_hub=False):
            raise ActuatorRefusal(
                (
                    f"model: {recipe.model} is a pre-quantized MLX checkpoint, so "
                    "export_mode='lora-gguf' cannot emit a portable GGUF LoRA adapter "
                    "directly. Use export_mode='merged'. Nothing was run."
                ),
                code="compat_conflict",
                facts={"model": recipe.model, "export_mode": "lora-gguf", "prequantized_mlx": True},
            )
    if recipe.trainer_settings.resume_from_checkpoint is not None:
        refuse_unresumable(recipe.trainer_settings.resume_from_checkpoint)
    dataset = recipe.transform.dataset
    parts = split_parts(dataset) if dataset is not None else None
    if recipe.trainer_settings.select_best and parts is not None and "dev" not in parts:
        raise FlowError(
            (
                "training.select_best keeps the checkpoint scoring best on development rows, "
                f"and transform.dataset ({dataset}) is a split with no development part. "
                "Split the data again with development rows, name the unsplit data, or "
                "switch select_best off. Nothing was run."
            )
        )


def _file_rows(path: Path, kind: str) -> list[Any] | None:
    from actuator.data.rows import DataRefusal, rows_as_trained

    try:
        return rows_as_trained(path, kind)[0]
    except DataRefusal:
        return None


def _first_row(path: Path, kind: str) -> dict[str, Any] | None:
    rows = _file_rows(path, kind)
    return rows[0] if rows else None


def _refuse_mismatched_rows(path: Path, spec: str, kind: str) -> None:
    row = _first_row(path, kind)
    if row is None:
        return
    pair = "chosen" in row and "rejected" in row
    if (kind in _SFT_ROW_KINDS and pair) or (kind in _PAIR_KINDS and not pair):
        raise FlowError(
            f"transform.dataset: rows in {spec!r} {'are' if pair else 'are not'} preference pairs ('chosen' and 'rejected'), "
            f"and transform.kind {kind!r} trains on {'text or chat/completion rows' if kind in _SFT_ROW_KINDS else 'preference pairs'}. Nothing was run."
        )


def refuse_unscorable_rows(recipe: ApplianceRecipe, path: Path | None) -> None:
    from actuator.probes.reward import reward_problem, row_checking_environments

    tf = recipe.transform
    env_spec = str(tf.environment or "")
    builtin_env = env_spec if env_spec.startswith("env:") else None
    if tf.dataset is None:
        if builtin_env is not None:
            from actuator.probes.envs import load_environment

            prob = reward_problem(builtin_env, load_environment(builtin_env).dataset_rows())
            if (prob) is not None:
                raise FlowError(f"{prob}. Nothing was run.")
        return
    if path is not None and path.is_file():
        rows = _file_rows(path, tf.kind)
        if rows is not None:
            dict_rows = [r for r in rows if isinstance(r, dict)]
            for spec in (tf.reward, builtin_env):
                if spec is not None:
                    prob = reward_problem(str(spec), dict_rows)
                    if prob is not None:
                        raise FlowError(f"{prob}. Nothing was run.")
    entries = list(
        dict.fromkeys(
            e
            for spec in (tf.reward, builtin_env)
            if spec
            for e in row_checking_environments(str(spec))
        )
    )
    if not entries:
        return
    named: dict[str, Any] = {}
    if path is None:
        if (
            tf.dataset.startswith(("harbor:", "local:"))
            or importlib.util.find_spec("datasets") is None
        ):
            return
        from actuator.data.rows import load_hub

        named[tf.dataset] = load_hub(tf.dataset)
    else:
        for name, file in (split_parts(tf.dataset) or {}).items():
            if name != "train":
                named[str(file)] = [
                    json.loads(ln)
                    for ln in file.read_text(encoding="utf-8").split("\n")
                    if ln.strip()
                ]
    for entry in entries:
        for where, rows in named.items():
            prob = reward_problem(entry, [r for r in rows if isinstance(r, dict)])
            if (prob) is not None:
                raise FlowError(f"In {where}: {prob}. Nothing was run.")


def coopt_plan_notes(recipe: Any) -> list[str]:
    from actuator.harness.coopt import coopt_plan

    if not isinstance(recipe, PipelineRecipe):
        return []
    said: list[str] = []
    for step in recipe.enabled_steps():
        if step.kind != "coopt":
            continue
        plan = coopt_plan(step.config, step.recipe)
        if not plan["matched_arm"]:
            said.append(
                (
                    "This co-optimization does not also train the model alone on the same "
                    "budget (run_matched_budget_arm is off), so its verdict cannot say "
                    "whether improving the harness and the model together beat training the "
                    "model alone."
                )
            )
        else:
            said.append(
                (
                    "Besides improving the harness and the model in turns (up to "
                    f"{plan['weight_steps']:,} training steps), the run trains the model "
                    "alone, with the harness unchanged, on as many agent attempts as both "
                    f"used (up to about {plan['matched_steps_max']:,} more steps), and scores "
                    "it with the others: the verdict says whether doing both beat training "
                    "the model alone only from that comparison."
                )
            )
    return said
