"""Composition and merge blocks: soft_prompt_compose, lora_soup, super_adapter, mergekit."""

from __future__ import annotations

import functools
import json
import math
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from actuator.errors import ActuatorRefusal
from actuator.recipes.pipeline.runtime import StepRunState
from actuator.recipes.pipeline.types import FlowError
from actuator.recipes.pipeline.vllm_client import (
    _best_adapter_mix,
    _score_adapter_mix,
    _wake_vllm_server,
)
from actuator.recipes.stages import StepSpec, parse_step_input_ref


def run_soft_prompt_compose(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    from actuator.compress.soft_prompt import DEFAULT_MIN_REMAINING_CONTEXT, compose_soft_prompts

    prev_ids = state.prev_step_ids()
    in_bundles: list[Path] = []
    acl_sources: list[tuple[str, str]] = []
    for key, ref in step.inputs.items():
        p = parse_step_input_ref(ref, known_step_ids=prev_ids)
        if p is None:
            raise FlowError(
                f"Step {step.id!r} (soft_prompt_compose) has invalid input {key!r}: {ref!r}."
            )
        if p[0] == "step":
            _, from_id, ref_art = p
            norm = ref_art.lower().replace("-", "_") if ref_art else ""
            if norm and norm not in ("cartridge_bundle", "bundle"):
                raise FlowError(
                    (
                        f"Step {step.id!r} (soft_prompt_compose) input {key!r} requests "
                        f"{ref_art!r}, expected 'cartridge_bundle'."
                    )
                )
            res = (
                (state.artifacts.get((from_id, ref_art)) if ref_art else None)
                or state.artifacts.get((from_id, "cartridge_bundle"))
                or state.artifacts.get((from_id, "bundle"))
            )
            if res is None:
                raise FlowError(
                    (
                        f"Step {step.id!r} (soft_prompt_compose) input {key!r} references "
                        f"unresolved cartridge step {from_id!r}."
                    )
                )
            res_p = Path(res)
            in_bundles.append(res_p)
            acl_sources.append(
                (
                    f"{key}:{from_id}",
                    state.step_acl_scopes.get(from_id)
                    or state.read_artifact_acl(res_p)
                    or "restricted:unknown",
                )
            )
        else:
            lit = Path(p[1])
            in_bundles.append(lit)
            acl_sources.append(
                (f"{key}:{lit}", state.read_artifact_acl(lit) or "restricted:unknown")
            )
    raw_cfg = step.config.get("bundles")
    if raw_cfg is not None:
        if isinstance(raw_cfg, (str, bytes)) or not isinstance(raw_cfg, Sequence):
            raise FlowError(
                f"Step {step.id!r} (soft_prompt_compose) config.bundles must be a list of paths."
            )
        for b_i, p_item in enumerate(raw_cfg):
            cfg_b = Path(str(p_item)).expanduser()
            in_bundles.append(cfg_b)
            acl_sources.append(
                (
                    f"config.bundles[{b_i}]:{cfg_b}",
                    state.read_artifact_acl(cfg_b) or "restricted:unknown",
                )
            )
    if len(in_bundles) < 2:
        raise FlowError(
            (
                f"Step {step.id!r} (soft_prompt_compose) requires at least 2 input cartridge "
                f"bundles, got {len(in_bundles)}."
            )
        )
    out_bundle = step_dir / "cartridge_bundle"
    eff_acl = state.enforce_consumed_acls(
        step,
        str(
            step.config.get("target_acl_scope")
            or step.config.get("output_acl_scope")
            or state.pipeline.effective_acl_scope(step)
        ),
        acl_sources,
    )
    summary = compose_soft_prompts(
        in_bundles,
        out_dir=out_bundle,
        max_model_len=step.config.get("max_model_len"),
        min_remaining_context=int(
            step.config.get("min_remaining_context", DEFAULT_MIN_REMAINING_CONTEXT)
        ),
        expected_base_model=step.config.get("expected_base_model"),
        expected_base_model_fingerprint=step.config.get("expected_base_model_fingerprint"),
        model_config=step.config.get("model_config"),
    )
    state.record_specialist_artifact(
        step,
        out_bundle,
        "cartridge_bundle",
        acl_scope=eff_acl,
        originating_run_dir=step_dir,
        stamp_acl=True,
    )
    state.objects[(step.id, "soft_prompt_compose")] = summary
    state.complete_step(
        step,
        step_dir,
        artifact_kind="cartridge_bundle",
        artifact_path=out_bundle,
        metrics=summary,
        detail=f"composed {len(in_bundles)} soft prompts ({summary['num_prefix_tokens']} tokens)",
    )


def _tune_adapter_weights_on_dev(
    state: StepRunState, step: StepSpec, step_dir: Path, in_adapters: list[Path], eff_acl: str
) -> tuple[dict[str, float], int | None, float | None, list[float] | None]:
    from actuator.doors.adapters import compose_lora_soup, compose_super_adapter
    from actuator.harness.contracts import QualifiedTaskSplit, reasoning_effort_for

    split = state.resolve_split_input(step) or state.split_obj
    if isinstance(split, Path) and split.is_file():
        split = QualifiedTaskSplit.from_dict(json.loads(split.read_text(encoding="utf-8")))
    if split is None or not split.dev_ids:
        raise FlowError(
            (
                f"Step {step.id!r} ({step.kind}) has tune_weights_on_dev=true, which requires "
                "a qualified_split with dev_ids."
            )
        )
    tdirs = state.get_task_dirs(split.dataset)
    runner = state.runner_for(step, step_dir, [tdirs[t] for t in split.dev_ids if t in tdirs])
    targets = state.harness_targets_for(
        step,
        split.dataset,
        reasoning_effort=reasoning_effort_for(state.adapter_inputs_reasoning(step)),
    )
    if state.managed_vllm_base is not None:
        _wake_vllm_server(state.managed_vllm_base, sleep_level=state.pipeline_sleep_level)
    score_mix = functools.partial(
        _score_adapter_mix,
        llm_url=state.llm_url_for(step),
        targets=targets,
        task_dirs=tdirs,
        dev_ids=tuple(split.dev_ids),
        k=int(step.config.get("dev_k_attempts", 1)),
        runner=runner,
        base_seed=state.pipeline.run.seed,
        register_live=state.register_live_loras,
        outcomes=[],
    )
    common_kw = {
        "target_acl_scope": eff_acl,
        "max_lora_rank": step.config.get("max_lora_rank"),
        "allow_rslora_rescale": bool(step.config.get("allow_rslora_rescale", False)),
    }
    if step.kind == "super_adapter":
        cands = list(dict.fromkeys([float(step.config.get("weight", 0.5)), 0.25, 0.5, 0.75]))
        per_c = []
        for idx, cw in enumerate(cands):
            cdir = step_dir / f"_tune_cand_{idx}"
            compose_super_adapter(in_adapters, weight=cw, out_dir=cdir, **common_kw)
            try:
                per_c.append(score_mix(cdir, idx, "tune-s"))
            finally:
                shutil.rmtree(cdir, ignore_errors=True)
        best_i, means, n_cmp = _best_adapter_mix(per_c)
        return (
            {f"w={cw:.2f}": round(m, 4) for cw, m in zip(cands, means, strict=True)},
            n_cmp,
            cands[best_i],
            None,
        )
    n_ad = len(in_adapters)
    grid = (
        [[0.5, 0.5], [0.25, 0.75], [0.75, 0.25]]
        if n_ad == 2
        else [
            [1.0 / n_ad] * n_ad,
            *([0.5 if j == b else 0.5 / (n_ad - 1) for j in range(n_ad)] for b in range(n_ad)),
        ]
    )
    m_tune: Any = "svd" if str(step.config.get("method") or "cat") == "svd" else "cat"
    per_c = []
    for idx, ws in enumerate(grid):
        cdir = step_dir / f"_tune_cand_{idx}"
        compose_lora_soup(
            in_adapters,
            weights=ws,
            out_dir=cdir,
            method=m_tune,
            svd_rank=step.config.get("svd_rank"),
            **common_kw,
        )
        try:
            per_c.append(score_mix(cdir, idx, "tune-l"))
        finally:
            shutil.rmtree(cdir, ignore_errors=True)
    best_i, means, n_cmp = _best_adapter_mix(per_c)
    return (
        {",".join(f"{w:.2f}" for w in ws): round(m, 4) for ws, m in zip(grid, means, strict=True)},
        n_cmp,
        None,
        grid[best_i],
    )


def run_adapter_compose(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    from actuator.doors.adapters import compose_lora_soup, compose_super_adapter

    prev_ids = state.prev_step_ids()
    in_adapters: list[Path] = []
    for key, ref in step.inputs.items():
        if str(key).strip().lower().replace("-", "_") in (
            "split",
            "qualified_split",
            "dataset",
            "data",
        ):
            continue
        p = parse_step_input_ref(ref, known_step_ids=prev_ids)
        if p is None:
            raise FlowError(f"Step {step.id!r} ({step.kind}) has invalid input {key!r}: {ref!r}.")
        if (
            p[0] == "step"
            and str(p[2] or "").strip().lower().replace("-", "_") == "qualified_split"
        ):
            continue
        in_adapters.append(
            Path(
                state.resolve_parsed_ref(
                    step, key, ref, prefer_objects=False, expected_artifact="adapter"
                )
            )
            if p[0] == "step"
            else Path(p[1])
        )
    if not in_adapters and step.config.get("adapters"):
        in_adapters = [Path(str(p)).expanduser() for p in step.config["adapters"]]
    if len(in_adapters) < 2:
        raise FlowError(
            (
                f"Step {step.id!r} ({step.kind}) requires at least 2 input adapters, got "
                f"{len(in_adapters)}."
            )
        )
    acls = state.collect_input_acl_sources(step, prev_ids)
    if not step.inputs and step.config.get("adapters"):
        acls.extend(
            (f"config.adapters[{i}]:{p}", s)
            for i, p in enumerate(in_adapters)
            if (s := state.read_artifact_acl(p))
        )
    eff_acl = state.enforce_consumed_acls(
        step,
        str(step.config.get("target_acl_scope") or state.pipeline.effective_acl_scope(step)),
        acls,
    )
    tuned_scores, n_cmp, chosen_w, chosen_ws = (
        _tune_adapter_weights_on_dev(state, step, step_dir, in_adapters, eff_acl)
        if step.config.get("tune_weights_on_dev") is True
        else ({}, None, None, None)
    )
    out_ad = step_dir / "adapter"
    common_kw = {
        "target_acl_scope": eff_acl,
        "max_lora_rank": step.config.get("max_lora_rank"),
        "allow_rslora_rescale": bool(step.config.get("allow_rslora_rescale", False)),
    }
    if step.kind == "super_adapter":
        manifest = compose_super_adapter(
            in_adapters,
            weight=chosen_w if chosen_w is not None else float(step.config.get("weight", 0.5)),
            out_dir=out_ad,
            **common_kw,
        )
    else:
        raw_ws = step.config.get("weights")
        ws = (
            chosen_ws
            if chosen_ws is not None
            else (
                [float(w) for w in raw_ws]
                if isinstance(raw_ws, Sequence) and not isinstance(raw_ws, (str, bytes))
                else [1.0 / len(in_adapters)] * len(in_adapters)
            )
        )
        manifest = compose_lora_soup(
            in_adapters,
            weights=ws,
            out_dir=out_ad,
            method="svd" if str(step.config.get("method") or "cat") == "svd" else "cat",
            svd_rank=step.config.get("svd_rank"),
            **common_kw,
        )
    origins = {
        rec.originating_run_dir
        for p in in_adapters
        if (rec := state.pipeline_ctx.lookup_artifact(path=p)) is not None
        and rec.originating_run_known
        and rec.originating_run_dir is not None
    }
    state.record_weight_artifact(
        step,
        out_ad,
        "adapter",
        acl_scope=eff_acl,
        training_run_dir=next(iter(origins)) if len(origins) == 1 else None,
    )
    state.objects[(step.id, "composition_manifest")] = manifest
    cr = state.adapter_inputs_reasoning(step)
    if cr is not None:
        state.trained_reasoning_by_step[step.id] = cr
    metrics: dict[str, Any] = {
        "effective_rank": manifest["effective_rank"],
        "max_abs_cosine": manifest["max_abs_cosine"],
        "warnings": manifest["warnings"],
    }
    if tuned_scores:
        metrics.update(
            tuned_dev_scores=tuned_scores,
            tuned_dev_tasks_compared=n_cmp,
            max_concurrent_containers=state.rollout_concurrency.get(step.id),
            **({"tuned_weight": chosen_w} if chosen_w is not None else {}),
            **({"tuned_weights": chosen_ws} if chosen_ws is not None else {}),
        )
    state.complete_step(
        step,
        step_dir,
        artifact_kind="adapter",
        artifact_path=out_ad,
        metrics=metrics,
        detail=f"rank={manifest['effective_rank']}",
    )


def _resolve_mergekit_weight(step: StepSpec) -> float:
    has_w = step.config.get("weight") is not None
    has_ws = step.config.get("weights") is not None
    if has_w and has_ws:
        raise ActuatorRefusal(
            (
                f"Step {step.id!r} (mergekit) specifies both config.weight and "
                "config.weights; pass one."
            ),
            code="compat_conflict",
        )
    if has_w:
        raw = step.config["weight"]
        if (
            isinstance(raw, bool)
            or not isinstance(raw, (int, float))
            or not math.isfinite(float(raw))
        ):
            raise ActuatorRefusal(
                f"Step {step.id!r} (mergekit) config.weight must be a finite number, got {raw!r}.",
                code="compat_conflict",
            )
        return float(raw)
    if has_ws:
        raw_ws = step.config["weights"]
        if isinstance(raw_ws, bool):
            raise ActuatorRefusal(
                f"Step {step.id!r} (mergekit) config.weights must be numeric, got {raw_ws!r}.",
                code="compat_conflict",
            )
        if isinstance(raw_ws, (int, float)) and math.isfinite(float(raw_ws)):
            return float(raw_ws)
        if not isinstance(raw_ws, Sequence) or isinstance(raw_ws, (str, bytes)):
            raise ActuatorRefusal(
                (
                    f"Step {step.id!r} (mergekit) config.weights must be a 1- or 2-element "
                    f"number list, got {raw_ws!r}."
                ),
                code="compat_conflict",
            )
        vals = []
        for item in raw_ws:
            if (
                isinstance(item, bool)
                or not isinstance(item, (int, float))
                or not math.isfinite(float(item))
                or float(item) < 0.0
            ):
                raise ActuatorRefusal(
                    f"Step {step.id!r} (mergekit) config.weights contains invalid entry {item!r}.",
                    code="compat_conflict",
                )
            vals.append(float(item))
        if len(vals) == 1:
            return vals[0]
        if len(vals) == 2:
            total = vals[0] + vals[1]
            if total > 0.0:
                return vals[1] / total
        raise ActuatorRefusal(
            (
                f"Step {step.id!r} (mergekit) without config.config expects 1 or 2 "
                f"non-negative weights with positive sum, got {vals!r}."
            ),
            code="compat_conflict",
        )
    return 0.5


def run_mergekit(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    from actuator.actuators import quantize
    from actuator.doors import mergekit

    cfg = step.config.get("config")
    if cfg is not None and (
        step.config.get("weight") is not None or step.config.get("weights") is not None
    ):
        raise ActuatorRefusal(
            (
                f"Step {step.id!r} (mergekit) cannot combine config.config with "
                "config.weight/weights; define weights inside config.config or omit "
                "config.config."
            ),
            code="compat_conflict",
        )
    src_16, is_ext, src_rec = state.resolve_16bit_model(step)
    prev_ids = state.prev_step_ids()
    acls = state.collect_input_acl_sources(step, prev_ids)
    if not is_ext and not step.inputs and state.latest_16bit_acl:
        acls.append(("latest_16bit", state.latest_16bit_acl))
    eff_acl = state.enforce_consumed_acls(step, state.pipeline.effective_acl_scope(step), acls)
    state.pipeline_ctx.capture_initial_baseline(src_16)
    out_model = step_dir / "model"
    if cfg is not None:
        if isinstance(cfg, Mapping):
            cfg_p = step_dir / "merge.yaml"
            cfg_p.write_text(yaml.safe_dump(dict(cfg), sort_keys=False), encoding="utf-8")
        else:
            cfg_p = Path(str(cfg)).expanduser()
        mergekit.merge(cfg_p, out_model)
    else:
        base = step.config.get("base_model") or state.pipeline_ctx.reference_16bit
        if not base:
            raise ActuatorRefusal(
                (
                    f"Step {step.id!r} (mergekit) requires config.base_model or a prior "
                    "16-bit reference."
                )
            )
        mergekit.merge_onto(
            str(quantize.resolve_model_source(str(base), export_anyway=state.export_anyway)),
            str(quantize.resolve_model_source(src_16, export_anyway=state.export_anyway)),
            out_model,
            method=str(step.config.get("method") or "linear"),
            weight=_resolve_mergekit_weight(step),
        )
    origin = (
        None
        if is_ext
        else (
            src_rec.originating_run_dir
            if (src_rec and src_rec.originating_run_known)
            else state.pipeline_ctx.latest_training_run_dir
        )
    )
    state.record_weight_artifact(
        step, out_model, "merged", acl_scope=eff_acl, training_run_dir=origin
    )
    state.complete_step(
        step,
        step_dir,
        artifact_kind="merged",
        artifact_path=out_model,
        metrics={"method": str(step.config.get("method") or "config")},
        detail=str(out_model),
    )
