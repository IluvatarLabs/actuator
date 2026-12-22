"""Per-step pipeline checks for harness/co-opt, composition/cartridge, and surgery/rotate/VLM."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.compat._pipeline_promoted import _synthesize_pipeline_adapters
from actuator.recipes.compat.rules_compose import check_adapter_composition
from actuator.recipes.compat.rules_pipeline import (
    _COMPOSITION_KINDS,
    _HARNESS_OPT_KINDS,
    _MANAGED_VERIFIABLE_PREFIXES,
    _NONDETERMINISTIC_ROUTING_MODES,
    _OFFLINE_TRANSFORMS,
    _SURGERY_KINDS,
    _TRAINING_KINDS,
    _TWO_WAY_SPLIT_MODES,
    _add_hf,
    _all_declared_export_formats,
    _effective_step_acl,
    _efficiency_shaper_active,
    _export_format_of,
    _extract_group_judge_model,
    _PipelineView,
    _ref_consumes_cartridge,
    _step_explicit_harness,
    _step_harnesses,
    _step_has_ptq_export,
    _step_modifies_weights,
    _step_produces_cartridge,
    _step_sources,
    _StepView,
    check_harness_surface,
)
from actuator.recipes.compat.traits import (
    _as_float,
    _as_int,
    _as_mapping,
    _first_present,
    _first_present_including_false,
    _ModelTraits,
)
from actuator.recipes.contracts import HarnessCompatFinding
from actuator.recipes.stages import StageArtifactRef, parse_step_input_ref


def _check_harness_surface_step(step: _StepView, findings: list[HarnessCompatFinding]) -> None:
    smap = _as_mapping(step.config.get("surface")) if step.config.get("surface") is not None else {}
    eroot = smap.get("editable_root") or step.config.get("editable_root")
    allow = (
        smap["allowlisted_paths"]
        if "allowlisted_paths" in smap
        else step.config.get("allowlisted_paths")
    )
    fl_paths: list[str | os.PathLike[str]] = []
    for k in (
        "readonly_floor_paths",
        "evaluator_paths",
        "verifier_paths",
        "shipgate_paths",
        "guard_paths",
    ):
        rp = smap.get(k) if k in smap else step.config.get(k)
        if isinstance(rp, (str, os.PathLike)):
            fl_paths.append(rp)
        elif isinstance(rp, Sequence):
            fl_paths.extend(rp)
    sf_cfg = step.config.get("semantic_floor")
    has_bat = not (
        sf_cfg is False
        or (
            isinstance(sf_cfg, Mapping)
            and any(
                sf_cfg.get(k) is False
                for k in ("enabled", "has_control_battery", "control_battery")
            )
        )
        or any(
            step.config.get(k) is False
            for k in (
                "has_control_battery",
                "control_battery",
                "behavioral_semantic_floor",
                "enable_semantic_floor",
            )
        )
        or step.config.get("disable_semantic_floor") is True
    )
    if eroot is not None or fl_paths or not has_bat:
        for f in check_harness_surface(
            eroot if eroot is not None else ".",
            allow if allow is not None else (),
            fl_paths,
            has_control_battery=has_bat,
        ).findings:
            if f.level != "compatible":
                findings.append(
                    f.model_copy(update={"block_a": step.kind, "stage_ids": (step.step_id,)})
                )


def _check_efficiency_shaper_rules(
    step: _StepView,
    pipeline: _PipelineView,
    sources: Sequence[Mapping[str, Any]],
    enabled_kinds: set[str],
    findings: list[HarnessCompatFinding],
) -> None:
    shaper_on, shaper_cfg = _efficiency_shaper_active(step, pipeline)
    if not shaper_on:
        return
    sh_src = (shaper_cfg, *sources) if shaper_cfg else sources
    fg, gv = _first_present_including_false(
        sh_src,
        (
            "require_correctness_gate",
            "correctness_gate",
            "conditioned_on_correctness",
            "success_gated",
        ),
    )
    if fg and gv is False:
        _add_hf(
            findings,
            "incompatible",
            "unconditioned_efficiency_shaper",
            "efficiency_shaper",
            "correctness_gate",
            (
                "Efficiency reward shaping (efficiency_weight > 0) cannot run without "
                "conditioning on correctness."
            ),
            remedy="Set require_correctness_gate: true.",
            stage_ids=(step.step_id,),
        )
    if _extract_group_judge_model(step, pipeline) is not None or "judge_group" in enabled_kinds:
        _add_hf(
            findings,
            "incompatible",
            "efficiency_shaper_with_group_judge",
            "efficiency_shaper",
            "judge_group",
            "Efficiency reward shaping cannot combine with judge:group: relative rewards.",
            remedy="Set efficiency_weight: 0 or use a deterministic verifier.",
            stage_ids=(step.step_id,),
        )
    nr = _first_present(
        sh_src,
        (
            "segment_weighting",
            "token_weighting",
            "token_norm",
            "loss_normalization",
            "weighting_mode",
        ),
    )[1]
    if (
        isinstance(
            nr,
            str,
        )
        and nr.strip().lower() == "episode_token_norm"
    ):
        _add_hf(
            findings,
            "degraded",
            "efficiency_shaper_with_episode_token_norm",
            "efficiency_shaper",
            "episode_token_norm",
            (
                "Combining efficiency reward shaping with episode_token_norm stacks "
                "per-response length bias."
            ),
            remedy="Switch token weighting to 'uniform' or 'dr_grpo'.",
            stage_ids=(step.step_id,),
            overridable=True,
            spec_label="Degraded (Caveat)",
        )


def _check_harness_and_coopt_rules(
    step: _StepView,
    prior: Sequence[_StepView],
    pipeline: _PipelineView,
    acl_state: Mapping[str, Any],
    enabled_kinds: set[str],
    findings: list[HarnessCompatFinding],
) -> None:
    sources = _step_sources(step, pipeline)
    tf = _as_mapping(step.recipe_body.get("transform"))
    harnesses = _step_harnesses(step, pipeline)
    prior_kinds = {s.kind for s in prior}
    if (
        step.kind == "harness_adapter"
        or (step.kind in ("grpo", "sdpo") and bool(harnesses))
        or (step.kind == "coopt" and _step_modifies_weights(step))
    ):
        fc, cv = _first_present_including_false(
            sources,
            ("capture_tokens", "token_id_capture", "exact_token_capture", "use_capture_server"),
        )
        if (fc and cv is False) or _first_present(sources, ("retokenize_offline",))[1] is True:
            _add_hf(
                findings,
                "incompatible",
                "harness_rl_missing_token_capture",
                step.kind,
                "capture_tokens",
                (
                    f"On-policy RL ({step.kind!r}) with an external harness requires exact "
                    "token-ID capture."
                ),
                remedy="Set capture_tokens: true and disable offline re-tokenization.",
                stage_ids=(step.step_id,),
            )
    if step.kind in _OFFLINE_TRANSFORMS:
        has_cap = "capture" in prior_kinds or any(
            (isinstance(r, StageArtifactRef) and r.artifact == "traces")
            or (isinstance(r, Mapping) and r.get("artifact") == "traces")
            for r in step.inputs.values()
        )
        ds = str(
            step.config.get("dataset") or tf.get("dataset") or tf.get("environment") or ""
        ).strip()
        if (
            _step_explicit_harness(step, pipeline)
            or (
                bool(pipeline.harness)
                and (
                    ds.lower().startswith(_MANAGED_VERIFIABLE_PREFIXES)
                    or (not ds and not step.inputs)
                )
            )
        ) and not has_cap:
            _add_hf(
                findings,
                "incompatible",
                "harness_into_offline_transform",
                "harness",
                step.kind,
                (
                    "Loop-owning harness rollouts cannot feed directly into static offline "
                    f"transform {step.kind!r} without trace capture."
                ),
                remedy=(
                    f"Capture JSONL traces before offline {step.kind}, or use harness_adapter "
                    "/ grpo."
                ),
                stage_ids=(step.step_id,),
            )
    if step.kind in ("grpo", "harness_adapter", "coopt", "sdpo"):
        r_raw = (
            str(_first_present(sources, ("harness_routing", "routing"))[1] or "").strip().lower()
        )
        fd, dv = _first_present_including_false(sources, ("deterministic_harness_routing",))
        if r_raw in _NONDETERMINISTIC_ROUTING_MODES or (fd and dv is False):
            _add_hf(
                findings,
                "incompatible",
                "nondeterministic_harness_routing",
                step.kind,
                "harness_routing",
                (
                    f"Multi-harness RL step {step.step_id!r} uses non-deterministic "
                    f"per-rollout harness routing ({r_raw or 'disabled'!r})."
                ),
                remedy="Use harness_routing: deterministic.",
                stage_ids=(step.step_id,),
            )
    if step.kind in _HARNESS_OPT_KINDS:
        _check_harness_surface_step(step, findings)
    if step.kind in ("coopt", "joint_evo2"):
        sm = (
            str(step.config.get("split_mode") or pipeline.root_doc.get("split_mode") or "")
            .strip()
            .lower()
        )
        frt, rtv = _first_present_including_false(
            sources, ("require_test_split", "has_test_split", "untouched_test", "three_way_split")
        )
        sv = step.config.get("splits")
        bad_sv = (
            isinstance(sv, Sequence)
            and not isinstance(sv, (str, bytes))
            and (len(sv) < 3 or "test" not in {str(x).strip().lower() for x in sv})
        )
        if (
            sm in _TWO_WAY_SPLIT_MODES
            or (frt and rtv is False)
            or bad_sv
            or ("test_split" in step.config and step.config["test_split"] in (False, None, ""))
            or bool(acl_state["qual_split_errs"])
        ):
            sids = (
                (acl_state["qual_split_errs"][0][0], step.step_id)
                if acl_state["qual_split_errs"]
                else (step.step_id,)
            )
            _add_hf(
                findings,
                "incompatible",
                "coopt_missing_test_split",
                step.kind,
                "split_mode",
                (
                    f"Co-optimization ({step.kind}) requires a separate untouched 'test' "
                    "split (3-way train / dev / test)."
                ),
                remedy="Configure split_mode: three_way and require_test_split: true.",
                stage_ids=sids,
            )
    _check_efficiency_shaper_rules(step, pipeline, sources, enabled_kinds, findings)


def _check_composition_and_cartridge_rules(
    step: _StepView,
    idx: int,
    enabled: Sequence[_StepView],
    pipeline: _PipelineView,
    findings: list[HarnessCompatFinding],
) -> None:
    if step.kind in _COMPOSITION_KINDS:
        comb = step.config.get("combination_type") or step.config.get("method")
        comp_ad = _synthesize_pipeline_adapters(step, enabled, pipeline)
        if comp_ad:
            t_acl = step.config.get("target_acl_scope") or _effective_step_acl(step, pipeline)
            mode_arg = "super_adapter" if step.kind == "super_adapter" else "lora_soup"
            for f in check_adapter_composition(
                comp_ad,
                mode=mode_arg,
                target_acl_scope=str(t_acl) if t_acl is not None else None,
                max_lora_rank=_as_int(step.config.get("max_lora_rank")),
                weight=_as_float(step.config.get("weight")),
                pairwise_max_cosine=_as_float(step.config.get("pairwise_max_cosine")),
                combination_type=str(comb) if comb is not None else None,
                svd_rank=_as_int(step.config.get("svd_rank")),
            ).findings:
                if f.level != "compatible":
                    findings.append(f.model_copy(update={"stage_ids": (step.step_id,)}))
        elif isinstance(comb, str) and comb.strip().lower() == "linear":
            _add_hf(
                findings,
                "incompatible",
                "adapter_linear_combination_forbidden",
                step.kind,
                "combination_type",
                f"{step.kind} forbids PEFT combination_type='linear'.",
                remedy="Use combination_type='cat' or 'svd'.",
                stage_ids=(step.step_id,),
            )
    if step.kind in ("cartridge", "soft_prompt_compose"):
        from actuator.adapters.specialist.cartridge import unsupported_cartridge_export_targets

        body = step.recipe_body
        tr = _as_mapping(step.recipe_body.get("training"))
        c_tr = _as_mapping(step.config.get("training"))
        ollama = bool(
            _as_mapping(body.get("export")).get("ollama")
            or _as_mapping(step.config.get("export")).get("ollama")
            or step.config.get("ollama")
        )
        bad = unsupported_cartridge_export_targets(
            *_all_declared_export_formats(step), ollama=ollama
        )
        if bad:
            _add_hf(
                findings,
                "incompatible",
                "cartridge_unsupported_target",
                step.kind,
                bad[0],
                (
                    f"Step {step.step_id!r} ({step.kind}) does not support export/serving "
                    f"target {bad[0]!r}."
                ),
                remedy="Emit a `cartridge_bundle` and serve via `actuator.load_cartridge(...)`.",
                stage_ids=(step.step_id,),
            )
        if any(
            (
                tr.get("use_vllm"),
                c_tr.get("use_vllm"),
                step.config.get("use_vllm"),
                tr.get("vllm_mode"),
                c_tr.get("vllm_mode"),
                step.config.get("vllm_mode"),
            )
        ):
            _add_hf(
                findings,
                "incompatible",
                "cartridge_vllm_unsupported",
                step.kind,
                "vllm",
                f"Step {step.step_id!r} ({step.kind}) does not support vLLM serving or rollouts.",
                remedy="Set `use_vllm: false` and omit `vllm_mode`.",
                stage_ids=(step.step_id,),
            )
        if (
            str(tr.get("engine") or c_tr.get("engine") or step.config.get("engine") or "")
            .strip()
            .lower()
            == "mlx"
        ):
            _add_hf(
                findings,
                "incompatible",
                "cartridge_mlx_unsupported",
                step.kind,
                "mlx",
                f"Step {step.step_id!r} ({step.kind}) does not support MLX.",
                remedy="Use `engine: actuator` or `trl`.",
                stage_ids=(step.step_id,),
            )
        if step.kind == "soft_prompt_compose":
            _check_soft_prompt_compose_inputs(step, idx, enabled, pipeline, findings)
    if step.kind in ("export", "quantize"):
        from actuator.adapters.specialist.cartridge import unsupported_cartridge_export_targets

        sp_ids = {s.step_id for s in enabled if _step_produces_cartridge(s)}
        all_ids = {s.step_id for s in pipeline.steps}
        consumes = any(
            _ref_consumes_cartridge(r, sp_ids, known_step_ids=all_ids) for r in step.inputs.values()
        )
        only_sp = bool(sp_ids) and not any(
            not _step_produces_cartridge(s)
            and s.kind in (_TRAINING_KINDS | _COMPOSITION_KINDS | {"merge_base", "mergekit"})
            for s in enabled
        )
        if consumes or only_sp:
            d_ol = bool(
                _as_mapping(step.recipe_body.get("export")).get("ollama")
                or _as_mapping(step.config.get("export")).get("ollama")
                or step.config.get("ollama")
            )
            bad_d = unsupported_cartridge_export_targets(
                *_all_declared_export_formats(step), ollama=d_ol
            )
            if bad_d:
                _add_hf(
                    findings,
                    "incompatible",
                    "cartridge_unsupported_target",
                    "cartridge_bundle",
                    f"{step.kind}:{bad_d[0]}",
                    (
                        f"Step {step.step_id!r} ({step.kind}) targets {bad_d[0]!r}, "
                        "unsupported for soft-prompt cartridge bundles."
                    ),
                    remedy="Remove unsupported export/quantization targets after cartridge steps.",
                    stage_ids=(step.step_id,),
                )


def _check_soft_prompt_compose_inputs(
    step: _StepView,
    idx: int,
    enabled: Sequence[_StepView],
    pipeline: _PipelineView,
    findings: list[HarnessCompatFinding],
) -> None:
    from actuator.adapters.specialist.cartridge import (
        CARTRIDGE_CONFIG_FILENAME,
        CARTRIDGE_WEIGHTS_FILENAME,
        verify_cartridge_bundle,
    )
    from actuator.adapters.specialist.policy import ContractMismatch, IntegrityError

    def _val_lit(raw_p: str | Path) -> str | None:
        p = Path(str(raw_p).strip()).expanduser()
        if not p.exists():
            return f"path {p!r} does not exist on disk"
        if not p.is_dir():
            return f"path {p!r} is not a cartridge bundle directory"
        if not (
            (p / CARTRIDGE_CONFIG_FILENAME).is_file() and (p / CARTRIDGE_WEIGHTS_FILENAME).is_file()
        ):
            return (
                f"directory {p!r} is missing {CARTRIDGE_CONFIG_FILENAME} or "
                f"{CARTRIDGE_WEIGHTS_FILENAME}"
            )
        try:
            verify_cartridge_bundle(p)
        except (IntegrityError, ContractMismatch, ActuatorRefusal, OSError, ValueError) as exc:
            return f"bundle {p!r} failed verification: {exc}"
        return None

    prec = {s.step_id: s for s in enabled[:idx]}
    dis = {s.step_id for s in pipeline.steps if not s.enabled}
    known = set(prec) | dis
    producers: set[str] = set()
    for prev in enabled[:idx]:
        if _step_produces_cartridge(prev):
            producers.add(prev.step_id)
        else:
            if prev.kind == "export":
                if any(
                    _ref_consumes_cartridge(r, producers, known_step_ids=known)
                    or (
                        (pr := parse_step_input_ref(r, known_step_ids=known)) is not None
                        and pr[0] == "path"
                        and _val_lit(pr[1]) is None
                    )
                    for r in prev.inputs.values()
                ):
                    producers.add(prev.step_id)
    valid = 0
    for k, ref in step.inputs.items():
        pr = parse_step_input_ref(ref, known_step_ids=known)
        if pr is None:
            _add_hf(
                findings,
                "incompatible",
                "soft_prompt_compose_invalid_input",
                "soft_prompt_compose",
                f"inputs.{k}",
                f"Step {step.step_id!r} has invalid input {k!r}: {ref!r}.",
                remedy="Supply a preceding cartridge step reference or verified bundle path.",
                stage_ids=(step.step_id,),
            )
        elif pr[0] == "path":
            err = _val_lit(pr[1])
            if err:
                _add_hf(
                    findings,
                    "incompatible",
                    "soft_prompt_compose_invalid_input",
                    "soft_prompt_compose",
                    f"inputs.{k}",
                    f"Step {step.step_id!r} literal input {k!r} is invalid: {err}.",
                    remedy=(
                        "Point to a verified cartridge bundle directory or preceding "
                        "cartridge step."
                    ),
                    stage_ids=(step.step_id,),
                )
            else:
                valid += 1
        elif not pr[1] or pr[1] not in prec:
            _add_hf(
                findings,
                "incompatible",
                "soft_prompt_compose_invalid_input",
                "soft_prompt_compose",
                f"inputs.{k}",
                (
                    f"Step {step.step_id!r} input {k!r} references step {pr[1]!r}, which is "
                    f"{'disabled' if pr[1] in dis else 'missing or not executed before this step'}"
                    "."
                ),
                remedy=f"Enable step {pr[1]!r} before {step.step_id!r}.",
                stage_ids=(step.step_id,),
            )
        elif pr[1] not in producers:
            _add_hf(
                findings,
                "incompatible",
                "soft_prompt_compose_invalid_input",
                "soft_prompt_compose",
                f"inputs.{k}",
                (
                    f"Step {step.step_id!r} input {k!r} references step {pr[1]!r} (kind="
                    f"{prec[pr[1]].kind!r}), which does not produce a 'cartridge_bundle'."
                ),
                remedy="Reference a preceding `cartridge` or `soft_prompt_compose` step.",
                stage_ids=(step.step_id,),
            )
        elif pr[2] and pr[2].lower().replace("-", "_") not in ("cartridge_bundle", "bundle"):
            _add_hf(
                findings,
                "incompatible",
                "soft_prompt_compose_invalid_input",
                "soft_prompt_compose",
                f"inputs.{k}",
                (
                    f"Step {step.step_id!r} input {k!r} requests artifact {pr[2]!r}, expected "
                    "'cartridge_bundle'."
                ),
                remedy="Set `artifact: cartridge_bundle`.",
                stage_ids=(step.step_id,),
            )
        else:
            valid += 1
    rb = step.config.get("bundles")
    if rb is not None:
        if isinstance(rb, (str, bytes)) or not isinstance(rb, Sequence):
            _add_hf(
                findings,
                "incompatible",
                "soft_prompt_compose_invalid_input",
                "soft_prompt_compose",
                "config.bundles",
                f"Step {step.step_id!r} config.bundles must be a list of cartridge bundle paths.",
                remedy="Set `config.bundles` to a YAML list of bundle directory paths.",
                stage_ids=(step.step_id,),
            )
        else:
            for bi, bp in enumerate(rb):
                if not isinstance(bp, (str, Path)) or not str(bp).strip():
                    _add_hf(
                        findings,
                        "incompatible",
                        "soft_prompt_compose_invalid_input",
                        "soft_prompt_compose",
                        f"config.bundles[{bi}]",
                        f"Step {step.step_id!r} config.bundles[{bi}] must be a non-empty path.",
                        remedy="Provide valid bundle paths.",
                        stage_ids=(step.step_id,),
                    )
                else:
                    err = _val_lit(bp)
                    if err:
                        _add_hf(
                            findings,
                            "incompatible",
                            "soft_prompt_compose_invalid_input",
                            "soft_prompt_compose",
                            f"config.bundles[{bi}]",
                            f"Step {step.step_id!r} config.bundles[{bi}] is invalid: {err}.",
                            remedy="Provide verified cartridge bundle paths.",
                            stage_ids=(step.step_id,),
                        )
                    else:
                        valid += 1
    if valid < 2:
        _add_hf(
            findings,
            "incompatible",
            "soft_prompt_compose_too_few_bundles",
            "soft_prompt_compose",
            "inputs",
            (
                f"Step {step.step_id!r} (soft_prompt_compose) requires at least 2 valid "
                f"cartridge bundle inputs, found {valid}."
            ),
            remedy="Provide at least 2 enabled cartridge step inputs or verified bundle paths.",
            stage_ids=(step.step_id,),
        )


def _check_surgery_rotate_vlm(
    step: _StepView,
    idx: int,
    enabled: Sequence[_StepView],
    pipeline: _PipelineView,
    traits: _ModelTraits,
    findings: list[HarnessCompatFinding],
) -> None:
    body = step.recipe_body
    tr = _as_mapping(step.recipe_body.get("training"))
    exp = _as_mapping(step.recipe_body.get("export"))
    quant = str(body.get("quantization") or step.config.get("quantization") or "").strip().lower()
    qat = str(tr.get("qat_scheme") or step.config.get("qat_scheme") or "").strip()
    if (step.kind == "qat" or bool(qat)) and quant in ("nf4", "affine4"):
        _add_hf(
            findings,
            "incompatible",
            "qlora_with_qat",
            f"quantization:{quant}",
            "qat",
            f"QAT ({qat or step.kind}) cannot combine with 4-bit QLoRA ({quant}).",
            remedy=f"Drop quantization: {quant} or drop QAT.",
            stage_ids=(step.step_id,),
        )
    if step.kind in _SURGERY_KINDS:
        if quant or traits.is_quantized:
            ql = quant or traits.quant_detail or "quantized"
            _add_hf(
                findings,
                "incompatible",
                "surgery_on_quantized_weights",
                step.kind,
                f"quantized:{ql}",
                (
                    f"Directional surgery ({step.kind}) cannot run losslessly on "
                    f"pre-quantized weights ({ql})."
                ),
                remedy="Run surgery on 16-bit weights, then quantize afterward.",
                stage_ids=(step.step_id,),
            )
        if not pipeline.is_multi_step and _step_has_ptq_export(step):
            _add_hf(
                findings,
                "ordered",
                "surgery_before_ptq",
                step.kind,
                f"export:{_export_format_of(step)}",
                (
                    f"Directional surgery ({step.kind}) must complete on 16-bit weights "
                    f"before {_export_format_of(step)} PTQ export."
                ),
                stage_ids=(step.step_id,),
                spec_label="Ordered",
            )
    if step.kind == "steer" and (
        _step_has_ptq_export(step)
        or any(s.kind == "quantize" or _step_has_ptq_export(s) for s in enabled[idx + 1 :])
    ):
        bake = next(
            (
                step.config[k]
                for k in ("bake", "baked", "bake_mode")
                if step.config.get(k) is not None
            ),
            None,
        )
        live_only = (
            step.config.get("live_only") is True
            or str(step.config.get("mode") or "").strip().lower() == "live"
        )
        if live_only or bake in (None, False, "", "none", "live", "false"):
            _add_hf(
                findings,
                "incompatible",
                "unbaked_live_steer_export",
                "steer",
                "export",
                "Live steering hooks cannot be exported directly to GGUF, vLLM, TorchAO, or MLX.",
                remedy=(
                    "Bake the steering direction (bake: adapter or bake: merged) before exporting."
                ),
                stage_ids=(step.step_id,),
                spec_label="Conditional",
            )
        else:
            _add_hf(
                findings,
                "ordered",
                "steer_baked_before_export",
                "steer",
                "export",
                f"Steering direction is baked ({bake!r}) prior to quantized export.",
                stage_ids=(step.step_id,),
                spec_label="Conditional",
            )
    if step.kind == "rotate":
        if traits.rotation_absorbable is False:
            _add_hf(
                findings,
                "incompatible",
                "rotation_unsupported_architecture",
                "rotate",
                "model_traits",
                "Offline weight rotation requires absorbable RMSNorm/residual symmetry.",
                remedy="Remove rotate and export with --imatrix or --target-vram.",
                stage_ids=(step.step_id,),
                spec_label="Ordered + Trait-Checked",
            )
        if quant or traits.is_quantized:
            ql = quant or traits.quant_detail or "quantized"
            _add_hf(
                findings,
                "incompatible",
                "rotate_on_quantized_weights",
                "rotate",
                f"quantized:{ql}",
                (
                    "Offline weight rotation requires 16-bit weights and cannot run on "
                    f"pre-quantized weights ({ql})."
                ),
                remedy="Run rotate on a 16-bit checkpoint before PTQ quantization.",
                stage_ids=(step.step_id,),
                spec_label="Ordered + Trait-Checked",
            )
    if (
        traits.is_vlm
        and _step_has_ptq_export(step)
        and not (
            step.config.get("multimodal_export") is True or exp.get("multimodal_export") is True
        )
    ):
        ef = _export_format_of(step) or ("quantize" if step.kind == "quantize" else "export")
        if ef == "gguf" and (
            step.config.get("text_only") is True
            or exp.get("text_only") is True
            or step.config.get("trim_vocab") is not None
            or exp.get("trim_vocab") is not None
        ):
            _add_hf(
                findings,
                "degraded",
                "vlm_text_only_gguf_export",
                "vlm",
                "export:gguf",
                (
                    "Vision-language model exported to text-only GGUF; the vision tower and "
                    "image processor will be dropped."
                ),
                remedy="Serve the merged 16-bit multimodal checkpoint if you need image inputs.",
                stage_ids=(step.step_id,),
                overridable=True,
            )
        else:
            _add_hf(
                findings,
                "incompatible",
                "vlm_text_only_exporter",
                "vlm",
                f"export:{ef}",
                (
                    "Vision-language models with an image processor cannot use text-only "
                    f"quantized exporter {ef!r}."
                ),
                remedy="Export as a LoRA adapter or merged 16-bit checkpoint instead.",
                stage_ids=(step.step_id,),
            )
