"""Shared pipeline recipe views, block-category constants, and step inspection helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.company_brain.acl import BRAIN_MODES, CLASSIFICATIONS
from actuator.recipes.compat.traits import (
    _as_float,
    _as_mapping,
    _first_present,
    _first_present_including_false,
)
from actuator.recipes.contracts import CompatLevel, HarnessCompatFinding
from actuator.recipes.stages import PipelineRecipe, parse_step_input_ref

_OFFLINE_TRANSFORMS: frozenset[str] = frozenset({"sft", "dpo", "kto", "orpo", "simpo"})
_ON_POLICY_RL_KINDS: frozenset[str] = frozenset({"grpo", "sdpo", "harness_adapter"})
_ON_POLICY_DISTILL_KINDS: frozenset[str] = frozenset({"self_distill", "sdft", "sdpo", "mopd"})
_SURGERY_KINDS: frozenset[str] = frozenset({"abliterate", "steer"})
_COMPOSITION_KINDS: frozenset[str] = frozenset({"lora_soup", "super_adapter"})
_SOFT_PROMPT_COMPOSITION_KINDS: frozenset[str] = frozenset({"soft_prompt_compose"})
_VERIFICATION_KINDS: frozenset[str] = frozenset(
    {"eval_heldout", "eval_harness", "eval_safety", "eval_epistemic", "eval_quantized", "diff"}
)
_VERIFIER_PREP_KINDS: frozenset[str] = frozenset({"verifier_hygiene", "qualify"})
_HARNESS_OPT_KINDS: frozenset[str] = frozenset(
    {"harness_refine", "coopt", "skillopt_sleep", "joint_evo2"}
)
_WARM_START_KINDS: frozenset[str] = frozenset(
    {"sft", "trace_sft", "trace_repair", "distill", "sdft"}
)
_TRAINING_KINDS: frozenset[str] = frozenset(
    {
        "sft",
        "dpo",
        "kto",
        "orpo",
        "simpo",
        "grpo",
        "reward",
        "distill",
        "qat",
        "circuit_breaker",
        "harness_adapter",
        "coopt",
        "trace_sft",
        "trace_repair",
        "joint_evo2",
        "sdft",
        "sdpo",
        "mopd",
    }
)
_SPECIALIST_TRAINING_KINDS: frozenset[str] = frozenset(
    {"decision", "router", "cartridge", "reward_head"}
)
_ALWAYS_WEIGHT_MODIFYING_KINDS: frozenset[str] = frozenset(
    {
        "sft",
        "dpo",
        "kto",
        "orpo",
        "simpo",
        "grpo",
        "reward",
        "distill",
        "qat",
        "circuit_breaker",
        "harness_adapter",
        "trace_sft",
        "joint_evo2",
        "sdft",
        "sdpo",
        "mopd",
        "abliterate",
        "steer",
        "heal",
        "lora_soup",
        "super_adapter",
        "merge_base",
        "mergekit",
        "convert",
        "rotate",
        "prune_moe",
        "quantize",
        "recover_eora",
    }
)
_PTQ_EXPORT_FORMATS: frozenset[str] = frozenset({"gguf", "vllm", "torchao", "mlx"})
_MANAGED_VERIFIABLE_PREFIXES: tuple[str, ...] = ("harbor:", "vf:", "env:")
_TWO_WAY_SPLIT_MODES: frozenset[str] = frozenset(
    {"two_way", "2way", "2-way", "train_heldout", "train_val"}
)
_NONDETERMINISTIC_ROUTING_MODES: frozenset[str] = frozenset(
    {"random", "per_rollout", "per_rollout_random", "nondeterministic", "uniform_random"}
)
_ADAPTER_CAPABLE_KINDS: frozenset[str] = _TRAINING_KINDS | _COMPOSITION_KINDS | {"abliterate"}
_WEIGHT_REBASE_FOLLOWERS: frozenset[str] = (_TRAINING_KINDS - {"coopt"}) | _SURGERY_KINDS | {"heal"}
_TASK_SYNTH_PLACEHOLDER = "$task_synth"
_ACL_FILTER_PLACEHOLDER = "$acl_filter"
_COMPANY_BRAIN_PLACEHOLDER = "$company_brain"
_COMPANY_BRAIN_SKILLS_PLACEHOLDER = "$company_brain_skills"
_DYNAMIC_DATASET_PLACEHOLDERS: frozenset[str] = frozenset(
    {
        _TASK_SYNTH_PLACEHOLDER,
        "harbor:__task_synth__",
        _ACL_FILTER_PLACEHOLDER,
        "local:__acl_filter__",
        _COMPANY_BRAIN_PLACEHOLDER,
        "local:__company_brain__",
    }
)
_COMPANY_BRAIN_MODES: frozenset[str] = frozenset(BRAIN_MODES)
_COMPANY_BRAIN_CLASSIFICATIONS: frozenset[str] = frozenset(CLASSIFICATIONS)


@dataclass(frozen=True)
class _StepView:
    step_id: str
    kind: str
    enabled: bool = True
    inputs: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    recipe_body: dict[str, Any] = field(default_factory=dict)
    acl_scope: str | None = None
    allow_degraded: bool = False


@dataclass(frozen=True)
class _PipelineView:
    is_multi_step: bool
    model: str | None
    harness: str | None
    acl_scope: str | None
    steps: tuple[_StepView, ...]
    root_doc: dict[str, Any]


def _hf(
    level: CompatLevel,
    code: str,
    block_a: str,
    block_b: str,
    message: str,
    *,
    remedy: str = "",
    stage_ids: tuple[str, ...] = (),
    overridable: bool = False,
    spec_label: str = "",
) -> HarnessCompatFinding:
    return HarnessCompatFinding(
        level=level,
        code=code,
        block_a=block_a,
        block_b=block_b,
        stage_ids=stage_ids,
        message=message,
        remedy=remedy,
        overridable=overridable,
        spec_label=spec_label,
    )


def _add_hf(
    findings: list[HarnessCompatFinding],
    level: CompatLevel,
    code: str,
    block_a: str,
    block_b: str,
    message: str,
    **kw: Any,
) -> None:
    findings.append(_hf(level, code, block_a, block_b, message, **kw))


def _normalize_recipe(recipe: Any) -> _PipelineView:
    if isinstance(recipe, PipelineRecipe):
        return _PipelineView(
            is_multi_step=True,
            model=recipe.model,
            harness=recipe.harness,
            acl_scope=recipe.acl_scope,
            steps=tuple(
                _StepView(
                    s.id,
                    str(s.kind),
                    bool(s.enabled),
                    dict(s.inputs),
                    dict(s.config),
                    dict(s.recipe or {}),
                    s.acl_scope,
                    bool(s.allow_degraded),
                )
                for s in recipe.steps
            ),
            root_doc={},
        )
    if isinstance(recipe, Mapping):
        if "steps" in recipe:
            raw_steps = recipe.get("steps")
            if not isinstance(raw_steps, Sequence) or isinstance(raw_steps, (str, bytes)):
                raise TypeError("recipe['steps'] must be a sequence of step mappings")
            parsed: list[_StepView] = []
            for idx, item in enumerate(raw_steps):
                if not isinstance(item, Mapping):
                    raise TypeError(f"step at index {idx} must be a mapping")
                acl = item.get("acl_scope")
                parsed.append(
                    _StepView(
                        step_id=str(item.get("id") or f"step_{idx}"),
                        kind=str(item.get("kind") or ""),
                        enabled=bool(item.get("enabled", True)),
                        inputs=dict(item["inputs"])
                        if isinstance(item.get("inputs"), Mapping)
                        else {},
                        config=dict(item["config"])
                        if isinstance(item.get("config"), Mapping)
                        else {},
                        recipe_body=dict(item["recipe"])
                        if isinstance(item.get("recipe"), Mapping)
                        else {},
                        acl_scope=str(acl) if acl is not None else None,
                        allow_degraded=bool(item.get("allow_degraded", False)),
                    )
                )
            raw_acl = recipe.get("acl_scope")
            return _PipelineView(
                is_multi_step=True,
                model=str(recipe["model"]) if recipe.get("model") else None,
                harness=str(recipe["harness"]) if recipe.get("harness") else None,
                acl_scope=str(raw_acl) if raw_acl is not None else "org",
                steps=tuple(parsed),
                root_doc=dict(recipe),
            )
        doc = dict(recipe)
        tf = _as_mapping(doc.get("transform"))
        kind = str(tf.get("kind") or doc.get("kind") or "")
        harness = tf.get("harness") or doc.get("harness")
        raw_acl = doc.get("acl_scope")
        step = _StepView(
            str(doc.get("id") or kind or "step_0"),
            kind,
            True,
            {},
            _as_mapping(doc.get("config")),
            doc,
            str(raw_acl) if raw_acl is not None else None,
        )
        return _PipelineView(
            False,
            str(doc["model"]) if doc.get("model") else None,
            str(harness) if harness else None,
            str(raw_acl) if raw_acl is not None else None,
            (step,),
            doc,
        )
    if hasattr(recipe, "transform") and hasattr(recipe, "model"):
        doc = _as_mapping(recipe)
        tf = _as_mapping(doc.get("transform"))
        kind = str(tf.get("kind") or "")
        harness = tf.get("harness") or doc.get("harness")
        raw_acl = doc.get("acl_scope")
        step = _StepView(
            kind or "step_0", kind, True, {}, {}, doc, str(raw_acl) if raw_acl is not None else None
        )
        return _PipelineView(
            False,
            str(doc["model"]) if doc.get("model") else None,
            str(harness) if harness else None,
            str(raw_acl) if raw_acl is not None else None,
            (step,),
            doc,
        )
    raise TypeError(
        (
            "recipe must be a PipelineRecipe, ApplianceRecipe, or recipe mapping; got "
            f"{type(recipe).__name__}"
        )
    )


def _step_sources(step: _StepView, pipeline: _PipelineView) -> tuple[dict[str, Any], ...]:
    body = step.recipe_body
    srcs = [
        step.config,
        _as_mapping(body.get("transform")),
        _as_mapping(body.get("training")),
        _as_mapping(body.get("trainer_args")),
        _as_mapping(body.get("engine_args")),
        _as_mapping(body.get("export")),
        _as_mapping(body.get("eval")),
        body,
    ]
    if pipeline.root_doc and pipeline.root_doc is not body:
        srcs.append(pipeline.root_doc)
    return tuple(s for s in srcs if s)


def _step_model(step: _StepView, pipeline: _PipelineView) -> str | None:
    for key in ("model", "base_model"):
        val = step.config.get(key) or step.recipe_body.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return pipeline.model


def _step_harnesses(step: _StepView, pipeline: _PipelineView) -> list[str]:
    tf = _as_mapping(step.recipe_body.get("transform"))
    for src in (step.config, tf, step.recipe_body, pipeline.root_doc):
        if not src:
            continue
        raw = src.get("harnesses")
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            items = [str(x).strip() for x in raw if str(x).strip()]
            if items:
                return items
        if isinstance(src.get("harness"), str) and src["harness"].strip():
            return [src["harness"].strip()]
    return [pipeline.harness] if pipeline.harness else []


def _step_explicit_harness(step: _StepView, pipeline: _PipelineView) -> bool:
    tf = _as_mapping(step.recipe_body.get("transform"))
    for src in (step.config, tf, step.recipe_body):
        if src and (src.get("harness") or src.get("harnesses") or src.get("use_harness") is True):
            return True
    return not pipeline.is_multi_step and bool(pipeline.harness)


def _step_modifies_weights(step: _StepView) -> bool:
    if step.kind == "coopt":
        wt = step.config.get("weight_train")
        return not (
            wt is False or (isinstance(wt, str) and wt.strip().lower() in ("off", "false", "none"))
        )
    if step.kind == "export":
        return _export_format_of(step) in _PTQ_EXPORT_FORMATS
    return step.kind in _ALWAYS_WEIGHT_MODIFYING_KINDS


def _all_declared_export_formats(step: _StepView) -> tuple[str, ...]:
    body = step.recipe_body
    found: list[str] = []
    for src in (
        step.config,
        _as_mapping(step.config.get("export")),
        _as_mapping(body.get("export")),
        body,
    ):
        for key in ("format", "export_format", "export_mode", "target", "serving_target"):
            if (isinstance(src.get(key), str)) and (src[key].strip()):
                n = src[key].strip().lower()
                if n not in found:
                    found.append(n)
    if step.kind == "quantize":
        for src in (step.config, body):
            for key in ("backend", "runtime"):
                if (isinstance(src.get(key), str)) and (src[key].strip()):
                    n = src[key].strip().lower()
                    if n not in found:
                        found.append(n)
        if not found:
            found.append("gguf")
    return tuple(found)


def _export_format_of(step: _StepView) -> str:
    body = step.recipe_body
    for src in (
        step.config,
        _as_mapping(step.config.get("export")),
        _as_mapping(body.get("export")),
        body,
    ):
        fmt = src.get("format") or src.get("export_format") or src.get("export_mode")
        if (
            isinstance(
                fmt,
                str,
            )
            and fmt.strip()
        ):
            return fmt.strip().lower()
    if step.kind == "quantize":
        for src in (step.config, body):
            fmt = src.get("target") or src.get("backend") or src.get("runtime")
            if isinstance(fmt, str) and fmt.strip():
                return fmt.strip().lower()
    return ""


def _step_produces_cartridge(step: _StepView) -> bool:
    if step.kind == "soft_prompt_compose":
        return True
    tf_kind = (
        str(_as_mapping(_as_mapping(step.recipe_body).get("transform")).get("kind") or "")
        .strip()
        .lower()
    )
    return (tf_kind == "cartridge") if tf_kind else (step.kind == "cartridge")


def _ref_consumes_cartridge(
    ref: Any, sp_step_ids: set[str], *, known_step_ids: set[str] | None = None
) -> bool:
    parsed = parse_step_input_ref(ref, known_step_ids=known_step_ids or sp_step_ids)
    if parsed is None:
        return False
    if parsed[0] == "path":
        cand = parsed[1]
        return (
            isinstance(cand, Path)
            and cand.is_dir()
            and (
                (cand / "cartridge_config.json").is_file()
                or (cand / "cartridge.safetensors").is_file()
            )
        )
    return (
        parsed[1] in sp_step_ids
        or str(parsed[2] or "").strip().lower().replace("-", "_") == "cartridge_bundle"
    )


def _step_has_ptq_export(step: _StepView) -> bool:
    if step.kind == "quantize":
        return True
    if step.kind == "export":
        return _export_format_of(step) in _PTQ_EXPORT_FORMATS
    return (
        str(_as_mapping(step.recipe_body.get("export")).get("format") or "").strip().lower()
        in _PTQ_EXPORT_FORMATS
    )


def _step_quant_spec(step: _StepView) -> str:
    for src in (step.config, _as_mapping(step.recipe_body.get("export")), step.recipe_body):
        for key in ("quant", "quant_type", "gguf_type", "export_grid", "grid", "scheme", "dtype"):
            if isinstance(src.get(key), str) and src[key].strip():
                return src[key].strip().lower()
    return ""


def _step_bits(step: _StepView) -> float | None:
    body = step.recipe_body
    for src in (
        step.config,
        _as_mapping(body.get("export")),
        _as_mapping(body.get("training")),
        body,
    ):
        for key in ("bits", "qat_bits", "quant_bits"):
            val = _as_float(src.get(key))
            if val is not None:
                return val
    return None


def _effective_step_acl(step: _StepView, pipeline: _PipelineView) -> str | None:
    if step.acl_scope is not None:
        return step.acl_scope
    body_acl = step.recipe_body.get("acl_scope")
    if body_acl is not None:
        return str(body_acl)
    return pipeline.acl_scope


def _step_uses_placeholder(step: _StepView, placeholder: str) -> bool:
    tf = _as_mapping(step.recipe_body.get("transform"))
    return any(
        isinstance(src.get(k), str) and src[k].strip() == placeholder
        for src in (step.config, tf, step.recipe_body)
        for k in ("environment", "dataset", "source", "tasks")
    )


def _step_uses_company_brain_skills_placeholder(step: _StepView) -> bool:
    tf = _as_mapping(step.recipe_body.get("transform"))
    for src in (step.config, tf, step.recipe_body):
        for key in ("skald_skill_cards_dir", "skill_cards_dir"):
            if (
                isinstance(src.get(key), str)
                and src[key].strip() == _COMPANY_BRAIN_SKILLS_PLACEHOLDER
            ):
                return True
    skald_on = bool(step.config.get("skald_enabled") or tf.get("skald_enabled"))
    exp_dir = (
        step.config.get("skald_skill_cards_dir")
        or step.config.get("skill_cards_dir")
        or tf.get("skald_skill_cards_dir")
    )
    return skald_on and not exp_dir and _step_uses_placeholder(step, _COMPANY_BRAIN_PLACEHOLDER)


def _step_company_brain_uri(step: _StepView) -> str | None:
    tf = _as_mapping(step.recipe_body.get("transform"))
    for src in (step.config, tf, step.recipe_body):
        for key in ("environment", "dataset", "source", "tasks"):
            if isinstance(src.get(key), str) and src[key].strip().lower().startswith(
                "company_brain:"
            ):
                return src[key].strip()
    return None


def _has_verifiable_reward_in_step(
    step: _StepView, pipeline: _PipelineView, *, enabled_steps: Sequence[_StepView] | None = None
) -> bool:
    tf = _as_mapping(step.recipe_body.get("transform"))
    for src in (step.config, tf, step.recipe_body):
        if src.get("has_verifiable_reward") is True or any(
            src.get(k) for k in ("verifier", "verifiers", "reward_fn", "reward_callable")
        ):
            return True
        rew = src.get("reward")
        if callable(rew) or (isinstance(rew, str) and rew.strip()):
            return True
        if any(
            isinstance(src.get(k), str)
            and (
                src[k].strip().lower().startswith(_MANAGED_VERIFIABLE_PREFIXES)
                or src[k].strip() == _TASK_SYNTH_PLACEHOLDER
            )
            for k in ("environment", "dataset", "source", "tasks")
        ):
            return True
        if str(src.get("task_format") or "").strip().lower() in ("harbor", "verifiers", "openenv"):
            return True
        if src.get("task_dir") and (
            step.kind in ("harness_adapter", "coopt") or _step_harnesses(step, pipeline)
        ):
            return True
    if step.kind in _VERIFIER_PREP_KINDS and not str(step.config.get("dataset") or "").strip():
        seq = (
            enabled_steps
            if enabled_steps is not None
            else tuple(s for s in pipeline.steps if s.enabled)
        )
        for other in seq:
            if other is step or other.step_id == step.step_id:
                return False
            if other.kind == "task_synth":
                return True
    return False


def _pipeline_has_deterministic_verifier(
    step: _StepView, enabled_steps: Sequence[_StepView], pipeline: _PipelineView
) -> bool:
    found, det = _first_present_including_false(
        _step_sources(step, pipeline), ("deterministic_verifier", "has_deterministic_verifier")
    )
    if found and isinstance(det, bool):
        return det
    for s in enabled_steps:
        if s.kind in ("verifier_hygiene", "task_synth"):
            return True
        tf = _as_mapping(s.recipe_body.get("transform"))
        for src in (s.config, tf, s.recipe_body):
            if any(
                isinstance(src.get(k), str)
                and (
                    src[k].strip().lower().startswith(_MANAGED_VERIFIABLE_PREFIXES)
                    or src[k].strip() == _TASK_SYNTH_PLACEHOLDER
                )
                for k in ("environment", "dataset", "source", "tasks")
            ):
                return True
            if isinstance(src.get("reward"), str) and src["reward"].strip().lower().startswith(
                ("verifier:", "env:", "harbor:", "vf:")
            ):
                return True
    return False


def _efficiency_shaper_active(
    step: _StepView, pipeline: _PipelineView
) -> tuple[bool, dict[str, Any]]:
    sources = _step_sources(step, pipeline)
    shaper = next(
        (
            dict(src[k])
            for src in sources
            for k in ("efficiency_shaper", "reward_shaper")
            if isinstance(src.get(k), Mapping)
        ),
        {},
    )
    w = _as_float(shaper.get("weight") if shaper else None)
    if w is None:
        w = _as_float(shaper.get("efficiency_weight") if shaper else None)
    if w is None:
        w = _as_float(_first_present(sources, ("efficiency_weight",))[1])
    if w is not None:
        return w > 0.0, shaper
    found, flag = _first_present_including_false(
        sources, ("efficiency_shaping", "enable_efficiency_shaper")
    )
    return bool((found and flag is True) or shaper.get("enabled") is True), shaper


def _find_group_judge_in_reward(reward: Any) -> str | None:
    if not isinstance(reward, str):
        return None
    return next(
        (p.strip() for p in reward.split(",") if p.strip().lower().startswith("judge:group:")), None
    )


def _extract_group_judge_model(step: _StepView, pipeline: _PipelineView) -> str | None:
    tf = _as_mapping(step.recipe_body.get("transform"))
    for src in (step.config, tf, step.recipe_body):
        found = _find_group_judge_in_reward(src.get("reward"))
        if found:
            return found
        for k in ("judge_group", "group_judge"):
            if isinstance(src.get(k), str) and src[k].strip():
                return src[k].strip()
        if step.kind == "judge_group":
            for k in ("judge", "judge_model", "model"):
                if isinstance(src.get(k), str) and src[k].strip():
                    return src[k].strip()
    return (
        _find_group_judge_in_reward(pipeline.root_doc.get("reward"))
        if (not pipeline.is_multi_step and pipeline.root_doc)
        else None
    )


def _extract_verdict_judges(
    enabled_steps: Sequence[_StepView], pipeline: _PipelineView
) -> list[tuple[str, str]]:
    judges: list[tuple[str, str]] = []
    for s in enabled_steps:
        body = s.recipe_body
        ev = _as_mapping(s.recipe_body.get("eval"))
        if s.kind in ("eval_harness", "eval_heldout", "eval_safety", "eval_epistemic"):
            val = next(
                (
                    s.config[k].strip()
                    for k in ("judge", "verdict_judge", "eval_judge", "grader")
                    if isinstance(s.config.get(k), str) and s.config[k].strip()
                ),
                None,
            )
            if val:
                judges.append((s.step_id, val))
        for src in (ev, body):
            val = (
                (src.get("verdict_judge") or src.get("eval_judge"))
                if (s.kind == "judge_group" and src is body)
                else (src.get("judge") or src.get("verdict_judge") or src.get("eval_judge"))
            )
            if isinstance(val, str) and val.strip():
                judges.append((s.step_id, val.strip()))
            if isinstance(src.get("mode"), str) and src["mode"].strip().lower().startswith(
                "judge:"
            ):
                judges.append((s.step_id, src["mode"].strip()))
    if pipeline.root_doc:
        single_jg = (
            not pipeline.is_multi_step
            and len(enabled_steps) == 1
            and enabled_steps[0].kind == "judge_group"
        )
        for src in (_as_mapping(pipeline.root_doc.get("eval")), pipeline.root_doc):
            val = (
                (src.get("verdict_judge") or src.get("eval_judge"))
                if (single_jg and src is pipeline.root_doc)
                else (src.get("verdict_judge") or src.get("eval_judge") or src.get("judge"))
            )
            if isinstance(val, str) and val.strip():
                judges.append(("eval", val.strip()))
            if isinstance(src.get("mode"), str) and src["mode"].strip().lower().startswith(
                "judge:"
            ):
                judges.append(("eval", src["mode"].strip()))
    return list(dict.fromkeys(judges))


def _step_emits_merged_16bit(step: _StepView, *, step_model: str | None = None) -> bool:
    """Return True when a Stage 1/2 training or surgery step emits 16-bit weights rather than a LoRA adapter."""
    body = step.recipe_body
    exp_sec = _as_mapping(step.recipe_body.get("export"))
    tr = _as_mapping(step.recipe_body.get("training"))
    exp_mode = (
        str(
            step.config.get("export_mode") or body.get("export_mode") or exp_sec.get("format") or ""
        )
        .strip()
        .lower()
    )
    if step.kind == "abliterate":
        tf = _as_mapping(body.get("transform"))
        surg = _as_mapping(tf.get("surgery"))
        if (
            str(
                step.config.get("tool")
                or step.config.get("method")
                or tf.get("tool")
                or surg.get("engine")
                or "actuator"
            )
            .strip()
            .lower()
            == "heretic"
        ):
            return True
        return (
            str(surg.get("output") or step.config.get("output") or exp_mode or "merged")
            .strip()
            .lower()
            != "adapter"
        )
    if step.kind == "circuit_breaker":
        return exp_mode == "merged"
    if exp_mode == "lora-gguf":
        return False
    lora_val = body.get("lora") if "lora" in body else step.config.get("lora")
    if exp_mode == "merged" or lora_val is False:
        return True
    if (
        str(tr.get("engine") or step.config.get("engine") or "").strip().lower() == "mlx"
        and step_model
    ):
        from actuator.adapters.mlx import is_prequantized_mlx_base

        if is_prequantized_mlx_base(step_model, read_hub=False):
            return True
    has_lora = (
        lora_val not in (None, False)
        or step.config.get("lora_rank") is not None
        or step.config.get("lora_alpha") is not None
    )
    if step.kind == "qat" and not has_lora:
        return True
    explicit_null = ("lora" in body and body.get("lora") is None) or (
        "lora" in step.config and step.config.get("lora") is None
    )
    has_spec = bool(
        body.get("transform")
        or body.get("training")
        or body.get("budget")
        or "lora" in body
        or step.config.get("dataset")
        or step.config.get("steps") is not None
        or step.config.get("epochs") is not None
        or step.config.get("budget")
    )
    return (has_spec or explicit_null) and not has_lora
