"""Linear pipeline sequence compatibility validation (``stages:`` and ``steps:``)."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from types import SimpleNamespace
from typing import Any

from actuator.recipes.compat._artifacts import (
    _canonical_data_ref,
    _check_data_overlap,
    _local_run_has_unseen_split,
)
from actuator.recipes.compat.rules_transform import validate_block
from actuator.recipes.compat.traits import (
    ModelTraits,
    _norm_artifact_kind,
    _normalize_kv,
    _resolve_host,
    inspect_model_traits,
)
from actuator.recipes.contracts import (
    BLOCKS,
    GGUF_DROPS_OUTPUT,
    ArtifactKind,
    CompatIssue,
    CompatReport,
    worst_state,
)
from actuator.recipes.hardware import Machine

_POST_CONVERT_ONLY_STAGES: frozenset[str] = frozenset(
    {"rotate", "prune", "export", "recover", "eval"}
)
_QUANTIZED_EVAL_SPECS: frozenset[str] = frozenset({"quantized", "long-context", "agent-env"})
_QUANTIZED_ARTIFACT_KINDS: frozenset[str] = frozenset(
    {"gguf", "compressed-tensors", "mlx", "torchao"}
)
_WEIGHT_MUTATING_KINDS: frozenset[str] = frozenset(
    {"train", "merge", "surgery", "convert", "rotate", "prune", "export"}
)


class _StageView:
    """Lightweight attribute/dict view over a stage mapping or ``StepSpec``."""

    def __init__(self, data: Mapping[str, Any], fields_set: Collection[str] | None = None) -> None:
        self._data = dict(data)
        self.model_fields_set = set(fields_set) if fields_set is not None else set(self._data)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return self._data.get(name)

    def model_dump(self, mode: str = "python") -> dict[str, Any]:
        _ = mode
        return dict(self._data)


def _step_to_stage_view(step: Any) -> _StageView:
    """Project a unified ``steps:`` StepSpec onto the stage view expected by sequence rules."""
    kind = str(getattr(step, "kind", "") or "").strip().lower()
    cfg = dict(getattr(step, "config", None) or {})
    body = dict(getattr(step, "recipe", None) or {})
    if kind == "merge_base":
        return _StageView(
            {"kind": "merge", "mode": cfg.get("method") or cfg.get("mode") or "adapter"}
        )
    if kind == "mergekit":
        return _StageView({"kind": "merge", "mode": "mergekit", **cfg})
    if kind == "abliterate":
        return _StageView({"kind": "surgery", **cfg})
    if kind == "prune_moe":
        return _StageView({"kind": "prune", **cfg})
    if kind == "quantize":
        fmt = str(cfg.get("format") or "gguf").strip().lower()
        return _StageView(
            {"kind": "export", "runtime": fmt, **{k: v for k, v in cfg.items() if k != "format"}}
        )
    if kind == "recover_eora":
        return _StageView({"kind": "recover", **cfg})
    if kind in ("eval_quantized", "eval_safety", "eval_epistemic", "eval_heldout"):
        ev = (
            "quantized,long-context"
            if (kind == "eval_quantized" and cfg.get("long_context"))
            else (
                "quantized"
                if kind == "eval_quantized"
                else (
                    "safety"
                    if kind == "eval_safety"
                    else ("epistemic" if kind == "eval_epistemic" else None)
                )
            )
        )
        return _StageView({"kind": "eval", **({"eval": ev} if ev else {}), **cfg})
    if kind in ("convert", "rotate", "kernel_opt"):
        return _StageView({"kind": kind, **cfg})
    merged = {**body, **cfg, "kind": "train", "method": cfg.get("method") or kind}
    return _StageView(merged, fields_set=set(merged))


def _coerce_sequence_recipe(recipe: Any) -> Any:
    """Accept a linear ``stages:`` dict, a ``steps:`` ``PipelineRecipe``, or an object with ``.stages``."""
    if isinstance(recipe, Mapping):
        raw_stages = recipe.get("stages")
        if isinstance(raw_stages, Sequence) and not isinstance(raw_stages, (str, bytes)):
            stages = tuple(_StageView(s) if isinstance(s, Mapping) else s for s in raw_stages)
            return SimpleNamespace(
                name=recipe.get("name"),
                model=str(recipe.get("model") or ""),
                calibration_data=recipe.get("calibration_data"),
                eval_data=recipe.get("eval_data"),
                stages=stages,
            )
        from actuator.recipes.stages import parse_pipeline_recipe

        recipe = parse_pipeline_recipe(recipe)
    if hasattr(recipe, "stages") and not hasattr(recipe, "steps"):
        return recipe
    if hasattr(recipe, "steps"):
        enabled = [s for s in recipe.steps if getattr(s, "enabled", True)]
        return SimpleNamespace(
            name=getattr(recipe, "name", None),
            model=str(getattr(recipe, "model", None) or ""),
            calibration_data=getattr(recipe, "calibration_data", None),
            eval_data=getattr(recipe, "eval_data", None),
            stages=tuple(_step_to_stage_view(s) for s in enabled),
        )
    raise TypeError(
        f"validate_sequence expected a pipeline recipe or mapping, got {type(recipe).__name__}"
    )


def _stage_to_block_name(stage: Any) -> str:
    if stage.kind == "export":
        return f"export-{stage.runtime or 'gguf'}"
    if stage.kind == "recover":
        return "recover-eora"
    if stage.kind == "eval":
        return "eval-quantized"
    return str(stage.kind)


def _stage_options(stage: Any) -> dict[str, Any]:
    data = stage.model_dump(mode="python") if hasattr(stage, "model_dump") else dict(stage)
    if stage.kind == "train":
        data["_export_mode_explicit"] = "export_mode" in getattr(stage, "model_fields_set", set())
        training = data.get("training") or {}
        if isinstance(training, Mapping):
            for key in ("qat_scheme", "qat_warmup_steps", "fp8_training", "engine"):
                if data.get(key) is None and training.get(key) is not None:
                    data[key] = training.get(key)
    return data


def _train_emits_kind(
    stage: Any,
    *,
    current_kind: ArtifactKind = "hf-16bit",
    model_ref: str | None = None,
    allow_hub: bool = False,
) -> ArtifactKind:
    """Predict the effective artifact kind emitted by a linear ``TrainStage``."""
    if str(getattr(stage, "export_mode", "adapter") or "adapter").strip().lower() == "merged":
        return "hf-16bit"
    transform = getattr(stage, "transform", None)
    raw_method = (
        transform.get("kind")
        if (isinstance(transform, Mapping) and transform.get("kind"))
        else getattr(stage, "method", "sft")
    )
    method = (
        "circuit_breaker"
        if str(raw_method or "sft").strip().lower() == "circuit-breaker"
        else str(raw_method or "sft").strip().lower()
    )
    if method == "abliterate":
        surg = transform.get("surgery") if isinstance(transform, Mapping) else None
        return (
            "peft-adapter"
            if str((surg.get("output") if isinstance(surg, Mapping) else None) or "adapter")
            .strip()
            .lower()
            == "adapter"
            else "hf-16bit"
        )
    lora = getattr(stage, "lora", None)
    if lora is False:
        return "hf-16bit"
    if lora is None:
        return "peft-adapter" if method == "circuit_breaker" else "hf-16bit"
    engine = getattr(stage, "engine", None)
    if engine is None and isinstance(getattr(stage, "training", None), Mapping):
        engine = stage.training.get("engine")
    if str(engine or "").strip().lower() == "mlx":
        if _norm_artifact_kind(current_kind) == "mlx":
            return "hf-16bit"
        if model_ref:
            from actuator.adapters.mlx import is_prequantized_mlx_base

            if is_prequantized_mlx_base(model_ref, read_hub=allow_hub):
                return "hf-16bit"
    return "peft-adapter"


def _simulate_convert_layout(
    *,
    num_layers: int | None,
    full_attn_ratio: float | None,
    full_attn_layers: Sequence[int] | None,
) -> tuple[int | None, bool, tuple[str, ...] | None]:
    from actuator.doors.convert import fixed_interval, select_full_attention_layers

    explicit = (
        tuple(sorted({int(i) for i in full_attn_layers})) if full_attn_layers is not None else None
    )
    if num_layers is not None and num_layers > 0:
        if explicit is not None and any(i < 0 or i >= num_layers for i in explicit):
            return None, True, None
        full_set = set(
            select_full_attention_layers(
                num_layers,
                full_attn_ratio=0.25 if full_attn_ratio is None else float(full_attn_ratio),
                explicit_layers=explicit,
            )
        )
        ltypes = tuple(
            "full_attention" if i in full_set else "linear_attention" for i in range(num_layers)
        )
        iv = fixed_interval(ltypes)
        return iv, iv is None, ltypes
    if explicit is not None:
        if not explicit:
            return None, True, None
        step = explicit[0] + 1
        if step < 1:
            return None, True, None
        return (
            (step, False, None)
            if tuple(step * (j + 1) - 1 for j in range(len(explicit))) == explicit
            else (None, True, None)
        )
    ratio = 0.25 if full_attn_ratio is None else float(full_attn_ratio)
    if ratio <= 0.0:
        return None, True, None
    inv = 1.0 / ratio
    nearest = round(inv)
    return (
        (int(nearest), False, None)
        if (nearest >= 1 and abs(inv - nearest) < 1e-6)
        else (None, True, None)
    )


def _check_global_overlaps(recipe: Any, all_issues: list[CompatIssue]) -> set[tuple[str, str]]:
    cal_refs: list[tuple[str, str]] = []
    eval_refs: list[tuple[str, str]] = []
    tc = _canonical_data_ref(recipe.calibration_data)
    if tc:
        cal_refs.append(("recipe.calibration_data", tc))
    te = _canonical_data_ref(recipe.eval_data)
    if te:
        eval_refs.append(("recipe.eval_data", te))
    for idx, st in enumerate(recipe.stages):
        sc = _canonical_data_ref(getattr(st, "calibration_data", None))
        if sc:
            cal_refs.append((f"stages[{idx}].calibration_data", sc))
        if st.kind == "convert":
            for fld in ("web_data", "chat_data"):
                sv = _canonical_data_ref(getattr(st, fld, None))
                if sv:
                    cal_refs.append((f"stages[{idx}].{fld}", sv))
        se = _canonical_data_ref(
            getattr(st, "eval_data", None)
            or (getattr(st, "data", None) if st.kind == "eval" else None)
        )
        if se:
            eval_refs.append((f"stages[{idx}].eval_data", se))
    reported: set[tuple[str, str]] = set()
    for cs, cv in cal_refs:
        for es, ev in eval_refs:
            if (cv, ev) not in reported:
                ov = _check_data_overlap(cv, ev, block="pipeline", cal_label=cs, eval_label=es)
                if ov:
                    reported.add((cv, ev))
                    all_issues.append(ov)
    return reported


def _check_goal_conflict(recipe: Any, all_issues: list[CompatIssue]) -> None:
    has_ps = False
    has_ref = False
    for st in recipe.stages:
        opts = _stage_options(st)
        if st.kind == "train":
            ctrl = opts.get("control") if isinstance(opts.get("control"), Mapping) else {}
            pres = ctrl.get("preserve") if isinstance(ctrl.get("preserve"), Mapping) else {}
            if bool(opts.get("preserve_safety")) or bool(pres.get("safety_anchor")):
                has_ps = True
        elif st.kind == "surgery":
            params = opts.get("params") if isinstance(opts.get("params"), Mapping) else {}
            if (
                str(opts.get("method") or "actuator").strip().lower() == "heretic"
                or str(opts.get("mode") or params.get("mode") or "refusal").strip().lower()
                == "refusal"
            ):
                has_ref = True
    if has_ps and has_ref:
        all_issues.append(
            CompatIssue(
                state="degraded",
                code="goal_conflict_preserve_safety_refusal",
                block="surgery",
                message=(
                    "Pipeline combines `train(preserve_safety=True)` with "
                    "`surgery(mode=refusal)`, which have opposing behavioral objectives."
                ),
                remedy=(
                    "Use `mode: overrefusal` or `mode: topic` with `protect: "
                    "safety:harmful`, or remove `preserve_safety`."
                ),
                facts={"preserve_safety": True, "surgery_mode": "refusal"},
            )
        )


def _record_stage_order_issues(
    idx: int,
    stage: Any,
    block: str,
    opts: Mapping[str, Any],
    st: dict[str, Any],
    all_issues: list[CompatIssue],
) -> None:
    cur = st["traits"]
    if stage.kind == "convert" and st["post_convert"]:
        seen = list(dict.fromkeys(st["post_convert"]))
        all_issues.append(
            CompatIssue(
                state="incompatible",
                code="compat_conflict",
                block="convert",
                message=(
                    f"Stage {idx} (`convert`) cannot run after `{', '.join(seen)}`; "
                    "architecture conversion must precede rotate, prune, export, recover, "
                    "and eval."
                ),
                remedy=f"Move `convert` before `{seen[0]}`.",
                facts={"stage_index": idx, "preceded_by": seen},
            )
        )
    if st["has_eora"] and stage.kind in _WEIGHT_MUTATING_KINDS:
        all_issues.append(
            CompatIssue(
                state="incompatible",
                code="mutation_after_eora",
                block=block,
                message=(
                    f"Stage {idx} (`{block}`) mutates or requantizes weights after "
                    "`recover-eora`, invalidating the EoRA adapter."
                ),
                remedy="Keep `recover` after final quantization; only `eval` may follow.",
                facts={"stage_index": idx, "block": block},
            )
        )
    if stage.kind == "merge" and cur.artifact_kind == "peft-adapter":
        all_issues.append(
            CompatIssue(
                state="ordered",
                code="ordered_merge_adapter",
                block=block,
                message="LoRA adapter is merged into 16-bit weights before downstream stages.",
                remedy="Keep `merge` before `rotate`, `prune`, or `export`.",
                facts={"stage_index": idx},
            )
        )
    if stage.kind == "surgery":
        if st["basis_rotated"]:
            all_issues.append(
                CompatIssue(
                    state="incompatible",
                    code="surgery_after_rotate",
                    block=block,
                    message=(
                        f"Stage {idx} (`surgery`) runs after offline weight rotation "
                        "(`rotate`), invalidating directional surgery."
                    ),
                    remedy="Move `surgery` strictly before `rotate` (and before `export`).",
                    facts={"stage_index": idx, "basis_rotated": True},
                )
            )
        sp = opts.get("params") if isinstance(opts.get("params"), Mapping) else {}
        smeth = str(opts.get("method") or "actuator").strip().lower()
        smode = str(opts.get("mode") or sp.get("mode") or "refusal").strip().lower()
        sheal = bool(opts.get("heal") or sp.get("heal"))
        if st["has_cb"] and smode == "overrefusal":
            all_issues.append(
                CompatIssue(
                    state="ordered",
                    code="ordered_circuit_breaker_before_overrefusal",
                    block=block,
                    message="Circuit breaker hardening precedes over-refusal calibration.",
                    remedy=(
                        "Keep `train(method=circuit_breaker)` before `surgery(mode=overrefusal)`."
                    ),
                    facts={"stage_index": idx, "mode": smode},
                )
            )
        elif st["has_train"] and cur.artifact_kind in ("hf-16bit", "peft-adapter"):
            all_issues.append(
                CompatIssue(
                    state="ordered",
                    code="ordered_train_before_surgery",
                    block=block,
                    message="Surgery runs after training on 16-bit weights.",
                    remedy="Keep `train` before `surgery` and `surgery` before `rotate`/`export`.",
                    facts={"stage_index": idx, "method": smeth, "mode": smode},
                )
            )
        if sheal and cur.artifact_kind in ("hf-16bit", "peft-adapter"):
            all_issues.append(
                CompatIssue(
                    state="ordered",
                    code="ordered_surgery_heal",
                    block=block,
                    message=(
                        "Post-surgery KL recovery healing runs immediately after directional "
                        "orthogonalization on 16-bit weights."
                    ),
                    remedy="Keep `heal: true` inside `surgery` before any `export` stage.",
                    facts={"stage_index": idx, "heal": True},
                )
            )
    if stage.kind == "rotate" and st["has_surgery"]:
        all_issues.append(
            CompatIssue(
                state="ordered",
                code="ordered_surgery_before_rotate",
                block=block,
                message=(
                    "Surgery runs on 16-bit weights strictly before offline orthogonal rotation."
                ),
                remedy="Keep `surgery` strictly before `rotate` and `export`.",
                facts={"stage_index": idx},
            )
        )
    if stage.kind == "export" and st["has_surgery"]:
        all_issues.append(
            CompatIssue(
                state="ordered",
                code="ordered_surgery_heal_before_export"
                if st["has_surgery_heal"]
                else "ordered_surgery_before_export",
                block=block,
                message="Directional surgery runs on 16-bit weights before quantization/export.",
                remedy="Keep `surgery` strictly before `export`.",
                facts={"stage_index": idx, "healed": st["has_surgery_heal"]},
            )
        )
    if stage.kind == "export" and st["basis_rotated"]:
        all_issues.append(
            CompatIssue(
                state="ordered",
                code="ordered_rotate_before_export",
                block=block,
                message="Offline weight rotation precedes quantization/export.",
                remedy="Keep `rotate` strictly before `export`.",
                facts={"stage_index": idx},
            )
        )
    if stage.kind in {"rotate", "export"} and st["has_convert"]:
        all_issues.append(
            CompatIssue(
                state="ordered",
                code=f"ordered_convert_before_{stage.kind}",
                block=block,
                message=(
                    f"Architecture conversion runs on 16-bit dense weights before `{stage.kind}`."
                ),
                remedy=f"Keep `convert` strictly before `{stage.kind}`.",
                facts={"stage_index": idx},
            )
        )
    if (
        stage.kind == "recover"
        and cur.artifact_kind == "compressed-tensors"
        and st["has_ref_16bit"]
    ):
        all_issues.append(
            CompatIssue(
                state="ordered",
                code="ordered_eora_after_vllm_export",
                block=block,
                message=(
                    "`recover-eora` runs on the quantized compressed-tensors checkpoint "
                    "paired with the 16-bit reference."
                ),
                remedy="Do not requantize after `recover`.",
                facts={"stage_index": idx},
            )
        )


def _advance_sequence_state(
    stage: Any,
    block: str,
    opts: Mapping[str, Any],
    st: dict[str, Any],
    recipe: Any,
    allow_hub: bool,
) -> None:
    cur: ModelTraits = st["traits"]
    if stage.kind == "train":
        mref = (
            recipe.model
            if not (
                st["has_train"]
                or st["has_convert"]
                or st["has_surgery"]
                or st["basis_rotated"]
                or st["experts_pruned"]
            )
            else None
        )
        emitted = _train_emits_kind(
            stage, current_kind=cur.artifact_kind, model_ref=mref, allow_hub=allow_hub
        )
        st["has_train"], st["last_q_kind"] = True, None
        if str(opts.get("method") or "sft").strip().lower() in (
            "circuit_breaker",
            "circuit-breaker",
        ):
            st["has_cb"] = True
        upd = {**cur.__dict__, "artifact_kind": emitted}
        if emitted == "hf-16bit" and cur.artifact_kind == "mlx":
            upd["quantization_config"] = None
        st["traits"] = ModelTraits(**upd)
        if emitted == "hf-16bit":
            st["has_ref_16bit"] = True
    elif stage.kind == "merge":
        st["last_q_kind"], st["has_ref_16bit"] = None, True
        st["traits"] = ModelTraits(**{**cur.__dict__, "artifact_kind": "hf-16bit"})
    elif stage.kind == "convert":
        iv, non_iv, ltypes = _simulate_convert_layout(
            num_layers=cur.num_hidden_layers,
            full_attn_ratio=opts.get("full_attn_ratio"),
            full_attn_layers=opts.get("full_attn_layers"),
        )
        st["has_convert"], st["last_q_kind"], st["has_ref_16bit"] = True, None, True
        st["traits"] = ModelTraits(
            **{
                **cur.__dict__,
                "artifact_kind": "hf-16bit",
                "architectures": ("Qwen3_5ForCausalLM",),
                "model_type": "qwen3_5_text",
                "quantization_config": None,
                "is_moe": False,
                "is_mla": False,
                "is_fused_qkv": False,
                "gguf_drops_output": False,
                "num_nextn_predict_layers": 0,
                "is_hybrid": True,
                "layer_types": ltypes,
                "full_attention_interval": iv,
                "non_interval_hybrid": non_iv,
                "config_loaded": True,
            }
        )
    elif stage.kind == "rotate":
        st["last_q_kind"], st["basis_rotated"], st["embeddings_untied"], st["has_ref_16bit"] = (
            None,
            True,
            True,
            True,
        )
        st["traits"] = ModelTraits(
            **{
                **cur.__dict__,
                "artifact_kind": "hf-16bit",
                "tie_word_embeddings": False,
                "gguf_drops_output": any(a in GGUF_DROPS_OUTPUT for a in cur.architectures),
            }
        )
    elif stage.kind == "prune":
        st["last_q_kind"], st["experts_pruned"], st["has_ref_16bit"] = None, True, True
        st["traits"] = ModelTraits(**{**cur.__dict__, "artifact_kind": "hf-16bit"})
    elif stage.kind == "surgery":
        sp = opts.get("params") if isinstance(opts.get("params"), Mapping) else {}
        st["last_q_kind"], st["has_surgery"] = None, True
        if bool(opts.get("heal") or sp.get("heal")):
            st["has_surgery_heal"] = True
        smeth = str(opts.get("method") or "actuator").strip().lower()
        sout = str(opts.get("output") or sp.get("output") or "merged").strip().lower()
        em: ArtifactKind = (
            "peft-adapter"
            if (smeth in ("actuator", "spellbreaker") and sout == "adapter")
            else "hf-16bit"
        )
        st["traits"] = ModelTraits(**{**cur.__dict__, "artifact_kind": em})
        if em == "hf-16bit":
            st["has_ref_16bit"] = True
    elif stage.kind == "export":
        em = BLOCKS[block].emits
        st["last_rt"], st["last_kv"], st["last_q_kind"] = (
            (stage.runtime or "gguf"),
            _normalize_kv(opts.get("kv_quant")),
            em,
        )
        st["traits"] = ModelTraits(**{**cur.__dict__, "artifact_kind": em})
    elif stage.kind == "recover":
        st["has_eora"] = True
        st["traits"] = ModelTraits(**{**cur.__dict__, "artifact_kind": "peft-adapter"})
    if stage.kind in _POST_CONVERT_ONLY_STAGES:
        st["post_convert"].append(stage.kind)


def validate_sequence(
    recipe: Any,
    *,
    machine: Machine | None = None,
    allow_hub: bool = False,
    export_anyway: bool = False,
    host_os: str | None = None,
    host_arch: str | None = None,
    require_data: bool = False,
    available_stages: Collection[str] | None = None,
) -> CompatReport:
    """Validate a linear ``stages:`` or ``steps:`` pipeline before loading weights."""
    seq = _coerce_sequence_recipe(recipe)
    resolved_machine, os_name, arch_name = _resolve_host(machine, host_os, host_arch)
    init = inspect_model_traits(seq.model, allow_hub=allow_hub)
    all_issues: list[CompatIssue] = []
    overlap_reported = _check_global_overlaps(seq, all_issues)
    _check_goal_conflict(seq, all_issues)
    st: dict[str, Any] = {
        "traits": init,
        "has_ref_16bit": init.artifact_kind == "hf-16bit",
        "has_train": False,
        "has_cb": False,
        "has_surgery": False,
        "has_surgery_heal": False,
        "has_convert": False,
        "post_convert": [],
        "has_unseen": _local_run_has_unseen_split(seq.model),
        "active_cal": seq.calibration_data,
        "basis_rotated": False,
        "embeddings_untied": init.tie_word_embeddings is False,
        "experts_pruned": False,
        "has_eora": False,
        "last_q_kind": init.artifact_kind
        if init.artifact_kind in _QUANTIZED_ARTIFACT_KINDS
        else None,
        "last_rt": None,
        "last_kv": None,
    }
    for idx, stage in enumerate(seq.stages, start=1):
        block = _stage_to_block_name(stage)
        opts = _stage_options(stage)
        _record_stage_order_issues(idx, stage, block, opts, st, all_issues)
        stage_traits: ModelTraits = st["traits"]
        run_kld = False
        if stage.kind == "eval":
            raw_ev = stage.eval
            ev_specs = (
                ()
                if raw_ev is None
                else (
                    tuple(p.strip() for p in raw_ev.split(",") if p.strip())
                    if isinstance(raw_ev, str)
                    else tuple(p.strip() for it in raw_ev for p in str(it).split(",") if p.strip())
                )
            )
            ev_set = {s.lower() for s in ev_specs}
            imp_q = (
                not ev_specs
                and not stage.behavioral_checks
                and stage_traits.artifact_kind in _QUANTIZED_ARTIFACT_KINDS
            )
            run_kld = ("quantized" in ev_set) or imp_q
            if bool(ev_set & _QUANTIZED_EVAL_SPECS) or imp_q:
                eff_q = (
                    stage_traits.artifact_kind
                    if stage_traits.artifact_kind in _QUANTIZED_ARTIFACT_KINDS
                    else (
                        st["last_q_kind"]
                        if (stage_traits.artifact_kind == "peft-adapter" and st["has_eora"])
                        else None
                    )
                )
                if eff_q is not None:
                    if stage_traits.artifact_kind != eff_q:
                        stage_traits = ModelTraits(
                            **{**stage_traits.__dict__, "artifact_kind": eff_q}
                        )
                else:
                    all_issues.append(
                        CompatIssue(
                            state="incompatible",
                            code="artifact_kind_mismatch",
                            block="eval-quantized",
                            message=(
                                f"Stage {idx} (`eval: {', '.join(ev_specs) or 'quantized'}`) "
                                "requires a preceding quantized artifact, but the active "
                                f"artifact is unquantized {stage_traits.artifact_kind!r}."
                            ),
                            remedy=(
                                "Add a quantized `export` stage before `eval: quantized`, or "
                                "use a non-quantized evaluation spec."
                            ),
                            facts={
                                "stage_index": idx,
                                "artifact_kind": stage_traits.artifact_kind,
                                "runtime": str(opts.get("runtime") or "auto").strip().lower(),
                                "eval": list(ev_specs),
                            },
                        )
                    )
        stage_cal = opts.get("calibration_data")
        stage_eval = (
            opts.get("eval_data")
            or (opts.get("data") if stage.kind == "eval" else None)
            or seq.eval_data
        )
        rep = validate_block(
            block,
            stage_traits,
            options=opts,
            machine=resolved_machine,
            export_anyway=export_anyway,
            calibration_data=stage_cal or st["active_cal"],
            eval_data=stage_eval,
            host_os=os_name,
            host_arch=arch_name,
            has_reference_16bit=st["has_ref_16bit"],
            basis_rotated=st["basis_rotated"],
            embeddings_untied=st["embeddings_untied"],
            experts_pruned=st["experts_pruned"],
            last_export_runtime=st["last_rt"],
            last_export_kv_quant=st["last_kv"],
            require_data=require_data,
            has_prior_train=st["has_train"],
            allow_unavailable=(available_stages is not None and stage.kind in available_stages),
        )
        for iss in rep.issues:
            if (iss.code == "calibration_eval_overlap" and overlap_reported) or (
                iss.code == "offline_missing"
                and any(e.code == "offline_missing" for e in all_issues)
            ):
                continue
            all_issues.append(iss)
        if (
            stage.kind == "eval"
            and run_kld
            and not st["has_train"]
            and not st["has_unseen"]
            and not stage_eval
        ):
            all_issues.append(
                CompatIssue(
                    state="incompatible" if require_data else "degraded",
                    code="eval_data_missing",
                    block="eval-quantized",
                    message=(
                        "Quantized evaluation stage requires unseen evaluation rows, but "
                        "this pipeline has no prior `train` stage, no held-out split, and no "
                        "`eval_data`."
                    ),
                    remedy="Pass `--eval-data FILE` (or set `eval_data` in the pipeline recipe).",
                    facts={"stage_index": idx},
                )
            )
        if stage_cal:
            st["active_cal"] = str(stage_cal)
        _advance_sequence_state(stage, block, opts, st, seq, allow_hub)
    return CompatReport(state=worst_state(all_issues), issues=tuple(all_issues))


validate_pipeline = validate_sequence
