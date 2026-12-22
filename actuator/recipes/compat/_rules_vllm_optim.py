"""Single-source shared training, optimizer, vLLM, and vocab_adapt rules + report projections."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.compat._rules_vllm_sharing import (
    SharedVllmOptimInput as SharedVllmOptimInput,
    collect_custom_optim_hits as collect_custom_optim_hits,
    collect_vllm_sharing_hits as collect_vllm_sharing_hits,
)
from actuator.recipes.compat.traits import _as_mapping, _read_json_dict, _schema_bool
from actuator.recipes.contracts import (
    CompatFinding,
    CompatibilityFinding,
    CompatIssue,
    HarnessCompatFinding,
    _RuleHit,
)
from actuator.recipes.contracts import _rule_hit as _hit
from actuator.recipes.schema import VERIFIERS

_CHECKPOINTING_KWARGS_KEYS: tuple[str, ...] = (
    "gradient_checkpointing_kwargs",
    "activation_checkpointing_kwargs",
)


def hits_to_issues(hits: Sequence[_RuleHit], block: str) -> list[CompatIssue]:
    return [
        CompatIssue(
            state=h.state,
            code=h.block_issue_code or h.code,
            block=block,
            message=h.message,
            remedy=h.remedy,
            facts=dict(h.facts),
        )
        for h in hits
    ]


def hits_to_compat_findings(hits: Sequence[_RuleHit]) -> list[CompatFinding]:
    return [
        CompatFinding(
            rule_id=h.code,
            block_a=h.block_a,
            block_b=h.block_b,
            state=h.state,
            message=h.message,
            remedy=h.remedy or None,
            blocks_run=h.is_blocking,
            auto_action=h.auto_action,
            plain=h.plain or h.message,
            remedies=h.remedies,
            changes_run=h.changes_run,
        )
        for h in hits
    ]


def hits_to_compatibility_findings(hits: Sequence[_RuleHit]) -> list[CompatibilityFinding]:
    return [
        CompatibilityFinding(
            state=h.state,
            blocks=h.blocks or (h.block_a, h.block_b),
            code=h.recipe_compat_code or h.code,
            message=h.message,
            remedy=h.remedy,
            enforced_blocking=h.is_blocking,
        )
        for h in hits
    ]


def hits_to_harness_findings(
    hits: Sequence[_RuleHit], stage_ids: tuple[str, ...] = ()
) -> list[HarnessCompatFinding]:
    return [
        HarnessCompatFinding(
            level=h.state,
            code=h.code,
            block_a=h.block_a,
            block_b=h.block_b,
            stage_ids=stage_ids,
            message=h.message,
            remedy=h.remedy,
            overridable=h.overridable,
            spec_label=h.spec_label,
        )
        for h in hits
    ]


def _resolve_explicit_use_vllm(
    *sources: Any, vllm_mode: Any = None, default_use_vllm: bool = False
) -> bool:
    for val in sources:
        if val is None:
            continue
        if isinstance(val, bool):
            return val
        if isinstance(val, str) and val.strip().lower() in ("false", "0", "no", "off"):
            return False
        if _schema_bool(val):
            return True
    return bool(vllm_mode) or bool(default_use_vllm)


def _is_colocated_vllm(use_vllm: Any, vllm_mode: Any) -> bool:
    from actuator.adapters.trl.vllm_placement import is_colocated_vllm

    return is_colocated_vllm(use_vllm, vllm_mode)


def _explicit_use_reentrant_true(*sources: Any) -> bool:
    for src in sources:
        if not isinstance(src, Mapping):
            continue
        for key in _CHECKPOINTING_KWARGS_KEYS:
            gc_kwargs = src.get(key)
            if gc_kwargs is None:
                continue
            if isinstance(gc_kwargs, str):
                try:
                    gc_kwargs = json.loads(gc_kwargs)
                except ValueError:
                    return True
            if not isinstance(gc_kwargs, Mapping):
                return True
            val = gc_kwargs.get("use_reentrant")
            if val is not None and (not isinstance(val, bool) or val is True):
                return True
    return False


def _check_sequential_judge_same_family(policy_model: Any, judge_model: Any) -> tuple[bool, str]:
    p_str = str(policy_model or "").strip()
    j_str = str(judge_model or "").strip()
    if not p_str or not j_str:
        return False, ""
    from actuator.eval.providers import validate_judge_against_policy

    try:
        validate_judge_against_policy(
            j_str, p_str, allow_smaller_judge=True, context="training.sequential_judge_model"
        )
    except ActuatorRefusal as exc:
        return True, str(exc.facts.get("family") or "")
    return False, ""


def _builtin_env_is_multiturn(env_str: str) -> bool:
    low = env_str.strip().lower()
    if not low.startswith("env:"):
        return False
    from actuator.probes.envs import _REGISTRY

    return bool(getattr(_REGISTRY.get(low.removeprefix("env:").strip()), "multi_turn", False))


def _has_sequential_multiturn_env(
    transform: Mapping[str, Any] | None,
    *,
    opts: Mapping[str, Any] | None = None,
    trainer_args: Mapping[str, Any] | None = None,
) -> bool:
    tr = transform or {}
    o = opts or {}
    ta = trainer_args or {}
    env_raw = tr.get("environment") or o.get("environment")
    env_str = str(env_raw).strip() if env_raw is not None else ""
    if env_str and (
        not env_str.startswith(("env:", VERIFIERS)) or _builtin_env_is_multiturn(env_str)
    ):
        return True
    if (
        any(m.get("environment_factory") is not None for m in (tr, o, ta))
        or tr.get("tools")
        or o.get("tools")
    ):
        return True
    harness_val = tr.get("harness") or o.get("harness")
    return isinstance(harness_val, str) and bool(harness_val.strip())


def _is_per_reward_normalization(*sources: Any) -> bool:
    for src in sources:
        if src is None:
            continue
        get = src.get if isinstance(src, Mapping) else (lambda k, _s=src: getattr(_s, k, None))
        rn = get("reward_normalization")
        moa = get("multi_objective_aggregation")
        if (isinstance(rn, str) and rn.strip().lower() in ("per_reward", "gdpo")) or (
            isinstance(moa, str) and moa.strip().lower() == "normalize_then_sum"
        ):
            return True
    return False


def _coerce_sampling_number(raw: Any) -> tuple[float | None, bool]:
    if raw is None:
        return None, False
    if isinstance(raw, bool):
        return None, True
    if isinstance(raw, (int, float)):
        val = float(raw)
        return (val, False) if math.isfinite(val) else (None, True)
    if isinstance(raw, str):
        s = raw.strip()
        if not s or s.lower() in ("none", "null"):
            return None, False
        try:
            val = float(s)
        except ValueError:
            return None, True
        return (val, False) if math.isfinite(val) else (None, True)
    return None, True


def _streamed_gguf_non_neutral_sampling(*sources: Any) -> dict[str, Any]:
    bad: dict[str, Any] = {}
    targets = (
        ("top_k", 0.0),
        ("top_p", 1.0),
        ("min_p", 0.0),
        ("repetition_penalty", 1.0),
        ("repeat_penalty", 1.0),
    )
    for src in sources:
        if src is None:
            continue
        get = src.get if isinstance(src, Mapping) else (lambda k, _s=src: getattr(_s, k, None))
        for key, neutral in targets:
            raw = get(key)
            val, is_bad = _coerce_sampling_number(raw)
            if is_bad or (val is not None and abs(val - neutral) > 1e-9):
                bad.setdefault(key, raw)
    return bad


def _has_sequential_eval_selection(
    training_map: Mapping[str, Any] | None,
    *,
    raw_training: Any = None,
    opts: Mapping[str, Any] | None = None,
    trainer_args: Mapping[str, Any] | None = None,
) -> bool:
    tr = training_map or {}
    o = opts or {}
    ta = trainer_args or {}
    get_rt = lambda k: (
        raw_training.get(k) if isinstance(raw_training, Mapping) else getattr(raw_training, k, None)
    )
    select_best = (
        get_rt("select_best")
        if (raw_training is not None and get_rt("select_best") is not None)
        else (o.get("select_best") if o.get("select_best") is not None else tr.get("select_best"))
    )
    if (
        _schema_bool(select_best)
        or _schema_bool(o.get("early_stop"))
        or _schema_bool(tr.get("early_stop"))
    ):
        return True
    patience = (
        get_rt("early_stopping_patience")
        if (raw_training is not None and get_rt("early_stopping_patience") is not None)
        else (
            o.get("early_stopping_patience")
            if o.get("early_stopping_patience") is not None
            else tr.get("early_stopping_patience")
        )
    )
    return patience is not None or any(
        _schema_bool(m.get("load_best_model_at_end")) for m in (ta, o, tr)
    )


def _has_sequential_adaptive_entropy(*sources: Any) -> bool:
    return any(
        isinstance(src, Mapping)
        and (
            _schema_bool(src.get("use_adaptive_entropy"))
            or _schema_bool(src.get("adaptive_entropy"))
        )
        for src in sources
    )


def _read_cartridge_tokenizer_fingerprint(raw_cartridge: Any) -> str | None:
    if isinstance(raw_cartridge, Mapping):
        fp = raw_cartridge.get("tokenizer_fingerprint")
        if isinstance(fp, str) and fp.strip():
            return fp.strip()
        for key in ("bundle_dir", "path", "cartridge_path", "dir"):
            sub = raw_cartridge.get(key)
            if isinstance(sub, (str, Path)) and str(sub).strip():
                return _read_cartridge_tokenizer_fingerprint(sub)
        return None
    if isinstance(raw_cartridge, (str, Path)):
        folder = Path(str(raw_cartridge)).expanduser()
        cfg_file = folder / "cartridge_config.json" if folder.is_dir() else folder
        doc = _read_json_dict(cfg_file) if cfg_file.is_file() else None
        if isinstance(doc, Mapping) and isinstance(doc.get("tokenizer_fingerprint"), str):
            return doc["tokenizer_fingerprint"].strip() or None
    return None


def _normalize_model_identity(spec: str | None) -> str:
    if not isinstance(spec, str):
        return ""
    text = spec.strip()
    if not text:
        return ""
    path = Path(text).expanduser()
    if path.exists():
        try:
            return str(path.resolve())
        except OSError:
            return str(path)
    base, at, _rev = text.rpartition("@")
    return (
        base.strip()
        if (at and base and "@" not in base and not text.startswith(("/", "./", "../", "~")))
        else text
    )


def _validate_uni_mopd_adapters_preload(
    adapters: Sequence[Any],
    *,
    merge_method: str | None,
    target_rank: int | None,
    student_model: str | None,
    target_acl_scope: str | None,
) -> list[str]:
    """Pure-Python pre-load validation for ``uni_mopd_init_adapters`` (zero torch)."""
    errors: list[str] = []
    cleaned = [str(a).strip() for a in adapters if str(a).strip()]
    if len(cleaned) < 2:
        errors.append(
            (
                "Uni-MOPD warm-start merge requires at least 2 specialist LoRA adapters, got "
                f"{len(cleaned)}."
            )
        )
    method_norm = str(merge_method or "svd").strip().lower()
    if method_norm not in ("svd", "cat"):
        errors.append(
            f"Uni-MOPD merge method must be 'svd' or 'cat' (never 'linear'), got {merge_method!r}."
        )
    if target_rank is not None and target_rank <= 0:
        errors.append(f"uni_mopd_target_rank must be positive, got {target_rank!r}.")
    existing_paths = []
    missing_paths = []
    for raw in cleaned:
        p = Path(raw).expanduser()
        (existing_paths if p.exists() else missing_paths).append(p if p.exists() else raw)
    if missing_paths:
        errors.append(
            "Uni-MOPD local adapter path(s) not found on disk: "
            + ", ".join(str(m) for m in missing_paths)
            + "."
        )
    if not existing_paths:
        return errors

    from actuator.doors.adapters import (
        AdapterCompositionError,
        AdapterMetadata,
        inspect_adapter,
        validate_adapter_compatibility,
    )

    metas: list[AdapterMetadata] = []
    for p in existing_paths:
        try:
            metas.append(inspect_adapter(p))
        except AdapterCompositionError as exc:
            errors.append(str(exc))
    if len(metas) >= 2 and method_norm in ("svd", "cat"):
        errors.extend(
            validate_adapter_compatibility(
                metas,
                mode="lora_soup",
                target_acl_scope=target_acl_scope,
                method=method_norm,
                svd_rank=target_rank,
            )[0]
        )
    student_norm = _normalize_model_identity(student_model)
    if student_norm:
        for meta in metas:
            meta_base = _normalize_model_identity(meta.base_model)
            if (meta_base) and meta_base != student_norm:
                errors.append(
                    (
                        f"Adapter {meta.path} was trained on base model {meta.base_model!r}, "
                        f"which does not match student model {student_model!r}."
                    )
                )
    return errors


@dataclass(frozen=True)
class VocabAdaptInput:
    vocab_adapt: Any
    is_gguf: bool = False
    engine: str | None = None
    quantization: str | None = None
    gpus: int = 1
    fsdp_enabled: bool = False
    distributed: bool = False
    export_mode: str | None = None
    has_hashed_ple: bool = False
    ple_ngram_size: int | None = None
    use_vllm: bool = False
    vllm_mode: str | None = None
    transform_kind: str | None = None
    teacher_model_kind: str | None = None
    distill_teacher_source: str | None = None
    cartridge_present: bool = False
    cartridge_tokenizer_fingerprint: str | None = None
    adapted_tokenizer_fingerprint: str | None = None
    after_stage: str | None = None
    has_prior_train: bool = False
    tokenizer_source: str | None = None
    tokenizer_type: str | None = None
    init_adapter_path: str | None = None
    safety_audit: bool = False
    epistemic: bool = False
    has_lora: bool | None = None
    optim: str | None = None
    route_flagged: bool = False


def collect_vocab_adapt_hits(inp: VocabAdaptInput) -> list[_RuleHit]:
    """Single canonical evaluator for all ``vocab_adapt`` compatibility rules."""
    if inp.vocab_adapt is None or inp.vocab_adapt is False:
        return []
    va_map = _as_mapping(inp.vocab_adapt) if not isinstance(inp.vocab_adapt, bool) else {}
    hits: list[_RuleHit] = []

    def _add(code: str, block_b: str, msg: str, rem: str, facts: dict[str, Any]) -> None:
        hits.append(
            _hit(
                code,
                "vocab_adapt",
                block_b,
                msg,
                rem,
                plain=msg,
                blocks=("vocab_adapt", block_b),
                facts=facts,
            )
        )

    if inp.is_gguf:
        _add(
            "vocab_adapt_gguf_incompatible",
            "gguf",
            (
                "`vocab_adapt` requires a 16-bit Hugging Face base model and cannot run on a "
                "packed GGUF base."
            ),
            (
                "Use a 16-bit Hugging Face checkpoint with `vocab_adapt` (then export to "
                "GGUF after merging)."
            ),
            {"is_gguf": True},
        )
    eng = str(inp.engine or "").strip().lower()
    if eng in ("mlx", "unsloth"):
        _add(
            "vocab_adapt_engine_unsupported",
            eng,
            (
                f"`vocab_adapt` is not supported on `training.engine: {eng}`; requires the "
                "1-GPU PyTorch engine (`actuator` or `trl`)."
            ),
            "Set `training.engine: actuator` (or `trl`) to use `vocab_adapt`.",
            {"engine": eng},
        )
    quant = str(inp.quantization or "").strip().lower()
    if quant in ("nf4", "affine4"):
        _add(
            "vocab_adapt_quantization_incompatible",
            quant,
            f"`vocab_adapt` cannot combine with 4-bit quantization (`quantization: {quant}`).",
            (
                "Remove `quantization` to train 16-bit LoRA (`modules_to_save`) or 16-bit "
                "full fine-tuning with `vocab_adapt`."
            ),
            {"quantization": quant},
        )
    if inp.gpus > 1 or inp.fsdp_enabled or inp.distributed:
        _add(
            "vocab_adapt_multigpu_incompatible",
            "multi_gpu",
            (
                "`vocab_adapt` requires a single GPU and cannot run with multi-GPU DDP/FSDP2 "
                f"(gpus={inp.gpus}, fsdp={inp.fsdp_enabled})."
            ),
            "Run `vocab_adapt` on 1 GPU without FSDP2/DDP.",
            {"gpus": inp.gpus, "fsdp_enabled": inp.fsdp_enabled, "distributed": inp.distributed},
        )
    exp = str(inp.export_mode or "adapter").strip().lower()
    if exp != "merged":
        _add(
            "vocab_adapt_requires_merged_export",
            f"export:{exp}",
            (
                f"`vocab_adapt` requires `export_mode: merged` (got {exp!r}) so resized "
                "embeddings and the adapted tokenizer ship as a standalone 16-bit Hugging "
                "Face model."
            ),
            "Set `export_mode: merged` (or `export: {format: merged}`).",
            {"export_mode": exp},
        )
    if bool(inp.has_hashed_ple) or (
        isinstance(inp.ple_ngram_size, (int, float))
        and not isinstance(inp.ple_ngram_size, bool)
        and inp.ple_ngram_size > 0
    ):
        _add(
            "vocab_adapt_hashed_ple_incompatible",
            "ple",
            (
                "`vocab_adapt` is incompatible with hashed n-gram per-layer embedding (PLE) "
                "architectures (`ple.ngram_size`)."
            ),
            "Omit `vocab_adapt` on models that use hashed n-gram per-layer embeddings.",
            {"has_hashed_ple": True, "ple_ngram_size": inp.ple_ngram_size},
        )
    if inp.use_vllm or (inp.vllm_mode is not None and str(inp.vllm_mode).strip() != ""):
        _add(
            "vocab_adapt_vllm_incompatible",
            "vllm",
            (
                "`vocab_adapt` cannot combine with `training.use_vllm: true` or "
                "`training.vllm_mode` because vLLM cannot sync dynamically resized embedding "
                "tables."
            ),
            "Set `training.use_vllm: false` and omit `training.vllm_mode`.",
            {"use_vllm": bool(inp.use_vllm), "vllm_mode": inp.vllm_mode},
        )
    kind_norm = str(inp.transform_kind or "").strip().lower().replace("-", "_")
    raw_tk = (
        inp.teacher_model_kind
        if (inp.teacher_model_kind is not None and str(inp.teacher_model_kind).strip())
        else inp.distill_teacher_source
    )
    teacher_src = str(raw_tk or "ema").strip().lower()
    if kind_norm in ("self_distill", "sdft", "opsd", "sdpo") and teacher_src == "ema":
        _add(
            "vocab_adapt_self_distill_ema_incompatible",
            "self_distill_ema",
            (
                "`vocab_adapt` cannot combine with `transform.kind: self_distill` using an "
                "EMA teacher because resized vocabularies diverge from the base EMA "
                "reference."
            ),
            (
                "Run `vocab_adapt` with `transform.kind: sft` (then chain downstream stages "
                "on the merged adapted model)."
            ),
            {"transform_kind": kind_norm, "teacher_model_kind": teacher_src},
        )
    if kind_norm and kind_norm not in ("sft", "cartridge"):
        _add(
            "vocab_adapt_transform_unsupported",
            f"transform:{kind_norm}",
            f"`vocab_adapt` supports only `transform.kind: sft` (got {kind_norm!r}).",
            (
                "Run `vocab_adapt` in an SFT stage with `export_mode: merged`, then pass the "
                "merged 16-bit checkpoint into downstream stages."
            ),
            {"transform_kind": kind_norm},
        )
    if inp.init_adapter_path is not None and str(inp.init_adapter_path).strip():
        _add(
            "vocab_adapt_init_adapter_incompatible",
            "init_adapter_path",
            (
                "`vocab_adapt` cannot combine with `transform.init_adapter_path` because "
                "linear-only adapter continuation leaves newly resized embedding rows frozen."
            ),
            (
                "Merge the prior adapter first (or drop `transform.init_adapter_path`), then "
                "run `vocab_adapt` with `export_mode: merged`."
            ),
            {"init_adapter_path": str(inp.init_adapter_path)},
        )
    if inp.safety_audit or inp.epistemic:
        flags = [
            n for n, on in (("safety_audit", inp.safety_audit), ("epistemic", inp.epistemic)) if on
        ]
        _add(
            "vocab_adapt_safety_epistemic_incompatible",
            "+".join(flags),
            (
                f"`vocab_adapt` cannot combine with {', '.join(flags)} because pre-resize "
                "baseline capture is not yet wired."
            ),
            (
                "Disable `safety_audit`/`epistemic` during the `vocab_adapt` SFT run and run "
                "evaluation afterward."
            ),
            {"safety_audit": bool(inp.safety_audit), "epistemic": bool(inp.epistemic)},
        )
    _check_vocab_adapt_tail(inp, va_map, kind_norm, _add)
    return hits


def _check_vocab_adapt_tail(
    inp: VocabAdaptInput, va_map: Mapping[str, Any], kind_norm: str, add_fn: Any
) -> None:
    emb_train = str(va_map.get("embedding_training") or "modules_to_save").strip().lower()
    optim_norm = str(inp.optim or "").strip().lower()
    if emb_train == "modules_to_save" and inp.has_lora is False:
        add_fn(
            "vocab_adapt_embedding_training_requires_lora",
            "embedding_training:modules_to_save",
            (
                "`vocab_adapt.embedding_training: modules_to_save` requires a `lora:` "
                "configuration, but none was provided."
            ),
            (
                "Add a `lora:` block or set `vocab_adapt.embedding_training: full` for full "
                "fine-tuning."
            ),
            {"embedding_training": emb_train, "has_lora": False},
        )
    elif emb_train == "full":
        if inp.has_lora is True:
            add_fn(
                "vocab_adapt_embedding_training_full_conflicts_lora",
                "embedding_training:full",
                (
                    "`vocab_adapt.embedding_training: full` requires full fine-tuning "
                    "(`lora: null`), but a `lora:` block is configured."
                ),
                (
                    "Remove `lora:` for full fine-tuning or set "
                    "`vocab_adapt.embedding_training: modules_to_save`."
                ),
                {"embedding_training": emb_train, "has_lora": True},
            )
        if optim_norm == "actgra":
            add_fn(
                "vocab_adapt_full_actgra_incompatible",
                "optim:actgra",
                (
                    "`vocab_adapt.embedding_training: full` cannot combine with "
                    "`training.optim: actgra` because ActGRA freezes embedding parameters."
                ),
                (
                    "Use a standard optimizer (such as `adamw_torch` or `adamw_8bit`) when "
                    "training resized embeddings with `embedding_training: full`."
                ),
                {"embedding_training": emb_train, "optim": optim_norm},
            )
    if inp.route_flagged:
        add_fn(
            "vocab_adapt_graft_incompatible",
            "training:route_flagged",
            (
                "`vocab_adapt` cannot combine with `training.route_flagged` (GRAFT) because "
                "GRAFT freezes embedding parameters."
            ),
            "Remove `training.route_flagged` when using `vocab_adapt`.",
            {"route_flagged": True},
        )
    cart_mismatch = (
        inp.cartridge_tokenizer_fingerprint is not None
        and (
            inp.adapted_tokenizer_fingerprint is None
            or inp.cartridge_tokenizer_fingerprint != inp.adapted_tokenizer_fingerprint
        )
    ) or (
        inp.cartridge_tokenizer_fingerprint is None
        and (inp.cartridge_present or kind_norm == "cartridge")
    )
    if cart_mismatch:
        add_fn(
            "vocab_adapt_cartridge_fingerprint_mismatch",
            "cartridge",
            (
                "`vocab_adapt` alters the tokenizer fingerprint and cannot compose with an "
                "existing soft-prompt cartridge."
            ),
            (
                "Remove `vocab_adapt` when loading an existing cartridge, or re-train the "
                "cartridge on the merged adapted model."
            ),
            {
                "cartridge_tokenizer_fingerprint": inp.cartridge_tokenizer_fingerprint,
                "adapted_tokenizer_fingerprint": inp.adapted_tokenizer_fingerprint,
            },
        )
    bad_prior = {
        "core_train",
        "train",
        "sft",
        "dpo",
        "grpo",
        "merge_base",
        "merge_adapter",
        "merge",
        "quantize",
        "quantize_gguf",
        "dynamic_gguf",
        "quantize_vllm",
        "quantize_torchao",
        "quantize_mlx",
    }
    after_norm = str(inp.after_stage or "").strip().lower().replace("-", "_")
    if inp.has_prior_train or after_norm in bad_prior:
        add_fn(
            "vocab_adapt_stage_order_invalid",
            after_norm or "core_train",
            (
                "`vocab_adapt` must run before `core_train`, `merge_base`, and `quantize` "
                f"(cannot be placed after {after_norm or 'core_train'!r})."
            ),
            "Declare `vocab_adapt` on the training recipe so it runs strictly before training.",
            {
                "after_stage": after_norm or "core_train",
                "has_prior_train": bool(inp.has_prior_train),
            },
        )
    raw_k = va_map.get("expand_k", 0)
    expand_k = int(raw_k) if isinstance(raw_k, int) and not isinstance(raw_k, bool) else 0
    if expand_k > 0:
        detected = str(inp.tokenizer_type or "").strip() or None
        if detected is None and inp.tokenizer_source:
            from actuator.compress.vocab_adapt import inspect_tokenizer_model_type

            detected = inspect_tokenizer_model_type(inp.tokenizer_source, allow_hub=False)
        if detected is not None and detected != "BPE":
            add_fn(
                "vocab_adapt_non_bpe_tokenizer",
                f"tokenizer:{detected}",
                (
                    f"`vocab_adapt.expand_k={expand_k}` requires a fast BPE base tokenizer "
                    f"(`model.type == 'BPE'`), but detected {detected!r}."
                ),
                (
                    "Set `vocab_adapt.expand_k: 0` and use explicit "
                    "`add_tokens`/`add_special_tokens`, or use a BPE base tokenizer."
                ),
                {"expand_k": expand_k, "detected_tokenizer_type": detected},
            )
