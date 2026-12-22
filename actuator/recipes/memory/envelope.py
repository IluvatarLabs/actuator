"""Stage-1 to Stage-2 PEFT adapter envelope parity validation (zero torch)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.memory.lora_targets import (
    _matches_exclude_modules,
    experts_adapted,
    is_excluded_lora_target_name,
    is_moe_router_name,
    is_routed_expert_name,
    is_shared_backbone_targets,
)
from actuator.recipes.schema import hub_source, is_gguf_source

_QUANT_ALIASES: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        (
            "",
            "none",
            "null",
            "false",
            "16bit",
            "bf16",
            "fp16",
            "float16",
            "bfloat16",
            "fp32",
            "float32",
        ),
        "none",
    ),
    (("nf4", "4bit", "4-bit", "bnb_4bit", "qlora", "fp4"), "nf4"),
    (("affine4", "mlx-4bit", "mlx_4bit"), "affine4"),
    (("gguf", "gguf_packed", "packed_gguf"), "gguf_packed"),
)


def _normalize_quant_label(raw: Any, *, model_spec: str | None = None) -> str | None:
    if raw is not None:
        text = str(raw).strip().lower()
        return next((canonical for aliases, canonical in _QUANT_ALIASES if text in aliases), text)
    if model_spec:
        low = str(model_spec).strip().lower()
        if low.endswith(".gguf"):
            return "gguf_packed"
        if any(tok in low for tok in ("-bnb-4bit", "-nf4", "-4bit")):
            return "nf4"
        if any(tok in low for tok in ("-mlx-4bit", "-affine4")):
            return "affine4"
    return None


def _normalize_model_ref(spec: str | None) -> tuple[str | None, str | None]:
    if not spec or not isinstance(spec, str) or not spec.strip():
        return None, None
    repo, rev = hub_source(spec.strip())
    return repo.strip().rstrip("/"), (rev.strip() if isinstance(rev, str) and rev.strip() else None)


def _read_optional_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else {}
    except (OSError, ValueError):
        return {}


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def _record(
    mismatches: list[dict[str, Any]], field: str, expected: Any, actual: Any, message: str
) -> None:
    mismatches.append({"field": field, "expected": expected, "actual": actual, "message": message})


def _load_adapter_metadata(target: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    cfg_path = target / "adapter_config.json"
    if not target.is_dir() or not cfg_path.is_file():
        raise ActuatorRefusal(
            (
                "Initial LoRA adapter path is missing or does not contain "
                f"adapter_config.json: {target}"
            ),
            code="refused",
            facts={"init_adapter_path": str(target)},
        )
    try:
        adapter_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ActuatorRefusal(
            f"Could not parse adapter_config.json in {target}: {exc}",
            code="refused",
            facts={"init_adapter_path": str(target)},
        ) from None
    if not isinstance(adapter_cfg, dict):
        raise ActuatorRefusal(
            f"adapter_config.json in {target} must be a JSON object",
            code="refused",
            facts={"init_adapter_path": str(target)},
        )
    sibling_env: dict[str, Any] = {}
    for fname in ("actuator_envelope.json", "run_envelope.json", "receipt.json"):
        sibling_env.update(_read_optional_json(target / fname))
    return adapter_cfg, sibling_env, _read_optional_json(target / "tokenizer_config.json")


def _check_base_and_quant(
    recipe: Any,
    meta: Mapping[str, Any],
    adapter_cfg: Mapping[str, Any],
    sibling_env: Mapping[str, Any],
    mismatches: list[dict[str, Any]],
) -> None:
    recipe_model_raw = meta.get("model_id") or _get(recipe, "model")
    recipe_repo, recipe_rev = _normalize_model_ref(
        str(recipe_model_raw) if recipe_model_raw is not None else None
    )
    if meta.get("revision"):
        recipe_rev = str(meta["revision"]).strip()
    adapter_base_raw = adapter_cfg.get("base_model_name_or_path") or sibling_env.get("model")
    adapter_repo, adapter_rev = _normalize_model_ref(
        str(adapter_base_raw) if adapter_base_raw is not None else None
    )
    if not adapter_rev:
        raw_rev = adapter_cfg.get("revision") or sibling_env.get("revision")
        if (isinstance(raw_rev, str)) and (raw_rev.strip()):
            adapter_rev = raw_rev.strip()
    if recipe_repo and adapter_repo and recipe_repo != adapter_repo:
        same_path = False
        try:
            p_rec = Path(recipe_repo).expanduser()
            p_adp = Path(adapter_repo).expanduser()
            same_path = p_rec.exists() and p_adp.exists() and p_rec.resolve() == p_adp.resolve()
        except OSError:
            same_path = False
        if not same_path:
            _record(
                mismatches,
                "base_model_name_or_path",
                recipe_repo,
                adapter_repo,
                (
                    f"Base model mismatch: recipe uses {recipe_repo!r}, but init_adapter_path "
                    f"was trained on {adapter_repo!r}."
                ),
            )
    if recipe_rev and adapter_rev and recipe_rev != adapter_rev:
        _record(
            mismatches,
            "revision",
            recipe_rev,
            adapter_rev,
            (
                f"Model revision mismatch: recipe pins revision {recipe_rev!r}, but "
                f"init_adapter_path recorded revision {adapter_rev!r}."
            ),
        )
    recipe_quant_raw = meta.get("quantization")
    if recipe_quant_raw is None:
        recipe_quant_raw = (
            "gguf_packed"
            if (
                recipe_model_raw
                and is_gguf_source(str(recipe_model_raw), _get(recipe, "gguf_file"))
            )
            else (_get(recipe, "quantization") or "none")
        )
    recipe_quant = _normalize_quant_label(recipe_quant_raw, model_spec=str(recipe_model_raw or ""))
    sibling_tr = sibling_env.get("training")
    adapter_quant_raw = (
        adapter_cfg.get("quantization")
        or sibling_env.get("quantization")
        or (sibling_tr.get("quantization") if isinstance(sibling_tr, Mapping) else None)
    )
    if adapter_quant_raw is None:
        qcfg = adapter_cfg.get("quantization_config")
        if isinstance(qcfg, Mapping):
            adapter_quant_raw = "nf4" if qcfg.get("load_in_4bit") else qcfg.get("quant_method")
    adapter_quant = _normalize_quant_label(
        adapter_quant_raw,
        model_spec=str(adapter_base_raw or "") if adapter_quant_raw is None else None,
    )
    if adapter_quant is not None and recipe_quant is not None and adapter_quant != recipe_quant:
        _record(
            mismatches,
            "quantization",
            recipe_quant,
            adapter_quant,
            (
                f"Quantization mismatch: recipe uses {recipe_quant!r}, but init_adapter_path "
                f"recorded {adapter_quant!r}."
            ),
        )


def _check_shared_backbone_targets(
    adapter_tm: Any,
    adapter_tm_list: list[str] | None,
    adapter_tp_list: list[str],
    adapter_excl: Any,
    meta: Mapping[str, Any],
    mismatches: list[dict[str, Any]],
) -> None:
    if adapter_tp_list:
        _record(
            mismatches,
            "target_parameters",
            [],
            adapter_tp_list,
            (
                "Target parameters mismatch: recipe uses lora.targets='shared-backbone' "
                "(which forbids routed expert parameters), but init_adapter_path adapts "
                f"target_parameters={adapter_tp_list!r}."
            ),
        )
    if adapter_tm == "all-linear":
        _record(
            mismatches,
            "target_modules",
            "shared-backbone",
            "all-linear",
            (
                "Target modules mismatch: recipe uses lora.targets='shared-backbone', but "
                "init_adapter_path declares target_modules='all-linear'."
            ),
        )
        return
    if adapter_tm_list is None:
        return
    resolved_targets = meta.get("resolved_targets")
    pool_raw = (
        meta.get("model_module_names")
        if meta.get("model_module_names") is not None
        else resolved_targets
    )
    expanded_set: set[str] | None = None
    if pool_raw is not None:
        pool = [str(x) for x in pool_raw]
        expanded = set()
        unmatched = set()
        for pat in adapter_tm_list:
            hits = [
                n
                for n in pool
                if not _matches_exclude_modules(adapter_excl, n)
                and (n == pat or n.endswith(f".{pat}"))
            ]
            (expanded.update(hits) if hits else unmatched.add(pat))
        expanded_set = expanded | unmatched
    names = sorted(expanded_set) if expanded_set is not None else adapter_tm_list
    offenders = (
        [m for m in names if is_routed_expert_name(m)]
        + [m for m in names if is_moe_router_name(m)]
        + [m for m in names if is_excluded_lora_target_name(m, freeze_moe_router=False)]
    )[:5]
    if offenders:
        _record(
            mismatches,
            "target_modules",
            "shared-backbone",
            offenders,
            (
                "Target modules mismatch: recipe uses lora.targets='shared-backbone', but "
                f"init_adapter_path targets forbidden MoE/excluded modules: {offenders!r}."
            ),
        )
    if resolved_targets is not None:
        expected_set = {str(x) for x in resolved_targets}
        actual_set = expanded_set if expanded_set is not None else set(adapter_tm_list)
        if actual_set != expected_set:
            _record(
                mismatches,
                "target_modules",
                len(expected_set),
                len(actual_set),
                (
                    "Resolved shared-backbone target_modules mismatch: missing="
                    f"{sorted(expected_set - actual_set)[:5]!r}, extra="
                    f"{sorted(actual_set - expected_set)[:5]!r}."
                ),
            )


def _check_lora_and_targets(
    recipe: Any,
    meta: Mapping[str, Any],
    adapter_cfg: Mapping[str, Any],
    mismatches: list[dict[str, Any]],
) -> None:
    lora = _get(recipe, "lora")
    lora_args = _get(recipe, "lora_args") or {}
    if lora is not None:
        rr = _get(lora, "r")
        ra = _get(lora, "alpha")
        ar = adapter_cfg.get("r")
        aa = adapter_cfg.get("lora_alpha")
        if rr is not None and ar is not None and int(ar) != int(rr):
            _record(
                mismatches,
                "r",
                int(rr),
                int(ar),
                (
                    f"LoRA rank mismatch: recipe sets lora.r={int(rr)}, but init_adapter_path "
                    f"has r={int(ar)}. Set lora.r: {int(ar)}."
                ),
            )
        if (
            ra is not None
            and aa is not None
            and not math.isclose(float(aa), float(ra), rel_tol=1e-6, abs_tol=1e-9)
        ):
            _record(
                mismatches,
                "lora_alpha",
                float(ra),
                float(aa),
                (
                    f"LoRA alpha mismatch: recipe sets lora.alpha={float(ra)}, but "
                    f"init_adapter_path has lora_alpha={float(aa)}. Set lora.alpha: {aa}."
                ),
            )
    raw_targets = _get(lora, "targets")
    adapter_tm = adapter_cfg.get("target_modules")
    adapter_tp = adapter_cfg.get("target_parameters")
    adapter_tm_list = (
        [str(x) for x in adapter_tm] if isinstance(adapter_tm, (list, tuple, set)) else None
    )
    adapter_tp_list = (
        [str(x) for x in adapter_tp]
        if isinstance(adapter_tp, (list, tuple, set))
        else ([str(adapter_tp)] if isinstance(adapter_tp, str) and adapter_tp else [])
    )
    if is_shared_backbone_targets(raw_targets):
        _check_shared_backbone_targets(
            adapter_tm,
            adapter_tm_list,
            adapter_tp_list,
            adapter_cfg.get("exclude_modules"),
            meta,
            mismatches,
        )
    elif isinstance(raw_targets, (list, tuple)) and raw_targets and adapter_tm_list is not None:
        declared = {str(t) for t in raw_targets}
        adapter_leaves = {m.rsplit(".", 1)[-1] for m in adapter_tm_list}
        if (
            adapter_leaves != {t.rsplit(".", 1)[-1] for t in declared}
            and set(adapter_tm_list) != declared
        ):
            _record(
                mismatches,
                "target_modules",
                sorted(declared),
                sorted(adapter_leaves),
                (
                    "LoRA target_modules mismatch: recipe declares lora.targets="
                    f"{sorted(declared)!r}, but init_adapter_path adapts "
                    f"{sorted(adapter_leaves)!r}."
                ),
            )
    recipe_tp = lora_args.get("target_parameters") if isinstance(lora_args, Mapping) else None
    if recipe_tp is not None:
        expected_tp = (
            [str(recipe_tp)] if isinstance(recipe_tp, str) else sorted(str(x) for x in recipe_tp)
        )
        if sorted(adapter_tp_list) != sorted(expected_tp):
            _record(
                mismatches,
                "target_parameters",
                expected_tp,
                sorted(adapter_tp_list),
                (
                    f"LoRA target_parameters mismatch: recipe sets {expected_tp!r}, but "
                    f"init_adapter_path has {sorted(adapter_tp_list)!r}."
                ),
            )
    elif (
        lora is not None
        and raw_targets is not None
        and not is_shared_backbone_targets(raw_targets)
        and adapter_tp_list
    ):
        if not experts_adapted(
            raw_targets,
            float(_get(lora, "dropout", 0.0)),
            lora_args if isinstance(lora_args, Mapping) else {},
        ):
            _record(
                mismatches,
                "target_parameters",
                [],
                adapter_tp_list,
                (
                    "LoRA target_parameters mismatch: recipe does not adapt routed MoE "
                    f"experts, but init_adapter_path has target_parameters={adapter_tp_list!r}"
                    "."
                ),
            )


def _check_vocab_and_prompt(
    recipe: Any,
    meta: Mapping[str, Any],
    adapter_cfg: Mapping[str, Any],
    sibling_env: Mapping[str, Any],
    tok_cfg: Mapping[str, Any],
    mismatches: list[dict[str, Any]],
) -> None:
    adapter_vocab = (
        adapter_cfg.get("vocab_size") or sibling_env.get("vocab_size") or tok_cfg.get("vocab_size")
    )
    model_vocab = meta.get("vocab_size")
    if (
        isinstance(adapter_vocab, int)
        and not isinstance(adapter_vocab, bool)
        and isinstance(model_vocab, int)
        and not isinstance(model_vocab, bool)
        and adapter_vocab != model_vocab
    ):
        _record(
            mismatches,
            "vocab_size",
            model_vocab,
            adapter_vocab,
            (
                "Vocabulary size mismatch: loaded model/tokenizer has vocab_size="
                f"{model_vocab}, but init_adapter_path recorded vocab_size={adapter_vocab}."
            ),
        )
    training = _get(recipe, "training")
    trainer_settings = getattr(recipe, "trainer_settings", None)

    def setting(k: str) -> Any:
        if k in meta and meta[k] is not None:
            return meta[k]
        val = _get(training, k)
        return val if val is not None else getattr(trainer_settings, k, None)

    a_tpl = adapter_cfg.get("chat_template") or sibling_env.get("chat_template")
    r_tpl = setting("chat_template")
    if (
        isinstance(a_tpl, str)
        and a_tpl.strip()
        and isinstance(r_tpl, str)
        and r_tpl.strip()
        and a_tpl.strip() != r_tpl.strip()
    ):
        _record(
            mismatches,
            "chat_template",
            r_tpl.strip(),
            a_tpl.strip(),
            (
                f"Chat template mismatch: recipe uses training.chat_template={r_tpl!r}, but "
                f"init_adapter_path recorded {a_tpl!r}."
            ),
        )
    for key, r_val, msg_fmt in (
        (
            "enable_thinking",
            setting("enable_thinking"),
            (
                "Reasoning template mismatch: recipe resolves training.enable_thinking={r}, "
                "but init_adapter_path was trained with enable_thinking={a}."
            ),
        ),
        (
            "assistant_only_loss",
            _get(training, "assistant_only_loss")
            if _get(training, "assistant_only_loss") is not None
            else meta.get("assistant_only_loss"),
            (
                "Loss-masking mismatch: recipe sets training.assistant_only_loss={r}, but "
                "init_adapter_path recorded assistant_only_loss={a}."
            ),
        ),
    ):
        a_val = adapter_cfg[key] if key in adapter_cfg else sibling_env.get(key)
        if isinstance(a_val, bool) and isinstance(r_val, bool) and a_val != r_val:
            _record(mismatches, key, r_val, a_val, msg_fmt.format(r=r_val, a=a_val))


def validate_init_adapter_envelope(
    init_adapter_path: str | Path,
    recipe: Any,
    *,
    model_meta: Mapping[str, Any] | None = None,
    allow_mismatch: bool | None = None,
) -> dict[str, Any]:
    """Validate Stage-1 PEFT adapter envelope parity against a Stage-2 recipe (zero torch)."""
    target = Path(init_adapter_path).expanduser()
    adapter_cfg, sibling_env, tok_cfg = _load_adapter_metadata(target)
    meta = dict(model_meta or {})
    if allow_mismatch is None:
        allow_mismatch = bool(_get(_get(recipe, "transform"), "allow_init_adapter_mismatch", False))
    mismatches: list[dict[str, Any]] = []
    _check_base_and_quant(recipe, meta, adapter_cfg, sibling_env, mismatches)
    _check_lora_and_targets(recipe, meta, adapter_cfg, mismatches)
    _check_vocab_and_prompt(recipe, meta, adapter_cfg, sibling_env, tok_cfg, mismatches)
    if mismatches and not allow_mismatch:
        details = "\n".join(f"  - {m['message']}" for m in mismatches)
        raise ActuatorRefusal(
            f"Initial LoRA adapter envelope mismatch for {target}:\n{details}\n"
            "Align the Stage-2 recipe settings with the Stage-1 adapter (or set "
            "transform.allow_init_adapter_mismatch: true to override intentionally).",
            code="init_adapter_envelope_mismatch",
            facts={"init_adapter_path": str(target), "mismatches": mismatches},
            remedies=({"setting": "transform.allow_init_adapter_mismatch", "value": True},),
        )
    return {
        "ok": True,
        "overridden": bool(mismatches),
        "path": str(target.resolve()),
        "adapter_config": adapter_cfg,
        "mismatches": mismatches,
    }
