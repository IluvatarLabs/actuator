"""ACL scope predicates, path helpers, and LoRA adapter composition compatibility checks."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from actuator.recipes.compat.traits import _as_int, _as_mapping
from actuator.recipes.contracts import CompatLevel, HarnessCompatFinding, HarnessCompatReport
from actuator.recipes.stages import intersect_acl_scopes, validate_acl_scope


def _hf(
    code: str,
    block_a: str,
    block_b: str,
    message: str,
    remedy: str = "",
    *,
    level: CompatLevel = "incompatible",
    overridable: bool = False,
    spec_label: str | None = None,
) -> HarnessCompatFinding:
    return HarnessCompatFinding(
        level=level,
        code=code,
        block_a=block_a,
        block_b=block_b,
        message=message,
        remedy=remedy,
        overridable=overridable,
        spec_label=spec_label,
    )


def _is_restricted_acl(scope: str) -> bool:
    return scope not in ("public", "public:public", "org", "org:public")


def acl_allows_target(source_scope: str, target_scope: str) -> bool:
    """Return True iff data/adapter at ``source_scope`` may safely enter ``target_scope``."""
    if source_scope in ("public", "public:public"):
        return True
    if source_scope in ("org", "org:public"):
        return target_scope not in ("public", "public:public")
    return source_scope == target_scope


_acl_allows_target = acl_allows_target


def _paths_overlap(a: Path, b: Path) -> bool:
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def _is_same_or_within(path: Path, root: Path) -> bool:
    return path == root or path.is_relative_to(root)


def _dedupe_findings(findings: Sequence[HarnessCompatFinding]) -> tuple[HarnessCompatFinding, ...]:
    seen: set[tuple[Any, ...]] = set()
    out: list[HarnessCompatFinding] = []
    for f in findings:
        key = (f.level, f.code, f.block_a, f.block_b, f.stage_ids, f.message)
        if key not in seen:
            seen.add(key)
            out.append(f)
    return tuple(out)


def _normalize_model_id_and_sha(entry: Mapping[str, Any]) -> tuple[str | None, str | None]:
    raw_model = (
        entry.get("base_model_name_or_path")
        or entry.get("base_model")
        or entry.get("base_model_id")
        or entry.get("model")
    )
    raw_sha = (
        entry.get("base_model_sha")
        or entry.get("base_sha")
        or entry.get("base_revision")
        or entry.get("revision")
    )
    sha = str(raw_sha).strip() if raw_sha is not None and str(raw_sha).strip() else None
    if raw_model is None:
        return None, sha
    text = str(raw_model).strip()
    if not text:
        return None, sha
    if "@" in text and not Path(text).exists():
        left, _, right = text.rpartition("@")
        if left and right:
            return left.strip(), (sha or right.strip())
    return text, sha


def _normalize_precision_lineage(entry: Mapping[str, Any]) -> str | None:
    sources = (entry, _as_mapping(entry.get("lora_config") or entry.get("peft_config")))
    for src in sources:
        if src.get("load_in_4bit") is True:
            return "nf4"
        if src.get("load_in_8bit") is True:
            return "int8"
    for src in sources:
        for key in ("precision_lineage", "precision", "quantization", "base_quantization", "dtype"):
            val = src.get(key)
            if val is None:
                continue
            low = str(val).strip().lower()
            if not low or low == "unknown":
                continue
            if low in ("nf4", "4bit", "4-bit", "bnb_4bit", "qlora", "fp4"):
                return "nf4"
            if low in ("affine4", "mlx-4bit", "mlx_4bit"):
                return "affine4"
            if low in ("int8", "8bit", "8-bit", "bnb_8bit"):
                return "int8"
            if low in (
                "bf16",
                "bfloat16",
                "fp16",
                "float16",
                "fp32",
                "float32",
                "16bit",
                "full",
                "none",
            ):
                return "full_precision"
            return low
    return "full_precision" if ("quantization" in entry and entry["quantization"] is None) else None


def _normalize_modules_to_save(entry: Mapping[str, Any]) -> tuple[str, ...]:
    lora_cfg = _as_mapping(entry.get("lora_config") or entry.get("peft_config"))
    raw = (
        entry.get("modules_to_save")
        if entry.get("modules_to_save") is not None
        else lora_cfg.get("modules_to_save")
    )
    if isinstance(raw, str):
        return tuple(sorted({s.strip() for s in raw.split(",") if s.strip()}))
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return tuple(sorted({str(s).strip() for s in raw if str(s).strip()}))
    return ()


def check_adapter_composition(
    adapters: Sequence[Mapping[str, Any]],
    *,
    mode: Literal["lora_soup", "super_adapter"],
    target_acl_scope: str | None = None,
    max_lora_rank: int | None = None,
    weight: float | None = None,
    pairwise_max_cosine: float | None = None,
    combination_type: str | None = None,
    svd_rank: int | None = None,
) -> HarnessCompatReport:
    """Validate LoRA adapter composition (``lora_soup`` or ``super_adapter``) pre-load."""
    findings: list[HarnessCompatFinding] = []
    block_a = str(mode)
    if mode not in ("lora_soup", "super_adapter"):
        return HarnessCompatReport(
            findings=(
                _hf(
                    "invalid_adapter_composition_mode",
                    block_a,
                    "adapter_composition",
                    f"Unsupported adapter composition mode {mode!r}.",
                    "Use mode='lora_soup' or mode='super_adapter'.",
                ),
            )
        )
    comb_values = (
        [str(combination_type).strip().lower()]
        if (combination_type and str(combination_type).strip())
        else []
    )
    for ad in adapters:
        for key in ("combination_type", "method"):
            if isinstance(ad.get(key), str) and ad[key].strip():
                comb_values.append(ad[key].strip().lower())
    if "linear" in comb_values:
        findings.append(
            _hf(
                "adapter_linear_combination_forbidden",
                block_a,
                "combination_type",
                (
                    f"{mode} forbids PEFT combination_type='linear' because linear averaging "
                    "of LoRA A and B factors introduces B_i * A_j cross-terms."
                ),
                (
                    "Use exact rank concatenation (combination_type='cat') or explicit-rank "
                    "'svd' instead of 'linear'."
                ),
            )
        )
    if len(adapters) < 2:
        findings.append(
            _hf(
                "adapter_composition_too_few",
                block_a,
                "adapters",
                f"{mode} requires at least 2 adapters to compose, got {len(adapters)}.",
                "Provide 2 or more compatible LoRA adapters built on the same base model.",
            )
        )
        return HarnessCompatReport(findings=_dedupe_findings(findings))
    valid_target_acl: str | None = None
    if target_acl_scope is not None:
        try:
            valid_target_acl = validate_acl_scope(target_acl_scope)
        except ValueError as exc:
            findings.append(
                _hf(
                    "invalid_acl_scope",
                    block_a,
                    "acl_scope",
                    str(exc),
                    "Use 'public', 'org', 'tenant:<id>', or 'group:<id>'.",
                )
            )
    stats = _collect_adapter_stats(adapters, block_a, findings)
    _evaluate_adapter_aggregates(
        block_a,
        mode,
        len(adapters),
        stats,
        {
            "valid_target_acl": valid_target_acl,
            "comb_values": comb_values,
            "combination_type": combination_type,
            "max_lora_rank": max_lora_rank,
            "svd_rank": svd_rank,
            "weight": weight,
            "pairwise_max_cosine": pairwise_max_cosine,
        },
        findings,
    )
    if not findings:
        findings.append(
            _hf(
                "adapter_composition_compatible",
                block_a,
                "adapters",
                f"{len(adapters)} adapters passed all {mode} compatibility checks.",
                level="compatible",
            )
        )
    return HarnessCompatReport(findings=_dedupe_findings(findings))


def _collect_adapter_stats(
    adapters: Sequence[Mapping[str, Any]], block_a: str, findings: list[HarnessCompatFinding]
) -> dict[str, Any]:
    base_ids = set()
    base_shas = []
    acl_scopes = []
    precisions = set()
    ranks = []
    module_counts = {}
    has_unknown_prec = False
    for idx, ad in enumerate(adapters):
        label = str(ad.get("name") or ad.get("id") or f"adapter[{idx}]")
        lora_cfg = _as_mapping(ad.get("lora_config") or ad.get("peft_config"))
        bid, bsha = _normalize_model_id_and_sha(ad)
        if bid is not None:
            base_ids.add(bid)
        base_shas.append(bsha)
        raw_scope = ad.get("acl_scope")
        if raw_scope is None:
            acl_scopes.append("org")
        else:
            try:
                acl_scopes.append(validate_acl_scope(str(raw_scope)))
            except ValueError as exc:
                findings.append(
                    _hf(
                        "invalid_acl_scope",
                        block_a,
                        "acl_scope",
                        f"{label}: {exc}",
                        "Set a valid acl_scope ('public', 'org', 'tenant:<id>', or 'group:<id>').",
                    )
                )
        if (ad.get("use_rslora") or lora_cfg.get("use_rslora")) and not (
            ad.get("rslora_rescaled") or lora_cfg.get("rslora_rescaled")
        ):
            findings.append(
                _hf(
                    "adapter_rslora_unrescaled",
                    block_a,
                    "use_rslora",
                    (
                        f"{label} uses use_rslora=True without rslora_rescaled=True; PEFT "
                        "adapter concatenation breaks rank-stabilized scaling."
                    ),
                    (
                        "Explicitly rescale adapter factors and pass rslora_rescaled=True, "
                        "or compose standard LoRA adapters."
                    ),
                )
            )
        if ad.get("use_dora") or lora_cfg.get("use_dora"):
            findings.append(
                _hf(
                    "adapter_dora_unsupported",
                    block_a,
                    "use_dora",
                    (
                        f"{label} enables use_dora=True; PEFT adapter composition skips DoRA "
                        "magnitude vectors and corrupts composed weights."
                    ),
                    (
                        "Compose standard LoRA adapters (use_dora=False), or merge full "
                        "16-bit checkpoints with mergekit instead."
                    ),
                )
            )
        for mod in _normalize_modules_to_save(ad):
            module_counts[mod] = module_counts.get(mod, 0) + 1
        prec = _normalize_precision_lineage(ad)
        if prec is not None:
            precisions.add(prec)
        elif str(ad.get("precision_lineage") or "").strip().lower() == "unknown":
            has_unknown_prec = True
        rank = _as_int(
            next(
                (ad[k] for k in ("r", "lora_r", "rank") if ad.get(k) is not None), lora_cfg.get("r")
            )
        )
        if rank is not None and rank > 0:
            ranks.append(rank)
    return {
        "base_ids": base_ids,
        "base_shas": base_shas,
        "acl_scopes": acl_scopes,
        "precisions": precisions,
        "has_unknown_prec": has_unknown_prec,
        "ranks": ranks,
        "module_counts": module_counts,
    }


def _evaluate_adapter_aggregates(
    block_a: str,
    mode: str,
    n_adapters: int,
    stats: Mapping[str, Any],
    opts: Mapping[str, Any],
    findings: list[HarnessCompatFinding],
) -> None:
    valid_target_acl = opts["valid_target_acl"]
    base_ids = stats["base_ids"]
    base_shas = stats["base_shas"]
    acl_scopes = stats["acl_scopes"]
    precisions = stats["precisions"]
    ranks = stats["ranks"]
    module_counts = stats["module_counts"]
    if len(base_ids) > 1:
        findings.append(
            _hf(
                "adapter_base_model_mismatch",
                block_a,
                "base_model",
                f"Cannot compose adapters trained on different base models: {sorted(base_ids)}.",
                "Compose only adapters trained from the exact same base model and revision.",
            )
        )
    non_null_shas = {s for s in base_shas if s is not None}
    if len(non_null_shas) > 1 or (non_null_shas and any(s is None for s in base_shas)):
        findings.append(
            _hf(
                "adapter_base_sha_mismatch",
                block_a,
                "base_model_sha",
                (
                    "Cannot compose adapters with mismatched or partially unpinned base "
                    f"model revisions/SHAs ({sorted(non_null_shas)})."
                ),
                "Pin every adapter to the exact same base model commit SHA before composing.",
            )
        )
    if len(acl_scopes) == n_adapters:
        shared_scope = intersect_acl_scopes(acl_scopes)
        if shared_scope is None:
            findings.append(
                _hf(
                    "adapter_acl_scope_incompatible",
                    block_a,
                    "acl_scope",
                    (
                        f"Adapters carry disjoint restricted acl_scope tags ({acl_scopes}) "
                        "and cannot be safely merged into one adapter."
                    ),
                    (
                        "Keep tenant- or group-scoped adapters isolated and route per "
                        "request instead of merging across ACL boundaries."
                    ),
                )
            )
        elif valid_target_acl is not None and not acl_allows_target(shared_scope, valid_target_acl):
            findings.append(
                _hf(
                    "adapter_acl_scope_exceeds_target",
                    block_a,
                    "acl_scope",
                    (
                        f"Composed adapter scope {shared_scope!r} (from {acl_scopes}) is "
                        "stricter than or incompatible with target_acl_scope "
                        f"{valid_target_acl!r}."
                    ),
                    (
                        f"Restrict target_acl_scope to {shared_scope!r}, or exclude adapters "
                        "outside the target ACL boundary."
                    ),
                )
            )
    overlapping = sorted(m for m, c in module_counts.items() if c > 1)
    if overlapping:
        findings.append(
            _hf(
                "adapter_modules_to_save_conflict",
                block_a,
                "modules_to_save",
                (
                    f"Multiple adapters target the same modules_to_save ({overlapping}); PEFT "
                    "weighted adapter composition cannot merge duplicate full-weight "
                    "modules_to_save."
                ),
                (
                    "Remove overlapping modules_to_save from the adapters or merge full "
                    "16-bit checkpoints with mergekit instead."
                ),
            )
        )
    elif module_counts:
        findings.append(
            _hf(
                "adapter_modules_to_save_single_owner",
                block_a,
                "modules_to_save",
                (
                    f"Non-LoRA modules_to_save ({sorted(module_counts)}) are owned by a "
                    "single adapter and will be copied from that owning adapter without "
                    "merging."
                ),
                (
                    "Verify the single-owner modules_to_save weights match your intended "
                    "output, or merge full 16-bit checkpoints with mergekit."
                ),
                level="degraded",
            )
        )
    if len(precisions) > 1:
        findings.append(
            _hf(
                "adapter_mixed_precision_lineage",
                block_a,
                "precision_lineage",
                (
                    f"Adapters have mixed precision lineages ({sorted(precisions)}); "
                    "combining 4-bit/quantized QLoRA adapters with 16-bit full-precision "
                    "adapters degrades composed weights."
                ),
                (
                    "Compose adapters trained on matching base precision lineages (all NF4 "
                    "QLoRA or all BF16/FP16 LoRA)."
                ),
            )
        )
    elif stats["has_unknown_prec"] and precisions:
        findings.append(
            _hf(
                "adapter_unknown_precision_lineage",
                block_a,
                "precision_lineage",
                (
                    "One or more adapters have precision_lineage='unknown' alongside "
                    f"{sorted(precisions)}; verify all inputs share the same quantization "
                    "regime."
                ),
                "Record precision_lineage or verify matching base precision across inputs.",
                level="degraded",
            )
        )
    _check_adapter_rank_and_super(block_a, mode, n_adapters, ranks, opts, findings)


def _check_adapter_rank_and_super(
    block_a: str,
    mode: str,
    n_adapters: int,
    ranks: Sequence[int],
    opts: Mapping[str, Any],
    findings: list[HarnessCompatFinding],
) -> None:
    comb_values = opts["comb_values"]
    combination_type = opts["combination_type"]
    max_lora_rank = opts["max_lora_rank"]
    svd_rank = opts["svd_rank"]
    weight = opts["weight"]
    pairwise_max_cosine = opts["pairwise_max_cosine"]
    eff_comb = (
        str(combination_type).strip().lower()
        if (combination_type and str(combination_type).strip())
        else (comb_values[0] if comb_values else None)
    )
    eff_method = "cat" if mode == "super_adapter" else (eff_comb or "cat")
    if eff_method == "svd":
        if svd_rank is not None and svd_rank <= 0:
            findings.append(
                _hf(
                    "adapter_rank_exceeds_limit",
                    block_a,
                    "svd_rank",
                    f"Requested svd_rank={svd_rank} must be positive.",
                    "Set svd_rank to a positive integer <= max_lora_rank.",
                )
            )
        elif max_lora_rank is not None:
            eff_svd = svd_rank if svd_rank is not None else (max(ranks) if ranks else None)
            if max_lora_rank <= 0:
                findings.append(
                    _hf(
                        "adapter_rank_exceeds_limit",
                        block_a,
                        "max_lora_rank",
                        f"max_lora_rank must be positive, got {max_lora_rank}.",
                        "Set max_lora_rank to a positive integer.",
                    )
                )
            elif eff_svd is not None and eff_svd > max_lora_rank:
                findings.append(
                    _hf(
                        "adapter_rank_exceeds_limit",
                        block_a,
                        "max_lora_rank",
                        (
                            f"SVD output rank svd_rank={eff_svd} exceeds max_lora_rank="
                            f"{max_lora_rank}."
                        ),
                        (
                            f"Lower svd_rank to at most {max_lora_rank} or raise "
                            f"max_lora_rank to at least {eff_svd}."
                        ),
                    )
                )
    elif max_lora_rank is not None:
        if max_lora_rank <= 0:
            findings.append(
                _hf(
                    "adapter_rank_exceeds_limit",
                    block_a,
                    "max_lora_rank",
                    f"max_lora_rank must be positive, got {max_lora_rank}.",
                    "Set max_lora_rank to a positive integer.",
                )
            )
        elif ranks and sum(ranks) > max_lora_rank:
            findings.append(
                _hf(
                    "adapter_rank_exceeds_limit",
                    block_a,
                    "max_lora_rank",
                    (
                        f"Concatenated LoRA rank sum(r)={sum(ranks)} ({ranks}) exceeds "
                        f"max_lora_rank={max_lora_rank}."
                    ),
                    (
                        f"Raise max_lora_rank to at least {sum(ranks)}, reduce per-adapter "
                        "ranks, or use rank-bounded 'svd' compression for lora_soup."
                    ),
                )
            )
    if mode == "super_adapter":
        default_w = weight is None or math.isclose(float(weight), 0.5, rel_tol=1e-6, abs_tol=1e-6)
        if n_adapters != 3 and default_w:
            findings.append(
                _hf(
                    "super_adapter_default_weight_count",
                    "super_adapter",
                    "weight",
                    (
                        "super_adapter with default weight=0.5 was evidenced for 3 nearly "
                        f"orthogonal adapters, but got N={n_adapters}."
                    ),
                    (
                        "Tune per-adapter weights on the dev split (or use lora_soup) "
                        "instead of relying on the default w=0.5 heuristic."
                    ),
                    level="degraded",
                    overridable=True,
                    spec_label="Degraded (Caveat)",
                )
            )
        if pairwise_max_cosine is not None and abs(float(pairwise_max_cosine)) > 0.1:
            w_note = " with default w=0.5" if default_w else f" with weight={float(weight):g}"
            findings.append(
                _hf(
                    "super_adapter_high_cosine",
                    "super_adapter",
                    "orthogonality",
                    (
                        "super_adapter pairwise |cosine|="
                        f"{abs(float(pairwise_max_cosine)):.3f} exceeds 0.10{w_note}; "
                        "adapters are not nearly orthogonal and may interfere when "
                        "concatenated."
                    ),
                    (
                        "Fit composition weights on the dev split with lora_soup, or route "
                        "adapters separately per harness."
                    ),
                    level="degraded",
                    overridable=True,
                    spec_label="Degraded (Caveat)",
                )
            )
