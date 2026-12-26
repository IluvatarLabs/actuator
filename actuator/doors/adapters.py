"""Combining LoRA adapters without their base model: exact concatenation or truncated SVD."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_json
from actuator.io.safe_tree import sha256_file
from actuator.modeling.probes import (
    extract_lora_pairs,
    load_lora_tensors,
    resolve_lora_scale,
    strip_peft_prefix,
)
from actuator.recipes.contracts import CompatFinding, refuse, warn
from actuator.recipes.optimizers import stacked_rank
from actuator.recipes.schema import hub_source
from actuator.recipes.stages import acl_allows_target, intersect_acl_scopes
from actuator.recipes.traits import _read_json_dict

_LINEAGE = {
    alias: name
    for name, aliases in (
        ("bf16", ("bf16", "bfloat16")),
        ("fp16", ("fp16", "float16", "half")),
        ("nf4", ("nf4", "4bit", "4-bit", "qlora", "bnb_4bit")),
        ("affine4", ("affine4", "mlx_4bit", "mlx4")),
        ("int8", ("int8", "8bit", "8-bit", "bnb_8bit")),
        ("full_precision", ("full_precision", "fp32", "float32", "16bit", "full", "none")),
    )
    for alias in aliases
}


class AdapterCompositionError(ActuatorRefusal, ValueError):
    """Adapters that can't be read or combined."""


@dataclass(frozen=True)
class AdapterMetadata:
    path: Path
    base_model: str
    revision: str
    r: int
    rank_pattern: Mapping[str, Any]
    target_modules: Any
    lora_alpha: float
    use_rslora: bool
    use_dora: bool
    modules_to_save: tuple[str, ...]
    precision_lineage: str
    acl_scope: str


def _precision(*records: Mapping[str, Any]) -> str:
    """The first precision the records name, in their own words or a recipe's."""
    nested = [
        sec
        for rec in records
        for sec in (rec, rec.get("run"), rec.get("recipe"))
        if isinstance(sec, Mapping)
    ]
    nested += [s["training"] for s in nested if isinstance(s.get("training"), Mapping)]
    for rec in nested:
        for key in ("precision_lineage", "quantization", "dtype"):
            val = rec.get(key)
            if isinstance(val, str):
                name = _LINEAGE.get(val.strip().lower())
                if name:
                    return name
    return "unknown"


def _saved_modules(val: Any) -> tuple[str, ...]:
    return tuple(sorted({val} if isinstance(val, str) else set(val or ())))


def inspect_adapter(adapter_dir: Path | str) -> AdapterMetadata:
    """What an adapter's config, and the receipt beside it, say about it."""
    root = Path(adapter_dir).expanduser()
    config = _read_json_dict(root / "adapter_config.json")
    if config is None:
        raise AdapterCompositionError(f"Adapter dir {root} is missing valid adapter_config.json.")
    receipt = (
        _read_json_dict(root / "receipt.json")
        or _read_json_dict(root.parent / "receipt.json")
        or {}
    )
    records = (config, _read_json_dict(root / "adapter_composition.json") or {}, receipt)
    try:
        rank = int(config.get("r", 0))
        alpha = float(config.get("lora_alpha", rank))
    except (TypeError, ValueError) as exc:
        raise AdapterCompositionError(f"{root}/adapter_config.json: bad r/alpha: {exc}") from exc
    scopes = (record.get("acl_scope") for record in records)
    return AdapterMetadata(
        root,
        str(config.get("base_model_name_or_path") or "").strip(),
        str(config.get("revision") or "").strip(),
        rank,
        config.get("rank_pattern") or {},
        config.get("target_modules"),
        alpha,
        bool(config.get("use_rslora")),
        bool(config.get("use_dora")),
        _saved_modules(config.get("modules_to_save")),
        _precision(*records),
        next((s.strip() for s in scopes if isinstance(s, str) and s.strip()), "org"),
    )


_FEW_BITS = {"nf4", "affine4", "int8"}


def _merged_rank(
    adapters: Sequence[AdapterMetadata], method: str | None, svd_rank: int | None
) -> int:
    if method != "svd":
        return stacked_rank([vars(one) for one in adapters])
    return svd_rank or max(one.r for one in adapters)


def merge_problems(
    adapters: Sequence[AdapterMetadata],
    *,
    kind: str,
    method: str | None = None,
    svd_rank: int | None = None,
    max_rank: int | None = None,
    target_scope: str | None = None,
    weight: float | None = None,
) -> Iterator[CompatFinding]:
    """Why these adapters may not be merged into one by ``lora_soup`` or ``super_adapter``."""
    method = str(method or "cat").strip().lower()
    if method == "linear":
        yield refuse(
            "adapter_linear_combination_forbidden",
            "`linear` averages the two halves of each adapter apart, which mixes one adapter's "
            "half with another's.",
            "Set `method: cat`, or `method: svd` for a smaller result.",
        )
    elif method not in ("cat", "svd"):
        yield refuse(
            "adapter_merge_method_unknown",
            f"There is no way to merge adapters called `{method}`.",
            "Set `method: cat`, or `method: svd` with `svd_rank`.",
        )
    if len(adapters) < 2:
        yield refuse(
            "adapter_composition_too_few",
            f"`{kind}` makes one adapter of several, and it was given {len(adapters)}.",
            "Name two or more adapters of the same base model.",
        )
        return
    for one in adapters:
        yield from _of_one(one)
    yield from _of_all(adapters, target_scope)
    rank = _merged_rank(adapters, method, svd_rank)
    if max_rank is not None and rank > max_rank:
        yield refuse(
            "adapter_rank_exceeds_limit",
            f"The merged adapter has rank {rank}, over `max_lora_rank: {max_rank}`.",
            f"Raise `max_lora_rank` to {rank}, or merge by `lora_soup` with `method: svd` and a "
            "smaller `svd_rank`.",
        )
    if kind == "super_adapter" and weight in (None, 0.5) and len(adapters) != 3:
        yield warn(
            "super_adapter_default_weight_count",
            f"The weight 0.5 was shown to work for three adapters, and these are {len(adapters)}.",
            "Set `weight`, or let `tune_weights_on_dev: true` find it.",
        )


def _of_one(one: AdapterMetadata) -> Iterator[CompatFinding]:
    leave = "or leave that adapter out"
    if one.r < 1 or one.lora_alpha <= 0:
        yield refuse(
            "adapter_config_invalid",
            f"{one.path} says rank {one.r} and alpha {one.lora_alpha:g}, and both must be above 0.",
            f"Correct them in its `adapter_config.json`, {leave}.",
        )
    if one.use_dora:
        yield refuse(
            "adapter_dora_unsupported",
            f"{one.path} is a DoRA adapter, and the lengths it learned cannot be added to another "
            "adapter's weights.",
            "Merge each adapter into its model first, then merge the models with `mergekit`.",
        )
    if not one.base_model:
        yield refuse(
            "adapter_base_model_unknown",
            f"{one.path} does not say which base model it was trained on.",
            f"Name it as `base_model_name_or_path` in its `adapter_config.json`, {leave}.",
        )


def _of_all(
    adapters: Sequence[AdapterMetadata], target_scope: str | None
) -> Iterator[CompatFinding]:
    """Whether adapters share a base model, a precision, a place for each layer, and readers."""
    parsed = [(one, hub_source(one.base_model)) for one in adapters if one.base_model]
    models = sorted({model for _, (model, _) in parsed})
    pins = [one.revision or rev or "" for one, (_, rev) in parsed]
    if len(models) > 1:
        yield refuse(
            "adapter_base_model_mismatch",
            f"These adapters were trained on different base models: {', '.join(models)}.",
            "Merge adapters of one base model.",
        )
    elif len(set(pins)) > 1:
        named = ", ".join(pin or "one that is not named" for pin in dict.fromkeys(pins))
        yield refuse(
            "adapter_base_sha_mismatch",
            f"These adapters were trained on different revisions of their base model: {named}.",
            "Merge adapters of one revision.",
        )
    scopes = sorted({one.acl_scope for one in adapters})
    shared = intersect_acl_scopes(scopes)
    if shared is None:
        yield refuse(
            "adapter_acl_scope_incompatible",
            f"These adapters are for different people only: {', '.join(scopes)}.",
            "Keep them apart, and send each request to the adapter of its own group.",
        )
    elif target_scope and not acl_allows_target(shared, target_scope):
        yield refuse(
            "adapter_acl_scope_exceeds_target",
            f"The merged adapter would be for `{target_scope}`, and some of its parts for `{shared}` only.",
            f"Set `target_acl_scope: {shared}`, or leave those adapters out.",
        )
    uses = Counter(name for one in adapters for name in one.modules_to_save)
    twice = sorted(name for name, count in uses.items() if count > 1)
    if twice:
        yield refuse(
            "adapter_modules_to_save_conflict",
            f"More than one adapter replaces `{'`, `'.join(twice)}`, and a layer can be replaced once.",
            "Merge each adapter into its model first, then merge the models with `mergekit`.",
        )
    elif uses:
        yield warn(
            "adapter_modules_to_save_single_owner",
            f"`{'`, `'.join(sorted(uses))}` comes from one adapter as it is, not merged.",
            "Check the merged adapter on that adapter's own task.",
        )
    precisions = {one.precision_lineage for one in adapters}
    known = sorted(precisions - {"unknown"})
    if len(known) > 1 and _FEW_BITS & precisions:
        yield refuse(
            "adapter_mixed_precision_lineage",
            f"These adapters were trained on weights held in {' and in '.join(known)}, and each "
            "corrects the errors of its own.",
            "Merge adapters trained with the same `quantization`.",
        )
    elif known and "unknown" in precisions:
        yield warn(
            "adapter_unknown_precision_lineage",
            f"One adapter was trained on {known[0]} weights, and another does not say on which.",
            "Write `precision_lineage` in its `adapter_config.json`.",
        )


def _here(path: Any) -> bool:
    return Path(str(path)).expanduser().exists()


_UNSEEN = AdapterMetadata(Path(), "", "", 16, {}, None, 16, False, False, (), "unknown", "org")


def _made_by(step: Any) -> AdapterMetadata:
    """The adapter an earlier step will write, as far as its recipe tells."""
    if step.recipe is None or step.recipe.lora is None:
        parts = _adapters_of(step)[0]
        known = parts[0] if parts else _UNSEEN
        rank = _merged_rank(parts, step.options.method, step.options.svd_rank) if parts else 16
        saved = tuple(sorted({name for one in parts for name in one.modules_to_save}))
        return replace(known, path=Path(step.id), r=rank, rank_pattern={}, modules_to_save=saved)
    lora = step.recipe.lora
    said = step.recipe.lora_args
    return AdapterMetadata(
        Path(step.id),
        step.recipe.model,
        "",
        lora.r,
        said.get("rank_pattern") or {},
        None,
        lora.alpha,
        bool(said.get("use_rslora")),
        bool(said.get("use_dora")),
        _saved_modules(said.get("modules_to_save")),
        step.recipe.quantization or step.s.dtype or "unknown",
        step.leaves[0].scope or "org",
    )


def read_adapters(paths: Iterable[str]) -> tuple[list[AdapterMetadata], list[str]]:
    """What the configs of these adapters say, and what is wrong with those that cannot be read."""
    found = []
    unread = []
    for path in paths:
        try:
            found.append(inspect_adapter(path))
        except AdapterCompositionError as exc:
            unread.append(str(exc))
    return found, unread


def _adapters_of(step: Any) -> tuple[list[AdapterMetadata], list[str]]:
    """The adapters a merge step reads, and what is wrong with those that cannot be read."""
    makers = {before.id: before for before in step.before if before.id}
    given = [made for _, made in step.taken if made.kind in ("adapter", "adapters")]
    found = [_made_by(makers[made.step]) for made in given if made.step]
    paths = [made.name for made in given if not made.step] or (
        [] if given else [*(step.options.adapters or ())]
    )
    read, unread = read_adapters((path for path in map(str, paths) if _here(path)))
    return [*found, *read], unread


def problems(step: Any) -> Iterator[CompatFinding]:
    o = step.options
    listed = o.adapters or ()
    if isinstance(listed, str) or not all(isinstance(one, (str, Path)) for one in listed):
        yield refuse(
            "invalid_step_option",
            f"`adapters: {listed}` is not a list of adapter folders.",
            "Write `adapters: [path/to/a, path/to/b]`. An adapter of an earlier step goes under "
            "`inputs`.",
        )
        return
    found, unread = _adapters_of(step)
    for why in unread:
        yield refuse("adapter_config_invalid", why, "Name a folder that holds a LoRA adapter.")
    if unread or any(not _here(one) for one in listed):
        return
    yield from merge_problems(
        found,
        kind=step.kind,
        method=o.method or o.combination_type,
        svd_rank=o.svd_rank,
        max_rank=o.max_lora_rank,
        target_scope=o.target_acl_scope or step.scope,
        weight=o.weight,
    )
    if step.kind == "super_adapter" and (o.pairwise_max_cosine or 0) > 0.1:
        yield warn(
            "super_adapter_high_cosine",
            f"These adapters pull in the same direction (cosine {o.pairwise_max_cosine:g}, over "
            "0.1), so side by side they disturb each other.",
            "Merge them by `lora_soup` with `tune_weights_on_dev: true`.",
        )


@dataclass(frozen=True)
class _Loaded:
    """One adapter's weights: ``{module: (kind, scaled A, B)}`` and everything that isn't LoRA."""

    meta: AdapterMetadata
    config: dict[str, Any]
    pairs: dict[str, tuple[str, Any, Any]]
    other: dict[str, Any]
    dtype: Any
    record: dict[str, Any]


def _load(meta: AdapterMetadata) -> _Loaded:
    tensors, weights = load_lora_tensors(meta.path, error_cls=AdapterCompositionError)
    found, other = extract_lora_pairs(tensors, source=meta.path, error_cls=AdapterCompositionError)
    if not found:
        raise AdapterCompositionError("No LoRA A/B weight pairs found.")
    config_file = meta.path / "adapter_config.json"
    config = _read_json_dict(config_file) or {}
    rankless = {**config, "rank_pattern": None}
    pairs = {}
    for module, (kind, a_mat, b_mat) in found.items():
        # The stored matrices are the truth about rank, whatever a stale rank_pattern says.
        _, _, scale = resolve_lora_scale(strip_peft_prefix(module), rankless, a_mat.shape[0])
        pairs[module] = (kind, a_mat.float() * scale, b_mat.float())
    record = {
        "path": str(meta.path),
        "weights_file": weights.name,
        "weights_sha256": sha256_file(weights),
        "config_sha256": sha256_file(config_file),
        "r": meta.r,
        "lora_alpha": meta.lora_alpha,
        "acl_scope": meta.acl_scope,
        "precision_lineage": meta.precision_lineage,
    }
    return _Loaded(meta, config, pairs, other, next(iter(found.values()))[1].dtype, record)


def _overlap(one: _Loaded, two: _Loaded) -> float:
    """The Frobenius inner product of two adapters' weight changes, from their factors alone."""
    total = 0.0
    for module in one.pairs.keys() & two.pairs.keys():
        (_, a1, b1), (_, a2, b2) = (adapter.pairs[module] for adapter in (one, two))
        total += float(((b1.double().T @ b2.double()) * (a1.double() @ a2.double().T)).sum())
    return total


def _cosines(adapters: Sequence[_Loaded]) -> dict[str, float]:
    names = [a.meta.path.name for a in adapters]
    if len(set(names)) < len(names):
        names = [f"{i}:{name}" for i, name in enumerate(names)]
    sizes = []
    for adapter in adapters:
        sq = _overlap(adapter, adapter)
        if not math.isfinite(sq):
            held = ((n, t) for n, (_, *pair) in adapter.pairs.items() for t in pair)
            bad = next((n for n, t in held if not t.isfinite().all()), "its weights")
            raise AdapterCompositionError(
                f"{adapter.meta.path} has NaN or infinite values in {bad}."
            )
        sizes.append(math.sqrt(max(0.0, sq)))
    out = {}
    for j, later in enumerate(adapters):
        for i, earlier in enumerate(adapters[:j]):
            size = sizes[i] * sizes[j]
            cosine = _overlap(earlier, later) / size if size else 0.0
            out[f"{names[i]}::{names[j]}"] = max(-1.0, min(1.0, cosine))
    return out


def _combine(
    adapters: Sequence[_Loaded], weights: Sequence[float], *, method: str, rank: int, dtype: Any
) -> dict[str, Any]:
    """Every module's weighted sum of changes as one LoRA of ``rank``, zero-padded to it."""
    import torch

    from actuator.surgery.linalg import lora_qr_svd

    out = {}
    for module in sorted({name for adapter in adapters for name in adapter.pairs}):
        parts = [
            (weight, *adapter.pairs[module])
            for adapter, weight in zip(adapters, weights, strict=True)
            if module in adapter.pairs
        ]
        a_mat = torch.cat([weight * a for weight, _, a, _ in parts])
        b_mat = torch.cat([b for _, _, _, b in parts], dim=1)
        if method == "svd":
            qb, qa, u, s, vh = lora_qr_svd(b_mat, a_mat)
            a_mat = vh[:rank] @ qa.T
            b_mat = (qb @ u[:, :rank]) * s[:rank]
        padded_a = a_mat.new_zeros((rank, a_mat.shape[1]))
        padded_b = b_mat.new_zeros((b_mat.shape[0], rank))
        padded_a[: len(a_mat)] = a_mat
        padded_b[:, : b_mat.shape[1]] = b_mat
        names = (
            ("lora_embedding_A", "lora_embedding_B")
            if parts[0][1] == "embedding"
            else ("lora_A.weight", "lora_B.weight")
        )
        for name, tensor in zip(names, (padded_a, padded_b), strict=True):
            out[f"{module}.{name}"] = tensor.to(dtype).contiguous()
    return out


def compose(
    adapter_dirs: Sequence[Path | str],
    *,
    out_dir: Path | str,
    mode: str = "lora_soup",
    weights: Sequence[float] | float | None = None,
    method: str | None = None,
    svd_rank: int | None = None,
    target_acl_scope: str | None = None,
    max_lora_rank: int | None = None,
    allow_rslora_rescale: bool | None = None,
) -> dict[str, Any]:
    """Several adapters as one, without their base model.

    ``lora_soup`` adds them up, each at its own weight (equal unless given), exactly (``cat``)
    or cut to ``svd_rank`` (``svd``). ``super_adapter`` sets them side by side at one weight,
    0.5 unless given. ``allow_rslora_rescale`` is accepted for compatibility; rsLoRA scaling is
    folded automatically.
    """
    count = len(adapter_dirs)
    if weights is None:
        weights = 0.5 if mode == "super_adapter" else 1.0 / max(count, 1)
    weights = [float(weights)] * count if isinstance(weights, (int, float)) else list(weights)
    if len(weights) != count or not all(map(math.isfinite, weights)):
        raise AdapterCompositionError("weights must be finite floats matching adapter_dirs.")
    method = (method or "cat").strip().lower()
    if mode == "super_adapter":
        if max(weights, default=0.0) - min(weights, default=0.0) > 1e-9:
            raise AdapterCompositionError(
                "mode='super_adapter' gives every adapter one weight; mode='lora_soup' takes one for each."
            )
        method = "cat"
        svd_rank = None
    metas = [inspect_adapter(path) for path in adapter_dirs]
    first_w = weights[0] if mode == "super_adapter" and weights else None
    found = tuple(
        merge_problems(
            metas,
            kind=mode,
            method=method,
            svd_rank=svd_rank,
            max_rank=max_lora_rank,
            target_scope=target_acl_scope,
            weight=first_w,
        )
    )
    errors = [f.message for f in found if f.is_blocking]
    warnings = [f.message for f in found if not f.is_blocking]
    if errors:
        raise AdapterCompositionError("Cannot compose adapters:\n- " + "\n- ".join(errors))
    adapters = [_load(meta) for meta in metas]
    seen: dict[str, tuple[Any, ...]] = {}
    other: dict[str, Any] = {}
    for adapter in adapters:
        for mod, (kind, a_mat, b_mat) in adapter.pairs.items():
            shape = (kind, a_mat.shape[1], b_mat.shape[0])
            if seen.setdefault(mod, shape) != shape:
                raise AdapterCompositionError(f"Kind/shape mismatch for {mod}.")
        repeated = next((name for name in adapter.other if name in other), None)
        if repeated is not None:
            raise AdapterCompositionError(f"Conflicting non-LoRA tensor {repeated!r}.")
        other |= {name: tensor.contiguous() for name, tensor in adapter.other.items()}
    cosines = _cosines(adapters)
    closest = max(map(abs, cosines.values()))
    if mode == "super_adapter" and closest > 0.1:
        warnings.append(
            f"Pairwise |cosine|={closest:.4f} (> 0.1); adapters are not near-orthogonal."
        )
    actual_ranks = [
        {
            "r": a.meta.r,
            "rank_pattern": {n: len(m) for n, (_, m, _) in a.pairs.items() if len(m) != a.meta.r},
            "target_modules": list(a.pairs),
        }
        for a in adapters
    ]
    rank = (
        stacked_rank(actual_ranks)
        if method == "cat"
        else (svd_rank if svd_rank is not None else max(meta.r for meta in metas))
    )
    if rank < 1 or (max_lora_rank is not None and rank > max_lora_rank):
        raise AdapterCompositionError(
            f"Effective rank {rank} invalid for max_lora_rank={max_lora_rank}."
        )
    tensors = _combine(adapters, weights, method=method, rank=rank, dtype=adapters[0].dtype)
    known = sorted({m.precision_lineage for m in metas} - {"unknown"})
    first = metas[0].precision_lineage
    shared = {
        "acl_scope": target_acl_scope or intersect_acl_scopes([m.acl_scope for m in metas]),
        "precision_lineage": known[0] if known and first == "unknown" else first,
        "lora_alpha": rank,
    }
    raw_targets = [a.config.get("target_modules") or [] for a in adapters]
    if all(isinstance(t, str) for t in raw_targets):
        pats = list(dict.fromkeys(raw_targets))
        targets: str | list[str] = pats[0] if len(pats) == 1 else "|".join(f"({p})" for p in pats)
    else:
        targets = sorted({n for t in raw_targets for n in ([t] if isinstance(t, str) else t)})
    config = {
        **adapters[0].config,
        **shared,
        "base_model_name_or_path": metas[0].base_model,
        "r": rank,
        "use_rslora": False,
        "use_dora": False,
        "alpha_pattern": {},
        "rank_pattern": {},
        "target_modules": targets,
        "modules_to_save": sorted({n for m in metas for n in m.modules_to_save}) or None,
    }
    from safetensors.torch import save_file

    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    weights_file = out / "adapter_model.safetensors"
    save_file(other | tensors, str(weights_file), metadata={"format": "pt"})
    config_file = atomic_write_json(out / "adapter_config.json", config, sort_keys=True)
    manifest = {
        "schema": "actuator.adapter_composition/v1",
        "mode": mode,
        "method": method,
        "out_dir": str(out),
        "base_model": metas[0].base_model,
        **shared,
        "effective_rank": rank,
        "weights": list(weights),
        "inputs": [adapter.record for adapter in adapters],
        "output_weights_sha256": sha256_file(weights_file),
        "output_config_sha256": sha256_file(config_file),
        "pairwise_cosine": cosines,
        "max_abs_cosine": round(closest, 6),
        "n_layers": len(tensors) // 2,
        "warnings": warnings,
    }
    atomic_write_json(out / "adapter_composition.json", manifest, sort_keys=True)
    return manifest
