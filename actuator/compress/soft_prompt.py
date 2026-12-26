"""Join several trained soft-prompt bundles for one model into a single, longer bundle."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.adapters.specialist.cartridge import (
    CARTRIDGE_ARTIFACT_KIND,
    CARTRIDGE_CONFIG_FILENAME,
    CARTRIDGE_KIND,
    CARTRIDGE_SUPPORTED_OUTPUTS,
    CARTRIDGE_UNSUPPORTED_TARGETS,
    CARTRIDGE_WEIGHTS_FILENAME,
    CartridgePrefix,
    _extract_hub_snapshot_commit,
    _is_immutable_commit_sha,
    _same_unpinned_model_source,
    canonical_model_arch_fields,
    load_cartridge_prefix,
    verify_cartridge_bundle,
    write_cartridge_bundle_manifest,
)
from actuator.adapters.specialist.policy import ContractMismatch, sha256_json
from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_stage_dir, atomic_write_json
from actuator.recipes.contracts import CompatFinding, refuse

DEFAULT_MIN_REMAINING_CONTEXT = 512


@dataclass(frozen=True)
class _Base:
    src: str
    rev: str | None
    disk: str | None
    live: str | None


def _base_of(b: CartridgePrefix) -> _Base:
    cfg = b.config
    src = cfg.get("base_model_source_id") or b.base_model
    return _Base(
        src,
        cfg.get("base_model_revision") or _extract_hub_snapshot_commit(src),
        cfg.get("base_model_weights_digest"),
        cfg.get("base_model_live_weights_digest"),
    )


def _refuse_mixed(bundles: Sequence[CartridgePrefix]) -> None:
    """Refuse bundles that weren't all trained on the same model, for the same place in a prompt."""
    first = bundles[0]
    bases = [_base_of(b) for b in bundles]
    base0 = bases[0]
    pinned = _is_immutable_commit_sha(base0.rev)
    problems = []
    for i, (bundle, base) in enumerate(zip(bundles, bases, strict=True)):
        cfg = bundle.config
        fps = {bundle.base_model_fingerprint, first.base_model_fingerprint}
        checks = {
            "base_model_fingerprint mismatch": len(fps) > 1 or None in fps,
            f"base_model_revision {base.rev!r} != {base0.rev!r}": base.rev != base0.rev,
            "unpinned base_model source mismatch": not pinned
            and not _same_unpinned_model_source(base0.src, base.src),
            "base_model_weights_digest mismatch": pinned
            and len({base.disk, base0.disk} - {None}) > 1,
            "hidden_size/insert_position mismatch": (bundle.hidden_size, bundle.insert_position)
            != (first.hidden_size, first.insert_position),
            "bos_token_id mismatch": None
            not in (cfg.get("bos_token_id"), first.config.get("bos_token_id"))
            and cfg["bos_token_id"] != first.config["bos_token_id"],
            "system_header_token_ids mismatch": None
            not in (cfg.get("system_header_token_ids"), first.config.get("system_header_token_ids"))
            and cfg["system_header_token_ids"] != first.config["system_header_token_ids"],
        }
        problems += [f"bundle[{i}] ({bundle.bundle_dir}) {p}" for p, hit in checks.items() if hit]
    on_disk = {b.disk for b in bases}
    live = {b.live for b in bases}
    agree = None not in on_disk or None not in live
    if not pinned and not (agree and len(on_disk - {None}) < 2 and len(live - {None}) < 2):
        problems.append("unpinned bundles lack a common weights digest")
    if problems:
        raise ContractMismatch(
            f"Cannot compose incompatible soft-prompt bundles: {'; '.join(problems)}.",
            errors=tuple(problems),
        )


def problems(step: Any) -> Iterator[CompatFinding]:
    """Whether a step is given several soft prompts that can be read."""
    paths = [made.name for _, made in step.taken if not made.step] + list(
        map(str, step.options.bundles or ())
    )
    count = len(paths) + sum(bool(made.step) for _, made in step.taken)
    for path in paths:
        try:
            verify_cartridge_bundle(Path(path).expanduser())
        except (ActuatorRefusal, OSError, ValueError, KeyError) as exc:
            yield refuse(
                "soft_prompt_compose_invalid_input",
                f"`{path}` holds no usable soft prompt: {str(exc).rstrip('.')}.",
                "Name a folder that a `cartridge` step wrote.",
            )
    if count < 2:
        yield refuse(
            "soft_prompt_compose_too_few_bundles",
            f"{step.named} joins several soft prompts, and it was given {count}.",
            "Name two or more in `inputs` or `bundles`.",
        )


def compose_soft_prompts(
    bundle_paths: Sequence[str | Path],
    out_dir: str | Path,
    *,
    max_model_len: int | None = None,
    min_remaining_context: int = DEFAULT_MIN_REMAINING_CONTEXT,
    expected_base_model: str | None = None,
    expected_base_model_fingerprint: str | None = None,
    model_config: Mapping[str, Any] | Path | str | None = None,
    verify: bool = True,
    verify_contract: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Write the bundles' prefixes, in order, as one bundle that still leaves room to answer."""
    if isinstance(bundle_paths, (str, Path)) or len(bundle_paths) < 2:
        raise ActuatorRefusal(
            "Composition requires at least 2 cartridge bundles.", code="invalid_argument"
        )
    if min_remaining_context < 1:
        raise ActuatorRefusal("min_remaining_context must be positive.", code="invalid_argument")
    bundles = [
        load_cartridge_prefix(
            Path(p).expanduser(),
            expected_base_model=expected_base_model,
            expected_base_model_fingerprint=expected_base_model_fingerprint,
            model_config=model_config,
            verify=verify,
            verify_contract=verify_contract,
        )
        for p in bundle_paths
    ]
    _refuse_mixed(bundles)
    if max_model_len is not None:
        if max_model_len < 1:
            raise ActuatorRefusal("max_model_len must be positive.", code="invalid_argument")
        context = max_model_len
    else:
        known = [b.max_position_embeddings for b in bundles]
        if model_config is not None:
            known.append(canonical_model_arch_fields(model_config).get("max_position_embeddings"))
        if not any(known):
            raise ActuatorRefusal(
                "Cannot determine max_model_len; pass --max-model-len.",
                code="context_budget_unknown",
            )
        context = min(filter(None, known))
    tokens = sum(b.num_prefix_tokens for b in bundles)
    left = context - tokens
    if left < min_remaining_context:
        raise ActuatorRefusal(
            f"Composed prefix ({tokens}) leaves {left} < {min_remaining_context} in max_model_len={context}.",
            code="context_budget_exceeded",
            facts={
                "total_prefix_tokens": tokens,
                "max_model_len": context,
                "remaining_context": left,
            },
        )
    out = Path(out_dir).expanduser()
    where = out.resolve()
    sources = [b.bundle_dir.resolve() for b in bundles]
    if out.is_symlink() or any(where in (s, *s.parents) or s in where.parents for s in sources):
        raise ActuatorRefusal(f"Invalid or overlapping destination {out}.", code="invalid_argument")
    if not dry_run and (out.is_file() or (out.is_dir() and any(out.iterdir()))):
        raise ActuatorRefusal(f"Output directory {out} is non-empty.", code="invalid_argument")
    first = bundles[0]
    own = ("num_prefix_tokens", "mode", "insert_position", "base_model", "base_model_fingerprint")
    components = [
        {
            "index": i,
            "bundle_dir": str(b.bundle_dir),
            "bundle_manifest_sha256": b.bundle_manifest_sha256,
            **{n: getattr(b, n) for n in own},
        }
        for i, b in enumerate(bundles)
    ]
    composed = {
        "cartridge_kind": CARTRIDGE_KIND,
        "base_model": first.base_model,
        "base_model_fingerprint": first.base_model_fingerprint,
        "num_prefix_tokens": tokens,
        "hidden_size": first.hidden_size,
        "insert_position": first.insert_position,
        "remaining_context": left,
        "components": components,
        "supported_outputs": list(CARTRIDGE_SUPPORTED_OUTPUTS),
        "unsupported_targets": list(CARTRIDGE_UNSUPPORTED_TARGETS),
    }
    summary = {
        "dry_run": dry_run,
        "out_dir": str(out),
        "artifact_kind": CARTRIDGE_ARTIFACT_KIND,
        "max_model_len": context,
        "min_remaining_context": min_remaining_context,
        **composed,
    }
    if dry_run:
        return summary
    import numpy as np
    from safetensors.numpy import save_file

    b_src, _, b_disk, b_live = _base_of(first)
    modes = [b.mode for b in bundles]
    live = {_base_of(b)[3] for b in bundles}
    known = {
        "base_model_source_id": b_src,
        "base_model_weights_digest": b_disk,
        "base_model_live_weights_digest": b_live if len(live) == 1 else None,
        **{
            k: first.config.get(k)
            for k in ("base_model_arch_fingerprint", "system_header_token_ids", "bos_token_id")
        },
    }
    config = {
        "format": CARTRIDGE_ARTIFACT_KIND,
        "format_version": 1,
        "mode": modes[0] if len(set(modes)) == 1 else "composed",
        "composed": True,
        "component_modes": modes,
        "base_model_revision": first.config.get("base_model_revision"),
        "tokenizer_fingerprint": first.config.get("tokenizer_fingerprint"),
        "master_dtype": "float32",
        "forward_dtype": first.config.get("forward_dtype") or "bfloat16",
        "max_position_embeddings": context,
        "weights_file": CARTRIDGE_WEIGHTS_FILENAME,
        **composed,
        **{k: v for k, v in known.items() if v is not None},
    }
    prefix = np.concatenate([b.prefix_embeddings for b in bundles]).astype(np.float32)
    if out.is_dir():
        out.rmdir()
    with atomic_stage_dir(out) as staged:
        save_file({"prefix_embeddings": prefix}, staged / CARTRIDGE_WEIGHTS_FILENAME)
        atomic_write_json(staged / CARTRIDGE_CONFIG_FILENAME, config, sort_keys=True, mode=0o644)
        _, digest = write_cartridge_bundle_manifest(
            staged,
            eval_report_filename=None,
            split_manifest_sha256=sha256_json(components),
            base_model=first.base_model,
            base_model_revision=config["base_model_revision"],
            tokenizer_fingerprint=config["tokenizer_fingerprint"],
            base_model_fingerprint=first.base_model_fingerprint,
            extra={
                "composed": True,
                "insert_position": first.insert_position,
                "num_prefix_tokens": tokens,
                "component_bundles": components,
            },
        )
        verify_cartridge_bundle(staged)
    return {**summary, "bundle_manifest_sha256": digest}
