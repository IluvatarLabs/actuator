"""Zero-torch Composable Soft-Prompt Distillation (CSPD) bundle composition engine.

Concatenates two or more independently distilled ``cartridge_bundle`` soft prompts
``[P_1; ...; P_N]`` along the token dimension (axis 0) into a single verified
``cartridge_bundle`` without importing PyTorch or running any joint retraining.

Fail-closed invariants enforced before writing any bytes:
- Every input bundle passes TOCTOU-free SHA-256 ``bundle_manifest.json`` verification.
- Every input bundle carries a non-empty deterministic ``base_model_fingerprint``, and all
  bundles match identically (raising :class:`ContractMismatch` on any mismatch).
- All bundles match on ``hidden_size``, ``insert_position``, ``bos_token_id``, and
  ``system_header_token_ids`` (raising :class:`ContractMismatch` on mismatch).
- Context budget check ``max_model_len - sum(K_i) >= min_remaining_context`` (raising
  :class:`ActuatorRefusal` loudly if the composed prefix overflows the model context window).
- Declared supported output: Hugging Face ``inputs_embeds`` serving only
  (``actuator.load_cartridge(...)``); GGUF / Ollama / MLX / vLLM are unsupported.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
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

__all__ = [
    "DEFAULT_MIN_REMAINING_CONTEXT",
    "compose_soft_prompts",
]

DEFAULT_MIN_REMAINING_CONTEXT = 512


def _effective_max_model_len(
    bundles: Sequence[CartridgePrefix],
    explicit_max_model_len: int | None,
    *,
    model_config: Mapping[str, Any] | Path | str | None = None,
) -> int:
    """Resolve the base model's serving context bound (failing closed when unknown).

    Checks explicit ``max_model_len``, ``model_config`` architecture context-length aliases
    (``max_position_embeddings``, ``n_positions``, ``seq_length``, ``max_seq_len``, nested
    ``text_config``), and each bundle's recorded ``max_position_embeddings``. Never falls back
    to training ``max_seq_len`` as model capacity.
    """
    if explicit_max_model_len is not None:
        if isinstance(explicit_max_model_len, bool) or int(explicit_max_model_len) < 1:
            raise ActuatorRefusal(
                f"max_model_len must be a positive integer, got {explicit_max_model_len!r}.",
                code="invalid_argument",
            )
        return int(explicit_max_model_len)
    candidates: list[int] = []
    if model_config is not None:
        arch = canonical_model_arch_fields(model_config)
        cfg_ctx = arch.get("max_position_embeddings")
        if isinstance(cfg_ctx, int) and not isinstance(cfg_ctx, bool) and cfg_ctx > 0:
            candidates.append(int(cfg_ctx))
    for bundle in bundles:
        mpe = bundle.max_position_embeddings
        if mpe is not None:
            candidates.append(mpe)
    if not candidates:
        raise ActuatorRefusal(
            "Cannot verify remaining serving context for soft-prompt composition: neither "
            "`max_model_len`, `model_config`, nor bundle `max_position_embeddings` specifies "
            "the base model's serving context length (training `max_seq_len` is not a valid "
            "model capacity bound). Pass `--max-model-len <INT>` or `--model-config <PATH>`.",
            code="context_budget_unknown",
        )
    return min(candidates)


def _validate_compose_output_path(
    dest: Path,
    inputs: Sequence[CartridgePrefix],
    *,
    dry_run: bool,
) -> None:
    """Reject destination symlinks, input/output path aliasing, and non-empty existing targets."""
    if dest.is_symlink():
        raise ActuatorRefusal(
            f"Refusing to write composed soft-prompt bundle to symlink destination {dest}.",
            code="invalid_argument",
            facts={"out_dir": str(dest)},
        )
    dest_resolved = dest.resolve() if dest.exists() else (dest.parent.resolve() / dest.name)
    for idx, bundle in enumerate(inputs):
        in_resolved = bundle.bundle_dir.resolve()
        if (
            dest_resolved == in_resolved
            or in_resolved in dest_resolved.parents
            or dest_resolved in in_resolved.parents
        ):
            raise ActuatorRefusal(
                f"Output directory {dest} overlaps input bundle[{idx}] ({bundle.bundle_dir}); "
                "choose a disjoint destination directory so input bundles are never overwritten.",
                code="invalid_argument",
                facts={"out_dir": str(dest), "input_bundle": str(bundle.bundle_dir)},
            )
    if not dry_run and dest.exists():
        if not dest.is_dir():
            raise ActuatorRefusal(
                f"Output path {dest} exists and is not a directory.",
                code="invalid_argument",
                facts={"out_dir": str(dest)},
            )
        if any(dest.iterdir()):
            raise ActuatorRefusal(
                f"Output directory {dest} already exists and is not empty; choose a new or empty "
                "directory for composed soft-prompt output.",
                code="invalid_argument",
                facts={"out_dir": str(dest)},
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
    """Concatenate ``[P_1; ...; P_N]`` verified soft-prompt bundles along token dim 0.

    Returns a structured composition summary dict with component SHA-256 provenance.
    """
    if isinstance(bundle_paths, (str, Path)) or len(bundle_paths) < 2:
        count = 1 if isinstance(bundle_paths, (str, Path)) else len(bundle_paths)
        raise ActuatorRefusal(
            f"Soft-prompt composition requires at least 2 cartridge bundles, got {count}.",
            code="invalid_argument",
        )
    if isinstance(min_remaining_context, bool) or int(min_remaining_context) < 1:
        raise ActuatorRefusal(
            f"min_remaining_context must be a positive integer, got {min_remaining_context!r}.",
            code="invalid_argument",
        )
    min_rem = int(min_remaining_context)

    loaded: list[CartridgePrefix] = []
    for raw_path in bundle_paths:
        bundle_path = Path(raw_path).expanduser()
        loaded.append(
            load_cartridge_prefix(
                bundle_path,
                expected_base_model=expected_base_model,
                expected_base_model_fingerprint=expected_base_model_fingerprint,
                model_config=model_config,
                verify=verify,
                verify_contract=verify_contract,
                as_torch=False,
            )
        )

    errors: list[str] = []
    ref = loaded[0]
    ref_fp = ref.base_model_fingerprint
    ref_arch_fp = ref.config.get("base_model_arch_fingerprint")
    ref_source_raw = ref.config.get("base_model_source_id") or ref.base_model
    ref_source = (
        str(ref_source_raw).strip()
        if isinstance(ref_source_raw, str) and ref_source_raw.strip()
        else None
    )
    ref_rev_raw = ref.config.get("base_model_revision")
    ref_rev = (
        str(ref_rev_raw).strip()
        if isinstance(ref_rev_raw, str) and ref_rev_raw.strip()
        else _extract_hub_snapshot_commit(ref_source)
    )
    ref_w_digest_raw = ref.config.get("base_model_weights_digest")
    ref_w_digest = (
        str(ref_w_digest_raw).strip()
        if isinstance(ref_w_digest_raw, str) and ref_w_digest_raw.strip()
        else None
    )
    ref_live_w_raw = ref.config.get("base_model_live_weights_digest")
    ref_live_w_digest = (
        str(ref_live_w_raw).strip()
        if isinstance(ref_live_w_raw, str) and ref_live_w_raw.strip()
        else None
    )
    all_share_live_digest = bool(ref_live_w_digest)
    unpinned_disk_digests: set[str] = set()
    unpinned_live_digests: set[str] = set()
    unpinned_any = False
    all_unpinned_have_disk = True
    all_unpinned_have_live = True
    ref_hidden = ref.hidden_size
    ref_insert = ref.insert_position
    ref_bos = ref.config.get("bos_token_id")
    ref_sys_hdr = ref.config.get("system_header_token_ids")

    for idx, bundle in enumerate(loaded):
        if not bundle.base_model_fingerprint:
            errors.append(
                f"bundle[{idx}] ({bundle.bundle_dir}) is missing required base_model_fingerprint "
                "(fail-closed composition requires deterministic base_model_fingerprint on every component)"
            )
        elif ref_fp and bundle.base_model_fingerprint != ref_fp:
            errors.append(
                f"bundle[{idx}] ({bundle.bundle_dir}) base_model_fingerprint "
                f"{bundle.base_model_fingerprint!r} != bundle[0] {ref_fp!r}"
            )
        b_source_raw = bundle.config.get("base_model_source_id") or bundle.base_model
        b_source = (
            str(b_source_raw).strip()
            if isinstance(b_source_raw, str) and b_source_raw.strip()
            else None
        )
        b_rev_raw = bundle.config.get("base_model_revision")
        b_rev = (
            str(b_rev_raw).strip()
            if isinstance(b_rev_raw, str) and b_rev_raw.strip()
            else _extract_hub_snapshot_commit(b_source)
        )
        if b_rev != ref_rev:
            errors.append(
                f"bundle[{idx}] ({bundle.bundle_dir}) base_model_revision {b_rev!r} != "
                f"bundle[0] {ref_rev!r}"
            )
        b_w_digest_raw = bundle.config.get("base_model_weights_digest")
        b_w_digest = (
            str(b_w_digest_raw).strip()
            if isinstance(b_w_digest_raw, str) and b_w_digest_raw.strip()
            else None
        )
        b_live_w_raw = bundle.config.get("base_model_live_weights_digest")
        b_live_w_digest = (
            str(b_live_w_raw).strip()
            if isinstance(b_live_w_raw, str) and b_live_w_raw.strip()
            else None
        )
        if not b_live_w_digest or b_live_w_digest != ref_live_w_digest:
            all_share_live_digest = False
        if not (_is_immutable_commit_sha(ref_rev) and _is_immutable_commit_sha(b_rev)):
            unpinned_any = True
            if not ref_source or not b_source:
                errors.append(
                    f"bundle[{idx}] ({bundle.bundle_dir}) lacks verified base_model source "
                    "identity required when base_model_revision is unpinned"
                )
            elif not _same_unpinned_model_source(ref_source, b_source):
                errors.append(
                    f"bundle[{idx}] ({bundle.bundle_dir}) unpinned base_model source "
                    f"{b_source!r} != bundle[0] {ref_source!r}"
                )
            if b_w_digest:
                unpinned_disk_digests.add(b_w_digest)
            else:
                all_unpinned_have_disk = False
            if b_live_w_digest:
                unpinned_live_digests.add(b_live_w_digest)
            else:
                all_unpinned_have_live = False
        elif ref_w_digest and b_w_digest and b_w_digest != ref_w_digest:
            errors.append(
                f"bundle[{idx}] ({bundle.bundle_dir}) base_model_weights_digest "
                f"{b_w_digest!r} != bundle[0] {ref_w_digest!r}"
            )
        if bundle.hidden_size != ref_hidden:
            errors.append(
                f"bundle[{idx}] ({bundle.bundle_dir}) hidden_size {bundle.hidden_size} != "
                f"bundle[0] {ref_hidden}"
            )
        if bundle.insert_position != ref_insert:
            errors.append(
                f"bundle[{idx}] ({bundle.bundle_dir}) insert_position {bundle.insert_position!r} != "
                f"bundle[0] {ref_insert!r}"
            )
        if bundle.config.get("bos_token_id") != ref_bos and (
            bundle.config.get("bos_token_id") is not None and ref_bos is not None
        ):
            errors.append(
                f"bundle[{idx}] ({bundle.bundle_dir}) bos_token_id "
                f"{bundle.config.get('bos_token_id')!r} != bundle[0] {ref_bos!r}"
            )
        if bundle.config.get("system_header_token_ids") != ref_sys_hdr and (
            bundle.config.get("system_header_token_ids") is not None and ref_sys_hdr is not None
        ):
            errors.append(
                f"bundle[{idx}] ({bundle.bundle_dir}) system_header_token_ids "
                f"{bundle.config.get('system_header_token_ids')!r} != bundle[0] {ref_sys_hdr!r}"
            )

    if unpinned_any:
        if len(unpinned_disk_digests) > 1:
            errors.append(
                "contradictory base_model_weights_digest values across unpinned composition "
                f"bundles ({sorted(unpinned_disk_digests)!r})"
            )
        if len(unpinned_live_digests) > 1:
            errors.append(
                "contradictory base_model_live_weights_digest values across unpinned composition "
                f"bundles ({sorted(unpinned_live_digests)!r})"
            )
        if not (all_unpinned_have_disk or all_unpinned_have_live):
            errors.append(
                "unpinned composition bundles lack a common base_model_weights_digest or "
                "base_model_live_weights_digest across every component (fail-closed verification)"
            )

    if errors:
        raise ContractMismatch(
            "Cannot compose incompatible soft-prompt bundles: " + "; ".join(errors) + ".",
            errors=tuple(errors),
        )

    total_prefix_tokens = sum(b.num_prefix_tokens for b in loaded)
    eff_max_model_len = _effective_max_model_len(loaded, max_model_len, model_config=model_config)
    remaining_context = eff_max_model_len - total_prefix_tokens
    if remaining_context < min_rem:
        raise ActuatorRefusal(
            f"Composed soft prompt requires {total_prefix_tokens} prefix tokens, leaving only "
            f"{remaining_context} token(s) of context inside max_model_len={eff_max_model_len} "
            f"(minimum required remaining context is {min_rem}). Reduce the number of composed "
            "experts, use shorter prefix cartridges, or target a model with a larger context window.",
            code="context_budget_exceeded",
            facts={
                "total_prefix_tokens": total_prefix_tokens,
                "max_model_len": eff_max_model_len,
                "remaining_context": remaining_context,
                "min_remaining_context": min_rem,
                "component_counts": [b.num_prefix_tokens for b in loaded],
            },
        )

    components: list[dict[str, Any]] = []
    for idx, bundle in enumerate(loaded):
        components.append(
            {
                "index": idx,
                "bundle_dir": str(bundle.bundle_dir),
                "bundle_manifest_sha256": bundle.bundle_manifest_sha256,
                "num_prefix_tokens": bundle.num_prefix_tokens,
                "mode": bundle.mode,
                "insert_position": bundle.insert_position,
                "base_model": bundle.base_model,
                "base_model_fingerprint": bundle.base_model_fingerprint,
            }
        )

    dest = Path(out_dir).expanduser()
    _validate_compose_output_path(dest, loaded, dry_run=dry_run)
    if dry_run:
        return {
            "dry_run": True,
            "out_dir": str(dest),
            "artifact_kind": CARTRIDGE_ARTIFACT_KIND,
            "cartridge_kind": CARTRIDGE_KIND,
            "base_model": ref.base_model,
            "base_model_fingerprint": ref_fp,
            "num_prefix_tokens": total_prefix_tokens,
            "hidden_size": ref_hidden,
            "insert_position": ref_insert,
            "max_model_len": eff_max_model_len,
            "remaining_context": remaining_context,
            "min_remaining_context": min_rem,
            "components": components,
            "supported_outputs": list(CARTRIDGE_SUPPORTED_OUTPUTS),
            "unsupported_targets": list(CARTRIDGE_UNSUPPORTED_TARGETS),
        }

    import numpy as np
    import safetensors.numpy as st_np

    arrays = [
        np.ascontiguousarray(np.asarray(b.prefix_embeddings, dtype=np.float32)) for b in loaded
    ]
    composed = np.ascontiguousarray(np.concatenate(arrays, axis=0), dtype=np.float32)
    expected_shape = (total_prefix_tokens, ref_hidden)
    if tuple(composed.shape) != expected_shape:
        raise ActuatorRefusal(
            (
                f"Internal composition shape error: got {tuple(composed.shape)}, expected "
                f"{expected_shape}."
            )
        )

    forward_dtype = ref.config.get("forward_dtype") or "bfloat16"
    config_doc: dict[str, Any] = {
        "format": CARTRIDGE_ARTIFACT_KIND,
        "format_version": 1,
        "cartridge_kind": CARTRIDGE_KIND,
        "mode": ref.mode if len({b.mode for b in loaded}) == 1 else "composed",
        "composed": True,
        "component_modes": [b.mode for b in loaded],
        "insert_position": ref_insert,
        "base_model": ref.base_model,
        "base_model_revision": ref.config.get("base_model_revision"),
        **({"base_model_source_id": ref_source} if ref_source else {}),
        **({"base_model_weights_digest": ref_w_digest} if ref_w_digest else {}),
        **(
            {"base_model_live_weights_digest": ref_live_w_digest}
            if all_share_live_digest and ref_live_w_digest
            else {}
        ),
        "tokenizer_fingerprint": ref.config.get("tokenizer_fingerprint"),
        **({"base_model_arch_fingerprint": ref_arch_fp} if ref_arch_fp else {}),
        "base_model_fingerprint": ref_fp,
        "num_prefix_tokens": total_prefix_tokens,
        "hidden_size": ref_hidden,
        "master_dtype": "float32",
        "forward_dtype": str(forward_dtype),
        "max_position_embeddings": int(eff_max_model_len),
        "remaining_context": int(remaining_context),
        **({"system_header_token_ids": list(ref_sys_hdr)} if ref_sys_hdr else {}),
        **(
            {"bos_token_id": int(ref_bos)}
            if isinstance(ref_bos, int) and not isinstance(ref_bos, bool)
            else {}
        ),
        "components": components,
        "weights_file": CARTRIDGE_WEIGHTS_FILENAME,
        "supported_outputs": list(CARTRIDGE_SUPPORTED_OUTPUTS),
        "unsupported_targets": list(CARTRIDGE_UNSUPPORTED_TARGETS),
    }

    dest.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{dest.name}.staging.", dir=str(dest.parent)))
    try:
        st_np.save_file(
            {"prefix_embeddings": composed}, str(stage_dir / CARTRIDGE_WEIGHTS_FILENAME)
        )
        (stage_dir / CARTRIDGE_CONFIG_FILENAME).write_text(
            json.dumps(config_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        provenance_sha = sha256_json(components)
        _manifest_path, manifest_sha = write_cartridge_bundle_manifest(
            stage_dir,
            eval_report_filename=None,
            split_manifest_sha256=provenance_sha,
            base_model=ref.base_model,
            base_model_revision=ref.config.get("base_model_revision"),
            tokenizer_fingerprint=ref.config.get("tokenizer_fingerprint"),
            base_model_fingerprint=ref_fp,
            extra={
                "composed": True,
                "insert_position": ref_insert,
                "num_prefix_tokens": total_prefix_tokens,
                "component_bundles": components,
            },
        )
        verify_cartridge_bundle(stage_dir)

        if dest.is_symlink():
            raise ActuatorRefusal(
                f"Refusing to write composed soft-prompt bundle to symlink destination {dest}.",
                code="invalid_argument",
            )
        if dest.exists():
            if not dest.is_dir() or any(dest.iterdir()):
                raise ActuatorRefusal(
                    f"Output directory {dest} is not an empty directory.",
                    code="invalid_argument",
                )
            dest.rmdir()
        os.rename(stage_dir, dest)
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise
    verify_cartridge_bundle(dest)

    return {
        "dry_run": False,
        "out_dir": str(dest),
        "artifact_kind": CARTRIDGE_ARTIFACT_KIND,
        "cartridge_kind": CARTRIDGE_KIND,
        "bundle_manifest_sha256": manifest_sha,
        "base_model": ref.base_model,
        "base_model_fingerprint": ref_fp,
        "num_prefix_tokens": total_prefix_tokens,
        "hidden_size": ref_hidden,
        "insert_position": ref_insert,
        "max_model_len": eff_max_model_len,
        "remaining_context": remaining_context,
        "min_remaining_context": min_rem,
        "components": components,
        "supported_outputs": list(CARTRIDGE_SUPPORTED_OUTPUTS),
        "unsupported_targets": list(CARTRIDGE_UNSUPPORTED_TARGETS),
    }
