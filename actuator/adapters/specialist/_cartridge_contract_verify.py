"""Cartridge model/tokenizer fingerprinting, checkpoint/live weight digests, and contract checks.

Zero top-level PyTorch imports.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.adapters.specialist._common import positive_int
from actuator.adapters.specialist.policy import ContractMismatch, IntegrityError, sha256_json

logger = logging.getLogger(__name__)

_CANONICAL_ARCH_KEYS: tuple[str, ...] = (
    "model_type",
    "architectures",
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "qk_rope_head_dim",
    "qk_nope_head_dim",
    "v_head_dim",
    "kv_lora_rank",
    "intermediate_size",
    "vocab_size",
    "tie_word_embeddings",
    "rms_norm_eps",
    "rope_theta",
    "max_position_embeddings",
    "num_local_experts",
    "num_experts_per_tok",
)
_MLA_CONFIG_KEYS: frozenset[str] = frozenset(
    {"qk_rope_head_dim", "qk_nope_head_dim", "v_head_dim", "kv_lora_rank", "q_lora_rank"}
)
_DEEPSEEK_MLA_MODEL_TYPES: frozenset[str] = frozenset(
    {"deepseek_v2", "deepseek_v3", "deepseek_v32", "deepseek_v4"}
)
_CTX_LEN_ALIASES: tuple[str, ...] = (
    "max_position_embeddings",
    "n_positions",
    "seq_length",
    "max_seq_len",
)
_WEIGHT_SHARD_SUFFIXES: tuple[str, ...] = (".safetensors", ".bin", ".pt", ".gguf")
_WEIGHT_DIGEST_CHUNK_BYTES = 4 * 1024 * 1024
_LIVE_WEIGHT_DIGEST_CHUNK_BYTES = 16 * 1024 * 1024
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")


def extract_model_config_dict(model_or_config: Any) -> dict[str, Any]:
    """Extract a plain JSON-serializable ``config.json`` dict from a model, config, dict, or path."""
    if model_or_config is None:
        return {}
    if isinstance(model_or_config, Mapping):
        return dict(model_or_config)
    if isinstance(model_or_config, (str, Path)):
        path = Path(model_or_config).expanduser()
        cfg_file = path / "config.json" if path.is_dir() else path
        if not cfg_file.is_file():
            raise IntegrityError(f"Model config file not found at {cfg_file}.")
        try:
            loaded = json.loads(cfg_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise IntegrityError(f"Corrupt model config at {cfg_file}: {exc}") from None
        if not isinstance(loaded, dict):
            raise IntegrityError(f"Model config at {cfg_file} must be a JSON object.")
        return loaded
    cfg_obj = getattr(model_or_config, "config", model_or_config)
    if isinstance(cfg_obj, Mapping):
        return dict(cfg_obj)
    commit_hash = getattr(cfg_obj, "_commit_hash", None)
    name_or_path = (
        getattr(cfg_obj, "_name_or_path", None)
        or getattr(cfg_obj, "name_or_path", None)
        or getattr(model_or_config, "name_or_path", None)
    )
    name_str = (
        str(name_or_path).strip()
        if isinstance(name_or_path, (str, Path)) and str(name_or_path).strip()
        else None
    )
    if hasattr(cfg_obj, "to_dict") and callable(cfg_obj.to_dict):
        try:
            d = cfg_obj.to_dict()
            if isinstance(d, Mapping):
                out_d = dict(d)
                if (
                    isinstance(commit_hash, str)
                    and commit_hash.strip()
                    and not (
                        isinstance(out_d.get("_commit_hash"), str) and out_d["_commit_hash"].strip()
                    )
                ):
                    out_d["_commit_hash"] = commit_hash.strip()
                if name_str and not (
                    isinstance(out_d.get("_name_or_path"), str) and out_d["_name_or_path"].strip()
                ):
                    out_d["_name_or_path"] = name_str
                return out_d
        except (TypeError, ValueError, AttributeError, RuntimeError) as exc:
            logger.debug("config.to_dict() fallback for %s: %s", type(cfg_obj).__name__, exc)
    extracted = {
        k: getattr(cfg_obj, k)
        for k in (
            *_CANONICAL_ARCH_KEYS,
            *_CTX_LEN_ALIASES,
            "bos_token_id",
            "eos_token_id",
            "pad_token_id",
            "_commit_hash",
            "_name_or_path",
        )
        if hasattr(cfg_obj, k)
    }
    if name_str and not (
        isinstance(extracted.get("_name_or_path"), str) and extracted["_name_or_path"].strip()
    ):
        extracted["_name_or_path"] = name_str
    text_cfg = getattr(cfg_obj, "text_config", None)
    if text_cfg is not None:
        extracted["text_config"] = extract_model_config_dict(text_cfg)
    return extracted


def _normalize_canonical_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_normalize_canonical_value(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _normalize_canonical_value(v) for k, v in sorted(value.items())}
    return str(value)


def canonical_model_arch_fields(model_or_config: Any) -> dict[str, Any]:
    """Extract canonical architecture fields so disk ``config.json`` and live configs match."""
    raw = extract_model_config_dict(model_or_config)
    text_map = raw.get("text_config") if isinstance(raw.get("text_config"), Mapping) else {}
    rope_raw = (
        raw.get("rope_parameters")
        if isinstance(raw.get("rope_parameters"), Mapping)
        else text_map.get("rope_parameters")
    )
    rope_map = rope_raw if isinstance(rope_raw, Mapping) else {}
    out: dict[str, Any] = {}
    for key in _CANONICAL_ARCH_KEYS:
        val = raw.get(key)
        if val is None and key in text_map:
            val = text_map.get(key)
        if val is None and key == "rope_theta" and "rope_theta" in rope_map:
            val = rope_map.get("rope_theta")
        if val is None and key == "max_position_embeddings":
            for alias in _CTX_LEN_ALIASES[1:]:
                cand = raw.get(alias) if raw.get(alias) is not None else text_map.get(alias)
                if cand is not None:
                    val = cand
                    break
        if val is not None:
            if key == "rope_theta" and isinstance(val, float) and val.is_integer():
                val = int(val)
            else:
                if key == "max_position_embeddings":
                    pos = positive_int(val)
                    if pos is not None:
                        val = pos
            out[key] = _normalize_canonical_value(val)

    n_heads = positive_int(out.get("num_attention_heads"))
    hidden = positive_int(out.get("hidden_size"))
    mt_norm = str(out.get("model_type") or "").strip().lower()
    is_mla = (
        any(raw.get(k) is not None or text_map.get(k) is not None for k in _MLA_CONFIG_KEYS)
        or mt_norm in _DEEPSEEK_MLA_MODEL_TYPES
        or "mla" in mt_norm
        or mt_norm.startswith("glm4_moe_lite")
    )
    if "num_key_value_heads" not in out and n_heads is not None:
        out["num_key_value_heads"] = n_heads
    if is_mla:
        out.pop("head_dim", None)
    elif (
        "head_dim" not in out
        and hidden is not None
        and n_heads is not None
        and hidden >= n_heads
        and hidden % n_heads == 0
    ):
        out["head_dim"] = hidden // n_heads
    if "tie_word_embeddings" not in out and "model_type" in out:
        out["tie_word_embeddings"] = not is_mla
    return out


def compute_tokenizer_fingerprint(tokenizer: Any) -> str:
    """Compute a deterministic SHA-256 fingerprint for a tokenizer or tokenizer config mapping."""
    if isinstance(tokenizer, Mapping):
        payload: dict[str, Any] = {
            "vocab_size": int(tokenizer.get("vocab_size") or 0),
            "eos_token_id": _normalize_canonical_value(tokenizer.get("eos_token_id")),
            "bos_token_id": _normalize_canonical_value(tokenizer.get("bos_token_id")),
        }
        if isinstance(tokenizer.get("vocab_sha256"), str) and tokenizer["vocab_sha256"].strip():
            payload["vocab_sha256"] = tokenizer["vocab_sha256"].strip()
        if (
            isinstance(tokenizer.get("chat_template_sha256"), str)
            and tokenizer["chat_template_sha256"].strip()
        ):
            payload["chat_template_sha256"] = tokenizer["chat_template_sha256"].strip()
        elif isinstance(tokenizer.get("chat_template"), str) and tokenizer["chat_template"]:
            payload["chat_template_sha256"] = hashlib.sha256(
                tokenizer["chat_template"].encode("utf-8")
            ).hexdigest()
        return sha256_json(payload)

    payload = {
        "vocab_size": int(getattr(tokenizer, "vocab_size", 0) or 0),
        "eos_token_id": _normalize_canonical_value(getattr(tokenizer, "eos_token_id", None)),
        "bos_token_id": _normalize_canonical_value(getattr(tokenizer, "bos_token_id", None)),
    }
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if callable(get_vocab):
        try:
            vocab = get_vocab()
            if isinstance(vocab, Mapping) and vocab:
                h = hashlib.sha256()
                for tok, tid in sorted(vocab.items(), key=lambda kv: (int(kv[1]), str(kv[0]))):
                    h.update(f"{int(tid)}:{tok}\n".encode("utf-8"))
                payload["vocab_sha256"] = h.hexdigest()
        except (TypeError, ValueError, AttributeError, RuntimeError) as exc:
            logger.debug("tokenizer.get_vocab() skipped during fingerprinting: %s", exc)
    chat_tpl = getattr(tokenizer, "chat_template", None)
    if isinstance(chat_tpl, str) and chat_tpl:
        payload["chat_template_sha256"] = hashlib.sha256(chat_tpl.encode("utf-8")).hexdigest()
    return sha256_json(payload)


def compute_base_model_arch_fingerprint(model_or_config: Any) -> str:
    """Compute a deterministic SHA-256 fingerprint over canonical architecture fields only."""
    return sha256_json(canonical_model_arch_fields(model_or_config))


def compute_base_model_fingerprint(
    model_or_config: Any,
    *,
    tokenizer_fingerprint: str | None = None,
    base_model_revision: str | None = None,
) -> str:
    """Compute deterministic ``base_model_fingerprint`` binding architecture, tokenizer, and revision."""
    raw = extract_model_config_dict(model_or_config)
    rev = base_model_revision
    if rev is None:
        raw_rev = raw.get("_commit_hash")
        rev = str(raw_rev) if isinstance(raw_rev, str) and raw_rev.strip() else None
    return sha256_json(
        {
            "arch": canonical_model_arch_fields(raw),
            "tokenizer_fingerprint": tokenizer_fingerprint,
            "base_model_revision": rev,
        }
    )


def _canonical_model_source_id(model_spec: str | Path | None) -> str | None:
    if model_spec is None:
        return None
    raw = str(model_spec).strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    if path.exists():
        try:
            return str((path.parent if path.name == "config.json" else path).resolve())
        except OSError:
            return str(path)
    return raw.rstrip("/")


def _is_immutable_commit_sha(revision: str | None) -> bool:
    return (
        isinstance(revision, str)
        and len(cand := revision.strip()) == 40
        and all(ch in _HEX_CHARS for ch in cand)
    )


def _extract_hub_snapshot_commit(source: str | Path | None) -> str | None:
    if source is None:
        return None
    raw = str(source).strip()
    if not raw:
        return None
    parts = Path(raw).parts
    for idx in range(len(parts) - 1):
        if parts[idx] == "snapshots" and _is_immutable_commit_sha(parts[idx + 1]):
            return parts[idx + 1].lower()
    return None


def compute_live_model_weights_digest(model: Any) -> str | None:
    """Compute a deterministic streaming SHA-256 over a live model's in-memory parameters."""
    named_params_fn = getattr(model, "named_parameters", None)
    if not callable(named_params_fn):
        return None
    params = sorted(named_params_fn(), key=lambda kv: str(kv[0]))
    if not params:
        return None
    hasher = hashlib.sha256()
    hasher.update(b"actuator-live-weights-v1\x00")
    for name, param in params:
        name_b = str(name).encode("utf-8")
        if hasattr(param, "detach") and hasattr(param, "device"):
            import torch

            if getattr(param, "is_meta", False) or getattr(param.device, "type", None) == "meta":
                raise ContractMismatch(
                    f"Cannot compute live weight digest: parameter {name!r} is on the meta device.",
                    errors=(f"meta-device parameter: {name}",),
                )
            dtype_str = str(param.dtype).removeprefix("torch.")
            shape_str = ",".join(str(int(d)) for d in param.shape)
            hasher.update(
                f"{len(name_b)}:{shape_str}:{dtype_str}:".encode("ascii") + name_b + b"\x00"
            )
            flat_u8 = param.detach().contiguous().reshape(-1).view(torch.uint8)
            total_b = int(flat_u8.numel())
            hasher.update(f"{total_b}:".encode("ascii"))
            for off in range(0, total_b, _LIVE_WEIGHT_DIGEST_CHUNK_BYTES):
                hasher.update(
                    flat_u8[off : off + _LIVE_WEIGHT_DIGEST_CHUNK_BYTES].cpu().numpy().tobytes()
                )
            hasher.update(b"\x00")
        elif hasattr(param, "dtype") and hasattr(param, "shape") and hasattr(param, "tobytes"):
            import numpy as np

            arr = np.ascontiguousarray(param)
            raw_b = arr.view(np.uint8).tobytes()
            shape_str = ",".join(str(int(d)) for d in arr.shape)
            hasher.update(
                f"{len(name_b)}:{shape_str}:{arr.dtype}:".encode("ascii") + name_b + b"\x00"
            )
            hasher.update(f"{len(raw_b)}:".encode("ascii") + raw_b + b"\x00")
        else:
            return None
    return hasher.hexdigest()


def _resolve_writer_revision_and_digest(
    model: Any, raw_cfg: Mapping[str, Any], model_id: str
) -> tuple[str | None, str | None, str | None, str | None]:
    raw_rev = getattr(getattr(model, "config", None), "_commit_hash", None)
    rev = raw_rev.strip() if isinstance(raw_rev, str) and raw_rev.strip() else None
    raw_source = raw_cfg.get("_name_or_path") or model_id
    rev = rev if rev is not None else _extract_hub_snapshot_commit(raw_source)
    source_id = _canonical_model_source_id(raw_source)
    weights_digest = (
        compute_model_weights_digest(source_id) if not _is_immutable_commit_sha(rev) else None
    )
    return rev, source_id, weights_digest, compute_live_model_weights_digest(model)


def _collect_indexed_shards(target: Path, shard_entries: dict[str, Path]) -> None:
    for idx_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        idx_path = target / idx_name
        if not (idx_path.is_file() or idx_path.is_symlink()):
            continue
        try:
            idx_doc = json.loads(idx_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ContractMismatch(
                f"Weight index manifest {idx_name!r} in {target!r} is unreadable or corrupt: {exc}",
                errors=(f"corrupt weight index manifest: {idx_name}",),
            ) from None
        wmap = idx_doc.get("weight_map") if isinstance(idx_doc, Mapping) else None
        if not isinstance(wmap, Mapping) or not wmap:
            raise ContractMismatch(
                (
                    f"Weight index manifest {idx_name!r} in {target!r} has missing or empty "
                    "weight_map."
                ),
                errors=(f"invalid weight index manifest: {idx_name}",),
            )
        declared = sorted(
            {str(v).strip() for v in wmap.values() if isinstance(v, str) and v.strip()}
        )
        if not declared:
            raise ContractMismatch(
                f"Weight index manifest {idx_name!r} in {target!r} lists 0 shard paths.",
                errors=(f"empty weight_map in {idx_name}",),
            )
        for raw_rel in declared:
            rel_path = Path(raw_rel)
            if rel_path.is_absolute() or ".." in rel_path.parts:
                raise ContractMismatch(
                    (
                        f"Weight index manifest {idx_name!r} in {target!r} contains unsafe "
                        f"shard path {raw_rel!r}."
                    ),
                    errors=(f"unsafe indexed shard path: {raw_rel}",),
                )
            if rel_path.suffix.lower() not in _WEIGHT_SHARD_SUFFIXES:
                raise ContractMismatch(
                    (
                        f"Weight index manifest {idx_name!r} in {target!r} references "
                        f"unsupported shard {raw_rel!r}."
                    ),
                    errors=(f"unsupported indexed shard suffix: {raw_rel}",),
                )
            cand = target / rel_path
            if not cand.is_file():
                raise ContractMismatch(
                    (
                        f"Indexed weight shard {raw_rel!r} declared in {idx_name!r} under "
                        f"{target!r} is missing or unreadable (refusing partial weight "
                        "digest)."
                    ),
                    errors=(f"missing indexed weight shard: {raw_rel}",),
                )
            shard_entries[rel_path.as_posix()] = cand


def compute_model_weights_digest(source: str | Path | None) -> str | None:
    """Compute a deterministic streaming SHA-256 content digest over all checkpoint weight shards."""
    if source is None:
        return None
    raw = str(source).strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    shard_entries: dict[str, Path] = {}
    if path.suffix.lower() in _WEIGHT_SHARD_SUFFIXES and (path.is_file() or path.is_symlink()):
        if not path.is_file():
            raise ContractMismatch(
                f"Weight shard {path!r} is broken or unreadable.",
                errors=(f"unreadable weight shard: {path}",),
            )
        shard_entries[path.name] = path
    else:
        target = path.parent if path.name == "config.json" else path
        if not target.is_dir():
            return None
        try:
            children = sorted(target.iterdir(), key=lambda p: p.name)
        except OSError as exc:
            raise ContractMismatch(
                f"Failed to list checkpoint directory {target!r} for weight verification: {exc}",
                errors=(f"unreadable checkpoint directory: {target}",),
            ) from None
        for child in children:
            if child.suffix.lower() not in _WEIGHT_SHARD_SUFFIXES:
                continue
            if child.is_symlink() and not child.is_file():
                raise ContractMismatch(
                    f"Weight shard symlink {child.name!r} in {target!r} is broken or unreadable.",
                    errors=(f"broken weight shard symlink: {child.name}",),
                )
            if child.is_file():
                shard_entries[child.name] = child
        _collect_indexed_shards(target, shard_entries)

    if not shard_entries:
        return None
    hasher = hashlib.sha256()
    hasher.update(b"actuator-model-weights-sha256-v1\n")
    for rel_key in sorted(shard_entries):
        sp = shard_entries[rel_key]
        try:
            rel_b = rel_key.encode("utf-8")
            hasher.update(
                f"file:{len(rel_b)}:".encode("ascii")
                + rel_b
                + f":{int(sp.stat().st_size)}\n".encode("ascii")
            )
            with sp.open("rb") as fh:
                for chunk in iter(lambda: fh.read(_WEIGHT_DIGEST_CHUNK_BYTES), b""):
                    hasher.update(chunk)
            hasher.update(b"\n")
        except OSError as exc:
            raise ContractMismatch(
                f"Failed to read weight shard {rel_key!r} for digest verification: {exc}",
                errors=(f"unreadable weight shard: {rel_key}",),
            ) from None
    return hasher.hexdigest()


_local_weights_identity_digest = compute_model_weights_digest


def _same_unpinned_model_source(bundle_model: str, target_source: str) -> bool:
    b_str = bundle_model.strip().rstrip("/")
    t_str = target_source.strip().rstrip("/")
    if not b_str or not t_str:
        return False
    if b_str == t_str:
        return True
    b_path = Path(b_str).expanduser()
    t_path = Path(t_str).expanduser()
    if b_path.exists() and t_path.exists():
        try:
            b_t = b_path.parent if b_path.name == "config.json" else b_path
            t_t = t_path.parent if t_path.name == "config.json" else t_path
            return b_t.resolve() == t_t.resolve()
        except OSError:
            return False
    if (
        "/" in b_str
        and not b_path.exists()
        and ("models--" + b_str.split("@", 1)[0].replace("/", "--")) in Path(t_str).parts
    ):
        return True
    if (
        "/" in t_str
        and not t_path.exists()
        and ("models--" + t_str.split("@", 1)[0].replace("/", "--")) in Path(b_str).parts
    ):
        return True
    return False


def _verify_unpinned_weights(
    config: Mapping[str, Any],
    model_or_config: Any,
    target_source: str | None,
    bundle_sources: Sequence[str],
    errors: list[str],
) -> None:
    if target_source is not None:
        if not bundle_sources:
            errors.append(
                (
                    "bundle is missing base_model/base_model_source_id for unpinned source "
                    "verification (fail-closed verification)"
                )
            )
        elif not any(_same_unpinned_model_source(bs, target_source) for bs in bundle_sources):
            errors.append(
                (
                    f"unpinned base_model source mismatch: model source {target_source!r} "
                    f"does not match cartridge base_model {bundle_sources[0]!r}"
                )
            )
    raw_live = config.get("base_model_live_weights_digest")
    bundle_live = str(raw_live).strip() if isinstance(raw_live, str) and raw_live.strip() else None
    live_verified = False
    if bundle_live is not None and callable(getattr(model_or_config, "named_parameters", None)):
        try:
            target_live = compute_live_model_weights_digest(model_or_config)
        except ContractMismatch as exc:
            errors.append(str(exc))
            live_verified = True
            target_live = None
        if target_live is not None:
            live_verified = True
            if target_live != bundle_live:
                errors.append(
                    f"live model weights digest mismatch for {target_source or '<live model>'!r}: "
                    f"target {target_live!r} != cartridge {bundle_live!r} "
                    "(ensure identical checkpoint and dtype, or pass an immutable 40-hex revision)"
                )
    if live_verified:
        return
    raw_w = config.get("base_model_weights_digest")
    bundle_w = str(raw_w).strip() if isinstance(raw_w, str) and raw_w.strip() else None
    target_w: str | None = None
    if target_source is not None:
        try:
            target_w = compute_model_weights_digest(target_source)
        except ContractMismatch as exc:
            errors.append(str(exc))
    if bundle_w is None:
        errors.append(
            (
                "bundle is missing required base_model_weights_digest for unpinned "
                "checkpoint verification (fail-closed verification)"
            )
        )
    if target_w is None:
        errors.append(
            (
                "target model is missing required base_model_weights_digest (no readable "
                "local weight shards or immutable Hub revision) for unpinned checkpoint "
                "verification (fail-closed verification)"
            )
        )
    if bundle_w is not None and target_w is not None and target_w != bundle_w:
        errors.append(
            (
                f"local checkpoint weights digest mismatch for {target_source!r}: target "
                f"{target_w!r} != cartridge {bundle_w!r}"
            )
        )


def _verify_model_against_config(
    config: Mapping[str, Any],
    model_or_config: Any,
    tokenizer: Any,
    *,
    is_strict_bundle: bool,
    verify_contract: bool,
    errors: list[str],
) -> None:
    raw_cfg = extract_model_config_dict(model_or_config)
    arch = canonical_model_arch_fields(raw_cfg)
    target_hidden = arch.get("hidden_size")
    if target_hidden is None and hasattr(model_or_config, "get_input_embeddings"):
        try:
            emb = model_or_config.get_input_embeddings()
            if emb is not None and hasattr(emb, "weight"):
                target_hidden = int(emb.weight.shape[-1])
        except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
            logger.debug("input embedding hidden_size probe failed: %s", exc)
    bundle_hidden = config.get("hidden_size")
    if (
        target_hidden is not None
        and bundle_hidden is not None
        and int(target_hidden) != int(bundle_hidden)
    ):
        errors.append(
            (
                f"hidden_size mismatch: model has {int(target_hidden)}, cartridge has "
                f"{int(bundle_hidden)}"
            )
        )

    bundle_fp = config.get("base_model_fingerprint")
    bundle_arch_fp = config.get("base_model_arch_fingerprint")
    bundle_tok_fp = config.get("tokenizer_fingerprint")
    bundle_rev = config.get("base_model_revision")
    if not isinstance(bundle_fp, str) or not bundle_fp.strip():
        if not is_strict_bundle:
            errors.append(
                "bundle is missing required base_model_fingerprint (fail-closed model verification)"
            )
        return

    target_arch_fp = sha256_json(arch)
    if isinstance(bundle_arch_fp, str) and bundle_arch_fp.strip():
        if target_arch_fp != bundle_arch_fp:
            errors.append(
                (
                    "base_model architecture mismatch: model arch fingerprint "
                    f"{target_arch_fp!r} does not match cartridge {bundle_arch_fp!r}"
                )
            )
    else:
        recomputed = sha256_json(
            {
                "arch": arch,
                "tokenizer_fingerprint": bundle_tok_fp,
                "base_model_revision": bundle_rev,
            }
        )
        if recomputed != bundle_fp:
            errors.append(
                (
                    "base_model_fingerprint mismatch against target config: computed "
                    f"{recomputed!r}, cartridge has {bundle_fp!r}"
                )
            )

    target_source: str | None = None
    if isinstance(model_or_config, (str, Path)):
        p = Path(model_or_config).expanduser()
        target_source = str(p.parent if p.name == "config.json" else p)
    elif isinstance(raw_cfg.get("_name_or_path"), str) and raw_cfg["_name_or_path"].strip():
        target_source = raw_cfg["_name_or_path"].strip()

    bundle_sources = [
        str(s).strip()
        for s in (config.get("base_model_source_id"), config.get("base_model"))
        if isinstance(s, str) and s.strip()
    ]
    t_rev = raw_cfg.get("_commit_hash")
    target_rev_str = (
        str(t_rev).strip()
        if isinstance(t_rev, str) and t_rev.strip()
        else _extract_hub_snapshot_commit(target_source)
    )
    bundle_rev_str = (
        str(bundle_rev).strip()
        if isinstance(bundle_rev, str) and bundle_rev.strip()
        else next(
            (s for src in bundle_sources if (s := _extract_hub_snapshot_commit(src)) is not None),
            None,
        )
    )

    if (
        target_rev_str is not None
        and bundle_rev_str is not None
        and target_rev_str != bundle_rev_str
    ):
        errors.append(
            (
                f"base_model_revision mismatch: model revision {target_rev_str!r} does not "
                f"match cartridge revision {bundle_rev_str!r}"
            )
        )
    elif (
        _is_immutable_commit_sha(target_rev_str)
        and _is_immutable_commit_sha(bundle_rev_str)
        and target_rev_str.lower() == bundle_rev_str.lower()
    ):
        pass
    elif verify_contract:
        _verify_unpinned_weights(config, model_or_config, target_source, bundle_sources, errors)

    if tokenizer is not None:
        target_tok_fp = compute_tokenizer_fingerprint(tokenizer)
        if not isinstance(bundle_tok_fp, str) or not bundle_tok_fp.strip():
            errors.append("bundle is missing tokenizer_fingerprint (fail-closed verification)")
        elif target_tok_fp != str(bundle_tok_fp):
            errors.append(
                (
                    f"tokenizer_fingerprint mismatch: tokenizer has {target_tok_fp!r}, "
                    f"cartridge has {bundle_tok_fp!r}"
                )
            )
        full_rev = (
            target_rev_str
            if (target_rev_str is not None and bundle_rev_str is not None)
            else bundle_rev_str
        )
        full_fp = sha256_json(
            {"arch": arch, "tokenizer_fingerprint": target_tok_fp, "base_model_revision": full_rev}
        )
        if full_fp != bundle_fp:
            errors.append(
                f"base_model_fingerprint mismatch: target {full_fp!r} != cartridge {bundle_fp!r}"
            )


def _verify_cartridge_contract(
    config: Mapping[str, Any],
    *,
    expected_base_model: str | None = None,
    expected_base_model_fingerprint: str | None = None,
    model_or_config: Any = None,
    tokenizer: Any = None,
    verify_contract: bool = True,
) -> None:
    """Enforce fail-closed ``ContractMismatch`` against base model / fingerprint / architecture."""
    errors: list[str] = []
    bundle_mode = str(config.get("mode") or "context").strip().lower()
    is_strict = bundle_mode == "rl_expert" or bool(config.get("composed"))
    bundle_fp = config.get("base_model_fingerprint")
    bundle_tok_fp = config.get("tokenizer_fingerprint")

    if is_strict:
        if not isinstance(bundle_fp, str) or not bundle_fp.strip():
            errors.append(
                (
                    "rl_expert/composed bundle is missing required base_model_fingerprint "
                    "(fail-closed verification)"
                )
            )
        if not isinstance(bundle_tok_fp, str) or not bundle_tok_fp.strip():
            errors.append(
                (
                    "rl_expert/composed bundle is missing required tokenizer_fingerprint "
                    "(fail-closed verification)"
                )
            )
    if expected_base_model is not None and str(config.get("base_model")) != str(
        expected_base_model
    ):
        errors.append(
            (
                f"base_model mismatch: expected {expected_base_model!r}, got "
                f"{config.get('base_model')!r}"
            )
        )
    if expected_base_model_fingerprint is not None:
        if not isinstance(bundle_fp, str) or not bundle_fp.strip():
            errors.append(
                "bundle is missing required base_model_fingerprint (fail-closed verification)"
            )
        elif bundle_fp != expected_base_model_fingerprint:
            errors.append(
                (
                    "base_model_fingerprint mismatch: expected "
                    f"{expected_base_model_fingerprint!r}, got {bundle_fp!r}"
                )
            )

    if model_or_config is not None:
        _verify_model_against_config(
            config,
            model_or_config,
            tokenizer,
            is_strict_bundle=is_strict,
            verify_contract=verify_contract,
            errors=errors,
        )
    elif tokenizer is not None:
        target_tok_fp = compute_tokenizer_fingerprint(tokenizer)
        if not isinstance(bundle_tok_fp, str) or not bundle_tok_fp.strip():
            errors.append("bundle is missing tokenizer_fingerprint (fail-closed verification)")
        elif target_tok_fp != str(bundle_tok_fp):
            errors.append(
                (
                    f"tokenizer_fingerprint mismatch: tokenizer has {target_tok_fp!r}, "
                    f"cartridge has {bundle_tok_fp!r}"
                )
            )

    if errors:
        raise ContractMismatch(
            "Cartridge compatibility contract mismatch: " + "; ".join(errors) + ".",
            errors=tuple(errors),
        )
