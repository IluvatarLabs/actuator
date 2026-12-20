"""Model-agnostic input soft-prompt prefix Cartridge specialist workflow (context & CSPD RL experts).

Explicit contract:
- Cartridge architecture: **input soft-prompt prefix cartridge** (``prefix_soft_prompt``) —
  ``K`` trainable ``float32`` master embedding vectors of shape ``(K, hidden_size)`` cast to
  the backbone embedding dtype (for example BF16) at forward time:
  - ``mode: "context"`` (default, ``K=64``, ``insert_position="prepend"``): initialized from
    the first ``K`` token embeddings of ``context_text`` and distilled via forward Top-K KL
    divergence (default ``top_k=20``) from the same frozen causal LM conditioned on the full
    ``context_text``.
  - ``mode: "rl_expert"`` (CSPD, ``arXiv:2611.27376``, ``K=256``, ``insert_position="system_start"``):
    distills an RL domain expert's responses into a composable soft prompt on the frozen base
    model using length-normalized NLL over assistant response tokens and 50% randomized
    same-domain Prefix-Robust Training so independently distilled prompts compose via direct
    concatenation ``[P_1; ...; P_N]`` without joint retraining.
- Declared supported outputs: ``cartridge.safetensors``, ``cartridge_config.json``,
  ``eval_report.json``, SHA-256 ``bundle_manifest.json``, ``hf_inputs_embeds`` serving, and
  standalone loader :func:`load_cartridge_prefix` (aliased as ``actuator.load_cartridge``).
- Unsupported serving/export targets (refused upfront): ``gguf``, ``lora-gguf``, ``ollama``,
  ``mlx``, and ``vllm``.

Zero top-level PyTorch imports: validation, fingerprinting, data normalization, bundle
verification, and Ship-Gate evaluation run purely in the Python standard library.
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import logging
import math
import os
import random
import time
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.adapters.specialist.policy import (
    BUNDLE_MANIFEST_FILENAME,
    BUNDLE_MANIFEST_SCHEMA,
    ContractMismatch,
    IntegrityError,
    group_split_indices,
    normalize_prompt_key,
    sha256_file,
    sha256_json,
)
from actuator.errors import ActuatorRefusal
from actuator.eval.stats import ALPHA, mcnemar_exact

logger = logging.getLogger(__name__)

__all__ = [
    "CARTRIDGE_ARTIFACT_KIND",
    "CARTRIDGE_INSERT_POSITIONS",
    "CARTRIDGE_KIND",
    "CARTRIDGE_MODES",
    "CARTRIDGE_SUPPORTED_EXPORT_FORMATS",
    "CARTRIDGE_SUPPORTED_OUTPUTS",
    "CARTRIDGE_UNSUPPORTED_TARGETS",
    "DEFAULT_CARTRIDGE_MODEL",
    "DEFAULT_RL_EXPERT_PREFIX_TOKENS",
    "CartridgePrefix",
    "canonical_model_arch_fields",
    "compute_base_model_arch_fingerprint",
    "compute_base_model_fingerprint",
    "compute_model_weights_digest",
    "compute_tokenizer_fingerprint",
    "detect_system_header_token_ids",
    "evaluate_cartridge_ship_gate",
    "extract_model_config_dict",
    "load_cartridge_prefix",
    "normalize_cartridge_rows",
    "resolve_effective_cartridge_steps",
    "run_cartridge_recipe",
    "top_k_kl_from_logits",
    "unsupported_cartridge_export_targets",
    "verify_cartridge_bundle",
    "write_cartridge_bundle_manifest",
]

DEFAULT_CARTRIDGE_MODEL = "Qwen/Qwen3-0.6B"
CARTRIDGE_ARTIFACT_KIND = "cartridge_bundle"
CARTRIDGE_KIND = "prefix_soft_prompt"
CARTRIDGE_MODES: tuple[str, ...] = ("context", "rl_expert")
CARTRIDGE_INSERT_POSITIONS: tuple[str, ...] = ("prepend", "system_start")
CARTRIDGE_SUPPORTED_EXPORT_FORMATS: frozenset[str] = frozenset(
    {"bundle", "cartridge_bundle", "cartridge-bundle", "passthrough"}
)
CARTRIDGE_SUPPORTED_OUTPUTS: tuple[str, ...] = (
    "cartridge.safetensors",
    "cartridge_config.json",
    "eval_report.json",
    "bundle_manifest.json",
    "load_cartridge_prefix",
    "hf_inputs_embeds",
)
CARTRIDGE_UNSUPPORTED_TARGETS: tuple[str, ...] = (
    "gguf",
    "lora-gguf",
    "ollama",
    "mlx",
    "vllm",
    "torchao",
    "merged",
    "adapter",
)


def unsupported_cartridge_export_targets(
    *formats: Any,
    ollama: bool = False,
) -> list[str]:
    """Return every unsupported export/serving format declared across ``formats``.

    Uses the canonical allowlist :data:`CARTRIDGE_SUPPORTED_EXPORT_FORMATS` so every
    unsupported target (``gguf``, ``lora-gguf``, ``ollama``, ``mlx``, ``vllm``,
    ``torchao``, ``merged``, ``adapter``, or any unknown format) is refused consistently
    across schema, compatibility, and pipeline execution without nested fields masking
    explicit overrides.
    """
    bad: list[str] = []
    if ollama:
        bad.append("ollama")
    for raw in formats:
        if raw is None:
            continue
        val = str(raw).strip().lower()
        if not val:
            continue
        if val not in CARTRIDGE_SUPPORTED_EXPORT_FORMATS and val not in bad:
            bad.append(val)
    return bad
CARTRIDGE_WEIGHTS_FILENAME = "cartridge.safetensors"
CARTRIDGE_CONFIG_FILENAME = "cartridge_config.json"
CARTRIDGE_EVAL_FILENAME = "eval_report.json"

DEFAULT_NUM_PREFIX_TOKENS = 64
DEFAULT_RL_EXPERT_PREFIX_TOKENS = 256
DEFAULT_TOP_K = 20
DEFAULT_TEMPERATURE = 1.0
DEFAULT_LR = 1e-2
DEFAULT_RL_EXPERT_LR = 2e-2
DEFAULT_STEPS = 100
DEFAULT_RL_EXPERT_STEPS = 200
DEFAULT_MAX_SEQ_LEN = 1024
DEFAULT_RL_EXPERT_MAX_SEQ_LEN = 2048
DEFAULT_PREFIX_ROBUST_PROB = 0.5
DEFAULT_PREFIX_ROBUST_MAX_TOKENS = 256
DEFAULT_REPORT_FRACTION = 0.15
DEFAULT_MIN_EVAL_ITEMS = 6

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


# ---------------------------------------------------------------------------
# Deterministic Base-Model & Tokenizer Fingerprinting (zero torch)
# ---------------------------------------------------------------------------


_CTX_LEN_ALIASES: tuple[str, ...] = (
    "max_position_embeddings",
    "n_positions",
    "seq_length",
    "max_seq_len",
)


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
        return None
    ival = int(value)
    return ival if ival > 0 else None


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
    # Read _commit_hash and _name_or_path BEFORE to_dict() because transformers.PretrainedConfig.to_dict()
    # strips private provenance attributes like _commit_hash.
    commit_hash = getattr(cfg_obj, "_commit_hash", None)
    name_or_path = (
        getattr(cfg_obj, "_name_or_path", None)
        or getattr(cfg_obj, "name_or_path", None)
        or getattr(model_or_config, "name_or_path", None)
    )
    name_or_path_str = (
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
                    and not (isinstance(out_d.get("_commit_hash"), str) and out_d["_commit_hash"].strip())
                ):
                    out_d["_commit_hash"] = commit_hash.strip()
                if name_or_path_str and not (
                    isinstance(out_d.get("_name_or_path"), str) and out_d["_name_or_path"].strip()
                ):
                    out_d["_name_or_path"] = name_or_path_str
                return out_d
        except Exception:  # noqa: BLE001
            pass
    extracted: dict[str, Any] = {}
    for key in (
        *_CANONICAL_ARCH_KEYS,
        *_CTX_LEN_ALIASES,
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
        "_commit_hash",
        "_name_or_path",
    ):
        if hasattr(cfg_obj, key):
            extracted[key] = getattr(cfg_obj, key)
    if name_or_path_str and not (
        isinstance(extracted.get("_name_or_path"), str) and extracted["_name_or_path"].strip()
    ):
        extracted["_name_or_path"] = name_or_path_str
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
    """Extract canonical architecture fields from a HF ``config.json`` or model object.

    Canonicalizes equivalent implicit and explicit HF defaults (``head_dim``,
    ``num_key_value_heads``, ``tie_word_embeddings``, ``rope_parameters.rope_theta``, and
    context-length aliases ``max_position_embeddings`` / ``n_positions`` / ``seq_length`` /
    ``max_seq_len`` / nested ``text_config``) so on-disk ``config.json`` and live
    ``PretrainedConfig`` instances produce identical fingerprints.
    """
    raw = extract_model_config_dict(model_or_config)
    text_cfg = raw.get("text_config")
    text_map = text_cfg if isinstance(text_cfg, Mapping) else {}
    rope_params = raw.get("rope_parameters")
    if not isinstance(rope_params, Mapping):
        rope_params = text_map.get("rope_parameters")
    rope_map = rope_params if isinstance(rope_params, Mapping) else {}
    out: dict[str, Any] = {}
    for key in _CANONICAL_ARCH_KEYS:
        val = raw.get(key)
        if val is None and key in text_map:
            val = text_map.get(key)
        if val is None and key == "rope_theta" and "rope_theta" in rope_map:
            val = rope_map.get("rope_theta")
        if val is None and key == "max_position_embeddings":
            for alias in _CTX_LEN_ALIASES[1:]:
                cand = raw.get(alias)
                if cand is None and alias in text_map:
                    cand = text_map.get(alias)
                if cand is not None:
                    val = cand
                    break
        if val is not None:
            if key == "rope_theta" and isinstance(val, float) and val.is_integer():
                val = int(val)
            elif key == "max_position_embeddings":
                pos_ctx = _positive_int(val)
                if pos_ctx is not None:
                    val = pos_ctx
            out[key] = _normalize_canonical_value(val)

    # Canonicalize standard HF implicit defaults so disk config.json and live PretrainedConfig match.
    # For Multi-Head Latent Attention (MLA) architectures (where different HF model classes
    # synthesize different derived head_dim values such as qk_rope_head_dim vs qk_nope+qk_rope),
    # omit synthesized `head_dim` altogether from the canonical arch dict: the explicit primitive MLA
    # keys (`qk_rope_head_dim`, `qk_nope_head_dim`, `v_head_dim`, `kv_lora_rank`) completely and
    # uniquely specify attention geometry across disk config.json and live PretrainedConfig.
    n_heads = _positive_int(out.get("num_attention_heads"))
    hidden = _positive_int(out.get("hidden_size"))
    model_type_norm = str(out.get("model_type") or "").strip().lower()
    has_mla_keys = any(
        raw.get(k) is not None or text_map.get(k) is not None for k in _MLA_CONFIG_KEYS
    )
    is_mla = (
        has_mla_keys
        or model_type_norm in _DEEPSEEK_MLA_MODEL_TYPES
        or "mla" in model_type_norm
        or model_type_norm.startswith("glm4_moe_lite")
    )
    if "num_key_value_heads" not in out and n_heads is not None:
        out["num_key_value_heads"] = n_heads
    if is_mla:
        out.pop("head_dim", None)
    elif "head_dim" not in out:
        if (
            hidden is not None
            and n_heads is not None
            and hidden >= n_heads
            and hidden % n_heads == 0
        ):
            out["head_dim"] = hidden // n_heads
    if "tie_word_embeddings" not in out and "model_type" in out:
        out["tie_word_embeddings"] = False if is_mla else True
    return out


def compute_tokenizer_fingerprint(tokenizer: Any) -> str:
    """Compute a deterministic SHA-256 fingerprint for a tokenizer or tokenizer config mapping."""
    payload: dict[str, Any]
    if isinstance(tokenizer, Mapping):
        payload = {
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
    else:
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
            except Exception:  # noqa: BLE001
                pass
        chat_tpl = getattr(tokenizer, "chat_template", None)
        if isinstance(chat_tpl, str) and chat_tpl:
            payload["chat_template_sha256"] = hashlib.sha256(
                chat_tpl.encode("utf-8")
            ).hexdigest()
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
    """Compute deterministic ``base_model_fingerprint`` binding architecture, tokenizer, and revision.

    Hashes canonical ``config.json`` architecture fields + ``tokenizer_fingerprint`` + pinned
    ``base_model_revision`` so mismatched backbones, tokenizers, or revisions fail closed.
    """
    raw = extract_model_config_dict(model_or_config)
    arch = canonical_model_arch_fields(raw)
    rev = base_model_revision
    if rev is None:
        raw_rev = raw.get("_commit_hash")
        rev = str(raw_rev) if isinstance(raw_rev, str) and raw_rev.strip() else None
    return sha256_json(
        {
            "arch": arch,
            "tokenizer_fingerprint": tokenizer_fingerprint,
            "base_model_revision": rev,
        }
    )


def detect_system_header_token_ids(tokenizer: Any) -> list[int] | None:
    """Model-agnostically detect chat-template tokens preceding system message content.

    Probes ``tokenizer.apply_chat_template`` with a unique sentinel system message and returns
    the exact token prefix leading up to the system content (preserving ``<bos>`` if emitted).
    Returns ``None`` if the tokenizer has no chat template or does not emit a system header.
    """
    if tokenizer is None or not hasattr(tokenizer, "apply_chat_template"):
        return None
    if not getattr(tokenizer, "chat_template", None):
        return None
    sentinel = "ACTUATOR_SYSTEM_START_SENTINEL_7F3A9C"
    try:
        rendered = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": sentinel},
                {"role": "user", "content": "x"},
            ],
            tokenize=False,
            add_generation_prompt=False,
        )
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(rendered, str):
        return None
    pos = rendered.find(sentinel)
    if pos <= 0:
        return None
    prefix_text = rendered[:pos]
    try:
        header_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
    except Exception:  # noqa: BLE001
        return None
    if not header_ids:
        return None
    return [int(t) for t in header_ids]


def _find_insert_index(
    row_ids: Sequence[int],
    row_mask: Sequence[int] | None,
    *,
    insert_position: str,
    system_header_token_ids: Sequence[int] | None = None,
    bos_token_id: int | None = None,
) -> int:
    """Compute the exact token index where soft-prompt embeddings are inserted for one sequence.

    Handles unpadded, right-padded, and left-padded sequences without creating attention-mask holes:
    - ``"prepend"``: inserts at ``content_start`` (index ``0`` when unpadded/right-padded, or
      first active token after left-padding).
    - ``"system_start"``: preserves ``<bos>`` and inserts immediately at the start of the system
      message when ``system_header_token_ids`` matches at ``content_start``; otherwise falls back
      cleanly immediately after ``<bos>`` (if present), else at ``content_start``.
    """
    seq_len = len(row_ids)
    content_start = 0
    if row_mask is not None:
        while content_start < seq_len and int(row_mask[content_start]) == 0:
            content_start += 1
        if content_start >= seq_len:
            content_start = 0

    if insert_position != "system_start":
        return content_start

    if system_header_token_ids:
        hdr = [int(t) for t in system_header_token_ids]
        hdr_len = len(hdr)
        if content_start + hdr_len <= seq_len and [
            int(t) for t in row_ids[content_start : content_start + hdr_len]
        ] == hdr:
            return content_start + hdr_len
        # Some callers strip leading <bos> before calling or add it externally; also check header without leading bos.
        if (
            bos_token_id is not None
            and hdr_len > 1
            and hdr[0] == int(bos_token_id)
            and content_start + (hdr_len - 1) <= seq_len
            and [int(t) for t in row_ids[content_start : content_start + hdr_len - 1]] == hdr[1:]
        ):
            return content_start + hdr_len - 1

    if (
        bos_token_id is not None
        and content_start < seq_len
        and int(row_ids[content_start]) == int(bos_token_id)
    ):
        return content_start + 1

    return content_start


# ---------------------------------------------------------------------------
# Pure-Python helpers, Top-K KL reference math & Ship-Gate (zero torch)
# ---------------------------------------------------------------------------


def _safe_bundle_path(bundle_dir: Path, rel_name: Any) -> Path:
    if (
        not isinstance(rel_name, str)
        or not rel_name
        or rel_name.startswith("/")
        or "\\" in rel_name
        or "\x00" in rel_name
        or Path(rel_name).is_absolute()
        or ":" in rel_name.split("/")[0]
        or any(seg in ("", ".", "..") for seg in rel_name.split("/"))
    ):
        raise IntegrityError(f"Unsafe file path {rel_name!r} in cartridge bundle manifest.")
    root = bundle_dir.resolve()
    cur = root
    for seg in rel_name.split("/"):
        cur = cur / seg
        if cur.is_symlink():
            raise IntegrityError(f"Refusing symlink {rel_name!r} in cartridge bundle.")
    resolved = cur.resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        raise IntegrityError(
            f"Bundle file {rel_name!r} resolves outside cartridge bundle directory {root}."
        ) from None
    return resolved


def write_cartridge_bundle_manifest(
    bundle_dir: Path,
    *,
    config_filename: str = CARTRIDGE_CONFIG_FILENAME,
    weights_filename: str = CARTRIDGE_WEIGHTS_FILENAME,
    eval_report_filename: str | None = CARTRIDGE_EVAL_FILENAME,
    split_manifest_sha256: str,
    base_model: str,
    base_model_revision: str | None = None,
    tokenizer_fingerprint: str | None = None,
    base_model_fingerprint: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> tuple[Path, str]:
    """Write SHA-256 ``bundle_manifest.json`` binding all cartridge artifacts."""
    bundle_dir = Path(bundle_dir)
    declared = [config_filename, weights_filename]
    if eval_report_filename is not None:
        declared.append(eval_report_filename)

    files_sha: dict[str, str] = {}
    for name in sorted(set(declared)):
        target = _safe_bundle_path(bundle_dir, name)
        if not target.is_file():
            raise IntegrityError(
                f"Cannot write cartridge bundle manifest: missing {name!r} in {bundle_dir}."
            )
        files_sha[name] = sha256_file(target)

    manifest: dict[str, Any] = {
        "schema": BUNDLE_MANIFEST_SCHEMA,
        "kind": "cartridge",
        "cartridge_kind": CARTRIDGE_KIND,
        "config_file": config_filename,
        "head_file": weights_filename,
        "weights_file": weights_filename,
        "eval_report_file": eval_report_filename,
        "files": files_sha,
        "split_manifest_sha256": str(split_manifest_sha256),
        "base_model": str(base_model),
        "base_model_revision": base_model_revision,
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "base_model_fingerprint": base_model_fingerprint,
        "supported_outputs": list(CARTRIDGE_SUPPORTED_OUTPUTS),
    }
    if extra:
        for k, v in extra.items():
            manifest.setdefault(str(k), v)

    manifest_path = bundle_dir / BUNDLE_MANIFEST_FILENAME
    encoded = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    tmp = manifest_path.with_name(f".{BUNDLE_MANIFEST_FILENAME}.{os.getpid()}.tmp")
    tmp.write_bytes(encoded)
    os.replace(tmp, manifest_path)
    return manifest_path, hashlib.sha256(encoded).hexdigest()


def verify_cartridge_bundle(
    bundle_dir: str | Path,
    *,
    include_bytes: bool = False,
) -> dict[str, Any]:
    """Verify ``bundle_manifest.json`` and every cartridge file SHA-256 digest before loading."""
    root = Path(bundle_dir)
    manifest_path = root / BUNDLE_MANIFEST_FILENAME
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise IntegrityError(
            f"Cartridge bundle at {root} is missing {BUNDLE_MANIFEST_FILENAME}."
        )
    try:
        manifest_path.resolve().relative_to(root.resolve())
    except ValueError:
        raise IntegrityError(
            f"{BUNDLE_MANIFEST_FILENAME} resolves outside cartridge bundle directory {root}."
        ) from None

    try:
        raw_bytes = manifest_path.read_bytes()
        manifest = json.loads(raw_bytes.decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise IntegrityError(f"Corrupt {BUNDLE_MANIFEST_FILENAME} in {root}: {exc}") from None

    if not isinstance(manifest, dict):
        raise IntegrityError(f"{BUNDLE_MANIFEST_FILENAME} in {root} must be a JSON object.")
    if manifest.get("schema") != BUNDLE_MANIFEST_SCHEMA:
        raise IntegrityError(
            f"Unsupported bundle manifest schema {manifest.get('schema')!r}; "
            f"expected {BUNDLE_MANIFEST_SCHEMA!r}."
        )
    kind = manifest.get("kind")
    if kind != "cartridge":
        raise ContractMismatch(
            f"Expected a 'cartridge' specialist bundle at {root}, found {kind!r}.",
            errors=(f"bundle kind mismatch: expected 'cartridge', got {kind!r}",),
        )

    files_map = manifest.get("files")
    if not isinstance(files_map, Mapping) or not files_map:
        raise IntegrityError(
            f"{BUNDLE_MANIFEST_FILENAME} in {root} has no declared 'files' digests."
        )

    for key in ("config_file", "head_file"):
        fname = manifest.get(key)
        if not isinstance(fname, str) or not fname or fname not in files_map:
            raise IntegrityError(
                f"{BUNDLE_MANIFEST_FILENAME} in {root} is missing required entry {key!r}."
            )
        _safe_bundle_path(root, fname)

    verified_files: dict[str, bytes] = {}
    for rel_name, expected_sha in files_map.items():
        if (
            not isinstance(expected_sha, str)
            or len(expected_sha) != 64
            or any(ch not in "0123456789abcdef" for ch in expected_sha.lower())
        ):
            raise IntegrityError(
                f"Invalid SHA-256 digest for {rel_name!r} in {manifest_path}."
            )
        target = _safe_bundle_path(root, rel_name)
        if not target.is_file():
            raise IntegrityError(
                f"Cartridge bundle at {root} is missing declared file {rel_name!r}."
            )
        if include_bytes:
            file_bytes = target.read_bytes()
            actual_sha = hashlib.sha256(file_bytes).hexdigest()
            verified_files[str(rel_name)] = file_bytes
        else:
            actual_sha = sha256_file(target)
        if actual_sha != expected_sha.lower():
            raise IntegrityError(
                f"SHA-256 mismatch for {rel_name!r} in {root}: expected {expected_sha}, got {actual_sha}.",
                facts={"file": str(rel_name), "expected": expected_sha, "actual": actual_sha},
            )

    manifest["manifest_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    if include_bytes:
        manifest["verified_files"] = verified_files
    return manifest


def top_k_kl_from_logits(
    teacher_logits: Sequence[float],
    student_logits: Sequence[float],
    *,
    top_k: int = DEFAULT_TOP_K,
    temperature: float = DEFAULT_TEMPERATURE,
) -> float:
    """Pure-Python reference forward Top-K KL(p_teacher || p_student) renormalized over teacher top-k."""
    if len(teacher_logits) != len(student_logits) or not teacher_logits:
        raise ValueError("teacher_logits and student_logits must be non-empty sequences of equal length.")
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be positive finite, got {temperature!r}")
    k = max(1, min(int(top_k), len(teacher_logits)))

    scaled_t = [float(v) / float(temperature) for v in teacher_logits]
    scaled_s = [float(v) / float(temperature) for v in student_logits]

    top_indices = sorted(range(len(scaled_t)), key=lambda i: scaled_t[i], reverse=True)[:k]
    t_vals = [scaled_t[i] for i in top_indices]
    s_vals = [scaled_s[i] for i in top_indices]

    t_max = max(t_vals)
    t_exp = [math.exp(v - t_max) for v in t_vals]
    t_sum = sum(t_exp)
    t_probs = [e / t_sum for e in t_exp]
    t_log_probs = [math.log(max(p, 1e-30)) for p in t_probs]

    s_max = max(s_vals)
    s_lse = s_max + math.log(sum(math.exp(v - s_max) for v in s_vals))
    s_log_probs = [v - s_lse for v in s_vals]

    kl = sum(p * (lp - lq) for p, lp, lq in zip(t_probs, t_log_probs, s_log_probs, strict=True))
    return max(0.0, float(kl))


def normalize_cartridge_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    allow_missing_target: bool = False,
) -> list[dict[str, Any]]:
    """Normalize prompt/completion, multi-turn chat messages, or text rows for cartridge distillation.

    Preserves ordered multi-turn ``prompt_messages`` history (including prior user/assistant turns)
    through both ``messages`` normalization and cached ``prompt_messages`` + ``completion`` reloads.
    """
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            continue
        prompt = ""
        target = ""
        system_msg: str | None = None
        prompt_messages: list[dict[str, str]] | None = None
        if isinstance(row.get("messages"), list):
            cleaned_turns: list[dict[str, str]] = []
            for turn in row["messages"]:
                if not isinstance(turn, Mapping):
                    continue
                role = str(turn.get("role") or "user").strip().lower()
                content = str(turn.get("content") or "").strip()
                if not content:
                    continue
                cleaned_turns.append({"role": role, "content": content})
            if cleaned_turns:
                if cleaned_turns[-1]["role"] == "assistant":
                    p_msgs = cleaned_turns[:-1]
                    target = cleaned_turns[-1]["content"]
                elif allow_missing_target:
                    p_msgs = cleaned_turns
                    target = ""
                else:
                    last_asst = -1
                    for ti in range(len(cleaned_turns) - 1, -1, -1):
                        if cleaned_turns[ti]["role"] == "assistant":
                            last_asst = ti
                            break
                    if last_asst >= 0:
                        p_msgs = cleaned_turns[:last_asst]
                        target = cleaned_turns[last_asst]["content"]
                    else:
                        p_msgs = cleaned_turns
                        target = ""
                if p_msgs:
                    prompt_messages = p_msgs
                    for m in p_msgs:
                        if m["role"] == "system" and system_msg is None:
                            system_msg = m["content"]
                    prompt = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in p_msgs)
        elif (
            "prompt" in row
            or "question" in row
            or isinstance(row.get("prompt_messages"), list)
        ):
            prompt = str(row.get("prompt") or row.get("question") or "").strip()
            if isinstance(row.get("system"), str) and row["system"].strip():
                system_msg = row["system"].strip()
            if isinstance(row.get("prompt_messages"), list):
                p_msgs = []
                for turn in row["prompt_messages"]:
                    if not isinstance(turn, Mapping):
                        continue
                    role = str(turn.get("role") or "user").strip().lower()
                    content = str(turn.get("content") or "").strip()
                    if not content:
                        continue
                    if role == "system" and system_msg is None:
                        system_msg = content
                    p_msgs.append({"role": role, "content": content})
                if p_msgs:
                    prompt_messages = p_msgs
                    if not prompt:
                        prompt = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in p_msgs)
            for key in ("completion", "response", "answer", "target", "output"):
                if row.get(key) is not None:
                    target = str(row.get(key)).strip()
                    break
        elif "text" in row:
            text = str(row.get("text") or "").strip()
            if text:
                prompt = ""
                target = text

        if not target and not (allow_missing_target and (prompt or prompt_messages)):
            continue
        split_key = str(
            row.get("group_id")
            or row.get("split_key")
            or normalize_prompt_key(prompt or target)
        )
        entry: dict[str, Any] = {
            "index": idx,
            "prompt": prompt,
            "target": target,
            "split_key": split_key,
        }
        if system_msg is not None:
            entry["system"] = system_msg
        if prompt_messages is not None:
            entry["prompt_messages"] = prompt_messages
        out.append(entry)
    if not out:
        raise ActuatorRefusal(
            "Cartridge dataset contains 0 usable rows (expected prompt+completion, messages, or text)."
        )
    return out


def _aggregate_paired_outcomes_by_group(
    base_vals: Sequence[float],
    cart_vals: Sequence[float],
    group_keys: Sequence[str],
) -> tuple[list[float], list[float], list[str]]:
    """Aggregate paired base/cartridge scores by independent ``split_key`` (mean per prompt group)."""
    if not (len(base_vals) == len(cart_vals) == len(group_keys)):
        raise ValueError("base_vals, cart_vals, and group_keys must have equal length.")
    grouped: dict[str, tuple[list[float], list[float]]] = {}
    for b_v, c_v, g_key in zip(base_vals, cart_vals, group_keys, strict=True):
        key = str(g_key)
        if key not in grouped:
            grouped[key] = ([], [])
        grouped[key][0].append(float(b_v))
        grouped[key][1].append(float(c_v))
    agg_base: list[float] = []
    agg_cart: list[float] = []
    keys_out: list[str] = []
    for key, (bs, cs) in grouped.items():
        if any(not math.isfinite(x) for x in bs) or any(not math.isfinite(x) for x in cs):
            agg_base.append(float("nan"))
            agg_cart.append(float("nan"))
        else:
            agg_base.append(sum(bs) / len(bs))
            agg_cart.append(sum(cs) / len(cs))
        keys_out.append(key)
    return agg_base, agg_cart, keys_out


def evaluate_cartridge_ship_gate(
    base_kls: Sequence[float],
    cartridge_kls: Sequence[float],
    *,
    group_keys: Sequence[str] | None = None,
    min_eval_items: int = DEFAULT_MIN_EVAL_ITEMS,
    min_kl_reduction: float = 0.0,
    alpha: float = ALPHA,
    strict_gate: bool = False,
) -> dict[str, Any]:
    """Emit an honest Ship-Gate verdict comparing ``base_kl`` vs ``cartridge_kl`` on held-out rows.

    When ``group_keys`` is supplied, outcomes are aggregated to one mean pair per independent
    prompt ``split_key`` before applying the ``min_eval_items`` threshold and exact one-sided
    sign-test so repeated completions from a single prompt cannot inflate statistical power.
    """
    if len(base_kls) != len(cartridge_kls):
        raise ValueError("base_kls and cartridge_kls must have the same length.")
    raw_n = len(base_kls)
    if group_keys is not None and raw_n > 0:
        eff_base, eff_cart, _ = _aggregate_paired_outcomes_by_group(
            base_kls, cartridge_kls, group_keys
        )
    else:
        eff_base = [float(v) for v in base_kls]
        eff_cart = [float(v) for v in cartridge_kls]
    n = len(eff_base)
    if n == 0:
        return {
            "status": "indeterminate",
            "verdict": "inconclusive",
            "certified": False,
            "blocks_export": bool(strict_gate),
            "n_items": 0,
            "n_raw_items": 0,
            "base_kl": None,
            "cartridge_kl": None,
            "kl_reduction": None,
            "kl_reduction_pct": None,
            "improved_count": 0,
            "regressed_count": 0,
            "p_value": None,
            "reason": "No held-out items were evaluated; cartridge Ship-Gate is inconclusive.",
        }

    base_vals = [float(v) for v in eff_base]
    cart_vals = [float(v) for v in eff_cart]
    if any((not math.isfinite(a)) or (not math.isfinite(b)) for a, b in zip(base_vals, cart_vals, strict=True)):
        return {
            "status": "blocked" if strict_gate else "regressed",
            "verdict": "regressed",
            "certified": False,
            "blocks_export": bool(strict_gate),
            "n_items": n,
            "n_raw_items": raw_n,
            "base_kl": None,
            "cartridge_kl": None,
            "kl_reduction": None,
            "kl_reduction_pct": None,
            "improved_count": 0,
            "regressed_count": n,
            "p_value": None,
            "reason": "Non-finite KL divergence detected on held-out evaluation.",
        }

    mean_base = sum(base_vals) / n
    mean_cart = sum(cart_vals) / n
    reduction = mean_base - mean_cart
    reduction_pct = (reduction / mean_base * 100.0) if mean_base > 1e-12 else 0.0
    improved = sum(1 for b, c in zip(base_vals, cart_vals, strict=True) if c < b - 1e-12)
    regressed = sum(1 for b, c in zip(base_vals, cart_vals, strict=True) if c > b + 1e-12)
    ties = n - improved - regressed
    # Exact one-sided sign-test p-value in the improvement direction: P(X >= improved | Bin(d, 0.5)).
    p_value = float(mcnemar_exact(gains=regressed, losses=improved)[0])

    summary_base = {
        "n_items": n,
        "n_raw_items": raw_n,
        "base_kl": round(mean_base, 6),
        "cartridge_kl": round(mean_cart, 6),
        "kl_reduction": round(reduction, 6),
        "kl_reduction_pct": round(reduction_pct, 2),
        "improved_count": improved,
        "regressed_count": regressed,
        "ties_count": ties,
        "p_value": round(p_value, 6),
    }

    if n < min_eval_items:
        return {
            **summary_base,
            "status": "indeterminate",
            "verdict": "inconclusive",
            "certified": False,
            "blocks_export": bool(strict_gate),
            "reason": (
                f"Only {n} held-out item(s) evaluated (< {min_eval_items} minimum); "
                f"base_kl={mean_base:.4f}, cartridge_kl={mean_cart:.4f}. Marked inconclusive."
            ),
        }

    if reduction <= min_kl_reduction + 1e-12 or improved <= regressed:
        verdict = "regressed" if reduction < -1e-12 else "inconclusive"
        return {
            **summary_base,
            "status": "blocked" if strict_gate else ("regressed" if verdict == "regressed" else "indeterminate"),
            "verdict": verdict,
            "certified": False,
            "blocks_export": bool(strict_gate),
            "reason": (
                f"Prefix cartridge did not reduce held-out Top-K KL enough: "
                f"base_kl={mean_base:.4f} -> cartridge_kl={mean_cart:.4f} "
                f"(reduction={reduction:.4f}, improved {improved}/{n}, p={p_value:.4g})."
            ),
        }

    if not (p_value < alpha):
        return {
            **summary_base,
            "status": "indeterminate",
            "verdict": "inconclusive",
            "certified": False,
            "blocks_export": bool(strict_gate),
            "reason": (
                f"Prefix cartridge KL reduction ({mean_base:.4f} -> {mean_cart:.4f}, "
                f"improved {improved}/{n}) is not statistically significant "
                f"(one-sided sign-test p={p_value:.4g} >= alpha={alpha}). Marked inconclusive."
            ),
        }

    return {
        **summary_base,
        "status": "certified",
        "verdict": "improved",
        "certified": True,
        "blocks_export": False,
        "reason": (
            f"Prefix cartridge reduced held-out Top-K KL from {mean_base:.4f} to {mean_cart:.4f} "
            f"(reduction={reduction:.4f}, {reduction_pct:.1f}%, improved {improved}/{n}, p={p_value:.4g})."
        ),
    }


def _align_teacher_and_base_logits(
    teacher_logits: Any,
    base_logits: Any,
    *,
    has_prompt: bool,
) -> tuple[Any, Any]:
    """Align teacher and prompt-less baseline logits to the exact same predicted target tokens.

    When ``has_prompt`` is False and no soft prefix is prepended, ``base_logits[i]`` predicts
    target token ``a[i + 1]`` (with ``base_logits[-1]`` predicting past the sequence), whereas
    ``teacher_logits[i]`` predicts ``a[i]``. Slicing ``teacher_logits[1:]`` against
    ``base_logits[:-1]`` aligns both sides on ``a[1:]`` without a 1-token shift.
    """
    t_len = int(len(teacher_logits))
    b_len = int(len(base_logits))
    if not has_prompt and t_len >= 2 and b_len >= 2:
        t_aligned = teacher_logits[1:]
        b_aligned = base_logits[:-1]
        n_cmp = min(int(len(t_aligned)), int(len(b_aligned)))
        return t_aligned[-n_cmp:], b_aligned[-n_cmp:]
    n_cmp = min(t_len, b_len)
    return teacher_logits[-n_cmp:], base_logits[-n_cmp:]


def _check_context_budget(
    context_token_count: int,
    max_seq_len: int,
    row_qa_lengths: Sequence[int],
    *,
    strict_context: bool = False,
) -> dict[str, Any]:
    """Compute exact teacher context token usage and warn or refuse on truncation."""
    if row_qa_lengths:
        caps = [max(1, int(max_seq_len) - int(qa_len)) for qa_len in row_qa_lengths]
        min_used = min(min(int(context_token_count), cap) for cap in caps)
        max_used = max(min(int(context_token_count), cap) for cap in caps)
    else:
        min_used = min(int(context_token_count), max(1, int(max_seq_len)))
        max_used = min_used
    truncated = int(context_token_count) > min_used or int(context_token_count) > int(max_seq_len)
    warning_msg: str | None = None
    if truncated:
        warning_msg = (
            f"Cartridge context_text has {context_token_count} tokens, exceeding the available "
            f"teacher sequence window (used {min_used}..{max_used} tokens at max_seq_len={max_seq_len}); "
            "context was truncated."
        )
        if strict_context:
            raise ActuatorRefusal(
                f"{warning_msg} Increase transform.cartridge.max_seq_len or set strict_context: false.",
                code="refused",
                facts={
                    "context_token_count": int(context_token_count),
                    "context_tokens_used": int(min_used),
                    "max_seq_len": int(max_seq_len),
                },
            )
        logger.warning("%s", warning_msg)
    return {
        "context_token_count": int(context_token_count),
        "context_tokens_used": int(min_used),
        "context_tokens_used_max": int(max_used),
        "context_truncated": bool(truncated),
        "context_truncation_warning": warning_msg,
    }


# ---------------------------------------------------------------------------
# Standalone Prefix Cartridge Loader (zero top-level torch)
# ---------------------------------------------------------------------------


def _canonical_model_source_id(model_spec: str | Path | None) -> str | None:
    """Normalize a model repo id or local checkpoint path into a canonical source identifier."""
    if model_spec is None:
        return None
    raw = str(model_spec).strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    if path.exists():
        try:
            target = path.parent if path.name == "config.json" else path
            return str(target.resolve())
        except OSError:
            return str(path)
    return raw.rstrip("/")


_WEIGHT_SHARD_SUFFIXES: tuple[str, ...] = (".safetensors", ".bin", ".pt", ".gguf")
_WEIGHT_DIGEST_CHUNK_BYTES = 4 * 1024 * 1024
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")


def _load_cartridge_backbone(model_id: str) -> tuple[Any, Any]:
    """Load tokenizer + causal LM backbone, pinning Hub repo IDs via Actuator's filtered snapshot resolver.

    Existing local paths (including relative paths like ``Qwen/Qwen3-4B``) always load locally
    without touching Hugging Face Hub. Hub repo IDs resolve through ``pinned_snapshot(..., HF_WEIGHTS)``
    so only the required weights are fetched/verified and ``model`` is guaranteed to load from that
    exact immutable ``snapshots/<40-hex>`` directory (stamping ``model.config._commit_hash`` even
    on ``transformers 5.26+``).
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from actuator.adapters.trl.methods import HF_WEIGHTS, pinned_snapshot

    local_candidate = Path(model_id).expanduser()
    if local_candidate.exists():
        load_path = str(local_candidate)
    else:
        load_path = str(pinned_snapshot(model_id, HF_WEIGHTS))
    pinned_sha = _extract_hub_snapshot_commit(load_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (
        torch.bfloat16
        if (device == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float32
    )
    tokenizer = AutoTokenizer.from_pretrained(load_path)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(load_path, torch_dtype=dtype)
    if pinned_sha is not None and getattr(model, "config", None) is not None:
        cur_rev = getattr(model.config, "_commit_hash", None)
        if not isinstance(cur_rev, str) or not cur_rev.strip():
            model.config._commit_hash = pinned_sha
    model.to(device)
    return model, tokenizer


_LIVE_WEIGHT_DIGEST_CHUNK_BYTES = 16 * 1024 * 1024


def compute_live_model_weights_digest(model: Any) -> str | None:
    """Compute a deterministic streaming SHA-256 over a live model's actual in-memory parameters.

    Streams every parameter from ``model.named_parameters()`` in sorted name order in <=16 MiB
    zero-copy byte slices (zero extra peak RAM), framing ``(name, shape, dtype, raw_bytes)``.
    Eliminates any dependency on post-hoc Hugging Face cache lookups (immune to concurrent
    ``refs/main`` cache advancement) and works even when ``transformers 5.26+`` omits
    ``config._commit_hash``. Raises :class:`ContractMismatch` if any parameter resides on ``meta``.
    """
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
            header = f"{len(name_b)}:{shape_str}:{dtype_str}:".encode("ascii")
            hasher.update(header)
            hasher.update(name_b)
            hasher.update(b"\x00")
            flat_u8 = param.detach().contiguous().reshape(-1).view(torch.uint8)
            total_b = int(flat_u8.numel())
            hasher.update(f"{total_b}:".encode("ascii"))
            for off in range(0, total_b, _LIVE_WEIGHT_DIGEST_CHUNK_BYTES):
                chunk = flat_u8[off : off + _LIVE_WEIGHT_DIGEST_CHUNK_BYTES]
                hasher.update(chunk.cpu().numpy().tobytes())
            hasher.update(b"\x00")
        elif hasattr(param, "dtype") and hasattr(param, "shape") and hasattr(param, "tobytes"):
            import numpy as np

            arr = np.ascontiguousarray(param)
            dtype_str = str(arr.dtype)
            shape_str = ",".join(str(int(d)) for d in arr.shape)
            raw_b = arr.view(np.uint8).tobytes()
            hasher.update(f"{len(name_b)}:{shape_str}:{dtype_str}:".encode("ascii"))
            hasher.update(name_b)
            hasher.update(b"\x00")
            hasher.update(f"{len(raw_b)}:".encode("ascii"))
            hasher.update(raw_b)
            hasher.update(b"\x00")
        else:
            return None
    return hasher.hexdigest()


def _resolve_writer_revision_and_digest(
    model: Any,
    raw_cfg: Mapping[str, Any],
    model_id: str,
) -> tuple[str | None, str | None, str | None, str | None]:
    """Resolve ``(base_model_revision, base_model_source_id, base_model_weights_digest, base_model_live_weights_digest)``.

    Never performs post-hoc HF Hub cache lookups (immune to concurrent cache advancement):
    revision comes strictly from ``model.config._commit_hash`` or an actual loaded snapshot path,
    disk ``base_model_weights_digest`` is computed from readable local shards whenever revision is
    absent/mutable, and ``base_model_live_weights_digest`` is computed directly from the loaded
    live model's in-memory parameters so external ``transformers 5.26+`` callers without
    ``_commit_hash`` verify against actual weights fail-closed.
    """
    raw_rev = getattr(getattr(model, "config", None), "_commit_hash", None)
    rev: str | None = (
        raw_rev.strip() if isinstance(raw_rev, str) and raw_rev.strip() else None
    )
    raw_source = raw_cfg.get("_name_or_path") or model_id
    if rev is None:
        rev = _extract_hub_snapshot_commit(raw_source)
    source_id = _canonical_model_source_id(raw_source)
    weights_digest = (
        compute_model_weights_digest(source_id)
        if not _is_immutable_commit_sha(rev)
        else None
    )
    live_weights_digest = compute_live_model_weights_digest(model)
    return rev, source_id, weights_digest, live_weights_digest


def _is_immutable_commit_sha(revision: str | None) -> bool:
    """Return True iff *revision* is a validated 40-hex immutable commit SHA (never a branch like 'main')."""
    if not isinstance(revision, str):
        return False
    cand = revision.strip()
    return len(cand) == 40 and all(ch in _HEX_CHARS for ch in cand)


def _extract_hub_snapshot_commit(source: str | Path | None) -> str | None:
    """Extract an immutable 40-hex HF Hub snapshot commit hash from a cache snapshot path."""
    if source is None:
        return None
    raw = str(source).strip()
    if not raw:
        return None
    parts = Path(raw).parts
    for idx in range(len(parts) - 1):
        if parts[idx] == "snapshots":
            cand = parts[idx + 1]
            if _is_immutable_commit_sha(cand):
                return cand.lower()
    return None


def compute_model_weights_digest(source: str | Path | None) -> str | None:
    """Compute a deterministic streaming SHA-256 content digest over all checkpoint weight shards.

    Hashes the complete weight shard set (``.safetensors``, ``.bin``, ``.pt``, ``.gguf``) in
    sorted relative-path order by streaming file contents in 4 MiB chunks (zero extra RAM, zero
    torch), framing each entry with its relative path and exact byte size so in-place same-size
    weight replacements are always detected. Follows valid readable symlinks (including Hugging
    Face cache symlinks into ``blobs/``) and raises :class:`ContractMismatch` if any declared
    index manifest or shard file is corrupt, missing, dangling, or unreadable (never produces a
    partial digest). Returns ``None`` only when no weight shards or weight index manifests exist.
    """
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
        # Include every shard declared in HF sharded weight index manifests (following valid
        # symlinks such as HF cache `blobs/` targets) and fail loudly on missing/unreadable shards.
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
                    f"Weight index manifest {idx_name!r} in {target!r} has missing or empty weight_map.",
                    errors=(f"invalid weight index manifest: {idx_name}",),
                )
            declared_rels = sorted(
                {str(v).strip() for v in wmap.values() if isinstance(v, str) and v.strip()}
            )
            if not declared_rels:
                raise ContractMismatch(
                    f"Weight index manifest {idx_name!r} in {target!r} lists 0 shard paths.",
                    errors=(f"empty weight_map in {idx_name}",),
                )
            for raw_rel in declared_rels:
                rel_path = Path(raw_rel)
                if rel_path.is_absolute() or ".." in rel_path.parts:
                    raise ContractMismatch(
                        f"Weight index manifest {idx_name!r} in {target!r} contains unsafe shard path {raw_rel!r}.",
                        errors=(f"unsafe indexed shard path: {raw_rel}",),
                    )
                if rel_path.suffix.lower() not in _WEIGHT_SHARD_SUFFIXES:
                    raise ContractMismatch(
                        f"Weight index manifest {idx_name!r} in {target!r} references unsupported shard {raw_rel!r}.",
                        errors=(f"unsupported indexed shard suffix: {raw_rel}",),
                    )
                cand = target / rel_path
                if not cand.is_file():
                    raise ContractMismatch(
                        f"Indexed weight shard {raw_rel!r} declared in {idx_name!r} under {target!r} "
                        "is missing or unreadable (refusing partial weight digest).",
                        errors=(f"missing indexed weight shard: {raw_rel}",),
                    )
                shard_entries[rel_path.as_posix()] = cand

    if not shard_entries:
        return None

    hasher = hashlib.sha256()
    hasher.update(b"actuator-model-weights-sha256-v1\n")
    for rel_key in sorted(shard_entries):
        shard_path = shard_entries[rel_key]
        try:
            size = int(shard_path.stat().st_size)
            rel_bytes = rel_key.encode("utf-8")
            hasher.update(f"file:{len(rel_bytes)}:".encode("ascii"))
            hasher.update(rel_bytes)
            hasher.update(f":{size}\n".encode("ascii"))
            with shard_path.open("rb") as fh:
                while True:
                    chunk = fh.read(_WEIGHT_DIGEST_CHUNK_BYTES)
                    if not chunk:
                        break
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
    """Compare two model identifiers/paths when revision pinning is absent or incomplete."""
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
            b_target = b_path.parent if b_path.name == "config.json" else b_path
            t_target = t_path.parent if t_path.name == "config.json" else t_path
            return b_target.resolve() == t_target.resolve()
        except OSError:
            return False
    # Allow HF hub cache snapshot directory matching a Hub repo id (models--org--name/snapshots/...)
    # using exact path-segment equality so Qwen3-4B never prefix-matches Qwen3-4B-Instruct.
    if "/" in b_str and not b_path.exists():
        b_repo = b_str.split("@", 1)[0]
        cache_slug = "models--" + b_repo.replace("/", "--")
        if cache_slug in Path(t_str).parts:
            return True
    if "/" in t_str and not t_path.exists():
        t_repo = t_str.split("@", 1)[0]
        cache_slug = "models--" + t_repo.replace("/", "--")
        if cache_slug in Path(b_str).parts:
            return True
    return False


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
    is_strict_bundle = bundle_mode == "rl_expert" or bool(config.get("composed"))
    bundle_model = config.get("base_model")
    bundle_fp = config.get("base_model_fingerprint")
    bundle_arch_fp = config.get("base_model_arch_fingerprint")
    bundle_tok_fp = config.get("tokenizer_fingerprint")
    bundle_rev = config.get("base_model_revision")
    bundle_hidden = config.get("hidden_size")

    if is_strict_bundle:
        if not isinstance(bundle_fp, str) or not bundle_fp.strip():
            errors.append(
                "rl_expert/composed bundle is missing required base_model_fingerprint "
                "(fail-closed verification)"
            )
        if not isinstance(bundle_tok_fp, str) or not bundle_tok_fp.strip():
            errors.append(
                "rl_expert/composed bundle is missing required tokenizer_fingerprint "
                "(fail-closed verification)"
            )

    if expected_base_model is not None and str(bundle_model) != str(expected_base_model):
        errors.append(
            f"base_model mismatch: expected {expected_base_model!r}, got {bundle_model!r}"
        )

    if expected_base_model_fingerprint is not None:
        if not isinstance(bundle_fp, str) or not bundle_fp.strip():
            errors.append(
                "bundle is missing required base_model_fingerprint (fail-closed verification)"
            )
        elif bundle_fp != expected_base_model_fingerprint:
            errors.append(
                f"base_model_fingerprint mismatch: expected {expected_base_model_fingerprint!r}, "
                f"got {bundle_fp!r}"
            )

    if model_or_config is not None:
        raw_cfg = extract_model_config_dict(model_or_config)
        arch = canonical_model_arch_fields(raw_cfg)
        target_hidden = arch.get("hidden_size")
        if target_hidden is None and hasattr(model_or_config, "get_input_embeddings"):
            try:
                emb = model_or_config.get_input_embeddings()
                if emb is not None and hasattr(emb, "weight"):
                    target_hidden = int(emb.weight.shape[-1])
            except Exception:  # noqa: BLE001
                target_hidden = None
        if (
            target_hidden is not None
            and bundle_hidden is not None
            and int(target_hidden) != int(bundle_hidden)
        ):
            errors.append(
                f"hidden_size mismatch: model has {int(target_hidden)}, cartridge has {int(bundle_hidden)}"
            )

        if not isinstance(bundle_fp, str) or not bundle_fp.strip():
            if not is_strict_bundle:
                errors.append(
                    "bundle is missing required base_model_fingerprint (fail-closed model verification)"
                )
        else:
            target_arch_fp = sha256_json(arch)
            if isinstance(bundle_arch_fp, str) and bundle_arch_fp.strip():
                if target_arch_fp != bundle_arch_fp:
                    errors.append(
                        f"base_model architecture mismatch: model arch fingerprint {target_arch_fp!r} "
                        f"does not match cartridge {bundle_arch_fp!r}"
                    )
            else:
                # Recompute full fingerprint using bundle's stored tokenizer_fingerprint & revision
                # to detect any canonical architecture drift even on bundles without arch_fingerprint.
                recomputed = sha256_json(
                    {
                        "arch": arch,
                        "tokenizer_fingerprint": bundle_tok_fp,
                        "base_model_revision": bundle_rev,
                    }
                )
                if recomputed != bundle_fp:
                    errors.append(
                        f"base_model_fingerprint mismatch against target config: "
                        f"computed {recomputed!r}, cartridge has {bundle_fp!r}"
                    )

            target_source: str | None = None
            if isinstance(model_or_config, (str, Path)):
                p = Path(model_or_config).expanduser()
                target_source = str(p.parent if p.name == "config.json" else p)
            elif isinstance(raw_cfg.get("_name_or_path"), str) and raw_cfg["_name_or_path"].strip():
                target_source = raw_cfg["_name_or_path"].strip()

            bundle_source_id = config.get("base_model_source_id")
            bundle_sources = [
                str(s).strip()
                for s in (bundle_source_id, bundle_model)
                if isinstance(s, str) and s.strip()
            ]
            target_rev = raw_cfg.get("_commit_hash")
            target_rev_str = (
                str(target_rev).strip()
                if isinstance(target_rev, str) and target_rev.strip()
                else _extract_hub_snapshot_commit(target_source)
            )
            bundle_rev_str = (
                str(bundle_rev).strip()
                if isinstance(bundle_rev, str) and bundle_rev.strip()
                else next(
                    (
                        snap
                        for src in bundle_sources
                        if (snap := _extract_hub_snapshot_commit(src)) is not None
                    ),
                    None,
                )
            )

            raw_bundle_w = config.get("base_model_weights_digest")
            bundle_w_digest = (
                str(raw_bundle_w).strip()
                if isinstance(raw_bundle_w, str) and raw_bundle_w.strip()
                else None
            )
            raw_bundle_live_w = config.get("base_model_live_weights_digest")
            bundle_live_w_digest = (
                str(raw_bundle_live_w).strip()
                if isinstance(raw_bundle_live_w, str) and raw_bundle_live_w.strip()
                else None
            )

            # Check revision equality first; ONLY skip weight hashing when BOTH sides carry equal
            # validated 40-hex immutable commit SHAs (never mutable branches like 'main' and never
            # post-hoc HF cache lookups). Otherwise verify actual weight identity fail-closed:
            # live in-memory parameter SHA-256 when a live model is supplied, or local disk shard
            # SHA-256 for path/config verification.
            if target_rev_str is not None and bundle_rev_str is not None and target_rev_str != bundle_rev_str:
                errors.append(
                    f"base_model_revision mismatch: model revision {target_rev_str!r} "
                    f"does not match cartridge revision {bundle_rev_str!r}"
                )
            elif (
                _is_immutable_commit_sha(target_rev_str)
                and _is_immutable_commit_sha(bundle_rev_str)
                and target_rev_str.lower() == bundle_rev_str.lower()
            ):
                pass
            elif verify_contract:
                if target_source is not None:
                    if not bundle_sources:
                        errors.append(
                            "bundle is missing base_model/base_model_source_id for unpinned "
                            "source verification (fail-closed verification)"
                        )
                    elif not any(
                        _same_unpinned_model_source(bs, target_source) for bs in bundle_sources
                    ):
                        errors.append(
                            f"unpinned base_model source mismatch: model source {target_source!r} "
                            f"does not match cartridge base_model {bundle_sources[0]!r}"
                        )
                live_verified = False
                if (
                    bundle_live_w_digest is not None
                    and callable(getattr(model_or_config, "named_parameters", None))
                ):
                    target_live_w_digest: str | None = None
                    try:
                        target_live_w_digest = compute_live_model_weights_digest(model_or_config)
                    except ContractMismatch as exc:
                        errors.append(str(exc))
                        live_verified = True
                    if target_live_w_digest is not None:
                        live_verified = True
                        if target_live_w_digest != bundle_live_w_digest:
                            errors.append(
                                f"live model weights digest mismatch for {target_source or '<live model>'!r}: "
                                f"target {target_live_w_digest!r} != cartridge {bundle_live_w_digest!r} "
                                "(ensure identical checkpoint and dtype, or pass an immutable 40-hex revision)"
                            )
                if not live_verified:
                    target_w_digest: str | None = None
                    if target_source is not None:
                        try:
                            target_w_digest = compute_model_weights_digest(target_source)
                        except ContractMismatch as exc:
                            errors.append(str(exc))
                    if bundle_w_digest is None:
                        errors.append(
                            "bundle is missing required base_model_weights_digest for unpinned "
                            "checkpoint verification (fail-closed verification)"
                        )
                    if target_w_digest is None:
                        errors.append(
                            "target model is missing required base_model_weights_digest (no readable "
                            "local weight shards or immutable Hub revision) for unpinned checkpoint "
                            "verification (fail-closed verification)"
                        )
                    if (
                        bundle_w_digest is not None
                        and target_w_digest is not None
                        and target_w_digest != bundle_w_digest
                    ):
                        errors.append(
                            f"local checkpoint weights digest mismatch for {target_source!r}: "
                            f"target {target_w_digest!r} != cartridge {bundle_w_digest!r}"
                        )

            if tokenizer is not None:
                target_tok_fp = compute_tokenizer_fingerprint(tokenizer)
                if not isinstance(bundle_tok_fp, str) or not bundle_tok_fp.strip():
                    errors.append(
                        "bundle is missing tokenizer_fingerprint (fail-closed verification)"
                    )
                elif target_tok_fp != str(bundle_tok_fp):
                    errors.append(
                        f"tokenizer_fingerprint mismatch: tokenizer has {target_tok_fp!r}, "
                        f"cartridge has {bundle_tok_fp!r}"
                    )
                full_rev = (
                    target_rev_str
                    if (target_rev_str is not None and bundle_rev_str is not None)
                    else bundle_rev_str
                )
                full_fp = sha256_json(
                    {
                        "arch": arch,
                        "tokenizer_fingerprint": target_tok_fp,
                        "base_model_revision": full_rev,
                    }
                )
                if full_fp != bundle_fp:
                    errors.append(
                        f"base_model_fingerprint mismatch: target {full_fp!r} != cartridge {bundle_fp!r}"
                    )
    elif tokenizer is not None:
        target_tok_fp = compute_tokenizer_fingerprint(tokenizer)
        if not isinstance(bundle_tok_fp, str) or not bundle_tok_fp.strip():
            errors.append("bundle is missing tokenizer_fingerprint (fail-closed verification)")
        elif target_tok_fp != str(bundle_tok_fp):
            errors.append(
                f"tokenizer_fingerprint mismatch: tokenizer has {target_tok_fp!r}, "
                f"cartridge has {bundle_tok_fp!r}"
            )

    if errors:
        raise ContractMismatch(
            "Cartridge compatibility contract mismatch: " + "; ".join(errors) + ".",
            errors=tuple(errors),
        )


@dataclass(frozen=True)
class CartridgePrefix:
    """Verified input soft-prompt prefix cartridge loaded from a bundle directory."""

    prefix_embeddings: Any
    config: dict[str, Any]
    bundle_dir: Path
    bundle_manifest_sha256: str
    _verified_targets: dict[tuple[int, int, int | None], tuple[Any, Any, Any]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    @property
    def num_prefix_tokens(self) -> int:
        return int(self.config["num_prefix_tokens"])

    @property
    def hidden_size(self) -> int:
        return int(self.config["hidden_size"])

    @property
    def base_model(self) -> str:
        return str(self.config["base_model"])

    @property
    def base_model_fingerprint(self) -> str | None:
        val = self.config.get("base_model_fingerprint")
        return str(val) if isinstance(val, str) and val.strip() else None

    @property
    def mode(self) -> str:
        return str(self.config.get("mode") or "context")

    @property
    def insert_position(self) -> str:
        val = self.config.get("insert_position")
        if val in CARTRIDGE_INSERT_POSITIONS:
            return str(val)
        return "system_start" if self.mode == "rl_expert" else "prepend"

    @property
    def max_position_embeddings(self) -> int | None:
        text_cfg = self.config.get("text_config")
        text_map = text_cfg if isinstance(text_cfg, Mapping) else {}
        for key in ("max_position_embeddings", "n_positions", "seq_length"):
            val = _positive_int(self.config.get(key))
            if val is not None:
                return val
            val = _positive_int(text_map.get(key))
            if val is not None:
                return val
        return None

    def _is_verified_target(self, model: Any, tokenizer: Any = None) -> bool:
        cfg_obj = getattr(model, "config", None)
        key = (id(model), id(cfg_obj), id(tokenizer) if tokenizer is not None else None)
        entry = self._verified_targets.get(key)
        if entry is None:
            return False
        m_ref, cfg_holder, tok_holder = entry
        if m_ref() is not model:
            self._verified_targets.pop(key, None)
            return False
        cached_cfg = (
            cfg_holder() if isinstance(cfg_holder, weakref.ReferenceType) else cfg_holder
        )
        if cached_cfg is not cfg_obj:
            self._verified_targets.pop(key, None)
            return False
        if tokenizer is not None:
            cached_tok = tok_holder() if isinstance(tok_holder, weakref.ReferenceType) else tok_holder
            if cached_tok is not tokenizer:
                self._verified_targets.pop(key, None)
                return False
        return True

    def _record_verified_target(self, model: Any, tokenizer: Any = None) -> None:
        if model is None:
            return
        cfg_obj = getattr(model, "config", None)
        key = (id(model), id(cfg_obj), id(tokenizer) if tokenizer is not None else None)
        cache = self._verified_targets

        def _evict(_ref: Any, _k: tuple[int, int, int | None] = key) -> None:
            cache.pop(_k, None)

        try:
            m_ref = weakref.ref(model, _evict)
        except TypeError:
            return
        cfg_holder: Any = None
        if cfg_obj is not None:
            try:
                cfg_holder = weakref.ref(cfg_obj, _evict)
            except TypeError:
                cfg_holder = cfg_obj
        tok_holder: Any = None
        if tokenizer is not None:
            try:
                tok_holder = weakref.ref(tokenizer, _evict)
            except TypeError:
                # Non-weakrefable tokenizers (e.g. C/Rust extension types or SimpleNamespace) are
                # anchored to `m_ref`'s eviction callback and bounded to avoid unbounded retention.
                tok_holder = tokenizer
        if len(cache) >= 16 and key not in cache:
            cache.pop(next(iter(cache)), None)
        cache[key] = (m_ref, cfg_holder, tok_holder)
        # Also record the tokenizer-less key once model + config are verified.
        if tokenizer is not None:
            key_no_tok = (id(model), id(cfg_obj), None)

            def _evict_no_tok(_ref: Any, _k: tuple[int, int, int | None] = key_no_tok) -> None:
                cache.pop(_k, None)

            try:
                m_ref2 = weakref.ref(model, _evict_no_tok)
                cfg_holder2: Any = None
                if cfg_obj is not None:
                    try:
                        cfg_holder2 = weakref.ref(cfg_obj, _evict_no_tok)
                    except TypeError:
                        cfg_holder2 = cfg_obj
                if len(cache) >= 16 and key_no_tok not in cache:
                    cache.pop(next(iter(cache)), None)
                cache[key_no_tok] = (m_ref2, cfg_holder2, None)
            except TypeError:
                pass

    def verify_against_model(
        self,
        model_or_config: Any,
        *,
        tokenizer: Any = None,
        expected_base_model_fingerprint: str | None = None,
        verify_contract: bool = True,
    ) -> None:
        """Fail closed with :class:`ContractMismatch` if ``model_or_config`` violates the bundle contract."""
        _verify_cartridge_contract(
            self.config,
            expected_base_model_fingerprint=expected_base_model_fingerprint,
            model_or_config=model_or_config,
            tokenizer=tokenizer,
            verify_contract=verify_contract,
        )
        if (
            verify_contract
            and expected_base_model_fingerprint is None
            and model_or_config is not None
            and not isinstance(model_or_config, (Mapping, str, Path))
        ):
            self._record_verified_target(model_or_config, tokenizer)

    def as_torch_tensor(self, *, dtype: Any = None, device: Any = None) -> Any:
        """Convert prefix embeddings lazily to a ``torch.Tensor`` on ``device``/``dtype``."""
        import torch

        tensor = (
            self.prefix_embeddings
            if isinstance(self.prefix_embeddings, torch.Tensor)
            else torch.from_numpy(self.prefix_embeddings)
        )
        if dtype is not None or device is not None:
            tensor = tensor.to(device=device, dtype=dtype)
        return tensor

    def prepare_inputs_embeds(
        self,
        model: Any,
        input_ids: Any,
        attention_mask: Any = None,
        *,
        tokenizer: Any = None,
        verify_model: bool = True,
        return_position_ids: bool = False,
    ) -> tuple[Any, ...]:
        """Inject soft-prompt embeddings at ``insert_position`` (``prepend`` or ``system_start``).

        Preserves ``<bos>`` and system headers for ``insert_position="system_start"``, handles
        unpadded, right-padded, and left-padded batches without creating attention-mask holes,
        and enforces fail-closed model compatibility checks when ``verify_model=True``.
        """
        import torch

        embed_layer = model.get_input_embeddings()
        embed_hidden = int(embed_layer.weight.shape[-1])
        if verify_model:
            if embed_hidden != self.hidden_size:
                raise ContractMismatch(
                    f"Cartridge hidden_size ({self.hidden_size}) does not match model embedding "
                    f"hidden_size ({embed_hidden}).",
                    errors=(
                        f"hidden_size mismatch: model={embed_hidden}, cartridge={self.hidden_size}",
                    ),
                )
            is_strict_bundle = self.mode == "rl_expert" or bool(self.config.get("composed"))
            if is_strict_bundle and self.base_model_fingerprint is None:
                raise ContractMismatch(
                    "RL-expert/composed cartridge is missing required base_model_fingerprint "
                    "(fail-closed serving verification).",
                    errors=("missing base_model_fingerprint on rl_expert/composed cartridge",),
                )
            if self.base_model_fingerprint is not None:
                if not self._is_verified_target(model, tokenizer):
                    arch = canonical_model_arch_fields(model) if hasattr(model, "config") else {}
                    if not arch:
                        raise ContractMismatch(
                            "Cannot verify cartridge base_model_fingerprint: target model lacks "
                            "canonical config architecture fields.",
                            errors=("target model missing canonical config architecture fields",),
                        )
                    self.verify_against_model(model, tokenizer=tokenizer)
            elif tokenizer is not None and self.config.get("tokenizer_fingerprint"):
                self.verify_against_model(None, tokenizer=tokenizer)

        tok_embeds = embed_layer(input_ids)
        batch_size = int(tok_embeds.shape[0])
        prefix = self.as_torch_tensor(dtype=tok_embeds.dtype, device=tok_embeds.device)
        k_len = int(prefix.shape[0])
        insert_pos = self.insert_position

        if attention_mask is None:
            eff_mask = torch.ones(
                (batch_size, int(tok_embeds.shape[1])),
                dtype=torch.long,
                device=tok_embeds.device,
            )
            has_left_pad = False
        else:
            eff_mask = attention_mask.to(device=tok_embeds.device)
            has_left_pad = bool((eff_mask[:, 0] == 0).any().item()) if eff_mask.shape[1] > 0 else False

        if insert_pos == "prepend" and not has_left_pad:
            prefix_batch = prefix.unsqueeze(0).expand(batch_size, -1, -1)
            inputs_embeds = torch.cat([prefix_batch, tok_embeds], dim=1)
            prefix_mask = torch.ones((batch_size, k_len), dtype=eff_mask.dtype, device=eff_mask.device)
            new_mask = torch.cat([prefix_mask, eff_mask], dim=1)
        else:
            sys_hdr = self.config.get("system_header_token_ids")
            if not sys_hdr and tokenizer is not None:
                sys_hdr = detect_system_header_token_ids(tokenizer)
            bos_id = self.config.get("bos_token_id")
            if bos_id is None and tokenizer is not None:
                bos_id = getattr(tokenizer, "bos_token_id", None)
            if bos_id is None:
                bos_id = getattr(getattr(model, "config", None), "bos_token_id", None)
            if isinstance(bos_id, (list, tuple)):
                bos_id = bos_id[0] if bos_id else None

            ids_cpu = input_ids.detach().to("cpu").tolist()
            mask_cpu = eff_mask.detach().to("cpu").tolist()
            ins_indices = [
                _find_insert_index(
                    ids_cpu[b],
                    mask_cpu[b],
                    insert_position=insert_pos,
                    system_header_token_ids=sys_hdr,
                    bos_token_id=int(bos_id) if bos_id is not None else None,
                )
                for b in range(batch_size)
            ]

            prefix_mask = torch.ones((batch_size, k_len), dtype=eff_mask.dtype, device=eff_mask.device)
            if len(set(ins_indices)) == 1:
                ins = ins_indices[0]
                prefix_batch = prefix.unsqueeze(0).expand(batch_size, -1, -1)
                inputs_embeds = torch.cat(
                    [tok_embeds[:, :ins, :], prefix_batch, tok_embeds[:, ins:, :]], dim=1
                )
                new_mask = torch.cat(
                    [eff_mask[:, :ins], prefix_mask, eff_mask[:, ins:]], dim=1
                )
            else:
                embed_rows = []
                mask_rows = []
                one_mask = torch.ones((k_len,), dtype=eff_mask.dtype, device=eff_mask.device)
                for b, ins in enumerate(ins_indices):
                    embed_rows.append(
                        torch.cat([tok_embeds[b, :ins, :], prefix, tok_embeds[b, ins:, :]], dim=0)
                    )
                    mask_rows.append(
                        torch.cat([eff_mask[b, :ins], one_mask, eff_mask[b, ins:]], dim=0)
                    )
                inputs_embeds = torch.stack(embed_rows, dim=0)
                new_mask = torch.stack(mask_rows, dim=0)

        if return_position_ids:
            position_ids = (new_mask.long().cumsum(-1) - 1).clamp_min(0)
            return inputs_embeds, new_mask, position_ids
        return inputs_embeds, new_mask


def load_cartridge_prefix(
    bundle_dir: str | Path,
    *,
    expected_base_model: str | None = None,
    expected_base_model_fingerprint: str | None = None,
    model: Any = None,
    model_config: Mapping[str, Any] | Path | str | None = None,
    tokenizer: Any = None,
    verify: bool = True,
    verify_contract: bool = True,
    as_torch: bool = False,
) -> CartridgePrefix:
    """Verify and load a saved prefix cartridge bundle (TOCTOU-free SHA-256 verification)."""
    root = Path(bundle_dir)
    if verify:
        manifest = verify_cartridge_bundle(root, include_bytes=True)
        verified_files = manifest["verified_files"]
        config_name = str(manifest["config_file"])
        weights_name = str(manifest["head_file"])
        config_bytes = verified_files[config_name]
        weights_bytes = verified_files[weights_name]
        manifest_sha = str(manifest["manifest_sha256"])
        manifest_fp = manifest.get("base_model_fingerprint")
    else:
        config_path = root / CARTRIDGE_CONFIG_FILENAME
        weights_path = root / CARTRIDGE_WEIGHTS_FILENAME
        if not config_path.is_file() or not weights_path.is_file():
            raise IntegrityError(f"Cartridge bundle at {root} is missing config or weights.")
        config_bytes = config_path.read_bytes()
        weights_bytes = weights_path.read_bytes()
        manifest_sha = ""
        manifest_fp = None

    try:
        config = json.loads(config_bytes.decode("utf-8"))
    except ValueError as exc:
        raise IntegrityError(f"Corrupt cartridge_config.json in {root}: {exc}") from None
    if not isinstance(config, dict):
        raise IntegrityError(f"cartridge_config.json in {root} must be a JSON object.")

    if config.get("cartridge_kind") != CARTRIDGE_KIND:
        raise ContractMismatch(
            f"Unsupported cartridge_kind {config.get('cartridge_kind')!r}; expected {CARTRIDGE_KIND!r}.",
            errors=(f"cartridge_kind mismatch: {config.get('cartridge_kind')!r}",),
        )
    if (
        verify
        and isinstance(manifest_fp, str)
        and manifest_fp.strip()
        and config.get("base_model_fingerprint") is not None
        and str(config.get("base_model_fingerprint")) != manifest_fp
    ):
        raise IntegrityError(
            f"base_model_fingerprint in cartridge_config.json ({config.get('base_model_fingerprint')!r}) "
            f"does not match bundle_manifest.json ({manifest_fp!r})."
        )

    target_model_or_cfg = model if model is not None else model_config
    _verify_cartridge_contract(
        config,
        expected_base_model=expected_base_model,
        expected_base_model_fingerprint=expected_base_model_fingerprint,
        model_or_config=target_model_or_cfg,
        tokenizer=tokenizer,
        verify_contract=verify_contract,
    )

    import safetensors.numpy as st_np

    try:
        tensors = st_np.load(weights_bytes)
    except Exception as exc:  # noqa: BLE001
        raise IntegrityError(f"Failed to read cartridge.safetensors in {root}: {exc}") from None

    if "prefix_embeddings" not in tensors:
        raise IntegrityError(f"cartridge.safetensors in {root} is missing 'prefix_embeddings'.")

    arr = tensors["prefix_embeddings"]
    expected_shape = (int(config["num_prefix_tokens"]), int(config["hidden_size"]))
    if tuple(arr.shape) != expected_shape:
        raise IntegrityError(
            f"cartridge.safetensors shape {tuple(arr.shape)} does not match config {expected_shape}."
        )

    payload: Any = arr
    if as_torch:
        import torch

        payload = torch.from_numpy(arr.copy())

    prefix_obj = CartridgePrefix(
        prefix_embeddings=payload,
        config=config,
        bundle_dir=root,
        bundle_manifest_sha256=manifest_sha,
    )
    if model is not None and verify_contract:
        prefix_obj._record_verified_target(model, tokenizer)
    return prefix_obj


# ---------------------------------------------------------------------------
# Lazy-Torch Forward Top-K KL Distillation Trainer
# ---------------------------------------------------------------------------


def _coerce_positive_steps(raw: Any) -> int | None:
    """Coerce a positive integer step count (including numeric strings), rejecting booleans."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if raw > 0 else None
    if isinstance(raw, float):
        return int(raw) if math.isfinite(raw) and raw.is_integer() and raw > 0 else None
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return None
        try:
            fval = float(stripped)
        except ValueError:
            return None
        return int(fval) if math.isfinite(fval) and fval.is_integer() and fval > 0 else None
    return None


def _get_field(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def resolve_effective_cartridge_steps(
    recipe_or_dict: Any,
    *,
    step_config: Mapping[str, Any] | None = None,
    steps_completed: Any = None,
) -> int:
    """Single source of truth for effective cartridge step budget (zero torch).

    Applies one canonical precedence chain across both cartridge execution and pipeline receipt
    accounting:
    ``trainer_args.steps`` > ``transform.cartridge.steps`` > ``config.cartridge.steps`` >
    ``config.steps`` / ``config.max_steps`` > ``budget.steps`` > ``steps_completed`` >
    mode default (``200`` for ``rl_expert``, ``100`` for ``context``).
    """
    cfg_map = (
        step_config
        if isinstance(step_config, Mapping)
        else (_get_field(recipe_or_dict, "config") if isinstance(_get_field(recipe_or_dict, "config"), Mapping) else {})
    )
    trainer_args = _get_field(recipe_or_dict, "trainer_args")
    ta_map = trainer_args if isinstance(trainer_args, Mapping) else {}
    cfg_ta = cfg_map.get("trainer_args")
    cfg_ta_map = cfg_ta if isinstance(cfg_ta, Mapping) else {}

    transform = _get_field(recipe_or_dict, "transform")
    tf_cart = _get_field(transform, "cartridge")
    cfg_cart = cfg_map.get("cartridge") if isinstance(cfg_map.get("cartridge"), Mapping) else {}
    budget = _get_field(recipe_or_dict, "budget")

    eff_mode = str(
        ta_map.get("mode")
        or cfg_ta_map.get("mode")
        or _get_field(tf_cart, "mode")
        or cfg_cart.get("mode")
        or cfg_map.get("mode")
        or "context"
    ).strip().lower()
    default_steps = DEFAULT_RL_EXPERT_STEPS if eff_mode == "rl_expert" else DEFAULT_STEPS

    for candidate in (
        ta_map.get("steps"),
        cfg_ta_map.get("steps"),
        _get_field(tf_cart, "steps"),
        cfg_cart.get("steps"),
        cfg_map.get("steps"),
        cfg_map.get("max_steps"),
        _get_field(budget, "steps"),
        steps_completed,
    ):
        coerced = _coerce_positive_steps(candidate)
        if coerced is not None:
            return coerced
    return default_steps


def _resolve_cartridge_config(recipe: Any) -> dict[str, Any]:
    transform = getattr(recipe, "transform", None)
    raw = getattr(transform, "cartridge", None)
    cfg: dict[str, Any] = {}
    raw_fields_set: set[str] | None = None
    if isinstance(raw, Mapping):
        cfg.update(dict(raw))
        raw_fields_set = set(raw.keys())
    elif raw is not None and hasattr(raw, "model_dump"):
        cfg.update(raw.model_dump(exclude_none=True))
        fs = getattr(raw, "model_fields_set", None)
        if isinstance(fs, (set, frozenset)):
            raw_fields_set = set(fs)
    # Resolve explicit top-level aliases (cartridge_tokens, cartridge_context_path) BEFORE
    # nested CartridgeSection mode defaults take precedence.
    if transform is not None:
        if getattr(transform, "cartridge_context_path", None) and (
            "context_file" not in cfg
            or (raw_fields_set is not None and "context_file" not in raw_fields_set)
        ):
            cfg["context_file"] = str(transform.cartridge_context_path)
        fields_set = getattr(transform, "model_fields_set", set())
        if (
            "cartridge_tokens" in fields_set
            and getattr(transform, "cartridge_tokens", None) is not None
            and (
                "num_prefix_tokens" not in cfg
                or (raw_fields_set is not None and "num_prefix_tokens" not in raw_fields_set)
            )
        ):
            cfg["num_prefix_tokens"] = int(transform.cartridge_tokens)
    trainer_args = getattr(recipe, "trainer_args", None)
    if isinstance(trainer_args, Mapping):
        for key in (
            "mode",
            "context_text",
            "context_file",
            "num_prefix_tokens",
            "insert_position",
            "prefix_robust_prob",
            "prefix_robust_max_tokens",
            "teacher_model",
            "teacher_completions_path",
            "batch_size",
            "grad_accum_steps",
            "warmup_ratio",
            "weight_decay",
            "optimizer",
            "max_completion_tokens",
            "enable_thinking",
            "system_prompt",
            "top_k",
            "temperature",
            "lr",
            "max_seq_len",
            "report_fraction",
            "min_eval_items",
            "strict_context",
        ):
            if key not in cfg and key in trainer_args:
                cfg[key] = trainer_args[key]
    mode = str(cfg.get("mode") or "context").strip().lower()
    if mode not in CARTRIDGE_MODES:
        raise ActuatorRefusal(
            f"Unsupported transform.cartridge.mode {mode!r}; expected one of {CARTRIDGE_MODES}."
        )
    cfg["mode"] = mode
    cfg["steps"] = resolve_effective_cartridge_steps(recipe)
    if cfg.get("num_prefix_tokens") is None:
        cfg["num_prefix_tokens"] = (
            DEFAULT_RL_EXPERT_PREFIX_TOKENS if mode == "rl_expert" else DEFAULT_NUM_PREFIX_TOKENS
        )
    if cfg.get("insert_position") is None:
        cfg["insert_position"] = "system_start" if mode == "rl_expert" else "prepend"
    elif str(cfg["insert_position"]) not in CARTRIDGE_INSERT_POSITIONS:
        raise ActuatorRefusal(
            f"Unsupported transform.cartridge.insert_position {cfg['insert_position']!r}; "
            f"expected one of {CARTRIDGE_INSERT_POSITIONS}."
        )
    if mode == "context" and str(cfg["insert_position"]) != "prepend":
        raise ActuatorRefusal(
            f"transform.cartridge.insert_position: {cfg['insert_position']!r} is not supported "
            "for mode: context (context distillation always prepends soft-prompt embeddings); "
            "use insert_position: prepend or switch to mode: rl_expert.",
            code="compat_conflict",
        )
    if cfg.get("temperature") is None:
        cfg["temperature"] = 0.0 if mode == "rl_expert" else DEFAULT_TEMPERATURE
    return cfg


def _load_context_text(cfg: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> str:
    text = cfg.get("context_text")
    if isinstance(text, str) and text.strip():
        return text.strip()
    ctx_file = cfg.get("context_file")
    if ctx_file:
        path = Path(str(ctx_file)).expanduser()
        if not path.is_file():
            raise ActuatorRefusal(f"Cartridge context_file does not exist: {path}")
        loaded = path.read_text(encoding="utf-8").strip()
        if loaded:
            return loaded
    for row in rows:
        if isinstance(row, Mapping):
            row_ctx = row.get("context") or row.get("context_text")
            if isinstance(row_ctx, str) and row_ctx.strip():
                return row_ctx.strip()
    raise ActuatorRefusal(
        "Context cartridge training requires non-empty context_text, context_file, or row 'context' field."
    )


def _read_jsonl_or_json_rows(path: Path) -> list[dict[str, Any]]:
    from actuator.data.jsonl import iter_jsonl_lines

    if not path.is_file():
        raise ActuatorRefusal(f"Cartridge teacher_completions_path does not exist: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        loaded = json.loads(text)
        if not isinstance(loaded, list):
            raise ActuatorRefusal(f"Expected JSON array in {path}, got {type(loaded).__name__}.")
        return [dict(r) for r in loaded if isinstance(r, Mapping)]
    out: list[dict[str, Any]] = []
    for line in iter_jsonl_lines(text):
        stripped = line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        if isinstance(obj, Mapping):
            out.append(dict(obj))
    return out


def _compute_torch_top_k_kl(
    teacher_logits: Any,
    student_logits: Any,
    *,
    top_k: int,
    temperature: float,
) -> Any:
    import torch
    import torch.nn.functional as F

    vocab = int(teacher_logits.shape[-1])
    k = max(1, min(int(top_k), vocab))
    t_scaled = teacher_logits.float() / float(temperature)
    s_scaled = student_logits.float() / float(temperature)

    t_top_vals, t_top_idx = torch.topk(t_scaled, k=k, dim=-1)
    s_top_vals = torch.gather(s_scaled, dim=-1, index=t_top_idx)

    t_log_probs = F.log_softmax(t_top_vals, dim=-1)
    t_probs = torch.exp(t_log_probs)
    s_log_probs = F.log_softmax(s_top_vals, dim=-1)
    kl_per_tok = torch.sum(t_probs * (t_log_probs - s_log_probs), dim=-1)
    return torch.clamp(kl_per_tok, min=0.0).mean()


def _newton_schulz_5(grad_2d: Any, *, steps: int = 5, eps: float = 1e-7) -> Any:
    """5-step Newton-Schulz orthogonalization for 2D Muon updates on soft-prompt matrices."""
    import torch

    a, b, c = 3.4445, -4.7750, 2.0315
    use_bf16 = grad_2d.is_cuda and torch.cuda.is_bf16_supported()
    x = grad_2d.to(torch.bfloat16) if use_bf16 else grad_2d.float()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (x.norm() + eps)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x.to(grad_2d.dtype)


class _MuonSoftPromptOptimizer:
    """Clean-room Muon optimizer for a single 2D ``(K, hidden_size)`` soft-prompt parameter."""

    def __init__(
        self,
        param: Any,
        *,
        lr: float,
        momentum: float = 0.95,
        weight_decay: float = 0.0,
        nesterov: bool = True,
    ) -> None:
        import torch

        self.param = param
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.nesterov = bool(nesterov)
        self._buf = torch.zeros_like(param.data)

    def set_lr(self, lr: float) -> None:
        self.lr = float(lr)

    def zero_grad(self) -> None:
        if self.param.grad is not None:
            self.param.grad.zero_()

    def step(self) -> None:
        import torch

        grad = self.param.grad
        if grad is None:
            return
        with torch.no_grad():
            if self.weight_decay > 0.0:
                self.param.data.mul_(1.0 - self.lr * self.weight_decay)
            self._buf.mul_(self.momentum).add_(grad)
            g_eff = grad.add(self._buf, alpha=self.momentum) if self.nesterov else self._buf
            orth = _newton_schulz_5(g_eff)
            scale = math.sqrt(max(1.0, float(orth.shape[0]) / float(orth.shape[1])))
            self.param.data.add_(orth, alpha=-self.lr * scale)


def _cosine_lr(base_lr: float, step: int, total_steps: int, warmup_ratio: float) -> float:
    if total_steps <= 1:
        return base_lr
    warmup_steps = int(round(total_steps * max(0.0, min(0.5, warmup_ratio))))
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = max(0.0, min(1.0, progress))
    min_lr = base_lr * 0.1
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _format_rl_expert_prompt(
    tokenizer: Any,
    row: Mapping[str, Any],
    *,
    system_prompt: str | None,
    enable_thinking: bool,
) -> list[int]:
    msgs: list[dict[str, str]]
    if isinstance(row.get("prompt_messages"), list) and row["prompt_messages"]:
        msgs = [dict(m) for m in row["prompt_messages"]]
        if system_prompt and not any(m.get("role") == "system" for m in msgs):
            msgs.insert(0, {"role": "system", "content": system_prompt})
    else:
        msgs = []
        sys_txt = row.get("system") or system_prompt
        if isinstance(sys_txt, str) and sys_txt.strip():
            msgs.append({"role": "system", "content": sys_txt.strip()})
        if row.get("prompt"):
            msgs.append({"role": "user", "content": str(row["prompt"])})

    if msgs and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            rendered = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
        return [int(t) for t in tokenizer.encode(rendered, add_special_tokens=False)]

    q_text = (str(row.get("prompt") or "") + "\n") if row.get("prompt") else ""
    if system_prompt and q_text:
        q_text = f"{system_prompt}\n{q_text}"
    return [int(t) for t in tokenizer.encode(q_text, add_special_tokens=False)] if q_text else []


_TOKENIZER_INDICATOR_FILES: tuple[str, ...] = (
    "tokenizer_config.json",
    "tokenizer.json",
    "tokenizer.model",
    "vocab.json",
    "spiece.model",
)


def _has_local_tokenizer_files(directory: Path) -> bool:
    return directory.is_dir() and any((directory / name).is_file() for name in _TOKENIZER_INDICATOR_FILES)


def _resolve_teacher_tokenizer_source(
    teacher_model_spec: str,
    base_model_id: str,
) -> tuple[str, bool, str | None, bool]:
    """Resolve ``(tokenizer_source, is_adapter, adapter_base_src, used_student_fallback)``.

    Fail-closed tokenizer resolution:
    - Hub IDs load the teacher's own tokenizer from the Hub.
    - Local LoRA adapters use tokenizer files in the adapter directory, else the verified
      ``base_model_name_or_path`` declared in ``adapter_config.json`` (never guessing the
      student tokenizer if ``base_model_name_or_path`` is missing or points to a tokenizer-less
      foreign local directory).
    - Standalone local teacher checkpoints MUST carry tokenizer files unless the teacher
      resolves to the exact same model source as the student; otherwise fail loudly with
      :class:`ActuatorRefusal` rather than silently tokenizing with a mismatched student vocab.
    """
    teacher_path = Path(teacher_model_spec).expanduser()
    is_adapter = (
        teacher_path.is_dir()
        and (teacher_path / "adapter_config.json").is_file()
        and not (teacher_path / "config.json").is_file()
    )
    if is_adapter:
        adp_cfg = json.loads((teacher_path / "adapter_config.json").read_text(encoding="utf-8"))
        raw_base = adp_cfg.get("base_model_name_or_path")
        adapter_base = (
            str(raw_base).strip() if isinstance(raw_base, str) and raw_base.strip() else None
        )
        if not adapter_base:
            raise ActuatorRefusal(
                f"Teacher LoRA adapter at {teacher_path} is missing `base_model_name_or_path` "
                "in adapter_config.json; refusing to guess the student's tokenizer/backbone.",
                code="contract_mismatch",
                facts={"teacher_model": teacher_model_spec},
            )
        if _has_local_tokenizer_files(teacher_path):
            return str(teacher_path), True, adapter_base, False
        adapter_base_path = Path(adapter_base).expanduser()
        if adapter_base_path.is_dir():
            if _has_local_tokenizer_files(adapter_base_path):
                return str(adapter_base_path), True, adapter_base, False
            if _same_unpinned_model_source(adapter_base, base_model_id):
                return base_model_id, True, adapter_base, False
            raise ActuatorRefusal(
                f"Teacher LoRA adapter {teacher_path} and its local base model {adapter_base_path} "
                "both lack tokenizer files, and the adapter base does not match the student model "
                f"({base_model_id!r}). Add tokenizer files to the teacher checkpoint or adapter.",
                code="contract_mismatch",
                facts={"teacher_model": teacher_model_spec, "adapter_base": adapter_base},
            )
        return adapter_base, True, adapter_base, False
    if teacher_path.is_dir():
        if _has_local_tokenizer_files(teacher_path):
            return str(teacher_path), False, None, False
        if _same_unpinned_model_source(str(teacher_path), base_model_id):
            return base_model_id, False, None, False
        raise ActuatorRefusal(
            f"Local teacher checkpoint {teacher_path} is missing tokenizer files "
            "(tokenizer.json / tokenizer_config.json / vocab files). Refusing to fall back to "
            f"student tokenizer ({base_model_id!r}); save or copy the teacher's matching "
            "tokenizer files into the teacher checkpoint directory.",
            code="contract_mismatch",
            facts={"teacher_model": teacher_model_spec, "student_model": base_model_id},
        )
    return str(teacher_model_spec), False, None, False


def _write_teacher_completions_cache(cache_path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as fh:
        for item in rows:
            fh.write(
                json.dumps(
                    {
                        "prompt": item.get("prompt", ""),
                        "completion": item.get("target", ""),
                        "split_key": item.get("split_key", ""),
                        **({"system": item["system"]} if item.get("system") else {}),
                        **(
                            {"prompt_messages": item["prompt_messages"]}
                            if item.get("prompt_messages")
                            else {}
                        ),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def _generate_teacher_completions(
    teacher_model_spec: str,
    base_model_id: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    run_dir: Path,
    system_prompt: str | None,
    enable_thinking: bool,
    max_completion_tokens: int,
    temperature: float,
    batch_size: int,
    seed: int,
    write_cache: bool = True,
) -> list[dict[str, Any]]:
    """Generate RL teacher completions from a teacher checkpoint or LoRA adapter."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    tok_src, is_adapter, adapter_base_src, used_student_fallback = _resolve_teacher_tokenizer_source(
        teacher_model_spec, base_model_id
    )
    teacher_path = Path(teacher_model_spec).expanduser()
    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    if is_adapter:
        from peft import PeftModel

        base_src = adapter_base_src or base_model_id
        base_m = AutoModelForCausalLM.from_pretrained(base_src, torch_dtype=dtype)
        teacher = PeftModel.from_pretrained(base_m, str(teacher_path))
        teacher = teacher.merge_and_unload()
    else:
        teacher = AutoModelForCausalLM.from_pretrained(teacher_model_spec, torch_dtype=dtype)

    teacher_vocab = getattr(getattr(teacher, "config", None), "vocab_size", None)
    tok_vocab = (
        len(tokenizer)
        if hasattr(tokenizer, "__len__")
        else getattr(tokenizer, "vocab_size", None)
    )
    if (
        isinstance(teacher_vocab, int)
        and isinstance(tok_vocab, int)
        and teacher_vocab > 0
        and tok_vocab > teacher_vocab
    ):
        del teacher
        gc.collect()
        raise ActuatorRefusal(
            f"Teacher tokenizer vocab size ({tok_vocab}, from {tok_src!r}) exceeds "
            f"teacher model vocab_size ({teacher_vocab}, {teacher_model_spec!r}). Provide a "
            "teacher checkpoint/adapter with matching tokenizer files.",
            code="contract_mismatch",
            facts={
                "teacher_model": teacher_model_spec,
                "tokenizer_source": tok_src,
                "tokenizer_vocab_size": tok_vocab,
                "teacher_vocab_size": teacher_vocab,
            },
        )

    teacher.to(device)
    teacher.eval()

    out_rows: list[dict[str, Any]] = []
    gen_bs = max(1, int(batch_size))
    do_sample = float(temperature) > 1e-6

    with torch.no_grad():
        for start in range(0, len(rows), gen_bs):
            chunk = rows[start : start + gen_bs]
            prompt_id_lists = [
                _format_rl_expert_prompt(
                    tokenizer, r, system_prompt=system_prompt, enable_thinking=enable_thinking
                )
                for r in chunk
            ]
            max_p = max(len(ids) for ids in prompt_id_lists)
            pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
            input_ids = torch.full((len(chunk), max_p), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((len(chunk), max_p), dtype=torch.long, device=device)
            for i, ids in enumerate(prompt_id_lists):
                if ids:
                    input_ids[i, max_p - len(ids) :] = torch.tensor(ids, dtype=torch.long, device=device)
                    attn_mask[i, max_p - len(ids) :] = 1
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": int(max_completion_tokens),
                "do_sample": do_sample,
                "pad_token_id": pad_id,
            }
            if do_sample:
                gen_kwargs["temperature"] = float(temperature)
            gen = teacher.generate(input_ids=input_ids, attention_mask=attn_mask, **gen_kwargs)
            for i, row in enumerate(chunk):
                new_tokens = gen[i, max_p:]
                completion = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
                item = dict(row)
                item["target"] = completion
                out_rows.append(item)

    del teacher
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if write_cache:
        _write_teacher_completions_cache(Path(run_dir) / "teacher_completions.jsonl", out_rows)
    return out_rows


def _fill_missing_teacher_targets(
    norm_rows: Sequence[Mapping[str, Any]],
    *,
    teacher_model: str | None,
    base_model_id: str,
    run_dir: Path,
    system_prompt: str | None,
    enable_thinking: bool,
    max_completion_tokens: int,
    temperature: float,
    batch_size: int,
    seed: int,
    cache_filename: str = "teacher_completions.jsonl",
    generator: Callable[..., list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Generate completions ONLY for rows missing targets and merge back by exact row position."""
    merged = [dict(r) for r in norm_rows]
    missing_indices = [
        i for i, r in enumerate(merged) if not str(r.get("target") or "").strip()
    ]
    if not missing_indices:
        return merged
    if not teacher_model:
        raise ActuatorRefusal(
            "RL-expert cartridge rows must include teacher completions or set "
            "transform.cartridge.teacher_model to generate completions."
        )
    gen_fn = generator or _generate_teacher_completions
    missing_rows = [merged[i] for i in missing_indices]
    generated = gen_fn(
        str(teacher_model),
        base_model_id,
        missing_rows,
        run_dir=run_dir,
        system_prompt=system_prompt,
        enable_thinking=enable_thinking,
        max_completion_tokens=max_completion_tokens,
        temperature=temperature,
        batch_size=batch_size,
        seed=seed,
        write_cache=False,
    )
    for pos, gen_row in zip(missing_indices, generated, strict=True):
        merged[pos] = {**merged[pos], "target": str(gen_row.get("target") or "").strip()}
    _write_teacher_completions_cache(Path(run_dir) / cache_filename, merged)
    empty_indices = [
        i for i, r in enumerate(merged) if not str(r.get("target") or "").strip()
    ]
    if empty_indices:
        sample_keys = [str(merged[i].get("split_key") or i) for i in empty_indices[:5]]
        raise ActuatorRefusal(
            f"Teacher model produced empty completion(s) for {len(empty_indices)} of "
            f"{len(merged)} row(s) (indices={empty_indices[:10]}, keys={sample_keys}). "
            "Refusing to silently drop empty rows from training or held-out evaluation.",
            code="empty_teacher_completion",
            facts={
                "empty_count": len(empty_indices),
                "total_rows": len(merged),
                "empty_indices": empty_indices[:25],
                "empty_split_keys": sample_keys,
            },
        )
    return merged


def _canonical_prompt_identity(row: Mapping[str, Any]) -> str:
    """Return a deterministic canonical prompt identity for exact cache matching & leakage checks.

    Incorporates the full ordered ``prompt_messages`` (or prompt turns of ``messages``) when
    present, otherwise the canonicalized ``(system, prompt)`` pair so distinct questions,
    distinct system prompts, and distinct multi-turn histories never collide, while single-turn
    ``messages`` and equivalent ``prompt``/``system`` representations resolve identically.
    """
    turns: list[dict[str, str]] = []
    raw_msgs = row.get("prompt_messages")
    if isinstance(raw_msgs, Sequence) and not isinstance(raw_msgs, (str, bytes)):
        for turn in raw_msgs:
            if not isinstance(turn, Mapping):
                continue
            role = str(turn.get("role") or "user").strip().lower()
            content = " ".join(str(turn.get("content") or "").split())
            if content:
                turns.append({"role": role, "content": content})
    if not turns and isinstance(row.get("messages"), Sequence) and not isinstance(row.get("messages"), (str, bytes)):
        cleaned_msgs: list[dict[str, str]] = []
        for turn in row["messages"]:
            if not isinstance(turn, Mapping):
                continue
            role = str(turn.get("role") or "user").strip().lower()
            content = " ".join(str(turn.get("content") or "").split())
            if content:
                cleaned_msgs.append({"role": role, "content": content})
        if cleaned_msgs:
            turns = cleaned_msgs[:-1] if cleaned_msgs[-1]["role"] == "assistant" else cleaned_msgs
    if not turns:
        sys_raw = row.get("system")
        sys_norm = " ".join(str(sys_raw).split()) if isinstance(sys_raw, str) and sys_raw.strip() else ""
        prompt_raw = row.get("prompt") or row.get("question") or ""
        prompt_norm = " ".join(str(prompt_raw).split())
        if sys_norm:
            turns.append({"role": "system", "content": sys_norm})
        if prompt_norm:
            turns.append({"role": "user", "content": prompt_norm})
    if not turns:
        return ""
    return json.dumps(turns, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _reconcile_teacher_completions_cache(
    partition_rows: Sequence[Mapping[str, Any]],
    cache_rows: Sequence[Mapping[str, Any]],
    *,
    allow_missing_target: bool,
) -> list[dict[str, Any]]:
    """Fill targets for ``partition_rows`` strictly from exact matches in ``cache_rows``.

    Matches strictly on exact ``(split_key, _canonical_prompt_identity(row))`` preserving
    multi-sample ordering per key (zero fallback by ``split_key`` alone or ``prompt`` alone),
    so distinct prompts sharing a ``split_key`` or identical prompts under different split keys
    never cross-contaminate.
    """
    norm_part = normalize_cartridge_rows(partition_rows, allow_missing_target=True)
    norm_cache = normalize_cartridge_rows(cache_rows, allow_missing_target=False)

    by_exact: dict[tuple[str, str], list[str]] = {}
    for crow in norm_cache:
        target = str(crow.get("target") or "").strip()
        if not target:
            continue
        sk = str(crow.get("split_key") or "")
        pid = _canonical_prompt_identity(crow)
        if sk and pid:
            by_exact.setdefault((sk, pid), []).append(target)

    # Pass 1: Consume ONLY matching already-populated targets from their exact
    # (split_key, prompt_id) queue so replaying a partially populated partition against a full
    # cache never duplicates an already-present target onto a subsequent missing row, while
    # preserving unmatched cached answers for Pass 2.
    for row in norm_part:
        existing_target = str(row.get("target") or "").strip()
        if not existing_target:
            continue
        sk = str(row.get("split_key") or "")
        pid = _canonical_prompt_identity(row)
        pool = by_exact.get((sk, pid)) if (sk and pid) else None
        if pool and existing_target in pool:
            pool.remove(existing_target)

    # Pass 2: Fill remaining missing targets strictly in FIFO order from leftover cached entries.
    out: list[dict[str, Any]] = []
    missing_indices: list[int] = []
    for idx, row in enumerate(norm_part):
        item = dict(row)
        if not str(item.get("target") or "").strip():
            sk = str(item.get("split_key") or "")
            pid = _canonical_prompt_identity(item)
            pool = by_exact.get((sk, pid)) if (sk and pid) else None
            if pool:
                item["target"] = pool.pop(0)
            else:
                missing_indices.append(idx)
        out.append(item)

    if missing_indices and not allow_missing_target:
        raise ActuatorRefusal(
            f"teacher_completions_path is missing cached completions for {len(missing_indices)} "
            f"of {len(out)} partition row(s) (first indices: {missing_indices[:10]}), and no "
            "transform.cartridge.teacher_model is configured to generate them.",
            code="missing_teacher_completion",
            facts={
                "missing_count": len(missing_indices),
                "total_rows": len(out),
                "missing_indices": missing_indices[:25],
            },
        )
    return out


def _connected_split_group_keys(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Compute transitive union-find group keys over BOTH ``split_key`` and canonical prompt.

    Guarantees that rows sharing a ``split_key`` OR sharing the same canonical prompt identity
    are grouped into one connected component and can never split across train and held-out folds.
    """
    n = len(rows)
    if n == 0:
        return []
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    first_by_split_key: dict[str, int] = {}
    first_by_prompt_id: dict[str, int] = {}
    for idx, row in enumerate(rows):
        sk = str(row.get("split_key") or "")
        if sk:
            prev = first_by_split_key.get(sk)
            if prev is None:
                first_by_split_key[sk] = idx
            else:
                _union(prev, idx)
        pid = _canonical_prompt_identity(row)
        if pid:
            prev_p = first_by_prompt_id.get(pid)
            if prev_p is None:
                first_by_prompt_id[pid] = idx
            else:
                _union(prev_p, idx)

    comp_members: dict[int, list[int]] = {}
    for idx in range(n):
        comp_members.setdefault(_find(idx), []).append(idx)

    comp_key: dict[int, str] = {}
    for root, members in comp_members.items():
        tokens = sorted(
            {
                f"k:{str(rows[i].get('split_key') or '')}"
                for i in members
                if str(rows[i].get("split_key") or "")
            }
            | {
                f"p:{pid}"
                for i in members
                if (pid := _canonical_prompt_identity(rows[i]))
            }
        )
        comp_key[root] = sha256_json(tokens) if tokens else f"row:{root}"

    return [comp_key[_find(i)] for i in range(n)]


def _assert_disjoint_split_keys(
    train_rows: Sequence[Mapping[str, Any]],
    report_rows: Sequence[Mapping[str, Any]],
) -> None:
    """Refuse loudly if training and held-out report rows share any ``split_key`` OR canonical prompt."""
    if not train_rows or not report_rows:
        return
    train_keys = {str(r.get("split_key") or "") for r in train_rows if str(r.get("split_key") or "")}
    report_keys = {str(r.get("split_key") or "") for r in report_rows if str(r.get("split_key") or "")}
    key_overlap = sorted(train_keys & report_keys)
    train_prompts = {pid for r in train_rows if (pid := _canonical_prompt_identity(r))}
    report_prompts = {pid for r in report_rows if (pid := _canonical_prompt_identity(r))}
    prompt_overlap = sorted(train_prompts & report_prompts)
    if key_overlap or prompt_overlap:
        reasons: list[str] = []
        if key_overlap:
            reasons.append(f"{len(key_overlap)} overlapping split_key(s) (sample: {key_overlap[:5]})")
        if prompt_overlap:
            reasons.append(
                f"{len(prompt_overlap)} overlapping prompt identity(ies) (sample: {prompt_overlap[:3]})"
            )
        raise ActuatorRefusal(
            "Detected " + " and ".join(reasons) + " between cartridge training rows "
            "and held-out evaluation rows. Held-out evaluation data must remain strictly "
            "disjoint from training.",
            code="data_leakage",
            facts={
                "overlap_count": len(key_overlap) + len(prompt_overlap),
                "split_key_overlap_count": len(key_overlap),
                "prompt_overlap_count": len(prompt_overlap),
                "sample_keys": key_overlap[:10],
                "sample_prompts": prompt_overlap[:5],
            },
        )


def _backbone_supports_logits_to_keep(backbone: Any) -> bool:
    """Return True iff ``backbone.forward`` explicitly declares a ``logits_to_keep`` parameter."""
    fwd = getattr(backbone, "forward", None)
    if not callable(fwd):
        return False
    seen: set[int] = set()
    cur: Any = fwd
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        try:
            params = inspect.signature(cur).parameters
            if "logits_to_keep" in params:
                return True
        except (TypeError, ValueError):
            pass
        cur = getattr(cur, "__wrapped__", None)
    return False


def _backbone_has_custom_logit_transform(backbone_or_cfg: Any) -> bool:
    """Return True when the model applies post-lm_head logit softcapping, scaling, or clipping.

    Inspects top-level config, ``config.get_text_config()``, and ``config.text_config`` across
    explicit keys (``final_logit_softcapping``, ``logits_soft_cap``, ``logit_scale``,
    ``logits_scaling``) and generic ``*logit*cap*`` / ``*logit*scal*`` / ``*logit*clip*``
    attributes so architectures like Gemma, RecurrentGemma, Cohere, and Granite never bypass
    their native post-projection logit math.
    """
    cfg = getattr(backbone_or_cfg, "config", backbone_or_cfg)
    if cfg is None:
        return False
    configs: list[Any] = [cfg]
    if hasattr(cfg, "get_text_config") and callable(cfg.get_text_config):
        try:
            tcfg = cfg.get_text_config()
            if tcfg is not None and tcfg is not cfg:
                configs.append(tcfg)
        except Exception:  # noqa: BLE001
            pass
    raw_tcfg = getattr(cfg, "text_config", None)
    if raw_tcfg is not None and raw_tcfg not in configs:
        configs.append(raw_tcfg)

    def _is_nontrivial_cap(val: Any) -> bool:
        if val is None or val is False:
            return False
        if isinstance(val, (int, float)):
            return not math.isfinite(float(val)) or abs(float(val)) > 1e-9
        return True

    def _is_nontrivial_scale(val: Any) -> bool:
        if val is None or val is False:
            return False
        try:
            fval = float(val)
            return not math.isfinite(fval) or abs(fval - 1.0) > 1e-9
        except (TypeError, ValueError):
            return True

    for c in configs:
        items: dict[str, Any] = {}
        if isinstance(c, Mapping):
            items.update({str(k): v for k, v in c.items()})
        else:
            if hasattr(c, "to_dict") and callable(c.to_dict):
                try:
                    d = c.to_dict()
                    if isinstance(d, Mapping):
                        items.update({str(k): v for k, v in d.items()})
                except Exception:  # noqa: BLE001
                    pass
            try:
                items.update({str(k): v for k, v in vars(c).items() if not str(k).startswith("_")})
            except TypeError:
                pass
            for known_key in (
                "final_logit_softcapping",
                "logits_soft_cap",
                "logit_scale",
                "logits_scaling",
            ):
                if known_key not in items and hasattr(c, known_key):
                    items[known_key] = getattr(c, known_key)
        for key, val in items.items():
            low = key.lower()
            if "logit" not in low:
                continue
            if "cap" in low or "clip" in low:
                if _is_nontrivial_cap(val):
                    return True
            elif "scal" in low:
                if _is_nontrivial_scale(val):
                    return True
    return False


def _compute_common_causal_span(
    p_ids_full: Sequence[int],
    r_ids_full: Sequence[int],
    ins_idx: int,
    *,
    tok_budget: int,
) -> tuple[list[int], list[int], int]:
    """Compute one deterministic causal ``(prompt_ids, response_ids, eff_ins)`` within ``tok_budget``."""
    if tok_budget < 2:
        raise ActuatorRefusal(
            f"Available token budget ({tok_budget}) is too small to fit a causal prompt+response "
            "span (need at least 2 tokens after soft-prompt prefix).",
            code="context_budget_exceeded",
        )
    if not r_ids_full:
        raise ActuatorRefusal("Cartridge example has 0 response tokens.", code="invalid_argument")
    if ins_idx >= tok_budget:
        raise ActuatorRefusal(
            f"Soft-prompt insert index ({ins_idx}) exceeds available token budget ({tok_budget}); "
            "increase transform.cartridge.max_seq_len or reduce num_prefix_tokens.",
            code="context_budget_exceeded",
        )
    p_ids = list(p_ids_full[: max(ins_idx, tok_budget - 1)])
    rem_for_r = tok_budget - len(p_ids)
    if rem_for_r < 1:
        raise ActuatorRefusal(
            f"No feasible response token span inside token budget ({tok_budget}) for prompt length "
            f"{len(p_ids_full)}; increase transform.cartridge.max_seq_len or reduce num_prefix_tokens.",
            code="context_budget_exceeded",
        )
    r_ids = list(r_ids_full[:rem_for_r])
    if len(p_ids) + len(r_ids) < 2:
        raise ActuatorRefusal(
            "No feasible causal span with at least 2 tokens (prompt + response).",
            code="context_budget_exceeded",
        )
    return p_ids, r_ids, min(ins_idx, len(p_ids))


def _forward_backbone_embeds(
    model: Any,
    inputs_embeds: Any,
    attention_mask: Any | None = None,
    position_ids: Any | None = None,
    logits_to_keep: int | None = None,
) -> Any:
    kwargs: dict[str, Any] = {"inputs_embeds": inputs_embeds, "use_cache": False}
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    if position_ids is not None:
        kwargs["position_ids"] = position_ids
    if logits_to_keep is not None:
        try:
            return model(**kwargs, logits_to_keep=logits_to_keep)
        except TypeError:
            pass
    try:
        return model(**kwargs)
    except TypeError:
        return model(inputs_embeds=inputs_embeds)


def _run_rl_expert_cspd(
    recipe: Any,
    *,
    cfg: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    heldout_rows: Sequence[Mapping[str, Any]] | None = None,
    run_dir: Path,
    output_dir: Path,
    eval_mode: str,
    verbose: bool,
    backbone_loader: Callable[[str], tuple[Any, Any]] | None,
    started: float,
) -> Any:
    """Train a CSPD (arXiv:2611.27376) 256-token composable soft-prompt RL expert."""
    import torch
    import torch.nn.functional as F
    from safetensors import torch as st_torch

    from actuator.adapters.specialist import SpecialistRunResult
    from actuator.eval.heldout import HeldoutScore

    _ = verbose
    model_id = str(getattr(recipe, "model", None) or DEFAULT_CARTRIDGE_MODEL)
    seed = int(getattr(getattr(recipe, "run", None), "seed", 42) or 42)
    num_prefix_tokens = int(cfg.get("num_prefix_tokens", DEFAULT_RL_EXPERT_PREFIX_TOKENS))
    insert_position = str(cfg.get("insert_position", "system_start"))
    prefix_robust_prob = float(cfg.get("prefix_robust_prob", DEFAULT_PREFIX_ROBUST_PROB))
    prefix_robust_max_tokens = int(
        cfg.get("prefix_robust_max_tokens", DEFAULT_PREFIX_ROBUST_MAX_TOKENS)
    )
    max_seq_len = int(cfg.get("max_seq_len", DEFAULT_RL_EXPERT_MAX_SEQ_LEN))
    report_fraction = float(cfg.get("report_fraction", DEFAULT_REPORT_FRACTION))
    min_eval_items = int(cfg.get("min_eval_items", DEFAULT_MIN_EVAL_ITEMS))
    batch_size = max(1, int(cfg.get("batch_size", 4)))
    grad_accum_steps = max(1, int(cfg.get("grad_accum_steps", 1)))
    warmup_ratio = float(cfg.get("warmup_ratio", 0.05))
    weight_decay = float(cfg.get("weight_decay", 0.0))
    opt_name = str(cfg.get("optimizer", "adamw")).strip().lower()
    enable_thinking = bool(cfg.get("enable_thinking", False))
    system_prompt = cfg.get("system_prompt")
    if isinstance(system_prompt, str):
        system_prompt = system_prompt.strip() or None
    else:
        system_prompt = None
    teacher_model = cfg.get("teacher_model")
    teacher_completions_path = cfg.get("teacher_completions_path")
    max_completion_tokens = int(cfg.get("max_completion_tokens", 1024))
    temperature = float(cfg.get("temperature", 0.0))

    training_sec = getattr(recipe, "training", None)
    default_lr = DEFAULT_RL_EXPERT_LR if opt_name == "muon" else DEFAULT_LR
    lr = float(cfg.get("lr") or getattr(training_sec, "learning_rate", None) or default_lr)
    steps = resolve_effective_cartridge_steps(recipe)
    strict_gate = bool(getattr(getattr(recipe, "eval", None), "strict_gate", False))

    if num_prefix_tokens < 1:
        raise ActuatorRefusal(f"num_prefix_tokens must be >= 1, got {num_prefix_tokens!r}")
    if max_seq_len - num_prefix_tokens < 2:
        raise ActuatorRefusal(
            f"transform.cartridge.max_seq_len ({max_seq_len}) must exceed num_prefix_tokens "
            f"({num_prefix_tokens}) by at least 2 tokens.",
            code="context_budget_exceeded",
        )
    if not (0.0 <= prefix_robust_prob <= 1.0):
        raise ActuatorRefusal(f"prefix_robust_prob must be in [0, 1], got {prefix_robust_prob!r}")
    if prefix_robust_max_tokens < 1:
        raise ActuatorRefusal(
            f"prefix_robust_max_tokens must be >= 1, got {prefix_robust_max_tokens!r}"
        )

    cached_teacher_rows: list[dict[str, Any]] | None = None
    if teacher_completions_path:
        cached_teacher_rows = _read_jsonl_or_json_rows(
            Path(str(teacher_completions_path)).expanduser()
        )
    if cached_teacher_rows is not None and rows:
        # Match cached teacher targets strictly against the training partition (never pulling
        # extra or held-out rows from a shared cache file into training).
        norm_rows = _reconcile_teacher_completions_cache(
            rows, cached_teacher_rows, allow_missing_target=bool(teacher_model)
        )
    elif cached_teacher_rows is not None:
        norm_rows = normalize_cartridge_rows(
            cached_teacher_rows, allow_missing_target=bool(teacher_model)
        )
    else:
        norm_rows = normalize_cartridge_rows(
            list(rows), allow_missing_target=bool(teacher_model)
        )

    norm_rows = _fill_missing_teacher_targets(
        norm_rows,
        teacher_model=str(teacher_model) if teacher_model else None,
        base_model_id=model_id,
        run_dir=run_dir,
        system_prompt=system_prompt,
        enable_thinking=enable_thinking,
        max_completion_tokens=max_completion_tokens,
        temperature=temperature,
        batch_size=batch_size,
        seed=seed,
        cache_filename="teacher_completions.jsonl",
    )
    if not norm_rows:
        raise ActuatorRefusal("Teacher model generated 0 non-empty completions for CSPD.")

    # Check eval_mode == "none" FIRST so explicit held-out rows are never loaded, generated,
    # tokenized, or context-checked when evaluation is disabled.
    if eval_mode == "none":
        train_rows = list(norm_rows)
        report_rows = []
        split_manifest = {
            "seed": seed,
            "explicit_heldout": heldout_rows is not None,
            "eval_skipped": True,
            "counts": {"train": len(train_rows), "report": 0, "total": len(train_rows)},
            "train_indices": list(range(len(train_rows))),
            "report_indices": [],
        }
    elif heldout_rows is not None:
        # Explicit pre-split held-out data (for example unseen.jsonl) NEVER enters training or PRT.
        train_rows = list(norm_rows)
        if heldout_rows:
            if cached_teacher_rows is not None:
                norm_heldout = _reconcile_teacher_completions_cache(
                    heldout_rows, cached_teacher_rows, allow_missing_target=bool(teacher_model)
                )
            else:
                norm_heldout = normalize_cartridge_rows(
                    heldout_rows, allow_missing_target=bool(teacher_model)
                )
            report_rows = _fill_missing_teacher_targets(
                norm_heldout,
                teacher_model=str(teacher_model) if teacher_model else None,
                base_model_id=model_id,
                run_dir=run_dir,
                system_prompt=system_prompt,
                enable_thinking=enable_thinking,
                max_completion_tokens=max_completion_tokens,
                temperature=temperature,
                batch_size=batch_size,
                seed=seed + 1,
                cache_filename="teacher_completions_heldout.jsonl",
            )
            _assert_disjoint_split_keys(train_rows, report_rows)
        else:
            report_rows = []
        split_manifest = {
            "seed": seed,
            "explicit_heldout": True,
            "counts": {
                "train": len(train_rows),
                "report": len(report_rows),
                "total": len(train_rows) + len(report_rows),
            },
            "train_indices": list(range(len(train_rows))),
            "report_indices": list(range(len(report_rows))),
        }
    else:
        split = group_split_indices(
            _connected_split_group_keys(norm_rows),
            seed=seed,
            select_fraction=0.0,
            report_fraction=report_fraction if len(norm_rows) >= 2 else 0.0,
        )
        train_rows = [norm_rows[i] for i in split["train"]]
        report_rows = [norm_rows[i] for i in split["report"]]
        if not train_rows:
            train_rows = list(norm_rows)
            report_rows = []
        _assert_disjoint_split_keys(train_rows, report_rows)
        split_manifest = {
            "seed": seed,
            "explicit_heldout": False,
            "counts": {
                "train": len(train_rows),
                "report": len(report_rows),
                "total": len(norm_rows),
            },
            "train_indices": split["train"],
            "report_indices": split["report"],
        }
    split_manifest_sha = sha256_json(split_manifest)

    if backbone_loader is not None:
        model, tokenizer = backbone_loader(model_id)
    else:
        model, tokenizer = _load_cartridge_backbone(model_id)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    gc_enabled = False
    if hasattr(model, "gradient_checkpointing_enable") and torch.cuda.is_available():
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            gc_enabled = True
        except Exception:  # noqa: BLE001
            gc_enabled = False

    embed_layer = model.get_input_embeddings()
    embed_weight = embed_layer.weight
    model_device = embed_weight.device
    model_dtype = embed_weight.dtype
    hidden_size = int(embed_weight.shape[-1])
    raw_cfg = extract_model_config_dict(model)
    (
        base_model_revision,
        base_model_source_id,
        base_model_weights_digest,
        base_model_live_weights_digest,
    ) = _resolve_writer_revision_and_digest(model, raw_cfg, model_id)
    tok_fp = compute_tokenizer_fingerprint(tokenizer)
    arch_fields = canonical_model_arch_fields(raw_cfg)
    base_model_arch_fp = sha256_json(arch_fields)
    base_model_fp = compute_base_model_fingerprint(
        raw_cfg,
        tokenizer_fingerprint=tok_fp,
        base_model_revision=base_model_revision,
    )
    max_pos_emb = arch_fields.get("max_position_embeddings")
    sys_header_ids = detect_system_header_token_ids(tokenizer)
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is None:
        bos_id = raw_cfg.get("bos_token_id")
    if isinstance(bos_id, (list, tuple)):
        bos_id = bos_id[0] if bos_id else None
    bos_id_int = int(bos_id) if isinstance(bos_id, int) and not isinstance(bos_id, bool) else None
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, (list, tuple)):
        eos_id = eos_id[0] if eos_id else None
    eos_id_int = int(eos_id) if isinstance(eos_id, int) and not isinstance(eos_id, bool) else None

    # Pre-tokenize all train and report examples once.
    def _encode_example(row: Mapping[str, Any]) -> tuple[list[int], list[int], int]:
        p_ids = _format_rl_expert_prompt(
            tokenizer, row, system_prompt=system_prompt, enable_thinking=enable_thinking
        )
        if not p_ids:
            raise ActuatorRefusal(
                "mode: rl_expert requires non-empty prompts on every row (text-only rows without "
                "a prompt cannot be used for CSPD RL-expert distillation).",
                code="invalid_argument",
            )
        r_ids = [int(t) for t in tokenizer.encode(str(row["target"]), add_special_tokens=False)]
        if eos_id_int is not None and (not r_ids or r_ids[-1] != eos_id_int):
            r_ids.append(eos_id_int)
        if not r_ids:
            r_ids = [eos_id_int if eos_id_int is not None else 0]
        ins_idx = _find_insert_index(
            p_ids,
            None,
            insert_position=insert_position,
            system_header_token_ids=sys_header_ids,
            bos_token_id=bos_id_int,
        )
        return p_ids, r_ids, ins_idx

    train_encoded = [_encode_example(r) for r in train_rows]
    report_encoded_raw = [_encode_example(r) for r in report_rows]
    # Pre-compute ONE common causal target span bounded by (max_seq_len - K) so base and
    # cartridge arms ALWAYS score the exact same response tokens.
    eval_tok_budget = max_seq_len - num_prefix_tokens
    report_encoded = [
        _compute_common_causal_span(p_ids, r_ids, ins_idx, tok_budget=eval_tok_budget)
        for p_ids, r_ids, ins_idx in report_encoded_raw
    ]

    # Build same-domain token pool strictly from training PROMPTS (never response targets) for
    # CSPD Prefix-Robust Training and deterministic embedding-manifold initialization.
    rng = random.Random(seed)
    train_split_keys = _connected_split_group_keys(train_rows)
    domain_prompt_pools: list[list[int]] = []
    for p_ids, _r_ids, ins_idx in train_encoded:
        # Use same-domain question/prompt content (after any system header) so robust prefixes
        # mimic real preceding domain context without duplicating chat framing headers or leaking targets.
        core = p_ids[ins_idx:] if ins_idx < len(p_ids) else p_ids
        domain_prompt_pools.append(list(core))
    flat_domain_tokens = [tok for seq in domain_prompt_pools for tok in seq]
    if not flat_domain_tokens:
        vocab_n = int(embed_weight.shape[0])
        flat_domain_tokens = [rng.randrange(0, vocab_n) for _ in range(num_prefix_tokens)]

    init_ids = [
        flat_domain_tokens[rng.randrange(0, len(flat_domain_tokens))]
        for _ in range(num_prefix_tokens)
    ]
    with torch.no_grad():
        init_tensor = (
            embed_layer(torch.tensor(init_ids, dtype=torch.long, device=model_device))
            .detach()
            .clone()
            .to(torch.float32)
        )

    prefix_master = torch.nn.Parameter(init_tensor)
    if opt_name == "muon":
        optimizer: Any = _MuonSoftPromptOptimizer(
            prefix_master, lr=lr, weight_decay=weight_decay
        )
    else:
        optimizer = torch.optim.AdamW([prefix_master], lr=lr, weight_decay=weight_decay)

    def _sample_same_domain_prefix(exclude_idx: int, target_len: int) -> list[int]:
        if target_len < 1:
            return []
        ex_key = train_split_keys[exclude_idx]
        candidates = [
            j
            for j, cand in enumerate(domain_prompt_pools)
            if j != exclude_idx and train_split_keys[j] != ex_key and cand
        ]
        if not candidates:
            return []
        collected: list[int] = []
        while len(collected) < target_len:
            other = candidates[rng.randrange(0, len(candidates))]
            cand = domain_prompt_pools[other]
            start_off = rng.randrange(0, max(1, len(cand))) if len(cand) > target_len else 0
            collected.extend(cand[start_off:])
        return collected[:target_len]

    has_custom_logits = _backbone_has_custom_logit_transform(model)
    supports_logits_to_keep = _backbone_supports_logits_to_keep(model)

    def _build_batch_loss(
        backbone: Any,
        batch_indices: Sequence[int],
        *,
        encoded_pool: Sequence[tuple[list[int], list[int], int]],
        use_prefix: bool,
        allow_robust: bool,
        fixed_tok_budget: int | None = None,
    ) -> tuple[Any, list[float], int]:
        pref = (
            prefix_master.to(dtype=model_dtype, device=model_device) if use_prefix else None
        )
        seq_embeds_list: list[Any] = []
        seq_labels_list: list[list[int]] = []
        seq_lens: list[int] = []
        robust_applied_in_batch = 0

        for ex_idx in batch_indices:
            p_ids_full, r_ids_full, ins_idx = encoded_pool[ex_idx]
            rob_before_ids: list[int] = []
            rob_after_ids: list[int] = []
            max_rob_fit = max_seq_len - (num_prefix_tokens if use_prefix else 0) - max(2, ins_idx + 1)
            eff_rob_cap = min(prefix_robust_max_tokens, max_rob_fit)
            if (
                allow_robust
                and use_prefix
                and prefix_robust_prob > 0.0
                and eff_rob_cap >= 1
                and rng.random() < prefix_robust_prob
            ):
                r_len = rng.randint(1, eff_rob_cap)
                # Bidirectional CSPD Prefix-Robust Training: place same-domain tokens before
                # (`[other; P]`), after (`[P; other]`), or flanking (`[other_L; P; other_R]`)
                # so the soft prompt is invariant across BOTH [P_1; P_2] and [P_2; P_1] orders
                # as well as N >= 3 compositions.
                side_roll = rng.random()
                if side_roll < 0.40:
                    rob_before_ids = _sample_same_domain_prefix(ex_idx, r_len)
                elif side_roll < 0.80:
                    rob_after_ids = _sample_same_domain_prefix(ex_idx, r_len)
                else:
                    split_k = rng.randint(1, r_len) if r_len > 1 else 1
                    rob_before_ids = _sample_same_domain_prefix(ex_idx, split_k)
                    if r_len - split_k > 0:
                        rob_after_ids = _sample_same_domain_prefix(ex_idx, r_len - split_k)
                if rob_before_ids or rob_after_ids:
                    robust_applied_in_batch += 1

            extra_len = (
                (num_prefix_tokens if use_prefix else 0)
                + len(rob_before_ids)
                + len(rob_after_ids)
            )
            tok_budget = (
                fixed_tok_budget
                if fixed_tok_budget is not None
                else (max_seq_len - extra_len)
            )
            p_ids, r_ids, eff_ins = _compute_common_causal_span(
                p_ids_full, r_ids_full, ins_idx, tok_budget=tok_budget
            )

            full_tok_ids = p_ids + r_ids
            with torch.no_grad():
                tok_emb = embed_layer(
                    torch.tensor(full_tok_ids, dtype=torch.long, device=model_device)
                )
                rob_before_emb = (
                    embed_layer(torch.tensor(rob_before_ids, dtype=torch.long, device=model_device))
                    if rob_before_ids
                    else None
                )
                rob_after_emb = (
                    embed_layer(torch.tensor(rob_after_ids, dtype=torch.long, device=model_device))
                    if rob_after_ids
                    else None
                )

            parts: list[Any] = []
            if eff_ins > 0:
                parts.append(tok_emb[:eff_ins])
            if rob_before_emb is not None:
                parts.append(rob_before_emb)
            if pref is not None:
                parts.append(pref)
            if rob_after_emb is not None:
                parts.append(rob_after_emb)
            if eff_ins < len(full_tok_ids):
                parts.append(tok_emb[eff_ins:])
            row_emb = torch.cat(parts, dim=0)

            prompt_total = len(p_ids) + extra_len
            row_labels = ([-100] * prompt_total) + list(r_ids)
            seq_embeds_list.append(row_emb)
            seq_labels_list.append(row_labels)
            seq_lens.append(int(row_emb.shape[0]))

        max_t = max(seq_lens)
        bsz = len(seq_embeds_list)
        batch_embeds = torch.zeros(
            (bsz, max_t, hidden_size), dtype=model_dtype, device=model_device
        )
        batch_mask = torch.zeros((bsz, max_t), dtype=torch.long, device=model_device)
        batch_labels = torch.full((bsz, max_t), -100, dtype=torch.long, device=model_device)
        for b, (emb, lbls, slen) in enumerate(
            zip(seq_embeds_list, seq_labels_list, seq_lens, strict=True)
        ):
            batch_embeds[b, :slen] = emb
            batch_mask[b, :slen] = 1
            batch_labels[b, :slen] = torch.tensor(lbls, dtype=torch.long, device=model_device)

        batch_pos = (batch_mask.long().cumsum(-1) - 1).clamp_min(0)
        shift_labels = batch_labels[:, 1:]
        valid_any = (shift_labels != -100).nonzero(as_tuple=False)
        if valid_any.numel() == 0:
            zero = (prefix_master * 0.0).sum()
            return zero, [], robust_applied_in_batch

        # Prefer native backbone forward with `logits_to_keep` whenever accepted (slices BEFORE
        # lm_head in transformers v5 while preserving EVERY native post-lm_head logit transform:
        # Gemma final_logit_softcapping, RecurrentGemma logits_soft_cap, Cohere logit_scale,
        # Granite logits_scaling, and any future model). Only fall back to manual inner_decoder
        # + lm_head slicing when logits_to_keep is unavailable AND no custom logit transform exists.
        shift_hidden: Any = None
        shift_logits: Any = None
        logit_offset = 0
        lm_head: Any = None

        if supports_logits_to_keep:
            min_valid_pos = int(valid_any[:, 1].min().item())
            cand_keep = max_t - min_valid_pos
            keep_n: int | None = cand_keep if 1 <= cand_keep < max_t else None
            out = _forward_backbone_embeds(
                backbone,
                batch_embeds,
                attention_mask=batch_mask,
                position_ids=batch_pos,
                logits_to_keep=keep_n,
            )
            if keep_n is not None and int(out.logits.shape[1]) == keep_n:
                shift_logits = out.logits[:, :-1, :]
                logit_offset = min_valid_pos
            else:
                shift_logits = out.logits[:, :-1, :]
                logit_offset = 0
        else:
            inner_decoder = getattr(backbone, "model", None) or getattr(
                backbone, "transformer", None
            )
            lm_head = (
                backbone.get_output_embeddings()
                if hasattr(backbone, "get_output_embeddings")
                else None
            )
            use_sliced_head = (
                inner_decoder is not None
                and lm_head is not None
                and not has_custom_logits
                and hasattr(inner_decoder, "forward")
            )
            if use_sliced_head:
                try:
                    inner_out = _forward_backbone_embeds(
                        inner_decoder,
                        batch_embeds,
                        attention_mask=batch_mask,
                        position_ids=batch_pos,
                    )
                    last_h = getattr(inner_out, "last_hidden_state", None)
                    if last_h is None and isinstance(inner_out, tuple) and inner_out:
                        last_h = inner_out[0]
                    if last_h is not None:
                        shift_hidden = last_h[:, :-1, :]
                except Exception:  # noqa: BLE001
                    shift_hidden = None

            if shift_hidden is None:
                out = _forward_backbone_embeds(
                    backbone,
                    batch_embeds,
                    attention_mask=batch_mask,
                    position_ids=batch_pos,
                )
                shift_logits = out.logits[:, :-1, :]
                logit_offset = 0

        per_ex_tensors: list[Any] = []
        per_ex_scalars: list[float] = []
        for b in range(bsz):
            valid_pos = (shift_labels[b] != -100).nonzero(as_tuple=False).squeeze(-1)
            if valid_pos.numel() == 0:
                continue
            if shift_hidden is not None:
                b_logits = lm_head(shift_hidden[b, valid_pos, :]).float()
            else:
                b_logits = shift_logits[b, valid_pos - logit_offset, :].float()
            b_targets = shift_labels[b, valid_pos]
            ex_loss = F.cross_entropy(b_logits, b_targets, reduction="mean")
            per_ex_tensors.append(ex_loss)
            per_ex_scalars.append(float(ex_loss.detach().cpu().item()))

        if not per_ex_tensors:
            zero = (prefix_master * 0.0).sum()
            return zero, per_ex_scalars, robust_applied_in_batch
        return torch.stack(per_ex_tensors).mean(), per_ex_scalars, robust_applied_in_batch

    # Activate HF gradient checkpointing during training via nn.Module.train directly (avoiding
    # transformers v5 PreTrainedModel.train()'s Hub kernel loader on offline/noexec mounts) while
    # keeping dropout deterministically off.
    if gc_enabled:
        torch.nn.Module.train(model, True)
        for mod in model.modules():
            if isinstance(mod, torch.nn.modules.dropout._DropoutNd):
                mod.eval()

    # Training loop with shuffled epochs, cosine LR decay, gradient accumulation, and Prefix-Robust Training
    losses: list[float] = []
    robust_applied_steps = 0
    robust_applied_examples = 0
    order = list(range(len(train_encoded)))
    cursor = 0
    rng.shuffle(order)

    def _next_indices(n: int) -> list[int]:
        nonlocal cursor
        picked: list[int] = []
        while len(picked) < n:
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            picked.append(order[cursor])
            cursor += 1
        return picked

    for step in range(steps):
        cur_lr = _cosine_lr(lr, step, steps, warmup_ratio)
        if isinstance(optimizer, _MuonSoftPromptOptimizer):
            optimizer.set_lr(cur_lr)
        else:
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
        optimizer.zero_grad()
        step_scalars: list[float] = []
        step_robust_applied = False
        for _ in range(grad_accum_steps):
            b_idxs = _next_indices(batch_size)
            mb_loss, ex_vals, mb_rob_cnt = _build_batch_loss(
                model, b_idxs, encoded_pool=train_encoded, use_prefix=True, allow_robust=True
            )
            (mb_loss / float(grad_accum_steps)).backward()
            step_scalars.extend(ex_vals)
            if mb_rob_cnt > 0:
                step_robust_applied = True
                robust_applied_examples += mb_rob_cnt
        torch.nn.utils.clip_grad_norm_([prefix_master], 1.0)
        optimizer.step()
        if step_scalars:
            losses.append(sum(step_scalars) / len(step_scalars))
        if step_robust_applied:
            robust_applied_steps += 1
        if verbose and losses and ((step + 1) % 25 == 0 or step == 0 or (step + 1) == steps):
            print(
                f"[cspd] step {step + 1}/{steps} loss={losses[-1]:.4f} lr={cur_lr:.2e}",
                flush=True,
            )

    # Held-out paired length-normalized NLL evaluation (no robust prefix at inference,
    # identical common response spans bounded by max_seq_len - num_prefix_tokens).
    # Propagate connected-component keys (unifying split_key and prompt identity) into
    # certification so duplicate prompts carrying distinct split_keys cannot inflate n_items.
    torch.nn.Module.train(model, False)
    base_nlls: list[float] = []
    cart_nlls: list[float] = []
    eval_group_keys: list[str] = []
    report_comp_keys = _connected_split_group_keys(report_rows) if report_rows else []
    if eval_mode != "none" and report_encoded:
        with torch.no_grad():
            for start in range(0, len(report_encoded), batch_size):
                idxs = list(range(start, min(start + batch_size, len(report_encoded))))
                _, b_vals, _ = _build_batch_loss(
                    model,
                    idxs,
                    encoded_pool=report_encoded,
                    use_prefix=False,
                    allow_robust=False,
                    fixed_tok_budget=eval_tok_budget,
                )
                _, c_vals, _ = _build_batch_loss(
                    model,
                    idxs,
                    encoded_pool=report_encoded,
                    use_prefix=True,
                    allow_robust=False,
                    fixed_tok_budget=eval_tok_budget,
                )
                base_nlls.extend(b_vals)
                cart_nlls.extend(c_vals)
                eval_group_keys.extend(report_comp_keys[i] for i in idxs)

    gate = evaluate_cartridge_ship_gate(
        base_nlls,
        cart_nlls,
        group_keys=eval_group_keys if eval_group_keys else None,
        min_eval_items=min_eval_items,
        strict_gate=strict_gate,
    )
    if eval_mode != "none" and report_rows and (
        len(base_nlls) != len(report_rows) or len(cart_nlls) != len(report_rows)
    ):
        gate["certified"] = False
        gate["verdict"] = "inconclusive"
        gate["status"] = "inconclusive"
        gate["blocks_export"] = bool(strict_gate)
        gate["reason"] = (
            f"Incomplete held-out evaluation: scored {min(len(base_nlls), len(cart_nlls))}/"
            f"{len(report_rows)} row(s); certification requires scoring every held-out row."
        )
    gate["metric"] = "length_normalized_nll"
    gate["base_nll"] = gate["base_kl"]
    gate["cartridge_nll"] = gate["cartridge_kl"]
    gate["nll_reduction"] = gate["kl_reduction"]
    gate["nll_reduction_pct"] = gate["kl_reduction_pct"]
    if isinstance(gate.get("reason"), str):
        gate["reason"] = (
            gate["reason"]
            .replace("Top-K KL", "length-normalized NLL")
            .replace("base_kl=", "base_nll=")
            .replace("cartridge_kl=", "cartridge_nll=")
        )

    # Save verified bundle artifacts
    bundle_dir = Path(output_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    prefix_cpu = prefix_master.detach().cpu().to(torch.float32).contiguous()
    st_torch.save_file(
        {"prefix_embeddings": prefix_cpu}, str(bundle_dir / CARTRIDGE_WEIGHTS_FILENAME)
    )

    config_doc: dict[str, Any] = {
        "format": CARTRIDGE_ARTIFACT_KIND,
        "format_version": 1,
        "cartridge_kind": CARTRIDGE_KIND,
        "mode": "rl_expert",
        "insert_position": insert_position,
        "base_model": model_id,
        "base_model_revision": base_model_revision,
        **({"base_model_source_id": base_model_source_id} if base_model_source_id else {}),
        **(
            {"base_model_weights_digest": base_model_weights_digest}
            if base_model_weights_digest
            else {}
        ),
        **(
            {"base_model_live_weights_digest": base_model_live_weights_digest}
            if base_model_live_weights_digest
            else {}
        ),
        "tokenizer_fingerprint": tok_fp,
        "base_model_arch_fingerprint": base_model_arch_fp,
        "base_model_fingerprint": base_model_fp,
        "num_prefix_tokens": num_prefix_tokens,
        "hidden_size": hidden_size,
        "master_dtype": "float32",
        "forward_dtype": str(model_dtype).replace("torch.", ""),
        "prefix_robust_prob": prefix_robust_prob,
        "prefix_robust_max_tokens": prefix_robust_max_tokens,
        "optimizer": opt_name,
        "max_seq_len": max_seq_len,
        **({"max_position_embeddings": int(max_pos_emb)} if isinstance(max_pos_emb, int) else {}),
        **({"system_header_token_ids": sys_header_ids} if sys_header_ids else {}),
        **({"bos_token_id": bos_id_int} if bos_id_int is not None else {}),
        **({"teacher_model": str(teacher_model)} if teacher_model else {}),
        "weights_file": CARTRIDGE_WEIGHTS_FILENAME,
        "supported_outputs": list(CARTRIDGE_SUPPORTED_OUTPUTS),
        "unsupported_targets": list(CARTRIDGE_UNSUPPORTED_TARGETS),
    }
    (bundle_dir / CARTRIDGE_CONFIG_FILENAME).write_text(
        json.dumps(config_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    eval_report: dict[str, Any] = {
        "kind": "cartridge",
        "mode": "rl_expert",
        "cartridge_kind": CARTRIDGE_KIND,
        "insert_position": insert_position,
        "base_model": model_id,
        "base_model_fingerprint": base_model_fp,
        "split": split_manifest["counts"],
        "split_manifest_sha256": split_manifest_sha,
        "prefix_robust_prob": prefix_robust_prob,
        "prefix_robust_max_tokens": prefix_robust_max_tokens,
        "metric": "length_normalized_nll",
        "base_nll": gate["base_nll"],
        "cartridge_nll": gate["cartridge_nll"],
        "nll_reduction": gate["nll_reduction"],
        "nll_reduction_pct": gate["nll_reduction_pct"],
        "base_kl": gate["base_kl"],
        "cartridge_kl": gate["cartridge_kl"],
        "ship_gate": gate,
    }
    (bundle_dir / CARTRIDGE_EVAL_FILENAME).write_text(
        json.dumps(eval_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    _manifest_path, manifest_sha = write_cartridge_bundle_manifest(
        bundle_dir,
        split_manifest_sha256=split_manifest_sha,
        base_model=model_id,
        base_model_revision=base_model_revision,
        tokenizer_fingerprint=tok_fp,
        base_model_fingerprint=base_model_fp,
        extra={
            "mode": "rl_expert",
            "insert_position": insert_position,
            "prefix_robust_prob": prefix_robust_prob,
            "prefix_robust_max_tokens": prefix_robust_max_tokens,
        },
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    elapsed = time.perf_counter() - started
    mean_loss = (sum(losses) / len(losses)) if losses else None
    baseline_heldout = (
        HeldoutScore(metric="length_normalized_nll", values=tuple(base_nlls)) if base_nlls else None
    )
    trained_heldout = (
        HeldoutScore(metric="length_normalized_nll", values=tuple(cart_nlls)) if cart_nlls else None
    )

    return SpecialistRunResult(
        kind="cartridge",
        output_dir=bundle_dir,
        bundle_dir=bundle_dir,
        bundle_manifest_sha256=manifest_sha,
        artifact_kind=CARTRIDGE_ARTIFACT_KIND,
        steps_completed=len(losses),
        train_loss=mean_loss,
        elapsed_seconds=elapsed,
        baseline_heldout=baseline_heldout,
        trained_heldout=trained_heldout,
        eval_report=eval_report,
        training_summary={
            "method": "cartridge",
            "mode": "rl_expert",
            "cartridge_kind": CARTRIDGE_KIND,
            "insert_position": insert_position,
            "base_model": model_id,
            "base_model_fingerprint": base_model_fp,
            "num_prefix_tokens": num_prefix_tokens,
            "prefix_robust_prob": prefix_robust_prob,
            "prefix_robust_max_tokens": prefix_robust_max_tokens,
            "optimizer": opt_name,
            "steps_completed": len(losses),
            "robust_applied_steps": robust_applied_steps,
            "robust_applied_examples": robust_applied_examples,
            "train_loss": mean_loss,
            "elapsed_seconds": round(elapsed, 3),
            "split": split_manifest["counts"],
            "bundle_manifest_sha256": manifest_sha,
        },
        ship_gate_summary=gate,
    )


def run_cartridge_recipe(
    recipe: Any,
    *,
    rows: Sequence[Mapping[str, Any]],
    heldout_rows: Sequence[Mapping[str, Any]] | None = None,
    run_dir: Path,
    output_dir: Path,
    eval_mode: str = "fast",
    verbose: bool = False,
    backbone_loader: Callable[[str], tuple[Any, Any]] | None = None,
) -> Any:
    """Train a model-agnostic input soft-prompt prefix cartridge (``context`` or ``rl_expert``)."""
    import torch
    from safetensors import torch as st_torch

    from actuator.adapters.specialist import SpecialistRunResult
    from actuator.eval.heldout import HeldoutScore

    started = time.perf_counter()
    cfg = _resolve_cartridge_config(recipe)
    mode = str(cfg.get("mode") or "context")
    if mode == "rl_expert":
        return _run_rl_expert_cspd(
            recipe,
            cfg=cfg,
            rows=rows,
            heldout_rows=heldout_rows,
            run_dir=run_dir,
            output_dir=output_dir,
            eval_mode=eval_mode,
            verbose=verbose,
            backbone_loader=backbone_loader,
            started=started,
        )

    context_text = _load_context_text(cfg, rows)
    norm_rows = normalize_cartridge_rows(rows)

    model_id = str(getattr(recipe, "model", None) or DEFAULT_CARTRIDGE_MODEL)
    seed = int(getattr(getattr(recipe, "run", None), "seed", 42) or 42)
    num_prefix_tokens = int(cfg.get("num_prefix_tokens", DEFAULT_NUM_PREFIX_TOKENS))
    insert_position = str(cfg.get("insert_position", "prepend"))
    top_k = int(cfg.get("top_k", DEFAULT_TOP_K))
    temperature = float(cfg.get("temperature", DEFAULT_TEMPERATURE))
    max_seq_len = int(cfg.get("max_seq_len", DEFAULT_MAX_SEQ_LEN))
    report_fraction = float(cfg.get("report_fraction", DEFAULT_REPORT_FRACTION))
    min_eval_items = int(cfg.get("min_eval_items", DEFAULT_MIN_EVAL_ITEMS))
    strict_context = bool(cfg.get("strict_context", False))

    training_sec = getattr(recipe, "training", None)
    lr = float(cfg.get("lr") or getattr(training_sec, "learning_rate", None) or DEFAULT_LR)
    steps = resolve_effective_cartridge_steps(recipe)
    strict_gate = bool(getattr(getattr(recipe, "eval", None), "strict_gate", False))

    if num_prefix_tokens < 1:
        raise ActuatorRefusal(f"num_prefix_tokens must be >= 1, got {num_prefix_tokens!r}")
    if top_k < 1:
        raise ActuatorRefusal(f"top_k must be >= 1, got {top_k!r}")
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ActuatorRefusal(f"temperature must be > 0, got {temperature!r}")

    if eval_mode == "none":
        train_rows = list(norm_rows)
        report_rows = []
        split_manifest = {
            "seed": seed,
            "explicit_heldout": heldout_rows is not None,
            "eval_skipped": True,
            "counts": {"train": len(train_rows), "report": 0, "total": len(train_rows)},
            "train_indices": list(range(len(train_rows))),
            "report_indices": [],
        }
    elif heldout_rows is not None:
        train_rows = list(norm_rows)
        report_rows = normalize_cartridge_rows(heldout_rows) if heldout_rows else []
        _assert_disjoint_split_keys(train_rows, report_rows)
        split_manifest = {
            "seed": seed,
            "explicit_heldout": True,
            "counts": {
                "train": len(train_rows),
                "report": len(report_rows),
                "total": len(train_rows) + len(report_rows),
            },
            "train_indices": list(range(len(train_rows))),
            "report_indices": list(range(len(report_rows))),
        }
    else:
        split = group_split_indices(
            _connected_split_group_keys(norm_rows),
            seed=seed,
            select_fraction=0.0,
            report_fraction=report_fraction if len(norm_rows) >= 2 else 0.0,
        )
        train_rows = [norm_rows[i] for i in split["train"]]
        report_rows = [norm_rows[i] for i in split["report"]]
        if not train_rows:
            train_rows = list(norm_rows)
            report_rows = []
        _assert_disjoint_split_keys(train_rows, report_rows)
        split_manifest = {
            "seed": seed,
            "explicit_heldout": False,
            "counts": {
                "train": len(train_rows),
                "report": len(report_rows),
                "total": len(norm_rows),
            },
            "train_indices": split["train"],
            "report_indices": split["report"],
        }
    split_manifest_sha = sha256_json(split_manifest)
    context_sha = hashlib.sha256(context_text.encode("utf-8")).hexdigest()

    if backbone_loader is not None:
        model, tokenizer = backbone_loader(model_id)
    else:
        model, tokenizer = _load_cartridge_backbone(model_id)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    embed_layer = model.get_input_embeddings()
    embed_weight = embed_layer.weight
    model_device = embed_weight.device
    model_dtype = embed_weight.dtype
    hidden_size = int(embed_weight.shape[-1])
    raw_cfg = extract_model_config_dict(model)
    (
        base_model_revision,
        base_model_source_id,
        base_model_weights_digest,
        base_model_live_weights_digest,
    ) = _resolve_writer_revision_and_digest(model, raw_cfg, model_id)
    tok_fp = compute_tokenizer_fingerprint(tokenizer)
    arch_fields = canonical_model_arch_fields(raw_cfg)
    base_model_arch_fp = sha256_json(arch_fields)
    base_model_fp = compute_base_model_fingerprint(
        raw_cfg,
        tokenizer_fingerprint=tok_fp,
        base_model_revision=base_model_revision,
    )
    max_pos_emb = arch_fields.get("max_position_embeddings")
    sys_header_ids = detect_system_header_token_ids(tokenizer)
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is None:
        bos_id = raw_cfg.get("bos_token_id")
    if isinstance(bos_id, (list, tuple)):
        bos_id = bos_id[0] if bos_id else None
    bos_id_int = int(bos_id) if isinstance(bos_id, int) and not isinstance(bos_id, bool) else None

    # Initialize K trainable float32 master prefix embeddings from the first K tokens of context_text.
    ctx_ids = tokenizer.encode(context_text, add_special_tokens=False)
    if not ctx_ids:
        raise ActuatorRefusal("Cartridge context_text tokenized to 0 tokens.")
    init_ids = [ctx_ids[i % len(ctx_ids)] for i in range(num_prefix_tokens)]
    with torch.no_grad():
        init_tensor = embed_layer(
            torch.tensor(init_ids, dtype=torch.long, device=model_device)
        ).detach().clone().to(torch.float32)

    prefix_master = torch.nn.Parameter(init_tensor)
    optimizer = torch.optim.AdamW([prefix_master], lr=lr, weight_decay=0.0)

    def _encode_pair(row: Mapping[str, Any]) -> tuple[list[int], list[int]]:
        q_text = (row["prompt"] + "\n") if row["prompt"] else ""
        q_ids = tokenizer.encode(q_text, add_special_tokens=False) if q_text else []
        a_ids = tokenizer.encode(row["target"], add_special_tokens=False)
        if not a_ids:
            a_ids = [ctx_ids[0]]
        budget = max(2, max_seq_len - num_prefix_tokens)
        q_ids = q_ids[: max(0, budget - 1)]
        a_ids = a_ids[: max(1, budget - len(q_ids))]
        return q_ids, a_ids

    all_encoded_qa = [_encode_pair(r) for r in (*train_rows, *report_rows)]
    ctx_budget = _check_context_budget(
        len(ctx_ids),
        max_seq_len,
        [len(q) + len(a) for q, a in all_encoded_qa],
        strict_context=strict_context,
    )

    def _teacher_target_logits(backbone: Any, q_ids: list[int], a_ids: list[int]) -> Any:
        # Teacher sees [context_tokens + query_tokens + target_tokens]; logits aligned to predict a_ids.
        max_ctx = max(1, max_seq_len - len(q_ids) - len(a_ids))
        full_ids = ctx_ids[:max_ctx] + q_ids + a_ids
        inp = torch.tensor([full_ids], dtype=torch.long, device=model_device)
        with torch.no_grad():
            out = backbone(input_ids=inp)
        n_target = len(a_ids)
        # Predict position i from logit at i-1 when len >= 2; handle single-token safely
        start = max(0, len(full_ids) - n_target - 1)
        end = len(full_ids) - 1 if len(full_ids) > n_target else len(full_ids)
        return out.logits[0, start:end, :].detach()

    def _student_target_logits(
        backbone: Any, q_ids: list[int], a_ids: list[int], *, use_prefix: bool
    ) -> Any:
        seq_ids = q_ids + a_ids
        inp = torch.tensor([seq_ids], dtype=torch.long, device=model_device)
        tok_embeds = embed_layer(inp)
        if use_prefix:
            pref = prefix_master.to(dtype=model_dtype, device=model_device).unsqueeze(0)
            embeds = torch.cat([pref, tok_embeds], dim=1)
        else:
            embeds = tok_embeds
        out = backbone(inputs_embeds=embeds)
        total_len = int(embeds.shape[1])
        n_target = len(a_ids)
        start = max(0, total_len - n_target - 1)
        end = total_len - 1 if total_len > n_target else total_len
        return out.logits[0, start:end, :]

    # Training loop
    losses: list[float] = []
    for step in range(steps):
        row = train_rows[step % len(train_rows)]
        q_ids, a_ids = _encode_pair(row)
        t_logits = _teacher_target_logits(model, q_ids, a_ids)
        s_logits = _student_target_logits(model, q_ids, a_ids, use_prefix=True)
        n_cmp = min(int(t_logits.shape[0]), int(s_logits.shape[0]))
        loss = _compute_torch_top_k_kl(
            t_logits[-n_cmp:],
            s_logits[-n_cmp:],
            top_k=top_k,
            temperature=temperature,
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([prefix_master], 1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu().item()))

    # Held-out evaluation: base (no prefix, no context) vs learned prefix cartridge
    base_kls: list[float] = []
    cartridge_kls: list[float] = []
    ctx_eval_group_keys: list[str] = []
    ctx_report_comp_keys = _connected_split_group_keys(report_rows) if report_rows else []
    if eval_mode != "none" and report_rows:
        with torch.no_grad():
            for row_idx, row in enumerate(report_rows):
                q_ids, a_ids = _encode_pair(row)
                t_logits = _teacher_target_logits(model, q_ids, a_ids)
                b_logits = _student_target_logits(model, q_ids, a_ids, use_prefix=False)
                c_logits = _student_target_logits(model, q_ids, a_ids, use_prefix=True)
                t_b, b_cmp = _align_teacher_and_base_logits(
                    t_logits, b_logits, has_prompt=bool(q_ids)
                )
                n_c = min(int(t_logits.shape[0]), int(c_logits.shape[0]))
                b_kl = float(
                    _compute_torch_top_k_kl(
                        t_b, b_cmp, top_k=top_k, temperature=temperature
                    ).cpu().item()
                )
                c_kl = float(
                    _compute_torch_top_k_kl(
                        t_logits[-n_c:], c_logits[-n_c:], top_k=top_k, temperature=temperature
                    ).cpu().item()
                )
                base_kls.append(b_kl)
                cartridge_kls.append(c_kl)
                ctx_eval_group_keys.append(ctx_report_comp_keys[row_idx])

    gate = evaluate_cartridge_ship_gate(
        base_kls,
        cartridge_kls,
        group_keys=ctx_eval_group_keys if ctx_eval_group_keys else None,
        min_eval_items=min_eval_items,
        strict_gate=strict_gate,
    )

    # Save verified bundle artifacts
    bundle_dir = Path(output_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    prefix_cpu = prefix_master.detach().cpu().to(torch.float32).contiguous()
    st_torch.save_file({"prefix_embeddings": prefix_cpu}, str(bundle_dir / CARTRIDGE_WEIGHTS_FILENAME))

    config_doc: dict[str, Any] = {
        "format": CARTRIDGE_ARTIFACT_KIND,
        "format_version": 1,
        "cartridge_kind": CARTRIDGE_KIND,
        "mode": "context",
        "insert_position": insert_position,
        "base_model": model_id,
        "base_model_revision": base_model_revision,
        **({"base_model_source_id": base_model_source_id} if base_model_source_id else {}),
        **(
            {"base_model_weights_digest": base_model_weights_digest}
            if base_model_weights_digest
            else {}
        ),
        **(
            {"base_model_live_weights_digest": base_model_live_weights_digest}
            if base_model_live_weights_digest
            else {}
        ),
        "tokenizer_fingerprint": tok_fp,
        "base_model_arch_fingerprint": base_model_arch_fp,
        "base_model_fingerprint": base_model_fp,
        "num_prefix_tokens": num_prefix_tokens,
        "hidden_size": hidden_size,
        "master_dtype": "float32",
        "forward_dtype": str(model_dtype).replace("torch.", ""),
        "top_k": top_k,
        "temperature": temperature,
        "max_seq_len": max_seq_len,
        **({"max_position_embeddings": int(max_pos_emb)} if isinstance(max_pos_emb, int) else {}),
        **({"system_header_token_ids": sys_header_ids} if sys_header_ids else {}),
        **({"bos_token_id": bos_id_int} if bos_id_int is not None else {}),
        "context_sha256": context_sha,
        "context_token_count": ctx_budget["context_token_count"],
        "context_tokens_used": ctx_budget["context_tokens_used"],
        "context_truncated": ctx_budget["context_truncated"],
        "weights_file": CARTRIDGE_WEIGHTS_FILENAME,
        "supported_outputs": list(CARTRIDGE_SUPPORTED_OUTPUTS),
        "unsupported_targets": list(CARTRIDGE_UNSUPPORTED_TARGETS),
    }
    (bundle_dir / CARTRIDGE_CONFIG_FILENAME).write_text(
        json.dumps(config_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    eval_report: dict[str, Any] = {
        "kind": "cartridge",
        "mode": "context",
        "cartridge_kind": CARTRIDGE_KIND,
        "insert_position": insert_position,
        "base_model": model_id,
        "base_model_fingerprint": base_model_fp,
        "split": split_manifest["counts"],
        "split_manifest_sha256": split_manifest_sha,
        "top_k": top_k,
        "temperature": temperature,
        "context_token_count": ctx_budget["context_token_count"],
        "context_tokens_used": ctx_budget["context_tokens_used"],
        "context_truncated": ctx_budget["context_truncated"],
        **(
            {"context_truncation_warning": ctx_budget["context_truncation_warning"]}
            if ctx_budget["context_truncation_warning"]
            else {}
        ),
        "base_kl": gate["base_kl"],
        "cartridge_kl": gate["cartridge_kl"],
        "kl_reduction": gate["kl_reduction"],
        "kl_reduction_pct": gate["kl_reduction_pct"],
        "ship_gate": gate,
    }
    (bundle_dir / CARTRIDGE_EVAL_FILENAME).write_text(
        json.dumps(eval_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    _manifest_path, manifest_sha = write_cartridge_bundle_manifest(
        bundle_dir,
        split_manifest_sha256=split_manifest_sha,
        base_model=model_id,
        base_model_revision=base_model_revision,
        tokenizer_fingerprint=tok_fp,
        base_model_fingerprint=base_model_fp,
        extra={
            "mode": "context",
            "insert_position": insert_position,
            "context_sha256": context_sha,
        },
    )

    del model
    gc.collect()

    elapsed = time.perf_counter() - started
    mean_loss = (sum(losses) / len(losses)) if losses else None
    baseline_heldout = HeldoutScore(metric="top_k_kl", values=tuple(base_kls)) if base_kls else None
    trained_heldout = (
        HeldoutScore(metric="top_k_kl", values=tuple(cartridge_kls)) if cartridge_kls else None
    )

    return SpecialistRunResult(
        kind="cartridge",
        output_dir=bundle_dir,
        bundle_dir=bundle_dir,
        bundle_manifest_sha256=manifest_sha,
        artifact_kind=CARTRIDGE_ARTIFACT_KIND,
        steps_completed=len(losses),
        train_loss=mean_loss,
        elapsed_seconds=elapsed,
        baseline_heldout=baseline_heldout,
        trained_heldout=trained_heldout,
        eval_report=eval_report,
        training_summary={
            "method": "cartridge",
            "mode": "context",
            "cartridge_kind": CARTRIDGE_KIND,
            "insert_position": insert_position,
            "base_model": model_id,
            "base_model_fingerprint": base_model_fp,
            "num_prefix_tokens": num_prefix_tokens,
            "top_k": top_k,
            "steps_completed": len(losses),
            "train_loss": mean_loss,
            "elapsed_seconds": round(elapsed, 3),
            "split": split_manifest["counts"],
            "bundle_manifest_sha256": manifest_sha,
        },
        ship_gate_summary=gate,
    )
