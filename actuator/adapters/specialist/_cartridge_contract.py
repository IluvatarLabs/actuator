"""Cartridge constants, deterministic model/tokenizer fingerprinting, weight digests,
fail-closed contract verification, :class:`CartridgePrefix`, and :func:`load_cartridge_prefix`.

Zero top-level PyTorch imports.
"""

from __future__ import annotations

import logging
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.adapters.specialist._cartridge_contract_verify import (
    _CANONICAL_ARCH_KEYS as _CANONICAL_ARCH_KEYS,
    _CTX_LEN_ALIASES as _CTX_LEN_ALIASES,
    _DEEPSEEK_MLA_MODEL_TYPES as _DEEPSEEK_MLA_MODEL_TYPES,
    _HEX_CHARS as _HEX_CHARS,
    _LIVE_WEIGHT_DIGEST_CHUNK_BYTES as _LIVE_WEIGHT_DIGEST_CHUNK_BYTES,
    _MLA_CONFIG_KEYS as _MLA_CONFIG_KEYS,
    _WEIGHT_DIGEST_CHUNK_BYTES as _WEIGHT_DIGEST_CHUNK_BYTES,
    _WEIGHT_SHARD_SUFFIXES as _WEIGHT_SHARD_SUFFIXES,
    _canonical_model_source_id as _canonical_model_source_id,
    _collect_indexed_shards as _collect_indexed_shards,
    _extract_hub_snapshot_commit as _extract_hub_snapshot_commit,
    _is_immutable_commit_sha as _is_immutable_commit_sha,
    _local_weights_identity_digest as _local_weights_identity_digest,
    _normalize_canonical_value as _normalize_canonical_value,
    _resolve_writer_revision_and_digest as _resolve_writer_revision_and_digest,
    _same_unpinned_model_source as _same_unpinned_model_source,
    _verify_cartridge_contract,
    _verify_model_against_config as _verify_model_against_config,
    _verify_unpinned_weights as _verify_unpinned_weights,
    canonical_model_arch_fields,
    compute_base_model_arch_fingerprint as compute_base_model_arch_fingerprint,
    compute_base_model_fingerprint as compute_base_model_fingerprint,
    compute_live_model_weights_digest as compute_live_model_weights_digest,
    compute_model_weights_digest as compute_model_weights_digest,
    compute_tokenizer_fingerprint as compute_tokenizer_fingerprint,
    extract_model_config_dict as extract_model_config_dict,
)
from actuator.adapters.specialist._common import (
    load_safetensors_numpy,
    load_verified_bundle_files,
    positive_int,
)
from actuator.adapters.specialist.policy import (
    ContractMismatch,
    IntegrityError,
    verify_bundle_manifest,
    write_bundle_manifest,
)

logger = logging.getLogger(__name__)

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


def unsupported_cartridge_export_targets(*formats: Any, ollama: bool = False) -> list[str]:
    """Return every unsupported export/serving format declared across ``formats``."""
    bad: list[str] = ["ollama"] if ollama else []
    for raw in formats:
        if raw is None:
            continue
        val = str(raw).strip().lower()
        if val and val not in CARTRIDGE_SUPPORTED_EXPORT_FORMATS and val not in bad:
            bad.append(val)
    return bad


def detect_system_header_token_ids(tokenizer: Any) -> list[int] | None:
    """Model-agnostically detect chat-template tokens preceding system message content."""
    if (
        tokenizer is None
        or not hasattr(tokenizer, "apply_chat_template")
        or not getattr(tokenizer, "chat_template", None)
    ):
        return None
    sentinel = "ACTUATOR_SYSTEM_START_SENTINEL_7F3A9C"
    try:
        rendered = tokenizer.apply_chat_template(
            [{"role": "system", "content": sentinel}, {"role": "user", "content": "x"}],
            tokenize=False,
            add_generation_prompt=False,
        )
    except (TypeError, ValueError, AttributeError, KeyError, RuntimeError) as exc:
        logger.debug("apply_chat_template probe failed for system header detection: %s", exc)
        return None
    if not isinstance(rendered, str):
        return None
    pos = rendered.find(sentinel)
    if pos <= 0:
        return None
    try:
        header_ids = tokenizer.encode(rendered[:pos], add_special_tokens=False)
    except (TypeError, ValueError, AttributeError, RuntimeError) as exc:
        logger.debug("tokenizer.encode failed for system header detection: %s", exc)
        return None
    return [int(t) for t in header_ids] if header_ids else None


def _find_insert_index(
    row_ids: Sequence[int],
    row_mask: Sequence[int] | None,
    *,
    insert_position: str,
    system_header_token_ids: Sequence[int] | None = None,
    bos_token_id: int | None = None,
) -> int:
    """Compute the exact token index where soft-prompt embeddings are inserted for one sequence."""
    seq_len = len(row_ids)
    start = 0
    if row_mask is not None:
        while start < seq_len and int(row_mask[start]) == 0:
            start += 1
        if start >= seq_len:
            start = 0
    if insert_position != "system_start":
        return start
    if system_header_token_ids:
        hdr = [int(t) for t in system_header_token_ids]
        hlen = len(hdr)
        if start + hlen <= seq_len and [int(t) for t in row_ids[start : start + hlen]] == hdr:
            return start + hlen
        if bos_token_id is not None and hlen > 1 and hdr[0] == int(bos_token_id):
            if (
                start + hlen - 1 <= seq_len
                and [int(t) for t in row_ids[start : start + hlen - 1]] == hdr[1:]
            ):
                return start + hlen - 1
    if bos_token_id is not None and start < seq_len and int(row_ids[start]) == int(bos_token_id):
        return start + 1
    return start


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
    merged_extra: dict[str, Any] = {
        "cartridge_kind": CARTRIDGE_KIND,
        "weights_file": weights_filename,
        "base_model_fingerprint": base_model_fingerprint,
        "supported_outputs": list(CARTRIDGE_SUPPORTED_OUTPUTS),
        **(dict(extra) if extra else {}),
    }
    return write_bundle_manifest(
        bundle_dir,
        kind="cartridge",
        config_filename=config_filename,
        head_filename=weights_filename,
        eval_report_filename=eval_report_filename,
        split_manifest_sha256=split_manifest_sha256,
        base_model=base_model,
        base_model_revision=base_model_revision,
        tokenizer_fingerprint=tokenizer_fingerprint,
        extra=merged_extra,
    )


def verify_cartridge_bundle(
    bundle_dir: str | Path, *, include_bytes: bool = False
) -> dict[str, Any]:
    """Verify ``bundle_manifest.json`` and every cartridge file SHA-256 digest before loading."""
    return verify_bundle_manifest(
        bundle_dir, expected_kind="cartridge", include_bytes=include_bytes
    )


def _store_verified_entry(
    cache: dict[tuple[int, int, int | None], tuple[Any, Any, Any]],
    model: Any,
    cfg_obj: Any,
    tokenizer: Any,
) -> None:
    key = (id(model), id(cfg_obj), id(tokenizer) if tokenizer is not None else None)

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
            tok_holder = tokenizer
    if len(cache) >= 16 and key not in cache:
        cache.pop(next(iter(cache)), None)
    cache[key] = (m_ref, cfg_holder, tok_holder)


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
        return (
            str(val)
            if val in CARTRIDGE_INSERT_POSITIONS
            else ("system_start" if self.mode == "rl_expert" else "prepend")
        )

    @property
    def max_position_embeddings(self) -> int | None:
        text_map = (
            self.config.get("text_config")
            if isinstance(self.config.get("text_config"), Mapping)
            else {}
        )
        for key in ("max_position_embeddings", "n_positions", "seq_length"):
            for src in (self.config, text_map):
                val = positive_int(src.get(key))
                if val is not None:
                    return val
        return None

    def _is_verified_target(self, model: Any, tokenizer: Any = None) -> bool:
        cfg_obj = getattr(model, "config", None)
        key = (id(model), id(cfg_obj), id(tokenizer) if tokenizer is not None else None)
        entry = self._verified_targets.get(key)
        if entry is None:
            return False
        m_ref, cfg_h, tok_h = entry
        c_cfg = cfg_h() if isinstance(cfg_h, weakref.ReferenceType) else cfg_h
        c_tok = tok_h() if isinstance(tok_h, weakref.ReferenceType) else tok_h
        if (
            m_ref() is not model
            or c_cfg is not cfg_obj
            or (tokenizer is not None and c_tok is not tokenizer)
        ):
            self._verified_targets.pop(key, None)
            return False
        return True

    def _record_verified_target(self, model: Any, tokenizer: Any = None) -> None:
        if model is None:
            return
        cfg_obj = getattr(model, "config", None)
        _store_verified_entry(self._verified_targets, model, cfg_obj, tokenizer)
        if tokenizer is not None:
            _store_verified_entry(self._verified_targets, model, cfg_obj, None)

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
        import torch

        tensor = (
            self.prefix_embeddings
            if isinstance(self.prefix_embeddings, torch.Tensor)
            else torch.from_numpy(self.prefix_embeddings)
        )
        return (
            tensor.to(device=device, dtype=dtype)
            if (dtype is not None or device is not None)
            else tensor
        )

    def _verify_serving_target(self, model: Any, embed_hidden: int, tokenizer: Any) -> None:
        if embed_hidden != self.hidden_size:
            raise ContractMismatch(
                (
                    f"Cartridge hidden_size ({self.hidden_size}) does not match model "
                    f"embedding hidden_size ({embed_hidden})."
                ),
                errors=(
                    f"hidden_size mismatch: model={embed_hidden}, cartridge={self.hidden_size}",
                ),
            )
        if (
            self.mode == "rl_expert" or bool(self.config.get("composed"))
        ) and self.base_model_fingerprint is None:
            raise ContractMismatch(
                (
                    "RL-expert/composed cartridge is missing required base_model_fingerprint "
                    "(fail-closed serving verification)."
                ),
                errors=("missing base_model_fingerprint on rl_expert/composed cartridge",),
            )
        if self.base_model_fingerprint is not None:
            if not self._is_verified_target(model, tokenizer):
                if not (canonical_model_arch_fields(model) if hasattr(model, "config") else {}):
                    raise ContractMismatch(
                        (
                            "Cannot verify cartridge base_model_fingerprint: target model "
                            "lacks canonical config architecture fields."
                        ),
                        errors=("target model missing canonical config architecture fields",),
                    )
                self.verify_against_model(model, tokenizer=tokenizer)
        elif tokenizer is not None and self.config.get("tokenizer_fingerprint"):
            self.verify_against_model(None, tokenizer=tokenizer)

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
        """Inject soft-prompt embeddings at ``insert_position`` (``prepend`` or ``system_start``)."""
        import torch

        embed_layer = model.get_input_embeddings()
        if verify_model:
            self._verify_serving_target(model, int(embed_layer.weight.shape[-1]), tokenizer)
        tok_embeds = embed_layer(input_ids)
        batch_size = int(tok_embeds.shape[0])
        prefix = self.as_torch_tensor(dtype=tok_embeds.dtype, device=tok_embeds.device)
        k_len = int(prefix.shape[0])
        insert_pos = self.insert_position
        if attention_mask is None:
            eff_mask = torch.ones(
                (batch_size, int(tok_embeds.shape[1])), dtype=torch.long, device=tok_embeds.device
            )
            has_left_pad = False
        else:
            eff_mask = attention_mask.to(device=tok_embeds.device)
            has_left_pad = (
                bool((eff_mask[:, 0] == 0).any().item()) if eff_mask.shape[1] > 0 else False
            )

        prefix_mask = torch.ones((batch_size, k_len), dtype=eff_mask.dtype, device=eff_mask.device)
        if insert_pos == "prepend" and not has_left_pad:
            inputs_embeds = torch.cat(
                [prefix.unsqueeze(0).expand(batch_size, -1, -1), tok_embeds], dim=1
            )
            new_mask = torch.cat([prefix_mask, eff_mask], dim=1)
        else:
            sys_hdr = self.config.get("system_header_token_ids") or (
                detect_system_header_token_ids(tokenizer) if tokenizer is not None else None
            )
            bos_id = self.config.get("bos_token_id")
            if bos_id is None and tokenizer is not None:
                bos_id = getattr(tokenizer, "bos_token_id", None)
            if bos_id is None:
                bos_id = getattr(getattr(model, "config", None), "bos_token_id", None)
            bos_id = (
                (bos_id[0] if bos_id else None) if isinstance(bos_id, (list, tuple)) else bos_id
            )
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
            if len(set(ins_indices)) == 1:
                ins = ins_indices[0]
                inputs_embeds = torch.cat(
                    [
                        tok_embeds[:, :ins, :],
                        prefix.unsqueeze(0).expand(batch_size, -1, -1),
                        tok_embeds[:, ins:, :],
                    ],
                    dim=1,
                )
                new_mask = torch.cat([eff_mask[:, :ins], prefix_mask, eff_mask[:, ins:]], dim=1)
            else:
                one_mask = torch.ones((k_len,), dtype=eff_mask.dtype, device=eff_mask.device)
                inputs_embeds = torch.stack(
                    [
                        torch.cat([tok_embeds[b, :ins, :], prefix, tok_embeds[b, ins:, :]], dim=0)
                        for b, ins in enumerate(ins_indices)
                    ],
                    dim=0,
                )
                new_mask = torch.stack(
                    [
                        torch.cat([eff_mask[b, :ins], one_mask, eff_mask[b, ins:]], dim=0)
                        for b, ins in enumerate(ins_indices)
                    ],
                    dim=0,
                )

        if return_position_ids:
            return inputs_embeds, new_mask, (new_mask.long().cumsum(-1) - 1).clamp_min(0)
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
    config, weights_bytes, manifest_sha, manifest = load_verified_bundle_files(
        root,
        expected_kind="cartridge",
        config_filename=CARTRIDGE_CONFIG_FILENAME,
        weights_filename=CARTRIDGE_WEIGHTS_FILENAME,
        verify=verify,
    )
    if config.get("cartridge_kind") != CARTRIDGE_KIND:
        raise ContractMismatch(
            (
                f"Unsupported cartridge_kind {config.get('cartridge_kind')!r}; expected "
                f"{CARTRIDGE_KIND!r}."
            ),
            errors=(f"cartridge_kind mismatch: {config.get('cartridge_kind')!r}",),
        )
    manifest_fp = manifest.get("base_model_fingerprint") if isinstance(manifest, Mapping) else None
    if (
        verify
        and isinstance(manifest_fp, str)
        and manifest_fp.strip()
        and config.get("base_model_fingerprint") is not None
        and str(config.get("base_model_fingerprint")) != manifest_fp
    ):
        raise IntegrityError(
            (
                "base_model_fingerprint in cartridge_config.json ("
                f"{config.get('base_model_fingerprint')!r}) does not match "
                f"bundle_manifest.json ({manifest_fp!r})."
            )
        )
    _verify_cartridge_contract(
        config,
        expected_base_model=expected_base_model,
        expected_base_model_fingerprint=expected_base_model_fingerprint,
        model_or_config=model if model is not None else model_config,
        tokenizer=tokenizer,
        verify_contract=verify_contract,
    )
    tensors = load_safetensors_numpy(weights_bytes, name=CARTRIDGE_WEIGHTS_FILENAME)
    if "prefix_embeddings" not in tensors:
        raise IntegrityError(f"cartridge.safetensors in {root} is missing 'prefix_embeddings'.")
    arr = tensors["prefix_embeddings"]
    expected_shape = (int(config["num_prefix_tokens"]), int(config["hidden_size"]))
    if tuple(arr.shape) != expected_shape:
        raise IntegrityError(
            (
                f"cartridge.safetensors shape {tuple(arr.shape)} does not match config "
                f"{expected_shape}."
            )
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
