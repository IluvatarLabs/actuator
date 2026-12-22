"""Shared cartridge backbone loading, metadata/bundle saving, Muon optimizer, and introspection.

Zero top-level PyTorch imports.
"""

from __future__ import annotations

import inspect
import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.adapters.specialist._cartridge_contract import (
    CARTRIDGE_ARTIFACT_KIND,
    CARTRIDGE_CONFIG_FILENAME,
    CARTRIDGE_EVAL_FILENAME,
    CARTRIDGE_KIND,
    CARTRIDGE_SUPPORTED_OUTPUTS,
    CARTRIDGE_UNSUPPORTED_TARGETS,
    CARTRIDGE_WEIGHTS_FILENAME,
    _extract_hub_snapshot_commit,
    _resolve_writer_revision_and_digest,
    canonical_model_arch_fields,
    compute_base_model_fingerprint,
    compute_tokenizer_fingerprint,
    detect_system_header_token_ids,
    extract_model_config_dict,
    write_cartridge_bundle_manifest,
)
from actuator.adapters.specialist._common import write_json_file
from actuator.adapters.specialist.policy import sha256_json
from actuator.errors import ActuatorRefusal

logger = logging.getLogger(__name__)


def _load_cartridge_backbone(model_id: str) -> tuple[Any, Any]:
    """Load tokenizer + causal LM backbone, pinning Hub repo IDs via Actuator's snapshot resolver."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from actuator.adapters.trl.methods import HF_WEIGHTS, pinned_snapshot

    local_candidate = Path(model_id).expanduser()
    load_path = (
        str(local_candidate)
        if local_candidate.exists()
        else str(pinned_snapshot(model_id, HF_WEIGHTS))
    )
    pinned_sha = _extract_hub_snapshot_commit(load_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (
        torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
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


def _collect_backbone_metadata(model: Any, tokenizer: Any, model_id: str) -> dict[str, Any]:
    """Extract canonical embedding geometry, fingerprints, and token IDs for cartridge saving."""
    embed_layer = model.get_input_embeddings()
    embed_weight = embed_layer.weight
    raw_cfg = extract_model_config_dict(model)
    rev, source_id, w_digest, live_w_digest = _resolve_writer_revision_and_digest(
        model, raw_cfg, model_id
    )
    tok_fp = compute_tokenizer_fingerprint(tokenizer)
    arch_fields = canonical_model_arch_fields(raw_cfg)
    base_arch_fp = sha256_json(arch_fields)
    base_fp = compute_base_model_fingerprint(
        raw_cfg, tokenizer_fingerprint=tok_fp, base_model_revision=rev
    )
    bos_id = getattr(tokenizer, "bos_token_id", None)
    bos_id = raw_cfg.get("bos_token_id") if bos_id is None else bos_id
    bos_id = (bos_id[0] if bos_id else None) if isinstance(bos_id, (list, tuple)) else bos_id
    eos_id = getattr(tokenizer, "eos_token_id", None)
    eos_id = (eos_id[0] if eos_id else None) if isinstance(eos_id, (list, tuple)) else eos_id
    return {
        "model_id": model_id,
        "embed_layer": embed_layer,
        "model_device": embed_weight.device,
        "model_dtype": embed_weight.dtype,
        "hidden_size": int(embed_weight.shape[-1]),
        "base_model_revision": rev,
        "base_model_source_id": source_id,
        "base_model_weights_digest": w_digest,
        "base_model_live_weights_digest": live_w_digest,
        "tok_fp": tok_fp,
        "base_model_arch_fp": base_arch_fp,
        "base_model_fp": base_fp,
        "max_pos_emb": arch_fields.get("max_position_embeddings"),
        "sys_header_ids": detect_system_header_token_ids(tokenizer),
        "bos_id_int": int(bos_id)
        if isinstance(bos_id, int) and not isinstance(bos_id, bool)
        else None,
        "eos_id_int": int(eos_id)
        if isinstance(eos_id, int) and not isinstance(eos_id, bool)
        else None,
    }


def _base_cartridge_config_fields(
    meta: Mapping[str, Any],
    *,
    mode: str,
    insert_position: str,
    num_prefix_tokens: int,
    max_seq_len: int,
) -> dict[str, Any]:
    return {
        "format": CARTRIDGE_ARTIFACT_KIND,
        "format_version": 1,
        "cartridge_kind": CARTRIDGE_KIND,
        "mode": mode,
        "insert_position": insert_position,
        "base_model": meta["model_id"],
        "base_model_revision": meta["base_model_revision"],
        **(
            {"base_model_source_id": meta["base_model_source_id"]}
            if meta["base_model_source_id"]
            else {}
        ),
        **(
            {"base_model_weights_digest": meta["base_model_weights_digest"]}
            if meta["base_model_weights_digest"]
            else {}
        ),
        **(
            {"base_model_live_weights_digest": meta["base_model_live_weights_digest"]}
            if meta["base_model_live_weights_digest"]
            else {}
        ),
        "tokenizer_fingerprint": meta["tok_fp"],
        "base_model_arch_fingerprint": meta["base_model_arch_fp"],
        "base_model_fingerprint": meta["base_model_fp"],
        "num_prefix_tokens": num_prefix_tokens,
        "hidden_size": meta["hidden_size"],
        "master_dtype": "float32",
        "forward_dtype": str(meta["model_dtype"]).replace("torch.", ""),
        "max_seq_len": max_seq_len,
        **(
            {"max_position_embeddings": int(meta["max_pos_emb"])}
            if isinstance(meta["max_pos_emb"], int)
            else {}
        ),
        **({"system_header_token_ids": meta["sys_header_ids"]} if meta["sys_header_ids"] else {}),
        **({"bos_token_id": meta["bos_id_int"]} if meta["bos_id_int"] is not None else {}),
        "weights_file": CARTRIDGE_WEIGHTS_FILENAME,
        "supported_outputs": list(CARTRIDGE_SUPPORTED_OUTPUTS),
        "unsupported_targets": list(CARTRIDGE_UNSUPPORTED_TARGETS),
    }


def _save_cartridge_bundle(
    output_dir: Path,
    prefix_master: Any,
    meta: Mapping[str, Any],
    *,
    split_manifest_sha: str,
    config_doc: Mapping[str, Any],
    eval_report: Mapping[str, Any],
    manifest_extra: Mapping[str, Any],
) -> tuple[Path, str]:
    import torch
    from safetensors import torch as st_torch

    bundle_dir = Path(output_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    prefix_cpu = prefix_master.detach().cpu().to(torch.float32).contiguous()
    st_torch.save_file(
        {"prefix_embeddings": prefix_cpu}, str(bundle_dir / CARTRIDGE_WEIGHTS_FILENAME)
    )
    write_json_file(bundle_dir / CARTRIDGE_CONFIG_FILENAME, config_doc)
    write_json_file(bundle_dir / CARTRIDGE_EVAL_FILENAME, eval_report)
    _, manifest_sha = write_cartridge_bundle_manifest(
        bundle_dir,
        split_manifest_sha256=split_manifest_sha,
        base_model=str(meta["model_id"]),
        base_model_revision=meta["base_model_revision"],
        tokenizer_fingerprint=meta["tok_fp"],
        base_model_fingerprint=meta["base_model_fp"],
        extra=manifest_extra,
    )
    return bundle_dir, manifest_sha


def _newton_schulz_5(grad_2d: Any, *, steps: int = 5, eps: float = 1e-7) -> Any:
    """5-step Newton-Schulz orthogonalization for 2D Muon updates on soft-prompt matrices."""
    import torch

    a = 3.4445
    b = -4.7750
    c = 2.0315
    x = (
        grad_2d.to(torch.bfloat16)
        if (grad_2d.is_cuda and torch.cuda.is_bf16_supported())
        else grad_2d.float()
    )
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (x.norm() + eps)
    for _ in range(steps):
        a_mat = x @ x.T
        x = a * x + (b * a_mat + c * (a_mat @ a_mat)) @ x
    return (x.T if transposed else x).to(grad_2d.dtype)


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
    warmup = int(round(total_steps * max(0.0, min(0.5, warmup_ratio))))
    if warmup > 0 and step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    progress = max(0.0, min(1.0, float(step - warmup) / float(max(1, total_steps - warmup))))
    return base_lr * 0.1 + 0.5 * (base_lr * 0.9) * (1.0 + math.cos(math.pi * progress))


def _backbone_supports_logits_to_keep(backbone: Any) -> bool:
    fwd = getattr(backbone, "forward", None)
    if not callable(fwd):
        return False
    seen: set[int] = set()
    cur: Any = fwd
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        try:
            if "logits_to_keep" in inspect.signature(cur).parameters:
                return True
        except (TypeError, ValueError):
            pass
        cur = getattr(cur, "__wrapped__", None)
    return False


def _backbone_has_custom_logit_transform(backbone_or_cfg: Any) -> bool:
    """Return True when the model applies post-lm_head logit softcapping, scaling, or clipping."""
    cfg = getattr(backbone_or_cfg, "config", backbone_or_cfg)
    if cfg is None:
        return False
    configs: list[Any] = [cfg]
    if hasattr(cfg, "get_text_config") and callable(cfg.get_text_config):
        try:
            tcfg = cfg.get_text_config()
            if tcfg is not None and tcfg is not cfg:
                configs.append(tcfg)
        except (TypeError, ValueError, AttributeError) as exc:
            logger.debug("get_text_config() probe skipped: %s", exc)
    raw_tcfg = getattr(cfg, "text_config", None)
    if raw_tcfg is not None and raw_tcfg not in configs:
        configs.append(raw_tcfg)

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
                except (TypeError, ValueError, AttributeError) as exc:
                    logger.debug("config.to_dict() probe skipped: %s", exc)
            try:
                items.update({str(k): v for k, v in vars(c).items() if not str(k).startswith("_")})
            except TypeError:
                pass
            for k in (
                "final_logit_softcapping",
                "logits_soft_cap",
                "logit_scale",
                "logits_scaling",
            ):
                if k not in items and hasattr(c, k):
                    items[k] = getattr(c, k)
        for key, val in items.items():
            low = key.lower()
            if "logit" not in low or val is None or val is False:
                continue
            if "cap" in low or "clip" in low:
                if (
                    not isinstance(val, (int, float))
                    or not math.isfinite(float(val))
                    or abs(float(val)) > 1e-9
                ):
                    return True
            elif "scal" in low:
                try:
                    fval = float(val)
                    if not math.isfinite(fval) or abs(fval - 1.0) > 1e-9:
                        return True
                except (TypeError, ValueError):
                    return True
    return False


def _compute_common_causal_span(
    p_ids_full: Sequence[int], r_ids_full: Sequence[int], ins_idx: int, *, tok_budget: int
) -> tuple[list[int], list[int], int]:
    """Compute one deterministic causal ``(prompt_ids, response_ids, eff_ins)`` within ``tok_budget``."""
    if tok_budget < 2:
        raise ActuatorRefusal(
            (
                f"Available token budget ({tok_budget}) is too small to fit a causal "
                "prompt+response span (need at least 2 tokens after soft-prompt prefix)."
            ),
            code="context_budget_exceeded",
        )
    if not r_ids_full:
        raise ActuatorRefusal("Cartridge example has 0 response tokens.", code="invalid_argument")
    if ins_idx >= tok_budget:
        raise ActuatorRefusal(
            (
                f"Soft-prompt insert index ({ins_idx}) exceeds available token budget ("
                f"{tok_budget}); increase transform.cartridge.max_seq_len or reduce "
                "num_prefix_tokens."
            ),
            code="context_budget_exceeded",
        )
    p_ids = list(p_ids_full[: max(ins_idx, tok_budget - 1)])
    rem_for_r = tok_budget - len(p_ids)
    if rem_for_r < 1:
        raise ActuatorRefusal(
            (
                f"No feasible response token span inside token budget ({tok_budget}) for "
                f"prompt length {len(p_ids_full)}; increase transform.cartridge.max_seq_len "
                "or reduce num_prefix_tokens."
            ),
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
