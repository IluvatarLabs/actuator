"""Model-agnostic input soft-prompt prefix Cartridge specialist workflow (context & CSPD RL experts).

- ``mode: "context"`` (default, ``K=64``, ``insert_position="prepend"``): forward Top-K KL
  distillation from the same frozen causal LM conditioned on ``context_text``.
- ``mode: "rl_expert"`` (CSPD, ``arXiv:2611.27376``, ``K=256``, ``insert_position="system_start"``):
  composable RL-expert soft-prompt distillation with length-normalized NLL and bidirectional
  Prefix-Robust Training so independently distilled prompts compose via ``[P_1; ...; P_N]``.

Zero top-level PyTorch imports: validation, fingerprinting, data normalization, bundle
verification, and Ship-Gate evaluation run purely in the Python standard library.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.adapters.specialist._cartridge_contract import (
    CARTRIDGE_ARTIFACT_KIND,
    CARTRIDGE_CONFIG_FILENAME,
    CARTRIDGE_EVAL_FILENAME,
    CARTRIDGE_INSERT_POSITIONS,
    CARTRIDGE_KIND,
    CARTRIDGE_MODES,
    CARTRIDGE_SUPPORTED_EXPORT_FORMATS,
    CARTRIDGE_SUPPORTED_OUTPUTS,
    CARTRIDGE_UNSUPPORTED_TARGETS,
    CARTRIDGE_WEIGHTS_FILENAME,
    DEFAULT_CARTRIDGE_MODEL,
    DEFAULT_LR,
    DEFAULT_MAX_SEQ_LEN,
    DEFAULT_MIN_EVAL_ITEMS,
    DEFAULT_NUM_PREFIX_TOKENS,
    DEFAULT_REPORT_FRACTION,
    DEFAULT_RL_EXPERT_PREFIX_TOKENS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    CartridgePrefix,
    _extract_hub_snapshot_commit,
    _find_insert_index,
    _is_immutable_commit_sha,
    _local_weights_identity_digest,
    _same_unpinned_model_source,
    _verify_cartridge_contract,
    canonical_model_arch_fields,
    compute_base_model_arch_fingerprint,
    compute_base_model_fingerprint,
    compute_live_model_weights_digest,
    compute_model_weights_digest,
    compute_tokenizer_fingerprint,
    detect_system_header_token_ids,
    extract_model_config_dict,
    load_cartridge_prefix,
    unsupported_cartridge_export_targets,
    verify_cartridge_bundle,
    write_cartridge_bundle_manifest,
)
from actuator.adapters.specialist._cartridge_cspd import (
    _base_cartridge_config_fields,
    _collect_backbone_metadata,
    _load_cartridge_backbone,
    _run_rl_expert_cspd,
    _save_cartridge_bundle,
)
from actuator.adapters.specialist._cartridge_data import (
    _align_teacher_and_base_logits,
    _check_context_budget,
    _connected_split_group_keys,
    _load_context_text,
    _resolve_cartridge_config,
    _resolve_cartridge_split,
    evaluate_cartridge_ship_gate,
    normalize_cartridge_rows,
    resolve_effective_cartridge_steps,
    top_k_kl_from_logits,
)
from actuator.adapters.specialist._common import release_torch_model
from actuator.errors import ActuatorRefusal

__all__ = [
    "CARTRIDGE_ARTIFACT_KIND",
    "CARTRIDGE_CONFIG_FILENAME",
    "CARTRIDGE_EVAL_FILENAME",
    "CARTRIDGE_INSERT_POSITIONS",
    "CARTRIDGE_KIND",
    "CARTRIDGE_MODES",
    "CARTRIDGE_SUPPORTED_EXPORT_FORMATS",
    "CARTRIDGE_SUPPORTED_OUTPUTS",
    "CARTRIDGE_UNSUPPORTED_TARGETS",
    "CARTRIDGE_WEIGHTS_FILENAME",
    "DEFAULT_CARTRIDGE_MODEL",
    "DEFAULT_RL_EXPERT_PREFIX_TOKENS",
    "CartridgePrefix",
    "_extract_hub_snapshot_commit",
    "_find_insert_index",
    "_is_immutable_commit_sha",
    "_local_weights_identity_digest",
    "_run_rl_expert_cspd",
    "_same_unpinned_model_source",
    "_verify_cartridge_contract",
    "canonical_model_arch_fields",
    "compute_base_model_arch_fingerprint",
    "compute_base_model_fingerprint",
    "compute_live_model_weights_digest",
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


def _compute_torch_top_k_kl(
    teacher_logits: Any, student_logits: Any, *, top_k: int, temperature: float
) -> Any:
    import torch
    import torch.nn.functional as F

    k = max(1, min(int(top_k), int(teacher_logits.shape[-1])))
    t_top_vals, t_top_idx = torch.topk(teacher_logits.float() / float(temperature), k=k, dim=-1)
    s_top_vals = torch.gather(student_logits.float() / float(temperature), dim=-1, index=t_top_idx)
    t_lp = F.log_softmax(t_top_vals, dim=-1)
    s_lp = F.log_softmax(s_top_vals, dim=-1)
    return torch.clamp(torch.sum(torch.exp(t_lp) * (t_lp - s_lp), dim=-1), min=0.0).mean()


def _teacher_target_logits(
    model: Any,
    ctx_ids: Sequence[int],
    q_ids: Sequence[int],
    a_ids: Sequence[int],
    *,
    max_seq_len: int,
    device: Any,
) -> Any:
    import torch

    max_ctx = max(1, max_seq_len - len(q_ids) - len(a_ids))
    full_ids = [*ctx_ids[:max_ctx], *q_ids, *a_ids]
    with torch.no_grad():
        out = model(input_ids=torch.tensor([full_ids], dtype=torch.long, device=device))
    n_t = len(a_ids)
    start = max(0, len(full_ids) - n_t - 1)
    end = len(full_ids) - 1 if len(full_ids) > n_t else len(full_ids)
    return out.logits[0, start:end, :].detach()


def _student_target_logits(
    model: Any,
    embed_layer: Any,
    prefix_master: Any,
    q_ids: Sequence[int],
    a_ids: Sequence[int],
    *,
    use_prefix: bool,
    device: Any,
    dtype: Any,
) -> Any:
    import torch

    tok_embeds = embed_layer(torch.tensor([[*q_ids, *a_ids]], dtype=torch.long, device=device))
    embeds = (
        torch.cat([prefix_master.to(dtype=dtype, device=device).unsqueeze(0), tok_embeds], dim=1)
        if use_prefix
        else tok_embeds
    )
    out = model(inputs_embeds=embeds)
    total_len = int(embeds.shape[1])
    n_t = len(a_ids)
    start = max(0, total_len - n_t - 1)
    end = total_len - 1 if total_len > n_t else total_len
    return out.logits[0, start:end, :]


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

    from actuator.adapters.specialist import SpecialistRunResult
    from actuator.eval.heldout import HeldoutScore

    started = time.perf_counter()
    cfg = _resolve_cartridge_config(recipe)
    if str(cfg.get("mode") or "context") == "rl_expert":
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
    num_prefix = int(cfg.get("num_prefix_tokens", DEFAULT_NUM_PREFIX_TOKENS))
    insert_pos = str(cfg.get("insert_position", "prepend"))
    top_k = int(cfg.get("top_k", DEFAULT_TOP_K))
    temperature = float(cfg.get("temperature", DEFAULT_TEMPERATURE))
    max_seq_len = int(cfg.get("max_seq_len", DEFAULT_MAX_SEQ_LEN))
    lr = float(
        cfg.get("lr")
        or getattr(getattr(recipe, "training", None), "learning_rate", None)
        or DEFAULT_LR
    )
    steps = resolve_effective_cartridge_steps(recipe)

    if num_prefix < 1:
        raise ActuatorRefusal(f"num_prefix_tokens must be >= 1, got {num_prefix!r}")
    if top_k < 1:
        raise ActuatorRefusal(f"top_k must be >= 1, got {top_k!r}")
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ActuatorRefusal(f"temperature must be > 0, got {temperature!r}")

    train_rows, report_rows, split_manifest, split_sha = _resolve_cartridge_split(
        norm_rows,
        heldout_rows,
        seed=seed,
        report_fraction=float(cfg.get("report_fraction", DEFAULT_REPORT_FRACTION)),
        eval_mode=eval_mode,
    )
    context_sha = hashlib.sha256(context_text.encode("utf-8")).hexdigest()
    model, tokenizer = (
        backbone_loader(model_id)
        if backbone_loader is not None
        else _load_cartridge_backbone(model_id)
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    meta = _collect_backbone_metadata(model, tokenizer, model_id)
    dev = meta["model_device"]
    dtype = meta["model_dtype"]
    embed_layer = meta["embed_layer"]

    ctx_ids = tokenizer.encode(context_text, add_special_tokens=False)
    if not ctx_ids:
        raise ActuatorRefusal("Cartridge context_text tokenized to 0 tokens.")
    init_ids = [ctx_ids[i % len(ctx_ids)] for i in range(num_prefix)]
    with torch.no_grad():
        init_tensor = (
            embed_layer(torch.tensor(init_ids, dtype=torch.long, device=dev))
            .detach()
            .clone()
            .to(torch.float32)
        )
    prefix_master = torch.nn.Parameter(init_tensor)
    optimizer = torch.optim.AdamW([prefix_master], lr=lr, weight_decay=0.0)

    def _encode_pair(row: Mapping[str, Any]) -> tuple[list[int], list[int]]:
        q_ids = (
            tokenizer.encode(row["prompt"] + "\n", add_special_tokens=False)
            if row["prompt"]
            else []
        )
        a_ids = tokenizer.encode(row["target"], add_special_tokens=False) or [ctx_ids[0]]
        budget = max(2, max_seq_len - num_prefix)
        q_ids = q_ids[: max(0, budget - 1)]
        return q_ids, a_ids[: max(1, budget - len(q_ids))]

    ctx_budget = _check_context_budget(
        len(ctx_ids),
        max_seq_len,
        [len(q) + len(a) for q, a in (_encode_pair(r) for r in (*train_rows, *report_rows))],
        strict_context=bool(cfg.get("strict_context", False)),
    )

    losses: list[float] = []
    for step in range(steps):
        q_ids, a_ids = _encode_pair(train_rows[step % len(train_rows)])
        t_logits = _teacher_target_logits(
            model, ctx_ids, q_ids, a_ids, max_seq_len=max_seq_len, device=dev
        )
        s_logits = _student_target_logits(
            model,
            embed_layer,
            prefix_master,
            q_ids,
            a_ids,
            use_prefix=True,
            device=dev,
            dtype=dtype,
        )
        n_cmp = min(int(t_logits.shape[0]), int(s_logits.shape[0]))
        loss = _compute_torch_top_k_kl(
            t_logits[-n_cmp:], s_logits[-n_cmp:], top_k=top_k, temperature=temperature
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([prefix_master], 1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu().item()))

    base_kls = []
    cart_kls = []
    eval_keys = []
    comp_keys = _connected_split_group_keys(report_rows) if report_rows else []
    if eval_mode != "none" and report_rows:
        with torch.no_grad():
            for row_idx, row in enumerate(report_rows):
                q_ids, a_ids = _encode_pair(row)
                t_logits = _teacher_target_logits(
                    model, ctx_ids, q_ids, a_ids, max_seq_len=max_seq_len, device=dev
                )
                b_logits = _student_target_logits(
                    model,
                    embed_layer,
                    prefix_master,
                    q_ids,
                    a_ids,
                    use_prefix=False,
                    device=dev,
                    dtype=dtype,
                )
                c_logits = _student_target_logits(
                    model,
                    embed_layer,
                    prefix_master,
                    q_ids,
                    a_ids,
                    use_prefix=True,
                    device=dev,
                    dtype=dtype,
                )
                t_b, b_cmp = _align_teacher_and_base_logits(
                    t_logits, b_logits, has_prompt=bool(q_ids)
                )
                n_c = min(int(t_logits.shape[0]), int(c_logits.shape[0]))
                base_kls.append(
                    float(
                        _compute_torch_top_k_kl(t_b, b_cmp, top_k=top_k, temperature=temperature)
                        .cpu()
                        .item()
                    )
                )
                cart_kls.append(
                    float(
                        _compute_torch_top_k_kl(
                            t_logits[-n_c:], c_logits[-n_c:], top_k=top_k, temperature=temperature
                        )
                        .cpu()
                        .item()
                    )
                )
                eval_keys.append(comp_keys[row_idx])

    gate = evaluate_cartridge_ship_gate(
        base_kls,
        cart_kls,
        group_keys=eval_keys if eval_keys else None,
        min_eval_items=int(cfg.get("min_eval_items", DEFAULT_MIN_EVAL_ITEMS)),
        strict_gate=bool(getattr(getattr(recipe, "eval", None), "strict_gate", False)),
    )
    config_doc = {
        **_base_cartridge_config_fields(
            meta,
            mode="context",
            insert_position=insert_pos,
            num_prefix_tokens=num_prefix,
            max_seq_len=max_seq_len,
        ),
        "top_k": top_k,
        "temperature": temperature,
        "context_sha256": context_sha,
        "context_token_count": ctx_budget["context_token_count"],
        "context_tokens_used": ctx_budget["context_tokens_used"],
        "context_truncated": ctx_budget["context_truncated"],
    }
    eval_report = {
        "kind": "cartridge",
        "mode": "context",
        "cartridge_kind": CARTRIDGE_KIND,
        "insert_position": insert_pos,
        "base_model": model_id,
        "base_model_fingerprint": meta["base_model_fp"],
        "split": split_manifest["counts"],
        "split_manifest_sha256": split_sha,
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
    bundle_dir, manifest_sha = _save_cartridge_bundle(
        output_dir,
        prefix_master,
        meta,
        split_manifest_sha=split_sha,
        config_doc=config_doc,
        eval_report=eval_report,
        manifest_extra={
            "mode": "context",
            "insert_position": insert_pos,
            "context_sha256": context_sha,
        },
    )
    release_torch_model(model)
    elapsed = time.perf_counter() - started
    mean_loss = (sum(losses) / len(losses)) if losses else None
    return SpecialistRunResult(
        kind="cartridge",
        output_dir=bundle_dir,
        bundle_dir=bundle_dir,
        bundle_manifest_sha256=manifest_sha,
        artifact_kind=CARTRIDGE_ARTIFACT_KIND,
        steps_completed=len(losses),
        train_loss=mean_loss,
        elapsed_seconds=elapsed,
        baseline_heldout=HeldoutScore(metric="top_k_kl", values=tuple(base_kls))
        if base_kls
        else None,
        trained_heldout=HeldoutScore(metric="top_k_kl", values=tuple(cart_kls))
        if cart_kls
        else None,
        eval_report=eval_report,
        training_summary={
            "method": "cartridge",
            "mode": "context",
            "cartridge_kind": CARTRIDGE_KIND,
            "insert_position": insert_pos,
            "base_model": model_id,
            "base_model_fingerprint": meta["base_model_fp"],
            "num_prefix_tokens": num_prefix,
            "top_k": top_k,
            "steps_completed": len(losses),
            "train_loss": mean_loss,
            "elapsed_seconds": round(elapsed, 3),
            "split": split_manifest["counts"],
            "bundle_manifest_sha256": manifest_sha,
        },
        ship_gate_summary=gate,
    )
