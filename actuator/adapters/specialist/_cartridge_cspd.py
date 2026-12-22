"""CSPD RL-expert soft-prompt distillation trainer and shared cartridge backbone/bundle helpers.

Zero top-level PyTorch imports.
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.adapters.specialist._cartridge_contract import (
    CARTRIDGE_ARTIFACT_KIND,
    CARTRIDGE_KIND,
    DEFAULT_CARTRIDGE_MODEL,
    DEFAULT_LR,
    DEFAULT_MIN_EVAL_ITEMS,
    DEFAULT_PREFIX_ROBUST_MAX_TOKENS,
    DEFAULT_PREFIX_ROBUST_PROB,
    DEFAULT_REPORT_FRACTION,
    DEFAULT_RL_EXPERT_LR,
    DEFAULT_RL_EXPERT_MAX_SEQ_LEN,
    DEFAULT_RL_EXPERT_PREFIX_TOKENS,
    _find_insert_index,
)
from actuator.adapters.specialist._cartridge_cspd_backbone import (
    _MuonSoftPromptOptimizer,
    _backbone_has_custom_logit_transform,
    _backbone_supports_logits_to_keep,
    _base_cartridge_config_fields,
    _collect_backbone_metadata,
    _compute_common_causal_span,
    _cosine_lr,
    _forward_backbone_embeds,
    _load_cartridge_backbone,
    _newton_schulz_5 as _newton_schulz_5,
    _save_cartridge_bundle,
)
from actuator.adapters.specialist._cartridge_data import (
    _TeacherGenOpts,
    _connected_split_group_keys,
    _fill_missing_teacher_targets,
    _format_rl_expert_prompt,
    _read_jsonl_or_json_rows,
    _reconcile_teacher_completions_cache,
    _resolve_cartridge_split,
    evaluate_cartridge_ship_gate,
    normalize_cartridge_rows,
    resolve_effective_cartridge_steps,
)
from actuator.adapters.specialist._common import release_torch_model
from actuator.errors import ActuatorRefusal

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CSPD Batch Loss & Runner Helpers
# ---------------------------------------------------------------------------


@dataclass
class _CSPDRunContext:
    model: Any
    meta: Mapping[str, Any]
    prefix_master: Any
    num_prefix_tokens: int
    max_seq_len: int
    prefix_robust_prob: float
    prefix_robust_max_tokens: int
    domain_prompt_pools: list[list[int]]
    train_split_keys: list[str]
    rng: random.Random
    has_custom_logits: bool
    supports_logits_to_keep: bool


def _sample_same_domain_prefix(
    ctx: _CSPDRunContext, exclude_idx: int, target_len: int
) -> list[int]:
    if target_len < 1:
        return []
    ex_key = ctx.train_split_keys[exclude_idx]
    candidates = [
        j
        for j, cand in enumerate(ctx.domain_prompt_pools)
        if j != exclude_idx and ctx.train_split_keys[j] != ex_key and cand
    ]
    if not candidates:
        return []
    collected: list[int] = []
    while len(collected) < target_len:
        cand = ctx.domain_prompt_pools[candidates[ctx.rng.randrange(0, len(candidates))]]
        start_off = ctx.rng.randrange(0, max(1, len(cand))) if len(cand) > target_len else 0
        collected.extend(cand[start_off:])
    return collected[:target_len]


def _build_cspd_batch_tensors(
    ctx: _CSPDRunContext,
    batch_indices: Sequence[int],
    encoded_pool: Sequence[tuple[list[int], list[int], int]],
    *,
    use_prefix: bool,
    allow_robust: bool,
    fixed_tok_budget: int | None = None,
) -> tuple[Any, Any, Any, int]:
    import torch

    dev = ctx.meta["model_device"]
    dtype = ctx.meta["model_dtype"]
    embed_layer = ctx.meta["embed_layer"]
    hidden_size = int(ctx.meta["hidden_size"])
    pref = ctx.prefix_master.to(dtype=dtype, device=dev) if use_prefix else None
    seq_embeds = []
    seq_labels = []
    seq_lens = []
    robust_cnt = 0

    for ex_idx in batch_indices:
        p_full, r_full, ins_idx = encoded_pool[ex_idx]
        rob_before: list[int] = []
        rob_after: list[int] = []
        eff_cap = min(
            ctx.prefix_robust_max_tokens,
            ctx.max_seq_len - (ctx.num_prefix_tokens if use_prefix else 0) - max(2, ins_idx + 1),
        )
        if (
            allow_robust
            and use_prefix
            and ctx.prefix_robust_prob > 0.0
            and eff_cap >= 1
            and ctx.rng.random() < ctx.prefix_robust_prob
        ):
            r_len = ctx.rng.randint(1, eff_cap)
            roll = ctx.rng.random()
            if roll < 0.40:
                rob_before = _sample_same_domain_prefix(ctx, ex_idx, r_len)
            elif roll < 0.80:
                rob_after = _sample_same_domain_prefix(ctx, ex_idx, r_len)
            else:
                split_k = ctx.rng.randint(1, r_len) if r_len > 1 else 1
                rob_before = _sample_same_domain_prefix(ctx, ex_idx, split_k)
                if r_len - split_k > 0:
                    rob_after = _sample_same_domain_prefix(ctx, ex_idx, r_len - split_k)
            if rob_before or rob_after:
                robust_cnt += 1

        extra_len = (ctx.num_prefix_tokens if use_prefix else 0) + len(rob_before) + len(rob_after)
        tok_budget = (
            fixed_tok_budget if fixed_tok_budget is not None else (ctx.max_seq_len - extra_len)
        )
        p_ids, r_ids, eff_ins = _compute_common_causal_span(
            p_full, r_full, ins_idx, tok_budget=tok_budget
        )
        full_toks = p_ids + r_ids
        with torch.no_grad():
            tok_emb = embed_layer(torch.tensor(full_toks, dtype=torch.long, device=dev))
            rb_emb = (
                embed_layer(torch.tensor(rob_before, dtype=torch.long, device=dev))
                if rob_before
                else None
            )
            ra_emb = (
                embed_layer(torch.tensor(rob_after, dtype=torch.long, device=dev))
                if rob_after
                else None
            )

        parts = [
            *([tok_emb[:eff_ins]] if eff_ins > 0 else []),
            *([rb_emb] if rb_emb is not None else []),
            *([pref] if pref is not None else []),
            *([ra_emb] if ra_emb is not None else []),
            *([tok_emb[eff_ins:]] if eff_ins < len(full_toks) else []),
        ]
        row_emb = torch.cat(parts, dim=0)
        seq_embeds.append(row_emb)
        seq_labels.append(([-100] * (len(p_ids) + extra_len)) + list(r_ids))
        seq_lens.append(int(row_emb.shape[0]))

    max_t = max(seq_lens)
    bsz = len(seq_embeds)
    batch_embeds = torch.zeros((bsz, max_t, hidden_size), dtype=dtype, device=dev)
    batch_mask = torch.zeros((bsz, max_t), dtype=torch.long, device=dev)
    batch_labels = torch.full((bsz, max_t), -100, dtype=torch.long, device=dev)
    for b, (emb, lbls, slen) in enumerate(zip(seq_embeds, seq_labels, seq_lens, strict=True)):
        batch_embeds[b, :slen] = emb
        batch_mask[b, :slen] = 1
        batch_labels[b, :slen] = torch.tensor(lbls, dtype=torch.long, device=dev)
    return batch_embeds, batch_mask, batch_labels, robust_cnt


def _cspd_batch_loss(
    ctx: _CSPDRunContext,
    batch_indices: Sequence[int],
    encoded_pool: Sequence[tuple[list[int], list[int], int]],
    *,
    use_prefix: bool,
    allow_robust: bool,
    fixed_tok_budget: int | None = None,
) -> tuple[Any, list[float], int]:
    import torch
    import torch.nn.functional as F

    batch_embeds, batch_mask, batch_labels, robust_cnt = _build_cspd_batch_tensors(
        ctx,
        batch_indices,
        encoded_pool,
        use_prefix=use_prefix,
        allow_robust=allow_robust,
        fixed_tok_budget=fixed_tok_budget,
    )
    max_t = int(batch_embeds.shape[1])
    bsz = int(batch_embeds.shape[0])
    batch_pos = (batch_mask.long().cumsum(-1) - 1).clamp_min(0)
    shift_labels = batch_labels[:, 1:]
    valid_any = (shift_labels != -100).nonzero(as_tuple=False)
    if valid_any.numel() == 0:
        return (ctx.prefix_master * 0.0).sum(), [], robust_cnt

    shift_hidden = shift_logits = lm_head = None
    logit_offset = 0
    if ctx.supports_logits_to_keep:
        min_pos = int(valid_any[:, 1].min().item())
        cand_keep = max_t - min_pos
        keep_n = cand_keep if 1 <= cand_keep < max_t else None
        out = _forward_backbone_embeds(
            ctx.model,
            batch_embeds,
            attention_mask=batch_mask,
            position_ids=batch_pos,
            logits_to_keep=keep_n,
        )
        shift_logits = out.logits[:, :-1, :]
        logit_offset = min_pos if (keep_n is not None and int(out.logits.shape[1]) == keep_n) else 0
    else:
        inner = getattr(ctx.model, "model", None) or getattr(ctx.model, "transformer", None)
        lm_head = (
            ctx.model.get_output_embeddings()
            if hasattr(ctx.model, "get_output_embeddings")
            else None
        )
        if (
            inner is not None
            and lm_head is not None
            and not ctx.has_custom_logits
            and hasattr(inner, "forward")
        ):
            try:
                inner_out = _forward_backbone_embeds(
                    inner, batch_embeds, attention_mask=batch_mask, position_ids=batch_pos
                )
                last_h = getattr(inner_out, "last_hidden_state", None)
                last_h = (
                    inner_out[0]
                    if (last_h is None and isinstance(inner_out, tuple) and inner_out)
                    else last_h
                )
                if last_h is not None:
                    shift_hidden = last_h[:, :-1, :]
            except (TypeError, ValueError, AttributeError, RuntimeError) as exc:
                logger.debug(
                    "sliced inner-decoder forward fallback for %s: %s",
                    type(ctx.model).__name__,
                    exc,
                )
        if shift_hidden is None:
            shift_logits = _forward_backbone_embeds(
                ctx.model, batch_embeds, attention_mask=batch_mask, position_ids=batch_pos
            ).logits[:, :-1, :]

    per_ex_tensors = []
    per_ex_scalars = []
    for b in range(bsz):
        valid_pos = (shift_labels[b] != -100).nonzero(as_tuple=False).squeeze(-1)
        if valid_pos.numel() == 0:
            continue
        b_logits = (
            lm_head(shift_hidden[b, valid_pos, :]).float()
            if shift_hidden is not None
            else shift_logits[b, valid_pos - logit_offset, :].float()
        )
        ex_loss = F.cross_entropy(b_logits, shift_labels[b, valid_pos], reduction="mean")
        per_ex_tensors.append(ex_loss)
        per_ex_scalars.append(float(ex_loss.detach().cpu().item()))
    if not per_ex_tensors:
        return (ctx.prefix_master * 0.0).sum(), per_ex_scalars, robust_cnt
    return torch.stack(per_ex_tensors).mean(), per_ex_scalars, robust_cnt


def _prepare_cspd_datasets(
    rows: Sequence[Mapping[str, Any]],
    heldout_rows: Sequence[Mapping[str, Any]] | None,
    *,
    cfg: Mapping[str, Any],
    model_id: str,
    run_dir: Path,
    eval_mode: str,
    opts: _TeacherGenOpts,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], str]:
    teacher_model = str(cfg["teacher_model"]) if cfg.get("teacher_model") else None
    cached_rows = (
        _read_jsonl_or_json_rows(Path(str(cfg["teacher_completions_path"])).expanduser())
        if cfg.get("teacher_completions_path")
        else None
    )
    if cached_rows is not None and rows:
        norm_rows = _reconcile_teacher_completions_cache(
            rows, cached_rows, allow_missing_target=bool(teacher_model)
        )
    elif cached_rows is not None:
        norm_rows = normalize_cartridge_rows(cached_rows, allow_missing_target=bool(teacher_model))
    else:
        norm_rows = normalize_cartridge_rows(list(rows), allow_missing_target=bool(teacher_model))
    norm_rows = _fill_missing_teacher_targets(
        norm_rows,
        teacher_model=teacher_model,
        base_model_id=model_id,
        run_dir=run_dir,
        opts=opts,
        cache_filename="teacher_completions.jsonl",
    )
    if not norm_rows:
        raise ActuatorRefusal("Teacher model generated 0 non-empty completions for CSPD.")

    def _prep_heldout(h_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        norm_h = (
            _reconcile_teacher_completions_cache(
                h_rows, cached_rows, allow_missing_target=bool(teacher_model)
            )
            if cached_rows is not None
            else normalize_cartridge_rows(h_rows, allow_missing_target=bool(teacher_model))
        )
        h_opts = _TeacherGenOpts(
            opts.system_prompt,
            opts.enable_thinking,
            opts.max_completion_tokens,
            opts.temperature,
            opts.batch_size,
            opts.seed + 1,
        )
        return _fill_missing_teacher_targets(
            norm_h,
            teacher_model=teacher_model,
            base_model_id=model_id,
            run_dir=run_dir,
            opts=h_opts,
            cache_filename="teacher_completions_heldout.jsonl",
        )

    return _resolve_cartridge_split(
        norm_rows,
        heldout_rows,
        seed=opts.seed,
        report_fraction=float(cfg.get("report_fraction", DEFAULT_REPORT_FRACTION)),
        eval_mode=eval_mode,
        prepare_heldout=_prep_heldout,
    )


def _encode_cspd_example(
    tokenizer: Any,
    row: Mapping[str, Any],
    *,
    system_prompt: str | None,
    enable_thinking: bool,
    insert_position: str,
    meta: Mapping[str, Any],
) -> tuple[list[int], list[int], int]:
    p_ids = _format_rl_expert_prompt(
        tokenizer, row, system_prompt=system_prompt, enable_thinking=enable_thinking
    )
    if not p_ids:
        raise ActuatorRefusal(
            (
                "mode: rl_expert requires non-empty prompts on every row (text-only rows "
                "without a prompt cannot be used for CSPD RL-expert distillation)."
            ),
            code="invalid_argument",
        )
    r_ids = [int(t) for t in tokenizer.encode(str(row["target"]), add_special_tokens=False)]
    eos_id = meta["eos_id_int"]
    if eos_id is not None and (not r_ids or r_ids[-1] != eos_id):
        r_ids.append(eos_id)
    if not r_ids:
        r_ids = [eos_id if eos_id is not None else 0]
    ins_idx = _find_insert_index(
        p_ids,
        None,
        insert_position=insert_position,
        system_header_token_ids=meta["sys_header_ids"],
        bos_token_id=meta["bos_id_int"],
    )
    return p_ids, r_ids, ins_idx


def _train_cspd_loop(
    ctx: _CSPDRunContext,
    train_encoded: Sequence[tuple[list[int], list[int], int]],
    *,
    steps: int,
    lr: float,
    warmup_ratio: float,
    weight_decay: float,
    opt_name: str,
    batch_size: int,
    grad_accum_steps: int,
    verbose: bool,
) -> tuple[list[float], int, int]:
    import torch

    optimizer: Any = (
        _MuonSoftPromptOptimizer(ctx.prefix_master, lr=lr, weight_decay=weight_decay)
        if opt_name == "muon"
        else torch.optim.AdamW([ctx.prefix_master], lr=lr, weight_decay=weight_decay)
    )
    losses = []
    rob_steps = 0
    rob_examples = 0
    order = list(range(len(train_encoded)))
    cursor = 0
    ctx.rng.shuffle(order)

    def _next_indices(n: int) -> list[int]:
        nonlocal cursor
        picked: list[int] = []
        while len(picked) < n:
            if cursor >= len(order):
                ctx.rng.shuffle(order)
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
        step_scalars = []
        step_rob = False
        for _ in range(grad_accum_steps):
            mb_loss, ex_vals, mb_rob = _cspd_batch_loss(
                ctx, _next_indices(batch_size), train_encoded, use_prefix=True, allow_robust=True
            )
            (mb_loss / float(grad_accum_steps)).backward()
            step_scalars.extend(ex_vals)
            if mb_rob > 0:
                step_rob = True
                rob_examples += mb_rob
        torch.nn.utils.clip_grad_norm_([ctx.prefix_master], 1.0)
        optimizer.step()
        if step_scalars:
            losses.append(sum(step_scalars) / len(step_scalars))
        if step_rob:
            rob_steps += 1
        if verbose and losses and ((step + 1) % 25 == 0 or step == 0 or (step + 1) == steps):
            print(
                f"[cspd] step {step + 1}/{steps} loss={losses[-1]:.4f} lr={cur_lr:.2e}", flush=True
            )
    return losses, rob_steps, rob_examples


def _eval_cspd_heldout(
    ctx: _CSPDRunContext,
    report_rows: Sequence[Mapping[str, Any]],
    report_encoded: Sequence[tuple[list[int], list[int], int]],
    *,
    eval_tok_budget: int,
    batch_size: int,
    eval_mode: str,
    min_eval_items: int,
    strict_gate: bool,
) -> tuple[list[float], list[float], dict[str, Any]]:
    import torch

    torch.nn.Module.train(ctx.model, False)
    base_nlls = []
    cart_nlls = []
    eval_keys = []
    comp_keys = _connected_split_group_keys(report_rows) if report_rows else []
    if eval_mode != "none" and report_encoded:
        with torch.no_grad():
            for start in range(0, len(report_encoded), batch_size):
                idxs = list(range(start, min(start + batch_size, len(report_encoded))))
                _, b_vals, _ = _cspd_batch_loss(
                    ctx,
                    idxs,
                    report_encoded,
                    use_prefix=False,
                    allow_robust=False,
                    fixed_tok_budget=eval_tok_budget,
                )
                _, c_vals, _ = _cspd_batch_loss(
                    ctx,
                    idxs,
                    report_encoded,
                    use_prefix=True,
                    allow_robust=False,
                    fixed_tok_budget=eval_tok_budget,
                )
                base_nlls.extend(b_vals)
                cart_nlls.extend(c_vals)
                eval_keys.extend(comp_keys[i] for i in idxs)

    gate = evaluate_cartridge_ship_gate(
        base_nlls,
        cart_nlls,
        group_keys=eval_keys if eval_keys else None,
        min_eval_items=min_eval_items,
        strict_gate=strict_gate,
    )
    if (
        eval_mode != "none"
        and report_rows
        and (len(base_nlls) != len(report_rows) or len(cart_nlls) != len(report_rows))
    ):
        gate.update(
            certified=False,
            verdict="inconclusive",
            status="inconclusive",
            blocks_export=bool(strict_gate),
            reason=(
                f"Incomplete held-out evaluation: scored {min(len(base_nlls), len(cart_nlls))}"
                f"/{len(report_rows)} row(s); certification requires scoring every held-out "
                "row."
            ),
        )
    gate.update(
        metric="length_normalized_nll",
        base_nll=gate["base_kl"],
        cartridge_nll=gate["cartridge_kl"],
        nll_reduction=gate["kl_reduction"],
        nll_reduction_pct=gate["kl_reduction_pct"],
    )
    if isinstance(gate.get("reason"), str):
        gate["reason"] = (
            gate["reason"]
            .replace("Top-K KL", "length-normalized NLL")
            .replace("base_kl=", "base_nll=")
            .replace("cartridge_kl=", "cartridge_nll=")
        )
    return base_nlls, cart_nlls, gate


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

    from actuator.adapters.specialist import SpecialistRunResult
    from actuator.eval.heldout import HeldoutScore

    model_id = str(getattr(recipe, "model", None) or DEFAULT_CARTRIDGE_MODEL)
    seed = int(getattr(getattr(recipe, "run", None), "seed", 42) or 42)
    num_prefix = int(cfg.get("num_prefix_tokens", DEFAULT_RL_EXPERT_PREFIX_TOKENS))
    insert_pos = str(cfg.get("insert_position", "system_start"))
    rob_prob = float(cfg.get("prefix_robust_prob", DEFAULT_PREFIX_ROBUST_PROB))
    rob_max = int(cfg.get("prefix_robust_max_tokens", DEFAULT_PREFIX_ROBUST_MAX_TOKENS))
    max_seq_len = int(cfg.get("max_seq_len", DEFAULT_RL_EXPERT_MAX_SEQ_LEN))
    batch_size = max(1, int(cfg.get("batch_size", 4)))
    opt_name = str(cfg.get("optimizer", "adamw")).strip().lower()
    sys_prompt = (
        cfg.get("system_prompt").strip() or None
        if isinstance(cfg.get("system_prompt"), str)
        else None
    )
    enable_thinking = bool(cfg.get("enable_thinking", False))

    if num_prefix < 1:
        raise ActuatorRefusal(f"num_prefix_tokens must be >= 1, got {num_prefix!r}")
    if max_seq_len - num_prefix < 2:
        raise ActuatorRefusal(
            (
                f"transform.cartridge.max_seq_len ({max_seq_len}) must exceed "
                f"num_prefix_tokens ({num_prefix}) by at least 2 tokens."
            ),
            code="context_budget_exceeded",
        )
    if not (0.0 <= rob_prob <= 1.0):
        raise ActuatorRefusal(f"prefix_robust_prob must be in [0, 1], got {rob_prob!r}")
    if rob_max < 1:
        raise ActuatorRefusal(f"prefix_robust_max_tokens must be >= 1, got {rob_max!r}")

    opts = _TeacherGenOpts(
        sys_prompt,
        enable_thinking,
        int(cfg.get("max_completion_tokens", 1024)),
        float(cfg.get("temperature", 0.0)),
        batch_size,
        seed,
    )
    train_rows, report_rows, split_manifest, split_sha = _prepare_cspd_datasets(
        rows,
        heldout_rows,
        cfg=cfg,
        model_id=model_id,
        run_dir=run_dir,
        eval_mode=eval_mode,
        opts=opts,
    )
    model, tokenizer = (
        backbone_loader(model_id)
        if backbone_loader is not None
        else _load_cartridge_backbone(model_id)
    )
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
        except (TypeError, ValueError, AttributeError, RuntimeError) as exc:
            logger.debug("gradient checkpointing unavailable on %s: %s", type(model).__name__, exc)

    meta = _collect_backbone_metadata(model, tokenizer, model_id)
    train_encoded = [
        _encode_cspd_example(
            tokenizer,
            r,
            system_prompt=sys_prompt,
            enable_thinking=enable_thinking,
            insert_position=insert_pos,
            meta=meta,
        )
        for r in train_rows
    ]
    eval_tok_budget = max_seq_len - num_prefix
    report_encoded = [
        _compute_common_causal_span(
            *_encode_cspd_example(
                tokenizer,
                r,
                system_prompt=sys_prompt,
                enable_thinking=enable_thinking,
                insert_position=insert_pos,
                meta=meta,
            ),
            tok_budget=eval_tok_budget,
        )
        for r in report_rows
    ]

    rng = random.Random(seed)
    domain_pools = [
        list(p_ids[ins:] if ins < len(p_ids) else p_ids) for p_ids, _, ins in train_encoded
    ]
    flat_toks = [tok for seq in domain_pools for tok in seq] or [
        rng.randrange(0, int(meta["embed_layer"].weight.shape[0])) for _ in range(num_prefix)
    ]
    init_ids = [flat_toks[rng.randrange(0, len(flat_toks))] for _ in range(num_prefix)]
    with torch.no_grad():
        init_tensor = (
            meta["embed_layer"](
                torch.tensor(init_ids, dtype=torch.long, device=meta["model_device"])
            )
            .detach()
            .clone()
            .to(torch.float32)
        )
    prefix_master = torch.nn.Parameter(init_tensor)

    ctx = _CSPDRunContext(
        model=model,
        meta=meta,
        prefix_master=prefix_master,
        num_prefix_tokens=num_prefix,
        max_seq_len=max_seq_len,
        prefix_robust_prob=rob_prob,
        prefix_robust_max_tokens=rob_max,
        domain_prompt_pools=domain_pools,
        train_split_keys=_connected_split_group_keys(train_rows),
        rng=rng,
        has_custom_logits=_backbone_has_custom_logit_transform(model),
        supports_logits_to_keep=_backbone_supports_logits_to_keep(model),
    )
    if gc_enabled:
        torch.nn.Module.train(model, True)
        for mod in model.modules():
            if isinstance(mod, torch.nn.modules.dropout._DropoutNd):
                mod.eval()

    default_lr = DEFAULT_RL_EXPERT_LR if opt_name == "muon" else DEFAULT_LR
    lr = float(
        cfg.get("lr")
        or getattr(getattr(recipe, "training", None), "learning_rate", None)
        or default_lr
    )
    losses, rob_steps, rob_examples = _train_cspd_loop(
        ctx,
        train_encoded,
        steps=resolve_effective_cartridge_steps(recipe),
        lr=lr,
        warmup_ratio=float(cfg.get("warmup_ratio", 0.05)),
        weight_decay=float(cfg.get("weight_decay", 0.0)),
        opt_name=opt_name,
        batch_size=batch_size,
        grad_accum_steps=max(1, int(cfg.get("grad_accum_steps", 1))),
        verbose=verbose,
    )
    base_nlls, cart_nlls, gate = _eval_cspd_heldout(
        ctx,
        report_rows,
        report_encoded,
        eval_tok_budget=eval_tok_budget,
        batch_size=batch_size,
        eval_mode=eval_mode,
        min_eval_items=int(cfg.get("min_eval_items", DEFAULT_MIN_EVAL_ITEMS)),
        strict_gate=bool(getattr(getattr(recipe, "eval", None), "strict_gate", False)),
    )

    teacher_model = cfg.get("teacher_model")
    config_doc = {
        **_base_cartridge_config_fields(
            meta,
            mode="rl_expert",
            insert_position=insert_pos,
            num_prefix_tokens=num_prefix,
            max_seq_len=max_seq_len,
        ),
        "prefix_robust_prob": rob_prob,
        "prefix_robust_max_tokens": rob_max,
        "optimizer": opt_name,
        **({"teacher_model": str(teacher_model)} if teacher_model else {}),
    }
    eval_report = {
        "kind": "cartridge",
        "mode": "rl_expert",
        "cartridge_kind": CARTRIDGE_KIND,
        "insert_position": insert_pos,
        "base_model": model_id,
        "base_model_fingerprint": meta["base_model_fp"],
        "split": split_manifest["counts"],
        "split_manifest_sha256": split_sha,
        "prefix_robust_prob": rob_prob,
        "prefix_robust_max_tokens": rob_max,
        "metric": "length_normalized_nll",
        "base_nll": gate["base_nll"],
        "cartridge_nll": gate["cartridge_nll"],
        "nll_reduction": gate["nll_reduction"],
        "nll_reduction_pct": gate["nll_reduction_pct"],
        "base_kl": gate["base_kl"],
        "cartridge_kl": gate["cartridge_kl"],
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
            "mode": "rl_expert",
            "insert_position": insert_pos,
            "prefix_robust_prob": rob_prob,
            "prefix_robust_max_tokens": rob_max,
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
        baseline_heldout=HeldoutScore(metric="length_normalized_nll", values=tuple(base_nlls))
        if base_nlls
        else None,
        trained_heldout=HeldoutScore(metric="length_normalized_nll", values=tuple(cart_nlls))
        if cart_nlls
        else None,
        eval_report=eval_report,
        training_summary={
            "method": "cartridge",
            "mode": "rl_expert",
            "cartridge_kind": CARTRIDGE_KIND,
            "insert_position": insert_pos,
            "base_model": model_id,
            "base_model_fingerprint": meta["base_model_fp"],
            "num_prefix_tokens": num_prefix,
            "prefix_robust_prob": rob_prob,
            "prefix_robust_max_tokens": rob_max,
            "optimizer": opt_name,
            "steps_completed": len(losses),
            "robust_applied_steps": rob_steps,
            "robust_applied_examples": rob_examples,
            "train_loss": mean_loss,
            "elapsed_seconds": round(elapsed, 3),
            "split": split_manifest["counts"],
            "bundle_manifest_sha256": manifest_sha,
        },
        ship_gate_summary=gate,
    )
