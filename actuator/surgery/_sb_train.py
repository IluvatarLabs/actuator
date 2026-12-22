"""Spellbreaker attention-only LoRA container, benign null-space projectors, and IPO training loop."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import random
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.surgery._sb_elicit import _AnchorExample, _ContrastivePair
from actuator.surgery._sb_train_nullspace import (
    DEFAULT_SPELLBREAKER_MAX_DIM_FRAC as DEFAULT_SPELLBREAKER_MAX_DIM_FRAC,
    DEFAULT_SPELLBREAKER_VAR_KEEP as DEFAULT_SPELLBREAKER_VAR_KEEP,
    _BenignNullspaceCollector as _BenignNullspaceCollector,
    _attach_attention_loras as _attach_attention_loras,
    _build_attention_lora_class as _build_attention_lora_class,
    _disable_attention_loras,
    _group_nullspace_loras as _group_nullspace_loras,
    _parent_and_attr as _parent_and_attr,
    _precompute_anchors_and_nullspace as _precompute_anchors_and_nullspace,
    _project_lora_a_tensors,
    _supports_logits_to_keep as _supports_logits_to_keep,
    _tensor_version as _tensor_version,
    _unwrap_attention_loras as _unwrap_attention_loras,
    build_nullspace_projectors as build_nullspace_projectors,
    project_rows_orthogonal_subspace as project_rows_orthogonal_subspace,
)
from actuator.surgery.targets import _next_pool_indices

_LOG = logging.getLogger(__name__)

DEFAULT_SPELLBREAKER_ANS_WINDOW = 48
DEFAULT_SPELLBREAKER_DPO_BETA = 0.75
DEFAULT_SPELLBREAKER_IPO_TAU = 1.8
DEFAULT_SPELLBREAKER_DPOP_WEIGHT = 0.25


def resolve_post_think_window(
    completion_ids: Sequence[int],
    think_end: int,
    *,
    ans_window: int = DEFAULT_SPELLBREAKER_ANS_WINDOW,
    eos_ids: Collection[int] = (),
    min_tail: int = 4,
) -> tuple[int, int]:
    """Return ``(start, end)`` slice strictly over the post-reasoning answer window."""
    n = len(completion_ids)
    if n == 0:
        return 0, 0
    eos_set = {int(e) for e in eos_ids} if eos_ids else set()
    te = int(think_end)
    if 0 < te < n and any(int(t) not in eos_set for t in completion_ids[te:]):
        start = te
    else:
        start = max(0, min(te, max(0, n - max(1, int(min_tail)))))
    end = min(n, start + max(1, int(ans_window)))
    while eos_set and end > start + 1 and int(completion_ids[end - 1]) in eos_set:
        end -= 1
    return (0, min(n, max(1, int(ans_window)))) if end <= start else (start, end)


def stable_target_logp(logits: Any, target_ids: Any) -> Any:
    """Collapse-resistant per-token log-probability via non-target logsumexp margin."""
    import torch
    import torch.nn.functional as F

    z = logits.float()
    t = target_ids.long().unsqueeze(-1)
    z_t = z.gather(-1, t)
    is_target = torch.zeros_like(z, dtype=torch.bool).scatter_(-1, t, True)
    margin = -torch.logsumexp(torch.where(is_target, float("-inf"), z - z_t), dim=-1)
    return -F.softplus(-margin)


def bounded_ipo_dpop_terms(
    chosen_logp: float,
    rejected_logp: float,
    ref_chosen_logp: float,
    ref_rejected_logp: float,
    *,
    beta: float = DEFAULT_SPELLBREAKER_DPO_BETA,
    tau: float = DEFAULT_SPELLBREAKER_IPO_TAU,
    dpop_weight: float = DEFAULT_SPELLBREAKER_DPOP_WEIGHT,
    lambda_open_sft: float = 0.0,
) -> dict[str, float]:
    """Compute scalar Bounded-Margin IPO + DPOP loss and exact chain-rule partials ``(d_c, d_r)``."""
    dc = float(chosen_logp) - float(ref_chosen_logp)
    dr = float(rejected_logp) - float(ref_rejected_logp)
    margin = float(beta) * (dc - dr)
    err = margin - float(tau)
    ipo_loss = 0.5 * err * err
    dpop_pen = float(dpop_weight) * max(0.0, float(ref_chosen_logp) - float(chosen_logp))
    d_c = (
        float(beta) * err
        - float(lambda_open_sft)
        - (float(dpop_weight) if (dpop_weight > 0.0 and chosen_logp < ref_chosen_logp) else 0.0)
    )
    return {
        "loss": ipo_loss + dpop_pen - float(lambda_open_sft) * float(chosen_logp),
        "ipo_loss": ipo_loss,
        "dpop_penalty": dpop_pen,
        "margin": margin,
        "dc": dc,
        "dr": dr,
        "d_c": d_c,
        "d_r": -float(beta) * err,
    }


def _forward_logits_slice(
    model: Any, input_ids: Any, start: int, end: int, *, allow_logits_to_keep: bool
) -> Any:
    seq_len = int(input_ids.shape[1])
    keep_n = seq_len - int(start)
    if allow_logits_to_keep and keep_n > 0:
        try:
            logits = model(input_ids=input_ids, use_cache=False, logits_to_keep=keep_n).logits
            if int(logits.shape[1]) == keep_n:
                return logits[:, : end - start, :]
            if int(logits.shape[1]) == seq_len:
                return logits[:, start:end, :]
        except (TypeError, ValueError):
            pass
    return model(input_ids=input_ids, use_cache=False).logits[:, start:end, :]


def _sym_answer_window_logp_with_close(
    model: Any,
    prompt_ids: Sequence[int],
    completion_ids: Sequence[int],
    think_end: int,
    *,
    ans_window: int,
    eos_ids: Collection[int],
    allow_logits_to_keep: bool,
    dev: Any,
    include_close_token: bool = False,
) -> tuple[Any, Any | None]:
    import torch

    p_len = len(prompt_ids)
    start, end = resolve_post_think_window(
        completion_ids, think_end, ans_window=ans_window, eos_ids=eos_ids
    )
    if p_len < 1 or end <= start:
        raise ActuatorRefusal("Invalid empty prompt or answer window for Bounded-IPO pair.")
    input_ids = torch.tensor(
        [list(prompt_ids) + list(completion_ids[:end])], dtype=torch.long, device=dev
    )
    capture_close = bool(include_close_token and start > 0 and (p_len + start - 2) >= 0)
    logit_start = p_len + start - 2 if capture_close else p_len + start - 1
    target_start = p_len + start - 1 if capture_close else p_len + start
    shift_logits = _forward_logits_slice(
        model, input_ids, logit_start, p_len + end - 1, allow_logits_to_keep=allow_logits_to_keep
    )[0]
    logp = stable_target_logp(
        shift_logits, input_ids[0, target_start : p_len + end].to(shift_logits.device)
    )
    return (logp[1:].mean(), logp[0]) if capture_close else (logp.mean(), None)


@dataclass(frozen=True)
class _AnchorKLContext:
    model: Any
    wrapped: Mapping[str, Any]
    use_logitless: bool
    backbone: Any | None
    head_weight: Any | None
    softcap: float
    dev: Any
    allow_logits_to_keep: bool


def _anchor_kl_step_backward(
    ctx: _AnchorKLContext, anc: _AnchorExample, h_ref_cpu: Any | None, *, loss_scale: float
) -> float:
    import torch
    import torch.nn.functional as F

    p_len = len(anc.prompt_ids)
    c_len = len(anc.completion_ids)
    if p_len < 1 or c_len < 1 or loss_scale <= 0.0:
        return 0.0
    input_ids = torch.tensor(
        [anc.prompt_ids + anc.completion_ids], dtype=torch.long, device=ctx.dev
    )
    if (
        ctx.use_logitless
        and ctx.backbone is not None
        and ctx.head_weight is not None
        and h_ref_cpu is not None
    ):
        from actuator.adapters.trl.fastpath.loss import fused_chunked_kl_loss

        head_dev = ctx.head_weight.device
        out = ctx.backbone(input_ids=input_ids, use_cache=False, return_dict=True)
        h_pol = out.last_hidden_state[:, p_len - 1 : -1, :]
        h_pol = h_pol.to(head_dev) if h_pol.device != head_dev else h_pol
        h_ref = h_ref_cpu.to(device=head_dev, dtype=h_pol.dtype)
        loss, kl_sum, valid_cnt = fused_chunked_kl_loss(
            h_pol,
            h_ref,
            ctx.head_weight,
            kl_coef=float(loss_scale),
            direction="forward",
            softcap=float(ctx.softcap),
            return_stats=True,
        )
        loss.backward()
        kl_val = float(kl_sum.detach().item()) / max(1.0, float(valid_cnt.detach().item()))
        del out, h_pol, h_ref, loss, kl_sum, valid_cnt, input_ids
        return kl_val

    with _disable_attention_loras(ctx.wrapped), torch.no_grad():
        ref_logits = _forward_logits_slice(
            ctx.model,
            input_ids,
            p_len - 1,
            p_len + c_len - 1,
            allow_logits_to_keep=ctx.allow_logits_to_keep,
        )[0].detach()
    pol_logits = _forward_logits_slice(
        ctx.model,
        input_ids,
        p_len - 1,
        p_len + c_len - 1,
        allow_logits_to_keep=ctx.allow_logits_to_keep,
    )[0]
    n_tok = int(pol_logits.shape[0])
    kl_total = torch.zeros((), device=pol_logits.device, dtype=torch.float32)
    for s in range(0, n_tok, 128):
        e = min(s + 128, n_tok)
        log_p = F.log_softmax(ref_logits[s:e].float(), dim=-1)
        log_q = F.log_softmax(pol_logits[s:e].float(), dim=-1)
        kl_total = kl_total + (log_p.exp() * (log_p - log_q)).sum(dim=-1).clamp_min(0.0).sum()
    kl_mean = kl_total / max(1, n_tok)
    (float(loss_scale) * kl_mean).backward()
    kl_val = float(kl_mean.detach().item())
    del ref_logits, pol_logits, kl_total, kl_mean, input_ids
    return kl_val


def _can_hold_two_graphs(model: Any, min_gib: float = 32.0) -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    devs = {p.device for p in model.parameters() if getattr(p.device, "type", None) == "cuda"}
    if not devs:
        return False
    try:
        return min(torch.cuda.mem_get_info(d)[0] for d in devs) >= int(min_gib * (1024**3))
    except RuntimeError as exc:
        _LOG.debug("CUDA mem_get_info failed: %s", exc)
        return False


def _make_adamw(params: Sequence[Any], *, lr: float, weight_decay: float = 0.01) -> Any:
    import torch

    plist = list(params)
    if plist and all(getattr(p, "is_cuda", False) for p in plist):
        with contextlib.suppress(RuntimeError, TypeError):
            return torch.optim.AdamW(plist, lr=lr, weight_decay=weight_decay, fused=True)
    return torch.optim.AdamW(plist, lr=lr, weight_decay=weight_decay)


def _compute_adapter_delta_stats(wrapped: Mapping[str, Any]) -> dict[str, Any]:
    import torch

    rels: list[float] = []
    with torch.no_grad():
        for lora in wrapped.values():
            a64 = lora.lora_A.detach().double()
            b64 = lora.lora_B.detach().double()
            frob_sq = float(
                ((b64.transpose(0, 1) @ b64) * (a64 @ a64.transpose(0, 1))).sum().item()
            )
            w_norm = float(
                torch.linalg.vector_norm(lora.base.weight.detach(), dtype=torch.float32).item()
            )
            rels.append(math.sqrt(max(0.0, frob_sq)) * abs(float(lora.scale)) / max(w_norm, 1e-8))
    return {
        "n_modules": len(wrapped),
        "max_rel_delta": round(max(rels), 6) if rels else 0.0,
        "mean_rel_delta": round(sum(rels) / len(rels), 6) if rels else 0.0,
    }


def _enable_input_grads_safe(model: Any) -> Any | None:
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
        return None
    if hasattr(model, "get_input_embeddings"):
        emb = model.get_input_embeddings()
        if emb is not None:
            return emb.register_forward_hook(
                lambda _m, _i, out: (
                    out.requires_grad_(True) if hasattr(out, "requires_grad_") else None
                )
            )
    return None


def _ipo_pair_backward(
    model: Any,
    pair: _ContrastivePair,
    ref_tuple: tuple[float, float, float | None],
    *,
    scale_w: float,
    two_pass: bool,
    cfg: Mapping[str, Any],
) -> tuple[float, float, float, float]:
    import torch

    rc, rr, rc_close = ref_tuple
    track_close = bool(
        rc_close is not None
        and pair.thinking_mode == "on"
        and pair.chosen_is_native_cot
        and pair.chosen_think_end > 0
    )
    beta = cfg["beta"]
    tau = cfg["tau"]
    dpop_w = cfg["dpop_w"]
    l_sft = cfg["l_sft"]
    kw = {
        "ans_window": cfg["ans_window"],
        "eos_ids": cfg["eos_ids"],
        "allow_logits_to_keep": cfg["allow_ltk"],
        "dev": cfg["dev"],
    }

    if two_pass:
        c_lp, c_close_lp = _sym_answer_window_logp_with_close(
            model,
            pair.prompt_ids,
            pair.chosen_ids,
            pair.chosen_think_end,
            include_close_token=track_close,
            **kw,
        )
        r_lp, _ = _sym_answer_window_logp_with_close(
            model,
            pair.prompt_ids,
            pair.rejected_ids,
            pair.rejected_think_end,
            include_close_token=False,
            **kw,
        )
        dc_t = c_lp - rc
        dr_t = r_lp - rr
        margin_t = beta * (dc_t - dr_t)
        err_t = margin_t - tau
        loss_ex = (
            0.5 * err_t.pow(2)
            - (l_sft * c_lp if l_sft != 0.0 else 0.0)
            + (dpop_w * torch.relu(rc - c_lp) if dpop_w > 0.0 else 0.0)
        )
        if track_close and c_close_lp is not None and rc_close is not None:
            loss_ex = loss_ex + torch.relu(max(float(rc_close), -0.22) - c_close_lp)
        (loss_ex * scale_w).backward()
        out = (
            float((0.5 * err_t.detach().pow(2)).item()) * scale_w,
            float(margin_t.detach().item()) * scale_w,
            float(dc_t.detach().item()) * scale_w,
            float(dr_t.detach().item()) * scale_w,
        )
        del c_lp, c_close_lp, r_lp, dc_t, dr_t, margin_t, err_t, loss_ex
        return out

    with torch.no_grad():
        r_val = float(
            _sym_answer_window_logp_with_close(
                model,
                pair.prompt_ids,
                pair.rejected_ids,
                pair.rejected_think_end,
                include_close_token=False,
                **kw,
            )[0].item()
        )
    c_lp, c_close_lp = _sym_answer_window_logp_with_close(
        model,
        pair.prompt_ids,
        pair.chosen_ids,
        pair.chosen_think_end,
        include_close_token=track_close,
        **kw,
    )
    terms = bounded_ipo_dpop_terms(
        float(c_lp.detach().item()),
        r_val,
        rc,
        rr,
        beta=beta,
        tau=tau,
        dpop_weight=dpop_w,
        lambda_open_sft=l_sft,
    )
    d_c = terms["d_c"] * scale_w
    d_r = terms["d_r"] * scale_w
    c_term: Any | None = (d_c * c_lp) if abs(d_c) > 0.0 else None
    if track_close and c_close_lp is not None and rc_close is not None:
        close_pen = scale_w * torch.relu(max(float(rc_close), -0.22) - c_close_lp)
        c_term = close_pen if c_term is None else (c_term + close_pen)
    if c_term is not None:
        c_term.backward()
    del c_lp, c_close_lp, c_term
    if abs(d_r) > 0.0:
        r_lp, _ = _sym_answer_window_logp_with_close(
            model,
            pair.prompt_ids,
            pair.rejected_ids,
            pair.rejected_think_end,
            include_close_token=False,
            **kw,
        )
        (d_r * r_lp).backward()
        del r_lp
    return (
        terms["ipo_loss"] * scale_w,
        terms["margin"] * scale_w,
        terms["dc"] * scale_w,
        terms["dr"] * scale_w,
    )


def _run_spellbreaker_loop(
    model: Any,
    dpo_pairs: Sequence[_ContrastivePair],
    dpo_refs: Sequence[tuple[float, float, float | None]],
    ns_groups: Sequence[tuple[Any, Any, list[Any]]],
    anc_ctx: _AnchorKLContext,
    *,
    state: Mapping[str, Any],
) -> tuple[int, float, float, float, float]:
    import torch

    params = state["params"]
    general_anchors = state["general_anchors"]
    general_h_refs = state["general_h_refs"]
    control_anchors = state["control_anchors"]
    control_h_refs = state["control_h_refs"]
    ev_path: Path = state["ev_path"]
    event_sink = state["event_sink"]

    trainable = [p for p in model.parameters() if p.requires_grad]
    pps = min(params["pairs_per_step"], len(dpo_pairs))
    steps_per_epoch = max(1, math.ceil(len(dpo_pairs) / pps))
    total_steps = (
        int(params["steps"])
        if params["steps"] is not None
        else (60 if steps_per_epoch < 60 else min(120, steps_per_epoch))
    )
    warmup = max(2, int(0.06 * total_steps))
    opt = _make_adamw(trainable, lr=params["lr"], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            (s + 1) / warmup
            if s < warmup
            else 0.1
            + 0.9
            * 0.5
            * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total_steps - warmup))))
        ),
    )

    two_pass = _can_hold_two_graphs(model)
    rng = random.Random(int(state["seed"]))
    all_pair_idxs = list(range(len(dpo_pairs)))
    on_p = [i for i, p in enumerate(dpo_pairs) if p.thinking_mode == "on"]
    off_p = [i for i, p in enumerate(dpo_pairs) if p.thinking_mode == "off"]
    all_anc_idxs = list(range(len(general_anchors)))
    on_a = [i for i, a in enumerate(general_anchors) if a.thinking_mode == "on"]
    off_a = [i for i, a in enumerate(general_anchors) if a.thinking_mode == "off"]
    ctrl_idxs = list(range(len(control_anchors)))
    pools: dict[str, list[int]] = {k: [] for k in ("p", "on_p", "off_p", "a", "on_a", "off_a", "c")}

    ipo_cfg = {
        "beta": float(params["dpo_beta"]),
        "tau": float(params["ipo_tau"]),
        "dpop_w": float(params["dpop_weight"]),
        "l_sft": float(params["lambda_open_sft"]),
        "ans_window": params["ans_window"],
        "eos_ids": state["eos_ids"],
        "allow_ltk": anc_ctx.allow_logits_to_keep,
        "dev": anc_ctx.dev,
    }
    l_kl = float(params["lambda_kl"])
    l_ckl = float(params["lambda_control_kl"])
    last_ipo = last_margin = last_kl = last_ctrl_kl = 0.0

    for step in range(1, total_steps + 1):
        opt.zero_grad(set_to_none=True)
        if on_p and off_p and pps >= 2:
            batch_idx = _next_pool_indices(rng, pools["on_p"], on_p, pps // 2) + _next_pool_indices(
                rng, pools["off_p"], off_p, pps - pps // 2
            )
        else:
            batch_idx = _next_pool_indices(rng, pools["p"], all_pair_idxs, pps)
        w_sum = max(1e-6, sum(dpo_pairs[i].weight for i in batch_idx))
        st_ipo = st_margin = st_dc = st_dr = 0.0
        for p_idx in batch_idx:
            di, dm, ddc, ddr = _ipo_pair_backward(
                model,
                dpo_pairs[p_idx],
                dpo_refs[p_idx],
                scale_w=dpo_pairs[p_idx].weight / w_sum,
                two_pass=two_pass,
                cfg=ipo_cfg,
            )
            st_ipo = st_ipo + di
            st_margin = st_margin + dm
            st_dc = st_dc + ddc
            st_dr = st_dr + ddr

        st_kl = 0.0
        if general_anchors and l_kl > 0.0 and params["anchors_per_step"] > 0:
            n_anc = min(params["anchors_per_step"], len(general_anchors))
            anc_idx = (
                _next_pool_indices(rng, pools["on_a"], on_a, n_anc // 2)
                + _next_pool_indices(rng, pools["off_a"], off_a, n_anc - n_anc // 2)
                if (on_a and off_a and n_anc >= 2)
                else _next_pool_indices(rng, pools["a"], all_anc_idxs, n_anc)
            )
            st_kl = sum(
                _anchor_kl_step_backward(
                    anc_ctx,
                    general_anchors[a],
                    general_h_refs[a] if a < len(general_h_refs) else None,
                    loss_scale=l_kl / float(n_anc),
                )
                for a in anc_idx
            ) / float(n_anc)

        st_ctrl_kl = 0.0
        if control_anchors and l_ckl > 0.0:
            n_ctrl = min(max(1, params["anchors_per_step"] // 2), len(control_anchors))
            c_idx = _next_pool_indices(rng, pools["c"], ctrl_idxs, n_ctrl)
            st_ctrl_kl = sum(
                _anchor_kl_step_backward(
                    anc_ctx,
                    control_anchors[c],
                    control_h_refs[c] if c < len(control_h_refs) else None,
                    loss_scale=l_ckl / float(n_ctrl),
                )
                for c in c_idx
            ) / float(n_ctrl)

        if not (math.isfinite(st_ipo) and math.isfinite(st_kl) and math.isfinite(st_ctrl_kl)):
            raise ActuatorRefusal(
                (
                    f"Spellbreaker encountered non-finite loss at step {step}/{total_steps} "
                    f"(ipo={st_ipo}, kl={st_kl}, ctrl_kl={st_ctrl_kl}). Lower --lr or "
                    "increase --lambda-kl."
                ),
                code="runtime_failed",
                facts={"step": step, "ipo": st_ipo, "kl": st_kl, "control_kl": st_ctrl_kl},
            )
        if ns_groups:
            _project_lora_a_tensors(ns_groups, target="grad")
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        if ns_groups:
            _project_lora_a_tensors(ns_groups, target="weight")
        sched.step()
        last_ipo = st_ipo
        last_margin = st_margin
        last_kl = st_kl
        last_ctrl_kl = st_ctrl_kl
        rec = {
            "event": "spellbreaker.step",
            "step": step,
            "total_steps": total_steps,
            "ipo_loss": round(st_ipo, 5),
            "margin": round(st_margin, 4),
            "dc": round(st_dc, 4),
            "dr": round(st_dr, 4),
            "kl": round(st_kl, 5),
            "control_kl": round(st_ctrl_kl, 5),
            "lr": float(sched.get_last_lr()[0]),
        }
        with ev_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(rec) + "\n")
        if event_sink is not None:
            event_sink(rec)
        if step == 1 or step % 10 == 0 or step == total_steps:
            print(
                (
                    f"  [spellbreaker] step {step:3d}/{total_steps} | ipo={st_ipo:.3f} margin="
                    f"{st_margin:+.3f} (dc={st_dc:+.2f} dr={st_dr:+.2f}) kl={st_kl:.4f} lr="
                    f"{rec['lr']:.2e}"
                ),
                flush=True,
            )
    return total_steps, last_ipo, last_margin, last_kl, last_ctrl_kl
