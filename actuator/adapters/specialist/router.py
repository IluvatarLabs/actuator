"""Model-agnostic frozen-backbone ``router`` specialist workflow.

Accepts per-``(prompt, model)`` trace rows or per-prompt score matrices across ``>= 2``
candidate models. Splits strictly by ``group_id`` / ``session_id`` / normalized prompt key,
enforces complete-score counterfactual groups for policy selection and evaluation, truncates
any HF causal LM structurally after intermediate layer ``layer`` (``auto`` -> ``min(12, L // 2)``),
trains a masked multi-label BCE ``RouterMLPHead``, calibrates per-candidate temperatures,
solves exact piecewise-linear upper-envelope ``lambda`` (or ``threshold`` when pricing is
absent), and evaluates 3-way ``fallback`` vs ``router`` vs ``oracle`` metrics with 95%
bootstrap CI and deduplicated non-dominated Pareto curve.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.adapters.specialist._common import (
    DEFAULT_DROPOUT,
    DEFAULT_HIDDEN_DIM,
    DEFAULT_LRS,
    LAYER_NORM_EPS,
    build_split_manifest,
    extract_base_decoder,
    load_frozen_causal_backbone,
    normalize_role,
    release_torch_model,
    render_chat_prompt,
    resolve_torch_device,
    run_mlp_head_sweep,
    tokenizer_basic_fingerprint,
    write_json_file,
)
from actuator.adapters.specialist.policy import (
    ContractMismatch,
    RouterPolicy,
    bootstrap_quality_drop_ci,
    evaluate_router_ship_gate,
    expected_calibration_error,
    fit_temperature,
    group_split_indices,
    normalize_prompt_key,
    router_fingerprint,
    sha256_json,
    write_bundle_manifest,
)
from actuator.errors import ActuatorRefusal

log = logging.getLogger(__name__)

DEFAULT_ROUTER_MODEL = "Qwen/Qwen3-0.6B"
MIN_PER_CANDIDATE_TEMP_SAMPLES = 20

RENDER_PROBE: tuple[dict[str, str], ...] = (
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Summarize router contract probe."},
)


@dataclass
class PromptGroup:
    """One deduplicated prompt group holding observed candidate scores and costs."""

    group_key: str
    messages: list[dict[str, str]]
    scores: dict[str, float]
    costs: dict[str, float]
    split_key: str = ""

    def __post_init__(self) -> None:
        if not self.split_key:
            self.split_key = self.group_key


def _coerce_numeric_score(
    value: Any, *, score_range: tuple[float, float] | None = None
) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        fval = float(value)
        if not math.isfinite(fval):
            return None
        if score_range is not None:
            lo, hi = score_range
            if hi <= lo:
                raise ActuatorRefusal(
                    (
                        f"Invalid router score_range {score_range!r}: upper bound must exceed "
                        "lower bound."
                    )
                )
            return min(1.0, max(0.0, (fval - lo) / (hi - lo)))
        if fval < 0.0 or fval > 1.0:
            raise ActuatorRefusal(
                f"Router score {value!r} is outside [0.0, 1.0] and no score_range is configured. "
                "Normalize scores to [0, 1] or set transform.router.score_range (e.g. [1, 5])."
            )
        return fval
    return None


def _prompt_prefix_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """Normalize chat messages and strip trailing ``assistant``/``tool`` turns to prevent leakage."""
    normalized: list[dict[str, str]] = []
    for turn in messages:
        if isinstance(turn, Mapping) and "role" in turn:
            content = turn.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False, sort_keys=True, default=str)
            normalized.append({"role": normalize_role(turn["role"]), "content": content})
    if not normalized:
        return []
    last_user = max((i for i, t in enumerate(normalized) if t["role"] == "user"), default=None)
    if last_user is not None:
        return normalized[: last_user + 1]
    end = len(normalized)
    while end > 0 and normalized[end - 1]["role"] in ("assistant", "tool"):
        end -= 1
    return normalized[:end]


def _coerce_messages(row: Mapping[str, Any]) -> list[dict[str, str]]:
    msgs = row.get("messages")
    if isinstance(msgs, Sequence) and not isinstance(msgs, (str, bytes)) and msgs:
        prefix = _prompt_prefix_messages(msgs)
        if prefix:
            return prefix
    prompt = row.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return [{"role": "user", "content": prompt.strip()}]
    raise ActuatorRefusal("Router row must contain non-empty prompt 'messages' or 'prompt'.")


def _non_neg_float(raw: Any) -> float | None:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        fval = float(raw)
        if math.isfinite(fval) and fval >= 0.0:
            return fval
    return None


def _ingest_router_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    rubric: str | None,
    score_range: tuple[float, float] | None,
) -> tuple[
    dict[str, dict[str, list[float]]],
    dict[str, dict[str, list[float]]],
    dict[str, list[dict[str, str]]],
    dict[str, str],
    list[str],
]:
    grouped_scores: dict[str, dict[str, list[float]]] = {}
    grouped_costs: dict[str, dict[str, list[float]]] = {}
    grouped_msgs: dict[str, list[dict[str, str]]] = {}
    grouped_split_keys: dict[str, str] = {}
    observed_models: list[str] = []

    def _record_group(
        gkey: str,
        messages: list[dict[str, str]],
        raw_sid: Any,
        entries: list[tuple[str, float, float | None]],
    ) -> None:
        if gkey not in grouped_msgs:
            grouped_msgs[gkey], grouped_scores[gkey], grouped_costs[gkey] = messages, {}, {}
        if gkey not in grouped_split_keys and raw_sid is not None:
            grouped_split_keys[gkey] = str(raw_sid)
        for model_name, sval, cval in entries:
            if model_name not in observed_models:
                observed_models.append(model_name)
            grouped_scores[gkey].setdefault(model_name, []).append(sval)
            if cval is not None:
                grouped_costs[gkey].setdefault(model_name, []).append(cval)

    for row in rows:
        messages = _coerce_messages(row)
        meta = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
        metrics = row.get("metrics") if isinstance(row.get("metrics"), Mapping) else {}
        scores_raw = row.get("scores")
        if not isinstance(scores_raw, Mapping) or not scores_raw:
            continue
        row_model = meta.get("model") or row.get("model")
        is_trace = isinstance(row_model, str) and bool(row_model.strip())
        if is_trace and rubric is not None and rubric not in scores_raw:
            continue

        raw_gid = row.get("group_id") if row.get("group_id") is not None else meta.get("group_id")
        raw_gid = (raw_gid.strip() or None) if isinstance(raw_gid, str) else raw_gid
        gkey = str(raw_gid) if raw_gid is not None else normalize_prompt_key(messages)
        raw_sid = (
            row.get("session_id") if row.get("session_id") is not None else meta.get("session_id")
        )
        raw_sid = (raw_sid.strip() or None) if isinstance(raw_sid, str) else raw_sid

        if is_trace:
            if rubric is not None:
                sval = _coerce_numeric_score(scores_raw[rubric], score_range=score_range)
            else:
                nums = [
                    s
                    for v in scores_raw.values()
                    if (s := _coerce_numeric_score(v, score_range=score_range)) is not None
                ]
                sval = (sum(nums) / len(nums)) if nums else None
            if sval is not None:
                _record_group(
                    gkey,
                    messages,
                    raw_sid,
                    [(row_model.strip(), sval, _non_neg_float(metrics.get("cost_usd")))],
                )
        else:
            costs_map = row.get("costs") if isinstance(row.get("costs"), Mapping) else {}
            entries = [
                (mn, sval, _non_neg_float(costs_map.get(ck)))
                for ck, rs in scores_raw.items()
                if (mn := str(ck).strip())
                and (sval := _coerce_numeric_score(rs, score_range=score_range)) is not None
            ]
            if entries:
                _record_group(gkey, messages, raw_sid, entries)

    return grouped_scores, grouped_costs, grouped_msgs, grouped_split_keys, observed_models


def prepare_router_groups(
    rows: Sequence[Mapping[str, Any]],
    *,
    configured_candidates: Sequence[str] | None = None,
    rubric: str | None = None,
    score_range: tuple[float, float] | None = None,
    configured_pricing: Mapping[str, float] | None = None,
    configured_fallback: str | None = None,
) -> dict[str, Any]:
    """Ingest per-``(prompt, model)`` traces OR per-prompt score matrices into prompt groups."""
    if not rows:
        raise ActuatorRefusal("Router recipe received 0 training rows.")
    g_scores, g_costs, g_msgs, g_split, observed = _ingest_router_rows(
        rows, rubric=rubric, score_range=score_range
    )
    raw_cands = (
        [str(c).strip() for c in configured_candidates if str(c).strip()]
        if configured_candidates
        else list(observed)
    )
    candidates = list(dict.fromkeys(raw_cands))
    if len(candidates) < 2:
        raise ActuatorRefusal(f"Router requires at least 2 candidate models, found {candidates!r}.")
    cand_set = set(candidates)

    groups: list[PromptGroup] = []
    s_sums = {m: 0.0 for m in candidates}
    s_cnts = {m: 0 for m in candidates}
    c_sums = {m: 0.0 for m in candidates}
    c_cnts = {m: 0 for m in candidates}
    for gkey, msgs in g_msgs.items():
        s_map = {}
        c_map = {}
        for m in candidates:
            vals = g_scores[gkey].get(m)
            if vals:
                mean_s = sum(vals) / len(vals)
                s_map[m] = mean_s
                s_sums[m] += mean_s
                s_cnts[m] += 1
            cvals = g_costs[gkey].get(m)
            if cvals:
                mean_c = sum(cvals) / len(cvals)
                c_map[m] = mean_c
                c_sums[m] += mean_c
                c_cnts[m] += 1
        if s_map:
            groups.append(
                PromptGroup(
                    group_key=gkey,
                    messages=msgs,
                    scores=s_map,
                    costs=c_map,
                    split_key=g_split.get(gkey) or gkey,
                )
            )
    if not groups:
        raise ActuatorRefusal(
            (
                "Router dataset contained 0 prompt groups with valid numeric scores for "
                f"candidates {candidates!r}."
            )
        )

    pricing: dict[str, float] | None = None
    if configured_pricing is not None:
        pricing = {str(k): float(v) for k, v in configured_pricing.items() if str(k) in cand_set}
        for m in candidates:
            if m not in pricing and c_cnts[m] > 0:
                pricing[m] = c_sums[m] / c_cnts[m]
        if not all(m in pricing for m in candidates):
            pricing = None
    elif all(c_cnts[m] > 0 for m in candidates):
        pricing = {m: c_sums[m] / c_cnts[m] for m in candidates}

    if configured_fallback is not None:
        fallback_model = str(configured_fallback)
        if fallback_model not in cand_set:
            raise ActuatorRefusal(
                (
                    f"Configured router fallback {fallback_model!r} is not in candidates "
                    f"{candidates!r}."
                )
            )
    else:
        means = {m: (s_sums[m] / s_cnts[m]) if s_cnts[m] > 0 else -1.0 for m in candidates}
        fallback_model = max(
            candidates,
            key=lambda m: (
                round(means[m], 9),
                pricing[m] if pricing is not None else 0.0,
                -candidates.index(m),
            ),
        )

    others = [m for m in candidates if m != fallback_model]
    route_order = (
        sorted(others, key=lambda m: (pricing[m], candidates.index(m)))
        if pricing is not None
        else others
    )
    complete_mask = [all(m in g.scores for m in candidates) for g in groups]
    n_groups = len(groups)
    return {
        "groups": groups,
        "candidates": candidates,
        "fallback_model": fallback_model,
        "pricing": pricing,
        "route_order": route_order,
        "complete_mask": complete_mask,
        "complete_groups_count": sum(1 for ok in complete_mask if ok),
        "candidate_coverage": {
            m: {
                "observed": s_cnts[m],
                "total": n_groups,
                "fraction": round(s_cnts[m] / n_groups, 6) if n_groups else 0.0,
                "mean_score": round(s_sums[m] / s_cnts[m], 6) if s_cnts[m] > 0 else None,
            }
            for m in candidates
        },
    }


# ---------------------------------------------------------------------------
# Model-agnostic structural decoder-layer discovery & truncation (lazy torch)
# ---------------------------------------------------------------------------


def _find_decoder_layers(model: Any) -> tuple[Any, str, Any]:
    """Structurally locate ``(owner_module, attr_name, ModuleList)`` of primary decoder layers."""
    import torch

    tower_tokens = ("vision", "visual", "image", "audio", "speech", "projector", "mm_projector")
    best: tuple[int, Any, str, Any] | None = None
    for mod_name, mod in model.named_modules():
        if any(tok in mod_name.lower() for tok in tower_tokens):
            continue
        for attr in ("layers", "blocks", "h", "decoder_layers"):
            child = getattr(mod, attr, None)
            if isinstance(child, torch.nn.ModuleList) and len(child) > 0:
                if best is None or len(child) > best[0]:
                    best = (len(child), mod, attr, child)
    if best is not None:
        return best[1], best[2], best[3]
    try:
        from actuator.adapters.trl.fastpath.layer_stream import _discover_decoder_layers

        found = _discover_decoder_layers(model)
        if found:
            for _mod_name, mod in model.named_modules():
                for cname, child in mod.named_children():
                    if (
                        isinstance(child, torch.nn.ModuleList)
                        and len(child) == len(found)
                        and child[0] is found[0]
                    ):
                        return mod, cname, child
    except (ImportError, AttributeError, RuntimeError) as exc:
        log.debug("fastpath layer discovery fallback skipped for %s: %s", type(model).__name__, exc)
    raise ContractMismatch(
        f"Could not structurally locate decoder layers on backbone {type(model).__name__}.",
        errors=(f"no decoder layers found on {type(model).__name__}",),
    )


def compute_chat_template_sha256(
    tokenizer: Any, *, chat_template_kwargs: Mapping[str, Any] | None = None
) -> str:
    """Compute canonical SHA-256 of the tokenizer's chat template and rendered probe."""
    probe_text = render_chat_prompt(
        tokenizer, RENDER_PROBE, chat_template_kwargs=chat_template_kwargs
    )
    return sha256_json(
        {
            "chat_template": getattr(tokenizer, "chat_template", None),
            "probe": probe_text,
            "vocab_size": int(getattr(tokenizer, "vocab_size", 0) or 0),
        }
    )


def _tokenizer_fingerprint(tokenizer: Any) -> str:
    return tokenizer_basic_fingerprint(tokenizer, include_class=True, include_chat_template=False)


class _TruncatedRouterBackbone:
    """Wrapper holding a frozen HF causal LM truncated cleanly after decoder layer ``layer``."""

    def __init__(self, model: Any, *, layer: int, num_layers_original: int) -> None:
        import torch

        owner, attr, layer_list = _find_decoder_layers(model)
        if layer < 1 or layer > len(layer_list):
            raise ContractMismatch(
                (
                    f"Router layer={layer} is out of range [1, {len(layer_list)}] for "
                    f"{type(model).__name__}."
                ),
                errors=(f"layer {layer} out of range [1, {len(layer_list)}]",),
            )
        truncated = torch.nn.ModuleList(list(layer_list)[:layer])
        setattr(owner, attr, truncated)
        self.model = model
        self.layer = layer
        self.num_layers_original = num_layers_original
        self.target_layer_module = truncated[-1]
        self.device = next(model.parameters()).device

    def extract_last_token(self, input_ids: Any, attention_mask: Any) -> Any:
        """Run forward up to layer ``self.layer`` and return raw last-token residual state."""
        import torch

        captured: list[Any] = []

        class _StopAfterLayer(Exception):
            pass

        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            hidden = out[0] if isinstance(out, tuple) else out
            captured.append(hidden[:, -1, :].detach().float().cpu())
            raise _StopAfterLayer()

        handle = self.target_layer_module.register_forward_hook(_hook)
        try:
            with torch.inference_mode():
                runner = extract_base_decoder(self.model) or self.model
                try:
                    runner(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                        return_dict=True,
                    )
                except _StopAfterLayer:
                    pass
        finally:
            handle.remove()
        if not captured:
            raise RuntimeError(
                f"Failed to capture hidden state from truncated decoder layer {self.layer}."
            )
        return captured[0]


def load_router_backbone(
    model_id: str,
    *,
    layer: int | str = "auto",
    device: str = "auto",
    expected_chat_template_sha256: str | None = None,
    expected_tokenizer_fingerprint: str | None = None,
    expected_hidden_size: int | None = None,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> tuple[_TruncatedRouterBackbone, Any]:
    """Load any HF causal LM truncated cleanly after ``layer`` (``auto`` -> ``min(12, L // 2)``)."""

    def _check_tok(tok: Any) -> None:
        if expected_tokenizer_fingerprint is not None:
            actual = _tokenizer_fingerprint(tok)
            if actual != expected_tokenizer_fingerprint:
                raise ContractMismatch(
                    f"Router tokenizer_fingerprint drift on reload for {model_id!r}.",
                    errors=(
                        (
                            f"expected tokenizer_fingerprint {expected_tokenizer_fingerprint}, "
                            f"got {actual}"
                        ),
                    ),
                )
        if expected_chat_template_sha256 is not None:
            actual_tpl = compute_chat_template_sha256(
                tok, chat_template_kwargs=chat_template_kwargs
            )
            if actual_tpl != expected_chat_template_sha256:
                raise ContractMismatch(
                    f"Router chat_template_sha256 drift on reload for {model_id!r}.",
                    errors=(
                        (
                            f"expected chat_template_sha256 {expected_chat_template_sha256}, "
                            f"got {actual_tpl}"
                        ),
                    ),
                )

    model, tokenizer, torch_dev = load_frozen_causal_backbone(
        model_id,
        device=device,
        expected_hidden_size=expected_hidden_size,
        tokenizer_validator=_check_tok,
        freeze=False,
    )
    _, _, layer_list = _find_decoder_layers(model)
    num_layers = len(layer_list)
    resolved_layer = min(12, max(1, num_layers // 2)) if layer == "auto" else int(layer)
    wrapper = _TruncatedRouterBackbone(model, layer=resolved_layer, num_layers_original=num_layers)
    model.to(torch_dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    wrapper.device = next(model.parameters()).device
    return wrapper, tokenizer


def extract_single_router_hidden(
    backbone: _TruncatedRouterBackbone,
    tokenizer: Any,
    *,
    messages: Sequence[Mapping[str, Any]],
    max_seq_len: int = 4096,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> Any:
    """Render, left-truncate to ``max_seq_len`` preserving generation header, and last-token pool."""
    import torch

    prefix = _prompt_prefix_messages(messages) or list(messages)
    rendered = render_chat_prompt(tokenizer, prefix, chat_template_kwargs=chat_template_kwargs)
    ids = list(tokenizer.encode(rendered, add_special_tokens=True))
    ids = ids[-max_seq_len:] if len(ids) > max_seq_len else ids
    inp = torch.tensor([ids], dtype=torch.long, device=backbone.device)
    return backbone.extract_last_token(inp, torch.ones_like(inp))[0].numpy()


# ---------------------------------------------------------------------------
# RouterMLPHead & Masked Multi-Label BCE Training (lazy torch)
# ---------------------------------------------------------------------------


def _build_router_head(
    hidden_size: int, num_candidates: int, hidden_dim: int, dropout: float
) -> Any:
    import torch
    import torch.nn.functional as F

    class RouterMLPHead(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = torch.nn.LayerNorm(hidden_size, eps=LAYER_NORM_EPS)
            self.fc1 = torch.nn.Linear(hidden_size, hidden_dim)
            self.drop = torch.nn.Dropout(dropout)
            self.fc2 = torch.nn.Linear(hidden_dim, num_candidates)

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            return self.fc2(self.drop(F.gelu(self.fc1(self.norm(h)))))

    return RouterMLPHead()


def _masked_bce_loss(logits: Any, targets: Any, mask: Any) -> Any:
    import torch.nn.functional as F

    return (
        F.binary_cross_entropy_with_logits(logits, targets, reduction="none") * mask
    ).sum() / mask.sum().clamp_min(1.0)


def _fit_router_head(
    train_data: tuple[Any, Any, Any],
    sel_data: tuple[Any, Any, Any] | None,
    hp: Mapping[str, Any],
    device: Any,
) -> dict[str, Any]:
    import torch

    h_tr, y_tr, m_tr = (t.to(device).float() for t in train_data)
    has_sel = sel_data is not None and int(sel_data[0].shape[0]) > 0
    h_s, y_s, m_s = (
        tuple(t.to(device).float() for t in sel_data)
        if (has_sel and sel_data is not None)
        else (None, None, None)
    )
    n = int(h_tr.shape[0])
    hidden_size = int(h_tr.shape[1])
    num_c = int(y_tr.shape[1])
    use_lrs = tuple(hp["lrs"]) if has_sel else (tuple(hp["lrs"])[:1] or (3e-4,))

    def _eval(head: Any, hx: Any, yx: Any, mx: Any) -> float:
        with torch.no_grad():
            return float(_masked_bce_loss(head(hx), yx, mx))

    res = run_mlp_head_sweep(
        configs=[{"lr": float(lr)} for lr in use_lrs],
        build_head=lambda _c: _build_router_head(
            hidden_size, num_c, int(hp["hidden_dim"]), float(hp["dropout"])
        ),
        batch_loss_fn=lambda head, idx: _masked_bce_loss(head(h_tr[idx]), y_tr[idx], m_tr[idx]),
        eval_train_fn=lambda head: _eval(head, h_tr, y_tr, m_tr),
        eval_select_fn=(lambda head: _eval(head, h_s, y_s, m_s)) if has_sel else None,
        n_train=n,
        batch_size=int(hp["batch_size"]),
        seed=int(hp["seed"]),
        device=device,
    )
    return {
        "head": res["head"],
        "lr": res["best_cfg"]["lr"],
        "best_epoch": res["best_epoch"],
        "select_loss": res["select_loss"],
        "train_loss": res["train_loss"],
        "steps_completed": res["steps_completed"],
        "sweep": res["sweep"],
    }


def _calibrate_router_temperatures(
    logits: Any, targets: Any, mask: Any, candidates: Sequence[str]
) -> tuple[float, dict[str, float], bool]:
    """Calibrate global ``T`` and per-candidate ``T_m`` (inheriting ``T`` when ``< 20`` or constant)."""
    import torch.nn.functional as F

    if logits is None or int(logits.shape[0]) == 0 or float(mask.sum()) <= 0.0:
        return 1.0, {m: 1.0 for m in candidates}, False
    logits_d = logits.double()
    targets_d = targets.double()
    mask_d = mask.double()
    global_t = fit_temperature(
        lambda t: float(
            (
                (
                    F.binary_cross_entropy_with_logits(logits_d / t, targets_d, reduction="none")
                    * mask_d
                ).sum()
                / mask_d.sum().clamp_min(1.0)
            ).item()
        )
    )
    per_cand: dict[str, float] = {}
    for j, m in enumerate(candidates):
        col_mask = mask_d[:, j] > 0.5
        if int(col_mask.sum().item()) < MIN_PER_CANDIDATE_TEMP_SAMPLES:
            per_cand[m] = global_t
            continue
        col_y = targets_d[col_mask, j]
        if float(col_y.min().item()) == float(col_y.max().item()):
            per_cand[m] = global_t
            continue
        col_z = logits_d[col_mask, j]
        per_cand[m] = fit_temperature(
            lambda t, _z=col_z, _y=col_y: float(
                F.binary_cross_entropy_with_logits(_z / t, _y).item()
            )
        )
    return global_t, per_cand, True


def _evaluate_router_report_fold(
    *,
    trained_policy: RouterPolicy,
    rep_complete_rows: Sequence[tuple[dict[str, float], dict[str, float]]],
    candidates: Sequence[str],
    fallback_model: str,
    per_cand_t: Mapping[str, float],
    pricing: Mapping[str, float] | None,
    max_quality_drop: float,
    seed: int,
    eval_mode: str,
    strict_gate: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if eval_mode == "none":
        return (
            {
                "complete_groups_count": 0,
                "fallback": None,
                "router": None,
                "oracle": None,
                "quality_drop": None,
                "quality_drop_ci": None,
                "cost_savings_pct": None,
                "offload_rate": None,
                "ece": None,
                "pareto_curve": [],
                "per_candidate": {},
            },
            {
                "status": "not_applicable",
                "verdict": "not_evaluated",
                "certified": False,
                "blocks_export": False,
                "reason": "Evaluation skipped (eval_mode=none).",
            },
        )
    eval_res = trained_policy.evaluate(rep_complete_rows)
    fb_scores = []
    rt_scores = []
    ece_preds = []
    ece_obs = []
    pred_sums = {m: 0.0 for m in candidates}
    score_sums = {m: 0.0 for m in candidates}
    routed_cnts = {m: 0 for m in candidates}
    for probs, scores in rep_complete_rows:
        chosen = trained_policy.route(probs)
        fb_scores.append(scores[fallback_model])
        rt_scores.append(scores[chosen])
        routed_cnts[chosen] += 1
        for m in candidates:
            ece_preds.append(probs[m])
            ece_obs.append(scores[m])
            pred_sums[m] += probs[m]
            score_sums[m] += scores[m]

    n_rep = len(rep_complete_rows)
    ci = bootstrap_quality_drop_ci(fb_scores, rt_scores, resamples=1000, seed=seed)
    report_eval = {
        "complete_groups_count": n_rep,
        "fallback": {"model": fallback_model, "quality": eval_res["fallback_quality"]},
        "router": {"quality": eval_res["routed_quality"], "shares": eval_res["routed_shares"]},
        "oracle": {"quality": eval_res["oracle_quality"]},
        "quality_drop": eval_res["quality_drop"],
        "quality_drop_ci": ci,
        "cost_savings_pct": eval_res["cost_savings_pct"],
        "offload_rate": eval_res["offload_rate"],
        "ece": expected_calibration_error(ece_preds, ece_obs) if ece_preds else None,
        "pareto_curve": trained_policy.sweep(rep_complete_rows) if rep_complete_rows else [],
        "per_candidate": {
            m: {
                "observed_complete": n_rep,
                "mean_predicted_prob": round(pred_sums[m] / n_rep, 6) if n_rep else None,
                "mean_true_score": round(score_sums[m] / n_rep, 6) if n_rep else None,
                "routed_share": round(routed_cnts[m] / n_rep, 6) if n_rep else 0.0,
                "temperature": round(float(per_cand_t[m]), 6),
                "price": pricing[m] if pricing is not None else None,
            }
            for m in candidates
        },
    }
    ship_gate = evaluate_router_ship_gate(
        complete_groups=n_rep,
        quality_drop=eval_res["quality_drop"],
        quality_drop_ci_high=ci["ci_high"],
        max_quality_drop=max_quality_drop,
        cost_savings_pct=eval_res["cost_savings_pct"],
        offload_rate=eval_res["offload_rate"],
        policy=trained_policy.policy,
        strict_gate=strict_gate,
    )
    return report_eval, ship_gate


def _write_router_bundle(
    output_dir: Path,
    head: Any,
    *,
    meta: Mapping[str, Any],
    prep: Mapping[str, Any],
    split_manifest: Mapping[str, Any],
    split_manifest_sha: str,
    fit: Mapping[str, Any],
    report_eval: Mapping[str, Any],
    ship_gate_summary: Mapping[str, Any],
) -> tuple[Path, dict[str, Any], str]:
    import safetensors.torch as st_torch

    bundle_dir = Path(output_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    head_file = "router_head.safetensors"
    config_file = "router_config.json"
    eval_file = "eval_report.json"
    st_torch.save_file(
        {k: v.detach().float().cpu().contiguous() for k, v in head.state_dict().items()},
        str(bundle_dir / head_file),
    )
    candidates = prep["candidates"]
    fallback_model = prep["fallback_model"]
    fp = router_fingerprint(candidates, fallback_model)
    write_json_file(
        bundle_dir / config_file,
        {
            "format": "router_bundle",
            "format_version": 1,
            "candidates": candidates,
            "route_order": prep["route_order"],
            "fallback_model": fallback_model,
            "fingerprint": fp,
            "pricing": prep["pricing"],
            "policy": meta["policy_kind"],
            "lambda": meta["chosen_lambda"],
            "threshold": meta["chosen_threshold"],
            "temperature": round(float(meta["global_t"]), 6),
            "temperatures": {m: round(float(t), 6) for m, t in meta["per_cand_t"].items()},
            "calibrated": meta["calibrated"],
            "max_quality_drop": meta["max_quality_drop"],
            "head_file": head_file,
            "adapter": {"kind": "frozen_head"},
            "head": {
                "kind": "mlp",
                "hidden": meta["hidden_dim"],
                "activation": "gelu_erf",
                "layer_norm_eps": LAYER_NORM_EPS,
                "dropout": meta["dropout"],
            },
            "pooling": "last_token",
            "truncation_side": "left",
            "layer": meta["resolved_layer"],
            "hidden_size": meta["hidden_size"],
            "max_seq_len": meta["max_seq_len"],
            "chat_template_kwargs": meta["chat_tpl_kwargs"],
            "chat_template_sha256": meta["chat_tpl_sha"],
            "base_model": meta["model_id"],
            "base_model_revision": meta["base_rev"],
            "tokenizer_fingerprint": meta["tok_fp"],
        },
    )
    eval_report = {
        "kind": "router",
        "base_model": meta["model_id"],
        "layer": meta["resolved_layer"],
        "candidates": candidates,
        "fallback_model": fallback_model,
        "policy": meta["policy_kind"],
        "lambda": meta["chosen_lambda"],
        "threshold": meta["chosen_threshold"],
        "max_quality_drop": meta["max_quality_drop"],
        "complete_groups_count": prep["complete_groups_count"],
        "split": split_manifest["counts"],
        "split_complete": split_manifest["complete_counts"],
        "split_manifest_sha256": split_manifest_sha,
        "candidate_coverage": prep["candidate_coverage"],
        "training": {
            "lr": fit["lr"],
            "best_epoch": fit["best_epoch"],
            "select_loss": fit["select_loss"],
            "train_loss": fit["train_loss"],
            "sweep": fit["sweep"],
        },
        "report_fold": report_eval,
        "ship_gate": ship_gate_summary,
    }
    write_json_file(bundle_dir / eval_file, eval_report)
    _, manifest_sha = write_bundle_manifest(
        bundle_dir,
        kind="router",
        config_filename=config_file,
        head_filename=head_file,
        eval_report_filename=eval_file,
        split_manifest_sha256=split_manifest_sha,
        base_model=meta["model_id"],
        base_model_revision=meta["base_rev"],
        tokenizer_fingerprint=meta["tok_fp"],
        extra={
            "fingerprint": fp,
            "layer": meta["resolved_layer"],
            "chat_template_sha256": meta["chat_tpl_sha"],
        },
    )
    return bundle_dir, eval_report, manifest_sha


def _select_router_policy(
    *,
    prep: Mapping[str, Any],
    sel_idx: Sequence[int],
    sel_logits: Any,
    global_t: float,
    per_cand_t: Mapping[str, float],
    calibrated: bool,
    max_quality_drop: float,
) -> tuple[RouterPolicy, str, float | None, float | None]:
    candidates = prep["candidates"]
    route_order = prep["route_order"]
    fallback_model = prep["fallback_model"]
    pricing = prep["pricing"]
    groups = prep["groups"]
    complete_mask = prep["complete_mask"]
    use_utility = pricing is not None and pricing.get(fallback_model, 0.0) > 0.0
    policy_kind = "utility" if use_utility else "threshold"
    base_policy = RouterPolicy(
        candidates=candidates,
        route_order=route_order,
        fallback_model=fallback_model,
        policy=policy_kind,
        temperature=global_t,
        temperatures=per_cand_t,
        pricing=pricing,
        max_quality_drop=max_quality_drop,
        calibrated=calibrated,
    )
    sel_complete = (
        [
            (base_policy.probabilities(sel_logits[li].tolist()), dict(groups[gi].scores))
            for li, gi in enumerate(sel_idx)
            if complete_mask[gi]
        ]
        if (sel_idx and sel_logits is not None)
        else []
    )
    chosen_lambda = (
        base_policy.choose_lambda(sel_complete, max_quality_drop=max_quality_drop)
        if (sel_complete and use_utility)
        else None
    )
    chosen_threshold = (
        base_policy.choose_threshold(sel_complete, max_quality_drop=max_quality_drop)
        if (sel_complete and not use_utility)
        else None
    )
    trained_policy = RouterPolicy(
        candidates=candidates,
        route_order=route_order,
        fallback_model=fallback_model,
        policy=policy_kind,
        lambda_=chosen_lambda,
        threshold=chosen_threshold,
        temperature=global_t,
        temperatures=per_cand_t,
        pricing=pricing,
        max_quality_drop=max_quality_drop,
        calibrated=calibrated,
    )
    return trained_policy, policy_kind, chosen_lambda, chosen_threshold


def run_router_recipe(
    recipe: Any,
    *,
    rows: Sequence[Mapping[str, Any]],
    run_dir: Path,
    output_dir: Path,
    eval_mode: str = "fast",
    verbose: bool = False,
) -> Any:
    """Train, calibrate, evaluate, and package a ``router_bundle`` specialist."""
    import torch

    from actuator.adapters.specialist import SpecialistRunResult

    _ = verbose, run_dir
    started = time.perf_counter()
    r_cfg = getattr(recipe.transform, "router", None)
    max_quality_drop = float(
        getattr(r_cfg, "max_quality_drop", 0.02) if r_cfg is not None else 0.02
    )
    layer_cfg = getattr(r_cfg, "layer", "auto") if r_cfg is not None else "auto"
    max_seq_len = int(getattr(r_cfg, "max_seq_len", 4096) if r_cfg is not None else 4096)
    seed = int(getattr(recipe.run, "seed", 42))
    device_spec = str(getattr(recipe.trainer_settings, "device", None) or "auto")
    model_id = str(recipe.model or DEFAULT_ROUTER_MODEL)
    chat_tpl_kwargs = {"add_generation_prompt": True, "enable_thinking": False}
    hp = {
        "hidden_dim": int(
            getattr(r_cfg, "hidden_dim", DEFAULT_HIDDEN_DIM)
            if r_cfg is not None
            else DEFAULT_HIDDEN_DIM
        ),
        "dropout": float(
            getattr(r_cfg, "dropout", DEFAULT_DROPOUT) if r_cfg is not None else DEFAULT_DROPOUT
        ),
        "batch_size": int(getattr(r_cfg, "batch_size", 64) if r_cfg is not None else 64),
        "lrs": tuple(getattr(r_cfg, "lrs", DEFAULT_LRS) if r_cfg is not None else DEFAULT_LRS),
        "seed": seed,
    }
    prep = prepare_router_groups(
        rows,
        configured_candidates=getattr(r_cfg, "candidates", None) if r_cfg is not None else None,
        rubric=getattr(r_cfg, "rubric", None) if r_cfg is not None else None,
        score_range=getattr(r_cfg, "score_range", None) if r_cfg is not None else None,
        configured_pricing=getattr(r_cfg, "pricing", None) if r_cfg is not None else None,
        configured_fallback=getattr(r_cfg, "fallback", None) if r_cfg is not None else None,
    )
    groups = prep["groups"]
    candidates = prep["candidates"]
    fallback_model = prep["fallback_model"]
    pricing = prep["pricing"]
    complete_mask = prep["complete_mask"]
    split_idx = (
        {"train": list(range(len(groups))), "select": [], "report": []}
        if eval_mode == "none"
        else group_split_indices(
            [g.split_key or g.group_key for g in groups],
            seed=seed,
            select_fraction=float(
                getattr(r_cfg, "select_fraction", 0.15) if r_cfg is not None else 0.15
            ),
            report_fraction=float(
                getattr(r_cfg, "report_fraction", 0.15) if r_cfg is not None else 0.15
            ),
            eligible_for_eval=complete_mask,
        )
    )
    split_manifest, split_manifest_sha = build_split_manifest(
        seed,
        split_idx,
        extra={
            "complete_counts": {
                k: sum(1 for i in v if complete_mask[i]) for k, v in split_idx.items()
            }
        },
    )

    backbone, tokenizer = load_router_backbone(
        model_id, layer=layer_cfg, device=device_spec, chat_template_kwargs=chat_tpl_kwargs
    )
    resolved_layer = backbone.layer
    base_rev = getattr(getattr(backbone.model, "config", None), "_commit_hash", None)
    chat_tpl_sha = compute_chat_template_sha256(tokenizer, chat_template_kwargs=chat_tpl_kwargs)
    tok_fp = _tokenizer_fingerprint(tokenizer)
    h_all = torch.stack(
        [
            torch.from_numpy(
                extract_single_router_hidden(
                    backbone,
                    tokenizer,
                    messages=g.messages,
                    max_seq_len=max_seq_len,
                    chat_template_kwargs=chat_tpl_kwargs,
                )
            ).float()
            for g in groups
        ],
        dim=0,
    )
    hidden_size = int(h_all.shape[1])
    release_torch_model(backbone)

    y_all = torch.zeros((len(groups), len(candidates)), dtype=torch.float32)
    m_all = torch.zeros((len(groups), len(candidates)), dtype=torch.float32)
    for i, g in enumerate(groups):
        for j, cand in enumerate(candidates):
            if cand in g.scores:
                y_all[i, j], m_all[i, j] = float(g.scores[cand]), 1.0

    tr_idx = split_idx["train"]
    sel_idx = split_idx["select"]
    rep_idx = split_idx["report"]
    if not tr_idx:
        raise ActuatorRefusal("Router training split has 0 prompt groups.")
    fit = _fit_router_head(
        (h_all[tr_idx], y_all[tr_idx], m_all[tr_idx]),
        (h_all[sel_idx], y_all[sel_idx], m_all[sel_idx]) if sel_idx else None,
        hp,
        resolve_torch_device(device_spec),
    )
    head = fit["head"]

    sel_logits = None
    if sel_idx:
        with torch.no_grad():
            sel_logits = head(h_all[sel_idx].float()).cpu()
    global_t, per_cand_t, calibrated = _calibrate_router_temperatures(
        sel_logits,
        y_all[sel_idx] if sel_idx else None,
        m_all[sel_idx] if sel_idx else None,
        candidates,
    )
    trained_policy, policy_kind, chosen_lambda, chosen_threshold = _select_router_policy(
        prep=prep,
        sel_idx=sel_idx,
        sel_logits=sel_logits,
        global_t=global_t,
        per_cand_t=per_cand_t,
        calibrated=calibrated,
        max_quality_drop=max_quality_drop,
    )

    rep_complete_rows: list[tuple[dict[str, float], dict[str, float]]] = []
    if rep_idx and eval_mode != "none":
        with torch.no_grad():
            rep_logits = head(h_all[rep_idx].float()).cpu()
        rep_complete_rows = [
            (trained_policy.probabilities(rep_logits[li].tolist()), dict(groups[gi].scores))
            for li, gi in enumerate(rep_idx)
            if complete_mask[gi]
        ]
    report_eval, ship_gate_summary = _evaluate_router_report_fold(
        trained_policy=trained_policy,
        rep_complete_rows=rep_complete_rows,
        candidates=candidates,
        fallback_model=fallback_model,
        per_cand_t=per_cand_t,
        pricing=pricing,
        max_quality_drop=max_quality_drop,
        seed=seed,
        eval_mode=eval_mode,
        strict_gate=bool(getattr(recipe, "strict_gate", False)),
    )
    meta_doc = {
        "model_id": model_id,
        "base_rev": base_rev,
        "tok_fp": tok_fp,
        "chat_tpl_kwargs": chat_tpl_kwargs,
        "chat_tpl_sha": chat_tpl_sha,
        "resolved_layer": resolved_layer,
        "hidden_size": hidden_size,
        "max_seq_len": max_seq_len,
        "hidden_dim": hp["hidden_dim"],
        "dropout": hp["dropout"],
        "policy_kind": policy_kind,
        "chosen_lambda": chosen_lambda,
        "chosen_threshold": chosen_threshold,
        "global_t": global_t,
        "per_cand_t": per_cand_t,
        "calibrated": calibrated,
        "max_quality_drop": max_quality_drop,
    }
    bundle_dir, eval_report, manifest_sha = _write_router_bundle(
        output_dir,
        head,
        meta=meta_doc,
        prep=prep,
        split_manifest=split_manifest,
        split_manifest_sha=split_manifest_sha,
        fit=fit,
        report_eval=report_eval,
        ship_gate_summary=ship_gate_summary,
    )
    elapsed = time.perf_counter() - started
    return SpecialistRunResult(
        kind="router",
        output_dir=bundle_dir,
        bundle_dir=bundle_dir,
        bundle_manifest_sha256=manifest_sha,
        artifact_kind="router_bundle",
        steps_completed=int(fit["steps_completed"]),
        train_loss=fit["train_loss"],
        elapsed_seconds=elapsed,
        eval_report=eval_report,
        training_summary={
            "method": "router",
            "base_model": model_id,
            "layer": resolved_layer,
            "candidates": candidates,
            "fallback_model": fallback_model,
            "policy": policy_kind,
            "lambda": chosen_lambda,
            "threshold": chosen_threshold,
            "complete_groups_count": prep["complete_groups_count"],
            "report_complete_groups": sum(1 for i in rep_idx if complete_mask[i]),
            "steps_completed": int(fit["steps_completed"]),
            "train_loss": fit["train_loss"],
            "elapsed_seconds": round(elapsed, 3),
            "bundle_manifest_sha256": manifest_sha,
        },
        ship_gate_summary=ship_gate_summary,
    )


__all__ = [
    "DEFAULT_ROUTER_MODEL",
    "RENDER_PROBE",
    "PromptGroup",
    "_find_decoder_layers",
    "compute_chat_template_sha256",
    "extract_single_router_hidden",
    "load_router_backbone",
    "prepare_router_groups",
    "run_router_recipe",
]
