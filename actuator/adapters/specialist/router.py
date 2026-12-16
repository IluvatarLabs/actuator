"""Model-agnostic frozen-backbone ``router`` specialist workflow.

Accepts either canonical per-``(prompt, model)`` trace rows or per-prompt score matrices
across ``>= 2`` candidate models. Splits strictly by ``group_id`` / ``session_id`` / normalized
prompt key so prompts never leak across ``train`` / ``select_fold`` / ``report_fold``, enforces
complete-score counterfactual groups for policy selection and evaluation (``< 10`` complete
groups on untouched ``report_fold`` -> ``inconclusive``, never ``certified``), truncates any
HF causal LM structurally after intermediate layer ``layer`` (``auto`` -> ``min(12, L // 2)``),
trains a masked multi-label BCE ``RouterMLPHead``, calibrates per-candidate temperatures,
solves exact piecewise-linear upper-envelope ``lambda`` (or degrades cleanly to ``threshold``
when pricing is absent), and evaluates 3-way ``fallback`` vs ``router`` vs ``oracle`` metrics
with 95% bootstrap CI and deduplicated non-dominated Pareto curve.
"""

from __future__ import annotations

import gc
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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

DEFAULT_ROUTER_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_HIDDEN_DIM = 256
DEFAULT_DROPOUT = 0.15
LAYER_NORM_EPS = 1e-5
DEFAULT_LRS: tuple[float, ...] = (3e-4, 1e-3)
WEIGHT_DECAY = 1e-2
GRAD_CLIP = 1.0
EPOCHS_SMALL = 80
EPOCHS_LARGE = 50
SMALL_N = 200
PATIENCE = 12
MIN_PER_CANDIDATE_TEMP_SAMPLES = 20

RENDER_PROBE: tuple[dict[str, str], ...] = (
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Summarize router contract probe."},
)


# ---------------------------------------------------------------------------
# Pure-Python dataset grouping & counterfactual preparation (zero torch)
# ---------------------------------------------------------------------------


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
    value: Any,
    *,
    score_range: tuple[float, float] | None = None,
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
                    f"Invalid router score_range {score_range!r}: upper bound must exceed lower bound."
                )
            fval = (fval - lo) / (hi - lo)
            return min(1.0, max(0.0, fval))
        if fval < 0.0 or fval > 1.0:
            raise ActuatorRefusal(
                f"Router score {value!r} is outside [0.0, 1.0] and no score_range is configured. "
                "Normalize scores to [0, 1] or set transform.router.score_range (e.g. [1, 5])."
            )
        return fval
    return None


def _prompt_prefix_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """Normalize chat messages and defensively strip trailing ``assistant``/``tool`` completion
    turns (keeping only the prompt prefix through the last ``user`` turn) to prevent train/serve
    skew and target leakage."""
    normalized: list[dict[str, str]] = []
    for turn in messages:
        if isinstance(turn, Mapping) and "role" in turn:
            role = str(turn["role"]).strip().lower()
            if role == "developer":
                role = "system"
            elif role == "model":
                role = "assistant"
            content = turn.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False, sort_keys=True, default=str)
            normalized.append({"role": role, "content": content})
    if not normalized:
        return []
    last_user_idx: int | None = None
    for idx, turn in enumerate(normalized):
        if turn["role"] == "user":
            last_user_idx = idx
    if last_user_idx is not None:
        return normalized[: last_user_idx + 1]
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


def prepare_router_groups(
    rows: Sequence[Mapping[str, Any]],
    *,
    configured_candidates: Sequence[str] | None = None,
    rubric: str | None = None,
    score_range: tuple[float, float] | None = None,
    configured_pricing: Mapping[str, float] | None = None,
    configured_fallback: str | None = None,
) -> dict[str, Any]:
    """Ingest per-``(prompt, model)`` traces OR per-prompt score matrices into prompt groups.

    Returns canonical ``groups``, ``candidates``, ``fallback_model``, ``pricing``,
    ``route_order``, ``complete_mask``, ``complete_groups_count``, and ``candidate_coverage``.
    """
    if not rows:
        raise ActuatorRefusal("Router recipe received 0 training rows.")

    grouped_scores: dict[str, dict[str, list[float]]] = {}
    grouped_costs: dict[str, dict[str, list[float]]] = {}
    grouped_msgs: dict[str, list[dict[str, str]]] = {}
    grouped_split_keys: dict[str, str] = {}
    observed_models: list[str] = []

    def _note_model(m: str) -> None:
        if m not in observed_models:
            observed_models.append(m)

    for row in rows:
        messages = _coerce_messages(row)
        meta = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
        metrics = row.get("metrics") if isinstance(row.get("metrics"), Mapping) else {}
        scores_raw = row.get("scores")
        if not isinstance(scores_raw, Mapping) or not scores_raw:
            continue

        row_model = meta.get("model") or row.get("model")
        is_trace_row = isinstance(row_model, str) and bool(row_model.strip())
        if is_trace_row and rubric is not None and rubric not in scores_raw:
            continue

        # Counterfactual grouping: explicit group_id if present, else normalized prompt prefix.
        # NEVER merge distinct prompts by session_id; session_id is strictly for split grouping.
        raw_gid = row.get("group_id") if row.get("group_id") is not None else meta.get("group_id")
        if isinstance(raw_gid, str):
            raw_gid = raw_gid.strip() or None
        gkey = str(raw_gid) if raw_gid is not None else normalize_prompt_key(messages)

        raw_sid = row.get("session_id") if row.get("session_id") is not None else meta.get("session_id")
        if isinstance(raw_sid, str):
            raw_sid = raw_sid.strip() or None

        if is_trace_row:
            # Per-(prompt, model) trace row (canonical Actuator router trace format)
            model_name = row_model.strip()
            score_val: float | None = None
            if rubric is not None:
                score_val = _coerce_numeric_score(scores_raw[rubric], score_range=score_range)
            else:
                numeric_vals = [
                    s
                    for v in scores_raw.values()
                    if (s := _coerce_numeric_score(v, score_range=score_range)) is not None
                ]
                if numeric_vals:
                    score_val = sum(numeric_vals) / len(numeric_vals)
            if score_val is None:
                continue
            if gkey not in grouped_msgs:
                grouped_msgs[gkey] = messages
                grouped_scores[gkey] = {}
                grouped_costs[gkey] = {}
            if gkey not in grouped_split_keys and raw_sid is not None:
                grouped_split_keys[gkey] = str(raw_sid)
            _note_model(model_name)
            grouped_scores[gkey].setdefault(model_name, []).append(score_val)
            raw_cost = metrics.get("cost_usd")
            if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool) and math.isfinite(float(raw_cost)) and float(raw_cost) >= 0.0:
                grouped_costs[gkey].setdefault(model_name, []).append(float(raw_cost))
        else:
            # Per-prompt score matrix row: {"messages": [...], "scores": {model: score}, "costs"?: {...}}
            costs_map = row.get("costs") if isinstance(row.get("costs"), Mapping) else {}
            parsed_entries: list[tuple[str, float, float | None]] = []
            for cand_key, raw_score in scores_raw.items():
                model_name = str(cand_key).strip()
                if not model_name:
                    continue
                sval = _coerce_numeric_score(raw_score, score_range=score_range)
                if sval is None:
                    continue
                raw_c = costs_map.get(cand_key)
                cval: float | None = None
                if isinstance(raw_c, (int, float)) and not isinstance(raw_c, bool) and math.isfinite(float(raw_c)) and float(raw_c) >= 0.0:
                    cval = float(raw_c)
                parsed_entries.append((model_name, sval, cval))
            if not parsed_entries:
                continue
            if gkey not in grouped_msgs:
                grouped_msgs[gkey] = messages
                grouped_scores[gkey] = {}
                grouped_costs[gkey] = {}
            if gkey not in grouped_split_keys and raw_sid is not None:
                grouped_split_keys[gkey] = str(raw_sid)
            for model_name, sval, cval in parsed_entries:
                _note_model(model_name)
                grouped_scores[gkey].setdefault(model_name, []).append(sval)
                if cval is not None:
                    grouped_costs[gkey].setdefault(model_name, []).append(cval)

    if configured_candidates:
        candidates = [str(c).strip() for c in configured_candidates if str(c).strip()]
    else:
        candidates = list(observed_models)

    candidates = list(dict.fromkeys(candidates))
    if len(candidates) < 2:
        raise ActuatorRefusal(
            f"Router requires at least 2 candidate models, found {candidates!r}."
        )
    cand_set = set(candidates)

    groups: list[PromptGroup] = []
    cand_score_sums = {m: 0.0 for m in candidates}
    cand_score_counts = {m: 0 for m in candidates}
    cand_cost_sums = {m: 0.0 for m in candidates}
    cand_cost_counts = {m: 0 for m in candidates}

    for gkey, msgs in grouped_msgs.items():
        s_map: dict[str, float] = {}
        c_map: dict[str, float] = {}
        for m in candidates:
            vals = grouped_scores[gkey].get(m)
            if vals:
                mean_s = sum(vals) / len(vals)
                s_map[m] = mean_s
                cand_score_sums[m] += mean_s
                cand_score_counts[m] += 1
            c_vals = grouped_costs[gkey].get(m)
            if c_vals:
                mean_c = sum(c_vals) / len(c_vals)
                c_map[m] = mean_c
                cand_cost_sums[m] += mean_c
                cand_cost_counts[m] += 1
        if s_map:
            groups.append(
                PromptGroup(
                    group_key=gkey,
                    messages=msgs,
                    scores=s_map,
                    costs=c_map,
                    split_key=grouped_split_keys.get(gkey) or gkey,
                )
            )

    if not groups:
        raise ActuatorRefusal(
            "Router dataset contained 0 prompt groups with valid numeric scores for candidates "
            f"{candidates!r}."
        )

    # Resolve pricing (explicit pricing overrides mean metrics.cost_usd)
    pricing: dict[str, float] | None = None
    if configured_pricing is not None:
        pricing = {str(k): float(v) for k, v in configured_pricing.items() if str(k) in cand_set}
        if not all(m in pricing for m in candidates):
            # Fill missing candidates from trace costs if available
            for m in candidates:
                if m not in pricing and cand_cost_counts[m] > 0:
                    pricing[m] = cand_cost_sums[m] / cand_cost_counts[m]
            if not all(m in pricing for m in candidates):
                pricing = None
    elif all(cand_cost_counts[m] > 0 for m in candidates):
        pricing = {m: cand_cost_sums[m] / cand_cost_counts[m] for m in candidates}

    # Resolve fallback_model
    if configured_fallback is not None:
        fallback_model = str(configured_fallback)
        if fallback_model not in cand_set:
            raise ActuatorRefusal(
                f"Configured router fallback {fallback_model!r} is not in candidates {candidates!r}."
            )
    else:
        mean_scores = {
            m: (cand_score_sums[m] / cand_score_counts[m]) if cand_score_counts[m] > 0 else -1.0
            for m in candidates
        }
        fallback_model = max(
            candidates,
            key=lambda m: (
                round(mean_scores[m], 9),
                pricing[m] if pricing is not None else 0.0,
                -candidates.index(m),
            ),
        )

    others = [m for m in candidates if m != fallback_model]
    if pricing is not None:
        route_order = sorted(others, key=lambda m: (pricing[m], candidates.index(m)))
    else:
        route_order = others

    complete_mask = [all(m in g.scores for m in candidates) for g in groups]
    n_groups = len(groups)
    candidate_coverage = {
        m: {
            "observed": cand_score_counts[m],
            "total": n_groups,
            "fraction": round(cand_score_counts[m] / n_groups, 6) if n_groups else 0.0,
            "mean_score": round(cand_score_sums[m] / cand_score_counts[m], 6)
            if cand_score_counts[m] > 0
            else None,
        }
        for m in candidates
    }
    return {
        "groups": groups,
        "candidates": candidates,
        "fallback_model": fallback_model,
        "pricing": pricing,
        "route_order": route_order,
        "complete_mask": complete_mask,
        "complete_groups_count": sum(1 for ok in complete_mask if ok),
        "candidate_coverage": candidate_coverage,
    }


# ---------------------------------------------------------------------------
# Model-agnostic structural decoder-layer discovery & truncation (lazy torch)
# ---------------------------------------------------------------------------


def _find_decoder_layers(model: Any) -> tuple[Any, str, Any]:
    """Structurally locate ``(owner_module, attr_name, ModuleList)`` of primary decoder layers.

    Zero model-family whitelists: inspects the model module graph and skips vision/audio towers.
    """
    import torch

    tower_tokens = ("vision", "visual", "image", "audio", "speech", "projector", "mm_projector")
    best: tuple[int, Any, str, Any] | None = None

    for mod_name, mod in model.named_modules():
        low_path = mod_name.lower()
        if any(tok in low_path for tok in tower_tokens):
            continue
        for attr in ("layers", "blocks", "h", "decoder_layers"):
            child = getattr(mod, attr, None)
            if isinstance(child, torch.nn.ModuleList) and len(child) > 0:
                score = len(child)
                if best is None or score > best[0]:
                    best = (score, mod, attr, child)

    if best is not None:
        return best[1], best[2], best[3]

    # Fallback: reuse Actuator's fastpath structural discovery if available.
    try:
        from actuator.adapters.trl.fastpath.layer_stream import _discover_decoder_layers

        found = _discover_decoder_layers(model)
        if found:
            for mod_name, mod in model.named_modules():
                for child_name, child in mod.named_children():
                    if isinstance(child, torch.nn.ModuleList) and len(child) == len(found) and child[0] is found[0]:
                        return mod, child_name, child
    except Exception:
        pass

    raise ContractMismatch(
        f"Could not structurally locate decoder layers on backbone {type(model).__name__}.",
        errors=(f"no decoder layers found on {type(model).__name__}",),
    )


def _render_chat_prompt(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> str:
    kwargs = {"add_generation_prompt": True, "enable_thinking": False}
    if chat_template_kwargs:
        kwargs.update(dict(chat_template_kwargs))
    if getattr(tokenizer, "chat_template", None) and hasattr(tokenizer, "apply_chat_template"):
        try:
            return str(
                tokenizer.apply_chat_template(
                    list(messages),
                    tokenize=False,
                    **kwargs,
                )
            )
        except TypeError:
            # Older tokenizers that do not accept enable_thinking
            kwargs.pop("enable_thinking", None)
            return str(
                tokenizer.apply_chat_template(
                    list(messages),
                    tokenize=False,
                    **kwargs,
                )
            )
    parts = [f"{str(m.get('role', 'user')).upper()}: {m.get('content', '')}" for m in messages]
    parts.append("ASSISTANT:")
    return "\n".join(parts)


def compute_chat_template_sha256(
    tokenizer: Any,
    *,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> str:
    """Compute canonical SHA-256 of the tokenizer's chat template and rendered probe."""
    probe_text = _render_chat_prompt(tokenizer, RENDER_PROBE, chat_template_kwargs=chat_template_kwargs)
    return sha256_json(
        {
            "chat_template": getattr(tokenizer, "chat_template", None),
            "probe": probe_text,
            "vocab_size": int(getattr(tokenizer, "vocab_size", 0) or 0),
        }
    )


def _tokenizer_fingerprint(tokenizer: Any) -> str:
    return sha256_json(
        {
            "class": type(tokenizer).__name__,
            "vocab_size": int(getattr(tokenizer, "vocab_size", 0) or 0),
            "eos_token_id": getattr(tokenizer, "eos_token_id", None),
            "bos_token_id": getattr(tokenizer, "bos_token_id", None),
        }
    )


def _resolve_device(device: str) -> Any:
    import torch

    dev = str(device or "auto").strip().lower()
    if dev == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(dev)


def _resolve_dtype(device: Any) -> Any:
    import torch

    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


class _TruncatedRouterBackbone:
    """Wrapper holding a frozen HF causal LM truncated cleanly after decoder layer ``layer``."""

    def __init__(self, model: Any, *, layer: int, num_layers_original: int) -> None:
        import torch

        owner, attr, layer_list = _find_decoder_layers(model)
        if layer < 1 or layer > len(layer_list):
            raise ContractMismatch(
                f"Router layer={layer} is out of range [1, {len(layer_list)}] for {type(model).__name__}.",
                errors=(f"layer {layer} out of range [1, {len(layer_list)}]",),
            )
        # Truncate decoder stack in-place to free unused upper layers.
        truncated = torch.nn.ModuleList(list(layer_list)[:layer])
        setattr(owner, attr, truncated)
        self.model = model
        self.layer = layer
        self.num_layers_original = num_layers_original
        self.target_layer_module = truncated[-1]
        self.device = next(model.parameters()).device

    def extract_last_token(self, input_ids: Any, attention_mask: Any) -> Any:
        """Run forward up to layer ``self.layer`` and return raw last-token residual state (no final norm)."""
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
                base = None
                if hasattr(self.model, "get_decoder"):
                    try:
                        base = self.model.get_decoder()
                    except Exception:
                        base = None
                if base is None:
                    prefix = getattr(self.model, "base_model_prefix", "model")
                    cand = getattr(self.model, prefix, None) if prefix else None
                    if cand is not None and cand is not self.model:
                        base = cand
                runner = base if base is not None else self.model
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
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dev = _resolve_device(device)
    dtype = _resolve_dtype(torch_dev)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if expected_tokenizer_fingerprint is not None:
        actual_tok_fp = _tokenizer_fingerprint(tokenizer)
        if actual_tok_fp != expected_tokenizer_fingerprint:
            raise ContractMismatch(
                f"Router tokenizer_fingerprint drift on reload for {model_id!r}.",
                errors=(
                    f"expected tokenizer_fingerprint {expected_tokenizer_fingerprint}, got {actual_tok_fp}",
                ),
            )
    if expected_chat_template_sha256 is not None:
        actual = compute_chat_template_sha256(tokenizer, chat_template_kwargs=chat_template_kwargs)
        if actual != expected_chat_template_sha256:
            raise ContractMismatch(
                f"Router chat_template_sha256 drift on reload for {model_id!r}.",
                errors=(
                    f"expected chat_template_sha256 {expected_chat_template_sha256}, got {actual}",
                ),
            )
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
    if expected_hidden_size is not None and int(expected_hidden_size) > 0:
        actual_hidden = getattr(getattr(model, "config", None), "hidden_size", None)
        if isinstance(actual_hidden, int) and actual_hidden > 0 and actual_hidden != int(expected_hidden_size):
            raise ContractMismatch(
                f"Router backbone hidden_size drift for {model_id!r}: expected {expected_hidden_size}, got {actual_hidden}.",
                errors=(f"expected hidden_size {expected_hidden_size}, got {actual_hidden}",),
            )
    _owner, _attr, layer_list = _find_decoder_layers(model)
    num_layers = len(layer_list)
    if layer == "auto":
        resolved_layer = min(12, max(1, num_layers // 2))
    else:
        resolved_layer = int(layer)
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
    rendered = _render_chat_prompt(tokenizer, prefix, chat_template_kwargs=chat_template_kwargs)
    ids = list(tokenizer.encode(rendered, add_special_tokens=True))
    if len(ids) > max_seq_len:
        # Left truncation preserves the trailing assistant generation header!
        ids = ids[-max_seq_len:]
    inp = torch.tensor([ids], dtype=torch.long, device=backbone.device)
    mask = torch.ones_like(inp)
    h = backbone.extract_last_token(inp, mask)
    return h[0].numpy()


# ---------------------------------------------------------------------------
# RouterMLPHead & Masked Multi-Label BCE Training (lazy torch)
# ---------------------------------------------------------------------------


def _build_router_head(hidden_size: int, num_candidates: int, hidden_dim: int, dropout: float) -> Any:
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

    per_entry = F.binary_cross_entropy_with_logits(logits, targets, reduction="none") * mask
    denom = mask.sum().clamp_min(1.0)
    return per_entry.sum() / denom


def _fit_router_head(
    *,
    h_train: Any,
    y_train: Any,
    m_train: Any,
    h_sel: Any | None,
    y_sel: Any | None,
    m_sel: Any | None,
    seed: int,
    hidden_dim: int,
    dropout: float,
    batch_size: int,
    lrs: Sequence[float],
    device: Any,
) -> dict[str, Any]:
    import torch

    h_tr = h_train.to(device).float()
    y_tr = y_train.to(device).float()
    m_tr = m_train.to(device).float()
    has_sel = h_sel is not None and int(h_sel.shape[0]) > 0
    if has_sel:
        h_s = h_sel.to(device).float()
        y_s = y_sel.to(device).float()
        m_s = m_sel.to(device).float()
    else:
        h_s = y_s = m_s = None

    n, hidden_size = int(h_tr.shape[0]), int(h_tr.shape[1])
    num_c = int(y_tr.shape[1])
    bs = max(1, min(int(batch_size), n))
    epochs = EPOCHS_SMALL if n <= SMALL_N else EPOCHS_LARGE

    def _eval(head: Any, hx: Any, yx: Any, mx: Any) -> float:
        head.eval()
        with torch.no_grad():
            return float(_masked_bce_loss(head(hx), yx, mx))

    def _cpu_state(head: Any) -> dict[str, Any]:
        return {k: v.detach().to("cpu", copy=True) for k, v in head.state_dict().items()}

    best: tuple[float, dict[str, Any], float, int] | None = None
    total_steps = 0
    best_tr_loss: float | None = None
    sweep: list[dict[str, Any]] = []
    use_lrs = tuple(lrs) if has_sel else (tuple(lrs)[:1] or (3e-4,))

    for lr in use_lrs:
        torch.manual_seed(seed)
        head = _build_router_head(hidden_size, num_c, hidden_dim, dropout).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=float(lr), weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        gen = torch.Generator(device="cpu").manual_seed(seed)

        local_best = math.inf
        stale = 0
        epochs_done = 0

        tr0 = _eval(head, h_tr, y_tr, m_tr)
        if has_sel:
            local_best = _eval(head, h_s, y_s, m_s)
            if best is None or local_best < best[0]:
                best = (local_best, _cpu_state(head), float(lr), 0)
                best_tr_loss = tr0

        for ep in range(1, epochs + 1):
            head.train()
            order = torch.randperm(n, generator=gen).to(device)
            for start in range(0, n, bs):
                idx = order[start : start + bs]
                opt.zero_grad(set_to_none=True)
                loss = _masked_bce_loss(head(h_tr[idx]), y_tr[idx], m_tr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), GRAD_CLIP)
                opt.step()
                total_steps += 1
            sched.step()
            epochs_done = ep
            tr_val = _eval(head, h_tr, y_tr, m_tr)
            if not has_sel:
                best_tr_loss = tr_val
                continue
            sel_val = _eval(head, h_s, y_s, m_s)
            if sel_val < best[0]:  # type: ignore[index]
                best = (sel_val, _cpu_state(head), float(lr), ep)
                best_tr_loss = tr_val
            if sel_val < local_best - 1e-5:
                local_best = sel_val
                stale = 0
            else:
                stale += 1
                if stale >= PATIENCE:
                    break

        if not has_sel:
            best = (math.nan, _cpu_state(head), float(lr), epochs_done)

        sweep.append(
            {
                "lr": float(lr),
                "epochs_run": epochs_done,
                "best_select_loss": None if not has_sel else round(local_best, 6),
            }
        )

    assert best is not None
    sel_loss, state, chosen_lr, best_epoch = best
    final_head = _build_router_head(hidden_size, num_c, hidden_dim, dropout)
    final_head.load_state_dict(state)
    final_head.eval()
    return {
        "head": final_head,
        "lr": chosen_lr,
        "best_epoch": best_epoch,
        "select_loss": None if math.isnan(sel_loss) else sel_loss,
        "train_loss": best_tr_loss,
        "steps_completed": total_steps,
        "sweep": sweep,
    }


def _calibrate_router_temperatures(
    logits: Any,
    targets: Any,
    mask: Any,
    candidates: Sequence[str],
) -> tuple[float, dict[str, float], bool]:
    """Calibrate global ``T`` and per-candidate ``T_m`` (inheriting ``T`` when ``< 20`` or constant)."""
    import torch.nn.functional as F

    if logits is None or int(logits.shape[0]) == 0 or float(mask.sum()) <= 0.0:
        return 1.0, {m: 1.0 for m in candidates}, False

    logits_d = logits.double()
    targets_d = targets.double()
    mask_d = mask.double()

    def _global_loss(t: float) -> float:
        per = F.binary_cross_entropy_with_logits(logits_d / t, targets_d, reduction="none") * mask_d
        return float((per.sum() / mask_d.sum().clamp_min(1.0)).item())

    global_t = fit_temperature(_global_loss)
    per_cand: dict[str, float] = {}
    for j, m in enumerate(candidates):
        col_mask = mask_d[:, j] > 0.5
        count = int(col_mask.sum().item())
        if count < MIN_PER_CANDIDATE_TEMP_SAMPLES:
            per_cand[m] = global_t
            continue
        col_y = targets_d[col_mask, j]
        if float(col_y.min().item()) == float(col_y.max().item()):
            per_cand[m] = global_t
            continue
        col_z = logits_d[col_mask, j]

        def _col_loss(t: float, _z: Any = col_z, _y: Any = col_y) -> float:
            return float(F.binary_cross_entropy_with_logits(_z / t, _y).item())

        per_cand[m] = fit_temperature(_col_loss)

    return global_t, per_cand, True


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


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
    import safetensors.torch as st_torch
    import torch

    from actuator.adapters.specialist import SpecialistRunResult

    _ = verbose
    started = time.perf_counter()
    r_cfg = getattr(recipe.transform, "router", None)
    configured_candidates = getattr(r_cfg, "candidates", None) if r_cfg is not None else None
    configured_fallback = getattr(r_cfg, "fallback", None) if r_cfg is not None else None
    rubric = getattr(r_cfg, "rubric", None) if r_cfg is not None else None
    configured_pricing = getattr(r_cfg, "pricing", None) if r_cfg is not None else None
    max_quality_drop = float(getattr(r_cfg, "max_quality_drop", 0.02) if r_cfg is not None else 0.02)
    score_range = getattr(r_cfg, "score_range", None) if r_cfg is not None else None
    layer_cfg = getattr(r_cfg, "layer", "auto") if r_cfg is not None else "auto"
    max_seq_len = int(getattr(r_cfg, "max_seq_len", 4096) if r_cfg is not None else 4096)
    hidden_dim = int(getattr(r_cfg, "hidden_dim", DEFAULT_HIDDEN_DIM) if r_cfg is not None else DEFAULT_HIDDEN_DIM)
    dropout = float(getattr(r_cfg, "dropout", DEFAULT_DROPOUT) if r_cfg is not None else DEFAULT_DROPOUT)
    select_frac = float(getattr(r_cfg, "select_fraction", 0.15) if r_cfg is not None else 0.15)
    report_frac = float(getattr(r_cfg, "report_fraction", 0.15) if r_cfg is not None else 0.15)
    batch_size = int(getattr(r_cfg, "batch_size", 64) if r_cfg is not None else 64)
    lrs = tuple(getattr(r_cfg, "lrs", DEFAULT_LRS) if r_cfg is not None else DEFAULT_LRS)
    seed = int(getattr(recipe.run, "seed", 42))
    device_spec = str(getattr(recipe.trainer_settings, "device", None) or "auto")
    model_id = str(recipe.model or DEFAULT_ROUTER_MODEL)
    chat_template_kwargs = {"add_generation_prompt": True, "enable_thinking": False}

    prep = prepare_router_groups(
        rows,
        configured_candidates=configured_candidates,
        rubric=rubric,
        score_range=score_range,
        configured_pricing=configured_pricing,
        configured_fallback=configured_fallback,
    )
    groups: list[PromptGroup] = prep["groups"]
    candidates: list[str] = prep["candidates"]
    fallback_model: str = prep["fallback_model"]
    pricing: dict[str, float] | None = prep["pricing"]
    route_order: list[str] = prep["route_order"]
    complete_mask: list[bool] = prep["complete_mask"]

    if eval_mode == "none":
        split_idx = {"train": list(range(len(groups))), "select": [], "report": []}
    else:
        split_idx = group_split_indices(
            [g.split_key or g.group_key for g in groups],
            seed=seed,
            select_fraction=select_frac,
            report_fraction=report_frac,
            eligible_for_eval=complete_mask,
        )

    split_manifest = {
        "seed": seed,
        "counts": {k: len(v) for k, v in split_idx.items()},
        "complete_counts": {
            k: sum(1 for i in v if complete_mask[i]) for k, v in split_idx.items()
        },
        "indices": split_idx,
    }
    split_manifest_sha = sha256_json(split_manifest)

    # Load truncated backbone, cache all group embeddings, then unload immediately!
    backbone, tokenizer = load_router_backbone(
        model_id,
        layer=layer_cfg,
        device=device_spec,
        chat_template_kwargs=chat_template_kwargs,
    )
    resolved_layer = backbone.layer
    base_model_revision = getattr(getattr(backbone.model, "config", None), "_commit_hash", None)
    chat_tpl_sha = compute_chat_template_sha256(
        tokenizer, chat_template_kwargs=chat_template_kwargs
    )
    tok_fp = _tokenizer_fingerprint(tokenizer)

    feats: list[Any] = []
    for g in groups:
        h_np = extract_single_router_hidden(
            backbone,
            tokenizer,
            messages=g.messages,
            max_seq_len=max_seq_len,
            chat_template_kwargs=chat_template_kwargs,
        )
        feats.append(torch.from_numpy(h_np).float())
    h_all = torch.stack(feats, dim=0)
    hidden_size = int(h_all.shape[1])

    del backbone
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    n_all = len(groups)
    num_c = len(candidates)
    y_all = torch.zeros((n_all, num_c), dtype=torch.float32)
    m_all = torch.zeros((n_all, num_c), dtype=torch.float32)
    for i, g in enumerate(groups):
        for j, cand in enumerate(candidates):
            if cand in g.scores:
                y_all[i, j] = float(g.scores[cand])
                m_all[i, j] = 1.0

    tr_idx = split_idx["train"]
    sel_idx = split_idx["select"]
    rep_idx = split_idx["report"]
    if not tr_idx:
        raise ActuatorRefusal("Router training split has 0 prompt groups.")

    head_device = _resolve_device(device_spec)
    fit = _fit_router_head(
        h_train=h_all[tr_idx],
        y_train=y_all[tr_idx],
        m_train=m_all[tr_idx],
        h_sel=h_all[sel_idx] if sel_idx else None,
        y_sel=y_all[sel_idx] if sel_idx else None,
        m_sel=m_all[sel_idx] if sel_idx else None,
        seed=seed,
        hidden_dim=hidden_dim,
        dropout=dropout,
        batch_size=batch_size,
        lrs=lrs,
        device=head_device,
    )
    head = fit["head"]

    # Temperature calibration on select_fold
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

    # Policy selection on complete select_fold groups
    use_utility = pricing is not None and pricing.get(fallback_model, 0.0) > 0.0
    policy_kind: str = "utility" if use_utility else "threshold"
    base_policy = RouterPolicy(
        candidates=candidates,
        route_order=route_order,
        fallback_model=fallback_model,
        policy="utility" if use_utility else "threshold",
        temperature=global_t,
        temperatures=per_cand_t,
        pricing=pricing,
        max_quality_drop=max_quality_drop,
        calibrated=calibrated,
    )

    sel_complete_rows: list[tuple[dict[str, float], dict[str, float]]] = []
    if sel_idx and sel_logits is not None:
        for local_i, global_i in enumerate(sel_idx):
            if complete_mask[global_i]:
                probs = base_policy.probabilities(sel_logits[local_i].tolist())
                sel_complete_rows.append((probs, dict(groups[global_i].scores)))

    chosen_lambda: float | None = None
    chosen_threshold: float | None = None
    if sel_complete_rows:
        if use_utility:
            chosen_lambda = base_policy.choose_lambda(
                sel_complete_rows, max_quality_drop=max_quality_drop
            )
        else:
            chosen_threshold = base_policy.choose_threshold(
                sel_complete_rows, max_quality_drop=max_quality_drop
            )

    trained_policy = RouterPolicy(
        candidates=candidates,
        route_order=route_order,
        fallback_model=fallback_model,
        policy="utility" if use_utility else "threshold",
        lambda_=chosen_lambda,
        threshold=chosen_threshold,
        temperature=global_t,
        temperatures=per_cand_t,
        pricing=pricing,
        max_quality_drop=max_quality_drop,
        calibrated=calibrated,
    )

    # Untouched report_fold complete-group 3-way evaluation & Ship-Gate
    rep_complete_indices = [i for i in rep_idx if complete_mask[i]]
    rep_complete_rows: list[tuple[dict[str, float], dict[str, float]]] = []
    rep_logits = None
    if rep_idx and eval_mode != "none":
        with torch.no_grad():
            rep_logits = head(h_all[rep_idx].float()).cpu()
        for local_i, global_i in enumerate(rep_idx):
            if complete_mask[global_i]:
                probs = trained_policy.probabilities(rep_logits[local_i].tolist())
                rep_complete_rows.append((probs, dict(groups[global_i].scores)))

    report_eval: dict[str, Any]
    ship_gate_summary: dict[str, Any]
    if eval_mode == "none":
        report_eval = {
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
        }
        ship_gate_summary = {
            "status": "not_applicable",
            "verdict": "not_evaluated",
            "certified": False,
            "blocks_export": False,
            "reason": "Evaluation skipped (eval_mode=none).",
        }
    else:
        eval_res = trained_policy.evaluate(rep_complete_rows)
        fb_scores: list[float] = []
        rt_scores: list[float] = []
        ece_preds: list[float] = []
        ece_obs: list[float] = []
        per_cand_pred_sums = {m: 0.0 for m in candidates}
        per_cand_score_sums = {m: 0.0 for m in candidates}
        per_cand_routed = {m: 0 for m in candidates}

        for probs, scores in rep_complete_rows:
            chosen = trained_policy.route(probs)
            fb_scores.append(scores[fallback_model])
            rt_scores.append(scores[chosen])
            per_cand_routed[chosen] += 1
            for m in candidates:
                ece_preds.append(probs[m])
                ece_obs.append(scores[m])
                per_cand_pred_sums[m] += probs[m]
                per_cand_score_sums[m] += scores[m]

        n_rep_complete = len(rep_complete_rows)
        ci = bootstrap_quality_drop_ci(fb_scores, rt_scores, resamples=1000, seed=seed)
        ece_val = expected_calibration_error(ece_preds, ece_obs) if ece_preds else None
        pareto = trained_policy.sweep(rep_complete_rows) if rep_complete_rows else []
        per_candidate = {
            m: {
                "observed_complete": n_rep_complete,
                "mean_predicted_prob": round(per_cand_pred_sums[m] / n_rep_complete, 6)
                if n_rep_complete
                else None,
                "mean_true_score": round(per_cand_score_sums[m] / n_rep_complete, 6)
                if n_rep_complete
                else None,
                "routed_share": round(per_cand_routed[m] / n_rep_complete, 6)
                if n_rep_complete
                else 0.0,
                "temperature": round(float(per_cand_t[m]), 6),
                "price": pricing[m] if pricing is not None else None,
            }
            for m in candidates
        }
        report_eval = {
            "complete_groups_count": n_rep_complete,
            "fallback": {"model": fallback_model, "quality": eval_res["fallback_quality"]},
            "router": {"quality": eval_res["routed_quality"], "shares": eval_res["routed_shares"]},
            "oracle": {"quality": eval_res["oracle_quality"]},
            "quality_drop": eval_res["quality_drop"],
            "quality_drop_ci": ci,
            "cost_savings_pct": eval_res["cost_savings_pct"],
            "offload_rate": eval_res["offload_rate"],
            "ece": ece_val,
            "pareto_curve": pareto,
            "per_candidate": per_candidate,
        }
        ship_gate_summary = evaluate_router_ship_gate(
            complete_groups=n_rep_complete,
            quality_drop=eval_res["quality_drop"],
            quality_drop_ci_high=ci["ci_high"],
            max_quality_drop=max_quality_drop,
            cost_savings_pct=eval_res["cost_savings_pct"],
            offload_rate=eval_res["offload_rate"],
            policy=policy_kind,
            strict_gate=bool(getattr(recipe, "strict_gate", False)),
        )

    # Save bundle artifacts
    bundle_dir = Path(output_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    head_file = "router_head.safetensors"
    config_file = "router_config.json"
    eval_file = "eval_report.json"

    st_torch.save_file(
        {k: v.detach().float().cpu().contiguous() for k, v in head.state_dict().items()},
        str(bundle_dir / head_file),
    )

    fp = router_fingerprint(candidates, fallback_model)
    config_doc: dict[str, Any] = {
        "format": "router_bundle",
        "format_version": 1,
        "candidates": candidates,
        "route_order": route_order,
        "fallback_model": fallback_model,
        "fingerprint": fp,
        "pricing": pricing,
        "policy": policy_kind,
        "lambda": chosen_lambda,
        "threshold": chosen_threshold,
        "temperature": round(float(global_t), 6),
        "temperatures": {m: round(float(t), 6) for m, t in per_cand_t.items()},
        "calibrated": calibrated,
        "max_quality_drop": max_quality_drop,
        "head_file": head_file,
        "adapter": {"kind": "frozen_head"},
        "head": {
            "kind": "mlp",
            "hidden": hidden_dim,
            "activation": "gelu_erf",
            "layer_norm_eps": LAYER_NORM_EPS,
            "dropout": dropout,
        },
        "pooling": "last_token",
        "truncation_side": "left",
        "layer": resolved_layer,
        "hidden_size": hidden_size,
        "max_seq_len": max_seq_len,
        "chat_template_kwargs": chat_template_kwargs,
        "chat_template_sha256": chat_tpl_sha,
        "base_model": model_id,
        "base_model_revision": base_model_revision,
        "tokenizer_fingerprint": tok_fp,
    }
    (bundle_dir / config_file).write_text(
        json.dumps(config_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    eval_report: dict[str, Any] = {
        "kind": "router",
        "base_model": model_id,
        "layer": resolved_layer,
        "candidates": candidates,
        "fallback_model": fallback_model,
        "policy": policy_kind,
        "lambda": chosen_lambda,
        "threshold": chosen_threshold,
        "max_quality_drop": max_quality_drop,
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
    (bundle_dir / eval_file).write_text(
        json.dumps(eval_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    _manifest_path, manifest_sha = write_bundle_manifest(
        bundle_dir,
        kind="router",
        config_filename=config_file,
        head_filename=head_file,
        eval_report_filename=eval_file,
        split_manifest_sha256=split_manifest_sha,
        base_model=model_id,
        base_model_revision=base_model_revision,
        tokenizer_fingerprint=tok_fp,
        extra={
            "fingerprint": fp,
            "layer": resolved_layer,
            "chat_template_sha256": chat_tpl_sha,
        },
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
        baseline_heldout=None,
        trained_heldout=None,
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
            "report_complete_groups": len(rep_complete_indices),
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
