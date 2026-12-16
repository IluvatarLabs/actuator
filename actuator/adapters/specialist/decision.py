"""Model-agnostic frozen-backbone ``decision`` specialist workflow.

Supports all three structured question types:
- ``noul``: boolean / soft ``[0, 1]`` label trained with ``BCEWithLogitsLoss``
- ``choice``: 2..255 categories trained with ``CrossEntropyLoss``
- ``score``: 2..255 ordinal levels trained with ``CE + 0.5 * squared_EMD(CDF)``

Works on any Hugging Face ``AutoModelForCausalLM`` backbone (default ``Qwen/Qwen3-0.6B``)
with zero top-level PyTorch imports. Extracts cached post-final-norm hidden states ``h`` and
native ``lm_head`` label logits ``z`` in a single frozen pass, unloads the backbone immediately,
trains per-question ``ResidualHead`` MLPs across ``init in ("residual", "cold")`` x ``lr in
(3e-4, 1e-3)`` with step-0 zero-shot always included, calibrates temperature on ``select_fold``,
and evaluates untouched ``report_fold`` paired NLL for Actuator's Ship-Gate Verdict.
"""

from __future__ import annotations

import gc
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.adapters.specialist.policy import (
    ContractMismatch,
    decision_fingerprint,
    decision_question_metrics,
    fit_temperature,
    group_split_indices,
    normalize_prompt_key,
    recommended_noul_threshold,
    sha256_json,
    write_bundle_manifest,
)
from actuator.errors import ActuatorRefusal

DEFAULT_DECISION_MODEL = "Qwen/Qwen3-0.6B"
PROMPT_FORMAT = "actuator.decision@1"
MAX_QUESTIONS = 64
MIN_OPTIONS = 2
MAX_OPTIONS = 255
DEFAULT_HIDDEN_DIM = 256
DEFAULT_DROPOUT = 0.15
LAYER_NORM_EPS = 1e-5
DEFAULT_LRS: tuple[float, ...] = (3e-4, 1e-3)
DEFAULT_INITS: tuple[str, ...] = ("residual", "cold")
WEIGHT_DECAY = 1e-2
GRAD_CLIP = 1.0
EMD_WEIGHT = 0.5
EPOCHS_SMALL = 80
EPOCHS_LARGE = 50
SMALL_N = 200
PATIENCE = 12

# Candidate single-character/short option labels (A..Z first, then digits & symbols for K > 26).
_BASE_LABELS: tuple[str, ...] = tuple(
    [chr(c) for c in range(ord("A"), ord("Z") + 1)]
    + [chr(c) for c in range(ord("a"), ord("z") + 1)]
    + [str(i) for i in range(10)]
    + [f"@{i}" for i in range(200)]
)


# ---------------------------------------------------------------------------
# Pure-Python helpers (zero torch)
# ---------------------------------------------------------------------------


def _is_role_turn_list(value: Any) -> bool:
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        and bool(value)
        and all(isinstance(m, Mapping) and "role" in m for m in value)
    )


def _format_state_text(state: Any) -> str:
    if isinstance(state, str):
        return state.strip()
    if (
        isinstance(state, Mapping)
        and set(state.keys()) == {"messages"}
        and _is_role_turn_list(state["messages"])
    ):
        state = state["messages"]
    if _is_role_turn_list(state):
        lines = []
        for turn in state:
            role = str(turn.get("role", "user")).upper()
            content = turn.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False, sort_keys=True, default=str)
            lines.append(f"{role}: {content}")
        return "\n".join(lines)
    return json.dumps(state, ensure_ascii=False, sort_keys=True, default=str)


def _normalize_question_spec(name: str, raw: Mapping[str, Any]) -> dict[str, Any]:
    q_name = str(name).strip()
    if not q_name or "." in q_name or len(q_name) > 200:
        raise ActuatorRefusal(
            f"Decision question name {name!r} must be 1..200 characters and must not contain '.'."
        )
    q_type = str(raw.get("type") or "").strip().lower()
    if q_type in ("bool", "boolean", "yes_no"):
        q_type = "noul"
    if q_type not in ("noul", "choice", "score"):
        raise ActuatorRefusal(
            f"Decision question {q_name!r} has invalid type {raw.get('type')!r}; "
            "expected 'noul', 'choice', or 'score'."
        )
    instructions = raw.get("instructions")
    criteria = raw.get("criteria")
    levels = raw.get("levels")

    if q_type == "noul":
        options = ["true", "false"]
        if criteria is not None and not isinstance(criteria, Mapping):
            raise ActuatorRefusal(
                f"Decision question {q_name!r} (noul) criteria must be a mapping or null."
            )
        return {
            "type": "noul",
            "options": options,
            "instructions": instructions,
            "criteria": dict(criteria) if isinstance(criteria, Mapping) else None,
        }

    if q_type == "choice":
        opts_raw = raw.get("options")
        if opts_raw is None and isinstance(criteria, Mapping):
            opts_raw = list(criteria.keys())
        if not isinstance(opts_raw, Sequence) or isinstance(opts_raw, (str, bytes)):
            raise ActuatorRefusal(
                f"Decision question {q_name!r} (choice) must declare 'options' or 'criteria' mapping."
            )
        options = [str(o) for o in opts_raw]
        if len(options) < MIN_OPTIONS or len(options) > MAX_OPTIONS:
            raise ActuatorRefusal(
                f"Decision question {q_name!r} (choice) must have {MIN_OPTIONS}..{MAX_OPTIONS} options, "
                f"got {len(options)}."
            )
        if len(set(options)) != len(options):
            raise ActuatorRefusal(f"Decision question {q_name!r} (choice) contains duplicate options.")
        norm_criteria = (
            {str(k): v for k, v in criteria.items()}
            if isinstance(criteria, Mapping)
            else {o: o for o in options}
        )
        return {
            "type": "choice",
            "options": options,
            "instructions": instructions,
            "criteria": norm_criteria,
        }

    # score
    levels_src = levels or raw.get("options") or criteria
    if not isinstance(levels_src, Sequence) or isinstance(levels_src, (str, bytes)):
        raise ActuatorRefusal(
            f"Decision question {q_name!r} (score) must declare 'levels', 'options', or 'criteria' list."
        )
    levels_list = list(levels_src)
    if len(levels_list) < MIN_OPTIONS or len(levels_list) > MAX_OPTIONS:
        raise ActuatorRefusal(
            f"Decision question {q_name!r} (score) must have {MIN_OPTIONS}..{MAX_OPTIONS} levels, "
            f"got {len(levels_list)}."
        )
    options = [str(lv) for lv in levels_list]
    if len(set(options)) != len(options):
        options = [str(i + 1) for i in range(len(levels_list))]
    crit_list = list(criteria) if isinstance(criteria, Sequence) and not isinstance(criteria, (str, bytes)) else [str(lv) for lv in levels_list]
    return {
        "type": "score",
        "options": options,
        "levels": levels_list,
        "instructions": instructions,
        "criteria": crit_list,
    }


def resolve_decision_questions(
    rows: Sequence[Mapping[str, Any]],
    configured_questions: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Resolve and validate the canonical question schema across config and dataset rows."""
    raw_specs: dict[str, Mapping[str, Any]] = {}
    if configured_questions:
        raw_specs.update({str(k): v for k, v in configured_questions.items()})
    else:
        for row in rows:
            rq = row.get("questions")
            if isinstance(rq, Mapping):
                for q_name, q_spec in rq.items():
                    if str(q_name) not in raw_specs and isinstance(q_spec, Mapping):
                        raw_specs[str(q_name)] = q_spec

    if not raw_specs:
        # Infer cleanly from expected_output values when rows omit explicit questions metadata.
        observed: dict[str, list[Any]] = {}
        for row in rows:
            exp = row.get("expected_output")
            if isinstance(exp, Mapping):
                for k, v in exp.items():
                    if v is not None:
                        observed.setdefault(str(k), []).append(v)
        for q_name, vals in observed.items():
            if all(isinstance(v, bool) or (isinstance(v, float) and 0.0 <= v <= 1.0) for v in vals):
                raw_specs[q_name] = {"type": "noul", "instructions": f"Decide {q_name}."}
            elif all(isinstance(v, int) and not isinstance(v, bool) for v in vals):
                uniq_ints = sorted(set(vals))
                if len(uniq_ints) >= MIN_OPTIONS:
                    raw_specs[q_name] = {
                        "type": "score",
                        "levels": uniq_ints,
                        "criteria": [str(x) for x in uniq_ints],
                        "instructions": f"Score {q_name}.",
                    }
            else:
                uniq_strs = sorted({str(v) for v in vals})
                if len(uniq_strs) >= MIN_OPTIONS:
                    raw_specs[q_name] = {
                        "type": "choice",
                        "options": uniq_strs,
                        "criteria": {s: s for s in uniq_strs},
                        "instructions": f"Choose {q_name}.",
                    }

    if not raw_specs:
        raise ActuatorRefusal(
            "Decision dataset has no valid question schema (declare transform.decision.questions "
            "or include 'questions' / labeled 'expected_output' with >= 2 values per question)."
        )
    if len(raw_specs) > MAX_QUESTIONS:
        raise ActuatorRefusal(
            f"Decision recipe supports at most {MAX_QUESTIONS} questions, got {len(raw_specs)}."
        )
    return {str(k): _normalize_question_spec(str(k), v) for k, v in raw_specs.items()}


def _encode_target(q_name: str, q_spec: Mapping[str, Any], raw_val: Any) -> float | None:
    if raw_val is None:
        return None
    q_type = str(q_spec["type"])
    if q_type == "noul":
        if isinstance(raw_val, bool):
            return 1.0 if raw_val else 0.0
        if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
            fval = float(raw_val)
            if 0.0 <= fval <= 1.0 and math.isfinite(fval):
                return fval
        if isinstance(raw_val, str):
            low = raw_val.strip().lower()
            if low in ("true", "yes", "1"):
                return 1.0
            if low in ("false", "no", "0"):
                return 0.0
        raise ActuatorRefusal(
            f"Invalid noul label {raw_val!r} for question {q_name!r}; expected bool or float in [0, 1]."
        )
    if q_type == "choice":
        opts = list(q_spec["options"])
        sval = str(raw_val)
        if sval in opts:
            return float(opts.index(sval))
        raise ActuatorRefusal(
            f"Invalid choice label {raw_val!r} for question {q_name!r}; expected one of {opts}."
        )
    # score
    opts = list(q_spec["options"])
    levels = list(q_spec.get("levels") or opts)
    if isinstance(raw_val, bool):
        raise ActuatorRefusal(
            f"Invalid score label {raw_val!r} for question {q_name!r}; expected one of {levels}."
        )
    for idx, lv in enumerate(levels):
        if not isinstance(lv, bool) and raw_val == lv:
            return float(idx)
    sval = str(raw_val)
    if sval in opts:
        return float(opts.index(sval))
    if isinstance(raw_val, (int, float)):
        fval = float(raw_val)
        if math.isfinite(fval):
            for idx, lv in enumerate(levels):
                if isinstance(lv, bool):
                    continue
                try:
                    if float(lv) == fval:
                        return float(idx)
                except (TypeError, ValueError):
                    continue
    raise ActuatorRefusal(
        f"Invalid score label {raw_val!r} for question {q_name!r}; expected one of {levels}."
    )


def render_decision_prompt(
    state: Any,
    q_name: str,
    q_spec: Mapping[str, Any],
    labels: Sequence[str],
    *,
    repeat_input: bool = False,
    answer_prefix: str = "Answer: ",
) -> str:
    """Render a deterministic decision prompt ending right before the single-token option label."""
    state_text = _format_state_text(state)
    q_type = str(q_spec["type"])
    options = list(q_spec["options"])
    instructions = q_spec.get("instructions")
    criteria = q_spec.get("criteria")

    option_lines: list[str] = []
    for lbl, opt in zip(labels, options, strict=True):
        desc = ""
        if q_type == "choice" and isinstance(criteria, Mapping) and criteria.get(opt) not in (None, opt):
            desc = f" — {criteria[opt]}"
        elif q_type == "noul" and isinstance(criteria, Mapping) and criteria.get(opt) is not None:
            desc = f" — {criteria[opt]}"
        elif q_type == "score" and isinstance(criteria, Sequence) and not isinstance(criteria, (str, bytes)):
            idx = options.index(opt)
            if idx < len(criteria) and str(criteria[idx]) != opt:
                desc = f" — {criteria[idx]}"
        option_lines.append(f"{lbl}) {opt}{desc}")

    header = f"Question ({q_name}): {instructions}" if instructions else f"Question: {q_name}"
    body = f"Input:\n{state_text}"
    if repeat_input:
        body += f"\n\nInput (read again carefully):\n{state_text}"
    return (
        f"{body}\n\n"
        f"{header}\n"
        f"Options:\n" + "\n".join(option_lines) + "\n\n"
        f"Respond with a single option label only.\n{answer_prefix}"
    )


def resolve_single_token_labels(
    tokenizer: Any,
    num_options: int,
    *,
    sample_prefix: str = "Respond with a single option label only.\n",
) -> tuple[str, list[str], list[int]]:
    """Validate that EVERY option label encodes to exactly 1 token *in rendered prompt context*.

    Returns ``(answer_prefix, labels, token_ids)``. Raises :class:`ActuatorRefusal` if the
    tokenizer cannot represent ``num_options`` distinct single-token labels in context.
    """
    if num_options < MIN_OPTIONS or num_options > MAX_OPTIONS:
        raise ActuatorRefusal(
            f"Decision questions require {MIN_OPTIONS}..{MAX_OPTIONS} options, got {num_options}."
        )
    prefixes = ("Answer: ", "\nAnswer:\n", "Answer:")

    def _try_candidates(answer_prefix: str, candidates: Sequence[str]) -> tuple[list[str], list[int]]:
        full_prefix = sample_prefix + answer_prefix
        prefix_ids = list(tokenizer.encode(full_prefix, add_special_tokens=False))
        chosen_labels: list[str] = []
        chosen_ids: list[int] = []
        seen_ids: set[int] = set()
        for candidate in candidates:
            if len(chosen_labels) >= num_options:
                break
            merged = list(tokenizer.encode(full_prefix + candidate, add_special_tokens=False))
            if len(merged) == len(prefix_ids) + 1 and merged[:-1] == prefix_ids:
                tok_id = int(merged[-1])
                if tok_id not in seen_ids:
                    seen_ids.add(tok_id)
                    chosen_labels.append(candidate)
                    chosen_ids.append(tok_id)
        return chosen_labels, chosen_ids

    # Prefer canonical contiguous labels A, B, ... whenever a clean answer boundary preserves them.
    canonical = _BASE_LABELS[:num_options]
    for answer_prefix in prefixes:
        chosen_labels, chosen_ids = _try_candidates(answer_prefix, canonical)
        if len(chosen_labels) == num_options:
            return answer_prefix, chosen_labels, chosen_ids

    # Fallback: search the full single-token label pool across boundaries.
    for answer_prefix in prefixes:
        chosen_labels, chosen_ids = _try_candidates(answer_prefix, _BASE_LABELS)
        if len(chosen_labels) == num_options:
            return answer_prefix, chosen_labels, chosen_ids

    raise ActuatorRefusal(
        f"Tokenizer {getattr(tokenizer, 'name_or_path', type(tokenizer).__name__)} could not "
        f"encode {num_options} distinct single-token option labels in rendered prompt context."
    )


def _tokenizer_fingerprint(tokenizer: Any) -> str:
    return sha256_json(
        {
            "class": type(tokenizer).__name__,
            "vocab_size": int(getattr(tokenizer, "vocab_size", 0) or 0),
            "eos_token_id": getattr(tokenizer, "eos_token_id", None),
            "bos_token_id": getattr(tokenizer, "bos_token_id", None),
            "chat_template": getattr(tokenizer, "chat_template", None),
        }
    )


def _project_label_logits(model: Any, h: Any, label_token_ids: Sequence[int]) -> Any:
    """Project post-final-norm hidden state ``h`` onto ``label_token_ids`` preserving native
    ``lm_head.bias``, scaling attrs (``logit_scale``, ``output_multiplier``,
    ``lm_head_multiplier``, ``logits_scaling``), and ``final_logit_softcapping``."""
    import torch
    import torch.nn.functional as F

    lm_head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if lm_head is None:
        lm_head = getattr(model, "lm_head", None)
    if lm_head is None or not hasattr(lm_head, "weight"):
        raise ContractMismatch(
            f"Backbone {type(model).__name__} exposes no output embedding / lm_head weight.",
            errors=(f"missing lm_head on {type(model).__name__}",),
        )

    idx = torch.tensor(list(label_token_ids), device=lm_head.weight.device, dtype=torch.long)
    w_rows = lm_head.weight.index_select(0, idx)
    bias = getattr(lm_head, "bias", None)
    b_rows = bias.index_select(0, idx) if bias is not None else None
    z = F.linear(h.to(device=w_rows.device, dtype=w_rows.dtype), w_rows, b_rows).float()

    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None

    def _get_attr(attr_name: str) -> float | None:
        for obj in (model, cfg, text_cfg):
            val = getattr(obj, attr_name, None) if obj is not None else None
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                return float(val)
        return None

    # Multiplicative logit scalers (Cohere logit_scale, MuP output_multiplier / lm_head_multiplier)
    for mul_attr in ("logit_scale", "output_multiplier", "lm_head_multiplier"):
        val = _get_attr(mul_attr)
        if val is not None and val != 1.0:
            z = z * val

    # Divisive logit scaler (Granite logits_scaling)
    div_val = _get_attr("logits_scaling")
    if div_val is not None and div_val != 1.0 and div_val > 0.0:
        z = z / div_val

    # Final logit softcapping (Gemma2 / Gemma3)
    softcap = _get_attr("final_logit_softcapping")
    if softcap is not None and softcap > 0.0:
        z = torch.tanh(z / softcap) * softcap

    return z


def _last_hidden_state(model: Any, input_ids: Any, attention_mask: Any) -> Any:
    """Extract post-final-norm last-token hidden state ``h`` without full-vocab logit materialization."""
    base = None
    if hasattr(model, "get_decoder"):
        try:
            base = model.get_decoder()
        except Exception:
            base = None
    if base is None:
        prefix = getattr(model, "base_model_prefix", "model")
        cand = getattr(model, prefix, None) if prefix else None
        if cand is not None and cand is not model:
            base = cand

    if base is not None:
        out = base(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True)
        hidden = out.last_hidden_state
    else:
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        hidden = out.hidden_states[-1]
    return hidden[:, -1, :]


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


def load_decision_backbone(
    model_id: str,
    *,
    device: str = "auto",
    expected_tokenizer_fingerprint: str | None = None,
    expected_hidden_size: int | None = None,
) -> tuple[Any, Any]:
    """Load any HF ``AutoModelForCausalLM`` backbone + tokenizer for decision feature extraction."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dev = _resolve_device(device)
    dtype = _resolve_dtype(torch_dev)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if expected_tokenizer_fingerprint is not None:
        actual = _tokenizer_fingerprint(tokenizer)
        if actual != expected_tokenizer_fingerprint:
            raise ContractMismatch(
                f"Tokenizer fingerprint drift for decision backbone {model_id!r}.",
                errors=(
                    f"expected tokenizer_fingerprint {expected_tokenizer_fingerprint}, got {actual}",
                ),
            )
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
    if expected_hidden_size is not None and int(expected_hidden_size) > 0:
        actual_hidden = getattr(getattr(model, "config", None), "hidden_size", None)
        if isinstance(actual_hidden, int) and actual_hidden > 0 and actual_hidden != int(expected_hidden_size):
            raise ContractMismatch(
                f"Decision backbone hidden_size drift for {model_id!r}: expected {expected_hidden_size}, got {actual_hidden}.",
                errors=(f"expected hidden_size {expected_hidden_size}, got {actual_hidden}",),
            )
    model.to(torch_dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tokenizer


def extract_single_decision_features(
    model: Any,
    tokenizer: Any,
    *,
    state: Any,
    q_name: str,
    q_spec: Mapping[str, Any],
    max_seq_len: int = 4096,
    read_twice_max_tokens: int = 3000,
) -> tuple[Any, list[float]]:
    """Extract ``(h_vec, z_vec)`` for a single state and question using the loaded backbone."""
    import torch

    options = list(q_spec["options"])
    ans_prefix, labels, label_token_ids = resolve_single_token_labels(tokenizer, len(options))
    prompt = render_decision_prompt(state, q_name, q_spec, labels, repeat_input=False, answer_prefix=ans_prefix)
    ids = list(tokenizer.encode(prompt, add_special_tokens=True))
    if read_twice_max_tokens > 0 and len(ids) <= read_twice_max_tokens:
        prompt_rt = render_decision_prompt(
            state, q_name, q_spec, labels, repeat_input=True, answer_prefix=ans_prefix
        )
        ids_rt = list(tokenizer.encode(prompt_rt, add_special_tokens=True))
        if len(ids_rt) <= max_seq_len:
            ids = ids_rt
    if len(ids) > max_seq_len:
        # Preserve the question/options/answer_prefix suffix on left truncation.
        ids = ids[-max_seq_len:]

    dev = next(model.parameters()).device
    inp = torch.tensor([ids], dtype=torch.long, device=dev)
    mask = torch.ones_like(inp)
    with torch.inference_mode():
        h = _last_hidden_state(model, inp, mask)
        z = _project_label_logits(model, h, label_token_ids)
    return h[0].float().cpu().numpy(), [float(v) for v in z[0].float().cpu().tolist()]


# ---------------------------------------------------------------------------
# ResidualHead training (lazy torch)
# ---------------------------------------------------------------------------


def _build_residual_head(hidden_size: int, outputs: int, init: str, hidden_dim: int, dropout: float) -> Any:
    import torch
    import torch.nn.functional as F

    class ResidualHead(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.alpha = torch.nn.Parameter(
                torch.ones(1) if init == "residual" else torch.zeros(1)
            )
            self.norm = torch.nn.LayerNorm(hidden_size, eps=LAYER_NORM_EPS)
            self.fc1 = torch.nn.Linear(hidden_size, hidden_dim)
            self.drop = torch.nn.Dropout(dropout)
            self.fc2 = torch.nn.Linear(hidden_dim, outputs)
            if init == "residual":
                torch.nn.init.zeros_(self.fc2.weight)
                torch.nn.init.zeros_(self.fc2.bias)
            else:
                self.alpha.requires_grad_(False)

        def forward(self, h: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
            return self.alpha * base + self.fc2(self.drop(F.gelu(self.fc1(self.norm(h)))))

    return ResidualHead()


def _base_logits(kind: str, z: Any, outputs: int) -> Any:
    if kind == "noul":
        return (z[:, 0] - z[:, 1])[:, None]
    return z[:, :outputs]


def _head_loss(kind: str, logits: Any, y: Any) -> Any:
    import torch
    import torch.nn.functional as F

    if kind == "noul":
        return F.binary_cross_entropy_with_logits(logits[:, 0], y.float())
    target = y.long()
    ce = F.cross_entropy(logits, target)
    if kind == "choice":
        return ce
    cdf = torch.cumsum(F.softmax(logits, dim=-1), dim=-1)
    truth = (torch.arange(logits.shape[1], device=logits.device)[None] >= target[:, None]).float()
    return ce + EMD_WEIGHT * ((cdf - truth) ** 2).mean()


def _per_item_nll(kind: str, logits: Any, y: Any, temperature: float) -> list[float]:
    import torch.nn.functional as F

    scaled = logits.double() / float(temperature)
    if kind == "noul":
        vals = F.binary_cross_entropy_with_logits(scaled[:, 0], y.double(), reduction="none")
    else:
        vals = F.cross_entropy(scaled, y.long(), reduction="none")
    return [float(v) for v in vals.cpu().tolist()]


def _mean_nll(kind: str, logits: Any, y: Any, temperature: float) -> float:
    vals = _per_item_nll(kind, logits, y, temperature)
    return (sum(vals) / len(vals)) if vals else 0.0


def _fit_question_head(
    *,
    kind: str,
    outputs: int,
    h_train: Any,
    z_train: Any,
    y_train: Any,
    h_sel: Any | None,
    z_sel: Any | None,
    y_sel: Any | None,
    seed: int,
    hidden_dim: int,
    dropout: float,
    batch_size: int,
    lrs: Sequence[float],
    inits: Sequence[str],
    device: Any,
) -> dict[str, Any]:
    import torch

    h_tr = h_train.to(device).float()
    z_tr = z_train.to(device).float()
    y_tr = y_train.to(device).float()
    has_sel = h_sel is not None and int(y_sel.shape[0]) > 0
    if has_sel:
        h_s = h_sel.to(device).float()
        z_s = z_sel.to(device).float()
        y_s = y_sel.to(device).float()
        base_s = _base_logits(kind, z_s, outputs)
    else:
        h_s = z_s = y_s = base_s = None

    base_tr = _base_logits(kind, z_tr, outputs)
    hidden_size = int(h_tr.shape[1])
    n = int(y_tr.shape[0])
    bs = max(1, min(int(batch_size), n))
    epochs = EPOCHS_SMALL if n <= SMALL_N else EPOCHS_LARGE

    zero_shot_loss: float | None = None
    if has_sel:
        with torch.no_grad():
            zero_shot_loss = float(_head_loss(kind, base_s, y_s))

    def _eval_loss(head: Any, hx: Any, bx: Any, yx: Any) -> float:
        head.eval()
        with torch.no_grad():
            return float(_head_loss(kind, head(hx, bx), yx))

    def _cpu_state(head: Any) -> dict[str, Any]:
        return {k: v.detach().to("cpu", copy=True) for k, v in head.state_dict().items()}

    best: tuple[float, dict[str, Any], str, float, int] | None = None
    total_steps = 0
    best_train_loss: float | None = None
    sweep_summary: list[dict[str, Any]] = []

    use_inits = tuple(inits) if has_sel else ("residual",)
    use_lrs = tuple(lrs) if has_sel else (tuple(lrs)[:1] or (3e-4,))

    for init_mode in use_inits:
        for lr in use_lrs:
            torch.manual_seed(seed)
            head = _build_residual_head(hidden_size, outputs, init_mode, hidden_dim, dropout).to(device)
            params = [p for p in head.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=WEIGHT_DECAY)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
            gen = torch.Generator(device="cpu").manual_seed(seed)

            local_best = math.inf
            stale = 0
            epochs_done = 0

            # Step 0 is ALWAYS evaluated as a candidate (exact zero-shot for init='residual').
            tr_loss_0 = _eval_loss(head, h_tr, base_tr, y_tr)
            if has_sel:
                local_best = _eval_loss(head, h_s, base_s, y_s)
                if best is None or local_best < best[0]:
                    best = (local_best, _cpu_state(head), init_mode, float(lr), 0)
                    best_train_loss = tr_loss_0

            for ep in range(1, epochs + 1):
                head.train()
                order = torch.randperm(n, generator=gen).to(device)
                for start in range(0, n, bs):
                    idx = order[start : start + bs]
                    opt.zero_grad(set_to_none=True)
                    loss = _head_loss(kind, head(h_tr[idx], base_tr[idx]), y_tr[idx])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
                    opt.step()
                    total_steps += 1
                sched.step()
                epochs_done = ep
                tr_loss = _eval_loss(head, h_tr, base_tr, y_tr)
                if not has_sel:
                    best_train_loss = tr_loss
                    continue
                sel_val = _eval_loss(head, h_s, base_s, y_s)
                if sel_val < best[0]:  # type: ignore[index]
                    best = (sel_val, _cpu_state(head), init_mode, float(lr), ep)
                    best_train_loss = tr_loss
                if sel_val < local_best - 1e-5:
                    local_best = sel_val
                    stale = 0
                else:
                    stale += 1
                    if stale >= PATIENCE:
                        break

            if not has_sel:
                best = (math.nan, _cpu_state(head), init_mode, float(lr), epochs_done)

            sweep_summary.append(
                {
                    "init": init_mode,
                    "lr": float(lr),
                    "epochs_run": epochs_done,
                    "best_select_loss": None if not has_sel else round(local_best, 6),
                }
            )

    assert best is not None
    sel_loss, state, chosen_init, chosen_lr, best_epoch = best
    final_head = _build_residual_head(hidden_size, outputs, chosen_init, hidden_dim, dropout)
    final_head.load_state_dict(state)
    final_head.alpha.requires_grad_(True)
    final_head.eval()
    return {
        "head": final_head,
        "init": chosen_init,
        "lr": chosen_lr,
        "best_epoch": best_epoch,
        "select_loss": None if math.isnan(sel_loss) else sel_loss,
        "zero_shot_loss": zero_shot_loss,
        "train_loss": best_train_loss,
        "steps_completed": total_steps,
        "sweep": sweep_summary,
    }


def _cluster_paired_row_nlls(
    row_before_nlls: Mapping[int, Sequence[float]],
    row_after_nlls: Mapping[int, Sequence[float]],
) -> tuple[list[float], list[float]]:
    """Aggregate multi-question report-fold NLLs by ``row_idx`` (mean across each row's answered
    questions) so Ship-Gate receives one independent paired observation per held-out row."""
    row_ids = sorted(set(row_before_nlls) & set(row_after_nlls))
    before_out: list[float] = []
    after_out: list[float] = []
    for r_i in row_ids:
        b_vals = row_before_nlls[r_i]
        a_vals = row_after_nlls[r_i]
        if not b_vals or len(b_vals) != len(a_vals):
            continue
        before_out.append(sum(float(v) for v in b_vals) / len(b_vals))
        after_out.append(sum(float(v) for v in a_vals) / len(a_vals))
    return before_out, after_out


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def run_decision_recipe(
    recipe: Any,
    *,
    rows: Sequence[Mapping[str, Any]],
    run_dir: Path,
    output_dir: Path,
    eval_mode: str = "fast",
    verbose: bool = False,
) -> Any:
    """Train, calibrate, evaluate, and package a ``decision_bundle`` specialist."""
    import safetensors.torch as st_torch
    import torch

    from actuator.adapters.specialist import SpecialistRunResult
    from actuator.eval.heldout import HeldoutScore

    _ = verbose
    started = time.perf_counter()
    row_list = [dict(r) for r in rows]
    if not row_list:
        raise ActuatorRefusal("Decision recipe received 0 training rows.")

    dec_cfg = getattr(recipe.transform, "decision", None)
    configured_qs = getattr(dec_cfg, "questions", None) if dec_cfg is not None else None
    max_seq_len = int(getattr(dec_cfg, "max_seq_len", 4096) if dec_cfg is not None else 4096)
    read_twice_max = int(
        getattr(dec_cfg, "read_twice_max_tokens", 3000) if dec_cfg is not None else 3000
    )
    hidden_dim = int(getattr(dec_cfg, "hidden_dim", DEFAULT_HIDDEN_DIM) if dec_cfg is not None else DEFAULT_HIDDEN_DIM)
    dropout = float(getattr(dec_cfg, "dropout", DEFAULT_DROPOUT) if dec_cfg is not None else DEFAULT_DROPOUT)
    select_frac = float(getattr(dec_cfg, "select_fraction", 0.15) if dec_cfg is not None else 0.15)
    report_frac = float(getattr(dec_cfg, "report_fraction", 0.15) if dec_cfg is not None else 0.15)
    batch_size = int(getattr(dec_cfg, "batch_size", 64) if dec_cfg is not None else 64)
    lrs = tuple(getattr(dec_cfg, "lrs", DEFAULT_LRS) if dec_cfg is not None else DEFAULT_LRS)
    inits = tuple(getattr(dec_cfg, "inits", DEFAULT_INITS) if dec_cfg is not None else DEFAULT_INITS)
    seed = int(getattr(recipe.run, "seed", 42))
    device_spec = str(getattr(recipe.trainer_settings, "device", None) or "auto")
    model_id = str(recipe.model or DEFAULT_DECISION_MODEL)

    questions = resolve_decision_questions(row_list, configured_qs)

    # Leakage-free session-grouped 3-way split (train / select_fold / report_fold)
    group_keys: list[str] = []
    for row in row_list:
        meta = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
        gkey = (
            row.get("session_id")
            or row.get("group_id")
            or meta.get("session_id")
            or meta.get("group_id")
            or normalize_prompt_key(row.get("state"))
        )
        group_keys.append(str(gkey))

    if eval_mode == "none":
        split_idx = {"train": list(range(len(row_list))), "select": [], "report": []}
    else:
        split_idx = group_split_indices(
            group_keys,
            seed=seed,
            select_fraction=select_frac,
            report_fraction=report_frac,
        )
    split_manifest = {
        "seed": seed,
        "counts": {k: len(v) for k, v in split_idx.items()},
        "indices": split_idx,
    }
    split_manifest_sha = sha256_json(split_manifest)

    # Single frozen backbone pass: cache (h, z) for every (question, labeled row) then unload!
    model, tokenizer = load_decision_backbone(model_id, device=device_spec)
    torch_dev = next(model.parameters()).device
    base_model_revision = getattr(getattr(model, "config", None), "_commit_hash", None)
    tok_fp = _tokenizer_fingerprint(tokenizer)
    hidden_size = int(getattr(getattr(model, "config", None), "hidden_size", 0) or 0)

    label_info: dict[str, tuple[str, list[str], list[int]]] = {}
    for q_name, q_spec in questions.items():
        label_info[q_name] = resolve_single_token_labels(tokenizer, len(q_spec["options"]))

    prompt_probe = {
        q_name: render_decision_prompt(
            "probe state",
            q_name,
            q_spec,
            label_info[q_name][1],
            repeat_input=False,
            answer_prefix=label_info[q_name][0],
        )
        for q_name, q_spec in sorted(questions.items())
    }
    prompt_sha256 = sha256_json({"format": PROMPT_FORMAT, "probes": prompt_probe})

    cached: dict[str, dict[str, list[Any]]] = {
        q_name: {"h": [], "z": [], "y": [], "row_idx": []} for q_name in questions
    }
    with torch.inference_mode():
        for row_i, row in enumerate(row_list):
            exp = row.get("expected_output")
            if not isinstance(exp, Mapping):
                continue
            state = row.get("state")
            for q_name, q_spec in questions.items():
                if q_name not in exp or exp[q_name] is None:
                    continue
                target = _encode_target(q_name, q_spec, exp[q_name])
                if target is None:
                    continue
                ans_prefix, labels, label_token_ids = label_info[q_name]
                prompt = render_decision_prompt(
                    state, q_name, q_spec, labels, repeat_input=False, answer_prefix=ans_prefix
                )
                ids = list(tokenizer.encode(prompt, add_special_tokens=True))
                if read_twice_max > 0 and len(ids) <= read_twice_max:
                    prompt_rt = render_decision_prompt(
                        state, q_name, q_spec, labels, repeat_input=True, answer_prefix=ans_prefix
                    )
                    ids_rt = list(tokenizer.encode(prompt_rt, add_special_tokens=True))
                    if len(ids_rt) <= max_seq_len:
                        ids = ids_rt
                if len(ids) > max_seq_len:
                    ids = ids[-max_seq_len:]
                inp = torch.tensor([ids], dtype=torch.long, device=torch_dev)
                mask = torch.ones_like(inp)
                h = _last_hidden_state(model, inp, mask)
                z = _project_label_logits(model, h, label_token_ids)
                h_cpu = h[0].float().cpu()
                z_cpu = z[0].float().cpu()
                if hidden_size <= 0:
                    hidden_size = int(h_cpu.shape[0])
                cached[q_name]["h"].append(h_cpu)
                cached[q_name]["z"].append(z_cpu)
                cached[q_name]["y"].append(target)
                cached[q_name]["row_idx"].append(row_i)

    # Unload frozen backbone immediately after caching features!
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    train_set = set(split_idx["train"])
    select_set = set(split_idx["select"])
    report_set = set(split_idx["report"])

    head_tensors: dict[str, Any] = {}
    heads_config: dict[str, dict[str, Any]] = {}
    question_reports: dict[str, dict[str, Any]] = {}
    row_before_nlls: dict[int, list[float]] = {}
    row_after_nlls: dict[int, list[float]] = {}
    total_steps = 0
    train_losses: list[float] = []
    calibrated_any = False

    head_device = _resolve_device(device_spec)
    for q_name, q_spec in questions.items():
        q_type = str(q_spec["type"])
        options = list(q_spec["options"])
        outputs = 1 if q_type == "noul" else len(options)
        loss_name = {"noul": "bce_with_logits", "choice": "cross_entropy", "score": "ce_emd"}[q_type]
        c = cached[q_name]
        if not c["y"]:
            raise ActuatorRefusal(f"Decision question {q_name!r} has 0 labeled rows.")

        def _slice(fold_set: set[int], _c: dict[str, Any] = c) -> tuple[Any, Any, Any, list[int]]:
            idxs = [i for i, r_i in enumerate(_c["row_idx"]) if r_i in fold_set]
            if not idxs:
                return None, None, None, []
            return (
                torch.stack([_c["h"][i] for i in idxs], dim=0),
                torch.stack([_c["z"][i] for i in idxs], dim=0),
                torch.tensor([_c["y"][i] for i in idxs], dtype=torch.float32),
                [_c["row_idx"][i] for i in idxs],
            )

        h_tr, z_tr, y_tr, _tr_rows = _slice(train_set)
        h_sel, z_sel, y_sel, _sel_rows = _slice(select_set)
        h_rep, z_rep, y_rep, rep_row_idxs = _slice(report_set)
        if h_tr is None:
            raise ActuatorRefusal(
                f"Decision question {q_name!r} has 0 labeled rows in the training split."
            )

        fit = _fit_question_head(
            kind=q_type,
            outputs=outputs,
            h_train=h_tr,
            z_train=z_tr,
            y_train=y_tr,
            h_sel=h_sel,
            z_sel=z_sel,
            y_sel=y_sel,
            seed=seed,
            hidden_dim=hidden_dim,
            dropout=dropout,
            batch_size=batch_size,
            lrs=lrs,
            inits=inits,
            device=head_device,
        )
        head = fit["head"]
        total_steps += int(fit["steps_completed"])
        if fit["train_loss"] is not None:
            train_losses.append(float(fit["train_loss"]))

        # Temperature calibration on select_fold (121-point log grid [0.05, 20.0] + {1.0})
        temperature = 1.0
        sel_rec_th: dict[str, Any] | None = None
        if h_sel is not None:
            with torch.no_grad():
                sel_logits = head(h_sel.float(), _base_logits(q_type, z_sel.float(), outputs)).cpu()
            temperature = fit_temperature(
                lambda t, _qt=q_type, _sl=sel_logits, _ys=y_sel: _mean_nll(_qt, _sl, _ys, t)
            )
            calibrated_any = True
            if q_type == "noul":
                sel_probs = torch.sigmoid(sel_logits.double()[:, 0] / temperature).tolist()
                sel_hard = [1 if float(v) >= 0.5 else 0 for v in y_sel.tolist()]
                sel_rec_th = recommended_noul_threshold(sel_probs, sel_hard)

        for k, v in head.state_dict().items():
            head_tensors[f"{q_name}.{k}"] = v.detach().float().cpu().contiguous()

        heads_config[q_name] = {
            "init": fit["init"],
            "lr": fit["lr"],
            "best_epoch": fit["best_epoch"],
            "temperature": round(float(temperature), 6),
            "outputs": outputs,
            "loss": loss_name,
        }
        if sel_rec_th is not None:
            heads_config[q_name]["recommended_threshold"] = sel_rec_th["threshold"]

        # Untouched report_fold paired Before (zero-shot) vs After (calibrated head)
        q_rep: dict[str, Any] = {
            "type": q_type,
            "options": options,
            "training": {
                "init": fit["init"],
                "lr": fit["lr"],
                "best_epoch": fit["best_epoch"],
                "select_loss": fit["select_loss"],
                "zero_shot_select_loss": fit["zero_shot_loss"],
                "temperature": round(float(temperature), 6),
                "sweep": fit["sweep"],
            },
        }
        if h_rep is not None and eval_mode != "none":
            with torch.no_grad():
                zs_logits = _base_logits(q_type, z_rep.float(), outputs).cpu()
                tr_logits = head(h_rep.float(), zs_logits).cpu()
            zs_item_nlls = _per_item_nll(q_type, zs_logits, y_rep, 1.0)
            tr_item_nlls = _per_item_nll(q_type, tr_logits, y_rep, temperature)
            for r_i, zs_v, tr_v in zip(rep_row_idxs, zs_item_nlls, tr_item_nlls, strict=True):
                row_before_nlls.setdefault(r_i, []).append(float(zs_v))
                row_after_nlls.setdefault(r_i, []).append(float(tr_v))

            if q_type == "noul":
                zs_probs = torch.sigmoid(zs_logits.double()[:, 0]).numpy().tolist()
                tr_probs = torch.sigmoid(tr_logits.double()[:, 0] / temperature).numpy().tolist()
            else:
                zs_probs = torch.softmax(zs_logits.double(), dim=-1).numpy().tolist()
                tr_probs = torch.softmax(tr_logits.double() / temperature, dim=-1).numpy().tolist()

            y_rep_list = [float(v) for v in y_rep.tolist()]
            q_rep["before"] = decision_question_metrics(
                q_type,
                options,
                zs_probs,
                y_rep_list,
                nll_value=(sum(zs_item_nlls) / len(zs_item_nlls)),
            )
            q_rep["after"] = decision_question_metrics(
                q_type,
                options,
                tr_probs,
                y_rep_list,
                nll_value=(sum(tr_item_nlls) / len(tr_item_nlls)),
                recommended_threshold_info=sel_rec_th,
            )
            if sel_rec_th is not None:
                q_rep["after"]["select_recommended_threshold"] = sel_rec_th
        question_reports[q_name] = q_rep

    baseline_nlls, trained_nlls = _cluster_paired_row_nlls(row_before_nlls, row_after_nlls)

    # Write bundle artifacts
    bundle_dir = Path(output_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    head_file = "decision_head.safetensors"
    config_file = "decision_config.json"
    eval_file = "eval_report.json"

    st_torch.save_file(head_tensors, str(bundle_dir / head_file))

    config_doc: dict[str, Any] = {
        "format": "decision_bundle",
        "format_version": 1,
        "base_model": model_id,
        "base_model_revision": base_model_revision,
        "tokenizer_fingerprint": tok_fp,
        "adapter": {"kind": "frozen_head"},
        "head": {
            "kind": "residual_mlp",
            "hidden": hidden_dim,
            "activation": "gelu_erf",
            "layer_norm_eps": LAYER_NORM_EPS,
            "dropout": dropout,
        },
        "pooling": "answer_token",
        "prompt_format": PROMPT_FORMAT,
        "prompt_sha256": prompt_sha256,
        "read_twice_max_tokens": read_twice_max,
        "hidden_size": hidden_size,
        "max_seq_len": max_seq_len,
        "questions": questions,
        "heads": heads_config,
        "label_tokens": {
            q_name: {"answer_prefix": ap, "labels": lbls, "token_ids": tids}
            for q_name, (ap, lbls, tids) in label_info.items()
        },
        "calibrated": calibrated_any,
        "head_file": head_file,
        "fingerprint": decision_fingerprint(questions),
    }
    (bundle_dir / config_file).write_text(
        json.dumps(config_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    eval_report: dict[str, Any] = {
        "kind": "decision",
        "base_model": model_id,
        "split": split_manifest["counts"],
        "split_manifest_sha256": split_manifest_sha,
        "questions": question_reports,
        "paired_report_items": len(baseline_nlls),
        "before_mean_nll": (sum(baseline_nlls) / len(baseline_nlls)) if baseline_nlls else None,
        "after_mean_nll": (sum(trained_nlls) / len(trained_nlls)) if trained_nlls else None,
    }
    (bundle_dir / eval_file).write_text(
        json.dumps(eval_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    _manifest_path, manifest_sha = write_bundle_manifest(
        bundle_dir,
        kind="decision",
        config_filename=config_file,
        head_filename=head_file,
        eval_report_filename=eval_file,
        split_manifest_sha256=split_manifest_sha,
        base_model=model_id,
        base_model_revision=base_model_revision,
        tokenizer_fingerprint=tok_fp,
        extra={"fingerprint": config_doc["fingerprint"]},
    )

    baseline_heldout = (
        HeldoutScore(metric="nll", values=tuple(baseline_nlls)) if baseline_nlls else None
    )
    trained_heldout = (
        HeldoutScore(metric="nll", values=tuple(trained_nlls)) if trained_nlls else None
    )
    elapsed = time.perf_counter() - started
    mean_tr_loss = (sum(train_losses) / len(train_losses)) if train_losses else None
    return SpecialistRunResult(
        kind="decision",
        output_dir=bundle_dir,
        bundle_dir=bundle_dir,
        bundle_manifest_sha256=manifest_sha,
        artifact_kind="decision_bundle",
        steps_completed=total_steps,
        train_loss=mean_tr_loss,
        elapsed_seconds=elapsed,
        baseline_heldout=baseline_heldout,
        trained_heldout=trained_heldout,
        eval_report=eval_report,
        training_summary={
            "method": "decision",
            "base_model": model_id,
            "questions": list(questions),
            "steps_completed": total_steps,
            "train_loss": mean_tr_loss,
            "elapsed_seconds": round(elapsed, 3),
            "split": split_manifest["counts"],
            "bundle_manifest_sha256": manifest_sha,
        },
    )


__all__ = [
    "DEFAULT_DECISION_MODEL",
    "PROMPT_FORMAT",
    "extract_single_decision_features",
    "load_decision_backbone",
    "render_decision_prompt",
    "resolve_decision_questions",
    "resolve_single_token_labels",
    "run_decision_recipe",
]
