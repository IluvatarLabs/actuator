"""Model-agnostic frozen-backbone ``decision`` specialist workflow.

Supports ``noul`` (boolean/soft ``[0, 1]`` with ``BCEWithLogitsLoss``), ``choice``
(2..255 categories with ``CrossEntropyLoss``), and ``score`` (2..255 ordinal levels
with ``CE + 0.5 * squared_EMD(CDF)``). Extracts cached post-final-norm hidden states
``h`` and native ``lm_head`` label logits ``z`` in one frozen pass, unloads the backbone,
trains per-question ``ResidualHead`` MLPs, calibrates temperature on ``select_fold``, and
evaluates untouched ``report_fold`` paired NLL for Actuator's Ship-Gate Verdict.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.adapters.specialist._common import (
    DEFAULT_DROPOUT,
    DEFAULT_HIDDEN_DIM,
    DEFAULT_LRS,
    LAYER_NORM_EPS,
    build_split_manifest,
    extract_base_decoder,
    is_role_turn_list,
    load_frozen_causal_backbone,
    release_torch_model,
    resolve_torch_device,
    run_mlp_head_sweep,
    tokenizer_basic_fingerprint,
    write_json_file,
)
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
DEFAULT_INITS: tuple[str, ...] = ("residual", "cold")
EMD_WEIGHT = 0.5

_BASE_LABELS: tuple[str, ...] = tuple(
    [chr(c) for c in range(ord("A"), ord("Z") + 1)]
    + [chr(c) for c in range(ord("a"), ord("z") + 1)]
    + [str(i) for i in range(10)]
    + [f"@{i}" for i in range(200)]
)


def _format_state_text(state: Any) -> str:
    if isinstance(state, str):
        return state.strip()
    if (
        isinstance(state, Mapping)
        and set(state.keys()) == {"messages"}
        and is_role_turn_list(state["messages"])
    ):
        state = state["messages"]
    if is_role_turn_list(state):
        lines = []
        for turn in state:
            content = turn.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False, sort_keys=True, default=str)
            lines.append(f"{str(turn.get('role', 'user')).upper()}: {content}")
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
            (
                f"Decision question {q_name!r} has invalid type {raw.get('type')!r}; expected "
                "'noul', 'choice', or 'score'."
            )
        )
    instructions = raw.get("instructions")
    criteria = raw.get("criteria")
    levels = raw.get("levels")

    if q_type == "noul":
        if criteria is not None and not isinstance(criteria, Mapping):
            raise ActuatorRefusal(
                f"Decision question {q_name!r} (noul) criteria must be a mapping or null."
            )
        return {
            "type": "noul",
            "options": ["true", "false"],
            "instructions": instructions,
            "criteria": dict(criteria) if isinstance(criteria, Mapping) else None,
        }

    if q_type == "choice":
        opts_raw = (
            raw.get("options")
            if raw.get("options") is not None
            else (list(criteria.keys()) if isinstance(criteria, Mapping) else None)
        )
        if not isinstance(opts_raw, Sequence) or isinstance(opts_raw, (str, bytes)):
            raise ActuatorRefusal(
                (
                    f"Decision question {q_name!r} (choice) must declare 'options' or "
                    "'criteria' mapping."
                )
            )
        options = [str(o) for o in opts_raw]
        if not (MIN_OPTIONS <= len(options) <= MAX_OPTIONS):
            raise ActuatorRefusal(
                (
                    f"Decision question {q_name!r} (choice) must have {MIN_OPTIONS}.."
                    f"{MAX_OPTIONS} options, got {len(options)}."
                )
            )
        if len(set(options)) != len(options):
            raise ActuatorRefusal(
                f"Decision question {q_name!r} (choice) contains duplicate options."
            )
        norm_c = (
            {str(k): v for k, v in criteria.items()}
            if isinstance(criteria, Mapping)
            else {o: o for o in options}
        )
        return {
            "type": "choice",
            "options": options,
            "instructions": instructions,
            "criteria": norm_c,
        }

    levels_src = levels or raw.get("options") or criteria
    if not isinstance(levels_src, Sequence) or isinstance(levels_src, (str, bytes)):
        raise ActuatorRefusal(
            (
                f"Decision question {q_name!r} (score) must declare 'levels', 'options', or "
                "'criteria' list."
            )
        )
    levels_list = list(levels_src)
    if not (MIN_OPTIONS <= len(levels_list) <= MAX_OPTIONS):
        raise ActuatorRefusal(
            (
                f"Decision question {q_name!r} (score) must have {MIN_OPTIONS}..{MAX_OPTIONS} "
                f"levels, got {len(levels_list)}."
            )
        )
    options = [str(lv) for lv in levels_list]
    if len(set(options)) != len(options):
        options = [str(i + 1) for i in range(len(levels_list))]
    crit_list = (
        list(criteria)
        if isinstance(criteria, Sequence) and not isinstance(criteria, (str, bytes))
        else [str(lv) for lv in levels_list]
    )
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
                uniq_i = sorted(set(vals))
                if len(uniq_i) >= MIN_OPTIONS:
                    raw_specs[q_name] = {
                        "type": "score",
                        "levels": uniq_i,
                        "criteria": [str(x) for x in uniq_i],
                        "instructions": f"Score {q_name}.",
                    }
            else:
                uniq_s = sorted({str(v) for v in vals})
                if len(uniq_s) >= MIN_OPTIONS:
                    raw_specs[q_name] = {
                        "type": "choice",
                        "options": uniq_s,
                        "criteria": {s: s for s in uniq_s},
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
        if (
            isinstance(raw_val, (int, float))
            and 0.0 <= float(raw_val) <= 1.0
            and math.isfinite(float(raw_val))
        ):
            return float(raw_val)
        if isinstance(raw_val, str):
            low = raw_val.strip().lower()
            if low in ("true", "yes", "1"):
                return 1.0
            if low in ("false", "no", "0"):
                return 0.0
        raise ActuatorRefusal(
            (
                f"Invalid noul label {raw_val!r} for question {q_name!r}; expected bool or "
                "float in [0, 1]."
            )
        )
    opts = list(q_spec["options"])
    if q_type == "choice":
        if str(raw_val) in opts:
            return float(opts.index(str(raw_val)))
        raise ActuatorRefusal(
            f"Invalid choice label {raw_val!r} for question {q_name!r}; expected one of {opts}."
        )
    levels = list(q_spec.get("levels") or opts)
    if isinstance(raw_val, bool):
        raise ActuatorRefusal(
            f"Invalid score label {raw_val!r} for question {q_name!r}; expected one of {levels}."
        )
    for idx, lv in enumerate(levels):
        if not isinstance(lv, bool) and raw_val == lv:
            return float(idx)
    if str(raw_val) in opts:
        return float(opts.index(str(raw_val)))
    if isinstance(raw_val, (int, float)) and math.isfinite(float(raw_val)):
        for idx, lv in enumerate(levels):
            if isinstance(lv, bool):
                continue
            try:
                if float(lv) == float(raw_val):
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
        if (
            q_type == "choice"
            and isinstance(criteria, Mapping)
            and criteria.get(opt) not in (None, opt)
        ):
            desc = f" — {criteria[opt]}"
        elif q_type == "noul" and isinstance(criteria, Mapping) and criteria.get(opt) is not None:
            desc = f" — {criteria[opt]}"
        elif (
            q_type == "score"
            and isinstance(criteria, Sequence)
            and not isinstance(criteria, (str, bytes))
        ):
            idx = options.index(opt)
            if idx < len(criteria) and str(criteria[idx]) != opt:
                desc = f" — {criteria[idx]}"
        option_lines.append(f"{lbl}) {opt}{desc}")
    header = f"Question ({q_name}): {instructions}" if instructions else f"Question: {q_name}"
    body = f"Input:\n{state_text}" + (
        f"\n\nInput (read again carefully):\n{state_text}" if repeat_input else ""
    )
    return (
        f"{body}\n\n{header}\nOptions:\n"
        + "\n".join(option_lines)
        + f"\n\nRespond with a single option label only.\n{answer_prefix}"
    )


def resolve_single_token_labels(
    tokenizer: Any,
    num_options: int,
    *,
    sample_prefix: str = "Respond with a single option label only.\n",
) -> tuple[str, list[str], list[int]]:
    """Validate that EVERY option label encodes to exactly 1 token in rendered prompt context."""
    if not (MIN_OPTIONS <= num_options <= MAX_OPTIONS):
        raise ActuatorRefusal(
            f"Decision questions require {MIN_OPTIONS}..{MAX_OPTIONS} options, got {num_options}."
        )
    prefixes = ("Answer: ", "\nAnswer:\n", "Answer:")

    def _try_candidates(ans_prefix: str, cands: Sequence[str]) -> tuple[list[str], list[int]]:
        full = sample_prefix + ans_prefix
        p_ids = list(tokenizer.encode(full, add_special_tokens=False))
        chosen_l: list[str] = []
        chosen_i: list[int] = []
        seen: set[int] = set()
        for cand in cands:
            if len(chosen_l) >= num_options:
                break
            merged = list(tokenizer.encode(full + cand, add_special_tokens=False))
            if (len(merged) == len(p_ids) + 1) and (merged[:-1] == p_ids):
                tid = int(merged[-1])
                if tid not in seen:
                    seen.add(tid)
                    chosen_l.append(cand)
                    chosen_i.append(tid)
        return chosen_l, chosen_i

    for pool in (_BASE_LABELS[:num_options], _BASE_LABELS):
        for ans_prefix in prefixes:
            labels, ids = _try_candidates(ans_prefix, pool)
            if len(labels) == num_options:
                return ans_prefix, labels, ids
    raise ActuatorRefusal(
        f"Tokenizer {getattr(tokenizer, 'name_or_path', type(tokenizer).__name__)} could not "
        f"encode {num_options} distinct single-token option labels in rendered prompt context."
    )


def _tokenizer_fingerprint(tokenizer: Any) -> str:
    return tokenizer_basic_fingerprint(tokenizer, include_class=True, include_chat_template=True)


def _project_label_logits(model: Any, h: Any, label_token_ids: Sequence[int]) -> Any:
    """Project post-final-norm hidden state ``h`` onto ``label_token_ids`` preserving native scalers."""
    import torch
    import torch.nn.functional as F

    lm_head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    lm_head = lm_head if lm_head is not None else getattr(model, "lm_head", None)
    if lm_head is None or not hasattr(lm_head, "weight"):
        raise ContractMismatch(
            f"Backbone {type(model).__name__} exposes no output embedding / lm_head weight.",
            errors=(f"missing lm_head on {type(model).__name__}",),
        )
    idx = torch.tensor(list(label_token_ids), device=lm_head.weight.device, dtype=torch.long)
    w_rows = lm_head.weight.index_select(0, idx)
    bias = getattr(lm_head, "bias", None)
    z = F.linear(
        h.to(device=w_rows.device, dtype=w_rows.dtype),
        w_rows,
        bias.index_select(0, idx) if bias is not None else None,
    ).float()
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None

    def _get_attr(attr_name: str) -> float | None:
        for obj in (model, cfg, text_cfg):
            val = getattr(obj, attr_name, None) if obj is not None else None
            if (
                isinstance(val, (int, float))
                and not isinstance(val, bool)
                and math.isfinite(float(val))
            ):
                return float(val)
        return None

    for mul_attr in ("logit_scale", "output_multiplier", "lm_head_multiplier"):
        val = _get_attr(mul_attr)
        if val is not None and val != 1.0:
            z = z * val
    div_val = _get_attr("logits_scaling")
    if div_val is not None and div_val != 1.0 and div_val > 0.0:
        z = z / div_val
    softcap = _get_attr("final_logit_softcapping")
    if softcap is not None and softcap > 0.0:
        z = torch.tanh(z / softcap) * softcap
    return z


def _last_hidden_state(model: Any, input_ids: Any, attention_mask: Any) -> Any:
    base = extract_base_decoder(model)
    if base is not None:
        return base(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True
        ).last_hidden_state[:, -1, :]
    return model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        use_cache=False,
        return_dict=True,
    ).hidden_states[-1][:, -1, :]


def load_decision_backbone(
    model_id: str,
    *,
    device: str = "auto",
    expected_tokenizer_fingerprint: str | None = None,
    expected_hidden_size: int | None = None,
) -> tuple[Any, Any]:
    """Load any HF ``AutoModelForCausalLM`` backbone + tokenizer for decision feature extraction."""

    def _check_tok(tok: Any) -> None:
        if expected_tokenizer_fingerprint is not None:
            actual = _tokenizer_fingerprint(tok)
            if actual != expected_tokenizer_fingerprint:
                raise ContractMismatch(
                    f"Tokenizer fingerprint drift for decision backbone {model_id!r}.",
                    errors=(
                        (
                            f"expected tokenizer_fingerprint {expected_tokenizer_fingerprint}, "
                            f"got {actual}"
                        ),
                    ),
                )

    model, tokenizer, _ = load_frozen_causal_backbone(
        model_id,
        device=device,
        expected_hidden_size=expected_hidden_size,
        tokenizer_validator=_check_tok,
    )
    return model, tokenizer


def _tokenize_decision_prompt(
    tokenizer: Any,
    state: Any,
    q_name: str,
    q_spec: Mapping[str, Any],
    ans_prefix: str,
    labels: Sequence[str],
    max_seq_len: int,
    read_twice_max: int,
) -> list[int]:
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
    return ids[-max_seq_len:] if len(ids) > max_seq_len else ids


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

    ans_prefix, labels, label_token_ids = resolve_single_token_labels(
        tokenizer, len(q_spec["options"])
    )
    ids = _tokenize_decision_prompt(
        tokenizer, state, q_name, q_spec, ans_prefix, labels, max_seq_len, read_twice_max_tokens
    )
    dev = next(model.parameters()).device
    inp = torch.tensor([ids], dtype=torch.long, device=dev)
    with torch.inference_mode():
        h = _last_hidden_state(model, inp, torch.ones_like(inp))
        z = _project_label_logits(model, h, label_token_ids)
    return h[0].float().cpu().numpy(), [float(v) for v in z[0].float().cpu().tolist()]


# ---------------------------------------------------------------------------
# ResidualHead training (lazy torch)
# ---------------------------------------------------------------------------


def _build_residual_head(
    hidden_size: int, outputs: int, init: str, hidden_dim: int, dropout: float
) -> Any:
    import torch
    import torch.nn.functional as F

    class ResidualHead(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.alpha = torch.nn.Parameter(torch.ones(1) if init == "residual" else torch.zeros(1))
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
    return (z[:, 0] - z[:, 1])[:, None] if kind == "noul" else z[:, :outputs]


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
    vals = (
        F.binary_cross_entropy_with_logits(scaled[:, 0], y.double(), reduction="none")
        if kind == "noul"
        else F.cross_entropy(scaled, y.long(), reduction="none")
    )
    return [float(v) for v in vals.cpu().tolist()]


def _mean_nll(kind: str, logits: Any, y: Any, temperature: float) -> float:
    vals = _per_item_nll(kind, logits, y, temperature)
    return (sum(vals) / len(vals)) if vals else 0.0


def _fit_question_head(
    kind: str,
    outputs: int,
    train_data: tuple[Any, Any, Any],
    sel_data: tuple[Any, Any, Any] | None,
    hp: Mapping[str, Any],
    device: Any,
) -> dict[str, Any]:
    import torch

    h_tr, z_tr, y_tr = (t.to(device).float() for t in train_data)
    base_tr = _base_logits(kind, z_tr, outputs)
    has_sel = sel_data is not None and int(sel_data[2].shape[0]) > 0
    if has_sel and sel_data is not None:
        h_s, z_s, y_s = (t.to(device).float() for t in sel_data)
        base_s = _base_logits(kind, z_s, outputs)
        with torch.no_grad():
            zero_shot_loss: float | None = float(_head_loss(kind, base_s, y_s))
    else:
        h_s = base_s = y_s = None
        zero_shot_loss = None

    hidden_size = int(h_tr.shape[1])
    use_inits = tuple(hp["inits"]) if has_sel else ("residual",)
    use_lrs = tuple(hp["lrs"]) if has_sel else (tuple(hp["lrs"])[:1] or (3e-4,))
    configs = [{"init": init_m, "lr": float(lr)} for init_m in use_inits for lr in use_lrs]

    def _eval_fold(head: Any, hx: Any, bx: Any, yx: Any) -> float:
        with torch.no_grad():
            return float(_head_loss(kind, head(hx, bx), yx))

    res = run_mlp_head_sweep(
        configs=configs,
        build_head=lambda c: _build_residual_head(
            hidden_size, outputs, c["init"], int(hp["hidden_dim"]), float(hp["dropout"])
        ),
        batch_loss_fn=lambda head, idx: _head_loss(kind, head(h_tr[idx], base_tr[idx]), y_tr[idx]),
        eval_train_fn=lambda head: _eval_fold(head, h_tr, base_tr, y_tr),
        eval_select_fn=(lambda head: _eval_fold(head, h_s, base_s, y_s)) if has_sel else None,
        n_train=int(y_tr.shape[0]),
        batch_size=int(hp["batch_size"]),
        seed=int(hp["seed"]),
        device=device,
    )
    res["head"].alpha.requires_grad_(True)
    return {
        "head": res["head"],
        "init": res["best_cfg"]["init"],
        "lr": res["best_cfg"]["lr"],
        "best_epoch": res["best_epoch"],
        "select_loss": res["select_loss"],
        "zero_shot_loss": zero_shot_loss,
        "train_loss": res["train_loss"],
        "steps_completed": res["steps_completed"],
        "sweep": res["sweep"],
    }


def _cluster_paired_row_nlls(
    row_before_nlls: Mapping[int, Sequence[float]], row_after_nlls: Mapping[int, Sequence[float]]
) -> tuple[list[float], list[float]]:
    before_out = []
    after_out = []
    for r_i in sorted(set(row_before_nlls) & set(row_after_nlls)):
        b_vals = row_before_nlls[r_i]
        a_vals = row_after_nlls[r_i]
        if b_vals and len(b_vals) == len(a_vals):
            before_out.append(sum(float(v) for v in b_vals) / len(b_vals))
            after_out.append(sum(float(v) for v in a_vals) / len(a_vals))
    return before_out, after_out


def _cache_decision_features(
    model: Any,
    tokenizer: Any,
    row_list: Sequence[Mapping[str, Any]],
    questions: Mapping[str, Mapping[str, Any]],
    label_info: Mapping[str, tuple[str, list[str], list[int]]],
    *,
    max_seq_len: int,
    read_twice_max: int,
) -> tuple[dict[str, dict[str, list[Any]]], int]:
    import torch

    torch_dev = next(model.parameters()).device
    hidden_size = int(getattr(getattr(model, "config", None), "hidden_size", 0) or 0)
    cached: dict[str, dict[str, list[Any]]] = {
        q: {"h": [], "z": [], "y": [], "row_idx": []} for q in questions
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
                ids = _tokenize_decision_prompt(
                    tokenizer,
                    state,
                    q_name,
                    q_spec,
                    ans_prefix,
                    labels,
                    max_seq_len,
                    read_twice_max,
                )
                inp = torch.tensor([ids], dtype=torch.long, device=torch_dev)
                h = _last_hidden_state(model, inp, torch.ones_like(inp))
                z = _project_label_logits(model, h, label_token_ids)
                h_cpu = h[0].float().cpu()
                if hidden_size <= 0:
                    hidden_size = int(h_cpu.shape[0])
                cached[q_name]["h"].append(h_cpu)
                cached[q_name]["z"].append(z[0].float().cpu())
                cached[q_name]["y"].append(target)
                cached[q_name]["row_idx"].append(row_i)
    return cached, hidden_size


def _train_and_eval_question(
    q_name: str,
    q_spec: Mapping[str, Any],
    c: Mapping[str, list[Any]],
    split_sets: tuple[set[int], set[int], set[int]],
    hp: Mapping[str, Any],
    head_device: Any,
    eval_mode: str,
) -> dict[str, Any]:
    import torch

    q_type = str(q_spec["type"])
    options = list(q_spec["options"])
    outputs = 1 if q_type == "noul" else len(options)
    if not c["y"]:
        raise ActuatorRefusal(f"Decision question {q_name!r} has 0 labeled rows.")

    def _slice(fold: set[int]) -> tuple[tuple[Any, Any, Any] | None, list[int]]:
        idxs = [i for i, r_i in enumerate(c["row_idx"]) if r_i in fold]
        if not idxs:
            return None, []
        pack = (
            torch.stack([c["h"][i] for i in idxs], dim=0),
            torch.stack([c["z"][i] for i in idxs], dim=0),
            torch.tensor([c["y"][i] for i in idxs], dtype=torch.float32),
        )
        return pack, [c["row_idx"][i] for i in idxs]

    tr_pack, _ = _slice(split_sets[0])
    sel_pack, _ = _slice(split_sets[1])
    rep_pack, rep_rows = _slice(split_sets[2])
    if tr_pack is None:
        raise ActuatorRefusal(
            f"Decision question {q_name!r} has 0 labeled rows in the training split."
        )

    fit = _fit_question_head(q_type, outputs, tr_pack, sel_pack, hp, head_device)
    head = fit["head"]
    temperature = 1.0
    sel_rec_th = None
    calibrated = False
    if sel_pack is not None:
        h_s, z_s, y_s = sel_pack
        with torch.no_grad():
            sel_logits = head(h_s.float(), _base_logits(q_type, z_s.float(), outputs)).cpu()
        temperature = fit_temperature(lambda t: _mean_nll(q_type, sel_logits, y_s, t))
        calibrated = True
        if q_type == "noul":
            sel_probs = torch.sigmoid(sel_logits.double()[:, 0] / temperature).tolist()
            sel_rec_th = recommended_noul_threshold(
                sel_probs, [1 if float(v) >= 0.5 else 0 for v in y_s.tolist()]
            )

    loss_name = {"noul": "bce_with_logits", "choice": "cross_entropy", "score": "ce_emd"}[q_type]
    head_cfg: dict[str, Any] = {
        "init": fit["init"],
        "lr": fit["lr"],
        "best_epoch": fit["best_epoch"],
        "temperature": round(float(temperature), 6),
        "outputs": outputs,
        "loss": loss_name,
        **({"recommended_threshold": sel_rec_th["threshold"]} if sel_rec_th is not None else {}),
    }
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
    row_pairs: list[tuple[int, float, float]] = []
    if rep_pack is not None and eval_mode != "none":
        h_r, z_r, y_r = rep_pack
        with torch.no_grad():
            zs_logits = _base_logits(q_type, z_r.float(), outputs).cpu()
            tr_logits = head(h_r.float(), zs_logits).cpu()
        zs_nlls = _per_item_nll(q_type, zs_logits, y_r, 1.0)
        tr_nlls = _per_item_nll(q_type, tr_logits, y_r, temperature)
        row_pairs = [
            (r_i, float(bv), float(av))
            for r_i, bv, av in zip(rep_rows, zs_nlls, tr_nlls, strict=True)
        ]
        if q_type == "noul":
            zs_p = torch.sigmoid(zs_logits.double()[:, 0]).numpy().tolist()
            tr_p = torch.sigmoid(tr_logits.double()[:, 0] / temperature).numpy().tolist()
        else:
            zs_p = torch.softmax(zs_logits.double(), dim=-1).numpy().tolist()
            tr_p = torch.softmax(tr_logits.double() / temperature, dim=-1).numpy().tolist()
        y_list = [float(v) for v in y_r.tolist()]
        q_rep["before"] = decision_question_metrics(
            q_type, options, zs_p, y_list, nll_value=sum(zs_nlls) / len(zs_nlls)
        )
        q_rep["after"] = decision_question_metrics(
            q_type,
            options,
            tr_p,
            y_list,
            nll_value=sum(tr_nlls) / len(tr_nlls),
            recommended_threshold_info=sel_rec_th,
        )
        if sel_rec_th is not None:
            q_rep["after"]["select_recommended_threshold"] = sel_rec_th

    return {
        "tensors": {
            f"{q_name}.{k}": v.detach().float().cpu().contiguous()
            for k, v in head.state_dict().items()
        },
        "head_cfg": head_cfg,
        "report": q_rep,
        "row_pairs": row_pairs,
        "steps": int(fit["steps_completed"]),
        "train_loss": fit["train_loss"],
        "calibrated": calibrated,
    }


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

    from actuator.adapters.specialist import SpecialistRunResult
    from actuator.eval.heldout import HeldoutScore

    _ = verbose, run_dir
    started = time.perf_counter()
    row_list = [dict(r) for r in rows]
    if not row_list:
        raise ActuatorRefusal("Decision recipe received 0 training rows.")

    dec = getattr(recipe.transform, "decision", None)
    max_seq_len = int(getattr(dec, "max_seq_len", 4096) if dec is not None else 4096)
    read_twice_max = int(getattr(dec, "read_twice_max_tokens", 3000) if dec is not None else 3000)
    seed = int(getattr(recipe.run, "seed", 42))
    device_spec = str(getattr(recipe.trainer_settings, "device", None) or "auto")
    model_id = str(recipe.model or DEFAULT_DECISION_MODEL)
    hp = {
        "hidden_dim": int(
            getattr(dec, "hidden_dim", DEFAULT_HIDDEN_DIM)
            if dec is not None
            else DEFAULT_HIDDEN_DIM
        ),
        "dropout": float(
            getattr(dec, "dropout", DEFAULT_DROPOUT) if dec is not None else DEFAULT_DROPOUT
        ),
        "batch_size": int(getattr(dec, "batch_size", 64) if dec is not None else 64),
        "lrs": tuple(getattr(dec, "lrs", DEFAULT_LRS) if dec is not None else DEFAULT_LRS),
        "inits": tuple(getattr(dec, "inits", DEFAULT_INITS) if dec is not None else DEFAULT_INITS),
        "seed": seed,
    }
    questions = resolve_decision_questions(
        row_list, getattr(dec, "questions", None) if dec is not None else None
    )
    group_keys = [
        str(
            r.get("session_id")
            or r.get("group_id")
            or (r.get("metadata") if isinstance(r.get("metadata"), Mapping) else {}).get(
                "session_id"
            )
            or (r.get("metadata") if isinstance(r.get("metadata"), Mapping) else {}).get("group_id")
            or normalize_prompt_key(r.get("state"))
        )
        for r in row_list
    ]
    split_idx = (
        {"train": list(range(len(row_list))), "select": [], "report": []}
        if eval_mode == "none"
        else group_split_indices(
            group_keys,
            seed=seed,
            select_fraction=float(
                getattr(dec, "select_fraction", 0.15) if dec is not None else 0.15
            ),
            report_fraction=float(
                getattr(dec, "report_fraction", 0.15) if dec is not None else 0.15
            ),
        )
    )
    split_manifest, split_manifest_sha = build_split_manifest(seed, split_idx)

    model, tokenizer = load_decision_backbone(model_id, device=device_spec)
    base_rev = getattr(getattr(model, "config", None), "_commit_hash", None)
    tok_fp = _tokenizer_fingerprint(tokenizer)
    label_info = {
        q: resolve_single_token_labels(tokenizer, len(s["options"])) for q, s in questions.items()
    }
    prompt_sha = sha256_json(
        {
            "format": PROMPT_FORMAT,
            "probes": {
                q: render_decision_prompt(
                    "probe state",
                    q,
                    s,
                    label_info[q][1],
                    repeat_input=False,
                    answer_prefix=label_info[q][0],
                )
                for q, s in sorted(questions.items())
            },
        }
    )
    cached, hidden_size = _cache_decision_features(
        model,
        tokenizer,
        row_list,
        questions,
        label_info,
        max_seq_len=max_seq_len,
        read_twice_max=read_twice_max,
    )
    release_torch_model(model)

    split_sets = (set(split_idx["train"]), set(split_idx["select"]), set(split_idx["report"]))
    head_device = resolve_torch_device(device_spec)
    head_tensors: dict[str, Any] = {}
    heads_cfg: dict[str, dict[str, Any]] = {}
    q_reports: dict[str, dict[str, Any]] = {}
    row_before: dict[int, list[float]] = {}
    row_after: dict[int, list[float]] = {}
    total_steps = 0
    train_losses = []
    calibrated_any = False
    for q_name, q_spec in questions.items():
        q_out = _train_and_eval_question(
            q_name, q_spec, cached[q_name], split_sets, hp, head_device, eval_mode
        )
        head_tensors.update(q_out["tensors"])
        heads_cfg[q_name] = q_out["head_cfg"]
        q_reports[q_name] = q_out["report"]
        total_steps += q_out["steps"]
        calibrated_any = calibrated_any or q_out["calibrated"]
        if q_out["train_loss"] is not None:
            train_losses.append(float(q_out["train_loss"]))
        for r_i, bv, av in q_out["row_pairs"]:
            row_before.setdefault(r_i, []).append(bv)
            row_after.setdefault(r_i, []).append(av)

    base_nlls, tr_nlls = _cluster_paired_row_nlls(row_before, row_after)
    bundle_dir = Path(output_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    head_file = "decision_head.safetensors"
    config_file = "decision_config.json"
    eval_file = "eval_report.json"
    st_torch.save_file(head_tensors, str(bundle_dir / head_file))
    fp = decision_fingerprint(questions)
    write_json_file(
        bundle_dir / config_file,
        {
            "format": "decision_bundle",
            "format_version": 1,
            "base_model": model_id,
            "base_model_revision": base_rev,
            "tokenizer_fingerprint": tok_fp,
            "adapter": {"kind": "frozen_head"},
            "head": {
                "kind": "residual_mlp",
                "hidden": hp["hidden_dim"],
                "activation": "gelu_erf",
                "layer_norm_eps": LAYER_NORM_EPS,
                "dropout": hp["dropout"],
            },
            "pooling": "answer_token",
            "prompt_format": PROMPT_FORMAT,
            "prompt_sha256": prompt_sha,
            "read_twice_max_tokens": read_twice_max,
            "hidden_size": hidden_size,
            "max_seq_len": max_seq_len,
            "questions": questions,
            "heads": heads_cfg,
            "label_tokens": {
                q: {"answer_prefix": ap, "labels": lb, "token_ids": tids}
                for q, (ap, lb, tids) in label_info.items()
            },
            "calibrated": calibrated_any,
            "head_file": head_file,
            "fingerprint": fp,
        },
    )
    eval_report = {
        "kind": "decision",
        "base_model": model_id,
        "split": split_manifest["counts"],
        "split_manifest_sha256": split_manifest_sha,
        "questions": q_reports,
        "paired_report_items": len(base_nlls),
        "before_mean_nll": (sum(base_nlls) / len(base_nlls)) if base_nlls else None,
        "after_mean_nll": (sum(tr_nlls) / len(tr_nlls)) if tr_nlls else None,
    }
    write_json_file(bundle_dir / eval_file, eval_report)
    _, manifest_sha = write_bundle_manifest(
        bundle_dir,
        kind="decision",
        config_filename=config_file,
        head_filename=head_file,
        eval_report_filename=eval_file,
        split_manifest_sha256=split_manifest_sha,
        base_model=model_id,
        base_model_revision=base_rev,
        tokenizer_fingerprint=tok_fp,
        extra={"fingerprint": fp},
    )
    elapsed = time.perf_counter() - started
    mean_tr = (sum(train_losses) / len(train_losses)) if train_losses else None
    return SpecialistRunResult(
        kind="decision",
        output_dir=bundle_dir,
        bundle_dir=bundle_dir,
        bundle_manifest_sha256=manifest_sha,
        artifact_kind="decision_bundle",
        steps_completed=total_steps,
        train_loss=mean_tr,
        elapsed_seconds=elapsed,
        baseline_heldout=HeldoutScore(metric="nll", values=tuple(base_nlls)) if base_nlls else None,
        trained_heldout=HeldoutScore(metric="nll", values=tuple(tr_nlls)) if tr_nlls else None,
        eval_report=eval_report,
        training_summary={
            "method": "decision",
            "base_model": model_id,
            "questions": list(questions),
            "steps_completed": total_steps,
            "train_loss": mean_tr,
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
