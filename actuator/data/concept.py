"""Concept-to-dataset planning, preview, and build engine + CLI registration.

Shares atomic writing, provider preflight, completion dispatch, sanity checks, and verdict
parsing via :mod:`actuator.data._synth`. Zero top-level PyTorch imports.
"""

from __future__ import annotations

import argparse
import ast
import inspect
import itertools
import json
import math
import random
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from actuator.data._synth import (
    call_complete_text,
    check_reply_sanity,
    extract_prompt_text,
    normalize_prompt,
    parse_verdict,
    preflight_provider,
    refuse_existing_paths,
    sha256_file,
    write_json_safe,
    write_jsonl_safe,
)
from actuator.data.rows import DataRefusal
from actuator.errors import ActuatorRefusal

if TYPE_CHECKING:
    from actuator.recipes.data import ColumnSpec, ConceptDataSpec, VarietyAxis

__all__ = [
    "CONCEPT_MANIFEST_SCHEMA",
    "CONCEPT_PLAN_SCHEMA",
    "CONCEPT_PREVIEW_SCHEMA",
    "build_concept_dataset",
    "plan_concept_dataset",
    "preview_concept_dataset",
    "register_concept_and_distill_commands",
    "run_concept_or_distill_command",
]

CONCEPT_PLAN_SCHEMA = "actuator.concept-data-plan/v1"
CONCEPT_PREVIEW_SCHEMA = "actuator.concept-data-preview/v1"
CONCEPT_MANIFEST_SCHEMA = "actuator.concept-dataset-manifest/v1"
DEFAULT_KNOWN_WRONG_ANSWER = "__ACTUATOR_KNOWN_WRONG_ANSWER_9f8e7d6c__"

_MAX_EXACT_CARTESIAN = 50_000
_VERBALIZED_CANDIDATE_RE = re.compile(
    r"<candidate(?:\s+prob=['\"]?([0-9.]+)['\"]?)?[^>]*>(.*?)</candidate>",
    re.IGNORECASE | re.DOTALL,
)


def _wrap_verbalized_sampling(prompt: str, k: int) -> str:
    return (
        f"{prompt}\n\n"
        f"Generate {k} genuinely distinct, high-quality candidates spanning different valid "
        "approaches. Assign each candidate a probability summing to 1.0 and wrap each one as:\n"
        '<candidate prob="0.25">...</candidate>'
    )


def _select_verbalized_candidate(raw_text: str, rng: random.Random) -> tuple[str, int]:
    candidates: list[tuple[float, str]] = []
    for raw_prob, body in _VERBALIZED_CANDIDATE_RE.findall(raw_text or ""):
        cleaned = body.strip()
        if not cleaned:
            continue
        try:
            prob = float(raw_prob) if raw_prob else 1.0
        except ValueError:
            prob = 1.0
        if not math.isfinite(prob) or prob <= 0.0:
            prob = 1.0
        candidates.append((prob, cleaned))
    if not candidates:
        return (raw_text or "").strip(), 1
    chosen = rng.choices([t for _, t in candidates], weights=[w for w, _ in candidates], k=1)[0]
    return chosen, len(candidates)


def _derive_known_wrong_answer(
    row: Mapping[str, Any], reference_answer: str, context: Mapping[str, Any] | None = None
) -> str:
    for src in (context or {}, row):
        for key in ("known_wrong", "known_wrong_answer"):
            raw = src.get(key)
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
    if reference_answer.strip() == DEFAULT_KNOWN_WRONG_ANSWER:
        return f"{DEFAULT_KNOWN_WRONG_ANSWER}_alt"
    return DEFAULT_KNOWN_WRONG_ANSWER


class _SafeFormatDict(dict[str, Any]):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def _default_columns_for_method(method: str) -> tuple[ColumnSpec, ...]:
    from actuator.recipes.data import ColumnSpec

    prompt_tpl = (
        "Write one realistic, self-contained user request for the following concept.\n"
        "Concept: {concept}\n{variety_block}Return only the user prompt text, without preamble."
    )
    if method == "dpo":
        return (
            ColumnSpec(name="prompt", kind="prompt", template=prompt_tpl),
            ColumnSpec(
                name="chosen",
                kind="completion",
                template=(
                    "Write an accurate, clear, helpful assistant response to the user request.\n"
                    "Concept: {concept}\n{variety_block}User request:\n{prompt}"
                ),
            ),
            ColumnSpec(
                name="rejected",
                kind="completion",
                template=(
                    "Write a plausible but flawed, overly vague, or suboptimal assistant response "
                    "to the user request (for preference contrast).\n"
                    "Concept: {concept}\n{variety_block}User request:\n{prompt}"
                ),
            ),
        )
    if method == "grpo":
        return (
            ColumnSpec(
                name="prompt",
                kind="prompt",
                template=(
                    "Write one self-contained, objectively verifiable problem or task for "
                    "reinforcement learning.\nConcept: {concept}\n{variety_block}Return only the task prompt."
                ),
            ),
            ColumnSpec(
                name="answer",
                kind="completion",
                template=(
                    "Provide the exact, verified reference answer for the following task.\n"
                    "Concept: {concept}\nTask:\n{prompt}\nReturn only the concise reference answer."
                ),
            ),
        )
    return (
        ColumnSpec(name="prompt", kind="prompt", template=prompt_tpl),
        ColumnSpec(
            name="completion",
            kind="completion",
            template=(
                "Write an accurate, clear, well-structured assistant response to the user request.\n"
                "Concept: {concept}\n{variety_block}User request:\n{prompt}"
            ),
        ),
    )


def _cartesian_size(axes: Sequence[VarietyAxis]) -> int:
    total = 1 if axes else 0
    for axis in axes:
        total *= len(axis.values)
        if total > _MAX_EXACT_CARTESIAN:
            return total
    return total


def _sample_variety_slots(
    axes: Sequence[VarietyAxis], *, heldout_count: int, train_count: int, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    total = heldout_count + train_count
    rng = random.Random(seed)
    seed_base = (seed & 0x7FFFFFFF) * 10_000 + 1
    heldout_seeds = [seed_base + i for i in range(heldout_count)]
    train_seeds = [seed_base + heldout_count + 1_000_000 + i for i in range(train_count)]

    if not axes:
        heldout_combos = [{} for _ in range(heldout_count)]
        train_combos = [{} for _ in range(train_count)]
    else:
        has_weights = any(axis.weights is not None for axis in axes)
        space = _cartesian_size(axes)
        if not has_weights and total <= space <= _MAX_EXACT_CARTESIAN:
            all_combos = [
                {axis.name: val for axis, val in zip(axes, combo, strict=True)}
                for combo in itertools.product(*(axis.values for axis in axes))
            ]
            rng.shuffle(all_combos)
            heldout_combos = all_combos[:heldout_count]
            train_combos = all_combos[heldout_count:total]
        else:

            def _draw() -> dict[str, str]:
                return {
                    ax.name: (
                        rng.choices(ax.values, weights=ax.weights, k=1)[0]
                        if ax.weights
                        else rng.choice(ax.values)
                    )
                    for ax in axes
                }

            heldout_combos = [_draw() for _ in range(heldout_count)]
            train_combos = [_draw() for _ in range(train_count)]

    heldout_slots = [
        {
            "slot_id": f"heldout-{i:04d}",
            "split": "heldout",
            "index": i,
            "seed": heldout_seeds[i],
            "variety": heldout_combos[i],
        }
        for i in range(heldout_count)
    ]
    train_slots = [
        {
            "slot_id": f"train-{i:04d}",
            "split": "train",
            "index": i,
            "seed": train_seeds[i],
            "variety": train_combos[i],
        }
        for i in range(train_count)
    ]
    return heldout_slots, train_slots


def plan_concept_dataset(
    spec: ConceptDataSpec, *, out_path: str | Path | None = None
) -> dict[str, Any]:
    """Deterministically build an editable concept-dataset plan without spending any tokens."""
    from actuator.eval.providers import (
        parse_provider_spec,
        provider_egress_notice,
        require_capability,
    )

    parsed = parse_provider_spec(spec.provider)
    require_capability(spec.provider, "generation", context="concept dataset generation")
    columns = spec.columns or _default_columns_for_method(spec.method)
    calls_per_row = sum(1 for col in columns if col.kind in ("prompt", "completion", "judge"))
    heldout_slots, train_slots = _sample_variety_slots(
        spec.axes, heldout_count=spec.heldout_count, train_count=spec.count, seed=spec.seed
    )
    total_rows = spec.heldout_count + spec.count
    plan: dict[str, Any] = {
        "schema": CONCEPT_PLAN_SCHEMA,
        "name": spec.name,
        "concept": spec.concept,
        "method": spec.method,
        "provider": spec.provider,
        "provider_info": parsed.as_dict(),
        "provider_egress_notice": provider_egress_notice(parsed),
        "mask_pii": spec.mask_pii,
        "seed": spec.seed,
        "system_prompt": spec.system_prompt,
        "verifier": spec.verifier,
        "heldout_first": True,
        "counts": {"heldout": spec.heldout_count, "train": spec.count, "total": total_rows},
        "calls_per_row": calls_per_row,
        "estimated_calls": total_rows * calls_per_row,
        "estimated_preview_calls": min(5, total_rows) * calls_per_row,
        "axes": [ax.model_dump(mode="json") for ax in spec.axes],
        "columns": [col.model_dump(mode="json") for col in columns],
        "heldout_slots": heldout_slots,
        "train_slots": train_slots,
    }
    if out_path is not None:
        target = write_json_safe(out_path, plan, indent=2, sort_keys=True)
        plan["plan_file"] = str(target)
    return plan


def _run_code_check(col: ColumnSpec, rendered: str, context: Mapping[str, Any]) -> tuple[bool, str]:
    directive = col.template.strip()
    lower = directive.lower()
    candidate = str(
        context.get("completion")
        or context.get("answer")
        or context.get("chosen")
        or rendered.strip()
    )
    if lower.startswith("regex:"):
        pattern = directive[6:].strip()
        try:
            ok = bool(re.search(pattern, candidate))
        except re.error as exc:
            raise DataRefusal(
                f"column {col.name!r}: invalid regex pattern {pattern!r}: {exc}"
            ) from None
        return ok, ("ok" if ok else "regex_mismatch")
    if lower.startswith("json"):
        try:
            json.loads(candidate)
            return True, "valid_json"
        except ValueError:
            return False, "invalid_json"
    if lower.startswith(("python", "ast")):
        fenced = re.search(r"```(?:python)?\s*([\s\S]*?)```", candidate)
        try:
            ast.parse(fenced.group(1) if fenced else candidate)
            return True, "valid_python"
        except SyntaxError:
            return False, "invalid_python"
    ok = bool(rendered.strip())
    return ok, ("ok" if ok else "empty_check")


def _score_with_verify_fn(
    verify_fn: Callable[..., Any],
    row: Mapping[str, Any],
    prompt_text: str,
    candidate: str,
    reference_answer: str,
) -> float:
    try:
        sig = inspect.signature(verify_fn)
    except (TypeError, ValueError):
        return float(verify_fn(row, candidate))
    pos = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(pos) >= 3:
        return float(verify_fn(prompt_text, candidate, reference_answer))
    if len(pos) == 2:
        if pos[0].name.lower() in ("completion", "candidate", "answer", "response", "prediction"):
            return float(verify_fn(candidate, reference_answer))
        return float(verify_fn(row, candidate))
    return float(verify_fn(candidate))


def _score_with_reward_spec(verifier_spec: str, row: Mapping[str, Any], candidate: str) -> float:
    from actuator.probes.reward import reward_functions

    funcs, weights = reward_functions(verifier_spec, [row])
    eff_w = weights if weights is not None else [1.0] * len(funcs)
    total_w = sum(eff_w) or 1.0
    kwargs = {k: [v] for k, v in row.items()}
    weighted = 0.0
    for fn, w in zip(funcs, eff_w, strict=True):
        scores = fn(completions=[candidate], **kwargs)
        if not scores:
            return math.nan
        val = float(scores[0])
        if not math.isfinite(val):
            return math.nan
        weighted += val * float(w)
    return weighted / total_w


def _check_rl_task_sanity(
    *,
    spec: ConceptDataSpec,
    row: Mapping[str, Any],
    prompt_text: str,
    reference_answer: str,
    verify_fn: Callable[..., Any] | None,
    known_wrong_answer: str | None = None,
) -> tuple[bool, dict[str, Any]]:
    wrong = (
        known_wrong_answer.strip()
        if isinstance(known_wrong_answer, str) and known_wrong_answer.strip()
        else _derive_known_wrong_answer(row, reference_answer)
    )
    try:
        if verify_fn is not None:
            ref_s = _score_with_verify_fn(
                verify_fn, row, prompt_text, reference_answer, reference_answer
            )
            emp_s = _score_with_verify_fn(verify_fn, row, prompt_text, "", reference_answer)
            wrg_s = _score_with_verify_fn(verify_fn, row, prompt_text, wrong, reference_answer)
        else:
            assert spec.verifier is not None
            ref_s = _score_with_reward_spec(spec.verifier, row, reference_answer)
            emp_s = _score_with_reward_spec(spec.verifier, row, "")
            wrg_s = _score_with_reward_spec(spec.verifier, row, wrong)
    except Exception as exc:
        return False, {"error": str(exc), "passed": False, "known_wrong_failed": False}

    ref_ok = math.isfinite(ref_s) and ref_s >= 1.0
    empty_ok = math.isfinite(emp_s) and emp_s <= 0.0
    wrong_ok = math.isfinite(wrg_s) and wrg_s <= 0.0
    passed = ref_ok and empty_ok and wrong_ok
    return passed, {
        "ref_score": ref_s,
        "empty_score": emp_s,
        "known_wrong_score": wrg_s,
        "known_wrong_failed": not wrong_ok,
        "passed": passed,
    }


def _eval_slot_columns(
    *,
    spec: ConceptDataSpec,
    columns: Sequence[ColumnSpec],
    slot: Mapping[str, Any],
    complete_fn: Callable[..., Any] | None,
    pii_redactions: dict[str, int],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, int], str | None, str | None, str | None]:
    variety = dict(slot.get("variety") or {})
    var_block = (
        "Target attributes:\n" + "\n".join(f"- {k}: {v}" for k, v in variety.items()) + "\n"
        if variety
        else ""
    )
    context: dict[str, Any] = {
        "concept": spec.concept,
        "method": spec.method,
        "split": slot["split"],
        "slot_id": slot["slot_id"],
        "seed": slot["seed"],
        "variety_block": var_block,
        **variety,
    }
    checks: dict[str, Any] = {}
    vs_candidates: dict[str, int] = {}
    prompt_col: str | None = None
    first_comp: str | None = None
    slot_rng = random.Random(int(slot.get("seed", 0)))

    for col in columns:
        rendered = col.template.format_map(_SafeFormatDict(context))
        col_prov = col.provider or spec.provider
        extra = {"column": col.name, "kind": col.kind, "slot": slot, "provider": col_prov}
        if col.kind in ("prompt", "completion"):
            req = (
                _wrap_verbalized_sampling(rendered, col.verbalized_k)
                if col.verbalized_sampling
                else rendered
            )
            try:
                raw_text = call_complete_text(
                    complete_fn,
                    provider_spec=col_prov,
                    prompt=req,
                    system_prompt=spec.system_prompt,
                    temperature=0.7,
                    max_tokens=1024,
                    mask_pii=spec.mask_pii,
                    pii_tally=pii_redactions,
                    required_capability="generation",
                    extra_kwargs=extra,
                ).strip()
            except ActuatorRefusal:
                raise
            except Exception as exc:
                return (
                    context,
                    checks,
                    vs_candidates,
                    prompt_col,
                    first_comp,
                    f"provider_error:{col.name}:{type(exc).__name__}",
                )
            if col.verbalized_sampling and raw_text:
                text, k_seen = _select_verbalized_candidate(raw_text, slot_rng)
                vs_candidates[col.name] = k_seen
            else:
                text = raw_text
            if not text:
                if col.required:
                    return (
                        context,
                        checks,
                        vs_candidates,
                        prompt_col,
                        first_comp,
                        f"empty_column:{col.name}",
                    )
                context[col.name] = ""
                continue
            bad_code, _ = check_reply_sanity(text)
            if bad_code is not None:
                return (
                    context,
                    checks,
                    vs_candidates,
                    prompt_col,
                    first_comp,
                    f"{bad_code}:{col.name}",
                )
            context[col.name] = text
            if col.kind == "prompt" and prompt_col is None:
                prompt_col = col.name
            elif col.kind == "completion" and first_comp is None:
                first_comp = col.name
        elif col.kind == "judge":
            j_prompt = f"{rendered}\n\nRubric:\n{col.rubric}" if col.rubric else rendered
            try:
                raw_v = call_complete_text(
                    complete_fn,
                    provider_spec=col_prov,
                    prompt=j_prompt,
                    system_prompt=None,
                    temperature=0.0,
                    max_tokens=1024,
                    mask_pii=spec.mask_pii,
                    pii_tally=pii_redactions,
                    required_capability="rubric_facts",
                    extra_kwargs=extra,
                )
            except ActuatorRefusal:
                raise
            except Exception as exc:
                return (
                    context,
                    checks,
                    vs_candidates,
                    prompt_col,
                    first_comp,
                    f"judge_error:{col.name}:{type(exc).__name__}",
                )
            ok, reason, _ = parse_verdict(raw_v)
            checks[col.name] = {"passed": ok, "reason": reason}
            context[col.name] = ok
            if not ok and col.required:
                return (
                    context,
                    checks,
                    vs_candidates,
                    prompt_col,
                    first_comp,
                    f"judge_rejected:{col.name}",
                )
        elif col.kind == "code_check":
            ok, detail = _run_code_check(col, rendered, context)
            checks[col.name] = {"passed": ok, "detail": detail}
            context[col.name] = ok
            if not ok and col.required:
                return (
                    context,
                    checks,
                    vs_candidates,
                    prompt_col,
                    first_comp,
                    f"code_check_failed:{col.name}:{detail}",
                )
    return context, checks, vs_candidates, prompt_col, first_comp, None


def _generate_one_slot(
    *,
    spec: ConceptDataSpec,
    columns: Sequence[ColumnSpec],
    slot: Mapping[str, Any],
    complete_fn: Callable[..., Any] | None,
    verify_fn: Callable[..., Any] | None,
    pii_redactions: dict[str, int],
) -> tuple[dict[str, Any] | None, str | None, bool | None]:
    context, checks, vs_candidates, prompt_col, first_comp, reject = _eval_slot_columns(
        spec=spec,
        columns=columns,
        slot=slot,
        complete_fn=complete_fn,
        pii_redactions=pii_redactions,
    )
    if reject is not None:
        return None, reject, None

    prompt_text = str(
        context.get("prompt") or (context.get(prompt_col) if prompt_col else "") or ""
    ).strip()
    if not prompt_text:
        return None, "missing_prompt", None

    provenance: dict[str, Any] = {
        "concept_name": spec.name,
        "method": spec.method,
        "split": slot["split"],
        "slot_id": slot["slot_id"],
        "seed": slot["seed"],
        "variety": dict(slot.get("variety") or {}),
        "provider": spec.provider,
        **({"checks": checks} if checks else {}),
        **({"verbalized_sampling_candidates": vs_candidates} if vs_candidates else {}),
        **({"mask_pii": True} if spec.mask_pii else {}),
    }
    user_turn = [{"role": "user", "content": prompt_text}]

    if spec.method == "dpo":
        chosen = str(context.get("chosen") or "").strip()
        rejected = str(context.get("rejected") or "").strip()
        if not chosen or not rejected:
            return None, "missing_preference_pair", None
        if chosen == rejected:
            return None, "identical_preference_pair", None
        return (
            {
                "prompt": user_turn,
                "chosen": [{"role": "assistant", "content": chosen}],
                "rejected": [{"role": "assistant", "content": rejected}],
                "provenance": provenance,
            },
            None,
            None,
        )

    if spec.method == "grpo":
        ref = str(
            context.get("answer")
            or context.get("solution")
            or context.get("reference")
            or (context.get(first_comp) if first_comp else "")
            or ""
        ).strip()
        if not ref:
            return None, "missing_reference_answer", None
        row: dict[str, Any] = {
            "prompt": user_turn,
            "answer": ref,
            "solution": ref,
            "provenance": provenance,
        }
        if spec.verifier is None and verify_fn is None:
            return row, None, None
        passed, info = _check_rl_task_sanity(
            spec=spec,
            row=row,
            prompt_text=prompt_text,
            reference_answer=ref,
            verify_fn=verify_fn,
            known_wrong_answer=_derive_known_wrong_answer(row, ref, context=context),
        )
        provenance["rl_sanity"] = info
        if not passed:
            return (
                None,
                (
                    "rl_sanity_known_wrong_failed"
                    if info.get("known_wrong_failed")
                    else "rl_sanity_failed"
                ),
                False,
            )
        return row, None, True

    comp = str(
        context.get("completion") or (context.get(first_comp) if first_comp else "") or ""
    ).strip()
    if not comp:
        return None, "missing_completion", None
    row = {
        "prompt": user_turn,
        "completion": [{"role": "assistant", "content": comp}],
        "provenance": provenance,
    }
    if spec.method == "kto":
        row["label"] = bool(context.get("label", True))
    return row, None, None


def _preflight_providers(
    spec: ConceptDataSpec, columns: Sequence[ColumnSpec], *, complete_fn: Callable[..., Any] | None
) -> None:
    if complete_fn is not None:
        return
    seen: set[tuple[str, str]] = set()
    for col in columns:
        if col.kind not in ("prompt", "completion", "judge"):
            continue
        prov = col.provider or spec.provider
        cap = "rubric_facts" if col.kind == "judge" else "generation"
        if (prov, cap) not in seen:
            seen.add((prov, cap))
            preflight_provider(prov, cap, context=f"concept dataset column {col.name!r}", emit=True)


def preview_concept_dataset(
    spec: ConceptDataSpec,
    *,
    preview_count: int = 5,
    complete_fn: Callable[..., Any] | None = None,
    verify_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Generate a small preview sample (default 5 rows) before building a full dataset."""
    if preview_count < 1:
        raise DataRefusal("preview_count must be at least 1.")
    plan = plan_concept_dataset(spec)
    columns = spec.columns or _default_columns_for_method(spec.method)
    _preflight_providers(spec, columns, complete_fn=complete_fn)
    chosen_slots = (list(plan["heldout_slots"]) + list(plan["train_slots"]))[:preview_count]

    rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    pii_redactions: dict[str, int] = {}
    rl_kept = rl_dropped = kw_rejected = 0

    for slot in chosen_slots:
        row, reason, rl_ok = _generate_one_slot(
            spec=spec,
            columns=columns,
            slot=slot,
            complete_fn=complete_fn,
            verify_fn=verify_fn,
            pii_redactions=pii_redactions,
        )
        if rl_ok is True:
            rl_kept += 1
        elif rl_ok is False:
            rl_dropped += 1
            if reason == "rl_sanity_known_wrong_failed":
                kw_rejected += 1
        if row is not None:
            rows.append(row)
        else:
            rejected_rows.append({"slot_id": slot["slot_id"], "reason": reason or "rejected"})

    return {
        "schema": CONCEPT_PREVIEW_SCHEMA,
        "name": spec.name,
        "concept": spec.concept,
        "method": spec.method,
        "provider": spec.provider,
        "provider_egress_notice": plan["provider_egress_notice"],
        "mask_pii": spec.mask_pii,
        "pii_redactions": pii_redactions,
        "requested_preview": preview_count,
        "generated": len(rows),
        "rejected": len(rejected_rows),
        "rl_sanity_kept": rl_kept,
        "rl_sanity_dropped": rl_dropped,
        "known_wrong_rejected": kw_rejected,
        "rows": rows,
        "rejected_rows": rejected_rows,
        "plan_counts": plan["counts"],
        "estimated_full_calls": plan["estimated_calls"],
    }


def _run_concept_split(
    *,
    slots: Sequence[Mapping[str, Any]],
    spec: ConceptDataSpec,
    columns: Sequence[ColumnSpec],
    complete_fn: Callable[..., Any] | None,
    verify_fn: Callable[..., Any] | None,
    blocked_norms: set[str],
    counters: dict[str, Any],
) -> tuple[list[dict[str, Any]], set[str]]:
    rows: list[dict[str, Any]] = []
    seen_norms: set[str] = set()
    reasons: dict[str, int] = counters["rejection_reasons"]

    def _drop(reason: str) -> None:
        counters["rejected_total"] += 1
        reasons[reason] = reasons.get(reason, 0) + 1

    for slot in slots:
        row, reason, rl_ok = _generate_one_slot(
            spec=spec,
            columns=columns,
            slot=slot,
            complete_fn=complete_fn,
            verify_fn=verify_fn,
            pii_redactions=counters["pii_redactions"],
        )
        if rl_ok is True:
            counters["rl_sanity_kept"] += 1
        elif rl_ok is False:
            counters["rl_sanity_dropped"] += 1
            if reason == "rl_sanity_known_wrong_failed":
                counters["known_wrong_rejected"] += 1
        if row is None:
            _drop(reason or "rejected")
            continue
        norm = normalize_prompt(extract_prompt_text(row))
        if norm in blocked_norms:
            counters["heldout_overlap_dropped"] += 1
            _drop("heldout_overlap")
            continue
        if norm in seen_norms:
            counters["duplicate_dropped"] += 1
            _drop("duplicate_prompt")
            continue
        seen_norms.add(norm)
        rows.append(row)
    return rows, seen_norms


def build_concept_dataset(
    spec: ConceptDataSpec,
    out_dir: str | Path,
    *,
    complete_fn: Callable[..., Any] | None = None,
    verify_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Build ``heldout.jsonl`` FIRST, then disjoint ``train.jsonl``, ``plan.json``, and ``manifest.json``."""
    out_path = Path(out_dir)
    train_file = out_path / "train.jsonl"
    heldout_file = out_path / "heldout.jsonl"
    plan_file = out_path / "plan.json"
    manifest_file = out_path / "manifest.json"
    refuse_existing_paths(
        (
            train_file,
            heldout_file,
            train_file.with_name("train.jsonl.partial"),
            heldout_file.with_name("heldout.jsonl.partial"),
        ),
        f"{out_path}: already holds built dataset files; choose a new --out directory.",
    )

    plan = plan_concept_dataset(spec)
    columns = spec.columns or _default_columns_for_method(spec.method)
    _preflight_providers(spec, columns, complete_fn=complete_fn)
    if spec.method == "grpo" and spec.verifier is not None and verify_fn is None:
        from actuator.probes.reward import spec_problem

        problem = spec_problem(spec.verifier)
        if problem:
            raise DataRefusal(problem)

    assert {int(s["seed"]) for s in plan["heldout_slots"]}.isdisjoint(
        {int(s["seed"]) for s in plan["train_slots"]}
    )
    out_path.mkdir(parents=True, exist_ok=True)

    counters: dict[str, Any] = {
        "pii_redactions": {},
        "rejection_reasons": {},
        "heldout_overlap_dropped": 0,
        "duplicate_dropped": 0,
        "rl_sanity_kept": 0,
        "rl_sanity_dropped": 0,
        "known_wrong_rejected": 0,
        "rejected_total": 0,
    }
    heldout_rows, heldout_norms = _run_concept_split(
        slots=plan["heldout_slots"],
        spec=spec,
        columns=columns,
        complete_fn=complete_fn,
        verify_fn=verify_fn,
        blocked_norms=set(),
        counters=counters,
    )
    train_rows, train_norms = _run_concept_split(
        slots=plan["train_slots"],
        spec=spec,
        columns=columns,
        complete_fn=complete_fn,
        verify_fn=verify_fn,
        blocked_norms=heldout_norms,
        counters=counters,
    )

    base_manifest: dict[str, Any] = {
        "schema": CONCEPT_MANIFEST_SCHEMA,
        "name": spec.name,
        "concept": spec.concept,
        "method": spec.method,
        "provider": spec.provider,
        "seed": spec.seed,
        "mask_pii": spec.mask_pii,
        "verifier": spec.verifier,
        "heldout_built_first": True,
        "disjoint_seeds_verified": True,
        "heldout_rows": len(heldout_rows),
        "train_rows": len(train_rows),
        "requested": {"heldout": spec.heldout_count, "train": spec.count},
        **counters,
        "created": datetime.now(UTC).isoformat(),
    }
    empty_train = len(train_rows) == 0
    empty_heldout = spec.heldout_count > 0 and len(heldout_rows) == 0
    if empty_train or empty_heldout:
        write_json_safe(manifest_file, {"status": "empty", **base_manifest})
        which = "train" if empty_train else "held-out"
        raise DataRefusal(
            f"Concept dataset build produced 0 usable {which} rows "
            f"(train={len(train_rows)}, heldout={len(heldout_rows)}, "
            f"rejection_reasons={counters['rejection_reasons']}). No train.jsonl or heldout.jsonl was written."
        )

    assert heldout_norms.isdisjoint(train_norms), "held-out prompt leaked into train split"
    write_jsonl_safe(heldout_file, heldout_rows)
    write_jsonl_safe(train_file, train_rows)
    write_json_safe(plan_file, plan)

    manifest = {
        "status": "complete",
        "provider_egress_notice": plan["provider_egress_notice"],
        **base_manifest,
        "files": {
            "heldout": str(heldout_file),
            "train": str(train_file),
            "plan": str(plan_file),
            "manifest": str(manifest_file),
        },
        "sha256": {
            "heldout.jsonl": sha256_file(heldout_file),
            "train.jsonl": sha256_file(train_file),
            "plan.json": sha256_file(plan_file),
        },
    }
    write_json_safe(manifest_file, manifest)
    return manifest


# ---------------------------------------------------------------------------
# CLI registration hook for ``actuator data {plan|preview|build|distill-prompt}``
# ---------------------------------------------------------------------------


def _run_plan(args: argparse.Namespace) -> int:
    from actuator.recipes.data import load_concept_spec

    plan = plan_concept_dataset(load_concept_spec(args.spec), out_path=args.out)
    if getattr(args, "as_json", False):
        print(json.dumps(plan, indent=2, sort_keys=True))
    else:
        c = plan["counts"]
        print(
            (
                f"plan {plan['name']} ({plan['method']}): {c['heldout']} held-out (built "
                f"first) + {c['train']} train = {c['total']} rows (~{plan['estimated_calls']} "
                f"calls via {plan['provider']})"
            )
        )
        if plan.get("provider_egress_notice"):
            print(f"  {plan['provider_egress_notice']}")
        if plan.get("plan_file"):
            print(f"  wrote {plan['plan_file']}")
    return 0


def _run_preview(args: argparse.Namespace) -> int:
    from actuator.recipes.data import load_concept_spec

    result = preview_concept_dataset(load_concept_spec(args.spec), preview_count=args.count)
    if getattr(args, "as_json", False):
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(
            (
                f"preview {result['name']} ({result['method']}): {result['generated']}/"
                f"{result['requested_preview']} rows generated (rejected: {result['rejected']}"
                ")"
            )
        )
        for idx, row in enumerate(result["rows"], start=1):
            print(f"  [{idx}] {extract_prompt_text(row).replace(chr(10), ' ')[:120]}")
    return 0


def _run_build(args: argparse.Namespace) -> int:
    from actuator.recipes.data import load_concept_spec

    manifest = build_concept_dataset(load_concept_spec(args.spec), args.out)
    if getattr(args, "as_json", False):
        print(json.dumps(manifest, indent=2, sort_keys=True))
    else:
        rl_note = (
            f", rl_sanity={manifest['rl_sanity_kept']} kept/{manifest['rl_sanity_dropped']} dropped"
            if manifest["rl_sanity_kept"] or manifest["rl_sanity_dropped"]
            else ""
        )
        print(
            (
                f"built {manifest['name']} ({manifest['method']}): {manifest['heldout_rows']} "
                f"held-out + {manifest['train_rows']} train rows (rejected: "
                f"{manifest['rejected_total']}{rl_note}): {args.out}"
            )
        )
    return 0


def _format_validation_error(exc: Exception, *, label: str) -> DataRefusal:
    errors_fn = getattr(exc, "errors", None)
    if callable(errors_fn):
        parts = [
            (
                f"{'.'.join(str(x) for x in it.get('loc', ())) or '<root>'}: "
                f"{it.get('msg') or 'invalid value'}"
            )
            for it in errors_fn()
        ]
        detail = "; ".join(parts) if parts else str(exc)
    else:
        detail = str(exc)
    return DataRefusal(f"{label}: {detail}")


def _run_distill_prompt(args: argparse.Namespace) -> int:
    from pydantic import ValidationError

    from actuator.data.distill_prompt import (
        bake_system_prompt_into_chat_template,
        distill_system_prompt,
        validate_bake_target,
    )
    from actuator.recipes.data import PromptDistillSpec

    bake_template = getattr(args, "bake_template", None)
    residual_prompt = getattr(args, "residual_prompt", None)
    if bake_template and not args.out:
        _, resolved_res = validate_bake_target(bake_template, residual_prompt or args.system_prompt)
        baked = bake_system_prompt_into_chat_template(
            bake_template, resolved_res, resolve_file=False
        )
        if getattr(args, "as_json", False):
            print(json.dumps(baked, indent=2, sort_keys=True))
        else:
            print(
                (
                    f"baked residual system prompt into {baked['tokenizer_config_path']} "
                    f"(verified={baked['verified']}, jinja2_roundtrip="
                    f"{baked['jinja2_roundtrip']})"
                )
            )
            if baked.get("backup_path"):
                print(f"  backup: {baked['backup_path']}")
        return 0

    missing = [
        f
        for f, v in (
            ("--system-prompt", args.system_prompt),
            ("--prompts", args.prompts),
            ("--teacher", args.teacher),
            ("--out", args.out),
        )
        if not v
    ]
    if missing:
        raise DataRefusal(
            f"`actuator data distill-prompt` requires {', '.join(missing)} "
            "(or pass --bake-template MODEL_DIR --residual-prompt TEXT|@FILE for standalone baking)."
        )
    resolved_residual = (
        validate_bake_target(bake_template, residual_prompt)[1] if bake_template else None
    )
    try:
        spec = PromptDistillSpec(
            name=args.name or Path(args.out).name or "prompt-distill",
            system_prompt=args.system_prompt,
            prompts_file=args.prompts,
            teacher=args.teacher,
            student_model=args.student_model,
            max_samples=args.max_samples,
            judge=args.judge,
            rubric=args.rubric,
            seed=args.seed,
            mask_pii=bool(args.mask_pii),
        )
    except ValidationError as exc:
        raise _format_validation_error(exc, label="invalid distill-prompt options") from None
    manifest = distill_system_prompt(spec, args.out)
    if bake_template and resolved_residual is not None:
        manifest["chat_template_bake"] = bake_system_prompt_into_chat_template(
            bake_template, resolved_residual, resolve_file=False
        )
    if getattr(args, "as_json", False):
        print(json.dumps(manifest, indent=2, sort_keys=True))
    else:
        print(
            (
                f"distilled system prompt into {manifest['accepted']} training rows "
                f"(rejected: {manifest['rejected']}, held-out: {manifest['heldout_count']}, "
                f"system prompt stripped): {args.out}"
            )
        )
        print(
            (
                f"  train:  {manifest['files']['train_no_sysprompt']}\n  recipe: "
                f"{manifest['files']['distill_recipe']}\n  eval:   "
                f"{manifest['files']['eval_plan']}"
            )
        )
        if "chat_template_bake" in manifest:
            b = manifest["chat_template_bake"]
            print(f"  baked:  {b['tokenizer_config_path']} (verified={b['verified']})")
    return 0


_COMMAND_HANDLERS: dict[str, Callable[[argparse.Namespace], int]] = {
    "plan": _run_plan,
    "preview": _run_preview,
    "build": _run_build,
    "distill-prompt": _run_distill_prompt,
}


def run_concept_or_distill_command(args: argparse.Namespace) -> int | None:
    """Dispatch ``plan``, ``preview``, ``build``, or ``distill-prompt``; return ``None`` if other."""
    handler = _COMMAND_HANDLERS.get(getattr(args, "data_command", ""))
    if handler is None:
        return None
    from pydantic import ValidationError

    try:
        return handler(args)
    except ValidationError as exc:
        raise _format_validation_error(
            exc, label=f"invalid {getattr(args, 'data_command', 'data')} specification"
        ) from None


def register_concept_and_distill_commands(subparsers: Any) -> None:
    """Register ``plan``, ``preview``, ``build``, and ``distill-prompt`` on ``actuator data``."""
    plan_p = subparsers.add_parser(
        "plan",
        help="build a deterministic concept-to-dataset execution plan without spending tokens",
    )
    plan_p.add_argument("spec", metavar="SPEC", help="YAML concept dataset specification")
    plan_p.add_argument(
        "--out",
        default=None,
        metavar="FILE",
        help="optional output path for the editable plan.json",
    )
    plan_p.add_argument(
        "--json", dest="as_json", action="store_true", help="print the full plan as JSON"
    )
    plan_p.set_defaults(_handler=_run_plan)

    prev_p = subparsers.add_parser(
        "preview", help="generate a small preview sample from a concept dataset specification"
    )
    prev_p.add_argument("spec", metavar="SPEC", help="YAML concept dataset specification")
    prev_p.add_argument(
        "--count",
        type=int,
        default=5,
        metavar="N",
        help="number of preview rows to generate (default 5)",
    )
    prev_p.add_argument(
        "--json", dest="as_json", action="store_true", help="print preview rows and counts as JSON"
    )
    prev_p.set_defaults(_handler=_run_preview)

    build_p = subparsers.add_parser(
        "build", help="build a concept dataset (held-out first, disjoint train, SHA-256 manifest)"
    )
    build_p.add_argument("spec", metavar="SPEC", help="YAML concept dataset specification")
    build_p.add_argument(
        "--out",
        required=True,
        metavar="DIR",
        help="output directory for heldout.jsonl, train.jsonl, plan.json, and manifest.json",
    )
    build_p.add_argument(
        "--json", dest="as_json", action="store_true", help="print the build manifest as JSON"
    )
    build_p.set_defaults(_handler=_run_build)

    dp = subparsers.add_parser(
        "distill-prompt",
        help="distill a system prompt into weight-trainable [user, assistant] rows and a recipe",
    )
    for flag, kw in (
        (
            "--system-prompt",
            {
                "default": None,
                "metavar": "TEXT_OR_FILE",
                "help": (
                    "system prompt text or @FILE whose behavior will be baked into model weights"
                ),
            },
        ),
        (
            "--prompts",
            {
                "default": None,
                "metavar": "FILE",
                "help": "prompt file (JSONL, JSON, CSV, or plain text)",
            },
        ),
        (
            "--teacher",
            dict(
                default=None,
                metavar="SPEC",
                help=(
                    "teacher provider (ollama/<model>, vllm/<model>, cli:claude, "
                    "openai/<model>, etc.)"
                ),
            ),
        ),
        (
            "--out",
            {
                "default": None,
                "metavar": "DIR",
                "help": (
                    "output directory for train_no_sysprompt.jsonl, heldout_prompts.jsonl, "
                    "recipe, and eval plan"
                ),
            },
        ),
        (
            "--bake-template",
            {
                "default": None,
                "metavar": "MODEL_DIR",
                "help": (
                    "exported HF/MLX model directory whose tokenizer_config.json "
                    "chat_template receives a verified default --residual-prompt"
                ),
            },
        ),
        (
            "--residual-prompt",
            {
                "default": None,
                "metavar": "TEXT_OR_FILE",
                "help": (
                    "short residual system prompt (TEXT or @FILE) baked into chat_template "
                    "with --bake-template"
                ),
            },
        ),
        (
            "--student",
            {
                "dest": "student_model",
                "default": "Qwen/Qwen3-4B",
                "metavar": "MODEL",
                "help": "student base model for distill_recipe.yaml (default Qwen/Qwen3-4B)",
            },
        ),
        (
            "--name",
            {
                "default": None,
                "metavar": "NAME",
                "help": "run/dataset name (defaults to the --out directory name)",
            },
        ),
        (
            "--max-samples",
            {
                "type": int,
                "default": None,
                "metavar": "N",
                "help": "optional cap on total prompts used before splitting held-out and train",
            },
        ),
        ("--seed", {"type": int, "default": 42, "help": "deterministic split seed (default 42)"}),
        (
            "--judge",
            dict(
                default=None,
                metavar="SPEC",
                help="optional judge provider to filter teacher replies",
            ),
        ),
        (
            "--rubric",
            {
                "default": None,
                "metavar": "TEXT_OR_FILE",
                "help": "optional rubric text or @FILE for judge filtering",
            },
        ),
        (
            "--mask-pii",
            {
                "action": "store_true",
                "default": False,
                "help": (
                    "redact detected secrets and PII before sending prompts to remote APIs or CLIs"
                ),
            },
        ),
        (
            "--json",
            {
                "dest": "as_json",
                "action": "store_true",
                "help": "print the distillation manifest as JSON",
            },
        ),
    ):
        dp.add_argument(flag, **kw)
    dp.set_defaults(_handler=_run_distill_prompt)
