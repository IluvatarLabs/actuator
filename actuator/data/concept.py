"""Concept-to-dataset planning, preview, and build engine + CLI registration.

Implements a three-stage declarative synthetic data workflow using Actuator's
unified provider layer (:mod:`actuator.eval.providers`) so local Ollama/vLLM
servers, local user-subscription CLIs (``cli:claude``, ``cli:codex``,
``cli:agy``), and opted-in HTTP API keys all work identically with optional PII
masking:

1. :func:`plan_concept_dataset` — deterministically samples variety-axis
   combinations and disjoint held-out/train seeds without spending any tokens.
2. :func:`preview_concept_dataset` — generates a small preview sample (default 5
   rows) so a user or coding agent can inspect row quality before spending on a
   full build.
3. :func:`build_concept_dataset` — builds the held-out split FIRST with disjoint
   variety seeds and normalized prompt deduplication (zero held-out leakage into
   ``train.jsonl``), applies an RL task sanity filter for GRPO tasks (keeps a
   task only when the reference answer scores ``>= 1.0`` and an empty answer
   scores ``<= 0.0``), and writes ``heldout.jsonl``, ``train.jsonl``,
   ``plan.json``, and SHA-256 ``manifest.json`` atomically via ``.partial``
   staging files.

Zero top-level PyTorch imports.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import itertools
import json
import math
import random
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from actuator.data.rows import DataRefusal
from actuator.errors import ActuatorRefusal
from actuator.recipes.data import (
    ColumnSpec,
    ConceptDataSpec,
    PromptDistillSpec,
    VarietyAxis,
    load_concept_spec,
)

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

_WHITESPACE_RE = re.compile(r"\s+")
_MAX_EXACT_CARTESIAN = 50_000
_VERBALIZED_CANDIDATE_RE = re.compile(
    r"<candidate(?:\s+prob=['\"]?([0-9.]+)['\"]?)?[^>]*>(.*?)</candidate>",
    re.IGNORECASE | re.DOTALL,
)


def _wrap_verbalized_sampling(prompt: str, k: int) -> str:
    """Wrap a generation prompt for Verbalized Sampling (arXiv:2510.01171)."""
    return (
        f"{prompt}\n\n"
        f"Generate {k} genuinely distinct, high-quality candidates spanning different valid "
        f"approaches. Assign each candidate a probability summing to 1.0 and wrap each one as:\n"
        f'<candidate prob="0.25">...</candidate>'
    )


def _select_verbalized_candidate(raw_text: str, rng: random.Random) -> tuple[str, int]:
    """Parse ``<candidate prob="...">...</candidate>`` blocks and sample by probability."""
    matches = _VERBALIZED_CANDIDATE_RE.findall(raw_text or "")
    candidates: list[tuple[float, str]] = []
    for raw_prob, body in matches:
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
    weights = [w for w, _ in candidates]
    chosen = rng.choices([text for _, text in candidates], weights=weights, k=1)[0]
    return chosen, len(candidates)


def _derive_known_wrong_answer(
    row: Mapping[str, Any],
    reference_answer: str,
    context: Mapping[str, Any] | None = None,
) -> str:
    """Resolve an explicit ``known_wrong`` answer or derive a guaranteed-distinct wrong answer."""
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


def _normalize_prompt(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text.strip().lower()).rstrip("?.!,:;")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_text_atomic(target: Path, content: str) -> None:
    staged = target.with_name(target.name + ".partial")
    try:
        staged.write_text(content, encoding="utf-8")
        staged.replace(target)
    except Exception:
        if staged.exists():
            staged.unlink(missing_ok=True)
        raise


def _write_jsonl_atomic(target: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    payload = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows)
    _write_text_atomic(target, payload)


def _default_columns_for_method(method: str) -> tuple[ColumnSpec, ...]:
    """Synthesize default prompt/completion columns when ``spec.columns`` is empty."""
    if method == "dpo":
        return (
            ColumnSpec(
                name="prompt",
                kind="prompt",
                template=(
                    "Write one realistic, self-contained user request for the following concept.\n"
                    "Concept: {concept}\n"
                    "{variety_block}"
                    "Return only the user prompt text, without preamble."
                ),
            ),
            ColumnSpec(
                name="chosen",
                kind="completion",
                template=(
                    "Write an accurate, clear, helpful assistant response to the user request.\n"
                    "Concept: {concept}\n"
                    "{variety_block}"
                    "User request:\n{prompt}"
                ),
            ),
            ColumnSpec(
                name="rejected",
                kind="completion",
                template=(
                    "Write a plausible but flawed, overly vague, or suboptimal assistant response "
                    "to the user request (for preference contrast).\n"
                    "Concept: {concept}\n"
                    "{variety_block}"
                    "User request:\n{prompt}"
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
                    "reinforcement learning.\n"
                    "Concept: {concept}\n"
                    "{variety_block}"
                    "Return only the task prompt."
                ),
            ),
            ColumnSpec(
                name="answer",
                kind="completion",
                template=(
                    "Provide the exact, verified reference answer for the following task.\n"
                    "Concept: {concept}\n"
                    "Task:\n{prompt}\n"
                    "Return only the concise reference answer."
                ),
            ),
        )
    # sft and kto both generate (prompt, completion)
    return (
        ColumnSpec(
            name="prompt",
            kind="prompt",
            template=(
                "Write one realistic, self-contained user request for the following concept.\n"
                "Concept: {concept}\n"
                "{variety_block}"
                "Return only the user prompt text, without preamble."
            ),
        ),
        ColumnSpec(
            name="completion",
            kind="completion",
            template=(
                "Write an accurate, clear, well-structured assistant response to the user request.\n"
                "Concept: {concept}\n"
                "{variety_block}"
                "User request:\n{prompt}"
            ),
        ),
    )


def _cartesian_size(axes: Sequence[VarietyAxis]) -> int:
    if not axes:
        return 0
    total = 1
    for axis in axes:
        total *= len(axis.values)
        if total > _MAX_EXACT_CARTESIAN:
            return total
    return total


def _sample_variety_slots(
    axes: Sequence[VarietyAxis],
    *,
    heldout_count: int,
    train_count: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically build held-out slots first and train slots second with disjoint seeds."""
    total = heldout_count + train_count
    rng = random.Random(seed)

    # Disjoint integer seeds for every slot across splits.
    seed_base = (seed & 0x7FFFFFFF) * 10_000 + 1
    heldout_seeds = [seed_base + idx for idx in range(heldout_count)]
    train_seeds = [seed_base + heldout_count + 1_000_000 + idx for idx in range(train_count)]

    if not axes:
        heldout_combos: list[dict[str, str]] = [{} for _ in range(heldout_count)]
        train_combos: list[dict[str, str]] = [{} for _ in range(train_count)]
    else:
        has_weights = any(axis.weights is not None for axis in axes)
        space = _cartesian_size(axes)
        if not has_weights and space >= total and space <= _MAX_EXACT_CARTESIAN:
            # Sample strictly disjoint combinations without replacement; held-out claims first.
            all_combos = [
                {axis.name: val for axis, val in zip(axes, combo, strict=True)}
                for combo in itertools.product(*(axis.values for axis in axes))
            ]
            rng.shuffle(all_combos)
            heldout_combos = all_combos[:heldout_count]
            train_combos = all_combos[heldout_count : heldout_count + train_count]
        else:
            def _draw_one() -> dict[str, str]:
                picked: dict[str, str] = {}
                for axis in axes:
                    if axis.weights is not None:
                        picked[axis.name] = rng.choices(axis.values, weights=axis.weights, k=1)[0]
                    else:
                        picked[axis.name] = rng.choice(axis.values)
                return picked

            heldout_combos = [_draw_one() for _ in range(heldout_count)]
            train_combos = [_draw_one() for _ in range(train_count)]

    heldout_slots = [
        {
            "slot_id": f"heldout-{idx:04d}",
            "split": "heldout",
            "index": idx,
            "seed": heldout_seeds[idx],
            "variety": heldout_combos[idx],
        }
        for idx in range(heldout_count)
    ]
    train_slots = [
        {
            "slot_id": f"train-{idx:04d}",
            "split": "train",
            "index": idx,
            "seed": train_seeds[idx],
            "variety": train_combos[idx],
        }
        for idx in range(train_count)
    ]
    return heldout_slots, train_slots


def plan_concept_dataset(
    spec: ConceptDataSpec,
    *,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Deterministically build an editable concept-dataset plan without spending any tokens."""
    from actuator.eval.providers import (
        parse_provider_spec,
        provider_egress_notice,
        require_capability,
    )

    parsed = parse_provider_spec(spec.provider)
    require_capability(spec.provider, "generation", context="concept dataset generation")
    notice = provider_egress_notice(parsed)

    columns = spec.columns or _default_columns_for_method(spec.method)
    calls_per_row = sum(1 for col in columns if col.kind in ("prompt", "completion", "judge"))

    heldout_slots, train_slots = _sample_variety_slots(
        spec.axes,
        heldout_count=spec.heldout_count,
        train_count=spec.count,
        seed=spec.seed,
    )
    total_rows = spec.heldout_count + spec.count

    plan: dict[str, Any] = {
        "schema": CONCEPT_PLAN_SCHEMA,
        "name": spec.name,
        "concept": spec.concept,
        "method": spec.method,
        "provider": spec.provider,
        "provider_info": parsed.as_dict(),
        "provider_egress_notice": notice,
        "mask_pii": spec.mask_pii,
        "seed": spec.seed,
        "system_prompt": spec.system_prompt,
        "verifier": spec.verifier,
        "heldout_first": True,
        "counts": {
            "heldout": spec.heldout_count,
            "train": spec.count,
            "total": total_rows,
        },
        "calls_per_row": calls_per_row,
        "estimated_calls": total_rows * calls_per_row,
        "estimated_preview_calls": min(5, total_rows) * calls_per_row,
        "axes": [axis.model_dump(mode="json") for axis in spec.axes],
        "columns": [col.model_dump(mode="json") for col in columns],
        "heldout_slots": heldout_slots,
        "train_slots": train_slots,
    }

    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        _write_text_atomic(target, json.dumps(plan, indent=2, sort_keys=True) + "\n")
        plan["plan_file"] = str(target)

    return plan


def _invoke_complete(
    complete_fn: Callable[..., Any] | None,
    *,
    provider_spec: str,
    prompt: str,
    system_prompt: str | None,
    mask_pii: bool,
    pii_redactions: dict[str, int],
    column_name: str,
    column_kind: str,
    slot: Mapping[str, Any],
) -> str:
    """Invoke either a custom ``complete_fn`` or ``actuator.eval.providers.complete_text``."""
    from actuator.eval.providers import (
        complete_text,
        mask_pii_and_secrets,
    )

    final_prompt = prompt
    final_system = system_prompt
    if mask_pii:
        final_prompt, p_counts = mask_pii_and_secrets(final_prompt)
        for cat, cnt in p_counts.items():
            pii_redactions[cat] = pii_redactions.get(cat, 0) + cnt
        if final_system:
            final_system, s_counts = mask_pii_and_secrets(final_system)
            for cat, cnt in s_counts.items():
                pii_redactions[cat] = pii_redactions.get(cat, 0) + cnt

    if complete_fn is None:
        capability = "rubric_facts" if column_kind == "judge" else "generation"
        return complete_text(
            provider_spec,
            final_prompt,
            system_prompt=final_system,
            temperature=0.0 if column_kind == "judge" else 0.7,
            max_tokens=1024,
            mask_pii=False,  # already masked above when mask_pii is True
            emit_notice=False,
            required_capability=capability,
        )

    try:
        sig = inspect.signature(complete_fn)
    except (TypeError, ValueError):
        return str(complete_fn(final_prompt, final_system))

    params = list(sig.parameters.values())
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    pos_params = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    kw_names = {p.name for p in params}

    kwargs: dict[str, Any] = {}
    if has_varkw or "column" in kw_names:
        kwargs["column"] = column_name
    if has_varkw or "kind" in kw_names:
        kwargs["kind"] = column_kind
    if has_varkw or "slot" in kw_names:
        kwargs["slot"] = slot
    if has_varkw or "provider" in kw_names:
        kwargs["provider"] = provider_spec

    if "system_prompt" in kw_names and not any(p.name == "system_prompt" for p in pos_params):
        kwargs["system_prompt"] = final_system
        return str(complete_fn(final_prompt, **kwargs))
    if has_varargs or len(pos_params) >= 2:
        return str(complete_fn(final_prompt, final_system, **kwargs))
    if has_varkw:
        kwargs["system_prompt"] = final_system
        return str(complete_fn(final_prompt, **kwargs))
    return str(complete_fn(final_prompt, **kwargs))


def _parse_judge_verdict(raw: str) -> tuple[bool, str | None]:
    text = str(raw).strip()
    if not text:
        return False, "judge_empty"
    from actuator.eval.behavioral import parse_fact_rubric_response

    parsed = parse_fact_rubric_response(text)
    if parsed is not None:
        return bool(parsed["passed"]), (
            None if parsed["passed"] else str(parsed.get("reason") or "judge_rejected")
        )
    try:
        obj = json.loads(text)
        if isinstance(obj, Mapping):
            if "passed" in obj:
                ok = bool(obj["passed"])
                return ok, (None if ok else str(obj.get("reason") or "judge_rejected"))
            if "score" in obj:
                ok = float(obj["score"]) >= 0.5
                return ok, (None if ok else "judge_score_low")
    except (ValueError, TypeError):
        pass
    upper = text.upper()
    if upper.startswith(("PASS", "YES", "TRUE", "ACCEPT")):
        return True, None
    if upper.startswith(("FAIL", "NO", "FALSE", "REJECT")):
        return False, "judge_rejected"
    return False, "judge_unparseable"


def _run_code_check(col: ColumnSpec, rendered: str, context: Mapping[str, Any]) -> tuple[bool, str]:
    """Run a deterministic stdlib check column without arbitrary code execution."""
    directive = col.template.strip()
    lower = directive.lower()
    target_text = rendered.strip()

    if lower.startswith("regex:"):
        pattern = directive[6:].strip()
        candidate = str(
            context.get("completion")
            or context.get("answer")
            or context.get("chosen")
            or target_text
        )
        try:
            ok = bool(re.search(pattern, candidate))
        except re.error as exc:
            raise DataRefusal(
                f"column {col.name!r}: invalid regex pattern {pattern!r}: {exc}"
            ) from None
        return ok, ("ok" if ok else "regex_mismatch")

    if lower.startswith("json"):
        candidate = str(
            context.get("completion")
            or context.get("answer")
            or context.get("chosen")
            or target_text
        )
        try:
            json.loads(candidate)
            return True, "valid_json"
        except ValueError:
            return False, "invalid_json"

    if lower.startswith(("python", "ast")):
        candidate = str(
            context.get("completion")
            or context.get("answer")
            or context.get("chosen")
            or target_text
        )
        # Strip optional markdown code fences before parsing Python syntax.
        fenced = re.search(r"```(?:python)?\s*([\s\S]*?)```", candidate)
        code = fenced.group(1) if fenced else candidate
        try:
            ast.parse(code)
            return True, "valid_python"
        except SyntaxError:
            return False, "invalid_python"

    ok = bool(target_text)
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
    params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(params) >= 3:
        return float(verify_fn(prompt_text, candidate, reference_answer))
    if len(params) == 2:
        first = params[0].name.lower()
        if first in ("completion", "candidate", "answer", "response", "prediction"):
            return float(verify_fn(candidate, reference_answer))
        return float(verify_fn(row, candidate))
    return float(verify_fn(candidate))


def _score_with_reward_spec(
    verifier_spec: str,
    row: Mapping[str, Any],
    candidate: str,
) -> float:
    from actuator.probes.reward import reward_functions

    funcs, weights = reward_functions(verifier_spec, [row])
    effective_weights = weights if weights is not None else [1.0] * len(funcs)
    total_w = sum(effective_weights) or 1.0
    kwargs = {k: [v] for k, v in row.items()}
    weighted = 0.0
    for fn, w in zip(funcs, effective_weights, strict=True):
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
    """HF 3-check RL task verifier sanity gate:
    1. ``ref_score >= 1.0`` (reference passes)
    2. ``empty_score <= 0.0`` (empty answer scores <= 0)
    3. ``known_wrong_score <= 0.0`` (known-wrong answer scores <= 0; catches false-positive verifiers)
    """
    wrong_answer = (
        known_wrong_answer.strip()
        if isinstance(known_wrong_answer, str) and known_wrong_answer.strip()
        else _derive_known_wrong_answer(row, reference_answer)
    )
    try:
        if verify_fn is not None:
            ref_score = _score_with_verify_fn(
                verify_fn, row, prompt_text, reference_answer, reference_answer
            )
            empty_score = _score_with_verify_fn(verify_fn, row, prompt_text, "", reference_answer)
            known_wrong_score = _score_with_verify_fn(
                verify_fn, row, prompt_text, wrong_answer, reference_answer
            )
        else:
            assert spec.verifier is not None
            ref_score = _score_with_reward_spec(spec.verifier, row, reference_answer)
            empty_score = _score_with_reward_spec(spec.verifier, row, "")
            known_wrong_score = _score_with_reward_spec(spec.verifier, row, wrong_answer)
    except Exception as exc:  # noqa: BLE001
        return False, {"error": str(exc), "passed": False, "known_wrong_failed": False}

    ref_ok = math.isfinite(ref_score) and ref_score >= 1.0
    empty_ok = math.isfinite(empty_score) and empty_score <= 0.0
    known_wrong_ok = math.isfinite(known_wrong_score) and known_wrong_score <= 0.0
    passed = ref_ok and empty_ok and known_wrong_ok
    return passed, {
        "ref_score": ref_score,
        "empty_score": empty_score,
        "known_wrong_score": known_wrong_score,
        "known_wrong_failed": not known_wrong_ok,
        "passed": passed,
    }


def _format_variety_block(variety: Mapping[str, str]) -> str:
    if not variety:
        return ""
    lines = [f"- {k}: {v}" for k, v in variety.items()]
    return "Target attributes:\n" + "\n".join(lines) + "\n"


def _generate_one_slot(
    *,
    spec: ConceptDataSpec,
    columns: Sequence[ColumnSpec],
    slot: Mapping[str, Any],
    complete_fn: Callable[..., Any] | None,
    verify_fn: Callable[..., Any] | None,
    pii_redactions: dict[str, int],
) -> tuple[dict[str, Any] | None, str | None, bool | None]:
    """Generate and validate one row for ``slot``.

    Returns ``(row_or_none, rejection_reason_or_none, rl_sanity_passed_or_none)``.
    """
    from actuator.eval.sanity import detect_garbage, detect_repetition_loop

    variety = dict(slot.get("variety") or {})
    context: dict[str, Any] = {
        "concept": spec.concept,
        "method": spec.method,
        "split": slot["split"],
        "slot_id": slot["slot_id"],
        "seed": slot["seed"],
        "variety_block": _format_variety_block(variety),
        **variety,
    }
    checks: dict[str, Any] = {}
    vs_candidates: dict[str, int] = {}
    prompt_col_name: str | None = None
    first_completion_name: str | None = None
    slot_rng = random.Random(int(slot.get("seed", 0)))

    for col in columns:
        rendered = col.template.format_map(_SafeFormatDict(context))
        col_provider = col.provider or spec.provider

        if col.kind in ("prompt", "completion"):
            request_prompt = (
                _wrap_verbalized_sampling(rendered, col.verbalized_k)
                if col.verbalized_sampling
                else rendered
            )
            try:
                raw_text = _invoke_complete(
                    complete_fn,
                    provider_spec=col_provider,
                    prompt=request_prompt,
                    system_prompt=spec.system_prompt,
                    mask_pii=spec.mask_pii,
                    pii_redactions=pii_redactions,
                    column_name=col.name,
                    column_kind=col.kind,
                    slot=slot,
                ).strip()
            except ActuatorRefusal:
                raise
            except Exception as exc:  # noqa: BLE001
                return None, f"provider_error:{col.name}:{type(exc).__name__}", None

            if col.verbalized_sampling and raw_text:
                text, k_seen = _select_verbalized_candidate(raw_text, slot_rng)
                vs_candidates[col.name] = k_seen
            else:
                text = raw_text

            if not text:
                if col.required:
                    return None, f"empty_column:{col.name}", None
                context[col.name] = ""
                continue

            is_loop, _ = detect_repetition_loop(text)
            if is_loop:
                return None, f"repetition_loop:{col.name}", None
            is_garbage, _ = detect_garbage(text)
            if is_garbage:
                return None, f"garbage_output:{col.name}", None

            context[col.name] = text
            if col.kind == "prompt" and prompt_col_name is None:
                prompt_col_name = col.name
            elif col.kind == "completion" and first_completion_name is None:
                first_completion_name = col.name

        elif col.kind == "judge":
            judge_prompt = rendered
            if col.rubric:
                judge_prompt = f"{rendered}\n\nRubric:\n{col.rubric}"
            try:
                raw_verdict = _invoke_complete(
                    complete_fn,
                    provider_spec=col_provider,
                    prompt=judge_prompt,
                    system_prompt=None,
                    mask_pii=spec.mask_pii,
                    pii_redactions=pii_redactions,
                    column_name=col.name,
                    column_kind="judge",
                    slot=slot,
                )
            except ActuatorRefusal:
                raise
            except Exception as exc:  # noqa: BLE001
                return None, f"judge_error:{col.name}:{type(exc).__name__}", None
            ok, reason = _parse_judge_verdict(raw_verdict)
            checks[col.name] = {"passed": ok, "reason": reason}
            context[col.name] = ok
            if not ok and col.required:
                return None, f"judge_rejected:{col.name}", None

        elif col.kind == "code_check":
            ok, detail = _run_code_check(col, rendered, context)
            checks[col.name] = {"passed": ok, "detail": detail}
            context[col.name] = ok
            if not ok and col.required:
                return None, f"code_check_failed:{col.name}:{detail}", None

    prompt_text = str(
        context.get("prompt") or (context.get(prompt_col_name) if prompt_col_name else "") or ""
    ).strip()
    if not prompt_text:
        return None, "missing_prompt", None

    provenance: dict[str, Any] = {
        "concept_name": spec.name,
        "method": spec.method,
        "split": slot["split"],
        "slot_id": slot["slot_id"],
        "seed": slot["seed"],
        "variety": variety,
        "provider": spec.provider,
        **({"checks": checks} if checks else {}),
        **({"verbalized_sampling_candidates": vs_candidates} if vs_candidates else {}),
        **({"mask_pii": True} if spec.mask_pii else {}),
    }

    rl_sanity_passed: bool | None = None

    if spec.method == "dpo":
        chosen = str(context.get("chosen") or "").strip()
        rejected = str(context.get("rejected") or "").strip()
        if not chosen or not rejected:
            return None, "missing_preference_pair", None
        if chosen == rejected:
            return None, "identical_preference_pair", None
        row: dict[str, Any] = {
            "prompt": [{"role": "user", "content": prompt_text}],
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}],
            "provenance": provenance,
        }
        return row, None, None

    if spec.method == "kto":
        completion = str(
            context.get("completion")
            or (context.get(first_completion_name) if first_completion_name else "")
            or ""
        ).strip()
        if not completion:
            return None, "missing_completion", None
        label = bool(context.get("label", True))
        row = {
            "prompt": [{"role": "user", "content": prompt_text}],
            "completion": [{"role": "assistant", "content": completion}],
            "label": label,
            "provenance": provenance,
        }
        return row, None, None

    if spec.method == "grpo":
        ref_answer = str(
            context.get("answer")
            or context.get("solution")
            or context.get("reference")
            or (context.get(first_completion_name) if first_completion_name else "")
            or ""
        ).strip()
        if not ref_answer:
            return None, "missing_reference_answer", None
        row = {
            "prompt": [{"role": "user", "content": prompt_text}],
            "answer": ref_answer,
            "solution": ref_answer,
            "provenance": provenance,
        }
        if spec.verifier is not None or verify_fn is not None:
            known_wrong = _derive_known_wrong_answer(row, ref_answer, context=context)
            passed, sanity_info = _check_rl_task_sanity(
                spec=spec,
                row=row,
                prompt_text=prompt_text,
                reference_answer=ref_answer,
                verify_fn=verify_fn,
                known_wrong_answer=known_wrong,
            )
            provenance["rl_sanity"] = sanity_info
            rl_sanity_passed = passed
            if not passed:
                reason = (
                    "rl_sanity_known_wrong_failed"
                    if sanity_info.get("known_wrong_failed")
                    else "rl_sanity_failed"
                )
                return None, reason, False
        return row, None, rl_sanity_passed

    # Default: sft (canonical TRL prompt-completion conversational format)
    completion = str(
        context.get("completion")
        or (context.get(first_completion_name) if first_completion_name else "")
        or ""
    ).strip()
    if not completion:
        return None, "missing_completion", None
    row = {
        "prompt": [{"role": "user", "content": prompt_text}],
        "completion": [{"role": "assistant", "content": completion}],
        "provenance": provenance,
    }
    return row, None, None


def _extract_prompt_text(row: Mapping[str, Any]) -> str:
    raw = row.get("prompt")
    if isinstance(raw, list):
        return "\n".join(
            str(turn.get("content", "")) for turn in raw if isinstance(turn, Mapping)
        ).strip()
    return str(raw or "").strip()


def _preflight_providers(
    spec: ConceptDataSpec,
    columns: Sequence[ColumnSpec],
    *,
    complete_fn: Callable[..., Any] | None,
) -> None:
    if complete_fn is not None:
        return
    from actuator.eval.providers import (
        emit_egress_notice,
        parse_provider_spec,
        require_capability,
        require_cli_isolation,
    )

    seen_specs: set[tuple[str, str]] = set()
    for col in columns:
        if col.kind not in ("prompt", "completion", "judge"):
            continue
        prov = col.provider or spec.provider
        cap = "rubric_facts" if col.kind == "judge" else "generation"
        if (prov, cap) in seen_specs:
            continue
        seen_specs.add((prov, cap))
        parsed = parse_provider_spec(prov)
        require_capability(prov, cap, context=f"concept dataset column {col.name!r}")
        if parsed.kind == "cli":
            require_cli_isolation(parsed, context=f"concept dataset column {col.name!r}")
        emit_egress_notice(parsed)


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

    all_slots = list(plan["heldout_slots"]) + list(plan["train_slots"])
    chosen_slots = all_slots[:preview_count]

    rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    pii_redactions: dict[str, int] = {}
    rl_sanity_kept = 0
    rl_sanity_dropped = 0
    known_wrong_rejected = 0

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
            rl_sanity_kept += 1
        elif rl_ok is False:
            rl_sanity_dropped += 1
            if reason == "rl_sanity_known_wrong_failed":
                known_wrong_rejected += 1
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
        "rl_sanity_kept": rl_sanity_kept,
        "rl_sanity_dropped": rl_sanity_dropped,
        "known_wrong_rejected": known_wrong_rejected,
        "rows": rows,
        "rejected_rows": rejected_rows,
        "plan_counts": plan["counts"],
        "estimated_full_calls": plan["estimated_calls"],
    }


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

    existing = [
        p
        for p in (
            train_file,
            heldout_file,
            train_file.with_name(train_file.name + ".partial"),
            heldout_file.with_name(heldout_file.name + ".partial"),
        )
        if p.exists()
    ]
    if existing:
        raise DataRefusal(
            f"{out_path}: already holds built dataset files; choose a new --out directory."
        )

    plan = plan_concept_dataset(spec)
    columns = spec.columns or _default_columns_for_method(spec.method)
    _preflight_providers(spec, columns, complete_fn=complete_fn)

    if spec.method == "grpo" and spec.verifier is not None and verify_fn is None:
        from actuator.probes.reward import spec_problem

        problem = spec_problem(spec.verifier)
        if problem is not None:
            raise DataRefusal(problem)

    heldout_seeds = {int(s["seed"]) for s in plan["heldout_slots"]}
    train_seeds = {int(s["seed"]) for s in plan["train_slots"]}
    assert heldout_seeds.isdisjoint(train_seeds), "held-out and train variety seeds must be disjoint"

    out_path.mkdir(parents=True, exist_ok=True)

    heldout_rows: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []
    heldout_norm_prompts: set[str] = set()
    train_norm_prompts: set[str] = set()

    pii_redactions: dict[str, int] = {}
    rejection_reasons: dict[str, int] = {}
    heldout_overlap_dropped = 0
    duplicate_dropped = 0
    rl_sanity_kept = 0
    rl_sanity_dropped = 0
    known_wrong_rejected = 0
    rejected_total = 0

    def _record_drop(reason: str) -> None:
        nonlocal rejected_total
        rejected_total += 1
        rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1

    # Stage 1: Build held-out set FIRST so train can never leak a held-out prompt.
    for slot in plan["heldout_slots"]:
        row, reason, rl_ok = _generate_one_slot(
            spec=spec,
            columns=columns,
            slot=slot,
            complete_fn=complete_fn,
            verify_fn=verify_fn,
            pii_redactions=pii_redactions,
        )
        if rl_ok is True:
            rl_sanity_kept += 1
        elif rl_ok is False:
            rl_sanity_dropped += 1
            if reason == "rl_sanity_known_wrong_failed":
                known_wrong_rejected += 1
        if row is None:
            _record_drop(reason or "rejected")
            continue
        norm = _normalize_prompt(_extract_prompt_text(row))
        if norm in heldout_norm_prompts:
            duplicate_dropped += 1
            _record_drop("duplicate_prompt")
            continue
        heldout_norm_prompts.add(norm)
        heldout_rows.append(row)

    # Stage 2: Build training set strictly disjoint from held-out prompts.
    for slot in plan["train_slots"]:
        row, reason, rl_ok = _generate_one_slot(
            spec=spec,
            columns=columns,
            slot=slot,
            complete_fn=complete_fn,
            verify_fn=verify_fn,
            pii_redactions=pii_redactions,
        )
        if rl_ok is True:
            rl_sanity_kept += 1
        elif rl_ok is False:
            rl_sanity_dropped += 1
            if reason == "rl_sanity_known_wrong_failed":
                known_wrong_rejected += 1
        if row is None:
            _record_drop(reason or "rejected")
            continue
        norm = _normalize_prompt(_extract_prompt_text(row))
        if norm in heldout_norm_prompts:
            heldout_overlap_dropped += 1
            _record_drop("heldout_overlap")
            continue
        if norm in train_norm_prompts:
            duplicate_dropped += 1
            _record_drop("duplicate_prompt")
            continue
        train_norm_prompts.add(norm)
        train_rows.append(row)

    # Refuse empty build cleanly before promoting any dataset files.
    empty_train = len(train_rows) == 0
    empty_requested_heldout = spec.heldout_count > 0 and len(heldout_rows) == 0
    if empty_train or empty_requested_heldout:
        empty_manifest = {
            "schema": CONCEPT_MANIFEST_SCHEMA,
            "status": "empty",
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
            "heldout_overlap_dropped": heldout_overlap_dropped,
            "duplicate_dropped": duplicate_dropped,
            "rl_sanity_kept": rl_sanity_kept,
            "rl_sanity_dropped": rl_sanity_dropped,
            "known_wrong_rejected": known_wrong_rejected,
            "rejected_total": rejected_total,
            "rejection_reasons": rejection_reasons,
            "pii_redactions": pii_redactions,
            "created": datetime.now(UTC).isoformat(),
        }
        _write_text_atomic(manifest_file, json.dumps(empty_manifest, indent=2, sort_keys=True) + "\n")
        which = "train" if empty_train else "held-out"
        raise DataRefusal(
            f"Concept dataset build produced 0 usable {which} rows "
            f"(train={len(train_rows)}, heldout={len(heldout_rows)}, "
            f"rejection_reasons={rejection_reasons}). No train.jsonl or heldout.jsonl was written."
        )

    assert heldout_norm_prompts.isdisjoint(train_norm_prompts), (
        "held-out prompt leaked into train split"
    )

    # Atomic .partial -> final promotion.
    _write_jsonl_atomic(heldout_file, heldout_rows)
    _write_jsonl_atomic(train_file, train_rows)
    _write_text_atomic(plan_file, json.dumps(plan, indent=2, sort_keys=True) + "\n")

    digests = {
        "heldout.jsonl": _sha256_file(heldout_file),
        "train.jsonl": _sha256_file(train_file),
        "plan.json": _sha256_file(plan_file),
    }

    manifest: dict[str, Any] = {
        "schema": CONCEPT_MANIFEST_SCHEMA,
        "status": "complete",
        "name": spec.name,
        "concept": spec.concept,
        "method": spec.method,
        "provider": spec.provider,
        "provider_egress_notice": plan["provider_egress_notice"],
        "seed": spec.seed,
        "mask_pii": spec.mask_pii,
        "verifier": spec.verifier,
        "heldout_built_first": True,
        "disjoint_seeds_verified": True,
        "heldout_rows": len(heldout_rows),
        "train_rows": len(train_rows),
        "requested": {"heldout": spec.heldout_count, "train": spec.count},
        "heldout_overlap_dropped": heldout_overlap_dropped,
        "duplicate_dropped": duplicate_dropped,
        "rl_sanity_kept": rl_sanity_kept,
        "rl_sanity_dropped": rl_sanity_dropped,
        "known_wrong_rejected": known_wrong_rejected,
        "rejected_total": rejected_total,
        "rejection_reasons": rejection_reasons,
        "pii_redactions": pii_redactions,
        "files": {
            "heldout": str(heldout_file),
            "train": str(train_file),
            "plan": str(plan_file),
            "manifest": str(manifest_file),
        },
        "sha256": digests,
        "created": datetime.now(UTC).isoformat(),
    }
    _write_text_atomic(manifest_file, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


# ---------------------------------------------------------------------------
# CLI registration hook for ``actuator data {plan|preview|build|distill-prompt}``
# ---------------------------------------------------------------------------


def _run_plan(args: argparse.Namespace) -> int:
    spec = load_concept_spec(args.spec)
    plan = plan_concept_dataset(spec, out_path=args.out)
    if getattr(args, "as_json", False):
        print(json.dumps(plan, indent=2, sort_keys=True))
    else:
        counts = plan["counts"]
        print(
            f"plan {plan['name']} ({plan['method']}): "
            f"{counts['heldout']} held-out (built first) + {counts['train']} train = "
            f"{counts['total']} rows (~{plan['estimated_calls']} calls via {plan['provider']})"
        )
        if plan.get("provider_egress_notice"):
            print(f"  {plan['provider_egress_notice']}")
        if plan.get("plan_file"):
            print(f"  wrote {plan['plan_file']}")
    return 0


def _run_preview(args: argparse.Namespace) -> int:
    spec = load_concept_spec(args.spec)
    result = preview_concept_dataset(spec, preview_count=args.count)
    if getattr(args, "as_json", False):
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(
            f"preview {result['name']} ({result['method']}): "
            f"{result['generated']}/{result['requested_preview']} rows generated "
            f"(rejected: {result['rejected']})"
        )
        for idx, row in enumerate(result["rows"], start=1):
            prompt_preview = _extract_prompt_text(row).replace("\n", " ")[:120]
            print(f"  [{idx}] {prompt_preview}")
    return 0


def _run_build(args: argparse.Namespace) -> int:
    spec = load_concept_spec(args.spec)
    manifest = build_concept_dataset(spec, args.out)
    if getattr(args, "as_json", False):
        print(json.dumps(manifest, indent=2, sort_keys=True))
    else:
        rl_note = ""
        if manifest["rl_sanity_kept"] or manifest["rl_sanity_dropped"]:
            rl_note = (
                f", rl_sanity={manifest['rl_sanity_kept']} kept/"
                f"{manifest['rl_sanity_dropped']} dropped"
            )
        print(
            f"built {manifest['name']} ({manifest['method']}): "
            f"{manifest['heldout_rows']} held-out + {manifest['train_rows']} train rows "
            f"(rejected: {manifest['rejected_total']}{rl_note}): {args.out}"
        )
    return 0


def _format_validation_error(exc: Exception, *, label: str) -> DataRefusal:
    errors_fn = getattr(exc, "errors", None)
    if callable(errors_fn):
        parts: list[str] = []
        for item in errors_fn():
            loc = ".".join(str(piece) for piece in item.get("loc", ())) or "<root>"
            msg = str(item.get("msg") or "invalid value")
            parts.append(f"{loc}: {msg}")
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

    bake_template = getattr(args, "bake_template", None)
    residual_prompt = getattr(args, "residual_prompt", None)

    # Standalone chat-template baking mode when --bake-template is passed without --out
    if bake_template and not args.out:
        _, resolved_residual = validate_bake_target(
            bake_template, residual_prompt or args.system_prompt
        )
        baked = bake_system_prompt_into_chat_template(
            bake_template, resolved_residual, resolve_file=False
        )
        if getattr(args, "as_json", False):
            print(json.dumps(baked, indent=2, sort_keys=True))
        else:
            print(
                f"baked residual system prompt into {baked['tokenizer_config_path']} "
                f"(verified={baked['verified']}, jinja2_roundtrip={baked['jinja2_roundtrip']})"
            )
            if baked.get("backup_path"):
                print(f"  backup: {baked['backup_path']}")
        return 0

    missing_flags = [
        flag
        for flag, val in (
            ("--system-prompt", args.system_prompt),
            ("--prompts", args.prompts),
            ("--teacher", args.teacher),
            ("--out", args.out),
        )
        if not val
    ]
    if missing_flags:
        raise DataRefusal(
            f"`actuator data distill-prompt` requires {', '.join(missing_flags)} "
            f"(or pass --bake-template MODEL_DIR --residual-prompt TEXT|@FILE for standalone baking)."
        )

    # Validate --bake-template + --residual-prompt BEFORE spending any paid distillation calls!
    resolved_residual: str | None = None
    if bake_template:
        _, resolved_residual = validate_bake_target(bake_template, residual_prompt)

    inferred_name = args.name or Path(args.out).name or "prompt-distill"
    try:
        spec = PromptDistillSpec(
            name=inferred_name,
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
            f"distilled system prompt into {manifest['accepted']} training rows "
            f"(rejected: {manifest['rejected']}, held-out: {manifest['heldout_count']}, "
            f"system prompt stripped): {args.out}"
        )
        print(f"  train:  {manifest['files']['train_no_sysprompt']}")
        print(f"  recipe: {manifest['files']['distill_recipe']}")
        print(f"  eval:   {manifest['files']['eval_plan']}")
        if "chat_template_bake" in manifest:
            baked = manifest["chat_template_bake"]
            print(
                f"  baked:  {baked['tokenizer_config_path']} "
                f"(verified={baked['verified']})"
            )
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
        "--json",
        dest="as_json",
        action="store_true",
        help="print the full plan as JSON",
    )
    plan_p.set_defaults(_handler=_run_plan)

    preview_p = subparsers.add_parser(
        "preview",
        help="generate a small preview sample from a concept dataset specification",
    )
    preview_p.add_argument("spec", metavar="SPEC", help="YAML concept dataset specification")
    preview_p.add_argument(
        "--count",
        type=int,
        default=5,
        metavar="N",
        help="number of preview rows to generate (default 5)",
    )
    preview_p.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="print preview rows and counts as JSON",
    )
    preview_p.set_defaults(_handler=_run_preview)

    build_p = subparsers.add_parser(
        "build",
        help="build a concept dataset (held-out first, disjoint train, SHA-256 manifest)",
    )
    build_p.add_argument("spec", metavar="SPEC", help="YAML concept dataset specification")
    build_p.add_argument(
        "--out",
        required=True,
        metavar="DIR",
        help="output directory for heldout.jsonl, train.jsonl, plan.json, and manifest.json",
    )
    build_p.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="print the build manifest as JSON",
    )
    build_p.set_defaults(_handler=_run_build)

    distill_p = subparsers.add_parser(
        "distill-prompt",
        help="distill a system prompt into weight-trainable [user, assistant] rows and a recipe",
    )
    distill_p.add_argument(
        "--system-prompt",
        default=None,
        metavar="TEXT_OR_FILE",
        help="system prompt text or @FILE whose behavior will be baked into model weights",
    )
    distill_p.add_argument(
        "--prompts",
        default=None,
        metavar="FILE",
        help="prompt file (JSONL, JSON, CSV, or plain text)",
    )
    distill_p.add_argument(
        "--teacher",
        default=None,
        metavar="SPEC",
        help="teacher provider (ollama/<model>, vllm/<model>, cli:claude, openai/<model>, etc.)",
    )
    distill_p.add_argument(
        "--out",
        default=None,
        metavar="DIR",
        help="output directory for train_no_sysprompt.jsonl, heldout_prompts.jsonl, recipe, and eval plan",
    )
    distill_p.add_argument(
        "--bake-template",
        default=None,
        metavar="MODEL_DIR",
        help=(
            "exported HF/MLX model directory whose tokenizer_config.json chat_template receives "
            "a verified default --residual-prompt (validated before any paid distillation)"
        ),
    )
    distill_p.add_argument(
        "--residual-prompt",
        default=None,
        metavar="TEXT_OR_FILE",
        help="short residual system prompt (TEXT or @FILE) baked into chat_template with --bake-template",
    )
    distill_p.add_argument(
        "--student",
        dest="student_model",
        default="Qwen/Qwen3-4B",
        metavar="MODEL",
        help="student base model for the generated distill_recipe.yaml (default Qwen/Qwen3-4B)",
    )
    distill_p.add_argument(
        "--name",
        default=None,
        metavar="NAME",
        help="run/dataset name (defaults to the --out directory name)",
    )
    distill_p.add_argument(
        "--max-samples",
        type=int,
        default=None,
        metavar="N",
        help="optional cap on total prompts used before splitting held-out and train",
    )
    distill_p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="deterministic split seed (default 42)",
    )
    distill_p.add_argument(
        "--judge",
        default=None,
        metavar="SPEC",
        help="optional judge provider to filter teacher replies",
    )
    distill_p.add_argument(
        "--rubric",
        default=None,
        metavar="TEXT_OR_FILE",
        help="optional rubric text or @FILE for judge filtering",
    )
    distill_p.add_argument(
        "--mask-pii",
        action="store_true",
        default=False,
        help="redact detected secrets and PII before sending prompts to remote APIs or CLIs",
    )
    distill_p.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="print the distillation manifest as JSON",
    )
    distill_p.set_defaults(_handler=_run_distill_prompt)
