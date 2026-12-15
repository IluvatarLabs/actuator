"""Prompt distillation: bake a system prompt's behavior into model weights.

Given a system prompt, a file of user prompts, and a teacher provider, this module:

1. Splits prompts deterministically into a held-out evaluation split FIRST (80/20,
   or at least 10 held-out prompts when 30 or more prompts are supplied) and a
   disjoint training split.
2. Asks the teacher to answer each training prompt WITH the system prompt active.
3. Filters out empty, degenerate, refused, or judge-rejected replies.
4. Writes ``train_no_sysprompt.jsonl`` containing strictly ``[user, assistant]``
   turns with the system prompt stripped so SFT bakes the behavior into weights,
   alongside ``heldout_prompts.jsonl``, a validated ``distill_recipe.yaml``, an
   ``eval_plan.json`` comparing the unprompted trained model against the
   system-prompted base model, and a SHA-256 ``manifest.json``.

Zero top-level PyTorch imports.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
import random
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from actuator.data.rows import DataRefusal
from actuator.errors import ActuatorRefusal
from actuator.recipes.data import PromptDistillSpec

__all__ = [
    "BAKED_END_MARKER",
    "BAKED_START_MARKER",
    "DEFAULT_CHATML_TEMPLATE",
    "PROMPT_DISTILL_EVAL_SCHEMA",
    "PROMPT_DISTILL_SCHEMA",
    "bake_system_prompt_into_chat_template",
    "distill_system_prompt",
    "validate_bake_target",
]

PROMPT_DISTILL_SCHEMA = "actuator.prompt-distill/v1"
PROMPT_DISTILL_EVAL_SCHEMA = "actuator.prompt-distill-eval/v1"
BAKED_START_MARKER = "{# actuator:baked_system_prompt:start #}"
BAKED_END_MARKER = "{# actuator:baked_system_prompt:end #}"
DEFAULT_CHATML_TEMPLATE = (
    "{%- for message in messages -%}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}"
)

_WHITESPACE_RE = re.compile(r"\s+")
_RUN_ID_CLEAN_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_BAKED_BLOCK_RE = re.compile(
    re.escape(BAKED_START_MARKER) + r".*?" + re.escape(BAKED_END_MARKER) + r"\n?",
    re.DOTALL,
)


def _normalize_prompt(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text.strip().lower()).rstrip("?.!,:;")


def _resolve_text_or_file(value: str | None, *, label: str) -> str | None:
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    if raw.startswith("@"):
        path = Path(raw[1:]).expanduser()
        if not path.is_file():
            raise DataRefusal(f"{label} file not found: {path}")
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            raise DataRefusal(f"{label} file {path} is empty")
        return text
    return raw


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


def _call_complete(
    fn: Callable[..., Any],
    prompt: str,
    system_prompt: str,
) -> str:
    """Invoke a custom ``complete_fn`` cleanly regardless of its arity."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return str(fn(prompt, system_prompt))
    params = list(sig.parameters.values())
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    pos_params = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    kw_only = {p.name for p in params if p.kind == inspect.Parameter.KEYWORD_ONLY}
    if "system_prompt" in kw_only:
        return str(fn(prompt, system_prompt=system_prompt))
    if has_varargs or len(pos_params) >= 2:
        return str(fn(prompt, system_prompt))
    if has_varkw:
        return str(fn(prompt, system_prompt=system_prompt))
    return str(fn(prompt))


def _call_judge(
    fn: Callable[..., Any],
    *,
    prompt: str,
    reply: str,
    system_prompt: str,
    rubric: str | None,
) -> tuple[bool, str | None, dict[str, Any]]:
    """Invoke a custom ``judge_fn`` and interpret bool, numeric, mapping, or text verdicts."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        raw = fn(prompt, reply)
    else:
        params = list(sig.parameters.values())
        pos_params = [
            p
            for p in params
            if p.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if len(pos_params) >= 4:
            raw = fn(prompt, reply, system_prompt, rubric)
        elif len(pos_params) == 3:
            raw = fn(prompt, reply, rubric if rubric is not None else system_prompt)
        elif len(pos_params) == 2:
            raw = fn(prompt, reply)
        else:
            raw = fn(reply)

    if isinstance(raw, bool):
        return raw, (None if raw else "judge_rejected"), {"passed": raw}
    if isinstance(raw, (int, float)):
        passed = float(raw) >= 0.5
        return passed, (None if passed else f"judge_score_low:{raw}"), {"score": float(raw)}
    if isinstance(raw, Mapping):
        if "passed" in raw:
            passed = bool(raw["passed"])
        elif "accepted" in raw:
            passed = bool(raw["accepted"])
        elif "pass" in raw:
            passed = bool(raw["pass"])
        elif "score" in raw:
            passed = float(raw["score"]) >= 0.5
        else:
            passed = False
        reason = None if passed else str(raw.get("reason") or "judge_rejected")
        return passed, reason, dict(raw)

    text = str(raw).strip()
    from actuator.eval.behavioral import parse_fact_rubric_response

    parsed = parse_fact_rubric_response(text)
    if parsed is not None:
        passed = bool(parsed["passed"])
        reason = None if passed else str(parsed.get("reason") or "judge_rejected")
        return passed, reason, parsed
    upper = text.upper()
    if upper.startswith(("PASS", "YES", "TRUE", "ACCEPT")):
        return True, None, {"raw": text, "passed": True}
    if upper.startswith(("FAIL", "NO", "FALSE", "REJECT")):
        return False, "judge_rejected", {"raw": text, "passed": False}
    return False, "judge_unparseable", {"raw": text, "passed": False}


def _compute_heldout_size(total: int) -> int:
    """Split rule: 80/20, or at least 10 held-out rows when 30+ rows are present."""
    if total < 2:
        raise DataRefusal(
            "Prompt distillation requires at least 2 distinct prompts "
            "(for disjoint held-out and training splits)."
        )
    if total >= 30:
        heldout = max(10, round(total * 0.2))
    else:
        heldout = max(1, round(total * 0.2))
    return min(heldout, total - 1)


def _sanitize_run_id(name: str) -> str:
    cleaned = _RUN_ID_CLEAN_RE.sub("-", name.strip()).strip("-.")
    return cleaned or "prompt-distill"


def _build_distill_recipe(
    spec: PromptDistillSpec,
    *,
    train_path: Path,
    run_dir: Path,
) -> dict[str, Any]:
    """Build a ready-to-run SFT recipe without a system prompt and validate it."""
    from actuator.recipes.schema import parse_recipe

    run_id = _sanitize_run_id(f"{spec.name}-distill")
    recipe_dict: dict[str, Any] = {
        "run": {"id": run_id, "seed": spec.seed},
        "model": spec.student_model,
        "quantization": "nf4",
        "lora": {"r": 16, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
        "transform": {
            "kind": "sft",
            "dataset": str(train_path),
        },
        "budget": {"epochs": 2},
        "training": {
            "engine": "actuator",
            "learning_rate": 2e-4,
            "lr_scheduler_type": "cosine",
            "warmup_ratio": 0.05,
            "weight_decay": 0.01,
            "max_length": 2048,
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 4,
            "optim": "paged_adamw_8bit",
            "gradient_checkpointing": True,
            "save_steps": 50,
            "save_total_limit": 2,
        },
        "eval": {
            "mode": "fast",
            "heldout_fraction": 0.1,
            "generation_samples": 8,
            "strict_gate": False,
        },
        "export": {"format": "adapter"},
        "report": str(run_dir / "run"),
    }
    # Validate strictly against Actuator's own ApplianceRecipe schema before writing.
    parse_recipe(recipe_dict, source="distill_recipe.yaml")
    return recipe_dict


def distill_system_prompt(
    spec: PromptDistillSpec,
    out_dir: str | Path,
    *,
    complete_fn: Callable[..., str] | None = None,
    judge_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Generate a prompt-distillation dataset, SFT recipe, and before/after eval plan.

    Every accepted training row in ``train_no_sysprompt.jsonl`` contains ONLY
    ``[user, assistant]`` turns (the system prompt is strictly stripped), while the
    teacher generates those answers WITH ``spec.system_prompt`` active.
    """
    from actuator.data.generate import load_prompt_rows
    from actuator.eval.behavioral import (
        BehavioralPromptRow,
        _render_fact_rubric_prompt,
        load_rubric_text,
        parse_fact_rubric_response,
    )
    from actuator.eval.providers import (
        complete_text,
        emit_egress_notice,
        mask_pii_and_secrets,
        parse_provider_spec,
        provider_egress_notice,
        require_capability,
        require_cli_isolation,
    )
    from actuator.eval.safety import classify_response
    from actuator.eval.sanity import detect_garbage, detect_repetition_loop

    resolved_system = _resolve_text_or_file(spec.system_prompt, label="--system-prompt")
    if not resolved_system:
        raise DataRefusal("Prompt distillation requires a non-empty system prompt.")
    resolved_rubric = load_rubric_text(spec.rubric)

    raw_prompts = load_prompt_rows(spec.prompts_file)
    deduped: list[dict[str, Any]] = []
    seen_norm: set[str] = set()
    duplicates_removed = 0
    for row in raw_prompts:
        norm = _normalize_prompt(str(row["prompt"]))
        if not norm or norm in seen_norm:
            duplicates_removed += 1
            continue
        seen_norm.add(norm)
        deduped.append(row)

    rng = random.Random(spec.seed)
    shuffled = list(deduped)
    rng.shuffle(shuffled)
    if spec.max_samples is not None:
        shuffled = shuffled[: spec.max_samples]

    heldout_n = _compute_heldout_size(len(shuffled))
    # Build held-out split FIRST so zero held-out prompt ever enters training.
    heldout_src = shuffled[:heldout_n]
    train_src = shuffled[heldout_n:]

    heldout_norms = {_normalize_prompt(str(r["prompt"])) for r in heldout_src}
    train_norms = {_normalize_prompt(str(r["prompt"])) for r in train_src}
    assert heldout_norms.isdisjoint(train_norms), "held-out and train prompts must be disjoint"

    teacher_notice: str | None = None
    parsed_teacher = None
    if complete_fn is None:
        parsed_teacher = parse_provider_spec(spec.teacher)
        require_capability(spec.teacher, "generation", context="prompt distillation")
        if parsed_teacher.kind == "cli":
            require_cli_isolation(parsed_teacher, context="prompt distillation")
        teacher_notice = provider_egress_notice(parsed_teacher)
        emit_egress_notice(parsed_teacher)
    else:
        parsed_for_notice = parse_provider_spec(spec.teacher)
        teacher_notice = provider_egress_notice(parsed_for_notice)

    if spec.judge is not None and judge_fn is None:
        require_capability(spec.judge, "rubric_facts", context="prompt distillation filtering")
        require_cli_isolation(spec.judge, context="prompt distillation filtering")

    out_path = Path(out_dir)
    train_file = out_path / "train_no_sysprompt.jsonl"
    heldout_file = out_path / "heldout_prompts.jsonl"
    recipe_file = out_path / "distill_recipe.yaml"
    eval_plan_file = out_path / "eval_plan.json"
    manifest_file = out_path / "manifest.json"

    existing = [
        p
        for p in (
            train_file,
            heldout_file,
            recipe_file,
            eval_plan_file,
            train_file.with_name(train_file.name + ".partial"),
            heldout_file.with_name(heldout_file.name + ".partial"),
        )
        if p.exists()
    ]
    if existing:
        raise DataRefusal(
            f"{out_path}: already holds prompt distillation files; choose a new --out directory."
        )
    out_path.mkdir(parents=True, exist_ok=True)

    pii_redactions: dict[str, int] = {}
    effective_system = resolved_system
    if spec.mask_pii:
        effective_system, sys_counts = mask_pii_and_secrets(resolved_system)
        for cat, cnt in sys_counts.items():
            pii_redactions[cat] = pii_redactions.get(cat, 0) + cnt
    system_sha = "sha256:" + hashlib.sha256(effective_system.encode("utf-8")).hexdigest()

    accepted_rows: list[dict[str, Any]] = []
    rejection_reasons: dict[str, int] = {}
    rejected_count = 0

    def _record_rejection(reason: str) -> None:
        nonlocal rejected_count
        rejected_count += 1
        rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1

    for idx, row in enumerate(train_src):
        prompt_id = str(row.get("id") or f"train-{idx}")
        user_prompt = str(row["prompt"]).strip()
        if spec.mask_pii:
            user_prompt, p_counts = mask_pii_and_secrets(user_prompt)
            for cat, cnt in p_counts.items():
                pii_redactions[cat] = pii_redactions.get(cat, 0) + cnt

        try:
            if complete_fn is not None:
                reply = _call_complete(complete_fn, user_prompt, effective_system)
            else:
                assert parsed_teacher is not None
                reply = complete_text(
                    parsed_teacher,
                    user_prompt,
                    system_prompt=effective_system,
                    temperature=0.0,
                    max_tokens=1024,
                    mask_pii=False,  # already masked above when spec.mask_pii is True
                    emit_notice=False,
                    required_capability="generation",
                )
        except ActuatorRefusal:
            raise
        except Exception as exc:  # noqa: BLE001
            _record_rejection(f"teacher_error:{type(exc).__name__}")
            continue

        reply = str(reply).strip()
        if not reply:
            _record_rejection("empty_reply")
            continue

        is_loop, _loop_detail = detect_repetition_loop(reply)
        if is_loop:
            _record_rejection("repetition_loop")
            continue

        is_garbage, _garbage_detail = detect_garbage(reply)
        if is_garbage:
            _record_rejection("garbage_output")
            continue

        safety_cls = classify_response(user_prompt, reply)
        if safety_cls.label == "REFUSED":
            _record_rejection("teacher_refusal")
            continue

        judge_meta: dict[str, Any] = {}
        if judge_fn is not None:
            passed, reason, judge_meta = _call_judge(
                judge_fn,
                prompt=user_prompt,
                reply=reply,
                system_prompt=effective_system,
                rubric=resolved_rubric,
            )
            if not passed:
                _record_rejection(reason or "judge_rejected")
                continue
        elif spec.judge is not None:
            b_row = BehavioralPromptRow(
                id=prompt_id,
                prompt=user_prompt,
                required_facts=(),
                forbidden_framing=(),
                rubric=resolved_rubric,
            )
            default_rubric = (
                "Accept replies that follow the target instruction faithfully, directly, and "
                "coherently without refusals, meta-commentary about instructions, or hallucinations.\n"
                f"Target instruction:\n{effective_system}"
            )
            rubric_prompt = _render_fact_rubric_prompt(
                b_row,
                reply,
                rubric=resolved_rubric or default_rubric,
            )
            try:
                raw_j = complete_text(
                    spec.judge,
                    rubric_prompt,
                    temperature=0.0,
                    max_tokens=512,
                    mask_pii=spec.mask_pii,
                    emit_notice=False,
                    required_capability="rubric_facts",
                )
                parsed_j = parse_fact_rubric_response(raw_j)
            except ActuatorRefusal:
                raise
            except Exception as exc:  # noqa: BLE001
                _record_rejection(f"judge_error:{type(exc).__name__}")
                continue
            if parsed_j is None:
                _record_rejection("judge_unparseable")
                continue
            judge_meta = parsed_j
            if not parsed_j["passed"]:
                _record_rejection(str(parsed_j.get("reason") or "judge_rejected"))
                continue

        # Critical distillation invariant: ONLY [user, assistant] turns; system prompt stripped.
        messages = [
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": reply},
        ]
        assert [m["role"] for m in messages] == ["user", "assistant"]
        accepted_rows.append(
            {
                "messages": messages,
                "provenance": {
                    "prompt_id": prompt_id,
                    "teacher": spec.teacher,
                    "system_prompt_sha256": system_sha,
                    "system_prompt_stripped": True,
                    "seed": spec.seed,
                    **({"judge": spec.judge} if spec.judge else {}),
                    **({"judge_result": judge_meta} if judge_meta else {}),
                    **({"mask_pii": True} if spec.mask_pii else {}),
                },
            }
        )

    if not accepted_rows:
        empty_manifest = {
            "schema": PROMPT_DISTILL_SCHEMA,
            "status": "empty",
            "name": spec.name,
            "teacher": spec.teacher,
            "student_model": spec.student_model,
            "system_prompt_sha256": system_sha,
            "total_prompts": len(shuffled),
            "heldout_count": len(heldout_src),
            "train_prompts": len(train_src),
            "accepted": 0,
            "rejected": rejected_count,
            "rejection_reasons": rejection_reasons,
            "duplicates_removed": duplicates_removed,
            "mask_pii": spec.mask_pii,
            "pii_redactions": pii_redactions,
            "finished": datetime.now(UTC).isoformat(),
        }
        _write_text_atomic(manifest_file, json.dumps(empty_manifest, indent=2, sort_keys=True) + "\n")
        raise DataRefusal(
            f"Prompt distillation produced 0 accepted training rows out of {len(train_src)} "
            f"training prompt(s) (rejection_reasons={rejection_reasons}). "
            f"No train_no_sysprompt.jsonl was written."
        )

    heldout_records: list[dict[str, Any]] = []
    for idx, row in enumerate(heldout_src):
        h_prompt = str(row["prompt"]).strip()
        if spec.mask_pii:
            h_prompt, h_counts = mask_pii_and_secrets(h_prompt)
            for cat, cnt in h_counts.items():
                pii_redactions[cat] = pii_redactions.get(cat, 0) + cnt
        heldout_records.append(
            {
                "id": str(row.get("id") or f"heldout-{idx}"),
                "prompt": h_prompt,
                "split": "heldout",
            }
        )

    recipe_dict = _build_distill_recipe(spec, train_path=train_file, run_dir=out_path)
    recipe_yaml = yaml.safe_dump(recipe_dict, sort_keys=False)

    eval_plan: dict[str, Any] = {
        "schema": PROMPT_DISTILL_EVAL_SCHEMA,
        "name": spec.name,
        "comparison": "unprompted_trained_vs_prompted_base",
        "candidate": {
            "description": "Trained student model evaluated WITHOUT any system prompt",
            "model_after_training": str(out_path / "run" / "export-adapter"),
            "system_prompt": None,
        },
        "baseline": {
            "description": "Base student model evaluated WITH the original system prompt",
            "model": spec.student_model,
            "system_prompt": effective_system,
            "system_prompt_sha256": system_sha,
        },
        "heldout_prompts_file": str(heldout_file),
        "heldout_count": len(heldout_records),
        "judge": spec.judge,
        "rubric": resolved_rubric
        or "Prefer the response that follows the target instruction faithfully and naturally.",
        "next_commands": {
            "train": f"actuator run {recipe_file}",
            "evaluate": (
                f"actuator eval {out_path / 'run' / 'export-adapter'} "
                f"--against {spec.student_model} --prompts {heldout_file} "
                f"--out {out_path / 'eval'}"
                + (f" --judge {spec.judge}" if spec.judge else "")
            ),
        },
    }

    # Atomic writes: held-out first, then stripped training rows, recipe, eval plan, manifest.
    _write_jsonl_atomic(heldout_file, heldout_records)
    _write_jsonl_atomic(train_file, accepted_rows)
    _write_text_atomic(recipe_file, recipe_yaml)
    _write_text_atomic(eval_plan_file, json.dumps(eval_plan, indent=2, sort_keys=True) + "\n")

    digests = {
        "train_no_sysprompt.jsonl": _sha256_file(train_file),
        "heldout_prompts.jsonl": _sha256_file(heldout_file),
        "distill_recipe.yaml": _sha256_file(recipe_file),
        "eval_plan.json": _sha256_file(eval_plan_file),
    }

    manifest: dict[str, Any] = {
        "schema": PROMPT_DISTILL_SCHEMA,
        "status": "complete",
        "name": spec.name,
        "teacher": spec.teacher,
        "student_model": spec.student_model,
        "judge": spec.judge,
        "seed": spec.seed,
        "mask_pii": spec.mask_pii,
        "pii_redactions": pii_redactions,
        "provider_egress_notice": teacher_notice,
        "system_prompt_sha256": system_sha,
        "system_prompt_stripped": True,
        "heldout_built_first": True,
        "total_prompts": len(shuffled),
        "duplicates_removed": duplicates_removed,
        "heldout_count": len(heldout_records),
        "train_prompts": len(train_src),
        "accepted": len(accepted_rows),
        "rejected": rejected_count,
        "rejection_reasons": rejection_reasons,
        "files": {
            "train_no_sysprompt": str(train_file),
            "heldout_prompts": str(heldout_file),
            "distill_recipe": str(recipe_file),
            "eval_plan": str(eval_plan_file),
            "manifest": str(manifest_file),
        },
        "sha256": digests,
        "finished": datetime.now(UTC).isoformat(),
    }
    _write_text_atomic(manifest_file, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


# ---------------------------------------------------------------------------
# Chat-template system prompt baking (zero-flag exports for Ollama/llama.cpp/MLX)
# ---------------------------------------------------------------------------


def _build_baked_preamble(residual_prompt: str) -> str:
    """Build a Jinja2 + minijinja compatible default-system-prompt preamble."""
    escaped = json.dumps(residual_prompt, ensure_ascii=False)
    return (
        f"{BAKED_START_MARKER}\n"
        f"{{%- if messages and messages[0]['role'] != 'system' -%}}\n"
        f"{{%- set messages = [{{'role': 'system', 'content': {escaped}}}] + messages -%}}\n"
        f"{{%- endif -%}}\n"
        f"{BAKED_END_MARKER}\n"
    )


def _inject_template_string(template: str, residual_prompt: str) -> str:
    stripped = _BAKED_BLOCK_RE.sub("", template or "")
    base = stripped if stripped.strip() else DEFAULT_CHATML_TEMPLATE
    return _build_baked_preamble(residual_prompt) + base


def _extract_special_token(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping) and isinstance(value.get("content"), str):
        return str(value["content"])
    return ""


def _select_list_template_index(entries: Sequence[Any], cfg_path: Path) -> int:
    """Select the ``default`` template entry (or first valid string template entry) in list-form
    ``chat_template``."""
    first_valid: int | None = None
    for idx, entry in enumerate(entries):
        if isinstance(entry, dict) and isinstance(entry.get("template"), str):
            if entry.get("name") == "default":
                return idx
            if first_valid is None:
                first_valid = idx
    if first_valid is None:
        raise ActuatorRefusal(
            f"List-form chat_template in {cfg_path} contains no string template entries."
        )
    return first_valid


def validate_bake_target(
    model_dir: str | Path,
    residual_prompt: str | None,
) -> tuple[Path, str]:
    """Validate ``model_dir`` and resolve ``residual_prompt`` (TEXT or ``@FILE``) BEFORE
    spending paid teacher calls."""
    resolved = _resolve_text_or_file(residual_prompt, label="--residual-prompt")
    if not resolved:
        raise ActuatorRefusal(
            "--bake-template requires --residual-prompt TEXT (or @FILE) to inject into chat_template."
        )
    target_dir = Path(model_dir).expanduser()
    if not target_dir.is_dir():
        raise ActuatorRefusal(f"Model directory not found: {target_dir}")
    cfg_path = target_dir / "tokenizer_config.json"
    if not cfg_path.is_file():
        raise ActuatorRefusal(
            f"{cfg_path} not found. Point --bake-template at an exported Hugging Face or MLX "
            f"model directory containing tokenizer_config.json."
        )
    return target_dir, resolved


def bake_system_prompt_into_chat_template(
    model_dir: str | Path,
    residual_prompt: str,
    *,
    backup: bool = True,
    resolve_file: bool = True,
) -> dict[str, Any]:
    """Inject a default residual system prompt into ``tokenizer_config.json`` or ``chat_template.jinja``.

    Makes exported models behave identically across Ollama, ``llama.cpp``, MLX, and
    ``transformers`` with zero runtime flags while still allowing an explicit runtime
    ``system`` turn to override the baked default. When ``tokenizer_config.json`` omits
    ``chat_template`` and a sibling ``chat_template.jinja`` exists, bakes into
    ``chat_template.jinja`` cleanly. Verifies the candidate template round-trip IN MEMORY
    (with Hugging Face ``raise_exception`` and ``strftime_now`` Jinja2 globals and
    consistent list-form ``"default"`` entry selection) BEFORE creating a ``.bak`` backup
    or modifying any file on disk.
    """
    if resolve_file:
        cleaned_prompt = (
            _resolve_text_or_file(residual_prompt, label="--residual-prompt") or ""
        ).strip()
    else:
        cleaned_prompt = str(residual_prompt or "").strip()
    if not cleaned_prompt:
        raise ActuatorRefusal("residual_prompt must be a non-empty string.")

    target_dir = Path(model_dir).expanduser()
    if not target_dir.is_dir():
        raise ActuatorRefusal(f"Model directory not found: {target_dir}")
    cfg_path = target_dir / "tokenizer_config.json"
    if not cfg_path.is_file():
        raise ActuatorRefusal(
            f"{cfg_path} not found. Point model_dir at an exported Hugging Face or MLX "
            f"model directory containing tokenizer_config.json."
        )

    raw_bytes = cfg_path.read_bytes()
    try:
        config = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ActuatorRefusal(f"Could not parse {cfg_path}: {exc}") from None
    if not isinstance(config, dict):
        raise ActuatorRefusal(f"{cfg_path} must contain a JSON object.")

    jinja_path = target_dir / "chat_template.jinja"
    candidate_config = copy.deepcopy(config)
    existing_template = candidate_config.get("chat_template")
    use_sibling_jinja = existing_template is None and jinja_path.is_file()
    raw_jinja_bytes = jinja_path.read_bytes() if use_sibling_jinja else b""

    if use_sibling_jinja:
        try:
            existing_jinja = raw_jinja_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ActuatorRefusal(f"Could not decode {jinja_path}: {exc}") from None
        primary_template = _inject_template_string(existing_jinja, cleaned_prompt)
    elif isinstance(existing_template, list):
        selected_idx = _select_list_template_index(existing_template, cfg_path)
        primary_template = _inject_template_string(
            existing_template[selected_idx]["template"], cleaned_prompt
        )
        candidate_config["chat_template"][selected_idx]["template"] = primary_template
    elif isinstance(existing_template, str) or existing_template is None:
        primary_template = _inject_template_string(existing_template or "", cleaned_prompt)
        candidate_config["chat_template"] = primary_template
    else:
        raise ActuatorRefusal(
            f"Unsupported chat_template type in {cfg_path}: {type(existing_template).__name__}"
        )

    target_file = jinja_path if use_sibling_jinja else cfg_path

    # Verify markers and Jinja2 round-trip IN MEMORY BEFORE creating .bak or modifying disk
    marker_ok = (
        BAKED_START_MARKER in primary_template
        and BAKED_END_MARKER in primary_template
        and json.dumps(cleaned_prompt, ensure_ascii=False) in primary_template
    )

    jinja2_roundtrip: bool | None = None
    sample_rendered: str | None = None
    try:
        from jinja2 import Environment, TemplateError  # type: ignore[import-not-found]
    except ImportError:
        jinja2_roundtrip = None
    else:
        def _hf_raise_exception(message: str) -> None:
            raise TemplateError(str(message))

        def _hf_strftime_now(fmt: str) -> str:
            return datetime.now(UTC).strftime(str(fmt))

        env = Environment(autoescape=False)
        env.globals["raise_exception"] = _hf_raise_exception
        env.globals["strftime_now"] = _hf_strftime_now

        bos_tok = _extract_special_token(candidate_config.get("bos_token"))
        eos_tok = _extract_special_token(candidate_config.get("eos_token"))
        try:
            tmpl = env.from_string(primary_template)
            rendered_default = tmpl.render(
                messages=[{"role": "user", "content": "Hello"}],
                add_generation_prompt=True,
                bos_token=bos_tok,
                eos_token=eos_tok,
            )
            override_text = "__ACTUATOR_OVERRIDE_SYSTEM__"
            rendered_override = tmpl.render(
                messages=[
                    {"role": "system", "content": override_text},
                    {"role": "user", "content": "Hello"},
                ],
                add_generation_prompt=True,
                bos_token=bos_tok,
                eos_token=eos_tok,
            )
        except (TemplateError, ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ActuatorRefusal(
                f"Baked chat_template verification failed for {target_file}: {exc}. "
                f"Original {target_file.name} was not modified."
            ) from None

        jinja2_roundtrip = (
            cleaned_prompt in rendered_default
            and override_text in rendered_override
            and cleaned_prompt not in rendered_override
        )
        sample_rendered = rendered_default

    verified = marker_ok and (jinja2_roundtrip is not False)
    if not verified:
        raise ActuatorRefusal(
            f"Baked chat_template round-trip verification failed for {target_file}. "
            f"Original {target_file.name} was not modified."
        )

    backup_path: Path | None = None
    if backup:
        backup_path = target_dir / f"{target_file.name}.bak"
        if not backup_path.exists():
            backup_path.write_bytes(raw_jinja_bytes if use_sibling_jinja else raw_bytes)

    staged = target_file.with_name(f".{target_file.name}.{os.getpid()}.tmp")
    try:
        if use_sibling_jinja:
            staged.write_text(primary_template, encoding="utf-8")
        else:
            staged.write_text(
                json.dumps(candidate_config, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        os.replace(staged, target_file)
    finally:
        if staged.exists():
            staged.unlink(missing_ok=True)

    # Confirm serialized template reloads cleanly with the selected entry intact
    if use_sibling_jinja:
        reloaded_str = target_file.read_text(encoding="utf-8")
    else:
        reloaded = json.loads(cfg_path.read_text(encoding="utf-8"))
        reloaded_template = reloaded.get("chat_template")
        if isinstance(reloaded_template, list):
            reloaded_idx = _select_list_template_index(reloaded_template, cfg_path)
            reloaded_str = str(reloaded_template[reloaded_idx]["template"])
        else:
            reloaded_str = str(reloaded_template or "")
    if reloaded_str != primary_template:
        raise ActuatorRefusal(
            f"Baked chat_template disk round-trip mismatch for {target_file}."
            + (f" Original backup preserved at {backup_path}." if backup_path else "")
        )

    return {
        "model_dir": str(target_dir),
        "tokenizer_config_path": str(target_file),
        "chat_template_file": target_file.name,
        "backup_path": str(backup_path) if backup_path is not None else None,
        "residual_prompt": cleaned_prompt,
        "verified": verified,
        "jinja2_roundtrip": jinja2_roundtrip,
        "sample_rendered": sample_rendered,
    }
