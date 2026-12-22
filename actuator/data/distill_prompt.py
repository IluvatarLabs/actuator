"""Prompt distillation: bake a system prompt's behavior into model weights.

Shares atomic writing, deduplication, provider preflight, completion calling, sanity checks,
and verdict parsing via :mod:`actuator.data._synth`. Zero top-level PyTorch imports.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import inspect
import json
import random
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from actuator.data._synth import (
    call_complete_text,
    check_reply_sanity,
    dedup_prompt_rows,
    mask_and_tally,
    normalize_prompt,
    parse_verdict,
    preflight_provider,
    refuse_existing_paths,
    resolve_text_or_file,
    sha256_file,
    write_json_safe,
    write_jsonl_safe,
    write_text_safe,
)
from actuator.data.rows import DataRefusal
from actuator.errors import ActuatorRefusal

if TYPE_CHECKING:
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

_RUN_ID_CLEAN_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_BAKED_BLOCK_RE = re.compile(
    re.escape(BAKED_START_MARKER) + r".*?" + re.escape(BAKED_END_MARKER) + r"\n?",
    re.DOTALL,
)


def _call_judge(
    fn: Callable[..., Any],
    *,
    prompt: str,
    reply: str,
    system_prompt: str,
    rubric: str | None,
) -> tuple[bool, str | None, dict[str, Any]]:
    try:
        pos = [
            p
            for p in inspect.signature(fn).parameters.values()
            if p.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
    except (TypeError, ValueError):
        raw = fn(prompt, reply)
    else:
        if len(pos) >= 4:
            raw = fn(prompt, reply, system_prompt, rubric)
        elif len(pos) == 3:
            raw = fn(prompt, reply, rubric if rubric is not None else system_prompt)
        elif len(pos) == 2:
            raw = fn(prompt, reply)
        else:
            raw = fn(reply)
    return parse_verdict(raw)


def _compute_heldout_size(total: int) -> int:
    if total < 2:
        raise DataRefusal(
            (
                "Prompt distillation requires at least 2 distinct prompts (for disjoint "
                "held-out and training splits)."
            )
        )
    heldout = max(10, round(total * 0.2)) if total >= 30 else max(1, round(total * 0.2))
    return min(heldout, total - 1)


def _build_distill_recipe(
    spec: PromptDistillSpec, *, train_path: Path, run_dir: Path
) -> dict[str, Any]:
    from actuator.recipes.schema import parse_recipe

    run_id = (
        _RUN_ID_CLEAN_RE.sub("-", f"{spec.name}-distill".strip()).strip("-.") or "prompt-distill"
    )
    recipe_dict: dict[str, Any] = {
        "run": {"id": run_id, "seed": spec.seed},
        "model": spec.student_model,
        "quantization": "nf4",
        "lora": {"r": 16, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
        "transform": {"kind": "sft", "dataset": str(train_path)},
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
    parse_recipe(recipe_dict, source="distill_recipe.yaml")
    return recipe_dict


def _grade_distill_reply(
    *,
    spec: PromptDistillSpec,
    prompt_id: str,
    user_prompt: str,
    reply: str,
    effective_system: str,
    resolved_rubric: str | None,
    judge_fn: Callable[..., Any] | None,
) -> tuple[bool, str | None, dict[str, Any]]:
    if judge_fn is not None:
        return _call_judge(
            judge_fn,
            prompt=user_prompt,
            reply=reply,
            system_prompt=effective_system,
            rubric=resolved_rubric,
        )
    if spec.judge is None:
        return True, None, {}

    from actuator.eval.behavioral import (
        BehavioralPromptRow,
        _render_fact_rubric_prompt,
        parse_fact_rubric_response,
    )
    from actuator.eval.providers import complete_text

    b_row = BehavioralPromptRow(
        id=prompt_id,
        prompt=user_prompt,
        required_facts=(),
        forbidden_framing=(),
        rubric=resolved_rubric,
    )
    default_rubric = (
        "Accept replies that follow the target instruction faithfully, directly, and coherently "
        f"without refusals, meta-commentary about instructions, or hallucinations.\nTarget instruction:\n{effective_system}"
    )
    rubric_prompt = _render_fact_rubric_prompt(
        b_row, reply, rubric=resolved_rubric or default_rubric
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
    except Exception as exc:
        return False, f"judge_error:{type(exc).__name__}", {}
    if parsed_j is None:
        return False, "judge_unparseable", {}
    if not parsed_j["passed"]:
        return False, str(parsed_j.get("reason") or "judge_rejected"), parsed_j
    return True, None, parsed_j


def _generate_distill_rows(
    *,
    spec: PromptDistillSpec,
    train_src: Sequence[Mapping[str, Any]],
    effective_system: str,
    system_sha: str,
    resolved_rubric: str | None,
    parsed_teacher: Any,
    complete_fn: Callable[..., str] | None,
    judge_fn: Callable[..., Any] | None,
    pii_redactions: dict[str, int],
) -> tuple[list[dict[str, Any]], int, dict[str, int]]:
    accepted_rows: list[dict[str, Any]] = []
    rejection_reasons: dict[str, int] = {}
    rejected_count = 0

    def _reject(reason: str) -> None:
        nonlocal rejected_count
        rejected_count += 1
        rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1

    for idx, row in enumerate(train_src):
        prompt_id = str(row.get("id") or f"train-{idx}")
        user_prompt = str(row["prompt"]).strip()
        if spec.mask_pii:
            user_prompt = mask_and_tally(user_prompt, pii_redactions)
        try:
            reply = call_complete_text(
                complete_fn,
                provider_spec=parsed_teacher if parsed_teacher is not None else spec.teacher,
                prompt=user_prompt,
                system_prompt=effective_system,
                temperature=0.0,
                max_tokens=1024,
                mask_pii=False,
                required_capability="generation",
            ).strip()
        except ActuatorRefusal:
            raise
        except Exception as exc:
            _reject(f"teacher_error:{type(exc).__name__}")
            continue

        bad_code, _ = check_reply_sanity(reply, prompt=user_prompt, check_refusal=True)
        if bad_code is not None:
            _reject({"empty": "empty_reply", "refusal": "teacher_refusal"}.get(bad_code, bad_code))
            continue

        ok, j_reason, judge_meta = _grade_distill_reply(
            spec=spec,
            prompt_id=prompt_id,
            user_prompt=user_prompt,
            reply=reply,
            effective_system=effective_system,
            resolved_rubric=resolved_rubric,
            judge_fn=judge_fn,
        )
        if not ok:
            _reject(j_reason or "judge_rejected")
            continue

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
    return accepted_rows, rejected_count, rejection_reasons


def distill_system_prompt(
    spec: PromptDistillSpec,
    out_dir: str | Path,
    *,
    complete_fn: Callable[..., str] | None = None,
    judge_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Generate a prompt-distillation dataset, SFT recipe, and before/after eval plan."""
    from actuator.data.generate import load_prompt_rows
    from actuator.eval.behavioral import load_rubric_text
    from actuator.eval.providers import (
        parse_provider_spec,
        provider_egress_notice,
        require_capability,
        require_cli_isolation,
    )

    resolved_system = resolve_text_or_file(spec.system_prompt, label="--system-prompt")
    if not resolved_system:
        raise DataRefusal("Prompt distillation requires a non-empty system prompt.")
    resolved_rubric = load_rubric_text(spec.rubric)

    deduped, duplicates_removed = dedup_prompt_rows(load_prompt_rows(spec.prompts_file))
    shuffled = list(deduped)
    random.Random(spec.seed).shuffle(shuffled)
    if spec.max_samples is not None:
        shuffled = shuffled[: spec.max_samples]

    heldout_n = _compute_heldout_size(len(shuffled))
    heldout_src = shuffled[:heldout_n]
    train_src = shuffled[heldout_n:]
    assert {normalize_prompt(str(r["prompt"])) for r in heldout_src}.isdisjoint(
        {normalize_prompt(str(r["prompt"])) for r in train_src}
    )

    if complete_fn is None:
        parsed_teacher, teacher_notice = preflight_provider(
            spec.teacher, "generation", context="prompt distillation", emit=True
        )
    else:
        parsed_teacher = None
        teacher_notice = provider_egress_notice(parse_provider_spec(spec.teacher))

    if spec.judge is not None and judge_fn is None:
        require_capability(spec.judge, "rubric_facts", context="prompt distillation filtering")
        require_cli_isolation(spec.judge, context="prompt distillation filtering")

    out_path = Path(out_dir)
    train_file = out_path / "train_no_sysprompt.jsonl"
    heldout_file = out_path / "heldout_prompts.jsonl"
    recipe_file = out_path / "distill_recipe.yaml"
    eval_plan_file = out_path / "eval_plan.json"
    manifest_file = out_path / "manifest.json"
    refuse_existing_paths(
        (
            train_file,
            heldout_file,
            recipe_file,
            eval_plan_file,
            train_file.with_name(train_file.name + ".partial"),
            heldout_file.with_name(heldout_file.name + ".partial"),
        ),
        f"{out_path}: already holds prompt distillation files; choose a new --out directory.",
    )
    out_path.mkdir(parents=True, exist_ok=True)

    pii_redactions: dict[str, int] = {}
    effective_system = (
        mask_and_tally(resolved_system, pii_redactions) if spec.mask_pii else resolved_system
    )
    system_sha = "sha256:" + hashlib.sha256(effective_system.encode("utf-8")).hexdigest()

    accepted_rows, rejected_count, rejection_reasons = _generate_distill_rows(
        spec=spec,
        train_src=train_src,
        effective_system=effective_system,
        system_sha=system_sha,
        resolved_rubric=resolved_rubric,
        parsed_teacher=parsed_teacher,
        complete_fn=complete_fn,
        judge_fn=judge_fn,
        pii_redactions=pii_redactions,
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
        write_json_safe(manifest_file, empty_manifest)
        raise DataRefusal(
            f"Prompt distillation produced 0 accepted training rows out of {len(train_src)} "
            f"training prompt(s) (rejection_reasons={rejection_reasons}). No train_no_sysprompt.jsonl was written."
        )

    heldout_records = [
        {
            "id": str(r.get("id") or f"heldout-{i}"),
            "prompt": mask_and_tally(str(r["prompt"]).strip(), pii_redactions)
            if spec.mask_pii
            else str(r["prompt"]).strip(),
            "split": "heldout",
        }
        for i, r in enumerate(heldout_src)
    ]
    recipe_yaml = yaml.safe_dump(
        _build_distill_recipe(spec, train_path=train_file, run_dir=out_path), sort_keys=False
    )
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
                f"--against {spec.student_model} --prompts {heldout_file} --out {out_path / 'eval'}"
                + (f" --judge {spec.judge}" if spec.judge else "")
            ),
        },
    }

    write_jsonl_safe(heldout_file, heldout_records)
    write_jsonl_safe(train_file, accepted_rows)
    write_text_safe(recipe_file, recipe_yaml)
    write_json_safe(eval_plan_file, eval_plan)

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
        "sha256": {
            "train_no_sysprompt.jsonl": sha256_file(train_file),
            "heldout_prompts.jsonl": sha256_file(heldout_file),
            "distill_recipe.yaml": sha256_file(recipe_file),
            "eval_plan.json": sha256_file(eval_plan_file),
        },
        "finished": datetime.now(UTC).isoformat(),
    }
    write_json_safe(manifest_file, manifest)
    return manifest


# ---------------------------------------------------------------------------
# Chat-template system prompt baking (zero-flag exports for Ollama/llama.cpp/MLX)
# ---------------------------------------------------------------------------


def _inject_template_string(template: str, residual_prompt: str) -> str:
    stripped = _BAKED_BLOCK_RE.sub("", template or "")
    base = stripped if stripped.strip() else DEFAULT_CHATML_TEMPLATE
    escaped = json.dumps(residual_prompt, ensure_ascii=False)
    preamble = (
        f"{BAKED_START_MARKER}\n"
        "{%- if messages and messages[0]['role'] != 'system' -%}\n"
        f"{{%- set messages = [{{'role': 'system', 'content': {escaped}}}] + messages -%}}\n"
        "{%- endif -%}\n"
        f"{BAKED_END_MARKER}\n"
    )
    return preamble + base


def _extract_special_token(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping) and isinstance(value.get("content"), str):
        return str(value["content"])
    return ""


def _select_list_template_index(entries: Sequence[Any], cfg_path: Path) -> int:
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


def validate_bake_target(model_dir: str | Path, residual_prompt: str | None) -> tuple[Path, str]:
    """Validate ``model_dir`` and resolve ``residual_prompt`` (TEXT or ``@FILE``) before spending."""
    resolved = resolve_text_or_file(residual_prompt, label="--residual-prompt")
    if not resolved:
        raise ActuatorRefusal(
            (
                "--bake-template requires --residual-prompt TEXT (or @FILE) to inject into "
                "chat_template."
            )
        )
    target_dir = Path(model_dir).expanduser()
    if not target_dir.is_dir():
        raise ActuatorRefusal(f"Model directory not found: {target_dir}")
    cfg_path = target_dir / "tokenizer_config.json"
    if not cfg_path.is_file():
        raise ActuatorRefusal(
            f"{cfg_path} not found. Point --bake-template at an exported Hugging Face or MLX "
            "model directory containing tokenizer_config.json."
        )
    return target_dir, resolved


def _verify_jinja2_roundtrip(
    primary_template: str, cleaned_prompt: str, config: Mapping[str, Any], target_file: Path
) -> tuple[bool | None, str | None]:
    try:
        jinja2_mod = importlib.import_module("jinja2")
    except ImportError:
        return None, None
    TemplateError = jinja2_mod.TemplateError
    env = jinja2_mod.Environment(autoescape=False)

    def _raise_exc(msg: str) -> None:
        raise TemplateError(str(msg))

    env.globals["raise_exception"] = _raise_exc
    env.globals["strftime_now"] = lambda fmt: datetime.now(UTC).strftime(str(fmt))
    bos = _extract_special_token(config.get("bos_token"))
    eos = _extract_special_token(config.get("eos_token"))
    try:
        tmpl = env.from_string(primary_template)
        rendered_default = tmpl.render(
            messages=[{"role": "user", "content": "Hello"}],
            add_generation_prompt=True,
            bos_token=bos,
            eos_token=eos,
        )
        override_text = "__ACTUATOR_OVERRIDE_SYSTEM__"
        rendered_override = tmpl.render(
            messages=[
                {"role": "system", "content": override_text},
                {"role": "user", "content": "Hello"},
            ],
            add_generation_prompt=True,
            bos_token=bos,
            eos_token=eos,
        )
    except (TemplateError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise ActuatorRefusal(
            (
                f"Baked chat_template verification failed for {target_file}: {exc}. Original "
                f"{target_file.name} was not modified."
            )
        ) from None
    ok = (
        cleaned_prompt in rendered_default
        and override_text in rendered_override
        and cleaned_prompt not in rendered_override
    )
    return ok, rendered_default


def bake_system_prompt_into_chat_template(
    model_dir: str | Path,
    residual_prompt: str,
    *,
    backup: bool = True,
    resolve_file: bool = True,
) -> dict[str, Any]:
    """Inject a default residual system prompt into ``tokenizer_config.json`` or ``chat_template.jinja``."""
    cleaned_prompt = (
        (resolve_text_or_file(residual_prompt, label="--residual-prompt") or "").strip()
        if resolve_file
        else str(residual_prompt or "").strip()
    )
    if not cleaned_prompt:
        raise ActuatorRefusal("residual_prompt must be a non-empty string.")
    target_dir = Path(model_dir).expanduser()
    if not target_dir.is_dir():
        raise ActuatorRefusal(f"Model directory not found: {target_dir}")
    cfg_path = target_dir / "tokenizer_config.json"
    if not cfg_path.is_file():
        raise ActuatorRefusal(
            f"{cfg_path} not found. Point model_dir at an exported HF/MLX model directory."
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
    existing = candidate_config.get("chat_template")
    use_sibling_jinja = existing is None and jinja_path.is_file()
    raw_jinja_bytes = jinja_path.read_bytes() if use_sibling_jinja else b""

    if use_sibling_jinja:
        try:
            primary_template = _inject_template_string(
                raw_jinja_bytes.decode("utf-8"), cleaned_prompt
            )
        except UnicodeDecodeError as exc:
            raise ActuatorRefusal(f"Could not decode {jinja_path}: {exc}") from None
    elif isinstance(existing, list):
        sel_idx = _select_list_template_index(existing, cfg_path)
        primary_template = _inject_template_string(existing[sel_idx]["template"], cleaned_prompt)
        candidate_config["chat_template"][sel_idx]["template"] = primary_template
    elif isinstance(existing, str) or existing is None:
        primary_template = _inject_template_string(existing or "", cleaned_prompt)
        candidate_config["chat_template"] = primary_template
    else:
        raise ActuatorRefusal(
            f"Unsupported chat_template type in {cfg_path}: {type(existing).__name__}"
        )

    target_file = jinja_path if use_sibling_jinja else cfg_path
    marker_ok = (
        BAKED_START_MARKER in primary_template
        and BAKED_END_MARKER in primary_template
        and json.dumps(cleaned_prompt, ensure_ascii=False) in primary_template
    )
    jinja2_roundtrip, sample_rendered = _verify_jinja2_roundtrip(
        primary_template, cleaned_prompt, candidate_config, target_file
    )
    verified = marker_ok and (jinja2_roundtrip is not False)
    if not verified:
        raise ActuatorRefusal(
            (
                f"Baked chat_template round-trip verification failed for {target_file}. "
                f"Original {target_file.name} was not modified."
            )
        )

    backup_path: Path | None = None
    if backup:
        backup_path = target_dir / f"{target_file.name}.bak"
        if not backup_path.exists():
            backup_path.write_bytes(raw_jinja_bytes if use_sibling_jinja else raw_bytes)

    if use_sibling_jinja:
        write_text_safe(target_file, primary_template)
        reloaded_str = target_file.read_text(encoding="utf-8")
    else:
        write_json_safe(target_file, candidate_config, indent=2, sort_keys=False)
        reloaded = json.loads(cfg_path.read_text(encoding="utf-8")).get("chat_template")
        reloaded_str = (
            str(reloaded[_select_list_template_index(reloaded, cfg_path)]["template"])
            if isinstance(reloaded, list)
            else str(reloaded or "")
        )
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
