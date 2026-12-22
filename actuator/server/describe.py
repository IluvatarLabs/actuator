# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Natural-language recipe drafting and validation for Studio's "Describe what you want" flow."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import yaml

from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_text
from actuator.recipes.train import GOALS

__all__ = ["draft_vibe_recipe", "save_template_yaml"]

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_YAML_FENCE_RE = re.compile(r"```(?:ya?ml)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_TEMPLATE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
MAX_TEMPLATE_BYTES = 256 * 1024
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_METHOD_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("distill", ("distill", "distillation", "teacher model", "smaller copy of", "compress from")),
    (
        "router",
        (
            "model routing",
            "model router",
            "route between models",
            "route queries",
            "cheapest model",
            "cost-quality",
            "cost quality",
            "cascade router",
            "llm router",
            "cheaper model",
            "route to",
        ),
    ),
    ("circuit_breaker", ("circuit breaker", "circuit_breaker")),
    (
        "decision",
        (
            "classifier",
            "classify",
            "classification",
            "guardrail",
            "prompt injection",
            "prompt-injection",
            "ticket triage",
            "ticket-triage",
            "triage",
            "categorize",
            "content moderation",
            "spam detection",
            "binary decision",
            "decision head",
            "decision model",
        ),
    ),
    ("circuit_breaker", ("refuse harmful", "jailbreak")),
    (
        "grpo",
        (
            "verifiable",
            "unit test",
            "pass tests",
            "grpo",
            "reinforcement",
            "reward",
            "math proof",
            "solve equations",
            "reasoning",
            "code execution",
            "rubric score",
        ),
    ),
    (
        "dpo",
        (
            "preference",
            "dpo",
            "orpo",
            "kto",
            "better than",
            "chosen",
            "rejected",
            "pairwise",
            "thumbs up",
        ),
    ),
)
_ALLOWED_TOP_KEYS = frozenset(
    {
        "run",
        "model",
        "quantization",
        "lora",
        "transform",
        "budget",
        "training",
        "eval",
        "control",
        "export",
        "report",
    }
)
_VALID_KINDS = frozenset(
    {
        *(
            g.replace("-", "_")
            for g in GOALS
            if g not in ("auto", "preference", "classifier", "sdft", "opsd")
        ),
        "dpo",
        "orpo",
        "kto",
        "grpo",
    }
)
_CUDA_ONLY_TRAINING = ("optim", "padding_free", "expandable_segments", "fp8_training")
_PREF_KINDS = ("dpo", "orpo", "kto", "simpo")


def _slugify(text: str, *, fallback: str = "custom-post-train") -> str:
    return _SLUG_RE.sub("-", text.lower()).strip("-")[:42].strip("-") or fallback


def _normalize_examples(raw: Any) -> list[dict[str, str]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ActuatorRefusal("examples must be a list of {input, output} objects.")
    cleaned: list[dict[str, str]] = []
    for item in raw[:20]:
        if not isinstance(item, Mapping):
            continue
        inp = str(item.get("input") or item.get("prompt") or item.get("question") or "").strip()
        out = str(
            item.get("output")
            or item.get("expected")
            or item.get("completion")
            or item.get("answer")
            or ""
        ).strip()
        if inp or out:
            cleaned.append({"input": inp, "output": out})
    return cleaned


def _infer_method(goal_text: str, good_criteria: str) -> str:
    combined = f"{goal_text}\n{good_criteria}".lower()
    return next((m for m, hints in _METHOD_HINTS if any(h in combined for h in hints)), "sft")


def _pop_keys(
    mapping: dict[str, Any], keys: tuple[str, ...], template: str, notes: list[str]
) -> None:
    for key in keys:
        if key in mapping:
            mapping.pop(key, None)
            notes.append(template.format(key=key))


def _select_hardware_fit(requested_model: str | None) -> dict[str, Any]:
    from actuator.recipes import hardware

    machine = hardware.detect()
    device = machine.kind
    mem_list = [round(float(g), 1) for g in machine.gpu_memory_gib]
    min_mem = min(mem_list) if mem_list else 0.0
    chosen_model = (requested_model or "").strip()

    if not chosen_model:
        try:
            catalog = [m for m in hardware._listed() if isinstance(m, dict)]
        except (OSError, ValueError):
            catalog = []
        candidates = [
            m
            for m in catalog
            if not m.get("gated")
            and isinstance(m.get("id"), str)
            and (not m.get("hardware") or device in m.get("hardware", []))
            and ("text" in (m.get("tasks") or ["text"]) or not m.get("tasks"))
        ]
        if device in ("cuda", "mps"):
            budget_gib = (
                (max(6.0, min_mem * 0.85) if min_mem > 0 else 12.0)
                if device == "cuda"
                else (max(8.0, min_mem * 0.65) if min_mem > 0 else 16.0)
            )
            fitting = [
                m for m in candidates if float(m.get("peak_memory_gib") or 999.0) <= budget_gib
            ]
            if fitting:
                chosen_model = str(
                    max(fitting, key=lambda m: float(m.get("parameters") or 0))["id"]
                )
            else:
                chosen_model = (
                    "Qwen/Qwen3-4B"
                    if min_mem >= (8.0 if device == "cuda" else 16.0)
                    else "Qwen/Qwen3-1.7B"
                )
        else:
            chosen_model = "Qwen/Qwen3-0.6B"

    if device == "cuda":
        quantization: str | None = "nf4" if (min_mem <= 0 or min_mem < 24.0) else None
        engine = "actuator"
        optim = "paged_adamw_8bit" if quantization else "adamw_torch"
        batch_size = 2 if (min_mem <= 0 or min_mem < 16.0) else 4
        fit_note = (
            f"Detected NVIDIA CUDA ({', '.join(f'{g:.0f} GB' for g in mem_list) or 'GPU'}): "
            f"selected {chosen_model} on engine '{engine}'"
            + (
                f" with {quantization} quantization."
                if quantization
                else " in full precision LoRA."
            )
        )
    elif device == "mps":
        engine = "mlx"
        quantization = "affine4"
        optim = "adamw_torch"
        batch_size = 2
        fit_note = (
            f"Detected Apple Silicon ({min_mem:.0f} GB unified memory): selected "
            f"{chosen_model} on MLX with 4-bit LoRA."
        )
    else:
        engine = "trl"
        quantization = None
        optim = "adamw_torch"
        batch_size = 1
        fit_note = (
            f"No GPU accelerator detected (CPU host): selected compact {chosen_model} on "
            f"engine '{engine}'. Training will be faster on an NVIDIA GPU or Apple Silicon "
            "Mac."
        )
    return {
        "device": device,
        "gpu_memory_gib": mem_list,
        "selected_model": chosen_model,
        "engine": engine,
        "quantization": quantization,
        "optim": optim,
        "per_device_train_batch_size": batch_size,
        "fit_note": fit_note,
    }


def _build_deterministic_recipe(
    *,
    goal_text: str,
    good_criteria: str,
    examples: list[dict[str, str]],
    data_source: str,
    method: str,
    hw: dict[str, Any],
) -> dict[str, Any]:
    run_id = _slugify(goal_text)
    effective_method = (
        "sft"
        if (data_source == "example:tiny-sft" and method in ("dpo", "orpo", "kto"))
        else method
    )
    engine = hw["engine"]
    quantization = hw["quantization"]
    is_specialist = effective_method in ("decision", "router")
    if is_specialist:
        engine = "trl" if hw["device"] in ("mps", "cpu") else "actuator"
        quantization = None
    elif hw["device"] == "mps" and effective_method not in ("sft", "dpo", "orpo", "grpo"):
        engine = "trl"
        quantization = None

    combined = f"{goal_text} {good_criteria}".lower()
    has_data = bool(data_source and data_source != "generate")
    transform: dict[str, Any] = {"kind": effective_method}
    if effective_method == "grpo":
        env_spec = (
            "env:json-schema"
            if ("json" in combined or "structured" in combined)
            else "env:math-verify"
        )
        if data_source.startswith(("env:", "vf:", "harbor:")):
            transform["environment"] = data_source
        else:
            if has_data:
                transform["dataset"] = data_source
            transform["environment"] = env_spec
    elif effective_method == "distill":
        transform.update(
            {
                "dataset": data_source if has_data else "example:tiny-sft",
                "teacher_model": hw["selected_model"],
                "temperature": 2.0,
            }
        )
    elif effective_method == "circuit_breaker":
        if has_data:
            transform["dataset"] = data_source
    elif effective_method in _PREF_KINDS:
        transform["dataset"] = data_source if has_data else "HuggingFaceH4/ultrafeedback_binarized"
    else:
        transform["dataset"] = data_source if has_data else "example:tiny-sft"

    lr = 1e-3 if is_specialist else (5e-5 if effective_method in ("dpo", "orpo", "grpo") else 2e-4)
    training: dict[str, Any] = {
        "engine": engine,
        "learning_rate": lr,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.05,
        "weight_decay": 0.01,
        "max_length": 2048,
        "per_device_train_batch_size": hw["per_device_train_batch_size"],
        "gradient_accumulation_steps": max(1, 8 // int(hw["per_device_train_batch_size"])),
        "gradient_checkpointing": not is_specialist,
        "save_steps": 100,
        "save_total_limit": 2,
    }
    if hw["device"] == "cuda" and not is_specialist:
        training.update(
            {
                "optim": hw["optim"],
                "expandable_segments": True,
                **({"padding_free": True} if effective_method == "sft" else {}),
            }
        )
    elif hw["device"] == "mps" and effective_method == "sft":
        training["assistant_only_loss"] = True

    recipe: dict[str, Any] = {
        "run": {"id": run_id, "seed": 42},
        "model": hw["selected_model"],
        "transform": transform,
        "budget": {"epochs": 2 if len(examples) <= 5 else 1},
        "training": training,
        "eval": {
            "mode": "fast",
            "heldout_fraction": 0.1,
            "generation_samples": 0 if is_specialist else 8,
            "strict_gate": False,
        },
        "export": {"format": "adapter"},
        "report": f"runs/{run_id}/",
    }
    if not is_specialist:
        recipe["lora"] = {"r": 16, "alpha": 16, "dropout": 0.0, "targets": "all-linear"}
        if engine != "mlx":
            recipe["control"] = {"safety": {"nan_guard": True, "zclip": True}}
    if quantization:
        recipe["quantization"] = quantization
    return recipe


def _draft_via_assistant(
    *,
    assistant_provider: str,
    goal_text: str,
    good_criteria: str,
    examples: list[dict[str, str]],
    data_source: str,
    hw: dict[str, Any],
    base_recipe: dict[str, Any],
    allow_unisolated_cli: bool,
    complete_fn: Callable[..., str] | None,
) -> tuple[dict[str, Any] | None, str | None]:
    example_lines = "\n".join(
        f"- Input: {ex['input']}\n  Expected: {ex['output']}" for ex in examples[:5]
    )
    prompt = (
        "You are drafting an Actuator post-training YAML recipe for a user.\nReturn ONLY valid YAML (no prose) matching Actuator's schema.\n\n"
        f"User goal: {goal_text}\nGood answer criteria: {good_criteria or '(not specified)'}\n"
        f"Data source preference: {data_source or 'generate'}\nDetected hardware: {hw['fit_note']}\n"
        f"Seed examples:\n{example_lines or '(none)'}\n\n"
        "Start from this valid baseline YAML and refine transform.kind, budget, training, lora, eval, or model ONLY where warranted by the goal and hardware:\n"
        f"```yaml\n{yaml.safe_dump(base_recipe, sort_keys=False)}```\n"
    )
    sys_prompt = "Draft valid, minimal Actuator YAML recipes. Output YAML only."
    try:
        from actuator.eval.providers import parse_provider_spec, validate_provider_url

        if assistant_provider and (complete_fn is None or assistant_provider != "assistant"):
            parsed_provider = parse_provider_spec(assistant_provider)
            if parsed_provider.kind in ("ollama", "vllm", "anthropic", "openai_compat"):
                validate_provider_url(parsed_provider.base_url, allow_loopback=True)
        if complete_fn is not None:
            raw = complete_fn(
                assistant_provider,
                prompt,
                system_prompt=sys_prompt,
                temperature=0.0,
                max_tokens=1024,
            )
        else:
            from actuator.eval.providers import complete_text

            raw = complete_text(
                assistant_provider,
                prompt,
                system_prompt=sys_prompt,
                temperature=0.0,
                max_tokens=1024,
                emit_notice=False,
                required_capability="generation",
                allow_unisolated_cli=allow_unisolated_cli,
            )
    except ActuatorRefusal:
        raise
    except Exception as exc:
        return None, f"Assistant provider unavailable ({exc}); drafted deterministically instead."

    match = _YAML_FENCE_RE.search(raw or "")
    cleaned = match.group(1).strip() if match else (raw or "").strip()
    try:
        parsed = yaml.safe_load(cleaned)
    except yaml.YAMLError as exc:
        return (
            None,
            f"Assistant output was not valid YAML ({exc}); fell back to deterministic draft.",
        )
    if not isinstance(parsed, dict):
        return None, "Assistant output was not a YAML mapping; fell back to deterministic draft."
    return parsed, None


def _validate_recipe_dict(
    doc: dict[str, Any], hw: dict[str, Any]
) -> tuple[bool, list[str], list[str]]:
    from actuator.recipes import compat
    from actuator.recipes.hardware import hardware_recipe_refusal
    from actuator.recipes.pipeline import validate_document
    from actuator.recipes.schema import parse_recipe

    errors = []
    warnings = []
    tf_kind = (
        str((doc.get("transform") or {}).get("kind") or "").strip().lower()
        if isinstance(doc.get("transform"), Mapping)
        else ""
    )
    try:
        recipe = parse_recipe(doc, source="<describe-draft.yaml>")
    except Exception as exc:
        if tf_kind in ("decision", "router") and "transform.kind" in str(exc):
            try:
                recipe = parse_recipe(
                    {**doc, "transform": {**(doc.get("transform") or {}), "kind": "sft"}},
                    source="<describe-draft.yaml>",
                )
            except Exception as shadow_exc:
                return False, [str(shadow_exc)], warnings
        else:
            return False, [str(exc)], warnings

    try:
        _, report = validate_document(recipe)
        if report is not None:
            warnings.extend(str(w) for w in getattr(report, "warnings", ()))
            if not getattr(report, "ok", True):
                errors.extend(str(e) for e in getattr(report, "errors", ()))
    except Exception as exc:
        errors.append(str(exc))
    try:
        hw_refusal = hardware_recipe_refusal(recipe)
        if hw_refusal is not None:
            errors.append(str(hw_refusal))
    except Exception as exc:
        errors.append(str(exc))
    validate_compat = getattr(compat, "validate_recipe_compatibility", None)
    if callable(validate_compat):
        try:
            compat_report = validate_compat(recipe, host_kind=hw["device"])
            errors.extend(str(f.message) for f in getattr(compat_report, "blocking", ()))
            warnings.extend(
                msg
                for f in getattr(compat_report, "warnings", ())
                if (msg := str(f.message)) not in warnings
            )
        except Exception as exc:
            warnings.append(f"Compatibility check note: {exc}")
    return len(errors) == 0, errors, warnings


def _repair_hardware(
    repaired: dict[str, Any], training: dict[str, Any], hw: dict[str, Any], notes: list[str]
) -> None:
    engine = str(training.get("engine") or "").strip().lower()
    if hw["device"] == "mps":
        if engine not in ("mlx", "trl"):
            training["engine"] = "mlx"
            notes.append("Switched training.engine to 'mlx' for Apple Silicon.")
        if repaired.get("quantization") in ("nf4", "fp4", "nvfp4", "mxfp4", "mxfp8"):
            repaired["quantization"] = "affine4"
            notes.append("Replaced CUDA quantization with 'affine4' for Apple Silicon MLX.")
        _pop_keys(
            training,
            _CUDA_ONLY_TRAINING,
            "Removed CUDA-only training.{key} for Apple Silicon.",
            notes,
        )
        if training.get("engine") == "mlx" and "control" in repaired:
            repaired.pop("control", None)
            notes.append("Removed PyTorch control section for Apple Silicon MLX engine.")
    elif hw["device"] == "cpu":
        if engine not in ("trl", "actuator"):
            training["engine"] = "trl"
            notes.append("Switched training.engine to 'trl' for CPU host.")
        if repaired.get("quantization") is not None:
            repaired.pop("quantization", None)
            notes.append("Cleared GPU quantization on CPU host.")
        _pop_keys(
            training, _CUDA_ONLY_TRAINING, "Removed GPU-only training.{key} on CPU host.", notes
        )
    else:
        if engine not in ("actuator", "trl", "unsloth"):
            training["engine"] = "actuator"
            notes.append("Set training.engine to 'actuator' for NVIDIA CUDA.")
        if repaired.get("quantization") == "affine4":
            repaired["quantization"] = "nf4"
            notes.append("Replaced MLX 'affine4' quantization with CUDA 'nf4'.")


def _repair_transform(
    repaired: dict[str, Any],
    transform: dict[str, Any],
    training: dict[str, Any],
    fallback: dict[str, Any],
    hw: dict[str, Any],
    notes: list[str],
) -> None:
    if transform.get("kind") == "circuit-breaker":
        transform["kind"] = "circuit_breaker"
        notes.append("Normalized transform.kind from 'circuit-breaker' to 'circuit_breaker'.")
    if transform.get("kind") not in _VALID_KINDS:
        transform["kind"] = fallback["transform"]["kind"]
        notes.append(f"Reset transform.kind to '{transform['kind']}'.")

    kind = transform["kind"]
    if (
        hw["device"] == "mps"
        and training.get("engine") == "mlx"
        and kind not in ("sft", "dpo", "orpo", "grpo")
    ):
        training["engine"] = "trl"
        repaired.pop("quantization", None) if repaired.get("quantization") == "affine4" else None
        notes.append(f"Switched training.engine to 'trl' for {kind} on Apple Silicon.")
    if repaired.get("quantization") == "affine4" and training.get("engine") != "mlx":
        repaired.pop("quantization", None)
        notes.append("Removed MLX-only quantization 'affine4' for non-MLX engine.")

    if kind == "grpo":
        raw_ds = transform.get("dataset")
        if raw_ds == "env:gsm8k" or (isinstance(raw_ds, str) and raw_ds.startswith("env:")):
            transform.pop("dataset", None)
            transform.setdefault("environment", "env:math-verify")
            notes.append(
                "Replaced invalid GRPO dataset with transform.environment: 'env:math-verify'."
            )
        raw_r = transform.get("reward")
        if raw_r in ("format:json", "exact_match"):
            transform.pop("reward", None)
            transform.setdefault(
                "environment", "env:json-schema" if raw_r == "format:json" else "env:math-verify"
            )
            notes.append(
                (
                    f"Replaced invalid GRPO reward {raw_r!r} with transform.environment: "
                    f"{transform['environment']!r}."
                )
            )
        if not transform.get("environment") and not transform.get("reward"):
            transform["environment"] = fallback["transform"].get("environment") or "env:math-verify"
            notes.append(f"Added default GRPO environment {transform['environment']!r}.")
    else:
        _pop_keys(
            transform,
            ("environment", "tools"),
            "Removed transform.{key} (applies to grpo only).",
            notes,
        )
        if kind != "distill" and "reward" in transform:
            transform.pop("reward", None)
            notes.append("Removed transform.reward (applies to grpo/distill only).")

    if kind == "distill":
        if "teacher" in transform:
            old_t = transform.pop("teacher")
            if isinstance(old_t, str) and old_t.strip() and not transform.get("teacher_model"):
                transform["teacher_model"] = old_t.strip()
            notes.append("Converted transform.teacher to transform.teacher_model.")
        if not transform.get("teacher_model"):
            transform["teacher_model"] = repaired["model"]
            notes.append("Added placeholder transform.teacher_model for distillation.")
        if transform.get("temperature") is None:
            transform["temperature"] = 2.0
            notes.append("Set default transform.temperature=2.0 for distillation.")
    else:
        _pop_keys(
            transform,
            ("teacher", "teacher_model", "temperature"),
            "Removed transform.{key} (applies to distill only).",
            notes,
        )

    if (
        not transform.get("dataset")
        and not transform.get("environment")
        and kind not in ("abliterate", "circuit_breaker")
        and fallback["transform"].get("dataset")
    ):
        transform["dataset"] = fallback["transform"]["dataset"]
        notes.append("Set transform.dataset placeholder.")
    if kind in _PREF_KINDS and transform.get("dataset") == "example:tiny-sft":
        transform["kind"] = "sft"
        notes.append("Aligned transform.kind to 'sft' to match example:tiny-sft row format.")
    if transform["kind"] in ("decision", "router"):
        repaired.pop("lora", None)
        repaired.pop("control", None)
        if repaired.pop("quantization", None) is not None:
            notes.append(
                f"Cleared base quantization for frozen-backbone {transform['kind']} specialist."
            )
    if transform["kind"] != "sft":
        _pop_keys(
            training,
            ("padding_free", "assistant_only_loss", "packing"),
            "Removed training.{key} (applies to SFT only).",
            notes,
        )


def _repair_recipe_dict(
    doc: dict[str, Any], fallback: dict[str, Any], hw: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    repaired = dict(doc)
    notes = []
    _pop_keys(
        repaired,
        tuple(k for k in repaired if k not in _ALLOWED_TOP_KEYS),
        "Removed unsupported top-level key '{key}'.",
        notes,
    )
    for section in ("run", "transform", "budget", "training", "eval", "export"):
        if not isinstance(repaired.get(section), dict):
            repaired[section] = dict(fallback[section])
            notes.append(f"Restored missing or invalid '{section}' section.")
    if not isinstance(repaired.get("model"), str) or not str(repaired.get("model")).strip():
        repaired["model"] = fallback["model"]
        notes.append(f"Set starting model to hardware-matched '{fallback['model']}'.")
    if not isinstance(repaired.get("report"), str) or not str(repaired.get("report")).strip():
        repaired["report"] = fallback["report"]
        notes.append("Set default report folder.")

    training = dict(repaired["training"])
    transform = dict(repaired["transform"])
    _repair_hardware(repaired, training, hw, notes)
    _repair_transform(repaired, transform, training, fallback, hw, notes)
    repaired["training"], repaired["transform"] = training, transform

    budget = dict(repaired["budget"])
    ev = dict(repaired["eval"])
    if "max_steps" in budget:
        raw_max = budget.pop("max_steps")
        if (
            budget.get("steps") is None
            and budget.get("epochs") is None
            and isinstance(raw_max, int)
            and not isinstance(raw_max, bool)
            and raw_max > 0
        ):
            budget["steps"] = raw_max
        notes.append("Converted budget.max_steps to budget.steps.")
    if budget.get("steps") is not None and budget.get("epochs") is not None:
        budget.pop("epochs", None)
        notes.append("Removed conflicting budget.epochs because budget.steps is already set.")
    if budget.get("epochs") is None and budget.get("steps") is None:
        budget["epochs"] = 1
        notes.append("Set budget.epochs=1.")
    if ev.get("mode") not in ("fast", "strict", "none"):
        ev["mode"] = "fast"
        notes.append("Reset eval.mode to 'fast'.")
    if transform["kind"] == "circuit_breaker" and ev.get("mode") == "strict":
        ev["mode"] = "fast"
        notes.append("Switched eval.mode from 'strict' to 'fast' for circuit_breaker.")
    repaired["budget"], repaired["eval"] = budget, ev
    return repaired, notes


def draft_vibe_recipe(
    intake: Mapping[str, Any], *, complete_fn: Callable[..., str] | None = None
) -> dict[str, Any]:
    """Draft, validate, and (if needed) repair an editable Actuator YAML recipe from plain-English intake."""
    if not isinstance(intake, Mapping):
        raise ActuatorRefusal("Describe intake must be a JSON object.")
    goal_text = str(intake.get("goal_text") or "").strip()
    if not goal_text:
        raise ActuatorRefusal("Describe what you want the model to change (goal_text is required).")

    good_criteria = str(intake.get("good_criteria") or "").strip()
    examples = _normalize_examples(intake.get("examples"))
    data_source = str(intake.get("data_source") or "").strip() or "generate"
    hw = _select_hardware_fit(str(intake.get("model") or "").strip() or None)
    inferred_method = _infer_method(goal_text, good_criteria)
    deterministic = _build_deterministic_recipe(
        goal_text=goal_text,
        good_criteria=good_criteria,
        examples=examples,
        data_source=data_source,
        method=inferred_method,
        hw=hw,
    )

    warnings: list[str] = []
    repairs_applied: list[str] = []
    draft_source = "deterministic"
    candidate = deterministic
    assistant_provider = str(intake.get("assistant_provider") or "").strip() or None
    if assistant_provider or complete_fn is not None:
        assisted, note = _draft_via_assistant(
            assistant_provider=assistant_provider or "assistant",
            goal_text=goal_text,
            good_criteria=good_criteria,
            examples=examples,
            data_source=data_source,
            hw=hw,
            base_recipe=deterministic,
            allow_unisolated_cli=bool(intake.get("allow_unisolated_cli", False)),
            complete_fn=complete_fn,
        )
        if assisted is not None:
            candidate = assisted
            draft_source = "assistant"
        elif note:
            warnings.append(note)

    valid, errors, val_warnings = _validate_recipe_dict(candidate, hw)
    warnings.extend(w for w in val_warnings if w not in warnings)
    if not valid:
        repaired, repair_notes = _repair_recipe_dict(candidate, deterministic, hw)
        repairs_applied.extend(repair_notes)
        valid, errors, val_warnings = _validate_recipe_dict(repaired, hw)
        warnings.extend(w for w in val_warnings if w not in warnings)
        if valid:
            candidate = repaired
        else:
            fb_valid, fb_errors, fb_warnings = _validate_recipe_dict(deterministic, hw)
            if fb_valid:
                candidate = deterministic
                valid = True
                errors = []
                repairs_applied.append(
                    (
                        "Replaced unrepairable draft fields with Actuator's validated "
                        "hardware-matched baseline."
                    )
                )
                warnings.extend(w for w in fb_warnings if w not in warnings)
            else:
                errors = fb_errors

    if data_source == "generate":
        warnings.append(
            (
                "No existing dataset was attached: review the data plan below and approve "
                "dataset generation (or attach your own JSONL/CSV) before starting training."
            )
        )
        if len(examples) < 3:
            warnings.append(
                (
                    "Adding 3-5 concrete input/output examples improves synthetic data "
                    "quality and gives you a stronger held-out check."
                )
            )

    kind = candidate.get("transform", {}).get("kind", inferred_method)
    data_plan = (
        {
            "needed": True,
            "mode": "synthetic_from_concept",
            "method": kind,
            "target_training_rows": 200,
            "heldout_golden_rows": 40,
            "seed_examples_count": len(examples),
            "good_criteria": good_criteria
            or "Accurate, concise, and faithful to the seed examples.",
            "suggested_steps": [
                "Build a 40-row held-out golden evaluation set first (never trained on).",
                "Preview 5 generated training rows before generating the full 200-row dataset.",
                "Review and mark golden/rejected rows in Studio Examples before training.",
            ],
        }
        if data_source == "generate"
        else None
    )
    approval_steps = [
        {
            "id": "review_recipe",
            "title": "Review editable YAML recipe",
            "detail": f"Model {candidate.get('model')} using {kind}.",
            "requires_approval": True,
            "status": "ready_for_review",
        },
        {
            "id": "prepare_data",
            "title": "Generate or attach training data"
            if data_source == "generate"
            else "Verify training dataset",
            "detail": "Preview and approve synthetic data generation before any rows are written."
            if data_source == "generate"
            else f"Use dataset {data_source} with automatic held-out split.",
            "requires_approval": True,
            "status": "pending_approval",
        },
        {
            "id": "download_and_train",
            "title": "Download model weights & start training",
            "detail": "Nothing downloads or trains until you click Start Training in Setup.",
            "requires_approval": True,
            "status": "pending_approval",
        },
        {
            "id": "paired_verdict",
            "title": "Inspect paired Verdict before export",
            "detail": (
                "Compare before vs. after on held-out examples and export only if it improves."
            ),
            "requires_approval": True,
            "status": "pending_approval",
        },
    ]
    return {
        "recipe_yaml": yaml.safe_dump(candidate, sort_keys=False),
        "valid": valid,
        "errors": errors,
        "warnings": warnings,
        "repairs_applied": repairs_applied,
        "hardware_fit": {
            "device": hw["device"],
            "gpu_memory_gib": hw["gpu_memory_gib"],
            "selected_model": candidate.get("model"),
            "engine": candidate.get("training", {}).get("engine"),
            "quantization": candidate.get("quantization"),
            "fit_note": hw["fit_note"],
        },
        "data_plan": data_plan,
        "approval_steps": approval_steps,
        "draft_source": draft_source,
        "setup_draft": {
            "project": _slugify(goal_text).replace("-", " ").title()[:60],
            "model": candidate.get("model"),
            "goal": kind,
            "dataset": candidate.get("transform", {}).get("environment")
            or (None if data_source == "generate" else data_source),
            "quantization": candidate.get("quantization"),
            "epochs": candidate.get("budget", {}).get("epochs"),
            "steps": candidate.get("budget", {}).get("steps"),
            "lora_r": (candidate.get("lora") or {}).get("r"),
            "examples": examples,
        },
    }


def save_template_yaml(root: Path | str, name: str, recipe_yaml: str) -> dict[str, Any]:
    """Save a user-approved YAML recipe template strictly inside ``<root>/templates/<name>.yaml``."""
    if not isinstance(name, str) or not _TEMPLATE_NAME_RE.fullmatch(name.strip()):
        raise ActuatorRefusal(
            "Template name must be 1-64 letters, digits, hyphens, or underscores.",
            code="invalid_template_name",
        )
    safe_name = name.strip()
    if safe_name.split(".", 1)[0].upper() in _WINDOWS_RESERVED_NAMES:
        raise ActuatorRefusal(
            f"Template name {safe_name!r} is a reserved system filename and cannot be used.",
            code="invalid_template_name",
        )
    if not isinstance(recipe_yaml, str) or not recipe_yaml.strip():
        raise ActuatorRefusal("recipe_yaml must be a non-empty YAML string.")
    encoded_text = recipe_yaml.rstrip() + "\n"
    if len(encoded_text.encode("utf-8")) > MAX_TEMPLATE_BYTES:
        raise ActuatorRefusal(
            f"Template YAML exceeds the {MAX_TEMPLATE_BYTES // 1024} KiB size limit.",
            code="payload_too_large",
        )
    try:
        parsed = yaml.safe_load(recipe_yaml)
    except yaml.YAMLError as exc:
        raise ActuatorRefusal(f"Invalid YAML syntax: {exc}") from None
    if not isinstance(parsed, dict):
        raise ActuatorRefusal("Template YAML must be a top-level mapping.")

    from actuator.recipes.schema import parse_recipe
    from actuator.recipes.stages import (
        is_pipeline_document,
        is_stages_pipeline_document,
        load_pipeline_document,
    )

    try:
        if is_pipeline_document(parsed) or is_stages_pipeline_document(parsed):
            load_pipeline_document(parsed, source=f"{safe_name}.yaml")
        else:
            parse_recipe(parsed, source=f"{safe_name}.yaml")
    except ActuatorRefusal:
        raise
    except Exception as exc:
        raise ActuatorRefusal(f"Invalid Actuator recipe template: {exc}") from None

    base_root = Path(root).resolve()
    templates_dir = base_root / "templates"
    if templates_dir.is_symlink():
        raise ActuatorRefusal("Templates folder cannot be a symbolic link.")
    templates_dir.mkdir(parents=True, exist_ok=True)
    resolved_dir = templates_dir.resolve()
    if not resolved_dir.is_relative_to(base_root):
        raise ActuatorRefusal("Templates folder escaped the server's data directory.")
    dest = resolved_dir / f"{safe_name}.yaml"
    if dest.is_symlink():
        raise ActuatorRefusal(f"Template {safe_name!r} cannot be a symbolic link.")
    resolved_dest = dest.resolve(strict=False)
    if not resolved_dest.is_relative_to(resolved_dir) or resolved_dest.parent != resolved_dir:
        raise ActuatorRefusal("Template path escaped the templates directory.")
    atomic_write_text(resolved_dest, encoded_text)
    return {"name": safe_name, "path": str(resolved_dest)}
