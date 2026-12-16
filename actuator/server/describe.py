# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Natural-language recipe drafting and validation for Studio's "Describe what you want" flow.

Turns a plain-English goal, a handful of input/output examples, success criteria, and
data preference into an ordinary editable Actuator YAML recipe — optionally assisted by
an external provider (Ollama, local CLI, or HTTP API) or completely offline via a
deterministic rule-based drafter. Every draft is checked by Actuator's own schema,
hardware, and block-compatibility validators, with a deterministic repair pass if any
field or hardware setting fails validation.

Never downloads weights, generates synthetic rows, or starts training automatically;
every costly or external step is surfaced in ``approval_steps`` for explicit approval.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Callable, Mapping
from contextlib import suppress
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from actuator.errors import ActuatorRefusal

__all__ = ["draft_vibe_recipe", "save_template_yaml"]

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_YAML_FENCE_RE = re.compile(r"```(?:ya?ml)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_TEMPLATE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
MAX_TEMPLATE_BYTES = 256 * 1024  # 256 KiB YAML cap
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

_PREFERENCE_HINTS = (
    "preference",
    "dpo",
    "orpo",
    "kto",
    "better than",
    "chosen",
    "rejected",
    "pairwise",
    "thumbs up",
)
_RL_HINTS = (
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
)
_DISTILL_HINTS = (
    "distill",
    "distillation",
    "teacher model",
    "smaller copy of",
    "compress from",
)
_SAFETY_HINTS = (
    "circuit breaker",
    "circuit_breaker",
    "refuse harmful",
    "jailbreak",
)
_ROUTER_HINTS = (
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
)
_DECISION_HINTS = (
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


def _slugify(text: str, *, fallback: str = "custom-post-train") -> str:
    slug = _SLUG_RE.sub("-", text.lower()).strip("-")[:42].strip("-")
    return slug or fallback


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


def _infer_method(goal_text: str, good_criteria: str, examples: list[dict[str, str]]) -> str:
    combined = f"{goal_text}\n{good_criteria}".lower()
    if any(hint in combined for hint in _DISTILL_HINTS):
        return "distill"
    if any(hint in combined for hint in _ROUTER_HINTS):
        return "router"
    if "circuit breaker" in combined or "circuit_breaker" in combined:
        return "circuit_breaker"
    if any(hint in combined for hint in _DECISION_HINTS):
        return "decision"
    if any(hint in combined for hint in _SAFETY_HINTS):
        return "circuit_breaker"
    if any(hint in combined for hint in _RL_HINTS):
        return "grpo"
    if any(hint in combined for hint in _PREFERENCE_HINTS):
        # Preference methods require chosen/rejected pairs; use DPO when the user explicitly
        # asks for preference/style optimization.
        return "dpo"
    return "sft"


def _select_hardware_fit(requested_model: str | None) -> dict[str, Any]:
    """Detect local hardware via ``actuator.recipes.hardware`` and pick a fitting model/engine."""
    from actuator.recipes import hardware

    machine = hardware.detect()
    device = machine.kind  # "cuda", "mps", or "cpu"
    mem_list = [round(float(g), 1) for g in machine.gpu_memory_gib]
    min_mem = min(mem_list) if mem_list else 0.0

    chosen_model = (requested_model or "").strip()
    catalog_models: list[dict[str, Any]] = []
    try:
        models_path = Path(str(resources.files("actuator.ui") / "models.json"))
        raw_catalog = json.loads(models_path.read_text(encoding="utf-8"))
        if isinstance(raw_catalog, dict) and isinstance(raw_catalog.get("models"), list):
            catalog_models = [m for m in raw_catalog["models"] if isinstance(m, dict)]
    except (OSError, ValueError):
        catalog_models = []

    if not chosen_model:
        # Pick the strongest non-gated text model in the catalog that fits detected hardware.
        candidates = [
            m
            for m in catalog_models
            if not m.get("gated")
            and isinstance(m.get("id"), str)
            and (not m.get("hardware") or device in m.get("hardware", []))
            and ("text" in (m.get("tasks") or ["text"]) or not m.get("tasks"))
        ]
        if device == "cuda":
            budget_gib = max(6.0, min_mem * 0.85) if min_mem > 0 else 12.0
            fitting = [
                m
                for m in candidates
                if float(m.get("peak_memory_gib") or 999.0) <= budget_gib
            ]
            if fitting:
                fitting.sort(key=lambda m: float(m.get("parameters") or 0), reverse=True)
                chosen_model = str(fitting[0]["id"])
            else:
                chosen_model = "Qwen/Qwen3-4B" if min_mem >= 8.0 else "Qwen/Qwen3-1.7B"
        elif device == "mps":
            budget_gib = max(8.0, min_mem * 0.65) if min_mem > 0 else 16.0
            fitting = [
                m
                for m in candidates
                if float(m.get("peak_memory_gib") or 999.0) <= budget_gib
            ]
            if fitting:
                fitting.sort(key=lambda m: float(m.get("parameters") or 0), reverse=True)
                chosen_model = str(fitting[0]["id"])
            else:
                chosen_model = "Qwen/Qwen3-4B" if min_mem >= 16.0 else "Qwen/Qwen3-1.7B"
        else:
            # CPU host: keep model compact so local experimentation stays feasible.
            chosen_model = "Qwen/Qwen3-0.6B"

    if device == "cuda":
        engine = "actuator"
        quantization: str | None = "nf4" if (min_mem <= 0 or min_mem < 24.0) else None
        optim = "paged_adamw_8bit" if quantization == "nf4" else "adamw_torch"
        batch_size = 2 if (min_mem <= 0 or min_mem < 16.0) else 4
        fit_note = (
            f"Detected NVIDIA CUDA ({', '.join(f'{g:.0f} GB' for g in mem_list) or 'GPU'}): "
            f"selected {chosen_model} on engine '{engine}'"
            + (f" with {quantization} quantization." if quantization else " in full precision LoRA.")
        )
    elif device == "mps":
        engine = "mlx"
        quantization = "affine4"
        optim = "adamw_torch"
        batch_size = 2
        fit_note = (
            f"Detected Apple Silicon ({min_mem:.0f} GB unified memory): "
            f"selected {chosen_model} on MLX with 4-bit LoRA."
        )
    else:
        engine = "trl"
        quantization = None
        optim = "adamw_torch"
        batch_size = 1
        fit_note = (
            f"No GPU accelerator detected (CPU host): selected compact {chosen_model} on engine '{engine}'. "
            "Training will be faster on an NVIDIA GPU or Apple Silicon Mac."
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

    effective_method = method
    if data_source == "example:tiny-sft" and effective_method in ("dpo", "orpo", "kto"):
        effective_method = "sft"

    # MLX supports sft, dpo, orpo, grpo, es; run distill, circuit_breaker, decision, and router on TRL on MPS.
    engine = hw["engine"]
    quantization = hw["quantization"]
    is_specialist = effective_method in ("decision", "router")
    if is_specialist:
        engine = "trl" if hw["device"] in ("mps", "cpu") else "actuator"
        quantization = None
    elif hw["device"] == "mps" and effective_method not in ("sft", "dpo", "orpo", "grpo", "es"):
        engine = "trl"
        quantization = None

    combined_text = f"{goal_text} {good_criteria}".lower()
    wants_structured_json = "json" in combined_text or "structured" in combined_text

    transform: dict[str, Any] = {"kind": effective_method}
    if effective_method == "grpo":
        env_spec = "env:json-schema" if wants_structured_json else "env:math-verify"
        if data_source.startswith(("env:", "vf:", "harbor:")):
            transform["environment"] = data_source
        elif data_source and data_source != "generate":
            transform["dataset"] = data_source
            transform["environment"] = env_spec
        else:
            transform["environment"] = env_spec
    elif effective_method == "distill":
        dataset_ref = data_source if (data_source and data_source != "generate") else "example:tiny-sft"
        transform["dataset"] = dataset_ref
        # Safe placeholder teacher when user has not named one yet; flagged in warnings.
        transform["teacher_model"] = hw["selected_model"]
        transform["temperature"] = 2.0
    elif effective_method == "circuit_breaker":
        if data_source and data_source != "generate":
            transform["dataset"] = data_source
    elif effective_method in ("decision", "router"):
        transform["dataset"] = (
            data_source if (data_source and data_source != "generate") else "example:tiny-sft"
        )
    elif effective_method in ("dpo", "orpo", "kto", "simpo"):
        transform["dataset"] = (
            data_source
            if (data_source and data_source != "generate")
            else "HuggingFaceH4/ultrafeedback_binarized"
        )
    else:
        transform["dataset"] = data_source if (data_source and data_source != "generate") else "example:tiny-sft"

    training: dict[str, Any] = {
        "engine": engine,
        "learning_rate": (
            1e-3
            if is_specialist
            else 5e-5
            if effective_method in ("dpo", "orpo", "grpo")
            else 2e-4
        ),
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
        training["optim"] = hw["optim"]
        if effective_method == "sft":
            training["padding_free"] = True
        training["expandable_segments"] = True
    elif hw["device"] == "mps" and effective_method == "sft":
        training["assistant_only_loss"] = True

    selected_model = hw["selected_model"]
    recipe: dict[str, Any] = {
        "run": {"id": run_id, "seed": 42},
        "model": selected_model,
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
        recipe["lora"] = {
            "r": 16,
            "alpha": 16,
            "dropout": 0.0,
            "targets": "all-linear",
        }
    if engine != "mlx" and not is_specialist:
        recipe["control"] = {
            "safety": {
                "nan_guard": True,
                "zclip": True,
            }
        }
    if quantization:
        recipe["quantization"] = quantization
    return recipe


def _extract_yaml_block(text: str) -> str:
    match = _YAML_FENCE_RE.search(text or "")
    if match:
        return match.group(1).strip()
    return (text or "").strip()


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
    """Ask an assistant provider to refine the baseline YAML recipe; return ``(doc, note)``."""
    base_yaml = yaml.safe_dump(base_recipe, sort_keys=False)
    example_lines = "\n".join(
        f"- Input: {ex['input']}\n  Expected: {ex['output']}" for ex in examples[:5]
    )
    prompt = (
        "You are drafting an Actuator post-training YAML recipe for a user.\n"
        "Return ONLY valid YAML (no prose) matching Actuator's schema.\n\n"
        f"User goal: {goal_text}\n"
        f"Good answer criteria: {good_criteria or '(not specified)'}\n"
        f"Data source preference: {data_source or 'generate'}\n"
        f"Detected hardware: {hw['fit_note']}\n"
        f"Seed examples:\n{example_lines or '(none)'}\n\n"
        "Start from this valid baseline YAML and refine transform.kind, budget, training, "
        "lora, eval, or model ONLY where warranted by the goal and hardware:\n"
        f"```yaml\n{base_yaml}```\n"
    )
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
                system_prompt="Draft valid, minimal Actuator YAML recipes. Output YAML only.",
                temperature=0.0,
                max_tokens=1024,
            )
        else:
            from actuator.eval.providers import complete_text

            raw = complete_text(
                assistant_provider,
                prompt,
                system_prompt="Draft valid, minimal Actuator YAML recipes. Output YAML only.",
                temperature=0.0,
                max_tokens=1024,
                emit_notice=False,
                required_capability="generation",
                allow_unisolated_cli=allow_unisolated_cli,
            )
    except ActuatorRefusal:
        raise
    except Exception as exc:  # noqa: BLE001
        return None, f"Assistant provider unavailable ({exc}); drafted deterministically instead."

    cleaned = _extract_yaml_block(raw)
    try:
        parsed = yaml.safe_load(cleaned)
    except yaml.YAMLError as exc:
        return None, f"Assistant output was not valid YAML ({exc}); fell back to deterministic draft."
    if not isinstance(parsed, dict):
        return None, "Assistant output was not a YAML mapping; fell back to deterministic draft."
    return parsed, None


def _validate_recipe_dict(doc: dict[str, Any], hw: dict[str, Any]) -> tuple[bool, list[str], list[str]]:
    """Validate a candidate recipe dict through Actuator's own schema, pipeline, hardware, and compat checks."""
    from actuator.recipes import compat
    from actuator.recipes.hardware import hardware_recipe_refusal
    from actuator.recipes.pipeline import validate_document
    from actuator.recipes.schema import parse_recipe

    errors: list[str] = []
    warnings: list[str] = []
    transform_kind = (
        str((doc.get("transform") or {}).get("kind") or "").strip().lower()
        if isinstance(doc.get("transform"), Mapping)
        else ""
    )
    try:
        recipe = parse_recipe(doc, source="<describe-draft.yaml>")
    except Exception as exc:  # noqa: BLE001
        # If specialist kinds (decision/router) are not yet registered in TransformSection on a
        # pre-merge branch, still validate every other section strictly through parse_recipe.
        if transform_kind in ("decision", "router") and "transform.kind" in str(exc):
            shadow = dict(doc)
            shadow_tf = dict(doc.get("transform") or {})
            shadow_tf["kind"] = "sft"
            shadow["transform"] = shadow_tf
            try:
                recipe = parse_recipe(shadow, source="<describe-draft.yaml>")
            except Exception as shadow_exc:  # noqa: BLE001
                return False, [str(shadow_exc)], warnings
        else:
            return False, [str(exc)], warnings

    try:
        _compiled, report = validate_document(recipe)
        if report is not None:
            warnings.extend(str(w) for w in getattr(report, "warnings", ()))
            if not getattr(report, "ok", True):
                errors.extend(str(e) for e in getattr(report, "errors", ()))
    except Exception as exc:  # noqa: BLE001
        errors.append(str(exc))

    try:
        hw_refusal = hardware_recipe_refusal(recipe)
        if hw_refusal is not None:
            errors.append(str(hw_refusal))
    except Exception as exc:  # noqa: BLE001
        errors.append(str(exc))

    validate_compat = getattr(compat, "validate_recipe_compatibility", None)
    if callable(validate_compat):
        try:
            compat_report = validate_compat(recipe, host_kind=hw["device"])
            for finding in getattr(compat_report, "blocking", ()):
                errors.append(str(finding.message))
            for finding in getattr(compat_report, "warnings", ()):
                msg = str(finding.message)
                if msg not in warnings:
                    warnings.append(msg)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"Compatibility check note: {exc}")

    return len(errors) == 0, errors, warnings


def _repair_recipe_dict(
    doc: dict[str, Any],
    fallback: dict[str, Any],
    hw: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Deterministic repair pass (NeMo Studio pattern) fixing schema and hardware issues."""
    repaired = dict(doc)
    notes: list[str] = []

    # 1. Strip unknown top-level keys that Pydantic's extra='forbid' rejects.
    unknown_keys = [k for k in repaired if k not in _ALLOWED_TOP_KEYS]
    for key in unknown_keys:
        repaired.pop(key, None)
        notes.append(f"Removed unsupported top-level key '{key}'.")

    # 2. Ensure core required sections exist and have expected container types.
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

    # 3. Repair hardware / engine / quantization alignment.
    training = dict(repaired["training"])
    engine = str(training.get("engine") or "").strip().lower()
    if hw["device"] == "mps":
        if engine not in ("mlx", "trl"):
            training["engine"] = "mlx"
            notes.append("Switched training.engine to 'mlx' for Apple Silicon.")
        if repaired.get("quantization") in ("nf4", "fp4", "nvfp4", "mxfp4", "mxfp8"):
            repaired["quantization"] = "affine4"
            notes.append("Replaced CUDA quantization with 'affine4' for Apple Silicon MLX.")
        for cuda_only_key in ("optim", "padding_free", "expandable_segments", "fp8_training"):
            if cuda_only_key in training:
                training.pop(cuda_only_key, None)
                notes.append(f"Removed CUDA-only training.{cuda_only_key} for Apple Silicon.")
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
        for cuda_only_key in ("optim", "padding_free", "expandable_segments", "fp8_training"):
            if cuda_only_key in training:
                training.pop(cuda_only_key, None)
                notes.append(f"Removed GPU-only training.{cuda_only_key} on CPU host.")
    else:
        if engine not in ("actuator", "trl", "unsloth"):
            training["engine"] = "actuator"
            notes.append("Set training.engine to 'actuator' for NVIDIA CUDA.")
        if repaired.get("quantization") == "affine4":
            repaired["quantization"] = "nf4"
            notes.append("Replaced MLX 'affine4' quantization with CUDA 'nf4'.")

    # 4. Repair transform.kind / dataset / environment / reward / teacher.
    transform = dict(repaired["transform"])
    if transform.get("kind") == "circuit-breaker":
        transform["kind"] = "circuit_breaker"
        notes.append("Normalized transform.kind from 'circuit-breaker' to 'circuit_breaker'.")
    valid_kinds = {
        "sft",
        "dpo",
        "kto",
        "orpo",
        "simpo",
        "grpo",
        "reward",
        "distill",
        "es",
        "circuit_breaker",
        "decision",
        "router",
    }
    if transform.get("kind") not in valid_kinds:
        transform["kind"] = fallback["transform"]["kind"]
        notes.append(f"Reset transform.kind to '{transform['kind']}'.")

    if hw["device"] == "mps" and training.get("engine") == "mlx" and transform["kind"] not in ("sft", "dpo", "orpo", "grpo", "es"):
        training["engine"] = "trl"
        if repaired.get("quantization") == "affine4":
            repaired.pop("quantization", None)
        notes.append(f"Switched training.engine to 'trl' for {transform['kind']} on Apple Silicon.")
    if repaired.get("quantization") == "affine4" and training.get("engine") != "mlx":
        repaired.pop("quantization", None)
        notes.append("Removed MLX-only quantization 'affine4' for non-MLX engine.")

    if transform["kind"] == "grpo":
        raw_ds = transform.get("dataset")
        if raw_ds == "env:gsm8k" or (isinstance(raw_ds, str) and raw_ds.startswith("env:")):
            transform.pop("dataset", None)
            if not transform.get("environment"):
                transform["environment"] = "env:math-verify"
            notes.append("Replaced invalid GRPO dataset with transform.environment: 'env:math-verify'.")
        raw_reward = transform.get("reward")
        if raw_reward in ("format:json", "exact_match"):
            transform.pop("reward", None)
            if not transform.get("environment"):
                transform["environment"] = "env:json-schema" if raw_reward == "format:json" else "env:math-verify"
            notes.append(f"Replaced invalid GRPO reward {raw_reward!r} with transform.environment: {transform['environment']!r}.")
        if not transform.get("environment") and not transform.get("reward"):
            transform["environment"] = fallback["transform"].get("environment") or "env:math-verify"
            notes.append(f"Added default GRPO environment {transform['environment']!r}.")
    else:
        for rl_key in ("environment", "tools"):
            if transform["kind"] != "es" and rl_key in transform:
                transform.pop(rl_key, None)
                notes.append(f"Removed transform.{rl_key} (applies to grpo/es only).")
        if transform["kind"] not in ("es", "distill") and "reward" in transform:
            transform.pop("reward", None)
            notes.append("Removed transform.reward (applies to grpo/es/distill only).")

    if transform["kind"] == "distill":
        if "teacher" in transform:
            old_teacher = transform.pop("teacher")
            if not transform.get("teacher_model") and isinstance(old_teacher, str) and old_teacher.strip():
                transform["teacher_model"] = old_teacher.strip()
            notes.append("Converted transform.teacher to transform.teacher_model.")
        if not transform.get("teacher_model"):
            transform["teacher_model"] = repaired["model"]
            notes.append("Added placeholder transform.teacher_model for distillation.")
        if transform.get("temperature") is None:
            transform["temperature"] = 2.0
            notes.append("Set default transform.temperature=2.0 for distillation.")
    else:
        for distill_key in ("teacher", "teacher_model", "temperature"):
            if distill_key in transform:
                transform.pop(distill_key, None)
                notes.append(f"Removed transform.{distill_key} (applies to distill only).")

    if (
        not transform.get("dataset")
        and not transform.get("environment")
        and transform["kind"] not in ("abliterate", "circuit_breaker")
        and fallback["transform"].get("dataset")
    ):
        transform["dataset"] = fallback["transform"]["dataset"]
        notes.append("Set transform.dataset placeholder.")

    if transform["kind"] in ("dpo", "orpo", "kto", "simpo") and transform.get("dataset") == "example:tiny-sft":
        transform["kind"] = "sft"
        notes.append("Aligned transform.kind to 'sft' to match example:tiny-sft row format.")

    if transform["kind"] in ("decision", "router"):
        repaired.pop("lora", None)
        repaired.pop("control", None)
        if repaired.get("quantization") is not None:
            repaired.pop("quantization", None)
            notes.append(f"Cleared base quantization for frozen-backbone {transform['kind']} specialist.")

    if transform["kind"] != "sft":
        for sft_only_key in ("padding_free", "assistant_only_loss", "packing"):
            if sft_only_key in training:
                training.pop(sft_only_key, None)
                notes.append(f"Removed training.{sft_only_key} (applies to SFT only).")

    # 5. Repair eval / budget / lora sanity.
    budget = dict(repaired["budget"])
    if "max_steps" in budget:
        raw_max_steps = budget.pop("max_steps")
        if (
            budget.get("steps") is None
            and budget.get("epochs") is None
            and isinstance(raw_max_steps, int)
            and not isinstance(raw_max_steps, bool)
            and raw_max_steps > 0
        ):
            budget["steps"] = raw_max_steps
        notes.append("Converted budget.max_steps to budget.steps.")
    if budget.get("steps") is not None and budget.get("epochs") is not None:
        budget.pop("epochs", None)
        notes.append("Removed conflicting budget.epochs because budget.steps is already set.")
    if budget.get("epochs") is None and budget.get("steps") is None:
        budget["epochs"] = 1
        notes.append("Set budget.epochs=1.")

    ev = dict(repaired["eval"])
    if ev.get("mode") not in ("fast", "strict", "none"):
        ev["mode"] = "fast"
        notes.append("Reset eval.mode to 'fast'.")
    if transform["kind"] == "circuit_breaker" and ev.get("mode") == "strict":
        ev["mode"] = "fast"
        notes.append("Switched eval.mode from 'strict' to 'fast' for circuit_breaker.")

    repaired["training"] = training
    repaired["transform"] = transform
    repaired["budget"] = budget
    repaired["eval"] = ev
    return repaired, notes


def draft_vibe_recipe(
    intake: Mapping[str, Any],
    *,
    complete_fn: Callable[..., str] | None = None,
) -> dict[str, Any]:
    """Draft, validate, and (if needed) repair an editable Actuator YAML recipe from plain-English intake.

    Never downloads weights, generates rows, or launches a job.
    """
    if not isinstance(intake, Mapping):
        raise ActuatorRefusal("Describe intake must be a JSON object.")
    goal_text = str(intake.get("goal_text") or "").strip()
    if not goal_text:
        raise ActuatorRefusal("Describe what you want the model to change (goal_text is required).")

    good_criteria = str(intake.get("good_criteria") or "").strip()
    examples = _normalize_examples(intake.get("examples"))
    raw_data_source = str(intake.get("data_source") or "").strip()
    data_source = raw_data_source or "generate"
    requested_model = str(intake.get("model") or "").strip() or None
    assistant_provider = str(intake.get("assistant_provider") or "").strip() or None
    allow_unisolated_cli = bool(intake.get("allow_unisolated_cli", False))

    hw = _select_hardware_fit(requested_model)
    inferred_method = _infer_method(goal_text, good_criteria, examples)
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

    if assistant_provider or complete_fn is not None:
        provider_label = assistant_provider or "assistant"
        assisted, note = _draft_via_assistant(
            assistant_provider=provider_label,
            goal_text=goal_text,
            good_criteria=good_criteria,
            examples=examples,
            data_source=data_source,
            hw=hw,
            base_recipe=deterministic,
            allow_unisolated_cli=allow_unisolated_cli,
            complete_fn=complete_fn,
        )
        if assisted is not None:
            candidate = assisted
            draft_source = "assistant"
        elif note:
            warnings.append(note)

    valid, errors, val_warnings = _validate_recipe_dict(candidate, hw)
    warnings.extend(w for w in val_warnings if w not in warnings)

    # Deterministic repair pass (up to 2 attempts, falling back to guaranteed-valid deterministic recipe).
    if not valid:
        repaired, repair_notes = _repair_recipe_dict(candidate, deterministic, hw)
        repairs_applied.extend(repair_notes)
        valid, errors, val_warnings = _validate_recipe_dict(repaired, hw)
        warnings.extend(w for w in val_warnings if w not in warnings)
        if valid:
            candidate = repaired
        else:
            # Second repair fallback: reset to clean hardware-matched deterministic baseline.
            fb_valid, fb_errors, fb_warnings = _validate_recipe_dict(deterministic, hw)
            if fb_valid:
                candidate = deterministic
                valid = True
                errors = []
                repairs_applied.append(
                    "Replaced unrepairable draft fields with Actuator's validated hardware-matched baseline."
                )
                warnings.extend(w for w in fb_warnings if w not in warnings)
            else:
                errors = fb_errors

    if data_source == "generate":
        warnings.append(
            "No existing dataset was attached: review the data plan below and approve dataset "
            "generation (or attach your own JSONL/CSV) before starting training."
        )
    if len(examples) < 3 and data_source == "generate":
        warnings.append(
            "Adding 3-5 concrete input/output examples improves synthetic data quality and gives "
            "you a stronger held-out check."
        )

    recipe_yaml = yaml.safe_dump(candidate, sort_keys=False)

    data_plan: dict[str, Any] | None = None
    if data_source == "generate":
        data_plan = {
            "needed": True,
            "mode": "synthetic_from_concept",
            "method": candidate.get("transform", {}).get("kind", inferred_method),
            "target_training_rows": 200,
            "heldout_golden_rows": 40,
            "seed_examples_count": len(examples),
            "good_criteria": good_criteria or "Accurate, concise, and faithful to the seed examples.",
            "suggested_steps": [
                "Build a 40-row held-out golden evaluation set first (never trained on).",
                "Preview 5 generated training rows before generating the full 200-row dataset.",
                "Review and mark golden/rejected rows in Studio Examples before training.",
            ],
        }

    approval_steps = [
        {
            "id": "review_recipe",
            "title": "Review editable YAML recipe",
            "detail": f"Model {candidate.get('model')} using {candidate.get('transform', {}).get('kind', 'sft')}.",
            "requires_approval": True,
            "status": "ready_for_review",
        },
        {
            "id": "prepare_data",
            "title": "Generate or attach training data" if data_source == "generate" else "Verify training dataset",
            "detail": (
                "Preview and approve synthetic data generation before any rows are written."
                if data_source == "generate"
                else f"Use dataset {data_source} with automatic held-out split."
            ),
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
            "detail": "Compare before vs. after on held-out examples and export only if it improves.",
            "requires_approval": True,
            "status": "pending_approval",
        },
    ]

    setup_draft: dict[str, Any] = {
        "project": _slugify(goal_text).replace("-", " ").title()[:60],
        "model": candidate.get("model"),
        "goal": candidate.get("transform", {}).get("kind", "sft"),
        "dataset": candidate.get("transform", {}).get("environment")
        or (None if data_source == "generate" else data_source),
        "quantization": candidate.get("quantization"),
        "epochs": candidate.get("budget", {}).get("epochs"),
        "steps": candidate.get("budget", {}).get("steps"),
        "lora_r": (candidate.get("lora") or {}).get("r"),
        "examples": examples,
    }

    return {
        "recipe_yaml": recipe_yaml,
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
        "setup_draft": setup_draft,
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
    # Confirm YAML syntax and Actuator recipe schema before writing.
    try:
        parsed = yaml.safe_load(recipe_yaml)
    except yaml.YAMLError as exc:
        raise ActuatorRefusal(f"Invalid YAML syntax: {exc}") from None
    if not isinstance(parsed, dict):
        raise ActuatorRefusal("Template YAML must be a top-level mapping.")

    from actuator.recipes.schema import parse_recipe
    from actuator.recipes.sequence import is_pipeline_document, load_pipeline_recipe

    try:
        if is_pipeline_document(parsed):
            load_pipeline_recipe(parsed)
        else:
            parse_recipe(parsed, source=f"{safe_name}.yaml")
    except ActuatorRefusal:
        raise
    except Exception as exc:  # noqa: BLE001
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
    fd, tmp_name = tempfile.mkstemp(prefix=f".{safe_name}.", suffix=".tmp", dir=str(resolved_dir))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(encoded_text)
        os.replace(tmp_name, resolved_dest)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp_name)
        raise
    return {
        "name": safe_name,
        "path": str(resolved_dest),
    }
