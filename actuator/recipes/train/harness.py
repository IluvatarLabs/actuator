"""Harness rollout defaults and modular ``steps:`` pipeline synthesis for ``actuator train``."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.recipes import hardware
from actuator.recipes.schema import HARBOR
from actuator.recipes.train.constants import (
    _HARNESS_CONTEXT_LARGE,
    _HARNESS_CONTEXT_SMALL,
    _HARNESS_LARGE_CARD_GIB,
    _TASK_SET_PLAY,
    _TASK_SET_PLAY_WHY,
    _TASK_SET_STEPS,
    _put,
)

_EDITABLE_ALL = ["system_prompt.md", "skills", "tool_rules.yaml", "compaction_config.json"]
_STEP_RECIPE_EXCLUDE = frozenset(
    {
        "run",
        "model",
        "report",
        "eval_mode",
        "strict_gate",
        "export_mode",
        "canary",
        "judge",
        "preserve",
        "named_recipes",
    }
)


def _harness_default_max_length(machine: Any, gpus: int) -> tuple[int, str]:
    cards = (
        hardware.training_cards(machine, gpus) if getattr(machine, "kind", None) == "cuda" else []
    )
    known = [float(c) for c in cards if c is not None]
    if known and min(known) < _HARNESS_LARGE_CARD_GIB:
        return (
            _HARNESS_CONTEXT_SMALL,
            f"harness multi-turn context window fitted for {min(known):.0f} GiB GPU",
        )
    return _HARNESS_CONTEXT_LARGE, "harness multi-turn context window for 24 GB+ GPUs"


def _play_tasks(
    document: dict[str, Any],
    comments: list[str],
    typed: dict[str, Any],
    composed: dict[str, tuple[Any, str]],
    *,
    harness: str | None = None,
    machine: Any = None,
    gpus: int = 1,
) -> None:
    play = dict(_TASK_SET_PLAY)
    if harness is not None:
        play["training.max_length"] = _harness_default_max_length(machine, gpus)
        play.pop("trainer_args.max_tool_calling_iterations", None)
    for key, (value, source) in play.items():
        mapping, _, leaf = key.partition(".")
        if mapping == "trainer_args":
            if leaf in (typed.get(mapping) or {}) or leaf in (
                composed.get(mapping, ({},))[0] or {}
            ):
                continue
            document[mapping] = {**(document.get(mapping) or {}), leaf: value}
        else:
            if key in typed or key in composed:
                continue
            _put(document, key, value)
        comments[:] = [c for c in comments if not c.startswith(f"{key}=")]
        comments.append(f"{key}={value}: {_TASK_SET_PLAY_WHY.format(source=source)}")


def _arrange_harness_vllm(step_config: dict[str, Any], step_recipe: dict[str, Any]) -> None:
    training = dict(step_recipe.get("training") or {})
    if training.get("vllm_mode") == "async":
        step_config["execution_mode"] = "shared_vllm_async"
    elif training.get("use_vllm"):
        step_config["execution_mode"], step_config["vllm_sleep_level"] = "sleep_wake_1gpu", 1
        training["vllm_mode"] = "server"
        step_recipe["training"] = training


def _build_harness_steps(
    *,
    dataset_spec: str,
    harness: str,
    sandbox: str,
    qualify_cfg: dict[str, Any],
    middle_step: dict[str, Any],
    eval_inputs: dict[str, Any],
    eval_extra: dict[str, Any],
    bundle_inputs: dict[str, Any],
    bundle_format: str,
) -> list[dict[str, Any]]:
    return [
        {
            "id": "hygiene",
            "kind": "verifier_hygiene",
            "config": {"dataset": dataset_spec, "sandbox": sandbox, "timeout_sec": 120},
        },
        {
            "id": "qualify",
            "kind": "qualify",
            "inputs": {"quarantine": {"from_step": "hygiene", "artifact": "quarantine_report"}},
            "config": {
                "dataset": dataset_spec,
                "harness": harness,
                **qualify_cfg,
                "sandbox": sandbox,
            },
        },
        middle_step,
        {
            "id": "eval_harness",
            "kind": "eval_harness",
            "inputs": {
                "split": {"from_step": "qualify", "artifact": "qualified_split"},
                **eval_inputs,
            },
            "config": {
                "harness": harness,
                "k_attempts": 3,
                "sandbox": sandbox,
                **eval_extra,
                "effort_frontier": "off",
            },
        },
        {
            "id": "bundle",
            "kind": "bundle",
            "inputs": {
                **bundle_inputs,
                "verdict": {"from_step": "eval_harness", "artifact": "verdict"},
            },
            "config": {"format": bundle_format, "include_verifiers_manifest": True},
        },
    ]


def _synthesize_harness_pipeline(
    document: Mapping[str, Any],
    *,
    dataset_spec: str,
    harness: str,
    coopt: str,
    harness_opt: str | None,
    guard: bool,
    efficiency_shaping: bool,
    reflection_model: str | None = None,
    reflection_api_base: str | None = None,
    out: Path,
) -> tuple[dict[str, Any], list[str]]:
    """Synthesize a modular ``PipelineRecipe`` dict for harness RL / co-opt / refinement."""
    seed = int((document.get("run") or {}).get("seed", 42))
    model = str(document.get("model") or "")
    sandbox = "docker" if dataset_spec.startswith(HARBOR) else "local"
    refl_extra = {
        k: v
        for k, v in (
            (
                "reflection_model",
                (reflection_model or os.environ.get("ACTUATOR_REFLECTION_MODEL") or "").strip()
                or None,
            ),
            (
                "reflection_api_base",
                (
                    reflection_api_base or os.environ.get("ACTUATOR_REFLECTION_BASE_URL") or ""
                ).strip()
                or None,
            ),
        )
        if v is not None
    }
    step_recipe: dict[str, Any] = {
        **{k: v for k, v in document.items() if k not in _STEP_RECIPE_EXCLUDE},
        "eval_mode": "none",
        "strict_gate": False,
        "preserve": [],
        "export_mode": "adapter",
    }
    split_in = {"split": {"from_step": "qualify", "artifact": "qualified_split"}}
    std_qualify = {
        "k_attempts": 4,
        "train_fraction": 0.6,
        "dev_fraction": 0.2,
        "test_fraction": 0.2,
    }
    shared_opt = {
        "harness": harness,
        "sandbox": sandbox,
        "semantic_floor": True,
        "guard": bool(guard),
        "k_dev_attempts": 2,
        "baseline_noise_repeats": 2,
        "max_dev_tasks": 20,
        "max_wall_seconds": 3600,
        **refl_extra,
    }

    if coopt == "alternating":
        engine_name = harness_opt or "gepa"
        run_id = f"coopt-{harness}"
        total_steps = int((step_recipe.get("budget") or {}).get("steps") or _TASK_SET_STEPS)
        cfg: dict[str, Any] = {
            **shared_opt,
            "schedule": "alternating",
            "harness_engine": engine_name,
            "cycles": 2,
            "editable_paths": list(_EDITABLE_ALL),
            "switch_patience_steps": 20,
            "weight_steps_per_cycle": max(1, total_steps // 2),
            "harness_rollout_budget_per_cycle": 280,
            "evaluate_interaction_grid": True,
            "run_matched_budget_arm": True,
            "token_weight_mode": "uniform",
            **({"efficiency_weight": 0.1} if efficiency_shaping else {}),
        }
        _arrange_harness_vllm(cfg, step_recipe)
        arts = {
            "adapter": {"from_step": "coopt", "artifact": "adapter"},
            "harness_patch": {"from_step": "coopt", "artifact": "harness_patch"},
        }
        steps = _build_harness_steps(
            dataset_spec=dataset_spec,
            harness=harness,
            sandbox=sandbox,
            qualify_cfg=std_qualify,
            middle_step={
                "id": "coopt",
                "kind": "coopt",
                "inputs": split_in,
                "config": cfg,
                "recipe": step_recipe,
            },
            eval_inputs=arts,
            eval_extra={"report_attribution": True},
            bundle_inputs=arts,
            bundle_format="bundle",
        )
        pipe_comments = [
            (
                f"steps: synthesized alternating co-optimization pipeline (verifier_hygiene -> qualify -> "
                f"coopt[{engine_name}, {cfg.get('execution_mode', 'one-stage vLLM settings')}] -> eval_harness -> "
                "bundle); coopt also trains the model alone on the same rollout budget "
                "(run_matched_budget_arm), the comparison that tells whether doing both beat either alone"
            )
        ]
    elif harness_opt is None:
        run_id = f"harness-adapter-{harness}"
        cfg = {
            "harness": harness,
            "sandbox": sandbox,
            "guard": bool(guard),
            "token_weight_mode": "uniform",
            **({"efficiency_weight": 0.1} if efficiency_shaping else {}),
        }
        _arrange_harness_vllm(cfg, step_recipe)
        arts = {"adapter": {"from_step": "train_adapter", "artifact": "adapter"}}
        steps = _build_harness_steps(
            dataset_spec=dataset_spec,
            harness=harness,
            sandbox=sandbox,
            qualify_cfg=std_qualify,
            middle_step={
                "id": "train_adapter",
                "kind": "harness_adapter",
                "inputs": split_in,
                "config": cfg,
                "recipe": step_recipe,
            },
            eval_inputs=arts,
            eval_extra={},
            bundle_inputs=arts,
            bundle_format="bundle",
        )
        pipe_comments = [
            (
                "steps: synthesized judged harness training pipeline (verifier_hygiene -> qualify -> "
                f"harness_adapter[{cfg.get('execution_mode', 'one-stage vLLM settings')}] -> eval_harness -> "
                "bundle); --no-eval trains without holding tasks back"
            )
        ]
    else:
        run_id = f"harness-only-{harness_opt}"
        mode_cfg = (
            {
                "mode": "online",
                "skill_token_budget": 1500,
                "editable_paths": ["skills", "system_prompt.md"],
            }
            if harness_opt == "skillopt"
            else {"enable_merge": False, "editable_paths": list(_EDITABLE_ALL)}
        )
        cfg = {
            **shared_opt,
            "engine": harness_opt,
            "weights_frozen": True,
            "max_iterations": 6,
            "rollout_budget": 280,
            **mode_cfg,
        }
        arts = {"harness_patch": {"from_step": "refine_harness", "artifact": "harness_patch"}}
        steps = _build_harness_steps(
            dataset_spec=dataset_spec,
            harness=harness,
            sandbox=sandbox,
            qualify_cfg={
                "k_attempts": 3,
                "train_fraction": 0.5,
                "dev_fraction": 0.25,
                "test_fraction": 0.25,
            },
            middle_step={
                "id": "refine_harness",
                "kind": "harness_refine",
                "inputs": split_in,
                "config": cfg,
            },
            eval_inputs=arts,
            eval_extra={},
            bundle_inputs=arts,
            bundle_format="harness_patch",
        )
        pipe_comments = [
            (
                f"steps: synthesized frozen-weight harness refinement pipeline "
                f"(verifier_hygiene -> qualify -> harness_refine[{harness_opt}] -> eval_harness -> bundle)"
            )
        ]

    return {
        "run": {"id": run_id, "seed": seed},
        "model": model,
        "harness": harness,
        "acl_scope": "org",
        "steps": steps,
        "deliver": "bundle",
        "report": str(out),
    }, pipe_comments
