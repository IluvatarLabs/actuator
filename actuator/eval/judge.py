"""Judge any finished model the way a run's trained model is judged (stdlib only)."""

from __future__ import annotations

import importlib.util
import json
import logging
import platform
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = ["judge_model", "measure_model"]

_LOG = logging.getLogger(__name__)
_JUDGE_OPTION_DEFAULTS: dict[str, Any] = {
    "judge_spec": None,
    "criteria": None,
    "judge_max_items": None,
    "mask_pii": False,
    "behavioral_audit": None,
    "kv_cache": None,
}


def _extract_judge_options(options: Mapping[str, Any]) -> dict[str, Any]:
    unknown = [k for k in options if k not in _JUDGE_OPTION_DEFAULTS]
    if unknown:
        raise TypeError(f"judge_model() got an unexpected keyword argument {unknown[0]!r}")
    return {**_JUDGE_OPTION_DEFAULTS, **options}


def _scorers(
    evals: Sequence[str],
    data: str | None,
    *,
    allow_prompt_only: bool = False,
    judge_max_items: int | None = None,
    uncap_examples: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve ``evals`` into ``(packs, scorers)`` before loading any model."""
    from actuator.eval import heldout
    from actuator.eval.harness import task_problem
    from actuator.eval.spec import CANARY, HELDOUT, canary_as_check, is_pack, lm_eval_task
    from actuator.probes import load_pack

    named = list(dict.fromkeys(evals))
    if not named:
        raise ActuatorRefusal(
            "Name what to judge the model on with --eval: heldout (your own rows, with --data), "
            "a probe pack (format-invariants, refusals) or lm-eval:<task>. Nothing was judged."
        )
    if CANARY in named:
        way = (
            "a training run makes it, asked for with actuator train DATA --canary; judge "
            "here with heldout, a probe pack or lm-eval:<task>"
        )
        raise ActuatorRefusal(f"{canary_as_check('--eval', way)} Nothing was judged.")
    packs = {name: load_pack(name) for name in named if is_pack(name)}
    tasks = [task for task in map(lm_eval_task, named) if task is not None]
    for task in tasks:
        problem = task_problem(task)
        if problem is not None:
            raise ActuatorRefusal(f"{problem} Nothing was judged.")
    plan = None
    if HELDOUT in named:
        if data is None:
            raise ActuatorRefusal(
                "heldout judges the model on your own rows: name them with --data FILE (a "
                "split's train.jsonl judges its unseen rows). Nothing was judged."
            )
        shape, rows = heldout.rows_for(data)
        if shape == heldout.TASKS:
            raise ActuatorRefusal(
                f"{data} holds container tasks, which are judged by playing each task in its "
                f"container as the run that trained on them plays it, and actuator eval plays "
                f"none. Their verdict is the receipt of the actuator train run that trained on them. Nothing was judged."
            )
        if heldout.METRICS[shape] == "reward" and not allow_prompt_only:
            raise ActuatorRefusal(
                f"{data} holds prompts with no answers, which only a reward or rubric/judge can "
                f"score. Pass --rubric/--criteria with --judge, judge with rows that hold answers, "
                f"or train with actuator train. Nothing was judged."
            )
        example_count = (
            min(len(rows), judge_max_items)
            if (judge_max_items is not None and judge_max_items > 0)
            else (len(rows) if (uncap_examples or allow_prompt_only) else None)
        )
        plan = heldout.plan_rows(shape, rows, examples=example_count)
    return packs, {"packs": list(packs), "heldout": plan, "lm_eval": tasks}


def _spec(
    model: str,
    scorers: Mapping[str, Any],
    *,
    device: str | None,
    dtype: str | None,
    batch_size: int | None = None,
    kv_cache: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    from actuator.actuators.quantize import adapter_load

    return {
        "model": str(model),
        "tokenizer": None,
        "seed": 0,
        "device": device,
        "dtype": dtype,
        "profile": None if batch_size is None else {"batch_size": batch_size},
        **({"kv_cache": kv_cache} if kv_cache is not None else {}),
        **(adapter_load(model) or {}),
        **scorers,
        **extra,
    }


def _resolve_model_dir(model: str | Path) -> str:
    from actuator.eval.cli import _resolve_artifact

    return _resolve_artifact(str(model))


def _mlx_heldout_target(model_spec: str) -> tuple[str, str | None] | None:
    """Resolve ``model_spec`` to ``(base_model, adapter_path)`` for native MLX held-out scoring."""
    if (
        sys.platform != "darwin"
        or platform.machine() != "arm64"
        or importlib.util.find_spec("mlx_lm") is None
    ):
        return None
    from actuator.actuators.quantize import (
        _pinned_adapter_model,
        _run_recipe,
        is_adapter,
        run_adapter,
    )
    from actuator.adapters.inference.transformers import adapter_base, named
    from actuator.adapters.mlx._peft import (
        is_mlx_adapter_dir,
        is_peft_adapter_dir,
        mlx_peft_ineligible_reason,
    )

    candidate = Path(model_spec).expanduser()
    adapter_path: str | None = None
    adp_dir: Path | None = None
    base_spec = model_spec
    if candidate.is_dir() and is_adapter(candidate):
        # Verify run-associated adapter identity BEFORE inspecting metadata or selecting MLX.
        found = run_adapter(candidate, export_anyway=True)
        run_rec = _run_recipe(found[0]) if found is not None else None
        if run_rec is not None:
            from actuator.adapters.trl.appliance import template_source

            if (
                run_rec.model_args
                or run_rec.tokenizer
                or template_source(run_rec)
                or run_rec.transform.kind == "reward"
            ):
                return None
        if not (is_peft_adapter_dir(candidate) or is_mlx_adapter_dir(candidate)):
            return None
        base_pair = adapter_base(str(candidate))
        if base_pair is None:
            return None
        base_spec = _pinned_adapter_model(
            found[0] if found is not None else None, candidate, named(base_pair), recipe=run_rec
        )
        adapter_path = str(candidate)
        adp_dir = candidate
    elif not candidate.exists():
        try:
            if adapter_base(model_spec) is not None:
                return None
        except Exception as exc:
            _LOG.debug("Hub adapter lookup skipped for %s: %s", model_spec, exc)

    if (
        mlx_peft_ineligible_reason(base_spec, adp_dir, read_hub=True, check_platform=True)
        is not None
    ):
        return None
    return base_spec, adapter_path


def _mlx_result_as_measurement(raw: Mapping[str, Any]) -> dict[str, Any]:
    num = raw.get("numerics") or {}
    return {
        "numerics": [str(num.get("device") or "mps"), str(num.get("dtype") or "mlx")],
        "batch": 1,
        "completions": {},
        "heldout": raw.get("heldout"),
        "lm_eval": {},
    }


def _heldout_summary(held: Any) -> dict[str, Any]:
    return {
        "metric": held.metric,
        "n": held.n,
        "mean": held.mean,
        "unscored": sum(1 for v in held.values if v is None),
    }


def _measure_pair_mlx(
    model_target: tuple[str, str | None],
    against_target: tuple[str, str | None],
    heldout_plan: Mapping[str, Any],
    model_dir: str,
    against: str,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    from actuator.adapters.mlx.eval import _resolve_mlx_model, evaluate_heldout, evaluate_pair
    from actuator.recipes.pipeline import StageRecord

    model_base, model_adapter = model_target
    against_base, against_adapter = against_target
    started = time.perf_counter()
    if model_adapter is not None and against_adapter is None:
        res_model = Path(_resolve_mlx_model(model_base)).resolve()
        res_against = Path(_resolve_mlx_model(against_base)).resolve()
        if res_model == res_against:
            base_raw, trained_raw = evaluate_pair(
                str(res_against), heldout_plan, adapter_path=model_adapter
            )
        else:
            base_raw = evaluate_heldout(str(res_against), heldout_plan)
            trained_raw = evaluate_heldout(str(res_model), heldout_plan, adapter_path=model_adapter)
    elif model_adapter is None and against_adapter is None:
        base_raw, trained_raw = evaluate_pair(against_base, heldout_plan, trained_model=model_base)
    else:
        base_raw = evaluate_heldout(against_base, heldout_plan, adapter_path=against_adapter)
        trained_raw = evaluate_heldout(model_base, heldout_plan, adapter_path=model_adapter)
    elapsed = time.perf_counter() - started
    reference = _mlx_result_as_measurement(base_raw)
    measured = _mlx_result_as_measurement(trained_raw)
    device, dtype = reference["numerics"]
    return (
        reference,
        measured,
        [
            StageRecord(
                "evaluate (mlx native)",
                "measured",
                elapsed,
                f"{model_dir} against {against} on {device} in {dtype}",
            ).as_dict()
        ],
    )


def _measure_pair_subprocess(
    model_dir: str,
    against: str,
    scorers: Mapping[str, Any],
    kl: list[str],
    kv_cache: str | None,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    from actuator.recipes.pipeline import StageRecord, run_measurement

    started = time.perf_counter()
    reference = run_measurement(
        _spec(against, scorers, device=None, dtype=None, kv_cache=kv_cache),
        f"the original model {against}",
    )
    device, dtype = reference["numerics"]
    stages = [
        StageRecord(
            "measure the original",
            "measured",
            time.perf_counter() - started,
            f"{against} on {device} in {dtype}",
        ).as_dict()
    ]
    started = time.perf_counter()
    measured = run_measurement(
        _spec(
            model_dir,
            scorers,
            device=device,
            dtype=dtype,
            batch=reference["batch"],
            kv_cache=kv_cache,
            **({"kl": {"against": against, "packs": kl}} if kl else {}),
        ),
        f"the model {model_dir}",
    )
    stages.append(
        StageRecord(
            "measure the model",
            "measured",
            time.perf_counter() - started,
            f"{model_dir} at the original's numerics and batch",
        ).as_dict()
    )
    return reference, measured, stages


def _write_judge_evidence(
    out: Path,
    reference: Mapping[str, Any],
    measured: Mapping[str, Any],
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    gate: Any,
    block: Mapping[str, Any] | None,
) -> list[Any]:
    from actuator.audit.evidence import bundle_for
    from actuator.recipes.pipeline import FINAL_MEASUREMENTS

    device, dtype = reference["numerics"]
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "reference-measurements.json": {
            k: reference[k] for k in ("numerics", "batch", "completions", "heldout", "lm_eval")
        },
        "final-completions.json": measured["completions"],
        FINAL_MEASUREMENTS: {k: measured.get(k) for k in ("heldout", "lm_eval", "kl")},
    }
    for name, content in files.items():
        (out / name).write_text(json.dumps(content, indent=1), encoding="utf-8")
    return [
        bundle_for(
            "the untouched model's measurement",
            root=out,
            artifacts=[out / "reference-measurements.json"],
            comparison={name: score.as_dict() for name, score in before.items()},
        ),
        bundle_for(
            "the ship-gate verdict",
            root=out,
            artifacts=[out / "final-completions.json", out / FINAL_MEASUREMENTS],
            comparison={
                "status": gate.status,
                "checks": [c.as_dict() for c in gate.checks],
                "final": {name: score.as_dict() for name, score in after.items()},
                "numerics": {"device": device, "dtype": dtype, "batch_size": reference["batch"]},
                **({"heldout": block} if block is not None else {}),
            },
        ),
    ]


def measure_model(
    model: str | Path,
    *,
    evals: Sequence[str],
    data: str | None = None,
    device: str | None = None,
    dtype: str | None = None,
    batch_size: int | None = None,
    kv_cache: str | None = None,
) -> dict[str, Any]:
    """Score one model on ``evals`` through the gate's measurement."""
    from actuator.adapters.mlx.eval import plan_has_images
    from actuator.recipes.pipeline import _mlx_heldout_score, _scored, run_measurement

    resolved_model = _resolve_model_dir(model)
    packs, scorers = _scorers(evals, data)
    use_mlx = (
        device is None
        and dtype is None
        and kv_cache is None
        and not packs
        and not scorers.get("lm_eval")
        and scorers.get("heldout") is not None
        and not plan_has_images(scorers.get("heldout"))
    )
    if use_mlx:
        mlx_target = _mlx_heldout_target(resolved_model)
        if mlx_target is not None:
            from actuator.adapters.mlx.eval import evaluate_heldout

            base_spec, adapter_path = mlx_target
            raw = evaluate_heldout(base_spec, scorers["heldout"], adapter_path=adapter_path)
            held = _mlx_heldout_score(None, scorers["heldout"], raw)
            num = raw.get("numerics") or {}
            return {
                "scores": {},
                "heldout": _heldout_summary(held),
                "numerics": [str(num.get("device") or "mps"), str(num.get("dtype") or "mlx")],
            }
    measured = run_measurement(
        _spec(
            resolved_model,
            scorers,
            device=device,
            dtype=dtype,
            batch_size=batch_size,
            kv_cache=kv_cache,
        ),
        f"the model {resolved_model}",
    )
    scores, held = _scored(None, packs, scorers, measured)
    return {
        "scores": {name: score.as_dict() for name, score in scores.items()},
        "heldout": None if held is None else _heldout_summary(held),
        "numerics": measured["numerics"],
        **({"kv_cache": measured["kv_cache"]} if "kv_cache" in measured else {}),
    }


def judge_model(
    model_dir: str | Path,
    against: str,
    *,
    evals: list[str],
    data: str | None = None,
    out: str | Path,
    strict_gate: bool = False,
    **options: Any,
) -> Path:
    """Judge ``model_dir`` against ``against`` on ``evals`` and write ``out/receipt.json``."""
    from actuator.actuators.export import inspect_artifact
    from actuator.actuators.quantize import is_adapter
    from actuator.adapters.mlx.eval import plan_has_images
    from actuator.audit.receipt import build_judgement, heldout_outcome, outcome_for, write_receipt
    from actuator.audit.shipgate import ship_gate
    from actuator.eval import heldout
    from actuator.eval.spec import HELDOUT, REFUSALS
    from actuator.recipes.pipeline import StageRecord, _refusals_block, _scored

    opts = _extract_judge_options(options)
    judge_spec = opts["judge_spec"]
    criteria = opts["criteria"]
    judge_max_items = opts["judge_max_items"]
    mask_pii = bool(opts["mask_pii"])
    behavioral_audit = opts["behavioral_audit"]
    kv_cache = opts["kv_cache"]

    out_path = Path(out)
    if out_path.exists() and (not out_path.is_dir() or any(out_path.iterdir())):
        raise ActuatorRefusal(
            f"{out_path} already holds files; a judgement is written into a new directory and never "
            f"replaces one. Name a new one with --out. Nothing was judged."
        )
    resolved_dir = _resolve_model_dir(model_dir)
    if not Path(resolved_dir).is_dir():
        raise ActuatorRefusal(f"{resolved_dir} is not a model directory. Nothing was judged.")

    packs, scorers = _scorers(
        evals,
        data,
        allow_prompt_only=bool(judge_spec or criteria),
        judge_max_items=judge_max_items,
        uncap_examples=bool(judge_spec),
    )
    kl = [name for name, pack in packs.items() if pack.harmless]
    use_mlx = (
        kv_cache is None
        and not packs
        and not scorers.get("lm_eval")
        and scorers.get("heldout") is not None
        and not plan_has_images(scorers.get("heldout"))
    )
    mlx_model = _mlx_heldout_target(resolved_dir) if use_mlx else None
    mlx_against = _mlx_heldout_target(str(against)) if use_mlx else None
    if mlx_model is not None and mlx_against is not None:
        reference, measured, stages = _measure_pair_mlx(
            mlx_model, mlx_against, scorers["heldout"], resolved_dir, against
        )
    else:
        reference, measured, stages = _measure_pair_subprocess(
            resolved_dir, against, scorers, kl, kv_cache
        )

    before, held_before = _scored(None, packs, scorers, reference)
    after, held_after = _scored(None, packs, scorers, measured)
    gated = [name for name in dict.fromkeys(evals) if name != REFUSALS]
    started = time.perf_counter()
    gate = ship_gate(
        {n: (held_before, held_after) if n == HELDOUT else (before[n], after[n]) for n in gated},
        strict_gate=strict_gate,
    )
    checks = {check.probe: check for check in gate.checks}
    outcomes = [
        heldout_outcome(declared="no-regression", kind="no_regression", check=checks[n])
        if n == HELDOUT
        else outcome_for(
            probe=n,
            declared="no-regression",
            kind="no_regression",
            reference=before[n],
            final=after[n],
            target=None,
        )
        for n in gated
    ]
    block = (
        None
        if held_after is None
        else heldout.block(
            held_before,
            held_after,
            verdict=checks[HELDOUT].verdict,
            shown=heldout.examples(scorers["heldout"]["rows"], held_before, held_after),
            rows=scorers["heldout"]["rows"],
            alpha=gate.alpha,
        )
    )
    stages.append(
        StageRecord("ship-gate", gate.status, time.perf_counter() - started, gate.reason).as_dict()
    )
    evidence = _write_judge_evidence(out_path, reference, measured, before, after, gate, block)

    judge_block = None
    if judge_spec and block is not None and block.get("examples"):
        from actuator.eval.judge_llm import evaluate_pairwise

        judge_block = evaluate_pairwise(
            block["examples"],
            judge_spec,
            criteria=criteria,
            max_items=judge_max_items,
            mask_pii=mask_pii,
        ).as_dict()

    judged_artifact = inspect_artifact(
        resolved_dir, format_name="adapter" if is_adapter(resolved_dir) else "backend-native"
    ).as_dict()
    if block is not None:
        block["scored_artifact"] = resolved_dir
        block["scored_artifact_sha256"] = judged_artifact["digest"]
    document = build_judgement(
        model=resolved_dir,
        against=against,
        evals=list(evals),
        data=data,
        outcomes=outcomes,
        gate=gate,
        stages=stages,
        evidence=evidence,
        packs={name: pack.as_dict() for name, pack in packs.items()},
        judged=judged_artifact,
        heldout=block,
        kl={"against": against, **measured["kl"]} if measured.get("kl") else None,
        refusals=_refusals_block(before, after),
        behavioral_audit=behavioral_audit,
    )
    if judge_block is not None:
        document["judge"] = judge_block
    write_receipt(out_path, document)
    return out_path
