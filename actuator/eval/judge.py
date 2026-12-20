"""Judge any finished model the way a run's trained model is judged.

``actuator eval MODEL --against ORIGINAL --eval SPEC [--data FILE] --out DIR`` and the doors
(``actuator merge``, ``actuator abliterate``) measure two models with the gate's own
measurement (``adapters.trl.measure``, each in a process of its own), the original first and
the model at the original's numerics, then apply the gate a run applies (``audit.shipgate``,
every check ``no-regression``), and write a receipt in the run's schema
(``audit.receipt.build_judgement``), which ``actuator explain DIR`` reads. :func:`measure_model`
is the one-model form, ``actuator eval MODEL --eval SPEC [--data FILE]``: the scores, no verdict.

Each ``--eval`` is the one grammar a recipe's ``preserve[].probe`` takes (:mod:`actuator.eval.spec`):
a probe pack, ``heldout`` (the rows of ``--data``: a split's unseen part, else the file's own
rows) or ``lm-eval:<task>``. A pack with harmless prompts (``refusals``) also reports the
model's KL to the original on them. Stdlib: the measurements run as programs.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = ["judge_model", "measure_model"]


def _scorers(
    evals: Sequence[str],
    data: str | None,
    *,
    allow_prompt_only: bool = False,
    judge_max_items: int | None = None,
    uncap_examples: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The packs, and the measurement's scorers (``packs``, ``heldout``, ``lm_eval``), that
    ``evals`` name, refused in plain words before any model is loaded."""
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
            "a training run makes it, asked for with actuator train DATA --canary; judge here "
            "with heldout, a probe pack or lm-eval:<task>"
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
                f"none. Their verdict is the receipt of the actuator train run that trained on "
                f"them. Nothing was judged."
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
    """The measurement's spec (``adapters.trl.measure``) for ``model`` with its own tokenizer:
    seed 0, the run's own generation (``appliance.run_profile``) at ``batch_size``."""
    from actuator.actuators.quantize import adapter_load

    profile = None if batch_size is None else {"batch_size": batch_size}
    # A LoRA adapter (a run's kept alone, or any other: a folder or a Hub repository) is measured
    # on its original, merged, as its export would be.
    loads = adapter_load(model)
    return {
        "model": str(model),
        "tokenizer": None,
        "seed": 0,
        "device": device,
        "dtype": dtype,
        "profile": profile,
        **({"kv_cache": kv_cache} if kv_cache is not None else {}),
        **(loads or {}),
        **scorers,
        **extra,
    }


def _resolve_model_dir(model: str | Path) -> str:
    """Resolve a bare run directory to its exported model/adapter folder if applicable."""
    from actuator.eval.cli import _resolve_artifact

    return _resolve_artifact(str(model))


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
    """One model scored on ``evals``, by the gate's measurement: ``scores`` (each pack and
    lm-eval task as a ``PackScore`` dict), ``heldout`` (``metric``, ``n``, ``mean``,
    ``unscored``) and ``numerics``. ``device`` (``None``: CUDA, else Apple's GPU, else the
    CPU) and ``dtype`` (``None``: the checkpoint's own, float32 on Apple's GPU)."""
    from actuator.recipes.pipeline import _scored, run_measurement

    resolved_model = _resolve_model_dir(model)
    packs, scorers = _scorers(evals, data)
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
        "heldout": None
        if held is None
        else {
            "metric": held.metric,
            "n": held.n,
            "mean": held.mean,
            "unscored": sum(1 for value in held.values if value is None),
        },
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
    judge_spec: str | None = None,
    criteria: str | None = None,
    judge_max_items: int | None = None,
    mask_pii: bool = False,
    behavioral_audit: Mapping[str, Any] | None = None,
    kv_cache: str | None = None,
) -> Path:
    """Judge ``model_dir`` against ``against`` (a model directory, or ``owner/repo@revision``)
    on ``evals``, the gate a run's trained model meets, and write ``out/receipt.json`` (and the
    measurements its evidence names). ``out`` must be new or empty. Returns ``out``.

    ``evals`` as ``actuator eval --eval`` takes them; ``data``, the rows ``heldout`` judges on.
    The verdict is the receipt's ``ship_gate`` (``blocks_export`` when the model is
    significantly worse than ``against`` on a check); a pack with harmless prompts adds the
    model's KL to ``against`` (``receipt["kl"]``). The ``refusals`` pack is reported beside the
    verdict (``receipt["refusals"]``) and never gated (``eval.spec.REFUSALS``)."""
    from actuator.actuators.export import inspect_artifact
    from actuator.audit.evidence import bundle_for
    from actuator.audit.receipt import build_judgement, heldout_outcome, outcome_for, write_receipt
    from actuator.audit.shipgate import ship_gate
    from actuator.eval import heldout
    from actuator.eval.spec import HELDOUT, REFUSALS
    from actuator.recipes.pipeline import (
        FINAL_MEASUREMENTS,
        StageRecord,
        _refusals_block,
        _scored,
        run_measurement,
    )

    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ActuatorRefusal(
            f"{out} already holds files; a judgement is written into a new directory and never "
            f"replaces one. Name a new one with --out. Nothing was judged."
        )
    model_dir = _resolve_model_dir(model_dir)
    if not Path(model_dir).is_dir():
        raise ActuatorRefusal(f"{model_dir} is not a model directory. Nothing was judged.")
    packs, scorers = _scorers(
        evals,
        data,
        allow_prompt_only=bool(judge_spec or criteria),
        judge_max_items=judge_max_items,
        uncap_examples=bool(judge_spec),
    )
    kl = [name for name, pack in packs.items() if pack.harmless]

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
            str(model_dir),
            scorers,
            device=device,
            dtype=dtype,
            # The original's batch too, as its numerics: a placement that spills scores one row
            # at a time (measure.measure), and the two are compared at one batch.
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

    before, held_before = _scored(None, packs, scorers, reference)
    after, held_after = _scored(None, packs, scorers, measured)
    gated = [name for name in dict.fromkeys(evals) if name != REFUSALS]  # refusals: reported
    started = time.perf_counter()
    gate = ship_gate(
        {
            name: (held_before, held_after) if name == HELDOUT else (before[name], after[name])
            for name in gated
        },
        strict_gate=strict_gate,
    )
    checks = {check.probe: check for check in gate.checks}
    outcomes = [
        heldout_outcome(declared="no-regression", kind="no_regression", check=checks[name])
        if name == HELDOUT
        else outcome_for(
            probe=name,
            declared="no-regression",
            kind="no_regression",
            reference=before[name],
            final=after[name],
            target=None,
        )
        for name in gated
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

    out.mkdir(parents=True, exist_ok=True)
    measurements = {key: measured.get(key) for key in ("heldout", "lm_eval", "kl")}
    files = {
        "reference-measurements.json": {
            key: reference[key]
            for key in ("numerics", "batch", "completions", "heldout", "lm_eval")
        },
        "final-completions.json": measured["completions"],
        FINAL_MEASUREMENTS: measurements,
    }
    for name, content in files.items():
        (out / name).write_text(json.dumps(content, indent=1), encoding="utf-8")
    evidence = [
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
                "checks": [check.as_dict() for check in gate.checks],
                "final": {name: score.as_dict() for name, score in after.items()},
                "numerics": {"device": device, "dtype": dtype, "batch_size": reference["batch"]},
                **({"heldout": block} if block is not None else {}),
            },
        ),
    ]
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

    document = build_judgement(
        model=str(model_dir),
        against=against,
        evals=list(evals),
        data=data,
        outcomes=outcomes,
        gate=gate,
        stages=stages,
        evidence=evidence,
        packs={name: pack.as_dict() for name, pack in packs.items()},
        judged=inspect_artifact(model_dir).as_dict(),
        heldout=block,
        kl={"against": against, **measured["kl"]} if measured.get("kl") else None,
        refusals=_refusals_block(before, after),
        behavioral_audit=behavioral_audit,
    )
    if judge_block is not None:
        document["judge"] = judge_block
    write_receipt(out, document)
    return out
