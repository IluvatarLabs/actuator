"""Judge any finished model the way a run judges the one it trained."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import logging
import os
import platform
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.audit.evidence import bundle_for
from actuator.audit.receipt import (
    BASELINE_CLAIM,
    GATE_CLAIM,
    build_judgement,
    heldout_outcome,
    outcome_for,
    write_receipt,
)
from actuator.audit.shipgate import evaluate_harness_ship_gate, ship_gate
from actuator.errors import ActuatorRefusal, install_command
from actuator.eval import heldout
from actuator.eval.spec import CANARY, HELDOUT, REFUSALS, canary_as_check, is_pack, lm_eval_task
from actuator.io.atomic import atomic_write_json
from actuator.probes import load_pack
from actuator.recipes.blocks.measure import _refusals_block, _scored, run_measurement
from actuator.recipes.pipeline.types import FINAL_MEASUREMENTS, StageRecord
from actuator.runtime._process import stops_on_sigterm

_LOG = logging.getLogger(__name__)
_DECLARED = {"declared": "no-regression", "kind": "no_regression"}
Measured = dict[str, Any]


def _refusal(message: str, **details: Any) -> ActuatorRefusal:
    return ActuatorRefusal(f"{message} Nothing was judged.", **details)


def resolve_artifact(path: str) -> str:
    """The model or adapter a run folder kept; a file, model folder or Hub ID as it is."""
    folder = Path(path).expanduser()
    if folder.is_dir() and not any(
        (folder / n).is_file() for n in ("config.json", "adapter_config.json")
    ):
        from actuator.actuators.quantize import kept_model

        kept = kept_model(folder)
        if kept is not None:
            return str(kept[0])
    return path


def _heldout_plan(data: str | None, opts: Mapping[str, Any]) -> dict[str, Any]:
    if data is None:
        raise _refusal("heldout judges the model on your own rows: name them with --data FILE.")
    shape, rows, removed = heldout.rows_for_with_dedup(data)
    if shape == heldout.TASKS:
        raise _refusal(
            f"{data} holds container tasks, which are judged by the actuator train run that trained on them."
        )
    judged = bool(opts.get("judge_spec") or opts.get("criteria"))
    if heldout.METRICS[shape] == "reward" and not judged:
        raise _refusal(
            f"{data} holds prompts with no answers, which only a reward or rubric/judge can score. "
            "Pass --rubric/--criteria with --judge, or judge with rows that hold answers."
        )
    shown = len(rows) if judged else None
    cap = int(opts.get("judge_max_items") or 0)
    return heldout.plan_rows(
        shape, rows, examples=min(len(rows), cap) if cap > 0 else shown, removed=removed
    )


def _scorers(
    evals: Sequence[str], data: str | None, opts: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    from actuator.eval.harness import task_problem

    if not evals:
        raise _refusal(
            "Name what to judge the model on with --eval: heldout (with --data), "
            "a probe pack (format-invariants, refusals) or lm-eval:<task>."
        )
    if CANARY in evals:
        raise _refusal(
            canary_as_check("--eval", "a training run makes it with actuator train DATA --canary")
        )
    packs = {name: load_pack(name) for name in evals if is_pack(name)}
    tasks = [task for task in map(lm_eval_task, dict.fromkeys(evals)) if task is not None]
    for problem in filter(None, map(task_problem, tasks)):
        raise _refusal(problem)
    return packs, {
        "packs": list(packs),
        "heldout": _heldout_plan(data, opts) if HELDOUT in evals else None,
        "lm_eval": tasks,
    }


def _measure(
    model: str,
    label: str,
    scorers: Mapping[str, Any],
    *,
    batch_size: int | None = None,
    kv_cache: str | None = None,
    **placed: Any,
) -> Measured:
    from actuator.actuators.quantize import adapter_load

    sa = placed.get("sparse_attention")
    if hasattr(sa, "as_dict"):
        placed["sparse_attention"] = sa.as_dict()
    spec = {
        "model": model,
        "tokenizer": None,
        "seed": 0,
        "device": None,
        "dtype": None,
        "profile": None if batch_size is None else {"batch_size": batch_size},
        **({} if kv_cache is None else {"kv_cache": kv_cache}),
        **(adapter_load(model) or {}),
        **scorers,
        **placed,
    }
    return run_measurement(spec, label)


def _mlx_model(model: str) -> tuple[str, str | None] | None:
    from actuator.actuators import quantize
    from actuator.adapters.inference.transformers import adapter_base, named
    from actuator.adapters.mlx import _peft

    folder = Path(model).expanduser()
    base = model
    adapter = None
    if folder.is_dir() and quantize.is_adapter(folder):
        found = quantize.run_adapter(folder, export_anyway=True)
        run_dir = found[0] if found else None
        recipe = quantize._run_recipe(run_dir) if run_dir else None
        if recipe is not None:
            from actuator.adapters.trl.appliance import template_source

            if (
                recipe.model_args
                or recipe.tokenizer
                or template_source(recipe)
                or recipe.transform.kind == "reward"
            ):
                return None
        declared = adapter_base(str(folder))
        if declared is None or not (
            _peft.is_peft_adapter_dir(folder) or _peft.is_mlx_adapter_dir(folder)
        ):
            return None
        base = quantize._pinned_adapter_model(run_dir, folder, named(declared), recipe=recipe)
        adapter = folder
    elif not folder.exists():
        try:
            if adapter_base(model) is not None:
                return None
        except Exception as exc:
            _LOG.debug("Hub adapter lookup skipped for %s: %s", model, exc)
    if _peft.mlx_peft_ineligible_reason(base, adapter, read_hub=True, check_platform=True):
        return None
    return base, None if adapter is None else str(adapter)


def _mlx_models(models: Sequence[str], scorers: Mapping[str, Any]) -> list[tuple[str, str | None]]:
    from actuator.adapters.mlx.eval import plan_has_images

    plan = scorers["heldout"]
    if (
        sys.platform != "darwin"
        or platform.machine() != "arm64"
        or importlib.util.find_spec("mlx_lm") is None
        or plan is None
        or scorers["packs"]
        or scorers["lm_eval"]
        or plan_has_images(plan)
    ):
        return []
    found = [_mlx_model(model) for model in models]
    return [] if None in found else found


def _from_mlx(raw: Mapping[str, Any]) -> Measured:
    numerics = raw.get("numerics") or {}
    return {
        "numerics": [str(numerics.get("device") or "mps"), str(numerics.get("dtype") or "mlx")],
        "batch": 1,
        "completions": {},
        "heldout": raw.get("heldout"),
        "lm_eval": {},
    }


def _measure_both(
    model: str, against: str, scorers: Mapping[str, Any], harmless: list[str], opts: Any
) -> tuple[Measured, Measured, list[dict[str, Any]]]:
    kv_cache = opts.get("kv_cache")
    sa = opts.get("sparse_attention")
    stages: list[dict[str, Any]] = []

    def record(name: str, detail: str, since: float) -> None:
        stages.append(StageRecord(name, "measured", time.perf_counter() - since, detail).as_dict())

    started = time.perf_counter()
    pair = _mlx_models((against, model), scorers) if kv_cache is None and sa is None else []
    if pair:
        from actuator.adapters.mlx.eval import _resolve_mlx_model, evaluate_heldout, evaluate_pair

        (before_m, before_a), (after_m, after_a) = pair
        resolved_b = Path(_resolve_mlx_model(before_m)).resolve()
        if (
            after_a is not None
            and before_a is None
            and resolved_b == Path(_resolve_mlx_model(after_m)).resolve()
        ):
            before, after = map(
                _from_mlx, evaluate_pair(str(resolved_b), scorers["heldout"], adapter_path=after_a)
            )
        else:
            before, after = (
                _from_mlx(evaluate_heldout(m, scorers["heldout"], adapter_path=a)) for m, a in pair
            )
        device, dtype = before["numerics"]
        record(
            "evaluate (mlx native)", f"{model} against {against} on {device} in {dtype}", started
        )
        return before, after, stages
    print(f"  Measuring original model {against}...", file=sys.stderr, flush=True)
    before = _measure(against, f"the original model {against}", scorers, kv_cache=kv_cache)
    device, dtype = before["numerics"]
    record("measure the original", f"{against} on {device} in {dtype}", started)
    started = time.perf_counter()
    placed: dict[str, Any] = {"device": device, "dtype": dtype, "batch": before["batch"]}
    if sa is not None:
        placed["sparse_attention"] = sa
    if harmless:
        placed["kl"] = {"against": against, "packs": harmless}
    print(f"  Measuring trained model {model}...", file=sys.stderr, flush=True)
    after = _measure(model, f"the model {model}", scorers, kv_cache=kv_cache, **placed)
    record("measure the model", f"{model} at the original's numerics and batch", started)
    return before, after, stages


def measure_model(
    model: str | Path,
    *,
    evals: Sequence[str],
    data: str | None = None,
    device: str | None = None,
    dtype: str | None = None,
    batch_size: int | None = None,
    kv_cache: str | None = None,
    sparse_attention: Any = None,
) -> dict[str, Any]:
    """Score one model on ``evals`` as a run would."""
    resolved = resolve_artifact(str(model))
    packs, scorers = _scorers(evals, data, {})
    found = (
        _mlx_models([resolved], scorers)
        if (device is None and dtype is None and kv_cache is None and sparse_attention is None)
        else []
    )
    if found:
        from actuator.adapters.mlx.eval import evaluate_heldout

        measured = _from_mlx(
            evaluate_heldout(found[0][0], scorers["heldout"], adapter_path=found[0][1])
        )
    else:
        measured = _measure(
            resolved,
            f"the model {resolved}",
            scorers,
            batch_size=batch_size,
            kv_cache=kv_cache,
            sparse_attention=sparse_attention,
            device=device,
            dtype=dtype,
        )
    scores, held = _scored(None, packs, scorers, measured)
    summary = (
        {
            "metric": held.metric,
            "n": held.n,
            "mean": held.mean,
            "unscored": sum(v is None for v in held.values),
        }
        if held is not None
        else None
    )
    return {
        "scores": {name: score.as_dict() for name, score in scores.items()},
        "heldout": summary,
        "numerics": measured["numerics"],
        **{k: measured[k] for k in ("kv_cache", "sparse_attention") if k in measured},
    }


def judge_model(
    model_dir: str | Path,
    against: str,
    *,
    evals: Sequence[str],
    data: str | None = None,
    out: str | Path,
    strict_gate: bool = False,
    **options: Any,
) -> Path:
    """Judge ``model_dir`` against ``against`` on ``evals`` and write ``out/receipt.json``."""
    from actuator.actuators.export import inspect_artifact
    from actuator.actuators.quantize import is_adapter

    folder = Path(out)
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise _refusal(f"{folder} already holds files; name a new directory with --out.")
    model = resolve_artifact(str(model_dir))
    if not Path(model).is_dir():
        raise _refusal(f"{model} is not a model directory.")
    packs, scorers = _scorers(evals, data, options)
    harmless = [name for name, pack in packs.items() if pack.harmless]
    before, after, stages = _measure_both(model, against, scorers, harmless, options)
    scores_before, held_before = _scored(None, packs, scorers, before)
    scores_after, held_after = _scored(None, packs, scorers, after)
    started = time.perf_counter()
    pairs = {
        name: (held_before, held_after)
        if name == HELDOUT
        else (scores_before[name], scores_after[name])
        for name in evals
        if name != REFUSALS
    }
    gate = ship_gate(pairs, strict_gate=strict_gate)
    sa_rep = after.get("sparse_attention")
    if sa_rep:
        from actuator.eval.paired import _fold_sparse_attention

        gate = _fold_sparse_attention(
            gate,
            sa_rep,
            flat_nll=bool(held_after and held_after.metric not in ("reward", heldout.TASK_REWARD)),
        )
    checks = {c.probe: c for c in gate.checks}
    stages.append(
        StageRecord("ship-gate", gate.status, time.perf_counter() - started, gate.reason).as_dict()
    )
    outcomes = [
        heldout_outcome(check=checks[name], **_DECLARED)
        if name == HELDOUT
        else outcome_for(probe=name, reference=pair[0], final=pair[1], target=None, **_DECLARED)
        for name, pair in pairs.items()
    ]
    judged = inspect_artifact(
        model, format_name="adapter" if is_adapter(model) else "backend-native"
    ).as_dict()
    held = None
    if held_after is not None:
        plan_doc = scorers["heldout"]
        rows = plan_doc["rows"]
        held = heldout.block(
            held_before,
            held_after,
            verdict=checks[HELDOUT].verdict,
            shown=heldout.examples(rows, held_before, held_after),
            rows=rows,
            deduplicated_rows=int(plan_doc.get("deduplicated_rows") or 0),
        ) | {"scored_artifact": model, "scored_artifact_sha256": judged["digest"]}
    folder.mkdir(parents=True, exist_ok=True)
    files = []
    for name, content in (
        (
            "reference-measurements.json",
            {k: before[k] for k in ("numerics", "batch", "completions", "heldout", "lm_eval")},
        ),
        ("final-completions.json", after["completions"]),
        (
            FINAL_MEASUREMENTS,
            {k: after.get(k) for k in ("heldout", "lm_eval", "kl", "sparse_attention")},
        ),
    ):
        path = folder / name
        path.write_text(json.dumps(content, indent=1), encoding="utf-8")
        files.append(path)
    device, dtype = before["numerics"]
    measured = {
        "status": gate.status,
        "checks": [c.as_dict() for c in gate.checks],
        "final": {n: s.as_dict() for n, s in scores_after.items()},
        "numerics": {"device": device, "dtype": dtype, "batch_size": before["batch"]},
        **({} if held is None else {"heldout": held}),
    }
    verdict = None
    if options.get("judge_spec") and held is not None and held.get("examples"):
        from actuator.eval.judge_llm import evaluate_pairwise

        verdict = evaluate_pairwise(
            held["examples"],
            options["judge_spec"],
            criteria=options.get("criteria"),
            max_items=options.get("judge_max_items"),
            mask_pii=bool(options.get("mask_pii", False)),
        ).as_dict()
    write_receipt(
        folder,
        build_judgement(
            model=model,
            against=against,
            evals=list(evals),
            data=data,
            outcomes=outcomes,
            gate=gate,
            stages=stages,
            evidence=[
                bundle_for(
                    BASELINE_CLAIM,
                    root=folder,
                    artifacts=[files[0]],
                    comparison={n: s.as_dict() for n, s in scores_before.items()},
                ),
                bundle_for(GATE_CLAIM, root=folder, artifacts=files[1:], comparison=measured),
            ],
            packs={n: p.as_dict() for n, p in packs.items()},
            judged=judged,
            heldout=held,
            kl={"against": against, **after["kl"]} if after.get("kl") else None,
            refusals=_refusals_block(scores_before, scores_after),
            judge=verdict,
            sparse_attention=sa_rep if isinstance(sa_rep, Mapping) else None,
        ),
    )
    return folder


def _load_harbor_tasks(spec: str) -> tuple[str, list[Path]]:
    from actuator.adapters.trl.harbor_openenv import discover_harbor_tasks
    from actuator.data.rows.media import task_folder
    from actuator.harness.task_sets import split_internet_tasks
    from actuator.recipes.schema import HARBOR

    if spec.strip() == HARBOR or not (spec.startswith(HARBOR) or Path(spec).expanduser().is_dir()):
        raise _refusal(
            f"--harness evaluation requires --eval harbor:<owner/repo> or a local Harbor task directory, not {spec!r}."
        )
    label, folder, _ = task_folder(spec)
    try:
        tasks = discover_harbor_tasks(folder)
    except OSError as exc:
        raise ActuatorRefusal(f"{spec}: could not inspect Harbor tasks in {folder}: {exc}") from exc
    if not tasks:
        raise _refusal(
            f"{spec}: no Harbor tasks (directories containing task.toml) found under {folder}."
        )
    offline, online = split_internet_tasks(tasks)
    if not online:
        return label, offline
    example = f"(for example {online[0][0]}: {online[0][1]})"
    if not offline:
        raise _refusal(
            f"{spec}: all {len(tasks)} tasks require internet {example}, and harness trials run offline."
        )
    print(
        f"Left out {len(online)} of {len(tasks)} tasks needing internet {example}. Judging the other {len(offline)}.",
        file=sys.stderr,
    )
    return label, offline


def _split_harness_artifact(artifact: str, base_model: str) -> tuple[str, Path | None]:
    folder = Path(artifact).expanduser()
    for root in (folder, folder / "bundle"):
        if (root / "bundle_manifest.json").is_file():
            adapter = root / "adapter"
            patch = root / "harness_patch"
            return (str(adapter) if adapter.is_dir() else base_model), (
                patch if patch.is_dir() else None
            )
    if any((folder / n).is_file() for n in ("patch_metadata.json", "patch.diff")) and not any(
        (folder / n).is_file() for n in ("config.json", "adapter_config.json")
    ):
        return base_model, folder
    return resolve_artifact(artifact), next(
        (p for p in (folder / "harness_patch", folder / "bundle" / "harness_patch") if p.is_dir()),
        None,
    )


def judge_in_harness(
    artifact: str,
    *,
    against: str | None,
    dataset: str | None,
    harness: str,
    out: str | Path | None,
    **options: Any,
) -> tuple[Any, Any, Path, str]:
    """Judge ``artifact`` against ``against`` inside ``harness`` on ``dataset`` Harbor tasks."""
    from actuator.eval.harness_verdict import read_trained_reasoning
    from actuator.harness.contracts import (
        HarnessTarget,
        reasoning_control,
        reasoning_effort_for,
        reasoning_setting,
    )
    from actuator.recipes import pipeline
    from actuator.recipes.blocks.harness import Arena, Pair, harbor_runner

    k_attempts = int(options.get("k_attempts", 3))
    frontier = str(options.get("effort_frontier") or "off").strip().lower()
    bridge = options.get("bridge")
    name, base_model, tasks_spec, out_dir = (
        str(v or "").strip() for v in (harness, against, dataset, out)
    )
    with stops_on_sigterm(), contextlib.ExitStack() as stack:
        if not name:
            raise _refusal("Name the agent harness to judge in (for example pi).")
        if bridge is None:
            pipeline.refuse_without_docker()
            problem = pipeline.harness_runnable_refusal(name)
            if problem is not None:
                raise _refusal(problem, code="refused", facts={"harness": name})
        checks = (
            (
                not tasks_spec,
                "With --harness, pass --eval harbor:<owner/repo>, --against BASE, and --out DIR.",
            ),
            (not base_model, "With --harness, paired evaluation requires --against BASE."),
            (not out_dir, "With --harness, pass --out DIR to write harness_verdict.json."),
            (k_attempts < 1, f"--k-attempts must be >= 1, got {k_attempts}."),
            (
                frontier not in ("off", "full"),
                f"--effort-frontier must be 'off' or 'full', got {frontier!r}.",
            ),
        )
        for bad, msg in checks:
            if bad:
                raise _refusal(msg)
        folder = Path(out_dir).expanduser()
        if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
            raise _refusal(f"{folder} already holds files; pass a new --out DIR.")
        try:
            asked_effort = reasoning_control(options.get("reasoning_effort"))
        except ValueError as exc:
            raise _refusal(f"--reasoning-effort: {exc}.") from None

        candidate, patch = _split_harness_artifact(str(artifact), base_model)
        if options.get("harness_patch") is not None:
            given = Path(options["harness_patch"]).expanduser()
            if not given.is_dir():
                raise _refusal(f"harness_patch {given} is not a folder.")
            if patch is not None and patch.resolve() != given.resolve():
                raise _refusal(
                    f"{artifact} already carries harness patch {patch}, and another ({given}) was given."
                )
            patch = given
        asked_url = (
            options.get("llm_url")
            or os.environ.get("ACTUATOR_LLM_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or ""
        ).strip()
        if bridge is not None:
            server_url = asked_url or "http://127.0.0.1:8000/v1"
            unusable = ""
        else:
            is_ad = pipeline._is_local_lora_adapter_dir(candidate) is not None
            names = [base_model] if is_ad or candidate == base_model else [base_model, candidate]
            server_url, unusable = pipeline.find_model_server(names, asked_url, adapters=is_ad)
            if server_url is None and len(names) == 2:
                raise _refusal(
                    f"{unusable} {candidate} is a whole model, not an adapter, so Actuator's vLLM "
                    f"server (serving {base_model}) cannot serve it too. Pass --llm-url.".lstrip()
                )
        label, tasks = _load_harbor_tasks(tasks_spec)
        trained_reasoning = read_trained_reasoning(str(artifact))
        effort = asked_effort or reasoning_effort_for(trained_reasoning)
        if server_url is None:
            server_url = (
                f"{pipeline.start_model_server(stack, base_model, unusable, max_loras=4)}/v1"
            )
        folder.mkdir(parents=True, exist_ok=True)
        asked = {
            "trained_reasoning": trained_reasoning,
            "evaluated_reasoning": reasoning_setting(effort),
        }
        try:
            runner = bridge or harbor_runner(folder, server_url, tasks, name="eval")
            if bridge is None:
                runner.trials_dir = folder / "trials"
            target = HarnessTarget(name=name, dataset=label, reasoning_effort=effort)
            arena = Arena(
                {t.name: t for t in tasks},
                [target],
                server_url,
                runner,
                injected=bridge is not None,
            )
            pair = Pair(arena, list(arena.tasks), base_model, patch, k_attempts, asked)
            with arena.serving(candidate, "eval-cand") as served:
                report = pair.play(
                    served, folder, efforts=("low", "high") if frontier == "full" else ()
                )
        except ModuleNotFoundError as exc:
            raise ActuatorRefusal(
                f"Harness evaluation requires the OpenEnv + Harbor runtime ({exc.name} is missing). "
                f"Install the [harness] extra ({install_command('harness')}), then retry."
            ) from exc
    verdict_path = folder / "harness_verdict.json"
    atomic_write_json(verdict_path, report.to_dict(), sort_keys=True)
    return (
        report,
        evaluate_harness_ship_gate(report, strict=bool(options.get("strict_gate", False))),
        verdict_path,
        label,
    )
